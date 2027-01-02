//! Chunked `lm_head` tail: final RMSNorm + `output` GEMM + softcap top-k
//! for one slice of `residual` rows, writing `logits_raw`/`topk_*` at
//! row `0..count` (the `scratch.max_logit_rows`-row scratch). Splitting the tail this
//! way lets a single 52-layer pass over `M > max_logit_rows` tokens reuse
//! the same scratch with zero extra VRAM.

use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_HOST};
use crate::ffi::*;
use anyhow::{bail, Result};
use std::cmp::Ordering;
use std::ffi::c_void;

use super::{GlimmerEngine, ModelBackend, MAX_TOPK};
use crate::weights::WeightMat;

/// Exact full-vocab masked top-k over one `logits_raw` row of `f16` values.
///
/// Only tokens set in `mask` are considered (via `iter_set_entries`, never
/// `SimpleVob::apply_to`, which would overwrite allowed slots). Values are
/// converted with `half::f16` and transformed with the same formula as
/// `sampling_topk.cu` (`softcap * tanh(raw * logit_scale / softcap)` when
/// `softcap > 0`, else `raw * logit_scale`), then sorted descending with
/// the GPU `kv_better` tie-break: `(va > vb) || (va == vb && ia < ib)`.
/// This is formula and tie-break parity, not bit-exactness: CUDA compiles
/// with `--use_fast_math`, so the GPU's `tanhf` may differ in the last
/// ulp(s) from Rust's libm `f32::tanh` used here. Non-finite raw values
/// are rejected before the transform (so `±Inf` cannot saturate to
/// `±softcap`), and non-finite transformed values are rejected too.
pub(crate) fn masked_topk_from_raw_f16(
    raw_f16: &[u16],
    mask: &llguidance::toktrie::SimpleVob,
    k_out: usize,
    logit_scale: f32,
    softcap: f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut candidates: Vec<(i32, f32)> = Vec::new();
    mask.iter_set_entries(|id| {
        if id >= raw_f16.len() {
            return;
        }
        let raw_f16 = half::f16::from_bits(raw_f16[id]);
        // Reject non-finite values *before* the softcap transform:
        // `softcap * tanh(±∞)` saturates to the finite ±`softcap`, so
        // checking only the transformed `v` would let ±∞ through
        // whenever `softcap > 0`.
        if !raw_f16.is_finite() {
            return;
        }
        let raw = raw_f16.to_f32();
        let v = if softcap > 0.0 {
            softcap * (raw * (logit_scale / softcap)).tanh()
        } else {
            raw * logit_scale
        };
        if !v.is_finite() {
            return;
        }
        candidates.push((id as i32, v));
    });
    candidates.sort_unstable_by(|a, b| {
        if (a.1 > b.1) || (a.1 == b.1 && a.0 < b.0) {
            Ordering::Less
        } else if (b.1 > a.1) || (b.1 == a.1 && b.0 < a.0) {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    });
    candidates.truncate(k_out);
    candidates.into_iter().unzip()
}

impl GlimmerEngine {
    /// Enqueue the `lm_head` tail for `residual[start_row .. start_row + count]`.
    ///
    /// The norm quantizes the slice into `act_xq[0..count]` (the layout
    /// `launch_mat` / `launch_iq` consume), `output` writes
    /// `logits_raw[0..count]`, and `glimmer_logit_softcap_topk` writes
    /// `topk_ids`/`topk_vals` (plus `topk_lse` when `need_lse`) at
    /// `0..count`. Callers must D2H the slice before enqueueing the next
    /// slice, and must `ensure_lse_scratch()` first when `need_lse`.
    ///
    /// `already_normed` skips the norm only for the full-range case
    /// (`start_row == 0 && count == total_m`), i.e. when the final layer
    /// already fused the `output_norm` quantization into `act_xq` (the
    /// `logit_rows == m` fast path of `forward_q4tc` / `forward_iq`).
    /// Partial slices always re-norm: with `logit_rows == 0` the final
    /// layer leaves `residual` unquantized (see `q4tc_layers` / the
    /// `forward_iq` last-layer fall-through), so each chunk must norm its
    /// own rows from the clean residual.
    pub(crate) fn enqueue_lm_head_slice(
        &self,
        start_row: usize,
        count: usize,
        total_m: usize,
        already_normed: bool,
        need_lse: bool,
    ) -> Result<()> {
        if count == 0 || count > self.scratch.max_logit_rows {
            bail!(
                "invalid lm_head slice count {} (max {})",
                count,
                self.scratch.max_logit_rows
            );
        }
        if total_m == 0 || start_row + count > total_m {
            bail!(
                "invalid lm_head slice [{start_row}..{}] for total_m {total_m}",
                start_row + count
            );
        }
        if need_lse
            && (self.scratch.topk_lse.is_none()
                || self.scratch.topk_lse_tmp_max.is_none()
                || self.scratch.topk_lse_tmp_sum.is_none())
        {
            bail!("enqueue_lm_head_slice: LSE scratch not allocated (ensure_lse_scratch first)");
        }
        let cfg = self.cfg();
        let cnt_pad = count.div_ceil(8) * 8;
        let skip_norm = already_normed && start_row == 0 && count == total_m;
        unsafe {
            if !skip_norm {
                let res_ptr = (self.scratch.residual.ptr as *const u8)
                    .add(start_row * cfg.n_embd * 2) as *const c_void;
                match &self.backend {
                    ModelBackend::Q4Tc(weights) => {
                        // Norm into the activation layout the packed
                        // `output` matrix consumes: QE layout (`xs` +
                        // single per-token `sx`) when `output` is
                        // `WeightMat::Qe`, Q8G256 otherwise (`GLIMMER_QE=0`).
                        if matches!(weights.output, WeightMat::Qe(_)) {
                            // lm_head LoRA: fused output_norm write to
                            // x_buf; null_mut() (the <false> specialization)
                            // when there is no lm_head group.
                            let lm_head_x = match &self.lora {
                                Some(l) if l.lm_head.is_some() => l.x_buf.ptr,
                                _ => std::ptr::null_mut(),
                            };
                            crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_qe");
                            glimmer_rmsnorm_to_qe(
                                res_ptr,
                                weights.output_norm_f16.as_ptr(),
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                count as i32,
                                cnt_pad as i32,
                                cfg.rms_eps,
                                lm_head_x,
                                self.stream.raw,
                            );
                        } else {
                            crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_q8");
                            glimmer_rmsnorm_to_q8(
                                res_ptr,
                                weights.output_norm.as_ptr(),
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(),
                                self.scratch.act_sums.ptr,
                                count as i32,
                                cnt_pad as i32,
                                cfg.rms_eps,
                                self.stream.raw,
                            );
                        }
                    }
                    ModelBackend::MixedIq(mixed) => {
                        if count >= 5 {
                            // No QE rmsnorm-only FFI: norm to f16 in
                            // proj_out, then quantise once into
                            // (act_xq, iq_xsum16 as xs8, act_scales as sx).
                            crate::cuda::trace_operation("launch", "glimmer_rmsnorm_f16");
                            glimmer_rmsnorm_f16(
                                res_ptr,
                                mixed.output_norm.as_ptr(),
                                self.scratch.proj_out.ptr,
                                count as i32,
                                cfg.n_embd as i32,
                                cfg.rms_eps,
                                self.stream.raw,
                            );
                            crate::cuda::trace_operation("launch", "glimmer_iq_qe_quant_half");
                            glimmer_iq_qe_quant_half(
                                self.scratch.proj_out.ptr,
                                self.iq_qe_xq_ptr(),
                                self.iq_qe_xs8_ptr(),
                                self.scratch.act_scales.as_mut_ptr(),
                                count as i32,
                                cfg.n_embd as i32,
                                cnt_pad as i32,
                                self.stream.raw,
                            );
                        } else {
                            let sx32 = self
                                .scratch
                                .iq_sx32
                                .as_ref()
                                .expect("iq_sx32 allocated for MixedIq")
                                .as_mut_ptr();
                            let xsum16 = self
                                .scratch
                                .iq_xsum16
                                .as_ref()
                                .expect("iq_xsum16 allocated for MixedIq")
                                .ptr;
                            crate::cuda::trace_operation("launch", "glimmer_iq_rmsnorm_only");
                            glimmer_iq_rmsnorm_only(
                                res_ptr,
                                mixed.output_norm.as_ptr(),
                                self.scratch.act_xq.ptr,
                                sx32,
                                xsum16,
                                count as i32,
                                cfg.n_embd as i32,
                                cnt_pad as i32,
                                cfg.rms_eps,
                                self.stream.raw,
                            );
                        }
                    }
                }
            }
            match &self.backend {
                ModelBackend::Q4Tc(weights) => {
                    self.launch_mat(&weights.output, self.scratch.logits_raw.ptr, count, cnt_pad);
                    if let Some(ref lora) = self.lora {
                        if let Some(ref group) = lora.lm_head {
                            // x_buf already holds the output_norm F16
                            // [count, n_embd] on the QE paths (fused
                            // rmsnorm_to_qe above, or the final-layer
                            // post-norm when skip_norm); the legacy Q8
                            // rmsnorm_to_q8 has no lora_x_out, so norm
                            // the slice standalone from residual.
                            if !matches!(weights.output, WeightMat::Qe(_)) {
                                let res_ptr = (self.scratch.residual.ptr as *const u8)
                                    .add(start_row * cfg.n_embd * 2) as *const c_void;
                                crate::cuda::trace_operation("launch", "glimmer_rmsnorm_f16");
                                glimmer_rmsnorm_f16(
                                    res_ptr,
                                    weights.output_norm.as_ptr(),
                                    lora.x_buf.ptr,
                                    count as i32,
                                    cfg.n_embd as i32,
                                    cfg.rms_eps,
                                    self.stream.raw,
                                );
                            }
                            self.apply_lora_group_seq(
                                lora, group, self.scratch.logits_raw.ptr, cfg.n_vocab, count,
                            );
                        }
                    }
                }
                ModelBackend::MixedIq(mixed) => {
                    if count >= 5 {
                        // y_stride = mixed.output.rows, cols = 6656
                        // (cfg.n_embd) via launch_iq_qe; cnt_pad is
                        // (count + 7) & !7, as in the legacy path.
                        self.launch_iq_qe(&mixed.output, self.scratch.logits_raw.ptr, mixed.output.rows, count, cnt_pad);
                    } else {
                        self.launch_iq(&mixed.output, self.scratch.logits_raw.ptr, mixed.output.rows, count, cnt_pad);
                    }
                }
            }
            let (lse_tmp_max, lse_tmp_sum, lse_out) = if need_lse {
                (
                    self.scratch
                        .topk_lse_tmp_max
                        .as_ref()
                        .expect("LSE scratch not allocated")
                        .as_mut_ptr::<f32>(),
                    self.scratch
                        .topk_lse_tmp_sum
                        .as_ref()
                        .expect("LSE scratch not allocated")
                        .as_mut_ptr::<f32>(),
                    self.scratch
                        .topk_lse
                        .as_ref()
                        .expect("LSE scratch not allocated")
                        .as_mut_ptr::<f32>(),
                )
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
            };
            crate::cuda::trace_operation("launch", "glimmer_logit_softcap_topk");
            glimmer_logit_softcap_topk(
                self.scratch.logits_raw.ptr,
                self.scratch.topk_tmp_ids.as_mut_ptr(),
                self.scratch.topk_tmp_vals.as_mut_ptr(),
                lse_tmp_max,
                lse_tmp_sum,
                self.scratch.topk_ids.as_mut_ptr(),
                self.scratch.topk_vals.as_mut_ptr(),
                lse_out,
                count as i32,
                cfg.n_vocab as i32,
                MAX_TOPK as i32,
                cfg.logit_scale,
                cfg.final_logit_softcap,
                self.stream.raw,
            );
        }
        Ok(())
    }

    /// Exact full-vocab masked top-k for `logit_row_idx` of the most recent
    /// forward step, recovered from `scratch.logits_raw` instead of the
    /// GPU top-64. Use when the GPU top-64 has 0 allowed candidates.
    ///
    /// The last forward's tail rows are `m - last_fwd_logit_rows ..
    /// m` of `residual`; the row is read directly from `logits_raw` when
    /// it falls in the last recorded slice, otherwise the single row is
    /// re-sliced through `enqueue_lm_head_slice` (overwriting the shared
    /// `scratch.max_logit_rows`-row scratch) before the D2H copy.
    pub(crate) fn masked_topk_row(
        &mut self,
        logit_row_idx: usize,
        mask: &llguidance::toktrie::SimpleVob,
        k_out: usize,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if logit_row_idx >= self.last_fwd_logit_rows {
            bail!(
                "masked_topk_row: logit_row_idx {} out of range (last_fwd_logit_rows {})",
                logit_row_idx,
                self.last_fwd_logit_rows
            );
        }
        if self.last_fwd_logit_rows > self.last_fwd_m {
            bail!(
                "masked_topk_row: last_fwd_logit_rows {} exceeds last_fwd_m {}",
                self.last_fwd_logit_rows,
                self.last_fwd_m
            );
        }
        let residual_row = self.last_fwd_m - self.last_fwd_logit_rows + logit_row_idx;
        let local_row = if residual_row >= self.last_logits_raw_start
            && residual_row < self.last_logits_raw_start + self.last_logits_raw_count
        {
            residual_row - self.last_logits_raw_start
        } else {
            self.enqueue_lm_head_slice(residual_row, 1, self.last_fwd_m, false, false)?;
            self.last_logits_raw_start = residual_row;
            self.last_logits_raw_count = 1;
            0
        };
        let cfg = self.cfg();
        let n_bytes = cfg.n_vocab * 2;
        let mut raw_u16 = vec![0u16; cfg.n_vocab];
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    raw_u16.as_mut_ptr() as *mut c_void,
                    (self.scratch.logits_raw.ptr as *const u8)
                        .add(local_row * cfg.n_vocab * 2) as *const c_void,
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw,
                ),
                "masked_topk_row logits_raw D2H",
            )?;
        }
        self.stream.sync()?;
        Ok(masked_topk_from_raw_f16(
            &raw_u16,
            mask,
            k_out,
            cfg.logit_scale,
            cfg.final_logit_softcap,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::masked_topk_from_raw_f16;
    use llguidance::toktrie::SimpleVob;

    fn raw_from_f32(vals: &[f32]) -> Vec<u16> {
        vals.iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .collect()
    }

    fn mask_from_bits(bits: &[bool]) -> SimpleVob {
        SimpleVob::from_slice(bits)
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len(), "len: {actual:?} vs {expected:?}");
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            assert!((a - e).abs() < 1e-5, "value {a} != expected {e}");
        }
    }

    #[test]
    fn masked_topk_from_raw_f16_softcap_and_scale_parity() {
        let raw = raw_from_f32(&[2.0, 1.0, 0.5]);
        let mask = mask_from_bits(&[true, true, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 3, 2.0, 10.0);
        assert_eq!(ids, vec![0, 1, 2]);
        // sampling_topk.cu: softcap * tanh(raw * (logit_scale / softcap)).
        assert_close(
            &vals,
            &[
                10.0f32 * (2.0f32 * (2.0f32 / 10.0f32)).tanh(),
                10.0f32 * (1.0f32 * (2.0f32 / 10.0f32)).tanh(),
                10.0f32 * (0.5f32 * (2.0f32 / 10.0f32)).tanh(),
            ],
        );
    }

    #[test]
    fn masked_topk_from_raw_f16_no_softcap_uses_scale_only() {
        let raw = raw_from_f32(&[3.0, -2.0, 0.0]);
        let mask = mask_from_bits(&[true, true, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 3, 0.5, 0.0);
        assert_eq!(ids, vec![0, 2, 1]);
        assert_close(&vals, &[1.5, 0.0, -1.0]);
        // Negative softcap takes the same else branch.
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 1, 0.5, -20.0);
        assert_eq!(ids, vec![0]);
        assert_close(&vals, &[1.5]);
    }

    #[test]
    fn masked_topk_from_raw_f16_tie_breaking_lower_id_first() {
        let raw = raw_from_f32(&[1.0, 5.0, 1.0, 5.0, 4.0]);
        let mask = mask_from_bits(&[true, true, true, true, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 5, 1.0, 0.0);
        assert_eq!(ids, vec![1, 3, 4, 0, 2]);
        assert_close(&vals, &[5.0, 5.0, 4.0, 1.0, 1.0]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 2, 1.0, 0.0);
        assert_eq!(ids, vec![1, 3]);
        assert_close(&vals, &[5.0, 5.0]);
    }

    #[test]
    fn masked_topk_from_raw_f16_skips_non_finite() {
        // Construct non-finite entries from explicit IEEE 754 f16 bits
        // instead of `from_f32`, so no conversion saturation/rounding can
        // mask the intent.
        let raw = vec![
            half::f16::NAN.to_bits(),
            half::f16::INFINITY.to_bits(),
            half::f16::NEG_INFINITY.to_bits(),
            half::f16::from_f32(1.0).to_bits(),
            half::f16::from_f32(-2.0).to_bits(),
        ];
        let mask = mask_from_bits(&[true, true, true, true, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 5, 1.0, 0.0);
        assert_eq!(ids, vec![3, 4]);
        assert_close(&vals, &[1.0, -2.0]);
        // With `softcap > 0`, `softcap * tanh(±Inf)` would saturate to the
        // finite `±softcap` if the raw check were skipped, so the second
        // call pins the pre-transform rejection, not just the post-transform
        // one: the `±Inf`/`NaN` entries must still be absent.
        let (ids, _vals) = masked_topk_from_raw_f16(&raw, &mask, 5, 2.0, 10.0);
        assert_eq!(ids, vec![3, 4]);
    }

    #[test]
    fn masked_topk_from_raw_f16_empty_mask() {
        let raw = raw_from_f32(&[9.0, 8.0, 7.0]);
        let mask = mask_from_bits(&[false, false, false]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 3, 1.0, 0.0);
        assert!(ids.is_empty());
        assert!(vals.is_empty());
    }

    #[test]
    fn masked_topk_from_raw_f16_k_out_truncation() {
        let raw = raw_from_f32(&[4.0, 3.0, 2.0, 1.0]);
        let mask = mask_from_bits(&[true, true, true, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 2, 1.0, 0.0);
        assert_eq!(ids, vec![0, 1]);
        assert_close(&vals, &[4.0, 3.0]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 0, 1.0, 0.0);
        assert!(ids.is_empty());
        assert!(vals.is_empty());
        // k_out larger than the allowed set returns everything allowed.
        let (ids, _) = masked_topk_from_raw_f16(&raw, &mask, 64, 1.0, 0.0);
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn masked_topk_from_raw_f16_high_logit_allowed_beats_lower_id() {
        // Id 1 has the largest raw logit but is disallowed; allowed ids 0
        // and 5 must be returned, highest allowed logit first.
        let raw = raw_from_f32(&[1.0, 100.0, 0.0, 0.0, 0.0, 10.0]);
        let mask = mask_from_bits(&[true, false, false, false, false, true]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 1, 1.0, 0.0);
        assert_eq!(ids, vec![5]);
        assert_close(&vals, &[10.0]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 2, 1.0, 0.0);
        assert_eq!(ids, vec![5, 0]);
        assert_close(&vals, &[10.0, 1.0]);
    }

    #[test]
    fn masked_topk_from_raw_f16_mask_ids_beyond_raw_len_skipped() {
        let raw = raw_from_f32(&[1.0, 2.0, 3.0, 4.0]);
        let mask = mask_from_bits(&[true; 8]);
        let (ids, vals) = masked_topk_from_raw_f16(&raw, &mask, 8, 1.0, 0.0);
        assert_eq!(ids, vec![3, 2, 1, 0]);
        assert_close(&vals, &[4.0, 3.0, 2.0, 1.0]);
    }
}
