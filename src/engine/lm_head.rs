//! Chunked `lm_head` tail: final RMSNorm + `output` GEMM + softcap top-k
//! for one slice of `residual` rows, writing `logits_raw`/`topk_*` at
//! row `0..count` (the existing 64-row scratch). Splitting the tail this
//! way lets a single 52-layer pass over `M > max_logit_rows` tokens reuse
//! the same scratch with zero extra VRAM.

use crate::ffi::*;
use anyhow::{bail, Result};
use std::ffi::c_void;

use super::{GlimmerEngine, ModelBackend, MAX_TOPK};
use crate::weights::WeightMat;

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
                            glimmer_rmsnorm_to_qe(
                                res_ptr,
                                weights.output_norm_f16.as_ptr(),
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                count as i32,
                                cnt_pad as i32,
                                cfg.rms_eps,
                                std::ptr::null_mut(),
                                self.stream.raw,
                            );
                        } else {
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
            match &self.backend {
                ModelBackend::Q4Tc(weights) => {
                    self.launch_mat(&weights.output, self.scratch.logits_raw.ptr, count, cnt_pad);
                }
                ModelBackend::MixedIq(mixed) => {
                    self.launch_iq(&mixed.output, self.scratch.logits_raw.ptr, mixed.output.rows, count, cnt_pad);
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
}
