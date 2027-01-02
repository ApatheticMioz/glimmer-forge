//! CUDA graph capture/replay enqueue for the DFlash draft block.

use super::{ConvProjWeights, DF_RANK, DF_TOP_K, DFlash2Drafter, LmHeadScreen};
use crate::cuda::{cudaMemsetAsync, cudaStreamSynchronize, cuda_check, vram_info, DevBuf};
use crate::engine::{GlimmerEngine, ModelBackend};
use crate::weights::WeightMat;
use crate::ffi::*;
use anyhow::Result;
use std::ffi::c_void;
pub(super) fn prof_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some())
}

pub(super) fn prof_draft_ops_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("GLIMMER_PROFILE_DRAFT_OPS").is_some())
}

pub(super) fn lmhead_screen_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("GLIMMER_DRAFT_LMHEAD_SCREEN")
            .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

/// Ids below this bound are scored exactly (dense-8K) on both the Q4TC
/// (`WeightMat::Qe` / `glimmer_q4tcqe_matmul`) and MixedIq `IQ4_XS`
/// (`glimmer_iq_qe_matmul` for M >= 5, `glimmer_iq_matmul` for M <= 4) paths. The tokenizer assigns the lowest ids to the
/// most frequent tokens, and the 1-bit screen would lose many of them:
/// neighbouring ids share a tile and only `c_per_warp` tokens per warp
/// survive. 4% of the vocabulary, about 0.05 ms per draft.
const SCREEN_DENSE_VOCAB: usize = 8192;

pub(super) fn lmhead_screen_c_per_warp() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match std::env::var("GLIMMER_DRAFT_SCREEN_VCAND")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2048)
        {
            0..=1024 => 1,
            1025..=2048 => 2,
            _ => 4,
        }
    })
}

impl DFlash2Drafter {
    /// Lazily pack the 1-bit `bmma` vocabulary screen matrix from the target's
    /// `Q4TcQeMatrix` or `MixedIq` `IQ4_XS` `output.weight` BEFORE CUDA graph capture.
    pub(super) fn init_lm_screen_if_needed(&self, eng: &GlimmerEngine) -> Result<()> {
        if !lmhead_screen_enabled() {
            return Ok(());
        }
        enum ScreenSrc<'a> {
            Qe(&'a crate::weights::Q4TcQeMatrix),
            Iq4Xs(&'a crate::iq::MixedMatrix),
            Iq3S(&'a crate::iq::MixedMatrix),
        }
        let src = match &eng.backend {
            ModelBackend::Q4Tc(w) => {
                let WeightMat::Qe(q) = &w.output else { return Ok(()); };
                if w.cfg.n_embd != 6656 { return Ok(()); }
                ScreenSrc::Qe(q)
            }
            ModelBackend::MixedIq(w) => {
                if w.cfg.n_embd != 6656
                    || !matches!(w.output.kind, crate::iq::BlockKind::Iq4Xs | crate::iq::BlockKind::Iq3S)
                {
                    return Ok(());
                }
                match w.output.kind {
                    crate::iq::BlockKind::Iq3S => ScreenSrc::Iq3S(&w.output),
                    _ => ScreenSrc::Iq4Xs(&w.output),
                }
            }
        };
        let out_ptr = match src {
            ScreenSrc::Qe(q) => q.w.ptr as usize,
            ScreenSrc::Iq4Xs(m) | ScreenSrc::Iq3S(m) => m.data.ptr as usize,
        };
        let mut guard = self.lm_screen.lock().unwrap();
        if let Some(sc) = guard.as_ref() {
            if sc.output_ptr == out_ptr && sc.n_vocab == eng.cfg().n_vocab {
                return Ok(());
            }
        }
        let n_vocab = eng.cfg().n_vocab;
        let n_vtiles = n_vocab.div_ceil(16);
        let w_sign_bytes = n_vtiles * 26 * 32 * 16;
        if let Ok((free, _)) = vram_info() {
            const MIN_KEEP: usize = 768 * 1024 * 1024;
            if free < MIN_KEEP + w_sign_bytes + 8 * 1024 * 1024 {
                tracing::warn!(
                    "Skipping DFlash 1-bit lm_head screen (free {:.2} GiB too tight for {:.1} MiB)",
                    free as f64 / (1024.0 * 1024.0 * 1024.0),
                    w_sign_bytes as f64 / (1024.0 * 1024.0),
                );
                return Ok(());
            }
        }
        let t0 = std::time::Instant::now();
        let w_sign = DevBuf::alloc(w_sign_bytes)?;
        let row_scale = DevBuf::alloc(n_vocab * 4)?;
        let col_abs = DevBuf::alloc(6656 * 4)?;
        let h_bits = DevBuf::alloc(3 * 16 * 26 * 32 * 8)?;
        let h_alpha = DevBuf::alloc(3 * 128 * 4)?;
        let cand_ids = DevBuf::alloc(128 * 4096 * 4)?;
        let cand_vals = DevBuf::alloc(128 * 4096 * 4)?;
        let stream = eng.stream.raw;
        unsafe {
            cuda_check(cudaMemsetAsync(row_scale.ptr, 0, n_vocab * 4, stream), "screen row_scale zero")?;
            cuda_check(cudaMemsetAsync(col_abs.ptr, 0, 6656 * 4, stream), "screen col_abs zero")?;
            match src {
                ScreenSrc::Qe(q) => glimmer_dflash_screen_pack_q4tcqe(
                    q.w.ptr, q.os.ptr, q.grid.as_ptr(),
                    w_sign.ptr, row_scale.as_mut_ptr(), col_abs.as_mut_ptr(),
                    n_vocab as i32, stream,
                ),
                ScreenSrc::Iq4Xs(m) => glimmer_dflash_screen_pack_iq4xs(
                    m.data.ptr,
                    w_sign.ptr, row_scale.as_mut_ptr(), col_abs.as_mut_ptr(),
                    n_vocab as i32, stream,
                ),
                ScreenSrc::Iq3S(m) => glimmer_dflash_screen_pack_iq3s(
                    m.data.ptr,
                    w_sign.ptr, row_scale.as_mut_ptr(), col_abs.as_mut_ptr(),
                    n_vocab as i32, stream,
                ),
            }
            // No sync here: the memset/pack kernels are ordered on `stream`
            // before the next consumer (`enqueue_draft_block_batch`, via
            // graph capture or direct enqueue, on the same stream), and no
            // host code reads the packed buffers. Syncing would only stall
            // the first draft step for no ordering gain.
        }
        let kind_label = match src {
            ScreenSrc::Qe(_) => "Q4TC_QE",
            ScreenSrc::Iq4Xs(_) => "IQ4_XS",
            ScreenSrc::Iq3S(_) => "IQ3_S",
        };
        tracing::debug!(
            "Packed DFlash 1-bit bmma screen head [{}] ({:.1} MiB, V_cand={}) in {:.2} ms",
            kind_label,
            (w_sign_bytes + n_vocab * 4 + 6656 * 4) as f64 / (1024.0 * 1024.0),
            1024 * lmhead_screen_c_per_warp(),
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        *guard = Some(LmHeadScreen {
            output_ptr: out_ptr,
            n_vocab,
            w_sign,
            row_scale,
            col_abs,
            h_bits,
            h_alpha,
            cand_ids,
            cand_vals,
            dense_ids: DevBuf::alloc(128 * DF_TOP_K * 4)?,
            dense_vals: DevBuf::alloc(128 * DF_TOP_K * 4)?,
        });
        Ok(())
    }
    pub(super) fn enqueue_draft_block_batch(
        &self,
        eng: &GlimmerEngine,
        batch_size: usize,
        block_len: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let m = batch_size * block_len;
        let m_pad = m.div_ceil(8) * 8;
        let kq_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();
        let dyn_data = self.dyn_buf.ptr as *mut f32;
        let prof_ops = prof_draft_ops_enabled();
        let mut op_last = std::time::Instant::now();
        macro_rules! pmark {
            ($name:expr) => {
                if prof_ops {
                    let _ = cudaStreamSynchronize(stream);
                    let now = std::time::Instant::now();
                    eprintln!("PROF_DOP {} {:.3}", $name, (now - op_last).as_secs_f64() * 1000.0);
                    op_last = now;
                }
            };
        }

        unsafe {
            match &eng.backend {
                ModelBackend::Q4Tc(w) => {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_embd_raw");
                    glimmer_dflash_embd_raw(
                        w.tok_embd.qs.ptr,
                        w.tok_embd.sm.ptr,
                        self.tokens_dev.as_ptr(),
                        self.hidden.ptr,
                        m as i32,
                        stream,
                    );
                }
                ModelBackend::MixedIq(w) => {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_embd_bf16_raw");
                    glimmer_dflash_embd_bf16_raw(
                        w.tok_embd_bf16.dev_ptr,
                        self.tokens_dev.as_ptr(),
                        self.hidden.ptr,
                        m as i32,
                        stream,
                    );
                }
            }
            pmark!("embd");

            for il in 0..self.cfg.n_layer {
                let layer = &self.layers[il];

                crate::cuda::trace_operation("launch", "glimmer_dflash_rmsnorm_f16");
                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.attn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                let attn_dyn_f16 = match &layer.attn_conv_proj {
                    ConvProjWeights::F16(buf) => {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_f16_gemm");
                        glimmer_dflash_f16_gemm(buf.ptr, self.norm_buf.ptr, dyn_data, m as i32, 1664, 6656, stream);
                        false
                    }
                    ConvProjWeights::Qe(q) => {
                        crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                        glimmer_quant_half_to_qe(
                            self.norm_buf.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                            self.act_scales.as_mut_ptr(), m as i32, 6656, m_pad as i32, stream,
                        );
                        self.launch_q4tc_qe(q, self.dyn_buf.ptr, m, m_pad, stream);
                        true
                    }
                };
                self.conv_side0_to_activations_ex(
                    &layer.qkv, self.norm_buf.ptr, &layer.attn_conv_base, attn_dyn_f16, m, m_pad, block_len, stream,
                );
                pmark!("L_pre_qkv");
                self.launch_draft_mat(&layer.qkv, self.qkv_buf.ptr, m, m_pad, stream);
                pmark!("L_qkv_mm");

                crate::cuda::trace_operation("launch", "glimmer_dflash_noise_qk_rope");
                glimmer_dflash_noise_qk_rope(
                    self.qkv_buf.ptr, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    self.pos_dev.as_ptr(), m as i32, self.cfg.rope_freq_base, self.cfg.rms_eps, stream,
                );
                pmark!("L_qkrope");

                crate::cuda::trace_operation("launch", "glimmer_dflash_bidir_attn");
                glimmer_dflash_bidir_attn(
                    self.qkv_buf.ptr, self.ring_k.ptr, self.ring_v.ptr,
                    self.slot_dev.as_ptr(), self.ctx_len_dev.as_ptr(), self.ctx_beg_dev.as_ptr(),
                    self.attn_part_o.as_mut_ptr(), self.attn_part_l.as_mut_ptr(),
                    self.attn_out.ptr, m as i32, block_len as i32, il as i32, kq_scale, stream,
                );
                pmark!("L_attn");

                if layer.wo.is_qe() {
                    crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                    glimmer_quant_half_to_qe(
                        self.attn_out.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                        self.act_scales.as_mut_ptr(), m as i32, 4096, m_pad as i32, stream,
                    );
                } else if layer.wo.is_q4tc() {
                    crate::cuda::trace_operation("launch", "glimmer_quant_half_to_q8");
                    glimmer_quant_half_to_q8(
                        self.attn_out.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                        self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                        m as i32, 4096, 1, 16, m_pad as i32, stream,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_quant_half_to_q4kqe");
                    glimmer_quant_half_to_q4kqe(
                        self.attn_out.ptr, self.act_xq.ptr, self.xs32_ptr(),
                        self.act_scales.as_mut_ptr(), m as i32, 4096, m_pad as i32, stream,
                    );
                }
                self.launch_draft_mat(&layer.wo, self.proj_out.ptr, m, m_pad, stream);
                pmark!("L_attn_quant_wo");

                if attn_dyn_f16 {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side1_add_h");
                    glimmer_dflash_conv_side1_add_h(
                        self.proj_out.ptr, self.dyn_buf.ptr, layer.attn_conv_base.ptr as *const f32,
                        self.hidden.ptr, m as i32, block_len as i32, stream,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side1_add");
                    glimmer_dflash_conv_side1_add(
                        self.proj_out.ptr, dyn_data, layer.attn_conv_base.ptr as *const f32,
                        self.hidden.ptr, m as i32, block_len as i32, stream,
                    );
                }
                pmark!("L_attn_side1");

                crate::cuda::trace_operation("launch", "glimmer_dflash_rmsnorm_f16");
                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.ffn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                let ffn_dyn_f16 = match &layer.ffn_conv_proj {
                    ConvProjWeights::F16(buf) => {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_f16_gemm");
                        glimmer_dflash_f16_gemm(buf.ptr, self.norm_buf.ptr, dyn_data, m as i32, 1664, 6656, stream);
                        false
                    }
                    ConvProjWeights::Qe(q) => {
                        crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                        glimmer_quant_half_to_qe(
                            self.norm_buf.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                            self.act_scales.as_mut_ptr(), m as i32, 6656, m_pad as i32, stream,
                        );
                        self.launch_q4tc_qe(q, self.dyn_buf.ptr, m, m_pad, stream);
                        true
                    }
                };
                self.conv_side0_to_activations_ex(
                    &layer.ffn_gu, self.norm_buf.ptr, &layer.ffn_conv_base, ffn_dyn_f16, m, m_pad, block_len, stream,
                );
                pmark!("L_ffn_pre");
                self.launch_draft_mat(&layer.ffn_gu, self.ffn_gu.ptr, m, m_pad, stream);
                pmark!("L_ffn_gu");

                if layer.ffn_down.is_qe() {
                    crate::cuda::trace_operation("launch", "glimmer_swiglu_to_qe");
                    glimmer_swiglu_to_qe(
                        self.ffn_gu.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                        self.act_scales.as_mut_ptr(), m as i32, m_pad as i32, std::ptr::null_mut(), stream,
                    );
                } else if layer.ffn_down.is_q4tc() {
                    crate::cuda::trace_operation("launch", "glimmer_swiglu_to_q8");
                    glimmer_swiglu_to_q8(
                        self.ffn_gu.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                        self.act_scales.as_mut_ptr(), self.act_sums.ptr, m as i32, m_pad as i32, stream,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_swiglu_to_q4kqe");
                    glimmer_swiglu_to_q4kqe(
                        self.ffn_gu.ptr, self.act_xq.ptr, self.xs32_ptr(),
                        self.act_scales.as_mut_ptr(), m as i32, m_pad as i32,
                        std::ptr::null_mut(), stream,
                    );
                }
                self.launch_draft_mat(&layer.ffn_down, self.proj_out.ptr, m, m_pad, stream);
                pmark!("L_ffn_down");

                if ffn_dyn_f16 {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side1_add_h");
                    glimmer_dflash_conv_side1_add_h(
                        self.proj_out.ptr, self.dyn_buf.ptr, layer.ffn_conv_base.ptr as *const f32,
                        self.hidden.ptr, m as i32, block_len as i32, stream,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side1_add");
                    glimmer_dflash_conv_side1_add(
                        self.proj_out.ptr, dyn_data, layer.ffn_conv_base.ptr as *const f32,
                        self.hidden.ptr, m as i32, block_len as i32, stream,
                    );
                }
                pmark!("L_ffn_side1");
            }

            // Skip ALL B anchor rows (for BOTH B==1 and B>1!) -> saves 12.5-25% of selector + lm_head + topk!
            let out_rows = batch_size * (block_len - 1);
            let out_pad = out_rows.div_ceil(8) * 8;

            crate::cuda::trace_operation("launch", "glimmer_dflash_rmsnorm_non_anchor_f16");
            glimmer_dflash_rmsnorm_non_anchor_f16(
                self.hidden.ptr, self.output_norm.as_ptr(), self.norm_buf.ptr,
                batch_size as i32, block_len as i32, self.cfg.rms_eps, stream,
            );
            crate::cuda::trace_operation("launch", "glimmer_dflash_f16_gemm");
            glimmer_dflash_f16_gemm(
                self.selector_hidden.ptr, self.norm_buf.ptr, self.gate_buf.as_mut_ptr(),
                out_rows as i32, DF_RANK as i32, 6656, stream,
            );
            pmark!("H_selector_f16");
            let used_screen = if out_rows <= 128 && lmhead_screen_enabled() {
                let c_per_warp = if out_rows <= 16 { lmhead_screen_c_per_warp() } else { 1 };
                match &eng.backend {
                    ModelBackend::Q4Tc(w) => {
                        if let WeightMat::Qe(q) = &w.output {
                            let guard = self.lm_screen.lock().unwrap();
                            if let Some(sc) = guard.as_ref().filter(|s| s.output_ptr == q.w.ptr as usize && s.n_vocab == eng.cfg().n_vocab) {
                                crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                                glimmer_quant_half_to_qe(
                                    self.norm_buf.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                                    self.act_scales.as_mut_ptr(), out_rows as i32, 6656, out_pad as i32, stream,
                                );
                                crate::cuda::trace_operation("launch", "glimmer_q4tcqe_matmul");
                                glimmer_q4tcqe_matmul(
                                    q.w.ptr, q.os.ptr, q.grid.ptr,
                                    self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_ptr(),
                                    eng.scratch.logits_raw.ptr,
                                    out_rows as i32, SCREEN_DENSE_VOCAB as i32, 6656, out_pad as i32, stream,
                                );
                                crate::cuda::trace_operation("launch", "glimmer_logit_softcap_topk");
                                glimmer_logit_softcap_topk(
                                    eng.scratch.logits_raw.ptr,
                                    eng.scratch.topk_tmp_ids.as_mut_ptr(), eng.scratch.topk_tmp_vals.as_mut_ptr(),
                                    std::ptr::null_mut(), std::ptr::null_mut(),
                                    sc.dense_ids.as_mut_ptr(), sc.dense_vals.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    out_rows as i32, SCREEN_DENSE_VOCAB as i32, DF_TOP_K as i32,
                                    1.0, 0.0, stream,
                                );
                                crate::cuda::trace_operation("launch", "glimmer_dflash_screen_forward_q4tcqe");
                                glimmer_dflash_screen_forward_q4tcqe(
                                    sc.w_sign.ptr, sc.row_scale.as_ptr(), sc.col_abs.as_ptr(),
                                    q.w.ptr, q.os.ptr, q.grid.as_ptr(),
                                    self.norm_buf.ptr, sc.h_bits.ptr, sc.h_alpha.as_mut_ptr(),
                                    sc.cand_ids.as_mut_ptr(), sc.cand_vals.as_mut_ptr(),
                                    sc.dense_ids.as_ptr(), sc.dense_vals.as_ptr(),
                                    eng.scratch.topk_ids.as_mut_ptr(), eng.scratch.topk_vals.as_mut_ptr(),
                                    out_rows as i32, sc.n_vocab as i32, SCREEN_DENSE_VOCAB as i32, c_per_warp, stream,
                                );
                                true
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    ModelBackend::MixedIq(w) if matches!(w.output.kind, crate::iq::BlockKind::Iq4Xs | crate::iq::BlockKind::Iq3S) && w.output.rows >= SCREEN_DENSE_VOCAB && eng.scratch.max_batch >= out_pad => {
                        // IQ3_S stays at c_per_warp=1 (V_cand=1024) until a
                        // top-16 recall A/B vs full IQ3_S proves 2 at
                        // out_rows <= 16; IQ4_XS keeps the shared setting.
                        let c_per_warp = if w.output.kind == crate::iq::BlockKind::Iq3S { 1 } else { c_per_warp };
                        let guard = self.lm_screen.lock().unwrap();
                        if let Some(sc) = guard.as_ref().filter(|s| s.output_ptr == w.output.data.ptr as usize && s.n_vocab == eng.cfg().n_vocab) {
                            // Dense top-8K merge parity with the Q4TC_QE path
                            // (graph.rs:344-362): score the first
                            // SCREEN_DENSE_VOCAB ids exactly with the native
                            // IQ4_XS GEMM and reduce them to DF_TOP_K before
                            // the screen runs, so Stage 1 can skip them.
                            if out_rows >= 5 {
                                crate::cuda::trace_operation("launch", "glimmer_iq_qe_quant_half");
                                glimmer_iq_qe_quant_half(
                                    self.norm_buf.ptr,
                                    eng.scratch.act_xq.ptr,
                                    eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr,
                                    eng.scratch.act_scales.as_mut_ptr(),
                                    out_rows as i32,
                                    w.output.cols as i32,
                                    out_pad as i32,
                                    stream,
                                );
                                crate::cuda::trace_operation("launch", "glimmer_iq_qe_matmul");
                                glimmer_iq_qe_matmul(
                                    w.output.data.ptr,
                                    w.output.kind as i32,
                                    eng.scratch.act_xq.ptr,
                                    eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr,
                                    eng.scratch.act_scales.as_ptr(),
                                    eng.scratch.logits_raw.ptr,
                                    SCREEN_DENSE_VOCAB as i32,
                                    w.output.cols as i32,
                                    out_rows as i32,
                                    out_pad as i32,
                                    SCREEN_DENSE_VOCAB as i32,
                                    stream,
                                );
                            } else {
                                let sx32 = eng.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
                                let xsum16 = eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
                                crate::cuda::trace_operation("launch", "glimmer_iq_quant_half");
                                glimmer_iq_quant_half(
                                    self.norm_buf.ptr,
                                    eng.scratch.act_xq.ptr,
                                    sx32,
                                    xsum16,
                                    out_rows as i32,
                                    w.output.cols as i32,
                                    out_pad as i32,
                                    stream,
                                );
                                crate::cuda::trace_operation("launch", "glimmer_iq_matmul");
                                glimmer_iq_matmul(
                                    w.output.data.ptr,
                                    SCREEN_DENSE_VOCAB as i32,
                                    w.output.cols as i32,
                                    w.output.kind as i32,
                                    eng.scratch.act_xq.ptr,
                                    sx32,
                                    xsum16,
                                    eng.scratch.logits_raw.ptr,
                                    SCREEN_DENSE_VOCAB as i32,
                                    out_rows as i32,
                                    out_pad as i32,
                                    stream,
                                );
                            }
                            crate::cuda::trace_operation("launch", "glimmer_logit_softcap_topk");
                            glimmer_logit_softcap_topk(
                                eng.scratch.logits_raw.ptr,
                                eng.scratch.topk_tmp_ids.as_mut_ptr(), eng.scratch.topk_tmp_vals.as_mut_ptr(),
                                std::ptr::null_mut(), std::ptr::null_mut(),
                                sc.dense_ids.as_mut_ptr(), sc.dense_vals.as_mut_ptr(),
                                std::ptr::null_mut(),
                                out_rows as i32, SCREEN_DENSE_VOCAB as i32, DF_TOP_K as i32,
                                1.0, 0.0, stream,
                            );
                            if w.output.kind == crate::iq::BlockKind::Iq3S {
                                crate::cuda::trace_operation("launch", "glimmer_dflash_screen_forward_iq3s");
                                glimmer_dflash_screen_forward_iq3s(
                                    sc.w_sign.ptr, sc.row_scale.as_ptr(), sc.col_abs.as_ptr(),
                                    w.output.data.ptr,
                                    self.norm_buf.ptr, sc.h_bits.ptr, sc.h_alpha.as_mut_ptr(),
                                    sc.cand_ids.as_mut_ptr(), sc.cand_vals.as_mut_ptr(),
                                    sc.dense_ids.as_ptr(), sc.dense_vals.as_ptr(),
                                    eng.scratch.topk_ids.as_mut_ptr(), eng.scratch.topk_vals.as_mut_ptr(),
                                    out_rows as i32, sc.n_vocab as i32, SCREEN_DENSE_VOCAB as i32, c_per_warp, stream,
                                );
                            } else {
                                crate::cuda::trace_operation("launch", "glimmer_dflash_screen_forward_iq4xs");
                                glimmer_dflash_screen_forward_iq4xs(
                                    sc.w_sign.ptr, sc.row_scale.as_ptr(), sc.col_abs.as_ptr(),
                                    w.output.data.ptr,
                                    self.norm_buf.ptr, sc.h_bits.ptr, sc.h_alpha.as_mut_ptr(),
                                    sc.cand_ids.as_mut_ptr(), sc.cand_vals.as_mut_ptr(),
                                    sc.dense_ids.as_ptr(), sc.dense_vals.as_ptr(),
                                    eng.scratch.topk_ids.as_mut_ptr(), eng.scratch.topk_vals.as_mut_ptr(),
                                    out_rows as i32, sc.n_vocab as i32, SCREEN_DENSE_VOCAB as i32, c_per_warp, stream,
                                );
                            }
                            true
                        } else {
                            false
                        }
                    }
                    _ => false,
                }
            } else {
                false
            };

            if used_screen {
                pmark!("H_lmhead_screen");
            } else {
                match &eng.backend {
                    ModelBackend::Q4Tc(w) => {
                        match &w.output {
                            WeightMat::Qe(q) => {
                                crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                                glimmer_quant_half_to_qe(
                                    self.norm_buf.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                                    self.act_scales.as_mut_ptr(), out_rows as i32, 6656, out_pad as i32, stream,
                                );
                                self.launch_q4tc_qe(q, eng.scratch.logits_raw.ptr, out_rows, out_pad, stream);
                            }
                            WeightMat::Legacy(tc) => {
                                crate::cuda::trace_operation("launch", "glimmer_quant_half_to_q8");
                                glimmer_quant_half_to_q8(
                                    self.norm_buf.ptr,
                                    self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                                    out_rows as i32, 6656, 1, 26, out_pad as i32, stream,
                                );
                                self.launch_q4tc(tc, eng.scratch.logits_raw.ptr, out_rows, out_pad, stream);
                            }
                        }
                    }
                    ModelBackend::MixedIq(w) => {
                        debug_assert!(eng.scratch.max_batch >= out_pad);
                        if out_rows >= 5 {
                            crate::cuda::trace_operation("launch", "glimmer_iq_qe_quant_half");
                            glimmer_iq_qe_quant_half(
                                self.norm_buf.ptr,
                                eng.scratch.act_xq.ptr,
                                eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr,
                                eng.scratch.act_scales.as_mut_ptr(),
                                out_rows as i32,
                                6656,
                                out_pad as i32,
                                stream,
                            );
                            crate::cuda::trace_operation("launch", "glimmer_iq_qe_matmul");
                            glimmer_iq_qe_matmul(
                                w.output.data.ptr,
                                w.output.kind as i32,
                                eng.scratch.act_xq.ptr,
                                eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr,
                                eng.scratch.act_scales.as_ptr(),
                                eng.scratch.logits_raw.ptr,
                                w.output.rows as i32,
                                w.output.cols as i32,
                                out_rows as i32,
                                out_pad as i32,
                                w.output.rows as i32,
                                stream,
                            );
                        } else {
                            let sx32 = eng.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
                            let xsum16 = eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
                            crate::cuda::trace_operation("launch", "glimmer_iq_quant_half");
                            glimmer_iq_quant_half(
                                self.norm_buf.ptr,
                                eng.scratch.act_xq.ptr,
                                sx32,
                                xsum16,
                                out_rows as i32,
                                6656,
                                out_pad as i32,
                                stream,
                            );
                            crate::cuda::trace_operation("launch", "glimmer_iq_matmul");
                            glimmer_iq_matmul(
                                w.output.data.ptr,
                                w.output.rows as i32,
                                w.output.cols as i32,
                                w.output.kind as i32,
                                eng.scratch.act_xq.ptr,
                                sx32,
                                xsum16,
                                eng.scratch.logits_raw.ptr,
                                w.output.rows as i32,
                                out_rows as i32,
                                out_pad as i32,
                                stream,
                            );
                        }
                    }
                }

                pmark!("H_lmhead");
                crate::cuda::trace_operation("launch", "glimmer_logit_softcap_topk");
                glimmer_logit_softcap_topk(
                    eng.scratch.logits_raw.ptr,
                    eng.scratch.topk_tmp_ids.as_mut_ptr(), eng.scratch.topk_tmp_vals.as_mut_ptr(),
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    eng.scratch.topk_ids.as_mut_ptr(), eng.scratch.topk_vals.as_mut_ptr(),
                    std::ptr::null_mut(),
                    out_rows as i32, eng.cfg().n_vocab as i32, DF_TOP_K as i32,
                    1.0, 0.0, stream,
                );
                pmark!("H_topk");
            }

            crate::cuda::trace_operation("launch", "glimmer_dflash_selector_lattice");
            glimmer_dflash_selector_lattice(
                self.tokens_dev.as_ptr(),
                eng.scratch.topk_ids.as_ptr(),
                eng.scratch.topk_vals.as_ptr(),
                self.gate_buf.as_ptr(),
                self.selector_prev_dev.ptr,
                self.selector_next_dev.ptr,
                self.lattice_scores_dev.as_mut_ptr(),
                batch_size as i32,
                block_len as i32,
                stream,
            );
            pmark!("H_lattice");
            let _ = op_last;
        }
        Ok(())
    }

}
