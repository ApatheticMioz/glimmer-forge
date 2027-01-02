//! `enqueue_forward_q4tc`: Profile 1 Q4TC forward pass, including LoRA
//! slice application. The per-layer loop lives in `q4tc_layers`.

use crate::config::ModelConfig;
use crate::ffi::*;
use crate::weights::{TargetWeights, WeightMat};
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::OnceLock;

use super::GlimmerEngine;

/// Cached `GLIMMER_PROF_SKIP_ATTN` presence check. The env lookup runs
/// once per process (first forward); the hot path only reads the cached
/// bool. Semantics preserved exactly: any set value (even `"0"`) counts,
/// matching the previous `var_os(...).is_some()` check.
fn prof_skip_attn() -> bool {
    static PROF_SKIP_ATTN: OnceLock<bool> = OnceLock::new();
    *PROF_SKIP_ATTN.get_or_init(|| std::env::var_os("GLIMMER_PROF_SKIP_ATTN").is_some())
}

pub(crate) struct Q4tcLayerCtx<'a> {
    pub weights: &'a TargetWeights,
    pub cfg: &'a ModelConfig,
    pub m: usize,
    pub m_pad: usize,
    pub max_kv_len: usize,
    pub logit_rows: usize,
    pub capture_taps: bool,
    pub is_causal_prefill: bool,
    pub page_off_prefill: i32,
    pub stage_pos0: i32,
    pub kv_group_size: i32,
    pub use_w8a8: bool,
    pub use_qe: bool,
    pub kq_scale: f32,
    pub max_splits_now: usize,
    pub tap_t0: i32,
    pub skip_attn: bool,
}

impl GlimmerEngine {

    pub(crate) fn enqueue_forward_q4tc(
        &self,
        weights: &TargetWeights,
        m: usize,
        max_kv_len: usize,
        logit_rows: usize,
        capture_taps: bool,
        is_causal_prefill: bool,
        page_off_prefill: i32,
        stage_pos0: i32,
        kv_group_size: i32,
        vis_embds_ptr: *const c_void,
        need_lse: bool,
    ) -> Result<()> {
        let cfg = &weights.cfg;
        let m_pad = m.div_ceil(8) * 8;
        crate::cuda::trace_launch(
            if is_causal_prefill { "forward_q4tc_prefill" } else { "forward_q4tc_decode" },
            (0, 0, 0),
            (0, 0, 0),
            0,
            self.stream.raw,
            m as u32,
            m_pad as u32,
            0,
            0,
            max_kv_len as u32,
        );
        let kq_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
        let tap_t0 = (m - m.min(self.scratch.taps_rows)) as i32;
        let skip_attn = prof_skip_attn();
        let use_w8a8 = m >= 768 && self.scratch.w8a8_w_i8.is_some();
        let use_qe = matches!(weights.layers[0].qkvg, WeightMat::Qe(_));
        if use_w8a8 && use_qe {
            bail!("GLIMMER_W8A8=1 requires GLIMMER_QE=0 (cannot combine W8A8 with QE-repacked weights)");
        }

        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_precompute_rope");
            glimmer_precompute_rope(
                self.scratch.cur_meta_ptr(),
                self.scratch.rope_tab.ptr,
                m as i32,
                cfg.rope_freq_base,
                self.stream.raw,
            );
            // 1. Token (or Vision) embedding + unit RMSNorm
            crate::cuda::trace_operation("launch", "glimmer_embd_lookup_rmsnorm");
            glimmer_embd_lookup_rmsnorm(
                weights.tok_embd.qs.ptr,
                weights.tok_embd.sm.ptr,
                self.scratch.cur_tokens_ptr(),
                vis_embds_ptr,
                self.scratch.residual.ptr,
                m as i32,
                cfg.rms_eps,
                self.stream.raw,
            );

            // 2. 52 Transformer Layers
            if !use_w8a8 {
                if use_qe {
                    // Slice 2.2b: layer 0 qkvg LoRA reads x_buf from the
                    // fused WRITE_LORA_X write below; q4tc_layers skips the
                    // redundant rmsnorm_f16 on the QE path.
                    let lora0_x = match &self.lora {
                        Some(l) if l.layers[0].qkvg.is_some() => l.x_buf.ptr,
                        _ => std::ptr::null_mut(),
                    };
                    crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_qe");
                    glimmer_rmsnorm_to_qe(
                        self.scratch.residual.ptr,
                        weights.layers[0].attn_norm_f16.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.ptr,
                        self.scratch.act_scales.as_mut_ptr(),
                        m as i32,
                        m_pad as i32,
                        cfg.rms_eps,
                        lora0_x,
                        self.stream.raw,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_q8");
                    glimmer_rmsnorm_to_q8(
                        self.scratch.residual.ptr,
                        weights.layers[0].attn_norm.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr(),
                        self.scratch.act_sums.ptr,
                        m as i32,
                        m_pad as i32,
                        cfg.rms_eps,
                        self.stream.raw,
                    );
                }
            }

        let ctx = Q4tcLayerCtx {
            weights,
            cfg,
            m,
            m_pad,
            max_kv_len,
            logit_rows,
            capture_taps,
            is_causal_prefill,
            page_off_prefill,
            stage_pos0,
            kv_group_size,
            use_w8a8,
            use_qe,
            kq_scale,
            max_splits_now,
            tap_t0,
            skip_attn,
        };
        self.enqueue_q4tc_layers(&ctx)?;
            if logit_rows > 0 {
                // The final layer fused the output_norm quantization into
                // act_xq only when logit_rows == m && !use_w8a8 (see
                // q4tc_layers); in every other case residual is left clean
                // and the helper norms the trailing logit_rows rows itself.
                let already_normed = logit_rows == m && !use_w8a8;
                self.enqueue_lm_head_slice(m - logit_rows, logit_rows, m, already_normed, need_lse)?;
            }
        }
        Ok(())
    }
}
