//! CUDA graph capture/replay enqueue for the DFlash draft block.

use super::{DF_RANK, DF_TOP_K, DFlash2Drafter};
use crate::cuda::cudaStreamSynchronize;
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

impl DFlash2Drafter {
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

                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.attn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                glimmer_dflash_f16_gemm(
                    layer.attn_conv_proj.ptr, self.norm_buf.ptr, dyn_data,
                    m as i32, 1664, 6656, stream,
                );
                self.conv_side0_to_activations(
                    &layer.qkv, self.norm_buf.ptr, &layer.attn_conv_base, m, m_pad, block_len, stream,
                );
                pmark!("L_pre_qkv");
                self.launch_draft_mat(&layer.qkv, self.qkv_buf.ptr, m, m_pad, stream);
                pmark!("L_qkv_mm");

                glimmer_dflash_noise_qk_rope(
                    self.qkv_buf.ptr, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    self.pos_dev.as_ptr(), m as i32, self.cfg.rope_freq_base, self.cfg.rms_eps, stream,
                );
                pmark!("L_qkrope");

                glimmer_dflash_bidir_attn(
                    self.qkv_buf.ptr, self.ring_k.ptr, self.ring_v.ptr,
                    self.slot_dev.as_ptr(), self.ctx_len_dev.as_ptr(), self.ctx_beg_dev.as_ptr(),
                    self.attn_part_o.as_mut_ptr(), self.attn_part_l.as_mut_ptr(),
                    self.attn_out.ptr, m as i32, block_len as i32, il as i32, kq_scale, stream,
                );
                pmark!("L_attn");

                if layer.wo.is_qe() {
                    glimmer_quant_half_to_qe(
                        self.attn_out.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                        self.act_scales.as_mut_ptr(), m as i32, 4096, m_pad as i32, stream,
                    );
                } else if layer.wo.is_q4tc() {
                    glimmer_quant_half_to_q8(
                        self.attn_out.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                        self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                        m as i32, 4096, 1, 16, m_pad as i32, stream,
                    );
                } else {
                    self.quant_std_iq_half(self.attn_out.ptr, 4096, m, m_pad, stream);
                }
                self.launch_draft_mat(&layer.wo, self.proj_out.ptr, m, m_pad, stream);
                pmark!("L_attn_quant_wo");

                glimmer_dflash_conv_side1_add(
                    self.proj_out.ptr, dyn_data, layer.attn_conv_base.ptr as *const f32,
                    self.hidden.ptr, m as i32, block_len as i32, stream,
                );
                pmark!("L_attn_side1");

                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.ffn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                glimmer_dflash_f16_gemm(
                    layer.ffn_conv_proj.ptr, self.norm_buf.ptr, dyn_data,
                    m as i32, 1664, 6656, stream,
                );
                self.conv_side0_to_activations(
                    &layer.ffn_gu, self.norm_buf.ptr, &layer.ffn_conv_base, m, m_pad, block_len, stream,
                );
                pmark!("L_ffn_pre");
                self.launch_draft_mat(&layer.ffn_gu, self.ffn_gu.ptr, m, m_pad, stream);
                pmark!("L_ffn_gu");

                if layer.ffn_down.is_qe() {
                    glimmer_swiglu_to_qe(
                        self.ffn_gu.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                        self.act_scales.as_mut_ptr(), m as i32, m_pad as i32, stream,
                    );
                } else if layer.ffn_down.is_q4tc() {
                    glimmer_swiglu_to_q8(
                        self.ffn_gu.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                        self.act_scales.as_mut_ptr(), self.act_sums.ptr, m as i32, m_pad as i32, stream,
                    );
                } else {
                    self.swiglu_std_iq(self.ffn_gu.ptr, m, m_pad, stream);
                }
                self.launch_draft_mat(&layer.ffn_down, self.proj_out.ptr, m, m_pad, stream);
                pmark!("L_ffn_down");

                glimmer_dflash_conv_side1_add(
                    self.proj_out.ptr, dyn_data, layer.ffn_conv_base.ptr as *const f32,
                    self.hidden.ptr, m as i32, block_len as i32, stream,
                );
                pmark!("L_ffn_side1");
            }

            // Skip ALL B anchor rows (for BOTH B==1 and B>1!) -> saves 12.5-25% of selector + lm_head + topk!
            let out_rows = batch_size * (block_len - 1);
            let out_pad = out_rows.div_ceil(8) * 8;

            glimmer_dflash_rmsnorm_non_anchor_f16(
                self.hidden.ptr, self.output_norm.as_ptr(), self.norm_buf.ptr,
                batch_size as i32, block_len as i32, self.cfg.rms_eps, stream,
            );
            glimmer_dflash_f16_gemm(
                self.selector_hidden.ptr, self.norm_buf.ptr, self.gate_buf.as_mut_ptr(),
                out_rows as i32, DF_RANK as i32, 6656, stream,
            );
            pmark!("H_selector_f16");
            if let Some(screen) = &self.screen {
                screen.forward(eng, self.norm_buf.ptr, out_rows, out_pad, stream);
                pmark!("H_lmhead_screen_topk");
            } else {
                match &eng.backend {
                    ModelBackend::Q4Tc(w) => {
                        match &w.output {
                            WeightMat::Qe(q) => {
                                glimmer_quant_half_to_qe(
                                    self.norm_buf.ptr, self.act_xq.ptr, self.act_ratios.ptr,
                                    self.act_scales.as_mut_ptr(), out_rows as i32, 6656, out_pad as i32, stream,
                                );
                                self.launch_q4tc_qe(q, eng.scratch.logits_raw.ptr, out_rows, out_pad, stream);
                            }
                            WeightMat::Legacy(tc) => {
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
                        let sx32 = eng.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
                        let xsum16 = eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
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

                pmark!("H_lmhead");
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
