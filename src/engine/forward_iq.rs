//! `enqueue_forward_mixed_iq`: Profile 2 MixedIq forward pass.

use crate::ffi::*;
use crate::iq::{BlockKind, MixedIqWeights};
use anyhow::Result;
use std::ffi::c_void;

use super::GlimmerEngine;

use super::IQ_W8A8_MIN_M;
impl GlimmerEngine {

    pub(crate) fn enqueue_forward_mixed_iq(
        &self,
        mixed: &MixedIqWeights,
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
        let cfg = &mixed.cfg;
        let m_pad = m.div_ceil(8) * 8;
        crate::cuda::trace_launch(
            if is_causal_prefill { "forward_iq_prefill" } else { "forward_iq_decode" },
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
        let sx32 = self.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
        let xsum16 = self.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let qkvg_stride = q_dim * 2 + kv_dim * 2;
        let gu_stride = cfg.n_ff * 2;
        let tap_t0 = (m - m.min(self.scratch.taps_rows)) as i32;
        let use_iq_w8a8 = m >= IQ_W8A8_MIN_M && self.scratch.w8a8_w_i8.is_some();
        // Single-pass IQ-QE for every `BlockKind`, M = 5..=255 when
        // W8A8 scratch is present. No `w8a8_x_i8` guard: QE
        // activations live in `act_xq` (`max_m_pad * 19968` B),
        // `iq_xsum16` as `xs8`, and the first `m_pad` entries of
        // `act_scales` as `sx`, so IQ-QE runs at any M when
        // `GLIMMER_IQ_W8A8=0` (then `use_iq_w8a8` is false). M = 1..=4
        // keep the legacy `glimmer_iq_*` GEMV path below.
        let use_iq_qe = !use_iq_w8a8 && m >= 5;

        unsafe {
            if use_iq_qe {
                // Quantize once, directly into (act_xq, iq_xsum16 as
                // xs8, act_scales as sx); vis_embds_f16 is forwarded.
                crate::cuda::trace_operation("launch", "glimmer_iq_qe_embd_rmsnorm");
                glimmer_iq_qe_embd_rmsnorm(
                    mixed.tok_embd_bf16.dev_ptr,
                    self.scratch.cur_tokens_ptr(),
                    vis_embds_ptr,
                    mixed.layers[0].attn_norm.as_ptr(),
                    self.scratch.residual.ptr,
                    self.iq_qe_xq_ptr(),
                    self.iq_qe_xs8_ptr(),
                    self.iq_qe_sx_ptr(),
                    m as i32,
                    m_pad as i32,
                    cfg.rms_eps,
                    self.stream.raw,
                );
            } else {
                crate::cuda::trace_operation("launch", "glimmer_iq_embd_rmsnorm");
                glimmer_iq_embd_rmsnorm(
                    mixed.tok_embd_bf16.dev_ptr,
                    self.scratch.cur_tokens_ptr(),
                    vis_embds_ptr,
                    mixed.layers[0].attn_norm.as_ptr(),
                    self.scratch.residual.ptr,
                    self.scratch.act_xq.ptr,
                    sx32,
                    xsum16,
                    m as i32,
                    m_pad as i32,
                    cfg.rms_eps,
                    self.stream.raw,
                );
            }

            for il in 0..cfg.n_layer {
                let layer = &mixed.layers[il];

                let q_ptr = self.scratch.qkvg.ptr;
                let k_ptr = (self.scratch.qkvg.ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                let v_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + kv_dim) * 2) as *mut c_void;
                let g_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + 2 * kv_dim) * 2) as *mut c_void;
                if use_iq_qe {
                    self.launch_iq_qe(&layer.attn_q, q_ptr, qkvg_stride, m, m_pad);
                    if layer.attn_k.kind == BlockKind::Q8_0
                        && layer.attn_v.kind == BlockKind::Q8_0
                    {
                        self.launch_iq_qe_q8_kv_pair(
                            &layer.attn_k, &layer.attn_v, k_ptr, v_ptr, qkvg_stride, m, m_pad,
                        );
                    } else {
                        self.launch_iq_qe(&layer.attn_k, k_ptr, qkvg_stride, m, m_pad);
                        self.launch_iq_qe(&layer.attn_v, v_ptr, qkvg_stride, m, m_pad);
                    }
                    self.launch_iq_qe(&layer.attn_gate, g_ptr, qkvg_stride, m, m_pad);
                } else if use_iq_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_iq_qkvg_matmul");
                    glimmer_w8a8_iq_qkvg_matmul(
                        layer.attn_q.data.ptr, layer.attn_q.rows as i32, layer.attn_q.kind as i32,
                        layer.attn_k.data.ptr, layer.attn_k.rows as i32, layer.attn_k.kind as i32,
                        layer.attn_v.data.ptr, layer.attn_v.rows as i32, layer.attn_v.kind as i32,
                        layer.attn_gate.data.ptr, layer.attn_gate.rows as i32, layer.attn_gate.kind as i32,
                        cfg.n_embd as i32,
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_ptr(),
                        self.scratch.w8a8_w_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_w_scale.as_ref().unwrap().as_mut_ptr(),
                        self.scratch.w8a8_c_i32.as_ref().unwrap().ptr,
                        self.scratch.qkvg.ptr,
                        qkvg_stride as i32,
                        m as i32,
                        self.scratch.w8a8_c_budget as i32,
                        self.stream.raw,
                    );
                } else if layer.attn_k.kind == BlockKind::Q8_0 && layer.attn_v.kind == BlockKind::Q8_0 {
                    self.launch_iq(&layer.attn_q, q_ptr, qkvg_stride, m, m_pad);
                    if m == 1 {
                        crate::cuda::trace_operation("launch", "glimmer_iq_q8_kv_pair_m1");
                        glimmer_iq_q8_kv_pair_m1(
                            layer.attn_k.data.ptr,
                            layer.attn_v.data.ptr,
                            kv_dim as i32,
                            cfg.n_embd as i32,
                            self.scratch.act_xq.ptr,
                            sx32,
                            k_ptr,
                            v_ptr,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_iq_q8_kv_pair_mma");
                        glimmer_iq_q8_kv_pair_mma(
                            layer.attn_k.data.ptr,
                            layer.attn_v.data.ptr,
                            kv_dim as i32,
                            cfg.n_embd as i32,
                            self.scratch.act_xq.ptr,
                            sx32,
                            k_ptr,
                            v_ptr,
                            qkvg_stride as i32,
                            m as i32,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    }
                    self.launch_iq(&layer.attn_gate, g_ptr, qkvg_stride, m, m_pad);
                } else {
                    self.launch_iq(&layer.attn_q, q_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_k, k_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_v, v_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_gate, g_ptr, qkvg_stride, m, m_pad);
                }

                let pool_ptr = if layer.is_swa {
                    self.kv.swa_pool.ptr
                } else {
                    self.kv.global_pool.ptr
                };
                let n_pool_layers = if layer.is_swa {
                    self.kv.n_swa_layers
                } else {
                    self.kv.n_global_layers
                };
                let pool_lidx = self.kv.layer_to_pool_idx[il];

                let use_swa_stage = layer.is_swa && is_causal_prefill && m > 64;
                let store_pool_ptr = if use_swa_stage {
                    self.scratch.fa8_scratch.ptr
                } else {
                    pool_ptr
                };
                let store_swa_mode = if use_swa_stage { 2 } else if layer.is_swa { 1 } else { 0 };

                crate::cuda::trace_operation("launch", "glimmer_qk_norm_rope_kv_store");
                glimmer_qk_norm_rope_kv_store(
                    self.scratch.qkvg.ptr,
                    layer.q_norm.as_ptr(),
                    layer.k_norm.as_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.q_buf.ptr,
                    store_pool_ptr,
                    m as i32,
                    store_swa_mode,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    cfg.rope_freq_base,
                    cfg.rms_eps,
                    self.kv.swa_q4(),
                    self.stream.raw,
                );

                crate::cuda::trace_operation("launch", "glimmer_paged_attn");
                glimmer_paged_attn(
                    self.scratch.q_buf.ptr,
                    pool_ptr,
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.part_o.as_mut_ptr(),
                    self.scratch.part_l.as_mut_ptr(),
                    self.scratch.fa8_scratch.ptr,
                    if layer.is_swa { stage_pos0 } else { page_off_prefill },
                    is_causal_prefill as i32,
                    kv_group_size,
                    self.scratch.attn_out.ptr,
                    m as i32,
                    max_kv_len as i32,
                    max_splits_now as i32,
                    layer.is_swa as i32,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    kq_scale,
                    self.kv.swa_q4(),
                    self.stream.raw,
                );

                if use_swa_stage {
                    crate::cuda::trace_operation("launch", "glimmer_swa_commit_stage");
                    glimmer_swa_commit_stage(
                        self.scratch.fa8_scratch.ptr,
                        self.kv.swa_pool.ptr,
                        self.scratch.cur_meta_ptr(),
                        m as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                }

                if use_iq_qe {
                    crate::cuda::trace_operation("launch", "glimmer_iq_qe_attn_gate");
                    glimmer_iq_qe_attn_gate(
                        self.scratch.attn_out.ptr,
                        self.scratch.qkvg.ptr,
                        self.iq_qe_xq_ptr(),
                        self.iq_qe_xs8_ptr(),
                        self.iq_qe_sx_ptr(),
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq_qe(&layer.wo, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                } else if use_iq_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, q_dim as i32, 0.0, 2, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.wo, self.scratch.proj_out.ptr, cfg.n_embd, 0, m);
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_iq_attn_gate");
                    glimmer_iq_attn_gate(
                        self.scratch.attn_out.ptr,
                        self.scratch.qkvg.ptr,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq(&layer.wo, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                }

                if use_iq_qe {
                    crate::cuda::trace_operation("launch", "glimmer_iq_qe_post_norm_add");
                    glimmer_iq_qe_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_attn_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        std::ptr::null_mut(),
                        layer.ffn_norm.as_ptr(),
                        self.iq_qe_xq_ptr(),
                        self.iq_qe_xs8_ptr(),
                        self.iq_qe_sx_ptr(),
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_iq_post_norm_add");
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_attn_norm.as_ptr(),
                        if use_iq_w8a8 { std::ptr::null() } else { layer.ffn_norm.as_ptr() },
                        self.scratch.residual.ptr,
                        std::ptr::null_mut(),
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                }

                let gu_g_ptr = self.scratch.ffn_gu.ptr;
                let gu_u_ptr = (self.scratch.ffn_gu.ptr as *mut u8).add(cfg.n_ff * 2) as *mut c_void;
                if use_iq_qe {
                    self.launch_iq_qe(&layer.ffn_gate, gu_g_ptr, gu_stride, m, m_pad);
                    self.launch_iq_qe(&layer.ffn_up, gu_u_ptr, gu_stride, m, m_pad);
                } else if use_iq_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.ffn_gate, self.scratch.ffn_gu.ptr, gu_stride, 0, m);
                    self.launch_w8a8_iq(&layer.ffn_up, self.scratch.ffn_gu.ptr, gu_stride, cfg.n_ff, m);
                } else {
                    self.launch_iq(&layer.ffn_gate, gu_g_ptr, gu_stride, m, m_pad);
                    self.launch_iq(&layer.ffn_up, gu_u_ptr, gu_stride, m, m_pad);
                }
                if use_iq_qe {
                    crate::cuda::trace_operation("launch", "glimmer_iq_qe_swiglu");
                    glimmer_iq_qe_swiglu(
                        self.scratch.ffn_gu.ptr,
                        self.iq_qe_xq_ptr(),
                        self.iq_qe_xs8_ptr(),
                        self.iq_qe_sx_ptr(),
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq_qe(&layer.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                } else if use_iq_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, 0, m);
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_iq_swiglu");
                    glimmer_iq_swiglu(
                        self.scratch.ffn_gu.ptr,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq(&layer.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                }

                let tap_dst = if capture_taps {
                    match il {
                        1  => self.scratch.taps_buf.ptr,
                        13 => (self.scratch.taps_buf.ptr as *mut u8).add(cfg.n_embd * 2) as *mut c_void,
                        25 => (self.scratch.taps_buf.ptr as *mut u8).add(2 * cfg.n_embd * 2) as *mut c_void,
                        37 => (self.scratch.taps_buf.ptr as *mut u8).add(3 * cfg.n_embd * 2) as *mut c_void,
                        49 => (self.scratch.taps_buf.ptr as *mut u8).add(4 * cfg.n_embd * 2) as *mut c_void,
                        _  => std::ptr::null_mut(),
                    }
                } else {
                    std::ptr::null_mut()
                };

                if use_iq_qe {
                    if il + 1 < cfg.n_layer {
                        crate::cuda::trace_operation("launch", "glimmer_iq_qe_post_norm_add");
                        glimmer_iq_qe_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            mixed.layers[il + 1].attn_norm.as_ptr(),
                            self.iq_qe_xq_ptr(),
                            self.iq_qe_xs8_ptr(),
                            self.iq_qe_sx_ptr(),
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else if logit_rows == m {
                        crate::cuda::trace_operation("launch", "glimmer_iq_qe_post_norm_add");
                        glimmer_iq_qe_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            mixed.output_norm.as_ptr(),
                            self.iq_qe_xq_ptr(),
                            self.iq_qe_xs8_ptr(),
                            self.iq_qe_sx_ptr(),
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else if !tap_dst.is_null() {
                        crate::cuda::trace_operation("launch", "glimmer_iq_qe_post_norm_add");
                        glimmer_iq_qe_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            std::ptr::null(),
                            self.iq_qe_xq_ptr(),
                            self.iq_qe_xs8_ptr(),
                            self.iq_qe_sx_ptr(),
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add");
                        glimmer_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            m as i32,
                            cfg.post_norm_eps,
                            self.stream.raw,
                        );
                    }
                } else if il + 1 < cfg.n_layer {
                    crate::cuda::trace_operation("launch", "glimmer_iq_post_norm_add");
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        if use_iq_w8a8 { std::ptr::null() } else { mixed.layers[il + 1].attn_norm.as_ptr() },
                        self.scratch.residual.ptr,
                        tap_dst,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else if logit_rows == m {
                    crate::cuda::trace_operation("launch", "glimmer_iq_post_norm_add");
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        mixed.output_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        std::ptr::null_mut(),
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else if !tap_dst.is_null() {
                    crate::cuda::trace_operation("launch", "glimmer_iq_post_norm_add");
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        if use_iq_w8a8 { std::ptr::null() } else { mixed.layers[(il + 1).min(cfg.n_layer - 1)].attn_norm.as_ptr() },
                        self.scratch.residual.ptr,
                        tap_dst,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_post_norm_add");
                    glimmer_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        m as i32,
                        cfg.post_norm_eps,
                        self.stream.raw,
                    );
                }
            }

            if logit_rows > 0 {
                // The final layer fused the output_norm quantization into
                // act_xq only when logit_rows == m (see the last-layer
                // `logit_rows == m` branch above); otherwise residual is
                // left clean and the helper norms the trailing rows itself.
                self.enqueue_lm_head_slice(m - logit_rows, logit_rows, m, logit_rows == m, need_lse)?;
            }
        }
        Ok(())
    }
}
