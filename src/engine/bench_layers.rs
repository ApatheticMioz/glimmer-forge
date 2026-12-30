//! Per-layer launch helpers for the all-52-layer profiler (`bench_roofline`).
//!
//! Each helper launches the *active* forward path for one layer: MixedIq W8A8
//! (`w8a8_quant_act` + `w8a8_iq_qkvg_matmul` / `w8a8_iq_matmul`), Q4Tc W8A8,
//! Q4Tc/QE vs Legacy, Q8_0 K/V pair, and LoRA activation prep +
//! `apply_lora_group`. `bench_roofline::run_per_op_roofline` sums these
//! across `0..cfg.n_layer` with CUDA events.

use crate::ffi::*;
use crate::iq::{BlockKind, MixedMatrix};
use crate::weights::WeightMat;
use std::ffi::c_void;

use super::{GlimmerEngine, ModelBackend, MAX_TOPK};

impl GlimmerEngine {
    /// Bench GEMM bucket: legacy GEMV for M = 1..=4, IQ-QE for M >= 5
    /// (non-W8A8 only; callers keep the W8A8 branch separate). The
    /// legacy `glimmer_iq_matmul` dispatch aborts on M >= 5, so no
    /// bench bucket may call it there. Timing-only: quant producers
    /// are timed in their own buckets.
    fn bench_launch_iq(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, m: usize, m_pad: usize) {
        if m >= 5 {
            self.launch_iq_qe(mat, y_ptr, y_stride, m, m_pad);
        } else {
            self.launch_iq(mat, y_ptr, y_stride, m, m_pad);
        }
    }

    // ---- per-layer bucket launches (real active paths only) ----

    pub(crate) fn bench_qkvg(&self, il: usize, m: usize, m_pad: usize, w8a8: bool) {
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                let layer = &w.layers[il];
                let cfg = &w.cfg;
                let q_dim = cfg.n_head * cfg.head_dim;
                let kv_dim = cfg.n_head_kv * cfg.head_dim;
                let stride = q_dim * 2 + kv_dim * 2;
                unsafe {
                    if w8a8 {
                        glimmer_w8a8_quant_act(
                            self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                        );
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
                            self.scratch.qkvg.ptr, stride as i32, m as i32,
                            self.scratch.w8a8_c_budget as i32, self.stream.raw,
                        );
                    } else if layer.attn_k.kind == BlockKind::Q8_0 && layer.attn_v.kind == BlockKind::Q8_0 {
                        self.bench_launch_iq(&layer.attn_q, self.scratch.qkvg.ptr, stride, m, m_pad);
                        let k_ptr = (self.scratch.qkvg.ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                        let v_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + kv_dim) * 2) as *mut c_void;
                        let g_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + 2 * kv_dim) * 2) as *mut c_void;
                        if m == 1 {
                            glimmer_iq_q8_kv_pair_m1(
                                layer.attn_k.data.ptr, layer.attn_v.data.ptr, kv_dim as i32, cfg.n_embd as i32,
                                self.scratch.act_xq.ptr,
                                self.scratch.iq_sx32.as_ref().unwrap().as_ptr(),
                                k_ptr, v_ptr, m_pad as i32, self.stream.raw,
                            );
                        } else if m <= 4 {
                            // Legacy Q8 pair MMA: M = 2..=4 only.
                            glimmer_iq_q8_kv_pair_mma(
                                layer.attn_k.data.ptr, layer.attn_v.data.ptr, kv_dim as i32, cfg.n_embd as i32,
                                self.scratch.act_xq.ptr,
                                self.scratch.iq_sx32.as_ref().unwrap().as_ptr(),
                                k_ptr, v_ptr, stride as i32, m as i32, m_pad as i32, self.stream.raw,
                            );
                        } else {
                            self.launch_iq_qe_q8_kv_pair(&layer.attn_k, &layer.attn_v, k_ptr, v_ptr, stride, m, m_pad);
                        }
                        self.bench_launch_iq(&layer.attn_gate, g_ptr, stride, m, m_pad);
                    } else {
                        self.bench_launch_iq(&layer.attn_q, self.scratch.qkvg.ptr, stride, m, m_pad);
                        self.bench_launch_iq(&layer.attn_k, (self.scratch.qkvg.ptr as *mut u8).add(q_dim * 2) as *mut c_void, stride, m, m_pad);
                        self.bench_launch_iq(&layer.attn_v, (self.scratch.qkvg.ptr as *mut u8).add((q_dim + kv_dim) * 2) as *mut c_void, stride, m, m_pad);
                        self.bench_launch_iq(&layer.attn_gate, (self.scratch.qkvg.ptr as *mut u8).add((q_dim + 2 * kv_dim) * 2) as *mut c_void, stride, m, m_pad);
                    }
                }
            }
            ModelBackend::Q4Tc(w) => {
                let layer = &w.layers[il];
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, w.cfg.n_embd as i32, w.cfg.rms_eps, 1, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_mm(&layer.qkvg, self.scratch.qkvg.ptr, m);
                } else {
                    self.launch_mat(&layer.qkvg, self.scratch.qkvg.ptr, m, m_pad);
                }
            }
        }
    }

    pub(crate) fn bench_wo(&self, il: usize, m: usize, m_pad: usize, w8a8: bool) {
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                let layer = &w.layers[il];
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, (w.cfg.n_head * w.cfg.head_dim) as i32, 0.0, 2, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_iq(&layer.wo, self.scratch.proj_out.ptr, w.cfg.n_embd, 0, m);
                } else {
                    self.bench_launch_iq(&layer.wo, self.scratch.proj_out.ptr, w.cfg.n_embd, m, m_pad);
                }
            }
            ModelBackend::Q4Tc(w) => {
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, (w.cfg.n_head * w.cfg.head_dim) as i32, 0.0, 2, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_mm(&w.layers[il].wo, self.scratch.proj_out.ptr, m);
                } else {
                    self.launch_mat(&w.layers[il].wo, self.scratch.proj_out.ptr, m, m_pad);
                }
            }
        }
    }

    pub(crate) fn bench_gu(&self, il: usize, m: usize, m_pad: usize, w8a8: bool) {
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                let layer = &w.layers[il];
                let gu_stride = w.cfg.n_ff * 2;
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, w.cfg.n_embd as i32, w.cfg.rms_eps, 1, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_iq(&layer.ffn_gate, self.scratch.ffn_gu.ptr, gu_stride, 0, m);
                    self.launch_w8a8_iq(&layer.ffn_up, self.scratch.ffn_gu.ptr, gu_stride, w.cfg.n_ff, m);
                } else {
                    self.bench_launch_iq(&layer.ffn_gate, self.scratch.ffn_gu.ptr, gu_stride, m, m_pad);
                    unsafe {
                        self.bench_launch_iq(
                            &layer.ffn_up,
                            (self.scratch.ffn_gu.ptr as *mut u8).add(w.cfg.n_ff * 2) as *mut c_void,
                            gu_stride, m, m_pad,
                        );
                    }
                }
            }
            ModelBackend::Q4Tc(w) => {
                let layer = &w.layers[il];
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, w.cfg.n_embd as i32, w.cfg.rms_eps, 1, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_mm(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m);
                } else {
                    let use_qe = matches!(w.layers[0].qkvg, WeightMat::Qe(_));
                    let gu_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].ffn_gu.is_some());
                    let down_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].ffn_down.is_some());
                    if use_qe && (gu_lora || down_lora) {
                        self.launch_mat_glu_split(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    } else if use_qe {
                        self.launch_mat_glu(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    } else {
                        self.launch_mat(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    }
                }
            }
        }
    }

    pub(crate) fn bench_dn(&self, il: usize, m: usize, m_pad: usize, w8a8: bool) {
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                let layer = &w.layers[il];
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, w.cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_iq(&layer.ffn_down, self.scratch.proj_out.ptr, w.cfg.n_embd, 0, m);
                } else {
                    self.bench_launch_iq(&layer.ffn_down, self.scratch.proj_out.ptr, w.cfg.n_embd, m, m_pad);
                }
            }
            ModelBackend::Q4Tc(w) => {
                if w8a8 {
                    unsafe {
                        glimmer_w8a8_quant_act(
                            self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                            self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                            self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                            m as i32, w.cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                        );
                    }
                    self.launch_w8a8_mm(&w.layers[il].ffn_down, self.scratch.proj_out.ptr, m);
                } else {
                    self.launch_mat(&w.layers[il].ffn_down, self.scratch.proj_out.ptr, m, m_pad);
                }
            }
        }
    }

    pub(crate) fn bench_lora(&self, il: usize, m: usize) {
        // Profile 3 = Q4Tc + LoRA (MixedIq + LoRA is rejected at load).
        let Some(lora) = &self.lora else { return };
        if !matches!(self.backend, ModelBackend::Q4Tc(_)) {
            return;
        }
        let ModelBackend::Q4Tc(w) = &self.backend else { return };
        let layer = &w.layers[il];
        let ll = &lora.layers[il];
        let cfg = &w.cfg;
        let qkvg_stride = cfg.n_head * cfg.head_dim * 2 + cfg.n_head_kv * cfg.head_dim * 2;
        // QE (non-W8A8, the only QE forward path): x_buf is already written
        // by the fused producers timed under norm_quant / attn
        // (rmsnorm_to_qe, post_norm_add_rmsnorm_to_qe, paged_attn_gate_qe),
        // so this bucket times only the LoRA GEMMs — no phantom epilogues.
        let use_qe = matches!(w.layers[0].qkvg, WeightMat::Qe(_));
        unsafe {
            if let Some(group) = &ll.qkvg {
                if !use_qe {
                    glimmer_rmsnorm_f16(
                        self.scratch.residual.ptr, layer.attn_norm.as_ptr(), lora.x_buf.ptr,
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, self.stream.raw,
                    );
                }
                self.apply_lora_group(lora, group, self.scratch.qkvg.ptr, qkvg_stride, m);
            }
            if let Some(group) = &ll.wo {
                if !use_qe {
                    glimmer_attn_gate_f16(self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, lora.x_buf.ptr, m as i32, self.stream.raw);
                }
                self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, cfg.n_embd, m);
            }
            if let Some(group) = &ll.ffn_gu {
                if !use_qe {
                    glimmer_rmsnorm_f16(
                        self.scratch.residual.ptr, layer.ffn_norm.as_ptr(), lora.x_buf.ptr,
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, self.stream.raw,
                    );
                }
                self.apply_lora_group(lora, group, self.scratch.ffn_gu.ptr, cfg.n_ff * 2, m);
            }
            if let Some(group) = &ll.ffn_down {
                if !use_qe {
                    glimmer_swiglu_f16(self.scratch.ffn_gu.ptr, lora.x_buf.ptr, m as i32, cfg.n_ff as i32, self.stream.raw);
                }
                self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, cfg.n_embd, m);
            }
        }
    }

    pub(crate) fn bench_initial_norm(&self, m: usize, m_pad: usize) {
        match &self.backend {
            ModelBackend::MixedIq(w) => unsafe {
                if m >= 5 {
                    // IQ-QE (caller keeps `w8a8` out of this bucket):
                    // norm to f16 in `proj_out`, then quantise into
                    // `(act_xq, iq_xsum16 as xs8, act_scales as sx)` so
                    // `launch_iq_qe` reads valid activations.
                    glimmer_rmsnorm_f16(
                        self.scratch.residual.ptr, w.layers[0].attn_norm.as_ptr(),
                        self.scratch.proj_out.ptr,
                        m as i32, w.cfg.n_embd as i32, w.cfg.rms_eps, self.stream.raw,
                    );
                    glimmer_iq_qe_quant_half(
                        self.scratch.proj_out.ptr,
                        self.scratch.act_xq.ptr,
                        self.scratch.iq_xsum16.as_ref().unwrap().ptr,
                        self.scratch.act_scales.as_mut_ptr(),
                        m as i32, w.cfg.n_embd as i32, m_pad as i32, self.stream.raw,
                    );
                } else {
                    glimmer_iq_rmsnorm_only(
                        self.scratch.residual.ptr, w.layers[0].attn_norm.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr(),
                        self.scratch.iq_xsum16.as_ref().unwrap().ptr,
                        m as i32, w.cfg.n_embd as i32, m_pad as i32, w.cfg.rms_eps, self.stream.raw,
                    );
                }
            },
            ModelBackend::Q4Tc(w) => {
                let l0 = &w.layers[0];
                if matches!(l0.qkvg, WeightMat::Qe(_)) {
                    let lora0_x = match &self.lora {
                        Some(l) if l.layers[0].qkvg.is_some() => l.x_buf.ptr,
                        _ => std::ptr::null_mut(),
                    };
                    unsafe {
                        glimmer_rmsnorm_to_qe(
                            self.scratch.residual.ptr, l0.attn_norm_f16.as_ptr(),
                            self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, w.cfg.rms_eps, lora0_x, self.stream.raw,
                        );
                    }
                } else {
                    unsafe {
                        glimmer_rmsnorm_to_q8(
                            self.scratch.residual.ptr, l0.attn_norm.as_ptr(),
                            self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                            m as i32, m_pad as i32, w.cfg.rms_eps, self.stream.raw,
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn bench_norm_quant(&self, il: usize, m: usize, m_pad: usize, w8a8: bool) {
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                let layer = &w.layers[il];
                let cfg = &w.cfg;
                let pool = if layer.is_swa { self.kv.swa_pool.ptr } else { self.kv.global_pool.ptr };
                let n_pool = if layer.is_swa { self.kv.n_swa_layers } else { self.kv.n_global_layers };
                unsafe {
                    let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                    let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                    // IQ-QE for the real M=5..383 path (non-W8A8): the
                    // QE producers write `(act_xq, iq_xsum16 as xs8,
                    // act_scales as sx)` that `launch_iq_qe` reads.
                    // `m <= 4` and `w8a8` keep the legacy `glimmer_iq_*`
                    // producers below.
                    let use_qe = !w8a8 && m >= 5;
                    let qe_sx = self.scratch.act_scales.as_mut_ptr();
                    glimmer_qk_norm_rope_kv_store(
                        self.scratch.qkvg.ptr, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                        self.scratch.meta_dev.ptr, self.scratch.page_tbl_dev.as_ptr(), self.scratch.q_buf.ptr,
                        pool, m as i32, layer.is_swa as i32, self.kv.layer_to_pool_idx[il] as i32,
                        n_pool as i32, cfg.rope_freq_base, cfg.rms_eps,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                    if use_qe {
                        glimmer_iq_qe_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_attn_norm.as_ptr(),
                            self.scratch.residual.ptr, std::ptr::null_mut(),
                            layer.ffn_norm.as_ptr(), self.scratch.act_xq.ptr, xsum16, qe_sx,
                            m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                        glimmer_iq_qe_attn_gate(
                            self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, self.scratch.act_xq.ptr,
                            xsum16, qe_sx, m as i32, m_pad as i32, self.stream.raw,
                        );
                        glimmer_iq_qe_swiglu(
                            self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr, xsum16, qe_sx,
                            m as i32, m_pad as i32, self.stream.raw,
                        );
                    } else {
                        glimmer_iq_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_attn_norm.as_ptr(),
                            if w8a8 { std::ptr::null() } else { layer.ffn_norm.as_ptr() },
                            self.scratch.residual.ptr, std::ptr::null_mut(), self.scratch.act_xq.ptr,
                            sx32, xsum16, m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                        if !w8a8 {
                            glimmer_iq_attn_gate(
                                self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, self.scratch.act_xq.ptr,
                                sx32, xsum16, m as i32, m_pad as i32, self.stream.raw,
                            );
                            glimmer_iq_swiglu(
                                self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr, sx32, xsum16,
                                m as i32, m_pad as i32, self.stream.raw,
                            );
                        }
                    }
                    let next_norm = if il + 1 < w.layers.len() {
                        if w8a8 { std::ptr::null() } else { w.layers[il + 1].attn_norm.as_ptr() }
                    } else {
                        w.output_norm.as_ptr()
                    };
                    if use_qe {
                        glimmer_iq_qe_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr, std::ptr::null_mut(), next_norm,
                            self.scratch.act_xq.ptr, xsum16, qe_sx,
                            m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                    } else {
                        glimmer_iq_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm.as_ptr(), next_norm,
                            self.scratch.residual.ptr, std::ptr::null_mut(), self.scratch.act_xq.ptr,
                            sx32, xsum16, m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                    }
                }
            }
            ModelBackend::Q4Tc(w) => {
                let layer = &w.layers[il];
                let cfg = &w.cfg;
                let use_qe = matches!(w.layers[0].qkvg, WeightMat::Qe(_));
                let pool = if layer.is_swa { self.kv.swa_pool.ptr } else { self.kv.global_pool.ptr };
                let n_pool = if layer.is_swa { self.kv.n_swa_layers } else { self.kv.n_global_layers };
                let has_wo_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].wo.is_some());
                let gu_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].ffn_gu.is_some());
                let down_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].ffn_down.is_some());
                unsafe {
                    glimmer_qk_norm_rope_kv_store_tab(
                        self.scratch.qkvg.ptr, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                        self.scratch.cur_meta_ptr(), self.scratch.cur_page_tbl_ptr(), self.scratch.q_buf.ptr,
                        pool, m as i32, layer.is_swa as i32, self.kv.layer_to_pool_idx[il] as i32,
                        n_pool as i32, cfg.rope_freq_base, cfg.rms_eps, self.scratch.rope_tab.ptr,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                    // Fused paged_attn_gate_* (in bench_attn) already quantizes the gate.
                    // On QE bench_attn runs the fused gate even with wo LoRA
                    // (WRITE_LORA_X), so no separate gate pass is needed here.
                    if !w8a8 && has_wo_lora && !use_qe {
                        // Legacy Q8 only: bench_attn fell back to plain
                        // paged_attn, so the gate still needs quantizing here.
                        glimmer_attn_gate_to_q8(
                            self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                            m as i32, m_pad as i32, self.stream.raw,
                        );
                    }
                    if w8a8 {
                        glimmer_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_attn_norm.as_ptr(),
                            self.scratch.residual.ptr, m as i32, cfg.post_norm_eps, self.stream.raw,
                        );
                    } else if use_qe {
                        let ffn_gu_x = match &self.lora {
                            Some(l) if l.layers[il].ffn_gu.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr, layer.post_attn_norm_f16.as_ptr(), layer.ffn_norm_f16.as_ptr(),
                            self.scratch.residual.ptr, std::ptr::null_mut(), self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr, self.scratch.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, ffn_gu_x, self.stream.raw,
                        );
                    } else {
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr, layer.post_attn_norm.as_ptr(), layer.ffn_norm.as_ptr(),
                            self.scratch.residual.ptr, std::ptr::null_mut(), self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(), self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr, m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                    }
                    if !w8a8 {
                        if use_qe && (gu_lora || down_lora) {
                            let down_lora_x = match &self.lora {
                                Some(l) if l.layers[il].ffn_down.is_some() => l.x_buf.ptr,
                                _ => std::ptr::null_mut(),
                            };
                            glimmer_swiglu_to_qe(
                                self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, down_lora_x, self.stream.raw,
                            );
                        } else if use_qe {
                            glimmer_swiglu_gated_to_qe(
                                self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32, std::ptr::null_mut(), self.stream.raw,
                            );
                        } else {
                            glimmer_swiglu_to_q8(
                                self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                                m as i32, m_pad as i32, self.stream.raw,
                            );
                        }
                    }
                    if w8a8 {
                        glimmer_post_norm_add(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr, m as i32, cfg.post_norm_eps, self.stream.raw,
                        );
                    } else if il + 1 < w.layers.len() && use_qe {
                        let next_qkvg_x = match &self.lora {
                            Some(l) if l.layers[il + 1].qkvg.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm_f16.as_ptr(),
                            w.layers[il + 1].attn_norm_f16.as_ptr(), self.scratch.residual.ptr,
                            std::ptr::null_mut(), self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32,
                            cfg.post_norm_eps, cfg.rms_eps, 0, next_qkvg_x, self.stream.raw,
                        );
                    } else if il + 1 < w.layers.len() {
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm.as_ptr(),
                            w.layers[il + 1].attn_norm.as_ptr(), self.scratch.residual.ptr,
                            std::ptr::null_mut(), self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                            m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                    } else if use_qe {
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm_f16.as_ptr(),
                            w.output_norm_f16.as_ptr(), self.scratch.residual.ptr,
                            std::ptr::null_mut(), self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(), m as i32, m_pad as i32,
                            cfg.post_norm_eps, cfg.rms_eps, 0, std::ptr::null_mut(), self.stream.raw,
                        );
                    } else {
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr, layer.post_ffn_norm.as_ptr(), w.output_norm.as_ptr(),
                            self.scratch.residual.ptr, std::ptr::null_mut(), self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(), self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr, m as i32, m_pad as i32, cfg.post_norm_eps, cfg.rms_eps, 0, self.stream.raw,
                        );
                    }
                }
            }
        }
    }

    pub(crate) fn bench_attn(&self, il: usize, m: usize, m_pad: usize, kv_len: usize, max_splits: usize, w8a8: bool) {
        let cfg = self.cfg();
        let (pool, n_pool, is_swa) = match &self.backend {
            ModelBackend::MixedIq(w) => {
                let l = &w.layers[il];
                (if l.is_swa { self.kv.swa_pool.ptr } else { self.kv.global_pool.ptr },
                 if l.is_swa { self.kv.n_swa_layers } else { self.kv.n_global_layers }, l.is_swa)
            }
            ModelBackend::Q4Tc(w) => {
                let l = &w.layers[il];
                (if l.is_swa { self.kv.swa_pool.ptr } else { self.kv.global_pool.ptr },
                 if l.is_swa { self.kv.n_swa_layers } else { self.kv.n_global_layers }, l.is_swa)
            }
        };
        let kq_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let is_causal = (m >= 128) as i32;
        unsafe {
            // QE: fused gate always runs (wo LoRA only sets WRITE_LORA_X).
            // Legacy Q8 keeps the plain paged_attn fallback when wo has LoRA.
            let use_qe_attn = matches!(self.backend, ModelBackend::Q4Tc(ref w)
                if matches!(w.layers[0].qkvg, WeightMat::Qe(_)));
            if !w8a8 && matches!(self.backend, ModelBackend::Q4Tc(_))
                && (use_qe_attn || !self.lora.as_ref().is_some_and(|l| l.layers[il].wo.is_some()))
            {
                let ModelBackend::Q4Tc(w) = &self.backend else { return };
                if matches!(w.layers[0].qkvg, WeightMat::Qe(_)) {
                    let wo_lora_x = match &self.lora {
                        Some(l) if l.layers[il].wo.is_some() => l.x_buf.ptr,
                        _ => std::ptr::null_mut(),
                    };
                    glimmer_paged_attn_gate_qe(
                        self.scratch.q_buf.ptr, pool, self.scratch.page_tbl_dev.as_ptr(),
                        self.scratch.meta_dev.ptr, self.scratch.part_o.as_mut_ptr(),
                        self.scratch.part_l.as_mut_ptr(), self.scratch.fa8_scratch.ptr,
                        0, is_causal, 1, self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                        self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                        self.scratch.act_scales.as_mut_ptr(), wo_lora_x, m as i32, m_pad as i32,
                        kv_len as i32, max_splits as i32, is_swa as i32,
                        self.kv.layer_to_pool_idx[il] as i32, n_pool as i32, kq_scale,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                } else {
                    glimmer_paged_attn_gate_q8(
                        self.scratch.q_buf.ptr, pool, self.scratch.page_tbl_dev.as_ptr(),
                        self.scratch.meta_dev.ptr, self.scratch.part_o.as_mut_ptr(),
                        self.scratch.part_l.as_mut_ptr(), self.scratch.fa8_scratch.ptr,
                        0, is_causal, 1, self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                        self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                        m as i32, m_pad as i32, kv_len as i32, max_splits as i32, is_swa as i32,
                        self.kv.layer_to_pool_idx[il] as i32, n_pool as i32, kq_scale,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                }
            } else {
                glimmer_paged_attn(
                    self.scratch.q_buf.ptr, pool, self.scratch.page_tbl_dev.as_ptr(),
                    self.scratch.meta_dev.ptr, self.scratch.part_o.as_mut_ptr(),
                    self.scratch.part_l.as_mut_ptr(), self.scratch.fa8_scratch.ptr,
                    0, is_causal, 1, self.scratch.attn_out.ptr, m as i32, kv_len as i32,
                    max_splits as i32, is_swa as i32, self.kv.layer_to_pool_idx[il] as i32,
                    n_pool as i32, kq_scale,
                    self.kv.swa_q4(),
                    self.stream.raw,
                );
            }
        }
    }

    pub(crate) fn bench_lm_head(&self, m: usize, _m_pad: usize, w8a8: bool) {
        // `logits_raw` / `topk_*` hold only `scratch.max_logit_rows` rows:
        // timing more rows than that writes past the allocation (CUDA
        // 700/719). Clamp to the scratch capacity, as the chunked
        // `enqueue_lm_head_slice` path does in production.
        let logit_rows = m.min(self.scratch.max_logit_rows);
        let logit_m_pad = logit_rows.div_ceil(8) * 8;
        match &self.backend {
            ModelBackend::MixedIq(w) => {
                self.bench_launch_iq(&w.output, self.scratch.logits_raw.ptr, w.output.rows, logit_rows, logit_m_pad);
            }
            ModelBackend::Q4Tc(w) => {
                if w8a8 {
                    unsafe {
                        if matches!(w.output, crate::weights::WeightMat::Qe(_)) {
                            glimmer_rmsnorm_to_qe(
                                self.scratch.residual.ptr, w.output_norm_f16.as_ptr(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                logit_rows as i32, logit_m_pad as i32, w.cfg.rms_eps,
                                std::ptr::null_mut(), self.stream.raw,
                            );
                        } else {
                            glimmer_rmsnorm_to_q8(
                                self.scratch.residual.ptr, w.output_norm.as_ptr(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                                logit_rows as i32, logit_m_pad as i32, w.cfg.rms_eps, self.stream.raw,
                            );
                        }
                    }
                }
                self.launch_mat(&w.output, self.scratch.logits_raw.ptr, logit_rows, logit_m_pad);
            }
        }
    }

    pub(crate) fn bench_topk(&self, m: usize) {
        let cfg = self.cfg();
        // Same `scratch.max_logit_rows`-row `logits_raw` / `topk_*` bound as `bench_lm_head`:
        // never read past the rows `bench_lm_head` actually wrote.
        let logit_rows = m.min(self.scratch.max_logit_rows);
        unsafe {
            glimmer_logit_softcap_topk(
                self.scratch.logits_raw.ptr, self.scratch.topk_tmp_ids.as_mut_ptr(),
                self.scratch.topk_tmp_vals.as_mut_ptr(), std::ptr::null_mut(), std::ptr::null_mut(),
                self.scratch.topk_ids.as_mut_ptr(), self.scratch.topk_vals.as_mut_ptr(),
                std::ptr::null_mut(), logit_rows as i32, cfg.n_vocab as i32, MAX_TOPK as i32,
                cfg.logit_scale, cfg.final_logit_softcap, self.stream.raw,
            );
        }
    }
}
