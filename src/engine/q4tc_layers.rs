//! Per-layer body of `enqueue_forward_q4tc` (the 52-layer loop).

use crate::ffi::*;
use anyhow::Result;
use std::ffi::c_void;

use super::{GlimmerEngine, Q4tcLayerCtx};

impl GlimmerEngine {
    pub(crate) fn enqueue_q4tc_layers(&self, ctx: &Q4tcLayerCtx) -> Result<()> {

        unsafe {
        for il in 0..ctx.cfg.n_layer {

                let layer = &ctx.weights.layers[il];
                if ctx.use_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        ctx.m as i32, ctx.cfg.n_embd as i32, ctx.cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.qkvg, self.scratch.qkvg.ptr, ctx.m);
                } else {
                    self.launch_mat(&layer.qkvg, self.scratch.qkvg.ptr, ctx.m, ctx.m_pad);
                }
                if let Some(ref lora) = self.lora {
                    let ll = &lora.layers[il];
                    if let Some(group) = &ll.qkvg {
                        // On the QE path rmsnorm_to_qe (layer 0, forward_q4tc)
                        // or post_norm_add_rmsnorm_to_qe (layers 1..51, below)
                        // already wrote x_buf with WRITE_LORA_X; only the
                        // legacy / W8A8 paths still need the standalone pass.
                        if !(ctx.use_qe && !ctx.use_w8a8) {
                            crate::cuda::trace_operation("launch", "glimmer_rmsnorm_f16");
                            glimmer_rmsnorm_f16(
                                self.scratch.residual.ptr,
                                layer.attn_norm.as_ptr(),
                                lora.x_buf.ptr,
                                ctx.m as i32,
                                ctx.cfg.n_embd as i32,
                                ctx.cfg.rms_eps,
                                self.stream.raw,
                            );
                        }
                        let qkvg_stride = ctx.cfg.n_head * ctx.cfg.head_dim * 2 + ctx.cfg.n_head_kv * ctx.cfg.head_dim * 2;
                        self.apply_lora_group(lora, group, self.scratch.qkvg.ptr, qkvg_stride, ctx.m);
                    }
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
                let use_swa_stage = layer.is_swa && ctx.is_causal_prefill && ctx.m > 64;
                let store_pool_ptr = if use_swa_stage {
                    self.scratch.fa8_scratch.ptr
                } else {
                    pool_ptr
                };
                let store_swa_mode = if use_swa_stage { 2 } else if layer.is_swa { 1 } else { 0 };
                crate::cuda::trace_operation("launch", "glimmer_qk_norm_rope_kv_store_tab");
                glimmer_qk_norm_rope_kv_store_tab(
                    self.scratch.qkvg.ptr,
                    layer.q_norm.as_ptr(),
                    layer.k_norm.as_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.q_buf.ptr,
                    store_pool_ptr,
                    ctx.m as i32,
                    store_swa_mode,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    ctx.cfg.rope_freq_base,
                    ctx.cfg.rms_eps,
                    self.scratch.rope_tab.ptr,
                    self.kv.swa_q4(),
                    self.stream.raw,
                );
                // Native Glimmer Forge HiDraft Q-tap at 7th of 13 global layers (il=27, pool_lidx=6, ~0.002 ms!)
                if !layer.is_swa && pool_lidx == 6 {
                    crate::cuda::trace_operation("launch", "glimmer_hidraft_tap_q");
                    glimmer_hidraft_tap_q(
                        self.scratch.q_buf.ptr,
                        self.scratch.cur_meta_ptr(),
                        self.kv.hidraft_q_ring.ptr,
                        self.kv.hidraft_q_pos.as_mut_ptr(),
                        self.kv.hidraft_q_tmp.ptr,
                        ctx.m as i32,
                        self.stream.raw,
                    );
                }
                let has_wo_lora = self.lora.as_ref().is_some_and(|l| l.layers[il].wo.is_some());
                // Slice 2.2b: on QE the fused gate always runs; wo LoRA only
                // selects WRITE_LORA_X=true (lora.x_buf), so the separate
                // attn_gate_to_qe / attn_gate_f16 passes below are skipped.
                // Legacy Q8 keeps the paged_attn fallback when wo has LoRA.
                let wo_lora_x = match &self.lora {
                    Some(l) if l.layers[il].wo.is_some() => l.x_buf.ptr,
                    _ => std::ptr::null_mut(),
                };
                if !ctx.use_w8a8 && (ctx.use_qe || !has_wo_lora) {
                    if ctx.use_qe {
                        if !ctx.skip_attn {
                        crate::cuda::trace_operation("launch", "glimmer_paged_attn_gate_qe");
                        glimmer_paged_attn_gate_qe(
                            self.scratch.q_buf.ptr,
                            pool_ptr,
                            self.scratch.cur_page_tbl_ptr(),
                            self.scratch.cur_meta_ptr(),
                            self.scratch.part_o.as_mut_ptr(),
                            self.scratch.part_l.as_mut_ptr(),
                            self.scratch.fa8_scratch.ptr,
                            if layer.is_swa { ctx.stage_pos0 } else { ctx.page_off_prefill },
                            ctx.is_causal_prefill as i32,
                            ctx.kv_group_size,
                            self.scratch.attn_out.ptr,
                            self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            wo_lora_x,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.max_kv_len as i32,
                            ctx.max_splits_now as i32,
                            layer.is_swa as i32,
                            pool_lidx as i32,
                            n_pool_layers as i32,
                            ctx.kq_scale,
                            self.kv.swa_q4(),
                            self.stream.raw,
                        );
                        }
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_paged_attn_gate_q8");
                        glimmer_paged_attn_gate_q8(
                            self.scratch.q_buf.ptr,
                            pool_ptr,
                            self.scratch.cur_page_tbl_ptr(),
                            self.scratch.cur_meta_ptr(),
                            self.scratch.part_o.as_mut_ptr(),
                            self.scratch.part_l.as_mut_ptr(),
                            self.scratch.fa8_scratch.ptr,
                            if layer.is_swa { ctx.stage_pos0 } else { ctx.page_off_prefill },
                            ctx.is_causal_prefill as i32,
                            ctx.kv_group_size,
                            self.scratch.attn_out.ptr,
                            self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.max_kv_len as i32,
                            ctx.max_splits_now as i32,
                            layer.is_swa as i32,
                            pool_lidx as i32,
                            n_pool_layers as i32,
                            ctx.kq_scale,
                            self.kv.swa_q4(),
                            self.stream.raw,
                        );
                    }
                } else {
                    crate::cuda::trace_operation("launch", "glimmer_paged_attn");
                    glimmer_paged_attn(
                        self.scratch.q_buf.ptr,
                        pool_ptr,
                        self.scratch.cur_page_tbl_ptr(),
                        self.scratch.cur_meta_ptr(),
                        self.scratch.part_o.as_mut_ptr(),
                        self.scratch.part_l.as_mut_ptr(),
                        self.scratch.fa8_scratch.ptr,
                        if layer.is_swa { ctx.stage_pos0 } else { ctx.page_off_prefill },
                        ctx.is_causal_prefill as i32,
                        ctx.kv_group_size,
                        self.scratch.attn_out.ptr,
                        ctx.m as i32,
                        ctx.max_kv_len as i32,
                        ctx.max_splits_now as i32,
                        layer.is_swa as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        ctx.kq_scale,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                }
                if use_swa_stage {
                    crate::cuda::trace_operation("launch", "glimmer_swa_commit_stage");
                    glimmer_swa_commit_stage(
                        self.scratch.fa8_scratch.ptr,
                        self.kv.swa_pool.ptr,
                        self.scratch.cur_meta_ptr(),
                        ctx.m as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        self.kv.swa_q4(),
                        self.stream.raw,
                    );
                }
                if ctx.use_w8a8 {
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        ctx.m as i32, (ctx.cfg.n_head * ctx.cfg.head_dim) as i32, 0.0, 2, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.wo, self.scratch.proj_out.ptr, ctx.m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.wo {
                            crate::cuda::trace_operation("launch", "glimmer_attn_gate_f16");
                            glimmer_attn_gate_f16(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                lora.x_buf.ptr,
                                ctx.m as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, ctx.cfg.n_embd, ctx.m);
                        }
                    }
                    crate::cuda::trace_operation("launch", "glimmer_post_norm_add");
                    glimmer_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_attn_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        ctx.m as i32,
                        ctx.cfg.post_norm_eps,
                        self.stream.raw,
                    );
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        ctx.m as i32, ctx.cfg.n_embd as i32, ctx.cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.ffn_gu, self.scratch.ffn_gu.ptr, ctx.m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.ffn_gu {
                            crate::cuda::trace_operation("launch", "glimmer_rmsnorm_f16");
                            glimmer_rmsnorm_f16(
                                self.scratch.residual.ptr,
                                layer.ffn_norm.as_ptr(),
                                lora.x_buf.ptr,
                                ctx.m as i32,
                                ctx.cfg.n_embd as i32,
                                ctx.cfg.rms_eps,
                                self.stream.raw,
                            );
                            self.apply_lora_group(lora, group, self.scratch.ffn_gu.ptr, ctx.cfg.n_ff * 2, ctx.m);
                        }
                    }
                    crate::cuda::trace_operation("launch", "glimmer_w8a8_quant_act");
                    glimmer_w8a8_quant_act(
                        self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        ctx.m as i32, ctx.cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.ffn_down, self.scratch.proj_out.ptr, ctx.m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.ffn_down {
                            crate::cuda::trace_operation("launch", "glimmer_swiglu_f16");
                            glimmer_swiglu_f16(
                                self.scratch.ffn_gu.ptr,
                                lora.x_buf.ptr,
                                ctx.m as i32,
                                ctx.cfg.n_ff as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, ctx.cfg.n_embd, ctx.m);
                        }
                    }
                } else {
                    // QE already quantized + wrote x_buf in the fused gate
                    // above, except under GLIMMER_PROF_SKIP_ATTN (gate not
                    // launched), where the standalone passes restore it.
                    if has_wo_lora && (!ctx.use_qe || ctx.skip_attn) {
                        if ctx.use_qe {
                            crate::cuda::trace_operation("launch", "glimmer_attn_gate_to_qe");
                            glimmer_attn_gate_to_qe(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                ctx.m as i32,
                                ctx.m_pad as i32,
                                wo_lora_x,
                                self.stream.raw,
                            );
                        } else {
                            crate::cuda::trace_operation("launch", "glimmer_attn_gate_to_q8");
                            glimmer_attn_gate_to_q8(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(),
                                self.scratch.act_sums.ptr,
                                ctx.m as i32,
                                ctx.m_pad as i32,
                                self.stream.raw,
                            );
                        }
                    }
                    self.launch_mat(&layer.wo, self.scratch.proj_out.ptr, ctx.m, ctx.m_pad);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.wo {
                            if !ctx.use_qe || ctx.skip_attn {
                                crate::cuda::trace_operation("launch", "glimmer_attn_gate_f16");
                                glimmer_attn_gate_f16(
                                    self.scratch.attn_out.ptr,
                                    self.scratch.qkvg.ptr,
                                    lora.x_buf.ptr,
                                    ctx.m as i32,
                                    self.stream.raw,
                                );
                            }
                            self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, ctx.cfg.n_embd, ctx.m);
                        }
                    }
                    if ctx.use_qe {
                        // ffn_gu LoRA: fused post-norm writes ffn_norm F16
                        // to x_buf (WRITE_LORA_X); the rmsnorm_f16 below is
                        // skipped on QE.
                        let ffn_gu_x = match &self.lora {
                            Some(l) if l.layers[il].ffn_gu.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_rmsnorm_to_qe");
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr,
                            layer.post_attn_norm_f16.as_ptr(),
                            layer.ffn_norm_f16.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            ffn_gu_x,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_rmsnorm_to_q8");
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_attn_norm.as_ptr(),
                            layer.ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            self.stream.raw,
                        );
                    }
                    let gu_lora = self
                        .lora
                        .as_ref()
                        .is_some_and(|l| l.layers[il].ffn_gu.is_some());
                    let down_lora = self
                        .lora
                        .as_ref()
                        .is_some_and(|l| l.layers[il].ffn_down.is_some());
                    let split_gu = ctx.use_qe && (gu_lora || down_lora);
                    if split_gu {
                        self.launch_mat_glu_split(&layer.ffn_gu, self.scratch.ffn_gu.ptr, ctx.m, ctx.m_pad);
                    } else if ctx.use_qe {
                        self.launch_mat_glu(&layer.ffn_gu, self.scratch.ffn_gu.ptr, ctx.m, ctx.m_pad);
                    } else {
                        self.launch_mat(&layer.ffn_gu, self.scratch.ffn_gu.ptr, ctx.m, ctx.m_pad);
                    }
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.ffn_gu {
                            // QE: post_norm_add_rmsnorm_to_qe above already
                            // wrote ffn_norm F16 to x_buf (WRITE_LORA_X).
                            if !ctx.use_qe {
                                crate::cuda::trace_operation("launch", "glimmer_rmsnorm_f16");
                                glimmer_rmsnorm_f16(
                                    self.scratch.residual.ptr,
                                    layer.ffn_norm.as_ptr(),
                                    lora.x_buf.ptr,
                                    ctx.m as i32,
                                    ctx.cfg.n_embd as i32,
                                    ctx.cfg.rms_eps,
                                    self.stream.raw,
                                );
                            }
                            self.apply_lora_group(lora, group, self.scratch.ffn_gu.ptr, ctx.cfg.n_ff * 2, ctx.m);
                        }
                    }
                    if split_gu {
                        // ffn_gu holds standard [M, 2*n_ff] gate|up after split-GLU GEMM (+ LoRA).
                        // WRITE_LORA_X: when ffn_down has LoRA, write SwiGLU F16 to x_buf directly
                        // and skip the standalone glimmer_swiglu_f16 launch below.
                        let down_lora_x = match &self.lora {
                            Some(l) if l.layers[il].ffn_down.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        crate::cuda::trace_operation("launch", "glimmer_swiglu_to_qe");
                        glimmer_swiglu_to_qe(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            down_lora_x,
                            self.stream.raw,
                        );
                    } else if ctx.use_qe {
                        crate::cuda::trace_operation("launch", "glimmer_swiglu_gated_to_qe");
                        glimmer_swiglu_gated_to_qe(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            std::ptr::null_mut(),
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_swiglu_to_q8");
                        glimmer_swiglu_to_q8(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            self.stream.raw,
                        );
                    }
                    self.launch_mat(&layer.ffn_down, self.scratch.proj_out.ptr, ctx.m, ctx.m_pad);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if let Some(group) = &ll.ffn_down {
                            if !ctx.use_qe {
                                crate::cuda::trace_operation("launch", "glimmer_swiglu_f16");
                                glimmer_swiglu_f16(
                                    self.scratch.ffn_gu.ptr,
                                    lora.x_buf.ptr,
                                    ctx.m as i32,
                                    ctx.cfg.n_ff as i32,
                                    self.stream.raw,
                                );
                            }
                            self.apply_lora_group(lora, group, self.scratch.proj_out.ptr, ctx.cfg.n_embd, ctx.m);
                        }
                    }
                }
                let (proj_dir, proj_dose) = self.projection_for(il);
                // DFlash-2 tap slot if (il + 1) is in [2, 14, 26, 38, 50] -> il in [1, 13, 25, 37, 49]!
                let tap_dst = if ctx.capture_taps {
                    match il {
                        1  => self.scratch.taps_buf.ptr,
                        13 => (self.scratch.taps_buf.ptr as *mut u8).add(ctx.cfg.n_embd * 2) as *mut c_void,
                        25 => (self.scratch.taps_buf.ptr as *mut u8).add(2 * ctx.cfg.n_embd * 2) as *mut c_void,
                        37 => (self.scratch.taps_buf.ptr as *mut u8).add(3 * ctx.cfg.n_embd * 2) as *mut c_void,
                        49 => (self.scratch.taps_buf.ptr as *mut u8).add(4 * ctx.cfg.n_embd * 2) as *mut c_void,
                        _  => std::ptr::null_mut(),
                    }
                } else {
                    std::ptr::null_mut()
                };
                if !ctx.use_w8a8 && il + 1 < ctx.cfg.n_layer {
                    if ctx.use_qe {
                        // Next layer's qkvg LoRA: fused post-norm writes
                        // its attn_norm F16 to x_buf (WRITE_LORA_X); the
                        // next iteration's rmsnorm_f16 is skipped on QE.
                        let next_qkvg_x = match &self.lora {
                            Some(l) if l.layers[il + 1].qkvg.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_project_rmsnorm_to_qe");
                        glimmer_post_norm_add_project_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm_f16.as_ptr(),
                            ctx.weights.layers[il + 1].attn_norm_f16.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            next_qkvg_x,
                            proj_dir,
                            proj_dose,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_rmsnorm_to_q8");
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            ctx.weights.layers[il + 1].attn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            self.stream.raw,
                        );
                    }
                } else if !ctx.use_w8a8 && ctx.logit_rows == ctx.m {
                    // Final layer: quantize with `output_norm` into the
                    // activation layout the packed `output` matrix consumes
                    // (QE layout when `output` is `WeightMat::Qe`, Q8G256
                    // when `GLIMMER_QE=0` legacy).
                    if matches!(ctx.weights.output, crate::weights::WeightMat::Qe(_)) {
                        // lm_head LoRA: fused output_norm write to x_buf;
                        // null_mut() (the <false> specialization) when
                        // there is no lm_head group.
                        let lm_head_x = match &self.lora {
                            Some(l) if l.lm_head.is_some() => l.x_buf.ptr,
                            _ => std::ptr::null_mut(),
                        };
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_project_rmsnorm_to_qe");
                        glimmer_post_norm_add_project_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm_f16.as_ptr(),
                            ctx.weights.output_norm_f16.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            lm_head_x,
                            proj_dir,
                            proj_dose,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_rmsnorm_to_q8");
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            ctx.weights.output_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            self.stream.raw,
                        );
                    }
                } else {
                    if !tap_dst.is_null() {
                        // In W8A8 prefill mode with tap capture, still capture tap cleanly via fused kernel!
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add_rmsnorm_to_q8");
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            ctx.weights.layers[(il + 1).min(ctx.cfg.n_layer - 1)].attn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            ctx.m as i32,
                            ctx.m_pad as i32,
                            ctx.cfg.post_norm_eps,
                            ctx.cfg.rms_eps,
                            ctx.tap_t0,
                            self.stream.raw,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_post_norm_add");
                        glimmer_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            ctx.m as i32,
                            ctx.cfg.post_norm_eps,
                            self.stream.raw,
                        );
                        if !proj_dir.is_null() {
                            crate::cuda::trace_operation("launch", "glimmer_residual_project");
                            glimmer_residual_project(
                                self.scratch.residual.ptr,
                                proj_dir,
                                ctx.m as i32,
                                proj_dose,
                                self.stream.raw,
                            );
                        }
                    }
                }
        }

        }
    Ok(())
    }
}
