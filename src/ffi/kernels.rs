//! Norm / quant / RoPE / KV / sampling / HiDraft / LoRA FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoraSliceDesc {
    pub b: *const c_void,
    pub out_dim: c_int,
    pub rank: c_int,
    pub rank_offset: c_int,
    pub out_offset: c_int,
    pub eff_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LoraGroupDesc {
    pub n_slices: c_int,
    pub total_n_tiles: c_int,
    pub slices: [LoraSliceDesc; 4],
}

// Layout parity with `cuda/kernels/lora.cu` (`LoraSliceDesc`/`LoraGroupDesc`):
// the 8-byte pointer plus four `c_int`s and an `f32` pads to 32 bytes, and
// two header `c_int`s plus four slices pad to 136 bytes. A drift here would
// silently reinterpret the by-value descriptors passed to the CUDA kernels.
const _: () = assert!(std::mem::size_of::<LoraSliceDesc>() == 32);
const _: () = assert!(std::mem::size_of::<LoraGroupDesc>() == 136);

extern "C" {

    pub fn glimmer_embd_lookup_rmsnorm(
        qs: *const c_void,
        sm: *const c_void,
        tokens: *const i32,
        vis_embds: *const c_void,
        out: *mut c_void,
        m: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_quant_half_to_q8(
        x: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        k: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_rmsnorm_to_q8(
        x: *const c_void,
        weight: *const f32,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_post_norm_add(
        delta: *const c_void,
        post_w: *const f32,
        residual: *mut c_void,
        m: c_int,
        post_eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_post_norm_add_rmsnorm_to_q8(
        delta: *const c_void,
        post_w: *const f32,
        next_pre_w: *const f32,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_attn_gate_to_q8(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_swiglu_to_q8(
        gu: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_qk_norm_rope_kv_store(
        qkvg: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        meta: *const c_void,
        page_tbl: *const i32,
        q_out: *mut c_void,
        kv_pool: *mut c_void,
        m: c_int,
        is_swa: c_int,
        layer_idx_in_pool: c_int,
        n_layers_in_pool: c_int,
        rope_base: f32,
        rms_eps: f32,
    swa_q4: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_qk_norm_rope_kv_store_tab(
        qkvg: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        meta: *const c_void,
        page_tbl: *const i32,
        q_out: *mut c_void,
        kv_pool: *mut c_void,
        m: c_int,
        is_swa: c_int,
        layer_idx_in_pool: c_int,
        n_layers_in_pool: c_int,
        rope_base: f32,
        rms_eps: f32,
        rope_tab: *const c_void,
    swa_q4: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_precompute_rope(
        meta: *const c_void,
        rope_tab: *mut c_void,
        m: c_int,
        rope_base: f32,
        stream: CudaStream,
    );
    pub fn glimmer_quant_half_to_qe(
        x: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        k: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    // lora_x_out: non-null selects the WRITE_LORA_X=true kernel, writing the
    // normalized F16 [M, 6656] from registers; null selects the Profile 1
    // <false> kernel (bit-identical, no extra instructions).
    pub fn glimmer_rmsnorm_to_qe(
        x: *const c_void,
        weight_f16: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    // lora_x_out: as above; when non-null the next-pre-norm F16 [M, 6656]
    // is written from registers (ffn_gu / next-layer qkvg LoRA input).
    pub fn glimmer_post_norm_add_rmsnorm_to_qe(
        delta: *const c_void,
        post_w_f16: *const c_void,
        next_pre_w_f16: *const c_void,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    // As above, with the residual projected off the unit direction `dir`
    // (F32 [6656]) before it is stored, tapped and normed. A null `dir`
    // runs the plain kernel (regardless of `dose`); `dose` is in [0, 1].
    pub fn glimmer_post_norm_add_project_rmsnorm_to_qe(
        delta: *const c_void,
        post_w_f16: *const c_void,
        next_pre_w_f16: *const c_void,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        lora_x_out: *mut c_void,
        dir: *const f32,
        dose: f32,
        stream: CudaStream,
    );
    pub fn glimmer_residual_project(
        residual: *mut c_void,
        dir: *const f32,
        m: c_int,
        dose: f32,
        stream: CudaStream,
    );
    // lora_x_out: non-null selects the WRITE_LORA_X=true kernel, writing
    // the gated F16 [M, 4096] from registers; null selects <false>.
    pub fn glimmer_attn_gate_to_qe(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    pub fn glimmer_swiglu_to_qe(
        gu: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    pub fn glimmer_logit_softcap_topk(
        raw_logits: *const c_void,
        tmp_ids: *mut i32,
        tmp_vals: *mut f32,
        lse_tmp_max: *mut f32,
        lse_tmp_sum: *mut f32,
        topk_ids: *mut i32,
        topk_vals: *mut f32,
        row_lse: *mut f32,
        m: c_int,
        n_vocab: c_int,
        k_out: c_int,
        logit_scale: f32,
        softcap: f32,
        stream: CudaStream,
    );
    pub fn glimmer_hidraft_tap_q(
        q_buf: *const c_void,
        meta: *const c_void,
        q_ring: *mut c_void,
        q_pos: *mut i32,
        q_tmp: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_hidraft_commit_q_path(
        q_tmp: *const c_void,
        path: *const i32,
        q_ring: *mut c_void,
        q_pos: *mut i32,
        swa_slot: c_int,
        src_off: c_int,
        base_pos: c_int,
        n_keep: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_hidraft_stage_q8_to_ring(
        src_q8: *const c_void,
        ring_k: *mut c_void,
        ring_v: *mut c_void,
        dslot: c_int,
        dst_pos_base: c_int,
        count: c_int,
        rope_base: f32,
        stream: CudaStream,
    );
    pub fn glimmer_hidraft_score_pages(
        q_ring: *const c_void,
        q_pos: *const i32,
        global_pool: *const c_void,
        page_tbl: *const i32,
        swa_slot: c_int,
        valid_tokens: c_int,
        score_layer_idx: c_int,
        n_global_layers: c_int,
        scale: f32,
        n_pages: c_int,
        n_far: c_int,
        parts_m: *mut f32,
        parts_l: *mut f32,
        final_m: *mut f32,
        final_l: *mut f32,
        scores_dev: *mut f32,
        stream: CudaStream,
    );
    pub fn glimmer_rmsnorm_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        m: c_int,
        cols: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_attn_gate_f16(
        attn_out: *const c_void,
        qkvg: *const c_void,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_swiglu_f16(
        gu: *const c_void,
        out: *mut c_void,
        m: c_int,
        n_ff: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_lora_apply_group_fast(
        a_stacked: *const c_void,
        x_f16: *const c_void,
        h_f16: *mut c_void,
        y_f16: *mut c_void,
        m: c_int,
        total_rank: c_int,
        in_dim: c_int,
        y_stride: c_int,
        desc: *const LoraGroupDesc,
        stream: CudaStream,
    ) -> c_int;
    // Effective M ceiling for the fused fast path (GLIMMER_LORA_FAST_MAX_M,
    // default 16). The selftest raises it to cover the TM=16 specialization
    // even when the environment sets it below 16, then restores it.
    pub fn glimmer_lora_fast_max_m() -> c_int;
    pub fn glimmer_lora_set_fast_max_m(max_m: c_int);
    // Eager cuBLAS init for stacked-group LoRA; returns 0 on success.
    // Call during TargetLora::load, never lazily inside CUDA Graph capture.
    pub fn glimmer_lora_init() -> c_int;
    // Stacked-group A projection. use_tc != 0: H_f16 (FP16) via cuBLAS
    // tensor-core GEMM over A_stacked [total_rank, in_dim]; otherwise the
    // vectorized tiled kernel writes H (FP32) into h_f32.
    pub fn glimmer_lora_a_stacked(
        a_stacked: *const c_void,
        x_f16: *const c_void,
        h_f16: *mut c_void,
        h_f32: *mut f32,
        m: c_int,
        total_rank: c_int,
        in_dim: c_int,
        use_tc: c_int,
        stream: CudaStream,
    );
    // One slice of a stacked group: Y[:, out_offset..] += eff_scale *
    // H[:, rank_offset..rank_offset+rank] @ B^T. use_tc != 0 reads h_f16
    // (FP16, cuBLAS); otherwise reads h_f32 (FP32, tiled kernel).
    pub fn glimmer_lora_b_add_slice(
        b_f16: *const c_void,
        h_f16: *const c_void,
        h_f32: *const f32,
        y_f16: *mut c_void,
        m: c_int,
        out_dim: c_int,
        rank: c_int,
        rank_offset: c_int,
        total_rank: c_int,
        y_stride: c_int,
        out_offset: c_int,
        eff_scale: f32,
        use_tc: c_int,
        stream: CudaStream,
    );
}
