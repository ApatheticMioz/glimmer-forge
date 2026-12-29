//! DFlash-2 + tree-compact FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

extern "C" {

    pub fn glimmer_dflash_embd_raw(
        qs: *const c_void,
        sm: *const c_void,
        tokens: *const i32,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_embd_bf16_raw(
        bf16_embd_uva: *const c_void,
        tokens: *const i32,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_rmsnorm_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        m: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_rmsnorm_non_anchor_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        batch_size: c_int,
        block_len: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_f16_gemm(
        w: *const c_void,
        x: *const c_void,
        y: *mut f32,
        m: c_int,
        rows: c_int,
        cols: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side0_to_q8(
        h_in: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side0_to_qe(
        h_in: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side0_to_qe_h(
        h_in: *const c_void,
        dyn_h: *const c_void,
        base: *const f32,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side0_to_iq8(
        h_in: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side0_to_iq8_h(
        h_in: *const c_void,
        dyn_h: *const c_void,
        base: *const f32,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side1_add(
        delta: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        residual: *mut c_void,
        m: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_conv_side1_add_h(
        delta: *const c_void,
        dyn_h: *const c_void,
        base: *const f32,
        residual: *mut c_void,
        m: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_ctx_kv_store_all5(
        kv_all5: *const c_void,
        k_norms_all5: *const f32,
        pos_a: *const i32,
        slot_a: *const i32,
        ring_k: *mut c_void,
        ring_v: *mut c_void,
        m: c_int,
        rope_base: f32,
        rms_eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_noise_qk_rope(
        qkv: *mut c_void,
        q_norm: *const f32,
        k_norm: *const f32,
        pos_a: *const i32,
        m: c_int,
        rope_base: f32,
        rms_eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_bidir_attn(
        qkv: *const c_void,
        ring_k: *const c_void,
        ring_v: *const c_void,
        slot_a: *const i32,
        ctx_len_a: *const i32,
        ctx_beg_a: *const i32,
        part_o: *mut f32,
        part_l: *mut f32,
        out: *mut c_void,
        m: c_int,
        block_len: c_int,
        il: c_int,
        kq_scale: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_selector_lattice(
        tokens: *const i32,
        topk_ids: *const i32,
        topk_vals: *const f32,
        gate: *const f32,
        sel_prev: *const c_void,
        sel_next: *const c_void,
        scores_out: *mut f32,
        batch_size: c_int,
        block_len: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_compact_tree(
        swa_pool: *mut c_void,
        global_pool: *mut c_void,
        page_tbl: *const i32,
        taps_buf: *mut c_void,
        path_dev: *const i32,
        n_keep: c_int,
        base_kv: c_int,
        swa_slot: c_int,
        page_off: c_int,
        n_swa_layers: c_int,
        n_global_layers: c_int,
    swa_q4: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_ctx_kv_capture_q8(
        kv_all5: *const c_void,
        k_norms_all5: *const f32,
        out_q8: *mut c_void,
        m: c_int,
        rms_eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_screen_pack_q4tcqe(
        w: *const c_void,
        os: *const c_void,
        grid: *const f32,
        w_sign: *mut c_void,
        row_scale: *mut f32,
        col_abs: *mut f32,
        n_vocab: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_screen_forward_q4tcqe(
        w_sign: *const c_void,
        row_scale: *const f32,
        col_abs: *const f32,
        w_qe: *const c_void,
        os_qe: *const c_void,
        grid_qe: *const f32,
        h_in: *const c_void,
        h_bits: *mut c_void,
        h_alpha: *mut f32,
        cand_ids: *mut i32,
        cand_vals: *mut f32,
        dense_ids: *const i32,
        dense_vals: *const f32,
        topk_ids: *mut i32,
        topk_vals: *mut f32,
        out_rows: c_int,
        n_vocab: c_int,
        n_dense: c_int,
        c_per_warp: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_screen_pack_iq4xs(
        w: *const c_void,
        w_sign: *mut c_void,
        row_scale: *mut f32,
        col_abs: *mut f32,
        n_vocab: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_dflash_screen_forward_iq4xs(
        w_sign: *const c_void,
        row_scale: *const f32,
        col_abs: *const f32,
        w_iq: *const c_void,
        h_in: *const c_void,
        h_bits: *mut c_void,
        h_alpha: *mut f32,
        cand_ids: *mut i32,
        cand_vals: *mut f32,
        dense_ids: *const i32,
        dense_vals: *const f32,
        topk_ids: *mut i32,
        topk_vals: *mut f32,
        out_rows: c_int,
        n_vocab: c_int,
        n_dense: c_int,
        c_per_warp: c_int,
        stream: CudaStream,
    );
}
