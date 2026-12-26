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
    pub fn glimmer_dflash_conv_side1_add(
        delta: *const c_void,
        dyn_buf: *const f32,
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
    pub fn glimmer_dflash_screen_init(
        w_kind: c_int,
        w0: *const c_void,
        w1: *const c_void,
        w2: *const c_void,
        basis_f16: *mut c_void,
        w_screen_w: *mut c_void,
        w_screen_os: *mut c_void,
        w_screen_grid: *mut c_void,
        stream: CudaStream,
    ) -> c_int;
    pub fn glimmer_dflash_screen_forward(
        w_kind: c_int,
        w0: *const c_void,
        w1: *const c_void,
        w2: *const c_void,
        basis_f16: *const c_void,
        w_screen_w: *const c_void,
        w_screen_os: *const c_void,
        w_screen_grid: *const c_void,
        h_norm: *const c_void,
        x_low_f16: *mut c_void,
        x_low_xq: *mut c_void,
        x_low_xs: *mut c_void,
        x_low_sx: *mut f32,
        logits_raw: *mut c_void,
        gmx_part: *mut c_void,
        pick_list: *mut i32,
        pick_count: *mut i32,
        topk_ids: *mut i32,
        topk_vals: *mut f32,
        out_rows: c_int,
        out_pad: c_int,
        stream: CudaStream,
    );
}
