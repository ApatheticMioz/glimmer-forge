//! Paged attention / SWA commit FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

extern "C" {

    pub fn glimmer_swa_commit_stage(
        swa_stage: *const c_void,
        swa_pool: *mut c_void,
        meta: *const c_void,
        m: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        swa_q4: c_int,
    stream: CudaStream,
    );
    pub fn glimmer_paged_attn(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        m: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        swa_q4: c_int,
    stream: CudaStream,
    );
    pub fn glimmer_paged_attn_gate_q8(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        swa_q4: c_int,
    stream: CudaStream,
    );
    pub fn glimmer_attn_init(stream: CudaStream);
    pub fn glimmer_paged_attn_gate_qe(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        // Non-null: fused gate epilogue also writes gated F16 [M, 4096]
        // (wo-LoRA input) from registers (WRITE_LORA_X=true). Null: <false>.
        lora_x_out: *mut c_void,
        m: c_int,
        m_pad: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        swa_q4: c_int,
    stream: CudaStream,
    );
}
