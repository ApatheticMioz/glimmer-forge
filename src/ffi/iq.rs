//! MixedIq FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

// Pointer alias for the Worker 2 IQ-QE matmul entry points (ABI-identical
// to `*mut c_void`; the existing IQ declarations spell the same pointers
// out as `*const c_void` / `*mut c_void`).
pub type CudaPtr = *mut c_void;

extern "C" {

    pub fn glimmer_iq_embd_rmsnorm(
        bf16_embd_uva: *const c_void,
        tokens: *const i32,
        vis_embds: *const c_void,
        layer0_attn_norm: *const f32,
        residual_out: *mut c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_iq_post_norm_add(
        delta: *const c_void,
        post_w: *const f32,
        next_pre_w: *const f32,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_attn_gate(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_swiglu(
        gu: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_rmsnorm_only(
        x: *const c_void,
        weight: *const f32,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        cols: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_iq_quant_half(
        x: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_q8_kv_pair_mma(
        data_k: *const c_void,
        data_v: *const c_void,
        kv_rows: c_int,
        cols: c_int,
        xq: *const c_void,
        sx32: *const f32,
        yk: *mut c_void,
        yv: *mut c_void,
        y_stride: c_int,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_q8_kv_pair_m1(
        data_k: *const c_void,
        data_v: *const c_void,
        kv_rows: c_int,
        cols: c_int,
        xq: *const c_void,
        sx32: *const f32,
        yk: *mut c_void,
        yv: *mut c_void,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_matmul(
        data: *const c_void,
        rows: c_int,
        cols: c_int,
        kind: c_int,
        xq: *const c_void,
        sx32: *const f32,
        xsum16: *const c_void,
        y: *mut c_void,
        y_stride: c_int,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_quant_half(
        x_f16: *const c_void,
        xq: *mut c_void,
        xs8: *mut c_void,
        sx: *mut f32,
        m: c_int,
        k: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_embd_rmsnorm(
        embd_bf16: *const c_void,
        tok_ids: *const i32,
        vis_embds_f16: *const c_void,
        norm_w_f32: *const f32,
        residual_f16: *mut c_void,
        xq: *mut c_void,
        xs8: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_post_norm_add(
        sub_out_f16: *const c_void,
        post_w_f32: *const f32,
        residual_f16: *mut c_void,
        tap_dst_f16: *mut c_void,
        next_pre_w_f32: *const f32,
        xq: *mut c_void,
        xs8: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_swiglu(
        gu_f16: *const c_void,
        xq: *mut c_void,
        xs8: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_attn_gate(
        attn_out_f16: *const c_void,
        qkvg_f16: *const c_void,
        xq: *mut c_void,
        xs8: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_q8_kv_pair_mma(
        w_k: *const c_void,
        w_v: *const c_void,
        xq: *const c_void,
        sx: *const f32,
        y_k: *mut c_void,
        y_v: *mut c_void,
        kv_rows: c_int,
        cols: c_int,
        m: c_int,
        m_pad: c_int,
        y_stride: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_iq_qe_init(stream: CudaStream);
    pub fn glimmer_iq_qe_matmul(
        w: CudaPtr,
        kind: i32,
        xq: CudaPtr,
        xs8: CudaPtr,
        sx: *const f32,
        y_f16: CudaPtr,
        rows: i32,
        cols: i32,
        m: i32,
        m_pad: i32,
        y_stride: i32,
        stream: CudaStream,
    );
}
