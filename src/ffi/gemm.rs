//! Q4TC / Q4TC_QE / W8A8 FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

/// Whether the drafter gets its own persistent-QE workspace (owner 1).
/// `GLIMMER_QE_SPLIT_WS=0` disables the separate 32 MiB owner-1 allocation
/// (owner 1 aliases owner 0 in `qe_workspace_get`); unset or any other value
/// is the default `1` (per-owner isolation). Mirrors the CUDA-side check in
/// `cuda/gemm/dispatch.cu`.
pub(crate) fn qe_split_ws_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("GLIMMER_QE_SPLIT_WS").map(|v| v.trim() != "0").unwrap_or(true))
}

/// Scoped switch to the DFlash drafter's own persistent-QE workspace
/// (owner 1). Restores the previous owner on drop so target launches always
/// use owner 0; nested guards restore correctly. When
/// `GLIMMER_QE_SPLIT_WS=0` the owner is left unchanged: the CUDA side
/// aliases owner 1 onto owner 0, so there is no separate workspace to
/// switch to.
pub(crate) struct QeOwnerGuard {
    prev: c_int,
}

impl QeOwnerGuard {
    pub(crate) fn draft() -> Self {
        let prev = unsafe { glimmer_qe_get_owner() };
        if qe_split_ws_enabled() {
            unsafe { glimmer_qe_set_owner(1) };
        }
        Self { prev }
    }
}

impl Drop for QeOwnerGuard {
    fn drop(&mut self) {
        unsafe { glimmer_qe_set_owner(self.prev) };
    }
}

extern "C" {

    pub fn glimmer_q4tc_matmul(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        xq: *const c_void,
        ratios: *const f32,
        scales: *const f32,
        sums: *const c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_q4tcqe_matmul_glu(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_q4tcqe_matmul_glu_split(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_swiglu_gated_to_qe(
        gated: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    pub fn glimmer_q4tc_matmul_chunk_ws(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        xq: *const c_void,
        ratios: *const f32,
        scales: *const f32,
        sums: *const c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_q4tcqe_init(stream: CudaStream);
    /// Select the persistent-QE workspace owner for this thread (0 = target,
    /// 1 = DFlash drafter). Separate ticket/flags/K-split workspace per owner.
    pub fn glimmer_qe_set_owner(owner: c_int);
    pub fn glimmer_qe_get_owner() -> c_int;
    pub fn glimmer_qe_init_workspace(owner: c_int, stream: CudaStream);
    pub fn glimmer_q4tcqe_matmul(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_q4kqe_init(stream: CudaStream);
    pub fn glimmer_q4kqe_matmul(
        w: *const c_void,
        h: *const c_void,
        xq: *const c_void,
        xs32: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        rows: c_int,
        cols: c_int,
        m: c_int,
        m_pad: c_int,
        y_stride: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_quant_half_to_q4kqe(
        x: *const c_void,
        xq: *mut c_void,
        xs32: *mut c_void,
        sx: *mut f32,
        m: c_int,
        k: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_rmsnorm_to_q4kqe(
        x: *const c_void,
        weight_f16: *const c_void,
        xq: *mut c_void,
        xs32: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    pub fn glimmer_swiglu_to_q4kqe(
        gu: *const c_void,
        xq: *mut c_void,
        xs32: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        lora_x_out: *mut c_void,
        stream: CudaStream,
    );
    pub fn glimmer_w8a8_init() -> c_int;
    pub fn glimmer_w8a8_quant_act(
        x0: *const c_void,
        x1: *const c_void,
        norm_w: *const f32,
        x_i8: *mut c_void,
        x_scale: *mut f32,
        m: c_int,
        cols: c_int,
        eps: f32,
        mode: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_w8a8_iq_qkvg_matmul(
        dq: *const c_void,
        rq: c_int,
        kq: c_int,
        dk: *const c_void,
        rk: c_int,
        kk: c_int,
        dv: *const c_void,
        rv: c_int,
        kv: c_int,
        dg: *const c_void,
        rg: c_int,
        kg: c_int,
        cols: c_int,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        y_stride: c_int,
        m: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_w8a8_iq_matmul(
        data: *const c_void,
        rows: c_int,
        cols: c_int,
        kind: c_int,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        y_stride: c_int,
        y_row_off: c_int,
        m: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_w8a8_q4tc_matmul(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        slabs: c_int,
        gps: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );
}
