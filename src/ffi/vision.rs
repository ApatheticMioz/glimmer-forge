//! ViT-G/14 FFI.

use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

extern "C" {

    pub fn glimmer_vit_layernorm_f16(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut c_void,
        n: c_int,
        d: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_vit_layernorm_inplace(
        x: *mut f32,
        w: *const f32,
        b: *const f32,
        n: c_int,
        d: c_int,
        eps: f32,
        stream: CudaStream,
    );
    pub fn glimmer_vit_add_pos_permute(
        patch_proj: *const f32,
        pos_embd: *const f32,
        sp_perm: *const i32,
        h_out: *mut f32,
        n: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_vit_gemm(
        w: *const c_void,
        x: *const c_void,
        bias: *const f32,
        y: *mut c_void,
        m: c_int,
        n_out: c_int,
        k: c_int,
        wt_type: c_int,
        epilogue: c_int,
        stream: CudaStream,
    );
    pub fn glimmer_vit_rope_2d(
        q: *mut c_void,
        k: *mut c_void,
        pos_w: *const i32,
        pos_h: *const i32,
        n: c_int,
        rope_base: f32,
        stream: CudaStream,
    );
    pub fn glimmer_vit_flash_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        win_bounds: *const c_void,
        out: *mut c_void,
        n: c_int,
        scale: f32,
        stream: CudaStream,
    );
    pub fn glimmer_vit_pixel_shuffle(
        h_win: *const f32,
        inv_perm: *const i32,
        ds_perm: *const i32,
        out: *mut c_void,
        n_out: c_int,
        stream: CudaStream,
    );
}
