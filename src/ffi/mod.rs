
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TokenMeta {
    pub pos: i32,
    pub kv_pos: i32,
    pub kv_len: i32,
    pub page_off: i32,
    pub swa_slot: i32,
    pub tree_base_kv: i32,
    pub tree_mask: u64,
}

// C ABI layout must stay byte-identical to `struct TokenMeta` in cuda/glimmer_common.cuh.
const _: () = assert!(std::mem::size_of::<TokenMeta>() == 32);
const _: () = assert!(std::mem::offset_of!(TokenMeta, tree_mask) == 24);

mod attn;
mod dflash;
mod gemm;
mod iq;
mod kernels;
mod vision;

pub use attn::*;
pub use dflash::*;
pub use gemm::*;
pub use iq::*;
pub use kernels::*;
pub use vision::*;
