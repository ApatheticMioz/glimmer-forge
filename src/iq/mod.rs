//! Profile 2 (`2M` pool, mixed IQ/K quant: ISTA GSQ-RCO IQ3_XXS, Ora 3.1bpw, or
//! quantized-token-embedding GGUFs such as Unsloth UD-IQ4_XS) standalone mixed-quant
//! weight container, exact `ggml-quants.c` CPU reference decoders, and Option 1+
//! fragment-major lossless repack. Any quantized `token_embd` whose raw type maps to a
//! `BlockKind` (e.g. IQ3_XXS or IQ4_XS) is dequantized row-wise to host BF16 at load,
//! and Q5_K/Q6_K K/V tensors are transcoded to Q8_0 (`loader.rs`).

pub mod dequant_ref;
pub mod loader;
pub mod pack;
pub mod tables;

#[cfg(test)]
mod tests;

pub use dequant_ref::dequantize_row_ref;
pub use loader::{q4k_bytes_is_uniform, validate_dflash_q4k_compat, validate_mmproj_compat};
pub use pack::pack_mixed_stacked;
pub use tables::{IQ_GROUP, IQ_TILE};

use crate::config::ModelConfig;
use crate::cuda::{cuda_check, DevBuf};
use anyhow::{bail, Result};
use std::ffi::{c_int, c_void};
use std::ptr;

// ===========================================================================
// BlockKind Taxonomy & Exact Geometry
// ===========================================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum BlockKind {
    Q8_0 = 0,
    Q2_0 = 1,
    Q4K = 2,
    Iq4Xs = 3,
    Iq2Xxs = 4,
    Iq3Xxs = 5,
    Iq3S = 6,
    Iq1S = 7,
    Q2K = 8,
    Q3K = 9,
    Iq2Xs = 10,
    Iq2S = 11,
    Iq1M = 12,
}

impl BlockKind {
    pub const ALL: [BlockKind; 13] = [
        Self::Q8_0,
        Self::Q2_0,
        Self::Q4K,
        Self::Iq4Xs,
        Self::Iq2Xxs,
        Self::Iq3Xxs,
        Self::Iq3S,
        Self::Iq1S,
        Self::Q2K,
        Self::Q3K,
        Self::Iq2Xs,
        Self::Iq2S,
        Self::Iq1M,
    ];

    pub fn from_raw_type(raw: u32) -> Option<Self> {
        match raw {
            8 => Some(Self::Q8_0),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            29 => Some(Self::Iq1M),
            42 => Some(Self::Q2_0),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Q8_0 => "Q8_0",
            Self::Q2_0 => "Q2_0",
            Self::Q4K => "Q4_K",
            Self::Iq4Xs => "IQ4_XS",
            Self::Iq2Xxs => "IQ2_XXS",
            Self::Iq3Xxs => "IQ3_XXS",
            Self::Iq3S => "IQ3_S",
            Self::Iq1S => "IQ1_S",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Iq2Xs => "IQ2_XS",
            Self::Iq2S => "IQ2_S",
            Self::Iq1M => "IQ1_M",
        }
    }

    /// Native GGML (block_elems, block_bytes).
    pub fn block_size_and_bytes(self) -> (usize, usize) {
        match self {
            Self::Q8_0 => (32, 34),
            Self::Q2_0 => (64, 18),
            Self::Q4K => (256, 144),
            Self::Iq4Xs => (256, 136),
            Self::Iq2Xxs => (256, 66),
            Self::Iq3Xxs => (256, 98),
            Self::Iq3S => (256, 110),
            Self::Iq1S => (256, 50),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Iq2Xs => (256, 74),
            Self::Iq2S => (256, 82),
            Self::Iq1M => (256, 56),
        }
    }

    /// Native bytes per 256-weight super-group in one row.
    #[inline]
    pub fn native_bytes_per_256(self) -> usize {
        let (bs, bb) = self.block_size_and_bytes();
        (IQ_GROUP / bs) * bb
    }

    /// Repacked slab bytes per (16 rows x 256 cols). Most kinds stay at
    /// 16 * native_bytes_per_256() (zero VRAM growth). IQ3_XXS uses 1632 B
    /// (+64 B, +4.08%) for pre-expanded per-lane 4-bit sign masks and a
    /// compact scale plane; Q3_K uses 1824 B (+64 B, +3.64%) for lane-major
    /// k4 blocks with byte-aligned per-half scales.
    #[inline]
    pub fn slab_bytes(self) -> usize {
        match self {
            Self::Iq3Xxs => 1632,
            Self::Q3K => 1824,
            _ => IQ_TILE * self.native_bytes_per_256(),
        }
    }
}

// ============================================================================
// Pinned Mapped Host Buffer (UVA Zero-Copy for BF16 token_embd.weight)
// ============================================================================


const CUDA_HOST_ALLOC_PORTABLE: u32 = 0x01;
const CUDA_HOST_ALLOC_MAPPED: u32 = 0x02;

extern "C" {
    fn cudaHostAlloc(p_host: *mut *mut c_void, size: usize, flags: u32) -> c_int;
    fn cudaHostGetDevicePointer(
        p_device: *mut *mut c_void,
        p_host: *mut c_void,
        flags: u32,
    ) -> c_int;
    fn cudaFreeHost(ptr: *mut c_void) -> c_int;
}

/// Pinned host memory mapped into CUDA Unified Virtual Addressing (`cudaHostAllocMapped`).
/// Fails loudly if pinning is unavailable (no silent fallback).
pub struct MappedPinnedBuf {
    pub host_ptr: *mut u8,
    pub dev_ptr: *const c_void,
    pub bytes: usize,
}

unsafe impl Send for MappedPinnedBuf {}
unsafe impl Sync for MappedPinnedBuf {}

impl MappedPinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let mut host_raw: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            cudaHostAlloc(
                &mut host_raw,
                alloc_bytes,
                CUDA_HOST_ALLOC_PORTABLE | CUDA_HOST_ALLOC_MAPPED,
            )
        };
        if rc != 0 || host_raw.is_null() {
            let _ = cuda_check(rc, "cudaHostAlloc(Portable|Mapped)");
            bail!(
                "failed to allocate {:.2} GiB pinned mapped host memory for BF16 token_embd.weight \
                 (cudaHostAlloc rc={}); increase OS locked-memory limit or use Profile 1 (UD-Q4_K_XL)",
                alloc_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                rc
            );
        }
        let mut dev_raw: *mut c_void = ptr::null_mut();
        let rc_dev = unsafe { cudaHostGetDevicePointer(&mut dev_raw, host_raw, 0) };
        if rc_dev != 0 || dev_raw.is_null() {
            unsafe {
                let _ = cudaFreeHost(host_raw);
            }
            cuda_check(rc_dev, "cudaHostGetDevicePointer")?;
            bail!("cudaHostGetDevicePointer returned null for mapped pinned BF16 embedding");
        }
        Ok(Self {
            host_ptr: host_raw as *mut u8,
            dev_ptr: dev_raw as *const c_void,
            bytes: alloc_bytes,
        })
    }

    pub fn from_bytes(src: &[u8]) -> Result<Self> {
        let buf = Self::alloc(src.len())?;
        // SAFETY: `alloc` guarantees `host_ptr` is writable for `bytes >= src.len()` bytes.
        // `cudaHostAlloc` does not zero memory, so initialize the whole allocation (including any
        // 16-byte minimum-size tail) before the buffer can be exposed as a slice.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), buf.host_ptr, src.len());
            std::ptr::write_bytes(buf.host_ptr.add(src.len()), 0, buf.bytes - src.len());
        }
        Ok(buf)
    }
}

impl Drop for MappedPinnedBuf {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.host_ptr as *mut c_void);
            }
            self.host_ptr = ptr::null_mut();
            self.dev_ptr = ptr::null();
        }
    }
}

// ============================================================================
// GPU Matrix & Model Containers
// ============================================================================

pub struct MixedMatrix {
    pub rows: usize,
    pub cols: usize,
    pub kind: BlockKind,
    pub data: DevBuf,
}

impl MixedMatrix {
    pub fn from_raw(raw: &[u8], rows: usize, cols: usize, kind: BlockKind) -> Result<Self> {
        Self::from_raw_parts(&[(raw, rows)], cols, kind)
    }

    /// Repack one or more vertically stacked native-format tensors (e.g. fused QKV/FFN-GU)
    /// into one fragment-major IQ slab matrix without host re-layout.
    pub fn from_raw_parts(parts: &[(&[u8], usize)], cols: usize, kind: BlockKind) -> Result<Self> {
        let rows: usize = parts.iter().map(|(_, r)| *r).sum();
        let packed = pack_mixed_stacked(parts, cols, kind)?;
        let data = DevBuf::from_slice(&packed)?;
        Ok(Self {
            rows,
            cols,
            kind,
            data,
        })
    }
}

pub struct MixedLayerWeights {
    pub is_swa: bool,
    pub attn_norm: DevBuf,      // [6656] f32
    pub attn_q: MixedMatrix,    // [4096, 6656]
    pub attn_k: MixedMatrix,    // [256, 6656]
    pub attn_v: MixedMatrix,    // [256, 6656]
    pub attn_gate: MixedMatrix, // [4096, 6656]
    pub q_norm: DevBuf,         // [128] f32
    pub k_norm: DevBuf,         // [128] f32
    pub wo: MixedMatrix,        // [6656, 4096]
    pub post_attn_norm: DevBuf, // [6656] f32
    pub ffn_norm: DevBuf,       // [6656] f32
    pub ffn_gate: MixedMatrix,  // [19968, 6656]
    pub ffn_up: MixedMatrix,    // [19968, 6656]
    pub ffn_down: MixedMatrix,  // [6656, 19968]
    pub post_ffn_norm: DevBuf,  // [6656] f32
}

pub struct MixedIqWeights {
    pub cfg: ModelConfig,
    pub tok_embd_bf16: MappedPinnedBuf, // [202048, 6656] BF16 on pinned mapped host RAM (zero VRAM)
    pub layers: Vec<MixedLayerWeights>,
    pub output_norm: DevBuf,            // [6656] f32
    pub output: MixedMatrix,            // [202048, 6656] (IQ4_XS in ISTA, Q4_K in UD-IQ4_XS)
}
