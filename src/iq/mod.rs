//! Profile 2 (`2M` pool, ISTA GSQ-RCO IQ3_XXS) standalone mixed-quant weight container,
//! exact `ggml-quants.c` CPU reference decoders, and Option 1+ fragment-major lossless repack.

pub mod dequant_ref;
pub mod pack;
pub mod tables;

pub use dequant_ref::dequantize_row_ref;
pub use pack::pack_mixed_stacked;
pub use tables::{IQ_GROUP, IQ_TILE};

use crate::config::ModelConfig;
use crate::cuda::{cuda_check, vram_info, DevBuf};
use crate::gguf::{ggml_type_name, GgufFile};
use anyhow::{anyhow, bail, Context, Result};
use half::f16;
#[cfg(test)]
use std::path::Path;
use std::ffi::{c_int, c_void};
use std::ptr;

// ============================================================================
// BlockKind Taxonomy & Exact Geometry
// ============================================================================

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

    /// Repacked slab bytes per (16 rows x 256 cols). Zero VRAM growth: == 16 * native_bytes_per_256!
    #[inline]
    pub fn slab_bytes(self) -> usize {
        IQ_TILE * self.native_bytes_per_256()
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
    pub output: MixedMatrix,            // [202048, 6656] (IQ4_XS in ISTA)
}

fn check_mixed_tensor_kind(g: &GgufFile, name: &str) -> Result<BlockKind> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    BlockKind::from_raw_type(info.raw_type).ok_or_else(|| {
        anyhow!(
            "unsupported tensor '{}' type {} (raw_type={}) for MixedIqWeights",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        )
    })
}

fn check_f32_tensor(g: &GgufFile, name: &str) -> Result<()> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.raw_type != 0 {
        bail!(
            "expected F32 (raw_type=0) for norm tensor '{}', got {} (raw_type={})",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
    Ok(())
}

#[inline]
fn q4k_subblock_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Validate a DFlash-2 drafter GGUF and report its `Q4_K` matrix layout:
/// - `Ok(true)`: every `Q4_K` tensor uses uniform group-256 blocks (`Q4TcMatrix` fast path).
/// - `Ok(false)`: every `Q4_K` tensor is valid standard non-uniform `Q4_K` (`MixedMatrix` IQ path).
/// - `Err(_)`: unsupported tensor types, malformed shapes/byte sizes, or non-finite block headers.
pub fn validate_dflash_q4k_compat(g: &GgufFile) -> Result<bool> {
    let mut saw_q4k = false;
    let mut all_uniform = true;
    for (name, info) in &g.tensors {
        match info.raw_type {
            // F32 norms / conv bases and BF16 conv projections / selector tables.
            0 | 30 => {}
            12 => {
                saw_q4k = true;
                let cols = *info.dims.first().unwrap_or(&0);
                let rows = *info.dims.get(1).unwrap_or(&1);
                if cols == 0 || !cols.is_multiple_of(IQ_GROUP) || rows == 0 || !rows.is_multiple_of(IQ_TILE) {
                    bail!(
                        "malformed DFlash Q4_K tensor '{}': dims {:?} (require cols % {} == 0 and rows % {} == 0)",
                        name,
                        info.dims,
                        IQ_GROUP,
                        IQ_TILE
                    );
                }
                if info.dims.iter().skip(2).any(|&d| d != 1) {
                    bail!("malformed DFlash Q4_K tensor '{}': unexpected dims {:?}", name, info.dims);
                }
                let expected_bytes = rows * (cols / IQ_GROUP) * Q4K_BLOCK_BYTES;
                if info.nbytes != expected_bytes {
                    bail!(
                        "malformed DFlash Q4_K tensor '{}': byte size {} != expected {} (rows={}, cols={})",
                        name,
                        info.nbytes,
                        expected_bytes,
                        rows,
                        cols
                    );
                }
                let (_, bytes) = g.tensor_bytes(name)?;
                if bytes.len() != expected_bytes || !bytes.len().is_multiple_of(Q4K_BLOCK_BYTES) {
                    bail!(
                        "malformed DFlash Q4_K tensor '{}': actual byte length {} != expected {}",
                        name,
                        bytes.len(),
                        expected_bytes
                    );
                }
                let (blocks, _) = bytes.as_chunks::<Q4K_BLOCK_BYTES>();
                let n_blocks = blocks.len();
                // Fail loudly on any non-finite f16 block header across the whole tensor.
                for (bi, blk) in blocks.iter().enumerate() {
                    let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                    let dm_bits = u16::from_le_bytes([blk[2], blk[3]]);
                    if (d_bits & 0x7C00) == 0x7C00 || (dm_bits & 0x7C00) == 0x7C00 {
                        bail!(
                            "tensor '{}' has non-finite Q4_K block header at super-block {}: d={}, dmin={}",
                            name,
                            bi,
                            f16::from_bits(d_bits).to_f32(),
                            f16::from_bits(dm_bits).to_f32()
                        );
                    }
                }
                if all_uniform && n_blocks > 0 {
                    let block_is_uniform = |blk: &[u8]| -> bool {
                        let d = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                        let dmin = f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])).to_f32();
                        if d == 0.0 && dmin == 0.0 {
                            return true;
                        }
                        let scales: &[u8; 12] = blk[4..16].try_into().unwrap();
                        let (sc0, m0) = q4k_subblock_scale_min(scales, 0);
                        (1..8).all(|j| {
                            let (scj, mj) = q4k_subblock_scale_min(scales, j);
                            !(d != 0.0 && scj != sc0) && !(dmin != 0.0 && mj != m0)
                        })
                    };
                    let step = (n_blocks / 1024).max(1);
                    let mut bi = 0usize;
                    while bi < n_blocks {
                        if !block_is_uniform(&blocks[bi]) {
                            all_uniform = false;
                            break;
                        }
                        bi += step;
                    }
                    if all_uniform && !(n_blocks - 1).is_multiple_of(step) && !block_is_uniform(&blocks[n_blocks - 1]) {
                        all_uniform = false;
                    }
                }
            }
            other => {
                bail!(
                    "unsupported DFlash drafter tensor '{}' type {} (raw_type={}); expected Q4_K (12), F32 (0), or BF16 (30)",
                    name,
                    ggml_type_name(other),
                    other
                );
            }
        }
    }
    if !saw_q4k {
        bail!("DFlash drafter GGUF contains no Q4_K matrices");
    }
    Ok(all_uniform)
}

const Q4K_BLOCK_BYTES: usize = 144;

pub fn validate_mmproj_compat(g: &GgufFile) -> Result<()> {
    let has_q8_only = g.tensors.values().any(|t| t.raw_type == 8)
        && !g.tensors.values().any(|t| t.raw_type == 3);
    if has_q8_only {
        bail!(
            "incompatible Q8_0-only mmproj GGUF (vision.rs requires Meta official mmproj-Muse-Glimmer-1.5-30B-INT4.gguf)"
        );
    }
    Ok(())
}

fn read_tensor_bytes_checked(g: &GgufFile, name: &str, expected_bytes: usize) -> Result<Vec<u8>> {
    let (info, bytes) = g.tensor_bytes(name)?;
    if bytes.len() != expected_bytes {
        bail!(
            "tensor '{}' size mismatch: got {} bytes (raw_type={}), expected {} bytes",
            name,
            bytes.len(),
            info.raw_type,
            expected_bytes
        );
    }
    Ok(bytes)
}

impl MixedIqWeights {
    pub fn load(g: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();

        // 1. Validate embedding (BF16 = raw_type 30), norms (F32 = 0), and all mixed matrix tensors up front.
        let emb_info = g
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| anyhow!("missing tensor: token_embd.weight"))?;
        if emb_info.raw_type != 30 {
            bail!(
                "MixedIqWeights expects BF16 (raw_type=30) token_embd.weight, got {} (raw_type={})",
                ggml_type_name(emb_info.raw_type),
                emb_info.raw_type
            );
        }
        let expected_emb_bytes = cfg.n_vocab * cfg.n_embd * 2;
        if emb_info.dims != vec![cfg.n_embd, cfg.n_vocab] {
            bail!(
                "token_embd.weight dims mismatch: {:?}, expected [{}, {}]",
                emb_info.dims,
                cfg.n_embd,
                cfg.n_vocab
            );
        }

        let out_kind = check_mixed_tensor_kind(g, "output.weight")?;
        check_f32_tensor(g, "output_norm.weight")?;

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let mut layer_kinds = Vec::with_capacity(cfg.n_layer);
        let mut total_gpu_weight_bytes = 0usize;

        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            for norm_suf in [
                "attn_norm.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "post_attention_norm.weight",
                "ffn_norm.weight",
                "post_ffw_norm.weight",
            ] {
                check_f32_tensor(g, &format!("{}.{}", p, norm_suf))?;
            }
            let k_q = check_mixed_tensor_kind(g, &format!("{}.attn_q.weight", p))?;
            let k_k = check_mixed_tensor_kind(g, &format!("{}.attn_k.weight", p))?;
            let k_v = check_mixed_tensor_kind(g, &format!("{}.attn_v.weight", p))?;
            let k_g = check_mixed_tensor_kind(g, &format!("{}.attn_gate.weight", p))?;
            let k_o = check_mixed_tensor_kind(g, &format!("{}.attn_output.weight", p))?;
            let k_fg = check_mixed_tensor_kind(g, &format!("{}.ffn_gate.weight", p))?;
            let k_fu = check_mixed_tensor_kind(g, &format!("{}.ffn_up.weight", p))?;
            let k_fd = check_mixed_tensor_kind(g, &format!("{}.ffn_down.weight", p))?;
            layer_kinds.push((k_q, k_k, k_v, k_g, k_o, k_fg, k_fu, k_fd));

            total_gpu_weight_bytes += (q_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_q.slab_bytes();
            total_gpu_weight_bytes += (kv_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_k.slab_bytes();
            total_gpu_weight_bytes += (kv_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_v.slab_bytes();
            total_gpu_weight_bytes += (q_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_g.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_embd / IQ_TILE) * (q_dim / IQ_GROUP) * k_o.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_ff / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_fg.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_ff / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_fu.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_embd / IQ_TILE) * (cfg.n_ff / IQ_GROUP) * k_fd.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_embd * 4 + cfg.head_dim * 2) * 4;
        }
        total_gpu_weight_bytes +=
            (cfg.n_vocab / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * out_kind.slab_bytes()
                + cfg.n_embd * 4;

        let (free_vram, _) = vram_info()?;
        if total_gpu_weight_bytes > free_vram {
            bail!(
                "insufficient VRAM for MixedIqWeights: need {:.2} GiB, only {:.2} GiB free",
                total_gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                free_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        // 2. Allocate pinned mapped host memory for BF16 token_embd.weight (fail loudly, zero fallback!).
        let emb_bytes = read_tensor_bytes_checked(g, "token_embd.weight", expected_emb_bytes)?;
        let tok_embd_bf16 = MappedPinnedBuf::from_bytes(&emb_bytes)
            .context("failed to pin BF16 token_embd.weight on host")?;
        drop(emb_bytes);

        // 3. Load output.weight + output_norm.weight.
        let out_raw = read_tensor_bytes_checked(
            g,
            "output.weight",
            (cfg.n_vocab * (cfg.n_embd / IQ_GROUP)) * out_kind.native_bytes_per_256(),
        )?;
        let output = MixedMatrix::from_raw(&out_raw, cfg.n_vocab, cfg.n_embd, out_kind)?;
        drop(out_raw);
        let output_norm = DevBuf::from_slice(&g.tensor_f32("output_norm.weight")?)?;

        // 4. Load & repack all 52 layers.
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (il, &(k_q, k_k, k_v, k_g, k_o, k_fg, k_fu, k_fd)) in layer_kinds.iter().enumerate() {
            let p = format!("blk.{}", il);
            let load_mat = |suf: &str, rows: usize, cols: usize, kind: BlockKind| -> Result<MixedMatrix> {
                let raw_name = format!("{}.{}", p, suf);
                let exp = rows * (cols / IQ_GROUP) * kind.native_bytes_per_256();
                let raw = read_tensor_bytes_checked(g, &raw_name, exp)?;
                MixedMatrix::from_raw(&raw, rows, cols, kind)
            };

            layers.push(MixedLayerWeights {
                is_swa: cfg.is_swa(il),
                attn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_norm.weight", p))?)?,
                attn_q: load_mat("attn_q.weight", q_dim, cfg.n_embd, k_q)?,
                attn_k: load_mat("attn_k.weight", kv_dim, cfg.n_embd, k_k)?,
                attn_v: load_mat("attn_v.weight", kv_dim, cfg.n_embd, k_v)?,
                attn_gate: load_mat("attn_gate.weight", q_dim, cfg.n_embd, k_g)?,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?)?,
                wo: load_mat("attn_output.weight", cfg.n_embd, q_dim, k_o)?,
                post_attn_norm: DevBuf::from_slice(
                    &g.tensor_f32(&format!("{}.post_attention_norm.weight", p))?,
                )?,
                ffn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_norm.weight", p))?)?,
                ffn_gate: load_mat("ffn_gate.weight", cfg.n_ff, cfg.n_embd, k_fg)?,
                ffn_up: load_mat("ffn_up.weight", cfg.n_ff, cfg.n_embd, k_fu)?,
                ffn_down: load_mat("ffn_down.weight", cfg.n_embd, cfg.n_ff, k_fd)?,
                post_ffn_norm: DevBuf::from_slice(
                    &g.tensor_f32(&format!("{}.post_ffw_norm.weight", p))?,
                )?,
            });
        }

        let (free, total) = vram_info()?;
        tracing::info!(
            "Loaded MixedIqWeights ({} layers, {:.4} GiB GPU weights, {:.4} GiB pinned host BF16 embd) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            cfg.n_layer,
            total_gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            tok_embd_bf16.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            cfg: cfg.clone(),
            tok_embd_bf16,
            layers,
            output_norm,
            output,
        })
    }
}



/// Inspect a GGUF file header and compute exact GPU / host-embedding footprints for MixedIq.
#[cfg(test)]
#[derive(Debug, Clone)]
pub struct MixedGgufSummary {
    pub n_tensors: usize,
    pub data_offset: usize,
    pub file_len: usize,
    pub gpu_weight_bytes: usize,
    pub host_embd_bytes: usize,
    pub type_counts: [(u32, usize, usize); 15],
}

#[cfg(test)]
pub fn inspect_mixed_gguf_header<P: AsRef<Path>>(path: P) -> Result<(GgufFile, MixedGgufSummary)> {
    let file_len = std::fs::metadata(path.as_ref())?.len() as usize;
    let g = GgufFile::open(path.as_ref(), false)?;
    let raw_types: [u32; 15] = [0, 8, 10, 11, 12, 16, 17, 18, 19, 21, 22, 23, 29, 30, 42];
    let mut type_counts = [(0u32, 0usize, 0usize); 15];
    for (i, &rt) in raw_types.iter().enumerate() {
        type_counts[i].0 = rt;
    }

    let mut gpu_weight_bytes = 0usize;
    let mut host_embd_bytes = 0usize;

    for (name, info) in &g.tensors {
        let n_elems: usize = info.dims.iter().product();
        let nbytes = match info.raw_type {
            0 => n_elems * 4,
            1 | 30 => n_elems * 2,
            other => {
                let kind = BlockKind::from_raw_type(other).ok_or_else(|| {
                    anyhow!(
                        "tensor '{}' has unsupported raw_type {} ({})",
                        name,
                        other,
                        ggml_type_name(other)
                    )
                })?;
                let (bs, bb) = kind.block_size_and_bytes();
                if !n_elems.is_multiple_of(bs) {
                    bail!("tensor '{}' elems {} not divisible by {}", name, n_elems, bs);
                }
                (n_elems / bs) * bb
            }
        };

        let slot = type_counts
            .iter_mut()
            .find(|e| e.0 == info.raw_type)
            .ok_or_else(|| anyhow!("unexpected raw_type {}", info.raw_type))?;
        slot.1 += 1;
        slot.2 += nbytes;

        if name == "token_embd.weight" {
            host_embd_bytes += nbytes;
        } else {
            gpu_weight_bytes += nbytes;
        }
    }

    let summary = MixedGgufSummary {
        n_tensors: g.tensors.len(),
        data_offset: g.data_offset,
        file_len,
        gpu_weight_bytes,
        host_embd_bytes,
        type_counts,
    };
    Ok((g, summary))
}


// ============================================================================
// Unit Tests (CPU-only: GGUF header verification + all 13 BlockKind parity)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::dequant_ref::dequantize_repacked_slab_row;
    use super::pack::{read_u16_le, write_u16_le};
    use super::*;
    use crate::gguf::TensorInfo;
    use std::io::Write;
    use std::path::Path;
    #[cfg(windows)]
    use std::os::windows::fs::FileExt;
    #[cfg(unix)]
    use std::os::unix::fs::FileExt;

    #[cfg(windows)]
    const ISTA_GGUF_PATH: &str =
        r"D:\LLM\research\abliteration-issue8\models\ista\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf";
    #[cfg(not(windows))]
    const ISTA_GGUF_PATH: &str =
        "/mnt/d/LLM/research/abliteration-issue8/models/ista/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf";

    fn fill_deterministic_bytes(buf: &mut [u8], seed: u64) {
        let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
        for b in buf.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *b = (s & 0xFF) as u8;
        }
    }

    fn make_valid_synthetic_tile_bytes(kind: BlockKind, seed_base: u64) -> Vec<u8> {
        let b256 = kind.native_bytes_per_256();
        let mut raw = vec![0u8; IQ_TILE * b256];
        let d_pos = f16::from_f32(0.0625).to_le_bytes();
        let d_neg = f16::from_f32(-0.03125).to_le_bytes();
        let dmin_pos = f16::from_f32(0.015625).to_le_bytes();

        for row in 0..IQ_TILE {
            let blk = &mut raw[row * b256..(row + 1) * b256];
            fill_deterministic_bytes(blk, seed_base + row as u64 * 97 + kind as u64 * 1009);
            let d_bytes = if row % 2 == 0 { d_pos } else { d_neg };
            match kind {
                BlockKind::Q8_0 => {
                    for ib in 0..8 {
                        blk[ib * 34..ib * 34 + 2].copy_from_slice(&d_bytes);
                    }
                }
                BlockKind::Q2_0 => {
                    for ib in 0..4 {
                        blk[ib * 18..ib * 18 + 2].copy_from_slice(&d_bytes);
                    }
                }
                BlockKind::Q2K => {
                    blk[80..82].copy_from_slice(&d_bytes);
                    blk[82..84].copy_from_slice(&dmin_pos);
                }
                BlockKind::Q3K => {
                    blk[108..110].copy_from_slice(&d_bytes);
                }
                BlockKind::Q4K => {
                    blk[0..2].copy_from_slice(&d_bytes);
                    blk[2..4].copy_from_slice(&dmin_pos);
                    // Force non-uniform scales across the 8 sub-blocks
                    blk[4..16].copy_from_slice(&[
                        3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E,
                    ]);
                }
                BlockKind::Iq4Xs => {
                    blk[0..2].copy_from_slice(&d_bytes);
                }
                BlockKind::Iq2Xxs
                | BlockKind::Iq2Xs
                | BlockKind::Iq2S
                | BlockKind::Iq3Xxs
                | BlockKind::Iq3S
                | BlockKind::Iq1S => {
                    blk[0..2].copy_from_slice(&d_bytes);
                }
                BlockKind::Iq1M => {
                    // Encode valid finite fp16 scale into top 4 bits of sc[0..3]
                    let bits = f16::from_f32(0.05).to_bits();
                    for i in 0..4 {
                        let nib = (bits >> (4 * i)) & 0xF;
                        let mut v = read_u16_le(blk, 48 + i * 2) & 0x0FFF;
                        v |= nib << 12;
                        write_u16_le(blk, 48 + i * 2, v);
                    }
                }
            }
        }
        raw
    }

    #[test]
    fn zero_growth_slab_sizes_match_native() {
        for kind in BlockKind::ALL {
            assert_eq!(kind.slab_bytes() % 16, 0, "{} slab not 16B aligned", kind.name());
            assert_eq!(
                kind.slab_bytes(),
                IQ_TILE * kind.native_bytes_per_256(),
                "{} slab bytes grew!",
                kind.name()
            );
        }
    }

    #[test]
    fn roundtrip_repack_and_dequant_parity_all_13_kinds_synthetic() {
        for kind in BlockKind::ALL {
            let b256 = kind.native_bytes_per_256();
            // Test 32 rows x 512 cols (2 row-tiles x 2 col-groups, stacked from 2 parts!)
            let part0 = make_valid_synthetic_tile_bytes(kind, 111);
            let part1 = make_valid_synthetic_tile_bytes(kind, 222);
            let mut part0_512 = Vec::with_capacity(16 * 2 * b256);
            let mut part1_512 = Vec::with_capacity(16 * 2 * b256);
            for r in 0..16 {
                part0_512.extend_from_slice(&part0[r * b256..(r + 1) * b256]);
                part0_512.extend_from_slice(&part1[r * b256..(r + 1) * b256]);
                part1_512.extend_from_slice(&part1[r * b256..(r + 1) * b256]);
                part1_512.extend_from_slice(&part0[r * b256..(r + 1) * b256]);
            }

            let packed = pack_mixed_stacked(&[(&part0_512, 16), (&part1_512, 16)], 512, kind)
                .unwrap_or_else(|e| panic!("pack failed for {}: {}", kind.name(), e));
            assert_eq!(
                packed.len(),
                part0_512.len() + part1_512.len(),
                "zero-growth check failed for {}",
                kind.name()
            );

            let slab_bytes = kind.slab_bytes();
            let mut ref_row = [0.0f32; 512];
            let mut rep_g = [0.0f32; 256];
            let mut max_err = 0.0f32;

            for row in 0..32 {
                let src_row = if row < 16 {
                    &part0_512[row * 2 * b256..(row + 1) * 2 * b256]
                } else {
                    &part1_512[(row - 16) * 2 * b256..(row - 15) * 2 * b256]
                };
                dequantize_row_ref(kind, src_row, &mut ref_row).unwrap();

                let tile = row / IQ_TILE;
                let r_in_tile = row % IQ_TILE;
                for g in 0..2 {
                    let slab_off = (tile * 2 + g) * slab_bytes;
                    dequantize_repacked_slab_row(
                        kind,
                        &packed[slab_off..slab_off + slab_bytes],
                        r_in_tile,
                        &mut rep_g,
                    )
                    .unwrap();
                    for c in 0..256 {
                        let err = (ref_row[g * 256 + c] - rep_g[c]).abs();
                        if err > max_err {
                            max_err = err;
                        }
                    }
                }
            }
            assert!(
                max_err == 0.0,
                "{}: max_abs_err = {} (expected 0.0)",
                kind.name(),
                max_err
            );
        }
    }

    #[test]
    fn ista_gguf_header_731_tensors_and_real_block_parity_all_13_kinds() {
        let path = Path::new(ISTA_GGUF_PATH);
        assert!(path.exists(), "missing ISTA GGUF at {}", ISTA_GGUF_PATH);

        let (g, sum) = inspect_mixed_gguf_header(path).unwrap();
        assert_eq!(sum.n_tensors, 731);
        assert_eq!(sum.data_offset, 13_124_096);
        assert_eq!(sum.file_len, 12_627_774_976);
        assert_eq!(sum.gpu_weight_bytes, 9_924_987_904);
        assert_eq!(sum.host_embd_bytes, 2_689_662_976);
        assert_eq!(
            sum.gpu_weight_bytes + sum.host_embd_bytes,
            12_614_650_880
        );

        let gpu_gib = sum.gpu_weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let emb_gib = sum.host_embd_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!((gpu_gib - 9.2434).abs() < 1e-4, "gpu_gib={}", gpu_gib);
        assert!((emb_gib - 2.5049).abs() < 1e-4, "emb_gib={}", emb_gib);

        // Verify exact tensor counts per type from the canonical ISTA map
        let expected_counts: &[(u32, usize)] = &[
            (0, 313),
            (30, 1),
            (8, 104),
            (10, 23),
            (11, 30),
            (12, 4),
            (16, 19),
            (17, 22),
            (18, 61),
            (19, 11),
            (21, 65),
            (22, 48),
            (23, 9),
            (29, 13),
            (42, 8),
        ];
        for &(rt, cnt) in expected_counts {
            let found = sum.type_counts.iter().find(|x| x.0 == rt).unwrap();
            assert_eq!(found.1, cnt, "count mismatch for raw_type={}", rt);
        }

        // Read one real 16xK tile from disk for EVERY ONE of the 13 BlockKinds and verify exact repack parity!
        let file = std::fs::File::open(path).unwrap();
        let mut tested = [false; 13];
        let mut entries: Vec<(&String, &TensorInfo)> = g.tensors.iter().collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));

        for (name, info) in entries {
            let Some(kind) = BlockKind::from_raw_type(info.raw_type) else {
                continue;
            };
            let idx = kind as usize;
            if tested[idx] {
                continue;
            }
            tested[idx] = true;

            let cols = info.dims[0];
            let rows = info.dims[1];
            assert!(rows >= 16 && cols % 256 == 0, "{} bad dims {:?}", name, info.dims);
            let n_groups = cols / 256;
            let row_bytes = n_groups * kind.native_bytes_per_256();
            let tile_bytes = 16 * row_bytes;
            let mut raw = vec![0u8; tile_bytes];
            let start = (g.data_offset + info.offset) as u64;
            let mut done = 0usize;
            while done < tile_bytes {
                #[cfg(windows)]
                let n = file.seek_read(&mut raw[done..], start + done as u64).unwrap();
                #[cfg(unix)]
                let n = file.read_at(&mut raw[done..], start + done as u64).unwrap();
                assert!(n > 0);
                done += n;
            }

            let packed = pack_mixed_stacked(&[(&raw, 16)], cols, kind).unwrap();
            assert_eq!(packed.len(), tile_bytes);

            let slab_bytes = kind.slab_bytes();
            let mut ref_row = vec![0.0f32; cols];
            let mut rep_g = [0.0f32; 256];
            let mut max_err = 0.0f32;

            for r in 0..16 {
                dequantize_row_ref(kind, &raw[r * row_bytes..(r + 1) * row_bytes], &mut ref_row).unwrap();
                for grp in 0..n_groups {
                    let off = grp * slab_bytes;
                    dequantize_repacked_slab_row(kind, &packed[off..off + slab_bytes], r, &mut rep_g).unwrap();
                    for c in 0..256 {
                        let e = (ref_row[grp * 256 + c] - rep_g[c]).abs();
                        if e > max_err {
                            max_err = e;
                        }
                    }
                }
            }
            assert!(
                max_err == 0.0,
                "real ISTA tensor {} ({}) parity max_err={}",
                name,
                kind.name(),
                max_err
            );
        }
        assert!(tested.iter().all(|&t| t), "did not cover all 13 kinds: {:?}", tested);
    }

    #[test]
    fn rejects_nonuniform_dflash_and_q8_mmproj_cleanly() {
        let mut p = std::env::temp_dir();
        p.push(format!("glimmer_iq_rej_{}.gguf", std::process::id()));
        struct Guard(std::path::PathBuf);
        impl Drop for Guard {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let _g = Guard(p.clone());

        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&2u64.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        for (name, tt, off) in [("blk.0.q.weight", 8u32, 0u64), ("blk.0.k.weight", 8u32, 64u64)] {
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&1u32.to_le_bytes());
            hdr.extend_from_slice(&32u64.to_le_bytes());
            hdr.extend_from_slice(&tt.to_le_bytes());
            hdr.extend_from_slice(&off.to_le_bytes());
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(&[0u8; 128]).unwrap();
        drop(f);

        let gf = GgufFile::open(&p, false).unwrap();
        assert!(validate_mmproj_compat(&gf).is_err());
        assert!(
            validate_dflash_q4k_compat(&gf).is_err(),
            "Q8_0-only DFlash tensor types must be rejected loudly"
        );
        assert!(BlockKind::from_raw_type(306).is_none());
        drop(gf);

        let write_q4k_dflash = |tag: &str, rows: usize, nonuniform: bool, nan_header: bool| -> (std::path::PathBuf, Guard) {
            let mut pd = std::env::temp_dir();
            pd.push(format!("glimmer_iq_dflash_{}_{}.gguf", tag, std::process::id()));
            let guard = Guard(pd.clone());
            let mut hd = Vec::new();
            hd.extend_from_slice(b"GGUF");
            hd.extend_from_slice(&3u32.to_le_bytes());
            hd.extend_from_slice(&1u64.to_le_bytes());
            hd.extend_from_slice(&0u64.to_le_bytes());
            let tname = "blk.0.attn_q.weight";
            hd.extend_from_slice(&(tname.len() as u64).to_le_bytes());
            hd.extend_from_slice(tname.as_bytes());
            hd.extend_from_slice(&2u32.to_le_bytes());
            hd.extend_from_slice(&256u64.to_le_bytes());
            hd.extend_from_slice(&(rows as u64).to_le_bytes());
            hd.extend_from_slice(&12u32.to_le_bytes());
            hd.extend_from_slice(&0u64.to_le_bytes());
            while hd.len() % 32 != 0 {
                hd.push(0);
            }
            let mut fd = std::fs::File::create(&pd).unwrap();
            fd.write_all(&hd).unwrap();
            for _ in 0..rows {
                let mut blk = vec![0u8; 144];
                let d = if nan_header { f16::from_f32(f32::NAN) } else { f16::from_f32(0.0625) };
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&f16::from_f32(0.015625).to_le_bytes());
                if nonuniform {
                    // Non-uniform sub-block scales/mins (standard ISTA Q4_K_M style).
                    blk[4..16].copy_from_slice(&[3, 19, 41, 63, 5, 22, 44, 60, 0x3A, 0x71, 0xC5, 0x9E]);
                } else {
                    // Uniform across all 8 sub-blocks: scale=3, min=5.
                    blk[4..16].copy_from_slice(&[3, 3, 3, 3, 5, 5, 5, 5, 0x53, 0x53, 0x53, 0x53]);
                }
                fd.write_all(&blk).unwrap();
            }
            drop(fd);
            (pd, guard)
        };

        // Meta-style uniform Q4_K DFlash -> Q4Tc fast path (`Ok(true)`).
        {
            let (path, _guard) = write_q4k_dflash("uniform", 16, false, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(
                validate_dflash_q4k_compat(&g).unwrap(),
                "uniform Meta-style DFlash Q4_K must select the Q4Tc fast path"
            );
        }

        // ISTA-style standard non-uniform Q4_K DFlash -> MixedMatrix IQ path (`Ok(false)`).
        {
            let (path, _guard) = write_q4k_dflash("nonuniform", 16, true, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(
                !validate_dflash_q4k_compat(&g).unwrap(),
                "standard non-uniform ISTA-style DFlash Q4_K must be accepted via MixedMatrix IQ path"
            );
        }

        // Corrupt non-finite header must fail loudly.
        {
            let (path, _guard) = write_q4k_dflash("nan", 16, false, true);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(validate_dflash_q4k_compat(&g).is_err());
        }

        // Malformed Q4_K shape (rows=1 is not a multiple of 16) must fail loudly, even if non-uniform.
        {
            let (path, _guard) = write_q4k_dflash("badshape", 1, true, false);
            let g = GgufFile::open(&path, false).unwrap();
            assert!(validate_dflash_q4k_compat(&g).is_err());
        }
    }
}
