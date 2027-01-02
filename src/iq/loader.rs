//! GGUF tensor loading, `MixedIqWeights::load`, and drafter/mmproj compatibility validation.

use super::dequant_ref::dequantize_row_ref;
use super::pack::get_scale_min_k4;
use super::{BlockKind, IQ_GROUP, IQ_TILE, MappedPinnedBuf, MixedLayerWeights, MixedMatrix, MixedIqWeights};
use crate::config::ModelConfig;
use crate::cuda::{vram_info, DevBuf};
use crate::gguf::{ggml_type_name, GgufFile};
use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use rayon::prelude::*;

#[cfg(test)]
use std::path::Path;
/// Effective kind plus optional source raw type when the loader transcodes a
/// native GGUF tensor into a supported block kind.
#[derive(Debug, Clone, Copy)]
struct MixedTensorKind {
    kind: BlockKind,
    transcode_raw: Option<u32>,
}

/// Q5_K / Q6_K are accepted only on `attn_k` / `attn_v`, where the loader
/// dequantizes to f32 and requantizes to Q8_0 (Ora 3.1bpw K/V tensors).
fn is_kv_transcode_raw_type(raw: u32) -> bool {
    raw == 13 || raw == 14
}

/// Classify a `token_embd.weight` raw type for the MixedIq host-BF16
/// embedding buffer. BF16 (raw_type=30) is copied unchanged; every other
/// accepted type must map to a `BlockKind` whose exact CPU reference decoder
/// (`dequantize_row_ref`) backs the row-wise dequantization at load time.
pub(super) fn token_embd_kind(raw_type: u32) -> Result<Option<BlockKind>> {
    if raw_type == 30 {
        return Ok(None);
    }
    BlockKind::from_raw_type(raw_type).map(Some).ok_or_else(|| {
        anyhow!(
            "MixedIqWeights expects BF16 (raw_type=30) or a quantized GGUF type with a MixedIq BlockKind \
             for token_embd.weight, got {} (raw_type={})",
            ggml_type_name(raw_type),
            raw_type
        )
    })
}

/// GGUF 2-D matrix shape check for `[cols, rows]` with optional trailing unit
/// dimensions (some exporters emit 4-D shapes such as `[6656, 202048, 1, 1]`).
pub(super) fn matrix_2d_dims_ok(dims: &[usize], cols: usize, rows: usize) -> bool {
    dims.len() >= 2 && dims[0] == cols && dims[1] == rows && dims[2..].iter().all(|&d| d == 1)
}

/// Dequantize a quantized `token_embd.weight` row-wise in parallel from its
/// native GGUF blocks into the existing host BF16 embedding buffer layout.
/// Each row is decoded with the exact CPU reference (`dequantize_row_ref`) and
/// converted to BF16; dimensions/byte lengths are validated before writing.
pub(super) fn dequantize_token_embd_to_bf16(
    kind: BlockKind,
    raw: &[u8],
    n_vocab: usize,
    n_embd: usize,
    dst: &mut [u8],
) -> Result<()> {
    if n_vocab == 0 || n_embd == 0 {
        bail!(
            "invalid token_embd.weight dimensions for {}: n_embd={}, n_vocab={}",
            kind.name(),
            n_embd,
            n_vocab
        );
    }
    if !n_embd.is_multiple_of(IQ_GROUP) {
        bail!(
            "token_embd.weight n_embd {} is not a multiple of {} for {}",
            n_embd,
            IQ_GROUP,
            kind.name()
        );
    }
    let row_raw = (n_embd / IQ_GROUP)
        .checked_mul(kind.native_bytes_per_256())
        .ok_or_else(|| anyhow!("token_embd.weight raw row byte size overflow"))?;
    let raw_expected = n_vocab
        .checked_mul(row_raw)
        .ok_or_else(|| anyhow!("token_embd.weight raw byte size overflow"))?;
    if raw.len() != raw_expected {
        bail!(
            "token_embd.weight raw byte length {} != expected {} (n_vocab={}, n_embd={}, kind={})",
            raw.len(),
            raw_expected,
            n_vocab,
            n_embd,
            kind.name()
        );
    }
    let row_bf16 = n_embd
        .checked_mul(2)
        .ok_or_else(|| anyhow!("token_embd.weight BF16 row byte size overflow"))?;
    let bf16_expected = n_vocab
        .checked_mul(row_bf16)
        .ok_or_else(|| anyhow!("token_embd.weight BF16 byte size overflow"))?;
    if dst.len() != bf16_expected {
        bail!(
            "token_embd.weight BF16 buffer byte length {} != expected {} (n_vocab={}, n_embd={})",
            dst.len(),
            bf16_expected,
            n_vocab,
            n_embd
        );
    }
    dst.par_chunks_mut(row_bf16)
        .zip(raw.par_chunks_exact(row_raw))
        .try_for_each(|(dst_row, src_row)| -> Result<()> {
            let mut f32_row = vec![0f32; n_embd];
            dequantize_row_ref(kind, src_row, &mut f32_row)?;
            for (j, v) in f32_row.iter().enumerate() {
                dst_row[2 * j..2 * j + 2].copy_from_slice(&bf16::from_f32(*v).to_le_bytes());
            }
            Ok(())
        })
        .context("failed to dequantize token_embd.weight to host BF16")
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

fn check_mixed_layer_tensor_kind(
    g: &GgufFile,
    name: &str,
    allow_kv_transcode: bool,
) -> Result<MixedTensorKind> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if let Some(kind) = BlockKind::from_raw_type(info.raw_type) {
        return Ok(MixedTensorKind { kind, transcode_raw: None });
    }
    if allow_kv_transcode && is_kv_transcode_raw_type(info.raw_type) {
        return Ok(MixedTensorKind { kind: BlockKind::Q8_0, transcode_raw: Some(info.raw_type) });
    }
    bail!(
        "unsupported tensor '{}' type {} (raw_type={}) for MixedIqWeights",
        name,
        ggml_type_name(info.raw_type),
        info.raw_type
    )
}

pub(super) fn dequant_q5_k_block(blk: &[u8], y: &mut [f32]) {
    debug_assert_eq!(blk.len(), 176);
    debug_assert_eq!(y.len(), 256);
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    let scales = &blk[4..16];
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut is = 0usize;
    let mut yoff = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in 0..4 {
        let (sc1, m1) = get_scale_min_k4(is, scales);
        let (sc2, m2) = get_scale_min_k4(is + 1, scales);
        let d1 = d * sc1 as f32;
        let d2 = d * sc2 as f32;
        let min1 = dmin * m1 as f32;
        let min2 = dmin * m2 as f32;
        let ql = &qs[j * 32..j * 32 + 32];
        for l in 0..32 {
            let lo = (ql[l] & 0x0F) as f32 + if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            y[yoff + l] = d1 * lo - min1;
        }
        for l in 0..32 {
            let hi = (ql[l] >> 4) as f32 + if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            y[yoff + 32 + l] = d2 * hi - min2;
        }
        yoff += 64;
        is += 2;
        u1 = u1.wrapping_shl(2);
        u2 = u2.wrapping_shl(2);
    }
}

pub(super) fn dequant_q6_k_block(blk: &[u8], y: &mut [f32]) {
    debug_assert_eq!(blk.len(), 210);
    debug_assert_eq!(y.len(), 256);
    let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    for n in 0..2 {
        let ql = &ql[n * 64..n * 64 + 64];
        let qh = &qh[n * 32..n * 32 + 32];
        let sc = &sc[n * 8..n * 8 + 8];
        let yb = &mut y[n * 128..n * 128 + 128];
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((ql[l] & 0x0F) | ((qh[l] & 3) << 4)) as i32 - 32;
            let q2 = ((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            yb[l] = d * (sc[is] as i8) as f32 * q1 as f32;
            yb[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
            yb[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
            yb[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
        }
    }
}

/// Transcode a native Q5_K/Q6_K tensor (multiple of 256 weights) into native
/// Q8_0 blocks (32 weights: f16 scale + 32 signed bytes), matching
/// `ggml-quants.c` reference decode and `quantize_row_q8_0_ref`.
pub(super) fn transcode_q_k_to_q8_0(raw_type: u32, raw: &[u8], n_elems: usize) -> Result<Vec<u8>> {
    let src_b256 = match raw_type {
        13 => 176usize,
        14 => 210usize,
        other => bail!("transcode_q_k_to_q8_0: unsupported raw_type {}", other),
    };
    if !n_elems.is_multiple_of(IQ_GROUP) {
        bail!("transcode_q_k_to_q8_0: n_elems {} not divisible by {}", n_elems, IQ_GROUP);
    }
    let n_groups = n_elems / IQ_GROUP;
    let exp = n_groups * src_b256;
    if raw.len() != exp {
        bail!("transcode_q_k_to_q8_0: raw.len() {} != expected {}", raw.len(), exp);
    }
    let mut out = vec![0u8; n_groups * 8 * 34];
    let mut vals = [0f32; 256];
    for g in 0..n_groups {
        let blk = &raw[g * src_b256..(g + 1) * src_b256];
        if raw_type == 13 {
            dequant_q5_k_block(blk, &mut vals);
        } else {
            dequant_q6_k_block(blk, &mut vals);
        }
        for ib in 0..8 {
            let v = &vals[ib * 32..ib * 32 + 32];
            let dst = &mut out[g * 272 + ib * 34..g * 272 + (ib + 1) * 34];
            let mut amax = 0.0f32;
            for &x in v {
                amax = amax.max(x.abs());
            }
            let d = amax / 127.0f32;
            let id = if d != 0.0 { 1.0f32 / d } else { 0.0f32 };
            dst[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            for j in 0..32 {
                let q = (v[j] * id).round().clamp(-127.0, 127.0) as i8;
                dst[2 + j] = q as u8;
            }
        }
    }
    Ok(out)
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

const Q4K_BLOCK_BYTES: usize = 144;

/// One 144-byte `Q4_K` super-block is uniform when all 8 sub-blocks share the
/// sub-block 0 scale/min (a zero `d`/`dmin` makes that sub-block's scale/min
/// irrelevant, matching `decode_q4k_block` in `src/weights/q4tc.rs`).
#[inline]
fn q4k_block_is_uniform(blk: &[u8]) -> bool {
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
}

/// Exhaustively check every `Q4_K` super-block in `bytes`: bail on a
/// non-multiple-of-144 length or any non-finite `d`/`dmin` header, and report
/// whether ALL blocks are uniform. No sampling: a single non-uniform block
/// anywhere must keep the tensor off the `Q4TcMatrix` path.
pub fn q4k_bytes_is_uniform(name: &str, bytes: &[u8]) -> Result<bool> {
    if !bytes.len().is_multiple_of(Q4K_BLOCK_BYTES) {
        bail!(
            "tensor '{}' has byte length {} which is not a multiple of the {}-byte Q4_K super-block size",
            name,
            bytes.len(),
            Q4K_BLOCK_BYTES
        );
    }
    let mut all_uniform = true;
    for (bi, blk) in bytes.chunks_exact(Q4K_BLOCK_BYTES).enumerate() {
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
        if all_uniform && !q4k_block_is_uniform(blk) {
            all_uniform = false;
        }
    }
    Ok(all_uniform)
}

/// Per-tensor uniformity for one named `Q4_K` tensor in `g`, after validating
/// its shape and byte size. The packing decision for a logical matrix group
/// (`qkv`, `wo`, `gu`, `down`, `fc`, `kv_ctx_all5`) is the AND of this
/// predicate over every constituent tensor — never a single global file flag.
pub fn q4k_tensor_is_uniform(g: &GgufFile, name: &str) -> Result<bool> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.raw_type != 12 {
        bail!(
            "expected Q4_K (raw_type=12) for tensor '{}', got {} (raw_type={})",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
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
    if bytes.len() != expected_bytes {
        bail!(
            "malformed DFlash Q4_K tensor '{}': actual byte length {} != expected {}",
            name,
            bytes.len(),
            expected_bytes
        );
    }
    q4k_bytes_is_uniform(name, &bytes)
}

/// File-level DFlash-2 drafter GGUF gate: every tensor must be F32 (0), BF16
/// (30), or a well-formed `Q4_K` (12) tensor with finite block headers, and at
/// least one `Q4_K` tensor must exist.
/// - `Ok(true)`: every `Q4_K` tensor is uniform (all blocks, no sampling).
/// - `Ok(false)`: at least one `Q4_K` tensor has a non-uniform block.
/// - `Err(_)`: unsupported tensor types, malformed shapes/byte sizes, or
///   non-finite block headers.
///
/// This is only a whole-file summary; `DFlash2Drafter::load` decides each
/// matrix group independently via `q4k_bytes_is_uniform` on its own bytes.
pub fn validate_dflash_q4k_compat(g: &GgufFile) -> Result<bool> {
    let mut saw_q4k = false;
    let mut all_uniform = true;
    for (name, info) in &g.tensors {
        match info.raw_type {
            // F32 norms / conv bases and BF16 conv projections / selector tables.
            0 | 30 => {}
            12 => {
                saw_q4k = true;
                if !q4k_tensor_is_uniform(g, name)? {
                    all_uniform = false;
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

        // 1. Validate embedding (BF16 raw_type 30 or any quantized GGUF type
        //    with a MixedIq BlockKind, dequantized to host BF16), norms
        //    (F32 = 0), and all mixed matrix tensors up front.
        let emb_info = g
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| anyhow!("missing tensor: token_embd.weight"))?;
        let emb_kind = token_embd_kind(emb_info.raw_type)?;
        let expected_emb_bytes = cfg.n_vocab * cfg.n_embd * 2;
        if !matrix_2d_dims_ok(&emb_info.dims, cfg.n_embd, cfg.n_vocab) {
            bail!(
                "token_embd.weight dims mismatch: {:?}, expected [{}, {}] with optional trailing unit dims",
                emb_info.dims,
                cfg.n_embd,
                cfg.n_vocab
            );
        }

        let out_kind = check_mixed_tensor_kind(g, "output.weight")?;
        let out_info = g
            .tensors
            .get("output.weight")
            .ok_or_else(|| anyhow!("missing tensor: output.weight"))?;
        if !matrix_2d_dims_ok(&out_info.dims, cfg.n_embd, cfg.n_vocab) {
            bail!(
                "output.weight dims mismatch: {:?}, expected [{}, {}] with optional trailing unit dims",
                out_info.dims,
                cfg.n_embd,
                cfg.n_vocab
            );
        }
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
            let k_q = check_mixed_layer_tensor_kind(g, &format!("{}.attn_q.weight", p), false)?;
            let k_k = check_mixed_layer_tensor_kind(g, &format!("{}.attn_k.weight", p), true)?;
            let k_v = check_mixed_layer_tensor_kind(g, &format!("{}.attn_v.weight", p), true)?;
            let k_g = check_mixed_layer_tensor_kind(g, &format!("{}.attn_gate.weight", p), false)?;
            let k_o = check_mixed_layer_tensor_kind(g, &format!("{}.attn_output.weight", p), false)?;
            let k_fg = check_mixed_layer_tensor_kind(g, &format!("{}.ffn_gate.weight", p), false)?;
            let k_fu = check_mixed_layer_tensor_kind(g, &format!("{}.ffn_up.weight", p), false)?;
            let k_fd = check_mixed_layer_tensor_kind(g, &format!("{}.ffn_down.weight", p), false)?;
            layer_kinds.push((k_q, k_k, k_v, k_g, k_o, k_fg, k_fu, k_fd));

            total_gpu_weight_bytes += (q_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_q.kind.slab_bytes();
            total_gpu_weight_bytes += (kv_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_k.kind.slab_bytes();
            total_gpu_weight_bytes += (kv_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_v.kind.slab_bytes();
            total_gpu_weight_bytes += (q_dim / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_g.kind.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_embd / IQ_TILE) * (q_dim / IQ_GROUP) * k_o.kind.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_ff / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_fg.kind.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_ff / IQ_TILE) * (cfg.n_embd / IQ_GROUP) * k_fu.kind.slab_bytes();
            total_gpu_weight_bytes += (cfg.n_embd / IQ_TILE) * (cfg.n_ff / IQ_GROUP) * k_fd.kind.slab_bytes();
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
        let tok_embd_bf16 = match emb_kind {
            None => {
                let emb_bytes = read_tensor_bytes_checked(g, "token_embd.weight", expected_emb_bytes)?;
                let buf = MappedPinnedBuf::from_bytes(&emb_bytes)
                    .context("failed to pin BF16 token_embd.weight on host")?;
                drop(emb_bytes);
                buf
            }
            Some(kind) => {
                let row_raw = (cfg.n_embd / IQ_GROUP) * kind.native_bytes_per_256();
                let raw_exp = cfg.n_vocab * row_raw;
                let raw = read_tensor_bytes_checked(g, "token_embd.weight", raw_exp)?;
                let buf = MappedPinnedBuf::alloc(expected_emb_bytes)
                    .context("failed to pin dequantized BF16 token_embd.weight on host")?;
                // SAFETY: `alloc` guarantees `host_ptr` is writable for `expected_emb_bytes`.
                let dst = unsafe { std::slice::from_raw_parts_mut(buf.host_ptr, expected_emb_bytes) };
                dequantize_token_embd_to_bf16(kind, &raw, cfg.n_vocab, cfg.n_embd, dst)?;
                drop(raw);
                buf
            }
        };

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
            let load_mat = |suf: &str, rows: usize, cols: usize, lk: MixedTensorKind| -> Result<MixedMatrix> {
                let raw_name = format!("{}.{}", p, suf);
                if let Some(rt) = lk.transcode_raw {
                    let n_elems = rows * cols;
                    let src_b256 = match rt {
                        13 => 176usize,
                        14 => 210usize,
                        _ => unreachable!(),
                    };
                    let exp = rows * (cols / IQ_GROUP) * src_b256;
                    let raw = read_tensor_bytes_checked(g, &raw_name, exp)?;
                    let q8 = transcode_q_k_to_q8_0(rt, &raw, n_elems)
                        .with_context(|| format!("failed to transcode {} to Q8_0", raw_name))?;
                    MixedMatrix::from_raw(&q8, rows, cols, BlockKind::Q8_0)
                } else {
                    let kind = lk.kind;
                    let exp = rows * (cols / IQ_GROUP) * kind.native_bytes_per_256();
                    let raw = read_tensor_bytes_checked(g, &raw_name, exp)?;
                    MixedMatrix::from_raw(&raw, rows, cols, kind)
                }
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
            let pct = (2 + (il + 1) * 70 / cfg.n_layer.max(1)).min(72) as u8;
            crate::cli::ui::startup_progress(
                "loading",
                pct,
                &format!("{}/{} layers", il + 1, cfg.n_layer),
            );
        }

        let (free, total) = vram_info()?;
        tracing::debug!(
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



#[cfg(test)]
#[derive(Debug, Clone)]
pub struct MixedGgufSummary {
    pub n_tensors: usize,
    pub data_offset: usize,
    pub file_len: usize,
    pub gpu_weight_bytes: usize,
    pub host_embd_bytes: usize,
    pub type_counts: Vec<(u32, usize, usize)>
}

#[cfg(test)]
pub fn inspect_mixed_gguf_header<P: AsRef<Path>>(path: P) -> Result<(GgufFile, MixedGgufSummary)> {
    use crate::gguf::GgmlType;
    let file_len = std::fs::metadata(path.as_ref())?.len() as usize;
    let g = GgufFile::open(path.as_ref(), false)?;
    // Canonical order for the 15 ISTA BlockKind/BF16 types plus the Q5_K/Q6_K
    // transcode types (13/14) present in Unsloth/Ora GGUFs; any other known
    // GGML type is appended lazily instead of failing.
    let canonical_types: [u32; 18] =
        [0, 1, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29, 30, 42];
    let mut type_counts: Vec<(u32, usize, usize)> =
        canonical_types.iter().map(|&rt| (rt, 0usize, 0usize)).collect();

    let mut gpu_weight_bytes = 0usize;
    let mut host_embd_bytes = 0usize;

    for (name, info) in &g.tensors {
        let n_elems: usize = info.dims.iter().product();
        let ggml_type = GgmlType::from_u32(info.raw_type);
        let (bs, bb) = ggml_type.block_size_and_bytes().ok_or_else(|| {
            anyhow!(
                "tensor '{}' has unsupported raw_type {} ({})",
                name,
                info.raw_type,
                ggml_type_name(info.raw_type)
            )
        })?;
        if !n_elems.is_multiple_of(bs) {
            bail!("tensor '{}' elems {} not divisible by {}", name, n_elems, bs);
        }
        let nbytes = (n_elems / bs)
            .checked_mul(bb)
            .ok_or_else(|| anyhow!("tensor '{}' byte size overflow", name))?;

        let slot = if let Some(slot) = type_counts
            .iter_mut()
            .find(|e| e.0 == info.raw_type)
        {
            slot
        } else {
            type_counts.push((info.raw_type, 0, 0));
            type_counts.last_mut().unwrap()
        };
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
