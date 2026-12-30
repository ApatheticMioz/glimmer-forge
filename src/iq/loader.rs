//! GGUF tensor loading, `MixedIqWeights::load`, and drafter/mmproj compatibility validation.

use super::{BlockKind, IQ_GROUP, IQ_TILE, MappedPinnedBuf, MixedLayerWeights, MixedMatrix, MixedIqWeights};
use crate::config::ModelConfig;
use crate::cuda::{vram_info, DevBuf};
use crate::gguf::{ggml_type_name, GgufFile};
use anyhow::{anyhow, bail, Context, Result};
use half::f16;

#[cfg(test)]
use std::path::Path;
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
