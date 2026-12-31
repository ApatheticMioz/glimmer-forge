//! Q4TC weight loading and packing: Q4_K/Q4TC tensors, QEngine repacking,
//! and LoRA adapters, and residual projections. Public types live here;
//! packing and LoRA live in `q4tc`, `qe_repack`, and `lora`, and residual
//! projections live in `projection`.

mod lora;
mod projection;
mod q4k_qe;
mod q4tc;
mod qe_repack;

#[allow(unused_imports)]
pub use lora::{
    compute_lora_eff_scale, map_lora_module_name, LayerLora, LoraGroup, LoraModuleMapping,
    LoraSlice, LoraSpec, LoraTarget, TargetLora,
};
#[allow(unused_imports)]
pub use projection::ResidualProjection;
#[allow(unused_imports)]
pub use q4k_qe::{pack_q4k_qe_host, pack_q4k_qe_stacked, Q4kQeMatrix};
#[allow(unused_imports)]
pub use q4tc::{pack_q4k_stacked_to_tc, pack_q4k_to_row};
#[allow(unused_imports)]
pub use qe_repack::{
    pack_q4k_glu_to_qe, pack_q4k_stacked_to_mat, pack_q4k_stacked_to_qe,
    pack_q4k_stacked_to_qe_host, qe_enabled,
};

use crate::config::ModelConfig;
use crate::cuda::DevBuf;
use crate::gguf::{ggml_type_name, validate_uniform_q4k_bytes, GgmlType, GgufFile};
use anyhow::{anyhow, bail, Result};
use half::f16;
pub const GROUP: usize = 256;
pub const TILE: usize = 16;
pub const TILE_W_BYTES: usize = 2048; // 16 rows x 256 cols x 4 bits

/// Number of K-slabs (each slab has <= 32 groups of 256 cols so zero-point mma is <= 2 ops).
#[inline]
pub fn num_slabs(k: usize) -> usize {
    match k {
        33280 => 5, // 130 groups -> 5 x 26
        19968 => 3, // 78 groups  -> 3 x 26
        6656 => 1,  // 26 groups  -> 1 x 26
        4096 => 1,  // 16 groups  -> 1 x 16
        _ => {
            let groups = k / GROUP;
            groups.div_ceil(32)
        }
    }
}

/// GPU-resident packed Q4G256_TC matrix ready for sm_86 mma.m16n8k32 + mma.m16n8k16 zero-point fold.
pub struct Q4TcMatrix {
    pub rows: usize,
    pub cols: usize,
    pub slabs: usize,
    pub groups_per_slab: usize,
    pub w: DevBuf,  // [n_tiles][n_groups][32 lanes][64 bytes]
    pub s: DevBuf,  // [n_tiles][n_groups][8 r%8][2 r/8] fp16 (s_eff = s / 16.0)
    pub z: DevBuf,  // [n_tiles][slabs][32 lanes][16 u16 (8 pairs)] fp16 (z = m - 8*s)
}

/// Row-major Q4G256 matrix (for fast token_embd lookup on GPU).
pub struct Q4RowMatrix {
    pub qs: DevBuf, // [rows][cols/2] packed u8 (low=even, high=odd)
    pub sm: DevBuf, // [rows][cols/256] (fp16 s, fp16 m) = 4 bytes/group
}

/// GPU-resident QEngine-repacked Q4G256_TC matrix (`lo=q`, `hi=q^8`, packed `half2` `{o, s/grid}` + per-row `grid`).
pub struct Q4TcQeMatrix {
    pub rows: usize,
    pub cols: usize,
    pub w: DevBuf,    // [n_tiles][n_groups][4 k4][32 lanes][16 B]
    pub os: DevBuf,   // [n_tiles][n_groups][8 r8][2 x half2] = 64 B/(tile,group)
    pub grid: DevBuf, // [rows] f32 per-row power-of-2 grid
}

pub enum WeightMat {
    Qe(Q4TcQeMatrix),
    Legacy(Q4TcMatrix),
}

pub fn f32_to_f16_devbuf(vals: &[f32]) -> Result<DevBuf> {
    let h: Vec<u16> = vals.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
    DevBuf::from_slice(&h)
}

pub struct LayerWeights {
    pub is_swa: bool,
    pub attn_norm: DevBuf,         // [6656] f32
    pub attn_norm_f16: DevBuf,     // [6656] fp16
    pub qkvg: WeightMat,           // [8704, 6656] = Q(4096) | K(256) | V(256) | Gate(4096)
    pub q_norm: DevBuf,            // [128] f32
    pub k_norm: DevBuf,            // [128] f32
    pub wo: WeightMat,             // [6656, 4096]
    pub post_attn_norm: DevBuf,    // [6656] f32
    pub post_attn_norm_f16: DevBuf,// [6656] fp16
    pub ffn_norm: DevBuf,          // [6656] f32
    pub ffn_norm_f16: DevBuf,      // [6656] fp16
    pub ffn_gu: WeightMat,         // [39936, 6656] = Gate(19968) | Up(19968)
    pub ffn_down: WeightMat,       // [6656, 19968]
    pub post_ffn_norm: DevBuf,     // [6656] f32
    pub post_ffn_norm_f16: DevBuf, // [6656] fp16
}

pub struct TargetWeights {
    pub cfg: ModelConfig,
    pub tok_embd: Q4RowMatrix, // [202048, 6656]
    pub layers: Vec<LayerWeights>,
    pub output_norm: DevBuf,   // [6656] f32
    pub output_norm_f16: DevBuf, // [6656] fp16 (for `glimmer_rmsnorm_to_qe` / `glimmer_post_norm_add_rmsnorm_to_qe`)
    pub output: WeightMat,     // [202048, 6656] (Qe when `qe_enabled()`, Legacy when `GLIMMER_QE=0`)
}

fn check_q4k_tensor_header(g: &GgufFile, name: &str) -> Result<()> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.ggml_type != GgmlType::Q4K {
        bail!(
            "unsupported tensor '{}' type {} (raw_type={}): glimmer-forge Q4TC requires uniform Q4_K weights; \
             mixed-IQ or non-Q4_K GGUFs (e.g. GSQ-RCO IQ3_XXS, AtomicChat IQ4_XS) are supported by glimmer-turbo-win",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
    Ok(())
}

fn read_q4k_uniform(g: &GgufFile, name: &str) -> Result<Vec<u8>> {
    let (_, bytes) = g.tensor_bytes(name)?;
    validate_uniform_q4k_bytes(name, &bytes)?;
    Ok(bytes)
}

impl TargetWeights {
    pub fn load(g: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();
        // Upfront header/type validation before reading bytes or allocating VRAM (rejects wrong GGUFs cleanly)
        check_q4k_tensor_header(g, "token_embd.weight")?;
        check_q4k_tensor_header(g, "output.weight")?;
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            for suffix in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                check_q4k_tensor_header(g, &format!("{}.{}", p, suffix))?;
            }
        }

        // Single-pass read + uniform-Q4_K validation (avoids reading the 15+ GiB GGUF twice, which
        // exceeded 120s on WSL /mnt/d 9p storage).
        let emb_bytes = read_q4k_uniform(g, "token_embd.weight")?;
        let tok_embd = pack_q4k_to_row(&emb_bytes, cfg.n_vocab, cfg.n_embd)?;
        drop(emb_bytes);

        let use_qe = qe_enabled()?;
        let out_bytes = read_q4k_uniform(g, "output.weight")?;
        let output = pack_q4k_stacked_to_mat(&[(&out_bytes, cfg.n_vocab)], cfg.n_embd, use_qe)?;
        drop(out_bytes);
        let out_norm_v = g.tensor_f32("output_norm.weight")?;
        let output_norm = DevBuf::from_slice(&out_norm_v)?;
        let output_norm_f16 = f32_to_f16_devbuf(&out_norm_v)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            let wq = read_q4k_uniform(g, &format!("{}.attn_q.weight", p))?;
            let wk = read_q4k_uniform(g, &format!("{}.attn_k.weight", p))?;
            let wv = read_q4k_uniform(g, &format!("{}.attn_v.weight", p))?;
            let wg = read_q4k_uniform(g, &format!("{}.attn_gate.weight", p))?;
            let qkvg = pack_q4k_stacked_to_mat(
                &[(&wq, q_dim), (&wk, kv_dim), (&wv, kv_dim), (&wg, q_dim)],
                cfg.n_embd,
                use_qe,
            )?;
            drop((wq, wk, wv, wg));

            let wo_b = read_q4k_uniform(g, &format!("{}.attn_output.weight", p))?;
            let wo = pack_q4k_stacked_to_mat(&[(&wo_b, cfg.n_embd)], q_dim, use_qe)?;
            drop(wo_b);

            let fgate = read_q4k_uniform(g, &format!("{}.ffn_gate.weight", p))?;
            let fup = read_q4k_uniform(g, &format!("{}.ffn_up.weight", p))?;
            let ffn_gu = if use_qe {
                WeightMat::Qe(pack_q4k_glu_to_qe(
                    &[(&fgate, cfg.n_ff), (&fup, cfg.n_ff)],
                    cfg.n_embd,
                )?)
            } else {
                pack_q4k_stacked_to_mat(
                    &[(&fgate, cfg.n_ff), (&fup, cfg.n_ff)],
                    cfg.n_embd,
                    false,
                )?
            };
            drop((fgate, fup));

            let fdn = read_q4k_uniform(g, &format!("{}.ffn_down.weight", p))?;
            let ffn_down = pack_q4k_stacked_to_mat(&[(&fdn, cfg.n_embd)], cfg.n_ff, use_qe)?;
            drop(fdn);

            let attn_norm_v = g.tensor_f32(&format!("{}.attn_norm.weight", p))?;
            let post_attn_norm_v = g.tensor_f32(&format!("{}.post_attention_norm.weight", p))?;
            let ffn_norm_v = g.tensor_f32(&format!("{}.ffn_norm.weight", p))?;
            let post_ffn_norm_v = g.tensor_f32(&format!("{}.post_ffw_norm.weight", p))?;

            layers.push(LayerWeights {
                is_swa: cfg.is_swa(il),
                attn_norm: DevBuf::from_slice(&attn_norm_v)?,
                attn_norm_f16: f32_to_f16_devbuf(&attn_norm_v)?,
                qkvg,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?)?,
                wo,
                post_attn_norm: DevBuf::from_slice(&post_attn_norm_v)?,
                post_attn_norm_f16: f32_to_f16_devbuf(&post_attn_norm_v)?,
                ffn_norm: DevBuf::from_slice(&ffn_norm_v)?,
                ffn_norm_f16: f32_to_f16_devbuf(&ffn_norm_v)?,
                ffn_gu,
                ffn_down,
                post_ffn_norm: DevBuf::from_slice(&post_ffn_norm_v)?,
                post_ffn_norm_f16: f32_to_f16_devbuf(&post_ffn_norm_v)?,
            });
            let pct = (2 + (il + 1) * 70 / cfg.n_layer.max(1)).min(72) as u8;
            crate::cli::ui::startup_progress(
                "loading",
                pct,
                &format!("{}/{} layers", il + 1, cfg.n_layer),
            );
        }

        let (free, total) = crate::cuda::vram_info()?;
        tracing::debug!(
            "Loaded TargetWeights ({} layers) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            cfg.n_layer,
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            cfg: cfg.clone(),
            tok_embd,
            layers,
            output_norm,
            output_norm_f16,
            output,
        })
    }
}
