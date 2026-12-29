//! GGUF loading, tensor validation, and weight packing for the DFlash drafter.

use super::{DFLASH_N_EMBD, DF_RING_CAP, DF_TOP_K, HD_MAX_SCORE_PAGES, HD_STAGE_CHUNK_TOKS, HD_TOK_Q8_BYTES, DFlash2Drafter};
use crate::config::DraftConfig;
use crate::cuda::{vram_info, DevBuf, PinnedBuf};
use crate::gguf::{ggml_type_name, GgufFile};
use crate::iq::{BlockKind, MixedMatrix};
use crate::weights::{f32_to_f16_devbuf, pack_q4k_stacked_to_mat, pack_q4k_stacked_to_qe, qe_enabled, Q4TcQeMatrix, WeightMat};
use anyhow::{anyhow, bail, Result};
use half::f16;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

pub enum DraftWeightMat {
    /// Uniform Q4_K Tensor Core path: `WeightMat::Qe` (Q4TC_QE) when
    /// `qe_enabled()`, `WeightMat::Legacy` when `GLIMMER_QE=0`.
    Uniform(WeightMat),
    StdQ4K(MixedMatrix),
}

impl DraftWeightMat {
    #[inline]
    pub fn cols(&self) -> usize {
        match self {
            Self::Uniform(WeightMat::Qe(q)) => q.cols,
            Self::Uniform(WeightMat::Legacy(t)) => t.cols,
            Self::StdQ4K(m) => m.cols,
        }
    }

    /// True for the Tensor Core uniform-Q4_K path, false for the standard
    /// non-uniform `Q4_K` IQ path. Per-matrix: the activation quantizer that
    /// feeds a matmul is chosen from this, never from a global drafter flag.
    #[inline]
    pub fn is_q4tc(&self) -> bool {
        matches!(self, Self::Uniform(_))
    }

    /// True only for the Q4TC_QE sub-path of the uniform path (vs legacy
    /// Q8G256 `WeightMat::Legacy`).
    #[inline]
    pub fn is_qe(&self) -> bool {
        matches!(self, Self::Uniform(WeightMat::Qe(_)))
    }
}

/// Drafter-owned IQ8 activation scratch, allocated iff at least one packed
/// matrix is `StdQ4K` (zero extra VRAM when every matrix is `Q4Tc`).
/// Conv-side0 outputs are quantized by the fused `glimmer_dflash_conv_side0_to_iq8`
/// kernel directly into these buffers; there is no intermediate f16 buffer.
pub struct DraftStdQ4kScratch {
    pub iq_xq: DevBuf,    // [max_m_pad * max_k] bytes (uint2 IQ8 activation layout)
    pub iq_sx32: DevBuf,  // [max_m_pad * (max_k / 32)] f32
    pub iq_xsum16: DevBuf,// [max_m_pad * (max_k / 32)] short4
}

pub enum ConvProjWeights {
    F16(DevBuf),
    Qe(Q4TcQeMatrix),
}

pub struct DraftLayerWeights {
    pub attn_norm: DevBuf,      // [6656] f32
    pub attn_conv_base: DevBuf, // [6656, 2, 2] f32
    pub attn_conv_proj: ConvProjWeights, // [1664, 6656] fp16 or Q4TC_QE
    pub qkv: DraftWeightMat,    // [6144, 6656] = Q(4096) | K(1024) | V(1024)
    pub q_norm: DevBuf,         // [128] f32
    pub k_norm: DevBuf,         // [128] f32
    pub wo: DraftWeightMat,     // [6656, 4096]
    pub ffn_norm: DevBuf,       // [6656] f32
    pub ffn_conv_base: DevBuf,  // [6656, 2, 2] f32
    pub ffn_conv_proj: ConvProjWeights, // [1664, 6656] fp16 or Q4TC_QE
    pub ffn_gu: DraftWeightMat, // [39936, 6656]
    pub ffn_down: DraftWeightMat, // [6656, 19968]
}

#[derive(Clone)]
pub struct DraftLattice {
    pub block_len: usize,
    pub cand_ids: [[u32; DF_TOP_K]; 15],
    pub scores: [[[f32; DF_TOP_K]; DF_TOP_K]; 15],
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn bf16_bytes_to_f16_devbuf(bytes: &[u8]) -> Result<DevBuf> {
    let src: &[u16] = bytemuck::cast_slice(bytes);
    let dst: Vec<u16> = src.iter().map(|&b| f16::from_f32(bf16_to_f32(b)).to_bits()).collect();
    DevBuf::from_slice(&dst)
}

fn conv_q4_enabled() -> bool {
    std::env::var("GLIMMER_DRAFT_CONV_Q4")
        .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
        .unwrap_or(true)
}

/// Quantize a BF16 `[rows, cols]` matrix into uniform Q4_K blocks (256 weights)
/// and repack straight into `Q4TcQeMatrix` (3.56x smaller than FP16).
fn pack_bf16_conv_proj(bytes: &[u8], rows: usize, cols: usize, use_qe: bool) -> Result<ConvProjWeights> {
    if !use_qe || !conv_q4_enabled() {
        return Ok(ConvProjWeights::F16(bf16_bytes_to_f16_devbuf(bytes)?));
    }
    let src: &[u16] = bytemuck::cast_slice(bytes);
    let ng = cols / 256;
    let mut q4k = vec![0u8; rows * ng * 144];
    for r in 0..rows {
        for g in 0..ng {
            let s_off = r * cols + g * 256;
            let mut wmin = f32::INFINITY;
            let mut wmax = f32::NEG_INFINITY;
            for i in 0..256 {
                let v = bf16_to_f32(src[s_off + i]);
                if v < wmin { wmin = v; }
                if v > wmax { wmax = v; }
            }
            let s = if wmax > wmin { (wmax - wmin) / 15.0 } else { 0.0 };
            let m = -wmin;
            let d_h = f16::from_f32(s);
            let dm_h = f16::from_f32(m);
            let s_q = d_h.to_f32();
            let inv_s = if s_q > 0.0 { 1.0 / s_q } else { 0.0 };
            let dst = &mut q4k[(r * ng + g) * 144..(r * ng + g + 1) * 144];
            dst[0..2].copy_from_slice(&d_h.to_le_bytes());
            dst[2..4].copy_from_slice(&dm_h.to_le_bytes());
            // Uniform sub-block scale=1, min=1 across all 8 sub-blocks.
            dst[4..8].fill(0x01);
            dst[8..12].fill(0x01);
            dst[12..16].fill(0x11);
            for ch in 0..4 {
                for i in 0..32 {
                    let v_lo = bf16_to_f32(src[s_off + ch * 64 + i]);
                    let v_hi = bf16_to_f32(src[s_off + ch * 64 + 32 + i]);
                    let q_lo = if s_q > 0.0 { ((v_lo - wmin) * inv_s).round().clamp(0.0, 15.0) as u8 } else { 0 };
                    let q_hi = if s_q > 0.0 { ((v_hi - wmin) * inv_s).round().clamp(0.0, 15.0) as u8 } else { 0 };
                    dst[16 + ch * 32 + i] = q_lo | (q_hi << 4);
                }
            }
        }
    }
    Ok(ConvProjWeights::Qe(pack_q4k_stacked_to_qe(&[(q4k.as_slice(), rows)], cols)?))
}

/// Read one `Q4_K` tensor and exhaustively check every block of its own
/// bytes for uniformity. Returns the bytes together with the per-tensor flag
/// that the owning matrix group ANDs with its other constituents.
fn read_q4k_draft_bytes(g: &GgufFile, name: &str) -> Result<(Vec<u8>, bool)> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.raw_type != 12 {
        bail!(
            "DFlash tensor '{}' expected Q4_K (raw_type=12), got {} (raw_type={})",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
    let (_, bytes) = g.tensor_bytes(name)?;
    let uniform = crate::iq::q4k_bytes_is_uniform(name, &bytes)?;
    Ok((bytes, uniform))
}

/// Pack one logical matrix group (`qkv`, `wo`, `gu`, `down`, `fc`, or the
/// fused `kv_ctx_all5`). The group takes the Tensor Core `Q4Tc` path iff
/// every constituent tensor is uniform across all of its blocks;
/// `pack_q4k_stacked_to_mat` re-checks every block while packing, so a
/// non-uniform block can never slip into `Q4Tc`. Otherwise the whole group
/// stays on the standard `StdQ4K` IQ path. Counters are updated per group.
fn pack_draft_q4k_group(
    parts: &[(&[u8], usize, bool)],
    cols: usize,
    use_qe: bool,
    n_q4tc: &mut usize,
    n_std: &mut usize,
) -> Result<DraftWeightMat> {
    let refs: Vec<(&[u8], usize)> = parts.iter().map(|(b, r, _)| (*b, *r)).collect();
    if parts.iter().all(|(_, _, u)| *u) {
        *n_q4tc += 1;
        Ok(DraftWeightMat::Uniform(pack_q4k_stacked_to_mat(&refs, cols, use_qe)?))
    } else {
        *n_std += 1;
        Ok(DraftWeightMat::StdQ4K(MixedMatrix::from_raw_parts(&refs, cols, BlockKind::Q4K)?))
    }
}

fn tensor_bf16_bytes(g: &GgufFile, name: &str) -> Result<Vec<u8>> {
    let info = g
        .tensors
        .get(name)
        .ok_or_else(|| anyhow!("missing tensor: {}", name))?;
    if info.raw_type != 30 {
        bail!(
            "expected BF16 (raw_type=30) for DFlash tensor '{}', got {} (raw_type={})",
            name,
            ggml_type_name(info.raw_type),
            info.raw_type
        );
    }
    let (_, bytes) = g.tensor_bytes(name)?;
    Ok(bytes)
}

fn load_conv_base(g: &GgufFile, name: &str) -> Result<DevBuf> {
    let vals = g.tensor_f32(name)?;
    if vals.len() != 4 * DFLASH_N_EMBD {
        bail!(
            "DFlash conv base '{}' expected {} f32 values, got {}",
            name,
            4 * DFLASH_N_EMBD,
            vals.len()
        );
    }
    // Unpadded: `conv_side0_to_q8` / `conv_side0_to_qe` / `conv_side0_to_iq8` / `conv_side1_add`
    // all read side 0/1 from their own fixed offsets into this buffer.
    DevBuf::from_slice(&vals)
}

impl DFlash2Drafter {
    pub fn load(path: &Path, max_slots: usize) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let g = GgufFile::open(path, true)?;
        // Exhaustive whole-file gate (shape / finite headers / tensor types).
        // Packing below still decides each matrix group independently.
        crate::iq::validate_dflash_q4k_compat(&g)?;
        let cfg = DraftConfig::from_gguf(&g)?;
        let use_qe = qe_enabled()?;
        let mut n_q4tc = 0usize;
        let mut n_std = 0usize;
        let mut any_qe = false;
        let mut any_conv_qe = false;

        let (fc_bytes, fc_uniform) = read_q4k_draft_bytes(&g, "fc.weight")?;
        let fc = pack_draft_q4k_group(
            &[(fc_bytes.as_slice(), cfg.n_embd, fc_uniform)],
            cfg.target_layers.len() * cfg.n_embd,
            use_qe,
            &mut n_q4tc,
            &mut n_std,
        )?;
        any_qe |= fc.is_qe();
        drop(fc_bytes);
        let enc_norm_v = g.tensor_f32("enc.output_norm.weight")?;
        let enc_output_norm = DevBuf::from_slice(&enc_norm_v)?;
        let enc_output_norm_f16 = f32_to_f16_devbuf(&enc_norm_v)?;
        let output_norm = DevBuf::from_slice(&g.tensor_f32("output_norm.weight")?)?;

        let sh_bytes = tensor_bf16_bytes(&g, "selector_hidden.weight")?;
        let selector_hidden = bf16_bytes_to_f16_devbuf(&sh_bytes)?;
        drop(sh_bytes);

        let sp_bytes = tensor_bf16_bytes(&g, "selector_predecessor.weight")?;
        let sn_bytes = tensor_bf16_bytes(&g, "selector_successor.weight")?;
        let sp_vec: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&sp_bytes).to_vec();
        let sn_vec: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&sn_bytes).to_vec();
        drop((sp_bytes, sn_bytes));

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut kv_all5_owned: Vec<(Vec<u8>, usize, bool)> = Vec::with_capacity(cfg.n_layer * 2);
        let mut k_norms_flat: Vec<f32> = Vec::with_capacity(cfg.n_layer * 128);

        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            let (wq, wq_uniform) = read_q4k_draft_bytes(&g, &format!("{}.attn_q.weight", p))?;
            let (wk, wk_uniform) = read_q4k_draft_bytes(&g, &format!("{}.attn_k.weight", p))?;
            let (wv, wv_uniform) = read_q4k_draft_bytes(&g, &format!("{}.attn_v.weight", p))?;
            let qkv = pack_draft_q4k_group(
                &[
                    (wq.as_slice(), q_dim, wq_uniform),
                    (wk.as_slice(), kv_dim, wk_uniform),
                    (wv.as_slice(), kv_dim, wv_uniform),
                ],
                cfg.n_embd,
                use_qe,
                &mut n_q4tc,
                &mut n_std,
            )?;
            any_qe |= qkv.is_qe();
            drop(wq);
            kv_all5_owned.push((wk, kv_dim, wk_uniform));
            kv_all5_owned.push((wv, kv_dim, wv_uniform));

            let (wo_b, wo_uniform) = read_q4k_draft_bytes(&g, &format!("{}.attn_output.weight", p))?;
            let wo = pack_draft_q4k_group(&[(wo_b.as_slice(), cfg.n_embd, wo_uniform)], q_dim, use_qe, &mut n_q4tc, &mut n_std)?;
            any_qe |= wo.is_qe();
            drop(wo_b);

            let (fg, fg_uniform) = read_q4k_draft_bytes(&g, &format!("{}.ffn_gate.weight", p))?;
            let (fu, fu_uniform) = read_q4k_draft_bytes(&g, &format!("{}.ffn_up.weight", p))?;
            let ffn_gu = pack_draft_q4k_group(
                &[(fg.as_slice(), cfg.n_ff, fg_uniform), (fu.as_slice(), cfg.n_ff, fu_uniform)],
                cfg.n_embd,
                use_qe,
                &mut n_q4tc,
                &mut n_std,
            )?;
            any_qe |= ffn_gu.is_qe();
            drop((fg, fu));

            let (fd, fd_uniform) = read_q4k_draft_bytes(&g, &format!("{}.ffn_down.weight", p))?;
            let ffn_down = pack_draft_q4k_group(&[(fd.as_slice(), cfg.n_embd, fd_uniform)], cfg.n_ff, use_qe, &mut n_q4tc, &mut n_std)?;
            any_qe |= ffn_down.is_qe();
            drop(fd);

            let acp = tensor_bf16_bytes(&g, &format!("{}.attn_conv_proj.weight", p))?;
            let fcp = tensor_bf16_bytes(&g, &format!("{}.ffn_conv_proj.weight", p))?;
            let kn_vec = g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?;
            k_norms_flat.extend_from_slice(&kn_vec);
            let attn_conv_proj = pack_bf16_conv_proj(&acp, 1664, 6656, use_qe)?;
            let ffn_conv_proj = pack_bf16_conv_proj(&fcp, 1664, 6656, use_qe)?;
            any_conv_qe |= matches!(attn_conv_proj, ConvProjWeights::Qe(_))
                || matches!(ffn_conv_proj, ConvProjWeights::Qe(_));
            any_qe |= any_conv_qe;

            layers.push(DraftLayerWeights {
                attn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_norm.weight", p))?)?,
                attn_conv_base: load_conv_base(&g, &format!("{}.attn_conv_base", p))?,
                attn_conv_proj,
                qkv,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&kn_vec)?,
                wo,
                ffn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_norm.weight", p))?)?,
                ffn_conv_base: load_conv_base(&g, &format!("{}.ffn_conv_base", p))?,
                ffn_conv_proj,
                ffn_gu,
                ffn_down,
            });
        }
        let kv_all5_parts: Vec<(&[u8], usize, bool)> =
            kv_all5_owned.iter().map(|(v, r, u)| (v.as_slice(), *r, *u)).collect();
        let kv_ctx_all5 = pack_draft_q4k_group(&kv_all5_parts, cfg.n_embd, use_qe, &mut n_q4tc, &mut n_std)?;
        any_qe |= kv_ctx_all5.is_qe();
        drop(kv_all5_owned);
        tracing::info!(
            "DFlash-2 drafter packed: {} Q4Tc mats, {} StdQ4K mats",
            n_q4tc, n_std
        );
        let k_norms_all5 = DevBuf::from_slice(&k_norms_flat)?;
        drop(g);

        let ring_elems = max_slots * cfg.n_layer * DF_RING_CAP * kv_dim;
        let ring_k = DevBuf::alloc(ring_elems * 2)?;
        let ring_v = DevBuf::alloc(ring_elems * 2)?;

        let max_m = 128usize;
        let max_m_pad = 128usize;
        let max_nt = max_m_pad / 8;

        // Allocate IQ8 activation scratch iff ANY matrix packed as StdQ4K.
        let std_scratch = if n_std > 0 {
            let max_k = fc.cols().max(cfg.n_ff).max(cfg.n_embd);
            Some(DraftStdQ4kScratch {
                iq_xq: DevBuf::alloc(max_m_pad * max_k)?,
                iq_sx32: DevBuf::alloc(max_m_pad * (max_k / 32) * 4)?,
                iq_xsum16: DevBuf::alloc(max_m_pad * (max_k / 32) * 8)?,
            })
        } else {
            None
        };

        // Place selector_prev/next strictly on GPU (197.3 MiB -> 0.03 ms GPU lattice; zero CPU fallback)
        let selector_prev_dev = DevBuf::from_slice(&sp_vec)?;
        let selector_next_dev = DevBuf::from_slice(&sn_vec)?;

        let drafter = Self {
            cfg,
            std_scratch,
            fc,
            enc_output_norm,
            enc_output_norm_f16,
            kv_ctx_all5,
            k_norms_all5,
            layers,
            output_norm,
            selector_hidden,
            selector_prev_dev,
            selector_next_dev,
            max_slots,
            ring_k,
            ring_v,
            max_m,
            tokens_dev: DevBuf::alloc(max_m * 4)?,
            pos_dev: DevBuf::alloc(max_m * 4)?,
            slot_dev: DevBuf::alloc(max_m * 4)?,
            ctx_len_dev: DevBuf::alloc(max_m * 4)?,
            ctx_beg_dev: DevBuf::alloc(max_m * 4)?,
            path_dev: DevBuf::alloc(max_m * 4)?,
            hidden: DevBuf::alloc(max_m * 6656 * 2)?,
            norm_buf: DevBuf::alloc(max_m * 6656 * 2)?,
            dyn_buf: DevBuf::alloc(max_m * 1664 * 4)?,
            qkv_buf: DevBuf::alloc(max_m * 10240 * 2)?,
            attn_part_o: DevBuf::alloc(max_m * 10 * 32 * 128 * 4)?,
            attn_part_l: DevBuf::alloc(max_m * 10 * 32 * 4)?,
            attn_out: DevBuf::alloc(max_m * 4096 * 2)?,
            proj_out: DevBuf::alloc(max_m * 6656 * 2)?,
            ffn_gu: DevBuf::alloc(max_m * 39936 * 2)?,
            gate_buf: DevBuf::alloc(max_m * 256 * 4)?,
            lattice_scores_dev: DevBuf::alloc(max_m * 256 * 4)?,
            ids_host: Mutex::new(PinnedBuf::alloc(max_m * DF_TOP_K * 4)?),
            scores_host: Mutex::new(PinnedBuf::alloc(max_m * 256 * 4)?),
            hd_cap_dev: DevBuf::alloc(max_m * HD_TOK_Q8_BYTES)?,
            hd_cap_host: Mutex::new(PinnedBuf::alloc(max_m * HD_TOK_Q8_BYTES)?),
            hd_stage_dev: DevBuf::alloc(HD_STAGE_CHUNK_TOKS * HD_TOK_Q8_BYTES)?,
            hd_stage_host: Mutex::new(PinnedBuf::alloc(HD_STAGE_CHUNK_TOKS * HD_TOK_Q8_BYTES)?),
            hd_parts_m: DevBuf::alloc(HD_MAX_SCORE_PAGES * 256 * 4)?,
            hd_parts_l: DevBuf::alloc(HD_MAX_SCORE_PAGES * 256 * 4)?,
            hd_final_m: DevBuf::alloc(256 * 4)?,
            hd_final_l: DevBuf::alloc(256 * 4)?,
            hd_scores_dev: DevBuf::alloc(HD_MAX_SCORE_PAGES * 4)?,
            // QE/Q8 activation scratch, sized for max_k=33280 (130 groups)
            // at max_m=128: act_xq = 130 groups * max_nt tiles * 256 uint2;
            // act_ratios is reused as the QE `xs` float[130][max_m_pad] (f32 per
            // group/token, cf. `glimmer_quant_half_to_qe`); act_scales
            // (5 * max_m_pad f32) covers both the legacy 5-slab Q8 scales and the
            // QE single per-token `sx[max_m_pad]`.
            act_xq: DevBuf::alloc(130 * max_nt * 256 * 8)?,
            act_ratios: DevBuf::alloc(130 * max_m_pad * 4)?,
            act_scales: DevBuf::alloc(5 * max_m_pad * 4)?,
            act_sums: DevBuf::alloc(5 * max_nt * 64 * 8)?,
            lm_screen: Mutex::new(None),
            draft_graphs: Mutex::new(HashMap::new()),
        };

        // Pre-initialize the static Q4TC_QE workspace (idempotent; guarded
        // in dispatch.cu) before the headroom check so that allocation is
        // counted in the free-VRAM guard below.
        if any_qe {
            unsafe { crate::ffi::glimmer_q4tcqe_init(std::ptr::null_mut()); }
        }
        let (free, total) = vram_info()?;
        const MIN_FREE_AFTER_DRAFTER: usize = 768 * 1024 * 1024;
        if free < MIN_FREE_AFTER_DRAFTER {
            bail!(
                "insufficient VRAM headroom after DFlash2Drafter load: only {:.2}/{:.2} GiB free (< 0.75 GiB dedicated VRAM guard to prevent WDDM shared-VRAM spillover); reduce --max-slots/--max-ctx or disable drafting",
                free as f64 / (1024.0 * 1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        tracing::info!(
            "Loaded DFlash2Drafter (5L, {} ring slots, {}, fused 5L ctx KV, {}) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB, >= 0.75 GiB WDDM guard OK)",
            max_slots,
            if n_std == 0 {
                "Uniform Q4TC"
            } else if n_q4tc == 0 {
                "StdQ4K IQ MatMul"
            } else {
                "Mixed Q4Tc/StdQ4K"
            },
            if any_conv_qe { "Q4TC_QE conv" } else { "FP16 TC conv" },
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(drafter)
    }
}
