//! LoRA adapter specifications, module-name mapping, and loading/validation.

use crate::config::ModelConfig;
use crate::cuda::{vram_info, DevBuf};
use crate::ffi::glimmer_lora_init;
use crate::gguf::GgufFile;
use anyhow::{anyhow, bail, Result};
use std::path::PathBuf;
pub struct LoraSpec {
    pub path: PathBuf,
    pub scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraTarget {
    Qkvg,
    Wo,
    FfnGu,
    FfnDown,
    LmHead,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoraModuleMapping {
    pub layer: usize,
    pub target: LoraTarget,
    pub out_offset: usize,
    pub in_dim: usize,
    pub out_dim: usize,
}

pub fn map_lora_module_name(tensor_base: &str, cfg: &ModelConfig) -> Result<LoraModuleMapping> {
    // Final lm_head tensor: not a block tensor, so handle it before the
    // `blk.` prefix check below.
    if tensor_base == "output.weight" {
        return Ok(LoraModuleMapping {
            layer: 0,
            target: LoraTarget::LmHead,
            out_offset: 0,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_vocab,
        });
    }
    // Expected format: blk.<layer>.<module>.weight
    let Some(rest) = tensor_base.strip_prefix("blk.") else {
        bail!(
            "unsupported non-block LoRA adapter tensor '{}' (only blk.<layer>.* modules are supported; no silent skip)",
            tensor_base
        );
    };
    let Some((l_str, mod_part)) = rest.split_once('.') else {
        bail!("malformed LoRA tensor name: {}", tensor_base);
    };
    let layer: usize = l_str
        .parse()
        .map_err(|_| anyhow!("invalid layer index in LoRA tensor name: {}", tensor_base))?;
    if layer >= cfg.n_layer {
        bail!("LoRA tensor {} references layer {} >= n_layer {}", tensor_base, layer, cfg.n_layer);
    }
    let module = mod_part.strip_suffix(".weight").unwrap_or(mod_part);
    let q_dim = cfg.n_head * cfg.head_dim;
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let mapping = match module {
        "attn_q" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: 0,
            in_dim: cfg.n_embd,
            out_dim: q_dim,
        },
        "attn_k" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim,
            in_dim: cfg.n_embd,
            out_dim: kv_dim,
        },
        "attn_v" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim + kv_dim,
            in_dim: cfg.n_embd,
            out_dim: kv_dim,
        },
        "attn_gate" => LoraModuleMapping {
            layer,
            target: LoraTarget::Qkvg,
            out_offset: q_dim + 2 * kv_dim,
            in_dim: cfg.n_embd,
            out_dim: q_dim,
        },
        "attn_output" => LoraModuleMapping {
            layer,
            target: LoraTarget::Wo,
            out_offset: 0,
            in_dim: q_dim,
            out_dim: cfg.n_embd,
        },
        "ffn_gate" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnGu,
            out_offset: 0,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_ff,
        },
        "ffn_up" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnGu,
            out_offset: cfg.n_ff,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_ff,
        },
        "ffn_down" => LoraModuleMapping {
            layer,
            target: LoraTarget::FfnDown,
            out_offset: 0,
            in_dim: cfg.n_ff,
            out_dim: cfg.n_embd,
        },
        other => bail!("unsupported LoRA module '{}' in {}", other, tensor_base),
    };
    Ok(mapping)
}

#[inline]
pub fn compute_lora_eff_scale(alpha: Option<f32>, rank: usize, user_scale: f32) -> Result<f32> {
    if rank == 0 {
        bail!("invalid LoRA rank 0");
    }
    if !user_scale.is_finite() {
        bail!("non-finite user LoRA scale {}", user_scale);
    }
    let a = alpha.ok_or_else(|| anyhow!("missing required adapter.lora.alpha metadata in LoRA GGUF"))?;
    if !a.is_finite() || a < 0.0 {
        bail!("invalid adapter.lora.alpha={} (must be finite and >= 0)", a);
    }
    if a == 0.0 {
        // llama.cpp fallback (`llama-adapter.h:55`): alpha == 0 means
        // alpha == rank, so eff_scale is just the user scale. `== 0.0`
        // matches both +0.0 and -0.0.
        return Ok(user_scale);
    }
    Ok(user_scale * (a / (rank as f32)))
}

/// One LoRA slice inside a [`LoraGroup`]. Its `A` matrix lives in the
/// group's stacked `a_stacked` at rows `rank_offset..rank_offset + rank`;
/// `rank_offset` indexes columns of the shared `H[M, total_rank]` buffer.
pub struct LoraSlice {
    pub b: DevBuf, // [out_dim, rank] F16
    pub rank: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub out_offset: usize,
    pub rank_offset: usize,
    pub eff_scale: f32,
}

/// All LoRA slices sharing one input (one `LoraTarget` in one layer),
/// stacked at load time so the `A` projection reads `X` once per group
/// instead of once per slice.
pub struct LoraGroup {
    pub a_stacked: DevBuf, // [total_rank, in_dim] F16, slices stacked in `slices` order
    pub total_rank: usize,
    pub in_dim: usize,
    pub slices: Vec<LoraSlice>,
}

impl LoraGroup {
    /// Tensor-core (cuBLAS FP16/FP32-accum) regime: `M >= 32` and a
    /// multiple of 16, with every dimension the GEMMs touch a multiple of
    /// 8. Anything else (including `M = 1..=24` and `M = 72`) takes the
    /// fused persistent fast path (`M <= GLIMMER_LORA_FAST_MAX_M`, default
    /// 16; TM=16 covers `M = 17..64` when the ceiling is raised) or the
    /// vectorized tiled kernel path.
    ///
    /// Keeping `M = 16` off cuBLAS guarantees exact cross-M parity with
    /// `M = 1` on P3 (`EXACT_MATCH=true` across all LoRA scales and
    /// temperatures), while `M = 32, 48, 64, 80, 128..2048` keep full cuBLAS TC speed.
    pub fn use_tensor_core(&self, m: usize) -> bool {
        m >= 32
            && m.is_multiple_of(16)
            && self.total_rank.is_multiple_of(8)
            && self.in_dim.is_multiple_of(8)
            && self
                .slices
                .iter()
                .all(|s| s.rank % 8 == 0 && s.out_dim % 8 == 0)
    }
}

/// Host-side slice data awaiting stacking; `a_f16` is `[rank, in_dim]` F16
/// bits. Kept DevBuf-free so stacking can be unit-tested on the CPU.
struct PendingSliceData {
    a_f16: Vec<u16>,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    out_offset: usize,
    eff_scale: f32,
}

/// Host-side slice awaiting stacking (data + uploaded `B`).
struct PendingSlice {
    data: PendingSliceData,
    b: DevBuf,
}

struct PendingLayer {
    qkvg: Vec<PendingSlice>,
    wo: Vec<PendingSlice>,
    ffn_gu: Vec<PendingSlice>,
    ffn_down: Vec<PendingSlice>,
}

impl PendingLayer {
    fn empty() -> Self {
        Self {
            qkvg: Vec::new(),
            wo: Vec::new(),
            ffn_gu: Vec::new(),
            ffn_down: Vec::new(),
        }
    }
}

/// Pure stacking core (CPU-testable): concatenate each slice's `[rank,
/// in_dim]` F16 rows in order, returning the stacked rows, `total_rank`,
/// and the per-slice `rank_offset` into the stacked layout / `H`.
fn stack_a_matrices(slices: &[&PendingSliceData]) -> Result<(Vec<u16>, usize, Vec<usize>)> {
    if slices.is_empty() {
        bail!("stack_a_matrices called with no slices");
    }
    let in_dim = slices[0].in_dim;
    let mut stacked: Vec<u16> = Vec::with_capacity(
        slices.iter().map(|s| s.rank).sum::<usize>() * in_dim,
    );
    let mut offsets = Vec::with_capacity(slices.len());
    let mut total_rank = 0usize;
    for s in slices {
        if s.in_dim != in_dim {
            bail!("LoRA group in_dim mismatch: {} != {}", s.in_dim, in_dim);
        }
        if s.a_f16.len() != s.rank * in_dim {
            bail!("LoRA A element count mismatch: {} != {} * {}", s.a_f16.len(), s.rank, in_dim);
        }
        offsets.push(total_rank);
        total_rank += s.rank;
        stacked.extend_from_slice(&s.a_f16);
    }
    Ok((stacked, total_rank, offsets))
}

fn build_lora_group(pending: Vec<PendingSlice>) -> Result<Option<LoraGroup>> {
    if pending.is_empty() {
        return Ok(None);
    }
    let data_refs: Vec<&PendingSliceData> = pending.iter().map(|p| &p.data).collect();
    let (a_host, total_rank, offsets) = stack_a_matrices(&data_refs)?;
    let in_dim = pending[0].data.in_dim;
    let a_stacked = DevBuf::from_slice(&a_host)?;
    let mut slices = Vec::with_capacity(pending.len());
    for (p, rank_offset) in pending.into_iter().zip(offsets) {
        slices.push(LoraSlice {
            b: p.b,
            rank: p.data.rank,
            in_dim: p.data.in_dim,
            out_dim: p.data.out_dim,
            out_offset: p.data.out_offset,
            rank_offset,
            eff_scale: p.data.eff_scale,
        });
    }
    Ok(Some(LoraGroup {
        a_stacked,
        total_rank,
        in_dim,
        slices,
    }))
}

pub struct LayerLora {
    pub qkvg: Option<LoraGroup>,
    pub wo: Option<LoraGroup>,
    pub ffn_gu: Option<LoraGroup>,
    pub ffn_down: Option<LoraGroup>,
}

pub struct TargetLora {
    pub layers: Vec<LayerLora>,
    pub lm_head: Option<LoraGroup>,
    pub x_buf: DevBuf, // [max_batch, n_ff] F16
    pub h_f16_buf: DevBuf, // [max_batch, max_total_rank] F16 (tensor-core H)
    pub h_f32_buf: DevBuf, // [max_batch, max_total_rank] F32 (tiled-kernel H)
    pub summary: String,
}

impl TargetLora {
    pub fn load(specs: &[LoraSpec], cfg: &ModelConfig, max_batch: usize) -> Result<Option<Self>> {
        if specs.is_empty() {
            return Ok(None);
        }
        // Eager cuBLAS init at load time (fail loud): the tensor-core GEMM
        // entry points must never create the handle lazily, e.g. inside a
        // CUDA Graph capture.
        let init_rc = unsafe { glimmer_lora_init() };
        if init_rc != 0 {
            bail!("glimmer_lora_init() failed (cublasStatus_t={})", init_rc);
        }
        let t0 = std::time::Instant::now();
        let mut pending: Vec<PendingLayer> =
            (0..cfg.n_layer).map(|_| PendingLayer::empty()).collect();
        let mut pending_lm_head: Vec<PendingSlice> = Vec::new();
        let mut total_weight_bytes = 0usize;
        let mut adapter_descs = Vec::with_capacity(specs.len());

        // Pre-estimate total host->device size before allocating so VRAM OOM fails cleanly upfront
        let mut est_weight_bytes = 0usize;
        let mut opened = Vec::with_capacity(specs.len());
        for spec in specs {
            let g = GgufFile::open(&spec.path, false)?;
            for (name, info) in &g.tensors {
                if name.ends_with(".lora_a") || name.ends_with(".lora_b") {
                    let elems: usize = info.dims.iter().product();
                    est_weight_bytes += elems * 2;
                }
            }
            opened.push((spec, g));
        }
        // H scratch bound: 256 ranks covers Spellbreak's max group
        // (qkvg: 4 slices x rank 32 = 128); groups are stacked after this
        // pre-estimate, and the post-load log reports exact sizes.
        let scratch_est = max_batch * cfg.n_ff * 2 + max_batch * 256 * 2 + max_batch * 256 * 4;
        let (free_now, _) = vram_info()?;
        if est_weight_bytes + scratch_est > free_now {
            bail!(
                "insufficient VRAM for LoRA adapters: need {:.1} MiB ({:.1} MiB weights + {:.1} MiB scratch), only {:.1} MiB free",
                (est_weight_bytes + scratch_est) as f64 / (1024.0 * 1024.0),
                est_weight_bytes as f64 / (1024.0 * 1024.0),
                scratch_est as f64 / (1024.0 * 1024.0),
                free_now as f64 / (1024.0 * 1024.0),
            );
        }

        for (spec, g) in opened {
            let alpha = g
                .metadata
                .get("adapter.lora.alpha")
                .or_else(|| g.metadata.get("adapter.lora_alpha"))
                .and_then(|v| v.as_f32());
            if let Some(a) = alpha {
                if a == 0.0 {
                    tracing::warn!(
                        "LoRA adapter '{}' has adapter.lora.alpha == 0.0; applying llama.cpp fallback (eff_scale = user_scale, as if alpha == rank)",
                        spec.path.display()
                    );
                }
            }

            let mut a_names: Vec<String> = g
                .tensors
                .keys()
                .filter(|k| k.ends_with(".lora_a"))
                .cloned()
                .collect();
            a_names.sort();
            if a_names.is_empty() {
                bail!("LoRA GGUF '{}' contains no *.lora_a tensors", spec.path.display());
            }

            let mut n_loaded = 0usize;
            let mut adapter_rank = 0usize;

            for a_name in a_names {
                let base = a_name.strip_suffix(".lora_a").unwrap();
                let b_name = format!("{}.lora_b", base);
                if !g.tensors.contains_key(&b_name) {
                    bail!("LoRA GGUF '{}' missing pair tensor '{}'", spec.path.display(), b_name);
                }
                let mapping = map_lora_module_name(base, cfg)?;

                let (a_dims, a_f16) = g.tensor_f16_converted(&a_name)?;
                let (b_dims, b_f16) = g.tensor_f16_converted(&b_name)?;
                if a_dims.len() != 2 || b_dims.len() != 2 {
                    bail!("LoRA tensors {} / {} must be 2D, got {:?} / {:?}", a_name, b_name, a_dims, b_dims);
                }
                let (a_in, rank) = (a_dims[0], a_dims[1]);
                let (b_rank, b_out) = (b_dims[0], b_dims[1]);
                if a_in != mapping.in_dim || b_out != mapping.out_dim || rank != b_rank || rank == 0 {
                    bail!(
                        "LoRA shape mismatch for {}: A={:?}, B={:?}, expected in={} out={}",
                        base, a_dims, b_dims, mapping.in_dim, mapping.out_dim
                    );
                }
                if a_f16.len() != rank * mapping.in_dim || b_f16.len() != mapping.out_dim * rank {
                    bail!("LoRA element count mismatch for {}", base);
                }

                adapter_rank = adapter_rank.max(rank);
                let eff_scale = compute_lora_eff_scale(alpha, rank, spec.scale)?;
                let b_buf = DevBuf::from_slice(&b_f16)?;
                total_weight_bytes += b_buf.bytes;
                // Keep A on the host until all adapters are read, then stack
                // each (layer, target) into one a_stacked buffer.
                let pending_slice = PendingSlice {
                    data: PendingSliceData {
                        a_f16,
                        rank,
                        in_dim: mapping.in_dim,
                        out_dim: mapping.out_dim,
                        out_offset: mapping.out_offset,
                        eff_scale,
                    },
                    b: b_buf,
                };
                match mapping.target {
                    LoraTarget::Qkvg => pending[mapping.layer].qkvg.push(pending_slice),
                    LoraTarget::Wo => pending[mapping.layer].wo.push(pending_slice),
                    LoraTarget::FfnGu => pending[mapping.layer].ffn_gu.push(pending_slice),
                    LoraTarget::FfnDown => pending[mapping.layer].ffn_down.push(pending_slice),
                    LoraTarget::LmHead => pending_lm_head.push(pending_slice),
                }
                n_loaded += 1;
            }

            if n_loaded == 0 {
                bail!("LoRA GGUF '{}' had 0 supported block adapter pairs", spec.path.display());
            }
            adapter_descs.push(format!(
                "{}(r={}, alpha={:?}, scale={:.2}, pairs={})",
                spec.path.file_name().and_then(|s| s.to_str()).unwrap_or("lora"),
                adapter_rank,
                alpha,
                spec.scale,
                n_loaded
            ));
        }

        // Stack every (layer, target) group now that all adapters are read;
        // H scratch is sized from the largest group's total_rank.
        let mut max_total_rank = 1usize;
        let mut layers: Vec<LayerLora> = Vec::with_capacity(pending.len());
        for p in pending {
            let qkvg = build_lora_group(p.qkvg)?;
            let wo = build_lora_group(p.wo)?;
            let ffn_gu = build_lora_group(p.ffn_gu)?;
            let ffn_down = build_lora_group(p.ffn_down)?;
            for g in [&qkvg, &wo, &ffn_gu, &ffn_down].into_iter().flatten() {
                max_total_rank = max_total_rank.max(g.total_rank);
                total_weight_bytes += g.a_stacked.bytes;
            }
            layers.push(LayerLora {
                qkvg,
                wo,
                ffn_gu,
                ffn_down,
            });
        }

        let lm_head = build_lora_group(pending_lm_head)?;
        if let Some(ref g) = lm_head {
            max_total_rank = max_total_rank.max(g.total_rank);
            // B bytes were already counted per-slice above; only the
            // stacked A bytes are new here, as for layer groups.
            total_weight_bytes += g.a_stacked.bytes;
        }

        let x_buf = DevBuf::alloc(max_batch * cfg.n_ff * 2)?;
        let h_f16_buf = DevBuf::alloc(max_batch * max_total_rank * 2)?;
        let h_f32_buf = DevBuf::alloc(max_batch * max_total_rank * 4)?;
        let total_vram_bytes = total_weight_bytes + x_buf.bytes + h_f16_buf.bytes + h_f32_buf.bytes;
        let summary = adapter_descs.join(" + ");

        let (free, total) = vram_info()?;
        tracing::debug!(
            "Loaded LoRA [{}] in {:.2}s | LoRA VRAM {:.1} MiB ({:.1} MiB weights + {:.1} MiB scratch) | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            summary,
            t0.elapsed().as_secs_f64(),
            total_vram_bytes as f64 / (1024.0 * 1024.0),
            total_weight_bytes as f64 / (1024.0 * 1024.0),
            (x_buf.bytes + h_f16_buf.bytes + h_f32_buf.bytes) as f64 / (1024.0 * 1024.0),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Some(Self {
            layers,
            lm_head,
            x_buf,
            h_f16_buf,
            h_f32_buf,
            summary,
        }))
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    fn test_cfg() -> ModelConfig {
        ModelConfig {
            n_layer: 52,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_head_kv: 2,
            head_dim: 128,
            n_vocab: 202048,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_freq_base: 500000.0,
            logit_scale: 0.196,
            final_logit_softcap: 20.0,
            swa_window: 2048,
            swa_pattern: vec![true; 52],
            bos_token_id: 200000,
            eos_token_id: 200001,
            eot_token_id: 200008,
            pad_token_id: 200018,
            default_temp: 1.0,
            default_top_p: 0.95,
            default_top_k: 64,
        }
    }

    #[test]

    fn lora_module_mapping_matches_fused_slices() {
        let cfg = test_cfg();
        let q = map_lora_module_name("blk.0.attn_q.weight", &cfg).unwrap();
        assert_eq!((q.target, q.out_offset, q.in_dim, q.out_dim), (LoraTarget::Qkvg, 0, 6656, 4096));
        let k = map_lora_module_name("blk.51.attn_k.weight", &cfg).unwrap();
        assert_eq!((k.target, k.out_offset, k.in_dim, k.out_dim), (LoraTarget::Qkvg, 4096, 6656, 256));
        let v = map_lora_module_name("blk.12.attn_v.weight", &cfg).unwrap();
        assert_eq!((v.target, v.out_offset, v.in_dim, v.out_dim), (LoraTarget::Qkvg, 4352, 6656, 256));
        let g = map_lora_module_name("blk.3.attn_gate.weight", &cfg).unwrap();
        assert_eq!((g.target, g.out_offset, g.in_dim, g.out_dim), (LoraTarget::Qkvg, 4608, 6656, 4096));
        let o = map_lora_module_name("blk.7.attn_output.weight", &cfg).unwrap();
        assert_eq!((o.target, o.out_offset, o.in_dim, o.out_dim), (LoraTarget::Wo, 0, 4096, 6656));
        let fg = map_lora_module_name("blk.9.ffn_gate.weight", &cfg).unwrap();
        assert_eq!((fg.target, fg.out_offset, fg.in_dim, fg.out_dim), (LoraTarget::FfnGu, 0, 6656, 19968));
        let fu = map_lora_module_name("blk.9.ffn_up.weight", &cfg).unwrap();
        assert_eq!((fu.target, fu.out_offset, fu.in_dim, fu.out_dim), (LoraTarget::FfnGu, 19968, 6656, 19968));
        let fd = map_lora_module_name("blk.9.ffn_down.weight", &cfg).unwrap();
        assert_eq!((fd.target, fd.out_offset, fd.in_dim, fd.out_dim), (LoraTarget::FfnDown, 0, 19968, 6656));
        let lm = map_lora_module_name("output.weight", &cfg).unwrap();
        assert_eq!(
            (lm.target, lm.layer, lm.out_offset, lm.in_dim, lm.out_dim),
            (LoraTarget::LmHead, 0, 0, 6656, 202048)
        );
        assert!(map_lora_module_name("token_embd.weight", &cfg).is_err());
        assert!(map_lora_module_name("blk.52.attn_q.weight", &cfg).is_err());
        assert!(map_lora_module_name("blk.52.attn_output.weight", &cfg).is_err());
    }

    #[test]
    fn lora_group_stacking_assigns_rank_offsets_and_layout() {
        // Three slices with distinct ranks, one in_dim: stacked rows must be
        // the slices' A rows concatenated in order, offsets cumulative.
        let mk = |rank: usize, in_dim: usize, first: u16| PendingSliceData {
            a_f16: (first..first + (rank * in_dim) as u16).collect(),
            rank,
            in_dim,
            out_dim: 10,
            out_offset: 0,
            eff_scale: 1.0,
        };
        let slices = [mk(2, 4, 0), mk(3, 4, 100), mk(1, 4, 200)];
        let refs: Vec<&PendingSliceData> = slices.iter().collect();
        let (stacked, total_rank, offsets) = stack_a_matrices(&refs).unwrap();
        assert_eq!(total_rank, 6);
        assert_eq!(offsets, vec![0, 2, 5]);
        let mut expected = Vec::new();
        for s in &slices {
            expected.extend_from_slice(&s.a_f16);
        }
        assert_eq!(stacked, expected);
        // Slice 2's rows land at rank_offset 2 (element 2*in_dim).
        assert_eq!(&stacked[2 * 4..5 * 4], &slices[1].a_f16[..]);
        // Mismatched in_dim and short A data are rejected, not silently stacked.
        let bad_dim = PendingSliceData {
            in_dim: 3,
            ..mk(1, 4, 0)
        };
        assert!(stack_a_matrices(&[&slices[0], &bad_dim]).is_err());
        let short = PendingSliceData {
            a_f16: vec![1, 2],
            ..mk(1, 4, 0)
        };
        assert!(stack_a_matrices(&[&short]).is_err());
        assert!(stack_a_matrices(&[] as &[&PendingSliceData]).is_err());
    }

    #[test]

    fn lora_alpha_scale_rejects_invalid_and_computes_positive() {
        assert!((compute_lora_eff_scale(Some(32.0), 32, 1.0).unwrap() - 1.0).abs() < 1e-6);
        assert!((compute_lora_eff_scale(Some(16.0), 32, 0.8).unwrap() - 0.4).abs() < 1e-6);
        // llama.cpp fallback: alpha == 0 (either sign) means alpha == rank,
        // so the effective scale is the user scale unchanged.
        assert_eq!(compute_lora_eff_scale(Some(0.0), 2, 1.5).unwrap(), 1.5);
        assert_eq!(compute_lora_eff_scale(Some(-0.0), 2, 1.5).unwrap(), 1.5);
        assert!(compute_lora_eff_scale(Some(-4.0), 16, 1.0).is_err());
        assert!(compute_lora_eff_scale(Some(f32::NAN), 16, 1.0).is_err());
        assert!(compute_lora_eff_scale(Some(f32::INFINITY), 16, 1.0).is_err());
        assert!(compute_lora_eff_scale(None, 16, 0.75).is_err());
        assert!(compute_lora_eff_scale(Some(16.0), 0, 1.0).is_err());
    }

    #[test]
    fn lm_head_stacking_two_output_weight_slices() {
        // Two output.weight (LmHead) slices: ranks [2, 2], in_dim ==
        // n_embd (6656), out_dim == n_vocab (202048). Stacked total_rank
        // is the sum of slice ranks and offsets are cumulative.
        let mk = |rank: usize, fill: u16| PendingSliceData {
            a_f16: vec![fill; rank * 6656],
            rank,
            in_dim: 6656,
            out_dim: 202048,
            out_offset: 0,
            eff_scale: 1.0,
        };
        let slices = [mk(2, 0), mk(2, 1)];
        let refs: Vec<&PendingSliceData> = slices.iter().collect();
        let (stacked, total_rank, offsets) = stack_a_matrices(&refs).unwrap();
        assert_eq!(total_rank, 4);
        assert_eq!(offsets, vec![0, 2]);
        assert_eq!(stacked.len(), 4 * 6656);
        assert_eq!(&stacked[2 * 6656..], &slices[1].a_f16[..]);
    }
}
