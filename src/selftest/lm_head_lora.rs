//! End-to-end `lm_head` LoRA parity through `enqueue_lm_head_slice`.
//!
//! The kernel-level LoRA tests (`lora.rs`) exercise `apply_lora_group_seq`'s
//! shape synthetically at `K = 64, out = 16`, and `lm_head_chunk.rs` Check A
//! re-slices one residual through `collect_lm_head_slices` — but neither
//! proves that a real `output.weight` LoRA, at real `n_embd`/`n_vocab`,
//! sources its input correctly in either `enqueue_lm_head_slice` branch:
//! the fused `rmsnorm_to_qe` `lora_x_out` write (`WeightMat::Qe`) or the
//! standalone `glimmer_rmsnorm_f16` re-normalization (`GLIMMER_QE=0`
//! legacy). This section closes that gap without a shipped adapter:
//! one 52-layer forward leaves a clean residual, then a synthetic
//! `lm_head`-only `TargetLora` (two overlapping rank-2 slices at
//! `out_offset == 0`, all layer groups `None`) is installed and the *same*
//! residual is re-sliced through `collect_lm_head_slices` at several
//! partitions. Because the residual and the base `output` GEMM inputs are
//! identical across partitions, only the `lm_head` LoRA tail can differ.
//! The QE-vs-legacy branch is load-time (`WeightMat::Qe` vs `Legacy`), so
//! a run exercises whichever branch the engine was built with and names
//! it; running the selftest under both `GLIMMER_QE=1` and
//! `GLIMMER_QE=0` covers both. `MixedIq` has no `lm_head` LoRA path
//! (`enqueue_lm_head_slice`'s `MixedIq` arm never applies LoRA), so it
//! is reported as SKIP, not passed.
//!
//! Diagnosis of the `lm_head_chunk.rs` row-0 drift `3.6062813`: it is a
//! full-forward precision floor, not an `lm_head` bug. Check A re-slices
//! one residual through `enqueue_lm_head_slice` and is bit-exact on
//! `Q4Tc`, and this section re-slices one residual with a synthetic
//! `lm_head`-only LoRA within `0.10`, so the residual already differs
//! before `lm_head`. Check B re-runs all 52 layers at `M = 72` vs
//! `64 + 8`, changing base GEMM shapes, attention split-K / SWA store
//! regime, and the LoRA regime per chunk (cuBLAS TC at `M = 64`, tiled
//! at `M = 72`/`8`; identical drift at `GLIMMER_LORA_FAST_MAX_M=0` and
//! `=16` rules out only the fused fast kernel, not TC-vs-tiled). LoRA
//! amplifies that upstream FP16 rounding at every layer — without LoRA
//! rows `0..63` stay `0.000000` — and no single kernel is wrong.
//! Unifying the LoRA regime across `M` would remove only part of the
//! divergence at TC/fast-path speed cost, so Check B's `4.00`/`3.20`
//! bounds are retained as a floor: neither tightened to this section's
//! `0.10` (that would fail on real P3) nor loosened further.
//!
//! Tolerances are deliberately far tighter than Check B's
//! `LORA_CROSS_KERNEL_TOP5_TOL = 4.00`: Check B re-runs all 52 layers at
//! different `M`, so its drift is a full-forward cross-kernel floor (see
//! the `lm_head_chunk.rs` header), while here the only cross-regime
//! freedom is the `lm_head` `apply_lora_group_seq` itself — tensor-core
//! (`M` 32/64) vs tiled (`M` 8/72), both FP32-accumulating and FP16
//! rounding the final logits. Two regimes each within the kernel-level
//! `0.05` bound of a common FP64 reference (`lora.rs`
//! `check_overlapping_lora_group`) agree pairwise within `0.10` by the
//! triangle inequality; that is the bound used here, with top-5 tokens
//! required present in the reference top-64 at any tolerance.
//!
//! The graph case uses a non-causal `M = 8` decode batch (distinct
//! `page_off`/`swa_slot` per row), the only shape `forward_step`'s decode
//! graph path captures (`graph.rs`: `!is_causal_prefill`, canonical `M`).
//! `glimmer_lora_init()` runs before capture so the cuBLAS handle is
//! never created lazily inside the capture, and capture is asserted via
//! the graph-cache size growing — the capture-failure eager fallback in
//! `graph.rs` would otherwise return `Ok` and mask a missing graph.

use std::ffi::c_void;

use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend, MAX_TOPK};
use crate::ffi::{glimmer_lora_init, TokenMeta};
use crate::weights::{LayerLora, LoraGroup, LoraSlice, TargetLora, WeightMat};
use anyhow::{ensure, Result};
use half::f16;

/// Pairwise top-5/LSE bound for two `lm_head`-only partitions of one
/// residual (see module header): the sum of the two `0.05` kernel-level
/// reference bounds, not a loosened Check B bound.
const LM_HEAD_LORA_TOP5_TOL: f32 = 0.10;
const LM_HEAD_LORA_LSE_TOL: f32 = 0.10;
/// A synthetic LoRA that sources `x_buf` correctly must move the top-5
/// logits by far more than one FP16 ULP; `1e-3` only excludes the exact
/// zero of a dropped/never-applied LoRA.
const LM_HEAD_LORA_MIN_DELTA: f32 = 1e-3;
/// Eager-vs-graph parity, mirroring the real-model graph test in
/// `selftest/mod.rs` (top-10 IDs exact, vals within `0.02`).
const GRAPH_VAL_TOL: f32 = 0.02;
const GRAPH_LSE_TOL: f32 = 0.05;

pub fn run_lm_head_lora_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    println!("\n=== LM_HEAD LORA PARITY (enqueue_lm_head_slice) ===");
    if eng.backend.is_mixed() {
        println!("  lm_head LoRA: SKIP (MixedIq has no lm_head LoRA path)");
        return Ok(());
    }
    let branch = match &eng.backend {
        ModelBackend::Q4Tc(w) => {
            if matches!(w.output, WeightMat::Qe(_)) {
                "QE fused rmsnorm_to_qe lora_x_out"
            } else {
                "GLIMMER_QE=0 legacy standalone glimmer_rmsnorm_f16"
            }
        }
        ModelBackend::MixedIq(_) => unreachable!("MixedIq guarded above"),
    };
    println!("  lm_head LoRA branch: {branch}");
    ensure!(
        unsafe { glimmer_lora_init() } == 0,
        "glimmer_lora_init() failed in lm_head_lora selftest"
    );
    check_lm_head_lora_chunked(eng, next_u32)?;
    check_lm_head_lora_graph_capture(eng, next_u32)?;
    println!("  LM_HEAD LORA PARITY [PASS]");
    Ok(())
}

/// Build a synthetic `TargetLora` carrying only an `lm_head` group:
/// two overlapping rank-2 slices, both at `out_offset == 0`, over the
/// real `n_embd`/`n_vocab`. All layer groups are `None`, so installing
/// this never changes layer LoRA behaviour; only `enqueue_lm_head_slice`
/// (and the final-layer `lm_head_x` write when `logit_rows == m`) sees
/// it. Buffer sizes mirror `TargetLora::load`.
fn synthetic_lm_head_lora(
    eng: &GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<TargetLora> {
    let cfg = eng.cfg();
    let ranks = [2usize, 2];
    let eff_scales = [0.75f32, 1.25];
    let total_rank: usize = ranks.iter().sum();
    let a_host: Vec<u16> = (0..total_rank * cfg.n_embd)
        .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
        .collect();
    let mut rank_offset = 0usize;
    let mut slices = Vec::with_capacity(ranks.len());
    for (&rank, &eff_scale) in ranks.iter().zip(eff_scales.iter()) {
        let b_host: Vec<u16> = (0..cfg.n_vocab * rank)
            .map(|_| f16::from_f32(((next_u32() % 200) as f32 / 1000.0) - 0.1).to_bits())
            .collect();
        slices.push(LoraSlice {
            b: DevBuf::from_slice(&b_host)?,
            rank,
            in_dim: cfg.n_embd,
            out_dim: cfg.n_vocab,
            out_offset: 0,
            rank_offset,
            eff_scale,
        });
        rank_offset += rank;
    }
    let layers = (0..cfg.n_layer)
        .map(|_| LayerLora {
            qkvg: None,
            wo: None,
            ffn_gu: None,
            ffn_down: None,
        })
        .collect();
    Ok(TargetLora {
        layers,
        lm_head: Some(LoraGroup {
            a_stacked: DevBuf::from_slice(&a_host)?,
            total_rank,
            in_dim: cfg.n_embd,
            slices,
        }),
        x_buf: DevBuf::alloc(eng.scratch.max_batch * cfg.n_ff * 2)?,
        h_f16_buf: DevBuf::alloc(eng.scratch.max_batch * total_rank * 2)?,
        h_f32_buf: DevBuf::alloc(eng.scratch.max_batch * total_rank * 4)?,
        summary: "synthetic lm_head-only r2+r2 (selftest)".to_string(),
    })
}

fn check_lm_head_lora_chunked(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    const M: usize = 72;
    let toks: Vec<i32> = (0..M).map(|i| (1000 + (i * 7919 % 100_000)) as i32).collect();
    let meta: Vec<TokenMeta> = (0..M)
        .map(|i| TokenMeta {
            pos: i as i32,
            kv_pos: i as i32,
            kv_len: (i + 1) as i32,
            page_off: 0,
            swa_slot: 0,
            tree_base_kv: -1,
            tree_mask: 0,
        })
        .collect();
    let pages = eng.kv.alloc_pages(2)?;
    let result = (|| -> Result<()> {
        // One forward with the engine's real LoRA (if any); the residual
        // is then re-sliced only through enqueue_lm_head_slice.
        eng.forward_logit_rows0_once(
            &toks,
            &meta,
            &pages,
            M,
            false,
            std::ptr::null::<c_void>(),
        )?;
        let synthetic = synthetic_lm_head_lora(eng, next_u32)?;
        let saved = eng.lora.replace(synthetic);
        let run = (|| -> Result<()> {
            let (ids_a, vals_a) = eng.collect_lm_head_slices(&[(0, 64), (64, 8)], M, true)?;
            let lse_a = eng.last_topk_lse.clone();
            // Same partition again: deterministic bit-for-bit.
            let (ids_a2, vals_a2) = eng.collect_lm_head_slices(&[(0, 64), (64, 8)], M, true)?;
            let lse_a2 = eng.last_topk_lse.clone();
            ensure!(
                ids_a == ids_a2 && vals_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>() == vals_a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>() && lse_a.iter().map(|v| v.to_bits()).collect::<Vec<_>>() == lse_a2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "lm_head LoRA partition (0,64)+(64,8) is not deterministic bit-for-bit"
            );
            let (ids_b, vals_b) = eng.collect_lm_head_slices(&[(0, 32), (32, 32), (64, 8)], M, true)?;
            let lse_b = eng.last_topk_lse.clone();
            let (ids_c, vals_c) = eng.collect_lm_head_slices(&[(0, 72)], M, true)?;
            let lse_c = eng.last_topk_lse.clone();
            assert_top5_close("lm_head LoRA (0,32)+(32,32)+(64,8) vs (0,64)+(64,8)", &ids_a, &vals_a, &lse_a, &ids_b, &vals_b, &lse_b)?;
            assert_top5_close("lm_head LoRA (0,72) vs (0,64)+(64,8)", &ids_a, &vals_a, &lse_a, &ids_c, &vals_c, &lse_c)?;
            // No-LoRA control on the same residual: the synthetic LoRA
            // must actually move logits, proving x_buf was sourced and
            // apply_lora_group_seq ran (a null/stale x_buf fails here).
            eng.lora = None;
            let (ids_0, vals_0) = eng.collect_lm_head_slices(&[(0, 64), (64, 8)], M, true)?;
            let max_delta = top5_max_delta(&ids_a, &vals_a, &ids_0, &vals_0);
            ensure!(
                max_delta > LM_HEAD_LORA_MIN_DELTA,
                "lm_head LoRA had no effect on top-5 logits (max delta {max_delta:.6} <= {LM_HEAD_LORA_MIN_DELTA}); x_buf sourcing or apply_lora_group_seq dropped"
            );
            println!(
                "  lm_head LoRA chunked: partitions within {LM_HEAD_LORA_TOP5_TOL}, no-LoRA max top-5 delta={max_delta:.4} [PASS]"
            );
            Ok(())
        })();
        eng.lora = saved;
        run
    })();
    eng.kv.free_page_list(&pages);
    result
}

fn check_lm_head_lora_graph_capture(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    const M: usize = 8;
    let toks: Vec<i32> = (0..M).map(|i| (1000 + (i * 7919 % 100_000)) as i32).collect();
    // Distinct page_off/swa_slot per row: non-causal decode shape, the
    // only shape the decode graph path captures.
    let meta: Vec<TokenMeta> = (0..M)
        .map(|i| TokenMeta {
            pos: i as i32,
            kv_pos: i as i32,
            kv_len: (i + 1) as i32,
            page_off: i as i32,
            swa_slot: i as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        })
        .collect();
    let pages = eng.kv.alloc_pages(M)?;
    let result = (|| -> Result<()> {
        let synthetic = synthetic_lm_head_lora(eng, next_u32)?;
        let saved = eng.lora.replace(synthetic);
        let run = (|| -> Result<()> {
            let (ids_e, vals_e) =
                eng.forward_step_ex_with_lse(&toks, &meta, &pages, 256, M, false, false, true)?;
            let lse_e = eng.last_topk_lse.clone();
            let graphs_before = eng.graphs.len();
            let (ids_g, vals_g) =
                eng.forward_step_ex_with_lse(&toks, &meta, &pages, 256, M, true, false, true)?;
            let lse_g = eng.last_topk_lse.clone();
            ensure!(
                eng.graphs.len() > graphs_before,
                "lm_head LoRA graph capture did not grow the graph cache ({graphs_before} -> {}); eager fallback would mask the test",
                eng.graphs.len()
            );
            let (ids_g2, vals_g2) =
                eng.forward_step_ex_with_lse(&toks, &meta, &pages, 256, M, true, false, true)?;
            let lse_g2 = eng.last_topk_lse.clone();
            ensure!(
                ids_g == ids_g2
                    && vals_g.iter().map(|v| v.to_bits()).collect::<Vec<_>>() == vals_g2.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    && lse_g.iter().map(|v| v.to_bits()).collect::<Vec<_>>() == lse_g2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "cached lm_head LoRA graph replay differs from first capture"
            );
            for row in 0..M {
                ensure!(
                    ids_e[row * MAX_TOPK] == ids_g[row * MAX_TOPK],
                    "lm_head LoRA graph top-1 differs at row {row}: eager {} vs graph {}",
                    ids_e[row * MAX_TOPK],
                    ids_g[row * MAX_TOPK]
                );
            }
            let max_val_diff = vals_e
                .iter()
                .zip(vals_g.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_lse_diff = lse_e
                .iter()
                .zip(lse_g.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            ensure!(
                max_val_diff <= GRAPH_VAL_TOL && max_lse_diff <= GRAPH_LSE_TOL,
                "lm_head LoRA graph vs eager: max val diff {max_val_diff:.6} (tol {GRAPH_VAL_TOL}), max LSE diff {max_lse_diff:.6} (tol {GRAPH_LSE_TOL})"
            );
            println!(
                "  lm_head LoRA graph: captured, replay bit-exact, eager val diff={max_val_diff:.6} LSE diff={max_lse_diff:.6} [PASS]"
            );
            Ok(())
        })();
        eng.lora = saved;
        run
    })();
    eng.kv.free_page_list(&pages);
    result
}

/// Assert every top-5 token of the reference appears in the candidate's
/// top-`MAX_TOPK` with logit diff within `LM_HEAD_LORA_TOP5_TOL`, and
/// LSE within `LM_HEAD_LORA_LSE_TOL`.
fn assert_top5_close(
    label: &str,
    ref_ids: &[i32],
    ref_vals: &[f32],
    ref_lse: &[f32],
    got_ids: &[i32],
    got_vals: &[f32],
    got_lse: &[f32],
) -> Result<()> {
    let m = ref_lse.len();
    ensure!(
        ref_ids.len() == m * MAX_TOPK && got_ids.len() == m * MAX_TOPK,
        "{label}: lengths {} / {} != {} * {MAX_TOPK}",
        ref_ids.len(),
        got_ids.len(),
        m
    );
    let mut max_diff = 0.0f32;
    for row in 0..m {
        for rank in 0..5 {
            let id = ref_ids[row * MAX_TOPK + rank];
            let want = ref_vals[row * MAX_TOPK + rank];
            ensure!(want.is_finite(), "{label}: non-finite reference logit row {row} rank {rank}");
            let pos = got_ids[row * MAX_TOPK..(row + 1) * MAX_TOPK]
                .iter()
                .position(|&x| x == id)
                .unwrap_or_else(|| {
                    panic!("{label}: row {row} top-5 token {id} missing from candidate top-{MAX_TOPK}")
                });
            let got = got_vals[row * MAX_TOPK + pos];
            ensure!(got.is_finite(), "{label}: non-finite candidate logit row {row} token {id}");
            max_diff = max_diff.max((want - got).abs());
        }
    }
    let max_lse_diff = ref_lse
        .iter()
        .zip(got_lse.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    ensure!(
        max_diff <= LM_HEAD_LORA_TOP5_TOL,
        "{label}: max top-5 diff {max_diff:.6} > {LM_HEAD_LORA_TOP5_TOL}"
    );
    ensure!(
        max_lse_diff <= LM_HEAD_LORA_LSE_TOL,
        "{label}: max LSE diff {max_lse_diff:.6} > {LM_HEAD_LORA_LSE_TOL}"
    );
    Ok(())
}

/// Largest per-token top-5 logit difference between two same-shaped
/// top-k results (tokens present in both; missing tokens count as the
/// full gap to the candidate row's minimum, so a LoRA-induced re-rank
/// still registers).
fn top5_max_delta(a_ids: &[i32], a_vals: &[f32], b_ids: &[i32], b_vals: &[f32]) -> f32 {
    let mut max_delta = 0.0f32;
    for row in 0..(a_ids.len() / MAX_TOPK) {
        for rank in 0..5 {
            let id = a_ids[row * MAX_TOPK + rank];
            let want = a_vals[row * MAX_TOPK + rank];
            if let Some(pos) = b_ids[row * MAX_TOPK..(row + 1) * MAX_TOPK]
                .iter()
                .position(|&x| x == id)
            {
                max_delta = max_delta.max((want - b_vals[row * MAX_TOPK + pos]).abs());
            } else {
                max_delta = max_delta.max((want - b_vals[row * MAX_TOPK + MAX_TOPK - 1]).abs());
            }
        }
    }
    max_delta
}
