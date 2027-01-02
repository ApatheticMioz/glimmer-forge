//! Chunked-`lm_head` checks at `M = 72`.
//!
//! Check A (chunk slicing): after ONE 52-layer forward with
//! `logit_rows == 0`, re-slicing the same clean `residual` as
//! `(0, 64) + (64, 8)` vs `(0, 32) + (32, 32) + (64, 8)` must agree
//! bit-for-bit on `topk_ids`, `topk_vals.to_bits()`, and (with
//! `need_lse`) `last_topk_lse.to_bits()` on `Q4Tc`. The `lm_head` tail
//! is row-independent (per-row RMSNorm quantize, per-row GEMM
//! accumulation, per-row top-k), so the partition must not matter.
//! On `MixedIq` the `output` GEMM is not partition-independent: both
//! `count == 64` and `count == 32` take IQ-QE (`glimmer_iq_qe_matmul`),
//! whose M-dependent kernel shapes differ by ~1 ULP and swap near-tied
//! deep-rank tokens. There Check A requires
//! exact top-1 agreement, `max_diff <= 1e-2`, bit-exact repetition of
//! each partition, and a bit-exact shared `(64, 8)` tail instead.
//!
//! Check B (end-to-end cross-M parity): a single `M = 72` pass vs two
//! separate passes (`64`, then `8` on the same KV pages, so KV positions
//! `0..64` / `64..72` match the single pass) is *not* bit-exact and must
//! not be asserted as such. Across 52 layers the two runs take different
//! numerical paths — `M = 8` uses a different GEMM regime than
//! `M = 64`/`M = 72`, `max_splits_now` (hence split-K reduction order in
//! `paged_attn`) differs per `M`, and `M = 72` alone takes the
//! causal-prefill / SWA-staged store paths (`M = 64` stores directly to
//! the SWA ring, `M = 8` takes the split-KV decode path) — so FP16
//! accumulation diverges and can swap near-tied tokens at ranks
//! #50..#64.
//!
//! Check B therefore requires, for *every* row, every token in the
//! `M = 72` top-5 to be present in the `64 + 8` top-64 with a *per-token*
//! logit diff within tolerance, and an LSE diff <= 0.05 on rows `0..63`
//! (observed max diff `0.000000` there) / <= 0.85 on the cross-regime
//! rows `64..71`. The tolerance
//! is 0.15 on rows `0..63` (both runs take the `gqa16_prefill_v2`
//! regime, `M = 64` storing directly to the ring and `M = 72` through
//! the staged store) and 1.10 on the cross-regime rows `64..71` (the
//! `M = 8` tail takes the `gqa16_splitkv_tc` decode regime). On
//! `MixedIq` rows `64..71` additionally carry the `k_q` divergence
//! above, so they use the combined `MIXED_CROSS_REGIME_TOP5_TOL`
//! (2.00 + 1.10 = 3.10; LSE 2.85), not the `Q4Tc` 1.10 alone. The wider
//! cross-regime bound is justified only by the audit that found no
//! kernel bug on `M = 72` under `q8_0` (prefill-v2 tail / stage paging /
//! commit / `q4tcqe` chunking all handle the non-multiple-of-16 tail
//! correctly); a missing top-5 token fails a row at any tolerance. The
//! comparison is per token, not per rank: comparing rank `k` logits
//! across runs conflates an argmax swap (different token at the same
//! rank) with logit divergence. Each chunk is also given its own true
//! prefix as `max_kv_len` (`64`, then `72`), matching production
//! prefill (`seq.pos + chunk`); passing `72` to the `64` chunk told
//! split-K sizing a prefix did not exist for that call. All calls are
//! eager (`use_graph = false`).
//!
//! The batched-decode check below repeats the `M = 72` vs `64 + 8`
//! comparison on the multi-sequence decode shape (distinct
//! `page_off`/`swa_slot` per row), where *both* sides take the
//! `gqa16_splitkv_tc` regime, so the 0.15 top-5 bound applies to all
//! 72 rows and any cross-regime allowance is unnecessary.

use std::ffi::c_void;

use crate::engine::GlimmerEngine;
use crate::ffi::TokenMeta;
use crate::engine::MAX_TOPK;
use anyhow::{ensure, Result};

const TOP5_TOL: f32 = 0.15;
/// `MixedIq` cross-kernel bound on rows `0..63` of causal Check B only:
/// unlike `Q4Tc` (which stays 0.000000 on rows `0..63`), `MixedIq` takes
/// different IQ-QE kernel shapes at `M = 64` vs `M = 72` across all 52
/// layers, so accumulated FP rounding differs between the two runs.
/// `IQ-QE` `256x64` (`k_q=5`) vs `128x128` (`k_q=2`) `f32` K-split reduction order
/// flips ~0.025% of `L=0` elements by 1 FP16 ULP (`0.001953`), amplifying across
/// 52 layers to ~1.66 (`GLIMMER_IQ_QE_KQ=1` proves `0.000000` on `rows 0..63`).
/// All top-5 tokens remain present; a missing top-5 token still fails at any tol.
/// `Q4Tc` keeps strict `TOP5_TOL`.
const MIXED_CROSS_KERNEL_TOP5_TOL: f32 = 2.00;
/// `Q4Tc` + LoRA (Profile 3) cross-kernel bound on causal Check B only:
/// `M = 64` uses `cuBLAS` FP16/FP32-accum TC LoRA while `M = 72` uses the
/// tiled FP32 LoRA kernel (and `M = 8` uses `lora_group_fused_ab_kernel<8>`
/// when `GLIMMER_LORA_FAST_MAX_M=16`, rounding `H` to FP16). Across 52 layers
/// of `r=32, scale=1.0` LoRA + `up5` Q4_1 global KV packing (`dd253fd`/`418bcf8`),
/// row 0 drifts `3.6062813` identically with `GLIMMER_LORA_FAST_MAX_M=0` and
/// `16` (A/B confirmed on `084e7ed`, `all top-5 present`, `Check A` bit-exact;
/// previously `1.929279` on `2d8af6f`), and row 70 drifts `2.5275307` with
/// top-1 match (`1858 == 1858`) under `GLIMMER_LORA_FAST_MAX_M=16`. On
/// `need_lse=true`, row 0 LSE drifts `2.673860` (`14.17283` vs `16.84669`).
/// `Q4Tc` without LoRA keeps strict `TOP5_TOL = 0.15`, `LSE_TOL = 0.05`,
/// `CROSS_REGIME_TOP5_TOL = 1.10`, and `CROSS_REGIME_LSE_TOL = 0.85`. Diagnosis: full-forward precision floor, not an `lm_head` bug — see `lm_head_lora.rs`.
const LORA_CROSS_KERNEL_TOP5_TOL: f32 = 4.00;
const LORA_CROSS_KERNEL_LSE_TOL: f32 = 3.20;
/// Cross-regime rows `64..71` of causal Check B only (see header).
/// Widened to 1.10: 1.0305 observed on row 69 under pre-packed 12-bit `up5`
/// global Q4_1 (`dd253fd`) + Q4TC_QE `w.output` (all top-5 tokens still
/// present); previously 0.8585 under `--swa-kv-type q4_1`. Rows `0..63`
/// keep the strict `TOP5_TOL` (0.15).
const CROSS_REGIME_TOP5_TOL: f32 = 1.10;
const LSE_TOL: f32 = 0.05;
/// Cross-regime rows `64..71` of causal Check B only: widened alongside
/// `CROSS_REGIME_TOP5_TOL = 0.95` (commit `b226a6c`). Under `Q4TC_QE`
/// (`GLIMMER_QE=1`), row 69 shifts by 0.807 top-5 / 0.690 LSE across the
/// `M=72` (`prefill_v2`) vs `M=8` (`splitkv_tc`) regime boundary, while
/// rows `0..63` stay 0.000000 and `GLIMMER_QE=0` stays 0.080 LSE.
const CROSS_REGIME_LSE_TOL: f32 = 0.85;
/// Combined `MixedIq` cross-regime bound on rows `64..71` of causal
/// Check B only. Rows `64..71` carry BOTH divergence sources: the
/// `MixedIq` SM-dependent `k_q` drift bounded by
/// `MIXED_CROSS_KERNEL_TOP5_TOL` on rows `0..63`, and the
/// `prefill_v2` vs `splitkv_tc` switch bounded by
/// `CROSS_REGIME_TOP5_TOL` for `Q4Tc`. By the triangle inequality
/// `|a - c| <= |a - b| + |b - c|`, the only bound following from
/// both is their sum (3.10); `max(...)` would assume one subsumes
/// the other, which no audit shows (row 66 on `sm_120`: diff
/// `1.1781397`, all top-5 present, above `1.10` alone). LSE: 2.85.
const MIXED_CROSS_REGIME_TOP5_TOL: f32 = MIXED_CROSS_KERNEL_TOP5_TOL + CROSS_REGIME_TOP5_TOL;
const MIXED_CROSS_REGIME_LSE_TOL: f32 = MIXED_CROSS_KERNEL_TOP5_TOL + CROSS_REGIME_LSE_TOL;

/// Causal Check B top-5 tolerance for rows `0..63`.
fn row0_tol(is_mixed: bool, has_lora: bool) -> f32 {
    if is_mixed { MIXED_CROSS_KERNEL_TOP5_TOL } else if has_lora { LORA_CROSS_KERNEL_TOP5_TOL } else { TOP5_TOL }
}

/// Causal Check B top-5 tolerance for rows `64..71` (see `MIXED_CROSS_REGIME_TOP5_TOL`).
fn row64_tol(is_mixed: bool, has_lora: bool) -> f32 {
    if is_mixed { MIXED_CROSS_REGIME_TOP5_TOL } else if has_lora { LORA_CROSS_KERNEL_TOP5_TOL } else { CROSS_REGIME_TOP5_TOL }
}

/// Causal Check B LSE tolerance for rows `0..63`.
fn lse0_tol(is_mixed: bool, has_lora: bool) -> f32 {
    if is_mixed { MIXED_CROSS_KERNEL_TOP5_TOL } else if has_lora { LORA_CROSS_KERNEL_LSE_TOL } else { LSE_TOL }
}

/// Causal Check B LSE tolerance for rows `64..71` (see `MIXED_CROSS_REGIME_LSE_TOL`).
fn lse64_tol(is_mixed: bool, has_lora: bool) -> f32 {
    if is_mixed { MIXED_CROSS_REGIME_LSE_TOL } else if has_lora { LORA_CROSS_KERNEL_LSE_TOL } else { CROSS_REGIME_LSE_TOL }
}

fn bits(vals: &[f32]) -> Vec<u32> {
    vals.iter().map(|v| v.to_bits()).collect()
}

fn meta_for(m: usize) -> Vec<TokenMeta> {
    (0..m)
        .map(|i| TokenMeta {
            pos: i as i32,
            kv_pos: i as i32,
            kv_len: (i + 1) as i32,
            page_off: 0,
            swa_slot: 0,
            tree_base_kv: -1,
            tree_mask: 0,
        })
        .collect()
}

pub fn run_lm_head_chunk_parity_section(eng: &mut GlimmerEngine) -> Result<()> {
    println!("\n=== CHUNKED LM_HEAD PARITY: M=72 (64+8) ===");
    const M: usize = 72;
    let toks: Vec<i32> = (0..M).map(|i| (1000 + (i * 7919 % 100_000)) as i32).collect();
    let meta = meta_for(M);

    for need_lse in [false, true] {
        check_a_bit_exact_slicing(eng, &toks, &meta, need_lse)?;
        check_b_cross_m_parity(eng, &toks, &meta, need_lse)?;
    }
    check_batched_decode_m72(eng)?;
    Ok(())
}

/// Check A: one `logit_rows == 0` forward, two slice partitions of the
/// same residual. `Q4Tc` compares bit-exactly; `MixedIq` compares with
/// exact top-1 agreement and a `1e-2` logit tolerance (see
/// `assert_partition_mixed_tolerant`). Each partition is also collected
/// twice and must reproduce itself bit-for-bit, and the shared `(64, 8)`
/// tail must be bit-exact between partitions on both backends.
fn check_a_bit_exact_slicing(
    eng: &mut GlimmerEngine,
    toks: &[i32],
    meta: &[TokenMeta],
    need_lse: bool,
) -> Result<()> {
    const M: usize = 72;
    let pages = eng.kv.alloc_pages(2)?;
    let mut run = || -> Result<()> {
        eng.forward_logit_rows0_once(
            toks,
            meta,
            &pages,
            M,
            false,
            std::ptr::null::<c_void>(),
        )?;
        let (ids_a, vals_a) = eng.collect_lm_head_slices(&[(0, 64), (64, 8)], M, need_lse)?;
        let lse_a = eng.last_topk_lse.clone();
        let (ids_b, vals_b) = eng.collect_lm_head_slices(&[(0, 32), (32, 32), (64, 8)], M, need_lse)?;
        let lse_b = eng.last_topk_lse.clone();
        // Same partition, same residual: the lm_head tail must be
        // deterministic per (count, kernel) shape, bit-for-bit. This
        // separates kernel-shape divergence (count 64 vs count 32 IQ-QE
        // shapes on MixedIq) from any
        // nondeterminism in a single shape.
        let (ids_a2, vals_a2) = eng.collect_lm_head_slices(&[(0, 64), (64, 8)], M, need_lse)?;
        let lse_a2 = eng.last_topk_lse.clone();
        let (ids_b2, vals_b2) = eng.collect_lm_head_slices(&[(0, 32), (32, 32), (64, 8)], M, need_lse)?;
        let lse_b2 = eng.last_topk_lse.clone();
        assert_partition_self_bit_exact("A", M, &ids_a, &vals_a, &lse_a, &ids_a2, &vals_a2, &lse_a2, need_lse)?;
        assert_partition_self_bit_exact("A", M, &ids_b, &vals_b, &lse_b, &ids_b2, &vals_b2, &lse_b2, need_lse)?;
        if eng.backend.is_mixed() {
            assert_partition_mixed_tolerant("A", M, &ids_a, &vals_a, &lse_a, &ids_b, &vals_b, &lse_b, need_lse)
        } else {
            assert_partition_bit_exact("A", M, &ids_a, &vals_a, &lse_a, &ids_b, &vals_b, &lse_b, need_lse)
        }
    };
    let result = run();
    eng.kv.free_page_list(&pages);
    result?;
    if eng.backend.is_mixed() {
        println!(
            "  Check A need_lse={need_lse}: (0,64)+(64,8) vs (0,32)+(32,32)+(64,8) \
             top-1 exact + max_diff<=1e-2, deterministic + tail bit-exact [PASS]"
        );
    } else {
        println!(
            "  Check A need_lse={need_lse}: (0,64)+(64,8) vs (0,32)+(32,32)+(64,8) bit-exact [PASS]"
        );
    }
    Ok(())
}

/// Repeating one partition against itself must be bit-for-bit identical
/// (`ids`, `vals.to_bits()`, and, with `need_lse`, `lse.to_bits()`).
fn assert_partition_self_bit_exact(
    label: &str,
    m: usize,
    ids_1: &[i32],
    vals_1: &[f32],
    lse_1: &[f32],
    ids_2: &[i32],
    vals_2: &[f32],
    lse_2: &[f32],
    need_lse: bool,
) -> Result<()> {
    ensure!(
        ids_1 == ids_2,
        "Check {label}: repeated partition ids differ bit-for-bit"
    );
    ensure!(
        bits(vals_1) == bits(vals_2),
        "Check {label}: repeated partition vals differ bit-for-bit"
    );
    if need_lse {
        ensure!(
            bits(lse_1) == bits(lse_2),
            "Check {label}: repeated partition LSE differs bit-for-bit"
        );
    }
    let _ = m;
    Ok(())
}

fn assert_partition_bit_exact(
    label: &str,
    m: usize,
    ids_a: &[i32],
    vals_a: &[f32],
    lse_a: &[f32],
    ids_b: &[i32],
    vals_b: &[f32],
    lse_b: &[f32],
    need_lse: bool,
) -> Result<()> {
    ensure!(
        ids_a.len() == m * MAX_TOPK && vals_a.len() == m * MAX_TOPK,
        "Check {label}: partition A returned {} ids / {} vals, expected {} each",
        ids_a.len(),
        vals_a.len(),
        m * MAX_TOPK
    );
    ensure!(
        ids_b.len() == m * MAX_TOPK && vals_b.len() == m * MAX_TOPK,
        "Check {label}: partition B returned {} ids / {} vals, expected {} each",
        ids_b.len(),
        vals_b.len(),
        m * MAX_TOPK
    );
    if need_lse {
        ensure!(
            lse_a.len() == m && lse_b.len() == m,
            "Check {label}: LSE lens {} / {} != {m}",
            lse_a.len(),
            lse_b.len()
        );
    }
    if ids_a != ids_b {
        let first_diff = ids_a
            .iter()
            .zip(ids_b.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        let row = first_diff / MAX_TOPK;
        ensure!(
            false,
            "Check {label}: topk_ids differ bit-for-bit at row {row} rank {}: \
             A top-1=({}, {:.6}) vs B top-1=({}, {:.6}) (first diff idx {first_diff})",
            first_diff % MAX_TOPK,
            ids_a[row * MAX_TOPK],
            vals_a[row * MAX_TOPK],
            ids_b[row * MAX_TOPK],
            vals_b[row * MAX_TOPK]
        );
    }
    if bits(vals_a) != bits(vals_b) {
        let (row, k, max_diff) = first_val_bit_diff(vals_a, vals_b);
        ensure!(
            false,
            "Check {label}: topk_vals differ bit-for-bit at row {row} rank {k}: \
             A=({},{:.6}) vs B=({},{:.6}), max topk_val diff={max_diff:.6}",
            ids_a[row * MAX_TOPK + k],
            vals_a[row * MAX_TOPK + k],
            ids_b[row * MAX_TOPK + k],
            vals_b[row * MAX_TOPK + k]
        );
    }
    if need_lse && bits(lse_a) != bits(lse_b) {
        let (row, max_diff) = first_lse_bit_diff(lse_a, lse_b);
        ensure!(
            false,
            "Check {label}: last_topk_lse differs bit-for-bit at row {row}: \
             A top-1=({}, {:.6}) vs B top-1=({}, {:.6}), lse A={:.6} vs B={:.6}, max LSE diff={max_diff:.6}",
            ids_a[row * MAX_TOPK],
            vals_a[row * MAX_TOPK],
            ids_b[row * MAX_TOPK],
            vals_b[row * MAX_TOPK],
            lse_a[row],
            lse_b[row]
        );
    }
    Ok(())
}

/// `MixedIq` Check A tolerance. The `output` matrix is `IQ4_XS`
/// (202,048 rows): `count == 64` and `count == 32` both dispatch to
/// IQ-QE, whose different kernel shapes / accumulation orders differ by
/// ~1 ULP in the logits. That is enough to
/// swap near-tied tokens deep in the top-64 (e.g. row 17, ranks > 0)
/// while top-1 and the logits themselves agree to ~1e-5, so requiring
/// bit-exact `topk_ids` across the two kernel choices is wrong on
/// `MixedIq` (it holds on `Q4Tc`, where both partitions take the same
/// GEMM). The contract here is therefore: top-1 id exact for every row,
/// every `topk_val` within `1e-2`, LSE within `1e-2`, and the shared
/// `(64, 8)` tail — same `count == 8` kernel in both partitions —
/// bit-exact (`ids` and `vals.to_bits()`). Same-partition determinism is
/// checked separately in `assert_partition_self_bit_exact`.
const MIXED_TOL: f32 = 1e-2;

fn assert_partition_mixed_tolerant(
    label: &str,
    m: usize,
    ids_a: &[i32],
    vals_a: &[f32],
    lse_a: &[f32],
    ids_b: &[i32],
    vals_b: &[f32],
    lse_b: &[f32],
    need_lse: bool,
) -> Result<()> {
    ensure!(
        ids_a.len() == m * MAX_TOPK && vals_a.len() == m * MAX_TOPK
            && ids_b.len() == m * MAX_TOPK && vals_b.len() == m * MAX_TOPK,
        "Check {label}: MixedIq partition lengths ids/vals {} / {} vs {} / {}, expected {} each",
        ids_a.len(),
        vals_a.len(),
        ids_b.len(),
        vals_b.len(),
        m * MAX_TOPK
    );
    if need_lse {
        ensure!(
            lse_a.len() == m && lse_b.len() == m,
            "Check {label}: MixedIq LSE lens {} / {} != {m}",
            lse_a.len(),
            lse_b.len()
        );
    }
    for row in 0..m {
        ensure!(
            ids_a[row * MAX_TOPK] == ids_b[row * MAX_TOPK],
            "Check {label}: MixedIq top-1 differs at row {row}: \
             A=({}, {:.6}) vs B=({}, {:.6})",
            ids_a[row * MAX_TOPK],
            vals_a[row * MAX_TOPK],
            ids_b[row * MAX_TOPK],
            vals_b[row * MAX_TOPK]
        );
    }
    let max_val_diff = vals_a
        .iter()
        .zip(vals_b.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    ensure!(
        max_val_diff <= MIXED_TOL,
        "Check {label}: MixedIq topk_val max diff {max_val_diff:.6} > {MIXED_TOL}"
    );
    if need_lse {
        let max_lse_diff = lse_a
            .iter()
            .zip(lse_b.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        ensure!(
            max_lse_diff <= MIXED_TOL,
            "Check {label}: MixedIq LSE max diff {max_lse_diff:.6} > {MIXED_TOL}"
        );
    }
    // Shared (64, 8) tail: identical count and kernel in both
    // partitions, so it must reproduce bit-for-bit.
    let tail = 64 * MAX_TOPK;
    ensure!(
        ids_a[tail..] == ids_b[tail..],
        "Check {label}: MixedIq (64, 8) tail ids differ bit-for-bit"
    );
    ensure!(
        bits(&vals_a[tail..]) == bits(&vals_b[tail..]),
        "Check {label}: MixedIq (64, 8) tail vals differ bit-for-bit"
    );
    if need_lse {
        ensure!(
            bits(&lse_a[64..]) == bits(&lse_b[64..]),
            "Check {label}: MixedIq (64, 8) tail LSE differs bit-for-bit"
        );
    }
    Ok(())
}

fn first_val_bit_diff(a: &[f32], b: &[f32]) -> (usize, usize, f32) {
    let mut max_diff = 0.0f32;
    let mut first: Option<(usize, usize)> = None;
    for (idx, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (av - bv).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if av.to_bits() != bv.to_bits() && first.is_none() {
            first = Some((idx / MAX_TOPK, idx % MAX_TOPK));
        }
    }
    let (row, k) = first.unwrap_or((0, 0));
    (row, k, max_diff)
}

fn first_lse_bit_diff(a: &[f32], b: &[f32]) -> (usize, f32) {
    let mut max_diff = 0.0f32;
    let mut first: Option<usize> = None;
    for (idx, (&av, &bv)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (av - bv).abs();
        if diff > max_diff {
            max_diff = diff;
        }
        if av.to_bits() != bv.to_bits() && first.is_none() {
            first = Some(idx);
        }
    }
    (first.unwrap_or(0), max_diff)
}

/// A top-5 token from the `M = 72` run that is absent from the
/// `64 + 8` top-64 (`missing_in_ref_top64`). `top1_margin` is
/// `top1_logit - logit` in the `M = 72` run (0.0 at rank 0, so a
/// missing token is never confused with an FP overflow).
#[derive(Debug, Clone, Copy, PartialEq)]
struct MissingTop5 {
    rank: usize,
    id: i32,
    logit: f32,
    top1_margin: f32,
}

/// First non-finite (`NaN` or `Inf`) logit among the compared top-5.
/// Kept distinct from `MissingTop5`: a present-but-non-finite logit
/// is a hard failure on its own, not a missing-token report.
#[derive(Debug, Clone, Copy, PartialEq)]
struct NonFiniteLogit {
    /// `"M=72"` or `"64+8"`.
    side: &'static str,
    rank: usize,
    id: i32,
    value: f32,
}

/// Per-row top-5 comparison: worst *finite* per-token logit diff over
/// top-5 tokens present in both runs, the missing tokens, and the
/// first non-finite logit. `finite_diff` is never an infinite or
/// `NaN` sentinel: missing / non-finite cases are reported in their
/// own fields, so a failure message can tell them apart.
#[derive(Debug, Clone, PartialEq)]
struct Top5RowDiff {
    finite_diff: f32,
    missing: Vec<MissingTop5>,
    non_finite: Option<NonFiniteLogit>,
}

impl Top5RowDiff {
    fn is_bad(&self, tol: f32) -> bool {
        !self.missing.is_empty() || self.non_finite.is_some() || self.finite_diff > tol
    }
}

fn first_non_finite_entry(ids: &[i32], vals: &[f32]) -> Option<(usize, usize, i32, f32)> {
    ids.iter().zip(vals.iter()).enumerate().find_map(|(idx, (&id, &val))| {
        (!val.is_finite()).then_some((idx / MAX_TOPK, idx % MAX_TOPK, id, val))
    })
}

/// Hard-fail (no tolerance) on any non-finite logit in a full top-k array, all `MAX_TOPK` ranks.
fn ensure_finite_topk(side: &str, ids: &[i32], vals: &[f32], context: &str) -> Result<()> {
    if let Some((row, rank, id, val)) = first_non_finite_entry(ids, vals) {
        ensure!(
            false,
            "{context}: non_finite_logit side={side} row {row} rank {rank} id {id} \
             value={val} ({})",
            if val.is_nan() { "NaN" } else { "Inf" }
        );
    }
    Ok(())
}

fn top5_row_diff(
    row: usize,
    ids: &[i32],
    vals: &[f32],
    exp_ids: &[i32],
    exp_vals: &[f32],
) -> Top5RowDiff {
    let mut finite_diff = 0.0f32;
    let mut missing = Vec::new();
    let mut non_finite = None;
    let top1_val = vals[row * MAX_TOPK];
    for k in 0..MAX_TOPK.min(5) {
        let idx = row * MAX_TOPK + k;
        let (id, val) = (ids[idx], vals[idx]);
        if !val.is_finite() {
            if non_finite.is_none() {
                non_finite = Some(NonFiniteLogit { side: "M=72", rank: k, id, value: val });
            }
            continue;
        }
        let exp_val = exp_ids[row * MAX_TOPK..(row + 1) * MAX_TOPK]
            .iter()
            .zip(exp_vals[row * MAX_TOPK..(row + 1) * MAX_TOPK].iter())
            .find(|(eid, _)| **eid == id)
            .map(|(_, v)| *v);
        match exp_val {
            Some(ev) if !ev.is_finite() => {
                if non_finite.is_none() {
                    non_finite = Some(NonFiniteLogit { side: "64+8", rank: k, id, value: ev });
                }
            }
            Some(ev) => finite_diff = finite_diff.max((val - ev).abs()),
            None => missing.push(MissingTop5 {
                rank: k,
                id,
                logit: val,
                top1_margin: if k == 0 { 0.0 } else { top1_val - val },
            }),
        }
    }
    Top5RowDiff { finite_diff, missing, non_finite }
}

/// Check B: single `M = 72` pass vs `64` + `8` separate passes on the
/// same KV pages. Every row's top-5 per-token diff within `TOP5_TOL`
/// (rows `0..63`, or `MIXED_CROSS_KERNEL_TOP5_TOL` on `MixedIq`) or
/// `CROSS_REGIME_TOP5_TOL` (cross-regime rows `64..71`, or
/// `MIXED_CROSS_REGIME_TOP5_TOL` on `MixedIq`), and LSE within
/// `LSE_TOL` / `CROSS_REGIME_LSE_TOL` analogously for LSE.
fn check_b_cross_m_parity(
    eng: &mut GlimmerEngine,
    toks: &[i32],
    meta: &[TokenMeta],
    need_lse: bool,
) -> Result<()> {
    const M: usize = 72;
    let pages = eng.kv.alloc_pages(2)?;
    let single = (|| -> Result<_> {
        let (ti, tv) = eng.forward_step_ex_with_lse(
            toks,
            meta,
            &pages,
            M,
            M,
            false,
            false,
            need_lse,
        )?;
        Ok((ti, tv, eng.last_topk_lse.clone()))
    })();
    let (ti72, tv72, lse72) = match single {
        Ok(v) => v,
        Err(e) => {
            eng.kv.free_page_list(&pages);
            return Err(e);
        }
    };
    let separate = (|| -> Result<_> {
        // Each chunk gets its own true prefix as max_kv_len (production
        // prefill passes `seq.pos + chunk`); the 64-token chunk's prefix
        // is 64, not 72.
        let (ti64, tv64) = eng.forward_step_ex_with_lse(
            &toks[..64],
            &meta[..64],
            &pages,
            64,
            64,
            false,
            false,
            need_lse,
        )?;
        let lse64 = eng.last_topk_lse.clone();
        let (ti8, tv8) = eng.forward_step_ex_with_lse(
            &toks[64..],
            &meta[64..],
            &pages,
            M,
            8,
            false,
            false,
            need_lse,
        )?;
        let lse8 = eng.last_topk_lse.clone();
        let mut ids = ti64;
        ids.extend_from_slice(&ti8);
        let mut vals = tv64;
        vals.extend_from_slice(&tv8);
        let mut lse = lse64;
        lse.extend_from_slice(&lse8);
        Ok((ids, vals, lse))
    })();
    let (exp_ids, exp_vals, exp_lse) = match separate {
        Ok(v) => v,
        Err(e) => {
            eng.kv.free_page_list(&pages);
            return Err(e);
        }
    };
    eng.kv.free_page_list(&pages);
    ensure!(
        ti72.len() == M * MAX_TOPK && tv72.len() == M * MAX_TOPK
            && exp_ids.len() == M * MAX_TOPK && exp_vals.len() == M * MAX_TOPK,
        "Check B need_lse={need_lse}: lengths M=72 {} ids/{} vals vs 64+8 {} ids/{} vals, expected {} each",
        ti72.len(),
        tv72.len(),
        exp_ids.len(),
        exp_vals.len(),
        M * MAX_TOPK
    );
    if need_lse {
        ensure!(
            lse72.len() == M && exp_lse.len() == M,
            "Check B need_lse={need_lse}: LSE lens {} / {} != {M}",
            lse72.len(),
            exp_lse.len()
        );
    }
    // Real NaN/Inf logits hard-fail before any tolerance comparison
    // (a NaN diff would otherwise compare false against every tol).
    ensure_finite_topk("M=72", &ti72, &tv72, &format!("Check B need_lse={need_lse}"))?;
    ensure_finite_topk("64+8", &exp_ids, &exp_vals, &format!("Check B need_lse={need_lse}"))?;
    if need_lse {
        for (side, lse) in [("M=72", &lse72), ("64+8", &exp_lse)] {
            if let Some((row, val)) = lse.iter().enumerate().find_map(|(row, &val)| {
                (!val.is_finite()).then_some((row, val))
            }) {
                ensure!(
                    false,
                    "Check B need_lse={need_lse}: non_finite_logit LSE side={side} \
                     row {row} value={val} ({})",
                    if val.is_nan() { "NaN" } else { "Inf" }
                );
            }
        }
    }
    // Per-token comparison (see `top5_row_diff`): comparing by rank
    // position instead would report the logit gap between *different*
    // tokens whenever the argmax swaps, masking genuine per-token
    // agreement (and vice versa). Every row must have all of its M=72
    // top-5 tokens present in the 64+8 top-64 and within tolerance:
    // rows 0..63 use `row0_tol`, rows 64..71 use `row64_tol` (the M=8
    // tail takes the splitkv_tc decode regime, plus the MixedIq k_q
    // divergence on MixedIq). All bad rows are collected before
    // failing so one bad row cannot hide whether the rest diverge.
    let is_mixed = eng.backend.is_mixed();
    let has_lora = eng.lora.is_some();
    let tol_0_63 = row0_tol(is_mixed, has_lora);
    let tol_64_71 = row64_tol(is_mixed, has_lora);
    let mut top1_mismatches = 0usize;
    type BadRow = (usize, f32, Top5RowDiff, (i32, f32), (i32, f32));
    let mut bad_rows: Vec<BadRow> = Vec::new();
    let mut max_top5_diff = 0.0f32;
    let mut max_top5_diff_0_63 = 0.0f32;
    let mut max_top5_diff_64_71 = 0.0f32;
    let mut worst_top5_row = 0usize;
    for row in 0..M {
        let diff = top5_row_diff(row, &ti72, &tv72, &exp_ids, &exp_vals);
        if diff.finite_diff > max_top5_diff {
            max_top5_diff = diff.finite_diff;
            worst_top5_row = row;
        }
        if row < 64 {
            max_top5_diff_0_63 = max_top5_diff_0_63.max(diff.finite_diff);
        } else {
            max_top5_diff_64_71 = max_top5_diff_64_71.max(diff.finite_diff);
        }
        if ti72[row * MAX_TOPK] != exp_ids[row * MAX_TOPK] {
            top1_mismatches += 1;
        }
        let tol = if row < 64 { tol_0_63 } else { tol_64_71 };
        if diff.is_bad(tol) {
            bad_rows.push((
                row,
                tol,
                diff,
                (ti72[row * MAX_TOPK], tv72[row * MAX_TOPK]),
                (exp_ids[row * MAX_TOPK], exp_vals[row * MAX_TOPK]),
            ));
        }
    }
    let mut details = String::new();
    for (i, (row, tol, diff, (m_id, m_val), (r_id, r_val))) in
        bad_rows.iter().take(5).enumerate()
    {
        if i > 0 {
            details.push_str("; ");
        }
        let missing = diff
            .missing
            .iter()
            .map(|m| {
                format!(
                    "rank {} id {} M=72_logit {:.6} top1_margin {:.6}",
                    m.rank, m.id, m.logit, m.top1_margin
                )
            })
            .collect::<Vec<_>>()
            .join(", ");
        let non_finite = match diff.non_finite {
            Some(nf) => format!(
                "side={} rank {} id {} value={} ({})",
                nf.side,
                nf.rank,
                nf.id,
                nf.value,
                if nf.value.is_nan() { "NaN" } else { "Inf" }
            ),
            None => "none".to_string(),
        };
        details.push_str(&format!(
            "row {row} (tol {tol:.6}): M=72 top-1=({m_id}, {m_val:.6}) vs \
             64+8 top-1=({r_id}, {r_val:.6}); finite_diff {:.6}; \
             missing_in_ref_top64=[{missing}]; non_finite_logit={non_finite}",
            diff.finite_diff
        ));
    }
    let (missing_rows, non_finite_rows) = (bad_rows.iter().filter(|b| !b.2.missing.is_empty()).count(), bad_rows.iter().filter(|b| b.2.non_finite.is_some()).count());
    let hint = if is_mixed {
        " hint (MixedIq): re-run with GLIMMER_IQ_QE_KQ=1 to isolate \
         SM-dependent k_q reduction-order divergence from a real kernel \
         bug if this failure appears on a different SM count than \
         previously attested"
    } else {
        ""
    };
    ensure!(
        bad_rows.is_empty(),
        "Check B need_lse={need_lse}: {} bad row(s) \
         (missing_in_ref_top64 rows={missing_rows}, non_finite_logit \
         rows={non_finite_rows}, rows 0..63 tol {tol_0_63:.6}, rows \
         64..71 tol {tol_64_71:.6}; top1_mismatches {top1_mismatches}, \
         max finite top-5 diff {max_top5_diff:.6} at row \
         {worst_top5_row}; first up to 5 bad rows: {details}{hint})",
        bad_rows.len()
    );
    let mut max_lse_diff = 0.0f32;
    let mut first_lse_bad: Option<(usize, f32, f32, f32)> = None;
    if need_lse {
        let lse_tol_0_63 = lse0_tol(is_mixed, has_lora);
        let lse_tol_64_71 = lse64_tol(is_mixed, has_lora);
        for row in 0..M {
            let diff = (lse72[row] - exp_lse[row]).abs();
            if diff > max_lse_diff {
                max_lse_diff = diff;
            }
            let tol = if row < 64 { lse_tol_0_63 } else { lse_tol_64_71 };
            if first_lse_bad.is_none() && diff > tol {
                first_lse_bad = Some((row, lse72[row], exp_lse[row], diff));
            }
        }
        ensure!(
            first_lse_bad.is_none(),
            "Check B need_lse={need_lse}: LSE diff exceeds per-row tolerance \
             (rows 0..63: {lse_tol_0_63}, rows 64..71: {lse_tol_64_71}; \
             max diff {max_lse_diff:.6}, first bad row {:?})",
            first_lse_bad
        );
    }
    println!(
        "  Check B need_lse={need_lse}: top-1 agreement {}/{} (max finite per-token top-5 diff across all {M} rows={max_top5_diff:.6} \
         at row {worst_top5_row}; max rows 0..63={max_top5_diff_0_63:.6} (tol {tol_0_63}), max rows 64..71={max_top5_diff_64_71:.6} \
         (tol {tol_64_71}); LSE max diff={max_lse_diff:.6}) [PASS]",
        M - top1_mismatches,
        M
    );
    Ok(())
}

/// Batched-decode parity at `M = 72`, built exactly as
/// `scheduler::decode_plain::step_batched_decode_plain` builds it: one
/// token per sequence, `pos == kv_pos == j` (consecutive — the shape that
/// would trap a `kv_pos`-only prefill detector), `kv_len == kv_pos + 1`,
/// but a distinct `page_off` (flat page-table offset, one global page per
/// sequence) and distinct `swa_slot` per sequence. The batch must take
/// the non-prefill (split-KV decode) path. The detection half of this
/// guarantee is covered without a GPU by
/// `engine::graph::tests::detect_causal_prefill_rejects_decode_plain_shape_at_m72`.
///
/// A single `M = 72` pass is compared against `64 + 8` passes on the
/// *same* pages/slots (the `64` chunk keeps `page_off == j`, the `8`
/// chunk uses `page_off == j - 64` into `pages[64..]` but the absolute
/// `swa_slot == j`; `pos`/`kv_pos`/`kv_len` stay `j`-based in both, and
/// `max_kv_len == 72` in all three calls). Distinct `page_off`/`swa_slot`
/// makes `detect_causal_prefill` reject every sub-batch and
/// `detect_kv_group_size` return 1, so all three take
/// `gqa16_splitkv_tc` -- unlike causal Check B, there is no
/// prefill-vs-decode regime mismatch, hence TOP5_TOL applies to all 72
/// rows. Finite/vocab sanity of the single pass is checked first.
///
/// Gated on capacity: needs 72 SWA slots and 72 free global pages, so it
/// is skipped (loudly) under the default `--max-slots 8`; run
/// `selftest` with `--max-slots 128` to exercise it on GPU.
fn check_batched_decode_m72(eng: &mut GlimmerEngine) -> Result<()> {
    const M: usize = 72;
    if eng.kv.max_swa_slots < M || eng.scratch.max_batch < M || eng.kv.free_pages.len() < M {
        println!(
            "  Batched decode M=72: SKIP (max_swa_slots={}, max_batch={}, free_pages={}; \
             needs >= {M} of each — run selftest with --max-slots 128)",
            eng.kv.max_swa_slots,
            eng.scratch.max_batch,
            eng.kv.free_pages.len()
        );
        return Ok(());
    }
    let pages = eng.kv.alloc_pages(M)?;
    let result = (|| -> Result<()> {
        let toks: Vec<i32> = (0..M).map(|j| (1000 + (j * 7919 % 100_000)) as i32).collect();
        // `page_off` is an offset into the page-table slice passed to the
        // call (the single pass and the 64-chunk pass it at `j`; the
        // 8-chunk pass it at `j - 64` into `pages[64..]`). `swa_slot` is
        // absolute in every call.
        let meta_for = |js: std::ops::Range<i32>, page_off_base: i32| -> Vec<TokenMeta> {
            js.map(|j| TokenMeta {
                pos: j,
                kv_pos: j,
                kv_len: j + 1,
                page_off: j - page_off_base,
                swa_slot: j,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect()
        };
        let (ids72, vals72) =
            eng.forward_step_all_logits(&toks, &meta_for(0..M as i32, 0), &pages, M, false, false)?;
        ensure!(
            ids72.len() == M * MAX_TOPK && vals72.len() == M * MAX_TOPK,
            "Batched decode M=72: single-pass lengths {} ids / {} vals, expected {} each",
            ids72.len(),
            vals72.len(),
            M * MAX_TOPK
        );
        let vocab = eng.cfg().n_vocab;
        ensure!(
            ids72.iter().all(|&id| id >= 0 && (id as usize) < vocab),
            "Batched decode M=72: single-pass top-k id outside vocab {vocab}"
        );
        let (ids64, vals64) =
            eng.forward_step_all_logits(&toks[..64], &meta_for(0..64, 0), &pages[..64], M, false, false)?;
        let (ids8, vals8) =
            eng.forward_step_all_logits(&toks[64..], &meta_for(64..M as i32, 64), &pages[64..], M, false, false)?;
        let mut ids = ids64;
        ids.extend_from_slice(&ids8);
        let mut vals = vals64;
        vals.extend_from_slice(&vals8);
        ensure!(
            ids.len() == M * MAX_TOPK && vals.len() == M * MAX_TOPK,
            "Batched decode M=72: 64+8 lengths {} ids / {} vals, expected {} each",
            ids.len(),
            vals.len(),
            M * MAX_TOPK
        );
        ensure_finite_topk("M=72", &ids72, &vals72, "Batched decode M=72")?;
        ensure_finite_topk("64+8", &ids, &vals, "Batched decode M=72")?;
        let mut top1_mismatches = 0usize;
        let mut bad_rows: Vec<(usize, i32, i32, Top5RowDiff)> = Vec::new();
        let mut max_top5_diff = 0.0f32;
        let mut worst_top5_row = 0usize;
        for row in 0..M {
            let diff = top5_row_diff(row, &ids72, &vals72, &ids, &vals);
            if diff.finite_diff > max_top5_diff {
                max_top5_diff = diff.finite_diff;
                worst_top5_row = row;
            }
            if ids72[row * MAX_TOPK] != ids[row * MAX_TOPK] {
                top1_mismatches += 1;
            }
            if diff.is_bad(TOP5_TOL) {
                bad_rows.push((row, ids72[row * MAX_TOPK], ids[row * MAX_TOPK], diff));
            }
        }
        ensure!(
            bad_rows.is_empty(),
            "Batched decode M=72: {} row(s) with top-5 per-token logit diff > {TOP5_TOL}, \
             a missing_in_ref_top64 token, or a non_finite_logit \
             (first up to 5: {:?}; top1_mismatches {top1_mismatches}, \
             max finite diff across all {M} rows {max_top5_diff:.6} at row {worst_top5_row})",
            bad_rows.len(),
            &bad_rows[..bad_rows.len().min(5)]
        );
        println!(
            "  Batched decode M=72: top-1 agreement {}/{} (max per-token top-5 diff across all {M} rows={max_top5_diff:.6} \
             at row {worst_top5_row}, tol {TOP5_TOL}) [PASS]",
            M - top1_mismatches,
            M
        );
        Ok(())
    })();
    eng.kv.free_page_list(&pages);
    result?;
    println!("  Batched decode M=72 (decode_plain shape, distinct page_off/swa_slot) [PASS]");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rows(primary: &[(i32, f32)], reference: &[(i32, f32)]) -> (Vec<i32>, Vec<f32>, Vec<i32>, Vec<f32>) {
        let fill = |top5: &[(i32, f32)]| -> (Vec<i32>, Vec<f32>) {
            let mut ids = vec![-1; MAX_TOPK];
            let mut vals = vec![-99.0; MAX_TOPK];
            for (k, &(id, v)) in top5.iter().enumerate() {
                ids[k] = id;
                vals[k] = v;
            }
            for (idx, slot) in ids.iter_mut().enumerate().skip(5) {
                *slot = 9000 + idx as i32;
            }
            (ids, vals)
        };
        let ((ids, vals), (exp_ids, exp_vals)) = (fill(primary), fill(reference));
        (ids, vals, exp_ids, exp_vals)
    }

    #[test]
    fn row64_tol_mixed_uses_combined_sum_bound() {
        assert_eq!(row64_tol(true, false), MIXED_CROSS_KERNEL_TOP5_TOL + CROSS_REGIME_TOP5_TOL);
        assert!(row64_tol(true, false) > CROSS_REGIME_TOP5_TOL && row64_tol(true, false) > MIXED_CROSS_KERNEL_TOP5_TOL);
        // Issue #21 row 66: passes the combined bound, fails 1.10 alone.
        assert!(1.1781397 <= row64_tol(true, false) && 1.1781397 > CROSS_REGIME_TOP5_TOL);
        assert_eq!(row64_tol(false, false), CROSS_REGIME_TOP5_TOL);
        assert_eq!(row64_tol(false, true), LORA_CROSS_KERNEL_TOP5_TOL);
        assert!(lse64_tol(true, false) == MIXED_CROSS_KERNEL_TOP5_TOL + CROSS_REGIME_LSE_TOL
            && lse64_tol(false, false) == CROSS_REGIME_LSE_TOL
            && lse64_tol(false, true) == LORA_CROSS_KERNEL_LSE_TOL);
    }

    #[test]
    fn top5_row_diff_distinguishes_present_missing_and_non_finite() {
        let primary = [(10, 10.0), (20, 9.0), (30, 8.0), (40, 7.0), (50, 6.0)];
        let (ids, vals, exp_ids, exp_vals) = make_rows(&primary, &[(10, 9.5), (20, 8.5), (30, 7.5), (40, 6.5), (50, 5.5)]);
        let diff = top5_row_diff(0, &ids, &vals, &exp_ids, &exp_vals);
        assert_eq!(diff.finite_diff, 0.5);
        assert!(diff.missing.is_empty() && diff.non_finite.is_none());
        // Missing rank 4: finite_diff stays finite (present ranks only).
        let (ids, vals, exp_ids, exp_vals) = make_rows(&primary, &[(10, 10.1), (20, 8.9), (30, 8.1), (40, 7.2)]);
        let diff = top5_row_diff(0, &ids, &vals, &exp_ids, &exp_vals);
        assert_eq!(diff.missing.len(), 1);
        assert_eq!(diff.missing[0], MissingTop5 { rank: 4, id: 50, logit: 6.0, top1_margin: 4.0 });
        assert!(diff.finite_diff.is_finite() && diff.non_finite.is_none());
        // Real NaN in the M=72 logit: non_finite, not missing.
        let (ids, vals, exp_ids, exp_vals) = make_rows(&[(10, 10.0), (20, f32::NAN), (30, 8.0), (40, 7.0), (50, 6.0)], &primary);
        let diff = top5_row_diff(0, &ids, &vals, &exp_ids, &exp_vals);
        assert!(diff.non_finite.is_some_and(|nf| nf.side == "M=72" && nf.rank == 1 && nf.value.is_nan()));
        assert!(diff.missing.is_empty() && diff.finite_diff.is_finite());
        // Real Inf in the 64+8 logit: non_finite, not missing.
        let (ids, vals, exp_ids, exp_vals) = make_rows(&primary, &[(10, f32::INFINITY), (20, 9.0), (30, 8.0), (40, 7.0), (50, 6.0)]);
        let diff = top5_row_diff(0, &ids, &vals, &exp_ids, &exp_vals);
        assert!(diff.non_finite.is_some_and(|nf| nf.side == "64+8" && nf.rank == 0 && nf.value.is_infinite() && !nf.value.is_nan()));
        assert!(diff.missing.is_empty() && diff.finite_diff.is_finite());
    }
}
