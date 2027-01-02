//! Single-sequence Exact ZE DFlash-2 speculative stepping.

use super::json_rows::GuardedTreeRows;
use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::prefill::{ensure_seq_pages, sample_with_guard};
use super::state::{flush_hidraft_pending, ActiveSeq, ServerMetrics};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{build_ze_tree, verify_ze_tree, DraftTree};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::atomic::Ordering;

pub(super) fn warmup_draft_graphs(eng: &mut GlimmerEngine, drafter: &DFlash2Drafter, rkv: &mut RadixKvManager) {
    // Pre-capture hottest canonical tree-verify graphs (M=8,12,16,24,32 @ 256, 1024 & 16384;
    // M=40,48,56,64 @ 16384 only) so short/med/long requests hit peak decode with zero
    // WDDM stalls and minimal short-ctx splits! The >=16K graph bucket covers every
    // long-context decode: M=12 at >=128K (fast12; also M=8/16/24/32 for 16K..128K trees
    // and batched waves) plus the M=40..64 batched-wave shapes at kv=16384.
    if let Ok(wp) = rkv.alloc_pages(&mut eng.kv, 1) {
        for &wm in &[8usize, 12, 16, 24, 32] {
            let wtoks = vec![1i32; wm];
            let wmeta: Vec<TokenMeta> = (0..wm)
                .map(|j| TokenMeta {
                    pos: j as i32,
                    kv_pos: j as i32,
                    kv_len: wm as i32,
                    page_off: 0,
                    swa_slot: 0,
                    tree_base_kv: 0,
                    tree_mask: (1u64 << (j + 1)) - 1,
                })
                .collect();
            let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 256, wm, true, true);
            let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 1024, wm, true, true);
            let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 16384, wm, true, true);
        }
        // Batched-wave shapes (M=40/48/56/64) only need the >=16K bucket:
        // capturing them at 256/1024 would triple warmup cost for no new
        // graph (the kv bucket, not the shape alone, keys the cache).
        for &wm in &[40usize, 48, 56, 64] {
            let wtoks = vec![1i32; wm];
            let wmeta: Vec<TokenMeta> = (0..wm)
                .map(|j| TokenMeta {
                    pos: j as i32,
                    kv_pos: j as i32,
                    kv_len: wm as i32,
                    page_off: 0,
                    swa_slot: 0,
                    tree_base_kv: 0,
                    // `1u64 << 64` would overflow at wm=64; the all-ones mask
                    // is the correct limit for the last row.
                    tree_mask: if j + 1 >= 64 { u64::MAX } else { (1u64 << (j + 1)) - 1 },
                })
                .collect();
            let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 16384, wm, true, true);
        }
        for &dk in &[4usize, 8, 12, 16] {
            let _ = drafter.draft_block(eng, 1, 16, 0, 16, dk);
        }
        if let Err(e) = eng.kv.reset_hidraft_q_slot(0, eng.stream.raw) {
            tracing::warn!("reset_hidraft_q_slot failed for warmup slot 0: {}", e);
        }
        rkv.release_pages(&mut eng.kv, &wp);
    }
}

/// Cached `GLIMMER_Q4TC_FLOORS` override (`"f1,f2,f3"`, each finite in
/// `0.0..=1.0`). Applied to Q4TC only, at every position, so paired GPU
/// A/B runs can sweep the 16/24-node gates without a rebuild; unset or
/// malformed values fall back to the baked defaults.
fn q4tc_floors_env() -> Option<[f32; 3]> {
    static V: std::sync::OnceLock<Option<[f32; 3]>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let s = std::env::var("GLIMMER_Q4TC_FLOORS").ok()?;
        let mut parts = s.split(',');
        let mut out = [0.0f32; 3];
        for slot in out.iter_mut() {
            *slot = parts.next()?.trim().parse().ok()?;
            if !slot.is_finite() || !(0.0..=1.0).contains(slot) {
                return None;
            }
        }
        if parts.next().is_some() {
            return None;
        }
        Some(out)
    })
}

/// Growth floors for `HybridDraftPlanner::build_tree` (per-size worth
/// thresholds for growing the hybrid tree through 8/16/24/32 nodes).
/// Q4TC short/mid uses `[0.01, 0.10, 0.24]` — the 16/24-node gates are
/// loosened vs the earlier `[0.14, 0.32]` so code chains grow past 16/24
/// nodes on weaker marginal branches instead of pruning at the first
/// soft branch; the 8-node gate is unchanged. MixedIq keeps the eager
/// `[0.01, 0.14, 0.32]` floors (its M=24/32 verify is slower than Q4TC's,
/// so the steeper 16/24 gates protect long-ctx step latency).
pub(super) fn planner_tree_floors(is_mixed: bool) -> [f32; 3] {
    if !is_mixed {
        if let Some(f) = q4tc_floors_env() {
            return f;
        }
        [0.01, 0.10, 0.24]
    } else {
        [0.01, 0.14, 0.32]
    }
}

/// Position-aware variant of `planner_tree_floors`. At `pos >= 131_072` Q4TC
/// uses the long-context floors `[0.01, 0.08, 0.25]` so growth past the first
/// 8 nodes stays productive; short-context Q4TC keeps the tuned floors above
/// and MixedIq keeps `[0.01, 0.14, 0.32]` at every position. A
/// `GLIMMER_Q4TC_FLOORS` override replaces both Q4TC tiers.
pub(super) fn planner_tree_floors_for(is_mixed: bool, pos: usize) -> [f32; 3] {
    if !is_mixed {
        if let Some(f) = q4tc_floors_env() {
            return f;
        }
        if pos >= 131_072 {
            return [0.01, 0.08, 0.25];
        }
    }
    planner_tree_floors(is_mixed)
}

/// Long-context (`pos >= 131_072`) Q4TC verify cap: M=8 stays on the
/// zero-spill 1-launch TILE=64 fast8 kernel (single-seq shared-KV,
/// `M <= 8`). The default is 8 so 480K/900K decode actually runs fast8;
/// `GLIMMER_LONG_CTX_CAP=12` restores the fast12 width for A/B.
const LONG_CTX_Q4TC_MAX_N: usize = 8;
/// Long-context (`pos >= 131_072`) Q4TC draft-block cap matching the
/// M=8 verify cap. The runtime value comes from `long_ctx_q4tc_cap()`;
/// this const is the baked default asserted by tests.
/// `#[allow(dead_code)]`: only referenced by tests in non-test builds.
#[allow(dead_code)]
const LONG_CTX_Q4TC_DRAFT_K: usize = 8;

/// Runtime long-context Q4TC cap (`GLIMMER_LONG_CTX_CAP=8|12`, cached).
/// Unset, malformed, or any other value falls back to the baked `8`, so
/// paired GPU A/B runs can reproduce the fast12 regime (via `=12`)
/// without a rebuild. MixedIq's own 12-node long-ctx cap does not use
/// this knob.
fn long_ctx_q4tc_cap() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        match std::env::var("GLIMMER_LONG_CTX_CAP").ok().as_deref() {
            Some("8") => 8,
            Some("12") => 12,
            _ => LONG_CTX_Q4TC_MAX_N,
        }
    })
}

/// Longest linear suffix draft attempted by single-seq speculation; the
/// verify emission is at most `SINGLE_SUFFIX_MAX_DRAFT + 1` bursts (draft +
/// bonus token). Shared with `state::SPEC_MAX_BURST`.
pub(super) const SINGLE_SUFFIX_MAX_DRAFT: usize = 63;
const SINGLE_SUFFIX_MED_DRAFT: usize = 31;
const SINGLE_SUFFIX_SHORT_DRAFT: usize = 15;

/// Base maximum tree size for single-stream speculative verify.
/// Both backends: 32 below 64K, 24 in [64K, 128K), and 12 at/above 128K
/// for MixedIq. For Q4TC the 128K+ cap is `GLIMMER_LONG_CTX_CAP`
/// (default `LONG_CTX_Q4TC_MAX_N` = 8, the fast8 kernel; `=12` selects
/// fast12 for A/B) so 480K/900K verify stays on the zero-spill
/// 1-launch TILE=64 fast8 kernel.
pub(super) fn single_spec_base_max_n(is_mixed: bool, pos: usize) -> usize {
    if pos < 65536 {
        32
    } else if pos < 131072 {
        24
    } else if is_mixed {
        12
    } else {
        long_ctx_q4tc_cap()
    }
}

/// Verify width (`logit_rows` / `M`) for a single-seq tree: the real node
/// count, padded with `dummy_token_meta()` rows to the next size in
/// `{8, 12, 16, 24, 32}` when `n_nodes` is not already in
/// `{1, 8, 12, 16, 24, 32}` and does not exceed the shared 32-node
/// limit. Sizes above the limit (e.g. large
/// suffix trees) are returned unchanged.
///
/// Non-canonical `M` values miss every pre-captured CUDA Graph in
/// `engine::graph` (`is_canonical_m`) and run eager; padding makes the
/// first such step capture a graph that every later step of that size
/// reuses. Padding is kernel-neutral, not just graph-neutral: in
/// `detect_kv_group_size` (`engine/kv_groups.rs`) real rows form uniform
/// chunks and dummy rows form uniform sentinel chunks, so the detected
/// group size is the largest of `{16, 12, 8, 4, 2}` dividing both
/// `n_nodes` and `pad_m` — identical to the unpadded detection for every
/// `n_nodes` except `13`/`15`, where it improves from `1` to `-2`
/// (variable-group SWA shared-KV instead of per-row). Dummy rows are
/// strict no-ops in every KV store and attention kernel, so the extra
/// rows add no KV writes. Callers must still slice top-k / LSE results
/// back to the real `0..n_nodes` rows.
pub(super) fn single_verify_pad_m(n_nodes: usize, _is_mixed: bool) -> usize {
    if n_nodes == 0 || matches!(n_nodes, 1 | 8 | 12 | 16 | 24 | 32) {
        return n_nodes;
    }
    if n_nodes > 32 {
        return n_nodes;
    }
    [8usize, 12, 16, 24, 32]
        .into_iter()
        .find(|&pad_m| pad_m >= n_nodes)
        .unwrap_or(n_nodes)
}

/// Adaptive draft block length `K ∈ {4, 8, 12, 16}` keyed on EMA accepted
/// tokens, context length, backend, and remaining token/context budget.
/// There is no K=4 starvation cliff: EMA alone never drops Q4TC below 12
/// below 131K, never below 8 at/above 131K, and never drops MixedIq below 8.
/// Only the remaining token/context budget can quantize `K` down to 4/8.
///
/// Q4TC below 131072: K=16 when `ema_committed >= 2.0`, else 12.
/// Q4TC at/above 131072: capped at `long_ctx_q4tc_cap()` (default 8,
/// `GLIMMER_LONG_CTX_CAP=12` for the fast12 A/B); the EMA tier (K=12 when
/// `ema_committed >= 1.8`, else the K=8 floor) is then clamped to that
/// cap, so EMA alone never drops K below 8.
/// MixedIq: cap 12 at `pos >= 65536`, 16 below; EMA tiers floor at 8
/// (`< 3.5` -> 8, `< 4.5` -> 12, else 16).
pub(super) fn adaptive_draft_k(
    ema_committed: f64,
    pos: usize,
    is_mixed: bool,
    rem_tokens: usize,
    rem_ctx: usize,
) -> usize {
    let (base_cap, ema_k) = if is_mixed {
        let cap = if pos >= 65_536 { 12 } else { 16 };
        let k = if ema_committed < 3.5 {
            8
        } else if ema_committed < 4.5 {
            12
        } else {
            16
        };
        (cap, k)
    } else if pos >= 131_072 {
        // Cap is `long_ctx_q4tc_cap()` (8 default, 12 via env); the 12
        // tier clamps to it, preserving the >= 8 starvation floor (only
        // the rem budget below can go lower).
        let k = if ema_committed >= 1.8 { 12 } else { 8 };
        (long_ctx_q4tc_cap(), k)
    } else {
        (16, if ema_committed >= 2.0 { 16 } else { 12 })
    };
    let rem_cap = rem_tokens.min(rem_ctx);
    let raw = ema_k.min(base_cap).min(rem_cap);
    if raw >= 16 {
        16
    } else if raw >= 12 {
        12
    } else if raw >= 8 {
        8
    } else {
        4
    }
}

pub(super) fn step_single_spec(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    // Plain M=1 decode when the reasoning limit is exactly reached
    // (`rem == 0`), the forced close-header queue is in progress, or
    // the effective draft budget is < 2 (`reasoning_remaining() ==
    // Some(1)` or one `max_tokens` left): a draft block has a 2-node
    // minimum and `draft_block_batch_with_beg` rejects `block_len < 2`
    // (the `B=1 block_len=1` HTTP 500 via `draft_block_with_beg`).
    // For budget >= 2 speculation stays active and the budgets below
    // are clamped to it so a step never overshoots a hard cap.
    if seq.reasoning_force_active() || seq.spec_budget_too_small() {
        return super::decode_plain::step_batched_decode_plain(
            eng,
            Some(df),
            rkv,
            std::slice::from_mut(seq),
            &[0],
            tok,
            eos,
            eot,
            eom,
            metrics,
            df.max_slots,
        );
    }
    let dslot = seq.dflash_slot.unwrap();
    // Reasoning tokens left (`None` once the reasoning phase is over).
    // `reasoning_force_active` above guarantees this is `None` or `> 0`.
    let reasoning_rem = seq.reasoning_remaining();
    let rem_ctx = metrics.max_ctx.saturating_sub(seq.pos);
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prof = *PROF.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some());
    let step_pos = seq.pos;
    let mut prof_draft_ms = 0.0f64;
    let mut prof_plan_ms = 0.0f64;
    let mut prof_tree_n = 0usize;
    let mut prof_max_n = 0usize;
    let mut used_suffix = false;
    let tree_opt: Option<DraftTree> = if seq.df_taps_seeded == 0 {
        None
    } else if let Some(ref mut sf) = seq.suffix {
        // Try the longest draft that fits the context, the output cap,
        // and — in reasoning — `rem` (a `want`-token draft is a
        // `want + 1` node tree, so `want` is clamped to `rem - 1`).
        // Budget < 2 already returned plain above; the clamp below is
        // defence in depth so no suffix draft fits at `rem <= 1`.
        let mut found: Option<DraftTree> = None;
        for want in [SINGLE_SUFFIX_MAX_DRAFT, SINGLE_SUFFIX_MED_DRAFT, SINGLE_SUFFIX_SHORT_DRAFT] {
            if want > super::state::clamp_draft_len(want, reasoning_rem) {
                continue;
            }
            if rem_ctx <= want + 1 {
                continue;
            }
            if want != SINGLE_SUFFIX_SHORT_DRAFT
                && seq.gen_tokens.len().saturating_add(want) >= seq.max_tokens
            {
                continue;
            }
            if let Some(d) = sf.try_draft(&seq.history, seq.anchor, want) {
                used_suffix = true;
                found = Some(DraftTree::from_linear(seq.anchor, &d));
                break;
            }
        }
        found
    } else {
        None
    };

    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    let tree_opt = if tree_opt.is_some() {
        tree_opt
    } else if seq.df_taps_seeded >= 1 && seq.gov.should_speculate() && rem_ctx > 32 && seq.remaining_output_budget() >= 2 {
        // Budget < 2 returned plain above (the tree builders enforce a
        // 2-node minimum, which would overshoot a single remaining
        // token); this re-check keeps `draft_k` from ever being < 2.
        // For budget >= 2 the node budgets below are clamped to it.
        let rem_tokens = seq.remaining_output_budget();
        let draft_k = adaptive_draft_k(
            seq.gov.ema_committed, seq.pos, eng.backend.is_mixed(), rem_tokens, rem_ctx,
        )
        .min(rem_tokens);
        // HiDraft only once the native ring can no longer hold the full
        // history: below `DF_RING_CAP - 128` the ring already holds it with
        // zero scoring/H2D overhead.
        let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= DF_RING_CAP - 128 {
            if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + draft_k > DF_RING_CAP - 32 {
                flush_hidraft_pending(eng, df, seq, true)?;
                let hd_base: &[u8] = seq.hidraft_base.as_deref().map(|v| v.as_slice()).unwrap_or(&[]);
                let st = df.hidraft_score_and_stage(
                    eng, seq.swa_slot, dslot, &seq.page_tbl, seq.pos,
                    hd_base, &seq.hidraft_tail, &mut seq.hidraft_planned_pages, &mut seq.hidraft_far_staged,
                )?;
                if st > 0 {
                    seq.hidraft_staged_len = st;
                }
            }
            if seq.hidraft_staged_len > 0 {
                (seq.hidraft_staged_len, seq.hidraft_staged_len, 0)
            } else {
                (seq.pos, seq.pos, seq.df_ring_start)
            }
        } else {
            (seq.pos, seq.pos, seq.df_ring_start)
        };
        let t_d = std::time::Instant::now();
        let lat = df.draft_block_with_beg(eng, seq.anchor, df_pos0, dslot, df_ctx_len, df_ctx_beg, draft_k)?;
        if prof { prof_draft_ms = t_d.elapsed().as_secs_f64() * 1000.0; }
        // `draft_block_batch_with_beg` already synced `eng.stream` -> flush any prior deferred HiDraft capture with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        let t_p = std::time::Instant::now();
        let tree_cand = if use_ze {
            build_ze_tree(seq.anchor, &lat, seq.pos + 1, &seq.params, draft_k, seq.pos)
        } else {
            // Dynamic 8/16/24/32 hybrid tree. `planner_tree_floors_for`
            // uses the long-context Q4TC floors at pos >= 131072 so all
            // `single_spec_base_max_n` slots stay productive; MixedIq uses
            // the eager [0.01, 0.14, 0.32] floors at every position.
            let base_max_n = single_spec_base_max_n(eng.backend.is_mixed(), seq.pos);
            let max_n = base_max_n.min(rem_tokens).min(rem_ctx);
            prof_max_n = max_n;
            seq.planner.build_tree(seq.anchor, &lat, &seq.params, max_n, planner_tree_floors_for(eng.backend.is_mixed(), seq.pos), &seq.history)
        };
        if prof {
            prof_plan_ms = t_p.elapsed().as_secs_f64() * 1000.0;
            prof_tree_n = tree_cand.tokens.len();
        }
        Some(tree_cand)
    } else {
        None
    };

    if let Some(tree) = tree_opt {
        let n_nodes = tree.tokens.len();
        // `ensure_seq_pages` and the `kv_len` below stay on the real
        // `n_nodes`: dummy rows write no KV and need no pages.
        ensure_seq_pages(eng, rkv, seq, n_nodes + 1, metrics.max_ctx)?;
        let mut toks_i32: Vec<i32> = tree.tokens.iter().map(|&x| x as i32).collect();
        let mut meta: Vec<TokenMeta> = (0..n_nodes)
            .map(|j| TokenMeta {
                pos: (seq.pos + tree.depths[j]) as i32,
                kv_pos: (seq.pos + j) as i32,
                kv_len: (seq.pos + n_nodes) as i32,
                page_off: 0,
                swa_slot: seq.swa_slot as i32,
                tree_base_kv: seq.pos as i32,
                tree_mask: tree.masks[j],
            })
            .collect();
        // Pad non-canonical tree sizes to a graph-capturable width with
        // strict no-op dummy rows (`single_verify_pad_m`); `pad_m` is
        // only the `M`/`logit_rows` argument, never the KV length.
        let pad_m = single_verify_pad_m(n_nodes, eng.backend.is_mixed());
        if pad_m > n_nodes {
            toks_i32.resize(pad_m, 0);
            meta.resize(pad_m, crate::spec_grow::dummy_token_meta());
        }

        let need_lse = seq.logprobs_top_n.is_some();
        let t_v = std::time::Instant::now();
        let (ti, tv) = eng.forward_step_ex_with_lse(
            &toks_i32, &meta, &seq.page_tbl, seq.pos + n_nodes, pad_m, true, true, need_lse,
        )?;
        // Only rows `0..n_nodes` are real tree rows; dummy rows
        // `n_nodes..pad_m` must never be read as top-k / LSE results.
        let ti = &ti[..n_nodes * MAX_TOPK];
        let tv = &tv[..n_nodes * MAX_TOPK];
        let prof_verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
        // `forward_step_ex` already synced `eng.stream` -> flush any deferred HiDraft capture (e.g. suffix burst path) with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        let guarded = if seq.json_guard.enabled {
            let mut fallback = |node: usize, mask: &llguidance::toktrie::SimpleVob| eng.masked_topk_row(node, mask, MAX_TOPK);
            Some(GuardedTreeRows::new(&tree, ti, tv, MAX_TOPK, &seq.json_guard, Some(&mut fallback), Some(metrics))?)
        } else {
            None
        };
        let (row_ids, row_vals) = guarded.as_ref().map_or((ti, tv), |g| (&g.ids[..], &g.vals[..]));
        let (path, accepted, bonus) = if use_ze {
            verify_ze_tree(&tree, row_ids, row_vals, MAX_TOPK, seq.pos + 1, &seq.params)
        } else {
            seq.planner.verify_tree(&tree, row_ids, row_vals, MAX_TOPK, &seq.params)
        };
        if let Some(g) = &guarded {
            g.check(&path)?;
        }
        let n_keep = path.len();

        let is_contig = path.iter().enumerate().all(|(i, &p)| i == p);
        if !is_contig {
            let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            df.path_dev.copy_from_host_async(bytemuck::cast_slice(&path_i32), eng.stream.raw)?;
            unsafe {
                glimmer_compact_tree(
                    eng.kv.swa_pool.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.taps_buf.ptr, df.path_dev.as_ptr(),
                    n_keep as i32, seq.pos as i32, seq.swa_slot as i32, 0,
                    eng.kv.n_swa_layers as i32, eng.kv.n_global_layers as i32,
                    eng.kv.swa_q4(),
                    eng.stream.raw,
                );
            }
        }
        if seq.hidraft_enabled {
            unsafe {
                glimmer_hidraft_commit_q_path(
                    eng.kv.hidraft_q_tmp.ptr,
                    if is_contig { std::ptr::null() } else { df.path_dev.as_ptr() },
                    eng.kv.hidraft_q_ring.ptr,
                    eng.kv.hidraft_q_pos.as_mut_ptr(),
                    seq.swa_slot as i32,
                    0,
                    seq.pos as i32,
                    n_keep as i32,
                    eng.stream.raw,
                );
            }
        }

        let slots = vec![dslot as i32; n_keep];
        let t_i = std::time::Instant::now();
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            let syn_pos: Vec<i32> = (0..n_keep).map(|i| (seq.hidraft_staged_len + i) as i32).collect();
            if n_keep <= df.max_m {
                seq.hidraft_pending_off = 0;
                seq.hidraft_pending_bytes = df.inject_taps_deferred(
                    eng.scratch.taps_buf.ptr,
                    &syn_pos,
                    &slots,
                    true,
                    eng.stream.raw,
                )?;
            } else {
                df.inject_taps_ex(
                    eng.scratch.taps_buf.ptr,
                    &syn_pos,
                    &slots,
                    Some(&mut seq.hidraft_tail),
                    true,
                    eng.stream.raw,
                )?;
            }
            seq.hidraft_staged_len += n_keep;
        } else {
            let positions: Vec<i32> = (0..n_keep).map(|i| (seq.pos + i) as i32).collect();
            df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
        }
        let prof_inject_ms = t_i.elapsed().as_secs_f64() * 1000.0;
        seq.df_taps_seeded += n_keep;
        // Every branch above writes the ring: `inject_taps_deferred` /
        // `inject_taps_ex` pass `write_ring == true`, and `inject_taps`
        // always writes `df.ring_k`/`df.ring_v`.
        seq.df_ring_seeded += n_keep;
        if prof {
            eprintln!(
                "PROF_STEP pos={} tree={} maxn={} accept={} draft_ms={:.3} plan_ms={:.3} verify_ms={:.3} inject_ms={:.3}",
                step_pos, prof_tree_n, prof_max_n, n_keep, prof_draft_ms, prof_plan_ms, prof_verify_ms, prof_inject_ms
            );
        }

        seq.history.push(seq.anchor);
        // LSE entries exist only for the `pad_m` verified rows; restrict
        // to the real `0..n_nodes` prefix (path indices are real nodes).
        let real_lse: &[f32] = if need_lse { &eng.last_topk_lse[..n_nodes] } else { &[] };
        let mut stopped = false;
        // Defence in depth: the node budget was clamped to `rem`, so
        // reaching the limit here is unreachable in practice. If it
        // ever happens, suppress further emissions (never overshoot)
        // and leave `bonus` as the unfed anchor: the next plain step
        // feeds it once, then emits the forced close.
        let mut reasoning_exhausted = false;
        for (acc_i, &t) in accepted.iter().enumerate() {
            if seq.spec_reasoning_boundary_reached() {
                reasoning_exhausted = true;
                break;
            }
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if need_lse {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: real_lse[node_idx],
                    emitted_logit: guarded.as_ref().and_then(|g| g.emitted_logit(node_idx, t)),
                })
            } else {
                None
            };
            if emit_seq_token_isolated(seq, tok, t, eos, eot, eom, lr, false) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
        seq.decode_steps += 1;
        seq.spec_proposed += n_nodes as u64;
        seq.spec_accepted += n_keep as u64;
        seq.spec_steps += 1;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);

        if let Some(ref mut sf) = seq.suffix {
            if used_suffix { sf.on_verify(accepted.len(), bonus); }
        }
        if !used_suffix { seq.gov.record(n_keep); }
        seq.df_ema = seq.gov.ema_committed;

        if !stopped && !reasoning_exhausted && seq.spec_reasoning_boundary_reached() {
            reasoning_exhausted = true;
        }
        if reasoning_exhausted {
            seq.anchor = bonus;
        } else if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if need_lse {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: real_lse[last_node],
                    emitted_logit: guarded.as_ref().and_then(|g| g.emitted_logit(last_node, bonus)),
                })
            } else {
                None
            };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr, false);
        } else {
            seq.anchor = eos;
        }
    } else {
        // Plain M=1 step (also seeds first tap for a dynamically promoted dflash_slot!)
        ensure_seq_pages(eng, rkv, seq, 2, metrics.max_ctx)?;
        let meta = [TokenMeta {
            pos: seq.pos as i32, kv_pos: seq.pos as i32, kv_len: (seq.pos + 1) as i32,
            page_off: 0, swa_slot: seq.swa_slot as i32, tree_base_kv: -1, tree_mask: 0,
        }];
        let need_lse = seq.logprobs_top_n.is_some();
        let (ti, tv) = eng.forward_step_ex_with_lse(&[seq.anchor as i32], &meta, &seq.page_tbl, seq.pos + 1, 1, true, true, need_lse)?;
        // `forward_step_ex` already synced `eng.stream` -> flush any prior deferred HiDraft capture with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            seq.hidraft_pending_off = 0;
            seq.hidraft_pending_bytes = df.inject_taps_deferred(
                eng.scratch.taps_buf.ptr,
                &[seq.hidraft_staged_len as i32],
                &[dslot as i32],
                true,
                eng.stream.raw,
            )?;
            seq.hidraft_staged_len += 1;
        } else if seq.hidraft_enabled {
            seq.hidraft_pending_off = 0;
            seq.hidraft_pending_bytes = df.inject_taps_deferred(
                eng.scratch.taps_buf.ptr,
                &[seq.pos as i32],
                &[dslot as i32],
                true,
                eng.stream.raw,
            )?;
        } else {
            df.inject_taps(eng.scratch.taps_buf.ptr, &[seq.pos as i32], &[dslot as i32], eng.stream.raw)?;
            eng.stream.sync()?;
        }
        seq.df_taps_seeded += 1;
        // Every branch above writes the ring (see the spec path above).
        seq.df_ring_seeded += 1;
        seq.history.push(seq.anchor);
        seq.pos += 1;
        seq.decode_steps += 1;
        let (nxt, emitted_logit, forced) = if let Some(forced_id) = seq.take_forced_reasoning_token() {
            (forced_id, None, true)
        } else {
            let (id, logit) = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &mut seq.json_guard, &mut *eng, 0, metrics)?;
            (id, logit, false)
        };
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if need_lse && !forced {
            Some(LogitRow { ids: ti.as_slice(), vals: tv.as_slice(), row_lse: eng.last_topk_lse[0], emitted_logit })
        } else {
            None
        };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr, forced);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        adaptive_draft_k, planner_tree_floors, planner_tree_floors_for, single_spec_base_max_n,
        single_verify_pad_m, LONG_CTX_Q4TC_DRAFT_K, LONG_CTX_Q4TC_MAX_N,
    };
    use crate::ffi::TokenMeta;
    use crate::spec_grow::dummy_token_meta;

    #[test]
    fn adaptive_draft_k_scales_with_ema_and_context() {
        // Q4TC below 131072: no K=4 starvation cliff; 12 below EMA 2.0, 16 at/above.
        assert_eq!(adaptive_draft_k(0.0, 100, false, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(1.8, 100, false, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(1.99, 100, false, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(2.0, 100, false, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(2.8, 100, false, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(5.5, 100, false, 128, 1024), 16);
        // Boundary: still short-context rules at 131071.
        assert_eq!(adaptive_draft_k(1.5, 131_071, false, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(2.4, 131_071, false, 128, 1024), 16);
        // MixedIq: floor 8, cap 16 below 64K, 12 at >= 64K.
        assert_eq!(adaptive_draft_k(0.0, 100, true, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(3.4, 100, true, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(3.5, 100, true, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(4.5, 100, true, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(7.0, 32_767, true, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(7.0, 32_768, true, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(7.0, 65_535, true, 128, 1024), 16);
        assert_eq!(adaptive_draft_k(7.0, 65_536, true, 128, 1024), 12);
        // Remaining budget (only) clamps down to nearest {4, 8, 12, 16}.
        assert_eq!(adaptive_draft_k(7.0, 100, false, 10, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 5, 1024), 4);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 2, 1024), 4);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 128, 10), 8);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 128, 5), 4);
    }

    #[test]
    fn adaptive_draft_k_long_ctx_caps_and_floor() {
        // Default caps: verify and draft-K both at 8 (fast8);
        // GLIMMER_LONG_CTX_CAP=12 reproduces the fast12 regime.
        assert_eq!(LONG_CTX_Q4TC_MAX_N, 8);
        assert_eq!(LONG_CTX_Q4TC_DRAFT_K, 8);
        // At/above 131072 Q4TC (default cap 8): every EMA tier clamps
        // to 8, so 480K/900K runs fast8; only the remaining budget
        // can quantize K below 8.
        assert_eq!(adaptive_draft_k(0.0, 131_072, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(1.79, 480_000, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(1.8, 480_000, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 900_000, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 480_000, false, 10, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 480_000, false, 5, 1024), 4);
    }

    #[test]
    fn planner_tree_floors_tuned_per_backend() {
        // Q4TC 16/24-node gates loosened for code chains; MixedIq keeps
        // the eager 0.14/0.32 gates. (Assumes no GLIMMER_Q4TC_FLOORS.)
        assert_eq!(planner_tree_floors(false), [0.01, 0.10, 0.24]);
        assert_eq!(planner_tree_floors(true), [0.01, 0.14, 0.32]);
    }

    #[test]
    fn planner_tree_floors_for_long_ctx_q4tc() {
        assert_eq!(planner_tree_floors_for(true, 0), [0.01, 0.14, 0.32]);
        assert_eq!(planner_tree_floors_for(true, 480_000), [0.01, 0.14, 0.32]);
        assert_eq!(planner_tree_floors_for(false, 0), [0.01, 0.10, 0.24]);
        assert_eq!(planner_tree_floors_for(false, 131_071), [0.01, 0.10, 0.24]);
        assert_eq!(planner_tree_floors_for(false, 131_072), [0.01, 0.08, 0.25]);
        assert_eq!(planner_tree_floors_for(false, 480_000), [0.01, 0.08, 0.25]);
        assert_eq!(planner_tree_floors_for(false, 900_000), [0.01, 0.08, 0.25]);
    }

    #[test]
    fn single_spec_base_max_n_boundaries() {
        // MixedIq: 32 below 64K, 24 in [64K, 128K), 12 at/above 128K.
        assert_eq!(single_spec_base_max_n(true, 0), 32);
        assert_eq!(single_spec_base_max_n(true, 65_535), 32);
        assert_eq!(single_spec_base_max_n(true, 65_536), 24);
        assert_eq!(single_spec_base_max_n(true, 131_071), 24);
        assert_eq!(single_spec_base_max_n(true, 131_072), 12);
        assert_eq!(single_spec_base_max_n(true, 480_000), 12);
        // Q4TC short/mid boundaries (cap-independent).
        assert_eq!(single_spec_base_max_n(false, 0), 32);
        assert_eq!(single_spec_base_max_n(false, 65535), 32);
        assert_eq!(single_spec_base_max_n(false, 65536), 24);
        assert_eq!(single_spec_base_max_n(false, 131071), 24);
        // Q4TC long-context: fast8 default cap at every >= 131072
        // position (GLIMMER_LONG_CTX_CAP=12 is the fast12 A/B).
        assert_eq!(single_spec_base_max_n(false, 131_072), LONG_CTX_Q4TC_MAX_N);
        assert_eq!(single_spec_base_max_n(false, 480_000), LONG_CTX_Q4TC_MAX_N);
        assert_eq!(single_spec_base_max_n(false, 900_000), LONG_CTX_Q4TC_MAX_N);
    }

    #[test]
    fn single_verify_pad_m_pads_non_canonical_sizes() {
        // Q4TC (limit 32): canonical sizes stay, others pad to the next
        // size in {8, 12, 16, 24, 32}; above the limit, unchanged.
        assert_eq!(single_verify_pad_m(0, false), 0);
        assert_eq!(single_verify_pad_m(1, false), 1);
        for n in 2..=7 {
            assert_eq!(single_verify_pad_m(n, false), 8, "n={n}");
        }
        assert_eq!(single_verify_pad_m(8, false), 8);
        for n in 9..=11 {
            assert_eq!(single_verify_pad_m(n, false), 12, "n={n}");
        }
        assert_eq!(single_verify_pad_m(12, false), 12);
        for n in 13..=15 {
            assert_eq!(single_verify_pad_m(n, false), 16, "n={n}");
        }
        assert_eq!(single_verify_pad_m(16, false), 16);
        for n in 17..=23 {
            assert_eq!(single_verify_pad_m(n, false), 24, "n={n}");
        }
        assert_eq!(single_verify_pad_m(24, false), 24);
        for n in 25..=31 {
            assert_eq!(single_verify_pad_m(n, false), 32, "n={n}");
        }
        assert_eq!(single_verify_pad_m(32, false), 32);
        assert_eq!(single_verify_pad_m(33, false), 33);
        assert_eq!(single_verify_pad_m(64, false), 64);
        // MixedIq now shares the 32-node pad limit.
        assert_eq!(single_verify_pad_m(1, true), 1);
        for n in 2..=7 {
            assert_eq!(single_verify_pad_m(n, true), 8, "n={n}");
        }
        assert_eq!(single_verify_pad_m(8, true), 8);
        for n in 9..=11 {
            assert_eq!(single_verify_pad_m(n, true), 12, "n={n}");
        }
        for n in 13..=15 {
            assert_eq!(single_verify_pad_m(n, true), 16, "n={n}");
        }
        assert_eq!(single_verify_pad_m(16, true), 16);
        for n in 17..=23 {
            assert_eq!(single_verify_pad_m(n, true), 24, "n={n}");
        }
        assert_eq!(single_verify_pad_m(24, true), 24);
        for n in 25..=31 {
            assert_eq!(single_verify_pad_m(n, true), 32, "n={n}");
        }
        assert_eq!(single_verify_pad_m(32, true), 32);
        assert_eq!(single_verify_pad_m(33, true), 33);
    }

    #[test]
    fn dummy_padding_preserves_detect_kv_group_size() {
        // Real single-seq rows all share one page_off / swa_slot with
        // tree_base_kv >= 0, exactly as built in `step_single_spec`.
        let real_meta = |n: usize| -> Vec<TokenMeta> {
            (0..n)
                .map(|j| TokenMeta {
                    pos: (100 + j) as i32,
                    kv_pos: (100 + j) as i32,
                    kv_len: (100 + n) as i32,
                    page_off: 0,
                    swa_slot: 7,
                    tree_base_kv: 100,
                    tree_mask: 1,
                })
                .collect()
        };
        for n in 1..=32usize {
            let pad_m = single_verify_pad_m(n, false);
            let mut padded = real_meta(n);
            padded.resize(pad_m, dummy_token_meta());
            let before = crate::engine::detect_kv_group_size(&real_meta(n));
            let after = crate::engine::detect_kv_group_size(&padded);
            if (2..=16).contains(&n) {
                // Single-seq batches padded to {8, 12, 16} preserve full-batch
                // shared-KV routing (`kv_group_size == pad_m`), keeping fast12 /
                // swa_shared_m2_12 / 48k ROW_CAP=16 active.
                assert_eq!(before, n as i32, "n={n}");
                assert_eq!(after, pad_m as i32, "n={n} pad_m={pad_m}");
            } else {
                assert_eq!(after, before, "n={n} pad_m={pad_m}");
            }
        }
    }
}
