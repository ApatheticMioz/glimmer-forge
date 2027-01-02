//! Batched Exact ZE / Hybrid DFlash-2 speculative stepping with cross-stream
//! `grow_together` tree competition and optional asymmetric prefill piggybacking.

use super::decode_plain::step_batched_decode_plain;
use super::json_rows::GuardedTreeRows;
use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::prefill::{
    ensure_seq_pages, finish_prefill_seq, prefill_boundary_cap, sample_with_guard,
    save_prefill_checkpoint, PrefillBoundary,
};
use super::spec_kblk::{choose_batched_k_blk_with_cap, spec_wave_chunk_for};
use super::spec_mixed::{flush_all_hidraft_pending, pack_tap_rows, prepare_hidraft_ctx, try_suffix_for_limit};
use super::state::{ActiveSeq, ServerMetrics, StreamEvent};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{build_ze_tree, verify_ze_tree, DraftTree};
use crate::spec_grow::{
    batch_max_m_for, canonical_pad_m_cap, choose_grow_k_draft_for, dummy_token_meta,
    fill_bucket_free_slots, grow_tail_lambda_for, grow_together, suffix_cap_for,
    DraftGrowthCursor, truncate_tree_to,
};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

struct SpecWaveProf {
    steps: u64,
    committed: u64,
    draft_ms: f64,
    hd_ms: f64,
    plan_ms: f64,
    verify_ms: f64,
    commit_ms: f64,
    host_ms: f64,
    m_sum: u64,
    m_hist: [u64; 17], // bucket m/8 capped at 16
}

impl SpecWaveProf {
    const fn new() -> Self {
        Self {
            steps: 0,
            committed: 0,
            draft_ms: 0.0,
            hd_ms: 0.0,
            plan_ms: 0.0,
            verify_ms: 0.0,
            commit_ms: 0.0,
            host_ms: 0.0,
            m_sum: 0,
            m_hist: [0; 17],
        }
    }

    fn record(
        &mut self,
        n_spec: usize,
        k_blk: usize,
        total_m: usize,
        committed: usize,
        hd_ms: f64,
        draft_ms: f64,
        plan_ms: f64,
        verify_ms: f64,
        commit_ms: f64,
        total_ms: f64,
    ) {
        self.steps += 1;
        self.committed += committed as u64;
        self.hd_ms += hd_ms;
        self.draft_ms += draft_ms;
        self.plan_ms += plan_ms;
        self.verify_ms += verify_ms;
        self.commit_ms += commit_ms;
        self.host_ms += (total_ms - hd_ms - draft_ms - verify_ms).max(0.0);
        self.m_sum += total_m as u64;
        self.m_hist[(total_m / 8).min(16)] += 1;
        if self.steps.is_multiple_of(100) {
            let s = self.steps as f64;
            let tot = self.hd_ms + self.draft_ms + self.plan_ms + self.verify_ms + self.commit_ms;
            let agg = if tot > 0.0 { (self.committed as f64) * 1000.0 / tot } else { 0.0 };
            let hist: Vec<String> = self
                .m_hist
                .iter()
                .enumerate()
                .filter(|&(_, &c)| c > 0)
                .map(|(b, &c)| format!("{}:{}", b * 8, c))
                .collect();
            eprintln!(
                "PROF_WAVE steps={} n_spec={} k_blk={} avg_m={:.1} acc_step={:.2} eff_tps={:.1} hd={:.2}ms draft={:.2}ms plan={:.2}ms verify={:.2}ms commit={:.2}ms host={:.2}ms hist=[{}]",
                self.steps,
                n_spec,
                k_blk,
                self.m_sum as f64 / s,
                self.committed as f64 / s,
                agg,
                self.hd_ms / s,
                self.draft_ms / s,
                self.plan_ms / s,
                self.verify_ms / s,
                self.commit_ms / s,
                self.host_ms / s,
                hist.join(","),
            );
            *self = Self::new();
        }
    }
}

/// Mean per-stream EMA below which a wide batched wave falls back to plain
/// decode (A/B-proven threshold; no env override).
const BATCH_MIN_EMA: f32 = 1.35;

fn spec_wave_prof_enabled() -> bool {
    static EN: OnceLock<bool> = OnceLock::new();
    *EN.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some())
}

fn spec_wave_prof() -> &'static Mutex<SpecWaveProf> {
    static P: OnceLock<Mutex<SpecWaveProf>> = OnceLock::new();
    P.get_or_init(|| Mutex::new(SpecWaveProf::new()))
}

/// Split decodable sequences into spec-eligible and plain-only indices.
/// Sequences at the reasoning limit (`rem == 0`), mid forced
/// close-header (`reasoning_force_active`), or with an effective draft
/// budget < 2 (`reasoning_remaining() == Some(1)` or one `max_tokens`
/// left) go plain: a draft block has a 2-node minimum and
/// `draft_block_batch_with_beg` rejects `block_len < 2`. Every other
/// sequence speculates with its node budget clamped to its budget, so
/// peers with budget >= 2 keep speculating in the same wave.
pub(super) fn partition_spec_plain(
    active: &[ActiveSeq],
    max_ctx: usize,
) -> (Vec<usize>, Vec<usize>) {
    let mut spec_idx = Vec::with_capacity(active.len());
    let mut plain_idx = Vec::with_capacity(active.len());
    for (i, s) in active.iter().enumerate() {
        if !s.prefill_done {
            continue;
        }
        if !s.reasoning_force_active()
            && !s.spec_budget_too_small()
            && s.dflash_slot.is_some()
            && s.df_taps_seeded >= 1
            && s.pos.saturating_add(17) < max_ctx
        {
            spec_idx.push(i);
        } else {
            plain_idx.push(i);
        }
    }
    (spec_idx, plain_idx)
}

pub(super) fn step_batched_spec(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    let (spec_idx, plain_idx) = partition_spec_plain(active, metrics.max_ctx);
    let decoding_count = spec_idx.len() + plain_idx.len();
    // Aligned with the 2..=32 dispatch gates in `scheduler/mod.rs` and
    // `spec_mixed.rs`; batched speculation for 33..=64 sequences is untested.
    if decoding_count > 32 || spec_idx.is_empty() {
        flush_all_hidraft_pending(eng, Some(df), active, true)?;
        let dec_all: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
        if dec_all.is_empty() {
            return Ok(());
        }
        return step_batched_decode_plain(eng, Some(df), rkv, active, &dec_all, tok, eos, eot, eom, metrics, df.max_slots);
    }
    let mut plain_cursor = 0usize;
    for chunk in spec_idx.chunks(spec_wave_chunk_for(eng.backend.is_mixed())) {
        let max_verify_m = batch_max_m_for(eng.backend.is_mixed(), chunk.len());
        let chunk_max_pos = chunk.iter().map(|&i| active[i].pos).max().unwrap_or(0);
        let remaining_plain = plain_idx.len().saturating_sub(plain_cursor);
        let k_blk = choose_batched_k_blk_with_cap(eng.backend.is_mixed(), chunk.len(), remaining_plain, chunk_max_pos, df.max_m, max_verify_m);
        let k_for_take = if k_blk == 0 { 4 } else { k_blk };
        let take = remaining_plain.min(max_verify_m.saturating_sub(chunk.len() * k_for_take));
        let piggy = &plain_idx[plain_cursor..plain_cursor + take];
        step_batched_spec_wave(eng, df, rkv, active, chunk, piggy, None, tok, eos, eot, eom, metrics)?;
        plain_cursor += take;
    }
    if plain_cursor < plain_idx.len() {
        let leftover = &plain_idx[plain_cursor..];
        step_batched_decode_plain(eng, Some(df), rkv, active, leftover, tok, eos, eot, eom, metrics, df.max_slots)?;
    }
    Ok(())
}

pub(super) fn step_batched_spec_wave(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    spec_idx: &[usize],
    plain_idx: &[usize],
    piggy_pf: Option<usize>,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    // Defence in depth for direct callers (`mod.rs` piggyback waves
    // build `dec_spec` with only the `reasoning_force_active` check):
    // demote any sequence with effective draft budget < 2 to this
    // wave's plain rows instead of speculating. `partition_spec_plain`
    // already does this for `step_batched_spec`, so this is a no-op
    // there. Peers with budget >= 2 keep the wave's `k_blk`.
    let mut spec_idx = spec_idx.to_vec();
    let mut plain_idx = plain_idx.to_vec();
    let mut demoted: Vec<usize> = Vec::new();
    spec_idx.retain(|&i| {
        if active[i].reasoning_force_active() || active[i].spec_budget_too_small() {
            demoted.push(i);
            false
        } else {
            true
        }
    });
    plain_idx.extend(demoted);
    let n_spec = spec_idx.len();
    let n_plain = plain_idx.len();
    if n_spec == 0 {
        if n_plain == 0 {
            return Ok(());
        }
        flush_all_hidraft_pending(eng, Some(df), active, true)?;
        return step_batched_decode_plain(eng, Some(df), rkv, active, &plain_idx, tok, eos, eot, eom, metrics, df.max_slots);
    }
    let prof_wave = spec_wave_prof_enabled();
    let t_wave0 = if prof_wave { Some(Instant::now()) } else { None };
    let max_verify_m = batch_max_m_for(eng.backend.is_mixed(), n_spec);

    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    let avg_ema = spec_idx.iter().map(|&i| active[i].df_ema as f32).sum::<f32>() / n_spec as f32;
    let low_ema_fallback = piggy_pf.is_none()
        && n_spec >= 8
        && spec_idx.iter().all(|&i| active[i].decode_steps >= 4 && active[i].suffix.is_none())
        && avg_ema < BATCH_MIN_EMA;
    if low_ema_fallback {
        flush_all_hidraft_pending(eng, Some(df), active, true)?;
        let mut wave_idx = spec_idx.clone();
        wave_idx.extend_from_slice(&plain_idx);
        return step_batched_decode_plain(eng, Some(df), rkv, active, &wave_idx, tok, eos, eot, eom, metrics, df.max_slots);
    }
    // MixedIq/Ora joins Q4TC on grow_together: every Ora kind has a
    // valid M=33..64 persistent/warpsplit path (IQ3 persistent, split
    // persistent, other warpsplit; RM4 declines M>32), so the MixedIq
    // M=64 K=8 wave is safe at the same batch_max_m_for(true, n>=5) cap.
    let use_grow = piggy_pf.is_some() || (!use_ze && n_spec >= 2);
    let max_spec_pos = spec_idx.iter().map(|&i| active[i].pos).max().unwrap_or(0);

    let k_blk = if use_grow {
        choose_grow_k_draft_for(n_spec, df.max_m, max_verify_m)
    } else {
        choose_batched_k_blk_with_cap(eng.backend.is_mixed(), n_spec, n_plain, max_spec_pos, df.max_m, max_verify_m)
    };
    // Choosers return 0 or >= 4; < 2 is an invariant guard so
    // `draft_block_batch_with_beg` is never called with block_len < 2.
    if k_blk < 2 {
        let mut wave_idx = spec_idx.clone();
        wave_idx.extend_from_slice(&plain_idx);
        return step_batched_decode_plain(eng, Some(df), rkv, active, &wave_idx, tok, eos, eot, eom, metrics, df.max_slots);
    }

    // Reserve minimum prefill rows when piggybacking an asymmetric prefill chunk.
    let mut pf_rem = 0usize;
    let mut pf_boundary: Option<PrefillBoundary> = None;
    let mut pf_min = 0usize;
    if let Some(pidx) = piggy_pf {
        let seq = &mut active[pidx];
        pf_rem = seq.prompt_len.saturating_sub(seq.pos);
        if pf_rem > 0 {
            ensure_seq_pages(eng, rkv, seq, pf_rem.min(64) + 1, metrics.max_ctx)?;
            let pb = prefill_boundary_cap(seq, pf_rem.min(64), eot);
            if pb.save_turn_ckpt_now {
                save_prefill_checkpoint(eng, Some(df), rkv, seq, true, false, false);
            }
            let raw_min = if n_spec + n_plain >= 4 { 12 } else { 16 };
            pf_min = raw_min.min(pf_rem).min(pb.cap);
            pf_boundary = Some(pb);
        }
    }
    let spec_budget = max_verify_m.saturating_sub(n_plain + pf_min);

    let mut suf_drafts: Vec<Option<Vec<u32>>> = Vec::with_capacity(n_spec);
    let mut used_suf: Vec<bool> = Vec::with_capacity(n_spec);
    let mut seq_max_nodes: Vec<usize> = Vec::with_capacity(n_spec);
    let mut anchors = Vec::with_capacity(n_spec);
    let mut pos0s = Vec::with_capacity(n_spec);
    let mut dslots = Vec::with_capacity(n_spec);
    let mut ctx_lens = Vec::with_capacity(n_spec);
    let mut ctx_begs = Vec::with_capacity(n_spec);

    let mut hd_ms = 0.0f64;
    for &si in &spec_idx {
        let seq = &mut active[si];
        let rem_ctx = metrics.max_ctx.saturating_sub(seq.pos + 1);
        // Demoted above, so every remaining spec sequence has budget
        // >= 2; use the shared helper instead of masking with `.max(1)`.
        let rem_tok = seq.remaining_output_budget();
        let reasoning_rem = seq.reasoning_remaining();
        let base_cap = if use_grow {
            // Fair for `n_spec >= 5` (see `suffix_cap_for`): a suffix hit may
            // reserve at most `((max_verify_m / n_spec) + 3)` rows, capped
            // at 8 for `M <= 48` (8 at `M=40, N=8`) and 12 for `M >= 64`
            // (12 at `M=96, N=8`), not the legacy 14, so it cannot starve
            // the other streams. Legacy tiers are kept for `n_spec <= 4`.
            let suf_cap = suffix_cap_for(n_spec, max_verify_m);
            if seq.suffix.is_some() {
                suf_cap
            } else if seq.pos >= 32768 {
                12.min(max_verify_m)
            } else {
                k_blk.min(16)
            }
        } else {
            k_blk
        };
        // Never emit more than the reasoning tokens left: a `rem`-node
        // tree emits at most `rem` tokens (accepted + bonus). The
        // grow cursors and the non-grow truncation below honour this.
        let max_nodes = super::state::clamp_node_budget(base_cap.min(rem_ctx).min(rem_tok), reasoning_rem);
        seq_max_nodes.push(max_nodes);
        ensure_seq_pages(eng, rkv, seq, max_nodes + 1, metrics.max_ctx)?;
        let suf_hit = if use_grow {
            try_suffix_for_limit(seq, max_nodes, k_blk)
        } else {
            seq.suffix.as_mut().and_then(|sf| {
                sf.try_draft(&seq.history, seq.anchor, max_nodes.saturating_sub(1))
            })
        };
        if suf_hit.is_some() {
            suf_drafts.push(suf_hit);
            used_suf.push(true);
        } else {
            suf_drafts.push(None);
            used_suf.push(false);
            let hd_room = if use_grow { max_nodes.min(16) } else { max_nodes.max(1).min(k_blk) };
            let t_hd0 = if prof_wave { Some(Instant::now()) } else { None };
            let (df_pos0, df_ctx_len, df_ctx_beg) = prepare_hidraft_ctx(eng, df, seq, hd_room)?;
            if let Some(t0) = t_hd0 {
                hd_ms += t0.elapsed().as_secs_f64() * 1000.0;
            }
            anchors.push(seq.anchor);
            pos0s.push(df_pos0);
            dslots.push(seq.dflash_slot.unwrap());
            ctx_lens.push(df_ctx_len);
            ctx_begs.push(df_ctx_beg);
        }
    }
    for &pi in &plain_idx {
        ensure_seq_pages(eng, rkv, &mut active[pi], 2, metrics.max_ctx)?;
    }

    let t_dr0 = if prof_wave { Some(Instant::now()) } else { None };
    let lattices = if !anchors.is_empty() {
        df.draft_block_batch_with_beg(eng, &anchors, &pos0s, &dslots, &ctx_lens, &ctx_begs, k_blk)?
    } else {
        Vec::new()
    };
    let draft_ms = t_dr0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);

    // Build per-sequence trees (cross-stream grow_together or fixed k_blk).
    let t_pl0 = if prof_wave { Some(Instant::now()) } else { None };
    let mut used_planner: Vec<bool> = Vec::with_capacity(n_spec);
    let mut trees: Vec<DraftTree> = Vec::with_capacity(n_spec);
    let mut df_cursor = 0usize;
    if use_grow {
        let mut cursors: Vec<DraftGrowthCursor> = Vec::with_capacity(n_spec);
        for (k, &si) in spec_idx.iter().enumerate() {
            let seq = &mut active[si];
            if let Some(d) = suf_drafts[k].take() {
                used_planner.push(false);
                cursors.push(DraftGrowthCursor::from_suffix_linear(seq.anchor, &d, seq_max_nodes[k]));
            } else {
                let lat = &lattices[df_cursor];
                df_cursor += 1;
                let df_max = seq_max_nodes[k].clamp(1, k_blk.min(16));
                if use_ze {
                    used_planner.push(false);
                    let zt = build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, k_blk, seq.pos);
                    cursors.push(DraftGrowthCursor::from_ze_tree(zt, df_max));
                } else {
                    used_planner.push(true);
                    // Grow path uses the same tuned floors as the
                    // single-stream path (Q4TC `[0.01, 0.10, 0.24]` /
                    // long `[0.01, 0.08, 0.25]`, MixedIq `[0.01, 0.14,
                    // 0.32]`, GLIMMER_Q4TC_FLOORS override included).
                    // df_max <= 16, so only the 8-node gate can fire;
                    // worth <= 0.01 is negligible either way. The
                    // non-grow path below keeps `[0.0; 3]` because its
                    // `tokens.len() == k_blk` check falls back to ZE.
                    let (pt, worths) = seq.planner.build_tree_with_worths(
                        seq.anchor, lat, &seq.params, df_max,
                        super::spec_single::planner_tree_floors_for(eng.backend.is_mixed(), max_spec_pos),
                        &seq.history,
                        crate::spec::draft_min_joint_p(),
                    );
                    cursors.push(DraftGrowthCursor::from_planner_tree(pt, worths, df_max));
                }
            }
        }
        let used = grow_together(&mut cursors, spec_budget, grow_tail_lambda_for(n_spec));
        if piggy_pf.is_none() {
            fill_bucket_free_slots(&mut cursors, spec_budget, n_plain, used);
        }
        trees.extend(cursors.into_iter().map(DraftGrowthCursor::finish));
    } else {
        for (k, &si) in spec_idx.iter().enumerate() {
            let seq = &mut active[si];
            let tree = if let Some(d) = suf_drafts[k].take() {
                used_planner.push(false);
                DraftTree::from_linear(seq.anchor, &d)
            } else {
                let lat = &lattices[df_cursor];
                df_cursor += 1;
                if use_ze {
                    used_planner.push(false);
                    build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, seq_max_nodes[k], seq.pos)
                } else {
                    let planned = seq.planner.build_tree(seq.anchor, lat, &seq.params, seq_max_nodes[k], [0.0, 0.0, 0.0], &seq.history);
                    if planned.tokens.len() == seq_max_nodes[k] {
                        used_planner.push(true);
                        planned
                    } else {
                        used_planner.push(false);
                        build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, seq_max_nodes[k], seq.pos)
                    }
                }
            };
            // Tree builders enforce a 2-node minimum and the suffix
            // draft above was already length-capped; enforce the
            // per-sequence node budget explicitly (no-op when the
            // builder already stayed within it).
            trees.push(truncate_tree_to(tree, seq_max_nodes[k]));
        }
    }

    let plan_ms = t_pl0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
    let mut all_toks: Vec<i32> = Vec::with_capacity(max_verify_m);
    let mut all_meta: Vec<TokenMeta> = Vec::with_capacity(max_verify_m);
    let mut flat_ptbl: Vec<i32> = Vec::new();
    let mut tree_offs = Vec::with_capacity(n_spec);
    let mut page_offs = Vec::with_capacity(n_spec);
    let mut plain_offs = Vec::with_capacity(n_plain);
    let mut max_kv = 0usize;

    for (k, &si) in spec_idx.iter().enumerate() {
        let seq = &active[si];
        let tree = &trees[k];
        let n_nodes = tree.tokens.len();
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        page_offs.push(p_off);
        tree_offs.push(all_toks.len());
        for j in 0..n_nodes {
            all_toks.push(tree.tokens[j] as i32);
            all_meta.push(TokenMeta {
                pos: (seq.pos + tree.depths[j]) as i32,
                kv_pos: (seq.pos + j) as i32,
                kv_len: (seq.pos + n_nodes) as i32,
                page_off: p_off,
                swa_slot: seq.swa_slot as i32,
                tree_base_kv: seq.pos as i32,
                tree_mask: tree.masks[j],
            });
        }
        max_kv = max_kv.max(seq.pos + n_nodes);
    }

    for &pi in &plain_idx {
        let seq = &active[pi];
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        plain_offs.push(all_toks.len());
        all_toks.push(seq.anchor as i32);
        all_meta.push(TokenMeta {
            pos: seq.pos as i32,
            kv_pos: seq.pos as i32,
            kv_len: (seq.pos + 1) as i32,
            page_off: p_off,
            swa_slot: seq.swa_slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        });
        max_kv = max_kv.max(seq.pos + 1);
    }

    // Append all remaining budget to piggybacked causal prefill rows.
    let mut pf_off = 0usize;
    let mut pf_take = 0usize;
    if let (Some(pidx), Some(pb)) = (piggy_pf, pf_boundary) {
        let avail = max_verify_m.saturating_sub(all_toks.len());
        pf_take = avail.min(64).min(pf_rem).min(pb.cap);
        if pf_take > 0 {
            let seq = &active[pidx];
            let p_off = flat_ptbl.len() as i32;
            flat_ptbl.extend_from_slice(&seq.page_tbl);
            pf_off = all_toks.len();
            for j in 0..pf_take {
                let abs_p = seq.pos + j;
                all_toks.push(seq.prompt_tokens[abs_p] as i32);
                all_meta.push(TokenMeta {
                    pos: abs_p as i32,
                    kv_pos: abs_p as i32,
                    kv_len: (abs_p + 1) as i32,
                    page_off: p_off,
                    swa_slot: seq.swa_slot as i32,
                    tree_base_kv: -1,
                    tree_mask: 0,
                });
            }
            max_kv = max_kv.max(seq.pos + pf_take);
        }
    }

    // Pad variable-size grow_together / piggyback waves to the canonical shapes.
    let total_m = if use_grow { canonical_pad_m_cap(all_toks.len(), max_verify_m) } else { all_toks.len() };
    while all_toks.len() < total_m {
        all_toks.push(0);
        all_meta.push(dummy_token_meta());
    }

    let need_lse = spec_idx
        .iter()
        .chain(plain_idx.iter())
        .chain(piggy_pf.iter())
        .any(|&idx| active[idx].logprobs_top_n.is_some());
    let t_vf0 = if prof_wave { Some(Instant::now()) } else { None };
    let (ti, tv) = eng.forward_step_ex_with_lse(&all_toks, &all_meta, &flat_ptbl, max_kv, total_m, true, true, need_lse)?;
    let verify_ms = t_vf0.map(|t| t.elapsed().as_secs_f64() * 1000.0).unwrap_or(0.0);
    // `forward_step_ex_with_lse` already synced `eng.stream`; flush deferred HiDraft D2H copies
    // here (before `inject_taps_deferred` reuses `hd_cap_host`) with zero extra stream sync.
    flush_all_hidraft_pending(eng, Some(df), active, false)?;

    let t_cm0 = if prof_wave { Some(Instant::now()) } else { None };
    let mut wave_committed = 0usize;

    let tap_row_bytes = 33280 * 2;
    let mut pack_cursor = 0usize;
    let mut all_tap_pos: Vec<i32> = Vec::with_capacity(total_m);
    let mut all_tap_slots: Vec<i32> = Vec::with_capacity(total_m);
    let mut hd_pending: Vec<(usize, usize, usize)> = Vec::new();
    let mut hd_pending_k: Vec<bool> = vec![false; n_spec];

    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let ti_seq = &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let tv_seq = &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let mut guarded = None;
        if seq.json_guard.enabled {
            let mut fallback = |node: usize, mask: &llguidance::toktrie::SimpleVob| eng.masked_topk_row(off + node, mask, MAX_TOPK);
            match GuardedTreeRows::new(&trees[k], ti_seq, tv_seq, MAX_TOPK, &seq.json_guard, Some(&mut fallback), Some(metrics)) {
                Ok(g) => guarded = Some(g),
                Err(e) => {
                    let _ = seq.tx.send(StreamEvent::Error(format!("grammar error: {}", e)));
                    seq.errored = true;
                    seq.stopped_by_emit = true;
                    seq.anchor = eos;
                    continue;
                }
            }
        }
        let lse_seq = if need_lse { &eng.last_topk_lse[off..off + n_nodes] } else { &[][..] };
        let (row_ids, row_vals) = guarded.as_ref().map_or((ti_seq, tv_seq), |g| (&g.ids[..], &g.vals[..]));
        let (path, accepted, bonus) = if used_planner[k] {
            seq.planner.verify_tree(&trees[k], row_ids, row_vals, MAX_TOPK, &seq.params)
        } else {
            verify_ze_tree(&trees[k], row_ids, row_vals, MAX_TOPK, seq.pos + 1, &seq.params)
        };
        if let Some(g) = &guarded {
            if let Err(e) = g.check(&path) {
                let _ = seq.tx.send(StreamEvent::Error(format!("grammar error: {}", e)));
                seq.errored = true;
                seq.stopped_by_emit = true;
                seq.anchor = eos;
                continue;
            }
        }
        let n_keep = path.len();
        let is_contig = path.iter().enumerate().all(|(j, &p)| j == p);
        let tap_base = unsafe { (eng.scratch.taps_buf.ptr as *mut u8).add(off * tap_row_bytes) as *mut std::ffi::c_void };
        if !is_contig {
            let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            df.path_dev.copy_from_host_async(bytemuck::cast_slice(&path_i32), eng.stream.raw)?;
            unsafe {
                glimmer_compact_tree(
                    eng.kv.swa_pool.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                    tap_base, df.path_dev.as_ptr(),
                    n_keep as i32, seq.pos as i32, seq.swa_slot as i32, page_offs[k],
                    eng.kv.n_swa_layers as i32, eng.kv.n_global_layers as i32,
                    eng.kv.swa_q4(), eng.stream.raw,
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
                    seq.swa_slot as i32, off as i32, seq.pos as i32, n_keep as i32, eng.stream.raw,
                );
            }
        }
        let dslot = seq.dflash_slot.unwrap() as i32;
        let staged = seq.hidraft_enabled && seq.hidraft_staged_len > 0;
        let base = if staged { seq.hidraft_staged_len } else { seq.pos };
        let row_start = pack_cursor;
        pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, off, n_keep, tap_row_bytes)?;
        pack_cursor += n_keep;
        for j in 0..n_keep {
            all_tap_pos.push((base + j) as i32);
            all_tap_slots.push(dslot);
        }
        if staged {
            seq.hidraft_staged_len += n_keep;
        }
        if seq.hidraft_enabled {
            hd_pending.push((si, row_start, n_keep));
            hd_pending_k[k] = true;
        }
        seq.df_taps_seeded += n_keep;
        // Every row packed above reaches the shared inject below, which
        // writes the ring: `inject_taps_deferred` passes `write_ring ==
        // true` and `inject_taps` always writes `df.ring_k`/`df.ring_v`.
        seq.df_ring_seeded += n_keep;

        seq.history.push(seq.anchor);
        let mut stopped = false;
        // As in `spec_single`: the node budget was clamped to `rem`, so
        // hitting the limit mid-commit is unreachable in practice.
        // Suppress further emissions instead of erroring; `bonus`
        // stays the unfed anchor for the next plain/forced step.
        let mut reasoning_exhausted = false;
        let want_seq_lp = seq.logprobs_top_n.is_some();
        for (acc_i, &t) in accepted.iter().enumerate() {
            if seq.spec_reasoning_boundary_reached() {
                reasoning_exhausted = true;
                break;
            }
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if want_seq_lp {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: lse_seq[node_idx],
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
        // Mid-burst EOS: `pos` advances by the full verified `n_keep`
        // (KV and ring rows were populated for all of them), while
        // `history` stopped at the stopping token, so `pos >
        // history.len()` by design. Do not repair the parity here;
        // `admission::should_cache_finish_prefix` skips radix caching
        // on this mismatch rather than snapshotting a SWA/DFlash ring
        // containing post-EOS speculative tokens.
        seq.pos += n_keep;
        seq.decode_steps += 1;
        wave_committed += n_keep;
        seq.spec_proposed += n_nodes as u64;
        seq.spec_accepted += n_keep as u64;
        seq.spec_steps += 1;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        if let Some(ref mut sf) = seq.suffix {
            if used_suf[k] {
                sf.on_verify(accepted.len(), bonus);
            }
        }
        if !used_suf[k] {
            seq.gov.record(n_keep);
            if seq.gov.skip_remaining > 0 {
                seq.gov.skip_remaining -= 1;
            }
        }
        seq.df_ema = seq.gov.ema_committed;
        if !stopped && !reasoning_exhausted && seq.spec_reasoning_boundary_reached() {
            reasoning_exhausted = true;
        }
        if reasoning_exhausted {
            seq.anchor = bonus;
        } else if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if want_seq_lp {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: lse_seq[last_node],
                    emitted_logit: guarded.as_ref().and_then(|g| g.emitted_logit(last_node, bonus)),
                })
            } else {
                None
            };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr, false);
        } else {
            seq.anchor = eos;
        }
    }

    for (k, &pi) in plain_idx.iter().enumerate() {
        let off = plain_offs[k];
        let seq = &mut active[pi];
        if let Some(dslot) = seq.dflash_slot {
            pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, off, 1, tap_row_bytes)?;
            pack_cursor += 1;
            all_tap_pos.push(seq.pos as i32);
            all_tap_slots.push(dslot as i32);
            seq.df_taps_seeded += 1;
            // Same shared inject as the spec path above: ring is written.
            seq.df_ring_seeded += 1;
        }
        let row_ids = &ti[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let row_vals = &tv[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        // Sample before advancing `history`/`pos`/`decode_steps` so an
        // errored seq leaves no phantom advance; `seq.pos + 1` keeps the
        // RNG seed position identical to the post-increment value.
        let (nxt, emitted_logit, forced) = if let Some(forced_id) = seq.take_forced_reasoning_token() {
            (forced_id, None, true)
        } else {
            match sample_with_guard(row_ids, row_vals, &seq.params, seq.pos + 1, &mut seq.json_guard, &mut *eng, plain_offs[k], metrics) {
                Ok((id, logit)) => (id, logit, false),
                Err(e) => {
                    let _ = seq.tx.send(StreamEvent::Error(format!("grammar error: {}", e)));
                    seq.errored = true;
                    seq.stopped_by_emit = true;
                    seq.anchor = eos;
                    continue;
                }
            }
        };
        seq.history.push(seq.anchor);
        seq.pos += 1;
        seq.decode_steps += 1;
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if seq.logprobs_top_n.is_some() && !forced {
            Some(LogitRow { ids: row_ids, vals: row_vals, row_lse: eng.last_topk_lse[off], emitted_logit })
        } else {
            None
        };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr, forced);
    }

    // Pack piggybacked prefill tail-ring taps BEFORE advancing seq.pos.
    if let (Some(pidx), true) = (piggy_pf, pf_take > 0) {
        let seq = &mut active[pidx];
        if let Some(dslot) = seq.dflash_slot {
            // Tail-ring rows form a suffix (`abs_p + DF_RING_CAP >= prompt_len`
            // is monotone in j): pack them with one coalesced D2D instead of
            // one per row. The shared inject below writes the ring.
            let first_tail = seq.prompt_len.saturating_sub(DF_RING_CAP).saturating_sub(seq.pos);
            if first_tail < pf_take {
                pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, pf_off + first_tail, pf_take - first_tail, tap_row_bytes)?;
                let seed_ring_start = seq.df_taps_seeded == 0;
                for (n, j) in (first_tail..pf_take).enumerate() {
                    let abs_p = seq.pos + j;
                    all_tap_pos.push(abs_p as i32);
                    all_tap_slots.push(dslot as i32);
                    if n == 0 && seed_ring_start {
                        seq.df_ring_start = abs_p;
                    }
                    seq.df_taps_seeded += 1;
                    seq.df_ring_seeded += 1;
                }
            }
        }
    }

    if !all_tap_pos.is_empty() {
        if !hd_pending.is_empty() {
            df.inject_taps_deferred(eng.scratch.taps_buf.ptr, &all_tap_pos, &all_tap_slots, true, eng.stream.raw)?;
            for &(si, row_start, n_keep) in &hd_pending {
                active[si].hidraft_pending_off = row_start * HD_TOK_Q8_BYTES;
                active[si].hidraft_pending_bytes = n_keep * HD_TOK_Q8_BYTES;
            }
            for (k, &si) in spec_idx.iter().enumerate() {
                if !hd_pending_k[k] {
                    active[si].hidraft_pending_off = 0;
                    active[si].hidraft_pending_bytes = 0;
                }
            }
        } else {
            df.inject_taps(eng.scratch.taps_buf.ptr, &all_tap_pos, &all_tap_slots, eng.stream.raw)?;
        }
    }

    if let (Some(pidx), Some(pb), true) = (piggy_pf, pf_boundary, pf_take > 0) {
        let seq = &mut active[pidx];
        seq.pos += pf_take;
        if seq.return_progress {
            let _ = seq.tx.send(StreamEvent::PromptProgress {
                total: seq.prompt_len,
                cache: seq.cached_len,
                processed: seq.pos,
                time_ms: seq.prefill_start.elapsed().as_millis() as u64,
            });
        }
        let is_last = seq.pos == seq.prompt_len;
        if pb.is_boundary && pf_take == pb.cap && !is_last {
            save_prefill_checkpoint(eng, Some(df), rkv, seq, pb.is_turn_ckpt, pb.is_system_end, pb.is_thin_ckpt);
        }
        if is_last {
            let last_row = pf_off + pf_take - 1;
            let row_ids = &ti[last_row * MAX_TOPK..(last_row + 1) * MAX_TOPK];
            let row_vals = &tv[last_row * MAX_TOPK..(last_row + 1) * MAX_TOPK];
            let lse_val = if seq.logprobs_top_n.is_some() { Some(eng.last_topk_lse[last_row]) } else { None };
            if let Err(e) = finish_prefill_seq(eng, Some(df), rkv, seq, row_ids, row_vals, lse_val, last_row, tok, eos, eot, eom, metrics) {
                let _ = seq.tx.send(StreamEvent::Error(format!("grammar error: {}", e)));
                seq.errored = true;
                seq.stopped_by_emit = true;
                seq.anchor = eos;
            }
        }
    }
    if let (Some(t0), Some(tc0)) = (t_wave0, t_cm0) {
        let commit_ms = tc0.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        spec_wave_prof().lock().unwrap().record(
            n_spec, k_blk, total_m, wave_committed, hd_ms, draft_ms, plan_ms, verify_ms, commit_ms, total_ms,
        );
    }
    Ok(())
}
