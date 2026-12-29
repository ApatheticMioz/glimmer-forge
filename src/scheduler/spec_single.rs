//! Single-sequence Exact ZE DFlash-2 speculative stepping.

use super::json_rows::GuardedTreeRows;
use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::prefill::{ensure_seq_pages, sample_with_guard};
use super::state::{flush_hidraft_pending, ActiveSeq, ServerMetrics};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_LOCAL_TOKENS, HD_PAGE};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{build_ze_tree, verify_ze_tree, DraftTree};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::atomic::Ordering;

pub(super) fn warmup_draft_graphs(eng: &mut GlimmerEngine, drafter: &DFlash2Drafter, rkv: &mut RadixKvManager) {
    // Pre-capture hottest canonical tree-verify graphs (M=8,16,24,32 @ 256 & 1024 + M=16 @ 16384)
    // so short/med/long requests hit peak decode with zero WDDM stalls and minimal short-ctx splits!
    if let Ok(wp) = rkv.alloc_pages(&mut eng.kv, 1) {
        for &wm in &[8usize, 16, 24, 32] {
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
            if wm == 16 {
                let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 16384, 16, true, true);
            }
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

/// Growth floors for `HybridDraftPlanner::build_tree` (per-size worth
/// thresholds for growing the hybrid tree through 8/16/24/32 nodes).
/// Q4TC uses `[0.01, 0.14, 0.32]` (Slice 3A/3B make M=24/32 fast on short/mid ctx);
/// MixedIq keeps the conservative `[0.01, 0.5, 0.8]` floors.
pub(super) fn planner_tree_floors(is_mixed: bool) -> [f32; 3] {
    if is_mixed {
        [0.01, 0.5, 0.8]
    } else {
        [0.01, 0.14, 0.32]
    }
}

/// Base maximum tree size for single-stream speculative verify.
/// MixedIq: 16 below 32K, 12 at/above 32K. Q4TC: 32 below 64K, 24 in [64K, 128K),
/// and 8 at/above 128K so 480K-1M fits inside 1x 8-warp global KV group (fast8)
/// and avoids 12->16 GEMM padding across all 52 layers.
pub(super) fn single_spec_base_max_n(is_mixed: bool, pos: usize) -> usize {
    if is_mixed {
        if pos < 32768 { 16 } else { 12 }
    } else if pos < 65536 {
        32
    } else if pos < 131072 {
        24
    } else {
        8
    }
}

/// Adaptive draft block length `K ∈ {4, 8, 12, 16}` keyed on EMA accepted
/// tokens, context length, backend, and remaining token/context budget.
/// Low-acceptance prose and long-context (480K/900K) avoid paying full 16-row
/// draft/lm_head/lattice cost, while code/ZE stay at K=16.
pub(super) fn adaptive_draft_k(
    ema_committed: f64,
    pos: usize,
    is_mixed: bool,
    rem_tokens: usize,
    rem_ctx: usize,
) -> usize {
    let base_cap = if is_mixed {
        if pos >= 32_768 { 12 } else { 16 }
    } else if pos >= 131_072 {
        8
    } else {
        16
    };
    let ema_k = if ema_committed < 2.2 {
        4
    } else if ema_committed < 3.5 {
        8
    } else if ema_committed < 4.5 {
        12
    } else {
        16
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
    let dslot = seq.dflash_slot.unwrap();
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
        if rem_ctx > 64 && seq.gen_tokens.len() + 64 <= seq.max_tokens {
            if let Some(d63) = sf.try_draft(&seq.history, seq.anchor, 63) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d63))
            } else if let Some(d31) = sf.try_draft(&seq.history, seq.anchor, 31) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d31))
            } else if let Some(d15) = sf.try_draft(&seq.history, seq.anchor, 15) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d15))
            } else {
                None
            }
        } else if let Some(d31) = sf.try_draft(&seq.history, seq.anchor, 31) {
            if rem_ctx > 32 && seq.gen_tokens.len() + 32 <= seq.max_tokens {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d31))
            } else {
                None
            }
        } else if let Some(d15) = sf.try_draft(&seq.history, seq.anchor, 15) {
            if rem_ctx > 16 {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d15))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    let tree_opt = if tree_opt.is_some() {
        tree_opt
    } else if seq.df_taps_seeded >= 1 && seq.gov.should_speculate() && rem_ctx > 32 {
        let rem_tokens = seq.max_tokens.saturating_sub(seq.gen_tokens.len());
        let draft_k = adaptive_draft_k(
            seq.gov.ema_committed, seq.pos, eng.backend.is_mixed(), rem_tokens, rem_ctx,
        );
        let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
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
            // Dynamic 8/16/24/32 hybrid tree with the conservative
            // `planner_tree_floors` ([0.01, 0.5, 0.8] for both backends).
            // `single_spec_base_max_n` caps Q4TC at 16 at pos >= 32768 so
            // long-context verify stays on the `M=16` shared-KV path.
            let base_max_n = single_spec_base_max_n(eng.backend.is_mixed(), seq.pos);
            let max_n = base_max_n
                .min(rem_tokens.max(1))
                .min(rem_ctx.max(1));
            prof_max_n = max_n;
            seq.planner.build_tree(seq.anchor, &lat, &seq.params, max_n, planner_tree_floors(eng.backend.is_mixed()), &seq.history)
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
        ensure_seq_pages(eng, rkv, seq, n_nodes + 1, metrics.max_ctx)?;
        let toks_i32: Vec<i32> = tree.tokens.iter().map(|&x| x as i32).collect();
        let meta: Vec<TokenMeta> = (0..n_nodes)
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

        let need_lse = seq.logprobs_top_n.is_some();
        let t_v = std::time::Instant::now();
        let (ti, tv) = eng.forward_step_ex_with_lse(
            &toks_i32, &meta, &seq.page_tbl, seq.pos + n_nodes, n_nodes, true, true, need_lse,
        )?;
        let prof_verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
        // `forward_step_ex` already synced `eng.stream` -> flush any deferred HiDraft capture (e.g. suffix burst path) with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        let guarded = if seq.json_guard.enabled {
            let mut fallback = |node: usize, mask: &llguidance::toktrie::SimpleVob| eng.masked_topk_row(node, mask, MAX_TOPK);
            Some(GuardedTreeRows::new(&tree, &ti, &tv, MAX_TOPK, &seq.json_guard, Some(&mut fallback))?)
        } else {
            None
        };
        let (row_ids, row_vals) = guarded.as_ref().map_or((&ti[..], &tv[..]), |g| (&g.ids[..], &g.vals[..]));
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
        let mut stopped = false;
        for (acc_i, &t) in accepted.iter().enumerate() {
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if need_lse {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: eng.last_topk_lse[node_idx],
                    emitted_logit: guarded.as_ref().and_then(|g| g.emitted_logit(node_idx, t)),
                })
            } else {
                None
            };
            if emit_seq_token_isolated(seq, tok, t, eos, eot, eom, lr) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
        seq.decode_steps += 1;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);

        if let Some(ref mut sf) = seq.suffix {
            if used_suffix { sf.on_verify(accepted.len(), bonus); }
        }
        if !used_suffix { seq.gov.record(n_keep); }
        seq.df_ema = seq.gov.ema_committed;

        if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if need_lse {
                Some(LogitRow {
                    ids: rids,
                    vals: rvals,
                    row_lse: eng.last_topk_lse[last_node],
                    emitted_logit: guarded.as_ref().and_then(|g| g.emitted_logit(last_node, bonus)),
                })
            } else {
                None
            };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr);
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
        let (nxt, emitted_logit) = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &mut seq.json_guard, &mut *eng, 0)?;
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if need_lse {
            Some(LogitRow { ids: ti.as_slice(), vals: tv.as_slice(), row_lse: eng.last_topk_lse[0], emitted_logit })
        } else {
            None
        };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{adaptive_draft_k, planner_tree_floors, single_spec_base_max_n};

    #[test]
    fn adaptive_draft_k_scales_with_ema_and_context() {
        assert_eq!(adaptive_draft_k(1.8, 100, false, 128, 1024), 4);
        assert_eq!(adaptive_draft_k(2.8, 100, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(4.0, 100, false, 128, 1024), 12);
        assert_eq!(adaptive_draft_k(5.5, 100, false, 128, 1024), 16);
        // Long context caps Q4TC at 8 (pos >= 131072) and MixedIq at 12 (pos >= 32768).
        assert_eq!(adaptive_draft_k(7.0, 480_000, false, 128, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 32_768, true, 128, 1024), 12);
        // Remaining budget clamps down to nearest {4, 8, 12, 16}.
        assert_eq!(adaptive_draft_k(7.0, 100, false, 10, 1024), 8);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 5, 1024), 4);
        assert_eq!(adaptive_draft_k(7.0, 100, false, 2, 1024), 4);
    }

    #[test]
    fn planner_tree_floors_tuned_per_backend() {
        assert_eq!(planner_tree_floors(false), [0.01, 0.14, 0.32]);
        assert_eq!(planner_tree_floors(true), [0.01, 0.5, 0.8]);
    }

    #[test]
    fn single_spec_base_max_n_boundaries() {
        // MixedIq: 16 below 32K, 12 at/above 32K.
        assert_eq!(single_spec_base_max_n(true, 0), 16);
        assert_eq!(single_spec_base_max_n(true, 32767), 16);
        assert_eq!(single_spec_base_max_n(true, 32768), 12);
        assert_eq!(single_spec_base_max_n(true, 480_000), 12);
        // Q4TC: 32 below 64K, 24 in [64K, 128K), 8 at/above 128K.
        assert_eq!(single_spec_base_max_n(false, 0), 32);
        assert_eq!(single_spec_base_max_n(false, 65535), 32);
        assert_eq!(single_spec_base_max_n(false, 65536), 24);
        assert_eq!(single_spec_base_max_n(false, 131071), 24);
        assert_eq!(single_spec_base_max_n(false, 131072), 8);
        assert_eq!(single_spec_base_max_n(false, 480_000), 8);
    }
}
