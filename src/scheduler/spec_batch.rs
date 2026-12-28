//! Batched Exact ZE / Hybrid DFlash-2 speculative stepping with cross-stream
//! `grow_together` tree competition and optional asymmetric prefill piggybacking.

use super::decode_plain::step_batched_decode_plain;
use super::json_rows::GuardedTreeRows;
use super::logprobs::emit_seq_token_isolated;
use super::prefill::{
    ensure_seq_pages, finish_prefill_seq, prefill_boundary_cap, sample_with_guard,
    save_prefill_checkpoint, PrefillBoundary,
};
use super::spec_kblk::choose_batched_k_blk;
use super::spec_mixed::{can_speculate, flush_all_hidraft_pending, pack_tap_rows, prepare_hidraft_ctx, try_suffix_for_limit};
use super::state::{ActiveSeq, ServerMetrics, StreamEvent};
use crate::dflash::{DFlash2Drafter, DraftLattice, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{build_ze_tree, verify_ze_tree, DraftTree};
use crate::spec_grow::{
    canonical_pad_m, choose_grow_k_draft, dummy_token_meta, fill_bucket_free_slots, grow_together,
    DraftGrowthCursor, GROW_TAIL_LAMBDA,
};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use rayon::prelude::*;
use std::sync::atomic::Ordering;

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
    let mut spec_idx: Vec<usize> = Vec::with_capacity(active.len());
    let mut plain_idx: Vec<usize> = Vec::with_capacity(active.len());
    for (i, s) in active.iter().enumerate() {
        if !s.prefill_done {
            continue;
        }
        if can_speculate(s, metrics) {
            spec_idx.push(i);
        } else {
            plain_idx.push(i);
        }
    }
    let decoding_count = spec_idx.len() + plain_idx.len();
    if decoding_count > 64 || spec_idx.is_empty() {
        let dec_all: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
        if dec_all.is_empty() {
            return Ok(());
        }
        return step_batched_decode_plain(eng, Some(df), rkv, active, &dec_all, tok, eos, eot, eom, metrics, df.max_slots);
    }
    let mut plain_cursor = 0usize;
    for chunk in spec_idx.chunks(16) {
        let chunk_max_pos = chunk.iter().map(|&i| active[i].pos).max().unwrap_or(0);
        let remaining_plain = plain_idx.len().saturating_sub(plain_cursor);
        let k_blk = choose_batched_k_blk(eng.backend.is_mixed(), chunk.len(), remaining_plain, chunk_max_pos, df.max_m);
        let k_for_take = if k_blk == 0 { 4 } else { k_blk };
        let take = remaining_plain.min(64usize.saturating_sub(chunk.len() * k_for_take));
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

/// The sequences at `idx` (ascending), as independent borrows that parallel jobs can own.
fn pick_mut<'a>(active: &'a mut [ActiveSeq], idx: &[usize]) -> Vec<&'a mut ActiveSeq> {
    let mut want = idx.iter().peekable();
    active.iter_mut().enumerate().filter_map(|(i, seq)| want.next_if(|&&w| w == i).map(|_| seq)).collect()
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
    let n_spec = spec_idx.len();
    let n_plain = plain_idx.len();
    if n_spec == 0 {
        return Ok(());
    }
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prof = *PROF.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some());
    let mut t_mark = std::time::Instant::now();
    let mut prof_ms = [0.0f64; 6]; // prep, draft, plan, pack, verify, commit
    let mut lap = |slot: usize| {
        let now = std::time::Instant::now();
        prof_ms[slot] += (now - t_mark).as_secs_f64() * 1000.0;
        t_mark = now;
    };

    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    static MIN_EMA_SPEC: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let min_ema_spec = *MIN_EMA_SPEC.get_or_init(|| {
        std::env::var("GLIMMER_BATCH_MIN_EMA")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(1.35)
    });
    let avg_ema = spec_idx.iter().map(|&i| active[i].df_ema as f32).sum::<f32>() / n_spec as f32;
    let low_ema_fallback = piggy_pf.is_none()
        && n_spec >= 8
        && spec_idx.iter().all(|&i| active[i].decode_steps >= 4 && active[i].suffix.is_none())
        && avg_ema < min_ema_spec;
    if low_ema_fallback {
        let mut wave_idx = spec_idx.to_vec();
        wave_idx.extend_from_slice(plain_idx);
        return step_batched_decode_plain(eng, Some(df), rkv, active, &wave_idx, tok, eos, eot, eom, metrics, df.max_slots);
    }
    let use_grow = piggy_pf.is_some() || (!use_ze && !eng.backend.is_mixed() && n_spec >= 2);
    let max_spec_pos = spec_idx.iter().map(|&i| active[i].pos).max().unwrap_or(0);

    let k_blk = if use_grow {
        choose_grow_k_draft(n_spec, df.max_m)
    } else {
        choose_batched_k_blk(eng.backend.is_mixed(), n_spec, n_plain, max_spec_pos, df.max_m)
    };
    if k_blk == 0 {
        let mut wave_idx = spec_idx.to_vec();
        wave_idx.extend_from_slice(plain_idx);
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
                save_prefill_checkpoint(eng, Some(df), rkv, seq, true);
            }
            let raw_min = if n_spec + n_plain >= 4 { 12 } else { 16 };
            pf_min = raw_min.min(pf_rem).min(pb.cap);
            pf_boundary = Some(pb);
        }
    }
    let spec_budget = 64usize.saturating_sub(n_plain + pf_min);

    let mut seq_max_nodes: Vec<usize> = Vec::with_capacity(n_spec);
    let mut anchors = Vec::with_capacity(n_spec);
    let mut pos0s = Vec::with_capacity(n_spec);
    let mut dslots = Vec::with_capacity(n_spec);
    let mut ctx_lens = Vec::with_capacity(n_spec);
    let mut ctx_begs = Vec::with_capacity(n_spec);

    for &si in spec_idx {
        let seq = &mut active[si];
        let rem_ctx = metrics.max_ctx.saturating_sub(seq.pos + 1);
        let rem_tok = seq.max_tokens.saturating_sub(seq.gen_tokens.len()).max(1);
        let max_nodes = if use_grow {
            let cap = if seq.suffix.is_some() {
                24
            } else if max_spec_pos >= 16384 {
                12
            } else {
                16
            };
            cap.min(rem_ctx).min(rem_tok).max(1)
        } else {
            k_blk
        };
        seq_max_nodes.push(max_nodes);
        ensure_seq_pages(eng, rkv, seq, max_nodes + 1, metrics.max_ctx)?;
    }
    let mut suf_drafts: Vec<Option<Vec<u32>>> = pick_mut(active, spec_idx)
        .into_par_iter()
        .zip(&seq_max_nodes)
        .map(|(seq, &max_nodes)| {
            if use_grow {
                try_suffix_for_limit(seq, max_nodes, k_blk)
            } else {
                seq.suffix.as_mut().and_then(|sf| sf.try_draft(&seq.history, seq.anchor, k_blk - 1))
            }
        })
        .collect();
    let used_suf: Vec<bool> = suf_drafts.iter().map(Option::is_some).collect();
    for (k, &si) in spec_idx.iter().enumerate() {
        if !used_suf[k] {
            let seq = &mut active[si];
            let max_nodes = seq_max_nodes[k];
            let hd_room = if use_grow { max_nodes.min(16) } else { k_blk };
            let (df_pos0, df_ctx_len, df_ctx_beg) = prepare_hidraft_ctx(eng, df, seq, hd_room)?;
            anchors.push(seq.anchor);
            pos0s.push(df_pos0);
            dslots.push(seq.dflash_slot.unwrap());
            ctx_lens.push(df_ctx_len);
            ctx_begs.push(df_ctx_beg);
        }
    }
    for &pi in plain_idx {
        ensure_seq_pages(eng, rkv, &mut active[pi], 2, metrics.max_ctx)?;
    }

    lap(0);
    let lattices = if !anchors.is_empty() {
        df.draft_block_batch_with_beg(eng, &anchors, &pos0s, &dslots, &ctx_lens, &ctx_begs, k_blk)?
    } else {
        Vec::new()
    };
    // The draft ran behind the last step's HiDraft copy on the same stream, so this does not wait.
    flush_all_hidraft_pending(Some(df), active.iter_mut())?;

    lap(1);
    // Build per-sequence trees (cross-stream grow_together or fixed k_blk).
    let mut used_planner: Vec<bool> = Vec::with_capacity(n_spec);
    let mut trees: Vec<DraftTree> = Vec::with_capacity(n_spec);
    let mut df_cursor = 0usize;
    if use_grow {
        // The trees are independent of each other: the CPU cores build them side by side while the GPU waits.
        let mut jobs = Vec::with_capacity(n_spec);
        for (k, seq) in pick_mut(active, spec_idx).into_iter().enumerate() {
            let suffix = suf_drafts[k].take();
            let lat = if suffix.is_none() {
                df_cursor += 1;
                Some(&lattices[df_cursor - 1])
            } else {
                None
            };
            used_planner.push(suffix.is_none() && !use_ze);
            jobs.push((seq, suffix, lat, seq_max_nodes[k]));
        }
        let grow_tree = |(seq, suffix, lat, max_nodes): (&mut ActiveSeq, Option<Vec<u32>>, Option<&DraftLattice>, usize)| {
            let Some(lat) = lat else {
                return DraftGrowthCursor::from_suffix_linear(seq.anchor, &suffix.unwrap_or_default(), max_nodes);
            };
            let df_max = max_nodes.clamp(1, 16);
            if use_ze {
                let zt = build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, k_blk, seq.pos);
                return DraftGrowthCursor::from_ze_tree(zt, df_max);
            }
            let (pt, worths) = seq.planner.build_tree_with_worths(
                seq.anchor, lat, &seq.params, df_max, [0.0, 0.0, 0.0], &seq.history,
                crate::spec::draft_min_joint_p(),
            );
            DraftGrowthCursor::from_planner_tree(pt, worths, df_max)
        };
        let mut cursors: Vec<DraftGrowthCursor> = jobs.into_par_iter().map(grow_tree).collect();
        let used = grow_together(&mut cursors, spec_budget, GROW_TAIL_LAMBDA);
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
                    build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, k_blk, seq.pos)
                } else {
                    let planned = seq.planner.build_tree(seq.anchor, lat, &seq.params, k_blk, [0.0, 0.0, 0.0], &seq.history);
                    if planned.tokens.len() == k_blk {
                        used_planner.push(true);
                        planned
                    } else {
                        used_planner.push(false);
                        build_ze_tree(seq.anchor, lat, seq.pos + 1, &seq.params, k_blk, seq.pos)
                    }
                }
            };
            trees.push(tree);
        }
    }

    lap(2);
    let mut all_toks: Vec<i32> = Vec::with_capacity(64);
    let mut all_meta: Vec<TokenMeta> = Vec::with_capacity(64);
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

    for &pi in plain_idx {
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
        let avail = 64usize.saturating_sub(all_toks.len());
        pf_take = avail.min(pf_rem).min(pb.cap);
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

    // Pad variable-size grow_together / piggyback waves to the 7 canonical shapes.
    let total_m = if use_grow { canonical_pad_m(all_toks.len()) } else { all_toks.len() };
    while all_toks.len() < total_m {
        all_toks.push(0);
        all_meta.push(dummy_token_meta());
    }

    let need_lse = spec_idx
        .iter()
        .chain(plain_idx.iter())
        .chain(piggy_pf.iter())
        .any(|&idx| active[idx].logprobs_top_n.is_some());
    lap(3);
    let (ti, tv) = eng.forward_step_ex_with_lse(&all_toks, &all_meta, &flat_ptbl, max_kv, total_m, true, true, need_lse)?;

    lap(4);
    let tap_row_bytes = 33280 * 2;
    let mut pack_cursor = 0usize;
    let mut all_tap_pos: Vec<i32> = Vec::with_capacity(total_m);
    let mut all_tap_slots: Vec<i32> = Vec::with_capacity(total_m);
    let mut hd_pending: Vec<(usize, usize, usize)> = Vec::new();
    let mut verified: Vec<(Vec<usize>, Vec<u32>, u32)> = Vec::with_capacity(n_spec);

    // Queue the GPU's share of the commit for all rows first: it runs while the CPU emits the tokens below.
    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let ti_seq = &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let tv_seq = &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let guarded = seq.json_guard.enabled.then(|| GuardedTreeRows::new(&trees[k], ti_seq, tv_seq, MAX_TOPK, &seq.json_guard, tok));
        let (row_ids, row_vals) = guarded.as_ref().map_or((ti_seq, tv_seq), |g| (&g.ids[..], &g.vals[..]));
        let (path, accepted, bonus) = if used_planner[k] {
            seq.planner.verify_tree(&trees[k], row_ids, row_vals, MAX_TOPK, &seq.params)
        } else {
            verify_ze_tree(&trees[k], row_ids, row_vals, MAX_TOPK, seq.pos + 1, &seq.params)
        };
        if let Some(g) = &guarded {
            g.check(&path)?;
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
        let row_start = pack_cursor;
        pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, off, n_keep, tap_row_bytes)?;
        pack_cursor += n_keep;
        // Positions continue the staged far context, if any; every row is captured, or later staging would miss it.
        let staged = seq.hidraft_enabled && seq.hidraft_staged_len > 0;
        let base = if staged { seq.hidraft_staged_len } else { seq.pos };
        all_tap_pos.extend((base..base + n_keep).map(|p| p as i32));
        all_tap_slots.extend(std::iter::repeat_n(dslot, n_keep));
        if staged {
            seq.hidraft_staged_len += n_keep;
        }
        if seq.hidraft_enabled {
            hd_pending.push((si, row_start, n_keep));
        }
        seq.df_taps_seeded += n_keep;
        verified.push((path, accepted, bonus));
    }

    for (k, &pi) in plain_idx.iter().enumerate() {
        let seq = &mut active[pi];
        if let Some(dslot) = seq.dflash_slot {
            pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, plain_offs[k], 1, tap_row_bytes)?;
            pack_cursor += 1;
            all_tap_pos.push(seq.pos as i32);
            all_tap_slots.push(dslot as i32);
            seq.df_taps_seeded += 1;
        }
    }

    // Pack piggybacked prefill tail-ring taps BEFORE advancing seq.pos.
    if let (Some(pidx), true) = (piggy_pf, pf_take > 0) {
        let seq = &mut active[pidx];
        if let Some(dslot) = seq.dflash_slot {
            // HiDraft keeps every prompt row, the draft ring alone only the last DF_RING_CAP.
            let first = if seq.hidraft_enabled { seq.pos } else { seq.pos.max(seq.prompt_len.saturating_sub(DF_RING_CAP)) };
            let end = seq.pos + pf_take;
            if first < end {
                pack_tap_rows(
                    eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, pf_off + first - seq.pos, end - first, tap_row_bytes,
                )?;
                all_tap_pos.extend((first..end).map(|p| p as i32));
                all_tap_slots.extend(std::iter::repeat_n(dslot as i32, end - first));
                if seq.df_taps_seeded == 0 {
                    seq.df_ring_start = first;
                }
                seq.df_taps_seeded += end - first;
                if seq.hidraft_enabled {
                    hd_pending.push((pidx, pack_cursor, end - first));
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
        } else {
            df.inject_taps(eng.scratch.taps_buf.ptr, &all_tap_pos, &all_tap_slots, eng.stream.raw)?;
        }
    }

    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let ti_seq = &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let tv_seq = &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let lse_seq = if need_lse { &eng.last_topk_lse[off..off + n_nodes] } else { &[][..] };
        let (path, accepted, bonus) = &verified[k];
        let (n_keep, bonus) = (path.len(), *bonus);

        seq.history.push(seq.anchor);
        let mut stopped = false;
        let want_seq_lp = seq.logprobs_top_n.is_some();
        for (acc_i, &t) in accepted.iter().enumerate() {
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if want_seq_lp { Some((rids, rvals, lse_seq[node_idx])) } else { None };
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
            if used_suf[k] {
                sf.on_verify(accepted.len(), bonus);
            }
        }
        if !used_suf[k] {
            seq.gov.record(n_keep);
        }
        seq.df_ema = seq.gov.ema_committed;
        if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if want_seq_lp { Some((rids, rvals, lse_seq[last_node])) } else { None };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr);
        } else {
            seq.anchor = eos;
        }
    }

    for (k, &pi) in plain_idx.iter().enumerate() {
        let off = plain_offs[k];
        let seq = &mut active[pi];
        seq.history.push(seq.anchor);
        seq.pos += 1;
        seq.decode_steps += 1;
        let row_ids = &ti[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let row_vals = &tv[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let nxt = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok)?;
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if seq.logprobs_top_n.is_some() { Some((row_ids, row_vals, eng.last_topk_lse[off])) } else { None };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr);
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
            save_prefill_checkpoint(eng, Some(df), rkv, seq, pb.is_turn_ckpt);
        }
        if is_last {
            let last_row = pf_off + pf_take - 1;
            let row_ids = &ti[last_row * MAX_TOPK..(last_row + 1) * MAX_TOPK];
            let row_vals = &tv[last_row * MAX_TOPK..(last_row + 1) * MAX_TOPK];
            let lse_val = if seq.logprobs_top_n.is_some() { Some(eng.last_topk_lse[last_row]) } else { None };
            finish_prefill_seq(eng, Some(df), rkv, seq, row_ids, row_vals, lse_val, tok, eos, eot, eom)?;
        }
    }
    lap(5);
    if prof {
        eprintln!(
            "PROF_BATCH spec={n_spec} plain={n_plain} pf={pf_take} rows={} m={total_m} kv={max_kv} k={k_blk} prep={:.3} draft={:.3} plan={:.3} pack={:.3} verify={:.3} commit={:.3}",
            all_tap_pos.len(), prof_ms[0], prof_ms[1], prof_ms[2], prof_ms[3], prof_ms[4], prof_ms[5]
        );
    }
    Ok(())
}
