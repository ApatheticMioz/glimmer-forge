//! Batched Exact ZE DFlash-2 speculative stepping and HiDraft pending flush.

use super::admission::finish_seq;
use super::decode_plain::step_batched_decode_plain;
use super::spec_single::step_single_spec;
use super::logprobs::emit_seq_token_isolated;
use super::prefill::{ensure_seq_pages, sample_with_guard};
use super::spec_kblk::choose_batched_k_blk;
use super::state::flush_hidraft_pending;
use super::state::{ActiveSeq, ServerMetrics};
use super::state::StreamEvent;
use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use crate::dflash::{DFlash2Drafter, HD_LOCAL_TOKENS, HD_PAGE, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{build_ze_tree, verify_ze_tree, DraftTree};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::atomic::Ordering;

/// D2D-pack `n_keep` tap rows from `taps_buf` at `off` to `pack_cursor`.
/// Callers pack in strictly increasing `off` order with `pack_cursor <= off`,
/// so a single contiguous copy is safe when the destination range ends at
/// or before `off`; otherwise copy row-by-row forward (destination rows
/// precede their source rows, so forward order never clobbers unread data).
fn pack_tap_rows(
    taps_ptr: *mut std::ffi::c_void,
    stream: *mut std::ffi::c_void,
    pack_cursor: usize,
    off: usize,
    n_keep: usize,
    tap_row_bytes: usize,
) -> Result<()> {
    if pack_cursor == off || n_keep == 0 {
        return Ok(());
    }
    unsafe {
        let base_u8 = taps_ptr as *mut u8;
        if pack_cursor + n_keep <= off {
            cuda_check(
                cudaMemcpyAsync(
                    base_u8.add(pack_cursor * tap_row_bytes) as *mut std::ffi::c_void,
                    base_u8.add(off * tap_row_bytes) as *const std::ffi::c_void,
                    n_keep * tap_row_bytes,
                    CUDA_MEMCPY_DEVICE_TO_DEVICE,
                    stream,
                ),
                "batched tap pack",
            )?;
        } else {
            for r in 0..n_keep {
                cuda_check(
                    cudaMemcpyAsync(
                        base_u8.add((pack_cursor + r) * tap_row_bytes) as *mut std::ffi::c_void,
                        base_u8.add((off + r) * tap_row_bytes) as *const std::ffi::c_void,
                        tap_row_bytes,
                        CUDA_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    ),
                    "batched tap pack row",
                )?;
            }
        }
    }
    Ok(())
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
    flush_all_hidraft_pending(eng, Some(df), active, true)?;
    let mut spec_idx: Vec<usize> = Vec::with_capacity(active.len());
    let mut plain_idx: Vec<usize> = Vec::with_capacity(active.len());
    for (i, s) in active.iter().enumerate() {
        if !s.prefill_done { continue; }
        if s.dflash_slot.is_some()
            && s.df_taps_seeded >= 1
            && !s.json_guard.enabled
            // k_blk up to 16 needs pos + k_blk + 1 <= max_ctx.
            && s.pos + 17 < metrics.max_ctx
        {
            spec_idx.push(i);
        } else {
            plain_idx.push(i);
        }
    }
    let decoding_count = spec_idx.len() + plain_idx.len();
    // decoding_count > 32: plain batched decode saturates Tensor Cores
    // without verify overhead (suffix bursts still work at N <= 32).
    if decoding_count > 32 || spec_idx.is_empty() {
        let dec_all: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
        if dec_all.is_empty() { return Ok(()); }
        return step_batched_decode_plain(eng, Some(df), rkv, active, &dec_all, tok, eos, eot, eom, metrics, df.max_slots);
    }
    // Wave: <= 16 spec seqs per verify (M <= 64); plain seqs piggyback
    // only up to each wave's budget, leftovers via plain decode below.
    let mut plain_cursor = 0usize;
    for chunk in spec_idx.chunks(16) {
        let chunk_max_pos = chunk.iter().map(|&i| active[i].pos).max().unwrap_or(0);
        let remaining_plain = plain_idx.len().saturating_sub(plain_cursor);
        let k_blk = choose_batched_k_blk(eng.backend.is_mixed(), chunk.len(), remaining_plain, chunk_max_pos, df.max_m);
        // Wave re-chooses k_blk for its actual piggyback set; size the
        // piggyback with the same tier (4 when the wave does not fit at
        // all, so the wave plain-decodes instead of overshooting M=64).
        let k_for_take = if k_blk == 0 { 4 } else { k_blk };
        let take = remaining_plain.min(64usize.saturating_sub(chunk.len() * k_for_take));
        let piggy = &plain_idx[plain_cursor..plain_cursor + take];
        step_batched_spec_wave(eng, df, rkv, active, chunk, piggy, tok, eos, eot, eom, metrics)?;
        plain_cursor += take;
    }
    if plain_cursor < plain_idx.len() {
        let leftover = &plain_idx[plain_cursor..];
        step_batched_decode_plain(eng, Some(df), rkv, active, leftover, tok, eos, eot, eom, metrics, df.max_slots)?;
    }
    Ok(())
}

fn step_batched_spec_wave(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    spec_idx: &[usize],
    plain_idx: &[usize],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    let n_spec = spec_idx.len();
    let n_plain = plain_idx.len();
    let mut max_spec_pos = 0usize;
    for &i in spec_idx {
        max_spec_pos = max_spec_pos.max(active[i].pos);
    }
    if n_spec == 0 {
        return Ok(());
    }

    // Context- and backend-aware k_blk (see `choose_batched_k_blk`):
    // Q4TC takes k_blk=16 for N<=4 and k_blk=8 for N<=8; MixedIq keeps
    // k_blk=8 only for N<=4 or long-ctx N<=8.
    let k_blk = choose_batched_k_blk(eng.backend.is_mixed(), n_spec, n_plain, max_spec_pos, df.max_m);
    if k_blk == 0 {
        // Wave does not fit even at k_blk=4: plain-decode only this wave.
        let mut wave_idx = spec_idx.to_vec();
        wave_idx.extend_from_slice(plain_idx);
        return step_batched_decode_plain(eng, Some(df), rkv, active, &wave_idx, tok, eos, eot, eom, metrics, df.max_slots);
    }

    // Per-slot SuffixDrafterV5 check (zero DFlash draft cost for code-editing swarm slots with suffix hits!)
    let mut suf_trees: Vec<Option<DraftTree>> = Vec::with_capacity(n_spec);
    let mut used_suf: Vec<bool> = Vec::with_capacity(n_spec);
    let mut anchors = Vec::with_capacity(n_spec);
    let mut pos0s = Vec::with_capacity(n_spec);
    let mut dslots = Vec::with_capacity(n_spec);
    let mut ctx_lens = Vec::with_capacity(n_spec);
    let mut ctx_begs = Vec::with_capacity(n_spec);

    for &si in spec_idx {
        let seq = &mut active[si];
        ensure_seq_pages(eng, rkv, seq, k_blk + 1, metrics.max_ctx)?;
        let suf_hit = if let Some(ref mut sf) = seq.suffix {
            sf.try_draft(&seq.history, seq.anchor, k_blk - 1)
                .map(|d| DraftTree::from_linear(seq.anchor, &d))
        } else {
            None
        };
        if suf_hit.is_some() {
            suf_trees.push(suf_hit);
            used_suf.push(true);
        } else {
            suf_trees.push(None);
            used_suf.push(false);
            let dslot = seq.dflash_slot.unwrap();
            let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
                if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + k_blk > 2048 {
                    // A prior deferred capture may still be pending (e.g. a
                    // preceding wave in this step_batched_spec call): flush
                    // this sequence's slice into hidraft_tail before scoring.
                    if seq.hidraft_pending_bytes > 0 {
                        flush_hidraft_pending(eng, df, seq, true)?;
                    }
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
            anchors.push(seq.anchor);
            pos0s.push(df_pos0);
            dslots.push(dslot);
            ctx_lens.push(df_ctx_len);
            ctx_begs.push(df_ctx_beg);
        }
    }
    for &pi in plain_idx {
        ensure_seq_pages(eng, rkv, &mut active[pi], 2, metrics.max_ctx)?;
    }

    let lattices = if !anchors.is_empty() {
        df.draft_block_batch_with_beg(eng, &anchors, &pos0s, &dslots, &ctx_lens, &ctx_begs, k_blk)?
    } else {
        Vec::new()
    };

    // Build per-sequence HybridDraftPlanner trees (ZE only under
    // GLIMMER_TREE_MODE=ze) + append any plain piggyback tokens into ONE
    // verify batch (<= 64 tokens!). A planner tree is kept only when it
    // fills exactly k_blk nodes, so every sequence in the wave has
    // identical n_nodes == k_blk and detect_kv_group_size groups the wave
    // at k_blk; shorter planner trees fall back to build_ze_tree.
    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    let mut trees = Vec::with_capacity(n_spec);
    let mut used_planner: Vec<bool> = Vec::with_capacity(n_spec);
    let mut all_toks: Vec<i32> = Vec::with_capacity(n_spec * k_blk + n_plain);
    let mut all_meta: Vec<TokenMeta> = Vec::with_capacity(n_spec * k_blk + n_plain);
    let mut flat_ptbl: Vec<i32> = Vec::new();
    let mut tree_offs = Vec::with_capacity(n_spec);
    let mut page_offs = Vec::with_capacity(n_spec);
    let mut plain_offs = Vec::with_capacity(n_plain);
    let mut max_kv = 0usize;
    let mut df_cursor = 0usize;

    for (k, &si) in spec_idx.iter().enumerate() {
        let seq = &mut active[si];
        let tree = if let Some(st) = suf_trees[k].take() {
            used_planner.push(false);
            st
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
        trees.push(tree);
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

    let total_m = all_toks.len();
    let need_lse = spec_idx.iter().chain(plain_idx.iter()).any(|&idx| active[idx].logprobs_top_n.is_some());
    let (ti, tv) = eng.forward_step_ex_with_lse(&all_toks, &all_meta, &flat_ptbl, max_kv, total_m, true, true, need_lse)?;

    // Verify each speculative sequence, compact KV/taps, and pack ALL
    // committed taps (HiDraft and non-HiDraft alike, plus newly promoted
    // plain-seq taps) into taps_buf[0..total_packed] in ONE forward pass
    // (pack_cursor <= off throughout). Injection happens ONCE after the
    // plain loop below: a single zero-sync deferred call when any HiDraft
    // sequence is staged, else a single inject_taps call.
    let tap_row_bytes = 33280 * 2;
    let mut pack_cursor = 0usize;
    let mut all_tap_pos: Vec<i32> = Vec::with_capacity(total_m);
    let mut all_tap_slots: Vec<i32> = Vec::with_capacity(total_m);
    // (active index, packed row_start, n_keep) per HiDraft-staged sequence.
    let mut hd_pending: Vec<(usize, usize, usize)> = Vec::new();
    let mut hd_pending_k: Vec<bool> = vec![false; n_spec];

    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let ti_seq = &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let tv_seq = &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let lse_seq = if need_lse { &eng.last_topk_lse[off..off + n_nodes] } else { &[][..] };
        let (path, accepted, bonus) = if used_planner[k] {
            seq.planner.verify_tree(&trees[k], ti_seq, tv_seq, MAX_TOPK, &seq.params)
        } else {
            verify_ze_tree(&trees[k], ti_seq, tv_seq, MAX_TOPK, seq.pos + 1, &seq.params)
        };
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
                    off as i32,
                    seq.pos as i32,
                    n_keep as i32,
                    eng.stream.raw,
                );
            }
        }
        let dslot = seq.dflash_slot.unwrap() as i32;
        let is_hd = seq.hidraft_enabled && seq.hidraft_staged_len > 0;
        let row_start = pack_cursor;
        pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, off, n_keep, tap_row_bytes)?;
        pack_cursor += n_keep;
        if is_hd {
            // HiDraft-staged: ring positions are synthetic (staged_len + j);
            // the capture slice for this sequence is recorded now and
            // materialised into hidraft_pending_off/bytes only after the
            // single deferred injection at the end of the wave.
            let staged_base = seq.hidraft_staged_len;
            for j in 0..n_keep {
                all_tap_pos.push((staged_base + j) as i32);
                all_tap_slots.push(dslot);
            }
            hd_pending.push((si, row_start, n_keep));
            hd_pending_k[k] = true;
            seq.hidraft_staged_len += n_keep;
        } else {
            for j in 0..n_keep {
                all_tap_pos.push((seq.pos + j) as i32);
                all_tap_slots.push(dslot);
            }
        }
        seq.df_taps_seeded += n_keep;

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
        if !used_suf[k] { seq.gov.record(n_keep); }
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

    // Process piggybacked plain tokens (and seed taps for any newly promoted dflash_slot!)
    for (k, &pi) in plain_idx.iter().enumerate() {
        let off = plain_offs[k];
        let seq = &mut active[pi];
        if let Some(dslot) = seq.dflash_slot {
            pack_tap_rows(eng.scratch.taps_buf.ptr, eng.stream.raw, pack_cursor, off, 1, tap_row_bytes)?;
            pack_cursor += 1;
            all_tap_pos.push(seq.pos as i32);
            all_tap_slots.push(dslot as i32);
            seq.df_taps_seeded += 1;
        }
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

    if !all_tap_pos.is_empty() {
        if !hd_pending.is_empty() {
            // ONE deferred injection for the whole wave: one fc GEMM, one
            // kv_ctx_all5 GEMM, one ring write, one capture_q8 and one
            // async D2H, with zero cudaStreamSynchronize(). total_packed
            // <= total_m <= 64 == df.max_m, so the capture lands as a
            // single chunk in hd_cap_host; each HiDraft sequence later
            // reads only its own [off..off + bytes] slice.
            df.inject_taps_deferred(
                eng.scratch.taps_buf.ptr,
                &all_tap_pos,
                &all_tap_slots,
                true,
                eng.stream.raw,
            )?;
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
    Ok(())
}

/// Flush every sequence's deferred HiDraft capture slice into its
/// `hidraft_tail`. The caller must guarantee the capture D2H is complete
/// (sync_stream, or a prior stream sync such as draft_block/forward_step).
pub(super) fn flush_all_hidraft_pending(
    eng: &GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    active: &mut [ActiveSeq],
    sync_stream: bool,
) -> Result<()> {
    let Some(df) = drafter else {
        return Ok(());
    };
    let any_pending = active.iter().any(|s| s.hidraft_pending_bytes > 0);
    if !any_pending {
        return Ok(());
    }
    if sync_stream {
        eng.stream.sync()?;
    }
    for s in active.iter_mut() {
        if s.hidraft_pending_bytes > 0 {
            df.read_hd_cap_host_slice(s.hidraft_pending_off, s.hidraft_pending_bytes, &mut s.hidraft_tail);
            s.hidraft_pending_off = 0;
            s.hidraft_pending_bytes = 0;
        }
    }
    Ok(())
}

pub(super) fn decode_after_prefill_mixed(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
    max_df_slots: usize,
) {

        let dec_indices: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(_, s)| s.prefill_done)
            .map(|(i, _)| i)
            .collect();
        if let Some(dr) = drafter.filter(|_| {
            dec_indices.len() == 1
                && active[dec_indices[0]].dflash_slot.is_some()
        }) {
            let didx = dec_indices[0];
            if let Err(e) = step_single_spec(
                eng,
                dr,
                rkv,
                &mut active[didx],
                tok,
                eos,
                eot,
                eom,
                metrics,
            ) {
                let _ = active[didx].tx.send(StreamEvent::Error(format!("mixed spec error: {}", e)));
                finish_seq(eng, drafter, rkv, active, didx, free_swa, free_df, "error", metrics);
            }
        } else if let Some(dr) = drafter.filter(|_| {
            (2..=32).contains(&dec_indices.len())
                && {
                    let n_spec = dec_indices.iter().filter(|&&i| active[i].dflash_slot.is_some() && active[i].df_taps_seeded >= 1 && !active[i].json_guard.enabled).count();
                    n_spec >= 1 && (n_spec * 2 >= dec_indices.len() || n_spec >= 4)
                }
        }) {
            if let Err(e) = step_batched_spec(
                eng,
                dr,
                rkv,
                active,
                tok,
                eos,
                eot,
                eom,
                metrics,
            ) {
                tracing::error!("mixed batched spec error: {}", e);
                let mut rev: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
                rev.sort_unstable_by(|a, b| b.cmp(a));
                for idx in rev {
                    if idx < active.len() {
                        let _ = active[idx].tx.send(StreamEvent::Error(format!("mixed batched spec error: {}", e)));
                        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
                    }
                }
            }
        } else if !dec_indices.is_empty() {
            if let Err(e) = step_batched_decode_plain(
                eng,
                drafter,
                rkv,
                active,
                &dec_indices,
                tok,
                eos,
                eot,
                eom,
                metrics,
                max_df_slots,
            ) {
                tracing::error!("mixed decode error: {}", e);
                let mut rev = dec_indices.clone();
                rev.sort_unstable_by(|a, b| b.cmp(a));
                for idx in rev {
                    if idx < active.len() {
                        let _ = active[idx].tx.send(StreamEvent::Error(format!("decode error: {}", e)));
                        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
                    }
                }
            }
        }
}
