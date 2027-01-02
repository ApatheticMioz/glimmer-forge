//! Multi-sequence 16-aligned packed prefill: one large `M <= pack_budget`
//! body pass plus an optional tiny tail pass and one batched final-token
//! pass, so concurrent `128..=4096`-token prompts share Tensor-Core batches
//! instead of serial `mixed_batch_budget` chunks.
//!
//! Every Phase-1 chunk is a multiple of 16 tokens belonging to one
//! `(page_off, swa_slot)`, so `GlimmerEngine::detect_kv_group_size`
//! returns 16 on multi-sequence packed metadata (16x shared-KV attention).
//! Sequences excluded by the caller (`vis_images`, `hidraft_enabled`,
//! `prompt_len > 4096`) keep the exact per-sequence `step_prefill_chunk`
//! path in `prefill.rs`.

use super::logprobs::LogitRow;
use super::prefill::{sample_with_guard, save_prefill_checkpoint, turn_ckpt_target};
use super::state::{ActiveSeq, ServerMetrics};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::radix::{RadixKvManager, SNAP_MIN_TOKENS};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::time::Instant;

/// Alignment of Phase-1 body chunks (tokens per sequence per chunk).
pub(super) const PACK_ALIGN: usize = 16;

/// One sequence's contribution to a non-final pass: `take` tokens starting
/// at absolute prompt position `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PackSegment {
    pub idx: usize,
    pub start: usize,
    pub take: usize,
}

/// 16-aligned body length for a remaining prompt of `rem` tokens, always
/// leaving at least the final token for the batched final-token pass.
pub(super) fn pack_body_take(rem: usize) -> usize {
    if rem <= 1 {
        0
    } else {
        ((rem - 1) / PACK_ALIGN) * PACK_ALIGN
    }
}

/// True when `pos` is within the last `DF_RING_CAP` prompt positions (the
/// only history the draft ring keeps), i.e. `pos >= prompt_len - DF_RING_CAP`.
fn in_tail_ring(pos: usize, prompt_len: usize) -> bool {
    pos + DF_RING_CAP >= prompt_len
}

/// Remaining tokens to `seq`'s turn checkpoint, when one is still owed.
/// `None` when there is no eligible checkpoint or it is already saved;
/// `Some(0)` when `pos` is already on the checkpoint (save it, pass no
/// tokens). This is the packed-prefill view of the shared
/// `turn_ckpt_target` rule in `prefill.rs`.
pub(super) fn packed_ckpt_rem(seq: &ActiveSeq, eot: u32) -> Option<usize> {
    if seq.turn_ckpt_saved {
        return None;
    }
    turn_ckpt_target(&seq.prompt_tokens, eot, seq.cached_len)
        .filter(|&ckpt| ckpt >= seq.pos)
        .map(|ckpt| ckpt - seq.pos)
}

/// A packed body never overshoots a checkpoint it must save, so
/// `1024..=4096`-token prompts checkpoint before the generation header
/// instead of only inserting the full prompt at finish.
pub(super) fn plan_body_pass_with_ckpts(
    descs: &[(usize, usize, usize)],
    ckpt_rems: &[Option<usize>],
    budget: usize,
    ptbl_cap: usize,
) -> Vec<PackSegment> {
    let mut plan = Vec::new();
    let mut remaining = budget;
    let mut flat_len = 0usize;
    for (i, &(idx, rem, page_len)) in descs.iter().enumerate() {
        let body = pack_body_take(rem);
        if body == 0 {
            continue;
        }
        let take = body
            .min(ckpt_rems.get(i).copied().flatten().unwrap_or(body))
            .min((remaining / PACK_ALIGN) * PACK_ALIGN);
        if take == 0 {
            continue; // Already on its checkpoint: save it below, plan others.
        }
        if flat_len + page_len > ptbl_cap {
            break;
        }
        flat_len += page_len;
        remaining -= take;
        plan.push(PackSegment { idx, start: 0, take });
    }
    plan
}

/// Plan the Phase-2 tail pass (sequences with `1 < rem <= PACK_ALIGN`
/// contribute `rem - 1` non-final tokens, capped at the turn
/// checkpoint), stopping once `ptbl_cap` would be exceeded.
pub(super) fn plan_tail_pass_with_ckpts(
    descs: &[(usize, usize, usize)],
    ckpt_rems: &[Option<usize>],
    ptbl_cap: usize,
) -> Vec<PackSegment> {
    let mut plan = Vec::new();
    let mut flat_len = 0usize;
    for (i, &(idx, rem, page_len)) in descs.iter().enumerate() {
        if rem <= 1 || rem > PACK_ALIGN {
            continue;
        }
        let take = (rem - 1).min(ckpt_rems.get(i).copied().flatten().unwrap_or(rem - 1));
        if take == 0 {
            continue; // Already on its checkpoint: save it below, plan others.
        }
        if flat_len + page_len > ptbl_cap {
            break;
        }
        flat_len += page_len;
        plan.push(PackSegment { idx, start: 0, take });
    }
    plan
}

/// Record `count` injected DFlash taps, upgrading a sequence whose
/// `df_taps_seeded == 0` on a subsequent pass: the first non-zero pass
/// anchors `df_ring_start`, later passes only accumulate the count
/// (first-wins on the ring start, never first-wins on losing the taps).
/// Packed passes inject only tail-ring positions via `inject_taps`
/// (which always writes `df.ring_k`/`df.ring_v`), so every counted row
/// also increments `df_ring_seeded`.
pub(super) fn note_packed_taps(seq: &mut ActiveSeq, first_injected: Option<usize>, count: usize) {
    if count == 0 {
        return;
    }
    if seq.df_taps_seeded == 0 {
        if let Some(p) = first_injected {
            seq.df_ring_start = p;
        }
    }
    seq.df_taps_seeded += count;
    seq.df_ring_seeded += count;
}

/// Save the turn checkpoint for every packed sequence whose `pos` has
/// landed exactly on its `turn_ckpt_target`, using the same
/// `PrefillDriver` contract (`save_prefill_checkpoint`) as the chunked
/// path. Called after each non-final pass.
fn save_packed_turn_ckpts(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    indices: &[usize],
    eot: u32,
) {
    for &idx in indices {
        let at_ckpt = !active[idx].turn_ckpt_saved
            && turn_ckpt_target(&active[idx].prompt_tokens, eot, active[idx].cached_len)
                == Some(active[idx].pos);
        if at_ckpt {
            save_prefill_checkpoint(eng, drafter, rkv, &mut active[idx], true, false, false);
        }
    }
}

/// Build the token/meta/page-table/tap arrays for a non-final pass.
/// Tap arrays stay parallel to `toks`: injected rows (drafter slot present
/// and token in the tail ring) carry the real slot, all other rows carry
/// `-1` (the store kernel ignores `slot < 0`, and `inject_taps` reads tap
/// rows from offset 0 of the forwarded chunk, so filtering rows here would
/// misalign the buffer).
struct BuiltPass {
    toks: Vec<i32>,
    meta: Vec<TokenMeta>,
    tap_pos: Vec<i32>,
    tap_slots: Vec<i32>,
    flat_ptbl: Vec<i32>,
    max_kv: usize,
    /// Per segment: `(idx, first injected position, injected count)`.
    injected: Vec<(usize, Option<usize>, usize)>,
}

fn build_nonfinal_pass(
    active: &[ActiveSeq],
    segments: &[PackSegment],
    drafter_present: bool,
) -> BuiltPass {
    let mut built = BuiltPass {
        toks: Vec::new(),
        meta: Vec::new(),
        tap_pos: Vec::new(),
        tap_slots: Vec::new(),
        flat_ptbl: Vec::new(),
        max_kv: 0,
        injected: Vec::with_capacity(segments.len()),
    };
    for &seg in segments {
        let seq = &active[seg.idx];
        let p_off = built.flat_ptbl.len() as i32;
        built.flat_ptbl.extend_from_slice(&seq.page_tbl);
        let dslot = if drafter_present {
            seq.dflash_slot.map(|d| d as i32).unwrap_or(-1)
        } else {
            -1
        };
        let mut first_injected: Option<usize> = None;
        let mut injected_count = 0usize;
        for i in 0..seg.take {
            let p = seg.start + i;
            built.toks.push(seq.prompt_tokens[p] as i32);
            built.meta.push(TokenMeta {
                pos: p as i32,
                kv_pos: p as i32,
                kv_len: (p + 1) as i32,
                page_off: p_off,
                swa_slot: seq.swa_slot as i32,
                tree_base_kv: -1,
                tree_mask: 0,
            });
            if dslot >= 0 && in_tail_ring(p, seq.prompt_len) {
                if first_injected.is_none() {
                    first_injected = Some(p);
                }
                injected_count += 1;
                built.tap_pos.push(p as i32);
                built.tap_slots.push(dslot);
            } else {
                built.tap_pos.push(p as i32);
                built.tap_slots.push(-1);
            }
            built.max_kv = built.max_kv.max(p + 1);
        }
        built.injected.push((seg.idx, first_injected, injected_count));
    }
    built
}

fn ptbl_cap(eng: &GlimmerEngine) -> usize {
    eng.scratch
        .page_tbl_dev
        .bytes
        .min(eng.scratch.page_tbl_dev_b.bytes)
        / 4
}

/// Run one non-final pass over `segments` (chunked by
/// `min(max_batch, taps_rows)` rounded down to 16 so tap rows stay aligned
/// and every chunk keeps 16-alignment), inject taps, then advance each
/// contributing sequence's `pos` by its take.
fn run_nonfinal_pass(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    active: &mut [ActiveSeq],
    segments: &[PackSegment],
) -> Result<()> {
    if segments.is_empty() || segments.iter().all(|s| s.take == 0) {
        return Ok(());
    }
    let built = build_nonfinal_pass(active, segments, drafter.is_some());
    let cap = ptbl_cap(eng);
    if built.flat_ptbl.len() > cap {
        anyhow::bail!(
            "flat_ptbl {} entries exceeds page_tbl_dev capacity {}",
            built.flat_ptbl.len(),
            cap
        );
    }
    let any_df = built.tap_slots.iter().any(|&s| s >= 0);
    let chunk_cap = (eng.scratch.max_batch.min(eng.scratch.taps_rows) / PACK_ALIGN) * PACK_ALIGN;
    if chunk_cap == 0 {
        anyhow::bail!(
            "packed prefill chunk cap {} below PACK_ALIGN {}",
            eng.scratch.max_batch.min(eng.scratch.taps_rows),
            PACK_ALIGN
        );
    }
    let mut off = 0usize;
    while off < built.toks.len() {
        let cnt = (built.toks.len() - off).min(chunk_cap);
        let _ = eng.forward_step_ex(
            &built.toks[off..off + cnt],
            &built.meta[off..off + cnt],
            &built.flat_ptbl,
            built.max_kv,
            0,
            false,
            any_df,
        )?;
        if any_df {
            if let Some(df) = drafter {
                df.inject_taps(
                    eng.scratch.taps_buf.ptr,
                    &built.tap_pos[off..off + cnt],
                    &built.tap_slots[off..off + cnt],
                    eng.stream.raw,
                )?;
            }
        }
        off += cnt;
    }
    for &seg in segments {
        let seq = &mut active[seg.idx];
        seq.pos += seg.take;
        if seq.return_progress {
            let _ = seq.tx.send(super::state::StreamEvent::PromptProgress {
                total: seq.prompt_len,
                cache: seq.cached_len,
                processed: seq.pos,
                time_ms: seq.prefill_start.elapsed().as_millis() as u64,
            });
        }
    }
    for (idx, first, count) in built.injected {
        note_packed_taps(&mut active[idx], first, count);
    }
    Ok(())
}

/// Packed prefill over SRPF-sorted `indices` (all `vis_images.is_empty()`,
/// `!hidraft_enabled`, `prompt_len <= 4096`), bounded by `pack_budget`
/// non-final body tokens. At most one large body pass, then tails, then
/// one batched final-token pass.
/// Apply a final-token `sample_with_guard` result. `prefill_done` is set
/// only on success (matching chunked `finish_prefill_seq`); on error the
/// sequence is flagged errored/stopped and `prefill_done` stays false, so
/// no decode step runs before `reap_finished`.
pub(super) fn record_final_sample(seq: &mut ActiveSeq, sample: Result<(u32, Option<f32>), anyhow::Error>, eos: u32) -> Result<(u32, Option<f32>), anyhow::Error> {
    match sample {
        Ok(pair) => {
            seq.prefill_done = true;
            seq.t_prefill_done = Some(Instant::now());
            Ok(pair)
        }
        Err(e) => {
            seq.errored = true;
            seq.stopped_by_emit = true;
            seq.anchor = eos;
            Err(e)
        }
    }
}

pub(super) fn step_packed_prefill(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    indices: &[usize],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    pack_budget: usize,
    metrics: &ServerMetrics,
) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
    if let Some(&i) = indices.first() {
        crate::cuda::set_request_phase(active[i].req_id, "prefill");
    }
    crate::cuda::trace_operation("launch", "packed_prefill");
    let cap = ptbl_cap(eng);

    // Phase 1: 16-aligned body pass. `start` is resolved after planning
    // (plan only carries takes); bodies are taken from each seq's current
    // `pos`.
    let body_descs: Vec<(usize, usize, usize)> = indices
        .iter()
        .filter_map(|&idx| {
            let seq = &active[idx];
            let rem = seq.prompt_len.saturating_sub(seq.pos);
            if rem > 1 && pack_body_take(rem) > 0 {
                Some((idx, rem, seq.page_tbl.len()))
            } else {
                None
            }
        })
        .collect();
    if !body_descs.is_empty() {
        let ckpt_rems: Vec<Option<usize>> =
            body_descs.iter().map(|&(idx, _, _)| packed_ckpt_rem(&active[idx], eot)).collect();
        let mut segments = plan_body_pass_with_ckpts(&body_descs, &ckpt_rems, pack_budget, cap);
        for seg in &mut segments {
            seg.start = active[seg.idx].pos;
        }
        run_nonfinal_pass(eng, drafter, active, &segments)?;
        // Turn checkpoints landed on by this pass are saved before any
        // later pass can overshoot them (Hidden Bug #1).
        save_packed_turn_ckpts(eng, drafter, rkv, active, indices, eot);
    }

    // Phase 2a: tiny tails (1 < rem <= 16) so every finishing sequence
    // reaches `pos + 1 == prompt_len` in this call.
    let tail_descs: Vec<(usize, usize, usize)> = indices
        .iter()
        .filter_map(|&idx| {
            let seq = &active[idx];
            let rem = seq.prompt_len.saturating_sub(seq.pos);
            if (2..=PACK_ALIGN).contains(&rem) {
                Some((idx, rem, seq.page_tbl.len()))
            } else {
                None
            }
        })
        .collect();
    if !tail_descs.is_empty() {
        let ckpt_rems: Vec<Option<usize>> =
            tail_descs.iter().map(|&(idx, _, _)| packed_ckpt_rem(&active[idx], eot)).collect();
        let mut segments = plan_tail_pass_with_ckpts(&tail_descs, &ckpt_rems, cap);
        for seg in &mut segments {
            seg.start = active[seg.idx].pos;
        }
        run_nonfinal_pass(eng, drafter, active, &segments)?;
        save_packed_turn_ckpts(eng, drafter, rkv, active, indices, eot);
    }
    // A body pass capped by budget can leave a sequence exactly on its
    // checkpoint without any tail pass: save those too.
    save_packed_turn_ckpts(eng, drafter, rkv, active, indices, eot);

    // Phase 2b: one batched final-token pass for all sequences at
    // `pos + 1 == prompt_len`.
    let finishing: Vec<usize> = indices
        .iter()
        .copied()
        .filter(|&idx| active[idx].pos + 1 == active[idx].prompt_len)
        .collect();
    if finishing.is_empty() {
        return Ok(());
    }
    let mut fin_toks = Vec::with_capacity(finishing.len());
    let mut fin_meta = Vec::with_capacity(finishing.len());
    let mut fin_tap_pos = Vec::with_capacity(finishing.len());
    let mut fin_tap_slots = Vec::with_capacity(finishing.len());
    let mut flat_ptbl = Vec::new();
    let mut page_offs = Vec::with_capacity(finishing.len());
    let mut fin_max_kv = 0usize;
    for &idx in &finishing {
        let seq = &active[idx];
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        page_offs.push(p_off);
        let last_p = seq.prompt_len - 1;
        fin_toks.push(seq.prompt_tokens[last_p] as i32);
        fin_meta.push(TokenMeta {
            pos: last_p as i32,
            kv_pos: last_p as i32,
            kv_len: seq.prompt_len as i32,
            page_off: p_off,
            swa_slot: seq.swa_slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        });
        fin_tap_pos.push(last_p as i32);
        fin_tap_slots.push(if drafter.is_some() {
            seq.dflash_slot.map(|d| d as i32).unwrap_or(-1)
        } else {
            -1
        });
        fin_max_kv = fin_max_kv.max(seq.prompt_len);
    }
    if flat_ptbl.len() > cap {
        anyhow::bail!(
            "flat_ptbl {} entries exceeds page_tbl_dev capacity {}",
            flat_ptbl.len(),
            cap
        );
    }
    let any_fin_df = fin_tap_slots.iter().any(|&s| s >= 0);
    let need_lse = finishing
        .iter()
        .any(|&idx| active[idx].logprobs_top_n.is_some());
    let (ti, tv) = if fin_toks.len() > eng.scratch.max_logit_rows {
        eng.forward_step_all_logits(
            &fin_toks,
            &fin_meta,
            &flat_ptbl,
            fin_max_kv,
            any_fin_df,
            need_lse,
        )?
    } else {
        eng.forward_step_ex_with_lse(
            &fin_toks,
            &fin_meta,
            &flat_ptbl,
            fin_max_kv,
            fin_toks.len(),
            true,
            any_fin_df,
            need_lse,
        )?
    };
    if any_fin_df {
        if let Some(df) = drafter {
            df.inject_taps(
                eng.scratch.taps_buf.ptr,
                &fin_tap_pos,
                &fin_tap_slots,
                eng.stream.raw,
            )?;
        }
    }
    for (j, &idx) in finishing.iter().enumerate() {
        let seq = &mut active[idx];
        if fin_tap_slots[j] >= 0 {
            note_packed_taps(seq, Some(seq.prompt_len - 1), 1);
        } else {
            seq.df_ring_start = seq.prompt_len;
            seq.df_taps_seeded = 0;
            seq.df_ring_seeded = 0;
        }
        seq.pos = seq.prompt_len;
        if seq.return_progress {
            let _ = seq.tx.send(super::state::StreamEvent::PromptProgress {
                total: seq.prompt_len,
                cache: seq.cached_len,
                processed: seq.pos,
                time_ms: seq.prefill_start.elapsed().as_millis() as u64,
            });
        }
        let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
        let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
        // Prefill always samples: reasoning_limit >= 1 and gen_tokens is empty.
        let sample = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &mut seq.json_guard, &mut *eng, j, metrics);
        let (first, emitted_logit) = match record_final_sample(seq, sample, eos) {
            Ok(pair) => pair,
            Err(e) => {
                let _ = seq.tx.send(super::state::StreamEvent::Error(format!("grammar error: {}", e)));
                continue;
            }
        };
        seq.anchor = first;
        seq.first_emitted = true;
        let lr = if seq.logprobs_top_n.is_some() {
            Some(LogitRow { ids: row_ids, vals: row_vals, row_lse: eng.last_topk_lse[j], emitted_logit })
        } else {
            None
        };
        super::logprobs::emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr, false);
    }
    // Fallback full-prompt insert for finishing prompts >=
    // SNAP_MIN_TOKENS that never saved a turn checkpoint (e.g. the
    // checkpoint was already cached), then release the in-flight hold.
    // A turn checkpoint already saved suppresses this redundant
    // generation-header snapshot.
    for &idx in &finishing {
        let seq = &active[idx];
        if !seq.errored && seq.cache_prompt && seq.prompt_len >= SNAP_MIN_TOKENS && !seq.turn_ckpt_saved {
            let _ = rkv.insert_prefix(
                &mut eng.kv,
                if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 {
                    drafter
                } else {
                    None
                },
                &seq.prompt_tokens,
                &seq.page_tbl,
                seq.swa_slot,
                seq.dflash_slot.unwrap_or(0),
                None,
                eng.stream.raw,
            );
        }
    }
    rkv.in_flight
        .retain(|inf| !finishing.iter().any(|&idx| inf.req_id == active[idx].req_id));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta_for(segments: &[PackSegment], page_offs: &[i32]) -> Vec<TokenMeta> {
        segments
            .iter()
            .enumerate()
            .flat_map(|(k, seg)| {
                let p_off = page_offs[k];
                (0..seg.take).map(move |i| {
                    let p = seg.start + i;
                    TokenMeta {
                        pos: p as i32,
                        kv_pos: p as i32,
                        kv_len: (p + 1) as i32,
                        page_off: p_off,
                        swa_slot: 100 + k as i32,
                        tree_base_kv: -1,
                        tree_mask: 0,
                    }
                })
            })
            .collect()
    }

    #[test]
    fn body_take_is_16_aligned_and_leaves_final_token() {
        for rem in [1usize, 2, 15, 16, 17, 31, 32, 33, 100, 4096] {
            let take = pack_body_take(rem);
            assert!(take.is_multiple_of(PACK_ALIGN), "rem={rem} take={take}");
            assert!(take < rem, "rem={rem} take={take}");
            assert_eq!(take, if rem <= 1 { 0 } else { ((rem - 1) / 16) * 16 });
        }
    }

    #[test]
    fn plan_body_pass_respects_budget_and_ptbl_cap() {
        let descs = [(0, 100, 10), (1, 100, 10), (2, 100, 10)];
        let plan = plan_body_pass_with_ckpts(&descs, &[None, None, None], 112, 10_000);
        assert_eq!(
            plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(),
            [(0, 96), (1, 16)]
        );
        assert!(plan.iter().all(|s| s.take.is_multiple_of(PACK_ALIGN)));
        assert!(plan.iter().map(|s| s.take).sum::<usize>() <= 112);
        // ptbl_cap stops adding sequences even when budget remains.
        let plan = plan_body_pass_with_ckpts(&descs, &[None, None, None], 10_000, 15);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].take, 96);
    }

    #[test]
    fn plan_tail_pass_takes_rem_minus_one_for_finishing_only() {
        let descs = [(0, 16, 4), (1, 1, 4), (2, 9, 4), (3, 17, 4)];
        let plan = plan_tail_pass_with_ckpts(&descs, &[None, None, None, None], 10_000);
        assert_eq!(
            plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(),
            [(0, 15), (2, 8)]
        );
    }

    #[test]
    fn packed_body_metadata_detects_kv_group_16() {
        let descs = [(0, 200, 8), (1, 160, 8)];
        let mut plan = plan_body_pass_with_ckpts(&descs, &[None, None], 10_000, 10_000);
        plan[0].start = 0;
        plan[1].start = 0;
        let meta = meta_for(&plan, &[0, 8]);
        assert_eq!(crate::engine::detect_kv_group_size(&meta), 16);
    }

    #[test]
    fn plan_body_pass_with_ckpts_caps_at_turn_ckpt_and_skips_on_it() {
        // rem 2006 body take would be 2000, overshooting ckpt at 1984.
        let plan = plan_body_pass_with_ckpts(&[(0, 2006, 8)], &[Some(1984)], 10_000, 10_000);
        assert_eq!(plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(), [(0, 1984)]);
        // Already on the checkpoint: no segment, so the caller saves it.
        let plan = plan_body_pass_with_ckpts(&[(0, 22, 8), (1, 100, 8)], &[Some(0), None], 10_000, 10_000);
        assert_eq!(plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(), [(1, 96)]);
        // Tail capped at the checkpoint, not at rem - 1.
        let plan = plan_tail_pass_with_ckpts(&[(0, 10, 4)], &[Some(4)], 10_000);
        assert_eq!(plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(), [(0, 4)]);
    }

    #[test]
    fn packed_prefill_1024_to_4096_lands_on_turn_ckpt_before_header() {
        const EOT: u32 = 999;
        // Prompts with the real 6-token header: content ends at the
        // `< |eot|>` at prompt_len - 7, then 5 header tokens.
        for prompt_len in [512usize, 513, 600, 1023, 1024, 2006, 2048, 4096] {
            let mut prompt = vec![10u32; prompt_len];
            let eot_pos = prompt_len - 6;
            prompt[eot_pos] = EOT;
            prompt[eot_pos + 1..].copy_from_slice(&[1, 2, 3, 4, 5]);
            let ckpt = super::super::prefill::turn_ckpt_pos(&prompt, EOT);
            assert!(ckpt >= SNAP_MIN_TOKENS - 16, "prompt_len={prompt_len} ckpt={ckpt}");
            let mut pos = 0usize;
            let mut saved = false;
            while pos < prompt_len {
                if pos == ckpt && !saved {
                    saved = true;
                    continue;
                }
                let rem = prompt_len - pos;
                if rem == 1 {
                    pos += 1;
                    break;
                }
                let rem_to_ckpt = if saved { None } else { ckpt.checked_sub(pos) };
                let body = plan_body_pass_with_ckpts(&[(0, rem, 1)], &[rem_to_ckpt], 10_000, 10_000);
                if let Some(seg) = body.first() {
                    pos += seg.take;
                    continue;
                }
                let tail = plan_tail_pass_with_ckpts(&[(0, rem, 1)], &[rem_to_ckpt], 10_000);
                assert!(!tail.is_empty(), "prompt_len={prompt_len} pos={pos} rem={rem}");
                pos += tail[0].take;
            }
            assert_eq!(pos, prompt_len, "prompt_len={prompt_len}");
            assert!(saved, "prompt_len={prompt_len} ckpt={ckpt} never landed");
        }
    }

    #[test]
    fn note_packed_taps_upgrades_zero_seeded_sequence() {
        use super::super::state::{ActiveSeq, StreamEvent};
        use crate::chat::FastJsonGuard;
        use crate::planner::HybridDraftPlanner;
        use crate::spec::{SampleParams, SpecGovernor};
        use std::time::Instant;
        use tokio::sync::mpsc;
        let (tx, _rx) = mpsc::unbounded_channel::<StreamEvent>();
        let mut seq = ActiveSeq {
            req_id: 1, swa_slot: 0, dflash_slot: Some(0), df_ring_start: 0, df_taps_seeded: 0,
            df_ring_seeded: 0,
            df_wait_steps: 0, df_tenure_steps: 0, df_ema: 2.5, hidraft_enabled: false,
            hidraft_base: None, hidraft_tail: Vec::new(), hidraft_pending_bytes: 0,
            hidraft_pending_off: 0, hidraft_staged_len: 0, hidraft_planned_pages: Vec::new(),
            hidraft_far_staged: false, turn_ckpt_saved: false, page_tbl: Vec::new(),
            prompt_tokens: vec![10; 600], vis_images: Vec::new(), prompt_len: 600,
            cached_len: 0, pos: 0, first_eot_aligned: None, last_eot_aligned: None, prefill_done: false, anchor: 0, gen_tokens: Vec::new(),
            decode_steps: 0, logprobs_top_n: None, logprobs: Vec::new(), history: Vec::new(),
            gen_text: String::new(), emitted_text_len: 0, utf8_pending: Vec::new(), max_tokens: 4,
            params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 64, min_p: 0.0, seed: 1 },
            stop_strings: Vec::new(), json_guard: FastJsonGuard::new(false), suffix: None,
            planner: HybridDraftPlanner::new(1), gov: SpecGovernor::default(), tx,
            t_submit: Instant::now(), prefill_start: Instant::now(), return_progress: false,
            ignore_eos: false, cache_prompt: true, t_first_tok: None,
            t_http_recv: Instant::now(), t_prep_done: None, t_queue_enter: Instant::now(), t_admit: Instant::now(), t_admit_decision: None,
            t_restore_start: None, t_restore_done: None, t_prefill_done: None, t_last_tok: None, t_finish: None,
            prefix_hash_1k: None, restore_tier: "none", restore_initial_structural_tokens: 0,
            restore_effective_tokens: 0, restore_retries: 0, restore_reason: "none", restore_missing_page_idx: None,
            restore_first_unmatched_page_idx: None, restore_first_unmatched_token_pos: None,
            restore_deepest_matching_page_idx: None, restore_structural_stop_reason: None,
            restore_deepest_usable_page_idx: None, restore_deepest_usable_tokens: 0,
            restore_eviction_id: None,
            restore_pages_resident: 0, restore_pages_ram: 0, restore_pages_disk: 0, restore_pages_pending_disk: 0,
            restore_pages_deferred: 0, restore_pages_dead: 0, restore_bytes_spilled: 0, restore_pages_attempted: 0,
            restore_scan_ms: 0.0, restore_snap_resolve_ms: 0.0, restore_alloc_ms: 0.0, restore_ram_ms: 0.0,
            restore_disk_ms: 0.0, restore_h2d_ms: 0.0,
            restore_ext: Default::default(),
            spec_proposed: 0, spec_accepted: 0, spec_steps: 0,
            seen_thinking_switch: false, started_in_thinking: true,
            reasoning_limit: 0, reasoning_close_tokens: Vec::new(),
            reasoning_force_idx: None, reasoning_budget_finished: false, forced_answer_tokens: 0, stop_floor: None,
            stopped_by_emit: false, errored: false, first_emitted: false,
        };
        note_packed_taps(&mut seq, None, 0);
        assert_eq!(seq.df_taps_seeded, 0);
        assert_eq!(seq.df_ring_seeded, 0);
        // Subsequent pass with taps upgrades a zero-seeded sequence.
        note_packed_taps(&mut seq, Some(100), 16);
        assert_eq!((seq.df_ring_start, seq.df_taps_seeded, seq.df_ring_seeded), (100, 16, 16));
        // Later passes accumulate without moving the ring start.
        note_packed_taps(&mut seq, Some(200), 8);
        assert_eq!((seq.df_ring_start, seq.df_taps_seeded, seq.df_ring_seeded), (100, 24, 24));
    }

    #[test]
    fn body_tail_final_always_reaches_prompt_len() {
        for prompt_len in [2usize, 16, 17, 31, 32, 33, 100, 1024, 4096] {
            let mut pos = 0usize;
            loop {
                let rem = prompt_len - pos;
                if rem == 1 {
                    pos += 1; // final token
                    break;
                }
                let body = pack_body_take(rem);
                if body > 0 {
                    assert!(body.is_multiple_of(PACK_ALIGN));
                    pos += body;
                } else {
                    assert!((2..=PACK_ALIGN).contains(&rem), "rem={rem}");
                    pos += rem - 1; // tail
                }
            }
            assert_eq!(pos, prompt_len);
        }
    }
}
