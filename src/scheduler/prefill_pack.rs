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

use super::prefill::sample_with_guard;
use super::state::ActiveSeq;
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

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

/// Plan the Phase-1 body pass over SRPF-ordered descriptors
/// `(idx, rem, page_len)`: each take is `pack_body_take(rem)` capped by the
/// remaining `budget` rounded down to a multiple of 16, and adding a
/// sequence stops once its `page_len` would push the flat page table past
/// `ptbl_cap`.
pub(super) fn plan_body_pass(
    descs: &[(usize, usize, usize)],
    budget: usize,
    ptbl_cap: usize,
) -> Vec<PackSegment> {
    let mut plan = Vec::new();
    let mut remaining = budget;
    let mut flat_len = 0usize;
    for &(idx, rem, page_len) in descs {
        let body = pack_body_take(rem);
        if body == 0 {
            continue;
        }
        let take = body.min((remaining / PACK_ALIGN) * PACK_ALIGN);
        if take == 0 || flat_len + page_len > ptbl_cap {
            break;
        }
        flat_len += page_len;
        remaining -= take;
        plan.push(PackSegment { idx, start: 0, take });
    }
    plan
}

/// Plan the Phase-2 tail pass over descriptors `(idx, rem, page_len)`:
/// sequences with `1 < rem <= PACK_ALIGN` contribute `rem - 1` non-final
/// tokens (leaving the final token for the batched final pass). Stops once
/// the flat page table would exceed `ptbl_cap`.
pub(super) fn plan_tail_pass(descs: &[(usize, usize, usize)], ptbl_cap: usize) -> Vec<PackSegment> {
    let mut plan = Vec::new();
    let mut flat_len = 0usize;
    for &(idx, rem, page_len) in descs {
        if rem <= 1 || rem > PACK_ALIGN {
            continue;
        }
        if flat_len + page_len > ptbl_cap {
            break;
        }
        flat_len += page_len;
        plan.push(PackSegment { idx, start: 0, take: rem - 1 });
    }
    plan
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
                processed: seq.pos.saturating_sub(seq.cached_len),
                time_ms: seq.prefill_start.elapsed().as_millis() as u64,
            });
        }
    }
    for (idx, first, count) in built.injected {
        if count == 0 {
            continue;
        }
        let seq = &mut active[idx];
        if seq.df_taps_seeded == 0 {
            if let Some(p) = first {
                seq.df_ring_start = p;
            }
        }
        seq.df_taps_seeded += count;
    }
    Ok(())
}

/// Packed prefill over SRPF-sorted `indices` (all `vis_images.is_empty()`,
/// `!hidraft_enabled`, `prompt_len <= 4096`), bounded by `pack_budget`
/// non-final body tokens. At most one large body pass, then tails, then
/// one batched final-token pass.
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
) -> Result<()> {
    if indices.is_empty() {
        return Ok(());
    }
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
        let mut segments = plan_body_pass(&body_descs, pack_budget, cap);
        for seg in &mut segments {
            seg.start = active[seg.idx].pos;
        }
        run_nonfinal_pass(eng, drafter, active, &segments)?;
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
        let mut segments = plan_tail_pass(&tail_descs, cap);
        for seg in &mut segments {
            seg.start = active[seg.idx].pos;
        }
        run_nonfinal_pass(eng, drafter, active, &segments)?;
    }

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
            if seq.df_taps_seeded == 0 {
                seq.df_ring_start = seq.prompt_len - 1;
            }
            seq.df_taps_seeded += 1;
        } else {
            seq.df_ring_start = seq.prompt_len;
            seq.df_taps_seeded = 0;
        }
        seq.pos = seq.prompt_len;
        seq.prefill_done = true;
        if seq.return_progress {
            let _ = seq.tx.send(super::state::StreamEvent::PromptProgress {
                total: seq.prompt_len,
                cache: seq.cached_len,
                processed: seq.pos.saturating_sub(seq.cached_len),
                time_ms: seq.prefill_start.elapsed().as_millis() as u64,
            });
        }
        let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
        let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
        let first = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok)?;
        seq.anchor = first;
        seq.first_emitted = true;
        let lr = if seq.logprobs_top_n.is_some() {
            Some((row_ids, row_vals, eng.last_topk_lse[j]))
        } else {
            None
        };
        super::logprobs::emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr);
    }
    // Prefix-cache finishing prompts >= 1024 tokens, then release the
    // in-flight hold (mirrors `step_prefill_chunk`'s `is_last` path).
    for &idx in &finishing {
        let seq = &active[idx];
        if seq.prompt_len >= 1024 && !seq.turn_ckpt_saved {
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
    use crate::engine::GlimmerEngine;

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
        let plan = plan_body_pass(&descs, 112, 10_000);
        assert_eq!(
            plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(),
            [(0, 96), (1, 16)]
        );
        assert!(plan.iter().all(|s| s.take.is_multiple_of(PACK_ALIGN)));
        assert!(plan.iter().map(|s| s.take).sum::<usize>() <= 112);
        // ptbl_cap stops adding sequences even when budget remains.
        let plan = plan_body_pass(&descs, 10_000, 15);
        assert_eq!(plan.len(), 1);
        assert_eq!(plan[0].take, 96);
    }

    #[test]
    fn plan_tail_pass_takes_rem_minus_one_for_finishing_only() {
        let descs = [(0, 16, 4), (1, 1, 4), (2, 9, 4), (3, 17, 4)];
        let plan = plan_tail_pass(&descs, 10_000);
        assert_eq!(
            plan.iter().map(|s| (s.idx, s.take)).collect::<Vec<_>>(),
            [(0, 15), (2, 8)]
        );
    }

    #[test]
    fn packed_body_metadata_detects_kv_group_16() {
        let descs = [(0, 200, 8), (1, 160, 8)];
        let mut plan = plan_body_pass(&descs, 10_000, 10_000);
        plan[0].start = 0;
        plan[1].start = 0;
        let meta = meta_for(&plan, &[0, 8]);
        assert_eq!(GlimmerEngine::detect_kv_group_size(&meta), 16);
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
