//! Chunked prefill and short-prompt batched prefill, plus shared sampling and page allocation.

use super::logprobs::emit_seq_token_isolated;
use super::state::{flush_hidraft_pending, ActiveSeq};
use crate::chat::FastJsonGuard;
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_CAP_ROWS, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::ffi::TokenMeta;
use crate::radix::{RadixKvManager, SNAP_MIN_TOKENS};
use crate::spec::{exp_race_draw, target_dist, SampleParams};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::Arc;

pub(super) fn sample_with_guard(
    ids: &[i32],
    vals: &[f32],
    params: &SampleParams,
    abs_pos: usize,
    guard: &FastJsonGuard,
    tok: &Tokenizer,
) -> Result<u32> {
    if !guard.enabled {
        let dist = target_dist(ids, vals, params);
        return Ok(if params.temperature <= 1e-5 {
            dist[0].0
        } else {
            exp_race_draw(&dist, params.seed, abs_pos).0
        });
    }
    let mut f_ids = Vec::with_capacity(ids.len());
    let mut f_vals = Vec::with_capacity(vals.len());
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        if guard.allow_bytes(tok.decode_token_bytes(id as u32)) {
            f_ids.push(id);
            f_vals.push(v);
        }
    }
    if f_ids.is_empty() {
        anyhow::bail!("JSON guard excluded all top-k candidate tokens (no silent unfiltered fallback)");
    }
    let dist = target_dist(&f_ids, &f_vals, params);
    Ok(if params.temperature <= 1e-5 {
        dist[0].0
    } else {
        exp_race_draw(&dist, params.seed, abs_pos).0
    })
}

/// Longest tail searched for the `< |eot|>` that precedes the generation
/// header (`< |eot|>< |start|>assistant to=self< |message|>`, 6 tokens).
/// Below 16, so the turn checkpoint never falls before the shared
/// `< |eot|>` boundary in `prefill_boundary_cap`.
const GEN_HEADER_MAX: usize = 15;

/// 16-aligned turn-checkpoint position, placed before the end of the last
/// message. The closing `< |eot|>` and the generation header are not part
/// of the next prompt when a client extends its last message (whole chat
/// in one user message), so searching only the last `GEN_HEADER_MAX`
/// tokens for `< |eot|>` keeps the checkpoint on the shared content and
/// leaves `1..=16` content tokens uncached (matching
/// `RadixKvManager::find_best_match`, which caps a warm match at
/// `tokens.len() - 1` for logits).
pub(super) fn turn_ckpt_pos(prompt: &[u32], eot: u32) -> usize {
    let tail_start = prompt.len().saturating_sub(GEN_HEADER_MAX);
    let end = prompt[tail_start..]
        .iter()
        .rposition(|&t| t == eot)
        .map_or(prompt.len(), |i| tail_start + i);
    (end.saturating_sub(1) / 16) * 16
}

/// The turn checkpoint to save for `prompt`, if any: `>= SNAP_MIN_TOKENS`
/// and strictly beyond what a warm match already cached (`cached_len`,
/// i.e. `matched`). This is the single eligibility rule shared by the
/// chunked path (`prefill_boundary_cap`) and packed prefill, so a warm
/// turn whose uncached tail is `< 512` tokens still checkpoints whenever
/// its checkpoint outruns the cached prefix.
pub(super) fn turn_ckpt_target(prompt: &[u32], eot: u32, cached_len: usize) -> Option<usize> {
    let ckpt = turn_ckpt_pos(prompt, eot);
    if ckpt >= SNAP_MIN_TOKENS && ckpt > cached_len {
        Some(ckpt)
    } else {
        None
    }
}

/// Pure boundary plan for the next prefill chunk of `seq` up to `max_len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct PrefillBoundary {
    pub cap: usize,
    pub save_turn_ckpt_now: bool,
    pub is_boundary: bool,
    pub is_turn_ckpt: bool,
}

/// Compute the safe chunk cap stopping at 16-aligned vision-end, shared `<|eot|>`,
/// or pre-assistant-header turn-checkpoint boundaries for Radix reuse.
pub(super) fn prefill_boundary_cap(seq: &ActiveSeq, max_len: usize, eot: u32) -> PrefillBoundary {
    let mut eff_chunk = (seq.prompt_len.saturating_sub(seq.pos)).min(max_len);
    let mut is_boundary = false;
    let mut is_turn_ckpt = false;
    let mut save_turn_ckpt_now = false;
    if !seq.vis_images.is_empty() {
        for (vstart, enc) in &seq.vis_images {
            let vend_aligned = ((*vstart + enc.n_tokens + 1) / 16) * 16;
            if vend_aligned > seq.pos && vend_aligned <= seq.pos + eff_chunk && vend_aligned < seq.prompt_len {
                eff_chunk = vend_aligned - seq.pos;
                is_boundary = true;
                // `vend_aligned == eot` edge: the image is the last
                // content and the token at `vend_aligned` is the closing
                // `< |eot|>` (its index is already 16-aligned). The
                // vision boundary is then exactly the pre-`< |eot|>`
                // checkpoint; `turn_ckpt_pos` would place it 16 tokens
                // earlier (inside the image), so mark it as the turn
                // checkpoint here or the checkpoint is skipped entirely.
                if seq.prompt_tokens.get(vend_aligned) == Some(&eot)
                    && vend_aligned >= SNAP_MIN_TOKENS
                    && vend_aligned > seq.cached_len
                {
                    is_turn_ckpt = true;
                }
                break;
            }
        }
    }
    if !is_boundary && seq.prompt_len >= SNAP_MIN_TOKENS {
        let search_end = seq.prompt_len.saturating_sub(16);
        if let Some(last_eot) = seq.prompt_tokens[..search_end].iter().rposition(|&t| t == eot) {
            let eot_aligned = ((last_eot + 1) / 16) * 16;
            if eot_aligned >= SNAP_MIN_TOKENS && eot_aligned > seq.pos && eot_aligned <= seq.pos + eff_chunk && eot_aligned < seq.prompt_len {
                eff_chunk = eot_aligned - seq.pos;
                is_boundary = true;
            }
        }
    }
    if !seq.turn_ckpt_saved {
        if let Some(turn_ckpt) = turn_ckpt_target(&seq.prompt_tokens, eot, seq.cached_len) {
            if turn_ckpt == seq.pos {
                save_turn_ckpt_now = true;
            } else if (!is_boundary || turn_ckpt == seq.pos + eff_chunk)
                && turn_ckpt > seq.pos
                && turn_ckpt <= seq.pos + eff_chunk
                && turn_ckpt < seq.prompt_len
            {
                // After a short last message this can be the shared
                // `< |eot|>` boundary itself: save it once, as the turn
                // checkpoint, so it keeps the HiDraft tail.
                eff_chunk = turn_ckpt - seq.pos;
                is_boundary = true;
                is_turn_ckpt = true;
            }
        }
    }
    PrefillBoundary { cap: eff_chunk, save_turn_ckpt_now, is_boundary, is_turn_ckpt }
}

pub(super) fn save_prefill_checkpoint(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    is_turn_ckpt: bool,
) {
    if let Some(Err(e)) = drafter.map(|df| flush_hidraft_pending(df, seq, true)) {
        tracing::error!("flush hidraft pending error: {}", e);
    }
    let aligned = (seq.pos / 16) * 16;
    // Zero-copy Arc wrap ONLY at final turn checkpoint (never consume hidraft_tail early at a system <|eot|>!)
    let hd_snap = if is_turn_ckpt
        && seq.hidraft_enabled
        && seq.hidraft_base.is_none()
        && seq.hidraft_tail.len() == aligned * HD_TOK_Q8_BYTES
    {
        let arc = Arc::new(std::mem::take(&mut seq.hidraft_tail));
        seq.hidraft_base = Some(Arc::clone(&arc));
        Some(arc)
    } else {
        None
    };
    let insert = if is_turn_ckpt {
        rkv.insert_prefix_turn_ckpt(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 { drafter } else { None },
            &seq.prompt_tokens[..seq.pos],
            &seq.page_tbl,
            seq.swa_slot,
            seq.dflash_slot.unwrap_or(0),
            hd_snap,
            eng.stream.raw,
        )
    } else {
        rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 { drafter } else { None },
            &seq.prompt_tokens[..seq.pos],
            &seq.page_tbl,
            seq.swa_slot,
            seq.dflash_slot.unwrap_or(0),
            hd_snap,
            eng.stream.raw,
        )
    };
    let _ = insert;
    if is_turn_ckpt {
        seq.turn_ckpt_saved = true;
    }
    // Release in-flight hold immediately once shared prefix boundary is cached so Swarm workers wake up!
    rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
}

pub(super) fn finish_prefill_seq(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    ti_row: &[i32],
    tv_row: &[f32],
    lse_val: Option<f32>,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
) -> Result<()> {
    seq.prefill_done = true;
    let first = sample_with_guard(ti_row, tv_row, &seq.params, seq.pos, &seq.json_guard, tok)?;
    seq.anchor = first;
    seq.first_emitted = true;
    let lr = lse_val.map(|lse| (ti_row, tv_row, lse));
    emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr);
    rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
    // Full-prompt insert only when no turn checkpoint was saved: a
    // generation-header snapshot here would be redundant (and pollute
    // the SnapCache) once the pre-`< |eot|>` checkpoint exists.
    if seq.prompt_len >= SNAP_MIN_TOKENS && !seq.turn_ckpt_saved {
        let _ = rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 { drafter } else { None },
            &seq.prompt_tokens,
            &seq.page_tbl,
            seq.swa_slot,
            seq.dflash_slot.unwrap_or(0),
            None,
            eng.stream.raw,
        );
    }
    Ok(())
}

pub(super) fn step_prefill_chunk(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    chunk_budget: usize,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
) -> Result<()> {
    let pb = prefill_boundary_cap(seq, chunk_budget, eot);
    if pb.save_turn_ckpt_now {
        save_prefill_checkpoint(eng, drafter, rkv, seq, true);
    }
    let chunk = pb.cap;
    let is_last = seq.pos + chunk == seq.prompt_len;
    // Capture taps for ALL chunks when HiDraft is enabled (prompt > 2K), or trailing DF_RING_CAP tokens otherwise!
    let in_tail_ring = seq.pos + chunk + DF_RING_CAP > seq.prompt_len;
    let capture_taps = drafter.is_some()
        && seq.dflash_slot.is_some()
        && (seq.hidraft_enabled || in_tail_ring);
    if capture_taps && seq.df_taps_seeded == 0 {
        seq.df_ring_start = seq.pos;
    }

    // Build chunk token IDs + optional local vision embeddings slice
    let mut chunk_toks: Vec<i32> = Vec::with_capacity(chunk);
    let mut chunk_vis_embds: Vec<u16> = Vec::new();
    let mut vis_count = 0i32;

    for i in 0..chunk {
        let p = seq.pos + i;
        let mut found_vis = false;
        for (vstart, enc) in &seq.vis_images {
            if p >= *vstart && p < *vstart + enc.n_tokens {
                let local_vi = p - *vstart;
                chunk_vis_embds.extend_from_slice(&enc.embds_f16[local_vi * 6656..(local_vi + 1) * 6656]);
                vis_count += 1;
                chunk_toks.push(-vis_count);
                found_vis = true;
                break;
            }
        }
        if !found_vis {
            chunk_toks.push(seq.prompt_tokens[p] as i32);
        }
    }

    let meta: Vec<TokenMeta> = (0..chunk)
        .map(|i| TokenMeta {
            pos: (seq.pos + i) as i32,
            kv_pos: (seq.pos + i) as i32,
            kv_len: (seq.pos + i + 1) as i32,
            page_off: 0,
            swa_slot: seq.swa_slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        })
        .collect();

    let want = if is_last { 1 } else { 0 };
    let need_lse = is_last && seq.logprobs_top_n.is_some();
    let (ti, tv) = eng.forward_step_mixed_with_lse(
        &chunk_toks,
        &meta,
        &seq.page_tbl,
        seq.pos + chunk,
        want,
        false,
        capture_taps,
        if vis_count > 0 { Some(&chunk_vis_embds) } else { None },
        need_lse,
    )?;

    if capture_taps {
        if let (Some(df), Some(dslot)) = (drafter, seq.dflash_slot) {
            let positions: Vec<i32> = (0..chunk).map(|i| (seq.pos + i) as i32).collect();
            let slots = vec![dslot as i32; chunk];
            let write_ring = in_tail_ring;
            if seq.hidraft_enabled {
                // The previous chunk's capture is copied out while the GPU already runs this one.
                flush_hidraft_pending(df, seq, true)?;
                if chunk <= HD_CAP_ROWS {
                    seq.hidraft_pending_off = 0;
                    seq.hidraft_pending_bytes = df.inject_taps_deferred(
                        eng.scratch.taps_buf.ptr, &positions, &slots, write_ring, eng.stream.raw,
                    )?;
                } else {
                    df.inject_taps_ex(
                        eng.scratch.taps_buf.ptr, &positions, &slots, Some(&mut seq.hidraft_tail), write_ring, eng.stream.raw,
                    )?;
                }
            } else {
                let keep = chunk.min(eng.scratch.taps_rows);
                let tap_start = chunk - keep;
                let positions: Vec<i32> = (seq.pos + tap_start..seq.pos + chunk).map(|i| i as i32).collect();
                let slots = vec![dslot as i32; keep];
                df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
            }
            seq.df_taps_seeded += chunk;
        }
    }

    seq.pos += chunk;
    if seq.return_progress {
        let _ = seq.tx.send(super::state::StreamEvent::PromptProgress {
            total: seq.prompt_len,
            cache: seq.cached_len,
            processed: seq.pos,
            time_ms: seq.prefill_start.elapsed().as_millis() as u64,
        });
    }
    if pb.is_boundary && !is_last {
        save_prefill_checkpoint(eng, drafter, rkv, seq, pb.is_turn_ckpt);
    }
    if is_last {
        let lse_val = if need_lse { Some(eng.last_topk_lse[0]) } else { None };
        finish_prefill_seq(eng, drafter, rkv, seq, &ti, &tv, lse_val, tok, eos, eot, eom)?;
    }
    Ok(())
}

pub(super) fn ensure_seq_pages(eng: &mut GlimmerEngine, rkv: &mut RadixKvManager, seq: &mut ActiveSeq, extra_toks: usize, max_ctx: usize) -> Result<()> {
    let target_len = (seq.pos + extra_toks).min(max_ctx);
    let need = target_len.div_ceil(KV_GLOBAL_PAGE);
    if seq.page_tbl.len() < need {
        let add = rkv.alloc_pages(&mut eng.kv, need - seq.page_tbl.len())?;
        seq.page_tbl.extend_from_slice(&add);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{turn_ckpt_pos, turn_ckpt_target, SNAP_MIN_TOKENS};

    const EOT: u32 = 999;
    /// Real generation header: `< |eot|>< |start|>assistant to=self< |message|>`
    /// (6 tokens, the first is the closing `< |eot|>`).
    const HEADER: [u32; 6] = [EOT, 1, 2, 3, 4, 5];

    #[test]
    fn turn_ckpt_pos_without_header_leaves_1_to_16_uncached_tokens() {
        for prompt_len in 512..=545usize {
            let ckpt = turn_ckpt_pos(&vec![10; prompt_len], EOT);
            assert_eq!(ckpt % 16, 0, "prompt_len={prompt_len}");
            assert!((1..=16).contains(&(prompt_len - ckpt)), "prompt_len={prompt_len} ckpt={ckpt}");
        }
        // Edge cases: % 16 == 0 -> prompt_len - 16; % 16 == 1 -> prompt_len - 1.
        assert_eq!(turn_ckpt_pos(&[10; 512], EOT), 496);
        assert_eq!(turn_ckpt_pos(&[10; 513], EOT), 512);
    }

    #[test]
    fn turn_ckpt_pos_survives_an_extended_last_message() {
        // The whole chat is one growing user message: the next prompt
        // keeps everything up to the last content token, which may merge
        // with the appended text. The checkpoint must stay on the shared
        // content, before the closing `< |eot|>` and 6-token header.
        for content_len in 1024..=1055usize {
            let content: Vec<u32> = (0..content_len as u32).map(|i| 10 + i % 50).collect();
            let first = [&content[..], &HEADER[..]].concat();
            let next = [&content[..content_len - 1], &[70, 71, 72][..], &HEADER[..]].concat();
            let ckpt = turn_ckpt_pos(&first, EOT);
            assert_eq!(ckpt % 16, 0, "content_len={content_len}");
            assert!((1..=16).contains(&(content_len - ckpt)), "content_len={content_len} ckpt={ckpt}");
            assert_eq!(first[..ckpt], next[..ckpt], "content_len={content_len}");
        }
    }

    #[test]
    fn turn_ckpt_pos_ignores_header_and_uses_last_tail_eot() {
        // Prompt ends with the real 6-token header; the checkpoint is
        // computed from the content end, not the prompt end.
        let mut prompt = vec![10u32; 1190];
        prompt[1184] = EOT;
        prompt.extend_from_slice(&[1, 2, 3, 4, 5]);
        assert_eq!(turn_ckpt_pos(&prompt, EOT), 1168);
        // No `< |eot|>` in the tail: fall back to the prompt end.
        assert_eq!(turn_ckpt_pos(&vec![10; 1200], EOT), 1184);
    }

    #[test]
    fn turn_ckpt_target_warm_turn_below_512_remaining() {
        // Hidden Bug #4: prompt_len - cached_len < 512 must not skip the
        // checkpoint when the checkpoint outruns the cached prefix.
        let prompt = vec![10u32; 600];
        assert_eq!(turn_ckpt_target(&prompt, EOT, 500), Some(592));
        assert_eq!(turn_ckpt_target(&prompt, EOT, 592), None, "ckpt must outrun matched");
        assert_eq!(turn_ckpt_target(&prompt, EOT, 600), None);
        assert_eq!(turn_ckpt_target(&vec![10; 511], EOT, 0), None, "below SNAP_MIN_TOKENS");
        assert_eq!(turn_ckpt_target(&vec![10; 512], EOT, 0), None, "ckpt 496 < SNAP_MIN_TOKENS");
        assert_eq!(turn_ckpt_target(&vec![10; 513], EOT, 0), Some(512), "ckpt >= SNAP_MIN_TOKENS");
        assert_eq!(SNAP_MIN_TOKENS, 512);
    }
}
