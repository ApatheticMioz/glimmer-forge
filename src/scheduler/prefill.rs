//! Chunked prefill and short-prompt batched prefill, plus shared sampling and page allocation.

use super::json_rows::allowed_candidates;
use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::state::{ActiveSeq, ServerMetrics};
use crate::chat::FastJsonGuard;
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::radix::{RadixKvManager, SnapTier, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS};
use crate::spec::{exp_race_draw, target_dist, SampleParams};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::Arc;

pub(super) fn sample_with_guard(
    ids: &[i32],
    vals: &[f32],
    params: &SampleParams,
    abs_pos: usize,
    guard: &mut FastJsonGuard,
    eng: &mut GlimmerEngine,
    logit_row_idx: usize,
    metrics: &ServerMetrics,
) -> Result<(u32, Option<f32>)> {
    if !guard.enabled {
        let dist = target_dist(ids, vals, params);
        return Ok((
            if params.temperature <= 1e-5 {
                dist[0].0
            } else {
                exp_race_draw(&dist, params.seed, abs_pos).0
            },
            None,
        ));
    }
    let mut fallback = |mask: &llguidance::toktrie::SimpleVob| eng.masked_topk_row(logit_row_idx, mask, MAX_TOPK);
    let (f_ids, f_vals, used_fallback) = allowed_candidates(ids, vals, guard, Some(&mut fallback), Some(metrics))?;
    let dist = target_dist(&f_ids, &f_vals, params);
    let chosen = if params.temperature <= 1e-5 {
        dist[0].0
    } else {
        exp_race_draw(&dist, params.seed, abs_pos).0
    };
    let emitted_logit = if used_fallback {
        f_ids
            .iter()
            .zip(f_vals.iter())
            .find(|(&id, _)| id >= 0 && id as u32 == chosen)
            .map(|(_, &v)| v)
    } else {
        None
    };
    Ok((chosen, emitted_logit))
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
    (last_message_end(prompt, eot).saturating_sub(1) / 16) * 16
}

/// Index of the `<|eot|>` that closes the last message, or the prompt length when no header follows it.
fn last_message_end(prompt: &[u32], eot: u32) -> usize {
    let tail_start = prompt.len().saturating_sub(GEN_HEADER_MAX);
    prompt[tail_start..]
        .iter()
        .rposition(|&t| t == eot)
        .map_or(prompt.len(), |i| tail_start + i)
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
    /// The boundary ends the first message (the system prompt), which other conversations share.
    pub is_system_end: bool,
    /// A thinned intermediate checkpoint for a long prompt: SWA-only, no drafter/HiDraft capture.
    pub is_thin_ckpt: bool,
}

/// Stride (in tokens) between thinned intermediate checkpoints on long prompts.
/// Kept at 32,768, not doubled: `THIN_CKPT_MIN_PROMPT` is 49,152, so the
/// first thin checkpoint (32,768) is what covers 48K-64K prompts -- at
/// 65,536 such prompts would get no thin checkpoint at all.
pub(super) const THIN_CKPT_STRIDE: usize = 32_768;
/// Minimum prompt length that earns thinned intermediate checkpoints (48K).
pub(super) const THIN_CKPT_MIN_PROMPT: usize = 49_152; // 48K

/// First and last EOT checkpoint positions, precomputed once at admission:
/// the 16-aligned position just past each EOT. The last EOT is searched
/// only before last_message_end (the generation-header tail), exactly as
/// prefill_boundary_cap previously rescanned per chunk, so a header EOT
/// alone yields last == None. None means no EOT in the searched range.
pub(super) fn eot_checkpoint_positions(prompt: &[u32], eot: u32) -> (Option<usize>, Option<usize>) {
    let first = prompt.iter().position(|&t| t == eot).map(|i| ((i + 1) / 16) * 16);
    let search_end = last_message_end(prompt, eot);
    let last = prompt[..search_end].iter().rposition(|&t| t == eot).map(|i| ((i + 1) / 16) * 16);
    (first, last)
}


/// Compute the safe chunk cap stopping at 16-aligned vision-end, shared `<|eot|>`,
/// or pre-assistant-header turn-checkpoint boundaries for Radix reuse.
pub(super) fn prefill_boundary_cap(seq: &ActiveSeq, max_len: usize, eot: u32) -> PrefillBoundary {
    let remain = seq.prompt_len.saturating_sub(seq.pos).min(max_len);
    if !seq.cache_prompt {
        // Every checkpoint tier is rejected when caching is off
        // (checkpoint_tier(..., false) == None), so capping chunks at
        // vision/EOT/turn/thin checkpoint positions only creates synthetic
        // splits. In particular a turn-ckpt cap can leave a tiny (M<16)
        // terminal chunk on the token-0 path; keep the natural budget chunks.
        return PrefillBoundary {
            cap: remain,
            save_turn_ckpt_now: false,
            is_boundary: false,
            is_turn_ckpt: false,
            is_system_end: false,
            is_thin_ckpt: false,
        };
    }
    let mut eff_chunk = remain;
    let mut is_boundary = false;
    let mut is_turn_ckpt = false;
    let mut is_system_end = false;
    let mut is_thin_ckpt = false;
    let mut save_turn_ckpt_now = false;
    let mut vision_boundary = false;
    if !seq.vis_images.is_empty() {
        for (vstart, enc) in &seq.vis_images {
            let vend_aligned = ((*vstart + enc.n_tokens + 1) / 16) * 16;
            if vend_aligned > seq.pos && vend_aligned <= seq.pos + eff_chunk && vend_aligned < seq.prompt_len {
                eff_chunk = vend_aligned - seq.pos;
                is_boundary = true;
                vision_boundary = true;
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
    // First `< |eot|>` ends the system prompt. On a resumed multi-turn
    // prompt the penultimate-message search below only sees later EOTs,
    // so check the first EOT explicitly. A vision cap earlier in the
    // chunk has already shrunk `eff_chunk`, preserving vision precedence
    // (an earlier vision cap excludes the first EOT; a coincident one
    // co-fires `is_system_end` on the same cap).
    if let Some(first_aligned) = seq.first_eot_aligned {
        if first_aligned >= SNAP_SYSTEM_MIN_TOKENS
            && seq.pos < first_aligned
            && first_aligned <= seq.pos + eff_chunk
            && first_aligned < seq.prompt_len
        {
            eff_chunk = first_aligned - seq.pos;
            is_boundary = true;
            is_system_end = true;
        }
    }
    if !is_boundary && seq.prompt_len >= SNAP_MIN_TOKENS {
        // Precomputed at admission; search_end was applied there, even
        // when the last user message is short (< 16 tokens).
        if let Some(eot_aligned) = seq.last_eot_aligned {
            if eot_aligned >= SNAP_MIN_TOKENS && eot_aligned > seq.pos && eot_aligned <= seq.pos + eff_chunk && eot_aligned < seq.prompt_len {
                eff_chunk = eot_aligned - seq.pos;
                is_boundary = true;
                // Non-first EOTs end a single conversation's message;
                // the first-EOT (system) case was handled above.
                is_system_end = false;
            }
        }
    }
    if !seq.turn_ckpt_saved {
        if let Some(turn_ckpt) = turn_ckpt_target(&seq.prompt_tokens, eot, seq.cached_len) {
            if turn_ckpt == seq.pos {
                save_turn_ckpt_now = true;
            } else if (!is_boundary || !vision_boundary || turn_ckpt == seq.pos + eff_chunk)
                && turn_ckpt > seq.pos
                && turn_ckpt <= seq.pos + eff_chunk
                && turn_ckpt < seq.prompt_len
            {
                // After a short last message this can be the shared
                // `< |eot|>` boundary itself: save it once, as the turn
                // checkpoint, so it keeps the HiDraft tail. A turn
                // checkpoint strictly earlier than an `< |eot|>` boundary
                // pre-empts it (`turn_ckpt_pos` sits 1..=16 tokens before
                // the aligned EOT); a vision boundary is never pre-empted,
                // since its `vend_aligned == eot` case is handled above.
                if turn_ckpt < seq.pos + eff_chunk {
                    is_system_end = false;
                }
                eff_chunk = turn_ckpt - seq.pos;
                is_boundary = true;
                is_turn_ckpt = true;
            }
        }
    }
    // Thinned intermediate checkpoints for long prompts: SWA-only
    // snapshots at stride multiples, taken only when the stride boundary
    // is strictly earlier than any higher-precedence boundary
    // (vision/system/EOT/turn_ckpt) capped this chunk, or when no such
    // boundary fired.
    if seq.prompt_len >= THIN_CKPT_MIN_PROMPT && !save_turn_ckpt_now {
        let next_thin = ((seq.pos / THIN_CKPT_STRIDE) + 1) * THIN_CKPT_STRIDE;
        let before_boundary = match is_boundary.then_some(seq.pos + eff_chunk) {
            Some(boundary_pos) => next_thin < boundary_pos,
            None => next_thin <= seq.pos + eff_chunk,
        };
        if next_thin >= SNAP_MIN_TOKENS
            && next_thin > seq.cached_len
            && next_thin < seq.prompt_len
            && before_boundary
        {
            eff_chunk = next_thin - seq.pos;
            is_boundary = true;
            is_turn_ckpt = false;
            is_system_end = false;
            is_thin_ckpt = true;
        }
    }
    PrefillBoundary { cap: eff_chunk, save_turn_ckpt_now, is_boundary, is_turn_ckpt, is_system_end, is_thin_ckpt }
}

/// Snapshot tier for a prefill checkpoint, or `None` when the prompt is
/// not being cached. A system-end boundary outranks a turn checkpoint
/// when both land on the same cap.
pub(super) fn checkpoint_tier(is_turn_ckpt: bool, is_system_end: bool, cache_prompt: bool) -> Option<SnapTier> {
    if !cache_prompt {
        None
    } else if is_system_end {
        Some(SnapTier::System)
    } else if is_turn_ckpt {
        Some(SnapTier::TurnCkpt)
    } else {
        Some(SnapTier::Reply)
    }
}

/// Apply the outcome of `rkv.insert_prefix_with_tier` for a prefill
/// checkpoint. On `Ok`, publish a taken HiDraft tail as `hidraft_base`
/// and (for a real turn checkpoint) set `turn_ckpt_saved`. On `Err`,
/// log a warning, restore `hidraft_tail` from the Arc, and leave both
/// `hidraft_base` and `turn_ckpt_saved` untouched so a later retry or
/// `finish_prefill_seq` can still save the checkpoint.
pub(super) fn finalize_prefill_checkpoint(
    seq: &mut ActiveSeq,
    insert_result: Result<()>,
    hd_snap: Option<Arc<Vec<u8>>>,
    is_turn_ckpt: bool,
    thin_only: bool,
) {
    match insert_result {
        Ok(()) => {
            if let Some(arc) = hd_snap {
                seq.hidraft_base = Some(arc);
            }
            if is_turn_ckpt && !thin_only {
                seq.turn_ckpt_saved = true;
            }
        }
        Err(e) => {
            tracing::warn!(
                "save_prefill_checkpoint: insert_prefix_with_tier failed (turn_ckpt={}, thin_only={}): {e:#}",
                is_turn_ckpt,
                thin_only
            );
            if let Some(arc) = hd_snap {
                seq.hidraft_tail = Arc::try_unwrap(arc).unwrap_or_else(|a| (*a).clone());
            }
        }
    }
}

pub(super) fn save_prefill_checkpoint(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    is_turn_ckpt: bool,
    is_system_end: bool,
    is_thin_ckpt: bool,
) {
    save_prefill_checkpoint_at(eng, drafter, rkv, seq, seq.pos, is_turn_ckpt, is_system_end, is_thin_ckpt);
}

/// Save a prefill checkpoint for the 16-aligned prefix ending at
/// `snapshot_pos`. Normally `snapshot_pos == seq.pos`; the deferred
/// turn-checkpoint path in `step_prefill_chunk` calls this after
/// `finish_prefill_seq` with `snapshot_pos` set to `turn_ckpt_pos`
/// while `seq.pos == prompt_len`. Only the token hash is taken from
/// `snapshot_pos`: `snapshot_tail` copies the whole SWA/DFlash rings,
/// and the caller guarantees the final `<=16` tokens written past
/// `snapshot_pos` overwrote only ring slots outside the 2,048-token
/// windows those rings serve at `matched == snapshot_pos` (see
/// `deferred_turn_ckpt_pos`). A HiDraft tail is only taken when its
/// length is exactly `snapshot_pos` tokens, so a deferred (non-HiDraft)
/// call never consumes a tail that also holds final tokens.
fn save_prefill_checkpoint_at(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    snapshot_pos: usize,
    is_turn_ckpt: bool,
    is_system_end: bool,
    is_thin_ckpt: bool,
) {
    let Some(tier) = checkpoint_tier(is_turn_ckpt, is_system_end, seq.cache_prompt) else {
        rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
        return;
    };
    // Thinned checkpoints are SWA-only: no drafter capture, no HiDraft
    // tail, and they never satisfy the turn-checkpoint obligation.
    let thin_only = is_thin_ckpt && !is_turn_ckpt && !is_system_end;
    let aligned = (snapshot_pos / 16) * 16;
    // Zero-copy Arc wrap ONLY at final turn checkpoint (never consume
    // hidraft_tail early at a system < |eot|>!). Take the tail into the
    // Arc now, but only publish it as `hidraft_base` on `Ok` below: on
    // `Err` the helper restores the tail so a retry or
    // `finish_prefill_seq` can still save the checkpoint.
    let hd_snap = if !thin_only
        && is_turn_ckpt
        && seq.hidraft_enabled
        && seq.hidraft_base.is_none()
        && seq.hidraft_tail.len() == aligned * HD_TOK_Q8_BYTES
    {
        Some(Arc::new(std::mem::take(&mut seq.hidraft_tail)))
    } else {
        None
    };
    let insert_result = rkv.insert_prefix_with_tier(
        eng,
        if thin_only || !(seq.dflash_slot.is_some() && seq.df_ring_seeded > 0) {
            None
        } else {
            drafter
        },
        &seq.prompt_tokens[..snapshot_pos],
        &seq.page_tbl,
        seq.swa_slot,
        seq.dflash_slot,
        if thin_only { None } else { hd_snap.clone() },
        tier,
    );
    finalize_prefill_checkpoint(seq, insert_result, hd_snap, is_turn_ckpt, thin_only);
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
    logit_row_idx: usize,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    // Only mark prefill done once sampling succeeds; on failure release
    // the in-flight hold and flag the seq errored so no caller treats a
    // half-finished prefill as ready to decode or caches it.
    // The initial token is always sampled: reasoning_limit is >= 1 and
    // gen_tokens is empty during prefill.
    let (first, emitted_logit) =
        match sample_with_guard(ti_row, tv_row, &seq.params, seq.pos, &mut seq.json_guard, &mut *eng, logit_row_idx, metrics) {
            Ok(pair) => pair,
            Err(e) => {
                rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
                seq.errored = true;
                return Err(e);
            }
        };
    seq.prefill_done = true;
    // Prefill phase ends when the first token is sampled; the emit
    // below is decode/TTFT work, not prefill.
    seq.t_prefill_done = Some(std::time::Instant::now());
    seq.anchor = first;
    seq.first_emitted = true;
    let lr = lse_val.map(|lse| LogitRow { ids: ti_row, vals: tv_row, row_lse: lse, emitted_logit });
    emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr, false);
    rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
    // Full-prompt insert only when no turn checkpoint was saved: a
    // generation-header snapshot here would be redundant (and pollute
    // the SnapCache) once the pre-`< |eot|>` checkpoint exists.
    if seq.cache_prompt && seq.prompt_len >= SNAP_MIN_TOKENS && !seq.turn_ckpt_saved {
        let _ = rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_ring_seeded > 0 { drafter } else { None },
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

/// Whether a prefill chunk's taps are stored into `df.ring_k`/`df.ring_v`
/// (the last `DF_RING_CAP` prompt positions). HiDraft capture-only chunks
/// before this point still run `inject_taps_ex`, but with `write_ring`
/// false the ring is untouched.
fn chunk_writes_ring(pos: usize, chunk: usize, prompt_len: usize) -> bool {
    pos + chunk + DF_RING_CAP > prompt_len
}

/// Record taps injected for one prefill chunk. `df_taps_seeded` counts
/// every injected tap row; `df_ring_seeded` counts only rows actually
/// stored into `df.ring_k`/`df.ring_v`, so non-tail HiDraft chunks
/// (`write_ring == false`) never make a checkpoint capture stale ring
/// bytes. The non-HiDraft branch calls `inject_taps` (always
/// `write_ring == true`) and `capture_taps` restricts it to tail chunks,
/// so `write_ring` is true there.
fn note_chunk_taps(seq: &mut ActiveSeq, chunk: usize, write_ring: bool) {
    seq.df_taps_seeded += chunk;
    if write_ring {
        seq.df_ring_seeded += chunk;
    }
}

/// Largest final tail that may be folded into the turn-checkpoint chunk.
/// `turn_ckpt_pos` leaves `1..=16` content tokens uncached by
/// construction, so this is the whole tail for header-less prompts.
const DEFERRED_TURN_CKPT_MAX_TAIL: usize = 16;

/// Turn-checkpoint position to save *after* `finish_prefill_seq`, or
/// `None` to keep the pre-TTFT two-pass split.
///
/// Deferring folds the final `1..=16` prompt tokens into the final
/// forward pass, so token 0 is emitted before any checkpoint D2H sync
/// instead of paying one sync plus a second forward pass. It is only
/// bit-exact when the rings `snapshot_tail` copies at `seq.pos ==
/// prompt_len` still serve a restore at `matched == turn_ckpt_pos`:
/// the SWA window is 2,048 tokens in a 33x64 = 2,112-token ring, so
/// writing `turn_ckpt_pos..prompt_len` overwrites only ring slots
/// previously holding `turn_ckpt_pos-2112..turn_ckpt_pos-2097`, all
/// outside the window; the DFlash ring is 2,592 wide and its bidir
/// attention reads only the last `2,048 - block_len` positions, so
/// those slots (`turn_ckpt_pos-2592..`) are outside it too. Global
/// pages are hashed only up to `turn_ckpt_pos` and restore rewrites
/// positions from there, so the tail tokens already in the frontier
/// page are overwritten before use. HiDraft prompts are excluded:
/// their tail must be exactly `turn_ckpt_pos` tokens when taken as the
/// HiDraft snapshot, which a post-TTFT tail (including the final
/// tokens) no longer is. The whole remainder must also fit in this
/// chunk's budget, so the merged forward never exceeds `max_batch`.
fn deferred_turn_ckpt_pos(seq: &ActiveSeq, pb: &PrefillBoundary, chunk_budget: usize, eot: u32) -> Option<usize> {
    if seq.hidraft_enabled
        || !seq.cache_prompt
        || seq.turn_ckpt_saved
        || !pb.is_turn_ckpt
        || pb.is_thin_ckpt
        || seq.prompt_len.saturating_sub(seq.pos) > chunk_budget
    {
        return None;
    }
    let ckpt = seq.pos.checked_add(pb.cap)?;
    if turn_ckpt_target(&seq.prompt_tokens, eot, seq.cached_len) != Some(ckpt) {
        return None;
    }
    let tail = seq.prompt_len.saturating_sub(ckpt);
    if (1..=DEFERRED_TURN_CKPT_MAX_TAIL).contains(&tail) {
        Some(ckpt)
    } else {
        None
    }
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
    metrics: &ServerMetrics,
) -> Result<()> {
    // Between chunks: a disconnected client cancels immediately
    // instead of burning a 480K/900K prefill. Returning Ok leaves
    // `prefill_done == false`; the caller's `reap_finished` then
    // finishes the sequence with `finish_reason = "cancelled"`.
    if seq.tx.is_closed() {
        return Ok(());
    }
    let pb = prefill_boundary_cap(seq, chunk_budget, eot);
    if pb.save_turn_ckpt_now {
        save_prefill_checkpoint(eng, drafter, rkv, seq, true, false, false);
    }
    let deferred_ckpt = deferred_turn_ckpt_pos(seq, &pb, chunk_budget, eot);
    let chunk = if deferred_ckpt.is_some() {
        seq.prompt_len.saturating_sub(seq.pos)
    } else {
        pb.cap
    };
    let is_last = seq.pos + chunk == seq.prompt_len;
    // Capture taps for ALL chunks when HiDraft is enabled (prompt >= 32_768), or trailing DF_RING_CAP tokens otherwise!
    let in_tail_ring = chunk_writes_ring(seq.pos, chunk, seq.prompt_len);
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
                // Keep `inject_taps_ex` (not `inject_taps_deferred`) on
                // prefill chunks: `df.max_m == 128`, so a 1,024-token
                // chunk is eight `max_m` sub-captures, and `inject_taps_deferred`
                // bails above `max_m` and stages into the single shared
                // `hd_cap_host` buffer -- flushing it between sub-captures
                // costs the same per-sub-capture sync `inject_taps_ex`
                // already pays, and a non-final forward does not sync the
                // stream, so no free sync point exists to flush at.
                df.inject_taps_ex(
                    eng.scratch.taps_buf.ptr,
                    &positions,
                    &slots,
                    Some(&mut seq.hidraft_tail),
                    write_ring,
                    eng.stream.raw,
                )?;
            } else {
                let keep = chunk.min(eng.scratch.taps_rows);
                let tap_start = chunk - keep;
                let positions: Vec<i32> = (seq.pos + tap_start..seq.pos + chunk).map(|i| i as i32).collect();
                let slots = vec![dslot as i32; keep];
                df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
            }
            note_chunk_taps(seq, chunk, write_ring);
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
        save_prefill_checkpoint(eng, drafter, rkv, seq, pb.is_turn_ckpt, pb.is_system_end, pb.is_thin_ckpt);
    }
    if is_last {
        let lse_val = if need_lse { Some(eng.last_topk_lse[0]) } else { None };
        finish_prefill_seq(eng, drafter, rkv, seq, &ti, &tv, lse_val, 0, tok, eos, eot, eom, metrics)?;
        // Deferred turn checkpoint: token 0 is already emitted, so this
        // D2H sync is off the TTFT path. `finish_prefill_seq` may have
        // already inserted the full-prompt snap (tier upgrade only if
        // its aligned length lands on `deferred_ckpt`); this inserts
        // the turn-checkpoint hash at `deferred_ckpt` itself.
        if let Some(ckpt) = deferred_ckpt {
            save_prefill_checkpoint_at(eng, drafter, rkv, seq, ckpt, pb.is_turn_ckpt, pb.is_system_end, false);
        }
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
    use super::{checkpoint_tier, chunk_writes_ring, deferred_turn_ckpt_pos, note_chunk_taps, prefill_boundary_cap, turn_ckpt_pos, turn_ckpt_target, DEFERRED_TURN_CKPT_MAX_TAIL, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS, THIN_CKPT_MIN_PROMPT, THIN_CKPT_STRIDE};
    use super::super::state::ActiveSeq;
    use crate::chat::FastJsonGuard;
    use crate::planner::HybridDraftPlanner;
    use crate::radix::SnapTier;
    use crate::spec::{SampleParams, SpecGovernor};
    use std::time::Instant;
    use tokio::sync::mpsc;

    fn seq_at(prompt_tokens: Vec<u32>, pos: usize) -> ActiveSeq {
        let (tx, _rx) = mpsc::unbounded_channel();
        let prompt_len = prompt_tokens.len();
        let (first_eot_aligned, last_eot_aligned) = super::eot_checkpoint_positions(&prompt_tokens, EOT);
        ActiveSeq {
            req_id: 1,
            swa_slot: 0,
            dflash_slot: None,
            df_ring_start: 0,
            df_taps_seeded: 0,
            df_ring_seeded: 0,
            df_wait_steps: 0,
            df_tenure_steps: 0,
            df_ema: 2.5,
            hidraft_enabled: false,
            hidraft_base: None,
            hidraft_tail: Vec::new(),
            hidraft_pending_bytes: 0,
            hidraft_pending_off: 0,
            hidraft_staged_len: 0,
            hidraft_planned_pages: Vec::new(),
            hidraft_far_staged: false,
            turn_ckpt_saved: false,
            page_tbl: Vec::new(),
            prompt_tokens,
            vis_images: Vec::new(),
            prompt_len,
            cached_len: 0,
            pos,
            first_eot_aligned,
            last_eot_aligned,
            prefill_done: false,
            anchor: 0,
            gen_tokens: Vec::new(),
            decode_steps: 0,
            logprobs_top_n: None,
            logprobs: Vec::new(),
            history: Vec::new(),
            gen_text: String::new(),
            utf8_pending: Vec::new(),
            max_tokens: 4,
            params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 64, min_p: 0.0, seed: 1 },
            stop_strings: Vec::new(),
            json_guard: FastJsonGuard::new(false),
            suffix: None,
            planner: HybridDraftPlanner::new(1),
            gov: SpecGovernor::default(),
            tx,
            t_submit: Instant::now(),
            prefill_start: Instant::now(),
            return_progress: false,
            ignore_eos: false,
            cache_prompt: true,
            t_first_tok: None,
            t_http_recv: Instant::now(), t_prep_done: None, t_queue_enter: Instant::now(), t_admit: Instant::now(), t_admit_decision: None,
            t_restore_start: None, t_restore_done: None, t_prefill_done: None, t_last_tok: None, t_finish: None,
            prefix_hash_1k: None, restore_tier: "none", restore_initial_structural_tokens: 0, restore_effective_tokens: 0,
            restore_retries: 0, restore_reason: "none", restore_missing_page_idx: None,
            restore_pages_resident: 0, restore_pages_ram: 0, restore_pages_disk: 0, restore_pages_pending_disk: 0,
            restore_pages_deferred: 0, restore_pages_dead: 0, restore_bytes_spilled: 0, restore_pages_attempted: 0,
            restore_scan_ms: 0.0, restore_snap_resolve_ms: 0.0, restore_alloc_ms: 0.0, restore_ram_ms: 0.0,
            restore_disk_ms: 0.0, restore_h2d_ms: 0.0,
            spec_proposed: 0, spec_accepted: 0, spec_steps: 0,
            seen_thinking_switch: false,
            started_in_thinking: false,
            reasoning_limit: 0,
            reasoning_close_tokens: Vec::new(),
            reasoning_force_idx: None,
            reasoning_budget_finished: false,
            forced_answer_tokens: 0,
            stop_floor: None,
            stopped_by_emit: false,
            errored: false,
            first_emitted: false,
        }
    }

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

    #[test]
    fn resumed_three_message_prompt_fires_system_end_at_first_eot() {
        // System (287 tokens) + EOT at 287, then two more messages with
        // EOTs at 488 and 689. The penultimate-message search sees the
        // EOT at 488, not the system end, so only the first-EOT check
        // can fire `is_system_end`.
        let mut prompt = vec![10u32; 287];
        prompt.push(EOT);
        prompt.extend_from_slice(&vec![20; 200]);
        prompt.push(EOT);
        prompt.extend_from_slice(&vec![30; 200]);
        prompt.push(EOT);
        prompt.extend_from_slice(&[1, 2, 3, 4, 5]);
        let mut seq = seq_at(prompt, 0);
        let pb = prefill_boundary_cap(&seq, 4096, EOT);
        assert_eq!(pb.cap, 288, "first_aligned = ((287 + 1) / 16) * 16");
        assert!(pb.is_boundary && pb.is_system_end);
        assert!(!pb.is_turn_ckpt && !pb.is_thin_ckpt);
        // Past the system end, the next boundary is the turn checkpoint.
        seq.pos += pb.cap;
        let pb2 = prefill_boundary_cap(&seq, 4096, EOT);
        assert_eq!(pb2.cap, 688 - 288);
        assert!(pb2.is_boundary && pb2.is_turn_ckpt && !pb2.is_system_end);
    }

    #[test]
    fn system_prompt_of_128_tokens_fires_system_end() {
        assert_eq!(SNAP_SYSTEM_MIN_TOKENS, 128);
        // First EOT at 127 -> first_aligned 128, below the 512-token
        // turn-checkpoint floor but at the system minimum.
        let mut prompt = vec![10u32; 127];
        prompt.push(EOT);
        prompt.extend_from_slice(&vec![20; 100]);
        prompt.push(EOT);
        prompt.extend_from_slice(&[1, 2, 3, 4, 5]);
        let pb = prefill_boundary_cap(&seq_at(prompt, 0), 4096, EOT);
        assert_eq!(pb.cap, 128);
        assert!(pb.is_boundary && pb.is_system_end && !pb.is_turn_ckpt && !pb.is_thin_ckpt);
    }

    #[test]
    fn long_prompt_emits_thin_checkpoints_at_stride_multiples() {
        assert_eq!(THIN_CKPT_STRIDE, 32_768);
        assert_eq!(THIN_CKPT_MIN_PROMPT, 49_152);
        let mut seq = seq_at(vec![10u32; 120_000], 0);
        let mut thin_at = Vec::new();
        while seq.pos < seq.prompt_len {
            let pb = prefill_boundary_cap(&seq, 4096, EOT);
            seq.turn_ckpt_saved |= pb.save_turn_ckpt_now;
            seq.pos += pb.cap;
            if pb.is_thin_ckpt {
                assert!(pb.is_boundary && !pb.is_turn_ckpt && !pb.is_system_end);
                thin_at.push(seq.pos);
            }
            seq.turn_ckpt_saved |= pb.is_turn_ckpt;
        }
        assert_eq!(thin_at, vec![32_768, 65_536, 98_304]);
        assert!(seq.turn_ckpt_saved);
    }

    #[test]
    fn checkpoint_tier_maps_all_flag_combos() {
        // No caching: never a tier.
        assert_eq!(checkpoint_tier(false, false, false), None);
        assert_eq!(checkpoint_tier(true, false, false), None);
        assert_eq!(checkpoint_tier(false, true, false), None);
        assert_eq!(checkpoint_tier(true, true, false), None);
        // Cached: system end outranks turn checkpoint when both fire.
        assert_eq!(checkpoint_tier(false, false, true), Some(SnapTier::Reply));
        assert_eq!(checkpoint_tier(true, false, true), Some(SnapTier::TurnCkpt));
        assert_eq!(checkpoint_tier(false, true, true), Some(SnapTier::System));
        assert_eq!(checkpoint_tier(true, true, true), Some(SnapTier::System));
    }

    #[test]
    fn df_ring_seeded_stays_zero_until_write_ring_chunk() {
        // Bug #6: long HiDraft prompts capture taps on every chunk, but
        // only tail chunks (`write_ring == true`) populate `df.ring_k/v`.
        // `df_taps_seeded` grows on every chunk; `df_ring_seeded` must
        // stay 0 until the first tail chunk, or non-tail checkpoints
        // (e.g. `is_system_end` at 128) capture stale/zeroed ring bytes.
        let prompt_len = 20_000usize;
        let mut seq = seq_at(vec![10u32; prompt_len], 0);
        seq.hidraft_enabled = true;
        seq.dflash_slot = Some(0);
        let mut taps = 0usize;
        while seq.pos + 4096 < prompt_len {
            let write_ring = chunk_writes_ring(seq.pos, 4096, prompt_len);
            assert!(!write_ring, "pos={} must be a non-tail chunk", seq.pos);
            note_chunk_taps(&mut seq, 4096, write_ring);
            taps += 4096;
            seq.pos += 4096;
            assert_eq!(seq.df_taps_seeded, taps);
            assert_eq!(seq.df_ring_seeded, 0, "pos={} non-tail chunk seeded the ring", seq.pos);
        }
        // Remaining tail chunk: first (and only) ring-writing chunk.
        let chunk = prompt_len - seq.pos;
        assert!(chunk_writes_ring(seq.pos, chunk, prompt_len));
        note_chunk_taps(&mut seq, chunk, true);
        seq.pos += chunk;
        assert_eq!(seq.df_taps_seeded, taps + chunk);
        assert_eq!(seq.df_ring_seeded, chunk);
        assert!(seq.df_ring_seeded > 0);
        // A zero-length chunk never seeds anything.
        note_chunk_taps(&mut seq, 0, true);
        assert_eq!(seq.df_ring_seeded, chunk);
    }

    #[test]
    fn uncached_prefill_skips_checkpoint_splits_and_tiny_terminal_chunk() {
        // 28,535-token prompt ending in the 6-token generation header; the
        // turn/EOT checkpoint sits at 28,528 (7-token remainder).
        let mut prompt = vec![10u32; 28_529];
        prompt.push(EOT);
        prompt.extend_from_slice(&[1, 2, 3, 4, 5]);
        assert_eq!(prompt.len(), 28_535);
        let mut seq = seq_at(prompt, 0);
        seq.cache_prompt = false;
        let pb = prefill_boundary_cap(&seq, 1024, EOT);
        assert_eq!(pb.cap, 1024);
        assert!(!pb.is_boundary && !pb.is_turn_ckpt && !pb.is_system_end && !pb.is_thin_ckpt);
        assert!(!pb.save_turn_ckpt_now);
        let mut pos = 0usize;
        let mut last = 0usize;
        while pos < seq.prompt_len {
            seq.pos = pos;
            let c = prefill_boundary_cap(&seq, 1024, EOT).cap;
            assert_eq!(c, 1024.min(seq.prompt_len - pos));
            last = c;
            pos += c;
        }
        assert_eq!(last, 28_535 - 27 * 1024);
        assert!(last >= 128, "terminal chunk must not fall into tiny M<16 path, got {last}");
        // Cached prompts still split at the checkpoint.
        let mut cached = seq_at(seq.prompt_tokens, 0);
        cached.cache_prompt = true;
        let pb_c = prefill_boundary_cap(&cached, 30_000, EOT);
        assert_eq!(pb_c.cap, 28_528);
        assert!(pb_c.is_boundary && pb_c.is_turn_ckpt);
    }

    #[test]
    fn deferred_turn_ckpt_only_within_16_of_prompt_end() {
        assert_eq!(DEFERRED_TURN_CKPT_MAX_TAIL, 16);
        // No header: ckpt 592, tail 8; whole remainder (100) fits budget 128.
        let seq = seq_at(vec![10u32; 600], 500);
        let pb = prefill_boundary_cap(&seq, 128, EOT);
        assert!(pb.is_turn_ckpt);
        assert_eq!(deferred_turn_ckpt_pos(&seq, &pb, 128, EOT), Some(592));
        // Remainder exceeding the budget must stay split.
        assert_eq!(deferred_turn_ckpt_pos(&seq, &pb, 64, EOT), None);
        // HiDraft tails must be exactly ckpt tokens at save time.
        let mut hd_seq = seq_at(vec![10u32; 600], 500);
        hd_seq.hidraft_enabled = true;
        let pb_hd = prefill_boundary_cap(&hd_seq, 128, EOT);
        assert_eq!(deferred_turn_ckpt_pos(&hd_seq, &pb_hd, 128, EOT), None);
        // Uncached prompts never checkpoint.
        let mut no_cache = seq_at(vec![10u32; 600], 500);
        no_cache.cache_prompt = false;
        let pb_nc = prefill_boundary_cap(&no_cache, 128, EOT);
        assert_eq!(deferred_turn_ckpt_pos(&no_cache, &pb_nc, 128, EOT), None);
        // Tail 16 defers; at 609 tokens the checkpoint itself advances
        // to 608 (tail 1), so it defers too -- tail >16 only arises
        // with a generation header, covered below.
        let seq16 = seq_at(vec![10u32; 608], 500);
        let pb16 = prefill_boundary_cap(&seq16, 128, EOT);
        assert_eq!(deferred_turn_ckpt_pos(&seq16, &pb16, 128, EOT), Some(592));
        let seq609 = seq_at(vec![10u32; 609], 500);
        let pb609 = prefill_boundary_cap(&seq609, 128, EOT);
        assert_eq!(deferred_turn_ckpt_pos(&seq609, &pb609, 128, EOT), Some(608));
        // Generation header: ckpt 1168, tail 22 -- keep the split.
        let mut hdr = vec![10u32; 1190];
        hdr[1184] = EOT;
        hdr[1185..].copy_from_slice(&[1, 2, 3, 4, 5]);
        let seq_hdr = seq_at(hdr, 1130);
        let pb_hdr = prefill_boundary_cap(&seq_hdr, 128, EOT);
        assert_eq!(deferred_turn_ckpt_pos(&seq_hdr, &pb_hdr, 128, EOT), None);
    }
}
