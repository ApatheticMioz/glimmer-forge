//! Request admission: tokenization/vision preparation, SRPF-ordered queue
//! admission with Radix prefix matching, and sequence retirement/cleanup.
use super::spec_mixed::flush_all_hidraft_pending;
use super::state::{
    admission_queue_wait_ms, build_request_timings, flush_hidraft_pending, prefix_hash_1k,
    reap_finish_reason, ActiveSeq, GenRequest, PendingRequest, ServerMetrics, StreamEvent,
};
use crate::chat::{FastJsonGuard, PromptPart};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::ffi::TokenMeta;
use super::prefill::{eot_checkpoint_positions, ensure_seq_pages};
use crate::planner::HybridDraftPlanner;
use crate::radix::{InFlightPrefix, RadixKvManager, SNAP_MIN_TOKENS};
use crate::spec::{AsyncSuffixDrafter, SpecGovernor};
use crate::tokenizer::Tokenizer;
use crate::vision::{EncodedImage, ParkedVision, VisionEncoder};
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
/// Tokenized prompt text and image placements ready for admission.
pub(super) type PreparedRequest = (Vec<u32>, Vec<(usize, Arc<EncodedImage>)>);
pub(super) use super::admission_policy::VisCache;
pub(super) const DRAFTER_RELOAD_COOLDOWN: Duration = Duration::from_secs(30);
/// Issue #30 restore accounting, in `ActiveSeq` field order (pages_resident .. h2d_ms).
type RestoreAccounting = (u32, u32, u32, u32, u32, u32, u64, u32, f64, f64, f64, f64, f64, f64);

/// Smallest prompt that enables full-history HiDraft tap capture.
/// Below this, prompts stay on the native 2,592-token DFlash ring:
/// 4K-20K requests get zero HiDraft D2H capture overhead during
/// prefill, while >=32K / 480K / 900K long-context requests keep
/// full HiDraft. `GLIMMER_HIDRAFT=0` still forces HiDraft off at
/// any length via `hidraft_allow` at the call sites.
pub(super) const HIDRAFT_MIN_PROMPT: usize = 32_768;

/// Aggregate host-RAM cap on active HiDraft tails (see `restored_hidraft_tail_cap`).
pub(super) const HIDRAFT_AGGREGATE_CAP_BYTES: usize = 12 * 1024 * 1024 * 1024;

/// Whether a DFlash reload attempt may start at `now`, given the last
/// attempt. `None` (no attempt yet, or a fresh vision swap reset it)
/// attempts immediately; a previous attempt waits the full cooldown
/// before another `DFlash2Drafter::load` call. This gates the load
/// itself, not just the warning log.
pub(super) fn drafter_reload_attempt_allowed(last_attempt: Option<Instant>, now: Instant) -> bool {
    last_attempt.is_none_or(|t| now.saturating_duration_since(t) >= DRAFTER_RELOAD_COOLDOWN)
}

/// Tail capacity for a restored HiDraft snapshot, or `None` to skip HiDraft.
/// Mirrors the cold path exactly: the full-prompt need
/// `(prompt_len + 1024) * HD_TOK_Q8_BYTES` must fit `hd_cap` (1 GiB
/// default) and `cur_hd_bytes + need` must fit the 12 GiB aggregate, and
/// the restored bytes must be exactly `matched` tokens. A long prompt
/// matching a short snapshot therefore never allocates a multi-GB tail.
pub(super) fn restored_hidraft_tail_cap(prompt_len: usize, matched: usize, hd_len: usize, hd_cap: usize, cur_hd_bytes: usize) -> Option<usize> {
    if hd_len != matched.saturating_mul(HD_TOK_Q8_BYTES) { return None; }
    let need = prompt_len.saturating_add(1024).saturating_mul(HD_TOK_Q8_BYTES);
    if need > hd_cap || cur_hd_bytes.saturating_add(need) > HIDRAFT_AGGREGATE_CAP_BYTES { return None; }
    Some(prompt_len.saturating_sub(matched).saturating_add(512).saturating_mul(HD_TOK_Q8_BYTES))
}

pub(super) fn prepare_request<'a>(
    eng: &mut GlimmerEngine,
    req: &GenRequest,
    tok: &Tokenizer,
    vision: Option<&VisionEncoder>,
    parked_vision: &mut Option<ParkedVision>,
    mmproj_swap_path: Option<&std::path::Path>,
    draft_swap_cfg: Option<(&'a std::path::Path, usize)>,
    dflash_swapped: &mut Option<(&'a std::path::Path, usize)>,
    drafter_reload_pending: &mut bool,
    drafter_reload_last_attempt: &mut Option<Instant>,
    drafter: &mut Option<DFlash2Drafter>,
    active: &mut [ActiveSeq],
    free_df: &mut Vec<usize>,
    rkv: &mut RadixKvManager,
    vis_cache: &mut VisCache,
    img_start_id: u32,
    img_end_id: u32,
) -> Result<PreparedRequest> {
    let mut text_chunks = Vec::new();
    let mut all_tokens: Vec<u32> = Vec::new();
    let mut vis_images = Vec::new();
    let mut first_chunk = true;

    for part in &req.prompt_parts {
        match part {
            PromptPart::TextChunk(s) => {
                text_chunks.push(s.clone());
            }
            PromptPart::ImageBytes(bytes) => {
                if !text_chunks.is_empty() {
                    let ids = tok.encode_chunks_cached(&text_chunks, first_chunk);
                    first_chunk = false;
                    all_tokens.extend_from_slice(&ids);
                    text_chunks.clear();
                }
                let h = xxhash_rust::xxh3::xxh3_64(bytes);
                let enc = if let Some(cached) = vis_cache.get(h) {
                    cached
                } else if let Some(vis) = vision {
                    let e = Arc::new(vis.encode_image_bytes(bytes, 896 * 896)?);
                    vis_cache.insert(h, e.clone());
                    e
                } else if let Some(pv) = parked_vision.as_mut() {
                    // DFlash-swap fallback: if parked vision is not already on
                    // GPU and `free < weight_bytes() + 256 MiB`, clear cached
                    // decode graphs and re-check; only if still tight, drop
                    // DFlash once for the entire waiting batch so concurrent
                    // requests and multi-image prompts amortize one upload and
                    // at most one DFlash reload in `admit_waiting`.
                    let need_bytes = pv.weight_bytes().saturating_add(256 * 1024 * 1024);
                    let free_vram = || crate::cuda::vram_info().map(|(f, _)| f).unwrap_or(0);
                    let mut tight = !pv.is_on_gpu() && free_vram() < need_bytes;
                    if tight {
                        eng.clear_graphs();
                        tight = free_vram() < need_bytes;
                    }
                    if tight && dflash_swapped.is_none() {
                        if let Some((dpath, dslots)) = draft_swap_cfg.filter(|_| drafter.is_some()) {
                            // Drain in-flight work before freeing the
                            // drafter's VRAM.
                            eng.stream.sync()?;
                            // The sync above makes the capture D2H
                            // complete, so flush pending HiDraft rows
                            // into hidraft_tail (sync_stream=false)
                            // BEFORE dropping the drafter and before
                            // reset_hidraft_slot_state() below drops
                            // hidraft_pending_bytes.
                            if let Err(e) =
                                flush_all_hidraft_pending(eng, drafter.as_ref(), active, false)
                            {
                                tracing::warn!(
                                    "ParkedVisionSwap: flush hidraft pending before DFlash drop failed: {e}"
                                );
                            }
                            drop(drafter.take());
                            *drafter_reload_pending = true;
                            *drafter_reload_last_attempt = None;
                            for s in active.iter_mut() {
                                if s.dflash_slot.is_some() {
                                    s.dflash_slot = None;
                                    s.df_ring_start = s.pos;
                                    s.df_taps_seeded = 0;
                                    s.df_ring_seeded = 0;
                                }
                                s.reset_hidraft_slot_state();
                            }
                            // Keep slots out of `free_df` until the drafter is
                            // successfully reloaded in `admit_waiting`.
                            free_df.clear();
                            rkv.clear_dflash_bindings();
                            *dflash_swapped = Some((dpath, dslots));
                            tracing::info!(
                                "ParkedVisionSwap: temporarily dropped DFlash drafter ({} slots) to load parked vision with headroom",
                                dslots
                            );
                        }
                    }
                    let e = Arc::new(pv.on_gpu(&eng.stream)?.encode_image_bytes(bytes, 896 * 896)?);
                    vis_cache.insert(h, e.clone());
                    e
                } else if let Some(mp) = mmproj_swap_path {
                    // When free VRAM is tight (< 2.45 GiB) and DFlash is resident, temporarily
                    // drop the drafter (~2.34 GiB) so the vision encoder loads with ample WDDM
                    // headroom, then reload DFlash after the image is encoded & cached!
                    let dflash_swap = draft_swap_cfg
                        .filter(|_| drafter.is_some() && crate::cuda::vram_info().map(|(f, _)| f).unwrap_or(0) < 2_450 * 1024 * 1024);
                    if let Some((_, dslots)) = dflash_swap {
                        // Sync before freeing VRAM and drop cached
                        // decode graphs (as `parked_vision` does) so
                        // the vision encoder loads with headroom.
                        eng.stream.sync()?;
                        // The sync above makes the capture D2H
                        // complete, so flush pending HiDraft rows
                        // into hidraft_tail (sync_stream=false)
                        // BEFORE dropping the drafter and before
                        // reset_hidraft_slot_state() below drops
                        // hidraft_pending_bytes.
                        if let Err(e) =
                            flush_all_hidraft_pending(eng, drafter.as_ref(), active, false)
                        {
                            tracing::warn!(
                                "VisionSwap: flush hidraft pending before DFlash drop failed: {e}"
                            );
                        }
                        eng.clear_graphs();
                        drop(drafter.take());
                        *drafter_reload_pending = true;
                        *drafter_reload_last_attempt = None;
                        for s in active.iter_mut() {
                            if s.dflash_slot.is_some() {
                                s.dflash_slot = None;
                                s.df_ring_start = s.pos;
                                s.df_taps_seeded = 0;
                                s.df_ring_seeded = 0;
                            }
                            s.reset_hidraft_slot_state();
                        }
                        // Same invariant as ParkedVisionSwap: slots return
                        // to `free_df` only after a successful reload.
                        free_df.clear();
                        rkv.clear_dflash_bindings();
                        tracing::info!(
                            "VisionSwap: temporarily dropped DFlash drafter ({} slots) to load mmproj with headroom",
                            dslots
                        );
                    }
                    let encoded = (|| -> Result<Arc<EncodedImage>> {
                        let vis_tmp = VisionEncoder::load(mp)?;
                        let e = Arc::new(vis_tmp.encode_image_bytes(bytes, 896 * 896)?);
                        drop(vis_tmp);
                        Ok(e)
                    })();
                    if let Some((dpath, dslots)) = dflash_swap {
                        // A failed reload must not discard a successful
                        // vision encode: keep `drafter_reload_pending`
                        // set so `admit_waiting` retries when idle, and
                        // fall through to the encoded result below.
                        match DFlash2Drafter::load(dpath, dslots) {
                            Ok(reloaded) => {
                                *drafter = Some(reloaded);
                                *drafter_reload_pending = false;
                                *drafter_reload_last_attempt = None;
                                free_df.extend((0..dslots).rev());
                                tracing::info!("VisionSwap: reloaded DFlash drafter ({} slots) after vision encode", dslots);
                            }
                            Err(e) => {
                                // Start the cooldown from this attempt
                                // so the idle retry does not re-load
                                // immediately on the next loop tick.
                                *drafter_reload_last_attempt = Some(Instant::now());
                                tracing::warn!(
                                    "VisionSwap: failed to reload DFlash drafter ({} slots): {} (retry pending when idle)",
                                    dslots,
                                    e
                                );
                            }
                        }
                    }
                    let e = encoded?;
                    vis_cache.insert(h, e.clone());
                    e
                } else {
                    anyhow::bail!("vision encoder not loaded (pass --mmproj)");
                };
                all_tokens.push(img_start_id);
                let start_pos = all_tokens.len();
                for &neg_id in &enc.token_ids {
                    all_tokens.push(neg_id as u32);
                }
                vis_images.push((start_pos, enc));
                all_tokens.push(img_end_id);
            }
        }
    }
    if !text_chunks.is_empty() {
        let ids = tok.encode_chunks_cached(&text_chunks, first_chunk);
        all_tokens.extend_from_slice(&ids);
    }
    Ok((all_tokens, vis_images))
}
pub(super) fn decode_reserve_pages(active: &[(usize, usize)], new_max_tokens: usize, has_active: bool) -> usize {
    if !has_active {
        return 0;
    }
    let active_decode_reserve: usize = active
        .iter()
        .map(|&(max_tokens, gen_len)| {
            max_tokens
                .min(8192)
                .saturating_sub(gen_len)
                .div_ceil(KV_GLOBAL_PAGE)
        })
        .sum();
    let new_decode_reserve = new_max_tokens.min(8192).div_ceil(KV_GLOBAL_PAGE);
    active_decode_reserve.saturating_add(new_decode_reserve)
}
fn victim_by_smallest_gen<'a, I>(iter: I) -> Option<usize>
where
    I: Iterator<Item = (usize, &'a ActiveSeq)>,
{
    iter.min_by_key(|(_, s)| (s.gen_tokens.len(), std::cmp::Reverse(s.req_id)))
        .map(|(i, _)| i)
}

/// Index of the KV-OOM victim in a mixed batch: prefer decoders
/// (`prefill_done`) over prefillers, since a prefiller has
/// `gen_tokens.len() == 0` and would otherwise always be evicted.
/// Within the preferred pool, pick the smallest generated length
/// (newest `req_id` on ties); fall back to all of `active` when no
/// sequence has finished prefill.
pub(super) fn batched_decode_oom_victim_index(active: &[ActiveSeq]) -> usize {
    victim_by_smallest_gen(active.iter().enumerate().filter(|(_, s)| s.prefill_done))
        .or_else(|| victim_by_smallest_gen(active.iter().enumerate()))
        .unwrap_or(0)
}

/// On a batched decode failure, isolate KV OOM to a single active sequence when peers remain so one
/// short-headroom sequence never kills the entire batch. Non-OOM errors (or a sole sequence) still
/// finish all remaining sequences with the error.
pub(super) fn isolate_batched_decode_error(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    metrics: &ServerMetrics,
    label: &str,
    e: &anyhow::Error,
) {
    let msg = e.to_string();
    if msg.contains("KV OOM") && active.len() > 1 {
        // Evict one decoder (`prefill_done`) with the smallest generated
        // length (newest req_id on ties), falling back to all of `active`
        // only when no decoder is present; never evict an innocent
        // prefiller in a mixed batch.
        let victim = batched_decode_oom_victim_index(active);
        tracing::error!(
            "{} on req {}: {} (isolating to this sequence only)",
            label,
            active[victim].req_id,
            msg
        );
        // Flag errored BEFORE finish_seq so the victim never caches
        // into RadixKvManager and never emits Done after Error.
        active[victim].errored = true;
        let _ = active[victim]
            .tx
            .send(StreamEvent::Error(format!("{}: {}", label, msg)));
        finish_seq(eng, drafter, rkv, active, victim, free_swa, free_df, "error", metrics);
        return;
    }
    while !active.is_empty() {
        let idx = active.len() - 1;
        active[idx].errored = true;
        let _ = active[idx]
            .tx
            .send(StreamEvent::Error(format!("{}: {}", label, msg)));
        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
    }
}

/// True when a finished sequence's final stop token (`seq.anchor`, e.g. EOS /
/// `<|eot|>`) has not yet been forwarded through the target to refresh the
/// drafter ring before `RadixKvManager::insert_prefix` snapshots it.
pub(super) fn needs_final_stop_tap_flush(
    seq: &ActiveSeq,
    has_drafter: bool,
    max_ctx: usize,
) -> bool {
    has_drafter
        && seq.prefill_done
        && !seq.errored
        && seq.stopped_by_emit
        && seq.dflash_slot.is_some()
        && seq.df_taps_seeded > 0
        && seq.hidraft_staged_len == 0
        && seq.history.len() == seq.pos
        && seq.pos + 1 < max_ctx
        && seq.history.len() + 1 >= SNAP_MIN_TOKENS
}

/// Whether `finish_seq` may cache the `history` prefix into
/// `RadixKvManager`. Requires exact `pos == history.len()` parity: a
/// mid-burst EOS in `spec_batch` advances `pos` by the full verified
/// `n_keep` while `history` stops at the stopping token, so the
/// SWA/DFlash ring holds post-EOS speculative rows that must not be
/// snapshotted against a shorter history. Errored sequences never cache.
pub(super) fn should_cache_finish_prefix(seq: &ActiveSeq) -> bool {
    seq.cache_prompt
        && seq.prefill_done
        && !seq.errored
        && seq.pos == seq.history.len()
        && seq.history.len() >= SNAP_MIN_TOKENS
}

/// `finish_seq` must never emit `StreamEvent::Done` for an errored
/// sequence: the caller already sent `StreamEvent::Error`.
pub(super) fn should_emit_done(seq: &ActiveSeq) -> bool {
    !seq.errored
}
pub(super) fn finish_seq(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    reason: &str,
    metrics: &ServerMetrics,
) {
    let mut seq = active.swap_remove(idx);
    // Defence in depth: `finish_seq` is only called with "error" for an
    // error termination, so flag it here too even if a caller forgot to
    // set `errored` before the call.
    if reason == "error" {
        seq.errored = true;
    }
    // Snapshot phase timings BEFORE any finish cleanup (HiDraft flush,
    // final-stop tap forward, `insert_prefix` D2H): decode time must be
    // measured to the last token, never to snapshot capture. Unreached
    // phases stay `None` rather than fabricating a boundary here.
    let t_finish = Instant::now();
    seq.t_finish = Some(t_finish);
    let timings = build_request_timings(&seq, t_finish, metrics);
    // Flush pending HiDraft BEFORE any `hidraft_staged_len` check below
    // (`needs_final_stop_tap_flush` and the insert gate). The flush itself
    // no-ops when `hidraft_pending_bytes == 0`.
    if let Some(df) = drafter {
        let _ = flush_hidraft_pending(eng, df, &mut seq, true);
    }
    rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);

    // End-of-reply drafter tap freshness: when the final stop token (`anchor`)
    // was emitted without a target forward (e.g. bonus token hitting EOS/EOT),
    // run one context-only M=1 target pass and inject its tap before caching
    // so multi-turn follow-ups never draft from stale ring rows.
    if needs_final_stop_tap_flush(&seq, drafter.is_some(), metrics.max_ctx) {
        if let (Some(df), Some(dslot)) = (drafter, seq.dflash_slot) {
            if ensure_seq_pages(eng, rkv, &mut seq, 2, metrics.max_ctx).is_ok() {
                let meta = [TokenMeta {
                    pos: seq.pos as i32,
                    kv_pos: seq.pos as i32,
                    kv_len: (seq.pos + 1) as i32,
                    page_off: 0,
                    swa_slot: seq.swa_slot as i32,
                    tree_base_kv: -1,
                    tree_mask: 0,
                }];
                if eng
                    .forward_step_ex(&[seq.anchor as i32], &meta, &seq.page_tbl, seq.pos + 1, 0, true, true)
                    .is_ok()
                    && df
                        .inject_taps(eng.scratch.taps_buf.ptr, &[seq.pos as i32], &[dslot as i32], eng.stream.raw)
                        .is_ok()
                {
                    seq.history.push(seq.anchor);
                    seq.pos += 1;
                    seq.df_taps_seeded += 1;
                    // `inject_taps` always writes `df.ring_k`/`df.ring_v`.
                    seq.df_ring_seeded += 1;
                }
            }
        }
    }

    // Cache full multi-turn history (including the generated assistant reply)
    // >= SNAP_MIN_TOKENS as a non-kept snapshot so it sits alongside any
    // pre-`<|eot|>` turn checkpoint or system-prompt boundary without clearing `keep`.
    // Skip a degraded snap when no drafter was passed and the history barely
    // exceeds the prompt: a turn checkpoint already holds this prefix, and a
    // drafter-less insert would only shadow that DFlash/HiDraft checkpoint.
    let skip_degraded_snap = seq.turn_ckpt_saved
        && drafter.is_none()
        && seq.history.len() <= seq.prompt_len + 16;
    if !skip_degraded_snap && should_cache_finish_prefix(&seq) {
        let _ = rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_ring_seeded > 0 && seq.hidraft_staged_len == 0 { drafter } else { None },
            &seq.history,
            &seq.page_tbl,
            seq.swa_slot,
            seq.dflash_slot.unwrap_or(0),
            None,
            eng.stream.raw,
        );
    }
    rkv.release_pages(&mut eng.kv, &seq.page_tbl);
    free_swa.push(seq.swa_slot);
    if let Some(d) = seq.dflash_slot {
        free_df.push(d);
    }
    let ttft_ms = timings.ttft_ms.unwrap_or(0.0);
    let gen_ms = timings.decode_ms.unwrap_or(0.0);
    let draft_n_accepted = seq.gen_tokens.len().saturating_sub(seq.decode_steps.max(1));
    // A "stop" reported for a closed client channel is a disconnect.
    let finish_reason = if reason == "stop" && seq.tx.is_closed() {
        "cancelled"
    } else {
        reason
    };
    // Flush held trailing multibyte bytes unconditionally (also on errored seqs, which previously
    // dropped dangling bytes silently); Done is still sent only if !errored.
    seq.emit_utf8_tail();
    if should_emit_done(&seq) {
        let logprobs = if seq.logprobs_top_n.is_some() {
            Some(seq.logprobs)
        } else {
            None
        };
        let _ = seq.tx.send(StreamEvent::Done {
            prompt_tokens: seq.prompt_len,
            cached_tokens: seq.cached_len,
            completion_tokens: seq.gen_tokens.len(),
            ttft_ms,
            gen_ms,
            draft_n_accepted,
            finish_reason: finish_reason.to_string(),
            logprobs,
            timings: Box::new(timings),
        });
    }
    metrics.active_seqs.store(active.len() as u64, Ordering::Relaxed);
}

/// Spawn deferred SuffixDrafterV5 instances for sequences admitted while
/// active.len() > 32: only once prefill_done, using the stored prompt.
pub(super) fn spawn_deferred_suffixes(active: &mut [ActiveSeq], tok: &Arc<Tokenizer>) {
    for seq in active.iter_mut() {
        if seq.suffix.is_none() && seq.prefill_done && seq.prompt_len >= 24 {
            seq.suffix = Some(AsyncSuffixDrafter::spawn(&seq.prompt_tokens, tok.clone()));
        }
    }
}
pub(super) fn admit_waiting(
    eng: &mut GlimmerEngine,
    drafter: &mut Option<DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    waiting: &mut VecDeque<PendingRequest>,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    vis_cache: &mut VisCache,
    req_rx: &mut mpsc::Receiver<GenRequest>,
    tok: &Arc<Tokenizer>,
    vision: Option<&VisionEncoder>,
    parked_vision: &mut Option<ParkedVision>,
    mmproj_swap_path: Option<&std::path::Path>,
    draft_swap_ref: Option<(&std::path::Path, usize)>,
    img_start_id: u32,
    img_end_id: u32,
    metrics: &ServerMetrics,
    drafter_reload_pending: &mut bool,
    drafter_reload_last_attempt: &mut Option<Instant>,
    shutdown: &std::sync::atomic::AtomicBool,
) -> bool {
    if shutdown.load(std::sync::atomic::Ordering::SeqCst) {
        super::shutdown::reject_pending_on_shutdown(waiting, req_rx); return false;
    }
    // Retry a DFlash reload that failed after a vision swap, but only
    // when the scheduler is idle (0 active seqs) and no drafter is
    // resident, so admission below can pick up draft slots again.
    if *drafter_reload_pending
        && drafter.is_none()
        && active.is_empty()
        && drafter_reload_attempt_allowed(*drafter_reload_last_attempt, Instant::now())
    {
        match draft_swap_ref {
            Some((dpath, dslots)) => {
                // Record the attempt before loading so a failure
                // starts the cooldown immediately; the warning is
                // therefore also throttled by the same gate.
                *drafter_reload_last_attempt = Some(Instant::now());
                match DFlash2Drafter::load(dpath, dslots) {
                    Ok(reloaded) => {
                        *drafter = Some(reloaded);
                        *drafter_reload_pending = false;
                        *drafter_reload_last_attempt = None;
                        free_df.extend((0..dslots).rev());
                        tracing::info!(
                            "DFlash reload retry: reloaded drafter ({} slots) while idle",
                            dslots
                        );
                    }
                    Err(e) => {
                        tracing::warn!(
                            "DFlash reload retry failed ({} slots): {} (retry pending when idle)",
                            dslots,
                            e
                        );
                    }
                }
            }
            None => {
                *drafter_reload_pending = false;
                *drafter_reload_last_attempt = None;
            }
        }
    }
    let mut dflash_swapped: Option<(&std::path::Path, usize)> = None;
    // 1. Drain newly arrived requests when completely idle. Polling
    // `try_recv` (not `blocking_recv`) lets `shutdown_and_join` wake us.
    if active.is_empty() && waiting.is_empty() {
        loop {
            if shutdown.load(std::sync::atomic::Ordering::SeqCst) { return true; }
            match req_rx.try_recv() {
                Ok(req) if !req.tx.is_closed() => {
                    match prepare_request(&mut *eng, &req, tok, vision, parked_vision, mmproj_swap_path, draft_swap_ref, &mut dflash_swapped, drafter_reload_pending, drafter_reload_last_attempt, drafter, active, free_df, rkv, vis_cache, img_start_id, img_end_id) {
                        Ok((ptoks, vimgs)) => { let t_prep_done = Instant::now(); waiting.push_back((req, ptoks, vimgs, Instant::now(), t_prep_done)); }
                        Err(e) => { let _ = req.tx.send(StreamEvent::Error(format!("{}", e))); }
                    }
                    break;
                }
                Ok(_) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => return true,
                Err(mpsc::error::TryRecvError::Empty) => std::thread::sleep(std::time::Duration::from_millis(2)),
            }
        }
    }
    while let Ok(req) = req_rx.try_recv() {
        if req.tx.is_closed() {
            continue;
        }
        match prepare_request(&mut *eng, &req, tok, vision, parked_vision, mmproj_swap_path, draft_swap_ref, &mut dflash_swapped, drafter_reload_pending, drafter_reload_last_attempt, drafter, active, free_df, rkv, vis_cache, img_start_id, img_end_id) {
            Ok((ptoks, vimgs)) => { let t_prep_done = Instant::now(); waiting.push_back((req, ptoks, vimgs, Instant::now(), t_prep_done)); }
            Err(e) => { let _ = req.tx.send(StreamEvent::Error(format!("{}", e))); }
        }
    }
    // Pure queue wait ends before parked-vision release, restore, and page allocation.
    let admission_start = Instant::now();
    // All waiting images are encoded: release GPU buffers before the next model
    // step, then reload DFlash once if any request in this batch swapped it out.
    if let Some(pv) = parked_vision.as_mut() {
        pv.release();
    }
    if let Some((dpath, dslots)) = dflash_swapped {
        match DFlash2Drafter::load(dpath, dslots) {
            Ok(reloaded) => {
                *drafter = Some(reloaded);
                *drafter_reload_pending = false;
                *drafter_reload_last_attempt = None;
                free_df.extend((0..dslots).rev());
                tracing::info!(
                    "ParkedVisionSwap: reloaded DFlash drafter ({} slots) after parked vision encode",
                    dslots
                );
            }
            Err(e) => {
                // Keep the pending flag set: the idle retry at the top
                // of the next `admit_waiting` call can restore speculation.
                // A fresh vision swap just finished, so reset the
                // cooldown: the first idle retry attempts immediately,
                // and its own failure starts the 30s cooldown.
                *drafter_reload_pending = true;
                *drafter_reload_last_attempt = None;
                tracing::error!(
                    "ParkedVisionSwap: failed to reload DFlash drafter ({} slots): {} (retry pending when idle)",
                    dslots,
                    e
                );
            }
        }
    }

    // 2. Admit waiting requests into free SWA slots (with 16-tok CoW Radix restore + in-flight dedup!)
    let mut deferred = VecDeque::new();
    let mut skipped_for_room = 0usize;
    let mut oldest_room_wait = Duration::ZERO;
    while let Some((req, ptoks, vimgs, t_queue_enter, t_prep_done)) = waiting.pop_front() {
        // Reject prompts that cannot fit even 1 token inside max_ctx immediately (never hang!)
        if ptoks.len() >= metrics.max_ctx {
            let _ = req.tx.send(StreamEvent::Error(format!(
                "prompt length {} exceeds max_ctx {}",
                ptoks.len(), metrics.max_ctx
            )));
            continue;
        }
        if free_swa.is_empty() || active.len() >= eng.kv.max_swa_slots {
            deferred.push_back((req, ptoks, vimgs, t_queue_enter, t_prep_done));
            continue;
        }
        // Drop cancelled requests early
        if req.tx.is_closed() {
            continue;
        }
        // Re-plan the answer reserve against the effective output budget:
        // min(requested max_tokens, remaining context after the prompt).
        let (effective_reasoning_limit, effective_close_tokens) = match crate::answer_reserve::effective_plan_for_request(
            req.max_tokens, ptoks.len(), metrics.max_ctx, req.reserve_policy, req.reasoning_limit, &req.reasoning_close_tokens,
        ) {
            Ok(plan) => plan,
            Err(msg) => { let _ = req.tx.send(StreamEvent::Error(msg)); continue; }
        };
        // Estimate prefix hit BEFORE room/in-flight checks so warm hits are
        // charged only for their uncached delta and do not HoL-block behind
        // large cold requests. Bounded lookahead + head-age guard prevent
        // starvation of large cold requests.
        if !active.is_empty() {
            let active_pairs: Vec<(usize, usize)> =
                active.iter().map(|s| (s.max_tokens, s.gen_tokens.len())).collect();
            match super::admission_policy::evaluate_admission_room(
                rkv,
                eng.kv.free_pages.len(),
                &ptoks,
                req.cache_prompt,
                req.max_tokens,
                &active_pairs,
            ) {
                super::admission_policy::RoomDecision::Admit { .. } => {}
                super::admission_policy::RoomDecision::DeferInflight { .. } => {
                    deferred.push_back((req, ptoks, vimgs, t_queue_enter, t_prep_done));
                    continue;
                }
                super::admission_policy::RoomDecision::DeferRoom { .. } => {
                    skipped_for_room += 1;
                    oldest_room_wait =
                        oldest_room_wait.max(admission_start.saturating_duration_since(t_queue_enter));
                    deferred.push_back((req, ptoks, vimgs, t_queue_enter, t_prep_done));
                    if !super::admission_policy::can_look_ahead_past_room_block(
                        skipped_for_room,
                        oldest_room_wait,
                        super::admission_policy::ADMISSION_LOOKAHEAD_CAP,
                        super::admission_policy::ADMISSION_HEAD_STARVE_LIMIT,
                    ) {
                        break;
                    }
                    continue;
                }
            }
        }
        // Per-request decision instant: right after admission_policy
        // passes (above), before restore/alloc for this request.
        let t_admit_decision = Instant::now();
        let swa_slot = free_swa.pop().unwrap();
        let df_slot = free_df.pop();

        let (mut restore_tier, mut restore_initial, mut restore_effective, mut restore_retries, mut restore_reason, mut restore_missing) = ("none", 0usize, 0usize, 0u32, "none", None);
        let (mut restore_first_unmatched, mut restore_first_unmatched_tok, mut restore_deepest_match) = (None, None, None);
        let (mut restore_stop_reason, mut restore_deepest_usable, mut restore_deepest_usable_tokens, mut restore_eviction_id) = (None, None, 0usize, None);
        let mut restore_accounting: RestoreAccounting = (0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let mut restore_ext = super::state::RestoreExtras::default();
        let (mut t_restore_start, mut t_restore_done): (Option<Instant>, Option<Instant>) = (None, None);
        let (matched, mut page_tbl, df_restored, hd_restored) = if req.cache_prompt {
            crate::cuda::set_request_phase(req.id, "restore");
            let restore_start = Instant::now();
            t_restore_start = Some(restore_start);
            match rkv.match_and_restore(
                &mut eng.kv,
                if df_slot.is_some() { drafter.as_ref() } else { None },
                &ptoks,
                swa_slot,
                df_slot.unwrap_or(0),
                eng.stream.raw,
            ) {
                Ok(outcome) => {
                    t_restore_done = Some(Instant::now());
                    restore_tier = outcome.report.tier;
                    restore_initial = outcome.report.initial_structural_tokens;
                    restore_effective = outcome.report.effective_tokens;
                    restore_retries = outcome.report.retries;
                    restore_reason = outcome.report.reason;
                    restore_missing = outcome.report.missing_page_idx;
                    restore_first_unmatched = outcome.report.first_unmatched_page_idx; restore_first_unmatched_tok = outcome.report.first_unmatched_token_pos;
                    restore_deepest_match = outcome.report.deepest_matching_page_idx; restore_stop_reason = outcome.report.structural_stop_reason;
                    restore_deepest_usable = outcome.report.deepest_usable_page_idx; restore_deepest_usable_tokens = outcome.report.deepest_usable_tokens; restore_eviction_id = outcome.report.eviction_id;
                    restore_ext = super::state::RestoreExtras::from_report(&outcome.report);
                    let rp = &outcome.report;
                    restore_accounting = (rp.pages_resident, rp.pages_ram, rp.pages_disk,
                        rp.pages_pending_disk, rp.pages_deferred, rp.pages_dead, rp.bytes_spilled,
                        rp.pages_attempted, rp.scan_ms, rp.snap_resolve_ms, rp.alloc_ms, rp.ram_ms,
                        rp.disk_ms, rp.h2d_ms);
                    (outcome.matched_tokens, outcome.page_tbl, outcome.df_restored, outcome.hd_restored)
                }
                Err(e) => {
                    free_swa.push(swa_slot);
                    if let Some(d) = df_slot { free_df.push(d); }
                    let _ = req.tx.send(StreamEvent::Error(format!("radix error: {}", e)));
                    continue;
                }
            }
        } else {
            (0, Vec::new(), false, None)
        };

        let matched = super::state::clamp_restored_prefix(ptoks.len(), matched);
        let need_initial_pages = (ptoks.len() + 1).div_ceil(KV_GLOBAL_PAGE);
        let extra_needed = need_initial_pages.saturating_sub(page_tbl.len());
        match rkv.alloc_pages(&mut eng.kv, extra_needed) {
            Ok(extra) => page_tbl.extend_from_slice(&extra),
            Err(e) => {
                rkv.release_pages(&mut eng.kv, &page_tbl);
                free_swa.push(swa_slot);
                if let Some(d) = df_slot { free_df.push(d); }
                if active.is_empty() {
                    let _ = req.tx.send(StreamEvent::Error(format!("KV OOM admitting request: {}", e)));
                    continue;
                }
                skipped_for_room += 1;
                oldest_room_wait =
                    oldest_room_wait.max(admission_start.saturating_duration_since(t_queue_enter));
                deferred.push_back((req, ptoks, vimgs, t_queue_enter, t_prep_done));
                if !super::admission_policy::can_look_ahead_past_room_block(
                    skipped_for_room,
                    oldest_room_wait,
                    super::admission_policy::ADMISSION_LOOKAHEAD_CAP,
                    super::admission_policy::ADMISSION_HEAD_STARVE_LIMIT,
                ) {
                    break;
                }
                continue;
            }
        }

        // Register in-flight prefix checkpoints (every 1024 tok + final EOT boundary) for concurrent swarm dedup!
        if req.cache_prompt && ptoks.len() - matched >= 256 {
            let keys = rkv.chained_page_keys(&ptoks);
            let mut cps = Vec::new();
            for (i, key) in keys.iter().enumerate() {
                let off = (i + 1) * KV_GLOBAL_PAGE;
                if off.is_multiple_of(1024) || i + 1 == keys.len() {
                    cps.push((off, *key));
                }
            }
            rkv.in_flight.push(InFlightPrefix {
                req_id: req.id,
                prefix_hashes: cps,
            });
        }
        metrics.prompt_tokens_total.fetch_add(ptoks.len() as u64, Ordering::Relaxed);
        metrics.cached_tokens_total.fetch_add(matched as u64, Ordering::Relaxed);
        if let Err(e) = eng.kv.reset_hidraft_q_slot(swa_slot, eng.stream.raw) {
            tracing::warn!(
                "reset_hidraft_q_slot failed for swa_slot {}: {}",
                swa_slot,
                e
            );
        }

        // SuffixDrafterV5 is decoupled from dflash_slot: every sequence
        // with prompt_len >= 24 gets one (zero-GPU-cost suffix bursts for
        // all decoding slots). When active.len() > 32, defer the spawn
        // until prefill_done (spawn_deferred_suffixes) to bound threads.
        let suffix = if ptoks.len() >= 24 && active.len() <= 32 {
            Some(AsyncSuffixDrafter::spawn(&ptoks, tok.clone()))
        } else {
            None
        };
        let prompt_len = ptoks.len();
        let hidraft_allow = std::env::var("GLIMMER_HIDRAFT").ok().as_deref() != Some("0");
        let cur_hd_bytes: usize = active.iter().map(|s| s.hidraft_tail.capacity()).sum();
        let need_hd_bytes = prompt_len.saturating_add(1024).saturating_mul(HD_TOK_Q8_BYTES);
        let hd_cap = rkv.hidraft_budget_bytes();
        let (hidraft_enabled, hidraft_base, hidraft_tail) = if let Some(hd_arc) = hd_restored {
            // Same hd_cap / 12 GiB aggregate caps as the cold path
            // (restored_hidraft_tail_cap); over cap, drop HiDraft cleanly.
            match restored_hidraft_tail_cap(prompt_len, matched, hd_arc.len(), hd_cap, cur_hd_bytes) {
                Some(tail_cap) if hidraft_allow && drafter.is_some() && df_slot.is_some() && prompt_len >= HIDRAFT_MIN_PROMPT => {
                    (true, Some(hd_arc), Vec::with_capacity(tail_cap))
                }
                _ => (false, None, Vec::new()),
            }
        } else if hidraft_allow
            && drafter.is_some()
            && df_slot.is_some()
            && matched == 0
            && prompt_len >= HIDRAFT_MIN_PROMPT
            // Fresh cold tail must fit the HiDraft snap budget on its own,
            // not just the 12 GiB aggregate: `snapshot_tail` drops a tail
            // over `hd_cap`, so allocating one here would be wasted.
            && need_hd_bytes <= hd_cap
            && cur_hd_bytes.saturating_add(need_hd_bytes) <= HIDRAFT_AGGREGATE_CAP_BYTES
        {
            (true, None, Vec::with_capacity(need_hd_bytes))
        } else {
            (false, None, Vec::new())
        };
        let history = ptoks.clone();
        let prefill_start = Instant::now();
        let queue_wait_ms = admission_queue_wait_ms(t_queue_enter, t_admit_decision);
        metrics.queue_wait_ms_total.fetch_add(queue_wait_ms, Ordering::Relaxed);
        metrics.queue_wait_ms_last.store(queue_wait_ms, Ordering::Relaxed);
        let _ = req.tx.send(StreamEvent::PromptInfo { total: prompt_len, cache: matched });
        if req.return_progress && matched > 0 {
            let _ = req.tx.send(StreamEvent::PromptProgress {
                total: prompt_len,
                cache: matched,
                processed: matched,
                time_ms: 0,
            });
        }
        let p1k = prefix_hash_1k(&ptoks);
        let (first_eot_aligned, last_eot_aligned) = eot_checkpoint_positions(&ptoks, eng.cfg().eot_token_id);
        let (restore_pages_resident, restore_pages_ram, restore_pages_disk, restore_pages_pending_disk, restore_pages_deferred, restore_pages_dead, restore_bytes_spilled, restore_pages_attempted, restore_scan_ms, restore_snap_resolve_ms, restore_alloc_ms, restore_ram_ms, restore_disk_ms, restore_h2d_ms) = restore_accounting;
        active.push(ActiveSeq {
            req_id: req.id,
            swa_slot,
            dflash_slot: df_slot,
            df_ring_start: if df_restored { matched.saturating_sub(DF_RING_CAP) } else { matched },
            df_taps_seeded: if df_restored { matched.min(DF_RING_CAP) } else { 0 },
            df_ring_seeded: if df_restored { matched.min(DF_RING_CAP) } else { 0 },
            df_wait_steps: 0,
            df_tenure_steps: 0,
            df_ema: 2.5,
            hidraft_enabled,
            hidraft_base,
            hidraft_tail,
            hidraft_pending_bytes: 0,
            hidraft_pending_off: 0,
            hidraft_staged_len: 0,
            hidraft_planned_pages: Vec::new(),
            hidraft_far_staged: false,
            turn_ckpt_saved: false,
            page_tbl,
            prompt_tokens: ptoks,
            vis_images: vimgs,
            prompt_len,
            cached_len: matched,
            pos: matched,
            first_eot_aligned, last_eot_aligned,
            prefill_done: false,
            anchor: 0,
            gen_tokens: Vec::with_capacity(req.max_tokens.min(1024)),
            decode_steps: 0,
            logprobs_top_n: req.logprobs_top_n,
            logprobs: if req.logprobs_top_n.is_some() {
                Vec::with_capacity(req.max_tokens.min(1024))
            } else {
                Vec::new()
            },
            history,
            gen_text: String::new(),
            utf8_pending: Vec::new(),
            max_tokens: req.max_tokens,
            params: req.params,
            stop_strings: req.stop_strings,
            json_guard: match req.grammar.clone() {
                Some(matcher) => FastJsonGuard::from_matcher(matcher),
                None => FastJsonGuard::new(req.json_mode),
            },
            suffix,
            planner: HybridDraftPlanner::new(req.params.seed),
            gov: SpecGovernor::new(eng.backend.is_mixed()),
            tx: req.tx,
            t_submit: t_queue_enter,
            prefill_start,
            return_progress: req.return_progress,
            ignore_eos: req.ignore_eos,
            cache_prompt: req.cache_prompt,
            t_first_tok: None,
            t_http_recv: req.t_http_recv, t_prep_done: Some(t_prep_done), t_queue_enter, t_admit: admission_start, t_admit_decision: Some(t_admit_decision),
            t_restore_start, t_restore_done, t_prefill_done: None, t_last_tok: None, t_finish: None,
            prefix_hash_1k: p1k,
            restore_tier, restore_initial_structural_tokens: restore_initial, restore_effective_tokens: restore_effective,
            restore_retries, restore_reason, restore_missing_page_idx: restore_missing,
            restore_first_unmatched_page_idx: restore_first_unmatched, restore_first_unmatched_token_pos: restore_first_unmatched_tok,
            restore_deepest_matching_page_idx: restore_deepest_match, restore_structural_stop_reason: restore_stop_reason,
            restore_deepest_usable_page_idx: restore_deepest_usable, restore_deepest_usable_tokens,
            restore_eviction_id,
            restore_pages_resident, restore_pages_ram, restore_pages_disk, restore_pages_pending_disk,
            restore_pages_deferred, restore_pages_dead, restore_bytes_spilled, restore_pages_attempted,
            restore_scan_ms, restore_snap_resolve_ms, restore_alloc_ms, restore_ram_ms, restore_disk_ms, restore_h2d_ms,
            restore_ext,
            spec_proposed: 0, spec_accepted: 0, spec_steps: 0,
            seen_thinking_switch: false, started_in_thinking: req.started_in_thinking,
            reasoning_limit: effective_reasoning_limit, reasoning_close_tokens: effective_close_tokens,
            reasoning_force_idx: None, reasoning_budget_finished: false, forced_answer_tokens: 0, stop_floor: None,
            stopped_by_emit: false,
            errored: false,
            first_emitted: false,
        });
    }
    while let Some(d) = deferred.pop_back() {
        waiting.push_front(d);
    }
    // 2B. Fair dynamic draft-slot rebalance (replaces first-come promotion):
    //     reclaim prefilling/JSON/low-acceptance/aged slots and re-grant
    //     fairly. Also invoked after reap_finished in the main loop.
    let max_df_slots = drafter.as_ref().map(|d| d.max_slots).unwrap_or(0);
    // Flush unflushed HiDraft rows into hidraft_tail before any
    // reclaim/grant resets hidraft_pending_bytes.
    if active.iter().any(|s| s.hidraft_pending_bytes > 0) {
        if let Err(e) = flush_all_hidraft_pending(eng, drafter.as_ref(), active, true) {
            tracing::error!("flush hidraft pending before draft-slot rebalance error: {e}");
        }
    }
    super::draft_pool::rebalance_draft_slots(active, free_df, max_df_slots);
    metrics.active_seqs.store(active.len() as u64, Ordering::Relaxed);
    metrics.waiting_seqs.store(waiting.len() as u64, Ordering::Relaxed);
    metrics.sync_cache_stats(rkv, vis_cache.total_bytes());
    false
}

pub(super) fn reap_finished(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    metrics: &ServerMetrics,
) {
    let mut i = active.len();
    while i > 0 {
        i -= 1;
        let s = &active[i];
        let done_ctx = s.prefill_done && s.pos + 1 >= metrics.max_ctx;
        let done_len = s.prefill_done && (s.gen_tokens.len() >= s.max_tokens || done_ctx);
        let done_json = s.json_guard.enabled && s.json_guard.finished;
        let closed = s.tx.is_closed();
        let hit_stop = s.stop_suffix_matches();
        if s.stopped_by_emit || done_len || done_json || closed || hit_stop {
            let reason = reap_finish_reason(s.errored, done_len, closed, s.forced_close_without_answer());
            finish_seq(eng, drafter, rkv, active, i, free_swa, free_df, reason, metrics);
        }
    }
}
