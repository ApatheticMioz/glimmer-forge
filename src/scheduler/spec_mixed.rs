//! Mixed-step decode dispatch and batched HiDraft pending flush helpers.

use super::admission::{finish_seq, isolate_batched_decode_error};
use super::decode_plain::step_batched_decode_plain;
use super::spec_batch::step_batched_spec;
use super::spec_single::step_single_spec;
use super::state::{flush_hidraft_pending, ActiveSeq, ServerMetrics, StreamEvent};
use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::GlimmerEngine;
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

/// D2D-pack `n_keep` tap rows from `taps_buf` at `off` to `pack_cursor`.
/// Callers pack in strictly increasing `off` order with `pack_cursor <= off`.
/// No-op when `pack_cursor == off` or `n_keep == 0` (no D2D issued); a
/// non-overlapping range uses one bulk memcpy, an overlapping range one row at a time.
pub(super) fn pack_tap_rows(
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

pub(super) fn try_suffix_for_limit(seq: &mut ActiveSeq, max_per_stream: usize, k_draft: usize) -> Option<Vec<u32>> {
    let sf = seq.suffix.as_mut()?;
    let max_d = max_per_stream.saturating_sub(1);
    for want in [max_d, 15, k_draft.saturating_sub(1)] {
        if want >= 4 && want <= max_d {
            if let Some(d) = sf.try_draft(&seq.history, seq.anchor, want) {
                return Some(d);
            }
        }
    }
    None
}

pub(super) fn prepare_hidraft_ctx(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    seq: &mut ActiveSeq,
    need_room: usize,
) -> Result<(usize, usize, usize)> {
    let dslot = seq.dflash_slot.unwrap();
    // Stay purely in the native ring below DF_RING_CAP - 128 (2,464): HiDraft
    // scoring/staging syncs and H2D would otherwise bubble every short wave.
    if seq.hidraft_enabled && seq.pos >= DF_RING_CAP - 128 {
        if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + need_room > DF_RING_CAP - 32 {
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
            return Ok((seq.hidraft_staged_len, seq.hidraft_staged_len, 0));
        }
    }
    Ok((seq.pos, seq.pos, seq.df_ring_start))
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

/// Indices ready to decode: prefill finished and not errored. An errored
/// sequence must never get an extra decode step before `reap_finished`.
pub(super) fn decodable_indices(active: &[ActiveSeq]) -> Vec<usize> {
    active.iter().enumerate()
        .filter(|(_, s)| s.prefill_done && !s.errored)
        .map(|(i, _)| i).collect()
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
    let dec_indices = decodable_indices(active);
    if let Some(dr) = drafter.filter(|_| {
        dec_indices.len() == 1
            && !active[dec_indices[0]].reasoning_force_active()
            && active[dec_indices[0]].dflash_slot.is_some()
    }) {
        let didx = dec_indices[0];
        if let Err(e) = step_single_spec(eng, dr, rkv, &mut active[didx], tok, eos, eot, eom, metrics) {
            let _ = active[didx].tx.send(StreamEvent::Error(format!("mixed spec error: {}", e)));
            active[didx].errored = true;
            finish_seq(eng, drafter, rkv, active, didx, free_swa, free_df, "error", metrics);
        }
    } else if let Some(dr) = drafter.filter(|_| {
        (2..=32).contains(&dec_indices.len()) && {
            let n_spec = dec_indices
                .iter()
                .filter(|&&i| {
                    !active[i].reasoning_force_active()
                        && active[i].dflash_slot.is_some()
                        && active[i].df_taps_seeded >= 1
                })
                .count();
            n_spec >= 1 && (n_spec * 2 >= dec_indices.len() || n_spec >= 4)
        }
    }) {
        if let Err(e) = step_batched_spec(eng, dr, rkv, active, tok, eos, eot, eom, metrics) {
            tracing::error!("mixed batched spec error: {}", e);
            // Isolate a single-sequence KV OOM to its victim instead of
            // killing every healthy peer decoder in the batch. The
            // helper sets `errored = true` before each `finish_seq`.
            isolate_batched_decode_error(
                eng, drafter, rkv, active, free_swa, free_df, metrics,
                "mixed batched spec error", &e,
            );
        }
    } else if !dec_indices.is_empty() {
        if let Err(e) = step_batched_decode_plain(
            eng, drafter, rkv, active, &dec_indices, tok, eos, eot, eom, metrics, max_df_slots,
        ) {
            tracing::error!("mixed decode error: {}", e);
            isolate_batched_decode_error(
                eng, drafter, rkv, active, free_swa, free_df, metrics,
                "decode error", &e,
            );
        }
    }
}
