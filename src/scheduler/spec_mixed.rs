//! Mixed-step decode dispatch and batched HiDraft pending flush helpers.

use super::admission::finish_seq;
use super::decode_plain::step_batched_decode_plain;
use super::spec_batch::{step_batched_spec, step_batched_spec_wave};
use super::spec_single::step_single_spec;
use super::state::{flush_hidraft_pending, ActiveSeq, ServerMetrics, StreamEvent};
use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use crate::dflash::{DFlash2Drafter, HD_LOCAL_TOKENS, HD_PAGE};
use crate::engine::GlimmerEngine;
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

/// D2D-pack `n_keep` tap rows from `taps_buf` at `off` to `pack_cursor`.
/// Callers pack in strictly increasing `off` order with `pack_cursor <= off`.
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
    if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
        if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + need_room > 2048 {
            if seq.hidraft_pending_bytes > 0 {
                flush_hidraft_pending(df, seq, true)?;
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

/// Move every sequence's deferred HiDraft capture into its `hidraft_tail`, waiting for the copy to finish if
/// necessary. Due before anything else captures: all sequences share one host buffer.
pub(super) fn flush_all_hidraft_pending<'a>(
    drafter: Option<&DFlash2Drafter>,
    active: impl IntoIterator<Item = &'a mut ActiveSeq>,
) -> Result<()> {
    let Some(df) = drafter else {
        return Ok(());
    };
    active.into_iter().try_for_each(|seq| flush_hidraft_pending(df, seq, true))
}

/// One decode step that also prefills. Up to 64 rows a pass takes little longer than reading the weights once, so
/// the rows that the draft trees leave free go to the waiting prompt with the fewest tokens left.
pub(super) fn decode_with_prefill_rows(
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
    let prompt = (0..active.len())
        .filter(|&i| !active[i].prefill_done)
        .min_by_key(|&i| active[i].prompt_len - active[i].pos)
        // Prompt rows of a decode pass are plain text.
        .filter(|&i| {
            let next = active[i].pos..active[i].pos + 64;
            active[i].vis_images.iter().all(|(start, enc)| *start >= next.end || start + enc.n_tokens <= next.start)
        });
    let (spec, plain): (Vec<usize>, Vec<usize>) = (0..active.len())
        .filter(|&i| active[i].prefill_done)
        .partition(|&i| can_speculate(&active[i], metrics));
    let (Some(df), Some(pidx)) = (drafter, prompt.filter(|_| !spec.is_empty() && spec.len() + plain.len() <= 16)) else {
        return decode_after_prefill_mixed(
            eng, drafter, rkv, active, free_swa, free_df, tok, eos, eot, eom, metrics, max_df_slots,
        );
    };
    if let Err(e) = step_batched_spec_wave(eng, df, rkv, active, &spec, &plain, Some(pidx), tok, eos, eot, eom, metrics) {
        tracing::error!("decode step with prefill rows failed: {}", e);
        let _ = active[pidx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
        finish_seq(eng, drafter, rkv, active, pidx, free_swa, free_df, "error", metrics);
    }
}

/// Whether the next batched step may draft for this decoding sequence.
pub(super) fn can_speculate(seq: &ActiveSeq, metrics: &ServerMetrics) -> bool {
    seq.dflash_slot.is_some() && seq.df_taps_seeded >= 1 && !seq.json_guard.enabled && seq.pos + 17 < metrics.max_ctx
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
    if let Err(e) = flush_all_hidraft_pending(drafter, active.iter_mut()) {
        tracing::error!("flush hidraft pending error: {}", e);
    }
    let dec_indices: Vec<usize> = active
        .iter()
        .enumerate()
        .filter(|(_, s)| s.prefill_done)
        .map(|(i, _)| i)
        .collect();
    if let Some(dr) = drafter.filter(|_| {
        dec_indices.len() == 1 && active[dec_indices[0]].dflash_slot.is_some()
    }) {
        let didx = dec_indices[0];
        if let Err(e) = step_single_spec(eng, dr, rkv, &mut active[didx], tok, eos, eot, eom, metrics) {
            let _ = active[didx].tx.send(StreamEvent::Error(format!("mixed spec error: {}", e)));
            finish_seq(eng, drafter, rkv, active, didx, free_swa, free_df, "error", metrics);
        }
    } else if let Some(dr) = drafter.filter(|_| {
        (2..=32).contains(&dec_indices.len()) && {
            let n_spec = dec_indices
                .iter()
                .filter(|&&i| active[i].dflash_slot.is_some() && active[i].df_taps_seeded >= 1 && !active[i].json_guard.enabled)
                .count();
            n_spec >= 1 && (n_spec * 2 >= dec_indices.len() || n_spec >= 4)
        }
    }) {
        if let Err(e) = step_batched_spec(eng, dr, rkv, active, tok, eos, eot, eom, metrics) {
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
            eng, drafter, rkv, active, &dec_indices, tok, eos, eot, eom, metrics, max_df_slots,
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
