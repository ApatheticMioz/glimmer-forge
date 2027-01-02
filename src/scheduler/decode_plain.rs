//! Pure continuous batched decode (no speculation).

use super::admission::finish_seq;
use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::prefill::{ensure_seq_pages, sample_with_guard};
use super::spec_mixed::flush_all_hidraft_pending;
use super::state::{ActiveSeq, ServerMetrics, StreamEvent};
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use anyhow::Result;
use std::sync::atomic::Ordering;

pub(super) fn prepare_plain_decode(
    eng: &mut GlimmerEngine,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    drafter: Option<&DFlash2Drafter>,
    metrics: &ServerMetrics,
) -> Vec<usize> {
    // High-concurrency Continuous Batching (N=1..128): ensure pages per seq so 1 OOM never kills healthy peers
let mut dec_idx: Vec<usize> = Vec::with_capacity(active.len());
let mut oom_drop: Vec<usize> = Vec::new();
for (idx, seq) in active.iter_mut().enumerate() {
    if let Err(e) = ensure_seq_pages(eng, rkv, seq, 2, metrics.max_ctx) {
        tracing::error!("seq {} decode KV OOM (evicting only this seq): {}", seq.req_id, e);
        oom_drop.push(idx);
    } else {
        dec_idx.push(idx);
    }
}
if !oom_drop.is_empty() {
    for &idx in oom_drop.iter().rev() {
        active[idx].errored = true;
        let _ = active[idx].tx.send(StreamEvent::Error("KV pool exhausted during decode".into()));
        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
    }
    dec_idx = (0..active.len()).collect();
}
    dec_idx
}

pub(super) fn step_batched_decode_plain(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    indices: &[usize],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
    max_df_slots: usize,
) -> Result<()> {
    if let Some(&i) = indices.first() {
        crate::cuda::set_request_phase(active[i].req_id, "decode");
    }
    crate::cuda::trace_operation("launch", "batched_decode_plain");
    for &idx in indices {
        ensure_seq_pages(eng, rkv, &mut active[idx], 2, metrics.max_ctx)?;
    }
    let m = indices.len();
    let mut toks_i32 = Vec::with_capacity(m);
    let mut meta = Vec::with_capacity(m);
    let mut flat_ptbl = Vec::new();
    let mut max_kv = 0usize;

    for &idx in indices {
        let seq = &active[idx];
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        toks_i32.push(seq.anchor as i32);
        meta.push(TokenMeta {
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
    // Guard the flat page table against the device staging capacity
    // (both pf slots) before any H2D copy can overflow it.
    let ptbl_cap = eng
        .scratch
        .page_tbl_dev
        .bytes
        .min(eng.scratch.page_tbl_dev_b.bytes)
        / 4;
    if flat_ptbl.len() > ptbl_cap {
        anyhow::bail!(
            "flat_ptbl {} entries exceeds page_tbl_dev capacity {}",
            flat_ptbl.len(),
            ptbl_cap
        );
    }

    // Only capture DFlash taps when active concurrency <= max_df_slots (zero wasted tap overhead at N > draft_slots!)
    let need_taps = drafter.is_some()
        && active.len() <= max_df_slots
        && indices.iter().any(|&idx| active[idx].dflash_slot.is_some());
    // ONE 52-layer forward pass for all `m` tokens: at `m <= max_logit_rows`
    // (64) this takes the existing CUDA Graph path unchanged; above it the
    // engine runs the layers once and chunks only the lm_head/top-k tail
    // (`enqueue_lm_head_slice`, zero extra VRAM).
    let need_lse = indices.iter().any(|&idx| active[idx].logprobs_top_n.is_some());
    let (ti, tv) = if m > eng.scratch.max_logit_rows {
        eng.forward_step_all_logits(&toks_i32, &meta, &flat_ptbl, max_kv, need_taps, need_lse)?
    } else {
        eng.forward_step_ex_with_lse(
            &toks_i32,
            &meta,
            &flat_ptbl,
            max_kv,
            m,
            true,
            need_taps,
            need_lse,
        )?
    };
    flush_all_hidraft_pending(eng, drafter, active, false)?;
    if need_taps {
        if let Some(df) = drafter {
            let mut tpos = Vec::new();
            let mut tslots = Vec::new();
            for j in 0..m {
                let seq = &mut active[indices[j]];
                tpos.push(seq.pos as i32);
                if let Some(ds) = seq.dflash_slot {
                    if seq.df_taps_seeded == 0 {
                        seq.df_ring_start = seq.pos;
                    }
                    tslots.push(ds as i32);
                    seq.df_taps_seeded += 1;
                    // The shared `inject_taps` below always writes the ring.
                    seq.df_ring_seeded += 1;
                } else {
                    tslots.push(-1);
                }
            }
            df.inject_taps(eng.scratch.taps_buf.ptr, &tpos, &tslots, eng.stream.raw)?;
            eng.stream.sync()?;
        }
    }
    {
        for j in 0..m {
            let seq = &mut active[indices[j]];
            if !need_taps && seq.dflash_slot.is_some() {
                // High-concurrency plain step skipped tap injection -> invalidate pre-gap ring so resume never reads stale holes!
                seq.df_taps_seeded = 0;
                seq.df_ring_seeded = 0;
                seq.df_ring_start = seq.pos + 1;
            }
            let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            // Sample before advancing `history`/`pos`/`decode_steps` so an
            // errored seq leaves no phantom advance; `seq.pos + 1` keeps
            // the RNG seed position identical to the post-increment value.
            let (nxt, emitted_logit, forced) = if let Some(forced_id) = seq.take_forced_reasoning_token() {
                (forced_id, None, true)
            } else {
                match sample_with_guard(row_ids, row_vals, &seq.params, seq.pos + 1, &mut seq.json_guard, &mut *eng, j, metrics) {
                    Ok((id, logit)) => (id, logit, false),
                    Err(e) => {
                        let _ = seq.tx.send(StreamEvent::Error(format!("grammar error: {}", e)));
                        seq.errored = true;
                        seq.stopped_by_emit = true;
                        seq.anchor = eos;
                        continue;
                    }
                }
            };
            seq.history.push(seq.anchor);
            seq.pos += 1;
            seq.decode_steps += 1;
            seq.anchor = nxt;
            metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
            let lr = if seq.logprobs_top_n.is_some() {
                Some(LogitRow { ids: row_ids, vals: row_vals, row_lse: eng.last_topk_lse[j], emitted_logit })
            } else {
                None
            };
            emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr, forced);
        }
    }
    Ok(())
}
