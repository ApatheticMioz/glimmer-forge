//! Chunked prefill and short-prompt batched prefill, plus shared sampling and page allocation.

use super::logprobs::emit_seq_token_isolated;
use super::state::ActiveSeq;
use crate::chat::FastJsonGuard;
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::radix::RadixKvManager;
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
    let chunk = (seq.prompt_len - seq.pos).min(chunk_budget);
    // Stop at image-end or long shared-<|eot|> boundary (16-tok aligned) to snapshot prefix for multi-turn/Swarm Radix reuse!
    let mut eff_chunk = chunk;
    let mut is_boundary_checkpoint = false;
    let mut is_turn_ckpt = false;
    if !seq.vis_images.is_empty() {
        for (vstart, enc) in &seq.vis_images {
            let vend_aligned = ((*vstart + enc.n_tokens + 1) / 16) * 16;
            if vend_aligned > seq.pos && vend_aligned <= seq.pos + eff_chunk && vend_aligned < seq.prompt_len {
                eff_chunk = vend_aligned - seq.pos;
                is_boundary_checkpoint = true;
                break;
            }
        }
    }
    if !is_boundary_checkpoint && seq.prompt_len >= 1024 {
        let search_end = seq.prompt_len.saturating_sub(16);
        if let Some(last_eot) = seq.prompt_tokens[..search_end].iter().rposition(|&t| t == eot) {
            let eot_aligned = ((last_eot + 1) / 16) * 16;
            if eot_aligned >= 512 && eot_aligned > seq.pos && eot_aligned <= seq.pos + eff_chunk && eot_aligned < seq.prompt_len {
                eff_chunk = eot_aligned - seq.pos;
                is_boundary_checkpoint = true;
            }
        }
    }
    // Pre-assistant-header turn checkpoint: guarantees 99.99% Radix cache hit on Turn 2+ even when
    // reasoning is ON AND even when seq.pos lands EXACTLY on turn_ckpt (`prompt_len % 1024 in 16..31`)!
    if !seq.turn_ckpt_saved && seq.prompt_len >= 512 && (seq.prompt_len - seq.cached_len) >= 512 {
        let turn_ckpt = (seq.prompt_len.saturating_sub(16) / 16) * 16;
        if turn_ckpt >= 512 && turn_ckpt == seq.pos {
            let aligned = (seq.pos / 16) * 16;
            let hd_snap = if seq.hidraft_enabled && seq.hidraft_base.is_none() && seq.hidraft_tail.len() == aligned * HD_TOK_Q8_BYTES {
                let arc = Arc::new(std::mem::take(&mut seq.hidraft_tail));
                seq.hidraft_base = Some(Arc::clone(&arc));
                Some(arc)
            } else {
                None
            };
            let _ = rkv.insert_prefix(
                &mut eng.kv,
                if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 { drafter } else { None },
                &seq.prompt_tokens[..seq.pos],
                &seq.page_tbl,
                seq.swa_slot,
                seq.dflash_slot.unwrap_or(0),
                hd_snap,
                eng.stream.raw,
            );
            seq.turn_ckpt_saved = true;
            rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
        } else if !is_boundary_checkpoint && turn_ckpt >= 512 && turn_ckpt > seq.pos && turn_ckpt <= seq.pos + eff_chunk && turn_ckpt < seq.prompt_len {
            eff_chunk = turn_ckpt - seq.pos;
            is_boundary_checkpoint = true;
            is_turn_ckpt = true;
        }
    }
    let chunk = eff_chunk;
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
            seq.df_taps_seeded += chunk;
        }
    }

    seq.pos += chunk;
    if is_boundary_checkpoint && !is_last {
        let aligned = (seq.pos / 16) * 16;
        // Zero-copy Arc wrap ONLY at final turn checkpoint (never consume hidraft_tail early at a system <|eot|>!)
        let hd_snap = if is_turn_ckpt && seq.hidraft_enabled && seq.hidraft_base.is_none() && seq.hidraft_tail.len() == aligned * HD_TOK_Q8_BYTES {
            let arc = Arc::new(std::mem::take(&mut seq.hidraft_tail));
            seq.hidraft_base = Some(Arc::clone(&arc));
            Some(arc)
        } else {
            None
        };
        let _ = rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 { drafter } else { None },
            &seq.prompt_tokens[..seq.pos],
            &seq.page_tbl,
            seq.swa_slot,
            seq.dflash_slot.unwrap_or(0),
            hd_snap,
            eng.stream.raw,
        );
        if is_turn_ckpt {
            seq.turn_ckpt_saved = true;
        }
        // Release in-flight hold immediately once shared prefix boundary is cached so Swarm workers wake up!
        rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
    }
    if is_last {
        seq.prefill_done = true;
        // Emit first token IMMEDIATELY before any Radix work!
        let first = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &seq.json_guard, tok)?;
        seq.anchor = first;
        seq.first_emitted = true;
        let lr = if need_lse { Some((ti.as_slice(), tv.as_slice(), eng.last_topk_lse[0])) } else { None };
        emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr);

        rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);
        // Skip duplicate 57 MiB D2H snapshot inside gen_ms when turn_ckpt was already saved <= 32 tok ago!
        if seq.prompt_len >= 512 && !seq.turn_ckpt_saved {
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

pub(super) fn step_batched_short_prefill(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    active: &mut [ActiveSeq],
    indices: &[usize],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
) -> Result<()> {
    let mut pre_toks = Vec::new();
    let mut pre_meta = Vec::new();
    let mut pre_tap_pos = Vec::new();
    let mut pre_tap_slots = Vec::new();
    let mut flat_ptbl = Vec::new();
    let mut page_offs = Vec::with_capacity(indices.len());
    let mut max_kv = 0usize;

    for &idx in indices {
        let seq = &mut active[idx];
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        page_offs.push(p_off);
        let dslot_i32 = if drafter.is_some() { seq.dflash_slot.map(|d| d as i32).unwrap_or(-1) } else { -1 };
        if dslot_i32 >= 0 && seq.df_taps_seeded == 0 {
            seq.df_ring_start = seq.pos;
        }
        let rem = seq.prompt_len - seq.pos;
        if rem > 1 {
            for i in 0..(rem - 1) {
                let p = seq.pos + i;
                pre_toks.push(seq.prompt_tokens[p] as i32);
                pre_meta.push(TokenMeta {
                    pos: p as i32,
                    kv_pos: p as i32,
                    kv_len: (p + 1) as i32,
                    page_off: p_off,
                    swa_slot: seq.swa_slot as i32,
                    tree_base_kv: -1,
                    tree_mask: 0,
                });
                pre_tap_pos.push(p as i32);
                pre_tap_slots.push(dslot_i32);
                max_kv = max_kv.max(p + 1);
            }
            if dslot_i32 >= 0 {
                seq.df_taps_seeded += rem - 1;
            }
        }
    }

    // Guard the shared flat page table against the device staging
    // capacity (both pf slots) before either forward pass copies it.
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

    let any_pre_df = drafter.is_some() && pre_tap_slots.iter().any(|&s| s >= 0);
    if !pre_toks.is_empty() {
        let mut off = 0usize;
        while off < pre_toks.len() {
            let cnt = (pre_toks.len() - off).min(eng.scratch.max_batch).min(eng.scratch.taps_rows);
            let _ = eng.forward_step_ex(
                &pre_toks[off..off + cnt],
                &pre_meta[off..off + cnt],
                &flat_ptbl,
                max_kv,
                0,
                false,
                any_pre_df,
            )?;
            if any_pre_df {
                if let Some(df) = drafter {
                    df.inject_taps(
                        eng.scratch.taps_buf.ptr,
                        &pre_tap_pos[off..off + cnt],
                        &pre_tap_slots[off..off + cnt],
                        eng.stream.raw,
                    )?;
                }
            }
            off += cnt;
        }
    }

    // Now run ONE batched forward pass on the final token of all N prompts (capturing taps too!)
    let mut fin_toks = Vec::with_capacity(indices.len());
    let mut fin_meta = Vec::with_capacity(indices.len());
    let mut fin_tap_pos = Vec::with_capacity(indices.len());
    let mut fin_tap_slots = Vec::with_capacity(indices.len());
    let mut fin_max_kv = 0usize;
    for (k, &idx) in indices.iter().enumerate() {
        let seq = &active[idx];
        let last_p = seq.prompt_len - 1;
        let dslot_i32 = if drafter.is_some() { seq.dflash_slot.map(|d| d as i32).unwrap_or(-1) } else { -1 };
        fin_toks.push(seq.prompt_tokens[last_p] as i32);
        fin_meta.push(TokenMeta {
            pos: last_p as i32,
            kv_pos: last_p as i32,
            kv_len: seq.prompt_len as i32,
            page_off: page_offs[k],
            swa_slot: seq.swa_slot as i32,
            tree_base_kv: -1,
            tree_mask: 0,
        });
        fin_tap_pos.push(last_p as i32);
        fin_tap_slots.push(dslot_i32);
        fin_max_kv = fin_max_kv.max(seq.prompt_len);
    }

    let any_fin_df = drafter.is_some() && fin_tap_slots.iter().any(|&s| s >= 0);
    // ONE 52-layer forward pass for all final tokens: at
    // `fin_toks.len() <= max_logit_rows` this takes the existing CUDA
    // Graph path unchanged; above it the engine runs the layers once and
    // chunks only the lm_head/top-k tail (`enqueue_lm_head_slice`).
    let need_lse = indices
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
    {
        for j in 0..fin_toks.len() {
            let seq = &mut active[indices[j]];
            if any_fin_df && seq.dflash_slot.is_some() {
                seq.df_taps_seeded += 1;
            } else {
                seq.df_ring_start = seq.prompt_len;
                seq.df_taps_seeded = 0;
            }
            seq.pos = seq.prompt_len;
            seq.prefill_done = true;
            let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let first = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok)?;
            seq.anchor = first;
            seq.first_emitted = true;
            let lr = if seq.logprobs_top_n.is_some() { Some((row_ids, row_vals, eng.last_topk_lse[j])) } else { None };
            emit_seq_token_isolated(seq, tok, first, eos, eot, eom, lr);
        }
    }
    Ok(())
}
