//! Chunked prefill and short-prompt batched prefill, plus shared sampling and page allocation.

use super::logprobs::emit_seq_token_isolated;
use super::state::ActiveSeq;
use crate::chat::FastJsonGuard;
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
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

/// 16-aligned turn-checkpoint position leaving `1..=16` uncached tokens:
/// `(prompt_len - 1) / 16 * 16`. Matches `RadixKvManager::find_best_match`,
/// which caps a warm match at `tokens.len() - 1` (needs >= 1 uncached token
/// for logits), so warm repeats re-prefill at most 16 tokens instead of
/// 16..=31. `prompt_len % 16 == 0` gives `prompt_len - 16`; `% 16 == 1`
/// gives `prompt_len - 1` (exactly 1 uncached token).
pub(super) fn turn_ckpt_pos(prompt_len: usize) -> usize {
    (prompt_len.saturating_sub(1) / 16) * 16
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
        let turn_ckpt = turn_ckpt_pos(seq.prompt_len);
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
    if seq.return_progress {
        let _ = seq.tx.send(super::state::StreamEvent::PromptProgress {
            total: seq.prompt_len,
            cache: seq.cached_len,
            processed: seq.pos.saturating_sub(seq.cached_len),
            time_ms: seq.prefill_start.elapsed().as_millis() as u64,
        });
    }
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

#[cfg(test)]
mod tests {
    use super::turn_ckpt_pos;

    #[test]
    fn turn_ckpt_pos_leaves_1_to_16_uncached_tokens() {
        for prompt_len in 512..=545usize {
            let ckpt = turn_ckpt_pos(prompt_len);
            assert_eq!(ckpt % 16, 0, "prompt_len={prompt_len}");
            assert!(ckpt < prompt_len, "prompt_len={prompt_len}");
            assert!(
                (1..=16).contains(&(prompt_len - ckpt)),
                "prompt_len={prompt_len} ckpt={ckpt}"
            );
        }
        // Edge cases: % 16 == 0 -> prompt_len - 16; % 16 == 1 -> prompt_len - 1.
        assert_eq!(turn_ckpt_pos(512), 496);
        assert_eq!(turn_ckpt_pos(513), 512);
    }
}
