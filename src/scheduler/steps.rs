//! Sarathi-Serve mixed prefill/decode + speculative/plain stepping functions.

use super::logprobs::emit_seq_token_isolated;
use super::{
    flush_hidraft_pending, ActiveSeq, GenRequest, ServerMetrics,
};
use crate::chat::{FastJsonGuard, PromptPart};
use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_LOCAL_TOKENS, HD_PAGE, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::radix::RadixKvManager;
use crate::spec::{
    build_ze_tree, exp_race_draw, target_dist, verify_ze_tree, DraftTree, SampleParams,
};
use crate::tokenizer::Tokenizer;
use crate::vision::{EncodedImage, VisionEncoder};
use anyhow::Result;
use rustc_hash::FxHashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Tokenized prompt text and image placements ready for admission.
pub(super) type PreparedRequest = (Vec<u32>, Vec<(usize, Arc<EncodedImage>)>);

pub(super) fn prepare_request(
    req: &GenRequest,
    tok: &Tokenizer,
    vision: Option<&VisionEncoder>,
    mmproj_swap_path: Option<&std::path::Path>,
    draft_swap_cfg: Option<(&std::path::Path, usize)>,
    drafter: &mut Option<DFlash2Drafter>,
    active: &mut [ActiveSeq],
    free_df: &mut Vec<usize>,
    rkv: &mut RadixKvManager,
    vis_cache: &mut FxHashMap<u64, Arc<EncodedImage>>,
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
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for &b in bytes {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                let enc = if let Some(cached) = vis_cache.get(&h) {
                    cached.clone()
                } else if let Some(vis) = vision {
                    let e = Arc::new(vis.encode_image_bytes(bytes, 896 * 896)?);
                    if vis_cache.len() >= 16 { vis_cache.clear(); }
                    vis_cache.insert(h, e.clone());
                    e
                } else if let Some(mp) = mmproj_swap_path {
                    // When free VRAM is tight (< 2.45 GiB) and DFlash is resident, temporarily
                    // drop the drafter (~2.34 GiB) so the vision encoder loads with ample WDDM
                    // headroom, then reload DFlash after the image is encoded & cached!
                    let dflash_swap = draft_swap_cfg
                        .filter(|_| drafter.is_some() && crate::cuda::vram_info().map(|(f, _)| f).unwrap_or(0) < 2_450 * 1024 * 1024);
                    if let Some((_, dslots)) = dflash_swap {
                        drop(drafter.take());
                        for s in active.iter_mut() {
                            if s.dflash_slot.is_some() {
                                s.dflash_slot = None;
                                s.df_ring_start = s.pos;
                                s.df_taps_seeded = 0;
                            }
                            s.hidraft_staged_len = 0;
                            s.hidraft_pending_bytes = 0;
                        }
                        free_df.clear();
                        free_df.extend((0..dslots).rev());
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
                        *drafter = Some(DFlash2Drafter::load(dpath, dslots)?);
                        tracing::info!("VisionSwap: reloaded DFlash drafter ({} slots) after vision encode", dslots);
                    }
                    let e = encoded?;
                    if vis_cache.len() >= 16 { vis_cache.clear(); }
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

fn sample_with_guard(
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

pub(super) fn step_single_spec(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    seq: &mut ActiveSeq,
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    let dslot = seq.dflash_slot.unwrap();
    let rem_ctx = metrics.max_ctx.saturating_sub(seq.pos);
    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prof = *PROF.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some());
    let step_pos = seq.pos;
    let mut prof_draft_ms = 0.0f64;
    let mut prof_plan_ms = 0.0f64;
    let mut prof_tree_n = 0usize;
    let mut prof_max_n = 0usize;
    let mut used_suffix = false;
    let tree_opt: Option<DraftTree> = if seq.json_guard.enabled || seq.df_taps_seeded == 0 {
        None
    } else if let Some(ref mut sf) = seq.suffix {
        if rem_ctx > 64 && seq.gen_tokens.len() + 64 <= seq.max_tokens {
            if let Some(d63) = sf.try_draft(&seq.history, seq.anchor, 63) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d63))
            } else if let Some(d31) = sf.try_draft(&seq.history, seq.anchor, 31) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d31))
            } else if let Some(d15) = sf.try_draft(&seq.history, seq.anchor, 15) {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d15))
            } else {
                None
            }
        } else if let Some(d31) = sf.try_draft(&seq.history, seq.anchor, 31) {
            if rem_ctx > 32 && seq.gen_tokens.len() + 32 <= seq.max_tokens {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d31))
            } else {
                None
            }
        } else if let Some(d15) = sf.try_draft(&seq.history, seq.anchor, 15) {
            if rem_ctx > 16 {
                used_suffix = true;
                Some(DraftTree::from_linear(seq.anchor, &d15))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    static USE_ZE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let use_ze = *USE_ZE.get_or_init(|| std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze"));
    let tree_opt = if tree_opt.is_some() {
        tree_opt
    } else if !seq.json_guard.enabled && seq.df_taps_seeded >= 1 && seq.gov.should_speculate() && rem_ctx > 32 {
        let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
            if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + 16 > 2048 {
                flush_hidraft_pending(eng, df, seq, true)?;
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
                (seq.hidraft_staged_len, seq.hidraft_staged_len, 0)
            } else {
                (seq.pos, seq.pos, seq.df_ring_start)
            }
        } else {
            (seq.pos, seq.pos, seq.df_ring_start)
        };
        let t_d = std::time::Instant::now();
        let lat = df.draft_block_with_beg(eng, seq.anchor, df_pos0, dslot, df_ctx_len, df_ctx_beg, 16)?;
        if prof { prof_draft_ms = t_d.elapsed().as_secs_f64() * 1000.0; }
        // `draft_block_batch_with_beg` already synced `eng.stream` -> flush any prior deferred HiDraft capture with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        let t_p = std::time::Instant::now();
        let tree_cand = if use_ze {
            build_ze_tree(seq.anchor, &lat, seq.pos + 1, &seq.params, 16, seq.pos)
        } else {
            // Dynamic 8/16/24/32 hybrid tree with calibrated SPEC_TREE_GROW=[0.01, 0.5, 0.8] thresholds
            // (matches glimmer-turbo v0.6.0 pruning so low-worth steps stay lean at 8-16 nodes).
            let max_n = if seq.pos < 16384 { 32 } else { 24 };
            prof_max_n = max_n;
            seq.planner.build_tree(seq.anchor, &lat, &seq.params, max_n, [0.01, 0.5, 0.8], &seq.history)
        };
        if prof {
            prof_plan_ms = t_p.elapsed().as_secs_f64() * 1000.0;
            prof_tree_n = tree_cand.tokens.len();
        }
        Some(tree_cand)
    } else {
        None
    };

    if let Some(tree) = tree_opt {
        let n_nodes = tree.tokens.len();
        ensure_seq_pages(eng, rkv, seq, n_nodes + 1, metrics.max_ctx)?;
        let toks_i32: Vec<i32> = tree.tokens.iter().map(|&x| x as i32).collect();
        let meta: Vec<TokenMeta> = (0..n_nodes)
            .map(|j| TokenMeta {
                pos: (seq.pos + tree.depths[j]) as i32,
                kv_pos: (seq.pos + j) as i32,
                kv_len: (seq.pos + n_nodes) as i32,
                page_off: 0,
                swa_slot: seq.swa_slot as i32,
                tree_base_kv: seq.pos as i32,
                tree_mask: tree.masks[j],
            })
            .collect();

        let need_lse = seq.logprobs_top_n.is_some();
        let t_v = std::time::Instant::now();
        let (ti, tv) = eng.forward_step_ex_with_lse(
            &toks_i32, &meta, &seq.page_tbl, seq.pos + n_nodes, n_nodes, true, true, need_lse,
        )?;
        let prof_verify_ms = t_v.elapsed().as_secs_f64() * 1000.0;
        // `forward_step_ex` already synced `eng.stream` -> flush any deferred HiDraft capture (e.g. suffix burst path) with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        let (path, accepted, bonus) = if use_ze {
            verify_ze_tree(&tree, &ti, &tv, MAX_TOPK, seq.pos + 1, &seq.params)
        } else {
            seq.planner.verify_tree(&tree, &ti, &tv, MAX_TOPK, &seq.params)
        };
        let n_keep = path.len();

        let is_contig = path.iter().enumerate().all(|(i, &p)| i == p);
        if !is_contig {
            let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            df.path_dev.copy_from_host_async(bytemuck::cast_slice(&path_i32), eng.stream.raw)?;
            unsafe {
                glimmer_compact_tree(
                    eng.kv.swa_pool.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.taps_buf.ptr, df.path_dev.as_ptr(),
                    n_keep as i32, seq.pos as i32, seq.swa_slot as i32, 0,
                    eng.kv.n_swa_layers as i32, eng.kv.n_global_layers as i32, eng.stream.raw,
                );
            }
        }
        if seq.hidraft_enabled {
            unsafe {
                glimmer_hidraft_commit_q_path(
                    eng.kv.hidraft_q_tmp.ptr,
                    if is_contig { std::ptr::null() } else { df.path_dev.as_ptr() },
                    eng.kv.hidraft_q_ring.ptr,
                    eng.kv.hidraft_q_pos.as_mut_ptr(),
                    seq.swa_slot as i32,
                    0,
                    seq.pos as i32,
                    n_keep as i32,
                    eng.stream.raw,
                );
            }
        }

        let slots = vec![dslot as i32; n_keep];
        let t_i = std::time::Instant::now();
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            let syn_pos: Vec<i32> = (0..n_keep).map(|i| (seq.hidraft_staged_len + i) as i32).collect();
            if n_keep <= df.max_m {
                seq.hidraft_pending_bytes = df.inject_taps_deferred(
                    eng.scratch.taps_buf.ptr,
                    &syn_pos,
                    &slots,
                    true,
                    eng.stream.raw,
                )?;
            } else {
                df.inject_taps_ex(
                    eng.scratch.taps_buf.ptr,
                    &syn_pos,
                    &slots,
                    Some(&mut seq.hidraft_tail),
                    true,
                    eng.stream.raw,
                )?;
            }
            seq.hidraft_staged_len += n_keep;
        } else {
            let positions: Vec<i32> = (0..n_keep).map(|i| (seq.pos + i) as i32).collect();
            df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
        }
        let prof_inject_ms = t_i.elapsed().as_secs_f64() * 1000.0;
        seq.df_taps_seeded += n_keep;
        if prof {
            eprintln!(
                "PROF_STEP pos={} tree={} maxn={} accept={} draft_ms={:.3} plan_ms={:.3} verify_ms={:.3} inject_ms={:.3}",
                step_pos, prof_tree_n, prof_max_n, n_keep, prof_draft_ms, prof_plan_ms, prof_verify_ms, prof_inject_ms
            );
        }

        seq.history.push(seq.anchor);
        let mut stopped = false;
        for (acc_i, &t) in accepted.iter().enumerate() {
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if need_lse { Some((rids, rvals, eng.last_topk_lse[node_idx])) } else { None };
            if emit_seq_token_isolated(seq, tok, t, eos, eot, eom, lr) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
        seq.decode_steps += 1;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);

        if let Some(ref mut sf) = seq.suffix {
            if used_suffix { sf.on_verify(accepted.len(), bonus); }
        }
        if !used_suffix { seq.gov.record(n_keep); }

        if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if need_lse { Some((rids, rvals, eng.last_topk_lse[last_node])) } else { None };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr);
        } else {
            seq.anchor = eos;
        }
    } else {
        // Plain M=1 step (also seeds first tap for a dynamically promoted dflash_slot!)
        ensure_seq_pages(eng, rkv, seq, 2, metrics.max_ctx)?;
        let meta = [TokenMeta {
            pos: seq.pos as i32, kv_pos: seq.pos as i32, kv_len: (seq.pos + 1) as i32,
            page_off: 0, swa_slot: seq.swa_slot as i32, tree_base_kv: -1, tree_mask: 0,
        }];
        let need_lse = seq.logprobs_top_n.is_some();
        let (ti, tv) = eng.forward_step_ex_with_lse(&[seq.anchor as i32], &meta, &seq.page_tbl, seq.pos + 1, 1, true, true, need_lse)?;
        // `forward_step_ex` already synced `eng.stream` -> flush any prior deferred HiDraft capture with 0 syncs!
        flush_hidraft_pending(eng, df, seq, false)?;
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            seq.hidraft_pending_bytes = df.inject_taps_deferred(
                eng.scratch.taps_buf.ptr,
                &[seq.hidraft_staged_len as i32],
                &[dslot as i32],
                true,
                eng.stream.raw,
            )?;
            seq.hidraft_staged_len += 1;
        } else if seq.hidraft_enabled {
            seq.hidraft_pending_bytes = df.inject_taps_deferred(
                eng.scratch.taps_buf.ptr,
                &[seq.pos as i32],
                &[dslot as i32],
                true,
                eng.stream.raw,
            )?;
        } else {
            df.inject_taps(eng.scratch.taps_buf.ptr, &[seq.pos as i32], &[dslot as i32], eng.stream.raw)?;
            eng.stream.sync()?;
        }
        seq.df_taps_seeded += 1;
        seq.history.push(seq.anchor);
        seq.pos += 1;
        seq.decode_steps += 1;
        let nxt = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &seq.json_guard, tok)?;
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if need_lse { Some((ti.as_slice(), tv.as_slice(), eng.last_topk_lse[0])) } else { None };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr);
    }
    Ok(())
}

/// Mixed/Full Batched Exact ZE DFlash-2 Speculation for B = 2..24 concurrent sequences!
/// Sequences with a seeded `dflash_slot` speculate in ONE batched draft + ONE batched target verify pass
/// (firing Shared-KV 4x/8x Q4_1 FlashDecoding!), while any non-drafted or newly promoted sequences
/// piggyback 1 plain decode token in the EXACT SAME target forward pass!
pub(super) fn step_batched_spec(
    eng: &mut GlimmerEngine,
    df: &DFlash2Drafter,
    rkv: &mut RadixKvManager,
    active: &mut [ActiveSeq],
    tok: &Tokenizer,
    eos: u32,
    eot: u32,
    eom: u32,
    metrics: &ServerMetrics,
) -> Result<()> {
    flush_all_hidraft_pending(eng, Some(df), active, true)?;
    let mut spec_idx: Vec<usize> = Vec::with_capacity(active.len());
    let mut plain_idx: Vec<usize> = Vec::with_capacity(active.len());
    let mut max_spec_pos = 0usize;
    for (i, s) in active.iter().enumerate() {
        if !s.prefill_done { continue; }
        if s.dflash_slot.is_some()
            && s.df_taps_seeded >= 1
            && !s.json_guard.enabled
            && s.pos + 9 < metrics.max_ctx
        {
            spec_idx.push(i);
            max_spec_pos = max_spec_pos.max(s.pos);
        } else {
            plain_idx.push(i);
        }
    }
    let n_spec = spec_idx.len();
    let n_plain = plain_idx.len();
    if n_spec == 0 {
        let dec_all: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
        if dec_all.is_empty() { return Ok(()); }
        return step_batched_decode_plain(eng, Some(df), rkv, active, &dec_all, tok, eos, eot, eom, metrics, df.max_slots);
    }

    // Context-aware k_blk:
    //   - N=2..4 or long-ctx (>=32K) -> k_blk=8 (Shared-KV <8> 8x reuse, N=2 ~192 tok/s!)
    //   - N=5..8 short-ctx -> k_blk=4 (M=32 -> 525+ tok/s!)
    let k_blk = if (n_spec <= 4 || (n_spec <= 8 && max_spec_pos >= 32768)) && n_spec * 8 + n_plain <= 64 {
        8
    } else if n_spec * 4 + n_plain <= 64 {
        4
    } else {
        let dec_all: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
        return step_batched_decode_plain(eng, Some(df), rkv, active, &dec_all, tok, eos, eot, eom, metrics, df.max_slots);
    };

    // Per-slot SuffixDrafterV5 check (zero DFlash draft cost for code-editing swarm slots with suffix hits!)
    let mut suf_trees: Vec<Option<DraftTree>> = Vec::with_capacity(n_spec);
    let mut used_suf: Vec<bool> = Vec::with_capacity(n_spec);
    let mut anchors = Vec::with_capacity(n_spec);
    let mut pos0s = Vec::with_capacity(n_spec);
    let mut dslots = Vec::with_capacity(n_spec);
    let mut ctx_lens = Vec::with_capacity(n_spec);
    let mut ctx_begs = Vec::with_capacity(n_spec);

    for &si in &spec_idx {
        let seq = &mut active[si];
        ensure_seq_pages(eng, rkv, seq, k_blk + 1, metrics.max_ctx)?;
        let suf_hit = if let Some(ref mut sf) = seq.suffix {
            sf.try_draft(&seq.history, seq.anchor, k_blk - 1)
                .map(|d| DraftTree::from_linear(seq.anchor, &d))
        } else {
            None
        };
        if suf_hit.is_some() {
            suf_trees.push(suf_hit);
            used_suf.push(true);
        } else {
            suf_trees.push(None);
            used_suf.push(false);
            let dslot = seq.dflash_slot.unwrap();
            let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
                if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + k_blk > 2048 {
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
                    (seq.hidraft_staged_len, seq.hidraft_staged_len, 0)
                } else {
                    (seq.pos, seq.pos, seq.df_ring_start)
                }
            } else {
                (seq.pos, seq.pos, seq.df_ring_start)
            };
            anchors.push(seq.anchor);
            pos0s.push(df_pos0);
            dslots.push(dslot);
            ctx_lens.push(df_ctx_len);
            ctx_begs.push(df_ctx_beg);
        }
    }
    for &pi in &plain_idx {
        ensure_seq_pages(eng, rkv, &mut active[pi], 2, metrics.max_ctx)?;
    }

    let lattices = if !anchors.is_empty() {
        df.draft_block_batch_with_beg(eng, &anchors, &pos0s, &dslots, &ctx_lens, &ctx_begs, k_blk)?
    } else {
        Vec::new()
    };

    // Build per-sequence Exact ZE trees + append any plain piggyback tokens into ONE verify batch (<= 64 tokens!)
    let mut trees = Vec::with_capacity(n_spec);
    let mut all_toks: Vec<i32> = Vec::with_capacity(n_spec * k_blk + n_plain);
    let mut all_meta: Vec<TokenMeta> = Vec::with_capacity(n_spec * k_blk + n_plain);
    let mut flat_ptbl: Vec<i32> = Vec::new();
    let mut tree_offs = Vec::with_capacity(n_spec);
    let mut page_offs = Vec::with_capacity(n_spec);
    let mut plain_offs = Vec::with_capacity(n_plain);
    let mut max_kv = 0usize;
    let mut df_cursor = 0usize;

    for (k, &si) in spec_idx.iter().enumerate() {
        let seq = &active[si];
        let tree = if let Some(st) = suf_trees[k].take() {
            st
        } else {
            let t = build_ze_tree(seq.anchor, &lattices[df_cursor], seq.pos + 1, &seq.params, k_blk, seq.pos);
            df_cursor += 1;
            t
        };
        let n_nodes = tree.tokens.len();
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        page_offs.push(p_off);
        tree_offs.push(all_toks.len());

        for j in 0..n_nodes {
            all_toks.push(tree.tokens[j] as i32);
            all_meta.push(TokenMeta {
                pos: (seq.pos + tree.depths[j]) as i32,
                kv_pos: (seq.pos + j) as i32,
                kv_len: (seq.pos + n_nodes) as i32,
                page_off: p_off,
                swa_slot: seq.swa_slot as i32,
                tree_base_kv: seq.pos as i32,
                tree_mask: tree.masks[j],
            });
        }
        max_kv = max_kv.max(seq.pos + n_nodes);
        trees.push(tree);
    }

    for &pi in &plain_idx {
        let seq = &active[pi];
        let p_off = flat_ptbl.len() as i32;
        flat_ptbl.extend_from_slice(&seq.page_tbl);
        plain_offs.push(all_toks.len());
        all_toks.push(seq.anchor as i32);
        all_meta.push(TokenMeta {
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

    let total_m = all_toks.len();
    let need_lse = spec_idx.iter().chain(plain_idx.iter()).any(|&idx| active[idx].logprobs_top_n.is_some());
    let (ti, tv) = eng.forward_step_ex_with_lse(&all_toks, &all_meta, &flat_ptbl, max_kv, total_m, true, true, need_lse)?;

    // Verify each speculative sequence, compact KV/taps, pack all committed taps (plus newly promoted plain seq taps!),
    // and call df.inject_taps ONCE for the entire batch!
    let tap_row_bytes = 33280 * 2;
    let mut pack_cursor = 0usize;
    let mut all_tap_pos: Vec<i32> = Vec::with_capacity(total_m);
    let mut all_tap_slots: Vec<i32> = Vec::with_capacity(total_m);
    let last_hd_k = spec_idx
        .iter()
        .rposition(|&si| active[si].hidraft_enabled && active[si].hidraft_staged_len > 0);

    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let ti_seq = &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let tv_seq = &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK];
        let lse_seq = if need_lse { &eng.last_topk_lse[off..off + n_nodes] } else { &[][..] };
        let (path, accepted, bonus) = verify_ze_tree(
            &trees[k],
            ti_seq,
            tv_seq,
            MAX_TOPK,
            seq.pos + 1,
            &seq.params,
        );
        let n_keep = path.len();
        let is_contig = path.iter().enumerate().all(|(j, &p)| j == p);
        let tap_base = unsafe { (eng.scratch.taps_buf.ptr as *mut u8).add(off * tap_row_bytes) as *mut std::ffi::c_void };
        if !is_contig {
            let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
            df.path_dev.copy_from_host_async(bytemuck::cast_slice(&path_i32), eng.stream.raw)?;
            unsafe {
                glimmer_compact_tree(
                    eng.kv.swa_pool.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                    tap_base, df.path_dev.as_ptr(),
                    n_keep as i32, seq.pos as i32, seq.swa_slot as i32, page_offs[k],
                    eng.kv.n_swa_layers as i32, eng.kv.n_global_layers as i32, eng.stream.raw,
                );
            }
        }
        if seq.hidraft_enabled {
            unsafe {
                glimmer_hidraft_commit_q_path(
                    eng.kv.hidraft_q_tmp.ptr,
                    if is_contig { std::ptr::null() } else { df.path_dev.as_ptr() },
                    eng.kv.hidraft_q_ring.ptr,
                    eng.kv.hidraft_q_pos.as_mut_ptr(),
                    seq.swa_slot as i32,
                    off as i32,
                    seq.pos as i32,
                    n_keep as i32,
                    eng.stream.raw,
                );
            }
        }
        let dslot = seq.dflash_slot.unwrap() as i32;
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            // HiDraft sequence: inject directly at synthetic ring pos AND append Q8 K/V to host store
            let syn_pos: Vec<i32> = (0..n_keep).map(|j| (seq.hidraft_staged_len + j) as i32).collect();
            let syn_slots = vec![dslot; n_keep];
            let src_ptr = unsafe { (eng.scratch.taps_buf.ptr as *const u8).add(off * tap_row_bytes) as *const std::ffi::c_void };
            if Some(k) == last_hd_k && n_keep <= df.max_m {
                seq.hidraft_pending_bytes = df.inject_taps_deferred(
                    src_ptr,
                    &syn_pos,
                    &syn_slots,
                    true,
                    eng.stream.raw,
                )?;
            } else {
                df.inject_taps_ex(
                    src_ptr,
                    &syn_pos,
                    &syn_slots,
                    Some(&mut seq.hidraft_tail),
                    true,
                    eng.stream.raw,
                )?;
            }
            seq.hidraft_staged_len += n_keep;
        } else {
            if pack_cursor != off {
                unsafe {
                    let base_u8 = eng.scratch.taps_buf.ptr as *mut u8;
                    if pack_cursor + n_keep <= off {
                        cuda_check(
                            cudaMemcpyAsync(
                                base_u8.add(pack_cursor * tap_row_bytes) as *mut std::ffi::c_void,
                                base_u8.add(off * tap_row_bytes) as *const std::ffi::c_void,
                                n_keep * tap_row_bytes,
                                CUDA_MEMCPY_DEVICE_TO_DEVICE,
                                eng.stream.raw,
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
                                    eng.stream.raw,
                                ),
                                "batched tap pack row",
                            )?;
                        }
                    }
                }
            }
            pack_cursor += n_keep;
            for j in 0..n_keep {
                all_tap_pos.push((seq.pos + j) as i32);
                all_tap_slots.push(dslot);
            }
        }
        seq.df_taps_seeded += n_keep;

        seq.history.push(seq.anchor);
        let mut stopped = false;
        let want_seq_lp = seq.logprobs_top_n.is_some();
        for (acc_i, &t) in accepted.iter().enumerate() {
            seq.history.push(t);
            let node_idx = path[acc_i];
            let rids = &ti_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let rvals = &tv_seq[node_idx * MAX_TOPK..(node_idx + 1) * MAX_TOPK];
            let lr = if want_seq_lp { Some((rids, rvals, lse_seq[node_idx])) } else { None };
            if emit_seq_token_isolated(seq, tok, t, eos, eot, eom, lr) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
        seq.decode_steps += 1;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);

        if let Some(ref mut sf) = seq.suffix {
            if used_suf[k] {
                sf.on_verify(accepted.len(), bonus);
            }
        }

        if !stopped {
            seq.anchor = bonus;
            let last_node = *path.last().unwrap();
            let rids = &ti_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let rvals = &tv_seq[last_node * MAX_TOPK..(last_node + 1) * MAX_TOPK];
            let lr = if want_seq_lp { Some((rids, rvals, lse_seq[last_node])) } else { None };
            emit_seq_token_isolated(seq, tok, bonus, eos, eot, eom, lr);
        } else {
            seq.anchor = eos;
        }
    }

    // Process piggybacked plain tokens (and seed taps for any newly promoted dflash_slot!)
    for (k, &pi) in plain_idx.iter().enumerate() {
        let off = plain_offs[k];
        let seq = &mut active[pi];
        if let Some(dslot) = seq.dflash_slot {
            if pack_cursor != off {
                unsafe {
                    let base_u8 = eng.scratch.taps_buf.ptr as *mut u8;
                    cuda_check(
                        cudaMemcpyAsync(
                            base_u8.add(pack_cursor * tap_row_bytes) as *mut std::ffi::c_void,
                            base_u8.add(off * tap_row_bytes) as *const std::ffi::c_void,
                            tap_row_bytes,
                            CUDA_MEMCPY_DEVICE_TO_DEVICE,
                            eng.stream.raw,
                        ),
                        "batched plain tap pack",
                    )?;
                }
            }
            pack_cursor += 1;
            all_tap_pos.push(seq.pos as i32);
            all_tap_slots.push(dslot as i32);
            seq.df_taps_seeded += 1;
        }
        seq.history.push(seq.anchor);
        seq.pos += 1;
        seq.decode_steps += 1;
        let row_ids = &ti[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let row_vals = &tv[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let nxt = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok)?;
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        let lr = if seq.logprobs_top_n.is_some() { Some((row_ids, row_vals, eng.last_topk_lse[off])) } else { None };
        emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr);
    }

    if !all_tap_pos.is_empty() {
        df.inject_taps(eng.scratch.taps_buf.ptr, &all_tap_pos, &all_tap_slots, eng.stream.raw)?;
    }
    Ok(())
}

/// Pack multiple short text prompts arriving concurrently into ONE batched prefill pass (eliminates N*25ms serial stall!)
/// Captures & injects DFlash-2 context taps for all slot-holding sequences so N=2..16 speculation keeps full prompt context!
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
    let mut off = 0usize;
    while off < fin_toks.len() {
        let cnt = (fin_toks.len() - off).min(eng.scratch.max_logit_rows);
        let need_lse_chunk = (0..cnt).any(|j| active[indices[off + j]].logprobs_top_n.is_some());
        let (ti, tv) = eng.forward_step_ex_with_lse(
            &fin_toks[off..off + cnt],
            &fin_meta[off..off + cnt],
            &flat_ptbl,
            fin_max_kv,
            cnt,
            cnt <= 64,
            any_fin_df,
            need_lse_chunk,
        )?;
        if any_fin_df {
            if let Some(df) = drafter {
                df.inject_taps(
                    eng.scratch.taps_buf.ptr,
                    &fin_tap_pos[off..off + cnt],
                    &fin_tap_slots[off..off + cnt],
                    eng.stream.raw,
                )?;
            }
        }
        for j in 0..cnt {
            let seq = &mut active[indices[off + j]];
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
        off += cnt;
    }
    Ok(())
}

/// Plain Continuous-Batched Decode (handles N = 1..128 active sequences in a single forward pass!)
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

    // Only capture DFlash taps when active concurrency <= max_df_slots (zero wasted tap overhead at N > draft_slots!)
    let need_taps = drafter.is_some()
        && active.len() <= max_df_slots
        && indices.iter().any(|&idx| active[idx].dflash_slot.is_some());
    // Note: engine scratch max_logit_rows is 64; for m > 64 we chunk in slices of 64!
    let mut off = 0usize;
    while off < m {
        let cnt = (m - off).min(eng.scratch.max_logit_rows);
        let need_lse_chunk = (0..cnt).any(|j| active[indices[off + j]].logprobs_top_n.is_some());
        let (ti, tv) = eng.forward_step_ex_with_lse(
            &toks_i32[off..off + cnt],
            &meta[off..off + cnt],
            &flat_ptbl,
            max_kv,
            cnt,
            cnt <= 64,
            need_taps,
            need_lse_chunk,
        )?;
        flush_all_hidraft_pending(eng, drafter, active, false)?;
        if need_taps {
            if let Some(df) = drafter {
                let mut tpos = Vec::new();
                let mut tslots = Vec::new();
                for j in 0..cnt {
                    let seq = &mut active[indices[off + j]];
                    tpos.push(seq.pos as i32);
                    if let Some(ds) = seq.dflash_slot {
                        if seq.df_taps_seeded == 0 {
                            seq.df_ring_start = seq.pos;
                        }
                        tslots.push(ds as i32);
                        seq.df_taps_seeded += 1;
                    } else {
                        tslots.push(-1);
                    }
                }
                df.inject_taps(eng.scratch.taps_buf.ptr, &tpos, &tslots, eng.stream.raw)?;
                eng.stream.sync()?;
            }
        }
        for j in 0..cnt {
            let seq = &mut active[indices[off + j]];
            if !need_taps && seq.dflash_slot.is_some() {
                // High-concurrency plain step skipped tap injection -> invalidate pre-gap ring so resume never reads stale holes!
                seq.df_taps_seeded = 0;
                seq.df_ring_start = seq.pos + 1;
            }
            seq.history.push(seq.anchor);
            seq.pos += 1;
            seq.decode_steps += 1;
            let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let nxt = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok)?;
            seq.anchor = nxt;
            metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
            let lr = if seq.logprobs_top_n.is_some() { Some((row_ids, row_vals, eng.last_topk_lse[j])) } else { None };
            emit_seq_token_isolated(seq, tok, nxt, eos, eot, eom, lr);
        }
        off += cnt;
    }
    Ok(())
}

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
            df.read_hd_cap_host(s.hidraft_pending_bytes, &mut s.hidraft_tail);
            s.hidraft_pending_bytes = 0;
        }
    }
    Ok(())
}
