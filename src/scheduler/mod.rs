//! Single-GPU-Thread Continuous-Batching + Sarathi-Serve Mixed Prefill/Decode
//! + 16-Tok CoW Radix Prefix Cache + Exact ZE DFlash-2 (Single & Batched) Scheduler!

mod logprobs;
mod steps;

pub(crate) use logprobs::TokenLogprob;
use steps::*;

/// Request queued for admission: (request, tokenized prompt ids, images, submit time).
type PendingRequest = (GenRequest, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>, Instant);

use crate::chat::{FastJsonGuard, PromptPart};
pub use crate::chat::MuseControlIds;

/// Resolve all Muse channel control IDs once from the tokenizer vocab,
/// falling back to the GGUF constants when a piece is absent.
pub fn resolve_muse_control_ids(tok: &Tokenizer) -> MuseControlIds {
    MuseControlIds::from_tokenizer(tok)
}
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::ffi::TokenMeta;
use crate::planner::HybridDraftPlanner;
use crate::radix::{hash_span, InFlightPrefix, RadixKvManager};
use crate::spec::{AsyncSuffixDrafter, SampleParams, SpecGovernor};
use crate::tokenizer::Tokenizer;
use crate::vision::{EncodedImage, VisionEncoder};
use anyhow::Result;
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;

pub struct GenRequest {
    pub id: u64,
    pub prompt_parts: Vec<PromptPart>,
    pub max_tokens: usize,
    pub params: SampleParams,
    pub stop_strings: Vec<String>,
    pub json_mode: bool,
    pub started_in_thinking: bool,
    pub logprobs_top_n: Option<usize>,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        id: u32,
        text: String,
        logprob: Option<TokenLogprob>,
    },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        gen_ms: f64,
        draft_n_accepted: usize,
        finish_reason: String,
        logprobs: Option<Vec<TokenLogprob>>,
    },
    Error(String),
}

pub struct ServerMetrics {
    pub requests_total: AtomicU64,
    pub active_seqs: AtomicU64,
    pub waiting_seqs: AtomicU64,
    pub prompt_tokens_total: AtomicU64,
    pub cached_tokens_total: AtomicU64,
    pub gen_tokens_total: AtomicU64,
    pub spec_steps_total: AtomicU64,
    pub spec_accepted_total: AtomicU64,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub model_name: String,
}

struct ActiveSeq {
    req_id: u64,
    swa_slot: usize,
    dflash_slot: Option<usize>,
    df_ring_start: usize,  // First position populated in this dflash_slot (supports dynamic slot promotion!)
    df_taps_seeded: usize, // Count of taps injected into this dflash_slot
    // Native Glimmer Forge HiDraft (arXiv:2612.14420) zero-copy Arc base + append-only tail (0 WDDM Shared GPU!)
    hidraft_enabled: bool,
    hidraft_base: Option<Arc<Vec<u8>>>,
    hidraft_tail: Vec<u8>,
    hidraft_pending_bytes: usize,
    hidraft_staged_len: usize,
    hidraft_planned_pages: Vec<i32>,
    hidraft_far_staged: bool,
    turn_ckpt_saved: bool,
    page_tbl: Vec<i32>,
    prompt_tokens: Vec<u32>,
    /// Pre-computed negative token IDs -> local vis_embd index for chunks containing images
    vis_images: Vec<(usize, Arc<EncodedImage>)>, // (start_pos_in_prompt, EncodedImage)
    prompt_len: usize,
    cached_len: usize,
    pos: usize,         // KV length currently populated
    prefill_done: bool,
    anchor: u32,        // Next token to feed on decode step
    gen_tokens: Vec<u32>,
    decode_steps: usize,
    logprobs_top_n: Option<usize>,
    logprobs: Vec<TokenLogprob>,
    history: Vec<u32>,
    gen_text: String,
    max_tokens: usize,
    params: SampleParams,
    stop_strings: Vec<String>,
    json_guard: FastJsonGuard,
    suffix: Option<AsyncSuffixDrafter>,
    planner: HybridDraftPlanner,
    gov: SpecGovernor,
    tx: mpsc::UnboundedSender<StreamEvent>,
    t_submit: Instant,
    t_first_tok: Option<Instant>,
    seen_thinking_switch: bool,
    started_in_thinking: bool,
    stopped_by_emit: bool,
    errored: bool,
    first_emitted: bool,
}
fn flush_hidraft_pending(
    eng: &GlimmerEngine,
    df: &DFlash2Drafter,
    seq: &mut ActiveSeq,
    sync_stream: bool,
) -> Result<()> {
    if seq.hidraft_pending_bytes > 0 {
        if sync_stream {
            eng.stream.sync()?;
        }
        df.read_hd_cap_host(seq.hidraft_pending_bytes, &mut seq.hidraft_tail);
        seq.hidraft_pending_bytes = 0;
    }
    Ok(())
}
pub struct EngineSchedulerHandle {
    pub req_tx: mpsc::UnboundedSender<GenRequest>,
    pub metrics: Arc<ServerMetrics>,
    pub next_id: AtomicU64,
}

impl EngineSchedulerHandle {
    pub fn submit(&self, mut req: GenRequest) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::Relaxed) + 1;
        req.id = id;
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let _ = self.req_tx.send(req);
        id
    }
}

pub fn spawn_scheduler(
    mut eng: GlimmerEngine,
    mut drafter: Option<DFlash2Drafter>,
    vision: Option<VisionEncoder>,
    mmproj_swap_path: Option<std::path::PathBuf>,
    draft_swap_cfg: Option<(std::path::PathBuf, usize)>,
    tok: Arc<Tokenizer>,
    model_name: String,
    mixed_batch_budget: usize,
) -> EngineSchedulerHandle {
    let (req_tx, mut req_rx) = mpsc::unbounded_channel::<GenRequest>();
    let metrics = Arc::new(ServerMetrics {
        requests_total: AtomicU64::new(0),
        active_seqs: AtomicU64::new(0),
        waiting_seqs: AtomicU64::new(0),
        prompt_tokens_total: AtomicU64::new(0),
        cached_tokens_total: AtomicU64::new(0),
        gen_tokens_total: AtomicU64::new(0),
        spec_steps_total: AtomicU64::new(0),
        spec_accepted_total: AtomicU64::new(0),
        max_ctx: eng.kv.max_global_pages * KV_GLOBAL_PAGE,
        max_slots: eng.kv.max_swa_slots,
        model_name,
    });
    let m_bg = metrics.clone();

    std::thread::Builder::new()
        .name("glimmer-gpu-sched".into())
        .spawn(move || {
            let mut rkv = RadixKvManager::new(eng.kv.max_global_pages);
            let mut waiting: VecDeque<PendingRequest> = VecDeque::new();
            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut free_swa: Vec<usize> = (0..eng.kv.max_swa_slots).rev().collect();
            let max_df_slots = drafter.as_ref().map(|d| d.max_slots).unwrap_or(0);
            let mixed_batch_budget = mixed_batch_budget
                .min(eng.scratch.max_batch)
                .min(eng.scratch.taps_rows);
            let mut free_df: Vec<usize> = (0..max_df_slots).rev().collect();
            let mut vis_cache: FxHashMap<u64, Arc<EncodedImage>> = FxHashMap::default();

            let eos = eng.cfg().eos_token_id;
            let eot = eng.cfg().eot_token_id;
            // All Muse control IDs resolved once alongside the EOM lookup.
            let control_ids = resolve_muse_control_ids(&tok);
            let eom = control_ids.eom.unwrap_or(crate::chat::MUSE_FALLBACK_EOM_ID);
            let img_start_id = tok
                .piece_id("<|image_start|>")
                .expect("tokenizer missing required <|image_start|> special token");
            let img_end_id = tok
                .piece_id("<|image_end|>")
                .expect("tokenizer missing required <|image_end|> special token");

            // Pre-capture hottest canonical tree-verify graphs (M=8,16,24,32 @ 256 & 1024 + M=16 @ 16384)
            // so short/med/long requests hit peak decode with zero WDDM stalls and minimal short-ctx splits!
            if let Some(ref df) = drafter {
                if let Ok(wp) = rkv.alloc_pages(&mut eng.kv, 1) {
                    for &wm in &[8usize, 16, 24, 32] {
                        let wtoks = vec![1i32; wm];
                        let wmeta: Vec<TokenMeta> = (0..wm)
                            .map(|j| TokenMeta {
                                pos: j as i32,
                                kv_pos: j as i32,
                                kv_len: wm as i32,
                                page_off: 0,
                                swa_slot: 0,
                                tree_base_kv: 0,
                                tree_mask: (1u64 << (j + 1)) - 1,
                            })
                            .collect();
                        let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 256, wm, true, true);
                        let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 1024, wm, true, true);
                        if wm == 16 {
                            let _ = eng.forward_step_ex(&wtoks, &wmeta, &wp, 16384, 16, true, true);
                        }
                    }
                    let _ = df.draft_block(&eng, 1, 16, 0, 16, 16);
                    let _ = eng.kv.reset_hidraft_q_slot(0, eng.stream.raw);
                    rkv.release_pages(&mut eng.kv, &wp);
                }
            }

            let draft_swap_ref = draft_swap_cfg.as_ref().map(|(p, n)| (p.as_path(), *n));
            loop {
                // 1. Drain newly arrived requests (block when completely idle -> 0.000 CPU cores!)
                if active.is_empty() && waiting.is_empty() {
                    match req_rx.blocking_recv() {
                        Some(req) => {
                            let t_sub = Instant::now();
                            match prepare_request(&req, &tok, vision.as_ref(), mmproj_swap_path.as_deref(), draft_swap_ref, &mut drafter, &mut active, &mut free_df, &mut rkv, &mut vis_cache, img_start_id, img_end_id) {
                                Ok((ptoks, vimgs)) => waiting.push_back((req, ptoks, vimgs, t_sub)),
                                Err(e) => { let _ = req.tx.send(StreamEvent::Error(format!("{}", e))); }
                            }
                        }
                        None => break,
                    }
                }
                while let Ok(req) = req_rx.try_recv() {
                    let t_sub = Instant::now();
                    match prepare_request(&req, &tok, vision.as_ref(), mmproj_swap_path.as_deref(), draft_swap_ref, &mut drafter, &mut active, &mut free_df, &mut rkv, &mut vis_cache, img_start_id, img_end_id) {
                        Ok((ptoks, vimgs)) => waiting.push_back((req, ptoks, vimgs, t_sub)),
                        Err(e) => { let _ = req.tx.send(StreamEvent::Error(format!("{}", e))); }
                    }
                }

                // 2. Admit waiting requests into free SWA slots (with 16-tok CoW Radix restore + in-flight dedup!)
                let mut deferred = VecDeque::new();
                while let Some((req, ptoks, vimgs, t_sub)) = waiting.pop_front() {
                    // Reject prompts that cannot fit even 1 token inside max_ctx immediately (never hang!)
                    if ptoks.len() >= m_bg.max_ctx {
                        let _ = req.tx.send(StreamEvent::Error(format!(
                            "prompt length {} exceeds max_ctx {}",
                            ptoks.len(), m_bg.max_ctx
                        )));
                        continue;
                    }
                    if free_swa.is_empty() || active.len() >= eng.kv.max_swa_slots {
                        deferred.push_back((req, ptoks, vimgs, t_sub));
                        continue;
                    }
                    // Drop cancelled requests early
                    if req.tx.is_closed() {
                        continue;
                    }
                    let swa_slot = free_swa.pop().unwrap();
                    let df_slot = free_df.pop();

                    // Try 16-token sub-page CoW Radix prefix match!
                    let (matched, mut page_tbl, df_restored, hd_restored) = match rkv.match_and_restore(
                        &mut eng.kv,
                        if df_slot.is_some() { drafter.as_ref() } else { None },
                        &ptoks,
                        swa_slot,
                        df_slot.unwrap_or(0),
                        eng.stream.raw,
                    ) {
                        Ok(res) => res,
                        Err(e) => {
                            free_swa.push(swa_slot);
                            if let Some(d) = df_slot { free_df.push(d); }
                            let _ = req.tx.send(StreamEvent::Error(format!("radix error: {}", e)));
                            continue;
                        }
                    };

                    // In-flight prefix deduplication: if another active request is prefilling a longer shared prefix, wait!
                    if !active.is_empty() && rkv.should_defer_for_inflight(&ptoks, matched) {
                        rkv.release_pages(&mut eng.kv, &page_tbl);
                        free_swa.push(swa_slot);
                        if let Some(d) = df_slot { free_df.push(d); }
                        deferred.push_back((req, ptoks, vimgs, t_sub));
                        continue;
                    }

                    // Allocate pages required for the prompt + 1 decode token (never over-allocate +4096 near max_ctx!)
                    let need_initial_pages = (ptoks.len() + 1).div_ceil(KV_GLOBAL_PAGE);
                    let extra_needed = need_initial_pages.saturating_sub(page_tbl.len());
                    // Reserve realistic decode page headroom for every active sequence plus the incoming one
                    // (8192 tokens = 64 pages per sequence) so N-way admission never starves mid-decode.
                    let active_pairs: Vec<(usize, usize)> = active
                        .iter()
                        .map(|s| (s.max_tokens, s.gen_tokens.len()))
                        .collect();
                    let reserve_pages = decode_reserve_pages(&active_pairs, req.max_tokens, !active.is_empty());
                    let avail_plus_evict = eng.kv.free_pages.len()
                        + rkv.blocks.values().filter(|b| b.pin_children == 0 && rkv.active_refs[b.phys_page as usize] == 0).count();
                    if !active.is_empty() && extra_needed + reserve_pages > avail_plus_evict {
                        rkv.release_pages(&mut eng.kv, &page_tbl);
                        free_swa.push(swa_slot);
                        if let Some(d) = df_slot { free_df.push(d); }
                        deferred.push_back((req, ptoks, vimgs, t_sub));
                        break;
                    }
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
                            deferred.push_back((req, ptoks, vimgs, t_sub));
                            break;
                        }
                    }

                    // Register in-flight prefix checkpoints (every 1024 tok + final EOT boundary) for concurrent swarm dedup!
                    if ptoks.len() - matched >= 256 {
                        let mut cps = Vec::new();
                        let mut cur = 0u64;
                        let mut off = 0usize;
                        while off + KV_GLOBAL_PAGE <= ptoks.len() {
                            cur = hash_span(cur, &ptoks[off..off + KV_GLOBAL_PAGE]);
                            off += KV_GLOBAL_PAGE;
                            if off.is_multiple_of(1024) || off + KV_GLOBAL_PAGE > ptoks.len() {
                                cps.push((off, cur));
                            }
                        }
                        rkv.in_flight.push(InFlightPrefix {
                            req_id: req.id,
                            prefix_hashes: cps,
                        });
                    }

                    m_bg.prompt_tokens_total.fetch_add(ptoks.len() as u64, Ordering::Relaxed);
                    m_bg.cached_tokens_total.fetch_add(matched as u64, Ordering::Relaxed);
                    let _ = eng.kv.reset_hidraft_q_slot(swa_slot, eng.stream.raw);

                    // Spawn SuffixDrafterV5 asynchronously ONLY when sequence has a dflash_slot (saves 60 threads at N=64!)
                    let suffix = if df_slot.is_some() && ptoks.len() >= 24 {
                        Some(AsyncSuffixDrafter::spawn(&ptoks, tok.clone()))
                    } else {
                        None
                    };
                    let prompt_len = ptoks.len();
                    let hidraft_allow = std::env::var("GLIMMER_HIDRAFT").ok().as_deref() != Some("0");
                    let cur_hd_bytes: usize = active.iter().map(|s| s.hidraft_tail.capacity()).sum();
                    let need_hd_bytes = prompt_len.saturating_add(1024).saturating_mul(HD_TOK_Q8_BYTES);
                    let (hidraft_enabled, hidraft_base, hidraft_tail) = if let Some(hd_arc) = hd_restored {
                        if hidraft_allow && drafter.is_some() && df_slot.is_some() && hd_arc.len() == matched * HD_TOK_Q8_BYTES && prompt_len > 2048 {
                            let tail_cap = (prompt_len.saturating_sub(matched) + 512) * HD_TOK_Q8_BYTES;
                            (true, Some(hd_arc), Vec::with_capacity(tail_cap))
                        } else {
                            (false, None, Vec::new())
                        }
                    } else if hidraft_allow
                        && drafter.is_some()
                        && df_slot.is_some()
                        && matched == 0
                        && prompt_len > 2048
                        && cur_hd_bytes.saturating_add(need_hd_bytes) <= 12usize * 1024 * 1024 * 1024
                    {
                        (true, None, Vec::with_capacity(need_hd_bytes))
                    } else {
                        (false, None, Vec::new())
                    };
                    let history = ptoks.clone();

                    active.push(ActiveSeq {
                        req_id: req.id,
                        swa_slot,
                        dflash_slot: df_slot,
                        df_ring_start: if df_restored { matched.saturating_sub(DF_RING_CAP) } else { matched },
                        df_taps_seeded: if df_restored { matched.min(DF_RING_CAP) } else { 0 },
                        hidraft_enabled,
                        hidraft_base,
                        hidraft_tail,
                        hidraft_pending_bytes: 0,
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
                        max_tokens: req.max_tokens,
                        params: req.params,
                        stop_strings: req.stop_strings,
                        json_guard: FastJsonGuard::new(req.json_mode),
                        suffix,
                        planner: HybridDraftPlanner::new(req.params.seed),
                        gov: SpecGovernor::default(),
                        tx: req.tx,
                        t_submit: t_sub,
                        t_first_tok: None,
                        seen_thinking_switch: false,
                        started_in_thinking: req.started_in_thinking,
                        stopped_by_emit: false,
                        errored: false,
                        first_emitted: false,
                    });
                }
                while let Some(d) = deferred.pop_front() {
                    waiting.push_back(d);
                }
                // 2B. Dynamic DFlash-2 Slot Recycling: whenever a dflash_slot becomes free, immediately promote
                //     an active decoding sequence that started without one (zero idle drafter slots after slots 0..7 finish!)
                if drafter.is_some() && !free_df.is_empty() {
                    for s in active.iter_mut() {
                        if s.dflash_slot.is_none() && s.prefill_done && !s.json_guard.enabled {
                            if let Some(ds) = free_df.pop() {
                                s.dflash_slot = Some(ds);
                                s.df_ring_start = s.pos;
                                s.df_taps_seeded = 0;
                            } else {
                                break;
                            }
                        }
                    }
                }
                m_bg.active_seqs.store(active.len() as u64, Ordering::Relaxed);
                m_bg.waiting_seqs.store(waiting.len() as u64, Ordering::Relaxed);

                if active.is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }

                // 3. Step Execution:
                //    (A) Check if any sequence still needs prefill chunks (Sarathi-Serve chunked prefill!)
                //    (B) If ALL active sequences are decoding:
                //        - B == 1 with drafter -> Exact ZE DFlash-2 Tree (16) or SuffixDrafterV5 Burst (32)!
                //        - B in 2..=16 with drafter (and all have dflash_slot) -> Batched ZE DFlash-2 Speculation!
                //        - Else -> Pure Continuous Batched Decode (up to M=128)!
                let any_decoding = active.iter().any(|s| s.prefill_done);
                let prefill_indices: Vec<usize> = active
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.prefill_done)
                    .map(|(i, _)| i)
                    .collect();

                if !prefill_indices.is_empty() {
                    // Check if we can pack multiple short text prompts (no vision, total <= 512) into ONE batched prefill!
                    let short_batch: Vec<usize> = prefill_indices
                        .iter()
                        .copied()
                        .filter(|&i| active[i].vis_images.is_empty() && (active[i].prompt_len - active[i].pos) <= 128)
                        .collect();

                    if short_batch.len() >= 2 && (any_decoding || short_batch.len() > max_df_slots || drafter.is_none()) {
                        if let Err(e) = step_batched_short_prefill(
                            &mut eng,
                            drafter.as_ref(),
                            &mut active,
                            &short_batch,
                            &tok,
                            eos,
                            eot,
                            eom,
                        ) {
                            tracing::error!("batched short prefill error: {}", e);
                            let mut rev = short_batch.clone();
                            rev.sort_unstable_by(|a, b| b.cmp(a));
                            for idx in rev {
                                if idx < active.len() {
                                    let _ = active[idx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                                    finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                                }
                            }
                        }
                    } else {
                        // Shortest-Remaining-Prefill-First (SRPF): prevents short 4K/16K workers from starving behind 300K prefills!
                        let pidx = *prefill_indices
                            .iter()
                            .min_by_key(|&&i| active[i].prompt_len.saturating_sub(active[i].pos))
                            .unwrap();
                        let chunk_budget = if any_decoding {
                            mixed_batch_budget.min(eng.scratch.max_batch)
                        } else {
                            eng.scratch.max_batch
                        };
                        if active[pidx].hidraft_enabled {
                            if let Err(e) = flush_all_hidraft_pending(&eng, drafter.as_ref(), &mut active, true) {
                                tracing::error!("flush hidraft pending error: {}", e);
                            }
                        }
                        if let Err(e) = step_prefill_chunk(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active[pidx],
                            chunk_budget,
                            &tok,
                            eos,
                            eot,
                            eom,
                        ) {
                            let _ = active[pidx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, pidx, &mut free_swa, &mut free_df, "error", &m_bg);
                        }
                        if any_decoding {
                            let dec_indices: Vec<usize> = active
                                .iter()
                                .enumerate()
                                .filter(|(_, s)| s.prefill_done)
                                .map(|(i, _)| i)
                                .collect();
                            if let Some(dr) = drafter.as_ref().filter(|_| {
                                dec_indices.len() == 1
                                    && active[dec_indices[0]].dflash_slot.is_some()
                            }) {
                                let didx = dec_indices[0];
                                if let Err(e) = step_single_spec(
                                    &mut eng,
                                    dr,
                                    &mut rkv,
                                    &mut active[didx],
                                    &tok,
                                    eos,
                                    eot,
                                    eom,
                                    &m_bg,
                                ) {
                                    let _ = active[didx].tx.send(StreamEvent::Error(format!("mixed spec error: {}", e)));
                                    finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, didx, &mut free_swa, &mut free_df, "error", &m_bg);
                                }
                            } else if let Some(dr) = drafter.as_ref().filter(|_| {
                                (2..=16).contains(&dec_indices.len())
                                    && dec_indices.iter().filter(|&&i| active[i].dflash_slot.is_some() && active[i].df_taps_seeded >= 1 && !active[i].json_guard.enabled).count() * 2 >= dec_indices.len()
                            }) {
                                if let Err(e) = step_batched_spec(
                                    &mut eng,
                                    dr,
                                    &mut rkv,
                                    &mut active,
                                    &tok,
                                    eos,
                                    eot,
                                    eom,
                                    &m_bg,
                                ) {
                                    tracing::error!("mixed batched spec error: {}", e);
                                    let mut rev: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
                                    rev.sort_unstable_by(|a, b| b.cmp(a));
                                    for idx in rev {
                                        if idx < active.len() {
                                            let _ = active[idx].tx.send(StreamEvent::Error(format!("mixed batched spec error: {}", e)));
                                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                                        }
                                    }
                                }
                            } else if !dec_indices.is_empty() {
                                if let Err(e) = step_batched_decode_plain(
                                    &mut eng,
                                    drafter.as_ref(),
                                    &mut rkv,
                                    &mut active,
                                    &dec_indices,
                                    &tok,
                                    eos,
                                    eot,
                                    eom,
                                    &m_bg,
                                    max_df_slots,
                                ) {
                                    tracing::error!("mixed decode error: {}", e);
                                    let mut rev = dec_indices.clone();
                                    rev.sort_unstable_by(|a, b| b.cmp(a));
                                    for idx in rev {
                                        if idx < active.len() {
                                            let _ = active[idx].tx.send(StreamEvent::Error(format!("decode error: {}", e)));
                                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if let Some(dr) = drafter
                    .as_ref()
                    .filter(|_| active.len() == 1 && active[0].dflash_slot.is_some())
                {
                    // Single-sequence max-speed Exact ZE DFlash-2 + SuffixDrafterV5 M=32 Burst!
                    if let Err(e) = step_single_spec(
                        &mut eng,
                        dr,
                        &mut rkv,
                        &mut active[0],
                        &tok,
                        eos,
                        eot,
                        eom,
                        &m_bg,
                    ) {
                        let _ = active[0].tx.send(StreamEvent::Error(format!("spec error: {}", e)));
                        finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, 0, &mut free_swa, &mut free_df, "error", &m_bg);
                    }
                } else if let Some(dr) = drafter.as_ref().filter(|_| {
                    (2..=16).contains(&active.len())
                        && active.iter().filter(|s| s.dflash_slot.is_some() && s.df_taps_seeded >= 1 && !s.json_guard.enabled).count() * 2 >= active.len()
                }) {
                    // Mixed/Full Batched Exact ZE DFlash-2 Speculation (speculative slots NEVER stall when >draft_slots arrive!)
                    if let Err(e) = step_batched_spec(
                        &mut eng,
                        dr,
                        &mut rkv,
                        &mut active,
                        &tok,
                        eos,
                        eot,
                        eom,
                        &m_bg,
                    ) {
                        tracing::error!("batched spec error: {}", e);
                        isolate_batched_decode_error(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active,
                            &mut free_swa,
                            &mut free_df,
                            &m_bg,
                            "batched spec error",
                            &e,
                        );
                    }
                } else {
                    // High-concurrency Continuous Batching (N=1..128): ensure pages per seq so 1 OOM never kills healthy peers
                    let mut dec_idx: Vec<usize> = Vec::with_capacity(active.len());
                    let mut oom_drop: Vec<usize> = Vec::new();
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if let Err(e) = ensure_seq_pages(&mut eng, &mut rkv, seq, 2, m_bg.max_ctx) {
                            tracing::error!("seq {} decode KV OOM (evicting only this seq): {}", seq.req_id, e);
                            oom_drop.push(idx);
                        } else {
                            dec_idx.push(idx);
                        }
                    }
                    if !oom_drop.is_empty() {
                        for &idx in oom_drop.iter().rev() {
                            let _ = active[idx].tx.send(StreamEvent::Error("KV pool exhausted during decode".into()));
                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                        }
                        dec_idx = (0..active.len()).collect();
                    }
                    if !dec_idx.is_empty() {
                        if let Err(e) = step_batched_decode_plain(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &dec_idx, &tok, eos, eot, eom, &m_bg, max_df_slots) {
                            tracing::error!("batched decode error: {}", e);
                            isolate_batched_decode_error(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                &mut free_swa,
                                &mut free_df,
                                &m_bg,
                                "decode error",
                                &e,
                            );
                        }
                    }
                }

                // 4. Reap completed or disconnected sequences (saving Radix prefix snapshot on completion!)
                let mut i = active.len();
                while i > 0 {
                    i -= 1;
                    let s = &active[i];
                    let done_ctx = s.prefill_done && s.pos + 1 >= m_bg.max_ctx;
                    let done_len = s.prefill_done && (s.gen_tokens.len() >= s.max_tokens || done_ctx);
                    let done_json = s.json_guard.enabled && s.json_guard.finished;
                    let closed = s.tx.is_closed();
                    let hit_stop = s.stop_strings.iter().any(|st| !st.is_empty() && s.gen_text.ends_with(st));
                    if s.stopped_by_emit || done_len || done_json || closed || hit_stop {
                        let reason = if s.errored { "error" } else if done_len { "length" } else { "stop" };
                        finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, i, &mut free_swa, &mut free_df, reason, &m_bg);
                    }
                }
            }
        })
        .expect("failed to spawn scheduler thread");

    EngineSchedulerHandle {
        req_tx,
        metrics,
        next_id: AtomicU64::new(0),
    }
}
fn decode_reserve_pages(active: &[(usize, usize)], new_max_tokens: usize, has_active: bool) -> usize {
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

/// On a batched decode failure, isolate KV OOM to a single active sequence when peers remain so one
/// short-headroom sequence never kills the entire batch. Non-OOM errors (or a sole sequence) still
/// finish all remaining sequences with the error.
fn isolate_batched_decode_error(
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
        // Evict the single sequence with the smallest generated length (newest req_id on ties).
        let victim = active
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| (s.gen_tokens.len(), std::cmp::Reverse(s.req_id)))
            .map(|(i, _)| i)
            .unwrap_or(0);
        tracing::error!(
            "{} on req {}: {} (isolating to this sequence only)",
            label,
            active[victim].req_id,
            msg
        );
        let _ = active[victim]
            .tx
            .send(StreamEvent::Error(format!("{}: {}", label, msg)));
        finish_seq(eng, drafter, rkv, active, victim, free_swa, free_df, "error", metrics);
        return;
    }
    while !active.is_empty() {
        let idx = active.len() - 1;
        let _ = active[idx]
            .tx
            .send(StreamEvent::Error(format!("{}: {}", label, msg)));
        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
    }
}
fn finish_seq(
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
    if seq.hidraft_pending_bytes > 0 {
        if let Some(df) = drafter {
            let _ = flush_hidraft_pending(eng, df, &mut seq, true);
        }
    }
    rkv.in_flight.retain(|inf| inf.req_id != seq.req_id);

    // Cache multi-turn prefixes >= 512 tokens into 16-tok CoW Radix cache without evicting short vision checkpoints!
    if seq.prefill_done && seq.history.len() >= 512 {
        let _ = rkv.insert_prefix(
            &mut eng.kv,
            if seq.dflash_slot.is_some() && seq.df_taps_seeded > 0 && seq.hidraft_staged_len == 0 { drafter } else { None },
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

    let now = Instant::now();
    let ttft_ms = seq.t_first_tok.map(|t| (t - seq.t_submit).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let gen_ms = seq.t_first_tok.map(|t| (now - t).as_secs_f64() * 1000.0).unwrap_or(0.0);
    let draft_n_accepted = seq.gen_tokens.len().saturating_sub(seq.decode_steps.max(1));
    if !seq.errored {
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
            finish_reason: reason.to_string(),
            logprobs,
        });
    }
    metrics.active_seqs.store(active.len() as u64, Ordering::Relaxed);
}
#[cfg(test)]
mod tests {
    use super::logprobs::{compute_emitted_and_top_logprobs, emit_seq_token_isolated};
    use super::{decode_reserve_pages, ActiveSeq, StreamEvent};
    use crate::chat::FastJsonGuard;
    use crate::planner::HybridDraftPlanner;
    use crate::spec::{SampleParams, SpecGovernor};
    use crate::tokenizer::Tokenizer;
    use std::time::Instant;
    use tokio::sync::mpsc;

    #[test]
    fn full_vocab_lse_logprob_is_exact_and_missing_token_fails() {
        // Full vocab has logits [4.0, 2.0, 1.0] plus tail logits outside top-2 (say 100 tokens at 1.5)
        let mut all_logits = vec![4.0f64, 2.0];
        all_logits.extend(std::iter::repeat_n(1.5, 100));
        let max_l = all_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = (max_l + all_logits.iter().map(|v| (v - max_l).exp()).sum::<f64>().ln()) as f32;

        let top_ids = [10i32, 20];
        let top_vals = [4.0f32, 2.0];
        let (lp, tops) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 2).unwrap();
        let expected_20 = (2.0f64 - lse as f64) as f32;
        assert!((lp - expected_20).abs() < 1e-6, "got={} expected={}", lp, expected_20);
        assert_eq!(tops.len(), 2);
        assert_eq!(tops[0].0, 10);
        assert!((tops[0].1 - ((4.0f64 - lse as f64) as f32)).abs() < 1e-6);

        // chosen != argmax with top_n=1 returns argmax in top_logprobs and chosen in logprob
        let (lp1, tops1) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 1).unwrap();
        assert!((lp1 - expected_20).abs() < 1e-6);
        assert_eq!(tops1.len(), 1);
        assert_eq!(tops1[0].0, 10);

        // top_n=0 returns empty top_logprobs while still computing chosen logprob
        let (lp0, tops0) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 0).unwrap();
        assert!((lp0 - expected_20).abs() < 1e-6);
        assert!(tops0.is_empty());

        // Missing emitted_id must fail loudly (no -100.0 fallback)
        assert!(compute_emitted_and_top_logprobs(999, &top_ids, &top_vals, lse, 2).is_err());
        // Non-finite or sentinel row_lse must fail loudly
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, f32::NAN, 2).is_err());
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, -1e30f32, 2).is_err());
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, 1e25f32, 2).is_err());

        // Tiny positive rounding noise <= 1e-4 clamps to 0.0; > 1e-4 rejects
        let (lp_clamp, _) = compute_emitted_and_top_logprobs(10, &[10], &[4.0], 3.99995, 1).unwrap();
        assert_eq!(lp_clamp, 0.0);
        assert!(compute_emitted_and_top_logprobs(10, &[10], &[4.0], 3.9, 1).is_err());
        // Sentinel slots (v <= -1e29) are filtered cleanly
        assert!(compute_emitted_and_top_logprobs(0, &[0, 10], &[-1e30, 4.0], lse, 2).is_err());
    }

    #[test]
    fn admission_decode_reserve_backpressures_262k_pool_without_blocking_single_request() {
        // Empty batch never reserves: a single huge prompt can be admitted up to max_ctx - 1.
        assert_eq!(decode_reserve_pages(&[], 1_000_000, false), 0);
        assert_eq!(decode_reserve_pages(&[], 512, false), 0);

        // 8192-token cap => 64 pages per sequence (128 tok/page).
        assert_eq!(decode_reserve_pages(&[], 8192, true), 64);
        assert_eq!(decode_reserve_pages(&[], 100_000, true), 64);
        // Remaining headroom shrinks as generation progresses.
        assert_eq!(decode_reserve_pages(&[(6000, 500)], 6000, true), 43 + 47);
        // A sequence that already decoded past its reserve contributes 0 (saturating_sub).
        assert_eq!(decode_reserve_pages(&[(6000, 12000)], 4096, true), 32);

        // Simulate 262,144-token pool (2,048 pages of 128): 5K prompt + ~5.5K xhigh decode requests.
        const POOL_PAGES_262K: usize = 2048;
        let prompt_pages = (5000usize + 1).div_ceil(128);
        let mut active: Vec<(usize, usize)> = Vec::new();
        let mut admitted = 0usize;
        let mut used_pages = 0usize;
        for _ in 0..64 {
            let reserve = decode_reserve_pages(&active, 5500, !active.is_empty());
            let avail = POOL_PAGES_262K.saturating_sub(used_pages);
            if !active.is_empty() && prompt_pages + reserve > avail {
                continue; // queues cleanly instead of over-admitting into mid-decode OOM
            }
            used_pages += prompt_pages;
            active.push((5500, 0));
            admitted += 1;
        }
        // Realistic decode headroom caps concurrency well below 64 while still admitting a healthy batch.
        assert!((10..=24).contains(&admitted), "admitted={}", admitted);
        // And the reserved headroom for every admitted sequence is actually backed by free pages.
        let total_reserve: usize = active.iter().map(|&(m, g)| decode_reserve_pages(&[(m, g)], 0, true)).sum();
        assert!(used_pages + total_reserve <= POOL_PAGES_262K + 64);

        // On a 1M-token pool (8,192 pages), the same workload admits all 20 slots concurrently.
        let mut active_1m: Vec<(usize, usize)> = Vec::new();
        let mut used_1m = 0usize;
        for _ in 0..20 {
            let reserve = decode_reserve_pages(&active_1m, 5500, !active_1m.is_empty());
            assert!(prompt_pages + reserve <= 8192 - used_1m);
            used_1m += prompt_pages;
            active_1m.push((5500, 0));
        }
        assert_eq!(active_1m.len(), 20);
    }

    #[test]
    fn eom_eot_control_tokens_stay_aligned_with_completion_tokens_and_isolate_errors() {
        let tok = Tokenizer::from_test_pieces(&[
            ("hi", false),         // 0
            ("<|eom|>", true),     // 1
            ("<|eot|>", true),     // 2
            ("<|eos|>", true),     // 3
        ]);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut seq = ActiveSeq {
            req_id: 1,
            swa_slot: 0,
            dflash_slot: None,
            df_ring_start: 0,
            df_taps_seeded: 0,
            hidraft_enabled: false,
            hidraft_base: None,
            hidraft_tail: Vec::new(),
            hidraft_pending_bytes: 0,
            hidraft_staged_len: 0,
            hidraft_planned_pages: Vec::new(),
            hidraft_far_staged: false,
            turn_ckpt_saved: false,
            page_tbl: Vec::new(),
            prompt_tokens: Vec::new(),
            vis_images: Vec::new(),
            prompt_len: 1,
            cached_len: 0,
            pos: 1,
            prefill_done: true,
            anchor: 0,
            gen_tokens: Vec::new(),
            decode_steps: 0,
            logprobs_top_n: Some(1),
            logprobs: Vec::new(),
            history: Vec::new(),
            gen_text: String::new(),
            max_tokens: 4,
            params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 64, min_p: 0.0, seed: 1 },
            stop_strings: Vec::new(),
            json_guard: FastJsonGuard::new(false),
            suffix: None,
            planner: HybridDraftPlanner::new(1),
            gov: SpecGovernor::default(),
            tx,
            t_submit: Instant::now(),
            t_first_tok: None,
            seen_thinking_switch: false,
            started_in_thinking: true,
            stopped_by_emit: false,
            errored: false,
            first_emitted: false,
        };

        // Transitional <|eot|> (2) and <|eom|> (1) should feed parser text with logprob:None without incrementing gen_tokens/logprobs
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 2, 3, 2, 1, Some((&[2], &[1.0], 2.0))));
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 1, 3, 2, 1, Some((&[1], &[1.0], 2.0))));
        assert_eq!(seq.gen_tokens.len(), 0);
        assert_eq!(seq.logprobs.len(), 0);

        // Normal token 0 increments both gen_tokens & logprobs and sends Some(logprob) atomically
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some((&[0], &[2.0], 2.5))));
        assert_eq!(seq.gen_tokens.len(), 1);
        assert_eq!(seq.logprobs.len(), 1);

        let ev0 = rx.try_recv().unwrap();
        let ev1 = rx.try_recv().unwrap();
        let ev2 = rx.try_recv().unwrap();
        assert!(matches!(ev0, StreamEvent::Token { id: 2, logprob: None, .. }));
        assert!(matches!(ev1, StreamEvent::Token { id: 1, logprob: None, .. }));
        assert!(matches!(ev2, StreamEvent::Token { id: 0, logprob: Some(_), .. }));

        // Bad LSE isolates just this seq without panicking
        assert!(emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some((&[0], &[2.0], -1e30))));
        assert!(seq.errored);
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
    }
}
