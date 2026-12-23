//! Single-GPU-Thread Continuous-Batching + Sarathi-Serve Mixed Prefill/Decode
//! + 16-Tok CoW Radix Prefix Cache + Exact ZE DFlash-2 (Single & Batched) Scheduler!

use crate::chat::{FastJsonGuard, PromptPart};
use crate::cuda::{cudaMemcpyAsync, cuda_check, CUDA_MEMCPY_DEVICE_TO_DEVICE};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP, HD_LOCAL_TOKENS, HD_PAGE, HD_TOK_Q8_BYTES};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::{glimmer_compact_tree, glimmer_hidraft_commit_q_path, TokenMeta};
use crate::planner::HybridDraftPlanner;
use crate::radix::{hash_span, InFlightPrefix, RadixKvManager};
use crate::spec::{
    build_ze_tree, exp_race_draw, target_dist, verify_ze_tree, AsyncSuffixDrafter, DraftTree,
    SampleParams, SpecGovernor,
};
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
    pub tx: mpsc::UnboundedSender<StreamEvent>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Token {
        _token_id: u32,
        text: String,
    },
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        ttft_ms: f64,
        gen_ms: f64,
        finish_reason: String,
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
    first_emitted: bool,
}

impl ActiveSeq {
    fn emit_token(&mut self, tok: &Tokenizer, id: u32, eos: u32, eot: u32, eom: u32) -> bool {
        if self.t_first_tok.is_none() {
            self.t_first_tok = Some(Instant::now());
        }
        if id == eos {
            self.stopped_by_emit = true;
            return true;
        }
        if id == eom {
            if self.started_in_thinking && !self.seen_thinking_switch {
                self.seen_thinking_switch = true;
            }
            let piece = tok.decode_one(id);
            self.gen_text.push_str(piece);
            let _ = self.tx.send(StreamEvent::Token { _token_id: id, text: piece.to_string() });
            return false;
        }
        if id == eot {
            if self.started_in_thinking && !self.seen_thinking_switch && !self.gen_text.contains("<|start|>assistant to=") {
                self.seen_thinking_switch = true;
                // First `<|eot|>` ends thinking; continue decoding `assistant to=user` / `to=<tool>`!
                let piece = tok.decode_one(id);
                self.gen_text.push_str(piece);
                let _ = self.tx.send(StreamEvent::Token { _token_id: id, text: piece.to_string() });
                return false;
            }
            self.stopped_by_emit = true;
            return true;
        }
        if self.max_tokens == 0 {
            self.stopped_by_emit = true;
            return true;
        }
        self.gen_tokens.push(id);
        let bytes = tok.decode_token_bytes(id);
        self.json_guard.advance(bytes);
        let piece = tok.decode_one(id);
        self.gen_text.push_str(piece);
        if self.started_in_thinking && !self.seen_thinking_switch && self.gen_text.contains("<|start|>assistant to=") {
            self.seen_thinking_switch = true;
        }
        let _ = self.tx.send(StreamEvent::Token { _token_id: id, text: piece.to_string() });

        if self.gen_tokens.len() >= self.max_tokens {
            self.stopped_by_emit = true;
            return true;
        }
        if self.json_guard.enabled && self.json_guard.finished {
            self.stopped_by_emit = true;
            return true;
        }
        for stop in &self.stop_strings {
            if !stop.is_empty() && self.gen_text.ends_with(stop) {
                self.stopped_by_emit = true;
                return true;
            }
        }
        false
    }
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
    drafter: Option<DFlash2Drafter>,
    vision: Option<VisionEncoder>,
    mmproj_swap_path: Option<std::path::PathBuf>,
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
            let mut waiting: VecDeque<(GenRequest, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>, Instant)> =
                VecDeque::new();
            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut free_swa: Vec<usize> = (0..eng.kv.max_swa_slots).rev().collect();
            let max_df_slots = drafter.as_ref().map(|d| d.max_slots).unwrap_or(0);
            let mut free_df: Vec<usize> = (0..max_df_slots).rev().collect();
            let mut vis_cache: FxHashMap<u64, Arc<EncodedImage>> = FxHashMap::default();

            let eos = eng.weights.cfg.eos_token_id;
            let eot = eng.weights.cfg.eot_token_id;
            let eom = tok.piece_id("<|eom|>").unwrap_or(u32::MAX);
            let img_start_id = tok.piece_id("<|image_start|>").unwrap_or(200000);
            let img_end_id = tok.piece_id("<|image_end|>").unwrap_or(200000);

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

            loop {
                // 1. Drain newly arrived requests (block when completely idle -> 0.000 CPU cores!)
                if active.is_empty() && waiting.is_empty() {
                    match req_rx.blocking_recv() {
                        Some(req) => {
                            let t_sub = Instant::now();
                            match prepare_request(&req, &tok, vision.as_ref(), mmproj_swap_path.as_deref(), &mut vis_cache, img_start_id, img_end_id) {
                                Ok((ptoks, vimgs)) => waiting.push_back((req, ptoks, vimgs, t_sub)),
                                Err(e) => { let _ = req.tx.send(StreamEvent::Error(format!("{}", e))); }
                            }
                        }
                        None => break,
                    }
                }
                while let Ok(req) = req_rx.try_recv() {
                    let t_sub = Instant::now();
                    match prepare_request(&req, &tok, vision.as_ref(), mmproj_swap_path.as_deref(), &mut vis_cache, img_start_id, img_end_id) {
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
                    let need_initial_pages = ((ptoks.len() + 1) + KV_GLOBAL_PAGE - 1) / KV_GLOBAL_PAGE;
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
                            if off % 1024 == 0 || off + KV_GLOBAL_PAGE > ptoks.len() {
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
                            if dec_indices.len() == 1
                                && drafter.is_some()
                                && active[dec_indices[0]].dflash_slot.is_some()
                            {
                                let didx = dec_indices[0];
                                if let Err(e) = step_single_spec(
                                    &mut eng,
                                    drafter.as_ref().unwrap(),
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
                            } else if dec_indices.len() >= 2
                                && dec_indices.len() <= 16
                                && drafter.is_some()
                                && dec_indices.iter().filter(|&&i| active[i].dflash_slot.is_some() && active[i].df_taps_seeded >= 1 && !active[i].json_guard.enabled).count() * 2 >= dec_indices.len()
                            {
                                if let Err(e) = step_batched_spec(
                                    &mut eng,
                                    drafter.as_ref().unwrap(),
                                    &mut rkv,
                                    &mut active,
                                    &tok,
                                    eos,
                                    eot,
                                    eom,
                                    &m_bg,
                                ) {
                                    tracing::warn!("mixed batched spec fallback: {}", e);
                                    let dec_now: Vec<usize> = active.iter().enumerate().filter(|(_, s)| s.prefill_done).map(|(i, _)| i).collect();
                                    let _ = step_batched_decode_plain(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &dec_now, &tok, eos, eot, eom, &m_bg, max_df_slots);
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
                } else if active.len() == 1 && drafter.is_some() && active[0].dflash_slot.is_some() {
                    // Single-sequence max-speed Exact ZE DFlash-2 + SuffixDrafterV5 M=32 Burst!
                    if let Err(e) = step_single_spec(
                        &mut eng,
                        drafter.as_ref().unwrap(),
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
                } else if active.len() >= 2
                    && active.len() <= 16
                    && drafter.is_some()
                    && active.iter().filter(|s| s.dflash_slot.is_some() && s.df_taps_seeded >= 1 && !s.json_guard.enabled).count() * 2 >= active.len()
                {
                    // Mixed/Full Batched Exact ZE DFlash-2 Speculation (speculative slots NEVER stall when >draft_slots arrive!)
                    if let Err(e) = step_batched_spec(
                        &mut eng,
                        drafter.as_ref().unwrap(),
                        &mut rkv,
                        &mut active,
                        &tok,
                        eos,
                        eot,
                        eom,
                        &m_bg,
                    ) {
                        tracing::warn!("batched spec fallback: {}", e);
                        let all_idx: Vec<usize> = (0..active.len()).collect();
                        if let Err(e2) = step_batched_decode_plain(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &all_idx, &tok, eos, eot, eom, &m_bg, max_df_slots) {
                            tracing::error!("batched decode fallback error: {}", e2);
                            while !active.is_empty() {
                                let idx = active.len() - 1;
                                let _ = active[idx].tx.send(StreamEvent::Error(format!("decode error: {}", e2)));
                                finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                            }
                        }
                    }
                } else {
                    // High-concurrency Continuous Batching (N=1..128)
                    let all_idx: Vec<usize> = (0..active.len()).collect();
                    if let Err(e) = step_batched_decode_plain(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &all_idx, &tok, eos, eot, eom, &m_bg, max_df_slots) {
                        tracing::error!("batched decode error: {}", e);
                        while !active.is_empty() {
                            let idx = active.len() - 1;
                            let _ = active[idx].tx.send(StreamEvent::Error(format!("decode error: {}", e)));
                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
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
                        let reason = if done_len { "length" } else { "stop" };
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

fn prepare_request(
    req: &GenRequest,
    tok: &Tokenizer,
    vision: Option<&VisionEncoder>,
    mmproj_swap_path: Option<&std::path::Path>,
    vis_cache: &mut FxHashMap<u64, Arc<EncodedImage>>,
    img_start_id: u32,
    img_end_id: u32,
) -> Result<(Vec<u32>, Vec<(usize, Arc<EncodedImage>)>)> {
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
                    let vis_tmp = VisionEncoder::load(mp)?;
                    let e = Arc::new(vis_tmp.encode_image_bytes(bytes, 896 * 896)?);
                    drop(vis_tmp);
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
) -> u32 {
    if !guard.enabled {
        let dist = target_dist(ids, vals, params);
        return if params.temperature <= 1e-5 {
            dist[0].0
        } else {
            exp_race_draw(&dist, params.seed, abs_pos).0
        };
    }
    let mut f_ids = Vec::with_capacity(ids.len());
    let mut f_vals = Vec::with_capacity(vals.len());
    for (&id, &v) in ids.iter().zip(vals.iter()) {
        if guard.allow_bytes(tok.decode_token_bytes(id as u32)) {
            f_ids.push(id);
            f_vals.push(v);
        }
    }
    let dist = if f_ids.is_empty() {
        target_dist(ids, vals, params)
    } else {
        target_dist(&f_ids, &f_vals, params)
    };
    if params.temperature <= 1e-5 {
        dist[0].0
    } else {
        exp_race_draw(&dist, params.seed, abs_pos).0
    }
}

fn step_prefill_chunk(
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
    let (ti, tv) = eng.forward_step_mixed(
        &chunk_toks,
        &meta,
        &seq.page_tbl,
        seq.pos + chunk,
        want,
        false,
        capture_taps,
        if vis_count > 0 { Some(&chunk_vis_embds) } else { None },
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
        let first = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &seq.json_guard, tok);
        seq.anchor = first;
        seq.first_emitted = true;
        seq.emit_token(tok, first, eos, eot, eom);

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

fn ensure_seq_pages(eng: &mut GlimmerEngine, rkv: &mut RadixKvManager, seq: &mut ActiveSeq, extra_toks: usize, max_ctx: usize) -> Result<()> {
    let target_len = (seq.pos + extra_toks).min(max_ctx);
    let need = (target_len + KV_GLOBAL_PAGE - 1) / KV_GLOBAL_PAGE;
    if seq.page_tbl.len() < need {
        let add = rkv.alloc_pages(&mut eng.kv, need - seq.page_tbl.len())?;
        seq.page_tbl.extend_from_slice(&add);
    }
    Ok(())
}

fn step_single_spec(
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

    let use_ze = std::env::var("GLIMMER_TREE_MODE").ok().as_deref() == Some("ze");
    let tree_opt = if tree_opt.is_some() {
        tree_opt
    } else if !seq.json_guard.enabled && seq.df_taps_seeded >= 1 && seq.gov.should_speculate() && rem_ctx > 32 {
        let (df_pos0, df_ctx_len, df_ctx_beg) = if seq.hidraft_enabled && seq.pos >= HD_LOCAL_TOKENS + HD_PAGE {
            if seq.hidraft_staged_len == 0 || seq.hidraft_staged_len + 16 > 2048 {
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
        let lat = df.draft_block_with_beg(eng, seq.anchor, df_pos0, dslot, df_ctx_len, df_ctx_beg, 16)?;
        if use_ze {
            Some(build_ze_tree(seq.anchor, &lat, seq.pos + 1, &seq.params, 16, seq.pos))
        } else {
            // Dynamic 8/16/24/32 hybrid tree at short/med ctx (<=16K); 16-node (1x KV scan) at long ctx (>=16K)!
            let max_n = if seq.pos < 16384 { 32 } else { 16 };
            Some(seq.planner.build_tree(seq.anchor, &lat, &seq.params, max_n, [0.01, 0.03, 0.05], &seq.history))
        }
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

        let (ti, tv) = eng.forward_step_ex(
            &toks_i32, &meta, &seq.page_tbl, seq.pos + n_nodes, n_nodes, true, true,
        )?;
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
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            let syn_pos: Vec<i32> = (0..n_keep).map(|i| (seq.hidraft_staged_len + i) as i32).collect();
            df.inject_taps_ex(
                eng.scratch.taps_buf.ptr,
                &syn_pos,
                &slots,
                Some(&mut seq.hidraft_tail),
                true,
                eng.stream.raw,
            )?;
            seq.hidraft_staged_len += n_keep;
        } else {
            let positions: Vec<i32> = (0..n_keep).map(|i| (seq.pos + i) as i32).collect();
            df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
        }
        seq.df_taps_seeded += n_keep;

        seq.history.push(seq.anchor);
        let mut stopped = false;
        for &t in &accepted {
            seq.history.push(t);
            if seq.emit_token(tok, t, eos, eot, eom) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
        metrics.spec_steps_total.fetch_add(1, Ordering::Relaxed);
        metrics.spec_accepted_total.fetch_add(n_keep as u64, Ordering::Relaxed);
        metrics.gen_tokens_total.fetch_add(n_keep as u64, Ordering::Relaxed);

        if let Some(ref mut sf) = seq.suffix {
            if used_suffix { sf.on_verify(accepted.len(), bonus); }
        }
        if !used_suffix { seq.gov.record(n_keep); }

        if !stopped {
            seq.anchor = bonus;
            seq.emit_token(tok, bonus, eos, eot, eom);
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
        let (ti, tv) = eng.forward_step_ex(&[seq.anchor as i32], &meta, &seq.page_tbl, seq.pos + 1, 1, true, true)?;
        if seq.hidraft_enabled && seq.hidraft_staged_len > 0 {
            df.inject_taps_ex(
                eng.scratch.taps_buf.ptr,
                &[seq.hidraft_staged_len as i32],
                &[dslot as i32],
                Some(&mut seq.hidraft_tail),
                true,
                eng.stream.raw,
            )?;
            seq.hidraft_staged_len += 1;
        } else if seq.hidraft_enabled {
            df.inject_taps_ex(
                eng.scratch.taps_buf.ptr,
                &[seq.pos as i32],
                &[dslot as i32],
                Some(&mut seq.hidraft_tail),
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
        let nxt = sample_with_guard(&ti, &tv, &seq.params, seq.pos, &seq.json_guard, tok);
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        seq.emit_token(tok, nxt, eos, eot, eom);
    }
    Ok(())
}

/// Mixed/Full Batched Exact ZE DFlash-2 Speculation for B = 2..24 concurrent sequences!
/// Sequences with a seeded `dflash_slot` speculate in ONE batched draft + ONE batched target verify pass
/// (firing Shared-KV 4x/8x Q4_1 FlashDecoding!), while any non-drafted or newly promoted sequences
/// piggyback 1 plain decode token in the EXACT SAME target forward pass!
fn step_batched_spec(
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
    let (ti, tv) = eng.forward_step_ex(&all_toks, &all_meta, &flat_ptbl, max_kv, total_m, true, true)?;

    // Verify each speculative sequence, compact KV/taps, pack all committed taps (plus newly promoted plain seq taps!),
    // and call df.inject_taps ONCE for the entire batch!
    let tap_row_bytes = 33280 * 2;
    let mut pack_cursor = 0usize;
    let mut all_tap_pos: Vec<i32> = Vec::with_capacity(total_m);
    let mut all_tap_slots: Vec<i32> = Vec::with_capacity(total_m);

    for (k, &si) in spec_idx.iter().enumerate() {
        let off = tree_offs[k];
        let n_nodes = trees[k].tokens.len();
        let seq = &mut active[si];
        let (path, accepted, bonus) = verify_ze_tree(
            &trees[k],
            &ti[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK],
            &tv[off * MAX_TOPK..(off + n_nodes) * MAX_TOPK],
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
            df.inject_taps_ex(
                src_ptr,
                &syn_pos,
                &syn_slots,
                Some(&mut seq.hidraft_tail),
                true,
                eng.stream.raw,
            )?;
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
        for &t in &accepted {
            seq.history.push(t);
            if seq.emit_token(tok, t, eos, eot, eom) {
                stopped = true;
                break;
            }
        }
        seq.pos += n_keep;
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
            seq.emit_token(tok, bonus, eos, eot, eom);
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
        let row_ids = &ti[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let row_vals = &tv[off * MAX_TOPK..(off + 1) * MAX_TOPK];
        let nxt = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok);
        seq.anchor = nxt;
        metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
        seq.emit_token(tok, nxt, eos, eot, eom);
    }

    if !all_tap_pos.is_empty() {
        df.inject_taps(eng.scratch.taps_buf.ptr, &all_tap_pos, &all_tap_slots, eng.stream.raw)?;
    }
    Ok(())
}

/// Pack multiple short text prompts arriving concurrently into ONE batched prefill pass (eliminates N*25ms serial stall!)
/// Captures & injects DFlash-2 context taps for all slot-holding sequences so N=2..16 speculation keeps full prompt context!
fn step_batched_short_prefill(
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
            let cnt = (pre_toks.len() - off).min(eng.scratch.max_batch);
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
        let (ti, tv) = eng.forward_step_ex(
            &fin_toks[off..off + cnt],
            &fin_meta[off..off + cnt],
            &flat_ptbl,
            fin_max_kv,
            cnt,
            cnt <= 64,
            any_fin_df,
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
            let first = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok);
            seq.anchor = first;
            seq.first_emitted = true;
            seq.emit_token(tok, first, eos, eot, eom);
        }
        off += cnt;
    }
    Ok(())
}

/// Plain Continuous-Batched Decode (handles N = 1..128 active sequences in a single forward pass!)
fn step_batched_decode_plain(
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
        let (ti, tv) = eng.forward_step_ex(
            &toks_i32[off..off + cnt],
            &meta[off..off + cnt],
            &flat_ptbl,
            max_kv,
            cnt,
            cnt <= 64,
            need_taps,
        )?;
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
            let row_ids = &ti[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let row_vals = &tv[j * MAX_TOPK..(j + 1) * MAX_TOPK];
            let nxt = sample_with_guard(row_ids, row_vals, &seq.params, seq.pos, &seq.json_guard, tok);
            seq.anchor = nxt;
            metrics.gen_tokens_total.fetch_add(1, Ordering::Relaxed);
            seq.emit_token(tok, nxt, eos, eot, eom);
        }
        off += cnt;
    }
    Ok(())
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
    let seq = active.swap_remove(idx);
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
    let _ = seq.tx.send(StreamEvent::Done {
        prompt_tokens: seq.prompt_len,
        cached_tokens: seq.cached_len,
        completion_tokens: seq.gen_tokens.len(),
        ttft_ms,
        gen_ms,
        finish_reason: reason.to_string(),
    });
    metrics.active_seqs.store(active.len() as u64, Ordering::Relaxed);
}
