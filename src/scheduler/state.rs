//! Shared scheduler state: request/event/metrics types, per-sequence state, and the scheduler handle.

use super::logprobs::TokenLogprob;
use crate::chat::{FastJsonGuard, PromptPart};
use crate::dflash::DFlash2Drafter;
use crate::engine::GlimmerEngine;
use crate::planner::HybridDraftPlanner;
use crate::spec::{AsyncSuffixDrafter, SampleParams, SpecGovernor};
use crate::vision::EncodedImage;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use anyhow::Result;
use tokio::sync::mpsc;

/// Request queued for admission: (request, tokenized prompt ids, images, submit time).
pub(super) type PendingRequest = (GenRequest, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>, Instant);

pub struct GenRequest {
    pub id: u64,
    pub prompt_parts: Vec<PromptPart>,
    pub max_tokens: usize,
    pub params: SampleParams,
    pub stop_strings: Vec<String>,
    pub json_mode: bool,
    pub grammar: Option<llguidance::Matcher>,
    pub started_in_thinking: bool,
    pub logprobs_top_n: Option<usize>,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    PromptProgress {
        total: usize,
        cache: usize,
        processed: usize,
        time_ms: u64,
    },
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
    pub radix_evictions_total: AtomicU64,
    pub snap_evictions_total: AtomicU64,
    pub hidraft_strips_total: AtomicU64,
    pub radix_miss_no_snap_total: AtomicU64,
    pub queue_wait_ms_total: AtomicU64,
    pub queue_wait_ms_last: AtomicU64,
    pub swa_snaps_count: AtomicU64,
    pub swa_dflash_bytes: AtomicU64,
    pub hidraft_snap_bytes: AtomicU64,
    pub vis_cache_bytes: AtomicU64,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub model_name: String,
}

impl ServerMetrics {
    pub(super) fn sync_cache_stats(&self, rkv: &crate::radix::RadixKvManager, vis_cache_bytes: usize) {
        self.radix_evictions_total.store(rkv.evictions, Ordering::Relaxed);
        self.snap_evictions_total.store(rkv.swa_snaps.snap_evictions, Ordering::Relaxed);
        self.hidraft_strips_total.store(rkv.swa_snaps.hidraft_strips, Ordering::Relaxed);
        self.radix_miss_no_snap_total.store(rkv.miss_no_snap, Ordering::Relaxed);
        self.swa_snaps_count.store(rkv.swa_snaps.len() as u64, Ordering::Relaxed);
        self.swa_dflash_bytes.store(rkv.swa_snaps.swa_dflash_total_bytes() as u64, Ordering::Relaxed);
        self.hidraft_snap_bytes.store(rkv.swa_snaps.hidraft_total_bytes() as u64, Ordering::Relaxed);
        self.vis_cache_bytes.store(vis_cache_bytes as u64, Ordering::Relaxed);
    }
}

pub(super) struct ActiveSeq {
    pub(super) req_id: u64,
    pub(super) swa_slot: usize,
    pub(super) dflash_slot: Option<usize>,
    pub(super) df_ring_start: usize,  // First position populated in this dflash_slot (supports dynamic slot promotion!)
    pub(super) df_taps_seeded: usize, // Count of taps injected into this dflash_slot
    pub(super) df_wait_steps: usize,  // Decode steps spent unslotted (draft_pool fairness aging)
    pub(super) df_tenure_steps: usize, // Decode steps spent holding a dflash_slot (draft_pool hysteresis)
    pub(super) df_ema: f64,          // EMA of committed tokens from gov.ema_committed (init 2.5)
    // Native Glimmer Forge HiDraft (arXiv:2612.14420) zero-copy Arc base + append-only tail (0 WDDM Shared GPU!)
    pub(super) hidraft_enabled: bool,
    pub(super) hidraft_base: Option<Arc<Vec<u8>>>,
    pub(super) hidraft_tail: Vec<u8>,
    pub(super) hidraft_pending_bytes: usize,
    /// Byte offset of this sequence's capture slice in `hd_cap_host`
    /// (row_start * HD_TOK_Q8_BYTES) for batched deferred HiDraft injection;
    /// 0 when `hidraft_pending_bytes` is 0.
    pub(super) hidraft_pending_off: usize,
    pub(super) hidraft_staged_len: usize,
    pub(super) hidraft_planned_pages: Vec<i32>,
    pub(super) hidraft_far_staged: bool,
    pub(super) turn_ckpt_saved: bool,
    pub(super) page_tbl: Vec<i32>,
    pub(super) prompt_tokens: Vec<u32>,
    /// Pre-computed negative token IDs -> local vis_embd index for chunks containing images
    pub(super) vis_images: Vec<(usize, Arc<EncodedImage>)>, // (start_pos_in_prompt, EncodedImage)
    pub(super) prompt_len: usize,
    pub(super) cached_len: usize,
    pub(super) pos: usize,         // KV length currently populated
    pub(super) prefill_done: bool,
    pub(super) anchor: u32,        // Next token to feed on decode step
    pub(super) gen_tokens: Vec<u32>,
    pub(super) decode_steps: usize,
    pub(super) logprobs_top_n: Option<usize>,
    pub(super) logprobs: Vec<TokenLogprob>,
    pub(super) history: Vec<u32>,
    pub(super) gen_text: String,
    /// Bytes of an incomplete trailing multibyte UTF-8 sequence, held across token boundaries.
    pub(super) utf8_pending: Vec<u8>,
    pub(super) max_tokens: usize,
    pub(super) params: SampleParams,
    pub(super) stop_strings: Vec<String>,
    pub(super) json_guard: FastJsonGuard,
    pub(super) suffix: Option<AsyncSuffixDrafter>,
    pub(super) planner: HybridDraftPlanner,
    pub(super) gov: SpecGovernor,
    pub(super) tx: mpsc::UnboundedSender<StreamEvent>,
    pub(super) t_submit: Instant,
    pub(super) prefill_start: Instant,
    pub(super) return_progress: bool,
    pub(super) ignore_eos: bool,
    pub(super) cache_prompt: bool,
    pub(super) t_first_tok: Option<Instant>,
    pub(super) seen_thinking_switch: bool,
    pub(super) started_in_thinking: bool,
    pub(super) stopped_by_emit: bool,
    pub(super) errored: bool,
    pub(super) first_emitted: bool,
}
pub(super) fn flush_hidraft_pending(
    eng: &GlimmerEngine,
    df: &DFlash2Drafter,
    seq: &mut ActiveSeq,
    sync_stream: bool,
) -> Result<()> {
    if seq.hidraft_pending_bytes > 0 {
        if sync_stream {
            eng.stream.sync()?;
        }
        df.read_hd_cap_host_slice(seq.hidraft_pending_off, seq.hidraft_pending_bytes, &mut seq.hidraft_tail);
        seq.hidraft_pending_off = 0;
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
