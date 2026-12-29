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
use std::time::{Instant, SystemTime, UNIX_EPOCH};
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

/// Disk drop reasons in `DiskDropReason::as_index` order (see
/// `src/radix/disk_tier.rs`); index `reason * 2 + kind` into
/// `ServerMetrics::kv_disk_drops_by_reason`.
pub const DISK_DROP_REASON_NAMES: [&str; 6] = [
    "low_space",
    "cap_full",
    "oversize",
    "io_error",
    "queue_full",
    "closed",
];
pub const DISK_DROP_KIND_NAMES: [&str; 2] = ["page", "snap"];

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
    pub dflash_strips_total: AtomicU64,
    pub kv_ram_spills_total: AtomicU64,
    pub kv_ram_restores_total: AtomicU64,
    pub kv_ram_evictions_total: AtomicU64,
    pub kv_ram_bytes: AtomicU64,
    pub kv_disk_writes_total: AtomicU64,
    pub kv_disk_restores_total: AtomicU64,
    pub kv_disk_errors_total: AtomicU64,
    pub kv_disk_evictions_total: AtomicU64,
    pub kv_disk_dropped_total: AtomicU64,
    pub kv_disk_free_bytes: AtomicU64,
    pub kv_disk_reserve_bytes: AtomicU64,
    /// Indexed `[reason * 2 + kind]`, reasons in
    /// `DISK_DROP_REASON_NAMES` order, kinds `0 = page`, `1 = snap`.
    pub kv_disk_drops_by_reason: [AtomicU64; 12],
    pub kv_disk_bytes: AtomicU64,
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

    pub fn sync_tier_stats(
        &self,
        dflash_strips: u64,
        ram_spills: u64,
        ram_restores: u64,
        ram_evictions: u64,
        ram_bytes: u64,
        disk_writes: u64,
        disk_restores: u64,
        disk_errors: u64,
        disk_evictions: u64,
        disk_bytes: u64,
        disk_dropped: u64,
        disk_free_bytes: u64,
        disk_reserve_bytes: u64,
        disk_drops_by_reason: &[[u64; 2]; 6],
    ) {
        self.dflash_strips_total.store(dflash_strips, Ordering::Relaxed);
        self.kv_ram_spills_total.store(ram_spills, Ordering::Relaxed);
        self.kv_ram_restores_total.store(ram_restores, Ordering::Relaxed);
        self.kv_ram_evictions_total.store(ram_evictions, Ordering::Relaxed);
        self.kv_ram_bytes.store(ram_bytes, Ordering::Relaxed);
        self.kv_disk_writes_total.store(disk_writes, Ordering::Relaxed);
        self.kv_disk_restores_total.store(disk_restores, Ordering::Relaxed);
        self.kv_disk_errors_total.store(disk_errors, Ordering::Relaxed);
        self.kv_disk_evictions_total.store(disk_evictions, Ordering::Relaxed);
        self.kv_disk_bytes.store(disk_bytes, Ordering::Relaxed);
        self.kv_disk_dropped_total.store(disk_dropped, Ordering::Relaxed);
        self.kv_disk_free_bytes.store(disk_free_bytes, Ordering::Relaxed);
        self.kv_disk_reserve_bytes.store(disk_reserve_bytes, Ordering::Relaxed);
        for (reason, kinds) in disk_drops_by_reason.iter().enumerate() {
            for (kind, value) in kinds.iter().enumerate() {
                self.kv_disk_drops_by_reason[reason * 2 + kind].store(*value, Ordering::Relaxed);
            }
        }
    }
}

pub(super) struct ActiveSeq {
    pub(super) req_id: u64,
    pub(super) swa_slot: usize,
    pub(super) dflash_slot: Option<usize>,
    pub(super) df_ring_start: usize,  // First position populated in this dflash_slot (supports dynamic slot promotion!)
    pub(super) df_taps_seeded: usize, // Count of taps injected into this dflash_slot
    // Positions actually stored into `df.ring_k`/`df.ring_v` for this
    // dflash_slot. Unlike `df_taps_seeded` (which also counts HiDraft
    // capture-only rows injected with `write_ring == false`), this is the
    // only gate for capturing DFlash ring bytes in a checkpoint.
    pub(super) df_ring_seeded: usize,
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

impl ActiveSeq {
    /// Clear all per-slot HiDraft staging state. Slot ownership changes
    /// (reclaim, grant, vision-swap DFlash drop) must go through this one
    /// method so a stale `hidraft_staged_len` / planned pages / pending
    /// capture slice from a previous slot can never be reused under a
    /// new one. `hidraft_base` / `hidraft_tail` are content, not slot
    /// state, and are deliberately preserved.
    pub(super) fn reset_hidraft_slot_state(&mut self) {
        self.hidraft_staged_len = 0;
        self.hidraft_far_staged = false;
        self.hidraft_planned_pages.clear();
        self.hidraft_pending_off = 0;
        self.hidraft_pending_bytes = 0;
    }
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
    pub next_req_id: AtomicU64,
}

/// Seed for the request-id counter, sampled once at process start.
///
/// `EngineSchedulerHandle::submit` hands out `fetch_add(1) + 1`, so seeding
/// the counter above every legacy low id keeps `call_<req_id>_<idx>` ids
/// from `atem_parser` from colliding with ids minted before a server
/// restart. The seed grows with elapsed time since 2023-01-01 and mixes in
/// the process id, with a floor of `1_000_000`.
pub fn initial_req_id() -> u64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let elapsed = secs.saturating_sub(1_700_000_000);
    let seed = elapsed.saturating_mul(1_048_576)
        ^ ((std::process::id() as u64 & 0xFFF) << 8);
    seed.max(1_000_000)
}

impl EngineSchedulerHandle {
    pub fn submit(&self, mut req: GenRequest) -> u64 {
        let id = self.next_req_id.fetch_add(1, Ordering::Relaxed) + 1;
        req.id = id;
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        let _ = self.req_tx.send(req);
        id
    }
}
