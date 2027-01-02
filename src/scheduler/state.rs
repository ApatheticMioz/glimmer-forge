//! Shared scheduler state: request/event/metrics types, per-sequence state, and the scheduler handle.

use super::logprobs::TokenLogprob;
use crate::chat::{FastJsonGuard, PromptPart};
use crate::dflash::DFlash2Drafter;
use crate::engine::GlimmerEngine;
use crate::planner::HybridDraftPlanner;
use crate::spec::{AsyncSuffixDrafter, SampleParams, SpecGovernor};
use crate::vision::EncodedImage;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use anyhow::Result;
use tokio::sync::mpsc;

/// Request queued for admission: (request, tokenized prompt ids, images,
/// queue-enter instant after prep, prep-done instant). `t_queue_enter` is
/// captured after `prepare_request` returns; `t_prep_done` is captured
/// immediately on that return, so prep and queue wait are independent.
pub(super) type PendingRequest =
    (GenRequest, Vec<u32>, Vec<(usize, Arc<EncodedImage>)>, Instant, Instant);

/// A restored prefix must leave at least the final prompt token to prefill:
/// with a 16-aligned prompt length a snapshot at token_end == prompt_len
/// otherwise leaves chunk size 0 and fails `forward_step_mixed_with_lse`
/// ("invalid batch size 0"). Keep the last token as the sampled frontier.
pub(super) fn clamp_restored_prefix(prompt_len: usize, matched: usize) -> usize {
    if prompt_len == 0 {
        0
    } else {
        matched.min(prompt_len - 1)
    }
}

pub struct GenRequest {
    pub id: u64,
    pub prompt_parts: Vec<PromptPart>,
    pub max_tokens: usize,
    pub params: SampleParams,
    pub stop_strings: Vec<String>,
    pub json_mode: bool,
    pub grammar: Option<llguidance::Matcher>,
    pub started_in_thinking: bool,
    pub reserve_policy: crate::answer_reserve::ReservePolicy,
    pub reasoning_limit: usize,
    pub reasoning_close_tokens: Vec<u32>,
    pub logprobs_top_n: Option<usize>,
    pub return_progress: bool,
    pub ignore_eos: bool,
    pub cache_prompt: bool,
    pub tx: mpsc::UnboundedSender<StreamEvent>,
    /// HTTP receipt instant (set by the server handler before submit).
    pub t_http_recv: Instant,
    /// Server handler name, e.g. `"openai_chat"` or `"anthropic_messages"`.
    #[allow(dead_code)]
    pub endpoint: &'static str,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    /// Internal prompt token counts emitted unconditionally on admission so
    /// cancel/error telemetry reports real values even when `return_progress` is false.
    PromptInfo {
        total: usize,
        cache: usize,
    },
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
        /// Independent phase timings, snapshotted before finish cleanup.
        timings: Box<RequestTimings>,
    },
    Error(String),
}

/// Disk drop reasons in `DiskDropReason::as_index` order (see
/// `src/radix/tier.rs`); index `reason * 2 + kind` into
/// `ServerMetrics::kv_disk_drops_by_reason` / `kv_disk_evictions_by_reason`.
/// Job-count and byte-budget queue pressure are distinct reasons.
pub const DISK_DROP_REASON_NAMES: [&str; 8] = [
    "low_space",
    "cap_full",
    "oversize",
    "io_error",
    "queue_full_jobs",
    "queue_full_bytes",
    "closed",
    "unknown",
];
pub const DISK_DROP_KIND_NAMES: [&str; 2] = ["page", "snap"];

/// Issue #33 extended restore diagnostics carried per active sequence.
#[derive(Debug, Clone, Default)]
pub struct RestoreExtras {
    pub ack_reconcile_ms: f64,
    pub ack_reconcile_count: u64,
    pub free_pages_before: u64,
    pub free_pages_after: u64,
    pub destination_pages_requested: u64,
    pub bulk_reserve_ok: bool,
    pub bulk_reserve_ms: f64,
    pub bulk_reserved_pages: u64,
    pub lazy_alloc_pages: u64,
    pub lazy_alloc_ms: f64,
    pub evict_select_ms: f64,
    pub evict_select_count: u64,
    pub pages_freed: u64,
    pub pages_spilled: u64,
    pub d2h_ms: f64,
    pub backpressure_ms: f64,
    pub peak_pending_jobs: u64,
    pub peak_pending_bytes: u64,
    pub first_failed_page_idx: Option<usize>,
    pub first_failed_page_planned_tier: &'static str,
    pub first_failed_page_current_tier: &'static str,
    pub first_failed_page_eviction_id: Option<u64>,
}

impl RestoreExtras {
    pub(crate) fn from_report(r: &crate::radix::RestoreReport) -> Self {
        Self {
            ack_reconcile_ms: r.ack_reconcile_ms,
            ack_reconcile_count: r.ack_reconcile_count as u64,
            free_pages_before: r.free_pages_before as u64,
            free_pages_after: r.free_pages_after as u64,
            destination_pages_requested: r.destination_pages_requested as u64,
            bulk_reserve_ok: r.bulk_reserve_ok,
            bulk_reserve_ms: r.bulk_reserve_ms,
            bulk_reserved_pages: r.bulk_reserved_pages as u64,
            lazy_alloc_pages: r.lazy_alloc_pages as u64,
            lazy_alloc_ms: r.lazy_alloc_ms,
            evict_select_ms: r.evict_select_ms,
            evict_select_count: r.evict_select_count as u64,
            pages_freed: r.pages_freed as u64,
            pages_spilled: r.pages_spilled as u64,
            d2h_ms: r.d2h_ms,
            backpressure_ms: r.backpressure_ms,
            peak_pending_jobs: r.peak_pending_jobs,
            peak_pending_bytes: r.peak_pending_bytes,
            first_failed_page_idx: r.first_failed_page_idx,
            first_failed_page_planned_tier: r.first_failed_page_planned_tier,
            first_failed_page_current_tier: r.first_failed_page_current_tier,
            first_failed_page_eviction_id: r.first_failed_page_eviction_id,
        }
    }
}

/// Independent phase timings for one request, snapshotted in
/// `finish_seq` before the final-stop tap flush / `insert_prefix` so
/// cleanup never pollutes decode time. `queue_wait_ms`, `prefill_ms`,
/// `decode_ms`, and `ttft_ms` are `Some` only when that phase was actually
/// reached/measured, so cancelled or errored requests never fabricate zeroed
/// samples for phases they did not reach. Restore fields mirror `RestoreReport`;
/// the `&'static str` defaults (`""`) are always overwritten by
/// `build_request_timings` from the admitted sequence.
#[derive(Debug, Clone, Default)]
pub struct RequestTimings {
    pub queue_wait_ms: Option<f64>,
    pub prep_ms: f64,
    pub restore_ms: f64,
    pub prefill_ms: Option<f64>,
    pub decode_ms: Option<f64>,
    pub total_ms: f64,
    pub ttft_ms: Option<f64>,
    pub spec_proposed: u64,
    pub spec_accepted: u64,
    pub spec_steps: u64,
    pub restore_tier: &'static str,
    pub restore_initial_structural_tokens: usize,
    pub restore_effective_tokens: usize,
    pub restore_retries: u32,
    pub restore_reason: &'static str,
    pub restore_missing_page_idx: Option<usize>,
    pub restore_first_unmatched_page_idx: Option<usize>,
    pub restore_first_unmatched_token_pos: Option<usize>,
    pub restore_deepest_matching_page_idx: Option<usize>,
    pub restore_structural_stop_reason: Option<&'static str>,
    pub restore_deepest_usable_page_idx: Option<usize>,
    pub restore_deepest_usable_tokens: usize,
    pub restore_eviction_id: Option<u64>,
    // Per-tier page counts and restore subphase timings (Issue #30),
    // mirroring `RestoreReport`; zero when restore was not attempted.
    pub restore_pages_resident: u32,
    pub restore_pages_ram: u32,
    pub restore_pages_disk: u32,
    pub restore_pages_pending_disk: u32,
    pub restore_pages_deferred: u32,
    pub restore_pages_dead: u32,
    pub restore_bytes_spilled: u64,
    pub restore_pages_attempted: u32,
    pub restore_scan_ms: f64,
    pub restore_snap_resolve_ms: f64,
    pub restore_alloc_ms: f64,
    pub restore_ram_ms: f64,
    pub restore_disk_ms: f64,
    pub restore_h2d_ms: f64,
    pub restore_ack_reconcile_ms: f64,
    pub restore_ack_reconcile_count: u64,
    pub restore_free_pages_before: u64,
    pub restore_free_pages_after: u64,
    pub restore_destination_pages_requested: u64,
    pub restore_bulk_reserve_ok: bool,
    pub restore_bulk_reserve_ms: f64,
    pub restore_bulk_reserved_pages: u64,
    pub restore_lazy_alloc_pages: u64,
    pub restore_lazy_alloc_ms: f64,
    pub restore_evict_select_ms: f64,
    pub restore_evict_select_count: u64,
    pub restore_pages_freed: u64,
    pub restore_pages_spilled: u64,
    pub restore_d2h_ms: f64,
    pub restore_backpressure_ms: f64,
    pub restore_peak_pending_jobs: u64,
    pub restore_peak_pending_bytes: u64,
    pub restore_first_failed_page_idx: Option<usize>,
    pub restore_first_failed_page_planned_tier: &'static str,
    pub restore_first_failed_page_current_tier: &'static str,
    pub restore_first_failed_page_eviction_id: Option<u64>,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
    pub prefix_hash_1k: Option<u64>,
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
    pub json_guard_fallbacks_total: AtomicU64,
    pub swa_snaps_count: AtomicU64,
    pub swa_dflash_bytes: AtomicU64,
    pub swa_dflash_budget_bytes: AtomicU64,
    pub hidraft_snap_bytes: AtomicU64,
    pub hidraft_snap_budget_bytes: AtomicU64,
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
    pub kv_disk_drops_by_reason: [AtomicU64; 16],
    /// Indexed `[reason * 2 + kind]` like `kv_disk_drops_by_reason`.
    pub kv_disk_evictions_by_reason: [AtomicU64; 16],
    pub kv_disk_pending_jobs: AtomicU64,
    pub kv_disk_pending_bytes: AtomicU64,
    pub kv_disk_dropped_duplicate: AtomicU64,
    /// Last `DiagnosticsSink::dropped_events()` observed on a scheduler tick.
    pub diag_dropped_events: AtomicU64,
    pub kv_disk_bytes: AtomicU64,
    pub max_ctx: usize,
    pub max_slots: usize,
    pub model_name: String,
}

impl ServerMetrics {
    pub fn note_json_guard_fallback(&self, count: u64) {
        if count > 0 {
            self.json_guard_fallbacks_total.fetch_add(count, Ordering::Relaxed);
        }
    }

    pub(super) fn sync_cache_stats(&self, rkv: &crate::radix::RadixKvManager, vis_cache_bytes: usize) {
        self.radix_evictions_total.store(rkv.evictions, Ordering::Relaxed);
        self.snap_evictions_total.store(rkv.snap_evictions(), Ordering::Relaxed);
        self.hidraft_strips_total.store(rkv.hidraft_strips_count(), Ordering::Relaxed);
        self.radix_miss_no_snap_total.store(rkv.miss_no_snap, Ordering::Relaxed);
        self.swa_snaps_count.store(rkv.swa_snaps_len() as u64, Ordering::Relaxed);
        self.swa_dflash_bytes.store(rkv.swa_dflash_total_bytes() as u64, Ordering::Relaxed);
        self.swa_dflash_budget_bytes.store(rkv.snap_budget_bytes() as u64, Ordering::Relaxed);
        self.hidraft_snap_bytes.store(rkv.hidraft_total_bytes() as u64, Ordering::Relaxed);
        self.hidraft_snap_budget_bytes.store(rkv.hidraft_budget_bytes() as u64, Ordering::Relaxed);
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
        disk_drops_by_reason: &[[u64; 2]; 8],
        disk_evictions_by_reason: &[[u64; 2]; 8],
        disk_pending_jobs: u64,
        disk_pending_bytes: u64,
        disk_dropped_duplicate: u64,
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
        for (reason, kinds) in disk_evictions_by_reason.iter().enumerate() {
            for (kind, value) in kinds.iter().enumerate() {
                self.kv_disk_evictions_by_reason[reason * 2 + kind].store(*value, Ordering::Relaxed);
            }
        }
        self.kv_disk_pending_jobs.store(disk_pending_jobs, Ordering::Relaxed);
        self.kv_disk_pending_bytes.store(disk_pending_bytes, Ordering::Relaxed);
        self.kv_disk_dropped_duplicate.store(disk_dropped_duplicate, Ordering::Relaxed);
    }
}

/// Pure queue wait in milliseconds: from enqueue to admission start,
/// excluding restore/allocation work after admission begins.
pub(super) fn admission_queue_wait_ms(t_queue_enter: Instant, admission_start: Instant) -> u64 {
    admission_start.saturating_duration_since(t_queue_enter).as_millis() as u64
}

/// Hash of the first `min(len, 1024)` prompt tokens (LE `u32` bytes,
/// mirroring `radix::restore::prefix_1k_hash`): an opaque, run-local
/// prefix identity that never exposes token text. `None` for an empty
/// prompt.
pub(super) fn prefix_hash_1k(tokens: &[u32]) -> Option<u64> {
    if tokens.is_empty() {
        return None;
    }
    let mut bytes = Vec::with_capacity(tokens.len().min(1024) * 4);
    for &t in &tokens[..tokens.len().min(1024)] {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    Some(xxhash_rust::xxh3::xxh3_64(&bytes))
}

/// Build `RequestTimings` from the phase instants captured on `seq`.
/// Callers must snapshot at `t_finish` *before* any finish cleanup.
/// `spec_accepted` falls back to the pre-existing
/// `gen_tokens - decode_steps` derivation only while no spec worker
/// has recorded per-seq steps; `spec_proposed` is never synthesised.
pub(super) fn build_request_timings(
    seq: &ActiveSeq,
    t_finish: Instant,
    metrics: &ServerMetrics,
) -> RequestTimings {
    let span = |start: Instant, end: Option<Instant>, fallback: Instant| -> f64 {
        end.unwrap_or(fallback).saturating_duration_since(start).as_secs_f64() * 1000.0
    };
    let first = seq.t_first_tok;
    let prefill_start = seq.t_restore_done.unwrap_or(seq.prefill_start);
    let prefill_ms = seq.t_prefill_done.map(|end| span(prefill_start, Some(end), end));
    let decode_ms = match (first, seq.t_last_tok) {
        (Some(first), Some(last)) if last > first => {
            Some(last.saturating_duration_since(first).as_secs_f64() * 1000.0)
        }
        _ => None,
    };
    let draft_n_accepted = seq.gen_tokens.len().saturating_sub(seq.decode_steps.max(1)) as u64;
    RequestTimings {
        queue_wait_ms: Some(span(seq.t_queue_enter, Some(seq.t_admit_decision.unwrap_or(seq.t_admit)), seq.t_queue_enter)),
        prep_ms: span(seq.t_http_recv, seq.t_prep_done, seq.t_queue_enter),
        restore_ms: match (seq.t_restore_start, seq.t_restore_done) {
            (Some(start), Some(end)) => span(start, Some(end), start),
            _ => 0.0,
        },
        prefill_ms,
        decode_ms,
        total_ms: t_finish.saturating_duration_since(seq.t_http_recv).as_secs_f64() * 1000.0,
        ttft_ms: first.map(|t| t.saturating_duration_since(seq.t_http_recv).as_secs_f64() * 1000.0),
        spec_proposed: seq.spec_proposed,
        spec_accepted: if seq.spec_steps > 0 { seq.spec_accepted } else { draft_n_accepted },
        spec_steps: seq.spec_steps,
        restore_tier: seq.restore_tier,
        restore_initial_structural_tokens: seq.restore_initial_structural_tokens,
        restore_effective_tokens: seq.restore_effective_tokens,
        restore_retries: seq.restore_retries,
        restore_reason: seq.restore_reason,
        restore_missing_page_idx: seq.restore_missing_page_idx,
        restore_first_unmatched_page_idx: seq.restore_first_unmatched_page_idx,
        restore_first_unmatched_token_pos: seq.restore_first_unmatched_token_pos,
        restore_deepest_matching_page_idx: seq.restore_deepest_matching_page_idx,
        restore_structural_stop_reason: seq.restore_structural_stop_reason,
        restore_deepest_usable_page_idx: seq.restore_deepest_usable_page_idx,
        restore_deepest_usable_tokens: seq.restore_deepest_usable_tokens,
        restore_eviction_id: seq.restore_eviction_id,
        restore_pages_resident: seq.restore_pages_resident,
        restore_pages_ram: seq.restore_pages_ram,
        restore_pages_disk: seq.restore_pages_disk,
        restore_pages_pending_disk: seq.restore_pages_pending_disk,
        restore_pages_deferred: seq.restore_pages_deferred,
        restore_pages_dead: seq.restore_pages_dead,
        restore_bytes_spilled: seq.restore_bytes_spilled,
        restore_pages_attempted: seq.restore_pages_attempted,
        restore_scan_ms: seq.restore_scan_ms,
        restore_snap_resolve_ms: seq.restore_snap_resolve_ms,
        restore_alloc_ms: seq.restore_alloc_ms,
        restore_ram_ms: seq.restore_ram_ms,
        restore_disk_ms: seq.restore_disk_ms,
        restore_h2d_ms: seq.restore_h2d_ms,
        restore_ack_reconcile_ms: seq.restore_ext.ack_reconcile_ms,
        restore_ack_reconcile_count: seq.restore_ext.ack_reconcile_count,
        restore_free_pages_before: seq.restore_ext.free_pages_before,
        restore_free_pages_after: seq.restore_ext.free_pages_after,
        restore_destination_pages_requested: seq.restore_ext.destination_pages_requested,
        restore_bulk_reserve_ok: seq.restore_ext.bulk_reserve_ok,
        restore_bulk_reserve_ms: seq.restore_ext.bulk_reserve_ms,
        restore_bulk_reserved_pages: seq.restore_ext.bulk_reserved_pages,
        restore_lazy_alloc_pages: seq.restore_ext.lazy_alloc_pages,
        restore_lazy_alloc_ms: seq.restore_ext.lazy_alloc_ms,
        restore_evict_select_ms: seq.restore_ext.evict_select_ms,
        restore_evict_select_count: seq.restore_ext.evict_select_count,
        restore_pages_freed: seq.restore_ext.pages_freed,
        restore_pages_spilled: seq.restore_ext.pages_spilled,
        restore_d2h_ms: seq.restore_ext.d2h_ms,
        restore_backpressure_ms: seq.restore_ext.backpressure_ms,
        restore_peak_pending_jobs: seq.restore_ext.peak_pending_jobs,
        restore_peak_pending_bytes: seq.restore_ext.peak_pending_bytes,
        restore_first_failed_page_idx: seq.restore_ext.first_failed_page_idx,
        restore_first_failed_page_planned_tier: seq.restore_ext.first_failed_page_planned_tier,
        restore_first_failed_page_current_tier: seq.restore_ext.first_failed_page_current_tier,
        restore_first_failed_page_eviction_id: seq.restore_ext.first_failed_page_eviction_id,
        disk_pending_jobs: metrics.kv_disk_pending_jobs.load(Ordering::Relaxed),
        disk_pending_bytes: metrics.kv_disk_pending_bytes.load(Ordering::Relaxed),
        prefix_hash_1k: seq.prefix_hash_1k,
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
    /// 16-aligned position just past the first `< |eot|>` in the prompt,
    /// precomputed once at admission (see `prefill::eot_checkpoint_positions`);
    /// `None` when the prompt contains no `< |eot|>`. `prefill_boundary_cap`
    /// must use this instead of rescanning `prompt_tokens` per chunk.
    pub(super) first_eot_aligned: Option<usize>,
    /// 16-aligned position just past the last `< |eot|>` before the
    /// generation-header tail, precomputed once at admission; `None` when
    /// no `< |eot|>` precedes that tail. See `first_eot_aligned`.
    pub(super) last_eot_aligned: Option<usize>,
    pub(super) prefill_done: bool,
    pub(super) anchor: u32,        // Next token to feed on decode step
    pub(super) gen_tokens: Vec<u32>,
    pub(super) decode_steps: usize,
    pub(super) logprobs_top_n: Option<usize>,
    pub(super) logprobs: Vec<TokenLogprob>,
    pub(super) history: Vec<u32>,
    pub(super) gen_text: String,
    /// Byte offset into `gen_text` already flushed to `tx` (keeps
    /// `flush_stop_holdback` idempotent across control/terminal paths).
    pub(super) emitted_text_len: usize,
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
    #[allow(dead_code)]
    pub(super) t_submit: Instant,
    pub(super) prefill_start: Instant,
    pub(super) return_progress: bool,
    pub(super) ignore_eos: bool,
    pub(super) cache_prompt: bool,
    pub(super) t_first_tok: Option<Instant>,
    // Independent phase boundaries (see `build_request_timings`).
    // `t_first_tok` above is set by `logprobs::emit_token`; every
    // other boundary is set by the phase that owns it (admission for
    // http/prep/queue/admit/restore, `finish_prefill_seq` for
    // prefill, `finish_seq` for last/finish). Packed-prefill and
    // `logprobs` writers do not set `t_prefill_done` / `t_last_tok`;
    // `build_request_timings` falls back to `t_first_tok` / the
    // finish snapshot rather than fabricating a boundary.
    pub(super) t_http_recv: Instant,
    pub(super) t_prep_done: Option<Instant>,
    pub(super) t_queue_enter: Instant,
    /// Admission start, captured before restore/allocation work.
    pub(super) t_admit: Instant,
    /// Per-request admission-decision instant, captured right after
    /// `admission_policy` passes for this request (later than `t_admit`
    /// for batch followers). `build_request_timings` uses it for
    /// `queue_wait_ms`; `None` for fixtures, which fall back to `t_admit`.
    pub(super) t_admit_decision: Option<Instant>,
    pub(super) t_restore_start: Option<Instant>,
    pub(super) t_restore_done: Option<Instant>,
    pub(super) t_prefill_done: Option<Instant>,
    pub(super) t_last_tok: Option<Instant>,
    pub(super) t_finish: Option<Instant>,
    pub(super) prefix_hash_1k: Option<u64>,
    pub(super) restore_tier: &'static str,
    pub(super) restore_initial_structural_tokens: usize,
    pub(super) restore_effective_tokens: usize,
    pub(super) restore_retries: u32,
    pub(super) restore_reason: &'static str,
    pub(super) restore_missing_page_idx: Option<usize>,
    pub(super) restore_first_unmatched_page_idx: Option<usize>,
    pub(super) restore_first_unmatched_token_pos: Option<usize>,
    pub(super) restore_deepest_matching_page_idx: Option<usize>,
    pub(super) restore_structural_stop_reason: Option<&'static str>,
    pub(super) restore_deepest_usable_page_idx: Option<usize>,
    pub(super) restore_deepest_usable_tokens: usize,
    pub(super) restore_eviction_id: Option<u64>,
    // Per-tier page counts and restore subphase timings (Issue #30),
    // mirroring `RestoreReport`; zero when restore was not attempted.
    pub(super) restore_pages_resident: u32,
    pub(super) restore_pages_ram: u32,
    pub(super) restore_pages_disk: u32,
    pub(super) restore_pages_pending_disk: u32,
    pub(super) restore_pages_deferred: u32,
    pub(super) restore_pages_dead: u32,
    pub(super) restore_bytes_spilled: u64,
    pub(super) restore_pages_attempted: u32,
    pub(super) restore_scan_ms: f64,
    pub(super) restore_snap_resolve_ms: f64,
    pub(super) restore_alloc_ms: f64,
    pub(super) restore_ram_ms: f64,
    pub(super) restore_disk_ms: f64,
    pub(super) restore_h2d_ms: f64,
    pub(super) restore_ext: RestoreExtras,
    // Per-seq spec counters, bumped alongside `metrics.spec_*_total`
    // by the spec decode workers; `build_request_timings` derives an
    // accepted fallback while they remain zero.
    pub(super) spec_proposed: u64,
    pub(super) spec_accepted: u64,
    pub(super) spec_steps: u64,
    pub(super) seen_thinking_switch: bool,
    pub(super) started_in_thinking: bool,
    pub(super) reasoning_limit: usize,
    pub(super) reasoning_close_tokens: Vec<u32>,
    pub(super) reasoning_force_idx: Option<usize>,
    pub(super) reasoning_budget_finished: bool,
    /// Sampled non-control tokens emitted after the injected forced-close
    /// header; zero means the close consumed the reserve without an answer.
    pub(super) forced_answer_tokens: usize,
    /// Byte offset in `gen_text` after the injected forced-close header;
    /// stop-string matching only considers bytes from here onward.
    pub(super) stop_floor: Option<usize>,
    pub(super) stopped_by_emit: bool,
    pub(super) errored: bool,
    pub(super) first_emitted: bool,
}

/// Maximum tokens any single speculative verify step can emit for one
/// sequence: the longest linear suffix draft (`SINGLE_SUFFIX_MAX_DRAFT`)
/// plus its bonus token, and the batched wave row cap. Retained as the
/// documented burst ceiling the reasoning clamp must stay under; the
/// forced-close gate itself is `reasoning_force_active` (rem == 0 only).
/// `#[allow(dead_code)]`: exercised by the CPU burst-invariant tests.
#[allow(dead_code)]
pub(super) const SPEC_MAX_BURST: usize = {
    let single = super::spec_single::SINGLE_SUFFIX_MAX_DRAFT + 1;
    let batch = crate::spec_grow::SPEC_BATCH_MAX_M;
    if single > batch { single } else { batch }
};

/// Deterministic finish reason for a reaped sequence. A forced close that
/// completes with zero answer tokens (model emitted EOT immediately) reports
/// `length`/`max_tokens` rather than a silent empty `stop`.
pub(super) fn reap_finish_reason(
    errored: bool,
    done_len: bool,
    closed: bool,
    forced_close_without_answer: bool,
) -> &'static str {
    if errored {
        "error"
    } else if done_len {
        "length"
    } else if closed {
        "cancelled"
    } else if forced_close_without_answer {
        "length"
    } else {
        "stop"
    }
}

/// Clamp a speculative *node* budget (tree size, i.e. the maximum number
/// of tokens a verify step can emit: accepted tokens plus the bonus token)
/// to the reasoning tokens still available. `None` (not in reasoning, a
/// natural switch already happened, or the forced close already
/// finished) leaves the budget unbounded; `Some(0)` caps at one node so
/// the commit loop suppresses the bonus and the next plain step emits
/// the forced close (see the commit loops in `spec_single`/`spec_batch`).
pub(super) fn clamp_node_budget(budget: usize, rem: Option<usize>) -> usize {
    match rem {
        Some(r) => budget.min(r.max(1)),
        None => budget,
    }
}

/// Clamp a suffix draft *length* (draft tokens excluding the anchor root)
/// to the reasoning tokens still available: a draft of `d` tokens forms a
/// `d + 1` node tree, so `d` must be at most `rem - 1`. `None` leaves the
/// length unbounded.
pub(super) fn clamp_draft_len(draft_len: usize, rem: Option<usize>) -> usize {
    match rem {
        Some(r) => draft_len.min(r.saturating_sub(1)),
        None => draft_len,
    }
}

impl ActiveSeq {
    /// True while the sequence is still in its reasoning phase: a reserve
    /// plan is installed, it started in thinking, no natural thinking
    /// switch (`< |eom|>` / `< |eot|>` / close header) has been emitted,
    /// and the forced close has not finished.
    pub(super) fn reasoning_in_progress(&self) -> bool {
        self.reasoning_limit > 0
            && !self.reasoning_close_tokens.is_empty()
            && self.started_in_thinking
            && !self.seen_thinking_switch
            && !self.reasoning_budget_finished
    }

    /// Reasoning tokens still available before `reasoning_limit`, counted
    /// in `gen_tokens` (the same counted-token accounting `take_forced_
    /// reasoning_token` uses). `Some(0)` means the limit is exactly
    /// reached; `None` means the reasoning phase no longer applies, so
    /// speculation is unclamped. Once a natural switch is emitted this
    /// returns `None`: remaining verified tokens in the same burst are
    /// answer tokens, not reasoning tokens.
    pub(super) fn reasoning_remaining(&self) -> Option<usize> {
        if self.reasoning_in_progress() {
            Some(self.reasoning_limit.saturating_sub(self.gen_tokens.len()))
        } else {
            None
        }
    }

    /// Tokens this sequence may still emit without overshooting either
    /// hard cap: the remaining `max_tokens` and, while in reasoning,
    /// `reasoning_remaining()`. Speculation needs at least 2 such
    /// tokens: a draft block / tree has a 2-node minimum and
    /// `draft_block_batch_with_beg` rejects `block_len < 2` (the
    /// `B=1 block_len=1` HTTP 500). Below 2 the sequence must take
    /// plain M=1 decode, which emits exactly one token. This is the
    /// single budget definition shared by `spec_single` and
    /// `spec_batch`; `reasoning_force_active` alone is not enough,
    /// because `reasoning_remaining() == Some(1)` and a remaining
    /// `max_tokens` of 1 are both `rem > 0` yet cannot draft.
    pub(super) fn remaining_output_budget(&self) -> usize {
        let mut rem = self.max_tokens.saturating_sub(self.gen_tokens.len());
        if let Some(reasoning) = self.reasoning_remaining() {
            rem = rem.min(reasoning);
        }
        rem
    }

    /// True when `remaining_output_budget() < 2`: no draft block can
    /// be formed, so the sequence routes to plain M=1 decode.
    pub(super) fn spec_budget_too_small(&self) -> bool {
        self.remaining_output_budget() < 2
    }

    /// True only when the plain decode path must emit a token: the
    /// reasoning limit is exactly reached (`rem == 0`), or the forced
    /// close-header queue is in progress (`reasoning_force_idx` set).
    /// `rem == 1` is also plain, but via `spec_budget_too_small`;
    /// for every `rem >= 2` the spec paths clamp their node/draft
    /// budgets to `rem` so a step can never overshoot
    /// `reasoning_limit`.
    pub(super) fn reasoning_force_active(&self) -> bool {
        self.reasoning_force_idx.is_some() || matches!(self.reasoning_remaining(), Some(0))
    }

    /// True when the reasoning limit has been reached (defence in depth
    /// for invalid routing): a spec commit loop must not emit another
    /// sampled token; the bonus token is left as the unfed anchor so the
    /// next plain step feeds it once and emits the forced close.
    pub(super) fn spec_reasoning_boundary_reached(&self) -> bool {
        matches!(self.reasoning_remaining(), Some(0))
    }

    /// Return the next forced closing token when the reasoning budget is
    /// reached. The scheduler bypasses sampling for these tokens so the
    /// model always opens the answer recipient before `max_tokens` is spent
    /// inside `to=self` reasoning.
    pub(super) fn take_forced_reasoning_token(&mut self) -> Option<u32> {
        if self.reasoning_budget_finished
            || self.reasoning_limit == 0
            || self.reasoning_close_tokens.is_empty()
        {
            return None;
        }
        let idx = if let Some(idx) = self.reasoning_force_idx {
            idx
        } else if self.started_in_thinking
            && !self.seen_thinking_switch
            && self.gen_tokens.len() >= self.reasoning_limit
        {
            self.reasoning_force_idx = Some(0);
            0
        } else {
            return None;
        };
        if idx >= self.reasoning_close_tokens.len() {
            self.reasoning_force_idx = None;
            self.reasoning_budget_finished = true;
            return None;
        }
        let tok = self.reasoning_close_tokens[idx];
        if idx + 1 >= self.reasoning_close_tokens.len() {
            self.reasoning_force_idx = None;
            self.reasoning_budget_finished = true;
        } else {
            self.reasoning_force_idx = Some(idx + 1);
        }
        Some(tok)
    }

    /// True when the forced-close header completed but the model emitted no
    /// answer/tool-call token before ending the turn (empty answer segment).
    /// Callers report `length` instead of a silent empty `stop`.
    pub(super) fn forced_close_without_answer(&self) -> bool {
        self.reasoning_budget_finished && self.forced_answer_tokens == 0
    }

    /// Called after a forced close token is appended to `gen_text`: once the
    /// whole header is emitted, stop-string matching starts at this boundary.
    pub(super) fn after_forced_token_emitted(&mut self) {
        if self.reasoning_budget_finished && self.stop_floor.is_none() {
            self.stop_floor = Some(self.gen_text.len());
        }
    }

    /// Suffix stop-string check over generated output after any forced header.
    pub(super) fn stop_suffix_matches(&self) -> bool {
        if self.reasoning_force_idx.is_some() {
            return false;
        }
        let hay = match self.stop_floor {
            Some(floor) if floor <= self.gen_text.len() && self.gen_text.is_char_boundary(floor) => {
                &self.gen_text[floor..]
            }
            _ => self.gen_text.as_str(),
        };
        self.stop_strings
            .iter()
            .any(|st| !st.is_empty() && hay.ends_with(st))
    }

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
    /// Bounded (`--max-waiting-requests`, default 256) so an overloaded
    /// server can `try_send` and answer HTTP 503 instead of queuing
    /// without bound. Callers must handle the returned `TrySendError`.
    pub req_tx: mpsc::Sender<GenRequest>,
    pub metrics: Arc<ServerMetrics>,
    pub next_req_id: AtomicU64,
    /// Owning handle for the detached `glimmer-gpu-sched` thread, plus the
    /// flag that wakes it out of the idle `try_recv` poll. `None` for the
    /// hand-built handles used by server unit tests (no thread to join).
    pub(crate) thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    pub(crate) shutdown: Arc<AtomicBool>,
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
    /// Non-blocking submit. On `Full` / `Closed` the request is returned
    /// in the error (and `requests_total` is not incremented) so the
    /// HTTP layer can answer 503 instead of dropping it silently.
    #[allow(dead_code, clippy::result_large_err)]
    pub fn submit(&self, mut req: GenRequest) -> Result<u64, mpsc::error::TrySendError<GenRequest>> {
        let id = self.next_req_id.fetch_add(1, Ordering::Relaxed) + 1;
        req.id = id;
        self.req_tx.try_send(req)?;
        self.metrics.requests_total.fetch_add(1, Ordering::Relaxed);
        Ok(id)
    }

    /// Signal the scheduler thread and join it, draining in-flight
    /// sequences first. Idempotent: a second call is a no-op. Callers must
    /// invoke this (or drop the handle) before `main()` returns, so the
    /// thread's CUDA-graph/buffer/stream and SQLite drops run on a live
    /// process instead of racing CRT/DLL teardown (Windows
    /// `0xC0000005`).
    pub fn shutdown_and_join(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        let thread = self
            .thread
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take();
        if let Some(thread) = thread {
            if thread.join().is_err() {
                tracing::error!("scheduler thread panicked during shutdown");
            }
        }
    }
}

impl Drop for EngineSchedulerHandle {
    fn drop(&mut self) {
        // Safety net for every path that forgets `shutdown_and_join`
        // (including tests that just `drop(handle)`): never leave the
        // GPU thread detached past handle ownership.
        self.shutdown_and_join();
    }
}
