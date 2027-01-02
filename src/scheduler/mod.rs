//! Single-GPU-Thread Continuous-Batching + Sarathi-Serve Mixed Prefill/Decode
//! + 16-Tok CoW Radix Prefix Cache + Exact ZE DFlash-2 (Single & Batched) Scheduler!

mod admission;
mod admission_policy;
mod decode_plain;
mod draft_pool;
mod json_rows;
mod logprobs;
mod prefill;
mod prefill_pack;
mod spec_batch;
mod spec_kblk;
mod spec_mixed;
mod spec_single;
mod state;
mod shutdown;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod answer_reserve_tests;
#[cfg(test)]
mod spawn_tests;
#[cfg(test)]
mod shutdown_tests;
#[cfg(test)]
mod brutal_tests;

pub(crate) use logprobs::TokenLogprob;
#[allow(unused_imports)]
pub use state::{
    DISK_DROP_KIND_NAMES, DISK_DROP_REASON_NAMES, EngineSchedulerHandle, GenRequest, RequestTimings,
    ServerMetrics, StreamEvent, initial_req_id,
};
use crate::diagnostics::{current_ts_unix_ms, DiskPruneRecord, DiagnosticsSink, SCHEMA_VERSION};

use admission::{admit_waiting, finish_seq, isolate_batched_decode_error, reap_finished, spawn_deferred_suffixes};
use shutdown::reject_pending_on_shutdown;
use draft_pool::{age_draft_fairness, rebalance_draft_slots};
use decode_plain::{prepare_plain_decode, step_batched_decode_plain};
use prefill::step_prefill_chunk;
use prefill_pack::step_packed_prefill;
use spec_batch::{step_batched_spec, step_batched_spec_wave};
use spec_mixed::{decode_after_prefill_mixed, flush_all_hidraft_pending};
use spec_single::{step_single_spec, warmup_draft_graphs};
use state::{ActiveSeq, PendingRequest};
pub use crate::chat::MuseControlIds;
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use crate::radix::{hidraft_snap_budget_bytes, resolve_snap_budget_bytes, DiscoveredBlock, DiskKvTier, RadixKvManager, SNAP_BUDGET_BYTES};
use crate::server::{PromTelemetry, SlotSnapshot};
use crate::tokenizer::Tokenizer;
use crate::vision::{ParkedVision, VisionEncoder};
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Resolve all Muse channel control IDs once from the tokenizer vocab,
/// falling back to the GGUF constants when a piece is absent.
pub fn resolve_muse_control_ids(tok: &Tokenizer) -> MuseControlIds {
    MuseControlIds::from_tokenizer(tok)
}

/// Plan a single-sequence prefill chunk interleaved with live decoders:
/// returns `(chunk_budget, n_dec_burst)` decode steps to run after the
/// chunk. While short decoders are streaming, a heavy prefill
/// (`prefill_rem > 4096`) is capped at 128 tokens (keeps M=128 inside the
/// Q4TC_QE persistent prefill + fa8_v2 attention, ~55 ms/chunk) when
/// `prefill_rem > 16384`, else 256, and the burst runs 4 decode steps
/// (2 with a single decoder) instead of 1 so short-worker TPOT stays
/// near the no-prefill baseline. Small prefills keep the mixed budget
/// and one decode step; with no decoders the full batch is prefetched
/// and no burst runs. With >=2 concurrent prefills and
/// `prefill_rem <= 16384` the chunk grows to at least 512 tokens so
/// multi-project 4K-16K prompts reach steady-state decode sooner.
fn asymmetric_interleave_plan_n_prefill(
    any_decoding: bool,
    prefill_rem: usize,
    n_decoding: usize,
    n_prefill: usize,
    mixed_batch_budget: usize,
    max_batch: usize,
) -> (usize, usize) {
    if !any_decoding {
        return (max_batch, 0);
    }
    if prefill_rem > 16384 {
        let burst = if n_decoding >= 2 { 4 } else { 2 };
        (mixed_batch_budget.min(128).min(max_batch), burst)
    } else if n_prefill >= 2 {
        (mixed_batch_budget.max(512).min(max_batch), 1)
    } else if prefill_rem > 4096 {
        (mixed_batch_budget.min(256).min(max_batch), 1)
    } else {
        (mixed_batch_budget.min(max_batch), 1)
    }
}

#[cfg(test)]
fn asymmetric_interleave_plan(
    any_decoding: bool,
    prefill_rem: usize,
    n_decoding: usize,
    mixed_batch_budget: usize,
    max_batch: usize,
) -> (usize, usize) {
    // Single-prefill wrapper: preserves the existing 5-arg unit tests.
    // Production callers use `asymmetric_interleave_plan_n_prefill` directly.
    asymmetric_interleave_plan_n_prefill(any_decoding, prefill_rem, n_decoding, 1, mixed_batch_budget, max_batch)
}


/// Bounded graceful-shutdown drain (`GLIMMER_SHUTDOWN_DRAIN_SECS`,
/// default 30s). Once shutdown is observed, active sequences may finish
/// normally for at most this long; after the deadline the scheduler
/// aborts the rest and breaks so `rkv.shutdown_checkpoint()` runs
/// instead of the process being SIGKILLed by the supervisor mid-drain.
/// Invalid values fall back to the default, matching the other
/// `GLIMMER_*` numeric env knobs. `0` aborts remaining work on the
/// first shutdown poll.
fn shutdown_drain_deadline() -> Duration {
    let secs = std::env::var("GLIMMER_SHUTDOWN_DRAIN_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(30);
    // `Duration::from_secs` panics above ~122 billion years; clamp
    // absurd operator values to a span no drain can meaningfully outlive.
    Duration::from_secs(secs.min(u64::MAX >> 32))
}

/// Fail every participant of a piggybacked `step_batched_spec_wave` and
/// release its pages/slots via `finish_seq`.
///
/// A wave error is a shared-forward failure: the prefill piggyback
/// (`pidx`) and every `dec_spec`/`dec_plain` row ran in the same
/// verify pass, so partial commits cannot be assumed safe for any
/// participant. Failing only `pidx` would leave potentially
/// corrupted peers decoding from inconsistent KV. Sequences not in
/// `participants` are untouched. Descending order keeps the
/// `swap_remove` in `finish_seq` from shifting a still-unvisited
/// participant, and `errored` is set before each finish so no
/// participant caches a prefix or emits `Done` after the `Error`.
fn fail_wave_participants(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    rkv: &mut RadixKvManager,
    active: &mut Vec<ActiveSeq>,
    free_swa: &mut Vec<usize>,
    free_df: &mut Vec<usize>,
    metrics: &ServerMetrics,
    participants: &[usize],
    label: &str,
    e: &anyhow::Error,
) {
    let mut indices = participants.to_vec();
    indices.sort_unstable_by(|a, b| b.cmp(a));
    indices.dedup();
    for idx in indices {
        if idx >= active.len() {
            continue;
        }
        active[idx].errored = true;
        if !active[idx].tx.is_closed() {
            let _ = active[idx]
                .tx
                .send(StreamEvent::Error(format!("{}: {}", label, e)));
        }
        finish_seq(eng, drafter, rkv, active, idx, free_swa, free_df, "error", metrics);
    }
}

/// Drain pending prune events into the diagnostics sink (Trace
/// only; `record_disk_prune` no-ops otherwise) and publish the
/// sink's dropped-event count on `diag_dropped_events`.
fn forward_disk_prune_events(rkv: &mut RadixKvManager, sink: &DiagnosticsSink) {
    for event in rkv.take_prune_events() {
        let _ = sink.record_disk_prune(DiskPruneRecord {
            schema_version: SCHEMA_VERSION,
            event_type: "disk_prune",
            ts_unix_ms: current_ts_unix_ms(),
            page_idx: event.page_idx,
            block_alias: sink.block_alias(&format!("{:016x}", event.block_hash)),
            reason: event.reason.to_string(),
            had_durable_copy: event.had_durable_copy,
            descendants_removed: event.descendants_removed as u64,
            hit_turn_ckpt: event.hit_turn_ckpt,
            disk_pending_jobs: event.disk_pending_jobs,
            disk_pending_bytes: event.disk_pending_bytes,
        });
    }
}

/// Publish the SnapCache's configured budgets (and zeroed counts) onto
/// `ServerMetrics` synchronously, before the HTTP listener can accept
/// `/health` or `/metrics`, so `forge_swa_dflash_budget_bytes` and
/// `forge_hidraft_snap_budget_bytes` report their configured budgets
/// immediately at server ready, before the first request.
pub(crate) fn publish_initial_cache_stats(metrics: &ServerMetrics, rkv: &RadixKvManager) {
    metrics.sync_cache_stats(rkv, 0);
}

/// Publish the disk tier's already-loaded gauges/counters onto `ServerMetrics`
/// synchronously, before the HTTP listener can accept `/health` or `/metrics`.
pub(crate) fn publish_initial_disk_metrics(metrics: &ServerMetrics, tier: Option<&DiskKvTier>) {
    let Some(tier) = tier else { return };
    let s = tier.stats();
    let disk_errors = s.errors;
    metrics.sync_tier_stats(
        0, 0, 0, 0, 0,
        s.writes, s.restores, disk_errors, s.evictions, s.used_bytes, s.dropped,
        s.free_bytes, s.reserve_bytes,
        &s.drop_counts.by_reason, &s.evictions_by_reason.by_reason,
        s.pending_jobs, s.pending_bytes, s.dropped_duplicate,
    );
    tracing::info!(
        namespace = %tier.namespace_dir.display(),
        used_bytes = s.used_bytes,
        free_bytes = s.free_bytes,
        reserve_bytes = s.reserve_bytes,
        ready = tier.startup_ready(),
        "disk KV metrics published before HTTP ready"
    );
}

fn sync_telemetry(
    telemetry: &PromTelemetry,
    eng: &GlimmerEngine,
    active: &[ActiveSeq],
    metrics: &ServerMetrics,
    slots_had_active: &mut bool,
    rkv: &mut RadixKvManager,
    diagnostics: Option<&DiagnosticsSink>,
) {
    rkv.refresh_disk_free_space();
    let (drops, evictions, disk_vals) = match rkv.disk_stats() {
        Some(s) => (
            s.drop_counts.by_reason,
            s.evictions_by_reason.by_reason,
            (
                s.writes, s.restores, s.errors,
                s.evictions, s.used_bytes, s.dropped,
                s.free_bytes, s.reserve_bytes, s.pending_jobs, s.pending_bytes,
                s.dropped_duplicate,
            ),
        ),
        None => ([[0; 2]; 8], [[0; 2]; 8], (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
    };
    metrics.sync_tier_stats(
        rkv.dflash_strips(),
        rkv.ram_spills(),
        rkv.ram_restores(),
        rkv.ram_evictions(),
        rkv.ram_used_bytes() as u64,
        disk_vals.0,
        disk_vals.1,
        disk_vals.2,
        disk_vals.3,
        disk_vals.4,
        disk_vals.5,
        disk_vals.6,
        disk_vals.7,
        &drops,
        &evictions,
        disk_vals.8,
        disk_vals.9,
        disk_vals.10,
    );
    if let Some(sink) = diagnostics {
        forward_disk_prune_events(rkv, sink);
        metrics.diag_dropped_events.store(sink.dropped_events(), std::sync::atomic::Ordering::Relaxed);
    }
    let pool = eng.kv.max_global_pages as u64;
    let occupied = rkv.occupied_pages(&eng.kv) as u64;
    let active_pg = rkv.active_pages() as u64;
    telemetry.set_kv_pages_with_active(occupied, active_pg, pool, KV_GLOBAL_PAGE as u64);
    crate::cli::ui::set_ui_snapshot_from_frac(
        active.len(),
        metrics.max_slots,
        metrics.waiting_seqs.load(std::sync::atomic::Ordering::Relaxed) as usize,
        if pool > 0 { occupied as f64 / pool as f64 } else { 0.0 },
    );
    if active.is_empty() && !*slots_had_active {
        return;
    }
    *slots_had_active = !active.is_empty();
    let mut snaps = Vec::with_capacity(metrics.max_slots);
    for id in 0..metrics.max_slots {
        if let Some(s) = active.iter().find(|s| s.swa_slot == id) {
            let decoded = s.gen_tokens.len();
            snaps.push(SlotSnapshot {
                id,
                n_ctx: metrics.max_ctx,
                is_processing: true,
                id_task: s.req_id,
                n_prompt_tokens: s.prompt_len,
                n_prompt_tokens_processed: s.pos.min(s.prompt_len),
                n_prompt_tokens_cache: s.cached_len,
                n_decoded: decoded,
                n_remaining: s.max_tokens.saturating_sub(decoded),
                spec_accepted: decoded.saturating_sub(s.decode_steps.max(1)),
                state: 1,
            });
        } else {
            snaps.push(SlotSnapshot {
                id,
                n_ctx: metrics.max_ctx,
                is_processing: false,
                id_task: 0,
                n_prompt_tokens: 0,
                n_prompt_tokens_processed: 0,
                n_prompt_tokens_cache: 0,
                n_decoded: 0,
                n_remaining: 0,
                spec_accepted: 0,
                state: 0,
            });
        }
    }
    telemetry.set_slots(snaps);
}

pub fn spawn_scheduler(
    mut eng: GlimmerEngine,
    mut drafter: Option<DFlash2Drafter>,
    vision: Option<VisionEncoder>,
    mut parked_vision: Option<ParkedVision>,
    mmproj_swap_path: Option<std::path::PathBuf>,
    draft_swap_cfg: Option<(std::path::PathBuf, usize)>,
    tok: Arc<Tokenizer>,
    model_name: String,
    mixed_batch_budget: usize,
    telemetry: Arc<PromTelemetry>,
    kv_ram_bytes: usize,
    disk_tier: Option<(DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>)>,
    diagnostics: Option<Arc<DiagnosticsSink>>,
    max_waiting_requests: usize,
) -> anyhow::Result<EngineSchedulerHandle> {
    assert!(
        mixed_batch_budget >= 1,
        "mixed_batch_budget must be at least 1 (--mixed-batch is validated before model load)"
    );
    assert!(
        max_waiting_requests >= 1,
        "max_waiting_requests must be at least 1 (--max-waiting-requests is validated before model load)"
    );
    let (req_tx, mut req_rx) = mpsc::channel::<GenRequest>(max_waiting_requests);
    let metrics = Arc::new(ServerMetrics {
        requests_total: AtomicU64::new(0),
        active_seqs: AtomicU64::new(0),
        waiting_seqs: AtomicU64::new(0),
        prompt_tokens_total: AtomicU64::new(0),
        cached_tokens_total: AtomicU64::new(0),
        gen_tokens_total: AtomicU64::new(0),
        spec_steps_total: AtomicU64::new(0),
        spec_accepted_total: AtomicU64::new(0),
        radix_evictions_total: AtomicU64::new(0),
        snap_evictions_total: AtomicU64::new(0),
        hidraft_strips_total: AtomicU64::new(0),
        radix_miss_no_snap_total: AtomicU64::new(0),
        queue_wait_ms_total: AtomicU64::new(0),
        queue_wait_ms_last: AtomicU64::new(0),
        json_guard_fallbacks_total: AtomicU64::new(0),
        swa_snaps_count: AtomicU64::new(0),
        swa_dflash_bytes: AtomicU64::new(0),
        swa_dflash_budget_bytes: AtomicU64::new(0),
        hidraft_snap_bytes: AtomicU64::new(0),
        hidraft_snap_budget_bytes: AtomicU64::new(0),
        vis_cache_bytes: AtomicU64::new(0),
        dflash_strips_total: AtomicU64::new(0),
        kv_ram_spills_total: AtomicU64::new(0),
        kv_ram_restores_total: AtomicU64::new(0),
        kv_ram_evictions_total: AtomicU64::new(0),
        kv_ram_bytes: AtomicU64::new(0),
        kv_disk_writes_total: AtomicU64::new(0),
        kv_disk_restores_total: AtomicU64::new(0),
        kv_disk_errors_total: AtomicU64::new(0),
        kv_disk_evictions_total: AtomicU64::new(0),
        kv_disk_dropped_total: AtomicU64::new(0),
        kv_disk_free_bytes: AtomicU64::new(0),
        kv_disk_reserve_bytes: AtomicU64::new(0),
        kv_disk_drops_by_reason: [const { AtomicU64::new(0) }; 16],
        kv_disk_evictions_by_reason: [const { AtomicU64::new(0) }; 16],
        kv_disk_pending_jobs: AtomicU64::new(0),
        kv_disk_pending_bytes: AtomicU64::new(0),
        kv_disk_dropped_duplicate: AtomicU64::new(0),
        diag_dropped_events: AtomicU64::new(0),
        kv_disk_bytes: AtomicU64::new(0),
        max_ctx: eng.kv.max_global_pages * KV_GLOBAL_PAGE,
        max_slots: eng.kv.max_swa_slots,
        model_name,
    });
    // Publish configured cache budgets onto /metrics before HTTP binds. All
    // disk namespace initialization/recovery runs synchronously in the
    // scheduler thread before the ready signal (no background warming phase).
    metrics.swa_dflash_budget_bytes.store(
        resolve_snap_budget_bytes().unwrap_or(SNAP_BUDGET_BYTES) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    metrics.hidraft_snap_budget_bytes.store(
        hidraft_snap_budget_bytes() as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
    let m_bg = metrics.clone();
    // Validate all required tokenizer/model prerequisites before spawning the
    // scheduler thread or ever signaling ready: missing special tokens are a
    // clean startup error, never a post-ready thread panic.
    let control_ids = resolve_muse_control_ids(&tok);
    let eom = control_ids.eom.unwrap_or(crate::chat::MUSE_FALLBACK_EOM_ID);
    let img_start_id = tok.piece_id("<|image_start|>").ok_or_else(|| {
        anyhow::anyhow!("tokenizer missing required <|image_start|> special token")
    })?;
    let img_end_id = tok.piece_id("<|image_end|>").ok_or_else(|| {
        anyhow::anyhow!("tokenizer missing required <|image_end|> special token")
    })?;
    let (init_tx, init_rx) = std::sync::mpsc::channel::<Result<(), String>>();
    // Owned by the returned handle: `shutdown_and_join` sets this flag
    // (waking the idle `try_recv` poll) and joins the thread
    // before `main()` returns. Previously the `JoinHandle` was discarded,
    // so the detached thread raced CRT/CUDA-DLL teardown on shutdown.
    let shutdown = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let shutdown_thread = shutdown.clone();

    let thread = std::thread::Builder::new()
        .name("glimmer-gpu-sched".into())
        .spawn(move || {
            // Initialize (namespace lock, DB open, recovery) before any
            // ready signal; failures are reported as a clean startup error
            // instead of a detached-thread panic.
            let mut rkv = if kv_ram_bytes == 0 && disk_tier.is_none() {
                RadixKvManager::new(eng.kv.max_global_pages)
            } else {
                match RadixKvManager::new_with_tiers(
                    eng.kv.max_global_pages,
                    eng.kv.n_global_layers * KV_GLOBAL_LAYER_BYTES,
                    kv_ram_bytes,
                    disk_tier,
                    eng.stream.raw,
                ) {
                    Ok(rkv) => rkv,
                    Err(e) => {
                        let _ = init_tx.send(Err(format!(
                            "failed to initialize tiered RadixKvManager: {e:#}"
                        )));
                        return;
                    }
                }
            };
            publish_initial_cache_stats(&m_bg, &rkv);
            publish_initial_disk_metrics(&m_bg, rkv.disk_tier_ref());
            let disk_ready = rkv
                .disk_tier_ref()
                .is_none_or(|tier| tier.startup_ready());
            tracing::info!(
                disk_used_bytes = rkv.disk_used_bytes(),
                disk_free_bytes = rkv.disk_free_bytes(),
                disk_reserve_bytes = rkv.disk_reserve_bytes(),
                ready = disk_ready,
                "KV scheduler initialized"
            );
            if init_tx.send(Ok(())).is_err() {
                return;
            }
            let mut waiting: VecDeque<PendingRequest> = VecDeque::new();
            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut free_swa: Vec<usize> = (0..eng.kv.max_swa_slots).rev().collect();
            let max_df_slots = drafter.as_ref().map(|d| d.max_slots).unwrap_or(0);
            let mixed_batch_budget = mixed_batch_budget
                .min(eng.scratch.max_batch)
                .min(eng.scratch.taps_rows);
            let mut free_df: Vec<usize> = (0..max_df_slots).rev().collect();
            let mut vis_cache = admission::VisCache::default();
            let mut slots_had_active = false;
            telemetry.set_kv_pages_with_active(0, 0, eng.kv.max_global_pages as u64, KV_GLOBAL_PAGE as u64);
            crate::cli::ui::set_ui_snapshot_from_frac(0, eng.kv.max_swa_slots, 0, 0.0);

            let eos = eng.cfg().eos_token_id;
            let eot = eng.cfg().eot_token_id;


            // Do NOT pin graph_min_free to parked_vision.weight_bytes() + 448 MiB:
            // LRU graph drops free 0 MiB from the CUDA driver pool, so raising
            // min_free above steady-state free VRAM (~2 GiB on 24 GB GPUs) only
            // traps the target graph cache at its floor and causes capture thrash.
            // `prepare_request` calls `clear_graphs()` (and DFlash swap if still
            // tight) when a vision request actually uploads.
            let _ = parked_vision.as_ref();
            if let Some(df) = drafter.as_ref() {
                warmup_draft_graphs(&mut eng, df, &mut rkv);
            }

            let draft_swap_ref = draft_swap_cfg.as_ref().map(|(p, n)| (p.as_path(), *n));
            let mut drafter_reload_pending = false;
            let mut drafter_reload_last_attempt: Option<Instant> = None;
            // Deadline starts at the first shutdown poll, not at
            // `shutdown_and_join`: a long in-flight GPU step finishes
            // first, then the drain is bounded by `shutdown_drain_deadline`.
            let shutdown_drain = shutdown_drain_deadline();
            let mut shutdown_deadline: Option<Instant> = None;

            loop {
                // Shutdown drains active sequences first, rejects any
                // waiting/queued requests explicitly (so HTTP handlers do not
                // hang), and stops admitting new work. The drain is
                // bounded: once `shutdown_deadline` passes, remaining
                // active sequences are aborted with a shutdown error and
                // the loop breaks so `rkv.shutdown_checkpoint()` below
                // always runs before the supervisor can SIGKILL us.
                if shutdown_thread.load(std::sync::atomic::Ordering::SeqCst) {
                    reject_pending_on_shutdown(&mut waiting, &mut req_rx);
                    if active.is_empty() {
                        break;
                    }
                    if shutdown_deadline.is_none() {
                        shutdown_deadline =
                            Some(Instant::now().checked_add(shutdown_drain).unwrap_or_else(Instant::now));
                    }
                    if Instant::now() >= shutdown_deadline.expect("set just above") {
                        tracing::warn!(
                            remaining = active.len(),
                            "shutdown drain deadline expired; aborting remaining active sequences"
                        );
                        while !active.is_empty() {
                            let idx = active.len() - 1;
                            active[idx].errored = true;
                            if !active[idx].tx.is_closed() {
                                let _ = active[idx]
                                    .tx
                                    .send(StreamEvent::Error("server shutting down".to_string()));
                            }
                            finish_seq(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                idx,
                                &mut free_swa,
                                &mut free_df,
                                "error",
                                &m_bg,
                            );
                        }
                        break;
                    }
                }
                // 1+2. Drain newly arrived requests, admit waiting requests, and
                // promote free DFlash slots (see admission::admit_waiting).
                if admit_waiting(
                    &mut eng,
                    &mut drafter,
                    &mut rkv,
                    &mut waiting,
                    &mut active,
                    &mut free_swa,
                    &mut free_df,
                    &mut vis_cache,
                    &mut req_rx,
                    &tok,
                    vision.as_ref(),
                    &mut parked_vision,
                    mmproj_swap_path.as_deref(),
                    draft_swap_ref,
                    img_start_id,
                    img_end_id,
                    &m_bg,
                    &mut drafter_reload_pending,
                    &mut drafter_reload_last_attempt,
                    &shutdown_thread,
                ) {
                    break;
                }
                sync_telemetry(&telemetry, &eng, &active, &m_bg, &mut slots_had_active, &mut rkv, diagnostics.as_deref());
                crate::cuda::set_kv_runtime_state(
                    active.iter().map(|s| s.page_tbl.len() as u64).sum(),
                    eng.kv.max_global_pages as u64,
                    active.len() as u64,
                );
                // Deferred suffix spawns (active.len() > 32 at admission)
                // fire only once prefill_done, before the decode step.
                spawn_deferred_suffixes(&mut active, &tok);

                if active.is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }


                // 3. Step Execution:
                //    (A) Check if any sequence still needs prefill chunks (Sarathi-Serve chunked prefill!)
                //    (B) If ALL active sequences are decoding:
                //        - B == 1 with drafter -> Exact ZE DFlash-2 Tree (16) or SuffixDrafterV5 Burst (32)!
                //        - B in 2..=32 with drafter (n_spec >= 1 and n_spec*2 >= B or n_spec >= 4)
                //          -> Waved Batched ZE DFlash-2 Speculation (<=16 spec seqs, M <= 64 per wave)!
                //        - Else (incl. B > 32) -> Pure Continuous Batched Decode (up to M=128)!
                // `any_decoding` is computed inside the prefill branch
                // after disconnected packable sequences are retired.
                let prefill_indices: Vec<usize> = active
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.prefill_done)
                    .map(|(i, _)| i)
                    .collect();

                if !prefill_indices.is_empty() {
                    // Pack concurrent text prompts (no vision, no HiDraft,
                    // prompt_len <= 4096) into ONE 16-aligned batched prefill
                    // whenever >= 2 are waiting, regardless of `any_decoding`.
                    // Longer / HiDraft prompts keep the exact per-sequence
                    // `step_prefill_chunk` path below.
                    let pack_candidates: Vec<usize> = prefill_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            active[i].vis_images.is_empty()
                                && !active[i].hidraft_enabled
                                && active[i].prompt_len <= 4096
                        })
                        .collect();
                    // Retire disconnected packable sequences before any
                    // GPU work: a closed client must not waste a packed
                    // batch or poison it for live peers. `finish_seq`
                    // releases the sequence's pages/slots; descending
                    // order keeps the remaining indices valid under its
                    // `swap_remove`, and "cancelled" mirrors
                    // `reap_finished` for closed channels.
                    let mut disconnected: Vec<usize> = pack_candidates
                        .iter()
                        .copied()
                        .filter(|&i| active[i].tx.is_closed())
                        .collect();
                    disconnected.sort_unstable_by(|a, b| b.cmp(a));
                    for idx in disconnected {
                        if idx < active.len() && active[idx].tx.is_closed() {
                            finish_seq(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                idx,
                                &mut free_swa,
                                &mut free_df,
                                "cancelled",
                                &m_bg,
                            );
                        }
                    }
                    // Rebuild indices after removals: `finish_seq` may
                    // have shifted `active`, so the pre-retirement
                    // `prefill_indices`/`packable` vectors are stale.
                    let any_decoding = active.iter().any(|s| s.prefill_done);
                    let prefill_indices: Vec<usize> = active
                        .iter()
                        .enumerate()
                        .filter(|(_, s)| !s.prefill_done)
                        .map(|(i, _)| i)
                        .collect();
                    let mut packable: Vec<usize> = prefill_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            active[i].vis_images.is_empty()
                                && !active[i].hidraft_enabled
                                && active[i].prompt_len <= 4096
                        })
                        .collect();
                    // SRPF: shortest remaining prefill first.
                    packable.sort_unstable_by_key(|&i| active[i].prompt_len.saturating_sub(active[i].pos));

                    if packable.len() >= 2 {
                        let pack_budget = if !any_decoding || packable.len() >= 4 {
                            eng.scratch.max_batch.min(eng.scratch.taps_rows)
                        } else {
                            mixed_batch_budget.max(512).min(eng.scratch.max_batch).min(eng.scratch.taps_rows)
                        };
                        if let Err(e) = step_packed_prefill(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active,
                            &packable,
                            &tok,
                            eos,
                            eot,
                            eom,
                            pack_budget,
                            &m_bg,
                        ) {
                            tracing::error!("packed prefill error: {}", e);
                            let mut rev = packable.clone();
                            rev.sort_unstable_by(|a, b| b.cmp(a));
                            for idx in rev {
                                if idx < active.len() {
                                    active[idx].errored = true;
                                    let _ = active[idx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                                    finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                                }
                            }
                        }
                        if any_decoding {
                            decode_after_prefill_mixed(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                &mut free_swa,
                                &mut free_df,
                                &tok,
                                eos,
                                eot,
                                eom,
                                &m_bg,
                                max_df_slots,
                            );
                        }
                    // Empty `prefill_indices` (all retired above) falls
                    // through to reap/telemetry; live decoders run next loop.
                    } else if !prefill_indices.is_empty() {
                        // Shortest-Remaining-Prefill-First (SRPF): prevents short 4K/16K workers from starving behind 300K prefills!
                        let pidx = *prefill_indices
                            .iter()
                            .min_by_key(|&&i| active[i].prompt_len.saturating_sub(active[i].pos))
                            .unwrap();
                        let pf_pos = active[pidx].pos;
                        let pf_pure_text_next64 = active[pidx]
                            .vis_images
                            .iter()
                            .all(|(vs, enc)| *vs >= pf_pos + 64 || *vs + enc.n_tokens <= pf_pos);
                        let mut dec_spec: Vec<usize> = Vec::new();
                        let mut dec_plain: Vec<usize> = Vec::new();
                        if any_decoding && drafter.is_some() && pf_pure_text_next64 && !active[pidx].hidraft_enabled {
                            for (i, s) in active.iter().enumerate() {
                                if !s.prefill_done {
                                    continue;
                                }
                                if !s.reasoning_force_active()
                                    && s.dflash_slot.is_some()
                                    && s.df_taps_seeded >= 1
                                    && s.pos + 17 < m_bg.max_ctx
                                {
                                    dec_spec.push(i);
                                } else {
                                    dec_plain.push(i);
                                }
                            }
                        }
                        let prefill_rem = active[pidx].prompt_len.saturating_sub(active[pidx].pos);
                        if let Some(dr) = drafter.as_ref().filter(|_| {
                            prefill_indices.len() == 1
                                && prefill_rem > 16384
                                && !dec_spec.is_empty()
                                && dec_spec.len() + dec_plain.len() <= 16
                        }) {
                            if let Err(e) = step_batched_spec_wave(
                                &mut eng, dr, &mut rkv, &mut active, &dec_spec, &dec_plain,
                                Some(pidx), &tok, eos, eot, eom, &m_bg,
                            ) {
                                tracing::error!("piggyback prefill wave error: {}", e);
                                // Fail every wave participant, not only
                                // `pidx`: the shared verify pass may have
                                // partially committed `dec_spec`/`dec_plain`
                                // rows, so leaving them alive risks
                                // decoding from corrupted KV. Sequences
                                // outside the wave are untouched.
                                let mut participants = Vec::with_capacity(1 + dec_spec.len() + dec_plain.len());
                                participants.push(pidx);
                                participants.extend_from_slice(&dec_spec);
                                participants.extend_from_slice(&dec_plain);
                                fail_wave_participants(
                                    &mut eng,
                                    drafter.as_ref(),
                                    &mut rkv,
                                    &mut active,
                                    &mut free_swa,
                                    &mut free_df,
                                    &m_bg,
                                    &participants,
                                    "prefill wave error",
                                    &e,
                                );
                            }
                        } else {
                            let n_decoding = active.iter().filter(|s| s.prefill_done).count();
                            let (chunk_budget, n_dec_burst) = asymmetric_interleave_plan_n_prefill(
                                any_decoding,
                                prefill_rem,
                                n_decoding,
                                prefill_indices.len(),
                                mixed_batch_budget,
                                eng.scratch.max_batch,
                            );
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
                                &m_bg,
                            ) {
                                active[pidx].errored = true;
                                let _ = active[pidx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                                finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, pidx, &mut free_swa, &mut free_df, "error", &m_bg);
                            }
                            for _ in 0..n_dec_burst {
                                if !active.iter().any(|s| s.prefill_done) {
                                    break;
                                }
                                decode_after_prefill_mixed(
                                    &mut eng,
                                    drafter.as_ref(),
                                    &mut rkv,
                                    &mut active,
                                    &mut free_swa,
                                    &mut free_df,
                                    &tok,
                                    eos,
                                    eot,
                                    eom,
                                    &m_bg,
                                    max_df_slots,
                                );
                                reap_finished(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &mut free_swa, &mut free_df, &m_bg);
                            }
                        }
                    }
                } else if let Some(dr) = drafter.as_ref().filter(|_| {
                    active.len() == 1
                        && !active[0].reasoning_force_active()
                        && active[0].dflash_slot.is_some()
                }) {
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
                        active[0].errored = true;
                        let _ = active[0].tx.send(StreamEvent::Error(format!("spec error: {}", e)));
                        finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, 0, &mut free_swa, &mut free_df, "error", &m_bg);
                    }
                } else if let Some(dr) = drafter.as_ref().filter(|_| {
                    (2..=32).contains(&active.len())
                        && {
                            let n_spec = active
                                .iter()
                                .filter(|s| {
                                    !s.reasoning_force_active()
                                        && s.dflash_slot.is_some()
                                        && s.df_taps_seeded >= 1
                                })
                                .count();
                            n_spec >= 1 && (n_spec * 2 >= active.len() || n_spec >= 4)
                        }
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
                    let dec_idx = prepare_plain_decode(
                        &mut eng,
                        &mut rkv,
                        &mut active,
                        &mut free_swa,
                        &mut free_df,
                        drafter.as_ref(),
                        &m_bg,
                    );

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

                // 4. Reap completed or disconnected sequences (see admission::reap_finished),
                //    then age fairness counters once for this step and rebalance
                //    draft slots (admission::admit_waiting rebalances too).
                reap_finished(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &mut free_swa, &mut free_df, &m_bg);
                m_bg.sync_cache_stats(&rkv, vis_cache.total_bytes());
                sync_telemetry(&telemetry, &eng, &active, &m_bg, &mut slots_had_active, &mut rkv, diagnostics.as_deref());
                age_draft_fairness(&mut active);
                if active.iter().any(|s| s.hidraft_pending_bytes > 0) {
                    if let Err(e) =
                        flush_all_hidraft_pending(&eng, drafter.as_ref(), &mut active, true)
                    {
                        tracing::error!("flush hidraft pending before draft-slot rebalance error: {e}");
                    }
                }
                rebalance_draft_slots(&mut active, &mut free_df, max_df_slots);

            }
            // Clean shutdown, reached only via `shutdown_and_join` (or
            // channel close): quiesce CUDA first so graph/buffer/stream
            // drops below run against a settled stream, then checkpoint
            // the SQLite WAL and drop the radix manager (closing the DB
            // connection) before the engine's CUDA handles drop.
            let _ = eng.stream.sync();
            eng.clear_graphs();
            rkv.shutdown_checkpoint();
            drop(rkv);
        })
        .map_err(|e| anyhow::anyhow!("failed to spawn scheduler thread: {e}"))?;

    match init_rx.recv() {
        Ok(Ok(())) => {}
        Ok(Err(msg)) => {
            // Join before propagating: the failed thread owns `eng` /
            // `rkv` and must finish dropping them while the process lives.
            let _ = thread.join();
            return Err(anyhow::anyhow!("{msg}"));
        }
        Err(_) => {
            let _ = thread.join();
            return Err(anyhow::anyhow!(
                "scheduler thread exited during initialization"
            ));
        }
    }
    Ok(EngineSchedulerHandle {
        req_tx,
        metrics,
        next_req_id: AtomicU64::new(state::initial_req_id()),
        thread: std::sync::Mutex::new(Some(thread)),
        shutdown,
    })
}
