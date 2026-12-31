//! Lock-free Prometheus histograms, KV pool gauges, and slot snapshots
//! exposed by `/metrics` and `/slots`.

use crate::diagnostics::{current_ts_unix_ms, DiagnosticsSink, RequestSummaryRecord};
use crate::scheduler::RequestTimings;
use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Canonical vLLM TTFT histogram buckets (seconds).
pub const VLLM_TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
    20.0, 40.0, 80.0, 160.0, 640.0, 2560.0,
];

/// Canonical vLLM ITL histogram buckets (seconds).
pub const VLLM_ITL_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0,
];

/// Request queue / prefill / decode time histogram buckets (seconds).
pub const VLLM_REQ_TIME_BUCKETS: &[f64] = &[
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0,
];

/// Lock-free fixed-bucket Prometheus histogram using atomic counters.
///
/// Stores non-cumulative bucket counts on the hot path (1 atomic add per observe)
/// and computes cumulative `_bucket` sums during `/metrics` scraping.
pub struct PromHistogram {
    bounds: &'static [f64],
    buckets: Vec<AtomicU64>,
    overflow: AtomicU64,
    sum_micros: AtomicU64,
    count: AtomicU64,
}

impl PromHistogram {
    pub fn new(bounds: &'static [f64]) -> Self {
        let buckets = (0..bounds.len()).map(|_| AtomicU64::new(0)).collect();
        Self {
            bounds,
            buckets,
            overflow: AtomicU64::new(0),
            sum_micros: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    pub fn observe_seconds(&self, secs: f64) {
        if !secs.is_finite() || secs < 0.0 {
            return;
        }
        let idx = self.bounds.partition_point(|&b| b < secs);
        if idx < self.buckets.len() {
            self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        } else {
            self.overflow.fetch_add(1, Ordering::Relaxed);
        }
        let micros = (secs * 1_000_000.0).round() as u64;
        self.sum_micros.fetch_add(micros, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// Snapshot cumulative `(le, count)` pairs (excluding `+Inf`), plus `(sum_seconds, total_count)`.
    pub fn snapshot(&self) -> (Vec<(f64, u64)>, f64, u64) {
        let mut cum = 0u64;
        let mut out = Vec::with_capacity(self.bounds.len());
        for (b, c) in self.bounds.iter().zip(self.buckets.iter()) {
            cum = cum.saturating_add(c.load(Ordering::Relaxed));
            out.push((*b, cum));
        }
        let overflow = self.overflow.load(Ordering::Relaxed);
        let total = cum.saturating_add(overflow);
        let _ = self.count.load(Ordering::Relaxed);
        let sum_secs = self.sum_micros.load(Ordering::Relaxed) as f64 / 1_000_000.0;
        (out, sum_secs, total)
    }
}

/// Map a scheduler `finish_reason` to the allowlisted diagnostics outcome.
/// Unknown finish reasons are reported as `stop` so the record always
/// passes `DiagnosticsSink` sanitization.
pub(crate) fn diag_outcome_from_finish_reason(finish_reason: &str) -> &'static str {
    match finish_reason {
        "length" => "length",
        "tool_calls" => "tool_calls",
        _ => "stop",
    }
}

fn ms_u64(ms: f64) -> u64 {
    if ms.is_finite() && ms > 0.0 {
        ms as u64
    } else {
        0
    }
}

/// Emit one `request_summary` diagnostics record when a sink is wired.
/// Zero cost when `diagnostics` is `None`: the early return happens before
/// any aliasing, allocation, or serialization. `timings` is `None` for
/// `Error` / cancelled paths where the scheduler sent no terminal timing
/// breakdown; those records carry zeroed phases and `ttft_ms: None`.
pub(crate) fn record_diag_request_summary(
    diagnostics: &Option<Arc<DiagnosticsSink>>,
    req_id: u64,
    endpoint: &'static str,
    stream: bool,
    outcome: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    timings: Option<&RequestTimings>,
) {
    let (queue_wait_ms, prep_ms, restore_ms, prefill_ms, decode_ms, total_ms) = match timings {
        Some(t) => (
            t.queue_wait_ms.unwrap_or(0.0),
            t.prep_ms,
            t.restore_ms,
            t.prefill_ms.unwrap_or(0.0),
            t.decode_ms.unwrap_or(0.0),
            t.total_ms,
        ),
        None => (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };
    let decode_tps = if decode_ms > 0.0 && completion_tokens > 0 {
        completion_tokens as f64 * 1000.0 / decode_ms
    } else {
        0.0
    };
    let wall_output_tps = if total_ms > 0.0 && completion_tokens > 0 {
        completion_tokens as f64 * 1000.0 / total_ms
    } else {
        0.0
    };
    // Emit live per-request summary unconditionally (even when `--diagnostics` is off).
    let (status, cancelled, finish_reason) = match outcome {
        "error" => (500u16, false, "error"),
        "cancelled" => (200u16, true, "cancel"),
        "length" => (200u16, false, "length"),
        "tool_calls" => (200u16, false, "tool_calls"),
        _ => (200u16, false, "stop"),
    };
    crate::cli::ui::log_request_summary(&crate::cli::ui::RequestLog {
        status,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        ttft_ms: timings.and_then(|t| t.ttft_ms),
        decode_tps: (decode_ms > 0.0 && completion_tokens > 0).then_some(decode_tps),
        wall_ms: total_ms,
        finish_reason,
        cancelled,
    });
    let Some(diag) = diagnostics.as_ref() else {
        return;
    };
    let record = RequestSummaryRecord {
        schema_version: 0,
        event_type: "request_summary",
        ts_unix_ms: current_ts_unix_ms(),
        run_id: "glimmer-forge".to_owned(),
        req_alias: diag.request_alias(&req_id.to_string()),
        prefix_1k_alias: timings
            .and_then(|t| t.prefix_hash_1k)
            .map(|hash| diag.prefix_alias(&hash.to_string())),
        endpoint: endpoint.to_owned(),
        stream,
        outcome: outcome.to_owned(),
        prompt_tokens: prompt_tokens as u64,
        cached_tokens: cached_tokens as u64,
        uncached_tokens: prompt_tokens.saturating_sub(cached_tokens) as u64,
        completion_tokens: completion_tokens as u64,
        queue_wait_ms: ms_u64(queue_wait_ms),
        prep_ms: ms_u64(prep_ms),
        restore_ms: ms_u64(restore_ms),
        prefill_ms: ms_u64(prefill_ms),
        decode_ms: ms_u64(decode_ms),
        total_ms: ms_u64(total_ms),
        ttft_ms: timings.and_then(|t| t.ttft_ms),
        decode_tps,
        wall_output_tps,
        spec_proposed: timings.map_or(0, |t| t.spec_proposed),
        spec_accepted: timings.map_or(0, |t| t.spec_accepted),
        spec_steps: timings.map_or(0, |t| t.spec_steps),
        restore_tier: timings.map_or("none", |t| t.restore_tier).to_owned(),
        restore_initial_structural_tokens: timings
            .map_or(0, |t| t.restore_initial_structural_tokens) as u64,
        restore_effective_tokens: timings.map_or(0, |t| t.restore_effective_tokens) as u64,
        restore_retries: timings.map_or(0, |t| t.restore_retries) as u64,
        restore_reason: timings.map_or("none", |t| t.restore_reason).to_owned(),
        restore_missing_page_idx: timings.and_then(|t| t.restore_missing_page_idx),
        disk_pending_jobs: timings.map_or(0, |t| t.disk_pending_jobs),
        disk_pending_bytes: timings.map_or(0, |t| t.disk_pending_bytes),
    };
    let _ = diag.record_request_summary(record);
}

/// Snapshot of a single inference slot for `GET /slots` (llama.cpp shape).
#[derive(Debug, Clone, Serialize)]
pub struct SlotSnapshot {
    pub id: usize,
    pub n_ctx: usize,
    pub is_processing: bool,
    pub id_task: u64,
    pub n_prompt_tokens: usize,
    pub n_prompt_tokens_processed: usize,
    pub n_prompt_tokens_cache: usize,
    pub n_decoded: usize,
    pub n_remaining: usize,
    pub spec_accepted: usize,
    pub state: u8,
}

/// Lock-free Prometheus histograms, KV pool gauges, and slot snapshots exposed on `/metrics` & `/slots`.
pub struct PromTelemetry {
    pub kv_pool_pages: AtomicU64,
    pub kv_used_pages: AtomicU64,
    pub kv_page_tokens: AtomicU64,
    pub ttft_seconds: PromHistogram,
    pub itl_seconds: PromHistogram,
    pub request_queue_time_seconds: PromHistogram,
    pub request_prefill_time_seconds: PromHistogram,
    pub request_decode_time_seconds: PromHistogram,
    pub slots: RwLock<Vec<SlotSnapshot>>,
}

impl Default for PromTelemetry {
    fn default() -> Self {
        Self::new()
    }
}

impl PromTelemetry {
    pub fn new() -> Self {
        Self {
            kv_pool_pages: AtomicU64::new(0),
            kv_used_pages: AtomicU64::new(0),
            kv_page_tokens: AtomicU64::new(128),
            ttft_seconds: PromHistogram::new(VLLM_TTFT_BUCKETS),
            itl_seconds: PromHistogram::new(VLLM_ITL_BUCKETS),
            request_queue_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_prefill_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_decode_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            slots: RwLock::new(Vec::new()),
        }
    }

    /// Observe phase histograms from scheduler-owned `RequestTimings`.
    ///
    /// Each phase is observed only when its timing is `Some`, i.e. the phase
    /// was actually reached: `request_queue_time_seconds` uses `queue_wait_ms`
    /// (which excludes restore/alloc), `request_prefill_time_seconds` uses
    /// `prefill_ms` (never TTFT), `request_decode_time_seconds` uses
    /// `decode_ms` (which excludes post-decode D2H), and TTFT is observed only
    /// when the scheduler actually produced a first token. A cancel before
    /// first token therefore skips prefill/decode/TTFT instead of recording
    /// fabricated zero samples, while a cancel after prefill/decode keeps the
    /// real measured phases.
    pub fn observe_request_phase_timings(&self, timings: &RequestTimings) {
        if let Some(queue_wait_ms) = timings.queue_wait_ms {
            self.request_queue_time_seconds
                .observe_seconds(queue_wait_ms / 1000.0);
        }
        if let Some(prefill_ms) = timings.prefill_ms {
            self.request_prefill_time_seconds
                .observe_seconds(prefill_ms / 1000.0);
        }
        if let Some(ttft_ms) = timings.ttft_ms {
            self.ttft_seconds.observe_seconds(ttft_ms / 1000.0);
        }
        if let Some(decode_ms) = timings.decode_ms {
            self.request_decode_time_seconds
                .observe_seconds(decode_ms / 1000.0);
        }
    }

    pub fn kv_cache_usage_frac(&self) -> f64 {
        let pool = self.kv_pool_pages.load(Ordering::Relaxed);
        if pool == 0 {
            return 0.0;
        }
        let used = self.kv_used_pages.load(Ordering::Relaxed);
        (used as f64 / pool as f64).clamp(0.0, 1.0)
    }

    pub fn kv_pool_tokens(&self, fallback_max_ctx: usize) -> usize {
        let pool = self.kv_pool_pages.load(Ordering::Relaxed);
        let page = self.kv_page_tokens.load(Ordering::Relaxed);
        if pool > 0 && page > 0 {
            (pool as usize).saturating_mul(page as usize)
        } else {
            fallback_max_ctx
        }
    }

    pub fn set_kv_pages(&self, used_pages: u64, pool_pages: u64, page_tokens: u64) {
        self.kv_used_pages.store(used_pages, Ordering::Relaxed);
        self.kv_pool_pages.store(pool_pages, Ordering::Relaxed);
        self.kv_page_tokens.store(page_tokens, Ordering::Relaxed);
    }

    pub fn set_slots(&self, snaps: Vec<SlotSnapshot>) {
        if let Ok(mut guard) = self.slots.write() {
            *guard = snaps;
        }
    }

    pub fn slots_snapshot(
        &self,
        max_slots: usize,
        max_ctx: usize,
        active_seqs: u64,
    ) -> Vec<SlotSnapshot> {
        if let Ok(guard) = self.slots.read() {
            if !guard.is_empty() {
                return guard.clone();
            }
        }
        let active = active_seqs as usize;
        (0..max_slots)
            .map(|id| {
                let busy = id < active;
                SlotSnapshot {
                    id,
                    n_ctx: max_ctx,
                    is_processing: busy,
                    id_task: 0,
                    n_prompt_tokens: 0,
                    n_prompt_tokens_processed: 0,
                    n_prompt_tokens_cache: 0,
                    n_decoded: 0,
                    n_remaining: 0,
                    spec_accepted: 0,
                    state: if busy { 1 } else { 0 },
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diagnostics::{DiagnosticsConfig, DiagnosticsMode};
    use crate::scheduler::{EngineSchedulerHandle, GenRequest, ServerMetrics};
    use crate::spec::SampleParams;
    use tokio::sync::mpsc;

    fn empty_metrics() -> Arc<ServerMetrics> {
        Arc::new(ServerMetrics {
            requests_total: AtomicU64::new(0), active_seqs: AtomicU64::new(0), waiting_seqs: AtomicU64::new(0),
            prompt_tokens_total: AtomicU64::new(0), cached_tokens_total: AtomicU64::new(0), gen_tokens_total: AtomicU64::new(0),
            spec_steps_total: AtomicU64::new(0), spec_accepted_total: AtomicU64::new(0),
            radix_evictions_total: AtomicU64::new(0), snap_evictions_total: AtomicU64::new(0),
            hidraft_strips_total: AtomicU64::new(0), radix_miss_no_snap_total: AtomicU64::new(0),
            queue_wait_ms_total: AtomicU64::new(0), queue_wait_ms_last: AtomicU64::new(0),
            json_guard_fallbacks_total: AtomicU64::new(0),
            swa_snaps_count: AtomicU64::new(0), swa_dflash_bytes: AtomicU64::new(0),
            hidraft_snap_bytes: AtomicU64::new(0), vis_cache_bytes: AtomicU64::new(0),
            dflash_strips_total: AtomicU64::new(0), kv_ram_spills_total: AtomicU64::new(0),
            kv_ram_restores_total: AtomicU64::new(0), kv_ram_evictions_total: AtomicU64::new(0),
            kv_ram_bytes: AtomicU64::new(0), kv_disk_writes_total: AtomicU64::new(0),
            kv_disk_restores_total: AtomicU64::new(0), kv_disk_errors_total: AtomicU64::new(0),
            kv_disk_evictions_total: AtomicU64::new(0), kv_disk_dropped_total: AtomicU64::new(0),
            kv_disk_free_bytes: AtomicU64::new(0), kv_disk_reserve_bytes: AtomicU64::new(0),
            kv_disk_drops_by_reason: [const { AtomicU64::new(0) }; 14],
            kv_disk_evictions_by_reason: [const { AtomicU64::new(0) }; 14],
            kv_disk_pending_jobs: AtomicU64::new(0), kv_disk_pending_bytes: AtomicU64::new(0),
            kv_disk_dropped_duplicate: AtomicU64::new(0), diag_dropped_events: AtomicU64::new(0),
            kv_disk_bytes: AtomicU64::new(0), max_ctx: 1024, max_slots: 1, model_name: "m".to_string(),
        })
    }

    #[test]
    fn phase_timings_are_independent_and_skip_unreached_phases() {
        let tel = PromTelemetry::new();
        let t = RequestTimings {
            queue_wait_ms: Some(150.0),
            prep_ms: 20.0,
            restore_ms: 80.0,
            prefill_ms: Some(300.0),
            decode_ms: Some(500.0),
            total_ms: 1050.0,
            ttft_ms: Some(550.0),
            ..RequestTimings::default()
        };
        tel.observe_request_phase_timings(&t);
        let (_, prefill_sum, prefill_cnt) = tel.request_prefill_time_seconds.snapshot();
        let (_, ttft_sum, ttft_cnt) = tel.ttft_seconds.snapshot();
        let (_, q_sum, q_cnt) = tel.request_queue_time_seconds.snapshot();
        let (_, dec_sum, dec_cnt) = tel.request_decode_time_seconds.snapshot();
        assert_eq!((prefill_cnt, ttft_cnt, q_cnt, dec_cnt), (1, 1, 1, 1));
        assert!((prefill_sum - 0.300).abs() < 1e-4, "prefill_sum={prefill_sum}");
        assert!((ttft_sum - 0.550).abs() < 1e-4, "ttft_sum={ttft_sum}");
        assert!((q_sum - 0.150).abs() < 1e-4, "q_sum={q_sum}");
        assert!((dec_sum - 0.500).abs() < 1e-4, "dec_sum={dec_sum}");
        // Cancel before first token: queue was reached, but prefill/decode/TTFT
        // were not completed/observed -> no fabricated zero samples.
        let cancelled_pre_ttft = RequestTimings {
            queue_wait_ms: Some(50.0),
            total_ms: 70.0,
            ..RequestTimings::default()
        };
        tel.observe_request_phase_timings(&cancelled_pre_ttft);
        assert_eq!(tel.ttft_seconds.snapshot().2, 1, "missing ttft_ms must not increment count");
        assert_eq!(tel.request_prefill_time_seconds.snapshot().2, 1);
        assert_eq!(tel.request_decode_time_seconds.snapshot().2, 1);
        assert_eq!(tel.request_queue_time_seconds.snapshot().2, 2);
        // Cancel after prefill + first token: the measured prefill and TTFT are
        // kept, but decode had no interval -> no zero decode sample.
        let cancelled_after_first = RequestTimings {
            queue_wait_ms: Some(25.0),
            prefill_ms: Some(80.0),
            ttft_ms: Some(105.0),
            total_ms: 130.0,
            ..RequestTimings::default()
        };
        tel.observe_request_phase_timings(&cancelled_after_first);
        assert_eq!(tel.request_queue_time_seconds.snapshot().2, 3);
        assert_eq!(tel.request_prefill_time_seconds.snapshot().2, 2);
        assert_eq!(tel.ttft_seconds.snapshot().2, 2);
        assert_eq!(tel.request_decode_time_seconds.snapshot().2, 1);
    }

    #[test]
    fn bounded_enqueue_rejects_when_full_without_counting_or_reusing_id() {
        let (req_tx, _req_rx) = mpsc::channel(1);
        let metrics = empty_metrics();
        let sched = EngineSchedulerHandle {
            req_tx,
            metrics: metrics.clone(),
            next_req_id: AtomicU64::new(1_000_000),
        };
        let mk_req = || {
            let (tx, _) = mpsc::unbounded_channel();
            GenRequest {
                id: 0,
                prompt_parts: Vec::new(),
                max_tokens: 4,
                params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 16, min_p: 0.0, seed: 1 },
                stop_strings: Vec::new(),
                json_mode: false,
                grammar: None,
                logprobs_top_n: None,
                return_progress: false,
                ignore_eos: false,
                cache_prompt: true,
                started_in_thinking: false,
                tx,
                t_http_recv: std::time::Instant::now(),
                endpoint: "openai_chat",
            }
        };
        assert_eq!(crate::server::try_enqueue_request(&sched, mk_req()).unwrap(), 1_000_001);
        assert!(matches!(
            crate::server::try_enqueue_request(&sched, mk_req()),
            Err(mpsc::error::TrySendError::Full(_))
        ));
        assert_eq!(metrics.requests_total.load(Ordering::Relaxed), 1);
        assert_eq!(sched.next_req_id.load(Ordering::Relaxed), 1_000_002);
    }

    #[test]
    fn cancel_summary_records_cancelled_outcome_with_no_ttft() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("diag.jsonl");
        let sink = DiagnosticsSink::new(DiagnosticsConfig {
            mode: DiagnosticsMode::Summary,
            file: Some(path.clone()),
            sanitize: true,
            ..DiagnosticsConfig::default()
        })
        .unwrap()
        .unwrap();
        let diag = Some(sink.clone());
        record_diag_request_summary(&diag, 42, "openai_chat", true, "cancelled", 12, 4, 0, None);
        sink.flush_and_shutdown();
        let text = std::fs::read_to_string(&path).unwrap();
        let rec: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(rec["outcome"], "cancelled");
        assert!(rec["ttft_ms"].is_null());
    }

    #[test]
    fn summary_mode_records_non_slow_done_requests_with_real_restore_values() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("diag.jsonl");
        let sink = DiagnosticsSink::new(DiagnosticsConfig {
            mode: DiagnosticsMode::Summary,
            file: Some(path.clone()),
            slow_ms: 10_000,
            sanitize: true,
            ..DiagnosticsConfig::default()
        })
        .unwrap()
        .unwrap();
        let diag = Some(sink.clone());
        let cases = [
            (1u64, "cold", "cold", "stop", 120.0),
            (2u64, "vram", "ok", "stop", 85.0),
            (3u64, "ram", "ok", "length", 210.0),
            (4u64, "disk", "ok", "tool_calls", 450.0),
            (5u64, "cold", "no_snap_match", "stop", 150.0),
            (6u64, "disk", "spilled_page_missing", "stop", 320.0),
        ];
        for (req_id, tier, reason, outcome, total_ms) in cases {
            let t = RequestTimings {
                queue_wait_ms: Some(5.0),
                prefill_ms: Some(40.0),
                decode_ms: Some(35.0),
                total_ms,
                ttft_ms: Some(50.0),
                restore_tier: tier,
                restore_reason: reason,
                ..RequestTimings::default()
            };
            record_diag_request_summary(
                &diag, req_id, "openai_chat", true, outcome, 128, 64, 16, Some(&t),
            );
        }
        sink.flush_and_shutdown();
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), cases.len(), "every non-slow Done request must be recorded");
        for (rec, (_, tier, reason, outcome, _)) in lines.iter().zip(cases.iter()) {
            assert_eq!(rec["event_type"], "request_summary");
            assert_eq!(rec["restore_tier"], *tier);
            assert_eq!(rec["restore_reason"], *reason);
            assert_eq!(rec["outcome"], *outcome);
        }
    }
}
