//! Unit tests for `telemetry` (extracted via `#[path]` from
//! `telemetry.rs` to keep that file comfortably under 1000 lines.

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
        swa_dflash_budget_bytes: AtomicU64::new(0),
        hidraft_snap_bytes: AtomicU64::new(0), hidraft_snap_budget_bytes: AtomicU64::new(0),
        vis_cache_bytes: AtomicU64::new(0),
        dflash_strips_total: AtomicU64::new(0), kv_ram_spills_total: AtomicU64::new(0),
        kv_ram_restores_total: AtomicU64::new(0), kv_ram_evictions_total: AtomicU64::new(0),
        kv_ram_bytes: AtomicU64::new(0), kv_disk_writes_total: AtomicU64::new(0),
        kv_disk_restores_total: AtomicU64::new(0), kv_disk_errors_total: AtomicU64::new(0),
        kv_disk_evictions_total: AtomicU64::new(0), kv_disk_dropped_total: AtomicU64::new(0),
        kv_disk_free_bytes: AtomicU64::new(0), kv_disk_reserve_bytes: AtomicU64::new(0),
        kv_disk_drops_by_reason: [const { AtomicU64::new(0) }; 16],
        kv_disk_evictions_by_reason: [const { AtomicU64::new(0) }; 16],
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
        restore_tier: "ram",
        ..RequestTimings::default()
    };
    tel.observe_request_phase_timings(&t);
    let (_, prefill_sum, prefill_cnt) = tel.request_prefill_time_seconds.snapshot();
    let (_, ttft_sum, ttft_cnt) = tel.ttft_seconds.snapshot();
    let (_, q_sum, q_cnt) = tel.request_queue_time_seconds.snapshot();
    let (_, dec_sum, dec_cnt) = tel.request_decode_time_seconds.snapshot();
    let (_, restore_sum, restore_cnt) = tel.forge_request_restore_time_seconds.snapshot();
    assert_eq!((prefill_cnt, ttft_cnt, q_cnt, dec_cnt), (1, 1, 1, 1));
    assert!((prefill_sum - 0.300).abs() < 1e-4, "prefill_sum={prefill_sum}");
    assert!((ttft_sum - 0.550).abs() < 1e-4, "ttft_sum={ttft_sum}");
    assert!((q_sum - 0.150).abs() < 1e-4, "q_sum={q_sum}");
    assert!((dec_sum - 0.500).abs() < 1e-4, "dec_sum={dec_sum}");
    assert_eq!(restore_cnt, 1, "restore_ms must be observed once");
    assert!((restore_sum - 0.080).abs() < 1e-4, "restore_sum={restore_sum}");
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
    assert_eq!(tel.forge_request_restore_time_seconds.snapshot().2, 1, "no-restore cancels must not add restore samples");
}

#[test]
fn restore_histogram_skips_requests_without_a_restore_attempt() {
    let tel = PromTelemetry::new();
    // cache_prompt == false: tier stays "none" and restore_ms is 0.0.
    let no_restore = RequestTimings {
        restore_ms: 0.0,
        restore_tier: "none",
        ..RequestTimings::default()
    };
    tel.observe_request_phase_timings(&no_restore);
    assert_eq!(tel.forge_request_restore_time_seconds.snapshot().2, 0);
    // A positive restore_ms with tier "none" is still not an attempt.
    let tier_none = RequestTimings {
        restore_ms: 12.0,
        restore_tier: "none",
        ..RequestTimings::default()
    };
    tel.observe_request_phase_timings(&tier_none);
    assert_eq!(tel.forge_request_restore_time_seconds.snapshot().2, 0);
    // A real restore attempt observes restore_ms in seconds.
    let attempted = RequestTimings {
        restore_ms: 25.0,
        restore_tier: "disk",
        ..RequestTimings::default()
    };
    tel.observe_request_phase_timings(&attempted);
    let (_, sum, count) = tel.forge_request_restore_time_seconds.snapshot();
    assert_eq!(count, 1);
    assert!((sum - 0.025).abs() < 1e-4, "restore_sum={sum}");
}

#[test]
fn bounded_enqueue_rejects_when_full_without_counting_or_reusing_id() {
    let (req_tx, _req_rx) = mpsc::channel(1);
    let metrics = empty_metrics();
    let sched = EngineSchedulerHandle {
        req_tx,
        metrics: metrics.clone(),
        next_req_id: AtomicU64::new(1_000_000),        thread: std::sync::Mutex::new(None),
        shutdown: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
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
            reserve_policy: crate::answer_reserve::ReservePolicy::Fixed(0),
            reasoning_limit: 0,
            reasoning_close_tokens: Vec::new(),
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

#[test]
fn summary_emits_restore_page_tier_and_subphase_fields() {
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
    let t = RequestTimings {
        queue_wait_ms: Some(5.0),
        prefill_ms: Some(40.0),
        decode_ms: Some(35.0),
        total_ms: 120.0,
        ttft_ms: Some(50.0),
        restore_ms: 80.0,
        restore_tier: "disk",
        restore_reason: "ok",
        restore_pages_resident: 3,
        restore_pages_ram: 2,
        restore_pages_disk: 1,
        restore_pages_pending_disk: 1,
        restore_pages_deferred: 1,
        restore_pages_dead: 1,
        restore_bytes_spilled: 4096,
        restore_pages_attempted: 5,
        restore_scan_ms: 0.5,
        restore_snap_resolve_ms: 1.5,
        restore_alloc_ms: 2.5,
        restore_ram_ms: 3.5,
        restore_disk_ms: 4.5,
        restore_h2d_ms: 5.5,
        ..RequestTimings::default()
    };
    record_diag_request_summary(&diag, 42, "openai_chat", true, "stop", 128, 64, 16, Some(&t));
    sink.flush_and_shutdown();
    let text = std::fs::read_to_string(&path).unwrap();
    let rec: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
    assert_eq!(rec["restore_pages_resident"], 3);
    assert_eq!(rec["restore_pages_ram"], 2);
    assert_eq!(rec["restore_pages_disk"], 1);
    assert_eq!(rec["restore_pages_pending_disk"], 1);
    assert_eq!(rec["restore_pages_deferred"], 1);
    assert_eq!(rec["restore_pages_dead"], 1);
    assert_eq!(rec["restore_bytes_spilled"], 4096);
    assert_eq!(rec["restore_pages_attempted"], 5);
    assert_eq!(rec["restore_scan_ms"], 0.5);
    assert_eq!(rec["restore_snap_resolve_ms"], 1.5);
    assert_eq!(rec["restore_alloc_ms"], 2.5);
    assert_eq!(rec["restore_ram_ms"], 3.5);
    assert_eq!(rec["restore_disk_ms"], 4.5);
    assert_eq!(rec["restore_h2d_ms"], 5.5);
}
