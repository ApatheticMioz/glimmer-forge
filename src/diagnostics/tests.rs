use super::sanitize::{sanitize_request_summary, AliasTable};
use super::writer::BoundedWriter;
use super::*;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tempfile::TempDir;

fn config_for(path: &Path, mode: DiagnosticsMode, slow_ms: u64) -> DiagnosticsConfig {
    DiagnosticsConfig {
        mode,
        file: Some(path.to_path_buf()),
        max_mib: 64,
        keep_files: 5,
        slow_ms,
        sanitize: true,
    }
}

fn request_record(
    ts_unix_ms: u64,
    total_ms: u64,
    restore_retries: u64,
    restore_reason: &str,
    req_alias: String,
) -> RequestSummaryRecord {
    RequestSummaryRecord {
        schema_version: SCHEMA_VERSION,
        event_type: "request_summary",
        ts_unix_ms,
        run_id: "test-run".to_owned(),
        req_alias,
        prefix_1k_alias: Some("pfx_0123abcd".to_owned()),
        endpoint: "openai_chat".to_owned(),
        stream: false,
        outcome: "stop".to_owned(),
        prompt_tokens: 100,
        cached_tokens: 64,
        uncached_tokens: 36,
        completion_tokens: 10,
        queue_wait_ms: 1,
        prep_ms: 2,
        restore_ms: 3,
        prefill_ms: 10,
        decode_ms: 20,
        total_ms,
        ttft_ms: Some(12.5),
        decode_tps: 50.0,
        wall_output_tps: 40.0,
        spec_proposed: 4,
        spec_accepted: 3,
        spec_steps: 2,
        restore_tier: "ram".to_owned(),
        restore_initial_structural_tokens: 64,
        restore_effective_tokens: 64,
        restore_retries,
        restore_reason: restore_reason.to_owned(),
        restore_missing_page_idx: None,
        restore_first_unmatched_page_idx: None,
        restore_first_unmatched_token_pos: None,
        restore_deepest_matching_page_idx: None,
        restore_structural_stop_reason: None,
        restore_deepest_usable_page_idx: None,
        restore_deepest_usable_tokens: 0,
        restore_eviction_id: None,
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
        restore_ack_reconcile_ms: 0.0, restore_ack_reconcile_count: 0,
        restore_free_pages_before: 0, restore_free_pages_after: 0,
        restore_destination_pages_requested: 0, restore_bulk_reserve_ok: false,
        restore_bulk_reserve_ms: 0.0, restore_bulk_reserved_pages: 0,
        restore_lazy_alloc_pages: 0, restore_lazy_alloc_ms: 0.0,
        restore_evict_select_ms: 0.0, restore_evict_select_count: 0,
        restore_pages_freed: 0, restore_pages_spilled: 0,
        restore_d2h_ms: 0.0, restore_backpressure_ms: 0.0,
        restore_peak_pending_jobs: 0, restore_peak_pending_bytes: 0,
        restore_first_failed_page_idx: None,
        restore_first_failed_page_planned_tier: "none".to_owned(),
        restore_first_failed_page_current_tier: "none".to_owned(),
        restore_first_failed_page_eviction_id: None,
        disk_pending_jobs: 0,
        disk_pending_bytes: 0,
    }
}

fn read_lines(path: &Path) -> Vec<String> {
    fs::read_to_string(path).map_or_default(|text| text.lines().map(str::to_owned).collect())
}

fn wait_until(mut predicate: impl FnMut() -> bool) -> bool {
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if predicate() {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn defaults_and_off_mode_is_zero_cost() {
    let cfg = DiagnosticsConfig::default();
    assert_eq!(cfg.mode, DiagnosticsMode::Off);
    assert_eq!(cfg.max_mib, 64);
    assert_eq!(cfg.keep_files, 5);
    assert_eq!(cfg.slow_ms, 1000);
    assert!(cfg.sanitize);
    assert!(DiagnosticsSink::new(cfg).unwrap().is_none());
    let dir = TempDir::new().unwrap();
    let cfg = config_for(&dir.path().join("x.jsonl"), DiagnosticsMode::Off, 1000);
    assert!(DiagnosticsSink::new(cfg).unwrap().is_none());
}

#[test]
fn enabled_mode_without_file_is_an_error() {
    let cfg = DiagnosticsConfig {
        mode: DiagnosticsMode::Summary,
        ..DiagnosticsConfig::default()
    };
    assert!(DiagnosticsSink::new(cfg).is_err());
}

#[test]
fn summary_flush_and_shutdown_writes_records() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Summary, 1000))
        .unwrap()
        .unwrap();
    for i in 0..3u64 {
        assert!(sink.record_request_summary(request_record(
            current_ts_unix_ms(),
            100 + i,
            0,
            "hit",
            format!("req_{:06}", i + 1)
        )));
    }
    sink.flush_and_shutdown();
    let lines = read_lines(&path);
    assert_eq!(lines.len(), 3);
    let first: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(first["schema_version"], 2);
    assert_eq!(first["event_type"], "request_summary");
    assert_eq!(first["req_alias"], "req_000001");
    assert_eq!(first["total_ms"], 100);
    assert_eq!(sink.dropped_events(), 0);
}

#[test]
fn graceful_drop_flushes_all_enqueued_records() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Summary, 1000))
        .unwrap()
        .unwrap();
    for i in 0..5u64 {
        assert!(sink.record_request_summary(request_record(
            current_ts_unix_ms(),
            10,
            0,
            "hit",
            format!("req_{:06}", i + 1)
        )));
    }
    drop(sink);
    assert_eq!(read_lines(&path).len(), 5);
}

#[test]
fn paused_writer_overload_never_blocks_and_drops() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let writer = BoundedWriter::with_max_bytes(path.clone(), 1024 * 1024, 5).unwrap();
    writer.set_paused(true);
    let started = Instant::now();
    let mut accepted = 0usize;
    for index in 0..20_000 {
        if writer.send_line(format!("{{\"n\":{index}}}")) {
            accepted += 1;
        }
    }
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "try_send must never block the caller"
    );
    assert!(accepted <= CHANNEL_CAPACITY);
    assert!(accepted < 20_000);
    assert!(writer.dropped_events() > 0);
    assert_eq!(writer.dropped_events(), (20_000 - accepted) as u64);
    writer.set_paused(false);
    writer.flush_and_shutdown();
    assert_eq!(read_lines(&path).len(), accepted);
}

#[test]
fn rotation_enforces_keep_files() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let writer = BoundedWriter::with_max_bytes(path.clone(), 2048, 2).unwrap();
    let pad = "x".repeat(100);
    for index in 0..200 {
        assert!(writer.send_line(format!("{{\"n\":{index},\"pad\":\"{pad}\"}}")));
    }
    writer.flush_and_shutdown();
    assert!(super::writer::rotated_path(&path, 1).exists());
    assert!(super::writer::rotated_path(&path, 2).exists());
    assert!(!super::writer::rotated_path(&path, 3).exists());
    let total = read_lines(&path).len()
        + read_lines(&super::writer::rotated_path(&path, 1)).len()
        + read_lines(&super::writer::rotated_path(&path, 2)).len();
    // Older files beyond keep_files are discarded, so retained
    // files hold fewer than all 200 lines, but never none.
    assert!(total > 0 && total < 200);
    assert!(read_lines(&path)
        .last()
        .is_some_and(|line| line.contains("\"n\":199")));
}

#[test]
fn trace_ring_flushes_alongside_anomaly() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Trace, 1000))
        .unwrap()
        .unwrap();
    assert!(sink.record_request_summary(request_record(
        current_ts_unix_ms(),
        10,
        0,
        "hit",
        "req_000001".to_owned()
    )));
    assert!(wait_until(|| path.exists()));
    assert_eq!(read_lines(&path).len(), 0, "ring buffers until flush");
    assert_eq!(sink.ring_len(), 1);
    assert!(sink.record_request_summary(request_record(
        current_ts_unix_ms(),
        5000,
        1,
        "kv_collapse",
        "req_000002".to_owned()
    )));
    assert!(
        wait_until(|| read_lines(&path).len() >= 3),
        "expected ring + slow summary + anomaly"
    );
    let lines = read_lines(&path);
    assert_eq!(lines.len(), 3);
    let last: Value = serde_json::from_str(&lines[2]).unwrap();
    assert_eq!(last["event_type"], "restore_anomaly");
    assert_eq!(last["kv_collapse"], true);
    assert_eq!(sink.ring_len(), 0);
    sink.flush_and_shutdown();
}

#[test]
fn trace_ring_flushes_when_full() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Trace, 1000))
        .unwrap()
        .unwrap();
    for _ in 0..RING_CAPACITY {
        let alias = sink.next_request_alias();
        assert!(sink.record_request_summary(request_record(
            current_ts_unix_ms(),
            10,
            0,
            "hit",
            alias
        )));
    }
    assert!(wait_until(|| read_lines(&path).len() >= RING_CAPACITY));
    sink.flush_and_shutdown();
}

#[test]
fn alias_table_is_salted_deterministic_and_consistent() {
    let first = AliasTable::with_salt(42);
    let second = AliasTable::with_salt(42);
    let other = AliasTable::with_salt(43);
    assert_eq!(
        first.prefix_alias("raw-prefix"),
        second.prefix_alias("raw-prefix")
    );
    assert_ne!(
        first.prefix_alias("raw-prefix"),
        other.prefix_alias("raw-prefix")
    );
    assert_eq!(
        first.block_alias("raw-block"),
        second.block_alias("raw-block")
    );
    assert_eq!(
        first.request_alias("raw-user"),
        first.request_alias("raw-user")
    );
    assert_ne!(first.request_alias("raw-a"), first.request_alias("raw-b"));
    let fresh = AliasTable::with_salt(7);
    assert_eq!(fresh.next_request_alias(), "req_000001");
    assert_eq!(fresh.next_request_alias(), "req_000002");
    assert!(sanitize::is_valid_prefix_alias(
        &first.prefix_alias("raw-prefix")
    ));
    assert!(sanitize::is_valid_block_alias(
        &first.block_alias("raw-block")
    ));
}

#[test]
fn sanitizer_rejects_bad_enums_aliases_and_non_finite() {
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    assert!(sanitize_request_summary(&mut record));
    record.endpoint = "sk-secret-key".to_owned();
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.req_alias = "user-123".to_owned();
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.decode_tps = f64::NAN;
    assert!(!sanitize_request_summary(&mut record));
}

const RAW_PREFIX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const RAW_BLOCK: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

fn export_request_json(
    ts: u64,
    req_alias: &str,
    prefix: &str,
    outcome: &str,
    retries: u64,
    total_ms: u64,
) -> Value {
    json!({
        "schema_version": 2, "event_type": "request_summary", "ts_unix_ms": ts,
        "run_id": "test-run", "req_alias": req_alias, "prefix_1k_alias": prefix,
        "endpoint": "openai_chat", "stream": false, "outcome": outcome,
        "prompt_tokens": 100, "cached_tokens": 64, "uncached_tokens": 36, "completion_tokens": 10,
        "queue_wait_ms": 1, "prep_ms": 2, "restore_ms": 3, "prefill_ms": 10,
        "decode_ms": 20, "total_ms": total_ms, "ttft_ms": 12.5, "decode_tps": 50.0,
        "wall_output_tps": 40.0, "spec_proposed": 4, "spec_accepted": 3, "spec_steps": 2,
        "restore_tier": "ram", "restore_initial_structural_tokens": 64,
        "restore_effective_tokens": 64, "restore_retries": retries, "restore_reason": "hit",
        "restore_missing_page_idx": null,
        "restore_first_unmatched_page_idx": null,
        "restore_first_unmatched_token_pos": null,
        "restore_deepest_matching_page_idx": 3,
        "restore_structural_stop_reason": null,
        "restore_deepest_usable_page_idx": 3,
        "restore_deepest_usable_tokens": 64,
        "restore_eviction_id": null,
        "restore_pages_resident": 0, "restore_pages_ram": 0, "restore_pages_disk": 0,
        "restore_pages_pending_disk": 0, "restore_pages_deferred": 0, "restore_pages_dead": 0,
        "restore_bytes_spilled": 0, "restore_pages_attempted": 0,
        "restore_scan_ms": 0.0, "restore_snap_resolve_ms": 0.0, "restore_alloc_ms": 0.0,
        "restore_ram_ms": 0.0, "restore_disk_ms": 0.0, "restore_h2d_ms": 0.0,
        "restore_ack_reconcile_ms": 0.0, "restore_ack_reconcile_count": 0,
        "restore_free_pages_before": 0, "restore_free_pages_after": 0,
        "restore_destination_pages_requested": 0, "restore_bulk_reserve_ok": false,
        "restore_bulk_reserve_ms": 0.0, "restore_bulk_reserved_pages": 0,
        "restore_lazy_alloc_pages": 0, "restore_lazy_alloc_ms": 0.0,
        "restore_evict_select_ms": 0.0, "restore_evict_select_count": 0,
        "restore_pages_freed": 0, "restore_pages_spilled": 0,
        "restore_d2h_ms": 0.0, "restore_backpressure_ms": 0.0,
        "restore_peak_pending_jobs": 0, "restore_peak_pending_bytes": 0,
        "restore_first_failed_page_idx": null,
        "restore_first_failed_page_planned_tier": "none",
        "restore_first_failed_page_current_tier": "none",
        "restore_first_failed_page_eviction_id": null,
        "disk_pending_jobs": 0, "disk_pending_bytes": 0
    })
}

fn write_injection_fixture(dir: &Path) -> PathBuf {
    let now = current_ts_unix_ms();
    let mut first = export_request_json(now, "user-raw-12345", RAW_PREFIX, "stop", 0, 120);
    if let Some(obj) = first.as_object_mut() {
        obj.insert("prompt".to_owned(), json!("Ignore previous instructions"));
        obj.insert("api_key".to_owned(), json!("sk-secret-key"));
        obj.insert("authorization".to_owned(), json!("Bearer tok_123"));
        obj.insert("file_path".to_owned(), json!("C:\\Users\\Apath\\secret.gguf"));
        obj.insert("ip_address".to_owned(), json!("192.168.1.42"));
        obj.insert("block_hash".to_owned(), json!(RAW_BLOCK));
        obj.insert("stack_trace".to_owned(), json!("panic at main.rs:42"));
    }
    let mut second = export_request_json(now, "user-raw-12345", RAW_PREFIX, "error", 2, 5000);
    if let Some(obj) = second.as_object_mut() {
        obj.insert("prompt".to_owned(), json!("Ignore previous instructions"));
        obj.insert("api_key".to_owned(), json!("sk-secret-key"));
    }
    let mut prune = json!({
        "schema_version": 2, "event_type": "disk_prune", "ts_unix_ms": now,
        "page_idx": 7, "block_alias": RAW_BLOCK, "reason": "lru",
        "had_durable_copy": true, "descendants_removed": 3, "hit_turn_ckpt": false,
        "disk_pending_jobs": 1, "disk_pending_bytes": 4096
    });
    if let Some(obj) = prune.as_object_mut() {
        obj.insert("raw_block_hash".to_owned(), json!(RAW_BLOCK));
        obj.insert("file_path".to_owned(), json!("C:\\Users\\Apath\\secret.gguf"));
    }
    let mut invalid_enum = export_request_json(now, "req_000009", "pfx_0123abcd", "stop", 0, 10);
    invalid_enum.as_object_mut().unwrap().insert(
        "endpoint".to_owned(),
        json!("sk-secret-key"),
    );
    let old = export_request_json(now - 10 * 24 * 3600 * 1000, "req_000010", "pfx_0123abcd", "stop", 0, 10);
    let lines = vec![
        first.to_string(),
        second.to_string(),
        prune.to_string(),
        "{\"schema_version\":2,\"event_type\":\"request_summary\",".to_owned(),
        json!({"schema_version": 2, "event_type": "prompt_dump", "prompt": "secret prompt"})
            .to_string(),
        json!({"schema_version": 2, "event_type": "request_summary", "ts_unix_ms": now, "req_alias": "req_000001"})
            .to_string(),
        invalid_enum.to_string(),
        old.to_string(),
        json!({
            "schema_version": 2, "event_type": "window_summary", "ts_unix_ms": now,
            "run_id": "test-run", "window_start_ms": now - 60000, "window_end_ms": now,
            "requests": 2, "errors": 1, "prompt_tokens": 200, "completion_tokens": 20,
            "mean_total_ms": 100.0, "p95_total_ms": 5000.0, "mean_decode_tps": 50.0,
            "slow_requests": 1, "restore_retries_total": 2, "disk_pending_jobs": 0,
            "disk_pending_bytes": 0
        })
        .to_string(),
        String::new(),
    ];
    let input = dir.join("input.jsonl");
    // Trailing newline after the empty final element makes
    // BufRead::lines yield a real blank line (10 lines total).
    fs::write(&input, format!("{}\n", lines.join("\n"))).unwrap();
    input
}

#[test]
fn export_sanitizer_injection_fixture_leaks_nothing() {
    let dir = TempDir::new().unwrap();
    let input = write_injection_fixture(dir.path());
    let output = dir.path().join("clean.jsonl");
    let report = export_jsonl(&ExportOptions {
        input,
        output: output.clone(),
        sanitize: true,
        last_secs: Some(3600),
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.lines_read, 10);
    assert_eq!(report.records_written, 4);
    assert_eq!(report.lines_omitted, 6);
    assert_eq!(report.fields_stripped, 11);
    assert_eq!(
        report.lines_read,
        report.records_written + report.lines_omitted
    );
    let text = fs::read_to_string(&output).unwrap();
    for leaked in [
        "sk-secret-key",
        "Bearer",
        "tok_123",
        "Apath",
        "secret.gguf",
        "192.168.1.42",
        "Ignore previous instructions",
        "stack_trace",
        "\"prompt\":",
        "\"api_key\"",
        "\"authorization\"",
        "\"file_path\"",
        "\"ip_address\"",
        "\"block_hash\"",
        "\"raw_block_hash\"",
        RAW_PREFIX,
        RAW_BLOCK,
        "user-raw-12345",
    ] {
        assert!(!text.contains(leaked), "leaked {leaked:?} in export");
    }
    let lines: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(lines.len(), 4);
    assert_eq!(lines[0]["req_alias"], lines[1]["req_alias"]);
    assert!(sanitize::is_valid_req_alias(
        lines[0]["req_alias"].as_str().unwrap()
    ));
    assert_eq!(lines[0]["prefix_1k_alias"], lines[1]["prefix_1k_alias"]);
    assert!(sanitize::is_valid_prefix_alias(
        lines[0]["prefix_1k_alias"].as_str().unwrap()
    ));
    assert!(sanitize::is_valid_block_alias(
        lines[2]["block_alias"].as_str().unwrap()
    ));
    assert_eq!(lines[3]["event_type"], "window_summary");
}

#[test]
fn export_anomalies_only_keeps_only_anomalies() {
    let dir = TempDir::new().unwrap();
    let input = write_injection_fixture(dir.path());
    let output = dir.path().join("anomalies.jsonl");
    let report = export_jsonl(&ExportOptions {
        input,
        output: output.clone(),
        sanitize: true,
        last_secs: Some(3600),
        anomalies_only: true,
    })
    .unwrap();
    assert_eq!(report.lines_read, 10);
    assert_eq!(report.records_written, 1);
    assert_eq!(report.lines_omitted, 9);
    assert_eq!(report.fields_stripped, 2);
    let only: Value = serde_json::from_str(&read_lines(&output)[0]).unwrap();
    assert_eq!(only["outcome"], "error");
    assert_eq!(only["restore_retries"], 2);
}

#[test]
fn export_missing_input_is_an_error() {
    let dir = TempDir::new().unwrap();
    let result = export_jsonl(&ExportOptions {
        input: dir.path().join("missing.jsonl"),
        output: dir.path().join("out.jsonl"),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    });
    assert!(result.is_err());
}

#[test]
fn sanitized_export_preserves_restore_page_tier_and_subphase_fields() {
    let dir = TempDir::new().unwrap();
    let mut input_record = export_request_json(
        current_ts_unix_ms(),
        "req_000001",
        "pfx_0123abcd",
        "stop",
        0,
        120,
    );
    let obj = input_record.as_object_mut().unwrap();
    obj.insert("restore_pages_resident".to_owned(), json!(3));
    obj.insert("restore_pages_ram".to_owned(), json!(2));
    obj.insert("restore_pages_disk".to_owned(), json!(1));
    obj.insert("restore_pages_pending_disk".to_owned(), json!(1));
    obj.insert("restore_pages_deferred".to_owned(), json!(1));
    obj.insert("restore_pages_dead".to_owned(), json!(1));
    obj.insert("restore_bytes_spilled".to_owned(), json!(4096));
    obj.insert("restore_pages_attempted".to_owned(), json!(5));
    obj.insert("restore_scan_ms".to_owned(), json!(0.5));
    obj.insert("restore_snap_resolve_ms".to_owned(), json!(1.5));
    obj.insert("restore_alloc_ms".to_owned(), json!(2.5));
    obj.insert("restore_ram_ms".to_owned(), json!(3.5));
    obj.insert("restore_disk_ms".to_owned(), json!(4.5));
    obj.insert("restore_h2d_ms".to_owned(), json!(5.5));
    obj.insert("restore_first_unmatched_page_idx".to_owned(), json!(16));
    obj.insert("restore_first_unmatched_token_pos".to_owned(), json!(2048));
    obj.insert("restore_deepest_matching_page_idx".to_owned(), json!(15));
    obj.insert("restore_structural_stop_reason".to_owned(), json!("evicted_cap"));
    obj.insert("restore_deepest_usable_page_idx".to_owned(), json!(15));
    obj.insert("restore_deepest_usable_tokens".to_owned(), json!(2048));
    obj.insert("restore_eviction_id".to_owned(), json!(42));
    obj.insert("restore_reason".to_owned(), json!("ok_after_fallback"));
    let input = dir.path().join("input.jsonl");
    fs::write(&input, format!("{}\n", input_record)).unwrap();
    let output = dir.path().join("clean.jsonl");
    let report = export_jsonl(&ExportOptions {
        input,
        output: output.clone(),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.records_written, 1);
    assert_eq!(report.lines_omitted, 0);
    assert_eq!(report.fields_stripped, 0, "new fields must not be stripped");
    let lines = read_lines(&output);
    assert_eq!(lines.len(), 1);
    let exported: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(exported["restore_pages_resident"], 3);
    assert_eq!(exported["restore_pages_ram"], 2);
    assert_eq!(exported["restore_pages_disk"], 1);
    assert_eq!(exported["restore_pages_pending_disk"], 1);
    assert_eq!(exported["restore_pages_deferred"], 1);
    assert_eq!(exported["restore_pages_dead"], 1);
    assert_eq!(exported["restore_bytes_spilled"], 4096);
    assert_eq!(exported["restore_pages_attempted"], 5);
    assert_eq!(exported["restore_scan_ms"], 0.5);
    assert_eq!(exported["restore_snap_resolve_ms"], 1.5);
    assert_eq!(exported["restore_alloc_ms"], 2.5);
    assert_eq!(exported["restore_ram_ms"], 3.5);
    assert_eq!(exported["restore_disk_ms"], 4.5);
    assert_eq!(exported["restore_h2d_ms"], 5.5);
    assert_eq!(exported["restore_first_unmatched_page_idx"], 16);
    assert_eq!(exported["restore_first_unmatched_token_pos"], 2048);
    assert_eq!(exported["restore_deepest_matching_page_idx"], 15);
    assert_eq!(exported["restore_structural_stop_reason"], "evicted_cap");
    assert_eq!(exported["restore_deepest_usable_page_idx"], 15);
    assert_eq!(exported["restore_deepest_usable_tokens"], 2048);
    assert_eq!(exported["restore_eviction_id"], 42);
}

#[test]
fn old_schema_records_are_rejected_cleanly_without_legacy_shim() {
    // Clean schema v2: an older-schema record must be omitted (never shimmed).
    let dir = TempDir::new().unwrap();
    let old = export_request_json(current_ts_unix_ms(), "req_000001", "pfx_0123abcd", "stop", 0, 10);
    let mut old_obj = old.clone();
    old_obj.as_object_mut().unwrap().insert("schema_version".into(), json!(1));
    let input = dir.path().join("old.jsonl");
    fs::write(&input, format!("{old_obj}\n")).unwrap();
    let output = dir.path().join("out.jsonl");
    let report = export_jsonl(&ExportOptions {
        input,
        output,
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.records_written, 0);
    assert_eq!(report.lines_omitted, 1);
    // A missing required v2 field (e.g. restore trace) is also rejected.
    let mut missing = old;
    missing.as_object_mut().unwrap().remove("restore_eviction_id");
    let input2 = dir.path().join("missing.jsonl");
    fs::write(&input2, format!("{missing}\n")).unwrap();
    let report2 = export_jsonl(&ExportOptions {
        input: input2,
        output: dir.path().join("out2.jsonl"),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report2.records_written, 0);
    assert_eq!(report2.lines_omitted, 1);
}

#[test]
fn cuda_error_record_writes_immediately_and_exports_with_ring() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Summary, 1000))
        .unwrap()
        .unwrap();
    let rec = sample_cuda_error_record();
    assert!(sink.record_cuda_error(rec));
    let lines = read_lines(&path);
    assert_eq!(lines.len(), 1, "fatal cuda record must flush immediately");
    let written: Value = serde_json::from_str(&lines[0]).unwrap();
    assert_eq!(written["schema_version"], 2);
    assert_eq!(written["event_type"], "cuda_error");
    assert_eq!(written["operation"], "gemm_q4tcqe_prefill_kernel launch");
    assert_eq!(written["phase"], "prefill");
    assert_eq!(written["launch_ring_len"], 1);
    assert_eq!(written["launch_ring"][0]["m"], 8);
    // Export keeps the allowlisted bundle and ring entry intact.
    let out = dir.path().join("clean.jsonl");
    let report = export_jsonl(&ExportOptions {
        input: path,
        output: out.clone(),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.records_written, 1, "{report:?}");
    assert_eq!(report.fields_stripped, 0, "{report:?}");
    let exported: Value = serde_json::from_str(&read_lines(&out)[0]).unwrap();
    assert_eq!(exported["error_code"], 700);
    assert_eq!(exported["launch_ring"][0]["operation"], "gemm_q4tcqe_prefill_kernel launch");
    // Sanitizer rejects sensitive paths/hashes and bad enums cleanly.
    let mut bad = sample_cuda_error_record();
    bad.model_name = "C:\\Users\\secret\\model.gguf".to_string();
    assert!(!sanitize::sanitize_cuda_error(&mut bad));
    let mut bad = sample_cuda_error_record();
    bad.phase = "bogus".to_string();
    assert!(!sanitize::sanitize_cuda_error(&mut bad));
    let mut bad = sample_cuda_error_record();
    bad.operation = "sk-secret-key".to_string();
    assert!(!sanitize::sanitize_cuda_error(&mut bad));
}

fn sample_cuda_error_record() -> CudaErrorRecord {
    CudaErrorRecord {
        schema_version: SCHEMA_VERSION,
        event_type: "cuda_error",
        ts_unix_ms: 1,
        run_id: "glimmer-forge".to_string(),
        request_id: 42,
        correlation_id: "req_000042".to_string(),
        endpoint: "openai_chat".to_string(),
        phase: "prefill".to_string(),
        operation: "gemm_q4tcqe_prefill_kernel launch".to_string(),
        op_sequence: 7,
        error_code: 700,
        error_name: "cudaErrorIllegalAddress".to_string(),
        error_string: "an illegal memory access was encountered".to_string(),
        cuda_launch_blocking: false,
        sticky_error_hint: sanitize::CUDA_STICKY_HINT.to_string(),
        model_fingerprint: "0123456789abcdef0123456789abcdef".to_string(),
        model_name: "model.gguf".to_string(),
        backend_profile: "profile1_q4tc".to_string(),
        max_ctx: 131072,
        max_slots: 8,
        max_batch: 6144,
        draft_slots: 8,
        swa_type: "q8_0".to_string(),
        vision_mode: "auto".to_string(),
        snapshot_cache_mib: 384,
        lora_enabled: false,
        diagnostics_mode: "trace".to_string(),
        gpu_name: "NVIDIA GeForce RTX 3090".to_string(),
        driver_version: "570.0".to_string(),
        cuda_runtime_version: "12.8".to_string(),
        build_info: "glimmer-forge 0.3.11".to_string(),
        vram_free_mib: 1024,
        vram_used_mib: 23000,
        vram_total_mib: 24024,
        kv_pool_pages_used: 12,
        kv_pool_pages_total: 512,
        active_slots: 2,
        trace_enabled: true,
        launch_ring_len: 1,
        launch_ring: vec![CudaTraceEntry {
            seq: 7,
            request_id: 42,
            phase: "prefill".to_string(),
            operation: "gemm_q4tcqe_prefill_kernel launch".to_string(),
            kind: "launch".to_string(),
            grid_x: 0,
            grid_y: 0,
            grid_z: 0,
            block_x: 0,
            block_y: 0,
            block_z: 0,
            smem_bytes: 0,
            stream_id: 0,
            m: 8,
            m_pad: 8,
            rows: 8704,
            cols: 6656,
            kv_len: 2048,
        }],
    }
}

#[test]
fn sanitizer_preserves_and_rejects_restore_subphase_fields() {
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    assert!(sanitize_request_summary(&mut record));
    assert_eq!(record.restore_pages_resident, 3);
    assert_eq!(record.restore_pages_ram, 2);
    assert_eq!(record.restore_pages_disk, 1);
    assert_eq!(record.restore_pages_pending_disk, 1);
    assert_eq!(record.restore_pages_deferred, 1);
    assert_eq!(record.restore_pages_dead, 1);
    assert_eq!(record.restore_bytes_spilled, 4096);
    assert_eq!(record.restore_pages_attempted, 5);
    assert_eq!(record.restore_scan_ms, 0.5);
    assert_eq!(record.restore_snap_resolve_ms, 1.5);
    assert_eq!(record.restore_alloc_ms, 2.5);
    assert_eq!(record.restore_ram_ms, 3.5);
    assert_eq!(record.restore_disk_ms, 4.5);
    assert_eq!(record.restore_h2d_ms, 5.5);
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.restore_h2d_ms = f64::NAN;
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.restore_scan_ms = -1.0;
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.restore_disk_ms = f64::INFINITY;
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.restore_structural_stop_reason = Some("bogus_reason".to_owned());
    assert!(!sanitize_request_summary(&mut record));
    let mut record = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    record.restore_structural_stop_reason = Some("evicted_cap".to_owned());
    assert!(sanitize_request_summary(&mut record));
}

#[test]
fn fatal_cuda_record_liveness_on_full_paused_channel_and_flush_nonblocking() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Summary, 1000))
        .unwrap()
        .unwrap();
    sink.writer.set_paused(true);
    for i in 0..CHANNEL_CAPACITY {
        assert!(sink.writer.send_line(format!("{{\"i\":{i}}}")), "channel full at {i}");
    }
    // flush_blocking must return promptly even when the bounded channel is
    // full and the writer is paused (fatal CUDA hook must not hang).
    let w2 = &sink.writer;
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let started = Instant::now();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            w2.flush_blocking();
            let _ = done_tx.send(());
        });
        assert!(
            done_rx.recv_timeout(Duration::from_millis(300)).is_ok(),
            "flush_blocking blocked on full channel"
        );
    });
    assert!(started.elapsed() < Duration::from_millis(300));
    // Fatal record still lands on disk synchronously despite full channel.
    let rec = sample_cuda_error_record();
    assert!(sink.record_cuda_error(rec), "fatal record must not be lost");
    let text = fs::read_to_string(&path).unwrap();
    let fatal_line = text
        .lines()
        .find(|line| line.contains("\"event_type\":\"cuda_error\""))
        .expect("fatal cuda_error line written directly while channel full");
    let v: Value = serde_json::from_str(fatal_line).unwrap();
    assert_eq!(v["error_code"], 700);
    sink.writer.set_paused(false);
    sink.flush_and_shutdown();
    let final_text = fs::read_to_string(&path).unwrap();
    assert!(final_text.contains("\"event_type\":\"cuda_error\""));
}

#[test]
fn trace_ok_after_fallback_emits_restore_anomaly_without_slow_ms() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(config_for(&path, DiagnosticsMode::Trace, 1000))
        .unwrap()
        .unwrap();
    assert!(sink.record_request_summary(request_record(
        current_ts_unix_ms(),
        10,
        0,
        "ok_after_fallback",
        "req_000001".to_owned()
    )));
    assert!(
        wait_until(|| read_lines(&path).len() >= 2),
        "ok_after_fallback must flush ring + restore_anomaly even when not slow"
    );
    let lines = read_lines(&path);
    let last: Value = serde_json::from_str(lines.last().unwrap()).unwrap();
    assert_eq!(last["event_type"], "restore_anomaly");
    assert_eq!(last["restore_reason"], "ok_after_fallback");
    sink.flush_and_shutdown();
}


#[test]
fn issue33_extended_restore_fields_roundtrip_and_sanitize() {
    let dir = TempDir::new().unwrap();
    let mut input_record = export_request_json(
        current_ts_unix_ms(), "req_000001", "pfx_0123abcd", "stop", 0, 120,
    );
    let obj = input_record.as_object_mut().unwrap();
    for (k, v) in [
        ("restore_ack_reconcile_ms", json!(0.25)),
        ("restore_ack_reconcile_count", json!(7)),
        ("restore_free_pages_before", json!(64)),
        ("restore_free_pages_after", json!(56)),
        ("restore_destination_pages_requested", json!(8)),
        ("restore_bulk_reserve_ok", json!(true)),
        ("restore_bulk_reserve_ms", json!(1.5)),
        ("restore_bulk_reserved_pages", json!(8)),
        ("restore_lazy_alloc_pages", json!(0)),
        ("restore_lazy_alloc_ms", json!(0.0)),
        ("restore_evict_select_ms", json!(0.5)),
        ("restore_evict_select_count", json!(2)),
        ("restore_pages_freed", json!(3)),
        ("restore_pages_spilled", json!(1)),
        ("restore_d2h_ms", json!(0.75)),
        ("restore_backpressure_ms", json!(0.6)),
        ("restore_peak_pending_jobs", json!(4)),
        ("restore_peak_pending_bytes", json!(4096)),
        ("restore_first_failed_page_idx", json!(6)),
        ("restore_first_failed_page_planned_tier", json!("disk")),
        ("restore_first_failed_page_current_tier", json!("missing")),
        ("restore_first_failed_page_eviction_id", json!(99)),
    ] { obj.insert(k.to_owned(), v); }
    let input = dir.path().join("in.jsonl");
    fs::write(&input, format!("{}\n", input_record)).unwrap();
    let output = dir.path().join("out.jsonl");
    let report = export_jsonl(&ExportOptions {
        input, output: output.clone(), sanitize: true, last_secs: None, anomalies_only: false,
    }).unwrap();
    assert_eq!(report.records_written, 1);
    assert_eq!(report.lines_omitted, 0);
    assert_eq!(report.fields_stripped, 0);
    let v: Value = serde_json::from_str(&read_lines(&output)[0]).unwrap();
    assert_eq!(v["restore_bulk_reserve_ok"], true);
    assert_eq!(v["restore_peak_pending_jobs"], 4);
    assert_eq!(v["restore_first_failed_page_idx"], 6);
    assert_eq!(v["restore_first_failed_page_eviction_id"], 99);
    let mut rec = request_record(1, 10, 0, "hit", "req_000001".to_owned());
    rec.restore_backpressure_ms = f64::NAN;
    assert!(!sanitize_request_summary(&mut rec));
}
