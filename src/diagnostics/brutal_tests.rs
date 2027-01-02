//! Adversarial diagnostics writer/export/sanitize tests.
use super::*;
use super::sanitize::*;
use serde_json::{json, Value};
use std::fs;
use std::sync::Arc;

fn valid_request_summary(ts: u64, req_alias: &str, extra: &Value) -> Value {
    let rec = RequestSummaryRecord {
        schema_version: SCHEMA_VERSION,
        event_type: "request_summary",
        ts_unix_ms: ts,
        run_id: "glimmer-forge".to_string(),
        req_alias: req_alias.to_string(),
        prefix_1k_alias: Some("pfx_0123abcd".to_string()),
        endpoint: "openai_chat".to_string(),
        stream: true,
        outcome: "stop".to_string(),
        prompt_tokens: 10,
        cached_tokens: 4,
        uncached_tokens: 6,
        completion_tokens: 2,
        queue_wait_ms: 1,
        prep_ms: 1,
        restore_ms: 1,
        prefill_ms: 2,
        decode_ms: 2,
        total_ms: 6,
        ttft_ms: Some(3.0),
        decode_tps: 10.0,
        wall_output_tps: 5.0,
        spec_proposed: 0,
        spec_accepted: 0,
        spec_steps: 0,
        restore_tier: "snap".to_string(),
        restore_initial_structural_tokens: 4,
        restore_effective_tokens: 4,
        restore_retries: 0,
        restore_reason: "ok".to_string(),
        restore_missing_page_idx: None,
        restore_first_unmatched_page_idx: None,
        restore_first_unmatched_token_pos: None,
        restore_deepest_matching_page_idx: None,
        restore_structural_stop_reason: None,
        restore_deepest_usable_page_idx: None,
        restore_deepest_usable_tokens: 0,
        restore_eviction_id: None,
        restore_pages_resident: 1,
        restore_pages_ram: 0,
        restore_pages_disk: 0,
        restore_pages_pending_disk: 0,
        restore_pages_deferred: 0,
        restore_pages_dead: 0,
        restore_bytes_spilled: 0,
        restore_pages_attempted: 1,
        restore_scan_ms: 0.1,
        restore_snap_resolve_ms: 0.1,
        restore_alloc_ms: 0.0,
        restore_ram_ms: 0.0,
        restore_disk_ms: 0.0,
        restore_h2d_ms: 0.0,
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
    };
    let mut v = serde_json::to_value(&rec).unwrap();
    if let (Some(obj), Some(extra)) = (v.as_object_mut(), extra.as_object()) {
        for (k, val) in extra {
            obj.insert(k.clone(), val.clone());
        }
    }
    v
}

#[test]
fn brutal_export_malformed_and_v1_and_bom_and_crlf_accounting() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.jsonl");
    let output = dir.path().join("out.jsonl");
    let now = current_ts_unix_ms();
    let old_ts = now.saturating_sub(10_000_000);
    // Clean schema v2 valid record (full field set).
    let v2 = valid_request_summary(now, "req_000001", &json!({}));
    let mut old_schema = v2.clone();
    old_schema.as_object_mut().unwrap().insert("schema_version".into(), json!(1));
    let mut extra_field = valid_request_summary(now, "req_000002", &json!({"prompt": "SECRET", "api_key": "sk-123"}));
    extra_field.as_object_mut().unwrap().insert("endpoint".into(), json!("openai_chat"));
    let mut bad_enum = valid_request_summary(now, "req_000003", &json!({"endpoint": "bogus_endpoint"}));
    bad_enum.as_object_mut().unwrap().insert("endpoint".into(), json!("bogus_endpoint"));
    let old_rec = valid_request_summary(old_ts, "req_000004", &json!({}));
    let lines = vec![
        format!("\u{feff}{}", v2), // UTF-8 BOM at file start
        String::new(),
        "   ".to_string(),
        "{not json".to_string(),
        "{\"schema_version\":2,\"event_type\":\"request_summary\"".to_string(),
        v2.to_string() + "\r", // CRLF-ish trailing CR
        extra_field.to_string(),
        bad_enum.to_string(),
        old_schema.to_string(),
        old_rec.to_string(),
        format!("{{\"schema_version\":2,\"event_type\":\"request_summary\",\"ts_unix_ms\":{now}}}"),
        format!("{{\"schema_version\":2,\"event_type\":\"unknown\",\"ts_unix_ms\":{now}}}"),
        format!("{{\"schema_version\":2,\"event_type\":\"request_summary\",\"ts_unix_ms\":\"{now}\"}}"),
        format!("{{\"schema_version\":2,\"event_type\":\"request_summary\",\"ts_unix_ms\":{now},\"run_id\":\"..\\\\etc\\\\passwd\",\"req_alias\":\"req_000099\",\"prefix_1k_alias\":null,\"endpoint\":\"openai_chat\",\"stream\":true,\"outcome\":\"stop\",\"prompt_tokens\":0,\"cached_tokens\":0,\"uncached_tokens\":0,\"completion_tokens\":0,\"queue_wait_ms\":0,\"prep_ms\":0,\"restore_ms\":0,\"prefill_ms\":0,\"decode_ms\":0,\"total_ms\":0,\"ttft_ms\":null,\"decode_tps\":0.0,\"wall_output_tps\":0.0,\"spec_proposed\":0,\"spec_accepted\":0,\"spec_steps\":0,\"restore_tier\":\"none\",\"restore_initial_structural_tokens\":0,\"restore_effective_tokens\":0,\"restore_retries\":0,\"restore_reason\":\"none\",\"restore_missing_page_idx\":null,\"disk_pending_jobs\":0,\"disk_pending_bytes\":0}}"),
        "x".repeat(200_000),
    ];
    fs::write(&input, lines.join("\n")).unwrap();

    let report = export_jsonl(&ExportOptions {
        input: input.clone(),
        output: output.clone(),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.lines_read, report.records_written + report.lines_omitted);
    assert!(report.lines_omitted >= 8, "malformed lines must be omitted: {report:?}");
    let out = fs::read_to_string(&output).unwrap();
    let mut written = 0u64;
    for line in out.lines() {
        let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("export emitted invalid JSON: {e}: {line}"));
        let obj = v.as_object().unwrap();
        assert_eq!(obj.get("schema_version").and_then(Value::as_u64), Some(2));
        assert!(obj.get("prompt").is_none(), "unknown field leaked: {line}");
        assert!(obj.get("api_key").is_none(), "unknown field leaked: {line}");
        let s = line.to_ascii_lowercase();
        assert!(!s.contains("secret") && !s.contains("sk-123") && !s.contains("passwd"), "sensitive leak: {line}");
        written += 1;
    }
    assert_eq!(written, report.records_written);
    // New-rate window must exclude old timestamp and include fresh records.
    let report2 = export_jsonl(&ExportOptions {
        input: input.clone(),
        output: dir.path().join("out2.jsonl"),
        sanitize: true,
        last_secs: Some(3600),
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report2.lines_read, report.lines_read);
    assert!(report2.records_written < report.records_written, "--last must filter old records");
    // anomalies_only must include errors/retries/kv-collapse only.
    let report3 = export_jsonl(&ExportOptions {
        input,
        output: dir.path().join("out3.jsonl"),
        sanitize: false,
        last_secs: None,
        anomalies_only: true,
    })
    .unwrap();
    assert!(report3.records_written <= report.records_written);
}

#[test]
fn brutal_sink_concurrent_writer_accounting_and_shutdown() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("diag.jsonl");
    let sink = DiagnosticsSink::new(DiagnosticsConfig {
        mode: DiagnosticsMode::Summary,
        file: Some(path.clone()),
        max_mib: 4,
        keep_files: 2,
        slow_ms: 1000,
        sanitize: true,
    })
    .unwrap()
    .expect("summary sink");
    let n = 400usize;
    let handles: Vec<_> = (0..4)
        .map(|t| {
            let sink = Arc::clone(&sink);
            std::thread::spawn(move || {
                for i in 0..n / 4 {
                    let idx = t * (n / 4) + i;
                    let alias = sink.request_alias(&format!("raw-req-{idx}"));
                    let mut rec = super::RequestSummaryRecord {
                        schema_version: SCHEMA_VERSION,
                        event_type: "request_summary",
                        ts_unix_ms: 1_700_000_000_000 + idx as u64,
                        run_id: "glimmer-forge".to_string(),
                        req_alias: alias,
                        prefix_1k_alias: None,
                        endpoint: "openai_chat".to_string(),
                        stream: true,
                        outcome: "stop".to_string(),
                        prompt_tokens: 10,
                        cached_tokens: 0,
                        uncached_tokens: 10,
                        completion_tokens: 1,
                        queue_wait_ms: 1,
                        prep_ms: 1,
                        restore_ms: 0,
                        prefill_ms: 1,
                        decode_ms: 1,
                        total_ms: 4,
                        ttft_ms: Some(1.0),
                        decode_tps: 1.0,
                        wall_output_tps: 1.0,
                        spec_proposed: 0,
                        spec_accepted: 0,
                        spec_steps: 0,
                        restore_tier: "none".to_string(),
                        restore_initial_structural_tokens: 0,
                        restore_effective_tokens: 0,
                        restore_retries: 0,
                        restore_reason: "none".to_string(),
                        restore_missing_page_idx: None,
                        restore_first_unmatched_page_idx: None,
                        restore_first_unmatched_token_pos: None,
                        restore_deepest_matching_page_idx: None,
                        restore_structural_stop_reason: None,
                        restore_deepest_usable_page_idx: None,
                        restore_deepest_usable_tokens: 0,
                        restore_eviction_id: None,
                        restore_pages_resident: 0,
                        restore_pages_ram: 0,
                        restore_pages_disk: 0,
                        restore_pages_pending_disk: 0,
                        restore_pages_deferred: 0,
                        restore_pages_dead: 0,
                        restore_bytes_spilled: 0,
                        restore_pages_attempted: 0,
                        restore_scan_ms: 0.0,
                        restore_snap_resolve_ms: 0.0,
                        restore_alloc_ms: 0.0,
                        restore_ram_ms: 0.0,
                        restore_disk_ms: 0.0,
                        restore_h2d_ms: 0.0,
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
                    };
                    rec.req_alias = sink.request_alias(&format!("raw-req-{idx}"));
                    assert!(sink.record_request_summary(rec));
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    sink.flush_and_shutdown();
    let text = fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len() as u64 + sink.dropped_events(), n as u64, "no silent event loss");
    let mut aliases = std::collections::HashSet::new();
    for line in &lines {
        let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("bad JSON line: {e}: {line}"));
        assert_eq!(v["event_type"], "request_summary");
        aliases.insert(v["req_alias"].as_str().unwrap().to_string());
    }
    assert_eq!(aliases.len(), lines.len(), "request aliases must be unique");
    // Flush is idempotent.
    sink.flush_and_shutdown();
    sink.flush_and_shutdown();
}

#[test]
fn brutal_writer_tiny_rotation_bounded_files_and_latest_record_present() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("tiny.jsonl");
    let w = BoundedWriter::with_max_bytes(path.clone(), 64, 2).unwrap();
    for i in 0..200 {
        assert!(w.send_line(format!("{{\"i\":{i},\"pad\":\"xxxxxxxxxxxxxxxx\"}}")));
    }
    w.flush_and_shutdown();
    let mut files: Vec<_> = fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert!(files.len() <= 3, "keep_files=2 must bound files: {files:?}");
    // The newest record must be present in the active file.
    let active = fs::read_to_string(&path).unwrap();
    assert!(active.contains("\"i\":199"), "latest line missing: {active}");
    for name in &files {
        let content = fs::read_to_string(dir.path().join(name)).unwrap();
        for line in content.lines() {
            let _: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corrupt rotated line: {e}: {line}"));
        }
    }
}

#[test]
fn brutal_sanitize_rejects_nan_inf_and_sensitive_aliases() {
    let mut rec = RequestSummaryRecord {
        schema_version: SCHEMA_VERSION,
        event_type: "request_summary",
        ts_unix_ms: 1,
        run_id: "glimmer-forge".into(),
        req_alias: "req_000001".into(),
        prefix_1k_alias: Some("pfx_0123abcd".into()),
        endpoint: "openai_chat".into(),
        stream: false,
        outcome: "stop".into(),
        prompt_tokens: 0, cached_tokens: 0, uncached_tokens: 0, completion_tokens: 0,
        queue_wait_ms: 0, prep_ms: 0, restore_ms: 0, prefill_ms: 0, decode_ms: 0, total_ms: 0,
        ttft_ms: Some(0.0), decode_tps: 0.0, wall_output_tps: 0.0,
        spec_proposed: 0, spec_accepted: 0, spec_steps: 0,
        restore_tier: "none".into(), restore_initial_structural_tokens: 0,
        restore_effective_tokens: 0, restore_retries: 0, restore_reason: "none".into(),
        restore_missing_page_idx: None,
        restore_first_unmatched_page_idx: None,
        restore_first_unmatched_token_pos: None,
        restore_deepest_matching_page_idx: None,
        restore_structural_stop_reason: None,
        restore_deepest_usable_page_idx: None,
        restore_deepest_usable_tokens: 0,
        restore_eviction_id: None,
        restore_pages_resident: 0, restore_pages_ram: 0, restore_pages_disk: 0,
        restore_pages_pending_disk: 0, restore_pages_deferred: 0, restore_pages_dead: 0,
        restore_bytes_spilled: 0, restore_pages_attempted: 0,
        restore_scan_ms: 0.0, restore_snap_resolve_ms: 0.0, restore_alloc_ms: 0.0,
        restore_ram_ms: 0.0, restore_disk_ms: 0.0, restore_h2d_ms: 0.0,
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
        disk_pending_jobs: 0, disk_pending_bytes: 0,
    };
    assert!(sanitize_request_summary(&mut rec));
    for (field, val) in [("decode_tps", f64::NAN), ("wall_output_tps", f64::INFINITY), ("restore_scan_ms", -1.0)] {
        let mut bad = rec.clone();
        match field {
            "decode_tps" => bad.decode_tps = val,
            "wall_output_tps" => bad.wall_output_tps = val,
            "restore_scan_ms" => bad.restore_scan_ms = val,
            _ => unreachable!(),
        }
        assert!(!sanitize_request_summary(&mut bad), "{field}={val} must be rejected");
    }
    let mut bad_alias = rec.clone();
    bad_alias.prefix_1k_alias = Some("pfx_ZZZZZZZZ".into());
    assert!(!sanitize_request_summary(&mut bad_alias));
    let mut bad_run = rec.clone();
    bad_run.run_id = "C:\\secret\\run".into();
    assert!(!sanitize_request_summary(&mut bad_run));
    let _ = rec;
}

#[test]
fn brutal_cuda_error_export_roundtrip_and_redaction() {
    let _guard = crate::cuda::cuda_trace_test_lock();
    crate::cuda::reset_cuda_trace_for_test();
    let mut rec = crate::cuda::build_cuda_error_record(700, "gemm_q4tcqe_prefill_kernel launch");
    assert_eq!(rec.event_type, "cuda_error");
    assert!(rec.error_name.contains("IllegalAddress"), "{}", rec.error_name);
    assert!(sanitize_cuda_error(&mut rec));
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("in.jsonl");
    let output = dir.path().join("out.jsonl");
    fs::write(&input, format!("{}\n", serde_json::to_string(&rec).unwrap())).unwrap();
    let report = export_jsonl(&ExportOptions {
        input: input.clone(),
        output: output.clone(),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.records_written, 1, "{report:?}");
    assert_eq!(report.lines_omitted, 0, "{report:?}");
    let out: Value = serde_json::from_str(fs::read_to_string(&output).unwrap().lines().next().unwrap()).unwrap();
    assert_eq!(out["schema_version"], 2);
    assert_eq!(out["event_type"], "cuda_error");
    assert_eq!(out["error_code"], 700);
    assert_eq!(out["operation"], "gemm_q4tcqe_prefill_kernel launch");
    assert_eq!(out["launch_ring_len"], 0);
    // Sensitive path/secret strings are rejected by both sanitizer and export.
    let mut bad = rec.clone();
    bad.model_name = "C:\\Users\\secret\\model.gguf".into();
    assert!(!sanitize_cuda_error(&mut bad));
    fs::write(&input, format!("{}\n", serde_json::to_string(&bad).unwrap())).unwrap();
    let report = export_jsonl(&ExportOptions {
        input,
        output: dir.path().join("out2.jsonl"),
        sanitize: true,
        last_secs: None,
        anomalies_only: false,
    })
    .unwrap();
    assert_eq!(report.records_written, 0);
}

#[test]
fn attack_urgent_fatal_write_must_not_stall_on_paused_nonfull_writer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let w = BoundedWriter::with_max_bytes(path, 0, 1).unwrap();
    w.set_paused(true);
    assert!(w.send_line("{\"queued\":1}"), "seed queued line");
    let started = std::time::Instant::now();
    let ok = w.write_urgent_line("{\"event_type\":\"cuda_error\"}");
    let elapsed = started.elapsed();
    w.set_paused(false);
    w.flush_and_shutdown();
    assert!(ok);
    assert!(
        elapsed < std::time::Duration::from_millis(200),
        "fatal urgent write stalled {:?} before returning while writer paused (flush request timeout)",
        elapsed
    );
}

#[test]
fn attack_urgent_fatal_write_must_not_stall_on_paused_full_writer() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let w = BoundedWriter::with_max_bytes(path.clone(), 0, 1).unwrap();
    w.set_paused(true);
    for i in 0..CHANNEL_CAPACITY {
        assert!(w.send_line(format!("{{\"i\":{i}}}")), "fill at {i}");
    }
    let started = std::time::Instant::now();
    let ok = w.write_urgent_line("{\"event_type\":\"cuda_error\",\"full\":true}");
    let elapsed = started.elapsed();
    assert!(ok, "urgent write must succeed while channel full");
    assert!(
        elapsed < std::time::Duration::from_millis(200),
        "fatal urgent write stalled {:?} while channel full/paused",
        elapsed
    );
    let text = fs::read_to_string(&path).unwrap();
    assert!(text.contains("\"event_type\":\"cuda_error\""), "{text}");
    w.set_paused(false);
    w.flush_and_shutdown();
}

#[test]
fn attack_urgent_write_readonly_and_closed_send_failure() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let w = BoundedWriter::with_max_bytes(path.clone(), 0, 1).unwrap();
    w.flush_and_shutdown();
    assert!(!w.send_line("late"), "send_line after shutdown must fail");
    assert!(w.dropped_events() >= 1);

    let w2 = BoundedWriter::with_max_bytes(path.clone(), 0, 1).unwrap();
    let mut perms = fs::metadata(&path).unwrap().permissions();
    perms.set_readonly(true);
    fs::set_permissions(&path, perms).unwrap();
    let ok = w2.write_urgent_line("{\"event_type\":\"cuda_error\"}");
    let mut perms = fs::metadata(&path).unwrap().permissions();
    #[allow(clippy::permissions_set_readonly_false)] // Restoring the test file's writability for cleanup.
    perms.set_readonly(false);
    let _ = fs::set_permissions(&path, perms);
    assert!(!ok, "urgent write to read-only path must report failure");
    drop(w2);
}

#[test]
fn attack_urgent_write_open_failure_reports_false() {
    let dir = tempfile::tempdir().unwrap();
    let dir_path = dir.path().join("not_a_file");
    fs::create_dir_all(&dir_path).unwrap();
    let w = BoundedWriter::with_max_bytes(dir_path, 0, 1).unwrap();
    assert!(
        !w.write_urgent_line("{\"event_type\":\"cuda_error\"}"),
        "urgent write onto a directory must report failure"
    );
}

#[test]
fn attack_urgent_write_concurrent_threads_closed_channel_valid_json() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let w = Arc::new(BoundedWriter::with_max_bytes(path.clone(), 0, 1).unwrap());
    let mut handles = Vec::new();
    for t in 0..4 {
        let w = Arc::clone(&w);
        handles.push(std::thread::spawn(move || {
            for i in 0..25 {
                let line = format!("{{\"event_type\":\"cuda_error\",\"t\":{t},\"i\":{i}}}");
                assert!(w.write_urgent_line(&line), "urgent write failed t={t} i={i}");
            }
        }));
    }
    let w_async = Arc::clone(&w);
    let async_h = std::thread::spawn(move || {
        for i in 0..100 {
            let _ = w_async.send_line(format!("{{\"async\":{i}}}"));
        }
    });
    for h in handles {
        h.join().unwrap();
    }
    async_h.join().unwrap();
    // Urgent writes must still work after the async writer is shut down.
    w.flush_and_shutdown();
    assert!(w.write_urgent_line("{\"event_type\":\"cuda_error\",\"after_shutdown\":true}"));
    let text = fs::read_to_string(&path).unwrap();
    let mut urgent = 0usize;
    let mut after_shutdown = false;
    for line in text.lines() {
        let v: Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("corrupt line {e}: {line}"));
        if v["event_type"] == "cuda_error" {
            if v.get("after_shutdown").is_some() {
                after_shutdown = true;
            } else {
                urgent += 1;
            }
        }
    }
    assert_eq!(urgent, 100, "urgent lines lost/interleaved");
    assert!(after_shutdown);
}

#[test]
fn attack_fatal_sanitizer_fallback_never_drops_record() {
    let _guard = crate::cuda::cuda_trace_test_lock();
    crate::cuda::reset_cuda_trace_for_test();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fatal.jsonl");
    let sink = DiagnosticsSink::new(DiagnosticsConfig {
        mode: DiagnosticsMode::Summary,
        file: Some(path.clone()),
        max_mib: 4,
        keep_files: 2,
        slow_ms: 1000,
        sanitize: true,
    })
    .unwrap()
    .expect("summary sink");
    let mut rec = crate::cuda::build_cuda_error_record(700, "gemm launch");
    rec.model_name = "C:\\Users\\secret\\sk-model.gguf".to_string();
    rec.endpoint = "http://10.0.0.1:8080".to_string();
    rec.launch_ring_len = 99;
    assert!(
        sink.record_cuda_error(rec),
        "fatal record must be written even when strict sanitizer rejects raw fields"
    );
    let text = fs::read_to_string(&path).unwrap();
    let line = text
        .lines()
        .find(|l| l.contains("\"event_type\":\"cuda_error\""))
        .expect("fatal line present");
    let v: Value = serde_json::from_str(line).unwrap();
    assert_eq!(v["error_code"], 700);
    assert_eq!(v["model_name"], "redacted");
    assert_eq!(v["endpoint"], "openai_chat");
    assert_eq!(v["launch_ring_len"], 0);
    assert!(!line.contains("secret"), "sensitive data leaked: {line}");
    sink.flush_and_shutdown();
}
