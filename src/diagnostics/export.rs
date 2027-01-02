//! Offline JSONL export rewriter.
//!
//! Every input line must parse as well as carry the current
//! `schema_version` (v2) and a known `event_type` with all allowlisted fields at the right
//! JSON types. Anything else is omitted. Non-allowlisted top-level
//! fields are stripped (and counted) from written records only.
//! With `sanitize`, enum/alias values are validated and raw
//! identifiers are rewritten through a fresh salted `AliasTable`,
//! preserving join consistency; with `sanitize == false` allowlisted
//! values are preserved verbatim (unknown fields are still stripped).
//! `ExportReport.lines_read == records_written + lines_omitted`.

use super::current_ts_unix_ms;
use super::sanitize::{self, is_kv_collapse_reason, looks_sensitive, AliasTable};
use serde_json::{Map, Value};
use std::fs::File;
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportOptions {
    pub input: PathBuf,
    pub output: PathBuf,
    pub sanitize: bool,
    pub last_secs: Option<u64>,
    pub anomalies_only: bool,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ExportReport {
    pub lines_read: u64,
    pub records_written: u64,
    pub lines_omitted: u64,
    pub fields_stripped: u64,
}

const REQUEST_SUMMARY: &[&str] = &[
    "schema_version",
    "event_type",
    "ts_unix_ms",
    "run_id",
    "req_alias",
    "prefix_1k_alias",
    "endpoint",
    "stream",
    "outcome",
    "prompt_tokens",
    "cached_tokens",
    "uncached_tokens",
    "completion_tokens",
    "queue_wait_ms",
    "prep_ms",
    "restore_ms",
    "prefill_ms",
    "decode_ms",
    "total_ms",
    "ttft_ms",
    "decode_tps",
    "wall_output_tps",
    "spec_proposed",
    "spec_accepted",
    "spec_steps",
    "restore_tier",
    "restore_initial_structural_tokens",
    "restore_effective_tokens",
    "restore_retries",
    "restore_reason",
    "restore_missing_page_idx",
    "restore_first_unmatched_page_idx",
    "restore_first_unmatched_token_pos",
    "restore_deepest_matching_page_idx",
    "restore_structural_stop_reason",
    "restore_deepest_usable_page_idx",
    "restore_deepest_usable_tokens",
    "restore_eviction_id",
    // Issue #30 per-tier / subphase restore fields.
    "restore_pages_resident",
    "restore_pages_ram",
    "restore_pages_disk",
    "restore_pages_pending_disk",
    "restore_pages_deferred",
    "restore_pages_dead",
    "restore_bytes_spilled",
    "restore_pages_attempted",
    "restore_scan_ms",
    "restore_snap_resolve_ms",
    "restore_alloc_ms",
    "restore_ram_ms",
    "restore_disk_ms",
    "restore_h2d_ms",
    "restore_ack_reconcile_ms",
    "restore_ack_reconcile_count",
    "restore_free_pages_before",
    "restore_free_pages_after",
    "restore_destination_pages_requested",
    "restore_bulk_reserve_ok",
    "restore_bulk_reserve_ms",
    "restore_bulk_reserved_pages",
    "restore_lazy_alloc_pages",
    "restore_lazy_alloc_ms",
    "restore_evict_select_ms",
    "restore_evict_select_count",
    "restore_pages_freed",
    "restore_pages_spilled",
    "restore_d2h_ms",
    "restore_backpressure_ms",
    "restore_peak_pending_jobs",
    "restore_peak_pending_bytes",
    "restore_first_failed_page_idx",
    "restore_first_failed_page_planned_tier",
    "restore_first_failed_page_current_tier",
    "restore_first_failed_page_eviction_id",
    "disk_pending_jobs",
    "disk_pending_bytes",
];

const RESTORE_ANOMALY: &[&str] = &[
    "schema_version",
    "event_type",
    "ts_unix_ms",
    "run_id",
    "req_alias",
    "prefix_1k_alias",
    "restore_tier",
    "restore_initial_structural_tokens",
    "restore_effective_tokens",
    "restore_retries",
    "restore_reason",
    "restore_missing_page_idx",
    "restore_first_unmatched_page_idx",
    "restore_first_unmatched_token_pos",
    "restore_deepest_matching_page_idx",
    "restore_structural_stop_reason",
    "restore_deepest_usable_page_idx",
    "restore_deepest_usable_tokens",
    "restore_eviction_id",
    "kv_collapse",
    "disk_pending_jobs",
    "disk_pending_bytes",
];

const CUDA_TRACE_FIELDS: &[&str] = &[
    "seq",
    "request_id",
    "phase",
    "operation",
    "kind",
    "grid_x",
    "grid_y",
    "grid_z",
    "block_x",
    "block_y",
    "block_z",
    "smem_bytes",
    "stream_id",
    "m",
    "m_pad",
    "rows",
    "cols",
    "kv_len",
];

const CUDA_ERROR: &[&str] = &[
    "schema_version",
    "event_type",
    "ts_unix_ms",
    "run_id",
    "request_id",
    "correlation_id",
    "endpoint",
    "phase",
    "operation",
    "op_sequence",
    "error_code",
    "error_name",
    "error_string",
    "cuda_launch_blocking",
    "sticky_error_hint",
    "model_fingerprint",
    "model_name",
    "backend_profile",
    "max_ctx",
    "max_slots",
    "max_batch",
    "draft_slots",
    "swa_type",
    "vision_mode",
    "snapshot_cache_mib",
    "lora_enabled",
    "diagnostics_mode",
    "gpu_name",
    "driver_version",
    "cuda_runtime_version",
    "build_info",
    "vram_free_mib",
    "vram_used_mib",
    "vram_total_mib",
    "kv_pool_pages_used",
    "kv_pool_pages_total",
    "active_slots",
    "trace_enabled",
    "launch_ring_len",
    "launch_ring",
];

const DISK_PRUNE: &[&str] = &[
    "schema_version",
    "event_type",
    "ts_unix_ms",
    "page_idx",
    "block_alias",
    "reason",
    "had_durable_copy",
    "descendants_removed",
    "hit_turn_ckpt",
    "disk_pending_jobs",
    "disk_pending_bytes",
];

const WINDOW_SUMMARY: &[&str] = &[
    "schema_version",
    "event_type",
    "ts_unix_ms",
    "run_id",
    "window_start_ms",
    "window_end_ms",
    "requests",
    "errors",
    "prompt_tokens",
    "completion_tokens",
    "mean_total_ms",
    "p95_total_ms",
    "mean_decode_tps",
    "slow_requests",
    "restore_retries_total",
    "disk_pending_jobs",
    "disk_pending_bytes",
];

fn allowlist(event_type: &str) -> Option<&'static [&'static str]> {
    match event_type {
        "request_summary" => Some(REQUEST_SUMMARY),
        "restore_anomaly" => Some(RESTORE_ANOMALY),
        "cuda_error" => Some(CUDA_ERROR),
        "disk_prune" => Some(DISK_PRUNE),
        "window_summary" => Some(WINDOW_SUMMARY),
        _ => None,
    }
}

fn has_u64(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_u64).is_some()
}

fn has_string(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_str).is_some()
}

fn has_bool(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_bool).is_some()
}

fn has_f64(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key)
        .and_then(Value::as_f64)
        .is_some_and(|value| value.is_finite())
}

fn has_opt_u64(obj: &Map<String, Value>, key: &str) -> bool {
    match obj.get(key) {
        Some(Value::Null) => true,
        Some(value) => value.as_u64().is_some(),
        None => false,
    }
}

fn has_opt_string(obj: &Map<String, Value>, key: &str) -> bool {
    match obj.get(key) {
        Some(Value::Null) => true,
        Some(value) => value.as_str().is_some(),
        None => false,
    }
}

fn has_opt_f64(obj: &Map<String, Value>, key: &str) -> bool {
    match obj.get(key) {
        Some(Value::Null) => true,
        Some(value) => value.as_f64().is_some_and(|v| v.is_finite()),
        None => false,
    }
}

fn has_i64(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).and_then(Value::as_i64).is_some()
}

fn has_cuda_trace_array(obj: &Map<String, Value>, key: &str, declared_len: u64) -> bool {
    let Some(items) = obj.get(key).and_then(Value::as_array) else {
        return false;
    };
    if items.len() as u64 != declared_len || items.len() > 64 {
        return false;
    }
    items.iter().all(|item| {
        let Some(entry) = item.as_object() else {
            return false;
        };
        entry.len() == CUDA_TRACE_FIELDS.len()
            && CUDA_TRACE_FIELDS.iter().all(|field| entry.contains_key(*field))
            && has_u64(entry, "seq")
            && has_u64(entry, "request_id")
            && has_string(entry, "phase")
            && has_string(entry, "operation")
            && has_string(entry, "kind")
            && [
                "grid_x", "grid_y", "grid_z", "block_x", "block_y", "block_z",
                "smem_bytes", "stream_id", "m", "m_pad", "rows", "cols", "kv_len",
            ]
            .iter()
            .all(|field| has_u64(entry, field))
    })
}

fn validate_shape(obj: &Map<String, Value>, event_type: &str) -> bool {
    if !has_u64(obj, "ts_unix_ms") {
        return false;
    }
    match event_type {
        "request_summary" => {
            has_string(obj, "run_id")
                && has_string(obj, "req_alias")
                && has_opt_string(obj, "prefix_1k_alias")
                && has_string(obj, "endpoint")
                && has_bool(obj, "stream")
                && has_string(obj, "outcome")
                && has_u64(obj, "prompt_tokens")
                && has_u64(obj, "cached_tokens")
                && has_u64(obj, "uncached_tokens")
                && has_u64(obj, "completion_tokens")
                && has_u64(obj, "queue_wait_ms")
                && has_u64(obj, "prep_ms")
                && has_u64(obj, "restore_ms")
                && has_u64(obj, "prefill_ms")
                && has_u64(obj, "decode_ms")
                && has_u64(obj, "total_ms")
                && has_opt_f64(obj, "ttft_ms")
                && has_f64(obj, "decode_tps")
                && has_f64(obj, "wall_output_tps")
                && has_u64(obj, "spec_proposed")
                && has_u64(obj, "spec_accepted")
                && has_u64(obj, "spec_steps")
                && has_string(obj, "restore_tier")
                && has_u64(obj, "restore_initial_structural_tokens")
                && has_u64(obj, "restore_effective_tokens")
                && has_u64(obj, "restore_retries")
                && has_string(obj, "restore_reason")
                && has_opt_u64(obj, "restore_missing_page_idx")
                && has_opt_u64(obj, "restore_first_unmatched_page_idx")
                && has_opt_u64(obj, "restore_first_unmatched_token_pos")
                && has_opt_u64(obj, "restore_deepest_matching_page_idx")
                && has_opt_string(obj, "restore_structural_stop_reason")
                && has_opt_u64(obj, "restore_deepest_usable_page_idx")
                && has_u64(obj, "restore_deepest_usable_tokens")
                && has_opt_u64(obj, "restore_eviction_id")
                && has_u64(obj, "restore_pages_resident")
                && has_u64(obj, "restore_pages_ram")
                && has_u64(obj, "restore_pages_disk")
                && has_u64(obj, "restore_pages_pending_disk")
                && has_u64(obj, "restore_pages_deferred")
                && has_u64(obj, "restore_pages_dead")
                && has_u64(obj, "restore_bytes_spilled")
                && has_u64(obj, "restore_pages_attempted")
                && has_f64(obj, "restore_scan_ms")
                && has_f64(obj, "restore_snap_resolve_ms")
                && has_f64(obj, "restore_alloc_ms")
                && has_f64(obj, "restore_ram_ms")
                && has_f64(obj, "restore_disk_ms")
                && has_f64(obj, "restore_h2d_ms")
                && has_f64(obj, "restore_ack_reconcile_ms")
                && has_u64(obj, "restore_ack_reconcile_count")
                && has_u64(obj, "restore_free_pages_before")
                && has_u64(obj, "restore_free_pages_after")
                && has_u64(obj, "restore_destination_pages_requested")
                && has_bool(obj, "restore_bulk_reserve_ok")
                && has_f64(obj, "restore_bulk_reserve_ms")
                && has_u64(obj, "restore_bulk_reserved_pages")
                && has_u64(obj, "restore_lazy_alloc_pages")
                && has_f64(obj, "restore_lazy_alloc_ms")
                && has_f64(obj, "restore_evict_select_ms")
                && has_u64(obj, "restore_evict_select_count")
                && has_u64(obj, "restore_pages_freed")
                && has_u64(obj, "restore_pages_spilled")
                && has_f64(obj, "restore_d2h_ms")
                && has_f64(obj, "restore_backpressure_ms")
                && has_u64(obj, "restore_peak_pending_jobs")
                && has_u64(obj, "restore_peak_pending_bytes")
                && has_opt_u64(obj, "restore_first_failed_page_idx")
                && has_string(obj, "restore_first_failed_page_planned_tier")
                && has_string(obj, "restore_first_failed_page_current_tier")
                && has_opt_u64(obj, "restore_first_failed_page_eviction_id")
                && has_u64(obj, "disk_pending_jobs")
                && has_u64(obj, "disk_pending_bytes")
        }
        "restore_anomaly" => {
            has_string(obj, "run_id")
                && has_string(obj, "req_alias")
                && has_opt_string(obj, "prefix_1k_alias")
                && has_string(obj, "restore_tier")
                && has_u64(obj, "restore_initial_structural_tokens")
                && has_u64(obj, "restore_effective_tokens")
                && has_u64(obj, "restore_retries")
                && has_string(obj, "restore_reason")
                && has_opt_u64(obj, "restore_missing_page_idx")
                && has_opt_u64(obj, "restore_first_unmatched_page_idx")
                && has_opt_u64(obj, "restore_first_unmatched_token_pos")
                && has_opt_u64(obj, "restore_deepest_matching_page_idx")
                && has_opt_string(obj, "restore_structural_stop_reason")
                && has_opt_u64(obj, "restore_deepest_usable_page_idx")
                && has_u64(obj, "restore_deepest_usable_tokens")
                && has_opt_u64(obj, "restore_eviction_id")
                && has_bool(obj, "kv_collapse")
                && has_u64(obj, "disk_pending_jobs")
                && has_u64(obj, "disk_pending_bytes")
        }
        "cuda_error" => {
            has_string(obj, "run_id")
                && has_u64(obj, "request_id")
                && has_string(obj, "correlation_id")
                && has_string(obj, "endpoint")
                && has_string(obj, "phase")
                && has_string(obj, "operation")
                && has_u64(obj, "op_sequence")
                && has_i64(obj, "error_code")
                && has_string(obj, "error_name")
                && has_string(obj, "error_string")
                && has_bool(obj, "cuda_launch_blocking")
                && has_string(obj, "sticky_error_hint")
                && has_string(obj, "model_fingerprint")
                && has_string(obj, "model_name")
                && has_string(obj, "backend_profile")
                && has_u64(obj, "max_ctx")
                && has_u64(obj, "max_slots")
                && has_u64(obj, "max_batch")
                && has_u64(obj, "draft_slots")
                && has_string(obj, "swa_type")
                && has_string(obj, "vision_mode")
                && has_u64(obj, "snapshot_cache_mib")
                && has_bool(obj, "lora_enabled")
                && has_string(obj, "diagnostics_mode")
                && has_string(obj, "gpu_name")
                && has_string(obj, "driver_version")
                && has_string(obj, "cuda_runtime_version")
                && has_string(obj, "build_info")
                && has_u64(obj, "vram_free_mib")
                && has_u64(obj, "vram_used_mib")
                && has_u64(obj, "vram_total_mib")
                && has_u64(obj, "kv_pool_pages_used")
                && has_u64(obj, "kv_pool_pages_total")
                && has_u64(obj, "active_slots")
                && has_bool(obj, "trace_enabled")
                && has_u64(obj, "launch_ring_len")
                && has_cuda_trace_array(obj, "launch_ring", obj["launch_ring_len"].as_u64().unwrap_or(u64::MAX))
        }
        "disk_prune" => {
            has_u64(obj, "page_idx")
                && has_string(obj, "block_alias")
                && has_string(obj, "reason")
                && has_bool(obj, "had_durable_copy")
                && has_u64(obj, "descendants_removed")
                && has_bool(obj, "hit_turn_ckpt")
                && has_u64(obj, "disk_pending_jobs")
                && has_u64(obj, "disk_pending_bytes")
        }
        "window_summary" => {
            has_string(obj, "run_id")
                && has_u64(obj, "window_start_ms")
                && has_u64(obj, "window_end_ms")
                && has_u64(obj, "requests")
                && has_u64(obj, "errors")
                && has_u64(obj, "prompt_tokens")
                && has_u64(obj, "completion_tokens")
                && has_f64(obj, "mean_total_ms")
                && has_f64(obj, "p95_total_ms")
                && has_f64(obj, "mean_decode_tps")
                && has_u64(obj, "slow_requests")
                && has_u64(obj, "restore_retries_total")
                && has_u64(obj, "disk_pending_jobs")
                && has_u64(obj, "disk_pending_bytes")
        }
        _ => false,
    }
}

fn string_field<'a>(obj: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    obj.get(key).and_then(Value::as_str)
}

/// Enum / run-id validation under `sanitize`. Aliases are excluded
/// here: raw identifiers are rewritten by `build_clean_record`.
fn validate_sanitized(obj: &Map<String, Value>, event_type: &str) -> bool {
    match event_type {
        "request_summary" => {
            sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or(""))
                && sanitize::is_valid_endpoint(string_field(obj, "endpoint").unwrap_or(""))
                && sanitize::is_valid_outcome(string_field(obj, "outcome").unwrap_or(""))
                && sanitize::is_valid_restore_tier(string_field(obj, "restore_tier").unwrap_or(""))
                && sanitize::is_valid_restore_reason(
                    string_field(obj, "restore_reason").unwrap_or(""),
                )
                && obj
                    .get("restore_structural_stop_reason")
                    .and_then(Value::as_str)
                    .is_none_or(sanitize::is_valid_structural_stop_reason)
        }
        "restore_anomaly" => {
            sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or(""))
                && sanitize::is_valid_restore_tier(string_field(obj, "restore_tier").unwrap_or(""))
                && sanitize::is_valid_restore_reason(
                    string_field(obj, "restore_reason").unwrap_or(""),
                )
                && obj
                    .get("restore_structural_stop_reason")
                    .and_then(Value::as_str)
                    .is_none_or(sanitize::is_valid_structural_stop_reason)
        }
        "cuda_error" => {
            sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or(""))
                && sanitize::is_valid_endpoint(string_field(obj, "endpoint").unwrap_or(""))
                && sanitize::CUDA_PHASES.contains(&string_field(obj, "phase").unwrap_or(""))
                && sanitize::CUDA_BACKENDS.contains(&string_field(obj, "backend_profile").unwrap_or(""))
                && sanitize::CUDA_SWA_TYPES.contains(&string_field(obj, "swa_type").unwrap_or(""))
                && sanitize::CUDA_VISION_MODES.contains(&string_field(obj, "vision_mode").unwrap_or(""))
                && sanitize::CUDA_DIAG_MODES.contains(&string_field(obj, "diagnostics_mode").unwrap_or(""))
                && [
                    "correlation_id", "operation", "error_name", "error_string",
                    "model_fingerprint", "model_name", "gpu_name", "driver_version",
                    "cuda_runtime_version", "build_info",
                ]
                .iter()
                .all(|key| sanitize::is_safe_cuda_label(string_field(obj, key).unwrap_or("")))
                && string_field(obj, "sticky_error_hint") == Some(sanitize::CUDA_STICKY_HINT)
                && obj
                    .get("launch_ring")
                    .and_then(Value::as_array)
                    .is_some_and(|items| {
                        items.iter().all(|item| {
                            let Some(entry) = item.as_object() else { return false };
                            sanitize::CUDA_PHASES.contains(&string_field(entry, "phase").unwrap_or(""))
                                && sanitize::CUDA_OP_KINDS.contains(&string_field(entry, "kind").unwrap_or(""))
                                && sanitize::is_safe_cuda_label(string_field(entry, "operation").unwrap_or(""))
                        })
                    })
        }
        "disk_prune" => sanitize::is_valid_prune_reason(string_field(obj, "reason").unwrap_or("")),
        "window_summary" => sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or("")),
        _ => false,
    }
}

fn is_anomaly(obj: &Map<String, Value>, event_type: &str) -> bool {
    match event_type {
        "restore_anomaly" | "cuda_error" => true,
        "request_summary" => {
            obj.get("restore_retries")
                .and_then(Value::as_u64)
                .is_some_and(|retries| retries > 0)
                || string_field(obj, "restore_reason").is_some_and(is_kv_collapse_reason)
                || string_field(obj, "restore_reason") == Some("ok_after_fallback")
                || string_field(obj, "outcome") == Some("error")
                || match obj.get("restore_missing_page_idx") {
                    Some(Value::Null) | None => false,
                    Some(_) => true,
                }
        }
        _ => false,
    }
}

fn build_clean_record(
    obj: &Map<String, Value>,
    allow: &[&str],
    sanitize: bool,
    aliases: &mut AliasTable,
) -> Option<(Map<String, Value>, u64)> {
    if sanitize
        && !validate_sanitized(
            obj,
            obj.get("event_type").and_then(Value::as_str).unwrap_or(""),
        )
    {
        return None;
    }
    let stripped = obj
        .keys()
        .filter(|key| !allow.contains(&key.as_str()))
        .count() as u64;
    let mut clean = Map::new();
    for key in allow {
        let value = obj.get(*key)?;
        let clean_value = if sanitize {
            match (*key, value) {
                ("req_alias", Value::String(raw)) => Value::String(aliases.request_alias(raw)),
                ("prefix_1k_alias", Value::String(raw)) => Value::String(aliases.prefix_alias(raw)),
                ("block_alias", Value::String(raw)) => Value::String(aliases.block_alias(raw)),
                ("launch_ring", Value::Array(items)) => {
                    let mut cleaned = Vec::with_capacity(items.len());
                    for item in items {
                        let entry = item.as_object()?;
                        let mut out = Map::new();
                        for field in CUDA_TRACE_FIELDS {
                            out.insert((*field).to_owned(), entry.get(*field)?.clone());
                        }
                        cleaned.push(Value::Object(out));
                    }
                    Value::Array(cleaned)
                }
                _ => value.clone(),
            }
        } else {
            value.clone()
        };
        clean.insert((*key).to_owned(), clean_value);
    }
    if sanitize {
        fn check_value(value: &Value) -> bool {
            match value {
                Value::String(text) => !looks_sensitive(text),
                Value::Array(items) => items.iter().all(check_value),
                Value::Object(map) => map.values().all(check_value),
                _ => true,
            }
        }
        if !clean.values().all(check_value) {
            return None;
        }
    }
    Some((clean, stripped))
}

pub fn export_jsonl(opts: &ExportOptions) -> io::Result<ExportReport> {
    if opts.input == opts.output {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "diagnostics export input and output must differ",
        ));
    }
    let input_file = File::open(&opts.input)?;
    if let Some(parent) = opts.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let mut output_file = File::create(&opts.output)?;
    let cutoff_ms = opts
        .last_secs
        .map(|secs| current_ts_unix_ms().saturating_sub(secs.saturating_mul(1000)));
    let mut report = ExportReport::default();
    let mut aliases = AliasTable::new();
    for line in BufReader::new(input_file).lines() {
        report.lines_read += 1;
        let Ok(line) = line else {
            report.lines_omitted += 1;
            continue;
        };
        if line.trim().is_empty() {
            report.lines_omitted += 1;
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            report.lines_omitted += 1;
            continue;
        };
        let Some(obj) = value.as_object() else {
            report.lines_omitted += 1;
            continue;
        };
        let Some(event_type) = obj.get("event_type").and_then(Value::as_str) else {
            report.lines_omitted += 1;
            continue;
        };
        let Some(allow) = allowlist(event_type) else {
            report.lines_omitted += 1;
            continue;
        };
        if obj.get("schema_version").and_then(Value::as_u64) != Some(super::SCHEMA_VERSION as u64) {
            report.lines_omitted += 1;
            continue;
        }
        if !validate_shape(obj, event_type) {
            report.lines_omitted += 1;
            continue;
        }
        // validate_shape guaranteed this field.
        let ts_unix_ms = obj.get("ts_unix_ms").and_then(Value::as_u64).unwrap_or(0);
        if cutoff_ms.is_some_and(|cutoff| ts_unix_ms < cutoff) {
            report.lines_omitted += 1;
            continue;
        }
        if opts.anomalies_only && !is_anomaly(obj, event_type) {
            report.lines_omitted += 1;
            continue;
        }
        let Some((clean, stripped)) = build_clean_record(obj, allow, opts.sanitize, &mut aliases)
        else {
            report.lines_omitted += 1;
            continue;
        };
        writeln!(output_file, "{}", Value::Object(clean))?;
        report.records_written += 1;
        report.fields_stripped += stripped;
    }
    output_file.flush()?;
    Ok(report)
}
