//! Offline JSONL export rewriter.
//!
//! Every input line must parse as well as carry `schema_version: 1`
//! and a known `event_type` with all allowlisted fields at the right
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
    "disk_pending_jobs",
    "disk_pending_bytes",
];

/// Issue #30 fields present only in records written after the
/// threading change. `validate_shape` / `build_clean_record` accept
/// their absence (v1 records) but type-check them when present.
const REQUEST_SUMMARY_OPTIONAL: &[&str] = &[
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
    "kv_collapse",
    "disk_pending_jobs",
    "disk_pending_bytes",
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

/// Optional (Issue #30) `u64` field: absent is OK, present must be `u64`.
fn has_u64_if_present(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).is_none_or(|value| value.as_u64().is_some())
}

/// Optional (Issue #30) finite `f64` field: absent is OK, present must be finite.
fn has_f64_if_present(obj: &Map<String, Value>, key: &str) -> bool {
    obj.get(key).is_none_or(|value| value.as_f64().is_some_and(|v| v.is_finite()))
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
                && has_u64_if_present(obj, "restore_pages_resident")
                && has_u64_if_present(obj, "restore_pages_ram")
                && has_u64_if_present(obj, "restore_pages_disk")
                && has_u64_if_present(obj, "restore_pages_pending_disk")
                && has_u64_if_present(obj, "restore_pages_deferred")
                && has_u64_if_present(obj, "restore_pages_dead")
                && has_u64_if_present(obj, "restore_bytes_spilled")
                && has_u64_if_present(obj, "restore_pages_attempted")
                && has_f64_if_present(obj, "restore_scan_ms")
                && has_f64_if_present(obj, "restore_snap_resolve_ms")
                && has_f64_if_present(obj, "restore_alloc_ms")
                && has_f64_if_present(obj, "restore_ram_ms")
                && has_f64_if_present(obj, "restore_disk_ms")
                && has_f64_if_present(obj, "restore_h2d_ms")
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
                && has_bool(obj, "kv_collapse")
                && has_u64(obj, "disk_pending_jobs")
                && has_u64(obj, "disk_pending_bytes")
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
        }
        "restore_anomaly" => {
            sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or(""))
                && sanitize::is_valid_restore_tier(string_field(obj, "restore_tier").unwrap_or(""))
                && sanitize::is_valid_restore_reason(
                    string_field(obj, "restore_reason").unwrap_or(""),
                )
        }
        "disk_prune" => sanitize::is_valid_prune_reason(string_field(obj, "reason").unwrap_or("")),
        "window_summary" => sanitize::is_valid_run_id(string_field(obj, "run_id").unwrap_or("")),
        _ => false,
    }
}

fn is_anomaly(obj: &Map<String, Value>, event_type: &str) -> bool {
    match event_type {
        "restore_anomaly" => true,
        "request_summary" => {
            obj.get("restore_retries")
                .and_then(Value::as_u64)
                .is_some_and(|retries| retries > 0)
                || string_field(obj, "restore_reason").is_some_and(is_kv_collapse_reason)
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
        let Some(value) = obj.get(*key) else {
            // Issue #30 fields may be absent in pre-change v1 records.
            if REQUEST_SUMMARY_OPTIONAL.contains(key) {
                continue;
            }
            return None;
        };
        let clean_value = if sanitize {
            match (*key, value) {
                ("req_alias", Value::String(raw)) => Value::String(aliases.request_alias(raw)),
                ("prefix_1k_alias", Value::String(raw)) => Value::String(aliases.prefix_alias(raw)),
                ("block_alias", Value::String(raw)) => Value::String(aliases.block_alias(raw)),
                _ => value.clone(),
            }
        } else {
            value.clone()
        };
        clean.insert((*key).to_owned(), clean_value);
    }
    if sanitize {
        for value in clean.values() {
            if let Value::String(text) = value {
                if looks_sensitive(text) {
                    return None;
                }
            }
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
