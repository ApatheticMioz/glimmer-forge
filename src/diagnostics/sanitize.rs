//! Strict allowlist sanitizer and run-local opaque aliases.
//!
//! Live capture and offline export share the validators here. No raw
//! request ID, block hash, prompt, token, output, tool argument, API
//! key, Bearer header, file path, IP address, or external error string
//! is ever emitted: enum-like fields must come from the allowlists
//! below, identifiers must be opaque aliases, and numeric fields must
//! be finite. A record that fails validation is dropped, not patched
//! into a plausible-looking value.

use super::{
    CudaErrorRecord, CudaTraceEntry, DiskPruneRecord, RequestSummaryRecord, RestoreAnomalyRecord,
    WindowSummaryRecord, SCHEMA_VERSION,
};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Allowlisted `endpoint` values.
pub const ENDPOINTS: &[&str] = &["openai_chat", "anthropic_messages"];
/// Allowlisted `outcome` values.
pub const OUTCOMES: &[&str] = &["stop", "length", "tool_calls", "cancelled", "error"];
/// Allowlisted `restore_tier` values.
pub const RESTORE_TIERS: &[&str] = &[
    "none", "cold", "vram", "resident", "ram", "disk", "snap", "radix",
];
/// Allowlisted `restore_reason` values.
pub const RESTORE_REASONS: &[&str] = &[
    "none",
    "ok",
    "ok_after_fallback",
    "cold",
    "no_snap_match",
    "snap_missing",
    "snap_missing_dependency",
    "transient",
    "spilled_page_missing",
    "partial_missing",
    "snap_length_mismatch",
    "hit",
    "miss",
    "partial",
    "missing_page",
    "kv_collapse",
    "collapsed",
    "retry",
    "corrupt",
    "timeout",
    "error",
    "evicted",
];
/// Allowlisted disk-prune `reason` values.
pub const PRUNE_REASONS: &[&str] = &[
    "lru",
    "capacity",
    "orphan",
    "corrupt",
    "shutdown",
    "manual",
    "missing_page",
    "evicted",
    "error",
    "disk_dropped",
    "disk_evicted",
    "spilled",
    "no_disk_tier",
    "disk_unrecoverable",
    "deferred_cap_full",
];

pub fn is_valid_endpoint(value: &str) -> bool {
    ENDPOINTS.contains(&value)
}

pub fn is_valid_outcome(value: &str) -> bool {
    OUTCOMES.contains(&value)
}

pub fn is_valid_restore_tier(value: &str) -> bool {
    RESTORE_TIERS.contains(&value)
}

pub fn is_valid_restore_reason(value: &str) -> bool {
    RESTORE_REASONS.contains(&value)
}

pub fn is_valid_prune_reason(value: &str) -> bool {
    PRUNE_REASONS.contains(&value)
}

/// Allowlisted structural-walk stop reasons (matches `RestoreFailure`).
pub const STRUCTURAL_STOP_REASONS: &[&str] = &[
    "never_cached",
    "evicted_cap",
    "evicted_low_space",
    "corrupt",
    "in_flight",
    "invalid_closure",
];

pub fn is_valid_structural_stop_reason(value: &str) -> bool {
    STRUCTURAL_STOP_REASONS.contains(&value)
}

pub const CUDA_PHASES: &[&str] = &[
    "unknown", "idle", "load", "restore", "prefill", "decode", "draft", "vision", "selftest",
];
pub const CUDA_OP_KINDS: &[&str] =
    &["launch", "check", "sync", "copy", "alloc", "graph", "other"];
pub const CUDA_BACKENDS: &[&str] = &["profile1_q4tc", "profile2_mixed_iq", "unknown"];
pub const CUDA_SWA_TYPES: &[&str] = &["q8_0", "q4_1", "unknown"];
pub const CUDA_VISION_MODES: &[&str] = &["auto", "parked", "resident", "off", "unknown"];
pub const CUDA_DIAG_MODES: &[&str] = &["off", "summary", "trace"];
pub const CUDA_STICKY_HINT: &str =
    "sticky CUDA errors may be reported at the next checked launch; check the launch ring tail";

pub fn is_safe_cuda_label(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 160
        && value.bytes().all(|b| b.is_ascii_graphic() || b == b' ')
        && !looks_sensitive(value)
}

#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
fn is_safe_cuda_id(value: &str) -> bool {
    is_valid_run_id(value) || is_valid_req_alias(value)
}

#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
fn validate_cuda_trace_entry(entry: &CudaTraceEntry) -> bool {
    CUDA_PHASES.contains(&entry.phase.as_str())
        && CUDA_OP_KINDS.contains(&entry.kind.as_str())
        && is_safe_cuda_label(&entry.operation)
}

/// Fatal-path sanitizer: never drops the record. If strict validation fails,
/// sensitive/unknown fields are replaced with explicit safe placeholders while
/// preserving the structured fatal event (code, phase, counters) so a GPU fatal
/// record is always written.
#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
pub fn sanitize_cuda_error_or_fallback(record: &mut CudaErrorRecord) {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "cuda_error";
    if sanitize_cuda_error(record) {
        return;
    }
    if !is_valid_run_id(&record.run_id) {
        record.run_id = "unknown".to_string();
    }
    if !is_safe_cuda_id(&record.correlation_id) {
        record.correlation_id = "req_000000".to_string();
    }
    if !is_valid_endpoint(&record.endpoint) {
        record.endpoint = "openai_chat".to_string();
    }
    if !CUDA_PHASES.contains(&record.phase.as_str()) {
        record.phase = "unknown".to_string();
    }
    if !CUDA_BACKENDS.contains(&record.backend_profile.as_str()) {
        record.backend_profile = "unknown".to_string();
    }
    if !CUDA_SWA_TYPES.contains(&record.swa_type.as_str()) {
        record.swa_type = "unknown".to_string();
    }
    if !CUDA_VISION_MODES.contains(&record.vision_mode.as_str()) {
        record.vision_mode = "unknown".to_string();
    }
    if !CUDA_DIAG_MODES.contains(&record.diagnostics_mode.as_str()) {
        record.diagnostics_mode = "off".to_string();
    }
    let redact = |s: &mut String| {
        if !is_safe_cuda_label(s) {
            *s = "redacted".to_string();
        }
    };
    redact(&mut record.operation);
    redact(&mut record.error_name);
    redact(&mut record.error_string);
    redact(&mut record.model_fingerprint);
    redact(&mut record.model_name);
    redact(&mut record.gpu_name);
    redact(&mut record.driver_version);
    redact(&mut record.cuda_runtime_version);
    redact(&mut record.build_info);
    record.sticky_error_hint = CUDA_STICKY_HINT.to_string();
    if record.error_code < 0 {
        record.error_code = 0;
    }
    record
        .launch_ring
        .retain(validate_cuda_trace_entry);
    record.launch_ring.truncate(64);
    record.launch_ring_len = record.launch_ring.len() as u64;
    // Best-effort final validation; placeholders above satisfy every rule.
    let _ = sanitize_cuda_error(record);
}

#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
pub fn sanitize_cuda_error(record: &mut CudaErrorRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "cuda_error";
    is_valid_run_id(&record.run_id)
        && is_safe_cuda_id(&record.correlation_id)
        && is_valid_endpoint(&record.endpoint)
        && CUDA_PHASES.contains(&record.phase.as_str())
        && CUDA_BACKENDS.contains(&record.backend_profile.as_str())
        && CUDA_SWA_TYPES.contains(&record.swa_type.as_str())
        && CUDA_VISION_MODES.contains(&record.vision_mode.as_str())
        && CUDA_DIAG_MODES.contains(&record.diagnostics_mode.as_str())
        && is_safe_cuda_label(&record.operation)
        && is_safe_cuda_label(&record.error_name)
        && is_safe_cuda_label(&record.error_string)
        && is_safe_cuda_label(&record.model_fingerprint)
        && is_safe_cuda_label(&record.model_name)
        && is_safe_cuda_label(&record.gpu_name)
        && is_safe_cuda_label(&record.driver_version)
        && is_safe_cuda_label(&record.cuda_runtime_version)
        && is_safe_cuda_label(&record.build_info)
        && record.sticky_error_hint == CUDA_STICKY_HINT
        && record.error_code >= 0
        && record.launch_ring_len as usize == record.launch_ring.len()
        && record.launch_ring.len() <= 64
        && record.launch_ring.iter().all(validate_cuda_trace_entry)
}

pub fn is_kv_collapse_reason(value: &str) -> bool {
    matches!(value, "kv_collapse" | "collapsed" | "collapse")
}

/// `req_000001` (generated) or legacy `r_000001`; at least six digits.
pub fn is_valid_req_alias(value: &str) -> bool {
    let rest = value
        .strip_prefix("req_")
        .or_else(|| value.strip_prefix("r_"));
    rest.map(|rest| rest.len() >= 6 && rest.bytes().all(|b| b.is_ascii_digit()))
        .unwrap_or(false)
}

/// `pfx_<8 lowercase hex>`.
pub fn is_valid_prefix_alias(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("pfx_") else {
        return false;
    };
    rest.len() == 8 && rest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// `blk_<8 lowercase hex>`.
pub fn is_valid_block_alias(value: &str) -> bool {
    let Some(rest) = value.strip_prefix("blk_") else {
        return false;
    };
    rest.len() == 8 && rest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Opaque run identifier: 1..=64 chars of `[A-Za-z0-9_-]`.
pub fn is_valid_run_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

pub fn is_hex64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn is_ipv4_like(value: &str) -> bool {
    let parts = value.split('.');
    let mut count = 0;
    for part in parts {
        count += 1;
        if part.is_empty() || part.len() > 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        if part.parse::<u8>().is_err() {
            return false;
        }
    }
    count == 4
}

/// Defence-in-depth scan for allowlisted string fields. Returns `true`
/// when the value smells like a secret, path, URL, IP, or raw hash.
pub fn looks_sensitive(value: &str) -> bool {
    if value.contains("sk-")
        || value.contains("Bearer")
        || value.contains("://")
        || value.contains('\\')
        || is_hex64(value)
        || is_ipv4_like(value)
    {
        return true;
    }
    // Windows drive path such as `C:\...` or `C:/...`.
    value.len() >= 3
        && value.as_bytes()[0].is_ascii_alphabetic()
        && value.as_bytes()[1] == b':'
        && matches!(value.as_bytes()[2], b'\\' | b'/')
}

struct AliasState {
    request_by_raw: HashMap<String, String>,
    prefix_by_raw: HashMap<String, String>,
    block_by_raw: HashMap<String, String>,
    next_request: u64,
}

/// Run-local, salted, deterministic alias table.
///
/// The same raw identifier always maps to the same alias within one
/// `AliasTable`; a different salt yields different `pfx_`/`blk_`
/// aliases. Values that already look like aliases pass through
/// unchanged, so re-aliasing is idempotent. `AliasTable` is `Send +
/// Sync` and safe to share across inference threads.
pub struct AliasTable {
    salt: u64,
    state: Mutex<AliasState>,
}

impl AliasTable {
    pub fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos() as u64)
            .unwrap_or(0x9e37_79b9_79b9_79b9);
        Self::with_salt(nanos ^ (std::process::id() as u64).wrapping_mul(0x2545_f491_4f6c_dd1d))
    }

    pub fn with_salt(salt: u64) -> Self {
        Self {
            salt,
            state: Mutex::new(AliasState {
                request_by_raw: HashMap::new(),
                prefix_by_raw: HashMap::new(),
                block_by_raw: HashMap::new(),
                next_request: 1,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, AliasState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn hash_alias(&self, kind: &str, raw: &str, attempt: u32) -> String {
        let mut bytes = Vec::with_capacity(16 + kind.len() + raw.len());
        bytes.extend_from_slice(&self.salt.to_le_bytes());
        bytes.extend_from_slice(kind.as_bytes());
        bytes.push(0);
        bytes.extend_from_slice(raw.as_bytes());
        bytes.extend_from_slice(&attempt.to_le_bytes());
        format!("{:08x}", xxhash_rust::xxh3::xxh3_64(&bytes) & 0xffff_ffff)
    }

    fn allocate_hash_alias(
        &self,
        kind: &str,
        prefix: &str,
        raw: &str,
        by_raw: &mut HashMap<String, String>,
    ) -> String {
        if let Some(existing) = by_raw.get(raw) {
            return existing.clone();
        }
        let mut attempt = 0u32;
        loop {
            let candidate = format!("{prefix}{}", self.hash_alias(kind, raw, attempt));
            if !by_raw.values().any(|value| value == &candidate) {
                by_raw.insert(raw.to_owned(), candidate.clone());
                return candidate;
            }
            attempt = attempt.wrapping_add(1);
        }
    }

    /// Map a raw request identifier to a sequential `req_000001` alias.
    pub fn request_alias(&self, raw: &str) -> String {
        if is_valid_req_alias(raw) {
            return raw.to_owned();
        }
        let mut state = self.lock();
        if let Some(existing) = state.request_by_raw.get(raw) {
            return existing.clone();
        }
        let alias = format!("req_{:06}", state.next_request);
        state.next_request = state.next_request.saturating_add(1);
        state.request_by_raw.insert(raw.to_owned(), alias.clone());
        alias
    }

    /// Allocate the next sequential `req_000001` alias, with no raw ID.
    #[allow(dead_code)]
    pub fn next_request_alias(&self) -> String {
        let mut state = self.lock();
        let alias = format!("req_{:06}", state.next_request);
        state.next_request = state.next_request.saturating_add(1);
        alias
    }

    /// Map a raw prefix identifier to a salted `pfx_<8hex>` alias.
    pub fn prefix_alias(&self, raw: &str) -> String {
        if is_valid_prefix_alias(raw) {
            return raw.to_owned();
        }
        let mut state = self.lock();
        self.allocate_hash_alias("pfx", "pfx_", raw, &mut state.prefix_by_raw)
    }

    /// Map a raw block identifier to a salted `blk_<8hex>` alias.
    pub fn block_alias(&self, raw: &str) -> String {
        if is_valid_block_alias(raw) {
            return raw.to_owned();
        }
        let mut state = self.lock();
        self.allocate_hash_alias("blk", "blk_", raw, &mut state.block_by_raw)
    }
}

fn finite_non_negative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn optional_prefix_valid(value: &Option<String>) -> bool {
    match value {
        Some(alias) => is_valid_prefix_alias(alias),
        None => true,
    }
}

/// Normalize the envelope and validate `record`; `false` means drop it.
pub fn sanitize_request_summary(record: &mut RequestSummaryRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "request_summary";
    is_valid_run_id(&record.run_id)
        && is_valid_req_alias(&record.req_alias)
        && is_valid_endpoint(&record.endpoint)
        && is_valid_outcome(&record.outcome)
        && is_valid_restore_tier(&record.restore_tier)
        && is_valid_restore_reason(&record.restore_reason)
        && record
            .restore_structural_stop_reason
            .as_deref()
            .is_none_or(is_valid_structural_stop_reason)
        && optional_prefix_valid(&record.prefix_1k_alias)
        && finite_non_negative(record.decode_tps)
        && finite_non_negative(record.wall_output_tps)
        && record.ttft_ms.is_none_or(finite_non_negative)
        // Issue #30 subphase timings: allowlisted numeric fields that
        // must stay finite/non-negative. The `restore_pages_*` counts
        // and `restore_bytes_spilled` are unsigned integers, so they
        // are non-negative by type and need no further check.
        && finite_non_negative(record.restore_scan_ms)
        && finite_non_negative(record.restore_snap_resolve_ms)
        && finite_non_negative(record.restore_alloc_ms)
        && finite_non_negative(record.restore_ram_ms)
        && finite_non_negative(record.restore_disk_ms)
        && finite_non_negative(record.restore_h2d_ms)
        && finite_non_negative(record.restore_ack_reconcile_ms)
        && finite_non_negative(record.restore_bulk_reserve_ms)
        && finite_non_negative(record.restore_lazy_alloc_ms)
        && finite_non_negative(record.restore_evict_select_ms)
        && finite_non_negative(record.restore_d2h_ms)
        && finite_non_negative(record.restore_backpressure_ms)
        && record.restore_first_failed_page_planned_tier.len() <= 64
        && record.restore_first_failed_page_current_tier.len() <= 64
}

#[allow(dead_code)]
pub fn sanitize_restore_anomaly(record: &mut RestoreAnomalyRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "restore_anomaly";
    is_valid_run_id(&record.run_id)
        && is_valid_req_alias(&record.req_alias)
        && is_valid_restore_tier(&record.restore_tier)
        && is_valid_restore_reason(&record.restore_reason)
        && record
            .restore_structural_stop_reason
            .as_deref()
            .is_none_or(is_valid_structural_stop_reason)
        && optional_prefix_valid(&record.prefix_1k_alias)
}

pub fn sanitize_disk_prune(record: &mut DiskPruneRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "disk_prune";
    is_valid_block_alias(&record.block_alias) && is_valid_prune_reason(&record.reason)
}

#[allow(dead_code)]
pub fn sanitize_window_summary(record: &mut WindowSummaryRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "window_summary";
    is_valid_run_id(&record.run_id)
        && finite_non_negative(record.mean_total_ms)
        && finite_non_negative(record.p95_total_ms)
        && finite_non_negative(record.mean_decode_tps)
        && record.window_end_ms >= record.window_start_ms
}
