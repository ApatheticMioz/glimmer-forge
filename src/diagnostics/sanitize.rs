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
    DiskPruneRecord, RequestSummaryRecord, RestoreAnomalyRecord, WindowSummaryRecord,
    SCHEMA_VERSION,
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
    "cold",
    "no_snap_match",
    "snap_missing",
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
}

#[allow(dead_code)]
pub fn sanitize_restore_anomaly(record: &mut RestoreAnomalyRecord) -> bool {
    record.schema_version = SCHEMA_VERSION;
    record.event_type = "restore_anomaly";
    is_valid_run_id(&record.run_id)
        && is_valid_req_alias(&record.req_alias)
        && is_valid_restore_tier(&record.restore_tier)
        && is_valid_restore_reason(&record.restore_reason)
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
