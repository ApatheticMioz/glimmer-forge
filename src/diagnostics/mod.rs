//! Off-by-default structured JSONL diagnostics (schema v1).
//!
//! `DiagnosticsSink::new` returns `Ok(None)` for `DiagnosticsMode::Off`
//! so inference pays no cost. `Summary` writes request/window
//! summaries immediately through the bounded async writer. `Trace`
//! additionally accepts disk-prune and restore-anomaly records and
//! retains the last [`RING_CAPACITY`] serialized events in memory;
//! the ring is flushed to the writer when an anomaly is recorded
//! (`total_ms >= slow_ms`, `restore_retries > 0`, or a KV-collapse
//! restore reason), when the ring fills, or on shutdown. Records are
//! never written unvalidated when `sanitize` is set: enum/alias
//! failures drop the record. `console_interval_s` is stored for the
//! Batch 2 console-summary wiring; this module emits no console
//! output itself.

pub mod export;
pub mod sanitize;
pub mod writer;

#[cfg(test)]
mod tests;

pub use export::{export_jsonl, ExportOptions};
pub use sanitize::AliasTable;
pub use writer::BoundedWriter;

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: u32 = 1;
/// Bounded `sync_channel` capacity for the diagnostics writer.
pub const CHANNEL_CAPACITY: usize = 4096;
/// Trace-mode ring capacity, in serialized events.
pub const RING_CAPACITY: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DiagnosticsMode {
    #[default]
    Off,
    Summary,
    Trace,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticsConfig {
    pub mode: DiagnosticsMode,
    pub file: Option<PathBuf>,
    pub max_mib: u64,
    pub keep_files: usize,
    pub slow_ms: u64,
    pub sanitize: bool,
    pub console_interval_s: u64,
}

impl Default for DiagnosticsConfig {
    fn default() -> Self {
        Self {
            mode: DiagnosticsMode::Off,
            file: None,
            max_mib: 64,
            keep_files: 5,
            slow_ms: 1000,
            sanitize: true,
            console_interval_s: 0,
        }
    }
}

pub fn current_ts_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RequestSummaryRecord {
    pub schema_version: u32,
    pub event_type: &'static str,
    pub ts_unix_ms: u64,
    pub run_id: String,
    pub req_alias: String,
    pub prefix_1k_alias: Option<String>,
    pub endpoint: String,
    pub stream: bool,
    pub outcome: String,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub uncached_tokens: u64,
    pub completion_tokens: u64,
    pub queue_wait_ms: u64,
    pub prep_ms: u64,
    pub restore_ms: u64,
    pub prefill_ms: u64,
    pub decode_ms: u64,
    pub total_ms: u64,
    pub ttft_ms: Option<f64>,
    pub decode_tps: f64,
    pub wall_output_tps: f64,
    pub spec_proposed: u64,
    pub spec_accepted: u64,
    pub spec_steps: u64,
    pub restore_tier: String,
    pub restore_initial_structural_tokens: u64,
    pub restore_effective_tokens: u64,
    pub restore_retries: u64,
    pub restore_reason: String,
    pub restore_missing_page_idx: Option<usize>,
    // Issue #30 per-tier page counts and restore subphase timings,
    // mirroring `RestoreReport`. `#[serde(default)]` keeps v1 records
    // written before these fields existed deserializable (zero-filled).
    #[serde(default)]
    pub restore_pages_resident: u64,
    #[serde(default)]
    pub restore_pages_ram: u64,
    #[serde(default)]
    pub restore_pages_disk: u64,
    #[serde(default)]
    pub restore_pages_pending_disk: u64,
    #[serde(default)]
    pub restore_pages_deferred: u64,
    #[serde(default)]
    pub restore_pages_dead: u64,
    #[serde(default)]
    pub restore_bytes_spilled: u64,
    #[serde(default)]
    pub restore_pages_attempted: u64,
    #[serde(default)]
    pub restore_scan_ms: f64,
    #[serde(default)]
    pub restore_snap_resolve_ms: f64,
    #[serde(default)]
    pub restore_alloc_ms: f64,
    #[serde(default)]
    pub restore_ram_ms: f64,
    #[serde(default)]
    pub restore_disk_ms: f64,
    #[serde(default)]
    pub restore_h2d_ms: f64,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RestoreAnomalyRecord {
    pub schema_version: u32,
    pub event_type: &'static str,
    pub ts_unix_ms: u64,
    pub run_id: String,
    pub req_alias: String,
    pub prefix_1k_alias: Option<String>,
    pub restore_tier: String,
    pub restore_initial_structural_tokens: u64,
    pub restore_effective_tokens: u64,
    pub restore_retries: u64,
    pub restore_reason: String,
    pub restore_missing_page_idx: Option<usize>,
    pub kv_collapse: bool,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DiskPruneRecord {
    pub schema_version: u32,
    pub event_type: &'static str,
    pub ts_unix_ms: u64,
    pub page_idx: usize,
    pub block_alias: String,
    pub reason: String,
    pub had_durable_copy: bool,
    pub descendants_removed: u64,
    pub hit_turn_ckpt: bool,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WindowSummaryRecord {
    pub schema_version: u32,
    pub event_type: &'static str,
    pub ts_unix_ms: u64,
    pub run_id: String,
    pub window_start_ms: u64,
    pub window_end_ms: u64,
    pub requests: u64,
    pub errors: u64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub mean_total_ms: f64,
    pub p95_total_ms: f64,
    pub mean_decode_tps: f64,
    pub slow_requests: u64,
    pub restore_retries_total: u64,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

pub struct DiagnosticsSink {
    config: DiagnosticsConfig,
    writer: BoundedWriter,
    aliases: AliasTable,
    ring: Mutex<VecDeque<String>>,
}

impl DiagnosticsSink {
    /// `Ok(None)` when `mode == Off` (zero-cost fast path). When the
    /// mode is enabled, `file` is required.
    pub fn new(cfg: DiagnosticsConfig) -> io::Result<Option<Arc<Self>>> {
        if cfg.mode == DiagnosticsMode::Off {
            return Ok(None);
        }
        let Some(path) = cfg.file.clone() else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "diagnostics file is required when mode is not Off",
            ));
        };
        let writer = BoundedWriter::new(path, cfg.max_mib, cfg.keep_files)?;
        Ok(Some(Arc::new(Self {
            config: cfg,
            writer,
            aliases: AliasTable::new(),
            ring: Mutex::new(VecDeque::with_capacity(RING_CAPACITY)),
        })))
    }

    #[allow(dead_code)]
    pub fn config(&self) -> &DiagnosticsConfig {
        &self.config
    }

    #[allow(dead_code)]
    pub fn mode(&self) -> DiagnosticsMode {
        self.config.mode
    }

    pub fn dropped_events(&self) -> u64 {
        self.writer.dropped_events()
    }

    pub fn request_alias(&self, raw: &str) -> String {
        self.aliases.request_alias(raw)
    }

    pub fn prefix_alias(&self, raw: &str) -> String {
        self.aliases.prefix_alias(raw)
    }

    pub fn block_alias(&self, raw: &str) -> String {
        self.aliases.block_alias(raw)
    }

    #[allow(dead_code)]
    pub fn next_request_alias(&self) -> String {
        self.aliases.next_request_alias()
    }

    #[allow(dead_code)]
    pub fn ring_snapshot(&self) -> Vec<String> {
        self.ring
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .cloned()
            .collect()
    }

    #[allow(dead_code)]
    pub fn ring_len(&self) -> usize {
        self.ring
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    /// Anomaly trigger: slow, retried, or KV-collapse restore.
    pub fn is_anomaly_summary(&self, record: &RequestSummaryRecord) -> bool {
        record.total_ms >= self.config.slow_ms
            || record.restore_retries > 0
            || sanitize::is_kv_collapse_reason(&record.restore_reason)
    }

    pub fn anomaly_from_summary(&self, record: &RequestSummaryRecord) -> RestoreAnomalyRecord {
        RestoreAnomalyRecord {
            schema_version: SCHEMA_VERSION,
            event_type: "restore_anomaly",
            ts_unix_ms: record.ts_unix_ms,
            run_id: record.run_id.clone(),
            req_alias: record.req_alias.clone(),
            prefix_1k_alias: record.prefix_1k_alias.clone(),
            restore_tier: record.restore_tier.clone(),
            restore_initial_structural_tokens: record.restore_initial_structural_tokens,
            restore_effective_tokens: record.restore_effective_tokens,
            restore_retries: record.restore_retries,
            restore_reason: record.restore_reason.clone(),
            restore_missing_page_idx: record.restore_missing_page_idx,
            kv_collapse: sanitize::is_kv_collapse_reason(&record.restore_reason),
            disk_pending_jobs: record.disk_pending_jobs,
            disk_pending_bytes: record.disk_pending_bytes,
        }
    }

    pub fn record_request_summary(&self, mut record: RequestSummaryRecord) -> bool {
        record.schema_version = SCHEMA_VERSION;
        record.event_type = "request_summary";
        if self.config.sanitize && !sanitize::sanitize_request_summary(&mut record) {
            tracing::warn!("dropping invalid request_summary diagnostics record");
            return false;
        }
        let Ok(line) = serde_json::to_string(&record) else {
            return false;
        };
        match self.config.mode {
            DiagnosticsMode::Off => false,
            DiagnosticsMode::Summary => self.writer.send_line(line),
            DiagnosticsMode::Trace => {
                let anomaly = self.is_anomaly_summary(&record);
                self.push_ring(line);
                if !anomaly {
                    return true;
                }
                self.flush_ring();
                let anomaly_record = self.anomaly_from_summary(&record);
                match serde_json::to_string(&anomaly_record) {
                    Ok(line) => self.writer.send_line(line),
                    Err(_) => false,
                }
            }
        }
    }

    #[allow(dead_code)]
    pub fn record_restore_anomaly(&self, mut record: RestoreAnomalyRecord) -> bool {
        record.schema_version = SCHEMA_VERSION;
        record.event_type = "restore_anomaly";
        if self.config.sanitize && !sanitize::sanitize_restore_anomaly(&mut record) {
            tracing::warn!("dropping invalid restore_anomaly diagnostics record");
            return false;
        }
        let Ok(line) = serde_json::to_string(&record) else {
            return false;
        };
        if self.config.mode != DiagnosticsMode::Trace {
            return false;
        }
        self.push_ring(line);
        self.flush_ring();
        true
    }

    pub fn record_disk_prune(&self, mut record: DiskPruneRecord) -> bool {
        record.schema_version = SCHEMA_VERSION;
        record.event_type = "disk_prune";
        if self.config.sanitize && !sanitize::sanitize_disk_prune(&mut record) {
            tracing::warn!("dropping invalid disk_prune diagnostics record");
            return false;
        }
        let Ok(line) = serde_json::to_string(&record) else {
            return false;
        };
        if self.config.mode != DiagnosticsMode::Trace {
            return false;
        }
        self.push_ring(line);
        true
    }

    #[allow(dead_code)]
    pub fn record_window_summary(&self, mut record: WindowSummaryRecord) -> bool {
        record.schema_version = SCHEMA_VERSION;
        record.event_type = "window_summary";
        if self.config.sanitize && !sanitize::sanitize_window_summary(&mut record) {
            tracing::warn!("dropping invalid window_summary diagnostics record");
            return false;
        }
        let Ok(line) = serde_json::to_string(&record) else {
            return false;
        };
        match self.config.mode {
            DiagnosticsMode::Off => false,
            DiagnosticsMode::Summary => self.writer.send_line(line),
            DiagnosticsMode::Trace => {
                self.push_ring(line);
                true
            }
        }
    }

    /// Drain the Trace ring, then flush and join the writer thread.
    pub fn flush_and_shutdown(&self) {
        if self.config.mode == DiagnosticsMode::Trace {
            self.flush_ring();
        }
        self.writer.flush_and_shutdown();
    }

    fn push_ring(&self, line: String) {
        let full = {
            let mut ring = self
                .ring
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            ring.push_back(line);
            ring.len() >= RING_CAPACITY
        };
        if full {
            self.flush_ring();
        }
    }

    fn flush_ring(&self) {
        let lines: Vec<String> = {
            let mut ring = self
                .ring
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            ring.drain(..).collect()
        };
        for line in lines {
            self.writer.send_line(line);
        }
    }
}

impl Drop for DiagnosticsSink {
    fn drop(&mut self) {
        self.flush_and_shutdown();
    }
}
