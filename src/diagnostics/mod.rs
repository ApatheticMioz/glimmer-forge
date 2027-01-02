//! Off-by-default structured JSONL diagnostics (schema v2, clean: older
//! schemas are rejected by export and never shimmed).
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
//! failures drop the record.

pub mod export;
pub mod sanitize;
pub mod writer;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod brutal_tests;

pub use export::{export_jsonl, ExportOptions};
pub use sanitize::AliasTable;
pub use writer::BoundedWriter;

use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const SCHEMA_VERSION: u32 = 2;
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
    // Exact restore-miss trace fields: first unmatched page + token position,
    // deepest contiguous structural match, stop reason, deepest usable
    // snapshot, and run-local opaque eviction event ID.
    pub restore_first_unmatched_page_idx: Option<usize>,
    pub restore_first_unmatched_token_pos: Option<usize>,
    pub restore_deepest_matching_page_idx: Option<usize>,
    pub restore_structural_stop_reason: Option<String>,
    pub restore_deepest_usable_page_idx: Option<usize>,
    pub restore_deepest_usable_tokens: u64,
    pub restore_eviction_id: Option<u64>,
    // Issue #30 per-tier page counts and restore subphase timings,
    // mirroring `RestoreReport`.
    pub restore_pages_resident: u64,
    pub restore_pages_ram: u64,
    pub restore_pages_disk: u64,
    pub restore_pages_pending_disk: u64,
    pub restore_pages_deferred: u64,
    pub restore_pages_dead: u64,
    pub restore_bytes_spilled: u64,
    pub restore_pages_attempted: u64,
    pub restore_scan_ms: f64,
    pub restore_snap_resolve_ms: f64,
    pub restore_alloc_ms: f64,
    pub restore_ram_ms: f64,
    pub restore_disk_ms: f64,
    pub restore_h2d_ms: f64,
    pub restore_ack_reconcile_ms: f64,
    pub restore_ack_reconcile_count: u64,
    pub restore_free_pages_before: u64,
    pub restore_free_pages_after: u64,
    pub restore_destination_pages_requested: u64,
    pub restore_bulk_reserve_ok: bool,
    pub restore_bulk_reserve_ms: f64,
    pub restore_bulk_reserved_pages: u64,
    pub restore_lazy_alloc_pages: u64,
    pub restore_lazy_alloc_ms: f64,
    pub restore_evict_select_ms: f64,
    pub restore_evict_select_count: u64,
    pub restore_pages_freed: u64,
    pub restore_pages_spilled: u64,
    pub restore_d2h_ms: f64,
    pub restore_backpressure_ms: f64,
    pub restore_peak_pending_jobs: u64,
    pub restore_peak_pending_bytes: u64,
    pub restore_first_failed_page_idx: Option<usize>,
    pub restore_first_failed_page_planned_tier: String,
    pub restore_first_failed_page_current_tier: String,
    pub restore_first_failed_page_eviction_id: Option<u64>,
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
    pub restore_first_unmatched_page_idx: Option<usize>,
    pub restore_first_unmatched_token_pos: Option<usize>,
    pub restore_deepest_matching_page_idx: Option<usize>,
    pub restore_structural_stop_reason: Option<String>,
    pub restore_deepest_usable_page_idx: Option<usize>,
    pub restore_deepest_usable_tokens: u64,
    pub restore_eviction_id: Option<u64>,
    pub kv_collapse: bool,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

/// One checked CUDA operation/launch captured by the opt-in bounded trace
/// ring (`GLIMMER_CUDA_TRACE=1` or `--diagnostics trace`).
#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the trace-ring producer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CudaTraceEntry {
    pub seq: u64,
    pub request_id: u64,
    pub phase: String,
    pub operation: String,
    pub kind: String,
    pub grid_x: u64,
    pub grid_y: u64,
    pub grid_z: u64,
    pub block_x: u64,
    pub block_y: u64,
    pub block_z: u64,
    pub smem_bytes: u64,
    pub stream_id: u64,
    pub m: u64,
    pub m_pad: u64,
    pub rows: u64,
    pub cols: u64,
    pub kv_len: u64,
}

/// Structured fatal CUDA-error bundle (diagnostics schema v2). Written
/// immediately on any checked CUDA failure before abort/return.
#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CudaErrorRecord {
    pub schema_version: u32,
    pub event_type: &'static str,
    pub ts_unix_ms: u64,
    pub run_id: String,
    pub request_id: u64,
    pub correlation_id: String,
    pub endpoint: String,
    pub phase: String,
    pub operation: String,
    pub op_sequence: u64,
    pub error_code: i64,
    pub error_name: String,
    pub error_string: String,
    pub cuda_launch_blocking: bool,
    pub sticky_error_hint: String,
    pub model_fingerprint: String,
    pub model_name: String,
    pub backend_profile: String,
    pub max_ctx: u64,
    pub max_slots: u64,
    pub max_batch: u64,
    pub draft_slots: u64,
    pub swa_type: String,
    pub vision_mode: String,
    pub snapshot_cache_mib: u64,
    pub lora_enabled: bool,
    pub diagnostics_mode: String,
    pub gpu_name: String,
    pub driver_version: String,
    pub cuda_runtime_version: String,
    pub build_info: String,
    pub vram_free_mib: u64,
    pub vram_used_mib: u64,
    pub vram_total_mib: u64,
    pub kv_pool_pages_used: u64,
    pub kv_pool_pages_total: u64,
    pub active_slots: u64,
    pub trace_enabled: bool,
    pub launch_ring_len: u64,
    pub launch_ring: Vec<CudaTraceEntry>,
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
            || record.restore_reason == "ok_after_fallback"
            || record.outcome == "error"
            || record.restore_missing_page_idx.is_some()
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
            restore_first_unmatched_page_idx: record.restore_first_unmatched_page_idx,
            restore_first_unmatched_token_pos: record.restore_first_unmatched_token_pos,
            restore_deepest_matching_page_idx: record.restore_deepest_matching_page_idx,
            restore_structural_stop_reason: record.restore_structural_stop_reason.clone(),
            restore_deepest_usable_page_idx: record.restore_deepest_usable_page_idx,
            restore_deepest_usable_tokens: record.restore_deepest_usable_tokens,
            restore_eviction_id: record.restore_eviction_id,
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

    /// Fatal CUDA-error record path: always written immediately regardless
    /// of diagnostics mode (`off` has no sink; caller still logs to stderr).
    #[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
    pub fn record_cuda_error(&self, mut record: CudaErrorRecord) -> bool {
        record.schema_version = SCHEMA_VERSION;
        record.event_type = "cuda_error";
        if self.config.sanitize {
            sanitize::sanitize_cuda_error_or_fallback(&mut record);
        }
        let Ok(line) = serde_json::to_string(&record) else {
            return false;
        };
        self.writer.write_urgent_line(&line)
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

/// Process-global fatal diagnostics sink used by the CUDA error wrapper.
static CUDA_FATAL_SINK: std::sync::OnceLock<Mutex<Option<Arc<DiagnosticsSink>>>> =
    std::sync::OnceLock::new();

pub fn install_cuda_diagnostics(sink: Option<Arc<DiagnosticsSink>>) {
    *CUDA_FATAL_SINK
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner()) = sink;
}

/// Immediate bounded fatal CUDA-error write; returns false when no sink or
/// the record failed validation.
#[allow(dead_code)] // Slice 3b (src/cuda.rs) wires the fatal-record producer.
pub fn report_cuda_error(record: CudaErrorRecord) -> bool {
    let sink = CUDA_FATAL_SINK
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    match sink {
        Some(sink) => sink.record_cuda_error(record),
        None => false,
    }
}
