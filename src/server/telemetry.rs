//! Lock-free Prometheus histograms, KV pool gauges, and slot snapshots
//! exposed by `/metrics` and `/slots`.

use crate::diagnostics::{current_ts_unix_ms, DiagnosticsSink, RequestSummaryRecord};
use crate::scheduler::RequestTimings;
use serde::Serialize;
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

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
    if ms.is_finite() && ms > 0.0 { ms as u64 } else { 0 }
}

/// Opaque fallback request id for logs when diagnostics are disabled.
pub(crate) fn fallback_request_id(req_id: u64) -> String {
    format!("req_{:06}", req_id)
}

/// Opaque request id shared by the summary line, error logs, and the
/// diagnostics `req_alias` when a sink is present.
pub(crate) fn summary_request_id(diagnostics: &Option<Arc<DiagnosticsSink>>, req_id: u64) -> String {
    diagnostics.as_ref().map(|diag| diag.request_alias(&req_id.to_string())).unwrap_or_else(|| fallback_request_id(req_id))
}

/// Accept only short, single-line, opaque correlation ids for logging.
pub(crate) fn sanitize_correlation_id(raw: &str) -> Option<String> {
    let s = raw.trim();
    if !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        Some(s.to_owned())
    } else {
        None
    }
}

/// Correlation id for a request that reached the scheduler: reuse the
/// server-generated/propagated `x-request-id` when safe, else the scheduler
/// request id.
pub(crate) fn correlation_id_from_request(
    request_id_ext: &tower_http::request_id::RequestId,
    req_id: u64,
) -> String {
    request_id_ext
        .header_value()
        .to_str()
        .ok()
        .and_then(sanitize_correlation_id)
        .unwrap_or_else(|| fallback_request_id(req_id))
}

static PRE_ENQUEUE_REQ_SEQ: AtomicU64 = AtomicU64::new(1);

/// Correlation id for a request rejected before enqueue (no scheduler id yet).
pub(crate) fn correlation_id_for_rejection(raw: Option<&str>) -> String {
    raw.and_then(sanitize_correlation_id).unwrap_or_else(|| {
        format!(
            "req_reject_{:06}",
            PRE_ENQUEUE_REQ_SEQ.fetch_add(1, Ordering::Relaxed)
        )
    })
}

fn looks_like_path(token: &str) -> bool {
    if token.starts_with('/')
        || token.contains('\\')
        || token.contains("://")
        || token.contains(":/")
    {
        return true;
    }
    let bytes = token.as_bytes();
    bytes.windows(3).any(|w| {
        w[0].is_ascii_alphabetic()
            && w[1] == b':'
            && matches!(w[2], b'\\' | b'/')
    })
}

fn sanitize_log_token(token: &str) -> String {
    let lower = token.to_ascii_lowercase();
    if looks_like_path(token) {
        return "<path>".to_owned();
    }
    if crate::diagnostics::sanitize::looks_sensitive(token)
        || lower.contains("bearer")
        || lower.contains("authorization")
        || lower.contains("api_key")
        || lower.contains("apikey")
        || lower.contains("sk-")
        || lower.contains("password")
        || lower.contains("secret")
    {
        return "<redacted>".to_owned();
    }
    token.to_owned()
}

/// Sanitize free-form error/reason text for single-line logs: collapse
/// whitespace/control chars, redact path and credential-like tokens, and
/// bound the output length.
pub(crate) fn sanitize_log_text(raw: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut out = String::new();
    let mut token = String::new();
    let flush = |token: &mut String, out: &mut String| {
        if token.is_empty() {
            return;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(&sanitize_log_token(token));
        token.clear();
    };
    for ch in raw.chars() {
        if ch.is_control() || ch.is_whitespace() {
            flush(&mut token, &mut out);
        } else {
            token.push(ch);
        }
    }
    flush(&mut token, &mut out);
    if out.chars().count() > max_chars {
        out.chars()
            .take(max_chars.saturating_sub(3))
            .collect::<String>()
            + "..."
    } else {
        out
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms.is_finite() && ms > 0.0 {
        format!("{:.1}", ms)
    } else {
        "0.0".to_owned()
    }
}

struct OneDec(Option<f64>);

impl std::fmt::Display for OneDec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0.filter(|v| v.is_finite()) {
            Some(v) => write!(f, "{:.1}", v.max(0.0)),
            None => f.write_str("none"),
        }
    }
}

fn finish_reason_code(outcome: &str, explicit: Option<&str>) -> &'static str {
    match explicit.unwrap_or(outcome) {
        "length" => "length",
        "tool_calls" => "tool_calls",
        "cancelled" | "cancel" => "cancel",
        "error" => "error",
        _ => "stop",
    }
}

fn restore_outcome(timings: Option<&RequestTimings>) -> &'static str {
    match timings {
        None => "unknown",
        Some(t) if t.restore_tier == "none" => "none",
        Some(t) if matches!(t.restore_reason, "ok" | "ok_after_fallback" | "hit" | "partial") => "hit",
        Some(_) => "miss",
    }
}

/// Extra context for the structured per-request INFO summary line.
#[derive(Clone, Copy)]
pub(crate) struct RequestLogMeta<'a> {
    pub correlation_id: Option<&'a str>,
    pub model: &'a str,
    pub finish_reason: Option<&'a str>,
    pub error: Option<&'a str>,
    pub status: Option<u16>,
}

/// Emit ONE structured INFO summary line per terminal request (and the
/// optional diagnostics JSONL record). `timings` is `None` for `Error`
/// paths where the scheduler sent no terminal timing breakdown.
pub(crate) fn record_request_summary(
    diagnostics: &Option<Arc<DiagnosticsSink>>,
    req_id: u64,
    endpoint: &'static str,
    stream: bool,
    outcome: &str,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
    timings: Option<&RequestTimings>,
    meta: RequestLogMeta<'_>,
) {
    let (queue_wait_ms, prep_ms, restore_ms, prefill_ms, decode_ms, total_ms) = match timings {
        Some(t) => (
            t.queue_wait_ms.unwrap_or(0.0), t.prep_ms, t.restore_ms,
            t.prefill_ms.unwrap_or(0.0), t.decode_ms.unwrap_or(0.0), t.total_ms,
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
    let status = meta.status.unwrap_or(match outcome {
        "error" => 500u16,
        _ => 200u16,
    });
    let finish_reason = finish_reason_code(outcome, meta.finish_reason);
    let request_id = summary_request_id(diagnostics, req_id);
    let correlation_id = meta
        .correlation_id
        .and_then(sanitize_correlation_id)
        .unwrap_or_else(|| request_id.clone());
    let model = {
        let s = sanitize_log_text(meta.model, 96);
        if s.is_empty() { "unknown".to_owned() } else { s }
    };
    let error = meta
        .error
        .filter(|e| !e.trim().is_empty())
        .map_or_else(|| "none".to_owned(), |e| sanitize_log_text(e, 240));
    let log_restore_tier = timings.map_or("unknown", |t| t.restore_tier);
    let log_restore_reason = timings.map_or("unknown", |t| t.restore_reason);
    let log_restore_outcome = restore_outcome(timings);
    let cancelled = outcome == "cancelled";
    // Emit live per-request summary unconditionally (even when `--diagnostics` is off).
    // Fetch the slot/KV snapshot once and share it between the TTY human
    // line and the piped structured event, so the piped event reports the
    // same occupancy instead of dropping it.
    let caps = crate::cli::ui::caps();
    let snapshot = crate::cli::ui::ui_snapshot();
    let opt = |v: Option<usize>| v.map_or_else(|| "--".to_owned(), |n| n.to_string());
    let req_log = crate::cli::ui::RequestLog {
        status,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        ttft_ms: timings.and_then(|t| t.ttft_ms),
        decode_tps: (decode_ms > 0.0 && completion_tokens > 0).then_some(decode_tps),
        wall_ms: total_ms,
        finish_reason,
        cancelled,
        req_id,
        context: snapshot,
    };
    if caps.stderr_tty && !caps.rust_log_set {
        crate::cli::ui::log_request_summary(&req_log);
    } else {
        tracing::info!(
            target: "glimmer_forge::req",
            request_id = %request_id,
            correlation_id = %correlation_id,
            req_id = req_id, short_id = %crate::cli::ui::short_request_id(req_id),
            endpoint = %endpoint,
            model = %model,
            status = status,
            outcome = %outcome,
            finish_reason = %finish_reason,
            reason = %finish_reason,
            stream = stream,
            prompt_tokens = prompt_tokens,
            cached_tokens = cached_tokens,
            generated_tokens = completion_tokens,
            completion_tokens = completion_tokens,
            in_tok = prompt_tokens,
            cached = cached_tokens,
            out_tok = completion_tokens,
            queue_ms = %OneDec(timings.and_then(|t| t.queue_wait_ms)),
            queue_wait_ms = %OneDec(timings.and_then(|t| t.queue_wait_ms)),
            prep_ms = %fmt_ms(prep_ms),
            restore_ms = %fmt_ms(restore_ms),
            restore_tier = %log_restore_tier,
            restore_outcome = %log_restore_outcome,
            restore_reason = %log_restore_reason,
            prefill_ms = %OneDec(timings.and_then(|t| t.prefill_ms)),
            decode_ms = %OneDec(timings.and_then(|t| t.decode_ms)),
            ttft_ms = %OneDec(timings.and_then(|t| t.ttft_ms)),
            total_ms = %fmt_ms(total_ms),
            wall_ms = %fmt_ms(total_ms),
            decode_tps = %OneDec((decode_ms > 0.0 && completion_tokens > 0).then_some(decode_tps)),
            active_slots = %opt(snapshot.active_slots), max_slots = %opt(snapshot.max_slots),
            waiting_seqs = %opt(snapshot.waiting), kv_pct = %snapshot.kv_pct.map_or_else(|| "--".to_owned(), |v| v.to_string()),
            error = %error,
            "request"
        );
    }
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
        restore_first_unmatched_page_idx: timings.and_then(|t| t.restore_first_unmatched_page_idx),
        restore_first_unmatched_token_pos: timings.and_then(|t| t.restore_first_unmatched_token_pos),
        restore_deepest_matching_page_idx: timings.and_then(|t| t.restore_deepest_matching_page_idx),
        restore_structural_stop_reason: timings
            .and_then(|t| t.restore_structural_stop_reason)
            .map(|s| s.to_owned()),
        restore_deepest_usable_page_idx: timings.and_then(|t| t.restore_deepest_usable_page_idx),
        restore_deepest_usable_tokens: timings.map_or(0, |t| t.restore_deepest_usable_tokens) as u64,
        restore_eviction_id: timings.and_then(|t| t.restore_eviction_id),
        restore_pages_resident: timings.map_or(0, |t| t.restore_pages_resident) as u64,
        restore_pages_ram: timings.map_or(0, |t| t.restore_pages_ram) as u64,
        restore_pages_disk: timings.map_or(0, |t| t.restore_pages_disk) as u64,
        restore_pages_pending_disk: timings.map_or(0, |t| t.restore_pages_pending_disk) as u64,
        restore_pages_deferred: timings.map_or(0, |t| t.restore_pages_deferred) as u64,
        restore_pages_dead: timings.map_or(0, |t| t.restore_pages_dead) as u64,
        restore_bytes_spilled: timings.map_or(0, |t| t.restore_bytes_spilled),
        restore_pages_attempted: timings.map_or(0, |t| t.restore_pages_attempted) as u64,
        restore_scan_ms: timings.map_or(0.0, |t| t.restore_scan_ms),
        restore_snap_resolve_ms: timings.map_or(0.0, |t| t.restore_snap_resolve_ms),
        restore_alloc_ms: timings.map_or(0.0, |t| t.restore_alloc_ms),
        restore_ram_ms: timings.map_or(0.0, |t| t.restore_ram_ms),
        restore_disk_ms: timings.map_or(0.0, |t| t.restore_disk_ms),
        restore_h2d_ms: timings.map_or(0.0, |t| t.restore_h2d_ms),
        restore_ack_reconcile_ms: timings.map_or(0.0, |t| t.restore_ack_reconcile_ms),
        restore_ack_reconcile_count: timings.map_or(0, |t| t.restore_ack_reconcile_count),
        restore_free_pages_before: timings.map_or(0, |t| t.restore_free_pages_before),
        restore_free_pages_after: timings.map_or(0, |t| t.restore_free_pages_after),
        restore_destination_pages_requested: timings.map_or(0, |t| t.restore_destination_pages_requested),
        restore_bulk_reserve_ok: timings.is_some_and(|t| t.restore_bulk_reserve_ok),
        restore_bulk_reserve_ms: timings.map_or(0.0, |t| t.restore_bulk_reserve_ms),
        restore_bulk_reserved_pages: timings.map_or(0, |t| t.restore_bulk_reserved_pages),
        restore_lazy_alloc_pages: timings.map_or(0, |t| t.restore_lazy_alloc_pages),
        restore_lazy_alloc_ms: timings.map_or(0.0, |t| t.restore_lazy_alloc_ms),
        restore_evict_select_ms: timings.map_or(0.0, |t| t.restore_evict_select_ms),
        restore_evict_select_count: timings.map_or(0, |t| t.restore_evict_select_count),
        restore_pages_freed: timings.map_or(0, |t| t.restore_pages_freed),
        restore_pages_spilled: timings.map_or(0, |t| t.restore_pages_spilled),
        restore_d2h_ms: timings.map_or(0.0, |t| t.restore_d2h_ms),
        restore_backpressure_ms: timings.map_or(0.0, |t| t.restore_backpressure_ms),
        restore_peak_pending_jobs: timings.map_or(0, |t| t.restore_peak_pending_jobs),
        restore_peak_pending_bytes: timings.map_or(0, |t| t.restore_peak_pending_bytes),
        restore_first_failed_page_idx: timings.and_then(|t| t.restore_first_failed_page_idx),
        restore_first_failed_page_planned_tier: timings.map_or("none", |t| t.restore_first_failed_page_planned_tier).to_owned(),
        restore_first_failed_page_current_tier: timings.map_or("none", |t| t.restore_first_failed_page_current_tier).to_owned(),
        restore_first_failed_page_eviction_id: timings.and_then(|t| t.restore_first_failed_page_eviction_id),
        disk_pending_jobs: timings.map_or(0, |t| t.disk_pending_jobs),
        disk_pending_bytes: timings.map_or(0, |t| t.disk_pending_bytes),
    };
    let _ = diag.record_request_summary(record);
}

/// Backwards-compatible wrapper used by focused unit tests and older callers.
#[cfg(test)]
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
    record_request_summary(
        diagnostics,
        req_id,
        endpoint,
        stream,
        outcome,
        prompt_tokens,
        cached_tokens,
        completion_tokens,
        timings,
        RequestLogMeta {
            correlation_id: None,
            model: "",
            finish_reason: None,
            error: None,
            status: None,
        },
    );
}

/// Log a pre-enqueue rejection (validation/auth/body-limit/route) once.
/// Only bounded reason codes are logged; no request bodies or raw paths.
pub(crate) fn log_request_rejection(
    request_id: &str,
    endpoint: &'static str,
    status: u16,
    reason: &'static str,
) {
    let id = correlation_id_for_rejection(Some(request_id));
    // Print the human UI line on a TTY, but NEVER swallow the structured
    // event: it is emitted unconditionally below so capture/diagnostics
    // subscribers see every rejection even when stderr is a TTY. The
    // `ui_rendered` marker tells only the `CompactFormat` subscriber to
    // skip its duplicate stderr rendering of an already-printed UI line.
    let ui_rendered = crate::cli::ui::log_rejection_line(status, reason, endpoint, &id);
    if status >= 500 {
        tracing::warn!(
            target: "glimmer_forge::req",
            request_id = %id,
            correlation_id = %id,
            endpoint = %endpoint,
            status = status,
            outcome = %"rejected",
            reason = %reason,
            reason_code = %reason,
            ui_rendered = ui_rendered,
            "request rejected"
        );
    } else {
        tracing::info!(
            target: "glimmer_forge::req",
            request_id = %id,
            correlation_id = %id,
            endpoint = %endpoint,
            status = status,
            outcome = %"rejected",
            reason = %reason,
            reason_code = %reason,
            ui_rendered = ui_rendered,
            "request rejected"
        );
    }
}

/// Drop guard for SSE streams: if the spawned task exits without a
/// terminal `Done`/`Error` (client disconnect via `sse_tx.closed()`, a
/// failed `sse_tx.send`, or any early `return`), this records an
/// `outcome = "cancelled"` diagnostics summary instead of vanishing.
/// Terminal branches disarm it before breaking, so completed/errored
/// streams emit exactly one summary.
pub(crate) struct SseCancelGuard {
    diagnostics: Option<Arc<DiagnosticsSink>>,
    req_id: u64,
    request_id: String,
    model: String,
    endpoint: &'static str,
    started_at: Instant,
    armed: Cell<bool>,
    prompt_tokens: Cell<usize>,
    cached_tokens: Cell<usize>,
    completion_tokens: Cell<usize>,
    ttft_ms: Cell<Option<f64>>,
    last_tok_at: Cell<Option<Instant>>,
}

impl SseCancelGuard {
    pub(crate) fn new(
        diagnostics: Option<Arc<DiagnosticsSink>>,
        req_id: u64,
        endpoint: &'static str,
        started_at: Instant,
    ) -> Self {
        Self {
            diagnostics,
            req_id,
            request_id: fallback_request_id(req_id),
            model: String::new(),
            endpoint,
            started_at,
            armed: Cell::new(true),
            prompt_tokens: Cell::new(0),
            cached_tokens: Cell::new(0),
            completion_tokens: Cell::new(0),
            ttft_ms: Cell::new(None),
            last_tok_at: Cell::new(None),
        }
    }

    pub(crate) fn with_context(mut self, correlation_id: String, model: &str) -> Self {
        self.request_id = correlation_id;
        self.model = model.to_owned();
        self
    }

    pub(crate) fn disarm(&self) {
        self.armed.set(false);
    }

    pub(crate) fn note_prompt(&self, total: usize, cache: usize) {
        self.prompt_tokens.set(total);
        self.cached_tokens.set(cache);
    }

    pub(crate) fn note_token(&self, now: Instant) {
        let prev = self.completion_tokens.get();
        if prev == 0 && self.ttft_ms.get().is_none() {
            let ms = now.saturating_duration_since(self.started_at).as_secs_f64() * 1000.0;
            self.ttft_ms.set(Some(ms));
        }
        self.last_tok_at.set(Some(now));
        self.completion_tokens.set(prev + 1);
    }

    pub(crate) fn snapshot(&self) -> (usize, usize, usize, crate::scheduler::RequestTimings) {
        let wall_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;
        let ttft_ms = self.ttft_ms.get();
        let completion_tokens = self.completion_tokens.get();
        let decode_ms = match (ttft_ms, self.last_tok_at.get()) {
            (Some(ttft), Some(last)) if completion_tokens > 1 => Some(
                (last.saturating_duration_since(self.started_at).as_secs_f64() * 1000.0 - ttft)
                    .max(0.0),
            ),
            _ => None,
        };
        let timings = crate::scheduler::RequestTimings {
            ttft_ms,
            decode_ms,
            total_ms: wall_ms,
            restore_tier: "none",
            restore_reason: "none",
            ..crate::scheduler::RequestTimings::default()
        };
        (
            self.prompt_tokens.get(),
            self.cached_tokens.get(),
            completion_tokens,
            timings,
        )
    }
}

impl Drop for SseCancelGuard {
    fn drop(&mut self) {
        if self.armed.get() {
            let (prompt_tokens, cached_tokens, completion_tokens, timings) = self.snapshot();
            record_request_summary(
                &self.diagnostics,
                self.req_id,
                self.endpoint,
                true,
                "cancelled",
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                Some(&timings),
                RequestLogMeta {
                    correlation_id: Some(&self.request_id),
                    model: &self.model,
                    finish_reason: Some("cancel"),
                    error: None,
                    status: Some(200),
                },
            );
        }
    }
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
    /// `(used_pages << 32) | active_pages` in a single word, so a
    /// `/metrics` scrape can never observe a torn pair (new `used` with a
    /// stale, larger `active`). Every packed value satisfies
    /// `active <= used`; see `pack_kv_pages`.
    pub kv_used_active_pages: AtomicU64,
    pub kv_page_tokens: AtomicU64,
    pub ttft_seconds: PromHistogram,
    pub itl_seconds: PromHistogram,
    pub request_queue_time_seconds: PromHistogram,
    pub request_prefill_time_seconds: PromHistogram,
    pub request_decode_time_seconds: PromHistogram,
    /// Issue #30 restore phase (`restore_ms` on `RequestTimings`).
    pub forge_request_restore_time_seconds: PromHistogram,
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
            kv_used_active_pages: AtomicU64::new(0),
            kv_page_tokens: AtomicU64::new(128),
            ttft_seconds: PromHistogram::new(VLLM_TTFT_BUCKETS),
            itl_seconds: PromHistogram::new(VLLM_ITL_BUCKETS),
            request_queue_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_prefill_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_decode_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            forge_request_restore_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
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
    /// when the scheduler actually produced a first token.
    /// `forge_request_restore_time_seconds` uses `restore_ms` only when a
    /// restore was attempted (`restore_tier != "none"` and
    /// `restore_ms > 0.0`). A cancel before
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
        // Restore has no `Option` on `RequestTimings`: `restore_ms` is
        // 0.0 and `restore_tier` is `"none"` when restore was not
        // attempted, so gate on both to avoid fabricating zero samples.
        if timings.restore_ms > 0.0 && timings.restore_tier != "none" {
            self.forge_request_restore_time_seconds
                .observe_seconds(timings.restore_ms / 1000.0);
        }
    }

    // Pack `(used, active)` into one word, clamping both to 32 bits and
    // `active` to `used` (active pages are a subset of occupied pages).
    fn pack_kv_pages(used: u64, active: u64) -> u64 {
        let used = used.min(u64::from(u32::MAX)); (used << 32) | active.min(used)
    }
    fn unpack_kv_pages(packed: u64) -> (u64, u64) { (packed >> 32, packed & 0xFFFF_FFFF) }
    pub fn kv_pages_snapshot(&self) -> (u64, u64) {
        Self::unpack_kv_pages(self.kv_used_active_pages.load(Ordering::Relaxed))
    }
    fn kv_frac(&self, active_only: bool) -> f64 {
        let pool = self.kv_pool_pages.load(Ordering::Relaxed);
        if pool == 0 { return 0.0; }
        let (used, active) = self.kv_pages_snapshot();
        (if active_only { active.min(used) } else { used } as f64 / pool as f64).clamp(0.0, 1.0)
    }
    pub fn kv_cache_active_frac(&self) -> f64 { self.kv_frac(true) }
    pub fn kv_cache_usage_frac(&self) -> f64 { self.kv_frac(false) }

    pub fn kv_pool_tokens(&self, fallback_max_ctx: usize) -> usize {
        let (pool, page) = (self.kv_pool_pages.load(Ordering::Relaxed), self.kv_page_tokens.load(Ordering::Relaxed));
        if pool > 0 && page > 0 { (pool as usize).saturating_mul(page as usize) } else { fallback_max_ctx }
    }

    // CAS-replace the packed pair, so concurrent setters never publish
    // a torn `(used, active)` combination.
    fn replace_kv_pages(&self, update: impl Fn(u64, u64) -> (u64, u64)) {
        let mut current = self.kv_used_active_pages.load(Ordering::Relaxed);
        loop {
            let (used, active) = Self::unpack_kv_pages(current);
            let (new_used, new_active) = update(used, active);
            match self.kv_used_active_pages.compare_exchange_weak(
                current, Self::pack_kv_pages(new_used, new_active), Ordering::Relaxed, Ordering::Relaxed,
            ) { Ok(_) => return, Err(observed) => current = observed }
        }
    }
    /// Publish `(used_pages, active_pages)` in a single packed store.
    pub fn set_kv_pages_with_active(&self, used_pages: u64, active_pages: u64, pool_pages: u64, page_tokens: u64) {
        self.kv_pool_pages.store(pool_pages, Ordering::Relaxed);
        self.kv_page_tokens.store(page_tokens, Ordering::Relaxed);
        self.kv_used_active_pages.store(Self::pack_kv_pages(used_pages, active_pages), Ordering::Relaxed);
    }
    // Single-field setters retained for callers that update one side;
    // production now uses `set_kv_pages_with_active`.
    #[allow(dead_code)]
    pub fn set_kv_pages(&self, used_pages: u64, pool_pages: u64, page_tokens: u64) {
        self.kv_pool_pages.store(pool_pages, Ordering::Relaxed);
        self.kv_page_tokens.store(page_tokens, Ordering::Relaxed);
        self.replace_kv_pages(|_, active| (used_pages, active));
    }
    #[allow(dead_code)]
    pub fn set_kv_active_pages(&self, active_pages: u64) {
        self.replace_kv_pages(|used, _| (used, active_pages));
    }

    pub fn set_slots(&self, snaps: Vec<SlotSnapshot>) {
        if let Ok(mut guard) = self.slots.write() { *guard = snaps; }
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
#[path = "telemetry_tests.rs"]
mod tests;
