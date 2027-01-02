//! `/health`, `/v1/health`, `/metrics` (Prometheus exposition), and `/v1/models` handlers.

use super::telemetry::PromHistogram;
use super::HttpState;
use crate::cuda::vram_info;
use crate::engine::{DRAFT_GRAPH_CACHE_METRICS, GRAPH_CACHE_METRICS};
use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub(crate) const PROM_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

pub(crate) async fn health_handler(State(st): State<Arc<HttpState>>) -> Json<Value> {
    let m = &st.app.sched.metrics;
    // Live disk-KV view (process-wide telemetry shim over the KV core):
    // reported immediately, before the first request.
    let disk_kv_state = crate::radix::DiskKvTier::live_disk_kv_state()
        .map(|s| s.as_str())
        .unwrap_or("unavailable");
    let (free, total) = vram_info().unwrap_or((0, 0));
    let used_gb = (total.saturating_sub(free)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let free_gb = free as f64 / (1024.0 * 1024.0 * 1024.0);
    Json(json!({
        "status": "ok",
        "engine": "glimmer-forge",
        "model": m.model_name,
        "max_ctx": m.max_ctx,
        "max_slots": m.max_slots,
        "active_seqs": m.active_seqs.load(Ordering::Relaxed),
        "waiting_seqs": m.waiting_seqs.load(Ordering::Relaxed),
        "kv_pool_tokens": st.telemetry.kv_pool_tokens(m.max_ctx),
        "vram_used_gb": (used_gb * 100.0).round() / 100.0,
        "vram_free_gb": (free_gb * 100.0).round() / 100.0,
        "disk_kv_state": disk_kv_state,
        "disk_kv_scanned_files": crate::radix::DiskKvTier::live_scanned_files().unwrap_or(0),
        "disk_kv_indexed_bytes": crate::radix::DiskKvTier::live_indexed_bytes().unwrap_or(0).max(m.kv_disk_bytes.load(Ordering::Relaxed)),
    }))
}

pub(crate) async fn models_handler(State(st): State<Arc<HttpState>>) -> Json<Value> {
    let m = &st.app.sched.metrics;
    let kv_pool_tokens = st.telemetry.kv_pool_tokens(m.max_ctx);
    let modalities = if st.vision_enabled {
        json!(["text", "image"])
    } else {
        json!(["text"])
    };
    let mut data = Vec::with_capacity(st.app.aliases.len());
    for id in &st.app.aliases {
        data.push(json!({
            "id": id,
            "object": "model",
            "created": st.started_unix,
            "owned_by": "glimmer-forge",
            "max_model_len": m.max_ctx,
            "max_num_seqs": m.max_slots,
            "input_modalities": modalities,
            "kv_pool_tokens": kv_pool_tokens,
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

fn escape_label_value(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

fn fmt_le(v: f64) -> String {
    if v.fract() == 0.0 && v >= 1.0 {
        format!("{:.1}", v)
    } else {
        format!("{}", v)
    }
}

fn write_histogram(out: &mut String, name: &str, help: &str, model_label: &str, hist: &PromHistogram) {
    let _ = writeln!(out, "# HELP {} {}", name, help);
    let _ = writeln!(out, "# TYPE {} histogram", name);
    let (buckets, sum_secs, count) = hist.snapshot();
    for (le, c) in buckets {
        let _ = writeln!(
            out,
            "{}_bucket{{model_name=\"{}\",le=\"{}\"}} {}",
            name,
            model_label,
            fmt_le(le),
            c
        );
    }
    let _ = writeln!(
        out,
        "{}_bucket{{model_name=\"{}\",le=\"+Inf\"}} {}",
        name, model_label, count
    );
    let _ = writeln!(
        out,
        "{}_sum{{model_name=\"{}\"}} {:.6}",
        name, model_label, sum_secs
    );
    let _ = writeln!(
        out,
        "{}_count{{model_name=\"{}\"}} {}",
        name, model_label, count
    );
}

fn write_sample(out: &mut String, name: &str, mtype: &str, help: &str, label: Option<&str>, val: impl std::fmt::Display) {
    let _ = writeln!(out, "# HELP {} {}", name, help);
    let _ = writeln!(out, "# TYPE {} {}", name, mtype);
    match label {
        Some(lbl) => {
            let _ = writeln!(out, "{}{{model_name=\"{}\"}} {}", name, lbl, val);
        }
        None => {
            let _ = writeln!(out, "{} {}", name, val);
        }
    }
}

/// Emit `# HELP` / `# TYPE` once for `name`, before a multi-sample family.
fn write_labeled_series_header(out: &mut String, name: &str, mtype: &str, help: &str) {
    let _ = writeln!(out, "# HELP {} {}", name, help);
    let _ = writeln!(out, "# TYPE {} {}", name, mtype);
}

/// Emit one raw labeled sample; `labels` is already-escaped `k="v",k="v"`.
fn write_raw_labeled_sample(out: &mut String, name: &str, labels: &str, val: impl std::fmt::Display) {
    let _ = writeln!(out, "{}{{{}}} {}", name, labels, val);
}

pub(crate) fn render_prometheus(st: &HttpState, vram_free: usize, vram_total: usize) -> String {
    let m = &st.app.sched.metrics;
    let tel = &st.telemetry;
    let model_lbl = escape_label_value(&m.model_name);

    let running = m.active_seqs.load(Ordering::Relaxed);
    let waiting = m.waiting_seqs.load(Ordering::Relaxed);
    let kv_usage = tel.kv_cache_usage_frac();
    let kv_active = tel.kv_cache_active_frac();
    let prompt_toks = m.prompt_tokens_total.load(Ordering::Relaxed);
    let cached_toks = m.cached_tokens_total.load(Ordering::Relaxed);
    let gen_toks = m.gen_tokens_total.load(Ordering::Relaxed);

    let steps = m.spec_steps_total.load(Ordering::Relaxed);
    let acc = m.spec_accepted_total.load(Ordering::Relaxed);
    let avg_acc = if steps > 0 { acc as f64 / steps as f64 } else { 0.0 };
    let vram_used = vram_total.saturating_sub(vram_free);

    let mut out = String::with_capacity(4096);

    // Canonical vLLM gauges (no deprecated gpu_cache_usage_perc).
    write_sample(
        &mut out,
        "vllm:num_requests_running",
        "gauge",
        "Number of requests currently running on GPU.",
        Some(&model_lbl),
        running,
    );
    write_sample(
        &mut out,
        "vllm:num_requests_waiting",
        "gauge",
        "Number of requests waiting to be processed.",
        Some(&model_lbl),
        waiting,
    );
    write_sample(
        &mut out,
        "vllm:kv_cache_usage_perc",
        "gauge",
        "KV-cache occupancy fraction (max_global_pages - free_pages) / max_global_pages in [0, 1].",
        Some(&model_lbl),
        format!("{:.6}", kv_usage),
    );
    write_sample(
        &mut out,
        "forge_kv_cache_active_perc",
        "gauge",
        "Active-only KV-cache page fraction currently referenced by running sequences in [0, 1].",
        Some(&model_lbl),
        format!("{:.6}", kv_active),
    );

    // Canonical vLLM counters.
    write_sample(
        &mut out,
        "vllm:prefix_cache_queries_total",
        "counter",
        "Prefix cache queries, in terms of number of queried tokens.",
        Some(&model_lbl),
        prompt_toks,
    );
    write_sample(
        &mut out,
        "vllm:prefix_cache_hits_total",
        "counter",
        "Prefix cache hits, in terms of number of cached tokens.",
        Some(&model_lbl),
        cached_toks,
    );
    write_sample(
        &mut out,
        "vllm:prompt_tokens_total",
        "counter",
        "Number of prefill tokens processed.",
        Some(&model_lbl),
        prompt_toks,
    );
    write_sample(
        &mut out,
        "vllm:generation_tokens_total",
        "counter",
        "Number of generation tokens processed.",
        Some(&model_lbl),
        gen_toks,
    );

    // Canonical vLLM histograms.
    write_histogram(
        &mut out,
        "vllm:time_to_first_token_seconds",
        "Histogram of time to first token in seconds.",
        &model_lbl,
        &tel.ttft_seconds,
    );
    write_histogram(
        &mut out,
        "vllm:inter_token_latency_seconds",
        "Histogram of inter-token latency in seconds.",
        &model_lbl,
        &tel.itl_seconds,
    );
    write_histogram(
        &mut out,
        "vllm:request_queue_time_seconds",
        "Histogram of time spent in waiting phase for request.",
        &model_lbl,
        &tel.request_queue_time_seconds,
    );
    write_histogram(
        &mut out,
        "vllm:request_prefill_time_seconds",
        "Histogram of time spent in prefill phase for request.",
        &model_lbl,
        &tel.request_prefill_time_seconds,
    );
    write_histogram(
        &mut out,
        "vllm:request_decode_time_seconds",
        "Histogram of time spent in decode phase for request.",
        &model_lbl,
        &tel.request_decode_time_seconds,
    );
    write_histogram(
        &mut out,
        "forge_request_restore_time_seconds",
        "Histogram of time spent restoring a radix prefix for request.",
        &model_lbl,
        &tel.forge_request_restore_time_seconds,
    );

    // Forge-specific operational metrics.
    write_sample(
        &mut out,
        "forge_radix_evictions_total",
        "counter",
        "Total radix KV cache evictions.",
        None,
        m.radix_evictions_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_snap_evictions_total",
        "counter",
        "Total SWA snapshot evictions.",
        None,
        m.snap_evictions_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_hidraft_strips_total",
        "counter",
        "Total HiDraft snapshot strips.",
        None,
        m.hidraft_strips_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_radix_miss_no_snap_total",
        "counter",
        "Total radix prefix misses without a matching SWA snapshot.",
        None,
        m.radix_miss_no_snap_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_swa_snaps_count",
        "gauge",
        "Current count of stored SWA snapshots.",
        None,
        m.swa_snaps_count.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_swa_dflash_bytes",
        "gauge",
        "Total bytes held in SWA and DFlash snapshots.",
        None,
        m.swa_dflash_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_swa_dflash_budget_bytes",
        "gauge",
        "Configured host-RAM budget for SWA and DFlash snapshots.",
        None,
        m.swa_dflash_budget_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_hidraft_snap_bytes",
        "gauge",
        "Total bytes held in HiDraft snapshots.",
        None,
        m.hidraft_snap_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_hidraft_snap_budget_bytes",
        "gauge",
        "Configured host-RAM budget for HiDraft snapshots.",
        None,
        m.hidraft_snap_budget_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_vis_cache_bytes",
        "gauge",
        "Total bytes held in the vision embedding cache.",
        None,
        m.vis_cache_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_dflash_strips_total",
        "counter",
        "Total DFlash strips from snapshots.",
        None,
        m.dflash_strips_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_ram_spills_total",
        "counter",
        "Total KV blocks spilled to host RAM.",
        None,
        m.kv_ram_spills_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_ram_restores_total",
        "counter",
        "Total KV blocks restored from host RAM.",
        None,
        m.kv_ram_restores_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_ram_evictions_total",
        "counter",
        "Total KV blocks evicted from the host RAM tier.",
        None,
        m.kv_ram_evictions_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_ram_bytes",
        "gauge",
        "Current bytes held in the host RAM KV tier.",
        None,
        m.kv_ram_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_writes_total",
        "counter",
        "Total KV blocks written to the disk KV tier.",
        None,
        m.kv_disk_writes_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_restores_total",
        "counter",
        "Total KV blocks restored from the disk KV tier.",
        None,
        m.kv_disk_restores_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_errors_total",
        "counter",
        "Total KV disk tier errors.",
        None,
        m.kv_disk_errors_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_evictions_total",
        "counter",
        "Total KV records evicted from the disk KV tier.",
        None,
        m.kv_disk_evictions_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_dropped_total",
        "counter",
        "Total KV records dropped by the disk KV tier (writer drops and disk-cap evictions).",
        None,
        m.kv_disk_dropped_total.load(Ordering::Relaxed),
    );
    write_labeled_series_header(
        &mut out,
        "forge_kv_disk_drops_by_reason_total",
        "counter",
        "KV records dropped by the disk KV tier, split by reason and kind.",
    );
    for (reason_idx, reason) in crate::scheduler::DISK_DROP_REASON_NAMES.iter().enumerate() {
        for (kind_idx, kind) in crate::scheduler::DISK_DROP_KIND_NAMES.iter().enumerate() {
            write_raw_labeled_sample(
                &mut out,
                "forge_kv_disk_drops_by_reason_total",
                &format!(
                    "reason=\"{}\",kind=\"{}\"",
                    escape_label_value(reason),
                    escape_label_value(kind)
                ),
                m.kv_disk_drops_by_reason[reason_idx * 2 + kind_idx].load(Ordering::Relaxed),
            );
        }
    }
    // Bounded-label disk-tier gauges/counters (no req_id/prefix/page labels).
    write_sample(
        &mut out,
        "forge_kv_disk_pending_jobs",
        "gauge",
        "KV records currently pending in the disk KV tier writer queue.",
        None,
        m.kv_disk_pending_jobs.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_pending_bytes",
        "gauge",
        "Bytes currently pending in the disk KV tier writer queue.",
        None,
        m.kv_disk_pending_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_dropped_duplicate_total",
        "counter",
        "KV records dropped as duplicates of an already-durable disk record.",
        None,
        m.kv_disk_dropped_duplicate.load(Ordering::Relaxed),
    );
    write_labeled_series_header(
        &mut out,
        "forge_kv_disk_evictions_by_reason_total",
        "counter",
        "KV records evicted from the disk KV tier, split by reason and kind.",
    );
    for (reason_idx, reason) in crate::scheduler::DISK_DROP_REASON_NAMES.iter().enumerate() {
        for (kind_idx, kind) in crate::scheduler::DISK_DROP_KIND_NAMES.iter().enumerate() {
            write_raw_labeled_sample(
                &mut out,
                "forge_kv_disk_evictions_by_reason_total",
                &format!(
                    "reason=\"{}\",kind=\"{}\"",
                    escape_label_value(reason),
                    escape_label_value(kind)
                ),
                m.kv_disk_evictions_by_reason[reason_idx * 2 + kind_idx].load(Ordering::Relaxed),
            );
        }
    }
    // Prefer the live sink when diagnostics are enabled; otherwise use
    // the scheduler-mirrored counter (0 while diagnostics are off).
    let diag_dropped = match st.diagnostics.as_ref() {
        Some(sink) => sink.dropped_events(),
        None => m.diag_dropped_events.load(Ordering::Relaxed),
    };
    write_sample(
        &mut out,
        "forge_diag_dropped_events_total",
        "counter",
        "Diagnostics events dropped by the bounded diagnostics writer.",
        None,
        diag_dropped,
    );
    write_sample(
        &mut out,
        "forge_kv_disk_free_bytes",
        "gauge",
        "Free bytes on the disk KV tier volume, as last reported by the writer.",
        None,
        m.kv_disk_free_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_reserve_bytes",
        "gauge",
        "Free-space reserve (bytes) the disk KV tier defends on its volume.",
        None,
        m.kv_disk_reserve_bytes.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_kv_disk_bytes",
        "gauge",
        "Current bytes held in the disk KV tier.",
        None,
        m.kv_disk_bytes.load(Ordering::Relaxed),
    );
    // Live tier gauges: read directly from the tier registry so startup
    // state is visible before the scheduler syncs its stats.
    let live_state = crate::radix::DiskKvTier::live_disk_kv_state();
    let live_state_code = live_state.map_or(0, |s| match s.as_str() { "ready" => 1, "degraded" => 2, _ => 0 });
    write_sample(&mut out, "forge_kv_disk_state_code", "gauge", "Disk KV startup state code: 0 warming/not yet attached, 1 ready, 2 degraded.", None, live_state_code);
    write_sample(&mut out, "forge_kv_disk_warming", "gauge", "Disk KV tier is starting up (synchronous recovery has not signaled ready yet).", None, if live_state.is_some_and(|s| s.as_str() == "warming") { 1 } else { 0 });
    write_sample(&mut out, "forge_kv_disk_ready", "gauge", "Disk KV tier index is attached and ready.", None, if live_state.is_some_and(|s| s.as_str() == "ready") { 1 } else { 0 });
    write_sample(&mut out, "forge_kv_disk_degraded", "gauge", "Disk KV tier startup degraded.", None, if live_state.is_some_and(|s| s.as_str() == "degraded") { 1 } else { 0 });
    write_sample(&mut out, "forge_kv_disk_scanned_files", "gauge", "Disk KV namespace files indexed by startup recovery.", None, crate::radix::DiskKvTier::live_scanned_files().unwrap_or(0));
    write_sample(&mut out, "forge_kv_disk_indexed_bytes", "gauge", "Bytes indexed by the disk KV tier after startup recovery.", None, crate::radix::DiskKvTier::live_indexed_bytes().unwrap_or(0).max(m.kv_disk_bytes.load(Ordering::Relaxed)));
    write_sample(&mut out, "forge_kv_disk_free_bytes_live", "gauge", "Free bytes on the disk KV tier volume, live from the tier registry.", None, crate::radix::DiskKvTier::live_free_bytes().unwrap_or_else(|| m.kv_disk_free_bytes.load(Ordering::Relaxed)));
    write_sample(&mut out, "forge_kv_disk_reserve_bytes_live", "gauge", "Free-space reserve defended by the disk KV tier, live from the tier registry.", None, crate::radix::DiskKvTier::live_reserve_bytes().unwrap_or_else(|| m.kv_disk_reserve_bytes.load(Ordering::Relaxed)));
    write_sample(&mut out, "forge_kv_disk_orphan_bytes", "gauge", "Durable KV bytes outside the retained snapshot/pin/lease closure.", None, crate::radix::DiskKvTier::live_orphan_bytes().unwrap_or(0));
    write_sample(&mut out, "forge_kv_disk_retained_closure_bytes", "gauge", "Durable KV bytes retained in the live snapshot dependency closure.", None, crate::radix::DiskKvTier::live_retained_closure_bytes().unwrap_or(0));
    write_sample(&mut out, "forge_kv_snap_lineage_count", "gauge", "Distinct snapshot lineages currently retained.", None, crate::radix::DiskKvTier::live_snap_lineage_count().unwrap_or(0));
    write_labeled_series_header(&mut out, "forge_kv_restore_truncated_total", "counter", "Restores truncated to an earlier complete checkpoint, split by reason.");
    let trunc = crate::radix::DiskKvTier::live_restore_truncated_by_reason();
    let trunc_reasons = ["never_cached", "evicted_cap", "evicted_low_space", "corrupt", "in_flight", "invalid_closure", "none"];
    for reason in trunc_reasons {
        let v = trunc.iter().find(|(r, _)| r == reason).map_or(0, |(_, n)| *n);
        write_raw_labeled_sample(&mut out, "forge_kv_restore_truncated_total", &format!("reason=\"{}\"", reason), v);
    }
    write_labeled_series_header(&mut out, "forge_kv_restore_fallback_total", "counter", "Restore fallbacks to an earlier checkpoint, split by reason.");
    let fb = crate::radix::DiskKvTier::live_restore_fallback_by_reason();
    for reason in trunc_reasons {
        let v = fb.iter().find(|(r, _)| r == reason).map_or(0, |(_, n)| *n);
        write_raw_labeled_sample(&mut out, "forge_kv_restore_fallback_total", &format!("reason=\"{}\"", reason), v);
    }
    write_labeled_series_header(&mut out, "forge_kv_restore_eviction_miss_total", "counter", "Restore candidate misses attributed to an eviction/drop reason, split by reason.");
    let ev_miss = crate::radix::DiskKvTier::live_restore_eviction_miss_by_reason();
    let ev_miss_reasons = ["evicted_cap", "evicted_low_space", "explicit", "lineage_bound", "write_failed", "superseded"];
    for reason in ev_miss_reasons {
        let v = ev_miss.iter().find(|(r, _)| r == reason).map_or(0, |(_, n)| *n);
        write_raw_labeled_sample(&mut out, "forge_kv_restore_eviction_miss_total", &format!("reason=\"{}\"", reason), v);
    }
    write_labeled_series_header(&mut out, "forge_kv_restore_structural_stop_total", "counter", "Structural restore walks stopped before the full prompt, split by stop reason.");
    let stops = crate::radix::DiskKvTier::live_restore_structural_stop_by_reason();
    for reason in trunc_reasons {
        let v = stops.iter().find(|(r, _)| r == reason).map_or(0, |(_, n)| *n);
        write_raw_labeled_sample(&mut out, "forge_kv_restore_structural_stop_total", &format!("reason=\"{}\"", reason), v);
    }
    write_sample(&mut out, "forge_kv_delete_retry_total", "counter", "Durable record delete retries reconciled by the KV core.", None, crate::radix::DiskKvTier::live_delete_retry_total().unwrap_or(0));
    write_sample(
        &mut out,
        "forge_spec_steps_total",
        "counter",
        "Total speculative decoding verification steps.",
        None,
        steps,
    );
    write_sample(
        &mut out,
        "forge_spec_accepted_total",
        "counter",
        "Total speculative tokens accepted.",
        None,
        acc,
    );
    write_sample(
        &mut out,
        "forge_spec_avg_tok_per_step",
        "gauge",
        "Average accepted speculative tokens per verification step.",
        None,
        format!("{:.4}", avg_acc),
    );
    write_sample(
        &mut out,
        "forge_vram_used_bytes",
        "gauge",
        "GPU VRAM used in bytes.",
        None,
        vram_used,
    );
    write_sample(
        &mut out,
        "forge_vram_free_bytes",
        "gauge",
        "GPU VRAM free in bytes.",
        None,
        vram_free,
    );
    write_sample(
        &mut out,
        "forge_queue_wait_ms_last",
        "gauge",
        "Pure queue wait in milliseconds (excludes restore/allocation) for the most recently admitted request.",
        None,
        m.queue_wait_ms_last.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_json_guard_fallbacks_total",
        "counter",
        "Total full-vocab fallbacks triggered when the JSON guard excluded all top-k candidates.",
        None,
        m.json_guard_fallbacks_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_graph_cache_captures_total",
        "counter",
        "Total target decode CUDA graph captures.",
        None,
        GRAPH_CACHE_METRICS.captures_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_graph_cache_drops_total",
        "counter",
        "Total target decode CUDA graphs dropped from the cache.",
        None,
        GRAPH_CACHE_METRICS.drops_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_graph_cache_cap",
        "gauge",
        "Current target decode CUDA graph cache cap.",
        None,
        GRAPH_CACHE_METRICS.cap.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_graph_cache_size",
        "gauge",
        "Current number of cached target decode CUDA graphs.",
        None,
        GRAPH_CACHE_METRICS.size.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_draft_graph_cache_captures_total",
        "counter",
        "Total DFlash draft CUDA graph captures.",
        None,
        DRAFT_GRAPH_CACHE_METRICS.captures_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_draft_graph_cache_drops_total",
        "counter",
        "Total DFlash draft CUDA graphs dropped from the cache.",
        None,
        DRAFT_GRAPH_CACHE_METRICS.drops_total.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_draft_graph_cache_cap",
        "gauge",
        "Current DFlash draft CUDA graph cache cap.",
        None,
        DRAFT_GRAPH_CACHE_METRICS.cap.load(Ordering::Relaxed),
    );
    write_sample(
        &mut out,
        "forge_draft_graph_cache_size",
        "gauge",
        "Current number of cached DFlash draft CUDA graphs.",
        None,
        DRAFT_GRAPH_CACHE_METRICS.size.load(Ordering::Relaxed),
    );

    out
}

pub(crate) async fn metrics_handler(State(st): State<Arc<HttpState>>) -> Response {
    let (free, total) = vram_info().unwrap_or((0, 0));
    let body = render_prometheus(&st, free, total);
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, PROM_CONTENT_TYPE)],
        body,
    )
        .into_response()
}
