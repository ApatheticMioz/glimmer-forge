//! `/health`, `/v1/health`, `/metrics`, and `/v1/models` handlers.

use crate::cuda::vram_info;
use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use super::AppState;
use crate::scheduler::ServerMetrics;

pub(crate) async fn health_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let (free, total) = vram_info().unwrap_or((0, 0));
    let used_gb = (total.saturating_sub(free)) as f64 / (1024.0 * 1024.0 * 1024.0);
    let free_gb = free as f64 / (1024.0 * 1024.0 * 1024.0);
    Json(json!({
        "status": "ok",
        "engine": "glimmer-forge",
        "model": st.sched.metrics.model_name,
        "max_ctx": st.sched.metrics.max_ctx,
        "max_slots": st.sched.metrics.max_slots,
        "active_seqs": st.sched.metrics.active_seqs.load(Ordering::Relaxed),
        "vram_used_gb": (used_gb * 100.0).round() / 100.0,
        "vram_free_gb": (free_gb * 100.0).round() / 100.0,
    }))
}

pub(crate) async fn models_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let mut data = Vec::with_capacity(st.aliases.len());
    for id in &st.aliases {
        data.push(json!({
            "id": id,
            "object": "model",
            "created": 1766400000,
            "owned_by": "glimmer-forge",
            "max_model_len": st.sched.metrics.max_ctx,
        }));
    }
    Json(json!({ "object": "list", "data": data }))
}

pub(crate) async fn metrics_json_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
    let m = &st.sched.metrics;
    let (free, total) = vram_info().unwrap_or((0, 0));
    let steps = m.spec_steps_total.load(Ordering::Relaxed);
    let acc = m.spec_accepted_total.load(Ordering::Relaxed);
    let avg_acc = if steps > 0 { acc as f64 / steps as f64 } else { 0.0 };
    Json(json!({
        "requests_total": m.requests_total.load(Ordering::Relaxed),
        "active_seqs": m.active_seqs.load(Ordering::Relaxed),
        "waiting_seqs": m.waiting_seqs.load(Ordering::Relaxed),
        "prompt_tokens_total": m.prompt_tokens_total.load(Ordering::Relaxed),
        "cached_tokens_total": m.cached_tokens_total.load(Ordering::Relaxed),
        "gen_tokens_total": m.gen_tokens_total.load(Ordering::Relaxed),
        "spec_avg_tok_per_step": (avg_acc * 100.0).round() / 100.0,
        "spec_steps_total": steps,
        "spec_accepted_total": acc,
        "vram_used_mib": total.saturating_sub(free) / (1024 * 1024),
        "vram_free_mib": free / (1024 * 1024),
    }))
}

/// Prometheus text with vLLM's metric names, so dashboards that read vLLM work unchanged.
/// The former JSON body is at `/metrics.json`.
pub(crate) async fn metrics_handler(State(st): State<Arc<AppState>>) -> impl axum::response::IntoResponse {
    let (free, total) = vram_info().unwrap_or((0, 0));
    (
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        prometheus_text(&st.sched.metrics, total.saturating_sub(free) as u64, free as u64),
    )
}

fn prometheus_text(m: &ServerMetrics, vram_used: u64, vram_free: u64) -> String {
    use std::fmt::Write as _;
    let n = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
    let secs = |a: &std::sync::atomic::AtomicU64| n(a) as f64 / 1e6;
    let model = m.model_name.replace('\\', "\\\\").replace('"', "\\\"");
    let (prompt, cached, firsts) = (n(&m.prompt_tokens_total), n(&m.cached_tokens_total), n(&m.first_tokens_total));
    let mut out = String::with_capacity(4096);
    let mut one = |name: &str, kind: &str, v: String| {
        let _ = write!(out, "# TYPE {name} {kind}\n{name}{{model_name=\"{model}\"}} {v}\n");
    };
    one("vllm:num_requests_running", "gauge", n(&m.active_seqs).to_string());
    one("vllm:num_requests_waiting", "gauge", n(&m.waiting_seqs).to_string());
    one("vllm:prompt_tokens_total", "counter", prompt.to_string());
    one("vllm:prompt_tokens_cached_total", "counter", cached.to_string());
    one("vllm:prefix_cache_queries_total", "counter", prompt.to_string());
    one("vllm:prefix_cache_hits_total", "counter", cached.to_string());
    one("vllm:generation_tokens_total", "counter", n(&m.gen_tokens_total).to_string());
    one("forge:requests_total", "counter", n(&m.requests_total).to_string());
    one("forge:spec_steps_total", "counter", n(&m.spec_steps_total).to_string());
    one("forge:spec_accepted_tokens_total", "counter", n(&m.spec_accepted_total).to_string());
    one("forge:vram_used_bytes", "gauge", vram_used.to_string());
    one("forge:vram_free_bytes", "gauge", vram_free.to_string());
    for (name, sum) in [
        ("vllm:time_to_first_token_seconds", secs(&m.ttft_us_total).to_string()),
        ("vllm:request_prefill_time_seconds", secs(&m.prefill_us_total).to_string()),
        ("vllm:request_prefill_kv_computed_tokens", n(&m.prefill_computed_tokens_total).to_string()),
    ] {
        let _ = write!(
            out,
            "# TYPE {name} summary\n{name}_sum{{model_name=\"{model}\"}} {sum}\n{name}_count{{model_name=\"{model}\"}} {firsts}\n"
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU64;

    #[test]
    fn prometheus_text_uses_vllm_names() {
        let a = AtomicU64::new;
        let m = ServerMetrics {
            requests_total: a(3), active_seqs: a(1), waiting_seqs: a(2), prompt_tokens_total: a(5000),
            cached_tokens_total: a(1000), gen_tokens_total: a(700), spec_steps_total: a(200),
            spec_accepted_total: a(690), first_tokens_total: a(2), ttft_us_total: a(2_500_000),
            prefill_us_total: a(2_000_000), prefill_computed_tokens_total: a(4000),
            max_ctx: 1, max_slots: 8, model_name: "m\"x".into(),
        };
        let t = prometheus_text(&m, 10, 20);
        for want in [
            "vllm:generation_tokens_total{model_name=\"m\\\"x\"} 700\n",
            "vllm:num_requests_running{model_name=\"m\\\"x\"} 1\n",
            "vllm:prompt_tokens_cached_total{model_name=\"m\\\"x\"} 1000\n",
            "vllm:time_to_first_token_seconds_sum{model_name=\"m\\\"x\"} 2.5\n",
            "vllm:request_prefill_time_seconds_sum{model_name=\"m\\\"x\"} 2\n",
            "vllm:request_prefill_kv_computed_tokens_sum{model_name=\"m\\\"x\"} 4000\n",
            "vllm:request_prefill_time_seconds_count{model_name=\"m\\\"x\"} 2\n",
        ] {
            assert!(t.contains(want), "missing {want}");
        }
        assert!(t.lines().all(|l| l.starts_with('#') || l.split_whitespace().count() == 2));
    }
}
