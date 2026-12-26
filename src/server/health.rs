//! `/health`, `/v1/health`, `/metrics`, and `/v1/models` handlers.

use crate::cuda::vram_info;
use axum::extract::State;
use axum::Json;
use serde_json::{json, Value};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use super::AppState;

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

pub(crate) async fn metrics_handler(State(st): State<Arc<AppState>>) -> Json<Value> {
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
