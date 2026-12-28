//! Lock-free Prometheus histograms, KV pool gauges, and slot snapshots
//! exposed by `/metrics` and `/slots`.

use serde::Serialize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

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
    pub kv_used_pages: AtomicU64,
    pub kv_page_tokens: AtomicU64,
    pub preemptions_total: AtomicU64,
    pub ttft_seconds: PromHistogram,
    pub itl_seconds: PromHistogram,
    pub request_queue_time_seconds: PromHistogram,
    pub request_prefill_time_seconds: PromHistogram,
    pub request_decode_time_seconds: PromHistogram,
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
            kv_used_pages: AtomicU64::new(0),
            kv_page_tokens: AtomicU64::new(128),
            preemptions_total: AtomicU64::new(0),
            ttft_seconds: PromHistogram::new(VLLM_TTFT_BUCKETS),
            itl_seconds: PromHistogram::new(VLLM_ITL_BUCKETS),
            request_queue_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_prefill_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            request_decode_time_seconds: PromHistogram::new(VLLM_REQ_TIME_BUCKETS),
            slots: RwLock::new(Vec::new()),
        }
    }

    pub fn kv_cache_usage_frac(&self) -> f64 {
        let pool = self.kv_pool_pages.load(Ordering::Relaxed);
        if pool == 0 {
            return 0.0;
        }
        let used = self.kv_used_pages.load(Ordering::Relaxed);
        (used as f64 / pool as f64).clamp(0.0, 1.0)
    }

    pub fn kv_pool_tokens(&self, fallback_max_ctx: usize) -> usize {
        let pool = self.kv_pool_pages.load(Ordering::Relaxed);
        let page = self.kv_page_tokens.load(Ordering::Relaxed);
        if pool > 0 && page > 0 {
            (pool as usize).saturating_mul(page as usize)
        } else {
            fallback_max_ctx
        }
    }

    pub fn set_kv_pages(&self, used_pages: u64, pool_pages: u64, page_tokens: u64) {
        self.kv_used_pages.store(used_pages, Ordering::Relaxed);
        self.kv_pool_pages.store(pool_pages, Ordering::Relaxed);
        self.kv_page_tokens.store(page_tokens, Ordering::Relaxed);
    }

    pub fn set_slots(&self, snaps: Vec<SlotSnapshot>) {
        if let Ok(mut guard) = self.slots.write() {
            *guard = snaps;
        }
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
