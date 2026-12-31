//! `forward_step*` entry points, CUDA graph capture/replay, and the eager
//! prefill pipeline.

use crate::cuda::{cudaMemcpyAsync, cuda_check, vram_info, DevBuf, Event, GraphExec, CUDA_MEMCPY_DEVICE_TO_HOST};
use crate::ffi::*;
use anyhow::{bail, Result};
use lru::LruCache;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use super::kv_groups::{detect_kv_group_size, with_group_table};
use super::GlimmerEngine;

use super::MAX_TOPK;

type GraphKey = (usize, usize, bool, i32, bool);

pub(crate) const GRAPH_MIN_FREE_BYTES: usize = 512 * 1024 * 1024;
/// Extra free VRAM above the floor required before a shrunken cache cap
/// grows again. Prevents cap oscillation around the shrink threshold.
pub(crate) const CACHE_CAP_GROW_HYSTERESIS_BYTES: usize = 256 * 1024 * 1024;
const CACHE_CAP_HIGH_VRAM_BYTES: usize = 1500 * 1024 * 1024;
const CACHE_CAP_LOW_VRAM_FLOOR: usize = 16;
const CACHE_CAP_HIGH_VRAM_FLOOR: usize = 32;

pub(crate) struct GraphCacheMetrics {
    pub captures_total: AtomicU64,
    pub drops_total: AtomicU64,
    pub cap: AtomicU64,
    pub size: AtomicU64,
}

impl GraphCacheMetrics {
    const fn new() -> Self {
        Self {
            captures_total: AtomicU64::new(0),
            drops_total: AtomicU64::new(0),
            cap: AtomicU64::new(0),
            size: AtomicU64::new(0),
        }
    }

    pub(crate) fn set_cap(&self, cap: usize) {
        self.cap.store(cap as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_capture(&self, cap: usize, size: usize) {
        self.captures_total.fetch_add(1, Ordering::Relaxed);
        self.cap.store(cap as u64, Ordering::Relaxed);
        self.size.store(size as u64, Ordering::Relaxed);
    }

    pub(crate) fn record_drop(&self, dropped: usize, size: usize) {
        if dropped > 0 {
            self.drops_total.fetch_add(dropped as u64, Ordering::Relaxed);
        }
        self.size.store(size as u64, Ordering::Relaxed);
    }
}

pub(crate) static GRAPH_CACHE_METRICS: GraphCacheMetrics = GraphCacheMetrics::new();
pub(crate) static DRAFT_GRAPH_CACHE_METRICS: GraphCacheMetrics = GraphCacheMetrics::new();

/// Pure cap/drop decision shared by the target decode graph cache and the
/// DFlash draft graph cache.
///
/// The cap shrinks when free VRAM falls below `min_free_bytes`, and recovers
/// toward `max_cap` in steps once free VRAM clears `min_free_bytes` by
/// `CACHE_CAP_GROW_HYSTERESIS_BYTES` (hysteresis prevents thrash around the
/// shrink threshold). When the cache is full, low VRAM halves it; otherwise
/// only one LRU slot is released for the new graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheRoomPlan {
    pub cap: usize,
    pub limited: bool,
    pub grew: bool,
    pub drop_to: Option<usize>,
}

pub(crate) fn plan_cache_room(
    cap: usize,
    max_cap: usize,
    live: usize,
    free_bytes: usize,
    min_free_bytes: usize,
) -> CacheRoomPlan {
    let max_cap = max_cap.max(1);
    let mut next_cap = cap.clamp(1, max_cap);
    let floor = if free_bytes >= CACHE_CAP_HIGH_VRAM_BYTES {
        CACHE_CAP_HIGH_VRAM_FLOOR
    } else {
        CACHE_CAP_LOW_VRAM_FLOOR
    }
    .min(max_cap);
    let target_floor = live.max(floor);
    let mut limited = false;
    if free_bytes < min_free_bytes && target_floor < next_cap {
        next_cap = target_floor.clamp(1, max_cap);
        limited = true;
    }
    let mut grew = false;
    let grow_at = min_free_bytes.saturating_add(CACHE_CAP_GROW_HYSTERESIS_BYTES);
    if free_bytes >= grow_at && next_cap < max_cap {
        let step = (max_cap / 4).max(1);
        next_cap = next_cap.saturating_add(step).min(max_cap);
        grew = true;
    }
    let drop_to = if live >= next_cap {
        if free_bytes < GRAPH_MIN_FREE_BYTES {
            Some(next_cap / 2)
        } else {
            Some(next_cap.saturating_sub(1))
        }
    } else {
        None
    };
    CacheRoomPlan {
        cap: next_cap,
        limited,
        grew,
        drop_to,
    }
}

struct GraphLruState {
    /// Order-only sidecar: LRU (front) -> MRU (back), `()` values. Capacity
    /// is unbounded: `put` must never evict tracking while
    /// `self.graphs` still holds the graph. Eviction is explicit in
    /// `drop_lru_graphs` / `graph_room`, so the two never diverge.
    order: LruCache<GraphKey, ()>,
    cap: usize,
    min_free: usize,
}

impl GraphLruState {
    fn new() -> Self {
        let cap = max_graphs();
        GRAPH_CACHE_METRICS.set_cap(cap);
        Self {
            order: LruCache::unbounded(),
            cap,
            min_free: GRAPH_MIN_FREE_BYTES,
        }
    }
}

/// Most decode graphs kept at once (`GLIMMER_MAX_GRAPHS`, default 64).
pub(super) fn max_graphs() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("GLIMMER_MAX_GRAPHS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(64).max(2)
    })
}

fn graph_lru_map() -> &'static Mutex<HashMap<usize, GraphLruState>> {
    static MAP: OnceLock<Mutex<HashMap<usize, GraphLruState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

impl GlimmerEngine {
    pub(crate) fn set_graph_min_free(&self, bytes: usize) {
        let mut map = graph_lru_map().lock().unwrap();
        let st = map.entry(self.stream.raw as usize).or_insert_with(GraphLruState::new);
        st.min_free = bytes;
    }

    fn touch_graph_lru(&self, key: GraphKey) -> usize {
        let mut map = graph_lru_map().lock().unwrap();
        let st = map.entry(self.stream.raw as usize).or_insert_with(GraphLruState::new);
        st.order.put(key, ());
        st.cap
    }

    /// Drop the least recently used decode graphs until `keep` remain.
    pub(crate) fn drop_lru_graphs(&mut self, keep: usize) -> Result<()> {
        let n = self.graphs.len();
        if n <= keep {
            return Ok(());
        }
        self.stream.sync()?;
        let before = vram_info()?.0;
        {
            let mut map = graph_lru_map().lock().unwrap();
            let st = map.entry(self.stream.raw as usize).or_insert_with(GraphLruState::new);
            // Drain LRU-first via `pop_lru`, dropping stale entries for
            // graphs no longer cached. Untracked graphs (never touched)
            // go last, in ascending `GraphKey` order, matching the prior
            // `tick == 0` tie-break. Survivors are re-`put` in order.
            let mut order: Vec<GraphKey> = Vec::with_capacity(st.order.len());
            while let Some((key, ())) = st.order.pop_lru() {
                order.push(key);
            }
            order.retain(|k| self.graphs.contains_key(k));
            let mut untracked: Vec<GraphKey> = self
                .graphs
                .keys()
                .copied()
                .filter(|k| !order.contains(k))
                .collect();
            untracked.sort_unstable();
            order.extend(untracked);
            let (dropped, kept) = order.split_at(n - keep);
            for k in dropped {
                self.graphs.remove(k);
            }
            for k in kept {
                st.order.put(*k, ());
            }
        }
        let after = vram_info()?.0;
        let dropped = n - keep;
        tracing::info!("graph cache: dropped {} of {} graphs, free VRAM {} -> {} MiB", dropped, n, before >> 20, after >> 20);
        GRAPH_CACHE_METRICS.record_drop(dropped, self.graphs.len());
        Ok(())
    }

    /// Drop every cached decode graph and its LRU tracking (e.g. before
    /// uploading parked vision weights). `cap` / `min_free` policy is
    /// preserved, so a `set_graph_min_free` reservation survives the trim.
    pub fn clear_graphs(&mut self) {
        let _ = self.stream.sync();
        let cleared = self.graphs.len();
        self.graphs.clear();
        let mut map = graph_lru_map().lock().unwrap();
        if let Some(st) = map.get_mut(&(self.stream.raw as usize)) {
            st.order.clear();
        }
        if cleared > 0 {
            tracing::info!("graph cache: cleared {} graphs", cleared);
            GRAPH_CACHE_METRICS.record_drop(cleared, 0);
        }
    }

    /// Make room for one more graph. Shrinks the cap under VRAM pressure,
    /// recovers it with hysteresis when VRAM frees up, and drops LRU graphs
    /// when full. The driver keeps the memory of dropped graphs for new ones
    /// instead of freeing it, so the cap bounds live graphs.
    fn graph_room(&mut self) -> Result<()> {
        let free = vram_info()?.0;
        let live = self.graphs.len();
        let (old_cap, plan) = {
            let mut map = graph_lru_map().lock().unwrap();
            let st = map.entry(self.stream.raw as usize).or_insert_with(GraphLruState::new);
            let old_cap = st.cap;
            let plan = plan_cache_room(st.cap, max_graphs(), live, free, st.min_free);
            st.cap = plan.cap;
            (old_cap, plan)
        };
        if plan.cap != old_cap {
            GRAPH_CACHE_METRICS.set_cap(plan.cap);
            if plan.limited {
                tracing::info!(
                    "graph cache: cap limited {} -> {} at {} graphs, free VRAM {} MiB",
                    old_cap, plan.cap, live, free >> 20
                );
            } else if plan.grew {
                tracing::info!(
                    "graph cache: cap recovered {} -> {} at {} graphs, free VRAM {} MiB",
                    old_cap, plan.cap, live, free >> 20
                );
            }
        }
        if let Some(keep) = plan.drop_to {
            self.drop_lru_graphs(keep)?;
        }
        Ok(())
    }

    pub(crate) fn enqueue_forward(&self, m: usize, max_kv_len: usize, logit_rows: usize) -> Result<()> {
        self.scratch.set_active_slot(0);
        self.enqueue_forward_with_taps(m, max_kv_len, logit_rows, false, m >= 16, 0, 0, 1, std::ptr::null(), false)
    }

    /// Detect if a batch is a single contiguous causal prefill chunk: one
    /// sequence, one page table (`page_off`), one SWA ring slot, no tree,
    /// with `pos` and `kv_pos` both consecutive and every row attending
    /// exactly the causal prefix (`kv_len == kv_pos + 1`).
    ///
    /// The `pos` / `kv_len` checks are load-bearing, not cosmetic: the
    /// prefill paths (`use_swa_stage` staging by local `t`, the
    /// `gqa16_prefill_v2` stage read by `k - stage_pos0`, FA8 chunking by
    /// `page_off_prefill`) all assume a single contiguous causal prefix.
    /// A batch with consecutive `kv_pos` and a shared `page_off`/`swa_slot`
    /// but non-consecutive `pos` or `kv_len != kv_pos + 1` (e.g. a
    /// multi-sequence decode batch whose per-sequence page tables / SWA
    /// slots happen to coincide) must NOT take that path. `decode_plain`
    /// is currently saved only by `page_off` strictly increasing across
    /// sequences (one or more global pages each) and unique SWA slots;
    /// do not rely on that alone.
    pub(crate) fn detect_causal_prefill(meta: &[TokenMeta]) -> (bool, i32, i32) {
        if meta.len() < 16 {
            return (false, 0, 0);
        }
        let m0 = meta[0];
        if m0.tree_base_kv >= 0 {
            return (false, 0, 0);
        }
        for (i, &tm) in meta.iter().enumerate() {
            if tm.tree_base_kv >= 0
                || tm.page_off != m0.page_off
                || tm.swa_slot != m0.swa_slot
                || tm.pos != m0.pos + i as i32
                || tm.kv_pos != m0.kv_pos + i as i32
                || tm.kv_len != tm.kv_pos + 1
            {
                return (false, 0, 0);
            }
        }
        (true, m0.page_off, m0.kv_pos)
    }

    /// Run the 52 transformer layers ONCE with `logit_rows == 0`, leaving
    /// `residual[0..m]` clean and unquantized for later `lm_head` slicing.
    /// Split from the chunked tail so a caller can re-slice the *same*
    /// residual with different partitions (Check A in
    /// `selftest/lm_head_chunk.rs`) without re-running the layers.
    /// `vis_buf` ownership stays with the caller: it is dropped after this
    /// returns, exactly as the pre-split chunked path did.
    pub(crate) fn forward_logit_rows0_once(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        capture_taps: bool,
        vis_embds_ptr: *const c_void,
    ) -> Result<()> {
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_batch {
            bail!("invalid batch size {} (max {})", m, self.scratch.max_batch);
        }
        let (is_causal_prefill, page_off_prefill, stage_pos0) =
            Self::detect_causal_prefill(meta);
        let kv_group_size = if is_causal_prefill {
            1
        } else {
            detect_kv_group_size(meta)
        };
        let grouped_meta = if kv_group_size < 0 { with_group_table(meta) } else { Vec::new() };
        let meta_rows = if kv_group_size < 0 { &grouped_meta[..] } else { meta };
        let eager_slot = self.pf_slot;
        if self.pf_used[eager_slot as usize] {
            if let Some(ev) = &self.pf_ev[eager_slot as usize] {
                ev.synchronize()?;
            }
        }
        self.scratch.set_active_slot(eager_slot);
        self.scratch.stage_inputs_async(
            eager_slot,
            bytemuck::cast_slice(tokens),
            bytemuck::cast_slice(meta_rows),
            bytemuck::cast_slice(page_table),
            self.stream.raw,
        )?;
        self.enqueue_forward_with_taps(
            m,
            max_kv_len,
            0,
            capture_taps,
            is_causal_prefill,
            page_off_prefill,
            stage_pos0,
            kv_group_size,
            vis_embds_ptr,
            false,
        )?;
        if self.pf_ev[eager_slot as usize].is_none() {
            self.pf_ev[eager_slot as usize] = Some(Event::new(false)?);
        }
        self.pf_ev[eager_slot as usize]
            .as_ref()
            .unwrap()
            .record(self.stream.raw)?;
        self.pf_used[eager_slot as usize] = true;
        self.pf_slot = eager_slot ^ 1;
        Ok(())
    }

    /// Run `enqueue_lm_head_slice` for each `(start, count)` in `slices`
    /// (in order, contiguous, each `1..=max_logit_rows`), D2H-ing and
    /// syncing after every slice before the next overwrites the shared
    /// `topk_ids`/`topk_vals` scratch. Replaces `residual` never: the
    /// slices only read `residual` and write `act_xq`/`logits_raw`/
    /// `topk_*`, so the same residual may be collected again with a
    /// different partition. On return, `last_topk_lse` holds the
    /// concatenated LSE values iff `need_lse`.
    ///
    /// Invariant for later `masked_topk_row` use: this function only
    /// updates `last_logits_raw_start`/`last_logits_raw_count` (per
    /// slice, ending on the last slice); it does not set
    /// `last_fwd_m`/`last_fwd_logit_rows`. Callers must set those two
    /// before invoking this if `masked_topk_row` will be used afterwards
    /// (see `forward_step_mixed_with_lse`, which sets them immediately
    /// before the chunked `collect_lm_head_slices` call).
    pub(crate) fn collect_lm_head_slices(
        &mut self,
        slices: &[(usize, usize)],
        total_m: usize,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        if total_m == 0 || slices.is_empty() {
            bail!("invalid lm_head slice collection for total_m {total_m}");
        }
        if need_lse {
            self.scratch.ensure_lse_scratch()?;
        }
        let mut expected_start = None;
        for &(start, cnt) in slices {
            if cnt == 0 || cnt > self.scratch.max_logit_rows {
                bail!(
                    "invalid lm_head slice count {} (max {})",
                    cnt,
                    self.scratch.max_logit_rows
                );
            }
            if start + cnt > total_m {
                bail!(
                    "invalid lm_head slice [{start}..{}] for total_m {total_m}",
                    start + cnt
                );
            }
            if let Some(prev_end) = expected_start {
                if start != prev_end {
                    bail!(
                        "lm_head slices not contiguous: expected start {prev_end}, got {start}"
                    );
                }
            }
            expected_start = Some(start + cnt);
        }
        let total_rows: usize = slices.iter().map(|&(_, cnt)| cnt).sum();
        let mut all_ids: Vec<i32> = Vec::with_capacity(total_rows * MAX_TOPK);
        let mut all_vals: Vec<f32> = Vec::with_capacity(total_rows * MAX_TOPK);
        self.last_topk_lse.clear();
        for &(start, cnt) in slices {
            self.enqueue_lm_head_slice(start, cnt, total_m, false, need_lse)?;
            let n_bytes = cnt * MAX_TOPK * 4;
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.topk_ids_host.ptr as *mut c_void,
                        self.scratch.topk_ids.ptr,
                        n_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream.raw,
                    ),
                    "topk_ids pinned D2H (chunked)",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        self.scratch.topk_vals_host.ptr as *mut c_void,
                        self.scratch.topk_vals.ptr,
                        n_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream.raw,
                    ),
                    "topk_vals pinned D2H (chunked)",
                )?;
                if need_lse {
                    let lse_host = self
                        .scratch
                        .topk_lse_host
                        .as_ref()
                        .expect("LSE host scratch not allocated")
                        .ptr as *mut c_void;
                    let lse_dev = self
                        .scratch
                        .topk_lse
                        .as_ref()
                        .expect("LSE device scratch not allocated")
                        .ptr;
                    cuda_check(
                        cudaMemcpyAsync(
                            lse_host,
                            lse_dev,
                            cnt * 4,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            self.stream.raw,
                        ),
                        "topk_lse pinned D2H (chunked)",
                    )?;
                }
            }
            // Sync before the next chunk overwrites topk_ids/vals.
            self.stream.sync()?;
            self.last_logits_raw_start = start;
            self.last_logits_raw_count = cnt;
            let ids_slice: &[i32] =
                bytemuck::cast_slice(&self.scratch.topk_ids_host.as_slice()[..n_bytes]);
            let vals_slice: &[f32] =
                bytemuck::cast_slice(&self.scratch.topk_vals_host.as_slice()[..n_bytes]);
            all_ids.extend_from_slice(ids_slice);
            all_vals.extend_from_slice(vals_slice);
            if need_lse {
                let lse_host = self
                    .scratch
                    .topk_lse_host
                    .as_ref()
                    .expect("LSE host scratch not allocated");
                let lse_slice: &[f32] =
                    bytemuck::cast_slice(&lse_host.as_slice()[..cnt * 4]);
                self.last_topk_lse.extend_from_slice(lse_slice);
            }
        }
        Ok((all_ids, all_vals))
    }

    /// Run a forward step with optional pre-computed vision embeddings (for negative token IDs `-1, -2, ...`)
    /// and explicit `need_lse` gating (DO_LSE=false when `need_lse == false`, zero logprob overhead).
    pub fn forward_step_mixed_with_lse(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        vis_embds_f16: Option<&[u16]>,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some());
        let t_start = if prof { Some(std::time::Instant::now()) } else { None };
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_batch {
            bail!("invalid batch size {} (max {})", m, self.scratch.max_batch);
        }
        if logit_rows > m {
            bail!("invalid logit_rows {} (batch {})", logit_rows, m);
        }
        // `logit_rows > max_logit_rows` is now the single-pass chunked
        // lm_head path (see below), not an error: the 52 layers run once
        // for all `m` tokens and only the lm_head/top-k tail is chunked.
        if need_lse {
            self.scratch.ensure_lse_scratch()?;
        }

        let vis_buf = if let Some(ve) = vis_embds_f16 {
            if !ve.is_empty() { Some(DevBuf::from_slice_async(ve, self.stream.raw)?) } else { None }
        } else {
            None
        };
        let vis_ptr = vis_buf.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());

        let (is_causal_prefill, page_off_prefill, stage_pos0) = Self::detect_causal_prefill(meta);
        let kv_group_size = if is_causal_prefill { 1 } else { detect_kv_group_size(meta) };
        if logit_rows > self.scratch.max_logit_rows {
            // Single-pass chunked lm_head (M = 65..=max_batch, zero extra
            // VRAM): run the 52 transformer layers ONCE with
            // `logit_rows == 0` so `residual[0..m]` stays clean, then
            // chunk only the lm_head/top-k tail over `logits_raw`
            // (`scratch.max_logit_rows` rows). Eager `pf_slot` staging,
            // not a CUDA Graph: graph
            // capture would need a fixed (M, kv_bucket) key and cannot
            // contain the per-chunk D2H/sync below, and at ~60 ms for 52
            // layers eager launch overhead is <0.5 ms.
            let mut slices = Vec::new();
            let mut start = m - logit_rows;
            while start < m {
                let cnt = (m - start).min(self.scratch.max_logit_rows);
                slices.push((start, cnt));
                start += cnt;
            }
            self.forward_logit_rows0_once(
                tokens,
                meta,
                page_table,
                max_kv_len,
                capture_taps,
                vis_ptr,
            )?;
            drop(vis_buf);
            self.last_fwd_m = m;
            self.last_fwd_logit_rows = logit_rows;
            return self.collect_lm_head_slices(&slices, m, need_lse);
        }
        let grouped_meta = if kv_group_size < 0 { with_group_table(meta) } else { Vec::new() };
        let meta_rows = if kv_group_size < 0 { &grouped_meta[..] } else { meta };
        let decode_graph_path = use_graph && m <= 128 && logit_rows == m && !is_causal_prefill && vis_ptr.is_null();
        let eager_slot: u8;
        if decode_graph_path {
            self.scratch.set_active_slot(0);
            self.scratch
                .tokens_dev
                .copy_from_host_async(bytemuck::cast_slice(tokens), self.stream.raw)?;
            self.scratch
                .meta_dev
                .copy_from_host_async(bytemuck::cast_slice(meta_rows), self.stream.raw)?;
            if !page_table.is_empty() {
                self.scratch
                    .page_tbl_dev
                    .copy_from_host_async(bytemuck::cast_slice(page_table), self.stream.raw)?;
            }
            eager_slot = 0;
        } else {
            eager_slot = self.pf_slot;
            if self.pf_used[eager_slot as usize] {
                if let Some(ev) = &self.pf_ev[eager_slot as usize] {
                    ev.synchronize()?;
                }
            }
            self.scratch.set_active_slot(eager_slot);
            self.scratch.stage_inputs_async(
                eager_slot,
                bytemuck::cast_slice(tokens),
                bytemuck::cast_slice(meta_rows),
                bytemuck::cast_slice(page_table),
                self.stream.raw,
            )?;
        }

        let t_staged = if prof { Some(std::time::Instant::now()) } else { None };
        if decode_graph_path {
            // Lean kv_bucket keeps n_splits minimal for short ctx (M=1=18.7ms, N=64=1,386 tok/s!)
            // while clamping >=16K to 16384 so 16K..1M shares ONE graph with zero re-compile stalls!
            let kv_bucket = if max_kv_len < 512 {
                256
            } else if max_kv_len <= 4096 {
                max_kv_len.next_power_of_two()
            } else if max_kv_len < 16384 {
                max_kv_len.div_ceil(4096) * 4096
            } else {
                16384
            };
            let key = (m, kv_bucket, capture_taps, kv_group_size, need_lse);
            let is_canonical_m = matches!(m, 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 40 | 48 | 56 | 64 | 80 | 96 | 112 | 128);
            if self.graphs.contains_key(&key) {
                self.graphs.get(&key).unwrap().launch(self.stream.raw)?;
                let _ = self.touch_graph_lru(key);
            } else if is_canonical_m {
                self.graph_room()?;
                let captured = GraphExec::capture(self.stream.raw, || {
                    self.enqueue_forward_with_taps(
                        m, kv_bucket, logit_rows, capture_taps, false, 0, 0, kv_group_size, std::ptr::null(), need_lse,
                    )
                });
                match captured {
                    Ok(g) => {
                        g.launch(self.stream.raw)?;
                        self.graphs.insert(key, g);
                        let cap = self.touch_graph_lru(key);
                        GRAPH_CACHE_METRICS.record_capture(cap, self.graphs.len());
                        let free_mib = vram_info().map(|(f, _)| f >> 20).unwrap_or(0);
                        tracing::info!(
                            "graph cache: captured m={} kv={} graphs={} cap={} free VRAM {} MiB",
                            m, kv_bucket, self.graphs.len(), cap, free_mib
                        );
                    }
                    Err(e) => {
                        tracing::warn!("graph capture failed ({}), dropping cached graphs and running this step without one", e);
                        self.drop_lru_graphs(0)?;
                        self.enqueue_forward_with_taps(
                            m, max_kv_len, logit_rows, capture_taps, is_causal_prefill, page_off_prefill, stage_pos0, kv_group_size, vis_ptr, need_lse,
                        )?;
                    }
                }
            } else {
                // Transient ramp-down batch size: run eagerly to avoid 150ms WDDM graph compile!
                self.enqueue_forward_with_taps(
                    m, max_kv_len, logit_rows, capture_taps, is_causal_prefill, page_off_prefill, stage_pos0, kv_group_size, vis_ptr, need_lse,
                )?;
            }
        } else {
            self.enqueue_forward_with_taps(
                m, max_kv_len, logit_rows, capture_taps, is_causal_prefill, page_off_prefill, stage_pos0, kv_group_size, vis_ptr, need_lse,
            )?;
            if !decode_graph_path {
                if self.pf_ev[eager_slot as usize].is_none() {
                    self.pf_ev[eager_slot as usize] = Some(Event::new(false)?);
                }
                self.pf_ev[eager_slot as usize].as_ref().unwrap().record(self.stream.raw)?;
                self.pf_used[eager_slot as usize] = true;
                self.pf_slot = eager_slot ^ 1;
            }
        }

        if logit_rows == 0 {
            self.last_fwd_m = m;
            self.last_fwd_logit_rows = 0;
            self.last_logits_raw_start = 0;
            self.last_logits_raw_count = 0;
            if !vis_ptr.is_null() {
                self.stream.sync()?;
            }
            drop(vis_buf);
            self.last_topk_lse.clear();
            return Ok((Vec::new(), Vec::new()));
        }
        let t_launched = if prof { Some(std::time::Instant::now()) } else { None };

        let n_elems = logit_rows * MAX_TOPK;
        let n_bytes = n_elems * 4;
        let lse_bytes = logit_rows * 4;
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.topk_ids_host.ptr as *mut c_void,
                    self.scratch.topk_ids.ptr,
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw,
                ),
                "topk_ids pinned D2H",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.topk_vals_host.ptr as *mut c_void,
                    self.scratch.topk_vals.ptr,
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw,
                ),
                "topk_vals pinned D2H",
            )?;
            if need_lse {
                let lse_host = self
                    .scratch
                    .topk_lse_host
                    .as_ref()
                    .expect("LSE host scratch not allocated")
                    .ptr as *mut c_void;
                let lse_dev = self
                    .scratch
                    .topk_lse
                    .as_ref()
                    .expect("LSE device scratch not allocated")
                    .ptr;
                cuda_check(
                    cudaMemcpyAsync(
                        lse_host,
                        lse_dev,
                        lse_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream.raw,
                    ),
                    "topk_lse pinned D2H",
                )?;
            }
        }
        let t_queued = if prof { Some(std::time::Instant::now()) } else { None };
        self.stream.sync()?;
        self.last_fwd_m = m;
        self.last_fwd_logit_rows = logit_rows;
        self.last_logits_raw_start = m - logit_rows;
        self.last_logits_raw_count = logit_rows;
        let t_synced = if prof { Some(std::time::Instant::now()) } else { None };
        drop(vis_buf);
        if let (Some(ts), Some(tst), Some(tl), Some(tq), Some(tsy)) = (t_start, t_staged, t_launched, t_queued, t_synced) {
            eprintln!(
                "PROF_FWD m={} kv={} graph={} staged_ms={:.3} launch_ms={:.3} d2hq_ms={:.3} sync_ms={:.3} total_ms={:.3}",
                m, max_kv_len, decode_graph_path,
                (tst - ts).as_secs_f64() * 1000.0,
                (tl - tst).as_secs_f64() * 1000.0,
                (tq - tl).as_secs_f64() * 1000.0,
                (tsy - tq).as_secs_f64() * 1000.0,
                (tsy - ts).as_secs_f64() * 1000.0,
            );
        }

        let ids_slice: &[i32] = bytemuck::cast_slice(&self.scratch.topk_ids_host.as_slice()[..n_bytes]);
        let vals_slice: &[f32] = bytemuck::cast_slice(&self.scratch.topk_vals_host.as_slice()[..n_bytes]);
        self.last_topk_lse.clear();
        if need_lse {
            let lse_host = self
                .scratch
                .topk_lse_host
                .as_ref()
                .expect("LSE host scratch not allocated");
            let lse_slice: &[f32] = bytemuck::cast_slice(&lse_host.as_slice()[..lse_bytes]);
            self.last_topk_lse.extend_from_slice(lse_slice);
        }
        Ok((ids_slice.to_vec(), vals_slice.to_vec()))
    }

    pub fn forward_step_mixed(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        vis_embds_f16: Option<&[u16]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, vis_embds_f16, false,
        )
    }

    /// Single-pass forward producing logits for *every* token
    /// (`logit_rows == tokens.len()`), eager (no CUDA Graph). When
    /// `tokens.len() > scratch.max_logit_rows` the 52 layers still run
    /// once and only the `lm_head`/top-k tail is chunked over the
    /// `scratch.max_logit_rows`-row `logits_raw` scratch (see
    /// `forward_step_mixed_with_lse` /
    /// `enqueue_lm_head_slice`); at or below `max_logit_rows` this is
    /// exactly the existing single-tail path. Callers that may take the
    /// graph path for `M <= 64` should keep using
    /// `forward_step_ex_with_lse` there.
    pub fn forward_step_all_logits(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        capture_taps: bool,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens,
            meta,
            page_table,
            max_kv_len,
            tokens.len(),
            false,
            capture_taps,
            None,
            need_lse,
        )
    }

    pub fn forward_step_ex_with_lse(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, None, need_lse,
        )
    }

    pub fn forward_step_ex(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, None, false,
        )
    }

    pub fn forward_step(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_ex(tokens, meta, page_table, max_kv_len, logit_rows, use_graph, false)
    }

}

#[cfg(test)]
mod tests {
    use super::GlimmerEngine;
    use crate::ffi::TokenMeta;

    fn row(pos: i32, kv_pos: i32, kv_len: i32, page_off: i32, swa_slot: i32) -> TokenMeta {
        TokenMeta {
            pos,
            kv_pos,
            kv_len,
            page_off,
            swa_slot,
            tree_base_kv: -1,
            tree_mask: 0,
        }
    }

    /// Single-sequence causal prefix (the `lm_head_chunk` / prefill shape).
    fn causal_chunk(start: i32, n: usize) -> Vec<TokenMeta> {
        (0..n as i32)
            .map(|i| row(start + i, start + i, start + i + 1, 0, 0))
            .collect()
    }

    #[test]
    fn detect_causal_prefill_accepts_single_sequence_prefix() {
        assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(0, 72)), (true, 0, 0));
        // Continuation chunk away from position 0: stage_pos0 must be kv_pos.
        assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(100, 32)), (true, 0, 100));
    }

    #[test]
    fn detect_causal_prefill_rejects_below_16_and_tree() {
        assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(0, 15)), (false, 0, 0));
        let mut meta = causal_chunk(0, 32);
        meta[7].tree_base_kv = 0;
        assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
    }

    #[test]
    fn detect_causal_prefill_rejects_decode_plain_shape_at_m72() {
        // `decode_plain`: one token per sequence, `pos == kv_pos == j`
        // (consecutive — the trap), `kv_len == kv_pos + 1`, but a distinct
        // `page_off` (flat page-table offset) and `swa_slot` per sequence.
        let meta: Vec<TokenMeta> = (0..72i32)
            .map(|j| row(j, j, j + 1, j, j))
            .collect();
        assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
    }

    #[test]
    fn detect_causal_prefill_rejects_shared_slot_with_pos_gap() {
        // Shared page_off/swa_slot and consecutive kv_pos, but `pos` jumps:
        // not one contiguous chunk (RoPE positions would be wrong).
        let mut meta = causal_chunk(0, 32);
        meta[16].pos = 100;
        assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
    }

    #[test]
    fn detect_causal_prefill_rejects_shared_slot_with_history_kv_len() {
        // Shared page_off/swa_slot and consecutive pos/kv_pos, but rows
        // attend history beyond the causal prefix (`kv_len != kv_pos + 1`).
        let mut meta = causal_chunk(0, 32);
        meta[16].kv_len = 100;
        assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
    }

    #[test]
    fn detect_causal_prefill_rejects_kv_pos_gap() {
        let mut meta = causal_chunk(0, 32);
        meta[16].kv_pos = 17;
        meta[16].kv_len = 18;
        assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
    }

    #[test]
    fn cache_cap_shrinks_under_vram_pressure_and_recovers_with_hysteresis() {
        use super::{
            plan_cache_room, CACHE_CAP_GROW_HYSTERESIS_BYTES, GRAPH_MIN_FREE_BYTES,
        };
        const MIB: usize = 1024 * 1024;
        let min_free = GRAPH_MIN_FREE_BYTES;
        let grow_at = min_free + CACHE_CAP_GROW_HYSTERESIS_BYTES;

        // Plenty of VRAM at max cap: no shrink, no grow, no drop.
        let p = plan_cache_room(64, 64, 10, 1024 * MIB, min_free);
        assert_eq!((p.cap, p.limited, p.grew, p.drop_to), (64, false, false, None));

        // Low VRAM shrinks to the max(live, floor) cap (floor 16 below 1500 MiB).
        let p = plan_cache_room(64, 64, 10, 400 * MIB, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (16, true, false));
        let p = plan_cache_room(64, 64, 40, 400 * MIB, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (40, true, false));

        // Hysteresis band: free >= min_free but < grow_at keeps the shrunk cap.
        assert!(min_free < grow_at);
        let p = plan_cache_room(32, 64, 10, min_free, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (32, false, false));
        let p = plan_cache_room(32, 64, 10, grow_at - 1, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (32, false, false));

        // At/above grow_at the cap recovers in steps of max_cap/4 up to max_cap.
        let p = plan_cache_room(32, 64, 10, grow_at, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (48, false, true));
        let p = plan_cache_room(48, 64, 10, grow_at, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (64, false, true));
        let p = plan_cache_room(64, 64, 10, grow_at, min_free);
        assert_eq!((p.cap, p.limited, p.grew), (64, false, false));

        // Full cache drops one at healthy VRAM, halves under the 512 MiB floor.
        let p = plan_cache_room(64, 64, 64, 1024 * MIB, min_free);
        assert_eq!(p.drop_to, Some(63));
        let p = plan_cache_room(16, 64, 16, 400 * MIB, min_free);
        assert_eq!(p.drop_to, Some(8));

        // DFlash draft cache uses the same policy with its 32-graph max.
        let p = plan_cache_room(32, 32, 4, 400 * MIB, min_free);
        assert_eq!((p.cap, p.limited), (16, true));
        let p = plan_cache_room(16, 32, 4, grow_at, min_free);
        assert_eq!((p.cap, p.grew), (24, true));
        let p = plan_cache_room(24, 32, 4, grow_at, min_free);
        assert_eq!((p.cap, p.grew), (32, true));
        let p = plan_cache_room(32, 32, 32, 1024 * MIB, min_free);
        assert_eq!(p.drop_to, Some(31));
        let p = plan_cache_room(32, 32, 32, 400 * MIB, min_free);
        assert_eq!(p.drop_to, Some(16));
    }
}
