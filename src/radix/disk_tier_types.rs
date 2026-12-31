//! Public accounting/outcome types shared by the disk KV tier.
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;
use std::path::PathBuf;
use anyhow::{Context, Result};
pub(super) fn kind_index(is_snap: bool) -> usize { if is_snap { 1 } else { 0 } }
/// Why a write was dropped, or why an eviction was charged. `QueueFullJobs`
/// is the bounded job channel being full; `QueueFullBytes` is the
/// `MAX_PENDING_BYTES` pending-byte budget being exceeded. The two are
/// distinct so job-count pressure is never conflated with byte pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiskDropReason { LowSpace, CapFull, Oversize, IoError, QueueFullJobs, QueueFullBytes, Closed }
impl DiskDropReason {
    #[allow(dead_code)] // Wave 1B surfaces these names in acks / metrics.
    pub fn as_str(self) -> &'static str {
        match self { Self::LowSpace => "low_space", Self::CapFull => "cap_full", Self::Oversize => "oversize", Self::IoError => "io_error", Self::QueueFullJobs => "queue_full_jobs", Self::QueueFullBytes => "queue_full_bytes", Self::Closed => "closed" }
    }
    pub fn as_index(self) -> usize { match self { Self::LowSpace => 0, Self::CapFull => 1, Self::Oversize => 2, Self::IoError => 3, Self::QueueFullJobs => 4, Self::QueueFullBytes => 5, Self::Closed => 6 } }
    pub fn is_unrecoverable(self) -> bool { matches!(self, Self::Oversize | Self::Closed | Self::IoError) }
    pub const COUNT: usize = 7;
}

/// Warm-up lifecycle of a `DiskKvTier`. `Warming` means the namespace lock
/// and free/reserve gauges are bound but the header scan / warm reconcile
/// is still running on the background thread; lookups miss and writes are
/// deferred by the writer until the index attaches atomically.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskKvState {
    Warming,
    Ready,
    Degraded,
}
impl DiskKvState {
    pub fn as_str(self) -> &'static str {
        match self { Self::Warming => "warming", Self::Ready => "ready", Self::Degraded => "degraded" }
    }
    fn from_code(code: u8) -> Self {
        match code { 1 => Self::Ready, 2 => Self::Degraded, _ => Self::Warming }
    }
    fn code(self) -> u8 { match self { Self::Warming => 0, Self::Ready => 1, Self::Degraded => 2 } }
}

/// Shared warm-up state for one tier. Atomics drive `/health` and `/metrics`
/// while warming; a condvar lets the writer thread and `wait_ready` callers
/// block until the scanned index attaches (or the warm-up degrades).
pub type DiscoveredSnapshot = (Vec<super::DiscoveredBlock>, Vec<u64>, u64);

pub struct WarmupShared {
    pub state: AtomicU8,
    pub scanned_files: Arc<AtomicU64>,
    pub indexed_bytes: Arc<AtomicU64>,
    pub free_bytes: Arc<AtomicU64>,
    pub reserve_bytes: Arc<AtomicU64>,
    discovered: Mutex<Option<DiscoveredSnapshot>>,
    discovered_pending: AtomicBool,
    gate: Mutex<()>,
    cond: Condvar,
}
#[allow(dead_code)]
impl WarmupShared {
    pub fn new() -> Self {
        Self { state: AtomicU8::new(DiskKvState::Warming.code()),
            scanned_files: Arc::new(AtomicU64::new(0)), indexed_bytes: Arc::new(AtomicU64::new(0)),
            free_bytes: Arc::new(AtomicU64::new(0)), reserve_bytes: Arc::new(AtomicU64::new(0)),
            discovered: Mutex::new(None), discovered_pending: AtomicBool::new(false), gate: Mutex::new(()), cond: Condvar::new() }
    }
    pub fn disk_kv_state(&self) -> DiskKvState { DiskKvState::from_code(self.state.load(Ordering::SeqCst)) }
    pub fn is_warming(&self) -> bool { self.disk_kv_state() == DiskKvState::Warming }
    pub fn is_ready(&self) -> bool { self.disk_kv_state() == DiskKvState::Ready }
    pub fn mark_ready(&self, blocks: Vec<super::DiscoveredBlock>, snaps: Vec<u64>, used: u64, files: u64, ready: bool) {
        self.scanned_files.store(files, Ordering::SeqCst);
        self.indexed_bytes.store(used, Ordering::SeqCst);
        *self.discovered.lock().unwrap_or_else(|e| e.into_inner()) = Some((blocks, snaps, used));
        self.discovered_pending.store(true, Ordering::Release);
        self.state.store(if ready { DiskKvState::Ready.code() } else { DiskKvState::Degraded.code() }, Ordering::SeqCst);
        self.cond.notify_all();
    }
    pub fn mark_degraded(&self) {
        self.state.store(DiskKvState::Degraded.code(), Ordering::SeqCst);
        self.cond.notify_all();
    }
    /// Promote a `Degraded` tier to `Ready` after journal recovery succeeds.
    /// Leaves the discovered snapshot / pending flag untouched so a pending
    /// attach is still consumed exactly once by `take_discovered`.
    pub fn promote_ready(&self) {
        if self.disk_kv_state() == DiskKvState::Degraded {
            self.state.store(DiskKvState::Ready.code(), Ordering::SeqCst);
            self.cond.notify_all();
        }
    }
    /// Clear only the pending flag (leaving the discovered snapshot peekable
    /// via `discovered()`), for the synchronous open whose caller already
    /// received the discovered blocks/snaps directly.
    pub fn clear_discovered_pending(&self) {
        self.discovered_pending.store(false, Ordering::Release);
    }
    fn wait_completion(&self) -> DiskKvState {
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        while self.is_warming() {
            gate = self.cond.wait(gate).unwrap_or_else(|e| e.into_inner());
        }
        self.disk_kv_state()
    }
    /// Block until warm-up finishes; `true` only when it reached `Ready`.
    pub fn wait_ready(&self) -> bool { self.wait_completion() == DiskKvState::Ready }
    pub fn wait_ready_timeout(&self, timeout: Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        while self.is_warming() {
            let now = std::time::Instant::now();
            if now >= deadline { return false; }
            let (g, wait) = self.cond.wait_timeout(gate, deadline - now).unwrap_or_else(|e| e.into_inner());
            gate = g;
            if wait.timed_out() && self.is_warming() { return false; }
        }
        self.disk_kv_state() == DiskKvState::Ready
    }
    pub fn discovered(&self) -> Option<DiscoveredSnapshot> {
        self.discovered.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
    pub fn take_discovered(&self) -> Option<DiscoveredSnapshot> {
        if !self.discovered_pending.load(Ordering::Acquire) {
            return None;
        }
        // Lock and take the snapshot *before* clearing the pending flag, so
        // a concurrent caller cannot observe pending=false while the snapshot
        // is still present (or vice versa). Clear only when a snapshot was
        // actually consumed.
        let snapshot = std::mem::take(&mut *self.discovered.lock().unwrap_or_else(|e| e.into_inner()));
        if snapshot.is_some() {
            self.discovered_pending.store(false, Ordering::Release);
        }
        snapshot
    }
}
impl Default for WarmupShared { fn default() -> Self { Self::new() } }

/// Process-wide view of the most recently registered tier, so `/health`
/// and `/metrics` (which only see scheduler metrics) can report live
/// warm-up state. Production runs one tier; tests register/unregister
/// per tier and `Drop` only clears the registry for the same `Arc`.
pub static LIVE_DISK_KV: Mutex<Option<Arc<WarmupShared>>> = Mutex::new(None);
fn live_with<T>(f: impl Fn(&WarmupShared) -> T) -> Option<T> {
    LIVE_DISK_KV.lock().ok().and_then(|guard| guard.as_ref().map(|shared| f(shared)))
}
pub fn register_live(warmup: &Arc<WarmupShared>) {
    if let Ok(mut guard) = LIVE_DISK_KV.lock() { *guard = Some(warmup.clone()); }
}
pub fn unregister_live(warmup: &Arc<WarmupShared>) {
    if let Ok(mut guard) = LIVE_DISK_KV.lock() {
        if guard.as_ref().is_some_and(|stored| Arc::ptr_eq(stored, warmup)) { *guard = None; }
    }
}
pub fn live_disk_kv_state() -> Option<DiskKvState> { live_with(|s| s.disk_kv_state()) }
pub fn live_scanned_files() -> Option<u64> { live_with(|s| s.scanned_files.load(Ordering::SeqCst)) }
pub fn live_indexed_bytes() -> Option<u64> { live_with(|s| s.indexed_bytes.load(Ordering::SeqCst)) }
pub fn live_free_bytes() -> Option<u64> { live_with(|s| s.free_bytes.load(Ordering::SeqCst)) }
pub fn live_reserve_bytes() -> Option<u64> { live_with(|s| s.reserve_bytes.load(Ordering::SeqCst)) }

pub(super) fn build_tier(ns_dir: PathBuf, provider: Arc<dyn super::FreeSpaceProvider>, reserve: Option<u64>, max_bytes: u64,
        index: super::super::disk_index::DiskIndex, used: u64, warmup: Arc<WarmupShared>) -> Result<super::DiskKvTier> {
        let (tx, mut rx) = std::sync::mpsc::sync_channel::<super::WriteJob>(super::QUEUE_CAPACITY);
        let pages: super::InFlightMap = Arc::new(std::sync::Mutex::new(rustc_hash::FxHashMap::default()));
        let snaps_map: super::InFlightMap = Arc::new(std::sync::Mutex::new(rustc_hash::FxHashMap::default()));
        let (writes, errors, evictions, dropped, restores) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let used_bytes = Arc::new(AtomicU64::new(used));
        let acks: Arc<Mutex<Vec<super::DiskAck>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
        let drop_counts: Arc<[AtomicU64; super::DiskDropReason::COUNT * 2]> =
            Arc::from([const { AtomicU64::new(0) }; super::DiskDropReason::COUNT * 2]);
        let evictions_by_reason: Arc<[AtomicU64; super::DiskDropReason::COUNT * 2]> =
            Arc::from([const { AtomicU64::new(0) }; super::DiskDropReason::COUNT * 2]);
        let dropped_duplicate = Arc::new(AtomicU64::new(0));
        let last_drop_reason: Arc<Mutex<Option<super::DiskDropReason>>> = Arc::new(Mutex::new(None));
        // Free/reserve gauges live in `warmup` so /metrics reads them live
        // even before the writer thread runs.
        if let Some((free, total)) = provider.volume_space(&ns_dir) {
            warmup.free_bytes.store(free, Ordering::SeqCst);
            warmup.reserve_bytes.store(reserve.unwrap_or_else(|| super::min_free_bytes(total)), Ordering::SeqCst);
        }
        let pending_bytes = Arc::new(AtomicU64::new(0));
        let pending_jobs = Arc::new(AtomicU64::new(0));
        let jobs_done = Arc::new(AtomicU64::new(0));
        let space_cv = Arc::new((Mutex::new(()), Condvar::new()));
        let delete_retry: Arc<Mutex<std::collections::VecDeque<super::DeleteOp>>> = Arc::new(std::sync::Mutex::new(std::collections::VecDeque::new()));
        #[cfg(test)]
        let test_before_unlink: Arc<Mutex<Option<super::BeforeUnlinkHook>>> = Arc::new(Mutex::new(None));
        let next_gen = Arc::new(AtomicU64::new(1));
        let index = Arc::new(std::sync::Mutex::new(index));
        let ctx = super::WriterCtx {
            ns_dir: ns_dir.clone(), max_bytes, reserve_override: reserve, provider: provider.clone(),
            pages: pages.clone(), snaps: snaps_map.clone(), index: index.clone(),
            writes: writes.clone(), errors: errors.clone(), evictions: evictions.clone(), dropped: dropped.clone(),
            used_bytes: used_bytes.clone(), acks: acks.clone(),
            drop_counts: drop_counts.clone(), evictions_by_reason: evictions_by_reason.clone(),
            last_drop_reason: last_drop_reason.clone(),
            free_bytes: warmup.free_bytes.clone(), reserve_bytes: warmup.reserve_bytes.clone(),
            pending_bytes: pending_bytes.clone(), pending_jobs: pending_jobs.clone(),
            jobs_done: jobs_done.clone(), space_cv: space_cv.clone(),
            delete_retry: delete_retry.clone(), warmup: warmup.clone(),
            #[cfg(test)]
            before_unlink: test_before_unlink.clone(),
        };
        let handle = std::thread::Builder::new().name("glimmer-kv-disk".to_string())
            .spawn(move || super::writer_loop(&mut rx, &ctx)).context("spawning glimmer-kv-disk writer thread")?;
        Ok(super::DiskKvTier { namespace_dir: ns_dir, in_flight_pages: pages, in_flight_snaps: snaps_map,
            writes, restores, errors, evictions, dropped, used_bytes, acks, drop_counts,
            evictions_by_reason, dropped_duplicate, last_drop_reason,
            free_bytes_gauge: warmup.free_bytes.clone(), reserve_bytes_gauge: warmup.reserve_bytes.clone(),
            pending_bytes, pending_jobs, jobs_done, space_cv, next_gen, index, delete_retry, provider, reserve_override: reserve,
            last_free_refresh: Mutex::new(None),
            tx: Mutex::new(Some(tx)), writer: Mutex::new(Some(handle)),
            warmup, warmup_thread: None,
            #[cfg(test)]
            test_before_unlink }
    )
}

/// Run `open_namespace_index` on a background thread, then attach the
/// resulting index atomically (under the index mutex) and publish the
/// discovered blocks/snaps. A panic or lock failure degrades the tier
/// instead of stranding the writer.
pub(super) fn wait_for_write_room_impl(
    tier: &super::DiskKvTier,
    need_bytes: usize,
    slice: std::time::Duration,
    max_total: std::time::Duration,
) -> bool {
    if tier.has_write_room(need_bytes) { return true; }
    if need_bytes as u64 > super::MAX_PENDING_BYTES
        || tier.disk_kv_state() == DiskKvState::Warming
    {
        return false;
    }
    let start = std::time::Instant::now();
    let mut last_done = tier.jobs_done.load(Ordering::SeqCst);
    let mut last_prog_at = start;
    loop {
        if tier.is_closed() { return false; }
        let rem = max_total.saturating_sub(start.elapsed());
        if rem.is_zero() { return tier.has_write_room(need_bytes); }
        let slice_rem = slice.saturating_sub(last_prog_at.elapsed());
        if slice_rem.is_zero() { return tier.has_write_room(need_bytes); }
        let guard = tier.space_cv.0.lock().unwrap_or_else(|e| e.into_inner());
        if tier.has_write_room(need_bytes) { return true; }
        let _ = tier.space_cv.1.wait_timeout(guard, slice_rem.min(rem))
            .unwrap_or_else(|e| e.into_inner());
        if tier.has_write_room(need_bytes) { return true; }
        let now_done = tier.jobs_done.load(Ordering::SeqCst);
        if now_done != last_done {
            last_done = now_done;
            last_prog_at = std::time::Instant::now();
        } else if last_prog_at.elapsed() >= slice {
            return false;
        }
    }
}

pub(super) fn spawn_warmup(
    ns_dir: PathBuf,
    fingerprint: u128,
    namespace_lock: super::super::namespace_lock::NamespaceLock,
    index: Arc<Mutex<super::super::disk_index::DiskIndex>>,
    used_bytes: Arc<AtomicU64>,
    warmup: Arc<WarmupShared>,
) -> std::thread::JoinHandle<()> {
    std::thread::Builder::new()
        .name("glimmer-kv-disk-warmup".to_string())
        .spawn(move || {
            let progress = super::super::disk_index::ProgressSink {
                scanned_files: warmup.scanned_files.clone(),
                indexed_bytes: warmup.indexed_bytes.clone(),
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::super::disk_index::open_namespace_index_detailed_with_lock(
                    &ns_dir, fingerprint, namespace_lock, Some(&progress),
                )
            }));
            match result {
                Ok(Ok(opened)) => {
                    let ready = opened.ready;
                    used_bytes.store(opened.used, Ordering::SeqCst);
                    *index.lock().unwrap_or_else(|e| e.into_inner()) = opened.index;
                    warmup.mark_ready(opened.blocks, opened.snaps, opened.used, opened.files, ready);
                    tracing::info!(namespace = %ns_dir.display(), ready, "disk KV background warm-up attached index");
                }
                Ok(Err(e)) => {
                    tracing::error!(namespace = %ns_dir.display(), error = %e, "disk KV background warm-up failed");
                    warmup.mark_degraded();
                }
                Err(_) => {
                    tracing::error!(namespace = %ns_dir.display(), "disk KV background warm-up panicked");
                    warmup.mark_degraded();
                }
            }
        })
        .expect("spawning glimmer-kv-disk-warmup thread")
}

/// Per-call outcome when a tracked page enqueue does not enter the writer queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueSkip { Duplicate, Transient(DiskDropReason), Unrecoverable(DiskDropReason) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskAckOutcome { Committed, Dropped(DiskDropReason), Evicted }
/// Completion record for one tracked write (`gen` from `*_tracked`) or an
/// eviction / explicit delete (`gen == 0`, no tracked job).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskAck { pub gen: u64, pub is_snap: bool, pub hash: u64, pub outcome: DiskAckOutcome }
/// Per-reason, per-kind drop counts, indexed `[reason][kind]` where kind
/// is `0 = page`, `1 = snap` and reasons follow `DiskDropReason::as_index`.
#[allow(dead_code)] // Consumed by Wave 1B via `RadixKvManager` snapshot accessors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskDropCounts { pub by_reason: [[u64; 2]; DiskDropReason::COUNT] }
#[allow(dead_code)]
impl DiskDropCounts {
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 { self.by_reason[reason.as_index()][kind_index(is_snap)] }
    pub fn total(&self) -> u64 { self.by_reason.iter().flatten().sum() }
}
/// Per-reason, per-kind eviction counts, indexed `[reason][kind]` like
/// `DiskDropCounts`. Evictions (`LowSpace` / `CapFull` victims chosen by
/// `evict_one`) are counted here only: they are not incoming drops and
/// never increment `dropped` / `drop_counts`.
#[allow(dead_code)] // Consumed by Batch 2 via `DiskKvTier::evictions_by_reason` / `stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskEvictionCounts { pub by_reason: [[u64; 2]; DiskDropReason::COUNT] }
#[allow(dead_code)]
impl DiskEvictionCounts {
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 { self.by_reason[reason.as_index()][kind_index(is_snap)] }
    pub fn get_reason(&self, reason: DiskDropReason) -> u64 { self.by_reason[reason.as_index()].iter().sum() }
    pub fn total(&self) -> u64 { self.by_reason.iter().flatten().sum() }
}
/// Point-in-time snapshot of every `DiskKvTier` gauge/counter, including
/// the pre-existing fields plus `pending_jobs`, `pending_bytes`,
/// `dropped_duplicate` and `evictions_by_reason`.
#[allow(dead_code)] // Consumed by Batch 2 via `DiskKvTier::stats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskTierStats {
    pub writes: u64, pub restores: u64, pub errors: u64, pub evictions: u64, pub dropped: u64,
    pub used_bytes: u64, pub pending_jobs: u64, pub pending_bytes: u64, pub dropped_duplicate: u64,
    pub free_bytes: u64, pub reserve_bytes: u64, pub drop_counts: DiskDropCounts,
    pub evictions_by_reason: DiskEvictionCounts, pub last_drop_reason: Option<DiskDropReason>,
    pub index_persistence_errors: u64, pub index_journal_degraded: bool,
    pub disk_kv_state: DiskKvState, pub scanned_files: u64, pub indexed_bytes: u64,
}

/// Warm-up accessors on `DiskKvTier` (kept here to hold `disk_tier.rs`
/// under the 1000-line hygiene limit; all state lives in `WarmupShared`).
#[allow(dead_code)]
impl super::DiskKvTier {
    pub fn disk_kv_state(&self) -> DiskKvState { self.warmup.disk_kv_state() }
    pub fn is_ready(&self) -> bool { self.warmup.is_ready() }
    /// Block until the background warm-up attaches the index (or degrades).
    /// Returns `true` only on `Ready`.
    pub fn wait_ready(&self) -> bool { self.warmup.wait_ready() }
    pub fn wait_ready_timeout(&self, timeout: Duration) -> bool { self.warmup.wait_ready_timeout(timeout) }
    pub fn scanned_files(&self) -> u64 { self.warmup.scanned_files.load(Ordering::SeqCst) }
    pub fn indexed_bytes(&self) -> u64 { self.warmup.indexed_bytes.load(Ordering::SeqCst).max(self.used_bytes.load(Ordering::SeqCst)) }
    pub fn discovered_blocks(&self) -> Vec<super::DiscoveredBlock> { self.warmup.discovered().map(|(b, _, _)| b).unwrap_or_default() }
    pub fn discovered_snaps(&self) -> Vec<u64> { self.warmup.discovered().map(|(_, s, _)| s).unwrap_or_default() }
    pub fn take_discovered(&self) -> Option<DiscoveredSnapshot> { self.warmup.take_discovered() }
    // Process-wide live view for /health and /metrics (see LIVE_DISK_KV).
    pub fn live_disk_kv_state() -> Option<DiskKvState> { live_disk_kv_state() }
    pub fn live_scanned_files() -> Option<u64> { live_scanned_files() }
    pub fn live_indexed_bytes() -> Option<u64> { live_indexed_bytes() }
    pub fn live_free_bytes() -> Option<u64> { live_free_bytes() }
    pub fn live_reserve_bytes() -> Option<u64> { live_reserve_bytes() }
}
