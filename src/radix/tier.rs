//! Thin disk-tier configuration + live telemetry shim over the single-owner
//! `kvcore::CacheStateMachine`. All durability, capacity, eviction, deletion
//! and recovery semantics live in the state machine; this module only carries
//! the namespace identity, configured budget and the process-wide live
//! warm-up/telemetry view consumed by `/health` and `/metrics`.

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub const KV_DISK_FORMAT_VERSION: u32 = 3;
pub fn fingerprint_hex(fingerprint: u128) -> String {
    format!("{fingerprint:032x}")
}

pub fn compute_layout_fingerprint(inp: &LayoutFingerprintInputs<'_>) -> Result<u128> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = std::fs::File::open(inp.model_path)
        .with_context(|| format!("opening {}", inp.model_path.display()))?;
    let len = file.metadata()?.len();
    let sample_len = (1usize << 20).min(len as usize);
    let last = len.saturating_sub(sample_len as u64);
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    hasher.update(b"FGKV-layout-v1\0");
    hasher.update(&KV_DISK_FORMAT_VERSION.to_le_bytes());
    hasher.update(&len.to_le_bytes());
    for offset in [0u64, last / 2, last] {
        let mut buf = vec![0u8; sample_len];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut buf)?;
        hasher.update(&buf);
    }
    hasher.update(&(inp.n_global_layers as u64).to_le_bytes());
    hasher.update(&(inp.n_swa_layers as u64).to_le_bytes());
    hasher.update(&(inp.swa_window as u64).to_le_bytes());
    hasher.update(&(inp.swa_kv_type.len() as u64).to_le_bytes());
    hasher.update(inp.swa_kv_type.as_bytes());
    let mut loras: Vec<(&str, u32, u128)> = inp
        .loras
        .iter()
        .map(|(n, s, h)| (n.as_str(), s.to_bits(), *h))
        .collect();
    loras.sort_unstable();
    hasher.update(&(loras.len() as u64).to_le_bytes());
    hasher.update(b"FGKV-loras-v2\0");
    for &(name, bits, content) in &loras {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&bits.to_le_bytes());
        hasher.update(&content.to_le_bytes());
    }
    if !inp.projections.is_empty() {
        let mut projections: Vec<(&str, u32, u128)> = inp
            .projections
            .iter()
            .map(|(n, d, h)| (n.as_str(), d.to_bits(), *h))
            .collect();
        projections.sort_unstable();
        hasher.update(b"FGKV-projections-v1\0");
        hasher.update(&(projections.len() as u64).to_le_bytes());
        for &(name, dose_bits, content) in &projections {
            hasher.update(&(name.len() as u64).to_le_bytes());
            hasher.update(name.as_bytes());
            hasher.update(&dose_bits.to_le_bytes());
            hasher.update(&content.to_le_bytes());
        }
    }
    if let Some(draft_path) = inp.draft_path {
        let mut dfile = std::fs::File::open(draft_path)
            .with_context(|| format!("opening draft {}", draft_path.display()))?;
        let dlen = dfile.metadata()?.len();
        let dsample = (1usize << 20).min(dlen as usize);
        let dlast = dlen.saturating_sub(dsample as u64);
        hasher.update(b"FGKV-draft-v1\0");
        hasher.update(&dlen.to_le_bytes());
        for offset in [0u64, dlast / 2, dlast] {
            let mut buf = vec![0u8; dsample];
            dfile.seek(SeekFrom::Start(offset))?;
            dfile.read_exact(&mut buf)?;
            hasher.update(&buf);
        }
    }
    Ok(hasher.digest128())
}

#[derive(Clone, Copy, Debug)]
pub struct LayoutFingerprintInputs<'a> {
    pub model_path: &'a Path,
    pub n_global_layers: usize,
    pub n_swa_layers: usize,
    pub swa_kv_type: &'a str,
    pub swa_window: usize,
    /// `(adapter file name, scale, whole-file content hash)` so an in-place
    /// adapter edit cannot reuse KV cached against the old weights.
    pub loras: &'a [(String, f32, u128)],
    pub projections: &'a [(String, f32, u128)],
    /// Optional DFlash-2 drafter GGUF; switching drafter invalidates cached
    /// draft tail blocks.
    pub draft_path: Option<&'a Path>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DiscoveredBlock {
    pub hash: u64,
    pub parent_hash: u64,
    pub block_idx: u32,
    pub block_len: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DiskKvState {
    #[default]
    Warming,
    Ready,
    Degraded,
}

impl DiskKvState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Warming => "warming",
            Self::Ready => "ready",
            Self::Degraded => "degraded",
        }
    }
    fn code(self) -> u8 {
        match self {
            Self::Warming => 0,
            Self::Ready => 1,
            Self::Degraded => 2,
        }
    }
    fn from_code(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Warming),
            1 => Some(Self::Ready),
            2 => Some(Self::Degraded),
            _ => None,
        }
    }
}

/// Legacy drop-reason label order preserved for Prometheus series stability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskDropReason {
    LowSpace,
    CapFull,
    Oversize,
    IoError,
    QueueFullJobs,
    QueueFullBytes,
    Closed,
    Unknown,
}

impl DiskDropReason {
    pub const COUNT: usize = 8;
    pub fn as_index(self) -> usize {
        match self {
            Self::LowSpace => 0,
            Self::CapFull => 1,
            Self::Oversize => 2,
            Self::IoError => 3,
            Self::QueueFullJobs => 4,
            Self::QueueFullBytes => 5,
            Self::Closed => 6,
            Self::Unknown => 7,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DiskDropCounts {
    pub by_reason: [[u64; 2]; DiskDropReason::COUNT],
}
impl DiskDropCounts {
    #[cfg(test)]
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 {
        self.by_reason[reason.as_index()][usize::from(is_snap)]
    }
    #[cfg(test)]
    pub fn total(&self) -> u64 {
        self.by_reason.iter().flatten().sum()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DiskEvictionCounts {
    pub by_reason: [[u64; 2]; DiskDropReason::COUNT],
}
impl DiskEvictionCounts {
    #[cfg(test)]
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 {
        self.by_reason[reason.as_index()][usize::from(is_snap)]
    }
    #[cfg(test)]
    pub fn total(&self) -> u64 {
        self.by_reason.iter().flatten().sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct DiskTierStats {
    pub writes: u64,
    pub restores: u64,
    pub errors: u64,
    pub evictions: u64,
    pub dropped: u64,
    pub used_bytes: u64,
    pub free_bytes: u64,
    pub reserve_bytes: u64,
    pub pending_jobs: u64,
    pub pending_bytes: u64,
    pub dropped_duplicate: u64,
    pub drop_counts: DiskDropCounts,
    pub evictions_by_reason: DiskEvictionCounts,
}

struct TierShared {
    state: AtomicU8,
    free_bytes: AtomicU64,
    reserve_bytes: AtomicU64,
    writes: AtomicU64,
    restores: AtomicU64,
    errors: AtomicU64,
    evictions: AtomicU64,
    dropped: AtomicU64,
    used_bytes: AtomicU64,
    pending_jobs: AtomicU64,
    pending_bytes: AtomicU64,
    dropped_duplicate: AtomicU64,
    scanned_files: AtomicU64,
    indexed_bytes: AtomicU64,
    orphan_bytes: AtomicU64,
    retained_closure_bytes: AtomicU64,
    snap_lineage_count: AtomicU64,
    delete_retry_total: AtomicU64,
    restore_truncated_by_reason: Mutex<Vec<(String, u64)>>,
    restore_fallback_by_reason: Mutex<Vec<(String, u64)>>,
    restore_eviction_miss_by_reason: Mutex<Vec<(String, u64)>>,
    restore_structural_stop_by_reason: Mutex<Vec<(String, u64)>>,
    drops: [[AtomicU64; 2]; DiskDropReason::COUNT],
    evicts: [[AtomicU64; 2]; DiskDropReason::COUNT],
}

impl TierShared {
    fn new(free_bytes: u64, reserve_bytes: u64) -> Self {
        Self {
            state: AtomicU8::new(DiskKvState::Warming.code()),
            free_bytes: AtomicU64::new(free_bytes),
            reserve_bytes: AtomicU64::new(reserve_bytes),
            writes: AtomicU64::new(0),
            restores: AtomicU64::new(0),
            errors: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            dropped: AtomicU64::new(0),
            used_bytes: AtomicU64::new(0),
            pending_jobs: AtomicU64::new(0),
            pending_bytes: AtomicU64::new(0),
            dropped_duplicate: AtomicU64::new(0),
            scanned_files: AtomicU64::new(0),
            indexed_bytes: AtomicU64::new(0),
            orphan_bytes: AtomicU64::new(0),
            retained_closure_bytes: AtomicU64::new(0),
            snap_lineage_count: AtomicU64::new(0),
            delete_retry_total: AtomicU64::new(0),
            restore_truncated_by_reason: Mutex::new(Vec::new()),
            restore_fallback_by_reason: Mutex::new(Vec::new()),
            restore_eviction_miss_by_reason: Mutex::new(Vec::new()),
            restore_structural_stop_by_reason: Mutex::new(Vec::new()),
            drops: std::array::from_fn(|_| [const { AtomicU64::new(0) }; 2]),
            evicts: std::array::from_fn(|_| [const { AtomicU64::new(0) }; 2]),
        }
    }
}

static LIVE: OnceLock<Mutex<Option<Arc<TierShared>>>> = OnceLock::new();
fn live_slot() -> &'static Mutex<Option<Arc<TierShared>>> {
    LIVE.get_or_init(|| Mutex::new(None))
}
fn register_live(shared: &Arc<TierShared>) {
    *live_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(shared.clone());
}
fn live_with<T>(f: impl FnOnce(&TierShared) -> T) -> Option<T> {
    let guard = live_slot().lock().unwrap_or_else(|e| e.into_inner());
    guard.as_ref().map(|s| f(s))
}

fn probe_free_bytes(path: &Path) -> u64 {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetDiskFreeSpaceExW(
                lp_directory_name: *const u16,
                lp_free_bytes_available: *mut u64,
                lp_total_number_of_bytes: *mut u64,
                lp_total_number_of_free_bytes: *mut u64,
            ) -> i32;
        }
        let wide: Vec<u16> = path
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let (mut free, mut total) = (0u64, 0u64);
        let rc = unsafe {
            GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, std::ptr::null_mut())
        };
        if rc != 0 {
            return free;
        }
    }
    let _ = path;
    1u64 << 40
}

pub(crate) struct OsFreeSpace(PathBuf);

impl super::kvcore::machine::FreeSpaceProvider for OsFreeSpace {
    fn free_bytes(&self) -> u64 {
        probe_free_bytes(&self.0)
    }
}

/// Configuration + live telemetry handle for a disk KV namespace. The durable
/// namespace state itself is owned by `kvcore::CacheStateMachine`.
#[derive(Clone)]
pub struct DiskKvTier {
    pub namespace_dir: PathBuf,
    pub fingerprint: u128,
    pub max_bytes: u64,
    pub reserve: u64,
    shared: Arc<TierShared>,
}

impl std::fmt::Debug for DiskKvTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiskKvTier")
            .field("namespace_dir", &self.namespace_dir)
            .field("max_bytes", &self.max_bytes)
            .field("reserve", &self.reserve)
            .finish()
    }
}

impl DiskKvTier {
    fn build(
        root_dir: &Path,
        fingerprint: u128,
        max_bytes: u64,
        reserve: Option<u64>,
    ) -> Result<Self> {
        let ns_dir = root_dir.join(fingerprint_hex(fingerprint));
        std::fs::create_dir_all(&ns_dir)
            .with_context(|| format!("creating disk KV namespace {}", ns_dir.display()))?;
        let free = probe_free_bytes(&ns_dir);
        let reserve = reserve.unwrap_or(0);
        let shared = Arc::new(TierShared::new(free, reserve));
        let tier = Self {
            namespace_dir: ns_dir,
            fingerprint,
            max_bytes,
            reserve,
            shared,
        };
        tier.sync_state(DiskKvState::Warming);
        register_live(&tier.shared);
        Ok(tier)
    }

    pub fn open_with_reserve(
        root_dir: &Path,
        fingerprint: u128,
        max_bytes: u64,
        reserve: Option<u64>,
    ) -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        Ok((Self::build(root_dir, fingerprint, max_bytes, reserve)?, Vec::new(), Vec::new()))
    }

    pub fn disk_kv_state(&self) -> DiskKvState {
        DiskKvState::from_code(self.shared.state.load(Ordering::SeqCst))
            .unwrap_or(DiskKvState::Warming)
    }
    pub fn startup_ready(&self) -> bool {
        self.disk_kv_state() == DiskKvState::Ready
    }
    #[cfg(test)]
    pub fn wait_ready(&self) -> bool {
        self.startup_ready()
    }
    pub fn free_bytes(&self) -> u64 {
        self.shared.free_bytes.load(Ordering::SeqCst)
    }
    pub fn reserve_bytes(&self) -> u64 {
        self.shared.reserve_bytes.load(Ordering::SeqCst)
    }
    pub(crate) fn free_space_provider(
        &self,
    ) -> Arc<dyn super::kvcore::machine::FreeSpaceProvider> {
        Arc::new(OsFreeSpace(self.namespace_dir.clone()))
    }

    pub fn refresh_free_space(&self) -> bool {
        let free = probe_free_bytes(&self.namespace_dir);
        self.shared.free_bytes.store(free, Ordering::SeqCst);
        true
    }

    pub fn drop_counts_by_reason(&self) -> DiskDropCounts {
        let mut by_reason = [[0u64; 2]; DiskDropReason::COUNT];
        for (r, cells) in self.shared.drops.iter().enumerate() {
            for k in 0..2 {
                by_reason[r][k] = cells[k].load(Ordering::SeqCst);
            }
        }
        DiskDropCounts { by_reason }
    }
    pub fn evictions_by_reason(&self) -> DiskEvictionCounts {
        let mut by_reason = [[0u64; 2]; DiskDropReason::COUNT];
        for (r, cells) in self.shared.evicts.iter().enumerate() {
            for k in 0..2 {
                by_reason[r][k] = cells[k].load(Ordering::SeqCst);
            }
        }
        DiskEvictionCounts { by_reason }
    }
    pub fn stats(&self) -> DiskTierStats {
        DiskTierStats {
            writes: self.shared.writes.load(Ordering::SeqCst),
            restores: self.shared.restores.load(Ordering::SeqCst),
            errors: self.shared.errors.load(Ordering::SeqCst),
            evictions: self.shared.evictions.load(Ordering::SeqCst),
            dropped: self.shared.dropped.load(Ordering::SeqCst),
            used_bytes: self.shared.used_bytes.load(Ordering::SeqCst),
            free_bytes: self.shared.free_bytes.load(Ordering::SeqCst),
            reserve_bytes: self.shared.reserve_bytes.load(Ordering::SeqCst),
            pending_jobs: self.shared.pending_jobs.load(Ordering::SeqCst),
            pending_bytes: self.shared.pending_bytes.load(Ordering::SeqCst),
            dropped_duplicate: self.shared.dropped_duplicate.load(Ordering::SeqCst),
            drop_counts: self.drop_counts_by_reason(),
            evictions_by_reason: self.evictions_by_reason(),
        }
    }

    fn sync_state(&self, state: DiskKvState) {
        self.shared.state.store(state.code(), Ordering::SeqCst);
    }

    pub(crate) fn mark_ready(&self) {
        self.sync_state(DiskKvState::Ready);
    }

    pub(crate) fn mark_failed(&self) {
        self.sync_state(DiskKvState::Degraded);
    }

    /// Publish the single ledger's disk metrics into the shared view.
    ///
    /// Evictions and incoming drops/rejects are separate series: drops are
    /// rejected writes (incoming), evictions are records removed from the
    /// durable ledger. Reasons are mapped explicitly (no unknown->oversize)
    /// and kinds are taken from the core's per-kind counters.
    pub fn sync_from_core(&self, m: &crate::radix::kvcore::records::CoreMetrics) -> DiskTierStats {
        self.shared.writes.store(m.writes_committed, Ordering::SeqCst);
        self.shared.restores.store(m.restores_ok, Ordering::SeqCst);
        self.shared.errors.store(m.write_failures, Ordering::SeqCst);
        self.shared.used_bytes.store(m.used_bytes, Ordering::SeqCst);
        self.shared.pending_jobs.store(m.pending_jobs, Ordering::SeqCst);
        self.shared.pending_bytes.store(m.reserved_bytes, Ordering::SeqCst);
        self.shared
            .scanned_files
            .store(m.page_count + m.snap_count + m.tail_count, Ordering::SeqCst);
        self.shared
            .indexed_bytes
            .store(m.used_bytes, Ordering::SeqCst);
        self.shared.orphan_bytes.store(m.orphan_bytes, Ordering::SeqCst);
        self.shared.retained_closure_bytes.store(m.retained_closure_bytes, Ordering::SeqCst);
        self.shared.snap_lineage_count.store(m.snap_lineage_count, Ordering::SeqCst);
        self.shared.delete_retry_total.store(m.delete_retry_total, Ordering::SeqCst);
        if let Ok(mut g) = self.shared.restore_truncated_by_reason.lock() { *g = m.restore_truncated_by_reason.clone(); }
        if let Ok(mut g) = self.shared.restore_fallback_by_reason.lock() { *g = m.restore_fallback_by_reason.clone(); }
        if let Ok(mut g) = self.shared.restore_eviction_miss_by_reason.lock() { *g = m.restore_eviction_miss_by_reason.clone(); }
        if let Ok(mut g) = self.shared.restore_structural_stop_by_reason.lock() { *g = m.restore_structural_stop_by_reason.clone(); }
        let free = probe_free_bytes(&self.namespace_dir);
        self.shared.free_bytes.store(free, Ordering::SeqCst);
        self.shared
            .reserve_bytes
            .store(self.reserve, Ordering::SeqCst);
        let mut drops = [[0u64; 2]; DiskDropReason::COUNT];
        let mut evicts = [[0u64; 2]; DiskDropReason::COUNT];
        // Evictions: per-kind accounting when available, aggregate otherwise.
        if !m.evictions_by_reason_kind.is_empty() {
            for (reason, kind, n) in &m.evictions_by_reason_kind {
                let idx = map_drop_reason(*reason).as_index();
                evicts[idx][kind_idx(*kind)] = evicts[idx][kind_idx(*kind)].saturating_add(*n);
            }
        } else {
            for (reason, n) in &m.evictions_by_reason {
                let idx = map_drop_reason(*reason).as_index();
                evicts[idx][0] = evicts[idx][0].saturating_add(*n);
            }
        }
        // Incoming drops/rejects: never mixed into evictions.
        if !m.rejects_by_reason_kind.is_empty() {
            for (label, kind, n) in &m.rejects_by_reason_kind {
                let idx = map_reject_label(label).as_index();
                drops[idx][kind_idx(*kind)] = drops[idx][kind_idx(*kind)].saturating_add(*n);
            }
        } else {
            for (label, n) in &m.rejects_by_reason {
                let idx = map_reject_label(label).as_index();
                let k = if is_snap_reject_label(label) { 1 } else { 0 };
                drops[idx][k] = drops[idx][k].saturating_add(*n);
            }
        }
        for (i, cells) in self.shared.drops.iter().enumerate() {
            for k in 0..2 {
                cells[k].store(drops[i][k], Ordering::SeqCst);
            }
        }
        for (i, cells) in self.shared.evicts.iter().enumerate() {
            for k in 0..2 {
                cells[k].store(evicts[i][k], Ordering::SeqCst);
            }
        }
        // Totals are derived from the exact same per-kind cells published above
        // (one ledger/kind vector), so scalar totals and labeled series can
        // never disagree even when only kind-vector inputs are supplied.
        let eviction_total: u64 = evicts.iter().flatten().sum();
        let drop_total: u64 = drops.iter().flatten().sum();
        if !m.evictions_by_reason_kind.is_empty() && !m.evictions_by_reason.is_empty() {
            let agg: u64 = m.evictions_by_reason.iter().map(|(_, n)| *n).sum();
            debug_assert_eq!(agg, eviction_total, "eviction aggregate/kind mismatch");
        }
        if !m.rejects_by_reason_kind.is_empty() && !m.rejects_by_reason.is_empty() {
            let agg: u64 = m.rejects_by_reason.iter().map(|(_, n)| *n).sum();
            debug_assert_eq!(agg, drop_total, "reject aggregate/kind mismatch");
        }
        self.shared.evictions.store(eviction_total, Ordering::SeqCst);
        self.shared.dropped.store(drop_total, Ordering::SeqCst);
        self.stats()
    }

    pub fn live_disk_kv_state() -> Option<DiskKvState> {
        live_with(|s| DiskKvState::from_code(s.state.load(Ordering::SeqCst)).unwrap_or(DiskKvState::Warming))
    }
    pub fn live_scanned_files() -> Option<u64> {
        live_with(|s| s.scanned_files.load(Ordering::SeqCst))
    }
    pub fn live_indexed_bytes() -> Option<u64> {
        live_with(|s| s.indexed_bytes.load(Ordering::SeqCst))
    }
    pub fn live_free_bytes() -> Option<u64> {
        live_with(|s| s.free_bytes.load(Ordering::SeqCst))
    }
    pub fn live_reserve_bytes() -> Option<u64> {
        live_with(|s| s.reserve_bytes.load(Ordering::SeqCst))
    }
    pub fn live_orphan_bytes() -> Option<u64> {
        live_with(|s| s.orphan_bytes.load(Ordering::SeqCst))
    }
    pub fn live_retained_closure_bytes() -> Option<u64> {
        live_with(|s| s.retained_closure_bytes.load(Ordering::SeqCst))
    }
    pub fn live_snap_lineage_count() -> Option<u64> {
        live_with(|s| s.snap_lineage_count.load(Ordering::SeqCst))
    }
    pub fn live_delete_retry_total() -> Option<u64> {
        live_with(|s| s.delete_retry_total.load(Ordering::SeqCst))
    }
    pub fn live_restore_truncated_by_reason() -> Vec<(String, u64)> {
        live_with(|s| s.restore_truncated_by_reason.lock().map(|g| g.clone()).unwrap_or_default()).unwrap_or_default()
    }
    pub fn live_restore_fallback_by_reason() -> Vec<(String, u64)> {
        live_with(|s| s.restore_fallback_by_reason.lock().map(|g| g.clone()).unwrap_or_default()).unwrap_or_default()
    }
    pub fn live_restore_eviction_miss_by_reason() -> Vec<(String, u64)> {
        live_with(|s| s.restore_eviction_miss_by_reason.lock().map(|g| g.clone()).unwrap_or_default()).unwrap_or_default()
    }
    pub fn live_restore_structural_stop_by_reason() -> Vec<(String, u64)> {
        live_with(|s| s.restore_structural_stop_by_reason.lock().map(|g| g.clone()).unwrap_or_default()).unwrap_or_default()
    }
}

fn kind_idx(kind: crate::radix::kvcore::records::RecordKind) -> usize {
    use crate::radix::kvcore::records::RecordKind;
    match kind {
        RecordKind::Snap => 1,
        _ => 0,
    }
}

fn map_drop_reason(reason: crate::radix::kvcore::records::DropReason) -> DiskDropReason {
    use crate::radix::kvcore::records::DropReason as R;
    match reason {
        R::EvictedLowSpace => DiskDropReason::LowSpace,
        R::EvictedCap | R::Explicit | R::LineageBound | R::Superseded => DiskDropReason::CapFull,
        R::WriteFailed | R::Corrupt | R::MissingFile | R::DanglingDuringRestore => {
            DiskDropReason::IoError
        }
    }
}

fn map_reject_label(label: &str) -> DiskDropReason {
    match label {
        "low_space_unwinnable" => DiskDropReason::LowSpace,
        "cap_full_no_safe_victim" | "missing_dependency_closure" => DiskDropReason::CapFull,
        "oversize" => DiskDropReason::Oversize,
        "write_failed" | "io_error" | "corrupt" => DiskDropReason::IoError,
        "queue_full_jobs" => DiskDropReason::QueueFullJobs,
        "queue_full_bytes" => DiskDropReason::QueueFullBytes,
        "closed" | "not_ready" => DiskDropReason::Closed,
        // Unknown refusal labels get their own explicit bucket (never
        // silently folded into Closed or Oversize).
        _ => {
            tracing::warn!(label, "unknown disk reject label mapped to unknown");
            DiskDropReason::Unknown
        }
    }
}

fn is_snap_reject_label(label: &str) -> bool {
    matches!(
        label,
        "unknown_snapshot"
            | "unknown_anchor"
            | "anchor_idx_mismatch"
            | "missing_dependency_closure"
    )
}
