//! Public accounting/outcome types shared by the disk KV tier.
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
}
