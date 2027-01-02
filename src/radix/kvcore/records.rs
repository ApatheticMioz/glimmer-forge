//! Authoritative record, ledger, diagnostic and telemetry types.
//!
//! Every page / snapshot / component tail block carries orthogonal
//! GPU (`gpu` slot), host RAM (`ram`) and disk (`disk` slot) state. Disk
//! residency is counted once in the single byte ledger derived from these
//! records; there are no parallel sets/maps anywhere else.

use super::keys::BlockKey;
use std::collections::VecDeque;

/// Record kind stored in both the owner's tables and the SQLite `records`
/// table (`kind` integer column).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RecordKind {
    Page = 0,
    Snap = 1,
    SwaTail = 2,
    DraftTail = 3,
    StateCheckpoint = 4,
}

impl RecordKind {
    pub fn from_i64(v: i64) -> Option<Self> {
        match v {
            0 => Some(Self::Page),
            1 => Some(Self::Snap),
            2 => Some(Self::SwaTail),
            3 => Some(Self::DraftTail),
            4 => Some(Self::StateCheckpoint),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Page => "page",
            Self::Snap => "snap",
            Self::SwaTail => "swa_tail",
            Self::DraftTail => "draft_tail",
            Self::StateCheckpoint => "state_ckpt",
        }
    }

    pub fn is_tail(self) -> bool {
        matches!(self, Self::SwaTail | Self::DraftTail | Self::StateCheckpoint)
    }
}

/// Composite record key `(kind, content hash)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RecordKey {
    pub kind: RecordKind,
    pub hash: BlockKey,
}

impl RecordKey {
    pub fn new(kind: RecordKind, hash: BlockKey) -> Self {
        Self { kind, hash }
    }

    pub fn page(hash: BlockKey) -> Self {
        Self::new(RecordKind::Page, hash)
    }

    pub fn snap(hash: BlockKey) -> Self {
        Self::new(RecordKind::Snap, hash)
    }
}

/// Why a record stopped being available. Persisted in the bounded `graves`
/// table so restore can attribute a miss to cap eviction vs low space vs
/// corruption vs in-flight write vs never cached.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DropReason {
    EvictedCap,
    EvictedLowSpace,
    Explicit,
    LineageBound,
    WriteFailed,
    Corrupt,
    MissingFile,
    DanglingDuringRestore,
    Superseded,
}

impl DropReason {
    pub fn code(self) -> i64 {
        match self {
            Self::EvictedCap => 0,
            Self::EvictedLowSpace => 1,
            Self::Explicit => 2,
            Self::LineageBound => 3,
            Self::WriteFailed => 4,
            Self::Corrupt => 5,
            Self::MissingFile => 6,
            Self::DanglingDuringRestore => 7,
            Self::Superseded => 8,
        }
    }

    pub fn from_code(v: i64) -> Option<Self> {
        match v {
            0 => Some(Self::EvictedCap),
            1 => Some(Self::EvictedLowSpace),
            2 => Some(Self::Explicit),
            3 => Some(Self::LineageBound),
            4 => Some(Self::WriteFailed),
            5 => Some(Self::Corrupt),
            6 => Some(Self::MissingFile),
            7 => Some(Self::DanglingDuringRestore),
            8 => Some(Self::Superseded),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::EvictedCap => "evicted_cap",
            Self::EvictedLowSpace => "evicted_low_space",
            Self::Explicit => "explicit",
            Self::LineageBound => "lineage_bound",
            Self::WriteFailed => "write_failed",
            Self::Corrupt => "corrupt",
            Self::MissingFile => "missing_file",
            Self::DanglingDuringRestore => "dangling_during_restore",
            Self::Superseded => "superseded",
        }
    }
}

/// Exact restore attribution required by the restore report.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RestoreFailure {
    NeverCached,
    EvictedCap,
    EvictedLowSpace,
    Corrupt,
    InFlight,
    InvalidClosure,
}

impl RestoreFailure {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NeverCached => "never_cached",
            Self::EvictedCap => "evicted_cap",
            Self::EvictedLowSpace => "evicted_low_space",
            Self::Corrupt => "corrupt",
            Self::InFlight => "in_flight",
            Self::InvalidClosure => "invalid_closure",
        }
    }

    pub fn from_drop(reason: DropReason) -> Self {
        match reason {
            DropReason::EvictedCap => Self::EvictedCap,
            DropReason::EvictedLowSpace => Self::EvictedLowSpace,
            DropReason::Corrupt | DropReason::MissingFile => Self::Corrupt,
            DropReason::DanglingDuringRestore => Self::InvalidClosure,
            DropReason::Explicit
            | DropReason::LineageBound
            | DropReason::WriteFailed
            | DropReason::Superseded => Self::NeverCached,
        }
    }
}

/// Disk slot phase. Rows only exist while `Writing` or `Durable`; an eviction
/// deletes the row first and then best-effort unlinks the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskPhase {
    Writing,
    Durable,
}

impl DiskPhase {
    pub fn code(self) -> i64 {
        match self {
            Self::Writing => 0,
            Self::Durable => 1,
        }
    }

    pub fn from_code(v: i64) -> Option<Self> {
        match v {
            0 => Some(Self::Writing),
            1 => Some(Self::Durable),
            _ => None,
        }
    }
}

/// Metadata for one disk copy of a record. `bytes` is charged to the ledger
/// from reservation until the row is deleted; `seq` is the publication /
/// last-use sequence used by the SQLite eviction index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskSlot {
    pub bytes: u64,
    pub phase: DiskPhase,
    pub generation: u64,
    pub seq: u64,
    pub crc32: u32,
    pub hits: u64,
}

impl DiskSlot {
    pub fn durable(bytes: u64, generation: u64, seq: u64, crc32: u32) -> Self {
        Self {
            bytes,
            phase: DiskPhase::Durable,
            generation,
            seq,
            crc32,
            hits: 0,
        }
    }

    #[cfg(test)]
    pub fn writing(bytes: u64, generation: u64, seq: u64) -> Self {
        Self {
            bytes,
            phase: DiskPhase::Writing,
            generation,
            seq,
            crc32: 0,
            hits: 0,
        }
    }

    pub fn is_durable(&self) -> bool {
        self.phase == DiskPhase::Durable
    }
}

/// Orthogonal residency state for one record copy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Loc {
    pub gpu: Option<u32>,
    pub ram: bool,
    pub disk: Option<DiskSlot>,
}

impl Loc {
    pub fn has_readable_source(&self) -> bool {
        self.gpu.is_some() || self.ram || self.disk.is_some_and(|d| d.is_durable())
    }

    pub fn has_durable_disk(&self) -> bool {
        self.disk.is_some_and(|d| d.is_durable())
    }
}

/// Snapshot priority tiers kept from the legacy hint system. Higher tier
/// (`System`) ranks above `Turn` above `Reply`; the snapshot never carries a
/// whole-tail SWA ring blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SnapTier {
    Reply = 0,
    Turn = 1,
    System = 2,
}

impl SnapTier {
    /// Legacy spelling used by the scheduler checkpoint tiers.
    #[allow(non_upper_case_globals)]
    pub const TurnCkpt: SnapTier = SnapTier::Turn;

    pub fn from_code(v: i64) -> Option<Self> {
        match v {
            0 => Some(Self::Reply),
            1 => Some(Self::Turn),
            2 => Some(Self::System),
            _ => None,
        }
    }

}

/// Snapshot/checkpoint record. It references a complete page chain anchored at
/// `anchor_page` plus optional tail-block dependencies; no SWA/DFlash ring
/// blob is stored here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapRecord {
    pub key: BlockKey,
    pub anchor_page: BlockKey,
    pub block_idx: u32,
    pub token_end: usize,
    pub lineage: String,
    pub tier: SnapTier,
    /// Logical payload bytes (manifest / metadata). Tail blocks are separate
    /// paged records with their own byte accounting.
    pub bytes: u64,
    pub tail_deps: Vec<BlockKey>,
    /// Component kinds whose tail closure this snapshot was admitted with.
    /// Persisted independently of the closure manifest tables so expected
    /// tail ranges can be re-derived from anchor/token_end/window rules even
    /// when manifest rows/tables are lost or tampered.
    pub closure_mask: u32,
    pub loc: Loc,
    pub pins: u32,
    pub lease: u32,
    pub touch: u64,
    pub drop: Option<DropReason>,
}

/// Component tail block record (SWA window tail, DFlash tail, or sparse
/// recurrent checkpoint). Only reachable window tails exist; earlier rings
/// are never copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TailRecord {
    pub key: BlockKey,
    pub kind: RecordKind,
    pub anchor_page: BlockKey,
    pub range_start: u32,
    pub range_end: u32,
    pub lineage: String,
    pub token_end: usize,
    pub bytes: u64,
    pub loc: Loc,
    pub pins: u32,
    pub lease: u32,
    pub touch: u64,
    pub drop: Option<DropReason>,
}

/// Grave entry persisted in SQLite for restore diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grave {
    pub key: RecordKey,
    pub reason: DropReason,
    pub block_idx: u32,
    pub token_end: usize,
    pub lineage: String,
    /// Run-local opaque eviction event ID (monotonic per namespace, bounded
    /// by `grave_cap`). Restore reports copy this into `eviction_id` so a
    /// miss can be joined to the drop ring/diagnostics event.
    pub seq: u64,
}

impl Grave {
    pub fn eviction_id(&self) -> u64 {
        self.seq
    }
}

/// Per-candidate restore verdict: accepted, absent (never cached), evicted
/// with the exact drop reason, or unusable with the exact failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CandidateVerdict {
    Accepted,
    Absent,
    Evicted(DropReason),
    Unusable(RestoreFailure),
}

impl CandidateVerdict {
    pub fn from_failure(
        failure: Option<RestoreFailure>,
        drop_reason: Option<DropReason>,
    ) -> Self {
        match (failure, drop_reason) {
            (None, _) => Self::Accepted,
            (Some(RestoreFailure::NeverCached), None) => Self::Absent,
            (Some(RestoreFailure::EvictedCap), _) => {
                Self::Evicted(drop_reason.unwrap_or(DropReason::EvictedCap))
            }
            (Some(RestoreFailure::EvictedLowSpace), _) => {
                Self::Evicted(drop_reason.unwrap_or(DropReason::EvictedLowSpace))
            }
            (Some(f), Some(drop))
                if matches!(
                    drop,
                    DropReason::EvictedCap
                        | DropReason::EvictedLowSpace
                        | DropReason::Explicit
                        | DropReason::LineageBound
                        | DropReason::WriteFailed
                        | DropReason::Superseded
                ) =>
            {
                let _ = f;
                Self::Evicted(drop)
            }
            (Some(f), _) => Self::Unusable(f),
        }
    }
}

/// Per-candidate restore diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CandidateReport {
    pub snap: BlockKey,
    pub anchor_page: BlockKey,
    pub block_idx: u32,
    pub token_end: usize,
    pub accepted: bool,
    pub verdict: CandidateVerdict,
    pub failure: Option<RestoreFailure>,
    pub drop_reason: Option<DropReason>,
    pub eviction_id: Option<u64>,
    pub missing_asset: Option<RecordKey>,
    pub detail: String,
}

/// Full restore report. `effective_tokens` always equals
/// `(block_idx + 1) * page_tokens` of the selected snapshot; a truncated
/// restore carries the actual rejected candidates in `fallback_chain`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestoreReport {
    pub correlation_id: u64,
    pub initial_deepest_candidate: Option<BlockKey>,
    pub selected: Option<BlockKey>,
    pub fallback_chain: Vec<CandidateReport>,
    pub final_reason: String,
    pub effective_tokens: usize,
    pub structural_tokens: usize,
    pub truncated: bool,
    pub missing_asset: Option<RecordKey>,
    pub drop_reason: Option<DropReason>,
    /// First prompt page whose structural walk stopped (missing node or no
    /// readable source), plus its starting token position.
    pub first_unmatched_page_idx: Option<usize>,
    pub first_unmatched_token_pos: Option<usize>,
    /// Deepest contiguous prompt page that was structurally matched/readable.
    pub deepest_matching_page_idx: Option<usize>,
    /// Why the structural walk stopped (`None` = full prompt matched).
    pub structural_stop_reason: Option<RestoreFailure>,
    pub structural_stop_drop_reason: Option<DropReason>,
    pub structural_stop_asset: Option<RecordKey>,
    /// Deepest usable (selected) snapshot vs the structural match above.
    pub deepest_usable_snapshot: Option<BlockKey>,
    pub deepest_usable_page_idx: Option<usize>,
    pub deepest_usable_tokens: usize,
    /// Run-local opaque eviction event ID linking this miss to grave/drop
    /// ring event `DropEvent::seq`.
    pub eviction_id: Option<u64>,
    pub lease: Option<u64>,
    pub pages_from_gpu: usize,
    pub pages_from_ram: usize,
    pub pages_from_disk: usize,
    pub tail_blocks_needed: usize,
}

/// Rejection reason for `request_write` / snapshot admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WriteReject {
    Oversize,
    CapFullNoVictim,
    LowSpaceUnwinnable,
    MissingDependency(String),
    UnknownSnapshot,
}

impl WriteReject {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Oversize => "oversize",
            Self::CapFullNoVictim => "cap_full_no_safe_victim",
            Self::LowSpaceUnwinnable => "low_space_unwinnable",
            Self::MissingDependency(_) => "missing_dependency_closure",
            Self::UnknownSnapshot => "unknown_snapshot",
        }
    }
}

/// Outcome of a reservation request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReserveOutcome {
    Reserved { generation: u64 },
    Duplicate { generation: Option<u64> },
    Rejected(WriteReject),
}

/// Bounded eviction/delete/drop ring entry for telemetry correlation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DropEvent {
    pub seq: u64,
    pub key: RecordKey,
    pub reason: DropReason,
    pub block_idx: u32,
    pub token_end: usize,
    pub lineage: String,
}

#[cfg(test)]
impl DropEvent {
    /// Run-local opaque eviction event ID matching `Grave::eviction_id`.
    pub fn eviction_id(&self) -> u64 {
        self.seq
    }
}

/// All telemetry derived from the ledger/records (no independent counters
/// that could drift).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoreMetrics {
    pub used_bytes: u64,
    pub reserved_bytes: u64,
    pub reclaimable_bytes: u64,
    pub pending_jobs: u64,
    pub snap_bytes: u64,
    pub page_bytes: u64,
    pub tail_bytes: u64,
    pub snap_count: u64,
    pub page_count: u64,
    pub tail_count: u64,
    pub retained_closure_bytes: u64,
    pub orphan_bytes: u64,
    pub free_bytes: u64,
    pub max_snaps_per_lineage_seen: u64,
    pub evictions_by_reason: Vec<(DropReason, u64)>,
    pub evictions_by_reason_kind: Vec<(DropReason, RecordKind, u64)>,
    pub rejects_by_reason: Vec<(String, u64)>,
    pub rejects_by_reason_kind: Vec<(String, RecordKind, u64)>,
    pub restores_ok: u64,
    pub restores_truncated: u64,
    pub restore_fallbacks: u64,
    pub writes_committed: u64,
    pub write_failures: u64,
    pub delete_retry_total: u64,
    pub snap_lineage_count: u64,
    pub restore_truncated_by_reason: Vec<(String, u64)>,
    pub restore_fallback_by_reason: Vec<(String, u64)>,
    pub restore_eviction_miss_by_reason: Vec<(String, u64)>,
    pub restore_structural_stop_by_reason: Vec<(String, u64)>,
    pub drop_ring: VecDeque<DropEvent>,
}

/// Configuration for the state machine. Bytes are the single unit of
/// accounting throughout; simulation tests scale them to model "units".
#[derive(Clone, Debug)]
pub struct CoreConfig {
    pub cap_bytes: u64,
    /// Filesystem free-space reserve (volume policy), enforced before writes.
    pub min_free_bytes: u64,
    /// `MAX_SNAPS_PER_LINEAGE`: deepest + system + geometric fallbacks.
    pub max_snaps_per_lineage: usize,
    /// Conservative disk bytes assumed for a page that only exists in memory
    /// when computing marginal snapshot retention cost.
    pub page_disk_hint: u64,
    /// Maximum snapshot bytes per lineage (optional quota; 0 = unlimited).
    pub max_snap_bytes_per_lineage: u64,
    /// Host RAM page-payload budget in bytes (`--kv-ram-mib`; 0 = unbounded/disabled).
    pub ram_budget_bytes: usize,
    pub drop_ring_cap: usize,
    pub grave_cap: u64,
}

impl CoreConfig {
    pub fn new(cap_bytes: u64) -> Self {
        Self {
            cap_bytes,
            min_free_bytes: 0,
            max_snaps_per_lineage: 3,
            page_disk_hint: 2,
            max_snap_bytes_per_lineage: 0,
            ram_budget_bytes: 0,
            drop_ring_cap: 256,
            grave_cap: 4096,
        }
    }
}

/// Counters that are transition-triggered (each transition increments once).
#[derive(Clone, Debug, Default)]
pub struct Counters {
    pub evictions: Vec<(DropReason, u64)>,
    pub evictions_by_kind: Vec<(DropReason, RecordKind, u64)>,
    pub rejects: Vec<(String, u64)>,
    pub rejects_by_kind: Vec<(String, RecordKind, u64)>,
    pub restores_ok: u64,
    pub restores_truncated: u64,
    pub restore_fallbacks: u64,
    pub writes_committed: u64,
    pub write_failures: u64,
    pub snapshots_admitted: u64,
    pub snapshots_rejected: u64,
    pub delete_retries: u64,
    pub ram_evictions: u64,
    pub restore_truncated_by_reason: Vec<(String, u64)>,
    pub restore_fallback_by_reason: Vec<(String, u64)>,
    pub restore_eviction_miss_by_reason: Vec<(String, u64)>,
    pub restore_structural_stop_by_reason: Vec<(String, u64)>,
}

fn bump_kind_eviction(
    agg: &mut Vec<(DropReason, u64)>,
    by_kind: &mut Vec<(DropReason, RecordKind, u64)>,
    reason: DropReason,
    kind: RecordKind,
) {
    if let Some((_, n)) = agg.iter_mut().find(|(r, _)| *r == reason) {
        *n += 1;
    } else {
        agg.push((reason, 1));
    }
    if let Some((_, _, n)) = by_kind
        .iter_mut()
        .find(|(r, k, _)| *r == reason && *k == kind)
    {
        *n += 1;
    } else {
        by_kind.push((reason, kind, 1));
    }
}

fn bump_kind_reject(
    agg: &mut Vec<(String, u64)>,
    by_kind: &mut Vec<(String, RecordKind, u64)>,
    reason: &str,
    kind: RecordKind,
) {
    if let Some((_, n)) = agg.iter_mut().find(|(r, _)| r == reason) {
        *n += 1;
    } else {
        agg.push((reason.to_string(), 1));
    }
    if let Some((_, _, n)) = by_kind
        .iter_mut()
        .find(|(r, k, _)| r == reason && *k == kind)
    {
        *n += 1;
    } else {
        by_kind.push((reason.to_string(), kind, 1));
    }
}

fn bump_labeled(list: &mut Vec<(String, u64)>, label: &str) {
    if let Some((_, n)) = list.iter_mut().find(|(r, _)| r == label) {
        *n += 1;
    } else {
        list.push((label.to_string(), 1));
    }
}

impl Counters {
    pub fn bump_restore_eviction_miss(&mut self, label: &str) {
        bump_labeled(&mut self.restore_eviction_miss_by_reason, label);
    }

    pub fn bump_restore_structural_stop(&mut self, label: &str) {
        bump_labeled(&mut self.restore_structural_stop_by_reason, label);
    }

    pub fn bump_eviction_kind(&mut self, reason: DropReason, kind: RecordKind) {
        bump_kind_eviction(&mut self.evictions, &mut self.evictions_by_kind, reason, kind);
    }

    pub fn bump_reject_kind(&mut self, reason: &str, kind: RecordKind) {
        bump_kind_reject(&mut self.rejects, &mut self.rejects_by_kind, reason, kind);
    }
}
