//! Refcounted global KV pages and 16-token sub-page radix blocks.
//!
//! A block's KV payload lives in exactly one tier: `Resident` on GPU, `Ram`
//! in the host-RAM tier, `PendingDisk` while a tracked disk write is in
//! flight (readable from the disk tier's in-flight map), or `Disk` once
//! the writer commits it. `pin_children` counts
//! every structural child regardless of tier; `resident_children` counts
//! only children whose `loc` is `Resident`, so a parent can spill to RAM
//! once its leaves have left the GPU while the tree stays intact.

use super::disk_tier::{DiskAck, DiskAckOutcome, DiskDropCounts, DiskDropReason, DiskKvTier, DiskTierStats, DiscoveredBlock, EnqueueSkip};
use super::ram_tier::{RamEvictions, RamKvTier, RamSnapEntry};
use super::snaps::{SnapCache, SnapTier, SwaTailSnap};
use crate::cuda::{cudaStreamSynchronize, cuda_check, CudaStream, PinnedRing, PINNED_RING_SLOTS};
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::{bail, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const RADIX_SUB_ALIGN: usize = 16;
/// Bounded parking lot for `Ram` pages whose disk enqueue was transiently
/// rejected (queue full): flushed, in order, by `reconcile_disk_acks()`.
/// A page is pruned only when parking also fails (cap full / no disk).
pub const DEFERRED_DISK_MAX_PAGES: usize = 64;
pub const DEFERRED_DISK_MAX_BYTES: usize = 32 * 1024 * 1024;
pub const DEFERRED_SNAP_MAX_JOBS: usize = 64;
pub const DEFERRED_SNAP_MAX_BYTES: usize = 512 * 1024 * 1024;
const PRUNE_EVENTS_CAP: usize = 256;
const PRUNE_WARN_INTERVAL: Duration = Duration::from_secs(2);
const PRUNE_WARN_FIRST: u32 = 5;

/// One `prune_spilled_block` event, drained via `take_prune_events()`.
/// `descendants_removed` is retained for event schema compatibility and is
/// always 0 under leaf-only pruning (descendants are never cascaded).
#[derive(Debug, Clone)]
pub struct DiskPruneEvent {
    pub page_idx: usize,
    pub block_hash: u64,
    pub reason: &'static str,
    pub had_durable_copy: bool,
    pub descendants_removed: usize,
    pub hit_turn_ckpt: bool,
    pub disk_pending_jobs: u64,
    pub disk_pending_bytes: u64,
}

#[derive(Clone)]
struct DeferredDiskPage {
    hash: u64,
    parent_hash: u64,
    block_idx: u32,
    block_len: u16,
    bytes: Vec<u8>,
}

#[derive(Clone)]
struct DeferredDiskSnap { hash: u64, block_idx: u32, bytes: Vec<u8> }

#[derive(Clone, Copy)]
struct AncestorDesc {
    hash: u64,
    parent_hash: u64,
    block_idx: usize,
    block_len: usize,
    loc: BlockLoc,
    depth: usize,
}

#[inline]
pub fn hash_span(prev_hash: u64, tokens: &[u32]) -> u64 {
    let mut h = prev_hash ^ 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
        h ^= h >> 29;
    }
    h
}

/// Where a radix block's KV payload currently lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockLoc {
    Resident(i32),
    Ram(u64),
    PendingDisk { hash: u64, gen: u64 },
    Disk(u64),
    /// Direct disk spill whose enqueue was transiently rejected; payload is parked in `deferred_disk_pages` and the physical page is already freed.
    DeferredDisk(u64),
    /// Confirmed-missing spilled block with structural descendants: payload is gone, entry kept only as a chain anchor, never re-probed on disk.
    Dead,
}

impl BlockLoc {
    /// GPU page index iff this block is resident on GPU.
    pub fn resident_page(self) -> Option<i32> {
        match self {
            BlockLoc::Resident(p) => Some(p),
            _ => None,
        }
    }
    /// Hash of a spilled (non-`Resident`) payload, if any.
    pub fn spilled_hash(self) -> Option<u64> {
        match self {
            BlockLoc::Ram(h) | BlockLoc::Disk(h) | BlockLoc::DeferredDisk(h) => Some(h),
            BlockLoc::PendingDisk { hash, .. } => Some(hash),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct RadixBlock {
    pub hash: u64,
    pub parent_hash: u64,
    pub block_idx: usize,
    pub block_len: usize, // 128 for full page, or 16..112 for tail sub-page
    pub loc: BlockLoc,
    pub pin_children: u32,      // structural children in any tier
    pub resident_children: u32, // children whose loc is Resident(_)
    pub last_tick: u64,
}

#[derive(Clone)]
pub struct InFlightPrefix {
    pub req_id: u64,
    pub prefix_hashes: Vec<(usize, u64)>, // (aligned_len, hash) checkpoints
}

pub struct RadixKvManager {
    pub active_refs: Vec<u32>, // active sequences currently using phys page
    pub block_refs: Vec<u32>,  // RadixBlock entries pointing to phys page
    pub blocks: FxHashMap<u64, RadixBlock>,
    pub swa_snaps: SnapCache,
    pub in_flight: Vec<InFlightPrefix>,
    pub tick: u64,
    pub hits_tokens: u64,
    pub hits_count: u64,
    pub evictions: u64,
    /// Actual no-snap miss decisions; cached retries do not re-count.
    pub miss_no_snap: u64,
    /// Full-prompt restore misses: prompt_hash -> (reject_reason, structural_tokens).
    /// Cleared whenever a snapshot is inserted so a later snap is never hidden.
    pub(super) restore_miss_cache: FxHashMap<u64, (&'static str, usize)>,
    pub(super) ram_tier: RamKvTier,
    pub(super) disk_tier: Option<DiskKvTier>,
    /// Hashes known to have an SWA-only snap on disk (discovery + enqueue).
    pub(super) disk_snaps: FxHashSet<u64>,
    /// Hashes already persisted (or queued) as page files on disk; ensures
    /// shared root ancestors are written once so disk branches survive restarts.
    pub(super) disk_persisted: FxHashSet<u64>,
    /// Ancestor pages enqueued via `ensure_ancestors_on_disk` (still in
    /// flight): hash -> tracked `gen`. Promotion to `disk_persisted`
    /// happens only on a matching `Committed` ack.
    pub(super) pending_disk_pages: FxHashMap<u64, u64>,
    /// SWA snaps enqueued to disk but not yet committed: hash -> `gen`.
    /// Distinct from durable `disk_snaps`.
    pub(super) pending_disk_snaps: FxHashMap<u64, u64>,
    pub(super) spill_ring: Option<PinnedRing>,
    pub(super) spill_stream: Option<CudaStream>,
    /// `parent_hash -> child hashes`, maintained by `insert_block` /
    /// `remove_block_entry` so subtree walks are `O(|subtree|)`. Sibling
    /// modules insert into `blocks` directly, so `ensure_children_index`
    /// rebuilds once whenever `blocks.len()` diverges from the count
    /// recorded at the last sync.
    children: FxHashMap<u64, Vec<u64>>,
    children_indexed_len: usize,
    deferred_disk_pages: VecDeque<DeferredDiskPage>,
    deferred_disk_bytes: usize,
    deferred_disk_snaps: VecDeque<DeferredDiskSnap>,
    deferred_disk_snap_bytes: usize,
    prune_events: VecDeque<DiskPruneEvent>,
    prune_warn_emitted: u32,
    prune_warn_suppressed: u64,
    last_prune_warn: Option<Instant>,
}

impl RadixKvManager {
    pub fn new(max_global_pages: usize) -> Self {
        Self {
            active_refs: vec![0u32; max_global_pages],
            block_refs: vec![0u32; max_global_pages],
            blocks: FxHashMap::default(),
            swa_snaps: SnapCache::with_configured_budget(),
            in_flight: Vec::new(),
            tick: 0,
            hits_tokens: 0,
            hits_count: 0,
            evictions: 0,
            miss_no_snap: 0,
            restore_miss_cache: FxHashMap::default(),
            ram_tier: RamKvTier::new(0),
            disk_tier: None,
            disk_snaps: FxHashSet::default(),
            disk_persisted: FxHashSet::default(),
            pending_disk_pages: FxHashMap::default(),
            pending_disk_snaps: FxHashMap::default(),
            spill_ring: None,
            spill_stream: None,
            children: FxHashMap::default(),
            children_indexed_len: 0,
            deferred_disk_pages: VecDeque::new(),
            deferred_disk_bytes: 0,
            deferred_disk_snaps: VecDeque::new(),
            deferred_disk_snap_bytes: 0,
            prune_events: VecDeque::new(),
            prune_warn_emitted: 0,
            prune_warn_suppressed: 0,
            last_prune_warn: None,
        }
    }

    pub fn disk_tier_ref(&self) -> Option<&DiskKvTier> { self.disk_tier.as_ref() }

    pub fn new_with_tiers(
        max_global_pages: usize,
        page_bytes: usize,
        ram_budget_bytes: usize,
        disk: Option<(DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>)>,
        stream: CudaStream,
    ) -> Result<Self> {
        let mut mgr = Self::new(max_global_pages);
        mgr.ram_tier = RamKvTier::new(ram_budget_bytes);
        let (mut spill_ring, mut spill_stream) = (None, None);
        if (ram_budget_bytes > 0 || disk.is_some()) && page_bytes > 0 {
            // Slots must hold a whole spilled page; the hardcoded
            // 532,480 B slot only matches 13 global layers.
            spill_ring = Some(PinnedRing::with_slot_bytes(page_bytes)?);
            spill_stream = Some(stream);
        }
        if let Some((tier, discovered, snaps)) = disk {
            mgr.disk_tier = Some(tier);
            mgr.attach_discovered_disk_blocks(&discovered, snaps);
        }
        mgr.spill_ring = spill_ring;
        mgr.spill_stream = spill_stream;
        Ok(mgr)
    }

    fn index_child(&mut self, parent_hash: u64, child: u64) { if parent_hash == 0 || parent_hash == child { return; } let entry = self.children.entry(parent_hash).or_default(); if !entry.contains(&child) { entry.push(child); } }

    fn unindex_child(&mut self, parent_hash: u64, child: u64) {
        if parent_hash == 0 { return; }
        if let Some(entry) = self.children.get_mut(&parent_hash) {
            entry.retain(|&c| c != child);
            if entry.is_empty() { self.children.remove(&parent_hash); }
        }
    }

    fn rebuild_children_index(&mut self) { let edges: Vec<(u64, u64)> = self.blocks.values().filter(|b| b.parent_hash != 0).map(|b| (b.parent_hash, b.hash)).collect(); self.children.clear(); for (parent, child) in edges { self.index_child(parent, child); } self.children_indexed_len = self.blocks.len(); }

    fn ensure_children_index(&mut self) { if self.children_indexed_len != self.blocks.len() { self.rebuild_children_index(); }
    }

    /// Insert (or replace) a block, keeping `children` duplicate-free.
    pub(super) fn insert_block(&mut self, blk: RadixBlock) {
        if let Some(old) = self.blocks.get(&blk.hash) { if old.parent_hash != blk.parent_hash { self.unindex_child(old.parent_hash, blk.hash); } }
        let (parent, hash) = (blk.parent_hash, blk.hash); self.blocks.insert(hash, blk); self.index_child(parent, hash); self.children_indexed_len = self.blocks.len();
    }

    fn remove_block_entry(&mut self, h: u64) -> Option<RadixBlock> {
        let blk = self.blocks.remove(&h)?;
        if blk.parent_hash != 0 { self.unindex_child(blk.parent_hash, h); }
        self.children_indexed_len = self.blocks.len();
        Some(blk)
    }

    #[allow(dead_code)]
    pub(super) fn clear_blocks(&mut self) { self.blocks.clear(); self.children.clear(); self.children_indexed_len = 0; }

    pub fn alloc_pages(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        self.reconcile_disk_acks();
        while kv.free_pages.len() < n {
            let progressed = if self.ram_tier.is_enabled() || self.disk_tier.is_some() { self.spill_one_leaf(kv) || self.evict_one_leaf(kv) } else { self.evict_one_leaf(kv) };
            if !progressed { bail!("KV OOM even after radix eviction: need {}, free {}", n, kv.free_pages.len()); }
        }
        let pages = kv.alloc_pages(n)?;
        for &p in &pages { self.active_refs[p as usize] = 1; }
        Ok(pages)
    }

    pub fn release_pages(&mut self, kv: &mut PagedKvPool, pages: &[i32]) {
        for &p in pages {
            let idx = p as usize;
            if self.active_refs[idx] > 0 { self.active_refs[idx] -= 1; if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(p); } }
        }
    }

    /// Drop all manager disk-ghost state for `h` and, for `Disk` /
    /// `PendingDisk` blocks (or a durable snap), enqueue disk deletes so
    /// evicted records do not consume quota or resurrect on restart.
    /// `Ram` blocks keep their disk-page copy (shared ancestor persistence).
    fn discard_disk_state(&mut self, h: u64, loc: BlockLoc) {
        let had_snap = self.disk_snaps.remove(&h);
        self.disk_persisted.remove(&h);
        self.pending_disk_snaps.remove(&h);
        self.pending_disk_pages.remove(&h);
        if let Some(disk) = self.disk_tier.as_ref() {
            match loc {
                BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } => disk.enqueue_delete_page(h),
                _ => {}
            }
            if had_snap { disk.enqueue_delete_snap(h); }
        }
    }

    fn defer_disk_page(&mut self, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, bytes: Vec<u8>) -> bool {
        if self.disk_tier.is_none() || bytes.len() > DEFERRED_DISK_MAX_BYTES
            || self.deferred_disk_pages.len() >= DEFERRED_DISK_MAX_PAGES
            || self.deferred_disk_bytes.saturating_add(bytes.len()) > DEFERRED_DISK_MAX_BYTES
            || self.deferred_disk_pages.iter().any(|d| d.hash == hash) { return false; }
        self.deferred_disk_bytes += bytes.len();
        self.deferred_disk_pages.push_back(DeferredDiskPage { hash, parent_hash, block_idx, block_len, bytes });
        true
    }

    fn pop_deferred_front(&mut self) -> Option<DeferredDiskPage> {
        let entry = self.deferred_disk_pages.pop_front()?;
        self.deferred_disk_bytes = self.deferred_disk_bytes.saturating_sub(entry.bytes.len());
        Some(entry)
    }

    #[allow(dead_code)]
    pub(super) fn deferred_disk_page_count(&self) -> usize { self.deferred_disk_pages.len() }
    #[allow(dead_code)]
    pub(super) fn deferred_disk_bytes(&self) -> usize { self.deferred_disk_bytes }

    fn defer_disk_snap(&mut self, hash: u64, block_idx: u32, bytes: Vec<u8>) -> bool {
        if self.disk_tier.is_none() || bytes.len() > DEFERRED_SNAP_MAX_BYTES
            || self.deferred_disk_snaps.len() >= DEFERRED_SNAP_MAX_JOBS
            || self.deferred_disk_snap_bytes.saturating_add(bytes.len()) > DEFERRED_SNAP_MAX_BYTES
            || self.deferred_disk_snaps.iter().any(|d| d.hash == hash) { return false; }
        self.deferred_disk_snap_bytes += bytes.len();
        self.deferred_disk_snaps.push_back(DeferredDiskSnap { hash, block_idx, bytes });
        true
    }

    fn pop_deferred_disk_snap_front(&mut self) -> Option<DeferredDiskSnap> {
        let entry = self.deferred_disk_snaps.pop_front()?;
        self.deferred_disk_snap_bytes = self.deferred_disk_snap_bytes.saturating_sub(entry.bytes.len());
        Some(entry)
    }

    #[allow(dead_code)]
    pub(super) fn deferred_disk_snap_count(&self) -> usize { self.deferred_disk_snaps.len() }
    #[allow(dead_code)]
    pub(super) fn deferred_disk_snap_bytes(&self) -> usize { self.deferred_disk_snap_bytes }

    /// Enqueue an SWA snap to disk, parking it in the bounded deferred-snap
    /// queue on transient rejection so `reconcile_disk_acks` retries it.
    /// A new pending snap is a snap-availability transition: clear the
    /// restore-miss cache so a cached miss cannot hide it.
    fn enqueue_snap_tracked_or_defer(&mut self, h: u64, block_idx: u32, bytes: Vec<u8>) -> bool {
        if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { return true; }
        let Some(disk) = self.disk_tier.as_ref() else { return false };
        match disk.enqueue_snap_tracked_at_ex(h, block_idx, Arc::from(bytes.as_slice())) {
            Ok(gen) => { self.pending_disk_snaps.insert(h, gen); self.restore_miss_cache.clear(); true }
            Err(EnqueueSkip::Duplicate) => true,
            // Permanent failures are not parked: deferring them would
            // head-of-line block the deferred queue forever.
            Err(EnqueueSkip::Unrecoverable(reason)) => { tracing::warn!(hash = h, ?reason, "dropping snap with unrecoverable disk enqueue failure"); false }
            Err(EnqueueSkip::Transient(_)) => self.defer_disk_snap(h, block_idx, bytes),
        }
    }

    /// Retry parked snaps in FIFO order, stopping at the first rejection
    /// (the snap API has no `Duplicate` distinction, so `None` is treated
    /// as backpressure and the queue order is preserved).
    fn flush_deferred_disk_snaps(&mut self) {
        if self.disk_tier.is_none() { return; }
        while let Some(front) = self.deferred_disk_snaps.front() {
            let (h, block_idx) = (front.hash, front.block_idx);
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { self.pop_deferred_disk_snap_front(); continue; }
            let payload: Arc<[u8]> = Arc::from(&front.bytes[..]);
            let Some(disk) = self.disk_tier.as_ref() else { break };
            match disk.enqueue_snap_tracked_at_ex(h, block_idx, payload) {
                Ok(gen) => { self.pop_deferred_disk_snap_front(); self.pending_disk_snaps.insert(h, gen); self.restore_miss_cache.clear(); }
                Err(EnqueueSkip::Duplicate) => { self.pop_deferred_disk_snap_front(); self.disk_snaps.insert(h); self.restore_miss_cache.clear(); }
                // Transient backpressure preserves FIFO order; a permanent
                // failure drops only this entry instead of blocking the queue.
                Err(EnqueueSkip::Transient(_)) => break,
                Err(EnqueueSkip::Unrecoverable(reason)) => { tracing::warn!(hash = h, ?reason, "dropping deferred snap with unrecoverable disk enqueue failure"); self.pop_deferred_disk_snap_front(); }
            }
        }
    }

    /// Retry parked pages in FIFO order, stopping at the first backpressure
    /// rejection so a full disk queue cannot reorder or starve entries.
    fn flush_deferred_disk_pages(&mut self) {
        if self.disk_tier.is_none() { return; }
        let mut parents: Vec<u64> = Vec::new();
        while let Some(front) = self.deferred_disk_pages.front() {
            let (hash, parent_hash, block_idx, block_len) = (front.hash, front.parent_hash, front.block_idx, front.block_len);
            let payload: Arc<[u8]> = Arc::from(&front.bytes[..]);
            let stale = !matches!(self.blocks.get(&hash).map(|b| b.loc), Some(BlockLoc::Ram(h)) | Some(BlockLoc::DeferredDisk(h)) if h == hash) || self.disk_persisted.contains(&hash) || self.pending_disk_pages.contains_key(&hash);
            if stale { self.pop_deferred_front(); continue; }
            let res = {
                let Some(disk) = self.disk_tier.as_ref() else { break };
                disk.enqueue_page_tracked_ex(hash, parent_hash, block_idx, block_len, payload)
            };
            match res {
                Ok(gen) => {
                    self.pop_deferred_front();
                    self.pending_disk_pages.insert(hash, gen);
                    if let Some(blk) = self.blocks.get_mut(&hash) { if blk.loc.spilled_hash() == Some(hash) && matches!(blk.loc, BlockLoc::Ram(_) | BlockLoc::DeferredDisk(_)) { blk.loc = BlockLoc::PendingDisk { hash, gen }; } }
                    if !parents.contains(&parent_hash) { parents.push(parent_hash); }
                }
                Err(EnqueueSkip::Duplicate) => {
                    self.pop_deferred_front(); self.disk_persisted.insert(hash);
                    if let Some(blk) = self.blocks.get_mut(&hash) { if blk.loc.spilled_hash() == Some(hash) && matches!(blk.loc, BlockLoc::Ram(_) | BlockLoc::DeferredDisk(_)) { blk.loc = BlockLoc::Disk(hash); } }
                }
                // Transient backpressure preserves FIFO order; a permanent
                // failure drops only this entry instead of blocking the queue.
                Err(EnqueueSkip::Transient(_)) => break,
                Err(EnqueueSkip::Unrecoverable(reason)) => { tracing::warn!(hash, ?reason, "dropping deferred page with unrecoverable disk enqueue failure"); self.pop_deferred_front(); }
            }
        }
        if !parents.is_empty() { self.ensure_ancestors_on_disk(None, &parents); }
    }

    /// Drain gen-tagged acks only (`take_acks`); the gen-less
    /// dropped/evicted key queue is never consulted here, as it cannot
    /// distinguish a stale drop from a re-enqueue. Deferred spills are
    /// retried after the acks so promotions above are honoured.
    pub(super) fn reconcile_disk_acks(&mut self) {
        self.attach_ready_disk_warmup();
        if self.disk_tier.is_some() {
            let acks = self.disk_tier.as_ref().map(|t| t.take_acks()).unwrap_or_default();
            for ack in acks { self.apply_disk_ack(ack); }
        }
        self.flush_deferred_disk_pages();
        self.flush_deferred_disk_snaps();
    }

    #[allow(dead_code)]
    pub(super) fn poll_disk_acks(&mut self) { self.reconcile_disk_acks(); }

    fn apply_disk_ack(&mut self, ack: DiskAck) {
        match ack.outcome {
            DiskAckOutcome::Committed => {
                if ack.is_snap {
                    if self.pending_disk_snaps.get(&ack.hash) == Some(&ack.gen) {
                        self.pending_disk_snaps.remove(&ack.hash);
                        self.disk_snaps.insert(ack.hash);
                        self.restore_miss_cache.clear();
                    }
                } else {
                    if self.pending_disk_pages.get(&ack.hash) == Some(&ack.gen) {
                        self.pending_disk_pages.remove(&ack.hash);
                        self.disk_persisted.insert(ack.hash);
                    }
                    if let Some(blk) = self.blocks.get_mut(&ack.hash) {
                        match blk.loc {
                            BlockLoc::PendingDisk { hash, gen } if hash == ack.hash && gen == ack.gen => {
                                blk.loc = BlockLoc::Disk(ack.hash);
                                self.disk_persisted.insert(ack.hash);
                            }
                            BlockLoc::Resident(_) | BlockLoc::Disk(_) => { self.disk_persisted.insert(ack.hash); }
                            _ => {}
                        }
                    }
                }
            }
            DiskAckOutcome::Dropped(_) => {
                // Always clear gen-matched pending tracking in both maps,
                // regardless of current loc (Resident/Ram ancestors must
                // not wedge `ensure_ancestors_on_disk`), but prune only a
                // gen-matching `PendingDisk` — never a live `Disk`.
                if self.pending_disk_snaps.get(&ack.hash) == Some(&ack.gen) {
                    self.pending_disk_snaps.remove(&ack.hash);
                    if ack.is_snap { self.disk_snaps.remove(&ack.hash); }
                }
                if self.pending_disk_pages.get(&ack.hash) == Some(&ack.gen) {
                    self.pending_disk_pages.remove(&ack.hash);
                }
                if !ack.is_snap && matches!(self.blocks.get(&ack.hash).map(|b| b.loc), Some(BlockLoc::PendingDisk { hash, gen }) if hash == ack.hash && gen == ack.gen) {
                    self.prune_spilled_block_with_reason(ack.hash, "disk_dropped");
                }
            }
            DiskAckOutcome::Evicted => {
                // Gen-less eviction removes durable state only. A newer
                // in-flight `PendingDisk` write is untouched: no prune
                // and no clearing of `pending_disk_*`.
                if ack.is_snap {
                    self.disk_snaps.remove(&ack.hash);
                    self.restore_miss_cache.clear();
                } else {
                    self.disk_persisted.remove(&ack.hash);
                    if matches!(self.blocks.get(&ack.hash).map(|b| b.loc), Some(BlockLoc::Disk(_))) {
                        // Leaf-only prune returns false for a parent with
                        // durable children: tombstone it as `Dead` instead
                        // of leaving a ghost `Disk` block.
                        if !self.prune_spilled_block_with_reason(ack.hash, "disk_evicted") {
                            self.tombstone_dead_spilled_block(ack.hash);
                        }
                    }
                }
            }
        }
    }

    /// Remove one non-resident leaf block (no-op for missing, `Resident`,
    /// or a block with structural children in any tier). A non-leaf parent
    /// is kept until its children are gone: pruning never cascades into
    /// durable RAM/Disk descendants. Only `parent.pin_children` is
    /// decremented.
    pub(super) fn prune_spilled_block(&mut self, h: u64) -> bool {
        self.prune_spilled_block_with_reason(h, "spilled")
    }

    fn prune_spilled_block_with_reason(&mut self, h: u64, reason: &'static str) -> bool {
        let (root_loc, page_idx, parent_hash) = match self.blocks.get(&h).map(|b| (b.loc, b.block_idx, b.parent_hash)) {
            Some(v) => v,
            None => return false,
        };
        if !matches!(root_loc, BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. }) {
            return false;
        }
        self.ensure_children_index();
        if self.children.get(&h).is_some_and(|children| !children.is_empty()) {
            return false;
        }
        let had_durable_copy = self.disk_persisted.contains(&h) || matches!(root_loc, BlockLoc::Disk(_));
        let hit_turn_ckpt = self.swa_snaps.get_mut(&h).is_some_and(|s| s.tier == SnapTier::TurnCkpt);
        let (disk_pending_jobs, disk_pending_bytes) = self.disk_tier.as_ref().map(|t| (t.pending_jobs(), t.pending_bytes())).unwrap_or((0, 0));
        if self.remove_block_entry(h).is_none() { return false; }
        if let BlockLoc::Ram(rh) = root_loc { self.ram_tier.remove_page(rh); self.ram_tier.remove_snap(rh); }
        self.discard_disk_state(h, root_loc);
        self.swa_snaps.remove(&h);
        if parent_hash != 0 {
            if let Some(par) = self.blocks.get_mut(&parent_hash) { par.pin_children = par.pin_children.saturating_sub(1); }
        }
        self.record_prune_event(&DiskPruneEvent {
            page_idx, block_hash: h, reason, had_durable_copy, descendants_removed: 0,
            hit_turn_ckpt, disk_pending_jobs, disk_pending_bytes,
        });
        true
    }

    /// Confirmed-missing spilled block: prune a leaf, else tombstone it as
    /// `Dead` — descendants stay intact, parent counts are untouched, and
    /// subsequent restores never re-probe its disk path.
    pub(super) fn tombstone_dead_spilled_block(&mut self, h: u64) {
        let loc = match self.blocks.get(&h).map(|b| b.loc) {
            Some(l) if matches!(l, BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. }) => l,
            _ => return,
        };
        self.ensure_children_index();
        if self.children.get(&h).is_none_or(Vec::is_empty) { self.prune_spilled_block(h); return; }
        if let BlockLoc::Ram(rh) = loc { self.ram_tier.remove_page(rh); self.ram_tier.remove_snap(rh); }
        self.discard_disk_state(h, loc);
        self.swa_snaps.remove(&h);
        if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Dead; }
    }

    fn record_prune_event(&mut self, event: &DiskPruneEvent) {
        if self.prune_events.len() >= PRUNE_EVENTS_CAP { self.prune_events.pop_front(); }
        self.prune_events.push_back(event.clone());
        if self.prune_warn_emitted < PRUNE_WARN_FIRST || self.last_prune_warn.is_none_or(|t| t.elapsed() >= PRUNE_WARN_INTERVAL) {
            tracing::warn!(page_idx = event.page_idx, block_hash = event.block_hash, reason = event.reason, had_durable_copy = event.had_durable_copy, descendants_removed = event.descendants_removed, hit_turn_ckpt = event.hit_turn_ckpt, disk_pending_jobs = event.disk_pending_jobs, disk_pending_bytes = event.disk_pending_bytes, suppressed_prunes = self.prune_warn_suppressed, "radix disk prune");
            self.prune_warn_emitted += 1; self.last_prune_warn = Some(Instant::now()); self.prune_warn_suppressed = 0;
        } else { self.prune_warn_suppressed += 1; }
    }

    /// Persist un-persisted ancestors for every `starts` entry, deduplicated
    /// across chains and written root -> leaf. `Resident` ancestors are
    /// staged in chunks of `PINNED_RING_SLOTS` with one `cudaStreamSynchronize`
    /// per chunk instead of one per ancestor.
    fn ensure_ancestors_on_disk(&mut self, kv: Option<&PagedKvPool>, starts: &[u64]) {
        if self.disk_tier.is_none() { return; }
        let mut descs: Vec<AncestorDesc> = Vec::new();
        let mut seen_desc: FxHashSet<u64> = FxHashSet::default();
        for &start in starts {
            let (mut chain, mut visited, mut cur) = (Vec::new(), FxHashSet::default(), start);
            while cur != 0 && visited.insert(cur) && !self.disk_persisted.contains(&cur) { let Some(b) = self.blocks.get(&cur) else { break }; chain.push(AncestorDesc { hash: b.hash, parent_hash: b.parent_hash, block_idx: b.block_idx, block_len: b.block_len, loc: b.loc, depth: 0 }); cur = b.parent_hash; }
            for (depth, mut d) in chain.into_iter().rev().enumerate() { d.depth = depth; if seen_desc.insert(d.hash) { descs.push(d); } }
        }
        descs.sort_by_key(|d| d.depth);
        let staged: FxHashMap<u64, Arc<[u8]>> = match kv {
            Some(pool) => { let residents: Vec<&AncestorDesc> = descs.iter().filter(|d| matches!(d.loc, BlockLoc::Resident(_))).collect(); self.stage_resident_ancestors(pool, &residents) }
            None => FxHashMap::default(),
        };
        for d in &descs {
            if self.pending_disk_pages.contains_key(&d.hash) { continue; }
            let bytes: Option<Arc<[u8]>> = match d.loc {
                BlockLoc::Disk(_) => { self.disk_persisted.insert(d.hash); continue; }
                BlockLoc::PendingDisk { .. } => continue,
                BlockLoc::Ram(rh) => self.ram_tier.get_page(rh).map(|e| Arc::from(e.bytes.as_ref())),
                BlockLoc::Resident(_) => staged.get(&d.hash).cloned(),
                BlockLoc::DeferredDisk(_) | BlockLoc::Dead => None,
            };
            if let (Some(disk), Some(payload)) = (self.disk_tier.as_ref(), bytes) {
                if let Some(gen) = disk.enqueue_page_tracked(d.hash, d.parent_hash, d.block_idx as u32, d.block_len.min(u16::MAX as usize) as u16, payload) { self.pending_disk_pages.insert(d.hash, gen); }
            }
            if !self.disk_snaps.contains(&d.hash) && !self.pending_disk_snaps.contains_key(&d.hash) {
                let swa_opt: Option<Arc<[u8]>> = self.swa_snaps.get_mut(&d.hash).map(|s| Arc::from(s.swa_bytes.as_slice())).or_else(|| self.ram_tier.get_snap(d.hash).map(|s| Arc::from(s.swa_bytes.as_ref())));
                if let (Some(disk), Some(swa)) = (self.disk_tier.as_ref(), swa_opt) {
                    if let Some(gen) = disk.enqueue_snap_tracked_at(d.hash, d.block_idx as u32, swa) { self.pending_disk_snaps.insert(d.hash, gen); self.restore_miss_cache.clear(); }
                }
            }
        }
    }

    fn stage_resident_ancestors(&mut self, pool: &PagedKvPool, residents: &[&AncestorDesc]) -> FxHashMap<u64, Arc<[u8]>> {
        let mut out: FxHashMap<u64, Arc<[u8]>> = FxHashMap::default();
        let Some(stream) = self.spill_stream else { return out };
        if self.spill_ring.is_none() { return out; }
        let page_bytes = pool.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        for chunk in residents.chunks(PINNED_RING_SLOTS) {
            let mut slot_indices: Vec<Option<usize>> = vec![None; chunk.len()];
            {
                let Some(ring) = self.spill_ring.as_mut() else { return out };
                for (i, d) in chunk.iter().enumerate() {
                    let BlockLoc::Resident(pg) = d.loc else { continue };
                    let src = unsafe { (pool.global_pool.ptr as *const u8).add(pg as usize * page_bytes) } as *const std::ffi::c_void;
                    let (idx, slot) = ring.next_slot_indexed();
                    if slot.copy_to_pinned_async(src, page_bytes, stream).is_ok() { slot_indices[i] = Some(idx); }
                }
            }
            if cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix ancestor D2H sync").is_err() { continue; }
            if let Some(ring) = self.spill_ring.as_ref() { for (i, d) in chunk.iter().enumerate() { if let Some(idx) = slot_indices[i] { out.insert(d.hash, Arc::from(&ring.slot(idx).as_slice()[..page_bytes])); } } }
        }
        out
    }

    /// Forward RAM page evictions to disk. Already-durable (`disk_persisted`)
    /// and in-flight (`pending_disk_pages`) pages promote in place with zero
    /// re-enqueue; transient queue rejections park in the deferred queue
    /// instead of pruning durable descendants. Only a missing disk tier, an
    /// unrecoverable drop reason, or a full deferred queue prunes.
    fn forward_page_evictions(&mut self, kv: Option<&PagedKvPool>, evicted: RamEvictions) {
        let mut disk_parents: Vec<u64> = Vec::new();
        for (h, entry) in evicted.pages {
            if !self.blocks.get(&h).is_some_and(|b| b.loc == BlockLoc::Ram(h)) { continue; }
            if self.disk_persisted.contains(&h) { if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Disk(h); } continue; }
            if let Some(&gen) = self.pending_disk_pages.get(&h) { if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } continue; }
            if self.deferred_disk_pages.iter().any(|d| d.hash == h) { continue; }
            if self.disk_tier.is_none() { self.prune_spilled_block_with_reason(h, "no_disk_tier"); continue; }
            let bytes_arc: Arc<[u8]> = Arc::from(entry.bytes);
            let res = self.disk_tier.as_ref().expect("checked above")
                .enqueue_page_tracked_ex(h, entry.parent_hash, entry.block_idx, entry.block_len, Arc::clone(&bytes_arc));
            match res {
                Ok(gen) => {
                    self.pending_disk_pages.insert(h, gen);
                    if !disk_parents.contains(&entry.parent_hash) { disk_parents.push(entry.parent_hash); }
                    if let Some(blk) = self.blocks.get_mut(&h) { if blk.loc == BlockLoc::Ram(h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } }
                }
                Err(EnqueueSkip::Duplicate) => {
                    self.disk_persisted.insert(h); if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Disk(h); }
                }
                Err(EnqueueSkip::Unrecoverable(_)) => {
                    self.prune_spilled_block_with_reason(h, "disk_unrecoverable");
                }
                Err(EnqueueSkip::Transient(_)) => {
                    if !self.defer_disk_page(h, entry.parent_hash, entry.block_idx, entry.block_len, bytes_arc.to_vec()) {
                        self.prune_spilled_block_with_reason(h, "deferred_cap_full");
                    }
                }
            }
        }
        self.ensure_ancestors_on_disk(kv, &disk_parents);
        self.forward_snap_evictions(evicted.snaps);
    }

    /// Forward RAM snap evictions (from `insert_snap`) to disk as
    /// SWA-only payloads; tracked enqueues land in `pending_disk_snaps`
    /// and promote to `disk_snaps` only on a matching `Committed` ack.
    pub(super) fn forward_snap_evictions(&mut self, evicted: Vec<(u64, RamSnapEntry)>) {
        self.restore_miss_cache.clear();
        for (h, entry) in evicted {
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { continue; }
            let block_idx = self.blocks.get(&h).map_or(0, |b| b.block_idx as u32);
            self.enqueue_snap_tracked_or_defer(h, block_idx, entry.swa_bytes.to_vec());
        }
    }

    /// Spill `SnapCache` evictions to disk as SWA-only payloads (phase 1
    /// already stripped DFlash). No-op without a disk tier; never
    /// re-queue a `disk_snaps`/`pending_disk_snaps` hash, and record
    /// tracked enqueues in `pending_disk_snaps` only. The snap's KV
    /// pages stay `Resident`/`Ram` until spilled (or persisted by
    /// `ensure_ancestors_on_disk`).
    pub(super) fn spill_evicted_snaps(&mut self, evicted: Vec<(u64, SwaTailSnap)>) {
        if !evicted.is_empty() { self.reconcile_disk_acks(); }
        self.restore_miss_cache.clear();
        for (h, snap) in evicted {
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { continue; }
            let block_idx = self.blocks.get(&h).map_or(0, |b| b.block_idx as u32);
            self.enqueue_snap_tracked_or_defer(h, block_idx, snap.swa_bytes);
        }
    }

    /// Insert into the `SnapCache` and spill any evictions it produced
    /// to the disk tier. Every production snap insert goes through
    /// here so a budget eviction can never silently orphan a prefix.
    pub(super) fn insert_snap_with_disk_spill(&mut self, snap: SwaTailSnap) {
        let evicted = self.swa_snaps.insert(snap);
        self.spill_evicted_snaps(evicted);
        self.restore_miss_cache.clear();
    }

    /// Move a snap companion into the RAM tier. With a disk tier present,
    /// strip `dflash_k`/`dflash_v` BEFORE `ram_tier.insert_snap` so one snap
    /// cannot evict many KV pages into the disk queue in a single burst;
    /// the disk copy is SWA-only anyway. Returns true if RAM admitted it.
    pub(super) fn spill_snap_to_ram_tier(&mut self, kv: Option<&PagedKvPool>, h: u64, mut snap: SwaTailSnap) -> bool {
        let block_idx = self.blocks.get(&h).map_or(0, |b| b.block_idx as u32);
        self.enqueue_snap_tracked_or_defer(h, block_idx, snap.swa_bytes.clone());
        if self.disk_tier.is_some() { snap.dflash_k = None; snap.dflash_v = None; }
        let total = snap.swa_bytes.len()
            + snap.dflash_k.as_ref().map_or(0, Vec::len)
            + snap.dflash_v.as_ref().map_or(0, Vec::len);
        if !self.ram_tier.is_enabled() || total > self.ram_tier.budget_bytes() {
            self.insert_snap_with_disk_spill(snap);
            return false;
        }
        let evicted = self.ram_tier.insert_snap(h, RamSnapEntry {
            swa_bytes: snap.swa_bytes.into_boxed_slice(),
            dflash_k: snap.dflash_k.map(|v| v.into_boxed_slice()),
            dflash_v: snap.dflash_v.map(|v| v.into_boxed_slice()),
            checksum: 0,
        });
        self.restore_miss_cache.clear();
        self.forward_page_evictions(kv, RamEvictions { pages: evicted.pages, snaps: Vec::new(), admitted: evicted.admitted });
        self.forward_snap_evictions(evicted.snaps);
        true
    }

    fn spill_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        if self.spill_ring.is_none() || self.spill_stream.is_none() {
            return false;
        }
        // LRU Resident block with no resident children and no active
        // sequence using its page (spillable; Ram/Disk blocks excluded).
        let Some((h, p, parent_hash, block_idx, block_len)) = self
            .blocks
            .values()
            .filter(|b| b.resident_children == 0 && b.loc.resident_page().is_some_and(|pg| self.active_refs[pg as usize] == 0))
            .min_by_key(|b| b.last_tick)
            .map(|b| (b.hash, b.loc.resident_page().unwrap(), b.parent_hash, b.block_idx, b.block_len))
        else {
            return false;
        };        let page_bytes = kv.n_global_layers * KV_GLOBAL_LAYER_BYTES;
        let bytes: Vec<u8> = {
            let (Some(stream), Some(ring)) = (self.spill_stream, self.spill_ring.as_mut()) else { return false };
            let src = unsafe { (kv.global_pool.ptr as *const u8).add(p as usize * page_bytes) } as *const std::ffi::c_void;
            let slot = ring.next_slot();
            if slot.copy_to_pinned_async(src, page_bytes, stream).is_err() || cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix spill D2H sync").is_err() { return false; }
            slot.as_slice()[..page_bytes].to_vec()
        };

        let mut to_ram = false;
        let mut spilled = false;
        if self.ram_tier.is_enabled() && page_bytes <= self.ram_tier.budget_bytes() {
            let evicted = self.ram_tier.insert_page(h, &bytes, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16);
            if evicted.admitted && self.ram_tier.contains_page(h) {
                // Flip to `Ram` BEFORE forwarding so `ensure_ancestors_on_disk`
                // reads the Ram copy and never double-enqueues `h` as Resident.
                if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Ram(h); }
                self.forward_page_evictions(Some(kv), evicted);
                to_ram = true;
                spilled = true;
            } else {
                // `admitted == false` (all-pinned / over budget) or the entry
                // is gone: forward what was evicted, then fall back to disk.
                self.forward_page_evictions(Some(kv), evicted);
                if let Some(gen) = self.pending_disk_pages.get(&h).copied() { if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } spilled = true; }
                self.ram_tier.remove_page(h);
            }
        }
        if !spilled {
            let res = self.disk_tier.as_ref().map(|disk| disk.enqueue_page_tracked_ex(h, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16, Arc::from(bytes.as_slice())));
            match res {
                Some(Ok(gen)) => { if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; } self.ensure_ancestors_on_disk(Some(kv), &[parent_hash]); }
                Some(Err(EnqueueSkip::Duplicate)) => { self.disk_persisted.insert(h); if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::Disk(h); } }
                // Transient queue-full: park the payload and free the page
                // instead of returning false and spuriously OOM-ing `alloc_pages`.
                Some(Err(EnqueueSkip::Transient(_)))
                    if self.defer_disk_page(h, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16, bytes) =>
                {
                    if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::DeferredDisk(h); }
                }
                _ => return false, // no disk tier or unrecoverable: stay Resident
            }
        }

        // Snapshot companion: move an SWA snap out of `swa_snaps` so the
        // SnapCache does not evict it independently of the spilled page.
        if to_ram {
            if let Some(snap) = self.swa_snaps.remove(&h) {
                self.spill_snap_to_ram_tier(Some(kv), h, snap);
            }
        } else if self.swa_snaps.contains_key(&h) {
            // Disk-only: peek first; only drop the cache snap on `Some(gen)`
            // (or when a durable/pending snap already exists) so a failed
            // enqueue never discards it.
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) {
                self.swa_snaps.remove(&h);
            } else if let Some(swa) = self.swa_snaps.get_mut(&h).map(|s| Arc::from(s.swa_bytes.as_slice())) {
                if let Some(disk) = self.disk_tier.as_ref() { if let Some(gen) = disk.enqueue_snap_tracked_at(h, block_idx as u32, swa) { self.pending_disk_snaps.insert(h, gen); self.swa_snaps.remove(&h); } }
            }
        }

        if parent_hash != 0 { if let Some(par) = self.blocks.get_mut(&parent_hash) { par.resident_children = par.resident_children.saturating_sub(1); } }
        let idx = p as usize;
        self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
        if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(p); }
        true
    }

    /// Evict the LRU true leaf: no structural children in any tier (RAM /
    /// Disk / PendingDisk children count), resident and not used by an
    /// active sequence. Removes only that victim; never cascades into a
    /// descendant subtree. Returns false if no leaf is eligible.
    pub(super) fn evict_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        self.ensure_children_index();
        let Some((victim_hash, victim_page)) = self.blocks.values()
            .filter(|b| self.children.get(&b.hash).is_none_or(Vec::is_empty)
                && b.loc.resident_page().is_some_and(|p| self.active_refs[p as usize] == 0))
            .min_by_key(|b| (b.last_tick, b.hash))
            .map(|b| (b.hash, b.loc.resident_page().unwrap()))
        else {
            return false;
        };
        let Some(blk) = self.remove_block_entry(victim_hash) else { return false; };
        self.swa_snaps.remove(&victim_hash);
        self.discard_disk_state(victim_hash, blk.loc);
        if blk.parent_hash != 0 {
            if let Some(par) = self.blocks.get_mut(&blk.parent_hash) {
                par.pin_children = par.pin_children.saturating_sub(1);
                par.resident_children = par.resident_children.saturating_sub(1);
            }
        }
        let idx = victim_page as usize;
        self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
        if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(victim_page); }
        self.evictions += 1;
        true
    }

    /// Count physical KV pages currently referenced by active sequences.
    pub fn active_pages(&self) -> usize {
        self.active_refs.iter().filter(|&&refs| refs > 0).count()
    }

    /// Physical pages not in `kv.free_pages`: `max_global_pages - free_pages.len()`.
    pub fn occupied_pages(&self, kv: &PagedKvPool) -> usize {
        kv.max_global_pages.saturating_sub(kv.free_pages.len())
    }

    /// Count how many physical KV pages could actually be freed by
    /// repeated `evict_one_leaf()` calls without mutating `blocks`: peel
    /// inactive Resident true leaves only. Any structural child in any
    /// tier (including RAM/Disk) blocks its parent until removed, matching
    /// `evict_one_leaf`.
    pub fn count_evictable_pages(&self) -> usize {
        let mut sim_children: FxHashMap<u64, u32> =
            FxHashMap::with_capacity_and_hasher(self.blocks.len(), Default::default());
        for b in self.blocks.values() { sim_children.insert(b.hash, 0); }
        for b in self.blocks.values() {
            if b.parent_hash != 0 && self.blocks.contains_key(&b.parent_hash) {
                if let Some(c) = sim_children.get_mut(&b.parent_hash) { *c += 1; }
            }
        }
        let mut sim_block_refs = self.block_refs.clone();
        let mut queue: Vec<u64> = Vec::new();
        for b in self.blocks.values() {
            if sim_children.get(&b.hash).copied().unwrap_or(0) == 0 {
                if let Some(p) = b.loc.resident_page() {
                    if self.active_refs[p as usize] == 0 {
                        queue.push(b.hash);
                    }
                }
            }
        }
        let mut evictable = 0usize;
        while let Some(h) = queue.pop() {
            let Some(blk) = self.blocks.get(&h) else { continue };
            let Some(p) = blk.loc.resident_page() else { continue };
            let idx = p as usize;
            // Count every inactive peeled leaf, even when `block_refs`
            // is already 0 (undercounted previously): freeing the leaf
            // releases its page regardless of the refcount value.
            sim_block_refs[idx] = sim_block_refs[idx].saturating_sub(1);
            if self.active_refs[idx] == 0 { evictable += 1; }
            if blk.parent_hash != 0 {
                if let Some(c) = sim_children.get_mut(&blk.parent_hash) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        if let Some(par) = self.blocks.get(&blk.parent_hash) {
                            if let Some(pp) = par.loc.resident_page() {
                                if self.active_refs[pp as usize] == 0 {
                                    queue.push(blk.parent_hash);
                                }
                            }
                        }
                    }
                }
            }
        }
        evictable
    }

    /// (inactive-resident, spilled, resident-partial) counts for the first
    /// `matched_tokens` tokens: inactive-resident pages pin on restore; spilled pages need a fresh GPU allocation.
    pub fn matched_prefix_loc_counts(&self, tokens: &[u32], matched_tokens: usize) -> (usize, usize, bool) {
        let (mut inactive_resident, mut spilled, mut resident_partial) = (0, 0, false);
        let (mut cur, mut off, mut bidx) = (0u64, 0, 0);
        while off < matched_tokens {
            let end = (off + KV_GLOBAL_PAGE).min(matched_tokens);
            let h = hash_span(cur, &tokens[off..end]);
            let Some(b) = self.blocks.get(&h).filter(|b| b.parent_hash == cur && b.block_idx == bidx && b.block_len == end - off) else { break };
            match b.loc {
                BlockLoc::Resident(p) => { if self.active_refs.get(p as usize).copied().unwrap_or(0) == 0 { inactive_resident += 1; } resident_partial |= end - off != KV_GLOBAL_PAGE; }
                BlockLoc::Ram(_) | BlockLoc::Disk(_) | BlockLoc::PendingDisk { .. } => spilled += 1,
                _ => {}
            }
            cur = h; off = end; bidx += 1;
        }
        (inactive_resident, spilled, resident_partial)
    }

    /// Clear any cached DFlash-2 ring tap slot bindings on radix
    /// snapshots while leaving all LLM KV pages, SWA snapshot bytes,
    /// and host Q8 HiDraft snapshots 100% intact (used around DFlash VRAM swap).
    pub fn clear_dflash_bindings(&mut self) {
        for snap in self.swa_snaps.values_mut() {
            snap.dflash_k = None;
            snap.dflash_v = None;
        }
        self.ram_tier.clear_dflash_bindings();
    }

    /// Check if an in-flight request is already computing a longer shared
    /// prefix (> have + 64).
    pub fn should_defer_for_inflight(&self, tokens: &[u32], have_matched: usize) -> bool {
        if tokens.len() <= have_matched + 64 {
            return false;
        }
        for inf in &self.in_flight {
            for &(len, h) in &inf.prefix_hashes {
                if len > have_matched + 64 && len <= tokens.len() {
                    // Verify chain hash up to `len`
                    let mut cur = 0u64;
                    let mut off = 0usize;
                    while off + KV_GLOBAL_PAGE <= len {
                        cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
                        off += KV_GLOBAL_PAGE;
                    }
                    if off < len {
                        cur = hash_span(cur, &tokens[off..len]);
                    }
                    if cur == h {
                        return true;
                    }
                }
            }
        }
        false
    }

    // ---- Telemetry ----

    pub fn dflash_strips(&self) -> u64 { self.swa_snaps.dflash_strips() }
    pub fn ram_spills(&self) -> u64 { self.ram_tier.spills() }
    pub fn ram_restores(&self) -> u64 { self.ram_tier.restores() }
    pub fn ram_evictions(&self) -> u64 { self.ram_tier.evictions() }
    pub fn ram_used_bytes(&self) -> usize { self.ram_tier.used_bytes() }
    #[allow(dead_code)]
    pub fn disk_writes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.writes.load(Ordering::SeqCst)) }
    #[allow(dead_code)]
    pub fn disk_restores(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.restores.load(Ordering::SeqCst)) }
    #[allow(dead_code)]
    pub fn disk_errors(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.errors.load(Ordering::SeqCst)) }
    #[allow(dead_code)]
    pub fn disk_evictions(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.evictions.load(Ordering::SeqCst)) }
    #[allow(dead_code)]
    pub fn disk_dropped(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.dropped_count()) }
    #[allow(dead_code)]
    pub fn disk_used_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.used_bytes.load(Ordering::SeqCst)) }
    #[allow(dead_code)]
    pub fn disk_free_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.free_bytes()) }
    #[allow(dead_code)]
    pub fn disk_reserve_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.reserve_bytes()) }
    #[allow(dead_code)]
    pub fn disk_drop_counts(&self) -> DiskDropCounts { self.disk_tier.as_ref().map_or(DiskDropCounts { by_reason: [[0; 2]; DiskDropReason::COUNT] }, |t| t.drop_counts_by_reason()) }
    pub fn take_prune_events(&mut self) -> Vec<DiskPruneEvent> { std::mem::take(&mut self.prune_events).into_iter().collect() }
    pub fn disk_stats(&self) -> Option<DiskTierStats> { self.disk_tier.as_ref().map(|t| t.stats()) }
    pub fn refresh_disk_free_space(&self) { if let Some(t) = self.disk_tier.as_ref() { let _ = t.refresh_free_space(); } }
}


#[path = "blocks_attach.rs"]
mod blocks_attach;
#[cfg(test)]
#[path = "blocks_tests.rs"]
mod blocks_tests;
