//! Refcounted global KV pages and 16-token sub-page radix blocks.
//!
//! A block's KV payload lives in exactly one tier: `Resident` on GPU, `Ram`
//! in the host-RAM tier, `PendingDisk` while a tracked disk write is in
//! flight (readable from the disk tier's in-flight map), or `Disk` once
//! the writer commits it. `pin_children` counts
//! every structural child regardless of tier; `resident_children` counts
//! only children whose `loc` is `Resident`, so a parent can spill to RAM
//! once its leaves have left the GPU while the tree stays intact.

use super::disk_tier::{DiskAck, DiskAckOutcome, DiskDropCounts, DiskKvTier, DiscoveredBlock};
use super::ram_tier::{RamEvictions, RamKvTier, RamSnapEntry};
use super::snaps::{SnapCache, SwaTailSnap};
use crate::cuda::{cudaStreamSynchronize, cuda_check, CudaStream, PinnedRing};
use crate::engine::{PagedKvPool, KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE};
use anyhow::{bail, Result};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub const RADIX_SUB_ALIGN: usize = 16;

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
}

impl BlockLoc {
    /// GPU page index iff this block is resident on GPU.
    pub fn resident_page(self) -> Option<i32> {
        match self {
            BlockLoc::Resident(p) => Some(p),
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
    pub miss_no_snap: u64,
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
            ram_tier: RamKvTier::new(0),
            disk_tier: None,
            disk_snaps: FxHashSet::default(),
            disk_persisted: FxHashSet::default(),
            pending_disk_pages: FxHashMap::default(),
            pending_disk_snaps: FxHashMap::default(),
            spill_ring: None,
            spill_stream: None,
        }
    }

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
            // Startup chain integrity: keep only blocks with a continuous
            // parent chain to a root (idx 0; else full-page parent, idx+1),
            // cycle-free. Prune orphans/cycles + orphan snaps with disk deletes.
            let by_hash: FxHashMap<u64, &DiscoveredBlock> = discovered.iter().map(|d| (d.hash, d)).collect();
            let chain_ok = |start: &DiscoveredBlock| -> bool {
                let mut seen: FxHashSet<u64> = FxHashSet::default();
                let mut cur = start;
                loop {
                    if !seen.insert(cur.hash) { return false; }
                    if cur.parent_hash == 0 { return cur.block_idx == 0; }
                    let Some(par) = by_hash.get(&cur.parent_hash) else { return false };
                    if par.block_len as usize != KV_GLOBAL_PAGE || cur.block_idx as usize != par.block_idx as usize + 1 { return false; }
                    cur = par;
                }
            };
            let (mut kept, mut pruned): (Vec<&DiscoveredBlock>, Vec<&DiscoveredBlock>) = (Vec::new(), Vec::new());
            for d in &discovered { if chain_ok(d) { kept.push(d); } else { pruned.push(d); } }
            for d in &kept {
                mgr.disk_persisted.insert(d.hash);
                mgr.blocks.insert(d.hash, RadixBlock { hash: d.hash, parent_hash: d.parent_hash, block_idx: d.block_idx as usize, block_len: d.block_len as usize, loc: BlockLoc::Disk(d.hash), pin_children: 0, resident_children: 0, last_tick: 0 });
            }
            for d in &kept {
                if d.parent_hash != 0 { if let Some(par) = mgr.blocks.get_mut(&d.parent_hash) { par.pin_children += 1; } }
            }
            if let Some(tier) = mgr.disk_tier.as_ref() {
                for d in &pruned { tier.enqueue_delete_page(d.hash); }
                for &h in &snaps { if !mgr.blocks.contains_key(&h) { tier.enqueue_delete_snap(h); } }
            }
            mgr.disk_snaps.extend(snaps.into_iter().filter(|h| mgr.blocks.contains_key(h)));
        }
        mgr.spill_ring = spill_ring;
        mgr.spill_stream = spill_stream;
        Ok(mgr)
    }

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

    /// Drain gen-tagged acks only (`take_acks`); the gen-less
    /// dropped/evicted key queue is never consulted here, as it cannot
    /// distinguish a stale drop from a re-enqueue.
    pub(super) fn reconcile_disk_acks(&mut self) {
        let Some(tier) = self.disk_tier.as_ref() else { return; };
        for ack in tier.take_acks() { self.apply_disk_ack(ack); }
    }

    fn apply_disk_ack(&mut self, ack: DiskAck) {
        match ack.outcome {
            DiskAckOutcome::Committed => {
                if ack.is_snap {
                    if self.pending_disk_snaps.get(&ack.hash) == Some(&ack.gen) {
                        self.pending_disk_snaps.remove(&ack.hash);
                        self.disk_snaps.insert(ack.hash);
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
                    self.prune_spilled_block(ack.hash);
                }
            }
            DiskAckOutcome::Evicted => {
                // Gen-less eviction removes durable state only. A newer
                // in-flight `PendingDisk` write is untouched: no prune
                // and no clearing of `pending_disk_*`.
                if ack.is_snap {
                    self.disk_snaps.remove(&ack.hash);
                } else {
                    self.disk_persisted.remove(&ack.hash);
                    if matches!(self.blocks.get(&ack.hash).map(|b| b.loc), Some(BlockLoc::Disk(_))) {
                        self.prune_spilled_block(ack.hash);
                    }
                }
            }
        }
    }

    /// Remove a non-resident block and its non-resident descendant
    /// subtree (no-op for missing/`Resident`). Only `parent.pin_children`
    /// is decremented, once per removed child whose parent survives.
    pub(super) fn prune_spilled_block(&mut self, h: u64) -> bool {
        match self.blocks.get(&h).map(|b| b.loc) {
            Some(BlockLoc::Ram(_)) | Some(BlockLoc::Disk(_)) | Some(BlockLoc::PendingDisk { .. }) => {}
            _ => return false,
        }
        let mut to_remove: Vec<u64> = vec![h];
        let mut cursor = 0usize;
        while cursor < to_remove.len() {
            let cur = to_remove[cursor];
            cursor += 1;
            for b in self.blocks.values() {
                if b.parent_hash == cur && !to_remove.contains(&b.hash) { to_remove.push(b.hash); }
            }
        }
        let mut removed: Vec<(u64, u64, BlockLoc)> = Vec::new();
        for &desc in &to_remove {
            if let Some(blk) = self.blocks.get(&desc) {
                if !matches!(blk.loc, BlockLoc::Resident(_)) { removed.push((desc, blk.parent_hash, blk.loc)); }
            }
        }
        // Descendants first (they reference their parent).
        for &(desc, _, loc) in removed.iter().rev() {
            if self.blocks.remove(&desc).is_some() {
                if let BlockLoc::Ram(rh) = loc { self.ram_tier.remove_page(rh); self.ram_tier.remove_snap(rh); }
                self.discard_disk_state(desc, loc);
                self.swa_snaps.remove(&desc);
            }
        }
        let removed_set: std::collections::HashSet<u64> = removed.iter().map(|&(d, _, _)| d).collect();
        for &(_, parent_hash, _) in &removed {
            if parent_hash != 0 && !removed_set.contains(&parent_hash) {
                if let Some(par) = self.blocks.get_mut(&parent_hash) {
                    par.pin_children = par.pin_children.saturating_sub(1);
                }
            }
        }
        true
    }

    /// Forward RAM page evictions (from `insert_page`) to disk, flipping
    /// accepted blocks `Ram` -> `PendingDisk` (promoted to `Disk` only on
    /// a matching `Committed` ack). Any non-acceptance prunes the block.
    /// Evicted snaps riding along are forwarded to disk as well.
    /// Persist un-persisted ancestors (`parent_hash` chain to root 0)
    /// as tracked writes so disk branches survive restarts without
    /// modifying resident GPU state; `visited` guards cyclic chains.
    fn ensure_ancestors_on_disk(&mut self, kv: Option<&PagedKvPool>, start_parent: u64) {
        if self.disk_tier.is_none() || start_parent == 0 { return; }
        let mut chain = Vec::new();
        let mut visited: FxHashSet<u64> = FxHashSet::default();
        let mut cur = start_parent;
        while cur != 0 && visited.insert(cur) && !self.disk_persisted.contains(&cur) {
            let Some(b) = self.blocks.get(&cur) else { break };
            chain.push((b.hash, b.parent_hash, b.block_idx, b.block_len, b.loc));
            cur = b.parent_hash;
        }
        // Write root -> leaf order so partial crashes still keep valid prefixes.
        for (ah, par, bidx, blen, loc) in chain.into_iter().rev() {
            if self.pending_disk_pages.contains_key(&ah) { continue; }
            let bytes: Option<Arc<[u8]>> = match loc {
                BlockLoc::Disk(_) => { self.disk_persisted.insert(ah); continue; }
                BlockLoc::PendingDisk { .. } => continue,
                BlockLoc::Ram(rh) => self.ram_tier.get_page(rh).map(|e| Arc::from(e.bytes.as_ref())),
                BlockLoc::Resident(pg) => kv.and_then(|pool| {
                    let stream = self.spill_stream?;
                    let ring = self.spill_ring.as_mut()?;
                    let page_bytes = pool.n_global_layers * KV_GLOBAL_LAYER_BYTES;
                    let src = unsafe { (pool.global_pool.ptr as *const u8).add(pg as usize * page_bytes) } as *const std::ffi::c_void;
                    let slot = ring.next_slot();
                    slot.copy_to_pinned_async(src, page_bytes, stream).ok()?;
                    cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix ancestor D2H sync").ok()?;
                    Some(Arc::from(&slot.as_slice()[..page_bytes]))
                }),
            };
            if let (Some(disk), Some(payload)) = (self.disk_tier.as_ref(), bytes) {
                if let Some(gen) = disk.enqueue_page_tracked(ah, par, bidx as u32, blen.min(u16::MAX as usize) as u16, payload) {
                    self.pending_disk_pages.insert(ah, gen);
                }
            }
            if !self.disk_snaps.contains(&ah) && !self.pending_disk_snaps.contains_key(&ah) {
                let swa_opt: Option<Arc<[u8]>> = self.swa_snaps.get_mut(&ah).map(|s| Arc::from(s.swa_bytes.as_slice()))
                    .or_else(|| self.ram_tier.get_snap(ah).map(|s| Arc::from(s.swa_bytes.as_ref())));
                if let (Some(disk), Some(swa)) = (self.disk_tier.as_ref(), swa_opt) {
                    if let Some(gen) = disk.enqueue_snap_tracked(ah, swa) { self.pending_disk_snaps.insert(ah, gen); }
                }
            }
        }
    }

    fn forward_page_evictions(&mut self, kv: Option<&PagedKvPool>, evicted: RamEvictions) {
        let mut disk_parents = Vec::new();
        for (h, entry) in evicted.pages {
            // Never touch a block already restored to GPU: its stale
            // RAM copy may have been evicted after the restore.
            if !self.blocks.get(&h).is_some_and(|b| b.loc == BlockLoc::Ram(h)) {
                continue;
            }
            let gen = self.disk_tier.as_ref().and_then(|disk| {
                disk.enqueue_page_tracked(h, entry.parent_hash, entry.block_idx, entry.block_len, Arc::from(entry.bytes))
            });
            if let Some(gen) = gen {
                disk_parents.push(entry.parent_hash);
                if let Some(blk) = self.blocks.get_mut(&h) {
                    if blk.loc == BlockLoc::Ram(h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; }
                }
            } else {
                self.prune_spilled_block(h);
            }
        }
        for par in disk_parents {
            self.ensure_ancestors_on_disk(kv, par);
        }
        self.forward_snap_evictions(evicted.snaps);
    }

    /// Forward RAM snap evictions (from `insert_snap`) to disk as
    /// SWA-only payloads; tracked enqueues land in `pending_disk_snaps`
    /// and promote to `disk_snaps` only on a matching `Committed` ack.
    fn forward_snap_evictions(&mut self, evicted: Vec<(u64, RamSnapEntry)>) {
        for (h, entry) in evicted {
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { continue; }
            if let Some(disk) = self.disk_tier.as_ref() {
                if let Some(gen) = disk.enqueue_snap_tracked(h, Arc::from(entry.swa_bytes)) {
                    self.pending_disk_snaps.insert(h, gen);
                }
            }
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
        for (h, snap) in evicted {
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) { continue; }
            let Some(disk) = self.disk_tier.as_ref() else { continue };
            if let Some(gen) = disk.enqueue_snap_tracked(h, Arc::from(snap.swa_bytes.as_slice())) {
                self.pending_disk_snaps.insert(h, gen);
            }
        }
    }

    /// Insert into the `SnapCache` and spill any evictions it produced
    /// to the disk tier. Every production snap insert goes through
    /// here so a budget eviction can never silently orphan a prefix.
    pub(super) fn insert_snap_with_disk_spill(&mut self, snap: SwaTailSnap) {
        let evicted = self.swa_snaps.insert(snap);
        self.spill_evicted_snaps(evicted);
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
            let Some(stream) = self.spill_stream else { return false };
            let Some(ring) = self.spill_ring.as_mut() else { return false };
            let src = unsafe { (kv.global_pool.ptr as *const u8).add(p as usize * page_bytes) } as *const std::ffi::c_void;
            let slot = ring.next_slot();
            if slot.copy_to_pinned_async(src, page_bytes, stream).is_err() {
                return false;
            }
            if cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix spill D2H sync").is_err() {
                return false;
            }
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
                // is gone: forward what was evicted, then fall back to a
                // direct tracked disk write instead of spinning.
                self.forward_page_evictions(Some(kv), evicted);
                if let Some(gen) = self.pending_disk_pages.get(&h).copied() {
                    // `ensure_ancestors_on_disk` already queued `h`; reuse it.
                    if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; }
                    self.ram_tier.remove_page(h);
                    spilled = true;
                } else {
                    self.ram_tier.remove_page(h);
                }
            }
        }
        if !spilled {
            let gen = self.disk_tier.as_ref().and_then(|disk| {
                disk.enqueue_page_tracked(h, parent_hash, block_idx as u32, block_len.min(u16::MAX as usize) as u16, Arc::from(bytes.as_slice()))
            });
            let Some(gen) = gen else { return false }; // stay Resident; `alloc_pages` falls back to `evict_one_leaf`
            if let Some(blk) = self.blocks.get_mut(&h) { blk.loc = BlockLoc::PendingDisk { hash: h, gen }; }
            self.ensure_ancestors_on_disk(Some(kv), parent_hash);
        }

        // Snapshot companion: move an SWA snap out of `swa_snaps` so the
        // SnapCache does not evict it independently of the spilled page.
        if to_ram {
            if let Some(snap) = self.swa_snaps.remove(&h) {
                if !self.disk_snaps.contains(&h) && !self.pending_disk_snaps.contains_key(&h) {
                    if let Some(disk) = self.disk_tier.as_ref() {
                        if let Some(gen) = disk.enqueue_snap_tracked(h, Arc::from(snap.swa_bytes.as_slice())) {
                            self.pending_disk_snaps.insert(h, gen);
                        }
                    }
                }
                let total = snap.swa_bytes.len() + snap.dflash_k.as_ref().map_or(0, Vec::len) + snap.dflash_v.as_ref().map_or(0, Vec::len);
                if total <= self.ram_tier.budget_bytes() {
                    let evicted = self.ram_tier.insert_snap(h, RamSnapEntry {
                        swa_bytes: snap.swa_bytes.into_boxed_slice(),
                        dflash_k: snap.dflash_k.map(|v| v.into_boxed_slice()),
                        dflash_v: snap.dflash_v.map(|v| v.into_boxed_slice()),
                        checksum: 0,
                    });
                    self.forward_page_evictions(Some(kv), RamEvictions { pages: evicted.pages, snaps: Vec::new(), admitted: evicted.admitted });
                    self.forward_snap_evictions(evicted.snaps);
                } else {
                    // Oversized for RAM: keep it in swa_snaps rather than lose it.
                    self.insert_snap_with_disk_spill(snap);
                }
            }
        } else if self.swa_snaps.contains_key(&h) {
            // Disk-only: peek first; only drop the cache snap on `Some(gen)`
            // (or when a durable/pending snap already exists) so a failed
            // enqueue never discards it.
            if self.disk_snaps.contains(&h) || self.pending_disk_snaps.contains_key(&h) {
                self.swa_snaps.remove(&h);
            } else if let Some(swa) = self.swa_snaps.get_mut(&h).map(|s| Arc::from(s.swa_bytes.as_slice())) {
                if let Some(disk) = self.disk_tier.as_ref() {
                    if let Some(gen) = disk.enqueue_snap_tracked(h, swa) {
                        self.pending_disk_snaps.insert(h, gen);
                        self.swa_snaps.remove(&h);
                    }
                }
            }
        }

        if parent_hash != 0 {
            if let Some(par) = self.blocks.get_mut(&parent_hash) {
                par.resident_children = par.resident_children.saturating_sub(1);
            }
        }
        let idx = p as usize;
        self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
        if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 {
            kv.free_pages.push(p);
        }
        true
    }

    pub(super) fn evict_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        let mut candidates: Vec<(u64, u64)> = self.blocks.values()
            .filter(|b| b.resident_children == 0 && b.loc.resident_page().is_some_and(|p| self.active_refs[p as usize] == 0))
            .map(|b| (b.last_tick, b.hash)).collect();
        candidates.sort_unstable();
        for (_, victim_hash) in candidates {
            let mut to_remove: Vec<u64> = vec![victim_hash];
            let mut cursor = 0usize;
            while cursor < to_remove.len() {
                let cur = to_remove[cursor];
                cursor += 1;
                for b in self.blocks.values() {
                    if b.parent_hash == cur && !to_remove.contains(&b.hash) { to_remove.push(b.hash); }
                }
            }
            // P0 guard: never evict a candidate whose collected subtree
            // contains any active Resident page (stale `resident_children`
            // must not free a live child's GPU page). Skip to the next
            // candidate; commit only a fully inactive subtree.
            if to_remove.iter().any(|&h| self.blocks.get(&h).and_then(|b| b.loc.resident_page())
                .is_some_and(|p| self.active_refs[p as usize] > 0)) { continue; }
            for &h in to_remove.iter().rev() {
                if h == victim_hash { continue; }
                if let Some(blk) = self.blocks.remove(&h) {
                    match blk.loc {
                        BlockLoc::Ram(rh) => { self.ram_tier.remove_page(rh); self.ram_tier.remove_snap(rh); }
                        BlockLoc::Resident(p) => {
                            let idx = p as usize;
                            self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
                            if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(p); }
                        }
                        _ => {}
                    }
                    self.discard_disk_state(h, blk.loc);
                    self.swa_snaps.remove(&h);
                }
            }
            if let Some(blk) = self.blocks.remove(&victim_hash) {
                self.swa_snaps.remove(&victim_hash);
                self.discard_disk_state(victim_hash, blk.loc);
                if blk.parent_hash != 0 {
                    if let Some(par) = self.blocks.get_mut(&blk.parent_hash) {
                        par.pin_children = par.pin_children.saturating_sub(1);
                        par.resident_children = par.resident_children.saturating_sub(1);
                    }
                }
                if let BlockLoc::Resident(p) = blk.loc {
                    let idx = p as usize;
                    self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
                    if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 { kv.free_pages.push(p); }
                }
                self.evictions += 1;
                return true;
            }
        }
        false
    }

    /// Count how many physical KV pages could actually be freed by
    /// repeated `evict_one_leaf()` / `spill_one_leaf()` calls without
    /// mutating `blocks`: peel Resident leaves with no resident children
    /// and inactive pages; `Ram`/`Disk` blocks never count and never
    /// block peeling (their parent's `resident_children` excludes them).
    pub fn count_evictable_pages(&self) -> usize {
        let mut sim_res_children: FxHashMap<u64, u32> =
            FxHashMap::with_capacity_and_hasher(self.blocks.len(), Default::default());
        let mut sim_block_refs = self.block_refs.clone();
        let mut queue: Vec<u64> = Vec::new();
        for b in self.blocks.values() {
            sim_res_children.insert(b.hash, b.resident_children);
            if b.resident_children == 0 {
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
                if let Some(c) = sim_res_children.get_mut(&blk.parent_hash) {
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
                if len > have_matched + 64 && len < tokens.len() {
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
    pub fn disk_writes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.writes.load(Ordering::SeqCst)) }
    pub fn disk_restores(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.restores.load(Ordering::SeqCst)) }
    pub fn disk_errors(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.errors.load(Ordering::SeqCst)) }
    pub fn disk_evictions(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.evictions.load(Ordering::SeqCst)) }
    pub fn disk_dropped(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.dropped_count()) }
    pub fn disk_used_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.used_bytes.load(Ordering::SeqCst)) }
    pub fn disk_free_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.free_bytes()) }
    pub fn disk_reserve_bytes(&self) -> u64 { self.disk_tier.as_ref().map_or(0, |t| t.reserve_bytes()) }
    pub fn disk_drop_counts(&self) -> DiskDropCounts { self.disk_tier.as_ref().map_or(DiskDropCounts { by_reason: [[0; 2]; 6] }, |t| t.drop_counts_by_reason()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::ram_tier::RamPageEntry;

    fn blk(hash: u64, parent_hash: u64, loc: BlockLoc, pin_children: u32, resident_children: u32) -> RadixBlock {
        RadixBlock {
            hash,
            parent_hash,
            block_idx: 0,
            block_len: KV_GLOBAL_PAGE,
            loc,
            pin_children,
            resident_children,
            last_tick: hash,
        }
    }

    #[test]
    fn hash_span_deterministic() {
        let a = hash_span(0, &[1, 2, 3, 4]);
        let b = hash_span(0, &[1, 2, 3, 4]);
        let c = hash_span(0, &[1, 2, 3, 5]);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn block_loc_resident_page_only_for_resident() {
        assert_eq!(BlockLoc::Resident(7).resident_page(), Some(7));
        assert_eq!(BlockLoc::Ram(42).resident_page(), None);
        assert_eq!(BlockLoc::Disk(42).resident_page(), None);
    }

    #[test]
    fn rebind_releases_stale_duplicate_pages() {
        // Simulates the exact 875K cold -> miss -> 875K warm overlap on a
        // 100-page pool.
        let mut rkv = RadixKvManager::new(100);
        let mut free_pages: Vec<i32> = (0..100).rev().collect();
        let alloc_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, n: usize| -> Vec<i32> {
            while fp.len() < n {
                let vh = rkv.blocks.values()
                    .filter(|b| b.resident_children == 0 && b.loc.resident_page().is_some_and(|p| rkv.active_refs[p as usize] == 0))
                    .min_by_key(|b| b.last_tick)
                    .map(|b| b.hash)
                    .expect("must find evictable leaf");
                let blk = rkv.blocks.remove(&vh).unwrap();
                if blk.parent_hash != 0 {
                    if let Some(par) = rkv.blocks.get_mut(&blk.parent_hash) {
                        par.pin_children = par.pin_children.saturating_sub(1);
                        par.resident_children = par.resident_children.saturating_sub(1);
                    }
                }
                if let BlockLoc::Resident(p) = blk.loc {
                    rkv.block_refs[p as usize] -= 1;
                    if rkv.active_refs[p as usize] == 0 && rkv.block_refs[p as usize] == 0 {
                        fp.push(p);
                    }
                }
            }
            let mut out = Vec::with_capacity(n);
            for _ in 0..n {
                let p = fp.pop().unwrap();
                rkv.active_refs[p as usize] = 1;
                out.push(p);
            }
            out
        };
        let insert_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, toks: &[u32], ptbl: &[i32]| {
            rkv.tick += 1;
            let tick = rkv.tick;
            let mut cur = 0u64;
            for (bidx, chunk) in toks.as_chunks::<KV_GLOBAL_PAGE>().0.iter().enumerate() {
                let h = hash_span(cur, chunk);
                let p_new = ptbl[bidx];
                if let Some(ex) = rkv.blocks.get_mut(&h) {
                    ex.last_tick = tick;
                    if let BlockLoc::Resident(p_old) = ex.loc {
                        if p_old != p_new && rkv.active_refs[p_old as usize] == 0 {
                            rkv.block_refs[p_old as usize] -= 1;
                            if rkv.active_refs[p_old as usize] == 0 && rkv.block_refs[p_old as usize] == 0 {
                                fp.push(p_old);
                            }
                            ex.loc = BlockLoc::Resident(p_new);
                            rkv.block_refs[p_new as usize] += 1;
                        }
                    }
                } else {
                    rkv.block_refs[p_new as usize] += 1;
                    if cur != 0 {
                        if let Some(par) = rkv.blocks.get_mut(&cur) {
                            par.pin_children += 1;
                            par.resident_children += 1;
                        }
                    }
                    rkv.blocks.insert(h, RadixBlock {
                        hash: h, parent_hash: cur, block_idx: bidx, block_len: KV_GLOBAL_PAGE,
                        loc: BlockLoc::Resident(p_new), pin_children: 0, resident_children: 0, last_tick: tick,
                    });
                }
                cur = h;
            }
        };

        let toks: Vec<u32> = (0..(85 * KV_GLOBAL_PAGE) as u32).collect();
        let p1 = alloc_sim(&mut rkv, &mut free_pages, 85);
        insert_sim(&mut rkv, &mut free_pages, &toks, &p1);
        for &p in &p1 { rkv.active_refs[p as usize] = 0; }

        // Second 85-page request with cold miss leaves 15 root pages of p1
        let p2 = alloc_sim(&mut rkv, &mut free_pages, 85);
        assert_eq!(free_pages.len(), 0);
        // Inserting p2 rebinds the 15 root pages and immediately frees all
        // 15 stale p1 pages.
        insert_sim(&mut rkv, &mut free_pages, &toks, &p2);
        assert_eq!(free_pages.len(), 15);
    }

    #[test]
    fn count_evictable_pages_ignores_interior_pinned_by_active_child() {
        let mut rkv = RadixKvManager::new(8);
        // Root (page 0, inactive) -> Mid (page 1, inactive) -> Active leaf (page 2, active)
        //                                                    \-> Inactive leaf (page 3, inactive)
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 1));
        rkv.blocks.insert(2, blk(2, 1, BlockLoc::Resident(1), 2, 2));
        rkv.blocks.insert(3, blk(3, 2, BlockLoc::Resident(2), 0, 0));
        rkv.blocks.insert(4, blk(4, 2, BlockLoc::Resident(3), 0, 0));
        rkv.block_refs[0] = 1;
        rkv.block_refs[1] = 1;
        rkv.block_refs[2] = 1;
        rkv.block_refs[3] = 1;
        rkv.active_refs[2] = 1; // pins pages 0, 1, and 2

        // Only page 3 is evictable (pages 0 & 1 are inactive interior pinned by active child 3).
        assert_eq!(rkv.count_evictable_pages(), 1);

        // Once child 3 finishes, peeling unblocks pages 2, 1, and 0 -> all 4 evictable.
        rkv.active_refs[2] = 0;
        assert_eq!(rkv.count_evictable_pages(), 4);
    }

    #[test]
    fn count_evictable_pages_peels_resident_children_only() {
        let mut rkv = RadixKvManager::new(8);
        // Root Resident(0) -> Mid Resident(1) -> Leaf Resident(2)
        // Mid also has a spilled Ram child: resident_children stays 1.
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 1));
        rkv.blocks.insert(2, blk(2, 1, BlockLoc::Resident(1), 2, 1));
        rkv.blocks.insert(3, blk(3, 2, BlockLoc::Resident(2), 0, 0));
        rkv.blocks.insert(4, blk(4, 2, BlockLoc::Ram(4), 0, 0));
        rkv.block_refs[..3].fill(1);
        // Peel leaf, then mid, then root: Ram child never counts.
        assert_eq!(rkv.count_evictable_pages(), 3);
    }

    #[test]
    fn count_evictable_pages_excludes_ram_and_disk_blocks() {
        let mut rkv = RadixKvManager::new(4);
        // Root Resident(0) with a Ram child and a Disk child: resident_children == 0.
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 2, 0));
        rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 0, 0));
        rkv.blocks.insert(3, blk(3, 1, BlockLoc::Disk(3), 0, 0));
        rkv.block_refs[0] = 1;
        assert_eq!(rkv.count_evictable_pages(), 1);
        rkv.active_refs[0] = 1;
        assert_eq!(rkv.count_evictable_pages(), 0);
    }

    #[test]
    fn telemetry_getters_default_to_zero() {
        let rkv = RadixKvManager::new(4);
        assert_eq!(
            (rkv.dflash_strips(), rkv.ram_spills(), rkv.ram_restores(), rkv.ram_evictions(),
             rkv.ram_used_bytes(), rkv.disk_writes(), rkv.disk_restores(), rkv.disk_errors(), rkv.disk_evictions(), rkv.disk_used_bytes()),
            (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        );
    }

    fn ram_entry(bytes_len: usize) -> RamPageEntry {
        RamPageEntry {
            bytes: vec![1u8; bytes_len].into_boxed_slice(),
            parent_hash: 0,
            block_idx: 0,
            block_len: KV_GLOBAL_PAGE as u16,
            checksum: 0,
        }
    }

    fn swa_snap(hash: u64) -> super::super::snaps::SwaTailSnap {
        super::super::snaps::SwaTailSnap {
            hash,
            swa_bytes: vec![1u8; 4],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: 1,
            tier: super::super::snaps::SnapTier::Reply,
        }
    }

    #[test]
    fn forward_page_evictions_keeps_resident_block_on_stale_ram_eviction() {
        let mut rkv = RadixKvManager::new(8);
        // Block restored to GPU; a stale RAM copy is then evicted.
        rkv.blocks.insert(10, blk(10, 0, BlockLoc::Resident(3), 0, 0));
        rkv.block_refs[3] = 1;
        rkv.active_refs[3] = 1;
        rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(10, ram_entry(8))], Vec::new()));
        assert_eq!(rkv.blocks.get(&10).map(|b| b.loc), Some(BlockLoc::Resident(3)));
        assert_eq!((rkv.block_refs[3], rkv.active_refs[3]), (1, 1));
    }

    #[test]
    fn forward_page_evictions_without_disk_prunes_ram_block() {
        let mut rkv = RadixKvManager::new(8);
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 0));
        rkv.blocks.insert(10, blk(10, 1, BlockLoc::Ram(10), 0, 0));
        rkv.ram_tier = RamKvTier::new(1024);
        rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(10, ram_entry(8))], Vec::new()));
        assert!(!rkv.blocks.contains_key(&10));
        assert_eq!(rkv.blocks.get(&1).map(|b| (b.pin_children, b.resident_children)), Some((0, 0)));
    }

    #[test]
    fn prune_spilled_block_removes_subtree_and_only_pin_children() {
        let mut rkv = RadixKvManager::new(8);
        // Ancestor has one Resident child (resident_children == 1)
        // plus the spilled child being pruned (pin_children == 2).
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 2, 1));
        rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 2, 0));
        rkv.blocks.insert(3, blk(3, 2, BlockLoc::Disk(3), 0, 0));
        rkv.blocks.insert(4, blk(4, 2, BlockLoc::Ram(4), 0, 0));
        rkv.ram_tier = RamKvTier::new(1024);
        rkv.ram_tier.insert_page(2, &[1u8; 8], 1, 0, 128);
        rkv.ram_tier.insert_page(4, &[1u8; 8], 2, 1, 128);
        rkv.disk_snaps.insert(3);
        for h in [2u64, 3, 4] { rkv.disk_persisted.insert(h); rkv.disk_snaps.insert(h); rkv.swa_snaps.insert(swa_snap(h)); }
        assert!(rkv.prune_spilled_block(2));
        assert!(rkv.blocks.contains_key(&1));
        assert!(!rkv.blocks.contains_key(&2));
        assert!(!rkv.blocks.contains_key(&3));
        assert!(!rkv.blocks.contains_key(&4));
        assert!(!rkv.ram_tier.contains_page(2) && !rkv.ram_tier.contains_page(4));
        assert!(!rkv.disk_snaps.contains(&3));
        for h in [2u64, 3, 4] { assert!(!rkv.swa_snaps.contains_key(&h)); assert!(!rkv.disk_persisted.contains(&h)); assert!(!rkv.disk_snaps.contains(&h)); }
        assert_eq!(rkv.blocks.get(&1).map(|b| (b.pin_children, b.resident_children)), Some((1, 1)));
        // Resident / missing roots are no-ops.
        assert!(!rkv.prune_spilled_block(1));
        assert!(!rkv.prune_spilled_block(999));
        assert!(rkv.blocks.contains_key(&1));
    }
    struct TestSpace { free: u64, total: u64 }
    impl super::super::disk_tier::FreeSpaceProvider for TestSpace { fn volume_space(&self, _: &std::path::Path) -> Option<(u64, u64)> { Some((self.free, self.total)) } }
    fn make_disk_tier(root: &std::path::Path, fp: u128, free: u64) -> DiskKvTier { DiskKvTier::open_with_provider(root, fp, 1 << 30, Arc::new(TestSpace { free, total: 1u64 << 40 })).unwrap().0 }
    #[test]
    fn reconcile_disk_acks_keeps_live_disk_on_stale_drop_and_repersist_restores() {
        let dir = tempfile::tempdir().unwrap();
        let tier = make_disk_tier(dir.path(), 41, 1); // free-space floor: writer drops
        tier.enqueue_page(10, 0, 0, 128, Arc::from([7u8; 8]));
        while tier.dropped_count() == 0 { std::thread::sleep(std::time::Duration::from_millis(2)); }
        let mut rkv = RadixKvManager::new(4);
        rkv.blocks.insert(10, blk(10, 0, BlockLoc::Disk(10), 0, 0)); rkv.disk_persisted.insert(10); rkv.disk_snaps.insert(10);
        rkv.disk_tier = Some(tier);
        assert_eq!(rkv.disk_dropped(), 1);
        rkv.reconcile_disk_acks();
        // A gen-less/stale drop never prunes a live `Disk` block.
        assert!(rkv.blocks.contains_key(&10) && rkv.disk_persisted.contains(&10) && rkv.disk_snaps.contains(&10) && rkv.disk_dropped() == 1);
        // Re-spilling the same prefix re-persists (no ghost skip) and restores.
        rkv.disk_tier = Some(make_disk_tier(dir.path(), 43, u64::MAX / 2));
        rkv.ram_tier = RamKvTier::new(1024); rkv.ram_tier.insert_page(10, &[7u8; 8], 0, 0, 128);
        rkv.blocks.insert(10, blk(10, 0, BlockLoc::Ram(10), 0, 0));
        rkv.disk_persisted.remove(&10); // new tier/namespace: old claim must not suppress the re-spill
        rkv.ensure_ancestors_on_disk(None, 10);
        while rkv.disk_writes() == 0 { std::thread::sleep(std::time::Duration::from_millis(2)); }
        rkv.reconcile_disk_acks(); // commit ack promotes pending ancestor
        assert!(rkv.disk_persisted.contains(&10));
        assert_eq!(&*rkv.disk_tier.as_ref().unwrap().read_page(10, 8).unwrap(), &[7u8; 8]);
    }
}
