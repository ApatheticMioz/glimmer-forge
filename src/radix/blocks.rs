//! Single-owner radix KV manager facade over `kvcore::CacheStateMachine`.
//!
//! All radix tree nodes, snapshots, component tail blocks, disk slots, the
//! byte ledger, graves, leases, recovery and restore policy live in the
//! state machine. This module only carries the engine-facing GPU page table
//! (active sequence refs, spill staging ring, CUDA stream) and maps legacy
//! call shapes onto the core. There are no parallel durable maps/sets.

use super::kvcore::adapter::CoreFacade;
use super::kvcore::components::ComponentKind;
use super::kvcore::keys::{BlockKey, NamespaceKey};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::records::{
    CoreConfig, DropReason, RecordKey, RecordKind,
    RestoreReport as CoreRestoreReport, SnapTier as CoreSnapTier,
};
use super::tier::{DiskKvTier, DiskTierStats, DiscoveredBlock};
use crate::cuda::CudaStream;
use crate::engine::{PagedKvPool, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::Arc;
use super::blocks_capture::capture_gpu_page;
pub(crate) use super::blocks_capture::capture_gpu_page_public;

pub const RADIX_SUB_ALIGN: usize = 16;
pub const SNAP_MIN_TOKENS: usize = 512;
pub const SNAP_SYSTEM_MIN_TOKENS: usize = 128;
pub const SNAP_BUDGET_BYTES: usize = 384 * 1024 * 1024;
pub const MAX_HIDRAFT_SNAP_BYTES: usize = 1024 * 1024 * 1024;
const PRUNE_EVENTS_CAP: usize = 256;

pub type SnapTier = CoreSnapTier;

fn parse_snap_budget_mib(raw: &str) -> Result<usize, String> {
    let trimmed = raw.trim();
    let mib: usize = trimmed
        .parse()
        .map_err(|_| format!("invalid snapshot budget '{raw}': expected positive MiB integer"))?;
    if mib == 0 {
        return Err("snapshot budget must be positive MiB".to_string());
    }
    mib.checked_mul(1024 * 1024)
        .ok_or_else(|| format!("snapshot budget '{raw}' overflows"))
}

static SNAP_BUDGET_OVERRIDE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
pub fn set_snap_budget_override_bytes(bytes: usize) {
    let _ = SNAP_BUDGET_OVERRIDE.set(bytes);
}
pub fn resolve_snap_budget_bytes() -> Result<usize, String> {
    if let Some(&bytes) = SNAP_BUDGET_OVERRIDE.get() {
        if bytes == 0 {
            return Err("snapshot budget must be positive".to_string());
        }
        return Ok(bytes);
    }
    match std::env::var("GLIMMER_SNAPSHOT_CACHE_MIB") {
        Ok(raw) => parse_snap_budget_mib(&raw),
        Err(std::env::VarError::NotPresent) => Ok(SNAP_BUDGET_BYTES),
        Err(e) => Err(format!("GLIMMER_SNAPSHOT_CACHE_MIB: {e}")),
    }
}
pub fn hidraft_snap_budget_bytes() -> usize {
    MAX_HIDRAFT_SNAP_BYTES.min(resolve_snap_budget_bytes().unwrap_or(SNAP_BUDGET_BYTES))
}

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
pub struct InFlightPrefix {
    pub req_id: u64,
    pub prefix_hashes: Vec<(usize, BlockKey)>,
}

pub struct RadixKvManager {
    pub in_flight: Vec<InFlightPrefix>,
    pub tick: u64,
    pub hits_tokens: u64,
    pub hits_count: u64,
    pub evictions: u64,
    pub miss_no_snap: u64,
    pub(crate) core: CoreFacade,
    ns: NamespaceKey,
    page_bytes: usize,
    pub(crate) active_refs: Vec<u32>,
    pub(crate) block_refs: Vec<u32>,
    ram_budget_bytes: usize,
    pub(crate) ram_spills: u64,
    pub(crate) ram_restores: u64,
    ram_evictions: u64,
    disk_tier: Option<DiskKvTier>,
    spill_stream: Option<CudaStream>,
    snap_evictions: u64,
    hidraft_strips: u64,
    pub(crate) dflash_strips: u64,
    snap_budget: usize,
    pub(crate) hidraft_budget: usize,
    prune_events: VecDeque<DiskPruneEvent>,
    pub(crate) evict_select_ms: f64,
    pub(crate) evict_select_count: u64,
    pub(crate) evict_d2h_ms: f64,
    pub(crate) evict_spill_ms: f64,
    pub(crate) evict_spill_pages: u64,
    pub(crate) evict_d2h_pages: u64,
    pub(crate) evict_spill_bytes: u64,
    /// Explicit CPU-test capture fixture; never enabled in production builds.
    #[cfg(test)]
    test_capture: bool,
}

impl RadixKvManager {
    fn new_memory(max_global_pages: usize, ns: NamespaceKey) -> Result<Self> {
        let mut cfg = CoreConfig::new(u64::MAX / 4);
        cfg.max_snaps_per_lineage = 3;
        cfg.max_snap_bytes_per_lineage = 0;
        let machine = CacheStateMachine::open_in_memory(ns.clone(), cfg)?;
        Ok(Self {
            in_flight: Vec::new(),
            tick: 0,
            hits_tokens: 0,
            hits_count: 0,
            evictions: 0,
            miss_no_snap: 0,
            core: CoreFacade::new(machine),
            ns,
            page_bytes: 0,
            active_refs: vec![0; max_global_pages],
            block_refs: vec![0; max_global_pages],
            ram_budget_bytes: 0,
            ram_spills: 0,
            ram_restores: 0,
            ram_evictions: 0,
            disk_tier: None,
            spill_stream: None,
            snap_evictions: 0,
            hidraft_strips: 0,
            dflash_strips: 0,
            snap_budget: resolve_snap_budget_bytes().unwrap_or(SNAP_BUDGET_BYTES),
            hidraft_budget: hidraft_snap_budget_bytes(),
            prune_events: VecDeque::new(),
            evict_select_ms: 0.0,
            evict_select_count: 0,
            evict_d2h_ms: 0.0,
            evict_spill_ms: 0.0,
            evict_spill_pages: 0,
            evict_d2h_pages: 0,
            evict_spill_bytes: 0,
            #[cfg(test)]
            test_capture: false,
        })
    }

    pub fn new(max_global_pages: usize) -> Self {
        let ns = NamespaceKey::new(0x4b56_4d45_4d00_0001, 0, 0, 1);
        Self::new_memory(max_global_pages, ns).expect("open in-memory KV core")
    }

    pub fn new_with_tiers(
        max_global_pages: usize,
        page_bytes: usize,
        ram_budget_bytes: usize,
        disk: Option<(DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>)>,
        stream: CudaStream,
    ) -> Result<Self> {
        let (disk_tier, ns) = if let Some((tier, _discovered, _snaps)) = disk {
            let ns = NamespaceKey::new(tier.fingerprint, 0, 0, 1);
            (Some(tier), ns)
        } else {
            (
                None,
                NamespaceKey::new(0x4b56_4d45_4d00_0001, 0, 0, 1),
            )
        };
        let mut mgr = if let Some(tier) = disk_tier {
            let mut cfg = CoreConfig::new(tier.max_bytes.max(1));
            cfg.min_free_bytes = tier.reserve;
            cfg.max_snaps_per_lineage = 3;
            cfg.page_disk_hint = page_bytes as u64;
            let machine = match CacheStateMachine::open(
                &tier.namespace_dir,
                ns.clone(),
                cfg,
                Arc::new(super::kvcore::files::FsOps),
            ) {
                Ok(m) => m,
                Err(e) => {
                    tier.mark_failed();
                    return Err(e);
                }
            };
            let m = Self {
                in_flight: Vec::new(), tick: 0, hits_tokens: 0, hits_count: 0,
                evictions: 0, miss_no_snap: 0,
                core: CoreFacade::new(machine), ns, page_bytes,
                active_refs: vec![0; max_global_pages],
                block_refs: vec![0; max_global_pages],
                ram_budget_bytes, ram_spills: 0, ram_restores: 0, ram_evictions: 0,
                disk_tier: Some(tier), spill_stream: None,
                snap_evictions: 0, hidraft_strips: 0, dflash_strips: 0,
                snap_budget: resolve_snap_budget_bytes().unwrap_or(SNAP_BUDGET_BYTES),
                hidraft_budget: hidraft_snap_budget_bytes(),
                prune_events: VecDeque::new(),
                evict_select_ms: 0.0,
                evict_select_count: 0,
                evict_d2h_ms: 0.0,
                evict_spill_ms: 0.0,
                evict_spill_pages: 0,
                evict_d2h_pages: 0,
                evict_spill_bytes: 0,
                #[cfg(test)]
                test_capture: false,
            };
            let shared = m.disk_tier.as_ref().expect("tier").clone();
            shared.mark_ready();
            let metrics = m.core.metrics();
            shared.sync_from_core(&metrics);
            m
        } else {
            Self::new_memory(max_global_pages, ns)?
        };
        mgr.page_bytes = page_bytes;
        mgr.core.machine_mut().cfg.page_disk_hint = page_bytes as u64;
        mgr.ram_budget_bytes = ram_budget_bytes;
        if (ram_budget_bytes > 0 || mgr.disk_tier.is_some()) && page_bytes > 0 {
            mgr.spill_stream = Some(stream);
        }
        Ok(mgr)
    }

    /// Best-effort WAL checkpoint before the scheduler thread drops this
    /// manager (and with it the SQLite connection) at clean shutdown.
    pub(crate) fn shutdown_checkpoint(&mut self) {
        self.core.machine_mut().checkpoint();
    }

    #[cfg(test)]
    pub(crate) fn enable_test_capture(&mut self) {
        self.test_capture = true;
    }

    #[cfg(test)]
    pub(crate) fn test_capture_mode(&self) -> bool {
        self.test_capture
    }

    #[cfg(not(test))]
    pub(crate) fn test_capture_mode(&self) -> bool {
        false
    }

    #[cfg(test)]
    pub fn core(&self) -> &CacheStateMachine {
        self.core.machine()
    }
    #[cfg(test)]
    pub fn core_mut(&mut self) -> &mut CacheStateMachine {
        self.core.machine_mut()
    }

    pub(crate) fn page_key_for(
        &self,
        parent: Option<BlockKey>,
        block_idx: u32,
        tokens: &[u32],
    ) -> BlockKey {
        self.ns.page_key(parent, block_idx, tokens)
    }

    pub(crate) fn snap_key_for(
        &self,
        anchor: BlockKey,
        token_end: usize,
        tier: SnapTier,
    ) -> BlockKey {
        self.ns.snap_key(anchor, token_end, tier as u8)
    }

    pub(crate) fn chained_page_keys(&self, tokens: &[u32]) -> Vec<BlockKey> {
        let mut out = Vec::new();
        let mut parent = None;
        for (idx, chunk) in tokens.chunks(KV_GLOBAL_PAGE).enumerate() {
            if chunk.len() < KV_GLOBAL_PAGE {
                break;
            }
            let key = self.ns.page_key(parent, idx as u32, chunk);
            out.push(key);
            parent = Some(key);
        }
        out
    }

    pub fn disk_tier_ref(&self) -> Option<&DiskKvTier> {
        self.disk_tier.as_ref()
    }
    pub fn refresh_disk_free_space(&self) {
        if let Some(t) = self.disk_tier.as_ref() {
            let _ = t.refresh_free_space();
        }
    }
    pub fn disk_used_bytes(&self) -> u64 {
        self.core.machine().used_bytes()
    }
    pub fn disk_free_bytes(&self) -> u64 {
        self.disk_tier.as_ref().map_or(0, |t| t.free_bytes())
    }
    pub fn disk_reserve_bytes(&self) -> u64 {
        self.disk_tier.as_ref().map_or(0, |t| t.reserve_bytes())
    }
    pub fn disk_stats(&self) -> Option<DiskTierStats> {
        let tier = self.disk_tier.as_ref()?;
        let m = self.core.machine().metrics_snapshot();
        Some(tier.sync_from_core(&m))
    }

    pub fn snap_budget_bytes(&self) -> usize {
        self.snap_budget
    }
    pub fn hidraft_budget_bytes(&self) -> usize {
        self.hidraft_budget
    }
    pub fn swa_snaps_len(&self) -> usize {
        self.core.machine().snaps.values().count()
    }
    pub fn swa_dflash_total_bytes(&self) -> usize {
        self.core.machine().snaps.values().map(|s| s.bytes as usize).sum::<usize>()
            + self
                .core
                .machine()
                .tails
                .values()
                .filter(|t| matches!(t.kind, RecordKind::SwaTail | RecordKind::DraftTail))
                .map(|t| t.bytes as usize)
                .sum::<usize>()
    }
    pub fn hidraft_total_bytes(&self) -> usize {
        self.core
            .machine()
            .tails
            .values()
            .filter(|t| t.kind == RecordKind::StateCheckpoint)
            .map(|t| t.bytes as usize)
            .sum()
    }
    pub fn snap_evictions(&self) -> u64 {
        self.snap_evictions
    }
    pub fn hidraft_strips_count(&self) -> u64 {
        self.hidraft_strips
    }
    pub fn dflash_strips(&self) -> u64 {
        self.dflash_strips
    }
    pub fn ram_spills(&self) -> u64 {
        self.ram_spills
    }
    pub fn ram_restores(&self) -> u64 {
        self.ram_restores
    }
    pub fn ram_evictions(&self) -> u64 {
        self.ram_evictions
    }
    pub fn ram_used_bytes(&self) -> usize {
        self.core
            .machine()
            .tree
            .nodes()
            .filter(|n| n.loc.ram)
            .count()
            * self.page_bytes
    }
    pub fn clear_dflash_bindings(&mut self) {
        let keys: Vec<BlockKey> = self
            .core
            .machine()
            .tails
            .values()
            .filter(|t| t.kind == RecordKind::DraftTail)
            .map(|t| t.key)
            .collect();
        for k in keys {
            self.core.machine_mut().drop_mem_payload(RecordKey::new(RecordKind::DraftTail, k));
            if let Some(t) = self.core.machine_mut().tails.get_mut(&k) {
                t.loc.ram = false;
                t.loc.gpu = None;
            }
        }
    }

    pub fn take_prune_events(&mut self) -> Vec<DiskPruneEvent> {
        self.prune_events.drain(..).collect()
    }

    fn record_prune(&mut self, hash: u64, page_idx: usize, reason: &'static str, had_durable: bool, hit_turn: bool) {
        if self.prune_events.len() >= PRUNE_EVENTS_CAP {
            self.prune_events.pop_front();
        }
        let m = self.core.machine().metrics_snapshot();
        self.prune_events.push_back(DiskPruneEvent {
            page_idx,
            block_hash: hash,
            reason,
            had_durable_copy: had_durable,
            descendants_removed: 0,
            hit_turn_ckpt: hit_turn,
            disk_pending_jobs: m.pending_jobs,
            disk_pending_bytes: m.reserved_bytes,
        });
    }

    pub(crate) fn alloc_pages(&mut self, kv: &mut PagedKvPool, n: usize) -> Result<Vec<i32>> {
        while kv.free_pages.len() < n {
            if !self.evict_one_leaf(kv) {
                anyhow::bail!("KV OOM even after radix eviction: need {n}, free {}", kv.free_pages.len());
            }
        }
        let pages = kv.alloc_pages(n)?;
        for &p in &pages {
            let idx = p as usize;
            debug_assert!(self.active_refs[idx] == 0 && self.block_refs[idx] == 0,
                "allocated GPU page {p} already in use (active={}, block={})",
                self.active_refs[idx], self.block_refs[idx]);
            self.active_refs[idx] = 1;
        }
        Ok(pages)
    }
    fn evict_one_snapshot(&mut self) -> bool {
        let victim = self
            .core
            .machine()
            .snaps
            .values()
            .filter(|s| s.pins == 0 && s.lease == 0)
            .min_by_key(|s| (s.touch, s.key))
            .map(|s| s.key);
        let Some(key) = victim else { return false };
        // Only count/report success when invalidation actually happened:
        // a DB/poisoned failure leaves the snapshot in place, and reporting
        // `true` here would make the caller retry the same victim forever.
        let invalidated = self
            .core
            .machine_mut()
            .invalidate_snapshot(key, DropReason::EvictedCap)
            .is_ok()
            && !self.core.machine().snaps.contains_key(&key);
        if !invalidated {
            return false;
        }
        self.snap_evictions += 1;
        true
    }

    fn evict_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        // Iterative, bounded: each successful snapshot eviction removes
        // exactly one snapshot, so snapshot attempts are capped at the
        // initial snapshot count + 1. A DB/poisoned failure (or a snapshot
        // eviction that does not remove its victim) returns `false`
        // instead of recursing onto the same victim until stack overflow.
        let snap_bound = self.core.machine().snaps.len() + 1;
        let mut snapshot_attempts = 0usize;
        loop {
            let t_select = std::time::Instant::now();
            let victim = {
                let m = self.core.machine();
                m.tree
                    .nodes()
                    .filter(|n| {
                        n.children.is_empty()
                            && n.pins == 0
                            && n.lease == 0
                            && n.comp(ComponentKind::Full).present
                            && n.loc.gpu.is_some_and(|slot| {
                                let s = slot as usize;
                                s < self.active_refs.len() && self.active_refs[s] == 0
                            })
                            && !m.snaps.values().any(|sp| sp.anchor_page == n.key)
                    })
                    .min_by_key(|n| (n.comp(ComponentKind::Full).last_use, n.key))
                    .map(|n| (n.key, n.block_idx, n.loc))
            };
            let Some((key, block_idx, loc)) = victim else {
                self.evict_select_ms += t_select.elapsed().as_secs_f64() * 1000.0;
                self.evict_select_count += 1;
                if snapshot_attempts >= snap_bound {
                    return false;
                }
                snapshot_attempts += 1;
                if !self.evict_one_snapshot() {
                    return false;
                }
                continue;
            };
            self.evict_select_ms += t_select.elapsed().as_secs_f64() * 1000.0;
            self.evict_select_count += 1;
            let hash = key.0 as u64;
            let gpu = loc.gpu.unwrap() as i32;
            let had_durable = loc.has_durable_disk();
            let hit_turn = self
                .core
                .machine()
                .snapped(key)
                .is_some_and(|s| s.tier == SnapTier::Turn);
            let mut spilled = false;
            if self.disk_tier.is_some() && self.page_bytes > 0 {
                let t_d2h = std::time::Instant::now();
                let payload = capture_gpu_page(kv, gpu, self.page_bytes, self.spill_stream);
                self.evict_d2h_ms += t_d2h.elapsed().as_secs_f64() * 1000.0;
                if let Some(payload) = payload {
                    self.evict_d2h_pages += 1;
                    self.core
                        .machine_mut()
                        .store_mem_payload(RecordKey::page(key), Arc::from(payload));
                    let t_spill = std::time::Instant::now();
                    spilled = self
                        .core
                        .machine_mut()
                        .spill_page(key, self.page_bytes as u64);
                    self.evict_spill_ms += t_spill.elapsed().as_secs_f64() * 1000.0;
                    if spilled {
                        self.evict_spill_pages += 1;
                        self.evict_spill_bytes += self.page_bytes as u64;
                        self.ram_spills += 1;
                    }
                }
            }
            if !spilled {
                if self.ram_budget_bytes >= self.page_bytes && self.page_bytes > 0 {
                    self.ram_spills += 1;
                }
                // Drop from core tree (no disk durable copy kept).
                let m = self.core.machine_mut();
                m.tree.remove_leaf(key);
                m.mem_payloads.remove(&RecordKey::page(key));
                m.bump_version();
            } else {
                self.core.machine_mut().set_gpu_slot(key, None);
            }
            let idx = gpu as usize;
            self.active_refs[idx] = 0;
            self.block_refs[idx] = self.block_refs[idx].saturating_sub(1);
            if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 {
                kv.free_pages.push(gpu);
            }
            self.evictions += 1;
            self.record_prune(hash, block_idx as usize, "evicted", had_durable, hit_turn);
            return true;
        }
    }

    pub fn active_pages(&self) -> usize {
        self.active_refs.iter().filter(|&&r| r > 0).count()
    }
    pub fn occupied_pages(&self, kv: &PagedKvPool) -> usize {
        kv.max_global_pages.saturating_sub(kv.free_pages.len())
    }
    pub fn count_evictable_pages(&self) -> usize {
        let m = self.core.machine();
        let mut sim_children: std::collections::HashMap<BlockKey, u32> =
            std::collections::HashMap::new();
        for n in m.tree.nodes() {
            sim_children.entry(n.key).or_insert(0);
        }
        for n in m.tree.nodes() {
            if let Some(p) = n.parent {
                if let Some(c) = sim_children.get_mut(&p) {
                    *c += 1;
                }
            }
        }
        let mut queue: Vec<BlockKey> = Vec::new();
        for n in m.tree.nodes() {
            if sim_children.get(&n.key).copied().unwrap_or(0) == 0
                && n.comp(ComponentKind::Full).present
                && n.loc.gpu.is_some_and(|slot| {
                    let s = slot as usize;
                    s < self.active_refs.len() && self.active_refs[s] == 0
                })
            {
                queue.push(n.key);
            }
        }
        let mut evictable = 0usize;
        let mut peeled: std::collections::HashSet<BlockKey> = std::collections::HashSet::new();
        while let Some(h) = queue.pop() {
            if !peeled.insert(h) {
                continue;
            }
            let Some(n) = m.tree.node(h) else { continue };
            if n.loc.gpu.is_some() {
                evictable += 1;
            }
            if let Some(p) = n.parent {
                if let Some(c) = sim_children.get_mut(&p) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        if let Some(pn) = m.tree.node(p) {
                            if pn.comp(ComponentKind::Full).present
                                && pn.loc.gpu.is_some_and(|slot| {
                                    let s = slot as usize;
                                    s < self.active_refs.len() && self.active_refs[s] == 0
                                })
                            {
                                queue.push(p);
                            }
                        }
                    }
                }
            }
        }
        evictable
    }

    pub fn matched_prefix_loc_counts(&self, tokens: &[u32], matched_tokens: usize) -> (usize, usize, bool) {
        let m = self.core.machine();
        let (mut inactive, mut spilled, mut partial) = (0usize, 0usize, false);
        let (mut parent, mut off, mut bidx) = (None, 0usize, 0u32);
        while off < matched_tokens {
            let end = (off + KV_GLOBAL_PAGE).min(matched_tokens);
            let key = self.ns.page_key(parent, bidx, &tokens[off..end]);
            let Some(n) = m.page(key) else { break };
            if n.parent != parent
                || n.block_idx != bidx
                || n.block_len as usize != end - off
            {
                break;
            }
            match n.loc.gpu {
                Some(slot) => {
                    if self.active_refs.get(slot as usize).copied().unwrap_or(0) == 0 {
                        inactive += 1;
                    }
                    partial |= end - off != KV_GLOBAL_PAGE;
                }
                None if n.loc.ram || n.loc.has_durable_disk() => spilled += 1,
                None => {}
            }
            parent = Some(key);
            off = end;
            bidx += 1;
        }
        (inactive, spilled, partial)
    }

    pub fn has_any_snap(&self, key: BlockKey) -> bool {
        self.core.machine().snapped(key).is_some()
    }

    pub fn estimate_matched_prefix(&self, tokens: &[u32]) -> (usize, usize) {
        let max_aligned = (tokens.len().saturating_sub(1) / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if max_aligned == 0 {
            return (0, 0);
        }
        let m = self.core.machine();
        let restorable = |n: &super::kvcore::tree::PageNode| n.loc.has_readable_source();
        let (mut parent, mut off, mut bidx, mut full_keys) = (None, 0usize, 0u32, Vec::new());
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let key = self.ns.page_key(parent, bidx, &tokens[off..off + KV_GLOBAL_PAGE]);
            let ok = m.page(key).is_some_and(|n| {
                n.parent == parent
                    && n.block_idx == bidx
                    && n.block_len as usize == KV_GLOBAL_PAGE
                    && restorable(n)
            });
            if !ok {
                break;
            }
            full_keys.push(key);
            parent = Some(key);
            off += KV_GLOBAL_PAGE;
            bidx += 1;
        }
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let key = self.ns.page_key(parent, bidx, &tokens[off..off + sub]);
            let ok = m.page(key).is_some_and(|n| {
                n.parent == parent
                    && n.block_idx == bidx
                    && n.block_len as usize == sub
                    && restorable(n)
            });
            if ok && self.has_any_snap(key) {
                return (off + sub, full_keys.len() + 1);
            }
            sub -= RADIX_SUB_ALIGN;
        }
        for i in (0..full_keys.len()).rev() {
            if self.has_any_snap(full_keys[i]) {
                return ((i + 1) * KV_GLOBAL_PAGE, i + 1);
            }
            let par = if i == 0 { None } else { Some(full_keys[i - 1]) };
            let page_off = i * KV_GLOBAL_PAGE;
            let mut psub = KV_GLOBAL_PAGE - RADIX_SUB_ALIGN;
            while psub >= RADIX_SUB_ALIGN {
                let ph = self.ns.page_key(par, i as u32, &tokens[page_off..page_off + psub]);
                if self.has_any_snap(ph)
                    && m.page(ph).is_some_and(|n| {
                        n.parent == par
                            && n.block_idx == i as u32
                            && n.block_len as usize == psub
                            && restorable(n)
                    })
                {
                    return (page_off + psub, i + 1);
                }
                psub -= RADIX_SUB_ALIGN;
            }
        }
        (0, 0)
    }

    pub fn should_defer_for_inflight(&self, tokens: &[u32], have_matched: usize) -> bool {
        let threshold = have_matched.saturating_add(64);
        if tokens.len() <= threshold {
            return false;
        }
        let wanted: Vec<(usize, BlockKey)> = self
            .in_flight
            .iter()
            .flat_map(|inf| inf.prefix_hashes.iter().copied())
            .filter(|&(len, _)| len > threshold && len <= tokens.len())
            .collect();
        if wanted.is_empty() {
            return false;
        }
        let mut parent = None;
        let mut off = 0usize;
        let mut idx = 0u32;
        while off + KV_GLOBAL_PAGE <= tokens.len() {
            let key = self
                .ns
                .page_key(parent, idx, &tokens[off..off + KV_GLOBAL_PAGE]);
            off += KV_GLOBAL_PAGE;
            idx += 1;
            if wanted
                .iter()
                .any(|&(len, h)| len == off && h == key)
            {
                return true;
            }
            parent = Some(key);
        }
        false
    }

    #[cfg(test)]
    pub fn metrics(&self) -> super::kvcore::records::CoreMetrics {
        self.core.metrics()
    }

    /// Restore moments: index chain built from prompt tokens matching the
    /// cached chained page keys (full 128-token pages + aligned frontier).
    pub(crate) fn prompt_chain(&self, tokens: &[u32]) -> Vec<BlockKey> {
        let max_aligned = (tokens.len() / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        let mut out = Vec::new();
        let mut parent = None;
        let mut off = 0usize;
        let mut bidx = 0u32;
        while off + KV_GLOBAL_PAGE <= max_aligned {
            let key = self
                .ns
                .page_key(parent, bidx, &tokens[off..off + KV_GLOBAL_PAGE]);
            out.push(key);
            parent = Some(key);
            off += KV_GLOBAL_PAGE;
            bidx += 1;
        }
        let rem = (max_aligned - off).min(KV_GLOBAL_PAGE - RADIX_SUB_ALIGN);
        let mut sub = (rem / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        while sub >= RADIX_SUB_ALIGN {
            let key = self.ns.page_key(parent, bidx, &tokens[off..off + sub]);
            if self
                .core
                .machine()
                .page(key)
                .is_some_and(|n| n.block_len as usize == sub)
            {
                out.push(key);
                break;
            }
            sub -= RADIX_SUB_ALIGN;
        }
        out
    }

    pub(crate) fn insert_tail_payload_block(
        &mut self,
        component: ComponentKind,
        anchor_page: BlockKey,
        range_start: u32,
        range_end: u32,
        token_end: usize,
        payload: Arc<[u8]>,
    ) -> BlockKey {
        self.core
            .machine_mut()
            .insert_tail_payload_block(component, anchor_page, range_start, range_end, token_end, payload)
            .expect("tail payload block insert")
    }

    pub(crate) fn spill_tail_payload(&mut self, kind: RecordKind, key: BlockKey, payload: &[u8]) -> bool {
        let rk = RecordKey::new(kind, key);
        let Some(rec) = self.core.machine().tail(key).cloned() else {
            return false;
        };
        if payload.len() as u64 != rec.bytes {
            // Content-addressed records are immutable: never publish bytes that
            // disagree with the record's declared size.
            return false;
        }
        if rec.loc.has_durable_disk() {
            // Already durable: verify the caller's payload is the canonical
            // payload (identical content) rather than silently accepting a
            // different body under the same key.
            return self
                .core
                .machine()
                .read_record_payload(rk)
                .is_some_and(|existing| existing.as_slice() == payload);
        }
        self.core.machine_mut().write_payload_now(rk, payload)
    }

    pub(crate) fn persist_snapshot(
        &mut self,
        snap_key: BlockKey,
        anchor: BlockKey,
        bidx: u32,
        lineage: &str,
        tier: SnapTier,
        tail_deps: Vec<BlockKey>,
        required_mask: u32,
    ) -> bool {
        let (status, err) = self.core.machine_mut().put_snap_with_tails_required(
            snap_key,
            anchor,
            bidx,
            lineage,
            16,
            tier,
            tail_deps,
            required_mask,
            true,
        );
        if !matches!(
            status,
            super::kvcore::publish::PutStatus::Durable | super::kvcore::publish::PutStatus::Duplicate
        ) {
            tracing::debug!(?snap_key, ?err, "snapshot admission rejected by core capacity policy");
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn test_seed_page_key(
        &mut self,
        key: BlockKey,
        parent: Option<BlockKey>,
        block_idx: usize,
        block_len: usize,
        gpu: Option<i32>,
        ram: bool,
        disk: bool,
    ) {
        self.core
            .machine_mut()
            .put_page_with_slot(key, parent, block_idx as u32, block_len as u16, "", gpu.map(|g| g as u32))
            .expect("seed page");
        if let Some(g) = gpu {
            let gi = g as usize;
            if gi < self.block_refs.len() {
                self.block_refs[gi] += 1;
            }
        }
        let m = self.core.machine_mut();
        if let Some(n) = m.tree.node_mut(key) {
            n.loc.ram = ram;
            if disk {
                n.loc.disk = Some(super::kvcore::records::DiskSlot::durable(8, 1, 1, 0));
            }
        }
        m.bump_version();
    }

    #[cfg(test)]
    pub(crate) fn test_seed_snap_key(&mut self, key: BlockKey, tier: SnapTier) {
        let (block_idx, token_end) = self
            .core
            .machine()
            .page(key)
            .map_or((0, KV_GLOBAL_PAGE), |n| (n.block_idx, n.token_end));
        self.core.machine_mut().snaps.insert(
            key,
            super::kvcore::records::SnapRecord {
                key,
                anchor_page: key,
                block_idx,
                token_end,
                lineage: String::new(),
                tier,
                bytes: 8,
                tail_deps: Vec::new(),
                closure_mask: 0,
                loc: super::kvcore::records::Loc { gpu: None, ram: true, disk: None },
                pins: 0,
                lease: 0,
                touch: 1,
                drop: None,
            },
        );
        self.core.machine_mut().bump_version();
    }

    #[cfg(test)]
    pub(crate) fn test_write_snapshot_page(&mut self, h: u64, payload: &[u8]) -> bool {
        let key = BlockKey(h as u128);
        if self.core.machine().page(key).is_none() {
            let _ = self.core.machine_mut().put_page_with_slot(
                key,
                None,
                0,
                128,
                "",
                Some(1),
            );
        }
        self.core
            .machine_mut()
            .store_mem_payload(RecordKey::page(key), Arc::from(payload));
        let (status, _) = self.core.machine_mut().put_snap_with_tails(
            key,
            key,
            0,
            "",
            16,
            SnapTier::Reply,
            Vec::new(),
        );
        matches!(
            status,
            super::kvcore::publish::PutStatus::Durable | super::kvcore::publish::PutStatus::Duplicate
        )
    }

    #[cfg(test)]
    pub(crate) fn test_write_page(&mut self, h: u64, parent: u64, block_idx: u32, payload: &[u8]) -> bool {
        let key = BlockKey(h as u128);
        let par = if parent == 0 { None } else { Some(BlockKey(parent as u128)) };
        if self.core.machine().page(key).is_none() {
            let _ = self.core.machine_mut().put_page_with_slot(
                key,
                par,
                block_idx,
                128,
                "",
                None,
            );
        }
        self.core
            .machine_mut()
            .write_payload_now(RecordKey::page(key), payload)
    }

    pub(crate) fn report_restore_diag(&mut self, core_report: &CoreRestoreReport) {
        self.miss_no_snap += core_report
            .fallback_chain
            .iter()
            .filter(|c| c.failure.is_some())
            .count() as u64;
    }
}
