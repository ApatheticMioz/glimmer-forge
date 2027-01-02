//! Single-owner `CacheStateMachine`.
//!
//! One owner holds the radix tree (pages + per-component data), snapshots,
//! component tail blocks, leases/pins, the disk ledger derived from record
//! disk slots, the bounded drop graves and the SQLite metadata connection.
//! There are no parallel durable mirror sets: every disk transition is one
//! SQLite transaction plus content-addressed file publication/unlink; all
//! metrics are derived from the records.

use super::components::ComponentKind;
use super::db::{MetaDb, PersistedRow};
use super::files::{blob_path, FileOps};
#[cfg(test)]
use super::files::FsOps;
use super::keys::{BlockKey, NamespaceKey};
use super::records::*;
use super::tree::RadixTree;
use super::super::namespace_lock::NamespaceLock;
use anyhow::{bail, Context, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Volume free-space gauge used by the low-space reserve check.
pub trait FreeSpaceProvider: Send + Sync {
    fn free_bytes(&self) -> u64;
}

/// Unlimited free-space provider for tests/backends without a volume gauge.
pub struct UnlimitedFreeSpace;

impl FreeSpaceProvider for UnlimitedFreeSpace {
    fn free_bytes(&self) -> u64 {
        u64::MAX / 4
    }
}

/// Controllable free-space provider for deterministic low-space tests.
#[cfg(test)]
pub struct FixedFreeSpace(pub std::sync::atomic::AtomicU64);

#[cfg(test)]
impl FixedFreeSpace {
    pub fn new(bytes: u64) -> Self {
        Self(std::sync::atomic::AtomicU64::new(bytes))
    }

    pub fn set(&self, bytes: u64) {
        self.0.store(bytes, std::sync::atomic::Ordering::SeqCst);
    }
}

#[cfg(test)]
impl FreeSpaceProvider for FixedFreeSpace {
    fn free_bytes(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::SeqCst)
    }
}

/// Active restore lease over one snapshot and its closure records.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lease {
    pub id: u64,
    pub snap: BlockKey,
    pub keys: Vec<RecordKey>,
}

pub struct CacheStateMachine {
    pub(crate) cfg: CoreConfig,
    pub(crate) ns: NamespaceKey,
    pub(crate) base_dir: PathBuf,
    pub(crate) db: MetaDb,
    pub(crate) io: Arc<dyn FileOps>,
    pub(crate) free_space: Arc<dyn FreeSpaceProvider>,
    pub(crate) tree: RadixTree,
    pub(crate) snaps: BTreeMap<BlockKey, SnapRecord>,
    /// Canonical expected tail closure metadata loaded/persisted in SQLite.
    pub(crate) snap_closure_expected:
        BTreeMap<BlockKey, Vec<super::closure::ClosureEntry>>,
    pub(crate) tails: BTreeMap<BlockKey, TailRecord>,
    pub(crate) graves: HashMap<RecordKey, Grave>,
    pub(crate) leases: HashMap<u64, Lease>,
    pub(crate) next_lease_id: u64,
    pub(crate) next_gen: u64,
    pub(crate) next_seq: u64,
    pub(crate) tick: u64,
    pub(crate) state_version: u64,
    pub(crate) counters: Counters,
    pub(crate) drop_ring: VecDeque<DropEvent>,
    pub(crate) ready: bool,
    pub(crate) poisoned: bool,
    pub(crate) in_memory: bool,
    pub(crate) recovery: super::recovery::RecoveryReport,
    /// In-memory payload cache for GPU/RAM-resident records (single owner).
    pub(crate) mem_payloads: HashMap<RecordKey, Arc<[u8]>>,
    /// Exclusive per-namespace lock held for the lifetime of this owner.
    _namespace_lock: Option<NamespaceLock>,
}

impl CacheStateMachine {
    /// Open a namespace, recovering from SQLite + content-addressed files
    /// before the state machine becomes `ready`.
    #[cfg(test)]
    pub fn open(
        base_dir: &Path,
        ns: NamespaceKey,
        cfg: CoreConfig,
        io: Arc<dyn FileOps>,
    ) -> Result<Self> {
        Self::open_with_free_space(base_dir, ns, cfg, io, Arc::new(UnlimitedFreeSpace))
    }

    pub fn open_with_free_space(
        base_dir: &Path,
        ns: NamespaceKey,
        cfg: CoreConfig,
        io: Arc<dyn FileOps>,
        free_space: Arc<dyn FreeSpaceProvider>,
    ) -> Result<Self> {
        std::fs::create_dir_all(base_dir)
            .with_context(|| format!("creating KV namespace {}", base_dir.display()))?;
        let namespace_lock = NamespaceLock::acquire(base_dir)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let db = MetaDb::open(&base_dir.join("kvmeta.sqlite3"), ns.fingerprint())?;
        let mut machine = Self {
            cfg,
            ns,
            base_dir: base_dir.to_path_buf(),
            db,
            io,
            free_space,
            tree: RadixTree::new(),
            snaps: BTreeMap::new(),
            snap_closure_expected: BTreeMap::new(),
            tails: BTreeMap::new(),
            graves: HashMap::new(),
            leases: HashMap::new(),
            next_lease_id: 1,
            next_gen: 1,
            next_seq: 1,
            tick: 1,
            state_version: 0,
            counters: Counters::default(),
            drop_ring: VecDeque::new(),
            ready: false,
            poisoned: false,
            in_memory: false,
            recovery: super::recovery::RecoveryReport::default(),
            mem_payloads: HashMap::new(),
            _namespace_lock: Some(namespace_lock),
        };
        super::recovery::recover(&mut machine)?;
        machine.ready = true;
        Ok(machine)
    }

    /// Open an in-memory namespace (no disk tier) using SQLite `:memory:` and
    /// an in-memory `MemFileOps` store — zero directories, zero blob writes,
    /// zero fsyncs on disk.
    pub fn open_in_memory(ns: NamespaceKey, cfg: CoreConfig) -> Result<Self> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let base_dir = PathBuf::from(format!("mem://glimmer-kv-mem-{}-{seq}", std::process::id()));
        let db = super::db::MetaDb::open_in_memory(ns.fingerprint())?;
        let machine = Self {
            cfg, ns, base_dir, db, io: Arc::new(super::files::MemFileOps::default()),
            free_space: Arc::new(UnlimitedFreeSpace),
            tree: RadixTree::new(), snaps: BTreeMap::new(),
            snap_closure_expected: BTreeMap::new(), tails: BTreeMap::new(),
            graves: HashMap::new(), leases: HashMap::new(), next_lease_id: 1,
            next_gen: 1, next_seq: 1, tick: 1, state_version: 0,
            counters: Counters::default(), drop_ring: VecDeque::new(),
            ready: true, poisoned: false, in_memory: true,
            recovery: super::recovery::RecoveryReport::default(),
            mem_payloads: HashMap::new(),
            _namespace_lock: None,
        };
        Ok(machine)
    }

    #[cfg(test)]
    pub fn from_fs(base_dir: &Path, ns: NamespaceKey, cfg: CoreConfig) -> Result<Self> {
        Self::open(base_dir, ns, cfg, Arc::new(FsOps))
    }

    /// Checkpoint the SQLite WAL (best-effort) at clean shutdown, before
    /// `self.db` drops and closes the connection.
    pub fn checkpoint(&mut self) {
        let _ = self.db.checkpoint_truncate();
    }

    pub fn ram_page_bytes(&self) -> usize {
        self.mem_payloads
            .iter()
            .filter(|(k, _)| k.kind == RecordKind::Page)
            .map(|(_, v)| v.len())
            .sum()
    }

    pub fn enforce_ram_budget(&mut self, protect: Option<RecordKey>) -> u64 {
        let budget = self.cfg.ram_budget_bytes;
        if budget == 0 {
            return 0;
        }
        let mut evicted = 0u64;
        loop {
            if self.ram_page_bytes() <= budget {
                break;
            }
            // Prefer evicting RAM copies that already have another readable
            // source (GPU or durable disk) so snapshots stay restorable.
            let pick_backed = |backed_only: bool| -> Option<RecordKey> {
                self.mem_payloads
                    .keys()
                    .filter(|k| k.kind == RecordKind::Page && Some(**k) != protect)
                    .filter_map(|k| {
                        let n = self.tree.node(k.hash)?;
                        if n.pins > 0 || n.lease > 0 {
                            return None;
                        }
                        let backed = n.loc.gpu.is_some() || n.loc.has_durable_disk();
                        if backed_only && !backed {
                            return None;
                        }
                        if !backed_only {
                            let snap_uses = self.snaps.values().any(|s| {
                                self.tree
                                    .chain_of(s.anchor_page)
                                    .is_some_and(|c| c.contains(&n.key))
                            });
                            if snap_uses {
                                return None;
                            }
                        }
                        Some((*k, (n.touch, n.key)))
                    })
                    .min_by_key(|(_, ord)| *ord)
                    .map(|(k, _)| k)
            };
            let Some(victim) = pick_backed(true).or_else(|| pick_backed(false)) else {
                // No backed or snap-free page left (e.g. no-disk + --kv-ram-mib > 0):
                // evict the oldest unpinned/unleased snapshot to release its chain,
                // then retry. Stop if no snapshot can be invalidated.
                let snap_victim = self
                    .snaps
                    .values()
                    .filter(|s| s.pins == 0 && s.lease == 0)
                    .min_by_key(|s| (s.touch, s.key))
                    .map(|s| s.key);
                let Some(sk) = snap_victim else {
                    break;
                };
                if self.invalidate_snapshot(sk, DropReason::EvictedCap).is_err()
                    || self.snaps.contains_key(&sk)
                {
                    break;
                }
                continue;
            };
            self.drop_mem_payload(victim);
            self.counters.ram_evictions += 1;
            evicted += 1;
        }
        evicted
    }

    pub fn store_mem_payload(&mut self, key: RecordKey, payload: Arc<[u8]>) {
        self.mem_payloads.insert(key, payload);
        match key.kind {
            RecordKind::Page => {
                if let Some(n) = self.tree.node_mut(key.hash) { n.loc.ram = true; }
                if self.cfg.ram_budget_bytes > 0 {
                    self.enforce_ram_budget(Some(key));
                }
            }
            RecordKind::Snap => {
                if let Some(s) = self.snaps.get_mut(&key.hash) { s.loc.ram = true; }
            }
            _ => {
                if let Some(t) = self.tails.get_mut(&key.hash) { t.loc.ram = true; }
            }
        }
        self.bump_version();
    }

    pub fn drop_mem_payload(&mut self, key: RecordKey) {
        self.mem_payloads.remove(&key);
        match key.kind {
            RecordKind::Page => {
                if let Some(n) = self.tree.node_mut(key.hash) { n.loc.ram = false; }
            }
            RecordKind::Snap => {
                if let Some(s) = self.snaps.get_mut(&key.hash) { s.loc.ram = false; }
            }
            _ => {
                if let Some(t) = self.tails.get_mut(&key.hash) { t.loc.ram = false; }
            }
        }
    }

    /// Read a record payload from the in-memory cache or its verified disk blob.
    pub fn read_record_payload(&self, key: RecordKey) -> Option<Vec<u8>> {
        let slot = match key.kind {
            RecordKind::Page => self.tree.node(key.hash).and_then(|n| n.loc.disk),
            RecordKind::Snap => self.snaps.get(&key.hash).and_then(|s| s.loc.disk),
            _ => self.tails.get(&key.hash).and_then(|t| t.loc.disk),
        };
        if let Some(p) = self.mem_payloads.get(&key) {
            // Verify the cached bytes against the durable slot's declared
            // length + CRC before returning them; divergence is corruption,
            // never a silent in-memory override of disk state.
            if let Some(d) = slot {
                if !d.is_durable()
                    || p.len() as u64 != d.bytes
                    || super::files::crc32(p) != d.crc32
                {
                    return None;
                }
            } else if let Some(rec_bytes) = match key.kind {
                RecordKind::Page => None,
                RecordKind::Snap => self.snaps.get(&key.hash).map(|s| s.bytes),
                _ => self.tails.get(&key.hash).map(|t| t.bytes),
            } {
                if p.len() as u64 != rec_bytes {
                    return None;
                }
            }
            return Some(p.to_vec());
        }
        let slot = slot?;
        if !slot.is_durable() { return None; }
        let path = self.payload_path(key.kind, key.hash);
        super::files::read_verified(self.io.as_ref(), &path, slot.bytes, slot.crc32).ok()
    }

    pub fn record_loc(&self, key: RecordKey) -> Option<Loc> {
        match key.kind {
            RecordKind::Page => self.tree.node(key.hash).map(|n| n.loc),
            RecordKind::Snap => self.snaps.get(&key.hash).map(|s| s.loc),
            _ => self.tails.get(&key.hash).map(|t| t.loc),
        }
    }

    /// Persist actual payload bytes for an existing record (publish path).
    pub fn write_payload_now(&mut self, key: RecordKey, payload: &[u8]) -> bool {
        let bytes = payload.len() as u64;
        matches!(
            self.write_now(key, bytes, payload),
            Ok(ReserveOutcome::Reserved { .. }) | Ok(ReserveOutcome::Duplicate { .. })
        )
    }

    #[cfg(test)]
    pub fn recovery_report(&self) -> &super::recovery::RecoveryReport {
        &self.recovery
    }

    #[cfg(test)]
    pub fn is_ready(&self) -> bool {
        self.ready
    }

    #[cfg(test)]
    pub fn config(&self) -> &CoreConfig {
        &self.cfg
    }

    pub(crate) fn ensure_writable(&self) -> Result<()> {
        if !self.ready {
            bail!("cache state machine is not ready");
        }
        if self.poisoned {
            bail!("cache state machine is poisoned after a metadata failure");
        }
        Ok(())
    }

    #[cfg(test)]
    pub fn bump_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    #[cfg(test)]
    pub fn advance_tick(&mut self, delta: u64) {
        self.tick = self.tick.saturating_add(delta);
    }

    pub fn page(&self, hash: BlockKey) -> Option<&super::tree::PageNode> {
        self.tree.node(hash)
    }

    pub fn page_mut(&mut self, hash: BlockKey) -> Option<&mut super::tree::PageNode> {
        self.tree.node_mut(hash)
    }

    pub fn snapped(&self, hash: BlockKey) -> Option<&SnapRecord> {
        self.snaps.get(&hash)
    }

    pub fn tail(&self, hash: BlockKey) -> Option<&TailRecord> {
        self.tails.get(&hash)
    }

    pub fn chain_of(&self, anchor: BlockKey) -> Option<Vec<BlockKey>> {
        self.tree.chain_of(anchor)
    }

    pub fn page_has_source(&self, hash: BlockKey) -> bool {
        self.tree.node(hash).is_some_and(|n| n.loc.has_readable_source())
    }

    #[cfg(test)]
    pub fn snap_has_source(&self, hash: BlockKey) -> bool {
        self.snaps.get(&hash).is_some_and(|s| s.loc.has_readable_source())
    }

    pub fn tail_has_source(&self, hash: BlockKey) -> bool {
        self.tails.get(&hash).is_some_and(|t| t.loc.has_readable_source())
    }

    pub fn disk_bytes_of(&self, key: RecordKey) -> u64 {
        match key.kind {
            RecordKind::Page => self
                .tree
                .node(key.hash)
                .and_then(|n| n.loc.disk)
                .map_or(0, |d| d.bytes),
            RecordKind::Snap => self
                .snaps
                .get(&key.hash)
                .and_then(|s| s.loc.disk)
                .map_or(0, |d| d.bytes),
            _ => self
                .tails
                .get(&key.hash)
                .and_then(|t| t.loc.disk)
                .map_or(0, |d| d.bytes),
        }
    }

    pub(crate) fn tail_referenced_by_snapshot(&self, tail: BlockKey) -> bool {
        self.snaps.values().any(|s| s.tail_deps.contains(&tail))
    }

    pub(crate) fn is_pinned_key(&self, key: RecordKey) -> bool {
        let (pins, lease) = match key.kind {
            RecordKind::Page => self
                .tree
                .node(key.hash)
                .map_or((0, 0), |n| (n.pins, n.lease)),
            RecordKind::Snap => self
                .snaps
                .get(&key.hash)
                .map_or((0, 0), |s| (s.pins, s.lease)),
            _ => self
                .tails
                .get(&key.hash)
                .map_or((0, 0), |t| (t.pins, t.lease)),
        };
        if pins > 0 || lease > 0 {
            return true;
        }
        // A tail referenced by any snapshot is part of that snapshot's
        // dependency closure and is not evictable as an orphan.
        key.kind.is_tail() && self.tail_referenced_by_snapshot(key.hash)
    }

    /// Total bytes charged in the single ledger (durable + writing rows).
    pub fn used_bytes(&self) -> u64 {
        let mut used = 0u64;
        for node in self.tree.nodes() {
            if let Some(d) = node.loc.disk {
                used += d.bytes;
            }
        }
        for s in self.snaps.values() {
            if let Some(d) = s.loc.disk {
                used += d.bytes;
            }
        }
        for t in self.tails.values() {
            if let Some(d) = t.loc.disk {
                used += d.bytes;
            }
        }
        used
    }

    pub fn reserved_bytes(&self) -> u64 {
        let mut r = 0u64;
        for node in self.tree.nodes() {
            if let Some(d) = node.loc.disk {
                if d.phase == DiskPhase::Writing {
                    r += d.bytes;
                }
            }
        }
        for s in self.snaps.values() {
            if let Some(d) = s.loc.disk {
                if d.phase == DiskPhase::Writing {
                    r += d.bytes;
                }
            }
        }
        for t in self.tails.values() {
            if let Some(d) = t.loc.disk {
                if d.phase == DiskPhase::Writing {
                    r += d.bytes;
                }
            }
        }
        r
    }

    pub fn pending_jobs_snapshot(&self) -> u64 {
        let mut n = 0u64;
        for node in self.tree.nodes() {
            if node.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        for s in self.snaps.values() {
            if s.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        for t in self.tails.values() {
            if t.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        n
    }

    #[cfg(test)]
    pub fn pending_jobs(&self) -> u64 {
        let mut n = 0u64;
        for node in self.tree.nodes() {
            if node.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        for s in self.snaps.values() {
            if s.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        for t in self.tails.values() {
            if t.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing) {
                n += 1;
            }
        }
        n
    }

    pub(crate) fn record_meta(&self, key: RecordKey) -> (u32, usize, String) {
        match key.kind {
            RecordKind::Page => self.tree.node(key.hash).map_or((0, 0, String::new()), |n| {
                (n.block_idx, n.token_end, n.lineage.clone())
            }),
            RecordKind::Snap => self.snaps.get(&key.hash).map_or((0, 0, String::new()), |s| {
                (s.block_idx, s.token_end, s.lineage.clone())
            }),
            _ => self.tails.get(&key.hash).map_or((0, 0, String::new()), |t| {
                (
                    t.range_end.saturating_sub(1),
                    t.token_end,
                    t.lineage.clone(),
                )
            }),
        }
    }

    pub(crate) fn push_drop_event(&mut self, g: Grave) {
        self.drop_ring.push_back(DropEvent {
            seq: g.seq,
            key: g.key,
            reason: g.reason,
            block_idx: g.block_idx,
            token_end: g.token_end,
            lineage: g.lineage,
        });
        while self.drop_ring.len() > self.cfg.drop_ring_cap {
            self.drop_ring.pop_front();
        }
    }

    pub(crate) fn payload_path(&self, kind: RecordKind, key: BlockKey) -> PathBuf {
        blob_path(&self.base_dir, kind, key)
    }

    #[cfg(test)]
    pub(crate) fn synthetic_payload(key: BlockKey, bytes: u64) -> Vec<u8> {
        // Deterministic, cheap payload for pure simulation tests (scaled
        // units are a few bytes; real integration passes actual KV bytes).
        let seed = key.0.to_le_bytes();
        let mut out = vec![0u8; bytes as usize];
        for (i, b) in out.iter_mut().enumerate() {
            *b = seed[i % 16];
        }
        out
    }

    /// Insert/refresh a full-attention page node in the tree (GPU resident by
    /// default with slot 1; use `put_page_with_slot` for real GPU slots).
    #[cfg(test)]
    pub fn put_page(
        &mut self,
        hash: BlockKey,
        parent: Option<BlockKey>,
        block_idx: u32,
        lineage: &str,
    ) -> Result<()> {
        let block_len = self.ns.page_tokens;
        self.put_page_with_slot(hash, parent, block_idx, block_len, lineage, Some(1))
    }

    pub fn put_page_with_slot(
        &mut self,
        hash: BlockKey,
        parent: Option<BlockKey>,
        block_idx: u32,
        block_len: u16,
        lineage: &str,
        gpu_slot: Option<u32>,
    ) -> Result<()> {
        let token_end = block_idx as usize * self.ns.page_tokens as usize
            + block_len as usize;
        let touch = self.tick;
        self.tree
            .insert_page(hash, parent, block_idx, block_len, lineage, token_end, touch)
            .map_err(|e| anyhow::anyhow!("tree insert failed: {e:?}"))?;
        if let Some(node) = self.tree.node_mut(hash) {
            node.loc.gpu = gpu_slot;
            let full = node.comp_mut(ComponentKind::Full);
            full.present = true;
            full.tombstoned = false;
            full.last_use = full.last_use.max(touch);
        }
        self.bump_version();
        Ok(())
    }

    /// Set the GPU slot for a page (`None` clears GPU residency).
    pub fn set_gpu_slot(&mut self, hash: BlockKey, slot: Option<u32>) -> bool {
        if let Some(node) = self.tree.node_mut(hash) {
            node.loc.gpu = slot;
            self.bump_version();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn pin_page(&mut self, hash: BlockKey) -> bool {
        if let Some(node) = self.tree.node_mut(hash) {
            node.pins = node.pins.saturating_add(1);
            self.bump_version();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn unpin_page(&mut self, hash: BlockKey) -> bool {
        if let Some(node) = self.tree.node_mut(hash) {
            node.pins = node.pins.saturating_sub(1);
            self.bump_version();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn pin_snap(&mut self, hash: BlockKey) -> bool {
        if let Some(s) = self.snaps.get_mut(&hash) {
            s.pins = s.pins.saturating_add(1);
            self.bump_version();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn unpin_snap(&mut self, hash: BlockKey) -> bool {
        if let Some(s) = self.snaps.get_mut(&hash) {
            s.pins = s.pins.saturating_sub(1);
            self.bump_version();
            true
        } else {
            false
        }
    }

    #[cfg(test)]
    pub fn touch_page(&mut self, hash: BlockKey, tick: u64) -> bool {
        if let Some(node) = self.tree.node_mut(hash) {
            node.touch = tick;
            node.comp_mut(ComponentKind::Full).last_use = tick;
            true
        } else {
            false
        }
    }

    pub fn bump_version(&mut self) {
        self.state_version = self.state_version.wrapping_add(1);
    }

    /// Collect current DB operations to apply atomically. Returns a plan
    /// without mutating state; commit helper applies in-memory mutation +
    /// DB transaction or leaves state unchanged on DB failure (except poison).
    pub(crate) fn commit_db(
        &mut self,
        upserts: &[PersistedRow],
        snap_deps: &[(BlockKey, BlockKey)],
        deletes: &[RecordKey],
        touches: &[(RecordKey, u64)],
        graves: &[Grave],
    ) -> Result<()> {
        let res = self.db.apply(
            upserts,
            snap_deps,
            deletes,
            touches,
            graves,
            self.cfg.grave_cap,
        );
        if let Err(e) = res {
            self.poisoned = true;
            return Err(e);
        }
        Ok(())
    }

    /// Best-effort unlink of evicted payload files; failures leave orphans
    /// for the startup sweep and are intentionally not retried here.
    pub(crate) fn unlink_payload_best_effort(&self, kind: RecordKind, key: BlockKey) {
        let path = self.payload_path(kind, key);
        let _ = self.io.unlink(&path);
    }

    /// Remove a record's disk slot / record from in-memory state after its DB
    /// row was deleted. Does not touch the file.
    pub(crate) fn apply_removed_record_in_memory(
        &mut self,
        key: RecordKey,
        reason: DropReason,
        removed_tail_deps: &mut Vec<BlockKey>,
    ) {
        match key.kind {
            RecordKind::Page => {
                let mut should_remove_node = false;
                if let Some(node) = self.tree.node_mut(key.hash) {
                    node.loc.disk = None;
                    let no_source = !node.loc.has_readable_source();
                    if no_source {
                        node.drop = Some(reason);
                        node.comp_mut(ComponentKind::Full).present = false;
                        node.comp_mut(ComponentKind::Full).tombstoned = true;
                    }
                    if no_source && node.children.is_empty() {
                        let snap_anchor = self.snaps.values().any(|s| s.anchor_page == key.hash);
                        if !snap_anchor && node.pins == 0 && node.lease == 0 {
                            should_remove_node = true;
                        }
                    }
                }
                if should_remove_node {
                    self.tree.remove_leaf(key.hash);
                    self.mem_payloads.remove(&RecordKey::page(key.hash));
                }
            }
            RecordKind::Snap => {
                if let Some(s) = self.snaps.remove(&key.hash) {
                    removed_tail_deps.extend(s.tail_deps);
                }
                self.snap_closure_expected.remove(&key.hash);
            }
            _ => {
                if let Some(t) = self.tails.remove(&key.hash) {
                    self.mem_payloads.remove(&RecordKey::new(t.kind, key.hash));
                    if let Some(node) = self.tree.node_mut(t.anchor_page) {
                        for c in ComponentKind::ALL {
                            let cs = node.comp_mut(c);
                            if cs.tail_key == Some(key.hash) {
                                cs.tail_key = None;
                                cs.present = false;
                                cs.tombstoned = true;
                                cs.bytes = 0;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Apply a planned set of victim removals atomically in SQLite, then
    /// mutate in-memory records and best-effort unlink files. `extra_upserts`
    /// / `extra_deletes` let publish commits piggy-back on the same tx.
    /// Returns true if the record currently has a disk row in memory.
    pub(crate) fn has_disk_slot(&self, key: RecordKey) -> bool {
        match key.kind {
            RecordKind::Page => self.tree.node(key.hash).and_then(|n| n.loc.disk).is_some(),
            RecordKind::Snap => self.snaps.get(&key.hash).and_then(|s| s.loc.disk).is_some(),
            _ => self.tails.get(&key.hash).and_then(|t| t.loc.disk).is_some(),
        }
    }

    pub(crate) fn apply_victims_commit(
        &mut self,
        victims: &[(RecordKey, DropReason)],
        mut upserts: Vec<PersistedRow>,
        snap_deps: &[(BlockKey, BlockKey)],
        mut deletes: Vec<RecordKey>,
        _extra_graves: Vec<Grave>,
    ) -> Result<()> {
        let mut dedup: Vec<(RecordKey, DropReason)> = Vec::new();
        let mut seen: BTreeSet<RecordKey> = BTreeSet::new();
        for (key, reason) in victims {
            if seen.insert(*key) && self.has_disk_slot(*key) {
                dedup.push((*key, *reason));
            }
        }
        // Build graves locally only: in-memory graves, counters, drop
        // ring and `next_seq` must not change until SQLite has committed.
        // On DB failure `commit_db` rolls the transaction back (and sets
        // `poisoned`), and this function returns the error with all of
        // that in-memory state exactly as it was before the call.
        let mut graves: Vec<Grave> = Vec::new();
        let mut next_seq = self.next_seq;
        for (key, reason) in &dedup {
            deletes.push(*key);
            let (block_idx, token_end, lineage) = self.record_meta(*key);
            let seq = next_seq;
            next_seq += 1;
            graves.push(Grave {
                key: *key,
                reason: *reason,
                block_idx,
                token_end,
                lineage,
                seq,
            });
        }
        upserts.retain(|r| !deletes.iter().any(|d| d.kind == r.kind && d.hash == r.hash));
        self.commit_db(&upserts, snap_deps, &deletes, &[], &graves)?;
        // SQLite committed: only now apply the in-memory consequences.
        self.next_seq = next_seq;
        for g in &graves {
            self.graves.insert(g.key, g.clone());
            self.counters.bump_eviction_kind(g.reason, g.key.kind);
            self.push_drop_event(g.clone());
        }
        let mut removed_tail_deps = Vec::new();
        let mut to_unlink = Vec::new();
        for (key, reason) in &dedup {
            if self.has_disk_slot(*key) {
                self.apply_removed_record_in_memory(*key, *reason, &mut removed_tail_deps);
                to_unlink.push((key.kind, key.hash));
            }
        }
        for (kind, key) in to_unlink {
            self.unlink_payload_best_effort(kind, key);
        }
        for dep in removed_tail_deps {
            let still_referenced = self
                .snaps
                .values()
                .any(|s| s.tail_deps.contains(&dep));
            if still_referenced {
                continue;
            }
            let can_drop = self
                .tails
                .get(&dep)
                .is_some_and(|t| t.pins == 0 && t.lease == 0 && !t.loc.has_durable_disk());
            if can_drop {
                if let Some(t) = self.tails.remove(&dep) {
                    self.mem_payloads.remove(&RecordKey::new(t.kind, dep));
                }
            }
        }
        self.bump_version();
        Ok(())
    }

    /// Evict a single record's disk copy explicitly (used by dependency
    /// tests and lineage-bound cleanup). Returns false if pinned/leased or if
    /// a page or tail is required by any retained snapshot.
    pub fn evict_asset(&mut self, key: RecordKey, reason: DropReason) -> Result<bool> {
        self.ensure_writable()?;
        if self.is_pinned_key(key) {
            return Ok(false);
        }
        if key.kind.is_tail() && self.tail_referenced_by_snapshot(key.hash) {
            return Ok(false);
        }
        if key.kind == RecordKind::Page {
            let ancestor = self
                .snaps
                .values()
                .any(|s| self.tree.chain_of(s.anchor_page).is_some_and(|c| c.contains(&key.hash)));
            if ancestor {
                return Ok(false);
            }
        }
        match key.kind {
            RecordKind::Page => {
                let node = match self.tree.node(key.hash) {
                    Some(n) if n.loc.disk.is_some() => n,
                    _ => return Ok(false),
                };
                if !node.children.is_empty() && node.loc.gpu.is_none() && !node.loc.ram {
                    // Keep prefix consistency: disk-only internal node is not
                    // a leaf unless its children are gone; caller should evict
                    // leaves first. Still allow if no snapshot depends on it?
                    // The dependency invariant already forbids snap dependents;
                    // evicting internal structural node would break chains.
                    return Ok(false);
                }
            }
            RecordKind::Snap => {
                if self.snaps.get(&key.hash).and_then(|s| s.loc.disk).is_none() {
                    return Ok(false);
                }
            }
            _ => {
                if self.tails.get(&key.hash).and_then(|t| t.loc.disk).is_none() {
                    return Ok(false);
                }
            }
        }
        self.apply_victims_commit(&[(key, reason)], Vec::new(), &[], Vec::new(), Vec::new())?;
        if key.kind == RecordKind::Snap {
            self.gc_orphans_now(reason)?;
        }
        Ok(true)
    }
}
