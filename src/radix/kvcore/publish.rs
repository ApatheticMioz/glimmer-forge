//! Publish / reservation / snapshot admission transitions.
//!
//! Payload publication order: plan capacity (read-only) -> write temp ->
//! fsync -> rename -> one SQLite transaction (upsert durable row, delete
//! victim rows, graves, totals) -> best-effort victim unlink. A failed
//! capacity plan leaves state unchanged; a failed file write leaves only a
//! temp file swept at startup; a crash before DB commit leaves an orphan
//! payload file swept at startup.

use super::components::ComponentKind;
use super::db::PersistedRow;
use super::files::crc32;
use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
use anyhow::Result;
use std::collections::BTreeSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PutStatus {
    Durable,
    Duplicate,
    Rejected,
}

impl CacheStateMachine {
    pub(crate) fn record_exists(&self, key: RecordKey) -> bool {
        match key.kind {
            RecordKind::Page => self.tree.contains(key.hash),
            RecordKind::Snap => self.snaps.contains_key(&key.hash),
            _ => self.tails.contains_key(&key.hash),
        }
    }

    pub(crate) fn record_disk_slot(&self, key: RecordKey) -> Option<DiskSlot> {
        match key.kind {
            RecordKind::Page => self.tree.node(key.hash).and_then(|n| n.loc.disk),
            RecordKind::Snap => self.snaps.get(&key.hash).and_then(|s| s.loc.disk),
            _ => self.tails.get(&key.hash).and_then(|t| t.loc.disk),
        }
    }

    pub(crate) fn set_record_disk_slot(&mut self, key: RecordKey, slot: Option<DiskSlot>) {
        match key.kind {
            RecordKind::Page => {
                if let Some(node) = self.tree.node_mut(key.hash) {
                    let touch = node.touch;
                    node.loc.disk = slot;
                    node.drop = None;
                    let full = node.comp_mut(ComponentKind::Full);
                    if let Some(d) = slot {
                        full.present = true;
                        full.tombstoned = false;
                        full.bytes = d.bytes;
                        full.last_use = full.last_use.max(touch);
                    }
                }
            }
            RecordKind::Snap => {
                if let Some(s) = self.snaps.get_mut(&key.hash) {
                    s.loc.disk = slot;
                    s.drop = None;
                }
            }
            _ => {
                if let Some(t) = self.tails.get_mut(&key.hash) {
                    t.loc.disk = slot;
                    t.drop = None;
                }
            }
        }
    }

    /// Build a persisted row from current record metadata with an explicit
    /// disk slot (used both before in-memory mutation for publish commit and
    /// for reservation rows).
    pub(crate) fn row_for_record_virtual(
        &self,
        key: RecordKey,
        disk: DiskSlot,
        seq: u64,
    ) -> Option<PersistedRow> {
        match key.kind {
            RecordKind::Page => {
                let n = self.tree.node(key.hash)?;
                Some(PersistedRow {
                    kind: RecordKind::Page,
                    hash: key.hash,
                    parent: n.parent,
                    anchor: None,
                    block_idx: n.block_idx,
                    block_len: n.block_len,
                    token_end: n.token_end,
                    lineage: n.lineage.clone(),
                    tier: None,
                    bytes: disk.bytes,
                    phase: disk.phase,
                    generation: disk.generation,
                    seq,
                    crc32: disk.crc32,
                    hits: disk.hits,
                    range_start: 0,
                    range_end: 0,
                    closure_mask: 0,
                })
            }
            RecordKind::Snap => {
                let s = self.snaps.get(&key.hash)?;
                Some(PersistedRow {
                    kind: RecordKind::Snap,
                    hash: key.hash,
                    parent: None,
                    anchor: Some(s.anchor_page),
                    block_idx: s.block_idx,
                    block_len: 0,
                    token_end: s.token_end,
                    lineage: s.lineage.clone(),
                    tier: Some(s.tier),
                    bytes: disk.bytes,
                    phase: disk.phase,
                    generation: disk.generation,
                    seq,
                    crc32: disk.crc32,
                    hits: disk.hits,
                    range_start: 0,
                    range_end: 0,
                    closure_mask: s.closure_mask,
                })
            }
            _ => {
                let t = self.tails.get(&key.hash)?;
                Some(PersistedRow {
                    kind: t.kind,
                    hash: key.hash,
                    parent: None,
                    anchor: Some(t.anchor_page),
                    block_idx: t.range_end.saturating_sub(1),
                    block_len: 0,
                    token_end: t.token_end,
                    lineage: t.lineage.clone(),
                    tier: None,
                    bytes: disk.bytes,
                    phase: disk.phase,
                    generation: disk.generation,
                    seq,
                    crc32: disk.crc32,
                    hits: disk.hits,
                    range_start: t.range_start,
                    range_end: t.range_end,
                    closure_mask: 0,
                })
            }
        }
    }

    pub(crate) fn snap_deps_for(&self, key: RecordKey) -> Vec<(BlockKey, BlockKey)> {
        if key.kind != RecordKind::Snap {
            return Vec::new();
        }
        self.snaps
            .get(&key.hash)
            .map(|s| s.tail_deps.iter().map(|t| (key.hash, *t)).collect())
            .unwrap_or_default()
    }

    pub(crate) fn record_reject(&mut self, key: RecordKey, reason: &WriteReject) {
        let s = reason.as_str();
        self.counters.bump_reject_kind(s, key.kind);
        if key.kind == RecordKind::Snap {
            self.counters.snapshots_rejected += 1;
        }
    }

    /// Reserve-before-write synchronous publish: capacity is checked before
    /// touching the filesystem; file publication precedes the single DB
    /// transaction; victims are unlinked only after the DB commit.
    pub fn write_now(
        &mut self,
        key: RecordKey,
        bytes: u64,
        payload: &[u8],
    ) -> Result<ReserveOutcome> {
        self.ensure_writable()?;
        if payload.len() as u64 != bytes {
            return Err(anyhow::anyhow!(
                "payload length {} != declared bytes {}",
                payload.len(),
                bytes
            ));
        }
        if !self.record_exists(key) {
            return Ok(ReserveOutcome::Rejected(
                if key.kind == RecordKind::Snap {
                    WriteReject::UnknownSnapshot
                } else {
                    WriteReject::MissingDependency(format!("{}:{}", key.kind.as_str(), key.hash))
                },
            ));
        }
        if key.kind == RecordKind::Snap {
            let snap = self.snaps.get(&key.hash).cloned().expect("exists");
            if let Some(issue) = self.check_snap_closure_impl(&snap, !self.in_memory, false, false) {
                let rej = WriteReject::MissingDependency(format!(
                    "{}:{}",
                    issue.asset.kind.as_str(),
                    issue.asset.hash
                ));
                self.record_reject(key, &rej);
                return Ok(ReserveOutcome::Rejected(rej));
            }
        }
        if let Some(slot) = self.record_disk_slot(key) {
            return Ok(ReserveOutcome::Duplicate {
                generation: Some(slot.generation),
            });
        }
        let mut protect = BTreeSet::new();
        protect.insert(key);
        let victims = match self.plan_space(bytes, &protect) {
            Ok(v) => v,
            Err(rej) => {
                self.record_reject(key, &rej);
                return Ok(ReserveOutcome::Rejected(rej));
            }
        };
        let generation = self.next_gen;
        self.next_gen += 1;
        let seq = self.next_seq;
        self.next_seq += 1;
        let crc = crc32(payload);
        let disk = DiskSlot::durable(bytes, generation, seq, crc);
        let path = self.payload_path(key.kind, key.hash);
        // In default no-disk mode (`in_memory`), avoid duplicating payload bytes
        // into both `mem_payloads` and `MemFileOps::blobs` (2x RAM on tails).
        let skip_blob_dup = self.in_memory && self.mem_payloads.contains_key(&key);
        if !skip_blob_dup {
            if let Err(e) = self.io.publish(&path, payload) {
                self.counters.write_failures += 1;
                return Err(anyhow::anyhow!("publishing payload: {e}"));
            }
        }
        let row = self
            .row_for_record_virtual(key, disk, seq)
            .ok_or_else(|| anyhow::anyhow!("record vanished before publish"))?;
        let snap_deps = self.snap_deps_for(key);
        self.apply_victims_commit(
            &victims,
            vec![row],
            &snap_deps,
            Vec::new(),
            Vec::new(),
        )?;
        self.set_record_disk_slot(key, Some(disk));
        self.counters.writes_committed += 1;
        if key.kind == RecordKind::Snap {
            if let Some(s) = self.snaps.get_mut(&key.hash) {
                s.touch = self.tick;
            }
        }
        self.bump_version();
        Ok(ReserveOutcome::Reserved { generation })
    }

    /// Async reservation: inserts a `Writing` row + totals reservation in one
    /// SQLite transaction (evicting victims in the same transaction).
    #[cfg(test)]
    pub fn reserve_write(&mut self, key: RecordKey, bytes: u64) -> Result<ReserveOutcome> {
        self.ensure_writable()?;
        if !self.record_exists(key) {
            return Ok(ReserveOutcome::Rejected(
                if key.kind == RecordKind::Snap {
                    WriteReject::UnknownSnapshot
                } else {
                    WriteReject::MissingDependency(format!("{}:{}", key.kind.as_str(), key.hash))
                },
            ));
        }
        if key.kind == RecordKind::Snap {
            let snap = self.snaps.get(&key.hash).cloned().expect("exists");
            if let Some(issue) = self.check_snap_closure_impl(&snap, !self.in_memory, false, false) {
                let rej = WriteReject::MissingDependency(format!(
                    "{}:{}",
                    issue.asset.kind.as_str(),
                    issue.asset.hash
                ));
                self.record_reject(key, &rej);
                return Ok(ReserveOutcome::Rejected(rej));
            }
        }
        if let Some(slot) = self.record_disk_slot(key) {
            return Ok(ReserveOutcome::Duplicate {
                generation: Some(slot.generation),
            });
        }
        let mut protect = BTreeSet::new();
        protect.insert(key);
        let victims = match self.plan_space(bytes, &protect) {
            Ok(v) => v,
            Err(rej) => {
                self.record_reject(key, &rej);
                return Ok(ReserveOutcome::Rejected(rej));
            }
        };
        let generation = self.next_gen;
        self.next_gen += 1;
        let seq = self.next_seq;
        self.next_seq += 1;
        let disk = DiskSlot::writing(bytes, generation, seq);
        let row = self
            .row_for_record_virtual(key, disk, seq)
            .ok_or_else(|| anyhow::anyhow!("record vanished before reservation"))?;
        let snap_deps = self.snap_deps_for(key);
        self.apply_victims_commit(
            &victims,
            vec![row],
            &snap_deps,
            Vec::new(),
            Vec::new(),
        )?;
        self.set_record_disk_slot(key, Some(disk));
        self.bump_version();
        Ok(ReserveOutcome::Reserved { generation })
    }

    /// Publish the payload for a reserved write and complete it durably.
    #[cfg(test)]
    pub fn publish_reserved(
        &mut self,
        key: RecordKey,
        generation: u64,
        payload: &[u8],
    ) -> Result<bool> {
        self.ensure_writable()?;
        let Some(slot) = self.record_disk_slot(key) else {
            return Ok(false);
        };
        if slot.phase != DiskPhase::Writing || slot.generation != generation {
            return Ok(false);
        }
        if payload.len() as u64 != slot.bytes {
            self.complete_write(key, generation, false)?;
            return Ok(false);
        }
        let path = self.payload_path(key.kind, key.hash);
        if self.io.publish(&path, payload).is_err() {
            self.counters.write_failures += 1;
            self.complete_write(key, generation, false)?;
            return Ok(false);
        }
        let crc = crc32(payload);
        let seq = self.next_seq;
        self.next_seq += 1;
        let durable = DiskSlot::durable(slot.bytes, generation, seq, crc);
        let row = self
            .row_for_record_virtual(key, durable, seq)
            .ok_or_else(|| anyhow::anyhow!("record vanished before completion"))?;
        let snap_deps = self.snap_deps_for(key);
        self.commit_db(&[row], &snap_deps, &[], &[], &[])?;
        self.set_record_disk_slot(key, Some(durable));
        self.counters.writes_committed += 1;
        self.bump_version();
        Ok(true)
    }

    /// Async completion event. On failure the Writing row is deleted and a
    /// grave recorded; the reservation is released exactly once. On success
    /// the already-published file is read back once to stamp length + crc.
    #[cfg(test)]
    pub fn complete_write(
        &mut self,
        key: RecordKey,
        generation: u64,
        ok: bool,
    ) -> Result<bool> {
        self.ensure_writable()?;
        let Some(slot) = self.record_disk_slot(key) else {
            return Ok(false);
        };
        if slot.phase != DiskPhase::Writing || slot.generation != generation {
            return Ok(false);
        }
        if !ok {
            let (bi, te, lin) = self.record_meta(key);
            let seq = self.next_seq;
            self.next_seq += 1;
            let g = Grave {
                key,
                reason: DropReason::WriteFailed,
                block_idx: bi,
                token_end: te,
                lineage: lin,
                seq,
            };
            self.commit_db(&[], &[], &[key], &[], std::slice::from_ref(&g))?;
            self.graves.insert(key, g.clone());
            self.counters.bump_eviction_kind(DropReason::WriteFailed, key.kind);
            self.push_drop_event(g);
            self.set_record_disk_slot(key, None);
            self.counters.write_failures += 1;
            self.bump_version();
            return Ok(false);
        }
        let path = self.payload_path(key.kind, key.hash);
        let payload = match self.io.read(&path) {
            Ok(p) => p,
            Err(_) => {
                return self.complete_write(key, generation, false);
            }
        };
        if payload.len() as u64 != slot.bytes {
            return self.complete_write(key, generation, false);
        }
        let crc = crc32(&payload);
        let seq = self.next_seq;
        self.next_seq += 1;
        let durable = DiskSlot::durable(slot.bytes, generation, seq, crc);
        let row = self
            .row_for_record_virtual(key, durable, seq)
            .ok_or_else(|| anyhow::anyhow!("record vanished on completion"))?;
        let snap_deps = self.snap_deps_for(key);
        self.commit_db(&[row], &snap_deps, &[], &[], &[])?;
        self.set_record_disk_slot(key, Some(durable));
        self.counters.writes_committed += 1;
        self.bump_version();
        Ok(true)
    }

    /// Persist a durable disk copy of a page WITHOUT clearing `loc.gpu` or
    /// `loc.ram`. Used by `RadixKvManager` so `block_refs` always stays in
    /// exact lockstep with `node.loc.gpu`.
    pub(crate) fn persist_page_copy(&mut self, hash: BlockKey, bytes: u64) -> bool {
        let _ = bytes;
        let Some(node) = self.tree.node(hash) else {
            return false;
        };
        if let Some(d) = node.loc.disk {
            if d.phase == DiskPhase::Durable {
                return true;
            }
            if d.phase == DiskPhase::Writing {
                return false;
            }
        }
        let payload = match self.mem_payloads.get(&RecordKey::page(hash)) {
            Some(p) => p.to_vec(),
            None => {
                #[cfg(test)]
                {
                    Self::synthetic_payload(hash, bytes)
                }
                #[cfg(not(test))]
                {
                    return false;
                }
            }
        };
        let bytes = payload.len() as u64;
        matches!(
            self.write_now(RecordKey::page(hash), bytes, &payload),
            Ok(ReserveOutcome::Reserved { .. }) | Ok(ReserveOutcome::Duplicate { .. })
        )
    }

    /// Spill a page to durable disk (synchronous publish, deterministic
    /// payload for simulation). Moves residency off GPU/RAM on success; on
    /// rejection the live GPU/RAM copy is kept. (`RadixKvManager` uses
    /// `persist_page_copy` + `bind_gpu_slot` instead so `block_refs` never drifts.)
    #[cfg(test)]
    pub fn spill_page(&mut self, hash: BlockKey, bytes: u64) -> bool {
        let _ = bytes;
        let Some(node) = self.tree.node(hash) else {
            return false;
        };
        if let Some(d) = node.loc.disk {
            if d.phase == DiskPhase::Durable {
                return true;
            }
            if d.phase == DiskPhase::Writing {
                return false;
            }
        }
        let saved_gpu = node.loc.gpu;
        let saved_ram = node.loc.ram;
        if let Some(n) = self.tree.node_mut(hash) {
            n.loc.gpu = None;
            n.loc.ram = false;
        }
        let payload = match self.mem_payloads.get(&RecordKey::page(hash)) {
            Some(p) => p.to_vec(),
            None => {
                #[cfg(test)]
                {
                    Self::synthetic_payload(hash, bytes)
                }
                #[cfg(not(test))]
                {
                    if let Some(n) = self.tree.node_mut(hash) {
                        n.loc.gpu = saved_gpu;
                        n.loc.ram = saved_ram;
                    }
                    return false;
                }
            }
        };
        let bytes = payload.len() as u64;
        match self.write_now(RecordKey::page(hash), bytes, &payload) {
            Ok(ReserveOutcome::Reserved { .. }) | Ok(ReserveOutcome::Duplicate { .. }) => true,
            Ok(ReserveOutcome::Rejected(_)) | Err(_) => {
                if let Some(n) = self.tree.node_mut(hash) {
                    n.loc.gpu = saved_gpu;
                    n.loc.ram = saved_ram;
                }
                false
            }
        }
    }

    /// Disk-capacity requirement for admitting a snapshot with its full page
    /// chain (plus tail deps) alongside the current mandatory closure
    /// (leases/pins). Used to reject impossible snapshot admissions before
    /// any page is spilled or any retained asset is evicted.
    pub(crate) fn snapshot_closure_requirement(
        &self,
        chain: &[BlockKey],
        snap_bytes: u64,
        tail_deps: &[BlockKey],
    ) -> u64 {
        let mut page_set: BTreeSet<BlockKey> = chain.iter().copied().collect();
        let mut tail_set: BTreeSet<BlockKey> = tail_deps.iter().copied().collect();
        let mut extra_snap_bytes = 0u64;
        for s in self.snaps.values() {
            if s.pins > 0 || s.lease > 0 {
                if let Some(c) = self.tree.chain_of(s.anchor_page) {
                    page_set.extend(c);
                }
                tail_set.extend(s.tail_deps.iter().copied());
                extra_snap_bytes += s.loc.disk.map_or(0, |d| d.bytes);
            }
        }
        for node in self.tree.nodes() {
            if node.pins > 0 || node.lease > 0 {
                page_set.insert(node.key);
            }
        }
        for t in self.tails.values() {
            if t.pins > 0 || t.lease > 0 {
                tail_set.insert(t.key);
            }
        }
        for lease in self.leases.values() {
            for k in &lease.keys {
                if k.kind == RecordKind::Page {
                    page_set.insert(k.hash);
                } else if k.kind.is_tail() {
                    tail_set.insert(k.hash);
                }
            }
        }
        let mut total = snap_bytes.saturating_add(extra_snap_bytes);
        let chain_set: BTreeSet<BlockKey> = chain.iter().copied().collect();
        for p in &page_set {
            let disk = self.tree.node(*p).and_then(|n| n.loc.disk);
            if chain_set.contains(p) {
                let actual = if let Some(d) = disk {
                    d.bytes
                } else {
                    self.mem_payloads
                        .get(&RecordKey::page(*p))
                        .map(|b| b.len() as u64)
                        .unwrap_or(self.cfg.page_disk_hint)
                };
                total = total.saturating_add(actual);
            } else if let Some(d) = disk {
                total = total.saturating_add(d.bytes);
            }
        }
        let tail_chain: BTreeSet<BlockKey> = tail_deps.iter().copied().collect();
        for tk in &tail_set {
            let rec = self.tails.get(tk);
            if tail_chain.contains(tk) {
                total = total.saturating_add(match rec {
                    Some(r) if r.loc.has_durable_disk() => r.loc.disk.map_or(0, |d| d.bytes),
                    Some(r) => r.bytes,
                    None => 0,
                });
            } else if let Some(d) = rec.and_then(|r| r.loc.disk) {
                total = total.saturating_add(d.bytes);
            }
        }
        total
    }

    /// Insert/update a snapshot anchored on a complete page chain. The
    /// snapshot manifest has no whole-tail SWA ring copy; tail state is
    /// referenced through `tail_deps` paged tail blocks.
    #[cfg(test)]
    pub fn put_snap(
        &mut self,
        hash: BlockKey,
        anchor: BlockKey,
        block_idx: u32,
        lineage: &str,
        bytes: u64,
        tier: SnapTier,
    ) -> (PutStatus, Option<String>) {
        self.put_snap_with_tails(hash, anchor, block_idx, lineage, bytes, tier, Vec::new())
    }

    #[cfg(test)]
    pub fn put_snap_with_tails(
        &mut self,
        hash: BlockKey,
        anchor: BlockKey,
        block_idx: u32,
        lineage: &str,
        bytes: u64,
        tier: SnapTier,
        tail_deps: Vec<BlockKey>,
    ) -> (PutStatus, Option<String>) {
        self.put_snap_with_tails_req(
            hash,
            anchor,
            block_idx,
            lineage,
            bytes,
            tier,
            tail_deps,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn put_snap_with_tails_required(
        &mut self,
        hash: BlockKey,
        anchor: BlockKey,
        block_idx: u32,
        lineage: &str,
        bytes: u64,
        tier: SnapTier,
        tail_deps: Vec<BlockKey>,
        required_mask: u32,
        retain_rejected: bool,
    ) -> (PutStatus, Option<String>) {
        self.put_snap_with_tails_req(
            hash,
            anchor,
            block_idx,
            lineage,
            bytes,
            tier,
            tail_deps,
            Some(required_mask),
            retain_rejected,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn put_snap_with_tails_req(
        &mut self,
        hash: BlockKey,
        anchor: BlockKey,
        block_idx: u32,
        lineage: &str,
        bytes: u64,
        tier: SnapTier,
        tail_deps: Vec<BlockKey>,
        required_mask: Option<u32>,
        retain_rejected: bool,
    ) -> (PutStatus, Option<String>) {
        if self.ensure_writable().is_err() {
            return (PutStatus::Rejected, Some("not_ready".into()));
        }
        let Some(anchor_node) = self.tree.node(anchor) else {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("unknown_anchor", RecordKind::Snap);
            return (PutStatus::Rejected, Some("unknown_anchor".into()));
        };
        if anchor_node.block_idx != block_idx {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("anchor_idx_mismatch", RecordKind::Snap);
            return (PutStatus::Rejected, Some("anchor_idx_mismatch".into()));
        }
        let token_end = anchor_node.token_end;
        let Some(precheck_chain) = self.tree.chain_of(anchor) else {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        };
        // Validate the proposed tail closure before any state mutation.
        let tails_ok = tail_deps.iter().all(|t| {
            self.tails
                .get(t)
                .is_some_and(|rec| rec.loc.has_durable_disk())
        });
        if !tails_ok {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        }
        if self
            .validate_tail_deps_coherent(&precheck_chain, token_end, &tail_deps)
            .is_some()
        {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        }
        let Some(closure_entries) = self.closure_entries_for(&tail_deps) else {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        };
        let existing_old = self.snaps.get(&hash).cloned();
        if let Some(old) = &existing_old {
            if old.loc.disk.is_some() {
                // A committed snapshot is immutable: a duplicate key is a
                // validated no-op (never mutates the existing record or its
                // tail closure).
                return (PutStatus::Duplicate, None);
            }
        }
        let required_mask = required_mask.unwrap_or_else(|| {
            let mut mask = 0u32;
            for e in &closure_entries {
                mask |= super::closure::closure_mask_bit(e.kind);
            }
            mask
        }) & super::closure::CLOSURE_ALL_MASK;
        // Admission enforces the exact canonical closure re-derived from
        // anchor/token_end/window rules; an incomplete or divergent closure is
        // never published.
        let expected_entries = self.derive_expected_closure_at(
            anchor,
            token_end,
            &precheck_chain,
            required_mask,
            token_end,
        );
        let closure_ok = expected_entries.is_ok_and(|expected| *expected == closure_entries);
        if !closure_ok {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            if retain_rejected && existing_old.is_none() {
                // Keep the rejected snapshot visible only in memory (never
                // durable): restore/closure validation still rejects it, while
                // restart drops it because no DB row was admitted.
                let now = self.tick;
                self.snaps.insert(
                    hash,
                    SnapRecord {
                        key: hash,
                        anchor_page: anchor,
                        block_idx,
                        token_end,
                        lineage: lineage.to_string(),
                        tier,
                        bytes,
                        tail_deps,
                        closure_mask: required_mask,
                        loc: Loc { gpu: None, ram: true, disk: None },
                        pins: 0,
                        lease: 0,
                        touch: now,
                        drop: None,
                    },
                );
            }
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        }
        if self.snapshot_closure_requirement(&precheck_chain, bytes, &tail_deps)
            > self.cfg.cap_bytes
        {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        }
        let now = self.tick;
        // Materialize every ancestor page durably while pinned, before
        // inserting/mutating any snapshot record.
        for p in &precheck_chain {
            if let Some(n) = self.tree.node_mut(*p) {
                n.pins = n.pins.saturating_add(1);
            }
        }
        let mut dep_ok = true;
        for p in &precheck_chain {
            if self.in_memory {
                // Default no-disk mode: GPU/RAM-resident pages do not need to
                // be copied to disk blobs (MemFileOps) just to admit a snap.
                let readable = self
                    .tree
                    .node(*p)
                    .is_some_and(|n| n.loc.has_readable_source());
                if !readable {
                    dep_ok = false;
                    break;
                }
                continue;
            }
            let durable = self
                .tree
                .node(*p)
                .and_then(|n| n.loc.disk)
                .is_some_and(|d| d.phase == DiskPhase::Durable);
            if durable {
                continue;
            }
            if !self.persist_page_copy(*p, self.cfg.page_disk_hint) {
                dep_ok = false;
                break;
            }
        }
        for p in &precheck_chain {
            if let Some(n) = self.tree.node_mut(*p) {
                n.pins = n.pins.saturating_sub(1);
            }
        }
        if !dep_ok {
            self.counters.snapshots_rejected += 1;
            self.counters.bump_reject_kind("missing_dependency_closure", RecordKind::Snap);
            let _ = self.gc_orphans_now(DropReason::Explicit);
            return (PutStatus::Rejected, Some("missing_dependency_closure".into()));
        }
        let candidate_check = SnapRecord {
            key: hash,
            anchor_page: anchor,
            block_idx,
            token_end,
            lineage: lineage.to_string(),
            tier,
            bytes,
            tail_deps: tail_deps.clone(),
            closure_mask: required_mask,
            loc: Loc { gpu: None, ram: true, disk: None },
            pins: 0,
            lease: 0,
            touch: now,
            drop: None,
        };
        if let Some(issue) =
            self.check_snap_closure_impl(&candidate_check, !self.in_memory, false, false)
        {
            let rej = WriteReject::MissingDependency(format!(
                "{}:{}",
                issue.asset.kind.as_str(),
                issue.asset.hash
            ));
            self.record_reject(RecordKey::snap(hash), &rej);
            let _ = self.gc_orphans_now(DropReason::Explicit);
            return (PutStatus::Rejected, Some(rej.as_str().to_string()));
        }
        if let Some(s) = self.snaps.get_mut(&hash) {
            s.touch = now;
            s.tier = tier;
            s.bytes = bytes;
            s.tail_deps = tail_deps;
            s.loc.ram = true;
            s.block_idx = block_idx;
            s.token_end = token_end;
            s.closure_mask = required_mask;
        } else {
            self.snaps.insert(hash, candidate_check);
        }
        let payload = super::window::encode_snap_payload(hash, bytes as usize, required_mask);
        let outcome = self.write_now(RecordKey::snap(hash), bytes, &payload);
        match outcome {
            Ok(ReserveOutcome::Reserved { .. }) => {
                self.snap_closure_expected.insert(hash, closure_entries);
                self.counters.snapshots_admitted += 1;
                let _ = self.enforce_lineage_bound(lineage);
                (PutStatus::Durable, None)
            }
            Ok(ReserveOutcome::Duplicate { .. }) => {
                if let Some(old) = existing_old {
                    self.snaps.insert(hash, old);
                } else if self.snaps.get(&hash).and_then(|s| s.loc.disk).is_none() {
                    self.snaps.remove(&hash);
                }
                (PutStatus::Duplicate, None)
            }
            Ok(ReserveOutcome::Rejected(rej)) => {
                if let Some(old) = existing_old {
                    self.snaps.insert(hash, old);
                } else if self.snaps.get(&hash).and_then(|s| s.loc.disk).is_none() {
                    self.snaps.remove(&hash);
                }
                let _ = self.gc_orphans_now(DropReason::Explicit);
                (PutStatus::Rejected, Some(rej.as_str().to_string()))
            }
            Err(e) => {
                if let Some(old) = existing_old {
                    self.snaps.insert(hash, old);
                } else if self.snaps.get(&hash).and_then(|s| s.loc.disk).is_none() {
                    self.snaps.remove(&hash);
                }
                let _ = self.gc_orphans_now(DropReason::Explicit);
                (PutStatus::Rejected, Some(e.to_string()))
            }
        }
    }
}
