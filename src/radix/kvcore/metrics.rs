//! Telemetry and invariant checks derived from the single ledger.
//! No counters or byte gauges live outside the records/ledger.

use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
#[cfg(test)]
use anyhow::{bail, Result};
#[cfg(test)]
use std::collections::BTreeMap;
use std::collections::BTreeSet;

impl CacheStateMachine {
    #[cfg(test)]
    pub fn metrics(&mut self) -> CoreMetrics {
        let mut m = CoreMetrics::default();
        for node in self.tree.nodes() {
            if let Some(d) = node.loc.disk {
                m.used_bytes += d.bytes;
                m.page_bytes += d.bytes;
                m.page_count += 1;
                if d.phase == DiskPhase::Writing {
                    m.reserved_bytes += d.bytes;
                    m.pending_jobs += 1;
                }
            }
        }
        for s in self.snaps.values() {
            if let Some(d) = s.loc.disk {
                m.used_bytes += d.bytes;
                m.snap_bytes += d.bytes;
                m.snap_count += 1;
                if d.phase == DiskPhase::Writing {
                    m.reserved_bytes += d.bytes;
                    m.pending_jobs += 1;
                }
            }
        }
        for t in self.tails.values() {
            if let Some(d) = t.loc.disk {
                m.used_bytes += d.bytes;
                m.tail_bytes += d.bytes;
                m.tail_count += 1;
                if d.phase == DiskPhase::Writing {
                    m.reserved_bytes += d.bytes;
                    m.pending_jobs += 1;
                }
            }
        }
        m.free_bytes = self.free_space.free_bytes();
        m.evictions_by_reason = self.counters.evictions.clone();
        m.evictions_by_reason_kind = self.counters.evictions_by_kind.clone();
        m.rejects_by_reason = self.counters.rejects.clone();
        m.rejects_by_reason_kind = self.counters.rejects_by_kind.clone();
        m.restores_ok = self.counters.restores_ok;
        m.restores_truncated = self.counters.restores_truncated;
        m.restore_fallbacks = self.counters.restore_fallbacks;
        m.writes_committed = self.counters.writes_committed;
        m.write_failures = self.counters.write_failures;
        m.delete_retry_total = self.counters.delete_retries;
        m.snap_lineage_count = self.snaps.values().map(|s| s.lineage.clone()).collect::<BTreeSet<_>>().len() as u64;
        m.restore_truncated_by_reason = self.counters.restore_truncated_by_reason.clone();
        m.restore_fallback_by_reason = self.counters.restore_fallback_by_reason.clone();
        m.restore_eviction_miss_by_reason = self.counters.restore_eviction_miss_by_reason.clone();
        m.restore_structural_stop_by_reason = self.counters.restore_structural_stop_by_reason.clone();
        m.drop_ring = self.drop_ring.clone();
        let (closed, orphan) = self.closure_and_orphan_bytes();
        m.retained_closure_bytes = closed;
        m.orphan_bytes = orphan;
        m.max_snaps_per_lineage_seen = self
            .snaps
            .values()
            .fold(BTreeMap::<String, u64>::new(), |mut acc, s| {
                *acc.entry(s.lineage.clone()).or_default() += 1;
                acc
            })
            .values()
            .copied()
            .max()
            .unwrap_or(0);
        m
    }

    pub fn metrics_snapshot(&self) -> CoreMetrics {
        // Non-mutating variant for telemetry endpoints.
        let mut clone_free = CoreMetrics::default();
        for node in self.tree.nodes() {
            if let Some(d) = node.loc.disk {
                clone_free.used_bytes += d.bytes;
                clone_free.page_bytes += d.bytes;
                clone_free.page_count += 1;
                if d.phase == DiskPhase::Writing {
                    clone_free.reserved_bytes += d.bytes;
                    clone_free.pending_jobs += 1;
                }
            }
        }
        for s in self.snaps.values() {
            if let Some(d) = s.loc.disk {
                clone_free.used_bytes += d.bytes;
                clone_free.snap_bytes += d.bytes;
                clone_free.snap_count += 1;
                if d.phase == DiskPhase::Writing {
                    clone_free.reserved_bytes += d.bytes;
                    clone_free.pending_jobs += 1;
                }
            }
        }
        for t in self.tails.values() {
            if let Some(d) = t.loc.disk {
                clone_free.used_bytes += d.bytes;
                clone_free.tail_bytes += d.bytes;
                clone_free.tail_count += 1;
                if d.phase == DiskPhase::Writing {
                    clone_free.reserved_bytes += d.bytes;
                    clone_free.pending_jobs += 1;
                }
            }
        }
        clone_free.free_bytes = self.free_space.free_bytes();
        clone_free.evictions_by_reason = self.counters.evictions.clone();
        clone_free.evictions_by_reason_kind = self.counters.evictions_by_kind.clone();
        clone_free.rejects_by_reason = self.counters.rejects.clone();
        clone_free.rejects_by_reason_kind = self.counters.rejects_by_kind.clone();
        clone_free.restores_ok = self.counters.restores_ok;
        clone_free.restores_truncated = self.counters.restores_truncated;
        clone_free.restore_fallbacks = self.counters.restore_fallbacks;
        clone_free.writes_committed = self.counters.writes_committed;
        clone_free.write_failures = self.counters.write_failures;
        clone_free.delete_retry_total = self.counters.delete_retries;
        clone_free.snap_lineage_count = self.snaps.values().map(|s| s.lineage.clone()).collect::<BTreeSet<_>>().len() as u64;
        clone_free.restore_truncated_by_reason = self.counters.restore_truncated_by_reason.clone();
        clone_free.restore_fallback_by_reason = self.counters.restore_fallback_by_reason.clone();
        clone_free.restore_eviction_miss_by_reason = self.counters.restore_eviction_miss_by_reason.clone();
        clone_free.restore_structural_stop_by_reason = self.counters.restore_structural_stop_by_reason.clone();
        clone_free.drop_ring = self.drop_ring.clone();
        let (closed, orphan) = self.closure_and_orphan_bytes();
        clone_free.retained_closure_bytes = closed;
        clone_free.orphan_bytes = orphan;
        clone_free
    }

    pub(crate) fn needed_closure_pages_tails(
        &self,
        removed: &BTreeSet<RecordKey>,
    ) -> (BTreeSet<BlockKey>, BTreeSet<BlockKey>) {
        let mut pages = BTreeSet::new();
        let mut tails = BTreeSet::new();
        for s in self.snaps.values() {
            if removed.contains(&RecordKey::snap(s.key)) {
                continue;
            }
            if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                for p in chain {
                    pages.insert(p);
                }
            } else {
                pages.insert(s.anchor_page);
            }
            for t in &s.tail_deps {
                tails.insert(*t);
            }
        }
        for node in self.tree.nodes() {
            if (node.pins > 0 || node.lease > 0) && !removed.contains(&RecordKey::page(node.key)) {
                pages.insert(node.key);
            }
        }
        for s in self.snaps.values() {
            if (s.pins > 0 || s.lease > 0) && !removed.contains(&RecordKey::snap(s.key)) {
                if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                    pages.extend(chain);
                }
            }
        }
        for t in self.tails.values() {
            if (t.pins > 0 || t.lease > 0) && !removed.contains(&RecordKey::new(t.kind, t.key)) {
                tails.insert(t.key);
            }
        }
        for lease in self.leases.values() {
            for k in &lease.keys {
                if removed.contains(k) {
                    continue;
                }
                if k.kind == RecordKind::Page {
                    pages.insert(k.hash);
                } else if k.kind.is_tail() {
                    tails.insert(k.hash);
                }
            }
        }
        (pages, tails)
    }

    fn closure_and_orphan_bytes(&self) -> (u64, u64) {
        let empty = BTreeSet::new();
        let (pages, tails) = self.needed_closure_pages_tails(&empty);
        let mut closed = 0u64;
        for node in self.tree.nodes() {
            if pages.contains(&node.key) {
                if let Some(d) = node.loc.disk {
                    closed += d.bytes;
                }
            }
        }
        for s in self.snaps.values() {
            if let Some(d) = s.loc.disk {
                closed += d.bytes;
            }
        }
        for t in self.tails.values() {
            if tails.contains(&t.key) {
                if let Some(d) = t.loc.disk {
                    closed += d.bytes;
                }
            }
        }
        // Orphan = disk bytes outside snapshot/pin/lease closure (orphan
        // snapshots/tails included). Assets protected only for an in-flight
        // incoming write are not part of this steady-state query; callers
        // check orphan after operations complete.
        let mut orphan = 0u64;
        for node in self.tree.nodes() {
            if !pages.contains(&node.key) {
                if let Some(d) = node.loc.disk {
                    orphan += d.bytes;
                }
            }
        }
        for t in self.tails.values() {
            if !tails.contains(&t.key) {
                if let Some(d) = t.loc.disk {
                    orphan += d.bytes;
                }
            }
        }
        (closed, orphan)
    }

    /// Validate all state-machine invariants; returns Err with detail on the
    /// first violation.
    #[cfg(test)]
    pub fn check_invariants(&self) -> Result<()> {
        let used = self.used_bytes();
        if used > self.cfg.cap_bytes {
            bail!("used_bytes {used} exceeds cap {}", self.cfg.cap_bytes);
        }
        let (db_used, db_reserved) = self.db.totals()?;
        if db_used != used {
            bail!("DB totals used {db_used} != ledger {used}");
        }
        if db_reserved != self.reserved_bytes() {
            bail!("DB reserved {db_reserved} != ledger {}", self.reserved_bytes());
        }
        // Snapshot closure readable + durable closure for durable snapshots.
        for s in self.snaps.values() {
            let chain = self
                .tree
                .chain_of(s.anchor_page)
                .ok_or_else(|| anyhow::anyhow!("snapshot {:?} chain invalid/missing anchor", s.key))?;
            if !self.snap_has_source(s.key) {
                bail!("snapshot {:?} has no readable source", s.key);
            }
            for p in &chain {
                if !self.page_has_source(*p) {
                    bail!("snapshot {:?} dangling ancestor page {:?}", s.key, p);
                }
            }
            for t in &s.tail_deps {
                if !self.tail_has_source(*t) {
                    bail!("snapshot {:?} dangling tail dep {:?}", s.key, t);
                }
            }
            if s.loc.has_durable_disk() {
                for p in &chain {
                    let durable = self
                        .tree
                        .node(*p)
                        .and_then(|n| n.loc.disk)
                        .is_some_and(|d| d.is_durable());
                    if !durable {
                        bail!("durable snapshot {:?} has non-durable ancestor {:?}", s.key, p);
                    }
                }
            }
        }
        // No orphan durable page/tail outside snapshot closure, pins/leases.
        let mut needed_pages = BTreeSet::new();
        let mut needed_tails = BTreeSet::new();
        for s in self.snaps.values() {
            if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                needed_pages.extend(chain);
            }
            needed_tails.extend(s.tail_deps.iter().copied());
        }
        for node in self.tree.nodes() {
            if node.pins > 0 || node.lease > 0 {
                needed_pages.insert(node.key);
            }
        }
        for t in self.tails.values() {
            if t.pins > 0 || t.lease > 0 {
                needed_tails.insert(t.key);
            }
        }
        for lease in self.leases.values() {
            for k in &lease.keys {
                if k.kind == RecordKind::Page {
                    needed_pages.insert(k.hash);
                } else if k.kind.is_tail() {
                    needed_tails.insert(k.hash);
                }
            }
        }
        for node in self.tree.nodes() {
            if node.loc.disk.is_some() && !needed_pages.contains(&node.key) {
                bail!("orphan durable page {:?}", node.key);
            }
        }
        for t in self.tails.values() {
            if t.loc.disk.is_some() && !needed_tails.contains(&t.key) {
                bail!("orphan durable tail block {:?}", t.key);
            }
        }
        // Per-lineage snapshot bound (excluding mandatory pinned snapshots).
        let mut per_line: BTreeMap<&str, usize> = BTreeMap::new();
        for s in self.snaps.values() {
            if s.pins == 0 && s.lease == 0 {
                *per_line.entry(s.lineage.as_str()).or_default() += 1;
            }
        }
        for (lin, n) in per_line {
            if n > self.cfg.max_snaps_per_lineage {
                bail!(
                    "lineage {lin} has {n} retained snapshots > {}",
                    self.cfg.max_snaps_per_lineage
                );
            }
        }
        Ok(())
    }

}
