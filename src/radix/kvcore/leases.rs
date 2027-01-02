//! Restore leases and atomic snapshot/asset invalidation.
//!
//! Leases pin the snapshot and every closure page/tail record across tiers
//! independently of recency/LRU; invalidation deletes DB rows + writes graves
//! in one transaction before unlinking files.

use super::files::{read_verified, BlobReadError};
use super::keys::BlockKey;
use super::machine::{CacheStateMachine, Lease};
use super::records::*;
use anyhow::Result;

#[derive(Debug)]
pub(crate) enum VerifyFailure {
    Transient(RecordKey, String),
    Corrupt(RecordKey, BlobReadError),
    Invalid(RecordKey, RestoreFailure, Option<DropReason>, String),
}

impl CacheStateMachine {
    /// Lease a snapshot and its full dependency closure across all tiers.
    /// Returns `None` when the snapshot does not exist or closure is invalid.
    pub fn lease_snapshot(&mut self, snap_key: BlockKey) -> Result<Option<u64>> {
        self.ensure_writable()?;
        let Some(snap) = self.snaps.get(&snap_key).cloned() else {
            return Ok(None);
        };
        if let Some(issue) = self.check_snap_closure(&snap, false) {
            let _ = issue;
            return Ok(None);
        }
        let chain = self
            .tree
            .chain_of(snap.anchor_page)
            .ok_or_else(|| anyhow::anyhow!("validated closure chain disappeared"))?;
        let mut keys: Vec<RecordKey> = Vec::with_capacity(chain.len() + 1 + snap.tail_deps.len());
        keys.push(RecordKey::snap(snap.key));
        for p in &chain {
            keys.push(RecordKey::page(*p));
        }
        for t in &snap.tail_deps {
            let kind = self
                .tails
                .get(t)
                .map_or(RecordKind::SwaTail, |r| r.kind);
            keys.push(RecordKey::new(kind, *t));
        }
        let id = self.next_lease_id;
        self.next_lease_id += 1;
        if let Some(s) = self.snaps.get_mut(&snap_key) {
            s.lease = s.lease.saturating_add(1);
        }
        for k in &keys {
            match k.kind {
                RecordKind::Page => {
                    if let Some(n) = self.tree.node_mut(k.hash) {
                        n.lease = n.lease.saturating_add(1);
                        let c = n.comp_mut(super::components::ComponentKind::Full);
                        let _ = c;
                    }
                }
                RecordKind::Snap => {
                    if k.hash != snap_key {
                        if let Some(s) = self.snaps.get_mut(&k.hash) {
                            s.lease = s.lease.saturating_add(1);
                        }
                    }
                }
                _ => {
                    if let Some(t) = self.tails.get_mut(&k.hash) {
                        t.lease = t.lease.saturating_add(1);
                    }
                }
            }
        }
        self.leases.insert(id, Lease {
            id,
            snap: snap_key,
            keys,
        });
        self.bump_version();
        Ok(Some(id))
    }

    pub fn release_lease(&mut self, id: u64) -> bool {
        let Some(lease) = self.leases.remove(&id) else {
            return false;
        };
        if let Some(s) = self.snaps.get_mut(&lease.snap) {
            s.lease = s.lease.saturating_sub(1);
        }
        for k in &lease.keys {
            match k.kind {
                RecordKind::Page => {
                    if let Some(n) = self.tree.node_mut(k.hash) {
                        n.lease = n.lease.saturating_sub(1);
                    }
                }
                RecordKind::Snap => {
                    if k.hash != lease.snap {
                        if let Some(s) = self.snaps.get_mut(&k.hash) {
                            s.lease = s.lease.saturating_sub(1);
                        }
                    }
                }
                _ => {
                    if let Some(t) = self.tails.get_mut(&k.hash) {
                        t.lease = t.lease.saturating_sub(1);
                    }
                }
            }
        }
        self.bump_version();
        true
    }

    pub(crate) fn verify_lease_assets(&self, lease: &Lease) -> Result<(), VerifyFailure> {
        for key in &lease.keys {
            let (path_kind, disk, has_fast_source) = match key.kind {
                RecordKind::Page => match self.tree.node(key.hash) {
                    None => {
                        return Err(VerifyFailure::Invalid(
                            *key,
                            RestoreFailure::InvalidClosure,
                            None,
                            "page node missing during restore".into(),
                        ))
                    }
                    Some(n) => (
                        RecordKind::Page,
                        n.loc.disk,
                        n.loc.gpu.is_some() || n.loc.ram,
                    ),
                },
                RecordKind::Snap => match self.snaps.get(&key.hash) {
                    None => {
                        return Err(VerifyFailure::Invalid(
                            *key,
                            RestoreFailure::InvalidClosure,
                            None,
                            "snapshot missing during restore".into(),
                        ))
                    }
                    Some(s) => (
                        RecordKind::Snap,
                        s.loc.disk,
                        s.loc.gpu.is_some() || s.loc.ram,
                    ),
                },
                _ => match self.tails.get(&key.hash) {
                    None => {
                        return Err(VerifyFailure::Invalid(
                            *key,
                            RestoreFailure::InvalidClosure,
                            None,
                            "tail block missing during restore".into(),
                        ))
                    }
                    Some(t) => (
                        t.kind,
                        t.loc.disk,
                        t.loc.gpu.is_some() || t.loc.ram,
                    ),
                },
            };
            if has_fast_source {
                continue;
            }
            match disk {
                Some(d) if d.phase == DiskPhase::Durable => {
                    let path = self.payload_path(path_kind, key.hash);
                    match read_verified(self.io.as_ref(), &path, d.bytes, d.crc32) {
                        Ok(_) => {}
                        Err(BlobReadError::Missing) => {
                            return Err(VerifyFailure::Corrupt(*key, BlobReadError::Missing))
                        }
                        Err(e @ BlobReadError::Corrupt(_)) => {
                            return Err(VerifyFailure::Corrupt(*key, e))
                        }
                        Err(BlobReadError::Transient(msg)) => {
                            return Err(VerifyFailure::Transient(*key, msg))
                        }
                    }
                }
                Some(d) if d.phase == DiskPhase::Writing => {
                    return Err(VerifyFailure::Invalid(
                        *key,
                        RestoreFailure::InFlight,
                        None,
                        "planned asset still writing".into(),
                    ));
                }
                _ => {
                    return Err(VerifyFailure::Invalid(
                        *key,
                        RestoreFailure::InvalidClosure,
                        None,
                        "planned asset has no readable source".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Delete records' disk rows + write graves in one SQLite transaction,
    /// then mutate in-memory and best-effort unlink files.
    pub(crate) fn remove_records_atomically(
        &mut self,
        victims: &[(RecordKey, DropReason)],
    ) -> Result<()> {
        self.apply_victims_commit(victims, Vec::new(), &[], Vec::new(), Vec::new())
    }

    /// Invalidate a snapshot (delete its disk row if present, remove record)
    /// and GC unreachable pages/tails. Must never be called under a lease on
    /// that snapshot; callers release the lease first.
    pub(crate) fn invalidate_snapshot(
        &mut self,
        snap_key: BlockKey,
        reason: DropReason,
    ) -> Result<()> {
        if self.snaps.get(&snap_key).and_then(|s| s.loc.disk).is_some() {
            self.apply_victims_commit(
                &[(RecordKey::snap(snap_key), reason)],
                Vec::new(),
                &[],
                Vec::new(),
                Vec::new(),
            )?;
        } else if let Some(s) = self.snaps.get_mut(&snap_key) {
            s.drop = Some(reason);
            self.snaps.remove(&snap_key);
            self.counters.bump_eviction_kind(reason, RecordKind::Snap);
        }
        self.gc_orphans_now(reason)?;
        Ok(())
    }
}
