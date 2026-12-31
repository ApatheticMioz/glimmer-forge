//! Disk-tier reads: `DiskRead` and the `DiskKvTier` read entry points.
//!
//! `Hit` carries an `Arc<[u8]>` directly. Both producers already own an
//! `Arc` — the in-flight map stores `Arc<[u8]>` and `read_record`
//! returns one — so a hit costs one `Arc` clone, never a `to_vec()`.
//! Batched restores read through the `*_no_touch` variants and flush
//! LRU touches once via `touch_many` (one index-lock acquisition).

use super::super::disk_index::{page_path, snap_path};
use super::{lock_index, lock_map, read_record, DiskKvTier, DiskRecordKind, ReadError, ReadOutcome};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Outcome of a disk-tier read: a hit, a definite miss, or a transient
/// lock / permission failure that must never be treated as corruption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskRead {
    Hit(Arc<[u8]>),
    Miss,
    Transient,
}

impl DiskKvTier {
    fn read_with_ex(&self, is_snap: bool, hash: u64, expected_len: usize) -> DiskRead {
        self.read_with_ex_touch(is_snap, hash, expected_len, true)
    }

    fn read_with_ex_touch(&self, is_snap: bool, hash: u64, expected_len: usize, touch: bool) -> DiskRead {
        let map = if is_snap { &self.in_flight_snaps } else { &self.in_flight_pages };
        if let Some((_, payload)) = lock_map(map).get(&hash).cloned() {
            return if payload.len() == expected_len {
                self.restores.fetch_add(1, Ordering::SeqCst);
                DiskRead::Hit(payload)
            } else {
                DiskRead::Miss
            };
        }
        if !self.is_ready() {
            return DiskRead::Transient;
        }
        let (path, kind) = if is_snap {
            (snap_path(&self.namespace_dir, hash), DiskRecordKind::SwaSnap)
        } else {
            (page_path(&self.namespace_dir, hash), DiskRecordKind::Page)
        };
        match read_record(&path, hash, expected_len, kind) {
            ReadOutcome::Found(payload) => {
                if touch {
                    lock_index(&self.index).touch(is_snap, hash);
                }
                self.restores.fetch_add(1, Ordering::SeqCst);
                DiskRead::Hit(payload)
            }
            ReadOutcome::Missing => DiskRead::Miss,
            ReadOutcome::Err(ReadError::Transient) => DiskRead::Transient,
            ReadOutcome::Err(ReadError::Corrupt) => {
                self.errors.fetch_add(1, Ordering::SeqCst);
                self.quarantine_corrupt(&path, is_snap, hash, expected_len);
                DiskRead::Miss
            }
        }
    }

    pub fn read_page_ex(&self, hash: u64, expected_len: usize) -> DiskRead {
        self.read_with_ex(false, hash, expected_len)
    }
    pub fn read_snap_ex(&self, hash: u64, expected_len: usize) -> DiskRead {
        self.read_with_ex(true, hash, expected_len)
    }
    /// No-touch variants for batched restores: the caller records each
    /// hit and flushes them once with `touch_many`.
    pub(in crate::radix) fn read_page_ex_no_touch(&self, hash: u64, expected_len: usize) -> DiskRead {
        self.read_with_ex_touch(false, hash, expected_len, false)
    }
    pub(in crate::radix) fn read_snap_ex_no_touch(&self, hash: u64, expected_len: usize) -> DiskRead {
        self.read_with_ex_touch(true, hash, expected_len, false)
    }
    #[cfg(test)]
    pub fn read_page(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        match self.read_page_ex(hash, expected_len) {
            DiskRead::Hit(bytes) => Some(bytes),
            _ => None,
        }
    }
    #[cfg(test)]
    pub fn read_snap(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        match self.read_snap_ex(hash, expected_len) {
            DiskRead::Hit(bytes) => Some(bytes),
            _ => None,
        }
    }
    /// Flush batched LRU touches under one index-lock acquisition.
    /// `hits` is `(is_snap, hash)` in read order; duplicates are
    /// harmless (idempotent mtime refresh).
    pub fn touch_many(&self, hits: &[(bool, u64)]) {
        if hits.is_empty() {
            return;
        }
        lock_index(&self.index).touch_many(hits);
    }
}
