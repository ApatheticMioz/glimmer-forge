//! Persistent disk-KV namespace index.
//!
//! A compact, versioned, checksummed snapshot of the namespace is written
//! atomically at startup, and every add/remove/touch mutation afterwards is
//! appended to a checksummed journal. A warm restart loads the snapshot,
//! replays the journal, validates each indexed file against its stored size
//! and on-disk mtime (re-probing only changed files), and compacts. Any
//! version or fingerprint mismatch, checksum failure, or truncated snapshot
//! falls back to the full single-read header scan. A partial journal tail
//! (crash mid-append) is discarded while the valid prefix is replayed.
use super::disk_index_format::{
    decode_snapshot, encode_journal_header, encode_journal_record, replay_journal_file,
    LoadedSnapshot,
};
use super::disk_tier::{fingerprint_hex, DiscoveredBlock};
use super::namespace_lock::NamespaceLock;
use rustc_hash::FxHashMap;
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub(crate) use super::disk_index_format::IndexEntry;
pub(super) use super::disk_index_format::{page_path, snap_path};
pub(super) use super::disk_index_format::{
    INDEX_JOURNAL_NAME, INDEX_SNAPSHOT_NAME, JOURNAL_HEADER_LEN, OP_REMOVE, OP_TOUCH, OP_UPSERT,
};
#[cfg(test)]
pub(super) use super::disk_index_format::JOURNAL_RECORD_LEN;

#[path = "disk_index_scan.rs"]
mod disk_index_scan;
use disk_index_scan::{can_persist_index, reconcile_warm_index, scan_namespace};
#[cfg(test)]
use disk_index_scan::{
    parse_record_name, TEST_FAIL_READ_DIR, TEST_FAIL_REMOVE, TEST_SCAN_RECORD_OPENS,
};

pub(super) const JOURNAL_COMPACT_RECORDS: u64 = 2048;
/// Must stay below `JOURNAL_HEADER_LEN + JOURNAL_COMPACT_RECORDS *
/// JOURNAL_RECORD_LEN` so the byte threshold is reachable independently.
pub(super) const JOURNAL_COMPACT_BYTES: u64 = 128 * 1024;

pub(crate) struct DiskIndex {
    pub entries: FxHashMap<(bool, u64), IndexEntry>,
    pub next_seq: u64,
    journal: Option<File>,
    fingerprint: u128,
    ns_dir: Option<PathBuf>,
    files: u64,
    journal_records: u64,
    journal_bytes: u64,
    persistence_errors: u64,
    last_persistence_error: Option<String>,
    journal_degraded: bool,
    journal_recovery_pending: bool,
    namespace_lock: Option<NamespaceLock>,
    startup_ready: bool,
}

impl DiskIndex {
    pub fn new(fingerprint: u128) -> Self {
        Self {
            entries: FxHashMap::default(),
            next_seq: 1,
            journal: None,
            fingerprint,
            ns_dir: None,
            files: 0,
            journal_records: 0,
            journal_bytes: JOURNAL_HEADER_LEN as u64,
            persistence_errors: 0,
            last_persistence_error: None,
            journal_degraded: false,
            journal_recovery_pending: false,
            namespace_lock: None,
            startup_ready: true,
        }
    }
    /// In-memory insert only (cold scan, replay, or rollback after a failed
    /// unlink). Journaled mutations go through `upsert_persisted` /
    /// `remove_persisted` / `note_removed` / `touch`.
    pub fn insert(&mut self, entry: IndexEntry) {
        self.entries.insert((entry.is_snap, entry.hash), entry);
    }
    pub fn take_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq += 1;
        seq
    }
    pub(super) fn startup_ready(&self) -> bool {
        self.startup_ready
    }
    pub(super) fn persistence_errors(&self) -> u64 {
        self.persistence_errors
    }
    #[cfg(test)]
    pub(super) fn last_persistence_error(&self) -> Option<&str> {
        self.last_persistence_error.as_deref()
    }
    pub(super) fn journal_degraded(&self) -> bool {
        self.journal_degraded
    }
    fn record_persistence_error(&mut self, op: &str, error: &io::Error) {
        self.persistence_errors += 1;
        self.journal_degraded = true;
        let namespace = self
            .ns_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        tracing::error!(
            namespace = %namespace,
            op,
            error = %error,
            persistence_errors = self.persistence_errors,
            journal_degraded = self.journal_degraded,
            "disk KV index journal persistence failed"
        );
        self.last_persistence_error = Some(format!("{op}: {error}"));
    }
    #[allow(clippy::too_many_arguments)]
    fn append(
        &mut self,
        op: u8,
        is_snap: bool,
        hash: u64,
        parent_hash: u64,
        block_idx: u32,
        block_len: u16,
        len: u64,
        mtime: SystemTime,
        file_mtime: SystemTime,
        insert_seq: u64,
    ) {
        let record = encode_journal_record(
            op,
            is_snap,
            hash,
            parent_hash,
            block_idx,
            block_len,
            len,
            mtime,
            file_mtime,
            insert_seq,
        );
        if self.journal.is_none() {
            if !self.journal_recovery_pending {
                return;
            }
            if !self.recover_journal() {
                return;
            }
        }
        let write_result = match self.journal.as_mut() {
            Some(file) => file.write_all(&record),
            None => return,
        };
        if let Err(e) = write_result {
            self.record_persistence_error("append", &e);
            return;
        }
        self.journal_degraded = false;
        self.journal_records += 1;
        self.journal_bytes += record.len() as u64;
        self.maybe_compact();
    }
    pub fn upsert_persisted(&mut self, entry: IndexEntry) {
        let (
            is_snap,
            hash,
            parent_hash,
            block_idx,
            block_len,
            len,
            mtime,
            file_mtime,
            insert_seq,
        ) = (
            entry.is_snap,
            entry.hash,
            entry.parent_hash,
            entry.block_idx,
            entry.block_len,
            entry.len,
            entry.mtime,
            entry.file_mtime,
            entry.insert_seq,
        );
        self.insert(entry);
        self.append(
            OP_UPSERT,
            is_snap,
            hash,
            parent_hash,
            block_idx,
            block_len,
            len,
            mtime,
            file_mtime,
            insert_seq,
        );
    }
    pub fn remove_persisted(&mut self, is_snap: bool, hash: u64) -> Option<IndexEntry> {
        let entry = self.entries.remove(&(is_snap, hash));
        if entry.is_some() {
            self.note_removed(is_snap, hash);
        }
        entry
    }
    pub fn note_removed(&mut self, is_snap: bool, hash: u64) {
        self.append(
            OP_REMOVE,
            is_snap,
            hash,
            0,
            0,
            0,
            0,
            UNIX_EPOCH,
            UNIX_EPOCH,
            0,
        );
    }
    /// LRU touch on a disk hit: refresh the in-memory `mtime` and journal it
    /// (the KV record file itself is untouched) so a hot record keeps its
    /// position across a restart.
    pub fn touch(&mut self, is_snap: bool, hash: u64) {
        if !self.entries.contains_key(&(is_snap, hash)) {
            return;
        }
        let mtime = SystemTime::now();
        if let Some(entry) = self.entries.get_mut(&(is_snap, hash)) {
            entry.mtime = mtime;
        }
        self.append(
            OP_TOUCH,
            is_snap,
            hash,
            0,
            0,
            0,
            0,
            mtime,
            UNIX_EPOCH,
            0,
        );
    }
    /// Re-establish a lost journal after a failed compaction/header reset.
    /// A fresh snapshot is written first so mutations made while degraded are
    /// not lost, then the journal header is reset and reopened for append.
    fn recover_journal(&mut self) -> bool {
        let Some(ns_dir) = self.ns_dir.clone() else {
            return false;
        };
        if let Err(e) = persist_snapshot_internal(
            &ns_dir,
            &self.entries,
            self.next_seq,
            self.fingerprint,
            self.files,
        ) {
            self.record_persistence_error("journal recovery snapshot", &e);
            return false;
        }
        if let Err(e) = persist_journal_header(&ns_dir, self.fingerprint) {
            self.record_persistence_error("journal recovery header reset", &e);
            return false;
        }
        match open_journal_append(&ns_dir) {
            Ok(file) => {
                self.journal = Some(file);
                self.journal_records = 0;
                self.journal_bytes = JOURNAL_HEADER_LEN as u64;
                self.journal_degraded = false;
                self.journal_recovery_pending = false;
                tracing::info!(
                    namespace = %ns_dir.display(),
                    entries = self.entries.len(),
                    "recovered disk KV index journal and snapshot"
                );
                true
            }
            Err(e) => {
                self.record_persistence_error("reopening recovered journal", &e);
                false
            }
        }
    }
    fn maybe_compact(&mut self) {
        if self.journal_records < JOURNAL_COMPACT_RECORDS
            && self.journal_bytes < JOURNAL_COMPACT_BYTES
        {
            return;
        }
        let Some(ns_dir) = self.ns_dir.clone() else {
            return;
        };
        let snapshot_result = persist_snapshot_internal(
            &ns_dir,
            &self.entries,
            self.next_seq,
            self.fingerprint,
            self.files,
        );
        if let Err(e) = snapshot_result {
            self.record_persistence_error("compaction snapshot", &e);
            return;
        }
        // Close the current journal handle before replacing it; Windows cannot
        // rename over an open file handle reliably.
        self.journal = None;
        match persist_journal_header(&ns_dir, self.fingerprint) {
            Ok(()) => match open_journal_append(&ns_dir) {
                Ok(file) => {
                    self.journal = Some(file);
                    self.journal_records = 0;
                    self.journal_bytes = JOURNAL_HEADER_LEN as u64;
                    self.journal_degraded = false;
                    self.journal_recovery_pending = false;
                    tracing::info!(
                        namespace = %ns_dir.display(),
                        entries = self.entries.len(),
                        files = self.files,
                        "compacted disk KV index journal"
                    );
                }
                Err(e) => {
                    self.journal = None;
                    self.journal_recovery_pending = true;
                    self.record_persistence_error("reopening compacted journal", &e);
                }
            },
            Err(e) => {
                self.journal = None;
                self.journal_recovery_pending = true;
                self.record_persistence_error("resetting compacted journal", &e);
            }
        }
    }
}

fn load_snapshot_file(ns_dir: &Path, fingerprint: u128) -> Result<Option<LoadedSnapshot>, String> {
    let path = ns_dir.join(INDEX_SNAPSHOT_NAME);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("reading snapshot: {e}")),
    };
    decode_snapshot(&bytes, ns_dir, fingerprint).map(Some)
}

fn persist_snapshot_internal(
    ns_dir: &Path,
    entries: &FxHashMap<(bool, u64), IndexEntry>,
    next_seq: u64,
    fingerprint: u128,
    files: u64,
) -> io::Result<()> {
    let bytes = super::disk_index_format::encode_snapshot(
        entries,
        next_seq,
        fingerprint,
        files,
    );
    let tmp = tempfile::Builder::new().prefix(".tmp-").tempfile_in(ns_dir)?;
    tmp.as_file().write_all(&bytes)?;
    tmp.as_file().flush()?;
    tmp.persist(ns_dir.join(INDEX_SNAPSHOT_NAME))
        .map_err(io::Error::other)?;
    Ok(())
}

fn persist_snapshot(ns_dir: &Path, index: &DiskIndex, files: u64) -> io::Result<()> {
    persist_snapshot_internal(
        ns_dir,
        &index.entries,
        index.next_seq,
        index.fingerprint,
        files,
    )
}

fn persist_journal_header(ns_dir: &Path, fingerprint: u128) -> io::Result<()> {
    let header = encode_journal_header(fingerprint);
    let tmp = tempfile::Builder::new().prefix(".tmp-").tempfile_in(ns_dir)?;
    tmp.as_file().write_all(&header)?;
    tmp.as_file().flush()?;
    tmp.persist(ns_dir.join(INDEX_JOURNAL_NAME))
        .map_err(io::Error::other)?;
    Ok(())
}

fn open_journal_append(ns_dir: &Path) -> io::Result<File> {
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(ns_dir.join(INDEX_JOURNAL_NAME))?;
    file.seek(SeekFrom::End(0))?;
    Ok(file)
}

fn blocks_from_index(index: &DiskIndex) -> (Vec<DiscoveredBlock>, Vec<u64>) {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    for entry in index.entries.values() {
        if entry.is_snap {
            snaps.push(entry.hash);
        } else {
            blocks.push(DiscoveredBlock {
                hash: entry.hash,
                parent_hash: entry.parent_hash,
                block_idx: entry.block_idx,
                block_len: entry.block_len,
            });
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
    (blocks, snaps)
}


#[allow(dead_code)] // surfaced through startup logs and inspected by disk_index tests
pub(super) struct NamespaceOpen {
    pub blocks: Vec<DiscoveredBlock>,
    pub snaps: Vec<u64>,
    pub used: u64,
    pub index: DiskIndex,
    pub source: &'static str,
    pub ready: bool,
    pub files: u64,
    pub accepted: u64,
    pub errors: u64,
    pub purged: u64,
    pub elapsed_ms: u64,
    pub fallback_reason: Option<String>,
}

pub(super) fn open_namespace_index_detailed(
    ns_dir: &Path,
    fingerprint: u128,
) -> Result<NamespaceOpen, String> {
    let started = Instant::now();
    tracing::info!(
        namespace = %ns_dir.display(),
        fingerprint = %fingerprint_hex(fingerprint),
        "opening disk KV namespace"
    );
    let namespace_lock = NamespaceLock::acquire(ns_dir)?;
    let mut source = "scan";
    let mut journal_records = 0u64;
    let mut fallback_reason: Option<String> = None;
    let mut files = 0u64;
    let mut purged = 0u64;
    let mut errors = 0u64;
    let mut dir_ok = true;
    let loaded = match load_snapshot_file(ns_dir, fingerprint) {
        Ok(Some(mut snapshot)) => {
            files = snapshot.files;
            match replay_journal_file(ns_dir, fingerprint, &mut snapshot) {
                Ok(records) => {
                    journal_records = records;
                    source = "index";
                    Some(snapshot)
                }
                Err(reason) => {
                    fallback_reason = Some(format!("journal: {reason}"));
                    None
                }
            }
        }
        Ok(None) => None,
        Err(reason) => {
            fallback_reason = Some(format!("snapshot: {reason}"));
            None
        }
    };
    let warm = if let Some(snapshot) = loaded {
        let mut index = DiskIndex::new(fingerprint);
        index.entries = snapshot.entries;
        index.next_seq = snapshot.next_seq;
        let snapshot_entries = index.entries.len() as u64;
        match reconcile_warm_index(ns_dir, &mut index) {
            Ok(stats) => {
                source = "index";
                files = stats.checked;
                purged = stats.purged;
                errors = stats.errors;
                let used: u64 = index.entries.values().map(|e| e.len).sum();
                let accepted = index.entries.len() as u64;
                if stats.missing > 0
                    || stats.size_mismatch > 0
                    || stats.rejected > 0
                    || stats.errors > 0
                {
                    tracing::warn!(
                        namespace = %ns_dir.display(),
                        missing = stats.missing,
                        changed = stats.size_mismatch,
                        reindexed = stats.reindexed,
                        rejected = stats.rejected,
                        errors = stats.errors,
                        kept = index.entries.len(),
                        "disk KV index reconciled with changed or invalid entries"
                    );
                }
                let (blocks, snaps) = blocks_from_index(&index);
                tracing::info!(
                    namespace = %ns_dir.display(),
                    source,
                    files,
                    snapshot_entries,
                    accepted,
                    reindexed = stats.reindexed,
                    rejected = stats.rejected,
                    dropped_missing = stats.missing,
                    dropped_size_mismatch = stats.size_mismatch,
                    extra_accepted = stats.extra_accepted,
                    purged = stats.purged,
                    errors = stats.errors,
                    indexed_bytes = used,
                    journal_records,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "disk KV namespace index loaded"
                );
                Some((index, blocks, snaps, used, accepted))
            }
            Err(reason) => {
                fallback_reason = Some(format!("reconcile: {reason}"));
                None
            }
        }
    } else {
        None
    };
    let (mut index, blocks, snaps, used, accepted) = match warm {
        Some(warm) => warm,
        None => {
            source = "scan";
            if let Some(reason) = fallback_reason.as_deref() {
                tracing::warn!(
                    namespace = %ns_dir.display(),
                    reason,
                    "disk KV index rejected; falling back to full header scan"
                );
            }
            let scanned = scan_namespace(ns_dir, fingerprint);
            files = scanned.checked;
            purged = scanned.purged;
            errors = scanned.errors;
            dir_ok = scanned.dir_ok;
            (
                scanned.index,
                scanned.blocks,
                scanned.snaps,
                scanned.used,
                scanned.accepted,
            )
        }
    };
    index.ns_dir = Some(ns_dir.to_path_buf());
    index.files = files;
    let persist_allowed = can_persist_index(dir_ok, accepted, errors);
    let mut ready = true;
    if persist_allowed {
        match persist_snapshot(ns_dir, &index, files) {
            Err(e) => {
                index.journal_recovery_pending = true;
                index.record_persistence_error("initial snapshot", &e);
                ready = false;
            }
            Ok(()) => match persist_journal_header(ns_dir, fingerprint) {
                Err(e) => {
                    index.journal_recovery_pending = true;
                    index.record_persistence_error("initial journal reset", &e);
                    ready = false;
                }
                Ok(()) => match open_journal_append(ns_dir) {
                    Ok(file) => index.journal = Some(file),
                    Err(e) => {
                        index.journal_recovery_pending = true;
                        index.record_persistence_error("initial journal open", &e);
                        ready = false;
                    }
                },
            },
        }
    } else {
        tracing::warn!(
            namespace = %ns_dir.display(),
            source,
            checked = files,
            accepted,
            errors,
            dir_ok,
            "disk KV namespace scan incomplete; preserving existing index snapshot and journal"
        );
        ready = false;
    }
    index.journal_records = 0;
    index.journal_bytes = JOURNAL_HEADER_LEN as u64;
    index.namespace_lock = Some(namespace_lock);
    index.startup_ready = ready;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    tracing::info!(
        namespace = %ns_dir.display(),
        source,
        files,
        accepted,
        blocks = blocks.len(),
        snaps = snaps.len(),
        indexed_bytes = used,
        purged,
        errors,
        journal_records,
        fallback_reason = fallback_reason.as_deref().unwrap_or(""),
        elapsed_ms,
        ready,
        "disk KV namespace startup summary"
    );
    Ok(NamespaceOpen {
        blocks,
        snaps,
        used,
        index,
        source,
        ready,
        files,
        accepted,
        errors,
        purged,
        elapsed_ms,
        fallback_reason,
    })
}

/// Load the persistent namespace index or fall back to a full header scan,
/// then persist a fresh snapshot and empty journal for the next warm start.
pub(super) fn open_namespace_index(
    ns_dir: &Path,
    fingerprint: u128,
) -> Result<(Vec<DiscoveredBlock>, Vec<u64>, u64, DiskIndex), String> {
    let opened = open_namespace_index_detailed(ns_dir, fingerprint)?;
    Ok((opened.blocks, opened.snaps, opened.used, opened.index))
}

#[cfg(test)]
#[path = "disk_index_tests.rs"]
mod tests;
#[cfg(test)]
#[path = "disk_index_warm_tests.rs"]
mod warm_tests;
