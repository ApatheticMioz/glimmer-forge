//! Namespace directory reconciliation and cold header scan for the
//! persistent disk-KV namespace index.
use super::super::disk_index_format::IndexEntry;
use super::super::disk_tier::{
    parse_header, read_at_exact, DiscoveredBlock, DiskRecordKind, RecordHeader, FGKV_MAGIC,
    HEADER_LEN, KV_DISK_FORMAT_VERSION,
};
use super::DiskIndex;
use rustc_hash::FxHashSet;
use std::fs::{self, File};
use std::io;
use std::path::Path;
use std::time::{Instant, UNIX_EPOCH};

#[cfg(test)]
thread_local! {
    pub(super) static TEST_SCAN_RECORD_OPENS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(super) static TEST_FAIL_READ_DIR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(super) static TEST_FAIL_REMOVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[cfg(test)]
fn count_test_record_open() {
    TEST_SCAN_RECORD_OPENS.with(|count| count.set(count.get() + 1));
}
#[cfg(not(test))]
#[inline]
fn count_test_record_open() {}

#[cfg(test)]
fn read_dir_checked(ns_dir: &Path) -> io::Result<fs::ReadDir> {
    if TEST_FAIL_READ_DIR.with(|flag| flag.get()) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "injected read_dir failure",
        ));
    }
    fs::read_dir(ns_dir)
}
#[cfg(not(test))]
fn read_dir_checked(ns_dir: &Path) -> io::Result<fs::ReadDir> {
    fs::read_dir(ns_dir)
}

enum RemoveOutcome {
    Removed,
    NotFound,
}

fn remove_record_file(path: &Path) -> io::Result<RemoveOutcome> {
    #[cfg(test)]
    if TEST_FAIL_REMOVE.with(|flag| flag.get()) {
        return Err(io::Error::other("injected remove failure"));
    }
    match fs::remove_file(path) {
        Ok(()) => Ok(RemoveOutcome::Removed),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(RemoveOutcome::NotFound),
        Err(e) => Err(e),
    }
}

fn warn_purge_failure(path: &Path, error: &io::Error) {
    tracing::warn!(
        path = %path.display(),
        error = %error,
        "failed to purge disk KV record; leaving it for a later scan"
    );
}

pub(super) struct ScanResult {
    pub(super) blocks: Vec<DiscoveredBlock>,
    pub(super) snaps: Vec<u64>,
    pub(super) used: u64,
    pub(super) index: DiskIndex,
    pub(super) checked: u64,
    pub(super) accepted: u64,
    pub(super) purged: u64,
    pub(super) errors: u64,
    pub(super) dir_ok: bool,
}

enum Probe {
    Accept(RecordHeader),
    Purge,
    Skip,
    Error(io::Error),
}

/// Single-read header validation for one record file: accept a matching v2
/// header, purge a recognizable other-version header, skip anything else.
fn probe_record(file: &File, md_len: u64, expected_hash: u64, kind: DiskRecordKind) -> Probe {
    let mut hdr = [0u8; HEADER_LEN];
    if let Err(e) = read_at_exact(file, &mut hdr, 0) {
        if e.kind() != io::ErrorKind::UnexpectedEof {
            return Probe::Error(e);
        }
        let mut prefix = [0u8; 8];
        match read_at_exact(file, &mut prefix, 0) {
            Ok(()) => {
                if prefix[0..4] != FGKV_MAGIC {
                    return Probe::Skip;
                }
                if u32::from_le_bytes(prefix[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
                    return Probe::Purge;
                }
                // Recognizable v2 prefix but truncated header: invalid
                // record, skipped per scan contract (not a fatal I/O error).
                return Probe::Skip;
            }
            Err(prefix_err) if prefix_err.kind() == io::ErrorKind::UnexpectedEof => return Probe::Skip,
            Err(prefix_err) => return Probe::Error(prefix_err),
        }
    }
    if hdr[0..4] != FGKV_MAGIC {
        return Probe::Skip;
    }
    if u32::from_le_bytes(hdr[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
        return Probe::Purge;
    }
    let Some(header) = parse_header(&hdr) else {
        return Probe::Skip;
    };
    if header.kind != kind
        || header.hash != expected_hash
        || md_len != HEADER_LEN as u64 + header.payload_len as u64
    {
        return Probe::Skip;
    }
    Probe::Accept(header)
}

pub(super) fn parse_record_name(name: &str) -> Option<(u64, DiskRecordKind)> {
    let (hex, kind) = if let Some(h) = name
        .strip_prefix("blk_")
        .and_then(|s| s.strip_suffix(".fgkv"))
    {
        (h, DiskRecordKind::Page)
    } else {
        let h = name
            .strip_prefix("snp_")
            .and_then(|s| s.strip_suffix(".fgsnp"))?;
        (h, DiskRecordKind::SwaSnap)
    };
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let hash = u64::from_str_radix(hex, 16).ok()?;
    let expected = match kind {
        DiskRecordKind::Page => format!("blk_{hash:016x}.fgkv"),
        DiskRecordKind::SwaSnap => format!("snp_{hash:016x}.fgsnp"),
    };
    if name != expected {
        return None;
    }
    Some((hash, kind))
}

#[derive(Default)]
pub(super) struct ReconcileStats {
    pub(super) checked: u64,
    pub(super) missing: u64,
    pub(super) size_mismatch: u64,
    pub(super) reindexed: u64,
    pub(super) rejected: u64,
    pub(super) extra_accepted: u64,
    pub(super) purged: u64,
    pub(super) errors: u64,
    pub(super) metadata_errors: u64,
    pub(super) open_errors: u64,
    pub(super) read_errors: u64,
    pub(super) purge_errors: u64,
}

fn warn_reconcile_purge_failure(path: &Path, error: &io::Error) {
    warn_purge_failure(path, error);
}

/// Reconcile a loaded index against the namespace directory. Indexed files
/// are trusted only when both size and on-disk mtime match the stored
/// metadata; changed indexed files re-probe only their own header (open that
/// single file) and are re-indexed or dropped accurately. Unindexed canonical
/// files get one header read; noncanonical aliases are ignored and never
/// satisfy a missing canonical entry.
pub(super) fn reconcile_warm_index(ns_dir: &Path, index: &mut DiskIndex) -> Result<ReconcileStats, String> {
    let dir_entries = read_dir_checked(ns_dir).map_err(|e| format!("reading namespace dir: {e}"))?;
    let mut seen: FxHashSet<(bool, u64)> = FxHashSet::default();
    let mut stats = ReconcileStats::default();
    for entry_result in dir_entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(e) => {
                stats.errors += 1;
                tracing::warn!(error = %e, "failed to read disk KV namespace entry");
                continue;
            }
        };
        stats.checked += 1;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") {
            if let Err(e) = fs::remove_file(&path) {
                if e.kind() != io::ErrorKind::NotFound {
                    stats.errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to remove stale disk KV temp file");
                }
            }
            continue;
        }
        let Some((hash, kind)) = parse_record_name(&name) else {
            continue;
        };
        let is_snap = kind == DiskRecordKind::SwaSnap;
        let key = (is_snap, hash);
        seen.insert(key);
        if let Some(existing) = index.entries.get(&key) {
            let md = match entry.metadata() {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    index.entries.remove(&key);
                    stats.missing += 1;
                    continue;
                }
                Err(e) => {
                    stats.errors += 1;
                    stats.metadata_errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to stat indexed disk KV record");
                    index.entries.remove(&key);
                    continue;
                }
            };
            let file_mtime = md.modified().unwrap_or(UNIX_EPOCH);
            if md.len() == existing.len && file_mtime == existing.file_mtime {
                continue;
            }
            stats.size_mismatch += 1;
            count_test_record_open();
            let file = match File::open(&path) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    index.entries.remove(&key);
                    stats.missing += 1;
                    continue;
                }
                Err(e) => {
                    stats.errors += 1;
                    stats.open_errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to open changed disk KV record");
                    index.entries.remove(&key);
                    continue;
                }
            };
            match probe_record(&file, md.len(), hash, kind) {
                Probe::Accept(header) => {
                    if let Some(entry) = index.entries.get_mut(&key) {
                        entry.path = path;
                        entry.parent_hash = header.parent_hash;
                        entry.block_idx = header.block_idx;
                        entry.block_len = header.block_len;
                        entry.len = md.len();
                        entry.file_mtime = file_mtime;
                    }
                    stats.reindexed += 1;
                }
                Probe::Purge => {
                    index.entries.remove(&key);
                    match remove_record_file(&path) {
                        Ok(RemoveOutcome::Removed) => stats.purged += 1,
                        Ok(RemoveOutcome::NotFound) => {}
                        Err(e) => {
                            stats.errors += 1;
                            stats.purge_errors += 1;
                            warn_reconcile_purge_failure(&path, &e);
                        }
                    }
                }
                Probe::Skip => {
                    index.entries.remove(&key);
                    stats.rejected += 1;
                }
                Probe::Error(e) => {
                    stats.errors += 1;
                    stats.read_errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to read changed disk KV record header");
                    index.entries.remove(&key);
                }
            }
            continue;
        }
        let md = match entry.metadata() {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                stats.errors += 1;
                stats.metadata_errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to stat disk KV record");
                continue;
            }
        };
        count_test_record_open();
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                stats.errors += 1;
                stats.open_errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to open disk KV record");
                continue;
            }
        };
        match probe_record(&file, md.len(), hash, kind) {
            Probe::Accept(header) => {
                let insert_seq = index.take_seq();
                index.insert(IndexEntry {
                    path,
                    is_snap,
                    hash,
                    parent_hash: header.parent_hash,
                    block_idx: header.block_idx,
                    block_len: header.block_len,
                    len: md.len(),
                    mtime: md.modified().unwrap_or(UNIX_EPOCH),
                    file_mtime: md.modified().unwrap_or(UNIX_EPOCH),
                    insert_seq,
                });
                stats.extra_accepted += 1;
            }
            Probe::Purge => match remove_record_file(&path) {
                Ok(RemoveOutcome::Removed) => stats.purged += 1,
                Ok(RemoveOutcome::NotFound) => {}
                Err(e) => {
                    stats.errors += 1;
                    stats.purge_errors += 1;
                    warn_reconcile_purge_failure(&path, &e);
                }
            },
            Probe::Skip => stats.rejected += 1,
            Probe::Error(e) => {
                stats.errors += 1;
                stats.read_errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to read disk KV record header");
            }
        }
    }
    let before = index.entries.len();
    index.entries.retain(|key, _| seen.contains(key));
    stats.missing += (before - index.entries.len()) as u64;
    Ok(stats)
}

fn read_dir_failed_scan(fingerprint: u128) -> ScanResult {
    ScanResult {
        blocks: Vec::new(),
        snaps: Vec::new(),
        used: 0,
        index: DiskIndex::new(fingerprint),
        checked: 0,
        accepted: 0,
        purged: 0,
        errors: 1,
        dir_ok: false,
    }
}

/// Header-only rescan: invalid/truncated entries are skipped, stale `.tmp-*`
/// files are removed, and files from any other format version are unlinked
/// (logged once, aggregated) and excluded. Per-entry errors are counted and
/// logged; `dir_ok` and `errors` let the caller refuse to persist an
/// incomplete scan as an authoritative empty namespace.
pub(super) fn scan_namespace(ns_dir: &Path, fingerprint: u128) -> ScanResult {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    let mut used = 0u64;
    let mut index = DiskIndex::new(fingerprint);
    let mut purged: u64 = 0;
    let (mut checked, mut accepted, mut errors) = (0u64, 0u64, 0u64);
    let (started, mut last_progress) = (Instant::now(), Instant::now());
    let entries = match read_dir_checked(ns_dir) {
        Ok(entries) => entries,
        Err(e) => {
            tracing::warn!(
                namespace = %ns_dir.display(),
                error = %e,
                "failed to read disk KV namespace directory"
            );
            return read_dir_failed_scan(fingerprint);
        }
    };
    tracing::info!(dir = %ns_dir.display(), "scanning disk KV namespace");
    for entry_result in entries {
        let entry = match entry_result {
            Ok(entry) => entry,
            Err(e) => {
                errors += 1;
                tracing::warn!(error = %e, "failed to read disk KV namespace entry");
                continue;
            }
        };
        checked += 1;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") {
            if let Err(e) = fs::remove_file(&path) {
                if e.kind() != io::ErrorKind::NotFound {
                    errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to remove stale disk KV temp file");
                }
            }
            continue;
        }
        let Some((hash, kind)) = parse_record_name(&name) else {
            continue;
        };
        let md = match entry.metadata() {
            Ok(md) => md,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to stat disk KV record");
                continue;
            }
        };
        count_test_record_open();
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => {
                errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to open disk KV record");
                continue;
            }
        };
        let header = match probe_record(&file, md.len(), hash, kind) {
            Probe::Accept(header) => header,
            Probe::Purge => {
                match remove_record_file(&path) {
                    Ok(RemoveOutcome::Removed) => purged += 1,
                    Ok(RemoveOutcome::NotFound) => {}
                    Err(e) => {
                        errors += 1;
                        warn_purge_failure(&path, &e);
                    }
                }
                continue;
            }
            Probe::Skip => continue,
            Probe::Error(e) => {
                errors += 1;
                tracing::warn!(path = %path.display(), error = %e, "failed to read disk KV record header");
                continue;
            }
        };
        let file_mtime = md.modified().unwrap_or(UNIX_EPOCH);
        used += md.len();
        accepted += 1;
        let insert_seq = index.take_seq();
        index.insert(IndexEntry {
            path,
            is_snap: kind == DiskRecordKind::SwaSnap,
            hash,
            parent_hash: header.parent_hash,
            block_idx: header.block_idx,
            block_len: header.block_len,
            len: md.len(),
            mtime: file_mtime,
            file_mtime,
            insert_seq,
        });
        match kind {
            DiskRecordKind::Page => blocks.push(DiscoveredBlock {
                hash,
                parent_hash: header.parent_hash,
                block_idx: header.block_idx,
                block_len: header.block_len,
            }),
            DiskRecordKind::SwaSnap => snaps.push(hash),
        }
        if checked.is_multiple_of(4096) && last_progress.elapsed().as_secs() >= 2 {
            tracing::info!(
                dir = %ns_dir.display(),
                checked,
                accepted,
                purged,
                errors,
                elapsed_ms = started.elapsed().as_millis() as u64,
                "disk KV namespace scan progress"
            );
            last_progress = Instant::now();
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
    if errors > 0 {
        tracing::warn!(
            dir = %ns_dir.display(),
            checked,
            accepted,
            errors,
            "disk KV namespace scan encountered per-entry errors"
        );
    }
    if purged > 0 {
        tracing::info!(
            dir = %ns_dir.display(),
            purged,
            "purged disk KV files with unsupported format version"
        );
    }
    tracing::info!(
        dir = %ns_dir.display(),
        checked,
        accepted,
        purged,
        errors,
        used_bytes = used,
        blocks = blocks.len(),
        snaps = snaps.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "disk KV namespace scan complete"
    );
    ScanResult {
        blocks,
        snaps,
        used,
        index,
        checked,
        accepted,
        purged,
        errors,
        dir_ok: true,
    }
}

/// A scan may be persisted only when the directory was readable and no
/// per-entry stat/open/read/purge errors occurred. A partial scan still
/// returns its valid entries in memory, but must never overwrite the snapshot
/// or reset the journal.
pub(super) fn can_persist_index(dir_ok: bool, _accepted: u64, errors: u64) -> bool {
    dir_ok && errors == 0
}
