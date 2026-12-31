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
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(test)]
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Live scan progress shared with the owning tier (atomics only, so worker
/// threads update the `/health` / `/metrics` gauges without locking).
#[derive(Clone)]
pub struct ProgressSink {
    pub scanned_files: Arc<AtomicU64>,
    pub indexed_bytes: Arc<AtomicU64>,
}
impl ProgressSink {
    fn note_scanned(&self) {
        self.scanned_files.fetch_add(1, Ordering::SeqCst);
    }
    fn note_indexed(&self, bytes: u64) {
        self.indexed_bytes.fetch_add(bytes, Ordering::SeqCst);
    }
}
fn worker_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 8)
}

// Test injection counters are thread-local `Arc`s inherited by each scoped
// worker inside `run_parallel`: parallel scan workers update the calling
// test's exact counters/flags with zero cross-test interference.
#[cfg(test)]
thread_local! {
    pub(super) static TEST_SCAN_RECORD_OPENS: std::cell::RefCell<Arc<AtomicU64>> =
        std::cell::RefCell::new(Arc::new(AtomicU64::new(0)));
    pub(super) static TEST_FAIL_READ_DIR: std::cell::RefCell<Arc<AtomicBool>> =
        std::cell::RefCell::new(Arc::new(AtomicBool::new(false)));
    pub(super) static TEST_FAIL_REMOVE: std::cell::RefCell<Arc<AtomicBool>> =
        std::cell::RefCell::new(Arc::new(AtomicBool::new(false)));
}
#[cfg(test)]
fn count_test_record_open() {
    TEST_SCAN_RECORD_OPENS.with(|cell| {
        cell.borrow().fetch_add(1, Ordering::SeqCst);
    });
}
#[cfg(not(test))]
#[inline]
fn count_test_record_open() {}

#[cfg(test)]
fn read_dir_checked(ns_dir: &Path) -> io::Result<fs::ReadDir> {
    if TEST_FAIL_READ_DIR.with(|cell| cell.borrow().load(Ordering::SeqCst)) {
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
    if TEST_FAIL_REMOVE.with(|cell| cell.borrow().load(Ordering::SeqCst)) {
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
    /// Entries dropped because their file vanished or was rejected (== `missing`
    /// after the final retain pass).
    pub(super) removed: u64,
    /// Changed indexed entries re-probed and re-indexed (== `reindexed`).
    pub(super) repaired: u64,
}

fn warn_reconcile_purge_failure(path: &Path, error: &io::Error) {
    warn_purge_failure(path, error);
}

/// Shared progress counters for the parallel scan: workers bump atomics and
/// log every 4096 entries / 2s, so a 50k-file scan reports liveness from any
/// worker without serialising on a lock.
struct ScanProgress {
    ns_dir: PathBuf,
    started: Instant,
    checked: AtomicU64,
    accepted: AtomicU64,
    purged: AtomicU64,
    errors: AtomicU64,
    last_bucket: AtomicU64,
    last_log: Mutex<Instant>,
}
impl ScanProgress {
    fn new(ns_dir: &Path) -> Self {
        Self { ns_dir: ns_dir.to_path_buf(), started: Instant::now(), checked: AtomicU64::new(0),
            accepted: AtomicU64::new(0), purged: AtomicU64::new(0), errors: AtomicU64::new(0),
            last_bucket: AtomicU64::new(0), last_log: Mutex::new(Instant::now()) }
    }
    fn maybe_log(&self) {
        let checked = self.checked.load(Ordering::SeqCst);
        let bucket = checked / 4096;
        if bucket == 0 || bucket == self.last_bucket.load(Ordering::SeqCst) { return; }
        let mut last = self.last_log.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed().as_secs() < 2 { return; }
        if self.last_bucket.compare_exchange(self.last_bucket.load(Ordering::SeqCst), bucket, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            return;
        }
        *last = Instant::now();
        tracing::info!(dir = %self.ns_dir.display(), checked, accepted = self.accepted.load(Ordering::SeqCst),
            purged = self.purged.load(Ordering::SeqCst), errors = self.errors.load(Ordering::SeqCst),
            elapsed_ms = self.started.elapsed().as_millis() as u64, "disk KV namespace scan progress");
    }
}

/// Run `probe` over `items` on a bounded worker pool
/// (`min(8, available_parallelism)`), preserving input order in the result.
fn run_parallel<T, R>(items: &[T], probe: impl Fn(&T) -> R + Sync + Send) -> Vec<R>
where T: Send + Sync, R: Send {
    if items.is_empty() { return Vec::new(); }
    let workers = worker_count().min(items.len()).max(1);
    if workers == 1 {
        return items.iter().map(probe).collect();
    }
    let chunk_len = items.len().div_ceil(workers);
    #[cfg(test)]
    let (test_opens, test_fail_rd, test_fail_rm) = (
        TEST_SCAN_RECORD_OPENS.with(|c| c.borrow().clone()),
        TEST_FAIL_READ_DIR.with(|c| c.borrow().clone()),
        TEST_FAIL_REMOVE.with(|c| c.borrow().clone()),
    );
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in items.chunks(chunk_len) {
            let probe_ref = &probe;
            #[cfg(test)]
            let (opens, fail_rd, fail_rm) = (
                test_opens.clone(),
                test_fail_rd.clone(),
                test_fail_rm.clone(),
            );
            handles.push(scope.spawn(move || {
                #[cfg(test)]
                {
                    TEST_SCAN_RECORD_OPENS.with(|c| *c.borrow_mut() = opens);
                    TEST_FAIL_READ_DIR.with(|c| *c.borrow_mut() = fail_rd);
                    TEST_FAIL_REMOVE.with(|c| *c.borrow_mut() = fail_rm);
                }
                chunk.iter().map(probe_ref).collect::<Vec<_>>()
            }));
        }
        let mut out = Vec::with_capacity(items.len());
        for handle in handles {
            out.extend(handle.join().expect("disk KV scan worker panicked"));
        }
        out
    })
}

enum ScanCandidate {
    Temp(PathBuf),
    Record { path: PathBuf, hash: u64, kind: DiskRecordKind },
    Ignore,
}
enum ScanOutcome {
    TempOk,
    TempError,
    Ignore,
    NotFound,
    MetaError,
    OpenError,
    Accept { header: RecordHeader, len: u64, file_mtime: SystemTime },
    Purge { removed: bool, error: Option<io::Error> },
    ReadError(io::Error),
}
fn probe_scan_candidate(candidate: &ScanCandidate) -> ScanOutcome {
    match candidate {
        ScanCandidate::Ignore => ScanOutcome::Ignore,
        ScanCandidate::Temp(path) => match fs::remove_file(path) {
            Ok(()) => ScanOutcome::TempOk,
            Err(e) if e.kind() == io::ErrorKind::NotFound => ScanOutcome::TempOk,
            Err(_) => ScanOutcome::TempError,
        },
        ScanCandidate::Record { path, hash, kind } => {
            let md = match fs::metadata(path) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return ScanOutcome::NotFound,
                Err(_) => return ScanOutcome::MetaError,
            };
            count_test_record_open();
            let file = match File::open(path) {
                Ok(f) => f,
                Err(e) if e.kind() == io::ErrorKind::NotFound => return ScanOutcome::NotFound,
                Err(_) => return ScanOutcome::OpenError,
            };
            match probe_record(&file, md.len(), *hash, *kind) {
                Probe::Accept(header) => ScanOutcome::Accept { header, len: md.len(), file_mtime: md.modified().unwrap_or(UNIX_EPOCH) },
                Probe::Purge => match remove_record_file(path) {
                    Ok(RemoveOutcome::Removed) => ScanOutcome::Purge { removed: true, error: None },
                    Ok(RemoveOutcome::NotFound) => ScanOutcome::Purge { removed: false, error: None },
                    Err(e) => ScanOutcome::Purge { removed: false, error: Some(e) },
                },
                Probe::Skip => ScanOutcome::Ignore,
                Probe::Error(e) => ScanOutcome::ReadError(e),
            }
        }
    }
}

/// Reconcile a loaded index against the namespace directory. Indexed files
/// are trusted only when both size and on-disk mtime match the stored
/// metadata; changed indexed files and unindexed canonical files are
/// re-probed in parallel (one header read each) and merged in directory
/// order by the calling thread. Noncanonical aliases are ignored and never
/// satisfy a missing canonical entry.
pub(super) fn reconcile_warm_index(ns_dir: &Path, index: &mut DiskIndex, progress: Option<&ProgressSink>) -> Result<ReconcileStats, String> {
    let dir_entries = read_dir_checked(ns_dir).map_err(|e| format!("reading namespace dir: {e}"))?;
    let mut raw: Vec<(PathBuf, String)> = Vec::new();
    let mut stats = ReconcileStats::default();
    for entry_result in dir_entries {
        match entry_result {
            Ok(entry) => raw.push((entry.path(), entry.file_name().to_string_lossy().into_owned())),
            Err(e) => {
                stats.errors += 1;
                tracing::warn!(error = %e, "failed to read disk KV namespace entry");
            }
        }
    }
    stats.checked = raw.len() as u64;
    let mut seen: FxHashSet<(bool, u64)> = FxHashSet::default();
    struct ProbeTask { path: PathBuf, hash: u64, kind: DiskRecordKind, md_len: u64, file_mtime: SystemTime, existing: bool }
    let mut tasks: Vec<ProbeTask> = Vec::new();
    for (path, name) in &raw {
        if let Some(progress) = progress { progress.note_scanned(); }
        if name.starts_with(".tmp-") {
            if let Err(e) = fs::remove_file(path) {
                if e.kind() != io::ErrorKind::NotFound {
                    stats.errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to remove stale disk KV temp file");
                }
            }
            continue;
        }
        let Some((hash, kind)) = parse_record_name(name) else { continue };
        let is_snap = kind == DiskRecordKind::SwaSnap;
        let key = (is_snap, hash);
        seen.insert(key);
        if index.entries.contains_key(&key) {
            let md = match fs::metadata(path) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    index.entries.remove(&key); stats.missing += 1; continue;
                }
                Err(e) => {
                    stats.errors += 1; stats.metadata_errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to stat indexed disk KV record");
                    index.entries.remove(&key); continue;
                }
            };
            let file_mtime = md.modified().unwrap_or(UNIX_EPOCH);
            if let Some(existing) = index.entries.get(&key) {
                if md.len() == existing.len && file_mtime == existing.file_mtime { continue; }
            }
            stats.size_mismatch += 1;
            tasks.push(ProbeTask { path: path.clone(), hash, kind, md_len: md.len(), file_mtime, existing: true });
        } else {
            let md = match fs::metadata(path) {
                Ok(md) => md,
                Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
                Err(e) => {
                    stats.errors += 1; stats.metadata_errors += 1;
                    tracing::warn!(path = %path.display(), error = %e, "failed to stat disk KV record");
                    continue;
                }
            };
            tasks.push(ProbeTask { path: path.clone(), hash, kind, md_len: md.len(), file_mtime: md.modified().unwrap_or(UNIX_EPOCH), existing: false });
        }
    }
    enum ProbeOutcome { Accept(RecordHeader), Purge, Skip, Error(io::Error), OpenNotFound, OpenError(io::Error) }
    let outcomes = run_parallel(&tasks, |task: &ProbeTask| -> ProbeOutcome {
        count_test_record_open();
        let file = match File::open(&task.path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return ProbeOutcome::OpenNotFound,
            Err(e) => return ProbeOutcome::OpenError(e),
        };
        match probe_record(&file, task.md_len, task.hash, task.kind) {
            Probe::Accept(header) => ProbeOutcome::Accept(header),
            Probe::Purge => ProbeOutcome::Purge,
            Probe::Skip => ProbeOutcome::Skip,
            Probe::Error(e) => ProbeOutcome::Error(e),
        }
    });
    for (task, outcome) in tasks.iter().zip(outcomes) {
        let is_snap = task.kind == DiskRecordKind::SwaSnap;
        let key = (is_snap, task.hash);
        match outcome {
            ProbeOutcome::Accept(header) if task.existing => {
                if let Some(entry) = index.entries.get_mut(&key) {
                    entry.path = task.path.clone();
                    entry.parent_hash = header.parent_hash;
                    entry.block_idx = header.block_idx;
                    entry.block_len = header.block_len;
                    entry.len = task.md_len;
                    entry.file_mtime = task.file_mtime;
                }
                stats.reindexed += 1;
            }
            ProbeOutcome::Accept(header) => {
                let insert_seq = index.take_seq();
                index.insert(IndexEntry { path: task.path.clone(), is_snap, hash: task.hash,
                    parent_hash: header.parent_hash, block_idx: header.block_idx, block_len: header.block_len,
                    len: task.md_len, mtime: task.file_mtime, file_mtime: task.file_mtime, insert_seq });
                stats.extra_accepted += 1;
            }
            ProbeOutcome::Purge => {
                if task.existing { index.entries.remove(&key); }
                match remove_record_file(&task.path) {
                    Ok(RemoveOutcome::Removed) => stats.purged += 1,
                    Ok(RemoveOutcome::NotFound) => {}
                    Err(e) => {
                        stats.errors += 1; stats.purge_errors += 1;
                        warn_reconcile_purge_failure(&task.path, &e);
                    }
                }
            }
            ProbeOutcome::Skip => {
                if task.existing { index.entries.remove(&key); }
                stats.rejected += 1;
            }
            ProbeOutcome::Error(e) => {
                stats.errors += 1; stats.read_errors += 1;
                tracing::warn!(path = %task.path.display(), error = %e, "failed to read disk KV record header");
                if task.existing { index.entries.remove(&key); }
            }
            ProbeOutcome::OpenNotFound => {
                if task.existing { index.entries.remove(&key); stats.missing += 1; }
            }
            ProbeOutcome::OpenError(e) => {
                stats.errors += 1; stats.open_errors += 1;
                tracing::warn!(path = %task.path.display(), error = %e, "failed to open disk KV record");
                if task.existing { index.entries.remove(&key); }
            }
        }
    }
    let before = index.entries.len();
    index.entries.retain(|key, _| seen.contains(key));
    stats.missing += (before - index.entries.len()) as u64;
    stats.removed = stats.missing;
    stats.repaired = stats.reindexed;
    if let Some(progress) = progress {
        progress.indexed_bytes.store(index.entries.values().map(|e| e.len).sum(), Ordering::SeqCst);
    }
    Ok(stats)
}

fn read_dir_failed_scan(fingerprint: u128) -> ScanResult {
    ScanResult { blocks: Vec::new(), snaps: Vec::new(), used: 0, index: DiskIndex::new(fingerprint),
        checked: 0, accepted: 0, purged: 0, errors: 1, dir_ok: false }
}

/// Header-only rescan on a bounded parallel worker pool: invalid/truncated
/// entries are skipped, stale `.tmp-*` files are removed, and files from any
/// other format version are unlinked (logged once, aggregated) and excluded.
/// Each valid file costs exactly one 51-byte header read; directory-order
/// merge keeps `insert_seq` deterministic. Per-entry errors are counted and
/// logged; `dir_ok` and `errors` let the caller refuse to persist an
/// incomplete scan as an authoritative empty namespace.
pub(super) fn scan_namespace(ns_dir: &Path, fingerprint: u128, progress: Option<&ProgressSink>) -> ScanResult {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    let mut used = 0u64;
    let mut index = DiskIndex::new(fingerprint);
    let mut purged: u64 = 0;
    let (mut checked, mut accepted, mut errors) = (0u64, 0u64, 0u64);
    let entries = match read_dir_checked(ns_dir) {
        Ok(entries) => entries,
        Err(e) => {
            tracing::warn!(namespace = %ns_dir.display(), error = %e, "failed to read disk KV namespace directory");
            return read_dir_failed_scan(fingerprint);
        }
    };
    tracing::info!(dir = %ns_dir.display(), "scanning disk KV namespace");
    let mut candidates: Vec<ScanCandidate> = Vec::new();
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
            candidates.push(ScanCandidate::Temp(path));
        } else if let Some((hash, kind)) = parse_record_name(&name) {
            candidates.push(ScanCandidate::Record { path, hash, kind });
        } else {
            candidates.push(ScanCandidate::Ignore);
        }
    }
    let logger = ScanProgress::new(ns_dir);
    let outcomes = run_parallel(&candidates, |candidate: &ScanCandidate| -> ScanOutcome {
        let outcome = probe_scan_candidate(candidate);
        logger.checked.fetch_add(1, Ordering::SeqCst);
        if let Some(progress) = progress { progress.note_scanned(); }
        match &outcome {
            ScanOutcome::Accept { len, .. } => {
                logger.accepted.fetch_add(1, Ordering::SeqCst);
                if let Some(progress) = progress { progress.note_indexed(*len); }
            }
            ScanOutcome::Purge { removed: true, .. } => { logger.purged.fetch_add(1, Ordering::SeqCst); }
            ScanOutcome::MetaError | ScanOutcome::OpenError | ScanOutcome::TempError => { logger.errors.fetch_add(1, Ordering::SeqCst); }
            ScanOutcome::Purge { error: Some(_), .. } | ScanOutcome::ReadError(_) => { logger.errors.fetch_add(1, Ordering::SeqCst); }
            _ => {}
        }
        logger.maybe_log();
        outcome
    });
    for (candidate, outcome) in candidates.iter().zip(outcomes) {
        match outcome {
            ScanOutcome::TempOk | ScanOutcome::Ignore | ScanOutcome::NotFound => {}
            ScanOutcome::TempError => {
                errors += 1;
                if let ScanCandidate::Temp(path) = candidate {
                    tracing::warn!(path = %path.display(), "failed to remove stale disk KV temp file");
                }
            }
            ScanOutcome::MetaError => {
                errors += 1;
                if let ScanCandidate::Record { path, .. } = candidate {
                    tracing::warn!(path = %path.display(), "failed to stat disk KV record");
                }
            }
            ScanOutcome::OpenError => {
                errors += 1;
                if let ScanCandidate::Record { path, .. } = candidate {
                    tracing::warn!(path = %path.display(), "failed to open disk KV record");
                }
            }
            ScanOutcome::Accept { header, len, file_mtime } => {
                used += len; accepted += 1;
                let insert_seq = index.take_seq();
                let (path, kind) = if let ScanCandidate::Record { path, kind, .. } = candidate {
                    (path.clone(), *kind)
                } else { unreachable!("Accept only from Record candidates") };
                index.insert(IndexEntry { path, is_snap: kind == DiskRecordKind::SwaSnap, hash: header.hash,
                    parent_hash: header.parent_hash, block_idx: header.block_idx, block_len: header.block_len,
                    len, mtime: file_mtime, file_mtime, insert_seq });
                match kind {
                    DiskRecordKind::Page => blocks.push(DiscoveredBlock { hash: header.hash, parent_hash: header.parent_hash,
                        block_idx: header.block_idx, block_len: header.block_len }),
                    DiskRecordKind::SwaSnap => snaps.push(header.hash),
                }
            }
            ScanOutcome::Purge { removed, error } => {
                if removed { purged += 1; }
                if let Some(e) = error {
                    errors += 1;
                    if let ScanCandidate::Record { path, .. } = candidate { warn_purge_failure(path, &e); }
                }
            }
            ScanOutcome::ReadError(e) => {
                errors += 1;
                if let ScanCandidate::Record { path, .. } = candidate {
                    tracing::warn!(path = %path.display(), error = %e, "failed to read disk KV record header");
                }
            }
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
    if errors > 0 {
        tracing::warn!(dir = %ns_dir.display(), checked, accepted, errors, "disk KV namespace scan encountered per-entry errors");
    }
    if purged > 0 {
        tracing::info!(dir = %ns_dir.display(), purged, "purged disk KV files with unsupported format version");
    }
    tracing::info!(dir = %ns_dir.display(), checked, accepted, purged, errors, used_bytes = used,
        blocks = blocks.len(), snaps = snaps.len(), elapsed_ms = logger.started.elapsed().as_millis() as u64,
        "disk KV namespace scan complete");
    ScanResult { blocks, snaps, used, index, checked, accepted, purged, errors, dir_ok: true }
}

/// A scan may be persisted only when the directory was readable and no
/// per-entry stat/open/read/purge errors occurred. A partial scan still
/// returns its valid entries in memory, but must never overwrite the snapshot
/// or reset the journal.
pub(super) fn can_persist_index(dir_ok: bool, _accepted: u64, errors: u64) -> bool {
    dir_ok && errors == 0
}
