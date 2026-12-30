//! Persistent disk-KV namespace index.
//!
//! A compact, versioned, checksummed snapshot of the namespace is written
//! atomically at startup, and every add/remove/touch mutation afterwards is
//! appended to a checksummed journal. A warm restart loads the snapshot,
//! validates indexed files with a single metadata stat per entry (never
//! opening the KV records), replays the journal, and compacts. Any version or
//! fingerprint mismatch, checksum failure, or truncated snapshot falls back to
//! the full single-read header scan. A partial journal tail (crash mid-append)
//! is discarded while the valid prefix is replayed.
use super::disk_tier::{
    fingerprint_hex, is_transient_io, parse_header, read_at_exact, DiscoveredBlock,
    DiskRecordKind, FGKV_MAGIC, HEADER_LEN, KV_DISK_FORMAT_VERSION,
};

#[cfg(test)]
thread_local! {
    pub(super) static TEST_SCAN_RECORD_OPENS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn count_test_record_open() {
    TEST_SCAN_RECORD_OPENS.with(|count| count.set(count.get() + 1));
}
#[cfg(not(test))]
#[inline]
fn count_test_record_open() {}
use rustc_hash::{FxHashMap, FxHashSet};
use std::fs::{self, File};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use xxhash_rust::xxh3::{xxh3_128, Xxh3};

pub(super) const INDEX_SNAPSHOT_NAME: &str = ".kv_index.snapshot";
pub(super) const INDEX_JOURNAL_NAME: &str = ".kv_index.journal";
const SNAPSHOT_MAGIC: [u8; 4] = *b"FGKI";
const JOURNAL_MAGIC: [u8; 4] = *b"FGKJ";
const RECORD_MAGIC: [u8; 4] = *b"FGJR";
const INDEX_VERSION: u32 = 1;
const SNAPSHOT_PREFIX_LEN: usize = 48;
const SNAPSHOT_HEADER_LEN: usize = 64;
const SNAPSHOT_ENTRY_LEN: usize = 51;
const JOURNAL_HEADER_LEN: usize = 24;
const JOURNAL_RECORD_PREFIX_LEN: usize = 60;
const JOURNAL_RECORD_LEN: usize = 76;
const OP_UPSERT: u8 = 1;
const OP_REMOVE: u8 = 2;
const OP_TOUCH: u8 = 3;

pub(super) fn page_path(ns_dir: &Path, hash: u64) -> PathBuf {
    ns_dir.join(format!("blk_{hash:016x}.fgkv"))
}
pub(super) fn snap_path(ns_dir: &Path, hash: u64) -> PathBuf {
    ns_dir.join(format!("snp_{hash:016x}.fgsnp"))
}

#[derive(Clone, Debug)]
pub(crate) struct IndexEntry {
    pub path: PathBuf,
    pub is_snap: bool,
    pub hash: u64,
    pub parent_hash: u64,
    pub block_idx: u32,
    pub block_len: u16,
    pub len: u64,
    pub mtime: SystemTime,
    pub insert_seq: u64,
}

pub(crate) struct DiskIndex {
    pub entries: FxHashMap<(bool, u64), IndexEntry>,
    pub next_seq: u64,
    journal: Option<File>,
    fingerprint: u128,
}

impl DiskIndex {
    pub fn new(fingerprint: u128) -> Self {
        Self { entries: FxHashMap::default(), next_seq: 1, journal: None, fingerprint }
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
        insert_seq: u64,
    ) {
        let Some(file) = self.journal.as_mut() else { return };
        let record = encode_journal_record(
            op, is_snap, hash, parent_hash, block_idx, block_len, len, mtime, insert_seq,
        );
        if let Err(e) = file.write_all(&record) {
            tracing::warn!(error = %e, op, "failed to append disk KV index journal record");
        }
    }
    pub fn upsert_persisted(&mut self, entry: IndexEntry) {
        self.append(
            OP_UPSERT,
            entry.is_snap,
            entry.hash,
            entry.parent_hash,
            entry.block_idx,
            entry.block_len,
            entry.len,
            entry.mtime,
            entry.insert_seq,
        );
        self.insert(entry);
    }
    pub fn remove_persisted(&mut self, is_snap: bool, hash: u64) -> Option<IndexEntry> {
        let entry = self.entries.remove(&(is_snap, hash));
        if entry.is_some() {
            self.note_removed(is_snap, hash);
        }
        entry
    }
    pub fn note_removed(&mut self, is_snap: bool, hash: u64) {
        self.append(OP_REMOVE, is_snap, hash, 0, 0, 0, 0, UNIX_EPOCH, 0);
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
        self.append(OP_TOUCH, is_snap, hash, 0, 0, 0, 0, mtime, 0);
    }
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn u128_at(bytes: &[u8], offset: usize) -> u128 {
    u128::from_le_bytes(bytes[offset..offset + 16].try_into().unwrap())
}
fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn system_time_parts(t: SystemTime) -> (u64, u32) {
    match t.duration_since(UNIX_EPOCH) {
        Ok(d) => (d.as_secs(), d.subsec_nanos()),
        Err(_) => (0, 0),
    }
}
fn system_time_from_parts(secs: u64, nanos: u32) -> SystemTime {
    UNIX_EPOCH + Duration::new(secs, nanos.min(999_999_999))
}

fn encode_snapshot(index: &DiskIndex, files: u64) -> Vec<u8> {
    let mut entries: Vec<&IndexEntry> = index.entries.values().collect();
    entries.sort_unstable_by_key(|e| (e.is_snap, e.hash));
    let mut payload = Vec::with_capacity(entries.len() * SNAPSHOT_ENTRY_LEN);
    for entry in entries {
        let mut b = [0u8; SNAPSHOT_ENTRY_LEN];
        b[0] = entry.is_snap as u8;
        put_u64(&mut b, 1, entry.hash);
        put_u64(&mut b, 9, entry.parent_hash);
        put_u32(&mut b, 17, entry.block_idx);
        b[21..23].copy_from_slice(&entry.block_len.to_le_bytes());
        put_u64(&mut b, 23, entry.len);
        let (secs, nanos) = system_time_parts(entry.mtime);
        put_u64(&mut b, 31, secs);
        put_u32(&mut b, 39, nanos);
        put_u64(&mut b, 43, entry.insert_seq);
        payload.extend_from_slice(&b);
    }
    let mut prefix = [0u8; SNAPSHOT_PREFIX_LEN];
    prefix[0..4].copy_from_slice(&SNAPSHOT_MAGIC);
    put_u32(&mut prefix, 4, INDEX_VERSION);
    prefix[8..24].copy_from_slice(&index.fingerprint.to_le_bytes());
    put_u64(&mut prefix, 24, index.next_seq);
    put_u64(&mut prefix, 32, index.entries.len() as u64);
    put_u64(&mut prefix, 40, files);
    let mut hasher = Xxh3::new();
    hasher.update(&prefix);
    hasher.update(&payload);
    let checksum = hasher.digest128();
    let mut out = Vec::with_capacity(SNAPSHOT_HEADER_LEN + payload.len());
    out.extend_from_slice(&prefix);
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&payload);
    out
}

struct LoadedSnapshot {
    entries: FxHashMap<(bool, u64), IndexEntry>,
    next_seq: u64,
    files: u64,
}

fn decode_snapshot(
    bytes: &[u8],
    ns_dir: &Path,
    fingerprint: u128,
) -> Result<LoadedSnapshot, String> {
    if bytes.len() < SNAPSHOT_HEADER_LEN {
        return Err(format!("snapshot truncated ({} bytes)", bytes.len()));
    }
    if bytes[0..4] != SNAPSHOT_MAGIC {
        return Err("snapshot magic mismatch".to_string());
    }
    let version = u32_at(bytes, 4);
    if version != INDEX_VERSION {
        return Err(format!("snapshot version {version} != {INDEX_VERSION}"));
    }
    if u128_at(bytes, 8) != fingerprint {
        return Err("snapshot fingerprint mismatch".to_string());
    }
    let next_seq = u64_at(bytes, 24);
    let entry_count = u64_at(bytes, 32);
    let files = u64_at(bytes, 40);
    let checksum = u128_at(bytes, 48);
    let payload = &bytes[SNAPSHOT_HEADER_LEN..];
    let expected_len = (entry_count as usize)
        .checked_mul(SNAPSHOT_ENTRY_LEN)
        .ok_or_else(|| "snapshot entry count overflow".to_string())?;
    if payload.len() != expected_len {
        return Err(format!(
            "snapshot payload length {} != expected {}",
            payload.len(),
            expected_len
        ));
    }
    let mut hasher = Xxh3::new();
    hasher.update(&bytes[..SNAPSHOT_PREFIX_LEN]);
    hasher.update(payload);
    if hasher.digest128() != checksum {
        return Err("snapshot checksum mismatch".to_string());
    }
    let mut entries = FxHashMap::default();
    for chunk in payload.chunks_exact(SNAPSHOT_ENTRY_LEN) {
        let is_snap = match chunk[0] {
            0 => false,
            1 => true,
            other => return Err(format!("snapshot entry kind {other} invalid")),
        };
        let hash = u64_at(chunk, 1);
        let parent_hash = u64_at(chunk, 9);
        let block_idx = u32_at(chunk, 17);
        let block_len = u16::from_le_bytes(chunk[21..23].try_into().unwrap());
        let len = u64_at(chunk, 23);
        let mtime = system_time_from_parts(u64_at(chunk, 31), u32_at(chunk, 39));
        let insert_seq = u64_at(chunk, 43);
        let path = if is_snap { snap_path(ns_dir, hash) } else { page_path(ns_dir, hash) };
        entries.insert(
            (is_snap, hash),
            IndexEntry {
                path,
                is_snap,
                hash,
                parent_hash,
                block_idx,
                block_len,
                len,
                mtime,
                insert_seq,
            },
        );
    }
    Ok(LoadedSnapshot { entries, next_seq, files })
}

fn encode_journal_header(fingerprint: u128) -> [u8; JOURNAL_HEADER_LEN] {
    let mut header = [0u8; JOURNAL_HEADER_LEN];
    header[0..4].copy_from_slice(&JOURNAL_MAGIC);
    put_u32(&mut header, 4, INDEX_VERSION);
    header[8..24].copy_from_slice(&fingerprint.to_le_bytes());
    header
}

fn encode_journal_record(
    op: u8,
    is_snap: bool,
    hash: u64,
    parent_hash: u64,
    block_idx: u32,
    block_len: u16,
    len: u64,
    mtime: SystemTime,
    insert_seq: u64,
) -> [u8; JOURNAL_RECORD_LEN] {
    let mut r = [0u8; JOURNAL_RECORD_LEN];
    r[0..4].copy_from_slice(&RECORD_MAGIC);
    put_u32(&mut r, 4, INDEX_VERSION);
    r[8] = op;
    r[9] = is_snap as u8;
    put_u64(&mut r, 10, hash);
    put_u64(&mut r, 18, parent_hash);
    put_u32(&mut r, 26, block_idx);
    r[30..32].copy_from_slice(&block_len.to_le_bytes());
    put_u64(&mut r, 32, len);
    let (secs, nanos) = system_time_parts(mtime);
    put_u64(&mut r, 40, secs);
    put_u32(&mut r, 48, nanos);
    put_u64(&mut r, 52, insert_seq);
    let checksum = xxh3_128(&r[..JOURNAL_RECORD_PREFIX_LEN]);
    r[60..76].copy_from_slice(&checksum.to_le_bytes());
    r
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

fn replay_journal_file(
    ns_dir: &Path,
    fingerprint: u128,
    snapshot: &mut LoadedSnapshot,
) -> Result<u64, String> {
    let path = ns_dir.join(INDEX_JOURNAL_NAME);
    let bytes = match fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("reading journal: {e}")),
    };
    if bytes.len() < JOURNAL_HEADER_LEN {
        return Err(format!("journal truncated before header ({} bytes)", bytes.len()));
    }
    if bytes[0..4] != JOURNAL_MAGIC {
        return Err("journal magic mismatch".to_string());
    }
    let version = u32_at(&bytes, 4);
    if version != INDEX_VERSION {
        return Err(format!("journal version {version} != {INDEX_VERSION}"));
    }
    if u128_at(&bytes, 8) != fingerprint {
        return Err("journal fingerprint mismatch".to_string());
    }
    let mut offset = JOURNAL_HEADER_LEN;
    let mut records = 0u64;
    while offset < bytes.len() {
        if bytes.len() - offset < JOURNAL_RECORD_LEN {
            tracing::warn!(
                trailing_bytes = bytes.len() - offset,
                "ignoring partial disk KV index journal tail"
            );
            break;
        }
        let rec = &bytes[offset..offset + JOURNAL_RECORD_LEN];
        if rec[0..4] != RECORD_MAGIC {
            return Err("journal record magic mismatch".to_string());
        }
        if u32_at(rec, 4) != INDEX_VERSION {
            return Err("journal record version mismatch".to_string());
        }
        if u128_at(rec, 60) != xxh3_128(&rec[..JOURNAL_RECORD_PREFIX_LEN]) {
            return Err("journal record checksum mismatch".to_string());
        }
        let op = rec[8];
        let is_snap = match rec[9] {
            0 => false,
            1 => true,
            other => return Err(format!("journal record kind {other} invalid")),
        };
        let hash = u64_at(rec, 10);
        match op {
            OP_UPSERT => {
                let insert_seq = u64_at(rec, 52);
                let path =
                    if is_snap { snap_path(ns_dir, hash) } else { page_path(ns_dir, hash) };
                snapshot.entries.insert(
                    (is_snap, hash),
                    IndexEntry {
                        path,
                        is_snap,
                        hash,
                        parent_hash: u64_at(rec, 18),
                        block_idx: u32_at(rec, 26),
                        block_len: u16::from_le_bytes(rec[30..32].try_into().unwrap()),
                        len: u64_at(rec, 32),
                        mtime: system_time_from_parts(u64_at(rec, 40), u32_at(rec, 48)),
                        insert_seq,
                    },
                );
                snapshot.next_seq = snapshot.next_seq.max(insert_seq.saturating_add(1));
            }
            OP_REMOVE => {
                snapshot.entries.remove(&(is_snap, hash));
            }
            OP_TOUCH => {
                if let Some(entry) = snapshot.entries.get_mut(&(is_snap, hash)) {
                    entry.mtime = system_time_from_parts(u64_at(rec, 40), u32_at(rec, 48));
                }
            }
            other => return Err(format!("journal record op {other} invalid")),
        }
        records += 1;
        offset += JOURNAL_RECORD_LEN;
    }
    Ok(records)
}

fn persist_snapshot(ns_dir: &Path, index: &DiskIndex, files: u64) -> io::Result<()> {
    let bytes = encode_snapshot(index, files);
    let tmp = tempfile::Builder::new().prefix(".tmp-").tempfile_in(ns_dir)?;
    tmp.as_file().write_all(&bytes)?;
    tmp.as_file().flush()?;
    tmp.persist(ns_dir.join(INDEX_SNAPSHOT_NAME)).map_err(io::Error::other)?;
    Ok(())
}

fn persist_journal_header(ns_dir: &Path, fingerprint: u128) -> io::Result<()> {
    let header = encode_journal_header(fingerprint);
    let tmp = tempfile::Builder::new().prefix(".tmp-").tempfile_in(ns_dir)?;
    tmp.as_file().write_all(&header)?;
    tmp.as_file().flush()?;
    tmp.persist(ns_dir.join(INDEX_JOURNAL_NAME)).map_err(io::Error::other)?;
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

struct ScanResult {
    blocks: Vec<DiscoveredBlock>,
    snaps: Vec<u64>,
    used: u64,
    index: DiskIndex,
    checked: u64,
    accepted: u64,
    purged: u64,
}

enum Probe {
    Accept(super::disk_tier::RecordHeader),
    Purge,
    Skip,
}

/// Single-read header validation for one record file: accept a matching v2
/// header, purge a recognizable other-version header, skip anything else.
fn probe_record(file: &File, md_len: u64, expected_hash: u64, kind: DiskRecordKind) -> Probe {
    let mut hdr = [0u8; HEADER_LEN];
    if read_at_exact(file, &mut hdr, 0).is_err() {
        let mut prefix = [0u8; 8];
        if read_at_exact(file, &mut prefix, 0).is_err() || prefix[0..4] != FGKV_MAGIC {
            return Probe::Skip;
        }
        if u32::from_le_bytes(prefix[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
            return Probe::Purge;
        }
        return Probe::Skip;
    }
    if hdr[0..4] != FGKV_MAGIC {
        return Probe::Skip;
    }
    if u32::from_le_bytes(hdr[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
        return Probe::Purge;
    }
    let Some(header) = parse_header(&hdr) else { return Probe::Skip };
    if header.kind != kind
        || header.hash != expected_hash
        || md_len != HEADER_LEN as u64 + header.payload_len as u64
    {
        return Probe::Skip;
    }
    Probe::Accept(header)
}

fn parse_record_name(name: &str) -> Option<(u64, DiskRecordKind)> {
    let (hex, kind) = if let Some(h) = name.strip_prefix("blk_").and_then(|s| s.strip_suffix(".fgkv")) {
        (h, DiskRecordKind::Page)
    } else {
        let h = name.strip_prefix("snp_").and_then(|s| s.strip_suffix(".fgsnp"))?;
        (h, DiskRecordKind::SwaSnap)
    };
    if hex.len() != 16 {
        return None;
    }
    Some((u64::from_str_radix(hex, 16).ok()?, kind))
}

#[derive(Default)]
struct ReconcileStats {
    checked: u64,
    missing: u64,
    size_mismatch: u64,
    extra_accepted: u64,
    purged: u64,
}

/// Reconcile a loaded index against the namespace directory without opening
/// any already-indexed record: indexed files are checked by directory entry
/// metadata only; unindexed files get one header read (valid v2 records are
/// added, foreign versions are purged); indexed names absent from the
/// directory are dropped and never resurrected.
fn reconcile_warm_index(ns_dir: &Path, index: &mut DiskIndex) -> Result<ReconcileStats, String> {
    let dir_entries = fs::read_dir(ns_dir).map_err(|e| format!("reading namespace dir: {e}"))?;
    let mut seen: FxHashSet<(bool, u64)> = FxHashSet::default();
    let mut stats = ReconcileStats::default();
    for entry in dir_entries.flatten() {
        stats.checked += 1;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") {
            let _ = fs::remove_file(&path);
            continue;
        }
        let Some((hash, kind)) = parse_record_name(&name) else { continue };
        let is_snap = kind == DiskRecordKind::SwaSnap;
        let key = (is_snap, hash);
        seen.insert(key);
        if let Some(existing) = index.entries.get(&key) {
            match entry.metadata() {
                Ok(md) if md.len() == existing.len => {}
                Ok(_) => {
                    index.entries.remove(&key);
                    stats.size_mismatch += 1;
                }
                Err(_) => {
                    index.entries.remove(&key);
                    stats.missing += 1;
                }
            }
            continue;
        }
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if is_transient_io(&e) => continue,
            Err(_) => continue,
        };
        let Ok(md) = entry.metadata() else { continue };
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
                    insert_seq,
                });
                stats.extra_accepted += 1;
            }
            Probe::Purge => {
                let _ = fs::remove_file(&path);
                stats.purged += 1;
            }
            Probe::Skip => {}
        }
    }
    let before = index.entries.len();
    index.entries.retain(|key, _| seen.contains(key));
    stats.missing += (before - index.entries.len()) as u64;
    Ok(stats)
}

/// Header-only rescan: invalid/truncated entries are skipped, stale `.tmp-*`
/// files are removed, and files from any other format version are unlinked
/// (logged once, aggregated) and excluded.
fn scan_namespace(ns_dir: &Path, fingerprint: u128) -> ScanResult {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    let mut used = 0u64;
    let mut index = DiskIndex::new(fingerprint);
    let mut purged: u64 = 0;
    let (mut checked, mut accepted) = (0u64, 0u64);
    let (started, mut last_progress) = (Instant::now(), Instant::now());
    let Ok(entries) = fs::read_dir(ns_dir) else {
        return ScanResult { blocks, snaps, used, index, checked, accepted, purged };
    };
    tracing::info!(dir = %ns_dir.display(), "scanning disk KV namespace");
    for entry in entries.flatten() {
        checked += 1;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") {
            let _ = fs::remove_file(&path);
            continue;
        }
        let Some((hash, kind)) = parse_record_name(&name) else { continue };
        count_test_record_open();
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if is_transient_io(&e) => continue, // NTFS lock: retry next open, never purge
            Err(_) => continue,
        };
        let Ok(md) = entry.metadata() else { continue };
        let header = match probe_record(&file, md.len(), hash, kind) {
            Probe::Accept(header) => header,
            Probe::Purge => {
                let _ = fs::remove_file(&path);
                purged += 1;
                continue;
            }
            Probe::Skip => continue,
        };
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
            mtime: md.modified().unwrap_or(UNIX_EPOCH),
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
                elapsed_ms = started.elapsed().as_millis() as u64,
                "disk KV namespace scan progress"
            );
            last_progress = Instant::now();
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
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
        used_bytes = used,
        blocks = blocks.len(),
        snaps = snaps.len(),
        elapsed_ms = started.elapsed().as_millis() as u64,
        "disk KV namespace scan complete"
    );
    ScanResult { blocks, snaps, used, index, checked, accepted, purged }
}

/// Load the persistent namespace index or fall back to a full header scan,
/// then persist a fresh snapshot and empty journal for the next warm start.
pub(super) fn open_namespace_index(
    ns_dir: &Path,
    fingerprint: u128,
) -> (Vec<DiscoveredBlock>, Vec<u64>, u64, DiskIndex) {
    let started = Instant::now();
    tracing::info!(
        namespace = %ns_dir.display(),
        fingerprint = %fingerprint_hex(fingerprint),
        "opening disk KV namespace"
    );
    let mut source = "index";
    let mut journal_records = 0u64;
    let mut fallback_reason: Option<String> = None;
    let mut files = 0u64;
    let mut purged = 0u64;
    let loaded = match load_snapshot_file(ns_dir, fingerprint) {
        Ok(Some(mut snapshot)) => {
            files = snapshot.files;
            match replay_journal_file(ns_dir, fingerprint, &mut snapshot) {
                Ok(records) => {
                    journal_records = records;
                    Some(snapshot)
                }
                Err(reason) => {
                    fallback_reason = Some(format!("journal: {reason}"));
                    None
                }
            }
        }
        Ok(None) => {
            source = "scan";
            None
        }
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
                files = stats.checked;
                purged = stats.purged;
                let used: u64 = index.entries.values().map(|e| e.len).sum();
                if stats.missing > 0 || stats.size_mismatch > 0 {
                    tracing::warn!(
                        namespace = %ns_dir.display(),
                        missing = stats.missing,
                        size_mismatch = stats.size_mismatch,
                        kept = index.entries.len(),
                        "disk KV index dropped missing or size-changed entries"
                    );
                }
                let (blocks, snaps) = blocks_from_index(&index);
                tracing::info!(
                    namespace = %ns_dir.display(),
                    source,
                    files,
                    snapshot_entries,
                    accepted = index.entries.len(),
                    dropped_missing = stats.missing,
                    dropped_size_mismatch = stats.size_mismatch,
                    extra_accepted = stats.extra_accepted,
                    purged = stats.purged,
                    indexed_bytes = used,
                    journal_records,
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    "disk KV namespace index loaded without opening indexed records"
                );
                let accepted = index.entries.len() as u64;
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
            (scanned.index, scanned.blocks, scanned.snaps, scanned.used, scanned.accepted)
        }
    };
    if let Err(e) = persist_snapshot(ns_dir, &index, files) {
        tracing::warn!(
            namespace = %ns_dir.display(),
            error = %e,
            "failed to persist disk KV index snapshot"
        );
    } else if let Err(e) = persist_journal_header(ns_dir, fingerprint) {
        tracing::warn!(
            namespace = %ns_dir.display(),
            error = %e,
            "failed to reset disk KV index journal"
        );
    }
    match open_journal_append(ns_dir) {
        Ok(file) => index.journal = Some(file),
        Err(e) => tracing::warn!(
            namespace = %ns_dir.display(),
            error = %e,
            "failed to open disk KV index journal for append"
        ),
    }
    tracing::info!(
        namespace = %ns_dir.display(),
        source,
        files,
        accepted,
        blocks = blocks.len(),
        snaps = snaps.len(),
        indexed_bytes = used,
        purged,
        elapsed_ms = started.elapsed().as_millis() as u64,
        ready = true,
        "disk KV namespace startup summary"
    );
    (blocks, snaps, used, index)
}

#[cfg(test)]
#[path = "disk_index_tests.rs"]
mod tests;
