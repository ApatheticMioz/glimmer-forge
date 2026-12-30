//! Disk tier for radix KV pages and SWA-only tail snapshots. Pure CPU / GPU-free.
//! One `glimmer-kv-disk` thread writes atomically; reads check in-flight maps first. Snaps are SWA-only — DFlash K/V never reach disk.
//!
//! Format v2 is a clean break (no v1 shim): the header carries `hash` and
//! its `xxh3_128` checksum covers the header prefix plus the payload, so
//! tampering with `hash`, `parent_hash`, `block_idx`, `block_len`, or `kind`
//! fails verification. Files whose header version differs are purged on
//! scan. Free-space reserve breaches evict leaf-first from an in-memory
//! index, bounded by the computed deficit and by a shared-volume guard
//! that never wipes existing cache for a deficit it cannot cover.
use anyhow::{Context, Result};
use rustc_hash::FxHashMap;
use std::collections::{HashSet, VecDeque};
use std::ffi::c_int;
#[cfg(target_os = "linux")]
use std::ffi::c_char;
use std::fs::{self, File};
use std::io::{self, Write};
#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use xxhash_rust::xxh3::Xxh3;
pub const KV_DISK_FORMAT_VERSION: u32 = 2;
pub const HEADER_LEN: usize = 51;
const HEADER_PREFIX_LEN: usize = 35; // magic..payload_len; checksum follows
const FGKV_MAGIC: [u8; 4] = *b"FGKV";
const SAMPLE_LEN: usize = 1024 * 1024;
const QUEUE_CAPACITY: usize = 2048;
const DELETE_RETRY_CAPACITY: usize = 8192;
const FREE_SPACE_REFRESH_INTERVAL: Duration = Duration::from_secs(1);
pub const MAX_PENDING_BYTES: u64 = 256 * 1024 * 1024;
const MIN_FREE_FLOOR: u64 = 8u64 << 30;
const MIN_FREE_CEIL: u64 = 32u64 << 30;
const LOW_SPACE_WARN_INTERVAL: Duration = Duration::from_secs(60);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskRecordKind { Page, SwaSnap }
impl DiskRecordKind {
    fn as_u8(self) -> u8 { match self { Self::Page => 0, Self::SwaSnap => 1 } }
    fn from_u8(v: u8) -> Option<Self> { match v { 0 => Some(Self::Page), 1 => Some(Self::SwaSnap), _ => None } }
}
fn kind_index(is_snap: bool) -> usize { if is_snap { 1 } else { 0 } }
/// Why a write was dropped, or why an eviction was charged. `QueueFullJobs`
/// is the bounded job channel being full; `QueueFullBytes` is the
/// `MAX_PENDING_BYTES` pending-byte budget being exceeded. The two are
/// distinct so job-count pressure is never conflated with byte pressure.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiskDropReason { LowSpace, CapFull, Oversize, IoError, QueueFullJobs, QueueFullBytes, Closed }
impl DiskDropReason {
    #[allow(dead_code)] // Wave 1B surfaces these names in acks / metrics.
    pub fn as_str(self) -> &'static str {
        match self { Self::LowSpace => "low_space", Self::CapFull => "cap_full", Self::Oversize => "oversize", Self::IoError => "io_error", Self::QueueFullJobs => "queue_full_jobs", Self::QueueFullBytes => "queue_full_bytes", Self::Closed => "closed" }
    }
    pub fn as_index(self) -> usize { match self { Self::LowSpace => 0, Self::CapFull => 1, Self::Oversize => 2, Self::IoError => 3, Self::QueueFullJobs => 4, Self::QueueFullBytes => 5, Self::Closed => 6 } }
    pub fn is_unrecoverable(self) -> bool { matches!(self, Self::Oversize | Self::Closed | Self::IoError) }
    pub const COUNT: usize = 7;
}
/// Per-call outcome when a tracked page enqueue does not enter the writer queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnqueueSkip { Duplicate, Transient(DiskDropReason), Unrecoverable(DiskDropReason) }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskAckOutcome { Committed, Dropped(DiskDropReason), Evicted }
/// Completion record for one tracked write (`gen` from `*_tracked`) or an
/// eviction / explicit delete (`gen == 0`, no tracked job).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskAck { pub gen: u64, pub is_snap: bool, pub hash: u64, pub outcome: DiskAckOutcome }
/// Per-reason, per-kind drop counts, indexed `[reason][kind]` where kind
/// is `0 = page`, `1 = snap` and reasons follow `DiskDropReason::as_index`.
#[allow(dead_code)] // Consumed by Wave 1B via `RadixKvManager` snapshot accessors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskDropCounts { pub by_reason: [[u64; 2]; DiskDropReason::COUNT] }
#[allow(dead_code)]
impl DiskDropCounts {
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 { self.by_reason[reason.as_index()][kind_index(is_snap)] }
    pub fn total(&self) -> u64 { self.by_reason.iter().flatten().sum() }
}
/// Per-reason, per-kind eviction counts, indexed `[reason][kind]` like
/// `DiskDropCounts`. Evictions (`LowSpace` / `CapFull` victims chosen by
/// `evict_one`) are counted here only: they are not incoming drops and
/// never increment `dropped` / `drop_counts`.
#[allow(dead_code)] // Consumed by Batch 2 via `DiskKvTier::evictions_by_reason` / `stats`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiskEvictionCounts { pub by_reason: [[u64; 2]; DiskDropReason::COUNT] }
#[allow(dead_code)]
impl DiskEvictionCounts {
    pub fn get(&self, reason: DiskDropReason, is_snap: bool) -> u64 { self.by_reason[reason.as_index()][kind_index(is_snap)] }
    pub fn get_reason(&self, reason: DiskDropReason) -> u64 { self.by_reason[reason.as_index()].iter().sum() }
    pub fn total(&self) -> u64 { self.by_reason.iter().flatten().sum() }
}
/// Point-in-time snapshot of every `DiskKvTier` gauge/counter, including
/// the pre-existing fields plus `pending_jobs`, `pending_bytes`,
/// `dropped_duplicate` and `evictions_by_reason`.
#[allow(dead_code)] // Consumed by Batch 2 via `DiskKvTier::stats`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiskTierStats {
    pub writes: u64, pub restores: u64, pub errors: u64, pub evictions: u64, pub dropped: u64,
    pub used_bytes: u64, pub pending_jobs: u64, pub pending_bytes: u64, pub dropped_duplicate: u64,
    pub free_bytes: u64, pub reserve_bytes: u64, pub drop_counts: DiskDropCounts,
    pub evictions_by_reason: DiskEvictionCounts, pub last_drop_reason: Option<DiskDropReason>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError { Transient, Corrupt }
impl ReadError {
    #[allow(dead_code)] // Wave 1B branches on this distinction.
    pub fn is_transient(self) -> bool { matches!(self, Self::Transient) }
}
/// Outcome of a disk-tier read: a hit, a definite miss, or a transient
/// lock / permission failure that must never be treated as corruption.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DiskRead {
    Hit(Vec<u8>),
    Miss,
    Transient,
}
/// Windows sharing/lock violations surface as raw OS errors 32/33; other
/// OSes use the `PermissionDenied` / `WouldBlock` kinds.
fn is_transient_io(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::PermissionDenied | io::ErrorKind::WouldBlock)
        || matches!(e.raw_os_error(), Some(32) | Some(33))
}
pub struct LayoutFingerprintInputs<'a> {
    pub model_path: &'a Path,
    pub n_global_layers: usize,
    pub n_swa_layers: usize,
    pub swa_kv_type: &'a str,
    pub swa_window: usize,
    pub loras: &'a [(String, f32)],
}
pub fn fingerprint_hex(fingerprint: u128) -> String { format!("{fingerprint:032x}") }
fn read_at_exact(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        #[cfg(windows)]
        let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
        #[cfg(unix)]
        let n = file.read_at(&mut buf[done..], offset + done as u64)?;
        if n == 0 { return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short positional read")); }
        done += n;
    }
    Ok(())
}
/// Layout identity: file length plus 1 MiB positional samples at start, middle
/// and end (no mmap), hashed with every layout field. LoRAs are sorted by
/// name/scale so input order does not change the fingerprint.
pub fn compute_layout_fingerprint(inp: &LayoutFingerprintInputs<'_>) -> Result<u128> {
    let file = File::open(inp.model_path).with_context(|| format!("opening {}", inp.model_path.display()))?;
    let len = file.metadata()?.len();
    let sample_len = SAMPLE_LEN.min(len as usize);
    let last = len.saturating_sub(sample_len as u64);
    let mut hasher = Xxh3::new();
    hasher.update(b"FGKV-layout-v1\0");
    hasher.update(&KV_DISK_FORMAT_VERSION.to_le_bytes());
    hasher.update(&len.to_le_bytes());
    for offset in [0u64, last / 2, last] {
        let mut buf = vec![0u8; sample_len];
        read_at_exact(&file, &mut buf, offset)?;
        hasher.update(&buf);
    }
    hasher.update(&(inp.n_global_layers as u64).to_le_bytes());
    hasher.update(&(inp.n_swa_layers as u64).to_le_bytes());
    hasher.update(&(inp.swa_window as u64).to_le_bytes());
    hasher.update(&(inp.swa_kv_type.len() as u64).to_le_bytes());
    hasher.update(inp.swa_kv_type.as_bytes());
    let mut loras: Vec<(&str, u32)> = inp.loras.iter().map(|(n, s)| (n.as_str(), s.to_bits())).collect();
    loras.sort_unstable();
    hasher.update(&(loras.len() as u64).to_le_bytes());
    for &(name, bits) in &loras {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(&bits.to_le_bytes());
    }
    Ok(hasher.digest128())
}
pub trait FreeSpaceProvider: Send + Sync {
    fn volume_space(&self, path: &Path) -> Option<(u64, u64)>;
    /// Called by the writer after an eviction actually unlinks a record.
    /// Test providers track reclaimed bytes here so their `free` grows
    /// like a real volume; the OS provider ignores it.
    fn on_reclaimed(&self, _bytes: u64) {}
}
/// 1/16 of the volume, clamped to [8 GiB, 32 GiB].
pub fn min_free_bytes(total_bytes: u64) -> u64 { (total_bytes / 16).clamp(MIN_FREE_FLOOR, MIN_FREE_CEIL) }
#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetDiskFreeSpaceExW(lp_directory_name: *const u16, lp_free_bytes_available: *mut u64, lp_total_number_of_bytes: *mut u64, lp_total_number_of_free_bytes: *mut u64) -> c_int;
}
#[cfg(target_os = "linux")]
#[repr(C)]
struct StatVfs { f_bsize: u64, f_frsize: u64, f_blocks: u64, f_bfree: u64, f_bavail: u64, _rest: [u8; 128] }
#[cfg(target_os = "linux")]
extern "C" { fn statvfs(path: *const c_char, buf: *mut StatVfs) -> c_int; }
#[cfg(target_os = "linux")]
fn linux_volume_space(path: &Path) -> Option<(u64, u64)> {
    let c_path = std::ffi::CString::new(std::os::unix::ffi::OsStrExt::as_bytes(path.as_os_str())).ok()?;
    let mut st: StatVfs = unsafe { std::mem::zeroed() };
    if unsafe { statvfs(c_path.as_ptr(), &mut st) } != 0 { return None; }
    Some((st.f_bavail.saturating_mul(st.f_frsize), st.f_blocks.saturating_mul(st.f_frsize)))
}
pub struct OsFreeSpaceProvider;
impl FreeSpaceProvider for OsFreeSpaceProvider {
    fn volume_space(&self, path: &Path) -> Option<(u64, u64)> {
        #[cfg(windows)]
        {
            let wide: Vec<u16> = path.to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
            let (mut free, mut total) = (0u64, 0u64);
            let rc = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut free, &mut total, std::ptr::null_mut()) };
            if rc != 0 { Some((free, total)) } else { None }
        }
        #[cfg(target_os = "linux")]
        { linux_volume_space(path) }
        #[cfg(not(any(windows, target_os = "linux")))]
        { let _ = path; None }
    }
}
// Header v2 layout (51 bytes): magic[4] version u32 kind u8 hash u64
// parent_hash u64 block_idx u32 block_len u16 payload_len u32 checksum u128.
// The checksum covers header[0..35] || payload.
struct RecordHeader { version: u32, kind: DiskRecordKind, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload_len: u32, checksum: u128 }
fn header_checksum(prefix: &[u8; HEADER_PREFIX_LEN], payload: &[u8]) -> u128 {
    let mut h = Xxh3::new(); h.update(prefix); h.update(payload); h.digest128()
}
fn encode_header(kind: DiskRecordKind, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: &[u8]) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[0..4].copy_from_slice(&FGKV_MAGIC);
    h[4..8].copy_from_slice(&KV_DISK_FORMAT_VERSION.to_le_bytes());
    h[8] = kind.as_u8();
    h[9..17].copy_from_slice(&hash.to_le_bytes());
    h[17..25].copy_from_slice(&parent_hash.to_le_bytes());
    h[25..29].copy_from_slice(&block_idx.to_le_bytes());
    h[29..31].copy_from_slice(&block_len.to_le_bytes());
    h[31..35].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    let prefix: [u8; HEADER_PREFIX_LEN] = h[..HEADER_PREFIX_LEN].try_into().unwrap();
    h[35..51].copy_from_slice(&header_checksum(&prefix, payload).to_le_bytes());
    h
}
fn parse_header(bytes: &[u8; HEADER_LEN]) -> Option<RecordHeader> {
    if bytes[0..4] != FGKV_MAGIC { return None; }
    Some(RecordHeader {
        version: u32::from_le_bytes(bytes[4..8].try_into().ok()?),
        kind: DiskRecordKind::from_u8(bytes[8])?,
        hash: u64::from_le_bytes(bytes[9..17].try_into().ok()?),
        parent_hash: u64::from_le_bytes(bytes[17..25].try_into().ok()?),
        block_idx: u32::from_le_bytes(bytes[25..29].try_into().ok()?),
        block_len: u16::from_le_bytes(bytes[29..31].try_into().ok()?),
        payload_len: u32::from_le_bytes(bytes[31..35].try_into().ok()?),
        checksum: u128::from_le_bytes(bytes[35..51].try_into().ok()?),
    })
}
fn page_path(ns_dir: &Path, hash: u64) -> PathBuf { ns_dir.join(format!("blk_{hash:016x}.fgkv")) }
fn snap_path(ns_dir: &Path, hash: u64) -> PathBuf { ns_dir.join(format!("snp_{hash:016x}.fgsnp")) }
#[derive(Clone, Debug)]
enum WriteJob {
    Page { gen: u64, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]> },
    Snap { gen: u64, hash: u64, block_idx: u32, payload: Arc<[u8]> },
    Delete { is_snap: bool, hash: u64 },
}
impl WriteJob {
    fn gen(&self) -> u64 { match self { Self::Page { gen, .. } | Self::Snap { gen, .. } => *gen, Self::Delete { .. } => 0 } }
    fn hash(&self) -> u64 { match self { Self::Page { hash, .. } | Self::Snap { hash, .. } | Self::Delete { hash, .. } => *hash } }
    fn is_snap(&self) -> bool { matches!(self, Self::Snap { .. } | Self::Delete { is_snap: true, .. }) }
    fn is_delete(&self) -> bool { matches!(self, Self::Delete { .. }) }
    fn payload(&self) -> &[u8] { match self { Self::Page { payload, .. } | Self::Snap { payload, .. } => payload, Self::Delete { .. } => &[] } }
    fn block_idx(&self) -> u32 { match self { Self::Page { block_idx, .. } | Self::Snap { block_idx, .. } => *block_idx, Self::Delete { .. } => 0 } }
    fn record_len(&self) -> usize { HEADER_LEN + self.payload().len() }
    fn final_path(&self, ns_dir: &Path) -> PathBuf { if self.is_snap() { snap_path(ns_dir, self.hash()) } else { page_path(ns_dir, self.hash()) } }
    fn header(&self) -> [u8; HEADER_LEN] {
        match self {
            Self::Page { hash, parent_hash, block_idx, block_len, payload, .. } => encode_header(DiskRecordKind::Page, *hash, *parent_hash, *block_idx, *block_len, payload),
            Self::Snap { hash, block_idx, payload, .. } => encode_header(DiskRecordKind::SwaSnap, *hash, 0, *block_idx, 0, payload),
            Self::Delete { .. } => unreachable!("delete jobs carry no record header"),
        }
    }
}
/// A delete that could not enter the main queue (`TrySendError::Full`).
/// Held in the bounded retry queue until the writer drains it, so a
/// full queue never silently orphans a deleted record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeleteOp { is_snap: bool, hash: u64 }
impl DeleteOp {
    fn into_write_job(self) -> WriteJob { WriteJob::Delete { is_snap: self.is_snap, hash: self.hash } }
}
fn write_record_atomic(ns_dir: &Path, final_path: &Path, header: &[u8; HEADER_LEN], payload: &[u8]) -> io::Result<()> {
    let tmp = tempfile::Builder::new().prefix(".tmp-").tempfile_in(ns_dir)?;
    tmp.as_file().write_all(header)?;
    tmp.as_file().write_all(payload)?;
    // KV records are disposable and checksum-protected (`xxh3_128`); a
    // per-page `sync_all()` throttles NTFS to ~50-150 pages/s and
    // overflows the bounded queue during large bursts. `flush()` before
    // the atomic rename is sufficient for the rename to be visible.
    tmp.as_file().flush()?;
    tmp.persist(final_path).map_err(io::Error::other)?;
    Ok(())
}
enum ReadOutcome { Found(Arc<[u8]>), Missing, Err(ReadError) }
fn read_record(path: &Path, expected_hash: u64, expected_len: usize, kind: DiskRecordKind) -> ReadOutcome {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return ReadOutcome::Missing,
        Err(e) if is_transient_io(&e) => return ReadOutcome::Err(ReadError::Transient),
        Err(_) => return ReadOutcome::Err(ReadError::Corrupt),
    };
    let mut hdr = [0u8; HEADER_LEN];
    if let Err(e) = read_at_exact(&file, &mut hdr, 0) {
        return ReadOutcome::Err(if is_transient_io(&e) { ReadError::Transient } else { ReadError::Corrupt });
    }
    let Some(header) = parse_header(&hdr) else { return ReadOutcome::Err(ReadError::Corrupt) };
    if header.version != KV_DISK_FORMAT_VERSION || header.kind != kind || header.hash != expected_hash || header.payload_len as usize != expected_len {
        return ReadOutcome::Err(ReadError::Corrupt);
    }
    let mut payload = vec![0u8; expected_len];
    if let Err(e) = read_at_exact(&file, &mut payload, HEADER_LEN as u64) {
        return ReadOutcome::Err(if is_transient_io(&e) { ReadError::Transient } else { ReadError::Corrupt });
    }
    let prefix: [u8; HEADER_PREFIX_LEN] = hdr[..HEADER_PREFIX_LEN].try_into().unwrap();
    if header_checksum(&prefix, &payload) != header.checksum { return ReadOutcome::Err(ReadError::Corrupt); }
    ReadOutcome::Found(payload.into())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveredBlock { pub hash: u64, pub parent_hash: u64, pub block_idx: u32, pub block_len: u16 }
#[derive(Clone, Debug)]
struct IndexEntry { path: PathBuf, is_snap: bool, hash: u64, block_idx: u32, len: u64, mtime: SystemTime, insert_seq: u64 }
struct DiskIndex { entries: FxHashMap<(bool, u64), IndexEntry>, next_seq: u64 }
impl DiskIndex {
    fn insert(&mut self, entry: IndexEntry) { self.entries.insert((entry.is_snap, entry.hash), entry); }
    fn take_seq(&mut self) -> u64 { let s = self.next_seq; self.next_seq += 1; s }
    /// LRU touch on a disk hit: refresh the in-memory `mtime` only (the
    /// on-disk file is untouched) so a hot record does not age out as
    /// the oldest candidate in `evict_one`.
    fn touch(&mut self, is_snap: bool, hash: u64) {
        if let Some(entry) = self.entries.get_mut(&(is_snap, hash)) { entry.mtime = SystemTime::now(); }
    }
}
/// Header-only rescan: invalid/truncated entries are skipped, stale `.tmp-*`
/// files are removed, and files from any other format version are unlinked
/// (logged once, aggregated) and excluded. Returns blocks, snap hashes,
/// used bytes, and the seeded writer index.
fn scan_namespace(ns_dir: &Path) -> (Vec<DiscoveredBlock>, Vec<u64>, u64, DiskIndex) {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    let mut used = 0u64;
    let mut index = DiskIndex { entries: FxHashMap::default(), next_seq: 1 };
    let mut purged: u64 = 0;
    let (mut checked, mut accepted) = (0u64, 0u64);
    let (started, mut last_progress) = (std::time::Instant::now(), std::time::Instant::now());
    let Ok(entries) = fs::read_dir(ns_dir) else { return (blocks, snaps, used, index) };
    tracing::info!(dir = %ns_dir.display(), "scanning disk KV namespace");
    for entry in entries.flatten() {
        checked += 1;
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") { let _ = fs::remove_file(&path); continue; }
        let (hex, kind) = if let Some(h) = name.strip_prefix("blk_").and_then(|s| s.strip_suffix(".fgkv")) {
            (h, DiskRecordKind::Page)
        } else if let Some(h) = name.strip_prefix("snp_").and_then(|s| s.strip_suffix(".fgsnp")) {
            (h, DiskRecordKind::SwaSnap)
        } else { continue };
        let Some(hash) = (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok()).flatten() else { continue };
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) if is_transient_io(&e) => continue, // NTFS lock: retry next open, never purge
            Err(_) => continue,
        };
        let Ok(md) = entry.metadata() else { continue };
        // One header read covers both the version prefix and the v2 header;
        // fall back to an 8-byte prefix read only for short/legacy files.
        let mut hdr = [0u8; HEADER_LEN];
        if read_at_exact(&file, &mut hdr, 0).is_err() {
            let mut prefix = [0u8; 8];
            if read_at_exact(&file, &mut prefix, 0).is_err() || prefix[0..4] != FGKV_MAGIC { continue; }
            if u32::from_le_bytes(prefix[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
                let _ = fs::remove_file(&path); purged += 1;
            }
            continue;
        }
        if hdr[0..4] != FGKV_MAGIC { continue; }
        if u32::from_le_bytes(hdr[4..8].try_into().unwrap()) != KV_DISK_FORMAT_VERSION {
            let _ = fs::remove_file(&path); purged += 1; continue;
        }
        let Some(header) = parse_header(&hdr) else { continue };
        if header.kind != kind || header.hash != hash || md.len() != HEADER_LEN as u64 + header.payload_len as u64 { continue; }
        used += md.len(); accepted += 1;
        let insert_seq = index.take_seq();
        index.insert(IndexEntry { path, is_snap: kind == DiskRecordKind::SwaSnap, hash, block_idx: header.block_idx, len: md.len(), mtime: md.modified().unwrap_or(UNIX_EPOCH), insert_seq });
        match kind {
            DiskRecordKind::Page => blocks.push(DiscoveredBlock { hash, parent_hash: header.parent_hash, block_idx: header.block_idx, block_len: header.block_len }),
            DiskRecordKind::SwaSnap => snaps.push(hash),
        }
        if checked.is_multiple_of(4096) && last_progress.elapsed().as_secs() >= 2 {
            tracing::info!(dir = %ns_dir.display(), checked, accepted, purged, elapsed_ms = started.elapsed().as_millis() as u64, "disk KV namespace scan progress");
            last_progress = std::time::Instant::now();
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
    if purged > 0 { tracing::info!(dir = %ns_dir.display(), purged, "purged disk KV files with unsupported format version"); }
    tracing::info!(dir = %ns_dir.display(), checked, accepted, purged, used_bytes = used, blocks = blocks.len(), snaps = snaps.len(), elapsed_ms = started.elapsed().as_millis() as u64, "disk KV namespace scan complete");
    (blocks, snaps, used, index)
}
fn lock_map<'a, K, V>(map: &'a Mutex<FxHashMap<K, V>>) -> MutexGuard<'a, FxHashMap<K, V>> where K: Eq + std::hash::Hash {
    map.lock().unwrap_or_else(|e| e.into_inner())
}
fn lock_index<'a>(index: &'a Mutex<DiskIndex>) -> MutexGuard<'a, DiskIndex> { index.lock().unwrap_or_else(|e| e.into_inner()) }
fn lock_vec<'a, T>(v: &'a Mutex<Vec<T>>) -> MutexGuard<'a, Vec<T>> { v.lock().unwrap_or_else(|e| e.into_inner()) }
fn lock_opt<'a, T>(v: &'a Mutex<Option<T>>) -> MutexGuard<'a, Option<T>> { v.lock().unwrap_or_else(|e| e.into_inner()) }
fn lock_deque<'a>(q: &'a Mutex<VecDeque<DeleteOp>>) -> MutexGuard<'a, VecDeque<DeleteOp>> { q.lock().unwrap_or_else(|e| e.into_inner()) }
/// Generation-tagged in-flight payloads: `hash -> (gen, payload)`.
pub type InFlightMap = Arc<Mutex<FxHashMap<u64, (u64, Arc<[u8]>)>>>;
/// Remove an in-flight entry only when it still belongs to `gen`; a stale
/// writer finishing after a newer enqueue for the same hash must not evict
/// the newer payload (ABA guard).
fn remove_in_flight_gen(map: &InFlightMap, hash: u64, gen: u64) -> bool {
    let mut guard = lock_map(map);
    if guard.get(&hash).map(|(g, _)| *g) == Some(gen) { guard.remove(&hash); true } else { false }
}
fn atomic_sub_saturating(counter: &AtomicU64, value: u64) {
    loop {
        let cur = counter.load(Ordering::SeqCst);
        let target = cur.saturating_sub(value);
        if target == cur { return; }
        if counter.compare_exchange(cur, target, Ordering::SeqCst, Ordering::SeqCst).is_ok() { return; }
    }
}
fn update_used_bytes(used: &AtomicU64, old: u64, new_len: u64) {
    loop {
        let cur = used.load(Ordering::SeqCst);
        let target = cur.saturating_sub(old).saturating_add(new_len);
        if target == cur { return; }
        if used.compare_exchange(cur, target, Ordering::SeqCst, Ordering::SeqCst).is_ok() { return; }
    }
}
fn release_pending(pending: &AtomicU64, len: usize) { atomic_sub_saturating(pending, len as u64); }
fn should_warn(last: &mut Option<Instant>) -> bool {
    if last.is_none_or(|t| t.elapsed() >= LOW_SPACE_WARN_INTERVAL) { *last = Some(Instant::now()); true } else { false }
}
struct WriterCtx {
    ns_dir: PathBuf, max_bytes: u64, reserve_override: Option<u64>, provider: Arc<dyn FreeSpaceProvider>,
    pages: InFlightMap, snaps: InFlightMap, index: Arc<Mutex<DiskIndex>>,
    writes: Arc<AtomicU64>, errors: Arc<AtomicU64>, evictions: Arc<AtomicU64>, dropped: Arc<AtomicU64>, used_bytes: Arc<AtomicU64>,
    acks: Arc<Mutex<Vec<DiskAck>>>, 
    drop_counts: Arc<[AtomicU64; DiskDropReason::COUNT * 2]>,
    evictions_by_reason: Arc<[AtomicU64; DiskDropReason::COUNT * 2]>,
    last_drop_reason: Arc<Mutex<Option<DiskDropReason>>>,
    free_bytes: Arc<AtomicU64>, reserve_bytes: Arc<AtomicU64>, pending_bytes: Arc<AtomicU64>,
    pending_jobs: Arc<AtomicU64>, delete_retry: Arc<Mutex<VecDeque<DeleteOp>>>,
}
impl WriterCtx {
    fn effective_reserve(&self, total: u64) -> u64 { self.reserve_override.unwrap_or_else(|| min_free_bytes(total)) }
    fn push_ack(&self, gen: u64, is_snap: bool, hash: u64, outcome: DiskAckOutcome) {
        lock_vec(&self.acks).push(DiskAck { gen, is_snap, hash, outcome });
    }
    fn record_drop_reason(&self, reason: DiskDropReason, is_snap: bool) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
        self.drop_counts[reason.as_index() * 2 + kind_index(is_snap)].fetch_add(1, Ordering::SeqCst);
        *lock_opt(&self.last_drop_reason) = Some(reason);
    }
    /// Drop accounting for a write job. The ack comes first so a waiter
    /// on `dropped_count` observes it. When `preserve_existing`
    /// the prior on-disk file is still valid: emit a `Committed` ack for the
    /// tracked `gen` (never a destructive drop) so `pending_disk_*` /
    /// `PendingDisk` are promoted, not stranded.
    fn drop_job(&self, job: &WriteJob, reason: DiskDropReason, preserve_existing: bool) {
        if preserve_existing {
            self.push_ack(job.gen(), job.is_snap(), job.hash(), DiskAckOutcome::Committed);
            return;
        }
        self.push_ack(job.gen(), job.is_snap(), job.hash(), DiskAckOutcome::Dropped(reason));
        self.record_drop_reason(reason, job.is_snap());
    }
    fn evict_record(&self, entry: &IndexEntry, reason: DiskDropReason) {
        // Evictions are not incoming drops: charge only the dedicated
        // evictions-by-reason array, never `dropped` / `drop_counts`.
        self.push_ack(0, entry.is_snap, entry.hash, DiskAckOutcome::Evicted);
        self.evictions.fetch_add(1, Ordering::SeqCst);
        self.evictions_by_reason[reason.as_index() * 2 + kind_index(entry.is_snap)].fetch_add(1, Ordering::SeqCst);
    }
    fn finish_write_job(&self, job: &WriteJob) {
        if job.is_snap() { remove_in_flight_gen(&self.snaps, job.hash(), job.gen()); } else { remove_in_flight_gen(&self.pages, job.hash(), job.gen()); }
        atomic_sub_saturating(&self.pending_jobs, 1);
        release_pending(&self.pending_bytes, job.payload().len());
    }
    fn old_len_for(&self, job: &WriteJob) -> u64 {
        // Authoritative `DiskIndex` only: never fall back to `fs::metadata`.
        lock_index(&self.index).entries.get(&(job.is_snap(), job.hash())).map_or(0, |e| e.len)
    }
    fn remove_index_entry(&self, is_snap: bool, hash: u64) -> Option<IndexEntry> { lock_index(&self.index).entries.remove(&(is_snap, hash)) }
    fn index_upsert(&self, job: &WriteJob, len: u64) {
        let path = job.final_path(&self.ns_dir);
        let mtime = fs::metadata(&path).and_then(|m| m.modified()).unwrap_or_else(|_| SystemTime::now());
        let mut idx = lock_index(&self.index);
        let seq = idx.take_seq();
        idx.insert(IndexEntry { path, is_snap: job.is_snap(), hash: job.hash(), block_idx: job.block_idx(), len, mtime, insert_seq: seq });
    }
}
/// Evict the leaf-first victim from the in-memory index: deepest
/// `block_idx` DESC first (cold deep leaves always before shared roots),
/// then oldest `mtime` ASC, then earliest insertion, then largest hash.
/// In-flight hash sets are snapshotted once, outside the filter closure.
fn evict_one(ctx: &WriterCtx, exclude: &Path, reason: DiskDropReason) -> Option<u64> {
    let pages_in_flight: HashSet<u64> = lock_map(&ctx.pages).keys().copied().collect();
    let snaps_in_flight: HashSet<u64> = lock_map(&ctx.snaps).keys().copied().collect();
    let victim = {
        let idx = lock_index(&ctx.index);
        idx.entries.values().filter(|e| {
            e.path != exclude && !pages_in_flight.contains(&e.hash) && !snaps_in_flight.contains(&e.hash)
        }).min_by(|a, b| {
            b.block_idx.cmp(&a.block_idx).then_with(|| b.is_snap.cmp(&a.is_snap))
                .then_with(|| a.mtime.cmp(&b.mtime)).then_with(|| a.insert_seq.cmp(&b.insert_seq)).then_with(|| b.hash.cmp(&a.hash))
        }).cloned()?
    };
    ctx.remove_index_entry(victim.is_snap, victim.hash)?;
    match fs::remove_file(&victim.path) {
        Ok(()) => {
            atomic_sub_saturating(&ctx.used_bytes, victim.len);
            ctx.provider.on_reclaimed(victim.len);
            ctx.evict_record(&victim, reason);
            Some(victim.len)
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            // Already gone externally: reclaim the accounting, no drop signal.
            atomic_sub_saturating(&ctx.used_bytes, victim.len);
            ctx.provider.on_reclaimed(victim.len);
            Some(victim.len)
        }
        Err(_) => { lock_index(&ctx.index).insert(victim); None }
    }
}
fn handle_delete(ctx: &WriterCtx, job: &WriteJob) {
    atomic_sub_saturating(&ctx.pending_jobs, 1);
    let (is_snap, hash) = (job.is_snap(), job.hash());
    let path = job.final_path(&ctx.ns_dir);
    let entry = ctx.remove_index_entry(is_snap, hash);
    match fs::remove_file(&path) {
        Ok(()) => {
            // Subtract only from the authoritative index entry, never a
            // `fs::metadata` fallback.
            if let Some(entry) = entry {
                atomic_sub_saturating(&ctx.used_bytes, entry.len);
                ctx.provider.on_reclaimed(entry.len);
            }
            ctx.evictions.fetch_add(1, Ordering::SeqCst);
            ctx.push_ack(0, is_snap, hash, DiskAckOutcome::Evicted);
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            if let Some(entry) = entry {
                atomic_sub_saturating(&ctx.used_bytes, entry.len);
                ctx.provider.on_reclaimed(entry.len);
            }
            ctx.push_ack(0, is_snap, hash, DiskAckOutcome::Evicted);
        }
        Err(_) => {
            if let Some(entry) = entry { lock_index(&ctx.index).insert(entry); }
        }
    }
}
/// Drain deferred deletes whose hash is not currently in flight, preserving
/// ordering and keeping in-flight hashes queued until their write finishes.
fn drain_delete_retry(ctx: &WriterCtx) {
    let ops: Vec<DeleteOp> = lock_deque(&ctx.delete_retry).drain(..).collect();
    if ops.is_empty() { return; }
    let pages_if: HashSet<u64> = lock_map(&ctx.pages).keys().copied().collect();
    let snaps_if: HashSet<u64> = lock_map(&ctx.snaps).keys().copied().collect();
    let mut keep = Vec::new();
    for op in ops {
        let busy = if op.is_snap { snaps_if.contains(&op.hash) } else { pages_if.contains(&op.hash) };
        if busy { keep.push(op); } else { handle_delete(ctx, &op.into_write_job()); }
    }
    if !keep.is_empty() {
        let mut q = lock_deque(&ctx.delete_retry);
        for op in keep.into_iter().rev() { q.push_front(op); }
    }
}
fn writer_loop(rx: &mut Receiver<WriteJob>, ctx: &WriterCtx) {
    let mut last_warn: Option<Instant> = None;
    let mut next: Option<WriteJob> = None;
    loop {
        let job = match next.take() { Some(j) => j, None => match rx.recv() { Ok(j) => j, Err(_) => break } };
        process_writer_job(ctx, &job, &mut last_warn);
        match rx.try_recv() {
            Ok(j) => next = Some(j),
            Err(TryRecvError::Empty) => drain_delete_retry(ctx),
            Err(TryRecvError::Disconnected) => break,
        }
    }
    drain_delete_retry(ctx);
}
fn process_writer_job(ctx: &WriterCtx, job: &WriteJob, last_warn: &mut Option<Instant>) {
    if job.is_delete() { handle_delete(ctx, job); return; }
    let record_len = job.record_len();
    let final_path = job.final_path(&ctx.ns_dir);
    let old_len = ctx.old_len_for(job);
    let preserve_existing = old_len > 0 || final_path.is_file();
    if record_len as u64 > ctx.max_bytes {
        ctx.finish_write_job(job);
        ctx.drop_job(job, DiskDropReason::Oversize, preserve_existing);
        return;
    }
    let net_added = (record_len as u64).saturating_sub(old_len);
    if let Some((free, total)) = ctx.provider.volume_space(&ctx.ns_dir) {
        let reserve = ctx.effective_reserve(total);
        ctx.free_bytes.store(free, Ordering::SeqCst);
        ctx.reserve_bytes.store(reserve, Ordering::SeqCst);
        if free < reserve {
            let deficit = reserve.saturating_add(net_added).saturating_sub(free);
            if ctx.used_bytes.load(Ordering::SeqCst) < deficit {
                if should_warn(last_warn) {
                    tracing::warn!(free_mib = free >> 20, reserve_mib = reserve >> 20,
                        cache_used_mib = ctx.used_bytes.load(Ordering::SeqCst) >> 20, deficit_mib = deficit >> 20,
                        "disk KV reserve breach unwinnable: dropping write to preserve existing cache");
                }
                ctx.finish_write_job(job);
                ctx.drop_job(job, DiskDropReason::LowSpace, preserve_existing);
                return;
            }
            let mut evicted_bytes = 0u64;
            loop {
                if let Some((free_now, total_now)) = ctx.provider.volume_space(&ctx.ns_dir) {
                    let res_now = ctx.effective_reserve(total_now);
                    ctx.free_bytes.store(free_now, Ordering::SeqCst);
                    ctx.reserve_bytes.store(res_now, Ordering::SeqCst);
                    if free_now >= res_now.saturating_add(net_added) { break; }
                }
                if evicted_bytes >= deficit { break; }
                match evict_one(ctx, &final_path, DiskDropReason::LowSpace) { Some(len) => evicted_bytes += len, None => break }
            }
            let space_ok = match ctx.provider.volume_space(&ctx.ns_dir) {
                Some((free_now, total_now)) => {
                    let res_now = ctx.effective_reserve(total_now);
                    ctx.free_bytes.store(free_now, Ordering::SeqCst);
                    ctx.reserve_bytes.store(res_now, Ordering::SeqCst);
                    free_now >= res_now.saturating_add(net_added)
                }
                None => true,
            };
            if !space_ok {
                if should_warn(last_warn) {
                    tracing::warn!(free_mib = ctx.free_bytes.load(Ordering::SeqCst) >> 20,
                        reserve_mib = ctx.reserve_bytes.load(Ordering::SeqCst) >> 20,
                        cache_used_mib = ctx.used_bytes.load(Ordering::SeqCst) >> 20, deficit_mib = deficit >> 20,
                        "disk KV reserve breach not recovered after eviction: dropping write");
                }
                ctx.finish_write_job(job);
                ctx.drop_job(job, DiskDropReason::LowSpace, preserve_existing);
                return;
            }
        }
    }
    while ctx.used_bytes.load(Ordering::SeqCst).saturating_add(net_added) > ctx.max_bytes {
        if evict_one(ctx, &final_path, DiskDropReason::CapFull).is_none() { break; }
    }
    if ctx.used_bytes.load(Ordering::SeqCst).saturating_add(net_added) > ctx.max_bytes {
        ctx.finish_write_job(job);
        ctx.drop_job(job, DiskDropReason::CapFull, preserve_existing);
        return;
    }
    match write_record_atomic(&ctx.ns_dir, &final_path, &job.header(), job.payload()) {
        Ok(()) => {
            ctx.push_ack(job.gen(), job.is_snap(), job.hash(), DiskAckOutcome::Committed);
            update_used_bytes(&ctx.used_bytes, old_len, record_len as u64);
            ctx.index_upsert(job, record_len as u64);
            ctx.writes.fetch_add(1, Ordering::SeqCst);
        }
        Err(e) => {
            ctx.errors.fetch_add(1, Ordering::SeqCst);
            if should_warn(last_warn) { tracing::warn!(hash = job.hash(), is_snap = job.is_snap(), error = %e, "disk KV write failed"); }
            ctx.finish_write_job(job);
            if old_len == 0 && !final_path.is_file() { ctx.drop_job(job, DiskDropReason::IoError, false); }
            else { ctx.push_ack(job.gen(), job.is_snap(), job.hash(), DiskAckOutcome::Committed); }
            return;
        }
    }
    ctx.finish_write_job(job);
}
pub struct DiskKvTier {
    pub namespace_dir: PathBuf,
    pub in_flight_pages: InFlightMap, pub in_flight_snaps: InFlightMap,
    pub writes: Arc<AtomicU64>, pub restores: Arc<AtomicU64>, pub errors: Arc<AtomicU64>,
    pub evictions: Arc<AtomicU64>, pub dropped: Arc<AtomicU64>, pub used_bytes: Arc<AtomicU64>,
    acks: Arc<Mutex<Vec<DiskAck>>>,
    drop_counts: Arc<[AtomicU64; DiskDropReason::COUNT * 2]>,
    evictions_by_reason: Arc<[AtomicU64; DiskDropReason::COUNT * 2]>,
    dropped_duplicate: Arc<AtomicU64>,
    last_drop_reason: Arc<Mutex<Option<DiskDropReason>>>,
    free_bytes_gauge: Arc<AtomicU64>, reserve_bytes_gauge: Arc<AtomicU64>,
    pending_bytes: Arc<AtomicU64>, pending_jobs: Arc<AtomicU64>, next_gen: Arc<AtomicU64>,
    index: Arc<Mutex<DiskIndex>>,
    delete_retry: Arc<Mutex<VecDeque<DeleteOp>>>,
    provider: Arc<dyn FreeSpaceProvider>, reserve_override: Option<u64>,
    last_free_refresh: Mutex<Option<Instant>>,
    tx: Mutex<Option<SyncSender<WriteJob>>>,
    writer: Mutex<Option<JoinHandle<()>>>
}
// Tracked / ack / delete APIs are consumed by Wave 1B (`blocks.rs` /
// `restore.rs` migration); allow their temporary dead-code warnings here
// instead of weakening the crate-wide `-D warnings` gate.
#[allow(dead_code)]
impl DiskKvTier {
    pub fn open(root_dir: &Path, fingerprint: u128, max_bytes: u64) -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        Self::open_with_provider(root_dir, fingerprint, max_bytes, Arc::new(OsFreeSpaceProvider))
    }
    pub fn open_with_reserve(root_dir: &Path, fingerprint: u128, max_bytes: u64, reserve: Option<u64>) -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        Self::open_with_provider_and_reserve(root_dir, fingerprint, max_bytes, Arc::new(OsFreeSpaceProvider), reserve)
    }
    pub fn open_with_provider(root_dir: &Path, fingerprint: u128, max_bytes: u64, provider: Arc<dyn FreeSpaceProvider>)
        -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        Self::open_with_provider_and_reserve(root_dir, fingerprint, max_bytes, provider, None)
    }
    pub fn open_with_provider_and_reserve(root_dir: &Path, fingerprint: u128, max_bytes: u64, provider: Arc<dyn FreeSpaceProvider>, reserve: Option<u64>)
        -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        let ns_dir = root_dir.join(fingerprint_hex(fingerprint));
        fs::create_dir_all(&ns_dir).with_context(|| format!("creating disk KV namespace {}", ns_dir.display()))?;
        let (blocks, snaps, used, index) = scan_namespace(&ns_dir);
        let (tx, mut rx) = mpsc::sync_channel::<WriteJob>(QUEUE_CAPACITY);
        let pages: InFlightMap = Arc::new(Mutex::new(FxHashMap::default()));
        let snaps_map: InFlightMap = Arc::new(Mutex::new(FxHashMap::default()));
        let (writes, errors, evictions, dropped, restores) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let used_bytes = Arc::new(AtomicU64::new(used));
        let acks: Arc<Mutex<Vec<DiskAck>>> = Arc::new(Mutex::new(Vec::new()));
        let drop_counts: Arc<[AtomicU64; DiskDropReason::COUNT * 2]> =
            Arc::from([const { AtomicU64::new(0) }; DiskDropReason::COUNT * 2]);
        let evictions_by_reason: Arc<[AtomicU64; DiskDropReason::COUNT * 2]> =
            Arc::from([const { AtomicU64::new(0) }; DiskDropReason::COUNT * 2]);
        let dropped_duplicate = Arc::new(AtomicU64::new(0));
        let last_drop_reason: Arc<Mutex<Option<DiskDropReason>>> = Arc::new(Mutex::new(None));
        let free_bytes_gauge = Arc::new(AtomicU64::new(0));
        let reserve_bytes_gauge = Arc::new(AtomicU64::new(0));
        if let Some((free, total)) = provider.volume_space(&ns_dir) {
            free_bytes_gauge.store(free, Ordering::SeqCst);
            reserve_bytes_gauge.store(reserve.unwrap_or_else(|| min_free_bytes(total)), Ordering::SeqCst);
        }
        let pending_bytes = Arc::new(AtomicU64::new(0));
        let pending_jobs = Arc::new(AtomicU64::new(0));
        let delete_retry: Arc<Mutex<VecDeque<DeleteOp>>> = Arc::new(Mutex::new(VecDeque::new()));
        let next_gen = Arc::new(AtomicU64::new(1));
        let index = Arc::new(Mutex::new(index));
        let ctx = WriterCtx {
            ns_dir: ns_dir.clone(), max_bytes, reserve_override: reserve, provider: provider.clone(),
            pages: pages.clone(), snaps: snaps_map.clone(), index: index.clone(),
            writes: writes.clone(), errors: errors.clone(), evictions: evictions.clone(), dropped: dropped.clone(),
            used_bytes: used_bytes.clone(), acks: acks.clone(),
            drop_counts: drop_counts.clone(), evictions_by_reason: evictions_by_reason.clone(),
            last_drop_reason: last_drop_reason.clone(),
            free_bytes: free_bytes_gauge.clone(), reserve_bytes: reserve_bytes_gauge.clone(),
            pending_bytes: pending_bytes.clone(), pending_jobs: pending_jobs.clone(),
            delete_retry: delete_retry.clone(),
        };
        let handle = thread::Builder::new().name("glimmer-kv-disk".to_string())
            .spawn(move || writer_loop(&mut rx, &ctx)).context("spawning glimmer-kv-disk writer thread")?;
        Ok((Self { namespace_dir: ns_dir, in_flight_pages: pages, in_flight_snaps: snaps_map,
            writes, restores, errors, evictions, dropped, used_bytes, acks, drop_counts,
            evictions_by_reason, dropped_duplicate, last_drop_reason, free_bytes_gauge, reserve_bytes_gauge,
            pending_bytes, pending_jobs, next_gen, index, delete_retry, provider, reserve_override: reserve,
            last_free_refresh: Mutex::new(None),
            tx: Mutex::new(Some(tx)), writer: Mutex::new(Some(handle)) }, blocks, snaps))
    }
    fn note_drop_metrics_only(&self, reason: DiskDropReason, is_snap: bool) {
        self.dropped.fetch_add(1, Ordering::SeqCst);
        self.drop_counts[reason.as_index() * 2 + kind_index(is_snap)].fetch_add(1, Ordering::SeqCst);
        *lock_opt(&self.last_drop_reason) = Some(reason);
    }
    /// An enqueue rejected because its record is already durable on disk
    /// is not a loss: count only `dropped_duplicate`, never `dropped` or
    /// any `QueueFull*` drop counter, and emit no ack.
    fn note_duplicate(&self) { self.dropped_duplicate.fetch_add(1, Ordering::SeqCst); }
    fn note_drop(&self, reason: DiskDropReason, is_snap: bool, hash: u64, gen: Option<u64>) {
        if let Some(gen) = gen {
            lock_vec(&self.acks).push(DiskAck { gen, is_snap, hash, outcome: DiskAckOutcome::Dropped(reason) });
        }
        self.note_drop_metrics_only(reason, is_snap);
    }
    /// Monotonic count of writer-dropped incoming records (evictions are
    /// counted separately via `evictions` / `evictions_by_reason`).
    pub fn dropped_count(&self) -> u64 { self.dropped.load(Ordering::SeqCst) }
    /// Drain completion acks (commits, drops, evictions) in writer order.
    pub fn take_acks(&self) -> Vec<DiskAck> { std::mem::take(&mut *lock_vec(&self.acks)) }
    pub fn last_drop_reason(&self) -> Option<DiskDropReason> { *lock_opt(&self.last_drop_reason) }
    pub fn free_bytes(&self) -> u64 { self.free_bytes_gauge.load(Ordering::SeqCst) }
    pub fn reserve_bytes(&self) -> u64 { self.reserve_bytes_gauge.load(Ordering::SeqCst) }
    pub fn drop_counts_by_reason(&self) -> DiskDropCounts {
        let mut by_reason = [[0u64; 2]; DiskDropReason::COUNT];
        for (i, cell) in self.drop_counts.iter().enumerate() { by_reason[i / 2][i % 2] = cell.load(Ordering::SeqCst); }
        DiskDropCounts { by_reason }
    }
    pub fn evictions_by_reason(&self) -> DiskEvictionCounts {
        let mut by_reason = [[0u64; 2]; DiskDropReason::COUNT];
        for (i, cell) in self.evictions_by_reason.iter().enumerate() { by_reason[i / 2][i % 2] = cell.load(Ordering::SeqCst); }
        DiskEvictionCounts { by_reason }
    }
    /// Jobs enqueued but not yet popped/completed by the writer.
    pub fn pending_jobs(&self) -> u64 { self.pending_jobs.load(Ordering::SeqCst) }
    pub fn pending_bytes(&self) -> u64 { self.pending_bytes.load(Ordering::SeqCst) }
    pub fn dropped_duplicate(&self) -> u64 { self.dropped_duplicate.load(Ordering::SeqCst) }
    pub fn pending_deletes(&self) -> usize { lock_deque(&self.delete_retry).len() }
    pub fn stats(&self) -> DiskTierStats {
        DiskTierStats {
            writes: self.writes.load(Ordering::SeqCst), restores: self.restores.load(Ordering::SeqCst),
            errors: self.errors.load(Ordering::SeqCst), evictions: self.evictions.load(Ordering::SeqCst),
            dropped: self.dropped_count(), used_bytes: self.used_bytes.load(Ordering::SeqCst),
            pending_jobs: self.pending_jobs(), pending_bytes: self.pending_bytes(),
            dropped_duplicate: self.dropped_duplicate(), free_bytes: self.free_bytes(),
            reserve_bytes: self.reserve_bytes(), drop_counts: self.drop_counts_by_reason(),
            evictions_by_reason: self.evictions_by_reason(), last_drop_reason: self.last_drop_reason(),
        }
    }
    /// Refresh the `free_bytes` / `reserve_bytes` gauges from the
    /// configured provider, rate-limited to at most one query per
    /// `FREE_SPACE_REFRESH_INTERVAL` (1s). Returns `true` when a query
    /// actually updated the gauges; the writer also refreshes them on
    /// each job, so this covers the idle case. The first call always
    /// queries (no prior refresh through this method).
    pub fn refresh_free_space(&self) -> bool {
        if let Some(last) = *lock_opt(&self.last_free_refresh) {
            if last.elapsed() < FREE_SPACE_REFRESH_INTERVAL { return false; }
        }
        let Some((free, total)) = self.provider.volume_space(&self.namespace_dir) else { return false };
        self.free_bytes_gauge.store(free, Ordering::SeqCst);
        self.reserve_bytes_gauge.store(self.reserve_override.unwrap_or_else(|| min_free_bytes(total)), Ordering::SeqCst);
        *lock_opt(&self.last_free_refresh) = Some(Instant::now());
        true
    }
    fn dispatch(&self, job: WriteJob) -> Result<(), DiskDropReason> {
        let tx = {
            let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            match &*guard { Some(tx) => tx.clone(), None => return Err(DiskDropReason::Closed) }
        };
        match tx.try_send(job) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => Err(DiskDropReason::QueueFullJobs),
            Err(TrySendError::Disconnected(_)) => Err(DiskDropReason::Closed),
        }
    }
    pub fn enqueue_page_tracked(&self, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]>) -> Option<u64> {
        self.enqueue_page_tracked_ex(hash, parent_hash, block_idx, block_len, payload).ok()
    }
    pub fn enqueue_page_tracked_ex(&self, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]>) -> Result<u64, EnqueueSkip> {
        if payload.len() > u32::MAX as usize {
            if page_path(&self.namespace_dir, hash).is_file() { self.note_drop_metrics_only(DiskDropReason::Oversize, false); }
            else { self.note_drop(DiskDropReason::Oversize, false, hash, None); }
            return Err(EnqueueSkip::Unrecoverable(DiskDropReason::Oversize));
        }
        let gen = self.next_gen.fetch_add(1, Ordering::SeqCst);
        let final_path = page_path(&self.namespace_dir, hash);
        let prev = self.pending_bytes.fetch_add(payload.len() as u64, Ordering::SeqCst);
        if prev + payload.len() as u64 > MAX_PENDING_BYTES {
            release_pending(&self.pending_bytes, payload.len());
            if final_path.is_file() { self.note_duplicate(); return Err(EnqueueSkip::Duplicate); }
            self.note_drop(DiskDropReason::QueueFullBytes, false, hash, Some(gen));
            return Err(EnqueueSkip::Transient(DiskDropReason::QueueFullBytes));
        }
        let plen = payload.len();
        self.pending_jobs.fetch_add(1, Ordering::SeqCst);
        let mut guard = lock_map(&self.in_flight_pages);
        let prev_entry = guard.insert(hash, (gen, payload.clone()));
        match self.dispatch(WriteJob::Page { gen, hash, parent_hash, block_idx, block_len, payload }) {
            Ok(()) => { drop(guard); Ok(gen) }
            Err(reason) => {
                match prev_entry { Some(old) => { guard.insert(hash, old); } None => { guard.remove(&hash); } }
                drop(guard);
                atomic_sub_saturating(&self.pending_jobs, 1);
                release_pending(&self.pending_bytes, plen);
                if final_path.is_file() { self.note_duplicate(); return Err(EnqueueSkip::Duplicate); }
                self.note_drop(reason, false, hash, Some(gen));
                Err(if reason.is_unrecoverable() { EnqueueSkip::Unrecoverable(reason) } else { EnqueueSkip::Transient(reason) })
            }
        }
    }
    pub fn enqueue_snap_tracked(&self, hash: u64, payload: Arc<[u8]>) -> Option<u64> {
        self.enqueue_snap_tracked_at(hash, 0, payload)
    }
    pub fn enqueue_snap_tracked_at(&self, hash: u64, block_idx: u32, payload: Arc<[u8]>) -> Option<u64> {
        if payload.len() > u32::MAX as usize {
            if snap_path(&self.namespace_dir, hash).is_file() { self.note_drop_metrics_only(DiskDropReason::Oversize, true); }
            else { self.note_drop(DiskDropReason::Oversize, true, hash, None); }
            return None;
        }
        let gen = self.next_gen.fetch_add(1, Ordering::SeqCst);
        let plen = payload.len();
        let final_path = snap_path(&self.namespace_dir, hash);
        let prev = self.pending_bytes.fetch_add(plen as u64, Ordering::SeqCst);
        if prev + plen as u64 > MAX_PENDING_BYTES {
            release_pending(&self.pending_bytes, plen);
            if final_path.is_file() { self.note_duplicate(); } else { self.note_drop(DiskDropReason::QueueFullBytes, true, hash, Some(gen)); }
            return None;
        }
        self.pending_jobs.fetch_add(1, Ordering::SeqCst);
        let mut guard = lock_map(&self.in_flight_snaps);
        let prev_entry = guard.insert(hash, (gen, payload.clone()));
        match self.dispatch(WriteJob::Snap { gen, hash, block_idx, payload }) {
            Ok(()) => { drop(guard); Some(gen) }
            Err(reason) => {
                match prev_entry { Some(old) => { guard.insert(hash, old); } None => { guard.remove(&hash); } }
                drop(guard);
                atomic_sub_saturating(&self.pending_jobs, 1);
                release_pending(&self.pending_bytes, plen);
                if final_path.is_file() { self.note_duplicate(); } else { self.note_drop(reason, true, hash, Some(gen)); }
                None
            }
        }
    }
    pub fn enqueue_page(&self, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]>) -> bool {
        self.enqueue_page_tracked(hash, parent_hash, block_idx, block_len, payload).is_some()
    }
    pub fn enqueue_snap(&self, hash: u64, payload: Arc<[u8]>) -> bool {
        self.enqueue_snap_tracked(hash, payload).is_some()
    }
    pub fn enqueue_delete_page(&self, hash: u64) { self.enqueue_delete(hash, false); }
    pub fn enqueue_delete_snap(&self, hash: u64) { self.enqueue_delete(hash, true); }
    fn enqueue_delete(&self, hash: u64, is_snap: bool) {
        // Non-blocking, but never silently dropped on `Full`: overflow
        // goes to the bounded retry queue the writer drains every loop
        // iteration. `pending_jobs` is decremented by `handle_delete`,
        // so a retry-queued delete stays pending until it is cleaned up.
        // Only `Disconnected` (shutdown, no drainer) and the 8192 bound
        // itself release the pending count without processing.
        self.pending_jobs.fetch_add(1, Ordering::SeqCst);
        let tx = {
            let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            guard.as_ref().cloned()
        };
        match tx {
            Some(tx) => match tx.try_send(WriteJob::Delete { is_snap, hash }) {
                Ok(()) => {}
                Err(TrySendError::Full(_)) => {
                    let mut retry = lock_deque(&self.delete_retry);
                    if retry.len() < DELETE_RETRY_CAPACITY { retry.push_back(DeleteOp { is_snap, hash }); }
                    else { atomic_sub_saturating(&self.pending_jobs, 1); }
                }
                Err(TrySendError::Disconnected(_)) => { atomic_sub_saturating(&self.pending_jobs, 1); }
            },
            None => { atomic_sub_saturating(&self.pending_jobs, 1); }
        }
    }
    fn remove_index_entry(&self, is_snap: bool, hash: u64) -> Option<IndexEntry> {
        lock_index(&self.index).entries.remove(&(is_snap, hash))
    }
    fn quarantine_corrupt(&self, path: &Path, is_snap: bool, hash: u64, _expected_len: usize) {
        let entry = self.remove_index_entry(is_snap, hash);
        match fs::remove_file(path) {
            Ok(()) => {
                if let Some(entry) = entry { atomic_sub_saturating(&self.used_bytes, entry.len); }
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(entry) = entry { atomic_sub_saturating(&self.used_bytes, entry.len); }
            }
            Err(_) => {
                if let Some(entry) = entry { lock_index(&self.index).insert(entry); }
            }
        }
    }
    fn read_with_ex(&self, is_snap: bool, hash: u64, expected_len: usize) -> DiskRead {
        let map = if is_snap { &self.in_flight_snaps } else { &self.in_flight_pages };
        if let Some((_, payload)) = lock_map(map).get(&hash).cloned() {
            return if payload.len() == expected_len {
                self.restores.fetch_add(1, Ordering::SeqCst);
                DiskRead::Hit(payload.to_vec())
            } else { DiskRead::Miss };
        }
        let (path, kind) = if is_snap { (snap_path(&self.namespace_dir, hash), DiskRecordKind::SwaSnap) } else { (page_path(&self.namespace_dir, hash), DiskRecordKind::Page) };
        match read_record(&path, hash, expected_len, kind) {
            ReadOutcome::Found(payload) => {
                lock_index(&self.index).touch(is_snap, hash);
                self.restores.fetch_add(1, Ordering::SeqCst); DiskRead::Hit(payload.to_vec())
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
    pub fn read_page_ex(&self, hash: u64, expected_len: usize) -> DiskRead { self.read_with_ex(false, hash, expected_len) }
    pub fn read_snap_ex(&self, hash: u64, expected_len: usize) -> DiskRead { self.read_with_ex(true, hash, expected_len) }
    pub fn read_page(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        match self.read_page_ex(hash, expected_len) { DiskRead::Hit(bytes) => Some(bytes.into()), _ => None }
    }
    pub fn read_snap(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        match self.read_snap_ex(hash, expected_len) { DiskRead::Hit(bytes) => Some(bytes.into()), _ => None }
    }
}
impl Drop for DiskKvTier {
    fn drop(&mut self) {
        if let Ok(mut tx) = self.tx.lock() { tx.take(); } // writer drains queued jobs, then recv() errors out
        if let Ok(mut writer) = self.writer.lock() {
            if let Some(handle) = writer.take() { let _ = handle.join(); }
        }
    }
}
#[cfg(test)]
#[path = "disk_tier_tests.rs"]
mod tests;
