//! Disk tier for radix KV pages and SWA-only tail snapshots. Pure CPU / GPU-free.
//! One `glimmer-kv-disk` thread writes atomically; reads check in-flight maps first. Snaps are SWA-only — DFlash K/V never reach disk.
use anyhow::{Context, Result};
use rustc_hash::FxHashMap;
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
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use xxhash_rust::xxh3::{xxh3_128, Xxh3};
pub const KV_DISK_FORMAT_VERSION: u32 = 1;
pub const HEADER_LEN: usize = 44;
const FGKV_MAGIC: [u8; 4] = *b"FGKV";
const SAMPLE_LEN: usize = 1024 * 1024;
const QUEUE_CAPACITY: usize = 2048; // ~1 GiB max transient burst queue (~250K-tok spill)
const MIN_FREE_FLOOR: u64 = 8u64 << 30; const MIN_FREE_CEIL: u64 = 32u64 << 30;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskRecordKind { Page, SwaSnap }
impl DiskRecordKind {
    fn as_u8(self) -> u8 { match self { Self::Page => 0, Self::SwaSnap => 1 } }
    fn from_u8(v: u8) -> Option<Self> { match v { 0 => Some(Self::Page), 1 => Some(Self::SwaSnap), _ => None } }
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
pub trait FreeSpaceProvider: Send + Sync { fn volume_space(&self, path: &Path) -> Option<(u64, u64)>; }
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
struct RecordHeader { kind: DiskRecordKind, block_len: u16, payload_len: u32, parent_hash: u64, block_idx: u32, checksum: u128 }
fn encode_header(kind: DiskRecordKind, block_len: u16, parent_hash: u64, block_idx: u32, payload: &[u8]) -> [u8; HEADER_LEN] {
    let mut h = [0u8; HEADER_LEN];
    h[0..4].copy_from_slice(&FGKV_MAGIC);
    h[4..8].copy_from_slice(&KV_DISK_FORMAT_VERSION.to_le_bytes());
    h[8] = kind.as_u8();
    h[9..11].copy_from_slice(&block_len.to_le_bytes());
    h[12..16].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    h[16..24].copy_from_slice(&parent_hash.to_le_bytes());
    h[24..28].copy_from_slice(&block_idx.to_le_bytes());
    h[28..44].copy_from_slice(&xxh3_128(payload).to_le_bytes());
    h
}
fn parse_header(bytes: &[u8; HEADER_LEN]) -> Option<RecordHeader> {
    if bytes[0..4] != FGKV_MAGIC || u32::from_le_bytes(bytes[4..8].try_into().ok()?) != KV_DISK_FORMAT_VERSION { return None; }
    Some(RecordHeader {
        kind: DiskRecordKind::from_u8(bytes[8])?,
        block_len: u16::from_le_bytes(bytes[9..11].try_into().ok()?),
        payload_len: u32::from_le_bytes(bytes[12..16].try_into().ok()?),
        parent_hash: u64::from_le_bytes(bytes[16..24].try_into().ok()?),
        block_idx: u32::from_le_bytes(bytes[24..28].try_into().ok()?),
        checksum: u128::from_le_bytes(bytes[28..44].try_into().ok()?),
    })
}
fn page_path(ns_dir: &Path, hash: u64) -> PathBuf { ns_dir.join(format!("blk_{hash:016x}.fgkv")) } fn snap_path(ns_dir: &Path, hash: u64) -> PathBuf { ns_dir.join(format!("snp_{hash:016x}.fgsnp")) }
#[derive(Clone, Debug)]
enum WriteJob {
    Page { hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]> },
    Snap { hash: u64, payload: Arc<[u8]> },
}
impl WriteJob {
    fn hash(&self) -> u64 { match self { Self::Page { hash, .. } | Self::Snap { hash, .. } => *hash } }
    fn kind(&self) -> DiskRecordKind { match self { Self::Page { .. } => DiskRecordKind::Page, Self::Snap { .. } => DiskRecordKind::SwaSnap } }
    fn payload(&self) -> &[u8] { match self { Self::Page { payload, .. } | Self::Snap { payload, .. } => payload } }
    fn record_len(&self) -> usize { HEADER_LEN + self.payload().len() }
    fn final_path(&self, ns_dir: &Path) -> PathBuf { match self { Self::Page { hash, .. } => page_path(ns_dir, *hash), Self::Snap { hash, .. } => snap_path(ns_dir, *hash) } }
    fn header(&self) -> [u8; HEADER_LEN] {
        match self {
            Self::Page { parent_hash, block_idx, block_len, payload, .. } => encode_header(DiskRecordKind::Page, *block_len, *parent_hash, *block_idx, payload),
            Self::Snap { payload, .. } => encode_header(DiskRecordKind::SwaSnap, 0, 0, 0, payload),
        }
    }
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
enum ReadOutcome { Found(Arc<[u8]>), Missing, Corrupt }
fn read_record(path: &Path, expected_len: usize, kind: DiskRecordKind) -> ReadOutcome {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return ReadOutcome::Missing,
        Err(_) => return ReadOutcome::Corrupt,
    };
    let mut hdr = [0u8; HEADER_LEN];
    if read_at_exact(&file, &mut hdr, 0).is_err() { return ReadOutcome::Corrupt; }
    let header = match parse_header(&hdr) { Some(h) => h, None => return ReadOutcome::Corrupt };
    if header.kind != kind || header.payload_len as usize != expected_len { return ReadOutcome::Corrupt; }
    let mut payload = vec![0u8; expected_len];
    if read_at_exact(&file, &mut payload, HEADER_LEN as u64).is_err() { return ReadOutcome::Corrupt; }
    if xxh3_128(&payload) != header.checksum { return ReadOutcome::Corrupt; }
    ReadOutcome::Found(payload.into())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscoveredBlock { pub hash: u64, pub parent_hash: u64, pub block_idx: u32, pub block_len: u16 }
/// Header-only rescan: invalid/truncated entries are skipped, stale `.tmp-*`
/// files are removed. Returns blocks, snap hashes, and used bytes.
fn scan_namespace(ns_dir: &Path) -> (Vec<DiscoveredBlock>, Vec<u64>, u64) {
    let mut blocks = Vec::new();
    let mut snaps = Vec::new();
    let mut used = 0u64;
    let Ok(entries) = fs::read_dir(ns_dir) else { return (blocks, snaps, used) };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with(".tmp-") { let _ = fs::remove_file(&path); continue; }
        let (hex, kind) = if let Some(h) = name.strip_prefix("blk_").and_then(|s| s.strip_suffix(".fgkv")) {
            (h, DiskRecordKind::Page)
        } else if let Some(h) = name.strip_prefix("snp_").and_then(|s| s.strip_suffix(".fgsnp")) {
            (h, DiskRecordKind::SwaSnap)
        } else { continue };
        let Some(hash) = (hex.len() == 16).then(|| u64::from_str_radix(hex, 16).ok()).flatten() else { continue };
        let (Ok(file), Ok(md)) = (File::open(&path), entry.metadata()) else { continue };
        let mut hdr = [0u8; HEADER_LEN];
        if read_at_exact(&file, &mut hdr, 0).is_err() { continue; }
        let Some(header) = parse_header(&hdr) else { continue };
        if header.kind != kind || md.len() != HEADER_LEN as u64 + header.payload_len as u64 { continue; }
        used += md.len();
        match kind {
            DiskRecordKind::Page => blocks.push(DiscoveredBlock { hash, parent_hash: header.parent_hash, block_idx: header.block_idx, block_len: header.block_len }),
            DiskRecordKind::SwaSnap => snaps.push(hash),
        }
    }
    blocks.sort_by_key(|b| (b.block_idx, b.hash));
    snaps.sort_unstable();
    (blocks, snaps, used)
}
fn lock_map<'a, K, V>(map: &'a Mutex<FxHashMap<K, V>>) -> MutexGuard<'a, FxHashMap<K, V>> where K: Eq + std::hash::Hash {
    map.lock().unwrap_or_else(|e| e.into_inner())
}

/// Payloads accepted by the writer thread but not yet durable on disk.
type InFlightMap = Arc<Mutex<FxHashMap<u64, Arc<[u8]>>>>;
fn remove_in_flight(job: &WriteJob, pages: &InFlightMap, snaps: &InFlightMap) {
    match job.kind() {
        DiskRecordKind::Page => { lock_map(pages).remove(&job.hash()); }
        DiskRecordKind::SwaSnap => { lock_map(snaps).remove(&job.hash()); }
    }
}
/// Record a writer-dropped or disk-cap-evicted key so
/// `RadixKvManager::reconcile_disk_drops` can drop the ghost
/// `disk_persisted` / `disk_snaps` entry. `dropped` is monotonic:
/// `take_evicted_or_dropped_keys` drains the list, `dropped_count`
/// must not fall back with it.
fn record_drop(dropped_keys: &Mutex<Vec<(bool, u64)>>, dropped: &AtomicU64, is_snap: bool, hash: u64) {
    dropped.fetch_add(1, Ordering::SeqCst);
    if let Ok(mut keys) = dropped_keys.lock() { keys.push((is_snap, hash)); }
}
fn record_job_drop(dropped_keys: &Mutex<Vec<(bool, u64)>>, dropped: &AtomicU64, job: &WriteJob) {
    record_drop(dropped_keys, dropped, matches!(job.kind(), DiskRecordKind::SwaSnap), job.hash());
}
fn evict_one(ns_dir: &Path, exclude: &Path, used_bytes: &AtomicU64, evictions: &AtomicU64, dropped: &AtomicU64, dropped_keys: &Mutex<Vec<(bool, u64)>>) -> bool {
    let mut candidates: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let Ok(entries) = fs::read_dir(ns_dir) else { return false };
    for entry in entries.flatten() {
        let path = entry.path();
        if path == exclude || !path.extension().is_some_and(|e| e == "fgkv" || e == "fgsnp") { continue; }
        if let Ok(md) = entry.metadata() {
            if let Ok(mtime) = md.modified() { candidates.push((mtime, md.len(), path)); }
        }
    }
    candidates.sort_by_key(|(mtime, _, _)| *mtime);
    let Some((_, len, path)) = candidates.into_iter().next() else { return false };
    if fs::remove_file(&path).is_ok() {
        let used = used_bytes.load(Ordering::SeqCst);
        used_bytes.store(used.saturating_sub(len), Ordering::SeqCst);
        evictions.fetch_add(1, Ordering::SeqCst);
        // The evicted file may still be marked persisted by the manager:
        // report it as dropped so `reconcile_disk_drops` clears the ghost.
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(hex) = name.strip_prefix("snp_").and_then(|s| s.strip_suffix(".fgsnp")) {
            if hex.len() == 16 { if let Ok(hash) = u64::from_str_radix(hex, 16) { record_drop(dropped_keys, dropped, true, hash); } }
        } else if let Some(hex) = name.strip_prefix("blk_").and_then(|s| s.strip_suffix(".fgkv")) {
            if hex.len() == 16 { if let Ok(hash) = u64::from_str_radix(hex, 16) { record_drop(dropped_keys, dropped, false, hash); } }
        }
        true
    } else { false }
}
fn writer_loop(rx: &mut Receiver<WriteJob>, ns_dir: &Path, max_bytes: u64, provider: &dyn FreeSpaceProvider,
    pages: &InFlightMap, snaps: &InFlightMap,
    writes: &Arc<AtomicU64>, errors: &Arc<AtomicU64>, evictions: &Arc<AtomicU64>, dropped: &Arc<AtomicU64>, used_bytes: &Arc<AtomicU64>, dropped_keys: &Arc<Mutex<Vec<(bool, u64)>>> ) {
    while let Ok(job) = rx.recv() {
        let final_path = job.final_path(ns_dir);
        if let Some((free, total)) = provider.volume_space(ns_dir) {
            if free < min_free_bytes(total) { remove_in_flight(&job, pages, snaps); record_job_drop(dropped_keys, dropped, &job); continue; }
        }
        while used_bytes.load(Ordering::SeqCst) + job.record_len() as u64 > max_bytes {
            if !evict_one(ns_dir, &final_path, used_bytes, evictions, dropped, dropped_keys) { break; }
        }
        if used_bytes.load(Ordering::SeqCst) + job.record_len() as u64 > max_bytes {
            remove_in_flight(&job, pages, snaps); record_job_drop(dropped_keys, dropped, &job); continue;
        }
        // Record (do not yet subtract) any record being replaced:
        // `used_bytes` must only move once the atomic write succeeds,
        // so a write failure leaves accounting for the old file intact.
        let old_len = fs::metadata(&final_path).map(|md| md.len()).unwrap_or(0);
        match write_record_atomic(ns_dir, &final_path, &job.header(), job.payload()) {
            Ok(()) => {
                let used = used_bytes.load(Ordering::SeqCst);
                used_bytes.store(used.saturating_sub(old_len).saturating_add(job.record_len() as u64), Ordering::SeqCst);
                writes.fetch_add(1, Ordering::SeqCst);
            }
            Err(_) => { errors.fetch_add(1, Ordering::SeqCst); }
        }
        remove_in_flight(&job, pages, snaps);
    }
}
pub struct DiskKvTier {
    pub namespace_dir: PathBuf,
    pub in_flight_pages: InFlightMap, pub in_flight_snaps: InFlightMap,
    pub writes: Arc<AtomicU64>, pub restores: Arc<AtomicU64>, pub errors: Arc<AtomicU64>,
    pub evictions: Arc<AtomicU64>, pub dropped: Arc<AtomicU64>, pub used_bytes: Arc<AtomicU64>,
    dropped_keys: Arc<Mutex<Vec<(bool, u64)>>>, // (is_snap, hash) writer-dropped / cap-evicted
    tx: Mutex<Option<SyncSender<WriteJob>>>,
    writer: Mutex<Option<JoinHandle<()>>>,
}
impl DiskKvTier {
    pub fn open(root_dir: &Path, fingerprint: u128, max_bytes: u64) -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        Self::open_with_provider(root_dir, fingerprint, max_bytes, Arc::new(OsFreeSpaceProvider))
    }
    pub fn open_with_provider(root_dir: &Path, fingerprint: u128, max_bytes: u64, provider: Arc<dyn FreeSpaceProvider>)
        -> Result<(Self, Vec<DiscoveredBlock>, Vec<u64>)> {
        let ns_dir = root_dir.join(fingerprint_hex(fingerprint));
        fs::create_dir_all(&ns_dir).with_context(|| format!("creating disk KV namespace {}", ns_dir.display()))?;
        let (blocks, snaps, used) = scan_namespace(&ns_dir);
        let (tx, mut rx) = mpsc::sync_channel::<WriteJob>(QUEUE_CAPACITY);
        let pages: InFlightMap = Arc::new(Mutex::new(FxHashMap::default()));
        let snaps_map: InFlightMap = Arc::new(Mutex::new(FxHashMap::default()));
        let (writes, errors, evictions, dropped, restores) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)),
            Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let used_bytes = Arc::new(AtomicU64::new(used));
        let dropped_keys: Arc<Mutex<Vec<(bool, u64)>>> = Arc::new(Mutex::new(Vec::new()));
        // Clone the shared handles for the writer thread before spawning:
        // a `move` closure captures by move even when only borrowing inside,
        // so the originals must survive for the `Self` below.
        let (ns_for_writer, pages_for_writer, snaps_for_writer) = (ns_dir.clone(), pages.clone(), snaps_map.clone());
        let (writes_for_writer, errors_for_writer, evictions_for_writer, dropped_for_writer, used_for_writer) =
            (writes.clone(), errors.clone(), evictions.clone(), dropped.clone(), used_bytes.clone());
        let dropped_keys_for_writer = dropped_keys.clone();
        let handle = thread::Builder::new().name("glimmer-kv-disk".to_string()).spawn(move || {
            writer_loop(&mut rx, &ns_for_writer, max_bytes, &*provider, &pages_for_writer, &snaps_for_writer,
                &writes_for_writer, &errors_for_writer, &evictions_for_writer, &dropped_for_writer, &used_for_writer, &dropped_keys_for_writer);
        }).context("spawning glimmer-kv-disk writer thread")?;
        Ok((Self { namespace_dir: ns_dir, in_flight_pages: pages, in_flight_snaps: snaps_map,
            writes, restores, errors, evictions, dropped, used_bytes, dropped_keys, tx: Mutex::new(Some(tx)), writer: Mutex::new(Some(handle)) }, blocks, snaps))
    }
    fn record_drop(&self, is_snap: bool, hash: u64) { record_drop(&self.dropped_keys, &self.dropped, is_snap, hash); }
    /// Monotonic count of writer-dropped and disk-cap-evicted records.
    pub fn dropped_count(&self) -> u64 { self.dropped.load(Ordering::SeqCst) }
    /// Drain `(is_snap, hash)` keys dropped by the writer or evicted under
    /// the disk cap; the manager reconciles its ghost sets from this.
    pub fn take_evicted_or_dropped_keys(&self) -> Vec<(bool, u64)> {
        let mut guard = self.dropped_keys.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    }
    fn dispatch(&self, job: WriteJob) -> bool {
        let (is_snap, hash) = (matches!(job.kind(), DiskRecordKind::SwaSnap), job.hash());
        // Clone the sender under the lock, then send outside it: a full
        // queue must backpressure (bounded, while the writer drains
        // without fsync) instead of amputating the caller's subtree.
        let tx = {
            let guard = self.tx.lock().unwrap_or_else(|e| e.into_inner());
            match &*guard {
                Some(tx) => tx.clone(),
                None => {
                    if is_snap { lock_map(&self.in_flight_snaps).remove(&hash); } else { lock_map(&self.in_flight_pages).remove(&hash); }
                    self.record_drop(is_snap, hash); return false;
                }
            }
        };
        let fail = |is_snap: bool, hash: u64| {
            if is_snap { lock_map(&self.in_flight_snaps).remove(&hash); } else { lock_map(&self.in_flight_pages).remove(&hash); }
            self.record_drop(is_snap, hash); false
        };
        match tx.try_send(job) {
            Ok(()) => true,
            Err(TrySendError::Full(job)) => match tx.send(job) { Ok(()) => true, Err(_) => fail(is_snap, hash) },
            Err(TrySendError::Disconnected(_)) => fail(is_snap, hash),
        }
    }
    pub fn enqueue_page(&self, hash: u64, parent_hash: u64, block_idx: u32, block_len: u16, payload: Arc<[u8]>) -> bool {
        if payload.len() > u32::MAX as usize { self.record_drop(false, hash); return false; }
        lock_map(&self.in_flight_pages).insert(hash, payload.clone());
        self.dispatch(WriteJob::Page { hash, parent_hash, block_idx, block_len, payload })
    }
    pub fn enqueue_snap(&self, hash: u64, payload: Arc<[u8]>) -> bool {
        if payload.len() > u32::MAX as usize { self.record_drop(true, hash); return false; }
        lock_map(&self.in_flight_snaps).insert(hash, payload.clone());
        self.dispatch(WriteJob::Snap { hash, payload })
    }
    pub fn read_page(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        if let Some(payload) = lock_map(&self.in_flight_pages).get(&hash).cloned() {
            return if payload.len() == expected_len { self.restores.fetch_add(1, Ordering::SeqCst); Some(payload) } else { None };
        }
        match read_record(&page_path(&self.namespace_dir, hash), expected_len, DiskRecordKind::Page) {
            ReadOutcome::Found(payload) => { self.restores.fetch_add(1, Ordering::SeqCst); Some(payload) }
            ReadOutcome::Missing => None,
            ReadOutcome::Corrupt => { self.errors.fetch_add(1, Ordering::SeqCst); let _ = fs::remove_file(page_path(&self.namespace_dir, hash)); None }
        }
    }
    pub fn read_snap(&self, hash: u64, expected_len: usize) -> Option<Arc<[u8]>> {
        if let Some(payload) = lock_map(&self.in_flight_snaps).get(&hash).cloned() {
            return if payload.len() == expected_len { self.restores.fetch_add(1, Ordering::SeqCst); Some(payload) } else { None };
        }
        match read_record(&snap_path(&self.namespace_dir, hash), expected_len, DiskRecordKind::SwaSnap) {
            ReadOutcome::Found(payload) => { self.restores.fetch_add(1, Ordering::SeqCst); Some(payload) }
            ReadOutcome::Missing => None,
            ReadOutcome::Corrupt => { self.errors.fetch_add(1, Ordering::SeqCst); let _ = fs::remove_file(snap_path(&self.namespace_dir, hash)); None }
        }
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
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    struct MockSpace { free: u64, total: u64 }
    impl FreeSpaceProvider for MockSpace { fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> { Some((self.free, self.total)) } }
    fn mock(free: u64, total: u64) -> Arc<dyn FreeSpaceProvider> { Arc::new(MockSpace { free, total }) }
    fn generous() -> Arc<dyn FreeSpaceProvider> { mock(u64::MAX / 2, 1u64 << 40) }
    fn tier(root: &Path, fp: u128, max: u64, p: Arc<dyn FreeSpaceProvider>) -> DiskKvTier { DiskKvTier::open_with_provider(root, fp, max, p).unwrap().0 }
    fn wait_for(tier: &DiskKvTier, mut pred: impl FnMut(&DiskKvTier) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !pred(tier) { assert!(Instant::now() < deadline, "timeout waiting for disk tier condition"); std::thread::sleep(Duration::from_millis(2)); }
    }
    fn wait_writes(t: &DiskKvTier, n: u64) { wait_for(t, |t| t.writes.load(Ordering::SeqCst) == n); }
    fn inputs<'a>(path: &'a Path, swa_kv_type: &'a str, loras: &'a [(String, f32)]) -> LayoutFingerprintInputs<'a> {
        LayoutFingerprintInputs { model_path: path, n_global_layers: 8, n_swa_layers: 4, swa_kv_type, swa_window: 2048, loras }
    }
    #[test]
    fn fingerprint_stable_and_sensitive_to_swa_type_and_lora() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, (0..3 * 1024 * 1024 + 7).map(|i| (i % 251) as u8).collect::<Vec<_>>()).unwrap();
        let loras: [(String, f32); 1] = [("adapter-a".to_string(), 1.0)];
        let scaled: [(String, f32); 1] = [("adapter-a".to_string(), 1.5)];
        let base = compute_layout_fingerprint(&inputs(&path, "q4_1", &[])).unwrap();
        assert_eq!(base, compute_layout_fingerprint(&inputs(&path, "q4_1", &[])).unwrap());
        assert_ne!(base, compute_layout_fingerprint(&inputs(&path, "q8_0", &[])).unwrap());
        assert_ne!(compute_layout_fingerprint(&inputs(&path, "q4_1", &loras)).unwrap(), compute_layout_fingerprint(&inputs(&path, "q4_1", &scaled)).unwrap());
        let mut changed = inputs(&path, "q4_1", &[]); changed.n_global_layers = 9;
        assert_ne!(base, compute_layout_fingerprint(&changed).unwrap());
        assert!(compute_layout_fingerprint(&inputs(&dir.path().join("missing.gguf"), "q4_1", &[])).is_err());
    }
    #[test]
    fn min_free_bytes_clamps_to_floor_and_ceiling() {
        assert_eq!(min_free_bytes(0), 8u64 << 30);
        assert_eq!(min_free_bytes(1u64 << 38), 16u64 << 30);
        assert_eq!(min_free_bytes(1u64 << 42), 32u64 << 30);
    }
    #[test]
    fn page_and_snap_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0xabc, 1 << 30, generous());
        t.enqueue_page(0x1111, 0x99, 3, 128, Arc::from([1u8, 2, 3, 4, 5]));
        t.enqueue_snap(0x2222, Arc::from([9u8; 16]));
        wait_writes(&t, 2);
        assert_eq!(&*t.read_page(0x1111, 5).unwrap(), &[1u8, 2, 3, 4, 5]);
        assert_eq!(&*t.read_snap(0x2222, 16).unwrap(), &[9u8; 16]);
        assert!(t.restores.load(Ordering::SeqCst) >= 2 && t.errors.load(Ordering::SeqCst) == 0);
    }
    #[test]
    fn in_flight_expedite_read_hits_before_disk() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 7, 1 << 30, generous());
        lock_map(&t.in_flight_pages).insert(0x42, Arc::from([7u8, 8]));
        assert_eq!(&*t.read_page(0x42, 2).unwrap(), &[7u8, 8]);
        assert!(!page_path(&t.namespace_dir, 0x42).exists());
    }
    #[test]
    fn bit_flip_payload_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 11, 1 << 30, generous());
        t.enqueue_page(0x777, 0, 0, 128, Arc::from([1u8, 2, 3, 4]));
        wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 0x777);
        let mut data = fs::read(&path).unwrap(); data[HEADER_LEN] ^= 0xff; fs::write(&path, data).unwrap();
        assert!(t.read_page(0x777, 4).is_none());
        assert!(t.errors.load(Ordering::SeqCst) >= 1 && !path.exists());
    }
    #[test]
    fn truncated_record_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 13, 1 << 30, generous());
        t.enqueue_page(0x888, 0, 0, 128, Arc::from([1u8, 2, 3, 4]));
        wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 0x888);
        fs::write(&path, vec![0u8; 10]).unwrap();
        assert!(t.read_page(0x888, 4).is_none());
        assert!(t.errors.load(Ordering::SeqCst) >= 1 && !path.exists());
    }
    #[test]
    fn free_space_below_floor_rejects_write() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 17, 1 << 30, mock(1, 1u64 << 40));
        assert!(t.enqueue_page(0x999, 0, 0, 128, Arc::from([1u8, 2, 3])));
        wait_for(&t, |t| t.dropped.load(Ordering::SeqCst) == 1);
        assert_eq!(t.writes.load(Ordering::SeqCst), 0);
        assert!(t.read_page(0x999, 3).is_none() && !page_path(&t.namespace_dir, 0x999).exists());
    }
    #[test]
    fn restart_rescan_discovers_blocks_and_snaps() {
        let dir = tempfile::tempdir().unwrap();
        {
            let t = tier(dir.path(), 0xbeef, 1 << 30, generous());
            t.enqueue_page(0xdead, 0xbeef, 5, 128, Arc::from([3u8; 8]));
            t.enqueue_snap(0x1234, Arc::from([4u8; 6]));
            wait_writes(&t, 2);
        } // Drop joins the writer.
        let (t, blocks, snaps) = DiskKvTier::open_with_provider(dir.path(), 0xbeef, 1 << 30, generous()).unwrap();
        assert!(blocks.contains(&DiscoveredBlock { hash: 0xdead, parent_hash: 0xbeef, block_idx: 5, block_len: 128 }));
        assert_eq!(snaps, vec![0x1234]);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), 2 * HEADER_LEN as u64 + 14);
        assert_eq!(&*t.read_page(0xdead, 8).unwrap(), &[3u8; 8]);
    }
    #[test]
    fn evicts_oldest_when_over_max_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 23, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        assert!(t.evictions.load(Ordering::SeqCst) >= 1);
        assert!(!page_path(&t.namespace_dir, 1).exists() && page_path(&t.namespace_dir, 2).exists());
    }
    #[test]
    fn dropped_count_and_take_keys_track_writer_drops() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 31, 1 << 30, mock(1, 1u64 << 40));
        assert!(t.enqueue_page(0x999, 0, 0, 128, Arc::from([1u8, 2, 3])));
        wait_for(&t, |t| t.dropped_count() == 1);
        assert_eq!(t.take_evicted_or_dropped_keys(), vec![(false, 0x999u64)]);
        assert!(t.take_evicted_or_dropped_keys().is_empty());
        assert_eq!(t.dropped_count(), 1); // monotonic after drain
    }
    #[test]
    fn take_evicted_or_dropped_keys_reports_disk_cap_evictions() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 37, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        assert!(t.evictions.load(Ordering::SeqCst) >= 1);
        assert_eq!(t.dropped_count(), 1);
        assert_eq!(t.take_evicted_or_dropped_keys(), vec![(false, 1u64)]);
        assert!(t.take_evicted_or_dropped_keys().is_empty());
    }
    #[test]
    fn stale_tmp_files_cleaned_on_open() {
        let dir = tempfile::tempdir().unwrap();
        { let _ = tier(dir.path(), 29, 1 << 30, generous()); }
        let stale = dir.path().join(fingerprint_hex(29)).join(".tmp-stale");
        fs::File::create(&stale).unwrap().write_all(b"junk").unwrap();
        let _ = tier(dir.path(), 29, 1 << 30, generous());
        assert!(!stale.exists());
    }
}
