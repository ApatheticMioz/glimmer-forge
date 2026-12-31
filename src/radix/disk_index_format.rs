//! On-disk snapshot/journal format for the persistent disk-KV namespace index.

use rustc_hash::FxHashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use xxhash_rust::xxh3::{xxh3_128, Xxh3};

pub(super) const INDEX_SNAPSHOT_NAME: &str = ".kv_index.snapshot";
pub(super) const INDEX_JOURNAL_NAME: &str = ".kv_index.journal";
const SNAPSHOT_MAGIC: [u8; 4] = *b"FGKI";
const JOURNAL_MAGIC: [u8; 4] = *b"FGKJ";
const RECORD_MAGIC: [u8; 4] = *b"FGJR";
pub(super) const INDEX_VERSION: u32 = 2;
const SNAPSHOT_PREFIX_LEN: usize = 48;
const SNAPSHOT_HEADER_LEN: usize = 64;
const SNAPSHOT_ENTRY_LEN: usize = 63;
pub(super) const JOURNAL_HEADER_LEN: usize = 24;
const JOURNAL_RECORD_PREFIX_LEN: usize = 72;
pub(super) const JOURNAL_RECORD_LEN: usize = 88;
pub(super) const OP_UPSERT: u8 = 1;
pub(super) const OP_REMOVE: u8 = 2;
pub(super) const OP_TOUCH: u8 = 3;

#[derive(Clone, Debug)]
pub(crate) struct IndexEntry {
    pub path: PathBuf,
    pub is_snap: bool,
    pub hash: u64,
    pub parent_hash: u64,
    pub block_idx: u32,
    pub block_len: u16,
    pub len: u64,
    /// LRU / touch timestamp (updated by read hits and journaled as OP_TOUCH).
    pub mtime: SystemTime,
    /// Last observed on-disk metadata modified time, used for warm validation.
    pub file_mtime: SystemTime,
    pub insert_seq: u64,
}

pub(super) fn page_path(ns_dir: &Path, hash: u64) -> PathBuf {
    ns_dir.join(format!("blk_{hash:016x}.fgkv"))
}
pub(super) fn snap_path(ns_dir: &Path, hash: u64) -> PathBuf {
    ns_dir.join(format!("snp_{hash:016x}.fgsnp"))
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

pub(super) fn encode_snapshot(
    entries: &FxHashMap<(bool, u64), IndexEntry>,
    next_seq: u64,
    fingerprint: u128,
    files: u64,
) -> Vec<u8> {
    let mut sorted: Vec<&IndexEntry> = entries.values().collect();
    sorted.sort_unstable_by_key(|e| (e.is_snap, e.hash));
    let mut payload = Vec::with_capacity(sorted.len() * SNAPSHOT_ENTRY_LEN);
    for entry in sorted {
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
        let (fsecs, fnanos) = system_time_parts(entry.file_mtime);
        put_u64(&mut b, 51, fsecs);
        put_u32(&mut b, 59, fnanos);
        payload.extend_from_slice(&b);
    }
    let mut prefix = [0u8; SNAPSHOT_PREFIX_LEN];
    prefix[0..4].copy_from_slice(&SNAPSHOT_MAGIC);
    put_u32(&mut prefix, 4, INDEX_VERSION);
    prefix[8..24].copy_from_slice(&fingerprint.to_le_bytes());
    put_u64(&mut prefix, 24, next_seq);
    put_u64(&mut prefix, 32, entries.len() as u64);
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

pub(super) struct LoadedSnapshot {
    pub entries: FxHashMap<(bool, u64), IndexEntry>,
    pub next_seq: u64,
    pub files: u64,
}

pub(super) fn decode_snapshot(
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
        let file_mtime = system_time_from_parts(u64_at(chunk, 51), u32_at(chunk, 59));
        let path = if is_snap {
            snap_path(ns_dir, hash)
        } else {
            page_path(ns_dir, hash)
        };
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
                file_mtime,
                insert_seq,
            },
        );
    }
    Ok(LoadedSnapshot { entries, next_seq, files })
}

pub(super) fn encode_journal_header(fingerprint: u128) -> [u8; JOURNAL_HEADER_LEN] {
    let mut header = [0u8; JOURNAL_HEADER_LEN];
    header[0..4].copy_from_slice(&JOURNAL_MAGIC);
    put_u32(&mut header, 4, INDEX_VERSION);
    header[8..24].copy_from_slice(&fingerprint.to_le_bytes());
    header
}

#[allow(clippy::too_many_arguments)]
pub(super) fn encode_journal_record(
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
    let (fsecs, fnanos) = system_time_parts(file_mtime);
    put_u64(&mut r, 60, fsecs);
    put_u32(&mut r, 68, fnanos);
    let checksum = xxh3_128(&r[..JOURNAL_RECORD_PREFIX_LEN]);
    r[72..88].copy_from_slice(&checksum.to_le_bytes());
    r
}

pub(super) fn replay_journal_file(
    ns_dir: &Path,
    fingerprint: u128,
    snapshot: &mut LoadedSnapshot,
) -> Result<u64, String> {
    let path = ns_dir.join(INDEX_JOURNAL_NAME);
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("reading journal: {e}")),
    };
    if bytes.len() < JOURNAL_HEADER_LEN {
        return Err(format!(
            "journal truncated before header ({} bytes)",
            bytes.len()
        ));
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
        if u128_at(rec, 72) != xxh3_128(&rec[..JOURNAL_RECORD_PREFIX_LEN]) {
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
                let path = if is_snap {
                    snap_path(ns_dir, hash)
                } else {
                    page_path(ns_dir, hash)
                };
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
                        file_mtime: system_time_from_parts(u64_at(rec, 60), u32_at(rec, 68)),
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
