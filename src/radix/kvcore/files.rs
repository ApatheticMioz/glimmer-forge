//! Content-addressed payload files: temp -> fsync -> rename publication,
//! verified reads and best-effort unlink. The state machine reserves capacity
//! before calling `publish`; the file layer never chooses victims.

use super::keys::BlockKey;
use super::records::RecordKind;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

pub trait FileOps: Send + Sync {
    /// Write payload to a temp file, fsync it, then atomically rename to
    /// `final_path`. Returns error without leaving a visible final file.
    fn publish(&self, final_path: &Path, payload: &[u8]) -> std::io::Result<()>;
    /// Read the full payload; callers verify length + CRC.
    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>>;
    /// Best-effort unlink; missing file is success.
    fn unlink(&self, path: &Path) -> std::io::Result<()>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobReadError {
    Missing,
    Transient(String),
    Corrupt(String),
}

impl BlobReadError {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Transient(_) => "transient",
            Self::Corrupt(_) => "corrupt",
        }
    }
}

/// Default filesystem implementation. Retries transient Windows sharing
/// violations (32/33) internally with bounded attempts; permanent errors are
/// reported to the state machine, which never retries via a private ladder.
pub struct FsOps;

impl FsOps {
    fn with_transient_retry<T, F>(mut f: F) -> std::io::Result<T>
    where
        F: FnMut() -> std::io::Result<T>,
    {
        let mut attempts = 0;
        loop {
            match f() {
                Ok(v) => return Ok(v),
                Err(e) if is_transient(&e) && attempts < 4 => {
                    attempts += 1;
                    std::thread::yield_now();
                }
                Err(e) => return Err(e),
            }
        }
    }
}

fn is_transient(e: &std::io::Error) -> bool {
    matches!(e.raw_os_error(), Some(32) | Some(33))
        || e.kind() == std::io::ErrorKind::Interrupted
        || e.kind() == std::io::ErrorKind::WouldBlock
}

impl FileOps for FsOps {
    fn publish(&self, final_path: &Path, payload: &[u8]) -> std::io::Result<()> {
        if let Some(parent) = final_path.parent() {
            fs::create_dir_all(parent)?;
        }
        static NONCE: AtomicU64 = AtomicU64::new(0);
        let nonce = NONCE.fetch_add(1, Ordering::Relaxed);
        let tmp_name = format!(
            ".{}.{}.{}.tmp",
            final_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("blob"),
            std::process::id(),
            nonce
        );
        let tmp_path = final_path.with_file_name(tmp_name);
        let write_res = (|| -> std::io::Result<()> {
            let mut f = OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&tmp_path)?;
            f.write_all(payload)?;
            f.sync_all()?;
            drop(f);
            match Self::with_transient_retry(|| fs::rename(&tmp_path, final_path)) {
                Ok(()) => Ok(()),
                Err(e) => {
                    // Windows rename cannot replace an existing final file.
                    // Content-addressed files are immutable; adopt an existing
                    // file only when its full content actually matches the
                    // intended payload (same length is not enough). Never
                    // report success for a stale/different file.
                    if final_path.is_file() {
                        let existing = fs::read(final_path)?;
                        if existing == payload {
                            let _ = fs::remove_file(&tmp_path);
                            Ok(())
                        } else {
                            Err(e)
                        }
                    } else {
                        Err(e)
                    }
                }
            }
        })();
        if write_res.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }
        write_res
    }

    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        Self::with_transient_retry(|| {
            let mut f = File::open(path)?;
            let mut buf = Vec::new();
            f.read_to_end(&mut buf)?;
            Ok(buf)
        })
    }

    fn unlink(&self, path: &Path) -> std::io::Result<()> {
        Self::with_transient_retry(|| match fs::remove_file(path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        })
    }
}

/// In-memory `FileOps` used when no disk tier (`--kv-cache-dir`) is
/// configured: zero directory creation, zero disk writes, zero fsync stalls.
#[derive(Default)]
pub struct MemFileOps {
    blobs: Mutex<HashMap<PathBuf, Vec<u8>>>,
}

impl FileOps for MemFileOps {
    fn publish(&self, final_path: &Path, payload: &[u8]) -> std::io::Result<()> {
        let mut guard = self
            .blobs
            .lock()
            .map_err(|_| std::io::Error::other("MemFileOps lock poisoned"))?;
        guard.insert(final_path.to_path_buf(), payload.to_vec());
        Ok(())
    }

    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        let guard = self
            .blobs
            .lock()
            .map_err(|_| std::io::Error::other("MemFileOps lock poisoned"))?;
        guard.get(path).cloned().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::NotFound, "in-memory blob not found")
        })
    }

    fn unlink(&self, path: &Path) -> std::io::Result<()> {
        let mut guard = self
            .blobs
            .lock()
            .map_err(|_| std::io::Error::other("MemFileOps lock poisoned"))?;
        guard.remove(path);
        Ok(())
    }
}

/// Path of a content-addressed payload file: `blobs/<kind>/<xx>/<hex>.bin`.
pub fn blob_path(base_dir: &Path, kind: RecordKind, key: BlockKey) -> PathBuf {
    let hex = key.hex();
    base_dir
        .join("blobs")
        .join(kind.as_str())
        .join(&hex[..2])
        .join(format!("{hex}.bin"))
}

/// Read and verify a blob against its expected length and CRC32.
pub fn read_verified(
    ops: &dyn FileOps,
    path: &Path,
    expected_len: u64,
    expected_crc: u32,
) -> Result<Vec<u8>, BlobReadError> {
    let data = match ops.read(path) {
        Ok(d) => d,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(BlobReadError::Missing),
        Err(e) if is_transient(&e) => return Err(BlobReadError::Transient(e.to_string())),
        Err(e) => return Err(BlobReadError::Corrupt(e.to_string())),
    };
    if data.len() as u64 != expected_len {
        return Err(BlobReadError::Corrupt(format!(
            "length mismatch: expected {expected_len}, got {}",
            data.len()
        )));
    }
    let crc = crc32(&data);
    if crc != expected_crc {
        return Err(BlobReadError::Corrupt(format!(
            "crc mismatch: expected {expected_crc:08x}, got {crc:08x}"
        )));
    }
    Ok(data)
}

/// Standard IEEE CRC32 (polynomial 0xEDB88320), table-free to keep deps low;
/// payload sizes here are per-page blobs (fast enough at ~GB/s release).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Remove stale temp files and any file not in `referenced` under `blobs/`.
/// Returns `(temp_removed, orphan_files_removed)`.
pub fn sweep_blob_dir(base_dir: &Path, referenced: &[PathBuf]) -> std::io::Result<(u64, u64)> {
    use std::collections::HashSet;
    let root = base_dir.join("blobs");
    if !root.exists() {
        return Ok((0, 0));
    }
    let ref_set: HashSet<PathBuf> = referenced.iter().map(|p| normalize(p)).collect();
    let mut temp_removed = 0u64;
    let mut orphan_removed = 0u64;
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let ty = entry.file_type()?;
            if ty.is_dir() {
                stack.push(path);
                continue;
            }
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.contains(".tmp") {
                if fs::remove_file(&path).is_ok() {
                    temp_removed += 1;
                }
            } else if name.ends_with(".bin")
                && !ref_set.contains(&normalize(&path))
                && fs::remove_file(&path).is_ok()
            {
                orphan_removed += 1;
            }
        }
    }
    Ok((temp_removed, orphan_removed))
}

fn normalize(p: &Path) -> PathBuf {
    // Canonicalize only when the file exists; referenced paths may be missing.
    match fs::canonicalize(p) {
        Ok(c) => c,
        Err(_) => p.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn publish_read_verify_and_sweep() {
        let dir = tempfile::tempdir().unwrap();
        let ops = FsOps;
        let key = BlockKey(0x1234_5678_9abc_def0);
        let path = blob_path(dir.path(), RecordKind::Page, key);
        ops.publish(&path, b"hello kv").unwrap();
        let crc = crc32(b"hello kv");
        let data = read_verified(&ops, &path, 8, crc).unwrap();
        assert_eq!(data, b"hello kv");
        assert!(matches!(
            read_verified(&ops, &path, 8, crc ^ 1),
            Err(BlobReadError::Corrupt(_))
        ));
        assert!(matches!(
            read_verified(&ops, &path, 9, crc),
            Err(BlobReadError::Corrupt(_))
        ));
        // Stale temp + orphan file sweep; referenced file survives.
        let tmp = path.with_file_name(".stale.1.2.tmp");
        fs::write(&tmp, b"x").unwrap();
        let orphan = blob_path(dir.path(), RecordKind::Page, BlockKey(99));
        fs::create_dir_all(orphan.parent().unwrap()).unwrap();
        fs::write(&orphan, b"orphan").unwrap();
        let (temps, orphans) = sweep_blob_dir(dir.path(), std::slice::from_ref(&path)).unwrap();
        assert_eq!((temps, orphans), (1, 1));
        assert!(path.is_file());
        assert!(!orphan.exists());
        // unlink missing is Ok.
        ops.unlink(&orphan).unwrap();
        ops.unlink(&path).unwrap();
        assert_eq!(
            read_verified(&ops, &path, 8, crc),
            Err(BlobReadError::Missing)
        );
    }
}
