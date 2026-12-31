//! Whole-file content hashing for disk-KV fingerprint inputs.
//!
//! Kept separate from `disk_tier.rs` (already near the 1000-line hygiene
//! limit): `compute_layout_fingerprint` only samples the model file, so a
//! projection / LoRA-style entry keyed by file name alone would silently
//! reuse cached KV after the file's contents were edited in place. Hashing
//! the full file contents closes that hole.

use anyhow::{Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use xxhash_rust::xxh3::Xxh3;

/// Streaming `xxh3_128` of the whole file. Fails loudly if the file
/// cannot be opened or read: a fingerprint must never silently fall back
/// to a name-only identity.
pub fn hash_file_content(path: &Path) -> Result<u128> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut hasher = Xxh3::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).with_context(|| format!("reading {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.digest128())
}
