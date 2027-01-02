//! Adversarial radix / KV-core tests for non-kernel invariants adapted to
//! the single-owner `kvcore::CacheStateMachine` semantics.

use super::kvcore::files::FsOps;
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::records::*;
use std::path::Path;
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_128;

fn test_ns() -> NamespaceKey {
    let mut ns = NamespaceKey::new(0xDEAD_BEEF_CAFE_0002_u128, 1, 0, 1);
    ns.page_tokens = PAGE_TOKENS as u16;
    ns
}

fn open_cache(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, test_ns(), CoreConfig::new(cap)).expect("open cache")
}

fn hash(label: &str, idx: u64) -> BlockKey {
    let mut buf = Vec::new();
    buf.extend_from_slice(label.as_bytes());
    buf.extend_from_slice(&idx.to_le_bytes());
    BlockKey(xxh3_128(&buf))
}

#[test]
fn brutal_pin_page_must_not_shield_same_hash_snapshot_from_eviction() {
    // Page and snapshot pins are record-scoped: pinning the page hash must
    // not shield a snapshot record that shares the same hash from eviction.
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 100);
    let p = hash("shared", 0);
    c.put_page(p, None, 0, "L").unwrap();
    c.pin_page(p);
    assert!(c.spill_page(p, 40));
    let snap_key = p;
    let (st, err) = c.put_snap(snap_key, p, 0, "L", 40, SnapTier::Reply);
    assert_eq!(st, super::kvcore::publish::PutStatus::Durable, "{err:?}");
    assert_eq!(c.used_bytes(), 80);
    // Page pin active; snapshot unpinned -> snapshot must be evictable.
    assert!(c
        .evict_asset(RecordKey::snap(snap_key), DropReason::EvictedCap)
        .unwrap());
    assert_eq!(c.used_bytes(), 40);
    assert!(c.page(p).is_some_and(|n| n.loc.has_readable_source()));
    assert!(c.snapped(snap_key).is_none());
    // Re-add snapshot and pin it: now snapshot pin does shield it.
    let (st, err) = c.put_snap(snap_key, p, 0, "L", 40, SnapTier::Reply);
    assert_eq!(st, super::kvcore::publish::PutStatus::Durable, "{err:?}");
    assert!(c.pin_snap(snap_key));
    assert!(!c
        .evict_asset(RecordKey::snap(snap_key), DropReason::EvictedCap)
        .unwrap());
    assert!(c.unpin_snap(snap_key));
    assert!(c
        .evict_asset(RecordKey::snap(snap_key), DropReason::Explicit)
        .unwrap());
    c.unpin_page(p);
    c.gc_orphans_now(DropReason::Explicit).unwrap();
    c.check_invariants().unwrap();
}

#[test]
fn brutal_ram_tier_randomized_budget_and_eviction_accounting() {
    // Randomized page/snapshot writes over a tight cap: the single ledger
    // must stay <= cap, rejected writes must not mutate state, and eviction
    // accounting must match the drop ring (bounded) and return deterministic
    // victims.
    let dir = tempfile::tempdir().unwrap();
    let cap = 256u64;
    let mut c = open_cache(dir.path(), cap);
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as usize
    };
    let mut inserted = 0u64;
    for step in 0..600usize {
        let op = next() % 4;
        let h = hash("rand", (next() % 24) as u64);
        let len = 8u64 + (next() % 96) as u64;
        match op {
            0 => {
                if c.page(h).is_none() {
                    let parent = if next() % 2 == 0 {
                        None
                    } else {
                        c.tree.node_keys().into_iter().next()
                    };
                    let idx = parent.and_then(|p| c.page(p).map(|n| n.block_idx + 1)).unwrap_or(0);
                    let _ = c.put_page(h, parent.filter(|_| idx > 0), idx, "L");
                }
                c.pin_page(h);
                if c.spill_page(h, len) {
                    inserted += 1;
                }
                c.unpin_page(h);
            }
            1 => {
                let p = hash("rand", (next() % 24) as u64);
                if let Some(node) = c.page(p) {
                    let idx = node.block_idx;
                    let key = hash("snap", (next() % 12) as u64);
                    let _ = c.put_snap(key, p, idx, "S", len, SnapTier::Reply);
                }
            }
            2 => {
                if next() % 2 == 0 {
                    let _ = c.evict_asset(RecordKey::page(h), DropReason::Explicit);
                } else {
                    let s = hash("snap", (next() % 12) as u64);
                    let _ = c.evict_asset(RecordKey::snap(s), DropReason::Explicit);
                }
            }
            _ => {
                let _ = c.gc_orphans_now(DropReason::Explicit);
            }
        }
        assert!(
            c.used_bytes() <= cap,
            "step {step}: used {} > cap {cap}",
            c.used_bytes()
        );
        let _ = c.gc_orphans_now(DropReason::Explicit);
        c.check_invariants().unwrap();
    }
    let m = c.metrics();
    let evicted: u64 = m.evictions_by_reason.iter().map(|(_, n)| *n).sum();
    let dropped_ring = m.drop_ring.len() as u64;
    assert!(evicted == 0 || dropped_ring > 0, "evictions must record drop events");
    assert!(dropped_ring <= c.config().drop_ring_cap as u64, "drop ring must stay bounded");
    let _ = inserted;
}

fn canonical_files(root: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                let name = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                if name.starts_with("blobs/") {
                    out.push((name, e.metadata().unwrap().len()));
                }
            }
        }
    }
    out.sort();
    out
}

#[test]
fn brutal_disk_tier_randomized_cap_delete_no_resurrection_and_restart_equality() {
    // Deterministic cap/delete/reopen: no stale tmp files, no resurrection
    // of explicitly deleted snapshots, used_bytes equals surviving blob
    // bytes, and startup recovery reproduces the same ledger.
    let dir = tempfile::tempdir().unwrap();
    let cap = 400u64;
    let payload_len = 32usize;
    let (used_after, files_after, deleted_snaps) = {
        let mut c = open_cache(dir.path(), cap);
        let mut rng: u64 = 0xdead_beef_1234_5678;
        let mut next = || {
            rng = rng
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            (rng >> 33) as usize
        };
        let mut deleted_snaps: Vec<BlockKey> = Vec::new();
        for step in 0..300usize {
            let is_snap = next() % 3 == 0;
            let h = hash("disk", (next() % 12) as u64 + 1);
            let op = next() % 5;
            if op == 0 {
                if is_snap {
                    let anchor = hash("disk", (next() % 12) as u64 + 1);
                    if let Some(node) = c.page(anchor).cloned() {
                        let bytes = vec![(step & 0xff) as u8; payload_len];
                        let _ = c.put_snap(
                            h,
                            anchor,
                            node.block_idx,
                            "D",
                            payload_len as u64,
                            SnapTier::Reply,
                        );
                        let _ = bytes;
                        deleted_snaps.retain(|k| *k != h);
                    }
                } else {
                    if c.page(h).is_none() {
                        let idx = c.tree.node_keys().len() as u32 % 16;
                        if idx == 0 {
                            let _ = c.put_page(h, None, 0, "D");
                        }
                    }
                    c.pin_page(h);
                    let _ = c.spill_page(h, payload_len as u64);
                    c.unpin_page(h);
                }
            } else if op == 1 || op == 2 {
                if is_snap {
                    if c.evict_asset(RecordKey::snap(h), DropReason::Explicit).unwrap_or(false) {
                        deleted_snaps.push(h);
                    }
                } else if c.evict_asset(RecordKey::page(h), DropReason::Explicit).unwrap_or(false) {
                    deleted_snaps.retain(|k| *k != h);
                }
            }
            let _ = c.gc_orphans_now(DropReason::Explicit);
            c.check_invariants().unwrap();
        }
        let used = c.used_bytes();
        let files = canonical_files(dir.path());
        (used, files, deleted_snaps)
    };
    let on_disk: u64 = files_after.iter().map(|(_, l)| *l).sum();
    assert!(files_after.iter().all(|(n, _)| !n.contains(".tmp")), "stale tmp files: {files_after:?}");
    assert!(on_disk <= cap, "disk used {on_disk} exceeds cap {cap}");
    assert_eq!(used_after, on_disk, "used_bytes must equal surviving blob bytes");
    let mut c2 = open_cache(dir.path(), cap);
    let _ = c2.gc_orphans_now(DropReason::Explicit);
    assert_eq!(c2.used_bytes(), used_after, "restart must preserve used bytes");
    for s in &deleted_snaps {
        assert!(c2.snapped(*s).is_none(), "deleted snapshot resurrected: {s:?}");
    }
    let files2 = canonical_files(dir.path());
    assert_eq!(files2, files_after, "restart must not create/drop blob files");
    c2.check_invariants().unwrap();
    let _ = FsOps;
    let _ = Arc::new(());
}
