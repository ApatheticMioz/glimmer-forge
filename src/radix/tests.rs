//! End-to-end radix regression tests at the `RadixKvManager` level.
//! These exercise the two failure modes that shipped in v0.3.6:
//! `SnapCache` evictions dropping SWA payloads instead of spilling to
//! the disk tier, and `find_and_resolve_snap` reporting the
//! snap-filtered match as the structural prefix length. All fixtures
//! are CPU-only: blocks are inserted directly (as in the per-module
//! tests) and snap payloads are small fixed-size markers.

use super::blocks::{hash_span, BlockLoc, RadixBlock, RadixKvManager};
use super::disk_tier::{DiskKvTier, FreeSpaceProvider, HEADER_LEN};
use super::ram_tier::RamKvTier;
use super::restore::restore_diag_is_warn;
use super::snaps::{SnapCache, SnapTier, SwaTailSnap};
use crate::engine::KV_GLOBAL_PAGE;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

struct GenerousSpace;
impl FreeSpaceProvider for GenerousSpace {
    fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> {
        Some((u64::MAX / 2, 1u64 << 40))
    }
}

fn make_disk_tier(root: &Path) -> DiskKvTier {
    DiskKvTier::open_with_provider(root, 0x9e37_79b9_79b9_79b9, 1 << 30, Arc::new(GenerousSpace))
        .unwrap()
        .0
}

fn wait_disk_writes(rkv: &RadixKvManager, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while rkv.disk_writes() < n {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {n} disk writes (got {})",
            rkv.disk_writes()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// Insert one `Resident` full-page block per 128-token chunk and
/// return the chunk hashes in order.
fn insert_resident_chain(rkv: &mut RadixKvManager, tokens: &[u32]) -> Vec<u64> {
    let mut hashes = Vec::new();
    let mut cur_hash = 0u64;
    for (idx, chunk) in tokens.chunks_exact(KV_GLOBAL_PAGE).enumerate() {
        let h = hash_span(cur_hash, chunk);
        let last = idx + 1 == tokens.len() / KV_GLOBAL_PAGE;
        rkv.blocks.insert(
            h,
            RadixBlock {
                hash: h,
                parent_hash: cur_hash,
                block_idx: idx,
                block_len: chunk.len(),
                loc: BlockLoc::Resident(idx as i32),
                pin_children: u32::from(!last),
                resident_children: u32::from(!last),
                last_tick: 1,
            },
        );
        hashes.push(h);
        cur_hash = h;
    }
    hashes
}

fn snap(hash: u64, marker: u8, tick: u64, tier: SnapTier) -> SwaTailSnap {
    SwaTailSnap {
        hash,
        swa_bytes: vec![marker; 16],
        dflash_k: Some(vec![0xD1; 4]),
        dflash_v: Some(vec![0xD2; 4]),
        hidraft_q8: None,
        last_tick: tick,
        tier,
    }
}

#[test]
fn test_snap_cache_eviction_spills_to_disk_and_restores_interleaved_threads() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(64);
    rkv.swa_snaps = SnapCache::new(48); // holds exactly three 16-byte snaps
    rkv.ram_tier = RamKvTier::new(32); // holds exactly two 16-byte pages
    rkv.disk_tier = Some(make_disk_tier(dir.path()));

    // Main builds a 1024-token prefix: TurnCkpt at 512, Reply at 1024.
    let main_tokens: Vec<u32> = (1..=1024).collect();
    let hashes = insert_resident_chain(&mut rkv, &main_tokens);
    let (h_ckpt, h_reply) = (hashes[3], hashes[7]);
    rkv.insert_snap_with_disk_spill(snap(h_ckpt, 0xAA, 10, SnapTier::TurnCkpt));
    rkv.insert_snap_with_disk_spill(snap(h_reply, 0xAB, 11, SnapTier::Reply));

    // Sub1 runs four turns, each inserting a snap (evicting under the
    // tight budget) and spilling a KV page into the tight RAM tier.
    for turn in 0..4u32 {
        let sub_tokens: Vec<u32> =
            (10_000 + turn * 1_000..10_000 + turn * 1_000 + 128).collect();
        let h = hash_span(0, &sub_tokens);
        rkv.insert_snap_with_disk_spill(snap(h, 0x51 + turn as u8, 20 + turn as u64, SnapTier::Reply));
        rkv.ram_tier.insert_page(h, &[0x55; 16], 0, 0, KV_GLOBAL_PAGE as u16);
    }
    assert_eq!(rkv.swa_snaps.snap_evictions, 3, "Main Reply + two Sub snaps evicted");
    assert!(rkv.ram_tier.evictions() > 0, "tight RAM tier must spill/evict");
    assert!(rkv.ram_tier.used_bytes() <= 32);
    assert!(!rkv.swa_snaps.contains_key(&h_reply), "Main Reply evicted from the cache");
    assert!(
        rkv.disk_snaps.contains(&h_reply),
        "evicted Main Reply must spill to disk, not be dropped"
    );
    wait_disk_writes(&rkv, 3);

    // Main resumes with an appended turn: full 1024-token prefix,
    // restored from disk, with no snap miss.
    let miss_before = rkv.miss_no_snap;
    let mut resume = main_tokens.clone();
    resume.extend(9000..9016);
    let (found, longest, reason) = rkv.find_and_resolve_snap(&resume, 30, 16);
    assert_eq!(reason, "ok");
    let found = found.expect("Main resume must find its Reply snap on disk");
    assert_eq!((found.matched_len, found.snap_tier, longest), (1024, "disk", 1024));
    assert_eq!(found.resolved.swa_bytes, vec![0xAB; 16]);
    assert_eq!(rkv.miss_no_snap, miss_before, "interleaved resume must not count a snap miss");
    assert_eq!((rkv.disk_errors(), rkv.disk_dropped()), (0, 0));
}

#[test]
fn test_restore_diag_reports_true_structural_prefix_without_snap() {
    let mut rkv = RadixKvManager::new(64);
    // Structural pages run to 5120 tokens; the only snap sits at 128.
    let base: Vec<u32> = (1..=5120).collect();
    let hashes = insert_resident_chain(&mut rkv, &base);
    rkv.swa_snaps.insert(snap(hashes[0], 0x11, 1, SnapTier::Reply));
    let mut prompt = base.clone();
    prompt.extend(9000..9010);

    assert_eq!(rkv.structural_prefix_len(&prompt), 5120);
    let miss_before = rkv.miss_no_snap;
    let (found, longest, reason) = rkv.find_and_resolve_snap(&prompt, 2, 16);
    assert_eq!(reason, "ok");
    let found = found.expect("the 128-token snap must still match");
    assert_eq!(found.matched_len, 128, "snap-backed restore only reaches 128");
    assert!(longest >= 512, "structural prefix must not collapse to the snap length");
    assert_eq!(longest, 5120);
    assert_eq!(rkv.miss_no_snap, miss_before + 1);
    // The diagnostic gap (5120 vs 128) is a snap-loss warning, not debug.
    assert!(restore_diag_is_warn(false, longest, found.matched_len));
    assert!(!restore_diag_is_warn(false, 512, 128), "sub-4096 gaps stay debug");
    assert!(restore_diag_is_warn(true, 0, 0), "restore failures always warn");
}

#[test]
fn test_disk_snap_corrupt_or_missing_falls_back_to_earlier_ckpt_and_clears_ghost() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(16);
    rkv.disk_tier = Some(make_disk_tier(dir.path()));
    let tokens: Vec<u32> = (1..=512).collect();
    let hashes = insert_resident_chain(&mut rkv, &tokens);
    let (h128, h512) = (hashes[0], hashes[3]);
    let disk = rkv.disk_tier.as_ref().unwrap();
    assert!(disk.enqueue_snap(h128, Arc::from(vec![0x11u8; 16])));
    assert!(disk.enqueue_snap(h512, Arc::from(vec![0x22u8; 16])));
    rkv.disk_snaps.insert(h128);
    rkv.disk_snaps.insert(h512);
    wait_disk_writes(&rkv, 2);

    // Corrupt the 512-token snap payload so its checksum fails.
    let snap_path = rkv
        .disk_tier
        .as_ref()
        .unwrap()
        .namespace_dir
        .join(format!("snp_{h512:016x}.fgsnp"));
    assert!(snap_path.exists());
    let mut data = std::fs::read(&snap_path).unwrap();
    data[HEADER_LEN] ^= 0xff;
    std::fs::write(&snap_path, data).unwrap();

    let miss_before = rkv.miss_no_snap;
    let mut resume = tokens;
    resume.extend(9000..9010);
    let (found, longest, reason) = rkv.find_and_resolve_snap(&resume, 2, 16);
    assert_eq!(reason, "ok", "corrupt snap must fall back, not fail the restore");
    let found = found.expect("earlier checkpoint must survive");
    assert_eq!((found.matched_len, found.snap_tier, longest), (128, "disk", 512));
    assert_eq!(found.resolved.swa_bytes, vec![0x11; 16]);
    assert!(!rkv.disk_snaps.contains(&h512), "ghost hash must be cleared");
    assert!(rkv.disk_snaps.contains(&h128));
    assert!(rkv.disk_errors() >= 1, "corrupt read must count a disk error");
    assert!(rkv.miss_no_snap > miss_before);
    assert!(!snap_path.exists(), "corrupt record must be quarantined");
}
