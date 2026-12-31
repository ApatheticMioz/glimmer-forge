//! End-to-end radix regression tests at the `RadixKvManager` level.
//! These exercise the two failure modes that shipped in v0.3.6:
//! `SnapCache` evictions dropping SWA payloads instead of spilling to
//! the disk tier, and `find_and_resolve_snap` reporting the
//! snap-filtered match as the structural prefix length. All fixtures
//! are CPU-only: blocks are inserted directly (as in the per-module
//! tests) and snap payloads are small fixed-size markers.

use super::blocks::{hash_span, BlockLoc, RadixBlock, RadixKvManager};
use super::disk_tier::{
    min_free_bytes, DiskKvTier, DiscoveredBlock, FreeSpaceProvider, HEADER_LEN,
};
use super::ram_tier::RamKvTier;
use super::restore::restore_diag_is_warn;
use super::snaps::{SnapCache, SnapTier, SwaTailSnap};
use crate::engine::{KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE, PagedKvPool};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

struct GenerousSpace;
impl FreeSpaceProvider for GenerousSpace {
    fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> {
        Some((u64::MAX / 2, 1u64 << 40))
    }
}

/// Mutable volume-space provider: tests can flip `free` mid-run
/// while the disk writer thread keeps polling it (Issue #20).
struct MutableSpace {
    free: AtomicU64,
    total: u64,
}

impl MutableSpace {
    fn set_free(&self, free: u64) {
        self.free.store(free, Ordering::SeqCst);
    }
}

impl FreeSpaceProvider for MutableSpace {
    fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> {
        Some((self.free.load(Ordering::SeqCst), self.total))
    }
    fn on_reclaimed(&self, bytes: u64) {
        self.free.fetch_add(bytes, Ordering::SeqCst);
    }
}

const DISK_FP: u128 = 0x9e37_79b9_79b9_79b9;

fn make_disk_tier(root: &Path) -> DiskKvTier {
    DiskKvTier::open_with_provider(root, DISK_FP, 1 << 30, Arc::new(GenerousSpace))
        .unwrap()
        .0
}

fn dummy_kv() -> PagedKvPool {
    use crate::cuda::DevBuf;
    use crate::engine::SwaKvType;
    let null = || DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: SwaKvType::Q8_0,
        swa_layer_bytes: 34816,
        max_global_pages: 8,
        max_swa_slots: 1,
        global_pool: null(),
        swa_pool: null(),
        hidraft_q_ring: null(),
        hidraft_q_pos: null(),
        hidraft_q_tmp: null(),
        free_pages: Vec::new(),
        layer_to_pool_idx: Vec::new(),
    }
}

/// Reopen the disk tier on `root` and populate a fresh manager from
/// what `DiskTier::open` rediscovered, mirroring the discovery
/// population in `RadixKvManager::new_with_tiers` (Disk blocks,
/// `disk_persisted`, second-pass `pin_children`, `disk_snaps`).
fn restart_manager(root: &Path) -> (RadixKvManager, Vec<DiscoveredBlock>, Vec<u64>) {
    let (tier, discovered, snaps) = DiskKvTier::open_with_provider(
        root,
        DISK_FP,
        1 << 30,
        Arc::new(GenerousSpace),
    )
    .unwrap();
    let mut rkv = RadixKvManager::new(64);
    rkv.disk_tier = Some(tier);
    rkv.disk_snaps.extend(snaps.clone());
    for d in &discovered {
        rkv.disk_persisted.insert(d.hash);
        rkv.blocks.insert(
            d.hash,
            RadixBlock {
                hash: d.hash,
                parent_hash: d.parent_hash,
                block_idx: d.block_idx as usize,
                block_len: d.block_len as usize,
                loc: BlockLoc::Disk(d.hash),
                pin_children: 0,
                resident_children: 0,
                last_tick: 0,
            },
        );
    }
    for d in &discovered {
        if d.parent_hash != 0 {
            if let Some(par) = rkv.blocks.get_mut(&d.parent_hash) {
                par.pin_children += 1;
            }
        }
    }
    (rkv, discovered, snaps)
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

/// Wait until the writer has written or dropped `n` jobs in total.
/// Below the free-space reserve a write is dropped rather than
/// written, so `wait_disk_writes` alone would hang forever.
fn wait_disk_processed(rkv: &RadixKvManager, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while rkv.disk_writes() + rkv.disk_dropped() < n {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {n} processed disk jobs (writes {} dropped {})",
            rkv.disk_writes(),
            rkv.disk_dropped()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn wait_tier_dropped(tier: &DiskKvTier, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.dropped_count() < n {
        assert!(Instant::now() < deadline, "timed out waiting for {n} dropped disk jobs");
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn wait_tier_writes(tier: &DiskKvTier, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.writes.load(Ordering::SeqCst) < n {
        assert!(Instant::now() < deadline, "timed out waiting for {n} disk writes");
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

/// Spill one session through the small tiers: its 512-token chain is
/// inserted Resident, each page is pushed through the 32-byte RAM tier
/// (16-byte pages, so two pages survive and earlier pages are forwarded
/// to disk), and its final-page snap goes through the 16-byte SnapCache
/// (one DFlash-stripped snap survives; the next session's snap evicts
/// this one to disk). `expected_disk_jobs` counts every enqueue so the
/// caller can `wait_disk_processed` before restoring. The four-page
/// chains (12 pages across three sessions) exceed the 8-page
/// `RadixKvManager::new(8)` GPU fixture, so no session stays Resident.
fn spill_session(
    rkv: &mut RadixKvManager,
    tokens: &[u32],
    marker: u8,
    tick: u64,
    expected_disk_jobs: &mut u64,
) -> Vec<u64> {
    let hashes = insert_resident_chain(rkv, tokens);
    for (idx, &h) in hashes.iter().enumerate() {
        let parent_hash = if idx == 0 { 0 } else { hashes[idx - 1] };
        let evicted = rkv.ram_tier.insert_page(h, &[marker; 16], parent_hash, idx as u32, KV_GLOBAL_PAGE as u16);
        let mut forwarded_pages: Vec<u64> = Vec::new();
        if let Some(disk) = rkv.disk_tier.as_ref() {
            for (ev_hash, ev_entry) in evicted.pages {
                if disk.enqueue_page(
                    ev_hash,
                    ev_entry.parent_hash,
                    ev_entry.block_idx,
                    ev_entry.block_len,
                    Arc::from(ev_entry.bytes),
                ) {
                    forwarded_pages.push(ev_hash);
                }
                *expected_disk_jobs += 1;
            }
            for (ev_hash, ev_entry) in evicted.snaps {
                disk.enqueue_snap(ev_hash, Arc::from(ev_entry.swa_bytes));
                *expected_disk_jobs += 1;
            }
        }
        for ev_hash in forwarded_pages {
            rkv.disk_persisted.insert(ev_hash);
            if let Some(blk) = rkv.blocks.get_mut(&ev_hash) {
                blk.loc = BlockLoc::Disk(ev_hash);
            }
        }
    }
    for &h in &hashes {
        if rkv.ram_tier.contains_page(h) {
            if let Some(blk) = rkv.blocks.get_mut(&h) {
                blk.loc = BlockLoc::Ram(h);
            }
        }
    }
    let snap_evictions_before = rkv.swa_snaps.snap_evictions;
    rkv.insert_snap_with_disk_spill(snap(*hashes.last().expect("session chain is non-empty"), marker, tick, SnapTier::Reply));
    *expected_disk_jobs += rkv.swa_snaps.snap_evictions - snap_evictions_before;
    hashes
}

type CheckpointHit = (Option<(usize, &'static str, Vec<u8>)>, usize, &'static str);
fn restore_checkpoint(rkv: &mut RadixKvManager, tokens: &[u32], tick: u64) -> CheckpointHit {
    let mut prompt = tokens.to_vec();
    prompt.extend(9000..9016);
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&prompt, tick, 16, None);
    (
        found.map(|found| (found.matched_len, found.snap_tier, found.resolved.swa_bytes.clone())),
        longest,
        reason,
    )
}

fn restore_is_disk_hit(rkv: &mut RadixKvManager, tokens: &[u32], marker: u8, tick: u64) -> bool {
    let (found, _longest, reason) = restore_checkpoint(rkv, tokens, tick);
    let Some((matched_len, snap_tier, bytes)) = found else {
        return false;
    };
    reason == "ok" && matched_len == 512 && snap_tier == "disk" && bytes == vec![marker; 16]
}

fn tally_restore(
    rkv: &mut RadixKvManager,
    tokens: &[u32],
    marker: u8,
    tick: u64,
    restored: &mut usize,
    attempts: &mut usize,
) {
    *attempts += 1;
    if restore_is_disk_hit(rkv, tokens, marker, tick) {
        *restored += 1;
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
    wait_disk_writes(&rkv, 3);
    rkv.reconcile_disk_acks(); // commit acks promote pending snaps to disk_snaps
    assert!(
        rkv.disk_snaps.contains(&h_reply),
        "evicted Main Reply must spill to disk, not be dropped"
    );

    // Main resumes with an appended turn: full 1024-token prefix,
    // restored from disk, with no snap miss.
    let miss_before = rkv.miss_no_snap;
    let mut resume = main_tokens.clone();
    resume.extend(9000..9016);
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&resume, 30, 16, None);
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
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&prompt, 2, 16, None);
    assert_eq!(reason, "ok");
    let found = found.expect("the 128-token snap must still match");
    assert_eq!(found.matched_len, 128, "snap-backed restore only reaches 128");
    assert!(longest >= 512, "structural prefix must not collapse to the snap length");
    assert_eq!(longest, 5120);
    assert_eq!(rkv.miss_no_snap, miss_before + 1);
    // The diagnostic decision depends on reason/retries/failure and,
    // for `no_snap_match` only, on whether any structural prefix was
    // seen: a healthy `ok` restore stays debug even when the
    // structural chain runs past the snap length, and a true cold
    // `no_snap_match` (no structural prefix) stays debug, while a
    // matched-prefix `no_snap_match` / `snap_missing` still warns.
    assert!(!restore_diag_is_warn("ok", 0, 0, false), "healthy ok restore stays debug despite structural gap");
    assert!(!restore_diag_is_warn("no_snap_match", 0, 0, false), "cold no_snap_match with no structural prefix stays debug");
    assert!(restore_diag_is_warn("no_snap_match", 512, 0, false), "matched-prefix no_snap_match warns");
    assert!(restore_diag_is_warn("snap_missing", 512, 0, false), "matched-prefix snap_missing warns");
    assert!(restore_diag_is_warn("snap_missing", 0, 0, false), "any other non-ok reason warns even with no structural prefix");
    assert!(restore_diag_is_warn("no_snap_match", 0, 1, false), "retried cold miss warns");
    assert!(restore_diag_is_warn("no_snap_match", 0, 0, true), "failed cold miss warns");
    assert!(restore_diag_is_warn("ok", 0, 1, false), "retried restore warns");
    assert!(restore_diag_is_warn("ok", 0, 0, true), "restore failures always warn");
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
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&resume, 2, 16, None);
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

#[test]
fn test_evict_one_leaf_clears_disk_spilled_snap_for_resident_leaf_and_preserves_ram_child() {
    // Resident victim: its snap was spilled to disk by SnapCache eviction.
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.swa_snaps = SnapCache::new(16); // holds exactly one 16-byte snap
    rkv.disk_tier = Some(make_disk_tier(dir.path()));
    let hashes = insert_resident_chain(&mut rkv, &(1..=128u32).collect::<Vec<_>>());
    let h_res = hashes[0];
    rkv.insert_snap_with_disk_spill(snap(h_res, 0xAA, 1, SnapTier::Reply));
    rkv.insert_snap_with_disk_spill(snap(0xBEEF, 0xBB, 2, SnapTier::Reply)); // evicts h_res
    wait_disk_writes(&rkv, 1);
    rkv.reconcile_disk_acks();
    assert!(rkv.disk_snaps.contains(&h_res), "snap must be spilled to disk first");
    rkv.disk_persisted.insert(h_res); // page was persisted earlier
    rkv.block_refs[0] = 1;
    let mut kv = dummy_kv();
    assert!(rkv.evict_one_leaf(&mut kv), "resident leaf must be evictable");
    assert!(!rkv.blocks.contains_key(&h_res));
    assert!(!rkv.disk_snaps.contains(&h_res), "stale disk_snaps orphan for resident victim");
    assert!(!rkv.disk_persisted.contains(&h_res), "stale disk_persisted orphan for resident victim");
    assert!(!rkv.swa_snaps.contains_key(&h_res));
    assert_eq!(rkv.evictions, 1);

    // Resident parent with a durable Ram child is not a leaf: it must stay,
    // and the child's Ram/disk state must survive until the child is gone.
    let dir2 = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.swa_snaps = SnapCache::new(16);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.disk_tier = Some(make_disk_tier(dir2.path()));
    let tokens: Vec<u32> = (1..=256).collect();
    let hashes = insert_resident_chain(&mut rkv, &tokens);
    let (h_root, h_child) = (hashes[0], hashes[1]);
    rkv.blocks.insert(
        h_root,
        RadixBlock { hash: h_root, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 1, resident_children: 0, last_tick: 1 },
    );
    rkv.blocks.insert(
        h_child,
        RadixBlock { hash: h_child, parent_hash: h_root, block_idx: 1, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Ram(h_child), pin_children: 0, resident_children: 0, last_tick: 2 },
    );
    rkv.ram_tier.insert_page(h_child, &[0x55; 8], h_root, 1, KV_GLOBAL_PAGE as u16);
    rkv.insert_snap_with_disk_spill(snap(h_child, 0xCC, 1, SnapTier::Reply));
    rkv.insert_snap_with_disk_spill(snap(0xBEEF, 0xDD, 2, SnapTier::Reply)); // evicts child snap
    wait_disk_writes(&rkv, 1);
    rkv.reconcile_disk_acks();
    assert!(rkv.disk_snaps.contains(&h_child), "child snap must be spilled to disk first");
    rkv.disk_persisted.insert(h_child);
    rkv.block_refs[0] = 1;
    let mut kv = dummy_kv();
    assert!(!rkv.evict_one_leaf(&mut kv), "parent with durable Ram child is not a leaf");
    assert!(rkv.blocks.contains_key(&h_root) && rkv.blocks.contains_key(&h_child));
    assert!(rkv.ram_tier.contains_page(h_child));
    assert!(rkv.disk_snaps.contains(&h_child) && rkv.disk_persisted.contains(&h_child));
    assert_eq!(rkv.evictions, 0);
    // Once the child leaf is pruned, the parent becomes evictable.
    assert!(rkv.prune_spilled_block(h_child));
    assert!(rkv.evict_one_leaf(&mut kv), "resident root becomes a leaf after child removal");
    assert!(!rkv.blocks.contains_key(&h_root) && !rkv.blocks.contains_key(&h_child));
    assert_eq!(rkv.evictions, 1);
}

#[test]
fn test_disk_tier_restart_recovers_spilled_snaps_and_falls_back_on_partial_pages() {
    let dir = tempfile::tempdir().unwrap();
    let tokens: Vec<u32> = (1..=512).collect();
    // Pre-shutdown: pages are Resident; only the first two pages are
    // persisted to disk, while SnapCache evictions spill all three
    // snaps (128, 256 and 512) to disk. The 512 snap's parent pages
    // (256, 384) never reach disk before shutdown.
    let hashes = {
        let mut rkv = RadixKvManager::new(64);
        rkv.swa_snaps = SnapCache::new(16);
        rkv.disk_tier = Some(make_disk_tier(dir.path()));
        let hashes = insert_resident_chain(&mut rkv, &tokens);
        let disk = rkv.disk_tier.as_ref().unwrap();
        assert!(disk.enqueue_page(hashes[0], 0, 0, KV_GLOBAL_PAGE as u16, Arc::from(vec![0x11u8; 8])));
        assert!(disk.enqueue_page(hashes[1], hashes[0], 1, KV_GLOBAL_PAGE as u16, Arc::from(vec![0x22u8; 8])));
        rkv.disk_persisted.insert(hashes[0]);
        rkv.disk_persisted.insert(hashes[1]);
        rkv.insert_snap_with_disk_spill(snap(hashes[0], 0x11, 1, SnapTier::Reply));
        rkv.insert_snap_with_disk_spill(snap(hashes[1], 0x22, 2, SnapTier::Reply)); // evicts 128 snap
        rkv.insert_snap_with_disk_spill(snap(hashes[3], 0x33, 3, SnapTier::Reply)); // evicts 256 snap
        rkv.insert_snap_with_disk_spill(snap(0xBEEF, 0xFF, 4, SnapTier::Reply)); // evicts 512 snap
        assert_eq!(rkv.swa_snaps.snap_evictions, 3);
        wait_disk_writes(&rkv, 5); // 2 pages + 3 snaps
        rkv.reconcile_disk_acks();
        assert!(rkv.disk_snaps.contains(&hashes[3]), "512 snap must spill to disk pre-shutdown");
        hashes
    }; // RadixKvManager + DiskKvTier dropped: clean shutdown

    // Restart on the same tempdir: only the complete chain is
    // rediscovered; the orphan 512 snap is recorded but unreachable.
    let (mut rkv, discovered, snaps) = restart_manager(dir.path());
    let mut found_blocks: Vec<u64> = discovered.iter().map(|d| d.hash).collect();
    found_blocks.sort_unstable();
    let mut expected: Vec<u64> = vec![hashes[0], hashes[1]];
    expected.sort_unstable();
    assert_eq!(found_blocks, expected, "only persisted pages rediscover");
    assert!(snaps.contains(&hashes[3]), "orphan 512 snap is rediscovered");

    let mut resume = tokens;
    resume.extend(9000..9010);
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&resume, 2, 16, None);
    assert_eq!(reason, "ok", "restart must fall back, not return 0 or loop");
    let found = found.expect("complete-chain checkpoint must restore after restart");
    assert_eq!((found.matched_len, found.snap_tier, longest), (256, "disk", 256));
    assert_eq!(found.resolved.swa_bytes, vec![0x22; 16], "deepest complete-chain snap, not the orphan 512");
    assert_eq!(rkv.miss_no_snap, 0);
}

#[test]
fn issue20_below_reserve_pingpong_evicts_and_restores() {
    // Exact Issue #20 volume geometry: a 512 GiB volume reserves
    // 1/16 = 32 GiB. Free space starts generous (64 GiB) and then
    // drops to 26.5 GiB, below the reserve, before session work.
    const TOTAL_BYTES: u64 = 512 << 30;
    const GENEROUS_FREE: u64 = 64 << 30;
    const BELOW_RESERVE_FREE: u64 = (26 << 30) + (512 << 20); // 26.5 GiB
    const MAX_BYTES: u64 = 2048;
    let reserve = min_free_bytes(TOTAL_BYTES);
    assert_eq!(reserve, 32 << 30, "512 GiB volume reserves 1/16 = 32 GiB");
    assert!(GENEROUS_FREE > reserve && BELOW_RESERVE_FREE < reserve);
    // Byte-scaled analogue of the real geometry (56.17 GiB of cache vs a
    // 5.5 GiB deficit): a reserve override keeps the deficit winnable at
    // unit-test byte sizes, so `used_bytes >= deficit` holds and eviction
    // (plus `on_reclaimed` free growth) covers it instead of the writer
    // black-holing every below-reserve write.
    const SCALED_RESERVE: u64 = 2000;
    const SCALED_GENEROUS_FREE: u64 = 4000;
    const SCALED_BELOW_RESERVE_FREE: u64 = 1500;

    let dir = tempfile::tempdir().unwrap();
    let space = Arc::new(MutableSpace { free: AtomicU64::new(SCALED_GENEROUS_FREE), total: TOTAL_BYTES });
    let mut rkv = RadixKvManager::new(8);
    rkv.swa_snaps = SnapCache::new(16);
    rkv.ram_tier = RamKvTier::new(32);
    let provider: Arc<dyn FreeSpaceProvider> = space.clone();
    rkv.disk_tier = Some(
        DiskKvTier::open_with_provider_and_reserve(dir.path(), DISK_FP, MAX_BYTES, provider, Some(SCALED_RESERVE))
            .unwrap()
            .0,
    );

    // Older prior pages while free is generous: 12 records of
    // HEADER_LEN + 112 = 156 bytes, 1872 bytes total. That is below
    // MAX_BYTES but most of it, so evicting the older files can cover
    // many 60-byte (HEADER_LEN + 16) below-reserve records -- the
    // byte-scaled analogue of the 5.5 GiB (32 - 26.5) shortfall, which
    // cannot be allocated as real files in a unit test. The volume
    // and reserve numbers above stay exact; only tier byte sizes are
    // scaled down, and later writes push used_bytes over MAX_BYTES
    // so the cap-eviction path is the one that should run.
    let mut expected_disk_jobs = 0u64;
    {
        let disk = rkv.disk_tier.as_ref().unwrap();
        for i in 0..12u64 {
            disk.enqueue_page(
                0xF00D_0000 + i,
                0,
                i as u32,
                KV_GLOBAL_PAGE as u16,
                Arc::from(vec![0xF0u8; 112]),
            );
            expected_disk_jobs += 1;
        }
    }
    wait_disk_writes(&rkv, expected_disk_jobs);
    assert_eq!((rkv.disk_writes(), rkv.disk_dropped()), (12, 0));
    assert_eq!(rkv.disk_used_bytes(), 12 * (HEADER_LEN as u64 + 112));
    assert!(rkv.disk_used_bytes() < MAX_BYTES && rkv.disk_used_bytes() * 2 > MAX_BYTES);
    // Feasible below-reserve deficit: the existing cache (1872 B, the
    // scaled 56.17 GiB) covers the scaled 5.5 GiB shortfall.
    let scaled_deficit = SCALED_RESERVE + (HEADER_LEN as u64 + 16) - SCALED_BELOW_RESERVE_FREE;
    assert!(rkv.disk_used_bytes() >= scaled_deficit, "used {} < deficit {}", rkv.disk_used_bytes(), scaled_deficit);

    space.set_free(SCALED_BELOW_RESERVE_FREE);

    // Tracked path under the same below-reserve pressure: a
    // `PendingDisk { gen }` block must be promoted to `Disk` by a
    // `Committed` ack through `reconcile_disk_acks`, with evictions.
    {
        let gen = rkv
            .disk_tier
            .as_ref()
            .unwrap()
            .enqueue_page_tracked(0x1A77_0001, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([0x7Au8; 16]))
            .expect("tracked enqueue under below-reserve pressure");
        rkv.blocks.insert(0x1A77_0001, RadixBlock {
            hash: 0x1A77_0001, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE,
            loc: BlockLoc::PendingDisk { hash: 0x1A77_0001, gen }, pin_children: 0, resident_children: 0, last_tick: 1,
        });
        expected_disk_jobs += 1;
        wait_disk_writes(&rkv, expected_disk_jobs);
        assert!(rkv.disk_evictions() > 0, "below-reserve tracked write must evict older files");
        rkv.reconcile_disk_acks();
        assert_eq!(rkv.blocks.get(&0x1A77_0001).map(|b| b.loc), Some(BlockLoc::Disk(0x1A77_0001)));
        assert!(rkv.disk_persisted.contains(&0x1A77_0001));
    }

    let main_tokens: Vec<u32> = (1..=512).collect();
    let long_tokens: Vec<u32> = (10_001..=10_512).collect();
    let medium_tokens: Vec<u32> = (20_001..=20_512).collect();
    let mut restored = 0usize;
    let mut attempts = 0usize;

    let main_hashes = spill_session(&mut rkv, &main_tokens, 0xA1, 10, &mut expected_disk_jobs);
    let long_hashes = spill_session(&mut rkv, &long_tokens, 0xA2, 20, &mut expected_disk_jobs);
    wait_disk_processed(&rkv, expected_disk_jobs);
    // Long's snap evicted Main's snap to disk; Main must recover 512
    // tokens from disk despite free space being below the reserve.
    tally_restore(&mut rkv, &main_tokens, 0xA1, 30, &mut restored, &mut attempts);

    let medium_hashes = spill_session(&mut rkv, &medium_tokens, 0xA3, 40, &mut expected_disk_jobs);
    wait_disk_processed(&rkv, expected_disk_jobs);
    tally_restore(&mut rkv, &long_tokens, 0xA2, 50, &mut restored, &mut attempts);
    tally_restore(&mut rkv, &main_tokens, 0xA1, 51, &mut restored, &mut attempts);

    // Flush Medium's snap out of the one-entry SnapCache.
    {
        let snap_evictions_before = rkv.swa_snaps.snap_evictions;
        rkv.insert_snap_with_disk_spill(snap(0xF1A5, 0xFF, 60, SnapTier::Reply));
        expected_disk_jobs += rkv.swa_snaps.snap_evictions - snap_evictions_before;
    }
    wait_disk_processed(&rkv, expected_disk_jobs);
    tally_restore(&mut rkv, &medium_tokens, 0xA3, 70, &mut restored, &mut attempts);
    tally_restore(&mut rkv, &long_tokens, 0xA2, 71, &mut restored, &mut attempts);
    tally_restore(&mut rkv, &main_tokens, 0xA1, 72, &mut restored, &mut attempts);

    let mut disk_page_hits = 0usize;
    if let Some(disk) = rkv.disk_tier.as_ref() {
        for hashes in [&main_hashes, &long_hashes, &medium_hashes] {
            if disk.read_page(hashes[0], 16).is_some() {
                disk_page_hits += 1;
            }
        }
    }

    assert_eq!(attempts, 6);
    let (disk_evictions, disk_dropped, disk_writes) = (rkv.disk_evictions(), rkv.disk_dropped(), rkv.disk_writes());
    eprintln!(
        "issue20: disk_evictions={disk_evictions} disk_dropped={disk_dropped} disk_writes={disk_writes} disk_used_bytes={} restored={restored}/{attempts} disk_page_hits={disk_page_hits}/3 reserve={reserve} below_reserve_free={BELOW_RESERVE_FREE} scaled_reserve={SCALED_RESERVE} scaled_below_reserve_free={SCALED_BELOW_RESERVE_FREE} max_bytes={MAX_BYTES}",
        rkv.disk_used_bytes()
    );
    assert!(
        disk_evictions > 0,
        "issue20: below-reserve writes must evict older disk files instead of black-holing: disk_evictions={disk_evictions} disk_dropped={disk_dropped} restored={restored}/{attempts}"
    );
    assert_eq!(
        restored, attempts,
        "issue20: every alternating restore must recover its 512-token disk checkpoint: restored={restored}/{attempts} disk_evictions={disk_evictions} disk_dropped={disk_dropped}"
    );
    assert_eq!(
        disk_page_hits, 3,
        "issue20: spilled first pages must be readable from disk, not black-holed: disk_page_hits={disk_page_hits}/3 restored={restored}/{attempts} disk_dropped={disk_dropped}"
    );
}

#[test]
fn resilience_unwinnable_deficit_preserves_cache_and_retry_falls_back() {
    // (a) Unwinnable below-reserve deficit: the writer drops the new write
    // and preserves the existing cache instead of wiping it.
    let dir = tempfile::tempdir().unwrap();
    let space = Arc::new(MutableSpace { free: AtomicU64::new(u64::MAX / 2), total: 1u64 << 40 });
    let provider: Arc<dyn FreeSpaceProvider> = space.clone();
    let tier = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, provider).unwrap().0;
    tier.enqueue_page(0xA1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 8]));
    while tier.writes.load(Ordering::SeqCst) == 0 { std::thread::sleep(Duration::from_millis(2)); }
    space.set_free(1);
    tier.enqueue_page(0xA2, 0xA1, 1, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 8]));
    while tier.dropped_count() == 0 { std::thread::sleep(Duration::from_millis(2)); }
    assert_eq!(&*tier.read_page(0xA1, 8).unwrap(), &[1u8; 8], "existing cache preserved");
    assert!(tier.read_page(0xA2, 8).is_none(), "unwinnable write dropped");
    drop(tier);
    // Bounded-retry cap lands on the deepest surviving earlier checkpoint.
    let mut rkv = RadixKvManager::new(8);
    let hashes = insert_resident_chain(&mut rkv, &(1..=512u32).collect::<Vec<_>>());
    rkv.blocks.get_mut(&hashes[2]).unwrap().loc = BlockLoc::Ram(hashes[2]); // dead: no Ram entry
    rkv.swa_snaps.insert(snap(hashes[1], 0x11, 1, SnapTier::Reply));
    rkv.swa_snaps.insert(snap(hashes[3], 0x22, 2, SnapTier::Reply));
    // `hashes[2]` has a child, so leaf-only pruning keeps it and the subtree.
    assert!(!rkv.prune_spilled_block(hashes[2]));
    assert!(rkv.blocks.contains_key(&hashes[2]) && rkv.blocks.contains_key(&hashes[3]));
    let mut prompt: Vec<u32> = (1..=512).collect();
    prompt.extend(9000..9010);
    let (found, _longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&prompt, 3, 16, Some(256));
    assert_eq!(reason, "ok");
    let found = found.expect("earlier checkpoint survives, not 0");
    assert_eq!((found.matched_len, found.resolved.swa_bytes.clone()), (256, vec![0x11u8; 16]));
}

#[test]
fn resilience_bounded_retry_missing_page_and_root() {
    // Drive the real `'restore_retry` loop in `match_and_restore` on CPU:
    // a zero-SWA pool makes `swa_slot_bytes = 33 * 0 * 34816 = 0`, so an
    // empty snap payload passes length validation with no CUDA SWA copy
    // (the `restore.rs` dummy-kv pattern, with `n_swa_layers = 0`).
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let zero_snap = |hash: u64, tick: u64| SwaTailSnap { hash, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: tick, tier: SnapTier::Reply };
    let prompt: Vec<u32> = (1..=512u32).chain(9000..9010).collect();
    let mut rkv = RadixKvManager::new(8);
    let hashes = insert_resident_chain(&mut rkv, &(1..=512u32).collect::<Vec<_>>());
    rkv.blocks.get_mut(&hashes[3]).unwrap().loc = BlockLoc::Disk(hashes[3]); // missing bytes, no disk tier
    rkv.swa_snaps.insert(zero_snap(hashes[1], 1));
    rkv.swa_snaps.insert(zero_snap(hashes[3], 2));
    // First match selects 512 (`hashes[3]`); its missing Disk page prunes
    // it and retries capped at `3 * 128 = 384`, landing on `hashes[1]`.
    let out = rkv.match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!((out.matched_tokens, out.page_tbl, out.df_restored, out.hd_restored), (256, vec![0, 1], false, None), "retry must restore 256, not 0");
    assert!(!rkv.blocks.contains_key(&hashes[3]), "missing Disk page must be pruned");
    assert!(rkv.blocks.contains_key(&hashes[1]));
    // Missing root is terminal (`i == 0`): return 0 without spinning.
    let mut rkv = RadixKvManager::new(8);
    let hashes = insert_resident_chain(&mut rkv, &(1..=256u32).collect::<Vec<_>>());
    rkv.blocks.get_mut(&hashes[0]).unwrap().loc = BlockLoc::Disk(hashes[0]);
    rkv.swa_snaps.insert(zero_snap(hashes[1], 1));
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &(1..=256u32).chain(9000..9010).collect::<Vec<_>>(), 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!((out.matched_tokens, out.page_tbl, out.df_restored, out.hd_restored), (0, Vec::new(), false, None));
    assert!(rkv.blocks.contains_key(&hashes[0]), "missing non-leaf root is kept so durable descendants are not destroyed");
    assert!(rkv.blocks.contains_key(&hashes[1]));
    assert!(rkv.active_refs.iter().all(|&r| r == 0));
}

#[test]
fn resilience_restore_pinning_protects_planned_ram_pages() {
    // (c) `pin_page` (used by `match_and_restore` for planned Ram pages)
    // shields a planned page from eviction when a spill insert into a
    // tiny tier runs during restore.
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(2 * KV_GLOBAL_LAYER_BYTES);
    rkv.ram_tier.insert_page(1, &vec![1u8; KV_GLOBAL_LAYER_BYTES], 0, 0, KV_GLOBAL_PAGE as u16);
    rkv.ram_tier.insert_page(2, &vec![2u8; KV_GLOBAL_LAYER_BYTES], 1, 1, KV_GLOBAL_PAGE as u16);
    rkv.ram_tier.pin_page(1);
    rkv.ram_tier.insert_page(3, &vec![3u8; KV_GLOBAL_LAYER_BYTES], 2, 2, KV_GLOBAL_PAGE as u16);
    assert!(rkv.ram_tier.contains_page(1), "pinned planned page survives spill pressure");
    assert!(!rkv.ram_tier.contains_page(2), "unpinned page is the eviction victim");
    assert!(rkv.ram_tier.contains_page(3));
    rkv.ram_tier.unpin_page(1);
    rkv.ram_tier.insert_page(4, &vec![4u8; KV_GLOBAL_LAYER_BYTES], 3, 3, KV_GLOBAL_PAGE as u16);
    assert!(!rkv.ram_tier.contains_page(1), "once unpinned, page is evictable again");
}

#[test]
fn resilience_pending_disk_late_commit_and_stale_drop_gen() {
    // (d) Late commit ack must not overwrite a restored Resident block.
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page_tracked(0x51, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([5u8; 8]));
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(0x51, RadixBlock { hash: 0x51, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.disk_tier = Some(tier);
    while rkv.disk_writes() == 0 { std::thread::sleep(Duration::from_millis(2)); }
    rkv.reconcile_disk_acks();
    assert_eq!(rkv.blocks.get(&0x51).map(|b| b.loc), Some(BlockLoc::Resident(0)), "commit never clobbers Resident");
    assert!(rkv.disk_persisted.contains(&0x51));
    // Stale-gen drop ack must not prune a newer re-enqueued PendingDisk.
    let dir2 = tempfile::tempdir().unwrap();
    let low = Arc::new(MutableSpace { free: AtomicU64::new(1), total: 1u64 << 40 });
    let tier2 = DiskKvTier::open_with_provider(dir2.path(), DISK_FP, 1 << 30, low).unwrap().0;
    tier2.enqueue_page_tracked(0x52, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([6u8; 8]));
    while tier2.dropped_count() == 0 { std::thread::sleep(Duration::from_millis(2)); }
    let mut rkv2 = RadixKvManager::new(4);
    rkv2.blocks.insert(0x52, RadixBlock { hash: 0x52, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::PendingDisk { hash: 0x52, gen: 9999 }, pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv2.disk_tier = Some(tier2);
    rkv2.reconcile_disk_acks();
    assert_eq!(rkv2.blocks.get(&0x52).map(|b| b.loc), Some(BlockLoc::PendingDisk { hash: 0x52, gen: 9999 }), "stale drop ack must not prune newer gen");
}

#[test]
fn resilience_evict_one_leaf_never_evicts_active_child() {
    // (e) After pruning a spilled child, a stale `resident_children == 0`
    // must not let `evict_one_leaf` free a live Resident child.
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, RadixBlock { hash: 1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 2, resident_children: 0, last_tick: 1 });
    rkv.blocks.insert(2, RadixBlock { hash: 2, parent_hash: 1, block_idx: 1, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(1), pin_children: 0, resident_children: 0, last_tick: 2 });
    rkv.blocks.insert(3, RadixBlock { hash: 3, parent_hash: 1, block_idx: 2, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Ram(3), pin_children: 0, resident_children: 0, last_tick: 3 });
    rkv.active_refs[1] = 1;
    rkv.block_refs[1] = 1;
    assert!(rkv.prune_spilled_block(3));
    let mut kv = dummy_kv();
    assert!(!rkv.evict_one_leaf(&mut kv), "active descendant blocks the eviction");
    assert!(rkv.blocks.contains_key(&2) && rkv.blocks.contains_key(&1));
    assert_eq!(rkv.active_refs[1], 1);
    assert_eq!(rkv.evictions, 0);
}

#[test]
fn resilience_startup_prunes_orphan_and_cyclic_chains() {
    // (f) Orphan (missing parent), cyclic, and orphan-snap records are
    // pruned at startup and their disk files deleted.
    let dir = tempfile::tempdir().unwrap();
    {
        let tier = make_disk_tier(dir.path());
        tier.enqueue_page(0x10, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 8])); // root
        tier.enqueue_page(0x11, 0x10, 1, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 8])); // valid child
        tier.enqueue_page(0x20, 0xDEAD, 1, KV_GLOBAL_PAGE as u16, Arc::from([3u8; 8])); // orphan
        tier.enqueue_page(0x30, 0x31, 1, KV_GLOBAL_PAGE as u16, Arc::from([4u8; 8])); // cycle A->B
        tier.enqueue_page(0x31, 0x30, 0, KV_GLOBAL_PAGE as u16, Arc::from([5u8; 8])); // cycle B->A
        tier.enqueue_snap(0x99, Arc::from([9u8; 4])); // orphan snap
        while tier.writes.load(Ordering::SeqCst) < 6 { std::thread::sleep(Duration::from_millis(2)); }
    }
    let (tier, discovered, snaps) = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, Arc::new(GenerousSpace)).unwrap();
    assert_eq!(discovered.len(), 5);
    let mgr = RadixKvManager::new_with_tiers(64, 0, 0, Some((tier, discovered, snaps)), std::ptr::null_mut()).unwrap();
    let mut kept: Vec<u64> = mgr.blocks.keys().copied().collect();
    kept.sort_unstable();
    assert_eq!(kept, vec![0x10, 0x11], "only the valid root+child chain survives");
    assert!(!mgr.disk_persisted.contains(&0x20) && !mgr.disk_persisted.contains(&0x30));
    assert!(!mgr.disk_snaps.contains(&0x99), "orphan snap pruned");
    // Disk deletes are enqueued for pruned records.
    let ns = mgr.disk_tier.as_ref().unwrap().namespace_dir.clone();
    for name in ["blk_0000000000000020.fgkv", "blk_0000000000000030.fgkv", "blk_0000000000000031.fgkv", "snp_0000000000000099.fgsnp"] {
        let deadline = Instant::now() + Duration::from_secs(5);
        while ns.join(name).exists() { assert!(Instant::now() < deadline, "pruned {name} not deleted"); std::thread::sleep(Duration::from_millis(2)); }
    }
}

#[test]
fn resilience_short_page_tbl_does_not_snapshot_tail() {
    // (g) A short `page_tbl` must not snapshot a mismatched SWA tail.
    let mut rkv = RadixKvManager::new(8);
    let mut kv = dummy_kv();
    let tokens: Vec<u32> = (1..=512).collect();
    let result = rkv.insert_prefix(&mut kv, None, &tokens, &[0, 1], 0, 0, None, std::ptr::null_mut());
    assert!(result.is_ok(), "short page_tbl inserts without panicking");
    assert_eq!(rkv.swa_snaps.len(), 0, "no SWA tail snapshot from a short page_tbl");
    assert_eq!(rkv.blocks.len(), 2, "only the page_tbl-covered blocks are inserted");
    // An existing snap at the truncated `cur_hash` (256 tokens) must not
    // be bumped or DFlash-upgraded by a short `page_tbl` for 512 tokens.
    let mut rkv = RadixKvManager::new(8);
    let h256 = hash_span(hash_span(0, &tokens[0..128]), &tokens[128..256]);
    rkv.swa_snaps.insert(SwaTailSnap {
        hash: h256, swa_bytes: vec![0xEE; 16], dflash_k: None, dflash_v: None,
        hidraft_q8: None, last_tick: 42, tier: SnapTier::Reply,
    });
    let mut kv = dummy_kv();
    assert!(rkv.insert_prefix(&mut kv, None, &tokens, &[0, 1], 0, 0, None, std::ptr::null_mut()).is_ok());
    assert_eq!(rkv.blocks.len(), 2);
    let existing = rkv.swa_snaps.get_mut(&h256).expect("existing snap retained");
    assert_eq!((existing.last_tick, existing.dflash_k.is_none()), (42, true), "short page_tbl must not bump/upgrade the 256-token snap");
    assert_eq!(existing.swa_bytes, vec![0xEE; 16]);
}

#[test]
fn stale_dropped_ack_prunes_only_matching_pending_disk() {
    let low = Arc::new(MutableSpace { free: AtomicU64::new(1), total: 1u64 << 40 });
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(4);
    let tier = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, low.clone()).unwrap().0;
    // Live `Disk` block: a stale `Dropped` ack must not prune it.
    tier.enqueue_page_tracked(0xD1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 8]));
    wait_tier_dropped(&tier, 1);
    rkv.blocks.insert(0xD1, RadixBlock { hash: 0xD1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Disk(0xD1), pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.disk_persisted.insert(0xD1); rkv.disk_tier = Some(tier);
    rkv.reconcile_disk_acks();
    assert!(rkv.blocks.contains_key(&0xD1) && rkv.disk_persisted.contains(&0xD1), "stale Dropped must keep live Disk");
    // Gen-matching `PendingDisk`: the same kind of ack does prune it.
    let dir = tempfile::tempdir().unwrap();
    let tier = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, low).unwrap().0;
    let gen = tier.enqueue_page_tracked(0xD2, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 8])).unwrap();
    wait_tier_dropped(&tier, 1);
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(0xD2, RadixBlock { hash: 0xD2, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::PendingDisk { hash: 0xD2, gen }, pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.pending_disk_pages.insert(0xD2, gen); rkv.disk_tier = Some(tier);
    rkv.reconcile_disk_acks();
    assert!(!rkv.blocks.contains_key(&0xD2) && !rkv.pending_disk_pages.contains_key(&0xD2), "gen-matching Dropped prunes PendingDisk");
}

#[test]
fn evicted_ack_does_not_prune_newer_pending_disk() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(0xE1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 8]));
    wait_tier_writes(&tier, 1);
    let mut rkv = RadixKvManager::new(4);
    rkv.disk_tier = Some(tier);
    // Delete first, then a tracked replacement: the gen-less `Evicted`
    // ack precedes the `Committed` ack and must not prune the pending
    // replacement (nor clear its pending entry) before it commits.
    rkv.disk_tier.as_ref().unwrap().enqueue_delete_page(0xE1);
    let gen = rkv.disk_tier.as_ref().unwrap().enqueue_page_tracked(0xE1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 8])).unwrap();
    rkv.blocks.insert(0xE1, RadixBlock { hash: 0xE1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::PendingDisk { hash: 0xE1, gen }, pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.pending_disk_pages.insert(0xE1, gen);
    wait_disk_writes(&rkv, 2);
    rkv.reconcile_disk_acks();
    assert_eq!(rkv.blocks.get(&0xE1).map(|b| b.loc), Some(BlockLoc::Disk(0xE1)));
    assert!(rkv.disk_persisted.contains(&0xE1) && !rkv.pending_disk_pages.contains_key(&0xE1));
}

#[test]
fn dropped_pending_disk_ancestor_is_cleared_and_repersistable() {
    let dir = tempfile::tempdir().unwrap();
    let space = Arc::new(MutableSpace { free: AtomicU64::new(1), total: 1u64 << 40 });
    let tier = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, space.clone()).unwrap().0;
    let gen = tier.enqueue_page_tracked(0xA1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 8])).unwrap();
    wait_tier_dropped(&tier, 1);
    space.set_free(u64::MAX / 2);
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(0xA1, RadixBlock { hash: 0xA1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.pending_disk_pages.insert(0xA1, gen); rkv.disk_tier = Some(tier);
    rkv.reconcile_disk_acks();
    assert!(rkv.blocks.contains_key(&0xA1) && !rkv.pending_disk_pages.contains_key(&0xA1), "Resident ancestor pending must be cleared on Dropped");
    let gen2 = rkv.disk_tier.as_ref().unwrap().enqueue_page_tracked(0xA1, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 8])).unwrap();
    rkv.pending_disk_pages.insert(0xA1, gen2);
    wait_disk_writes(&rkv, 1);
    rkv.reconcile_disk_acks();
    assert!(rkv.disk_persisted.contains(&0xA1) && !rkv.pending_disk_pages.contains_key(&0xA1));
    assert_eq!(&*rkv.disk_tier.as_ref().unwrap().read_page(0xA1, 8).unwrap(), &[2u8; 8]);
}

#[test]
fn dropped_snap_ack_clears_pending_for_resident_block() {
    let dir = tempfile::tempdir().unwrap();
    let low = Arc::new(MutableSpace { free: AtomicU64::new(1), total: 1u64 << 40 });
    let tier = DiskKvTier::open_with_provider(dir.path(), DISK_FP, 1 << 30, low).unwrap().0;
    let gen = tier.enqueue_snap_tracked(0xB1, Arc::from([1u8; 8])).unwrap();
    wait_tier_dropped(&tier, 1);
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(0xB1, RadixBlock { hash: 0xB1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 0, resident_children: 0, last_tick: 1 });
    rkv.pending_disk_snaps.insert(0xB1, gen);
    rkv.disk_snaps.insert(0xB1);
    rkv.disk_tier = Some(tier);
    rkv.reconcile_disk_acks();
    assert_eq!(rkv.blocks.get(&0xB1).map(|b| b.loc), Some(BlockLoc::Resident(0)), "Resident block must survive a snap Dropped ack");
    assert!(!rkv.pending_disk_snaps.contains_key(&0xB1), "gen-matched snap pending must be cleared");
    assert!(!rkv.disk_snaps.contains(&0xB1));
}

#[test]
fn evict_one_leaf_ignores_disk_in_flight_descendants() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, RadixBlock { hash: 1, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), pin_children: 1, resident_children: 1, last_tick: 1 });
    rkv.blocks.insert(2, RadixBlock { hash: 2, parent_hash: 1, block_idx: 1, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(1), pin_children: 1, resident_children: 1, last_tick: 2 });
    rkv.blocks.insert(3, RadixBlock { hash: 3, parent_hash: 2, block_idx: 2, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(2), pin_children: 0, resident_children: 0, last_tick: 3 });
    rkv.block_refs[..3].fill(1);
    rkv.disk_tier = Some(make_disk_tier(dir.path()));
    // An in-flight snap on the leaf must not pin the whole GPU ancestor
    // chain: `evict_one_leaf` stays aligned with `count_evictable_pages`.
    rkv.disk_tier.as_ref().unwrap().in_flight_snaps.lock().unwrap_or_else(|e| e.into_inner()).insert(3, (98, Arc::from([1u8; 4])));
    let mut kv = dummy_kv();
    assert!(rkv.evict_one_leaf(&mut kv), "in-flight snap on leaf must not block GPU eviction");
    assert!(!rkv.blocks.contains_key(&3) && rkv.blocks.contains_key(&2));
    rkv.disk_tier.as_ref().unwrap().in_flight_pages.lock().unwrap_or_else(|e| e.into_inner()).insert(2, (99, Arc::from([1u8; 4])));
    assert!(rkv.evict_one_leaf(&mut kv), "in-flight page on next leaf must not block either");
    assert!(!rkv.blocks.contains_key(&2) && rkv.blocks.contains_key(&1));
    // Disk-tier eviction is different: `evict_one` still excludes
    // in-flight hashes, so the cap eviction takes hash 2, not hash 1.
    let dir2 = tempfile::tempdir().unwrap();
    let dtier = DiskKvTier::open_with_provider(dir2.path(), DISK_FP, 2 * (HEADER_LEN + 16) as u64, Arc::new(GenerousSpace)).unwrap().0;
    dtier.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_tier_writes(&dtier, 1);
    dtier.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_tier_writes(&dtier, 2);
    dtier.in_flight_pages.lock().unwrap_or_else(|e| e.into_inner()).insert(1, (999, Arc::from([1u8; 16])));
    dtier.enqueue_page(3, 0, 2, 128, Arc::from([3u8; 16])); wait_tier_writes(&dtier, 3);
    dtier.in_flight_pages.lock().unwrap_or_else(|e| e.into_inner()).remove(&1);
    assert!(dtier.read_page(1, 16).is_some(), "in-flight hash must survive disk cap eviction");
    assert!(dtier.read_page(2, 16).is_none() && dtier.read_page(3, 16).is_some());
}
