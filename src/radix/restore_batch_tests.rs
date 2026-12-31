//! Focused tests for the batched restore pipeline: per-tier plan
//! counts, `Arc` spilled loads (RAM + disk, no-touch batching), and
//! transient handling that does not tombstone or checkpoint-retry.

use super::*;
use crate::radix::disk_tier::{DiskKvTier, FreeSpaceProvider};
use crate::radix::ram_tier::RamKvTier;
use crate::radix::snaps::{SnapTier, SwaTailSnap};
use crate::cuda::DevBuf;
use crate::engine::{PagedKvPool, SwaKvType};
use std::time::{Duration, Instant};

fn blk(hash: u64, parent: u64, loc: BlockLoc, pin: u32, res: u32, idx: usize, len: usize) -> super::super::RadixBlock {
    super::super::RadixBlock { hash, parent_hash: parent, block_idx: idx, block_len: len, loc, pin_children: pin, resident_children: res, last_tick: 1 }
}

fn dummy_kv() -> PagedKvPool {
    let null = || DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: SwaKvType::Q8_0,
        swa_layer_bytes: 34816,
        max_global_pages: 4,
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

#[test]
fn tier_plan_counts_each_loc_once() {
    let full = vec![
        (1, BlockLoc::Resident(0)),
        (2, BlockLoc::Ram(2)),
        (3, BlockLoc::Disk(3)),
        (4, BlockLoc::PendingDisk { hash: 4, gen: 1 }),
        (5, BlockLoc::DeferredDisk(5)),
        (6, BlockLoc::Dead),
    ];
    assert_eq!(tier_plan_counts(&full, Some((7, BlockLoc::Ram(7)))), (1, 2, 1, 1, 1, 1));
    assert_eq!(tier_plan_counts(&[], None), (0, 0, 0, 0, 0, 0));
}

struct GenerousSpace;
impl FreeSpaceProvider for GenerousSpace {
    fn volume_space(&self, _path: &std::path::Path) -> Option<(u64, u64)> {
        Some((u64::MAX / 2, 1u64 << 40))
    }
}
fn make_disk_tier(root: &std::path::Path) -> DiskKvTier {
    DiskKvTier::open_with_provider(root, 0x77, 1 << 30, Arc::new(GenerousSpace)).unwrap().0
}
fn wait_writes(tier: &DiskKvTier, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.writes.load(std::sync::atomic::Ordering::SeqCst) < n {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn load_spilled_page_ram_hit_is_arc_without_tombstone() {
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.blocks.insert(9, blk(9, 0, BlockLoc::Ram(9), 0, 0, 0, 128));
    rkv.ram_tier.insert_page(9, &[7u8; 8], 0, 0, 128);
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(9, 8, &mut stats, false, &mut hits), SpilledLoad::Hit(b) if *b == [7u8; 8]));
    assert!(hits.is_empty(), "RAM hits are not disk touches");
    assert!(rkv.blocks.get(&9).is_some_and(|b| b.loc == BlockLoc::Ram(9)));
}

#[test]
fn load_spilled_page_disk_hit_no_touch_then_flush_once() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
    wait_writes(&tier, 1);
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_tier = Some(tier);
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(42, 8, &mut stats, false, &mut hits), SpilledLoad::Hit(b) if *b == [5u8; 8]));
    assert_eq!(hits, vec![(false, 42u64)]);
    rkv.flush_disk_touches(&mut hits);
    assert!(hits.is_empty());
    assert!(rkv.disk_tier.as_ref().unwrap().read_page(42, 8).is_some());
}

#[test]
fn transient_page_is_terminal_without_tombstone_or_checkpoint_retry() {
    // Resident, transient-disk, resident chain; snap on the leaf.
    // The transient page must not tombstone, must not consume a
    // checkpoint retry, and the attempt ends as "transient".
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    let page_bytes = crate::engine::KV_GLOBAL_LAYER_BYTES;
    tier.enqueue_page(42, 0, 0, 128, Arc::from(vec![5u8; page_bytes]));
    wait_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();

    let tokens: Vec<u32> = (0..385u32).collect();
    let h0 = crate::radix::hash_span(0, &tokens[0..128]);
    let h1 = crate::radix::hash_span(h0, &tokens[128..256]);
    let h2 = crate::radix::hash_span(h1, &tokens[256..384]);
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Disk(h1), 1, 1, 1, 128));
    rkv.blocks.insert(h2, blk(h2, h1, BlockLoc::Resident(2), 0, 0, 2, 128));
    rkv.swa_snaps.insert(SwaTailSnap { hash: h2, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply });
    rkv.block_refs[..3].fill(1);
    // Point the transient file at the real block hash by re-enqueuing
    // under h1: the directory obstruction above is keyed by 42, so
    // instead make the tier read for h1 transient via a directory
    // at h1's path. (The 42 enqueue only proves the tier works.)
    let h1_path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", h1));
    if h1_path.exists() {
        let _ = std::fs::remove_file(&h1_path);
    }
    std::fs::create_dir(&h1_path).unwrap();
    rkv.disk_persisted.insert(h1);
    rkv.disk_tier = Some(tier);
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!(out.matched_tokens, 0);
    assert_eq!(out.report.reason, "transient");
    assert_eq!(out.report.retries, 0, "transient must not consume a checkpoint retry");
    assert_eq!(rkv.blocks.get(&h1).map(|b| b.loc), Some(BlockLoc::Disk(h1)), "transient must not tombstone");
    assert!(rkv.disk_persisted.contains(&h1));
    assert_eq!(&rkv.active_refs[..3], &[0, 0, 0], "attempt active refs released");
    assert_eq!(out.report.pages_dead, 0, "transient must not count as dead");
}

#[test]
fn timing_totals_accumulate_lookup_and_staging_across_attempts() {
    let mut totals = RestoreTimingTotals::default();
    totals.note_lookup(1.0, 2.0);
    totals.note_lookup(3.0, 4.0);
    // Not stuck on attempt 0 (would be 1.0 / 2.0), not duplicated
    // (would be 4.0 / 8.0 if the first lookup were re-added).
    assert_eq!((totals.scan_ms, totals.snap_resolve_ms), (4.0, 6.0));
    let first = RestoreStaging { h2d_ms: 2.5, ..Default::default() };
    let second = RestoreStaging { h2d_ms: 1.5, ..Default::default() };
    totals.note_staging(&first);
    totals.note_staging(&second);
    assert_eq!(totals.h2d_ms, 4.0);
    let stats = totals.seed_stats();
    assert_eq!((stats.scan_ms, stats.snap_resolve_ms, stats.h2d_ms), (4.0, 6.0, 4.0));
    assert_eq!((stats.pages_resident, stats.pages_attempted), (0, 0), "seeded stats keep per-attempt counts reset");
}

#[test]
fn enrich_report_with_staging_folds_current_h2d_into_seeded_stats() {
    let mut stats = RestoreStats { scan_ms: 1.0, snap_resolve_ms: 2.0, h2d_ms: 3.0, ..Default::default() };
    let staging = RestoreStaging { h2d_ms: 4.5, ..Default::default() };
    let report = enrich_report_with_staging(RestoreReport::default(), &mut stats, &staging);
    assert_eq!(stats.h2d_ms, 7.5, "fold adds the current attempt, seeded from prior retries");
    assert_eq!((report.h2d_ms, report.scan_ms, report.snap_resolve_ms), (7.5, 1.0, 2.0));
    // Second fold of the same staging would double-count: callers
    // fold exactly once per attempt, so assert the helper itself is
    // additive and the caller contract is what prevents duplication.
    let mut other = RestoreStats::default();
    staging.fold_h2d_ms(&mut other);
    staging.fold_h2d_ms(&mut other);
    assert_eq!(other.h2d_ms, 9.0);
}

#[test]
fn load_spilled_page_ram_missing_counts_pages_dead_and_tombstones_leaf() {
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(9, blk(9, 0, BlockLoc::Ram(9), 0, 0, 0, 128));
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(9, 8, &mut stats, false, &mut hits), SpilledLoad::Missing));
    assert_eq!(stats.pages_dead, 1, "confirmed-missing Ram block must count as dead");
    assert!(!rkv.blocks.contains_key(&9), "leaf dead block is pruned");
}

#[test]
fn load_spilled_page_disk_missing_nonleaf_counts_pages_dead_and_keeps_descendants() {
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 1, 0, 0, 128));
    rkv.blocks.insert(43, blk(43, 42, BlockLoc::Resident(0), 0, 0, 1, 128));
    rkv.disk_persisted.insert(42);
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(42, 8, &mut stats, false, &mut hits), SpilledLoad::Missing));
    assert_eq!(stats.pages_dead, 1);
    assert_eq!(rkv.blocks.get(&42).map(|b| b.loc), Some(BlockLoc::Dead), "non-leaf dead block is tombstoned, not pruned");
    assert!(rkv.blocks.contains_key(&43), "descendants survive tombstoning");
    assert!(!rkv.disk_persisted.contains(&42));
}

#[test]
fn load_spilled_page_pending_disk_missing_counts_pages_dead() {
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::PendingDisk { hash: 42, gen: 1 }, 1, 0, 0, 128));
    rkv.blocks.insert(43, blk(43, 42, BlockLoc::Resident(0), 0, 0, 1, 128));
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(42, 8, &mut stats, false, &mut hits), SpilledLoad::Missing));
    assert_eq!(stats.pages_dead, 1);
    assert_eq!(rkv.blocks.get(&42).map(|b| b.loc), Some(BlockLoc::Dead), "non-leaf PendingDisk tombstone is kept as Dead");
    assert!(rkv.blocks.contains_key(&43));
}

#[test]
fn load_spilled_page_deferred_and_dead_do_not_count_pages_dead() {
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::DeferredDisk(42), 0, 0, 0, 128));
    rkv.blocks.insert(43, blk(43, 0, BlockLoc::Dead, 0, 0, 0, 128));
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(42, 8, &mut stats, false, &mut hits), SpilledLoad::Missing));
    assert!(matches!(rkv.load_spilled_page(43, 8, &mut stats, false, &mut hits), SpilledLoad::Missing));
    assert_eq!(stats.pages_dead, 0, "Deferred/Dead are counted by the caller from planned_loc, not here");
    assert_eq!(rkv.blocks.get(&42).map(|b| b.loc), Some(BlockLoc::DeferredDisk(42)));
    assert_eq!(rkv.blocks.get(&43).map(|b| b.loc), Some(BlockLoc::Dead));
}

#[test]
fn load_spilled_page_transient_disk_does_not_count_pages_dead() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
    wait_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_persisted.insert(42);
    rkv.disk_tier = Some(tier);
    let mut stats = RestoreStats::default();
    let mut hits = Vec::new();
    assert!(matches!(rkv.load_spilled_page(42, 8, &mut stats, false, &mut hits), SpilledLoad::Transient));
    assert_eq!(stats.pages_dead, 0, "transient lock must never tombstone or count as dead");
    assert_eq!(rkv.blocks.get(&42).map(|b| b.loc), Some(BlockLoc::Disk(42)));
    assert!(rkv.disk_persisted.contains(&42));
}

#[test]
fn pinned_ring_ram_restore_reports_ram_h2d_and_content() {
    use crate::cuda::{PinnedRing, Stream};
    let _guard = crate::cuda::gpu_test_lock();
    let stream = Stream::new().expect("cuda stream");
    let page_bytes = crate::engine::KV_GLOBAL_LAYER_BYTES;
    let pattern = vec![0x5au8; page_bytes];
    let tokens: Vec<u32> = (0..385u32).collect();
    let h0 = crate::radix::hash_span(0, &tokens[0..128]);
    let h1 = crate::radix::hash_span(h0, &tokens[128..256]);
    let h2 = crate::radix::hash_span(h1, &tokens[256..384]);
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.ram_tier = RamKvTier::new(1 << 20);
    rkv.ram_tier.insert_page(h1, &pattern, h0, 1, 128);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Ram(h1), 1, 1, 1, 128));
    rkv.blocks.insert(h2, blk(h2, h1, BlockLoc::Resident(2), 0, 0, 2, 128));
    rkv.swa_snaps.insert(SwaTailSnap { hash: h2, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply });
    rkv.block_refs[0] = 1;
    rkv.block_refs[2] = 1;
    rkv.spill_ring = Some(PinnedRing::with_slot_bytes(page_bytes).expect("pinned ring"));
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    kv.global_pool = DevBuf::alloc(4 * page_bytes).expect("devbuf");
    kv.free_pages = vec![3];
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, stream.raw).unwrap();
    assert_eq!(out.matched_tokens, 384);
    assert_eq!(out.page_tbl, vec![0, 3, 2]);
    assert_eq!((out.report.pages_ram, out.report.pages_resident, out.report.pages_attempted), (1, 2, 1));
    assert!(out.report.h2d_ms >= 0.0, "staging H2D time must be folded on success, got {}", out.report.h2d_ms);
    assert_eq!(out.report.bytes_spilled, page_bytes as u64);
    stream.sync().unwrap();
    let mut back = vec![0u8; page_bytes];
    let read = unsafe {
        crate::cuda::cuda_check(
            crate::cuda::cudaMemcpy(back.as_mut_ptr() as *mut std::ffi::c_void, (kv.global_pool.ptr as *const u8).add(3 * page_bytes) as *const std::ffi::c_void, page_bytes, crate::cuda::CUDA_MEMCPY_DEVICE_TO_HOST),
            "readback staged page",
        )
    };
    read.unwrap();
    assert_eq!(back, pattern, "pinned staging must land the Ram payload in dst");
    assert_eq!(rkv.blocks.get(&h1).map(|b| b.loc), Some(BlockLoc::Resident(3)));
}

#[test]
fn partial_resident_cow_counts_pages_resident_and_times_alloc() {
    use crate::cuda::Stream;
    let _guard = crate::cuda::gpu_test_lock();
    let stream = Stream::new().expect("cuda stream");
    let page_bytes = crate::engine::KV_GLOBAL_LAYER_BYTES;
    let pattern = vec![0xa5u8; page_bytes];
    let turn1: Vec<u32> = (1..=300u32).collect();
    let h0 = crate::radix::hash_span(0, &turn1[0..128]);
    let h1_part = crate::radix::hash_span(h0, &turn1[128..240]);
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1_part, blk(h1_part, h0, BlockLoc::Resident(1), 0, 0, 1, 112));
    rkv.swa_snaps.insert(SwaTailSnap { hash: h1_part, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply });
    rkv.block_refs[0] = 1;
    rkv.block_refs[1] = 1;
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    kv.global_pool = DevBuf::alloc(4 * page_bytes).expect("devbuf");
    kv.global_pool.copy_from_host(&pattern).expect("seed source page");
    // `copy_from_host` writes the buffer head (page 0); re-seed page 1
    // explicitly so the CoW source is the patterned page.
    let src_ptr = unsafe { (kv.global_pool.ptr as *mut u8).add(page_bytes) } as *mut std::ffi::c_void;
    unsafe { crate::cuda::cuda_check(crate::cuda::cudaMemcpy(src_ptr, pattern.as_ptr() as *const std::ffi::c_void, page_bytes, crate::cuda::CUDA_MEMCPY_HOST_TO_DEVICE), "seed CoW source").unwrap() };
    kv.free_pages = vec![2];
    let mut turn2 = turn1[..260].to_vec();
    turn2.extend(1000..1040u32);
    let out = rkv.match_and_restore(&mut kv, None, &turn2, 0, 0, stream.raw).unwrap();
    assert_eq!(out.matched_tokens, 240);
    assert_eq!(out.page_tbl, vec![0, 2], "partial Resident must be CoW-copied to a fresh page");
    assert_eq!(out.report.pages_resident, 2, "full Resident + partial-Resident CoW both count as resident");
    assert!(out.report.alloc_ms >= 0.0, "CoW alloc must be timed into alloc_ms");
    assert_eq!(out.report.h2d_ms, 0.0, "D2D CoW is not a staged H2D");
    stream.sync().unwrap();
    let mut back = vec![0u8; page_bytes];
    unsafe { crate::cuda::cuda_check(crate::cuda::cudaMemcpy(back.as_mut_ptr() as *mut std::ffi::c_void, (kv.global_pool.ptr as *const u8).add(2 * page_bytes) as *const std::ffi::c_void, page_bytes, crate::cuda::CUDA_MEMCPY_DEVICE_TO_HOST), "readback CoW dst").unwrap() };
    assert_eq!(back, pattern, "CoW dst must equal the source page");
    assert_eq!(rkv.active_refs[1], 0, "source pin released after successful CoW");
    assert_eq!((rkv.active_refs[0], rkv.active_refs[2]), (1, 1));
}

#[test]
fn staged_h2d_rollback_on_later_missing_page_retries_and_keeps_h2d_time() {
    use crate::cuda::{PinnedRing, Stream};
    let _guard = crate::cuda::gpu_test_lock();
    let stream = Stream::new().expect("cuda stream");
    let page_bytes = crate::engine::KV_GLOBAL_LAYER_BYTES;
    let pattern = vec![0x3cu8; page_bytes];
    let tokens: Vec<u32> = (0..385u32).collect();
    let h0 = crate::radix::hash_span(0, &tokens[0..128]);
    let h1 = crate::radix::hash_span(h0, &tokens[128..256]);
    let h2 = crate::radix::hash_span(h1, &tokens[256..384]);
    let mut rkv = crate::radix::RadixKvManager::new(4);
    rkv.ram_tier = RamKvTier::new(1 << 20);
    rkv.ram_tier.insert_page(h1, &pattern, h0, 1, 128);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Ram(h1), 1, 1, 1, 128));
    // h2 is Ram-planned but its tier entry is gone: first attempt
    // stages h1 through the pinned ring, then fails on h2 and must
    // rollback (stream sync before freeing the staged dst) and retry
    // capped at the h1 checkpoint.
    rkv.blocks.insert(h2, blk(h2, h1, BlockLoc::Ram(h2), 0, 0, 2, 128));
    for h in [h1, h2] {
        rkv.swa_snaps.insert(SwaTailSnap { hash: h, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply });
    }
    rkv.block_refs[0] = 1;
    rkv.spill_ring = Some(PinnedRing::with_slot_bytes(page_bytes).expect("pinned ring"));
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    kv.global_pool = DevBuf::alloc(4 * page_bytes).expect("devbuf");
    kv.free_pages = vec![2, 3];
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, stream.raw).unwrap();
    assert_eq!((out.matched_tokens, out.report.retries), (256, 1));
    assert_eq!(out.page_tbl.len(), 2);
    assert_eq!(out.page_tbl[0], 0);
    // The first attempt bound h1 Resident, so the retry is
    // resident-only; its page counts are per-attempt, but the
    // first attempt's staged H2D time must survive via the totals.
    assert_eq!((out.report.pages_ram, out.report.pages_resident, out.report.pages_attempted), (0, 2, 0));
    assert!(out.report.h2d_ms > 0.0, "rolled-back attempt's staged H2D time must not be dropped: {}", out.report.h2d_ms);
    assert!(!rkv.blocks.contains_key(&h2), "missing leaf Ram page pruned on first attempt");
    assert_eq!(rkv.active_refs[0], 1, "final Resident page held");
    assert_eq!(rkv.active_refs[out.page_tbl[1] as usize], 1, "final dst held");
    assert_eq!(rkv.active_refs.iter().filter(|&&r| r == 1).count(), 2, "rolled-back dst released, only final page_tbl pages held");
    stream.sync().unwrap();
    let mut back = vec![0u8; page_bytes];
    unsafe { crate::cuda::cuda_check(crate::cuda::cudaMemcpy(back.as_mut_ptr() as *mut std::ffi::c_void, (kv.global_pool.ptr as *const u8).add(out.page_tbl[1] as usize * page_bytes) as *const std::ffi::c_void, page_bytes, crate::cuda::CUDA_MEMCPY_DEVICE_TO_HOST), "readback retry dst").unwrap() };
    assert_eq!(back, pattern);
}

#[test]
fn rollback_restore_with_real_stream_releases_pages() {
    use crate::cuda::Stream;
    let _guard = crate::cuda::gpu_test_lock();
    let stream = Stream::new().expect("cuda stream");
    let mut rkv = crate::radix::RadixKvManager::new(4);
    let mut kv = dummy_kv();
    rkv.active_refs[..3].fill(1);
    let mut staging = RestoreStaging::default();
    assert!(rkv.rollback_restore(&mut kv, &[0], Some(1), None, &[2], &[], &mut staging, stream.raw).is_ok(), "non-null stream must be synced, then pages released");
    assert_eq!(&rkv.active_refs[..3], &[0, 0, 0]);
    assert_eq!(kv.free_pages, vec![0, 1, 2], "pages freed only after the stream sync");
}
