use super::*;
use super::super::disk_tier::{DiskKvTier, FreeSpaceProvider};
use super::super::ram_tier::{RamKvTier, RamSnapEntry};
use super::super::snaps::SnapCache;
use crate::engine::KV_GLOBAL_PAGE;
use std::time::{Duration, Instant};
struct GenerousSpace;
impl FreeSpaceProvider for GenerousSpace { fn volume_space(&self, _path: &std::path::Path) -> Option<(u64, u64)> { Some((u64::MAX / 2, 1u64 << 40)) } }
fn make_disk_tier(root: &std::path::Path) -> DiskKvTier { DiskKvTier::open_with_provider(root, 0x77, 1 << 30, Arc::new(GenerousSpace)).unwrap().0 }
fn wait_disk_writes(tier: &DiskKvTier, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.writes.load(std::sync::atomic::Ordering::SeqCst) < n { assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(2)); }
}

fn blk(hash: u64, parent: u64, loc: BlockLoc, pin: u32, res: u32, idx: usize, len: usize) -> RadixBlock {
    RadixBlock { hash, parent_hash: parent, block_idx: idx, block_len: len, loc, pin_children: pin, resident_children: res, last_tick: 1 }
}
fn snap_for(hash: u64) -> SwaTailSnap {
    SwaTailSnap { hash, swa_bytes: Vec::new(), dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply }
}

#[test]
fn partial_snap_not_shadowed_by_full_page() {
    let mut rkv = RadixKvManager::new(16);
    let turn1: Vec<u32> = (1..=300u32).collect();
    let h0 = hash_span(0, &turn1[0..128]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 2, 2, 0, 128));
    let h1_part = hash_span(h0, &turn1[128..240]);
    rkv.blocks.insert(h1_part, blk(h1_part, h0, BlockLoc::Resident(1), 0, 0, 1, 112));
    rkv.swa_snaps.insert(snap_for(h1_part));
    let h1_full = hash_span(h0, &turn1[128..256]);
    rkv.blocks.insert(h1_full, blk(h1_full, h0, BlockLoc::Resident(1), 0, 0, 1, 128));
    let mut turn2 = turn1[..260].to_vec();
    turn2.extend(1000..1040u32);
    assert_eq!(rkv.find_best_match(&turn2, 3, None),
        Some((240, h1_part, vec![(h0, BlockLoc::Resident(0))], Some((h1_part, BlockLoc::Resident(1))))));
}

#[test]
fn swa_snap_hit_for_512_to_1023_token_turn_checkpoint() {
    let mut rkv = RadixKvManager::new(16);
    let prompt: Vec<u32> = (1..=600u32).collect();
    let ckpt = 592usize;
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &prompt[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, 128));
        hashes.push(h);
        cur = h;
    }
    let h_tail = hash_span(cur, &prompt[512..ckpt]);
    rkv.blocks.insert(h_tail, blk(h_tail, cur, BlockLoc::Resident(4), 0, 0, 4, ckpt - 512));
    let mut s = snap_for(h_tail);
    s.tier = SnapTier::TurnCkpt;
    rkv.swa_snaps.insert(s);
    let mut next = prompt[..ckpt].to_vec();
    next.extend(9000..9030u32);
    let expected: Vec<(u64, BlockLoc)> = hashes.iter().enumerate().map(|(i, &h)| (h, BlockLoc::Resident(i as i32))).collect();
    assert_eq!(rkv.find_best_match(&next, 2, None), Some((ckpt, h_tail, expected, Some((h_tail, BlockLoc::Resident(4))))));
}

#[test]
fn has_any_snap_across_tiers() {
    let mut rkv = RadixKvManager::new(4);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.swa_snaps.insert(snap_for(1));
    rkv.ram_tier.insert_snap(2, RamSnapEntry { swa_bytes: vec![1u8; 8].into_boxed_slice(), dflash_k: None, dflash_v: None, checksum: 0 });
    rkv.disk_snaps.insert(3);
    assert!(rkv.has_any_snap(1) && rkv.has_any_snap(2) && rkv.has_any_snap(3) && !rkv.has_any_snap(99));
}

#[test]
fn find_best_match_walks_ram_and_disk_blocks() {
    let mut rkv = RadixKvManager::new(8);
    let toks: Vec<u32> = (1..=200u32).collect();
    let h0 = hash_span(0, &toks[0..128]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Ram(h0), 1, 0, 0, 128));
    let h_tail = hash_span(h0, &toks[128..160]);
    rkv.blocks.insert(h_tail, blk(h_tail, h0, BlockLoc::Disk(h_tail), 0, 0, 1, 32));
    rkv.disk_snaps.insert(h_tail);
    let mut next = toks[..160].to_vec();
    next.extend(9000..9010u32);
    assert_eq!(rkv.find_best_match(&next, 2, None),
        Some((160, h_tail, vec![(h0, BlockLoc::Ram(h0))], Some((h_tail, BlockLoc::Disk(h_tail))))));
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
fn match_and_restore_rollback_releases_pre_pinned_resident_beyond_failure() {
    let mut rkv = RadixKvManager::new(4);
    let tokens: Vec<u32> = (0..385u32).collect();
    let h0 = hash_span(0, &tokens[0..128]);
    let h1 = hash_span(h0, &tokens[128..256]);
    let h2 = hash_span(h1, &tokens[256..384]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 0, 0, 128));
    // Middle page spilled to RAM but its tier entry is gone.
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Ram(h1), 1, 1, 1, 128));
    rkv.blocks.insert(h2, blk(h2, h1, BlockLoc::Resident(2), 0, 0, 2, 128));
    rkv.swa_snaps.insert(snap_for(h2));
    rkv.block_refs[..3].fill(1);
    let mut kv = dummy_kv();
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!((out.matched_tokens, out.page_tbl, out.df_restored, out.hd_restored), (0, Vec::new(), false, None));
    // Both pre-pinned Resident pages (index 0 in page_tbl, index 2
    // beyond the failed index 1) are released: zero active_refs leak.
    assert_eq!(&rkv.active_refs[..3], &[0, 0, 0]);
    assert!(kv.free_pages.is_empty());
    // Leaf-only pruning: the dead Ram block has a structural child, so it is
    // kept (never cascade-deleted) until its child is gone; the Resident leaf
    // is kept too and its Ram tier entry is already absent.
    assert!(rkv.blocks.contains_key(&h1));
    assert!(!rkv.ram_tier.contains_page(h1));
    assert!(rkv.blocks.contains_key(&h2));
}

#[test]
fn ghost_disk_snap_falls_back_to_earlier_checkpoint() {
    let mut rkv = RadixKvManager::new(8);
    let prompt: Vec<u32> = (1..=288u32).collect();
    let h0 = hash_span(0, &prompt[0..128]);
    let h1_full = hash_span(h0, &prompt[128..256]);
    let h_tail = hash_span(h1_full, &prompt[256..288]);
    let h_earlier = hash_span(h0, &prompt[128..240]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1_full, blk(h1_full, h0, BlockLoc::Resident(1), 0, 0, 1, 128));
    rkv.blocks.insert(h_tail, blk(h_tail, h1_full, BlockLoc::Resident(2), 0, 0, 2, 32));
    rkv.blocks.insert(h_earlier, blk(h_earlier, h0, BlockLoc::Resident(1), 0, 0, 1, 112));
    rkv.disk_snaps.insert(h_tail); // ghost: no disk tier / file behind it
    rkv.swa_snaps.insert(snap_for(h_earlier));
    let mut next = prompt; next.extend(9000..9010u32);
    let (found, longest, reason, _scan_ms, _snap_resolve_ms) = rkv.find_and_resolve_snap(&next, 2, 33 * 34816, None);
    assert_eq!(reason, "ok");
    let found = found.expect("earlier checkpoint must survive");
    assert_eq!((found.matched_len, found.snap_tier, longest), (240, "snap_cache", 288));
    assert_eq!(h_earlier, hash_span(h0, &next[128..240]));
    assert!(!rkv.disk_snaps.contains(&h_tail) && rkv.miss_no_snap >= 1);
}

#[test]
fn restore_spilled_disk_page_missing_clears_disk_sets() {
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_persisted.insert(42); rkv.disk_snaps.insert(42);
    let mut kv = dummy_kv();
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert!(!rkv.blocks.contains_key(&42) && !rkv.disk_persisted.contains(&42) && !rkv.disk_snaps.contains(&42));
}

#[test]
fn transient_disk_page_does_not_prune_live_block() {
    // Replacing the record with a directory makes `File::open` fail
    // with `PermissionDenied` (transient), never corruption.
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
    wait_disk_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_persisted.insert(42); rkv.disk_snaps.insert(42); rkv.disk_tier = Some(tier);
    let mut kv = dummy_kv();
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert!(rkv.blocks.contains_key(&42) && rkv.disk_persisted.contains(&42) && rkv.disk_snaps.contains(&42) && path.is_dir());
    assert_eq!(rkv.disk_errors(), 0, "transient read must not count as an error");
}

#[test]
fn transient_disk_snap_does_not_drop_disk_snaps() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_snap(43, Arc::from([6u8; 16]));
    wait_disk_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("snp_{:016x}.fgsnp", 43u64));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let mut rkv = RadixKvManager::new(4);
    rkv.disk_tier = Some(tier); rkv.disk_snaps.insert(43); rkv.pending_disk_snaps.insert(43, 999);
    assert!(matches!(rkv.resolve_snap(43, 1, 16), SnapResolution::Transient));
    assert!(rkv.disk_snaps.contains(&43) && rkv.pending_disk_snaps.contains_key(&43));
    assert_eq!(rkv.disk_errors(), 0);
}

#[test]
fn rollback_restore_empty_staging_needs_no_sync() {
    // All-Resident warm path: no staged H2D, so rollback must return
    // Ok without touching any event or stream.
    let mut rkv = RadixKvManager::new(4);
    let mut kv = dummy_kv();
    let mut staging = super::restore_batch::RestoreStaging::default();
    assert!(rkv.rollback_restore(&mut kv, &[], None, None, &[], &[], &mut staging, std::ptr::null_mut()).is_ok());
}

fn cache_snap(hash: u64, bytes: usize, tick: u64) -> SwaTailSnap {
    SwaTailSnap { hash, swa_bytes: vec![7u8; bytes], dflash_k: None, dflash_v: None, hidraft_q8: None, last_tick: tick, tier: SnapTier::Reply }
}

#[test]
fn snap_cache_get_arc_returns_shared_arc() {
    let mut cache = SnapCache::new(10_000);
    cache.insert(cache_snap(42, 16, 1));
    let first = cache.get_arc(42).unwrap();
    let second = cache.get_arc(42).unwrap();
    assert!(Arc::ptr_eq(&first, &second), "get_arc must share, not clone, the payload");
    assert_eq!(first.swa_bytes.len(), 16);
    assert!(cache.get_arc(99).is_none());
}

#[test]
fn find_best_match_scan_reports_structural_in_single_pass() {
    let mut rkv = RadixKvManager::new(16);
    let prompt: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &prompt[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, 128));
        hashes.push(h);
        cur = h;
    }
    rkv.swa_snaps.insert(snap_for(hashes[1]));
    let mut next = prompt;
    next.extend(9000..9010u32);
    let scan = rkv.find_best_match_scan(&next, 2, None);
    assert_eq!(scan.structural_tokens, 512, "structural prefix is snap-independent");
    assert_eq!(scan.best, Some((256, hashes[1], vec![(hashes[0], BlockLoc::Resident(0)), (hashes[1], BlockLoc::Resident(1))], None)));
}

#[test]
fn missing_page_at_257_preserves_initial_structural_in_report() {
    // 1,875 full pages = 240,000 tokens; page 257 (32,896 tokens in)
    // is spilled to RAM with no tier entry, so the first attempt must
    // retry capped at 257 * 128 and land on the 32,768-token checkpoint
    // while the report keeps the uncapped initial structural value.
    let tokens: Vec<u32> = (1..=240_001u32).collect();
    let mut rkv = RadixKvManager::new(2048);
    let mut cur = 0u64;
    let mut hashes = Vec::with_capacity(1875);
    for bidx in 0..1875usize {
        let h = hash_span(cur, &tokens[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, 128));
        hashes.push(h);
        cur = h;
    }
    rkv.swa_snaps.insert(snap_for(hashes[1874]));
    rkv.swa_snaps.insert(snap_for(hashes[255]));
    rkv.blocks.get_mut(&hashes[257]).unwrap().loc = BlockLoc::Ram(hashes[257]);
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!(out.matched_tokens, 32_768);
    assert_eq!(out.page_tbl, (0..256).collect::<Vec<i32>>());
    assert!(!out.df_restored && out.hd_restored.is_none());
    assert_eq!(out.report.tier, "vram");
    assert_eq!(out.report.initial_structural_tokens, 240_000);
    assert_eq!(out.report.effective_tokens, 32_768);
    assert_eq!(out.report.retries, 1);
    assert_eq!(out.report.missing_page_idx, Some(257));
    assert_eq!(out.report.reason, "ok");
    // New per-tier / timing fields: final attempt is 256 resident
    // pages, no spilled pages restored, timings populated.
    assert_eq!(out.report.pages_resident, 256);
    assert_eq!(out.report.pages_ram, 0);
    assert_eq!(out.report.pages_disk, 0);
    assert_eq!(out.report.pages_attempted, 0, "final attempt is resident-only");
    assert_eq!(out.report.bytes_spilled, 0);
    assert!(out.report.scan_ms >= 0.0 && out.report.alloc_ms >= 0.0);
    assert!(out.report.snap_resolve_ms >= 0.0 && out.report.snap_resolve_ms.is_finite(), "snap resolve measured separately from scan");
    assert_eq!(out.report.h2d_ms, 0.0, "first attempt died before staging; no H2D was issued");
    // Leaf-only pruning: page 257 still has structural descendants, so the
    // dead spilled parent is kept rather than cascade-deleting durable
    // descendants; its leaf descendants remain prunable one at a time.
    assert!(rkv.blocks.contains_key(&hashes[257]), "non-leaf dead page must survive leaf-only pruning");
}

#[test]
fn partial_failure_with_empty_full_pages_terminates_without_some_zero_retry() {
    // Partial-only match on page 0: a `Some(0)` retry cap would be a
    // wasted `find_best_match_scan` pass returning `None`.
    let mut rkv = RadixKvManager::new(8);
    let tokens: Vec<u32> = (0..170u32).collect();
    let h_part = hash_span(0, &tokens[0..32]);
    rkv.blocks.insert(h_part, blk(h_part, 0, BlockLoc::Ram(h_part), 0, 0, 0, 32));
    rkv.swa_snaps.insert(snap_for(h_part));
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!(out.matched_tokens, 0);
    assert!(out.page_tbl.is_empty());
    assert_eq!(out.report.retries, 0, "no redundant Some(0) retry loop");
    assert_eq!(out.report.missing_page_idx, Some(0));
    assert_eq!(out.report.effective_tokens, 0);
    assert_eq!(out.report.reason, "partial_missing");
    assert_eq!(out.report.pages_dead, 1, "tombstoned Ram partial counts once, not twice");
    assert!(!rkv.blocks.contains_key(&h_part), "dead partial page must be pruned");
}

#[test]
fn root_ram_missing_terminal_reports_pages_dead_once() {
    let mut rkv = RadixKvManager::new(4);
    let tokens: Vec<u32> = (0..257u32).collect();
    let h0 = hash_span(0, &tokens[0..128]);
    let h1 = hash_span(h0, &tokens[128..256]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Ram(h0), 1, 1, 0, 128));
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Resident(1), 0, 0, 1, 128));
    rkv.swa_snaps.insert(snap_for(h1));
    rkv.block_refs[1] = 1;
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!((out.matched_tokens, out.report.reason, out.report.retries), (0, "spilled_page_missing", 0));
    assert_eq!(out.report.pages_dead, 1, "load_spilled_page tombstone must surface in the report");
    assert_eq!(&rkv.active_refs[..2], &[0, 0], "pre-pinned Resident page released on terminal missing");
}

#[test]
fn find_and_resolve_snap_times_scan_and_resolve_separately() {
    // A transient disk snap makes `resolve_snap` pay the 2+5+10 ms
    // bounded backoff, while the prefix scan over 256 tokens is
    // sub-millisecond: the two timers must not be conflated.
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    let tokens: Vec<u32> = (1..=256u32).collect();
    let h0 = hash_span(0, &tokens[0..128]);
    let h_tail = hash_span(h0, &tokens[128..160]);
    tier.enqueue_snap(h_tail, Arc::from([6u8; 16]));
    wait_disk_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("snp_{:016x}.fgsnp", h_tail));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h_tail, blk(h_tail, h0, BlockLoc::Disk(h_tail), 0, 0, 1, 32));
    rkv.disk_snaps.insert(h_tail);
    rkv.disk_tier = Some(tier);
    let mut prompt = tokens;
    prompt.extend(9000..9010u32);
    let (found, _longest, reason, scan_ms, snap_resolve_ms) = rkv.find_and_resolve_snap(&prompt, 2, 16, None);
    assert!(found.is_none() && reason == "transient");
    assert!(snap_resolve_ms >= 15.0, "snap resolve must include the transient backoff, got {snap_resolve_ms} ms");
    assert!(scan_ms >= 0.0 && scan_ms < snap_resolve_ms, "scan ({scan_ms} ms) is separate from snap resolve ({snap_resolve_ms} ms)");
    assert!(rkv.disk_snaps.contains(&h_tail), "transient snap must not be dropped");
}

#[test]
fn match_and_restore_retry_keeps_scan_and_snap_timings_finite_and_positive_scan() {
    // Leaf Disk page missing on the first attempt, earlier snap on
    // page 1: one checkpoint retry, then a resident-only success.
    let mut rkv = RadixKvManager::new(8);
    let tokens: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &tokens[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, KV_GLOBAL_PAGE));
        hashes.push(h);
        cur = h;
    }
    rkv.blocks.get_mut(&hashes[3]).unwrap().loc = BlockLoc::Disk(hashes[3]);
    rkv.swa_snaps.insert(snap_for(hashes[1]));
    rkv.swa_snaps.insert(snap_for(hashes[3]));
    let mut prompt = tokens;
    prompt.extend(9000..9010u32);
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let out = rkv.match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!((out.matched_tokens, out.page_tbl, out.report.retries), (256, vec![0, 1], 1));
    assert!(out.report.scan_ms > 0.0, "two scans accumulated, not stuck at zero: {}", out.report.scan_ms);
    assert!(out.report.snap_resolve_ms >= 0.0 && out.report.snap_resolve_ms.is_finite());
    assert!(out.report.h2d_ms == 0.0, "no staged H2D on either attempt");
    assert!(!rkv.blocks.contains_key(&hashes[3]), "missing leaf Disk page pruned on first attempt");
}

fn capture_warns<R>(f: impl FnOnce() -> R) -> (R, Vec<String>) {
    #[derive(Clone)]
    struct Buf(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Buf {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> { Ok(()) }
    }
    let sink = Arc::new(std::sync::Mutex::new(Vec::<u8>::new()));
    let subscriber = tracing_subscriber::fmt::Subscriber::builder()
        .with_max_level(tracing::Level::WARN)
        .with_ansi(false)
        .with_writer({ let sink = sink.clone(); move || Buf(sink.clone()) })
        .finish();
    let out = tracing::subscriber::with_default(subscriber, f);
    let text = String::from_utf8(sink.lock().unwrap().clone()).unwrap();
    let warns = text.lines().filter(|l| l.contains(" WARN ")).map(str::to_owned).collect();
    (out, warns)
}

#[test]
fn repeated_missing_snap_restore_is_cached_and_recovers_after_snapshot() {
    let mut rkv = RadixKvManager::new(8);
    let tokens: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &tokens[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 0, 0, bidx, KV_GLOBAL_PAGE));
        hashes.push(h);
        cur = h;
    }
    let mut prompt = tokens;
    prompt.extend(9000..9010u32);
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0;
    let miss_before = rkv.miss_no_snap;
    let (outcomes, warns) = capture_warns(|| {
        (0..20)
            .map(|_| rkv.match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut()).unwrap())
            .collect::<Vec<_>>()
    });
    assert!(outcomes.iter().all(|o| {
        o.matched_tokens == 0
            && o.report.reason == "snap_missing"
            && o.report.initial_structural_tokens == 512
    }));
    assert_eq!(rkv.miss_no_snap, miss_before + 1, "one miss decision, not one per retry");
    assert_eq!(warns.len(), 1, "one WARN for the first miss, none for cached repeats: {warns:?}");

    rkv.insert_snap_with_disk_spill(snap_for(hashes[3]));
    let (out, warns) = capture_warns(|| {
        rkv.match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut()).unwrap()
    });
    assert_eq!(out.matched_tokens, 512, "a snapshot created later must be picked up");
    assert_eq!(out.report.reason, "ok");
    assert!(warns.is_empty(), "successful hit must not warn: {warns:?}");
}

#[test]
fn estimate_matched_prefix_is_side_effect_free_and_counts_pages() {
    let mut rkv = RadixKvManager::new(16);
    let prompt: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &prompt[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, 128));
        hashes.push(h); cur = h;
    }
    rkv.swa_snaps.insert(snap_for(hashes[1]));
    let mut next = prompt; next.extend(9000..9010u32);
    rkv.tick = 5; rkv.miss_no_snap = 3; rkv.restore_miss_cache.insert(12345, ("snap_missing", 512));
    rkv.blocks.get_mut(&hashes[1]).unwrap().last_tick = 99;
    assert_eq!(rkv.estimate_matched_prefix(&next), (256, 2));
    assert_eq!((rkv.tick, rkv.miss_no_snap, rkv.restore_miss_cache.len(), rkv.blocks.get(&hashes[1]).unwrap().last_tick), (5, 3, 1, 99));
    assert!(rkv.active_refs.iter().all(|&r| r == 0) && rkv.block_refs.iter().all(|&r| r == 0));
    // Partial snap-backed tail counts one extra page; no snap counts nothing.
    let mut r2 = RadixKvManager::new(8);
    let toks: Vec<u32> = (1..=200u32).collect();
    let h0 = hash_span(0, &toks[0..128]);
    let h_tail = hash_span(h0, &toks[128..160]);
    r2.blocks.insert(h0, blk(h0, 0, BlockLoc::Ram(h0), 1, 0, 0, 128));
    r2.blocks.insert(h_tail, blk(h_tail, h0, BlockLoc::Disk(h_tail), 0, 0, 1, 32));
    r2.disk_snaps.insert(h_tail);
    let mut next2 = toks; next2.extend(9000..9010u32);
    assert_eq!(r2.estimate_matched_prefix(&next2), (160, 2));
    r2.disk_snaps.remove(&h_tail);
    assert_eq!(r2.estimate_matched_prefix(&next2), (0, 0));
    assert_eq!(r2.estimate_matched_prefix(&[]), (0, 0));
}

#[test]
fn estimate_matched_prefix_excludes_dead_blocks() {
    let mut rkv = RadixKvManager::new(8);
    let prompt: Vec<u32> = (1..=256u32).collect();
    let h0 = hash_span(0, &prompt[0..128]);
    let h1 = hash_span(h0, &prompt[128..256]);
    rkv.blocks.insert(h0, blk(h0, 0, BlockLoc::Resident(0), 1, 1, 0, 128));
    rkv.blocks.insert(h1, blk(h1, h0, BlockLoc::Dead, 0, 0, 1, 128));
    rkv.swa_snaps.insert(snap_for(h1));
    let mut next = prompt; next.extend(9000..9010u32);
    assert_eq!(rkv.estimate_matched_prefix(&next), (0, 0));
}

#[test]
fn confirmed_missing_nonleaf_tombstones_dead_and_preserves_descendants() {
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 1, 0, 0, 128));
    rkv.blocks.insert(43, blk(43, 42, BlockLoc::Disk(43), 0, 0, 1, 128));
    rkv.disk_persisted.insert(42); rkv.disk_persisted.insert(43);
    rkv.disk_snaps.insert(42); rkv.disk_snaps.insert(43);
    let mut kv = dummy_kv();
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert_eq!(rkv.blocks.get(&42).map(|b| b.loc), Some(BlockLoc::Dead));
    assert_eq!(rkv.blocks.get(&43).map(|b| b.loc), Some(BlockLoc::Disk(43)));
    assert!(!rkv.disk_persisted.contains(&42) && rkv.disk_persisted.contains(&43));
    assert!(!rkv.disk_snaps.contains(&42) && rkv.disk_snaps.contains(&43));
    // Second probe: Dead returns None without I/O or pruning the descendant.
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert!(rkv.blocks.contains_key(&43) && rkv.take_prune_events().is_empty());
    // RAM non-leaf: missing tier entry tombstones, child stays.
    let mut r2 = RadixKvManager::new(4); r2.ram_tier = RamKvTier::new(1024);
    r2.blocks.insert(50, blk(50, 0, BlockLoc::Ram(50), 1, 0, 0, 128));
    r2.blocks.insert(51, blk(51, 50, BlockLoc::Ram(51), 0, 0, 1, 128));
    r2.ram_tier.insert_page(51, &[1u8; 8], 50, 1, 128);
    assert_eq!(r2.restore_spilled_page(&mut kv, 50, 8, std::ptr::null_mut()).unwrap(), None);
    assert_eq!(r2.blocks.get(&50).map(|b| b.loc), Some(BlockLoc::Dead));
    assert!(r2.blocks.contains_key(&51) && r2.ram_tier.contains_page(51));
}

#[test]
fn transient_disk_page_retries_with_bounded_backoff() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
    wait_disk_writes(&tier, 1);
    let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    std::fs::remove_file(&path).unwrap(); std::fs::create_dir(&path).unwrap();
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_persisted.insert(42); rkv.disk_tier = Some(tier);
    let mut kv = dummy_kv();
    let start = Instant::now();
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert!(start.elapsed() >= Duration::from_millis(17), "2+5+10ms backoff before giving up: {:?}", start.elapsed());
    assert!(rkv.blocks.contains_key(&42) && rkv.disk_persisted.contains(&42));
}

#[test]
fn insert_prefix_existing_snap_clears_restore_miss_cache() {
    let mut rkv = RadixKvManager::new(16);
    let tokens: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &tokens[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 0, 0, bidx, 128));
        hashes.push(h); cur = h;
    }
    rkv.swa_snaps.insert(snap_for(hashes[3]));
    rkv.restore_miss_cache.insert(hash_span(0, &tokens), ("snap_missing", 512));
    let mut kv = dummy_kv();
    rkv.insert_prefix(&mut kv, None, &tokens, &[0, 1, 2, 3], 0, 0, None, std::ptr::null_mut()).unwrap();
    assert!(rkv.restore_miss_cache.is_empty() && rkv.swa_snaps.contains_key(&hashes[3]));
}

#[test]
fn snap_evictions_defer_on_queue_full_and_flush_on_reconcile() {
    use super::super::disk_tier::{DiskKvTier, HEADER_LEN};
    use std::sync::atomic::{AtomicBool, Ordering};
    struct Gate { armed: AtomicBool, blocked: AtomicBool, released: AtomicBool }
    impl FreeSpaceProvider for Gate {
        fn volume_space(&self, _: &std::path::Path) -> Option<(u64, u64)> {
            if self.armed.load(Ordering::SeqCst) && !self.blocked.swap(true, Ordering::SeqCst) {
                while !self.released.load(Ordering::SeqCst) { std::thread::sleep(Duration::from_millis(1)); }
            }
            Some((u64::MAX / 2, 1u64 << 40))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(Gate { armed: AtomicBool::new(false), blocked: AtomicBool::new(false), released: AtomicBool::new(false) });
    let tier = DiskKvTier::open_with_provider(dir.path(), 0x8005, (HEADER_LEN + 4) as u64, gate.clone()).unwrap().0;
    struct Release(Arc<Gate>); impl Drop for Release { fn drop(&mut self) { self.0.released.store(true, Ordering::SeqCst); } }
    let _release = Release(gate.clone());
    gate.armed.store(true, Ordering::SeqCst);
    assert!(tier.enqueue_page_tracked(0x1, 0, 0, 128, Arc::from([1u8; 4])).is_some());
    let deadline = Instant::now() + Duration::from_secs(10);
    while !gate.blocked.load(Ordering::SeqCst) { assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(2)); }
    for i in 0..2048u64 { assert!(tier.enqueue_page_tracked(0x2000 + i, 0, 0, 128, Arc::from([1u8; 4])).is_some()); }
    let mut rkv = RadixKvManager::new(8); rkv.disk_tier = Some(tier);
    rkv.restore_miss_cache.insert(99, ("snap_missing", 512));
    rkv.forward_snap_evictions(vec![(0x9999, RamSnapEntry { swa_bytes: vec![1u8; 4].into_boxed_slice(), dflash_k: None, dflash_v: None, checksum: 0 })]);
    rkv.spill_evicted_snaps(vec![(0x999A, snap_for(0x999A))]);
    assert_eq!(rkv.deferred_disk_snap_count(), 2, "QueueFullJobs must defer, not drop");
    assert!(rkv.pending_disk_snaps.is_empty() && rkv.restore_miss_cache.is_empty());
    gate.released.store(true, Ordering::SeqCst);
    let deadline = Instant::now() + Duration::from_secs(10);
    while rkv.disk_tier.as_ref().unwrap().pending_jobs() > 0 { assert!(Instant::now() < deadline); std::thread::sleep(Duration::from_millis(2)); }
    rkv.poll_disk_acks();
    assert_eq!(rkv.deferred_disk_snap_count(), 0);
    assert!(rkv.pending_disk_snaps.contains_key(&0x9999) && rkv.pending_disk_snaps.contains_key(&0x999A));
}

// ---------------------------------------------------------------------------
// Adversarial (red-team) tests. Expected to FAIL against the current code.
// ---------------------------------------------------------------------------

/// A tier that started up degraded (journal reset failed, but the record
/// files and snapshot are valid) must not have disk reads conflated with a
/// confirmed miss. `read_with_ex` returns `DiskRead::Miss` when
/// `!is_ready()`, and `restore_spilled_page` treats any non-Hit/non-Transient
/// as confirmed-missing and tombstones/prunes the leaf -- deleting a good
/// file because of a persistence-layer failure. Degraded reads must be
/// `Transient` (retry, never prune).
#[test]
fn adversarial_degraded_tier_read_is_transient_not_confirmed_missing() {
    use super::super::disk_tier::DiskRead;
    let dir = tempfile::tempdir().unwrap();
    let ns_dir = {
        let tier = make_disk_tier(dir.path());
        tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
        wait_disk_writes(&tier, 1);
        tier.namespace_dir.clone()
    };
    // Make the journal path a directory so startup resets fail (ready=false)
    // while the record file itself stays valid.
    let journal = ns_dir.join(".kv_index.journal");
    std::fs::remove_file(&journal).unwrap();
    std::fs::create_dir(&journal).unwrap();
    let tier = make_disk_tier(dir.path());
    assert_eq!(tier.disk_kv_state(), super::super::disk_tier::DiskKvState::Degraded);
    assert!(!tier.is_ready());
    assert!(
        matches!(tier.read_page_ex(42, 8), DiskRead::Transient),
        "degraded (not ready) disk read must be Transient, not a confirmed Miss",
    );
    let record = ns_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    assert!(record.is_file(), "precondition: record file valid");
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 0, 0, 0, 128));
    rkv.disk_persisted.insert(42);
    rkv.disk_tier = Some(tier);
    let mut kv = dummy_kv();
    assert_eq!(rkv.restore_spilled_page(&mut kv, 42, 8, std::ptr::null_mut()).unwrap(), None);
    assert!(rkv.blocks.contains_key(&42), "degraded read must not tombstone/prune a live block");
    assert!(rkv.disk_persisted.contains(&42), "degraded read must not discard disk state");
    // Let any erroneously enqueued delete drain, then the file must survive.
    let deadline = Instant::now() + Duration::from_secs(10);
    while rkv.disk_tier.as_ref().unwrap().pending_jobs() > 0 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(record.is_file(), "degraded read must not delete the record file");
}

/// `match_and_restore` checks `restore_miss_cache` BEFORE reconciling disk
/// acks, so a snap whose writer ack is already queued (pending -> committed)
/// is never promoted and the cached miss is returned forever until some
/// unrelated `alloc_pages` happens to reconcile. Reconcile must run before
/// the negative cache is consulted.
#[test]
fn adversarial_restore_miss_cache_bypasses_pending_snap_ack_reconcile() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    let prompt: Vec<u32> = (1..=512u32).collect();
    let (mut cur, mut hashes) = (0u64, Vec::new());
    for bidx in 0..4usize {
        let h = hash_span(cur, &prompt[bidx * KV_GLOBAL_PAGE..(bidx + 1) * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(h, blk(h, cur, BlockLoc::Resident(bidx as i32), 1, 1, bidx, KV_GLOBAL_PAGE));
        hashes.push(h);
        cur = h;
    }
    let mut kv = dummy_kv();
    kv.n_swa_layers = 0; // swa_slot_bytes == 0, so an empty snap payload matches.
    let mut full = prompt;
    full.extend(9000..9010u32);
    let first = rkv.match_and_restore(&mut kv, None, &full, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!(first.matched_tokens, 0, "precondition: first attempt misses");
    assert!(!rkv.restore_miss_cache.is_empty(), "precondition: miss is cached");
    // The snap becomes durable on disk, but its Committed ack is still
    // unreconciled and the miss cache has not been cleared.
    let tier = make_disk_tier(dir.path());
    let gen = tier
        .enqueue_snap_tracked_at(hashes[3], 3, Arc::from(&[] as &[u8]))
        .expect("snap enqueue must be accepted");
    wait_disk_writes(&tier, 1);
    rkv.disk_tier = Some(tier);
    rkv.pending_disk_snaps.insert(hashes[3], gen);
    let second = rkv.match_and_restore(&mut kv, None, &full, 0, 0, std::ptr::null_mut()).unwrap();
    assert_eq!(second.matched_tokens, 512, "pending snap ack must be reconciled before consulting the miss cache");
    assert_eq!(second.report.reason, "ok");
    assert!(rkv.disk_snaps.contains(&hashes[3]), "reconcile must promote the committed snap");
}

/// An `Evicted` ack for a non-leaf `Disk` parent must tombstone it as
/// `Dead` (anchor for durable descendants), not leave it as `Disk` after
/// its file has been deleted. `apply_disk_ack` only tries leaf-only
/// `prune_spilled_block`, which returns false for non-leaves, so the ghost
/// stays in `find_best_match`'s structural prefix.
#[test]
fn adversarial_evicted_nonleaf_disk_parent_is_tombstoned_not_left_as_disk() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([1u8; 8]));
    tier.enqueue_page(43, 42, 1, 128, Arc::from([2u8; 8]));
    wait_disk_writes(&tier, 2);
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(42, blk(42, 0, BlockLoc::Disk(42), 1, 0, 0, 128));
    rkv.blocks.insert(43, blk(43, 42, BlockLoc::Disk(43), 0, 0, 1, 128));
    rkv.disk_persisted.insert(42);
    rkv.disk_persisted.insert(43);
    rkv.disk_tier = Some(tier);
    rkv.disk_tier.as_ref().unwrap().enqueue_delete_page(42);
    let deadline = Instant::now() + Duration::from_secs(10);
    while rkv.disk_tier.as_ref().unwrap().pending_jobs() > 0 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    rkv.reconcile_disk_acks();
    assert_eq!(
        rkv.blocks.get(&42).map(|b| b.loc),
        Some(BlockLoc::Dead),
        "evicted non-leaf parent must become a Dead anchor, not a ghost Disk block",
    );
    assert_eq!(rkv.blocks.get(&43).map(|b| b.loc), Some(BlockLoc::Disk(43)), "durable child must survive");
    assert!(!rkv.disk_persisted.contains(&42) && rkv.disk_persisted.contains(&43));
}

/// A delete whose unlink fails transiently (e.g. Windows sharing violation,
/// OS 32) must be retried / kept pending. `handle_delete` currently
/// decrements `pending_jobs` and drops the delete on any non-NotFound
/// unlink error, so the file, its index entry and `used_bytes` stay forever
/// and the next restart resurrects the "deleted" record.
#[test]
fn adversarial_delete_unlink_failure_is_retried_not_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path());
    tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
    wait_disk_writes(&tier, 1);
    let record_len = 51 + 8u64;
    assert_eq!(tier.used_bytes.load(std::sync::atomic::Ordering::SeqCst), record_len);
    let path = tier.namespace_dir.join(format!("blk_{:016x}.fgkv", 42u64));
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap(); // unlink now fails (not NotFound)
    tier.enqueue_delete_page(42);
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.pending_jobs() > 0 {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    // Obstruction clears; a retried delete must finish without a second enqueue.
    std::fs::remove_dir(&path).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(
        tier.used_bytes.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "failed delete must be retried, not dropped once the obstruction clears",
    );
}

#[test]
fn attach_ready_disk_warmup_does_not_double_attach_sync_open_tier() {
    let dir = tempfile::tempdir().unwrap();
    let tier = {
        let tier = make_disk_tier(dir.path());
        tier.enqueue_page(42, 0, 0, 128, Arc::from([5u8; 8]));
        wait_disk_writes(&tier, 1);
        tier
    };
    let mut rkv = RadixKvManager::new(4);
    rkv.disk_tier = Some(tier);
    assert!(!rkv.attach_ready_disk_warmup(), "sync-open discoveries are consumed by the caller, not pending");
    assert!(rkv.blocks.is_empty(), "no double-attach from a cleared discovered_pending flag");
}
