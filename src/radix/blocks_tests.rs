//! Tests for `blocks.rs`: eviction forwarding, pruning, deferred spills,
//! batched ancestor persistence, and snap stripping. Kept in a sibling
//! file so both `blocks.rs` and this file stay well under 950 lines.

use super::*;
use super::super::disk_tier::{DiskDropReason, DiskKvTier, FreeSpaceProvider};
use super::super::ram_tier::RamPageEntry;
use super::super::snaps::{SnapTier, SwaTailSnap};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn blk(hash: u64, parent_hash: u64, loc: BlockLoc, pin_children: u32, resident_children: u32) -> RadixBlock {
    RadixBlock {
        hash,
        parent_hash,
        block_idx: 0,
        block_len: KV_GLOBAL_PAGE,
        loc,
        pin_children,
        resident_children,
        last_tick: hash,
    }
}

fn ram_entry(bytes_len: usize) -> RamPageEntry {
    RamPageEntry {
        bytes: vec![1u8; bytes_len].into_boxed_slice(),
        parent_hash: 0,
        block_idx: 0,
        block_len: KV_GLOBAL_PAGE as u16,
        checksum: 0,
    }
}

fn swa_snap(hash: u64) -> SwaTailSnap {
    SwaTailSnap {
        hash,
        swa_bytes: vec![1u8; 4],
        dflash_k: None,
        dflash_v: None,
        hidraft_q8: None,
        last_tick: 1,
        tier: SnapTier::Reply,
    }
}

struct TestSpace { free: u64, total: u64 }
impl FreeSpaceProvider for TestSpace {
    fn volume_space(&self, _: &Path) -> Option<(u64, u64)> { Some((self.free, self.total)) }
}

fn make_disk_tier(root: &Path, fp: u128, free: u64) -> DiskKvTier {
    DiskKvTier::open_with_provider(root, fp, 1 << 30, Arc::new(TestSpace { free, total: 1u64 << 40 })).unwrap().0
}

fn dummy_kv() -> PagedKvPool {
    use crate::cuda::DevBuf;
    use crate::engine::SwaKvType;
    let null = || DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    PagedKvPool {
        n_global_layers: 1, n_swa_layers: 1, swa_kv_type: SwaKvType::Q8_0, swa_layer_bytes: 34816,
        max_global_pages: 4, max_swa_slots: 1, global_pool: null(), swa_pool: null(),
        hidraft_q_ring: null(), hidraft_q_pos: null(), hidraft_q_tmp: null(),
        free_pages: Vec::new(), layer_to_pool_idx: Vec::new(),
    }
}

/// Bounded poll: fails the test instead of hanging if the writer never lands.
fn wait_until(mut cond: impl FnMut() -> bool, what: &str) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(Instant::now() < deadline, "timeout waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[test]
fn hash_span_deterministic() {
    let a = hash_span(0, &[1, 2, 3, 4]);
    let b = hash_span(0, &[1, 2, 3, 4]);
    let c = hash_span(0, &[1, 2, 3, 5]);
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn block_loc_resident_page_only_for_resident() {
    assert_eq!(BlockLoc::Resident(7).resident_page(), Some(7));
    assert_eq!(BlockLoc::Ram(42).resident_page(), None);
    assert_eq!(BlockLoc::Disk(42).resident_page(), None);
}

#[test]
fn rebind_releases_stale_duplicate_pages() {
    let mut rkv = RadixKvManager::new(100);
    let mut free_pages: Vec<i32> = (0..100).rev().collect();
    let alloc_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, n: usize| -> Vec<i32> {
        while fp.len() < n {
            let vh = rkv.blocks.values()
                .filter(|b| b.resident_children == 0 && b.loc.resident_page().is_some_and(|p| rkv.active_refs[p as usize] == 0))
                .min_by_key(|b| b.last_tick)
                .map(|b| b.hash)
                .expect("must find evictable leaf");
            let blk = rkv.blocks.remove(&vh).unwrap();
            if blk.parent_hash != 0 {
                if let Some(par) = rkv.blocks.get_mut(&blk.parent_hash) {
                    par.pin_children = par.pin_children.saturating_sub(1);
                    par.resident_children = par.resident_children.saturating_sub(1);
                }
            }
            if let BlockLoc::Resident(p) = blk.loc {
                rkv.block_refs[p as usize] -= 1;
                if rkv.active_refs[p as usize] == 0 && rkv.block_refs[p as usize] == 0 { fp.push(p); }
            }
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let p = fp.pop().unwrap();
            rkv.active_refs[p as usize] = 1;
            out.push(p);
        }
        out
    };
    let insert_sim = |rkv: &mut RadixKvManager, fp: &mut Vec<i32>, toks: &[u32], ptbl: &[i32]| {
        rkv.tick += 1;
        let tick = rkv.tick;
        let mut cur = 0u64;
        for (bidx, chunk) in toks.as_chunks::<KV_GLOBAL_PAGE>().0.iter().enumerate() {
            let h = hash_span(cur, chunk);
            let p_new = ptbl[bidx];
            if let Some(ex) = rkv.blocks.get_mut(&h) {
                ex.last_tick = tick;
                if let BlockLoc::Resident(p_old) = ex.loc {
                    if p_old != p_new && rkv.active_refs[p_old as usize] == 0 {
                        rkv.block_refs[p_old as usize] -= 1;
                        if rkv.active_refs[p_old as usize] == 0 && rkv.block_refs[p_old as usize] == 0 { fp.push(p_old); }
                        ex.loc = BlockLoc::Resident(p_new);
                        rkv.block_refs[p_new as usize] += 1;
                    }
                }
            } else {
                rkv.block_refs[p_new as usize] += 1;
                if cur != 0 {
                    if let Some(par) = rkv.blocks.get_mut(&cur) {
                        par.pin_children += 1;
                        par.resident_children += 1;
                    }
                }
                rkv.blocks.insert(h, RadixBlock {
                    hash: h, parent_hash: cur, block_idx: bidx, block_len: KV_GLOBAL_PAGE,
                    loc: BlockLoc::Resident(p_new), pin_children: 0, resident_children: 0, last_tick: tick,
                });
            }
            cur = h;
        }
    };
    let toks: Vec<u32> = (0..(85 * KV_GLOBAL_PAGE) as u32).collect();
    let p1 = alloc_sim(&mut rkv, &mut free_pages, 85);
    insert_sim(&mut rkv, &mut free_pages, &toks, &p1);
    for &p in &p1 { rkv.active_refs[p as usize] = 0; }
    let p2 = alloc_sim(&mut rkv, &mut free_pages, 85);
    assert_eq!(free_pages.len(), 0);
    insert_sim(&mut rkv, &mut free_pages, &toks, &p2);
    assert_eq!(free_pages.len(), 15);
}

#[test]
fn count_evictable_pages_ignores_interior_pinned_by_active_child() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 1));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Resident(1), 2, 2));
    rkv.blocks.insert(3, blk(3, 2, BlockLoc::Resident(2), 0, 0));
    rkv.blocks.insert(4, blk(4, 2, BlockLoc::Resident(3), 0, 0));
    rkv.block_refs[0] = 1;
    rkv.block_refs[1] = 1;
    rkv.block_refs[2] = 1;
    rkv.block_refs[3] = 1;
    rkv.active_refs[2] = 1;
    assert_eq!(rkv.count_evictable_pages(), 1);
    rkv.active_refs[2] = 0;
    assert_eq!(rkv.count_evictable_pages(), 4);
}

#[test]
fn count_evictable_pages_requires_true_leaf_including_non_resident() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 1));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Resident(1), 2, 1));
    rkv.blocks.insert(3, blk(3, 2, BlockLoc::Resident(2), 0, 0));
    rkv.blocks.insert(4, blk(4, 2, BlockLoc::Ram(4), 0, 0));
    rkv.block_refs[..3].fill(1);
    // Only Resident true leaf 3 can be freed: Ram child 4 keeps parent 2
    // non-leaf, and 2 keeps 1 non-leaf.
    assert_eq!(rkv.count_evictable_pages(), 1);
    rkv.active_refs[2] = 1;
    assert_eq!(rkv.count_evictable_pages(), 0);
}

#[test]
fn count_evictable_pages_non_resident_children_block_parent() {
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 2, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 0, 0));
    rkv.blocks.insert(3, blk(3, 1, BlockLoc::Disk(3), 0, 0));
    rkv.block_refs[0] = 1;
    assert_eq!(rkv.count_evictable_pages(), 0);
    rkv.active_refs[0] = 1;
    assert_eq!(rkv.count_evictable_pages(), 0);
}

#[test]
fn active_pages_drops_to_zero_after_prefix_release_while_resident_remains() {
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(10, blk(10, 0, BlockLoc::Resident(0), 0, 0));
    rkv.block_refs[0] = 1;
    rkv.active_refs[0] = 1;
    assert_eq!(rkv.active_pages(), 1);
    let mut kv = dummy_kv();
    rkv.release_pages(&mut kv, &[0]);
    assert_eq!(rkv.active_pages(), 0);
    assert_eq!(rkv.blocks.get(&10).map(|b| b.loc), Some(BlockLoc::Resident(0)));
    assert_eq!(rkv.block_refs[0], 1);
    assert!(kv.free_pages.is_empty());
}

#[test]
fn telemetry_getters_default_to_zero() {
    let rkv = RadixKvManager::new(4);
    assert_eq!(
        (rkv.dflash_strips(), rkv.ram_spills(), rkv.ram_restores(), rkv.ram_evictions(),
         rkv.ram_used_bytes(), rkv.disk_writes(), rkv.disk_restores(), rkv.disk_errors(), rkv.disk_evictions(), rkv.disk_used_bytes()),
        (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    );
    assert!(rkv.disk_stats().is_none());
    assert_eq!(rkv.disk_drop_counts().by_reason.len(), DiskDropReason::COUNT);
    assert_eq!(DiskDropReason::COUNT, 7);
}

#[test]
fn forward_page_evictions_keeps_resident_block_on_stale_ram_eviction() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(10, blk(10, 0, BlockLoc::Resident(3), 0, 0));
    rkv.block_refs[3] = 1;
    rkv.active_refs[3] = 1;
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(10, ram_entry(8))], Vec::new()));
    assert_eq!(rkv.blocks.get(&10).map(|b| b.loc), Some(BlockLoc::Resident(3)));
    assert_eq!((rkv.block_refs[3], rkv.active_refs[3]), (1, 1));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn forward_page_evictions_without_disk_prunes_ram_block() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 0));
    rkv.blocks.insert(10, blk(10, 1, BlockLoc::Ram(10), 0, 0));
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(10, ram_entry(8))], Vec::new()));
    assert!(!rkv.blocks.contains_key(&10));
    assert_eq!(rkv.blocks.get(&1).map(|b| (b.pin_children, b.resident_children)), Some((0, 0)));
    let events = rkv.take_prune_events();
    assert_eq!(events.len(), 1);
    assert_eq!((events[0].block_hash, events[0].reason, events[0].descendants_removed), (10, "no_disk_tier", 0));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn prune_spilled_block_is_leaf_only_and_preserves_durable_descendants() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 2, 1));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 2, 0));
    rkv.blocks.insert(3, blk(3, 2, BlockLoc::Disk(3), 0, 0));
    rkv.blocks.insert(4, blk(4, 2, BlockLoc::Ram(4), 0, 0));
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.ram_tier.insert_page(2, &[1u8; 8], 1, 0, 128);
    rkv.ram_tier.insert_page(4, &[1u8; 8], 2, 1, 128);
    for h in [2u64, 3, 4] { rkv.disk_persisted.insert(h); rkv.disk_snaps.insert(h); rkv.swa_snaps.insert(swa_snap(h)); }
    // Non-leaf parent must not be pruned and must not cascade into durable
    // RAM/Disk descendants.
    assert!(!rkv.prune_spilled_block(2));
    for h in [1u64, 2, 3, 4] { assert!(rkv.blocks.contains_key(&h)); }
    assert!(rkv.ram_tier.contains_page(2) && rkv.ram_tier.contains_page(4));
    for h in [2u64, 3, 4] { assert!(rkv.disk_persisted.contains(&h) && rkv.disk_snaps.contains(&h) && rkv.swa_snaps.contains_key(&h)); }
    assert!(rkv.take_prune_events().is_empty());
    assert_eq!(rkv.blocks.get(&1).map(|b| (b.pin_children, b.resident_children)), Some((2, 1)));
    // Children are leaves: remove 3 then 4, then parent 2 becomes a leaf.
    assert!(rkv.prune_spilled_block(3));
    assert!(rkv.prune_spilled_block(4));
    assert!(rkv.blocks.contains_key(&2) && !rkv.blocks.contains_key(&3) && !rkv.blocks.contains_key(&4));
    assert!(rkv.ram_tier.contains_page(2) && !rkv.ram_tier.contains_page(4));
    assert!(!rkv.prune_spilled_block(1));
    assert!(rkv.prune_spilled_block(2));
    assert!(!rkv.blocks.contains_key(&2));
    assert!(!rkv.ram_tier.contains_page(2));
    for h in [2u64, 3, 4] { assert!(!rkv.swa_snaps.contains_key(&h)); assert!(!rkv.disk_persisted.contains(&h)); assert!(!rkv.disk_snaps.contains(&h)); }
    assert_eq!(rkv.blocks.get(&1).map(|b| (b.pin_children, b.resident_children)), Some((1, 1)));
    let events = rkv.take_prune_events();
    assert_eq!(events.len(), 3);
    assert!(events.iter().all(|e| e.descendants_removed == 0));
    assert_eq!((events[0].block_hash, events[0].reason, events[0].had_durable_copy), (3, "spilled", true));
    assert!(!rkv.prune_spilled_block(999));
    assert!(rkv.blocks.contains_key(&1));
}

#[test]
fn forward_promotes_durable_without_enqueue() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(2, blk(2, 0, BlockLoc::Ram(2), 0, 0));
    rkv.disk_persisted.insert(2);
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(2, ram_entry(8))], Vec::new()));
    assert_eq!(rkv.blocks.get(&2).map(|b| b.loc), Some(BlockLoc::Disk(2)));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn forward_promotes_pending_without_duplicate_enqueue() {
    let mut rkv = RadixKvManager::new(8);
    rkv.blocks.insert(3, blk(3, 0, BlockLoc::Ram(3), 0, 0));
    rkv.pending_disk_pages.insert(3, 42);
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(3, ram_entry(8))], Vec::new()));
    assert_eq!(rkv.blocks.get(&3).map(|b| b.loc), Some(BlockLoc::PendingDisk { hash: 3, gen: 42 }));
    assert_eq!(rkv.pending_disk_pages.get(&3).copied(), Some(42));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn spill_storm_durable_ancestors_zero_prunes() {
    for tokens in [240_000usize, 400_000] {
        let pages = tokens / KV_GLOBAL_PAGE;
        let mut rkv = RadixKvManager::new(8);
        for i in 1..=pages as u64 {
            rkv.insert_block(blk(i, i - 1, BlockLoc::Ram(i), 1, 0));
            rkv.disk_persisted.insert(i);
        }
        let pages_evicted: Vec<(u64, RamPageEntry)> = (1..=pages as u64).map(|i| (i, ram_entry(8))).collect();
        rkv.forward_page_evictions(None, RamEvictions::admitted(pages_evicted, Vec::new()));
        assert_eq!(rkv.blocks.len(), pages);
        assert!(rkv.blocks.values().all(|b| matches!(b.loc, BlockLoc::Disk(_))));
        assert!(rkv.take_prune_events().is_empty(), "tokens {tokens}");
    }
}

#[test]
fn prune_12000_chain_is_leaf_only_and_fast() {
    let mut rkv = RadixKvManager::new(8);
    for i in 1..=12_000u64 {
        rkv.insert_block(blk(i, i - 1, BlockLoc::Ram(i), 1, 0));
    }
    let start = Instant::now();
    assert!(!rkv.prune_spilled_block(1), "root of chain is not a leaf");
    assert!(rkv.prune_spilled_block(12_000));
    assert!(rkv.prune_spilled_block(11_999));
    assert!(start.elapsed() < Duration::from_millis(100), "elapsed {:?}", start.elapsed());
    assert_eq!(rkv.blocks.len(), 11_998);
    assert!(rkv.blocks.contains_key(&1) && !rkv.blocks.contains_key(&11_999) && !rkv.blocks.contains_key(&12_000));
    let events = rkv.take_prune_events();
    assert_eq!(events.len(), 2);
    assert!(events.iter().all(|e| e.descendants_removed == 0));
}

fn snap_with_dflash(hash: u64) -> SwaTailSnap {
    SwaTailSnap { hash, swa_bytes: vec![1u8; 4], dflash_k: Some(vec![2u8; 100]), dflash_v: Some(vec![3u8; 100]), hidraft_q8: None, last_tick: 1, tier: SnapTier::Reply }
}

#[test]
fn snap_spill_strips_dflash_with_disk_tier() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 7, u64::MAX / 2));
    rkv.ram_tier = RamKvTier::new(10_000);
    assert!(rkv.spill_snap_to_ram_tier(None, 9, snap_with_dflash(9)));
    let snap = rkv.ram_tier.get_snap(9).expect("snap in RAM tier");
    assert_eq!(snap.swa_bytes.len(), 4);
    assert!(snap.dflash_k.is_none() && snap.dflash_v.is_none());
    assert_eq!(rkv.ram_tier.used_bytes(), 4);
    assert!(rkv.pending_disk_snaps.contains_key(&9));
}

#[test]
fn snap_spill_keeps_dflash_without_disk_tier() {
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(10_000);
    assert!(rkv.spill_snap_to_ram_tier(None, 9, snap_with_dflash(9)));
    let snap = rkv.ram_tier.get_snap(9).expect("snap in RAM tier");
    assert_eq!(snap.dflash_k.as_deref().map(|b| b.len()), Some(100));
    assert_eq!(snap.dflash_v.as_deref().map(|b| b.len()), Some(100));
}

#[test]
fn deferred_disk_page_cap() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 11, u64::MAX / 2));
    for i in 1..=64u64 {
        assert!(rkv.defer_disk_page(i, 0, 0, 128, vec![1u8; 8]), "defer {i}");
    }
    assert_eq!(rkv.deferred_disk_page_count(), 64);
    assert!(!rkv.defer_disk_page(65, 0, 0, 128, vec![1u8; 8]));
    assert_eq!(rkv.deferred_disk_page_count(), 64);
    assert_eq!(rkv.deferred_disk_bytes(), 64 * 8);
}

#[test]
fn poll_disk_acks_flushes_deferred_disk_page() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 13, u64::MAX / 2));
    rkv.blocks.insert(5, blk(5, 0, BlockLoc::Ram(5), 0, 0));
    assert!(rkv.defer_disk_page(5, 0, 0, 128, vec![7u8; 8]));
    rkv.poll_disk_acks();
    assert_eq!(rkv.deferred_disk_page_count(), 0);
    assert!(matches!(rkv.blocks.get(&5).map(|b| b.loc), Some(BlockLoc::PendingDisk { hash: 5, .. })));
    assert!(rkv.pending_disk_pages.contains_key(&5));
}

#[test]
fn reconcile_disk_acks_keeps_live_disk_on_stale_drop() {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path(), 41, 1);
    tier.enqueue_page(10, 0, 0, 128, Arc::from([7u8; 8]));
    wait_until(|| tier.dropped_count() > 0, "writer drop");
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(10, blk(10, 0, BlockLoc::Disk(10), 0, 0));
    rkv.disk_persisted.insert(10);
    rkv.disk_snaps.insert(10);
    rkv.disk_tier = Some(tier);
    assert_eq!(rkv.disk_dropped(), 1);
    assert_eq!(rkv.disk_drop_counts().get(DiskDropReason::LowSpace, false), 1);
    assert_eq!(rkv.disk_stats().unwrap().evictions, 0);
    assert_eq!(rkv.disk_stats().unwrap().evictions_by_reason.total(), 0);
    rkv.reconcile_disk_acks();
    assert!(rkv.blocks.contains_key(&10) && rkv.disk_persisted.contains(&10) && rkv.disk_snaps.contains(&10) && rkv.disk_dropped() == 1);
}

#[test]
fn repersist_restores_via_batched_ancestors() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(4);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 43, u64::MAX / 2));
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.ram_tier.insert_page(10, &[7u8; 8], 0, 0, 128);
    rkv.blocks.insert(10, blk(10, 0, BlockLoc::Ram(10), 0, 0));
    rkv.ensure_ancestors_on_disk(None, &[10]);
    wait_until(|| rkv.disk_writes() > 0, "disk write");
    rkv.reconcile_disk_acks();
    assert!(rkv.disk_persisted.contains(&10));
    assert_eq!(&*rkv.disk_tier.as_ref().unwrap().read_page(10, 8).unwrap(), &[7u8; 8]);
}

#[test]
fn evict_one_leaf_requires_true_leaf_and_preserves_ram_child() {
    let mut rkv = RadixKvManager::new(4);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 1, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 0, 0));
    rkv.block_refs[0] = 1;
    let mut kv = dummy_kv();
    // Root has a structural Ram child: not a leaf, so nothing is evicted and
    // the durable Ram descendant is preserved.
    assert!(!rkv.evict_one_leaf(&mut kv));
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2));
    assert!(kv.free_pages.is_empty());
    assert_eq!(rkv.evictions, 0);
    // Removing the leaf child makes the parent a true leaf.
    assert!(rkv.prune_spilled_block(2));
    assert!(rkv.evict_one_leaf(&mut kv));
    assert!(rkv.blocks.is_empty());
    assert_eq!(kv.free_pages, vec![0]);
    assert_eq!(rkv.evictions, 1);
}

#[test]
fn evict_one_leaf_picks_lru_true_leaf_only() {
    let mut rkv = RadixKvManager::new(4);
    // Parent is older than both leaves but is not a leaf.
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Resident(0), 2, 2));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Resident(1), 0, 0));
    rkv.blocks.insert(3, blk(3, 1, BlockLoc::Resident(2), 0, 0));
    rkv.blocks.get_mut(&2).unwrap().last_tick = 20;
    rkv.blocks.get_mut(&3).unwrap().last_tick = 10;
    rkv.block_refs[..3].fill(1);
    let mut kv = dummy_kv();
    assert!(rkv.evict_one_leaf(&mut kv));
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2) && !rkv.blocks.contains_key(&3));
    assert_eq!(kv.free_pages, vec![2]);
    assert_eq!(rkv.evictions, 1);
    assert!(rkv.evict_one_leaf(&mut kv));
    assert!(!rkv.blocks.contains_key(&2) && rkv.blocks.contains_key(&1));
    assert_eq!(kv.free_pages, vec![2, 1]);
    assert!(rkv.evict_one_leaf(&mut kv));
    assert!(rkv.blocks.is_empty());
    assert_eq!(kv.free_pages, vec![2, 1, 0]);
}

#[test]
fn insert_block_guards_duplicate_children_and_clear_resets_index() {
    let mut rkv = RadixKvManager::new(8);
    rkv.insert_block(blk(1, 0, BlockLoc::Resident(0), 1, 0));
    rkv.insert_block(blk(2, 1, BlockLoc::Ram(2), 0, 0));
    rkv.insert_block(blk(2, 1, BlockLoc::Ram(2), 0, 0));
    assert_eq!(rkv.children.get(&1).map(|v| v.len()), Some(1));
    assert!(rkv.prune_spilled_block(2));
    assert_eq!(rkv.blocks.get(&1).map(|b| b.pin_children), Some(0));
    rkv.clear_blocks();
    assert!(rkv.blocks.is_empty() && rkv.children.is_empty());
    assert!(!rkv.prune_spilled_block(2));
}

#[test]
fn prune_events_bounded_at_256() {
    let mut rkv = RadixKvManager::new(8);
    for i in 1..=300u64 { rkv.blocks.insert(i, blk(i, 0, BlockLoc::Ram(i), 0, 0)); }
    for i in 1..=300u64 { assert!(rkv.prune_spilled_block(i)); }
    assert_eq!(rkv.take_prune_events().len(), 256);
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn disk_stats_and_refresh_use_new_api() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 17, 12345));
    rkv.refresh_disk_free_space();
    let stats = rkv.disk_stats().expect("disk stats");
    assert_eq!(stats.free_bytes, 12345);
    assert_eq!(stats.drop_counts.by_reason.len(), 7);
    assert_eq!(stats.evictions_by_reason.by_reason.len(), 7);
    assert_eq!(stats.pending_jobs, 0);
}

#[test]
fn stage_resident_ancestors_partial_chunk_reads_exact_slots() {
    use crate::cuda::{DevBuf, Stream};
    let _guard = crate::cuda::gpu_test_lock();
    let stream = Stream::new().expect("cuda stream");
    let page_bytes = KV_GLOBAL_LAYER_BYTES;
    let n_pages = 4usize;
    let pool_buf = DevBuf::alloc(n_pages * page_bytes).expect("devbuf");
    let mut patterns = Vec::with_capacity(n_pages);
    let mut all_bytes = Vec::with_capacity(n_pages * page_bytes);
    for pg in 0..n_pages {
        let pat = vec![(0xA1u8).wrapping_add(pg as u8 * 0x17); page_bytes];
        all_bytes.extend_from_slice(&pat);
        patterns.push(pat);
    }
    pool_buf.copy_from_host(&all_bytes).expect("h2d");
    let mut kv = dummy_kv();
    kv.max_global_pages = n_pages;
    kv.global_pool = pool_buf;
    let mut rkv = RadixKvManager::new(n_pages);
    rkv.spill_ring = Some(PinnedRing::with_slot_bytes(page_bytes).expect("pinned ring"));
    rkv.spill_stream = Some(stream.raw);
    // Advance ring cursor so partial chunks do not start at slot 0.
    for _ in 0..3 { let _ = rkv.spill_ring.as_mut().unwrap().next_slot(); }
    let d0 = AncestorDesc { hash: 0x101, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(0), depth: 0 };
    let one = rkv.stage_resident_ancestors(&kv, &[&d0]);
    assert_eq!(&*one[&0x101], &patterns[0][..]);
    let d1 = AncestorDesc { hash: 0x201, parent_hash: 0, block_idx: 0, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(1), depth: 0 };
    let d2 = AncestorDesc { hash: 0x202, parent_hash: 0x201, block_idx: 1, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(2), depth: 1 };
    let d3 = AncestorDesc { hash: 0x203, parent_hash: 0x202, block_idx: 2, block_len: KV_GLOBAL_PAGE, loc: BlockLoc::Resident(3), depth: 2 };
    let three = rkv.stage_resident_ancestors(&kv, &[&d1, &d2, &d3]);
    assert_eq!(&*three[&0x201], &patterns[1][..]);
    assert_eq!(&*three[&0x202], &patterns[2][..]);
    assert_eq!(&*three[&0x203], &patterns[3][..]);
    drop(kv);
}

#[test]
fn forward_page_evictions_transient_not_poisoned_by_prior_oversize() {
    use super::super::disk_tier::{DiskDropReason, HEADER_LEN};
    use std::sync::atomic::{AtomicBool, Ordering};
    struct GateSpace { armed: AtomicBool, blocked: AtomicBool, released: AtomicBool }
    impl FreeSpaceProvider for GateSpace {
        fn volume_space(&self, _: &Path) -> Option<(u64, u64)> {
            if self.armed.load(Ordering::SeqCst) && !self.blocked.swap(true, Ordering::SeqCst) {
                while !self.released.load(Ordering::SeqCst) { std::thread::sleep(Duration::from_millis(1)); }
            }
            Some((u64::MAX / 2, 1u64 << 40))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(GateSpace { armed: AtomicBool::new(false), blocked: AtomicBool::new(false), released: AtomicBool::new(false) });
    // Tiny cap lets us record a real prior `Oversize` drop before testing `QueueFullJobs`.
    let tier = DiskKvTier::open_with_provider(dir.path(), 0x8001, (HEADER_LEN + 8) as u64, gate.clone()).unwrap().0;
    tier.enqueue_page(0xDEAD, 0, 0, 128, Arc::from([9u8; 32]));
    wait_until(|| tier.last_drop_reason() == Some(DiskDropReason::Oversize), "prior oversize drop");
    gate.armed.store(true, Ordering::SeqCst);
    assert!(tier.enqueue_page_tracked(0x1, 0, 0, 128, Arc::from([1u8; 4])).is_some());
    wait_until(|| gate.blocked.load(Ordering::SeqCst), "writer blocked");
    for i in 0..2048u64 {
        assert!(tier.enqueue_page_tracked(0x2000 + i, 0, 0, 128, Arc::from([1u8; 4])).is_some());
    }
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(tier);
    rkv.blocks.insert(0x9999, blk(0x9999, 0, BlockLoc::Ram(0x9999), 0, 0));
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(0x9999, ram_entry(4))], Vec::new()));
    assert_eq!(rkv.deferred_disk_page_count(), 1, "transient QueueFullJobs must defer, not prune");
    assert!(rkv.blocks.contains_key(&0x9999));
    assert!(rkv.take_prune_events().is_empty());
    gate.released.store(true, Ordering::SeqCst);
}

#[test]
fn forward_no_disk_tier_parent_preserves_durable_child() {
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Ram(1), 1, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Ram(2), 0, 0));
    rkv.ram_tier.insert_page(2, &[2u8; 8], 1, 1, 128);
    rkv.disk_persisted.insert(2); rkv.disk_snaps.insert(2); rkv.swa_snaps.insert(swa_snap(2));
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(1, ram_entry(8))], Vec::new()));
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2));
    assert_eq!(rkv.blocks.get(&1).map(|b| b.loc), Some(BlockLoc::Ram(1)));
    assert_eq!(rkv.blocks.get(&2).map(|b| b.loc), Some(BlockLoc::Ram(2)));
    assert!(rkv.ram_tier.contains_page(2));
    assert!(rkv.disk_persisted.contains(&2) && rkv.disk_snaps.contains(&2) && rkv.swa_snaps.contains_key(&2));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn unrecoverable_and_deferred_cap_prune_reasons_preserve_durable_descendants() {
    for reason in ["disk_unrecoverable", "deferred_cap_full"] {
        let mut rkv = RadixKvManager::new(8);
        rkv.ram_tier = RamKvTier::new(1024);
        rkv.blocks.insert(1, blk(1, 0, BlockLoc::Ram(1), 1, 0));
        rkv.blocks.insert(2, blk(2, 1, BlockLoc::Disk(2), 0, 0));
        rkv.ram_tier.insert_page(2, &[2u8; 8], 1, 1, 128);
        rkv.disk_persisted.insert(2);
        rkv.disk_snaps.insert(2);
        rkv.swa_snaps.insert(swa_snap(2));
        assert!(!rkv.prune_spilled_block_with_reason(1, reason), "reason {reason}");
        assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2), "reason {reason}");
        assert_eq!(rkv.blocks.get(&2).map(|b| b.loc), Some(BlockLoc::Disk(2)), "reason {reason}");
        assert!(rkv.disk_persisted.contains(&2) && rkv.disk_snaps.contains(&2) && rkv.swa_snaps.contains_key(&2), "reason {reason}");
        assert!(rkv.take_prune_events().is_empty(), "reason {reason}");
    }
}

#[test]
fn forward_queue_full_parent_preserves_durable_descendants() {
    use super::super::disk_tier::HEADER_LEN;
    use std::sync::atomic::{AtomicBool, Ordering};
    struct QueueGateSpace { armed: AtomicBool, blocked: AtomicBool, released: AtomicBool }
    impl FreeSpaceProvider for QueueGateSpace {
        fn volume_space(&self, _: &Path) -> Option<(u64, u64)> {
            if self.armed.load(Ordering::SeqCst) && !self.blocked.swap(true, Ordering::SeqCst) {
                while !self.released.load(Ordering::SeqCst) { std::thread::sleep(Duration::from_millis(1)); }
            }
            Some((u64::MAX / 2, 1u64 << 40))
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let gate = Arc::new(QueueGateSpace {
        armed: AtomicBool::new(false),
        blocked: AtomicBool::new(false),
        released: AtomicBool::new(false),
    });
    let tier = DiskKvTier::open_with_provider(dir.path(), 0x8004, (HEADER_LEN + 4) as u64, gate.clone()).unwrap().0;
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(tier);
    struct ReleaseGate(Arc<QueueGateSpace>);
    impl Drop for ReleaseGate {
        fn drop(&mut self) { self.0.released.store(true, Ordering::SeqCst); }
    }
    let _release_gate = ReleaseGate(gate.clone());
    gate.armed.store(true, Ordering::SeqCst);
    assert!(rkv.disk_tier.as_ref().unwrap().enqueue_page_tracked(0x1, 0, 0, 128, Arc::from([1u8; 4])).is_some());
    wait_until(|| gate.blocked.load(Ordering::SeqCst), "writer blocked");
    // Fill the queue with records over the tiny cap so draining after release
    // is fast (one write, the rest Oversize drops).
    for i in 0..2048u64 {
        assert!(rkv.disk_tier.as_ref().unwrap().enqueue_page_tracked(0x2000 + i, 0, 0, 128, Arc::from([1u8; 8])).is_some());
    }
    rkv.ram_tier = RamKvTier::new(1024);
    for i in 0..DEFERRED_DISK_MAX_PAGES as u64 {
        assert!(rkv.defer_disk_page(0x9000 + i, 0, 0, 128, vec![1u8; 8]));
    }
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Ram(1), 1, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Disk(2), 0, 0));
    rkv.ram_tier.insert_page(2, &[2u8; 8], 1, 1, 128);
    rkv.disk_persisted.insert(2);
    rkv.disk_snaps.insert(2);
    rkv.swa_snaps.insert(swa_snap(2));
    rkv.forward_page_evictions(None, RamEvictions::admitted(vec![(1, ram_entry(4))], Vec::new()));
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2));
    assert_eq!(rkv.blocks.get(&2).map(|b| b.loc), Some(BlockLoc::Disk(2)));
    assert!(rkv.disk_persisted.contains(&2) && rkv.disk_snaps.contains(&2) && rkv.swa_snaps.contains_key(&2));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn dropped_pending_disk_parent_preserves_durable_descendant() {
    use super::super::disk_tier::{DiskAck, DiskAckOutcome};
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::PendingDisk { hash: 1, gen: 7 }, 1, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Disk(2), 0, 0));
    rkv.pending_disk_pages.insert(1, 7);
    rkv.disk_persisted.insert(2);
    rkv.disk_snaps.insert(2);
    rkv.swa_snaps.insert(swa_snap(2));
    rkv.apply_disk_ack(DiskAck { gen: 7, is_snap: false, hash: 1, outcome: DiskAckOutcome::Dropped(DiskDropReason::IoError) });
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2));
    assert!(!rkv.pending_disk_pages.contains_key(&1) && rkv.disk_persisted.contains(&2));
    assert!(rkv.disk_snaps.contains(&2) && rkv.swa_snaps.contains_key(&2));
    assert!(rkv.take_prune_events().is_empty());
}

#[test]
fn issue22_disk_evicted_ancestor_ack_preserves_durable_subtree() {
    use super::super::disk_tier::{DiskAck, DiskAckOutcome};
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(1024);
    rkv.blocks.insert(1, blk(1, 0, BlockLoc::Disk(1), 1, 0));
    rkv.blocks.insert(2, blk(2, 1, BlockLoc::Disk(2), 1, 0));
    rkv.blocks.insert(3, blk(3, 2, BlockLoc::Ram(3), 0, 0));
    rkv.ram_tier.insert_page(3, &[3u8; 8], 2, 2, 128);
    for h in [1u64, 2, 3] {
        rkv.disk_persisted.insert(h);
        rkv.disk_snaps.insert(h);
        rkv.swa_snaps.insert(swa_snap(h));
    }
    rkv.apply_disk_ack(DiskAck { gen: 0, is_snap: false, hash: 1, outcome: DiskAckOutcome::Evicted });
    assert!(!rkv.disk_persisted.contains(&1), "evicted ancestor's own durable marker clears");
    assert!(rkv.blocks.contains_key(&1) && rkv.blocks.contains_key(&2) && rkv.blocks.contains_key(&3));
    for h in [2u64, 3] {
        assert!(rkv.disk_persisted.contains(&h) && rkv.disk_snaps.contains(&h) && rkv.swa_snaps.contains_key(&h));
    }
    assert_eq!(rkv.blocks.get(&2).map(|b| b.loc), Some(BlockLoc::Disk(2)));
    assert_eq!(rkv.blocks.get(&3).map(|b| b.loc), Some(BlockLoc::Ram(3)));
    assert!(rkv.ram_tier.contains_page(3));
    assert!(rkv.take_prune_events().is_empty());
}

fn discovered_page(hash: u64, parent_hash: u64, block_idx: u32, block_len: u16) -> DiscoveredBlock {
    DiscoveredBlock { hash, parent_hash, block_idx, block_len }
}

fn kept_hashes(discovered: Vec<DiscoveredBlock>) -> Vec<u64> {
    let dir = tempfile::tempdir().unwrap();
    let tier = make_disk_tier(dir.path(), 0x9001, u64::MAX / 2);
    let mgr = RadixKvManager::new_with_tiers(
        64,
        0,
        0,
        Some((tier, discovered, Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    let mut kept: Vec<u64> = mgr.blocks.keys().copied().collect();
    kept.sort_unstable();
    kept
}

#[test]
fn startup_chain_prunes_missing_parent_and_keeps_root() {
    let full = KV_GLOBAL_PAGE as u16;
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x10, 0, 0, full),
            discovered_page(0x11, 0x99, 1, full),
        ]),
        vec![0x10]
    );
}

#[test]
fn startup_chain_prunes_cycle() {
    let full = KV_GLOBAL_PAGE as u16;
    assert!(kept_hashes(vec![
        discovered_page(0x20, 0x21, 1, full),
        discovered_page(0x21, 0x20, 0, full),
    ])
    .is_empty());
}

#[test]
fn startup_chain_prunes_partial_root() {
    let full = KV_GLOBAL_PAGE as u16;
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x40, 0, 1, full),
            discovered_page(0x41, 0, 0, full),
        ]),
        vec![0x41]
    );
}

#[test]
fn startup_chain_validates_leaf_block_len() {
    let full = KV_GLOBAL_PAGE as u16;
    let min = RADIX_SUB_ALIGN as u16;
    // Invalid leaves: below the sub-page alignment, above a global page, or
    // unaligned are rejected.
    assert!(kept_hashes(vec![discovered_page(0x50, 0, 0, min - 1)]).is_empty());
    assert!(kept_hashes(vec![discovered_page(0x51, 0, 0, full + 1)]).is_empty());
    assert!(kept_hashes(vec![discovered_page(0x52, 0, 0, full - 1)]).is_empty());
    // A sub-page root leaf is valid.
    assert_eq!(kept_hashes(vec![discovered_page(0x60, 0, 0, min)]), vec![0x60]);
    // A full-page root followed by a sub-page tail leaf is valid.
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x70, 0, 0, full),
            discovered_page(0x71, 0x70, 1, full - min),
        ]),
        vec![0x70, 0x71]
    );
    // Invalid leaves under a full root are pruned while the root survives.
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x80, 0, 0, full),
            discovered_page(0x81, 0x80, 1, min - 1),
        ]),
        vec![0x80]
    );
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x82, 0, 0, full),
            discovered_page(0x83, 0x82, 1, full + 1),
        ]),
        vec![0x82]
    );
    // Sub-page blocks are valid only as leaves; a full child under a sub-page
    // root is rejected while the partial root itself survives.
    assert_eq!(
        kept_hashes(vec![
            discovered_page(0x90, 0, 0, min),
            discovered_page(0x91, 0x90, 1, full),
        ]),
        vec![0x90]
    );
}

#[test]
fn startup_chain_keeps_valid_partial_root_and_tail_files_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x9100;
    let full = KV_GLOBAL_PAGE as u16;
    let min = RADIX_SUB_ALIGN as u16;
    let ns;
    {
        let tier = make_disk_tier(dir.path(), fp, u64::MAX / 2);
        ns = tier.namespace_dir.clone();
        assert!(tier.enqueue_page(0x60, 0, 0, min, Arc::from([1u8; 16])));
        assert!(tier.enqueue_page(0x70, 0, 0, full, Arc::from([2u8; 16])));
        assert!(tier.enqueue_page(0x71, 0x70, 1, 96, Arc::from([3u8; 16])));
        wait_until(
            || tier.writes.load(std::sync::atomic::Ordering::SeqCst) == 3,
            "partial leaf disk writes",
        );
    }
    let (tier, discovered, _) = DiskKvTier::open_with_provider(
        dir.path(),
        fp,
        1 << 30,
        Arc::new(TestSpace { free: u64::MAX / 2, total: 1u64 << 40 }),
    )
    .unwrap();
    assert_eq!(discovered.len(), 3);
    let mgr = RadixKvManager::new_with_tiers(
        64,
        0,
        0,
        Some((tier, discovered, Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    assert_eq!(mgr.blocks.get(&0x60).map(|b| b.block_len), Some(min as usize));
    assert_eq!(mgr.blocks.get(&0x70).map(|b| b.block_len), Some(full as usize));
    assert_eq!(mgr.blocks.get(&0x71).map(|b| b.block_len), Some(96));
    assert_eq!(
        mgr.disk_tier_ref().unwrap().evictions.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "valid partial leaves must not be pruned or counted as evictions"
    );
    for hash in [0x60u64, 0x70, 0x71] {
        assert!(
            super::super::disk_index::page_path(&ns, hash).exists(),
            "valid partial record {hash:#x} must survive restart and startup chain validation"
        );
    }
}

#[test]
fn startup_chain_prunes_orphan_snap_file_and_keeps_root_snap() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x9002;
    let tier = make_disk_tier(dir.path(), fp, u64::MAX / 2);
    tier.enqueue_snap(0x99, Arc::from([9u8; 4]));
    wait_until(
        || tier.writes.load(std::sync::atomic::Ordering::SeqCst) == 1,
        "orphan snap write",
    );
    let ns = tier.namespace_dir.clone();
    let orphan_path = super::super::disk_index::snap_path(&ns, 0x99);
    assert!(orphan_path.exists());
    let full = KV_GLOBAL_PAGE as u16;
    let mgr = RadixKvManager::new_with_tiers(
        64,
        0,
        0,
        Some((
            tier,
            vec![discovered_page(0x10, 0, 0, full)],
            vec![0x10, 0x99],
        )),
        std::ptr::null_mut(),
    )
    .unwrap();
    assert!(mgr.disk_snaps.contains(&0x10));
    assert!(!mgr.disk_snaps.contains(&0x99), "orphan snap must be pruned");
    assert!(!orphan_path.exists(), "orphan snap file must be synchronously removed at startup");
}

#[test]
fn occupied_pages_is_max_minus_free_and_distinct_from_active_pages() {
    let mut rkv = RadixKvManager::new(4);
    let mut kv = dummy_kv();
    kv.max_global_pages = 4;
    assert_eq!((rkv.occupied_pages(&kv), rkv.active_pages()), (4, 0));
    kv.free_pages = vec![0, 2];
    assert_eq!(rkv.occupied_pages(&kv), 2);
    rkv.active_refs[1] = 1;
    assert_eq!((rkv.occupied_pages(&kv), rkv.active_pages()), (2, 1));
    kv.free_pages = vec![0, 1, 2, 3, 99];
    assert_eq!(rkv.occupied_pages(&kv), 0, "saturating: over-full free list never underflows");
}

#[test]
fn deferred_disk_snap_flushes_on_reconcile() {
    let dir = tempfile::tempdir().unwrap();
    let mut rkv = RadixKvManager::new(8);
    rkv.disk_tier = Some(make_disk_tier(dir.path(), 51, u64::MAX / 2));
    assert!(rkv.defer_disk_snap(7, 0, vec![3u8; 4]) && rkv.defer_disk_snap(8, 1, vec![4u8; 4]));
    assert!(!rkv.defer_disk_snap(7, 0, vec![3u8; 4]), "duplicate hash is not parked twice");
    assert_eq!((rkv.deferred_disk_snap_count(), rkv.deferred_disk_snap_bytes()), (2, 8));
    rkv.poll_disk_acks();
    assert_eq!(rkv.deferred_disk_snap_count(), 0);
    assert!(rkv.pending_disk_snaps.contains_key(&7) && rkv.pending_disk_snaps.contains_key(&8));
}

#[test]
fn pending_snap_ack_promotion_clears_restore_miss_cache() {
    use super::super::disk_tier::{DiskAck, DiskAckOutcome};
    let mut rkv = RadixKvManager::new(4);
    rkv.pending_disk_snaps.insert(9, 7);
    rkv.restore_miss_cache.insert(123, ("snap_missing", 512));
    rkv.apply_disk_ack(DiskAck { gen: 7, is_snap: true, hash: 9, outcome: DiskAckOutcome::Committed });
    assert!(rkv.disk_snaps.contains(&9) && rkv.restore_miss_cache.is_empty());
}

#[test]
fn spill_snap_to_ram_tier_clears_restore_miss_cache() {
    let mut rkv = RadixKvManager::new(8);
    rkv.ram_tier = RamKvTier::new(10_000);
    rkv.restore_miss_cache.insert(42, ("snap_missing", 512));
    assert!(rkv.spill_snap_to_ram_tier(None, 9, swa_snap(9)));
    assert!(rkv.ram_tier.contains_snap(9) && rkv.restore_miss_cache.is_empty());
}

