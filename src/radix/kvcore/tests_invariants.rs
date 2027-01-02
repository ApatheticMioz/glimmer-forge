//! Randomized state-machine invariant tests directly against `RadixKvManager`
//! and `PagedKvPool` (no mocked adapters).

use crate::radix::blocks::{RadixKvManager, SnapTier, MAX_HIDRAFT_SNAP_BYTES};
use super::super::keys::PAGE_TOKENS;
use crate::radix::tier::{compute_layout_fingerprint, DiskKvTier, LayoutFingerprintInputs};
use crate::engine::{PagedKvPool, SwaKvType, KV_GLOBAL_PAGE};
use std::collections::BTreeSet;
use std::path::Path;

const TEST_POOL_PAGES: usize = 32;
const TEST_PAGE_BYTES: usize = 40960;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn range(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next() as usize) % n
        }
    }
}

fn kv_pool(max_pages: usize) -> PagedKvPool {
    let dev = || crate::cuda::DevBuf {
        ptr: std::ptr::null_mut(),
        bytes: 0,
    };
    PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: SwaKvType::Q8_0,
        swa_layer_bytes: 8,
        max_global_pages: max_pages,
        max_swa_slots: 4,
        global_pool: dev(),
        swa_pool: dev(),
        hidraft_q_ring: dev(),
        hidraft_q_pos: dev(),
        hidraft_q_tmp: dev(),
        free_pages: (0..max_pages as i32).rev().collect(),
        layer_to_pool_idx: vec![0],
    }
}

fn new_disk_rkv(dir: &Path, total_pages: usize, ram_budget: usize, cap: u64) -> RadixKvManager {
    let (tier, _, _) = DiskKvTier::open_with_reserve(dir, 0xCAFE_BEEF_0042, cap, None).unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        total_pages,
        TEST_PAGE_BYTES,
        ram_budget,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    rkv
}

fn new_mem_rkv(total_pages: usize, ram_budget: usize) -> RadixKvManager {
    let mut rkv = RadixKvManager::new_with_tiers(
        total_pages,
        TEST_PAGE_BYTES,
        ram_budget,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    rkv
}

fn conv_tokens(conv_id: u32, len: usize) -> Vec<u32> {
    (0..len)
        .map(|i| conv_id.wrapping_mul(100_003).wrapping_add(i as u32 + 1))
        .collect()
}

fn run_random_sequence(seed: u64, ops: usize, with_disk: bool, ram_budget: usize) {
    let dir = tempfile::tempdir().unwrap();
    let mut kv = kv_pool(TEST_POOL_PAGES);
    let mut rkv = if with_disk {
        new_disk_rkv(dir.path(), TEST_POOL_PAGES, ram_budget, 128 * 1024 * 1024)
    } else {
        new_mem_rkv(TEST_POOL_PAGES, ram_budget)
    };
    let mut rng = Rng(seed);
    let mut live_seqs: Vec<Vec<i32>> = Vec::new();
    let mut known_prompts: Vec<Vec<u32>> = Vec::new();
    let mut durable_prompts: Vec<(Vec<u32>, usize)> = Vec::new();

    for step in 0..ops {
        rkv.check_invariants(&kv);
        match rng.range(100) {
            0..=34 => {
                // insert_prefix: multi-turn shared or new conversation (full or partial len).
                let conv = (rng.range(4) + 1) as u32;
                let pages = 1 + rng.range(6); // 1..=6 pages
                let sub = if rng.range(3) == 0 {
                    16 * (1 + rng.range(7))
                } else {
                    0
                };
                let tok_len = pages * PAGE_TOKENS + sub;
                let toks = conv_tokens(conv, tok_len);
                let need_pages = tok_len.div_ceil(KV_GLOBAL_PAGE);
                if let Ok(tbl) = rkv.alloc_pages(&mut kv, need_pages) {
                    rkv.insert_prefix(
                        &mut kv,
                        None,
                        &toks,
                        &tbl,
                        0,
                        0,
                        None,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    if with_disk && tok_len >= 512 {
                        let expected_snap = (tok_len / PAGE_TOKENS) * PAGE_TOKENS;
                        if rkv
                            .core()
                            .snaps
                            .values()
                            .any(|s| s.token_end == expected_snap && s.loc.has_durable_disk())
                        {
                            durable_prompts.push((toks.clone(), expected_snap));
                        }
                    }
                    if known_prompts.len() < 16 {
                        known_prompts.push(toks);
                    } else {
                        let idx = rng.range(known_prompts.len());
                        known_prompts[idx] = toks;
                    }
                    if rng.range(2) == 0 {
                        rkv.release_pages(&mut kv, &tbl);
                    } else {
                        live_seqs.push(tbl);
                    }
                }
            }
            35..=59 => {
                // match_and_restore against a known prompt (optionally extended).
                if !known_prompts.is_empty() {
                    let mut toks = known_prompts[rng.range(known_prompts.len())].clone();
                    if rng.range(2) == 0 {
                        toks.extend((0..32).map(|i| 900_000 + i + step as u32));
                    }
                    if let Ok(out) = rkv.match_and_restore(
                        &mut kv,
                        None,
                        &toks,
                        0,
                        0,
                        std::ptr::null_mut(),
                    ) {
                        if !out.page_tbl.is_empty() {
                            if rng.range(2) == 0 {
                                rkv.release_pages(&mut kv, &out.page_tbl);
                            } else {
                                live_seqs.push(out.page_tbl);
                            }
                        }
                    }
                }
            }
            60..=74 => {
                // alloc_pages (exercises eviction under pressure).
                let n = 1 + rng.range(6);
                if let Ok(p) = rkv.alloc_pages(&mut kv, n) {
                    if rng.range(2) == 0 {
                        rkv.release_pages(&mut kv, &p);
                    } else {
                        live_seqs.push(p);
                    }
                }
            }
            75..=89 => {
                // release a random live sequence.
                if !live_seqs.is_empty() {
                    let idx = rng.range(live_seqs.len());
                    let tbl = live_seqs.swap_remove(idx);
                    rkv.release_pages(&mut kv, &tbl);
                }
            }
            _ => {
                // direct evict_one_leaf.
                let free_before = kv.free_pages.len();
                let evicted = rkv.evict_one_leaf(&mut kv);
                if evicted {
                    assert!(
                        kv.free_pages.len() > free_before,
                        "evict_one_leaf returned true without freeing a GPU page"
                    );
                } else {
                    assert_eq!(rkv.count_evictable_pages(), 0);
                }
            }
        }
        rkv.check_invariants(&kv);
    }

    // Drain all active sequences; full pool MUST be reclaimable (0 stranded pages).
    for tbl in live_seqs.drain(..) {
        rkv.release_pages(&mut kv, &tbl);
    }
    assert_eq!(rkv.active_pages(), 0);
    rkv.check_invariants(&kv);
    let snap_count_before = rkv.core().snaps.len();
    let all = rkv
        .alloc_pages(&mut kv, TEST_POOL_PAGES)
        .expect("alloc_pages(total_pages) must ALWAYS succeed when active_refs == 0");
    assert_eq!(all.len(), TEST_POOL_PAGES);
    rkv.check_invariants(&kv);
    if with_disk {
        // Evicting GPU pages must NOT destroy durable disk snapshots.
        assert_eq!(
            rkv.core().snaps.len(),
            snap_count_before,
            "GPU eviction destroyed durable disk snapshots"
        );
    } else if ram_budget == 0 {
        // Default no-disk + no-RAM mode: full drain must prune zombie nodes/snaps.
        assert_eq!(
            rkv.core().tree.nodes().count(),
            0,
            "no-disk + no-RAM mode leaked zombie RadixTree nodes after full drain"
        );
        assert_eq!(
            rkv.core().snaps.len(),
            0,
            "no-disk + no-RAM mode leaked dead snapshots after full drain"
        );
    }
    rkv.release_pages(&mut kv, &all);
    rkv.check_invariants(&kv);

    if with_disk && !durable_prompts.is_empty() {
        let surviving_keys: Vec<_> = rkv
            .core()
            .snaps
            .values()
            .filter(|s| s.loc.has_durable_disk())
            .map(|s| s.key)
            .collect();
        drop(rkv);
        let mut rkv2 = new_disk_rkv(dir.path(), TEST_POOL_PAGES, ram_budget, 128 * 1024 * 1024);
        let mut kv2 = kv_pool(TEST_POOL_PAGES);
        rkv2.check_invariants(&kv2);
        for k in &surviving_keys {
            assert!(
                rkv2.core().snaps.contains_key(k),
                "durable snapshot {:?} vanished after reopen",
                k
            );
        }
        if let Some((toks, _)) = durable_prompts.last() {
            let _ = rkv2
                .match_and_restore(&mut kv2, None, toks, 0, 0, std::ptr::null_mut())
                .unwrap();
            rkv2.check_invariants(&kv2);
        }
    }
}

#[test]
fn randomized_state_machine_disk_and_ram_invariants() {
    for seed in [1u64, 7, 42, 1337, 9999] {
        run_random_sequence(seed, 250, true, 4 * TEST_PAGE_BYTES);
    }
}

#[test]
fn randomized_state_machine_no_disk_creates_zero_temp_dirs() {
    let prefix = format!("glimmer-kv-mem-{}-", std::process::id());
    let temp = std::env::temp_dir();
    let before: BTreeSet<String> = std::fs::read_dir(&temp)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| name.starts_with(&prefix))
        .collect();

    for seed in [3u64, 19, 101] {
        run_random_sequence(seed, 220, false, 0);
        run_random_sequence(seed.wrapping_add(500), 220, false, 4 * TEST_PAGE_BYTES);
    }

    let after: BTreeSet<String> = std::fs::read_dir(&temp)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| name.starts_with(&prefix))
        .collect();
    assert_eq!(
        after, before,
        "no-disk mode created %TEMP% glimmer-kv-mem directories"
    );
}

#[test]
fn partial_and_clamped_restores_never_alias_shared_gpu_page() {
    let dir = tempfile::tempdir().unwrap();
    let mut kv = kv_pool(32);
    let mut rkv = new_disk_rkv(dir.path(), 32, 0, 64 * 1024 * 1024);

    // Full 4-page prefix (512 tokens): clamped exact-match CoW.
    let full = conv_tokens(77, 512);
    let p_tbl = rkv.alloc_pages(&mut kv, 4).unwrap();
    rkv.insert_prefix(&mut kv, None, &full, &p_tbl, 0, 0, None, std::ptr::null_mut())
        .unwrap();
    rkv.release_pages(&mut kv, &p_tbl);
    rkv.check_invariants(&kv);

    let out = rkv
        .match_and_restore(&mut kv, None, &full, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.matched_tokens, 512);
    let cached_last = out.page_tbl[3];
    assert!(rkv.is_page_shared(cached_last));
    let private_last = rkv
        .cow_clone_page_if_shared(&mut kv, cached_last, std::ptr::null_mut())
        .unwrap();
    assert_ne!(
        private_last, cached_last,
        "clamped tail page must CoW-clone instead of aliasing cached page"
    );
    assert_eq!(rkv.block_refs[cached_last as usize], 1);
    assert_eq!(rkv.block_refs[private_last as usize], 0);
    assert_eq!(rkv.active_refs[private_last as usize], 1);
    rkv.check_invariants(&kv);
    rkv.release_pages(&mut kv, &[private_last]);
    rkv.release_pages(&mut kv, &out.page_tbl[..3]);
    rkv.check_invariants(&kv);

    // Partial resident tail: two concurrent restores must get distinct tail pages.
    let mut rkv2 = new_mem_rkv(32, 0);
    let mut kv2 = kv_pool(32);
    kv2.n_swa_layers = 0;
    kv2.swa_layer_bytes = 0;
    let partial = conv_tokens(88, 528); // 4 full + 16 partial
    let p_tbl2 = rkv2.alloc_pages(&mut kv2, 5).unwrap();
    rkv2.insert_prefix(&mut kv2, None, &partial, &p_tbl2, 0, 0, None, std::ptr::null_mut())
        .unwrap();
    // Seed a snapshot directly on the partial leaf to force partial-tail restore.
    let keys = rkv2.prompt_chain(&partial);
    let leaf = *keys.last().unwrap();
    rkv2.test_seed_snap_key(leaf, SnapTier::Reply);
    rkv2.release_pages(&mut kv2, &p_tbl2);

    let r1 = rkv2
        .match_and_restore(&mut kv2, None, &partial, 0, 0, std::ptr::null_mut())
        .unwrap();
    let r2 = rkv2
        .match_and_restore(&mut kv2, None, &partial, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(r1.page_tbl.len(), 5, "{:?}", r1.report);
    assert_eq!(r2.page_tbl.len(), 5);
    assert_ne!(r1.page_tbl[4], p_tbl2[4], "partial tail aliased cached page");
    assert_ne!(r2.page_tbl[4], p_tbl2[4], "partial tail aliased cached page");
    assert_ne!(r1.page_tbl[4], r2.page_tbl[4], "concurrent partial tails aliased");
    rkv2.check_invariants(&kv2);
    rkv2.release_pages(&mut kv2, &r1.page_tbl);
    rkv2.release_pages(&mut kv2, &r2.page_tbl);
    rkv2.check_invariants(&kv2);
}

#[test]
fn ram_and_snapshot_budgets_enforce_lru_eviction() {
    let dir = tempfile::tempdir().unwrap();
    let mut kv = kv_pool(32);
    // Budget for 3 pages of RAM payloads.
    let mut rkv = new_disk_rkv(dir.path(), 32, 3 * TEST_PAGE_BYTES, 64 * 1024 * 1024);
    for conv in 1..=3u32 {
        let toks = conv_tokens(conv, 512); // 4 pages each = 12 pages total
        let tbl = rkv.alloc_pages(&mut kv, 4).unwrap();
        rkv.insert_prefix(&mut kv, None, &toks, &tbl, 0, 0, None, std::ptr::null_mut())
            .unwrap();
        rkv.check_invariants(&kv);
        rkv.release_pages(&mut kv, &tbl);
    }
    assert!(rkv.ram_used_bytes() <= 3 * TEST_PAGE_BYTES);
    assert!(rkv.ram_evictions() > 0, "expected real RAM LRU evictions");

    // Snapshot budget enforcement: allow ~1 snapshot worth of bytes.
    let one_snap_bytes = rkv.swa_dflash_total_bytes() / rkv.swa_snaps_len().max(1);
    rkv.snap_budget = one_snap_bytes.max(1);
    let toks4 = conv_tokens(4, 512);
    let tbl4 = rkv.alloc_pages(&mut kv, 4).unwrap();
    rkv.insert_prefix(&mut kv, None, &toks4, &tbl4, 0, 0, None, std::ptr::null_mut())
        .unwrap();
    rkv.release_pages(&mut kv, &tbl4);
    assert!(rkv.snap_evictions() > 0, "expected real snapshot LRU evictions");
    assert!(rkv.swa_snaps_len() <= 2);
    rkv.check_invariants(&kv);
    const { assert!(MAX_HIDRAFT_SNAP_BYTES > 1024 * 1024 * 1024); }
}

#[test]
fn off_gpu_child_does_not_strand_gpu_parent_and_lineage_groups_turns() {
    let dir = tempfile::tempdir().unwrap();
    let mut kv = kv_pool(32);
    let mut rkv = new_disk_rkv(dir.path(), 32, 0, 64 * 1024 * 1024);

    // Insert 5 growing turns of one conversation; lineage must group them to <= 3 snaps.
    for pages in 4..=8usize {
        let toks = conv_tokens(55, pages * PAGE_TOKENS);
        let tbl = rkv.alloc_pages(&mut kv, pages).unwrap();
        rkv.insert_prefix(&mut kv, None, &toks, &tbl, 0, 0, None, std::ptr::null_mut())
            .unwrap();
        rkv.release_pages(&mut kv, &tbl);
        rkv.check_invariants(&kv);
    }
    let lineages: BTreeSet<String> = rkv
        .core()
        .snaps
        .values()
        .map(|s| s.lineage.clone())
        .collect();
    assert_eq!(lineages.len(), 1, "all turns of one conversation must share one lineage");
    assert!(!lineages.iter().next().unwrap().is_empty());
    assert!(
        rkv.core().snaps.len() <= 3,
        "expected max_snaps_per_lineage=3, got {}",
        rkv.core().snaps.len()
    );
    assert!(
        rkv.core().tree.nodes().all(|n| !n.lineage.is_empty()),
        "PageNode.lineage must be populated"
    );

    // Detach the deepest child from GPU (disk-only child) and verify parent stays evictable.
    let parent_node = rkv
        .core()
        .tree
        .nodes()
        .find(|n| n.block_idx == 0)
        .unwrap()
        .key;
    let leaf_node = rkv
        .core()
        .tree
        .nodes()
        .filter(|n| n.children.is_empty() && n.loc.gpu.is_some())
        .max_by_key(|n| n.block_idx)
        .unwrap()
        .key;
    assert!(rkv.evict_one_leaf(&mut kv));
    assert!(rkv.core().page(leaf_node).is_none_or(|n| n.loc.gpu.is_none()));
    assert!(rkv.core().page(parent_node).is_some());
    let snaps_before = rkv.core().snaps.len();
    let all = rkv.alloc_pages(&mut kv, 32).unwrap();
    assert_eq!(rkv.core().snaps.len(), snaps_before);
    rkv.release_pages(&mut kv, &all);
    rkv.check_invariants(&kv);
}

#[test]
fn restore_holding_lease_and_draft_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let mut kv = kv_pool(32);
    let mut rkv = new_disk_rkv(dir.path(), 32, 0, 64 * 1024 * 1024);
    let toks = conv_tokens(9, 512);
    let tbl = rkv.alloc_pages(&mut kv, 4).unwrap();
    rkv.insert_prefix(&mut kv, None, &toks, &tbl, 0, 0, None, std::ptr::null_mut())
        .unwrap();
    rkv.release_pages(&mut kv, &tbl);

    let chain = rkv.prompt_chain(&toks);
    let rep = rkv.core_mut().restore_holding_lease(&chain);
    let lease_id = rep.lease.expect("restore_holding_lease must return active lease");
    assert!(!rkv.evict_one_leaf(&mut kv), "leased pages must not be evicted");
    assert!(rkv.core_mut().release_lease(lease_id));
    assert!(rkv.evict_one_leaf(&mut kv), "pages must evict after lease release");
    rkv.check_invariants(&kv);

    // Fingerprint must distinguish None vs draft_a vs draft_b.
    let model = dir.path().join("model.gguf");
    let draft_a = dir.path().join("draft_a.gguf");
    let draft_b = dir.path().join("draft_b.gguf");
    std::fs::write(&model, vec![1u8; 4096]).unwrap();
    std::fs::write(&draft_a, vec![2u8; 4096]).unwrap();
    std::fs::write(&draft_b, vec![3u8; 4096]).unwrap();
    let base = |dp| LayoutFingerprintInputs {
        model_path: &model,
        n_global_layers: 8,
        n_swa_layers: 24,
        swa_kv_type: "q4_1",
        swa_window: 512,
        loras: &[],
        projections: &[],
        draft_path: dp,
    };
    let fp_none = compute_layout_fingerprint(&base(None)).unwrap();
    let fp_a = compute_layout_fingerprint(&base(Some(&draft_a))).unwrap();
    let fp_b = compute_layout_fingerprint(&base(Some(&draft_b))).unwrap();
    assert_ne!(fp_none, fp_a);
    assert_ne!(fp_a, fp_b);
}

#[test]
fn aliased_partial_leaves_528_and_544_free_shared_slot_without_oom() {
    let mut kv = kv_pool(8);
    let mut rkv = new_mem_rkv(8, 0);
    let toks_544 = conv_tokens(42, 544);
    let p_tbl = rkv.alloc_pages(&mut kv, 5).unwrap();
    // First insert 528 tokens (4 full pages + 16-tok partial leaf bound to p4).
    rkv.insert_prefix(
        &mut kv,
        None,
        &toks_544[..528],
        &p_tbl,
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    // Then extend on the same slot p4 to 544 tokens (32-tok partial leaf ALSO bound to p4).
    rkv.insert_prefix(
        &mut kv,
        None,
        &toks_544,
        &p_tbl,
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    let shared_p4 = p_tbl[4];
    assert_eq!(
        rkv.block_refs[shared_p4 as usize], 2,
        "expected both partial leaves to alias physical slot {shared_p4}"
    );
    rkv.release_pages(&mut kv, &p_tbl);
    // count_evictable_pages must count physical GPU slots (5), NOT raw nodes (6).
    assert_eq!(rkv.count_evictable_pages(), 5);
    rkv.check_invariants(&kv);
    // Full pool MUST be reclaimable without false KV OOM.
    let all = rkv.alloc_pages(&mut kv, 8).expect("aliased leaves must free shared slot");
    assert_eq!(all.len(), 8);
    rkv.release_pages(&mut kv, &all);
    rkv.check_invariants(&kv);
}

#[test]
fn multiturn_tool_result_extensions_hit_cached_prefix_in_disk_and_mem_modes() {
    for with_disk in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut kv = kv_pool(64);
        let mut rkv = if with_disk {
            new_disk_rkv(dir.path(), 64, 0, 64 * 1024 * 1024)
        } else {
            new_mem_rkv(64, 0)
        };
        let mut history = conv_tokens(777, 512); // shared system prompt (4 full pages)
        let sys_tbl = rkv.alloc_pages(&mut kv, 4).unwrap();
        rkv.insert_prefix_with_tier_kv(
            &mut kv,
            None,
            &history,
            &sys_tbl,
            0,
            0,
            None,
            std::ptr::null_mut(),
            SnapTier::System,
        )
        .unwrap();
        rkv.release_pages(&mut kv, &sys_tbl);

        // Simulate 4 consecutive tool-calling turns:
        //  1. Prefill hits previous turn's TurnCkpt (or System on turn 0).
        //  2. Prefill saves TurnCkpt at prompt_end.
        //  3. Reply appends assistant tokens and saves Reply checkpoint.
        //  4. Next tool-result prompt diverges right after TurnCkpt (before Reply tail).
        let mut last_turn_end = 512usize;
        for turn in 1..=4u32 {
            let mut prompt = history.clone();
            prompt.extend((0..256).map(|i| 500_000 + turn * 1000 + i));
            let out = rkv
                .match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut())
                .unwrap();
            assert!(
                out.matched_tokens >= last_turn_end,
                "with_disk={with_disk} turn={turn}: expected cached >= {last_turn_end}, got {} (reason={})",
                out.matched_tokens,
                out.report.reason
            );
            assert_ne!(out.report.reason, "snap_missing_dependency");
            assert!(out.matched_tokens * 10 >= last_turn_end * 9);

            let need = prompt.len().div_ceil(KV_GLOBAL_PAGE);
            let mut tbl = out.page_tbl;
            if tbl.len() < need {
                let extra = rkv.alloc_pages(&mut kv, need - tbl.len()).unwrap();
                tbl.extend(extra);
            }
            // Prefill TurnCkpt at prompt boundary (aligned full pages).
            rkv.insert_prefix_with_tier_kv(
                &mut kv,
                None,
                &prompt,
                &tbl,
                0,
                0,
                None,
                std::ptr::null_mut(),
                SnapTier::TurnCkpt,
            )
            .unwrap();
            // Reply extends past prompt boundary by 160 tokens (next full page).
            let mut reply = prompt.clone();
            reply.extend((0..160).map(|i| 800_000 + turn * 1000 + i));
            let rneed = reply.len().div_ceil(KV_GLOBAL_PAGE);
            if tbl.len() < rneed {
                let extra = rkv.alloc_pages(&mut kv, rneed - tbl.len()).unwrap();
                tbl.extend(extra);
            }
            rkv.insert_prefix_with_tier_kv(
                &mut kv,
                None,
                &reply,
                &tbl,
                0,
                0,
                None,
                std::ptr::null_mut(),
                SnapTier::Reply,
            )
            .unwrap();
            rkv.release_pages(&mut kv, &tbl);
            rkv.check_invariants(&kv);

            // Next tool-result turn shares up to `prompt` (TurnCkpt), NOT `reply`.
            last_turn_end = (prompt.len() / PAGE_TOKENS) * PAGE_TOKENS;
            history = prompt;
        }
    }
}
