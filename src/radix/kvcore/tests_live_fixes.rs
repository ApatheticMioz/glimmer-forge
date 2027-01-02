//! Live P1 L1/L2 regression tests: shared-prefix warm reuse after full-page
//! snapshot anchoring/retention/restart and cap-full eviction without wedging.

use super::super::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::super::machine::CacheStateMachine;
use super::super::publish::PutStatus;
use super::super::records::*;
use crate::radix::RadixKvManager;
use std::path::Path;

fn ns() -> NamespaceKey {
    let mut n = NamespaceKey::new(0x1234_5678_9abc_def0_u128, 1, 0, 1);
    n.page_tokens = PAGE_TOKENS as u16;
    n
}

fn open(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, ns(), CoreConfig::new(cap)).unwrap()
}

fn kv_pool() -> crate::engine::PagedKvPool {
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    crate::engine::PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: crate::engine::SwaKvType::Q8_0,
        swa_layer_bytes: 8,
        max_global_pages: 64,
        max_swa_slots: 1,
        global_pool: dev(),
        swa_pool: dev(),
        hidraft_q_ring: dev(),
        hidraft_q_pos: dev(),
        hidraft_q_tmp: dev(),
        free_pages: (0..64).rev().collect(),
        layer_to_pool_idx: vec![0],
    }
}

fn new_rkv(dir: &Path, cap: u64) -> RadixKvManager {
    let (tier, _, _) =
        crate::radix::DiskKvTier::open_with_reserve(dir, 0xABBA_0001, cap, None).unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        64,
        40960,
        0,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    rkv
}

fn insert(rkv: &mut RadixKvManager, tokens: &[u32]) {
    let mut kv = kv_pool();
    let pages = tokens.len().div_ceil(PAGE_TOKENS);
    let page_tbl: Vec<i32> = (0..pages).map(|i| i as i32).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        tokens,
        &page_tbl[..pages.min(64)],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
}

fn kv_pool_for(rkv: &RadixKvManager) -> crate::engine::PagedKvPool {
    let mut kv = kv_pool();
    kv.free_pages.retain(|&p| {
        let idx = p as usize;
        idx < rkv.active_refs.len() && rkv.active_refs[idx] == 0 && rkv.block_refs[idx] == 0
    });
    kv
}

fn restore_tokens(rkv: &mut RadixKvManager, tokens: &[u32]) -> usize {
    let mut kv = kv_pool_for(rkv);
    let out = rkv
        .match_and_restore(&mut kv, None, tokens, 0, 0, std::ptr::null_mut())
        .unwrap();
    let matched = out.matched_tokens;
    rkv.release_pages(&mut kv, &out.page_tbl);
    matched
}

/// CPU-only synthetic drafter: only `cfg` is read in test capture
/// (`dflash_geom`); every weight/ring buffer stays unbound.
fn synthetic_drafter() -> crate::dflash::DFlash2Drafter {
    use crate::config::DraftConfig;
    use crate::dflash::{DraftWeightMat, LmHeadScreen};
    use crate::weights::{Q4TcMatrix, WeightMat};
    use std::collections::HashMap;
    use std::sync::Mutex;
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let pinned = || crate::cuda::PinnedBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let dummy_weight = || {
        DraftWeightMat::Uniform(WeightMat::Legacy(Q4TcMatrix {
            rows: 0,
            cols: 0,
            slabs: 0,
            groups_per_slab: 0,
            w: dev(),
            s: dev(),
            z: dev(),
        }))
    };
    crate::dflash::DFlash2Drafter {
        cfg: DraftConfig {
            n_layer: 1,
            n_embd: 6656,
            n_ff: 0,
            n_head: 1,
            n_head_kv: 1,
            head_dim: 128,
            n_vocab: 202048,
            rms_eps: 1e-5,
            rope_freq_base: 10000.0,
            swa_window: 2112,
            block_size: 128,
            conv_kernel_size: 1,
            conv_group_size: 1,
            selector_rank: 256,
            selector_top_k: 16,
            target_layers: Vec::new(),
            mask_token_id: 0,
        },
        xs32_buf: None,
        fc: dummy_weight(),
        enc_output_norm: dev(),
        enc_output_norm_f16: dev(),
        kv_ctx_all5: dummy_weight(),
        k_norms_all5: dev(),
        layers: Vec::new(),
        output_norm: dev(),
        selector_hidden: dev(),
        selector_prev_dev: dev(),
        selector_next_dev: dev(),
        max_slots: 1,
        ring_k: dev(),
        ring_v: dev(),
        max_m: 1,
        tokens_dev: dev(),
        pos_dev: dev(),
        slot_dev: dev(),
        ctx_len_dev: dev(),
        ctx_beg_dev: dev(),
        path_dev: dev(),
        hidden: dev(),
        norm_buf: dev(),
        dyn_buf: dev(),
        qkv_buf: dev(),
        attn_part_o: dev(),
        attn_part_l: dev(),
        attn_out: dev(),
        proj_out: dev(),
        ffn_gu: dev(),
        gate_buf: dev(),
        lattice_scores_dev: dev(),
        ids_host: Mutex::new(pinned()),
        scores_host: Mutex::new(pinned()),
        hd_cap_dev: dev(),
        hd_cap_host: Mutex::new(pinned()),
        hd_stage_dev: dev(),
        hd_stage_host: Mutex::new(pinned()),
        hd_parts_m: dev(),
        hd_parts_l: dev(),
        hd_final_m: dev(),
        hd_final_l: dev(),
        hd_scores_dev: dev(),
        act_xq: dev(),
        act_ratios: dev(),
        act_scales: dev(),
        act_sums: dev(),
        lm_screen: Mutex::new(None::<LmHeadScreen>),
        draft_graphs: Mutex::new(HashMap::new()),
    }
}

fn insert_with_drafter(rkv: &mut RadixKvManager, df: &crate::dflash::DFlash2Drafter, tokens: &[u32]) {
    let mut kv = kv_pool();
    let pages = tokens.len().div_ceil(PAGE_TOKENS);
    let page_tbl: Vec<i32> = (0..pages).map(|i| i as i32).collect();
    rkv.insert_prefix(
        &mut kv,
        Some(df),
        tokens,
        &page_tbl[..pages.min(64)],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
}

fn restore_with_drafter(
    rkv: &mut RadixKvManager,
    df: &crate::dflash::DFlash2Drafter,
    tokens: &[u32],
) -> (usize, bool) {
    let mut kv = kv_pool_for(rkv);
    let out = rkv
        .match_and_restore(&mut kv, Some(df), tokens, 0, 0, std::ptr::null_mut())
        .unwrap();
    let result = (out.matched_tokens, out.df_restored);
    rkv.release_pages(&mut kv, &out.page_tbl);
    result
}

fn first_tail_range(rkv: &RadixKvManager, snap: &SnapRecord, kind: RecordKind) -> u32 {
    snap.tail_deps
        .iter()
        .filter_map(|t| rkv.core().tail(*t).filter(|r| r.kind == kind).map(|r| r.range_start))
        .min()
        .expect("tail kind present")
}

#[test]
fn l1_shared_long_prefix_reuses_full_page_checkpoints_and_survives_restart() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let base: Vec<u32> = (1..=1000).collect(); // aligned 992 -> full anchor 896
    {
        let mut rkv = new_rkv(dir.path(), cap);
        insert(&mut rkv, &base);
        assert!(
            restore_tokens(&mut rkv, &base) >= 896,
            "exact long prompt must reuse full-page snapshot, not 128"
        );
        let mut shared_tail = base[..896].to_vec();
        shared_tail.extend(10_001..10_105);
        assert!(
            restore_tokens(&mut rkv, &shared_tail) >= 896,
            "shared 896-token prefix must hit warm checkpoint"
        );
        for v in 0..4u32 {
            let mut variant = base[..640].to_vec();
            variant.extend(20_000 + v * 100..20_000 + v * 100 + 300);
            insert(&mut rkv, &variant);
        }
        assert!(
            restore_tokens(&mut rkv, &base) >= 896,
            "recent/deep checkpoint evicted by root-lineage variants"
        );
        let partial: Vec<u32> = (30_000..30_530).collect();
        insert(&mut rkv, &partial);
        assert_eq!(restore_tokens(&mut rkv, &partial), 512);
        let mut partial_ext = partial[..512].to_vec();
        partial_ext.extend(31_000..31_100);
        assert_eq!(restore_tokens(&mut rkv, &partial_ext), 512);
    }
    let mut rkv2 = new_rkv(dir.path(), cap);
    assert!(
        restore_tokens(&mut rkv2, &base) >= 896,
        "warm shared prefix lost across restart"
    );
    let mut shared_tail = base[..896].to_vec();
    shared_tail.extend(10_001..10_105);
    assert!(restore_tokens(&mut rkv2, &shared_tail) >= 896);
    rkv2.core().check_invariants().unwrap();
}

#[test]
fn l2_cap_full_evicts_old_retained_snapshots_instead_of_wedging() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 50u64;
    let mut c = open(dir.path(), cap);
    let mut tenant_keys = Vec::new();
    for t in 0..4u64 {
        let p = BlockKey(0x6000 + t as u128);
        c.put_page(p, None, 0, &format!("T{t}")).unwrap();
        c.pin_page(p);
        assert!(c.spill_page(p, 4));
        c.unpin_page(p);
        let snap = BlockKey(0x6100 + t as u128);
        let (st, err) = c.put_snap(snap, p, 0, &format!("T{t}"), 8, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        tenant_keys.push((p, snap));
    }
    assert_eq!(c.used_bytes(), 48, "4 retained snapshots should fill near cap");
    let p_new = BlockKey(0x6200);
    c.put_page(p_new, None, 0, "Tnew").unwrap();
    c.pin_page(p_new);
    assert!(c.spill_page(p_new, 4), "new page write wedged at cap");
    c.unpin_page(p_new);
    let snap_new = BlockKey(0x6201);
    let (st, err) = c.put_snap(snap_new, p_new, 0, "Tnew", 8, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "new snapshot admission wedged: {err:?}");
    assert!(c.used_bytes() <= cap, "used {} > cap {cap}", c.used_bytes());
    assert!(c.snapped(snap_new).is_some());
    let evicted = tenant_keys.iter().filter(|(_, s)| c.snapped(*s).is_none()).count();
    assert!(evicted >= 1, "no retained snapshot evicted under cap pressure");
    let m = c.metrics();
    assert!(
        m.evictions_by_reason_kind
            .iter()
            .any(|(r, k, n)| *r == DropReason::EvictedCap && *k == RecordKind::Snap && *n >= 1),
        "cap eviction not attributed to snap kind: {:?}",
        m.evictions_by_reason_kind
    );
    assert!(
        !m.rejects_by_reason_kind
            .iter()
            .any(|(r, _, _)| r == "cap_full_no_safe_victim"),
        "live cap-full rejection logged despite evictable snapshots: {:?}",
        m.rejects_by_reason_kind
    );
    let rep = c.restore(&[p_new]);
    assert_eq!(rep.selected, Some(snap_new), "{rep:?}");
    assert_eq!(rep.final_reason, "ok");
    c.check_invariants().unwrap();
}

#[test]
fn issue33_restore_subphase_fields_bulk_reserve_and_peak_pending_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let base: Vec<u32> = (1..=1000).collect();
    {
        let mut rkv = new_rkv(dir.path(), cap);
        insert(&mut rkv, &base);
    }
    // Restart so the selected snapshot closure restores from durable disk.
    let mut rkv = new_rkv(dir.path(), cap);
    let dummy = BlockKey(0xEEEE_0001);
    rkv.core_mut().put_page(dummy, None, 0, "pending").unwrap();
    let outcome = rkv.core_mut().reserve_write(RecordKey::page(dummy), 64).unwrap();
    let gen = match outcome {
        ReserveOutcome::Reserved { generation } => generation,
        other => panic!("expected writing reservation: {other:?}"),
    };
    assert_eq!(rkv.core().pending_jobs_snapshot(), 1);
    let mut kv = kv_pool();
    let free_before = kv.free_pages.len() as u32;
    let out = rkv
        .match_and_restore(&mut kv, None, &base, 0, 0, std::ptr::null_mut())
        .unwrap();
    let r = &out.report;
    assert_eq!(r.tier, "disk", "{r:?}");
    assert!(r.bulk_reserve_ok, "bulk destination reservation should succeed: {r:?}");
    assert_eq!(r.bulk_reserved_pages, r.destination_pages_requested);
    assert_eq!(r.lazy_alloc_pages, 0);
    assert_eq!(r.free_pages_before, free_before);
    assert_eq!(r.free_pages_after, free_before.saturating_sub(r.bulk_reserved_pages));
    assert_eq!(r.destination_pages_requested, r.pages_attempted);
    assert!(r.free_pages_after < r.free_pages_before);
    assert!(r.scan_ms >= 0.0 && r.snap_resolve_ms >= 0.0 && r.alloc_ms >= 0.0);
    assert!(r.bulk_reserve_ms >= 0.0 && r.disk_ms >= 0.0 && r.h2d_ms >= 0.0);
    assert!(r.peak_pending_jobs >= 1, "peak pending jobs not sampled: {r:?}");
    assert!(r.peak_pending_bytes >= 64, "peak pending bytes not sampled: {r:?}");
    assert_eq!(r.first_failed_page_planned_tier, "none");
    assert_eq!(r.first_failed_page_current_tier, "none");
    rkv.core_mut().complete_write(RecordKey::page(dummy), gen, false).unwrap();
    assert_eq!(rkv.core().pending_jobs_snapshot(), 0);
}

#[test]
fn swa_wrap_full_page_snapshot_falls_back_to_safe_partial_anchor_and_wrap_parity() {
    let cap = 64 * 1024 * 1024;
    // 2160 tokens -> would-be full-page anchor token_end=2048, but capture
    // happens after the 33-page SWA ring wrapped and overwrote page 0, so the
    // full-page anchor would clamp. v0.4.0 falls back to the last partial-page
    // anchor at 2160, whose wrapped SWA closure (pages 1..33) is complete.
    let dir = tempfile::tempdir().unwrap();
    let tokens: Vec<u32> = (1..=2160).collect();
    {
        let mut rkv = new_rkv(dir.path(), cap);
        insert(&mut rkv, &tokens);
        let snaps: Vec<u32> = rkv.core().snaps.values().map(|s| s.token_end as u32).collect();
        assert!(
            !snaps.contains(&2048),
            "no 2048 snap may survive a clamping capture: {snaps:?}"
        );
        assert_eq!(snaps, vec![2160], "2160 partial-page fallback snapshot expected");
        let mut kv = kv_pool_for(&rkv);
        let out = rkv
            .match_and_restore(&mut kv, None, &tokens, 0, 0, std::ptr::null_mut())
            .unwrap();
        assert_eq!(out.report.reason, "ok", "{:?}", out.report);
        assert_eq!(out.matched_tokens, 2160, "partial fallback must restore");
        rkv.release_pages(&mut kv, &out.page_tbl);
        rkv.core().check_invariants().unwrap();
    }
    {
        let mut rkv2 = new_rkv(dir.path(), cap);
        assert_eq!(restore_tokens(&mut rkv2, &tokens), 2160);
        rkv2.core().check_invariants().unwrap();
    }
    // 2176 tokens aligns exactly with the wrapped reachable window (pages
    // 1..34); the full-page snapshot closure is complete and restores with
    // exact synthetic payload parity for every captured SWA page.
    let dir2 = tempfile::tempdir().unwrap();
    let tokens2: Vec<u32> = (1..=2177).collect();
    let mut rkv = new_rkv(dir2.path(), cap);
    insert(&mut rkv, &tokens2);
    let snap = rkv
        .core()
        .snaps
        .values()
        .max_by_key(|s| (s.token_end, s.touch))
        .expect("wrap snapshot")
        .clone();
    assert_eq!(snap.token_end, 2176);
    let chain = rkv.core().chain_of(snap.anchor_page).expect("chain");
    let mut pages: Vec<u32> = snap
        .tail_deps
        .iter()
        .filter_map(|t| rkv.core().tail(*t).map(|r| r.range_start))
        .collect();
    pages.sort();
    assert_eq!(pages, (1..34).collect::<Vec<u32>>(), "wrapped SWA window coverage");
    for t in &snap.tail_deps {
        let rec = rkv.core().tail(*t).expect("tail").clone();
        assert_eq!(rec.kind, RecordKind::SwaTail);
        let payload = rkv
            .core()
            .read_record_payload(RecordKey::new(rec.kind, *t))
            .expect("tail payload");
        let expected_key = BlockKey(
            ((chain[(rec.range_start as usize * 64) / PAGE_TOKENS].0 as u32) as u128) << 32
                | rec.range_start as u128
                | 1,
        );
        let expected = super::super::super::adapter_capture::synthetic_payload(expected_key, 8);
        assert_eq!(payload, expected, "wrapped SWA tail page {} parity", rec.range_start);
    }
    let mut kv = kv_pool_for(&rkv);
    let out = rkv
        .match_and_restore(&mut kv, None, &tokens2, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.matched_tokens, 2176, "{:?}", out.report);
    rkv.release_pages(&mut kv, &out.page_tbl);
    rkv.core().check_invariants().unwrap();
    drop(rkv);
    let mut rkv2 = new_rkv(dir2.path(), cap);
    assert_eq!(restore_tokens(&mut rkv2, &tokens2), 2176);
    rkv2.core().check_invariants().unwrap();
}

#[test]
fn issue33_first_failed_page_correlates_tier_and_eviction_id() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let base: Vec<u32> = (1..=1000).collect();
    let mut rkv = new_rkv(dir.path(), cap);
    insert(&mut rkv, &base);
    let snap = rkv
        .core()
        .snaps
        .values()
        .next()
        .expect("snapshot")
        .key;
    assert!(rkv
        .core_mut()
        .evict_asset(RecordKey::snap(snap), DropReason::EvictedCap)
        .unwrap());
    let mut kv = kv_pool();
    let out = rkv
        .match_and_restore(&mut kv, None, &base, 0, 0, std::ptr::null_mut())
        .unwrap();
    let r = &out.report;
    assert_eq!(out.matched_tokens, 0);
    assert_ne!(r.reason, "ok");
    assert_eq!(r.first_failed_page_idx, Some(6), "{r:?}");
    assert_eq!(r.first_failed_page_planned_tier, "snapshot_manifest", "{r:?}");
    assert_eq!(r.first_failed_page_current_tier, "missing", "{r:?}");
    assert_eq!(r.first_failed_page_eviction_id, r.eviction_id, "{r:?}");
    assert!(r.first_failed_page_eviction_id.is_some(), "{r:?}");
}

#[test]
fn cached_gpu_pages_never_alias_free_pages_across_turns() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let mut rkv = new_rkv(dir.path(), cap);
    let mut kv = kv_pool();
    let turn1: Vec<u32> = (1..=640).collect(); // 5 full 128-token pages
    let p_tbl = rkv.alloc_pages(&mut kv, 5).unwrap();
    rkv.insert_prefix(&mut kv, None, &turn1, &p_tbl, 0, 0, None, std::ptr::null_mut())
        .unwrap();
    // Releasing Turn 1's active references must NOT return cached radix pages
    // to kv.free_pages while block_refs > 0.
    rkv.release_pages(&mut kv, &p_tbl);
    for &p in &p_tbl {
        assert_eq!(rkv.active_refs[p as usize], 0);
        assert_eq!(rkv.block_refs[p as usize], 1, "cached page {p} block_ref mismatch");
        assert!(!kv.free_pages.contains(&p), "cached page {p} leaked into free_pages");
    }
    // Turn 2 restores Turn 1's pages and allocates new tail pages; the sets
    // must be completely disjoint (no page aliasing / silent KV overwrite).
    let turn2: Vec<u32> = (1..=896).collect();
    let out = rkv
        .match_and_restore(&mut kv, None, &turn2, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.matched_tokens, 640);
    let extra = rkv.alloc_pages(&mut kv, 3).unwrap();
    for &ep in &extra {
        assert!(!out.page_tbl.contains(&ep), "new tail page {ep} aliased cached prefix page");
    }
    rkv.release_pages(&mut kv, &extra);
    rkv.release_pages(&mut kv, &out.page_tbl);
}

#[test]
fn post_wrap_clamp_overshoot_skips_then_exact_snap_hits_full_prefix() {
    use super::super::window::{
        capture_clamps_required, canonical_tail_range, DRAFT_SPEC, SWA_SPEC,
    };
    // Post-wrap geometry: both rings have wrapped, and the 16-token
    // overshoot past each 128-aligned snap shifts the ring safe-start by
    // one page for SWA and for Draft.
    assert!(capture_clamps_required(3712, 3760, true, true));
    assert!(capture_clamps_required(5760, 5808, true, true));
    assert_eq!(canonical_tail_range(SWA_SPEC, 3712, 3712), 25..58);
    assert_eq!(canonical_tail_range(SWA_SPEC, 3712, 3760), 26..58);
    assert_eq!(canonical_tail_range(DRAFT_SPEC, 3712, 3712), 9..29);
    assert_eq!(canonical_tail_range(DRAFT_SPEC, 3712, 3760), 10..29);
    assert_eq!(canonical_tail_range(SWA_SPEC, 5760, 5760), 57..90);
    assert_eq!(canonical_tail_range(SWA_SPEC, 5760, 5808), 58..90);
    assert_eq!(canonical_tail_range(DRAFT_SPEC, 5760, 5760), 25..45);
    assert_eq!(canonical_tail_range(DRAFT_SPEC, 5760, 5808), 26..45);

    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let df = synthetic_drafter();
    let overshoot: Vec<u32> = (1..=3760).collect();
    let exact: Vec<u32> = overshoot[..3712].to_vec();
    {
        let mut rkv = new_rkv(dir.path(), cap);
        insert_with_drafter(&mut rkv, &df, &overshoot);
        assert!(
            !rkv.core().snaps.values().any(|s| s.token_end == 3712),
            "aligned 3760 > snap 3712 clamps both rings: no 3712 snap may publish"
        );
        assert!(
            rkv.core().snaps.values().any(|s| s.token_end == 3760),
            "clamped 3712 full anchor falls back to safe 3760 partial anchor"
        );
        assert_eq!(restore_with_drafter(&mut rkv, &df, &overshoot), (3760, true));
        insert_with_drafter(&mut rkv, &df, &exact);
        let snap = rkv
            .core()
            .snaps
            .values()
            .find(|s| s.token_end == 3712)
            .expect("exact 3712 snap admitted")
            .clone();
        assert_eq!(snap.closure_mask, 1 | 2, "derived SWA|Draft mask");
        assert_eq!(first_tail_range(&rkv, &snap, RecordKind::SwaTail), 25);
        assert_eq!(first_tail_range(&rkv, &snap, RecordKind::DraftTail), 9);
        let chain = rkv.core().chain_of(snap.anchor_page).expect("chain");
        let derived = rkv
            .core()
            .derive_expected_closure_at(snap.anchor_page, 3712, &chain, snap.closure_mask, 3712)
            .expect("derived closure at snap horizon");
        let mut derived_keys: Vec<BlockKey> = derived.iter().map(|e| e.key).collect();
        let mut deps = snap.tail_deps;
        derived_keys.sort();
        deps.sort();
        assert_eq!(derived_keys, deps, "admitted deps == derived closure");
        let warm = restore_with_drafter(&mut rkv, &df, &exact);
        assert_eq!(
            warm,
            (3712, true),
            "warm restore must hit full prefix with draft tails, not 128"
        );
        let mut shared = exact.clone();
        shared.extend(50_001..50_105);
        assert_eq!(restore_with_drafter(&mut rkv, &df, &shared).0, 3712);
        rkv.core().check_invariants().unwrap();
    }
    // Second wrap point, then reload: the overshoot again publishes no
    // 5760 snap; the exact insert admits the unclamped closure and both
    // full prefixes survive a restart.
    let overshoot2: Vec<u32> = (100_001..=105_808).collect();
    assert_eq!(overshoot2.len(), 5808);
    let exact2: Vec<u32> = overshoot2[..5760].to_vec();
    {
        let mut rkv = new_rkv(dir.path(), cap);
        insert_with_drafter(&mut rkv, &df, &overshoot2);
        assert!(
            !rkv.core().snaps.values().any(|s| s.token_end == 5760),
            "aligned 5808 > snap 5760 clamps both rings: no 5760 snap"
        );
        assert!(
            rkv.core().snaps.values().any(|s| s.token_end == 5808),
            "clamped 5760 full anchor falls back to safe 5808 partial anchor"
        );
        insert_with_drafter(&mut rkv, &df, &exact2);
        let snap = rkv
            .core()
            .snaps
            .values()
            .find(|s| s.token_end == 5760)
            .expect("exact 5760 snap admitted")
            .clone();
        assert_eq!(snap.closure_mask, 1 | 2);
        assert_eq!(first_tail_range(&rkv, &snap, RecordKind::SwaTail), 57);
        assert_eq!(first_tail_range(&rkv, &snap, RecordKind::DraftTail), 25);
        assert_eq!(restore_with_drafter(&mut rkv, &df, &exact2), (5760, true));
        rkv.core().check_invariants().unwrap();
    }
    let mut rkv = new_rkv(dir.path(), cap);
    assert_eq!(restore_with_drafter(&mut rkv, &df, &exact), (3712, true));
    assert_eq!(restore_with_drafter(&mut rkv, &df, &exact2), (5760, true));
    let mut shared2 = exact2.clone();
    shared2.extend(200_001..200_105);
    assert_eq!(restore_with_drafter(&mut rkv, &df, &shared2).0, 5760);
    rkv.core().check_invariants().unwrap();
}

#[test]
fn rejected_memory_only_snapshot_retries_to_durable_on_reinsert() {
    // A rejected snapshot retained in memory (loc.disk=None) must not shadow
    // a later identical insert once admission can succeed.
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let tokens: Vec<u32> = (1..=640).collect();
    let mut rkv = new_rkv(dir.path(), cap);
    insert(&mut rkv, &tokens);
    let snap_key = rkv
        .core()
        .snaps
        .values()
        .next()
        .expect("initial snap")
        .key;
    {
        let m = rkv.core_mut();
        let s = m.snaps.get_mut(&snap_key).expect("snap");
        s.loc.disk = None;
        s.tail_deps.clear();
        s.closure_mask = 0;
        m.snap_closure_expected.remove(&snap_key);
    }
    insert(&mut rkv, &tokens);
    let snap = rkv.core().snaps.get(&snap_key).expect("snap after retry");
    assert!(
        snap.loc.has_durable_disk(),
        "reinsert must republish memory-only rejected snapshot: {snap:?}"
    );
    assert!(rkv.core().snap_closure_expected.contains_key(&snap_key));
    assert_eq!(restore_tokens(&mut rkv, &tokens), 640);
    rkv.core().check_invariants().unwrap();
}

#[test]
fn tick_end_plus_16_overshoot_admits_when_no_ring_boundary_crossed() {
    // §3(c): aligned_len = snap_tick_end + 16 admits when the overshoot
    // crosses neither the SWA nor the draft ring safe-start boundary
    // (2048/2064 are below both ring capacities, so ring_start stays 0).
    use super::super::window::capture_clamps_required;
    assert!(!capture_clamps_required(2048, 2064, true, true));
    let dir = tempfile::tempdir().unwrap();
    let cap = 64 * 1024 * 1024;
    let df = synthetic_drafter();
    let tokens: Vec<u32> = (1..=2064).collect();
    let mut rkv = new_rkv(dir.path(), cap);
    insert_with_drafter(&mut rkv, &df, &tokens);
    assert!(
        rkv.core().snaps.values().any(|s| s.token_end == 2048),
        "aligned 2064 = snap 2048 + 16 with no clamp must publish the 2048 snap"
    );
    assert_eq!(restore_with_drafter(&mut rkv, &df, &tokens), (2048, true));
    rkv.core().check_invariants().unwrap();
}
