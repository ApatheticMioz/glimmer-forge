//! Fourth hostile CPU-only attack pass: ring coverage, closure/manifest
//! tampering, recovery cross-field validation, immutable durable tails,
//! shared-tail eviction/leases, cap boundaries, lock/publish/fatal edges.

use super::kvcore::components::{ComponentKind, WindowRule};
use super::kvcore::files::{blob_path, crc32, FileOps, FsOps};
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::publish::PutStatus;
use super::kvcore::records::*;
use super::kvcore::tail::TailRule;
use super::{RadixKvManager, SnapTier};
use std::path::Path;
use std::sync::Arc;

fn ns() -> NamespaceKey {
    let mut n = NamespaceKey::new(0x1234_5678_9abc_def0_u128, 1, 0, 1);
    n.page_tokens = PAGE_TOKENS as u16;
    n
}

fn open(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, ns(), CoreConfig::new(cap)).unwrap()
}

fn adapter_disk_kv() -> crate::engine::PagedKvPool {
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

fn chain(c: &mut CacheStateMachine, n: usize, lineage: &str) -> Vec<BlockKey> {
    let mut keys = Vec::new();
    let mut parent = None;
    for i in 0..n {
        let h = BlockKey(0x1000 + i as u128 + ((lineage.as_bytes()[0] as u128) << 24));
        c.put_page(h, parent, i as u32, lineage).unwrap();
        keys.push(h);
        parent = Some(h);
    }
    keys
}

fn add_tail(
    c: &mut CacheStateMachine,
    anchor: BlockKey,
    rs: u32,
    re: u32,
    te: usize,
    payload: &[u8],
    spill: bool,
) -> BlockKey {
    let t = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            anchor,
            rs,
            re,
            te,
            Arc::from(payload),
        )
        .unwrap();
    if spill {
        assert!(c.spill_tail_block(t, payload.len() as u64), "spill tail {t:?}");
    }
    t
}

#[test]
fn attack_tail_rule_ring_boundaries_distinct_and_physical() {
    use super::tail_blocks::{
        draft_reachable_range, swa_reachable_range, SWA_RING_PAGES, SWA_PAGE_TOKENS,
    };
    use crate::dflash::DF_RING_CAP;
    use crate::engine::KV_GLOBAL_PAGE;
    let swa_ring = SWA_RING_PAGES * SWA_PAGE_TOKENS;
    let mut ends = vec![0usize, 1, 63, 64, 2048, 2111, 2112, 2113, 2175, 2176, 2177];
    for mult in [2usize, 3, 7, 33, 100] {
        ends.push(mult * swa_ring - 1);
        ends.push(mult * swa_ring);
        ends.push(mult * swa_ring + 1);
        ends.push(mult * swa_ring + 63);
        ends.push(mult * swa_ring + 64);
    }
    for &te in &ends {
        if te == 0 {
            continue;
        }
        let r = swa_reachable_range(te);
        assert!(r.len() <= SWA_RING_PAGES, "SWA te={te} range {r:?} > ring");
        assert!(r.end <= te.div_ceil(SWA_PAGE_TOKENS), "SWA te={te} range {r:?} future page");
        let ring_start = te.saturating_sub(swa_ring);
        let mut slots = std::collections::BTreeSet::new();
        for p in r.clone() {
            assert!(
                p * SWA_PAGE_TOKENS >= ring_start,
                "SWA te={te} page {p} starts {} before physical ring start {ring_start}",
                p * SWA_PAGE_TOKENS
            );
            assert!(slots.insert(p % SWA_RING_PAGES), "SWA te={te} duplicate ring slot for page {p}");
        }
        assert_eq!(r.len(), slots.len());
    }
    let mut dends = vec![0usize, 1, 127, 128, 2591, 2592, 2593, 2608, 2623, 2624, 2688, 2719, 2720, 2721];
    for mult in [2usize, 3, 5, 17] {
        dends.push(mult * DF_RING_CAP - 1);
        dends.push(mult * DF_RING_CAP);
        dends.push(mult * DF_RING_CAP + 1);
        dends.push(mult * DF_RING_CAP + 127);
    }
    for &te in &dends {
        if te == 0 {
            continue;
        }
        let r = draft_reachable_range(te);
        assert!(r.end <= te.div_ceil(KV_GLOBAL_PAGE), "DF te={te} range {r:?} future page");
        let ring_start = te.saturating_sub(DF_RING_CAP);
        for p in r.clone() {
            assert!(
                p * KV_GLOBAL_PAGE >= ring_start,
                "DF te={te} page {p} starts {} before physical ring start {ring_start}",
                p * KV_GLOBAL_PAGE
            );
        }
        // Distinct token ranges in the ring (no page may alias another after wrap).
        let mut occupied = std::collections::BTreeSet::new();
        for p in r {
            let start = p * KV_GLOBAL_PAGE;
            let end = (start + KV_GLOBAL_PAGE).min(te);
            for tok in start..end {
                assert!(
                    occupied.insert(tok % DF_RING_CAP),
                    "DF te={te} page {p} aliases ring token {}",
                    tok % DF_RING_CAP
                );
            }
        }
    }
}

fn snapshot_fixture(
    c: &mut CacheStateMachine,
) -> (Vec<BlockKey>, BlockKey, Vec<BlockKey>) {
    let keys = chain(c, 20, "L");
    let rule = TailRule::Swa(WindowRule::new(2112, 64));
    let tails = c
        .insert_window_tail_blocks(ComponentKind::Swa, keys[19], 2560, rule, 4)
        .unwrap();
    assert_eq!(tails.len(), 33);
    for t in &tails {
        assert!(c.spill_tail_block(*t, 4));
    }
    let snap_key = BlockKey(0x4444);
    let (st, err) = c.put_snap_with_tails(
        snap_key,
        keys[19],
        19,
        "L",
        8,
        SnapTier::Reply,
        tails.clone(),
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    (keys, snap_key, tails)
}

#[test]
fn attack_snapshot_closure_manifest_and_deps_both_deleted_must_reject() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, snap_key, _tails) = {
        let mut c = open(dir.path(), 200_000);
        snapshot_fixture(&mut c)
    };
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "DELETE FROM snap_tail_deps WHERE snap = ?1",
            rusqlite::params![snap_key.to_bytes().as_slice()],
        )
        .unwrap();
        conn.execute(
            "DELETE FROM snap_tail_manifest WHERE snap = ?1",
            rusqlite::params![snap_key.to_bytes().as_slice()],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 200_000);
    c2.check_invariants().unwrap();
    let rep = c2.restore(&keys);
    assert!(
        rep.selected.is_none()
            || rep.final_reason != "ok"
            || rep.tail_blocks_needed >= 16,
        "deleted manifest+deps rows accepted as ok with tail_blocks_needed={} selected={:?} reason={}",
        rep.tail_blocks_needed,
        rep.selected,
        rep.final_reason
    );
}

#[test]
fn attack_snapshot_closure_partial_manifest_tamper_must_not_restore_ok() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, snap_key, tails) = {
        let mut c = open(dir.path(), 200_000);
        snapshot_fixture(&mut c)
    };
    let kept = tails[7];
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "DELETE FROM snap_tail_deps WHERE snap = ?1 AND tail <> ?2",
            rusqlite::params![
                snap_key.to_bytes().as_slice(),
                kept.to_bytes().as_slice()
            ],
        )
        .unwrap();
        conn.execute(
            "UPDATE snap_tail_manifest SET deps = ?2 WHERE snap = ?1",
            rusqlite::params![
                snap_key.to_bytes().as_slice(),
                kept.to_bytes().as_slice()
            ],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 200_000);
    c2.check_invariants().unwrap();
    let rep = c2.restore(&keys);
    assert!(
        rep.selected.is_none()
            || rep.final_reason != "ok"
            || rep.tail_blocks_needed >= 16,
        "1-of-16 coherent SWA tail manifest accepted as ok (tail_blocks_needed={} reason={})",
        rep.tail_blocks_needed,
        rep.final_reason
    );
}

#[test]
fn attack_adapter_partial_swa_closure_tamper_must_not_return_ok() {
    use crate::engine::{ModelBackend, ScratchArena};
    use crate::weights::{Q4RowMatrix, Q4TcMatrix, TargetWeights, WeightMat};
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let pinned = || crate::cuda::PinnedBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let cfg = crate::config::ModelConfig {
        n_layer: 1, n_embd: 1, n_ff: 1, n_head: 1, n_head_kv: 1, head_dim: 1,
        n_vocab: 1, rms_eps: 1e-6, post_norm_eps: 1e-6, rope_freq_base: 10_000.0,
        logit_scale: 1.0, final_logit_softcap: 0.0, swa_window: 1, swa_pattern: vec![false],
        bos_token_id: 0, eos_token_id: 0, eot_token_id: 0, pad_token_id: 0,
        default_temp: 1.0, default_top_p: 1.0, default_top_k: 1,
    };
    let backend = ModelBackend::Q4Tc(TargetWeights {
        cfg,
        tok_embd: Q4RowMatrix { qs: dev(), sm: dev() },
        layers: Vec::new(),
        output_norm: dev(),
        output_norm_f16: dev(),
        output: WeightMat::Legacy(Q4TcMatrix {
            rows: 0, cols: 0, slabs: 0, groups_per_slab: 0, w: dev(), s: dev(), z: dev(),
        }),
    });
    let kv = adapter_disk_kv();
    let scratch = ScratchArena {
        max_batch: 1, max_splits: 1, tokens_dev: dev(), meta_dev: dev(),
        page_tbl_dev: dev(), tokens_dev_b: dev(), meta_dev_b: dev(), page_tbl_dev_b: dev(),
        tokens_pin: pinned(), meta_pin: pinned(), page_tbl_pin: pinned(),
        tokens_pin_b: pinned(), meta_pin_b: pinned(), page_tbl_pin_b: pinned(),
        active_slot: std::sync::atomic::AtomicU8::new(0),
        residual: dev(), qkvg: dev(), q_buf: dev(), attn_out: dev(), proj_out: dev(),
        ffn_gu: dev(), act_xq: dev(), act_ratios: dev(), act_scales: dev(), act_sums: dev(),
        part_o: dev(), part_l: dev(), fa8_scratch: dev(), rope_tab: dev(),
        max_logit_rows: 1, logits_raw: dev(), topk_tmp_ids: dev(), topk_tmp_vals: dev(),
        topk_lse_tmp_max: None, topk_lse_tmp_sum: None, topk_ids: dev(), topk_vals: dev(),
        topk_lse: None, topk_ids_host: pinned(), topk_vals_host: pinned(), topk_lse_host: None,
        taps_buf: dev(), taps_rows: 1, iq_sx32: None, iq_xsum16: None,
        w8a8_w_i8: None, w8a8_w_scale: None, w8a8_x_i8: None, w8a8_x_scale: None,
        w8a8_c_i32: None, w8a8_c_budget: 0,
    };
    let mut eng = crate::engine::GlimmerEngine {
        backend,
        lora: None,
        projection: None,
        kv,
        scratch,
        stream: crate::cuda::Stream { raw: std::ptr::null_mut() },
        graphs: std::collections::HashMap::new(),
        last_topk_lse: Vec::new(),
        last_fwd_m: 0,
        last_fwd_logit_rows: 0,
        last_logits_raw_start: 0,
        last_logits_raw_count: 0,
        pf_slot: 0,
        pf_used: [false, false],
        pf_ev: [None, None],
    };
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0xAAAA_CCCC,
        1_200_000,
        None,
    )
    .unwrap();
    let tokens: Vec<u32> = (1..=512).collect();
    let page_tbl = vec![0, 1, 2, 3];
    let (snap_key, kept) = {
        let mut rkv = RadixKvManager::new_with_tiers(
            64,
            40960,
            0,
            Some((tier.clone(), Vec::new(), Vec::new())),
            std::ptr::null_mut(),
        )
        .unwrap();
        rkv.enable_test_capture();
        rkv.insert_prefix_with_tier(
            &mut eng,
            None,
            &tokens,
            &page_tbl,
            0,
            None,
            None,
            SnapTier::Reply,
        )
        .unwrap();
        let snap = rkv.core().snaps.values().next().expect("snapshot").clone();
        let kept = *snap.tail_deps.first().expect("swa tail dep");
        assert_eq!(snap.tail_deps.len(), 8);
        (snap.key, kept)
    };
    {
        let conn = rusqlite::Connection::open(tier.namespace_dir.join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "DELETE FROM snap_tail_deps WHERE snap = ?1 AND tail <> ?2",
            rusqlite::params![
                snap_key.to_bytes().as_slice(),
                kept.to_bytes().as_slice()
            ],
        )
        .unwrap();
        conn.execute(
            "UPDATE snap_tail_manifest SET deps = ?2 WHERE snap = ?1",
            rusqlite::params![
                snap_key.to_bytes().as_slice(),
                kept.to_bytes().as_slice()
            ],
        )
        .unwrap();
    }
    let mut rkv2 = RadixKvManager::new_with_tiers(
        64,
        40960,
        0,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv2.enable_test_capture();
    let snaps2 = rkv2.core().snaps.len();
    let deps2: Vec<usize> = rkv2.core().snaps.values().map(|s| s.tail_deps.len()).collect();
    assert_eq!(snaps2, 1);
    assert_eq!(deps2, vec![1]);
    let mut kv2 = adapter_disk_kv();
    let mut prompt = tokens.clone();
    prompt.extend(50_001..50_033);
    let out = rkv2
        .match_and_restore(&mut kv2, None, &prompt, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert!(
        out.report.reason != "ok" || out.matched_tokens < tokens.len(),
        "adapter restored partial 1-of-8 SWA closure as ok with matched_tokens={} reason={}",
        out.matched_tokens,
        out.report.reason
    );
}

#[test]
fn attack_snapshot_admission_rejects_incoherent_tail_deps() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let keys = chain(&mut c, 2, "A");
    // Canonical SWA closure at token_end 256: 64-token pages 0..4.
    let a = add_tail(&mut c, keys[0], 0, 1, 64, b"aaaa", true);
    let b = add_tail(&mut c, keys[0], 1, 2, 128, b"bbbb", true);
    let c_tail = add_tail(&mut c, keys[1], 2, 3, 192, b"cccc", true);
    let d_tail = add_tail(&mut c, keys[1], 3, 4, 256, b"dddd", true);
    let dup_snap = BlockKey(0x7001);
    let (st, _) = c.put_snap_with_tails(
        dup_snap, keys[1], 1, "L", 8, SnapTier::Reply, vec![a, a],
    );
    assert_eq!(st, PutStatus::Rejected, "duplicate tail dep accepted");
    assert!(c.snapped(dup_snap).is_none());

    let gap_t = add_tail(&mut c, keys[1], 2, 3, 256, b"gggg", true);
    let (st, _) = c.put_snap_with_tails(
        BlockKey(0x7002), keys[1], 1, "L", 8, SnapTier::Reply, vec![a, gap_t],
    );
    assert_eq!(st, PutStatus::Rejected, "gap tail range accepted");

    let overlap_t = add_tail(&mut c, keys[0], 0, 2, 128, b"oooo", true);
    let (st, _) = c.put_snap_with_tails(
        BlockKey(0x7003), keys[1], 1, "L", 8, SnapTier::Reply, vec![a, overlap_t],
    );
    assert_eq!(st, PutStatus::Rejected, "overlap tail range accepted");

    let other = chain(&mut c, 1, "B")[0];
    let outside_t = add_tail(&mut c, other, 1, 2, 256, b"xxxx", true);
    let (st, _) = c.put_snap_with_tails(
        BlockKey(0x7004), keys[1], 1, "L", 8, SnapTier::Reply, vec![a, outside_t],
    );
    assert_eq!(st, PutStatus::Rejected, "out-of-chain anchor tail accepted");

    let horizon_t = add_tail(&mut c, keys[1], 1, 3, 600, b"hhhh", true);
    let (st, _) = c.put_snap_with_tails(
        BlockKey(0x7005), keys[1], 1, "L", 8, SnapTier::Reply, vec![a, horizon_t],
    );
    assert_eq!(st, PutStatus::Rejected, "horizon-exceeding tail accepted");

    let inv_t = add_tail(&mut c, keys[1], 2, 2, 256, b"iiii", true);
    let (st, _) = c.put_snap_with_tails(
        BlockKey(0x7006), keys[1], 1, "L", 8, SnapTier::Reply, vec![a, inv_t],
    );
    assert_eq!(st, PutStatus::Rejected, "invalid range tail accepted");

    let (st, err) = c.put_snap_with_tails(
        BlockKey(0x7007), keys[1], 1, "L", 8, SnapTier::Reply,
        vec![a, b, c_tail, d_tail],
    );
    assert_eq!(st, PutStatus::Durable, "valid closure rejected: {err:?}");
    c.check_invariants().unwrap();
}

#[test]
fn attack_attach_tails_must_validate_closure_coherence() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let keys = chain(&mut c, 2, "A");
    let a = add_tail(&mut c, keys[0], 0, 1, 64, b"aaaa", true);
    let b = add_tail(&mut c, keys[0], 1, 2, 128, b"bbbb", true);
    let c_tail = add_tail(&mut c, keys[1], 2, 3, 192, b"cccc", true);
    let d_tail = add_tail(&mut c, keys[1], 3, 4, 256, b"dddd", true);
    let snap = BlockKey(0x7100);
    let (st, err) = c.put_snap_with_tails(
        snap, keys[1], 1, "L", 8, SnapTier::Reply, vec![a, b, c_tail, d_tail],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let other = chain(&mut c, 1, "B")[0];
    let bad = add_tail(&mut c, other, 5, 6, 256, b"zzzz", true);
    let attached = c.attach_tails_to_snap(snap, &[bad]);
    let coherent = c
        .snapped(snap)
        .map(|s| {
            // A snapshot closure must not retain a tail whose anchor is outside
            // its chain (or must reject the attach outright).
            let chain = c.chain_of(s.anchor_page).unwrap_or_default();
            s.tail_deps.iter().all(|t| {
                c.tail(*t).is_some_and(|r| chain.contains(&r.anchor_page))
            })
        })
        .unwrap_or(false);
    assert!(
        !attached || coherent,
        "attach_tails_to_snap accepted an out-of-chain tail (attached={attached})"
    );
}

#[test]
fn attack_recovery_rejects_snapshot_token_end_overclaim() {
    let dir = tempfile::tempdir().unwrap();
    let p = BlockKey(0x7200);
    let snap = BlockKey(0x7201);
    {
        let mut c = open(dir.path(), 200_000);
        c.put_page(p, None, 0, "L").unwrap();
        assert!(c.spill_page(p, 8));
        let (st, err) = c.put_snap(snap, p, 0, "L", 8, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "UPDATE records SET token_end = 512 WHERE kind = 1 AND hash = ?1",
            rusqlite::params![snap.to_bytes().as_slice()],
        )
        .unwrap();
    }
    let c2 = open(dir.path(), 200_000);
    let got = c2.snapped(snap).map(|s| s.token_end);
    assert!(
        got.is_none_or(|te| te == 128),
        "recovery accepted snapshot token_end overclaim {got:?} vs anchor token_end 128"
    );
}

#[test]
fn attack_tail_crc_mismatch_recovery_restore_not_ok() {
    let dir = tempfile::tempdir().unwrap();
    let (keys, _snap, tails) = {
        let mut c = open(dir.path(), 200_000);
        let keys = chain(&mut c, 2, "A");
        let a = add_tail(&mut c, keys[0], 0, 1, 64, b"aaaa", true);
        let b = add_tail(&mut c, keys[0], 1, 2, 128, b"bbbb", true);
        let c_tail = add_tail(&mut c, keys[1], 2, 3, 192, b"cccc", true);
        let d_tail = add_tail(&mut c, keys[1], 3, 4, 256, b"dddd", true);
        let snap = BlockKey(0x7300);
        let (st, err) = c.put_snap_with_tails(
            snap, keys[1], 1, "L", 8, SnapTier::Reply, vec![a, b, c_tail, d_tail],
        );
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        (keys, snap, vec![a, b, c_tail, d_tail])
    };
    let bad = tails[0];
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        let crc = crc32(b"aaaa") ^ 1;
        conn.execute(
            "UPDATE records SET crc = ?2 WHERE kind = 2 AND hash = ?1",
            rusqlite::params![bad.to_bytes().as_slice(), crc as i64],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 200_000);
    let rep = c2.restore(&keys);
    assert!(
        rep.selected.is_none() || rep.final_reason != "ok",
        "CRC-mismatched tail payload restored as ok: {rep:?}"
    );
    c2.check_invariants().unwrap();
}

#[test]
fn attack_tail_reinsert_same_length_diff_bytes_no_metadata_mutation() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let p = BlockKey(0x7400);
    c.put_page(p, None, 0, "L").unwrap();
    assert!(c.spill_page(p, 8));
    let t = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            p,
            0,
            1,
            64,
            Arc::from(&b"AAAA"[..]),
        )
        .unwrap();
    assert!(c.spill_tail_block(t, 4));
    // Canonical closure at token_end 128 needs both 64-token SWA pages.
    let u = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            p,
            1,
            2,
            128,
            Arc::from(&b"CCCC"[..]),
        )
        .unwrap();
    assert!(c.spill_tail_block(u, 4));
    let (st, err) = c.put_snap_with_tails(
        BlockKey(0x7401),
        p,
        0,
        "L",
        8,
        SnapTier::Reply,
        vec![t, u],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let t2 = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            p,
            0,
            1,
            256,
            Arc::from(&b"BBBB"[..]),
        )
        .unwrap();
    assert_eq!(t2, t);
    assert!(c.spill_tail_block(t, 4));
    let rec = c.tail(t).unwrap().clone();
    assert_eq!(rec.bytes, 4, "tail bytes mutated on conflicting reinsert");
    assert_eq!(rec.token_end, 64, "tail token_end mutated on conflicting reinsert");
    assert_eq!(rec.loc.disk.map(|d| d.bytes), Some(4));
    let at = c.read_record_payload(RecordKey::new(RecordKind::SwaTail, t)).unwrap();
    assert_eq!(at, b"AAAA", "in-session payload mutated");
    drop(c);
    let c2 = open(dir.path(), 200_000);
    let after = c2
        .read_record_payload(RecordKey::new(RecordKind::SwaTail, t))
        .unwrap();
    assert_eq!(after, b"AAAA", "durable payload changed");
}

#[test]
fn attack_shared_tail_snapshot_eviction_order_and_lease_protection() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let keys = chain(&mut c, 2, "S");
    assert!(c.spill_page(keys[0], 8));
    assert!(c.spill_page(keys[1], 8));
    // Canonical SWA closure at token_end 256: 64-token pages 0..4.
    let t = add_tail(&mut c, keys[0], 0, 1, 64, b"tttt", true);
    let t2 = add_tail(&mut c, keys[0], 1, 2, 128, b"uuuu", true);
    let t3 = add_tail(&mut c, keys[1], 2, 3, 192, b"vvvv", true);
    let t4 = add_tail(&mut c, keys[1], 3, 4, 256, b"wwww", true);
    let snap_a = BlockKey(0x7501);
    let snap_b = BlockKey(0x7502);
    let (st, err) = c.put_snap_with_tails(
        snap_a, keys[1], 1, "L1", 8, SnapTier::Reply, vec![t, t2, t3, t4],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let (st, err) = c.put_snap_with_tails(
        snap_b, keys[1], 1, "L2", 8, SnapTier::Reply, vec![t, t2, t3, t4],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let lease = c.lease_snapshot(snap_b).unwrap().expect("lease B");
    assert!(!c.evict_asset(RecordKey::snap(snap_b), DropReason::Explicit).unwrap());
    assert!(!c.evict_asset(RecordKey::page(keys[0]), DropReason::Explicit).unwrap());
    assert!(!c.evict_asset(RecordKey::new(RecordKind::SwaTail, t), DropReason::Explicit).unwrap());
    // Evict A: shared tail must survive because B still references it.
    assert!(c.evict_asset(RecordKey::snap(snap_a), DropReason::Explicit).unwrap());
    assert!(c.snapped(snap_a).is_none());
    assert!(c.snapped(snap_b).is_some());
    assert!(c.tail(t).is_some(), "shared tail removed while B still references it");
    assert!(c.tail(t).unwrap().loc.has_durable_disk());
    c.check_invariants().unwrap();
    let rep = c.restore(&keys);
    assert_eq!(rep.selected, Some(snap_b), "{rep:?}");
    assert_eq!(rep.final_reason, "ok", "{rep:?}");
    assert!(c.release_lease(lease));
    assert!(c.evict_asset(RecordKey::snap(snap_b), DropReason::Explicit).unwrap());
    assert!(c.snaps.is_empty());
    assert!(c.tails.is_empty(), "orphan tail not GC'd after last snapshot evicted");
    assert_eq!(c.used_bytes(), 0);
    c.check_invariants().unwrap();
}

#[test]
fn attack_cap_boundary_and_lease_eviction_sequence() {
    // Exact cap boundary: page 4 + snap 4 == cap 8 admitted; +1 byte rejected.
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 8);
    let p = BlockKey(0x7600);
    c.put_page(p, None, 0, "L").unwrap();
    c.store_mem_payload(RecordKey::page(p), Arc::from(&b"pppp"[..]));
    assert!(c.spill_page(p, 4));
    assert_eq!(c.used_bytes(), 4);
    let (st, err) = c.put_snap(BlockKey(0x7601), p, 0, "L", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "exact cap snapshot rejected: {err:?}");
    assert_eq!(c.used_bytes(), 8);
    let p2 = BlockKey(0x7602);
    c.put_page(p2, None, 0, "L").unwrap();
    c.store_mem_payload(RecordKey::page(p2), Arc::from(&b"qqqq"[..]));
    assert!(!c.spill_page(p2, 4), "write over exact cap must not report success");
    c.check_invariants().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let mut c2 = open(dir2.path(), 8);
    let q = BlockKey(0x7610);
    c2.put_page(q, None, 0, "L").unwrap();
    c2.store_mem_payload(RecordKey::page(q), Arc::from(&b"pppp"[..]));
    assert!(c2.spill_page(q, 4));
    let (st, _) = c2.put_snap(BlockKey(0x7611), q, 0, "L", 5, SnapTier::Reply);
    assert_eq!(st, PutStatus::Rejected, "cap+1 snapshot accepted");

    // Lease protection then release under shrink boundary.
    let dir3 = tempfile::tempdir().unwrap();
    let mut c3 = open(dir3.path(), 100);
    let pa = BlockKey(0x7620);
    let pb = BlockKey(0x7621);
    c3.put_page(pa, None, 0, "A").unwrap();
    c3.put_page(pb, Some(pa), 1, "A").unwrap();
    c3.store_mem_payload(RecordKey::page(pa), Arc::from(&b"aaaa"[..]));
    c3.store_mem_payload(RecordKey::page(pb), Arc::from(&b"bbbb"[..]));
    let snap_a = BlockKey(0x7622);
    let snap_b = BlockKey(0x7623);
    let (st, err) = c3.put_snap(snap_a, pa, 0, "L1", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let (st, err) = c3.put_snap(snap_b, pb, 1, "L2", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    c3.cfg.cap_bytes = 12;
    let lease = c3.lease_snapshot(snap_a).unwrap().expect("lease A");
    let pc = BlockKey(0x7624);
    c3.put_page(pc, None, 0, "C").unwrap();
    c3.store_mem_payload(RecordKey::page(pc), Arc::from(&b"cccc"[..]));
    assert!(c3.spill_page(pc, 4), "write should evict unprotected B while A leased");
    assert!(c3.snapped(snap_a).is_some(), "leased snapshot A evicted");
    assert!(c3.snapped(snap_b).is_none(), "unprotected snapshot B not evicted");
    assert!(c3.release_lease(lease));
    c3.cfg.cap_bytes = 4;
    let pd = BlockKey(0x7625);
    c3.put_page(pd, None, 0, "D").unwrap();
    c3.store_mem_payload(RecordKey::page(pd), Arc::from(&b"dddd"[..]));
    assert!(c3.spill_page(pd, 4), "post-release write should evict A closure");
    assert!(c3.snapped(snap_a).is_none(), "A not evicted after lease release");
    c3.cfg.cap_bytes = 8;
    let (st, err) = c3.put_snap(BlockKey(0x7626), pd, 0, "L4", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    c3.check_invariants().unwrap();
}

#[test]
fn attack_fsops_publish_content_check_and_concurrent() {
    let dir = tempfile::tempdir().unwrap();
    let key = BlockKey(0x7700);
    let path = blob_path(dir.path(), RecordKind::Page, key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"XXXX").unwrap();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_WRITE: u32 = 0x2;
        let hold = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&path)
            .unwrap();
        let res = FsOps.publish(&path, b"YYYY");
        assert!(res.is_err(), "different same-length content adopted as success");
        assert_eq!(std::fs::read(&path).unwrap(), b"XXXX");
        // Same content may be adopted when rename cannot replace.
        let same = FsOps.publish(&path, b"XXXX");
        assert!(same.is_ok(), "identical existing content should adopt: {same:?}");
        drop(hold);
        FsOps.publish(&path, b"YYYY").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"YYYY");
    }
    // Concurrent same-payload publishes all succeed with no temp leftovers.
    let p2 = blob_path(dir.path(), RecordKind::Page, BlockKey(0x7701));
    let mut threads = Vec::new();
    for _ in 0..4 {
        let p = p2.clone();
        threads.push(std::thread::spawn(move || FsOps.publish(&p, b"payload-1234")));
    }
    for t in threads {
        t.join().unwrap().unwrap();
    }
    assert_eq!(std::fs::read(&p2).unwrap(), b"payload-1234");
    let parent = p2.parent().unwrap();
    for e in std::fs::read_dir(parent).unwrap() {
        let name = e.unwrap().file_name().to_string_lossy().to_string();
        assert!(!name.contains(".tmp"), "leftover temp {name}");
    }
}

#[test]
fn attack_namespace_lock_windows_share_modes_and_thread_race() {
    let dir = tempfile::tempdir().unwrap();
    let first = open(dir.path(), 10_000);
    let lock_path = dir.path().join(super::namespace_lock::NAMESPACE_LOCK_NAME);
    assert!(lock_path.is_file());
    #[cfg(windows)]
    {
        assert!(
            std::fs::remove_file(&lock_path).is_err(),
            "lock file shared-delete allowed while owner live"
        );
        let replacement = dir.path().join("replacement.lock");
        std::fs::write(&replacement, b"x").unwrap();
        assert!(
            std::fs::rename(&replacement, &lock_path).is_err(),
            "lock path replace allowed while owner live"
        );
        assert!(
            CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(10_000)).is_err(),
            "second owner acquired live namespace"
        );
    }
    drop(first);
    let second = open(dir.path(), 10_000);

    // Concurrent thread race on a fresh namespace: exactly one owner.
    let dir2 = tempfile::tempdir().unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(6));
    let mut hs = Vec::new();
    for _ in 0..6 {
        let p = dir2.path().to_path_buf();
        let b = Arc::clone(&barrier);
        hs.push(std::thread::spawn(move || {
            b.wait();
            CacheStateMachine::from_fs(&p, ns(), CoreConfig::new(10_000))
        }));
    }
    let mut oks = Vec::new();
    for h in hs {
        if let Ok(m) = h.join().unwrap() {
            oks.push(m);
        }
    }
    assert_eq!(oks.len(), 1, "thread race produced {} lock owners", oks.len());
    drop(oks);
    drop(second);
    assert!(CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(10_000)).is_ok());
}

#[test]
fn attack_metrics_totals_and_clear_from_kind_cells() {
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x7788,
        1 << 20,
        None,
    )
    .unwrap();
    let m = CoreMetrics {
        evictions_by_reason_kind: vec![
            (DropReason::EvictedCap, RecordKind::Snap, 2),
            (DropReason::Explicit, RecordKind::SwaTail, 3),
            (DropReason::Corrupt, RecordKind::Page, 1),
        ],
        rejects_by_reason_kind: vec![
            ("cap_full_no_safe_victim".into(), RecordKind::Page, 2),
            ("missing_dependency_closure".into(), RecordKind::Snap, 4),
            ("unknown_label".into(), RecordKind::SwaTail, 1),
        ],
        ..Default::default()
    };
    let s = tier.sync_from_core(&m);
    let drop_cells: u64 = s.drop_counts.by_reason.iter().flatten().sum();
    let evict_cells: u64 = s.evictions_by_reason.by_reason.iter().flatten().sum();
    assert_eq!(s.dropped, drop_cells, "dropped {} != cells {}", s.dropped, drop_cells);
    assert_eq!(s.dropped, 7, "kind-only reject total mismatch");
    assert_eq!(s.evictions, evict_cells, "evictions {} != cells {}", s.evictions, evict_cells);
    assert_eq!(s.evictions, 6, "kind-only eviction total mismatch");
    let s2 = tier.sync_from_core(&CoreMetrics::default());
    assert_eq!(s2.dropped, 0);
    assert_eq!(s2.evictions, 0);
    let cells: u64 = s2.drop_counts.by_reason.iter().flatten().sum();
    assert_eq!(cells, 0, "stale drop cells survived empty sync");
}


#[test]
fn attack_recovery_rejects_tail_range_binding_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let p = BlockKey(0x7800);
    let t;
    {
        let mut c = open(dir.path(), 100_000);
        c.put_page(p, None, 0, "L").unwrap();
        assert!(c.spill_page(p, 8));
        t = add_tail(&mut c, p, 0, 1, 64, b"tttt", true);
        // Canonical closure at token_end 128 needs both 64-token SWA pages.
        let u = add_tail(&mut c, p, 1, 2, 128, b"uuuu", true);
        let (st, err) = c.put_snap_with_tails(
            BlockKey(0x7801), p, 0, "L", 8, SnapTier::Reply, vec![t, u],
        );
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "UPDATE records SET range_start = 5, range_end = 6 WHERE kind = 2 AND hash = ?1",
            rusqlite::params![t.to_bytes().as_slice()],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 100_000);
    let tampered = c2.tail(t).map(|r| (r.range_start, r.range_end));
    assert_ne!(tampered, Some((5, 6)), "recovery accepted tail range tampered away from its key binding");
    let rep = c2.restore(&[p]);
    assert!(rep.selected.is_none() || rep.final_reason != "ok", "tampered tail row restored as ok: {rep:?}");
}

#[test]
fn attack_recovery_manifest_missing_or_extra_must_reject_snapshot() {
    // Missing manifest row with non-empty deps rows.
    let dir = tempfile::tempdir().unwrap();
    let (keys, snap_key, _tails) = {
        let mut c = open(dir.path(), 200_000);
        snapshot_fixture(&mut c)
    };
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "DELETE FROM snap_tail_manifest WHERE snap = ?1",
            rusqlite::params![snap_key.to_bytes().as_slice()],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 200_000);
    assert!(
        c2.snapped(snap_key).is_none(),
        "snapshot with deps rows but missing manifest accepted"
    );
    c2.check_invariants().unwrap();
    let rep = c2.restore(&keys);
    assert!(rep.selected.is_none() || rep.final_reason != "ok", "{rep:?}");

    // Extra entry in manifest vs deps rows.
    let dir2 = tempfile::tempdir().unwrap();
    let (keys2, snap_key2, tails2) = {
        let mut c = open(dir2.path(), 200_000);
        snapshot_fixture(&mut c)
    };
    {
        let conn = rusqlite::Connection::open(dir2.path().join("kvmeta.sqlite3")).unwrap();
        let mut blob: Vec<u8> = tails2
            .iter()
            .flat_map(|k| k.to_bytes())
            .collect();
        blob.extend_from_slice(&BlockKey(0xDEAD_BEEF).to_bytes());
        conn.execute(
            "UPDATE snap_tail_manifest SET deps = ?2 WHERE snap = ?1",
            rusqlite::params![snap_key2.to_bytes().as_slice(), blob],
        )
        .unwrap();
    }
    let mut c3 = open(dir2.path(), 200_000);
    assert!(
        c3.snapped(snap_key2).is_none(),
        "snapshot with extra manifest entry accepted"
    );
    c3.check_invariants().unwrap();
    let rep2 = c3.restore(&keys2);
    assert!(rep2.selected.is_none() || rep2.final_reason != "ok", "{rep2:?}");
}





