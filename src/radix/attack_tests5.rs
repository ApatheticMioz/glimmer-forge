//! Fifth hostile CPU-only attack pass (post fix4: closure manifest, L1/L2, #33).

use super::kvcore::components::{ComponentKind, WindowRule};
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

fn chain(c: &mut CacheStateMachine, n: usize, lineage: &str) -> Vec<BlockKey> {
    let mut keys = Vec::new();
    let mut parent = None;
    for i in 0..n {
        let h = BlockKey(0x2000 + i as u128 + ((lineage.as_bytes()[0] as u128) << 24));
        c.put_page(h, parent, i as u32, lineage).unwrap();
        keys.push(h);
        parent = Some(h);
    }
    keys
}

fn adapter_kv() -> crate::engine::PagedKvPool {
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

#[test]
fn attack_closure_all_three_manifests_deleted_must_not_restore_ok() {
    let dir = tempfile::tempdir().unwrap();
    let keys;
    let snap_key;
    {
        let mut c = open(dir.path(), 200_000);
        keys = chain(&mut c, 20, "L");
        let rule = TailRule::Swa(WindowRule::new(2112, 64));
        let tails = c
            .insert_window_tail_blocks(ComponentKind::Swa, keys[19], 2560, rule, 4)
            .unwrap();
        assert_eq!(tails.len(), 33);
        for t in &tails {
            assert!(c.spill_tail_block(*t, 4));
        }
        snap_key = BlockKey(0x4444);
        let (st, err) = c.put_snap_with_tails(
            snap_key,
            keys[19],
            19,
            "L",
            8,
            SnapTier::Reply,
            tails,
        );
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        for t in ["snap_tail_deps", "snap_tail_manifest", "snap_closure_manifest"] {
            conn.execute(
                &format!("DELETE FROM {t} WHERE snap = ?1"),
                rusqlite::params![snap_key.to_bytes().as_slice()],
            )
            .unwrap();
        }
    }
    let mut c2 = open(dir.path(), 200_000);
    c2.check_invariants().unwrap();
    let rep = c2.restore(&keys);
    assert!(
        rep.selected.is_none() || rep.final_reason != "ok" || rep.tail_blocks_needed >= 16,
        "deleting all three closure manifests restored as ok with tail_blocks_needed={} reason={}",
        rep.tail_blocks_needed,
        rep.final_reason
    );
}

#[test]
fn attack_closure_manifest_forged_metadata_must_not_accept_noncanonical_key() {
    let dir = tempfile::tempdir().unwrap();
    let p = BlockKey(0x7800);
    let t;
    {
        let mut c = open(dir.path(), 100_000);
        c.put_page(p, None, 0, "L").unwrap();
        assert!(c.spill_page(p, 8));
        t = c
            .insert_tail_payload_block(ComponentKind::Swa, p, 0, 1, 64, Arc::from(&b"tttt"[..]))
            .unwrap();
        assert!(c.spill_tail_block(t, 4));
        // Canonical closure at token_end 128 needs both 64-token SWA pages.
        let u = c
            .insert_tail_payload_block(ComponentKind::Swa, p, 1, 2, 128, Arc::from(&b"uuuu"[..]))
            .unwrap();
        assert!(c.spill_tail_block(u, 4));
        let (st, err) = c.put_snap_with_tails(
            BlockKey(0x7801), p, 0, "L", 8, SnapTier::Reply, vec![t, u],
        );
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    // Forge tail row range AND the closure manifest entry to match the row,
    // leaving the key hash stale (key was derived from range 0..1).
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        conn.execute(
            "UPDATE records SET range_start = 5, range_end = 6 WHERE kind = 2 AND hash = ?1",
            rusqlite::params![t.to_bytes().as_slice()],
        )
        .unwrap();
        let entries = super::kvcore::closure::encode_closure_entries(&[
            super::kvcore::closure::ClosureEntry {
                key: t,
                kind: RecordKind::SwaTail,
                anchor: p,
                range_start: 5,
                range_end: 6,
                token_end: 64,
            },
        ]);
        conn.execute(
            "UPDATE snap_closure_manifest SET entries = ?1",
            rusqlite::params![entries.as_slice()],
        )
        .unwrap();
    }
    let mut c2 = open(dir.path(), 100_000);
    let tampered = c2.tail(t).map(|r| (r.range_start, r.range_end));
    let rep = c2.restore(&[p]);
    assert!(
        tampered != Some((5, 6)) || rep.selected.is_none() || rep.final_reason != "ok",
        "recovery accepted a forged closure manifest whose key does not re-derive from (anchor, range)"
    );
}

#[test]
fn attack_swa_wrap_snapshot_closure_uses_required_ring_pages_only() {
    // Aligned prompt len 2160 -> full-page snapshot token_end 2048 (page 15
    // anchor) would require SWA page 0, overwritten by 2112..2159. The insert
    // must not publish that clamped 2048 snapshot; it falls back to the 2160
    // partial-page anchor whose reachable closure is pages 1..33 only.
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) =
        super::tier::DiskKvTier::open_with_reserve(dir.path(), 0xABBA_5555, 64 * 1024 * 1024, None)
            .unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        64,
        40960,
        0,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    let tokens: Vec<u32> = (1..=2160).collect();
    let mut kv = adapter_kv();
    let page_tbl: Vec<i32> = (0..17).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens,
        &page_tbl,
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    let snaps: Vec<_> = rkv.core().snaps.values().cloned().collect();
    assert!(
        !snaps.iter().any(|s| s.token_end == 2048),
        "clamped 2048 wrap snapshot must not be published: {snaps:?}"
    );
    let snap = snaps
        .iter()
        .find(|s| s.token_end == 2160)
        .expect("safe partial 2160 fallback snapshot");
    let mut pages: Vec<u32> = snap
        .tail_deps
        .iter()
        .filter_map(|t| rkv.core().tail(*t).map(|r| r.range_start))
        .collect();
    pages.sort();
    assert!(
        !pages.contains(&0),
        "clamped closure must not require overwritten SWA page 0: {pages:?}"
    );
    assert_eq!(pages, (1..34).collect::<Vec<u32>>());
    let mut kv2 = adapter_kv();
    kv2.free_pages.retain(|&p| {
        let idx = p as usize;
        idx < rkv.active_refs.len() && rkv.active_refs[idx] == 0 && rkv.block_refs[idx] == 0
    });
    let out = rkv
        .match_and_restore(&mut kv2, None, &tokens, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.report.reason, "ok", "{:?}", out.report);
    assert_eq!(out.matched_tokens, 2160);
}

#[test]
fn attack_cap_eviction_respects_leases_pins_and_closure() {
    let dir = tempfile::tempdir().unwrap();
    let cap = 45u64;
    let mut c = open(dir.path(), cap);
    let mut snaps = Vec::new();
    for t in 0..3u128 {
        let p = BlockKey(0x6100 + t);
        c.put_page(p, None, 0, &format!("T{t}")).unwrap();
        c.pin_page(p);
        assert!(c.spill_page(p, 4));
        c.unpin_page(p);
        let s = BlockKey(0x6200 + t);
        let (st, err) = c.put_snap(s, p, 0, &format!("T{t}"), 8, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        snaps.push((p, s));
    }
    assert_eq!(c.used_bytes(), 36);
    let a = snaps[0].1;
    let b = snaps[1].1;
    let lease = c.lease_snapshot(a).unwrap().expect("lease A");
    assert!(c.pin_snap(b));
    let p_new = BlockKey(0x6300);
    c.put_page(p_new, None, 0, "Tnew").unwrap();
    c.pin_page(p_new);
    assert!(c.spill_page(p_new, 4), "new page wedged at cap");
    c.unpin_page(p_new);
    // Lease/pin protect A and B; C must be evicted for the new snapshot.
    let snap_new = BlockKey(0x6301);
    let (st, err) = c.put_snap(snap_new, p_new, 0, "Tnew", 8, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    assert!(c.snapped(a).is_some(), "leased snapshot evicted");
    assert!(c.snapped(b).is_some(), "pinned snapshot evicted");
    assert!(c.snapped(snaps[2].1).is_none(), "unprotected snapshot not evicted");
    assert!(c.snapped(snap_new).is_some());
    assert!(c.used_bytes() <= cap);
    c.check_invariants().unwrap();
    let rep = c.restore(&[snaps[0].0]);
    assert_eq!(rep.selected, Some(a), "{rep:?}");
    assert_eq!(rep.final_reason, "ok", "{rep:?}");
    assert!(c.release_lease(lease));
    assert!(c.unpin_snap(b));
    c.check_invariants().unwrap();
}
