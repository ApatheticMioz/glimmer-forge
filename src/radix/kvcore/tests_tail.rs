//! Tail-only SWA / DFlash / sparse recurrent-state component tests.

use super::super::components::{
    ComponentKind, DraftWindowRule, StateCheckpointPolicy, WindowRule,
};
use super::super::files::blob_path;
use super::super::keys::{BlockKey, NamespaceKey};
use super::super::machine::CacheStateMachine;
use super::super::publish::PutStatus;
use super::super::records::*;
use super::super::tail::TailRule;
use super::super::window::{SWA_PAGE_TOKENS, SWA_RING_TOKENS};
use super::model_tests::{chain_key, open_cache, test_ns};
use xxhash_rust::xxh3::xxh3_128;

fn build_gpu_chain(c: &mut CacheStateMachine, n: usize, lineage: &str) -> Vec<BlockKey> {
    let mut keys = Vec::new();
    let mut parent = None;
    for i in 0..n {
        let h = chain_key(lineage, i);
        c.put_page(h, parent, i as u32, lineage).unwrap();
        keys.push(h);
        parent = Some(h);
    }
    keys
}

#[test]
fn swa_tail_only_blocks_replace_whole_ring_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 10_000);
    let pages = build_gpu_chain(&mut c, 40, "tail");
    let rule = TailRule::Swa(WindowRule::new(SWA_RING_TOKENS, SWA_PAGE_TOKENS));
    let first = c
        .insert_window_tail_blocks(ComponentKind::Swa, pages[39], 5120, rule, 5)
        .unwrap();
    // 5120 tokens: canonical SWA range = 64-token pages 47..80
    // (33 tail blocks only).
    assert_eq!(first.len(), 33);
    assert_eq!(c.tails.len(), 33, "only reachable window tails exist");
    for (i, h) in pages.iter().enumerate() {
        let present = c
            .page(*h)
            .is_some_and(|n| n.comp(ComponentKind::Swa).present);
        assert_eq!(present, i >= 23, "node {i} Swa presence");
    }
    // All tail blocks are content-addressed SwaTail records, not blob snaps.
    for t in c.tails.values() {
        assert_eq!(t.kind, RecordKind::SwaTail);
        assert!(t.range_start >= 47 && t.range_end <= 80);
    }

    // Extend active context: new window 87..120, old tails pruned.
    let more = build_gpu_chain_from(&mut c, 60, "tail", &pages);
    let second = c
        .insert_window_tail_blocks(ComponentKind::Swa, more[59], 7680, rule, 5)
        .unwrap();
    assert_eq!(second.len(), 33);
    let pruned = c
        .prune_component_tails(
            ComponentKind::Swa,
            more[59],
            7680,
            rule,
            DropReason::Superseded,
        )
        .unwrap();
    assert_eq!(pruned, 33);
    assert_eq!(c.tails.len(), 33);
    for old in &first {
        assert!(!c.tails.contains_key(old), "unreachable tail survived");
    }
    for (i, h) in more.iter().enumerate() {
        let present = c
            .page(*h)
            .is_some_and(|n| n.comp(ComponentKind::Swa).present);
        if i >= 43 {
            assert!(present, "tail node {i} should hold Swa data");
        } else if (23..40).contains(&i) {
            assert!(
                c.page(*h).unwrap().comp(ComponentKind::Swa).tombstoned,
                "old tail node {i} should be tombstoned"
            );
        }
    }
    // Spill reachable tails + take a snapshot referencing them. Snapshot
    // manifest is small (no whole-ring copy) and durable closure includes the
    // paged tail blocks.
    for k in &second {
        assert!(c.spill_tail_block(*k, 5), "spill tail {:?}", k);
    }
    let snap_key = BlockKey(xxh3_128(b"tail_snap"));
    let (st, err) = c.put_snap_with_tails(
        snap_key,
        more[59],
        59,
        "tail",
        7,
        SnapTier::Reply,
        second.clone(),
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let snap = c.snapped(snap_key).unwrap().clone();
    assert_eq!(snap.bytes, 7);
    assert_eq!(snap.tail_deps.len(), 33);
    // Whole-ring SWA blob would be much larger than the 7-byte manifest and
    // tail blocks are accounted separately.
    assert!(c.metrics().tail_bytes >= 33 * 5);
    c.check_invariants().unwrap();

    // Crash/restart persists snapshots + paged tails + full page closure.
    drop(c);
    let mut c2 = open_cache(dir.path(), 10_000);
    let rep = c2.recovery_report();
    assert!(rep.rows_loaded >= 2 + 33, "{rep:?}");
    assert_eq!(c2.snapped(snap_key).unwrap().tail_deps.len(), 33);
    let mut prompt = more;
    prompt.push(chain_key("tail", 60));
    let res = c2.restore(&prompt);
    assert_eq!(res.selected, Some(snap_key), "{res:?}");
    assert_eq!(res.final_reason, "ok", "{res:?}");
    assert_eq!(res.tail_blocks_needed, 33);
    c2.check_invariants().unwrap();

    // Corrupt one tail block payload: restore reports exact missing tail
    // asset, invalidates the snapshot and falls back with no dangling deps.
    let victim_tail = second[3];
    let tail_path = blob_path(dir.path(), RecordKind::SwaTail, victim_tail);
    std::fs::write(&tail_path, [0xAAu8; 5]).unwrap();
    let bad = c2.restore(&prompt);
    assert!(bad.selected.is_none(), "{bad:?}");
    assert_eq!(
        bad.missing_asset,
        Some(RecordKey::new(RecordKind::SwaTail, victim_tail)),
        "{bad:?}"
    );
    assert!(bad
        .fallback_chain
        .iter()
        .any(|f| f.failure == Some(RestoreFailure::Corrupt)));
    assert!(c2.snapped(snap_key).is_none());
    c2.check_invariants().unwrap();
}

fn build_gpu_chain_from(
    c: &mut CacheStateMachine,
    n: usize,
    lineage: &str,
    existing: &[BlockKey],
) -> Vec<BlockKey> {
    let mut keys = existing.to_vec();
    for i in existing.len()..n {
        let h = chain_key(lineage, i);
        let parent = if i == 0 { None } else { Some(keys[i - 1]) };
        c.put_page(h, parent, i as u32, lineage).unwrap();
        keys.push(h);
    }
    keys
}

#[test]
fn dflash_tail_margin_and_sparse_state_policy() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 10_000);
    let pages = build_gpu_chain(&mut c, 32, "draft");
    let rule = TailRule::Draft(DraftWindowRule::new(512, 128, 4, 4));
    let keys = c
        .insert_window_tail_blocks(ComponentKind::Draft, pages[31], 4096, rule, 4)
        .unwrap();
    // tail_tokens = 512 + 4*4 = 528; range 27..32 -> 5 blocks.
    assert_eq!(keys.len(), 5);
    for t in c.tails.values() {
        assert_eq!(t.kind, RecordKind::DraftTail);
        assert!(t.range_start >= 27);
    }
    assert!(c
        .page(pages[26])
        .is_none_or(|n| !n.comp(ComponentKind::Draft).present));
    // Full component cannot be stored as tail segments.
    assert!(c
        .insert_window_tail_blocks(ComponentKind::Full, pages[31], 4096, rule, 4)
        .is_err());
    // Recurrent state checkpoints are disabled unless model policy enables.
    let policy = StateCheckpointPolicy::default();
    assert!(!policy.enabled);
    assert_eq!(
        c.insert_state_checkpoint(&policy, pages[31], 4096, 64).unwrap(),
        None
    );
    let enabled = StateCheckpointPolicy {
        enabled: true,
        max_states_per_path: 1,
        prefill_chunk_tokens: 0,
    };
    let ck = c
        .insert_state_checkpoint(&enabled, pages[31], 4096, 64)
        .unwrap()
        .expect("state checkpoint");
    let rec = c.tail(ck).unwrap();
    assert_eq!(rec.kind, RecordKind::StateCheckpoint);
    assert_eq!(rec.bytes, 64);
    // A second checkpoint at another fork point is another sparse block.
    let ck2 = c
        .insert_state_checkpoint(&enabled, pages[15], 2048, 64)
        .unwrap()
        .expect("state checkpoint");
    assert_ne!(ck, ck2);
    assert_eq!(
        c.tails
            .values()
            .filter(|t| t.kind == RecordKind::StateCheckpoint)
            .count(),
        2
    );
}

#[test]
fn tail_snapshot_without_durable_tail_dep_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 10_000);
    let pages = build_gpu_chain(&mut c, 20, "tdep");
    let rule = TailRule::Swa(WindowRule::new(SWA_RING_TOKENS, SWA_PAGE_TOKENS));
    let tails = c
        .insert_window_tail_blocks(ComponentKind::Swa, pages[19], 2560, rule, 4)
        .unwrap();
    assert_eq!(tails.len(), 33);
    // Tails are still only in GPU/RAM-like fast tier (not spilled durable).
    let snap_key = BlockKey(xxh3_128(b"t_no_dep"));
    let (st, err) = c.put_snap_with_tails(
        snap_key,
        pages[19],
        19,
        "tdep",
        6,
        SnapTier::Reply,
        tails,
    );
    assert_eq!(st, PutStatus::Rejected, "{err:?}");
    assert_eq!(err.as_deref(), Some("missing_dependency_closure"));
    assert!(c.snapped(snap_key).is_none());
    assert_eq!(c.tails.len(), 33);
    c.check_invariants().unwrap();
}

#[test]
fn tail_referenced_by_snapshot_survives_later_window_advance() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 10_000);
    let pages = build_gpu_chain(&mut c, 40, "keep");
    let rule = TailRule::Swa(WindowRule::new(SWA_RING_TOKENS, SWA_PAGE_TOKENS));
    let tails = c
        .insert_window_tail_blocks(ComponentKind::Swa, pages[39], 5120, rule, 5)
        .unwrap();
    for k in &tails {
        assert!(c.spill_tail_block(*k, 5));
    }
    let snap_key = BlockKey(xxh3_128(b"keep_snap"));
    let (st, err) = c.put_snap_with_tails(
        snap_key,
        pages[39],
        39,
        "keep",
        7,
        SnapTier::Reply,
        tails.clone(),
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    // Advance to 60 pages; old tails overlap window partly but remain pinned
    // by the snapshot's reachable tail deps.
    let more = build_gpu_chain_from(&mut c, 60, "keep", &pages);
    let _new_tails = c
        .insert_window_tail_blocks(ComponentKind::Swa, more[59], 7680, rule, 5)
        .unwrap();
    let _ = c
        .prune_component_tails(
            ComponentKind::Swa,
            more[59],
            7680,
            rule,
            DropReason::Superseded,
        )
        .unwrap();
    for t in &tails {
        assert!(
            c.tails.contains_key(t),
            "tail {:?} referenced by snapshot must survive prune",
            t
        );
    }
    c.check_invariants().unwrap();
}

#[test]
fn closure_manifest_deletion_variants_must_fail_closed() {
    for variant in ["rows", "tables", "rows_and_tails"] {
        let dir = tempfile::tempdir().unwrap();
        let keys;
        let snap_key;
        {
            let mut c = open_cache(dir.path(), 200_000);
            keys = build_gpu_chain(&mut c, 20, "L");
            let rule = TailRule::Swa(WindowRule::new(SWA_RING_TOKENS, SWA_PAGE_TOKENS));
            let tails = c
                .insert_window_tail_blocks(ComponentKind::Swa, keys[19], 2560, rule, 4)
                .unwrap();
            assert_eq!(tails.len(), 33);
            for t in &tails {
                assert!(c.spill_tail_block(*t, 4));
            }
            snap_key = BlockKey(0x8800);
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
            match variant {
                "rows" => {
                    for t in ["snap_tail_deps", "snap_tail_manifest", "snap_closure_manifest"] {
                        conn.execute(&format!("DELETE FROM {t}"), []).unwrap();
                    }
                }
                "tables" => {
                    for t in ["snap_tail_deps", "snap_tail_manifest", "snap_closure_manifest"] {
                        conn.execute(&format!("DROP TABLE {t}"), []).unwrap();
                    }
                }
                "rows_and_tails" => {
                    for t in ["snap_tail_deps", "snap_tail_manifest", "snap_closure_manifest"] {
                        conn.execute(&format!("DELETE FROM {t}"), []).unwrap();
                    }
                    conn.execute("DELETE FROM records WHERE kind IN (2,3,4)", [])
                        .unwrap();
                }
                _ => unreachable!(),
            }
        }
        let mut c2 = open_cache(dir.path(), 200_000);
        assert!(c2.snapped(snap_key).is_none(), "variant {variant}: snapshot with deleted closure survived");
        let rep = c2.restore(&keys);
        assert!(
            rep.selected.is_none() || rep.final_reason != "ok" || rep.tail_blocks_needed >= 33,
            "variant {variant}: deleted closure restored ok: {rep:?}"
        );
        assert_ne!(rep.final_reason, "ok", "variant {variant}: {rep:?}");
        c2.check_invariants().unwrap();
    }
}

#[test]
fn tail_namespace_key_is_isolated_by_component_and_layout() {
    let mut a = test_ns();
    let b = NamespaceKey::new(a.layout_fp ^ 1, a.kv_quant, 0, 1);
    a.salt = 7;
    let prefix = BlockKey(0x1234);
    let k1 = a.tail_key(ComponentKind::Swa.as_u8(), prefix, 4, 5);
    let k2 = b.tail_key(ComponentKind::Swa.as_u8(), prefix, 4, 5);
    let k3 = a.tail_key(ComponentKind::Draft.as_u8(), prefix, 4, 5);
    assert_ne!(k1, k2, "layout must isolate keys");
    assert_ne!(k1, k3, "component must isolate keys");
    // Chained page key binds parent + tokens + layout extras.
    let p0 = a.page_key(None, 0, &[1, 2, 3]);
    let p0_salt = {
        let orig_salt = a.salt;
        a.salt = 8;
        let k = a.page_key(None, 0, &[1, 2, 3]);
        a.salt = orig_salt;
        k
    };
    let p1 = a.page_key(Some(p0), 1, &[4, 5, 6]);
    assert_ne!(p0, p0_salt);
    assert_ne!(p0, p1);
    assert_ne!(
        a.snap_key(p1, 256, 0),
        a.snap_key(p1, 256, 1),
        "snapshot tier is part of key"
    );
}
