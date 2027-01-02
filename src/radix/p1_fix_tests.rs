//! Focused regression tests for the four P1 fixes from the Phase 3
//! hostile review: closure evidence (P1-1), canonical page-size
//! derivation (P1-2), snapshot-eviction failure handling (P1-3) and
//! commit-before-mutate victim eviction (P1-4).

use super::kvcore::components::ComponentKind;
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::publish::PutStatus;
use super::kvcore::records::*;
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

fn add_tail(
    c: &mut CacheStateMachine,
    comp: ComponentKind,
    anchor: BlockKey,
    rs: u32,
    re: u32,
    te: usize,
    payload: &[u8],
) -> BlockKey {
    let t = c
        .insert_tail_payload_block(comp, anchor, rs, re, te, Arc::from(payload))
        .unwrap();
    assert!(c.spill_tail_block(t, payload.len() as u64), "spill tail {t:?}");
    t
}

fn swa_pair(c: &mut CacheStateMachine, p: BlockKey) -> (BlockKey, BlockKey) {
    // Canonical closure for a 128-token snapshot: two 64-token SWA pages.
    let a = add_tail(c, ComponentKind::Swa, p, 0, 1, 64, b"aaaa");
    let b = add_tail(c, ComponentKind::Swa, p, 1, 2, 128, b"bbbb");
    (a, b)
}

#[test]
fn p1_1_swa_only_snapshot_not_invalidated_by_later_draft_tail() {
    let dir = tempfile::tempdir().unwrap();
    let p = BlockKey(0xC101);
    let early = BlockKey(0xC102);
    let drafty = BlockKey(0xC103);
    {
        let mut c = open(dir.path(), 200_000);
        c.put_page(p, None, 0, "L").unwrap();
        assert!(c.spill_page(p, 8));
        let (a, b) = swa_pair(&mut c, p);
        let (st, err) = c.put_snap_with_tails(early, p, 0, "L", 8, SnapTier::Reply, vec![a, b]);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        // A later, draft-bearing checkpoint for the same prompt/chain.
        let d = add_tail(&mut c, ComponentKind::Draft, p, 0, 1, 128, b"dddd");
        let (st, err) = c.put_snap_with_tails(
            drafty,
            p,
            0,
            "L",
            8,
            SnapTier::Reply,
            vec![a, b, d],
        );
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        // The SWA-only snapshot must still validate: the draft tail on
        // the shared chain is not its admission evidence.
        let snap = c.snapped(early).unwrap().clone();
        let chain = c.chain_of(p).unwrap();
        let stored = c.snap_closure_expected.get(&early).cloned();
        assert_eq!(
            c.evidenced_closure_mask(
                &snap,
                &chain,
                &snap.tail_deps,
                stored.as_deref(),
                None
            ),
            1,
            "draft tail on shared chain forced DraftTail onto SWA-only snap"
        );
        assert_eq!(
            c.validate_expected_closure(&snap, &chain, &snap.tail_deps),
            None,
            "SWA-only snapshot invalidated by later draft checkpoint"
        );
        c.check_invariants().unwrap();
    }
    // Recovery must not drop the SWA-only snapshot either.
    let c2 = open(dir.path(), 200_000);
    let snap = c2.snapped(early).expect("SWA-only snapshot dropped on recovery");
    let chain = c2.chain_of(p).unwrap();
    assert_eq!(
        c2.validate_expected_closure(snap, &chain, &snap.tail_deps),
        None,
        "SWA-only snapshot invalidated on recovery"
    );
    c2.check_invariants().unwrap();
}

#[test]
fn p1_2_geometrically_impossible_swa_tail_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let p = BlockKey(0xC201);
    {
        let mut c = open(dir.path(), 200_000);
        c.put_page(p, None, 0, "L").unwrap();
        assert!(c.spill_page(p, 8));
        // SWA pages are 64 tokens: range 0..1 cannot end at 128. The old
        // inference laundered this as a 128-token page size.
        let bogus = add_tail(&mut c, ComponentKind::Swa, p, 0, 1, 128, b"AAAA");
        let (st, err) = c.put_snap_with_tails(
            BlockKey(0xC202),
            p,
            0,
            "L",
            8,
            SnapTier::Reply,
            vec![bogus],
        );
        assert_eq!(st, PutStatus::Rejected, "impossible SWA geometry admitted: {err:?}");
        // Derivation is canonical regardless of the bogus row present.
        let derived = c
            .derive_expected_closure_at(p, 128, &[p], 1, 128)
            .expect("canonical derivation");
        assert_eq!(derived.len(), 2);
        assert_eq!(
            derived.iter().map(|e| (e.range_start, e.range_end, e.token_end)).collect::<Vec<_>>(),
            vec![(0, 1, 64), (1, 2, 128)]
        );
        // No check_invariants here: the rejected admission legitimately
        // leaves the spilled page/tail unreferenced.
    }
    // Control: the canonical two-page closure is admitted.
    let dir2 = tempfile::tempdir().unwrap();
    let mut c = open(dir2.path(), 200_000);
    c.put_page(p, None, 0, "L").unwrap();
    assert!(c.spill_page(p, 8));
    let (a, b) = swa_pair(&mut c, p);
    let (st, err) = c.put_snap_with_tails(
        BlockKey(0xC203),
        p,
        0,
        "L",
        8,
        SnapTier::Reply,
        vec![a, b],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
}

fn kv_pool() -> crate::engine::PagedKvPool {
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    crate::engine::PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: crate::engine::SwaKvType::Q8_0,
        swa_layer_bytes: 8,
        max_global_pages: 4,
        max_swa_slots: 1,
        global_pool: dev(),
        swa_pool: dev(),
        hidraft_q_ring: dev(),
        hidraft_q_pos: dev(),
        hidraft_q_tmp: dev(),
        free_pages: Vec::new(),
        layer_to_pool_idx: vec![0],
    }
}

#[test]
fn p1_3_snapshot_eviction_db_failure_returns_without_counting() {
    let mut rkv = RadixKvManager::new(4);
    let key = BlockKey(0xC301);
    rkv.test_seed_snap_key(key, SnapTier::Reply);
    // Give the snapshot a disk slot so invalidation goes through the DB
    // commit path, then break that path: the graves table is gone, so
    // `commit_db` fails and the snapshot stays in place.
    rkv.core_mut().snaps.get_mut(&key).unwrap().loc.disk =
        Some(DiskSlot::durable(8, 1, 1, 0));
    rkv.core_mut()
        .db
        .conn()
        .execute_batch("DROP TABLE graves;")
        .unwrap();
    let mut kv = kv_pool();
    let res = rkv.alloc_pages(&mut kv, 1);
    assert!(res.is_err(), "alloc_pages must bail, not recurse forever");
    assert!(rkv.core().snapped(key).is_some(), "failed eviction removed snapshot");
    assert_eq!(rkv.snap_evictions(), 0, "failed eviction counted as eviction");
}

#[test]
fn p1_4_victims_commit_failure_leaves_memory_and_db_unchanged() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let p = BlockKey(0xC401);
    c.put_page(p, None, 0, "L").unwrap();
    assert!(c.spill_page(p, 8));
    let before_next_seq = c.next_seq;
    let before_graves = c.graves.len();
    let before_drop_ring = c.drop_ring.len();
    let before_evictions = c.counters.evictions.clone();
    assert!(c.has_disk_slot(RecordKey::page(p)));
    // Break the commit: inserting the grave must fail and roll back.
    c.db.conn().execute_batch("DROP TABLE graves;").unwrap();
    let res = c.apply_victims_commit(
        &[(RecordKey::page(p), DropReason::EvictedCap)],
        Vec::new(),
        &[],
        Vec::new(),
        Vec::new(),
    );
    assert!(res.is_err(), "commit against dropped graves table must fail");
    assert_eq!(c.next_seq, before_next_seq, "next_seq advanced on failed commit");
    assert_eq!(c.graves.len(), before_graves, "grave recorded before commit");
    assert_eq!(c.drop_ring.len(), before_drop_ring, "drop event recorded before commit");
    assert_eq!(c.counters.evictions, before_evictions, "counter bumped before commit");
    assert!(c.has_disk_slot(RecordKey::page(p)), "in-memory disk slot removed on failed commit");
    let rows: i64 = c
        .db
        .conn()
        .query_row(
            "SELECT COUNT(*) FROM records WHERE kind = 0 AND hash = ?1",
            rusqlite::params![p.to_bytes().as_slice()],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(rows, 1, "DB row deleted despite failed commit");
}

#[test]
fn p1_4_victims_commit_success_applies_graves_after_commit() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 200_000);
    let p = BlockKey(0xC402);
    c.put_page(p, None, 0, "L").unwrap();
    assert!(c.spill_page(p, 8));
    let before_next_seq = c.next_seq;
    c.apply_victims_commit(
        &[(RecordKey::page(p), DropReason::EvictedCap)],
        Vec::new(),
        &[],
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(c.next_seq, before_next_seq + 1);
    assert!(c.graves.contains_key(&RecordKey::page(p)));
    assert_eq!(c.drop_ring.len(), 1);
    assert_eq!(c.counters.evictions.len(), 1);
    assert!(!c.has_disk_slot(RecordKey::page(p)));
    c.check_invariants().unwrap();
}

#[test]
fn bug_a2_sibling_sharing_root_is_evictable_under_cap_pressure() {
    let dir = tempfile::tempdir().unwrap();
    // Root + one sibling branch (2080 B) fit; adding a second sibling branch
    // sharing the same root page (3120 B > 2600 B) forces eviction of the first.
    let mut c = open(dir.path(), 2_600);
    c.cfg.page_disk_hint = 1_024;
    let r = BlockKey(0xA200);
    let a = BlockKey(0xA201);
    let b = BlockKey(0xA202);
    c.put_page(r, None, 0, "R").unwrap();
    assert!(c.spill_page(r, 1_024));
    let s_root = BlockKey(0xA210);
    assert_eq!(
        c.put_snap_with_tails(s_root, r, 0, "R", 16, SnapTier::System, Vec::new()).0,
        PutStatus::Durable
    );
    c.tick += 1;
    c.put_page(a, Some(r), 1, "A").unwrap();
    assert!(c.spill_page(a, 1_024));
    let s_a = BlockKey(0xA211);
    assert_eq!(
        c.put_snap_with_tails(s_a, a, 1, "A", 16, SnapTier::Reply, Vec::new()).0,
        PutStatus::Durable
    );
    c.tick += 1;
    c.put_page(b, Some(r), 1, "B").unwrap();
    assert!(c.spill_page(b, 1_024));
    let s_b = BlockKey(0xA212);
    assert_eq!(
        c.put_snap_with_tails(s_b, b, 1, "B", 16, SnapTier::Reply, Vec::new()).0,
        PutStatus::Durable
    );
    // Sibling branch A must be evicted under cap pressure while root and B stay.
    assert!(c.snaps.contains_key(&s_root), "shared root snap must stay");
    assert!(c.snaps.contains_key(&s_b), "newest sibling snap must stay");
    assert!(
        !c.snaps.contains_key(&s_a),
        "older sibling sharing root must be evicted instead of wedging cap_full"
    );
    assert!(
        c.graves
            .get(&RecordKey::snap(s_a))
            .is_some_and(|g| g.reason == DropReason::EvictedCap),
        "sibling eviction must be attributed to EvictedCap"
    );
    c.check_invariants().unwrap();
}
