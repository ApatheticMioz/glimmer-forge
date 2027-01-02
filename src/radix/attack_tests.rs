//! Adversarial regression tests ported from the hostile attack report
//! (real adapter + core integration, no GPU runtime calls).

use super::kvcore::files::{blob_path, FileOps, FsOps};
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::records::*;
use super::kvcore::records::CoreConfig;
use super::{RadixKvManager, SnapTier};
use crate::engine::{PagedKvPool, SwaKvType};
use std::path::Path;

fn ns() -> NamespaceKey {
    let mut n = NamespaceKey::new(0x1234_5678_9abc_def0_u128, 1, 0, 1);
    n.page_tokens = PAGE_TOKENS as u16;
    n
}

fn open(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, ns(), CoreConfig::new(cap)).unwrap()
}

fn dummy_kv() -> PagedKvPool {
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    PagedKvPool {
        n_global_layers: 0,
        n_swa_layers: 1,
        swa_kv_type: SwaKvType::Q8_0,
        swa_layer_bytes: 4,
        max_global_pages: 8,
        max_swa_slots: 1,
        global_pool: dev(),
        swa_pool: dev(),
        hidraft_q_ring: dev(),
        hidraft_q_pos: dev(),
        hidraft_q_tmp: dev(),
        free_pages: vec![],
        layer_to_pool_idx: vec![],
    }
}

#[test]
fn attack_adapter_insert_prefix_must_admit_snapshot_with_tail_deps() {
    let mut rkv = RadixKvManager::new_with_tiers(
        8,
        128,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    let mut kv = dummy_kv();
    let tokens: Vec<u32> = (1..=512).collect();
    let page_tbl = vec![0, 1, 2, 3];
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
    let snaps = rkv.core().snaps.len();
    let tails = rkv.core().tails.len();
    assert!(
        snaps >= 1,
        "insert_prefix must admit a snapshot for a 512-token prompt; snaps={snaps} tails={tails} used={}",
        rkv.core().used_bytes()
    );
    assert!(tails >= 1, "tail record should exist for admitted snapshot");
    // Tail-only paged blocks: one per reachable 64-token SWA page (8 for 512
    // tokens), each 4 bytes -- never one whole-ring 33-page blob.
    assert_eq!(tails, 8, "expected per-page SWA tail blocks, got {tails}");
    assert!(rkv.core().tails.values().all(|t| t.bytes == 4));

    // Warm prefix hit/restore works end-to-end through the adapter.
    let mut prompt = tokens.clone();
    prompt.extend(512..544);
    let out = rkv
        .match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.matched_tokens, 512, "report {:?}", out.report);
    assert_eq!(out.report.reason, "ok", "report {:?}", out.report);
    assert_eq!(out.report.effective_tokens, 512);
    assert_eq!(out.report.initial_structural_tokens, 512);
    assert!(!out.df_restored);
}

#[test]
fn attack_adapter_core_config_must_not_underprice_nondurable_pages() {
    let rkv = RadixKvManager::new_with_tiers(8, 1024, 0, None, std::ptr::null_mut()).unwrap();
    assert_eq!(
        rkv.core().config().page_disk_hint,
        1024,
        "adapter must configure page_disk_hint = actual page_bytes (got {})",
        rkv.core().config().page_disk_hint
    );

    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let p = BlockKey(0xAAAA);
    c.put_page(p, None, 0, "L").unwrap();
    c.set_gpu_slot(p, None);
    c.store_mem_payload(RecordKey::page(p), std::sync::Arc::from(vec![1u8; 4096].as_slice()));
    let req = c.snapshot_closure_requirement(&[p], 16, &[]);
    assert!(
        req >= 4096 + 16,
        "snapshot closure requirement {req} must include actual non-durable page payload 4096"
    );
}

#[test]
fn attack_fsops_publish_must_not_adopt_stale_same_length_file() {
    let dir = tempfile::tempdir().unwrap();
    let key = BlockKey(0x5555);
    let path = blob_path(dir.path(), RecordKind::Page, key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"XXXX").unwrap();
    let ops = FsOps;
    ops.publish(&path, b"YYYY").unwrap();
    let got = std::fs::read(&path).unwrap();
    assert_eq!(got, b"YYYY", "publish must replace stale same-length final file with payload");

    let dir2 = tempfile::tempdir().unwrap();
    let mut c = open(dir2.path(), 1000);
    let p = BlockKey(0x7777);
    c.put_page(p, None, 0, "L").unwrap();
    c.set_gpu_slot(p, None);
    let p2path = c.payload_path(RecordKind::Page, p);
    std::fs::create_dir_all(p2path.parent().unwrap()).unwrap();
    std::fs::write(&p2path, b"XXXX").unwrap();
    let out = c.write_now(RecordKey::page(p), 4, b"YYYY").unwrap();
    assert!(matches!(out, ReserveOutcome::Reserved { .. }), "{out:?}");
    let readback = c.read_record_payload(RecordKey::page(p));
    assert_eq!(readback.as_deref(), Some(&b"YYYY"[..]));
}

#[test]
fn attack_restore_structural_tokens_must_be_contiguous() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let keys: Vec<BlockKey> = (0..6).map(|i| BlockKey(0x100 + i)).collect();
    let mut parent = None;
    for (i, k) in keys.iter().enumerate() {
        c.put_page(*k, parent, i as u32, "L").unwrap();
        c.set_gpu_slot(*k, None);
        assert!(c.spill_page(*k, 4));
        parent = Some(*k);
    }
    let (st, err) = c.put_snap(keys[5], keys[5], 5, "L", 4, SnapTier::Reply);
    assert_eq!(st, super::kvcore::publish::PutStatus::Durable, "{err:?}");
    let (st, err) = c.put_snap(keys[2], keys[2], 2, "L", 4, SnapTier::Reply);
    assert_eq!(st, super::kvcore::publish::PutStatus::Durable, "{err:?}");
    c.tree.node_mut(keys[3]).unwrap().loc.disk = None;
    let rep = c.restore(&keys);
    assert_eq!(rep.first_unmatched_page_idx, Some(3), "{rep:?}");
    assert_eq!(rep.deepest_matching_page_idx, Some(2), "{rep:?}");
    assert_eq!(rep.structural_tokens, 3 * PAGE_TOKENS, "{rep:?}");
    assert_eq!(rep.effective_tokens, 3 * PAGE_TOKENS, "{rep:?}");
}

#[test]
fn attack_sync_from_core_must_keep_incoming_drops_separate_from_evictions() {
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0xABCD,
        1 << 20,
        None,
    )
    .unwrap();
    let m = CoreMetrics {
        evictions_by_reason: vec![(DropReason::EvictedCap, 5), (DropReason::EvictedLowSpace, 3)],
        rejects_by_reason: vec![
            ("cap_full_no_safe_victim".to_string(), 2),
            ("low_space_unwinnable".to_string(), 1),
        ],
        ..Default::default()
    };
    let s = tier.sync_from_core(&m);
    assert_eq!(s.evictions_by_reason.total(), 8, "{:?}", s.evictions_by_reason);
    assert_eq!(s.drop_counts.total(), 3, "{:?}", s.drop_counts);
    assert_eq!(s.dropped, 3);
    assert_eq!(s.evictions, 8);

    // Exact kind split and reason mapping (no unknown->oversize).
    let m2 = CoreMetrics {
        evictions_by_reason: vec![(DropReason::EvictedCap, 2), (DropReason::WriteFailed, 1)],
        evictions_by_reason_kind: vec![
            (DropReason::EvictedCap, RecordKind::Page, 1),
            (DropReason::EvictedCap, RecordKind::Snap, 1),
            (DropReason::WriteFailed, RecordKind::SwaTail, 1),
        ],
        rejects_by_reason: vec![
            ("cap_full_no_safe_victim".to_string(), 1),
            ("missing_dependency_closure".to_string(), 1),
            ("low_space_unwinnable".to_string(), 1),
            ("oversize".to_string(), 1),
            ("weird_label".to_string(), 1),
        ],
        rejects_by_reason_kind: vec![
            ("cap_full_no_safe_victim".to_string(), RecordKind::Page, 1),
            ("missing_dependency_closure".to_string(), RecordKind::Snap, 1),
            ("low_space_unwinnable".to_string(), RecordKind::Page, 1),
            ("oversize".to_string(), RecordKind::Snap, 1),
            ("weird_label".to_string(), RecordKind::Page, 1),
        ],
        ..Default::default()
    };
    let s2 = tier.sync_from_core(&m2);
    assert_eq!(s2.evictions_by_reason.get(super::tier::DiskDropReason::CapFull, false), 1);
    assert_eq!(s2.evictions_by_reason.get(super::tier::DiskDropReason::CapFull, true), 1);
    assert_eq!(s2.evictions_by_reason.get(super::tier::DiskDropReason::IoError, false), 1);
    assert_eq!(s2.drop_counts.get(super::tier::DiskDropReason::CapFull, false), 1);
    assert_eq!(s2.drop_counts.get(super::tier::DiskDropReason::CapFull, true), 1);
    assert_eq!(s2.drop_counts.get(super::tier::DiskDropReason::LowSpace, false), 1);
    assert_eq!(s2.drop_counts.get(super::tier::DiskDropReason::Oversize, true), 1);
    assert_eq!(s2.drop_counts.get(super::tier::DiskDropReason::Unknown, false), 1);
    assert_eq!(s2.dropped, 5);
    assert_eq!(s2.evictions, 3);
}

#[test]
fn attack_snapshot_tail_upgrade_must_persist_tail_dependency() {
    let dir = tempfile::tempdir().unwrap();
    let snap_key = BlockKey(0x9001);
    let tail_key;
    {
        let mut c = open(dir.path(), 100_000);
        let p0 = BlockKey(0x10);
        tail_key = c.ns.tail_key(
            super::kvcore::components::ComponentKind::Draft.as_u8(),
            p0,
            0,
            1,
        );
        c.put_page(p0, None, 0, "L").unwrap();
        c.pin_page(p0);
        assert!(c.spill_page(p0, 4));
        let (st, err) = c.put_snap(snap_key, p0, 0, "L", 8, SnapTier::Reply);
        assert_eq!(st, super::kvcore::publish::PutStatus::Durable, "{err:?}");
        c.unpin_page(p0);
        c.tails.insert(tail_key, TailRecord {
            key: tail_key, kind: RecordKind::DraftTail, anchor_page: p0,
            range_start: 0, range_end: 1, lineage: "L".into(), token_end: 128,
            bytes: 4, loc: Loc { gpu: None, ram: true, disk: None },
            pins: 0, lease: 0, touch: 1, drop: None,
        });
        c.store_mem_payload(RecordKey::new(RecordKind::DraftTail, tail_key), std::sync::Arc::from(&b"tail"[..]));
        assert!(c.attach_tail_to_snap(snap_key, tail_key));
        let out = c.write_now(RecordKey::new(RecordKind::DraftTail, tail_key), 4, b"tail").unwrap();
        assert!(matches!(out, ReserveOutcome::Reserved { .. }), "{out:?}");
    }
    let c2 = open(dir.path(), 100_000);
    let snap = c2.snapped(snap_key).expect("snapshot survives");
    assert!(
        snap.tail_deps.contains(&tail_key),
        "tail dependency attached after snapshot admission must survive restart: {:?}",
        snap.tail_deps
    );
    assert!(c2.tail(tail_key).is_some(), "tail payload record recovered");
}

#[test]
fn attack_namespace_lock_blocks_second_open_until_drop() {
    let dir = tempfile::tempdir().unwrap();
    let first = open(dir.path(), 100_000);
    let err = CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(100_000))
        .err()
        .expect("second open of same namespace must fail");
    let msg = format!("{err:#}");
    assert!(msg.contains("locked"), "clear contention error expected: {msg}");
    assert!(msg.contains(&dir.path().display().to_string()), "{msg}");
    let lock_path = dir.path().join(super::namespace_lock::NAMESPACE_LOCK_NAME);
    assert!(lock_path.exists(), "lock file exists for owner lifetime");
    drop(first);
    let third = CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(100_000))
        .expect("lock released on drop");
    drop(third);
}

const LOCK_CHILD_ENV: &str = "GLIMMER_TEST_KVCORE_LOCK_CHILD";

#[test]
fn namespace_lock_child_holds_core() {
    let Ok(root) = std::env::var(LOCK_CHILD_ENV) else {
        return;
    };
    let dir = Path::new(&root);
    let _c = open(dir, 100_000);
    std::fs::write(dir.join("child.ready"), b"locked").unwrap();
    let release = dir.join("child.release");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !release.exists() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

#[test]
fn attack_cross_process_namespace_lock_blocks_second_open() {
    let dir = tempfile::tempdir().unwrap();
    let ready = dir.path().join("child.ready");
    let release = dir.path().join("child.release");
    let exe = std::env::current_exe().expect("test exe");
    let mut child = std::process::Command::new(exe)
        .arg("namespace_lock_child_holds_core")
        .arg("--nocapture")
        .env(LOCK_CHILD_ENV, dir.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn lock child");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !ready.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("lock child exited early: {status}");
        }
        assert!(std::time::Instant::now() < deadline, "timed out waiting for child lock");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let err = CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(100_000))
        .err()
        .expect("cross-process namespace lock must block second open");
    assert!(format!("{err:#}").contains("locked"), "{err:#}");
    std::fs::write(&release, b"release").unwrap();
    let status = child.wait().expect("wait child");
    assert!(status.success(), "{status}");
    let _ok = open(dir.path(), 100_000);
}

fn adapter_disk_kv() -> PagedKvPool {
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    PagedKvPool {
        n_global_layers: 1,
        n_swa_layers: 1,
        swa_kv_type: SwaKvType::Q8_0,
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
fn attack_adapter_cap_eviction_trace_runs_through_production_adapter() {
    let page_bytes = 40960usize;
    let dir = tempfile::tempdir().unwrap();
    let cap = 1_050_000u64;
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x9999_1111,
        cap,
        None,
    )
    .unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        64,
        page_bytes,
        0,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    assert_eq!(rkv.core().config().page_disk_hint, page_bytes as u64);
    let mut kv = adapter_disk_kv();
    let tokens_a: Vec<u32> = (1..=3072).collect();
    let page_tbl: Vec<i32> = (0..24).collect();
    // Mid checkpoint at page 11 (1536 tokens).
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens_a[..1536],
        &page_tbl[..12],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    // Full A checkpoint at page 23 (3072 tokens).
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens_a,
        &page_tbl[..24],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    let keys_a = rkv.chained_page_keys(&tokens_a);
    let mid_key = rkv
        .core()
        .snaps
        .values()
        .find(|s| s.anchor_page == keys_a[11])
        .expect("mid snapshot admitted")
        .key;
    let deep_key = rkv
        .core()
        .snaps
        .values()
        .find(|s| s.anchor_page == keys_a[23])
        .expect("deep snapshot admitted")
        .key;
    assert_ne!(mid_key, keys_a[11], "snapshot keys use NamespaceKey::snap_key");
    {
        let m = rkv.core_mut();
        let mid = m.snaps.get_mut(&mid_key).expect("mid snapshot admitted");
        mid.touch = 300;
        mid.lineage = "A_hot".to_string();
        let deep = m.snaps.get_mut(&deep_key).expect("deep snapshot admitted");
        deep.touch = 1;
        deep.lineage = "A_cold".to_string();
    }
    // Tail-only paged blocks dedup across overlapping snapshots (mid keeps
    // logical 0..23, deep adds 24..47; no whole-ring blob).
    assert_eq!(rkv.core().tails.len(), 48, "expected per-page SWA tails only");
    assert!(rkv.core().tails.values().all(|t| t.bytes == 8));
    // New pages of the deep checkpoint are released from GPU so the deep
    // checkpoint closure lives only on disk; cap pressure can evict it.
    for key in &keys_a[12..24] {
        rkv.core_mut().set_gpu_slot(*key, None);
    }
    // Lower the configured cap (same scaled #22 pressure step as the core
    // regression) so A_cold no longer fits while A_hot + worker do.
    rkv.core_mut().cfg.cap_bytes = 700_000;
    // Worker prompt with a different root (4 pages) under the reduced cap.
    let tokens_w: Vec<u32> = (10_001..=10_512).collect();
    let page_tbl_w: Vec<i32> = (24..28).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens_w,
        &page_tbl_w,
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    assert!(rkv.core().snapped(deep_key).is_none(), "deep cold snapshot must be cap-evicted");
    assert!(rkv.core().snapped(mid_key).is_some(), "hot mid snapshot must survive");
    let mut prompt_a = tokens_a.clone();
    prompt_a.extend(20_001..20_257);
    let out = rkv
        .match_and_restore(&mut kv, None, &prompt_a, 0, 0, std::ptr::null_mut())
        .unwrap();
    let rep = &out.report;
    assert_eq!(out.matched_tokens, 1536, "{rep:?}");
    assert_eq!(rep.reason, "ok_after_fallback", "{rep:?}");
    assert_eq!(rep.effective_tokens, 1536, "{rep:?}");
    assert_eq!(rep.first_unmatched_page_idx, Some(12), "{rep:?}");
    assert_eq!(rep.first_unmatched_token_pos, Some(12 * 128), "{rep:?}");
    assert_eq!(rep.deepest_matching_page_idx, Some(11), "{rep:?}");
    assert_eq!(rep.deepest_usable_page_idx, Some(11), "{rep:?}");
    assert_eq!(rep.structural_stop_reason, Some("evicted_cap"), "{rep:?}");
    assert_eq!(rep.structural_stop_drop_reason, Some("evicted_cap"), "{rep:?}");
    assert!(rep.eviction_id.is_some(), "{rep:?}");
    assert!(rep.retries >= 1, "{rep:?}");
    let m = rkv.metrics();
    assert!(
        m.evictions_by_reason
            .iter()
            .any(|(r, n)| *r == DropReason::EvictedCap && *n > 0),
        "{m:?}"
    );
    let stats = rkv.disk_stats().expect("stats");
    assert!(stats.evictions_by_reason.total() > 0);
    assert!(stats.evictions_by_reason.get(super::tier::DiskDropReason::CapFull, false) > 0
        || stats.evictions_by_reason.get(super::tier::DiskDropReason::CapFull, true) > 0);
}

#[test]
fn attack_core_generated_rejects_track_page_and_snap_kinds() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 20);
    // Oversize page write (incoming reject, kind page).
    let p = BlockKey(0x3301);
    c.put_page(p, None, 0, "L").unwrap();
    c.pin_page(p);
    let out = c.write_now(RecordKey::page(p), 50, &[7u8; 50]).unwrap();
    assert!(matches!(out, ReserveOutcome::Rejected(WriteReject::Oversize)), "{out:?}");
    // Snapshot admission precheck reject (kind snap).
    let (st, err) = c.put_snap(BlockKey(0x3302), p, 0, "L", 50, SnapTier::Reply);
    assert!(matches!(st, super::kvcore::publish::PutStatus::Rejected), "{err:?}");
    let m = c.metrics_snapshot();
    assert!(m.rejects_by_reason_kind.iter().any(|(r, k, n)|
        r == "oversize" && *k == RecordKind::Page && *n == 1), "{:?}", m.rejects_by_reason_kind);
    assert!(m.rejects_by_reason_kind.iter().any(|(r, k, n)|
        r == "missing_dependency_closure" && *k == RecordKind::Snap && *n == 1),
        "{:?}", m.rejects_by_reason_kind);
    let td = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        td.path(),
        0x3303,
        1 << 20,
        None,
    )
    .unwrap();
    let stats = tier.sync_from_core(&m);
    assert_eq!(stats.drop_counts.get(super::tier::DiskDropReason::Oversize, false), 1);
    assert_eq!(stats.drop_counts.get(super::tier::DiskDropReason::CapFull, true), 1);
    assert_eq!(stats.dropped, 2);
    assert_eq!(stats.evictions, 0, "rejects must not be reported as evictions");
    c.unpin_page(p);
}
