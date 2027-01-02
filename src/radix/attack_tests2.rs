//! Second hostile CPU-only attack pass: new regressions + additional
//! invariant, key, lock and recovery probes against the updated rewrite.

use super::kvcore::components::{ComponentKind, WindowRule};
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::publish::PutStatus;
use super::kvcore::records::*;
use super::kvcore::tail::TailRule;
use super::{RadixKvManager, SnapTier};
use crate::engine::{PagedKvPool, SwaKvType};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn ns() -> NamespaceKey {
    let mut n = NamespaceKey::new(0x1234_5678_9abc_def0_u128, 1, 0, 1);
    n.page_tokens = PAGE_TOKENS as u16;
    n
}

fn open(path: &Path, cap: u64) -> CacheStateMachine {
    CacheStateMachine::from_fs(path, ns(), CoreConfig::new(cap)).unwrap()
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
fn attack_evict_asset_must_not_evict_snapshot_referenced_tail() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let p = BlockKey(0x4101);
    c.put_page(p, None, 0, "L").unwrap();
    c.pin_page(p);
    assert!(c.spill_page(p, 4));
    c.unpin_page(p);
    let t = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            p,
            0,
            1,
            64,
            Arc::from(&b"tail"[..]),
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
            Arc::from(&b"tail2"[..]),
        )
        .unwrap();
    assert!(c.spill_tail_block(u, 5));
    let snap = BlockKey(0x4102);
    let (st, err) = c.put_snap_with_tails(
        snap,
        p,
        0,
        "L",
        8,
        SnapTier::Reply,
        vec![t, u],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    assert!(c.snapped(snap).is_some());

    // A tail referenced by a retained snapshot is part of that snapshot's
    // dependency closure and must not be evictable as an orphan.
    let evicted = c
        .evict_asset(RecordKey::new(RecordKind::SwaTail, t), DropReason::Explicit)
        .unwrap();
    assert!(!evicted, "snapshot-referenced tail was evicted");
    assert!(c.tail(t).is_some(), "snapshot tail dep disappeared");
    c.check_invariants().unwrap();
}

#[test]
fn attack_adapter_rejected_snapshot_must_not_destroy_shared_tails() {
    let page_bytes = 40960usize;
    let dir = tempfile::tempdir().unwrap();
    // A (1024 tok) closure ~= 8*40960 + 16*8 + 16 = 327,824 bytes; fits.
    // B (1536 tok) closure ~= 12*40960 + 24*8 + 16 + A(16) = 491,744; must
    // be rejected at the same cap.
    let cap = 400_000u64;
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x9999_2222,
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
    let mut kv = adapter_disk_kv();
    let tokens_a: Vec<u32> = (1..=1024).collect();
    let page_tbl: Vec<i32> = (0..16).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens_a,
        &page_tbl[..8],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    let keys_a = rkv.chained_page_keys(&tokens_a);
    let snap_a = rkv
        .core()
        .snaps
        .values()
        .find(|s| s.anchor_page == keys_a[7] && s.token_end == 1024)
        .expect("A snapshot admitted")
        .key;
    assert_eq!(rkv.core().tails.len(), 16, "A has 16 paged SWA tails");
    rkv.core_mut().pin_snap(snap_a);

    let tokens_b: Vec<u32> = (1..=1536).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens_b,
        &page_tbl[..12],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();

    assert_eq!(
        rkv.core().snaps.len(),
        1,
        "B snapshot should have been rejected by cap precheck"
    );
    assert!(rkv.core().snapped(snap_a).is_some(), "A must survive");
    let deps: Vec<BlockKey> = rkv
        .core()
        .snapped(snap_a)
        .unwrap()
        .tail_deps
        .clone();
    assert_eq!(deps.len(), 16);
    let missing: Vec<BlockKey> = deps
        .iter()
        .copied()
        .filter(|t| rkv.core().tail(*t).is_none())
        .collect();
    assert!(
        missing.is_empty(),
        "rejected B cleanup deleted {} of A's shared tail deps: {missing:?}",
        missing.len()
    );
    rkv.core().check_invariants().unwrap();
}

#[test]
fn attack_put_snap_existing_must_not_mutate_on_rejected_update() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let p = BlockKey(0x4201);
    c.put_page(p, None, 0, "L").unwrap();
    c.pin_page(p);
    assert!(c.spill_page(p, 4));
    c.unpin_page(p);
    let snap = BlockKey(0x4202);
    let (st, err) = c.put_snap(snap, p, 0, "L", 8, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");

    // Re-admit the same snapshot key with a nonexistent tail dependency.
    // The update must be rejected/no-op and the existing durable snapshot
    // must keep its old closure.
    let missing_tail = BlockKey(0xDEAD_BEEF);
    let (st, err) = c.put_snap_with_tails(
        snap,
        p,
        0,
        "L",
        16,
        SnapTier::Turn,
        vec![missing_tail],
    );
    let s = c.snapped(snap).expect("existing snapshot must remain");
    assert_eq!(
        s.tail_deps,
        Vec::<BlockKey>::new(),
        "rejected/duplicate update mutated existing tail_deps: {:?} (status={st:?}, err={err:?})",
        s.tail_deps
    );
    assert_eq!(s.bytes, 8, "rejected/duplicate update mutated bytes");
    c.check_invariants().unwrap();
    let rep = c.restore(&[p]);
    assert_eq!(rep.selected, Some(snap), "{rep:?}");
    assert_eq!(rep.final_reason, "ok", "{rep:?}");
}

#[test]
fn attack_namespace_key_isolation_chaining_and_dedup() {
    let base = {
        let mut n = ns();
        n.lora_fp = 0x11;
        n.mm_fp = 0x22;
        n
    };
    let variants: Vec<NamespaceKey> = {
        let mut v = Vec::new();
        let mut m = base.clone();
        m.model_rev += 1;
        v.push(m);
        let mut m = base.clone();
        m.tokenizer_rev += 1;
        v.push(m);
        let mut m = base.clone();
        m.layout_fp ^= 1;
        v.push(m);
        let mut m = base.clone();
        m.kv_quant += 1;
        v.push(m);
        let mut m = base.clone();
        m.page_tokens = 64;
        v.push(m);
        let mut m = base.clone();
        m.rank += 1;
        v.push(m);
        let mut m = base.clone();
        m.world += 1;
        v.push(m);
        let mut m = base.clone();
        m.salt += 1;
        v.push(m);
        let mut m = base.clone();
        m.lora_fp ^= 1;
        v.push(m);
        let mut m = base.clone();
        m.mm_fp ^= 1;
        v.push(m);
        v
    };
    let anchor = BlockKey(0x5001);
    let bp = base.page_key(None, 0, &[1, 2, 3, 4]);
    let bt = base.tail_key(ComponentKind::Swa.as_u8(), anchor, 2, 3);
    let bs = base.snap_key(anchor, 512, 0);
    for (i, m) in variants.iter().enumerate() {
        assert_ne!(m.fingerprint(), base.fingerprint(), "field variant {i} not in fingerprint");
        assert_ne!(m.page_key(None, 0, &[1, 2, 3, 4]), bp, "page key variant {i}");
        assert_ne!(
            m.tail_key(ComponentKind::Swa.as_u8(), anchor, 2, 3),
            bt,
            "tail key variant {i}"
        );
        assert_ne!(m.snap_key(anchor, 512, 0), bs, "snap key variant {i}");
    }
    // Chaining / dedup determinism and parent binding.
    let p0 = base.page_key(None, 0, &[10; 128]);
    let p1 = base.page_key(Some(p0), 1, &[11; 128]);
    assert_eq!(p1, base.page_key(Some(p0), 1, &[11; 128]));
    assert_ne!(p1, base.page_key(None, 1, &[11; 128]));
    assert_ne!(p1, base.page_key(Some(p0), 2, &[11; 128]));
    assert_ne!(base.page_key(Some(BlockKey(0x99)), 1, &[11; 128]), p1);
    // Tail key binds component, anchor, start and end range.
    assert_ne!(
        base.tail_key(ComponentKind::Draft.as_u8(), anchor, 2, 3),
        bt
    );
    assert_ne!(base.tail_key(ComponentKind::Swa.as_u8(), BlockKey(0x5002), 2, 3), bt);
    assert_ne!(base.tail_key(ComponentKind::Swa.as_u8(), anchor, 1, 3), bt);
    assert_ne!(base.tail_key(ComponentKind::Swa.as_u8(), anchor, 2, 4), bt);
    // Snap key binds anchor, token_end and tier.
    assert_ne!(base.snap_key(BlockKey(0x5002), 512, 0), bs);
    assert_ne!(base.snap_key(anchor, 1024, 0), bs);
    assert_ne!(base.snap_key(anchor, 512, 1), bs);
    // Identical input dedups to one key.
    assert_eq!(base.snap_key(anchor, 512, 0), bs);

    // Adapter mapping: chained_page_keys uses the same 128-bit namespace and
    // binds parent + exact full-page tokens; partial trailing tokens are
    // intentionally ignored for the full-page chain.
    let rkv = RadixKvManager::new_with_tiers(8, 128, 0, None, std::ptr::null_mut()).unwrap();
    let a: Vec<u32> = (1..=300).collect();
    let mut b = a.clone();
    b[292] ^= 1; // only in the partial tail page
    let ka = rkv.chained_page_keys(&a);
    let kb = rkv.chained_page_keys(&b);
    assert_eq!(ka.len(), 2, "only full 128-token pages in chained page chain");
    assert_eq!(ka, kb, "partial tail must not alter full pages");
    let mut c = a;
    c[10] ^= 1;
    let kc = rkv.chained_page_keys(&c);
    assert_ne!(ka[0], kc[0]);
    assert_ne!(ka[1], kc[1], "changing parent must change child key");
    // Snapshot key must not equal a raw page key even when anchor equals it.
    assert_ne!(rkv.snap_key_for(ka[1], 256, SnapTier::Reply), ka[1]);
    // Same key for repeated inserts.
    assert_eq!(rkv.snap_key_for(ka[1], 256, SnapTier::Reply), rkv.snap_key_for(ka[1], 256, SnapTier::Reply));
}

#[test]
fn attack_adapter_restart_restores_paged_tails_and_dedups_shared_blocks() {
    let page_bytes = 40960usize;
    let cap = 1_200_000u64;
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x9999_3333,
        cap,
        None,
    )
    .unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        64,
        page_bytes,
        0,
        Some((tier.clone(), Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.enable_test_capture();
    let mut kv = adapter_disk_kv();
    let tokens: Vec<u32> = (1..=1024).collect();
    let page_tbl: Vec<i32> = (0..8).collect();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens[..512],
        &page_tbl[..4],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv.insert_prefix(
        &mut kv,
        None,
        &tokens,
        &page_tbl[..8],
        0,
        0,
        None,
        std::ptr::null_mut(),
    )
    .unwrap();
    assert_eq!(rkv.core().tails.len(), 16, "8 shared + 8 new paged tails");
    assert_eq!(rkv.core().snaps.len(), 2);
    rkv.core().check_invariants().unwrap();
    // Warm adapter restore works before restart (pages GPU-resident, dummy
    // null CUDA stream skips copies).
    let mut prompt = tokens.clone();
    prompt.extend(50_001..50_033);
    let out = rkv
        .match_and_restore(&mut kv, None, &prompt, 0, 0, std::ptr::null_mut())
        .unwrap();
    assert_eq!(out.matched_tokens, 1024, "report {:?}", out.report);
    assert_eq!(out.report.reason, "ok", "report {:?}", out.report);
    assert_eq!(out.report.initial_structural_tokens, 1024);
    drop(rkv);

    // Fresh manager after restart reloads durable tails/snapshots from SQLite.
    // Core restore validates the durable paged tails + full chain; the GPU
    // adapter copy path for disk pages needs a real CUDA stream (GPU-only).
    let mut rkv2 = RadixKvManager::new_with_tiers(
        64,
        page_bytes,
        0,
        Some((tier, Vec::new(), Vec::new())),
        std::ptr::null_mut(),
    )
    .unwrap();
    rkv2.core().check_invariants().unwrap();
    assert_eq!(rkv2.core().tails.len(), 16, "paged tails recovered after restart");
    assert_eq!(rkv2.core().snaps.len(), 2, "snapshots recovered after restart");
    let keys = rkv2.chained_page_keys(&tokens);
    let rep = rkv2.core_mut().restore(&keys);
    assert_eq!(rep.final_reason, "ok", "core restore report {rep:?}");
    assert!(rep.selected.is_some(), "core restore selected {rep:?}");
    assert_eq!(rep.effective_tokens, 1024, "{rep:?}");
    assert_eq!(rep.tail_blocks_needed, 16, "{rep:?}");
    rkv2.core().check_invariants().unwrap();
}

#[test]
fn attack_orphan_spilled_tails_are_swept_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    {
        let mut c = open(dir.path(), 100_000);
        let p = BlockKey(0x4301);
        c.put_page(p, None, 0, "L").unwrap();
        c.pin_page(p);
        assert!(c.spill_page(p, 4));
        let t = c
            .insert_tail_payload_block(
                ComponentKind::Swa,
                p,
                0,
                1,
                128,
                Arc::from(&b"orphan-tail"[..]),
            )
            .unwrap();
        assert!(c.spill_tail_block(t, 11));
        c.unpin_page(p);
        // Crash before any snapshot references p/t (orphan durable spill).
    }
    let c2 = open(dir.path(), 100_000);
    assert!(c2.tails.is_empty(), "orphan spilled tails must be swept");
    assert!(c2.snaps.is_empty());
    assert_eq!(c2.used_bytes(), 0, "orphan pages/tails swept from ledger");
    c2.check_invariants().unwrap();
}

#[test]
fn attack_gpu_capture_rejects_null_stream_pointer_and_propagates_adapter_error() {
    let mut kv = adapter_disk_kv();
    let err = super::blocks::capture_gpu_page_public(&kv, 0, 40960, std::ptr::null_mut())
        .unwrap_err();
    assert!(err.to_string().contains("null CUDA stream"), "{err:#}");
    let fake_stream = std::ptr::dangling_mut::<std::ffi::c_void>();
    let err = super::blocks::capture_gpu_page_public(&kv, 0, 40960, fake_stream).unwrap_err();
    assert!(err.to_string().contains("null GPU pool pointer"), "{err:#}");
    // A bound-looking pool with a null stream must fail insert_prefix loudly
    // and never publish a zeroed page payload.
    kv.global_pool.bytes = 40960;
    let tokens: Vec<u32> = (1..=512).collect();
    let page_tbl: Vec<i32> = (0..4).collect();
    let mut rkv = RadixKvManager::new_with_tiers(8, 128, 0, None, std::ptr::null_mut()).unwrap();
    let err = rkv
        .insert_prefix(
            &mut kv,
            None,
            &tokens,
            &page_tbl,
            0,
            0,
            None,
            std::ptr::null_mut(),
        )
        .unwrap_err();
    assert!(err.to_string().contains("null CUDA stream"), "{err:#}");
    assert_eq!(rkv.core().snaps.len(), 0, "failed capture must not admit snapshot");
}

#[test]
fn attack_swa_adapter_capture_range_must_match_core_prune_rule() {
    let token_end = 2128usize; // just past 33*64 ring coverage, 16-token aligned
    let adapter = super::tail_blocks::swa_reachable_range(token_end);
    let rule = TailRule::Swa(WindowRule::new(
        super::tail_blocks::SWA_RING_PAGES * super::tail_blocks::SWA_PAGE_TOKENS,
        super::tail_blocks::SWA_PAGE_TOKENS,
    ));
    let core = rule.reachable_range(token_end);
    let core = core.start as usize..core.end as usize;
    assert_eq!(
        adapter,
        core,
        "adapter SWA capture window {:?} disagrees with core prune rule {:?}",
        adapter,
        core
    );
}

#[test]
fn attack_tier_metrics_sync_idempotent() {
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x7777,
        1 << 20,
        None,
    )
    .unwrap();
    let m = CoreMetrics {
        evictions_by_reason: vec![(DropReason::EvictedCap, 2)],
        evictions_by_reason_kind: vec![(DropReason::EvictedCap, RecordKind::Page, 2)],
        rejects_by_reason: vec![("cap_full_no_safe_victim".into(), 3)],
        rejects_by_reason_kind: vec![("cap_full_no_safe_victim".into(), RecordKind::Page, 3)],
        ..Default::default()
    };
    let a = tier.sync_from_core(&m);
    let b = tier.sync_from_core(&m);
    assert_eq!(a.evictions, b.evictions);
    assert_eq!(a.dropped, b.dropped);
    assert_eq!(a.drop_counts.total(), 3);
    assert_eq!(a.evictions_by_reason.total(), 2);
}

const LOCK_KILL_CHILD_ENV: &str = "GLIMMER_TEST_KVCORE_LOCK_KILL_CHILD";

#[test]
fn namespace_lock_kill_child_holds() {
    let Ok(root) = std::env::var(LOCK_KILL_CHILD_ENV) else {
        return;
    };
    let dir = Path::new(&root);
    let _c = open(dir, 100_000);
    std::fs::write(dir.join("kill.ready"), b"locked").unwrap();
    loop {
        std::thread::sleep(Duration::from_millis(50));
    }
}

#[test]
fn attack_namespace_lock_kill_releases_os_lock() {
    let dir = tempfile::tempdir().unwrap();
    let ready = dir.path().join("kill.ready");
    let exe = std::env::current_exe().unwrap();
    let mut child = std::process::Command::new(exe)
        .arg("radix::attack_tests2::namespace_lock_kill_child_holds")
        .arg("--exact")
        .arg("--nocapture")
        .env(LOCK_KILL_CHILD_ENV, dir.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ready.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("kill child exited early: {status}");
        }
        assert!(Instant::now() < deadline, "timed out waiting for child lock");
        std::thread::sleep(Duration::from_millis(5));
    }
    child.kill().unwrap();
    let _ = child.wait();
    // OS lock is released by process teardown; reopen must succeed.
    let mut opened = None;
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        match CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(100_000)) {
            Ok(m) => {
                opened = Some(m);
                break;
            }
            Err(e) => {
                let msg = format!("{e:#}");
                assert!(msg.contains("locked"), "unexpected error after kill: {msg}");
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    let machine = opened.expect("lock must be released after process kill");
    drop(machine);
}

#[test]
fn attack_namespace_lock_stale_file_case_path_and_db_failure() {
    let dir = tempfile::tempdir().unwrap();
    // Pre-existing stale lock file must not block a fresh owner.
    std::fs::write(dir.path().join(super::namespace_lock::NAMESPACE_LOCK_NAME), b"stale").unwrap();
    let first = open(dir.path(), 100_000);
    // Windows case-variant path resolves to the same lock file.
    #[cfg(windows)]
    {
        let alt = dir.path().to_string_lossy().to_uppercase();
        let err = CacheStateMachine::from_fs(
            Path::new(&alt),
            ns(),
            CoreConfig::new(100_000),
        )
        .err()
        .expect("case-variant path must contend on the same namespace lock");
        assert!(format!("{err:#}").contains("locked"), "{err:#}");
    }
    drop(first);
    // Empty lock file persists after Drop (not unlinked); new open still works.
    assert!(dir
        .path()
        .join(super::namespace_lock::NAMESPACE_LOCK_NAME)
        .exists());

    // DB open failure must release the namespace lock.
    let dir2 = tempfile::tempdir().unwrap();
    let db_as_dir = dir2.path().join("kvmeta.sqlite3");
    std::fs::create_dir_all(&db_as_dir).unwrap();
    let failed = CacheStateMachine::from_fs(dir2.path(), ns(), CoreConfig::new(100_000));
    assert!(failed.is_err(), "opening DB over a directory must fail");
    std::fs::remove_dir_all(&db_as_dir).unwrap();
    let ok = CacheStateMachine::from_fs(dir2.path(), ns(), CoreConfig::new(100_000))
        .expect("lock must be released after DB open failure");
    drop(ok);
}
