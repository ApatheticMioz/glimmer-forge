//! SQLite metadata/file publication/recovery/fault-injection tests.

use super::super::files::{blob_path, crc32, FileOps, FsOps};
use super::super::keys::BlockKey;
use super::super::machine::{CacheStateMachine, FixedFreeSpace};
use super::super::publish::PutStatus;
use super::super::records::*;
use super::model_tests::{chain_key, open_cache, test_ns};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use xxhash_rust::xxh3::xxh3_128;

struct FaultOps {
    inner: FsOps,
    fail_publish: AtomicBool,
    fail_unlink: AtomicBool,
    transient_reads: AtomicUsize,
}

impl FaultOps {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: FsOps,
            fail_publish: AtomicBool::new(false),
            fail_unlink: AtomicBool::new(false),
            transient_reads: AtomicUsize::new(0),
        })
    }
}

impl FileOps for FaultOps {
    fn publish(&self, final_path: &Path, payload: &[u8]) -> std::io::Result<()> {
        if self.fail_publish.load(Ordering::SeqCst) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "injected publish failure",
            ));
        }
        self.inner.publish(final_path, payload)
    }

    fn read(&self, path: &Path) -> std::io::Result<Vec<u8>> {
        let n = self.transient_reads.load(Ordering::SeqCst);
        if n > 0 {
            self.transient_reads.fetch_sub(1, Ordering::SeqCst);
            return Err(std::io::Error::new(
                std::io::ErrorKind::WouldBlock,
                "injected transient read",
            ));
        }
        self.inner.read(path)
    }

    fn unlink(&self, path: &Path) -> std::io::Result<()> {
        if self.fail_unlink.load(Ordering::SeqCst) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "injected unlink failure",
            ));
        }
        self.inner.unlink(path)
    }
}

fn open_with_ops(
    dir: &Path,
    cap: u64,
    ops: Arc<FaultOps>,
) -> CacheStateMachine {
    CacheStateMachine::open(dir, test_ns(), CoreConfig::new(cap), ops).expect("open")
}

#[test]
fn db_pragmas_namespace_fingerprint_and_persistence() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = chain_key("dbp", 0);
    {
        let mut c = open_cache(dir.path(), 100);
        let mode: String = c
            .db
            .conn()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode.to_ascii_lowercase(), "wal");
        let sync: i64 = c
            .db
            .conn()
            .query_row("PRAGMA synchronous", [], |r| r.get(0))
            .unwrap();
        assert_eq!(sync, 2, "synchronous=FULL expected");
        c.put_page(p0, None, 0, "L").unwrap();
        c.pin_page(p0);
        assert!(c.spill_page(p0, 2));
        c.unpin_page(p0);
        assert_eq!(c.used_bytes(), 2);
    }
    // Wrong namespace fingerprint must fail loudly.
    let other_dir = tempfile::tempdir().unwrap();
    let mut other_ns = test_ns();
    other_ns.salt = 42;
    let err = CacheStateMachine::from_fs(
        dir.path(),
        other_ns,
        CoreConfig::new(100),
    );
    assert!(err.is_err(), "namespace mismatch must be rejected");
    let _ = other_dir;
    // Reopen same namespace: durable page survives (then GC drops orphan
    // page since no snapshot/pin persists; totals validated).
    let c2 = open_cache(dir.path(), 100);
    assert!(c2.is_ready());
    let rep = c2.recovery_report();
    assert!(rep.rows_loaded >= 1, "{rep:?}");
    assert_eq!(rep.writing_reset, 0);
    assert_eq!(c2.used_bytes(), 0);
    c2.check_invariants().unwrap();
}

#[test]
fn db_publish_crc_restore_missing_corrupt_reconciles_rows() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = chain_key("crc", 0);
    let mut c = open_cache(dir.path(), 100);
    c.put_page(p0, None, 0, "L").unwrap();
    c.set_gpu_slot(p0, None);
    let out = c
        .write_now(RecordKey::page(p0), 5, b"hello")
        .unwrap();
    let gen = match out {
        ReserveOutcome::Reserved { generation } => generation,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        c.write_now(RecordKey::page(p0), 5, b"hello").unwrap(),
        ReserveOutcome::Duplicate { generation: Some(gen) }
    );
    let (st, err) = c.put_snap(p0, p0, 0, "L", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    c.check_invariants().unwrap();
    // Corrupt payload with same length (checksum mismatch on restore read).
    let path = c.payload_path(RecordKind::Page, p0);
    std::fs::write(&path, b"HELLO").unwrap();
    let report = c.restore(&[p0]);
    assert!(report.selected.is_none(), "{report:?}");
    assert!(report.truncated, "{report:?}");
    assert_eq!(report.missing_asset, Some(RecordKey::page(p0)), "{report:?}");
    assert_eq!(report.drop_reason, Some(DropReason::Corrupt), "{report:?}");
    assert!(report
        .fallback_chain
        .iter()
        .any(|f| f.failure == Some(RestoreFailure::Corrupt)));
    // Row reconciled (deleted) and snapshot invalidated.
    assert!(!c.has_disk_slot(RecordKey::page(p0)));
    assert!(c.snapped(p0).is_none());
    assert_eq!(c.used_bytes(), 0);
    let snap_rows = c.db.load_snapshot().unwrap();
    assert!(snap_rows.rows.is_empty(), "{snap_rows:?}");
    c.check_invariants().unwrap();
    let _ = crc32(b"hello");
}

#[test]
fn db_missing_file_recovery_drops_row_and_orphan_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = chain_key("miss", 0);
    {
        let mut c = open_cache(dir.path(), 100);
        c.put_page(p0, None, 0, "L").unwrap();
        c.pin_page(p0);
        assert!(c.spill_page(p0, 2));
        let (st, err) = c.put_snap(p0, p0, 0, "L", 9, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        c.unpin_page(p0);
    }
    let p0_path = super::super::files::blob_path(dir.path(), RecordKind::Page, p0);
    std::fs::remove_file(&p0_path).unwrap();
    let c2 = open_cache(dir.path(), 100);
    let rep = c2.recovery_report();
    assert_eq!(rep.rows_dropped_missing_file, 1, "{rep:?}");
    assert!(rep.orphan_snaps >= 1, "{rep:?}");
    assert!(c2.snaps.is_empty());
    assert_eq!(c2.used_bytes(), 0);
    assert_eq!(
        c2.graves.get(&RecordKey::page(p0)).map(|g| g.reason),
        Some(DropReason::MissingFile)
    );
    c2.check_invariants().unwrap();
}

#[test]
fn db_startup_sweeps_tmp_orphans_and_repairs_totals() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = chain_key("sweep", 0);
    {
        let mut c = open_cache(dir.path(), 100);
        c.put_page(p0, None, 0, "L").unwrap();
        c.pin_page(p0);
        assert!(c.spill_page(p0, 2));
        let (st, err) = c.put_snap(p0, p0, 0, "L", 9, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        c.unpin_page(p0);
        // Corrupt totals to prove startup validates/recomputes from rows.
        c.db.conn()
            .execute(
                "UPDATE totals SET used_bytes = 999, reserved_bytes = 7 WHERE id = 1",
                [],
            )
            .unwrap();
    }
    let blob_root = dir.path().join("blobs");
    let tmp = blob_root.join("pages").join("ff").join(".stale.1.2.tmp");
    std::fs::create_dir_all(tmp.parent().unwrap()).unwrap();
    std::fs::write(&tmp, b"tmp").unwrap();
    let orphan = blob_path(dir.path(), RecordKind::Page, BlockKey(0xFEED));
    std::fs::create_dir_all(orphan.parent().unwrap()).unwrap();
    std::fs::write(&orphan, b"orphan").unwrap();
    let c2 = open_cache(dir.path(), 100);
    let rep = c2.recovery_report();
    assert!(rep.totals_repaired, "{rep:?}");
    assert!(rep.temp_removed >= 1, "{rep:?}");
    assert!(rep.orphan_files_removed >= 1, "{rep:?}");
    assert!(!tmp.exists());
    assert!(!orphan.exists());
    let (used, reserved) = c2.db.totals().unwrap();
    assert_eq!(used, c2.used_bytes());
    assert_eq!(reserved, 0);
    c2.check_invariants().unwrap();
}

#[test]
fn db_writing_reservation_crash_reset_and_publish_reserved() {
    let dir = tempfile::tempdir().unwrap();
    let p0 = chain_key("wr", 0);
    let snap_key = chain_key("wr_snap", 0);
    {
        let mut c = open_cache(dir.path(), 100);
        c.put_page(p0, None, 0, "L").unwrap();
        c.pin_page(p0);
        let outcome = c.reserve_write(RecordKey::page(p0), 4).unwrap();
        let gen = match outcome {
            ReserveOutcome::Reserved { generation } => generation,
            other => panic!("{other:?}"),
        };
        assert_eq!(c.pending_jobs(), 1);
        assert_eq!(c.reserved_bytes(), 4);
        assert_eq!(c.used_bytes(), 4);
        // Crash before publish/completion.
        drop(c);
        let mut c2 = open_cache(dir.path(), 100);
        let rep = c2.recovery_report();
        assert_eq!(rep.writing_reset, 1, "{rep:?}");
        assert_eq!(c2.pending_jobs(), 0);
        assert_eq!(c2.used_bytes(), 0);
        assert_eq!(c2.tree.len(), 0);
        c2.check_invariants().unwrap();
        // Rebuild and publish through reservation path.
        c2.put_page(p0, None, 0, "L").unwrap();
        c2.pin_page(p0);
        let outcome = c2.reserve_write(RecordKey::page(p0), 4).unwrap();
        let gen2 = match outcome {
            ReserveOutcome::Reserved { generation } => generation,
            other => panic!("{other:?}"),
        };
        assert!(gen2 > gen);
        // Wrong payload length fails completion and releases reservation once.
        assert!(!c2.publish_reserved(RecordKey::page(p0), gen2, b"xy").unwrap());
        assert_eq!(c2.pending_jobs(), 0);
        assert_eq!(c2.used_bytes(), 0);
        // Reserve again and publish correct payload.
        let gen3 = match c2.reserve_write(RecordKey::page(p0), 4).unwrap() {
            ReserveOutcome::Reserved { generation } => generation,
            other => panic!("{other:?}"),
        };
        assert!(c2.publish_reserved(RecordKey::page(p0), gen3, b"data").unwrap());
        assert_eq!(c2.pending_jobs(), 0);
        assert_eq!(c2.reserved_bytes(), 0);
        // Anchor a snapshot so the durable page survives recovery.
        c2.set_gpu_slot(p0, None);
        let (st, err) = c2.put_snap(snap_key, p0, 0, "L", 3, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
        c2.unpin_page(p0);
        c2.check_invariants().unwrap();
    }
    let mut c3 = open_cache(dir.path(), 100);
    let rep = c3.recovery_report();
    assert!(rep.rows_loaded >= 2, "{rep:?}");
    assert_eq!(c3.used_bytes(), 7);
    assert!(c3.snapped(snap_key).is_some());
    // Restored payload passes CRC validation on read.
    let report = c3.restore(&[p0]);
    assert_eq!(report.selected, Some(snap_key), "{report:?}");
    assert_eq!(report.final_reason, "ok", "{report:?}");
    c3.check_invariants().unwrap();
    // Complete_write ok on a reservation without a published file fails
    // cleanly and records WriteFailed.
    let p1 = chain_key("wr_bad", 0);
    c3.put_page(p1, None, 0, "L").unwrap();
    let gen = match c3.reserve_write(RecordKey::page(p1), 2).unwrap() {
        ReserveOutcome::Reserved { generation } => generation,
        other => panic!("{other:?}"),
    };
    assert!(!c3.complete_write(RecordKey::page(p1), gen, true).unwrap());
    assert_eq!(c3.pending_jobs(), 0);
    assert!(!c3.has_disk_slot(RecordKey::page(p1)));
    assert_eq!(
        c3.graves.get(&RecordKey::page(p1)).map(|g| g.reason),
        Some(DropReason::WriteFailed)
    );
}

#[test]
fn db_fault_injection_publish_unlink_and_transient_read() {
    let dir = tempfile::tempdir().unwrap();
    let ops = FaultOps::new();
    let p0 = chain_key("fault", 0);
    let mut c = open_with_ops(dir.path(), 100, ops.clone());
    c.put_page(p0, None, 0, "L").unwrap();
    c.set_gpu_slot(p0, None);
    ops.fail_publish.store(true, Ordering::SeqCst);
    let res = c.write_now(RecordKey::page(p0), 3, b"abc");
    assert!(res.is_err(), "publish fault must surface as error");
    assert_eq!(c.used_bytes(), 0);
    assert_eq!(c.pending_jobs(), 0);
    assert_eq!(c.metrics().write_failures, 1);
    assert!(c.db.load_snapshot().unwrap().rows.is_empty());
    c.check_invariants().unwrap();
    ops.fail_publish.store(false, Ordering::SeqCst);
    assert!(matches!(
        c.write_now(RecordKey::page(p0), 3, b"abc").unwrap(),
        ReserveOutcome::Reserved { .. }
    ));
    // Unlink failure leaves an orphan file but row/ledger are consistent.
    ops.fail_unlink.store(true, Ordering::SeqCst);
    assert!(c
        .evict_asset(RecordKey::page(p0), DropReason::Explicit)
        .unwrap());
    assert_eq!(c.used_bytes(), 0);
    let orphan_path = c.payload_path(RecordKind::Page, p0);
    assert!(orphan_path.is_file(), "failed unlink should leave orphan");
    drop(c);
    let c2 = open_with_ops(dir.path(), 100, ops);
    assert!(c2.recovery_report().orphan_files_removed >= 1);
    assert!(!orphan_path.exists());
    c2.check_invariants().unwrap();

    // Transient read is retried under the restore lease; persistent
    // transient reports transient_error without destroying the snapshot.
    let dir2 = tempfile::tempdir().unwrap();
    let ops2 = FaultOps::new();
    let p = chain_key("trans", 0);
    let snap_key = chain_key("trans_snap", 0);
    {
        let mut c = open_with_ops(dir2.path(), 100, ops2.clone());
        c.put_page(p, None, 0, "L").unwrap();
        c.set_gpu_slot(p, None);
        let payload = vec![7u8; 8];
        assert!(matches!(
            c.write_now(RecordKey::page(p), 8, &payload).unwrap(),
            ReserveOutcome::Reserved { .. }
        ));
        let (st, err) = c.put_snap(snap_key, p, 0, "L", 5, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    let mut c = open_with_ops(dir2.path(), 100, ops2.clone());
    // Snapshot + page rows are loaded from DB; page payload verified on read.
    ops2.transient_reads.store(1, Ordering::SeqCst);
    let ok = c.restore(&[p]);
    assert_eq!(ok.selected, Some(snap_key), "{ok:?}");
    assert_eq!(ok.final_reason, "ok", "{ok:?}");
    ops2.transient_reads.store(1000, Ordering::SeqCst);
    let bad = c.restore(&[p]);
    assert_eq!(bad.final_reason, "transient_error", "{bad:?}");
    assert!(bad.missing_asset.is_some(), "{bad:?}");
    assert!(c.snapped(snap_key).is_some(), "transient must not destroy snap");
    ops2.transient_reads.store(0, Ordering::SeqCst);
    let ok2 = c.restore(&[p]);
    assert_eq!(ok2.selected, Some(snap_key), "{ok2:?}");
    c.check_invariants().unwrap();
}

#[test]
fn db_low_space_reserve_and_attribution() {
    let dir = tempfile::tempdir().unwrap();
    let free = Arc::new(FixedFreeSpace::new(1000));
    let mut cfg = CoreConfig::new(100);
    cfg.min_free_bytes = 0;
    let mut c = CacheStateMachine::open_with_free_space(
        dir.path(),
        test_ns(),
        cfg,
        Arc::new(FsOps),
        free.clone(),
    )
    .unwrap();
    let p0 = chain_key("ls0", 0);
    c.put_page(p0, None, 0, "L").unwrap();
    assert!(c.spill_page(p0, 2));
    free.set(0);
    let p2 = chain_key("ls2", 0);
    c.put_page(p2, None, 0, "L").unwrap();
    c.pin_page(p2);
    assert!(c.spill_page(p2, 2));
    assert!(!c.has_disk_slot(RecordKey::page(p0)));
    assert!(c.has_disk_slot(RecordKey::page(p2)));
    let m = c.metrics();
    assert!(m
        .evictions_by_reason
        .iter()
        .any(|(r, n)| *r == DropReason::EvictedLowSpace && *n >= 1));
    assert_eq!(
        c.graves.get(&RecordKey::page(p0)).map(|g| g.reason),
        Some(DropReason::EvictedLowSpace)
    );
    c.check_invariants().unwrap();
    // Unwinnable low-space deficit rejects deterministically with no state
    // change (no partial victim application).
    free.set(0);
    let used_before = c.used_bytes();
    let p3 = chain_key("ls3", 0);
    c.put_page(p3, None, 0, "L").unwrap();
    c.pin_page(p3);
    let outcome = c
        .write_now(RecordKey::page(p3), 50, &[3u8; 50])
        .unwrap();
    assert!(matches!(
        outcome,
        ReserveOutcome::Rejected(WriteReject::LowSpaceUnwinnable)
    ));
    assert_eq!(c.used_bytes(), used_before);
    assert!(c.has_disk_slot(RecordKey::page(p2)));
    assert!(!c.has_disk_slot(RecordKey::page(p3)));
    assert!(c
        .metrics()
        .rejects_by_reason
        .iter()
        .any(|(r, _)| r == "low_space_unwinnable"));
    c.check_invariants().unwrap();
}

#[test]
fn db_lease_protects_closure_under_cap_pressure() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 20);
    let p0 = chain_key("lease", 0);
    let p1 = chain_key("lease", 1);
    let snap_key = chain_key("lease_snap", 0);
    c.put_page(p0, None, 0, "L").unwrap();
    c.put_page(p1, Some(p0), 1, "L").unwrap();
    c.pin_page(p0);
    c.pin_page(p1);
    assert!(c.spill_page(p0, 5));
    assert!(c.spill_page(p1, 5));
    let (st, err) = c.put_snap(snap_key, p1, 1, "L", 4, SnapTier::Reply);
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    c.unpin_page(p0);
    c.unpin_page(p1);
    assert_eq!(c.used_bytes(), 14);
    let lease = c.lease_snapshot(snap_key).unwrap().expect("lease");
    let p2 = chain_key("lease_new", 0);
    c.put_page(p2, None, 0, "L").unwrap();
    c.pin_page(p2);
    let rejected = c
        .write_now(RecordKey::page(p2), 8, &[9u8; 8])
        .unwrap();
    assert!(matches!(
        rejected,
        ReserveOutcome::Rejected(WriteReject::CapFullNoVictim)
    ));
    assert_eq!(c.used_bytes(), 14);
    assert!(c.has_disk_slot(RecordKey::page(p0)));
    assert!(c.has_disk_slot(RecordKey::snap(snap_key)));
    // Leased snapshot and closure pages cannot be evicted directly.
    assert!(!c
        .evict_asset(RecordKey::snap(snap_key), DropReason::Explicit)
        .unwrap());
    assert!(!c
        .evict_asset(RecordKey::page(p0), DropReason::Explicit)
        .unwrap());
    assert!(c.release_lease(lease));
    // After lease release explicit snapshot eviction frees its closure; the
    // new write then fits with no orphan pages.
    assert!(c
        .evict_asset(RecordKey::snap(snap_key), DropReason::Explicit)
        .unwrap());
    assert!(!c.has_disk_slot(RecordKey::snap(snap_key)));
    assert!(!c.has_disk_slot(RecordKey::page(p0)));
    assert_eq!(c.used_bytes(), 0);
    let ok = c
        .write_now(RecordKey::page(p2), 8, &[9u8; 8])
        .unwrap();
    assert!(matches!(ok, ReserveOutcome::Reserved { .. }), "{ok:?}");
    assert!(c.has_disk_slot(RecordKey::page(p2)));
    c.check_invariants().unwrap();
}

#[test]
fn db_snapshot_admission_requires_durable_closure() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open_cache(dir.path(), 3);
    let p0 = chain_key("adm", 0);
    c.put_page(p0, None, 0, "L").unwrap();
    // Page (2 bytes) cannot be spilled under cap 3 together with snap (5).
    let p1 = chain_key("adm", 1);
    c.put_page(p1, Some(p0), 1, "L").unwrap();
    c.pin_page(p0);
    c.pin_page(p1);
    let (st, err) = c.put_snap(p1, p1, 1, "L", 5, SnapTier::Reply);
    assert_eq!(st, PutStatus::Rejected);
    assert_eq!(err.as_deref(), Some("missing_dependency_closure"));
    assert!(c.snapped(p1).is_none());
    c.unpin_page(p0);
    c.unpin_page(p1);
    let _ = c.gc_orphans_now(DropReason::Explicit);
    assert_eq!(c.used_bytes(), 0);
    c.check_invariants().unwrap();
    // Direct snap write with no durable page closure (GPU source only) is
    // rejected too: durable closure must already exist on disk.
    c.set_gpu_slot(p0, Some(1));
    let snap_key = BlockKey(xxh3_128(b"adm_snap"));
    c.snaps.insert(
        snap_key,
        SnapRecord {
            key: snap_key,
            anchor_page: p0,
            block_idx: 0,
            token_end: 128,
            lineage: "L".into(),
            tier: SnapTier::Reply,
            bytes: 5,
            tail_deps: vec![],
            closure_mask: 0,
            loc: Loc { gpu: None, ram: true, disk: None },
            pins: 0,
            lease: 0,
            touch: 1,
            drop: None,
        },
    );
    let out = c.write_now(RecordKey::snap(snap_key), 5, b"12345").unwrap();
    assert!(matches!(out, ReserveOutcome::Rejected(_)), "{out:?}");
    c.check_invariants().unwrap();
}
