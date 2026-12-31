//! Warm-reconcile, scan-failure, purge, locking, journal-compaction tests for
//! the persistent disk-KV index. Kept out of `disk_index_tests.rs` so every
//! test file stays under the 1,000-line hygiene limit.

use super::*;
use crate::radix::disk_tier::{
    encode_header, fingerprint_hex, DiskKvTier, DiskRecordKind, FreeSpaceProvider, HEADER_LEN,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant, UNIX_EPOCH};

struct GenerousSpace;
impl FreeSpaceProvider for GenerousSpace {
    fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> {
        Some((u64::MAX / 2, 1u64 << 40))
    }
}

fn open_tier(
    root: &Path,
    fp: u128,
    max_bytes: u64,
) -> (DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>) {
    DiskKvTier::open_with_provider(root, fp, max_bytes, Arc::new(GenerousSpace)).unwrap()
}

fn ns_dir(root: &Path, fp: u128) -> PathBuf {
    root.join(fingerprint_hex(fp))
}
fn snapshot_file(root: &Path, fp: u128) -> PathBuf {
    ns_dir(root, fp).join(INDEX_SNAPSHOT_NAME)
}
fn journal_file(root: &Path, fp: u128) -> PathBuf {
    ns_dir(root, fp).join(INDEX_JOURNAL_NAME)
}
fn record_len(payload: usize) -> u64 {
    HEADER_LEN as u64 + payload as u64
}
fn wait_writes(tier: &DiskKvTier, n: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.writes.load(Ordering::SeqCst) < n {
        assert!(Instant::now() < deadline, "timed out waiting for disk writes");
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn reset_opens() {
    TEST_SCAN_RECORD_OPENS.with(|c| c.borrow().store(0, Ordering::SeqCst));
}
fn record_opens() -> u64 {
    TEST_SCAN_RECORD_OPENS.with(|c| c.borrow().load(Ordering::SeqCst))
}
fn write_record_file(path: &Path, header: [u8; HEADER_LEN], payload: &[u8]) {
    let mut bytes = header.to_vec();
    bytes.extend_from_slice(payload);
    fs::write(path, bytes).unwrap();
}
fn set_old_mtime(path: &Path) {
    fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(1_234))
        .unwrap();
}

#[test]
fn parse_record_name_rejects_noncanonical_aliases() {
    assert_eq!(
        parse_record_name("blk_0000000000000010.fgkv"),
        Some((0x10, DiskRecordKind::Page))
    );
    assert_eq!(
        parse_record_name("snp_abcdef0123456789.fgsnp"),
        Some((0xabcdef0123456789, DiskRecordKind::SwaSnap))
    );
    for alias in [
        "blk_000000000000001A.fgkv",
        "blk_ABCDEF0123456789.fgkv",
        "blk_+000000000000010.fgkv",
        "snp_ABCDEF0123456789.fgsnp",
        "blk_000000000000001.fgkv",
        "blk_0000000000000010.fgsnp",
        "blk_0000000000000010.fgkv.tmp",
    ] {
        assert!(parse_record_name(alias).is_none(), "alias {alias} must be rejected");
    }
}

#[test]
fn warm_same_size_replacement_reprobes_only_changed_header() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1111_2222_3333_4444u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x10, 0x1, 1, 128, Arc::from([1u8; 16]));
        tier.enqueue_page(0x20, 0x10, 2, 128, Arc::from([2u8; 16]));
        wait_writes(&tier, 2);
    }
    let ns = ns_dir(dir.path(), fp);
    let path = page_path(&ns, 0x10);
    let header = encode_header(DiskRecordKind::Page, 0x10, 0x99, 7, 128, &[9u8; 16]);
    write_record_file(&path, header, &[9u8; 16]);
    set_old_mtime(&path);

    reset_opens();
    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert_eq!(detailed.errors, 0);
    assert_eq!(record_opens(), 1, "only the changed indexed record is opened");
    let entry = detailed.index.entries.get(&(false, 0x10)).unwrap();
    assert_eq!((entry.parent_hash, entry.block_idx, entry.block_len), (0x99, 7, 128));
    assert_eq!(detailed.blocks.len(), 2);
    assert_eq!(&*detailed.index.entries[&(false, 0x10)].path, path.as_path());
}

#[test]
fn mismatched_valid_record_under_other_name_is_not_accepted() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x2222_3333_4444_5555u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x10, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let path = page_path(&ns, 0x10);
    // Same size, valid v2 header, but for a different hash G.
    let header = encode_header(DiskRecordKind::Page, 0x20, 0, 0, 128, &[2u8; 16]);
    write_record_file(&path, header, &[2u8; 16]);
    set_old_mtime(&path);

    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert!(detailed.blocks.is_empty(), "blk_<H> holding record G must not be accepted");
    assert_eq!(detailed.used, 0);
    assert!(path.exists(), "mismatched valid record is skipped, not purged");
}

#[test]
fn uppercase_alias_only_never_satisfies_missing_canonical_entry() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x3333_4444_5555_6666u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x00ab_cdef_1234_5678, 0, 0, 128, Arc::from([3u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let canonical = page_path(&ns, 0x00ab_cdef_1234_5678);
    let alias = ns.join("blk_00ABCDEF12345678.fgkv");
    fs::rename(&canonical, &alias).unwrap();

    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert!(detailed.blocks.is_empty(), "uppercase alias-only file must not be accepted");
    assert_eq!(detailed.used, 0);
    assert!(alias.exists(), "alias file is left untouched, not treated as canonical");
    let names: Vec<String> = fs::read_dir(&ns)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert!(names.iter().any(|n| n == "blk_00ABCDEF12345678.fgkv"));
    assert!(
        !names.iter().any(|n| n == "blk_00abcdef12345678.fgkv"),
        "only the noncanonical alias exists"
    );
    let _ = canonical;
}

#[test]
fn warm_changed_size_legacy_collision_is_purged() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x4444_5555_6666_7777u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x101, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let path = page_path(&ns, 0x101);
    // Full 44-byte legacy v1 record with a different size at the same canonical path.
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"FGKV");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    let mut v1 = h.to_vec();
    v1.extend_from_slice(&[1u8, 2, 3, 4]);
    fs::write(&path, v1).unwrap();

    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert!(detailed.blocks.is_empty());
    assert_eq!(detailed.used, 0);
    assert_eq!(detailed.purged, 1);
    assert_eq!(detailed.errors, 0);
    assert!(!path.exists(), "changed-size legacy collision must be purged");
}

#[test]
fn purge_unlink_failure_is_not_counted_and_retries_next_scan() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x5555_6666_7777_8888u128;
    let ns = ns_dir(dir.path(), fp);
    fs::create_dir_all(&ns).unwrap();
    let path = page_path(&ns, 0x102);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"FGKV");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    let mut v1 = h.to_vec();
    v1.extend_from_slice(&[1u8, 2, 3, 4]);
    fs::write(&path, v1).unwrap();

    TEST_FAIL_REMOVE.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let first = open_namespace_index_detailed(&ns, fp).unwrap();
    TEST_FAIL_REMOVE.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert_eq!(first.purged, 0, "failed unlink must not increment purged");
    assert!(first.errors >= 1);
    assert!(!first.ready, "purge failure makes the scan non-authoritative");
    assert!(path.exists(), "failed unlink leaves the file for retry");
    assert!(!snapshot_file(dir.path(), fp).exists());
    assert!(!journal_file(dir.path(), fp).exists());
    drop(first);

    let second = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(second.purged, 1);
    assert_eq!(second.errors, 0);
    assert!(!path.exists(), "retry purges the legacy file");
}

#[test]
fn read_dir_failure_does_not_overwrite_snapshot_or_reset_journal() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x6666_7777_8888_9999u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x55, 0, 0, 128, Arc::from([5u8; 16]));
        wait_writes(&tier, 1);
    }
    let snap = snapshot_file(dir.path(), fp);
    let journal = journal_file(dir.path(), fp);
    let snap_before = fs::read(&snap).unwrap();
    let journal_before = fs::read(&journal).unwrap();
    let ns = ns_dir(dir.path(), fp);

    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let failed = open_namespace_index_detailed(&ns, fp).unwrap();
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert_eq!(failed.source, "scan");
    assert!(!failed.ready);
    assert!(failed.errors >= 1);
    assert!(failed.blocks.is_empty());
    drop(failed);

    assert_eq!(fs::read(&snap).unwrap(), snap_before, "snapshot must be preserved");
    assert_eq!(fs::read(&journal).unwrap(), journal_before, "journal must be preserved");

    let recovered = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(recovered.source, "index");
    assert_eq!(recovered.blocks.len(), 1);
    assert_eq!(recovered.blocks[0].hash, 0x55);
}

#[test]
fn partial_scan_returns_valid_entries_in_memory_without_persisting() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x6666_7777_8888_AAAAu128;
    let ns;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        ns = tier.namespace_dir.clone();
        tier.enqueue_page(0xAA, 0, 0, 128, Arc::from([1u8; 16]));
        tier.enqueue_page(0xAB, 0, 1, 128, Arc::from([2u8; 16]));
        wait_writes(&tier, 2);
    }
    fs::remove_file(ns.join(INDEX_SNAPSHOT_NAME)).unwrap();
    fs::remove_file(ns.join(INDEX_JOURNAL_NAME)).unwrap();
    let v1 = page_path(&ns, 0xBB);
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"FGKV");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    let mut v1_bytes = h.to_vec();
    v1_bytes.extend_from_slice(&[1u8, 2, 3, 4]);
    fs::write(&v1, v1_bytes).unwrap();

    TEST_FAIL_REMOVE.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let partial = open_namespace_index_detailed(&ns, fp).unwrap();
    TEST_FAIL_REMOVE.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert!(!partial.ready, "per-entry error must block persistence");
    assert_eq!(partial.errors, 1);
    assert_eq!(partial.accepted, 2);
    assert_eq!(partial.blocks.len(), 2, "valid entries still returned in memory");
    assert!(!snapshot_file(dir.path(), fp).exists());
    assert!(!journal_file(dir.path(), fp).exists());
    assert!(v1.exists());
    drop(partial);

    let recovered = open_namespace_index_detailed(&ns, fp).unwrap();
    assert!(recovered.ready);
    assert_eq!(recovered.errors, 0);
    assert_eq!(recovered.purged, 1);
    assert_eq!(recovered.blocks.len(), 2);
    assert!(!v1.exists());
}

#[test]
fn truncated_v2_record_is_skipped_without_blocking_readiness() {
    for mode in ["truncated_header", "truncated_payload", "short_prefix"] {
        let dir = tempfile::tempdir().unwrap();
        let fp = 0x7777_8888_9999_BBBBu128;
        let ns = ns_dir(dir.path(), fp);
        fs::create_dir_all(&ns).unwrap();
        let path = page_path(&ns, 0x123);
        let bytes = match mode {
            "truncated_header" => {
                let mut b = encode_header(DiskRecordKind::Page, 0x123, 0, 0, 128, &[1u8; 4]).to_vec();
                b.truncate(HEADER_LEN - 7);
                b
            }
            "truncated_payload" => {
                let mut b = encode_header(DiskRecordKind::Page, 0x123, 0, 0, 128, &[1u8; 4]).to_vec();
                b.extend_from_slice(&[1u8; 2]);
                b
            }
            "short_prefix" => b"FGKV".to_vec(),
            _ => unreachable!(),
        };
        fs::write(&path, bytes).unwrap();

        let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
        assert_eq!(detailed.source, "scan", "mode {mode}");
        assert!(detailed.ready, "truncated v2 must not block readiness: {mode}");
        assert_eq!(detailed.errors, 0, "mode {mode}");
        assert_eq!(detailed.accepted, 0, "mode {mode}");
        assert!(detailed.blocks.is_empty(), "mode {mode}");
        assert!(path.exists(), "invalid/truncated record is skipped, not fatal: {mode}");
    }
}

#[test]
fn failed_compaction_journal_reset_is_tracked_and_recovers_journaling() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x8888_9999_AAAA_CCCCu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x123, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");

    // Redirect compaction to a namespace whose journal path is a directory,
    // so the snapshot succeeds but resetting the journal header fails.
    let broken = dir.path().join("broken_ns");
    fs::create_dir_all(&broken).unwrap();
    fs::copy(page_path(&ns, 0x123), page_path(&broken, 0x123)).unwrap();
    fs::create_dir(broken.join(INDEX_JOURNAL_NAME)).unwrap();
    detailed.index.ns_dir = Some(broken.clone());
    detailed.index.journal_records = JOURNAL_COMPACT_RECORDS;
    detailed.index.touch(false, 0x123);
    // Compaction is deferred: drain it as the background writer would.
    assert!(detailed.index.compaction_pending());
    detailed.index.drain_pending_compaction();

    assert!(detailed.index.journal.is_none());
    assert_eq!(detailed.index.persistence_errors(), 1);
    assert!(detailed.index.journal_degraded());
    assert!(detailed.index.last_persistence_error().unwrap().contains("resetting compacted journal"));

    // While the reset still fails, appends must not be silently ignored:
    // each attempt records another persistence error.
    detailed.index.touch(false, 0x123);
    assert_eq!(detailed.index.persistence_errors(), 2);
    assert!(detailed.index.journal.is_none());

    fs::remove_dir(broken.join(INDEX_JOURNAL_NAME)).unwrap();
    detailed.index.touch(false, 0x123);
    assert!(detailed.index.journal.is_some(), "journal must reopen once reset succeeds");
    assert!(!detailed.index.journal_degraded());
    assert_eq!(detailed.index.journal_records, 1, "recovered append is journaled");
    assert_eq!(detailed.index.persistence_errors(), 2);
    drop(detailed);

    let reopened = open_namespace_index_detailed(&broken, fp).unwrap();
    assert_eq!(reopened.source, "index");
    assert_eq!(reopened.blocks.len(), 1);
    assert_eq!(reopened.blocks[0].hash, 0x123);
}

#[test]
fn fingerprint_mismatch_falls_back_to_scan_with_expected_source_and_opens() {
    let dir = tempfile::tempdir().unwrap();
    let fp_a = 0xAAAA_0000_0000_0001u128;
    let fp_b = 0xBBBB_0000_0000_0002u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp_a, 1 << 30);
        tier.enqueue_page(0xAA, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    {
        let (tier, _, _) = open_tier(dir.path(), fp_b, 1 << 30);
        tier.enqueue_page(0xBB, 0, 0, 128, Arc::from([2u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns_b = ns_dir(dir.path(), fp_b);
    fs::copy(snapshot_file(dir.path(), fp_a), ns_b.join(INDEX_SNAPSHOT_NAME)).unwrap();
    fs::copy(journal_file(dir.path(), fp_a), ns_b.join(INDEX_JOURNAL_NAME)).unwrap();

    reset_opens();
    let detailed = open_namespace_index_detailed(&ns_b, fp_b).unwrap();
    assert_eq!(detailed.source, "scan", "must not report source=index after fallback");
    assert!(detailed
        .fallback_reason
        .as_deref()
        .unwrap_or("")
        .contains("fingerprint"));
    assert_eq!(detailed.errors, 0);
    assert!(detailed.ready);
    assert_eq!(record_opens(), 1, "fallback scan opens B's one record file");
    assert_eq!(detailed.blocks.len(), 1);
    assert_eq!(detailed.blocks[0].hash, 0xBB);
    assert_eq!(detailed.used, record_len(16));
    drop(detailed);

    reset_opens();
    let warm = open_namespace_index_detailed(&ns_b, fp_b).unwrap();
    assert_eq!(warm.source, "index");
    assert_eq!(record_opens(), 0, "fallback rewrote a valid B snapshot/journal");
}

#[test]
fn second_open_of_same_namespace_fails_until_first_is_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x7777_8888_9999_AAAAu128;
    let first = open_tier(dir.path(), fp, 1 << 30);
    let err = DiskKvTier::open_with_provider(
        dir.path(),
        fp,
        1 << 30,
        Arc::new(GenerousSpace),
    )
    .err()
    .expect("second open must fail while the namespace lock is held");
    let msg = format!("{err:#}");
    assert!(msg.contains("locked"), "error must clearly report contention: {msg}");
    assert!(msg.contains(&ns_dir(dir.path(), fp).display().to_string()));
    drop(first);

    // The lock file intentionally persists; it must not block a later open.
    let lock_path = ns_dir(dir.path(), fp).join(super::super::namespace_lock::NAMESPACE_LOCK_NAME);
    assert!(lock_path.exists());
    let third = DiskKvTier::open_with_provider(
        dir.path(),
        fp,
        1 << 30,
        Arc::new(GenerousSpace),
    )
    .expect("lock must be released when the previous owner drops");
    drop(third);
}

const LOCK_CHILD_ENV: &str = "GLIMMER_TEST_NAMESPACE_LOCK_CHILD";
const LOCK_CHILD_FP: u128 = 0xCAFE_BABE_1234_5678u128;

#[test]
fn namespace_lock_child_holds_tier() {
    let Ok(root) = std::env::var(LOCK_CHILD_ENV) else {
        return;
    };
    let dir = PathBuf::from(root);
    let (tier, _, _) = open_tier(&dir, LOCK_CHILD_FP, 1 << 30);
    fs::write(dir.join("child.ready"), b"locked").unwrap();
    let release = dir.join("child.release");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !release.exists() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    drop(tier);
}

#[test]
fn cross_process_namespace_lock_blocks_second_open() {
    let dir = tempfile::tempdir().unwrap();
    let ready = dir.path().join("child.ready");
    let release = dir.path().join("child.release");
    let exe = std::env::current_exe().expect("test executable path");
    let mut child = std::process::Command::new(exe)
        .arg("namespace_lock_child_holds_tier")
        .arg("--nocapture")
        .env(LOCK_CHILD_ENV, dir.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .expect("spawn namespace lock helper process");
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ready.exists() {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("namespace lock helper exited before acquiring lock: {status}");
        }
        assert!(Instant::now() < deadline, "timed out waiting for helper lock");
        std::thread::sleep(Duration::from_millis(5));
    }
    let err = DiskKvTier::open_with_provider(
        dir.path(),
        LOCK_CHILD_FP,
        1 << 30,
        Arc::new(GenerousSpace),
    )
    .err()
    .expect("second process must be blocked by the cross-process namespace lock");
    let msg = format!("{err:#}");
    assert!(msg.contains("locked"), "error must report cross-process contention: {msg}");
    fs::write(&release, b"release").unwrap();
    let status = child.wait().expect("wait for namespace lock helper");
    assert!(status.success(), "namespace lock helper failed: {status}");
    let (tier, _, _) = open_tier(dir.path(), LOCK_CHILD_FP, 1 << 30);
    drop(tier);
}

#[test]
fn journal_append_failure_is_surfaced_not_silent() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x8888_9999_AAAA_BBBBu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xABC, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    // Swap in a read-only handle so the next append fails.
    detailed.index.journal = Some(File::open(journal_file(dir.path(), fp)).unwrap());
    let before = detailed.index.entries[&(false, 0xABC)].mtime;
    detailed.index.touch(false, 0xABC);
    assert!(detailed.index.persistence_errors() >= 1);
    assert!(detailed.index.last_persistence_error().is_some());
    assert!(detailed.index.entries[&(false, 0xABC)].mtime >= before);
}

#[test]
fn journal_reset_failure_marks_startup_not_ready() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x9999_AAAA_BBBB_CCCCu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x123, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let journal = journal_file(dir.path(), fp);
    fs::remove_file(&journal).unwrap();
    fs::create_dir(&journal).unwrap();

    let detailed = open_namespace_index_detailed(&ns_dir(dir.path(), fp), fp).unwrap();
    assert!(!detailed.ready, "journal reset failure must clear ready");
    assert_eq!(detailed.accepted, 1);
    assert_eq!(detailed.blocks.len(), 1);
    assert!(journal.is_dir());
}

#[test]
fn journal_compaction_bounds_growth_and_preserves_touch() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0xABCD_EF01_2345_6789u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xABC, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert_eq!(detailed.index.journal_records, 0);
    let bytes_at_record_limit =
        JOURNAL_HEADER_LEN as u64 + JOURNAL_COMPACT_RECORDS * JOURNAL_RECORD_LEN as u64;
    assert!(
        JOURNAL_COMPACT_BYTES < bytes_at_record_limit,
        "byte threshold must be reachable before the record threshold"
    );
    let trigger =
        (JOURNAL_COMPACT_BYTES - JOURNAL_HEADER_LEN as u64).div_ceil(JOURNAL_RECORD_LEN as u64);
    assert!(trigger < JOURNAL_COMPACT_RECORDS);
    for _ in 0..(trigger + 3) {
        detailed.index.touch(false, 0xABC);
    }
    // Touches only journal and flag compaction; the background writer
    // drains it. No snapshot rewrite may happen on the touch path itself.
    assert!(detailed.index.compaction_pending());
    detailed.index.drain_pending_compaction();
    assert_eq!(detailed.index.journal_records, 0, "compaction drained all pending records");
    assert_eq!(
        fs::metadata(journal_file(dir.path(), fp)).unwrap().len(),
        JOURNAL_HEADER_LEN as u64
    );
    // Subsequent touches journal cleanly on top of the compacted file.
    for _ in 0..3 {
        detailed.index.touch(false, 0xABC);
    }
    assert!(
        detailed.index.journal_records < JOURNAL_COMPACT_RECORDS,
        "journal must have compacted"
    );
    assert_eq!(detailed.index.journal_records, 3, "compaction triggered by byte threshold");
    let expected_len =
        JOURNAL_HEADER_LEN as u64 + 3 * JOURNAL_RECORD_LEN as u64;
    assert_eq!(fs::metadata(journal_file(dir.path(), fp)).unwrap().len(), expected_len);
    let snap_bytes = fs::read(snapshot_file(dir.path(), fp)).unwrap();
    let snapshot = decode_snapshot(&snap_bytes, &ns, fp).unwrap();
    let snap_entry = snapshot.entries.get(&(false, 0xABC)).unwrap();
    assert!(snap_entry.mtime > snap_entry.file_mtime, "compacted snapshot keeps touched mtime");
    let final_entry = detailed.index.entries.get(&(false, 0xABC)).unwrap();
    let touched_mtime = final_entry.mtime;
    let file_mtime = final_entry.file_mtime;
    drop(detailed);

    reset_opens();
    let reopened = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(reopened.source, "index");
    assert_eq!(record_opens(), 0);
    let entry = reopened.index.entries.get(&(false, 0xABC)).unwrap();
    assert_eq!(entry.mtime, touched_mtime);
    assert_eq!(entry.file_mtime, file_mtime);
}

#[test]
fn can_persist_index_rejects_incomplete_scans() {
    assert!(can_persist_index(true, 0, 0));
    assert!(can_persist_index(true, 5, 0));
    assert!(!can_persist_index(true, 5, 4));
    assert!(!can_persist_index(true, 0, 1));
    assert!(!can_persist_index(true, 2, 2));
    assert!(!can_persist_index(false, 5, 0));
}

#[test]
fn cold_parallel_scan_discovers_many_records() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x9876_5432_10FE_DCBAu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        for i in 0..200u64 {
            tier.enqueue_page(0x1000 + i, 0, i as u32, 128, Arc::from([1u8; 8]));
        }
        wait_writes(&tier, 200);
    }
    fs::remove_file(snapshot_file(dir.path(), fp)).unwrap();
    fs::remove_file(journal_file(dir.path(), fp)).unwrap();
    reset_opens();
    let detailed = open_namespace_index_detailed(&ns_dir(dir.path(), fp), fp).unwrap();
    assert_eq!(detailed.source, "scan");
    assert_eq!(detailed.blocks.len(), 200);
    assert_eq!(detailed.accepted, 200);
    assert!(record_opens() >= 200, "parallel scan must open every record once");
    assert_eq!(detailed.used, 200 * record_len(8));
}

#[test]
fn sync_open_clears_discovered_pending_but_keeps_peekable_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1357_9BDF_2468_ACE0u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x5A, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let (tier, blocks, _snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(blocks.len(), 1, "sync open returns discoveries directly");
    assert!(tier.take_discovered().is_none(), "sync open must not leave a pending snapshot for double-attach");
    assert_eq!(tier.discovered_blocks().len(), 1, "discovered snapshot stays peekable after pending is cleared");
    assert!(tier.is_ready());
}

#[test]
fn nonblocking_take_discovered_is_one_shot() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x2468_ACE0_1357_9BDFu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x6B, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let (tier, _, _) = DiskKvTier::open_with_provider_and_reserve_nonblocking(
        dir.path(), fp, 1 << 30, Arc::new(GenerousSpace), None,
    ).unwrap();
    assert!(tier.wait_ready());
    let (discovered, _snaps, used) = tier.take_discovered().expect("first take after warm-up");
    assert_eq!((discovered.len(), used), (1, record_len(16)));
    assert!(tier.take_discovered().is_none(), "second take must return None");
}

#[test]
fn touch_does_not_compact_synchronously() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1111_2222_3333_4444u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xABC, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    detailed.index.journal_records = JOURNAL_COMPACT_RECORDS;
    let journal_before = fs::read(journal_file(dir.path(), fp)).unwrap();
    detailed.index.touch(false, 0xABC);
    // Only the flag may move: no snapshot/journal rewrite on the touch path.
    assert!(detailed.index.compaction_pending());
    assert_eq!(fs::read(journal_file(dir.path(), fp)).unwrap().len(), journal_before.len() + JOURNAL_RECORD_LEN);
    detailed.index.drain_pending_compaction();
    assert!(!detailed.index.compaction_pending());
}
