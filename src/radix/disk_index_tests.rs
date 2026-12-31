use super::*;
use crate::radix::disk_tier::{
    encode_header, fingerprint_hex, DiskKvState, DiskKvTier, DiskRecordKind, FreeSpaceProvider, HEADER_LEN,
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
fn wait_used(tier: &DiskKvTier, expected: u64) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while tier.used_bytes.load(Ordering::SeqCst) != expected {
        assert!(
            Instant::now() < deadline,
            "timed out waiting for used_bytes {} (want {})",
            tier.used_bytes.load(Ordering::SeqCst),
            expected
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn reset_opens() {
    TEST_SCAN_RECORD_OPENS.with(|c| c.borrow().store(0, Ordering::SeqCst));
}
fn record_opens() -> u64 {
    TEST_SCAN_RECORD_OPENS.with(|c| c.borrow().load(Ordering::SeqCst))
}

#[test]
fn cold_scan_builds_index_and_warm_reopen_matches_without_record_opens() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1122_3344_5566_7788u128;
    {
        let (tier, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
        assert!(blocks.is_empty() && snaps.is_empty());
        tier.enqueue_page(0xA1, 0, 0, 128, Arc::from([1u8; 16]));
        tier.enqueue_page(0xA2, 0xA1, 1, 128, Arc::from([2u8; 16]));
        tier.enqueue_snap(0xB1, Arc::from([3u8; 8]));
        wait_writes(&tier, 3);
    } // Drop leaves snapshot (from open) plus journal (the three upserts).
    assert!(snapshot_file(dir.path(), fp).is_file());
    assert!(journal_file(dir.path(), fp).is_file());

    reset_opens();
    let (warm, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(record_opens(), 0, "warm index load must not open record files");
    assert_eq!(blocks.len(), 2);
    assert_eq!(snaps, vec![0xB1]);
    let warm_used = warm.used_bytes.load(Ordering::SeqCst);
    assert_eq!(warm_used, 2 * record_len(16) + record_len(8));
    drop(warm);

    // Cold scan of the same files must produce identical blocks/snaps/used.
    fs::remove_file(snapshot_file(dir.path(), fp)).unwrap();
    fs::remove_file(journal_file(dir.path(), fp)).unwrap();
    reset_opens();
    let (cold, cold_blocks, cold_snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert!(record_opens() >= 3, "cold scan must read record headers");
    assert_eq!(cold_blocks, blocks);
    assert_eq!(cold_snaps, snaps);
    assert_eq!(cold.used_bytes.load(Ordering::SeqCst), warm_used);
}

#[test]
fn journal_replays_writes_deletes_and_touches() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x2222_3333_4444_5555u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x10, 0, 0, 128, Arc::from([1u8; 16]));
        tier.enqueue_snap(0x20, Arc::from([2u8; 8]));
        wait_writes(&tier, 2);
    }
    // Snapshot is empty from the first open; the journal supplies both upserts.
    let (tier, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].hash, 0x10);
    assert_eq!(snaps, vec![0x20]);
    assert_eq!(
        tier.used_bytes.load(Ordering::SeqCst),
        record_len(16) + record_len(8)
    );

    // Journal a new upsert, a delete, and a read-hit touch.
    tier.enqueue_page(0x30, 0x10, 1, 128, Arc::from([3u8; 16]));
    wait_writes(&tier, 1);
    tier.enqueue_delete_page(0x10);
    wait_used(&tier, record_len(16) + record_len(8));
    std::thread::sleep(Duration::from_millis(5));
    assert_eq!(&*tier.read_page(0x30, 16).unwrap(), &[3u8; 16]);
    drop(tier);

    let ns = ns_dir(dir.path(), fp);
    reset_opens();
    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert_eq!(detailed.errors, 0);
    assert_eq!(record_opens(), 0);
    assert_eq!(
        detailed.blocks,
        vec![DiscoveredBlock {
            hash: 0x30,
            parent_hash: 0x10,
            block_idx: 1,
            block_len: 128,
        }]
    );
    assert_eq!(detailed.snaps, vec![0x20]);
    let touched = detailed.index.entries.get(&(false, 0x30)).unwrap();
    assert!(
        touched.mtime > touched.file_mtime,
        "touch journal must advance LRU mtime beyond the file mtime"
    );
    drop(detailed);

    let (reopened, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(
        blocks,
        vec![DiscoveredBlock {
            hash: 0x30,
            parent_hash: 0x10,
            block_idx: 1,
            block_len: 128,
        }]
    );
    assert_eq!(snaps, vec![0x20]);
    assert_eq!(
        reopened.used_bytes.load(Ordering::SeqCst),
        record_len(16) + record_len(8)
    );
    assert!(reopened.read_page(0x10, 16).is_none());
    assert_eq!(&*reopened.read_page(0x30, 16).unwrap(), &[3u8; 16]);
    assert_eq!(&*reopened.read_snap(0x20, 8).unwrap(), &[2u8; 8]);
}

#[test]
fn touch_journal_is_replayed_into_index_mtime() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x3333_4444_5555_6666u128;
    let ns = ns_dir(dir.path(), fp);
    fs::create_dir_all(&ns).unwrap();
    let path = page_path(&ns, 0xABC);
    let header = encode_header(DiskRecordKind::Page, 0xABC, 0, 0, 128, &[7u8; 4]);
    let mut bytes = header.to_vec();
    bytes.extend_from_slice(&[7u8; 4]);
    fs::write(&path, bytes).unwrap();
    let old = UNIX_EPOCH + Duration::from_secs(1_000);
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(old)
        .unwrap();
    let mut index = DiskIndex::new(fp);
    let seq = index.take_seq();
    index.insert(IndexEntry {
        path,
        is_snap: false,
        hash: 0xABC,
        parent_hash: 0,
        block_idx: 0,
        block_len: 128,
        len: record_len(4),
        mtime: old,
        file_mtime: old,
        insert_seq: seq,
    });
    persist_snapshot(&ns, &index, 1).unwrap();
    persist_journal_header(&ns, fp).unwrap();
    index.journal = Some(open_journal_append(&ns).unwrap());
    index.touch(false, 0xABC);
    drop(index);

    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert_eq!(detailed.source, "index");
    let entry = detailed.index.entries.get(&(false, 0xABC)).unwrap();
    assert!(entry.mtime > old, "touch mtime must survive replay");
    assert_eq!(entry.file_mtime, old, "touch must not rewrite file_mtime");
}

#[test]
fn corrupt_or_truncated_index_falls_back_to_full_scan() {
    for mode in ["checksum", "truncate", "version", "journal_checksum"] {
        let dir = tempfile::tempdir().unwrap();
        let fp = 0x4444_5555_6666_7777u128;
        {
            let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
            tier.enqueue_page(0xDEAD, 0xBEEF, 2, 128, Arc::from([7u8; 8]));
            tier.enqueue_snap(0x1234, Arc::from([9u8; 4]));
            wait_writes(&tier, 2);
        }
        match mode {
            "checksum" => {
                let path = snapshot_file(dir.path(), fp);
                let mut bytes = fs::read(&path).unwrap();
                let last = bytes.len() - 1;
                bytes[last] ^= 0xFF;
                fs::write(&path, bytes).unwrap();
            }
            "truncate" => {
                let path = snapshot_file(dir.path(), fp);
                let bytes = fs::read(&path).unwrap();
                fs::write(&path, &bytes[..12]).unwrap();
            }
            "version" => {
                let path = snapshot_file(dir.path(), fp);
                let mut bytes = fs::read(&path).unwrap();
                bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
                fs::write(&path, bytes).unwrap();
            }
            "journal_checksum" => {
                let path = journal_file(dir.path(), fp);
                let mut bytes = fs::read(&path).unwrap();
                bytes.extend_from_slice(&[0u8; JOURNAL_RECORD_LEN]);
                fs::write(&path, bytes).unwrap();
            }
            _ => unreachable!(),
        }
        reset_opens();
        let (tier, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
        assert!(record_opens() >= 2, "mode {mode} must fall back to scanning records");
        assert_eq!(
            blocks,
            vec![DiscoveredBlock {
                hash: 0xDEAD,
                parent_hash: 0xBEEF,
                block_idx: 2,
                block_len: 128,
            }],
            "mode {mode}"
        );
        assert_eq!(snaps, vec![0x1234], "mode {mode}");
        assert_eq!(
            tier.used_bytes.load(Ordering::SeqCst),
            record_len(8) + record_len(4),
            "mode {mode}"
        );
        assert_eq!(&*tier.read_page(0xDEAD, 8).unwrap(), &[7u8; 8]);
        // The fallback rewrote a valid snapshot/index for the next warm start.
        drop(tier);
        reset_opens();
        let (warm, wblocks, _) = open_tier(dir.path(), fp, 1 << 30);
        assert_eq!(record_opens(), 0, "mode {mode}: warm reload after fallback");
        assert_eq!(wblocks.len(), 1);
        assert_eq!(warm.used_bytes.load(Ordering::SeqCst), record_len(8) + record_len(4));
    }
}

#[test]
fn partial_journal_tail_is_tolerated_without_fallback() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x5555_6666_7777_8888u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x77, 0, 0, 128, Arc::from([4u8; 16]));
        wait_writes(&tier, 1);
    }
    let path = journal_file(dir.path(), fp);
    let mut bytes = fs::read(&path).unwrap();
    bytes.extend_from_slice(&[0xAB; 17]); // torn tail, shorter than a record
    fs::write(&path, bytes).unwrap();

    reset_opens();
    let (tier, blocks, _) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(record_opens(), 0, "partial journal tail must not force a full scan");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].hash, 0x77);
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), record_len(16));
    assert_eq!(&*tier.read_page(0x77, 16).unwrap(), &[4u8; 16]);
}

#[test]
fn missing_indexed_files_are_dropped_not_resurrected() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x6666_7777_8888_9999u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x10, 0, 0, 128, Arc::from([1u8; 16]));
        tier.enqueue_page(0x11, 0x10, 1, 128, Arc::from([2u8; 16]));
        wait_writes(&tier, 2);
    }
    let ns = ns_dir(dir.path(), fp);
    // Remove one file before a journal-replay warm open.
    fs::remove_file(page_path(&ns, 0x10)).unwrap();
    let (tier, blocks, _) = open_tier(dir.path(), fp, 1 << 30);
    assert_eq!(
        blocks,
        vec![DiscoveredBlock {
            hash: 0x11,
            parent_hash: 0x10,
            block_idx: 1,
            block_len: 128,
        }]
    );
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), record_len(16));
    assert!(tier.read_page(0x10, 16).is_none());
    assert!(!page_path(&ns, 0x10).exists());
    drop(tier);

    // Now remove the remaining file from the persisted snapshot.
    fs::remove_file(page_path(&ns, 0x11)).unwrap();
    let (tier, blocks, snaps) = open_tier(dir.path(), fp, 1 << 30);
    assert!(blocks.is_empty(), "missing snapshot entry must not be restored");
    assert!(snaps.is_empty());
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), 0);
    assert!(tier.read_page(0x11, 16).is_none());
}

#[test]
fn snapshot_is_isolated_by_namespace_fingerprint() {
    let dir = tempfile::tempdir().unwrap();
    let fp_a = 0xAAAA_0000_0000_0001u128;
    let fp_b = 0xBBBB_0000_0000_0002u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp_a, 1 << 30);
        tier.enqueue_page(0x10, 0, 0, 128, Arc::from([1u8; 8]));
        wait_writes(&tier, 1);
    }
    let (_, blocks_b, snaps_b) = open_tier(dir.path(), fp_b, 1 << 30);
    assert!(blocks_b.is_empty() && snaps_b.is_empty());

    // A stale snapshot/journal copied from namespace A into namespace B must
    // be rejected by the fingerprint check and fall back to scanning B.
    let ns_b = ns_dir(dir.path(), fp_b);
    fs::create_dir_all(&ns_b).unwrap();
    fs::copy(snapshot_file(dir.path(), fp_a), ns_b.join(INDEX_SNAPSHOT_NAME)).unwrap();
    fs::copy(journal_file(dir.path(), fp_a), ns_b.join(INDEX_JOURNAL_NAME)).unwrap();
    let (tier_b, blocks_b2, snaps_b2) = open_tier(dir.path(), fp_b, 1 << 30);
    assert!(blocks_b2.is_empty() && snaps_b2.is_empty());
    assert_eq!(tier_b.used_bytes.load(Ordering::SeqCst), 0);
    assert!(tier_b.read_page(0x10, 8).is_none());
    drop(tier_b);

    let (_, blocks_a, _) = open_tier(dir.path(), fp_a, 1 << 30);
    assert_eq!(blocks_a.len(), 1);
    assert_eq!(blocks_a[0].hash, 0x10);
}

#[test]
fn eviction_and_delete_journal_keep_used_bytes_accurate_across_restart() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x7777_8888_9999_AAAAu128;
    let cap = 2 * record_len(16);
    {
        let (tier, _, _) = open_tier(dir.path(), fp, cap);
        for i in 1..=3u64 {
            tier.enqueue_page(i, 0, (i - 1) as u32, 128, Arc::from([i as u8; 16]));
            wait_writes(&tier, i);
        }
        assert_eq!(tier.used_bytes.load(Ordering::SeqCst), cap);
    }
    let (tier, blocks, _) = open_tier(dir.path(), fp, cap);
    assert_eq!(blocks.len(), 2);
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), cap);
    let victim = blocks[0].hash;
    let survivor = blocks[1].hash;
    tier.enqueue_delete_page(victim);
    wait_used(&tier, record_len(16));
    drop(tier);

    let (tier, blocks, _) = open_tier(dir.path(), fp, cap);
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), record_len(16));
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].hash, survivor);
    assert!(tier.read_page(victim, 16).is_none());
}

#[test]
fn warm_index_still_purges_legacy_and_short_v1_files() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x8888_9999_AAAA_BBBBu128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xDEAD, 0xBEEF, 0, 128, Arc::from([3u8; 8]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    // Full 44-byte v1 record matching the old 44-byte header shape.
    let mut h = [0u8; 44];
    h[0..4].copy_from_slice(b"FGKV");
    h[4..8].copy_from_slice(&1u32.to_le_bytes());
    h[9..11].copy_from_slice(&128u16.to_le_bytes());
    h[12..16].copy_from_slice(&4u32.to_le_bytes());
    let mut v1 = h.to_vec();
    v1.extend_from_slice(&[1u8, 2, 3, 4]);
    let v1_path = ns.join("blk_0000000000000101.fgkv");
    fs::write(&v1_path, v1).unwrap();
    // Short file with only the 8-byte v1 version prefix.
    let short_v1_path = ns.join("blk_0000000000000102.fgkv");
    let mut short = [0u8; 8];
    short[0..4].copy_from_slice(b"FGKV");
    short[4..8].copy_from_slice(&1u32.to_le_bytes());
    fs::write(&short_v1_path, short).unwrap();

    let (tier, blocks, _) = open_tier(dir.path(), fp, 1 << 30);
    assert!(!v1_path.exists(), "full legacy v1 record must be purged on warm open");
    assert!(!short_v1_path.exists(), "short legacy v1 prefix must be purged on warm open");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0].hash, 0xDEAD);
    assert_eq!(tier.used_bytes.load(Ordering::SeqCst), record_len(8));
}

#[test]
fn clean_warm_open_skips_snapshot_and_journal_rewrite() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1357_9BDF_2468_ACE0u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        drop(tier);
    }
    let snap_before = fs::read(snapshot_file(dir.path(), fp)).unwrap();
    let journal_before = fs::read(journal_file(dir.path(), fp)).unwrap();
    reset_opens();
    let detailed = open_namespace_index_detailed(&ns_dir(dir.path(), fp), fp).unwrap();
    assert_eq!(detailed.source, "index");
    assert!(detailed.ready);
    assert!(detailed.skip_rewrite, "clean warm open must not rewrite snapshot/journal");
    assert_eq!(record_opens(), 0);
    assert_eq!(fs::read(snapshot_file(dir.path(), fp)).unwrap(), snap_before, "snapshot must be untouched");
    assert_eq!(fs::read(journal_file(dir.path(), fp)).unwrap(), journal_before, "journal must be untouched");
    drop(detailed);
}

#[test]
fn nonblocking_open_attaches_index_and_defers_writes() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x2468_BACE_1357_9DF0u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xA1, 0, 0, 128, Arc::from([1u8; 16]));
        tier.enqueue_page(0xA2, 0xA1, 1, 128, Arc::from([2u8; 16]));
        wait_writes(&tier, 2);
    }
    let (tier, blocks, snaps) = DiskKvTier::open_with_provider_and_reserve_nonblocking(
        dir.path(), fp, 1 << 30, Arc::new(GenerousSpace), None,
    ).unwrap();
    assert!(blocks.is_empty() && snaps.is_empty(), "non-blocking open returns no discoveries yet");
    // Enqueue before waiting: the writer must defer until the index attaches.
    assert!(tier.enqueue_page(0x99, 0, 0, 128, Arc::from([9u8; 16])));
    assert!(tier.wait_ready(), "warm-up must attach the index");
    assert_eq!(tier.disk_kv_state(), DiskKvState::Ready);
    assert!(tier.scanned_files() >= 2, "scanned_files must be live after warm-up");
    assert_eq!(tier.indexed_bytes(), 2 * record_len(16));
    let (discovered, _snaps, used) = tier.take_discovered().expect("discovered index after warm-up");
    assert_eq!(discovered.len(), 2);
    assert_eq!(used, 2 * record_len(16));
    wait_writes(&tier, 1);
    assert_eq!(&*tier.read_page(0x99, 16).unwrap(), &[9u8; 16]);
    assert_eq!(&*tier.read_page(0xA1, 16).unwrap(), &[1u8; 16]);
}

#[test]
fn incomplete_scan_marks_journal_degraded_and_recovery_pending() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x1122_3344_5566_7788u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x55, 0, 0, 128, Arc::from([5u8; 16]));
        wait_writes(&tier, 1);
    }
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let mut detailed = open_namespace_index_detailed(&ns_dir(dir.path(), fp), fp).unwrap();
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert!(!detailed.ready, "unreadable directory must not be ready");
    assert!(detailed.index.persistence_errors() >= 1, "P1-3: persistence failure must be counted, not silent");
    assert!(detailed.index.journal_degraded());
    assert!(detailed.index.journal_recovery_pending(), "recovery must be explicitly pending");
    // While the directory is still unreadable, a mutation must NOT
    // overwrite the existing snapshot and must stay degraded.
    let snap_path = ns_dir(dir.path(), fp).join(INDEX_SNAPSHOT_NAME);
    let snap_before = fs::read(&snap_path).unwrap();
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(true, Ordering::SeqCst));
    detailed.index.note_removed(false, 0x99);
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert!(detailed.index.journal.is_none(), "must not recover while dir scan fails");
    assert!(detailed.index.journal_degraded());
    assert_eq!(fs::read(&snap_path).unwrap(), snap_before, "existing snapshot must be preserved");
    // Once a clean directory pass succeeds, recovery re-establishes the journal.
    detailed.index.note_removed(false, 0x99);
    assert!(detailed.index.persistence_errors() >= 2);
    assert!(detailed.index.journal.is_some(), "append must recover journal after clean scan");
    assert!(!detailed.index.journal_degraded());
    assert!(detailed.index.entries.contains_key(&(false, 0x55)), "recovery scan preserves on-disk entries");
}

// ---------------------------------------------------------------------------
// Adversarial (red-team) tests. Each asserts a recovery invariant that the
// existing happy-path tests never exercise; see the defect list in the
// audit report. They are expected to FAIL against the current code.
// ---------------------------------------------------------------------------

/// A write failure on a dead journal handle must not be retried forever on
/// the same handle. `DiskIndex::append` currently only counts the error and
/// leaves `journal` as `Some(dead_handle)` with `journal_recovery_pending`
/// false, so every later touch/upsert fails identically and journaling is
/// permanently degraded even though the file itself may be writable again.
#[test]
fn adversarial_journal_write_failure_drops_handle_and_schedules_recovery() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0xA1A1_B2B2_C3C3_D4D4u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0xABC, 0, 0, 128, Arc::from([1u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    // Swap in a read-only handle so the next append fails, as in the
    // existing journal_append_failure test -- but now demand recovery.
    detailed.index.journal = Some(File::open(journal_file(dir.path(), fp)).unwrap());
    detailed.index.touch(false, 0xABC);
    assert!(detailed.index.persistence_errors() >= 1);
    assert!(
        detailed.index.journal.is_none() || detailed.index.journal_recovery_pending(),
        "failed append must drop the dead journal handle / schedule recovery; \
         got journal.is_some()={}, recovery_pending={}",
        detailed.index.journal.is_some(),
        detailed.index.journal_recovery_pending(),
    );
}

/// `recover_journal` merges a clean rescan with `entry(k).or_insert(v)`,
/// which keeps pre-scan (possibly phantom) entries whose files are absent
/// from the clean scan and then persists them into a fresh snapshot. The
/// clean scan is authoritative: entries it did not find must be dropped.
#[test]
fn adversarial_recovery_scan_drops_phantom_entry_absent_from_disk() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0xB2B2_C3C3_D4D4_E5E5u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x55, 0, 0, 128, Arc::from([5u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    // Force an incomplete startup so the index is marked degraded and the
    // first append after the failure must run recover_journal().
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let mut detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert!(!detailed.ready);
    assert!(detailed.index.startup_incomplete);
    // Plant a phantom entry for a hash with no file on disk.
    let phantom = 0x5EAD;
    let seq = detailed.index.take_seq();
    detailed.index.insert(IndexEntry {
        path: page_path(&ns, phantom),
        is_snap: false,
        hash: phantom,
        parent_hash: 0,
        block_idx: 0,
        block_len: 128,
        len: record_len(16),
        mtime: UNIX_EPOCH,
        file_mtime: UNIX_EPOCH,
        insert_seq: seq,
    });
    // Clean scan now succeeds; recovery must drop the phantom, not keep it.
    detailed.index.note_removed(false, 0x99);
    assert!(
        !detailed.index.entries.contains_key(&(false, phantom)),
        "recovery scan must drop entries absent from the clean directory scan",
    );
    let snap = decode_snapshot(&fs::read(snapshot_file(dir.path(), fp)).unwrap(), &ns, fp).unwrap();
    assert!(
        !snap.entries.contains_key(&(false, phantom)),
        "persisted snapshot after recovery must not resurrect the phantom entry",
    );
}

/// A successful journal recovery must restore `startup_ready`. Currently
/// `recover_journal` clears `journal_degraded`/`journal_recovery_pending`
/// but never sets `startup_ready`, so a tier that recovers cleanly still
/// reports `startup_ready() == false` forever (and, via the warmup state,
/// `is_ready() == false`, so reads keep missing).
#[test]
fn adversarial_recovery_restores_startup_ready_after_clean_scan() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0xC3C3_D4D4_E5E5_F6F6u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x55, 0, 0, 128, Arc::from([5u8; 16]));
        wait_writes(&tier, 1);
    }
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(true, Ordering::SeqCst));
    let mut detailed = open_namespace_index_detailed(&ns_dir(dir.path(), fp), fp).unwrap();
    TEST_FAIL_READ_DIR.with(|c| c.borrow().store(false, Ordering::SeqCst));
    assert!(!detailed.index.startup_ready(), "precondition: degraded startup");
    detailed.index.note_removed(false, 0x99);
    assert!(detailed.index.journal.is_some(), "precondition: recovery succeeded");
    assert!(
        detailed.index.startup_ready(),
        "successful recovery must mark the index startup-ready again",
    );
}

/// Hostile guard (passes today): a `.tmp-` file left by a crashed snapshot
/// write must be cleaned by the scan and must not shadow the real snapshot.
#[test]
fn adversarial_leftover_tmp_file_is_cleaned_and_snapshot_preserved() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0xD4D4_E5E5_F6F6_0707u128;
    {
        let (tier, _, _) = open_tier(dir.path(), fp, 1 << 30);
        tier.enqueue_page(0x77, 0, 0, 128, Arc::from([7u8; 16]));
        wait_writes(&tier, 1);
    }
    let ns = ns_dir(dir.path(), fp);
    let stray = ns.join(".tmp-garbage-from-crash");
    fs::write(&stray, b"half a snapshot").unwrap();
    let detailed = open_namespace_index_detailed(&ns, fp).unwrap();
    assert!(detailed.ready, "stray .tmp- file must not block readiness");
    assert_eq!(detailed.blocks.len(), 1);
    assert!(!stray.exists(), "scan must remove stale .tmp- files");
    // The journaled upsert must survive the open (snapshot may be rewritten
    // to fold the journal; the stray file must not shadow it).
    let snap = decode_snapshot(&fs::read(snapshot_file(dir.path(), fp)).unwrap(), &ns, fp).unwrap();
    assert!(snap.entries.contains_key(&(false, 0x77)), "real snapshot entry must survive stray .tmp- cleanup");
}
