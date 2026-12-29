    use super::*;
    use xxhash_rust::xxh3::xxh3_128;
    use std::time::{Duration, Instant};
    struct MockSpace { free: u64, total: u64 }
    impl FreeSpaceProvider for MockSpace { fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> { Some((self.free, self.total)) } }
    struct ReclaimSpace { free: AtomicU64, total: u64 }
    impl ReclaimSpace { fn set_free(&self, free: u64) { self.free.store(free, Ordering::SeqCst); } }
    impl FreeSpaceProvider for ReclaimSpace {
        fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> { Some((self.free.load(Ordering::SeqCst), self.total)) }
        fn on_reclaimed(&self, bytes: u64) { self.free.fetch_add(bytes, Ordering::SeqCst); }
    }
    fn mock(free: u64, total: u64) -> Arc<dyn FreeSpaceProvider> { Arc::new(MockSpace { free, total }) }
    fn generous() -> Arc<dyn FreeSpaceProvider> { mock(u64::MAX / 2, 1u64 << 40) }
    fn reclaim(free: u64, total: u64) -> (Arc<ReclaimSpace>, Arc<dyn FreeSpaceProvider>) {
        let space = Arc::new(ReclaimSpace { free: AtomicU64::new(free), total });
        (space.clone(), space)
    }
    fn tier(root: &Path, fp: u128, max: u64, p: Arc<dyn FreeSpaceProvider>) -> DiskKvTier { DiskKvTier::open_with_provider(root, fp, max, p).unwrap().0 }
    fn tier_reserve(root: &Path, fp: u128, max: u64, p: Arc<dyn FreeSpaceProvider>, reserve: Option<u64>) -> DiskKvTier {
        DiskKvTier::open_with_provider_and_reserve(root, fp, max, p, reserve).unwrap().0
    }
    fn wait_for(tier: &DiskKvTier, mut pred: impl FnMut(&DiskKvTier) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !pred(tier) { assert!(Instant::now() < deadline, "timeout waiting for disk tier condition"); std::thread::sleep(Duration::from_millis(2)); }
    }
    fn wait_writes(t: &DiskKvTier, n: u64) { wait_for(t, |t| t.writes.load(Ordering::SeqCst) == n); }
    fn wait_dropped(t: &DiskKvTier, n: u64) { wait_for(t, |t| t.dropped_count() == n); }
    fn inputs<'a>(path: &'a Path, swa_kv_type: &'a str, loras: &'a [(String, f32)]) -> LayoutFingerprintInputs<'a> {
        LayoutFingerprintInputs { model_path: path, n_global_layers: 8, n_swa_layers: 4, swa_kv_type, swa_window: 2048, loras }
    }
    fn tamper_byte(path: &Path, offset: usize) { let mut data = fs::read(path).unwrap(); data[offset] ^= 0xff; fs::write(path, data).unwrap(); }
    fn ack_contains(acks: &[DiskAck], hash: u64, outcome: DiskAckOutcome) -> bool { acks.iter().any(|a| a.hash == hash && a.outcome == outcome) }
    #[test]
    fn fingerprint_stable_and_sensitive_to_swa_type_and_lora() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, (0..3 * 1024 * 1024 + 7).map(|i| (i % 251) as u8).collect::<Vec<_>>()).unwrap();
        let loras: [(String, f32); 1] = [("adapter-a".to_string(), 1.0)];
        let scaled: [(String, f32); 1] = [("adapter-a".to_string(), 1.5)];
        let base = compute_layout_fingerprint(&inputs(&path, "q4_1", &[])).unwrap();
        assert_eq!(base, compute_layout_fingerprint(&inputs(&path, "q4_1", &[])).unwrap());
        assert_ne!(base, compute_layout_fingerprint(&inputs(&path, "q8_0", &[])).unwrap());
        assert_ne!(compute_layout_fingerprint(&inputs(&path, "q4_1", &loras)).unwrap(), compute_layout_fingerprint(&inputs(&path, "q4_1", &scaled)).unwrap());
        let mut changed = inputs(&path, "q4_1", &[]); changed.n_global_layers = 9;
        assert_ne!(base, compute_layout_fingerprint(&changed).unwrap());
        assert!(compute_layout_fingerprint(&inputs(&dir.path().join("missing.gguf"), "q4_1", &[])).is_err());
    }
    #[test]
    fn min_free_bytes_clamps_to_floor_and_ceiling() {
        assert_eq!(min_free_bytes(0), 8u64 << 30);
        assert_eq!(min_free_bytes(1u64 << 38), 16u64 << 30);
        assert_eq!(min_free_bytes(1u64 << 42), 32u64 << 30);
    }
    #[test]
    fn v2_header_layout_and_version() {
        assert_eq!(KV_DISK_FORMAT_VERSION, 2);
        assert_eq!(HEADER_LEN, 51);
        let h = encode_header(DiskRecordKind::Page, 0x1111, 0x2222, 3, 128, &[1, 2, 3]);
        let parsed = parse_header(&h).unwrap();
        assert_eq!((parsed.version, parsed.hash, parsed.parent_hash, parsed.block_idx, parsed.block_len), (2, 0x1111, 0x2222, 3, 128));
        assert_eq!(parsed.checksum, header_checksum(&h[..HEADER_PREFIX_LEN].try_into().unwrap(), &[1, 2, 3]));
    }
    #[test]
    fn page_and_snap_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0xabc, 1 << 30, generous());
        t.enqueue_page(0x1111, 0x99, 3, 128, Arc::from([1u8, 2, 3, 4, 5]));
        t.enqueue_snap(0x2222, Arc::from([9u8; 16]));
        wait_writes(&t, 2);
        assert_eq!(&*t.read_page(0x1111, 5).unwrap(), &[1u8, 2, 3, 4, 5]);
        assert_eq!(&*t.read_snap(0x2222, 16).unwrap(), &[9u8; 16]);
        assert!(t.restores.load(Ordering::SeqCst) >= 2 && t.errors.load(Ordering::SeqCst) == 0);
    }
    #[test]
    fn in_flight_expedite_read_hits_before_disk() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 7, 1 << 30, generous());
        lock_map(&t.in_flight_pages).insert(0x42, (1, Arc::from([7u8, 8])));
        assert_eq!(&*t.read_page(0x42, 2).unwrap(), &[7u8, 8]);
        assert!(!page_path(&t.namespace_dir, 0x42).exists());
    }
    #[test]
    fn header_tamper_flipping_hash_parent_or_block_idx_is_corrupt() {
        for offset in [9usize, 17, 25] { // hash, parent_hash, block_idx
            let dir = tempfile::tempdir().unwrap();
            let t = tier(dir.path(), 0x51, 1 << 30, generous());
            t.enqueue_page(0x777, 0x99, 3, 128, Arc::from([1u8, 2, 3, 4]));
            wait_writes(&t, 1);
            let path = page_path(&t.namespace_dir, 0x777);
            tamper_byte(&path, offset);
            assert!(t.read_page(0x777, 4).is_none(), "offset {offset} tamper must fail checksum");
            assert!(t.errors.load(Ordering::SeqCst) >= 1 && !path.exists(), "offset {offset} corrupt record must be quarantined");
        }
    }
    #[test]
    fn bit_flip_payload_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 11, 1 << 30, generous());
        t.enqueue_page(0x777, 0, 0, 128, Arc::from([1u8, 2, 3, 4]));
        wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 0x777);
        tamper_byte(&path, HEADER_LEN);
        assert!(t.read_page(0x777, 4).is_none());
        assert!(t.errors.load(Ordering::SeqCst) >= 1 && !path.exists());
    }
    #[test]
    fn truncated_record_is_quarantined() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 13, 1 << 30, generous());
        t.enqueue_page(0x888, 0, 0, 128, Arc::from([1u8, 2, 3, 4]));
        wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 0x888);
        fs::write(&path, vec![0u8; 10]).unwrap();
        assert!(t.read_page(0x888, 4).is_none());
        assert!(t.errors.load(Ordering::SeqCst) >= 1 && !path.exists());
    }
    #[test]
    fn v1_file_is_purged_on_open_and_excluded_from_used_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let fp = 0x5a5au128;
        let t = tier(dir.path(), fp, 1 << 30, generous());
        t.enqueue_page(0xdead, 0xbeef, 5, 128, Arc::from([3u8; 8]));
        wait_writes(&t, 1);
        drop(t);
        // Hand-craft a v1 (44-byte header, version 1) record for a new hash.
        let ns = dir.path().join(fingerprint_hex(fp));
        let mut h = [0u8; 44];
        h[0..4].copy_from_slice(b"FGKV"); h[4..8].copy_from_slice(&1u32.to_le_bytes());
        h[9..11].copy_from_slice(&128u16.to_le_bytes()); h[12..16].copy_from_slice(&4u32.to_le_bytes());
        h[28..44].copy_from_slice(&xxh3_128(&[1u8, 2, 3, 4]).to_le_bytes());
        let mut data = h.to_vec(); data.extend_from_slice(&[1u8, 2, 3, 4]);
        let v1_path = ns.join("blk_0000000000000101.fgkv");
        fs::write(&v1_path, data).unwrap();
        let (t2, blocks, _snaps) = DiskKvTier::open_with_provider(dir.path(), fp, 1 << 30, generous()).unwrap();
        assert!(!v1_path.exists(), "v1 file must be unlinked on scan");
        assert_eq!(blocks.len(), 1);
        assert_eq!(t2.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 8);
    }
    #[test]
    fn free_space_below_floor_rejects_write() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 17, 1 << 30, mock(1, 1u64 << 40));
        assert!(t.enqueue_page(0x999, 0, 0, 128, Arc::from([1u8, 2, 3])));
        wait_for(&t, |t| t.dropped.load(Ordering::SeqCst) == 1);
        assert_eq!(t.writes.load(Ordering::SeqCst), 0);
        assert!(t.read_page(0x999, 3).is_none() && !page_path(&t.namespace_dir, 0x999).exists());
    }
    #[test]
    fn restart_rescan_discovers_blocks_and_snaps() {
        let dir = tempfile::tempdir().unwrap();
        {
            let t = tier(dir.path(), 0xbeef, 1 << 30, generous());
            t.enqueue_page(0xdead, 0xbeef, 5, 128, Arc::from([3u8; 8]));
            t.enqueue_snap(0x1234, Arc::from([4u8; 6]));
            wait_writes(&t, 2);
        } // Drop joins the writer.
        let (t, blocks, snaps) = DiskKvTier::open_with_provider(dir.path(), 0xbeef, 1 << 30, generous()).unwrap();
        assert!(blocks.contains(&DiscoveredBlock { hash: 0xdead, parent_hash: 0xbeef, block_idx: 5, block_len: 128 }));
        assert_eq!(snaps, vec![0x1234]);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), 2 * HEADER_LEN as u64 + 14);
        assert_eq!(&*t.read_page(0xdead, 8).unwrap(), &[3u8; 8]);
    }
    #[test]
    fn evicts_oldest_when_over_max_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 23, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        assert!(t.evictions.load(Ordering::SeqCst) >= 1);
        assert!(!page_path(&t.namespace_dir, 1).exists() && page_path(&t.namespace_dir, 2).exists());
    }
    #[test]
    fn dropped_count_and_take_acks_track_writer_drops() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 31, 1 << 30, mock(1, 1u64 << 40));
        assert!(t.enqueue_page(0x999, 0, 0, 128, Arc::from([1u8, 2, 3])));
        wait_for(&t, |t| t.dropped_count() == 1);
        let acks = t.take_acks();
        assert!(ack_contains(&acks, 0x999, DiskAckOutcome::Dropped(DiskDropReason::LowSpace)));
        assert!(acks.iter().all(|a| !a.is_snap));
        assert!(t.take_acks().is_empty());
        assert_eq!(t.dropped_count(), 1); // monotonic after drain
    }
    #[test]
    fn take_acks_reports_disk_cap_evictions() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 37, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        assert!(t.evictions.load(Ordering::SeqCst) >= 1);
        assert_eq!(t.dropped_count(), 1);
        assert!(ack_contains(&t.take_acks(), 1, DiskAckOutcome::Evicted));
        assert!(t.take_acks().is_empty());
    }
    #[test]
    fn stale_tmp_files_cleaned_on_open() {
        let dir = tempfile::tempdir().unwrap();
        { let _ = tier(dir.path(), 29, 1 << 30, generous()); }
        let stale = dir.path().join(fingerprint_hex(29)).join(".tmp-stale");
        fs::File::create(&stale).unwrap().write_all(b"junk").unwrap();
        let _ = tier(dir.path(), 29, 1 << 30, generous());
        assert!(!stale.exists());
    }
    #[test]
    fn reserve_eviction_is_deficit_bounded_and_leaf_first() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = reclaim(20_000, 1 << 20);
        // Seed four pages, then reopen so the index is seeded from the
        // filesystem with a forced coarse-mtime tie (epoch) on every file:
        // eviction must then break the tie leaf-first (block_idx DESC).
        {
            let t = tier_reserve(dir.path(), 0x6ee1, 1 << 30, provider.clone(), Some(1_000));
            for i in 0..4u64 {
                t.enqueue_page(0x1000 + i, 0, i as u32, 128, Arc::from(vec![i as u8; 100]));
            }
            wait_writes(&t, 4);
            for i in 0..4u64 {
                // Write access: SetFileTime on Windows denies read-only opens.
                std::fs::OpenOptions::new().write(true).open(page_path(&t.namespace_dir, 0x1000 + i)).unwrap()
                    .set_modified(UNIX_EPOCH).unwrap();
            }
        }
        let t = tier_reserve(dir.path(), 0x6ee1, 1 << 30, provider, Some(1_000));
        assert_eq!(t.reserve_bytes(), 1_000);
        // free 900 < reserve 1000: deficit = 1000 + 151 - 900 = 251, so
        // exactly two 151-byte leaf files (block_idx 3, then 2) are evicted.
        space.set_free(900);
        t.enqueue_page(0x1004, 0, 4, 128, Arc::from([9u8; 100]));
        wait_writes(&t, 1);
        assert_eq!(t.evictions.load(Ordering::SeqCst), 2);
        assert!(page_path(&t.namespace_dir, 0x1000).exists() && page_path(&t.namespace_dir, 0x1001).exists());
        assert!(!page_path(&t.namespace_dir, 0x1002).exists() && !page_path(&t.namespace_dir, 0x1003).exists());
        assert!(page_path(&t.namespace_dir, 0x1004).exists());
        assert!(t.free_bytes() >= 1_000 + HEADER_LEN as u64 + 100);
        let acks = t.take_acks();
        assert!(ack_contains(&acks, 0x1003, DiskAckOutcome::Evicted));
        assert!(ack_contains(&acks, 0x1002, DiskAckOutcome::Evicted));
    }
    #[test]
    fn shared_volume_unwinnable_deficit_preserves_existing_cache() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = reclaim(20_000, 1 << 20);
        let t = tier_reserve(dir.path(), 0x6ee2, 1 << 30, provider, Some(10_000));
        t.enqueue_page(0x2000, 0, 0, 128, Arc::from([1u8; 100]));
        wait_writes(&t, 1);
        space.set_free(100); // deficit ~10k >> used 151: guard must not wipe
        t.enqueue_page(0x2001, 0, 1, 128, Arc::from([2u8; 100]));
        wait_dropped(&t, 1);
        assert_eq!(t.writes.load(Ordering::SeqCst), 1);
        assert!(page_path(&t.namespace_dir, 0x2000).exists());
        assert_eq!(&*t.read_page(0x2000, 100).unwrap(), &[1u8; 100]);
        assert!(!page_path(&t.namespace_dir, 0x2001).exists());
        assert_eq!(t.last_drop_reason(), Some(DiskDropReason::LowSpace));
        assert!(ack_contains(&t.take_acks(), 0x2001, DiskAckOutcome::Dropped(DiskDropReason::LowSpace)));
    }
    #[test]
    fn oversize_record_preserves_existing_cache() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee3, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 100]));
        wait_dropped(&t, 1);
        assert_eq!(t.writes.load(Ordering::SeqCst), 1);
        assert_eq!(t.evictions.load(Ordering::SeqCst), 0);
        assert!(page_path(&t.namespace_dir, 1).exists() && !page_path(&t.namespace_dir, 2).exists());
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::Oversize, false), 1);
        assert_eq!(t.last_drop_reason(), Some(DiskDropReason::Oversize));
    }
    #[test]
    fn tracked_enqueue_returns_gen_and_committed_ack() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee4, 1 << 30, generous());
        let gen = t.enqueue_page_tracked(0x3000, 0, 0, 128, Arc::from([5u8; 4])).expect("tracked enqueue");
        wait_writes(&t, 1);
        assert_eq!(t.take_acks(), vec![DiskAck { gen, is_snap: false, hash: 0x3000, outcome: DiskAckOutcome::Committed }]);
    }
    #[test]
    fn in_flight_generation_token_prevents_stale_removal() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee5, 1 << 30, generous());
        lock_map(&t.in_flight_pages).insert(42, (2, Arc::from([2u8])));
        assert!(!remove_in_flight_gen(&t.in_flight_pages, 42, 1), "stale gen must not remove newer entry");
        assert!(lock_map(&t.in_flight_pages).contains_key(&42));
        assert!(remove_in_flight_gen(&t.in_flight_pages, 42, 2));
        assert!(!lock_map(&t.in_flight_pages).contains_key(&42));
        let g1 = t.enqueue_page_tracked(43, 0, 0, 128, Arc::from([1u8])).unwrap();
        let g2 = t.enqueue_page_tracked(43, 0, 0, 128, Arc::from([2u8])).unwrap();
        assert!(g2 > g1);
        wait_writes(&t, 2);
        assert_eq!(&*t.read_page(43, 1).unwrap(), &[2u8]);
    }
    #[test]
    fn overwrite_old_len_accounting_avoids_unneeded_eviction() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee6, 2 * (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        t.enqueue_page(1, 0, 0, 128, Arc::from([9u8; 16])); wait_writes(&t, 3);
        assert_eq!(t.evictions.load(Ordering::SeqCst), 0);
        assert!(page_path(&t.namespace_dir, 1).exists() && page_path(&t.namespace_dir, 2).exists());
        assert_eq!(&*t.read_page(1, 16).unwrap(), &[9u8; 16]);
    }
    #[test]
    fn failed_overwrite_preserves_prior_file_and_emits_no_drop() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee7, 1 << 30, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 1);
        fs::remove_file(&path).unwrap(); fs::create_dir(&path).unwrap();
        t.enqueue_page(1, 0, 0, 128, Arc::from([2u8; 4]));
        wait_for(&t, |t| t.errors.load(Ordering::SeqCst) == 1);
        assert!(path.is_dir(), "prior on-disk record must survive a failed overwrite");
        assert_eq!(t.dropped_count(), 0);
        assert!(!ack_contains(&t.take_acks(), 1, DiskAckOutcome::Dropped(DiskDropReason::IoError)));
    }
    #[test]
    fn writer_io_error_emits_drop_ack() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee8, 1 << 30, generous());
        let path = page_path(&t.namespace_dir, 0x55);
        fs::create_dir(&path).unwrap(); // rename onto a directory fails
        t.enqueue_page(0x55, 0, 0, 128, Arc::from([1u8; 4]));
        wait_dropped(&t, 1);
        assert_eq!(t.errors.load(Ordering::SeqCst), 1);
        let acks = t.take_acks();
        assert!(ack_contains(&acks, 0x55, DiskAckOutcome::Dropped(DiskDropReason::IoError)));
        assert!(t.take_acks().is_empty());
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::IoError, false), 1);
    }
    #[test]
    fn corrupt_delete_decrements_used_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ee9, 1 << 30, generous());
        t.enqueue_page(0x66, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 4);
        let path = page_path(&t.namespace_dir, 0x66);
        tamper_byte(&path, HEADER_LEN);
        assert!(t.read_page(0x66, 4).is_none());
        assert!(!path.exists());
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), 0);
    }
    #[test]
    fn permission_denied_and_lock_violations_are_transient_not_corrupt() {
        assert!(is_transient_io(&io::Error::from(io::ErrorKind::PermissionDenied)));
        assert!(is_transient_io(&io::Error::from(io::ErrorKind::WouldBlock)));
        assert!(is_transient_io(&io::Error::from_raw_os_error(32)));
        assert!(is_transient_io(&io::Error::from_raw_os_error(33)));
        assert!(!is_transient_io(&io::Error::from(io::ErrorKind::NotFound)));
        assert!(!is_transient_io(&io::Error::other("x")));
        assert!(ReadError::Transient.is_transient() && !ReadError::Corrupt.is_transient());
    }
    #[test]
    fn split_drop_counters_by_reason_and_kind() {
        let dir = tempfile::tempdir().unwrap();
        let cap = tier(dir.path(), 0x6eea, (HEADER_LEN + 16) as u64, generous());
        cap.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&cap, 1);
        cap.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&cap, 2);
        let counts = cap.drop_counts_by_reason();
        assert_eq!(counts.get(DiskDropReason::CapFull, false), 1);
        assert_eq!(counts.total(), 1);
        let low = tier(dir.path(), 0x6eeb, 1 << 30, mock(1, 1u64 << 40));
        low.enqueue_snap(9, Arc::from([1u8; 4]));
        wait_dropped(&low, 1);
        let counts = low.drop_counts_by_reason();
        assert_eq!(counts.get(DiskDropReason::LowSpace, true), 1);
        assert_eq!(counts.get(DiskDropReason::LowSpace, false), 0);
        assert_eq!(counts.total(), 1);
        assert_eq!(DiskDropReason::LowSpace.as_str(), "low_space");
    }
    #[test]
    fn enqueue_delete_removes_file_and_decrements_used_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6eec, 1 << 30, generous());
        t.enqueue_page(0x77, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 4);
        t.enqueue_delete_page(0x77);
        wait_for(&t, |t| t.used_bytes.load(Ordering::SeqCst) == 0);
        assert!(!page_path(&t.namespace_dir, 0x77).exists());
        assert!(ack_contains(&t.take_acks(), 0x77, DiskAckOutcome::Evicted));
        assert_eq!(t.dropped_count(), 0);
    }
    #[test]
    fn reserve_override_is_reported_by_gauges() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier_reserve(dir.path(), 0x6eed, 1 << 30, generous(), Some(12_345));
        assert_eq!(t.reserve_bytes(), 12_345);
        assert!(t.free_bytes() > 0);
    }
    #[test]
    fn read_ex_distinguishes_hit_miss_transient_and_corrupt() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6eee, 1 << 30, generous());
        t.enqueue_page(0xA001, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        assert_eq!(t.read_page_ex(0xA001, 4), DiskRead::Hit(vec![1u8; 4]));
        assert_eq!(t.read_page_ex(0xFFFF, 4), DiskRead::Miss);
        let path = page_path(&t.namespace_dir, 0xA001);
        fs::remove_file(&path).unwrap(); fs::create_dir(&path).unwrap();
        assert_eq!(t.read_page_ex(0xA001, 4), DiskRead::Transient, "directory open is PermissionDenied, not corruption");
        assert_eq!(t.errors.load(Ordering::SeqCst), 0);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 4, "transient must not quarantine/subtract");
        let dir2 = tempfile::tempdir().unwrap();
        let t2 = tier(dir2.path(), 0x6eef, 1 << 30, generous());
        t2.enqueue_page(0xA002, 0, 0, 128, Arc::from([2u8; 4])); wait_writes(&t2, 1);
        tamper_byte(&page_path(&t2.namespace_dir, 0xA002), HEADER_LEN);
        assert_eq!(t2.read_page_ex(0xA002, 4), DiskRead::Miss);
        assert!(t2.errors.load(Ordering::SeqCst) >= 1 && t2.used_bytes.load(Ordering::SeqCst) == 0);
    }
    #[test]
    fn max_pending_rejection_preserves_existing_file_without_drop_ack() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef0, 1 << 30, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        let _ = t.take_acks();
        t.pending_bytes.fetch_add(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert!(t.enqueue_page_tracked(1, 0, 0, 128, Arc::from([9u8; 4])).is_none());
        t.pending_bytes.fetch_sub(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert!(t.take_acks().is_empty(), "existing file must not get a destructive drop ack");
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::QueueFull, false), 1);
        assert_eq!(&*t.read_page(1, 4).unwrap(), &[1u8; 4], "prior file preserved");
    }
    #[test]
    fn evict_one_excludes_in_flight_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef1, 2 * (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(2, 0, 1, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        lock_map(&t.in_flight_pages).insert(1, (999, Arc::from([1u8; 16])));
        t.enqueue_page(3, 0, 2, 128, Arc::from([3u8; 16])); wait_writes(&t, 3);
        remove_in_flight_gen(&t.in_flight_pages, 1, 999);
        assert!(page_path(&t.namespace_dir, 1).exists(), "in-flight hash must not be evicted");
        assert!(!page_path(&t.namespace_dir, 2).exists() && page_path(&t.namespace_dir, 3).exists());
    }
    #[test]
    fn handle_delete_failure_reinserts_and_keeps_used_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef2, 1 << 30, generous());
        t.enqueue_page(0x66, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        let path = page_path(&t.namespace_dir, 0x66);
        fs::remove_file(&path).unwrap(); fs::create_dir(&path).unwrap();
        t.enqueue_delete_page(0x66);
        t.enqueue_page(0x99, 0, 0, 128, Arc::from([2u8; 4])); wait_writes(&t, 2);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), 2 * (HEADER_LEN as u64 + 4), "failed delete must not subtract");
        assert!(path.is_dir() && lock_index(&t.index).entries.contains_key(&(false, 0x66u64)));
        let acks = t.take_acks();
        assert!(!ack_contains(&acks, 0x66, DiskAckOutcome::Evicted));
        assert!(ack_contains(&acks, 0x99, DiskAckOutcome::Committed));
    }
    #[test]
    fn failed_overwrite_emits_preserved_committed_ack() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef3, 1 << 30, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        let _ = t.take_acks();
        let path = page_path(&t.namespace_dir, 1);
        fs::remove_file(&path).unwrap(); fs::create_dir(&path).unwrap();
        t.enqueue_page(1, 0, 0, 128, Arc::from([2u8; 4]));
        wait_for(&t, |t| t.errors.load(Ordering::SeqCst) == 1);
        let acks = t.take_acks();
        assert!(ack_contains(&acks, 1, DiskAckOutcome::Committed), "preserved overwrite must commit the gen, not strand it");
        assert!(!ack_contains(&acks, 1, DiskAckOutcome::Dropped(DiskDropReason::IoError)));
        assert_eq!(t.dropped_count(), 0);
    }
    #[test]
    fn writer_oversize_preserves_existing_file_without_index_entry() {
        // `old_len == 0` (index entry dropped) but `final_path.is_file()`:
        // the writer Oversize path must still preserve, not emit a drop.
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef4, (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(1, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        let _ = t.take_acks();
        assert!(lock_index(&t.index).entries.remove(&(false, 1u64)).is_some());
        t.enqueue_page_tracked(1, 0, 0, 128, Arc::from([2u8; 100])); // 151 > max_bytes
        wait_for(&t, |t| lock_vec(&t.acks).iter().any(|a| a.hash == 1 && a.outcome == DiskAckOutcome::Committed));
        let acks = t.take_acks();
        assert!(ack_contains(&acks, 1, DiskAckOutcome::Committed), "existing file must be preserved via Committed, not Dropped");
        assert!(!ack_contains(&acks, 1, DiskAckOutcome::Dropped(DiskDropReason::Oversize)));
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(&*t.read_page(1, 16).unwrap(), &[1u8; 16], "prior file preserved");
    }
    #[test]
    fn quarantine_corrupt_failure_reinserts_and_keeps_used_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef5, 1 << 30, generous());
        t.enqueue_page(0x66, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 4);
        let path = page_path(&t.namespace_dir, 0x66);
        fs::remove_file(&path).unwrap(); fs::create_dir(&path).unwrap();
        t.quarantine_corrupt(&path, false, 0x66, 4);
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), HEADER_LEN as u64 + 4, "failed quarantine must not subtract");
        assert!(path.is_dir() && lock_index(&t.index).entries.contains_key(&(false, 0x66u64)), "failed quarantine must re-insert the index entry");
    }
