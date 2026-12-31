    use super::*;
    use super::disk_tier_types::DiskKvState;
    use xxhash_rust::xxh3::xxh3_128;
    use std::sync::atomic::AtomicBool;
    use std::time::{Duration, Instant, UNIX_EPOCH};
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
    /// Blocks the writer's first armed `volume_space` call, so tests can
    /// fill the bounded job queue deterministically while the writer is
    /// parked in `recv`->`volume_space` rather than racing its drain.
    struct BlockingSpace { armed: AtomicBool, blocked: AtomicBool, released: AtomicBool }
    impl FreeSpaceProvider for BlockingSpace {
        fn volume_space(&self, _path: &Path) -> Option<(u64, u64)> {
            if self.armed.load(Ordering::SeqCst) && !self.blocked.swap(true, Ordering::SeqCst) {
                while !self.released.load(Ordering::SeqCst) { std::thread::sleep(Duration::from_millis(1)); }
            }
            Some((u64::MAX / 2, 1u64 << 40))
        }
    }
    fn blocking() -> (Arc<BlockingSpace>, Arc<dyn FreeSpaceProvider>) {
        let space = Arc::new(BlockingSpace { armed: AtomicBool::new(false), blocked: AtomicBool::new(false), released: AtomicBool::new(false) });
        (space.clone(), space)
    }
    fn wait_blocked(space: &BlockingSpace) {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !space.blocked.load(Ordering::SeqCst) { assert!(Instant::now() < deadline, "writer did not block"); std::thread::sleep(Duration::from_millis(1)); }
    }
    /// Enqueue `QUEUE_CAPACITY` distinct filler pages into a blocked
    /// writer's queue; every one must be accepted (the writer is parked,
    /// so nothing drains and pending bytes stay far below the cap).
    fn fill_queue(t: &DiskKvTier, first: u64) {
        for i in 0..QUEUE_CAPACITY as u64 {
            assert!(t.enqueue_page_tracked(first + i, 0, 0, 128, Arc::from([1u8; 4])).is_some(), "filler {i} must queue");
        }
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
        LayoutFingerprintInputs { model_path: path, n_global_layers: 8, n_swa_layers: 4, swa_kv_type, swa_window: 2048, loras, projections: &[] }
    }
    fn inputs_with_projection<'a>(path: &'a Path, projection: &'a [(String, f32, u128)]) -> LayoutFingerprintInputs<'a> {
        LayoutFingerprintInputs { model_path: path, n_global_layers: 8, n_swa_layers: 4, swa_kv_type: "q4_1", swa_window: 2048, loras: &[], projections: projection }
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
    fn fingerprint_projection_content_hash_invalidates_same_name_edit() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.gguf");
        fs::write(&path, (0..3 * 1024 * 1024 + 7).map(|i| (i % 251) as u8).collect::<Vec<_>>()).unwrap();
        let proj_path = dir.path().join("vectors.gguf");
        fs::write(&proj_path, b"direction.1\x01\x02\x03").unwrap();
        let hash1 = crate::radix::hash_file_content(&proj_path).unwrap();
        let proj1: [(String, f32, u128); 1] = [("vectors.gguf".to_string(), 1.0, hash1)];
        let base = compute_layout_fingerprint(&inputs_with_projection(&path, &proj1)).unwrap();
        // Same name and dose, identical content: stable.
        assert_eq!(base, compute_layout_fingerprint(&inputs_with_projection(&path, &proj1)).unwrap());
        // Editing the vector file in place (same filename, same dose) must
        // change the fingerprint, or stale projected KV would be served.
        fs::write(&proj_path, b"direction.1\x01\x02\x04").unwrap();
        let hash2 = crate::radix::hash_file_content(&proj_path).unwrap();
        assert_ne!(hash1, hash2);
        let proj2: [(String, f32, u128); 1] = [("vectors.gguf".to_string(), 1.0, hash2)];
        assert_ne!(base, compute_layout_fingerprint(&inputs_with_projection(&path, &proj2)).unwrap());
        // A dose change with the same content also invalidates.
        let proj_dose: [(String, f32, u128); 1] = [("vectors.gguf".to_string(), 0.5, hash2)];
        assert_ne!(compute_layout_fingerprint(&inputs_with_projection(&path, &proj2)).unwrap(), compute_layout_fingerprint(&inputs_with_projection(&path, &proj_dose)).unwrap());
        // Any projection changes the fingerprint vs none.
        assert_ne!(compute_layout_fingerprint(&inputs(&path, "q4_1", &[])).unwrap(), base);
        assert!(crate::radix::hash_file_content(&dir.path().join("missing.gguf")).is_err());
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
        // CapFull victims are evictions, not incoming drops.
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(t.drop_counts_by_reason().total(), 0);
        assert_eq!(t.evictions_by_reason().get(DiskDropReason::CapFull, false), 1);
        assert_eq!(t.evictions_by_reason().total(), 1);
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
        // CapFull victim: eviction counter only, no drop accounting.
        assert_eq!(cap.dropped_count(), 0);
        assert_eq!(cap.drop_counts_by_reason().total(), 0);
        assert_eq!(cap.evictions_by_reason().get(DiskDropReason::CapFull, false), 1);
        assert_eq!(cap.evictions_by_reason().total(), 1);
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
        assert_eq!(t.read_page_ex(0xA001, 4), DiskRead::Hit(Arc::from([1u8; 4])));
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
        // Already durable: a duplicate skip, not QueueFullBytes loss.
        assert_eq!(t.dropped_duplicate(), 1);
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::QueueFullBytes, false), 0);
        assert_eq!(t.pending_jobs(), 0);
        t.pending_bytes.fetch_sub(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert!(t.take_acks().is_empty(), "existing file must not get a destructive drop ack");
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
        assert_eq!(t.evictions.load(Ordering::SeqCst), 0, "failed delete must not increment evictions");
        let acks = t.take_acks();
        assert!(!ack_contains(&acks, 0x66, DiskAckOutcome::Evicted));
        assert!(ack_contains(&acks, 0x99, DiskAckOutcome::Committed));
    }
    #[test]
    fn noop_delete_does_not_increment_evictions() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x6ef6, 1 << 30, generous());
        t.enqueue_delete_page(0xDEAD);
        wait_for(&t, |t| t.pending_jobs() == 0);
        assert_eq!(t.evictions.load(Ordering::SeqCst), 0, "missing file delete is a no-op");
        assert!(!ack_contains(&t.take_acks(), 0xDEAD, DiskAckOutcome::Evicted));
        t.remove_record_now(false, 0xBEEF);
        assert_eq!(t.evictions.load(Ordering::SeqCst), 0, "synchronous prune no-op must not increment evictions");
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
    #[test]
    fn queue_full_jobs_and_bytes_are_independent() {
        // Jobs: fill the bounded channel with a parked writer.
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = blocking();
        let t = tier(dir.path(), 0x7001, 1 << 30, provider);
        space.armed.store(true, Ordering::SeqCst);
        assert!(t.enqueue_page_tracked(0x100, 0, 0, 128, Arc::from([1u8; 4])).is_some());
        wait_blocked(&space);
        fill_queue(&t, 0x2000);
        assert_eq!(t.pending_jobs(), 1 + QUEUE_CAPACITY as u64);
        assert_eq!(t.pending_bytes(), 4 * (1 + QUEUE_CAPACITY as u64));
        assert!(t.enqueue_page_tracked(0x9999, 0, 0, 128, Arc::from([1u8; 4])).is_none());
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::QueueFullJobs, false), 1);
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::QueueFullBytes, false), 0);
        assert_eq!(t.pending_jobs(), 1 + QUEUE_CAPACITY as u64, "rejected job must roll back pending");
        space.released.store(true, Ordering::SeqCst);
        wait_writes(&t, 1 + QUEUE_CAPACITY as u64);
        wait_for(&t, |t| t.pending_jobs() == 0 && t.pending_bytes() == 0);
        // Bytes: saturate only the pending-byte budget, fresh hash.
        let dir2 = tempfile::tempdir().unwrap();
        let t2 = tier(dir2.path(), 0x7002, 1 << 30, generous());
        t2.pending_bytes.fetch_add(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert!(t2.enqueue_page_tracked(0x1234, 0, 0, 128, Arc::from([1u8; 4])).is_none());
        t2.pending_bytes.fetch_sub(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert_eq!(t2.drop_counts_by_reason().get(DiskDropReason::QueueFullBytes, false), 1);
        assert_eq!(t2.drop_counts_by_reason().get(DiskDropReason::QueueFullJobs, false), 0);
        assert_eq!(t2.pending_jobs(), 0);
        assert_eq!(t2.dropped_duplicate(), 0, "fresh hash is a real drop, not a duplicate");
    }
    #[test]
    fn dropped_duplicate_on_reenqueue_of_durable_page() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x7003, 1 << 30, generous());
        t.enqueue_page(0xD001, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        let _ = t.take_acks();
        t.pending_bytes.fetch_add(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert!(t.enqueue_page_tracked(0xD001, 0, 0, 128, Arc::from([9u8; 4])).is_none());
        t.pending_bytes.fetch_sub(MAX_PENDING_BYTES, Ordering::SeqCst);
        assert_eq!(t.dropped_duplicate(), 1);
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(t.drop_counts_by_reason().total(), 0);
        assert!(t.take_acks().is_empty());
        assert_eq!(&*t.read_page(0xD001, 4).unwrap(), &[1u8; 4]);
        assert_eq!(t.stats().dropped_duplicate, 1);
    }
    #[test]
    fn rejected_duplicate_gen_keeps_gen1_in_flight_readable() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = blocking();
        let t = tier(dir.path(), 0x7004, 1 << 30, provider);
        space.armed.store(true, Ordering::SeqCst);
        let gen1 = t.enqueue_page_tracked(0xCAFE, 0, 0, 128, Arc::from([1u8, 1])).expect("gen1 queues");
        wait_blocked(&space);
        fill_queue(&t, 0x3000);
        assert!(t.enqueue_page_tracked(0xCAFE, 0, 0, 128, Arc::from([2u8, 2])).is_none(), "gen2 must be QueueFullJobs");
        assert_eq!(t.drop_counts_by_reason().get(DiskDropReason::QueueFullJobs, false), 1);
        // The rejected gen2 must not have clobbered gen1.
        let entry = lock_map(&t.in_flight_pages).get(&0xCAFE).cloned().expect("gen1 still in flight");
        assert_eq!((entry.0, &*entry.1), (gen1, &[1u8, 1][..]));
        assert_eq!(&*t.read_page(0xCAFE, 2).unwrap(), &[1u8, 1], "concurrent read sees gen1");
        space.released.store(true, Ordering::SeqCst);
        wait_writes(&t, 1 + QUEUE_CAPACITY as u64);
        assert_eq!(&*t.read_page(0xCAFE, 2).unwrap(), &[1u8, 1]);
    }
    #[test]
    fn cap_full_evicts_deep_leaf_before_hot_root() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x7005, 2 * (HEADER_LEN + 16) as u64, generous());
        t.enqueue_page(0xA0, 0, 0, 128, Arc::from([1u8; 16])); wait_writes(&t, 1);
        t.enqueue_page(0xA2, 0, 2, 128, Arc::from([2u8; 16])); wait_writes(&t, 2);
        wait_for(&t, |t| lock_map(&t.in_flight_pages).is_empty());
        // Hot root: a disk hit touches its in-memory mtime.
        assert_eq!(&*t.read_page(0xA0, 16).unwrap(), &[1u8; 16]);
        t.enqueue_page(0xA1, 0, 1, 128, Arc::from([3u8; 16])); wait_writes(&t, 3);
        assert!(page_path(&t.namespace_dir, 0xA0).exists(), "hot root survives");
        assert!(!page_path(&t.namespace_dir, 0xA2).exists(), "deep leaf evicted first");
        assert!(page_path(&t.namespace_dir, 0xA1).exists());
        assert_eq!(t.evictions_by_reason().get(DiskDropReason::CapFull, false), 1);
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(t.stats().evictions_by_reason.get(DiskDropReason::CapFull, false), 1);
    }
    #[test]
    fn low_space_evicts_deep_leaf_before_hot_root() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = reclaim(20_000, 1 << 20);
        {
            let t = tier_reserve(dir.path(), 0x7006, 1 << 30, provider.clone(), Some(1_000));
            t.enqueue_page(0xB0, 0, 0, 128, Arc::from([1u8; 200])); wait_writes(&t, 1);
            t.enqueue_page(0xB2, 0, 2, 128, Arc::from([2u8; 200])); wait_writes(&t, 2);
            for h in [0xB0u64, 0xB2] {
                std::fs::OpenOptions::new().write(true).open(page_path(&t.namespace_dir, h)).unwrap().set_modified(UNIX_EPOCH).unwrap();
            }
        }
        let t = tier_reserve(dir.path(), 0x7006, 1 << 30, provider, Some(1_000));
        assert_eq!(&*t.read_page(0xB0, 200).unwrap(), &[1u8; 200], "touch the root");
        space.set_free(900); // one 251-byte leaf reclaims past reserve + new 67-byte record
        t.enqueue_page(0xB3, 0, 3, 128, Arc::from([3u8; 16])); wait_writes(&t, 1);
        assert!(page_path(&t.namespace_dir, 0xB0).exists(), "hot root survives LowSpace");
        assert!(!page_path(&t.namespace_dir, 0xB2).exists(), "deep leaf evicted");
        assert!(page_path(&t.namespace_dir, 0xB3).exists());
        assert_eq!(t.evictions_by_reason().get(DiskDropReason::LowSpace, false), 1);
        assert_eq!(t.dropped_count(), 0);
        assert_eq!(t.drop_counts_by_reason().total(), 0);
    }
    #[test]
    fn read_hit_touches_index_mtime() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0x7007, 1 << 30, generous());
        t.enqueue_page(0xE001, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        wait_for(&t, |t| !lock_map(&t.in_flight_pages).contains_key(&0xE001u64));
        lock_index(&t.index).entries.get_mut(&(false, 0xE001u64)).unwrap().mtime = UNIX_EPOCH;
        assert_eq!(&*t.read_page(0xE001, 4).unwrap(), &[1u8; 4]);
        let mtime = lock_index(&t.index).entries[&(false, 0xE001u64)].mtime;
        assert!(mtime > UNIX_EPOCH, "disk hit must refresh in-memory mtime");
    }
    #[test]
    fn delete_under_queue_full_drains_retry_queue() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = blocking();
        let t = tier(dir.path(), 0x7008, 1 << 30, provider);
        t.enqueue_page(0xD001, 0, 0, 128, Arc::from([1u8; 4])); wait_writes(&t, 1);
        t.enqueue_snap(0xD002, Arc::from([2u8; 4])); wait_writes(&t, 2);
        space.armed.store(true, Ordering::SeqCst);
        assert!(t.enqueue_page_tracked(0x100, 0, 0, 128, Arc::from([1u8; 4])).is_some());
        wait_blocked(&space);
        fill_queue(&t, 0x4000);
        t.enqueue_delete_page(0xD001);
        t.enqueue_delete_snap(0xD002);
        assert_eq!(t.pending_deletes(), 2, "full queue must retry, not drop");
        assert!(page_path(&t.namespace_dir, 0xD001).exists(), "not yet deleted while parked");
        space.released.store(true, Ordering::SeqCst);
        wait_for(&t, |t| !page_path(&t.namespace_dir, 0xD001).exists() && !snap_path(&t.namespace_dir, 0xD002).exists());
        wait_writes(&t, 2 + 1 + QUEUE_CAPACITY as u64);
        assert_eq!(t.pending_deletes(), 0);
        wait_for(&t, |t| t.pending_jobs() == 0);
    }
    #[test]
    fn refresh_free_space_updates_gauges_and_is_rate_limited() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = reclaim(1_000, 1 << 20);
        let t = tier_reserve(dir.path(), 0x7009, 1 << 30, provider, Some(1_000));
        assert_eq!((t.free_bytes(), t.reserve_bytes()), (1_000, 1_000));
        space.set_free(5_000);
        assert!(t.refresh_free_space(), "first refresh always queries");
        assert_eq!(t.free_bytes(), 5_000);
        space.set_free(6_000);
        assert!(!t.refresh_free_space(), "within 1s the refresh is rate-limited");
        assert_eq!(t.free_bytes(), 5_000, "rate-limited refresh leaves gauges untouched");
        let stats = t.stats();
        assert_eq!((stats.free_bytes, stats.reserve_bytes, stats.pending_jobs), (5_000, 1_000, 0));
    }
    #[test]
    fn drop_reason_names_and_indices_are_stable() {
        assert_eq!(DiskDropReason::COUNT, 7);
        assert_eq!((DiskDropReason::QueueFullJobs.as_str(), DiskDropReason::QueueFullJobs.as_index()), ("queue_full_jobs", 4));
        assert_eq!((DiskDropReason::QueueFullBytes.as_str(), DiskDropReason::QueueFullBytes.as_index()), ("queue_full_bytes", 5));
        assert_eq!((DiskDropReason::Closed.as_str(), DiskDropReason::Closed.as_index()), ("closed", 6));
    }
    #[test]
    fn deferred_delete_after_queued_write_leaves_no_resurrected_file() {
        let dir = tempfile::tempdir().unwrap();
        let (space, provider) = blocking();
        let t = tier(dir.path(), 0x7010, 1 << 30, provider);
        space.armed.store(true, Ordering::SeqCst);
        // Block the writer on the first job so subsequent writes + retry delete stay queued.
        assert!(t.enqueue_page_tracked(0x100, 0, 0, 128, Arc::from([1u8; 4])).is_some());
        wait_blocked(&space);
        // Fill queue with `0xBEEF_0001` LAST so the queued write runs AFTER the queue fills.
        for i in 0..(QUEUE_CAPACITY as u64 - 1) {
            assert!(t.enqueue_page_tracked(0x5000 + i, 0, 0, 128, Arc::from([1u8; 4])).is_some());
        }
        assert!(t.enqueue_page_tracked(0xBEEF_0001, 0, 0, 128, Arc::from([7u8; 4])).is_some());
        t.enqueue_delete_page(0xBEEF_0001);
        assert_eq!(t.pending_deletes(), 1, "delete must enter retry queue while channel is full");
        space.released.store(true, Ordering::SeqCst);
        wait_for(&t, |t| t.pending_jobs() == 0 && t.pending_deletes() == 0);
        assert!(!page_path(&t.namespace_dir, 0xBEEF_0001).exists(), "delete must not run before queued write and resurrect file");
        assert!(t.read_page(0xBEEF_0001, 4).is_none());
    }
    #[test]
    fn evict_one_evicts_snap_before_root_page_on_block_idx_tie() {
        let dir = tempfile::tempdir().unwrap();
        let rec = (HEADER_LEN + 16) as u64;
        {
            let t = tier(dir.path(), 0x7011, 2 * rec, generous());
            t.enqueue_page(0x10, 0, 0, 128, Arc::from([1u8; 16]));
            t.enqueue_snap_tracked_at(0x20, 0, Arc::from([2u8; 16]));
            wait_writes(&t, 2);
            std::fs::OpenOptions::new().write(true).open(page_path(&t.namespace_dir, 0x10)).unwrap().set_modified(UNIX_EPOCH).unwrap();
            std::fs::OpenOptions::new().write(true).open(snap_path(&t.namespace_dir, 0x20)).unwrap().set_modified(UNIX_EPOCH).unwrap();
        }
        let t = tier(dir.path(), 0x7011, 2 * rec, generous());
        t.enqueue_page(0x30, 0, 0, 128, Arc::from([3u8; 16]));
        wait_writes(&t, 1);
        assert!(page_path(&t.namespace_dir, 0x10).exists(), "root page survives tie with snap");
        assert!(!snap_path(&t.namespace_dir, 0x20).exists(), "snap evicted before root page on block_idx=0 tie");
    }
    #[test]
    fn evict_one_uses_real_snap_block_idx() {
        let dir = tempfile::tempdir().unwrap();
        let rec = (HEADER_LEN + 16) as u64;
        {
            let t = tier(dir.path(), 0x7012, 2 * rec, generous());
            t.enqueue_page(0x11, 0, 1, 128, Arc::from([1u8; 16]));
            t.enqueue_snap_tracked_at(0x22, 5, Arc::from([2u8; 16]));
            wait_writes(&t, 2);
            std::fs::OpenOptions::new().write(true).open(page_path(&t.namespace_dir, 0x11)).unwrap().set_modified(UNIX_EPOCH).unwrap();
            std::fs::OpenOptions::new().write(true).open(snap_path(&t.namespace_dir, 0x22)).unwrap().set_modified(UNIX_EPOCH).unwrap();
        }
        let t = tier(dir.path(), 0x7012, 2 * rec, generous());
        t.enqueue_page(0x33, 0, 0, 128, Arc::from([3u8; 16]));
        wait_writes(&t, 1);
        assert!(page_path(&t.namespace_dir, 0x11).exists(), "shallower page survives");
        assert!(!snap_path(&t.namespace_dir, 0x22).exists(), "deep snap at block_idx=5 evicted first");
    }

    fn writer_ctx_for(t: &DiskKvTier) -> WriterCtx {
        WriterCtx {
            ns_dir: t.namespace_dir.clone(),
            max_bytes: u64::MAX,
            reserve_override: None,
            provider: t.provider.clone(),
            pages: t.in_flight_pages.clone(),
            snaps: t.in_flight_snaps.clone(),
            index: t.index.clone(),
            writes: t.writes.clone(),
            errors: t.errors.clone(),
            evictions: t.evictions.clone(),
            dropped: t.dropped.clone(),
            used_bytes: t.used_bytes.clone(),
            acks: t.acks.clone(),
            drop_counts: t.drop_counts.clone(),
            evictions_by_reason: t.evictions_by_reason.clone(),
            last_drop_reason: t.last_drop_reason.clone(),
            free_bytes: t.free_bytes_gauge.clone(),
            reserve_bytes: t.reserve_bytes_gauge.clone(),
            pending_bytes: t.pending_bytes.clone(),
            pending_jobs: t.pending_jobs.clone(),
            jobs_done: t.jobs_done.clone(),
            space_cv: t.space_cv.clone(),
            delete_retry: t.delete_retry.clone(), warmup: t.warmup.clone(),
            before_unlink: t.test_before_unlink.clone(),
        }
    }

    #[test]
    fn concurrent_eviction_and_quarantine_subtract_used_bytes_once() {
        let dir = tempfile::tempdir().unwrap();
        let t = std::sync::Arc::new(tier(dir.path(), 0x7013, 1 << 30, generous()));
        t.enqueue_page(0x66, 0, 0, 128, Arc::from([1u8; 4]));
        wait_writes(&t, 1);
        let used = HEADER_LEN as u64 + 4;
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), used);
        // Both eviction and quarantine must reach the hook before either
        // unlinks, so the file/index race below is guaranteed to overlap.
        // The timeout keeps a regression from hanging the test forever.
        let rendezvous = std::sync::Arc::new((
            std::sync::Mutex::new(0usize),
            std::sync::Condvar::new(),
        ));
        let hook_state = rendezvous.clone();
        *t.test_before_unlink.lock().unwrap() = Some(std::sync::Arc::new(move || {
            let (arrived, ready) = &*hook_state;
            let mut count = arrived.lock().unwrap();
            *count += 1;
            ready.notify_all();
            let (count, _) = ready
                .wait_timeout_while(count, Duration::from_secs(10), |n| *n < 2)
                .unwrap();
            assert!(*count >= 2, "eviction and quarantine must rendezvous in the hook");
        }));
        let path = page_path(&t.namespace_dir, 0x66);
        let t1 = t.clone();
        let t2 = t.clone();
        let h1 = std::thread::spawn(move || {
            let ctx = writer_ctx_for(&t1);
            evict_one(&ctx, Path::new("<not-the-victim>"), DiskDropReason::CapFull)
        });
        let h2 = std::thread::spawn(move || {
            t2.quarantine_corrupt(&path, false, 0x66, 4);
        });
        let evicted = h1.join().unwrap();
        h2.join().unwrap();
        *t.test_before_unlink.lock().unwrap() = None;
        assert_eq!(
            *rendezvous.0.lock().unwrap(),
            2,
            "eviction and quarantine must each run the before-unlink hook once"
        );
        assert_eq!(t.used_bytes.load(Ordering::SeqCst), 0, "used_bytes must be subtracted exactly once");
        assert!(!page_path(&t.namespace_dir, 0x66).exists());
        assert!(
            !lock_index(&t.index).entries.contains_key(&(false, 0x66u64)),
            "the shared entry must be removed exactly once"
        );
        let acks = t.take_acks();
        let evicted_acks = acks
            .iter()
            .filter(|a| a.hash == 0x66 && a.outcome == DiskAckOutcome::Evicted)
            .count();
        assert!(evicted_acks <= 1, "at most one owner may emit an eviction ack: {acks:?}");
        assert_eq!(
            evicted.is_some(),
            evicted_acks == 1,
            "eviction return value must match the single eviction ack"
        );
    }

    #[test]
    fn touch_mtime_survives_restart_and_drives_eviction_order() {
        let dir = tempfile::tempdir().unwrap();
        let rec = HEADER_LEN as u64 + 16;
        let fp = 0x7014;
        {
            let t = tier(dir.path(), fp, 2 * rec, generous());
            // B is written first (older on disk); A is newer on disk.
            t.enqueue_page(0xB, 0, 0, 128, Arc::from([1u8; 16]));
            wait_writes(&t, 1);
            std::thread::sleep(Duration::from_millis(20));
            t.enqueue_page(0xA, 0, 0, 128, Arc::from([2u8; 16]));
            wait_writes(&t, 2);
            std::thread::sleep(Duration::from_millis(20));
            // Touch B through a disk read so its LRU mtime becomes newest.
            assert_eq!(&*t.read_page(0xB, 16).unwrap(), &[1u8; 16]);
        }
        {
            let t = tier(dir.path(), fp, 2 * rec, generous());
            t.enqueue_page(0xC, 0, 0, 128, Arc::from([3u8; 16]));
            wait_writes(&t, 1);
            assert!(page_path(&t.namespace_dir, 0xB).exists(), "touched B must survive restart + eviction");
            assert!(!page_path(&t.namespace_dir, 0xA).exists(), "untouched older A is evicted");
            assert!(page_path(&t.namespace_dir, 0xC).exists());
        }
    }

    #[test]
    fn nonblocking_tier_waits_for_ready_before_indexed_writes() {
        let dir = tempfile::tempdir().unwrap();
        let t = DiskKvTier::open_with_provider_and_reserve_nonblocking(dir.path(), 0xD15C, 1 << 30, generous(), None).unwrap().0;
        assert!(t.wait_ready_timeout(Duration::from_secs(10)), "warm-up must complete");
        assert_eq!(t.disk_kv_state(), DiskKvState::Ready);
        assert!(t.is_ready());
        assert!(t.scanned_files() >= 1, "scan must have counted directory entries");
        t.enqueue_page(0x1, 0, 0, 128, Arc::from([7u8; 4]));
        wait_writes(&t, 1);
        assert_eq!(t.indexed_bytes(), HEADER_LEN as u64 + 4);
        assert_eq!(&*t.read_page(0x1, 4).unwrap(), &[7u8; 4]);
        let stats = t.stats();
        assert_eq!(stats.disk_kv_state, DiskKvState::Ready);
        assert_eq!(stats.indexed_bytes, HEADER_LEN as u64 + 4);
    }

    #[test]
    fn wait_for_write_room_drains_burst_with_zero_drops() {
        let dir = tempfile::tempdir().unwrap();
        let t = tier(dir.path(), 0xB057, 2 << 30, generous());
        assert!(!t.wait_for_write_room((MAX_PENDING_BYTES as usize) + 1, Duration::from_millis(10), Duration::from_millis(50)));
        // Burst 320 MiB (> 256 MiB MAX_PENDING_BYTES) in 1 MiB payloads.
        let payload: Arc<[u8]> = Arc::from(vec![0x5Au8; 1024 * 1024]);
        for i in 1..=320u64 {
            assert!(t.wait_for_write_room(payload.len(), Duration::from_millis(100), Duration::from_secs(10)), "page {i} waited for room");
            assert!(t.enqueue_page_tracked_ex(i, 0, 0, 128, Arc::clone(&payload)).is_ok(), "page {i} enqueued without drop");
        }
        wait_writes(&t, 320);
        assert_eq!(t.dropped_count(), 0, "burst over MAX_PENDING_BYTES must not drop");
    }
