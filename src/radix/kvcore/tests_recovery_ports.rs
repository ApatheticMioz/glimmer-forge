//! Ported startup-recovery/prune regressions for the single-owner core:
//! cyclic/missing-parent chains, invalid block lengths, partial-with-child,
//! orphan snapshot file sweep, and valid partial-root snapshot preservation.

use super::super::files::{blob_path, crc32, FileOps, FsOps};
use super::super::keys::BlockKey;
use super::super::publish::PutStatus;
use super::super::records::*;
use super::model_tests::{chain_key, open_cache};

fn insert_raw_page(
    conn: &rusqlite::Connection,
    hash: BlockKey,
    parent: Option<BlockKey>,
    block_idx: u32,
    block_len: u16,
    bytes: u64,
    crc: u32,
    seq: u64,
) {
    conn.execute(
        "INSERT INTO records
            (kind, hash, parent, anchor, block_idx, block_len, token_end, lineage, tier,
             bytes, state, generation, seq, crc, hits, range_start, range_end)
         VALUES (0,?1,?2,NULL,?3,?4,?5,'raw',NULL,?6,1,1,?7,?8,0,0,0)",
        rusqlite::params![
            hash.to_bytes().as_slice(),
            parent.map(|p| p.to_bytes().to_vec()),
            block_idx as i64,
            block_len as i64,
            ((block_idx as usize + 1) * 128) as i64,
            bytes as i64,
            seq as i64,
            crc as i64,
        ],
    )
    .unwrap();
}

#[test]
fn startup_prunes_cyclic_missing_parent_invalid_len_and_partial_with_child() {
    let dir = tempfile::tempdir().unwrap();
    {
        let c = open_cache(dir.path(), 100_000);
        let payload = b"data";
        let crc = crc32(payload);
        let put_blob = |k: BlockKey| {
            let path = blob_path(dir.path(), RecordKind::Page, k);
            FsOps.publish(&path, payload).unwrap();
        };
        let root = chain_key("ok", 0);
        let child = chain_key("ok", 1);
        let cyc_a = chain_key("cyc", 0);
        let cyc_b = chain_key("cyc", 1);
        let miss = chain_key("miss", 1);
        let badlen = chain_key("badlen", 0);
        let part_root = chain_key("part", 0);
        let part_child = chain_key("part", 1);
        let snap = BlockKey(0xABCD_1234);
        for k in [root, child, cyc_a, cyc_b, miss, badlen, part_root, part_child] {
            put_blob(k);
        }
        FsOps.publish(&blob_path(dir.path(), RecordKind::Snap, snap), payload).unwrap();
        let conn = c.db.conn();
        insert_raw_page(conn, root, None, 0, 128, 4, crc, 1);
        insert_raw_page(conn, child, Some(root), 1, 128, 4, crc, 2);
        // cycle: a(idx1) -> b(idx0) -> a
        insert_raw_page(conn, cyc_a, Some(cyc_b), 1, 128, 4, crc, 3);
        insert_raw_page(conn, cyc_b, Some(cyc_a), 0, 128, 4, crc, 4);
        // missing parent
        insert_raw_page(conn, miss, Some(chain_key("absent", 0)), 1, 128, 4, crc, 5);
        // block_len > page_tokens
        insert_raw_page(conn, badlen, None, 0, 200, 4, crc, 6);
        // partial root with a child is invalid (and its child inherits)
        insert_raw_page(conn, part_root, None, 0, 64, 4, crc, 7);
        insert_raw_page(conn, part_child, Some(part_root), 1, 64, 4, crc, 8);
        conn.execute(
            "INSERT INTO records
                (kind, hash, parent, anchor, block_idx, block_len, token_end, lineage, tier,
                 bytes, state, generation, seq, crc, hits, range_start, range_end)
             VALUES (1,?1,NULL,?2,1,0,256,'ok',0,4,1,1,9,?3,0,0,0)",
            rusqlite::params![
                snap.to_bytes().as_slice(),
                child.to_bytes().as_slice(),
                crc as i64,
            ],
        )
        .unwrap();
    }
    let c2 = open_cache(dir.path(), 100_000);
    let rep = c2.recovery_report();
    assert_eq!(rep.orphan_pages, 6, "{rep:?}");
    assert!(rep.rows_loaded >= 2, "{rep:?}");
    assert!(c2.tree.contains(chain_key("ok", 0)));
    assert!(c2.tree.contains(chain_key("ok", 1)));
    assert!(c2.snapped(BlockKey(0xABCD_1234)).is_some());
    assert!(!c2.tree.contains(chain_key("cyc", 0)));
    assert!(!c2.tree.contains(chain_key("cyc", 1)));
    assert!(!c2.tree.contains(chain_key("miss", 1)));
    assert!(!c2.tree.contains(chain_key("badlen", 0)));
    assert!(!c2.tree.contains(chain_key("part", 0)));
    assert_eq!(c2.used_bytes(), 12, "valid closure root+child+snap kept, invalid pruned");
    c2.check_invariants().unwrap();
}

#[test]
fn startup_keeps_valid_partial_root_snapshot_and_sweeps_orphan_snap_file() {
    let dir = tempfile::tempdir().unwrap();
    let root = chain_key("partial_root", 0);
    let snap_key = BlockKey(0xABCD_0001);
    {
        let mut c = open_cache(dir.path(), 100_000);
        c.put_page_with_slot(root, None, 0, 64, "P", None).unwrap();
        assert!(c.spill_page(root, 8));
        let (st, err) = c.put_snap(snap_key, root, 0, "P", 8, SnapTier::Reply);
        assert_eq!(st, PutStatus::Durable, "{err:?}");
    }
    let orphan = blob_path(dir.path(), RecordKind::Snap, BlockKey(0xDEAD_9999));
    std::fs::create_dir_all(orphan.parent().unwrap()).unwrap();
    std::fs::write(&orphan, b"orphan-snap").unwrap();
    let mut c2 = open_cache(dir.path(), 100_000);
    let rep = c2.recovery_report();
    assert_eq!(rep.orphan_files_removed, 1, "{rep:?}");
    assert!(!orphan.exists());
    assert!(c2.snapped(snap_key).is_some());
    assert!(c2.tree.contains(root));
    let restored = c2.restore(&[root]);
    assert_eq!(restored.selected, Some(snap_key), "{restored:?}");
    assert_eq!(restored.final_reason, "ok", "{restored:?}");
    c2.check_invariants().unwrap();
}
