//! Third hostile CPU-only attack pass (new invariants + residual bug probes).

use super::kvcore::components::{ComponentKind, WindowRule};
use super::kvcore::files::{FileOps, FsOps};
use super::kvcore::keys::{BlockKey, NamespaceKey, PAGE_TOKENS};
use super::kvcore::machine::CacheStateMachine;
use super::kvcore::publish::PutStatus;
use super::kvcore::records::*;
use super::kvcore::tail::TailRule;
use super::{RadixKvManager, SnapTier};
use crate::engine::{PagedKvPool, SwaKvType};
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
fn attack_swa_and_draft_windows_must_fit_physical_ring() {
    // 2128 tokens wraps the 33-page SWA ring: core rule asks for 34 logical
    // pages (0..34), but the ring only has 33 slots, so page 0 and page 33
    // alias slot 0. The adapter capture range must never exceed the ring or
    // include a logical page outside the ring-covered token span.
    let swa = super::tail_blocks::swa_reachable_range(2128);
    assert!(
        swa.len() <= super::tail_blocks::SWA_RING_PAGES,
        "SWA capture range {:?} has {} pages > ring capacity {} (duplicate ring slots)",
        swa,
        swa.len(),
        super::tail_blocks::SWA_RING_PAGES
    );
    // DFlash: 2720 tokens leaves 128 tokens outside the 2592-token ring
    // (ring covers 128..2720). Core draft margin 2608 starts at page 0 whose
    // tokens 0..127 have already been overwritten/aliased by 2592..2719.
    let draft = super::tail_blocks::draft_reachable_range(2720);
    assert!(
        draft.start >= 1,
        "DFlash capture range {:?} starts before ring-covered page (first page aliases future tokens)",
        draft
    );
}

#[test]
fn attack_adapter_unbound_null_stream_must_error_not_fabricate() {
    // Null stream + unbound (null/0-byte) pools is an invalid capture state:
    // N5 requires capture errors to propagate and must never fabricate KV.
    let mut rkv = RadixKvManager::new_with_tiers(8, 128, 0, None, std::ptr::null_mut()).unwrap();
    let mut kv = adapter_disk_kv(); // n_global_layers=1 -> page_bytes=40960
    let tokens: Vec<u32> = (1..=512).collect();
    let page_tbl = vec![0, 1, 2, 3];
    let res = rkv.insert_prefix(
        &mut kv,
        None,
        &tokens,
        &page_tbl,
        0,
        0,
        None,
        std::ptr::null_mut(),
    );
    assert!(
        res.is_err(),
        "null stream + unbound pools must error, not fabricate synthetic payloads and admit snapshot"
    );
    assert_eq!(rkv.core().snaps.len(), 0, "failed capture must not admit snapshot");
}

#[test]
fn attack_snapshot_tail_closure_must_cover_reachable_window() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let mut keys = Vec::new();
    let mut parent = None;
    for i in 0..20usize {
        let h = BlockKey(0x3100 + i as u128);
        c.put_page(h, parent, i as u32, "L").unwrap();
        keys.push(h);
        parent = Some(h);
    }
    let rule = TailRule::Swa(WindowRule::new(2112, 64));
    let tails = c
        .insert_window_tail_blocks(ComponentKind::Swa, keys[19], 2560, rule, 4)
        .unwrap();
    assert_eq!(tails.len(), 33);
    for t in &tails {
        assert!(c.spill_tail_block(*t, 4));
    }
    let snap_key = BlockKey(0x4444);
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
    drop(c);
    // Corrupt metadata: drop one snap_tail_deps edge. Recovery must detect
    // the incomplete SWA tail window (not silently restore partial ring).
    {
        let conn = rusqlite::Connection::open(dir.path().join("kvmeta.sqlite3")).unwrap();
        let n = conn
            .execute(
                "DELETE FROM snap_tail_deps WHERE rowid IN (SELECT rowid FROM snap_tail_deps LIMIT 1)",
                [],
            )
            .unwrap();
        assert_eq!(n, 1);
    }
    let mut c2 = open(dir.path(), 100_000);
    c2.check_invariants().unwrap();
    let prompt: Vec<BlockKey> = keys.clone();
    let rep = c2.restore(&prompt);
    assert!(
        rep.selected.is_none() || rep.final_reason != "ok" || rep.tail_blocks_needed == 33,
        "recovered snapshot with incomplete SWA tail closure was restored as ok: {:?}",
        rep
    );
}

#[test]
fn attack_tail_reinsert_must_not_mutate_durable_record() {
    let dir = tempfile::tempdir().unwrap();
    let mut c = open(dir.path(), 100_000);
    let p = BlockKey(0x5101);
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
            Arc::from(&b"AAAA"[..]),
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
            Arc::from(&b"BBBB"[..]),
        )
        .unwrap();
    assert!(c.spill_tail_block(u, 4));
    // Retain the tail through a durable snapshot so startup orphan GC does
    // not legitimately sweep it; the probe is about immutability across
    // restart, not orphan retention.
    let (st, err) = c.put_snap_with_tails(
        BlockKey(0x5102),
        p,
        0,
        "L",
        8,
        SnapTier::Reply,
        vec![t, u],
    );
    assert_eq!(st, PutStatus::Durable, "{err:?}");
    let before = c
        .read_record_payload(RecordKey::new(RecordKind::SwaTail, t))
        .unwrap();
    assert_eq!(before, b"AAAA");
    // Re-insert the same content-addressed key with a different payload /
    // length. A durable record must be immutable (or the disk row must be
    // updated); silently mutating in-memory metadata while leaving the
    // durable file/row at the old payload is corruption.
    let t2 = c
        .insert_tail_payload_block(
            ComponentKind::Swa,
            p,
            0,
            1,
            256,
            Arc::from(&b"BBBBBBBB"[..]),
        )
        .unwrap();
    assert_eq!(t2, t);
    assert!(c.spill_tail_block(t, 8));
    let rec = c.tail(t).unwrap();
    let disk_bytes = rec.loc.disk.map_or(0, |d| d.bytes);
    assert_eq!(
        (rec.bytes, disk_bytes),
        (rec.bytes, rec.bytes),
        "in-memory tail bytes {} disagree with durable disk slot {}",
        rec.bytes,
        disk_bytes
    );
    let after = c
        .read_record_payload(RecordKey::new(RecordKind::SwaTail, t))
        .unwrap();
    drop(c);
    let c2 = open(dir.path(), 100_000);
    let after_restart = c2
        .read_record_payload(RecordKey::new(RecordKind::SwaTail, t))
        .unwrap();
    assert_eq!(
        after, after_restart,
        "same content-addressed tail key yields different payload before/after restart"
    );
}

#[test]
fn attack_fsops_publish_must_not_adopt_stale_same_length_locked_file() {
    let dir = tempfile::tempdir().unwrap();
    let key = BlockKey(0x5555);
    let path = super::kvcore::files::blob_path(dir.path(), RecordKind::Page, key);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"XXXX").unwrap();
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_WRITE: u32 = 0x2;
        // Simulate another process (AV/indexer) holding the final file open
        // without FILE_SHARE_DELETE so rename-over fails.
        let _hold = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .open(&path)
            .unwrap();
        let res = FsOps.publish(&path, b"YYYY");
        let got = std::fs::read(&path).unwrap();
        assert!(
            res.is_err() || got == b"YYYY",
            "publish reported success but adopted stale same-length content: res={res:?} content={:?}",
            String::from_utf8_lossy(&got)
        );
    }
    #[cfg(not(windows))]
    {
        FsOps.publish(&path, b"YYYY").unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"YYYY");
    }
}

#[test]
fn attack_namespace_lock_deleted_lockfile_must_not_allow_second_owner() {
    let dir = tempfile::tempdir().unwrap();
    let first = open(dir.path(), 100_000);
    let lock_path = dir.path().join(super::namespace_lock::NAMESPACE_LOCK_NAME);
    let removed = std::fs::remove_file(&lock_path);
    if removed.is_ok() {
        let second = CacheStateMachine::from_fs(dir.path(), ns(), CoreConfig::new(100_000));
        assert!(
            second.is_err(),
            "deleting the lock file while owner is live must not let a second owner acquire a fresh lock"
        );
    }
    drop(first);
}

#[test]
fn attack_adapter_tier_upgrade_must_not_mutate_committed_snapshot() {
    use crate::engine::{ModelBackend, ScratchArena};
    use crate::weights::{Q4RowMatrix, Q4TcMatrix, TargetWeights, WeightMat};
    let dev = || crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let pinned = || crate::cuda::PinnedBuf { ptr: std::ptr::null_mut(), bytes: 0 };
    let cfg = crate::config::ModelConfig {
        n_layer: 1, n_embd: 1, n_ff: 1, n_head: 1, n_head_kv: 1, head_dim: 1,
        n_vocab: 1, rms_eps: 1e-6, post_norm_eps: 1e-6, rope_freq_base: 10_000.0,
        logit_scale: 1.0, final_logit_softcap: 0.0, swa_window: 1, swa_pattern: vec![false],
        bos_token_id: 0, eos_token_id: 0, eot_token_id: 0, pad_token_id: 0,
        default_temp: 1.0, default_top_p: 1.0, default_top_k: 1,
    };
    let backend = ModelBackend::Q4Tc(TargetWeights {
        cfg,
        tok_embd: Q4RowMatrix { qs: dev(), sm: dev() },
        layers: Vec::new(),
        output_norm: dev(),
        output_norm_f16: dev(),
        output: WeightMat::Legacy(Q4TcMatrix {
            rows: 0, cols: 0, slabs: 0, groups_per_slab: 0, w: dev(), s: dev(), z: dev(),
        }),
    });
    let kv = adapter_disk_kv();
    let scratch = ScratchArena {
        max_batch: 1, max_splits: 1, tokens_dev: dev(), meta_dev: dev(),
        page_tbl_dev: dev(), tokens_dev_b: dev(), meta_dev_b: dev(), page_tbl_dev_b: dev(),
        tokens_pin: pinned(), meta_pin: pinned(), page_tbl_pin: pinned(),
        tokens_pin_b: pinned(), meta_pin_b: pinned(), page_tbl_pin_b: pinned(),
        active_slot: std::sync::atomic::AtomicU8::new(0),
        residual: dev(), qkvg: dev(), q_buf: dev(), attn_out: dev(), proj_out: dev(),
        ffn_gu: dev(), act_xq: dev(), act_ratios: dev(), act_scales: dev(), act_sums: dev(),
        part_o: dev(), part_l: dev(), fa8_scratch: dev(), rope_tab: dev(),
        max_logit_rows: 1, logits_raw: dev(), topk_tmp_ids: dev(), topk_tmp_vals: dev(),
        topk_lse_tmp_max: None, topk_lse_tmp_sum: None, topk_ids: dev(), topk_vals: dev(),
        topk_lse: None, topk_ids_host: pinned(), topk_vals_host: pinned(), topk_lse_host: None,
        taps_buf: dev(), taps_rows: 1, iq_sx32: None, iq_xsum16: None,
        w8a8_w_i8: None, w8a8_w_scale: None, w8a8_x_i8: None, w8a8_x_scale: None,
        w8a8_c_i32: None, w8a8_c_budget: 0,
    };
    let mut eng = crate::engine::GlimmerEngine {
        backend,
        lora: None,
        projection: None,
        kv,
        scratch,
        stream: crate::cuda::Stream { raw: std::ptr::null_mut() },
        graphs: std::collections::HashMap::new(),
        last_topk_lse: Vec::new(),
        last_fwd_m: 0,
        last_fwd_logit_rows: 0,
        last_logits_raw_start: 0,
        last_logits_raw_count: 0,
        pf_slot: 0,
        pf_used: [false, false],
        pf_ev: [None, None],
    };
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(), 0xAAAA_BBBB, 1_200_000, None,
    )
    .unwrap();
    let mut rkv = RadixKvManager::new_with_tiers(
        64, 40960, 0, Some((tier.clone(), Vec::new(), Vec::new())), std::ptr::null_mut(),
    )
    .unwrap();
    // Explicit CPU test-capture fixture (null stream/unbound pools are
    // rejected in production capture per N5).
    rkv.enable_test_capture();
    let tokens: Vec<u32> = (1..=512).collect();
    let page_tbl = vec![0, 1, 2, 3];
    rkv.insert_prefix_with_tier(
        &mut eng, None, &tokens, &page_tbl, 0, None, None, SnapTier::Reply,
    )
    .unwrap();
    let keys = rkv.chained_page_keys(&tokens);
    let anchor = keys[3];
    let snap_a = rkv.core().snaps.values()
        .find(|s| s.anchor_page == anchor && s.token_end == 512)
        .expect("first snapshot");
    let key_a = snap_a.key;
    assert_eq!(snap_a.tier, SnapTier::Reply);
    // Same prefix re-inserted at System tier: committed snapshot key binds
    // the tier, so this must not rewrite the existing Reply snapshot's tier.
    rkv.insert_prefix_with_tier(
        &mut eng, None, &tokens, &page_tbl, 0, None, None, SnapTier::System,
    )
    .unwrap();
    let s = rkv.core().snapped(key_a).unwrap();
    assert_eq!(
        s.tier, SnapTier::Reply,
        "committed Reply snapshot with key bound to tier=Reply was mutated to {:?}",
        s.tier
    );
    let system_key = rkv.snap_key_for(anchor, 512, SnapTier::System);
    assert_ne!(key_a, system_key);
    drop(rkv);
    let rkv2 = RadixKvManager::new_with_tiers(
        64, 40960, 0, Some((tier, Vec::new(), Vec::new())), std::ptr::null_mut(),
    )
    .unwrap();
    let recovered = rkv2.core().snaps.values()
        .find(|s| s.anchor_page == anchor && s.token_end == 512)
        .expect("recovered snapshot");
    assert_eq!(recovered.tier, SnapTier::Reply, "restart tier {:?}", recovered.tier);
}


#[test]
fn attack_tier_metrics_kind_only_inputs_must_be_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let (tier, _, _) = super::tier::DiskKvTier::open_with_reserve(
        dir.path(),
        0x8899,
        1 << 20,
        None,
    )
    .unwrap();
    let kind_only = CoreMetrics {
        evictions_by_reason_kind: vec![(DropReason::EvictedCap, RecordKind::Snap, 2)],
        rejects_by_reason_kind: vec![
            ("cap_full_no_safe_victim".into(), RecordKind::Page, 2),
            ("cap_full_no_safe_victim".into(), RecordKind::Snap, 1),
        ],
        ..Default::default()
    };
    let s = tier.sync_from_core(&kind_only);
    let drop_cells: u64 = s.drop_counts.by_reason.iter().flatten().sum();
    let evict_cells: u64 = s.evictions_by_reason.by_reason.iter().flatten().sum();
    assert_eq!(s.dropped, drop_cells, "dropped total {} != drop cells {}", s.dropped, drop_cells);
    assert_eq!(s.evictions, evict_cells, "evictions total {} != evict cells {}", s.evictions, evict_cells);
}
