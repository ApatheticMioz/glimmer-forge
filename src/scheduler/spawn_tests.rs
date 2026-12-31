//! Startup ordering test for `spawn_scheduler`: initial disk metrics must be
//! published from the post-chain-prune radix manager before the scheduler
//! handle (and HTTP ready) is returned, without calling the publish helper
//! directly from the test.

use super::*;
use crate::cuda::{DevBuf, PinnedBuf};
use crate::engine::{ModelBackend, ScratchArena, SwaKvType};
use crate::weights::{Q4RowMatrix, Q4TcMatrix, TargetWeights, WeightMat};
use std::sync::atomic::Ordering;
use std::sync::Arc;

fn dev() -> DevBuf {
    DevBuf {
        ptr: std::ptr::null_mut(),
        bytes: 0,
    }
}
fn pinned() -> PinnedBuf {
    PinnedBuf {
        ptr: std::ptr::null_mut(),
        bytes: 0,
    }
}

fn stub_engine() -> GlimmerEngine {
    let cfg = crate::config::ModelConfig {
        n_layer: 1,
        n_embd: 1,
        n_ff: 1,
        n_head: 1,
        n_head_kv: 1,
        head_dim: 1,
        n_vocab: 1,
        rms_eps: 1e-6,
        post_norm_eps: 1e-6,
        rope_freq_base: 10_000.0,
        logit_scale: 1.0,
        final_logit_softcap: 0.0,
        swa_window: 1,
        swa_pattern: vec![false],
        bos_token_id: 0,
        eos_token_id: 0,
        eot_token_id: 0,
        pad_token_id: 0,
        default_temp: 1.0,
        default_top_p: 1.0,
        default_top_k: 1,
    };
    let backend = ModelBackend::Q4Tc(TargetWeights {
        cfg,
        tok_embd: Q4RowMatrix {
            qs: dev(),
            sm: dev(),
        },
        layers: Vec::new(),
        output_norm: dev(),
        output_norm_f16: dev(),
        output: WeightMat::Legacy(Q4TcMatrix {
            rows: 0,
            cols: 0,
            slabs: 0,
            groups_per_slab: 0,
            w: dev(),
            s: dev(),
            z: dev(),
        }),
    });
    let kv = crate::engine::PagedKvPool {
        n_global_layers: 0,
        n_swa_layers: 0,
        swa_kv_type: SwaKvType::Q8_0,
        swa_layer_bytes: 34816,
        max_global_pages: 4,
        max_swa_slots: 1,
        global_pool: dev(),
        swa_pool: dev(),
        hidraft_q_ring: dev(),
        hidraft_q_pos: dev(),
        hidraft_q_tmp: dev(),
        free_pages: Vec::new(),
        layer_to_pool_idx: Vec::new(),
    };
    let scratch = ScratchArena {
        max_batch: 1,
        max_splits: 1,
        tokens_dev: dev(),
        meta_dev: dev(),
        page_tbl_dev: dev(),
        tokens_dev_b: dev(),
        meta_dev_b: dev(),
        page_tbl_dev_b: dev(),
        tokens_pin: pinned(),
        meta_pin: pinned(),
        page_tbl_pin: pinned(),
        tokens_pin_b: pinned(),
        meta_pin_b: pinned(),
        page_tbl_pin_b: pinned(),
        active_slot: std::sync::atomic::AtomicU8::new(0),
        residual: dev(),
        qkvg: dev(),
        q_buf: dev(),
        attn_out: dev(),
        proj_out: dev(),
        ffn_gu: dev(),
        act_xq: dev(),
        act_ratios: dev(),
        act_scales: dev(),
        act_sums: dev(),
        part_o: dev(),
        part_l: dev(),
        fa8_scratch: dev(),
        rope_tab: dev(),
        max_logit_rows: 1,
        logits_raw: dev(),
        topk_tmp_ids: dev(),
        topk_tmp_vals: dev(),
        topk_lse_tmp_max: None,
        topk_lse_tmp_sum: None,
        topk_ids: dev(),
        topk_vals: dev(),
        topk_lse: None,
        topk_ids_host: pinned(),
        topk_vals_host: pinned(),
        topk_lse_host: None,
        taps_buf: dev(),
        taps_rows: 1,
        iq_sx32: None,
        iq_xsum16: None,
        w8a8_w_i8: None,
        w8a8_w_scale: None,
        w8a8_x_i8: None,
        w8a8_x_scale: None,
        w8a8_c_i32: None,
        w8a8_c_budget: 0,
    };
    GlimmerEngine {
        backend,
        lora: None,
        projection: None,
        kv,
        scratch,
        stream: crate::cuda::Stream {
            raw: std::ptr::null_mut(),
        },
        graphs: std::collections::HashMap::new(),
        last_topk_lse: Vec::new(),
        last_fwd_m: 0,
        last_fwd_logit_rows: 0,
        last_logits_raw_start: 0,
        last_logits_raw_count: 0,
        pf_slot: 0,
        pf_used: [false, false],
        pf_ev: [None, None],
    }
}

#[test]
fn spawn_scheduler_publishes_post_chain_prune_metrics_before_ready() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x5151_5151u128;
    let tier = crate::radix::DiskKvTier::open_with_reserve(
        dir.path(),
        fp,
        1 << 30,
        Some(1024),
    )
    .unwrap()
    .0;
    tier.enqueue_page(0x10, 0, 0, KV_GLOBAL_PAGE as u16, Arc::from([1u8; 16]));
    tier.enqueue_page(0x11, 0x99, 1, KV_GLOBAL_PAGE as u16, Arc::from([2u8; 16]));
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    while tier.writes.load(Ordering::SeqCst) < 2 {
        assert!(Instant::now() < deadline, "timed out waiting for disk writes");
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let expected = tier.stats().used_bytes / 2;
    let ns_dir = tier.namespace_dir.clone();
    let kept_path = ns_dir.join(format!("blk_{:016x}.fgkv", 0x10u64));
    let pruned_path = ns_dir.join(format!("blk_{:016x}.fgkv", 0x11u64));
    assert!(kept_path.exists() && pruned_path.exists());
    let discovered = vec![
        DiscoveredBlock {
            hash: 0x10,
            parent_hash: 0,
            block_idx: 0,
            block_len: KV_GLOBAL_PAGE as u16,
        },
        DiscoveredBlock {
            hash: 0x11,
            parent_hash: 0x99,
            block_idx: 1,
            block_len: KV_GLOBAL_PAGE as u16,
        },
    ];
    let tok = Arc::new(Tokenizer::from_test_pieces(&[
        ("hello", false),
        ("<|image_start|>", true),
        ("<|image_end|>", true),
    ]));
    let handle = spawn_scheduler(
        stub_engine(),
        None,
        None,
        None,
        None,
        None,
        tok,
        "test".to_string(),
        1,
        Arc::new(PromTelemetry::default()),
        0,
        Some((tier, discovered, Vec::new())),
        None,
        8,
    );
    assert_eq!(
        handle.metrics.kv_disk_bytes.load(Ordering::Relaxed),
        expected,
        "initial metrics must exclude the chain-pruned orphan block"
    );
    assert!(
        !pruned_path.exists(),
        "synchronous startup chain prune must remove the orphan page file"
    );
    assert!(
        kept_path.exists(),
        "the valid root page file must remain after startup pruning"
    );
    assert_eq!(
        handle.metrics.kv_disk_evictions_total.load(Ordering::Relaxed),
        1,
        "startup chain pruning must publish the eviction counter"
    );
    assert_eq!(
        handle.metrics.kv_disk_errors_total.load(Ordering::Relaxed),
        0,
        "successful startup pruning must not report disk errors"
    );
    assert!(handle.metrics.kv_disk_free_bytes.load(Ordering::Relaxed) > 0);
    drop(handle);
}
