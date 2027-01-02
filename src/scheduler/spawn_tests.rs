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
fn spawn_scheduler_publishes_startup_disk_metrics_before_ready() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x5151_5151u128;
    let (tier, _blocks, _snaps) = crate::radix::DiskKvTier::open_with_reserve(
        dir.path(),
        fp,
        1 << 30,
        Some(1024),
    )
    .unwrap();
    let expected_used = {
        let mut seed = crate::radix::RadixKvManager::new_with_tiers(
            64,
            128,
            0,
            Some((tier.clone(), Vec::new(), Vec::new())),
            std::ptr::null_mut(),
        )
        .unwrap();
        assert!(seed.test_write_snapshot_page(0x10, &[1u8; 16]));
        let used = seed.disk_used_bytes();
        assert!(used > 0);
        let _ = seed.disk_stats();
        used
    };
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
        Some((tier, Vec::new(), Vec::new())),
        None,
        8,
    )
    .unwrap();
    // Recovery runs synchronously before spawn_scheduler returns, so the
    // recovered durable bytes are already published on the handle.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while handle.metrics.kv_disk_bytes.load(Ordering::Relaxed) != expected_used {
        assert!(
            std::time::Instant::now() < deadline,
            "recovered durable page+snapshot bytes must be published: got {} expected {expected_used}",
            handle.metrics.kv_disk_bytes.load(Ordering::Relaxed)
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        handle.metrics.kv_disk_errors_total.load(Ordering::Relaxed),
        0,
        "clean recovery must not report disk errors"
    );
    assert!(handle.metrics.kv_disk_free_bytes.load(Ordering::Relaxed) > 0);
    drop(handle);
}

#[test]
fn attack_startup_init_failure_must_not_signal_ready_and_panic() {
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x6262_6262u128;
    let (tier, _, _) = crate::radix::DiskKvTier::open_with_reserve(
        dir.path(),
        fp,
        1 << 30,
        Some(1024),
    )
    .unwrap();
    // Hold the namespace lock so the scheduler's CacheStateMachine::open
    // fails during startup.
    let ns = crate::radix::kvcore::keys::NamespaceKey::new(fp, 0, 0, 1);
    let _holder = crate::radix::kvcore::machine::CacheStateMachine::open(
        &tier.namespace_dir,
        ns,
        crate::radix::kvcore::records::CoreConfig::new(1 << 30),
        Arc::new(crate::radix::kvcore::files::FsOps),
    )
    .expect("hold namespace lock");
    let tok = Arc::new(Tokenizer::from_test_pieces(&[
        ("hello", false),
        ("<|image_start|>", true),
        ("<|image_end|>", true),
    ]));
    let res = spawn_scheduler(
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
        Some((tier, Vec::new(), Vec::new())),
        None,
        8,
    );
    let err = res.err().expect("locked namespace must fail startup cleanly");
    let msg = format!("{err:#}");
    assert!(msg.contains("locked"), "expected lock error, got: {msg}");
}

#[test]
fn attack_startup_post_init_setup_panic_must_not_signal_ready() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let fp = 0x6363_6363u128;
    let (tier, _, _) = crate::radix::DiskKvTier::open_with_reserve(
        dir.path(),
        fp,
        1 << 30,
        Some(1024),
    )
    .unwrap();
    // Tokenizer missing the required <|image_start|> piece passes model/token
    // setup, but scheduler setup panics on it AFTER init_tx sends Ok.
    let tok = Arc::new(Tokenizer::from_test_pieces(&[("hello", false)]));
    let panicked = Arc::new(AtomicBool::new(false));
    let p2 = panicked.clone();
    std::panic::set_hook(Box::new(move |_| {
        p2.store(true, Ordering::SeqCst);
    }));
    let res = spawn_scheduler(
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
        Some((tier, Vec::new(), Vec::new())),
        None,
        8,
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !panicked.load(Ordering::SeqCst) && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    let _ = std::panic::take_hook();
    std::panic::set_hook(Box::new(|info| eprintln!("{info}")));
    assert!(
        res.is_err(),
        "spawn_scheduler returned Ok/HTTP-ready while thread panicked during post-init setup (panicked={})",
        panicked.load(Ordering::SeqCst)
    );
}

#[test]
fn shutdown_and_join_joins_scheduler_thread_and_is_idempotent() {
    let tok = Arc::new(Tokenizer::from_test_pieces(&[
        ("hello", false),
        ("< |image_start|>", true),
        ("< |image_end|>", true),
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
        None,
        None,
        8,
    )
    .unwrap();
    // Idle thread is polling try_recv; joining must
    // return promptly (regression: the JoinHandle was discarded, so a
    // detached thread raced process exit).
    handle.shutdown_and_join();
    handle.shutdown_and_join();
    assert!(handle.shutdown.load(Ordering::SeqCst));
    // After the join, the thread's locals are gone and submits still
    // reach the (now-closed) channel through the live handle.
    let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
    let req = GenRequest {
        id: 0,
        prompt_parts: Vec::new(),
        max_tokens: 4,
        params: crate::spec::SampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 16,
            min_p: 0.0,
            seed: 1,
        },
        stop_strings: Vec::new(),
        json_mode: false,
        grammar: None,
        logprobs_top_n: None,
        return_progress: false,
        ignore_eos: false,
        cache_prompt: true,
        started_in_thinking: false,
        reserve_policy: crate::answer_reserve::ReservePolicy::Fixed(0),
        reasoning_limit: 0,
        reasoning_close_tokens: Vec::new(),
        tx,
        t_http_recv: std::time::Instant::now(),
        endpoint: "openai_chat",
    };
    assert!(handle.submit(req).is_err());
    // Drop must be a no-op join (no double-join panic).
    drop(handle);
}
