//! Scheduler unit tests (split from `mod.rs` to keep every file `<= 600` lines).

use super::admission::decode_reserve_pages;
use super::asymmetric_interleave_plan;
use super::logprobs::{compute_emitted_and_top_logprobs, emit_seq_token_isolated, LogitRow};
use super::prefill::prefill_boundary_cap;
use super::state::{build_request_timings, ActiveSeq, ServerMetrics, StreamEvent};
use crate::chat::FastJsonGuard;
use crate::planner::HybridDraftPlanner;
use crate::spec::{SampleParams, SpecGovernor};
use crate::tokenizer::Tokenizer;
use crate::vision::EncodedImage;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

pub(super) fn test_seq(prompt_tokens: Vec<u32>, pos: usize) -> (ActiveSeq, mpsc::UnboundedReceiver<StreamEvent>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let prompt_len = prompt_tokens.len();
    // All scheduler tests use EOT=999; precompute as admission does.
    let (first_eot_aligned, last_eot_aligned) = super::prefill::eot_checkpoint_positions(&prompt_tokens, 999);
    let seq = ActiveSeq {
        req_id: 1,
        swa_slot: 0,
        dflash_slot: None,
        df_ring_start: 0,
        df_taps_seeded: 0,
        df_ring_seeded: 0,
        df_wait_steps: 0,
        df_tenure_steps: 0,
        df_ema: 2.5,
        hidraft_enabled: false,
        hidraft_base: None,
        hidraft_tail: Vec::new(),
        hidraft_pending_bytes: 0,
        hidraft_pending_off: 0,
        hidraft_staged_len: 0,
        hidraft_planned_pages: Vec::new(),
        hidraft_far_staged: false,
        turn_ckpt_saved: false,
        page_tbl: Vec::new(),
        prompt_tokens,
        vis_images: Vec::new(),
        prompt_len,
        cached_len: 0,
        pos,
        first_eot_aligned,
        last_eot_aligned,
        prefill_done: false,
        anchor: 0,
        gen_tokens: Vec::new(),
        decode_steps: 0,
        logprobs_top_n: Some(1),
        logprobs: Vec::new(),
        history: Vec::new(),
        gen_text: String::new(),
        emitted_text_len: 0,
        utf8_pending: Vec::new(),
        max_tokens: 4,
        params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 64, min_p: 0.0, seed: 1 },
        stop_strings: Vec::new(),
        json_guard: FastJsonGuard::new(false),
        suffix: None,
        planner: HybridDraftPlanner::new(1),
        gov: SpecGovernor::default(),
        tx,
        t_submit: Instant::now(),
        prefill_start: Instant::now(),
        return_progress: false,
        ignore_eos: false,
        cache_prompt: true,
        t_first_tok: None,
        t_http_recv: Instant::now(), t_prep_done: None, t_queue_enter: Instant::now(), t_admit: Instant::now(), t_admit_decision: None,
        t_restore_start: None, t_restore_done: None, t_prefill_done: None, t_last_tok: None, t_finish: None,
        prefix_hash_1k: None, restore_tier: "none", restore_initial_structural_tokens: 0, restore_effective_tokens: 0,
        restore_retries: 0, restore_reason: "none", restore_missing_page_idx: None,
        restore_first_unmatched_page_idx: None, restore_first_unmatched_token_pos: None,
        restore_deepest_matching_page_idx: None, restore_structural_stop_reason: None,
        restore_deepest_usable_page_idx: None, restore_deepest_usable_tokens: 0,
        restore_eviction_id: None,
        restore_pages_resident: 0, restore_pages_ram: 0, restore_pages_disk: 0, restore_pages_pending_disk: 0,
        restore_pages_deferred: 0, restore_pages_dead: 0, restore_bytes_spilled: 0, restore_pages_attempted: 0,
        restore_scan_ms: 0.0, restore_snap_resolve_ms: 0.0, restore_alloc_ms: 0.0, restore_ram_ms: 0.0,
        restore_disk_ms: 0.0, restore_h2d_ms: 0.0,
            restore_ext: Default::default(),
 spec_proposed: 0, spec_accepted: 0, spec_steps: 0,
        seen_thinking_switch: false,
        started_in_thinking: true,
        reasoning_limit: 0,
        reasoning_close_tokens: Vec::new(),
        reasoning_force_idx: None,
        reasoning_budget_finished: false,
        forced_answer_tokens: 0,
        stop_floor: None,
        stopped_by_emit: false,
        errored: false,
        first_emitted: false,
    };
    (seq, rx)
}

#[test]
fn prefill_boundary_cap_respects_eot_turn_ckpt_and_vision() {
    let eot = 999u32;
    let mut toks = vec![10u32; 1200];
    toks[700] = eot;
    let (seq, _rx) = test_seq(toks.clone(), 680);
    let pb = prefill_boundary_cap(&seq, 64, eot);
    // (700 + 1) / 16 * 16 = 688 -> cap = 688 - 680 = 8.
    assert_eq!(pb.cap, 8);
    assert!(pb.is_boundary);
    assert!(!pb.is_turn_ckpt);

    // At turn_ckpt = (1200 - 1) / 16 * 16 = 1184: flags save_turn_ckpt_now.
    let (seq_tc, _rx2) = test_seq(toks.clone(), 1184);
    let pb_tc = prefill_boundary_cap(&seq_tc, 64, eot);
    assert!(pb_tc.save_turn_ckpt_now);
    assert_eq!(pb_tc.cap, 16);

    // Generation header after the last message, with the real 6-token
    // header (`< |eot|>` at 1184, then 5 header tokens): checkpoint at
    // 1168, not (1190 - 1) / 16 * 16 = 1184.
    let mut toks_hdr = vec![10u32; 1190];
    toks_hdr[1184] = eot;
    toks_hdr[1185..].copy_from_slice(&[1, 2, 3, 4, 5]);
    let (seq_h, _rx4) = test_seq(toks_hdr.clone(), 1130);
    let pb_h = prefill_boundary_cap(&seq_h, 64, eot);
    assert_eq!(pb_h.cap, 1168 - 1130);
    assert!(pb_h.is_boundary && pb_h.is_turn_ckpt);

    // Short last message: the shared `< |eot|>` at 1167 (plus the
    // closing `< |eot|>` at 1184) makes 1168 both boundary and turn ckpt.
    toks_hdr[1167] = eot;
    let (seq_s, _rx5) = test_seq(toks_hdr, 1130);
    let pb_s = prefill_boundary_cap(&seq_s, 64, eot);
    assert_eq!(pb_s.cap, 1168 - 1130);
    assert!(pb_s.is_boundary && pb_s.is_turn_ckpt);
    assert!(pb_s.is_system_end);

    // Vision end boundary aligns down to 16 tokens.
    let (mut seq_v, _rx3) = test_seq(toks, 100);
    seq_v.vis_images.push((
        104,
        Arc::new(EncodedImage {
            n_tokens: 20,
            grid_w: 4,
            grid_h: 5,
            content_hash: 0,
            token_ids: vec![],
            embds_f16: vec![],
        }),
    ));
    let pb_v = prefill_boundary_cap(&seq_v, 64, eot);
    // (104 + 20 + 1) / 16 * 16 = 112 -> cap = 12.
    assert_eq!(pb_v.cap, 12);
    assert!(pb_v.is_boundary);
}

/// A message of any length after a long system prompt must leave a snapshot that contains no token of that message.
#[test]
fn system_prompt_end_is_saved_before_a_message_of_any_length() {
    let eot = 999u32;
    for sys_len in 1200..1216usize {
        for msg_len in 1..40usize {
            let mut toks = vec![10u32; sys_len];
            toks.push(eot);
            toks.extend(vec![20u32; 3 + msg_len]); // message header and text
            toks.extend([eot, 1, 2, 3, 4, 5]);
            let (mut seq, _rx) = test_seq(toks, 0);
            let mut saved = Vec::new();
            while seq.pos < seq.prompt_len {
                let pb = prefill_boundary_cap(&seq, 1024, eot);
                seq.turn_ckpt_saved |= pb.save_turn_ckpt_now;
                seq.pos += pb.cap;
                if pb.is_boundary {
                    saved.push((seq.pos, pb.is_system_end));
                    seq.turn_ckpt_saved |= pb.is_turn_ckpt;
                }
            }
            let want = (sys_len + 1) / 16 * 16;
            assert!(saved.contains(&(want, true)), "system {sys_len} message {msg_len}: {saved:?}");
            assert!(seq.turn_ckpt_saved);
        }
    }
    // The end of a later message belongs to one conversation only.
    let mut toks = vec![10u32; 1200];
    (toks[600], toks[1100]) = (eot, eot);
    let pb = prefill_boundary_cap(&test_seq(toks, 1000).0, 1024, eot);
    assert_eq!((pb.cap, pb.is_boundary, pb.is_system_end), (1088 - 1000, true, false));
}

#[test]
fn prefill_boundary_cap_vend_aligned_equals_eot_is_turn_ckpt() {
    // Image is the last content: vstart + n_tokens + 1 == 1184, the
    // closing `< |eot|>` index, already 16-aligned (`1184 % 16 == 0`).
    let eot = 999u32;
    let mut toks = vec![10u32; 1190];
    toks[1184] = eot;
    toks[1185..].copy_from_slice(&[1, 2, 3, 4, 5]);
    let (mut seq, _rx) = test_seq(toks, 1130);
    seq.vis_images.push((
        1040,
        Arc::new(EncodedImage {
            n_tokens: 143, // 1040 + 143 + 1 == 1184 == eot index
            grid_w: 4,
            grid_h: 5,
            content_hash: 0,
            token_ids: vec![],
            embds_f16: vec![],
        }),
    ));
    let pb = prefill_boundary_cap(&seq, 64, eot);
    assert_eq!(pb.cap, 1184 - 1130);
    assert!(pb.is_boundary);
    assert!(pb.is_turn_ckpt, "vend_aligned == eot must save as turn checkpoint");
}

#[test]
fn prefill_boundary_cap_warm_turn_below_512_remaining_still_checkpoints() {
    // Hidden Bug #4: prompt_len - cached_len == 100 < 512, but the
    // checkpoint (592) outruns the matched prefix (500), so it must save.
    let eot = 999u32;
    let mut seq = test_seq(vec![10u32; 600], 500).0;
    seq.cached_len = 500;
    let pb = prefill_boundary_cap(&seq, 128, eot);
    assert_eq!(pb.cap, 592 - 500);
    assert!(pb.is_boundary && pb.is_turn_ckpt);
    let mut seq_at = test_seq(vec![10u32; 600], 592).0;
    seq_at.cached_len = 500;
    let pb_at = prefill_boundary_cap(&seq_at, 64, eot);
    assert!(pb_at.save_turn_ckpt_now);
    assert_eq!(pb_at.cap, 8);
}

#[test]
fn asymmetric_interleave_caps_heavy_prefill_and_bursts_decoders() {
    assert_eq!(asymmetric_interleave_plan(false, 200_000, 0, 512, 1024), (1024, 0));
    assert_eq!(asymmetric_interleave_plan(false, 100, 0, 512, 1024), (1024, 0));
    assert_eq!(asymmetric_interleave_plan(true, 4096, 3, 512, 1024), (512, 1));
    assert_eq!(asymmetric_interleave_plan(true, 4097, 3, 512, 1024), (256, 1));
    assert_eq!(asymmetric_interleave_plan(true, 16384, 3, 512, 1024), (256, 1));
    assert_eq!(asymmetric_interleave_plan(true, 16385, 2, 512, 1024), (128, 4));
    assert_eq!(asymmetric_interleave_plan(true, 200_000, 8, 512, 1024), (128, 4));
    assert_eq!(asymmetric_interleave_plan(true, 200_000, 1, 512, 1024), (128, 2));
    assert_eq!(asymmetric_interleave_plan(true, 200_000, 2, 512, 64), (64, 4));
    assert_eq!(asymmetric_interleave_plan(true, 5000, 2, 512, 64), (64, 1));
    assert_eq!(asymmetric_interleave_plan(true, 200_000, 2, 96, 1024), (96, 4));
}

#[test]
fn full_vocab_lse_logprob_is_exact_and_missing_token_fails() {
    let mut all_logits = vec![4.0f64, 2.0];
    all_logits.extend(std::iter::repeat_n(1.5, 100));
    let max_l = all_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lse = (max_l + all_logits.iter().map(|v| (v - max_l).exp()).sum::<f64>().ln()) as f32;

    let top_ids = [10i32, 20];
    let top_vals = [4.0f32, 2.0];
    let row = |lse: f32| LogitRow { ids: &top_ids, vals: &top_vals, row_lse: lse, emitted_logit: None };
    let (lp, tops) = compute_emitted_and_top_logprobs(20, &row(lse), 2).unwrap();
    let expected_20 = (2.0f64 - lse as f64) as f32;
    assert!((lp - expected_20).abs() < 1e-6, "got={} expected={}", lp, expected_20);
    assert_eq!(tops.len(), 2);
    assert_eq!(tops[0].0, 10);
    assert!((tops[0].1 - ((4.0f64 - lse as f64) as f32)).abs() < 1e-6);

    let (lp1, tops1) = compute_emitted_and_top_logprobs(20, &row(lse), 1).unwrap();
    assert!((lp1 - expected_20).abs() < 1e-6);
    assert_eq!(tops1.len(), 1);
    assert_eq!(tops1[0].0, 10);

    let (lp0, tops0) = compute_emitted_and_top_logprobs(20, &row(lse), 0).unwrap();
    assert!((lp0 - expected_20).abs() < 1e-6);
    assert!(tops0.is_empty());

    assert!(compute_emitted_and_top_logprobs(999, &row(lse), 2).is_err());
    assert!(compute_emitted_and_top_logprobs(10, &row(f32::NAN), 2).is_err());
    assert!(compute_emitted_and_top_logprobs(10, &row(-1e30f32), 2).is_err());
    assert!(compute_emitted_and_top_logprobs(10, &row(1e25f32), 2).is_err());

    let single = |v: f32| LogitRow { ids: &[10], vals: &[4.0], row_lse: v, emitted_logit: None };
    let (lp_clamp, _) = compute_emitted_and_top_logprobs(10, &single(3.99995), 1).unwrap();
    assert_eq!(lp_clamp, 0.0);
    assert!(compute_emitted_and_top_logprobs(10, &single(3.9), 1).is_err());
    let mixed = LogitRow { ids: &[0, 10], vals: &[-1e30, 4.0], row_lse: lse, emitted_logit: None };
    assert!(compute_emitted_and_top_logprobs(0, &mixed, 2).is_err());
}

#[test]
fn admission_decode_reserve_backpressures_262k_pool_without_blocking_single_request() {
    assert_eq!(decode_reserve_pages(&[], 1_000_000, false), 0);
    assert_eq!(decode_reserve_pages(&[], 512, false), 0);
    assert_eq!(decode_reserve_pages(&[], 8192, true), 64);
    assert_eq!(decode_reserve_pages(&[], 100_000, true), 64);
    assert_eq!(decode_reserve_pages(&[(6000, 500)], 6000, true), 43 + 47);
    assert_eq!(decode_reserve_pages(&[(6000, 12000)], 4096, true), 32);

    const POOL_PAGES_262K: usize = 2048;
    let prompt_pages = (5000usize + 1).div_ceil(128);
    let mut active: Vec<(usize, usize)> = Vec::new();
    let mut admitted = 0usize;
    let mut used_pages = 0usize;
    for _ in 0..64 {
        let reserve = decode_reserve_pages(&active, 5500, !active.is_empty());
        let avail = POOL_PAGES_262K.saturating_sub(used_pages);
        if !active.is_empty() && prompt_pages + reserve > avail {
            continue;
        }
        used_pages += prompt_pages;
        active.push((5500, 0));
        admitted += 1;
    }
    assert!((10..=24).contains(&admitted), "admitted={}", admitted);
    let total_reserve: usize = active.iter().map(|&(m, g)| decode_reserve_pages(&[(m, g)], 0, true)).sum();
    assert!(used_pages + total_reserve <= POOL_PAGES_262K + 64);

    let mut active_1m: Vec<(usize, usize)> = Vec::new();
    let mut used_1m = 0usize;
    for _ in 0..20 {
        let reserve = decode_reserve_pages(&active_1m, 5500, !active_1m.is_empty());
        assert!(prompt_pages + reserve <= 8192 - used_1m);
        used_1m += prompt_pages;
        active_1m.push((5500, 0));
    }
    assert_eq!(active_1m.len(), 20);
}

fn zero_metrics() -> ServerMetrics {
    use std::sync::atomic::AtomicU64;
    ServerMetrics {
        requests_total: AtomicU64::new(0), active_seqs: AtomicU64::new(0),
        waiting_seqs: AtomicU64::new(0), prompt_tokens_total: AtomicU64::new(0),
        cached_tokens_total: AtomicU64::new(0), gen_tokens_total: AtomicU64::new(0),
        spec_steps_total: AtomicU64::new(0), spec_accepted_total: AtomicU64::new(0),
        radix_evictions_total: AtomicU64::new(0), snap_evictions_total: AtomicU64::new(0),
        hidraft_strips_total: AtomicU64::new(0), radix_miss_no_snap_total: AtomicU64::new(0),
        queue_wait_ms_total: AtomicU64::new(0), queue_wait_ms_last: AtomicU64::new(0),
        json_guard_fallbacks_total: AtomicU64::new(0),
        swa_snaps_count: AtomicU64::new(0), swa_dflash_bytes: AtomicU64::new(0),
        swa_dflash_budget_bytes: AtomicU64::new(0),
        hidraft_snap_bytes: AtomicU64::new(0), hidraft_snap_budget_bytes: AtomicU64::new(0),
        vis_cache_bytes: AtomicU64::new(0),
        dflash_strips_total: AtomicU64::new(0), kv_ram_spills_total: AtomicU64::new(0),
        kv_ram_restores_total: AtomicU64::new(0), kv_ram_evictions_total: AtomicU64::new(0),
        kv_ram_bytes: AtomicU64::new(0), kv_disk_writes_total: AtomicU64::new(0),
        kv_disk_restores_total: AtomicU64::new(0), kv_disk_errors_total: AtomicU64::new(0),
        kv_disk_evictions_total: AtomicU64::new(0), kv_disk_dropped_total: AtomicU64::new(0),
        kv_disk_free_bytes: AtomicU64::new(0), kv_disk_reserve_bytes: AtomicU64::new(0),
        kv_disk_drops_by_reason: [const { AtomicU64::new(0) }; 16],
        kv_disk_evictions_by_reason: [const { AtomicU64::new(0) }; 16],
        kv_disk_pending_jobs: AtomicU64::new(0), kv_disk_pending_bytes: AtomicU64::new(0),
        kv_disk_dropped_duplicate: AtomicU64::new(0), diag_dropped_events: AtomicU64::new(0),
        kv_disk_bytes: AtomicU64::new(0), max_ctx: 1024, max_slots: 1,
        model_name: "m".to_string(),
    }
}

#[test]
fn queue_wait_excludes_restore_and_alloc_time() {
    use super::state::admission_queue_wait_ms;
    let t_queue_enter = Instant::now();
    let admission_start = t_queue_enter + Duration::from_millis(12);
    let prefill_start = admission_start + Duration::from_millis(80); // restore + alloc
    assert_eq!(admission_queue_wait_ms(t_queue_enter, admission_start), 12);
    assert_eq!(admission_queue_wait_ms(t_queue_enter, prefill_start), 92);

    let mut seq = test_seq(vec![1; 8], 0).0;
    seq.t_queue_enter = t_queue_enter;
    seq.t_admit = admission_start;
    seq.prefill_start = prefill_start;
    seq.t_restore_start = Some(admission_start);
    seq.t_restore_done = None;
    seq.t_prefill_done = Some(prefill_start + Duration::from_millis(10));
    seq.t_first_tok = Some(prefill_start + Duration::from_millis(10));
    seq.t_last_tok = Some(prefill_start + Duration::from_millis(30));
    let timings = build_request_timings(
        &seq,
        prefill_start + Duration::from_millis(30),
        &zero_metrics(),
    );
    assert!((timings.queue_wait_ms.unwrap() - 12.0).abs() < 1e-6, "queue_wait_ms={:?}", timings.queue_wait_ms);
    assert!((timings.prefill_ms.unwrap() - 10.0).abs() < 1e-6, "prefill_ms={:?}", timings.prefill_ms);
    assert!((timings.decode_ms.unwrap() - 20.0).abs() < 1e-6, "decode_ms={:?}", timings.decode_ms);
}

#[test]
fn build_request_timings_records_only_reached_phases() {
    let base = Instant::now();
    let metrics = zero_metrics();
    // Cancelled while prefilling (before first token): only queue and wall.
    let mut seq = test_seq(vec![1; 8], 0).0;
    seq.t_http_recv = base;
    seq.t_prep_done = Some(base + Duration::from_millis(2));
    seq.t_queue_enter = base + Duration::from_millis(4);
    seq.t_admit = base + Duration::from_millis(9);
    seq.prefill_start = base + Duration::from_millis(12);
    let t = build_request_timings(&seq, base + Duration::from_millis(40), &metrics);
    assert!((t.queue_wait_ms.unwrap() - 5.0).abs() < 1e-6);
    assert!(t.prefill_ms.is_none(), "unfinished prefill must not fabricate a sample");
    assert!(t.decode_ms.is_none());
    assert!(t.ttft_ms.is_none());
    assert!((t.total_ms - 40.0).abs() < 1e-6);

    // Prefill completed and first token emitted, cancelled before decode.
    seq.t_prefill_done = Some(base + Duration::from_millis(30));
    seq.t_first_tok = Some(base + Duration::from_millis(30));
    seq.t_last_tok = Some(base + Duration::from_millis(30));
    let t = build_request_timings(&seq, base + Duration::from_millis(35), &metrics);
    assert!((t.prefill_ms.unwrap() - 18.0).abs() < 1e-6);
    assert!(t.ttft_ms.is_some());
    assert!(t.decode_ms.is_none(), "no decode interval before cancel");

    // Decode measured before cancel: all reached phases are present.
    seq.t_last_tok = Some(base + Duration::from_millis(55));
    let t = build_request_timings(&seq, base + Duration::from_millis(60), &metrics);
    assert!((t.decode_ms.unwrap() - 25.0).abs() < 1e-6);
}

#[test]
fn json_guard_fallback_increments_counter_for_rows_and_trees() {
    use super::json_rows::{allowed_candidates, GuardedTreeRows};
    use crate::chat::GrammarEngine;
    use crate::spec::DraftTree;
    use llguidance::toktrie::SimpleVob;
    use std::sync::atomic::Ordering;
    let engine = GrammarEngine::single_byte().unwrap();
    let schema = serde_json::json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "additionalProperties": false
    });
    let opened = || {
        let mut g = FastJsonGuard::from_matcher(engine.compile_json_schema(schema.clone()).unwrap());
        assert!(g.try_advance_token(b'{' as u32));
        g
    };
    let metrics = zero_metrics();
    let ids = [b'x' as i32, b'1' as i32];
    let vals = [2.0f32, 1.0];
    let mut row_fallback = |mask: &SimpleVob| -> anyhow::Result<(Vec<i32>, Vec<f32>)> {
        Ok((vec![mask.first_bit_set().unwrap() as i32], vec![0.5]))
    };
    let (_, _, used) = allowed_candidates(
        &ids,
        &vals,
        &mut opened(),
        Some(&mut row_fallback),
        Some(&metrics),
    )
    .unwrap();
    assert!(used);
    assert_eq!(metrics.json_guard_fallbacks_total.load(Ordering::Relaxed), 1);

    let tree = DraftTree::from_linear(b'{' as u32, &[]);
    let mut tree_fallback = |_node: usize, mask: &SimpleVob| -> anyhow::Result<(Vec<i32>, Vec<f32>)> {
        Ok((vec![mask.first_bit_set().unwrap() as i32], vec![0.5]))
    };
    let rows = GuardedTreeRows::new(
        &tree,
        &ids,
        &vals,
        2,
        &opened(),
        Some(&mut tree_fallback),
        Some(&metrics),
    )
    .unwrap();
    assert!(rows.used_fallback[0]);
    assert_eq!(metrics.json_guard_fallbacks_total.load(Ordering::Relaxed), 2);

    // A row with an allowed top-k candidate must not count as fallback.
    let mut g = opened();
    let mut allowed_fallback = |_mask: &SimpleVob| -> anyhow::Result<(Vec<i32>, Vec<f32>)> {
        anyhow::bail!("fallback must not run")
    };
    let allowed_ids = [b'"' as i32];
    let allowed_vals = [1.0f32];
    let (_, _, used) = allowed_candidates(
        &allowed_ids,
        &allowed_vals,
        &mut g,
        Some(&mut allowed_fallback),
        Some(&metrics),
    )
    .unwrap();
    assert!(!used);
    assert_eq!(metrics.json_guard_fallbacks_total.load(Ordering::Relaxed), 2);
}

#[test]
fn eom_eot_control_tokens_stay_aligned_with_completion_tokens_and_isolate_errors() {
    let tok = Tokenizer::from_test_pieces(&[
        ("hi", false),
        ("<|eom|>", true),
        ("<|eot|>", true),
        ("<|eos|>", true),
    ]);
    let (mut seq, mut rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;

    let row2 = LogitRow { ids: &[2], vals: &[1.0], row_lse: 2.0, emitted_logit: None };
    let row1 = LogitRow { ids: &[1], vals: &[1.0], row_lse: 2.0, emitted_logit: None };
    assert!(!emit_seq_token_isolated(&mut seq, &tok, 2, 3, 2, 1, Some(row2), false));
    assert!(!emit_seq_token_isolated(&mut seq, &tok, 1, 3, 2, 1, Some(row1), false));
    assert_eq!(seq.gen_tokens.len(), 0);
    assert_eq!(seq.logprobs.len(), 0);

    let row0 = LogitRow { ids: &[0], vals: &[2.0], row_lse: 2.5, emitted_logit: None };
    assert!(!emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some(row0), false));
    assert_eq!(seq.gen_tokens.len(), 1);
    assert_eq!(seq.logprobs.len(), 1);

    let ev0 = rx.try_recv().unwrap();
    let ev1 = rx.try_recv().unwrap();
    let ev2 = rx.try_recv().unwrap();
    assert!(matches!(ev0, StreamEvent::Token { id: 2, logprob: None, .. }));
    assert!(matches!(ev1, StreamEvent::Token { id: 1, logprob: None, .. }));
    assert!(matches!(ev2, StreamEvent::Token { id: 0, logprob: Some(_), .. }));

    let bad_row = LogitRow { ids: &[0], vals: &[2.0], row_lse: -1e30, emitted_logit: None };
    assert!(emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some(bad_row), false));
    assert!(seq.errored);
    assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
}

#[test]
fn multibyte_emoji_split_across_tokens_emits_valid_utf8() {
    let (mut seq, _rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.max_tokens = 16;
    // Rocket emoji 🚀 = [0xF0, 0x9F, 0x9A, 0x80], fire 🔥 = [0xF0, 0x9F, 0x94, 0xA5]
    assert_eq!(seq.decode_utf8_incremental(b"Hi "), "Hi ");
    assert_eq!(seq.decode_utf8_incremental(&[0xF0, 0x9F]), "");
    assert_eq!(seq.decode_utf8_incremental(&[0x9A, 0x80]), "🚀");
    assert_eq!(seq.decode_utf8_incremental(&[0xF0]), "");
    assert_eq!(seq.decode_utf8_incremental(&[0x9F, 0x94, 0xA5, b'!']), "🔥!");
    assert!(seq.flush_utf8_pending().is_none());
    // Incomplete dangling byte at EOS flushes to replacement char rather than being silently dropped
    assert_eq!(seq.decode_utf8_incremental(&[0xF0, 0x9F]), "");
    assert_eq!(seq.flush_utf8_pending().as_deref(), Some("\u{FFFD}"));
}

#[test]
fn utf8_tail_flushed_before_eom_eot_survives_stream_parser() {
    use crate::chat::{MuseControlIds, MuseStreamParser, StreamDelta};
    let tok = Tokenizer::from_test_pieces(&[
        ("ok", false),
        ("<|eom|>", true),
        ("<|eot|>", true),
        ("<|eos|>", true),
    ]);
    let ctrl = MuseControlIds { start: None, message: None, eom: Some(1), eot: Some(2) };
    let (mut seq, mut rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.started_in_thinking = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 16;

    // Seed dangling multibyte bytes right before <|eom|> (non-stopping control transition).
    assert_eq!(seq.decode_utf8_incremental(&[0xF0, 0x9F]), "");
    assert!(!emit_seq_token_isolated(&mut seq, &tok, 1, 3, 2, 1, None, false));
    assert_eq!(seq.gen_text, "\u{FFFD}<|eom|>");
    assert!(seq.utf8_pending.is_empty());

    let mut parser = MuseStreamParser::new_with_control_ids(true, false, ctrl);
    let mut reasoning = String::new();
    let mut saw_tail_before_eom = false;
    while let Ok(ev) = rx.try_recv() {
        if let StreamEvent::Token { id, text, .. } = ev {
            if text == "\u{FFFD}" {
                assert_eq!(id, u32::MAX, "flushed tail before eom must use sentinel id");
                saw_tail_before_eom = true;
            }
            for d in parser.push_token(id, &text) {
                if let StreamDelta::Reasoning(s) = d {
                    reasoning.push_str(&s);
                }
            }
        }
    }
    for d in parser.finish() {
        if let StreamDelta::Reasoning(s) = d {
            reasoning.push_str(&s);
        }
    }
    assert!(saw_tail_before_eom);
    assert_eq!(reasoning, "\u{FFFD}");

    // Seed dangling multibyte bytes right before <|eot|> (stopping transition).
    assert_eq!(seq.decode_utf8_incremental(&[0xE2, 0x82]), "");
    assert!(emit_seq_token_isolated(&mut seq, &tok, 2, 3, 2, 1, None, false));
    assert!(seq.utf8_pending.is_empty());

    let mut parser2 = MuseStreamParser::new_with_control_ids(false, false, ctrl);
    let mut content = String::new();
    while let Ok(ev) = rx.try_recv() {
        if let StreamEvent::Token { id, text, .. } = ev {
            assert_eq!(id, u32::MAX, "flushed tail before eot must use sentinel id");
            for d in parser2.push_token(id, &text) {
                if let StreamDelta::Content(s) = d {
                    content.push_str(&s);
                }
            }
        }
    }
    for d in parser2.finish() {
        if let StreamDelta::Content(s) = d {
            content.push_str(&s);
        }
    }
    assert_eq!(content, "\u{FFFD}");
}

#[test]
fn final_stop_tap_flush_gate_cases() {
    use super::admission::needs_final_stop_tap_flush;
    use crate::radix::SNAP_MIN_TOKENS;

    let (mut seq, _rx) = test_seq(vec![1; SNAP_MIN_TOKENS], 1);
    seq.history = vec![1; SNAP_MIN_TOKENS];
    seq.prefill_done = true;
    seq.stopped_by_emit = true;
    seq.dflash_slot = Some(0);
    seq.df_taps_seeded = SNAP_MIN_TOKENS;
    seq.pos = SNAP_MIN_TOKENS;
    seq.hidraft_staged_len = 0;
    seq.turn_ckpt_saved = false;
    seq.errored = false;

    assert!(needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 64));
    assert!(!needs_final_stop_tap_flush(&seq, false, SNAP_MIN_TOKENS + 64));
    assert!(!needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 1));

    seq.history.push(2); // already forwarded (e.g. accepted-loop stop)
    assert!(!needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 64));
    seq.history.pop();

    seq.turn_ckpt_saved = true;
    // Full assistant-reply history is cached at finish_seq even when a
    // pre-<|eot|> turn checkpoint was already saved, so the final stop
    // token tap must still be flushed.
    assert!(needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 64));
    seq.turn_ckpt_saved = false;

    seq.hidraft_staged_len = 64;
    assert!(!needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 64));
    seq.hidraft_staged_len = 0;

    seq.stopped_by_emit = false;
    assert!(!needs_final_stop_tap_flush(&seq, true, SNAP_MIN_TOKENS + 64));
}

#[test]
fn vis_cache_drops_only_the_least_recently_used_image() {
    use super::admission::VisCache;
    let img = || Arc::new(EncodedImage { n_tokens: 1, grid_w: 2, grid_h: 2, content_hash: 0, token_ids: vec![], embds_f16: vec![] });
    let mut cache = VisCache::default();
    for h in 0..VisCache::MAX as u64 {
        cache.insert(h, img());
    }
    assert!(cache.get(0).is_some()); // used again: image 1 is now the oldest
    cache.insert(1000, img());
    assert!(cache.get(1).is_none());
    assert!(cache.get(0).is_some() && cache.get(2).is_some() && cache.get(1000).is_some());
}

#[test]
fn vis_cache_enforces_byte_budget_and_tracks_bytes() {
    use super::admission::VisCache;
    // Verify exact byte tracking across insert, miss, and key replacement.
    let small = |n_u16: usize| {
        Arc::new(EncodedImage {
            n_tokens: 1,
            grid_w: 2,
            grid_h: 2,
            content_hash: 0,
            token_ids: vec![-1, -2],
            embds_f16: vec![0u16; n_u16],
        })
    };
    let mut cache = VisCache::default();
    assert_eq!(cache.total_bytes(), 0);
    cache.insert(1, small(10));
    assert_eq!(cache.total_bytes(), 10 * 2 + 2 * 4);
    assert!(cache.get(999).is_none()); // miss must not crash or alter bytes
    assert_eq!(cache.total_bytes(), 10 * 2 + 2 * 4);
    // Replace existing key updates total_bytes cleanly.
    cache.insert(1, small(4));
    assert_eq!(cache.total_bytes(), 4 * 2 + 2 * 4);
}

fn dirty_hidraft(seq: &mut ActiveSeq) {
    seq.hidraft_staged_len = 99;
    seq.hidraft_far_staged = true;
    seq.hidraft_planned_pages = vec![1, 2, 3];
    seq.hidraft_pending_off = 7;
    seq.hidraft_pending_bytes = 9;
}

fn assert_hidraft_slot_cleared(seq: &ActiveSeq) {
    assert_eq!(seq.hidraft_staged_len, 0);
    assert!(!seq.hidraft_far_staged);
    assert!(seq.hidraft_planned_pages.is_empty());
    assert_eq!(seq.hidraft_pending_off, 0);
    assert_eq!(seq.hidraft_pending_bytes, 0);
}

#[test]
fn reset_hidraft_slot_state_clears_all_five_fields_and_preserves_tail() {
    let mut seq = test_seq(vec![1; 16], 10).0;
    seq.hidraft_tail = vec![42, 43];
    dirty_hidraft(&mut seq);
    seq.reset_hidraft_slot_state();
    assert_hidraft_slot_cleared(&seq);
    assert_eq!(seq.hidraft_tail, vec![42, 43]);
}

#[test]
fn draft_pool_reclaim_and_grant_clear_all_five_hidraft_fields() {
    use super::draft_pool::rebalance_draft_slots;
    let mut victim = test_seq(vec![1; 100], 10).0;
    victim.prefill_done = false;
    victim.dflash_slot = Some(0);
    victim.hidraft_tail = vec![1];
    dirty_hidraft(&mut victim);
    let mut decoder = test_seq(vec![1; 40], 30).0;
    decoder.prefill_done = true;
    decoder.dflash_slot = None;
    dirty_hidraft(&mut decoder);
    let mut active = vec![victim, decoder];
    let mut free: Vec<usize> = Vec::new();
    rebalance_draft_slots(&mut active, &mut free, 1);
    assert_eq!(active[0].dflash_slot, None);
    assert_hidraft_slot_cleared(&active[0]);
    assert_eq!(active[0].hidraft_tail, vec![1]);
    assert_eq!(active[1].dflash_slot, Some(0));
    assert_hidraft_slot_cleared(&active[1]);
    assert!(free.is_empty());
}

#[test]
fn errored_seq_skips_radix_caching_and_suppresses_done() {
    use super::admission::{should_cache_finish_prefix, should_emit_done};
    use crate::radix::SNAP_MIN_TOKENS;
    let mut seq = test_seq(vec![1; SNAP_MIN_TOKENS], SNAP_MIN_TOKENS).0;
    seq.prefill_done = true;
    seq.cache_prompt = true;
    seq.history = vec![1; SNAP_MIN_TOKENS];
    seq.pos = SNAP_MIN_TOKENS;
    seq.errored = false;
    assert!(should_cache_finish_prefix(&seq));
    assert!(should_emit_done(&seq));
    seq.errored = true;
    assert!(!should_cache_finish_prefix(&seq));
    assert!(!should_emit_done(&seq));
    seq.errored = false;
    seq.cache_prompt = false;
    assert!(!should_cache_finish_prefix(&seq));
    assert!(should_emit_done(&seq));
}

#[test]
fn finalize_prefill_checkpoint_err_keeps_turn_ckpt_unsaved_and_restores_tail() {
    use super::prefill::finalize_prefill_checkpoint;
    let mut seq = test_seq(vec![1; 16], 16).0;
    seq.turn_ckpt_saved = false;
    seq.hidraft_base = None;
    // Simulate the take into the Arc in save_prefill_checkpoint.
    seq.hidraft_tail = Vec::new();
    finalize_prefill_checkpoint(
        &mut seq,
        Err(anyhow::anyhow!("insert boom")),
        Some(Arc::new(vec![1, 2, 3, 4])),
        true,
        false,
    );
    assert!(!seq.turn_ckpt_saved);
    assert!(seq.hidraft_base.is_none());
    assert_eq!(seq.hidraft_tail, vec![1, 2, 3, 4]);

    let mut ok_seq = test_seq(vec![1; 16], 16).0;
    ok_seq.hidraft_tail = Vec::new();
    finalize_prefill_checkpoint(
        &mut ok_seq,
        Ok(()),
        Some(Arc::new(vec![5, 6])),
        true,
        false,
    );
    assert!(ok_seq.turn_ckpt_saved);
    assert_eq!(ok_seq.hidraft_base.as_ref().map(|a| a.as_slice()), Some(&[5, 6][..]));
    assert!(ok_seq.hidraft_tail.is_empty());
}

#[test]
fn batched_decode_oom_victim_prefers_prefill_done_decoders_over_prefillers() {
    use super::admission::batched_decode_oom_victim_index;
    // Innocent prefiller: newest req_id and gen_tokens.len() == 0.
    let mut prefiller = test_seq(vec![1; 100], 10).0;
    prefiller.req_id = 99;
    prefiller.prefill_done = false;
    prefiller.gen_tokens = Vec::new();
    // Decoder with more generated tokens and an older req_id.
    let mut decoder = test_seq(vec![1; 40], 30).0;
    decoder.req_id = 2;
    decoder.prefill_done = true;
    decoder.gen_tokens = vec![7, 8, 9];
    // Decoder with the fewest generated tokens among decoders.
    let mut short_decoder = test_seq(vec![1; 40], 30).0;
    short_decoder.req_id = 3;
    short_decoder.prefill_done = true;
    short_decoder.gen_tokens = vec![7];
    let active = vec![prefiller, decoder, short_decoder];
    assert_eq!(batched_decode_oom_victim_index(&active), 2);
    // With only one decoder, it is evicted instead of the prefiller.
    let mut prefiller2 = test_seq(vec![1; 100], 10).0;
    prefiller2.req_id = 99;
    prefiller2.prefill_done = false;
    let mut decoder2 = test_seq(vec![1; 40], 30).0;
    decoder2.req_id = 2;
    decoder2.prefill_done = true;
    decoder2.gen_tokens = vec![7, 8, 9];
    assert_eq!(batched_decode_oom_victim_index(&[prefiller2, decoder2]), 1);
    // No decoder: fall back to all of active, smallest gen, newest req_id.
    let mut a = test_seq(vec![1; 100], 10).0;
    a.req_id = 10;
    a.gen_tokens = vec![1, 2];
    let mut b = test_seq(vec![1; 100], 10).0;
    b.req_id = 9;
    b.gen_tokens = Vec::new();
    let mut c = test_seq(vec![1; 100], 10).0;
    c.req_id = 11;
    c.gen_tokens = Vec::new();
    assert_eq!(batched_decode_oom_victim_index(&[a, b, c]), 2);
    assert_eq!(batched_decode_oom_victim_index(&[]), 0);
}

#[test]
fn drafter_reload_attempt_allowed_gates_load_on_30s_cooldown() {
    use super::admission::drafter_reload_attempt_allowed;
    use std::time::Duration;
    let now = Instant::now();
    // No prior attempt: attempt immediately.
    assert!(drafter_reload_attempt_allowed(None, now));
    // Within 30s of a failed attempt: skip the load.
    assert!(!drafter_reload_attempt_allowed(Some(now - Duration::from_secs(1)), now));
    assert!(!drafter_reload_attempt_allowed(Some(now - Duration::from_secs(29)), now));
    // At and after 30s: allowed again.
    assert!(drafter_reload_attempt_allowed(Some(now - Duration::from_secs(30)), now));
    assert!(drafter_reload_attempt_allowed(Some(now - Duration::from_secs(31)), now));
    // A future timestamp (clock skew in tests) must not allow an attempt.
    assert!(!drafter_reload_attempt_allowed(Some(now + Duration::from_secs(5)), now));
}

#[test]
fn mid_burst_eos_desync_pos_ahead_of_history_is_not_cached() {
    use super::admission::should_cache_finish_prefix;
    use crate::radix::SNAP_MIN_TOKENS;
    let mut seq = test_seq(vec![1; SNAP_MIN_TOKENS], SNAP_MIN_TOKENS + 3).0;
    seq.prefill_done = true;
    seq.cache_prompt = true;
    seq.history = vec![1; SNAP_MIN_TOKENS];
    seq.errored = false;
    // pos advanced by full n_keep after an early EOS break.
    assert_eq!(seq.pos, SNAP_MIN_TOKENS + 3);
    assert!(!should_cache_finish_prefix(&seq));
    seq.pos = SNAP_MIN_TOKENS - 1;
    assert!(!should_cache_finish_prefix(&seq));
    seq.pos = SNAP_MIN_TOKENS;
    assert!(should_cache_finish_prefix(&seq));
}

#[test]
fn restored_hidraft_tail_cap_enforces_hd_cap_and_aggregate() {
    use super::admission::{restored_hidraft_tail_cap, HIDRAFT_AGGREGATE_CAP_BYTES};
    use crate::dflash::HD_TOK_Q8_BYTES;
    const GIB: usize = 1024 * 1024 * 1024;
    // Long prompt matching a short snapshot: full-prompt need ~5.2 GiB
    // exceeds the 1 GiB hd_cap, so HiDraft is dropped (no multi-GB tail).
    assert_eq!(restored_hidraft_tail_cap(480_000, 32_768, 32_768 * HD_TOK_Q8_BYTES, GIB, 0), None);
    // Restored bytes must be exactly `matched` tokens.
    assert_eq!(restored_hidraft_tail_cap(40_000, 20_000, 20_000 * HD_TOK_Q8_BYTES + 1, GIB, 0), None);
    // Within both caps: tail is prompt-matched + 512 tokens.
    assert_eq!(restored_hidraft_tail_cap(40_000, 20_000, 20_000 * HD_TOK_Q8_BYTES, GIB, 0), Some((40_000 - 20_000 + 512) * HD_TOK_Q8_BYTES));
    // Aggregate 12 GiB: cur one byte over the room left by need fails;
    // exactly the room left passes.
    let need = (32_768 + 1024) * HD_TOK_Q8_BYTES;
    assert_eq!(restored_hidraft_tail_cap(32_768, 0, 0, usize::MAX, HIDRAFT_AGGREGATE_CAP_BYTES - need + 1), None);
    assert_eq!(restored_hidraft_tail_cap(32_768, 0, 0, usize::MAX, HIDRAFT_AGGREGATE_CAP_BYTES - need), Some((32_768 + 512) * HD_TOK_Q8_BYTES));
}

#[test]
fn eot_checkpoint_positions_precomputed_once_and_boundary_uses_them() {
    use super::prefill::eot_checkpoint_positions;
    let mut prompt = vec![10u32; 287];
    prompt.push(999);
    prompt.extend_from_slice(&vec![20; 200]);
    prompt.push(999);
    prompt.extend_from_slice(&vec![30; 200]);
    prompt.push(999);
    prompt.extend_from_slice(&[1, 2, 3, 4, 5]);
    assert_eq!(eot_checkpoint_positions(&prompt, 999), (Some(288), Some(480)));
    // Header EOT alone: first fires, last searches before the header tail.
    let mut hdr = vec![10u32; 1190];
    hdr[1184] = 999;
    hdr[1185..].copy_from_slice(&[1, 2, 3, 4, 5]);
    assert_eq!(eot_checkpoint_positions(&hdr, 999), (Some(1184), None));
    assert_eq!(eot_checkpoint_positions(&vec![10; 100], 999), (None, None));
    // Boundary uses the stored fields: removing the token afterwards
    // must not move the cap.
    let mut toks = vec![10u32; 1200];
    toks[700] = 999;
    let mut seq = test_seq(toks, 680).0;
    assert_eq!((seq.first_eot_aligned, seq.last_eot_aligned), (Some(688), Some(688)));
    seq.prompt_tokens[700] = 10;
    let pb = prefill_boundary_cap(&seq, 64, 999);
    assert_eq!(pb.cap, 8);
    assert!(pb.is_boundary);
}

#[test]
fn decodable_indices_excludes_unfinished_and_errored() {
    use super::spec_mixed::decodable_indices;
    let mut seqs: Vec<ActiveSeq> = Vec::new();
    for (done, errored) in [(true, false), (true, true), (false, false), (true, false)] {
        let mut s = test_seq(vec![1; 8], 0).0;
        s.prefill_done = done;
        s.errored = errored;
        seqs.push(s);
    }
    assert_eq!(decodable_indices(&seqs), vec![0, 3]);
}

#[test]
fn record_final_sample_marks_prefill_done_only_on_success() {
    use super::prefill_pack::record_final_sample;
    let mut seq = test_seq(vec![1; 8], 0).0;
    assert!(record_final_sample(&mut seq, Ok((42, None)), 7).is_ok());
    assert!(seq.prefill_done && seq.t_prefill_done.is_some() && !seq.errored);
    let mut bad = test_seq(vec![1; 8], 0).0;
    assert!(record_final_sample(&mut bad, Err(anyhow::anyhow!("grammar")), 7).is_err());
    assert!(!bad.prefill_done && bad.t_prefill_done.is_none() && bad.errored && bad.stopped_by_emit && bad.anchor == 7);
}

#[test]
fn restored_prefix_never_consumes_final_prompt_token() {
    use super::state::clamp_restored_prefix;
    assert_eq!(clamp_restored_prefix(5872, 5872), 5871);
    assert_eq!(clamp_restored_prefix(5871, 5760), 5760);
    assert_eq!(clamp_restored_prefix(1, 1), 0);
    assert_eq!(clamp_restored_prefix(0, 0), 0);
}

#[test]
fn build_request_timings_uses_admit_decision_and_restore_span() {
    let base = Instant::now();
    let metrics = zero_metrics();
    let mut seq = test_seq(vec![1; 8], 0).0;
    seq.t_http_recv = base;
    seq.t_queue_enter = base + Duration::from_millis(4);
    seq.t_admit = base + Duration::from_millis(9); // batch admission_start
    seq.t_admit_decision = Some(base + Duration::from_millis(30)); // #2, after #1's restore
    seq.t_restore_start = Some(base + Duration::from_millis(35));
    seq.t_restore_done = Some(base + Duration::from_millis(40));
    let t = build_request_timings(&seq, base + Duration::from_millis(50), &metrics);
    assert!((t.queue_wait_ms.unwrap() - 26.0).abs() < 1e-6, "queue_wait_ms={:?}", t.queue_wait_ms);
    assert!((t.restore_ms - 5.0).abs() < 1e-6, "restore_ms={}", t.restore_ms);
    // Fixtures without a decision instant fall back to t_admit.
    seq.t_admit_decision = None;
    let t = build_request_timings(&seq, base + Duration::from_millis(50), &metrics);
    assert!((t.queue_wait_ms.unwrap() - 5.0).abs() < 1e-6);
}
