//! CPU tests for the thinking answer reserve and forced-close state machine.

use super::logprobs::{emit_seq_token_isolated, LogitRow};
use super::state::{clamp_draft_len, clamp_node_budget, ActiveSeq, StreamEvent, SPEC_MAX_BURST};
use super::tests::test_seq;
use crate::answer_reserve::{
    plan_reasoning_budget, auto_answer_reserve, ReservePolicy, MUSE_REASONING_CLOSE,
};
use crate::chat::{FastJsonGuard, MuseControlIds, MuseStreamParser, StreamDelta};
use crate::tokenizer::Tokenizer;

const EOM: u32 = 0;
const START: u32 = 1;
const MESSAGE: u32 = 2;
const EOT: u32 = 3;
const HEADER_TEXT: u32 = 4;
const THINK: u32 = 5;
const ANSWER: u32 = 6;
const USER_WORD: u32 = 7;

fn reserve_tokenizer() -> (Tokenizer, MuseControlIds, Vec<u32>) {
    let tok = Tokenizer::from_test_pieces(&[
        ("<|eom|>", true),
        ("<|start|>", true),
        ("<|message|>", true),
        ("<|eot|>", true),
        ("assistant\u{0120}to=user", false),
        ("think", false),
        ("answer", false),
        ("user", false),
    ]);
    let ctrl = MuseControlIds::from_tokenizer(&tok);
    let close = tok.encode(MUSE_REASONING_CLOSE, false);
    assert_eq!(close, vec![EOM, START, HEADER_TEXT, MESSAGE]);
    (tok, ctrl, close)
}

fn emit_for(seq: &mut ActiveSeq, tok: &Tokenizer, id: u32, forced: bool) -> bool {
    emit_seq_token_isolated(seq, tok, id, EOT + 100, EOT, EOM, None, forced)
}

#[test]
fn spec_burst_constant_is_derived_from_component_limits() {
    assert_eq!(super::spec_single::SINGLE_SUFFIX_MAX_DRAFT, 63);
    assert_eq!(crate::spec_grow::SPEC_BATCH_MAX_M, 64);
    assert_eq!(SPEC_MAX_BURST, 64);
    assert_eq!(
        SPEC_MAX_BURST,
        (super::spec_single::SINGLE_SUFFIX_MAX_DRAFT + 1)
            .max(crate::spec_grow::SPEC_BATCH_MAX_M)
    );
}

#[test]
fn force_active_only_at_reasoning_limit() {
    let (_tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 10_000;
    seq.started_in_thinking = true;
    seq.reasoning_limit = 1_000;
    seq.reasoning_close_tokens = close;
    // `force_active` is only `rem == 0` (the `rem == 1` plain route is
    // `spec_budget_too_small`, not this flag); the node budget is
    // clamped to `rem` instead of disabling forcing a burst early.
    for rem in [SPEC_MAX_BURST, SPEC_MAX_BURST - 1, 2, 1] {
        seq.gen_tokens.resize(seq.reasoning_limit - rem, THINK);
        assert_eq!(seq.reasoning_remaining(), Some(rem), "rem={rem}");
        assert!(!seq.reasoning_force_active(), "rem={rem}");
        assert!(!seq.spec_reasoning_boundary_reached(), "rem={rem}");
    }
    seq.gen_tokens.resize(seq.reasoning_limit, THINK);
    assert_eq!(seq.reasoning_remaining(), Some(0));
    assert!(seq.reasoning_force_active());
    assert!(seq.spec_reasoning_boundary_reached());
}

#[test]
fn speculation_stays_enabled_and_never_overshoots_for_1_lt_rem_lt_64() {
    let (_tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(vec![1; 16], 10);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 10_000;
    seq.dflash_slot = Some(0);
    seq.df_taps_seeded = 1;
    seq.started_in_thinking = true;
    seq.reasoning_limit = 1_000;
    seq.reasoning_close_tokens = close;
    for rem in 2..SPEC_MAX_BURST {
        seq.gen_tokens.resize(seq.reasoning_limit - rem, THINK);
        assert_eq!(seq.reasoning_remaining(), Some(rem), "rem={rem}");
        assert!(!seq.reasoning_force_active(), "rem={rem}");
        assert!(!seq.spec_reasoning_boundary_reached(), "rem={rem}");
        // Batched partition keeps the sequence on the spec path.
        let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
        assert_eq!(spec, vec![0], "rem={rem}");
        assert!(plain.is_empty(), "rem={rem}");
        // A max-size (64-node) budget clamps to exactly `rem` nodes, so
        // emitting accepted + bonus can never pass the limit.
        assert_eq!(clamp_node_budget(SPEC_MAX_BURST, Some(rem)), rem, "rem={rem}");
        assert!(seq.gen_tokens.len() + clamp_node_budget(SPEC_MAX_BURST, Some(rem)) <= seq.reasoning_limit);
        // A suffix draft of `d` tokens is a `d + 1` node tree.
        assert_eq!(clamp_draft_len(super::spec_single::SINGLE_SUFFIX_MAX_DRAFT, Some(rem)), rem - 1, "rem={rem}");
        assert!(clamp_draft_len(63, Some(rem)) < rem);
    }
    // `rem == 1`: no draft block fits (2-node minimum), so the
    // sequence routes to plain M=1 — `remaining_output_budget() < 2`
    // in `spec_single` / `partition_spec_plain` — even though
    // `reasoning_force_active` stays false; no suffix draft fits.
    seq.gen_tokens.resize(seq.reasoning_limit - 1, THINK);
    assert_eq!(seq.reasoning_remaining(), Some(1));
    assert!(!seq.reasoning_force_active());
    assert_eq!(seq.remaining_output_budget(), 1);
    assert!(seq.spec_budget_too_small());
    let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
    assert!(spec.is_empty());
    assert_eq!(plain, vec![0]);
    assert_eq!(clamp_node_budget(SPEC_MAX_BURST, Some(1)), 1);
    assert_eq!(clamp_draft_len(63, Some(1)), 0);
    // `rem == 0`: forced/plain only, and the clamp never asks for more
    // than the 1-node commit-loop-suppressed shape.
    seq.gen_tokens.resize(seq.reasoning_limit, THINK);
    assert!(seq.reasoning_force_active());
    assert_eq!(clamp_node_budget(SPEC_MAX_BURST, Some(0)), 1);
}


#[test]
fn clamp_helpers_leave_unbounded_and_disabled_reserves_alone() {
    assert_eq!(clamp_node_budget(64, None), 64);
    assert_eq!(clamp_node_budget(32, Some(100)), 32);
    assert_eq!(clamp_draft_len(63, None), 63);
    assert_eq!(clamp_draft_len(15, Some(100)), 15);
}

#[test]
fn natural_switch_ends_reasoning_accounting_in_same_burst() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 100;
    seq.started_in_thinking = true;
    seq.reasoning_limit = 10;
    seq.reasoning_close_tokens = close;
    seq.gen_tokens = vec![THINK; 8]; // rem == 2
    assert_eq!(seq.reasoning_remaining(), Some(2));
    // A natural `< |eom|>` is uncounted and switches phases: accounting
    // stops immediately, so later tokens are answer tokens, not
    // reasoning tokens against the limit.
    assert!(!emit_for(&mut seq, &tok, EOM, false));
    assert!(seq.seen_thinking_switch);
    assert_eq!(seq.reasoning_remaining(), None);
    assert!(!seq.reasoning_force_active());
    assert!(!seq.spec_reasoning_boundary_reached());
    assert!(!emit_for(&mut seq, &tok, ANSWER, false));
    assert!(!emit_for(&mut seq, &tok, ANSWER, false));
    assert_eq!(seq.gen_tokens.len(), 10);
    assert!(!seq.reasoning_force_active());
}

#[test]
fn speculating_up_to_limit_then_forced_close_resumes_spec() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(vec![1; 16], 10);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 100;
    seq.dflash_slot = Some(0);
    seq.df_taps_seeded = 1;
    seq.started_in_thinking = true;
    seq.reasoning_limit = 5;
    seq.reasoning_close_tokens = close.clone();
    // Emit reasoning one token at a time: force never engages early.
    for _ in 0..5 {
        assert!(!seq.reasoning_force_active());
        assert!(!emit_for(&mut seq, &tok, THINK, false));
        assert!(seq.gen_tokens.len() <= seq.reasoning_limit);
    }
    assert_eq!(seq.gen_tokens.len(), seq.reasoning_limit);
    assert!(seq.reasoning_force_active());
    // Exactly the forced close-header tokens in this tokenizer.
    for id in close {
        assert_eq!(seq.take_forced_reasoning_token(), Some(id));
        assert!(!emit_for(&mut seq, &tok, id, true));
    }
    assert!(seq.reasoning_budget_finished);
    assert_eq!(seq.reasoning_remaining(), None);
    // Answer phase: normal speculation resumes immediately.
    assert!(!seq.reasoning_force_active());
    let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
    assert_eq!(spec, vec![0]);
    assert!(plain.is_empty());
    assert!(!emit_for(&mut seq, &tok, ANSWER, false));
    assert!(!seq.reasoning_force_active());
}

#[test]
fn force_state_machine_one_shot_and_accounting_with_plan() {
    let (tok, ctrl, close) = reserve_tokenizer();
    let plan = plan_reasoning_budget(&tok, ctrl, 100, ReservePolicy::Fixed(50)).unwrap();
    assert_eq!(plan.reasoning_limit, 47);
    assert_eq!(plan.reserve_tokens, 50);
    assert_eq!(plan.counted_close_tokens, 3);
    let (mut seq, mut rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 100;
    seq.started_in_thinking = true;
    seq.reasoning_limit = plan.reasoning_limit;
    seq.reasoning_close_tokens = plan.close_tokens.clone();
    seq.reasoning_close_tokens.shrink_to_fit();
    assert_eq!(seq.reasoning_close_tokens, close);
    assert_eq!(seq.take_forced_reasoning_token(), None);

    let mut parser = MuseStreamParser::new_with_control_ids(true, false, ctrl);
    let mut deltas = Vec::new();
    for _ in 0..plan.reasoning_limit {
        assert!(!emit_for(&mut seq, &tok, THINK, false));
        while let Ok(ev) = rx.try_recv() {
            if let StreamEvent::Token { id, text, .. } = ev {
                deltas.extend(parser.push_token(id, &text));
            }
        }
    }
    assert_eq!(seq.gen_tokens.len(), plan.reasoning_limit);
    let mut forced = Vec::new();
    for _ in 0..plan.close_tokens.len() {
        let id = seq.take_forced_reasoning_token().expect("forced close token");
        forced.push(id);
        assert!(!emit_for(&mut seq, &tok, id, true));
        while let Ok(ev) = rx.try_recv() {
            if let StreamEvent::Token { id, text, .. } = ev {
                deltas.extend(parser.push_token(id, &text));
            }
        }
    }
    assert_eq!(forced, plan.close_tokens);
    assert_eq!(seq.take_forced_reasoning_token(), None);
    assert!(seq.reasoning_budget_finished);
    assert!(seq.seen_thinking_switch);
    assert!(!seq.reasoning_force_active());
    assert_eq!(seq.gen_tokens.len(), 100 - 50);
    assert_eq!(
        100 - seq.gen_tokens.len(),
        plan.reserve_tokens,
        "answer reserve must be exact after forced close"
    );

    // Fill the reserved answer budget; the final token must stop exactly at max_tokens.
    for i in 0..plan.reserve_tokens {
        let stopped = emit_for(&mut seq, &tok, ANSWER, false);
        assert_eq!(stopped, i + 1 == plan.reserve_tokens);
        while let Ok(ev) = rx.try_recv() {
            if let StreamEvent::Token { id, text, .. } = ev {
                deltas.extend(parser.push_token(id, &text));
            }
        }
    }
    assert_eq!(seq.gen_tokens.len(), 100);
    deltas.extend(parser.finish());
    let mut reasoning = String::new();
    let mut content = String::new();
    for d in deltas {
        match d {
            StreamDelta::Reasoning(s) => reasoning.push_str(&s),
            StreamDelta::Content(s) => content.push_str(&s),
        }
    }
    assert!(!reasoning.contains("<|"));
    assert!(!content.contains("<|"));
    assert_eq!(parser.reasoning_tokens, plan.reasoning_limit);
    assert_eq!(parser.content_tokens, plan.reserve_tokens);
    assert_eq!(
        reasoning.len(),
        "think".len() * plan.reasoning_limit
    );
    assert_eq!(content.len(), "answer".len() * plan.reserve_tokens);
}

#[test]
fn forced_header_is_not_truncated_by_stop_strings() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, mut rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.max_tokens = 100;
    seq.reasoning_limit = 1;
    seq.reasoning_close_tokens = close.clone();
    seq.stop_strings = vec![
        "user".into(),
        "assistant".into(),
        "to=user".into(),
        "<|message|>".into(),
        "eom".into(),
    ];
    seq.gen_tokens.push(THINK);
    assert!(!emit_for(&mut seq, &tok, THINK, false));
    for id in close {
        let forced_id = seq.take_forced_reasoning_token().unwrap();
        assert_eq!(forced_id, id);
        assert!(!emit_for(&mut seq, &tok, forced_id, true));
        assert!(!seq.stopped_by_emit, "forced header token {id} must not stop");
        assert!(!seq.stop_suffix_matches());
    }
    assert!(seq.seen_thinking_switch);
    assert!(seq.gen_text.ends_with("assistant to=user<|message|>"));
    let floor = seq.stop_floor.expect("stop floor set after forced header");
    assert_eq!(floor, seq.gen_text.len());
    // Stop strings still apply to answer output after the header.
    assert!(!emit_for(&mut seq, &tok, ANSWER, false));
    while let Ok(_ev) = rx.try_recv() {}
    assert!(!seq.stopped_by_emit);
    assert!(emit_for(&mut seq, &tok, USER_WORD, false));
    assert!(seq.stopped_by_emit);
    assert_eq!(
        &seq.gen_text[floor..],
        "answer",
        "stop matched and truncated only answer output"
    );
}

#[test]
fn forced_tokens_support_logprobs_and_bypass_grammar_guard() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = Some(1);
    seq.max_tokens = 100;
    seq.reasoning_limit = 1;
    seq.reasoning_close_tokens = close;
    seq.gen_tokens.push(THINK);
    seq.json_guard = FastJsonGuard::new(true);
    for id in [EOM, START, HEADER_TEXT, MESSAGE] {
        let forced_id = seq.take_forced_reasoning_token().unwrap();
        assert_eq!(forced_id, id);
        // No logit row is needed for forced protocol tokens.
        assert!(!emit_seq_token_isolated(
            &mut seq,
            &tok,
            forced_id,
            EOT + 100,
            EOT,
            EOM,
            None,
            true,
        ));
    }
    assert!(seq.logprobs.is_empty());
    assert!(!seq.errored);
    assert!(!seq.json_guard.finished);
    assert_eq!(seq.gen_tokens.len(), 4); // 1 reasoning + 3 counted close tokens
    seq.json_guard = FastJsonGuard::new(false);

    let row = LogitRow {
        ids: &[ANSWER as i32],
        vals: &[1.0],
        row_lse: 1.0,
        emitted_logit: None,
    };
    assert!(!emit_seq_token_isolated(
        &mut seq,
        &tok,
        ANSWER,
        EOT + 100,
        EOT,
        EOM,
        Some(row),
        false,
    ));
    assert_eq!(seq.logprobs.len(), 1);
}

#[test]
fn ignore_eos_still_emits_forced_close() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(Vec::new(), 1);
    seq.prefill_done = true;
    seq.logprobs_top_n = None;
    seq.ignore_eos = true;
    seq.max_tokens = 100;
    seq.reasoning_limit = 1;
    seq.reasoning_close_tokens = close;
    seq.gen_tokens.push(THINK);
    let mut forced = Vec::new();
    for _ in 0..4 {
        let id = seq.take_forced_reasoning_token().unwrap();
        forced.push(id);
        assert!(!emit_for(&mut seq, &tok, id, true));
    }
    assert_eq!(forced, vec![EOM, START, HEADER_TEXT, MESSAGE]);
    assert!(!seq.stopped_by_emit);
    assert!(seq.reasoning_budget_finished);
}

#[test]
fn started_outside_thinking_and_mid_stream_switch_never_force() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    for (started, switched) in [(false, false), (true, true), (false, true)] {
        let (mut seq, _rx) = test_seq(Vec::new(), 1);
        seq.prefill_done = true;
        seq.logprobs_top_n = None;
        seq.max_tokens = 64;
        seq.started_in_thinking = started;
        seq.seen_thinking_switch = switched;
        seq.reasoning_limit = 2;
        seq.reasoning_close_tokens = close.clone();
        seq.gen_tokens = vec![THINK; 2];
        assert!(!seq.reasoning_force_active());
        assert_eq!(seq.take_forced_reasoning_token(), None);
        assert!(!emit_for(&mut seq, &tok, ANSWER, false));
        assert_eq!(seq.take_forced_reasoning_token(), None);
        assert!(!seq.reasoning_budget_finished);
    }
}

#[test]
fn concurrent_sequences_have_isolated_forced_state() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let (mut a, _rxa) = test_seq(Vec::new(), 1);
    let (mut b, _rxb) = test_seq(Vec::new(), 1);
    for (seq, limit, tail) in [(&mut a, 2usize, vec![EOM, START, MESSAGE]), (&mut b, 5, close)] {
        seq.prefill_done = true;
        seq.logprobs_top_n = None;
        seq.max_tokens = 64;
        seq.started_in_thinking = true;
        seq.reasoning_limit = limit;
        seq.reasoning_close_tokens = tail;
        seq.gen_tokens = vec![THINK; 2];
    }
    // A reaches its budget first; B must remain untouched.
    let a0 = a.take_forced_reasoning_token().unwrap();
    assert_eq!(a0, EOM);
    assert!(!emit_for(&mut a, &tok, a0, true));
    assert_eq!(b.take_forced_reasoning_token(), None);
    assert_eq!(b.reasoning_force_idx, None);
    assert!(!b.reasoning_budget_finished);
    // B reaches its own budget later; its state was not touched by A.
    b.gen_tokens.resize(5, THINK);
    let b0 = b.take_forced_reasoning_token().unwrap();
    assert_eq!(b0, EOM);
    assert!(!emit_for(&mut b, &tok, b0, true));
    let a1 = a.take_forced_reasoning_token().unwrap();
    assert_eq!(a1, START);
    assert!(!emit_for(&mut a, &tok, a1, true));
    let b1 = b.take_forced_reasoning_token().unwrap();
    assert_eq!(b1, START);
    assert!(!emit_for(&mut b, &tok, b1, true));
    assert_ne!(a.reasoning_close_tokens, b.reasoning_close_tokens);
    assert_eq!(a.reasoning_force_idx, Some(2));
    assert_eq!(b.reasoning_force_idx, Some(2));
    let a2 = a.take_forced_reasoning_token().unwrap();
    assert_eq!(a2, MESSAGE);
    assert!(!emit_for(&mut a, &tok, a2, true));
    assert!(a.reasoning_budget_finished);
    assert_eq!(a.take_forced_reasoning_token(), None);
    for id in [HEADER_TEXT, MESSAGE] {
        assert_eq!(b.take_forced_reasoning_token(), Some(id));
        assert!(!emit_for(&mut b, &tok, id, true));
    }
    assert!(b.reasoning_budget_finished);
    assert_eq!(a.gen_tokens.len(), 4);
    assert_eq!(b.gen_tokens.len(), 8);
}

#[test]
fn partition_spec_plain_routes_only_forced_sequence_to_plain() {
    let (_tok, _ctrl, close) = reserve_tokenizer();
    let (mut peer, _rx0) = test_seq(vec![1; 16], 10);
    let (mut forced, _rx1) = test_seq(vec![1; 16], 10);
    let (mut prefilling, _rx2) = test_seq(vec![1; 16], 10);
    for seq in [&mut peer, &mut forced, &mut prefilling] {
        seq.logprobs_top_n = None;
        seq.max_tokens = 1000;
        seq.dflash_slot = Some(0);
        seq.df_taps_seeded = 1;
    }
    peer.prefill_done = true;
    peer.started_in_thinking = true;
    peer.reasoning_limit = 1000;
    peer.reasoning_close_tokens = close.clone();
    peer.gen_tokens = vec![THINK; 5];
    forced.prefill_done = true;
    forced.started_in_thinking = true;
    forced.reasoning_limit = 5;
    forced.reasoning_close_tokens = close.clone();
    forced.gen_tokens = vec![THINK; 5];
    prefilling.prefill_done = false;
    prefilling.reasoning_limit = 5;
    prefilling.reasoning_close_tokens = close;
    prefilling.gen_tokens = vec![THINK; 5];

    let mut seqs = vec![peer, forced, prefilling];
    let (spec, plain) = super::spec_batch::partition_spec_plain(&seqs, 1000);
    assert_eq!(spec, vec![0], "peer must keep speculating");
    assert_eq!(plain, vec![1], "only the forced sequence goes plain");
    assert!(!seqs[0].reasoning_force_active());
    assert!(seqs[1].reasoning_force_active());
    assert!(!seqs[1].reasoning_budget_finished && seqs[1].reasoning_force_idx.is_none());

    // Natural mid-stream switch ends forcing and returns the sequence to spec.
    seqs[1].seen_thinking_switch = true;
    let (spec, plain) = super::spec_batch::partition_spec_plain(&seqs, 1000);
    assert_eq!(spec, vec![0, 1]);
    assert!(plain.is_empty());

    // An in-progress forced header always stays on plain decode.
    seqs[0].reasoning_force_idx = Some(0);
    let (spec, plain) = super::spec_batch::partition_spec_plain(&seqs, 1000);
    assert_eq!(spec, vec![1]);
    assert_eq!(plain, vec![0]);
}

#[test]
fn auto_reserve_threshold_keeps_spec_path_for_short_caps() {
    let (tok, ctrl, _close) = reserve_tokenizer();
    for cap in [8usize, 32, 64, 91, 128, 256, 512, 1024] {
        let plan = plan_reasoning_budget(&tok, ctrl, cap, ReservePolicy::Auto).unwrap();
        let (mut seq, _rx) = test_seq(vec![1; 16], 10);
        seq.logprobs_top_n = None;
        seq.max_tokens = cap;
        seq.prefill_done = true;
        seq.dflash_slot = Some(0);
        seq.df_taps_seeded = 1;
        seq.started_in_thinking = true;
        seq.reasoning_limit = plan.reasoning_limit;
        seq.reasoning_close_tokens = plan.close_tokens.clone();
        if cap < crate::answer_reserve::AUTO_RESERVE_MIN_CAP {
            assert!(!plan.is_enabled(), "cap {cap} auto must be disabled");
            assert!(!seq.reasoning_force_active(), "cap {cap} token 0");
            let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
            assert_eq!(spec, vec![0], "cap {cap} must use normal spec path");
            assert!(plain.is_empty());
            seq.gen_tokens.resize(cap - 1, THINK);
            assert!(!seq.reasoning_force_active(), "cap {cap} disabled reserve never forces plain");
        } else {
            assert!(plan.is_enabled(), "cap {cap} auto must be enabled");
            assert_eq!(
                plan.reasoning_limit + plan.counted_close_tokens + plan.reserve_tokens,
                cap
            );
            assert!(!seq.reasoning_force_active(), "cap {cap} token 0");
            let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
            assert_eq!(spec, vec![0], "cap {cap} token 0 must stay on spec path");
            assert!(plain.is_empty());
            // `rem == SPEC_MAX_BURST` still speculates (node budget
            // clamped to `rem`); `rem == 1` goes plain M=1 (budget < 2),
            // as does `rem == 0`.
            seq.gen_tokens.resize(plan.reasoning_limit - SPEC_MAX_BURST, THINK);
            assert!(!seq.reasoning_force_active(), "cap {cap} rem={SPEC_MAX_BURST} still spec");
            let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
            assert_eq!(spec, vec![0], "cap {cap} rem={SPEC_MAX_BURST}");
            assert!(plain.is_empty());
            seq.gen_tokens.resize(plan.reasoning_limit - 1, THINK);
            assert!(!seq.reasoning_force_active(), "cap {cap} rem=1 plain via budget, not force");
            assert!(seq.spec_budget_too_small(), "cap {cap} rem=1");
            let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
            assert!(spec.is_empty(), "cap {cap} rem=1");
            assert_eq!(plain, vec![0], "cap {cap} rem=1");
            seq.gen_tokens.resize(plan.reasoning_limit, THINK);
            assert!(seq.reasoning_force_active(), "cap {cap} rem=0 is plain");
            let (spec, plain) = super::spec_batch::partition_spec_plain(std::slice::from_ref(&seq), 100_000);
            assert!(spec.is_empty());
            assert_eq!(plain, vec![0]);
        }
    }
}

#[test]
fn forced_close_then_immediate_eot_is_length_not_empty_stop() {
    let (tok, _ctrl, close) = reserve_tokenizer();
    let setup = |limit: usize, max_tokens: usize| {
        let (mut seq, rx) = test_seq(Vec::new(), 1);
        seq.prefill_done = true;
        seq.logprobs_top_n = None;
        seq.max_tokens = max_tokens;
        seq.started_in_thinking = true;
        seq.reasoning_limit = limit;
        seq.reasoning_close_tokens = close.clone();
        for _ in 0..limit {
            assert!(!emit_for(&mut seq, &tok, THINK, false));
        }
        for id in close.clone() {
            let forced = seq.take_forced_reasoning_token().expect("forced close token");
            assert_eq!(forced, id);
            assert!(!emit_for(&mut seq, &tok, id, true));
        }
        assert!(seq.reasoning_budget_finished);
        (seq, rx)
    };

    // Live cap-256 auto shape: 123 reasoning + 5 counted close tokens, then
    // model emits EOT with zero answer tokens -> completion=128 empty answer.
    let (mut seq, _rx) = setup(123, 256);
    assert_eq!(seq.gen_tokens.len(), 123 + 3); // reserve_tokenizer close has 3 counted tokens
    assert!(emit_for(&mut seq, &tok, EOT, false), "EOT stops the sequence");
    assert!(seq.stopped_by_emit);
    assert_eq!(seq.forced_answer_tokens, 0);
    assert!(seq.forced_close_without_answer());
    assert_eq!(
        super::state::reap_finish_reason(false, false, false, seq.forced_close_without_answer()),
        "length",
        "empty answer after forced close must be length, not silent stop"
    );
    assert_eq!(super::state::reap_finish_reason(true, false, false, true), "error");
    assert_eq!(super::state::reap_finish_reason(false, true, false, true), "length");
    assert_eq!(super::state::reap_finish_reason(false, false, true, true), "cancelled");

    // One sampled answer token after the header clears the empty-answer state.
    let (mut seq, _rx) = setup(123, 256);
    assert!(!emit_for(&mut seq, &tok, ANSWER, false));
    assert_eq!(seq.forced_answer_tokens, 1);
    assert!(!seq.forced_close_without_answer());
    assert!(emit_for(&mut seq, &tok, EOT, false));
    assert_eq!(
        super::state::reap_finish_reason(false, false, false, seq.forced_close_without_answer()),
        "stop"
    );
}

#[test]
fn auto_plan_and_fixed_plan_handle_boundaries() {
    let (tok, ctrl, _close) = reserve_tokenizer();
    for cap in 0..=300usize {
        let target = auto_answer_reserve(cap);
        let plan = plan_reasoning_budget(&tok, ctrl, cap, ReservePolicy::Auto);
        let min_needed = target.saturating_add(3).saturating_add(1);
        if cap >= crate::answer_reserve::AUTO_RESERVE_MIN_CAP && cap >= min_needed && target > 0 {
            let plan = plan.unwrap();
            assert!(plan.is_enabled());
            assert_eq!(plan.reserve_tokens, target);
            assert_eq!(plan.reasoning_limit + 3 + target, cap);
        } else {
            let plan = plan.unwrap();
            assert!(!plan.is_enabled());
            assert_eq!(plan.reasoning_limit, 0);
        }
    }
    // Fixed exact count is never silently capped by cap/3 or cap/2.
    let plan = plan_reasoning_budget(&tok, ctrl, 8192, ReservePolicy::Fixed(4096)).unwrap();
    assert_eq!(plan.reasoning_limit, 8192 - 4096 - 3);
    assert_eq!(plan.reserve_tokens, 4096);
    // Fixed too large is a clean request error, not a silent disable.
    let err = plan_reasoning_budget(&tok, ctrl, 100, ReservePolicy::Fixed(97)).unwrap_err();
    assert!(err.to_string().contains("thinking_answer_reserve 97"));
    // Fixed 0 disables regardless of cap.
    let disabled = plan_reasoning_budget(&tok, ctrl, 8192, ReservePolicy::Fixed(0)).unwrap();
    assert!(!disabled.is_enabled());
}

#[test]
fn single_spec_budget_too_small_at_rem1_or_last_max_token() {
    // The gate `step_single_spec` uses before any draft: budget < 2
    // (reasoning `rem == 1`, last `max_tokens` token, or both caps
    // binding) must never reach `draft_block_with_beg` (B=1 block_len=1).
    let (_tok, _ctrl, close) = reserve_tokenizer();
    let (mut seq, _rx) = test_seq(vec![1; 16], 10);
    seq.prefill_done = true;
    seq.max_tokens = 10_000;
    seq.started_in_thinking = true;
    seq.reasoning_limit = 1_000;
    seq.reasoning_close_tokens = close;

    seq.gen_tokens.resize(999, THINK); // reasoning rem == 1, max_tokens ample
    assert_eq!(seq.reasoning_remaining(), Some(1));
    assert_eq!(seq.remaining_output_budget(), 1);
    assert!(seq.spec_budget_too_small());

    seq.gen_tokens.resize(998, THINK); // reasoning rem == 2: draftable again
    assert_eq!(seq.reasoning_remaining(), Some(2));
    assert_eq!(seq.remaining_output_budget(), 2);
    assert!(!seq.spec_budget_too_small());

    seq.gen_tokens.resize(1_000, THINK); // reasoning rem == 0
    assert_eq!(seq.remaining_output_budget(), 0);
    assert!(seq.spec_budget_too_small());

    // No reasoning reserve: the remaining `max_tokens` alone decides.
    let (mut plain_seq, _rx) = test_seq(vec![1; 16], 10);
    plain_seq.max_tokens = 10;
    plain_seq.gen_tokens.resize(9, THINK); // one max_tokens token left
    assert_eq!(plain_seq.reasoning_remaining(), None);
    assert_eq!(plain_seq.remaining_output_budget(), 1);
    assert!(plain_seq.spec_budget_too_small());
    plain_seq.gen_tokens.resize(8, THINK); // two left: draftable
    assert_eq!(plain_seq.remaining_output_budget(), 2);
    assert!(!plain_seq.spec_budget_too_small());
    plain_seq.gen_tokens.resize(10, THINK); // exhausted
    assert_eq!(plain_seq.remaining_output_budget(), 0);
    assert!(plain_seq.spec_budget_too_small());

    // The tighter of the two caps wins.
    seq.gen_tokens.resize(990, THINK); // reasoning rem == 10
    seq.max_tokens = 991; // one max_tokens token left
    assert_eq!(seq.remaining_output_budget(), 1);
    assert!(seq.spec_budget_too_small());
}

#[test]
fn mixed_batched_wave_routes_rem1_plain_and_peers_spec() {
    let (_tok, _ctrl, close) = reserve_tokenizer();
    let mut peer = test_seq(vec![1; 16], 10).0;
    let mut rem1 = test_seq(vec![1; 16], 10).0;
    let mut rem2 = test_seq(vec![1; 16], 10).0;
    let mut last_max = test_seq(vec![1; 16], 10).0;
    for seq in [&mut peer, &mut rem1, &mut rem2, &mut last_max] {
        seq.prefill_done = true;
        seq.logprobs_top_n = None;
        seq.max_tokens = 10_000;
        seq.dflash_slot = Some(0);
        seq.df_taps_seeded = 1;
    }
    peer.started_in_thinking = true;
    peer.reasoning_limit = 1_000;
    peer.reasoning_close_tokens = close.clone();
    peer.gen_tokens = vec![THINK; 5]; // reasoning rem == 995
    rem1.started_in_thinking = true;
    rem1.reasoning_limit = 1_000;
    rem1.reasoning_close_tokens = close.clone();
    rem1.gen_tokens = vec![THINK; 999]; // reasoning rem == 1
    rem2.started_in_thinking = true;
    rem2.reasoning_limit = 1_000;
    rem2.reasoning_close_tokens = close;
    rem2.gen_tokens = vec![THINK; 998]; // reasoning rem == 2
    // last_max: no reasoning reserve, one max_tokens token left.
    last_max.reasoning_limit = 0;
    last_max.reasoning_close_tokens = Vec::new();
    last_max.max_tokens = 10;
    last_max.gen_tokens = vec![THINK; 9];

    assert_eq!(peer.remaining_output_budget(), 995);
    assert_eq!(rem1.remaining_output_budget(), 1);
    assert_eq!(rem2.remaining_output_budget(), 2);
    assert_eq!(last_max.remaining_output_budget(), 1);
    assert!(rem1.spec_budget_too_small() && last_max.spec_budget_too_small());
    assert!(!peer.spec_budget_too_small() && !rem2.spec_budget_too_small());

    let seqs = vec![peer, rem1, rem2, last_max];
    let (spec, plain) = super::spec_batch::partition_spec_plain(&seqs, 100_000);
    assert_eq!(spec, vec![0, 2], "budget >= 2 peers keep speculating");
    assert_eq!(plain, vec![1, 3], "rem == 1 sequences route to plain M=1");
}
