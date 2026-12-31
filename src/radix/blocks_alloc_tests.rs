//! Parity tests for the single-pass `should_defer_for_inflight`.
//!
//! The reference below re-hashes from token 0 per checkpoint (the
//! old O(P) per checkpoint behaviour); the production check must
//! agree with it on sorted, unsorted, partial and duplicate
//! checkpoints without that re-walk.

use super::*;
use crate::engine::KV_GLOBAL_PAGE;

fn chain_hash(tokens: &[u32], len: usize) -> u64 {
    // Checkpoints beyond the prompt are filtered by both the
    // production check and `naive_defer`; hash only what exists so
    // the fixture can carry an out-of-range checkpoint hash.
    let len = len.min(tokens.len());
    let mut cur = 0u64;
    let mut off = 0usize;
    while off + KV_GLOBAL_PAGE <= len {
        cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
        off += KV_GLOBAL_PAGE;
    }
    if off < len {
        cur = hash_span(cur, &tokens[off..len]);
    }
    cur
}

fn naive_defer(tokens: &[u32], have_matched: usize, in_flight: &[super::super::InFlightPrefix]) -> bool {
    if tokens.len() <= have_matched + 64 {
        return false;
    }
    in_flight.iter().any(|inf| {
        inf.prefix_hashes
            .iter()
            .any(|&(len, h)| len > have_matched + 64 && len <= tokens.len() && chain_hash(tokens, len) == h)
    })
}

fn mgr_with(tokens: &[u32], lens: &[usize]) -> RadixKvManager {
    let mut rkv = RadixKvManager::new(64);
    rkv.in_flight.push(super::super::InFlightPrefix {
        req_id: 1,
        prefix_hashes: lens.iter().map(|&len| (len, chain_hash(tokens, len))).collect(),
    });
    rkv
}

#[test]
fn defer_parity_sorted_unsorted_and_partial_checkpoints() {
    let tokens: Vec<u32> = (1..=4096u32).collect();
    let lens = [4096usize, 1024, 1536, 2048, 3072, 1024, 128];
    let rkv = mgr_with(&tokens, &lens);
    for have in [0usize, 64, 960, 1024, 1472, 2000, 4032, 4096] {
        assert_eq!(
            rkv.should_defer_for_inflight(&tokens, have),
            naive_defer(&tokens, have, &rkv.in_flight),
            "have_matched={have}"
        );
    }
    // Threshold semantics, isolated to a single 1024 checkpoint: at
    // exactly have+64 it does not defer; one token earlier it does.
    let only_1024 = mgr_with(&tokens, &[1024]);
    assert!(!only_1024.should_defer_for_inflight(&tokens, 960));
    assert!(only_1024.should_defer_for_inflight(&tokens, 959));
}

#[test]
fn defer_parity_mismatch_and_out_of_range_checkpoints() {
    let mut tokens: Vec<u32> = (1..=2048u32).collect();
    let rkv = mgr_with(&tokens, &[1024, 1536, 2048]);
    assert!(rkv.should_defer_for_inflight(&tokens, 0));
    tokens[1000] ^= 0xFFFF; // corrupt the first chunk: 1024/1536/2048 all diverge
    assert!(!rkv.should_defer_for_inflight(&tokens, 0));
    // Checkpoint beyond the prompt never defers.
    let rkv2 = mgr_with(&tokens, &[4096]);
    assert!(!rkv2.should_defer_for_inflight(&tokens, 0));
    // Empty in-flight set never defers.
    let empty = RadixKvManager::new(4);
    assert!(!empty.should_defer_for_inflight(&tokens, 0));
}

#[test]
fn defer_partial_checkpoint_uses_pre_chunk_hash() {
    // 1000 is mid-chunk (7 full pages + 88 tokens); the next
    // checkpoint must still hash the full chunk, not the partial.
    let tokens: Vec<u32> = (7..=3000u32).collect();
    let rkv = mgr_with(&tokens, &[1000, 1024, 2048]);
    assert!(rkv.should_defer_for_inflight(&tokens, 0));
    assert_eq!(rkv.should_defer_for_inflight(&tokens, 0), naive_defer(&tokens, 0, &rkv.in_flight));
    // 936+64 == 1000 (not > threshold), but the 1024 checkpoint is past it.
    assert!(rkv.should_defer_for_inflight(&tokens, 936));
}
