//! Unit tests for `engine::graph` (split from `graph.rs` to stay under the
//! 1000-line hygiene cap).
use super::GlimmerEngine;
use crate::ffi::TokenMeta;

fn row(pos: i32, kv_pos: i32, kv_len: i32, page_off: i32, swa_slot: i32) -> TokenMeta {
    TokenMeta {
        pos,
        kv_pos,
        kv_len,
        page_off,
        swa_slot,
        tree_base_kv: -1,
        tree_mask: 0,
    }
}

/// Single-sequence causal prefix (the `lm_head_chunk` / prefill shape).
fn causal_chunk(start: i32, n: usize) -> Vec<TokenMeta> {
    (0..n as i32)
        .map(|i| row(start + i, start + i, start + i + 1, 0, 0))
        .collect()
}

#[test]
fn detect_causal_prefill_accepts_single_sequence_prefix() {
    assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(0, 72)), (true, 0, 0));
    // Continuation chunk away from position 0: stage_pos0 must be kv_pos.
    assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(100, 32)), (true, 0, 100));
}

#[test]
fn detect_causal_prefill_rejects_below_16_and_tree() {
    assert_eq!(GlimmerEngine::detect_causal_prefill(&causal_chunk(0, 15)), (false, 0, 0));
    let mut meta = causal_chunk(0, 32);
    meta[7].tree_base_kv = 0;
    assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
}

#[test]
fn detect_causal_prefill_rejects_decode_plain_shape_at_m72() {
    // `decode_plain`: one token per sequence, `pos == kv_pos == j`
    // (consecutive — the trap), `kv_len == kv_pos + 1`, but a distinct
    // `page_off` (flat page-table offset) and `swa_slot` per sequence.
    let meta: Vec<TokenMeta> = (0..72i32)
        .map(|j| row(j, j, j + 1, j, j))
        .collect();
    assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
}

#[test]
fn detect_causal_prefill_rejects_shared_slot_with_pos_gap() {
    // Shared page_off/swa_slot and consecutive kv_pos, but `pos` jumps:
    // not one contiguous chunk (RoPE positions would be wrong).
    let mut meta = causal_chunk(0, 32);
    meta[16].pos = 100;
    assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
}

#[test]
fn detect_causal_prefill_rejects_shared_slot_with_history_kv_len() {
    // Shared page_off/swa_slot and consecutive pos/kv_pos, but rows
    // attend history beyond the causal prefix (`kv_len != kv_pos + 1`).
    let mut meta = causal_chunk(0, 32);
    meta[16].kv_len = 100;
    assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
}

#[test]
fn detect_causal_prefill_rejects_kv_pos_gap() {
    let mut meta = causal_chunk(0, 32);
    meta[16].kv_pos = 17;
    meta[16].kv_len = 18;
    assert_eq!(GlimmerEngine::detect_causal_prefill(&meta), (false, 0, 0));
}

#[test]
fn cache_cap_shrinks_under_vram_pressure_and_recovers_with_hysteresis() {
    use super::{
        plan_cache_room, CACHE_CAP_GROW_HYSTERESIS_BYTES, DEFAULT_MAX_GRAPHS,
        GRAPH_MIN_FREE_BYTES,
    };
    const MIB: usize = 1024 * 1024;
    let min_free = GRAPH_MIN_FREE_BYTES;
    let grow_at = min_free + CACHE_CAP_GROW_HYSTERESIS_BYTES;

    // Plenty of VRAM at max cap: no shrink, no grow, no drop.
    let p = plan_cache_room(DEFAULT_MAX_GRAPHS, DEFAULT_MAX_GRAPHS, 10, 1024 * MIB, min_free);
    assert_eq!((p.cap, p.limited, p.grew, p.drop_to), (128, false, false, None));

    // Low VRAM shrinks to the max(live, floor) cap (floor 16 below 1500 MiB).
    let p = plan_cache_room(128, 128, 10, 400 * MIB, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (16, true, false));
    let p = plan_cache_room(128, 128, 40, 400 * MIB, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (40, true, false));

    // High-VRAM floor (>= 1500 MiB free) stays at 64, never pinching to 32.
    let p = plan_cache_room(128, 128, 10, 1708 * MIB, 2200 * MIB);
    assert_eq!((p.cap, p.limited, p.grew), (64, true, false));

    // Hysteresis band: free >= min_free but < grow_at keeps the shrunk cap.
    assert!(min_free < grow_at);
    let p = plan_cache_room(64, 128, 10, min_free, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (64, false, false));
    let p = plan_cache_room(64, 128, 10, grow_at - 1, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (64, false, false));

    // At/above grow_at the cap recovers in steps of max_cap/4 (32) up to max_cap.
    let p = plan_cache_room(64, 128, 10, grow_at, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (96, false, true));
    let p = plan_cache_room(96, 128, 10, grow_at, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (128, false, true));
    let p = plan_cache_room(128, 128, 10, grow_at, min_free);
    assert_eq!((p.cap, p.limited, p.grew), (128, false, false));

    // Full cache drops one at healthy VRAM, halves under the 512 MiB floor.
    let p = plan_cache_room(128, 128, 128, 1024 * MIB, min_free);
    assert_eq!(p.drop_to, Some(127));
    let p = plan_cache_room(16, 128, 16, 400 * MIB, min_free);
    assert_eq!(p.drop_to, Some(8));

    // DFlash draft cache uses the same policy with its 32-graph max.
    let p = plan_cache_room(32, 32, 4, 400 * MIB, min_free);
    assert_eq!((p.cap, p.limited), (16, true));
    let p = plan_cache_room(16, 32, 4, grow_at, min_free);
    assert_eq!((p.cap, p.grew), (24, true));
    let p = plan_cache_room(24, 32, 4, grow_at, min_free);
    assert_eq!((p.cap, p.grew), (32, true));
    let p = plan_cache_room(32, 32, 32, 1024 * MIB, min_free);
    assert_eq!(p.drop_to, Some(31));
    let p = plan_cache_room(32, 32, 32, 400 * MIB, min_free);
    assert_eq!(p.drop_to, Some(16));
}

#[test]
fn rtx3090_24gb_steady_state_headroom_does_not_thrash_at_32_graphs() {
    use super::{plan_cache_room, DEFAULT_MAX_GRAPHS, GRAPH_MIN_FREE_BYTES};
    const MIB: usize = 1024 * 1024;
    // Live RTX 3090 24 GB steady state: ~1.99 GiB free (2037 MiB), 8 slots
    // easily exceed 32 distinct (m, kv_bucket, taps, grp, lse) shapes.
    // With default min_free = GRAPH_MIN_FREE_BYTES (512 MiB) and
    // DEFAULT_MAX_GRAPHS = 128, 64+ live graphs must keep cap=128 with zero drops.
    for live in [16usize, 32, 48, 64, 96, 127] {
        let p = plan_cache_room(
            DEFAULT_MAX_GRAPHS,
            DEFAULT_MAX_GRAPHS,
            live,
            2037 * MIB,
            GRAPH_MIN_FREE_BYTES,
        );
        assert_eq!(p.cap, 128, "live={live} must not shrink cap");
        assert!(!p.limited, "live={live} must not be limited");
        assert_eq!(p.drop_to, None, "live={live} must not evict");
    }
    // Even if free dips to 1708 MiB, no shrink and no drop.
    let p = plan_cache_room(128, 128, 48, 1708 * MIB, GRAPH_MIN_FREE_BYTES);
    assert_eq!((p.cap, p.limited, p.drop_to), (128, false, None));
}

#[test]
fn adversarial_plan_cache_room_drop_decision_uses_min_free_bytes() {
    // The shrink/grow decisions honour `min_free_bytes`, but the
    // full-cache drop decision hardcodes GRAPH_MIN_FREE_BYTES (512 MiB)
    // at graph.rs:112. The two thresholds must agree: below the
    // caller-supplied min_free the cache should halve, above it should
    // only drop one slot. Both directions are broken today, so a
    // raised reservation (e.g. the old parked-vision min_free) would
    // neither halve nor single-drop as intended.
    const MIB: usize = 1024 * 1024;
    use super::plan_cache_room;
    // free (600 MiB) < min_free (2200 MiB): halve the full 16-graph cache.
    let p = plan_cache_room(16, 128, 16, 600 * MIB, 2200 * MIB);
    assert_eq!(p.drop_to, Some(8), "free below min_free must halve, got {p:?}");
    // free (150 MiB) >= min_free (100 MiB): only one drop, not a halving.
    let p = plan_cache_room(16, 128, 16, 150 * MIB, 100 * MIB);
    assert_eq!(p.drop_to, Some(15), "free at/above min_free must drop one, got {p:?}");
}
