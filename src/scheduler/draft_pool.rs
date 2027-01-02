//! Fair value-aware dynamic draft-slot pool: reclaim, age, and fairly
//! re-grant DFlash slots every scheduler loop iteration. Single concern:
//! slot ownership only — no GPU work, no admission, no decode stepping.

use super::state::ActiveSeq;
use std::cmp::Ordering;

const WAIT_AGE_PER_STEP: f64 = 0.02;
const WAIT_AGE_CAP: f64 = 3.0;
/// Performance eviction (`skip_remaining > 0`) needs this tenure (hysteresis).
const PERF_TENURE_MIN: usize = 8;
/// Low-EMA eviction (`df_ema < 1.5`) needs this longer tenure.
const EMA_TENURE_MIN: usize = 16;
/// Aging rotation only considers slotted decoders with this tenure.
const AGING_TENURE_MIN: usize = 24;
const LOW_EMA: f64 = 1.5;

#[inline]
fn is_eligible_decoder(seq: &ActiveSeq) -> bool {
    seq.prefill_done
}

#[inline]
fn is_unslotted_eligible(seq: &ActiveSeq) -> bool {
    is_eligible_decoder(seq) && seq.dflash_slot.is_none()
}

#[inline]
fn score(seq: &ActiveSeq) -> f64 {
    seq.df_ema + (WAIT_AGE_PER_STEP * seq.df_wait_steps as f64).min(WAIT_AGE_CAP)
}

fn reclaim(seq: &mut ActiveSeq, free_df: &mut Vec<usize>) {
    if let Some(slot) = seq.dflash_slot.take() {
        if !free_df.contains(&slot) {
            free_df.push(slot);
        }
    }
    seq.df_ring_start = seq.pos;
    seq.df_taps_seeded = 0;
    seq.df_ring_seeded = 0;
    seq.reset_hidraft_slot_state();
    seq.df_tenure_steps = 0;
}

fn grant(seq: &mut ActiveSeq, slot: usize) {
    seq.dflash_slot = Some(slot);
    seq.df_ring_start = seq.pos;
    seq.df_taps_seeded = 0;
    seq.df_ring_seeded = 0;
    seq.reset_hidraft_slot_state();
    seq.df_wait_steps = 0;
    seq.df_tenure_steps = 0;
}

fn slotted_count(active: &[ActiveSeq]) -> usize {
    active.iter().filter(|s| s.dflash_slot.is_some()).count()
}

/// Increment fairness counters once per decode step: unslotted eligible
/// decoders age (`df_wait_steps`), slotted sequences accrue tenure.
/// Call exactly once per step (separately from the idempotent rebalance,
/// which is invoked after both admission and reap).
pub(super) fn age_draft_fairness(active: &mut [ActiveSeq]) {
    for seq in active.iter_mut() {
        if seq.dflash_slot.is_some() {
            seq.df_tenure_steps += 1;
        } else if is_eligible_decoder(seq) {
            seq.df_wait_steps += 1;
        }
    }
}

pub(super) fn rebalance_draft_slots(
    active: &mut [ActiveSeq],
    free_df: &mut Vec<usize>,
    max_df_slots: usize,
) {
    if max_df_slots == 0 || active.is_empty() {
        return;
    }
    // (a) Prefilling sequences yield to any unslotted eligible decoder.
    if active.iter().any(is_unslotted_eligible) {
        for seq in active.iter_mut() {
            if !seq.prefill_done && seq.dflash_slot.is_some() {
                reclaim(seq, free_df);
            }
        }
    }
    // (b) Low-acceptance decoders, gated by tenure hysteresis.
    // Evicted decoders must not win the Phase 1 grant back in this call.
    let mut evicted_decoder: Vec<usize> = Vec::new();
    if active.iter().any(is_unslotted_eligible) {
        for (i, seq) in active.iter_mut().enumerate() {
            let low = is_eligible_decoder(seq)
                && seq.dflash_slot.is_some()
                && ((seq.df_tenure_steps >= PERF_TENURE_MIN && seq.gov.skip_remaining > 0)
                    || (seq.df_tenure_steps >= EMA_TENURE_MIN && seq.df_ema < LOW_EMA));
            if low {
                reclaim(seq, free_df);
                evicted_decoder.push(i);
            }
        }
    }
    // (c) Single aging rotation: only when no free slot exists, so the
    // grant phase below cannot already serve the waiter. A strictly
    // higher-scoring waiter displaces the lowest-scoring aged holder.
    if free_df.is_empty() {
        let mut best: Option<usize> = None;
        for (i, seq) in active.iter().enumerate() {
            if is_unslotted_eligible(seq)
                && best.is_none_or(|b| score(seq) > score(&active[b]))
            {
                best = Some(i);
            }
        }
        let mut victim: Option<usize> = None;
        for (i, seq) in active.iter().enumerate() {
            if is_eligible_decoder(seq)
                && seq.dflash_slot.is_some()
                && seq.df_tenure_steps >= AGING_TENURE_MIN
                && victim.is_none_or(|v| score(seq) < score(&active[v]))
            {
                victim = Some(i);
            }
        }
        if let (Some(b), Some(v)) = (best, victim) {
            if score(&active[b]) > score(&active[v]) {
                reclaim(&mut active[v], free_df);
                evicted_decoder.push(v);
            }
        }
    }
    // Two-phase fair grant.
    if !free_df.is_empty() {
        let mut cand: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(i, s)| is_unslotted_eligible(s) && !evicted_decoder.contains(i))
            .map(|(i, _)| i)
            .collect();
        cand.sort_by(|&a, &b| {
            score(&active[b])
                .partial_cmp(&score(&active[a]))
                .unwrap_or(Ordering::Equal)
                .then(a.cmp(&b))
        });
        for idx in cand {
            if free_df.is_empty() || slotted_count(active) >= max_df_slots {
                break;
            }
            if let Some(slot) = free_df.pop() {
                grant(&mut active[idx], slot);
            }
        }
    }
    if !free_df.is_empty() {
        let mut cand: Vec<usize> = active
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.prefill_done && s.dflash_slot.is_none())
            .map(|(i, _)| i)
            .collect();
        cand.sort_by_key(|&i| (active[i].prompt_len.saturating_sub(active[i].pos), i));
        for idx in cand {
            if free_df.is_empty() || slotted_count(active) >= max_df_slots {
                break;
            }
            if let Some(slot) = free_df.pop() {
                grant(&mut active[idx], slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::FastJsonGuard;
    use crate::planner::HybridDraftPlanner;
    use crate::spec::{SampleParams, SpecGovernor};
    use std::time::Instant;
    use tokio::sync::mpsc;

    fn seq(
        id: u64,
        prefill_done: bool,
        json: bool,
        slot: Option<usize>,
        pos: usize,
        prompt_len: usize,
    ) -> ActiveSeq {
        let (tx, _rx) = mpsc::unbounded_channel();
        ActiveSeq {
            req_id: id,
            swa_slot: 0,
            dflash_slot: slot,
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
            prompt_tokens: vec![1; prompt_len],
            vis_images: Vec::new(),
            prompt_len,
            cached_len: 0,
            pos,
            first_eot_aligned: None,
            last_eot_aligned: None,
            prefill_done,
            anchor: 0,
            gen_tokens: Vec::new(),
            decode_steps: 0,
            logprobs_top_n: None,
            logprobs: Vec::new(),
            history: Vec::new(),
            gen_text: String::new(),
            emitted_text_len: 0,
            utf8_pending: Vec::new(),
            max_tokens: 1024,
            params: SampleParams { temperature: 0.0, top_p: 1.0, top_k: 64, min_p: 0.0, seed: 1 },
            stop_strings: Vec::new(),
            json_guard: FastJsonGuard::new(json),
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
            prefix_hash_1k: None, restore_tier: "none", restore_initial_structural_tokens: 0,
            restore_effective_tokens: 0, restore_retries: 0, restore_reason: "none", restore_missing_page_idx: None,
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
            started_in_thinking: false,
            reasoning_limit: 0,
            reasoning_close_tokens: Vec::new(),
            reasoning_force_idx: None,
            reasoning_budget_finished: false,
            forced_answer_tokens: 0,
            stop_floor: None,
            stopped_by_emit: false,
            errored: false,
            first_emitted: false,
        }
    }

    #[test]
    fn prefilling_slots_reclaimed_for_unslotted_decoder() {
        // Single slot: the prefilling holder yields it to the decoder.
        let mut active = vec![
            seq(1, false, false, Some(0), 10, 100),
            seq(2, true, false, None, 30, 40),
        ];
        active[0].df_taps_seeded = 7;
        active[0].df_ring_seeded = 7;
        active[0].hidraft_staged_len = 99;
        active[0].df_tenure_steps = 9;
        active[0].df_ring_start = 999;
        let mut free: Vec<usize> = Vec::new();
        rebalance_draft_slots(&mut active, &mut free, 1);
        assert_eq!(active[0].dflash_slot, None);
        assert_eq!(active[0].df_taps_seeded, 0);
        assert_eq!(active[0].df_ring_seeded, 0);
        assert_eq!(active[0].hidraft_staged_len, 0);
        assert_eq!(active[0].df_ring_start, 10);
        assert_eq!(active[0].df_tenure_steps, 0);
        assert!(active[1].dflash_slot.is_some());
        assert_eq!(active[1].df_ring_start, 30);
        assert_eq!(active[1].df_taps_seeded, 0);
        assert!(free.is_empty());

        // Two slots, both held: a JSON-mode decoder keeps its slot, the
        // prefilling seq yields to the unslotted decoder.
        let mut active = vec![
            seq(1, false, false, Some(0), 10, 100),
            seq(2, true, true, Some(1), 20, 50),
            seq(3, true, false, None, 30, 40),
        ];
        active[1].df_taps_seeded = 5;
        let mut free: Vec<usize> = Vec::new();
        rebalance_draft_slots(&mut active, &mut free, 2);
        assert_eq!(active[1].dflash_slot, Some(1));
        assert_eq!(active[1].df_taps_seeded, 5);
        assert_eq!(active[2].dflash_slot, Some(0));
        assert_eq!(active[0].dflash_slot, None);
        assert!(free.is_empty());

        // A JSON-mode decoder without a slot gets a free one.
        let mut json_only = vec![seq(1, true, true, None, 5, 30)];
        let mut free2: Vec<usize> = vec![3];
        rebalance_draft_slots(&mut json_only, &mut free2, 4);
        assert_eq!(json_only[0].dflash_slot, Some(3));
        assert!(free2.is_empty());
    }

    #[test]
    fn aging_rotates_between_early_and_late_arrivals() {
        let mut active = vec![
            seq(1, true, false, Some(0), 50, 40),
            seq(2, true, false, None, 10, 30),
        ];
        active[0].df_ema = 1.0;
        active[0].df_tenure_steps = 24;
        active[1].df_ema = 2.5;
        active[1].df_wait_steps = 100; // aged score 5.5 > 1.0
        let mut free: Vec<usize> = Vec::new();
        rebalance_draft_slots(&mut active, &mut free, 1);
        assert_eq!(active[0].dflash_slot, None);
        assert_eq!(active[1].dflash_slot, Some(0));

        // Rotate back: the former holder ages out, the waiter reclaims.
        active[1].df_tenure_steps = 24;
        active[1].df_ema = 1.0;
        active[0].df_ema = 2.5;
        active[0].df_wait_steps = 100;
        rebalance_draft_slots(&mut active, &mut free, 1);
        assert_eq!(active[1].dflash_slot, None);
        assert_eq!(active[0].dflash_slot, Some(0));

        // No rotation before the tenure threshold (neither side sticks).
        let mut young = vec![
            seq(1, true, false, Some(0), 50, 40),
            seq(2, true, false, None, 10, 30),
        ];
        young[0].df_tenure_steps = 23; // df_ema stays healthy (2.5): no (b) eviction either
        young[1].df_wait_steps = 100;
        let mut free3: Vec<usize> = Vec::new();
        rebalance_draft_slots(&mut young, &mut free3, 1);
        assert_eq!(young[0].dflash_slot, Some(0));
        assert_eq!(young[1].dflash_slot, None);
    }

    #[test]
    fn hysteresis_prevents_thrashing_before_tenure_threshold() {
        // tenure 4: neither skip nor low EMA evicts.
        let mut a = vec![
            seq(1, true, false, Some(0), 10, 30),
            seq(2, true, false, None, 5, 20),
        ];
        a[0].df_tenure_steps = 4;
        a[0].df_ema = 0.5;
        a[0].gov.skip_remaining = 5;
        let mut free = Vec::new();
        rebalance_draft_slots(&mut a, &mut free, 1);
        assert_eq!(a[0].dflash_slot, Some(0));

        // tenure 8: skip_remaining evicts, but low EMA alone does not.
        let mut b = vec![
            seq(1, true, false, Some(0), 10, 30),
            seq(2, true, false, None, 5, 20),
        ];
        b[0].df_tenure_steps = 8;
        b[0].df_ema = 0.5;
        let mut free = Vec::new();
        rebalance_draft_slots(&mut b, &mut free, 1);
        assert_eq!(b[0].dflash_slot, Some(0));

        let mut c = vec![
            seq(1, true, false, Some(0), 10, 30),
            seq(2, true, false, None, 5, 20),
        ];
        c[0].df_tenure_steps = 8;
        c[0].gov.skip_remaining = 3;
        let mut free = Vec::new();
        rebalance_draft_slots(&mut c, &mut free, 1);
        assert_eq!(c[0].dflash_slot, None);
        assert!(c[1].dflash_slot.is_some());

        // tenure 16: low EMA alone evicts.
        let mut d = vec![
            seq(1, true, false, Some(0), 10, 30),
            seq(2, true, false, None, 5, 20),
        ];
        d[0].df_tenure_steps = 16;
        d[0].df_ema = 1.4;
        let mut free = Vec::new();
        rebalance_draft_slots(&mut d, &mut free, 1);
        assert_eq!(d[0].dflash_slot, None);
        assert!(d[1].dflash_slot.is_some());
    }

    #[test]
    fn aging_counts_wait_and_tenure_once() {
        let mut active = vec![
            seq(1, true, false, None, 10, 30),
            seq(2, true, false, Some(0), 10, 30),
            seq(3, false, false, None, 5, 30),
            seq(4, true, true, None, 5, 30),
        ];
        age_draft_fairness(&mut active);
        assert_eq!(active[0].df_wait_steps, 1);
        assert_eq!(active[1].df_tenure_steps, 1);
        assert_eq!(active[2].df_wait_steps, 0);
        assert_eq!(active[3].df_wait_steps, 1);
    }
}
