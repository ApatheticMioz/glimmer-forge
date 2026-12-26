//! Single-GPU-Thread Continuous-Batching + Sarathi-Serve Mixed Prefill/Decode
//! + 16-Tok CoW Radix Prefix Cache + Exact ZE DFlash-2 (Single & Batched) Scheduler!

mod admission;
mod decode_plain;
mod draft_pool;
mod logprobs;
mod prefill;
mod prefill_pack;
mod spec_batch;
mod spec_kblk;
mod spec_single;
mod state;

pub(crate) use logprobs::TokenLogprob;
pub use state::{EngineSchedulerHandle, GenRequest, ServerMetrics, StreamEvent};

use admission::{admit_waiting, finish_seq, isolate_batched_decode_error, reap_finished, spawn_deferred_suffixes};
use draft_pool::{age_draft_fairness, rebalance_draft_slots};
use decode_plain::{prepare_plain_decode, step_batched_decode_plain};
use prefill::step_prefill_chunk;
use prefill_pack::step_packed_prefill;
use spec_batch::{decode_after_prefill_mixed, flush_all_hidraft_pending, step_batched_spec};
use spec_single::{step_single_spec, warmup_draft_graphs};
use state::{ActiveSeq, PendingRequest};
pub use crate::chat::MuseControlIds;
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use crate::vision::{EncodedImage, VisionEncoder};
use rustc_hash::FxHashMap;
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Resolve all Muse channel control IDs once from the tokenizer vocab,
/// falling back to the GGUF constants when a piece is absent.
pub fn resolve_muse_control_ids(tok: &Tokenizer) -> MuseControlIds {
    MuseControlIds::from_tokenizer(tok)
}

/// Plan a single-sequence prefill chunk interleaved with live decoders:
/// returns `(chunk_budget, n_dec_burst)` decode steps to run after the
/// chunk. While short decoders are streaming, a heavy prefill
/// (`prefill_rem > 4096`) is capped at 128 tokens (keeps M=128 inside the
/// Q4TC_QE persistent prefill + fa8_v2 attention, ~55 ms/chunk) when
/// `prefill_rem > 16384`, else 256, and the burst runs 4 decode steps
/// (2 with a single decoder) instead of 1 so short-worker TPOT stays
/// near the no-prefill baseline. Small prefills keep the mixed budget
/// and one decode step; with no decoders the full batch is prefetched
/// and no burst runs.
fn asymmetric_interleave_plan(
    any_decoding: bool,
    prefill_rem: usize,
    n_decoding: usize,
    mixed_batch_budget: usize,
    max_batch: usize,
) -> (usize, usize) {
    if !any_decoding {
        return (max_batch, 0);
    }
    if prefill_rem > 16384 {
        let burst = if n_decoding >= 2 { 4 } else { 2 };
        (mixed_batch_budget.min(128).min(max_batch), burst)
    } else if prefill_rem > 4096 {
        (mixed_batch_budget.min(256).min(max_batch), 1)
    } else {
        (mixed_batch_budget.min(max_batch), 1)
    }
}


pub fn spawn_scheduler(
    mut eng: GlimmerEngine,
    mut drafter: Option<DFlash2Drafter>,
    vision: Option<VisionEncoder>,
    mmproj_swap_path: Option<std::path::PathBuf>,
    draft_swap_cfg: Option<(std::path::PathBuf, usize)>,
    tok: Arc<Tokenizer>,
    model_name: String,
    mixed_batch_budget: usize,
) -> EngineSchedulerHandle {
    let (req_tx, mut req_rx) = mpsc::unbounded_channel::<GenRequest>();
    let metrics = Arc::new(ServerMetrics {
        requests_total: AtomicU64::new(0),
        active_seqs: AtomicU64::new(0),
        waiting_seqs: AtomicU64::new(0),
        prompt_tokens_total: AtomicU64::new(0),
        cached_tokens_total: AtomicU64::new(0),
        gen_tokens_total: AtomicU64::new(0),
        spec_steps_total: AtomicU64::new(0),
        spec_accepted_total: AtomicU64::new(0),
        max_ctx: eng.kv.max_global_pages * KV_GLOBAL_PAGE,
        max_slots: eng.kv.max_swa_slots,
        model_name,
    });
    let m_bg = metrics.clone();

    std::thread::Builder::new()
        .name("glimmer-gpu-sched".into())
        .spawn(move || {
            let mut rkv = RadixKvManager::new(eng.kv.max_global_pages);
            let mut waiting: VecDeque<PendingRequest> = VecDeque::new();
            let mut active: Vec<ActiveSeq> = Vec::new();
            let mut free_swa: Vec<usize> = (0..eng.kv.max_swa_slots).rev().collect();
            let max_df_slots = drafter.as_ref().map(|d| d.max_slots).unwrap_or(0);
            let mixed_batch_budget = mixed_batch_budget
                .min(eng.scratch.max_batch)
                .min(eng.scratch.taps_rows);
            let mut free_df: Vec<usize> = (0..max_df_slots).rev().collect();
            let mut vis_cache: FxHashMap<u64, Arc<EncodedImage>> = FxHashMap::default();

            let eos = eng.cfg().eos_token_id;
            let eot = eng.cfg().eot_token_id;
            // All Muse control IDs resolved once alongside the EOM lookup.
            let control_ids = resolve_muse_control_ids(&tok);
            let eom = control_ids.eom.unwrap_or(crate::chat::MUSE_FALLBACK_EOM_ID);
            let img_start_id = tok
                .piece_id("<|image_start|>")
                .expect("tokenizer missing required <|image_start|> special token");
            let img_end_id = tok
                .piece_id("<|image_end|>")
                .expect("tokenizer missing required <|image_end|> special token");


            if let Some(df) = drafter.as_ref() {
                warmup_draft_graphs(&mut eng, df, &mut rkv);
            }

            let draft_swap_ref = draft_swap_cfg.as_ref().map(|(p, n)| (p.as_path(), *n));

            loop {

                // 1+2. Drain newly arrived requests, admit waiting requests, and
                // promote free DFlash slots (see admission::admit_waiting).
                if admit_waiting(
                    &mut eng,
                    &mut drafter,
                    &mut rkv,
                    &mut waiting,
                    &mut active,
                    &mut free_swa,
                    &mut free_df,
                    &mut vis_cache,
                    &mut req_rx,
                    &tok,
                    vision.as_ref(),
                    mmproj_swap_path.as_deref(),
                    draft_swap_ref,
                    img_start_id,
                    img_end_id,
                    &m_bg,
                ) {
                    break;
                }
                // Deferred suffix spawns (active.len() > 32 at admission)
                // fire only once prefill_done, before the decode step.
                spawn_deferred_suffixes(&mut active, &tok);

                if active.is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    continue;
                }


                // 3. Step Execution:
                //    (A) Check if any sequence still needs prefill chunks (Sarathi-Serve chunked prefill!)
                //    (B) If ALL active sequences are decoding:
                //        - B == 1 with drafter -> Exact ZE DFlash-2 Tree (16) or SuffixDrafterV5 Burst (32)!
                //        - B in 2..=32 with drafter (n_spec >= 1 and n_spec*2 >= B or n_spec >= 4)
                //          -> Waved Batched ZE DFlash-2 Speculation (<=16 spec seqs, M <= 64 per wave)!
                //        - Else (incl. B > 32) -> Pure Continuous Batched Decode (up to M=128)!
                let any_decoding = active.iter().any(|s| s.prefill_done);
                let prefill_indices: Vec<usize> = active
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.prefill_done)
                    .map(|(i, _)| i)
                    .collect();

                if !prefill_indices.is_empty() {
                    // Pack concurrent text prompts (no vision, no HiDraft,
                    // prompt_len <= 4096) into ONE 16-aligned batched prefill
                    // whenever >= 2 are waiting, regardless of `any_decoding`.
                    // Longer / HiDraft prompts keep the exact per-sequence
                    // `step_prefill_chunk` path below.
                    let mut packable: Vec<usize> = prefill_indices
                        .iter()
                        .copied()
                        .filter(|&i| {
                            active[i].vis_images.is_empty()
                                && !active[i].hidraft_enabled
                                && active[i].prompt_len <= 4096
                        })
                        .collect();
                    // SRPF: shortest remaining prefill first.
                    packable.sort_unstable_by_key(|&i| active[i].prompt_len.saturating_sub(active[i].pos));

                    if packable.len() >= 2 {
                        let pack_budget = if !any_decoding || packable.len() >= 4 {
                            eng.scratch.max_batch.min(eng.scratch.taps_rows)
                        } else {
                            mixed_batch_budget.max(512).min(eng.scratch.max_batch).min(eng.scratch.taps_rows)
                        };
                        if let Err(e) = step_packed_prefill(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active,
                            &packable,
                            &tok,
                            eos,
                            eot,
                            eom,
                            pack_budget,
                        ) {
                            tracing::error!("packed prefill error: {}", e);
                            let mut rev = packable.clone();
                            rev.sort_unstable_by(|a, b| b.cmp(a));
                            for idx in rev {
                                if idx < active.len() {
                                    let _ = active[idx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                                    finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, idx, &mut free_swa, &mut free_df, "error", &m_bg);
                                }
                            }
                        }
                        if any_decoding {
                            decode_after_prefill_mixed(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                &mut free_swa,
                                &mut free_df,
                                &tok,
                                eos,
                                eot,
                                eom,
                                &m_bg,
                                max_df_slots,
                            );
                        }
                    } else {
                        // Shortest-Remaining-Prefill-First (SRPF): prevents short 4K/16K workers from starving behind 300K prefills!
                        let pidx = *prefill_indices
                            .iter()
                            .min_by_key(|&&i| active[i].prompt_len.saturating_sub(active[i].pos))
                            .unwrap();
                        let prefill_rem = active[pidx].prompt_len.saturating_sub(active[pidx].pos);
                        let n_decoding = active.iter().filter(|s| s.prefill_done).count();
                        let (chunk_budget, n_dec_burst) = asymmetric_interleave_plan(
                            any_decoding,
                            prefill_rem,
                            n_decoding,
                            mixed_batch_budget,
                            eng.scratch.max_batch,
                        );
                        if active[pidx].hidraft_enabled {
                            if let Err(e) = flush_all_hidraft_pending(&eng, drafter.as_ref(), &mut active, true) {
                                tracing::error!("flush hidraft pending error: {}", e);
                            }
                        }
                        if let Err(e) = step_prefill_chunk(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active[pidx],
                            chunk_budget,
                            &tok,
                            eos,
                            eot,
                            eom,
                        ) {
                            let _ = active[pidx].tx.send(StreamEvent::Error(format!("prefill error: {}", e)));
                            finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, pidx, &mut free_swa, &mut free_df, "error", &m_bg);
                        }
                        for _ in 0..n_dec_burst {
                            if !active.iter().any(|s| s.prefill_done) {
                                break;
                            }
                            decode_after_prefill_mixed(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                &mut free_swa,
                                &mut free_df,
                                &tok,
                                eos,
                                eot,
                                eom,
                                &m_bg,
                                max_df_slots,
                            );
                            reap_finished(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &mut free_swa, &mut free_df, &m_bg);
                        }
                    }
                } else if let Some(dr) = drafter
                    .as_ref()
                    .filter(|_| active.len() == 1 && active[0].dflash_slot.is_some())
                {
                    // Single-sequence max-speed Exact ZE DFlash-2 + SuffixDrafterV5 M=32 Burst!
                    if let Err(e) = step_single_spec(
                        &mut eng,
                        dr,
                        &mut rkv,
                        &mut active[0],
                        &tok,
                        eos,
                        eot,
                        eom,
                        &m_bg,
                    ) {
                        let _ = active[0].tx.send(StreamEvent::Error(format!("spec error: {}", e)));
                        finish_seq(&mut eng, drafter.as_ref(), &mut rkv, &mut active, 0, &mut free_swa, &mut free_df, "error", &m_bg);
                    }
                } else if let Some(dr) = drafter.as_ref().filter(|_| {
                    (2..=32).contains(&active.len())
                        && {
                            let n_spec = active.iter().filter(|s| s.dflash_slot.is_some() && s.df_taps_seeded >= 1 && !s.json_guard.enabled).count();
                            n_spec >= 1 && (n_spec * 2 >= active.len() || n_spec >= 4)
                        }
                }) {
                    // Mixed/Full Batched Exact ZE DFlash-2 Speculation (speculative slots NEVER stall when >draft_slots arrive!)
                    if let Err(e) = step_batched_spec(
                        &mut eng,
                        dr,
                        &mut rkv,
                        &mut active,
                        &tok,
                        eos,
                        eot,
                        eom,
                        &m_bg,
                    ) {
                        tracing::error!("batched spec error: {}", e);
                        isolate_batched_decode_error(
                            &mut eng,
                            drafter.as_ref(),
                            &mut rkv,
                            &mut active,
                            &mut free_swa,
                            &mut free_df,
                            &m_bg,
                            "batched spec error",
                            &e,
                        );
                    }

                } else {
                    let dec_idx = prepare_plain_decode(
                        &mut eng,
                        &mut rkv,
                        &mut active,
                        &mut free_swa,
                        &mut free_df,
                        drafter.as_ref(),
                        &m_bg,
                    );

                    if !dec_idx.is_empty() {
                        if let Err(e) = step_batched_decode_plain(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &dec_idx, &tok, eos, eot, eom, &m_bg, max_df_slots) {
                            tracing::error!("batched decode error: {}", e);
                            isolate_batched_decode_error(
                                &mut eng,
                                drafter.as_ref(),
                                &mut rkv,
                                &mut active,
                                &mut free_swa,
                                &mut free_df,
                                &m_bg,
                                "decode error",
                                &e,
                            );
                        }

                    }
                }

                // 4. Reap completed or disconnected sequences (see admission::reap_finished),
                //    then age fairness counters once for this step and rebalance
                //    draft slots (admission::admit_waiting rebalances too).
                reap_finished(&mut eng, drafter.as_ref(), &mut rkv, &mut active, &mut free_swa, &mut free_df, &m_bg);
                age_draft_fairness(&mut active);
                rebalance_draft_slots(&mut active, &mut free_df, max_df_slots);

            }
        })
        .expect("failed to spawn scheduler thread");

    EngineSchedulerHandle {
        req_tx,
        metrics,
        next_id: AtomicU64::new(0),
    }
}

#[cfg(test)]
mod tests {
    use super::asymmetric_interleave_plan;
    use super::logprobs::{compute_emitted_and_top_logprobs, emit_seq_token_isolated};
    use super::admission::decode_reserve_pages;
    use super::state::{ActiveSeq, StreamEvent};
    use crate::chat::FastJsonGuard;
    use crate::planner::HybridDraftPlanner;
    use crate::spec::{SampleParams, SpecGovernor};
    use crate::tokenizer::Tokenizer;
    use std::time::Instant;
    use tokio::sync::mpsc;

    #[test]
    fn asymmetric_interleave_caps_heavy_prefill_and_bursts_decoders() {
        // No decoders: full-batch prefill, no burst.
        assert_eq!(asymmetric_interleave_plan(false, 200_000, 0, 512, 1024), (1024, 0));
        assert_eq!(asymmetric_interleave_plan(false, 100, 0, 512, 1024), (1024, 0));
        // Small prefill while decoding: mixed budget, one decode step.
        assert_eq!(asymmetric_interleave_plan(true, 4096, 3, 512, 1024), (512, 1));
        // Medium heavy prefill: 256-token cap, one decode step.
        assert_eq!(asymmetric_interleave_plan(true, 4097, 3, 512, 1024), (256, 1));
        assert_eq!(asymmetric_interleave_plan(true, 16384, 3, 512, 1024), (256, 1));
        // Heavy prefill: 128-token cap, burst 4 with >=2 decoders, 2 with one.
        assert_eq!(asymmetric_interleave_plan(true, 16385, 2, 512, 1024), (128, 4));
        assert_eq!(asymmetric_interleave_plan(true, 200_000, 8, 512, 1024), (128, 4));
        assert_eq!(asymmetric_interleave_plan(true, 200_000, 1, 512, 1024), (128, 2));
        // Budgets never exceed max_batch.
        assert_eq!(asymmetric_interleave_plan(true, 200_000, 2, 512, 64), (64, 4));
        assert_eq!(asymmetric_interleave_plan(true, 5000, 2, 512, 64), (64, 1));
        // Mixed budget below the cap wins.
        assert_eq!(asymmetric_interleave_plan(true, 200_000, 2, 96, 1024), (96, 4));
    }

    #[test]
    fn full_vocab_lse_logprob_is_exact_and_missing_token_fails() {
        // Full vocab has logits [4.0, 2.0, 1.0] plus tail logits outside top-2 (say 100 tokens at 1.5)
        let mut all_logits = vec![4.0f64, 2.0];
        all_logits.extend(std::iter::repeat_n(1.5, 100));
        let max_l = all_logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let lse = (max_l + all_logits.iter().map(|v| (v - max_l).exp()).sum::<f64>().ln()) as f32;

        let top_ids = [10i32, 20];
        let top_vals = [4.0f32, 2.0];
        let (lp, tops) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 2).unwrap();
        let expected_20 = (2.0f64 - lse as f64) as f32;
        assert!((lp - expected_20).abs() < 1e-6, "got={} expected={}", lp, expected_20);
        assert_eq!(tops.len(), 2);
        assert_eq!(tops[0].0, 10);
        assert!((tops[0].1 - ((4.0f64 - lse as f64) as f32)).abs() < 1e-6);

        // chosen != argmax with top_n=1 returns argmax in top_logprobs and chosen in logprob
        let (lp1, tops1) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 1).unwrap();
        assert!((lp1 - expected_20).abs() < 1e-6);
        assert_eq!(tops1.len(), 1);
        assert_eq!(tops1[0].0, 10);

        // top_n=0 returns empty top_logprobs while still computing chosen logprob
        let (lp0, tops0) = compute_emitted_and_top_logprobs(20, &top_ids, &top_vals, lse, 0).unwrap();
        assert!((lp0 - expected_20).abs() < 1e-6);
        assert!(tops0.is_empty());

        // Missing emitted_id must fail loudly (no -100.0 fallback)
        assert!(compute_emitted_and_top_logprobs(999, &top_ids, &top_vals, lse, 2).is_err());
        // Non-finite or sentinel row_lse must fail loudly
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, f32::NAN, 2).is_err());
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, -1e30f32, 2).is_err());
        assert!(compute_emitted_and_top_logprobs(10, &top_ids, &top_vals, 1e25f32, 2).is_err());

        // Tiny positive rounding noise <= 1e-4 clamps to 0.0; > 1e-4 rejects
        let (lp_clamp, _) = compute_emitted_and_top_logprobs(10, &[10], &[4.0], 3.99995, 1).unwrap();
        assert_eq!(lp_clamp, 0.0);
        assert!(compute_emitted_and_top_logprobs(10, &[10], &[4.0], 3.9, 1).is_err());
        // Sentinel slots (v <= -1e29) are filtered cleanly
        assert!(compute_emitted_and_top_logprobs(0, &[0, 10], &[-1e30, 4.0], lse, 2).is_err());
    }

    #[test]
    fn admission_decode_reserve_backpressures_262k_pool_without_blocking_single_request() {
        // Empty batch never reserves: a single huge prompt can be admitted up to max_ctx - 1.
        assert_eq!(decode_reserve_pages(&[], 1_000_000, false), 0);
        assert_eq!(decode_reserve_pages(&[], 512, false), 0);

        // 8192-token cap => 64 pages per sequence (128 tok/page).
        assert_eq!(decode_reserve_pages(&[], 8192, true), 64);
        assert_eq!(decode_reserve_pages(&[], 100_000, true), 64);
        // Remaining headroom shrinks as generation progresses.
        assert_eq!(decode_reserve_pages(&[(6000, 500)], 6000, true), 43 + 47);
        // A sequence that already decoded past its reserve contributes 0 (saturating_sub).
        assert_eq!(decode_reserve_pages(&[(6000, 12000)], 4096, true), 32);

        // Simulate 262,144-token pool (2,048 pages of 128): 5K prompt + ~5.5K xhigh decode requests.
        const POOL_PAGES_262K: usize = 2048;
        let prompt_pages = (5000usize + 1).div_ceil(128);
        let mut active: Vec<(usize, usize)> = Vec::new();
        let mut admitted = 0usize;
        let mut used_pages = 0usize;
        for _ in 0..64 {
            let reserve = decode_reserve_pages(&active, 5500, !active.is_empty());
            let avail = POOL_PAGES_262K.saturating_sub(used_pages);
            if !active.is_empty() && prompt_pages + reserve > avail {
                continue; // queues cleanly instead of over-admitting into mid-decode OOM
            }
            used_pages += prompt_pages;
            active.push((5500, 0));
            admitted += 1;
        }
        // Realistic decode headroom caps concurrency well below 64 while still admitting a healthy batch.
        assert!((10..=24).contains(&admitted), "admitted={}", admitted);
        // And the reserved headroom for every admitted sequence is actually backed by free pages.
        let total_reserve: usize = active.iter().map(|&(m, g)| decode_reserve_pages(&[(m, g)], 0, true)).sum();
        assert!(used_pages + total_reserve <= POOL_PAGES_262K + 64);

        // On a 1M-token pool (8,192 pages), the same workload admits all 20 slots concurrently.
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

    #[test]
    fn eom_eot_control_tokens_stay_aligned_with_completion_tokens_and_isolate_errors() {
        let tok = Tokenizer::from_test_pieces(&[
            ("hi", false),         // 0
            ("<|eom|>", true),     // 1
            ("<|eot|>", true),     // 2
            ("<|eos|>", true),     // 3
        ]);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let mut seq = ActiveSeq {
            req_id: 1,
            swa_slot: 0,
            dflash_slot: None,
            df_ring_start: 0,
            df_taps_seeded: 0,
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
            prompt_tokens: Vec::new(),
            vis_images: Vec::new(),
            prompt_len: 1,
            cached_len: 0,
            pos: 1,
            prefill_done: true,
            anchor: 0,
            gen_tokens: Vec::new(),
            decode_steps: 0,
            logprobs_top_n: Some(1),
            logprobs: Vec::new(),
            history: Vec::new(),
            gen_text: String::new(),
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
            t_first_tok: None,
            seen_thinking_switch: false,
            started_in_thinking: true,
            stopped_by_emit: false,
            errored: false,
            first_emitted: false,
        };

        // Transitional <|eot|> (2) and <|eom|> (1) should feed parser text with logprob:None without incrementing gen_tokens/logprobs
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 2, 3, 2, 1, Some((&[2], &[1.0], 2.0))));
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 1, 3, 2, 1, Some((&[1], &[1.0], 2.0))));
        assert_eq!(seq.gen_tokens.len(), 0);
        assert_eq!(seq.logprobs.len(), 0);

        // Normal token 0 increments both gen_tokens & logprobs and sends Some(logprob) atomically
        assert!(!emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some((&[0], &[2.0], 2.5))));
        assert_eq!(seq.gen_tokens.len(), 1);
        assert_eq!(seq.logprobs.len(), 1);

        let ev0 = rx.try_recv().unwrap();
        let ev1 = rx.try_recv().unwrap();
        let ev2 = rx.try_recv().unwrap();
        assert!(matches!(ev0, StreamEvent::Token { id: 2, logprob: None, .. }));
        assert!(matches!(ev1, StreamEvent::Token { id: 1, logprob: None, .. }));
        assert!(matches!(ev2, StreamEvent::Token { id: 0, logprob: Some(_), .. }));

        // Bad LSE isolates just this seq without panicking
        assert!(emit_seq_token_isolated(&mut seq, &tok, 0, 3, 2, 1, Some((&[0], &[2.0], -1e30))));
        assert!(seq.errored);
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
    }
}
