//! Shared CLI helpers: chat formatting and speculative generation, plus the
//! per-subcommand runners re-exported for `main()` dispatch.

pub mod generate;
pub mod long_ctx;
pub mod serve;
pub mod spec_bench;
pub mod ui;
pub mod vision;

#[cfg(test)]
mod doc_recipe_tests;
#[cfg(test)]
mod qe_tests;
#[cfg(test)]
mod tests;

pub use generate::run_generate;
pub use long_ctx::run_long_ctx_bench;
pub use serve::{
    run_serve, validate_model_limits, validate_serve_args, validate_serve_limits, ServeArgs,
};
pub use spec_bench::run_spec_bench;
pub use vision::run_vision_test;

use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK, ModelBackend};
use crate::ffi::{glimmer_compact_tree, TokenMeta};
use crate::planner::HybridDraftPlanner;
use crate::spec::{build_ze_tree, exp_race_draw, target_dist, verify_ze_tree, DraftTree, SampleParams, SpecGovernor, SuffixDrafterV5};
use crate::tokenizer::Tokenizer;
use anyhow::Result;
fn format_chat(prompt: &str) -> String {
    format!(
        "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.<|eot|><|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>",
        prompt
    )
}


pub(super) fn run_spec_generate(
    eng: &mut GlimmerEngine,
    drafter: Option<&DFlash2Drafter>,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    max_tokens: usize,
    params: &SampleParams,
    use_suffix: bool,
    use_planner: bool,
) -> Result<(Vec<u32>, f64, f64, f64)> {
    let total_needed = prompt_ids.len() + max_tokens + 64;
    let n_pages = total_needed.div_ceil(KV_GLOBAL_PAGE);
    let page_tbl = eng.kv.alloc_pages(n_pages)?;
    let cfg = eng.cfg().clone();

    // 1. Prefill prompt in chunks of max_batch, capturing & injecting taps into DFlash-2!
    let mut pos = 0usize;
    let mut last_ids = Vec::new();
    let mut last_vals = Vec::new();
    while pos < prompt_ids.len() {
        let chunk = (prompt_ids.len() - pos).min(eng.scratch.max_batch);
        let chunk_toks: Vec<i32> = prompt_ids[pos..pos + chunk].iter().map(|&x| x as i32).collect();
        let meta: Vec<TokenMeta> = (0..chunk)
            .map(|i| TokenMeta {
                pos: (pos + i) as i32,
                kv_pos: (pos + i) as i32,
                kv_len: (pos + i + 1) as i32,
                page_off: 0,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect();
        let want_logits = if pos + chunk == prompt_ids.len() { 1 } else { 0 };
        let (ti, tv) = eng.forward_step_ex(&chunk_toks, &meta, &page_tbl, pos + chunk, want_logits, false, drafter.is_some())?;
        if let Some(df) = drafter {
            // Tap rows are compacted to the trailing taps_rows rows of large chunks (ring keeps last 2592).
            let keep = chunk.min(eng.scratch.taps_rows);
            let tap_start = chunk - keep;
            let positions: Vec<i32> = (pos + tap_start..pos + chunk).map(|p| p as i32).collect();
            let slots = vec![0i32; keep];
            df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
            eng.stream.sync()?;
        }
        if want_logits > 0 {
            last_ids = ti;
            last_vals = tv;
        }
        pos += chunk;
    }

    // Sample first token at abs_pos = prompt_ids.len()
    let dist0 = target_dist(&last_ids, &last_vals, params);
    let (mut anchor, _) = if params.temperature <= 1e-5 {
        dist0[0]
    } else {
        exp_race_draw(&dist0, params.seed, pos)
    };
    let mut gen = vec![anchor];
    let mut history: Vec<u32> = prompt_ids.to_vec();
    let mut suffix = if use_suffix {
        Some(SuffixDrafterV5::build(prompt_ids, tok))
    } else {
        None
    };
    let mut gov = SpecGovernor::new(eng.backend.is_mixed());
    let mut planner = HybridDraftPlanner::new(params.seed);

    let t_start = std::time::Instant::now();
    let mut steps = 0usize;
    // `draft_block` calls only (suffix hits, raw M=1 steps, and governor
    // skips never reach the drafter). The first call is excluded from
    // `draft_ms_steady_tot`: it pays one-time CUDA graph capture.
    let mut draft_calls = 0usize;
    let mut draft_ms_steady_tot = 0.0f64;

    while gen.len() < max_tokens && anchor != cfg.eos_token_id && anchor != cfg.eot_token_id {
        steps += 1;
        // Try SuffixDrafterV5 wide M=64/M=32 burst first, else DFlash-2 ZE 16-node tree, else raw M=1
        let mut used_suffix_draft = false;
        let tree_opt: Option<DraftTree> = if let Some(ref mut sf) = suffix {
            if let Some(d63) = sf.try_draft(&history, anchor, 63) {
                used_suffix_draft = true;
                Some(DraftTree::from_linear(anchor, &d63))
            } else if let Some(d31) = sf.try_draft(&history, anchor, 31) {
                used_suffix_draft = true;
                Some(DraftTree::from_linear(anchor, &d31))
            } else if let Some(d15) = sf.try_draft(&history, anchor, 15) {
                used_suffix_draft = true;
                Some(DraftTree::from_linear(anchor, &d15))
            } else {
                None
            }
        } else {
            None
        };

        let tree_opt = if tree_opt.is_some() {
            tree_opt
        } else if let Some(df) = drafter {
            if gov.should_speculate() {
                let td0 = std::time::Instant::now();
                let lat = df.draft_block(eng, anchor, pos, 0, pos, 16)?;
                let draft_ms = td0.elapsed().as_secs_f64() * 1000.0;
                if draft_calls > 0 {
                    draft_ms_steady_tot += draft_ms;
                }
                draft_calls += 1;
                if use_planner {
                    // Backend-cost-model-aware, matching `scheduler::spec_single`:
                    // MixedIq/Ora uses 32/24/12, Q4Tc keeps 32/24.
                    let max_n = match &eng.backend {
                        ModelBackend::MixedIq(_) => {
                            if pos < 65536 { 32 } else if pos < 131072 { 24 } else { 12 }
                        }
                        ModelBackend::Q4Tc(_) => {
                            if pos < 32768 { 32 } else { 24 }
                        }
                    };
                    Some(planner.build_tree(anchor, &lat, params, max_n, [0.01, 0.03, 0.05], &history))
                } else {
                    let maxn = std::env::var("GLIMMER_SPEC_MAXN").ok().and_then(|s| s.parse().ok()).unwrap_or(16usize);
                    Some(build_ze_tree(anchor, &lat, pos + 1, params, maxn, pos))
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(tree) = tree_opt {
            let n_nodes = tree.tokens.len();
            let toks_i32: Vec<i32> = tree.tokens.iter().map(|&x| x as i32).collect();
            let meta: Vec<TokenMeta> = (0..n_nodes)
                .map(|j| TokenMeta {
                    pos: (pos + tree.depths[j]) as i32,
                    kv_pos: (pos + j) as i32,
                    kv_len: (pos + j + 1) as i32,
                    page_off: 0,
                    swa_slot: 0,
                    tree_base_kv: pos as i32,
                    tree_mask: tree.masks[j],
                })
                .collect();

            let (ti, tv) = eng.forward_step_ex(
                &toks_i32, &meta, &page_tbl, pos + n_nodes, n_nodes, true, drafter.is_some(),
            )?;

            let (path, accepted, bonus) = if use_planner {
                planner.verify_tree(&tree, &ti, &tv, MAX_TOPK, params)
            } else {
                verify_ze_tree(&tree, &ti, &tv, MAX_TOPK, pos + 1, params)
            };
            let n_keep = path.len(); // = 1 (anchor) + accepted.len()

            // Compact KV & taps ONLY if accepted path is non-contiguous!
            let is_contig = path.iter().enumerate().all(|(i, &p)| i == p);
            if !is_contig {
                let path_i32: Vec<i32> = path.iter().map(|&p| p as i32).collect();
                if let Some(df) = drafter {
                    df.path_dev.copy_from_host_async(bytemuck::cast_slice(&path_i32), eng.stream.raw)?;
                    unsafe {
                        glimmer_compact_tree(
                            eng.kv.swa_pool.ptr,
                            eng.kv.global_pool.ptr,
                            eng.scratch.page_tbl_dev.as_ptr(),
                            eng.scratch.taps_buf.ptr,
                            df.path_dev.as_ptr(),
                            n_keep as i32,
                            pos as i32,
                            0,
                            0,
                            eng.kv.n_swa_layers as i32,
                            eng.kv.n_global_layers as i32,
                            eng.kv.swa_q4(),
                            eng.stream.raw,
                        );
                    }
                }
            }

            // Inject committed `n_keep` taps into DFlash-2 ring (no host sync — next draft_block runs on same stream!)
            if let Some(df) = drafter {
                let positions: Vec<i32> = (0..n_keep).map(|i| (pos + i) as i32).collect();
                let slots = vec![0i32; n_keep];
                df.inject_taps(eng.scratch.taps_buf.ptr, &positions, &slots, eng.stream.raw)?;
            }

            history.push(anchor);
            let mut hit_stop = false;
            for &t in &accepted {
                if gen.len() >= max_tokens { break; }
                gen.push(t);
                history.push(t);
                if t == cfg.eos_token_id || t == cfg.eot_token_id {
                    hit_stop = true;
                    break;
                }
            }
            pos += n_keep;
            if let Some(ref mut sf) = suffix {
                if used_suffix_draft { sf.on_verify(accepted.len(), bonus); }
            }
            if !used_suffix_draft {
                gov.record(n_keep);
            }
            if hit_stop || gen.len() >= max_tokens { break; }
            anchor = bonus;
            gen.push(anchor);
        } else {
            // Raw M=1 step
            let meta = [TokenMeta {
                pos: pos as i32,
                kv_pos: pos as i32,
                kv_len: (pos + 1) as i32,
                page_off: 0,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            }];
            let (ti, tv) = eng.forward_step_ex(&[anchor as i32], &meta, &page_tbl, pos + 1, 1, true, drafter.is_some())?;
            if let Some(df) = drafter {
                df.inject_taps(eng.scratch.taps_buf.ptr, &[pos as i32], &[0], eng.stream.raw)?;
                eng.stream.sync()?;
            }
            history.push(anchor);
            pos += 1;
            let dist = target_dist(&ti, &tv, params);
            let (nxt, _) = if params.temperature <= 1e-5 { dist[0] } else { exp_race_draw(&dist, params.seed, pos) };
            anchor = nxt;
            gen.push(anchor);
        }
    }

    let elapsed_s = t_start.elapsed().as_secs_f64();
    let tps = (gen.len().saturating_sub(1)) as f64 / elapsed_s.max(1e-6);
    let avg_tok_per_step = (gen.len().saturating_sub(1)) as f64 / (steps.max(1) as f64);
    // Steady-state wall time per actual `draft_block` call, excluding the
    // first (graph-capture warmup) call; 0.0 when no steady-state call ran.
    let avg_draft_ms = if draft_calls > 1 {
        draft_ms_steady_tot / (draft_calls - 1) as f64
    } else {
        0.0
    };
    eng.kv.free_page_list(&page_tbl);
    Ok((gen, tps, avg_tok_per_step, avg_draft_ms))
}
