//! `LongCtxBench` subcommand: NIAH long-context prefill/decode + Radix warm restore.

use crate::config::ModelConfig;
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::ffi::TokenMeta;
use crate::radix::RadixKvManager;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

pub fn run_long_ctx_bench(eng: &mut GlimmerEngine, cfg: &ModelConfig, tok: &Tokenizer, ctx_len: usize, test_radix: bool) -> Result<()> {
let mut rkv = RadixKvManager::new(eng.kv.max_global_pages);

// Build exact-length NIAH haystack with 2 needles (at 15% and 75% depth!)
let filler = "The harbor logs recorded routine tide measurements, cargo manifests, weather buoys, and maritime telemetry across calm coastal waters. ";
let filler_ids = tok.encode(filler, false);
let needle1 = "\n[CRITICAL RECORD] The primary vault override code is SAPPHIRE-9042.\n";
let needle2 = "\n[CRITICAL RECORD] The secondary reactor interlock key is OBSIDIAN-6183.\n";
let header = "<|start|>system<|message|>You are a precise assistant. Answer concisely.<|eot|><|start|>user<|message|>Read the following long log and retrieve the two secret codes.\n";
let query = "\nWhat are the primary vault override code and the secondary reactor interlock key? Reply with ONLY the two codes separated by a comma.<|eot|><|start|>assistant to=user<|message|>";

let mut prompt_ids = tok.encode(header, true);
let n1_ids = tok.encode(needle1, false);
let n2_ids = tok.encode(needle2, false);
let q_ids = tok.encode(query, false);
let target_body = ctx_len.saturating_sub(prompt_ids.len() + n1_ids.len() + n2_ids.len() + q_ids.len());
let pos1 = target_body * 15 / 100;
let pos2 = target_body * 75 / 100;
let mut body_len = 0usize;
let mut placed1 = false;
let mut placed2 = false;
while body_len < target_body {
    if !placed1 && body_len >= pos1 {
        prompt_ids.extend_from_slice(&n1_ids);
        placed1 = true;
    }
    if !placed2 && body_len >= pos2 {
        prompt_ids.extend_from_slice(&n2_ids);
        placed2 = true;
    }
    let take = (target_body - body_len).min(filler_ids.len());
    prompt_ids.extend_from_slice(&filler_ids[..take]);
    body_len += take;
}
let prefix_len = prompt_ids.len();
prompt_ids.extend_from_slice(&q_ids);

crate::cli::ui::print_section_header(&format!("LONG-CONTEXT BENCHMARK (target={} tok, actual={} tok, chunk={})", ctx_len, prompt_ids.len(), eng.scratch.max_batch));
let n_pages = (prompt_ids.len() + 64).div_ceil(KV_GLOBAL_PAGE);
let page_tbl = rkv.alloc_pages(&mut eng.kv, n_pages)?;

let mut pos = 0usize;
let mut last_ti = Vec::new();
let t0 = std::time::Instant::now();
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
    let want = if pos + chunk == prompt_ids.len() { 1 } else { 0 };
    let (ti, _) = eng.forward_step(&chunk_toks, &meta, &page_tbl, pos + chunk, want, false)?;
    if want > 0 { last_ti = ti; }
    pos += chunk;
}
let cold_ms = t0.elapsed().as_secs_f64() * 1000.0;
let cold_tps = (prompt_ids.len() as f64) * 1000.0 / cold_ms;

// Decode 24 tokens to verify BOTH needles!
let mut next_tok = last_ti[0];
let mut gen = vec![next_tok as u32];
let td = std::time::Instant::now();
for _ in 1..24 {
    if next_tok as u32 == cfg.eos_token_id || next_tok as u32 == cfg.eot_token_id { break; }
    let meta = [TokenMeta {
        pos: pos as i32, kv_pos: pos as i32, kv_len: (pos + 1) as i32,
        page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
    }];
    let (ti, _) = eng.forward_step(&[next_tok], &meta, &page_tbl, pos + 1, 1, true)?;
    next_tok = ti[0];
    gen.push(next_tok as u32);
    pos += 1;
}
let dec_ms = td.elapsed().as_secs_f64() * 1000.0;
let dec_tps = (gen.len().saturating_sub(1)) as f64 * 1000.0 / dec_ms.max(0.001);
let decoded = tok.decode(&gen, false);
let pass1 = decoded.contains("SAPPHIRE-9042");
let pass2 = decoded.contains("OBSIDIAN-6183");
println!(
    "  COLD PREFILL: {:8.1} ms ({:7.1} tok/s) | DECODE M=1: {:5.1} tok/s | NIAH={}/2 ({:?})",
    cold_ms, cold_tps, dec_tps, (pass1 as u32) + (pass2 as u32), decoded.trim()
);

if test_radix {
    // Insert prompt prefix into 16-tok CoW Radix cache, then simulate warm follow-up turn!
    let t_ins = std::time::Instant::now();
    rkv.insert_prefix(&mut eng.kv, None, &prompt_ids[..prefix_len], &page_tbl, 0, 0, None, eng.stream.raw)?;
    let ins_ms = t_ins.elapsed().as_secs_f64() * 1000.0;
    rkv.release_pages(&mut eng.kv, &page_tbl);

    let t_warm = std::time::Instant::now();
    let out = rkv.match_and_restore(&mut eng.kv, None, &prompt_ids, 1, 0, eng.stream.raw)?;
    let (matched, mut warm_pages) = (out.matched_tokens, out.page_tbl);
    let rem_toks = prompt_ids.len() - matched;
    let total_pages_needed = (prompt_ids.len() + 32).div_ceil(KV_GLOBAL_PAGE);
    if warm_pages.len() < total_pages_needed {
        let extra = rkv.alloc_pages(&mut eng.kv, total_pages_needed - warm_pages.len())?;
        warm_pages.extend_from_slice(&extra);
    }
    let mut wpos = matched;
    let mut w_ti = Vec::new();
    while wpos < prompt_ids.len() {
        let chunk = (prompt_ids.len() - wpos).min(eng.scratch.max_batch);
        let chunk_toks: Vec<i32> = prompt_ids[wpos..wpos + chunk].iter().map(|&x| x as i32).collect();
        let meta: Vec<TokenMeta> = (0..chunk)
            .map(|i| TokenMeta {
                pos: (wpos + i) as i32, kv_pos: (wpos + i) as i32, kv_len: (wpos + i + 1) as i32,
                page_off: 0, swa_slot: 1, tree_base_kv: -1, tree_mask: 0,
            })
            .collect();
        let want = if wpos + chunk == prompt_ids.len() { 1 } else { 0 };
        let (ti, _) = eng.forward_step(&chunk_toks, &meta, &warm_pages, wpos + chunk, want, false)?;
        if want > 0 { w_ti = ti; }
        wpos += chunk;
    }
    let warm_ttft_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    let warm_match = !w_ti.is_empty() && w_ti[0] == last_ti[0];
    println!(
        "  RADIX 16-TOK COW: snap={:.1} ms | matched={}/{} tok (rem={}) | WARM TTFT={:.1} ms ({:.1}x speedup!) | first_tok_exact={}",
        ins_ms, matched, prompt_ids.len(), rem_toks, warm_ttft_ms, cold_ms / warm_ttft_ms.max(0.01), warm_match
    );
    rkv.release_pages(&mut eng.kv, &warm_pages);
} else {
    rkv.release_pages(&mut eng.kv, &page_tbl);
}
    Ok(())
}
