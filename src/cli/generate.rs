//! `Generate` subcommand: chunked prefill then M=1 decode with top-5 dump.

use super::format_chat;
use crate::config::ModelConfig;
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::TokenMeta;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

pub fn run_generate(eng: &mut GlimmerEngine, cfg: &ModelConfig, tok: &Tokenizer, prompt: &str, max_tokens: usize, chat: bool) -> Result<()> {
let text = if chat { format_chat(prompt) } else { prompt.to_string() };
let ids = tok.encode(&text, true);
println!("Prompt ({} tokens): {:?}", ids.len(), &ids[..ids.len().min(20)]);

let total_needed = ids.len() + max_tokens + 16;
let n_pages = total_needed.div_ceil(KV_GLOBAL_PAGE);
let page_tbl = eng.kv.alloc_pages(n_pages)?;

let mut pos = 0usize;
let mut last_top_ids = Vec::new();
let mut last_top_vals = Vec::new();
let t0 = std::time::Instant::now();
while pos < ids.len() {
    let chunk = (ids.len() - pos).min(eng.scratch.max_batch);
    let chunk_toks: Vec<i32> = ids[pos..pos + chunk].iter().map(|&x| x as i32).collect();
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
    let want_logits = if pos + chunk == ids.len() { 1 } else { 0 };
    let (ti, tv) = eng.forward_step(&chunk_toks, &meta, &page_tbl, pos + chunk, want_logits, false)?;
    if want_logits > 0 {
        last_top_ids = ti;
        last_top_vals = tv;
    }
    pos += chunk;
}
let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
println!("Prefill {} tok in {:.1} ms ({:.1} tok/s)", ids.len(), prefill_ms, ids.len() as f64 * 1000.0 / prefill_ms);
print!("First step top-5:");
for k in 0..5.min(MAX_TOPK) {
    let tid = last_top_ids[k] as u32;
    print!(" [{} {:?} {:.3}]", tid, tok.decode(&[tid], false), last_top_vals[k]);
}
println!();

let mut next_tok = last_top_ids[0];
let mut gen = vec![next_tok as u32];
let td = std::time::Instant::now();
for _ in 1..max_tokens {
    if next_tok as u32 == cfg.eos_token_id || next_tok as u32 == cfg.eot_token_id {
        break;
    }
    let meta = [TokenMeta {
        pos: pos as i32,
        kv_pos: pos as i32,
        kv_len: (pos + 1) as i32,
        page_off: 0,
        swa_slot: 0,
        tree_base_kv: -1,
        tree_mask: 0,
    }];
    let (ti, _) = eng.forward_step(&[next_tok], &meta, &page_tbl, pos + 1, 1, true)?;
    next_tok = ti[0];
    gen.push(next_tok as u32);
    pos += 1;
}
let dec_ms = td.elapsed().as_secs_f64() * 1000.0;
println!(
    "Generated {} tok in {:.1} ms ({:.1} tok/s raw M=1):",
    gen.len(),
    dec_ms,
    (gen.len().saturating_sub(1)) as f64 * 1000.0 / dec_ms.max(0.001)
);
println!("{}", tok.decode(&gen, false));
eng.kv.free_page_list(&page_tbl);
    Ok(())
}
