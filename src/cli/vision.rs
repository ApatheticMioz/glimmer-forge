//! `VisionTest` subcommand: ViT encode (warm/leak check) + multimodal decode.

use crate::config::ModelConfig;
use crate::cuda;
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE};
use crate::ffi::TokenMeta;
use crate::tokenizer::Tokenizer;
use crate::vision::VisionEncoder;
use anyhow::Result;

pub fn run_vision_test(eng: &mut GlimmerEngine, cfg: &ModelConfig, tok: &Tokenizer, mmproj_path: &std::path::Path, image: std::path::PathBuf, prompt: String, max_pixels: usize, max_tokens: usize) -> Result<()> {
let vis = VisionEncoder::load(mmproj_path)?;
let raw = std::fs::read(&image)?;
let (free_before, _) = cuda::vram_info()?;
let enc = vis.encode_image_bytes(&raw, max_pixels)?;
// Second pass to verify warm timing & ZERO VRAM leak!
let t_warm = std::time::Instant::now();
let enc2 = vis.encode_image_bytes(&raw, max_pixels)?;
let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
let (free_after, _) = cuda::vram_info()?;
let leak_mb = (free_before as i64 - free_after as i64) as f64 / (1024.0 * 1024.0);
println!(
    "VISION ENCODE: grid={}x{} ({} tok) | warm={:.1} ms | content_hash={:#x} | vram_delta={:+.2} MiB",
    enc.grid_w, enc.grid_h, enc.n_tokens, warm_ms, enc.content_hash, leak_mb
);
assert_eq!(enc.token_ids, enc2.token_ids);

// Build multimodal chat prompt:
// <|start|>system<|message|>...<|eot|><|start|>user<|message|><|image_start|>[N_VIS_EMBDS]<|image_end|>\n{prompt}<|eot|><|start|>assistant to=user<|message|>
let pre_txt = "<|start|>system<|message|>You are a precise vision-language assistant.<|eot|><|start|>user<|message|><|image_start|>";
let post_txt = format!("<|image_end|>\n{}<|eot|><|start|>assistant to=user<|message|>", prompt);
let pre_ids = tok.encode(pre_txt, true);
let post_ids = tok.encode(&post_txt, false);

let mut mixed_toks: Vec<i32> = Vec::with_capacity(pre_ids.len() + enc.n_tokens + post_ids.len());
for &id in &pre_ids { mixed_toks.push(id as i32); }
for i in 0..enc.n_tokens { mixed_toks.push(-((i as i32) + 1)); }
for &id in &post_ids { mixed_toks.push(id as i32); }

let total_needed = mixed_toks.len() + max_tokens + 16;
let n_pages = total_needed.div_ceil(KV_GLOBAL_PAGE);
let page_tbl = eng.kv.alloc_pages(n_pages)?;

let mut pos = 0usize;
let mut last_ti = Vec::new();
while pos < mixed_toks.len() {
    let chunk = (mixed_toks.len() - pos).min(eng.scratch.max_batch);
    let slice = &mixed_toks[pos..pos + chunk];
    let has_vis = slice.iter().any(|&t| t < 0);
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
    let want = if pos + chunk == mixed_toks.len() { 1 } else { 0 };
    let (ti, _) = eng.forward_step_mixed(
        slice, &meta, &page_tbl, pos + chunk, want, false, false,
        if has_vis { Some(&enc.embds_f16) } else { None },
    )?;
    if want > 0 { last_ti = ti; }
    pos += chunk;
}

let mut next_tok = last_ti[0];
let mut gen = vec![next_tok as u32];
for _ in 1..max_tokens {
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
println!("VISION OUTPUT:\n{}", tok.decode(&gen, false));
eng.kv.free_page_list(&page_tbl);
    Ok(())
}
