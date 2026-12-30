//! `SpecBench` subcommand: ZE exactness + hybrid-planner code-generation checks.

use super::{format_chat, run_spec_generate};
use crate::dflash::DFlash2Drafter;
use crate::engine::GlimmerEngine;
use crate::spec::SampleParams;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

pub fn run_spec_bench(eng: &mut GlimmerEngine, tok: &Tokenizer, draft_path: &std::path::Path, temp: f32, seed: u64, max_tokens: usize) -> Result<()> {
let drafter = DFlash2Drafter::load(draft_path, 2)?;
let params = SampleParams { temperature: temp, top_p: 0.95, top_k: 64, min_p: 0.0, seed };

crate::cli::ui::print_section_header(&format!("1. EXACT ZERO-ENTROPY (ZE) DISTRIBUTION EXACTNESS TEST (T={}, seed={})", temp, seed));
let p_exact = format_chat("Write a concise Rust function that computes the nth Fibonacci number iteratively, then explain its time complexity in one sentence.");
let ids_exact = tok.encode(&p_exact, true);
let (raw_toks, raw_tps, _, _) = run_spec_generate(eng, None, tok, &ids_exact, 48, &params, false, false)?;
let (ze_toks, ze_tps, ze_acc, ze_dms) = run_spec_generate(eng, Some(&drafter), tok, &ids_exact, 48, &params, false, false)?;
let exact_match = raw_toks == ze_toks;
let first_diff = raw_toks.iter().zip(ze_toks.iter()).position(|(a, b)| a != b);
println!(
    "  RAW M=1: {:6.1} tok/s ({} tok) | ZE DFlash-2: {:6.1} tok/s ({:.2} tok/step, draft={:.2} ms/draft (steady)) | EXACT_MATCH={} (first_diff={:?})",
    raw_tps, raw_toks.len(), ze_tps, ze_acc, ze_dms, exact_match, first_diff
);
println!("  Output preview: {:?}", tok.decode(&ze_toks[..ze_toks.len().min(32)], false));

crate::cli::ui::print_section_header(&format!("2. PRODUCTION T={} top_p=0.95 top_k=64 HYBRID-PLANNER (32-NODE + DRAFTECHO + M=64 BURST)", temp));
let code_prompt = format_chat("Write a complete, well-commented Python implementation of an LRU cache using a doubly linked list and hash map with O(1) get and put.");
let code_ids = tok.encode(&code_prompt, true);
let (c_toks, c_tps, c_acc, c_dms) = run_spec_generate(eng, Some(&drafter), tok, &code_ids, max_tokens, &params, true, true)?;
println!(
    "  CODE GEN ({} tok): {:6.1} tok/s | {:.2} tok/step | draft={:.2} ms/draft (steady)",
    c_toks.len(), c_tps, c_acc, c_dms
);

// Code-edit burst prompt (tests SuffixDrafterV5 M=32 wide burst!)
let sample_file = r#"pub struct RingBuffer<T> {
data: Vec<Option<T>>,
head: usize,
tail: usize,
len: usize,
cap: usize,
}

impl<T> RingBuffer<T> {
pub fn new(cap: usize) -> Self {
let mut data = Vec::with_capacity(cap);
for _ in 0..cap { data.push(None); }
Self { data, head: 0, tail: 0, len: 0, cap }
}
pub fn push(&mut self, val: T) -> Result<(), T> {
if self.len == self.cap { return Err(val); }
self.data[self.tail] = Some(val);
self.tail = (self.tail + 1) % self.cap;
self.len += 1;
Ok(())
}
pub fn pop(&mut self) -> Option<T> {
if self.len == 0 { return None; }
let v = self.data[self.head].take();
self.head = (self.head + 1) % self.cap;
self.len -= 1;
v
}
}"#;
let edit_prompt = format_chat(&format!(
    "Repeat the following Rust code verbatim, changing only `RingBuffer` to `FastRingBuffer` and adding a `pub fn is_empty(&self) -> bool {{ self.len == 0 }}` method at the end:\n\n```rust\n{}\n```",
    sample_file
));
let edit_ids = tok.encode(&edit_prompt, true);
let (e_toks, e_tps, e_acc, e_dms) = run_spec_generate(eng, Some(&drafter), tok, &edit_ids, max_tokens + 64, &params, true, true)?;
println!(
    "  CODE EDIT BURST ({} tok): {:6.1} tok/s | {:.2} tok/step | draft={:.2} ms/draft (steady)",
    e_toks.len(), e_tps, e_acc, e_dms
);
    Ok(())
}
