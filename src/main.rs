#![allow(clippy::too_many_arguments)] // CUDA launch wrappers mirror kernel argument lists 1:1.

mod chat;
mod config;
mod cuda;
mod dflash;
mod engine;
mod ffi;
mod gguf;
mod iq;
mod planner;
mod radix;
mod scheduler;
mod selftest;
mod server;
mod spec;
mod tokenizer;
mod vision;
mod weights;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use config::ModelConfig;
use dflash::DFlash2Drafter;
use engine::{GlimmerEngine, ModelBackend, KV_GLOBAL_PAGE, MAX_TOPK};
use ffi::{glimmer_compact_tree, TokenMeta};
use gguf::GgufFile;
use planner::HybridDraftPlanner;
use spec::{build_ze_tree, exp_race_draw, target_dist, verify_ze_tree, DraftTree, SampleParams, SpecGovernor, SuffixDrafterV5};
use std::path::PathBuf;
use tokenizer::Tokenizer;
use weights::{LoraSpec, TargetLora};

#[derive(Parser)]
#[command(name = "glimmer-forge", about = "Glimmer Forge — High-throughput native Rust + CUDA inference engine for Muse Glimmer 1.5 30B")]
struct Cli {
    #[arg(long, env = "GLIMMER_MODEL", default_value = r"D:\LLM\models\muse-glimmer-1.5\meta-int4\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")]
    model: PathBuf,

    #[arg(long, env = "GLIMMER_DRAFT", default_value = r"D:\LLM\models\muse-glimmer-1.5\meta-int4\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")]
    draft: PathBuf,

    #[arg(long, env = "GLIMMER_MMPROJ", default_value = r"D:\LLM\models\muse-glimmer-1.5\meta-int4\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf")]
    mmproj: PathBuf,

    #[arg(long, env = "GLIMMER_LORA")]
    lora: Vec<PathBuf>,

    #[arg(long, default_value_t = 1.0)]
    lora_scale: f32,

    #[arg(long)]
    lora_scaled: Vec<String>,

    #[arg(long, default_value_t = 131072)]
    max_ctx: usize,

    #[arg(long, default_value_t = 8)]
    max_slots: usize,

    #[arg(long, default_value_t = 6144)]
    max_batch: usize,

    #[arg(long, env = "GLIMMER_DRAFT_MIN_JOINT_P", default_value_t = 0.0)]
    draft_min_joint_p: f32,

    #[command(subcommand)]
    cmd: Cmd,
}

fn parse_lora_scaled(spec: &str) -> Result<LoraSpec> {
    let Some((path_str, scale_str)) = spec.rsplit_once(':') else {
        bail!("--lora-scaled '{}' must be formatted as <path>:<scale>", spec);
    };
    if path_str.is_empty() {
        bail!("--lora-scaled '{}' has empty path", spec);
    }
    let scale: f32 = scale_str
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid scale '{}' in --lora-scaled '{}'", scale_str, spec))?;
    if !scale.is_finite() {
        bail!("non-finite scale in --lora-scaled '{}'", spec);
    }
    Ok(LoraSpec {
        path: PathBuf::from(path_str),
        scale,
    })
}

#[derive(Subcommand)]
enum Cmd {
    /// Run exact CPU-vs-GPU kernel self-tests and per-op latency breakdown
    Selftest,
    /// Run fast-ROI silicon microbenchmarks (M=1..64 decode + M=128..2048 prefill)
    Bench,
    /// Generate tokens greedily from a prompt and print top-5 logits for parity check
    Generate {
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,
        #[arg(long, default_value_t = false)]
        chat: bool,
    },
    /// Verify Exact ZE DFlash-2 + SuffixDrafterV5 exactness (seeded bit-exactness!) and tok/s speed!
    SpecBench {
        #[arg(long, default_value_t = 1.0)]
        temp: f32,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
    },
    /// Benchmark Long-Context Prefill (fa8_int8), Multi-Needle NIAH, and 16-tok CoW Radix Prefix Restore!
    LongCtxBench {
        #[arg(long, default_value_t = 32768)]
        ctx_len: usize,
        #[arg(long, default_value_t = true)]
        test_radix: bool,
    },
    /// Test Native 50L ViT-G/14 Vision Encoder on an image file (OCR/semantic + latency + zero VRAM leak)
    VisionTest {
        #[arg(long)]
        image: PathBuf,
        #[arg(long, default_value = "Read every word and number in this image and describe its colors and shapes concisely.")]
        prompt: String,
        #[arg(long, default_value_t = 896 * 896)]
        max_pixels: usize,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
    },
    /// Run production zero-stall OpenAI + Anthropic HTTP/SSE inference server
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 18020)]
        port: u16,
        #[arg(long, default_value = "muse-glimmer-1.5-30b-int4")]
        alias: String,
        #[arg(long, default_value_t = false)]
        no_draft: bool,
        #[arg(long, default_value_t = false)]
        no_vision: bool,
        #[arg(long, default_value_t = false)]
        mmproj_vram_swap: bool,
        #[arg(long, default_value_t = 8)]
        draft_slots: usize,
        #[arg(long, default_value_t = 512)]
        mixed_batch: usize,
    },
}

fn format_chat(prompt: &str) -> String {
    format!(
        "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: 8.<|eot|><|start|>user<|message|>{}<|eot|><|start|>assistant to=user<|message|>",
        prompt
    )
}

fn run_spec_generate(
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
    let mut gov = SpecGovernor::default();
    let mut planner = HybridDraftPlanner::new(params.seed);

    let t_start = std::time::Instant::now();
    let mut steps = 0usize;
    let mut draft_ms_tot = 0.0f64;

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
                draft_ms_tot += td0.elapsed().as_secs_f64() * 1000.0;
                if use_planner {
                    let max_n = if pos < 16384 { 32 } else { 16 };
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
    let avg_draft_ms = draft_ms_tot / (steps.max(1) as f64);
    eng.kv.free_page_list(&page_tbl);
    Ok((gen, tps, avg_tok_per_step, avg_draft_ms))
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    spec::init_draft_min_joint_p(cli.draft_min_joint_p)?;
    spec::init_ze_beta()?;
    cuda::init_blocking_sync();
    tracing::info!("Opening GGUF: {}", cli.model.display());
    let (cfg, tok, backend) = {
        let gguf = GgufFile::open(&cli.model, true)?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        tracing::info!(
            "Config: {}L d={} ff={} H={}/{} D={} vocab={} SWA={} softcap={}",
            cfg.n_layer, cfg.n_embd, cfg.n_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim,
            cfg.n_vocab, cfg.swa_window, cfg.final_logit_softcap
        );
        let backend = ModelBackend::load(&gguf, &cfg)?;
        (cfg, tok, backend)
    };
    let mut lora_specs: Vec<LoraSpec> = cli
        .lora
        .iter()
        .map(|p| LoraSpec {
            path: p.clone(),
            scale: cli.lora_scale,
        })
        .collect();
    for s in &cli.lora_scaled {
        lora_specs.push(parse_lora_scaled(s)?);
    }
    let lora = TargetLora::load(&lora_specs, &cfg, cli.max_batch)?;
    let mut eng = GlimmerEngine::new_with_lora(backend, lora, cli.max_ctx, cli.max_slots, cli.max_batch)?;

    match cli.cmd {
        Cmd::Selftest => {
            selftest::run_selftest(&mut eng)?;
        }
        Cmd::Bench => {
            eng.run_fast_roi_bench()?;
        }
        Cmd::Generate { prompt, max_tokens, chat } => {
            let text = if chat { format_chat(&prompt) } else { prompt.clone() };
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
        }
        Cmd::SpecBench { temp, seed, max_tokens } => {
            let drafter = DFlash2Drafter::load(&cli.draft, 2)?;
            let params = SampleParams { temperature: temp, top_p: 0.95, top_k: 64, min_p: 0.0, seed };

            println!("\n=== 1. EXACT ZERO-ENTROPY (ZE) DISTRIBUTION EXACTNESS TEST (T={}, seed={}) ===", temp, seed);
            let p_exact = format_chat("Write a concise Rust function that computes the nth Fibonacci number iteratively, then explain its time complexity in one sentence.");
            let ids_exact = tok.encode(&p_exact, true);
            let (raw_toks, raw_tps, _, _) = run_spec_generate(&mut eng, None, &tok, &ids_exact, 48, &params, false, false)?;
            let (ze_toks, ze_tps, ze_acc, ze_dms) = run_spec_generate(&mut eng, Some(&drafter), &tok, &ids_exact, 48, &params, false, false)?;
            let exact_match = raw_toks == ze_toks;
            let first_diff = raw_toks.iter().zip(ze_toks.iter()).position(|(a, b)| a != b);
            println!(
                "  RAW M=1: {:6.1} tok/s ({} tok) | ZE DFlash-2: {:6.1} tok/s ({:.2} tok/step, draft={:.2} ms) | EXACT_MATCH={} (first_diff={:?})",
                raw_tps, raw_toks.len(), ze_tps, ze_acc, ze_dms, exact_match, first_diff
            );
            println!("  Output preview: {:?}", tok.decode(&ze_toks[..ze_toks.len().min(32)], false));

            println!("\n=== 2. PRODUCTION T={} top_p=0.95 top_k=64 HYBRID-PLANNER (32-NODE + DRAFTECHO + M=64 BURST) ===", temp);
            let code_prompt = format_chat("Write a complete, well-commented Python implementation of an LRU cache using a doubly linked list and hash map with O(1) get and put.");
            let code_ids = tok.encode(&code_prompt, true);
            let (c_toks, c_tps, c_acc, c_dms) = run_spec_generate(&mut eng, Some(&drafter), &tok, &code_ids, max_tokens, &params, true, true)?;
            println!(
                "  CODE GEN ({} tok): {:6.1} tok/s | {:.2} tok/step | draft={:.2} ms/step",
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
            let (e_toks, e_tps, e_acc, e_dms) = run_spec_generate(&mut eng, Some(&drafter), &tok, &edit_ids, max_tokens + 64, &params, true, true)?;
            println!(
                "  CODE EDIT BURST ({} tok): {:6.1} tok/s | {:.2} tok/step | draft={:.2} ms/step",
                e_toks.len(), e_tps, e_acc, e_dms
            );
        }
        Cmd::LongCtxBench { ctx_len, test_radix } => {
            use radix::RadixKvManager;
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

            println!("\n=== LONG-CONTEXT BENCHMARK (target={} tok, actual={} tok, chunk={}) ===", ctx_len, prompt_ids.len(), eng.scratch.max_batch);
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
                let (matched, mut warm_pages, _, _) = rkv.match_and_restore(&mut eng.kv, None, &prompt_ids, 1, 0, eng.stream.raw)?;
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
        }
        Cmd::VisionTest { image, prompt, max_pixels, max_tokens } => {
            use vision::VisionEncoder;
            let vis = VisionEncoder::load(&cli.mmproj)?;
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
        }
        Cmd::Serve { host, port, alias, no_draft, no_vision, mmproj_vram_swap, draft_slots, mixed_batch } => {
            if !no_draft && !cli.draft.exists() {
                bail!(
                    "DFlash-2 drafter GGUF not found at {} (pass --no-draft to run without speculation)",
                    cli.draft.display()
                );
            }
            if !no_vision && !cli.mmproj.exists() {
                bail!(
                    "mmproj GGUF not found at {} (pass --no-vision to disable vision)",
                    cli.mmproj.display()
                );
            }
            let draft_swap_cfg = if !no_draft {
                let ds = draft_slots.min(cli.max_slots).max(1);
                Some((cli.draft.clone(), ds))
            } else {
                None
            };
            let drafter = match draft_swap_cfg.as_ref() {
                Some((path, ds)) => Some(DFlash2Drafter::load(path, *ds)?),
                None => None,
            };

            let vision = if !no_vision && !mmproj_vram_swap {
                let (free, _) = cuda::vram_info()?;
                if free >= 3_000 * 1024 * 1024 {
                    Some(vision::VisionEncoder::load(&cli.mmproj)?)
                } else {
                    tracing::info!(
                        "Auto-selecting On-Demand Vision VRAM-Swap ({:.2} GiB free < 2.93 GiB resident threshold; preserves >= 2 GiB headroom)",
                        free as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    None
                }
            } else {
                None
            };

            let mmproj_swap_path = if vision.is_none() && !no_vision {
                tracing::info!("1M/Tight-VRAM Vision Swap ENABLED (on-demand load/drop from {})", cli.mmproj.display());
                Some(cli.mmproj.clone())
            } else {
                None
            };

            // Advertise ONLY the single `--alias` on `GET /v1/models` (matches llama-server & enables
            // zero-config auto-binding in Castor and other OpenAI clients; `/v1/chat/completions` &
            // `/v1/messages` continue accepting any requested `model` string such as `qwen4-35b-a3b`).
            let aliases = vec![alias.clone()];
            let control_ids = chat::MuseControlIds::from_tokenizer(&tok);
            let sched = scheduler::spawn_scheduler(
                eng,
                drafter,
                vision,
                mmproj_swap_path,
                draft_swap_cfg,
                std::sync::Arc::new(tok),
                alias,
                mixed_batch,
            );
            let state = std::sync::Arc::new(server::AppState {
                sched,
                aliases,
                raw_turn_cache: std::sync::RwLock::new(chat::RawTurnCache::default()),
                control_ids,
            });
            let addr: std::net::SocketAddr = format!("{}:{}", host, port).parse()?;
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .enable_all()
                .build()?;
            rt.block_on(server::run_http_server(addr, state))?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lora_scaled_handles_windows_and_unix_paths() {
        let win = parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:0.85").unwrap();
        assert_eq!(win.path, PathBuf::from(r"D:\LLM\models\spellbreak.gguf"));
        assert!((win.scale - 0.85).abs() < 1e-6);

        let unix = parse_lora_scaled("/mnt/d/LLM/loras/unbound.gguf:1.25").unwrap();
        assert_eq!(unix.path, PathBuf::from("/mnt/d/LLM/loras/unbound.gguf"));
        assert!((unix.scale - 1.25).abs() < 1e-6);

        assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf").is_err());
        assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:abc").is_err());
        assert!(parse_lora_scaled(":1.0").is_err());
    }

    #[test]
    fn fpost_rope_cross_m_parity_tmp() {
        use crate::cuda::{DevBuf, Stream};
        use crate::ffi::*;
        use std::ffi::c_void;
        cuda::init_blocking_sync();
        let stream = Stream::new().unwrap();
        let mut s = 0x1234_ABCDu32;
        let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
        let d = 6656usize;
        let xm = 16usize;
        let delta_h: Vec<u16> = (0..xm * d).map(|_| half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits()).collect();
        let resid_h: Vec<u16> = (0..xm * d).map(|_| half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits()).collect();
        let pw_h: Vec<u16> = (0..d).map(|i| half::f16::from_f32(0.5 + (i % 7) as f32 * 0.1).to_bits()).collect();
        let nw_h: Vec<u16> = (0..d).map(|i| half::f16::from_f32(0.4 + (i % 5) as f32 * 0.12).to_bits()).collect();
        let delta = DevBuf::from_slice(&delta_h).unwrap();
        let pw = DevBuf::from_slice(&pw_h).unwrap();
        let nw = DevBuf::from_slice(&nw_h).unwrap();
        let mut outs_res = std::collections::HashMap::new();
        let mut outs_xq = std::collections::HashMap::new();
        for &m in &[1usize, 2, 16] {
            let m_pad = m.div_ceil(8) * 8;
            let res_in = DevBuf::from_slice(&resid_h[..m * d]).unwrap();
            let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
            let xs = DevBuf::alloc(1024 * 1024).unwrap();
            let sx = DevBuf::alloc(1024).unwrap();
            unsafe {
                glimmer_post_norm_add_rmsnorm_to_qe(
                    delta.ptr, pw.ptr, nw.ptr, res_in.ptr, std::ptr::null_mut(),
                    xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, m_pad as i32, 1e-8, 1e-5, 0, stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut rh = vec![0u16; m * d];
            res_in.copy_to_host(bytemuck::cast_slice_mut(&mut rh)).unwrap();
            outs_res.insert(m, rh[..d].to_vec());
            let mut xqb = vec![0u8; 16 * 1024 * 1024];
            xq.copy_to_host(&mut xqb).unwrap();
            outs_xq.insert(m, xqb);
            let mut sxh = vec![0f32; 1];
            sx.copy_to_host(bytemuck::cast_slice_mut(&mut sxh)).unwrap();
            println!("FPOST M={}: sx={:.8}", m, sxh[0]);
        }
        for &m in &[2usize, 16] {
            let rd = outs_res[&1].iter().zip(outs_res[&m].iter()).filter(|(a, b)| a != b).count();
            let ng = 26usize;
            let total_nt = m.div_ceil(8);
            let mut qd = 0usize;
            let a = &outs_xq[&1];
            let b = &outs_xq[&m];
            for g in 0..ng {
                for kc in 0..8usize { for c in 0..4usize {
                    let oa = (g * 32 + c * 8 + kc) * 8;
                    let ob = ((g * total_nt) * 256 + kc * 32 + c) * 8;
                    if a[oa..oa + 8] != b[ob..ob + 8] { qd += 1; }
                }}
            }
            println!("FPOST M=1 vs M={}: residual_row0_diffs={} xq_row0_lane_diffs={}", m, rd, qd);
        }
        // RoPE table + qk_norm_rope_kv_store_tab parity (row 0)
        {
            let n_layers = 1usize;
            let swa_bytes = 33 * n_layers * 34816;
            let swa_pool = DevBuf::alloc(swa_bytes).unwrap();
            let ptbl_h = [0i32; 16];
            let ptbl = DevBuf::from_slice(&ptbl_h).unwrap();
            let mut qkvg_h = vec![0u16; xm * 8704];
            for v in qkvg_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
            let qkvg = DevBuf::from_slice(&qkvg_h).unwrap();
            let qn_f: Vec<f32> = (0..128).map(|i| 0.7 + (i % 5) as f32 * 0.1).collect();
            let qn = DevBuf::from_slice(&qn_f).unwrap();
            let p = 300usize;
            let mut outs_q = std::collections::HashMap::new();
            let mut outs_kv = std::collections::HashMap::new();
            for &m in &[1usize, 16] {
                let rope_tab = DevBuf::alloc(m * 64 * 8).unwrap();
                let qbuf = DevBuf::alloc(m * 4096 * 2).unwrap();
                let meta: Vec<TokenMeta> = (0..m).map(|j| TokenMeta {
                    pos: (p + if j == 0 { 0 } else { j }) as i32,
                    kv_pos: (p + j) as i32,
                    kv_len: (p + m) as i32,
                    page_off: 0, swa_slot: 0,
                    tree_base_kv: if m == 1 { -1 } else { p as i32 },
                    tree_mask: 1u64,
                }).collect();
                let md = DevBuf::from_slice(&meta).unwrap();
                unsafe {
                    glimmer_precompute_rope(md.ptr, rope_tab.ptr, m as i32, 500000.0, stream.raw);
                    glimmer_qk_norm_rope_kv_store_tab(
                        qkvg.ptr as *const c_void, qn.as_ptr::<f32>(), qn.as_ptr::<f32>(), md.ptr as *const c_void, ptbl.as_ptr::<i32>(),
                        qbuf.ptr, swa_pool.ptr, m as i32, 2, 0, n_layers as i32,
                        500000.0, 1e-5, rope_tab.ptr as *const c_void, stream.raw,
                    );
                }
                stream.sync().unwrap();
                let mut qh = vec![0u16; m * 4096];
                qbuf.copy_to_host(bytemuck::cast_slice_mut(&mut qh)).unwrap();
                outs_q.insert(m, qh[..4096].to_vec());
                let mut kbb = vec![0u8; swa_bytes];
                swa_pool.copy_to_host(&mut kbb).unwrap();
                // key position p: ring_pos = p % (33*64); page, off; layer 0, head 0 first 128 bytes of K
                let ring_pos = p % (33 * 64);
                let pg = ring_pos / 64; let off = ring_pos % 64;
                let head_base = pg * n_layers * 34816;
                outs_kv.insert(m, kbb[head_base + off * 128..head_base + off * 128 + 128].to_vec());
                // K scale bytes and q buf
                let mut kvsc = kbb[head_base + 16384..head_base + 16384 + 8].to_vec();
                kvsc.extend_from_slice(&kbb[head_base + 16384 + 8..head_base + 16384 + 16]);
                outs_kv.get_mut(&m).unwrap().extend_from_slice(&kvsc);
            }
            let qd = outs_q[&1].iter().zip(outs_q[&16].iter()).filter(|(a, b)| a != b).count();
            let kd = outs_kv[&1].iter().zip(outs_kv[&16].iter()).filter(|(a, b)| a != b).count();
            println!("QKROPE row0: q_buf_diffs={} kv_slot_diffs={} (kvlen={})", qd, kd, outs_kv[&1].len());
        }
        // post_norm_add_rmsnorm_to_q8 cross-M parity
        {
            let pw_f: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
            let nw_f: Vec<f32> = (0..d).map(|i| 0.4 + (i % 5) as f32 * 0.12).collect();
            let pw = DevBuf::from_slice(&pw_f).unwrap();
            let nw = DevBuf::from_slice(&nw_f).unwrap();
            let mut outs_res = std::collections::HashMap::new();
            let mut outs_xq = std::collections::HashMap::new();
            let mut outs_rat = std::collections::HashMap::new();
            let mut outs_sc = std::collections::HashMap::new();
            for &m in &[1usize, 2, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let res_in = DevBuf::from_slice(&resid_h[..m * d]).unwrap();
                let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
                let ratios = DevBuf::alloc(1024 * 1024).unwrap();
                let scales = DevBuf::alloc(1024 * 1024).unwrap();
                let sums = DevBuf::alloc(4 * 1024 * 1024).unwrap();
                unsafe {
                    glimmer_post_norm_add_rmsnorm_to_q8(
                        delta.ptr as *const c_void, pw.as_ptr::<f32>(), nw.as_ptr::<f32>(),
                        res_in.ptr, std::ptr::null_mut(),
                        xq.ptr, ratios.as_mut_ptr::<f32>(), scales.as_mut_ptr::<f32>(), sums.ptr,
                        m as i32, m_pad as i32, 1e-8, 1e-5, 0, stream.raw,
                    );
                }
                stream.sync().unwrap();
                let mut rh = vec![0u16; m * d];
                res_in.copy_to_host(bytemuck::cast_slice_mut(&mut rh)).unwrap();
                outs_res.insert(m, rh[..d].to_vec());
                let mut xqb = vec![0u8; 16 * 1024 * 1024];
                xq.copy_to_host(&mut xqb).unwrap();
                outs_xq.insert(m, xqb);
                let mut rat = vec![0f32; 26 * m_pad];
                ratios.copy_to_host(bytemuck::cast_slice_mut(&mut rat)).unwrap();
                outs_rat.insert(m, rat);
                let mut sc = vec![0f32; m_pad];
                scales.copy_to_host(bytemuck::cast_slice_mut(&mut sc)).unwrap();
                outs_sc.insert(m, sc);
            }
            for &m in &[2usize, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let rd = outs_res[&1].iter().zip(outs_res[&m].iter()).filter(|(a, b)| a != b).count();
                let total_nt = m.div_ceil(8);
                let ng = 26usize;
                let a = &outs_xq[&1];
                let b = &outs_xq[&m];
                let mut qd = 0usize;
                for g in 0..ng {
                    for kc in 0..8usize { for c in 0..4usize {
                        let oa = (g * 32 + c * 8 + kc) * 8;
                        let ob = ((g * total_nt) * 256 + kc * 32 + c) * 8;
                        if a[oa..oa + 8] != b[ob..ob + 8] { qd += 1; }
                    }}
                }
                let mut ratd = 0usize;
                for g in 0..ng { if outs_rat[&1][g * 8].to_bits() != outs_rat[&m][g * m_pad].to_bits() { ratd += 1; } }
                let scd = (outs_sc[&1][0].to_bits() != outs_sc[&m][0].to_bits()) as usize;
                println!("FPOST_Q8 M=1 vs M={}: residual_row0_diffs={} xq_row0_lane_diffs={} ratio_diffs={} scale_diffs={}", m, rd, qd, ratd, scd);
            }
        }
        // logit_softcap_topk cross-rows parity
        {
            let nv = 202048usize;
            let rows = 16usize;
            let mut logits_h = vec![0u16; rows * nv];
            for r in 0..rows {
                for i in 0..nv {
                    // keep some near-ties
                    let v = if (i % 1000) == r { 5.0f32 } else { ((nxt() % 2000) as f32 / 1000.0) - 1.0 };
                    logits_h[r * nv + i] = half::f16::from_f32(v).to_bits();
                }
            }
            let logits = DevBuf::from_slice(&logits_h).unwrap();
            let tmp_ids = DevBuf::alloc(rows * 64 * 64 * 4).unwrap();
            let tmp_vals = DevBuf::alloc(rows * 64 * 64 * 4).unwrap();
            let topk_ids = DevBuf::alloc(rows * 64 * 4).unwrap();
            let topk_vals = DevBuf::alloc(rows * 64 * 4).unwrap();
            let mut outs = std::collections::HashMap::new();
            for &lr in &[1usize, 16] {
                unsafe {
                    glimmer_logit_softcap_topk(
                        logits.ptr as *const c_void, tmp_ids.as_mut_ptr::<i32>(), tmp_vals.as_mut_ptr::<f32>(),
                        std::ptr::null_mut(), std::ptr::null_mut(),
                        topk_ids.as_mut_ptr::<i32>(), topk_vals.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                        lr as i32, nv as i32, 64, 1.0f32, 20.0f32, stream.raw,
                    );
                }
                stream.sync().unwrap();
                let mut ids = vec![0i32; lr * 64];
                let mut vals = vec![0f32; lr * 64];
                topk_ids.copy_to_host(bytemuck::cast_slice_mut(&mut ids)).unwrap();
                topk_vals.copy_to_host(bytemuck::cast_slice_mut(&mut vals)).unwrap();
                outs.insert(lr, (ids[..64].to_vec(), vals[..64].to_vec()));
            }
            let (ida, va) = &outs[&1];
            let (idb, vb) = &outs[&16];
            let idd = ida.iter().zip(idb.iter()).filter(|(a, b)| a != b).count();
            let vd = va.iter().zip(vb.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            println!("TOPK row0 rows=1 vs rows=16: id_diffs={} val_bit_diffs={} top1=({},{:.6}) vs ({},{:.6})", idd, vd, ida[0], va[0], idb[0], vb[0]);
        }
    }

    #[test]
    fn attn_cross_m_parity_tmp() {
        use crate::cuda::{DevBuf, Stream};
        use crate::ffi::*;
        use std::ffi::c_void;
        cuda::init_blocking_sync();
        let stream = Stream::new().unwrap();
        unsafe { glimmer_attn_init(stream.raw); }
        let mut s = 0x9E37_79B9u32;
        let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
        let kq_scale = 1.0f32 / 128.0f32.sqrt();
        let n_layers = 1usize;
        // SWA pool: 33 pages * n_layers * 34816 B; global: 4 pages * n_layers * 40960 B
        let swa_bytes = 33 * n_layers * 34816;
        let glob_bytes = 4 * n_layers * 40960;
        let mut swa_h = vec![0u8; swa_bytes];
        for (i, b) in swa_h.iter_mut().enumerate() { *b = (if (i & 1) == 0 { 0x00 } else { 0x3C }) ^ (((nxt() & 0x0F) as u8) * ((i & 1) == 0) as u8); }
        let mut glob_h = vec![0u8; glob_bytes];
        for (i, b) in glob_h.iter_mut().enumerate() { *b = (if (i & 1) == 0 { 0x00 } else { 0x3C }) ^ (((nxt() & 0x0F) as u8) * ((i & 1) == 0) as u8); }
        let swa_pool = DevBuf::from_slice(&swa_h).unwrap();
        let glob_pool = DevBuf::from_slice(&glob_h).unwrap();
        let ptbl_h = [0i32, 1, 2, 3];
        let ptbl = DevBuf::from_slice(&ptbl_h).unwrap();
        // Q buffer for up to 16 rows
        let mq = 16usize;
        let mut q_h = vec![0u16; mq * 32 * 128];
        for v in q_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
        let q_dev = DevBuf::from_slice(&q_h).unwrap();
        let part_o = DevBuf::alloc(64 * 32 * 32 * 128 * 4).unwrap();
        let part_l = DevBuf::alloc(64 * 32 * 32 * 4).unwrap();
        let mut qkvg_h = vec![0u16; mq * 8704];
        for v in qkvg_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
        let qkvg = DevBuf::from_slice(&qkvg_h).unwrap();
        let xq_raw = DevBuf::alloc(64 * 1024 * 1024).unwrap();
        let xs_raw = DevBuf::alloc(4 * 1024 * 1024).unwrap();
        let sx_raw = DevBuf::alloc(1024 * 4).unwrap();
        let xq_tr = DevBuf::alloc(64 * 1024 * 1024).unwrap();
        let xs_tr = DevBuf::alloc(4 * 1024 * 1024).unwrap();
        let sx_tr = DevBuf::alloc(1024 * 4).unwrap();
        let out_raw = DevBuf::alloc(4096 * 2).unwrap();
        let out_tree = DevBuf::alloc(mq * 4096 * 2).unwrap();
        for &is_swa in &[1i32, 0i32] {
            for &(p, kv_raw, kv_tree, maxkv_raw, maxkv_tree) in &[
                (300usize, 301usize, 316usize, 301usize, 316usize),
                (69usize, 70usize, 85usize, 256usize, 256usize),
                (70usize, 71usize, 86usize, 256usize, 256usize),
                (300usize, 301usize, 316usize, 256usize, 256usize),
            ] {
                let pool_ptr = if is_swa == 1 { swa_pool.ptr } else { glob_pool.ptr };
                let raw_meta = [TokenMeta {
                    pos: p as i32, kv_pos: p as i32, kv_len: kv_raw as i32,
                    page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
                }];
                let mut tree_meta: Vec<TokenMeta> = Vec::new();
                for j in 0..mq {
                    tree_meta.push(TokenMeta {
                        pos: p as i32, kv_pos: (p + j) as i32, kv_len: kv_tree as i32,
                        page_off: 0, swa_slot: 0, tree_base_kv: p as i32,
                        tree_mask: 1u64,
                    });
                }
                let rm = DevBuf::from_slice(&raw_meta).unwrap();
                let tm = DevBuf::from_slice(&tree_meta).unwrap();
                unsafe {
                    glimmer_paged_attn(
                        q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), rm.ptr as *const c_void,
                        part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                        0, 0, 1, out_raw.ptr,
                        1, maxkv_raw as i32, 64, is_swa, 0, n_layers as i32, kq_scale, stream.raw,
                    );
                    glimmer_paged_attn(
                        q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), tm.ptr as *const c_void,
                        part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                        0, 0, 16, out_tree.ptr,
                        mq as i32, maxkv_tree as i32, 64, is_swa, 0, n_layers as i32, kq_scale, stream.raw,
                    );
                }
                stream.sync().unwrap();
                let mut a = vec![0u16; 4096];
                let mut b = vec![0u16; mq * 4096];
                out_raw.copy_to_host(bytemuck::cast_slice_mut(&mut a)).unwrap();
                out_tree.copy_to_host(bytemuck::cast_slice_mut(&mut b)).unwrap();
                let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                let maxd = a.iter().zip(b.iter()).map(|(&x, &y)| (half::f16::from_bits(x).to_f32() - half::f16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("ATTN is_swa={} p={} maxkv=({},{}): raw M=1 vs tree M=16 row0 bit-diffs={} max_abs_diff={:.6}", is_swa, p, maxkv_raw, maxkv_tree, diffs, maxd);
                // Also compare gate_qe quantized activations for row 0
                unsafe {
                    glimmer_paged_attn_gate_qe(
                        q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), rm.ptr as *const c_void,
                        part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                        0, 0, 1, out_raw.ptr,
                        qkvg.ptr as *const c_void, xq_raw.ptr, xs_raw.ptr, sx_raw.as_mut_ptr::<f32>(),
                        1, 8, maxkv_raw as i32, 64, is_swa, 0, n_layers as i32, kq_scale, stream.raw,
                    );
                    glimmer_paged_attn_gate_qe(
                        q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), tm.ptr as *const c_void,
                        part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                        0, 0, 16, out_tree.ptr,
                        qkvg.ptr as *const c_void, xq_tr.ptr, xs_tr.ptr, sx_tr.as_mut_ptr::<f32>(),
                        mq as i32, mq as i32, maxkv_tree as i32, 64, is_swa, 0, n_layers as i32, kq_scale, stream.raw,
                    );
                }
                stream.sync().unwrap();
                let mut sx_a = vec![0f32; 1]; let mut sx_b = vec![0f32; 1];
                sx_raw.copy_to_host(bytemuck::cast_slice_mut(&mut sx_a)).unwrap();
                sx_tr.copy_to_host(bytemuck::cast_slice_mut(&mut sx_b)).unwrap();
                let ng = 16usize; // K=4096 => 16 groups
                let mut xs_a = vec![0f32; ng * 8]; let mut xs_b = vec![0f32; ng * 16];
                xs_raw.copy_to_host(bytemuck::cast_slice_mut(&mut xs_a)).unwrap();
                xs_tr.copy_to_host(bytemuck::cast_slice_mut(&mut xs_b)).unwrap();
                let xs_diff = (0..ng).filter(|&g| xs_a[g * 8].to_bits() != xs_b[g * 16].to_bits()).count();
                let mut xa = vec![0u64; ng * 4 * 8]; let mut xb = vec![0u64; ng * 4 * 8];
                let mut ra = vec![0u64; ng * 32 * 4]; let mut rb = vec![0u64; ng * 32 * 4];
                // Read raw memory for the uint2 slots needed: easiest copy full buffer slices
                let mut buf_a = vec![0u8; 16 * 1024 * 1024];
                let mut buf_b = vec![0u8; 16 * 1024 * 1024];
                let _ = (&mut xa, &mut xb, &mut ra, &mut rb);
                xq_raw.copy_to_host(&mut buf_a).unwrap();
                xq_tr.copy_to_host(&mut buf_b).unwrap();
                let mut q_diffs = 0usize;
                for g in 0..ng {
                    for kc in 0..8usize {
                        for c in 0..4usize {
                            let off_a = (g * 32 + c * 8 + kc) * 8;
                            let off_b = ((g * 2) * 256 + kc * 32 + c) * 8;
                            if buf_a[off_a..off_a + 8] != buf_b[off_b..off_b + 8] { q_diffs += 1; }
                        }
                    }
                }
                println!("GATE_QE is_swa={} p={}: sx_diff={} xs_group_diffs={}/{} q_lane_diffs={}", is_swa, p, (sx_a[0].to_bits() != sx_b[0].to_bits()) as u32, xs_diff, ng, q_diffs);
            }
        }
    }

    #[test]
    fn qe_glu_split_lora_parity() {
        use crate::cuda::{DevBuf, Stream};
        use crate::ffi::*;
        use crate::weights::{pack_q4k_glu_to_qe, pack_q4k_stacked_to_qe};
        use half::f16;
        cuda::init_blocking_sync();
        let stream = Stream::new().unwrap();
        let mut s = 0x2468_ACE1u32;
        let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
        fn make_q4k(rows: usize, cols: usize, nxt: &mut impl FnMut() -> u32) -> Vec<u8> {
            let ng = cols / 256;
            let mut raw = vec![0u8; rows * ng * 144];
            for r in 0..rows {
                for g in 0..ng {
                    let off = (r * ng + g) * 144;
                    let d = f16::from_f32(0.005 + 0.002 * ((r + g) % 5) as f32);
                    let dmin = f16::from_f32(0.01 + 0.002 * ((r * 3 + g) % 4) as f32);
                    let sc0: u8 = 5 + ((r + g * 2) % 10) as u8;
                    let m0: u8 = 3 + ((r * 2 + g) % 9) as u8;
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                    for i in 0..4 {
                        raw[off + 4 + i] = sc0 & 63;
                        raw[off + 8 + i] = m0 & 63;
                        raw[off + 12 + i] = (sc0 & 15) | ((m0 & 15) << 4);
                    }
                    for c in 0..4 {
                        for i in 0..32 {
                            let qlo = (nxt() & 15) as u8;
                            let qhi = (nxt() & 15) as u8;
                            raw[off + 16 + c * 32 + i] = qlo | (qhi << 4);
                        }
                    }
                }
            }
            raw
        }
        let cols = 512usize;
        let n_ff = 160usize; // total_rows=320 divisible by 16, n_tiles=20
        let raw_g = make_q4k(n_ff, cols, &mut nxt);
        let raw_u = make_q4k(n_ff, cols, &mut nxt);
        let mat_split = pack_q4k_glu_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols).unwrap();
        let mat_std = pack_q4k_stacked_to_qe(&[(&raw_g, n_ff), (&raw_u, n_ff)], cols).unwrap();
        let xm = 8usize;
        let x_h: Vec<u16> = (0..xm * cols)
            .map(|i| f16::from_f32((((i * 17 + 3) % 1000) as f32 / 500.0) - 1.0).to_bits())
            .collect();
        let rank = 4usize;
        let a_g: Vec<u16> = (0..rank * cols).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 4000.0) - 0.125).to_bits()).collect();
        let a_u: Vec<u16> = (0..rank * cols).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 4000.0) - 0.125).to_bits()).collect();
        let b_g: Vec<u16> = (0..n_ff * rank).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 2000.0) - 0.25).to_bits()).collect();
        let b_u: Vec<u16> = (0..n_ff * rank).map(|_| f16::from_f32(((nxt() % 1000) as f32 / 2000.0) - 0.25).to_bits()).collect();
        let a_g_d = DevBuf::from_slice(&a_g).unwrap();
        let a_u_d = DevBuf::from_slice(&a_u).unwrap();
        let b_g_d = DevBuf::from_slice(&b_g).unwrap();
        let b_u_d = DevBuf::from_slice(&b_u).unwrap();
        let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
        let xs = DevBuf::alloc(2 * 1024 * 1024).unwrap();
        let sx = DevBuf::alloc(1024 * 4).unwrap();
        for &m in &[1usize, 2, 16, 128] {
            let m_pad = m.div_ceil(8) * 8;
            let mut tmp = vec![0u16; m * cols];
            for t in 0..m {
                let src = t.min(xm - 1);
                tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_h[src * cols..(src + 1) * cols]);
            }
            let xd = DevBuf::from_slice(&tmp).unwrap();
            let hbuf = DevBuf::alloc(m * rank * 4).unwrap();
            let y_split = DevBuf::alloc(m * 2 * n_ff * 2).unwrap();
            let y_std = DevBuf::alloc(m * 2 * n_ff * 2).unwrap();
            unsafe {
                glimmer_quant_half_to_qe(xd.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, cols as i32, m_pad as i32, stream.raw);
                glimmer_q4tcqe_matmul_glu_split(
                    mat_split.w.ptr, mat_split.os.ptr, mat_split.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(),
                    y_split.ptr, m as i32, (2 * n_ff) as i32, cols as i32, m_pad as i32, stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat_std.w.ptr, mat_std.os.ptr, mat_std.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(),
                    y_std.ptr, m as i32, (2 * n_ff) as i32, cols as i32, m_pad as i32, stream.raw,
                );
                for (y, apply_lora) in [(y_split.ptr, true), (y_std.ptr, true)] {
                    let _ = apply_lora;
                    glimmer_lora_a_proj(a_g_d.ptr, xd.ptr, hbuf.as_mut_ptr::<f32>(), m as i32, rank as i32, cols as i32, stream.raw);
                    glimmer_lora_b_add(b_g_d.ptr, hbuf.as_ptr::<f32>(), y, m as i32, n_ff as i32, rank as i32, (2 * n_ff) as i32, 0, 1.0, stream.raw);
                    glimmer_lora_a_proj(a_u_d.ptr, xd.ptr, hbuf.as_mut_ptr::<f32>(), m as i32, rank as i32, cols as i32, stream.raw);
                    glimmer_lora_b_add(b_u_d.ptr, hbuf.as_ptr::<f32>(), y, m as i32, n_ff as i32, rank as i32, (2 * n_ff) as i32, n_ff as i32, 1.0, stream.raw);
                }
            }
            stream.sync().unwrap();
            let mut a = vec![0u16; m * 2 * n_ff];
            let mut b = vec![0u16; m * 2 * n_ff];
            y_split.copy_to_host(bytemuck::cast_slice_mut(&mut a)).unwrap();
            y_std.copy_to_host(bytemuck::cast_slice_mut(&mut b)).unwrap();
            let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            let max_err = a.iter().zip(b.iter()).map(|(&x, &y)| {
                (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()
            }).fold(0.0f32, f32::max);
            assert!(
                max_err <= 0.125,
                "split vs non-interleaved QE+LoRA parity mismatch at M={}: max_err={} diffs={}",
                m, max_err, diffs
            );
            println!("QE_GLU_SPLIT_LORA_PARITY M={}: max_err={:.5} half_diffs={} [PASS]", m, max_err, diffs);
        }
    }

    #[test]
    fn qe_cross_m_bitwise_parity_tmp() {
        use crate::cuda::{DevBuf, Stream};
        use crate::ffi::*;
        use crate::weights::{pack_q4k_glu_to_qe, pack_q4k_stacked_to_qe};
        use half::f16;
        cuda::init_blocking_sync();
        let stream = Stream::new().unwrap();
        unsafe { glimmer_q4tcqe_init(stream.raw); }
        let mut s = 0x1234_5678u32;
        let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
        fn make_q4k(rows: usize, cols: usize, nxt: &mut impl FnMut() -> u32) -> Vec<u8> {
            let ng = cols / 256;
            let mut raw = vec![0u8; rows * ng * 144];
            for r in 0..rows {
                for g in 0..ng {
                    let off = (r * ng + g) * 144;
                    let d = f16::from_f32(0.005 + 0.002 * ((r + g) % 5) as f32);
                    let dmin = f16::from_f32(0.01 + 0.002 * ((r * 3 + g) % 4) as f32);
                    let sc0: u8 = 5 + ((r + g * 2) % 10) as u8;
                    let m0: u8 = 3 + ((r * 2 + g) % 9) as u8;
                    raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                    for i in 0..4 { raw[off + 4 + i] = sc0 & 63; raw[off + 8 + i] = m0 & 63; raw[off + 12 + i] = (sc0 & 15) | ((m0 & 15) << 4); }
                    for c in 0..4 {
                        for i in 0..32 {
                            let qlo = (nxt() & 15) as u8;
                            let qhi = (nxt() & 15) as u8;
                            raw[off + 16 + c * 32 + i] = qlo | (qhi << 4);
                        }
                    }
                }
            }
            raw
        }
        for &(rows, cols) in &[(6656usize, 19968usize), (10240usize, 6656usize)] {
            let raw = make_q4k(rows, cols, &mut nxt);
            let mat = pack_q4k_stacked_to_qe(&[(&raw, rows)], cols).unwrap();
            let xm = 16usize;
            let mut x_host = vec![0u16; xm * cols];
            for t in 0..xm {
                for k in 0..cols {
                    let v = (((t * 31 + k * 17) % 1000) as f32 / 500.0) - 1.0;
                    x_host[t * cols + k] = f16::from_f32(v).to_bits();
                }
            }
            let xq = DevBuf::alloc(64 * 1024 * 1024).unwrap();
            let xs = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            let sx = DevBuf::alloc(1024 * 4).unwrap();
            let mut outs = std::collections::HashMap::new();
            for &m in &[1usize, 2, 4, 8, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let mut tmp = vec![0u16; m * cols];
                for t in 0..m {
                    let src = t.min(xm - 1);
                    tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_host[src * cols..(src + 1) * cols]);
                }
                let xd = DevBuf::from_slice(&tmp).unwrap();
                let y = DevBuf::alloc(m * rows * 2).unwrap();
                unsafe {
                    glimmer_quant_half_to_qe(xd.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, cols as i32, m_pad as i32, stream.raw);
                    glimmer_q4tcqe_matmul(mat.w.ptr, mat.os.ptr, mat.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(), y.ptr, m as i32, rows as i32, cols as i32, m_pad as i32, stream.raw);
                }
                stream.sync().unwrap();
                let mut yb = vec![0u16; m * rows];
                y.copy_to_host(bytemuck::cast_slice_mut(&mut yb)).unwrap();
                outs.insert(m, yb[..rows].to_vec());
            }
            for &m in &[2usize, 4, 8, 16] {
                let a = &outs[&1];
                let b = &outs[&m];
                let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                let maxd = a.iter().zip(b.iter()).map(|(&x, &y)| {
                    (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()
                }).fold(0.0f32, f32::max);
                println!("QE non-glu {}x{}: M=1 vs M={} bit-diffs={} max_abs_diff={:.6}", rows, cols, m, diffs, maxd);
            }
        }
        {
            let rows = 10240usize;
            let cols = 6656usize;
            let raw_g = make_q4k(rows / 2, cols, &mut nxt);
            let raw_u = make_q4k(rows / 2, cols, &mut nxt);
            let mat = pack_q4k_glu_to_qe(&[(&raw_g, rows / 2), (&raw_u, rows / 2)], cols).unwrap();
            let xm = 16usize;
            let mut x_host = vec![0u16; xm * cols];
            for t in 0..xm {
                for k in 0..cols {
                    let v = (((t * 37 + k * 23) % 1000) as f32 / 500.0) - 1.0;
                    x_host[t * cols + k] = f16::from_f32(v).to_bits();
                }
            }
            let xq = DevBuf::alloc(64 * 1024 * 1024).unwrap();
            let xs = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            let sx = DevBuf::alloc(1024 * 4).unwrap();
            let n_ff = rows / 2;
            let mut outs = std::collections::HashMap::new();
            for &m in &[1usize, 2, 4, 8, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let mut tmp = vec![0u16; m * cols];
                for t in 0..m {
                    let src = t.min(xm - 1);
                    tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_host[src * cols..(src + 1) * cols]);
                }
                let xd = DevBuf::from_slice(&tmp).unwrap();
                let y = DevBuf::alloc(m * n_ff * 2).unwrap();
                unsafe {
                    glimmer_quant_half_to_qe(xd.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, cols as i32, m_pad as i32, stream.raw);
                    glimmer_q4tcqe_matmul_glu(mat.w.ptr, mat.os.ptr, mat.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(), y.ptr, m as i32, rows as i32, cols as i32, m_pad as i32, stream.raw);
                }
                stream.sync().unwrap();
                let mut yb = vec![0u16; m * n_ff];
                y.copy_to_host(bytemuck::cast_slice_mut(&mut yb)).unwrap();
                outs.insert(m, yb[..n_ff].to_vec());
            }
            for &m in &[2usize, 4, 8, 16] {
                let a = &outs[&1];
                let b = &outs[&m];
                let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
                let maxd = a.iter().zip(b.iter()).map(|(&x, &y)| {
                    (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()
                }).fold(0.0f32, f32::max);
                println!("QE GLU {}x{}: M=1 vs M={} bit-diffs={} max_abs_diff={:.6}", rows, cols, m, diffs, maxd);
            }
        }
        // Norm+quant cross-M: rmsnorm_to_qe -> q4tcqe_matmul
        {
            let rows = 6656usize;
            let cols = 19968usize;
            let raw = make_q4k(rows, cols, &mut nxt);
            let mat = pack_q4k_stacked_to_qe(&[(&raw, rows)], cols).unwrap();
            let xm = 16usize;
            let x_host: Vec<u16> = (0..xm * cols)
                .map(|i| f16::from_f32((((i * 13 + 7) % 1000) as f32 / 500.0) - 1.0).to_bits())
                .collect();
            let nw_f16: Vec<u16> = (0..cols).map(|i| f16::from_f32(0.5 + (i % 7) as f32 * 0.15).to_bits()).collect();
            let xq = DevBuf::alloc(64 * 1024 * 1024).unwrap();
            let xs = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            let sx = DevBuf::alloc(1024 * 4).unwrap();
            let mut outs = std::collections::HashMap::new();
            for &m in &[1usize, 2, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let mut tmp = vec![0u16; m * cols];
                for t in 0..m { tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_host[(t.min(xm - 1)) * cols..(t.min(xm - 1) + 1) * cols]); }
                let xd = DevBuf::from_slice(&tmp).unwrap();
                let nw = DevBuf::from_slice(&nw_f16).unwrap();
                let y = DevBuf::alloc(m * rows * 2).unwrap();
                unsafe {
                    glimmer_rmsnorm_to_qe(xd.ptr, nw.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, m_pad as i32, 1e-5, stream.raw);
                    glimmer_q4tcqe_matmul(mat.w.ptr, mat.os.ptr, mat.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(), y.ptr, m as i32, rows as i32, cols as i32, m_pad as i32, stream.raw);
                }
                stream.sync().unwrap();
                let mut yb = vec![0u16; m * rows];
                y.copy_to_host(bytemuck::cast_slice_mut(&mut yb)).unwrap();
                outs.insert(m, yb[..rows].to_vec());
            }
            for &m in &[2usize, 16] {
                let diffs = outs[&1].iter().zip(outs[&m].iter()).filter(|(x, y)| x != y).count();
                let maxd = outs[&1].iter().zip(outs[&m].iter()).map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("RMSNORM_QE->MM {}x{}: M=1 vs M={} bit-diffs={} max_abs_diff={:.6}", rows, cols, m, diffs, maxd);
            }
        }
        // gated_to_qe -> q4tcqe_matmul cross-M
        {
            let rows = 6656usize;
            let cols = 19968usize;
            let raw = make_q4k(rows, cols, &mut nxt);
            let mat = pack_q4k_stacked_to_qe(&[(&raw, rows)], cols).unwrap();
            let xm = 16usize;
            let gated_host: Vec<u16> = (0..xm * cols)
                .map(|i| f16::from_f32((((i * 29 + 11) % 1000) as f32 / 500.0) - 1.0).to_bits())
                .collect();
            let xq = DevBuf::alloc(64 * 1024 * 1024).unwrap();
            let xs = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            let sx = DevBuf::alloc(1024 * 4).unwrap();
            let mut outs = std::collections::HashMap::new();
            for &m in &[1usize, 2, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let mut tmp = vec![0u16; m * cols];
                for t in 0..m { tmp[t * cols..(t + 1) * cols].copy_from_slice(&gated_host[(t.min(xm - 1)) * cols..(t.min(xm - 1) + 1) * cols]); }
                let xd = DevBuf::from_slice(&tmp).unwrap();
                let y = DevBuf::alloc(m * rows * 2).unwrap();
                unsafe {
                    glimmer_swiglu_gated_to_qe(xd.ptr, xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, m_pad as i32, stream.raw);
                    glimmer_q4tcqe_matmul(mat.w.ptr, mat.os.ptr, mat.grid.ptr, xq.ptr, xs.ptr, sx.as_ptr(), y.ptr, m as i32, rows as i32, cols as i32, m_pad as i32, stream.raw);
                }
                stream.sync().unwrap();
                let mut yb = vec![0u16; m * rows];
                y.copy_to_host(bytemuck::cast_slice_mut(&mut yb)).unwrap();
                outs.insert(m, yb[..rows].to_vec());
            }
            for &m in &[2usize, 16] {
                let diffs = outs[&1].iter().zip(outs[&m].iter()).filter(|(x, y)| x != y).count();
                let maxd = outs[&1].iter().zip(outs[&m].iter()).map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("GATED_QE->MM {}x{}: M=1 vs M={} bit-diffs={} max_abs_diff={:.6}", rows, cols, m, diffs, maxd);
            }
        }
        // Legacy Q4TC (lm_head path) cross-M
        {
            use crate::weights::pack_q4k_stacked_to_tc;
            let rows = 10240usize;
            let cols = 6656usize;
            let raw = make_q4k(rows, cols, &mut nxt);
            let mat = pack_q4k_stacked_to_tc(&[(&raw, rows)], cols).unwrap();
            let xm = 16usize;
            let x_host: Vec<u16> = (0..xm * cols)
                .map(|i| f16::from_f32((((i * 19 + 5) % 1000) as f32 / 500.0) - 1.0).to_bits())
                .collect();
            let nw: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.15).collect();
            let nwdev = DevBuf::from_slice(&nw).unwrap();
            let xq = DevBuf::alloc(64 * 1024 * 1024).unwrap();
            let ratios = DevBuf::alloc(8 * 1024 * 1024).unwrap();
            let scales = DevBuf::alloc(1024 * 1024).unwrap();
            let sums = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            let mut outs = std::collections::HashMap::new();
            for &m in &[1usize, 2, 16] {
                let m_pad = m.div_ceil(8) * 8;
                let mut tmp = vec![0u16; m * cols];
                for t in 0..m { tmp[t * cols..(t + 1) * cols].copy_from_slice(&x_host[(t.min(xm - 1)) * cols..(t.min(xm - 1) + 1) * cols]); }
                let xd = DevBuf::from_slice(&tmp).unwrap();
                let y = DevBuf::alloc(m * rows * 2).unwrap();
                unsafe {
                    glimmer_rmsnorm_to_q8(xd.ptr, nwdev.as_ptr(), xq.ptr, ratios.as_mut_ptr(), scales.as_mut_ptr(), sums.ptr, m as i32, m_pad as i32, 1e-5, stream.raw);
                    glimmer_q4tc_matmul(mat.w.ptr, mat.s.ptr, mat.z.ptr, xq.ptr, ratios.as_ptr(), scales.as_ptr(), sums.ptr, y.ptr, m as i32, rows as i32, cols as i32, mat.slabs as i32, mat.groups_per_slab as i32, m_pad as i32, stream.raw);
                }
                stream.sync().unwrap();
                let mut yb = vec![0u16; m * rows];
                y.copy_to_host(bytemuck::cast_slice_mut(&mut yb)).unwrap();
                outs.insert(m, yb[..rows].to_vec());
            }
            for &m in &[2usize, 16] {
                let diffs = outs[&1].iter().zip(outs[&m].iter()).filter(|(x, y)| x != y).count();
                let maxd = outs[&1].iter().zip(outs[&m].iter()).map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
                println!("LEGACY_Q4TC {}x{}: M=1 vs M={} bit-diffs={} max_abs_diff={:.6}", rows, cols, m, diffs, maxd);
            }
        }
    }
}
