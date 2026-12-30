#![allow(clippy::too_many_arguments)] // CUDA launch wrappers mirror kernel argument lists 1:1.

mod chat;
mod cli;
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
mod spec_grow;
mod tokenizer;
mod video;
mod vision;
mod weights;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use config::ModelConfig;
use engine::{resolve_min_free_vram_mib, GlimmerEngine, ModelBackend, SwaKvType};
use gguf::GgufFile;
use std::path::PathBuf;
use tokenizer::Tokenizer;
use weights::{LoraSpec, TargetLora};

#[derive(Parser)]
#[command(name = "glimmer-forge", about = "Glimmer Forge — High-throughput native Rust + CUDA inference engine for Muse Glimmer 1.5 30B")]
struct Cli {
    /// Target GGUF (Q4_K, UD-Q4_K_XL, or ISTA IQ3_XXS).
    #[arg(long, env = "GLIMMER_MODEL", help_heading = "Core")]
    model: Option<PathBuf>,

    /// DFlash-2 drafter GGUF.
    #[arg(long, env = "GLIMMER_DRAFT", help_heading = "Core")]
    draft: Option<PathBuf>,

    /// Vision projector GGUF.
    #[arg(long, env = "GLIMMER_MMPROJ", help_heading = "Core")]
    mmproj: Option<PathBuf>,

    /// LoRA adapter GGUF (repeatable).
    #[arg(long, env = "GLIMMER_LORA", help_heading = "LoRA")]
    lora: Vec<PathBuf>,

    /// Shared scale for `--lora` flags.
    #[arg(long, default_value_t = 1.0, help_heading = "LoRA")]
    lora_scale: f32,

    /// Per-adapter `<path>:<scale>` (repeatable).
    #[arg(long, help_heading = "LoRA")]
    lora_scaled: Vec<String>,

    /// Unified global KV capacity in tokens.
    #[arg(long, default_value_t = 131072, help_heading = "Core")]
    max_ctx: usize,

    /// Max concurrent SWA sequence slots.
    #[arg(long, default_value_t = 8, help_heading = "Core")]
    max_slots: usize,

    /// Max prefill chunk (tokens) per step. The 6144 default keeps the
    /// M=2048 `bench`/`selftest` coverage that gates on `max_batch >= 2048`;
    /// serving recipes pass `--max-batch 1024` explicitly.
    #[arg(long, default_value_t = 6144, help_heading = "Core")]
    max_batch: usize,

    /// SWA KV quantization: q8_0 (default) or q4_1 (20,480 B/layer/64-token
    /// page vs 34,816 B for q8_0; same 320 B/layer/token rate as global Q4_1).
    #[arg(long, value_name = "TYPE", default_value = "q8_0", help_heading = "Core")]
    swa_kv_type: SwaKvType,

    /// Minimum joint draft probability.
    #[arg(long, env = "GLIMMER_DRAFT_MIN_JOINT_P", default_value_t = 0.0, help_heading = "Advanced")]
    draft_min_joint_p: f32,

    /// Minimum free VRAM (MiB) required after weights, KV, and scratch
    /// allocation; 0 disables the check. Overrides
    /// GLIMMER_MIN_FREE_VRAM_MIB. Defaults to 512 MiB on Windows and
    /// 256 MiB on other platforms.
    #[arg(long, value_name = "MIB", help_heading = "Advanced")]
    min_free_vram_mib: Option<usize>,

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
    Serve(cli::ServeArgs),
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
    // Resolve before loading the model so an invalid
    // GLIMMER_MIN_FREE_VRAM_MIB fails fast; the CLI flag strictly
    // overrides the environment variable.
    let min_free_vram_mib = resolve_min_free_vram_mib(cli.min_free_vram_mib)?;
    let model_path = cli.model.clone().ok_or_else(|| {
        anyhow::anyhow!("missing required model path: pass --model <PATH> or set GLIMMER_MODEL")
    })?;
    if !model_path.exists() {
        bail!("model GGUF not found at {}", model_path.display());
    }
    match &cli.cmd {
        Cmd::Serve(args) => {
            cli::validate_serve_args(args, cli.draft.as_deref(), cli.mmproj.as_deref())?;
        }
        Cmd::SpecBench { .. } => {
            let Some(ref p) = cli.draft else {
                bail!("missing required drafter path: pass --draft <PATH> or set GLIMMER_DRAFT");
            };
            if !p.exists() {
                bail!("DFlash-2 drafter GGUF not found at {}", p.display());
            }
        }
        Cmd::VisionTest { .. } => {
            let Some(ref p) = cli.mmproj else {
                bail!("missing required mmproj path: pass --mmproj <PATH> or set GLIMMER_MMPROJ");
            };
            if !p.exists() {
                bail!("mmproj GGUF not found at {}", p.display());
            }
        }
        Cmd::Selftest | Cmd::Bench | Cmd::Generate { .. } | Cmd::LongCtxBench { .. } => {}
    }

    spec::init_draft_min_joint_p(cli.draft_min_joint_p)?;
    spec::init_ze_beta()?;
    cuda::init_blocking_sync();
    tracing::info!("Opening GGUF: {}", model_path.display());
    let (cfg, tok, backend) = {
        let gguf = GgufFile::open(&model_path, true)?;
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
    // Disk-KV fingerprint: only when --kv-cache-dir is set (zero extra file
    // I/O otherwise). Computed before TargetLora::load, from the GGUF
    // layout fields available pre-engine: global/SWA layer counts derive
    // from cfg.swa_pattern exactly as PagedKvPool::new counts them.
    let kv_disk_fingerprint: Option<u128> = match &cli.cmd {
        Cmd::Serve(args) if args.kv_cache_dir.is_some() => {
            let swa_kv_type_str = match cli.swa_kv_type {
                SwaKvType::Q8_0 => "q8_0",
                SwaKvType::Q4_1 => "q4_1",
            };
            let lora_fingerprints: Vec<(String, f32)> = lora_specs
                .iter()
                .map(|spec| {
                    (
                        spec.path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_else(|| spec.path.to_string_lossy().into_owned()),
                        spec.scale,
                    )
                })
                .collect();
            Some(crate::radix::compute_layout_fingerprint(
                &crate::radix::LayoutFingerprintInputs {
                    model_path: &model_path,
                    n_global_layers: cfg.swa_pattern.iter().filter(|&&is_swa| !is_swa).count(),
                    n_swa_layers: cfg.swa_pattern.iter().filter(|&&is_swa| is_swa).count(),
                    swa_kv_type: swa_kv_type_str,
                    swa_window: cfg.swa_window,
                    loras: &lora_fingerprints,
                },
            )?)
        }
        _ => None,
    };
    let lora = TargetLora::load(&lora_specs, &cfg, cli.max_batch)?;
    let mut eng = GlimmerEngine::new_with_lora(
        backend,
        lora,
        cli.max_ctx,
        cli.max_slots,
        cli.max_batch,
        cli.swa_kv_type,
        min_free_vram_mib,
    )?;
    // Clone the paths the Serve runner needs before `cli.cmd` is moved by the match.
    let serve_draft = cli.draft.clone();
    let serve_mmproj = cli.mmproj.clone();
    let serve_max_slots = cli.max_slots;

    match cli.cmd {
        Cmd::Selftest => {
            selftest::run_selftest(&mut eng)?;
        }
        Cmd::Bench => {
            eng.run_fast_roi_bench()?;
        }
        Cmd::Generate { prompt, max_tokens, chat } => {
            cli::run_generate(&mut eng, &cfg, &tok, &prompt, max_tokens, chat)?;
        }
        Cmd::SpecBench { temp, seed, max_tokens } => {
            let draft_path = serve_draft.as_deref().expect("validated before model load");
            cli::run_spec_bench(&mut eng, &tok, draft_path, temp, seed, max_tokens)?;
        }
        Cmd::LongCtxBench { ctx_len, test_radix } => {
            cli::run_long_ctx_bench(&mut eng, &cfg, &tok, ctx_len, test_radix)?;
        }
        Cmd::VisionTest { image, prompt, max_pixels, max_tokens } => {
            let mmproj_path = serve_mmproj.as_deref().expect("validated before model load");
            cli::run_vision_test(&mut eng, &cfg, &tok, mmproj_path, &image, &prompt, max_pixels, max_tokens)?;
        }
        Cmd::Serve(args) => {
            cli::run_serve(
                eng,
                tok,
                serve_draft,
                serve_mmproj,
                serve_max_slots,
                args,
                kv_disk_fingerprint,
            )?;
        }
    }

    Ok(())
}
