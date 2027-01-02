#![allow(clippy::too_many_arguments)] // CUDA launch wrappers mirror kernel argument lists 1:1.
#![recursion_limit = "256"]

mod answer_reserve;
mod chat;
mod cli;
mod config;
mod cuda;
mod diagnostics;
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
#[cfg(test)]
mod brutal_tests;
#[cfg(test)]
mod test_capture;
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
use weights::{LoraSpec, ResidualProjection, TargetLora};

/// Serving-profile preset (`--profile p1|p2|p3`). Presets fill only
/// sizing flags the user did not set explicitly; explicit flags win.
/// Canonical values reconcile README.md / docs/SERVING_PROFILES.md
/// (P1 `--max-slots 64`, P2 `--max-batch 2048` / `--mixed-batch 512`,
/// P1/P2 `--swa-kv-type q4_1`) over the 8-slot / 192 launchers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum Profile {
    P1,
    P2,
    P3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfilePreset {
    pub max_ctx: usize,
    pub max_slots: usize,
    pub max_batch: usize,
    pub swa_kv_type: SwaKvType,
    pub draft_slots: usize,
    pub mixed_batch: usize,
}

impl Profile {
    pub fn preset(self) -> ProfilePreset {
        match self {
            Profile::P1 => ProfilePreset {
                max_ctx: 1_048_576,
                max_slots: 64,
                max_batch: 1024,
                swa_kv_type: SwaKvType::Q4_1,
                draft_slots: 8,
                mixed_batch: 192,
            },
            Profile::P2 => ProfilePreset {
                max_ctx: 2_097_152,
                max_slots: 8,
                max_batch: 2048,
                swa_kv_type: SwaKvType::Q4_1,
                draft_slots: 8,
                mixed_batch: 512,
            },
            Profile::P3 => ProfilePreset {
                max_ctx: 1_048_576,
                max_slots: 8,
                max_batch: 1024,
                swa_kv_type: SwaKvType::Q4_1,
                draft_slots: 8,
                mixed_batch: 192,
            },
        }
    }
}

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

    /// LoRA adapter GGUF (repeatable): `--lora <path>[:scale]`, default scale 1.0.
    /// `--lora-scaled` is a hidden alias for this flag.
    #[arg(long, alias = "lora-scaled", value_name = "PATH[:SCALE]", env = "GLIMMER_LORA", help_heading = "LoRA")]
    lora: Vec<String>,

    /// Serving profile preset `p1`, `p2`, or `p3`: fills unset sizing
    /// flags (max-ctx / max-slots / max-batch / swa-kv-type, plus serve
    /// draft-slots / mixed-batch); explicit flags always win.
    #[arg(long, value_enum, help_heading = "Core")]
    profile: Option<Profile>,

    /// Control-vector GGUF (`direction.<layer>` tensors) projected out of each
    /// layer's output: `x <- x - dose * (x . r) * r` (Profile 1, QE path).
    #[arg(long, value_name = "GGUF", env = "GLIMMER_CONTROL_VECTOR_PROJECT", help_heading = "Control vector")]
    control_vector_project: Option<PathBuf>,

    /// Dose for `--control-vector-project`; finite and in [0, 1]. `1`
    /// removes the direction entirely, `0` is a no-op.
    #[arg(long, value_name = "DOSE", default_value_t = 1.0, help_heading = "Control vector")]
    control_vector_project_dose: f32,

    /// Unified global KV capacity in tokens (default 131072, or `--profile`).
    #[arg(long, help_heading = "Core")]
    max_ctx: Option<usize>,

    /// Max concurrent SWA sequence slots (default 8, or `--profile`).
    #[arg(long, help_heading = "Core")]
    max_slots: Option<usize>,

    /// Max prefill chunk (tokens) per step. The 6144 default keeps the
    /// M=2048 `bench`/`selftest` coverage that gates on `max_batch >= 2048`;
    /// serving recipes pass `--max-batch 1024` explicitly, or use `--profile`.
    #[arg(long, help_heading = "Core")]
    max_batch: Option<usize>,

    /// SWA KV quantization: q8_0 (default) or q4_1 (20,480 B/layer/64-token
    /// page vs 34,816 B for q8_0; same 320 B/layer/token rate as global Q4_1).
    #[arg(long, value_name = "TYPE", help_heading = "Core")]
    swa_kv_type: Option<SwaKvType>,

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

impl Cli {
    /// Effective sizing: explicit flag, then `--profile` preset, then the
    /// bench/test defaults (131072 / 8 / 6144 / q8_0).
    pub fn resolve_limits(&self) -> (usize, usize, usize, SwaKvType) {
        let preset = self.profile.map(Profile::preset);
        (
            self.max_ctx.or_else(|| preset.map(|p| p.max_ctx)).unwrap_or(131_072),
            self.max_slots.or_else(|| preset.map(|p| p.max_slots)).unwrap_or(8),
            self.max_batch.or_else(|| preset.map(|p| p.max_batch)).unwrap_or(6144),
            self.swa_kv_type.or(preset.map(|p| p.swa_kv_type)).unwrap_or_default(),
        )
    }
}

/// Parse `--lora <path>[:scale]` (default scale 1.0). A trailing
/// `:<scale>` is only recognised after the last path separator, so a
/// Windows drive colon (`D:\...`) is never mistaken for a scale; a
/// recognised scale must be a finite `f32`.
fn parse_lora(spec: &str) -> Result<LoraSpec> {
    if spec.is_empty() {
        bail!("--lora '' must be a <path>[:<scale>] adapter");
    }
    let last_sep = spec.rfind(['/', '\\']).unwrap_or(0);
    if let Some(colon) = spec[last_sep..].find(':') {
        let colon = last_sep + colon;
        let (path_str, scale_str) = (&spec[..colon], &spec[colon + 1..]);
        if path_str.is_empty() {
            bail!("--lora '{spec}' has empty path");
        }
        if scale_str.is_empty() {
            bail!("--lora '{spec}' is missing a scale after ':'");
        }
        let scale: f32 = scale_str.parse().map_err(|_| {
            anyhow::anyhow!("invalid scale '{scale_str}' in --lora '{spec}'")
        })?;
        if !scale.is_finite() {
            bail!("non-finite scale in --lora '{spec}'");
        }
        return Ok(LoraSpec {
            path: PathBuf::from(path_str),
            scale,
        });
    }
    Ok(LoraSpec {
        path: PathBuf::from(spec),
        scale: 1.0,
    })
}

fn reject_mixed_iq_lora(is_mixed: bool, lora_count: usize) -> Result<()> {
    if is_mixed && lora_count > 0 {
        bail!("--lora is supported for Profile 1 (Q4TC) only; incompatible with Profile 2 (MixedIq)");
    }
    Ok(())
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
    Serve(Box<cli::ServeArgs>),
    /// Offline diagnostics JSONL export (no model load).
    Diagnostics {
        #[command(subcommand)]
        cmd: DiagnosticsCmd,
    },
}

#[derive(Subcommand)]
enum DiagnosticsCmd {
    /// Rewrite a diagnostics JSONL file, stripping non-allowlisted fields.
    Export {
        /// Input diagnostics JSONL file.
        #[arg(long)]
        input: PathBuf,
        /// Output diagnostics JSONL file (must differ from `input`).
        #[arg(long)]
        output: PathBuf,
        /// Validate enum/alias values and rewrite identifiers as aliases.
        #[arg(long, default_value_t = false)]
        sanitize: bool,
        /// Only keep records from the last duration, e.g. `30m`, `2h`, `90s`.
        #[arg(long)]
        last: Option<String>,
        /// Keep only anomaly records.
        #[arg(long, default_value_t = false)]
        anomalies_only: bool,
    },
}


/// Parse a `--last` duration: a bare number is seconds; suffixes
/// `s`, `m`, `h`, and `d` scale it (e.g. `90s`, `30m`, `2h`).
fn parse_last_duration(value: &str) -> Result<u64> {
    let value = value.trim();
    if value.is_empty() {
        bail!("--last must not be empty (e.g. 30m, 2h, 90s)");
    }
    let (num, mult) = match value.bytes().last() {
        Some(b's') => (&value[..value.len() - 1], 1u64),
        Some(b'm') => (&value[..value.len() - 1], 60),
        Some(b'h') => (&value[..value.len() - 1], 3_600),
        Some(b'd') => (&value[..value.len() - 1], 86_400),
        _ => (value, 1),
    };
    if num.is_empty() {
        bail!("--last '{}' is missing a number", value);
    }
    let secs: u64 = num
        .parse()
        .map_err(|_| anyhow::anyhow!("invalid --last duration '{}' (expected e.g. 30m, 2h, 90s)", value))?;
    secs.checked_mul(mult)
        .ok_or_else(|| anyhow::anyhow!("--last duration '{}' overflows u64 seconds", value))
}

fn run_diagnostics(cmd: &DiagnosticsCmd) -> Result<()> {
    let DiagnosticsCmd::Export { input, output, sanitize, last, anomalies_only } = cmd;
    let report = diagnostics::export_jsonl(&diagnostics::ExportOptions {
        input: input.clone(),
        output: output.clone(),
        sanitize: *sanitize,
        last_secs: last.as_deref().map(parse_last_duration).transpose()?,
        anomalies_only: *anomalies_only,
    })?;
    println!(
        "diagnostics export: lines_read={} records_written={} lines_omitted={} fields_stripped={}",
        report.lines_read, report.records_written, report.lines_omitted, report.fields_stripped
    );
    Ok(())
}

fn main() {
    let _term_caps = cli::ui::init_tracing();
    if let Err(e) = run() {
        cli::ui::startup_clear();
        cli::ui::print_error(&e);
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut cli = Cli::parse();
    let (max_ctx, max_slots, max_batch, swa_kv_type) = cli.resolve_limits();
    if let Cmd::Serve(args) = &mut cli.cmd {
        args.apply_profile_defaults(cli.profile);
    }
    // Offline export needs no model, CUDA, or VRAM checks: handle it
    // before any of those validations so `diagnostics export` works
    // on a bare diagnostics file.
    if let Cmd::Diagnostics { cmd } = &cli.cmd {
        return run_diagnostics(cmd);
    }
    // Resolve before loading the model so an invalid
    // GLIMMER_MIN_FREE_VRAM_MIB fails fast; the CLI flag strictly
    // overrides the environment variable.
    let min_free_vram_mib = resolve_min_free_vram_mib(cli.min_free_vram_mib)?;
    cli::validate_model_limits(max_ctx, max_slots, max_batch)?;
    let model_path = cli.model.clone().ok_or_else(|| {
        anyhow::anyhow!("missing required model path: pass --model <PATH> or set GLIMMER_MODEL")
    })?;
    if !model_path.exists() {
        bail!("model GGUF not found at {}", model_path.display());
    }
    match &cli.cmd {
        Cmd::Serve(args) => {
            cli::validate_serve_args(args, cli.draft.as_deref(), cli.mmproj.as_deref())?;
            cli::validate_serve_limits(args, max_ctx, max_slots, max_batch)?;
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
        Cmd::Selftest | Cmd::Bench | Cmd::Generate { .. } | Cmd::LongCtxBench { .. } | Cmd::Diagnostics { .. } => {}
    }

    spec::init_draft_min_joint_p(cli.draft_min_joint_p)?;
    spec::init_ze_beta()?;
    cuda::init_blocking_sync();
    let startup_t0 = std::time::Instant::now();
    let vram_before: Option<(usize, usize)> = cuda::vram_info().ok();
    tracing::info!("Opening GGUF: {}", model_path.display());
    let (cfg, tok, backend) = {
        let gguf = GgufFile::open(&model_path, true)?;
        let cfg = ModelConfig::from_gguf(&gguf)?;
        let tok = Tokenizer::from_gguf(&gguf)?;
        tracing::info!(
            "Config: {}L d={} ff={} H={}/{} D={} vocab={} SWA={} softcap={}",
            cfg.n_layer,
            cfg.n_embd,
            cfg.n_ff,
            cfg.n_head,
            cfg.n_head_kv,
            cfg.head_dim,
            cfg.n_vocab,
            cfg.swa_window,
            cfg.final_logit_softcap
        );
        let backend = {
            cli::ui::startup_begin();
            cli::ui::startup_progress("loading", 0, "target weights");
            ModelBackend::load(&gguf, &cfg)?
        };
        (cfg, tok, backend)
    };
    let lora_specs: Vec<LoraSpec> = cli.lora.iter().map(|s| parse_lora(s)).collect::<Result<Vec<_>>>()?;
    // Fail fast before any LoRA GPU allocation: MixedIq has no LoRA path
    // (the engine check below would only fire after TargetLora::load).
    reject_mixed_iq_lora(backend.is_mixed(), lora_specs.len())?;
    // Disk-KV fingerprint: only when --kv-cache-dir is set (zero extra file
    // I/O otherwise). Computed before TargetLora::load, from the GGUF
    // layout fields available pre-engine: global/SWA layer counts derive
    // from cfg.swa_pattern exactly as PagedKvPool::new counts them.
    let kv_disk_fingerprint: Option<u128> = match &cli.cmd {
        Cmd::Serve(args) if args.kv_cache_dir.is_some() => {
            let swa_kv_type_str = match swa_kv_type {
                SwaKvType::Q8_0 => "q8_0",
                SwaKvType::Q4_1 => "q4_1",
            };
            let file_name = |p: &std::path::Path| {
                p.file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.to_string_lossy().into_owned())
            };
            let lora_fingerprints: Vec<(String, f32, u128)> = lora_specs
                .iter()
                .map(|spec| -> Result<(String, f32, u128)> {
                    Ok((
                        file_name(&spec.path),
                        spec.scale,
                        crate::radix::hash_file_content(&spec.path)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            // A projection changes the cached KV just like an adapter does,
            // and its identity is the whole-file content hash (not the
            // file name): editing the vector file in place must not reuse
            // KV projected with the old directions.
            let projection_fingerprints: Vec<(String, f32, u128)> =
                cli.control_vector_project.as_ref().map(|p| -> Result<Vec<(String, f32, u128)>> {
                    Ok(vec![(
                        file_name(p),
                        cli.control_vector_project_dose,
                        crate::radix::hash_file_content(p)?,
                    )])
                }).transpose()?.unwrap_or_default();
            Some(crate::radix::compute_layout_fingerprint(
                &crate::radix::LayoutFingerprintInputs {
                    model_path: &model_path,
                    n_global_layers: cfg.swa_pattern.iter().filter(|&&is_swa| !is_swa).count(),
                    n_swa_layers: cfg.swa_pattern.iter().filter(|&&is_swa| is_swa).count(),
                    swa_kv_type: swa_kv_type_str,
                    swa_window: cfg.swa_window,
                    loras: &lora_fingerprints,
                    projections: &projection_fingerprints,
                    draft_path: if args.no_draft { None } else { cli.draft.as_deref() },
                },
            )?)
        }
        _ => None,
    };
    // Runtime diagnostics config for the fatal CUDA-error bundle (no user
    // paths: sanitized file name only, opaque fingerprint).
    let serve_diag = match &cli.cmd {
        Cmd::Serve(args) => Some(args),
        _ => None,
    };
    let raw_name = model_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model.gguf".to_string());
    let model_name: String = raw_name
        .chars()
        .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { '?' })
        .take(96)
        .collect();
    let model_len = std::fs::metadata(&model_path).map(|m| m.len()).unwrap_or(0);
    let mut fp_bytes = model_name.as_bytes().to_vec();
    fp_bytes.extend_from_slice(&model_len.to_le_bytes());
    let model_fingerprint = format!("{:032x}", xxhash_rust::xxh3::xxh3_128(&fp_bytes));
    let swa_type = match swa_kv_type {
        SwaKvType::Q8_0 => "q8_0",
        SwaKvType::Q4_1 => "q4_1",
    };
    let (vision_mode, draft_slots, snapshot_cache_mib, diagnostics_mode, lora_enabled) =
        match serve_diag {
            Some(args) => {
                let vision_mode = if args.no_vision {
                    "off"
                } else {
                    match args.vision_mode {
                        cli::serve::VisionMode::Auto => "auto",
                        cli::serve::VisionMode::Parked => "parked",
                        cli::serve::VisionMode::Resident => "resident",
                    }
                };
                let diag = match args.diagnostics {
                    cli::serve::DiagnosticsModeArg::Off => "off",
                    cli::serve::DiagnosticsModeArg::Summary => "summary",
                    cli::serve::DiagnosticsModeArg::Trace => "trace",
                };
                (
                    vision_mode,
                    if args.no_draft { 0 } else { args.effective_draft_slots() as u64 },
                    args.snapshot_cache_mib as u64,
                    diag,
                    !lora_specs.is_empty(),
                )
            }
            None => ("off", 0, 0, "off", !lora_specs.is_empty()),
        };
    cuda::configure_runtime(cuda::CudaRuntimeConfig {
        model_fingerprint,
        model_name,
        backend_profile: if backend.is_mixed() {
            "profile2_mixed_iq".to_string()
        } else {
            "profile1_q4tc".to_string()
        },
        max_ctx: max_ctx as u64,
        max_slots: max_slots as u64,
        max_batch: max_batch as u64,
        draft_slots,
        swa_type: swa_type.to_string(),
        vision_mode: vision_mode.to_string(),
        snapshot_cache_mib,
        lora_enabled,
        diagnostics_mode: diagnostics_mode.to_string(),
        build_info: format!("glimmer-forge {}", env!("CARGO_PKG_VERSION")),
    });
    cuda::set_cuda_phase("load");
    let lora = TargetLora::load(&lora_specs, &cfg, max_batch)?;
    let mut eng = GlimmerEngine::new_with_lora(
        backend,
        lora,
        max_ctx,
        max_slots,
        max_batch,
        swa_kv_type,
        min_free_vram_mib,
    )?;
    if let Some(path) = &cli.control_vector_project {
        eng.set_projection(ResidualProjection::load(path, cli.control_vector_project_dose, &cfg)?)?;
    }
    // Clone the paths the Serve runner needs before `cli.cmd` is moved by the match.
    let serve_draft = cli.draft.clone();
    let serve_mmproj = cli.mmproj.clone();
    let serve_max_slots = max_slots;

    if !matches!(cli.cmd, Cmd::Serve(_)) {
        cli::ui::startup_clear();
    }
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
                *args,
                kv_disk_fingerprint,
                startup_t0,
                vram_before,
                &model_path,
            )?;
        }
        // Handled before the model load; unreachable by construction.
        Cmd::Diagnostics { .. } => unreachable!("diagnostics handled before model load"),
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{parse_last_duration, parse_lora, reject_mixed_iq_lora, Profile};
    use std::path::PathBuf;

    #[test]
    fn parse_last_duration_suffixes_and_bare_seconds() {
        assert_eq!(parse_last_duration("90s").unwrap(), 90);
        assert_eq!(parse_last_duration("30m").unwrap(), 1_800);
        assert_eq!(parse_last_duration("2h").unwrap(), 7_200);
        assert_eq!(parse_last_duration("1d").unwrap(), 86_400);
        assert_eq!(parse_last_duration("45").unwrap(), 45);
        assert_eq!(parse_last_duration(" 90s ").unwrap(), 90);
    }

    #[test]
    fn parse_last_duration_rejects_bad_input() {
        for bad in ["", "s", "10x", "-5s", "1.5h", "u64::MAX"] {
            assert!(parse_last_duration(bad).is_err(), "{bad:?}");
        }
        assert!(parse_last_duration(&format!("{}m", u64::MAX)).is_err());
    }

    #[test]
    fn parse_lora_default_and_explicit_scales() {
        let plain = parse_lora(r"D:\models\x.gguf").unwrap();
        assert_eq!(plain.path, PathBuf::from(r"D:\models\x.gguf"));
        assert_eq!(plain.scale, 1.0);
        let scaled = parse_lora("/mnt/loras/x.gguf:0.85").unwrap();
        assert_eq!(scaled.path, PathBuf::from("/mnt/loras/x.gguf"));
        assert!((scaled.scale - 0.85).abs() < 1e-6);
        assert!(parse_lora("x:NaN").is_err());
        assert!(parse_lora("x:1e39").is_err());
        assert!(parse_lora("x:abc").is_err());
        assert!(parse_lora("x:").is_err());
        assert!(parse_lora(":1.0").is_err());
    }

    #[test]
    fn reject_mixed_iq_lora_only_when_both_present() {
        assert!(reject_mixed_iq_lora(true, 1).is_err());
        assert!(reject_mixed_iq_lora(true, 0).is_ok());
        assert!(reject_mixed_iq_lora(false, 1).is_ok());
    }

    #[test]
    fn profile_presets_match_documented_values() {
        assert_eq!(Profile::P1.preset().max_ctx, 1_048_576);
        assert_eq!(Profile::P1.preset().max_slots, 64);
        assert_eq!(Profile::P1.preset().max_batch, 1024);
        assert_eq!(Profile::P1.preset().mixed_batch, 192);
        assert_eq!(Profile::P2.preset().max_ctx, 2_097_152);
        assert_eq!(Profile::P2.preset().max_batch, 2048);
        assert_eq!(Profile::P2.preset().mixed_batch, 512);
        assert_eq!(Profile::P3.preset().max_ctx, 1_048_576);
        assert_eq!(Profile::P3.preset().max_slots, 8);
    }
}
