//! `Serve` subcommand: CLI args, validation, drafter/vision setup, scheduler spawn, and HTTP server.

use crate::chat;
use crate::cli::ui;
use crate::cuda;
use crate::dflash::DFlash2Drafter;
use crate::diagnostics::{DiagnosticsConfig, DiagnosticsMode, DiagnosticsSink};
use crate::engine::{GlimmerEngine, SwaKvType, KV_GLOBAL_PAGE};
use crate::radix::{DiscoveredBlock, DiskKvTier};
use crate::scheduler;
use crate::server;
use crate::tokenizer::Tokenizer;
use crate::video::{self, VideoConfig};
use crate::vision;
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DiagnosticsModeArg {
    #[default]
    Off,
    Summary,
    Trace,
}

impl From<DiagnosticsModeArg> for DiagnosticsMode {
    fn from(arg: DiagnosticsModeArg) -> Self {
        match arg {
            DiagnosticsModeArg::Off => DiagnosticsMode::Off,
            DiagnosticsModeArg::Summary => DiagnosticsMode::Summary,
            DiagnosticsModeArg::Trace => DiagnosticsMode::Trace,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum VisionMode {
    Auto,
    Parked,
    Resident,
}

#[derive(clap::Args, Debug, Clone)]
pub struct ServeArgs {
    /// HTTP bind address.
    #[arg(long, default_value = "127.0.0.1", help_heading = "Core")]
    pub host: String,
    /// HTTP listen port.
    #[arg(long, default_value_t = 18020, help_heading = "Core")]
    pub port: u16,
    /// Model ID returned by `/v1/models` and accepted on requests.
    #[arg(long, default_value = "muse-glimmer-1.5-30b", help_heading = "Core")]
    pub alias: String,
    /// Host-RAM budget (MiB) for SWA+DFlash prefix-cache snapshots (use 2048-4096 for multiple alternating sessions).
    #[arg(long, env = "GLIMMER_SNAPSHOT_CACHE_MIB", default_value_t = 384, help_heading = "KV Cache & Memory")]
    pub snapshot_cache_mib: usize,
    /// Host-RAM KV tier budget in MiB beyond VRAM (0 disables).
    #[arg(long, env = "GLIMMER_KV_RAM_MIB", default_value_t = 0, help_heading = "KV Cache & Memory")]
    pub kv_ram_mib: usize,
    /// Disk KV tier directory (must be set together with `--kv-cache-disk-gib`).
    #[arg(long, env = "GLIMMER_KV_CACHE_DIR", requires = "kv_cache_disk_gib", help_heading = "KV Cache & Memory")]
    pub kv_cache_dir: Option<PathBuf>,
    /// Disk KV tier cap in GiB (must be set together with `--kv-cache-dir`).
    #[arg(long, env = "GLIMMER_KV_CACHE_DISK_GIB", requires = "kv_cache_dir", help_heading = "KV Cache & Memory")]
    pub kv_cache_disk_gib: Option<u64>,
    /// Minimum free volume space (GiB) the disk KV tier defends. When unset,
    /// defaults to 1/16 of the volume, clamped to [8 GiB, 32 GiB].
    #[arg(long, help_heading = "KV Cache & Memory")]
    pub kv_cache_disk_min_free_gib: Option<f64>,
    /// MiB fallback for `--kv-cache-disk-min-free-gib` (env only).
    #[arg(long, env = "GLIMMER_KV_DISK_MIN_FREE_MIB", hide = true)]
    pub kv_cache_disk_min_free_mib: Option<u64>,
    /// Optional API key for HTTP authentication (Bearer or `x-api-key`).
    #[arg(long, env = "GLIMMER_API_KEY", help_heading = "API & Security")]
    pub api_key: Option<String>,
    /// Disable the vision encoder entirely.
    #[arg(long, default_value_t = false, help_heading = "Multimodal")]
    pub no_vision: bool,
    /// Alias for `--vision-mode parked`: park vision weights in pageable host RAM (hidden deprecated alias).
    #[arg(long, default_value_t = false, hide = true)]
    pub mmproj_vram_swap: bool,
    /// Vision placement: `auto`, `parked`, or `resident`.
    #[arg(long, value_enum, default_value_t = VisionMode::Auto, help_heading = "Multimodal")]
    pub vision_mode: VisionMode,
    /// Optional directory containing external `ffmpeg` and `ffprobe` binaries for MP4 frame extraction.
    #[arg(long, env = "GLIMMER_VIDEO_FFMPEG_DIR", help_heading = "Multimodal")]
    pub video_ffmpeg_dir: Option<PathBuf>,
    /// Maximum number of frames extracted per input video.
    #[arg(long, default_value_t = video::DEFAULT_MAX_VIDEO_FRAMES, help_heading = "Multimodal")]
    pub max_video_frames: usize,
    /// Target frame sampling rate (fps) for input video frame extraction.
    #[arg(long, default_value_t = video::DEFAULT_VIDEO_FPS, help_heading = "Multimodal")]
    pub video_fps: f64,
    /// Disable the DFlash-2 speculative drafter.
    #[arg(long, default_value_t = false, help_heading = "Advanced")]
    pub no_draft: bool,
    /// Concurrent DFlash-2 ring slots (must be between 1 and --max-slots; default 8, or the `--profile` preset).
    #[arg(long, help_heading = "Advanced")]
    pub draft_slots: Option<usize>,
    /// Set by `apply_profile_defaults` when `draft_slots` came from a
    /// `--profile` preset rather than an explicit `--draft-slots` flag.
    /// A profile-derived value is clamped to `--max-slots` (see
    /// `clamp_profile_draft_slots`); an explicit value is not.
    #[arg(skip)]
    pub draft_slots_from_profile: bool,
    /// Prefill token budget while other slots decode (at least 1; effective
    /// budget is min(--mixed-batch, --max-batch); default 512, or the `--profile` preset).
    #[arg(long, help_heading = "Advanced")]
    pub mixed_batch: Option<usize>,
    /// Structured JSONL diagnostics: `off` (default), `summary`, or `trace`.
    #[arg(long, value_enum, default_value_t = DiagnosticsModeArg::Off, help_heading = "Diagnostics")]
    pub diagnostics: DiagnosticsModeArg,
    /// Diagnostics JSONL file (required when `--diagnostics` is summary or trace).
    #[arg(long, required_if_eq("diagnostics", "summary"), required_if_eq("diagnostics", "trace"), help_heading = "Diagnostics") ]
    pub diagnostics_file: Option<PathBuf>,
    /// Diagnostics rotation size cap in MiB.
    #[arg(long, default_value_t = 64, help_heading = "Diagnostics")]
    pub diagnostics_max_mib: u64,
    /// Diagnostics files to keep after rotation.
    #[arg(long, default_value_t = 5, help_heading = "Diagnostics")]
    pub diagnostics_keep_files: usize,
    /// Total-ms threshold for a slow (anomaly) diagnostics record.
    #[arg(long, default_value_t = 1000, help_heading = "Diagnostics")]
    pub diagnostics_slow_ms: u64,
    /// Validate and alias diagnostics records (on by default).
    #[arg(long, default_value_t = true, help_heading = "Diagnostics")]
    pub diagnostics_sanitize: bool,
    /// Bounded request queue capacity; overflow is rejected with HTTP 503.
    #[arg(long, default_value_t = 256, help_heading = "Advanced")]
    pub max_waiting_requests: usize,
    /// Output tokens kept for the final answer while reasoning is active:
    /// `auto` (default: min(max(512, cap/4), cap/2) for cap >= 256; auto
    /// disables itself below 256 or when that reserve plus the close header
    /// leaves no reasoning token), an exact token count (infeasible counts are
    /// rejected with HTTP 400), or `0` to disable.
    #[arg(long, env = "GLIMMER_THINKING_ANSWER_RESERVE", default_value = "auto", help_heading = "Advanced")]
    pub thinking_answer_reserve: String,
}

impl ServeArgs {
    /// Map the `--diagnostics*` flags to `DiagnosticsConfig`
    /// (mirroring `DiagnosticsConfig::default` when Off).
    pub fn diagnostics_config(&self) -> DiagnosticsConfig {
        DiagnosticsConfig {
            mode: DiagnosticsMode::from(self.diagnostics),
            file: self.diagnostics_file.clone(),
            max_mib: self.diagnostics_max_mib,
            keep_files: self.diagnostics_keep_files,
            slow_ms: self.diagnostics_slow_ms,
            sanitize: self.diagnostics_sanitize,
        }
    }

    pub fn effective_draft_slots(&self) -> usize {
        self.draft_slots.unwrap_or(8)
    }

    pub fn effective_mixed_batch(&self) -> usize {
        self.mixed_batch.unwrap_or(512)
    }

    /// Fill unset `--draft-slots` / `--mixed-batch` from a `--profile` preset.
    /// Explicit values always win; without a profile, `None` keeps the
    /// `effective_*` defaults (8 / 512).
    /// Clamp a profile-derived `draft_slots` to `max_slots`. Explicit
    /// `--draft-slots` values are left untouched so validation still
    /// rejects them when they exceed `--max-slots`.
    pub fn clamp_profile_draft_slots(&mut self, max_slots: usize) {
        if self.draft_slots_from_profile && self.effective_draft_slots() > max_slots {
            self.draft_slots = Some(max_slots);
        }
    }

    pub fn apply_profile_defaults(&mut self, profile: Option<crate::Profile>) {
        if let Some(preset) = profile.map(|p| p.preset()) {
            if self.draft_slots.is_none() {
                self.draft_slots = Some(preset.draft_slots);
                self.draft_slots_from_profile = true;
            }
            if self.mixed_batch.is_none() {
                self.mixed_batch = Some(preset.mixed_batch);
            }
        }
    }

    /// `Ok(None)` when diagnostics are Off; otherwise a live sink.
    /// `validate_serve_args` must run first so a missing file fails
    /// fast, before the model loads.
    pub fn build_diagnostics_sink(&self) -> Result<Option<Arc<DiagnosticsSink>>> {
        DiagnosticsSink::new(self.diagnostics_config()).map_err(|e| anyhow::anyhow!(e))
    }
    /// Effective disk-KV free-space reserve in bytes: the GiB flag wins,
    /// then the MiB env fallback, else `None` (tier default applies).
    pub fn kv_disk_min_free_bytes(&self) -> Option<u64> {
        if let Some(gib) = self.kv_cache_disk_min_free_gib {
            Some((gib * (1024.0 * 1024.0 * 1024.0)).round() as u64)
        } else {
            self.kv_cache_disk_min_free_mib.map(|mib| mib.saturating_mul(1024 * 1024))
        }
    }

    pub fn build_video_config(&self) -> Result<VideoConfig> {
        let cfg = VideoConfig {
            ffmpeg_dir: self.video_ffmpeg_dir.clone(),
            max_frames: self.max_video_frames,
            fps: self.video_fps,
            max_pixels: video::DEFAULT_VIDEO_MAX_PIXELS,
        };
        cfg.validate().map_err(|e| anyhow::anyhow!(e))?;
        if let Some(ref dir) = cfg.ffmpeg_dir {
            video::resolve_tool("ffmpeg", Some(dir)).map_err(|e| anyhow::anyhow!(e))?;
            video::resolve_tool("ffprobe", Some(dir)).map_err(|e| anyhow::anyhow!(e))?;
        }
        Ok(cfg)
    }
}

/// Validate `serve` CLI paths and media/auth flags before loading the model GGUF.
pub fn validate_serve_args(
    args: &ServeArgs,
    draft_path: Option<&Path>,
    mmproj_path: Option<&Path>,
) -> Result<()> {
    // `--kv-cache-dir` / `--kv-cache-disk-gib` pairing and
    // `--diagnostics-file` for summary/trace are enforced by clap
    // `requires` / `required_if_eq` at parse time; keep the backstop here
    // for ServeArgs constructed without clap.
    if args.kv_cache_dir.is_some() != args.kv_cache_disk_gib.is_some() {
        bail!(
            "--kv-cache-dir and --kv-cache-disk-gib must be set together: both are required for the disk KV tier, and neither may be set alone"
        );
    }
    if matches!(args.diagnostics, DiagnosticsModeArg::Summary | DiagnosticsModeArg::Trace)
        && args.diagnostics_file.is_none()
    {
        bail!("--diagnostics-file is required when --diagnostics is summary or trace");
    }
    if args.kv_cache_disk_gib == Some(0) {
        bail!("--kv-cache-disk-gib must be at least 1 GiB");
    }
    if args.diagnostics_max_mib == 0 {
        bail!("--diagnostics-max-mib must be at least 1");
    }
    if args.max_waiting_requests == 0 {
        bail!("--max-waiting-requests must be at least 1");
    }
    if args.draft_slots == Some(0) {
        bail!("--draft-slots must be at least 1");
    }
    if args.mixed_batch == Some(0) {
        bail!("--mixed-batch must be at least 1 (prefill token budget while other slots decode)");
    }
    if args.diagnostics_keep_files == 0 {
        bail!("--diagnostics-keep-files must be at least 1");
    }
    if let Some(gib) = args.kv_cache_disk_min_free_gib {
        if !gib.is_finite() || gib < 0.0 {
            bail!("--kv-cache-disk-min-free-gib must be a finite, non-negative number of GiB");
        }
    }
    if !args.no_draft {
        let Some(p) = draft_path else {
            bail!(
                "missing required drafter path: pass --draft <PATH>, set GLIMMER_DRAFT, or pass --no-draft"
            );
        };
        if !p.exists() {
            bail!(
                "DFlash-2 drafter GGUF not found at {} (pass --no-draft to run without speculation)",
                p.display()
            );
        }
    }
    if !args.no_vision {
        let Some(p) = mmproj_path else {
            bail!(
                "missing required mmproj path: pass --mmproj <PATH>, set GLIMMER_MMPROJ, or pass --no-vision"
            );
        };
        if !p.exists() {
            bail!(
                "mmproj GGUF not found at {} (pass --no-vision to disable vision)",
                p.display()
            );
        }
    }
    if let Some(ref key) = args.api_key {
        if key.trim().is_empty() {
            bail!("--api-key / GLIMMER_API_KEY must not be empty or whitespace-only");
        }
    }
    let _ = args.build_video_config()?;
    let _ = server::resolve_default_reasoning_effort().map_err(|e| anyhow::anyhow!(e))?;
    let _ = server::parse_thinking_answer_reserve(&args.thinking_answer_reserve)
        .map_err(|e| anyhow::anyhow!(e))?;
    if args.snapshot_cache_mib == 0 {
        bail!("--snapshot-cache-mib / GLIMMER_SNAPSHOT_CACHE_MIB must be a positive integer (MiB)");
    }
    crate::radix::set_snap_budget_override_bytes(args.snapshot_cache_mib.saturating_mul(1024 * 1024));
    let _ = crate::radix::resolve_snap_budget_bytes().map_err(|e| anyhow::anyhow!(e))?;
    Ok(())
}

/// Validate global model/KV/scratch sizing flags before opening the model.
pub fn validate_model_limits(max_ctx: usize, max_slots: usize, max_batch: usize) -> Result<()> {
    if max_ctx == 0 {
        bail!("--max-ctx must be at least 1 token");
    }
    if max_slots == 0 {
        bail!("--max-slots must be at least 1 slot");
    }
    if max_batch == 0 {
        bail!("--max-batch must be at least 1 token");
    }
    Ok(())
}

/// Validate `serve` flags against the global model limits before model open.
/// `--draft-slots` may not exceed `--max-slots`; `--mixed-batch` is a cap and
/// the scheduler's effective mixed budget is `min(mixed_batch, max_batch)`.
pub fn validate_serve_limits(
    args: &ServeArgs,
    max_ctx: usize,
    max_slots: usize,
    max_batch: usize,
) -> Result<()> {
    validate_model_limits(max_ctx, max_slots, max_batch)?;
    // A `--profile` preset fills `draft_slots` (8) without the user
    // knowing; shrinking `--max-slots` below it without an explicit
    // `--draft-slots` is clamped in `run_serve`, not an error here.
    if !args.no_draft && !args.draft_slots_from_profile && args.effective_draft_slots() > max_slots {
        bail!(
            "--draft-slots ({}) must not exceed --max-slots ({})",
            args.effective_draft_slots(),
            max_slots
        );
    }
    Ok(())
}

const VISION_AUTO_RESIDENT_MIN_FREE_MIB: usize = 4_300;
const VISION_RESIDENT_MIN_FREE_MIB: usize = 3_000;

pub fn run_serve(
    eng: GlimmerEngine,
    tok: Tokenizer,
    draft_path: Option<PathBuf>,
    mmproj_path: Option<PathBuf>,
    max_slots: usize,
    mut args: ServeArgs,
    kv_disk_fingerprint: Option<u128>,
    startup_t0: std::time::Instant,
    vram_before: Option<(usize, usize)>,
    model_path: &Path,
) -> Result<()> {
    // Engine is already built; sample before drafter/vision loads so the
    // StartupCard weights delta isolates weights + KV + scratch + LoRA.
    let vram_at_engine: Option<(usize, usize)> = cuda::vram_info().ok();
    validate_serve_args(&args, draft_path.as_deref(), mmproj_path.as_deref())?;
    args.clamp_profile_draft_slots(max_slots);
    if !args.no_draft && args.effective_draft_slots() > max_slots {
        bail!(
            "--draft-slots ({}) must not exceed --max-slots ({})",
            args.effective_draft_slots(),
            max_slots
        );
    }
    let thinking_answer_reserve = server::parse_thinking_answer_reserve(&args.thinking_answer_reserve)
        .map_err(|e| anyhow::anyhow!(e))?;
    let control_ids = chat::MuseControlIds::require_from_tokenizer(&tok)
        .map_err(|e| anyhow::anyhow!(e))?;
    // Off by default (`DiagnosticsSink::new` returns `Ok(None)`); build
    // before the scheduler so disk-prune forwarding has a live sink.
    let diagnostics_sink = args.build_diagnostics_sink()?;
    crate::diagnostics::install_cuda_diagnostics(diagnostics_sink.clone());
    crate::cuda::set_trace_enabled(matches!(args.diagnostics, DiagnosticsModeArg::Trace));
    crate::cuda::set_cuda_phase("load");
    let video_cfg = args.build_video_config()?;
    tracing::debug!(
        "Video frame extraction config: max_frames={} fps={:.2} max_pixels={} ffmpeg_dir={}",
        video_cfg.max_frames,
        video_cfg.fps,
        video_cfg.max_pixels,
        video_cfg
            .ffmpeg_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<PATH>".to_string())
    );

    let draft_swap_cfg = if !args.no_draft {
        let path = draft_path.expect("validated by validate_serve_args");
        Some((path, args.effective_draft_slots()))
    } else {
        None
    };
    let drafter = match draft_swap_cfg.as_ref() {
        Some((path, ds)) => Some(DFlash2Drafter::load(path, *ds)?),
        None => None,
    };

    // `--mmproj-vram-swap` is a backwards-compatible alias for Parked.
    let effective_vision_mode = if args.mmproj_vram_swap {
        VisionMode::Parked
    } else {
        args.vision_mode
    };
    let load_parked = |mm_path: &Path| -> Option<vision::ParkedVision> {
        match vision::ParkedVision::load_host_first(mm_path) {
            Ok(pv) => {
                tracing::debug!(
                    "vision weights parked in host RAM ({} MiB, pageable), copied to GPU per image",
                    pv.weight_bytes() >> 20
                );
                Some(pv)
            }
            Err(e) => {
                tracing::warn!(
                    "cannot park vision weights in host RAM ({}); falling back to on-demand disk load per image",
                    e
                );
                None
            }
        }
    };
    let mut vision: Option<vision::VisionEncoder> = None;
    let mut parked_vision: Option<vision::ParkedVision> = None;
    if !args.no_vision {
        let mm_path = mmproj_path
            .as_ref()
            .expect("validated by validate_serve_args");
        match effective_vision_mode {
            VisionMode::Auto => {
                let (free, _) = cuda::vram_info()?;
                let free_mib = free / (1024 * 1024);
                if free_mib >= VISION_AUTO_RESIDENT_MIN_FREE_MIB {
                    vision = Some(vision::VisionEncoder::load(mm_path)?);
                } else {
                    tracing::debug!(
                        "Auto-selecting host-first parked vision ({free_mib} MiB free < {VISION_AUTO_RESIDENT_MIN_FREE_MIB} MiB resident threshold; 0 startup VRAM spike)"
                    );
                    parked_vision = load_parked(mm_path);
                }
            }
            VisionMode::Parked => {
                parked_vision = load_parked(mm_path);
            }
            VisionMode::Resident => {
                let (free, _) = cuda::vram_info()?;
                let free_mib = free / (1024 * 1024);
                if free_mib >= VISION_RESIDENT_MIN_FREE_MIB {
                    vision = Some(vision::VisionEncoder::load(mm_path)?);
                } else {
                    tracing::warn!(
                        "VisionMode::Resident requested but only {free_mib} MiB free (< {VISION_RESIDENT_MIN_FREE_MIB} MiB resident threshold); falling back to host-first parked vision"
                    );
                    parked_vision = load_parked(mm_path);
                }
            }
        }
    } else {
        ui::startup_progress("vision", 95, "off");
    }

    let default_reasoning_strength =
        server::resolve_default_reasoning_effort().map_err(|e| anyhow::anyhow!(e))?;

    let mmproj_swap_path = if vision.is_none() && parked_vision.is_none() && !args.no_vision {
        let mm_path = mmproj_path.expect("validated by validate_serve_args");
        tracing::debug!(
            "1M/Tight-VRAM Vision Swap ENABLED (on-demand load/drop from {})",
            mm_path.display()
        );
        Some(mm_path)
    } else {
        None
    };

    // Advertise ONLY the single `--alias` on `GET /v1/models` (matches llama-server & enables
    // zero-config auto-binding in Castor and other OpenAI clients; `/v1/chat/completions` &
    // `/v1/messages` continue accepting any requested `model` string such as `qwen4-35b-a3b`).
    let aliases = vec![args.alias.clone()];
    let tok_arc = std::sync::Arc::new(tok);
    let telemetry = std::sync::Arc::new(server::PromTelemetry::default());
    let disk_tier: Option<(DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>)> =
        if args.kv_cache_dir.is_some() && args.kv_cache_disk_gib.is_some_and(|gib| gib > 0) {
            let dir = args.kv_cache_dir
                .as_deref()
                .expect("checked by kv_cache_dir.is_some()");
            let fp = kv_disk_fingerprint.ok_or_else(|| {
                anyhow::anyhow!(
                    "kv_disk_fingerprint required when --kv-cache-dir is set (computed in main)"
                )
            })?;
            // Namespace open/recovery happens synchronously in
            // `spawn_scheduler` before the HTTP listener binds; startup
            // failures propagate as clean errors.
            let (tier, blocks, snaps) = DiskKvTier::open_with_reserve(
                dir,
                fp,
                args.kv_cache_disk_gib.unwrap_or(0).saturating_mul(1024 * 1024 * 1024),
                args.kv_disk_min_free_bytes(),
            )?;
            tracing::info!(
                disk_kv_state = %tier.disk_kv_state().as_str(),
                "disk KV tier opened; recovery runs during scheduler startup"
            );
            Some((tier, blocks, snaps))
        } else {
            None
        };
    // StartupCard metadata: capture before `spawn_scheduler` moves `eng`,
    // `drafter`, `vision`, `parked_vision`, and `args.alias`.
    let gib = |bytes: usize| bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let used_bytes = |(free, total): (usize, usize)| total.saturating_sub(free);
    let kv_pool_bytes = eng
        .kv
        .global_pool
        .bytes
        .saturating_add(eng.kv.swa_pool.bytes)
        .saturating_add(eng.kv.hidraft_q_ring.bytes)
        .saturating_add(eng.kv.hidraft_q_pos.bytes)
        .saturating_add(eng.kv.hidraft_q_tmp.bytes);
    let kv_gib = gib(kv_pool_bytes);
    // Weights delta isolates the engine build: `vram_at_engine` is taken
    // before drafter/vision loads, so subtract the KV pool from the
    // pre-model -> engine delta (clamped >= 0 by saturating subtraction).
    let vram_weights_bytes = match (vram_before, vram_at_engine) {
        (Some(before), Some(after)) => used_bytes(after)
            .saturating_sub(used_bytes(before))
            .saturating_sub(kv_pool_bytes),
        _ => 0,
    };
    let card_profile_tag = if eng.backend.is_mixed() { "P2" } else { "P1" };
    let card_n_layers = eng.cfg().n_layer;
    let card_lora_label = eng
        .lora
        .as_ref()
        .map(|lora| lora.summary.clone())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_default();
    let card_kv_ctx = eng.kv.max_global_pages * KV_GLOBAL_PAGE;
    let card_swa_kv_type = match eng.kv.swa_kv_type {
        SwaKvType::Q8_0 => "q8_0",
        SwaKvType::Q4_1 => "q4_1",
    };
    let card_drafter_label = match &drafter {
        Some(d) => {
            let name = draft_swap_cfg
                .as_ref()
                .and_then(|(path, _)| path.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "DFlash-2".to_string());
            format!("{} ({} slots)", name, d.max_slots)
        }
        None => "off".to_string(),
    };
    let card_vision_label = if args.no_vision {
        "off".to_string()
    } else if let Some(pv) = &parked_vision {
        format!("parked ({} RAM)", ui::format_mib_compact((pv.weight_bytes() >> 20) as u64))
    } else if vision.is_some() {
        "resident".to_string()
    } else if mmproj_swap_path.is_some() {
        "swap".to_string()
    } else {
        "off".to_string()
    };
    let card_snap_mib = crate::radix::resolve_snap_budget_bytes()
        .map(|bytes| bytes / (1024 * 1024))
        .map_err(|e| anyhow::anyhow!(e))?;
    let card_alias = args.alias.clone();
    let card_ram_kv_mib = args.kv_ram_mib;
    let card_disk_kv_gib = args.kv_cache_disk_gib.filter(|gib| *gib > 0).filter(|_| args.kv_cache_dir.is_some());
    let card_auth_enabled = args.api_key.is_some();
    let card_listen_addr = format!("{}:{}", args.host, args.port);
    ui::startup_progress("starting", 97, "scheduler");
    let mixed_batch = args.effective_mixed_batch();
    let sched = scheduler::spawn_scheduler(
        eng,
        drafter,
        vision,
        parked_vision,
        mmproj_swap_path,
        draft_swap_cfg,
        tok_arc.clone(),
        args.alias,
        mixed_batch,
        telemetry.clone(),
        args.kv_ram_mib.saturating_mul(1024 * 1024),
        disk_tier,
        diagnostics_sink.clone(),
        args.max_waiting_requests,
    )?;
    let state = std::sync::Arc::new(server::AppState {
        sched,
        aliases,
        raw_turn_cache: std::sync::RwLock::new(chat::RawTurnCache::default()),
        control_ids,
        diagnostics: diagnostics_sink.clone(),
    });
    // Final VRAM sample: `other` is the residual after weights + KV,
    // clamped >= 0 by saturating subtraction.
    let (vram_used_gib, vram_total_gib, vram_other_gib) = match cuda::vram_info().ok() {
        Some((free, total)) => (
            gib(total.saturating_sub(free)),
            gib(total),
            gib(total
                .saturating_sub(free)
                .saturating_sub(vram_weights_bytes)
                .saturating_sub(kv_pool_bytes)),
        ),
        None => (
            0.0,
            vram_before.map(|(_, total)| gib(total)).unwrap_or(0.0),
            0.0,
        ),
    };
    let mut card = ui::StartupCard {
        version: env!("CARGO_PKG_VERSION"),
        ready_secs: startup_t0.elapsed().as_secs_f64(),
        model_label: model_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| model_path.display().to_string()),
        profile_tag: card_profile_tag.to_string(),
        n_layers: card_n_layers,
        lora_label: card_lora_label,
        kv_ctx: card_kv_ctx,
        max_slots,
        swa_kv_type: card_swa_kv_type.to_string(),
        drafter_label: card_drafter_label,
        vision_label: card_vision_label,
        snap_mib: card_snap_mib,
        ram_kv_mib: card_ram_kv_mib,
        disk_kv_gib: card_disk_kv_gib,
        vram_weights_gib: gib(vram_weights_bytes),
        vram_kv_gib: kv_gib,
        vram_other_gib,
        vram_used_gib,
        vram_total_gib,
        listen_addr: card_listen_addr,
        alias: card_alias,
        auth_enabled: card_auth_enabled,
    };
    let on_ready: Option<Box<dyn FnOnce(std::net::SocketAddr) + Send>> =
        Some(Box::new(move |bound_addr: std::net::SocketAddr| {
            card.listen_addr = bound_addr.to_string();
            card.ready_secs = startup_t0.elapsed().as_secs_f64();
            ui::print_ready_card(&card);
        }));
    let opts = server::ServerOptions {
        api_key: args.api_key,
        tok: Some(tok_arc),
        vision_enabled: !args.no_vision,
        telemetry,
        video_cfg: Some(video_cfg),
        default_reasoning_strength,
        thinking_answer_reserve,
        on_ready,
        ..server::ServerOptions::default()
    };
    let addr: std::net::SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    ui::startup_progress("starting", 99, "binding http");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let http_result = rt.block_on(server::run_http_server_with_options(addr, state.clone(), opts));
    // Join the GPU scheduler before anything else tears down: the
    // thread still owns the engine, CUDA graphs/buffers/streams and
    // the SQLite disk tier, and may forward disk-prune events into
    // `diagnostics_sink`. Joining here (while `rt` and `state` are
    // still alive) guarantees those drops run on a live process
    // instead of racing CRT/CUDA-DLL teardown in `main()` -- the
    // Windows graceful-shutdown `0xC0000005`. Only then drain the
    // diagnostics writer, on success and on error alike.
    state.sched.shutdown_and_join();
    if let Some(sink) = &diagnostics_sink {
        sink.flush_and_shutdown();
    }
    http_result?;
    Ok(())
}

