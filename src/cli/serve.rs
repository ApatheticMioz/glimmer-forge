//! `Serve` subcommand: CLI args, validation, drafter/vision setup, scheduler spawn, and HTTP server.

use crate::chat;
use crate::cuda;
use crate::dflash::DFlash2Drafter;
use crate::engine::GlimmerEngine;
use crate::radix::{DiscoveredBlock, DiskKvTier};
use crate::scheduler;
use crate::server;
use crate::tokenizer::Tokenizer;
use crate::video::{self, VideoConfig};
use crate::vision;
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum VisionMode {
    Auto,
    Parked,
    Resident,
}

#[derive(clap::Args, Debug, Clone)]
pub struct ServeArgs {
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = 18020)]
    pub port: u16,
    #[arg(long, default_value = "muse-glimmer-1.5-30b")]
    pub alias: String,
    #[arg(long, default_value_t = false)]
    pub no_draft: bool,
    #[arg(long, default_value_t = false)]
    pub no_vision: bool,
    #[arg(long, default_value_t = false)]
    pub mmproj_vram_swap: bool,
    #[arg(long, default_value_t = 8)]
    pub draft_slots: usize,
    #[arg(long, default_value_t = 512)]
    pub mixed_batch: usize,
    #[arg(long, value_enum, default_value_t = VisionMode::Auto)]
    pub vision_mode: VisionMode,
    #[arg(long, env = "GLIMMER_KV_RAM_MIB", default_value_t = 0)]
    pub kv_ram_mib: usize,
    #[arg(long, env = "GLIMMER_KV_CACHE_DIR")]
    pub kv_cache_dir: Option<PathBuf>,
    #[arg(long, env = "GLIMMER_KV_CACHE_DISK_GIB", default_value_t = 0)]
    pub kv_cache_disk_gib: u64,
    /// Minimum free volume space (GiB) the disk KV tier defends. When unset,
    /// defaults to 1/16 of the volume, clamped to [8 GiB, 32 GiB].
    #[arg(long)]
    pub kv_cache_disk_min_free_gib: Option<f64>,
    /// MiB fallback for `--kv-cache-disk-min-free-gib` (env only).
    #[arg(long, env = "GLIMMER_KV_DISK_MIN_FREE_MIB", hide = true)]
    pub kv_cache_disk_min_free_mib: Option<u64>,
    /// Optional API key for HTTP authentication (wired into `server::build_router_with_key`).
    #[arg(long, env = "GLIMMER_API_KEY")]
    pub api_key: Option<String>,
    /// Optional directory containing external `ffmpeg` and `ffprobe` binaries for MP4 frame extraction.
    #[arg(long, env = "GLIMMER_VIDEO_FFMPEG_DIR")]
    pub video_ffmpeg_dir: Option<PathBuf>,
    /// Maximum number of frames extracted per input video.
    #[arg(long, default_value_t = video::DEFAULT_MAX_VIDEO_FRAMES)]
    pub max_video_frames: usize,
    /// Target frame sampling rate (fps) for input video frame extraction.
    #[arg(long, default_value_t = video::DEFAULT_VIDEO_FPS)]
    pub video_fps: f64,
}

impl ServeArgs {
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
    if args.kv_cache_dir.is_some() != (args.kv_cache_disk_gib > 0) {
        bail!(
            "--kv-cache-dir and --kv-cache-disk-gib (> 0) must be set together: both are required for the disk KV tier, and neither may be set alone"
        );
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
    let _ = crate::radix::resolve_snap_budget_bytes().map_err(|e| anyhow::anyhow!(e))?;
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
    args: ServeArgs,
    kv_disk_fingerprint: Option<u128>,
) -> Result<()> {
    validate_serve_args(&args, draft_path.as_deref(), mmproj_path.as_deref())?;
    let video_cfg = args.build_video_config()?;
    tracing::info!(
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
        let ds = args.draft_slots.min(max_slots).max(1);
        Some((path, ds))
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
                tracing::info!(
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
                    tracing::info!(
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
    }

    let default_reasoning_strength =
        server::resolve_default_reasoning_effort().map_err(|e| anyhow::anyhow!(e))?;

    let mmproj_swap_path = if vision.is_none() && parked_vision.is_none() && !args.no_vision {
        let mm_path = mmproj_path.expect("validated by validate_serve_args");
        tracing::info!(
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
    let control_ids = chat::MuseControlIds::from_tokenizer(&tok);
    let tok_arc = std::sync::Arc::new(tok);
    let telemetry = std::sync::Arc::new(server::PromTelemetry::default());
    let disk_tier: Option<(DiskKvTier, Vec<DiscoveredBlock>, Vec<u64>)> =
        if args.kv_cache_dir.is_some() && args.kv_cache_disk_gib > 0 {
            let dir = args.kv_cache_dir
                .as_deref()
                .expect("checked by kv_cache_dir.is_some()");
            let fp = kv_disk_fingerprint.ok_or_else(|| {
                anyhow::anyhow!(
                    "kv_disk_fingerprint required when --kv-cache-dir is set (computed in main)"
                )
            })?;
            let (tier, blocks, snaps) = DiskKvTier::open_with_reserve(
                dir,
                fp,
                args.kv_cache_disk_gib.saturating_mul(1024 * 1024 * 1024),
                args.kv_disk_min_free_bytes(),
            )?;
            Some((tier, blocks, snaps))
        } else {
            None
        };
    let sched = scheduler::spawn_scheduler(
        eng,
        drafter,
        vision,
        parked_vision,
        mmproj_swap_path,
        draft_swap_cfg,
        tok_arc.clone(),
        args.alias,
        args.mixed_batch,
        telemetry.clone(),
        args.kv_ram_mib.saturating_mul(1024 * 1024),
        disk_tier,
    );
    let state = std::sync::Arc::new(server::AppState {
        sched,
        aliases,
        raw_turn_cache: std::sync::RwLock::new(chat::RawTurnCache::default()),
        control_ids,
    });
    let opts = server::ServerOptions {
        api_key: args.api_key,
        tok: Some(tok_arc),
        vision_enabled: !args.no_vision,
        telemetry,
        video_cfg: Some(video_cfg),
        default_reasoning_strength,
        ..server::ServerOptions::default()
    };
    let addr: std::net::SocketAddr = format!("{}:{}", args.host, args.port).parse()?;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    rt.block_on(server::run_http_server_with_options(addr, state, opts))?;
    Ok(())
}
