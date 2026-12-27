//! `Serve` subcommand: drafter/vision setup, scheduler spawn, and HTTP server.

use crate::chat;
use crate::cuda;
use crate::dflash::DFlash2Drafter;
use crate::engine::GlimmerEngine;
use crate::scheduler;
use crate::server;
use crate::tokenizer::Tokenizer;
use crate::vision;
use anyhow::{bail, Result};

pub fn run_serve(eng: GlimmerEngine, tok: Tokenizer, draft_path: std::path::PathBuf, mmproj_path: std::path::PathBuf, max_slots: usize, host: String, port: u16, alias: String, no_draft: bool, no_vision: bool, mmproj_vram_swap: bool, draft_slots: usize, mixed_batch: usize) -> Result<()> {
if !no_draft && !draft_path.exists() {
    bail!(
        "DFlash-2 drafter GGUF not found at {} (pass --no-draft to run without speculation)",
        draft_path.display()
    );
}
if !no_vision && !mmproj_path.exists() {
    bail!(
        "mmproj GGUF not found at {} (pass --no-vision to disable vision)",
        mmproj_path.display()
    );
}
let draft_swap_cfg = if !no_draft {
    let ds = draft_slots.min(max_slots).max(1);
    Some((draft_path.clone(), ds))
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
        Some(vision::VisionEncoder::load(&mmproj_path)?)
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

let parked_vision = if vision.is_none() && !no_vision {
    match vision::ParkedVision::load(&mmproj_path) {
        Ok(pv) => {
            tracing::info!("vision weights wait in host RAM ({} MiB), copied to the GPU per image", pv.weight_bytes() >> 20);
            Some(pv)
        }
        Err(e) => {
            tracing::warn!("cannot keep vision weights in host RAM ({}), loading them from disk per image", e);
            None
        }
    }
} else {
    None
};

let mmproj_swap_path = if vision.is_none() && parked_vision.is_none() && !no_vision {
    tracing::info!("1M/Tight-VRAM Vision Swap ENABLED (on-demand load/drop from {})", mmproj_path.display());
    Some(mmproj_path.clone())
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
    parked_vision,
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
    Ok(())
}
