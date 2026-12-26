//! Screened DFlash-2 LM Head: subspace projection (`R = 768`, 3 QE groups),
//! histogram shortlist (`WANT = 256`, `PICK_MOST = 512`), and exact top-16
//! re-scoring against `W_out` (`WeightMat::Qe`, `WeightMat::Legacy`, `MixedIq`).

use crate::cuda::{vram_info, DevBuf};
use crate::engine::{GlimmerEngine, ModelBackend};
use crate::ffi::{glimmer_dflash_screen_forward, glimmer_dflash_screen_init};
use crate::weights::WeightMat;
use anyhow::{bail, Result};
use std::ffi::c_void;
use std::time::Instant;

pub const DF_SCREEN_RANK: usize = 768;
pub const DF_SCREEN_GROUPS: usize = DF_SCREEN_RANK / 256; // 3 whole QE groups
pub const DF_SCREEN_VOCAB: usize = 202048;
pub const DF_SCREEN_EMBD: usize = 6656;
pub const DF_SCREEN_PICK_MOST: usize = 512;
pub const DF_SCREEN_MAX_M: usize = 64;
const MIN_FREE_VRAM_FOR_SCREEN: usize = 1024 * 1024 * 1024;

pub struct DraftScreen {
    pub basis_f16: DevBuf,     // [768, 6656] fp16 (9.75 MiB)
    pub w_screen_w: DevBuf,    // [12628 * 3 * 2048] u8 (73.99 MiB)
    pub w_screen_os: DevBuf,   // [12628 * 3 * 32] u16 (2.31 MiB)
    pub w_screen_grid: DevBuf, // [202048] f32 (0.77 MiB)
    pub x_low_f16: DevBuf,     // [64, 768] fp16
    pub x_low_xq: DevBuf,      // [3 * 8 * 256 * 8] u8
    pub x_low_xs: DevBuf,      // [3 * 64 * 4] u8
    pub x_low_sx: DevBuf,      // [64 * 4] u8
    pub gmx_part: DevBuf,      // [64 * 4] float2
    pub pick_list: DevBuf,     // [64 * 512] i32
    pub pick_count: DevBuf,    // [64] i32
    pub vram_bytes: usize,
    pub init_ms: f64,
}

fn output_mat_args(backend: &ModelBackend) -> (i32, *const c_void, *const c_void, *const c_void) {
    match backend {
        ModelBackend::Q4Tc(w) => match &w.output {
            WeightMat::Qe(q) => (0, q.w.ptr, q.os.ptr, q.grid.ptr),
            WeightMat::Legacy(tc) => (1, tc.w.ptr, tc.s.ptr, tc.z.ptr),
        },
        ModelBackend::MixedIq(w) => (
            2 + w.output.kind as i32,
            w.output.data.ptr,
            std::ptr::null(),
            std::ptr::null(),
        ),
    }
}

impl DraftScreen {
    /// Build the screened LM head on GPU using 3 iterations of randomized
    /// subspace iteration on `G = W_out^T @ W_out`. Opt-in via
    /// `GLIMMER_DRAFT_SCREEN=1` (default off: on Muse-Glimmer-1.5-30B's
    /// flat-spectrum LM head, unweighted rank-768 recall@16 is ~79.6% and
    /// tile-interleaved row rescoring does not beat full `glimmer_q4tcqe_matmul`).
    /// Also skips when free VRAM < 1024 MiB.
    pub fn try_init(eng: &GlimmerEngine) -> Result<Option<Self>> {
        if std::env::var("GLIMMER_DRAFT_SCREEN").ok().as_deref() != Some("1") {
            return Ok(None);
        }
        let (free, _) = vram_info()?;
        if free < MIN_FREE_VRAM_FOR_SCREEN {
            tracing::info!(
                "DraftScreen skipped: {:.1} MiB free < 1024 MiB guard",
                free as f64 / (1024.0 * 1024.0)
            );
            return Ok(None);
        }
        let t0 = Instant::now();
        let n_tiles = DF_SCREEN_VOCAB / 16;
        let max_nt = DF_SCREEN_MAX_M / 8;

        let basis_f16 = DevBuf::alloc(DF_SCREEN_RANK * DF_SCREEN_EMBD * 2)?;
        let w_screen_w = DevBuf::alloc(n_tiles * DF_SCREEN_GROUPS * 2048)?;
        let w_screen_os = DevBuf::alloc(n_tiles * DF_SCREEN_GROUPS * 32 * 2)?;
        let w_screen_grid = DevBuf::alloc(DF_SCREEN_VOCAB * 4)?;
        let x_low_f16 = DevBuf::alloc(DF_SCREEN_MAX_M * DF_SCREEN_RANK * 2)?;
        let x_low_xq = DevBuf::alloc(DF_SCREEN_GROUPS * max_nt * 256 * 8)?;
        let x_low_xs = DevBuf::alloc(DF_SCREEN_GROUPS * DF_SCREEN_MAX_M * 4)?;
        let x_low_sx = DevBuf::alloc(DF_SCREEN_MAX_M * 4)?;
        let gmx_part = DevBuf::alloc(DF_SCREEN_MAX_M * 4 * 8)?;
        let pick_list = DevBuf::alloc(DF_SCREEN_MAX_M * DF_SCREEN_PICK_MOST * 4)?;
        let pick_count = DevBuf::alloc(DF_SCREEN_MAX_M * 4)?;

        let (w_kind, w0, w1, w2) = output_mat_args(&eng.backend);
        let rc = unsafe {
            glimmer_dflash_screen_init(
                w_kind,
                w0,
                w1,
                w2,
                basis_f16.ptr,
                w_screen_w.ptr,
                w_screen_os.ptr,
                w_screen_grid.ptr,
                eng.stream.raw,
            )
        };
        if rc != 0 {
            bail!("glimmer_dflash_screen_init failed with rc={}", rc);
        }
        let vram_bytes = basis_f16.bytes
            + w_screen_w.bytes
            + w_screen_os.bytes
            + w_screen_grid.bytes
            + x_low_f16.bytes
            + x_low_xq.bytes
            + x_low_xs.bytes
            + x_low_sx.bytes
            + gmx_part.bytes
            + pick_list.bytes
            + pick_count.bytes;
        let init_ms = t0.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            "DraftScreen initialized: rank={} (3 QE groups), {:.2} MiB persistent VRAM, {:.1} ms",
            DF_SCREEN_RANK,
            vram_bytes as f64 / (1024.0 * 1024.0),
            init_ms,
        );
        Ok(Some(Self {
            basis_f16,
            w_screen_w,
            w_screen_os,
            w_screen_grid,
            x_low_f16,
            x_low_xq,
            x_low_xs,
            x_low_sx,
            gmx_part,
            pick_list,
            pick_count,
            vram_bytes,
            init_ms,
        }))
    }

    /// CUDA-Graph-safe screened LM head + exact top-16 into `eng.scratch.topk_ids`/`topk_vals`.
    pub fn forward(
        &self,
        eng: &GlimmerEngine,
        h_norm: *const c_void,
        out_rows: usize,
        out_pad: usize,
        stream: *mut c_void,
    ) {
        let (w_kind, w0, w1, w2) = output_mat_args(&eng.backend);
        unsafe {
            glimmer_dflash_screen_forward(
                w_kind,
                w0,
                w1,
                w2,
                self.basis_f16.ptr,
                self.w_screen_w.ptr,
                self.w_screen_os.ptr,
                self.w_screen_grid.ptr,
                h_norm,
                self.x_low_f16.ptr,
                self.x_low_xq.ptr,
                self.x_low_xs.ptr,
                self.x_low_sx.as_mut_ptr(),
                eng.scratch.logits_raw.ptr,
                self.gmx_part.ptr,
                self.pick_list.as_mut_ptr(),
                self.pick_count.as_mut_ptr(),
                eng.scratch.topk_ids.as_mut_ptr(),
                eng.scratch.topk_vals.as_mut_ptr(),
                out_rows as i32,
                out_pad as i32,
                stream,
            );
        }
    }
}
