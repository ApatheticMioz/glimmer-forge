//! `GlimmerEngine`, `ModelBackend`, KV constants, constructors, and the
//! `launch_*` kernel-launch helpers. Forward passes live in `forward_*`,
//! graph/step logic in `graph`, benchmarks in `bench_ops`.

use crate::config::ModelConfig;
use crate::cuda::{vram_info, Event, GraphExec, Stream};
use crate::ffi::*;
use crate::gguf::{ggml_type_name, GgufFile};
use crate::iq::{BlockKind, MixedIqWeights, MixedMatrix};
use crate::weights::{LoraGroup, Q4TcMatrix, ResidualProjection, TargetLora, TargetWeights, WeightMat};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::ffi::c_void;

mod bench_layers;
mod bench_ops;
mod bench_roofline;
mod forward_iq;
mod forward_q4tc;
mod graph;
mod kv_groups;
mod lm_head;
mod kv_pool;
mod q4tc_layers;
mod scratch;

pub use kv_pool::{PagedKvPool, SwaKvType};
pub use scratch::ScratchArena;
pub(crate) use forward_q4tc::Q4tcLayerCtx;
pub(crate) use graph::{
    plan_cache_room, DRAFT_GRAPH_CACHE_METRICS, GRAPH_CACHE_METRICS, GRAPH_MIN_FREE_BYTES,
};
#[cfg(test)]
pub(crate) use kv_groups::detect_kv_group_size;

pub const KV_GLOBAL_PAGE: usize = 128;
pub const KV_GLOBAL_LAYER_BYTES: usize = 40960;
/// Q8_0 SWA layer bytes per 64-token page (2 heads x 17,408 B/head).
pub const KV_SWA_LAYER_BYTES: usize = 34816;
/// Q4_1 SWA per K or V plane per 64-token page: 64*64 qs + 64*4*4 dm bytes.
pub const KV_SWA_Q4_1_PLANE_BYTES: usize = 5120;
/// Q4_1 SWA head bytes per 64-token page (K plane + V plane).
pub const KV_SWA_Q4_1_HEAD_BYTES: usize = 2 * KV_SWA_Q4_1_PLANE_BYTES;
/// Q4_1 SWA layer bytes per 64-token page (2 heads x 10,240 B/head).
pub const KV_SWA_Q4_1_LAYER_BYTES: usize = 20480;
pub const MAX_TOPK: usize = 64;
/// MixedIq W8A8 crossover, single home: `forward_iq.rs` (`use_iq_w8a8`)
/// and `bench_roofline.rs` (`w8a8_active`) both read this constant.
/// IQ-QE serves `M = 5..=255` when W8A8 scratch is present; at
/// `M >= 256` pure single-quant W8A8 avoids dual-quantization overhead.
pub const IQ_W8A8_MIN_M: usize = 256;

/// Platform default minimum free VRAM (MiB) required after weights, KV, and
/// scratch allocation. Windows keeps a larger reserve for WDDM shared
/// memory; Linux uses a smaller reserve. Override with
/// `--min-free-vram-mib` or `GLIMMER_MIN_FREE_VRAM_MIB` (0 disables the check).
#[cfg(windows)]
pub const DEFAULT_MIN_FREE_VRAM_MIB: usize = 512;
#[cfg(not(windows))]
pub const DEFAULT_MIN_FREE_VRAM_MIB: usize = 256;

/// Resolve the minimum free VRAM (MiB) from a CLI value and an already-read
/// `GLIMMER_MIN_FREE_VRAM_MIB` value. Pure and CPU-safe: no environment or
/// CUDA access, so it is unit-testable without a GPU.
///
/// The CLI value strictly overrides the environment value, including when
/// the environment value is invalid. `0` disables the headroom check.
/// A non-numeric environment value fails loudly.
///
pub fn resolve_min_free_vram_mib_from(
    cli_mib: Option<usize>,
    env_val: Option<&str>,
) -> Result<usize> {
    let mib = if let Some(mib) = cli_mib {
        mib
    } else {
        match env_val {
            None => DEFAULT_MIN_FREE_VRAM_MIB,
            Some(raw) => match raw.trim().parse::<usize>() {
                Ok(mib) => mib,
                Err(_) => bail!(
                    "invalid GLIMMER_MIN_FREE_VRAM_MIB={raw:?}: expected a non-negative integer number of MiB (0 disables the VRAM headroom check); use --min-free-vram-mib to override"
                ),
            },
        }
    };
    // Fail fast, before any CUDA allocation, on values that would overflow
    // the MiB -> byte conversion in the headroom guard.
    min_free_vram_bytes(mib)?;
    Ok(mib)
}

/// Convert a minimum-free-VRAM MiB value to bytes, rejecting values that
/// would overflow `usize` instead of saturating silently.
///
pub fn min_free_vram_bytes(min_free_vram_mib: usize) -> Result<usize> {
    min_free_vram_mib.checked_mul(1024 * 1024).ok_or_else(|| {
        anyhow::anyhow!(
            "min_free_vram_mib={min_free_vram_mib} MiB overflows usize when converted to bytes (maximum is {} MiB); use --min-free-vram-mib or GLIMMER_MIN_FREE_VRAM_MIB with a smaller value",
            usize::MAX / (1024 * 1024)
        )
    })
}

/// Resolve the minimum free VRAM (MiB), reading `GLIMMER_MIN_FREE_VRAM_MIB`
/// only when `cli_mib` is `None`. The CLI value strictly overrides the
/// environment value; `0` disables the headroom check.
///
pub fn resolve_min_free_vram_mib(cli_mib: Option<usize>) -> Result<usize> {
    if let Some(mib) = cli_mib {
        min_free_vram_bytes(mib)?;
        return Ok(mib);
    }
    match std::env::var("GLIMMER_MIN_FREE_VRAM_MIB") {
        Ok(raw) => resolve_min_free_vram_mib_from(None, Some(&raw)),
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_MIN_FREE_VRAM_MIB),
        Err(e) => bail!("failed to read GLIMMER_MIN_FREE_VRAM_MIB: {e}"),
    }
}

pub enum ModelBackend {
    Q4Tc(TargetWeights),
    MixedIq(MixedIqWeights),
}

impl ModelBackend {
    #[inline]
    pub fn cfg(&self) -> &ModelConfig {
        match self {
            ModelBackend::Q4Tc(w) => &w.cfg,
            ModelBackend::MixedIq(w) => &w.cfg,
        }
    }

    #[inline]
    pub fn is_mixed(&self) -> bool {
        matches!(self, ModelBackend::MixedIq(_))
    }

    pub fn load(g: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let emb_raw = g
            .tensors
            .get("token_embd.weight")
            .ok_or_else(|| anyhow::anyhow!("missing tensor: token_embd.weight"))?
            .raw_type;
        let out_raw = g
            .tensors
            .get("output.weight")
            .ok_or_else(|| anyhow::anyhow!("missing tensor: output.weight"))?
            .raw_type;

        let mut all_q4k = emb_raw == 12 && out_raw == 12;
        let emb_supported = emb_raw == 30 || BlockKind::from_raw_type(emb_raw).is_some();
        let mut all_mixed_supported =
            emb_supported && BlockKind::from_raw_type(out_raw).is_some();
        let mut first_unsupported: Option<(String, u32)> = if !emb_supported {
            Some(("token_embd.weight".to_string(), emb_raw))
        } else if BlockKind::from_raw_type(out_raw).is_none() {
            Some(("output.weight".to_string(), out_raw))
        } else {
            None
        };

        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            for suf in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_gate.weight",
                "attn_output.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                let tname = format!("{}.{}", p, suf);
                let rt = g
                    .tensors
                    .get(&tname)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor: {}", tname))?
                    .raw_type;
                if rt != 12 {
                    all_q4k = false;
                }
                let kv_transcode = (suf == "attn_k.weight" || suf == "attn_v.weight")
                    && (rt == 13 || rt == 14);
                if BlockKind::from_raw_type(rt).is_none() && !kv_transcode {
                    all_mixed_supported = false;
                    if first_unsupported.is_none() {
                        first_unsupported = Some((tname, rt));
                    }
                }
            }
        }

        if all_q4k {
            tracing::debug!("Detected Profile 1 (uniform Q4_K) model backend");
            Ok(Self::Q4Tc(TargetWeights::load(g, cfg)?))
        } else if all_mixed_supported {
            tracing::debug!("Detected Profile 2 (MixedIq host BF16 embd + mixed IQ/K) model backend");
            Ok(Self::MixedIq(MixedIqWeights::load(g, cfg)?))
        } else {
            let detail = match &first_unsupported {
                Some((name, rt)) => format!(
                    "; unsupported tensor '{}' type {} (raw_type={})",
                    name,
                    ggml_type_name(*rt),
                    rt
                ),
                None => String::new(),
            };
            bail!(
                "unsupported GGUF weight layout (token_embd raw_type={}, output raw_type={}): \
                 expected either Profile 1 (uniform Q4_K across all tensors) or Profile 2 (BF16 or \
                 supported quantized token_embd with a MixedIq BlockKind + supported IQ/K layer \
                 matrices; Q5_K/Q6_K are accepted only on attn_k/attn_v){}",
                emb_raw,
                out_raw,
                detail
            );
        }
    }
}

pub struct GlimmerEngine {
    pub backend: ModelBackend,
    pub lora: Option<TargetLora>,
    pub projection: Option<ResidualProjection>,
    pub kv: PagedKvPool,
    pub scratch: ScratchArena,
    pub stream: Stream,
    pub graphs: HashMap<(usize, usize, bool, i32, bool), GraphExec>, // (M, kv_bucket, capture_taps, kv_group_size, need_lse)
    pub last_topk_lse: Vec<f32>,
    pub(crate) last_fwd_m: usize,
    pub(crate) last_fwd_logit_rows: usize,
    pub(crate) last_logits_raw_start: usize,
    pub(crate) last_logits_raw_count: usize,
    pub pf_slot: u8,
    pub pf_used: [bool; 2],
    pub pf_ev: [Option<Event>; 2],
}

impl GlimmerEngine {

    #[inline]
    pub fn cfg(&self) -> &ModelConfig {
        self.backend.cfg()
    }

    pub fn new_with_lora(
        backend: ModelBackend,
        lora: Option<TargetLora>,
        max_global_tokens: usize,
        max_swa_slots: usize,
        max_batch: usize,
        swa_kv_type: SwaKvType,
        min_free_vram_mib: usize,
    ) -> Result<Self> {
        // Reject overflowing MiB values before any allocation.
        min_free_vram_bytes(min_free_vram_mib)?;
        if backend.is_mixed() && lora.is_some() {
            bail!("--lora / --lora-scaled is supported for Profile 1 (Q4TC) only; incompatible with Profile 2 (MixedIq)");
        }
        crate::cli::ui::startup_progress(
            "kv pool",
            73,
            &format!("{} tok", crate::cli::ui::fmt_int(max_global_tokens)),
        );
        let kv = PagedKvPool::new(backend.cfg(), max_global_tokens, max_swa_slots, swa_kv_type)?;
        let ptbl_cap = max_swa_slots.saturating_mul(kv.max_global_pages).max(131072);
        crate::cli::ui::startup_progress("scratch", 76, "allocating arena");
        let scratch = ScratchArena::new(max_batch, 128, ptbl_cap, backend.is_mixed())?;
        crate::cli::ui::startup_progress("scratch", 78, "ready");
        // Fail-loud headroom guard: never leave less than the resolved minimum
        // free dedicated VRAM after all allocations (0 disables the check).
        let (free_after, total_after) = vram_info()?;
        if min_free_vram_mib > 0 {
            let min_free_bytes = min_free_vram_bytes(min_free_vram_mib)?;
            if free_after < min_free_bytes {
                bail!(
                    "insufficient VRAM headroom after allocation: only {:.2}/{:.2} GiB free (< {} MiB / {:.2} GiB minimum free VRAM; set --min-free-vram-mib or GLIMMER_MIN_FREE_VRAM_MIB to a lower value, or 0 to disable the check); reduce --max-ctx/--max-slots/--max-batch",
                    free_after as f64 / (1024.0 * 1024.0 * 1024.0),
                    total_after as f64 / (1024.0 * 1024.0 * 1024.0),
                    min_free_vram_mib,
                    min_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
            tracing::debug!(
                "VRAM headroom after weights+KV+scratch: {:.2}/{:.2} GiB free (>= {} MiB / {:.2} GiB minimum free VRAM OK)",
                free_after as f64 / (1024.0 * 1024.0 * 1024.0),
                total_after as f64 / (1024.0 * 1024.0 * 1024.0),
                min_free_vram_mib,
                min_free_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            tracing::debug!(
                "VRAM headroom check disabled (--min-free-vram-mib / GLIMMER_MIN_FREE_VRAM_MIB = 0): {:.2}/{:.2} GiB free after weights+KV+scratch",
                free_after as f64 / (1024.0 * 1024.0 * 1024.0),
                total_after as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let stream = Stream::new()?;
        Ok(Self {
            backend,
            lora,
            projection: None,
            kv,
            scratch,
            stream,
            graphs: HashMap::new(),
            last_topk_lse: Vec::new(),
            last_fwd_m: 0,
            last_fwd_logit_rows: 0,
            last_logits_raw_start: 0,
            last_logits_raw_count: 0,
            pf_slot: 0,
            pf_used: [false, false],
            pf_ev: [None, None],
        })
    }

    /// Whether a residual projection may run on this backend: only the
    /// Profile 1 QE path (first-layer `qkvg` and `output` both QE). Pure
    /// predicate over the three facts `set_projection` checks, so the
    /// non-QE rejection is unit-testable without a GPU-resident backend.
    fn projection_supported(is_mixed: bool, qkvg_qe: bool, output_qe: bool) -> bool {
        !is_mixed && qkvg_qe && output_qe
    }

    /// Enable a residual projection. Call before the first forward: captured
    /// CUDA graphs bake in the kernel choice, so enabling it clears any
    /// graphs captured without it. Only the QE path has it.
    pub fn set_projection(&mut self, projection: ResidualProjection) -> Result<()> {
        let supported = match &self.backend {
            ModelBackend::Q4Tc(w) => Self::projection_supported(
                false,
                matches!(w.layers[0].qkvg, WeightMat::Qe(_)),
                matches!(w.output, WeightMat::Qe(_)),
            ),
            ModelBackend::MixedIq(_) => false,
        };
        if !supported {
            bail!("--control-vector-project needs Profile 1 weights on the QE path (incompatible with Profile 2 and GLIMMER_QE=0)");
        }
        self.graphs.clear();
        self.projection = Some(projection);
        Ok(())
    }

    /// Unit direction and dose for the output of layer `il`; null when the
    /// layer is not projected (no projection, or no direction for `il`).
    /// The null is paired with dose 0.0, which the project kernel wrapper
    /// treats as the plain kernel.
    #[inline]
    fn projection_for(&self, il: usize) -> (*const f32, f32) {
        self.projection
            .as_ref()
            .and_then(|p| p.directions[il].as_ref().map(|d| (d.as_ptr(), p.dose)))
            .unwrap_or((std::ptr::null(), 0.0))
    }

    /// Apply one stacked [`LoraGroup`]: one A projection over the whole
    /// group (tensor-core when eligible, tiled otherwise), then one B add
    /// per slice, each reading its `rank_offset` segment of `H`.
    #[inline]
    fn apply_lora_group(&self, lora: &TargetLora, group: &LoraGroup, y_ptr: *mut c_void, y_stride: usize, m: usize) {
        if m <= 64 && group.slices.len() <= 4 {
            let empty = LoraSliceDesc {
                b: std::ptr::null(),
                out_dim: 0,
                rank: 0,
                rank_offset: 0,
                out_offset: 0,
                eff_scale: 0.0,
            };
            let mut slices = [empty; 4];
            let mut total_n_tiles = 0i32;
            for (i, s) in group.slices.iter().enumerate() {
                slices[i] = LoraSliceDesc {
                    b: s.b.ptr,
                    out_dim: s.out_dim as i32,
                    rank: s.rank as i32,
                    rank_offset: s.rank_offset as i32,
                    out_offset: s.out_offset as i32,
                    eff_scale: s.eff_scale,
                };
                total_n_tiles += s.out_dim.div_ceil(64) as i32;
            }
            let desc = LoraGroupDesc {
                n_slices: group.slices.len() as i32,
                total_n_tiles,
                slices,
            };
            let ok = unsafe {
                crate::cuda::trace_operation("launch", "glimmer_lora_apply_group_fast");
                glimmer_lora_apply_group_fast(
                    group.a_stacked.ptr,
                    lora.x_buf.ptr,
                    lora.h_f16_buf.as_mut_ptr(),
                    y_ptr,
                    m as i32,
                    group.total_rank as i32,
                    group.in_dim as i32,
                    y_stride as i32,
                    &desc,
                    self.stream.raw,
                )
            };
            if ok != 0 {
                return;
            }
        }
        let use_tc = group.use_tensor_core(m) as i32;
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_lora_a_stacked");
            glimmer_lora_a_stacked(
                group.a_stacked.ptr,
                lora.x_buf.ptr,
                lora.h_f16_buf.as_mut_ptr(),
                lora.h_f32_buf.as_mut_ptr(),
                m as i32,
                group.total_rank as i32,
                group.in_dim as i32,
                use_tc,
                self.stream.raw,
            );
            for s in &group.slices {
                crate::cuda::trace_operation("launch", "glimmer_lora_b_add_slice");
                glimmer_lora_b_add_slice(
                    s.b.ptr,
                    lora.h_f16_buf.as_ptr(),
                    lora.h_f32_buf.as_ptr(),
                    y_ptr,
                    m as i32,
                    s.out_dim as i32,
                    s.rank as i32,
                    s.rank_offset as i32,
                    group.total_rank as i32,
                    y_stride as i32,
                    s.out_offset as i32,
                    s.eff_scale,
                    use_tc,
                    self.stream.raw,
                );
            }
        }
    }

    /// Sequential `lm_head` apply: one `glimmer_lora_a_stacked`, then one
    /// `glimmer_lora_b_add_slice` per slice. Bypasses
    /// `glimmer_lora_apply_group_fast` so stacked `output.weight` adapters
    /// (`out_offset == 0`) serialize instead of racing; stream-only, graph-safe.
    pub(super) fn apply_lora_group_seq(&self, lora: &TargetLora, group: &LoraGroup, y_ptr: *mut c_void, y_stride: usize, m: usize) {
        let use_tc = group.use_tensor_core(m) as i32;
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_lora_a_stacked");
            glimmer_lora_a_stacked(
                group.a_stacked.ptr,
                lora.x_buf.ptr,
                lora.h_f16_buf.as_mut_ptr(),
                lora.h_f32_buf.as_mut_ptr(),
                m as i32,
                group.total_rank as i32,
                group.in_dim as i32,
                use_tc,
                self.stream.raw,
            );
            for s in &group.slices {
                crate::cuda::trace_operation("launch", "glimmer_lora_b_add_slice");
                glimmer_lora_b_add_slice(
                    s.b.ptr,
                    lora.h_f16_buf.as_ptr(),
                    lora.h_f32_buf.as_ptr(),
                    y_ptr,
                    m as i32,
                    s.out_dim as i32,
                    s.rank as i32,
                    s.rank_offset as i32,
                    group.total_rank as i32,
                    y_stride as i32,
                    s.out_offset as i32,
                    s.eff_scale,
                    use_tc,
                    self.stream.raw,
                );
            }
        }
    }

}

impl GlimmerEngine {

    #[inline]
    fn launch_q4tc(&self, mat: &Q4TcMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize) {
        crate::cuda::trace_launch(
            "q4tc_matmul",
            (0, 0, 0),
            (0, 0, 0),
            0,
            self.stream.raw,
            m as u32,
            m_pad as u32,
            mat.rows as u32,
            mat.cols as u32,
            0,
        );
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_q4tc_matmul");
            glimmer_q4tc_matmul(
                mat.w.ptr,
                mat.s.ptr,
                mat.z.ptr,
                self.scratch.act_xq.ptr,
                self.scratch.act_ratios.as_ptr(),
                self.scratch.act_scales.as_ptr(),
                self.scratch.act_sums.ptr,
                y_ptr,
                m as i32,
                mat.rows as i32,
                mat.cols as i32,
                mat.slabs as i32,
                mat.groups_per_slab as i32,
                m_pad as i32,
                self.stream.raw,
            );
        }
    }

    #[inline]
    fn launch_mat(&self, mat: &WeightMat, y_ptr: *mut c_void, m: usize, m_pad: usize) {
        match mat {
            WeightMat::Qe(q) => unsafe {
                crate::cuda::trace_launch(
                    "gemm_q4tcqe",
                    (0, 0, 0),
                    (0, 0, 0),
                    0,
                    self.stream.raw,
                    m as u32,
                    m_pad as u32,
                    q.rows as u32,
                    q.cols as u32,
                    0,
                );
                crate::cuda::trace_operation("launch", "glimmer_q4tcqe_matmul");
                glimmer_q4tcqe_matmul(
                    q.w.ptr,
                    q.os.ptr,
                    q.grid.ptr,
                    self.scratch.act_xq.ptr,
                    self.scratch.act_ratios.ptr,
                    self.scratch.act_scales.as_ptr(),
                    y_ptr,
                    m as i32,
                    q.rows as i32,
                    q.cols as i32,
                    m_pad as i32,
                    self.stream.raw,
                );
            },
            WeightMat::Legacy(t) => self.launch_q4tc(t, y_ptr, m, m_pad),
        }
    }

    #[inline]
    fn launch_mat_glu(&self, mat: &WeightMat, y_ptr: *mut c_void, m: usize, m_pad: usize) {
        match mat {
            WeightMat::Qe(q) => unsafe {
                crate::cuda::trace_operation("launch", "glimmer_q4tcqe_matmul_glu");
                glimmer_q4tcqe_matmul_glu(
                    q.w.ptr,
                    q.os.ptr,
                    q.grid.ptr,
                    self.scratch.act_xq.ptr,
                    self.scratch.act_ratios.ptr,
                    self.scratch.act_scales.as_ptr(),
                    y_ptr,
                    m as i32,
                    q.rows as i32,
                    q.cols as i32,
                    m_pad as i32,
                    self.stream.raw,
                );
            },
            WeightMat::Legacy(t) => self.launch_q4tc(t, y_ptr, m, m_pad),
        }
    }

    #[inline]
    fn launch_mat_glu_split(&self, mat: &WeightMat, y_ptr: *mut c_void, m: usize, m_pad: usize) {
        match mat {
            WeightMat::Qe(q) => unsafe {
                crate::cuda::trace_operation("launch", "glimmer_q4tcqe_matmul_glu_split");
                glimmer_q4tcqe_matmul_glu_split(
                    q.w.ptr,
                    q.os.ptr,
                    q.grid.ptr,
                    self.scratch.act_xq.ptr,
                    self.scratch.act_ratios.ptr,
                    self.scratch.act_scales.as_ptr(),
                    y_ptr,
                    m as i32,
                    q.rows as i32,
                    q.cols as i32,
                    m_pad as i32,
                    self.stream.raw,
                );
            },
            WeightMat::Legacy(t) => self.launch_q4tc(t, y_ptr, m, m_pad),
        }
    }

    /// Legacy IQ GEMV (`glimmer_iq_matmul`): M = 1..=4 only. Callers
    /// with M >= 5 must use `launch_iq_qe` (or W8A8); the CUDA
    /// dispatch aborts on M >= 5.
    #[inline]
    fn launch_iq(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, m: usize, m_pad: usize) {
        crate::cuda::trace_launch(
            "gemm_iq",
            (0, 0, 0),
            (0, 0, 0),
            0,
            self.stream.raw,
            m as u32,
            m_pad as u32,
            mat.rows as u32,
            mat.cols as u32,
            0,
        );
        let sx32 = self.scratch.iq_sx32.as_ref().expect("iq_sx32 allocated for MixedIq").as_ptr();
        let xsum16 = self.scratch.iq_xsum16.as_ref().expect("iq_xsum16 allocated for MixedIq").ptr;
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_iq_matmul");
            glimmer_iq_matmul(
                mat.data.ptr,
                mat.rows as i32,
                mat.cols as i32,
                mat.kind as i32,
                self.scratch.act_xq.ptr,
                sx32,
                xsum16,
                y_ptr,
                y_stride as i32,
                m as i32,
                m_pad as i32,
                self.stream.raw,
            );
        }
    }

    /// QE activation `xq` buffer: `act_xq` (`[78][max_nt][256]` uint2 =
    /// `max_m_pad * 19968` B, one int8 per element), so it holds
    /// `m_pad * K` for every `K <= 19968` whenever `m_pad <= max_m_pad`.
    /// Unconditional: IQ-QE works even when `GLIMMER_IQ_W8A8=0` (no
    /// `w8a8_x_i8` scratch).
    #[inline]
    fn iq_qe_xq_ptr(&self) -> *mut c_void {
        self.scratch.act_xq.ptr
    }

    /// QE per-group minimum-offset (`xs8`, `short4`) buffer: `iq_xsum16`
    /// (`[624][max_m_pad]` short4 = `624 * max_m_pad * 8` B), the exact
    /// `xs8` buffer for every `K <= 19968` (`19968 / 256 = 78` groups
    /// per token, padded to the same 624-group layout).
    #[inline]
    pub(crate) fn iq_qe_xs8_ptr(&self) -> *mut c_void {
        self.scratch
            .iq_xsum16
            .as_ref()
            .expect("iq_xsum16 allocated for MixedIq")
            .ptr
    }

    /// QE per-token `sx` buffer: the first `m_pad` entries of
    /// `act_scales` (`[3][max_m_pad] f32`; QE `sx` is one scale per token,
    /// so only slab 0 / `m_pad <= max_m_pad` entries are ever written).
    #[inline]
    fn iq_qe_sx_ptr(&self) -> *mut f32 {
        self.scratch.act_scales.as_mut_ptr()
    }

    /// Single-pass IQ-QE GEMM for any of the 13 `BlockKind`s. `xq` is
    /// the int8 activation in `act_xq`, `xs8` the per-group minimum
    /// offset in `iq_xsum16`, and `sx` the per-token scale in the
    /// first `m_pad` entries of `act_scales`.
    #[inline]
    fn launch_iq_qe(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, m: usize, m_pad: usize) {
        crate::cuda::trace_launch(
            "gemm_iq_qe",
            (0, 0, 0),
            (0, 0, 0),
            0,
            self.stream.raw,
            m as u32,
            m_pad as u32,
            mat.rows as u32,
            mat.cols as u32,
            0,
        );
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_iq_qe_matmul");
            glimmer_iq_qe_matmul(
                mat.data.ptr,
                mat.kind as i32,
                self.iq_qe_xq_ptr(),
                self.iq_qe_xs8_ptr(),
                self.scratch.act_scales.as_ptr(),
                y_ptr,
                mat.rows as i32,
                mat.cols as i32,
                m as i32,
                m_pad as i32,
                y_stride as i32,
                self.stream.raw,
            );
        }
    }

    /// Fused Q8_0 K+V pair for the IQ-QE activation. `kv_rows` / `cols`
    /// come from `wk` (the K matrix); `wv` must share the same shape.
    #[inline]
    fn launch_iq_qe_q8_kv_pair(&self, wk: &MixedMatrix, wv: &MixedMatrix, yk: *mut c_void, yv: *mut c_void, y_stride: usize, m: usize, m_pad: usize) {
        assert!(
            wk.kind == BlockKind::Q8_0 && wv.kind == BlockKind::Q8_0,
            "launch_iq_qe_q8_kv_pair requires Q8_0 K and V (got {} and {})",
            wk.kind.name(),
            wv.kind.name()
        );
        assert!(wk.rows == wv.rows && wk.cols == wv.cols, "launch_iq_qe_q8_kv_pair requires matching K/V shapes");
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_iq_qe_q8_kv_pair_mma");
            glimmer_iq_qe_q8_kv_pair_mma(
                wk.data.ptr,
                wv.data.ptr,
                self.iq_qe_xq_ptr(),
                self.scratch.act_scales.as_ptr(),
                yk,
                yv,
                wk.rows as i32,
                wk.cols as i32,
                m as i32,
                m_pad as i32,
                y_stride as i32,
                self.stream.raw,
            );
        }
    }

    #[inline]
    fn launch_w8a8_iq(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, y_row_off: usize, m: usize) {
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_w8a8_iq_matmul");
            glimmer_w8a8_iq_matmul(
                mat.data.ptr,
                mat.rows as i32,
                mat.cols as i32,
                mat.kind as i32,
                self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                self.scratch.w8a8_x_scale.as_ref().unwrap().as_ptr(),
                self.scratch.w8a8_w_i8.as_ref().unwrap().ptr,
                self.scratch.w8a8_w_scale.as_ref().unwrap().as_mut_ptr(),
                self.scratch.w8a8_c_i32.as_ref().unwrap().ptr,
                y_ptr,
                y_stride as i32,
                y_row_off as i32,
                m as i32,
                self.scratch.w8a8_c_budget as i32,
                self.stream.raw,
            );
        }
    }

    #[inline]
    fn launch_w8a8_mm(&self, mat: &WeightMat, y_ptr: *mut c_void, m: usize) {
        let mat = match mat {
            WeightMat::Legacy(t) => t,
            WeightMat::Qe(_) => panic!("GLIMMER_W8A8=1 requires GLIMMER_QE=0"),
        };
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_w8a8_q4tc_matmul");
            glimmer_w8a8_q4tc_matmul(
                mat.w.ptr,
                mat.s.ptr,
                mat.z.ptr,
                self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                self.scratch.w8a8_x_scale.as_ref().unwrap().as_ptr(),
                self.scratch.w8a8_w_i8.as_ref().unwrap().ptr,
                self.scratch.w8a8_w_scale.as_ref().unwrap().as_mut_ptr(),
                self.scratch.w8a8_c_i32.as_ref().unwrap().ptr,
                y_ptr,
                m as i32,
                mat.rows as i32,
                mat.cols as i32,
                mat.slabs as i32,
                mat.groups_per_slab as i32,
                self.scratch.w8a8_c_budget as i32,
                self.stream.raw,
            );
        }
    }

}

impl GlimmerEngine {

    /// Execute the 52-layer Muse Glimmer 1.5 forward pass on `stream`.
    /// Uses 200+ TOPS WHT-256 cuBLAS INT8 prefill for `M >= 768` when allocated, and Q4Tc sm_86 kernels otherwise!
    pub fn enqueue_forward_with_taps(
        &self,
        m: usize,
        max_kv_len: usize,
        logit_rows: usize,
        capture_taps: bool,
        is_causal_prefill: bool,
        page_off_prefill: i32,
        stage_pos0: i32,
        kv_group_size: i32,
        vis_embds_ptr: *const c_void,
        need_lse: bool,
    ) -> Result<()> {
        match &self.backend {
            ModelBackend::Q4Tc(weights) => self.enqueue_forward_q4tc(
                weights,
                m,
                max_kv_len,
                logit_rows,
                capture_taps,
                is_causal_prefill,
                page_off_prefill,
                stage_pos0,
                kv_group_size,
                vis_embds_ptr,
                need_lse,
            ),
            ModelBackend::MixedIq(mixed) => self.enqueue_forward_mixed_iq(
                mixed,
                m,
                max_kv_len,
                logit_rows,
                capture_taps,
                is_causal_prefill,
                page_off_prefill,
                stage_pos0,
                kv_group_size,
                vis_embds_ptr,
                need_lse,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn platform_default_min_free_vram_mib() {
        #[cfg(windows)]
        assert_eq!(DEFAULT_MIN_FREE_VRAM_MIB, 512);
        #[cfg(not(windows))]
        assert_eq!(DEFAULT_MIN_FREE_VRAM_MIB, 256);
    }

    #[test]
    fn resolve_min_free_vram_mib_from_uses_platform_default_without_env() {
        assert_eq!(
            resolve_min_free_vram_mib_from(None, None).unwrap(),
            DEFAULT_MIN_FREE_VRAM_MIB
        );
    }

    #[test]
    fn resolve_min_free_vram_mib_from_parses_env_value() {
        assert_eq!(resolve_min_free_vram_mib_from(None, Some("128")).unwrap(), 128);
        assert_eq!(resolve_min_free_vram_mib_from(None, Some(" 512 ")).unwrap(), 512);
        assert_eq!(resolve_min_free_vram_mib_from(None, Some("2048")).unwrap(), 2048);
    }

    #[test]
    fn resolve_min_free_vram_mib_from_rejects_invalid_env_value() {
        for invalid in ["", "abc", "-1", "1.5", "512MiB", "  "] {
            let err = resolve_min_free_vram_mib_from(None, Some(invalid))
                .expect_err("invalid GLIMMER_MIN_FREE_VRAM_MIB must fail loudly");
            let msg = err.to_string();
            assert!(
                msg.contains("GLIMMER_MIN_FREE_VRAM_MIB"),
                "error must name the env var: {msg}"
            );
            assert!(
                msg.contains("--min-free-vram-mib"),
                "error must name the CLI override: {msg}"
            );
        }
    }

    #[test]
    fn resolve_min_free_vram_mib_from_cli_overrides_env() {
        assert_eq!(
            resolve_min_free_vram_mib_from(Some(128), Some("999")).unwrap(),
            128
        );
        // An invalid env value is ignored when the CLI value is present.
        assert_eq!(
            resolve_min_free_vram_mib_from(Some(128), Some("not-a-number")).unwrap(),
            128
        );
    }

    #[test]
    fn resolve_min_free_vram_mib_from_zero_disables_the_check() {
        assert_eq!(resolve_min_free_vram_mib_from(Some(0), Some("999")).unwrap(), 0);
        assert_eq!(resolve_min_free_vram_mib_from(None, Some("0")).unwrap(), 0);
    }

    #[test]
    fn resolve_min_free_vram_mib_cli_value_needs_no_env_read() {
        assert_eq!(resolve_min_free_vram_mib(Some(42)).unwrap(), 42);
        assert_eq!(resolve_min_free_vram_mib(Some(0)).unwrap(), 0);
    }

    #[test]
    fn projection_requires_profile1_qe_path() {
        // Only Profile 1 (non-MixedIq) with both `qkvg` and `output` QE.
        assert!(GlimmerEngine::projection_supported(false, true, true));
        // Profile 2 (MixedIq) is rejected even if its weights look QE.
        assert!(!GlimmerEngine::projection_supported(true, true, true));
        // GLIMMER_QE=0 legacy layouts are rejected on either weight.
        assert!(!GlimmerEngine::projection_supported(false, false, true));
        assert!(!GlimmerEngine::projection_supported(false, true, false));
        assert!(!GlimmerEngine::projection_supported(false, false, false));
    }

    #[test]
    fn min_free_vram_bytes_rejects_overflow() {
        assert_eq!(min_free_vram_bytes(0).unwrap(), 0);
        assert_eq!(min_free_vram_bytes(512).unwrap(), 512 * 1024 * 1024);
        let max_mib = usize::MAX / (1024 * 1024);
        assert_eq!(min_free_vram_bytes(max_mib).unwrap(), max_mib * 1024 * 1024);
        let err = min_free_vram_bytes(usize::MAX).expect_err("overflowing MiB must be rejected");
        assert!(
            err.to_string().contains("overflows usize"),
            "overflow error must be explicit: {err}"
        );
        assert!(resolve_min_free_vram_mib_from(Some(usize::MAX), None).is_err());
        assert!(resolve_min_free_vram_mib_from(None, Some(&usize::MAX.to_string())).is_err());
        assert!(resolve_min_free_vram_mib(Some(usize::MAX)).is_err());
    }
}
