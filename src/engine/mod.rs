//! `GlimmerEngine`, `ModelBackend`, KV constants, constructors, and the
//! `launch_*` kernel-launch helpers. Forward passes live in `forward_*`,
//! graph/step logic in `graph`, benchmarks in `bench_ops`.

use crate::config::ModelConfig;
use crate::cuda::{vram_info, Event, GraphExec, Stream};
use crate::ffi::*;
use crate::gguf::GgufFile;
use crate::iq::{BlockKind, MixedIqWeights, MixedMatrix};
use crate::weights::{LoraGroup, Q4TcMatrix, TargetLora, TargetWeights, WeightMat};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::ffi::c_void;

mod bench_layers;
mod bench_ops;
mod bench_roofline;
mod forward_iq;
mod forward_q4tc;
mod graph;
mod lm_head;
mod kv_pool;
mod q4tc_layers;
mod scratch;

pub use kv_pool::{PagedKvPool, SwaKvType};
pub use scratch::ScratchArena;
pub(crate) use forward_q4tc::Q4tcLayerCtx;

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
/// Raised from 128 to 192: at M = 128 the on-the-fly `W_i8` dequant
/// (~140 ms fixed overhead) dwarfs the GEMM (180.44 ms, 709 tok/s).
pub const IQ_W8A8_MIN_M: usize = 192;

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
        let mut all_mixed_supported =
            emb_raw == 30 && BlockKind::from_raw_type(out_raw).is_some();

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
                if BlockKind::from_raw_type(rt).is_none() {
                    all_mixed_supported = false;
                }
            }
        }

        if all_q4k {
            tracing::info!("Detected Profile 1 (uniform Q4_K) model backend");
            Ok(Self::Q4Tc(TargetWeights::load(g, cfg)?))
        } else if all_mixed_supported {
            tracing::info!("Detected Profile 2 (MixedIq BF16-host-embd + mixed IQ/K) model backend");
            Ok(Self::MixedIq(MixedIqWeights::load(g, cfg)?))
        } else {
            bail!(
                "unsupported GGUF weight layout (token_embd raw_type={}, output raw_type={}): \
                 expected either Profile 1 (uniform Q4_K across all tensors) or Profile 2 (BF16 token_embd + supported IQ/K layer matrices)",
                emb_raw,
                out_raw
            );
        }
    }
}

pub struct GlimmerEngine {
    pub backend: ModelBackend,
    pub lora: Option<TargetLora>,
    pub kv: PagedKvPool,
    pub scratch: ScratchArena,
    pub stream: Stream,
    pub graphs: HashMap<(usize, usize, bool, i32, bool), GraphExec>, // (M, kv_bucket, capture_taps, kv_group_size, need_lse)
    pub graph_used: HashMap<(usize, usize, bool, i32, bool), u64>, // last use of each graph, for LRU eviction
    pub graph_tick: u64,
    pub graph_cap: usize,
    pub graph_min_free: usize, // free VRAM (bytes) the graph cache must leave alone
    pub last_topk_lse: Vec<f32>,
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
    ) -> Result<Self> {
        if backend.is_mixed() && lora.is_some() {
            bail!("--lora / --lora-scaled is supported for Profile 1 (Q4TC) only; incompatible with Profile 2 (MixedIq)");
        }
        let kv = PagedKvPool::new(backend.cfg(), max_global_tokens, max_swa_slots, swa_kv_type)?;
        let ptbl_cap = max_swa_slots.saturating_mul(kv.max_global_pages).max(131072);
        let scratch = ScratchArena::new(max_batch, 64, ptbl_cap, backend.is_mixed())?;
        // WDDM zero-spillover fail-loud guard: never leave < 1.5 GiB free dedicated VRAM after all allocations.
        let (free_after, total_after) = vram_info()?;
        const MIN_FREE_WDDM_HEADROOM: usize = 1536 * 1024 * 1024;
        if free_after < MIN_FREE_WDDM_HEADROOM {
            bail!(
                "insufficient VRAM headroom after allocation: only {:.2}/{:.2} GiB free (< 1.50 GiB WDDM zero-spillover guard); reduce --max-ctx/--max-slots/--max-batch",
                free_after as f64 / (1024.0 * 1024.0 * 1024.0),
                total_after as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        tracing::info!(
            "VRAM headroom after weights+KV+scratch: {:.2}/{:.2} GiB free (>= 1.50 GiB WDDM zero-spillover guard OK)",
            free_after as f64 / (1024.0 * 1024.0 * 1024.0),
            total_after as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        let stream = Stream::new()?;
        Ok(Self {
            backend,
            lora,
            kv,
            scratch,
            stream,
            graphs: HashMap::new(),
            graph_used: HashMap::new(),
            graph_tick: 0,
            graph_cap: graph::max_graphs(),
            graph_min_free: 512 * 1024 * 1024,
            last_topk_lse: Vec::new(),
            pf_slot: 0,
            pf_used: [false, false],
            pf_ev: [None, None],
        })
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
                total_n_tiles += s.out_dim.div_ceil(32) as i32;
            }
            let desc = LoraGroupDesc {
                n_slices: group.slices.len() as i32,
                total_n_tiles,
                slices,
            };
            let ok = unsafe {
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
        unsafe {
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

    #[inline]
    fn launch_iq(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, m: usize, m_pad: usize) {
        let sx32 = self.scratch.iq_sx32.as_ref().expect("iq_sx32 allocated for MixedIq").as_ptr();
        let xsum16 = self.scratch.iq_xsum16.as_ref().expect("iq_xsum16 allocated for MixedIq").ptr;
        unsafe {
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

    #[inline]
    fn launch_w8a8_iq(&self, mat: &MixedMatrix, y_ptr: *mut c_void, y_stride: usize, y_row_off: usize, m: usize) {
        unsafe {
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
