use crate::config::ModelConfig;
use crate::cuda::{
    cudaDeviceSynchronize, cudaMemcpyAsync, cudaMemsetAsync, cuda_check, vram_info, DevBuf, Event,
    GraphExec, PinnedBuf, Stream, CUDA_MEMCPY_DEVICE_TO_HOST,
};
use crate::ffi::*;
use crate::gguf::GgufFile;
use crate::iq::{BlockKind, MixedIqWeights, MixedMatrix};
use crate::weights::{num_slabs, LoraSlice, Q4TcMatrix, TargetLora, TargetWeights, WeightMat, GROUP};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::ffi::c_void;

pub const KV_GLOBAL_PAGE: usize = 128;
pub const KV_GLOBAL_LAYER_BYTES: usize = 40960;
pub const KV_SWA_LAYER_BYTES: usize = 34816;
pub const MAX_TOPK: usize = 64;

/// Unified Paged Hybrid KV Pool:
///   - Global pool: 13 layers x Q4_1 x 128 tokens/page (40,960 B/layer/page = 532,480 B/page)
///   - SWA pool:    39 layers x Q8_0 x 33 pages/slot (ring buffer of 2,112 tokens/slot = 44.8 MiB/slot)
pub struct PagedKvPool {
    pub n_global_layers: usize,
    pub n_swa_layers: usize,
    pub max_global_pages: usize,
    pub max_swa_slots: usize,
    pub global_pool: DevBuf,
    pub swa_pool: DevBuf,
    pub hidraft_q_ring: DevBuf, // [max_swa_slots, 8, 32, 128] half (64 KiB/slot for HiDraft page scoring!)
    pub hidraft_q_pos: DevBuf,  // [max_swa_slots, 8] i32
    pub hidraft_q_tmp: DevBuf,  // [64, 32, 128] half (512 KiB tree-verify Q capture until commit!)
    pub free_pages: Vec<i32>,
    pub layer_to_pool_idx: Vec<usize>,
}

impl PagedKvPool {
    pub fn new(cfg: &ModelConfig, max_global_tokens: usize, max_swa_slots: usize) -> Result<Self> {
        let mut n_g = 0usize;
        let mut n_s = 0usize;
        let mut layer_to_pool_idx = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_swa(il) {
                layer_to_pool_idx.push(n_s);
                n_s += 1;
            } else {
                layer_to_pool_idx.push(n_g);
                n_g += 1;
            }
        }
        let max_global_pages = max_global_tokens.div_ceil(KV_GLOBAL_PAGE);
        let global_bytes = max_global_pages * n_g * KV_GLOBAL_LAYER_BYTES;
        let swa_bytes = max_swa_slots * 33 * n_s * KV_SWA_LAYER_BYTES;
        let hidraft_bytes = max_swa_slots * 8 * 32 * 128 * 2 + max_swa_slots * 8 * 4 + 64 * 32 * 128 * 2;
        let total_kv_bytes = global_bytes + swa_bytes + hidraft_bytes;
        let (free_now, total_vram) = vram_info()?;
        if total_kv_bytes > free_now {
            bail!(
                "VRAM budget exceeded allocating PagedKvPool: need {:.2} GiB ({} global pages = {:.2} GiB + {} SWA slots @ {:.1} MiB/slot = {:.1} MiB), but only {:.2}/{:.2} GiB free (reduce --max-ctx or --max-slots)",
                total_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                max_global_pages,
                global_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                max_swa_slots,
                (33 * n_s * KV_SWA_LAYER_BYTES) as f64 / (1024.0 * 1024.0),
                swa_bytes as f64 / (1024.0 * 1024.0),
                free_now as f64 / (1024.0 * 1024.0 * 1024.0),
                total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        let global_pool = DevBuf::alloc(global_bytes)?;
        let swa_pool = DevBuf::alloc(swa_bytes)?;
        let hidraft_q_ring = DevBuf::alloc(max_swa_slots * 8 * 32 * 128 * 2)?;
        let hidraft_q_pos = DevBuf::alloc(max_swa_slots * 8 * 4)?;
        let hidraft_q_tmp = DevBuf::alloc(64 * 32 * 128 * 2)?;
        cuda_check(
            unsafe { cudaMemsetAsync(hidraft_q_pos.ptr, 0xFF, hidraft_q_pos.bytes, std::ptr::null_mut()) },
            "init hidraft_q_pos",
        )?;
        let free_pages = (0..max_global_pages as i32).rev().collect();

        tracing::info!(
            "Allocated PagedKvPool: {} global pages ({} tokens, {:.2} GiB) + {} SWA slots ({:.1} MiB)",
            max_global_pages,
            max_global_pages * KV_GLOBAL_PAGE,
            global_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_swa_slots,
            swa_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            n_global_layers: n_g,
            n_swa_layers: n_s,
            max_global_pages,
            max_swa_slots,
            global_pool,
            swa_pool,
            hidraft_q_ring,
            hidraft_q_pos,
            hidraft_q_tmp,
            free_pages,
            layer_to_pool_idx,
        })
    }

    pub fn reset_hidraft_q_slot(&self, swa_slot: usize, stream: *mut c_void) -> Result<()> {
        let off = swa_slot * 8 * 4;
        let ptr = unsafe { (self.hidraft_q_pos.ptr as *mut u8).add(off) as *mut c_void };
        cuda_check(unsafe { cudaMemsetAsync(ptr, 0xFF, 8 * 4, stream) }, "reset hidraft_q_pos slot")
    }

    pub fn alloc_pages(&mut self, n: usize) -> Result<Vec<i32>> {
        if self.free_pages.len() < n {
            bail!("KV OOM: requested {} pages, only {} free", n, self.free_pages.len());
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.free_pages.pop().unwrap());
        }
        Ok(out)
    }

    pub fn free_page_list(&mut self, pages: &[i32]) {
        self.free_pages.extend_from_slice(pages);
    }
}

/// Pre-allocated GPU scratch arena for forward pass up to `max_batch` tokens.
pub struct ScratchArena {
    pub max_batch: usize,
    pub max_splits: usize,
    pub tokens_dev: DevBuf,   // [max_batch] i32
    pub meta_dev: DevBuf,     // [max_batch] TokenMeta
    pub page_tbl_dev: DevBuf, // [65536] i32
    // Double-buffered eager-prefill input staging (pinned H2D + device slots)
    pub tokens_dev_b: DevBuf,
    pub meta_dev_b: DevBuf,
    pub page_tbl_dev_b: DevBuf,
    pub tokens_pin: PinnedBuf,
    pub meta_pin: PinnedBuf,
    pub page_tbl_pin: PinnedBuf,
    pub tokens_pin_b: PinnedBuf,
    pub meta_pin_b: PinnedBuf,
    pub page_tbl_pin_b: PinnedBuf,
    pub active_slot: std::sync::atomic::AtomicU8,
    pub residual: DevBuf,     // [max_batch, 6656] half
    pub qkvg: DevBuf,         // [max_batch, 8704] half
    pub q_buf: DevBuf,        // [max_batch, 4096] half
    pub attn_out: DevBuf,     // [max_batch, 4096] half
    pub proj_out: DevBuf,     // [max_batch, 6656] half
    pub ffn_gu: DevBuf,       // [max_batch, 39936] half
    // Q8G256 activation buffers (sized for largest K = 19968 -> 78 groups, 3 slabs)
    pub act_xq: DevBuf,       // [78][max_nt][256] uint2
    pub act_ratios: DevBuf,   // [78][max_m_pad] f32
    pub act_scales: DevBuf,   // [3][max_m_pad] f32
    pub act_sums: DevBuf,     // [3][max_nt][64] uint2
    // Attention split-KV partial buffers & 8.5 MiB 16K-chunked fa8_int8 scratch (even at 1M!)
    pub part_o: DevBuf,       // [max_splits_total, 32, 128] f32
    pub part_l: DevBuf,       // [max_splits_total, 32, 2] f32
    pub fa8_scratch: DevBuf,  // 8.5 MiB (K8 4M + V8 4M + SK/SV 256K)
    pub rope_tab: DevBuf,     // [max_batch, 64] float2 precomputed RoPE sin/cos
    // Logits & Top-K output (sized for up to 64 output rows at once)
    pub max_logit_rows: usize,
    pub logits_raw: DevBuf,    // [max_logit_rows, 202048] half
    pub topk_tmp_ids: DevBuf,  // [max_logit_rows, 64 * 64] i32
    pub topk_tmp_vals: DevBuf, // [max_logit_rows, 64 * 64] f32
    pub topk_lse_tmp_max: Option<DevBuf>, // lazily allocated only on first logprobs request
    pub topk_lse_tmp_sum: Option<DevBuf>, // lazily allocated only on first logprobs request
    pub topk_ids: DevBuf,      // [max_logit_rows, 64] i32
    pub topk_vals: DevBuf,     // [max_logit_rows, 64] f32
    pub topk_lse: Option<DevBuf>, // lazily allocated [max_logit_rows] f32 (exact full-vocab logsumexp)
    pub topk_ids_host: PinnedBuf,  // 16 KB pinned D2H staging (0 MB WDDM impact!)
    pub topk_vals_host: PinnedBuf, // 16 KB pinned D2H staging
    pub topk_lse_host: Option<PinnedBuf>, // lazily allocated 256 B pinned D2H staging for full-vocab LSE
    // Tap capture buffer for DFlash-2 (5 layers x taps_rows x 6656 half); rows compacted to
    // the tail of large prefill chunks (DF_RING_CAP=2592 is the only history the ring keeps).
    pub taps_buf: DevBuf,
    pub taps_rows: usize,
    // Profile 2 (MixedIq) per-k32 activation metadata (allocated ONLY when is_mixed == true -> 0 bytes for Profile 1!)
    pub iq_sx32: Option<DevBuf>,         // [624][max_m_pad] f32 (~2.55 MiB @ 1024)
    pub iq_xsum16: Option<DevBuf>,       // [624][max_m_pad] short4 (~5.11 MiB @ 1024)
    // Optional WHT-256 Rotated cuBLAS INT8 Prefill scratch (~358 MiB, allocated only when free VRAM >= 1.8 GiB!)
    pub w8a8_w_i8: Option<DevBuf>,      // 39936 * 6656 = 253.5 MiB
    pub w8a8_w_scale: Option<DevBuf>,   // 39936 * 4 B
    pub w8a8_x_i8: Option<DevBuf>,      // max_batch * 19968 = 19.5 MiB @ 1024
    pub w8a8_x_scale: Option<DevBuf>,   // max_batch * 4 B
    pub w8a8_c_i32: Option<DevBuf>,     // 84 MiB tiled int32 accum
    pub w8a8_c_budget: usize,
}

impl ScratchArena {
    pub fn new(max_batch: usize, max_logit_rows: usize, page_tbl_cap: usize, is_mixed: bool) -> Result<Self> {
        let max_m_pad = max_batch.div_ceil(8) * 8;
        let max_nt = max_m_pad / 8;
        let max_splits = 256usize;
        // Size part_o/part_l for >= 2048 (M*n_splits) so M=16 hits exact n_splits=82 (2.00 full waves on 82 SMs!).
        // +2048 rows of slack beyond max_batch guarantees >=512 fa8_v2 K-slice workspace slices ((slack*32)/128).
        let max_splits_total = (max_batch + 2048).max(2048);

        let (iq_sx32, iq_xsum16) = if is_mixed {
            (
                Some(DevBuf::alloc(624 * max_m_pad * 4)?),
                Some(DevBuf::alloc(624 * max_m_pad * 8)?),
            )
        } else {
            (None, None)
        };

        let ptbl_bytes = page_tbl_cap.max(131072) * 4;
        let tok_bytes = max_batch * 4;
        let meta_bytes = max_batch * std::mem::size_of::<TokenMeta>();
        const TAP_ROWS_CAP: usize = 2592; // == DFlash DF_RING_CAP
        let taps_rows = max_batch.min(TAP_ROWS_CAP);
        let arena = Self {
            max_batch,
            max_splits,
            tokens_dev: DevBuf::alloc(tok_bytes)?,
            meta_dev: DevBuf::alloc(meta_bytes)?,
            page_tbl_dev: DevBuf::alloc(ptbl_bytes)?,
            tokens_dev_b: DevBuf::alloc(tok_bytes)?,
            meta_dev_b: DevBuf::alloc(meta_bytes)?,
            page_tbl_dev_b: DevBuf::alloc(ptbl_bytes)?,
            tokens_pin: PinnedBuf::alloc(tok_bytes)?,
            meta_pin: PinnedBuf::alloc(meta_bytes)?,
            page_tbl_pin: PinnedBuf::alloc(ptbl_bytes)?,
            tokens_pin_b: PinnedBuf::alloc(tok_bytes)?,
            meta_pin_b: PinnedBuf::alloc(meta_bytes)?,
            page_tbl_pin_b: PinnedBuf::alloc(ptbl_bytes)?,
            active_slot: std::sync::atomic::AtomicU8::new(0),
            residual: DevBuf::alloc(max_batch * 6656 * 2)?,
            qkvg: DevBuf::alloc(max_batch * 8704 * 2)?,
            q_buf: DevBuf::alloc(max_batch * 4096 * 2)?,
            attn_out: DevBuf::alloc(max_batch * 4096 * 2)?,
            proj_out: DevBuf::alloc(max_batch * 6656 * 2)?,
            ffn_gu: DevBuf::alloc(max_batch * 39936 * 2)?,
            act_xq: DevBuf::alloc(78 * max_nt * 256 * 8)?,
            act_ratios: DevBuf::alloc(78 * max_m_pad * 4)?,
            act_scales: DevBuf::alloc(3 * max_m_pad * 4)?,
            act_sums: DevBuf::alloc(3 * max_nt * 64 * 8)?,
            part_o: DevBuf::alloc(max_splits_total * 32 * 128 * 4)?,
            part_l: DevBuf::alloc(max_splits_total * 32 * 2 * 4)?,
            fa8_scratch: DevBuf::alloc(18 * 1024 * 1024)?,
            rope_tab: DevBuf::alloc(max_batch * 64 * 8)?,
            max_logit_rows,
            logits_raw: DevBuf::alloc(max_logit_rows * 202048 * 2)?,
            topk_tmp_ids: DevBuf::alloc(max_logit_rows * 64 * MAX_TOPK * 4)?,
            topk_tmp_vals: DevBuf::alloc(max_logit_rows * 64 * MAX_TOPK * 4)?,
            topk_lse_tmp_max: None,
            topk_lse_tmp_sum: None,
            topk_ids: DevBuf::alloc(max_logit_rows * MAX_TOPK * 4)?,
            topk_vals: DevBuf::alloc(max_logit_rows * MAX_TOPK * 4)?,
            topk_lse: None,
            topk_ids_host: PinnedBuf::alloc(max_logit_rows * MAX_TOPK * 4)?,
            topk_vals_host: PinnedBuf::alloc(max_logit_rows * MAX_TOPK * 4)?,
            topk_lse_host: None,
            taps_buf: DevBuf::alloc(taps_rows * 5 * 6656 * 2)?,
            taps_rows,
            iq_sx32,
            iq_xsum16,
            w8a8_w_i8: None,
            w8a8_w_scale: None,
            w8a8_x_i8: None,
            w8a8_x_scale: None,
            w8a8_c_i32: None,
            w8a8_c_budget: 0,
        };
        let mut arena = arena;
        // Custom Q4TC prefill beats W8A8 on sm_86; Profile 2 (MixedIq) auto-enables WHT-256 W8A8
        // INT8 Tensor Core prefill for M >= 128 unless GLIMMER_IQ_W8A8=0 (for paired KLD A/B proof).
        let enable_w8a8 = if is_mixed {
            std::env::var("GLIMMER_IQ_W8A8").ok().as_deref() != Some("0")
        } else {
            std::env::var("GLIMMER_W8A8").ok().as_deref() == Some("1")
        };
        if enable_w8a8 {
            let (free_now, _) = vram_info()?;
            if !is_mixed && max_batch < 1024 {
                bail!("GLIMMER_W8A8=1 requires max_batch >= 1024 (got {})", max_batch);
            }
            let x_bytes = max_batch * 19968;
            let min_free = if is_mixed {
                320 * 1024 * 1024 + x_bytes
            } else {
                3_600 * 1024 * 1024
            };
            if free_now < min_free {
                bail!(
                    "W8A8 prefill requires >= {:.2} GiB free VRAM (only {:.2} GiB free)",
                    min_free as f64 / (1024.0 * 1024.0 * 1024.0),
                    free_now as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
            let c_budget = if max_batch > 1024 {
                168 * 1024 * 1024 // Fits full 2048x19968 FFN gate/up in ONE cublasGemmEx!
            } else {
                84 * 1024 * 1024
            };
            let rc = unsafe { glimmer_w8a8_init() };
            if rc != 0 {
                bail!("W8A8 prefill requested but glimmer_w8a8_init() failed with rc={}", rc);
            }
            arena.w8a8_w_i8 = Some(DevBuf::alloc(19968 * 6656)?);
            arena.w8a8_w_scale = Some(DevBuf::alloc(19968 * 4)?);
            arena.w8a8_x_i8 = Some(DevBuf::alloc(x_bytes)?);
            arena.w8a8_x_scale = Some(DevBuf::alloc(max_batch * 4)?);
            arena.w8a8_c_i32 = Some(DevBuf::alloc(c_budget)?);
            arena.w8a8_c_budget = c_budget;
        }
        let (free, total) = vram_info()?;
        tracing::info!(
            "Allocated ScratchArena (max_batch={}, w8a8_prefill={}): VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            max_batch,
            arena.w8a8_w_i8.is_some(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        unsafe {
            if !is_mixed {
                glimmer_q4tcqe_init(std::ptr::null_mut());
            }
            glimmer_attn_init(std::ptr::null_mut());
        }
        Ok(arena)
    }

    /// Lazily allocate LSE scratch only when a request actually asks for logprobs (zero overhead otherwise).
    pub fn ensure_lse_scratch(&mut self) -> Result<()> {
        if self.topk_lse_tmp_max.is_none() {
            let rows = self.max_logit_rows;
            self.topk_lse_tmp_max = Some(DevBuf::alloc(rows * 64 * 4)?);
            self.topk_lse_tmp_sum = Some(DevBuf::alloc(rows * 64 * 4)?);
            self.topk_lse = Some(DevBuf::alloc(rows * 4)?);
            self.topk_lse_host = Some(PinnedBuf::alloc(rows * 4)?);
        }
        Ok(())
    }

    pub fn set_active_slot(&self, slot: u8) {
        self.active_slot.store(slot, std::sync::atomic::Ordering::Relaxed);
    }

    pub fn active_slot(&self) -> u8 {
        self.active_slot.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn cur_tokens_ptr(&self) -> *const i32 {
        let b = if self.active_slot() == 1 { &self.tokens_dev_b } else { &self.tokens_dev };
        b.ptr as *const i32
    }

    pub fn cur_meta_ptr(&self) -> *const c_void {
        let b = if self.active_slot() == 1 { &self.meta_dev_b } else { &self.meta_dev };
        b.ptr
    }

    pub fn cur_page_tbl_ptr(&self) -> *const i32 {
        let b = if self.active_slot() == 1 { &self.page_tbl_dev_b } else { &self.page_tbl_dev };
        b.ptr as *const i32
    }

    pub fn stage_inputs_async(
        &mut self,
        slot: u8,
        tokens: &[u8],
        meta: &[u8],
        page_tbl: &[u8],
        stream: *mut c_void,
    ) -> Result<()> {
        if slot == 0 {
            self.tokens_pin.copy_from_bytes(tokens)?;
            self.meta_pin.copy_from_bytes(meta)?;
            if !page_tbl.is_empty() {
                self.page_tbl_pin.copy_from_bytes(page_tbl)?;
            }
            self.tokens_dev.copy_from_pinned_async(&self.tokens_pin, tokens.len(), stream)?;
            self.meta_dev.copy_from_pinned_async(&self.meta_pin, meta.len(), stream)?;
            if !page_tbl.is_empty() {
                self.page_tbl_dev.copy_from_pinned_async(&self.page_tbl_pin, page_tbl.len(), stream)?;
            }
        } else {
            self.tokens_pin_b.copy_from_bytes(tokens)?;
            self.meta_pin_b.copy_from_bytes(meta)?;
            if !page_tbl.is_empty() {
                self.page_tbl_pin_b.copy_from_bytes(page_tbl)?;
            }
            self.tokens_dev_b.copy_from_pinned_async(&self.tokens_pin_b, tokens.len(), stream)?;
            self.meta_dev_b.copy_from_pinned_async(&self.meta_pin_b, meta.len(), stream)?;
            if !page_tbl.is_empty() {
                self.page_tbl_dev_b.copy_from_pinned_async(&self.page_tbl_pin_b, page_tbl.len(), stream)?;
            }
        }
        Ok(())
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
    ) -> Result<Self> {
        if backend.is_mixed() && lora.is_some() {
            bail!("--lora / --lora-scaled is supported for Profile 1 (Q4TC) only; incompatible with Profile 2 (MixedIq)");
        }
        let kv = PagedKvPool::new(backend.cfg(), max_global_tokens, max_swa_slots)?;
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
            last_topk_lse: Vec::new(),
            pf_slot: 0,
            pf_used: [false, false],
            pf_ev: [None, None],
        })
    }

    #[inline]
    unsafe fn apply_lora_slices(&self, lora: &TargetLora, slices: &[LoraSlice], y_ptr: *mut c_void, y_stride: usize, m: usize) {
        for s in slices {
            glimmer_lora_a_proj(
                s.a.ptr,
                lora.x_buf.ptr,
                lora.h_buf.as_mut_ptr(),
                m as i32,
                s.rank as i32,
                s.in_dim as i32,
                self.stream.raw,
            );
            glimmer_lora_b_add(
                s.b.ptr,
                lora.h_buf.as_ptr(),
                y_ptr,
                m as i32,
                s.out_dim as i32,
                s.rank as i32,
                y_stride as i32,
                s.out_offset as i32,
                s.eff_scale,
                self.stream.raw,
            );
        }
    }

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

    fn enqueue_forward_mixed_iq(
        &self,
        mixed: &MixedIqWeights,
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
        let cfg = &mixed.cfg;
        let m_pad = m.div_ceil(8) * 8;
        let kq_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
        let sx32 = self.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
        let xsum16 = self.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let qkvg_stride = q_dim * 2 + kv_dim * 2;
        let gu_stride = cfg.n_ff * 2;
        let tap_t0 = (m - m.min(self.scratch.taps_rows)) as i32;
        let use_iq_w8a8 = m >= 128 && self.scratch.w8a8_w_i8.is_some();

        unsafe {
            glimmer_iq_embd_rmsnorm(
                mixed.tok_embd_bf16.dev_ptr,
                self.scratch.cur_tokens_ptr(),
                vis_embds_ptr,
                mixed.layers[0].attn_norm.as_ptr(),
                self.scratch.residual.ptr,
                self.scratch.act_xq.ptr,
                sx32,
                xsum16,
                m as i32,
                m_pad as i32,
                cfg.rms_eps,
                self.stream.raw,
            );

            for il in 0..cfg.n_layer {
                let layer = &mixed.layers[il];

                let q_ptr = self.scratch.qkvg.ptr;
                let k_ptr = (self.scratch.qkvg.ptr as *mut u8).add(q_dim * 2) as *mut c_void;
                let v_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + kv_dim) * 2) as *mut c_void;
                let g_ptr = (self.scratch.qkvg.ptr as *mut u8).add((q_dim + 2 * kv_dim) * 2) as *mut c_void;

                if use_iq_w8a8 {
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    glimmer_w8a8_iq_qkvg_matmul(
                        layer.attn_q.data.ptr, layer.attn_q.rows as i32, layer.attn_q.kind as i32,
                        layer.attn_k.data.ptr, layer.attn_k.rows as i32, layer.attn_k.kind as i32,
                        layer.attn_v.data.ptr, layer.attn_v.rows as i32, layer.attn_v.kind as i32,
                        layer.attn_gate.data.ptr, layer.attn_gate.rows as i32, layer.attn_gate.kind as i32,
                        cfg.n_embd as i32,
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_ptr(),
                        self.scratch.w8a8_w_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_w_scale.as_ref().unwrap().as_mut_ptr(),
                        self.scratch.w8a8_c_i32.as_ref().unwrap().ptr,
                        self.scratch.qkvg.ptr,
                        qkvg_stride as i32,
                        m as i32,
                        self.scratch.w8a8_c_budget as i32,
                        self.stream.raw,
                    );
                } else if layer.attn_k.kind == BlockKind::Q8_0 && layer.attn_v.kind == BlockKind::Q8_0 {
                    self.launch_iq(&layer.attn_q, q_ptr, qkvg_stride, m, m_pad);
                    if m == 1 {
                        glimmer_iq_q8_kv_pair_m1(
                            layer.attn_k.data.ptr,
                            layer.attn_v.data.ptr,
                            kv_dim as i32,
                            cfg.n_embd as i32,
                            self.scratch.act_xq.ptr,
                            sx32,
                            k_ptr,
                            v_ptr,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    } else {
                        glimmer_iq_q8_kv_pair_mma(
                            layer.attn_k.data.ptr,
                            layer.attn_v.data.ptr,
                            kv_dim as i32,
                            cfg.n_embd as i32,
                            self.scratch.act_xq.ptr,
                            sx32,
                            k_ptr,
                            v_ptr,
                            qkvg_stride as i32,
                            m as i32,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    }
                    self.launch_iq(&layer.attn_gate, g_ptr, qkvg_stride, m, m_pad);
                } else {
                    self.launch_iq(&layer.attn_q, q_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_k, k_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_v, v_ptr, qkvg_stride, m, m_pad);
                    self.launch_iq(&layer.attn_gate, g_ptr, qkvg_stride, m, m_pad);
                }

                let pool_ptr = if layer.is_swa {
                    self.kv.swa_pool.ptr
                } else {
                    self.kv.global_pool.ptr
                };
                let n_pool_layers = if layer.is_swa {
                    self.kv.n_swa_layers
                } else {
                    self.kv.n_global_layers
                };
                let pool_lidx = self.kv.layer_to_pool_idx[il];

                let use_swa_stage = layer.is_swa && is_causal_prefill && m > 64;
                let store_pool_ptr = if use_swa_stage {
                    self.scratch.fa8_scratch.ptr
                } else {
                    pool_ptr
                };
                let store_swa_mode = if use_swa_stage { 2 } else if layer.is_swa { 1 } else { 0 };

                glimmer_qk_norm_rope_kv_store(
                    self.scratch.qkvg.ptr,
                    layer.q_norm.as_ptr(),
                    layer.k_norm.as_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.q_buf.ptr,
                    store_pool_ptr,
                    m as i32,
                    store_swa_mode,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    cfg.rope_freq_base,
                    cfg.rms_eps,
                    self.stream.raw,
                );

                glimmer_paged_attn(
                    self.scratch.q_buf.ptr,
                    pool_ptr,
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.part_o.as_mut_ptr(),
                    self.scratch.part_l.as_mut_ptr(),
                    self.scratch.fa8_scratch.ptr,
                    if layer.is_swa { stage_pos0 } else { page_off_prefill },
                    is_causal_prefill as i32,
                    kv_group_size,
                    self.scratch.attn_out.ptr,
                    m as i32,
                    max_kv_len as i32,
                    max_splits_now as i32,
                    layer.is_swa as i32,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    kq_scale,
                    self.stream.raw,
                );

                if use_swa_stage {
                    glimmer_swa_commit_stage(
                        self.scratch.fa8_scratch.ptr,
                        self.kv.swa_pool.ptr,
                        self.scratch.cur_meta_ptr(),
                        m as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        self.stream.raw,
                    );
                }

                if use_iq_w8a8 {
                    glimmer_w8a8_quant_act(
                        self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, q_dim as i32, 0.0, 2, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.wo, self.scratch.proj_out.ptr, cfg.n_embd, 0, m);
                } else {
                    glimmer_iq_attn_gate(
                        self.scratch.attn_out.ptr,
                        self.scratch.qkvg.ptr,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq(&layer.wo, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                }

                glimmer_iq_post_norm_add(
                    self.scratch.proj_out.ptr,
                    layer.post_attn_norm.as_ptr(),
                    if use_iq_w8a8 { std::ptr::null() } else { layer.ffn_norm.as_ptr() },
                    self.scratch.residual.ptr,
                    std::ptr::null_mut(),
                    self.scratch.act_xq.ptr,
                    sx32,
                    xsum16,
                    m as i32,
                    m_pad as i32,
                    cfg.post_norm_eps,
                    cfg.rms_eps,
                    tap_t0,
                    self.stream.raw,
                );

                let gu_g_ptr = self.scratch.ffn_gu.ptr;
                let gu_u_ptr = (self.scratch.ffn_gu.ptr as *mut u8).add(cfg.n_ff * 2) as *mut c_void;
                if use_iq_w8a8 {
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.ffn_gate, self.scratch.ffn_gu.ptr, gu_stride, 0, m);
                    self.launch_w8a8_iq(&layer.ffn_up, self.scratch.ffn_gu.ptr, gu_stride, cfg.n_ff, m);
                    glimmer_w8a8_quant_act(
                        self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                    );
                    self.launch_w8a8_iq(&layer.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, 0, m);
                } else {
                    self.launch_iq(&layer.ffn_gate, gu_g_ptr, gu_stride, m, m_pad);
                    self.launch_iq(&layer.ffn_up, gu_u_ptr, gu_stride, m, m_pad);
                    glimmer_iq_swiglu(
                        self.scratch.ffn_gu.ptr,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        self.stream.raw,
                    );
                    self.launch_iq(&layer.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, m, m_pad);
                }

                let tap_dst = if capture_taps {
                    match il {
                        1  => self.scratch.taps_buf.ptr,
                        13 => (self.scratch.taps_buf.ptr as *mut u8).add(cfg.n_embd * 2) as *mut c_void,
                        25 => (self.scratch.taps_buf.ptr as *mut u8).add(2 * cfg.n_embd * 2) as *mut c_void,
                        37 => (self.scratch.taps_buf.ptr as *mut u8).add(3 * cfg.n_embd * 2) as *mut c_void,
                        49 => (self.scratch.taps_buf.ptr as *mut u8).add(4 * cfg.n_embd * 2) as *mut c_void,
                        _  => std::ptr::null_mut(),
                    }
                } else {
                    std::ptr::null_mut()
                };

                if il + 1 < cfg.n_layer {
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        if use_iq_w8a8 { std::ptr::null() } else { mixed.layers[il + 1].attn_norm.as_ptr() },
                        self.scratch.residual.ptr,
                        tap_dst,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else if logit_rows == m {
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        mixed.output_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        std::ptr::null_mut(),
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else if !tap_dst.is_null() {
                    glimmer_iq_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        if use_iq_w8a8 { std::ptr::null() } else { mixed.layers[(il + 1).min(cfg.n_layer - 1)].attn_norm.as_ptr() },
                        self.scratch.residual.ptr,
                        tap_dst,
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else {
                    glimmer_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        m as i32,
                        cfg.post_norm_eps,
                        self.stream.raw,
                    );
                }
            }

            if logit_rows > 0 {
                let lr_pad = logit_rows.div_ceil(8) * 8;
                if logit_rows != m {
                    let start_tok = m - logit_rows;
                    let res_ptr = (self.scratch.residual.ptr as *const u8)
                        .add(start_tok * cfg.n_embd * 2) as *const c_void;
                    glimmer_iq_rmsnorm_only(
                        res_ptr,
                        mixed.output_norm.as_ptr(),
                        self.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        logit_rows as i32,
                        cfg.n_embd as i32,
                        lr_pad as i32,
                        cfg.rms_eps,
                        self.stream.raw,
                    );
                }

                self.launch_iq(&mixed.output, self.scratch.logits_raw.ptr, mixed.output.rows, logit_rows, lr_pad);

                let (lse_tmp_max, lse_tmp_sum, lse_out) = if need_lse {
                    (
                        self.scratch.topk_lse_tmp_max.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                        self.scratch.topk_lse_tmp_sum.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                        self.scratch.topk_lse.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };

                glimmer_logit_softcap_topk(
                    self.scratch.logits_raw.ptr,
                    self.scratch.topk_tmp_ids.as_mut_ptr(),
                    self.scratch.topk_tmp_vals.as_mut_ptr(),
                    lse_tmp_max,
                    lse_tmp_sum,
                    self.scratch.topk_ids.as_mut_ptr(),
                    self.scratch.topk_vals.as_mut_ptr(),
                    lse_out,
                    logit_rows as i32,
                    cfg.n_vocab as i32,
                    MAX_TOPK as i32,
                    cfg.logit_scale,
                    cfg.final_logit_softcap,
                    self.stream.raw,
                );
            }
        }
        Ok(())
    }

    fn enqueue_forward_q4tc(
        &self,
        weights: &TargetWeights,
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
        let cfg = &weights.cfg;
        let m_pad = m.div_ceil(8) * 8;
        let kq_scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
        let tap_t0 = (m - m.min(self.scratch.taps_rows)) as i32;
        let skip_attn = std::env::var_os("GLIMMER_PROF_SKIP_ATTN").is_some();
        let use_w8a8 = m >= 768 && self.scratch.w8a8_w_i8.is_some();
        let use_qe = matches!(weights.layers[0].qkvg, WeightMat::Qe(_));
        if use_w8a8 && use_qe {
            bail!("GLIMMER_W8A8=1 requires GLIMMER_QE=0 (cannot combine W8A8 with QE-repacked weights)");
        }

        unsafe {
            glimmer_precompute_rope(
                self.scratch.cur_meta_ptr(),
                self.scratch.rope_tab.ptr,
                m as i32,
                cfg.rope_freq_base,
                self.stream.raw,
            );
            // 1. Token (or Vision) embedding + unit RMSNorm
            glimmer_embd_lookup_rmsnorm(
                weights.tok_embd.qs.ptr,
                weights.tok_embd.sm.ptr,
                self.scratch.cur_tokens_ptr(),
                vis_embds_ptr,
                self.scratch.residual.ptr,
                m as i32,
                cfg.rms_eps,
                self.stream.raw,
            );

            // 2. 52 Transformer Layers
            if !use_w8a8 {
                if use_qe {
                    glimmer_rmsnorm_to_qe(
                        self.scratch.residual.ptr,
                        weights.layers[0].attn_norm_f16.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.ptr,
                        self.scratch.act_scales.as_mut_ptr(),
                        m as i32,
                        m_pad as i32,
                        cfg.rms_eps,
                        self.stream.raw,
                    );
                } else {
                    glimmer_rmsnorm_to_q8(
                        self.scratch.residual.ptr,
                        weights.layers[0].attn_norm.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr(),
                        self.scratch.act_sums.ptr,
                        m as i32,
                        m_pad as i32,
                        cfg.rms_eps,
                        self.stream.raw,
                    );
                }
            }

            for il in 0..cfg.n_layer {
                let layer = &weights.layers[il];

                if use_w8a8 {
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.attn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.qkvg, self.scratch.qkvg.ptr, m);
                } else {
                    self.launch_mat(&layer.qkvg, self.scratch.qkvg.ptr, m, m_pad);
                }
                if let Some(ref lora) = self.lora {
                    let ll = &lora.layers[il];
                    if !ll.qkvg.is_empty() {
                        glimmer_rmsnorm_f16(
                            self.scratch.residual.ptr,
                            layer.attn_norm.as_ptr(),
                            lora.x_buf.ptr,
                            m as i32,
                            cfg.n_embd as i32,
                            cfg.rms_eps,
                            self.stream.raw,
                        );
                        let qkvg_stride = cfg.n_head * cfg.head_dim * 2 + cfg.n_head_kv * cfg.head_dim * 2;
                        self.apply_lora_slices(lora, &ll.qkvg, self.scratch.qkvg.ptr, qkvg_stride, m);
                    }
                }

                let pool_ptr = if layer.is_swa {
                    self.kv.swa_pool.ptr
                } else {
                    self.kv.global_pool.ptr
                };
                let n_pool_layers = if layer.is_swa {
                    self.kv.n_swa_layers
                } else {
                    self.kv.n_global_layers
                };
                let pool_lidx = self.kv.layer_to_pool_idx[il];

                let use_swa_stage = layer.is_swa && is_causal_prefill && m > 64;
                let store_pool_ptr = if use_swa_stage {
                    self.scratch.fa8_scratch.ptr
                } else {
                    pool_ptr
                };
                let store_swa_mode = if use_swa_stage { 2 } else if layer.is_swa { 1 } else { 0 };

                glimmer_qk_norm_rope_kv_store_tab(
                    self.scratch.qkvg.ptr,
                    layer.q_norm.as_ptr(),
                    layer.k_norm.as_ptr(),
                    self.scratch.cur_meta_ptr(),
                    self.scratch.cur_page_tbl_ptr(),
                    self.scratch.q_buf.ptr,
                    store_pool_ptr,
                    m as i32,
                    store_swa_mode,
                    pool_lidx as i32,
                    n_pool_layers as i32,
                    cfg.rope_freq_base,
                    cfg.rms_eps,
                    self.scratch.rope_tab.ptr,
                    self.stream.raw,
                );

                // Native Glimmer Forge HiDraft Q-tap at 7th of 13 global layers (il=27, pool_lidx=6, ~0.002 ms!)
                if !layer.is_swa && pool_lidx == 6 {
                    glimmer_hidraft_tap_q(
                        self.scratch.q_buf.ptr,
                        self.scratch.cur_meta_ptr(),
                        self.kv.hidraft_q_ring.ptr,
                        self.kv.hidraft_q_pos.as_mut_ptr(),
                        self.kv.hidraft_q_tmp.ptr,
                        m as i32,
                        self.stream.raw,
                    );
                }

                let has_wo_lora = self.lora.as_ref().is_some_and(|l| !l.layers[il].wo.is_empty());
                if !use_w8a8 && !has_wo_lora {
                    if use_qe {
                        if !skip_attn {
                        glimmer_paged_attn_gate_qe(
                            self.scratch.q_buf.ptr,
                            pool_ptr,
                            self.scratch.cur_page_tbl_ptr(),
                            self.scratch.cur_meta_ptr(),
                            self.scratch.part_o.as_mut_ptr(),
                            self.scratch.part_l.as_mut_ptr(),
                            self.scratch.fa8_scratch.ptr,
                            if layer.is_swa { stage_pos0 } else { page_off_prefill },
                            is_causal_prefill as i32,
                            kv_group_size,
                            self.scratch.attn_out.ptr,
                            self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            m as i32,
                            m_pad as i32,
                            max_kv_len as i32,
                            max_splits_now as i32,
                            layer.is_swa as i32,
                            pool_lidx as i32,
                            n_pool_layers as i32,
                            kq_scale,
                            self.stream.raw,
                        );
                        }
                    } else {
                        glimmer_paged_attn_gate_q8(
                            self.scratch.q_buf.ptr,
                            pool_ptr,
                            self.scratch.cur_page_tbl_ptr(),
                            self.scratch.cur_meta_ptr(),
                            self.scratch.part_o.as_mut_ptr(),
                            self.scratch.part_l.as_mut_ptr(),
                            self.scratch.fa8_scratch.ptr,
                            if layer.is_swa { stage_pos0 } else { page_off_prefill },
                            is_causal_prefill as i32,
                            kv_group_size,
                            self.scratch.attn_out.ptr,
                            self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            m as i32,
                            m_pad as i32,
                            max_kv_len as i32,
                            max_splits_now as i32,
                            layer.is_swa as i32,
                            pool_lidx as i32,
                            n_pool_layers as i32,
                            kq_scale,
                            self.stream.raw,
                        );
                    }
                } else {
                    glimmer_paged_attn(
                        self.scratch.q_buf.ptr,
                        pool_ptr,
                        self.scratch.cur_page_tbl_ptr(),
                        self.scratch.cur_meta_ptr(),
                        self.scratch.part_o.as_mut_ptr(),
                        self.scratch.part_l.as_mut_ptr(),
                        self.scratch.fa8_scratch.ptr,
                        if layer.is_swa { stage_pos0 } else { page_off_prefill },
                        is_causal_prefill as i32,
                        kv_group_size,
                        self.scratch.attn_out.ptr,
                        m as i32,
                        max_kv_len as i32,
                        max_splits_now as i32,
                        layer.is_swa as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        kq_scale,
                        self.stream.raw,
                    );
                }

                if use_swa_stage {
                    glimmer_swa_commit_stage(
                        self.scratch.fa8_scratch.ptr,
                        self.kv.swa_pool.ptr,
                        self.scratch.cur_meta_ptr(),
                        m as i32,
                        pool_lidx as i32,
                        n_pool_layers as i32,
                        self.stream.raw,
                    );
                }

                if use_w8a8 {
                    glimmer_w8a8_quant_act(
                        self.scratch.attn_out.ptr, self.scratch.qkvg.ptr, std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, (cfg.n_head * cfg.head_dim) as i32, 0.0, 2, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.wo, self.scratch.proj_out.ptr, m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.wo.is_empty() {
                            glimmer_attn_gate_f16(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                lora.x_buf.ptr,
                                m as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.wo, self.scratch.proj_out.ptr, cfg.n_embd, m);
                        }
                    }
                    glimmer_post_norm_add(
                        self.scratch.proj_out.ptr,
                        layer.post_attn_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        m as i32,
                        cfg.post_norm_eps,
                        self.stream.raw,
                    );
                    glimmer_w8a8_quant_act(
                        self.scratch.residual.ptr, std::ptr::null(), layer.ffn_norm.as_ptr(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_embd as i32, cfg.rms_eps, 1, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.ffn_gu.is_empty() {
                            glimmer_rmsnorm_f16(
                                self.scratch.residual.ptr,
                                layer.ffn_norm.as_ptr(),
                                lora.x_buf.ptr,
                                m as i32,
                                cfg.n_embd as i32,
                                cfg.rms_eps,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.ffn_gu, self.scratch.ffn_gu.ptr, cfg.n_ff * 2, m);
                        }
                    }
                    glimmer_w8a8_quant_act(
                        self.scratch.ffn_gu.ptr, std::ptr::null(), std::ptr::null(),
                        self.scratch.w8a8_x_i8.as_ref().unwrap().ptr,
                        self.scratch.w8a8_x_scale.as_ref().unwrap().as_mut_ptr(),
                        m as i32, cfg.n_ff as i32, 0.0, 3, self.stream.raw,
                    );
                    self.launch_w8a8_mm(&layer.ffn_down, self.scratch.proj_out.ptr, m);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.ffn_down.is_empty() {
                            glimmer_swiglu_f16(
                                self.scratch.ffn_gu.ptr,
                                lora.x_buf.ptr,
                                m as i32,
                                cfg.n_ff as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, m);
                        }
                    }
                } else {
                    if has_wo_lora {
                        if use_qe {
                            glimmer_attn_gate_to_qe(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                m as i32,
                                m_pad as i32,
                                self.stream.raw,
                            );
                        } else {
                            glimmer_attn_gate_to_q8(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(),
                                self.scratch.act_sums.ptr,
                                m as i32,
                                m_pad as i32,
                                self.stream.raw,
                            );
                        }
                    }

                    self.launch_mat(&layer.wo, self.scratch.proj_out.ptr, m, m_pad);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.wo.is_empty() {
                            glimmer_attn_gate_f16(
                                self.scratch.attn_out.ptr,
                                self.scratch.qkvg.ptr,
                                lora.x_buf.ptr,
                                m as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.wo, self.scratch.proj_out.ptr, cfg.n_embd, m);
                        }
                    }

                    if use_qe {
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr,
                            layer.post_attn_norm_f16.as_ptr(),
                            layer.ffn_norm_f16.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else {
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_attn_norm.as_ptr(),
                            layer.ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            std::ptr::null_mut(),
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    }

                    let gu_lora = self
                        .lora
                        .as_ref()
                        .is_some_and(|l| !l.layers[il].ffn_gu.is_empty());
                    let down_lora = self
                        .lora
                        .as_ref()
                        .is_some_and(|l| !l.layers[il].ffn_down.is_empty());
                    let split_gu = use_qe && (gu_lora || down_lora);
                    if split_gu {
                        self.launch_mat_glu_split(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    } else if use_qe {
                        self.launch_mat_glu(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    } else {
                        self.launch_mat(&layer.ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad);
                    }
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.ffn_gu.is_empty() {
                            glimmer_rmsnorm_f16(
                                self.scratch.residual.ptr,
                                layer.ffn_norm.as_ptr(),
                                lora.x_buf.ptr,
                                m as i32,
                                cfg.n_embd as i32,
                                cfg.rms_eps,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.ffn_gu, self.scratch.ffn_gu.ptr, cfg.n_ff * 2, m);
                        }
                    }

                    if split_gu {
                        // ffn_gu holds standard [M, 2*n_ff] gate|up after split-GLU GEMM (+ LoRA).
                        glimmer_swiglu_to_qe(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            m as i32,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    } else if use_qe {
                        glimmer_swiglu_gated_to_qe(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            m as i32,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    } else {
                        glimmer_swiglu_to_q8(
                            self.scratch.ffn_gu.ptr,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            m as i32,
                            m_pad as i32,
                            self.stream.raw,
                        );
                    }

                    self.launch_mat(&layer.ffn_down, self.scratch.proj_out.ptr, m, m_pad);
                    if let Some(ref lora) = self.lora {
                        let ll = &lora.layers[il];
                        if !ll.ffn_down.is_empty() {
                            glimmer_swiglu_f16(
                                self.scratch.ffn_gu.ptr,
                                lora.x_buf.ptr,
                                m as i32,
                                cfg.n_ff as i32,
                                self.stream.raw,
                            );
                            self.apply_lora_slices(lora, &ll.ffn_down, self.scratch.proj_out.ptr, cfg.n_embd, m);
                        }
                    }
                }

                // DFlash-2 tap slot if (il + 1) is in [2, 14, 26, 38, 50] -> il in [1, 13, 25, 37, 49]!
                let tap_dst = if capture_taps {
                    match il {
                        1  => self.scratch.taps_buf.ptr,
                        13 => (self.scratch.taps_buf.ptr as *mut u8).add(cfg.n_embd * 2) as *mut c_void,
                        25 => (self.scratch.taps_buf.ptr as *mut u8).add(2 * cfg.n_embd * 2) as *mut c_void,
                        37 => (self.scratch.taps_buf.ptr as *mut u8).add(3 * cfg.n_embd * 2) as *mut c_void,
                        49 => (self.scratch.taps_buf.ptr as *mut u8).add(4 * cfg.n_embd * 2) as *mut c_void,
                        _  => std::ptr::null_mut(),
                    }
                } else {
                    std::ptr::null_mut()
                };

                if !use_w8a8 && il + 1 < cfg.n_layer {
                    if use_qe {
                        glimmer_post_norm_add_rmsnorm_to_qe(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm_f16.as_ptr(),
                            weights.layers[il + 1].attn_norm_f16.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.ptr,
                            self.scratch.act_scales.as_mut_ptr(),
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else {
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            weights.layers[il + 1].attn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    }
                } else if !use_w8a8 && logit_rows == m {
                    glimmer_post_norm_add_rmsnorm_to_q8(
                        self.scratch.proj_out.ptr,
                        layer.post_ffn_norm.as_ptr(),
                        weights.output_norm.as_ptr(),
                        self.scratch.residual.ptr,
                        std::ptr::null_mut(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr(),
                        self.scratch.act_sums.ptr,
                        m as i32,
                        m_pad as i32,
                        cfg.post_norm_eps,
                        cfg.rms_eps,
                        tap_t0,
                        self.stream.raw,
                    );
                } else {
                    if !tap_dst.is_null() {
                        // In W8A8 prefill mode with tap capture, still capture tap cleanly via fused kernel!
                        glimmer_post_norm_add_rmsnorm_to_q8(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            weights.layers[(il + 1).min(cfg.n_layer - 1)].attn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            tap_dst,
                            self.scratch.act_xq.ptr,
                            self.scratch.act_ratios.as_mut_ptr(),
                            self.scratch.act_scales.as_mut_ptr(),
                            self.scratch.act_sums.ptr,
                            m as i32,
                            m_pad as i32,
                            cfg.post_norm_eps,
                            cfg.rms_eps,
                            tap_t0,
                            self.stream.raw,
                        );
                    } else {
                        glimmer_post_norm_add(
                            self.scratch.proj_out.ptr,
                            layer.post_ffn_norm.as_ptr(),
                            self.scratch.residual.ptr,
                            m as i32,
                            cfg.post_norm_eps,
                            self.stream.raw,
                        );
                    }
                }
            }

            if logit_rows > 0 {
                let lr_pad = logit_rows.div_ceil(8) * 8;
                if logit_rows != m || use_w8a8 {
                    let start_tok = m - logit_rows;
                    let res_ptr = (self.scratch.residual.ptr as *const u8)
                        .add(start_tok * cfg.n_embd * 2) as *const c_void;

                    glimmer_rmsnorm_to_q8(
                        res_ptr,
                        weights.output_norm.as_ptr(),
                        self.scratch.act_xq.ptr,
                        self.scratch.act_ratios.as_mut_ptr(),
                        self.scratch.act_scales.as_mut_ptr(),
                        self.scratch.act_sums.ptr,
                        logit_rows as i32,
                        lr_pad as i32,
                        cfg.rms_eps,
                        self.stream.raw,
                    );
                }

                self.launch_q4tc(&weights.output, self.scratch.logits_raw.ptr, logit_rows, lr_pad);

                let (lse_tmp_max, lse_tmp_sum, lse_out) = if need_lse {
                    (
                        self.scratch.topk_lse_tmp_max.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                        self.scratch.topk_lse_tmp_sum.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                        self.scratch.topk_lse.as_ref().expect("LSE scratch not allocated").as_mut_ptr::<f32>(),
                    )
                } else {
                    (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
                };

                glimmer_logit_softcap_topk(
                    self.scratch.logits_raw.ptr,
                    self.scratch.topk_tmp_ids.as_mut_ptr(),
                    self.scratch.topk_tmp_vals.as_mut_ptr(),
                    lse_tmp_max,
                    lse_tmp_sum,
                    self.scratch.topk_ids.as_mut_ptr(),
                    self.scratch.topk_vals.as_mut_ptr(),
                    lse_out,
                    logit_rows as i32,
                    cfg.n_vocab as i32,
                    MAX_TOPK as i32,
                    cfg.logit_scale,
                    cfg.final_logit_softcap,
                    self.stream.raw,
                );
            }
        }
        Ok(())
    }

    fn enqueue_forward(&self, m: usize, max_kv_len: usize, logit_rows: usize) -> Result<()> {
        self.scratch.set_active_slot(0);
        self.enqueue_forward_with_taps(m, max_kv_len, logit_rows, false, m >= 16, 0, 0, 1, std::ptr::null(), false)
    }

    /// Detect if a batch is a single contiguous causal prefill chunk (all same page_off/swa_slot, no tree).
    fn detect_causal_prefill(meta: &[TokenMeta]) -> (bool, i32, i32) {
        if meta.len() < 16 {
            return (false, 0, 0);
        }
        let m0 = meta[0];
        if m0.tree_base_kv >= 0 {
            return (false, 0, 0);
        }
        for (i, &tm) in meta.iter().enumerate() {
            if tm.tree_base_kv >= 0
                || tm.page_off != m0.page_off
                || tm.swa_slot != m0.swa_slot
                || tm.kv_pos != m0.kv_pos + i as i32
            {
                return (false, 0, 0);
            }
        }
        (true, m0.page_off, m0.kv_pos)
    }

    /// Detect if consecutive groups of 16, 8, 4, or 2 queries share the exact same `(page_off, swa_slot)`
    /// (enables 2x-16x Register-Q Shared-KV FlashDecoding on BOTH all 39 SWA layers AND all 13 Global layers!).
    fn detect_kv_group_size(meta: &[TokenMeta]) -> i32 {
        let m = meta.len();
        for g in [16usize, 8, 4, 2] {
            if m >= g && m.is_multiple_of(g) && meta.chunks(g).all(|ch| {
                let p0 = ch[0].page_off;
                let s0 = ch[0].swa_slot;
                let tb0 = ch[0].tree_base_kv;
                ch.iter().all(|tm| tm.page_off == p0 && tm.swa_slot == s0 && (tm.tree_base_kv >= 0) == (tb0 >= 0))
            }) {
                return g as i32;
            }
        }
        1
    }

    /// Run a forward step with optional pre-computed vision embeddings (for negative token IDs `-1, -2, ...`)
    /// and explicit `need_lse` gating (DO_LSE=false when `need_lse == false`, zero logprob overhead).
    pub fn forward_step_mixed_with_lse(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        vis_embds_f16: Option<&[u16]>,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let prof = *PROF.get_or_init(|| std::env::var_os("GLIMMER_PROFILE").is_some());
        let t_start = if prof { Some(std::time::Instant::now()) } else { None };
        let m = tokens.len();
        if m == 0 || m > self.scratch.max_batch {
            bail!("invalid batch size {} (max {})", m, self.scratch.max_batch);
        }
        if logit_rows > self.scratch.max_logit_rows {
            bail!("invalid logit_rows {} (max {})", logit_rows, self.scratch.max_logit_rows);
        }
        if need_lse {
            self.scratch.ensure_lse_scratch()?;
        }

        let vis_buf = if let Some(ve) = vis_embds_f16 {
            if !ve.is_empty() { Some(DevBuf::from_slice_async(ve, self.stream.raw)?) } else { None }
        } else {
            None
        };
        let vis_ptr = vis_buf.as_ref().map(|b| b.ptr as *const c_void).unwrap_or(std::ptr::null());

        let (is_causal_prefill, page_off_prefill, stage_pos0) = Self::detect_causal_prefill(meta);
        let kv_group_size = if is_causal_prefill { 1 } else { Self::detect_kv_group_size(meta) };
        let decode_graph_path = use_graph && m <= 64 && logit_rows == m && !is_causal_prefill && vis_ptr.is_null();
        let eager_slot: u8;
        if decode_graph_path {
            self.scratch.set_active_slot(0);
            self.scratch
                .tokens_dev
                .copy_from_host_async(bytemuck::cast_slice(tokens), self.stream.raw)?;
            self.scratch
                .meta_dev
                .copy_from_host_async(bytemuck::cast_slice(meta), self.stream.raw)?;
            if !page_table.is_empty() {
                self.scratch
                    .page_tbl_dev
                    .copy_from_host_async(bytemuck::cast_slice(page_table), self.stream.raw)?;
            }
            eager_slot = 0;
        } else {
            eager_slot = self.pf_slot;
            if self.pf_used[eager_slot as usize] {
                if let Some(ev) = &self.pf_ev[eager_slot as usize] {
                    ev.synchronize()?;
                }
            }
            self.scratch.set_active_slot(eager_slot);
            self.scratch.stage_inputs_async(
                eager_slot,
                bytemuck::cast_slice(tokens),
                bytemuck::cast_slice(meta),
                bytemuck::cast_slice(page_table),
                self.stream.raw,
            )?;
        }

        let t_staged = if prof { Some(std::time::Instant::now()) } else { None };
        if decode_graph_path {
            // Lean kv_bucket keeps n_splits minimal for short ctx (M=1=18.7ms, N=64=1,386 tok/s!)
            // while clamping >=16K to 16384 so 16K..1M shares ONE graph with zero re-compile stalls!
            let kv_bucket = if max_kv_len < 512 {
                256
            } else if max_kv_len <= 4096 {
                max_kv_len.next_power_of_two()
            } else if max_kv_len < 16384 {
                max_kv_len.div_ceil(4096) * 4096
            } else {
                16384
            };
            let key = (m, kv_bucket, capture_taps, kv_group_size, need_lse);
            let is_canonical_m = matches!(m, 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 20 | 24 | 28 | 32 | 48 | 64);
            if self.graphs.contains_key(&key) {
                self.graphs.get(&key).unwrap().launch(self.stream.raw)?;
            } else if is_canonical_m {
                let g = GraphExec::capture(self.stream.raw, || {
                    self.enqueue_forward_with_taps(
                        m, kv_bucket, logit_rows, capture_taps, false, 0, 0, kv_group_size, std::ptr::null(), need_lse,
                    )
                })?;
                self.graphs.insert(key, g);
                self.graphs.get(&key).unwrap().launch(self.stream.raw)?;
            } else {
                // Transient ramp-down batch size: run eagerly to avoid 150ms WDDM graph compile!
                self.enqueue_forward_with_taps(
                    m, max_kv_len, logit_rows, capture_taps, is_causal_prefill, page_off_prefill, stage_pos0, kv_group_size, vis_ptr, need_lse,
                )?;
            }
        } else {
            self.enqueue_forward_with_taps(
                m, max_kv_len, logit_rows, capture_taps, is_causal_prefill, page_off_prefill, stage_pos0, kv_group_size, vis_ptr, need_lse,
            )?;
            if !decode_graph_path {
                if self.pf_ev[eager_slot as usize].is_none() {
                    self.pf_ev[eager_slot as usize] = Some(Event::new(false)?);
                }
                self.pf_ev[eager_slot as usize].as_ref().unwrap().record(self.stream.raw)?;
                self.pf_used[eager_slot as usize] = true;
                self.pf_slot = eager_slot ^ 1;
            }
        }

        if logit_rows == 0 {
            if !vis_ptr.is_null() {
                self.stream.sync()?;
            }
            drop(vis_buf);
            self.last_topk_lse.clear();
            return Ok((Vec::new(), Vec::new()));
        }
        let t_launched = if prof { Some(std::time::Instant::now()) } else { None };

        let n_elems = logit_rows * MAX_TOPK;
        let n_bytes = n_elems * 4;
        let lse_bytes = logit_rows * 4;
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.topk_ids_host.ptr as *mut c_void,
                    self.scratch.topk_ids.ptr,
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw,
                ),
                "topk_ids pinned D2H",
            )?;
            cuda_check(
                cudaMemcpyAsync(
                    self.scratch.topk_vals_host.ptr as *mut c_void,
                    self.scratch.topk_vals.ptr,
                    n_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self.stream.raw,
                ),
                "topk_vals pinned D2H",
            )?;
            if need_lse {
                let lse_host = self
                    .scratch
                    .topk_lse_host
                    .as_ref()
                    .expect("LSE host scratch not allocated")
                    .ptr as *mut c_void;
                let lse_dev = self
                    .scratch
                    .topk_lse
                    .as_ref()
                    .expect("LSE device scratch not allocated")
                    .ptr;
                cuda_check(
                    cudaMemcpyAsync(
                        lse_host,
                        lse_dev,
                        lse_bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        self.stream.raw,
                    ),
                    "topk_lse pinned D2H",
                )?;
            }
        }
        let t_queued = if prof { Some(std::time::Instant::now()) } else { None };
        self.stream.sync()?;
        let t_synced = if prof { Some(std::time::Instant::now()) } else { None };
        drop(vis_buf);
        if let (Some(ts), Some(tst), Some(tl), Some(tq), Some(tsy)) = (t_start, t_staged, t_launched, t_queued, t_synced) {
            eprintln!(
                "PROF_FWD m={} kv={} graph={} staged_ms={:.3} launch_ms={:.3} d2hq_ms={:.3} sync_ms={:.3} total_ms={:.3}",
                m, max_kv_len, decode_graph_path,
                (tst - ts).as_secs_f64() * 1000.0,
                (tl - tst).as_secs_f64() * 1000.0,
                (tq - tl).as_secs_f64() * 1000.0,
                (tsy - tq).as_secs_f64() * 1000.0,
                (tsy - ts).as_secs_f64() * 1000.0,
            );
        }

        let ids_slice: &[i32] = bytemuck::cast_slice(&self.scratch.topk_ids_host.as_slice()[..n_bytes]);
        let vals_slice: &[f32] = bytemuck::cast_slice(&self.scratch.topk_vals_host.as_slice()[..n_bytes]);
        self.last_topk_lse.clear();
        if need_lse {
            let lse_host = self
                .scratch
                .topk_lse_host
                .as_ref()
                .expect("LSE host scratch not allocated");
            let lse_slice: &[f32] = bytemuck::cast_slice(&lse_host.as_slice()[..lse_bytes]);
            self.last_topk_lse.extend_from_slice(lse_slice);
        }
        Ok((ids_slice.to_vec(), vals_slice.to_vec()))
    }

    pub fn forward_step_mixed(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        vis_embds_f16: Option<&[u16]>,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, vis_embds_f16, false,
        )
    }

    pub fn forward_step_ex_with_lse(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
        need_lse: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, None, need_lse,
        )
    }

    pub fn forward_step_ex(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
        capture_taps: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_mixed_with_lse(
            tokens, meta, page_table, max_kv_len, logit_rows, use_graph, capture_taps, None, false,
        )
    }

    pub fn forward_step(
        &mut self,
        tokens: &[i32],
        meta: &[TokenMeta],
        page_table: &[i32],
        max_kv_len: usize,
        logit_rows: usize,
        use_graph: bool,
    ) -> Result<(Vec<i32>, Vec<f32>)> {
        self.forward_step_ex(tokens, meta, page_table, max_kv_len, logit_rows, use_graph, false)
    }

    /// Fast-ROI isolated microbenchmark of decode (M=1, 16, 32, 64) and prefill (M=256, 512, 1024)!
    pub fn run_fast_roi_bench(&mut self) -> Result<()> {
        let prof_bench = std::env::var_os("GLIMMER_PROFILE_BENCH").is_some();
        let pages = self.kv.alloc_pages(if prof_bench { 724 } else { 64 })?; // up to 92672 tokens of KV in prof mode
        let page_tbl = pages.clone();
        self.scratch
            .page_tbl_dev
            .copy_from_host(bytemuck::cast_slice(&page_tbl))?;

        println!("\n=== FAST-ROI SILICON BENCHMARK (glimmer-forge sm_86) ===");
        let ev0 = Event::new(true)?;
        let ev1 = Event::new(true)?;

        // 1. Single-token & Batched Decode (CUDA Graphed, 20 steps after 3 warmup)
        for &m in &[1usize, 4, 8, 16, 32, 64] {
            if m > self.scratch.max_batch { continue; }
            let tokens = vec![100i32; m];
            let meta: Vec<TokenMeta> = (0..m)
                .map(|i| TokenMeta {
                    pos: 128,
                    kv_pos: 128,
                    kv_len: 256,
                    page_off: 0,
                    swa_slot: (i % self.kv.max_swa_slots) as i32,
                    tree_base_kv: -1,
                    tree_mask: 0,
                })
                .collect();
            for _ in 0..3 {
                let _ = self.forward_step(&tokens, &meta, &page_tbl, 256, m, true)?;
            }
            let reps = 20;
            ev0.record(self.stream.raw)?;
            let key = (m, 256, false, Self::detect_kv_group_size(&meta), false);
            let g = self.graphs.get(&key).unwrap();
            for _ in 0..reps {
                g.launch(self.stream.raw)?;
            }
            ev1.record(self.stream.raw)?;
            self.stream.sync()?;
            let ms = ev0.elapsed_ms(&ev1)? / reps as f32;
            let agg_tps = (m as f32) * 1000.0 / ms;
            println!(
                "  DECODE M={:3} (graph, kv=256): {:6.2} ms/step | agg = {:7.1} tok/s (plain) | w/5x spec = {:7.1} tok/s",
                m, ms, agg_tps, agg_tps * 5.0
            );
        }

        // 2. Prefill Chunk Throughput (M = 128, 256, 512, 1024, 2048 at kv=M, PLUS M=128 decoded)
        for &m in &[128usize, 256, 512, 1024, 2048] {
            if m > self.scratch.max_batch { continue; }
            let tokens = vec![100i32; m];
            let meta: Vec<TokenMeta> = (0..m)
                .map(|i| TokenMeta {
                    pos: i as i32,
                    kv_pos: i as i32,
                    kv_len: m as i32,
                    page_off: 0,
                    swa_slot: 0,
                    tree_base_kv: -1,
                    tree_mask: 0,
                })
                .collect();
            self.scratch.tokens_dev.copy_from_host(bytemuck::cast_slice(&tokens))?;
            self.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&meta))?;
            // Warmup
            self.enqueue_forward(m, m, 1)?;
            self.stream.sync()?;
            let reps = 5;
            ev0.record(self.stream.raw)?;
            for _ in 0..reps {
                self.enqueue_forward(m, m, 1)?;
            }
            ev1.record(self.stream.raw)?;
            self.stream.sync()?;
            let ms = ev0.elapsed_ms(&ev1)? / reps as f32;
            println!(
                "  PREFILL M={:4} (kv={:4}):      {:6.2} ms/chunk | {:7.1} tok/s",
                m, m, ms, (m as f32) * 1000.0 / ms
            );
        }

        // 3. Per-op micro-breakdown at M=1, M=16, M=64, M=512 (layer 0 SWA + layer 3 Global + lm_head)
        println!("\n--- PER-OP GPU BREAKDOWN (ms scaled to 52 layers + lm_head) ---");
        let per_op_cases: Vec<(usize, usize)> = if prof_bench {
            vec![
                (1, 1000), (16, 1000), (24, 1000), (32, 1000),
                (1, 30914), (16, 30914), (24, 30914), (32, 30914),
                (1, 92160), (8, 92160), (16, 92160),
            ]
        } else {
            vec![(1, 256), (16, 256), (64, 256), (512, 512), (1024, 1024)]
        };
        for &(m, kv) in &per_op_cases {
            if m > self.scratch.max_batch { continue; }
            let m_pad = m.div_ceil(8) * 8;
            let base = if prof_bench { kv.saturating_sub(m) } else { 0 };
            let tokens = vec![100i32; m];
            let meta: Vec<TokenMeta> = (0..m).map(|i| TokenMeta {
                pos: (base + i) as i32, kv_pos: (base + i) as i32, kv_len: kv as i32,
                page_off: 0, swa_slot: (i % self.kv.max_swa_slots) as i32,
                tree_base_kv: -1, tree_mask: 0,
            }).collect();
            self.scratch.tokens_dev.copy_from_host(bytemuck::cast_slice(&tokens))?;
            self.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&meta))?;
            let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
            let kq_scale = 1.0f32 / 128.0f32.sqrt();
            let cfg = self.cfg();
            let time_op = |reps: usize, mut f: Box<dyn FnMut()>| -> Result<f32> {
                f();
                self.stream.sync()?;
                ev0.record(self.stream.raw)?;
                for _ in 0..reps { f(); }
                ev1.record(self.stream.raw)?;
                self.stream.sync()?;
                Ok(ev0.elapsed_ms(&ev1)? / reps as f32)
            };
            let (q_norm_ptr, k_norm_ptr) = match &self.backend {
                ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
                ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
            };
            let t_norm_q8 = time_op(20, Box::new(|| unsafe {
                match &self.backend {
                    ModelBackend::Q4Tc(w) => {
                        let l0 = &w.layers[0];
                        if matches!(l0.qkvg, WeightMat::Qe(_)) {
                            glimmer_rmsnorm_to_qe(self.scratch.residual.ptr, l0.attn_norm_f16.as_ptr(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                m as i32, m_pad as i32, 1e-5, self.stream.raw);
                        } else {
                            glimmer_rmsnorm_to_q8(self.scratch.residual.ptr, l0.attn_norm.as_ptr(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                                m as i32, m_pad as i32, 1e-5, self.stream.raw);
                        }
                    }
                    ModelBackend::MixedIq(w) => {
                        let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                        let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                        glimmer_iq_rmsnorm_only(self.scratch.residual.ptr, w.layers[0].attn_norm.as_ptr(),
                            self.scratch.act_xq.ptr, sx32, xsum16, m as i32, 6656, m_pad as i32, 1e-5, self.stream.raw);
                    }
                }
            }))?;
            let t_qkvg = time_op(20, Box::new(|| match &self.backend {
                ModelBackend::Q4Tc(w) => self.launch_mat(&w.layers[0].qkvg, self.scratch.qkvg.ptr, m, m_pad),
                ModelBackend::MixedIq(w) => {
                    let l0 = &w.layers[0];
                    self.launch_iq(&l0.attn_q, self.scratch.qkvg.ptr, 8704, m, m_pad);
                    self.launch_iq(&l0.attn_k, unsafe { (self.scratch.qkvg.ptr as *mut u8).add(4096 * 2) as *mut c_void }, 8704, m, m_pad);
                    self.launch_iq(&l0.attn_v, unsafe { (self.scratch.qkvg.ptr as *mut u8).add(4352 * 2) as *mut c_void }, 8704, m, m_pad);
                    self.launch_iq(&l0.attn_gate, unsafe { (self.scratch.qkvg.ptr as *mut u8).add(4608 * 2) as *mut c_void }, 8704, m, m_pad);
                }
            }))?;
            let t_qkrope = time_op(20, Box::new(|| unsafe {
                glimmer_qk_norm_rope_kv_store(self.scratch.qkvg.ptr, q_norm_ptr, k_norm_ptr,
                    self.scratch.meta_dev.ptr, self.scratch.page_tbl_dev.as_ptr(), self.scratch.q_buf.ptr,
                    self.kv.swa_pool.ptr, m as i32, 1, 0, self.kv.n_swa_layers as i32, 500000.0, 1e-5, self.stream.raw);
            }))?;
            let t_attn_swa = time_op(20, Box::new(|| unsafe {
                glimmer_paged_attn(self.scratch.q_buf.ptr, self.kv.swa_pool.ptr, self.scratch.page_tbl_dev.as_ptr(),
                    self.scratch.meta_dev.ptr, self.scratch.part_o.as_mut_ptr(), self.scratch.part_l.as_mut_ptr(),
                    self.scratch.fa8_scratch.ptr, 0, (m >= 65) as i32, 1,
                    self.scratch.attn_out.ptr, m as i32, kv as i32, max_splits_now as i32, 1, 0,
                    self.kv.n_swa_layers as i32, kq_scale, self.stream.raw);
            }))?;
            let t_attn_glb = time_op(20, Box::new(|| unsafe {
                glimmer_paged_attn(self.scratch.q_buf.ptr, self.kv.global_pool.ptr, self.scratch.page_tbl_dev.as_ptr(),
                    self.scratch.meta_dev.ptr, self.scratch.part_o.as_mut_ptr(), self.scratch.part_l.as_mut_ptr(),
                    self.scratch.fa8_scratch.ptr, 0, (m >= 65) as i32, 1,
                    self.scratch.attn_out.ptr, m as i32, kv as i32, max_splits_now as i32, 0, 0,
                    self.kv.n_global_layers as i32, kq_scale, self.stream.raw);
            }))?;
            let t_gate_q8 = time_op(20, Box::new(|| unsafe {
                match &self.backend {
                    ModelBackend::Q4Tc(w) => {
                        if matches!(w.layers[0].qkvg, WeightMat::Qe(_)) {
                            glimmer_attn_gate_to_qe(self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                m as i32, m_pad as i32, self.stream.raw);
                        } else {
                            glimmer_attn_gate_to_q8(self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                                m as i32, m_pad as i32, self.stream.raw);
                        }
                    }
                    ModelBackend::MixedIq(_) => {
                        let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                        let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                        glimmer_iq_attn_gate(self.scratch.attn_out.ptr, self.scratch.qkvg.ptr,
                            self.scratch.act_xq.ptr, sx32, xsum16, m as i32, m_pad as i32, self.stream.raw);
                    }
                }
            }))?;
            let t_wo = time_op(20, Box::new(|| match &self.backend {
                ModelBackend::Q4Tc(w) => self.launch_mat(&w.layers[0].wo, self.scratch.proj_out.ptr, m, m_pad),
                ModelBackend::MixedIq(w) => self.launch_iq(&w.layers[0].wo, self.scratch.proj_out.ptr, 6656, m, m_pad),
            }))?;
            let t_fused_post = time_op(20, Box::new(|| unsafe {
                match &self.backend {
                    ModelBackend::Q4Tc(w) => {
                        let l0 = &w.layers[0];
                        if matches!(l0.qkvg, WeightMat::Qe(_)) {
                            glimmer_post_norm_add_rmsnorm_to_qe(self.scratch.proj_out.ptr, l0.post_attn_norm_f16.as_ptr(),
                                l0.ffn_norm_f16.as_ptr(), self.scratch.residual.ptr, std::ptr::null_mut(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.ptr,
                                self.scratch.act_scales.as_mut_ptr(),
                                m as i32, m_pad as i32, 1e-8, 1e-5, 0, self.stream.raw);
                        } else {
                            glimmer_post_norm_add_rmsnorm_to_q8(self.scratch.proj_out.ptr, l0.post_attn_norm.as_ptr(),
                                l0.ffn_norm.as_ptr(), self.scratch.residual.ptr, std::ptr::null_mut(),
                                self.scratch.act_xq.ptr, self.scratch.act_ratios.as_mut_ptr(),
                                self.scratch.act_scales.as_mut_ptr(), self.scratch.act_sums.ptr,
                                m as i32, m_pad as i32, 1e-8, 1e-5, 0, self.stream.raw);
                        }
                    }
                    ModelBackend::MixedIq(w) => {
                        let l0 = &w.layers[0];
                        let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                        let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                        glimmer_iq_post_norm_add(self.scratch.proj_out.ptr, l0.post_attn_norm.as_ptr(),
                            l0.ffn_norm.as_ptr(), self.scratch.residual.ptr, std::ptr::null_mut(),
                            self.scratch.act_xq.ptr, sx32, xsum16, m as i32, m_pad as i32, 1e-8, 1e-5, 0, self.stream.raw);
                    }
                }
            }))?;
            let t_ffngu = time_op(20, Box::new(|| match &self.backend {
                ModelBackend::Q4Tc(w) => self.launch_mat(&w.layers[0].ffn_gu, self.scratch.ffn_gu.ptr, m, m_pad),
                ModelBackend::MixedIq(w) => {
                    let l0 = &w.layers[0];
                    self.launch_iq(&l0.ffn_gate, self.scratch.ffn_gu.ptr, 39936, m, m_pad);
                    self.launch_iq(&l0.ffn_up, unsafe { (self.scratch.ffn_gu.ptr as *mut u8).add(19968 * 2) as *mut c_void }, 39936, m, m_pad);
                }
            }))?;
            let t_swiglu_q8 = time_op(20, Box::new(|| unsafe {
                match &self.backend {
                    ModelBackend::Q4Tc(w) => {
                        if matches!(w.layers[0].qkvg, WeightMat::Qe(_)) {
                            glimmer_swiglu_to_qe(self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.ptr, self.scratch.act_scales.as_mut_ptr(),
                                m as i32, m_pad as i32, self.stream.raw);
                        } else {
                            glimmer_swiglu_to_q8(self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr,
                                self.scratch.act_ratios.as_mut_ptr(), self.scratch.act_scales.as_mut_ptr(),
                                self.scratch.act_sums.ptr, m as i32, m_pad as i32, self.stream.raw);
                        }
                    }
                    ModelBackend::MixedIq(_) => {
                        let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                        let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                        glimmer_iq_swiglu(self.scratch.ffn_gu.ptr, self.scratch.act_xq.ptr,
                            sx32, xsum16, m as i32, m_pad as i32, self.stream.raw);
                    }
                }
            }))?;
            let t_ffndn = time_op(20, Box::new(|| match &self.backend {
                ModelBackend::Q4Tc(w) => self.launch_mat(&w.layers[0].ffn_down, self.scratch.proj_out.ptr, m, m_pad),
                ModelBackend::MixedIq(w) => self.launch_iq(&w.layers[0].ffn_down, self.scratch.proj_out.ptr, 6656, m, m_pad),
            }))?;
            let lr = if m <= 64 { m } else { 1 };
            let lr_pad = lr.div_ceil(8) * 8;
            let t_lmhead = time_op(10, Box::new(|| match &self.backend {
                ModelBackend::Q4Tc(w) => self.launch_q4tc(&w.output, self.scratch.logits_raw.ptr, lr, lr_pad),
                ModelBackend::MixedIq(w) => self.launch_iq(&w.output, self.scratch.logits_raw.ptr, w.output.rows, lr, lr_pad),
            }))?;
            let t_topk = time_op(10, Box::new(|| unsafe {
                glimmer_logit_softcap_topk(self.scratch.logits_raw.ptr,
                    self.scratch.topk_tmp_ids.as_mut_ptr(), self.scratch.topk_tmp_vals.as_mut_ptr(),
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    self.scratch.topk_ids.as_mut_ptr(), self.scratch.topk_vals.as_mut_ptr(),
                    std::ptr::null_mut(),
                    lr as i32, 202048, MAX_TOPK as i32,
                    cfg.logit_scale, cfg.final_logit_softcap, self.stream.raw);
            }))?;
            let mm_tot = 52.0 * (t_qkvg + t_wo + t_ffngu + t_ffndn) + t_lmhead;
            let q8_tot = t_norm_q8 + 104.0 * t_fused_post + 52.0 * (t_gate_q8 + t_swiglu_q8 + t_qkrope);
            let attn_tot = 39.0 * t_attn_swa + 13.0 * t_attn_glb;
            println!(
                "  M={:3} kv={:3}: MM={:6.2}ms (qkvg={:.2} wo={:.2} gu={:.2} dn={:.2} lm={:.2}) | Q8+Norm={:5.2}ms (fpost={:.2} gate={:.2} swiglu={:.2} qkr={:.2}) | Attn={:5.2}ms (swa={:.2} glb={:.2}) | TopK={:.2}ms | SUM={:.2}ms",
                m, kv, mm_tot, 52.0*t_qkvg, 52.0*t_wo, 52.0*t_ffngu, 52.0*t_ffndn, t_lmhead,
                q8_tot, 104.0*t_fused_post, 52.0*t_gate_q8, 52.0*t_swiglu_q8, 52.0*t_qkrope,
                attn_tot, 39.0*t_attn_swa, 13.0*t_attn_glb, t_topk, mm_tot + q8_tot + attn_tot + t_topk
            );
        }

        if prof_bench {
            let ev_a = Event::new(true)?;
            let ev_b = Event::new(true)?;

            // 4. Long-context attention tests at M=1 and M=16.
            println!("\n--- PROF LONG-KV ATTN (single-layer ms, scaled x39 SWA / x13 GLB) ---");
            for &m in &[1usize, 16usize] {
                for &kv in &[256usize, 30914usize, 92160usize] {
                    if kv > 724 * 128 { continue; }
                    let base = kv.saturating_sub(m);
                    let meta: Vec<TokenMeta> = (0..m).map(|i| TokenMeta {
                        pos: (base + i) as i32, kv_pos: (base + i) as i32, kv_len: kv as i32,
                        page_off: 0, swa_slot: (i % self.kv.max_swa_slots) as i32,
                        tree_base_kv: -1, tree_mask: 0,
                    }).collect();
                    self.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&meta))?;
                    self.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&page_tbl))?;
                    let max_splits_now = (self.scratch.max_batch.max(2048) / m.max(1)).clamp(1, self.scratch.max_splits);
                    let kq_scale = 1.0f32 / 128.0f32.sqrt();
                    let stream = self.stream.raw;
                    let q_ptr = self.scratch.q_buf.ptr;
                    let page_ptr = self.scratch.page_tbl_dev.as_ptr();
                    let meta_ptr = self.scratch.meta_dev.ptr;
                    let part_o = self.scratch.part_o.as_mut_ptr();
                    let part_l = self.scratch.part_l.as_mut_ptr();
                    let fa8 = self.scratch.fa8_scratch.ptr;
                    let out_ptr = self.scratch.attn_out.ptr;
                    let run_attn = |pool: *const c_void, is_swa: i32, n_layers: usize, reps: usize| -> Result<f32> {
                        for _ in 0..2 {
                            unsafe { glimmer_paged_attn(q_ptr, pool, page_ptr, meta_ptr, part_o, part_l, fa8, 0, 0, 1, out_ptr, m as i32, kv as i32, max_splits_now as i32, is_swa, 0, n_layers as i32, kq_scale, stream); }
                        }
                        self.stream.sync()?;
                        ev_a.record(self.stream.raw)?;
                        for _ in 0..reps {
                            unsafe { glimmer_paged_attn(q_ptr, pool, page_ptr, meta_ptr, part_o, part_l, fa8, 0, 0, 1, out_ptr, m as i32, kv as i32, max_splits_now as i32, is_swa, 0, n_layers as i32, kq_scale, stream); }
                        }
                        ev_b.record(self.stream.raw)?;
                        self.stream.sync()?;
                        Ok(ev_a.elapsed_ms(&ev_b)? / reps as f32)
                    };
                    let swa = run_attn(self.kv.swa_pool.ptr, 1, self.kv.n_swa_layers, 10)?;
                    let glb = run_attn(self.kv.global_pool.ptr, 0, self.kv.n_global_layers, 10)?;
                    println!(
                        "  ATTN M={:2} kv={:6}: swa1={:.3}ms glb1={:.3}ms | 39*swa={:.2}ms 13*glb={:.2}ms tot={:.2}ms",
                        m, kv, swa, glb, 39.0 * swa, 13.0 * glb, 39.0 * swa + 13.0 * glb
                    );
                }
            }

            // 5. Embdedding host-BF16 lookup latency (MixedIq only).
            if let ModelBackend::MixedIq(w) = &self.backend {
                println!("\n--- PROF EMBED LOOKUP (glimmer_iq_embd_rmsnorm = embd_lookup_bf16_host_rmsnorm_kernel) ---");
                let sx32 = self.scratch.iq_sx32.as_ref().unwrap().as_mut_ptr();
                let xsum16 = self.scratch.iq_xsum16.as_ref().unwrap().ptr;
                for &em in &[1usize, 8, 1024] {
                    let toks = vec![100i32; em];
                    let meta: Vec<TokenMeta> = (0..em).map(|i| TokenMeta {
                        pos: i as i32, kv_pos: i as i32, kv_len: em as i32,
                        page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
                    }).collect();
                    self.scratch.tokens_dev.copy_from_host(bytemuck::cast_slice(&toks))?;
                    self.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&meta))?;
                    let m_pad = em.div_ceil(8) * 8;
                    let stream = self.stream.raw;
                    let tok_ptr = self.scratch.cur_tokens_ptr();
                    let res_ptr = self.scratch.residual.ptr;
                    let xq_ptr = self.scratch.act_xq.ptr;
                    let an_ptr = w.layers[0].attn_norm.as_ptr();
                    let emb_ptr = w.tok_embd_bf16.dev_ptr;
                    let call = || unsafe {
                        glimmer_iq_embd_rmsnorm(emb_ptr, tok_ptr, std::ptr::null(), an_ptr, res_ptr, xq_ptr, sx32, xsum16, em as i32, m_pad as i32, 1e-5, stream);
                    };
                    call(); call();
                    self.stream.sync()?;
                    ev_a.record(self.stream.raw)?;
                    for _ in 0..20 { call(); }
                    ev_b.record(self.stream.raw)?;
                    self.stream.sync()?;
                    let ms = ev_a.elapsed_ms(&ev_b)? / 20.0;
                    let bytes = em * 6656 * 2;
                    println!(
                        "  EMBD_LOOKUP M={:4}: {:.4} ms/call ({:.1} us) | host BF16 touched={} B -> {:.1} GB/s",
                        em, ms, ms * 1000.0, bytes, bytes as f64 / (ms as f64 * 1e-3) / 1e9
                    );
                }
            }

            // 6. Per-quant-kind timing aggregate over the whole model (MixedIq only).
            if let ModelBackend::MixedIq(w) = &self.backend {
                println!("\n--- PROF PER-QUANT-KIND (MixedIq launch_iq, full-model aggregate M=1 & M=1024) ---");
                type QuantKey = (i32, usize, usize, usize);
                type QuantEntry = (usize, *const MixedMatrix, usize, &'static str);
                let mut entries: std::collections::HashMap<QuantKey, QuantEntry> = std::collections::HashMap::new();
                for l in &w.layers {
                    for (mat, stride) in [
                        (&l.attn_q, 8704usize), (&l.attn_k, 8704), (&l.attn_v, 8704), (&l.attn_gate, 8704),
                        (&l.wo, 6656), (&l.ffn_gate, 39936), (&l.ffn_up, 39936), (&l.ffn_down, 6656),
                    ] {
                        let (bs, bb) = mat.kind.block_size_and_bytes();
                        let bytes = (mat.rows * mat.cols / bs) * bb;
                        let key = (mat.kind as i32, mat.rows, mat.cols, stride);
                        let e = entries.entry(key).or_insert((0, mat as *const MixedMatrix, bytes, mat.kind.name()));
                        e.0 += 1;
                    }
                }
                {
                    let (bs, bb) = w.output.kind.block_size_and_bytes();
                    let bytes = (w.output.rows * w.output.cols / bs) * bb;
                    let key = (w.output.kind as i32, w.output.rows, w.output.cols, w.output.rows);
                    let e = entries.entry(key).or_insert((0, &w.output as *const MixedMatrix, bytes, w.output.kind.name()));
                    e.0 += 1;
                }
                let mut agg: std::collections::HashMap<&'static str, (usize, usize, f64, f64)> = std::collections::HashMap::new();
                let mut totals_m1 = 0.0f64;
                let mut totals_m1024 = 0.0f64;
                for ((_kid, rows, cols, ystride), (cnt, ptr, mat_bytes, name)) in entries {
                    let mat = unsafe { &*ptr };
                    let (dst, m_eff) = if rows == 202048 {
                        (self.scratch.logits_raw.ptr, 1usize)
                    } else if rows == 19968 && cols == 6656 {
                        (self.scratch.ffn_gu.ptr, 0usize)
                    } else if rows == 6656 || cols == 19968 {
                        (self.scratch.proj_out.ptr, 0usize)
                    } else {
                        (self.scratch.qkvg.ptr, 0usize)
                    };
                    let mut meas = [0.0f64; 2];
                    for (mi, &m_full) in [1usize, 1024usize].iter().enumerate() {
                        let mm = if m_eff == 1 { 1 } else { m_full };
                        let m_pad = mm.div_ceil(8) * 8;
                        self.launch_iq(mat, dst, ystride, mm, m_pad);
                        self.stream.sync()?;
                        let reps = if mm == 1 { 10 } else { 3 };
                        ev_a.record(self.stream.raw)?;
                        for _ in 0..reps {
                            self.launch_iq(mat, dst, ystride, mm, m_pad);
                        }
                        ev_b.record(self.stream.raw)?;
                        self.stream.sync()?;
                        meas[mi] = ev_a.elapsed_ms(&ev_b)? as f64 / reps as f64;
                    }
                    let bytes_total = mat_bytes * cnt;
                    let ms1_total = meas[0] * cnt as f64;
                    let ms1024_total = meas[1] * cnt as f64;
                    totals_m1 += ms1_total;
                    totals_m1024 += ms1024_total;
                    println!(
                        "  KIND_SHAPE {} {:5}x{:5} stride={:5} x{:2} | {:6.3} MB | per-call M1={:.4}ms M1024={:.3}ms | total M1={:.3}ms ({:.1} GB/s) M1024={:.2}ms ({:.1} GB/s) M1024_TFLOPS~{:.1}",
                        name, rows, cols, ystride, cnt,
                        mat_bytes as f64 * cnt as f64 / 1e6,
                        meas[0], meas[1], ms1_total,
                        bytes_total as f64 / (ms1_total * 1e-3) / 1e9,
                        ms1024_total,
                        bytes_total as f64 / (ms1024_total * 1e-3) / 1e9,
                        2.0 * (rows as f64) * (cols as f64) * 1024.0 * cnt as f64 / (ms1024_total * 1e-3) / 1e12,
                    );
                    let a = agg.entry(name).or_insert((0, 0, 0.0, 0.0));
                    a.0 += cnt;
                    a.1 += bytes_total;
                    a.2 += ms1_total;
                    a.3 += ms1024_total;
                }
                let mut kinds: Vec<(&'static str, usize, usize, f64, f64)> = agg.into_iter().map(|(k, v)| (k, v.0, v.1, v.2, v.3)).collect();
                kinds.sort_by(|a, b| b.3.partial_cmp(&a.3).unwrap());
                println!("  --- KIND AGGREGATE (sum over all 52 layers + lm_head, M=1 total={:.2}ms, M=1024 total={:.1}ms) ---", totals_m1, totals_m1024);
                let mut cum1 = 0.0f64;
                let mut cum1024 = 0.0f64;
                for (name, cnt, bytes, ms1, ms1024) in &kinds {
                    cum1 += ms1;
                    cum1024 += ms1024;
                    println!(
                        "  KIND {:9} x{:3} {:6.2} GB | M1={:6.2}ms ({:4.1}% cum {:4.1}%) {:6.1} GB/s | M1024={:6.1}ms ({:4.1}% cum {:4.1}%) {:6.1} GB/s",
                        name, cnt, *bytes as f64 / 1e9,
                        ms1, 100.0 * ms1 / totals_m1, 100.0 * cum1 / totals_m1,
                        *bytes as f64 / (ms1 * 1e-3) / 1e9,
                        ms1024, 100.0 * ms1024 / totals_m1024, 100.0 * cum1024 / totals_m1024,
                        *bytes as f64 / (ms1024 * 1e-3) / 1e9,
                    );
                }
            }

            // 7. Full forward step wall times at target tree sizes and long kv.
            println!("\n--- PROF FULL FORWARD (wall incl D2H, backend graph path) ---");
            for &(m, kv) in &[
                (1usize, 1000usize), (16, 1000), (24, 1000), (32, 1000),
                (1, 30914), (16, 30914), (24, 30914), (32, 30914),
                (1, 92160), (8, 92160),
            ] {
                if m > self.scratch.max_batch { continue; }
                let base = kv.saturating_sub(m);
                let tokens = vec![100i32; m];
                let meta: Vec<TokenMeta> = (0..m).map(|i| TokenMeta {
                    pos: (base + i) as i32, kv_pos: (base + i) as i32, kv_len: kv as i32,
                    page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
                }).collect();
                for _ in 0..2 {
                    let _ = self.forward_step(&tokens, &meta, &page_tbl, kv, m, true)?;
                }
                let reps = 3usize;
                let t_f = std::time::Instant::now();
                for _ in 0..reps {
                    let _ = self.forward_step(&tokens, &meta, &page_tbl, kv, m, true)?;
                }
                let ms = t_f.elapsed().as_secs_f64() * 1000.0 / reps as f64;
                println!("  FWD m={:2} kv={:6}: {:.3} ms/step (wall incl D2H)", m, kv, ms);
            }
        }
        cuda_check(unsafe { cudaDeviceSynchronize() }, "sync")?;
        self.kv.free_page_list(&pages);
        let _ = (num_slabs(GROUP), );
        Ok(())
    }
}
