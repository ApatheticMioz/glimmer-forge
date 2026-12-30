//! `ScratchArena`: pre-allocated forward-pass scratch, double-buffered
//! prefill staging, and lazy LSE scratch.

use crate::cuda::{vram_info, DevBuf, PinnedBuf};
use crate::ffi::TokenMeta;
use anyhow::{bail, Result};
use std::ffi::c_void;

use super::kv_groups::KV_GROUP_TABLE_ROWS;
use super::MAX_TOPK;
use crate::ffi::*;
/// Pre-allocated GPU scratch arena for forward pass up to `max_batch` tokens.
pub struct ScratchArena {
    pub max_batch: usize,
    pub max_splits: usize,
    pub tokens_dev: DevBuf,   // [max_batch] i32
    pub meta_dev: DevBuf,     // [max_batch + KV_GROUP_TABLE_ROWS] TokenMeta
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
    // Attention split-KV partial buffers & 16.5 MiB 32K-chunked fa8_int8 scratch (18 MiB alloc, even at 1M!)
    pub part_o: DevBuf,       // [max_splits_total, 32, 128] f32
    pub part_l: DevBuf,       // [max_splits_total, 32, 2] f32
    pub fa8_scratch: DevBuf,  // 18 MiB alloc (FA8_CHUNK=32768: K8 8M + V8 8M + SK/SV 0.5M = 16.5 MiB)
    pub rope_tab: DevBuf,     // [max_batch, 64] float2 precomputed RoPE sin/cos
    // Logits & Top-K output (sized for up to `max_logit_rows` output rows at once)
    pub max_logit_rows: usize,
    pub logits_raw: DevBuf,    // [max_logit_rows, 202048] half
    pub topk_tmp_ids: DevBuf,  // [max_logit_rows, 64 * 64] i32
    pub topk_tmp_vals: DevBuf, // [max_logit_rows, 64 * 64] f32
    pub topk_lse_tmp_max: Option<DevBuf>, // lazily allocated only on first logprobs request
    pub topk_lse_tmp_sum: Option<DevBuf>, // lazily allocated only on first logprobs request
    pub topk_ids: DevBuf,      // [max_logit_rows, 64] i32
    pub topk_vals: DevBuf,     // [max_logit_rows, 64] f32
    pub topk_lse: Option<DevBuf>, // lazily allocated [max_logit_rows] f32 (exact full-vocab logsumexp)
    pub topk_ids_host: PinnedBuf,  // `max_logit_rows * MAX_TOPK * 4` B pinned D2H staging
    pub topk_vals_host: PinnedBuf, // `max_logit_rows * MAX_TOPK * 4` B pinned D2H staging
    pub topk_lse_host: Option<PinnedBuf>, // lazily allocated `max_logit_rows * 4` B pinned D2H staging for full-vocab LSE
    // Tap capture buffer for DFlash-2 (5 layers x taps_rows x 6656 half); rows compacted to
    // the tail of large prefill chunks (DF_RING_CAP=2592 is the only history the ring keeps).
    pub taps_buf: DevBuf,
    pub taps_rows: usize,
    // Profile 2 (MixedIq) per-k32 activation metadata (allocated ONLY when is_mixed == true -> 0 bytes for Profile 1!)
    pub iq_sx32: Option<DevBuf>,         // [624][max_m_pad] f32 (`624 * max_m_pad * 4` B; 2.44 MiB @ max_m_pad=1024)
    pub iq_xsum16: Option<DevBuf>,       // [624][max_m_pad] short4 (`624 * max_m_pad * 8` B; 4.88 MiB @ max_m_pad=1024)
    // Optional WHT-256 Rotated cuBLAS INT8 Prefill scratch (~358 MiB, allocated only when free VRAM >= 1.8 GiB!)
    pub w8a8_w_i8: Option<DevBuf>,      // `19968 * 6656` B = 126.75 MiB
    pub w8a8_w_scale: Option<DevBuf>,   // `19968 * 4` B = 79,872 B
    pub w8a8_x_i8: Option<DevBuf>,      // `max_batch * 19968` B (19.5 MiB @ max_batch=1024)
    pub w8a8_x_scale: Option<DevBuf>,   // `max_batch * 4` B (4 KiB @ max_batch=1024)
    pub w8a8_c_i32: Option<DevBuf>,     // 84 MiB tiled int32 accum (168 MiB when max_batch > 1024)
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
        let meta_bytes = (max_batch + KV_GROUP_TABLE_ROWS) * std::mem::size_of::<TokenMeta>();
        let taps_rows = max_batch.min(crate::dflash::DF_RING_CAP);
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
        // Initialise QE kernel attributes / workspace state before the
        // reporting `vram_info()` below and before any CUDA graph capture:
        // `glimmer_q4tcqe_init` / `glimmer_iq_qe_init` set
        // `MaxDynamicSharedMemorySize` on their specialisations, and the IQ
        // QE init also allocates the shared `g_qe_ticket` / `g_qe_flags` /
        // `g_qe_ws` state used by `glimmer_iq_qe_matmul`.
        unsafe {
            if !is_mixed {
                glimmer_q4tcqe_init(std::ptr::null_mut());
            } else {
                // IQ3_XXS-QE / IQ3_S-QE: initialise `g_qe_ticket` / flags /
                // workspace and the QE kernels' dynamic-smem attributes
                // before any CUDA graph capture.
                glimmer_iq_qe_init(std::ptr::null_mut());
            }
            glimmer_attn_init(std::ptr::null_mut());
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
