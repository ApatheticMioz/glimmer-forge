//! Draft-block execution: tap injection, weight-matrix launch dispatch, and
//! the public `draft_block*` entry points. Graph enqueue lives in `graph`.

use super::{DF_MAX_BLOCK, DF_TOP_K, HD_TOK_Q8_BYTES, DraftLattice, DraftWeightMat, DFlash2Drafter};
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, DevBuf, Event, GraphExec, PinnedBuf,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::weights::{Q4kQeMatrix, Q4TcMatrix, Q4TcQeMatrix, WeightMat};
use anyhow::{bail, Result};
use lru::LruCache;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use super::graph::{prof_draft_ops_enabled, prof_enabled};

const DRAFT_GRAPH_CAP: usize = 32;
/// One clean INFO warmup line; routine captures are DEBUG.
static DRAFT_GRAPH_CACHE_WARMUP_LOGGED: AtomicBool = AtomicBool::new(false);

/// Order-only sidecar for `draft_graphs`: LRU (front) -> MRU (back), `()`
/// values. Capacity is deliberately `usize::MAX`: `put` must never evict
/// tracking while `draft_graphs` still holds the graph. Eviction is
/// explicit, so the two maps never diverge.
type DraftGraphLru = LruCache<(usize, usize), ()>;

/// Dynamic cap state for the draft graph cache: shares the target decode
/// graph cache's VRAM-pressure shrink, hysteresis recovery, and drop policy.
struct DraftGraphState {
    order: DraftGraphLru,
    cap: usize,
}

impl DraftGraphState {
    fn new() -> Self {
        crate::engine::DRAFT_GRAPH_CACHE_METRICS.set_cap(DRAFT_GRAPH_CAP);
        Self {
            order: LruCache::unbounded(),
            cap: DRAFT_GRAPH_CAP,
        }
    }
}

fn draft_graph_lru_map() -> &'static Mutex<HashMap<usize, DraftGraphState>> {
    static MAP: OnceLock<Mutex<HashMap<usize, DraftGraphState>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Per-drafter pinned staging for `draft_block_batch_with_beg` inputs.
/// Keyed by `tokens_dev.ptr`, like `draft_graph_lru_map`: a drafter has
/// no staging field of its own (the struct lives in `mod.rs`), and the
/// key stays unique for as long as that drafter's device buffers live.
/// Each entry is sized `5 * max_m * 4` bytes, covering the worst case
/// `2*m + 3*B` i32 elements (`m <= max_m`, `B <= max_m`).
fn draft_stage_pin() -> &'static Mutex<HashMap<usize, PinnedBuf>> {
    static MAP: OnceLock<Mutex<HashMap<usize, PinnedBuf>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Remove one drafter's entries from both process-global caches keyed by
/// `tokens_dev.ptr` (`draft_stage_pin` and `draft_graph_lru_map`).
///
/// Called from `Drop for DFlash2Drafter` (in `mod.rs`) while `tokens_dev`
/// is still live, so the key is the address that drafter allocated. Without
/// this, a `ParkedVisionSwap` drop/reload cycle leaked the
/// `cudaMallocHost` staging slab in `draft_stage_pin` for the lifetime of
/// the process, and left stale `DraftGraphState` LRU entries behind: if
/// CUDA reused the same device address for the reloaded drafter, the new
/// drafter would inherit the previous drafter's LRU order/cap. Removing
/// the entries makes each reload start from a clean global state, and
/// repeated cycles never accumulate pinned host RAM.
///
/// The removed `PinnedBuf` is dropped only after its map lock is
/// released, so `cudaFreeHost` (in `PinnedBuf::drop`) runs without
/// holding either global lock. The two locks are never held at once.
/// Lock poisoning is recovered from rather than unwrapped: a `Drop`
/// implementation must not panic, including while already unwinding.
/// Idempotent: removing an absent key is a no-op, and `key == 0`
/// (a null `tokens_dev.ptr`) never identifies a live entry.
pub(super) fn cleanup_dflash_global_state(key: usize) {
    if key == 0 {
        return;
    }
    let removed_pin = {
        let mut map = draft_stage_pin()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.remove(&key)
    };
    // RAII: `PinnedBuf::drop` calls `cudaFreeHost` for the removed
    // `cudaMallocHost` staging buffer. No manual `cudaFreeHost` here:
    // freeing it by hand and then dropping the `PinnedBuf` would
    // double-free.
    drop(removed_pin);
    let removed_state = {
        let mut map = draft_graph_lru_map()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        map.remove(&key)
    };
    drop(removed_state);
}

/// Async H2D copy of `elems` i32s from `pin` at element offset
/// `elem_off` into `dev`. Mirrors `DevBuf::copy_from_pinned_async`
/// (bounds-checked, same error shape) but with a source offset, which
/// that helper does not take: the packed draft inputs live in one
/// pinned slab and the five destinations are separate `*_dev` buffers.
fn copy_pinned_range_async(
    dev: &DevBuf,
    pin: &PinnedBuf,
    elem_off: usize,
    elems: usize,
    stream: *mut c_void,
) -> Result<()> {
    let byte_off = elem_off * 4;
    let bytes = elems * 4;
    if byte_off + bytes > pin.bytes || bytes > dev.bytes {
        bail!(
            "pinned H2D range overflow: off={} bytes={} pin={} dev={}",
            byte_off,
            bytes,
            pin.bytes,
            dev.bytes
        );
    }
    cuda_check(
        unsafe {
            cudaMemcpyAsync(
                dev.ptr,
                pin.ptr.add(byte_off) as *const c_void,
                bytes,
                CUDA_MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        },
        "cudaMemcpyAsync pinned H2D range",
    )
}

impl DFlash2Drafter {
    pub(super) fn launch_q4tc(&self, mat: &Q4TcMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_q4tc_matmul");
            glimmer_q4tc_matmul(
                mat.w.ptr, mat.s.ptr, mat.z.ptr,
                self.act_xq.ptr, self.act_ratios.as_ptr(), self.act_scales.as_ptr(), self.act_sums.ptr,
                y_ptr, m as i32, mat.rows as i32, mat.cols as i32,
                mat.slabs as i32, mat.groups_per_slab as i32, m_pad as i32, stream,
            );
        }
    }

    pub(super) fn launch_q4tc_qe(&self, mat: &Q4TcQeMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_q4tcqe_matmul");
            glimmer_q4tcqe_matmul(
                mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_ptr(),
                y_ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream,
            );
        }
    }


    #[inline]
    pub(super) fn xs32_ptr(&self) -> *mut c_void {
        self.xs32_buf
            .as_ref()
            .expect("Q4kQe xs32_buf must be allocated when at least one matrix is Q4kQe")
            .ptr
    }

    pub(super) fn launch_q4kqe(&self, mat: &Q4kQeMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_q4kqe_matmul");
            glimmer_q4kqe_matmul(
                mat.w.ptr,
                mat.h.ptr,
                self.act_xq.ptr,
                self.xs32_ptr(),
                self.act_scales.as_ptr(),
                y_ptr,
                mat.rows as i32,
                mat.cols as i32,
                m as i32,
                m_pad as i32,
                mat.rows as i32,
                stream,
            );
        }
    }

    /// Conv-side0 for the matrix that consumes its output. Uniform matrices
    /// take the fused Q4TC_QE path (`glimmer_dflash_conv_side0_to_qe`) or
    /// the legacy Q8G256 path (`glimmer_dflash_conv_side0_to_q8`); `Q4kQe`
    /// matrices take the fused Q4kQe path
    /// (`glimmer_dflash_conv_side0_to_q4kqe[_h]`), quantizing conv side 0
    /// directly into `act_xq` / `xs32_buf` / `act_scales` with no
    /// intermediate buffer.
    pub(super) fn conv_side0_to_activations_ex(
        &self,
        mat: &DraftWeightMat,
        h_in: *const c_void,
        conv_base: &DevBuf,
        dyn_is_f16: bool,
        m: usize,
        m_pad: usize,
        block_len: usize,
        stream: *mut c_void,
    ) {
        unsafe {
            match mat {
                DraftWeightMat::Uniform(WeightMat::Qe(_)) => {
                    if dyn_is_f16 {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side0_to_qe_h");
                        glimmer_dflash_conv_side0_to_qe_h(
                            h_in, self.dyn_buf.ptr, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side0_to_qe");
                        glimmer_dflash_conv_side0_to_qe(
                            h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    }
                }
                DraftWeightMat::Uniform(WeightMat::Legacy(_)) => {
                    debug_assert!(!dyn_is_f16, "legacy conv_side0_to_q8 requires f32 dyn buffer");
                    crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side0_to_q8");
                    glimmer_dflash_conv_side0_to_q8(
                        h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                        self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                        m as i32, m_pad as i32, block_len as i32, stream,
                    );
                }
                DraftWeightMat::Q4kQe(_) => {
                    if dyn_is_f16 {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side0_to_q4kqe_h");
                        glimmer_dflash_conv_side0_to_q4kqe_h(
                            h_in, self.dyn_buf.ptr, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.xs32_ptr(), self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    } else {
                        crate::cuda::trace_operation("launch", "glimmer_dflash_conv_side0_to_q4kqe");
                        glimmer_dflash_conv_side0_to_q4kqe(
                            h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.xs32_ptr(), self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    }
                }
            }
        }
    }

    #[inline]
    pub(super) fn launch_draft_mat(
        &self,
        mat: &DraftWeightMat,
        y_ptr: *mut c_void,
        m: usize,
        m_pad: usize,
        stream: *mut c_void,
    ) {
        match mat {
            DraftWeightMat::Uniform(WeightMat::Qe(q)) => self.launch_q4tc_qe(q, y_ptr, m, m_pad, stream),
            DraftWeightMat::Uniform(WeightMat::Legacy(tc)) => self.launch_q4tc(tc, y_ptr, m, m_pad, stream),
            DraftWeightMat::Q4kQe(q) => self.launch_q4kqe(q, y_ptr, m, m_pad, stream),
        }
    }

    /// FUSED single-GEMM + single-store context KV injection for ALL 5 draft layers!
    /// Optionally also captures pre-RoPE Q8_H128 K/V into pageable host RAM for Native Glimmer Forge HiDraft (0 WDDM bloat!).
    fn inject_taps_impl(
        &self,
        taps_ptr: *const c_void,
        positions: &[i32],
        slots: &[i32],
        mut capture_out: Option<&mut Vec<u8>>,
        defer_capture: bool,
        write_ring: bool,
        stream: *mut c_void,
    ) -> Result<usize> {
        let total = positions.len();
        if total == 0 {
            return Ok(0);
        }
        let _qe_owner = crate::ffi::QeOwnerGuard::draft();
        if defer_capture && total > self.max_m {
            bail!("deferred hidraft capture length {} exceeds max_m {}", total, self.max_m);
        }
        // One reserve for the whole capture (not one `extend_from_slice`
        // realloc per `max_m` chunk). No-op on the deferred path, where
        // `capture_out` is `None`.
        if let Some(out) = capture_out.as_mut() {
            out.reserve(total.saturating_mul(HD_TOK_Q8_BYTES));
        }
        let mut off = 0usize;
        let mut deferred_bytes = 0usize;
        while off < total {
            let chunk = (total - off).min(self.max_m);
            let m_pad = chunk.div_ceil(8) * 8;
            if write_ring {
                self.pos_dev.copy_from_host_async(bytemuck::cast_slice(&positions[off..off + chunk]), stream)?;
                self.slot_dev.copy_from_host_async(bytemuck::cast_slice(&slots[off..off + chunk]), stream)?;
            }
            let src = unsafe { (taps_ptr as *const u8).add(off * 33280 * 2) as *const c_void };

            unsafe {
                match &self.fc {
                    DraftWeightMat::Uniform(WeightMat::Qe(q)) => {
                        crate::cuda::trace_operation("launch", "glimmer_quant_half_to_qe");
                        glimmer_quant_half_to_qe(
                            src, self.act_xq.ptr, self.act_ratios.ptr,
                            self.act_scales.as_mut_ptr(),
                            chunk as i32, 33280, m_pad as i32, stream,
                        );
                        self.launch_q4tc_qe(q, self.hidden.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::Uniform(WeightMat::Legacy(tc)) => {
                        crate::cuda::trace_operation("launch", "glimmer_quant_half_to_q8");
                        glimmer_quant_half_to_q8(
                            src, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                            self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                            chunk as i32, 33280, 5, 26, m_pad as i32, stream,
                        );
                        self.launch_q4tc(tc, self.hidden.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::Q4kQe(_) => {
                        crate::cuda::trace_operation("launch", "glimmer_quant_half_to_q4kqe");
                        glimmer_quant_half_to_q4kqe(
                            src, self.act_xq.ptr, self.xs32_ptr(),
                            self.act_scales.as_mut_ptr(),
                            chunk as i32, 33280, m_pad as i32, stream,
                        );
                        self.launch_draft_mat(&self.fc, self.hidden.ptr, chunk, m_pad, stream);
                    }
                }
                match &self.kv_ctx_all5 {
                    DraftWeightMat::Uniform(WeightMat::Qe(q)) => {
                        crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_qe");
                        glimmer_rmsnorm_to_qe(
                            self.hidden.ptr, self.enc_output_norm_f16.as_ptr(),
                            self.act_xq.ptr, self.act_ratios.ptr,
                            self.act_scales.as_mut_ptr(),
                            chunk as i32, m_pad as i32, self.cfg.rms_eps,
                            std::ptr::null_mut(), stream,
                        );
                        // ONE GEMM for ALL 5 draft layers!
                        self.launch_q4tc_qe(q, self.qkv_buf.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::Uniform(WeightMat::Legacy(tc)) => {
                        crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_q8");
                        glimmer_rmsnorm_to_q8(
                            self.hidden.ptr, self.enc_output_norm.as_ptr(),
                            self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                            self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                            chunk as i32, m_pad as i32, self.cfg.rms_eps, stream,
                        );
                        // ONE GEMM for ALL 5 draft layers!
                        self.launch_q4tc(tc, self.qkv_buf.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::Q4kQe(_) => {
                        crate::cuda::trace_operation("launch", "glimmer_rmsnorm_to_q4kqe");
                        glimmer_rmsnorm_to_q4kqe(
                            self.hidden.ptr, self.enc_output_norm_f16.as_ptr(),
                            self.act_xq.ptr, self.xs32_ptr(),
                            self.act_scales.as_mut_ptr(),
                            chunk as i32, m_pad as i32, self.cfg.rms_eps,
                            std::ptr::null_mut(), stream,
                        );
                        // ONE GEMM for ALL 5 draft layers!
                        self.launch_draft_mat(&self.kv_ctx_all5, self.qkv_buf.ptr, chunk, m_pad, stream);
                    }
                }
                if write_ring {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_ctx_kv_store_all5");
                    glimmer_dflash_ctx_kv_store_all5(
                        self.qkv_buf.ptr,
                        self.k_norms_all5.as_ptr(),
                        self.pos_dev.as_ptr(),
                        self.slot_dev.as_ptr(),
                        self.ring_k.ptr,
                        self.ring_v.ptr,
                        chunk as i32,
                        self.cfg.rope_freq_base,
                        self.cfg.rms_eps,
                        stream,
                    );
                }
                if defer_capture || capture_out.is_some() {
                    crate::cuda::trace_operation("launch", "glimmer_dflash_ctx_kv_capture_q8");
                    glimmer_dflash_ctx_kv_capture_q8(
                        self.qkv_buf.ptr,
                        self.k_norms_all5.as_ptr(),
                        self.hd_cap_dev.ptr,
                        chunk as i32,
                        self.cfg.rms_eps,
                        stream,
                    );
                    let nbytes = chunk * HD_TOK_Q8_BYTES;
                    let cap_p = self.hd_cap_host.lock().unwrap();
                    cuda_check(
                        cudaMemcpyAsync(
                            cap_p.ptr as *mut c_void,
                            self.hd_cap_dev.ptr,
                            nbytes,
                            CUDA_MEMCPY_DEVICE_TO_HOST,
                            stream,
                        ),
                        "hidraft capture D2H",
                    )?;
                    if defer_capture {
                        deferred_bytes = nbytes;
                    } else if let Some(ref mut out_vec) = capture_out {
                        cuda_check(cudaStreamSynchronize(stream), "hidraft capture sync")?;
                        out_vec.extend_from_slice(&cap_p.as_slice()[..nbytes]);
                    }
                }
            }
            off += chunk;
        }
        Ok(deferred_bytes)
    }

    pub fn inject_taps_ex(
        &self,
        taps_ptr: *const c_void,
        positions: &[i32],
        slots: &[i32],
        capture_out: Option<&mut Vec<u8>>,
        write_ring: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        self.inject_taps_impl(taps_ptr, positions, slots, capture_out, false, write_ring, stream)?;
        Ok(())
    }

    /// Zero-sync HiDraft capture: enqueues D2H copy into `hd_cap_host` on `stream` and returns `pending_bytes`.
    /// Caller MUST call `read_hd_cap_host_slice(pending_off, pending_bytes, &mut out_vec)` after `stream` is next synced
    /// (e.g. by `draft_block_batch_with_beg` or `forward_step_ex`) and before reusing `hd_cap_host`.
    pub fn inject_taps_deferred(
        &self,
        taps_ptr: *const c_void,
        positions: &[i32],
        slots: &[i32],
        write_ring: bool,
        stream: *mut c_void,
    ) -> Result<usize> {
        self.inject_taps_impl(taps_ptr, positions, slots, None, true, write_ring, stream)
    }

    pub fn read_hd_cap_host_slice(&self, off: usize, nbytes: usize, out_vec: &mut Vec<u8>) {
        if nbytes == 0 {
            return;
        }
        let cap_p = self.hd_cap_host.lock().unwrap();
        out_vec.extend_from_slice(&cap_p.as_slice()[off..off + nbytes]);
    }

    pub fn inject_taps(
        &self,
        taps_ptr: *const c_void,
        positions: &[i32],
        slots: &[i32],
        stream: *mut c_void,
    ) -> Result<()> {
        self.inject_taps_ex(taps_ptr, positions, slots, None, true, stream)
    }
}

impl DFlash2Drafter {
    pub fn draft_block_batch_with_beg(
        &self,
        eng: &GlimmerEngine,
        anchors: &[u32],
        pos0s: &[usize],
        slots: &[usize],
        ctx_lens: &[usize],
        ctx_begs: &[usize],
        block_len: usize,
    ) -> Result<Vec<DraftLattice>> {
        let batch_size = anchors.len();
        if batch_size == 0 || !(2..=DF_MAX_BLOCK).contains(&block_len) || batch_size * block_len > self.max_m {
            bail!("invalid batched draft: B={} block_len={}", batch_size, block_len);
        }
        crate::cuda::set_cuda_phase("draft");
        crate::cuda::trace_launch(
            "dflash_draft_block_batch",
            (0, 0, 0),
            (0, 0, 0),
            0,
            eng.stream.raw,
            (batch_size * block_len) as u32,
            self.max_m as u32,
            batch_size as u32,
            block_len as u32,
            0,
        );
        let _qe_owner = crate::ffi::QeOwnerGuard::draft();
        let stream = eng.stream.raw;
        let m = batch_size * block_len;
        let prof = prof_enabled();
        let prof_ops = prof_draft_ops_enabled();
        let t_d0 = std::time::Instant::now();

        // One contiguous pinned staging slab for the five draft inputs,
        // filled once per step and copied H2D from pinned memory instead
        // of five pageable `Vec` copies: the driver no longer has to stage
        // each pageable slice through its own pinned bounce buffer.
        // Layout (i32 elements):
        // `[toks(m) | pos(m) | slot(B) | ctx_len(B) | ctx_beg(B)]`.
        // Every element of `[..total_elems]` is written below, so the
        // reused slab needs no zero-fill. Alignment: the `cudaMallocHost`
        // base is page-aligned and all offsets are i32 multiples, so
        // every sub-slice is 4-byte aligned -- all the five i32 kernel
        // arguments (`graph.rs` embd / noise_qk_rope / bidir_attn) need;
        // none takes a vectorized 16-byte pointer for these arrays.
        // Graph safety: the five destinations are the unchanged,
        // `cudaMalloc`ed `*_dev` buffers, so the addresses captured by
        // `enqueue_draft_block_batch` into `draft_graphs` are stable
        // across replays, and these copies run before capture/launch,
        // as before. A single device slab is not used: it would require
        // changing `graph.rs` (untouched) to read sub-slices and a new
        // struct field (in `mod.rs`/`weights.rs`, untouched).
        let mut stage_map = draft_stage_pin().lock().unwrap();
        let key = self.tokens_dev.ptr as usize;
        let cap_bytes = 5 * self.max_m * 4;
        if stage_map.get(&key).is_none_or(|p| p.bytes < cap_bytes) {
            stage_map.insert(key, PinnedBuf::alloc(cap_bytes)?);
        }
        let pin = stage_map.get_mut(&key).expect("stage pin just inserted");
        let slot_off = 2 * m;
        let ctx_off = slot_off + batch_size;
        let beg_off = ctx_off + batch_size;
        let total_elems = beg_off + batch_size;
        let dst = pin.as_mut_slice();
        let stage: &mut [i32] = bytemuck::cast_slice_mut(&mut dst[..total_elems * 4]);
        for b in 0..batch_size {
            stage[b * block_len] = anchors[b] as i32;
            for i in 1..block_len {
                stage[b * block_len + i] = self.cfg.mask_token_id as i32;
            }
            for i in 0..block_len {
                stage[m + b * block_len + i] = (pos0s[b] + i) as i32;
            }
            stage[slot_off + b] = slots[b] as i32;
            stage[ctx_off + b] = ctx_lens[b] as i32;
            stage[beg_off + b] = ctx_begs[b] as i32;
        }
        copy_pinned_range_async(&self.tokens_dev, pin, 0, m, stream)?;
        copy_pinned_range_async(&self.pos_dev, pin, m, m, stream)?;
        copy_pinned_range_async(&self.slot_dev, pin, slot_off, batch_size, stream)?;
        copy_pinned_range_async(&self.ctx_len_dev, pin, ctx_off, batch_size, stream)?;
        copy_pinned_range_async(&self.ctx_beg_dev, pin, beg_off, batch_size, stream)?;
        drop(stage_map);
        self.init_lm_screen_if_needed(eng)?;
        let t_prep = std::time::Instant::now();

        let mut newly_captured = false;
        let mut ev_g0: Option<Event> = None;
        let mut ev_g1: Option<Event> = None;
        if prof && !prof_ops {
            let e0 = Event::new(true)?;
            e0.record(stream)?;
            ev_g0 = Some(e0);
        }
        if prof_ops {
            self.enqueue_draft_block_batch(eng, batch_size, block_len, stream)?;
        } else {
            let mut graphs = self.draft_graphs.lock().unwrap();
            let mut lru_map = draft_graph_lru_map().lock().unwrap();
            let state = lru_map
                .entry(self.tokens_dev.ptr as usize)
                .or_insert_with(DraftGraphState::new);
            let key = (batch_size, block_len);
            if let Some(g) = graphs.get(&key) {
                g.launch(stream)?;
                state.order.put(key, ());
            } else {
                let free = crate::cuda::vram_info()?.0;
                let live = graphs.len();
                let old_cap = state.cap;
                let plan = crate::engine::plan_cache_room(
                    state.cap,
                    DRAFT_GRAPH_CAP,
                    live,
                    free,
                    crate::engine::GRAPH_MIN_FREE_BYTES,
                );
                state.cap = plan.cap;
                if plan.cap != old_cap {
                    crate::engine::DRAFT_GRAPH_CACHE_METRICS.set_cap(plan.cap);
                    if plan.limited {
                        tracing::warn!(
                            "draft graph cache: cap limited {} -> {} at {} graphs, free VRAM {} MiB",
                            old_cap, plan.cap, live, free >> 20
                        );
                    } else if plan.grew {
                        tracing::info!(
                            "draft graph cache: cap recovered {} -> {} at {} graphs, free VRAM {} MiB",
                            old_cap, plan.cap, live, free >> 20
                        );
                    }
                }
                if let Some(keep) = plan.drop_to {
                    if graphs.len() > keep {
                        eng.stream.sync()?;
                        let n = graphs.len();
                        // Drain LRU-first via `pop_lru`, dropping stale
                        // entries for graphs no longer cached. Untracked
                        // graphs go last, ascending, matching the prior
                        // `tick == 0` tie-break. Survivors are re-`put`.
                        let mut order: Vec<(usize, usize)> = Vec::with_capacity(state.order.len());
                        while let Some((key, ())) = state.order.pop_lru() {
                            order.push(key);
                        }
                        order.retain(|k| graphs.contains_key(k));
                        let mut untracked: Vec<(usize, usize)> = graphs
                            .keys()
                            .copied()
                            .filter(|k| !order.contains(k))
                            .collect();
                        untracked.sort_unstable();
                        order.extend(untracked);
                        let (dropped, kept) = order.split_at(n.saturating_sub(keep));
                        for k in dropped {
                            graphs.remove(k);
                        }
                        for k in kept {
                            state.order.put(*k, ());
                        }
                        let dropped_n = n.saturating_sub(keep);
                        crate::engine::DRAFT_GRAPH_CACHE_METRICS.record_drop(dropped_n, graphs.len());
                        // `plan_cache_room` halves the cache only when free
                        // VRAM is below the floor: that VRAM-pressure drop
                        // is WARN; routine full-cache LRU eviction at the
                        // cap stays DEBUG.
                        if free < crate::engine::GRAPH_MIN_FREE_BYTES {
                            tracing::warn!("draft graph cache: dropped {} of {} graphs", dropped_n, n);
                        } else {
                            tracing::debug!("draft graph cache: dropped {} of {} graphs", dropped_n, n);
                        }
                    }
                }
                match GraphExec::capture(stream, || {
                    self.enqueue_draft_block_batch(eng, batch_size, block_len, stream)
                }) {
                    Ok(g) => {
                        g.launch(stream)?;
                        graphs.insert(key, g);
                        state.order.put(key, ());
                        crate::engine::DRAFT_GRAPH_CACHE_METRICS.record_capture(state.cap, graphs.len());
                        if !DRAFT_GRAPH_CACHE_WARMUP_LOGGED.swap(true, Ordering::Relaxed) {
                            tracing::info!(
                                "draft graph cache: warmup captured B={} block={} graphs={} cap={} free VRAM {} MiB",
                                batch_size, block_len, graphs.len(), state.cap, free >> 20
                            );
                        } else {
                            tracing::debug!(
                                "draft graph cache: captured B={} block={} graphs={} cap={} free VRAM {} MiB",
                                batch_size, block_len, graphs.len(), state.cap, free >> 20
                            );
                        }
                        newly_captured = true;
                    }
                    Err(e) => {
                        tracing::warn!("draft graph capture failed ({}), dropping cached graphs and running this step without one", e);
                        eng.stream.sync()?;
                        let cleared = graphs.len();
                        graphs.clear();
                        state.order.clear();
                        if cleared > 0 {
                            crate::engine::DRAFT_GRAPH_CACHE_METRICS.record_drop(cleared, 0);
                            tracing::info!("draft graph cache: cleared {} graphs after capture failure", cleared);
                        }
                        self.enqueue_draft_block_batch(eng, batch_size, block_len, stream)?;
                    }
                }
            }
        }
        if prof && !prof_ops {
            let e1 = Event::new(true)?;
            e1.record(stream)?;
            ev_g1 = Some(e1);
        }
        let t_launch = std::time::Instant::now();

        let out_rows = batch_size * (block_len - 1);
        let n_slots = block_len - 1;
        let ids_p = self.ids_host.lock().unwrap();
        let sc_p = self.scores_host.lock().unwrap();
        let ids_bytes = out_rows * DF_TOP_K * 4;
        let sc_bytes = out_rows * 256 * 4;
        // Split the former unconditional `eng.stream.sync()`: enqueue the
        // ids D2H, record an event, enqueue the (larger) scores D2H, then
        // wait only on the ids event. `cand_ids` assembly then runs on
        // the CPU while the scores copy is still in flight; scores are
        // read only after the scores event fires. Both pinned buffers
        // stay locked throughout, the copies remain stream-ordered, and
        // no graph capture is involved (these D2Hs run after launch), so
        // the resulting `DraftLattice` values are byte-identical to the
        // single-sync version.
        let ids_done = Event::new(false)?;
        let scores_done = Event::new(false)?;
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    ids_p.ptr as *mut c_void,
                    eng.scratch.topk_ids.ptr,
                    ids_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "dflash pinned ids D2H",
            )?;
            ids_done.record(stream)?;
            cuda_check(
                cudaMemcpyAsync(
                    sc_p.ptr as *mut c_void,
                    self.lattice_scores_dev.ptr,
                    sc_bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "dflash pinned lattice D2H",
            )?;
            scores_done.record(stream)?;
        }
        let t_d2hq = std::time::Instant::now();
        ids_done.synchronize()?;
        let ids_h: &[i32] = bytemuck::cast_slice(&ids_p.as_slice()[..ids_bytes]);
        let mut out = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut cand_ids = [[0u32; DF_TOP_K]; 15];
            for (e, cand) in cand_ids.iter_mut().enumerate().take(n_slots) {
                let row = b * n_slots + e;
                for c in 0..DF_TOP_K {
                    cand[c] = ids_h[row * DF_TOP_K + c] as u32;
                }
            }
            out.push(DraftLattice {
                block_len,
                cand_ids,
                scores: [[[-1e30f32; DF_TOP_K]; DF_TOP_K]; 15],
            });
        }
        scores_done.synchronize()?;
        let t_sync = std::time::Instant::now();
        let sc_h: &[f32] = bytemuck::cast_slice(&sc_p.as_slice()[..sc_bytes]);
        for (b, lattice) in out.iter_mut().enumerate() {
            for (e, scores) in lattice.scores.iter_mut().enumerate().take(n_slots) {
                let row = b * n_slots + e;
                let sr = &sc_h[row * 256..(row + 1) * 256];
                for p in 0..DF_TOP_K {
                    scores[p].copy_from_slice(&sr[p * DF_TOP_K..(p + 1) * DF_TOP_K]);
                }
            }
        }
        if prof && !prof_ops {
            let gpu_ms = match (&ev_g0, &ev_g1) {
                (Some(a), Some(b)) => a.elapsed_ms(b)? as f64,
                _ => 0.0,
            };
            eprintln!(
                "PROF_DRAFT B={} block={} newly_captured={} prep_ms={:.3} launch_ms={:.3} d2hq_ms={:.3} sync_ms={:.3} gpu_graph_ms={:.3} lattice_cpu_ms={:.3} total_ms={:.3}",
                batch_size, block_len, newly_captured,
                (t_prep - t_d0).as_secs_f64() * 1000.0,
                (t_launch - t_prep).as_secs_f64() * 1000.0,
                (t_d2hq - t_launch).as_secs_f64() * 1000.0,
                (t_sync - t_d2hq).as_secs_f64() * 1000.0,
                gpu_ms,
                (std::time::Instant::now() - t_sync).as_secs_f64() * 1000.0,
                (std::time::Instant::now() - t_d0).as_secs_f64() * 1000.0
            );
        }
        Ok(out)
    }

    /// CUDA-Graphed single-sequence DFlash-2 draft block forward pass + bilinear selector lattice!
    pub fn draft_block_with_beg(
        &self,
        eng: &GlimmerEngine,
        anchor_tok: u32,
        pos0: usize,
        slot: usize,
        ctx_len: usize,
        ctx_beg: usize,
        block_len: usize,
    ) -> Result<DraftLattice> {
        let mut res = self.draft_block_batch_with_beg(eng, &[anchor_tok], &[pos0], &[slot], &[ctx_len], &[ctx_beg], block_len)?;
        Ok(res.pop().unwrap())
    }

    pub fn draft_block(
        &self,
        eng: &GlimmerEngine,
        anchor_tok: u32,
        pos0: usize,
        slot: usize,
        ctx_len: usize,
        block_len: usize,
    ) -> Result<DraftLattice> {
        self.draft_block_with_beg(eng, anchor_tok, pos0, slot, ctx_len, 0, block_len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU-only exercise of the cleanup `Drop for DFlash2Drafter`
    /// delegates to. A real drafter needs GPU allocations, so this
    /// seeds both global maps under a synthetic `tokens_dev.ptr` key
    /// with a null `PinnedBuf` (its `Drop` is a no-op) and calls the
    /// helper directly: `HashMap::remove` plus the resulting
    /// `PinnedBuf::drop` is exactly the path a live
    /// `cudaMallocHost` entry takes in production. Verifies both
    /// entries for the dropped key are removed, other keys are left
    /// untouched, key `0` is a no-op, and re-cleanup is idempotent.
    #[test]
    fn cleanup_dflash_global_state_removes_stage_pin_and_lru_state() {
        const TARGET: usize = 0xDF45_0001;
        const OTHER: usize = 0xDF45_0002;
        // Start from a clean slate in case a prior run left entries.
        cleanup_dflash_global_state(TARGET);
        cleanup_dflash_global_state(OTHER);

        {
            let mut pins = draft_stage_pin().lock().unwrap();
            pins.insert(
                TARGET,
                PinnedBuf {
                    ptr: std::ptr::null_mut(),
                    bytes: 16,
                },
            );
            pins.insert(
                OTHER,
                PinnedBuf {
                    ptr: std::ptr::null_mut(),
                    bytes: 16,
                },
            );
        }
        {
            let mut lru = draft_graph_lru_map().lock().unwrap();
            let state = lru.entry(TARGET).or_insert_with(DraftGraphState::new);
            state.order.put((1, 4), ());
            lru.entry(OTHER).or_insert_with(DraftGraphState::new);
        }
        assert!(draft_stage_pin().lock().unwrap().contains_key(&TARGET));
        assert!(draft_graph_lru_map().lock().unwrap().contains_key(&TARGET));

        // The null sentinel never identifies a live entry.
        cleanup_dflash_global_state(0);
        assert!(draft_stage_pin().lock().unwrap().contains_key(&TARGET));
        assert!(draft_graph_lru_map().lock().unwrap().contains_key(&TARGET));

        cleanup_dflash_global_state(TARGET);
        assert!(!draft_stage_pin().lock().unwrap().contains_key(&TARGET));
        assert!(!draft_graph_lru_map().lock().unwrap().contains_key(&TARGET));
        // A different drafter's entries are untouched.
        assert!(draft_stage_pin().lock().unwrap().contains_key(&OTHER));
        assert!(draft_graph_lru_map().lock().unwrap().contains_key(&OTHER));

        // Re-cleanup (e.g. a second drop path) is a no-op.
        cleanup_dflash_global_state(TARGET);
        assert!(!draft_stage_pin().lock().unwrap().contains_key(&TARGET));
        assert!(!draft_graph_lru_map().lock().unwrap().contains_key(&TARGET));

        // Leave the process-global maps as found.
        cleanup_dflash_global_state(OTHER);
        assert!(!draft_stage_pin().lock().unwrap().contains_key(&OTHER));
        assert!(!draft_graph_lru_map().lock().unwrap().contains_key(&OTHER));
    }
}
