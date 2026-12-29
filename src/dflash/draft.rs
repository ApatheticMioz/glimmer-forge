//! Draft-block execution: tap injection, weight-matrix launch dispatch, and
//! the public `draft_block*` entry points. Graph enqueue lives in `graph`.

use super::{
    DFLASH_N_EMBD, DF_TOP_K, DF_MAX_BLOCK, HD_TOK_Q8_BYTES, DraftLattice, DraftStdQ4kScratch,
    DraftWeightMat, DFlash2Drafter,
};
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, DevBuf, Event, GraphExec,
    CUDA_MEMCPY_DEVICE_TO_HOST,
};
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::weights::{Q4TcMatrix, Q4TcQeMatrix, WeightMat};
use anyhow::{bail, Result};
use lru::LruCache;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use super::graph::{prof_draft_ops_enabled, prof_enabled};

const DRAFT_GRAPH_CAP: usize = 32;

/// Order-only sidecar for `draft_graphs`: LRU (front) -> MRU (back), `()`
/// values. Capacity is deliberately `usize::MAX`: `put` must never evict
/// tracking while `draft_graphs` still holds the graph. Eviction is
/// explicit (halve to `DRAFT_GRAPH_CAP / 2` when full), so the two maps
/// never diverge.
type DraftGraphLru = LruCache<(usize, usize), ()>;

fn draft_graph_lru_map() -> &'static Mutex<HashMap<usize, DraftGraphLru>> {
    static MAP: OnceLock<Mutex<HashMap<usize, DraftGraphLru>>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

impl DFlash2Drafter {
    pub(super) fn launch_q4tc(&self, mat: &Q4TcMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        unsafe {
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
            glimmer_q4tcqe_matmul(
                mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_ptr(),
                y_ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream,
            );
        }
    }

    #[inline]
    pub(super) fn std_scratch(&self) -> &DraftStdQ4kScratch {
        self.std_scratch
            .as_ref()
            .expect("StdQ4K DFlash scratch must be allocated when at least one matrix is StdQ4K")
    }

    #[inline]
    pub(super) fn quant_std_iq_half(&self, x: *const c_void, cols: usize, m: usize, m_pad: usize, stream: *mut c_void) {
        let s = self.std_scratch();
        unsafe {
            glimmer_iq_quant_half(
                x,
                s.iq_xq.ptr,
                s.iq_sx32.as_mut_ptr(),
                s.iq_xsum16.ptr,
                m as i32,
                cols as i32,
                m_pad as i32,
                stream,
            );
        }
    }

    #[inline]
    pub(super) fn quant_std_iq_rmsnorm(
        &self,
        x: *const c_void,
        weight: *const f32,
        cols: usize,
        m: usize,
        m_pad: usize,
        eps: f32,
        stream: *mut c_void,
    ) {
        let s = self.std_scratch();
        unsafe {
            glimmer_iq_rmsnorm_only(
                x,
                weight,
                s.iq_xq.ptr,
                s.iq_sx32.as_mut_ptr(),
                s.iq_xsum16.ptr,
                m as i32,
                cols as i32,
                m_pad as i32,
                eps,
                stream,
            );
        }
    }

    #[inline]
    pub(super) fn swiglu_std_iq(&self, gu: *const c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        let s = self.std_scratch();
        unsafe {
            glimmer_iq_swiglu(
                gu,
                s.iq_xq.ptr,
                s.iq_sx32.as_mut_ptr(),
                s.iq_xsum16.ptr,
                m as i32,
                m_pad as i32,
                stream,
            );
        }
    }

    /// Conv-side0 for the matrix that consumes its output. Uniform matrices
    /// take the fused Q4TC_QE path (`glimmer_dflash_conv_side0_to_qe`) or
    /// the legacy Q8G256 path (`glimmer_dflash_conv_side0_to_q8`); `StdQ4K`
    /// matrices take the single fused IQ8 path
    /// (`glimmer_dflash_conv_side0_to_iq8`: conv + f16 rounding + IQ8 quant in
    /// one launch, no intermediate f16 buffer and no memset).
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
                        glimmer_dflash_conv_side0_to_qe_h(
                            h_in, self.dyn_buf.ptr, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    } else {
                        glimmer_dflash_conv_side0_to_qe(
                            h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                            self.act_xq.ptr, self.act_ratios.ptr, self.act_scales.as_mut_ptr(),
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    }
                }
                DraftWeightMat::Uniform(WeightMat::Legacy(_)) => {
                    debug_assert!(!dyn_is_f16, "legacy conv_side0_to_q8 requires f32 dyn buffer");
                    glimmer_dflash_conv_side0_to_q8(
                        h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                        self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                        m as i32, m_pad as i32, block_len as i32, stream,
                    );
                }
                DraftWeightMat::StdQ4K(_) => {
                    let s = self.std_scratch();
                    if dyn_is_f16 {
                        // `ConvProjWeights::Qe` writes half dyn (see graph.rs);
                        // the float iq8 entry would bit-cast half pairs as f32.
                        glimmer_dflash_conv_side0_to_iq8_h(
                            h_in, self.dyn_buf.ptr, conv_base.ptr as *const f32,
                            s.iq_xq.ptr, s.iq_sx32.as_mut_ptr(), s.iq_xsum16.ptr,
                            m as i32, m_pad as i32, block_len as i32, stream,
                        );
                    } else {
                        glimmer_dflash_conv_side0_to_iq8(
                            h_in, self.dyn_buf.ptr as *const f32, conv_base.ptr as *const f32,
                            s.iq_xq.ptr, s.iq_sx32.as_mut_ptr(), s.iq_xsum16.ptr,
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
            DraftWeightMat::StdQ4K(mix) => {
                let s = self.std_scratch();
                unsafe {
                    glimmer_iq_matmul(
                        mix.data.ptr,
                        mix.rows as i32,
                        mix.cols as i32,
                        mix.kind as i32,
                        s.iq_xq.ptr,
                        s.iq_sx32.as_ptr(),
                        s.iq_xsum16.ptr,
                        y_ptr,
                        mix.rows as i32,
                        m as i32,
                        m_pad as i32,
                        stream,
                    );
                }
            }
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
        if defer_capture && total > self.max_m {
            bail!("deferred hidraft capture length {} exceeds max_m {}", total, self.max_m);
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
                        glimmer_quant_half_to_qe(
                            src, self.act_xq.ptr, self.act_ratios.ptr,
                            self.act_scales.as_mut_ptr(),
                            chunk as i32, 33280, m_pad as i32, stream,
                        );
                        self.launch_q4tc_qe(q, self.hidden.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::Uniform(WeightMat::Legacy(tc)) => {
                        glimmer_quant_half_to_q8(
                            src, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                            self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                            chunk as i32, 33280, 5, 26, m_pad as i32, stream,
                        );
                        self.launch_q4tc(tc, self.hidden.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::StdQ4K(_) => {
                        self.quant_std_iq_half(src, 33280, chunk, m_pad, stream);
                        self.launch_draft_mat(&self.fc, self.hidden.ptr, chunk, m_pad, stream);
                    }
                }
                match &self.kv_ctx_all5 {
                    DraftWeightMat::Uniform(WeightMat::Qe(q)) => {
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
                        glimmer_rmsnorm_to_q8(
                            self.hidden.ptr, self.enc_output_norm.as_ptr(),
                            self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                            self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                            chunk as i32, m_pad as i32, self.cfg.rms_eps, stream,
                        );
                        // ONE GEMM for ALL 5 draft layers!
                        self.launch_q4tc(tc, self.qkv_buf.ptr, chunk, m_pad, stream);
                    }
                    DraftWeightMat::StdQ4K(_) => {
                        self.quant_std_iq_rmsnorm(
                            self.hidden.ptr, self.enc_output_norm.as_ptr(),
                            DFLASH_N_EMBD, chunk, m_pad, self.cfg.rms_eps, stream,
                        );
                        // ONE GEMM for ALL 5 draft layers!
                        self.launch_draft_mat(&self.kv_ctx_all5, self.qkv_buf.ptr, chunk, m_pad, stream);
                    }
                }
                if write_ring {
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
        let stream = eng.stream.raw;
        let m = batch_size * block_len;
        let prof = prof_enabled();
        let prof_ops = prof_draft_ops_enabled();
        let t_d0 = std::time::Instant::now();

        let mut toks = vec![self.cfg.mask_token_id as i32; m];
        let mut pos_vec = vec![0i32; m];
        let mut slot_vec = Vec::with_capacity(batch_size);
        let mut ctx_vec = Vec::with_capacity(batch_size);
        let mut beg_vec = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            toks[b * block_len] = anchors[b] as i32;
            for i in 0..block_len {
                pos_vec[b * block_len + i] = (pos0s[b] + i) as i32;
            }
            slot_vec.push(slots[b] as i32);
            ctx_vec.push(ctx_lens[b] as i32);
            beg_vec.push(ctx_begs[b] as i32);
        }

        self.tokens_dev.copy_from_host_async(bytemuck::cast_slice(&toks), stream)?;
        self.pos_dev.copy_from_host_async(bytemuck::cast_slice(&pos_vec), stream)?;
        self.slot_dev.copy_from_host_async(bytemuck::cast_slice(&slot_vec), stream)?;
        self.ctx_len_dev.copy_from_host_async(bytemuck::cast_slice(&ctx_vec), stream)?;
        self.ctx_beg_dev.copy_from_host_async(bytemuck::cast_slice(&beg_vec), stream)?;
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
            let lru = lru_map
                .entry(self.tokens_dev.ptr as usize)
                .or_insert_with(LruCache::unbounded);
            let key = (batch_size, block_len);
            if let Some(g) = graphs.get(&key) {
                g.launch(stream)?;
                lru.put(key, ());
            } else {
                if graphs.len() >= DRAFT_GRAPH_CAP {
                    eng.stream.sync()?;
                    let n = graphs.len();
                    let keep = DRAFT_GRAPH_CAP / 2;
                    // Drain LRU-first via `pop_lru`, dropping stale
                    // entries for graphs no longer cached. Untracked
                    // graphs go last, ascending, matching the prior
                    // `tick == 0` tie-break. Survivors are re-`put`.
                    let mut order: Vec<(usize, usize)> = Vec::with_capacity(lru.len());
                    while let Some((key, ())) = lru.pop_lru() {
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
                        lru.put(*k, ());
                    }
                    tracing::info!("draft graph cache: dropped {} of {} graphs", n.saturating_sub(keep), n);
                }
                match GraphExec::capture(stream, || {
                    self.enqueue_draft_block_batch(eng, batch_size, block_len, stream)
                }) {
                    Ok(g) => {
                        g.launch(stream)?;
                        graphs.insert(key, g);
                        lru.put(key, ());
                        newly_captured = true;
                    }
                    Err(e) => {
                        tracing::warn!("draft graph capture failed ({}), dropping cached graphs and running this step without one", e);
                        eng.stream.sync()?;
                        graphs.clear();
                        lru.clear();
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
        }
        let t_d2hq = std::time::Instant::now();
        eng.stream.sync()?;
        let t_sync = std::time::Instant::now();
        let ids_h: &[i32] = bytemuck::cast_slice(&ids_p.as_slice()[..ids_bytes]);
        let sc_h: &[f32] = bytemuck::cast_slice(&sc_p.as_slice()[..sc_bytes]);
        let mut out = Vec::with_capacity(batch_size);
        for b in 0..batch_size {
            let mut cand_ids = [[0u32; DF_TOP_K]; 15];
            let mut scores = [[[-1e30f32; DF_TOP_K]; DF_TOP_K]; 15];
            for e in 0..n_slots {
                let row = b * n_slots + e;
                for c in 0..DF_TOP_K {
                    cand_ids[e][c] = ids_h[row * DF_TOP_K + c] as u32;
                }
                let sr = &sc_h[row * 256..(row + 1) * 256];
                for p in 0..DF_TOP_K {
                    scores[e][p].copy_from_slice(&sr[p * DF_TOP_K..(p + 1) * DF_TOP_K]);
                }
            }
            out.push(DraftLattice { block_len, cand_ids, scores });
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
