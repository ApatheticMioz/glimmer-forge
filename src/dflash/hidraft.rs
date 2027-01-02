//! HiDraft host tap staging and GPU page scoring/staging into the draft ring.

use super::{hd_top_pages, DF_RING_CAP, HD_LOCAL_TOKENS, HD_MAX_SCORE_PAGES, HD_PAGE, HD_PAGE_Q8_BYTES, HD_STAGE_CHUNK_TOKS, HD_TOK_Q8_BYTES, DFlash2Drafter};
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, CUDA_MEMCPY_DEVICE_TO_HOST,
    CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use anyhow::Result;
use std::ffi::c_void;

impl DFlash2Drafter {
    /// Copy `n_toks` starting at `start_tok` across zero-copy `(base, tail)` Q8_G32 HiDraft store into `dst`.
    fn copy_hd_range(base: &[u8], tail: &[u8], start_tok: usize, n_toks: usize, dst: &mut [u8]) {
        let b0 = start_tok * HD_TOK_Q8_BYTES;
        let len = n_toks * HD_TOK_Q8_BYTES;
        let base_len = base.len();
        if b0 + len <= base_len {
            dst[..len].copy_from_slice(&base[b0..b0 + len]);
        } else if b0 >= base_len {
            let t0 = b0 - base_len;
            dst[..len].copy_from_slice(&tail[t0..t0 + len]);
        } else {
            let from_base = base_len - b0;
            dst[..from_base].copy_from_slice(&base[b0..base_len]);
            dst[from_base..len].copy_from_slice(&tail[..len - from_base]);
        }
    }

    /// Stage `n_toks` starting at `start_tok` from `(base, tail)` into `ring_k/ring_v` at `dst_pos_base`.
    fn stage_hd_range_to_ring(
        &self,
        base: &[u8],
        tail: &[u8],
        start_tok: usize,
        n_toks: usize,
        dslot: usize,
        dst_pos_base: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let mut done = 0usize;
        while done < n_toks {
            let take = (n_toks - done).min(HD_STAGE_CHUNK_TOKS);
            let nbytes = take * HD_TOK_Q8_BYTES;
            {
                let mut st_p = self.hd_stage_host.lock().unwrap();
                Self::copy_hd_range(base, tail, start_tok + done, take, &mut st_p.as_mut_slice()[..nbytes]);
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.hd_stage_dev.ptr,
                            st_p.ptr as *const c_void,
                            nbytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "hidraft stage H2D",
                    )?;
                    crate::cuda::trace_operation("launch", "glimmer_hidraft_stage_q8_to_ring");
                    glimmer_hidraft_stage_q8_to_ring(
                        self.hd_stage_dev.ptr,
                        self.ring_k.ptr,
                        self.ring_v.ptr,
                        dslot as i32,
                        (dst_pos_base + done) as i32,
                        take as i32,
                        self.cfg.rope_freq_base,
                        stream,
                    );
                    if done + take < n_toks {
                        cuda_check(cudaStreamSynchronize(stream), "hidraft stage chunk sync")?;
                    }
                }
            }
            done += take;
        }
        Ok(())
    }

    /// Native Glimmer Forge HiDraft (arXiv:2612.14420):
    ///   1. Score all far `HD_PAGE`-token pages using target layer-27 NoPE
    ///      Q-ring against global Q4_1 KV.
    ///   2. Select the top `hd_top_pages()` far pages in ascending position
    ///      order; skip the far H2D when the top-page set is unchanged
    ///      (`far_unchanged`).
    ///   3. Stage selected far pages followed by the trailing
    ///      `HD_LOCAL_TOKENS` local tokens directly into `ring_k/ring_v`
    ///      with contiguous synthetic NeoX RoPE positions.
    ///
    /// Activation is gated on `valid_tokens >= DF_RING_CAP - 128`: below
    /// that the native draft ring already holds the full history with zero
    /// scoring or H2D overhead, so this returns `Ok(0)` and the caller
    /// falls back to the ring path. Returns `n_staged`
    /// (`<= hd_top_pages() * HD_PAGE + HD_LOCAL_TOKENS`) so the caller can
    /// lazy-append new tokens before the next rescore.
    pub fn hidraft_score_and_stage(
        &self,
        eng: &GlimmerEngine,
        swa_slot: usize,
        dslot: usize,
        page_tbl: &[i32],
        valid_tokens: usize,
        hd_base: &[u8],
        hd_tail: &[u8],
        planned_pages: &mut Vec<i32>,
        far_staged: &mut bool,
    ) -> Result<usize> {
        // Native ring holds the full history below the activation threshold.
        if valid_tokens < DF_RING_CAP - 128 {
            return Ok(0);
        }
        let stored_toks = (hd_base.len() + hd_tail.len()) / HD_TOK_Q8_BYTES;
        if stored_toks < valid_tokens {
            return Ok(0);
        }
        let local_start = valid_tokens - HD_LOCAL_TOKENS;
        let n_far = (local_start / HD_PAGE).min(HD_MAX_SCORE_PAGES);
        let n_pages = valid_tokens.div_ceil(HD_PAGE).min(HD_MAX_SCORE_PAGES);
        if n_far == 0 {
            return Ok(0);
        }

        let stream = eng.stream.raw;
        eng.scratch.page_tbl_dev.copy_from_host_async(bytemuck::cast_slice(page_tbl), stream)?;
        let kq_scale = 1.0f32 / (eng.cfg().head_dim as f32).sqrt();
        unsafe {
            crate::cuda::trace_operation("launch", "glimmer_hidraft_score_pages");
            glimmer_hidraft_score_pages(
                eng.kv.hidraft_q_ring.ptr,
                eng.kv.hidraft_q_pos.as_ptr(),
                eng.kv.global_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                swa_slot as i32,
                valid_tokens as i32,
                6, // 7th of 13 global layers (il=27)
                eng.kv.n_global_layers as i32,
                kq_scale,
                n_pages as i32,
                n_far as i32,
                self.hd_parts_m.as_mut_ptr(),
                self.hd_parts_l.as_mut_ptr(),
                self.hd_final_m.as_mut_ptr(),
                self.hd_final_l.as_mut_ptr(),
                self.hd_scores_dev.as_mut_ptr(),
                stream,
            );
        }
        let mut scores = vec![0.0f32; n_far];
        unsafe {
            cuda_check(
                cudaMemcpyAsync(
                    scores.as_mut_ptr() as *mut c_void,
                    self.hd_scores_dev.ptr,
                    n_far * 4,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                ),
                "hidraft scores D2H",
            )?;
            cuda_check(cudaStreamSynchronize(stream), "hidraft score sync")?;
        }

        let mut ranked: Vec<(i32, f32)> = scores
            .iter()
            .enumerate()
            .map(|(i, &s)| (i as i32, if s.is_finite() { s } else { 0.0 }))
            .collect();
        let take = hd_top_pages().min(ranked.len());
        ranked.select_nth_unstable_by(take.saturating_sub(1), |a, b| {
            b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
        });
        let mut new_pages: Vec<i32> = ranked[..take].iter().map(|&(p, _)| p).collect();
        new_pages.sort_unstable();

        let far_unchanged = *far_staged && *planned_pages == new_pages;
        if !far_unchanged && take * HD_PAGE + HD_LOCAL_TOKENS <= HD_STAGE_CHUNK_TOKS {
            // Single combined H2D + kernel for ALL far pages + trailing 512 local tokens (0 chunk syncs!)
            let far_toks = take * HD_PAGE;
            let tot_toks = far_toks + HD_LOCAL_TOKENS;
            let nbytes = tot_toks * HD_TOK_Q8_BYTES;
            {
                let mut st_p = self.hd_stage_host.lock().unwrap();
                let dst_slice = st_p.as_mut_slice();
                for (k, &page_id) in new_pages.iter().enumerate() {
                    let dst_off = k * HD_PAGE_Q8_BYTES;
                    Self::copy_hd_range(
                        hd_base,
                        hd_tail,
                        (page_id as usize) * HD_PAGE,
                        HD_PAGE,
                        &mut dst_slice[dst_off..dst_off + HD_PAGE_Q8_BYTES],
                    );
                }
                let local_off = far_toks * HD_TOK_Q8_BYTES;
                Self::copy_hd_range(
                    hd_base,
                    hd_tail,
                    local_start,
                    HD_LOCAL_TOKENS,
                    &mut dst_slice[local_off..local_off + HD_LOCAL_TOKENS * HD_TOK_Q8_BYTES],
                );
                unsafe {
                    cuda_check(
                        cudaMemcpyAsync(
                            self.hd_stage_dev.ptr,
                            st_p.ptr as *const c_void,
                            nbytes,
                            CUDA_MEMCPY_HOST_TO_DEVICE,
                            stream,
                        ),
                        "hidraft combined H2D",
                    )?;
                    crate::cuda::trace_operation("launch", "glimmer_hidraft_stage_q8_to_ring");
                    glimmer_hidraft_stage_q8_to_ring(
                        self.hd_stage_dev.ptr,
                        self.ring_k.ptr,
                        self.ring_v.ptr,
                        dslot as i32,
                        0,
                        tot_toks as i32,
                        self.cfg.rope_freq_base,
                        stream,
                    );
                }
            }
            *planned_pages = new_pages;
            *far_staged = true;
            return Ok(tot_toks);
        }

        if !far_unchanged {
            // Pack up to HD_STAGE_CHUNK_TOKS/HD_PAGE selected far pages per pinned H2D transfer
            let mut s_idx = 0usize;
            while s_idx < new_pages.len() {
                let batch_pages = (new_pages.len() - s_idx).min(HD_STAGE_CHUNK_TOKS / HD_PAGE);
                let batch_toks = batch_pages * HD_PAGE;
                let nbytes = batch_toks * HD_TOK_Q8_BYTES;
                {
                    let mut st_p = self.hd_stage_host.lock().unwrap();
                    let dst_slice = st_p.as_mut_slice();
                    for k in 0..batch_pages {
                        let page_id = new_pages[s_idx + k] as usize;
                        let dst_off = k * HD_PAGE_Q8_BYTES;
                        Self::copy_hd_range(
                            hd_base,
                            hd_tail,
                            page_id * HD_PAGE,
                            HD_PAGE,
                            &mut dst_slice[dst_off..dst_off + HD_PAGE_Q8_BYTES],
                        );
                    }
                    unsafe {
                        cuda_check(
                            cudaMemcpyAsync(
                                self.hd_stage_dev.ptr,
                                st_p.ptr as *const c_void,
                                nbytes,
                                CUDA_MEMCPY_HOST_TO_DEVICE,
                                stream,
                            ),
                            "hidraft batch far H2D",
                        )?;
                        crate::cuda::trace_operation("launch", "glimmer_hidraft_stage_q8_to_ring");
                        glimmer_hidraft_stage_q8_to_ring(
                            self.hd_stage_dev.ptr,
                            self.ring_k.ptr,
                            self.ring_v.ptr,
                            dslot as i32,
                            (s_idx * HD_PAGE) as i32,
                            batch_toks as i32,
                            self.cfg.rope_freq_base,
                            stream,
                        );
                        cuda_check(cudaStreamSynchronize(stream), "hidraft batch far sync")?;
                    }
                }
                s_idx += batch_pages;
            }
            *planned_pages = new_pages;
            *far_staged = true;
        }

        // Far pages are skipped above when `far_unchanged`; the trailing
        // local window must still be restaged because `local_start`
        // advances with `valid_tokens` on every call reaching here.
        // Stage trailing local tokens at synthetic positions [take*HD_PAGE .. take*HD_PAGE + HD_LOCAL_TOKENS).
        self.stage_hd_range_to_ring(hd_base, hd_tail, local_start, HD_LOCAL_TOKENS, dslot, take * HD_PAGE, stream)?;
        Ok(take * HD_PAGE + HD_LOCAL_TOKENS)
    }
}
