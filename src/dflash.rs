use crate::config::DraftConfig;
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, vram_info, DevBuf, GraphExec, PinnedBuf,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::engine::{GlimmerEngine, ModelBackend};
use crate::ffi::*;
use crate::gguf::GgufFile;
use crate::weights::{pack_q4k_stacked_to_tc, Q4TcMatrix};
use anyhow::{bail, Result};
use half::f16;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Mutex;

pub const DF_RING_CAP: usize = 2592;
pub const DF_TOP_K: usize = 16;
pub const DF_RANK: usize = 256;
pub const DF_MAX_BLOCK: usize = 16;

// Native Glimmer Forge HiDraft (arXiv:2612.14420) constants — zero WDDM Shared GPU bloat!
pub const HD_PAGE: usize = 64;
pub const HD_TOP_PAGES: usize = 23;
pub const HD_LOCAL_TOKENS: usize = 512;
pub const HD_TOK_Q8_BYTES: usize = 5 * 2 * 8 * 136; // 10,880 B/tok (Q8_G32 pre-RoPE K+V all 5 layers)
pub const HD_PAGE_Q8_BYTES: usize = HD_PAGE * HD_TOK_Q8_BYTES; // 696,320 B = 680 KiB / 64-tok page
pub const HD_STAGE_CHUNK_TOKS: usize = 2048; // All 23 far pages (1472) + 512 local = 1984 tokens in 1 transfer!
pub const HD_MAX_SCORE_PAGES: usize = 32768; // Supports up to 2,097,152 tokens (2M)!

pub struct DraftLayerWeights {
    pub attn_norm: DevBuf,      // [6656] f32
    pub attn_conv_base: DevBuf, // [6656, 2, 2] f32
    pub attn_conv_proj: DevBuf, // [1664, 6656] fp16 (pre-converted from bf16 for 71 TFLOPS TC!)
    pub qkv: Q4TcMatrix,        // [6144, 6656] = Q(4096) | K(1024) | V(1024)
    pub q_norm: DevBuf,         // [128] f32
    pub k_norm: DevBuf,         // [128] f32
    pub wo: Q4TcMatrix,         // [6656, 4096]
    pub ffn_norm: DevBuf,       // [6656] f32
    pub ffn_conv_base: DevBuf,  // [6656, 2, 2] f32
    pub ffn_conv_proj: DevBuf,  // [1664, 6656] fp16
    pub ffn_gu: Q4TcMatrix,     // [39936, 6656]
    pub ffn_down: Q4TcMatrix,   // [6656, 19968]
}

#[derive(Clone)]
pub struct DraftLattice {
    pub block_len: usize,
    pub cand_ids: [[u32; DF_TOP_K]; 15],
    pub scores: [[[f32; DF_TOP_K]; DF_TOP_K]; 15],
}

pub struct DFlash2Drafter {
    pub cfg: DraftConfig,
    pub fc: Q4TcMatrix,             // [6656, 33280]
    pub enc_output_norm: DevBuf,    // [6656] f32
    pub kv_ctx_all5: Q4TcMatrix,    // FUSED [10240, 6656] = all 5 layers' (K|V) in ONE GEMM!
    pub k_norms_all5: DevBuf,       // [5, 128] f32
    pub layers: Vec<DraftLayerWeights>,
    pub output_norm: DevBuf,        // [6656] f32
    pub selector_hidden: DevBuf,    // [256, 6656] fp16
    pub selector_prev_dev: DevBuf, // [202048, 256] bf16 on GPU (0.03 ms GPU lattice)
    pub selector_next_dev: DevBuf, // [202048, 256] bf16 on GPU
    pub max_slots: usize,
    pub ring_k: DevBuf,
    pub ring_v: DevBuf,
    pub max_m: usize,
    pub tokens_dev: DevBuf,
    pub pos_dev: DevBuf,
    pub slot_dev: DevBuf,
    pub ctx_len_dev: DevBuf,
    pub ctx_beg_dev: DevBuf,
    pub path_dev: DevBuf,
    pub hidden: DevBuf,
    pub norm_buf: DevBuf,
    pub dyn_buf: DevBuf,
    pub qkv_buf: DevBuf,            // sized for max(6144, 10240) * max_m * 2!
    pub attn_part_o: DevBuf,        // [max_m * 10, 32, 128] f32 (for TC split-K bidir attn!)
    pub attn_part_l: DevBuf,        // [max_m * 10, 32] f32
    pub attn_out: DevBuf,
    pub proj_out: DevBuf,
    pub ffn_gu: DevBuf,
    pub gate_buf: DevBuf,
    pub lattice_scores_dev: DevBuf, // [max_m, 256] f32 (GPU bilinear lattice output!)
    pub ids_host: Mutex<PinnedBuf>, // tiny pinned D2H staging (<= 64 KB -> 0 MB WDDM impact!)
    pub scores_host: Mutex<PinnedBuf>,
    // Native Glimmer Forge HiDraft tiny staging + GPU page scorer scratch (<= 3.3 MiB pinned -> 0 WDDM bloat!)
    pub hd_cap_dev: DevBuf,
    pub hd_cap_host: Mutex<PinnedBuf>,
    pub hd_stage_dev: DevBuf,
    pub hd_stage_host: Mutex<PinnedBuf>,
    pub hd_parts_m: DevBuf,
    pub hd_parts_l: DevBuf,
    pub hd_final_m: DevBuf,
    pub hd_final_l: DevBuf,
    pub hd_scores_dev: DevBuf,
    pub act_xq: DevBuf,
    pub act_ratios: DevBuf,
    pub act_scales: DevBuf,
    pub act_sums: DevBuf,
    pub draft_graphs: Mutex<HashMap<(usize, usize), GraphExec>>, // (batch_size, block_len)
}

#[inline(always)]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn bf16_bytes_to_f16_devbuf(bytes: &[u8]) -> Result<DevBuf> {
    let src: &[u16] = bytemuck::cast_slice(bytes);
    let dst: Vec<u16> = src.iter().map(|&b| f16::from_f32(bf16_to_f32(b)).to_bits()).collect();
    DevBuf::from_slice(&dst)
}

impl DFlash2Drafter {
    pub fn load(path: &Path, max_slots: usize) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let g = GgufFile::open(path, true)?;
        crate::iq::validate_dflash_uniform_q4k_compat(&g)?;
        let cfg = DraftConfig::from_gguf(&g)?;

        let (_, fc_bytes) = g.tensor_q4k_uniform_bytes("fc.weight")?;
        let fc = pack_q4k_stacked_to_tc(&[(&fc_bytes, cfg.n_embd)], cfg.target_layers.len() * cfg.n_embd)?;
        drop(fc_bytes);
        let enc_output_norm = DevBuf::from_slice(&g.tensor_f32("enc.output_norm.weight")?)?;
        let output_norm = DevBuf::from_slice(&g.tensor_f32("output_norm.weight")?)?;

        let (_, sh_bytes) = g.tensor_bytes("selector_hidden.weight")?;
        let selector_hidden = bf16_bytes_to_f16_devbuf(&sh_bytes)?;
        drop(sh_bytes);

        let (_, sp_bytes) = g.tensor_bytes("selector_predecessor.weight")?;
        let (_, sn_bytes) = g.tensor_bytes("selector_successor.weight")?;
        let sp_vec: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&sp_bytes).to_vec();
        let sn_vec: Vec<u16> = bytemuck::cast_slice::<u8, u16>(&sn_bytes).to_vec();
        drop((sp_bytes, sn_bytes));

        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut kv_all5_owned: Vec<(Vec<u8>, usize)> = Vec::with_capacity(cfg.n_layer * 2);
        let mut k_norms_flat: Vec<f32> = Vec::with_capacity(cfg.n_layer * 128);

        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            let (_, wq) = g.tensor_q4k_uniform_bytes(&format!("{}.attn_q.weight", p))?;
            let (_, wk) = g.tensor_q4k_uniform_bytes(&format!("{}.attn_k.weight", p))?;
            let (_, wv) = g.tensor_q4k_uniform_bytes(&format!("{}.attn_v.weight", p))?;
            let qkv = pack_q4k_stacked_to_tc(&[(&wq, q_dim), (&wk, kv_dim), (&wv, kv_dim)], cfg.n_embd)?;
            drop(wq);
            kv_all5_owned.push((wk, kv_dim));
            kv_all5_owned.push((wv, kv_dim));

            let (_, wo_b) = g.tensor_q4k_uniform_bytes(&format!("{}.attn_output.weight", p))?;
            let wo = pack_q4k_stacked_to_tc(&[(&wo_b, cfg.n_embd)], q_dim)?;
            drop(wo_b);

            let (_, fg) = g.tensor_q4k_uniform_bytes(&format!("{}.ffn_gate.weight", p))?;
            let (_, fu) = g.tensor_q4k_uniform_bytes(&format!("{}.ffn_up.weight", p))?;
            let ffn_gu = pack_q4k_stacked_to_tc(&[(&fg, cfg.n_ff), (&fu, cfg.n_ff)], cfg.n_embd)?;
            drop((fg, fu));

            let (_, fd) = g.tensor_q4k_uniform_bytes(&format!("{}.ffn_down.weight", p))?;
            let ffn_down = pack_q4k_stacked_to_tc(&[(&fd, cfg.n_embd)], cfg.n_ff)?;
            drop(fd);

            let (_, acp) = g.tensor_bytes(&format!("{}.attn_conv_proj.weight", p))?;
            let (_, fcp) = g.tensor_bytes(&format!("{}.ffn_conv_proj.weight", p))?;
            let kn_vec = g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?;
            k_norms_flat.extend_from_slice(&kn_vec);

            layers.push(DraftLayerWeights {
                attn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_norm.weight", p))?)?,
                attn_conv_base: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_conv_base", p))?)?,
                attn_conv_proj: bf16_bytes_to_f16_devbuf(&acp)?,
                qkv,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&kn_vec)?,
                wo,
                ffn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_norm.weight", p))?)?,
                ffn_conv_base: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_conv_base", p))?)?,
                ffn_conv_proj: bf16_bytes_to_f16_devbuf(&fcp)?,
                ffn_gu,
                ffn_down,
            });
        }
        let kv_all5_parts: Vec<(&[u8], usize)> = kv_all5_owned.iter().map(|(v, r)| (v.as_slice(), *r)).collect();
        let kv_ctx_all5 = pack_q4k_stacked_to_tc(&kv_all5_parts, cfg.n_embd)?;
        drop(kv_all5_owned);
        let k_norms_all5 = DevBuf::from_slice(&k_norms_flat)?;
        drop(g);

        let ring_elems = max_slots * cfg.n_layer * DF_RING_CAP * kv_dim;
        let ring_k = DevBuf::alloc(ring_elems * 2)?;
        let ring_v = DevBuf::alloc(ring_elems * 2)?;

        let max_m = 64usize;
        let max_m_pad = 64usize;
        let max_nt = max_m_pad / 8;

        // Place selector_prev/next strictly on GPU (207 MiB -> 0.03 ms GPU lattice; zero CPU fallback)
        let selector_prev_dev = DevBuf::from_slice(&sp_vec)?;
        let selector_next_dev = DevBuf::from_slice(&sn_vec)?;

        let drafter = Self {
            cfg,
            fc,
            enc_output_norm,
            kv_ctx_all5,
            k_norms_all5,
            layers,
            output_norm,
            selector_hidden,
            selector_prev_dev,
            selector_next_dev,
            max_slots,
            ring_k,
            ring_v,
            max_m,
            tokens_dev: DevBuf::alloc(max_m * 4)?,
            pos_dev: DevBuf::alloc(max_m * 4)?,
            slot_dev: DevBuf::alloc(max_m * 4)?,
            ctx_len_dev: DevBuf::alloc(max_m * 4)?,
            ctx_beg_dev: DevBuf::alloc(max_m * 4)?,
            path_dev: DevBuf::alloc(max_m * 4)?,
            hidden: DevBuf::alloc(max_m * 6656 * 2)?,
            norm_buf: DevBuf::alloc(max_m * 6656 * 2)?,
            dyn_buf: DevBuf::alloc(max_m * 1664 * 4)?,
            qkv_buf: DevBuf::alloc(max_m * 10240 * 2)?,
            attn_part_o: DevBuf::alloc(max_m * 10 * 32 * 128 * 4)?,
            attn_part_l: DevBuf::alloc(max_m * 10 * 32 * 4)?,
            attn_out: DevBuf::alloc(max_m * 4096 * 2)?,
            proj_out: DevBuf::alloc(max_m * 6656 * 2)?,
            ffn_gu: DevBuf::alloc(max_m * 39936 * 2)?,
            gate_buf: DevBuf::alloc(max_m * 256 * 4)?,
            lattice_scores_dev: DevBuf::alloc(max_m * 256 * 4)?,
            ids_host: Mutex::new(PinnedBuf::alloc(max_m * DF_TOP_K * 4)?),
            scores_host: Mutex::new(PinnedBuf::alloc(max_m * 256 * 4)?),
            hd_cap_dev: DevBuf::alloc(max_m * HD_TOK_Q8_BYTES)?,
            hd_cap_host: Mutex::new(PinnedBuf::alloc(max_m * HD_TOK_Q8_BYTES)?),
            hd_stage_dev: DevBuf::alloc(HD_STAGE_CHUNK_TOKS * HD_TOK_Q8_BYTES)?,
            hd_stage_host: Mutex::new(PinnedBuf::alloc(HD_STAGE_CHUNK_TOKS * HD_TOK_Q8_BYTES)?),
            hd_parts_m: DevBuf::alloc(HD_MAX_SCORE_PAGES * 256 * 4)?,
            hd_parts_l: DevBuf::alloc(HD_MAX_SCORE_PAGES * 256 * 4)?,
            hd_final_m: DevBuf::alloc(256 * 4)?,
            hd_final_l: DevBuf::alloc(256 * 4)?,
            hd_scores_dev: DevBuf::alloc(HD_MAX_SCORE_PAGES * 4)?,
            act_xq: DevBuf::alloc(130 * max_nt * 256 * 8)?,
            act_ratios: DevBuf::alloc(130 * max_m_pad * 4)?,
            act_scales: DevBuf::alloc(5 * max_m_pad * 4)?,
            act_sums: DevBuf::alloc(5 * max_nt * 64 * 8)?,
            draft_graphs: Mutex::new(HashMap::new()),
        };

        let (free, total) = vram_info()?;
        const MIN_FREE_AFTER_DRAFTER: usize = 768 * 1024 * 1024;
        if free < MIN_FREE_AFTER_DRAFTER {
            bail!(
                "insufficient VRAM headroom after DFlash2Drafter load: only {:.2}/{:.2} GiB free (< 0.75 GiB dedicated VRAM guard to prevent WDDM shared-VRAM spillover); reduce --max-slots/--max-ctx or disable drafting",
                free as f64 / (1024.0 * 1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        tracing::info!(
            "Loaded DFlash2Drafter (5L, {} ring slots, fused 5L ctx KV, FP16 TC conv) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB, >= 0.75 GiB WDDM guard OK)",
            max_slots,
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );
        Ok(drafter)
    }

    #[inline]
    fn launch_q4tc(&self, mat: &Q4TcMatrix, y_ptr: *mut c_void, m: usize, m_pad: usize, stream: *mut c_void) {
        unsafe {
            glimmer_q4tc_matmul(
                mat.w.ptr, mat.s.ptr, mat.z.ptr,
                self.act_xq.ptr, self.act_ratios.as_ptr(), self.act_scales.as_ptr(), self.act_sums.ptr,
                y_ptr, m as i32, mat.rows as i32, mat.cols as i32,
                mat.slabs as i32, mat.groups_per_slab as i32, m_pad as i32, stream,
            );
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
                glimmer_quant_half_to_q8(
                    src, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                    self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                    chunk as i32, 33280, 5, 26, m_pad as i32, stream,
                );
                self.launch_q4tc(&self.fc, self.hidden.ptr, chunk, m_pad, stream);
                glimmer_rmsnorm_to_q8(
                    self.hidden.ptr, self.enc_output_norm.as_ptr(),
                    self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                    self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                    chunk as i32, m_pad as i32, self.cfg.rms_eps, stream,
                );
                // ONE GEMM for ALL 5 draft layers!
                self.launch_q4tc(&self.kv_ctx_all5, self.qkv_buf.ptr, chunk, m_pad, stream);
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
    /// Caller MUST call `read_hd_cap_host(pending_bytes, &mut out_vec)` after `stream` is next synced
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

    pub fn read_hd_cap_host(&self, nbytes: usize, out_vec: &mut Vec<u8>) {
        if nbytes == 0 {
            return;
        }
        let cap_p = self.hd_cap_host.lock().unwrap();
        out_vec.extend_from_slice(&cap_p.as_slice()[..nbytes]);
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
    ///   1. Score all far 64-token pages using target layer-27 NoPE Q-ring against global Q4_1 KV (<0.2 ms!).
    ///   2. Select top-23 far pages in ascending position order; skip H2D if top-23 set is unchanged!
    ///   3. Stage changed far pages (0..n_sel*64-1) + trailing 512 local tokens (n_sel*64..n_sel*64+511)
    ///      directly into `ring_k/ring_v` with contiguous synthetic NeoX RoPE positions!
    ///
    /// Returns `n_staged` (`<= 1,984`) so caller can lazy-append up to 48 new tokens before next rescore!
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
        if valid_tokens < HD_LOCAL_TOKENS + HD_PAGE {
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
        let take = HD_TOP_PAGES.min(ranked.len());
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

        // Stage trailing 512 local tokens at synthetic positions [take*64 .. take*64 + 512)
        self.stage_hd_range_to_ring(hd_base, hd_tail, local_start, HD_LOCAL_TOKENS, dslot, take * HD_PAGE, stream)?;
        Ok(take * HD_PAGE + HD_LOCAL_TOKENS)
    }

    fn enqueue_draft_block_batch(
        &self,
        eng: &GlimmerEngine,
        batch_size: usize,
        block_len: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let m = batch_size * block_len;
        let m_pad = m.div_ceil(8) * 8;
        let kq_scale = 1.0f32 / (self.cfg.head_dim as f32).sqrt();

        unsafe {
            match &eng.backend {
                ModelBackend::Q4Tc(w) => {
                    glimmer_dflash_embd_raw(
                        w.tok_embd.qs.ptr,
                        w.tok_embd.sm.ptr,
                        self.tokens_dev.as_ptr(),
                        self.hidden.ptr,
                        m as i32,
                        stream,
                    );
                }
                ModelBackend::MixedIq(w) => {
                    glimmer_dflash_embd_bf16_raw(
                        w.tok_embd_bf16.dev_ptr,
                        self.tokens_dev.as_ptr(),
                        self.hidden.ptr,
                        m as i32,
                        stream,
                    );
                }
            }

            for il in 0..self.cfg.n_layer {
                let layer = &self.layers[il];

                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.attn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                glimmer_dflash_f16_gemm(
                    layer.attn_conv_proj.ptr, self.norm_buf.ptr, self.dyn_buf.as_mut_ptr(),
                    m as i32, 1664, 6656, stream,
                );
                glimmer_dflash_conv_side0_to_q8(
                    self.norm_buf.ptr, self.dyn_buf.as_ptr(), layer.attn_conv_base.as_ptr(),
                    self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                    m as i32, m_pad as i32, block_len as i32, stream,
                );
                self.launch_q4tc(&layer.qkv, self.qkv_buf.ptr, m, m_pad, stream);

                glimmer_dflash_noise_qk_rope(
                    self.qkv_buf.ptr, layer.q_norm.as_ptr(), layer.k_norm.as_ptr(),
                    self.pos_dev.as_ptr(), m as i32, self.cfg.rope_freq_base, self.cfg.rms_eps, stream,
                );

                glimmer_dflash_bidir_attn(
                    self.qkv_buf.ptr, self.ring_k.ptr, self.ring_v.ptr,
                    self.slot_dev.as_ptr(), self.ctx_len_dev.as_ptr(), self.ctx_beg_dev.as_ptr(),
                    self.attn_part_o.as_mut_ptr(), self.attn_part_l.as_mut_ptr(),
                    self.attn_out.ptr, m as i32, block_len as i32, il as i32, kq_scale, stream,
                );

                glimmer_quant_half_to_q8(
                    self.attn_out.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                    self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                    m as i32, 4096, 1, 16, m_pad as i32, stream,
                );
                self.launch_q4tc(&layer.wo, self.proj_out.ptr, m, m_pad, stream);

                glimmer_dflash_conv_side1_add(
                    self.proj_out.ptr, self.dyn_buf.as_ptr(), layer.attn_conv_base.as_ptr(),
                    self.hidden.ptr, m as i32, block_len as i32, stream,
                );

                glimmer_dflash_rmsnorm_f16(
                    self.hidden.ptr, layer.ffn_norm.as_ptr(), self.norm_buf.ptr,
                    m as i32, self.cfg.rms_eps, stream,
                );
                glimmer_dflash_f16_gemm(
                    layer.ffn_conv_proj.ptr, self.norm_buf.ptr, self.dyn_buf.as_mut_ptr(),
                    m as i32, 1664, 6656, stream,
                );
                glimmer_dflash_conv_side0_to_q8(
                    self.norm_buf.ptr, self.dyn_buf.as_ptr(), layer.ffn_conv_base.as_ptr(),
                    self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                    m as i32, m_pad as i32, block_len as i32, stream,
                );
                self.launch_q4tc(&layer.ffn_gu, self.ffn_gu.ptr, m, m_pad, stream);

                glimmer_swiglu_to_q8(
                    self.ffn_gu.ptr, self.act_xq.ptr, self.act_ratios.as_mut_ptr(),
                    self.act_scales.as_mut_ptr(), self.act_sums.ptr, m as i32, m_pad as i32, stream,
                );
                self.launch_q4tc(&layer.ffn_down, self.proj_out.ptr, m, m_pad, stream);

                glimmer_dflash_conv_side1_add(
                    self.proj_out.ptr, self.dyn_buf.as_ptr(), layer.ffn_conv_base.as_ptr(),
                    self.hidden.ptr, m as i32, block_len as i32, stream,
                );
            }

            // Skip ALL B anchor rows (for BOTH B==1 and B>1!) -> saves 12.5-25% of selector + lm_head + topk!
            let out_rows = batch_size * (block_len - 1);
            let out_pad = out_rows.div_ceil(8) * 8;

            glimmer_dflash_rmsnorm_non_anchor_f16(
                self.hidden.ptr, self.output_norm.as_ptr(), self.norm_buf.ptr,
                batch_size as i32, block_len as i32, self.cfg.rms_eps, stream,
            );
            glimmer_dflash_f16_gemm(
                self.selector_hidden.ptr, self.norm_buf.ptr, self.gate_buf.as_mut_ptr(),
                out_rows as i32, DF_RANK as i32, 6656, stream,
            );
            match &eng.backend {
                ModelBackend::Q4Tc(w) => {
                    glimmer_quant_half_to_q8(
                        self.norm_buf.ptr,
                        self.act_xq.ptr, self.act_ratios.as_mut_ptr(), self.act_scales.as_mut_ptr(), self.act_sums.ptr,
                        out_rows as i32, 6656, 1, 26, out_pad as i32, stream,
                    );
                    self.launch_q4tc(&w.output, eng.scratch.logits_raw.ptr, out_rows, out_pad, stream);
                }
                ModelBackend::MixedIq(w) => {
                    let sx32 = eng.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
                    let xsum16 = eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
                    glimmer_iq_quant_half(
                        self.norm_buf.ptr,
                        eng.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        out_rows as i32,
                        6656,
                        out_pad as i32,
                        stream,
                    );
                    glimmer_iq_matmul(
                        w.output.data.ptr,
                        w.output.rows as i32,
                        w.output.cols as i32,
                        w.output.kind as i32,
                        eng.scratch.act_xq.ptr,
                        sx32,
                        xsum16,
                        eng.scratch.logits_raw.ptr,
                        w.output.rows as i32,
                        out_rows as i32,
                        out_pad as i32,
                        stream,
                    );
                }
            }

            glimmer_logit_softcap_topk(
                eng.scratch.logits_raw.ptr,
                eng.scratch.topk_tmp_ids.as_mut_ptr(), eng.scratch.topk_tmp_vals.as_mut_ptr(),
                std::ptr::null_mut(), std::ptr::null_mut(),
                eng.scratch.topk_ids.as_mut_ptr(), eng.scratch.topk_vals.as_mut_ptr(),
                std::ptr::null_mut(),
                out_rows as i32, eng.cfg().n_vocab as i32, DF_TOP_K as i32,
                1.0, 0.0, stream,
            );

            glimmer_dflash_selector_lattice(
                self.tokens_dev.as_ptr(),
                eng.scratch.topk_ids.as_ptr(),
                eng.scratch.topk_vals.as_ptr(),
                self.gate_buf.as_ptr(),
                self.selector_prev_dev.ptr,
                self.selector_next_dev.ptr,
                self.lattice_scores_dev.as_mut_ptr(),
                batch_size as i32,
                block_len as i32,
                stream,
            );
        }
        Ok(())
    }

    /// CUDA-Graphed Batched DFlash-2 draft pass for `B=1..16` concurrent sequences (`B * block_len <= 64`)!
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

        {
            let mut graphs = self.draft_graphs.lock().unwrap();
            let key = (batch_size, block_len);
            if let std::collections::hash_map::Entry::Vacant(e) = graphs.entry(key) {
                let g = GraphExec::capture(stream, || {
                    self.enqueue_draft_block_batch(eng, batch_size, block_len, stream)
                })?;
                e.insert(g);
            }
            graphs.get(&key).unwrap().launch(stream)?;
        }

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
        eng.stream.sync()?;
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
