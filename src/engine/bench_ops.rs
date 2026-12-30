//! Microbenchmark and per-op profiling (`run_fast_roi_bench`).

use crate::cuda::{cudaDeviceSynchronize, cuda_check, Event};
use crate::ffi::*;
use crate::iq::MixedMatrix;
use crate::weights::{num_slabs, GROUP};
use anyhow::Result;
use std::ffi::c_void;

use super::GlimmerEngine;

use super::ModelBackend;
impl GlimmerEngine {

    /// Fast-ROI isolated microbenchmark of decode (M=1, 16, 32, 64) and prefill (M=256, 512, 1024)!
    pub fn run_fast_roi_bench(&mut self) -> Result<()> {
        let prof_bench = std::env::var_os("GLIMMER_PROFILE_BENCH").is_some();
        // Prof mode: allocate enough page-table entries for the largest
        // long-KV probe (900_000 tokens = 7032 x 128-token pages), capped by
        // the configured global pool and by `page_tbl_dev` capacity so a
        // small `--max-ctx` never requests pages that do not exist. The
        // per-probe guard in section 4 SKIPs any kv past `pages.len() * 128`
        // instead of indexing past the pool / page table. Non-prof mode only
        // needs the kv=256 decode bucket (2 pages; 64 keeps headroom).
        let prof_pages = 900_000usize
            .div_ceil(128)
            .min(self.kv.max_global_pages)
            .min(self.scratch.page_tbl_dev.bytes / 4);
        let want_pages = if prof_bench { prof_pages } else { 64 };
        let pages = self.kv.alloc_pages(want_pages.min(self.kv.max_global_pages))?;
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
            let key = (m, 256, false, super::kv_groups::detect_kv_group_size(&meta), false);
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
            self.print_roofline("DECODE", ms as f64, m, 256);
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
            self.print_roofline("PREFILL", ms as f64, m, m);
        }

        // 3. True all-52-layer per-op profiler (bench_roofline): every
        // bucket summed over layers 0..n_layer-1 + lm_head with CUDA events,
        // on the real W8A8 / LoRA paths, with RTX 3090 roofline floors.
        self.run_per_op_roofline()?;

        if prof_bench {
            let ev_a = Event::new(true)?;
            let ev_b = Event::new(true)?;

            // 4. Long-context (global Q4_1) attention probe: M in
            // {1, 8, 12, 16, 32} x kv in {256, 30914, 92160, 480000, 900000}.
            // `pages.len() * 128` is the real bound: it is capped by the
            // configured `--max-ctx` pool and `page_tbl_dev` capacity (see
            // the allocation above), so on a small `--max-ctx` the oversize
            // kv values print a SKIP and the run continues instead of
            // indexing past the global pool; on 1M / 2M pools every kv fits.
            println!(
                "\n--- PROF LONG-KV ATTN (single-layer ms, scaled x39 SWA / x13 GLB; pool={} pages = {} tokens, page_tbl={} entries) ---",
                self.kv.max_global_pages,
                self.kv.max_global_pages * 128,
                self.scratch.page_tbl_dev.bytes / 4
            );
            for &m in &[1usize, 8usize, 12usize, 16usize, 32usize] {
                if m > self.scratch.max_batch { continue; } // meta_dev holds max_batch rows
                for &kv in &[256usize, 30914usize, 92160usize, 480_000usize, 900_000usize] {
                    if kv > pages.len() * 128 {
                        println!(
                            "  ATTN M={m:2} kv={kv:6}: SKIP (kv exceeds allocated page table: {} pages = {} tokens; raise --max-ctx for larger kv)",
                            pages.len(),
                            pages.len() * 128
                        );
                        continue;
                    }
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
                            unsafe { glimmer_paged_attn(q_ptr, pool, page_ptr, meta_ptr, part_o, part_l, fa8, 0, 0, 1, out_ptr, m as i32, kv as i32, max_splits_now as i32, is_swa, 0, n_layers as i32, kq_scale, if is_swa != 0 { self.kv.swa_q4() } else { 0 }, stream); }
                        }
                        self.stream.sync()?;
                        ev_a.record(self.stream.raw)?;
                        for _ in 0..reps {
                            unsafe { glimmer_paged_attn(q_ptr, pool, page_ptr, meta_ptr, part_o, part_l, fa8, 0, 0, 1, out_ptr, m as i32, kv as i32, max_splits_now as i32, is_swa, 0, n_layers as i32, kq_scale, if is_swa != 0 { self.kv.swa_q4() } else { 0 }, stream); }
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
                println!("\n--- PROF PER-QUANT-KIND (MixedIq launch_iq M=1 / launch_iq_qe M=1024, full-model aggregate) ---");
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
                    // Legacy GEMV for M = 1, IQ-QE for M = 1024: the
                    // legacy `glimmer_iq_matmul` dispatch aborts on M >= 5.
                    let launch = |mm: usize, m_pad: usize| {
                        if mm >= 5 {
                            self.launch_iq_qe(mat, dst, ystride, mm, m_pad);
                        } else {
                            self.launch_iq(mat, dst, ystride, mm, m_pad);
                        }
                    };
                    for (mi, &m_full) in [1usize, 1024usize].iter().enumerate() {
                        let mm = if m_eff == 1 { 1 } else { m_full };
                        if mm > self.scratch.max_batch { continue; }
                        let m_pad = (mm + 7) & !7;
                        if mm >= 5 {
                            // Quantise once, outside the timed loop, so
                            // `launch_iq_qe` never runs on uninitialised
                            // `act_scales` / `iq_xsum16` (`xs8`). Source
                            // is contiguous in `cols` (`X + t * K`):
                            // `ffn_gu` for K=19968, `attn_out` for
                            // K=4096, `residual` otherwise (K=6656).
                            let x_src = match cols {
                                19968 => self.scratch.ffn_gu.ptr,
                                4096 => self.scratch.attn_out.ptr,
                                _ => self.scratch.residual.ptr,
                            };
                            unsafe {
                                glimmer_iq_qe_quant_half(
                                    x_src,
                                    self.scratch.act_xq.ptr,
                                    self.scratch.iq_xsum16.as_ref().expect("iq_xsum16 allocated for MixedIq").ptr,
                                    self.scratch.act_scales.as_mut_ptr(),
                                    mm as i32, cols as i32, m_pad as i32, self.stream.raw,
                                );
                            }
                        }
                        launch(mm, m_pad);
                        self.stream.sync()?;
                        let reps = if mm == 1 { 10 } else { 3 };
                        ev_a.record(self.stream.raw)?;
                        for _ in 0..reps {
                            launch(mm, m_pad);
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
