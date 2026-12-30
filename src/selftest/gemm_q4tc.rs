//! Q4TC GEMM parity (1A-1D): dispatch regimes, large-tile, multi-slab, Q4TC_QE.
use super::{check_finite_and_acc, make_synth_q4k};
use crate::cuda::DevBuf;
use crate::engine::GlimmerEngine;
use crate::ffi::*;
use crate::weights::{f32_to_f16_devbuf, pack_q4k_stacked_to_qe, pack_q4k_stacked_to_tc, Q4TcMatrix, Q4TcQeMatrix};
use anyhow::{ensure, Result};
use half::f16;
use rayon::prelude::*;

pub(crate) fn run_q4tc_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let stream = &eng.stream;
    // 1A. Test Q4TC matmul across all dispatch regimes:
    //     - K=6656 (1 slab, 26 groups) & K=19968 (3 slabs, 78 groups)
    //     - M in 1..64 PLUS M >= 97 (128, 512, 768, 1024) covering gemm_q4g256_tc_fast_kernel!
    let all_m = [1usize, 2, 4, 6, 7, 8, 9, 12, 16, 24, 32, 64, 128, 512, 768, 1024];
    for &(rows, cols) in &[(64usize, 6656usize), (64usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        for &m in &all_m {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_q4tc_matmul(
                    mat.w.ptr,
                    mat.s.ptr,
                    mat.z.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(),
                    eng.scratch.act_scales.as_ptr(),
                    eng.scratch.act_sums.ptr,
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();

            let label = format!("Q4TC ({}x{}) M={}", rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.0 } else { 2.0 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.025, max_abs_tol)?;
            println!("  Q4TC ({}x{}) M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", rows, cols, m, max_err, rel_l2);
        }
    }

    // 1B. Test n_tiles > 600 (rows=10240 -> 640 tiles, cols=6656) for M=64, 128, 512, 768, 1024!
    {
        let rows = 10240usize;
        let cols = 6656usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        // Check both row0 and row8 of every 16-row tile (1,280 rows = all 640 tiles!)
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 7) == 0).collect();
        for &m in &[64usize, 128, 512, 768, 1024] {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_q4tc_matmul(
                    mat.w.ptr,
                    mat.s.ptr,
                    mat.z.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(),
                    eng.scratch.act_scales.as_ptr(),
                    eng.scratch.act_sums.ptr,
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let non_finite = y_gpu.par_iter().filter(|&&b| !f16::from_bits(b).is_finite()).count();
            ensure!(non_finite == 0, "Q4TC ({}x{}) M={} had {} NaN/Inf outputs", rows, cols, m, non_finite);

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    f16::from_bits(y_gpu[t * rows + r]).to_f32()
                })
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let label = format!("Q4TC ({}x{}, n_tiles=640) M={}", rows, cols, m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, 2.0)?;
            println!("  Q4TC ({}x{}, n_tiles=640) M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", rows, cols, m, max_err, rel_l2);
        }
    }

    // 1C. Test MULTI_SLAB A4 Chunk Kernel (rows=128, cols=19968 + rows=256, cols=19968 USE_WS=true) & A5 Warpsplit
    for &(rows, cols) in &[(128usize, 19968usize), (256usize, 6656usize), (256usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 7) == 0).collect();
        for &m in &[1usize, 4, 16, 32, 128, 512, 1024] {
            if m > eng.scratch.max_batch {
                continue;
            }
            if rows == 256 && cols == 19968 && !(128..=512).contains(&m) {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_q8(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr,
                    m as i32,
                    cols as i32,
                    mat.slabs as i32,
                    mat.groups_per_slab as i32,
                    m_pad as i32,
                    stream.raw,
                );
                if rows == 256 && cols == 19968 {
                    glimmer_q4tc_matmul_chunk_ws(
                        mat.w.ptr,
                        mat.s.ptr,
                        mat.z.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.as_ptr(),
                        eng.scratch.act_scales.as_ptr(),
                        eng.scratch.act_sums.ptr,
                        y_dev.ptr,
                        m as i32,
                        mat.rows as i32,
                        mat.cols as i32,
                        mat.slabs as i32,
                        mat.groups_per_slab as i32,
                        m_pad as i32,
                        stream.raw,
                    );
                } else {
                    glimmer_q4tc_matmul(
                        mat.w.ptr,
                        mat.s.ptr,
                        mat.z.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.as_ptr(),
                        eng.scratch.act_scales.as_ptr(),
                        eng.scratch.act_sums.ptr,
                        y_dev.ptr,
                        m as i32,
                        mat.rows as i32,
                        mat.cols as i32,
                        mat.slabs as i32,
                        mat.groups_per_slab as i32,
                        m_pad as i32,
                        stream.raw,
                    );
                }
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    f16::from_bits(y_gpu[t * rows + r]).to_f32()
                })
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let tag = if rows == 256 && cols == 19968 { "CHUNK_WS" } else { "Q4TC" };
            let label = format!("{} ({}x{}) M={}", tag, rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.0 } else { 2.0 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, max_abs_tol)?;
            println!("  {} M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }

    // 1D. Test QEngine-repacked Q4TcQeMatrix + *_to_qe quantizers + K-split tail (ffn_down / wo)
    unsafe { glimmer_q4tcqe_init(stream.raw); glimmer_attn_init(stream.raw); }
    for &(rows, cols) in &[(64usize, 6656usize), (64usize, 19968usize), (10240usize, 6656usize), (6656usize, 4096usize), (6656usize, 19968usize)] {
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat: Q4TcQeMatrix = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        let sampled_rows: Vec<usize> = (0..rows).filter(|r| (r & 15) == 0 || (r & 15) == 8).step_by(if rows > 1024 { 4 } else { 1 }).collect();
        // Cover M=24/32/40 (total_nt=3/4/5: persistent 256x32 / 256x40 shapes)
        // and M=48/64/96/112 on large-weight shapes for persistent Q4TC_QE
        // cross-M parity.
        let ms: &[usize] = if rows >= 6656 { &[1, 16, 24, 32, 40, 48, 64, 96, 112, 128, 512, 1024] } else { &[1, 2, 4, 8, 12, 16, 24, 32, 40, 64, 128, 512, 1024] };
        for &m in ms {
            if m > eng.scratch.max_batch {
                continue;
            }
            let m_pad = m.div_ceil(8) * 8;
            let mut x_host = vec![0u16; m * cols];
            let mut x_f32 = vec![0.0f32; m * cols];
            for i in 0..m * cols {
                let v = ((next_u32() % 2000) as f32 / 1000.0) - 1.0;
                let h = f16::from_f32(v);
                x_host[i] = h.to_bits();
                x_f32[i] = h.to_f32();
            }
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_quant_half_to_qe(
                    x_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    cols as i32,
                    m_pad as i32,
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr,
                    mat.os.ptr,
                    mat.grid.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr,
                    m as i32,
                    mat.rows as i32,
                    mat.cols as i32,
                    m_pad as i32,
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;

            let n_s = sampled_rows.len();
            let got_sub: Vec<f32> = (0..m * n_s)
                .map(|idx| f16::from_bits(y_gpu[(idx / n_s) * rows + sampled_rows[idx % n_s]]).to_f32())
                .collect();
            let ref_sub: Vec<f32> = (0..m * n_s)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / n_s;
                    let r = sampled_rows[idx % n_s];
                    let xr = &x_f32[t * cols..(t + 1) * cols];
                    let wr = &w_ref[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        acc += wr[k] * xr[k];
                    }
                    acc
                })
                .collect();
            let label = format!("Q4TC_QE ({}x{}) M={}", rows, cols, m);
            let max_abs_tol = if cols > 6656 { 3.5 } else { 2.5 };
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_sub, &ref_sub, 0.025, max_abs_tol)?;
            println!("  {} M={:4}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }
    // Verify rmsnorm_to_qe (f16 norm weight) & swiglu_to_qe -> q4tcqe_matmul
    {
        let cols = 6656usize;
        let rows = 64usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
        let nw_f16_dev = f32_to_f16_devbuf(&norm_w)?;
        for &m in &[1usize, 6, 128] {
            if m > eng.scratch.max_batch { continue; }
            let m_pad = m.div_ceil(8) * 8;
            let x_host: Vec<u16> = (0..m * cols)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_rmsnorm_to_qe(
                    x_dev.ptr,
                    nw_f16_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    m_pad as i32,
                    1e-5,
                    std::ptr::null_mut(),
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                    eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let xr: Vec<f32> = (0..cols).map(|k| f16::from_bits(x_host[t * cols + k]).to_f32()).collect();
                    let ss: f32 = xr.iter().map(|&v| v * v).sum::<f32>() / cols as f32 + 1e-5;
                    let inv = 1.0 / ss.sqrt();
                    (0..cols).map(|k| w_ref[r * cols + k] * (xr[k] * inv * f16::from_f32(norm_w[k]).to_f32())).sum()
                })
                .collect();
            let label = format!("RMSNORM_QE->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.025, 2.5)?;
            println!("  {} M={}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }
    {
        let cols = 19968usize;
        let rows = 64usize;
        let (raw_q4k, w_ref) = make_synth_q4k(rows, cols, next_u32);
        let mat = pack_q4k_stacked_to_qe(&[(&raw_q4k, rows)], cols)?;
        for &m in &[1usize, 6, 128] {
            if m > eng.scratch.max_batch { continue; }
            let m_pad = m.div_ceil(8) * 8;
            let gu_host: Vec<u16> = (0..m * 39936)
                .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
                .collect();
            let gu_dev = DevBuf::from_slice(&gu_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_swiglu_to_qe(
                    gu_dev.ptr,
                    eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.ptr,
                    eng.scratch.act_scales.as_mut_ptr(),
                    m as i32,
                    m_pad as i32,
                    std::ptr::null_mut(),
                    stream.raw,
                );
                glimmer_q4tcqe_matmul(
                    mat.w.ptr, mat.os.ptr, mat.grid.ptr,
                    eng.scratch.act_xq.ptr, eng.scratch.act_ratios.ptr, eng.scratch.act_scales.as_ptr(),
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, m_pad as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let got_f32: Vec<f32> = y_gpu.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let ref_f32: Vec<f32> = (0..m * rows)
                .into_par_iter()
                .map(|idx| {
                    let t = idx / rows;
                    let r = idx % rows;
                    let mut acc = 0.0f32;
                    for k in 0..cols {
                        let g = f16::from_bits(gu_host[t * 39936 + k]).to_f32();
                        let u = f16::from_bits(gu_host[t * 39936 + cols + k]).to_f32();
                        let sv = (g / (1.0 + (-g).exp())) * u;
                        acc += w_ref[r * cols + k] * sv;
                    }
                    acc
                })
                .collect();
            let label = format!("SWIGLU_QE->MM M={}", m);
            let (max_err, rel_l2) = check_finite_and_acc(&label, &got_f32, &ref_f32, 0.05, 3.5)?;
            println!("  {} M={}: max_err={:.4} rel_l2={:.5} [PASS]", label, m, max_err, rel_l2);
        }
    }

    Ok(())
}
