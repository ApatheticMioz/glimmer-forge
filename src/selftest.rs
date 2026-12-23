use crate::cuda::{cuda_check, cudaDeviceSynchronize, DevBuf, Event};
use crate::engine::{GlimmerEngine, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::*;
use crate::weights::{pack_q4k_stacked_to_tc, Q4TcMatrix};
use anyhow::Result;
use half::f16;

pub fn run_selftest(eng: &mut GlimmerEngine) -> Result<()> {
    println!("\n=== FULL KERNEL EXACTNESS SELF-TEST (GPU vs FP32 CPU REF) ===");
    let stream = &eng.stream;
    let mut rng: u64 = 0x123456789abcdef0;
    let mut next_u32 = || -> u32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };

    // 1. Test multi-slab Q4TC matmul with REAL dimensions: K=6656 (1 slab, 26 groups -> kh=2!) AND K=19968 (3 slabs, 78 groups!)
    for &(rows, cols) in &[(64usize, 6656usize), (64usize, 19968usize)] {
        let n_groups = cols / 256;
        let mut raw_q4k = vec![0u8; rows * n_groups * 144];
        let mut w_ref = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let off = (r * n_groups + g) * 144;
                let d = f16::from_f32(0.005 + 0.002 * ((r + g) % 5) as f32);
                let dmin = f16::from_f32(0.01 + 0.002 * ((r * 3 + g) % 4) as f32);
                let sc0: u8 = 5 + ((r + g * 2) % 10) as u8;
                let m0: u8 = 3 + ((r * 2 + g) % 9) as u8;
                raw_q4k[off..off + 2].copy_from_slice(&d.to_le_bytes());
                raw_q4k[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for i in 0..4 { raw_q4k[off + 4 + i] = sc0 & 63; }
                for i in 0..4 { raw_q4k[off + 8 + i] = m0 & 63; }
                for i in 0..4 { raw_q4k[off + 12 + i] = (sc0 & 15) | ((m0 & 15) << 4); }
                let s = d.to_f32() * sc0 as f32;
                let m = dmin.to_f32() * m0 as f32;
                for c in 0..4 {
                    for i in 0..32 {
                        let qlo = (next_u32() & 15) as u8;
                        let qhi = (next_u32() & 15) as u8;
                        raw_q4k[off + 16 + c * 32 + i] = qlo | (qhi << 4);
                        w_ref[r * cols + g * 256 + c * 64 + i] = s * qlo as f32 - m;
                        w_ref[r * cols + g * 256 + c * 64 + 32 + i] = s * qhi as f32 - m;
                    }
                }
            }
        }
        let mat: Q4TcMatrix = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        for &m in &[1usize, 2, 4, 6, 7, 8, 9, 12, 16, 24, 32, 64] {
            let m_pad = ((m + 7) / 8) * 8;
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
                    x_dev.ptr, eng.scratch.act_xq.ptr, eng.scratch.act_ratios.as_mut_ptr(),
                    eng.scratch.act_scales.as_mut_ptr(), eng.scratch.act_sums.ptr,
                    m as i32, cols as i32, mat.slabs as i32, mat.groups_per_slab as i32, m_pad as i32, stream.raw,
                );
                glimmer_q4tc_matmul(
                    mat.w.ptr, mat.s.ptr, mat.z.ptr, eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(), eng.scratch.act_scales.as_ptr(), eng.scratch.act_sums.ptr,
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32,
                    mat.slabs as i32, mat.groups_per_slab as i32, m_pad as i32, stream.raw,
                );
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m * rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let mut max_err = 0.0f32;
            let mut l2_err = 0.0f64;
            let mut l2_ref = 0.0f64;
            let mut first_bad = None;
            for t in 0..m {
                for r in 0..rows {
                    let mut ref_v = 0.0f32;
                    for k in 0..cols { ref_v += w_ref[r * cols + k] * x_f32[t * cols + k]; }
                    let got = f16::from_bits(y_gpu[t * rows + r]).to_f32();
                    let err = (got - ref_v).abs();
                    if err > 5.0 && first_bad.is_none() {
                        first_bad = Some((t, r, got, ref_v));
                    }
                    if err > max_err { max_err = err; }
                    l2_err += (err as f64) * (err as f64);
                    l2_ref += (ref_v as f64) * (ref_v as f64);
                }
            }
            println!("  Q4TC ({}x{}) M={:2}: max_err={:.4} rel_l2={:.5} bad={:?}",
                rows, cols, m, max_err, (l2_err / l2_ref.max(1e-12)).sqrt(), first_bad);
        }
    }

    // 2. Test rmsnorm_to_q8 -> matmul vs CPU FP32 (M=1, M=6)
    {
        let cols = 6656usize;
        let rows = 64usize;
        let n_groups = cols / 256;
        let mut raw_q4k = vec![0u8; rows * n_groups * 144];
        let mut w_ref = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let off = (r * n_groups + g) * 144;
                let d = f16::from_f32(0.01); let dmin = f16::from_f32(0.02);
                raw_q4k[off..off+2].copy_from_slice(&d.to_le_bytes());
                raw_q4k[off+2..off+4].copy_from_slice(&dmin.to_le_bytes());
                for i in 0..4 { raw_q4k[off+4+i] = 7; raw_q4k[off+8+i] = 5; raw_q4k[off+12+i] = 7 | (5<<4); }
                let s = d.to_f32()*7.0; let mv = dmin.to_f32()*5.0;
                for c in 0..4 { for i in 0..32 {
                    let ql = (next_u32()&15) as u8; let qh = (next_u32()&15) as u8;
                    raw_q4k[off+16+c*32+i] = ql | (qh<<4);
                    w_ref[r*cols+g*256+c*64+i] = s*ql as f32 - mv;
                    w_ref[r*cols+g*256+c*64+32+i] = s*qh as f32 - mv;
                }}
            }
        }
        let mat = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        let norm_w: Vec<f32> = (0..cols).map(|i| 0.5 + (i % 7) as f32 * 0.2).collect();
        let nw_dev = DevBuf::from_slice(&norm_w)?;
        for &m in &[1usize, 6] {
            let m_pad = ((m + 7) / 8) * 8;
            let x_host: Vec<u16> = (0..m*cols).map(|_| f16::from_f32(((next_u32()%2000) as f32/1000.0)-1.0).to_bits()).collect();
            let x_dev = DevBuf::from_slice(&x_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_rmsnorm_to_q8(x_dev.ptr, nw_dev.as_ptr(), eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(), eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr, m as i32, m_pad as i32, 1e-5, stream.raw);
                glimmer_q4tc_matmul(mat.w.ptr, mat.s.ptr, mat.z.ptr, eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(), eng.scratch.act_scales.as_ptr(), eng.scratch.act_sums.ptr,
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, mat.slabs as i32, mat.groups_per_slab as i32,
                    m_pad as i32, stream.raw);
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m*rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let mut l2_e = 0.0f64; let mut l2_r = 0.0f64;
            for t in 0..m {
                let mut ss = 0.0f32;
                let mut xf = vec![0.0f32; cols];
                for k in 0..cols { xf[k] = f16::from_bits(x_host[t*cols+k]).to_f32(); ss += xf[k]*xf[k]; }
                let inv = 1.0f32 / (ss / cols as f32 + 1e-5).sqrt();
                for k in 0..cols { xf[k] = xf[k] * inv * norm_w[k]; }
                for r in 0..rows {
                    let ref_v: f32 = (0..cols).map(|k| w_ref[r*cols+k] * xf[k]).sum();
                    let got = f16::from_bits(y_gpu[t*rows+r]).to_f32();
                    l2_e += ((got - ref_v) as f64).powi(2);
                    l2_r += (ref_v as f64).powi(2);
                }
            }
            println!("  RMSNORM->Q8->MM M={}: rel_l2={:.5}", m, (l2_e/l2_r.max(1e-12)).sqrt());
        }
    }

    // 3. Test SwiGLU->Q8->MM (K=19968, 3 slabs!) for M=1 and M=6!
    {
        let cols = 19968usize;
        let rows = 32usize;
        let n_groups = cols / 256;
        let mut raw_q4k = vec![0u8; rows * n_groups * 144];
        let mut w_ref = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..n_groups {
                let off = (r * n_groups + g) * 144;
                let d = f16::from_f32(0.01); let dmin = f16::from_f32(0.02);
                raw_q4k[off..off+2].copy_from_slice(&d.to_le_bytes());
                raw_q4k[off+2..off+4].copy_from_slice(&dmin.to_le_bytes());
                for i in 0..4 { raw_q4k[off+4+i] = 7; raw_q4k[off+8+i] = 5; raw_q4k[off+12+i] = 7 | (5<<4); }
                let s = d.to_f32()*7.0; let mv = dmin.to_f32()*5.0;
                for c in 0..4 { for i in 0..32 {
                    let ql = (next_u32()&15) as u8; let qh = (next_u32()&15) as u8;
                    raw_q4k[off+16+c*32+i] = ql | (qh<<4);
                    w_ref[r*cols+g*256+c*64+i] = s*ql as f32 - mv;
                    w_ref[r*cols+g*256+c*64+32+i] = s*qh as f32 - mv;
                }}
            }
        }
        let mat = pack_q4k_stacked_to_tc(&[(&raw_q4k, rows)], cols)?;
        for &m in &[1usize, 6] {
            let m_pad = ((m + 7) / 8) * 8;
            let gu_host: Vec<u16> = (0..m*39936).map(|_| f16::from_f32(((next_u32()%2000) as f32/1000.0)-1.0).to_bits()).collect();
            let gu_dev = DevBuf::from_slice(&gu_host)?;
            let y_dev = DevBuf::alloc(m * rows * 2)?;
            unsafe {
                glimmer_swiglu_to_q8(gu_dev.ptr, eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_mut_ptr(), eng.scratch.act_scales.as_mut_ptr(),
                    eng.scratch.act_sums.ptr, m as i32, m_pad as i32, stream.raw);
                glimmer_q4tc_matmul(mat.w.ptr, mat.s.ptr, mat.z.ptr, eng.scratch.act_xq.ptr,
                    eng.scratch.act_ratios.as_ptr(), eng.scratch.act_scales.as_ptr(), eng.scratch.act_sums.ptr,
                    y_dev.ptr, m as i32, mat.rows as i32, mat.cols as i32, mat.slabs as i32, mat.groups_per_slab as i32,
                    m_pad as i32, stream.raw);
            }
            stream.sync()?;
            let mut y_gpu = vec![0u16; m*rows];
            y_dev.copy_to_host(bytemuck::cast_slice_mut(&mut y_gpu))?;
            let mut l2_e = 0.0f64; let mut l2_r = 0.0f64;
            for t in 0..m {
                let mut xf = vec![0.0f32; cols];
                for k in 0..cols {
                    let g = f16::from_bits(gu_host[t*39936 + k]).to_f32();
                    let u = f16::from_bits(gu_host[t*39936 + cols + k]).to_f32();
                    xf[k] = (g / (1.0 + (-g).exp())) * u;
                }
                for r in 0..rows {
                    let ref_v: f32 = (0..cols).map(|k| w_ref[r*cols+k] * xf[k]).sum();
                    let got = f16::from_bits(y_gpu[t*rows+r]).to_f32();
                    l2_e += ((got - ref_v) as f64).powi(2);
                    l2_r += (ref_v as f64).powi(2);
                }
            }
            println!("  SWIGLU->Q8->MM M={}: rel_l2={:.5}", m, (l2_e/l2_r.max(1e-12)).sqrt());
        }
    }

    // 4. Test real model decode WITH and WITHOUT CUDA graph on "The capital of France is"!
    println!("\n=== REAL MODEL DECODE: NO-GRAPH vs GRAPH ===");
    let prompt_ids: [i32; 6] = [200000, 954, 7963, 323, 11698, 373];
    for &use_graph in &[false, true] {
        let pages = eng.kv.alloc_pages(2)?;
        let meta_p: Vec<TokenMeta> = (0..6).map(|i| TokenMeta {
            pos: i as i32, kv_pos: i as i32, kv_len: (i + 1) as i32,
            page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
        }).collect();
        let (mut ti, _) = eng.forward_step(&prompt_ids, &meta_p, &pages, 6, 1, false)?;
        let mut gen = vec![ti[0]];
        let mut pos = 6;
        for _ in 0..15 {
            let meta = [TokenMeta {
                pos: pos as i32, kv_pos: pos as i32, kv_len: (pos + 1) as i32,
                page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
            }];
            let (nti, _) = eng.forward_step(&[ti[0]], &meta, &pages, pos + 1, 1, use_graph)?;
            ti = nti;
            gen.push(ti[0]);
            pos += 1;
        }
        println!("  use_graph={:5}: tokens={:?}", use_graph, gen);
        eng.kv.free_page_list(&pages);
    }

    cuda_check(unsafe { cudaDeviceSynchronize() }, "selftest sync")?;
    let _ = (KV_GLOBAL_PAGE, MAX_TOPK, Event::new(false));
    Ok(())
}
