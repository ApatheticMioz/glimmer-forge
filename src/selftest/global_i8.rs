//! Parity self-test for INT8 TC global Q4_1 shared-KV persistent attention
//! (`gqa16_global_i8_persistent_kernel`) vs exact `gqa16_splitkv_tc_kernel<0>`.

use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend, KV_GLOBAL_PAGE};
use crate::ffi::*;
use anyhow::{ensure, Result};
use half::f16;

fn check_global_i8_stats(
    label: &str,
    got_vals: &[f32],
    ref_vals: &[f32],
    skip_rows: &[bool],
    m_rows: usize,
) -> Result<(f32, f32, f64, usize, usize)> {
    let dim = 4096usize;
    let mut nan_inf = 0usize;
    let mut max_err = 0.0f32;
    let mut sum_err = 0.0f64;
    let mut cnt = 0usize;
    let mut l2_err = 0.0f64;
    let mut l2_ref = 0.0f64;
    let mut top1_ok = 0usize;
    let mut top1_tot = 0usize;
    for r in 0..m_rows {
        if skip_rows[r] {
            continue;
        }
        let g = &got_vals[r * dim..(r + 1) * dim];
        let rv = &ref_vals[r * dim..(r + 1) * dim];
        let mut bi_g = 0usize;
        let mut bv_g = f32::NEG_INFINITY;
        let mut bi_r = 0usize;
        let mut bv_r = f32::NEG_INFINITY;
        for (d, (&gv, &rr)) in g.iter().zip(rv.iter()).enumerate() {
            if !gv.is_finite() {
                nan_inf += 1;
                continue;
            }
            let e = (gv - rr).abs();
            if e > max_err {
                max_err = e;
            }
            sum_err += e as f64;
            cnt += 1;
            l2_err += (e as f64) * (e as f64);
            l2_ref += (rr as f64) * (rr as f64);
            if d < 128 {
                if gv > bv_g {
                    bv_g = gv;
                    bi_g = d;
                }
                if rr > bv_r {
                    bv_r = rr;
                    bi_r = d;
                }
            }
        }
        top1_tot += 1;
        if bi_g == bi_r {
            top1_ok += 1;
        }
    }
    let mean_err = (sum_err / cnt.max(1) as f64) as f32;
    let rel_l2 = (l2_err / l2_ref.max(1e-12)).sqrt();
    ensure!(nan_inf == 0, "{label}: {nan_inf} NaN/Inf outputs");
    ensure!(
        mean_err < 4e-3 && max_err < 0.035 && rel_l2 < 0.025,
        "{label}: parity exceeded tol (max={max_err:.5} mean={mean_err:.5} rel_l2={rel_l2:.5})"
    );
    Ok((max_err, mean_err, rel_l2, top1_ok, top1_tot))
}

fn fill_global_seq(
    eng: &GlimmerEngine,
    pages: &[i32],
    page_off: i32,
    kv_len: usize,
    glb_lidx: usize,
    glb_nlayers: usize,
    qn_ptr: *const f32,
    kn_ptr: *const f32,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<Vec<u16>> {
    let stream = &eng.stream;
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(pages))?;
    let mut all_q = vec![0u16; kv_len * 4096];
    let mut p = 0usize;
    while p < kv_len {
        let cnt = (kv_len - p).min(eng.scratch.max_batch);
        let mut qkvg_h = vec![0u16; cnt * 8704];
        for v in qkvg_h.iter_mut() {
            *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
        }
        let metas: Vec<TokenMeta> = (0..cnt)
            .map(|j| TokenMeta {
                pos: (p + j) as i32,
                kv_pos: (p + j) as i32,
                kv_len: (p + j + 1) as i32,
                page_off,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect();
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h))?;
        eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
        unsafe {
            glimmer_qk_norm_rope_kv_store(
                eng.scratch.qkvg.ptr,
                qn_ptr,
                kn_ptr,
                eng.scratch.meta_dev.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.q_buf.ptr,
                eng.kv.global_pool.ptr,
                cnt as i32,
                0,
                glb_lidx as i32,
                glb_nlayers as i32,
                500000.0,
                1e-5,
                eng.kv.swa_q4(),
                stream.raw,
            );
        }
        stream.sync()?;
        eng.scratch
            .q_buf
            .copy_to_host(bytemuck::cast_slice_mut(&mut all_q[p * 4096..(p + cnt) * 4096]))?;
        p += cnt;
    }
    Ok(all_q)
}

pub(crate) fn run_global_i8_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let kq_scale = 1.0f32 / 128.0f32.sqrt();
    let glb_lidx = 0usize;
    let glb_nlayers = eng.kv.n_global_layers;
    let (qn_ptr, kn_ptr) = match &eng.backend {
        ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
    };

    let kv_a = 2100usize;
    let kv_b = 1400usize;
    let n_pages_a = kv_a.div_ceil(KV_GLOBAL_PAGE);
    let n_pages_b = kv_b.div_ceil(KV_GLOBAL_PAGE);
    let pages_a = eng.kv.alloc_pages(n_pages_a)?;
    let pages_b = eng.kv.alloc_pages(n_pages_b)?;
    let mut ptbl = Vec::with_capacity(n_pages_a + n_pages_b);
    ptbl.extend_from_slice(&pages_a);
    let poff_b = ptbl.len() as i32;
    ptbl.extend_from_slice(&pages_b);

    let q_a = fill_global_seq(eng, &ptbl, 0, kv_a, glb_lidx, glb_nlayers, qn_ptr, kn_ptr, next_u32)?;
    let q_b = fill_global_seq(eng, &ptbl, poff_b, kv_b, glb_lidx, glb_nlayers, qn_ptr, kn_ptr, next_u32)?;
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&ptbl))?;

    // Helper: run dispatch (hits global_i8) vs exact M=1 tc kernel per row.
    let run_case = |label: &str, q_h: &[u16], metas: &[TokenMeta], max_kv: usize, kv_group_size: i32, skip: &[bool]| -> Result<()> {
        let m = metas.len();
        let q_dev = DevBuf::from_slice(q_h)?;
        let meta_dev = DevBuf::from_slice(metas)?;
        let out_i8 = DevBuf::alloc(m * 4096 * 2)?;
        unsafe {
            glimmer_paged_attn(
                q_dev.ptr,
                eng.kv.global_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0,
                0,
                kv_group_size,
                out_i8.ptr,
                m as i32,
                max_kv as i32,
                64,
                0,
                glb_lidx as i32,
                glb_nlayers as i32,
                kq_scale,
                eng.kv.swa_q4(),
                eng.stream.raw,
            );
        }
        eng.stream.sync()?;
        let mut h_i8 = vec![0u16; m * 4096];
        out_i8.copy_to_host(bytemuck::cast_slice_mut(&mut h_i8))?;

        let mut h_ref = vec![0u16; m * 4096];
        let out_1 = DevBuf::alloc(4096 * 2)?;
        for r in 0..m {
            if skip[r] {
                continue;
            }
            let qr = DevBuf::from_slice(&q_h[r * 4096..(r + 1) * 4096])?;
            let mr = DevBuf::from_slice(&metas[r..r + 1])?;
            unsafe {
                glimmer_paged_attn(
                    qr.ptr,
                    eng.kv.global_pool.ptr,
                    eng.scratch.page_tbl_dev.as_ptr(),
                    mr.ptr,
                    eng.scratch.part_o.as_mut_ptr(),
                    eng.scratch.part_l.as_mut_ptr(),
                    eng.scratch.fa8_scratch.ptr,
                    0,
                    0,
                    1,
                    out_1.ptr,
                    1,
                    max_kv as i32,
                    128,
                    0,
                    glb_lidx as i32,
                    glb_nlayers as i32,
                    kq_scale,
                    eng.kv.swa_q4(),
                    eng.stream.raw,
                );
            }
            eng.stream.sync()?;
            out_1.copy_to_host(bytemuck::cast_slice_mut(&mut h_ref[r * 4096..(r + 1) * 4096]))?;
        }
        let f_i8: Vec<f32> = h_i8.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let f_ref: Vec<f32> = h_ref.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let (max_err, mean_err, rel_l2, t1_ok, t1_tot) =
            check_global_i8_stats(label, &f_i8, &f_ref, skip, m)?;
        println!(
            "  {label}: max_err={max_err:.5} mean_err={mean_err:.5} rel_l2={rel_l2:.5} top1={t1_ok}/{t1_tot} [PASS]"
        );
        Ok(())
    };

    // Case 1: M=16 non-monotonic tree mask over kv=2100.
    {
        let base_kv = kv_a - 16;
        let depths: [usize; 16] = [0, 1, 2, 3, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 2, 3];
        let metas: Vec<TokenMeta> = (0..16)
            .map(|i| {
                let mask = match depths[i] {
                    0 => 1u64 << 0,
                    1 => (1u64 << 0) | (1u64 << i),
                    2 => (1u64 << 0) | (1u64 << 1) | (1u64 << i),
                    _ => (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << i),
                };
                TokenMeta {
                    pos: (base_kv + depths[i]) as i32,
                    kv_pos: (base_kv + i) as i32,
                    kv_len: kv_a as i32,
                    page_off: 0,
                    swa_slot: 0,
                    tree_base_kv: base_kv as i32,
                    tree_mask: mask,
                }
            })
            .collect();
        run_case(
            "GLOBAL_I8_TREE_M16 (kv=2100)",
            &q_a[base_kv * 4096..kv_a * 4096],
            &metas,
            kv_a,
            16,
            &[false; 16],
        )?;
    }

    // Case 2: M=24 (non-multiple-of-16) causal decode over kv=2100.
    {
        let start = kv_a - 24;
        let metas: Vec<TokenMeta> = (0..24)
            .map(|i| TokenMeta {
                pos: (start + i) as i32,
                kv_pos: (start + i) as i32,
                kv_len: (start + i + 1) as i32,
                page_off: 0,
                swa_slot: 0,
                tree_base_kv: -1,
                tree_mask: 0,
            })
            .collect();
        run_case(
            "GLOBAL_I8_M24 (kv=2100)",
            &q_a[start * 4096..kv_a * 4096],
            &metas,
            kv_a,
            -1,
            &[false; 24],
        )?;
    }

    // Case 3: M=40 heterogeneous [14, 10, 8, 8] across two page tables + 1 dummy row (M=41 total).
    {
        let segs: [(usize, i32, usize); 4] = [
            (14, 0, kv_a),
            (10, poff_b, kv_b),
            (8, 0, kv_a - 64),
            (8, poff_b, kv_b - 32),
        ];
        let mut q_h = Vec::with_capacity(41 * 4096);
        let mut metas = Vec::with_capacity(41);
        let mut skip = Vec::with_capacity(41);
        for (si, &(cnt, poff, k_end)) in segs.iter().enumerate() {
            if si == 1 {
                // Insert dummy padded row in the middle to verify skip guard.
                q_h.extend(std::iter::repeat_n(0u16, 4096));
                metas.push(TokenMeta {
                    pos: 0,
                    kv_pos: -1,
                    kv_len: 0,
                    page_off: -1,
                    swa_slot: -1,
                    tree_base_kv: -1,
                    tree_mask: 0,
                });
                skip.push(true);
            }
            let src_q = if poff == 0 { &q_a } else { &q_b };
            let start = k_end - cnt;
            q_h.extend_from_slice(&src_q[start * 4096..k_end * 4096]);
            for i in 0..cnt {
                metas.push(TokenMeta {
                    pos: (start + i) as i32,
                    kv_pos: (start + i) as i32,
                    kv_len: (start + i + 1) as i32,
                    page_off: poff,
                    swa_slot: si as i32,
                    tree_base_kv: -1,
                    tree_mask: 0,
                });
                skip.push(false);
            }
        }
        run_case("GLOBAL_I8_HETERO_M40+DUMMY (kv=2100)", &q_h, &metas, kv_a, -1, &skip)?;
    }

    // Case 4: GLOBAL_I8_PERSIST_M96_TREE — 8 streams x 12 tree rows (mixed page_off, non-monotonic tree_mask) + 1 dummy tail row.
    {
        let depths12: [usize; 12] = [0, 1, 2, 3, 2, 3, 1, 2, 3, 1, 2, 2];
        let n_streams = 8usize;
        let rows_per = 12usize;
        let total = n_streams * rows_per + 1;
        let mut q_h = Vec::with_capacity(total * 4096);
        let mut metas = Vec::with_capacity(total);
        let mut skip = Vec::with_capacity(total);
        for s in 0..n_streams {
            let (poff, k_end, src_q) = if s % 2 == 0 {
                (0, kv_a - (s / 2) * 16, &q_a)
            } else {
                (poff_b, kv_b - (s / 2) * 16, &q_b)
            };
            let base_kv = k_end - rows_per;
            q_h.extend_from_slice(&src_q[base_kv * 4096..k_end * 4096]);
            for (i, &d) in depths12.iter().enumerate().take(rows_per) {
                let mask = match d {
                    0 => 1u64 << 0,
                    1 => (1u64 << 0) | (1u64 << i),
                    2 => (1u64 << 0) | (1u64 << 1) | (1u64 << i),
                    _ => (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << i),
                };
                metas.push(TokenMeta {
                    pos: (base_kv + d) as i32,
                    kv_pos: (base_kv + i) as i32,
                    kv_len: k_end as i32,
                    page_off: poff,
                    swa_slot: s as i32,
                    tree_base_kv: base_kv as i32,
                    tree_mask: mask,
                });
                skip.push(false);
            }
        }
        q_h.extend(std::iter::repeat_n(0u16, 4096));
        metas.push(TokenMeta {
            pos: 0,
            kv_pos: -1,
            kv_len: 0,
            page_off: -1,
            swa_slot: -1,
            tree_base_kv: -1,
            tree_mask: 0,
        });
        skip.push(true);
        // -8 tells dispatch.cu there are <= 8 gi8 groups (<= MAX_GRPS=24).
        run_case("GLOBAL_I8_PERSIST_M96_TREE (kv=2100)", &q_h, &metas, kv_a, -8, &skip)?;
    }

    // Case 5: GLOBAL_I8_PERSIST_M128_TREE — 8 streams x 16 tree rows (mixed page_off, non-monotonic tree_mask) + 1 dummy tail row.
    {
        let depths16: [usize; 16] = [0, 1, 2, 3, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 2, 3];
        let n_streams = 8usize;
        let rows_per = 16usize;
        let total = n_streams * rows_per + 1;
        let mut q_h = Vec::with_capacity(total * 4096);
        let mut metas = Vec::with_capacity(total);
        let mut skip = Vec::with_capacity(total);
        for s in 0..n_streams {
            let (poff, k_end, src_q) = if s % 2 == 0 {
                (0, kv_a - (s / 2) * 16, &q_a)
            } else {
                (poff_b, kv_b - (s / 2) * 16, &q_b)
            };
            let base_kv = k_end - rows_per;
            q_h.extend_from_slice(&src_q[base_kv * 4096..k_end * 4096]);
            for (i, &d) in depths16.iter().enumerate().take(rows_per) {
                let mask = match d {
                    0 => 1u64 << 0,
                    1 => (1u64 << 0) | (1u64 << i),
                    2 => (1u64 << 0) | (1u64 << 1) | (1u64 << i),
                    _ => (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << i),
                };
                metas.push(TokenMeta {
                    pos: (base_kv + d) as i32,
                    kv_pos: (base_kv + i) as i32,
                    kv_len: k_end as i32,
                    page_off: poff,
                    swa_slot: s as i32,
                    tree_base_kv: base_kv as i32,
                    tree_mask: mask,
                });
                skip.push(false);
            }
        }
        q_h.extend(std::iter::repeat_n(0u16, 4096));
        metas.push(TokenMeta {
            pos: 0,
            kv_pos: -1,
            kv_len: 0,
            page_off: -1,
            swa_slot: -1,
            tree_base_kv: -1,
            tree_mask: 0,
        });
        skip.push(true);
        // 8 trees of 16 rows split into 16 gi8 groups (A_W=12 -> 12+4 per stream, <= MAX_GRPS=24).
        run_case("GLOBAL_I8_PERSIST_M128_TREE (kv=2100)", &q_h, &metas, kv_a, -16, &skip)?;
    }

    eng.kv.free_page_list(&pages_a);
    eng.kv.free_page_list(&pages_b);
    Ok(())
}
