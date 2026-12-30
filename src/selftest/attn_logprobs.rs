//! Logprob/LSE/tie-overflow, SWA tree span, fused gate, and prefill_v2/fa8_v2 attention sections (4B-4D).

use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::engine::{GlimmerEngine, ModelBackend, KV_GLOBAL_PAGE, MAX_TOPK};
use crate::ffi::*;
use half::f16;
use anyhow::{ensure, Result};

/// Parity for the 2-CTA/SM `Cfg<8,8,2,2,16,2>` global-i8 path: `q_seqs[s]`
/// holds the stored Q rows of sequence `s` (page-table segment `s`); the
/// `counts[s]` tail rows are queried causally with `kv_group_size`. The
/// reference runs each row alone at M=1 (independent fast12 path).
fn global_i8_48k_2cta_case(
    eng: &mut GlimmerEngine,
    q_seqs: &[Vec<u16>],
    counts: &[usize],
    kv_len: usize,
    kv_group_size: i32,
    label: &str,
) -> Result<()> {
    let kq_scale = 1.0f32 / 128.0f32.sqrt();
    let pages_per_seq = kv_len.div_ceil(KV_GLOBAL_PAGE);
    let mut q_h = Vec::new();
    let mut metas = Vec::new();
    for (s, &cnt) in counts.iter().enumerate() {
        let start = kv_len - cnt;
        q_h.extend_from_slice(&q_seqs[s][start * 4096..kv_len * 4096]);
        for i in 0..cnt {
            metas.push(TokenMeta {
                pos: (start + i) as i32,
                kv_pos: (start + i) as i32,
                kv_len: (start + i + 1) as i32,
                page_off: (s * pages_per_seq) as i32,
                swa_slot: s as i32,
                tree_base_kv: -1,
                tree_mask: 0,
            });
        }
    }
    let m = metas.len();
    let q_dev = DevBuf::from_slice(&q_h)?;
    let meta_dev = DevBuf::from_slice(&metas)?;
    let out_got = DevBuf::alloc(m * 4096 * 2)?;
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
            out_got.ptr,
            m as i32,
            kv_len as i32,
            64,
            0,
            0,
            eng.kv.n_global_layers as i32,
            kq_scale,
            eng.kv.swa_q4(),
            eng.stream.raw,
        );
    }
    eng.stream.sync()?;
    let mut h_got = vec![0u16; m * 4096];
    out_got.copy_to_host(bytemuck::cast_slice_mut(&mut h_got))?;
    let mut h_ref = vec![0u16; m * 4096];
    let out_1 = DevBuf::alloc(4096 * 2)?;
    for r in 0..m {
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
                kv_len as i32,
                128,
                0,
                0,
                eng.kv.n_global_layers as i32,
                kq_scale,
                eng.kv.swa_q4(),
                eng.stream.raw,
            );
        }
        eng.stream.sync()?;
        out_1.copy_to_host(bytemuck::cast_slice_mut(&mut h_ref[r * 4096..(r + 1) * 4096]))?;
    }
    let f_got: Vec<f32> = h_got.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let f_ref: Vec<f32> = h_ref.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    let (max_err, rel_l2) = check_finite_and_acc(label, &f_got, &f_ref, 0.03, 0.05)?;
    println!("  {label} (M={m}, kv={kv_len}, grp={kv_group_size}): max_err={max_err:.5} rel_l2={rel_l2:.6} [PASS]");
    Ok(())
}

pub(crate) fn run_attn_logprobs_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let stream = &eng.stream;
    // 4B. Test glimmer_logit_softcap_topk full-vocab row_lse exactness (202,048 vocab, M=2)
    {
        eng.scratch.ensure_lse_scratch()?;
        let n_vocab = 202048usize;
        let m_rows = 2usize;
        let logit_scale = 1.0f32;
        let softcap = 30.0f32;
        let mut raw_h = vec![0u16; m_rows * n_vocab];
        let mut ref_lse = vec![0.0f64; m_rows];
        let mut ref_top1_id = vec![0i32; m_rows];
        let mut ref_top1_val = vec![0.0f32; m_rows];
        let inv_cap = (logit_scale / softcap) as f64;
        for row in 0..m_rows {
            let mut row_vals = vec![0.0f64; n_vocab];
            let mut rmax = f64::NEG_INFINITY;
            let mut best_i = 0i32;
            let mut best_v = f64::NEG_INFINITY;
            for i in 0..n_vocab {
                let raw_v = (((next_u32() % 20000) as f32) / 1000.0) - 10.0;
                let h = f16::from_f32(raw_v);
                raw_h[row * n_vocab + i] = h.to_bits();
                let v = (softcap as f64) * ((h.to_f32() as f64) * inv_cap).tanh();
                row_vals[i] = v;
                if v > rmax {
                    rmax = v;
                }
                if v > best_v {
                    best_v = v;
                    best_i = i as i32;
                }
            }
            let sum_e: f64 = row_vals.iter().map(|&v| (v - rmax).exp()).sum();
            ref_lse[row] = rmax + sum_e.ln();
            ref_top1_id[row] = best_i;
            ref_top1_val[row] = best_v as f32;
        }
        eng.scratch
            .logits_raw
            .copy_from_host(bytemuck::cast_slice(&raw_h))?;
        unsafe {
            glimmer_logit_softcap_topk(
                eng.scratch.logits_raw.ptr,
                eng.scratch.topk_tmp_ids.as_mut_ptr(),
                eng.scratch.topk_tmp_vals.as_mut_ptr(),
                eng.scratch.topk_lse_tmp_max.as_ref().unwrap().as_mut_ptr(),
                eng.scratch.topk_lse_tmp_sum.as_ref().unwrap().as_mut_ptr(),
                eng.scratch.topk_ids.as_mut_ptr(),
                eng.scratch.topk_vals.as_mut_ptr(),
                eng.scratch.topk_lse.as_ref().unwrap().as_mut_ptr(),
                m_rows as i32,
                n_vocab as i32,
                MAX_TOPK as i32,
                logit_scale,
                softcap,
                stream.raw,
            );
        }
        stream.sync()?;
        let mut gpu_ids = vec![0i32; m_rows * MAX_TOPK];
        let mut gpu_vals = vec![0.0f32; m_rows * MAX_TOPK];
        let mut gpu_lse = vec![0.0f32; m_rows];
        eng.scratch.topk_ids.copy_to_host(bytemuck::cast_slice_mut(&mut gpu_ids))?;
        eng.scratch.topk_vals.copy_to_host(bytemuck::cast_slice_mut(&mut gpu_vals))?;
        eng.scratch.topk_lse.as_ref().unwrap().copy_to_host(bytemuck::cast_slice_mut(&mut gpu_lse))?;
        for row in 0..m_rows {
            ensure!(
                gpu_ids[row * MAX_TOPK] == ref_top1_id[row]
                    || (gpu_vals[row * MAX_TOPK] - ref_top1_val[row]).abs() <= 1e-4,
                "topk row {} top1 mismatch: gpu=({},{:.5}) vs ref=({},{:.5})",
                row,
                gpu_ids[row * MAX_TOPK],
                gpu_vals[row * MAX_TOPK],
                ref_top1_id[row],
                ref_top1_val[row]
            );
            let lse_err = (gpu_lse[row] as f64 - ref_lse[row]).abs();
            ensure!(
                lse_err <= 1e-5,
                "row_lse row {} mismatch: gpu={:.6} vs ref={:.6} (err={:.6})",
                row,
                gpu_lse[row],
                ref_lse[row],
                lse_err
            );
            println!(
                "  LOGIT_TOPK+FULL_LSE row={}: lse_gpu={:.6} lse_ref={:.6} err={:.2e} [PASS]",
                row, gpu_lse[row], ref_lse[row], lse_err
            );
        }

        // Verify need_lse=false (DO_LSE=false) topk_ids & topk_vals are bit-identical and LSE buffer untouched!
        let sentinel_lse = vec![-999.0f32; m_rows];
        eng.scratch.topk_lse.as_ref().unwrap().copy_from_host(bytemuck::cast_slice(&sentinel_lse))?;
        unsafe {
            glimmer_logit_softcap_topk(
                eng.scratch.logits_raw.ptr,
                eng.scratch.topk_tmp_ids.as_mut_ptr(),
                eng.scratch.topk_tmp_vals.as_mut_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                eng.scratch.topk_ids.as_mut_ptr(),
                eng.scratch.topk_vals.as_mut_ptr(),
                std::ptr::null_mut(),
                m_rows as i32,
                n_vocab as i32,
                MAX_TOPK as i32,
                logit_scale,
                softcap,
                stream.raw,
            );
        }
        stream.sync()?;
        let mut nolse_ids = vec![0i32; m_rows * MAX_TOPK];
        let mut nolse_vals = vec![0.0f32; m_rows * MAX_TOPK];
        let mut untouched_lse = vec![0.0f32; m_rows];
        eng.scratch.topk_ids.copy_to_host(bytemuck::cast_slice_mut(&mut nolse_ids))?;
        eng.scratch.topk_vals.copy_to_host(bytemuck::cast_slice_mut(&mut nolse_vals))?;
        eng.scratch.topk_lse.as_ref().unwrap().copy_to_host(bytemuck::cast_slice_mut(&mut untouched_lse))?;
        ensure!(
            nolse_ids == gpu_ids && nolse_vals == gpu_vals && untouched_lse == sentinel_lse,
            "need_lse=false parity/untouched check failed!"
        );
        println!("  LOGIT_TOPK_NO_LSE_PARITY: exact bit-match & LSE sentinel untouched [PASS]");

        // Verify P0-3 deterministic tie-overflow (>1000 ties at threshold) in stage1+stage2!
        let mut tie_raw = vec![f16::from_f32(-5.0).to_bits(); n_vocab];
        let mut expected_ties = Vec::with_capacity(MAX_TOPK);
        let tie_hi = f16::from_f32(3.5).to_bits();
        for k in 0..1200usize {
            // Spread across one chunk AND multiple chunks (idx 100..1300)
            let idx = 100 + k;
            tie_raw[idx] = tie_hi;
            if expected_ties.len() < MAX_TOPK {
                expected_ties.push(idx as i32);
            }
        }
        eng.scratch.logits_raw.copy_from_host(bytemuck::cast_slice(&tie_raw))?;
        unsafe {
            glimmer_logit_softcap_topk(
                eng.scratch.logits_raw.ptr,
                eng.scratch.topk_tmp_ids.as_mut_ptr(),
                eng.scratch.topk_tmp_vals.as_mut_ptr(),
                eng.scratch.topk_lse_tmp_max.as_ref().unwrap().as_mut_ptr(),
                eng.scratch.topk_lse_tmp_sum.as_ref().unwrap().as_mut_ptr(),
                eng.scratch.topk_ids.as_mut_ptr(),
                eng.scratch.topk_vals.as_mut_ptr(),
                eng.scratch.topk_lse.as_ref().unwrap().as_mut_ptr(),
                1,
                n_vocab as i32,
                MAX_TOPK as i32,
                logit_scale,
                softcap,
                stream.raw,
            );
        }
        stream.sync()?;
        let mut tie_ids = vec![0i32; MAX_TOPK];
        eng.scratch.topk_ids.copy_to_host(bytemuck::cast_slice_mut(&mut tie_ids))?;
        ensure!(
            tie_ids == expected_ties,
            "P0-3 tie-overflow (>1000 ties) failed deterministic smallest-id order: got {:?} vs {:?}",
            &tie_ids[..8],
            &expected_ties[..8]
        );
        println!("  LOGIT_TOPK_TIE_OVERFLOW (1200 ties): deterministic smallest-64 IDs [PASS]");
    }

    // 4C. Test SWA Non-Monotonic ZE Tree Parity (P1-1/P2-1) + B5 Fused Combine+Gate+Q8 Parity
    {
        let swa_lidx = 0usize;
        let swa_nlayers = eng.kv.n_swa_layers;
        let swa_slot = 0i32;
        let base_kv = 2084usize;
        let m_tree = 16usize;
        let total_kv = base_kv + m_tree; // 2100 > GL_SWA_WINDOW (2048)
        let kq_scale = 1.0f32 / 128.0f32.sqrt();
        let (l0_qn_ptr, l0_kn_ptr) = match &eng.backend {
            ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
            ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        };
        let ptbl = [0i32; 32];
        eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&ptbl))?;

        // Fill SWA positions 0..2084 linearly
        let chunk_sz = 256usize.min(eng.scratch.max_batch);
        let mut p = 0usize;
        while p < base_kv {
            let cnt = (base_kv - p).min(chunk_sz);
            let mut qkvg_h = vec![0u16; cnt * 8704];
            for v in qkvg_h.iter_mut() {
                *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
            }
            let metas: Vec<TokenMeta> = (0..cnt)
                .map(|j| TokenMeta {
                    pos: (p + j) as i32,
                    kv_pos: (p + j) as i32,
                    kv_len: (p + j + 1) as i32,
                    page_off: 0,
                    swa_slot,
                    tree_base_kv: -1,
                    tree_mask: 0,
                })
                .collect();
            eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h))?;
            eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
            unsafe {
                glimmer_qk_norm_rope_kv_store(
                    eng.scratch.qkvg.ptr,
                    l0_qn_ptr,
                    l0_kn_ptr,
                    eng.scratch.meta_dev.ptr,
                    eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.q_buf.ptr,
                    eng.kv.swa_pool.ptr,
                    cnt as i32,
                    1,
                    swa_lidx as i32,
                    swa_nlayers as i32,
                    500000.0,
                    1e-5,
                    eng.kv.swa_q4(),
                    stream.raw,
                );
            }
            p += cnt;
        }

        // Non-monotonic ZE tree: node 8 has depth 3 (k_lo=40) while node 9 (also in 2nd SWA CTA q_beg=8!) has depth 1 (k_lo=38)
        let depths: [usize; 16] = [0, 1, 2, 3, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 2, 3];
        let mut masks = [0u64; 16];
        for i in 0..16usize {
            // Valid ancestor chains matching non-monotonic depths
            masks[i] = match depths[i] {
                0 => 1u64 << 0,
                1 => (1u64 << 0) | (1u64 << i),
                2 => (1u64 << 0) | (1u64 << 1) | (1u64 << i),
                _ => (1u64 << 0) | (1u64 << 1) | (1u64 << 2) | (1u64 << i),
            };
        }
        let mut qkvg_tree = vec![0u16; m_tree * 8704];
        for v in qkvg_tree.iter_mut() {
            *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
        }
        let tree_metas: Vec<TokenMeta> = (0..m_tree)
            .map(|i| TokenMeta {
                pos: (base_kv + depths[i]) as i32,
                kv_pos: (base_kv + i) as i32,
                kv_len: total_kv as i32,
                page_off: 0,
                swa_slot,
                tree_base_kv: base_kv as i32,
                tree_mask: masks[i],
            })
            .collect();
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_tree))?;
        eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&tree_metas))?;
        unsafe {
            glimmer_qk_norm_rope_kv_store(
                eng.scratch.qkvg.ptr,
                l0_qn_ptr,
                l0_kn_ptr,
                eng.scratch.meta_dev.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.q_buf.ptr,
                eng.kv.swa_pool.ptr,
                m_tree as i32,
                1,
                swa_lidx as i32,
                swa_nlayers as i32,
                500000.0,
                1e-5,
                eng.kv.swa_q4(),
                stream.raw,
            );
        }

        let out_tc = DevBuf::alloc(m_tree * 4096 * 2)?;
        let out_sh = DevBuf::alloc(m_tree * 4096 * 2)?;
        unsafe {
            glimmer_paged_attn(
                eng.scratch.q_buf.ptr,
                eng.kv.swa_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0, 0, 1,
                out_tc.ptr,
                m_tree as i32, total_kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                eng.kv.swa_q4(),
                stream.raw,
            );
            glimmer_paged_attn(
                eng.scratch.q_buf.ptr,
                eng.kv.swa_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0, 0, 16,
                out_sh.ptr,
                m_tree as i32, total_kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                eng.kv.swa_q4(),
                stream.raw,
            );
        }
        stream.sync()?;
        let mut tc_h = vec![0u16; m_tree * 4096];
        let mut sh_h = vec![0u16; m_tree * 4096];
        out_tc.copy_to_host(bytemuck::cast_slice_mut(&mut tc_h))?;
        out_sh.copy_to_host(bytemuck::cast_slice_mut(&mut sh_h))?;
        let tc_f: Vec<f32> = tc_h.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let sh_f: Vec<f32> = sh_h.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
        let (max_err, rel_l2) = check_finite_and_acc("SWA_TREE_NONMONOTONIC_PARITY", &sh_f, &tc_f, 1e-3, 5e-3)?;
        println!("  SWA_TREE_NONMONOTONIC_PARITY (M=16, kv=2100): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);

        // Verify B5 fused glimmer_paged_attn_gate_q8 vs separate glimmer_paged_attn + glimmer_attn_gate_to_q8
        let m_pad = m_tree.div_ceil(8) * 8;
        let nt = m_pad / 8;
        let ref_xq = DevBuf::alloc(16 * nt * 256 * 8)?;
        let ref_rat = DevBuf::alloc(16 * m_pad * 4)?;
        let ref_sc = DevBuf::alloc(m_pad * 4)?;
        let ref_sum = DevBuf::alloc(nt * 64 * 8)?;
        unsafe {
            glimmer_attn_gate_to_q8(
                out_sh.ptr,
                eng.scratch.qkvg.ptr,
                ref_xq.ptr,
                ref_rat.as_mut_ptr(),
                ref_sc.as_mut_ptr(),
                ref_sum.ptr,
                m_tree as i32,
                m_pad as i32,
                stream.raw,
            );
            glimmer_paged_attn_gate_q8(
                eng.scratch.q_buf.ptr,
                eng.kv.swa_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0, 0, 16,
                eng.scratch.attn_out.ptr,
                eng.scratch.qkvg.ptr,
                eng.scratch.act_xq.ptr,
                eng.scratch.act_ratios.as_mut_ptr(),
                eng.scratch.act_scales.as_mut_ptr(),
                eng.scratch.act_sums.ptr,
                m_tree as i32, m_pad as i32, total_kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                eng.kv.swa_q4(),
                stream.raw,
            );
        }
        stream.sync()?;
        let mut sc_ref = vec![0.0f32; m_pad];
        let mut sc_b5 = vec![0.0f32; m_pad];
        ref_sc.copy_to_host(bytemuck::cast_slice_mut(&mut sc_ref))?;
        eng.scratch.act_scales.copy_to_host(bytemuck::cast_slice_mut(&mut sc_b5))?;
        let mut xq_ref = vec![0i8; 16 * nt * 256 * 8];
        let mut xq_b5 = vec![0i8; 16 * nt * 256 * 8];
        ref_xq.copy_to_host(bytemuck::cast_slice_mut(&mut xq_ref))?;
        eng.scratch.act_xq.copy_to_host(bytemuck::cast_slice_mut(&mut xq_b5))?;
        let sc_err = sc_ref.iter().zip(sc_b5.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let q_max_diff = xq_ref.iter().zip(xq_b5.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        ensure!(sc_err <= 1e-4 && q_max_diff <= 2, "B5 gate+q8 parity failed: sc_err={} q_max_diff={}", sc_err, q_max_diff);
        println!("  B5_FUSED_COMBINE_GATE_Q8_PARITY: sc_err={:.2e} q_max_diff={} [PASS]", sc_err, q_max_diff);

        // Verify B5 QE fused glimmer_paged_attn_gate_qe vs separate glimmer_paged_attn + glimmer_attn_gate_to_qe
        unsafe {
            glimmer_attn_gate_to_qe(
                out_sh.ptr,
                eng.scratch.qkvg.ptr,
                ref_xq.ptr,
                ref_rat.ptr,
                ref_sc.as_mut_ptr(),
                m_tree as i32,
                m_pad as i32,
                std::ptr::null_mut(),
                stream.raw,
            );
            glimmer_paged_attn_gate_qe(
                eng.scratch.q_buf.ptr,
                eng.kv.swa_pool.ptr,
                eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.meta_dev.ptr,
                eng.scratch.part_o.as_mut_ptr(),
                eng.scratch.part_l.as_mut_ptr(),
                eng.scratch.fa8_scratch.ptr,
                0, 0, 16,
                eng.scratch.attn_out.ptr,
                eng.scratch.qkvg.ptr,
                eng.scratch.act_xq.ptr,
                eng.scratch.act_ratios.ptr,
                eng.scratch.act_scales.as_mut_ptr(),
                std::ptr::null_mut(),
                m_tree as i32, m_pad as i32, total_kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                eng.kv.swa_q4(),
                stream.raw,
            );
        }
        stream.sync()?;
        ref_sc.copy_to_host(bytemuck::cast_slice_mut(&mut sc_ref))?;
        eng.scratch.act_scales.copy_to_host(bytemuck::cast_slice_mut(&mut sc_b5))?;
        ref_xq.copy_to_host(bytemuck::cast_slice_mut(&mut xq_ref))?;
        eng.scratch.act_xq.copy_to_host(bytemuck::cast_slice_mut(&mut xq_b5))?;
        let qe_sc_err = sc_ref.iter().zip(sc_b5.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let qe_q_diff = xq_ref.iter().zip(xq_b5.iter()).map(|(&a, &b)| (a as i32 - b as i32).abs()).max().unwrap_or(0);
        ensure!(qe_sc_err <= 1e-4 && qe_q_diff <= 2, "B5 gate+qe parity failed: sc_err={} q_max_diff={}", qe_sc_err, qe_q_diff);
        println!("  B5_FUSED_COMBINE_GATE_QE_PARITY: sc_err={:.2e} q_max_diff={} [PASS]", qe_sc_err, qe_q_diff);
    }

    // 4D. Test gqa16_prefill_v2 (SWA + short Global) and fa8_v2 (Global 4096 keys, M=128 & M=512 K-slice) vs splitkv_tc FP32 ref
    {
        let kq_scale = 1.0f32 / 128.0f32.sqrt();
        let (l0_qn_ptr, l0_kn_ptr) = match &eng.backend {
            ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
            ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        };
        // SWA gqa16_prefill_v2 (M=32, kv=256)
        {
            let m = 32usize;
            let kv = 256usize;
            let swa_lidx = 0usize;
            let swa_nlayers = eng.kv.n_swa_layers;
            let ptbl = [0i32; 32];
            eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&ptbl))?;
            let mut qkvg_h = vec![0u16; kv * 8704];
            for v in qkvg_h.iter_mut() {
                *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
            }
            let metas: Vec<TokenMeta> = (0..kv).map(|j| TokenMeta {
                pos: j as i32, kv_pos: j as i32, kv_len: (j + 1) as i32,
                page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
            }).collect();
            eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h))?;
            eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
            unsafe {
                glimmer_qk_norm_rope_kv_store(
                    eng.scratch.qkvg.ptr, l0_qn_ptr, l0_kn_ptr,
                    eng.scratch.meta_dev.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.q_buf.ptr, eng.kv.swa_pool.ptr,
                    kv as i32, 1, swa_lidx as i32, swa_nlayers as i32, 500000.0, 1e-5,
                    eng.kv.swa_q4(),
                    stream.raw,
                );
            }
            let q_tail = DevBuf::alloc(m * 4096 * 2)?;
            let tail_off = (kv - m) * 4096 * 2;
            unsafe {
                crate::cuda::cuda_check(
                    crate::cuda::cudaMemcpyAsync(q_tail.ptr, (eng.scratch.q_buf.ptr as *const u8).add(tail_off) as *const std::ffi::c_void, m * 4096 * 2, 3, stream.raw),
                    "copy swa q_tail",
                )?;
            }
            let meta_tail = DevBuf::from_slice(&metas[kv - m..])?;
            let out_v2 = DevBuf::alloc(m * 4096 * 2)?;
            let out_ref = DevBuf::alloc(m * 4096 * 2)?;
            unsafe {
                glimmer_paged_attn(
                    q_tail.ptr, eng.kv.swa_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(), meta_tail.ptr,
                    eng.scratch.part_o.as_mut_ptr(), eng.scratch.part_l.as_mut_ptr(), eng.scratch.fa8_scratch.ptr,
                    (kv - m) as i32, 1, 1, out_v2.ptr, m as i32, kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                    eng.kv.swa_q4(),
                    stream.raw,
                );
                glimmer_paged_attn(
                    q_tail.ptr, eng.kv.swa_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(), meta_tail.ptr,
                    eng.scratch.part_o.as_mut_ptr(), eng.scratch.part_l.as_mut_ptr(), eng.scratch.fa8_scratch.ptr,
                    0, 0, 1, out_ref.ptr, m as i32, kv as i32, 64, 1, swa_lidx as i32, swa_nlayers as i32, kq_scale,
                    eng.kv.swa_q4(),
                    stream.raw,
                );
            }
            stream.sync()?;
            let mut h_v2 = vec![0u16; m * 4096];
            let mut h_ref = vec![0u16; m * 4096];
            out_v2.copy_to_host(bytemuck::cast_slice_mut(&mut h_v2))?;
            out_ref.copy_to_host(bytemuck::cast_slice_mut(&mut h_ref))?;
            let f_v2: Vec<f32> = h_v2.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let f_ref: Vec<f32> = h_ref.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
            let (max_err, rel_l2) = check_finite_and_acc("PREFILL_V2_SWA", &f_v2, &f_ref, 5e-3, 1.5e-2)?;
            println!("  PREFILL_V2_SWA (M=32, kv=256): max_err={:.5} rel_l2={:.6} [PASS]", max_err, rel_l2);
        }
        // Global prefill_v2 (M=32, kv=256) + fa8_v2 (M=128 & M=512, kv=4096)
        {
            let kv = 4096usize;
            let n_pages = kv / KV_GLOBAL_PAGE;
            let pages = eng.kv.alloc_pages(n_pages)?;
            eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&pages))?;
            let glb_lidx = 0usize;
            let glb_nlayers = eng.kv.n_global_layers;
            let mut all_q = vec![0u16; kv * 4096];
            let mut all_metas = Vec::with_capacity(kv);
            let mut p = 0usize;
            while p < kv {
                let cnt = (kv - p).min(eng.scratch.max_batch);
                let mut qkvg_h = vec![0u16; cnt * 8704];
                for v in qkvg_h.iter_mut() {
                    *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
                }
                let metas: Vec<TokenMeta> = (0..cnt).map(|j| TokenMeta {
                    pos: (p + j) as i32, kv_pos: (p + j) as i32, kv_len: (p + j + 1) as i32,
                    page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
                }).collect();
                all_metas.extend_from_slice(&metas);
                eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h))?;
                eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
                unsafe {
                    glimmer_qk_norm_rope_kv_store(
                        eng.scratch.qkvg.ptr, l0_qn_ptr, l0_kn_ptr,
                        eng.scratch.meta_dev.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                        eng.scratch.q_buf.ptr, eng.kv.global_pool.ptr,
                        cnt as i32, 0, glb_lidx as i32, glb_nlayers as i32, 500000.0, 1e-5,
                        eng.kv.swa_q4(),
                        stream.raw,
                    );
                }
                stream.sync()?;
                eng.scratch.q_buf.copy_to_host(bytemuck::cast_slice_mut(&mut all_q[p * 4096..(p + cnt) * 4096]))?;
                p += cnt;
            }
            for &m in &[32usize, 128, 512] {
                if m > eng.scratch.max_batch { continue; }
                let kv_check = if m == 32 { 256 } else { kv };
                let start = kv_check - m;
                let q_sub = DevBuf::from_slice(&all_q[start * 4096..kv_check * 4096])?;
                let meta_sub = DevBuf::from_slice(&all_metas[start..kv_check])?;
                let out_v2 = DevBuf::alloc(m * 4096 * 2)?;
                let out_ref = DevBuf::alloc(m * 4096 * 2)?;
                unsafe {
                    glimmer_paged_attn(
                        q_sub.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(), meta_sub.ptr,
                        eng.scratch.part_o.as_mut_ptr(), eng.scratch.part_l.as_mut_ptr(), eng.scratch.fa8_scratch.ptr,
                        0, 1, 1, out_v2.ptr, m as i32, kv_check as i32, 64, 0, glb_lidx as i32, glb_nlayers as i32, kq_scale,
                        eng.kv.swa_q4(),
                        stream.raw,
                    );
                    glimmer_paged_attn(
                        q_sub.ptr, eng.kv.global_pool.ptr, eng.scratch.page_tbl_dev.as_ptr(), meta_sub.ptr,
                        eng.scratch.part_o.as_mut_ptr(), eng.scratch.part_l.as_mut_ptr(), eng.scratch.fa8_scratch.ptr,
                        0, 0, 1, out_ref.ptr, m as i32, kv_check as i32, 64, 0, glb_lidx as i32, glb_nlayers as i32, kq_scale,
                        eng.kv.swa_q4(),
                        stream.raw,
                    );
                }
                stream.sync()?;
                let mut h_v2 = vec![0u16; m * 4096];
                let mut h_ref = vec![0u16; m * 4096];
                out_v2.copy_to_host(bytemuck::cast_slice_mut(&mut h_v2))?;
                out_ref.copy_to_host(bytemuck::cast_slice_mut(&mut h_ref))?;
                let f_v2: Vec<f32> = h_v2.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let f_ref: Vec<f32> = h_ref.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
                let (max_err, rel_l2) = check_finite_and_acc(&format!("ATTN_V2_GLB M={} kv={}", m, kv_check), &f_v2, &f_ref, 0.03, 0.05)?;
                println!("  ATTN_V2_GLB (M={:3}, kv={:4}): max_err={:.5} rel_l2={:.6} [PASS]", m, kv_check, max_err, rel_l2);
            }
            eng.kv.free_page_list(&pages);
        }
    }

    // 4E. 2-CTA/SM global-i8 M=48/64 parity: 8 sequences, kv=512 each.
    {
        let kv_len = 512usize;
        let pages_per_seq = kv_len / KV_GLOBAL_PAGE;
        let pages = eng.kv.alloc_pages(8 * pages_per_seq)?;
        eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&pages))?;
        let (l0_qn_ptr, l0_kn_ptr) = match &eng.backend {
            ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
            ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        };
        let mut q_seqs = Vec::with_capacity(8);
        for s in 0..8usize {
            let poff = (s * pages_per_seq) as i32;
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
                        page_off: poff,
                        swa_slot: s as i32,
                        tree_base_kv: -1,
                        tree_mask: 0,
                    })
                    .collect();
                eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h))?;
                eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas))?;
                unsafe {
                    glimmer_qk_norm_rope_kv_store(
                        eng.scratch.qkvg.ptr,
                        l0_qn_ptr,
                        l0_kn_ptr,
                        eng.scratch.meta_dev.ptr,
                        eng.scratch.page_tbl_dev.as_ptr(),
                        eng.scratch.q_buf.ptr,
                        eng.kv.global_pool.ptr,
                        cnt as i32,
                        0,
                        0,
                        eng.kv.n_global_layers as i32,
                        500000.0,
                        1e-5,
                        eng.kv.swa_q4(),
                        eng.stream.raw,
                    );
                }
                eng.stream.sync()?;
                eng.scratch.q_buf.copy_to_host(bytemuck::cast_slice_mut(&mut all_q[p * 4096..(p + cnt) * 4096]))?;
                p += cnt;
            }
            q_seqs.push(all_q);
        }
        eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(&pages))?;
        global_i8_48k_2cta_case(eng, &q_seqs, &[4, 5, 6, 7, 8, 6, 6, 6], kv_len, -8, "GLOBAL_I8_2CTA_M48")?;
        global_i8_48k_2cta_case(eng, &q_seqs, &[8; 8], kv_len, 8, "GLOBAL_I8_2CTA_M64")?;
        eng.kv.free_page_list(&pages);
    }

    Ok(())
}
