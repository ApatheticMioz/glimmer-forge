//! T=0 terminal-chunk dirty-scratch determinism selftest.
//!
//! Runs the exact small terminal-chunk attention shapes (M=7 shared-KV
//! fast12/SWA, M=23 causal prefill_v2, M=128 fa8 all-split) repeatedly with
//! `part_o`/`part_l`/`fa8_scratch`/`taps_buf`/`meta_dev` poisoned to 0xA5
//! before every call, and requires bit-identical half output across 50
//! iterations. Exercises the fa8 split-K acquire/`__ldcg` reduction and any
//! stale-scratch read on the token-0 path without needing a live server.

use crate::cuda::{cudaMemsetAsync, DevBuf};
use crate::engine::{GlimmerEngine, ModelBackend, KV_GLOBAL_PAGE};
use crate::ffi::*;
use anyhow::{ensure, Result};
use half::f16;

const ITERS: usize = 50;
const KV: usize = 512;

fn write_kv(eng: &mut GlimmerEngine, qkvg_h: &[u16], metas: &[TokenMeta], is_swa: i32, pages: &[i32]) -> Result<()> {
    let (l0_qn_ptr, l0_kn_ptr) = match &eng.backend {
        ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
    };
    let max_batch = eng.scratch.max_batch;
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(pages))?;
    let mut p = 0usize;
    while p < KV {
        let cnt = (KV - p).min(max_batch);
        eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h[p * 8704..(p + cnt) * 8704]))?;
        eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas[p..p + cnt]))?;
        let (pool, layers, lidx) = if is_swa != 0 {
            (eng.kv.swa_pool.ptr, eng.kv.n_swa_layers, 0usize)
        } else {
            (eng.kv.global_pool.ptr, eng.kv.n_global_layers, 0usize)
        };
        unsafe {
            glimmer_qk_norm_rope_kv_store(
                eng.scratch.qkvg.ptr, l0_qn_ptr, l0_kn_ptr,
                eng.scratch.meta_dev.ptr, eng.scratch.page_tbl_dev.as_ptr(),
                eng.scratch.q_buf.ptr, pool,
                cnt as i32, is_swa, lidx as i32, layers as i32, 500000.0, 1e-5,
                eng.kv.swa_q4(), eng.stream.raw,
            );
        }
        eng.stream.sync()?;
        p += cnt;
    }
    Ok(())
}

fn tail_q(eng: &mut GlimmerEngine, qkvg_h: &[u16], metas: &[TokenMeta], m: usize, is_swa: i32, pages: &[i32]) -> Result<Vec<u16>> {
    let start = KV - m;
    let (l0_qn_ptr, l0_kn_ptr) = match &eng.backend {
        ModelBackend::Q4Tc(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
        ModelBackend::MixedIq(w) => (w.layers[0].q_norm.as_ptr(), w.layers[0].k_norm.as_ptr()),
    };
    eng.scratch.page_tbl_dev.copy_from_host(bytemuck::cast_slice(pages))?;
    eng.scratch.qkvg.copy_from_host(bytemuck::cast_slice(&qkvg_h[start * 8704..KV * 8704]))?;
    eng.scratch.meta_dev.copy_from_host(bytemuck::cast_slice(&metas[start..]))?;
    let (pool, layers) = if is_swa != 0 {
        (eng.kv.swa_pool.ptr, eng.kv.n_swa_layers)
    } else {
        (eng.kv.global_pool.ptr, eng.kv.n_global_layers)
    };
    unsafe {
        glimmer_qk_norm_rope_kv_store(
            eng.scratch.qkvg.ptr, l0_qn_ptr, l0_kn_ptr,
            eng.scratch.meta_dev.ptr, eng.scratch.page_tbl_dev.as_ptr(),
            eng.scratch.q_buf.ptr, pool,
            m as i32, is_swa, 0, layers as i32, 500000.0, 1e-5,
            eng.kv.swa_q4(), eng.stream.raw,
        );
    }
    eng.stream.sync()?;
    let mut q_h = vec![0u16; m * 4096];
    eng.scratch.q_buf.copy_to_host(bytemuck::cast_slice_mut(&mut q_h))?;
    Ok(q_h)
}

pub fn run_t0_dirty_section(eng: &mut GlimmerEngine, next_u32: &mut dyn FnMut() -> u32) -> Result<()> {
    let kq_scale = 1.0f32 / 128.0f32.sqrt();
    let pages = eng.kv.alloc_pages(KV / KV_GLOBAL_PAGE)?;
    let mut qkvg_h = vec![0u16; KV * 8704];
    for v in qkvg_h.iter_mut() {
        *v = f16::from_f32(((next_u32() % 1000) as f32 / 500.0) - 1.0).to_bits();
    }
    let metas: Vec<TokenMeta> = (0..KV).map(|j| TokenMeta {
        pos: j as i32, kv_pos: j as i32, kv_len: (j + 1) as i32,
        page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
    }).collect();
    write_kv(eng, &qkvg_h, &metas, 0, &pages)?;
    write_kv(eng, &qkvg_h, &metas, 1, &pages)?;

    // (label, is_swa, is_causal_prefill, kv_group_size, m)
    let shapes: [(&str, i32, i32, i32, usize); 5] = [
        ("T0_DIRTY_GLOBAL_FAST12_M7", 0, 0, 7, 7),
        ("T0_DIRTY_GLOBAL_PREFILL_V2_M23", 0, 1, 1, 23),
        ("T0_DIRTY_GLOBAL_FA8_SPLIT_M128", 0, 1, 1, 128),
        ("T0_DIRTY_SWA_SHARED_M7", 1, 0, 7, 7),
        ("T0_DIRTY_SWA_PREFILL_V2_M23", 1, 1, 1, 23),
    ];
    for &(label, is_swa, is_causal_prefill, kv_group_size, m) in &shapes {
        if m > eng.scratch.max_batch {
            ensure!(false, "{}: selftest requires max_batch >= {}", label, m);
        }
        let start = KV - m;
        let q_h = tail_q(eng, &qkvg_h, &metas, m, is_swa, &pages)?;
        let q_dev = DevBuf::from_slice(&q_h)?;
        let out_dev = DevBuf::alloc(m * 4096 * 2)?;
        let mut first: Option<Vec<u16>> = None;
        for it in 0..ITERS {
            eng.scratch.poison_attention_scratch_async(eng.stream.raw, 0xA5)?;
            // Poison trailing meta rows M.. to catch reads past the real rows.
            let meta_bytes = eng.scratch.meta_dev.bytes;
            unsafe {
                crate::cuda::cuda_check(
                    cudaMemsetAsync(eng.scratch.meta_dev.ptr, 0xA5, meta_bytes, eng.stream.raw),
                    "poison meta_dev",
                )?;
            }
            eng.scratch.meta_dev.copy_from_host_async(
                bytemuck::cast_slice(&metas[start..KV]), eng.stream.raw)?;
            let (pool, layers) = if is_swa != 0 {
                (eng.kv.swa_pool.ptr, eng.kv.n_swa_layers)
            } else {
                (eng.kv.global_pool.ptr, eng.kv.n_global_layers)
            };
            // Global causal prefill uses the sequence page_off (0); SWA
            // causal prefill passes stage_pos0 = first row's kv_pos.
            let page_off = if is_swa != 0 && is_causal_prefill != 0 { start as i32 } else { 0 };
            unsafe {
                glimmer_paged_attn(
                    q_dev.ptr, pool, eng.scratch.page_tbl_dev.as_ptr(),
                    eng.scratch.meta_dev.ptr,
                    eng.scratch.part_o.as_mut_ptr(), eng.scratch.part_l.as_mut_ptr(),
                    eng.scratch.fa8_scratch.ptr,
                    page_off, is_causal_prefill, kv_group_size,
                    out_dev.ptr, m as i32, KV as i32, 64,
                    is_swa, 0, layers as i32, kq_scale,
                    eng.kv.swa_q4(), eng.stream.raw,
                );
            }
            eng.stream.sync()?;
            let mut h_out = vec![0u16; m * 4096];
            out_dev.copy_to_host(bytemuck::cast_slice_mut(&mut h_out))?;
            if h_out.iter().any(|&b| !f16::from_bits(b).to_f32().is_finite()) {
                ensure!(false, "{} iter {}: non-finite attention output", label, it);
            }
            match &first {
                None => first = Some(h_out),
                Some(f) => {
                    let diff = f.iter().zip(h_out.iter()).position(|(a, b)| a != b);
                    ensure!(
                        diff.is_none(),
                        "{} iter {}: dirty-scratch output differs from iter 0 at half index {:?}",
                        label, it, diff
                    );
                }
            }
        }
        println!("  {} (M={}, kv={}): {}x dirty-scratch bit-exact [PASS]", label, m, KV, ITERS);
    }

    // Full forward_step_mixed_with_lse top-k bit determinism on terminal
    // chunk shapes M=7 and M=23 after dirtying attention/GEMM staging scratch
    // before every iteration (kv=160, real model weights).
    let prompt_len = 160usize;
    let tokens: Vec<i32> = (0..prompt_len).map(|i| (100 + (i * 37) % 4000) as i32).collect();
    let full_meta: Vec<TokenMeta> = (0..prompt_len).map(|j| TokenMeta {
        pos: j as i32, kv_pos: j as i32, kv_len: (j + 1) as i32,
        page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
    }).collect();
    let _ = eng.forward_step_mixed_with_lse(
        &tokens, &full_meta, &pages, prompt_len, 1, false, false, None, false,
    )?;
    eng.stream.sync()?;
    for m in [7usize, 23usize] {
        let start = prompt_len - m;
        let tkt = &tokens[start..];
        let metat = &full_meta[start..];
        let mut first: Option<(Vec<i32>, Vec<u32>)> = None;
        for it in 0..ITERS {
            eng.scratch.poison_attention_scratch_async(eng.stream.raw, 0xA5)?;
            let (ti, tv) = eng.forward_step_mixed_with_lse(
                tkt, metat, &pages, prompt_len, 1, false, false, None, false,
            )?;
            let bits: Vec<u32> = tv.iter().map(|v| v.to_bits()).collect();
            ensure!(tv.iter().all(|v| v.is_finite()), "T0_DIRTY_FWD_M{} iter {}: non-finite logits", m, it);
            match &first {
                None => first = Some((ti, bits)),
                Some((fids, fbits)) => {
                    ensure!(
                        *fids == ti && *fbits == bits,
                        "T0_DIRTY_FWD_M{} iter {}: top-k bits differ from iter 0 (ids_eq={})",
                        m, it, *fids == ti
                    );
                }
            }
        }
        println!("  T0_DIRTY_FWD_TOPK_M{} (forward_step, kv={}): {}x dirty-scratch top-k bit-exact [PASS]", m, prompt_len, ITERS);
    }
    eng.kv.free_page_list(&pages);
    Ok(())
}
