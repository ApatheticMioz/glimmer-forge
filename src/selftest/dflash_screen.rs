//! Real-weight IQ3_S DFlash 1-bit `lm_head` screen parity & recall.
//!
//! Exercises the production `IQ3_S` path end to end on the loaded
//! `MixedIq` `output.weight`: `glimmer_dflash_screen_pack_iq3s` once,
//! then `glimmer_dflash_screen_forward_iq3s` with the production
//! `c_per_warp = 1` (`dflash/graph.rs`, kept at 1 until a top-16 recall
//! A/B proves 2) and the production `SCREEN_DENSE_VOCAB = 8192` dense
//! prefix. The reference is a full-vocabulary `glimmer_iq_qe_matmul`
//! over the same `f16` activations, so both checks use the real slab
//! bytes, not a synthetic fixture:
//!
//! * Rescored parity: Stage 2 (`screen_head.cu`, `dflash_screen_rescore_iq3s_kernel`)
//!   is an exact FP32 dot over the `f16` activation. The only error
//!   versus the full IQ-QE logits is therefore IQ-QE's global int8
//!   activation quantisation plus the `f16` output rounding -- the same
//!   error source bounded by `gemm_iq`'s IQ-QE check (`rel_l2 <= 0.02`,
//!   `max_err <= peak * 0.025` or 1.5), reused here verbatim.
//! * Top-K recall: the full top-16 per row versus the screen's merged
//!   top-16 (dense top-16 from the full logits + screened tail).
//!   `c_per_warp = 1` keeps only `V_CAND = 1024` candidates from the
//!   ~194k tail, so 100% top-16 recall is not expected; the floors
//!   below catch pack/forward wiring breakage (random candidates would
//!   score ~0.5% candidate recall) while the measured values are
//!   printed for tightening on GPU.
//!
//! Skips cleanly (no failure) unless the loaded backend is `MixedIq`
//! with an `IQ3_S` `output.weight` at `n_embd = 6656` and
//! `n_vocab % 16 == 0` (the screen's tile layout assumes a full last
//! tile and the rescore kernel indexes `vid` directly). Q4Tc, IQ4_XS,
//! and every other quant therefore pass through untouched.

use super::check_finite_and_acc;
use crate::cuda::DevBuf;
use crate::dflash::DF_TOP_K;
use crate::engine::{GlimmerEngine, ModelBackend};
use crate::ffi::*;
use crate::iq::BlockKind;
use anyhow::{ensure, Result};
use half::f16;
use std::collections::HashSet;

const N_EMBD: usize = 6656;
/// Mirrors `dflash/graph.rs:SCREEN_DENSE_VOCAB` (private there).
const SCREEN_DENSE_VOCAB: usize = 8192;
/// Production IQ3_S setting (`dflash/graph.rs`): `V_CAND = 1024`.
const C_PER_WARP: i32 = 1;
/// `SC_N_CTA * SC_WARPS * C_PER_WARP` (`cuda/dflash/screen_head.cu:18`).
const V_CAND: usize = 1024;
/// `>= 5` so the reference uses IQ-QE, matching the graph's dense
/// path; `<= SC_MAX_ROWS` (128) and a multiple of the QE `m_pad` step.
const OUT_ROWS: usize = 8;
/// Smoke floors only (see header): candidate recall is over full
/// top-16 ids `>= SCREEN_DENSE_VOCAB`, output recall over all 16.
const CAND_RECALL_FLOOR: f64 = 0.30;
const OUTPUT_RECALL_FLOOR: f64 = 0.15;

fn fetch<T: bytemuck::Pod>(dev: &DevBuf, n: usize) -> Result<Vec<T>> {
    let mut out: Vec<T> = (0..n).map(|_| T::zeroed()).collect();
    dev.copy_to_host(bytemuck::cast_slice_mut(&mut out))?;
    Ok(out)
}

/// Top-`k` ids by value descending, ties to the lower id, mirroring
/// the screen's `sc_make_key` (`(ordered value, ~id)`).
fn top_k_ids(vals: &[f32], k: usize) -> Vec<i32> {
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    idx.sort_by(|&a, &b| vals[b].total_cmp(&vals[a]).then(a.cmp(&b)));
    idx.into_iter().take(k).map(|i| i as i32).collect()
}

fn top_k_with_vals(vals: &[f32], k: usize) -> (Vec<i32>, Vec<f32>) {
    let ids = top_k_ids(vals, k);
    let vals_out = ids.iter().map(|&id| vals[id as usize]).collect();
    (ids, vals_out)
}

pub(crate) fn run_dflash_screen_section(
    eng: &mut GlimmerEngine,
    next_u32: &mut dyn FnMut() -> u32,
) -> Result<()> {
    let ModelBackend::MixedIq(w) = &eng.backend else {
        println!("  DFLASH_SCREEN_IQ3S: skipping (not a MixedIq backend)");
        return Ok(());
    };
    if w.output.kind != BlockKind::Iq3S
        || w.output.cols != N_EMBD
        || w.cfg.n_embd != N_EMBD
        || w.output.rows < SCREEN_DENSE_VOCAB
        || w.cfg.n_vocab % 16 != 0
    {
        println!(
            "  DFLASH_SCREEN_IQ3S: skipping (output kind={:?} cols={} rows={} n_embd={} n_vocab={})",
            w.output.kind,
            w.output.cols,
            w.output.rows,
            w.cfg.n_embd,
            w.cfg.n_vocab
        );
        return Ok(());
    }
    let n_vocab = w.cfg.n_vocab;
    ensure!(
        w.output.rows == n_vocab,
        "IQ3_S screen selftest: output rows {} != n_vocab {}",
        w.output.rows,
        n_vocab
    );
    let stream = &eng.stream;
    let m_pad = OUT_ROWS.div_ceil(8) * 8;

    let h_host: Vec<u16> = (0..OUT_ROWS * N_EMBD)
        .map(|_| f16::from_f32(((next_u32() % 2000) as f32 / 1000.0) - 1.0).to_bits())
        .collect();
    let h_dev = DevBuf::from_slice(&h_host)?;

    // Full-vocabulary IQ-QE reference on the same f16 activations.
    let qe_xq_dev = DevBuf::alloc(m_pad * N_EMBD)?;
    let qe_xs8_dev = DevBuf::alloc((N_EMBD / 256) * m_pad * 64)?;
    let qe_sx_dev = DevBuf::alloc(m_pad * 4)?;
    let y_dev = DevBuf::alloc(OUT_ROWS * n_vocab * 2)?;
    unsafe {
        glimmer_iq_qe_quant_half(
            h_dev.ptr,
            qe_xq_dev.ptr,
            qe_xs8_dev.ptr,
            qe_sx_dev.as_mut_ptr(),
            OUT_ROWS as i32,
            N_EMBD as i32,
            m_pad as i32,
            stream.raw,
        );
        glimmer_iq_qe_matmul(
            w.output.data.ptr,
            w.output.kind as i32,
            qe_xq_dev.ptr,
            qe_xs8_dev.ptr,
            qe_sx_dev.as_ptr(),
            y_dev.ptr,
            n_vocab as i32,
            N_EMBD as i32,
            OUT_ROWS as i32,
            m_pad as i32,
            n_vocab as i32,
            stream.raw,
        );
    }
    stream.sync()?;
    let y_host = fetch::<u16>(&y_dev, OUT_ROWS * n_vocab)?;
    let full_logits: Vec<f32> = y_host.iter().map(|&b| f16::from_bits(b).to_f32()).collect();
    ensure!(
        full_logits.iter().all(|v| v.is_finite()),
        "IQ3_S screen selftest: non-finite full IQ-QE logit"
    );

    // Dense top-16 over the first SCREEN_DENSE_VOCAB ids, taken from
    // the full logits so the screen's merge is tested independently
    // of any dense GEMM/top-k kernel.
    let mut dense_ids = Vec::with_capacity(OUT_ROWS * DF_TOP_K);
    let mut dense_vals = Vec::with_capacity(OUT_ROWS * DF_TOP_K);
    for row in 0..OUT_ROWS {
        let (ids, vals) = top_k_with_vals(&full_logits[row * n_vocab..row * n_vocab + SCREEN_DENSE_VOCAB], DF_TOP_K);
        dense_ids.extend(ids);
        dense_vals.extend(vals);
    }
    let dense_ids_dev = DevBuf::from_slice(&dense_ids)?;
    let dense_vals_dev = DevBuf::from_slice(&dense_vals)?;

    // 1-bit screen pack + forward, production buffer shapes.
    let n_vtiles = n_vocab.div_ceil(16);
    let w_sign = DevBuf::alloc(n_vtiles * 26 * 32 * 16)?;
    let row_scale = DevBuf::alloc(n_vocab * 4)?;
    let col_abs = DevBuf::alloc(N_EMBD * 4)?;
    row_scale.copy_from_host(&vec![0u8; n_vocab * 4])?;
    col_abs.copy_from_host(&vec![0u8; N_EMBD * 4])?;
    let h_bits = DevBuf::alloc(3 * 16 * 26 * 32 * 8)?;
    let h_alpha = DevBuf::alloc(3 * 128 * 4)?;
    let cand_ids_dev = DevBuf::alloc(OUT_ROWS * V_CAND * 4)?;
    let cand_vals_dev = DevBuf::alloc(OUT_ROWS * V_CAND * 4)?;
    let topk_ids_dev = DevBuf::alloc(OUT_ROWS * DF_TOP_K * 4)?;
    let topk_vals_dev = DevBuf::alloc(OUT_ROWS * DF_TOP_K * 4)?;
    unsafe {
        glimmer_dflash_screen_pack_iq3s(
            w.output.data.ptr,
            w_sign.ptr,
            row_scale.as_mut_ptr(),
            col_abs.as_mut_ptr(),
            n_vocab as i32,
            stream.raw,
        );
        glimmer_dflash_screen_forward_iq3s(
            w_sign.ptr,
            row_scale.as_ptr(),
            col_abs.as_ptr(),
            w.output.data.ptr,
            h_dev.ptr,
            h_bits.ptr,
            h_alpha.as_mut_ptr(),
            cand_ids_dev.as_mut_ptr(),
            cand_vals_dev.as_mut_ptr(),
            dense_ids_dev.as_ptr(),
            dense_vals_dev.as_ptr(),
            topk_ids_dev.as_mut_ptr(),
            topk_vals_dev.as_mut_ptr(),
            OUT_ROWS as i32,
            n_vocab as i32,
            SCREEN_DENSE_VOCAB as i32,
            C_PER_WARP,
            stream.raw,
        );
    }
    stream.sync()?;
    let cand_ids = fetch::<i32>(&cand_ids_dev, OUT_ROWS * V_CAND)?;
    let cand_vals = fetch::<f32>(&cand_vals_dev, OUT_ROWS * V_CAND)?;
    let topk_ids = fetch::<i32>(&topk_ids_dev, OUT_ROWS * DF_TOP_K)?;
    let topk_vals = fetch::<f32>(&topk_vals_dev, OUT_ROWS * DF_TOP_K)?;

    // Candidate bounds + finiteness: Stage 1 starts at
    // `first_tile = n_dense / 16`, so no dense id may reappear.
    for (i, (&id, &v)) in cand_ids.iter().zip(&cand_vals).enumerate() {
        ensure!(
            (SCREEN_DENSE_VOCAB as i32..n_vocab as i32).contains(&id),
            "DFLASH_SCREEN_IQ3S: candidate {i} id {id} outside [{SCREEN_DENSE_VOCAB}, {n_vocab})"
        );
        ensure!(
            v.is_finite(),
            "DFLASH_SCREEN_IQ3S: candidate {i} (id {id}) has non-finite rescored logit {v}"
        );
    }

    // Rescored parity versus the full IQ-QE logits at the same ids.
    let mut got = Vec::with_capacity(OUT_ROWS * V_CAND);
    let mut ref_vals = Vec::with_capacity(OUT_ROWS * V_CAND);
    for (row, (&id, &v)) in cand_ids.iter().zip(&cand_vals).enumerate() {
        let r = row / V_CAND;
        got.push(v);
        ref_vals.push(full_logits[r * n_vocab + id as usize]);
    }
    let peak = ref_vals.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let (max_err, rel_l2) = check_finite_and_acc(
        "DFLASH_SCREEN_IQ3S_RESCOR",
        &got,
        &ref_vals,
        0.02,
        (peak * 0.025).max(1.5),
    )?;
    println!(
        "  DFLASH_SCREEN_IQ3S_RESCOR: {max_err:.4} max_err rel_l2={rel_l2:.5} over {} candidates [PASS]",
        got.len()
    );

    // Top-K recall versus the full IQ-QE top-16.
    let mut cand_hits = 0usize;
    let mut cand_denom = 0usize;
    let mut output_hits = 0usize;
    for row in 0..OUT_ROWS {
        let full_top = top_k_ids(&full_logits[row * n_vocab..(row + 1) * n_vocab], DF_TOP_K);
        let screen_top = &topk_ids[row * DF_TOP_K..(row + 1) * DF_TOP_K];
        let screen_vals = &topk_vals[row * DF_TOP_K..(row + 1) * DF_TOP_K];
        ensure!(
            screen_vals.iter().all(|v| v.is_finite()),
            "DFLASH_SCREEN_IQ3S: row {row} top-{DF_TOP_K} has a non-finite logit"
        );
        ensure!(
            screen_vals.windows(2).all(|w| w[0] >= w[1]),
            "DFLASH_SCREEN_IQ3S: row {row} top-{DF_TOP_K} logits not descending: {screen_vals:?}"
        );
        ensure!(
            HashSet::<i32>::from_iter(screen_top.iter().copied()).len() == DF_TOP_K,
            "DFLASH_SCREEN_IQ3S: row {row} top-{DF_TOP_K} has duplicate ids: {screen_top:?}"
        );
        ensure!(
            screen_top.iter().any(|id| full_top.contains(id)),
            "DFLASH_SCREEN_IQ3S: row {row} screen top-{DF_TOP_K} disjoint from full top-{DF_TOP_K}"
        );
        let cand_set: HashSet<i32> = cand_ids[row * V_CAND..(row + 1) * V_CAND]
            .iter()
            .copied()
            .collect();
        for &id in &full_top {
            if id as usize >= SCREEN_DENSE_VOCAB {
                cand_denom += 1;
                cand_hits += usize::from(cand_set.contains(&id));
            }
        }
        output_hits += full_top.iter().filter(|id| screen_top.contains(id)).count();
    }
    ensure!(cand_denom > 0, "DFLASH_SCREEN_IQ3S: no tail id in full top-{DF_TOP_K} to test candidate recall");
    let cand_recall = cand_hits as f64 / cand_denom as f64;
    let output_recall = output_hits as f64 / (OUT_ROWS * DF_TOP_K) as f64;
    println!(
        "  DFLASH_SCREEN_IQ3S_RECALL: candidate {cand_hits}/{cand_denom} = {cand_recall:.3} (floor {CAND_RECALL_FLOOR}), \
         output {output_hits}/{} = {output_recall:.3} (floor {OUTPUT_RECALL_FLOOR})",
        OUT_ROWS * DF_TOP_K
    );
    ensure!(
        cand_recall >= CAND_RECALL_FLOOR,
        "DFLASH_SCREEN_IQ3S: candidate recall {cand_recall:.3} < floor {CAND_RECALL_FLOOR}"
    );
    ensure!(
        output_recall >= OUTPUT_RECALL_FLOOR,
        "DFLASH_SCREEN_IQ3S: top-{DF_TOP_K} recall {output_recall:.3} < floor {OUTPUT_RECALL_FLOOR}"
    );
    Ok(())
}
