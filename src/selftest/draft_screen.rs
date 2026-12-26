//! Screened DFlash-2 LM Head parity & recall self-test against full `w.output`.

use crate::cuda::DevBuf;
use crate::dflash::{DraftScreen, DF_TOP_K};
use crate::engine::{GlimmerEngine, ModelBackend, MAX_TOPK};
use crate::ffi::*;
use crate::weights::WeightMat;
use anyhow::{ensure, Result};
use std::collections::HashSet;

pub(crate) fn run_draft_screen_section(eng: &mut GlimmerEngine) -> Result<()> {
    let Some(screen) = DraftScreen::try_init(eng)? else {
        println!("  [DraftScreen] opt-in skipped (set GLIMMER_DRAFT_SCREEN=1 to test)");
        return Ok(());
    };
    let rows = 15usize;
    let out_pad = rows.div_ceil(8) * 8;
    let prompt_ids: [i32; 15] = [
        200000, 954, 7963, 323, 11698, 373, 1023, 412, 512, 623, 734, 845, 956, 1067, 1178,
    ];
    let pages = eng.kv.alloc_pages(2)?;
    let meta: Vec<TokenMeta> = (0..rows)
        .map(|i| TokenMeta {
            pos: i as i32,
            kv_pos: i as i32,
            kv_len: (i + 1) as i32,
            page_off: 0,
            swa_slot: 0,
            tree_base_kv: -1,
            tree_mask: 0,
        })
        .collect();
    let _ = eng.forward_step(&prompt_ids, &meta, &pages, rows, 0, false)?;
    eng.kv.free_page_list(&pages);

    let h_norm = DevBuf::alloc(rows * 6656 * 2)?;
    let stream = eng.stream.raw;
    let rms_eps = eng.cfg().rms_eps;
    let out_norm_ptr = match &eng.backend {
        ModelBackend::Q4Tc(w) => w.output_norm.as_ptr(),
        ModelBackend::MixedIq(w) => w.output_norm.as_ptr(),
    };
    unsafe {
        glimmer_rmsnorm_f16(
            eng.scratch.residual.ptr,
            out_norm_ptr,
            h_norm.ptr,
            rows as i32,
            6656,
            rms_eps,
            stream,
        );
    }

    // Full reference LM head + top-16
    let ref_ids_dev = DevBuf::alloc(rows * DF_TOP_K * 4)?;
    let ref_vals_dev = DevBuf::alloc(rows * DF_TOP_K * 4)?;
    unsafe {
        match &eng.backend {
            ModelBackend::Q4Tc(w) => match &w.output {
                WeightMat::Qe(q) => {
                    glimmer_quant_half_to_qe(
                        h_norm.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.ptr,
                        eng.scratch.act_scales.as_mut_ptr(),
                        rows as i32,
                        6656,
                        out_pad as i32,
                        stream,
                    );
                    glimmer_q4tcqe_matmul(
                        q.w.ptr,
                        q.os.ptr,
                        q.grid.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.ptr,
                        eng.scratch.act_scales.as_ptr(),
                        eng.scratch.logits_raw.ptr,
                        rows as i32,
                        q.rows as i32,
                        q.cols as i32,
                        out_pad as i32,
                        stream,
                    );
                }
                WeightMat::Legacy(tc) => {
                    glimmer_quant_half_to_q8(
                        h_norm.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.as_mut_ptr(),
                        eng.scratch.act_scales.as_mut_ptr(),
                        eng.scratch.act_sums.ptr,
                        rows as i32,
                        6656,
                        1,
                        26,
                        out_pad as i32,
                        stream,
                    );
                    glimmer_q4tc_matmul(
                        tc.w.ptr,
                        tc.s.ptr,
                        tc.z.ptr,
                        eng.scratch.act_xq.ptr,
                        eng.scratch.act_ratios.as_ptr(),
                        eng.scratch.act_scales.as_ptr(),
                        eng.scratch.act_sums.ptr,
                        eng.scratch.logits_raw.ptr,
                        rows as i32,
                        tc.rows as i32,
                        tc.cols as i32,
                        tc.slabs as i32,
                        tc.groups_per_slab as i32,
                        out_pad as i32,
                        stream,
                    );
                }
            },
            ModelBackend::MixedIq(w) => {
                let sx32 = eng.scratch.iq_sx32.as_ref().expect("iq_sx32").as_mut_ptr();
                let xsum16 = eng.scratch.iq_xsum16.as_ref().expect("iq_xsum16").ptr;
                glimmer_iq_quant_half(
                    h_norm.ptr,
                    eng.scratch.act_xq.ptr,
                    sx32,
                    xsum16,
                    rows as i32,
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
                    rows as i32,
                    out_pad as i32,
                    stream,
                );
            }
        }
        glimmer_logit_softcap_topk(
            eng.scratch.logits_raw.ptr,
            eng.scratch.topk_tmp_ids.as_mut_ptr(),
            eng.scratch.topk_tmp_vals.as_mut_ptr(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            ref_ids_dev.as_mut_ptr(),
            ref_vals_dev.as_mut_ptr(),
            std::ptr::null_mut(),
            rows as i32,
            eng.cfg().n_vocab as i32,
            DF_TOP_K as i32,
            1.0,
            0.0,
            stream,
        );
    }
    eng.stream.sync()?;

    let mut ref_ids = vec![0i32; rows * DF_TOP_K];
    let mut ref_vals = vec![0.0f32; rows * DF_TOP_K];
    ref_ids_dev.copy_to_host(bytemuck::cast_slice_mut(&mut ref_ids))?;
    ref_vals_dev.copy_to_host(bytemuck::cast_slice_mut(&mut ref_vals))?;

    // Screened forward
    screen.forward(eng, h_norm.ptr, rows, out_pad, stream);
    eng.stream.sync()?;

    let mut got_ids = vec![0i32; rows * DF_TOP_K];
    let mut got_vals = vec![0.0f32; rows * DF_TOP_K];
    eng.scratch
        .topk_ids
        .copy_to_host(bytemuck::cast_slice_mut(&mut got_ids))?;
    eng.scratch
        .topk_vals
        .copy_to_host(bytemuck::cast_slice_mut(&mut got_vals))?;
    let _ = MAX_TOPK;

    let mut hits = 0usize;
    let mut top1_hits = 0usize;
    let mut max_val_diff = 0.0f32;
    for r in 0..rows {
        let rset: HashSet<i32> = ref_ids[r * DF_TOP_K..(r + 1) * DF_TOP_K]
            .iter()
            .copied()
            .collect();
        let gslice = &got_ids[r * DF_TOP_K..(r + 1) * DF_TOP_K];
        for &id in gslice {
            if rset.contains(&id) {
                hits += 1;
            }
        }
        if gslice[0] == ref_ids[r * DF_TOP_K] {
            top1_hits += 1;
            max_val_diff = max_val_diff.max((got_vals[r * DF_TOP_K] - ref_vals[r * DF_TOP_K]).abs());
        }
    }
    let recall = (hits as f64) / ((rows * DF_TOP_K) as f64) * 100.0;
    let top1_pct = (top1_hits as f64) / (rows as f64) * 100.0;
    println!(
        "  [DraftScreen] init={:.1} ms | vram={:.2} MiB | recall@16={:.2}% ({}/{}) | top1={:.2}% ({}/{}) | top1_val_diff={:.4}",
        screen.init_ms,
        screen.vram_bytes as f64 / (1024.0 * 1024.0),
        recall,
        hits,
        rows * DF_TOP_K,
        top1_pct,
        top1_hits,
        rows,
        max_val_diff,
    );
    ensure!(
        max_val_diff <= 0.25 && recall >= 70.0,
        "DraftScreen sanity failed: recall@16={:.2}% top1_val_diff={:.4}",
        recall,
        max_val_diff
    );
    Ok(())
}
