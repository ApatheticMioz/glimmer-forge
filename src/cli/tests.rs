//! CLI unit tests: `parse_lora_scaled` and cross-M kernel parity checks.

use crate::parse_lora_scaled;
use std::path::PathBuf;
#[test]
fn parse_lora_scaled_handles_windows_and_unix_paths() {
    let win = parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:0.85").unwrap();
    assert_eq!(win.path, PathBuf::from(r"D:\LLM\models\spellbreak.gguf"));
    assert!((win.scale - 0.85).abs() < 1e-6);

    let unix = parse_lora_scaled("/mnt/d/LLM/loras/unbound.gguf:1.25").unwrap();
    assert_eq!(unix.path, PathBuf::from("/mnt/d/LLM/loras/unbound.gguf"));
    assert!((unix.scale - 1.25).abs() < 1e-6);

    assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf").is_err());
    assert!(parse_lora_scaled(r"D:\LLM\models\spellbreak.gguf:abc").is_err());
    assert!(parse_lora_scaled(":1.0").is_err());
}

#[test]
fn fpost_rope_cross_m_parity_tmp() {
    let _gpu = crate::cuda::gpu_test_lock();
    use crate::cuda::{DevBuf, Stream};
    use crate::ffi::*;
    use std::ffi::c_void;
    crate::cuda::init_blocking_sync();
    let stream = Stream::new().unwrap();
    let mut s = 0x1234_ABCDu32;
    let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let d = 6656usize;
    let xm = 16usize;
    let delta_h: Vec<u16> = (0..xm * d).map(|_| half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits()).collect();
    let resid_h: Vec<u16> = (0..xm * d).map(|_| half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits()).collect();
    let pw_h: Vec<u16> = (0..d).map(|i| half::f16::from_f32(0.5 + (i % 7) as f32 * 0.1).to_bits()).collect();
    let nw_h: Vec<u16> = (0..d).map(|i| half::f16::from_f32(0.4 + (i % 5) as f32 * 0.12).to_bits()).collect();
    let delta = DevBuf::from_slice(&delta_h).unwrap();
    let pw = DevBuf::from_slice(&pw_h).unwrap();
    let nw = DevBuf::from_slice(&nw_h).unwrap();
    let mut outs_res = std::collections::HashMap::new();
    let mut outs_xq = std::collections::HashMap::new();
    for &m in &[1usize, 2, 16] {
        let m_pad = m.div_ceil(8) * 8;
        let res_in = DevBuf::from_slice(&resid_h[..m * d]).unwrap();
        let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
        let xs = DevBuf::alloc(1024 * 1024).unwrap();
        let sx = DevBuf::alloc(1024).unwrap();
        unsafe {
            glimmer_post_norm_add_rmsnorm_to_qe(
                delta.ptr, pw.ptr, nw.ptr, res_in.ptr, std::ptr::null_mut(),
                xq.ptr, xs.ptr, sx.as_mut_ptr(), m as i32, m_pad as i32, 1e-8, 1e-5, 0, std::ptr::null_mut(), stream.raw,
            );
        }
        stream.sync().unwrap();
        let mut rh = vec![0u16; m * d];
        res_in.copy_to_host(bytemuck::cast_slice_mut(&mut rh)).unwrap();
        outs_res.insert(m, rh[..d].to_vec());
        let mut xqb = vec![0u8; 16 * 1024 * 1024];
        xq.copy_to_host(&mut xqb).unwrap();
        outs_xq.insert(m, xqb);
        let mut sxh = vec![0f32; 1];
        sx.copy_to_host(bytemuck::cast_slice_mut(&mut sxh)).unwrap();
        println!("FPOST M={}: sx={:.8}", m, sxh[0]);
    }
    for &m in &[2usize, 16] {
        let rd = outs_res[&1].iter().zip(outs_res[&m].iter()).filter(|(a, b)| a != b).count();
        let ng = 26usize;
        let total_nt = m.div_ceil(8);
        let mut qd = 0usize;
        let a = &outs_xq[&1];
        let b = &outs_xq[&m];
        for g in 0..ng {
            for kc in 0..8usize { for c in 0..4usize {
                let oa = (g * 32 + c * 8 + kc) * 8;
                let ob = ((g * total_nt) * 256 + kc * 32 + c) * 8;
                if a[oa..oa + 8] != b[ob..ob + 8] { qd += 1; }
            }}
        }
        println!("FPOST M=1 vs M={}: residual_row0_diffs={} xq_row0_lane_diffs={}", m, rd, qd);
    }
    // RoPE table + qk_norm_rope_kv_store_tab parity (row 0)
    {
        let n_layers = 1usize;
        let swa_bytes = 33 * n_layers * 34816;
        let swa_pool = DevBuf::alloc(swa_bytes).unwrap();
        let ptbl_h = [0i32; 16];
        let ptbl = DevBuf::from_slice(&ptbl_h).unwrap();
        let mut qkvg_h = vec![0u16; xm * 8704];
        for v in qkvg_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
        let qkvg = DevBuf::from_slice(&qkvg_h).unwrap();
        let qn_f: Vec<f32> = (0..128).map(|i| 0.7 + (i % 5) as f32 * 0.1).collect();
        let qn = DevBuf::from_slice(&qn_f).unwrap();
        let p = 300usize;
        let mut outs_q = std::collections::HashMap::new();
        let mut outs_kv = std::collections::HashMap::new();
        for &m in &[1usize, 16] {
            let rope_tab = DevBuf::alloc(m * 64 * 8).unwrap();
            let qbuf = DevBuf::alloc(m * 4096 * 2).unwrap();
            let meta: Vec<TokenMeta> = (0..m).map(|j| TokenMeta {
                pos: (p + if j == 0 { 0 } else { j }) as i32,
                kv_pos: (p + j) as i32,
                kv_len: (p + m) as i32,
                page_off: 0, swa_slot: 0,
                tree_base_kv: if m == 1 { -1 } else { p as i32 },
                tree_mask: 1u64,
            }).collect();
            let md = DevBuf::from_slice(&meta).unwrap();
            unsafe {
                glimmer_precompute_rope(md.ptr, rope_tab.ptr, m as i32, 500000.0, stream.raw);
                glimmer_qk_norm_rope_kv_store_tab(
                    qkvg.ptr as *const c_void, qn.as_ptr::<f32>(), qn.as_ptr::<f32>(), md.ptr as *const c_void, ptbl.as_ptr::<i32>(),
                    qbuf.ptr, swa_pool.ptr, m as i32, 2, 0, n_layers as i32,
                    500000.0, 1e-5, rope_tab.ptr as *const c_void,
                    0,
                    stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut qh = vec![0u16; m * 4096];
            qbuf.copy_to_host(bytemuck::cast_slice_mut(&mut qh)).unwrap();
            outs_q.insert(m, qh[..4096].to_vec());
            let mut kbb = vec![0u8; swa_bytes];
            swa_pool.copy_to_host(&mut kbb).unwrap();
            // key position p: ring_pos = p % (33*64); page, off; layer 0, head 0 first 128 bytes of K
            let ring_pos = p % (33 * 64);
            let pg = ring_pos / 64; let off = ring_pos % 64;
            let head_base = pg * n_layers * 34816;
            outs_kv.insert(m, kbb[head_base + off * 128..head_base + off * 128 + 128].to_vec());
            // K scale bytes and q buf
            let mut kvsc = kbb[head_base + 16384..head_base + 16384 + 8].to_vec();
            kvsc.extend_from_slice(&kbb[head_base + 16384 + 8..head_base + 16384 + 16]);
            outs_kv.get_mut(&m).unwrap().extend_from_slice(&kvsc);
        }
        let qd = outs_q[&1].iter().zip(outs_q[&16].iter()).filter(|(a, b)| a != b).count();
        let kd = outs_kv[&1].iter().zip(outs_kv[&16].iter()).filter(|(a, b)| a != b).count();
        println!("QKROPE row0: q_buf_diffs={} kv_slot_diffs={} (kvlen={})", qd, kd, outs_kv[&1].len());
    }
    // post_norm_add_rmsnorm_to_q8 cross-M parity
    {
        let pw_f: Vec<f32> = (0..d).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let nw_f: Vec<f32> = (0..d).map(|i| 0.4 + (i % 5) as f32 * 0.12).collect();
        let pw = DevBuf::from_slice(&pw_f).unwrap();
        let nw = DevBuf::from_slice(&nw_f).unwrap();
        let mut outs_res = std::collections::HashMap::new();
        let mut outs_xq = std::collections::HashMap::new();
        let mut outs_rat = std::collections::HashMap::new();
        let mut outs_sc = std::collections::HashMap::new();
        for &m in &[1usize, 2, 16] {
            let m_pad = m.div_ceil(8) * 8;
            let res_in = DevBuf::from_slice(&resid_h[..m * d]).unwrap();
            let xq = DevBuf::alloc(16 * 1024 * 1024).unwrap();
            let ratios = DevBuf::alloc(1024 * 1024).unwrap();
            let scales = DevBuf::alloc(1024 * 1024).unwrap();
            let sums = DevBuf::alloc(4 * 1024 * 1024).unwrap();
            unsafe {
                glimmer_post_norm_add_rmsnorm_to_q8(
                    delta.ptr as *const c_void, pw.as_ptr::<f32>(), nw.as_ptr::<f32>(),
                    res_in.ptr, std::ptr::null_mut(),
                    xq.ptr, ratios.as_mut_ptr::<f32>(), scales.as_mut_ptr::<f32>(), sums.ptr,
                    m as i32, m_pad as i32, 1e-8, 1e-5, 0, stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut rh = vec![0u16; m * d];
            res_in.copy_to_host(bytemuck::cast_slice_mut(&mut rh)).unwrap();
            outs_res.insert(m, rh[..d].to_vec());
            let mut xqb = vec![0u8; 16 * 1024 * 1024];
            xq.copy_to_host(&mut xqb).unwrap();
            outs_xq.insert(m, xqb);
            let mut rat = vec![0f32; 26 * m_pad];
            ratios.copy_to_host(bytemuck::cast_slice_mut(&mut rat)).unwrap();
            outs_rat.insert(m, rat);
            let mut sc = vec![0f32; m_pad];
            scales.copy_to_host(bytemuck::cast_slice_mut(&mut sc)).unwrap();
            outs_sc.insert(m, sc);
        }
        for &m in &[2usize, 16] {
            let m_pad = m.div_ceil(8) * 8;
            let rd = outs_res[&1].iter().zip(outs_res[&m].iter()).filter(|(a, b)| a != b).count();
            let total_nt = m.div_ceil(8);
            let ng = 26usize;
            let a = &outs_xq[&1];
            let b = &outs_xq[&m];
            let mut qd = 0usize;
            for g in 0..ng {
                for kc in 0..8usize { for c in 0..4usize {
                    let oa = (g * 32 + c * 8 + kc) * 8;
                    let ob = ((g * total_nt) * 256 + kc * 32 + c) * 8;
                    if a[oa..oa + 8] != b[ob..ob + 8] { qd += 1; }
                }}
            }
            let mut ratd = 0usize;
            for g in 0..ng { if outs_rat[&1][g * 8].to_bits() != outs_rat[&m][g * m_pad].to_bits() { ratd += 1; } }
            let scd = (outs_sc[&1][0].to_bits() != outs_sc[&m][0].to_bits()) as usize;
            println!("FPOST_Q8 M=1 vs M={}: residual_row0_diffs={} xq_row0_lane_diffs={} ratio_diffs={} scale_diffs={}", m, rd, qd, ratd, scd);
        }
    }
    // logit_softcap_topk cross-rows parity
    {
        let nv = 202048usize;
        let rows = 16usize;
        let mut logits_h = vec![0u16; rows * nv];
        for r in 0..rows {
            for i in 0..nv {
                // keep some near-ties
                let v = if (i % 1000) == r { 5.0f32 } else { ((nxt() % 2000) as f32 / 1000.0) - 1.0 };
                logits_h[r * nv + i] = half::f16::from_f32(v).to_bits();
            }
        }
        let logits = DevBuf::from_slice(&logits_h).unwrap();
        let tmp_ids = DevBuf::alloc(rows * 64 * 64 * 4).unwrap();
        let tmp_vals = DevBuf::alloc(rows * 64 * 64 * 4).unwrap();
        let topk_ids = DevBuf::alloc(rows * 64 * 4).unwrap();
        let topk_vals = DevBuf::alloc(rows * 64 * 4).unwrap();
        let mut outs = std::collections::HashMap::new();
        for &lr in &[1usize, 16] {
            unsafe {
                glimmer_logit_softcap_topk(
                    logits.ptr as *const c_void, tmp_ids.as_mut_ptr::<i32>(), tmp_vals.as_mut_ptr::<f32>(),
                    std::ptr::null_mut(), std::ptr::null_mut(),
                    topk_ids.as_mut_ptr::<i32>(), topk_vals.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    lr as i32, nv as i32, 64, 1.0f32, 20.0f32, stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut ids = vec![0i32; lr * 64];
            let mut vals = vec![0f32; lr * 64];
            topk_ids.copy_to_host(bytemuck::cast_slice_mut(&mut ids)).unwrap();
            topk_vals.copy_to_host(bytemuck::cast_slice_mut(&mut vals)).unwrap();
            outs.insert(lr, (ids[..64].to_vec(), vals[..64].to_vec()));
        }
        let (ida, va) = &outs[&1];
        let (idb, vb) = &outs[&16];
        let idd = ida.iter().zip(idb.iter()).filter(|(a, b)| a != b).count();
        let vd = va.iter().zip(vb.iter()).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        println!("TOPK row0 rows=1 vs rows=16: id_diffs={} val_bit_diffs={} top1=({},{:.6}) vs ({},{:.6})", idd, vd, ida[0], va[0], idb[0], vb[0]);
    }
}

#[test]
fn attn_cross_m_parity_tmp() {
    let _gpu = crate::cuda::gpu_test_lock();
    use crate::cuda::{DevBuf, Stream};
    use crate::ffi::*;
    use std::ffi::c_void;
    crate::cuda::init_blocking_sync();
    let stream = Stream::new().unwrap();
    unsafe { glimmer_attn_init(stream.raw); }
    let mut s = 0x9E37_79B9u32;
    let mut nxt = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let kq_scale = 1.0f32 / 128.0f32.sqrt();
    let n_layers = 1usize;
    // SWA pool: 33 pages * n_layers * 34816 B; global: 4 pages * n_layers * 40960 B
    let swa_bytes = 33 * n_layers * 34816;
    let glob_bytes = 4 * n_layers * 40960;
    let mut swa_h = vec![0u8; swa_bytes];
    for (i, b) in swa_h.iter_mut().enumerate() { *b = (if (i & 1) == 0 { 0x00 } else { 0x3C }) ^ (((nxt() & 0x0F) as u8) * ((i & 1) == 0) as u8); }
    let mut glob_h = vec![0u8; glob_bytes];
    for (i, b) in glob_h.iter_mut().enumerate() { *b = (if (i & 1) == 0 { 0x00 } else { 0x3C }) ^ (((nxt() & 0x0F) as u8) * ((i & 1) == 0) as u8); }
    let swa_pool = DevBuf::from_slice(&swa_h).unwrap();
    let glob_pool = DevBuf::from_slice(&glob_h).unwrap();
    let ptbl_h = [0i32, 1, 2, 3];
    let ptbl = DevBuf::from_slice(&ptbl_h).unwrap();
    // Q buffer for up to 16 rows
    let mq = 16usize;
    let mut q_h = vec![0u16; mq * 32 * 128];
    for v in q_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
    let q_dev = DevBuf::from_slice(&q_h).unwrap();
    let part_o = DevBuf::alloc(64 * 32 * 32 * 128 * 4).unwrap();
    let part_l = DevBuf::alloc(64 * 32 * 32 * 4).unwrap();
    let mut qkvg_h = vec![0u16; mq * 8704];
    for v in qkvg_h.iter_mut() { *v = half::f16::from_f32(((nxt() % 1000) as f32 / 500.0) - 1.0).to_bits(); }
    let qkvg = DevBuf::from_slice(&qkvg_h).unwrap();
    let xq_raw = DevBuf::alloc(64 * 1024 * 1024).unwrap();
    let xs_raw = DevBuf::alloc(4 * 1024 * 1024).unwrap();
    let sx_raw = DevBuf::alloc(1024 * 4).unwrap();
    let xq_tr = DevBuf::alloc(64 * 1024 * 1024).unwrap();
    let xs_tr = DevBuf::alloc(4 * 1024 * 1024).unwrap();
    let sx_tr = DevBuf::alloc(1024 * 4).unwrap();
    let out_raw = DevBuf::alloc(4096 * 2).unwrap();
    let out_tree = DevBuf::alloc(mq * 4096 * 2).unwrap();
    for &is_swa in &[1i32, 0i32] {
        for &(p, kv_raw, kv_tree, maxkv_raw, maxkv_tree) in &[
            (300usize, 301usize, 316usize, 301usize, 316usize),
            (69usize, 70usize, 85usize, 256usize, 256usize),
            (70usize, 71usize, 86usize, 256usize, 256usize),
            (300usize, 301usize, 316usize, 256usize, 256usize),
        ] {
            let pool_ptr = if is_swa == 1 { swa_pool.ptr } else { glob_pool.ptr };
            let raw_meta = [TokenMeta {
                pos: p as i32, kv_pos: p as i32, kv_len: kv_raw as i32,
                page_off: 0, swa_slot: 0, tree_base_kv: -1, tree_mask: 0,
            }];
            let mut tree_meta: Vec<TokenMeta> = Vec::new();
            for j in 0..mq {
                tree_meta.push(TokenMeta {
                    pos: p as i32, kv_pos: (p + j) as i32, kv_len: kv_tree as i32,
                    page_off: 0, swa_slot: 0, tree_base_kv: p as i32,
                    tree_mask: 1u64,
                });
            }
            let rm = DevBuf::from_slice(&raw_meta).unwrap();
            let tm = DevBuf::from_slice(&tree_meta).unwrap();
            unsafe {
                glimmer_paged_attn(
                    q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), rm.ptr as *const c_void,
                    part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    0, 0, 1, out_raw.ptr,
                    1, maxkv_raw as i32, 64, is_swa, 0, n_layers as i32, kq_scale,
                    0,
                    stream.raw,
                );
                glimmer_paged_attn(
                    q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), tm.ptr as *const c_void,
                    part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    0, 0, 16, out_tree.ptr,
                    mq as i32, maxkv_tree as i32, 64, is_swa, 0, n_layers as i32, kq_scale,
                    0,
                    stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut a = vec![0u16; 4096];
            let mut b = vec![0u16; mq * 4096];
            out_raw.copy_to_host(bytemuck::cast_slice_mut(&mut a)).unwrap();
            out_tree.copy_to_host(bytemuck::cast_slice_mut(&mut b)).unwrap();
            let diffs = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count();
            let maxd = a.iter().zip(b.iter()).map(|(&x, &y)| (half::f16::from_bits(x).to_f32() - half::f16::from_bits(y).to_f32()).abs()).fold(0.0f32, f32::max);
            println!("ATTN is_swa={} p={} maxkv=({},{}): raw M=1 vs tree M=16 row0 bit-diffs={} max_abs_diff={:.6}", is_swa, p, maxkv_raw, maxkv_tree, diffs, maxd);
            // Also compare gate_qe quantized activations for row 0
            unsafe {
                glimmer_paged_attn_gate_qe(
                    q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), rm.ptr as *const c_void,
                    part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    0, 0, 1, out_raw.ptr,
                    qkvg.ptr as *const c_void, xq_raw.ptr, xs_raw.ptr, sx_raw.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    1, 8, maxkv_raw as i32, 64, is_swa, 0, n_layers as i32, kq_scale,
                    0,
                    stream.raw,
                );
                glimmer_paged_attn_gate_qe(
                    q_dev.ptr as *const c_void, pool_ptr as *const c_void, ptbl.as_ptr::<i32>(), tm.ptr as *const c_void,
                    part_o.as_mut_ptr::<f32>(), part_l.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    0, 0, 16, out_tree.ptr,
                    qkvg.ptr as *const c_void, xq_tr.ptr, xs_tr.ptr, sx_tr.as_mut_ptr::<f32>(), std::ptr::null_mut(),
                    mq as i32, mq as i32, maxkv_tree as i32, 64, is_swa, 0, n_layers as i32, kq_scale,
                    0,
                    stream.raw,
                );
            }
            stream.sync().unwrap();
            let mut sx_a = vec![0f32; 1]; let mut sx_b = vec![0f32; 1];
            sx_raw.copy_to_host(bytemuck::cast_slice_mut(&mut sx_a)).unwrap();
            sx_tr.copy_to_host(bytemuck::cast_slice_mut(&mut sx_b)).unwrap();
            let ng = 16usize; // K=4096 => 16 groups
            let mut xs_a = vec![0f32; ng * 8]; let mut xs_b = vec![0f32; ng * 16];
            xs_raw.copy_to_host(bytemuck::cast_slice_mut(&mut xs_a)).unwrap();
            xs_tr.copy_to_host(bytemuck::cast_slice_mut(&mut xs_b)).unwrap();
            let xs_diff = (0..ng).filter(|&g| xs_a[g * 8].to_bits() != xs_b[g * 16].to_bits()).count();
            let mut xa = vec![0u64; ng * 4 * 8]; let mut xb = vec![0u64; ng * 4 * 8];
            let mut ra = vec![0u64; ng * 32 * 4]; let mut rb = vec![0u64; ng * 32 * 4];
            // Read raw memory for the uint2 slots needed: easiest copy full buffer slices
            let mut buf_a = vec![0u8; 16 * 1024 * 1024];
            let mut buf_b = vec![0u8; 16 * 1024 * 1024];
            let _ = (&mut xa, &mut xb, &mut ra, &mut rb);
            xq_raw.copy_to_host(&mut buf_a).unwrap();
            xq_tr.copy_to_host(&mut buf_b).unwrap();
            let mut q_diffs = 0usize;
            for g in 0..ng {
                for kc in 0..8usize {
                    for c in 0..4usize {
                        let off_a = (g * 32 + c * 8 + kc) * 8;
                        let off_b = ((g * 2) * 256 + kc * 32 + c) * 8;
                        if buf_a[off_a..off_a + 8] != buf_b[off_b..off_b + 8] { q_diffs += 1; }
                    }
                }
            }
            println!("GATE_QE is_swa={} p={}: sx_diff={} xs_group_diffs={}/{} q_lane_diffs={}", is_swa, p, (sx_a[0].to_bits() != sx_b[0].to_bits()) as u32, xs_diff, ng, q_diffs);
        }
    }
}
