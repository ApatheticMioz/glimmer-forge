//! Q4_K-QE repacking for non-uniform `Q4_K` tensors (DFlash-2 drafter).
//!
//! `W` reuses the Q4TC_QE tile layout exactly (`qe_repack.rs:172-188`):
//! `[n_tiles][n_groups][2048 B]`, with the low nibble of each byte holding
//! `q_r` for row `r % 8` and the high nibble holding `(q_{r + 8} ^ 8) & 0xF`.
//! `H` carries no rescaled `(o, s)` pairs: it stores the raw 16-byte GGUF
//! `Q4_K` header of every `(row, group)` block verbatim, laid out as
//! `[n_tiles][n_groups][8 r][lo 16 B, hi 16 B]` (256 B per `(tile, group)`),
//! so the kernel can recover the eight distinct sub-block `(sc, mn)` pairs
//! from `d`, `dmin`, and `scales[12]` itself. Unlike `decode_q4k_block`,
//! this packer accepts non-uniform blocks; uniformity is never checked.

use super::{GROUP, TILE, TILE_W_BYTES};
use crate::cuda::DevBuf;
use anyhow::{bail, Result};
use half::f16;
use rayon::prelude::*;

/// GPU-resident Q4_K-QE matrix: QE-packed nibbles plus raw `Q4_K` headers.
/// `W` is `n_tiles * n_groups * 2048` bytes and `H` is
/// `n_tiles * n_groups * 256` bytes, both tile-major like the QE layout.
pub struct Q4kQeMatrix {
    pub w: DevBuf,
    pub h: DevBuf,
    pub rows: usize,
    pub cols: usize,
}

/// Extract the 256 raw 4-bit nibbles from one 144-byte `Q4_K` block, in the
/// same order as `decode_q4k_block` / `dequantize_row_ref`: for each chunk
/// `c`, the low nibbles of `qs[32*c..32*c+32]` followed by their high nibbles. Non-uniform
/// sub-block scales/mins are accepted; only a finite `d`/`dmin` is required.
fn decode_q4k_block_q4kqe(blk: &[u8], q_out: &mut [u8; 256]) -> Result<()> {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    if !d.is_finite() || !dmin.is_finite() {
        bail!("non-finite Q4_K block header: d={}, dmin={}", d, dmin);
    }
    let qs = &blk[16..144];
    for c in 0..4 {
        let base_q = c * 64;
        let base_b = c * 32;
        for i in 0..32 {
            let byte = qs[base_b + i];
            q_out[base_q + i] = byte & 0x0F;
            q_out[base_q + 32 + i] = byte >> 4;
        }
    }
    Ok(())
}

/// Pack vertically stacked raw `Q4_K` tensors on the host. Returns
/// `(w_host, h_host)` with the sizes documented on [`Q4kQeMatrix`].
/// Zero CUDA calls, so the packing is unit-testable on CPU.
pub fn pack_q4k_qe_host(parts: &[(&[u8], usize)], cols: usize) -> Result<(Vec<u8>, Vec<u8>)> {
    if parts.is_empty() {
        bail!("pack_q4k_qe_host: no input tensors");
    }
    if !cols.is_multiple_of(GROUP) {
        bail!("cols {} not divisible by {}", cols, GROUP);
    }
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if total_rows == 0 {
        bail!("pack_q4k_qe_host: total_rows must not be 0");
    }
    if !total_rows.is_multiple_of(TILE) {
        bail!("total_rows {} not divisible by {}", total_rows, TILE);
    }
    let n_groups = cols / GROUP;
    let n_tiles = total_rows / TILE;
    let row_bytes = n_groups * 144;
    for (pi, &(bytes, rows)) in parts.iter().enumerate() {
        if bytes.len() != rows * row_bytes {
            bail!(
                "pack_q4k_qe_host: part {} has {} bytes, expected {} for {} rows x {} cols",
                pi, bytes.len(), rows * row_bytes, rows, cols
            );
        }
    }
    let mut row_map = Vec::with_capacity(total_rows);
    for (pi, &(_, nrows)) in parts.iter().enumerate() {
        for r in 0..nrows {
            row_map.push((pi, r));
        }
    }
    let mut w_host = vec![0u8; n_tiles * n_groups * TILE_W_BYTES];
    let mut h_host = vec![0u8; n_tiles * n_groups * 256];
    w_host
        .par_chunks_mut(n_groups * TILE_W_BYTES)
        .zip(h_host.par_chunks_mut(n_groups * 256))
        .enumerate()
        .try_for_each(|(tile, (w_tile, h_tile))| -> Result<()> {
            let mut q_buf = vec![0u8; TILE * n_groups * 256];
            let mut hdr_buf = vec![0u8; TILE * n_groups * 16];
            for r in 0..TILE {
                let (pi, lr) = row_map[tile * TILE + r];
                for g in 0..n_groups {
                    let off = lr * row_bytes + g * 144;
                    let blk = &parts[pi].0[off..off + 144];
                    hdr_buf[(r * n_groups + g) * 16..(r * n_groups + g + 1) * 16]
                        .copy_from_slice(&blk[0..16]);
                    let q_slice: &mut [u8; 256] =
                        (&mut q_buf[(r * n_groups + g) * 256..(r * n_groups + g + 1) * 256])
                            .try_into()
                            .unwrap();
                    decode_q4k_block_q4kqe(blk, q_slice)?;
                }
            }
            for g in 0..n_groups {
                let w_dst = &mut w_tile[g * TILE_W_BYTES..(g + 1) * TILE_W_BYTES];
                for lane in 0..32 {
                    let r = lane >> 2;
                    let c = lane & 3;
                    let q_lo_row =
                        &q_buf[(r * n_groups + g) * 256..(r * n_groups + g + 1) * 256];
                    let q_hi_row = &q_buf[((r + 8) * n_groups + g) * 256..((r + 8) * n_groups + g + 1) * 256];
                    for half_chunk in 0..16 {
                        let k0 = half_chunk * 16 + c * 4;
                        let u4_idx = half_chunk >> 2;
                        let w_in_u4 = half_chunk & 3;
                        let w_off = u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                        for j in 0..4 {
                            let lo = q_lo_row[k0 + j] & 0x0F;
                            let hi = (q_hi_row[k0 + j] ^ 8) & 0x0F;
                            w_dst[w_off + j] = (hi << 4) | lo;
                        }
                    }
                }
                // H: raw 16-byte headers, [8 r][lo 16 B, hi 16 B].
                for r8 in 0..8 {
                    let h_dst = &mut h_tile[g * 256 + r8 * 32..g * 256 + (r8 + 1) * 32];
                    h_dst[0..16].copy_from_slice(&hdr_buf[(r8 * n_groups + g) * 16..(r8 * n_groups + g + 1) * 16]);
                    h_dst[16..32].copy_from_slice(&hdr_buf[((r8 + 8) * n_groups + g) * 16..((r8 + 8) * n_groups + g + 1) * 16]);
                }
            }
            Ok(())
        })?;
    Ok((w_host, h_host))
}

/// Stack raw `Q4_K` tensors (same `cols`, total rows a multiple of 16) into
/// a GPU-resident [`Q4kQeMatrix`], mirroring `pack_q4k_stacked_to_mat`.
pub fn pack_q4k_qe_stacked(parts: &[(&[u8], usize)], cols: usize) -> Result<Q4kQeMatrix> {
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    let (w_host, h_host) = pack_q4k_qe_host(parts, cols)?;
    Ok(Q4kQeMatrix {
        w: DevBuf::from_slice(&w_host)?,
        h: DevBuf::from_slice(&h_host)?,
        rows: total_rows,
        cols,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq::{dequantize_row_ref, BlockKind};

    fn write_scales(scales: &mut [u8; 12], sc: &[u8; 8], mn: &[u8; 8]) {
        for j in 0..4 {
            scales[j] = sc[j] & 63;
            scales[j + 4] = mn[j] & 63;
        }
        for j in 0..4 {
            scales[j] |= (sc[j + 4] >> 4) << 6;
            scales[j + 4] |= (mn[j + 4] >> 4) << 6;
            scales[8 + j] = (sc[j + 4] & 0x0F) | ((mn[j + 4] & 0x0F) << 4);
        }
    }

    fn scale_min_from_hdr(hdr: &[u8], j: usize) -> (u8, u8) {
        let sc = &hdr[4..16];
        if j < 4 {
            (sc[j] & 63, sc[j + 4] & 63)
        } else {
            ((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4), (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4))
        }
    }

    fn raw_q(blk: &[u8], k: usize) -> u8 {
        let c = k >> 6;
        let rem = k & 63;
        if rem < 32 {
            blk[16 + c * 32 + rem] & 0x0F
        } else {
            blk[16 + c * 32 + (rem - 32)] >> 4
        }
    }

    fn w_nibble(w: &[u8], n_groups: usize, row: usize, g: usize, k: usize) -> u8 {
        let tile = row / TILE;
        let r_in_tile = row % TILE;
        let r8 = r_in_tile % 8;
        let c = (k / 4) % 4;
        let half_chunk = k / 16;
        let lane = (r8 << 2) | c;
        let w_off = (half_chunk >> 2) * 512 + lane * 16 + (half_chunk & 3) * 4 + (k % 4);
        let byte = w[(tile * n_groups + g) * TILE_W_BYTES + w_off];
        if r_in_tile >= 8 { byte >> 4 } else { byte & 0x0F }
    }

    fn h_hdr(h: &[u8], n_groups: usize, row: usize, g: usize) -> &[u8] {
        let tile = row / TILE;
        let r_in_tile = row % TILE;
        let off = (tile * n_groups + g) * 256 + (r_in_tile % 8) * 32 + if r_in_tile >= 8 { 16 } else { 0 };
        &h[off..off + 16]
    }
    fn build_nonuniform_raw(rows: usize, cols: usize) -> Vec<u8> {
        let n_groups = cols / GROUP;
        let mut raw = vec![0u8; rows * n_groups * 144];
        for r in 0..rows {
            for g in 0..n_groups {
                let off = (r * n_groups + g) * 144;
                let blk = &mut raw[off..off + 144];
                let d = f16::from_f32(0.008 + 0.0011 * (((r * 3 + g * 5) % 11) as f32) + 0.00013 * (r as f32));
                let dmin = f16::from_f32(0.011 + 0.0013 * (((r * 7 + g * 2) % 9) as f32) + 0.00017 * (g as f32));
                let mut sc = [0u8; 8];
                let mut mn = [0u8; 8];
                for j in 0..8 {
                    sc[j] = ((r * 5 + g * 11 + j * 7 + 3) % 63 + 1) as u8;
                    mn[j] = ((r * 7 + g * 3 + j * 11 + 5) % 63 + 1) as u8;
                }
                blk[0..2].copy_from_slice(&d.to_le_bytes());
                blk[2..4].copy_from_slice(&dmin.to_le_bytes());
                write_scales((&mut blk[4..16]).try_into().unwrap(), &sc, &mn);
                for c in 0..4 {
                    for i in 0..32 {
                        let ql = ((r * 17 + g * 29 + i * 7 + c * 13) % 16) as u8;
                        let qh = ((r * 23 + g * 19 + i * 11 + c * 7) % 16) as u8;
                        blk[16 + c * 32 + i] = ql | (qh << 4);
                    }
                }
            }
        }
        raw
    }
    #[test]
    fn pack_q4k_qe_layout_and_stacking() {
        let (rows, cols) = (32usize, 512usize);
        let n_groups = cols / GROUP;
        let raw = build_nonuniform_raw(rows, cols);
        let (w, h) = pack_q4k_qe_host(&[(&raw, rows)], cols).unwrap();
        assert_eq!(w.len(), (rows / TILE) * n_groups * TILE_W_BYTES);
        assert_eq!(h.len(), (rows / TILE) * n_groups * 256);
        // Every block is non-uniform: eight distinct sc and eight distinct mn.
        for r in 0..rows {
            for g in 0..n_groups {
                let hdr = &raw[(r * n_groups + g) * 144..(r * n_groups + g) * 144 + 16];
                let mut scs = [0u8; 8];
                let mut mns = [0u8; 8];
                for j in 0..8 {
                    (scs[j], mns[j]) = scale_min_from_hdr(hdr, j);
                }
                scs.sort_unstable();
                mns.sort_unstable();
                assert_eq!(scs.windows(2).filter(|p| p[0] == p[1]).count(), 0, "sc not distinct");
                assert_eq!(mns.windows(2).filter(|p| p[0] == p[1]).count(), 0, "mn not distinct");
                // H stores the raw header verbatim.
                assert_eq!(h_hdr(&h, n_groups, r, g), hdr);
            }
        }
        // Every W nibble is q_r for rows 0..8, or (q ^ 8) for rows 8..16.
        for r in 0..rows {
            let is_hi = r % TILE >= 8;
            for g in 0..n_groups {
                let blk = &raw[(r * n_groups + g) * 144..(r * n_groups + g) * 144 + 144];
                for k in 0..256 {
                    let want = if is_hi { raw_q(blk, k) ^ 8 } else { raw_q(blk, k) };
                    assert_eq!(w_nibble(&w, n_groups, r, g, k), want, "r={r} g={g} k={k}");
                }
            }
        }
        // Stacking two 16-row parts gives byte-identical output.
        let (w2, h2) = pack_q4k_qe_host(
            &[(&raw[..16 * n_groups * 144], 16), (&raw[16 * n_groups * 144..], 16)],
            cols,
        )
        .unwrap();
        assert_eq!(w, w2);
        assert_eq!(h, h2);
        // Validation failures.
        assert!(pack_q4k_qe_host(&[(&raw, rows)], 100).is_err());
        let raw15 = vec![0u8; 15 * n_groups * 144];
        assert!(pack_q4k_qe_host(&[(&raw15, 15)], cols).is_err());
        assert!(pack_q4k_qe_host(&[(&raw[..raw.len() - 1], rows)], cols).is_err());
    }
    #[test]
    fn q4kqe_integer_subblock_dot_matches_fp64_dequant() {
        let (rows, cols) = (32usize, 512usize);
        let n_groups = cols / GROUP;
        let raw = build_nonuniform_raw(rows, cols);
        let (w, h) = pack_q4k_qe_host(&[(&raw, rows)], cols).unwrap();
        // One activation token. xs32 holds, per (group, sub-block), the sum
        // of the 32 int8 activations in that sub-block.
        let x_q: Vec<i8> = (0..cols)
            .map(|k| (((k * 53 + 37) % 251) as i32 - 125) as i8)
            .collect();
        let mut xs32_expected = vec![0i32; n_groups * 8];
        for g in 0..n_groups {
            for sb in 0..8 {
                let s: i32 = (0..32).map(|i| x_q[g * 256 + sb * 32 + i] as i32).sum();
                assert!(i16::try_from(s).is_ok(), "xs32 sub-block sum out of int16 range");
                xs32_expected[g * 8 + sb] = s;
            }
        }
        for r in 0..rows {
            let is_hi = r % TILE >= 8;
            let mut got = 0.0f64;
            for g in 0..n_groups {
                let blk = &raw[(r * n_groups + g) * 144..(r * n_groups + g) * 144 + 144];
                let hdr = h_hdr(&h, n_groups, r, g);
                let d = f16::from_le_bytes([hdr[0], hdr[1]]).to_f32() as f64;
                let dmin = f16::from_le_bytes([hdr[2], hdr[3]]).to_f32() as f64;
                for sb in 0..8 {
                    let mut sum_q_lo = 0i32;
                    let mut sum_m_lo = 0i32;
                    let mut sum_q_hi = 0i32;
                    let mut sum_m_hi = 0i32;
                    for idx in 0..32 {
                        let k = sb * 32 + idx;
                        let x = x_q[g * 256 + k] as i32;
                        let stored = w_nibble(&w, n_groups, r, g, k);
                        if !is_hi {
                            assert_eq!(stored, raw_q(blk, k), "lo nibble r={r} g={g} k={k}");
                            sum_q_lo += stored as i32 * x;
                            sum_m_lo += x;
                        } else {
                            assert_eq!(stored, raw_q(blk, k) ^ 8, "hi nibble r={r} g={g} k={k}");
                            let signed = if stored >= 8 { stored as i32 - 16 } else { stored as i32 };
                            sum_q_hi += signed * x;
                            sum_m_hi += x;
                        }
                    }
                    let xs32 = if is_hi { sum_m_hi } else { sum_m_lo };
                    assert_eq!(xs32, xs32_expected[g * 8 + sb], "xs32 r={r} g={g} sb={sb}");
                    let (sc, mn) = scale_min_from_hdr(hdr, sb);
                    let sum_q = if is_hi { sum_q_hi + (xs32 << 3) } else { sum_q_lo };
                    got += (d * sc as f64) * sum_q as f64 - (dmin * mn as f64) * xs32 as f64;
                }
            }
            let mut exact = 0.0f64;
            for g in 0..n_groups {
                let blk = &raw[(r * n_groups + g) * 144..(r * n_groups + g) * 144 + 144];
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() as f64;
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32() as f64;
                for sb in 0..8 {
                    let (sc, mn) = scale_min_from_hdr(blk, sb);
                    for idx in 0..32 {
                        let k = sb * 32 + idx;
                        let weight = (d * sc as f64) * raw_q(blk, k) as f64 - (dmin * mn as f64);
                        exact += weight * x_q[g * 256 + k] as f64;
                    }
                }
            }
            assert_eq!(got.to_bits(), exact.to_bits(), "fp64 dot mismatch row {r}");
            let mut ref_w = vec![0.0f32; cols];
            dequantize_row_ref(BlockKind::Q4K, &raw[r * n_groups * 144..(r + 1) * n_groups * 144], &mut ref_w).unwrap();
            let ref_dot: f64 = ref_w.iter().zip(x_q.iter()).map(|(&wv, &xv)| wv as f64 * xv as f64).sum();
            assert!((got - ref_dot).abs() <= 1e-3 * ref_dot.abs().max(1.0), "dequant_ref dot row {r}: {got} vs {ref_dot}");
        }
    }
    #[test]
    fn pack_q4k_qe_cross_part_within_tile_stacking() {
        let (rows, cols) = (16usize, 512usize);
        let n_groups = cols / GROUP;
        let row_bytes = n_groups * 144;
        let raw = build_nonuniform_raw(rows, cols);
        let (w, h) = pack_q4k_qe_host(&[(&raw, rows)], cols).unwrap();
        // 8 + 8 = 16: the part boundary falls inside the single tile, so
        // the second part's rows must land in the tile's hi half, not a
        // new tile.
        let (w2, h2) = pack_q4k_qe_host(
            &[(&raw[..8 * row_bytes], 8), (&raw[8 * row_bytes..], 8)],
            cols,
        )
        .unwrap();
        assert_eq!(w, w2);
        assert_eq!(h, h2);
        // A non-half split inside the tile must agree too.
        let (w3, h3) = pack_q4k_qe_host(
            &[(&raw[..5 * row_bytes], 5), (&raw[5 * row_bytes..], 11)],
            cols,
        )
        .unwrap();
        assert_eq!(w, w3);
        assert_eq!(h, h3);
    }
    #[test]
    fn pack_q4k_qe_rejects_zero_total_rows() {
        assert!(pack_q4k_qe_host(&[(&[], 0)], 512).is_err());
        assert!(pack_q4k_qe_host(&[(&[], 0), (&[], 0)], 512).is_err());
    }
    #[test]
    fn pack_q4k_qe_rejects_non_finite_d_and_dmin() {
        let (rows, cols) = (16usize, 512usize);
        let raw = build_nonuniform_raw(rows, cols);
        let mut bad_d = raw.clone();
        bad_d[0..2].copy_from_slice(&f16::from_f32(f32::INFINITY).to_le_bytes());
        assert!(pack_q4k_qe_host(&[(&bad_d, rows)], cols).is_err());
        let mut bad_dmin = raw;
        bad_dmin[2..4].copy_from_slice(&f16::from_f32(f32::NAN).to_le_bytes());
        assert!(pack_q4k_qe_host(&[(&bad_dmin, rows)], cols).is_err());
    }
}