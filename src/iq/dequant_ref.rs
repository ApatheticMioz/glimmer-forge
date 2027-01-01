//! Exact `ggml-quants.c` CPU reference decoders and repacked-slab row decoders.

use super::pack::{get_scale_min_k4, read_u16_le, read_u32_le};
#[cfg(test)]
use super::tables::IQ_TILE;
use super::tables::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, IQ_GROUP,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::BlockKind;
use anyhow::{bail, Result};
use half::f16;

// ============================================================================
// Exact CPU Reference Decoders (ggml-quants.c parity + Repacked Slab Decoder)
// ============================================================================

/// Reference GGML CPU dequantizer matching `ggml-quants.c` exactly for all 13 `BlockKind`s.
pub fn dequantize_row_ref(kind: BlockKind, src: &[u8], out: &mut [f32]) -> Result<()> {
    if !out.len().is_multiple_of(IQ_GROUP) {
        bail!("out.len() {} must be multiple of {}", out.len(), IQ_GROUP);
    }
    let n_groups = out.len() / IQ_GROUP;
    let b256 = kind.native_bytes_per_256();
    if src.len() != n_groups * b256 {
        bail!("src.len() {} != expected {}", src.len(), n_groups * b256);
    }

    for g in 0..n_groups {
        let blk = &src[g * b256..(g + 1) * b256];
        let y = &mut out[g * IQ_GROUP..(g + 1) * IQ_GROUP];
        match kind {
            BlockKind::Q8_0 => {
                for ib in 0..8 {
                    let b = &blk[ib * 34..ib * 34 + 34];
                    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    for j in 0..32 {
                        y[ib * 32 + j] = (b[2 + j] as i8) as f32 * d;
                    }
                }
            }
            BlockKind::Q2_0 => {
                for ib in 0..4 {
                    let b = &blk[ib * 18..ib * 18 + 18];
                    let d = f16::from_le_bytes([b[0], b[1]]).to_f32();
                    for j in 0..64 {
                        let q = (b[2 + j / 4] >> ((j % 4) * 2)) & 0x03;
                        y[ib * 64 + j] = ((q as i32) - 1) as f32 * d;
                    }
                }
            }
            BlockKind::Q2K => {
                let scales = &blk[0..16];
                let mut qs = &blk[16..80];
                let d = f16::from_le_bytes([blk[80], blk[81]]).to_f32();
                let min = f16::from_le_bytes([blk[82], blk[83]]).to_f32();
                let mut is = 0usize;
                let mut yi = 0usize;
                for _n in 0..2 {
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let sc = scales[is];
                        is += 1;
                        let dl = d * (sc & 0xF) as f32;
                        let ml = min * (sc >> 4) as f32;
                        for &b in &qs[..16] {
                            y[yi] = dl * ((b >> shift) & 3) as f32 - ml;
                            yi += 1;
                        }
                        let sc2 = scales[is];
                        is += 1;
                        let dl2 = d * (sc2 & 0xF) as f32;
                        let ml2 = min * (sc2 >> 4) as f32;
                        for &b in &qs[16..32] {
                            y[yi] = dl2 * ((b >> shift) & 3) as f32 - ml2;
                            yi += 1;
                        }
                        shift += 2;
                    }
                    qs = &qs[32..];
                }
            }
            BlockKind::Q3K => {
                let hm = &blk[0..32];
                let mut qs = &blk[32..96];
                let mut aux = [
                    read_u32_le(blk, 96),
                    read_u32_le(blk, 100),
                    read_u32_le(blk, 104),
                    0u32,
                ];
                let tmp = aux[2];
                const K1: u32 = 0x03030303;
                const K2: u32 = 0x0f0f0f0f;
                aux[2] = ((aux[0] >> 4) & K2) | (((tmp >> 4) & K1) << 4);
                aux[3] = ((aux[1] >> 4) & K2) | (((tmp >> 6) & K1) << 4);
                aux[0] = (aux[0] & K2) | ((tmp & K1) << 4);
                aux[1] = (aux[1] & K2) | (((tmp >> 2) & K1) << 4);
                let mut scales = [0i8; 16];
                for i in 0..4 {
                    let b = aux[i].to_le_bytes();
                    for j in 0..4 {
                        scales[i * 4 + j] = b[j] as i8;
                    }
                }
                let d_all = f16::from_le_bytes([blk[108], blk[109]]).to_f32();
                let mut m = 1u8;
                let mut is = 0usize;
                let mut yi = 0usize;
                for _n in 0..2 {
                    let mut shift = 0u32;
                    for _j in 0..4 {
                        let dl1 = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let q = ((qs[l] >> shift) & 3) as i32 - if (hm[l] & m) != 0 { 0 } else { 4 };
                            y[yi] = dl1 * q as f32;
                            yi += 1;
                        }
                        let dl2 = d_all * (scales[is] as i32 - 32) as f32;
                        is += 1;
                        for l in 0..16 {
                            let q = ((qs[l + 16] >> shift) & 3) as i32
                                - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                            y[yi] = dl2 * q as f32;
                            yi += 1;
                        }
                        shift += 2;
                        m = m.wrapping_shl(1);
                    }
                    qs = &qs[32..];
                }
            }
            BlockKind::Q4K => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let min = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let sc_bytes = &blk[4..16];
                let mut q = &blk[16..144];
                let mut yi = 0usize;
                let mut is = 0usize;
                for _j in 0..4 {
                    let (sc1, m1_i) = get_scale_min_k4(is, sc_bytes);
                    let (sc2, m2_i) = get_scale_min_k4(is + 1, sc_bytes);
                    let d1 = d * sc1 as f32;
                    let m1 = min * m1_i as f32;
                    let d2 = d * sc2 as f32;
                    let m2 = min * m2_i as f32;
                    for &b in &q[..32] {
                        y[yi] = d1 * (b & 0xF) as f32 - m1;
                        yi += 1;
                    }
                    for &b in &q[..32] {
                        y[yi] = d2 * (b >> 4) as f32 - m2;
                        yi += 1;
                    }
                    q = &q[32..];
                    is += 2;
                }
            }
            BlockKind::Iq4Xs => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let scales_h = read_u16_le(blk, 2);
                let scales_l = &blk[4..8];
                let mut qs = &blk[8..136];
                let mut yi = 0usize;
                for ib in 0..8 {
                    let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                        | (((scales_h >> (2 * ib)) & 3) << 4) as i32;
                    let dl = d * (ls - 32) as f32;
                    for j in 0..16 {
                        y[yi + j] = dl * KVALUES_IQ4NL[(qs[j] & 0xF) as usize] as f32;
                        y[yi + j + 16] = dl * KVALUES_IQ4NL[(qs[j] >> 4) as usize] as f32;
                    }
                    yi += 32;
                    qs = &qs[16..];
                }
            }
            BlockKind::Iq2Xxs => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let mut yi = 0usize;
                for ib32 in 0..8 {
                    let aux0 = read_u32_le(blk, 2 + ib32 * 8);
                    let aux1 = read_u32_le(blk, 2 + ib32 * 8 + 4);
                    let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
                    let aux8 = aux0.to_le_bytes();
                    for l in 0..4 {
                        let grid = IQ2XXS_GRID[aux8[l] as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                        for j in 0..8 {
                            let sgn = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = db * grid[j] as f32 * sgn;
                        }
                        yi += 8;
                    }
                }
            }
            BlockKind::Iq2Xs => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let scales = &blk[66..74];
                let mut yi = 0usize;
                for (ib32, &sc) in scales.iter().enumerate() {
                    let db0 = d * (0.5 + (sc & 0xF) as f32) * 0.25;
                    let db1 = d * (0.5 + (sc >> 4) as f32) * 0.25;
                    for l in 0..4 {
                        let q = read_u16_le(blk, 2 + (4 * ib32 + l) * 2);
                        let grid = IQ2XS_GRID[(q & 511) as usize].to_le_bytes();
                        let signs = KSIGNS_IQ2XS[(q >> 9) as usize];
                        let db = if l < 2 { db0 } else { db1 };
                        for j in 0..8 {
                            let sgn = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = db * grid[j] as f32 * sgn;
                        }
                        yi += 8;
                    }
                }
            }
            BlockKind::Iq2S => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let signs = &blk[34..66];
                let qh = &blk[66..74];
                let scales = &blk[74..82];
                let mut yi = 0usize;
                for ib32 in 0..8 {
                    let db0 = d * (0.5 + (scales[ib32] & 0xF) as f32) * 0.25;
                    let db1 = d * (0.5 + (scales[ib32] >> 4) as f32) * 0.25;
                    for l in 0..4 {
                        let dl = if l < 2 { db0 } else { db1 };
                        let idx = qs[ib32 * 4 + l] as usize
                            | (((qh[ib32] as usize) << (8 - 2 * l)) & 0x300);
                        let grid = IQ2S_GRID[idx].to_le_bytes();
                        let sg = signs[ib32 * 4 + l];
                        for j in 0..8 {
                            let sgn = if (sg & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = dl * grid[j] as f32 * sgn;
                        }
                        yi += 8;
                    }
                }
            }
            BlockKind::Iq3Xxs => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..66];
                let ss = &blk[66..98];
                let mut yi = 0usize;
                for ib32 in 0..8 {
                    let aux32 = read_u32_le(ss, 4 * ib32);
                    let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
                    for l in 0..4 {
                        let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
                        let grid1 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l] as usize].to_le_bytes();
                        let grid2 = IQ3XXS_GRID[qs[ib32 * 8 + 2 * l + 1] as usize].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (signs & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = db * grid1[j] as f32 * s1;
                            y[yi + j + 4] = db * grid2[j] as f32 * s2;
                        }
                        yi += 8;
                    }
                }
            }
            BlockKind::Iq3S => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let mut qs = &blk[2..66];
                let mut qh = &blk[66..74];
                let mut signs = &blk[74..106];
                let scales = &blk[106..110];
                let mut yi = 0usize;
                for ib32 in (0..8).step_by(2) {
                    let db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xF) as i32) as f32;
                    let db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4) as i32) as f32;
                    for l in 0..4 {
                        let i1 = qs[2 * l] as usize | (((qh[0] as usize) << (8 - 2 * l)) & 256);
                        let i2 = qs[2 * l + 1] as usize | (((qh[0] as usize) << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs[l] & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (signs[l] & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = db1 * g1[j] as f32 * s1;
                            y[yi + j + 4] = db1 * g2[j] as f32 * s2;
                        }
                        yi += 8;
                    }
                    qs = &qs[8..];
                    signs = &signs[4..];
                    for l in 0..4 {
                        let i1 = qs[2 * l] as usize | (((qh[1] as usize) << (8 - 2 * l)) & 256);
                        let i2 = qs[2 * l + 1] as usize | (((qh[1] as usize) << (7 - 2 * l)) & 256);
                        let g1 = IQ3S_GRID[i1].to_le_bytes();
                        let g2 = IQ3S_GRID[i2].to_le_bytes();
                        for j in 0..4 {
                            let s1 = if (signs[l] & (1u8 << j)) != 0 { -1.0f32 } else { 1.0f32 };
                            let s2 = if (signs[l] & (1u8 << (j + 4))) != 0 { -1.0f32 } else { 1.0f32 };
                            y[yi + j] = db2 * g1[j] as f32 * s1;
                            y[yi + j + 4] = db2 * g2[j] as f32 * s2;
                        }
                        yi += 8;
                    }
                    qh = &qh[2..];
                    qs = &qs[8..];
                    signs = &signs[4..];
                }
            }
            BlockKind::Iq1S => {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let qs = &blk[2..34];
                let mut yi = 0usize;
                for ib in 0..8 {
                    let qh = read_u16_le(blk, 34 + ib * 2);
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    let delta = if (qh & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                    for l in 0..4 {
                        let idx = qs[ib * 4 + l] as usize | ((((qh >> (3 * l)) & 7) as usize) << 8);
                        let grid = IQ1S_GRID[idx].to_le_bytes();
                        for j in 0..8 {
                            y[yi + j] = dl * ((grid[j] as i8) as f32 + delta);
                        }
                        yi += 8;
                    }
                }
            }
            BlockKind::Iq1M => {
                let qs = &blk[0..32];
                let qh = &blk[32..48];
                let sc = [
                    read_u16_le(blk, 48),
                    read_u16_le(blk, 50),
                    read_u16_le(blk, 52),
                    read_u16_le(blk, 54),
                ];
                let d_bits = (sc[0] >> 12)
                    | ((sc[1] >> 8) & 0x00f0)
                    | ((sc[2] >> 4) & 0x0f00)
                    | (sc[3] & 0xf000);
                let d = f16::from_bits(d_bits).to_f32();
                let mut yi = 0usize;
                for ib in 0..8 {
                    let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 0x7) + 1) as f32;
                    let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1) as f32;
                    let qh0 = qh[ib * 2] as usize;
                    let qh1 = qh[ib * 2 + 1] as usize;
                    let idx = [
                        qs[ib * 4] as usize | ((qh0 << 8) & 0x700),
                        qs[ib * 4 + 1] as usize | ((qh0 << 4) & 0x700),
                        qs[ib * 4 + 2] as usize | ((qh1 << 8) & 0x700),
                        qs[ib * 4 + 3] as usize | ((qh1 << 4) & 0x700),
                    ];
                    let delta = [
                        if (qh0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                        if (qh1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    ];
                    for l in 0..2 {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            y[yi + j] = dl1 * ((grid[j] as i8) as f32 + delta[l]);
                        }
                        yi += 8;
                    }
                    for l in 2..4 {
                        let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                        for j in 0..8 {
                            y[yi + j] = dl2 * ((grid[j] as i8) as f32 + delta[l]);
                        }
                        yi += 8;
                    }
                }
            }
        }
    }
    Ok(())
}

/// CPU decoder mirroring the exact GPU `decode_k32` logic directly from a repacked 16x256 slab.
#[cfg(test)]
pub fn dequantize_repacked_slab_row(
    kind: BlockKind,
    slab: &[u8],
    row_in_tile: usize,
    out: &mut [f32; 256],
) -> Result<()> {
    if row_in_tile >= IQ_TILE {
        bail!("row_in_tile {} >= {}", row_in_tile, IQ_TILE);
    }
    if slab.len() != kind.slab_bytes() {
        bail!("slab.len() {} != expected {}", slab.len(), kind.slab_bytes());
    }
    let r = row_in_tile & 7;
    let is_hi = row_in_tile >= 8;

    match kind {
        BlockKind::Q8_0 => {
            for k32 in 0..8 {
                let dp = read_u32_le(slab, 4096 + (k32 * 8 + r) * 4);
                let d_bits = if is_hi { (dp >> 16) as u16 } else { dp as u16 };
                let d = f16::from_bits(d_bits).to_f32();
                for c in 0..4 {
                    let lane = r * 4 + c;
                    for h in 0..2 {
                        let off = (k32 * 2 + h) * 256 + lane * 8 + if is_hi { 4 } else { 0 };
                        for j in 0..4 {
                            out[k32 * 32 + h * 16 + c * 4 + j] = (slab[off + j] as i8) as f32 * d;
                        }
                    }
                }
            }
        }
        BlockKind::Q2_0 => {
            for k32 in 0..8 {
                let b64 = k32 >> 1;
                let dp = read_u32_le(slab, 1024 + (b64 * 8 + r) * 4);
                let d_bits = if is_hi { (dp >> 16) as u16 } else { dp as u16 };
                let d = f16::from_bits(d_bits).to_f32();
                let q_off = (k32 * 8 + r) * 16 + if is_hi { 8 } else { 0 };
                for c in 0..4 {
                    let b_lo = slab[q_off + c];
                    let b_hi = slab[q_off + 4 + c];
                    for j in 0..4 {
                        let q0 = ((b_lo >> (j * 2)) & 3) as i32 - 1;
                        let q1 = ((b_hi >> (j * 2)) & 3) as i32 - 1;
                        out[k32 * 32 + c * 4 + j] = q0 as f32 * d;
                        out[k32 * 32 + 16 + c * 4 + j] = q1 as f32 * d;
                    }
                }
            }
        }
        BlockKind::Q4K => {
            let hdr_off = 2048 + r * 32 + if is_hi { 16 } else { 0 };
            let hdr = &slab[hdr_off..hdr_off + 16];
            let d = f16::from_le_bytes([hdr[0], hdr[1]]).to_f32();
            let dmin = f16::from_le_bytes([hdr[2], hdr[3]]).to_f32();
            let sc_bytes = &hdr[4..16];
            for k32 in 0..8 {
                let (sc, m) = get_scale_min_k4(k32, sc_bytes);
                let ws = d * sc as f32;
                let wb = -dmin * m as f32;
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let w_off = k4 * 512 + lane * 16 + sub * 8;
                    for h in 0..2 {
                        for j in 0..4 {
                            let byte = slab[w_off + h * 4 + j];
                            let q = if is_hi { byte >> 4 } else { byte & 0x0F };
                            out[k32 * 32 + h * 16 + c * 4 + j] = ws * q as f32 + wb;
                        }
                    }
                }
            }
        }
        BlockKind::Iq4Xs => {
            let hdr_off = 2048 + r * 16 + if is_hi { 8 } else { 0 };
            let hdr = &slab[hdr_off..hdr_off + 8];
            let d = f16::from_le_bytes([hdr[0], hdr[1]]).to_f32();
            let scales_h = read_u16_le(hdr, 2);
            let scales_l = read_u32_le(hdr, 4);
            for k32 in 0..8 {
                let ls = (((scales_l >> (4 * k32)) & 0xF) as i32)
                    | ((((scales_h >> (2 * k32)) & 3) as i32) << 4);
                let ws = d * (ls - 32) as f32;
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let w_off = k4 * 512 + lane * 16 + sub * 8;
                    for h in 0..2 {
                        for j in 0..4 {
                            let byte = slab[w_off + h * 4 + j];
                            let idx = if is_hi { byte >> 4 } else { byte & 0x0F };
                            out[k32 * 32 + h * 16 + c * 4 + j] =
                                ws * KVALUES_IQ4NL[idx as usize] as f32;
                        }
                    }
                }
            }
        }
        BlockKind::Q2K => {
            let dm = read_u32_le(slab, r * 8 + if is_hi { 4 } else { 0 });
            let d = f16::from_bits(dm as u16).to_f32();
            let dmin = f16::from_bits((dm >> 16) as u16).to_f32();
            for k32 in 0..8 {
                let sc_w = read_u32_le(slab, 64 + (k32 * 8 + r) * 4);
                let sc_pair = if is_hi { sc_w >> 16 } else { sc_w & 0xFFFF };
                let sc0 = sc_pair & 0xF;
                let m0 = (sc_pair >> 4) & 0xF;
                let sc1 = (sc_pair >> 8) & 0xF;
                let m1 = (sc_pair >> 12) & 0xF;
                let ws0 = d * sc0 as f32;
                let wb0 = -dmin * m0 as f32;
                let ws1 = d * sc1 as f32;
                let wb1 = -dmin * m1 as f32;
                let q_off = 320 + (k32 * 8 + r) * 16 + if is_hi { 8 } else { 0 };
                for c in 0..4 {
                    let b_lo = slab[q_off + c];
                    let b_hi = slab[q_off + 4 + c];
                    for j in 0..4 {
                        out[k32 * 32 + c * 4 + j] = ws0 * ((b_lo >> (2 * j)) & 3) as f32 + wb0;
                        out[k32 * 32 + 16 + c * 4 + j] = ws1 * ((b_hi >> (2 * j)) & 3) as f32 + wb1;
                    }
                }
            }
        }
        BlockKind::Q3K => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let blk = 32 + k4 * 448;
                let sw = read_u32_le(slab, blk + 384 + sub * 32 + r * 4);
                let sw_row = if is_hi { sw >> 16 } else { sw };
                let sc0 = (sw_row & 0xFF) as i32 - 32;
                let sc1 = ((sw_row >> 8) & 0xFF) as i32 - 32;
                let ws0 = d * sc0 as f32;
                let ws1 = d * sc1 as f32;
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let qw = read_u32_le(slab, blk + sub * 128 + lane * 4);
                    let hw = read_u16_le(slab, blk + 256 + sub * 64 + lane * 2) as u32;
                    let (q_lo, h_lo, q_hi, h_hi) = if is_hi {
                        (
                            (qw >> 16) & 0xFF,
                            (hw >> 8) & 0xF,
                            (qw >> 24) & 0xFF,
                            (hw >> 12) & 0xF,
                        )
                    } else {
                        (qw & 0xFF, hw & 0xF, (qw >> 8) & 0xFF, (hw >> 4) & 0xF)
                    };
                    for j in 0..4 {
                        let q0 = ((q_lo >> (2 * j)) & 3) as i32
                            - if ((h_lo >> j) & 1) != 0 { 0 } else { 4 };
                        let q1 = ((q_hi >> (2 * j)) & 3) as i32
                            - if ((h_hi >> j) & 1) != 0 { 0 } else { 4 };
                        out[k32 * 32 + c * 4 + j] = ws0 * q0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws1 * q1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq2Xxs => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let ax_off = 32 + (k32 * 8 + r) * 16 + if is_hi { 8 } else { 0 };
                let ax0 = read_u32_le(slab, ax_off);
                let ax1 = read_u32_le(slab, ax_off + 4);
                let ws = d * (0.5 + (ax1 >> 28) as f32) * 0.25;
                for c in 0..4 {
                    let l0 = c >> 1;
                    let l1 = 2 + (c >> 1);
                    let wsel = c & 1;
                    let idx0 = ((ax0 >> (8 * l0)) & 0xFF) as usize;
                    let idx1 = ((ax0 >> (8 * l1)) & 0xFF) as usize;
                    let s7_0 = ((ax1 >> (7 * l0)) & 0x7F) as usize;
                    let s7_1 = ((ax1 >> (7 * l1)) & 0x7F) as usize;
                    let g0 = (IQ2XXS_GRID[idx0] >> (32 * wsel)) as u32;
                    let g1 = (IQ2XXS_GRID[idx1] >> (32 * wsel)) as u32;
                    let sg0 = (KSIGNS_IQ2XS[s7_0] >> (4 * wsel)) & 0xF;
                    let sg1 = (KSIGNS_IQ2XS[s7_1] >> (4 * wsel)) & 0xF;
                    for j in 0..4 {
                        let m0 = ((g0 >> (8 * j)) & 0xFF) as i32;
                        let m1 = ((g1 >> (8 * j)) & 0xFF) as i32;
                        let v0 = if (sg0 & (1 << j)) != 0 { -m0 } else { m0 };
                        let v1 = if (sg1 & (1 << j)) != 0 { -m1 } else { m1 };
                        out[k32 * 32 + c * 4 + j] = ws * v0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws * v1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq2Xs => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let sc_w = read_u16_le(slab, 32 + (k32 * 8 + r) * 2);
                let sc_b = if is_hi { (sc_w >> 8) as u8 } else { sc_w as u8 };
                let ws0 = d * (0.5 + (sc_b & 0xF) as f32) * 0.25;
                let ws1 = d * (0.5 + (sc_b >> 4) as f32) * 0.25;
                let q_off = 160 + (k32 * 8 + r) * 16 + if is_hi { 8 } else { 0 };
                for c in 0..4 {
                    let l0 = c >> 1;
                    let l1 = 2 + (c >> 1);
                    let wsel = c & 1;
                    let q0 = read_u16_le(slab, q_off + l0 * 2);
                    let q1 = read_u16_le(slab, q_off + l1 * 2);
                    let g0 = (IQ2XS_GRID[(q0 & 511) as usize] >> (32 * wsel)) as u32;
                    let g1 = (IQ2XS_GRID[(q1 & 511) as usize] >> (32 * wsel)) as u32;
                    let sg0 = (KSIGNS_IQ2XS[(q0 >> 9) as usize] >> (4 * wsel)) & 0xF;
                    let sg1 = (KSIGNS_IQ2XS[(q1 >> 9) as usize] >> (4 * wsel)) & 0xF;
                    for j in 0..4 {
                        let m0 = ((g0 >> (8 * j)) & 0xFF) as i32;
                        let m1 = ((g1 >> (8 * j)) & 0xFF) as i32;
                        let v0 = if (sg0 & (1 << j)) != 0 { -m0 } else { m0 };
                        let v1 = if (sg1 & (1 << j)) != 0 { -m1 } else { m1 };
                        out[k32 * 32 + c * 4 + j] = ws0 * v0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws1 * v1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq2S => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let base = 32 + k4 * 320;
                let hdr = read_u32_le(slab, base + 256 + sub * 32 + r * 4);
                let scr = ((hdr >> 16) & 0xFF) as u8;
                let schi = (hdr >> 24) as u8;
                let sc_b = if is_hi { schi } else { scr };
                let ws0 = d * (0.5 + (sc_b & 0xF) as f32) * 0.25;
                let ws1 = d * (0.5 + (sc_b >> 4) as f32) * 0.25;
                for c in 0..4 {
                    let g = c >> 1;
                    let half = c & 1;
                    let qh_g = ((hdr >> (8 * g)) & 0xFF) as u32;
                    let (hi0, hi1) = if is_hi {
                        ((qh_g >> 4) & 3, (qh_g >> 6) & 3)
                    } else {
                        (qh_g & 3, (qh_g >> 2) & 3)
                    };
                    let w = read_u32_le(slab, base + sub * 64 + (r * 2 + g) * 4);
                    let (lo0, lo1) = if is_hi {
                        (((w >> 16) & 0xFF) as usize, ((w >> 24) & 0xFF) as usize)
                    } else {
                        ((w & 0xFF) as usize, ((w >> 8) & 0xFF) as usize)
                    };
                    let idx0 = lo0 | ((hi0 as usize) << 8);
                    let idx1 = lo1 | ((hi1 as usize) << 8);
                    let lane = r * 4 + c;
                    let s16 = read_u16_le(slab, base + 128 + sub * 64 + lane * 2);
                    let (sg0, sg1) = if is_hi {
                        (((s16 >> 8) & 0xF) as u32, (s16 >> 12) as u32)
                    } else {
                        ((s16 & 0xF) as u32, ((s16 >> 4) & 0xF) as u32)
                    };
                    let g0 = (IQ2S_GRID[idx0] >> (32 * half)) as u32;
                    let g1 = (IQ2S_GRID[idx1] >> (32 * half)) as u32;
                    for j in 0..4 {
                        let m0 = ((g0 >> (8 * j)) & 0xFF) as i32;
                        let m1 = ((g1 >> (8 * j)) & 0xFF) as i32;
                        let v0 = if (sg0 & (1 << j)) != 0 { -m0 } else { m0 };
                        let v1 = if (sg1 & (1 << j)) != 0 { -m1 } else { m1 };
                        out[k32 * 32 + c * 4 + j] = ws0 * v0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws1 * v1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq3Xxs => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let blk = 32 + k4 * 400;
                let ubyte = slab[blk + 384 + r * 2 + sub];
                let raw_usc = if is_hi { ubyte >> 4 } else { ubyte & 0xF };
                let ws = d * (0.5 + raw_usc as f32) * 0.5;
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let idxs = read_u32_le(slab, blk + lane * 8 + sub * 4);
                    let s16 = read_u16_le(slab, blk + 256 + lane * 4 + sub * 2);
                    let (idx0, idx1, sg0, sg1) = if is_hi {
                        (
                            ((idxs >> 16) & 0xFF) as usize,
                            ((idxs >> 24) & 0xFF) as usize,
                            ((s16 >> 8) & 0xF) as u32,
                            ((s16 >> 12) & 0xF) as u32,
                        )
                    } else {
                        (
                            (idxs & 0xFF) as usize,
                            ((idxs >> 8) & 0xFF) as usize,
                            (s16 & 0xF) as u32,
                            ((s16 >> 4) & 0xF) as u32,
                        )
                    };
                    let g0 = IQ3XXS_GRID[idx0];
                    let g1 = IQ3XXS_GRID[idx1];
                    for j in 0..4 {
                        let m0 = ((g0 >> (8 * j)) & 0xFF) as i32;
                        let m1 = ((g1 >> (8 * j)) & 0xFF) as i32;
                        let v0 = if (sg0 & (1 << j)) != 0 { -m0 } else { m0 };
                        let v1 = if (sg1 & (1 << j)) != 0 { -m1 } else { m1 };
                        out[k32 * 32 + c * 4 + j] = ws * v0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws * v1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq3S => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            let sc_u32 = read_u32_le(slab, 32 + r * 8 + if is_hi { 4 } else { 0 });
            for k32 in 0..8 {
                let ls = ((sc_u32 >> (4 * k32)) & 0xF) as i32;
                let ws = d * (1 + 2 * ls) as f32;
                let k4 = k32 >> 1;
                let sub = k32 & 1;
                let blk = 96 + k4 * 416;
                for c in 0..4 {
                    let lane = r * 4 + c;
                    let lows = read_u32_le(slab, blk + lane * 8 + sub * 4);
                    let s16 = read_u16_le(slab, blk + 256 + lane * 4 + sub * 2);
                    let hb = slab[blk + 384 + lane];
                    let h4 = (if sub == 0 { hb & 0xF } else { hb >> 4 }) as u32;
                    let (idx0, idx1, sg0, sg1) = if is_hi {
                        (
                            (((lows >> 16) & 0xFF) | (((h4 >> 2) & 1) << 8)) as usize,
                            (((lows >> 24) & 0xFF) | (((h4 >> 3) & 1) << 8)) as usize,
                            ((s16 >> 8) & 0xF) as u32,
                            ((s16 >> 12) & 0xF) as u32,
                        )
                    } else {
                        (
                            ((lows & 0xFF) | (((h4 & 1) & 1) << 8)) as usize,
                            (((lows >> 8) & 0xFF) | (((h4 >> 1) & 1) << 8)) as usize,
                            (s16 & 0xF) as u32,
                            ((s16 >> 4) & 0xF) as u32,
                        )
                    };
                    let g0 = IQ3S_GRID[idx0];
                    let g1 = IQ3S_GRID[idx1];
                    for j in 0..4 {
                        let m0 = ((g0 >> (8 * j)) & 0xFF) as i32;
                        let m1 = ((g1 >> (8 * j)) & 0xFF) as i32;
                        let v0 = if (sg0 & (1 << j)) != 0 { -m0 } else { m0 };
                        let v1 = if (sg1 & (1 << j)) != 0 { -m1 } else { m1 };
                        out[k32 * 32 + c * 4 + j] = ws * v0 as f32;
                        out[k32 * 32 + 16 + c * 4 + j] = ws * v1 as f32;
                    }
                }
            }
        }
        BlockKind::Iq1S => {
            let dp = read_u32_le(slab, r * 4);
            let d = f16::from_bits(if is_hi { (dp >> 16) as u16 } else { dp as u16 }).to_f32();
            for k32 in 0..8 {
                let q_off = 32 + (k32 * 8 + r) * 8 + if is_hi { 4 } else { 0 };
                let hw = read_u32_le(slab, 544 + (k32 * 8 + r) * 4);
                let h = if is_hi { hw >> 16 } else { hw & 0xFFFF };
                let ws = d * (2 * ((h >> 12) & 7) + 1) as f32;
                let delta = if (h & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                for c in 0..4 {
                    let l0 = c >> 1;
                    let l1 = 2 + (c >> 1);
                    let wsel = c & 1;
                    let idx0 = slab[q_off + l0] as usize | ((((h >> (3 * l0)) & 7) as usize) << 8);
                    let idx1 = slab[q_off + l1] as usize | ((((h >> (3 * l1)) & 7) as usize) << 8);
                    let g0 = (IQ1S_GRID[idx0] >> (32 * wsel)) as u32;
                    let g1 = (IQ1S_GRID[idx1] >> (32 * wsel)) as u32;
                    for j in 0..4 {
                        let v0 = ((g0 >> (8 * j)) & 0xFF) as u8 as i8;
                        let v1 = ((g1 >> (8 * j)) & 0xFF) as u8 as i8;
                        out[k32 * 32 + c * 4 + j] = ws * (v0 as f32 + delta);
                        out[k32 * 32 + 16 + c * 4 + j] = ws * (v1 as f32 + delta);
                    }
                }
            }
        }
        BlockKind::Iq1M => {
            let sc_off = r * 16 + if is_hi { 8 } else { 0 };
            let sc = [
                read_u16_le(slab, sc_off),
                read_u16_le(slab, sc_off + 2),
                read_u16_le(slab, sc_off + 4),
                read_u16_le(slab, sc_off + 6),
            ];
            let d_bits = (sc[0] >> 12)
                | ((sc[1] >> 8) & 0x00f0)
                | ((sc[2] >> 4) & 0x0f00)
                | (sc[3] & 0xf000);
            let d = f16::from_bits(d_bits).to_f32();
            for k32 in 0..8 {
                let ws0 = d * (2 * ((sc[k32 / 2] >> (6 * (k32 % 2))) & 7) + 1) as f32;
                let ws1 = d * (2 * ((sc[k32 / 2] >> (6 * (k32 % 2) + 3)) & 7) + 1) as f32;
                let q_off = 128 + (k32 * 8 + r) * 8 + if is_hi { 4 } else { 0 };
                let hw = read_u32_le(slab, 640 + (k32 * 8 + r) * 4);
                let h = if is_hi { hw >> 16 } else { hw & 0xFFFF };
                let qh0 = h & 0xFF;
                let qh1 = (h >> 8) & 0xFF;
                let deltas = [
                    if (qh0 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                    if (qh0 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                    if (qh1 & 0x08) != 0 { -0.125f32 } else { 0.125f32 },
                    if (qh1 & 0x80) != 0 { -0.125f32 } else { 0.125f32 },
                ];
                let idxs = [
                    slab[q_off] as usize | (((qh0 << 8) & 0x700) as usize),
                    slab[q_off + 1] as usize | (((qh0 << 4) & 0x700) as usize),
                    slab[q_off + 2] as usize | (((qh1 << 8) & 0x700) as usize),
                    slab[q_off + 3] as usize | (((qh1 << 4) & 0x700) as usize),
                ];
                for c in 0..4 {
                    let l0 = c >> 1;
                    let l1 = 2 + (c >> 1);
                    let wsel = c & 1;
                    let g0 = (IQ1S_GRID[idxs[l0]] >> (32 * wsel)) as u32;
                    let g1 = (IQ1S_GRID[idxs[l1]] >> (32 * wsel)) as u32;
                    for j in 0..4 {
                        let v0 = ((g0 >> (8 * j)) & 0xFF) as u8 as i8;
                        let v1 = ((g1 >> (8 * j)) & 0xFF) as u8 as i8;
                        out[k32 * 32 + c * 4 + j] = ws0 * (v0 as f32 + deltas[l0]);
                        out[k32 * 32 + 16 + c * 4 + j] = ws1 * (v1 as f32 + deltas[l1]);
                    }
                }
            }
        }
    }
    Ok(())
}
