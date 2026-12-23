use crate::config::ModelConfig;
use crate::cuda::DevBuf;
use crate::gguf::{GgmlType, GgufFile};
use anyhow::{bail, Result};
use half::f16;
use rayon::prelude::*;

pub const GROUP: usize = 256;
pub const TILE: usize = 16;
pub const TILE_W_BYTES: usize = 2048; // 16 rows x 256 cols x 4 bits
pub const TILE_S_BYTES: usize = 32;   // 16 rows x fp16 (ordered [r%8][r/8])
pub const TILE_Z_BYTES: usize = 1024; // 16 rows x 32 groups x fp16 (mma.m16n8k16 A-frag)

/// Number of K-slabs (each slab has <= 32 groups of 256 cols so zero-point mma is <= 2 ops).
#[inline]
pub fn num_slabs(k: usize) -> usize {
    match k {
        33280 => 5, // 130 groups -> 5 x 26
        19968 => 3, // 78 groups  -> 3 x 26
        6656 => 1,  // 26 groups  -> 1 x 26
        4096 => 1,  // 16 groups  -> 1 x 16
        _ => {
            let groups = k / GROUP;
            (groups + 31) / 32
        }
    }
}

/// GPU-resident packed Q4G256_TC matrix ready for sm_86 mma.m16n8k32 + mma.m16n8k16 zero-point fold.
pub struct Q4TcMatrix {
    pub rows: usize,
    pub cols: usize,
    pub slabs: usize,
    pub groups_per_slab: usize,
    pub w: DevBuf,  // [n_tiles][n_groups][32 lanes][64 bytes]
    pub s: DevBuf,  // [n_tiles][n_groups][8 r%8][2 r/8] fp16 (s_eff = s / 16.0)
    pub z: DevBuf,  // [n_tiles][slabs][32 lanes][16 u16 (8 pairs)] fp16 (z = m - 8*s)
}

/// Row-major Q4G256 matrix (for fast token_embd lookup on GPU).
pub struct Q4RowMatrix {
    pub rows: usize,
    pub cols: usize,
    pub qs: DevBuf, // [rows][cols/2] packed u8 (low=even, high=odd)
    pub sm: DevBuf, // [rows][cols/256] (fp16 s, fp16 m) = 4 bytes/group
}

/// Extract uniform (s, m) and 256 raw 4-bit nibbles q[0..256] from one 144-byte Q4_K block.
#[inline]
fn decode_q4k_block(blk: &[u8], q_out: &mut [u8; 256]) -> (f32, f32) {
    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
    let sc = &blk[4..16];
    let sc0 = (sc[0] & 63) as f32;
    let m0 = (sc[4] & 63) as f32;
    let s = d * sc0;
    let m = dmin * m0;

    // Q4_K qs[128] layout: 4 chunks of 64 values (32 bytes each):
    //   first 32 values = low nibbles of bytes [32*c .. 32*c+32]
    //   next  32 values = high nibbles of bytes [32*c .. 32*c+32]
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
    (s, m)
}

/// Repack one or more vertically stacked Q4_K tensors (same K cols, rows multiple of 16)
/// into Q4TcMatrix directly on host in parallel, then upload to GPU.
pub fn pack_q4k_stacked_to_tc(parts: &[(&[u8], usize)], cols: usize) -> Result<Q4TcMatrix> {
    if cols % GROUP != 0 {
        bail!("cols {} not divisible by {}", cols, GROUP);
    }
    let total_rows: usize = parts.iter().map(|(_, r)| *r).sum();
    if total_rows % TILE != 0 {
        bail!("total_rows {} not divisible by {}", total_rows, TILE);
    }

    let n_groups = cols / GROUP;
    let slabs = num_slabs(cols);
    if n_groups % slabs != 0 {
        bail!("n_groups {} not divisible by slabs {}", n_groups, slabs);
    }
    let gps = n_groups / slabs;
    assert!(gps <= 32);

    let n_tiles = total_rows / TILE;
    let row_bytes = n_groups * 144;

    // Build flat row index -> (part_idx, local_row)
    let mut row_map = Vec::with_capacity(total_rows);
    for (pi, &(_, nrows)) in parts.iter().enumerate() {
        for r in 0..nrows {
            row_map.push((pi, r));
        }
    }

    let mut w_host = vec![0u8; n_tiles * n_groups * TILE_W_BYTES];
    let mut s_host = vec![0u16; n_tiles * n_groups * 16];
    let mut z_host = vec![0u16; n_tiles * slabs * 512]; // 512 fp16 = 1024 bytes per (tile, slab)

    w_host
        .par_chunks_mut(n_groups * TILE_W_BYTES)
        .zip(s_host.par_chunks_mut(n_groups * 16))
        .zip(z_host.par_chunks_mut(slabs * 512))
        .enumerate()
        .for_each(|(tile, ((w_tile, s_tile), z_tile))| {
            let mut q_rows = [[0u8; 256]; 16];
            let mut s_rows = [[0.0f32; 32]; 16];
            let mut z_rows = [[0.0f32; 32]; 16];

            for slab in 0..slabs {
                // Zero z_rows for this slab
                for r in 0..16 {
                    for g in 0..32 {
                        z_rows[r][g] = 0.0;
                    }
                }
                for lg in 0..gps {
                    let g = slab * gps + lg;
                    for r in 0..16 {
                        let (pi, lr) = row_map[tile * 16 + r];
                        let off = lr * row_bytes + g * 144;
                        let blk = &parts[pi].0[off..off + 144];
                        let (s, m) = decode_q4k_block(blk, &mut q_rows[r]);
                        s_rows[r][lg] = s;
                        z_rows[r][lg] = m - 8.0 * s;
                    }

                    // Pack scales s_eff = s / 16.0 ordered [r%8][r/8] so lane reads v2.b16 at r*4 bytes
                    let s_dst = &mut s_tile[g * 16..(g + 1) * 16];
                    for r8 in 0..8 {
                        s_dst[r8 * 2] = f16::from_f32(s_rows[r8][lg] * 0.0625).to_bits();
                        s_dst[r8 * 2 + 1] = f16::from_f32(s_rows[r8 + 8][lg] * 0.0625).to_bits();
                    }

                    // Pack 4-bit weights in COALESCED [4 uint4_idx][32 lanes][16 bytes] mma.m16n8k32 A-fragment order!
                    // Each warp uint4 load reads 32 * 16B = 512 contiguous bytes (4 cache lines, 100% coalesced!).
                    //   half_chunk = 0..15 -> u4_idx = half_chunk >> 2 (0..3), word_in_u4 = half_chunk & 3 (0..3)
                    //   each byte: low nibble = (q[r] - 8)&0xF, high nibble = (q[r+8] - 8)&0xF
                    let w_dst = &mut w_tile[g * TILE_W_BYTES..(g + 1) * TILE_W_BYTES];
                    for lane in 0..32 {
                        let r = lane >> 2;
                        let c = lane & 3;
                        for half_chunk in 0..16 {
                            let k0 = half_chunk * 16 + c * 4;
                            let u4_idx = half_chunk >> 2;
                            let w_in_u4 = half_chunk & 3;
                            let w_off = u4_idx * 512 + lane * 16 + w_in_u4 * 4;
                            for j in 0..4 {
                                let lo = q_rows[r][k0 + j].wrapping_sub(8) & 0x0F;
                                let hi = q_rows[r + 8][k0 + j].wrapping_sub(8) & 0x0F;
                                w_dst[w_off + j] = (hi << 4) | lo;
                            }
                        }
                    }
                }

                // Pack Z[16][32] in COALESCED [2 kh][32 lanes][8 u16 = 16 bytes] mma.m16n8k16 A-fragment layout!
                // Each warp uint4 load for kh reads 512 contiguous bytes (100% coalesced!).
                let z_dst = &mut z_tile[slab * 512..(slab + 1) * 512];
                for kh in 0..2 {
                    let g0 = kh * 16;
                    for lane in 0..32 {
                        let r = lane >> 2;
                        let c = lane & 3;
                        let o = kh * 256 + lane * 8;
                        z_dst[o + 0] = f16::from_f32(z_rows[r][g0 + 2 * c]).to_bits();
                        z_dst[o + 1] = f16::from_f32(z_rows[r][g0 + 2 * c + 1]).to_bits();
                        z_dst[o + 2] = f16::from_f32(z_rows[r + 8][g0 + 2 * c]).to_bits();
                        z_dst[o + 3] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 1]).to_bits();
                        z_dst[o + 4] = f16::from_f32(z_rows[r][g0 + 2 * c + 8]).to_bits();
                        z_dst[o + 5] = f16::from_f32(z_rows[r][g0 + 2 * c + 9]).to_bits();
                        z_dst[o + 6] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 8]).to_bits();
                        z_dst[o + 7] = f16::from_f32(z_rows[r + 8][g0 + 2 * c + 9]).to_bits();
                    }
                }
            }
        });

    Ok(Q4TcMatrix {
        rows: total_rows,
        cols,
        slabs,
        groups_per_slab: gps,
        w: DevBuf::from_slice(&w_host)?,
        s: DevBuf::from_slice(&s_host)?,
        z: DevBuf::from_slice(&z_host)?,
    })
}

/// Pack row-major Q4_K tensor (token_embd) into compact 132 B/256 row-major Q4RowMatrix.
pub fn pack_q4k_to_row(src: &[u8], rows: usize, cols: usize) -> Result<Q4RowMatrix> {
    let n_groups = cols / GROUP;
    let row_bytes = n_groups * 144;
    let mut qs_host = vec![0u8; rows * (cols / 2)];
    let mut sm_host = vec![0u16; rows * n_groups * 2];

    qs_host
        .par_chunks_mut(cols / 2)
        .zip(sm_host.par_chunks_mut(n_groups * 2))
        .enumerate()
        .for_each(|(r, (qs_r, sm_r))| {
            let mut q = [0u8; 256];
            for g in 0..n_groups {
                let off = r * row_bytes + g * 144;
                let (s, m) = decode_q4k_block(&src[off..off + 144], &mut q);
                sm_r[g * 2] = f16::from_f32(s).to_bits();
                sm_r[g * 2 + 1] = f16::from_f32(m).to_bits();
                let dst = &mut qs_r[g * 128..(g + 1) * 128];
                for i in 0..128 {
                    dst[i] = q[2 * i] | (q[2 * i + 1] << 4);
                }
            }
        });

    Ok(Q4RowMatrix {
        rows,
        cols,
        qs: DevBuf::from_slice(&qs_host)?,
        sm: DevBuf::from_slice(&sm_host)?,
    })
}

pub struct LayerWeights {
    pub is_swa: bool,
    pub attn_norm: DevBuf,      // [6656] f32
    pub qkvg: Q4TcMatrix,       // [8704, 6656] = Q(4096) | K(256) | V(256) | Gate(4096)
    pub q_norm: DevBuf,         // [128] f32
    pub k_norm: DevBuf,         // [128] f32
    pub wo: Q4TcMatrix,         // [6656, 4096]
    pub post_attn_norm: DevBuf, // [6656] f32
    pub ffn_norm: DevBuf,       // [6656] f32
    pub ffn_gu: Q4TcMatrix,     // [39936, 6656] = Gate(19968) | Up(19968)
    pub ffn_down: Q4TcMatrix,   // [6656, 19968]
    pub post_ffn_norm: DevBuf,  // [6656] f32
}

pub struct TargetWeights {
    pub cfg: ModelConfig,
    pub tok_embd: Q4RowMatrix, // [202048, 6656]
    pub layers: Vec<LayerWeights>,
    pub output_norm: DevBuf,   // [6656] f32
    pub output: Q4TcMatrix,    // [202048, 6656]
}

impl TargetWeights {
    pub fn load(g: &GgufFile, cfg: &ModelConfig) -> Result<Self> {
        let t0 = std::time::Instant::now();
        let (emb_info, emb_bytes) = g.tensor_bytes("token_embd.weight")?;
        if emb_info.ggml_type != GgmlType::Q4K {
            bail!("expected Q4_K token_embd, got {:?}", emb_info.ggml_type);
        }
        let tok_embd = pack_q4k_to_row(&emb_bytes, cfg.n_vocab, cfg.n_embd)?;
        drop(emb_bytes);

        let (_, out_bytes) = g.tensor_bytes("output.weight")?;
        let output = pack_q4k_stacked_to_tc(&[(&out_bytes, cfg.n_vocab)], cfg.n_embd)?;
        drop(out_bytes);
        let output_norm = DevBuf::from_slice(&g.tensor_f32("output_norm.weight")?)?;

        let mut layers = Vec::with_capacity(cfg.n_layer);
        let q_dim = cfg.n_head * cfg.head_dim;
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        for il in 0..cfg.n_layer {
            let p = format!("blk.{}", il);
            let (_, wq) = g.tensor_bytes(&format!("{}.attn_q.weight", p))?;
            let (_, wk) = g.tensor_bytes(&format!("{}.attn_k.weight", p))?;
            let (_, wv) = g.tensor_bytes(&format!("{}.attn_v.weight", p))?;
            let (_, wg) = g.tensor_bytes(&format!("{}.attn_gate.weight", p))?;
            let qkvg = pack_q4k_stacked_to_tc(
                &[(&wq, q_dim), (&wk, kv_dim), (&wv, kv_dim), (&wg, q_dim)],
                cfg.n_embd,
            )?;
            drop((wq, wk, wv, wg));

            let (_, wo_b) = g.tensor_bytes(&format!("{}.attn_output.weight", p))?;
            let wo = pack_q4k_stacked_to_tc(&[(&wo_b, cfg.n_embd)], q_dim)?;
            drop(wo_b);

            let (_, fgate) = g.tensor_bytes(&format!("{}.ffn_gate.weight", p))?;
            let (_, fup) = g.tensor_bytes(&format!("{}.ffn_up.weight", p))?;
            let ffn_gu = pack_q4k_stacked_to_tc(
                &[(&fgate, cfg.n_ff), (&fup, cfg.n_ff)],
                cfg.n_embd,
            )?;
            drop((fgate, fup));

            let (_, fdn) = g.tensor_bytes(&format!("{}.ffn_down.weight", p))?;
            let ffn_down = pack_q4k_stacked_to_tc(&[(&fdn, cfg.n_embd)], cfg.n_ff)?;
            drop(fdn);

            layers.push(LayerWeights {
                is_swa: cfg.is_swa(il),
                attn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_norm.weight", p))?)?,
                qkvg,
                q_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q_norm.weight", p))?)?,
                k_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_k_norm.weight", p))?)?,
                wo,
                post_attn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.post_attention_norm.weight", p))?)?,
                ffn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_norm.weight", p))?)?,
                ffn_gu,
                ffn_down,
                post_ffn_norm: DevBuf::from_slice(&g.tensor_f32(&format!("{}.post_ffw_norm.weight", p))?)?,
            });
        }

        let (free, total) = crate::cuda::vram_info()?;
        tracing::info!(
            "Loaded TargetWeights ({} layers) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB)",
            cfg.n_layer,
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            cfg: cfg.clone(),
            tok_embd,
            layers,
            output_norm,
            output,
        })
    }
}
