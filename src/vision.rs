//! Native 50-Layer ViT-G/14 Vision Encoder for Muse Glimmer 1.5 (sm_86 CUDA)
//!   - Direct Q4_1 / Q8_0 / FP16 Tensor-Core GEMMs with FP32 accumulation (zero FP16 overflow!)
//!   - 37 windowed (32x32 patch windows) + 13 global layers (`il % 4 == 3 || il == 49`)
//!   - Exact 2D axial RoPE, bilinear 32x32 pos_embd, temporal patch_embd sum (.weight + .weight.1)
//!   - Exact channel-outer 2x2 pixel shuffle + mm.0/1/2 projector -> 6656-dim LLM embeddings
//!   - Content-hashed negative token IDs for automatic Radix KV prefix caching!

use crate::cuda::{vram_info, DevBuf, Stream};
use crate::ffi::*;
use crate::gguf::{GgmlType, GgufFile};
use anyhow::{bail, Result};
use half::f16;
use image::imageops::FilterType;
use image::GenericImageView;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::Path;

pub const VIT_N_LAYER: usize = 50;
pub const VIT_D: usize = 1536;
pub const VIT_FF: usize = 8960;
pub const VIT_PATCH: usize = 14;
pub const VIT_MERGE: usize = 2;
pub const VIT_WIN: usize = 32; // 32x32 patch windows!
pub const VIT_CELL: usize = VIT_PATCH * VIT_MERGE; // 28 px
pub const VIT_PATCH_K_PAD: usize = 608; // 588 padded to multiple of 32 (19 * 32 = 608)
const MAX_IMAGE_DIM: u32 = 16_384;
const MAX_IMAGE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;

fn decode_image_checked(raw_bytes: &[u8]) -> Result<image::DynamicImage> {
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_IMAGE_DIM);
    limits.max_image_height = Some(MAX_IMAGE_DIM);
    limits.max_alloc = Some(MAX_IMAGE_ALLOC_BYTES);
    let mut reader = image::ImageReader::new(std::io::Cursor::new(raw_bytes)).with_guessed_format()?;
    reader.limits(limits);
    Ok(reader.decode()?)
}

#[inline]
fn wt_code(t: GgmlType) -> Result<i32> {
    match t {
        GgmlType::Q4_1 => Ok(0),
        GgmlType::Q8_0 => Ok(1),
        GgmlType::F16 | GgmlType::BF16 => Ok(2),
        _ => bail!("unsupported ViT weight type {:?}", t),
    }
}

fn load_vit_weight(g: &GgufFile, name: &str) -> Result<(DevBuf, i32)> {
    let (info, bytes) = g.tensor_bytes(name)?;
    let wt = wt_code(info.ggml_type)?;
    if info.ggml_type == GgmlType::BF16 {
        let src: &[u16] = bytemuck::cast_slice(&bytes);
        let dst: Vec<u16> = src
            .iter()
            .map(|&b| f16::from_f32(f32::from_bits((b as u32) << 16)).to_bits())
            .collect();
        Ok((DevBuf::from_slice(&dst)?, 2))
    } else {
        Ok((DevBuf::from_slice(&bytes)?, wt))
    }
}

pub struct VitLayerWeights {
    pub ln1_w: DevBuf,
    pub ln1_b: DevBuf,
    pub q_w: DevBuf,
    pub q_wt: i32,
    pub q_b: DevBuf,
    pub k_w: DevBuf,
    pub k_wt: i32,
    pub k_b: DevBuf,
    pub v_w: DevBuf,
    pub v_wt: i32,
    pub v_b: DevBuf,
    pub out_w: DevBuf,
    pub out_wt: i32,
    pub out_b: DevBuf,
    pub ln2_w: DevBuf,
    pub ln2_b: DevBuf,
    pub up_w: DevBuf,
    pub up_wt: i32,
    pub up_b: DevBuf,
    pub dn_w: DevBuf,
    pub dn_wt: i32,
    pub dn_b: DevBuf,
}

pub struct EncodedImage {
    pub n_tokens: usize,
    pub grid_w: usize,
    pub grid_h: usize,
    pub content_hash: u64,
    pub token_ids: Vec<i32>, // Negative content-hashed IDs for Radix KV cache!
    pub embds_f16: Vec<u16>, // [n_tokens, 6656] FP16 on host (or copied directly to GPU!)
}

pub struct VisionEncoder {
    pub patch_w_f16: DevBuf,   // [1536, 608] FP16 (sum of .weight + .weight.1, zero-padded 588->608)
    pub pos_embd_host: Vec<f32>, // [1024, 1536] F32 (32x32 learned grid)
    pub pre_ln_w: DevBuf,
    pub pre_ln_b: DevBuf,
    pub post_ln_w: DevBuf,
    pub post_ln_b: DevBuf,
    pub layers: Vec<VitLayerWeights>,
    pub mm0_w: DevBuf, // [4096, 6144] FP16
    pub mm1_w: DevBuf, // [4096, 4096] FP16
    pub mm2_w: DevBuf, // [6656, 4096] FP16
    pub stream: Stream,
}

/// Compute ViT-G/14 resized dimensions snapped to `VIT_CELL = 28` px while
/// guaranteeing `rw >= 28`, `rh >= 28`, and `rw * rh <= max_pixels` even for
/// extreme aspect ratios (e.g., `50000x10` rounding up to `50008x28`).
pub(crate) fn compute_vit_dims(orig_w: u32, orig_h: u32, max_pixels: usize) -> (u32, u32) {
    let w = orig_w.max(1);
    let h = orig_h.max(1);
    let cell_u32 = VIT_CELL as u32;
    let cell_u64 = VIT_CELL as u64;
    let cell_f64 = VIT_CELL as f64;
    let max_px = (max_pixels as u64).max(cell_u64 * cell_u64);
    let area = (w as f64) * (h as f64);
    let scale = if area > max_px as f64 {
        (max_px as f64 / area).sqrt()
    } else {
        1.0
    };
    let mut rw = ((w as f64 * scale) / cell_f64).round().max(1.0) as u32 * cell_u32;
    let mut rh = ((h as f64 * scale) / cell_f64).round().max(1.0) as u32 * cell_u32;
    while (rw as u64) * (rh as u64) > max_px {
        if rw >= rh && rw > cell_u32 {
            let cap = ((max_px / (rh as u64)) / cell_u64).max(1) as u32 * cell_u32;
            rw = cap.min(rw - cell_u32);
        } else if rh > cell_u32 {
            let cap = ((max_px / (rw as u64)) / cell_u64).max(1) as u32 * cell_u32;
            rh = cap.min(rh - cell_u32);
        } else {
            break;
        }
    }
    (rw, rh)
}

/// Composite transparent pixels onto white (`[255, 255, 255]`) before
/// resizing so Lanczos resampling never bleeds uninitialized RGB from
/// transparent regions into opaque edges.
fn composite_onto_white(img: &image::DynamicImage) -> image::RgbImage {
    if !img.color().has_alpha() {
        return img.to_rgb8();
    }
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = image::RgbImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = src[3] as u32;
        let inv_a = 255 - a;
        let r = (src[0] as u32 * a + 255 * inv_a + 127) / 255;
        let g = (src[1] as u32 * a + 255 * inv_a + 127) / 255;
        let b = (src[2] as u32 * a + 255 * inv_a + 127) / 255;
        *dst = image::Rgb([r as u8, g as u8, b as u8]);
    }
    out
}

/// Vision encoder whose weights wait in pageable host RAM (`Vec<u8>`, 0 MiB
/// WDDM shared GPU memory on Windows) and occupy VRAM only while images are
/// encoded.
pub struct ParkedVision {
    enc: VisionEncoder,
    host: Vec<u8>,
    on_gpu: bool,
}

impl ParkedVision {
    pub fn load(path: &Path) -> Result<Self> {
        let mut enc = VisionEncoder::load(path)?;
        let total: usize = enc
            .weight_bufs_mut()
            .iter()
            .map(|b| b.bytes.next_multiple_of(256))
            .sum();
        let mut host = vec![0u8; total];
        let mut off = 0usize;
        for b in enc.weight_bufs_mut() {
            b.copy_to_host(&mut host[off..off + b.bytes])?;
            off += b.bytes.next_multiple_of(256);
        }
        let mut parked = Self { enc, host, on_gpu: true };
        parked.release();
        Ok(parked)
    }

    /// VRAM the weights need while loaded.
    pub fn weight_bytes(&self) -> usize {
        self.host.len()
    }

    /// Encoder with its weights on the GPU. Call `release` once all waiting images are encoded.
    pub fn on_gpu(&mut self) -> Result<&VisionEncoder> {
        if !self.on_gpu {
            let t0 = std::time::Instant::now();
            self.on_gpu = true; // ensure partial uploads are released on error
            if let Err(e) = self.upload() {
                self.release();
                return Err(e);
            }
            tracing::info!(
                "vision weights: {} MiB copied from host RAM in {:.0} ms, free VRAM {} MiB",
                self.host.len() >> 20,
                t0.elapsed().as_secs_f64() * 1e3,
                vram_info()?.0 >> 20
            );
        }
        Ok(&self.enc)
    }

    fn upload(&mut self) -> Result<()> {
        let stream = self.enc.stream.raw;
        let host = &self.host;
        let mut off = 0usize;
        for b in self.enc.weight_bufs_mut() {
            *b = DevBuf::alloc(b.bytes)?;
            b.copy_from_host_async(&host[off..off + b.bytes], stream)?;
            off += b.bytes.next_multiple_of(256);
        }
        self.enc.stream.sync()
    }

    /// Free the GPU buffers; the copy in host RAM stays.
    pub fn release(&mut self) {
        if self.on_gpu {
            let _ = self.enc.stream.sync();
            for b in self.enc.weight_bufs_mut() {
                *b = DevBuf { ptr: std::ptr::null_mut(), bytes: b.bytes };
            }
            self.on_gpu = false;
        }
    }
}

impl VisionEncoder {
    /// Every weight buffer on the GPU, always in the same order.
    fn weight_bufs_mut(&mut self) -> Vec<&mut DevBuf> {
        let mut v = vec![
            &mut self.patch_w_f16,
            &mut self.pre_ln_w,
            &mut self.pre_ln_b,
            &mut self.post_ln_w,
            &mut self.post_ln_b,
            &mut self.mm0_w,
            &mut self.mm1_w,
            &mut self.mm2_w,
        ];
        for l in &mut self.layers {
            v.extend([
                &mut l.ln1_w, &mut l.ln1_b, &mut l.q_w, &mut l.q_b, &mut l.k_w, &mut l.k_b,
                &mut l.v_w, &mut l.v_b, &mut l.out_w, &mut l.out_b, &mut l.ln2_w, &mut l.ln2_b,
                &mut l.up_w, &mut l.up_b, &mut l.dn_w, &mut l.dn_b,
            ]);
        }
        v
    }

    pub fn load(path: &Path) -> Result<Self> {
        let t0 = std::time::Instant::now();
        // Fail fast BEFORE allocating the ~350 CUDA buffers (~1.87 GiB) if headroom is already
        // too tight, so a rejected swap never leaves WDDM driver tracking leaks behind!
        let (free_pre, total_pre) = vram_info()?;
        const MIN_FREE_BEFORE_VIT: usize = 2_250 * 1024 * 1024;
        if free_pre < MIN_FREE_BEFORE_VIT {
            bail!(
                "insufficient VRAM headroom before VisionEncoder load: only {:.2}/{:.2} GiB free (< 2.20 GiB required before allocating vision encoder weights; free VRAM or swap the DFlash drafter out first)",
                free_pre as f64 / (1024.0 * 1024.0 * 1024.0),
                total_pre as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        let g = GgufFile::open(path, false)?;
        crate::iq::validate_mmproj_compat(&g)?;

        // Fold temporal Conv3d (v.patch_embd.weight + v.patch_embd.weight.1) for still images!
        // GGUF tensor shape is [14, 14, 3, 1536] -> 1536 rows of 588 F32 values (channel-major: c, py, px)
        let pw0 = g.tensor_f32("v.patch_embd.weight")?;
        let pw1 = g.tensor_f32("v.patch_embd.weight.1").ok();
        let mut pw_pad = vec![0u16; VIT_D * VIT_PATCH_K_PAD];
        for r in 0..VIT_D {
            for k in 0..588 {
                let mut v = pw0[r * 588 + k];
                if let Some(ref p1) = pw1 {
                    v += p1[r * 588 + k];
                }
                pw_pad[r * VIT_PATCH_K_PAD + k] = f16::from_f32(v).to_bits();
            }
        }
        let patch_w_f16 = DevBuf::from_slice(&pw_pad)?;
        drop((pw0, pw1, pw_pad));

        let pos_embd_host = g.tensor_f32("v.position_embd.weight")?;
        let pre_ln_w = DevBuf::from_slice(&g.tensor_f32("v.pre_ln.weight")?)?;
        let pre_ln_b = DevBuf::from_slice(&g.tensor_f32("v.pre_ln.bias")?)?;
        let post_ln_w = DevBuf::from_slice(&g.tensor_f32("v.post_ln.weight")?)?;
        let post_ln_b = DevBuf::from_slice(&g.tensor_f32("v.post_ln.bias")?)?;

        let mut layers = Vec::with_capacity(VIT_N_LAYER);
        for il in 0..VIT_N_LAYER {
            let p = format!("v.blk.{}", il);
            let (q_w, q_wt) = load_vit_weight(&g, &format!("{}.attn_q.weight", p))?;
            let (k_w, k_wt) = load_vit_weight(&g, &format!("{}.attn_k.weight", p))?;
            let (v_w, v_wt) = load_vit_weight(&g, &format!("{}.attn_v.weight", p))?;
            let (out_w, out_wt) = load_vit_weight(&g, &format!("{}.attn_out.weight", p))?;
            let (up_w, up_wt) = load_vit_weight(&g, &format!("{}.ffn_up.weight", p))?;
            let (dn_w, dn_wt) = load_vit_weight(&g, &format!("{}.ffn_down.weight", p))?;

            layers.push(VitLayerWeights {
                ln1_w: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ln1.weight", p))?)?,
                ln1_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ln1.bias", p))?)?,
                q_w, q_wt,
                q_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_q.bias", p))?)?,
                k_w, k_wt,
                k_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_k.bias", p))?)?,
                v_w, v_wt,
                v_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_v.bias", p))?)?,
                out_w, out_wt,
                out_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.attn_out.bias", p))?)?,
                ln2_w: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ln2.weight", p))?)?,
                ln2_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ln2.bias", p))?)?,
                up_w, up_wt,
                up_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_up.bias", p))?)?,
                dn_w, dn_wt,
                dn_b: DevBuf::from_slice(&g.tensor_f32(&format!("{}.ffn_down.bias", p))?)?,
            });
        }

        let (mm0_w, _) = load_vit_weight(&g, "mm.0.weight")?;
        let (mm1_w, _) = load_vit_weight(&g, "mm.1.weight")?;
        let (mm2_w, _) = load_vit_weight(&g, "mm.2.weight")?;
        drop(g);

        let stream = Stream::new()?;
        let (free, total) = vram_info()?;
        const MIN_FREE_AFTER_VIT: usize = 512 * 1024 * 1024;
        if free < MIN_FREE_AFTER_VIT {
            bail!(
                "insufficient VRAM headroom after VisionEncoder load: only {:.2}/{:.2} GiB free (< 0.50 GiB dedicated VRAM guard to prevent WDDM shared-VRAM spillover); free VRAM before loading the vision encoder",
                free as f64 / (1024.0 * 1024.0 * 1024.0),
                total as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        tracing::info!(
            "Loaded VisionEncoder (50L ViT-G/14 Q4_1/Q8_0/FP16) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB, >= 0.50 GiB WDDM guard OK)",
            t0.elapsed().as_secs_f64(),
            (total - free) as f64 / (1024.0 * 1024.0 * 1024.0),
            total as f64 / (1024.0 * 1024.0 * 1024.0),
            free as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        Ok(Self {
            patch_w_f16,
            pos_embd_host,
            pre_ln_w,
            pre_ln_b,
            post_ln_w,
            post_ln_b,
            layers,
            mm0_w,
            mm1_w,
            mm2_w,
            stream,
        })
    }

    /// Encode raw image bytes (PNG/JPEG/WebP/BMP) into [n_tokens, 6656] FP16 embeddings
    /// with deterministic negative content-hashed token IDs for automatic Radix KV prefix caching!
    pub fn encode_image_bytes(&self, raw_bytes: &[u8], max_pixels: usize) -> Result<EncodedImage> {
        let t0 = std::time::Instant::now();
        let img = decode_image_checked(raw_bytes)?;
        let (orig_w, orig_h) = img.dimensions();
        if orig_w == 0 || orig_h == 0 {
            bail!("invalid image dimensions: {}x{}", orig_w, orig_h);
        }

        // Preserve aspect ratio, cap total pixels to `max_pixels` (e.g. 896*896 = 802816 or 1920*1080),
        // and snap both dims to multiples of VIT_CELL = 28 px without exceeding `max_pixels`.
        let (rw, rh) = compute_vit_dims(orig_w, orig_h, max_pixels);

        let rgb = composite_onto_white(&img);
        let resized = if rw != orig_w || rh != orig_h {
            image::imageops::resize(&rgb, rw, rh, FilterType::Lanczos3)
        } else {
            rgb
        };

        let grid_w = (rw as usize) / VIT_PATCH;
        let grid_h = (rh as usize) / VIT_PATCH;
        let n_patches = grid_w * grid_h;
        let n_out = (grid_w / VIT_MERGE) * (grid_h / VIT_MERGE);

        // Compute content hash for deterministic negative image token IDs
        let mut h_acc = 0xcbf2_9ce4_8422_2325u64 ^ ((rw as u64) << 32) ^ (rh as u64);
        for &b in resized.as_raw() {
            h_acc ^= b as u64;
            h_acc = h_acc.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let mut token_ids = Vec::with_capacity(n_out);
        for i in 0..n_out {
            let mut z = h_acc.wrapping_add(((i + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            let neg_id = (i32::MIN) | ((z >> 33) as i32);
            token_ids.push(neg_id);
        }

        // 1. Parallel Rayon patch extraction [n_patches, 608] FP16 in CHW order
        let raw = resized.as_raw();
        let mut patch_in = vec![0u16; n_patches * VIT_PATCH_K_PAD];
        let norm_scale = 2.0f32 / 255.0f32;
        let rw_us = rw as usize;
        patch_in
            .par_chunks_mut(VIT_PATCH_K_PAD)
            .enumerate()
            .for_each(|(p_idx, dst)| {
                let py = p_idx / grid_w;
                let px = p_idx % grid_w;
                for c in 0..3 {
                    for dy in 0..VIT_PATCH {
                        let y = py * VIT_PATCH + dy;
                        for dx in 0..VIT_PATCH {
                            let x = px * VIT_PATCH + dx;
                            let v = raw[(y * rw_us + x) * 3 + c] as f32 * norm_scale - 1.0f32;
                            dst[c * 196 + dy * VIT_PATCH + dx] = f16::from_f32(v).to_bits();
                        }
                    }
                }
            });

        // 2. Parallel Rayon bilinear interpolation of 32x32 learned pos_embd to (grid_w, grid_h)
        let mut pos_interp = vec![0.0f32; n_patches * VIT_D];
        let pos_host = &self.pos_embd_host;
        pos_interp
            .par_chunks_mut(VIT_D)
            .enumerate()
            .for_each(|(p_idx, dst)| {
                let py = p_idx / grid_w;
                let px = p_idx % grid_w;
                let fy = ((py as f32 + 0.5) * 32.0 / (grid_h as f32) - 0.5).clamp(0.0, 31.0);
                let y0 = (fy.floor() as usize).min(31);
                let y1 = (y0 + 1).min(31);
                let wy1 = fy - y0 as f32;
                let wy0 = 1.0 - wy1;
                let fx = ((px as f32 + 0.5) * 32.0 / (grid_w as f32) - 0.5).clamp(0.0, 31.0);
                let x0 = (fx.floor() as usize).min(31);
                let x1 = (x0 + 1).min(31);
                let wx1 = fx - x0 as f32;
                let wx0 = 1.0 - wx1;

                let w00 = wy0 * wx0;
                let w01 = wy0 * wx1;
                let w10 = wy1 * wx0;
                let w11 = wy1 * wx1;
                let p00 = &pos_host[(y0 * 32 + x0) * VIT_D..];
                let p01 = &pos_host[(y0 * 32 + x1) * VIT_D..];
                let p10 = &pos_host[(y1 * 32 + x0) * VIT_D..];
                let p11 = &pos_host[(y1 * 32 + x1) * VIT_D..];
                for d in 0..VIT_D {
                    dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
                }
            });

        // 3. Build 32x32 window grouping permutation (`sp_perm`, `inv_perm`, `pos_w`, `pos_h`, `win_bounds`)
        let mut sp_perm = Vec::with_capacity(n_patches);
        let mut inv_perm = vec![0i32; n_patches];
        let mut pos_w = Vec::with_capacity(n_patches);
        let mut pos_h = Vec::with_capacity(n_patches);
        let mut win_bounds = Vec::with_capacity(n_patches * 2); // int2(beg, end)

        let n_wy = grid_h.div_ceil(VIT_WIN);
        let n_wx = grid_w.div_ceil(VIT_WIN);
        for wy in 0..n_wy {
            for wx in 0..n_wx {
                let beg = sp_perm.len() as i32;
                let y_lo = wy * VIT_WIN;
                let y_hi = (y_lo + VIT_WIN).min(grid_h);
                let x_lo = wx * VIT_WIN;
                let x_hi = (x_lo + VIT_WIN).min(grid_w);
                for py in y_lo..y_hi {
                    for px in x_lo..x_hi {
                        let raster_idx = py * grid_w + px;
                        let win_idx = sp_perm.len();
                        sp_perm.push(raster_idx as i32);
                        inv_perm[raster_idx] = win_idx as i32;
                        pos_w.push((px + 1) as i32);
                        pos_h.push((py + 1) as i32);
                    }
                }
                let end = sp_perm.len() as i32;
                for _ in beg..end {
                    win_bounds.push(beg);
                    win_bounds.push(end);
                }
            }
        }

        // Build 2x2 spatial pixel-shuffle gather table (`ds_perm`) in raster order!
        let mut ds_perm = Vec::with_capacity(n_patches);
        for my in 0..(grid_h / VIT_MERGE) {
            for mx in 0..(grid_w / VIT_MERGE) {
                for dy in 0..VIT_MERGE {
                    for dx in 0..VIT_MERGE {
                        let py = my * VIT_MERGE + dy;
                        let px = mx * VIT_MERGE + dx;
                        ds_perm.push((py * grid_w + px) as i32);
                    }
                }
            }
        }

        // 4. Allocate transient per-image GPU scratch (dropped right after encode -> ZERO VRAM leak!)
        let patch_in_dev = DevBuf::from_slice(&patch_in)?;
        let pos_embd_dev = DevBuf::from_slice(&pos_interp)?;
        let sp_perm_dev = DevBuf::from_slice(&sp_perm)?;
        let inv_perm_dev = DevBuf::from_slice(&inv_perm)?;
        let ds_perm_dev = DevBuf::from_slice(&ds_perm)?;
        let pos_w_dev = DevBuf::from_slice(&pos_w)?;
        let pos_h_dev = DevBuf::from_slice(&pos_h)?;
        let win_bounds_dev = DevBuf::from_slice(&win_bounds)?;

        let patch_proj_dev = DevBuf::alloc(n_patches * VIT_D * 4)?; // FP32
        let h_dev = DevBuf::alloc(n_patches * VIT_D * 4)?;          // FP32 residual
        let x_f16 = DevBuf::alloc(n_patches * VIT_D * 2)?;          // FP16 norm input
        let q_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        let k_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        let v_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        let attn_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        // Slice FFN to <= 4096 patches to cap transient VRAM even at 1080p/4K!
        let ffn_slice = n_patches.min(4096);
        let ffn_mid = DevBuf::alloc(ffn_slice * VIT_FF * 2)?;

        let s = self.stream.raw;
        let attn_scale = 1.0f32 / (96.0f32).sqrt();

        unsafe {
            // Patch projection -> FP32 + pos_embd + window permute + pre_ln
            glimmer_vit_gemm(
                self.patch_w_f16.ptr, patch_in_dev.ptr, std::ptr::null(), patch_proj_dev.ptr,
                n_patches as i32, VIT_D as i32, VIT_PATCH_K_PAD as i32, 2, 3, s,
            );
            glimmer_vit_add_pos_permute(
                patch_proj_dev.as_ptr(), pos_embd_dev.as_ptr(), sp_perm_dev.as_ptr(),
                h_dev.as_mut_ptr(), n_patches as i32, s,
            );
            glimmer_vit_layernorm_inplace(
                h_dev.as_mut_ptr(), self.pre_ln_w.as_ptr(), self.pre_ln_b.as_ptr(),
                n_patches as i32, VIT_D as i32, 1e-5, s,
            );

            // 50 ViT-G/14 Blocks!
            for (il, layer) in self.layers.iter().enumerate() {
                let is_global = (il % 4 == 3) || (il == VIT_N_LAYER - 1);

                glimmer_vit_layernorm_f16(
                    h_dev.as_ptr(), layer.ln1_w.as_ptr(), layer.ln1_b.as_ptr(),
                    x_f16.ptr, n_patches as i32, VIT_D as i32, 1e-5, s,
                );
                glimmer_vit_gemm(
                    layer.q_w.ptr, x_f16.ptr, layer.q_b.as_ptr(), q_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.q_wt, 0, s,
                );
                glimmer_vit_gemm(
                    layer.k_w.ptr, x_f16.ptr, layer.k_b.as_ptr(), k_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.k_wt, 0, s,
                );
                glimmer_vit_gemm(
                    layer.v_w.ptr, x_f16.ptr, layer.v_b.as_ptr(), v_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.v_wt, 0, s,
                );
                glimmer_vit_rope_2d(
                    q_dev.ptr, k_dev.ptr, pos_w_dev.as_ptr(), pos_h_dev.as_ptr(),
                    n_patches as i32, 10000.0, s,
                );
                let wb_ptr = if is_global { std::ptr::null() } else { win_bounds_dev.ptr };
                glimmer_vit_flash_attn(
                    q_dev.ptr, k_dev.ptr, v_dev.ptr, wb_ptr, attn_dev.ptr,
                    n_patches as i32, attn_scale, s,
                );
                glimmer_vit_gemm(
                    layer.out_w.ptr, attn_dev.ptr, layer.out_b.as_ptr(), h_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.out_wt, 2, s,
                );

                // FFN (sliced <= 4096 patches)
                glimmer_vit_layernorm_f16(
                    h_dev.as_ptr(), layer.ln2_w.as_ptr(), layer.ln2_b.as_ptr(),
                    x_f16.ptr, n_patches as i32, VIT_D as i32, 1e-5, s,
                );
                let mut off = 0usize;
                while off < n_patches {
                    let cnt = (n_patches - off).min(ffn_slice);
                    let x_sub = (x_f16.ptr as *const u8).add(off * VIT_D * 2) as *const c_void;
                    let h_sub = (h_dev.ptr as *mut u8).add(off * VIT_D * 4) as *mut c_void;
                    glimmer_vit_gemm(
                        layer.up_w.ptr, x_sub, layer.up_b.as_ptr(), ffn_mid.ptr,
                        cnt as i32, VIT_FF as i32, VIT_D as i32, layer.up_wt, 1, s,
                    );
                    glimmer_vit_gemm(
                        layer.dn_w.ptr, ffn_mid.ptr, layer.dn_b.as_ptr(), h_sub,
                        cnt as i32, VIT_D as i32, VIT_FF as i32, layer.dn_wt, 2, s,
                    );
                    off += cnt;
                }
            }

            // Post-LN -> Channel-outer 2x2 pixel shuffle -> mm.0 (GELU) -> mm.1 (GELU) -> mm.2 (6656)!
            glimmer_vit_layernorm_inplace(
                h_dev.as_mut_ptr(), self.post_ln_w.as_ptr(), self.post_ln_b.as_ptr(),
                n_patches as i32, VIT_D as i32, 1e-5, s,
            );
        }

        // Drop large intermediate buffers BEFORE allocating projector buffers (minimal peak VRAM!)
        drop((patch_in_dev, pos_embd_dev, sp_perm_dev, pos_w_dev, pos_h_dev, win_bounds_dev, patch_proj_dev, x_f16, q_dev, k_dev, v_dev, attn_dev, ffn_mid));

        let shuf_dev = DevBuf::alloc(n_out * (VIT_D * 4) * 2)?; // [n_out, 6144] FP16
        let mm0_out  = DevBuf::alloc(n_out * 4096 * 2)?;
        let mm1_out  = DevBuf::alloc(n_out * 4096 * 2)?;
        let mm2_out  = DevBuf::alloc(n_out * 6656 * 2)?;

        unsafe {
            glimmer_vit_pixel_shuffle(
                h_dev.as_ptr(), inv_perm_dev.as_ptr(), ds_perm_dev.as_ptr(),
                shuf_dev.ptr, n_out as i32, s,
            );
            glimmer_vit_gemm(
                self.mm0_w.ptr, shuf_dev.ptr, std::ptr::null(), mm0_out.ptr,
                n_out as i32, 4096, 6144, 2, 1, s,
            );
            glimmer_vit_gemm(
                self.mm1_w.ptr, mm0_out.ptr, std::ptr::null(), mm1_out.ptr,
                n_out as i32, 4096, 4096, 2, 1, s,
            );
            glimmer_vit_gemm(
                self.mm2_w.ptr, mm1_out.ptr, std::ptr::null(), mm2_out.ptr,
                n_out as i32, 6656, 4096, 2, 0, s,
            );
        }

        self.stream.sync()?;
        let mut embds_f16 = vec![0u16; n_out * 6656];
        mm2_out.copy_to_host(bytemuck::cast_slice_mut(&mut embds_f16))?;

        tracing::info!(
            "Vision encoded {}x{} -> {}x{} ({} patches -> {} tok) in {:.1} ms",
            orig_w, orig_h, rw, rh, n_patches, n_out, t0.elapsed().as_secs_f64() * 1000.0
        );

        Ok(EncodedImage {
            n_tokens: n_out,
            grid_w,
            grid_h,
            content_hash: h_acc,
            token_ids,
            embds_f16,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_vit_dims_clamps_extreme_aspect_ratios() {
        let max_px = 896 * 896;
        for (w, h) in [(50_000, 10), (10, 50_000), (100_000, 1), (896, 896), (1920, 1080)] {
            let (rw, rh) = compute_vit_dims(w, h, max_px);
            assert_eq!(rw % VIT_CELL as u32, 0, "{w}x{h} -> {rw}x{rh}");
            assert_eq!(rh % VIT_CELL as u32, 0, "{w}x{h} -> {rw}x{rh}");
            assert!(rw >= VIT_CELL as u32 && rh >= VIT_CELL as u32);
            assert!((rw as u64) * (rh as u64) <= max_px as u64, "{w}x{h} -> {rw}x{rh}");
        }
    }

    #[test]
    fn composite_onto_white_handles_transparent_pixels() {
        let mut rgba = image::RgbaImage::new(2, 1);
        rgba.put_pixel(0, 0, image::Rgba([12, 34, 56, 0])); // fully transparent garbage RGB
        rgba.put_pixel(1, 0, image::Rgba([10, 20, 30, 255])); // opaque
        let rgb = composite_onto_white(&image::DynamicImage::ImageRgba8(rgba));
        assert_eq!(rgb.get_pixel(0, 0).0, [255, 255, 255]);
        assert_eq!(rgb.get_pixel(1, 0).0, [10, 20, 30]);
    }

    #[test]
    fn decode_image_checked_enforces_dimension_limits() {
        // Encode a 1x1 PNG -> passes limits cleanly.
        let mut buf = Vec::new();
        let img = image::RgbImage::from_pixel(1, 1, image::Rgb([1, 2, 3]));
        img.write_to(&mut std::io::Cursor::new(&mut buf), image::ImageFormat::Png).unwrap();
        assert_eq!(decode_image_checked(&buf).unwrap().dimensions(), (1, 1));
        // Mutate IHDR width to MAX_IMAGE_DIM + 1 -> rejected by ImageReader::limits.
        buf[16..20].copy_from_slice(&(MAX_IMAGE_DIM + 1).to_be_bytes());
        assert!(decode_image_checked(&buf).is_err());
    }
}
