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
/// Host-buffer stride alignment for every staged weight.
pub const HOST_ALIGN: usize = 256;
/// Free-VRAM guard required on top of `weight_bytes()` before an upload.
pub const ON_GPU_GUARD_BYTES: usize = 256 * 1024 * 1024;
#[inline]
fn align_up(n: usize) -> usize {
    n.next_multiple_of(HOST_ALIGN)
}
#[inline]
fn empty_devbuf() -> DevBuf {
    DevBuf { ptr: std::ptr::null_mut(), bytes: 0 }
}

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

/// F32 tensor staged as host bytes (byte-identical to `DevBuf::from_slice` input).
fn host_f32_bytes(g: &GgufFile, name: &str) -> Result<Vec<u8>> {
    Ok(bytemuck::cast_slice(&g.tensor_f32(name)?).to_vec())
}
/// Quantized/BF16 tensor staged as host bytes; BF16 is converted to FP16 here,
/// exactly as the old GPU loader did before uploading.
fn host_weight_bytes(g: &GgufFile, name: &str) -> Result<(Vec<u8>, i32)> {
    let (info, bytes) = g.tensor_bytes(name)?;
    let wt = wt_code(info.ggml_type)?;
    if info.ggml_type == GgmlType::BF16 {
        let src: &[u16] = bytemuck::cast_slice(&bytes);
        let dst: Vec<u16> = src.iter().map(|&b| f16::from_f32(f32::from_bits((b as u32) << 16)).to_bits()).collect();
        Ok((bytemuck::cast_slice(&dst).to_vec(), 2))
    } else {
        Ok((bytes, wt))
    }
}
/// Fold temporal Conv3d (.weight + .weight.1, 588 -> 608 padded) to FP16 host bytes.
fn patch_w_f16_bytes(g: &GgufFile) -> Result<Vec<u8>> {
    let pw0 = g.tensor_f32("v.patch_embd.weight")?;
    let pw1 = g.tensor_f32("v.patch_embd.weight.1").ok();
    let mut pw_pad = vec![0u16; VIT_D * VIT_PATCH_K_PAD];
    for r in 0..VIT_D {
        for k in 0..588 {
            let mut v = pw0[r * 588 + k];
            if let Some(p1) = &pw1 { v += p1[r * 588 + k]; }
            pw_pad[r * VIT_PATCH_K_PAD + k] = f16::from_f32(v).to_bits();
        }
    }
    Ok(bytemuck::cast_slice(&pw_pad).to_vec())
}
struct StagedLayer {
    ln1_w: Vec<u8>, ln1_b: Vec<u8>, q_w: Vec<u8>, q_wt: i32, q_b: Vec<u8>,
    k_w: Vec<u8>, k_wt: i32, k_b: Vec<u8>, v_w: Vec<u8>, v_wt: i32, v_b: Vec<u8>,
    out_w: Vec<u8>, out_wt: i32, out_b: Vec<u8>, ln2_w: Vec<u8>, ln2_b: Vec<u8>,
    up_w: Vec<u8>, up_wt: i32, up_b: Vec<u8>, dn_w: Vec<u8>, dn_wt: i32, dn_b: Vec<u8>,
}
struct StagedVision {
    patch: Vec<u8>, pos: Vec<f32>, pre_w: Vec<u8>, pre_b: Vec<u8>, post_w: Vec<u8>, post_b: Vec<u8>,
    layers: Vec<StagedLayer>, mm0: Vec<u8>, mm1: Vec<u8>, mm2: Vec<u8>,
}
/// Stage every GPU weight from the GGUF into host bytes only: no `DevBuf` is
/// allocated. Shared by `VisionEncoder::load` (uploads immediately) and
/// `ParkedVision::load_host_first` (packs into one aligned host buffer).
fn stage_vision(g: &GgufFile) -> Result<StagedVision> {
    let mut layers = Vec::with_capacity(VIT_N_LAYER);
    for il in 0..VIT_N_LAYER {
        let p = format!("v.blk.{}", il);
        let f = |s: &str| host_f32_bytes(g, &format!("{}.{}", p, s));
        let (q_w, q_wt) = host_weight_bytes(g, &format!("{}.attn_q.weight", p))?;
        let (k_w, k_wt) = host_weight_bytes(g, &format!("{}.attn_k.weight", p))?;
        let (v_w, v_wt) = host_weight_bytes(g, &format!("{}.attn_v.weight", p))?;
        let (out_w, out_wt) = host_weight_bytes(g, &format!("{}.attn_out.weight", p))?;
        let (up_w, up_wt) = host_weight_bytes(g, &format!("{}.ffn_up.weight", p))?;
        let (dn_w, dn_wt) = host_weight_bytes(g, &format!("{}.ffn_down.weight", p))?;
        layers.push(StagedLayer {
            ln1_w: f("ln1.weight")?, ln1_b: f("ln1.bias")?, q_w, q_wt, q_b: f("attn_q.bias")?,
            k_w, k_wt, k_b: f("attn_k.bias")?, v_w, v_wt, v_b: f("attn_v.bias")?,
            out_w, out_wt, out_b: f("attn_out.bias")?, ln2_w: f("ln2.weight")?, ln2_b: f("ln2.bias")?,
            up_w, up_wt, up_b: f("ffn_up.bias")?, dn_w, dn_wt, dn_b: f("ffn_down.bias")?,
        });
        let pct = (89 + (il + 1) * 6 / VIT_N_LAYER).min(95) as u8;
        crate::cli::ui::startup_progress(
            "vision",
            pct,
            &format!("{}/{} layers", il + 1, VIT_N_LAYER),
        );
    }
    let (mm0, _) = host_weight_bytes(g, "mm.0.weight")?;
    let (mm1, _) = host_weight_bytes(g, "mm.1.weight")?;
    let (mm2, _) = host_weight_bytes(g, "mm.2.weight")?;
    Ok(StagedVision {
        patch: patch_w_f16_bytes(g)?, pos: g.tensor_f32("v.position_embd.weight")?,
        pre_w: host_f32_bytes(g, "v.pre_ln.weight")?, pre_b: host_f32_bytes(g, "v.pre_ln.bias")?,
        post_w: host_f32_bytes(g, "v.post_ln.weight")?, post_b: host_f32_bytes(g, "v.post_ln.bias")?,
        layers, mm0, mm1, mm2,
    })
}

pub struct VitLayerWeights {
    pub ln1_w: DevBuf, pub ln1_b: DevBuf, pub q_w: DevBuf, pub q_wt: i32, pub q_b: DevBuf,
    pub k_w: DevBuf, pub k_wt: i32, pub k_b: DevBuf, pub v_w: DevBuf, pub v_wt: i32, pub v_b: DevBuf,
    pub out_w: DevBuf, pub out_wt: i32, pub out_b: DevBuf, pub ln2_w: DevBuf, pub ln2_b: DevBuf,
    pub up_w: DevBuf, pub up_wt: i32, pub up_b: DevBuf, pub dn_w: DevBuf, pub dn_wt: i32, pub dn_b: DevBuf,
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
    pub patch_w_f16: DevBuf, // [1536, 608] FP16 (sum of .weight + .weight.1, zero-padded 588->608)
    pub pos_embd_host: Vec<f32>, // [1024, 1536] F32 (32x32 learned grid)
    pub pre_ln_w: DevBuf, pub pre_ln_b: DevBuf, pub post_ln_w: DevBuf, pub post_ln_b: DevBuf,
    pub layers: Vec<VitLayerWeights>,
    pub mm0_w: DevBuf, pub mm1_w: DevBuf, pub mm2_w: DevBuf, // FP16 projectors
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
    let scale = if area > max_px as f64 { (max_px as f64 / area).sqrt() } else { 1.0 };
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

/// GPU-free `Parked | OnGpu` state machine for `ParkedVision`. Pure and
/// unit-tested without CUDA; `ParkedVision` drives it from `on_gpu`/`release`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParkedVisionState {
    Parked,
    OnGpu,
}

impl ParkedVisionState {
    pub const fn new() -> Self { Self::Parked }
    pub fn is_on_gpu(self) -> bool { matches!(self, Self::OnGpu) }
    /// `Parked -> OnGpu` (`true` = upload required); already `OnGpu` is idempotent (`false`).
    pub fn mark_on_gpu(&mut self) -> bool { if self.is_on_gpu() { false } else { *self = Self::OnGpu; true } }
    /// `OnGpu -> Parked` (`true` = buffers were resident); already `Parked` is idempotent (`false`).
    /// This is also the rollback after a failed `mark_on_gpu` upload.
    pub fn release(&mut self) -> bool { if self.is_on_gpu() { *self = Self::Parked; true } else { false } }
}

/// One staged weight in the single host buffer: `host[offset..offset + len]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostTensorEntry {
    pub offset: usize,
    pub len: usize,
}

impl HostTensorEntry {
    pub fn end(&self) -> usize { self.offset + self.len }
}

/// Pack staged buffers (in `weight_bufs` order) into one host `Vec<u8>`, each
/// at a `HOST_ALIGN`-aligned offset; inter-buffer padding stays zeroed.
fn pack_host(bufs: &[Vec<u8>]) -> (Vec<u8>, Vec<HostTensorEntry>) {
    let mut host = vec![0u8; bufs.iter().map(|b| align_up(b.len())).sum()];
    let mut table = Vec::with_capacity(bufs.len());
    let mut off = 0usize;
    for b in bufs {
        table.push(HostTensorEntry { offset: off, len: b.len() });
        host[off..off + b.len()].copy_from_slice(b);
        off += align_up(b.len());
    }
    (host, table)
}

/// Layer skeleton with all weight `DevBuf`s null/empty, keeping only weight-type codes.
fn empty_layer(q_wt: i32, k_wt: i32, v_wt: i32, out_wt: i32, up_wt: i32, dn_wt: i32) -> VitLayerWeights {
    VitLayerWeights {
        ln1_w: empty_devbuf(), ln1_b: empty_devbuf(), q_w: empty_devbuf(), q_wt, q_b: empty_devbuf(),
        k_w: empty_devbuf(), k_wt, k_b: empty_devbuf(), v_w: empty_devbuf(), v_wt, v_b: empty_devbuf(),
        out_w: empty_devbuf(), out_wt, out_b: empty_devbuf(), ln2_w: empty_devbuf(), ln2_b: empty_devbuf(),
        up_w: empty_devbuf(), up_wt, up_b: empty_devbuf(), dn_w: empty_devbuf(), dn_wt, dn_b: empty_devbuf(),
    }
}

/// Vision encoder whose weights wait in pageable host RAM (`Vec<u8>`, 0 MiB
/// WDDM shared GPU memory on Windows) and occupy VRAM only while images are
/// encoded. Loaded host-first: startup allocates no GPU `DevBuf` at all.
pub struct ParkedVision {
    enc: VisionEncoder,
    host: Vec<u8>,
    table: Vec<HostTensorEntry>,
    state: ParkedVisionState,
}

impl ParkedVision {
    /// Parse the mmproj GGUF directly into a single 256-byte-aligned pageable
    /// host `Vec<u8>` plus a tensor offset/length table. Allocates no GPU
    /// `DevBuf` (only a `Stream` handle, which reserves no VRAM), so startup
    /// needs no 2,250 MiB peak; GPU buffers are created lazily by `on_gpu`.
    pub fn load_host_first(path: &Path) -> Result<Self> {
        let g = GgufFile::open(path, false)?;
        crate::iq::validate_mmproj_compat(&g)?;
        let staged = stage_vision(&g)?;
        drop(g);
        let pv = Self::from_staged(staged, Stream::new()?);
        tracing::debug!("vision weights parked in host RAM ({} MiB, pageable, 0 GPU DevBufs)", pv.host.len() >> 20);
        Ok(pv)
    }

    /// Build the parked encoder: all weight `DevBuf`s null/empty (`bytes: 0`)
    /// and the staged bytes packed in `weight_bufs` order.
    fn from_staged(s: StagedVision, stream: Stream) -> Self {
        let StagedVision { patch, pos, pre_w, pre_b, post_w, post_b, layers, mm0, mm1, mm2 } = s;
        let mut bufs = vec![patch, pre_w, pre_b, post_w, post_b, mm0, mm1, mm2];
        let empty_layers: Vec<VitLayerWeights> = layers.into_iter().map(|l| {
            bufs.extend([l.ln1_w, l.ln1_b, l.q_w, l.q_b, l.k_w, l.k_b, l.v_w, l.v_b, l.out_w, l.out_b, l.ln2_w, l.ln2_b, l.up_w, l.up_b, l.dn_w, l.dn_b]);
            empty_layer(l.q_wt, l.k_wt, l.v_wt, l.out_wt, l.up_wt, l.dn_wt)
        }).collect();
        let (host, table) = pack_host(&bufs);
        Self {
            enc: VisionEncoder {
                patch_w_f16: empty_devbuf(), pos_embd_host: pos,
                pre_ln_w: empty_devbuf(), pre_ln_b: empty_devbuf(),
                post_ln_w: empty_devbuf(), post_ln_b: empty_devbuf(),
                layers: empty_layers,
                mm0_w: empty_devbuf(), mm1_w: empty_devbuf(), mm2_w: empty_devbuf(),
                stream,
            },
            host,
            table,
            state: ParkedVisionState::new(),
        }
    }

    /// Padded host bytes (= VRAM the weights need while loaded).
    pub fn weight_bytes(&self) -> usize { self.host.len() }

    /// Whether the parked vision weights are currently resident on the GPU.
    pub fn is_on_gpu(&self) -> bool { self.state.is_on_gpu() }

    /// Encoder with its weights on the GPU, uploaded asynchronously on
    /// `stream`. Idempotent when already on GPU. Call `release` once all
    /// waiting images are encoded. Refuses (without mutating state) when free
    /// VRAM is below `weight_bytes() + ON_GPU_GUARD_BYTES`; callers must trim
    /// graphs / swap the DFlash drafter out and retry.
    pub fn on_gpu(&mut self, stream: &Stream) -> Result<&VisionEncoder> {
        if self.state.is_on_gpu() {
            return Ok(&self.enc);
        }
        let (free, total) = vram_info()?;
        let required = self.weight_bytes().saturating_add(ON_GPU_GUARD_BYTES);
        if free < required {
            bail!("insufficient VRAM for vision upload: only {:.2}/{:.2} GiB free (< {:.2} GiB required: weight_bytes + 256 MiB guard); trim graphs / swap DFlash out before retrying",
                free as f64 / 1024.0f64.powi(3), total as f64 / 1024.0f64.powi(3), required as f64 / 1024.0f64.powi(3));
        }
        let t0 = std::time::Instant::now();
        self.state.mark_on_gpu(); // tentative: `release()` frees partial buffers on error
        if let Err(e) = self.upload(stream) {
            let _ = stream.sync(); // drain async H2D before freeing partial buffers
            self.release();
            return Err(e);
        }
        tracing::debug!("vision weights: {} MiB copied from host RAM in {:.0} ms, free VRAM {} MiB",
            self.host.len() >> 20, t0.elapsed().as_secs_f64() * 1e3, vram_info()?.0 >> 20);
        Ok(&self.enc)
    }

    fn upload(&mut self, stream: &Stream) -> Result<()> {
        let bufs = self.enc.weight_bufs_mut();
        if bufs.len() != self.table.len() { bail!("vision host table mismatch: {} buffers vs {} entries", bufs.len(), self.table.len()); }
        for (b, e) in bufs.into_iter().zip(&self.table) {
            *b = DevBuf::alloc(e.len)?;
            b.copy_from_host_async(&self.host[e.offset..e.end()], stream.raw)?;
        }
        stream.sync()
    }

    /// Free the GPU buffers (idempotent, to 0 VRAM); the host copy stays.
    pub fn release(&mut self) {
        if self.state.release() {
            let _ = self.enc.stream.sync();
            self.enc.weight_bufs_mut().into_iter().for_each(|b| *b = empty_devbuf());
        }
    }
}

impl VisionEncoder {
    /// Every weight buffer on the GPU, always in the same order.
    fn weight_bufs_mut(&mut self) -> Vec<&mut DevBuf> {
        let mut v = vec![&mut self.patch_w_f16, &mut self.pre_ln_w, &mut self.pre_ln_b, &mut self.post_ln_w,
            &mut self.post_ln_b, &mut self.mm0_w, &mut self.mm1_w, &mut self.mm2_w];
        for l in &mut self.layers {
            v.extend([
                &mut l.ln1_w, &mut l.ln1_b, &mut l.q_w, &mut l.q_b, &mut l.k_w, &mut l.k_b,
                &mut l.v_w, &mut l.v_b, &mut l.out_w, &mut l.out_b, &mut l.ln2_w, &mut l.ln2_b,
                &mut l.up_w, &mut l.up_b, &mut l.dn_w, &mut l.dn_b,
            ]);
        }
        v
    }

    /// Upload staged host bytes into GPU buffers (synchronous, resident path).
    fn from_staged(s: StagedVision, stream: Stream) -> Result<Self> {
        let d = |b: Vec<u8>| DevBuf::from_slice(&b);
        Ok(Self {
            patch_w_f16: d(s.patch)?, pos_embd_host: s.pos,
            pre_ln_w: d(s.pre_w)?, pre_ln_b: d(s.pre_b)?,
            post_ln_w: d(s.post_w)?, post_ln_b: d(s.post_b)?,
            layers: s.layers.into_iter().map(|l| Ok(VitLayerWeights {
                ln1_w: d(l.ln1_w)?, ln1_b: d(l.ln1_b)?, q_w: d(l.q_w)?, q_wt: l.q_wt, q_b: d(l.q_b)?,
                k_w: d(l.k_w)?, k_wt: l.k_wt, k_b: d(l.k_b)?, v_w: d(l.v_w)?, v_wt: l.v_wt, v_b: d(l.v_b)?,
                out_w: d(l.out_w)?, out_wt: l.out_wt, out_b: d(l.out_b)?, ln2_w: d(l.ln2_w)?, ln2_b: d(l.ln2_b)?,
                up_w: d(l.up_w)?, up_wt: l.up_wt, up_b: d(l.up_b)?, dn_w: d(l.dn_w)?, dn_wt: l.dn_wt, dn_b: d(l.dn_b)?,
            })).collect::<Result<Vec<_>>>()?,
            mm0_w: d(s.mm0)?, mm1_w: d(s.mm1)?, mm2_w: d(s.mm2)?,
            stream,
        })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let t0 = std::time::Instant::now();
        // Fail fast BEFORE staging/uploading ~1.87 GiB of weights if headroom is too tight.
        let (free_pre, total_pre) = vram_info()?;
        const MIN_FREE_BEFORE_VIT: usize = 2_250 * 1024 * 1024;
        if free_pre < MIN_FREE_BEFORE_VIT {
            bail!("insufficient VRAM headroom before VisionEncoder load: only {:.2}/{:.2} GiB free (< 2.20 GiB required before allocating vision encoder weights; free VRAM or swap the DFlash drafter out first)",
                free_pre as f64 / 1024.0f64.powi(3), total_pre as f64 / 1024.0f64.powi(3));
        }
        let g = GgufFile::open(path, false)?;
        crate::iq::validate_mmproj_compat(&g)?;
        let staged = stage_vision(&g)?;
        drop(g);
        let enc = Self::from_staged(staged, Stream::new()?)?;
        let (free, total) = vram_info()?;
        const MIN_FREE_AFTER_VIT: usize = 512 * 1024 * 1024;
        if free < MIN_FREE_AFTER_VIT {
            bail!("insufficient VRAM headroom after VisionEncoder load: only {:.2}/{:.2} GiB free (< 0.50 GiB dedicated VRAM guard to prevent WDDM shared-VRAM spillover); free VRAM before loading the vision encoder",
                free as f64 / 1024.0f64.powi(3), total as f64 / 1024.0f64.powi(3));
        }
        tracing::debug!("Loaded VisionEncoder (50L ViT-G/14 Q4_1/Q8_0/FP16) in {:.2}s | VRAM used {:.2}/{:.2} GiB (free {:.2} GiB, >= 0.50 GiB WDDM guard OK)",
            t0.elapsed().as_secs_f64(), (total - free) as f64 / 1024.0f64.powi(3), total as f64 / 1024.0f64.powi(3), free as f64 / 1024.0f64.powi(3));
        Ok(enc)
    }

    /// Encode raw image bytes (PNG/JPEG/WebP/BMP) into [n_tokens, 6656] FP16 embeddings
    /// with deterministic negative content-hashed token IDs for automatic Radix KV prefix caching!
    pub fn encode_image_bytes(&self, raw_bytes: &[u8], max_pixels: usize) -> Result<EncodedImage> {
        crate::cuda::set_cuda_phase("vision");
        crate::cuda::trace_operation("launch", "vision_encode");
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
                for c in 0..3 { for dy in 0..VIT_PATCH { let y = py * VIT_PATCH + dy;
                    for dx in 0..VIT_PATCH { let x = px * VIT_PATCH + dx;
                        dst[c * 196 + dy * VIT_PATCH + dx] = f16::from_f32(raw[(y * rw_us + x) * 3 + c] as f32 * norm_scale - 1.0f32).to_bits(); } } }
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

                let (w00, w01, w10, w11) = (wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1);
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
                let (y_lo, y_hi, x_lo, x_hi) = (wy * VIT_WIN, (wy * VIT_WIN + VIT_WIN).min(grid_h), wx * VIT_WIN, (wx * VIT_WIN + VIT_WIN).min(grid_w));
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
                for dy in 0..VIT_MERGE { for dx in 0..VIT_MERGE { ds_perm.push(((my * VIT_MERGE + dy) * grid_w + mx * VIT_MERGE + dx) as i32); } }
            }
        }

        // 4. Allocate transient per-image GPU scratch (dropped right after encode -> ZERO VRAM leak!)
        let patch_in_dev = DevBuf::from_slice(&patch_in)?; let pos_embd_dev = DevBuf::from_slice(&pos_interp)?;
        let sp_perm_dev = DevBuf::from_slice(&sp_perm)?; let inv_perm_dev = DevBuf::from_slice(&inv_perm)?;
        let ds_perm_dev = DevBuf::from_slice(&ds_perm)?; let pos_w_dev = DevBuf::from_slice(&pos_w)?;
        let pos_h_dev = DevBuf::from_slice(&pos_h)?; let win_bounds_dev = DevBuf::from_slice(&win_bounds)?;
        let patch_proj_dev = DevBuf::alloc(n_patches * VIT_D * 4)?; // FP32
        let h_dev = DevBuf::alloc(n_patches * VIT_D * 4)?; let x_f16 = DevBuf::alloc(n_patches * VIT_D * 2)?;
        let q_dev = DevBuf::alloc(n_patches * VIT_D * 2)?; let k_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        let v_dev = DevBuf::alloc(n_patches * VIT_D * 2)?; let attn_dev = DevBuf::alloc(n_patches * VIT_D * 2)?;
        // Slice FFN to <= 4096 patches to cap transient VRAM even at 1080p/4K!
        let ffn_slice = n_patches.min(4096);
        let ffn_mid = DevBuf::alloc(ffn_slice * VIT_FF * 2)?;

        let s = self.stream.raw;
        let attn_scale = 1.0f32 / (96.0f32).sqrt();

        unsafe {
            // Patch projection -> FP32 + pos_embd + window permute + pre_ln
            crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
            glimmer_vit_gemm(
                self.patch_w_f16.ptr, patch_in_dev.ptr, std::ptr::null(), patch_proj_dev.ptr,
                n_patches as i32, VIT_D as i32, VIT_PATCH_K_PAD as i32, 2, 3, s,
            );
            crate::cuda::trace_operation("launch", "glimmer_vit_add_pos_permute");
            glimmer_vit_add_pos_permute(
                patch_proj_dev.as_ptr(), pos_embd_dev.as_ptr(), sp_perm_dev.as_ptr(),
                h_dev.as_mut_ptr(), n_patches as i32, s,
            );
            crate::cuda::trace_operation("launch", "glimmer_vit_layernorm_inplace");
            glimmer_vit_layernorm_inplace(
                h_dev.as_mut_ptr(), self.pre_ln_w.as_ptr(), self.pre_ln_b.as_ptr(),
                n_patches as i32, VIT_D as i32, 1e-5, s,
            );

            // 50 ViT-G/14 Blocks!
            for (il, layer) in self.layers.iter().enumerate() {
                let is_global = (il % 4 == 3) || (il == VIT_N_LAYER - 1);

                crate::cuda::trace_operation("launch", "glimmer_vit_layernorm_f16");
                glimmer_vit_layernorm_f16(
                    h_dev.as_ptr(), layer.ln1_w.as_ptr(), layer.ln1_b.as_ptr(),
                    x_f16.ptr, n_patches as i32, VIT_D as i32, 1e-5, s,
                );
                crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                glimmer_vit_gemm(
                    layer.q_w.ptr, x_f16.ptr, layer.q_b.as_ptr(), q_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.q_wt, 0, s,
                );
                crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                glimmer_vit_gemm(
                    layer.k_w.ptr, x_f16.ptr, layer.k_b.as_ptr(), k_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.k_wt, 0, s,
                );
                crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                glimmer_vit_gemm(
                    layer.v_w.ptr, x_f16.ptr, layer.v_b.as_ptr(), v_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.v_wt, 0, s,
                );
                crate::cuda::trace_operation("launch", "glimmer_vit_rope_2d");
                glimmer_vit_rope_2d(
                    q_dev.ptr, k_dev.ptr, pos_w_dev.as_ptr(), pos_h_dev.as_ptr(),
                    n_patches as i32, 10000.0, s,
                );
                let wb_ptr = if is_global { std::ptr::null() } else { win_bounds_dev.ptr };
                crate::cuda::trace_operation("launch", "glimmer_vit_flash_attn");
                glimmer_vit_flash_attn(
                    q_dev.ptr, k_dev.ptr, v_dev.ptr, wb_ptr, attn_dev.ptr,
                    n_patches as i32, attn_scale, s,
                );
                crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                glimmer_vit_gemm(
                    layer.out_w.ptr, attn_dev.ptr, layer.out_b.as_ptr(), h_dev.ptr,
                    n_patches as i32, VIT_D as i32, VIT_D as i32, layer.out_wt, 2, s,
                );

                // FFN (sliced <= 4096 patches)
                crate::cuda::trace_operation("launch", "glimmer_vit_layernorm_f16");
                glimmer_vit_layernorm_f16(
                    h_dev.as_ptr(), layer.ln2_w.as_ptr(), layer.ln2_b.as_ptr(),
                    x_f16.ptr, n_patches as i32, VIT_D as i32, 1e-5, s,
                );
                let mut off = 0usize;
                while off < n_patches {
                    let cnt = (n_patches - off).min(ffn_slice);
                    let x_sub = (x_f16.ptr as *const u8).add(off * VIT_D * 2) as *const c_void;
                    let h_sub = (h_dev.ptr as *mut u8).add(off * VIT_D * 4) as *mut c_void;
                    crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                    glimmer_vit_gemm(
                        layer.up_w.ptr, x_sub, layer.up_b.as_ptr(), ffn_mid.ptr,
                        cnt as i32, VIT_FF as i32, VIT_D as i32, layer.up_wt, 1, s,
                    );
                    crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
                    glimmer_vit_gemm(
                        layer.dn_w.ptr, ffn_mid.ptr, layer.dn_b.as_ptr(), h_sub,
                        cnt as i32, VIT_D as i32, VIT_FF as i32, layer.dn_wt, 2, s,
                    );
                    off += cnt;
                }
            }

            // Post-LN -> Channel-outer 2x2 pixel shuffle -> mm.0 (GELU) -> mm.1 (GELU) -> mm.2 (6656)!
            crate::cuda::trace_operation("launch", "glimmer_vit_layernorm_inplace");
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
            crate::cuda::trace_operation("launch", "glimmer_vit_pixel_shuffle");
            glimmer_vit_pixel_shuffle(
                h_dev.as_ptr(), inv_perm_dev.as_ptr(), ds_perm_dev.as_ptr(),
                shuf_dev.ptr, n_out as i32, s,
            );
            crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
            glimmer_vit_gemm(
                self.mm0_w.ptr, shuf_dev.ptr, std::ptr::null(), mm0_out.ptr,
                n_out as i32, 4096, 6144, 2, 1, s,
            );
            crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
            glimmer_vit_gemm(
                self.mm1_w.ptr, mm0_out.ptr, std::ptr::null(), mm1_out.ptr,
                n_out as i32, 4096, 4096, 2, 1, s,
            );
            crate::cuda::trace_operation("launch", "glimmer_vit_gemm");
            glimmer_vit_gemm(
                self.mm2_w.ptr, mm1_out.ptr, std::ptr::null(), mm2_out.ptr,
                n_out as i32, 6656, 4096, 2, 0, s,
            );
        }

        self.stream.sync()?;
        let mut embds_f16 = vec![0u16; n_out * 6656];
        mm2_out.copy_to_host(bytemuck::cast_slice_mut(&mut embds_f16))?;

        tracing::debug!(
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

    #[test]
    fn parked_vision_state_transitions_are_idempotent_and_roll_back() {
        let mut s = ParkedVisionState::new();
        assert_eq!(s, ParkedVisionState::Parked);
        assert!(!s.is_on_gpu());
        assert!(s.mark_on_gpu()); // Parked -> OnGpu (upload required)
        assert!(!s.mark_on_gpu()); // idempotent on_gpu: no re-upload
        assert_eq!(s, ParkedVisionState::OnGpu);
        assert!(s.release()); // OnGpu -> Parked
        assert!(!s.release()); // idempotent release
        assert_eq!(s, ParkedVisionState::Parked);
        assert!(s.mark_on_gpu());
        assert!(s.release()); // upload error rolls back to Parked
        assert_eq!(s, ParkedVisionState::Parked);
        assert!(!s.release()); // rollback from Parked is a no-op
        assert!(s.mark_on_gpu());
        assert!(s.release()); // tentative mark still releases to Parked
        assert_eq!(s, ParkedVisionState::Parked);
    }

    #[test]
    fn host_packing_uses_256_byte_aligned_offsets() {
        for (n, want) in [(0, 0), (1, 256), (255, 256), (256, 256), (257, 512), (1024, 1024)] {
            assert_eq!(align_up(n), want, "align_up({n})");
        }
        let (host, table) = pack_host(&[vec![1u8; 3], vec![2u8; 256], vec![3u8; 257]]);
        assert_eq!(table, [
            HostTensorEntry { offset: 0, len: 3 },
            HostTensorEntry { offset: 256, len: 256 },
            HostTensorEntry { offset: 512, len: 257 },
        ]);
        assert_eq!(host.len(), 1024);
        assert_eq!(table[2].end(), 769);
        assert!(host[3..256].iter().all(|&b| b == 0), "padding must stay zeroed");
        assert_eq!(&host[..3], &[1, 1, 1]);
        assert_eq!(&host[256..257], &[2]);
        assert_eq!(&host[512..513], &[3]);
    }
}
