//! `PagedKvPool`: global/SWA page allocation and HiDraft Q reset.

use crate::config::ModelConfig;
use crate::cuda::{cudaMemsetAsync, cuda_check, vram_info, DevBuf};
use anyhow::{bail, Result};
use std::ffi::c_void;

use super::{KV_GLOBAL_LAYER_BYTES, KV_GLOBAL_PAGE, KV_SWA_LAYER_BYTES};

/// SWA KV quantization for the 33-page (2,112-token) ring. Selectable via
/// `--swa-kv-type`; `Q8_0` is the default. `Q4_1` uses the global-pool
/// packing at a 64-token page, as two 5,120 B planes (K then V), each
/// plane being 4,096 B of qs rows followed immediately by 1,024 B of
/// half2(d, m) dm -- so K_dm is at +4,096 and V_dm at +5,120 + 4,096
/// within a head (not at +8,192, which lies inside the V qs rows).
/// Per head per page = 10,240 B = 20,480 B/layer (320 B/layer/token,
/// the same rate as the global Q4_1 pool). Note: a 10,240 B/layer
/// figure would omit the V plane entirely, so it is not a valid Q4_1
/// SWA layer size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum SwaKvType {
    #[default]
    #[value(name = "q8_0")]
    Q8_0,
    #[value(name = "q4_1")]
    Q4_1,
}

impl SwaKvType {
    pub fn parse_str(s: &str) -> Result<Self> {
        match s {
            "q8_0" => Ok(Self::Q8_0),
            "q4_1" => Ok(Self::Q4_1),
            other => bail!("unsupported --swa-kv-type '{other}': expected 'q8_0' or 'q4_1'"),
        }
    }

    /// Bytes per layer per 64-token SWA page.
    pub fn layer_bytes(self) -> usize {
        match self {
            Self::Q8_0 => KV_SWA_LAYER_BYTES,
            // 2 heads x (K plane + V plane), each plane 4,096 qs + 1,024 dm.
            Self::Q4_1 => 2 * super::KV_SWA_Q4_1_HEAD_BYTES,
        }
    }

    /// Bytes per layer per token (`layer_bytes / 64`).
    pub fn bytes_per_token(self) -> usize {
        self.layer_bytes() / 64
    }

    /// Kernel flag threaded as `swa_q4` (0 = Q8_0 path, 1 = Q4_1 path).
    pub fn as_q4_flag(self) -> i32 {
        match self {
            Self::Q8_0 => 0,
            Self::Q4_1 => 1,
        }
    }
}

impl std::str::FromStr for SwaKvType {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Self::parse_str(s)
    }
}

/// Unified Paged Hybrid KV Pool:
///   - Global pool: 13 layers x Q4_1 x 128 tokens/page (40,960 B/layer/page = 532,480 B/page)
///   - SWA pool:    39 layers x Q8_0 (34,816 B/layer/page) or Q4_1
///     (20,480 B/layer/page) x 33 pages/slot (ring buffer of 2,112 tokens/slot)
pub struct PagedKvPool {
    pub n_global_layers: usize,
    pub n_swa_layers: usize,
    pub swa_kv_type: SwaKvType,
    pub swa_layer_bytes: usize,
    pub max_global_pages: usize,
    pub max_swa_slots: usize,
    pub global_pool: DevBuf,
    pub swa_pool: DevBuf,
    pub hidraft_q_ring: DevBuf, // [max_swa_slots, 8, 32, 128] half (64 KiB/slot for HiDraft page scoring!)
    pub hidraft_q_pos: DevBuf,  // [max_swa_slots, 8] i32
    pub hidraft_q_tmp: DevBuf,  // [128, 32, 128] half (1 MiB tree-verify Q capture until commit!)
    pub free_pages: Vec<i32>,
    pub layer_to_pool_idx: Vec<usize>,
}

impl PagedKvPool {
    /// Kernel flag for SWA launches: 0 = Q8_0, 1 = Q4_1 (see `SwaKvType::as_q4_flag`).
    #[inline]
    pub fn swa_q4(&self) -> i32 {
        self.swa_kv_type.as_q4_flag()
    }

    pub fn new(
        cfg: &ModelConfig,
        max_global_tokens: usize,
        max_swa_slots: usize,
        swa_kv_type: SwaKvType,
    ) -> Result<Self> {
        let mut n_g = 0usize;
        let mut n_s = 0usize;
        let mut layer_to_pool_idx = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            if cfg.is_swa(il) {
                layer_to_pool_idx.push(n_s);
                n_s += 1;
            } else {
                layer_to_pool_idx.push(n_g);
                n_g += 1;
            }
        }
        let max_global_pages = max_global_tokens.div_ceil(KV_GLOBAL_PAGE);
        let global_bytes = max_global_pages * n_g * KV_GLOBAL_LAYER_BYTES;
        let swa_layer_bytes = swa_kv_type.layer_bytes();
        let swa_bytes = max_swa_slots * 33 * n_s * swa_layer_bytes;
        let hidraft_bytes = max_swa_slots * 8 * 32 * 128 * 2 + max_swa_slots * 8 * 4 + 128 * 32 * 128 * 2;
        let total_kv_bytes = global_bytes + swa_bytes + hidraft_bytes;
        let (free_now, total_vram) = vram_info()?;
        if total_kv_bytes > free_now {
            bail!(
                "VRAM budget exceeded allocating PagedKvPool: need {:.2} GiB ({} global pages = {:.2} GiB + {} SWA slots @ {:.1} MiB/slot = {:.1} MiB), but only {:.2}/{:.2} GiB free (reduce --max-ctx or --max-slots)",
                total_kv_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                max_global_pages,
                global_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                max_swa_slots,
                (33 * n_s * swa_layer_bytes) as f64 / (1024.0 * 1024.0),
                swa_bytes as f64 / (1024.0 * 1024.0),
                free_now as f64 / (1024.0 * 1024.0 * 1024.0),
                total_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        let global_pool = DevBuf::alloc(global_bytes)?;
        let swa_pool = DevBuf::alloc(swa_bytes)?;
        let hidraft_q_ring = DevBuf::alloc(max_swa_slots * 8 * 32 * 128 * 2)?;
        let hidraft_q_pos = DevBuf::alloc(max_swa_slots * 8 * 4)?;
        let hidraft_q_tmp = DevBuf::alloc(128 * 32 * 128 * 2)?;
        cuda_check(
            unsafe { cudaMemsetAsync(hidraft_q_pos.ptr, 0xFF, hidraft_q_pos.bytes, std::ptr::null_mut()) },
            "init hidraft_q_pos",
        )?;
        let free_pages = (0..max_global_pages as i32).rev().collect();

        tracing::debug!(
            "Allocated PagedKvPool: {} global pages ({} tokens, {:.2} GiB) + {} SWA slots ({:.1} MiB)",
            max_global_pages,
            max_global_pages * KV_GLOBAL_PAGE,
            global_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            max_swa_slots,
            swa_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            n_global_layers: n_g,
            n_swa_layers: n_s,
            swa_kv_type,
            swa_layer_bytes,
            max_global_pages,
            max_swa_slots,
            global_pool,
            swa_pool,
            hidraft_q_ring,
            hidraft_q_pos,
            hidraft_q_tmp,
            free_pages,
            layer_to_pool_idx,
        })
    }

    pub fn reset_hidraft_q_slot(&self, swa_slot: usize, stream: *mut c_void) -> Result<()> {
        let off = swa_slot * 8 * 4;
        let ptr = unsafe { (self.hidraft_q_pos.ptr as *mut u8).add(off) as *mut c_void };
        cuda_check(unsafe { cudaMemsetAsync(ptr, 0xFF, 8 * 4, stream) }, "reset hidraft_q_pos slot")
    }

    pub fn alloc_pages(&mut self, n: usize) -> Result<Vec<i32>> {
        if self.free_pages.len() < n {
            bail!("KV OOM: requested {} pages, only {} free", n, self.free_pages.len());
        }
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            out.push(self.free_pages.pop().unwrap());
        }
        Ok(out)
    }

    pub fn free_page_list(&mut self, pages: &[i32]) {
        self.free_pages.extend_from_slice(pages);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::str::FromStr;

    #[test]
    fn swa_kv_type_parse_accepts_only_q8_0_and_q4_1() {
        assert_eq!(SwaKvType::from_str("q8_0").unwrap(), SwaKvType::Q8_0);
        assert_eq!(SwaKvType::from_str("q4_1").unwrap(), SwaKvType::Q4_1);
        assert_eq!(SwaKvType::default(), SwaKvType::Q8_0);
        for bad in ["q4_0", "q8", "Q4_1", "q4-1", "fp16", "", " q4_1"] {
            assert!(SwaKvType::from_str(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn swa_layer_bytes_and_vram_math_at_n128() {
        // 39 SWA layers x 33 pages (2,112-token ring) per slot.
        let n_swa = 39usize;
        let slot = |t: SwaKvType| 33 * n_swa * t.layer_bytes();
        assert_eq!(SwaKvType::Q8_0.layer_bytes(), 34_816);
        assert_eq!(SwaKvType::Q8_0.bytes_per_token(), 544);
        assert_eq!(SwaKvType::Q8_0.as_q4_flag(), 0);
        assert_eq!(SwaKvType::Q4_1.layer_bytes(), 20_480);
        assert_eq!(SwaKvType::Q4_1.layer_bytes(), crate::engine::KV_SWA_Q4_1_LAYER_BYTES);
        assert_eq!(crate::engine::KV_SWA_Q4_1_HEAD_BYTES, 2 * crate::engine::KV_SWA_Q4_1_PLANE_BYTES);
        assert_eq!(SwaKvType::Q4_1.bytes_per_token(), 320);
        assert_eq!(SwaKvType::Q4_1.as_q4_flag(), 1);
        assert_eq!(slot(SwaKvType::Q8_0), 44_808_192);
        assert_eq!(slot(SwaKvType::Q4_1), 26_357_760);
        // Exact saving at N=128: 128 * (44_808_192 - 26_357_760) bytes.
        let saved = 128 * (slot(SwaKvType::Q8_0) - slot(SwaKvType::Q4_1));
        assert_eq!(saved, 2_361_655_296);
        assert!((saved as f64 / (1024.0 * 1024.0 * 1024.0) - 2.1998).abs() < 1e-3);
    }
}
