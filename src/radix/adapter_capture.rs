//! Adapter capture preflight validation and explicit CPU-test fixture helper.

use super::blocks::RadixKvManager;
use super::tail_blocks::{dflash_geom, SWA_RING_PAGES};
use crate::dflash::DFlash2Drafter;
use crate::engine::PagedKvPool;
use anyhow::Result;
use std::ffi::c_void;

#[cfg(test)]
pub(crate) fn synthetic_payload(seed: super::kvcore::keys::BlockKey, bytes: usize) -> Vec<u8> {
    let seed = seed.0.to_le_bytes();
    let mut out = vec![0u8; bytes];
    for (i, b) in out.iter_mut().enumerate() {
        *b = seed[i % 16] ^ 0xA5;
    }
    out
}

fn require_bound_stream(stream: *mut c_void, what: &str) -> Result<()> {
    if stream.is_null() {
        anyhow::bail!("{what}: null CUDA stream");
    }
    Ok(())
}

fn require_bound_pool(ptr: *const c_void, bytes: usize, need: usize, what: &str) -> Result<()> {
    if ptr.is_null() || bytes == 0 || bytes < need {
        anyhow::bail!(
            "{what}: unbound/short device pool (ptr_null={}, bytes={}, need={})",
            ptr.is_null(),
            bytes,
            need
        );
    }
    Ok(())
}

impl RadixKvManager {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_insert_capture(
        &self,
        kv: &PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        stream: *mut c_void,
        page_bytes: usize,
    ) -> Result<()> {
        if self.test_capture_mode() {
            return Ok(());
        }
        let swa_page_bytes = kv.n_swa_layers * kv.swa_layer_bytes;
        let needs_page = page_bytes > 0;
        let needs_swa = swa_page_bytes > 0;
        let needs_draft = drafter.is_some();
        if !needs_page && !needs_swa && !needs_draft {
            return Ok(());
        }
        require_bound_stream(stream, "radix insert capture")?;
        if needs_page {
            require_bound_pool(
                kv.global_pool.ptr,
                kv.global_pool.bytes,
                page_bytes,
                "radix insert capture page pool",
            )?;
        }
        if needs_swa {
            require_bound_pool(
                kv.swa_pool.ptr,
                kv.swa_pool.bytes,
                SWA_RING_PAGES * swa_page_bytes,
                "radix insert capture SWA pool",
            )?;
        }
        if let Some(df) = drafter {
            let geom = dflash_geom(df);
            require_bound_pool(
                df.ring_k.ptr,
                df.ring_k.bytes,
                geom.slot_bytes,
                "radix insert capture draft K ring",
            )?;
            require_bound_pool(
                df.ring_v.ptr,
                df.ring_v.bytes,
                geom.slot_bytes,
                "radix insert capture draft V ring",
            )?;
        }
        Ok(())
    }

}
