//! Paged component tail block transfer helpers (SWA 64-token pages and
//! DFlash 128-token pages). Tails are content-addressed per exact token block
//! range; no whole-ring snapshot blob is captured or restored.

use super::kvcore::components::{DraftWindowRule, WindowRule};
#[cfg(test)]
use super::kvcore::tail::TailRule;
pub(crate) use super::kvcore::window::{SWA_PAGE_TOKENS, SWA_RING_PAGES};
use super::kvcore::window::{
    canonical_tail_range, DRAFT_SPEC, SWA_RING_TOKENS, SWA_SPEC,
};
use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check,
    CUDA_MEMCPY_DEVICE_TO_HOST, CUDA_MEMCPY_HOST_TO_DEVICE,
};
use crate::dflash::{DFlash2Drafter, DF_RING_CAP};
use crate::engine::{PagedKvPool, KV_GLOBAL_PAGE};
use anyhow::{bail, Result};
use std::ffi::c_void;

pub(crate) fn swa_window_rule() -> WindowRule {
    WindowRule::new(SWA_RING_TOKENS, SWA_PAGE_TOKENS)
}

pub(crate) fn draft_window_rule() -> DraftWindowRule {
    DraftWindowRule::new(DF_RING_CAP, KV_GLOBAL_PAGE, 4, 4).with_ring_tokens(DF_RING_CAP)
}

/// Capture-time SWA tail range through the shared canonical window function.
pub(crate) fn swa_capture_range(token_end: usize, capture_end: usize) -> std::ops::Range<usize> {
    canonical_tail_range(SWA_SPEC, token_end, capture_end)
}

/// Capture-time DFlash draft tail range through the shared canonical rule.
pub(crate) fn draft_capture_range(token_end: usize, capture_end: usize) -> std::ops::Range<usize> {
    canonical_tail_range(DRAFT_SPEC, token_end, capture_end)
}

pub(crate) struct DFlashGeom {
    pub(crate) n_layer: usize,
    pub(crate) kv_dim_bytes: usize,
    pub(crate) layer_stride: usize,
    pub(crate) slot_stride: usize,
    pub(crate) slot_bytes: usize,
}

pub(crate) fn dflash_geom(df: &DFlash2Drafter) -> DFlashGeom {
    let kv_dim = df.cfg.n_head_kv * df.cfg.head_dim;
    let kv_dim_bytes = kv_dim * 2;
    let layer_stride = DF_RING_CAP * kv_dim_bytes;
    let slot_stride = df.cfg.n_layer * layer_stride;
    DFlashGeom {
        n_layer: df.cfg.n_layer,
        kv_dim_bytes,
        layer_stride,
        slot_stride,
        slot_bytes: slot_stride,
    }
}

/// Reachable SWA tail window using the exact core `WindowRule` prune rule
/// (including partial-overlap page at the ring boundary).
#[cfg(test)]
pub(crate) fn swa_reachable_range(token_end: usize) -> std::ops::Range<usize> {
    let r = TailRule::Swa(swa_window_rule()).reachable_range(token_end);
    r.start as usize..r.end as usize
}

/// Reachable DFlash draft tail window using the exact core
/// `DraftWindowRule` prune rule (window + speculative margin).
#[cfg(test)]
pub(crate) fn draft_reachable_range(token_end: usize) -> std::ops::Range<usize> {
    let r = TailRule::Draft(draft_window_rule()).reachable_range(token_end);
    r.start as usize..r.end as usize
}

fn validate_transfer(stream: *mut c_void, ptrs: &[*const c_void], what: &str) -> Result<()> {
    if stream.is_null() {
        bail!("{what}: null CUDA stream");
    }
    if ptrs.iter().any(|p| p.is_null()) {
        bail!("{what}: null device pointer");
    }
    Ok(())
}

pub(crate) fn capture_swa_page(
    kv: &PagedKvPool,
    swa_slot: usize,
    logical_page: usize,
    swa_page_bytes: usize,
    stream: *mut c_void,
) -> Result<Vec<u8>> {
    if swa_page_bytes == 0 {
        return Ok(Vec::new());
    }
    let ring_slot = logical_page % SWA_RING_PAGES;
    let offset = (swa_slot * SWA_RING_PAGES + ring_slot) * swa_page_bytes;
    capture_device_bytes(kv.swa_pool.ptr as *const u8, offset, swa_page_bytes, stream)
}

pub(crate) fn capture_dflash_block(
    df: &DFlash2Drafter,
    dflash_slot: usize,
    page_idx: usize,
    total_tokens: usize,
    stream: *mut c_void,
) -> Result<Vec<u8>> {
    validate_transfer(
        stream,
        &[df.ring_k.ptr, df.ring_v.ptr],
        "radix draft tail capture",
    )?;
    let geom = dflash_geom(df);
    let token_start = page_idx * KV_GLOBAL_PAGE;
    let len = total_tokens.saturating_sub(token_start).min(KV_GLOBAL_PAGE);
    if len == 0 || geom.n_layer == 0 || geom.kv_dim_bytes == 0 {
        return Ok(Vec::new());
    }
    let plane_bytes = len * geom.kv_dim_bytes;
    let mut out = vec![0u8; geom.n_layer * 2 * plane_bytes];
    let slot_k = unsafe { (df.ring_k.ptr as *const u8).add(dflash_slot * geom.slot_stride) };
    let slot_v = unsafe { (df.ring_v.ptr as *const u8).add(dflash_slot * geom.slot_stride) };
    for layer in 0..geom.n_layer {
        let layer_base = layer * geom.layer_stride;
        let k_out = layer * 2 * plane_bytes;
        let v_out = k_out + plane_bytes;
        let mut done = 0usize;
        while done < len {
            let ring_pos = (token_start + done) % DF_RING_CAP;
            let seg = (len - done).min(DF_RING_CAP - ring_pos);
            let bytes = seg * geom.kv_dim_bytes;
            let src_off = layer_base + ring_pos * geom.kv_dim_bytes;
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        out[k_out + done * geom.kv_dim_bytes..].as_mut_ptr() as *mut c_void,
                        slot_k.add(src_off) as *const c_void,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "radix draft tail K D2H",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        out[v_out + done * geom.kv_dim_bytes..].as_mut_ptr() as *mut c_void,
                        slot_v.add(src_off) as *const c_void,
                        bytes,
                        CUDA_MEMCPY_DEVICE_TO_HOST,
                        stream,
                    ),
                    "radix draft tail V D2H",
                )?;
            }
            done += seg;
        }
    }
    cuda_check(unsafe { cudaStreamSynchronize(stream) }, "radix draft tail sync")?;
    Ok(out)
}

pub(crate) fn restore_dflash_block(
    df: &DFlash2Drafter,
    dflash_slot: usize,
    page_idx: usize,
    payload: &[u8],
    stream: *mut c_void,
) -> Result<()> {
    validate_transfer(
        stream,
        &[df.ring_k.ptr, df.ring_v.ptr],
        "radix draft tail restore",
    )?;
    let geom = dflash_geom(df);
    if payload.is_empty() || geom.n_layer == 0 || geom.kv_dim_bytes == 0 {
        return Ok(());
    }
    let per_token = geom.n_layer * 2 * geom.kv_dim_bytes;
    if !payload.len().is_multiple_of(per_token) {
        anyhow::bail!("draft tail payload length {} not a multiple of {}", payload.len(), per_token);
    }
    let len = payload.len() / per_token;
    if len > KV_GLOBAL_PAGE {
        anyhow::bail!("draft tail block length {len} exceeds page tokens");
    }
    let token_start = page_idx * KV_GLOBAL_PAGE;
    let plane_bytes = len * geom.kv_dim_bytes;
    let slot_k = unsafe { (df.ring_k.ptr as *const u8).add(dflash_slot * geom.slot_stride) };
    let slot_v = unsafe { (df.ring_v.ptr as *const u8).add(dflash_slot * geom.slot_stride) };
    for layer in 0..geom.n_layer {
        let layer_base = layer * geom.layer_stride;
        let k_in = layer * 2 * plane_bytes;
        let v_in = k_in + plane_bytes;
        let mut done = 0usize;
        while done < len {
            let ring_pos = (token_start + done) % DF_RING_CAP;
            let seg = (len - done).min(DF_RING_CAP - ring_pos);
            let bytes = seg * geom.kv_dim_bytes;
            let dst_off = layer_base + ring_pos * geom.kv_dim_bytes;
            unsafe {
                cuda_check(
                    cudaMemcpyAsync(
                        slot_k.add(dst_off) as *mut c_void,
                        payload[k_in + done * geom.kv_dim_bytes..].as_ptr() as *const c_void,
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "radix restore draft tail K H2D",
                )?;
                cuda_check(
                    cudaMemcpyAsync(
                        slot_v.add(dst_off) as *mut c_void,
                        payload[v_in + done * geom.kv_dim_bytes..].as_ptr() as *const c_void,
                        bytes,
                        CUDA_MEMCPY_HOST_TO_DEVICE,
                        stream,
                    ),
                    "radix restore draft tail V H2D",
                )?;
            }
            done += seg;
        }
    }
    Ok(())
}

fn capture_device_bytes(
    ptr: *const u8,
    offset: usize,
    len: usize,
    stream: *mut c_void,
) -> Result<Vec<u8>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    if ptr.is_null() {
        bail!("radix tail D2H: null device pointer");
    }
    if stream.is_null() {
        bail!("radix tail D2H: null CUDA stream");
    }
    let mut out = vec![0u8; len];
    let src = unsafe { ptr.add(offset) } as *const c_void;
    unsafe {
        cuda_check(
            cudaMemcpyAsync(
                out.as_mut_ptr() as *mut c_void,
                src,
                len,
                CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            ),
            "radix tail D2H",
        )?;
        cuda_check(cudaStreamSynchronize(stream), "radix tail D2H sync")?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_ranges_clamp_to_physical_ring_on_wrap() {
        // SWA: 33-page x 64-token ring. At exact ring end 0..33; one token
        // past wrap the oldest page is overwritten and must be excluded.
        assert_eq!(swa_reachable_range(SWA_RING_PAGES * SWA_PAGE_TOKENS), 0..SWA_RING_PAGES);
        assert_eq!(swa_reachable_range(SWA_RING_PAGES * SWA_PAGE_TOKENS + 1), 1..SWA_RING_PAGES + 1);
        assert_eq!(swa_reachable_range(2128), 1..34);
        assert!(swa_reachable_range(2128).len() <= SWA_RING_PAGES);
        // DFlash: 2592-token ring. At 2720 tokens ring covers 128..2720, so
        // logical page 0 (0..127) is overwritten and excluded.
        assert_eq!(draft_reachable_range(DF_RING_CAP), 0..21);
        assert_eq!(draft_reachable_range(2720), 1..22);
    }

    #[test]
    fn tail_capture_rejects_null_stream_and_pointer() {
        let mut buf = [0u8; 4];
        let ptr = buf.as_mut_ptr() as *const c_void;
        let err = validate_transfer(std::ptr::null_mut(), &[ptr], "test").unwrap_err();
        assert!(err.to_string().contains("null CUDA stream"), "{err:#}");
        let err = validate_transfer(ptr as *mut c_void, &[std::ptr::null()], "test").unwrap_err();
        assert!(err.to_string().contains("null device pointer"), "{err:#}");
        let err = capture_device_bytes(std::ptr::null(), 0, 4, ptr as *mut c_void).unwrap_err();
        assert!(err.to_string().contains("null device pointer"), "{err:#}");
        let err = capture_device_bytes(buf.as_ptr(), 0, 4, std::ptr::null_mut()).unwrap_err();
        assert!(err.to_string().contains("null CUDA stream"), "{err:#}");
        let kv = PagedKvPool {
            n_global_layers: 0,
            n_swa_layers: 1,
            swa_kv_type: crate::engine::SwaKvType::Q8_0,
            swa_layer_bytes: 4,
            max_global_pages: 1,
            max_swa_slots: 1,
            global_pool: crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            swa_pool: crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            hidraft_q_ring: crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            hidraft_q_pos: crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            hidraft_q_tmp: crate::cuda::DevBuf { ptr: std::ptr::null_mut(), bytes: 0 },
            free_pages: vec![],
            layer_to_pool_idx: vec![],
        };
        assert!(capture_swa_page(&kv, 0, 0, 4, std::ptr::null_mut()).is_err());
    }
}

