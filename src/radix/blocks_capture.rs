//! GPU page capture helpers (split from `blocks.rs` to keep every
//! source file under the hygiene line limit).

use crate::cuda::{cudaStreamSynchronize, cuda_check, CudaStream};
use crate::engine::PagedKvPool;
use anyhow::{bail, Result};

pub(crate) fn capture_gpu_page(kv: &PagedKvPool, page: i32, page_bytes: usize, stream: Option<CudaStream>) -> Option<Vec<u8>> {
    if page_bytes == 0 || kv.global_pool.ptr.is_null() {
        return None;
    }
    let stream = stream?;
    capture_gpu_page_public(kv, page, page_bytes, stream).ok()
}

pub(crate) fn capture_gpu_page_public(
    kv: &PagedKvPool,
    page: i32,
    page_bytes: usize,
    stream: *mut std::ffi::c_void,
) -> Result<Vec<u8>> {
    if page_bytes == 0 {
        return Ok(Vec::new());
    }
    if stream.is_null() {
        bail!("radix page D2H: null CUDA stream");
    }
    if kv.global_pool.ptr.is_null() {
        bail!("radix page D2H: null GPU pool pointer");
    }
    let mut buf = vec![0u8; page_bytes];
    let src = unsafe {
        (kv.global_pool.ptr as *const u8).add(page as usize * page_bytes) as *const std::ffi::c_void
    };
    unsafe {
        cuda_check(
            crate::cuda::cudaMemcpyAsync(
                buf.as_mut_ptr() as *mut std::ffi::c_void,
                src,
                page_bytes,
                crate::cuda::CUDA_MEMCPY_DEVICE_TO_HOST,
                stream,
            ),
            "radix page D2H",
        )?;
        cuda_check(cudaStreamSynchronize(stream), "radix page D2H sync")?;
    }
    Ok(buf)
}

impl super::blocks::RadixKvManager {
    pub fn release_pages(&mut self, kv: &mut PagedKvPool, pages: &[i32]) {
        for &p in pages {
            let idx = p as usize;
            if idx >= self.active_refs.len() {
                continue;
            }
            if self.active_refs[idx] > 0 {
                self.active_refs[idx] -= 1;
                if self.active_refs[idx] == 0 && self.block_refs[idx] == 0 {
                    kv.free_pages.push(p);
                }
            }
        }
    }

    pub(crate) fn bind_gpu_slot(
        &mut self,
        kv: Option<&mut PagedKvPool>,
        key: super::kvcore::keys::BlockKey,
        new_slot: Option<u32>,
    ) {
        let old_slot = self.core.machine().page(key).and_then(|n| n.loc.gpu);
        self.core.machine_mut().set_gpu_slot(key, new_slot);
        if old_slot == new_slot {
            return;
        }
        if let Some(old) = old_slot {
            let oi = old as usize;
            if oi < self.block_refs.len() {
                self.block_refs[oi] = self.block_refs[oi].saturating_sub(1);
                if self.active_refs[oi] == 0 && self.block_refs[oi] == 0 {
                    if let Some(kv) = kv {
                        kv.free_pages.push(old as i32);
                    }
                }
            }
        }
        if let Some(ns) = new_slot {
            let ni = ns as usize;
            if ni < self.block_refs.len() {
                self.block_refs[ni] += 1;
            }
        }
    }
}

