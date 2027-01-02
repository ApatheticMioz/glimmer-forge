//! GPU page capture helpers (split from `blocks.rs` to keep every
//! source file under the hygiene line limit).

use crate::cuda::{
    cudaMemcpyAsync, cudaStreamSynchronize, cuda_check, CudaStream,
    CUDA_MEMCPY_DEVICE_TO_DEVICE,
};
use crate::engine::PagedKvPool;
use anyhow::{bail, Result};

pub(crate) fn copy_gpu_page_d2d(
    kv: &PagedKvPool,
    src_page: i32,
    dst_page: i32,
    page_bytes: usize,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    if page_bytes == 0 {
        return Ok(());
    }
    if stream.is_null() {
        bail!("radix page D2D: null CUDA stream");
    }
    if kv.global_pool.ptr.is_null() {
        bail!("radix page D2D: null GPU pool pointer");
    }
    let min_bytes = (src_page.max(dst_page) as usize + 1) * page_bytes;
    if kv.global_pool.bytes < min_bytes {
        bail!("radix page D2D: pool buffer too small ({} < {min_bytes})", kv.global_pool.bytes);
    }
    let src = unsafe {
        (kv.global_pool.ptr as *const u8).add(src_page as usize * page_bytes)
            as *const std::ffi::c_void
    };
    let dst = unsafe {
        (kv.global_pool.ptr as *mut u8).add(dst_page as usize * page_bytes) as *mut std::ffi::c_void
    };
    unsafe {
        cuda_check(
            cudaMemcpyAsync(dst, src, page_bytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, stream),
            "radix page D2D",
        )?;
        cuda_check(cudaStreamSynchronize(stream), "radix page D2D sync")?;
    }
    Ok(())
}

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

    pub(crate) fn is_page_shared(&self, page: i32) -> bool {
        let idx = page as usize;
        if idx >= self.block_refs.len() || idx >= self.active_refs.len() {
            return false;
        }
        self.block_refs[idx] > 0 || self.active_refs[idx] > 1
    }

    /// CoW-clone `page` into a private GPU page when cached (`block_refs > 0`)
    /// or shared with another active sequence (`active_refs > 1`). The clone
    /// is never bound into the radix tree.
    pub(crate) fn cow_clone_page_if_shared(
        &mut self,
        kv: &mut PagedKvPool,
        page: i32,
        stream: *mut std::ffi::c_void,
    ) -> Result<i32> {
        if !self.is_page_shared(page) {
            return Ok(page);
        }
        let dst = self.alloc_pages(kv, 1)?[0];
        let page_bytes = kv.n_global_layers * crate::engine::KV_GLOBAL_LAYER_BYTES;
        let skip_test_copy = self.test_capture_mode() && stream.is_null();
        if page_bytes > 0 && !skip_test_copy {
            if let Err(e) = copy_gpu_page_d2d(kv, page, dst, page_bytes, stream) {
                self.release_pages(kv, &[dst]);
                return Err(e);
            }
        }
        self.release_pages(kv, &[page]);
        Ok(dst)
    }

    pub(crate) fn bind_gpu_slot(
        &mut self,
        kv: Option<&mut PagedKvPool>,
        key: super::kvcore::keys::BlockKey,
        new_slot: Option<u32>,
    ) {
        let Some(old_slot) = self.core.machine().page(key).map(|n| n.loc.gpu) else {
            return;
        };
        if !self.core.machine_mut().set_gpu_slot(key, new_slot) {
            return;
        }
        if old_slot == new_slot {
            return;
        }
        if let Some(old) = old_slot {
            let oi = old as usize;
            if oi < self.block_refs.len() {
                self.block_refs[oi] = self.block_refs[oi].saturating_sub(1);
                if oi < self.active_refs.len()
                    && self.active_refs[oi] == 0
                    && self.block_refs[oi] == 0
                {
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

