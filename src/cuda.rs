use anyhow::{bail, Result};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

pub type CudaStream = *mut c_void;
pub type CudaEvent = *mut c_void;
pub type CudaGraph = *mut c_void;
pub type CudaGraphExec = *mut c_void;

pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

extern "C" {
    pub fn cudaSetDeviceFlags(flags: u32) -> c_int;
    pub fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> c_int;
    pub fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    pub fn cudaMallocHost(ptr: *mut *mut c_void, size: usize) -> c_int;
    pub fn cudaFreeHost(ptr: *mut c_void) -> c_int;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> c_int;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: CudaStream,
    ) -> c_int;
    pub fn cudaMemsetAsync(dev_ptr: *mut c_void, value: c_int, count: usize, stream: CudaStream) -> c_int;
    pub fn cudaDeviceSynchronize() -> c_int;
    pub fn cudaStreamCreateWithFlags(stream: *mut CudaStream, flags: u32) -> c_int;
    pub fn cudaStreamDestroy(stream: CudaStream) -> c_int;
    pub fn cudaStreamSynchronize(stream: CudaStream) -> c_int;
    pub fn cudaEventCreateWithFlags(event: *mut CudaEvent, flags: u32) -> c_int;
    pub fn cudaEventDestroy(event: CudaEvent) -> c_int;
    pub fn cudaEventRecord(event: CudaEvent, stream: CudaStream) -> c_int;
    pub fn cudaEventSynchronize(event: CudaEvent) -> c_int;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: CudaEvent, end: CudaEvent) -> c_int;
    pub fn cudaStreamBeginCapture(stream: CudaStream, mode: c_int) -> c_int;
    pub fn cudaStreamEndCapture(stream: CudaStream, graph: *mut CudaGraph) -> c_int;
    pub fn cudaGraphInstantiateWithFlags(
        exec: *mut CudaGraphExec,
        graph: CudaGraph,
        flags: u64,
    ) -> c_int;
    pub fn cudaGraphLaunch(exec: CudaGraphExec, stream: CudaStream) -> c_int;
    pub fn cudaGraphDestroy(graph: CudaGraph) -> c_int;
    pub fn cudaGraphExecDestroy(exec: CudaGraphExec) -> c_int;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    pub fn cudaGetErrorString(err: c_int) -> *const c_char;
}

pub fn cuda_check(err: c_int, ctx: &str) -> Result<()> {
    if err == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = cudaGetErrorString(err);
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    bail!("CUDA error ({}) in {}: {}", err, ctx, msg);
}

/// Enable OS blocking sync (0x04 = cudaDeviceScheduleBlockingSync) so GPU waits use ~0.1 CPU cores instead of spinning at 100%!
pub fn init_blocking_sync() {
    unsafe {
        let _ = cudaSetDeviceFlags(0x04);
    }
}

pub fn vram_info() -> Result<(usize, usize)> {
    let mut free = 0usize;
    let mut total = 0usize;
    cuda_check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

pub struct DevBuf {
    pub ptr: *mut c_void,
    pub bytes: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: *mut c_void = ptr::null_mut();
        cuda_check(unsafe { cudaMalloc(&mut ptr, alloc_bytes) }, "cudaMalloc")?;
        Ok(Self { ptr, bytes: alloc_bytes })
    }

    pub fn from_slice<T: bytemuck::Pod>(data: &[T]) -> Result<Self> {
        let raw = bytemuck::cast_slice::<T, u8>(data);
        let b = Self::alloc(raw.len())?;
        b.copy_from_host(raw)?;
        Ok(b)
    }

    pub fn from_slice_async<T: bytemuck::Pod>(data: &[T], stream: CudaStream) -> Result<Self> {
        let raw = bytemuck::cast_slice::<T, u8>(data);
        let b = Self::alloc(raw.len())?;
        b.copy_from_host_async(raw, stream)?;
        Ok(b)
    }

    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            bail!("H2D overflow: {} > {}", data.len(), self.bytes);
        }
        cuda_check(
            unsafe {
                cudaMemcpy(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D",
        )
    }

    pub fn copy_from_host_async(&self, data: &[u8], stream: CudaStream) -> Result<()> {
        if data.len() > self.bytes {
            bail!("H2D async overflow: {} > {}", data.len(), self.bytes);
        }
        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr,
                    data.as_ptr() as *const c_void,
                    data.len(),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "cudaMemcpyAsync H2D",
        )
    }

    pub fn copy_from_pinned_async(
        &self,
        pin: &PinnedBuf,
        bytes: usize,
        stream: CudaStream,
    ) -> Result<()> {
        if bytes > self.bytes || bytes > pin.bytes {
            bail!("H2D pinned async overflow: {} > min({}, {})", bytes, self.bytes, pin.bytes);
        }
        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr,
                    pin.ptr as *const c_void,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    stream,
                )
            },
            "cudaMemcpyAsync pinned H2D",
        )
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            bail!("D2H overflow: {} > {}", dst.len(), self.bytes);
        }
        cuda_check(
            unsafe {
                cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr,
                    dst.len(),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H",
        )
    }

    pub fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }
    pub fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFree(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct PinnedBuf {
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

impl PinnedBuf {
    pub fn alloc(bytes: usize) -> Result<Self> {
        let mut ptr: *mut c_void = ptr::null_mut();
        cuda_check(unsafe { cudaMallocHost(&mut ptr, bytes.max(16)) }, "cudaMallocHost")?;
        Ok(Self {
            ptr: ptr as *mut u8,
            bytes: bytes.max(16),
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.bytes) }
    }

    pub fn copy_from_bytes(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > self.bytes {
            bail!("pinned copy overflow: {} > {}", data.len(), self.bytes);
        }
        unsafe {
            ptr::copy_nonoverlapping(data.as_ptr(), self.ptr, data.len());
        }
        Ok(())
    }

    /// Async device-to-host copy into this pinned buffer, mirroring
    /// `DevBuf::copy_from_pinned_async` in the opposite direction.
    /// Bounds-checked against `self.bytes`; the caller must keep the
    /// source device range live until `stream` (or an `Event` recorded
    /// on it) is synchronized before the buffer is reused.
    pub fn copy_to_pinned_async(
        &mut self,
        src: *const c_void,
        bytes: usize,
        stream: CudaStream,
    ) -> Result<()> {
        if bytes > self.bytes {
            bail!("D2H pinned async overflow: {} > {}", bytes, self.bytes);
        }
        cuda_check(
            unsafe {
                cudaMemcpyAsync(
                    self.ptr as *mut c_void,
                    src,
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    stream,
                )
            },
            "cudaMemcpyAsync D2H pinned",
        )
    }
}

/// Number of slots in a `PinnedRing` for the RAM-tier D2H staging path.
pub const PINNED_RING_SLOTS: usize = 8;

/// Round-robin ring of pinned staging buffers so async D2H copies can be
/// issued into distinct slots while earlier copies are still in flight;
/// a slot is only reused after an `Event` recorded on the same stream
/// has been synchronized. Allocation of the ring itself is the caller's
/// decision (Wave 2 allocates it only when `kv_ram_mib > 0`).
pub struct PinnedRing {
    slots: Vec<PinnedBuf>,
    next: usize,
}

impl PinnedRing {
    pub fn with_slot_bytes(slot_bytes: usize) -> Result<Self> {
        let mut slots = Vec::with_capacity(PINNED_RING_SLOTS);
        for _ in 0..PINNED_RING_SLOTS {
            slots.push(PinnedBuf::alloc(slot_bytes)?);
        }
        Ok(Self { slots, next: 0 })
    }

    /// Next slot in round-robin order (advances the cursor).
    pub fn next_slot(&mut self) -> &mut PinnedBuf {
        let slot = &mut self.slots[self.next];
        self.next = (self.next + 1) % PINNED_RING_SLOTS;
        slot
    }

    /// Next slot index and mutable reference in round-robin order (advances the cursor).
    pub fn next_slot_indexed(&mut self) -> (usize, &mut PinnedBuf) {
        let idx = self.next;
        self.next = (self.next + 1) % PINNED_RING_SLOTS;
        (idx, &mut self.slots[idx])
    }

    /// Borrow a specific slot by index.
    pub fn slot(&self, idx: usize) -> &PinnedBuf {
        &self.slots[idx]
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaFreeHost(self.ptr as *mut c_void);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

pub struct Stream {
    pub raw: CudaStream,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new() -> Result<Self> {
        let mut raw: CudaStream = ptr::null_mut();
        // Default stream sync semantics (flags = 0) so stream-0 H2D/memset never races with this stream!
        cuda_check(unsafe { cudaStreamCreateWithFlags(&mut raw, 0) }, "cudaStreamCreateWithFlags")?;
        Ok(Self { raw })
    }

    pub fn sync(&self) -> Result<()> {
        cuda_check(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaStreamDestroy(self.raw);
            }
        }
    }
}

pub struct Event {
    pub raw: CudaEvent,
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Event {
    pub fn new(timing: bool) -> Result<Self> {
        let mut raw: CudaEvent = ptr::null_mut();
        // cudaEventDisableTiming = 2
        let flags = if timing { 0 } else { 2 };
        cuda_check(unsafe { cudaEventCreateWithFlags(&mut raw, flags) }, "cudaEventCreateWithFlags")?;
        Ok(Self { raw })
    }

    pub fn record(&self, stream: CudaStream) -> Result<()> {
        cuda_check(unsafe { cudaEventRecord(self.raw, stream) }, "cudaEventRecord")
    }

    pub fn synchronize(&self) -> Result<()> {
        cuda_check(unsafe { cudaEventSynchronize(self.raw) }, "cudaEventSynchronize")
    }

    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        let mut ms = 0.0f32;
        cuda_check(
            unsafe { cudaEventElapsedTime(&mut ms, self.raw, end.raw) },
            "cudaEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaEventDestroy(self.raw);
            }
        }
    }
}

pub struct GraphExec {
    pub raw: CudaGraphExec,
}

unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl GraphExec {
    pub fn capture<F: FnOnce() -> Result<()>>(stream: CudaStream, f: F) -> Result<Self> {
        // cudaStreamCaptureModeRelaxed = 2
        cuda_check(unsafe { cudaStreamBeginCapture(stream, 2) }, "cudaStreamBeginCapture")?;
        let body_res = f();
        let mut graph: CudaGraph = ptr::null_mut();
        let end_err = unsafe { cudaStreamEndCapture(stream, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe { let _ = cudaGraphDestroy(graph); }
            }
            return Err(e);
        }
        if let Err(e) = cuda_check(end_err, "cudaStreamEndCapture") {
            if !graph.is_null() {
                unsafe {
                    let _ = cudaGraphDestroy(graph);
                }
            }
            return Err(e);
        }
        let mut exec: CudaGraphExec = ptr::null_mut();
        let inst_err = unsafe { cudaGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe { let _ = cudaGraphDestroy(graph); }
        cuda_check(inst_err, "cudaGraphInstantiateWithFlags")?;
        Ok(Self { raw: exec })
    }

    pub fn launch(&self, stream: CudaStream) -> Result<()> {
        cuda_check(unsafe { cudaGraphLaunch(self.raw, stream) }, "cudaGraphLaunch")
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaGraphExecDestroy(self.raw);
            }
        }
    }
}

/// Process-wide serializer for GPU-touching unit tests so `cargo test --release`
/// runs cleanly in parallel without requiring `--test-threads=1`.
#[cfg(test)]
pub(crate) fn gpu_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}
