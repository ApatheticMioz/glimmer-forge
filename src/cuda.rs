use anyhow::{bail, Result};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Mutex, OnceLock};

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
    pub fn cudaDriverGetVersion(driver_version: *mut c_int) -> c_int;
    pub fn cudaRuntimeGetVersion(runtime_version: *mut c_int) -> c_int;
    pub fn cudaGetDeviceProperties(prop: *mut u8, device: c_int) -> c_int;
    pub fn cudaGetDevice(device: *mut c_int) -> c_int;
}

/// Opt-in bounded launch/operation trace ring capacity. Fixed allocation,
/// zero hot-path allocation when disabled.
pub const CUDA_TRACE_RING_CAP: usize = 64;

const PHASE_NAMES: &[&str] = &[
    "unknown", "idle", "load", "restore", "prefill", "decode", "draft", "vision", "selftest",
];

fn phase_code(phase: &str) -> u8 {
    PHASE_NAMES
        .iter()
        .position(|p| *p == phase)
        .unwrap_or(0) as u8
}

#[derive(Clone, Debug)]
pub struct CudaRuntimeConfig {
    pub model_fingerprint: String,
    pub model_name: String,
    pub backend_profile: String,
    pub max_ctx: u64,
    pub max_slots: u64,
    pub max_batch: u64,
    pub draft_slots: u64,
    pub swa_type: String,
    pub vision_mode: String,
    pub snapshot_cache_mib: u64,
    pub lora_enabled: bool,
    pub diagnostics_mode: String,
    pub build_info: String,
}

impl Default for CudaRuntimeConfig {
    fn default() -> Self {
        Self {
            model_fingerprint: "unknown".into(), model_name: "unknown".into(),
            backend_profile: "unknown".into(), swa_type: "unknown".into(),
            vision_mode: "unknown".into(), diagnostics_mode: "off".into(),
            max_ctx: 0, max_slots: 0, max_batch: 0, draft_slots: 0,
            snapshot_cache_mib: 0, lora_enabled: false,
            build_info: format!("glimmer-forge {}", env!("CARGO_PKG_VERSION")),
        }
    }
}

static RUNTIME_CFG: OnceLock<Mutex<CudaRuntimeConfig>> = OnceLock::new();
static TRACE_ENABLED: AtomicBool = AtomicBool::new(false);
static CURRENT_REQ_ID: AtomicU64 = AtomicU64::new(0);
static CURRENT_PHASE: AtomicU8 = AtomicU8::new(0);
static KV_PAGES_USED: AtomicU64 = AtomicU64::new(0);
static KV_PAGES_TOTAL: AtomicU64 = AtomicU64::new(0);
static ACTIVE_SLOTS: AtomicU64 = AtomicU64::new(0);

struct TraceRing {
    entries: VecDeque<crate::diagnostics::CudaTraceEntry>,
    next_seq: u64,
}

static TRACE_RING: OnceLock<Mutex<TraceRing>> = OnceLock::new();

fn trace_ring() -> &'static Mutex<TraceRing> {
    TRACE_RING.get_or_init(|| {
        Mutex::new(TraceRing {
            entries: VecDeque::with_capacity(CUDA_TRACE_RING_CAP),
            next_seq: 1,
        })
    })
}

pub fn configure_runtime(cfg: CudaRuntimeConfig) {
    *RUNTIME_CFG
        .get_or_init(|| Mutex::new(CudaRuntimeConfig::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = cfg;
    let env_trace = std::env::var("GLIMMER_CUDA_TRACE").ok().as_deref() == Some("1");
    if env_trace {
        TRACE_ENABLED.store(true, Ordering::SeqCst);
    }
}

pub fn set_trace_enabled(enabled: bool) {
    let env_trace = std::env::var("GLIMMER_CUDA_TRACE").ok().as_deref() == Some("1");
    TRACE_ENABLED.store(enabled || env_trace, Ordering::SeqCst);
}

pub fn trace_enabled() -> bool {
    TRACE_ENABLED.load(Ordering::Relaxed)
}

pub fn set_cuda_phase(phase: &str) {
    CURRENT_PHASE.store(phase_code(phase), Ordering::Relaxed);
}

pub fn set_request_phase(req_id: u64, phase: &str) {
    CURRENT_REQ_ID.store(req_id, Ordering::Relaxed);
    CURRENT_PHASE.store(phase_code(phase), Ordering::Relaxed);
}

static ENDPOINT: OnceLock<Mutex<String>> = OnceLock::new();

pub fn set_endpoint(endpoint: &str) {
    *ENDPOINT
        .get_or_init(|| Mutex::new("openai_chat".to_string()))
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = endpoint.to_string();
}

fn current_endpoint() -> String {
    ENDPOINT
        .get_or_init(|| Mutex::new("openai_chat".to_string()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

pub fn set_kv_runtime_state(pages_used: u64, pages_total: u64, active_slots: u64) {
    KV_PAGES_USED.store(pages_used, Ordering::Relaxed);
    KV_PAGES_TOTAL.store(pages_total, Ordering::Relaxed);
    ACTIVE_SLOTS.store(active_slots, Ordering::Relaxed);
}

fn sanitize_label(raw: &str, max: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_ascii_graphic() || c == ' ' { c } else { ' ' })
        .take(max)
        .collect();
    let trimmed = cleaned.trim().to_string();
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed
    }
}

fn push_trace(mut entry: crate::diagnostics::CudaTraceEntry) {
    if !trace_enabled() {
        return;
    }
    let mut ring = trace_ring().lock().unwrap_or_else(|e| e.into_inner());
    entry.seq = ring.next_seq;
    ring.next_seq = ring.next_seq.wrapping_add(1);
    if ring.entries.len() == CUDA_TRACE_RING_CAP {
        ring.entries.pop_front();
    }
    ring.entries.push_back(entry);
}

fn current_trace_slot(kind: &str, operation: &str) -> crate::diagnostics::CudaTraceEntry {
    let phase = PHASE_NAMES
        .get(CURRENT_PHASE.load(Ordering::Relaxed) as usize)
        .copied()
        .unwrap_or("unknown");
    crate::diagnostics::CudaTraceEntry {
        seq: 0,
        request_id: CURRENT_REQ_ID.load(Ordering::Relaxed),
        phase: phase.to_string(),
        operation: sanitize_label(operation, 160),
        kind: kind.to_string(),
        grid_x: 0, grid_y: 0, grid_z: 0, block_x: 0, block_y: 0, block_z: 0,
        smem_bytes: 0, stream_id: 0, m: 0, m_pad: 0, rows: 0, cols: 0, kv_len: 0,
    }
}

pub fn trace_operation(kind: &str, operation: &str) {
    if !trace_enabled() {
        return;
    }
    push_trace(current_trace_slot(kind, operation));
}

#[allow(clippy::too_many_arguments)]
pub fn trace_launch(
    operation: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    smem_bytes: u64,
    stream: CudaStream,
    m: u32,
    m_pad: u32,
    rows: u32,
    cols: u32,
    kv_len: u32,
) {
    if !trace_enabled() {
        return;
    }
    let mut entry = current_trace_slot("launch", operation);
    entry.grid_x = grid.0 as u64;
    entry.grid_y = grid.1 as u64;
    entry.grid_z = grid.2 as u64;
    entry.block_x = block.0 as u64;
    entry.block_y = block.1 as u64;
    entry.block_z = block.2 as u64;
    entry.smem_bytes = smem_bytes;
    entry.stream_id = stream as usize as u64;
    entry.m = m as u64;
    entry.m_pad = m_pad as u64;
    entry.rows = rows as u64;
    entry.cols = cols as u64;
    entry.kv_len = kv_len as u64;
    push_trace(entry);
}

fn trace_snapshot() -> Vec<crate::diagnostics::CudaTraceEntry> {
    let ring = trace_ring().lock().unwrap_or_else(|e| e.into_inner());
    ring.entries.iter().cloned().collect()
}

pub fn cuda_error_name(code: c_int) -> String {
    let name = match code {
        0 => "cudaSuccess",
        1 => "cudaErrorInvalidValue",
        2 => "cudaErrorMemoryAllocation",
        3 => "cudaErrorInitializationError",
        4 => "cudaErrorCudartUnloading",
        9 => "cudaErrorInvalidConfiguration",
        11 => "cudaErrorInvalidPitchValue",
        13 => "cudaErrorInvalidMemcpyDirection",
        17 => "cudaErrorInvalidDeviceFunction",
        21 => "cudaErrorNoDevice",
        34 => "cudaErrorInvalidDevice",
        46 => "cudaErrorDevicesUnavailable",
        68 => "cudaErrorInvalidSurface",
        98 => "cudaErrorInvalidDevicePointer",
        209 => "cudaErrorNoKernelImageForDevice",
        400 => "cudaErrorInvalidResourceHandle",
        500 => "cudaErrorNotReady",
        600 => "cudaErrorIllegalAddress_old",
        700 => "cudaErrorIllegalAddress",
        701 => "cudaErrorLaunchOutOfResources",
        702 => "cudaErrorLaunchTimeout",
        703 => "cudaErrorLaunchFailure",
        708 => "cudaErrorUnsupportedLaunchConfig",
        710 => "cudaErrorAssert",
        715 => "cudaErrorIllegalInstruction",
        716 => "cudaErrorMisalignedAddress",
        717 => "cudaErrorInvalidAddressSpace",
        718 => "cudaErrorInvalidPc",
        719 => "cudaErrorLaunchFailure_unspecified",
        999 => "cudaErrorUnknown",
        _ => return format!("cudaError_{code}"),
    };
    name.to_string()
}

fn cuda_error_string(code: c_int) -> String {
    let raw = unsafe {
        let p = cudaGetErrorString(code);
        if p.is_null() {
            "unknown CUDA error".to_string()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    sanitize_label(&raw, 160)
}

#[derive(Clone, Debug)]
pub struct CudaEnvInfo {
    pub gpu_name: String,
    pub driver_version: String,
    pub cuda_runtime_version: String,
    pub cuda_launch_blocking: bool,
    pub trace_enabled: bool,
}

fn format_cuda_version(raw: c_int) -> String {
    if raw <= 0 {
        "unknown".to_string()
    } else {
        format!("{}.{}", raw / 1000, (raw % 1000) / 10)
    }
}

pub fn env_info() -> CudaEnvInfo {
    let mut gpu_name = "unknown".to_string();
    let mut driver_raw = 0i32;
    let mut runtime_raw = 0i32;
    unsafe {
        if cudaDriverGetVersion(&mut driver_raw) != 0 { driver_raw = 0; }
        if cudaRuntimeGetVersion(&mut runtime_raw) != 0 { runtime_raw = 0; }
        let mut dev = 0i32;
        if cudaGetDevice(&mut dev) == 0 {
            let mut buf = vec![0u8; 4096];
            if cudaGetDeviceProperties(buf.as_mut_ptr(), dev) == 0 {
                let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
                let raw = String::from_utf8_lossy(&buf[..end]).into_owned();
                gpu_name = sanitize_label(&raw, 160);
            }
        }
    }
    CudaEnvInfo {
        gpu_name,
        driver_version: format_cuda_version(driver_raw),
        cuda_runtime_version: format_cuda_version(runtime_raw),
        cuda_launch_blocking: matches!(
            std::env::var("CUDA_LAUNCH_BLOCKING").ok().as_deref(),
            Some("1" | "true" | "TRUE")
        ),
        trace_enabled: trace_enabled(),
    }
}

pub fn build_cuda_error_record(code: c_int, operation: &str) -> crate::diagnostics::CudaErrorRecord {
    let cfg = RUNTIME_CFG
        .get_or_init(|| Mutex::new(CudaRuntimeConfig::default()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let info = env_info();
    let (free, total) = {
        let mut free = 0usize;
        let mut total = 0usize;
        if unsafe { cudaMemGetInfo(&mut free, &mut total) } == 0 {
            (free, total)
        } else {
            (0, 0)
        }
    };
    let mib = |b: usize| (b as u64) / (1024 * 1024);
    let req_id = CURRENT_REQ_ID.load(Ordering::Relaxed);
    let phase = PHASE_NAMES
        .get(CURRENT_PHASE.load(Ordering::Relaxed) as usize)
        .copied()
        .unwrap_or("unknown")
        .to_string();
    let ring = trace_snapshot();
    crate::diagnostics::CudaErrorRecord {
        schema_version: crate::diagnostics::SCHEMA_VERSION,
        event_type: "cuda_error",
        ts_unix_ms: crate::diagnostics::current_ts_unix_ms(),
        run_id: "glimmer-forge".to_string(),
        request_id: req_id,
        correlation_id: if req_id == 0 {
            "req_000000".to_string()
        } else {
            format!("req_{req_id:06}")
        },
        endpoint: current_endpoint(),
        phase,
        operation: sanitize_label(operation, 160),
        op_sequence: ring.last().map_or(0, |e| e.seq),
        error_code: code as i64,
        error_name: sanitize_label(&cuda_error_name(code), 160),
        error_string: cuda_error_string(code),
        cuda_launch_blocking: info.cuda_launch_blocking,
        sticky_error_hint: crate::diagnostics::sanitize::CUDA_STICKY_HINT.to_string(),
        model_fingerprint: sanitize_label(&cfg.model_fingerprint, 160),
        model_name: sanitize_label(&cfg.model_name, 160),
        backend_profile: cfg.backend_profile,
        max_ctx: cfg.max_ctx,
        max_slots: cfg.max_slots,
        max_batch: cfg.max_batch,
        draft_slots: cfg.draft_slots,
        swa_type: cfg.swa_type,
        vision_mode: cfg.vision_mode,
        snapshot_cache_mib: cfg.snapshot_cache_mib,
        lora_enabled: cfg.lora_enabled,
        diagnostics_mode: cfg.diagnostics_mode,
        gpu_name: info.gpu_name,
        driver_version: info.driver_version,
        cuda_runtime_version: info.cuda_runtime_version,
        build_info: sanitize_label(&cfg.build_info, 160),
        vram_free_mib: mib(free),
        vram_used_mib: mib(total.saturating_sub(free)),
        vram_total_mib: mib(total),
        kv_pool_pages_used: KV_PAGES_USED.load(Ordering::Relaxed),
        kv_pool_pages_total: KV_PAGES_TOTAL.load(Ordering::Relaxed),
        active_slots: ACTIVE_SLOTS.load(Ordering::Relaxed),
        trace_enabled: info.trace_enabled,
        launch_ring_len: ring.len() as u64,
        launch_ring: ring,
    }
}

fn safe_fatal_label(raw: &str) -> String {
    let label = sanitize_label(raw, 160);
    if crate::diagnostics::sanitize::is_safe_cuda_label(&label) {
        label
    } else {
        "redacted_operation".to_string()
    }
}

fn report_fatal_cuda(code: c_int, operation: &str) {
    let mut record = build_cuda_error_record(code, operation);
    record.operation = safe_fatal_label(&record.operation);
    // Write + fsync the structured fatal JSONL record before stderr/abort.
    let _ = crate::diagnostics::report_cuda_error(record.clone());
    match serde_json::to_string(&record) {
        Ok(json) => eprintln!("FATAL CUDA error: {json}"),
        Err(_) => eprintln!(
            "FATAL CUDA error ({} {}) in {}: {}",
            code,
            record.error_name,
            record.operation,
            record.error_string
        ),
    }
}

pub fn cuda_check(err: c_int, ctx: &str) -> Result<()> {
    if err == 0 {
        return Ok(());
    }
    // Only failed checks enter the ring: recording every successful check
    // evicted causal launches from the 64-entry window before a later fault.
    trace_operation("check", ctx);
    let msg = cuda_error_string(err);
    report_fatal_cuda(err, ctx);
    bail!("CUDA error ({}) in {}: {}", err, ctx, msg);
}

/// C++ `q4tc_check_cuda` fatal hook: writes the structured fatal bundle and
/// aborts immediately (no CUDA kernel rewrites required).
#[no_mangle]
pub extern "C" fn glimmer_cuda_fatal_hook(err: c_int, what: *const c_char) {
    let op = if what.is_null() {
        "unknown".to_string()
    } else {
        unsafe { CStr::from_ptr(what).to_string_lossy().into_owned() }
    };
    report_fatal_cuda(err, &op);
    std::process::abort();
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

/// Process-wide serializer for tests touching the global CUDA trace ring
/// (`TRACE_RING` / `TRACE_ENABLED`), shared by `cuda::tests::*` and
/// `diagnostics::brutal_tests::*`. A module-local lock cannot serialize
/// tests in another module, so parallel `cargo test` runs interleaved ring
/// entries and `launch_ring_len` assertions flaked. Callers must hold this
/// guard for the whole test and call [`reset_cuda_trace_for_test`] first.
#[cfg(test)]
pub(crate) fn cuda_trace_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Clear the global trace ring and disable trace capture, for a
/// deterministic starting state. Must be called while holding
/// [`cuda_trace_test_lock`]. Disables directly (rather than via
/// `set_trace_enabled(false)`) so a `GLIMMER_CUDA_TRACE=1` environment
/// cannot re-enable capture mid-test.
#[cfg(test)]
pub(crate) fn reset_cuda_trace_for_test() {
    {
        let mut ring = trace_ring().lock().unwrap_or_else(|e| e.into_inner());
        ring.entries.clear();
        ring.next_seq = 1;
    }
    TRACE_ENABLED.store(false, Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fatal_bundle_carries_trace_ring_phase_and_runtime_config() {
        let _guard = cuda_trace_test_lock();
        reset_cuda_trace_for_test();
        configure_runtime(CudaRuntimeConfig {
            model_fingerprint: "0123456789abcdef0123456789abcdef".to_string(),
            model_name: "model.gguf".to_string(),
            backend_profile: "profile1_q4tc".to_string(),
            max_ctx: 131072,
            max_slots: 8,
            max_batch: 6144,
            draft_slots: 8,
            swa_type: "q8_0".to_string(),
            vision_mode: "auto".to_string(),
            snapshot_cache_mib: 384,
            diagnostics_mode: "trace".to_string(),
            ..Default::default()
        });
        set_trace_enabled(true);
        set_trace_enabled(false);
        // Force-enable even if env is unset for deterministic ring capture.
        TRACE_ENABLED.store(true, Ordering::SeqCst);
        set_request_phase(42, "prefill");
        trace_launch(
            "gemm_q4tcqe_prefill_kernel launch",
            (128, 1, 1),
            (256, 1, 1),
            32768,
            ptr::null_mut(),
            16,
            16,
            8704,
            6656,
            2048,
        );
        trace_operation("check", "cudaStreamSynchronize");
        let rec = build_cuda_error_record(700, "gemm_q4tcqe_prefill_kernel launch");
        assert_eq!(rec.event_type, "cuda_error");
        assert_eq!(rec.schema_version, crate::diagnostics::SCHEMA_VERSION);
        assert_eq!(rec.request_id, 42);
        assert_eq!(rec.correlation_id, "req_000042");
        assert_eq!(rec.phase, "prefill");
        assert_eq!(rec.operation, "gemm_q4tcqe_prefill_kernel launch");
        assert_eq!(rec.error_code, 700);
        assert_eq!(rec.error_name, "cudaErrorIllegalAddress");
        assert_eq!(rec.model_name, "model.gguf");
        assert_eq!(rec.max_ctx, 131072);
        assert_eq!(rec.backend_profile, "profile1_q4tc");
        assert!(rec.trace_enabled);
        assert!(rec.launch_ring_len >= 2, "trace ring missing: {rec:?}");
        let launch = &rec.launch_ring[rec.launch_ring_len as usize - 2];
        assert_eq!(launch.kind, "launch");
        assert_eq!(launch.m, 16);
        assert_eq!(launch.m_pad, 16);
        assert_eq!(launch.rows, 8704);
        assert_eq!(launch.cols, 6656);
        assert_eq!(launch.kv_len, 2048);
        assert_eq!(launch.smem_bytes, 32768);
        assert!(!rec.sticky_error_hint.is_empty());
        set_request_phase(0, "idle");
        TRACE_ENABLED.store(false, Ordering::SeqCst);
    }

    #[test]
    fn unchecked_kernel_launch_trace_names_prior_operation() {
        let _guard = cuda_trace_test_lock();
        reset_cuda_trace_for_test();
        let _ = trace_ring();
        TRACE_ENABLED.store(true, Ordering::SeqCst);
        set_request_phase(4242, "prefill");
        trace_operation("launch", "glimmer_w8a8_iq_matmul");
        trace_operation("launch", "glimmer_dflash_conv_side0_to_qe");
        trace_operation("check", "cudaStreamSynchronize");
        let rec = build_cuda_error_record(700, "cudaStreamSynchronize");
        let ring = &rec.launch_ring;
        assert!(ring.iter().any(|e| e.kind == "launch" && e.operation == "glimmer_w8a8_iq_matmul"));
        assert!(ring.iter().any(|e| e.kind == "launch" && e.operation == "glimmer_dflash_conv_side0_to_qe"));
        let last_launch = ring.iter().rev().find(|e| e.kind == "launch").expect("launch entry");
        assert_eq!(last_launch.operation, "glimmer_dflash_conv_side0_to_qe");
        assert_eq!(rec.request_id, 4242);
        TRACE_ENABLED.store(false, Ordering::SeqCst);
        set_request_phase(0, "idle");
    }

    #[test]
    fn successful_cuda_check_does_not_flood_trace_ring() {
        let _guard = cuda_trace_test_lock();
        reset_cuda_trace_for_test();
        TRACE_ENABLED.store(true, Ordering::SeqCst);
        for _ in 0..CUDA_TRACE_RING_CAP * 2 {
            cuda_check(0, "successful check").unwrap();
        }
        let ring = trace_ring().lock().unwrap();
        assert!(ring.entries.is_empty(), "successful checks must not enter the ring");
        TRACE_ENABLED.store(false, Ordering::SeqCst);
    }

    #[test]
    fn cuda_check_error_writes_fatal_record_immediately() {
        let _guard = cuda_trace_test_lock();
        reset_cuda_trace_for_test();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fatal.jsonl");
        let sink = crate::diagnostics::DiagnosticsSink::new(crate::diagnostics::DiagnosticsConfig {
            mode: crate::diagnostics::DiagnosticsMode::Summary,
            file: Some(path.clone()),
            ..Default::default()
        })
        .unwrap()
        .expect("sink");
        crate::diagnostics::install_cuda_diagnostics(Some(sink));
        set_request_phase(7, "decode");
        let err = cuda_check(1, "test_kernel launch").unwrap_err();
        assert!(err.to_string().contains("test_kernel launch"), "{err}");
        let text = std::fs::read_to_string(&path).unwrap();
        let line = text.lines().next().expect("fatal record line");
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(v["event_type"], "cuda_error");
        assert_eq!(v["phase"], "decode");
        assert_eq!(v["request_id"], 7);
        assert_eq!(v["error_code"], 1);
        assert_eq!(v["operation"], "test_kernel launch");
        crate::diagnostics::install_cuda_diagnostics(None);
        set_request_phase(0, "idle");
    }
}
