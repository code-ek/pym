//! Full-GPU 2x A10 (Design B) forward pass and hybrid VRAM-cache + pym-cpu 4-NUMA MoE backend.
//!
//! Architecture:
//! - Auto-detects 1 or 2+ CUDA GPUs and splits layers evenly across devices (Design B, e.g. 0..20 on GPU0, 20..40 + LM head on GPU1).
//! - Dense weights (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `comp`, `idx`, `shared`, `engram.kv`, `head`) live in VRAM on their owning GPU;
//!   all `Q8_0` matrices are automatically repacked to `Q8_0_SOA` on load (`464 GB/s` on A10 `sm_86`).
//! - Routed experts use a per-GPU VRAM expert cache (using ~85% of remaining free VRAM across both cards, ~2,700 experts on 2x A10)
//!   with dynamic LFU promotion, overlapped concurrently with `pym-cpu` 4-NUMA thread teams (`316 GB/s` DRAM) for cache misses.
//! - If all experts fit in VRAM (e.g. toy model), `pym-cpu` is skipped and 100% of compute runs on GPU.
//! - Implements `pym_runtime::Backend` directly so `pym-server` serves OpenAI/Anthropic traffic at full speed.

use crate::cs_head::CsHeadIndex;
use crate::dspark::{DsparkDrafter, DsparkSeqWin, DSPARK_BLOCK, DSPARK_WIN_RING};
use crate::tp2::{MainHead, Tp2Comm, Tp2HeadCtx};
use crate::weights::{Model, Hc};
use pym_cpu::gguf_adapter::format_from_ggml;
use pym_cpu::lane::{CpuLane, LaneConfig, Pick as LanePick, MAX_TOKENS};
use pym_cpu::numa::Topology;
use pym_cpu::quant::Format;
use pym_cpu::store::{ExpertSource, ExpertStore, Mat as CpuMat, Split};
use pym_kernels::ffi::{self, PymAttn, PymMv};
use pym_kernels::gpu::{check, device_info, DeviceInfo, HostMapped};
use pym_kernels::quant::{repack_q8_0_soa, QType};
use pym_runtime::backend::{Backend, BackendError, BackendErrorKind, ForwardOut, KvSegment, ModelInfo, Routing, SeqId};
use pym_runtime::TokenId;
use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::os::raw::{c_int, c_uint};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, OnceLock};

const COMP_SNAP_RING: usize = 32;
const PROMO_SLOTS_PER_GPU: usize = 16;

// ------------------------------------------------------------------ CUDA runtime FFI

pub(crate) const CUDA_MEMCPY_H2D: c_int = 1;
pub(crate) const CUDA_MEMCPY_D2H: c_int = 2;
pub(crate) const CUDA_MEMCPY_D2D: c_int = 3;

pub(crate) const EPI_NONE: c_int = 0;
pub(crate) const EPI_SWIGLU: c_int = 1;
pub(crate) const EPI_SCALE: c_int = 2;

extern "C" {
    fn cudaGetDeviceCount(count: *mut c_int) -> c_int;
    fn cudaSetDevice(device: c_int) -> c_int;
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> c_int;
    fn cudaFree(dev_ptr: *mut c_void) -> c_int;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int) -> c_int;
    pub(crate) fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, count: usize, kind: c_int, stream: *mut c_void) -> c_int;
    fn cudaMemsetAsync(dev_ptr: *mut c_void, value: c_int, count: usize, stream: *mut c_void) -> c_int;
    fn cudaStreamCreate(stream: *mut *mut c_void) -> c_int;
    fn cudaStreamDestroy(stream: *mut c_void) -> c_int;
    fn cudaStreamSynchronize(stream: *mut c_void) -> c_int;
    fn cudaEventCreateWithFlags(event: *mut *mut c_void, flags: c_uint) -> c_int;
    fn cudaEventDestroy(event: *mut c_void) -> c_int;
    pub(crate) fn cudaEventRecord(event: *mut c_void, stream: *mut c_void) -> c_int;
    fn cudaEventSynchronize(event: *mut c_void) -> c_int;
    fn cudaEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> c_int;
    pub(crate) fn cudaStreamWaitEvent(stream: *mut c_void, event: *mut c_void, flags: c_uint) -> c_int;
    #[allow(dead_code)]
    fn cudaDeviceSynchronize() -> c_int;
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
    fn cudaHostRegister(ptr: *mut c_void, size: usize, flags: c_uint) -> c_int;
    fn cudaHostUnregister(ptr: *mut c_void) -> c_int;
}

const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;
const CUDA_HOST_REGISTER_PORTABLE: c_uint = 1;
const CUDA_HOST_REGISTER_READ_ONLY: c_uint = 8;

pub(crate) fn cu(rc: c_int, ctx: &str) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("CUDA error {rc} at {ctx}"))
    }
}

pub(crate) fn set_dev(dev: i32) -> Result<(), String> {
    cu(unsafe { cudaSetDevice(dev) }, "cudaSetDevice")
}

// ------------------------------------------------------------------ RAII GPU & pinned buffers

pub(crate) struct DevBuf {
    pub(crate) dev: i32,
    pub(crate) ptr: *mut u8,
    pub(crate) bytes: usize,
}

unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub(crate) fn alloc(dev: i32, bytes: usize) -> Result<Self, String> {
        set_dev(dev)?;
        let sz = bytes.max(64);
        let mut p: *mut c_void = std::ptr::null_mut();
        cu(unsafe { cudaMalloc(&mut p, sz) }, "cudaMalloc")?;
        Ok(DevBuf { dev, ptr: p as *mut u8, bytes: sz })
    }

    pub(crate) fn from_bytes(dev: i32, data: &[u8]) -> Result<Self, String> {
        let b = Self::alloc(dev, data.len())?;
        if !data.is_empty() {
            cu(unsafe { cudaMemcpy(b.ptr as *mut c_void, data.as_ptr() as *const c_void, data.len(), CUDA_MEMCPY_H2D) }, "cudaMemcpy H2D")?;
        }
        Ok(b)
    }

    pub(crate) fn from_f32(dev: i32, data: &[f32]) -> Result<Self, String> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
        Self::from_bytes(dev, bytes)
    }

    pub(crate) fn from_f64(dev: i32, data: &[f64]) -> Result<Self, String> {
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 8) };
        Self::from_bytes(dev, bytes)
    }

    pub(crate) fn zero(&self, stream: *mut c_void) -> Result<(), String> {
        set_dev(self.dev)?;
        cu(unsafe { cudaMemsetAsync(self.ptr as *mut c_void, 0, self.bytes, stream) }, "cudaMemsetAsync")
    }

    pub(crate) fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }
    pub(crate) fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = cudaSetDevice(self.dev);
                let _ = cudaFree(self.ptr as *mut c_void);
            }
        }
    }
}

/// Non-owning aligned view into a `DevBuf` arena (no `Drop`, zero double-free risk).
#[derive(Clone, Copy)]
pub(crate) struct DevSlice {
    pub(crate) dev: i32,
    pub(crate) ptr: *mut u8,
    pub(crate) bytes: usize,
}

unsafe impl Send for DevSlice {}
unsafe impl Sync for DevSlice {}

impl DevSlice {
    pub(crate) fn sub(base: &DevBuf, offset: usize, bytes: usize) -> Self {
        debug_assert!(offset + bytes <= base.bytes, "DevSlice out of bounds: {offset} + {bytes} > {}", base.bytes);
        DevSlice { dev: base.dev, ptr: unsafe { base.ptr.add(offset) }, bytes }
    }
    pub(crate) fn zero(&self, stream: *mut c_void) -> Result<(), String> {
        set_dev(self.dev)?;
        cu(unsafe { cudaMemsetAsync(self.ptr as *mut c_void, 0, self.bytes, stream) }, "cudaMemsetAsync")
    }
    pub(crate) fn as_ptr<T>(&self) -> *const T {
        self.ptr as *const T
    }
    pub(crate) fn as_mut_ptr<T>(&self) -> *mut T {
        self.ptr as *mut T
    }
}

pub(crate) struct CudaEvent {
    dev: i32,
    pub(crate) raw: *mut c_void,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub(crate) fn new(dev: i32) -> Result<Self, String> {
        set_dev(dev)?;
        let mut e: *mut c_void = std::ptr::null_mut();
        cu(unsafe { cudaEventCreateWithFlags(&mut e, CUDA_EVENT_DISABLE_TIMING) }, "cudaEventCreateWithFlags")?;
        Ok(CudaEvent { dev, raw: e })
    }

    pub(crate) fn new_timed(dev: i32) -> Result<Self, String> {
        set_dev(dev)?;
        let mut e: *mut c_void = std::ptr::null_mut();
        cu(unsafe { cudaEventCreateWithFlags(&mut e, 0) }, "cudaEventCreateWithFlags(timed)")?;
        Ok(CudaEvent { dev, raw: e })
    }

    pub(crate) fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f32, String> {
        let mut ms: f32 = 0.0;
        cu(unsafe { cudaEventElapsedTime(&mut ms, start.raw, end.raw) }, "cudaEventElapsedTime")?;
        Ok(ms)
    }
}

fn cublas_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var_os("PYM_DISABLE_CUBLAS").is_none())
}

fn profile_inner_enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("PYM_PROFILE_INNER").ok().as_deref() == Some("1"))
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaSetDevice(self.dev);
                let _ = cudaEventDestroy(self.raw);
            }
        }
    }
}

pub(crate) struct Stream {
    dev: i32,
    pub(crate) raw: *mut c_void,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub(crate) fn new(dev: i32) -> Result<Self, String> {
        set_dev(dev)?;
        let mut s: *mut c_void = std::ptr::null_mut();
        cu(unsafe { cudaStreamCreate(&mut s) }, "cudaStreamCreate")?;
        Ok(Stream { dev, raw: s })
    }
    pub(crate) fn sync(&self) -> Result<(), String> {
        set_dev(self.dev)?;
        cu(unsafe { cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = cudaSetDevice(self.dev);
                let _ = cudaStreamDestroy(self.raw);
            }
        }
    }
}

pub(crate) struct PinnedBuf {
    pub(crate) m: HostMapped,
}

impl PinnedBuf {
    pub(crate) fn new(bytes: usize) -> Result<Self, String> {
        Ok(PinnedBuf { m: HostMapped::alloc(bytes.max(64)).map_err(|e| format!("HostMapped alloc {bytes}B: cuda error {}", e.0))? })
    }
    pub(crate) fn host_ptr<T>(&self) -> *const T {
        self.m.host_ptr() as *const T
    }
    pub(crate) fn host_mut<T>(&self) -> *mut T {
        self.m.host_ptr() as *mut T
    }
    pub(crate) fn dev_ptr<T>(&self) -> *const T {
        self.m.device_ptr() as *const T
    }
    pub(crate) fn dev_mut<T>(&self) -> *mut T {
        self.m.device_ptr() as *mut T
    }
}

/// Registers read-only GGUF shard mmap ranges containing routed MoE experts with CUDA
/// (`cudaHostRegisterReadOnly | cudaHostRegisterPortable`) so `cudaMemcpyAsync` performs
/// direct PCIe DMA from host RAM without CPU `memcpy` staging.
struct PinnedMmapGuard {
    /// Kept alive so the underlying GGUF mmaps cannot be unmapped before `cudaHostUnregister`.
    _model: Arc<Model>,
    n_gpus: usize,
    /// Registered `(base_addr, byte_len)` page-aligned ranges.
    regions: Vec<(usize, usize)>,
    /// True iff every non-empty expert shard registered cleanly with zero failures.
    all_pinned: bool,
}

impl PinnedMmapGuard {
    fn register_experts(model: Arc<Model>, n_gpus: usize) -> Self {
        if std::env::var("PYM_DISABLE_HOST_REGISTER").ok().as_deref() == Some("1") {
            return PinnedMmapGuard { _model: model, n_gpus, regions: Vec::new(), all_pinned: false };
        }
        let t0 = std::time::Instant::now();
        let n_files = model.set.files.len();
        let mut min_off = vec![usize::MAX; n_files];
        let mut max_end = vec![0usize; n_files];
        for lw in &model.layers {
            for &r in &lw.experts.refs {
                let f = &model.set.files[r.file];
                let ti = &f.header.tensors[r.index];
                let start = (f.header.data_offset + ti.offset) as usize;
                let end = start.saturating_add(ti.n_bytes() as usize);
                if end > start {
                    min_off[r.file] = min_off[r.file].min(start);
                    max_end[r.file] = max_end[r.file].max(end);
                }
            }
        }
        let mut regions = Vec::new();
        let mut total_bytes = 0usize;
        let mut expert_shards = 0usize;
        let mut registered_shards = 0usize;
        let mut failed_shards = 0usize;
        for fi in 0..n_files {
            if min_off[fi] >= max_end[fi] {
                continue;
            }
            expert_shards += 1;
            let (base_ptr, mmap_len) = model.set.files[fi].mmap_region();
            let reg_start = min_off[fi] & !4095usize;
            let reg_end = ((max_end[fi] + 4095usize) & !4095usize).min(mmap_len);
            let reg_len = reg_end.saturating_sub(reg_start);
            if reg_len == 0 {
                failed_shards += 1;
                continue;
            }
            let ptr = unsafe { base_ptr.add(reg_start) };
            let rc = unsafe {
                cudaHostRegister(
                    ptr as *mut c_void,
                    reg_len,
                    CUDA_HOST_REGISTER_PORTABLE | CUDA_HOST_REGISTER_READ_ONLY,
                )
            };
            if rc == 0 {
                regions.push((ptr as usize, reg_len));
                total_bytes = total_bytes.saturating_add(reg_len);
                registered_shards += 1;
            } else {
                failed_shards += 1;
                eprintln!(
                    "[pym-pin] shard {} ({}) cudaHostRegister({:.2} GiB) failed with CUDA error {rc}; falling back to staged H2D",
                    fi,
                    model.set.files[fi].path.display(),
                    reg_len as f64 / (1024.0 * 1024.0 * 1024.0),
                );
            }
        }
        let all_pinned = expert_shards > 0 && failed_shards == 0 && registered_shards == expert_shards;
        eprintln!(
            "[pym-pin] cudaHostRegisterReadOnly|Portable pinned {}/{} expert shards ({:.2} GiB) in {:.2}s (all_pinned={})",
            registered_shards,
            expert_shards,
            total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            t0.elapsed().as_secs_f64(),
            all_pinned,
        );
        PinnedMmapGuard { _model: model, n_gpus, regions, all_pinned }
    }

    #[inline]
    fn is_pinned(&self, ptr: *const u8, len: usize) -> bool {
        let start = ptr as usize;
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        self.regions
            .iter()
            .any(|&(base, rlen)| start >= base && end <= base.saturating_add(rlen))
    }
}

impl Drop for PinnedMmapGuard {
    fn drop(&mut self) {
        if !self.regions.is_empty() {
            for g in 0..self.n_gpus {
                unsafe {
                    let _ = cudaSetDevice(g as i32);
                    let _ = cudaDeviceSynchronize();
                }
            }
            for &(base, _) in &self.regions {
                unsafe {
                    let _ = cudaHostUnregister(base as *mut c_void);
                }
            }
        }
    }
}

// ------------------------------------------------------------------ GPU Matrix wrapper

pub(crate) struct GpuMat {
    pub(crate) buf: DevBuf,
    pub(crate) fmt: c_int,
    pub(crate) is_float: bool,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_bytes: usize,
}

impl GpuMat {
    fn upload(dev: i32, m: &crate::mat::Mat, scale_f32: Option<f32>) -> Result<Self, String> {
        let rows = m.rows;
        let cols = m.cols;
        if let Some(sc) = scale_f32 {
            // bake scalar into F32 copy (e.g., indexer.proj weight scale)
            let mut f = m.to_f32();
            for v in &mut f {
                *v *= sc;
            }
            let buf = DevBuf::from_f32(dev, &f)?;
            return Ok(GpuMat { buf, fmt: QType::F32 as c_int, is_float: true, rows, cols, row_bytes: cols * 4 });
        }
        let ty_id = m.ty.to_u32() as i32;
        let qt = QType::from_ggml(ty_id).ok_or_else(|| format!("{}: unsupported GPU quant type {}", m.name, m.ty))?;
        match qt {
            QType::F32 | QType::F16 | QType::Bf16 => {
                // pym_mvf needs K % 4 == 0; if not, pad or convert
                let buf = DevBuf::from_bytes(dev, m.bytes())?;
                Ok(GpuMat { buf, fmt: qt as c_int, is_float: true, rows, cols, row_bytes: qt.row_bytes(cols) })
            }
            QType::Q8_0 => {
                // Repack natural Q8_0 -> Q8_0_SOA for 464 GB/s on A10 sm_86!
                let soa = repack_q8_0_soa(m.bytes(), rows, cols);
                let buf = DevBuf::from_bytes(dev, &soa)?;
                Ok(GpuMat { buf, fmt: QType::Q8_0Soa as c_int, is_float: false, rows, cols, row_bytes: QType::Q8_0Soa.row_bytes(cols) })
            }
            other => {
                let buf = DevBuf::from_bytes(dev, m.bytes())?;
                Ok(GpuMat { buf, fmt: other as c_int, is_float: false, rows, cols, row_bytes: other.row_bytes(cols) })
            }
        }
    }

    /// Upload a grouped matrix (e.g. `wo_a` with `groups = o_groups`, `rows = groups * o_lora`).
    /// For `Q8_0`, each group of `rows / groups` rows is repacked independently to `Q8_0_SOA` so
    /// `pym_mv` with `wstride = (rows / groups) * row_bytes` finds each group's scale table at the right offset.
    fn upload_grouped(dev: i32, m: &crate::mat::Mat, groups: usize) -> Result<Self, String> {
        if groups <= 1 || m.rows % groups != 0 {
            return Self::upload(dev, m, None);
        }
        let ty_id = m.ty.to_u32() as i32;
        let qt = QType::from_ggml(ty_id).ok_or_else(|| format!("{}: unsupported GPU quant type {}", m.name, m.ty))?;
        if qt == QType::Q8_0 {
            let rows_per_g = m.rows / groups;
            let cols = m.cols;
            let nat_rb = qt.row_bytes(cols);
            let soa_rb = QType::Q8_0Soa.row_bytes(cols);
            let raw = m.bytes();
            let mut packed = Vec::with_capacity(groups * rows_per_g * soa_rb);
            for g in 0..groups {
                let slice = &raw[g * rows_per_g * nat_rb..(g + 1) * rows_per_g * nat_rb];
                packed.extend_from_slice(&repack_q8_0_soa(slice, rows_per_g, cols));
            }
            let buf = DevBuf::from_bytes(dev, &packed)?;
            Ok(GpuMat { buf, fmt: QType::Q8_0Soa as c_int, is_float: false, rows: m.rows, cols, row_bytes: soa_rb })
        } else {
            Self::upload(dev, m, None)
        }
    }

    /// Launch matrix-vector/matrix-matrix product: y = W * x.
    /// If `self.is_float`, uses `pym_mvf` on `x_f32`; otherwise uses `pym_mv` on `(xq, xd)`.
    pub(crate) fn mul(&self, x_f32: *const f32, xq: *const i8, xd: *const f32, y: *mut f32, nt: usize, stream: *mut c_void) -> Result<(), String> {
        if !x_f32.is_null() && nt >= 16 && cublas_enabled() {
            let rc = unsafe {
                ffi::pym_gemm_f16(
                    self.fmt,
                    self.buf.as_ptr(),
                    x_f32,
                    y,
                    self.rows as c_int,
                    self.cols as c_int,
                    nt as c_int,
                    stream,
                )
            };
            if rc == 0 {
                return Ok(());
            }
        }
        if self.is_float {
            // pym_mvf supports nt 1..6; slice in chunks of 6 if nt > 6
            let mut t0 = 0;
            while t0 < nt {
                let n = (nt - t0).min(6);
                check(unsafe {
                    ffi::pym_mvf(
                        self.fmt,
                        self.buf.as_ptr(),
                        0,
                        std::ptr::null(),
                        x_f32.add(t0 * self.cols),
                        0,
                        1 << 30,
                        y.add(t0 * self.rows),
                        0,
                        self.rows as c_int,
                        self.cols as c_int,
                        n as c_int,
                        1,
                        stream,
                    )
                })
                .map_err(|e| format!("pym_mvf fmt={} rows={} cols={}: cuda {}", self.fmt, self.rows, self.cols, e.0))?;
                t0 += n;
            }
        } else {
            let mut p = PymMv::default();
            p.wbase = self.buf.as_ptr();
            p.xq = xq;
            p.xd = xd;
            p.y = y;
            p.rows = self.rows as c_int;
            p.k = self.cols as c_int;
            p.nt = nt as c_int;
            check(unsafe { ffi::pym_mv(self.fmt, EPI_NONE, &p, 1, stream) })
                .map_err(|e| format!("pym_mv fmt={} rows={} cols={}: cuda {}", self.fmt, self.rows, self.cols, e.0))?;
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ GPU Layer Weights

pub(crate) struct GpuHc {
    pub(crate) fnm: DevBuf,   // [24][hc*D] f32/f16/bf16
    pub(crate) fnm_wt: c_int, // 0=F32, 1=F16, 2=BF16
    pub(crate) base: DevBuf,  // [24] f32
    pub(crate) scale: DevBuf, // [3] f32
}

impl GpuHc {
    fn upload(dev: i32, hc: &Hc) -> Result<Self, String> {
        let (fnm, fnm_wt) = match QType::from_ggml(hc.fnm.ty.to_u32() as i32) {
            Some(QType::F16) => {
                let raw = hc.fnm.bytes();
                assert_eq!(raw.len(), hc.fnm.rows * hc.fnm.cols * 2);
                (DevBuf::from_bytes(dev, raw)?, 1)
            }
            Some(QType::Bf16) => {
                let raw = hc.fnm.bytes();
                assert_eq!(raw.len(), hc.fnm.rows * hc.fnm.cols * 2);
                (DevBuf::from_bytes(dev, raw)?, 2)
            }
            _ => (DevBuf::from_f32(dev, &hc.fnm.to_f32())?, 0),
        };
        Ok(GpuHc {
            fnm,
            fnm_wt,
            base: DevBuf::from_f32(dev, &hc.base)?,
            scale: DevBuf::from_f32(dev, &hc.scale)?,
        })
    }
}

struct GpuCompW {
    wkv: GpuMat,
    wgate: Option<GpuMat>,
    norm: DevBuf,
}

struct GpuIdxW {
    wq_b: GpuMat,
    proj: GpuMat, // already scaled by (di^-0.5 * nhi^-0.5)
    wk: Option<GpuMat>,
    k_norm: Option<DevBuf>,
}

struct GpuEngramW {
    kv: GpuMat,
    gate: DevBuf, // [hc*D] f32 (qw*kw product)
}

struct GpuLayerW {
    dev: i32,
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    wq_a: GpuMat,
    q_norm: DevBuf,
    wq_b: GpuMat,
    wkv: GpuMat,
    kv_norm: DevBuf,
    wo_a: GpuMat,
    wo_b: GpuMat,
    sinks: DevBuf,
    comp: Option<GpuCompW>,
    idx: Option<GpuIdxW>,
    hc_attn: GpuHc,
    hc_ffn: GpuHc,
    gate: GpuMat,
    gate_bias: DevBuf,
    shared_gate: GpuMat,
    #[allow(dead_code)]
    shared_up: GpuMat,
    shared_down: GpuMat,
    shared_gu_ptrs: DevBuf,
    shared_limit: f32,
    exp_limit: f32,
    exp_fmt: [c_int; 3],
    engram: Option<GpuEngramW>,
}

// ------------------------------------------------------------------ Per-GPU VRAM Expert Cache (LFU)

struct LayerExpertCache {
    dev: i32,
    layer: usize,
    n_experts: usize,
    n_slots: usize,
    parity: Option<usize>,
    bytes_g: usize,
    bytes_u: usize,
    bytes_d: usize,
    /// Contiguous VRAM slabs for [n_slots] gate, up, down matrices
    slab_g: Option<DevBuf>,
    slab_u: Option<DevBuf>,
    slab_d: Option<DevBuf>,
    /// Device pointer tables [n_experts] (VRAM ptr if resident, null if miss)
    d_tg: DevBuf,
    d_tu: DevBuf,
    d_td: DevBuf,
    /// Host mirror of device pointers
    h_tg: Vec<*const u8>,
    h_tu: Vec<*const u8>,
    h_td: Vec<*const u8>,
    /// slot_expert[slot] = which expert currently occupies `slot` (usize::MAX if empty)
    slot_expert: Vec<usize>,
    /// expert_slot[e] = Some(slot) if resident
    expert_slot: Vec<Option<usize>>,
    /// Access frequencies for RHAC replacement
    freq: Vec<u64>,
    /// Routing-History-Aware Cache (RHAC) decaying activity EMA & last-touched step
    ema: Vec<f32>,
    last_step: Vec<u64>,
    step: u64,
    untouched_slots: usize,
    hits: u64,
    misses: u64,
}

unsafe impl Send for LayerExpertCache {}

impl LayerExpertCache {
    fn new(dev: i32, model: &Model, layer: usize, n_slots: usize) -> Result<Self, String> {
        Self::new_parity(dev, model, layer, n_slots, None)
    }

    fn new_parity(dev: i32, model: &Model, layer: usize, n_slots: usize, parity: Option<usize>) -> Result<Self, String> {
        let ne = model.cfg.moe.n_experts as usize;
        let lw = &model.layers[layer];
        let b0 = model.set.expert_data(lw.experts.refs[0], 0).map_err(|e| e.to_string())?.len();
        let b1 = model.set.expert_data(lw.experts.refs[1], 0).map_err(|e| e.to_string())?.len();
        let b2 = model.set.expert_data(lw.experts.refs[2], 0).map_err(|e| e.to_string())?.len();
        let align = |n: usize| n.div_ceil(256) * 256;
        let (bytes_g, bytes_u, bytes_d) = (align(b0), align(b1), align(b2));
        let max_owned = match parity {
            Some(p) => (ne.saturating_sub(p) + 1) / 2,
            None => ne,
        };
        let slots = n_slots.min(max_owned);
        let (slab_g, slab_u, slab_d) = if slots > 0 {
            (
                Some(DevBuf::alloc(dev, slots * bytes_g)?),
                Some(DevBuf::alloc(dev, slots * bytes_u)?),
                Some(DevBuf::alloc(dev, slots * bytes_d)?),
            )
        } else {
            (None, None, None)
        };
        let mut h_tg = vec![std::ptr::null(); ne];
        let mut h_tu = vec![std::ptr::null(); ne];
        let mut h_td = vec![std::ptr::null(); ne];
        let mut slot_expert = vec![usize::MAX; slots];
        let mut expert_slot = vec![None; ne];

        // Pre-populate slots 0..slots with owned experts
        set_dev(dev)?;
        for s in 0..slots {
            let e = match parity {
                Some(p) => p + 2 * s,
                None => s,
            };
            let dg = unsafe { slab_g.as_ref().unwrap().ptr.add(s * bytes_g) };
            let du = unsafe { slab_u.as_ref().unwrap().ptr.add(s * bytes_u) };
            let dd = unsafe { slab_d.as_ref().unwrap().ptr.add(s * bytes_d) };
            let bg = model.set.expert_data(lw.experts.refs[0], e as u64).map_err(|e| e.to_string())?;
            let bu = model.set.expert_data(lw.experts.refs[1], e as u64).map_err(|e| e.to_string())?;
            let bd = model.set.expert_data(lw.experts.refs[2], e as u64).map_err(|e| e.to_string())?;
            cu(unsafe { cudaMemcpy(dg as *mut c_void, bg.as_ptr() as *const c_void, bg.len(), CUDA_MEMCPY_H2D) }, "init expert g")?;
            cu(unsafe { cudaMemcpy(du as *mut c_void, bu.as_ptr() as *const c_void, bu.len(), CUDA_MEMCPY_H2D) }, "init expert u")?;
            cu(unsafe { cudaMemcpy(dd as *mut c_void, bd.as_ptr() as *const c_void, bd.len(), CUDA_MEMCPY_H2D) }, "init expert d")?;
            h_tg[e] = dg;
            h_tu[e] = du;
            h_td[e] = dd;
            slot_expert[s] = e;
            expert_slot[e] = Some(s);
        }

        let ptr_bytes = ne * std::mem::size_of::<*const u8>();
        let d_tg = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(h_tg.as_ptr() as *const u8, ptr_bytes) })?;
        let d_tu = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(h_tu.as_ptr() as *const u8, ptr_bytes) })?;
        let d_td = DevBuf::from_bytes(dev, unsafe { std::slice::from_raw_parts(h_td.as_ptr() as *const u8, ptr_bytes) })?;

        Ok(LayerExpertCache {
            dev,
            layer,
            n_experts: ne,
            n_slots: slots,
            parity,
            bytes_g,
            bytes_u,
            bytes_d,
            slab_g,
            slab_u,
            slab_d,
            d_tg,
            d_tu,
            d_td,
            h_tg,
            h_tu,
            h_td,
            slot_expert,
            expert_slot,
            freq: vec![0; ne],
            ema: vec![0.0; ne],
            last_step: vec![0; ne],
            step: 0,
            untouched_slots: slots,
            hits: 0,
            misses: 0,
        })
    }

    const RHAC_EMA_DECAY: f32 = 0.97;

    #[inline]
    fn rhac_score(&self, e: usize) -> f32 {
        let f = self.freq[e];
        if f == 0 {
            return f32::NEG_INFINITY;
        }
        let age = self.step.saturating_sub(self.last_step[e]) as f32;
        let eff_ema = self.ema[e] * Self::RHAC_EMA_DECAY.powf(age);
        let freq_term = (f as f32).ln_1p() * 0.40;
        let age_penalty = (age / 128.0).min(1.5);
        eff_ema + freq_term - age_penalty
    }

    /// Promote an already-scored missed expert without incrementing step/freq/ema/hits/misses.
    fn plan_promote_existing(&mut self, cand: usize) -> Option<PromoPlan> {
        if self.n_slots == 0 || cand >= self.n_experts || self.expert_slot[cand].is_some() {
            return None;
        }
        if self.parity.map_or(false, |p| (cand & 1) != p) {
            return None;
        }
        let cand_score = self.rhac_score(cand);
        let mut victim_slot = 0usize;
        let mut victim_score = f32::INFINITY;
        let mut victim_untouched = false;
        for (s, &oe) in self.slot_expert.iter().enumerate() {
            if self.freq[oe] == 0 {
                victim_slot = s;
                victim_untouched = true;
                break;
            }
            let sc = self.rhac_score(oe);
            if sc < victim_score {
                victim_score = sc;
                victim_slot = s;
            }
        }
        let should_promote = if victim_untouched {
            self.freq[cand] >= 1
        } else {
            self.freq[cand] >= 2 && cand_score >= victim_score + 0.35
        };
        if !should_promote {
            return None;
        }
        let old_e = self.slot_expert[victim_slot];
        if self.freq[old_e] == 0 {
            self.untouched_slots = self.untouched_slots.saturating_sub(1);
        }
        self.expert_slot[old_e] = None;
        self.h_tg[old_e] = std::ptr::null();
        self.h_tu[old_e] = std::ptr::null();
        self.h_td[old_e] = std::ptr::null();

        let dg = unsafe { self.slab_g.as_ref().unwrap().ptr.add(victim_slot * self.bytes_g) };
        let du = unsafe { self.slab_u.as_ref().unwrap().ptr.add(victim_slot * self.bytes_u) };
        let dd = unsafe { self.slab_d.as_ref().unwrap().ptr.add(victim_slot * self.bytes_d) };
        self.slot_expert[victim_slot] = cand;
        self.expert_slot[cand] = Some(victim_slot);
        self.h_tg[cand] = dg;
        self.h_tu[cand] = du;
        self.h_td[cand] = dd;

        Some(PromoPlan {
            dev: self.dev,
            layer: self.layer,
            cand,
            dg,
            du,
            dd,
            d_tg: self.d_tg.ptr,
            d_tu: self.d_tu.ptr,
            d_td: self.d_td.ptr,
            h_tg: self.h_tg.clone(),
            h_tu: self.h_tu.clone(),
            h_td: self.h_td.clone(),
        })
    }

    /// Record picks and plan up to `max_promos` RHAC promotions (< 5 us on main thread).
    /// Actual 11.5 MB weight DMA is executed off-thread by `PromoWorker` (zero-copy when pinned).
    fn plan_promotes(&mut self, picked: &[usize], weights: Option<&[f32]>, max_promos: usize) -> Vec<PromoPlan> {
        if picked.is_empty() {
            return Vec::new();
        }
        let max_owned = match self.parity {
            Some(p) => (self.n_experts.saturating_sub(p) + 1) / 2,
            None => self.n_experts,
        };
        self.step += 1;
        if self.n_slots == 0 || self.n_slots >= max_owned {
            for &e in picked {
                if e < self.n_experts && self.parity.map_or(true, |p| (e & 1) == p) {
                    self.freq[e] += 1;
                    if self.n_slots >= max_owned {
                        self.hits += 1;
                    } else {
                        self.misses += 1;
                    }
                }
            }
            return Vec::new();
        }
        // Pass 1: Aggregate unique experts in this chunk (prevents prefill EMA blowup & duplicate miss_cands).
        let mut uniq: Vec<(usize, u32, f32)> = Vec::with_capacity(picked.len().min(64));
        for (idx, &e) in picked.iter().enumerate() {
            if e >= self.n_experts || self.parity.map_or(false, |p| (e & 1) != p) {
                continue;
            }
            let raw_w = weights.and_then(|ws| ws.get(idx).copied()).unwrap_or(0.167);
            let w = if raw_w.is_finite() { raw_w.clamp(0.0, 2.0) } else { 0.0 };
            if self.expert_slot[e].is_some() {
                if self.freq[e] == 0 {
                    self.untouched_slots = self.untouched_slots.saturating_sub(1);
                }
                self.hits += 1;
            } else {
                self.misses += 1;
            }
            self.freq[e] += 1;
            if let Some(entry) = uniq.iter_mut().find(|(ue, _, _)| *ue == e) {
                entry.1 += 1;
                entry.2 += w;
            } else {
                uniq.push((e, 1, w));
            }
        }
        // Pass 2: Apply single log-dampened EMA update per unique expert and collect missed candidates.
        let mut miss_cands: Vec<(usize, f32)> = Vec::new();
        for &(e, cnt, sum_w) in &uniq {
            let dt = self.step.saturating_sub(self.last_step[e]) as f32;
            let avg_w = sum_w / (cnt as f32);
            let inc = 1.0 + ((cnt as f32) - 1.0).max(0.0).ln_1p() + 0.5 * avg_w;
            self.ema[e] = self.ema[e] * Self::RHAC_EMA_DECAY.powf(dt) + inc;
            self.last_step[e] = self.step;
            if max_promos > 0 && self.expert_slot[e].is_none() {
                miss_cands.push((e, self.rhac_score(e)));
            }
        }
        if max_promos == 0 || miss_cands.is_empty() {
            return Vec::new();
        }
        miss_cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let mut plans = Vec::with_capacity(max_promos.min(miss_cands.len()));
        for (cand, _cand_score) in miss_cands {
            if plans.len() >= max_promos {
                break;
            }
            if let Some(plan) = self.plan_promote_existing(cand) {
                plans.push(plan);
            } else {
                break;
            }
        }
        plans
    }
}

struct PromoPlan {
    dev: i32,
    layer: usize,
    cand: usize,
    dg: *mut u8,
    du: *mut u8,
    dd: *mut u8,
    d_tg: *mut u8,
    d_tu: *mut u8,
    d_td: *mut u8,
    h_tg: Vec<*const u8>,
    h_tu: Vec<*const u8>,
    h_td: Vec<*const u8>,
}

struct PromoJob {
    plan: PromoPlan,
    stage_idx: usize,
    promote_stream: *mut c_void,
    ev_moe_done: *mut c_void,
}

unsafe impl Send for PromoJob {}

/// Background thread that stages 11.5 MB expert weights + pointer tables into pinned buffers
/// and enqueues async H2D DMAs on `promote_stream`, taking promotion off the critical decode path.
struct PromoWorker {
    tx: Option<mpsc::Sender<PromoJob>>,
    pending: Arc<(Mutex<usize>, Condvar)>,
    last_err: Arc<Mutex<Option<String>>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PromoWorker {
    fn new(
        model: Arc<Model>,
        pinned_mmap: Option<Arc<PinnedMmapGuard>>,
        n_gpus: usize,
        max_exp_bytes: usize,
        ptr_bytes: usize,
    ) -> Result<Self, String> {
        let total_slots = n_gpus * PROMO_SLOTS_PER_GPU;
        let has_pinned = pinned_mmap.as_ref().map_or(false, |pm| !pm.regions.is_empty());
        let stage_alloc = if has_pinned { 64 } else { max_exp_bytes };
        let mut h_stage = Vec::with_capacity(total_slots);
        let mut h_ptrs = Vec::with_capacity(total_slots);
        for _ in 0..total_slots {
            h_stage.push(PinnedBuf::new(stage_alloc)?);
            h_ptrs.push(PinnedBuf::new((3 * ptr_bytes).max(64))?);
        }
        let (tx, rx) = mpsc::channel::<PromoJob>();
        let pending = Arc::new((Mutex::new(0usize), Condvar::new()));
        let last_err = Arc::new(Mutex::new(None::<String>));
        let p_bg = pending.clone();
        let e_bg = last_err.clone();
        let handle = std::thread::Builder::new()
            .name("pym-promo".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let res = (|| -> Result<(), String> {
                        let pl = &job.plan;
                        let lw = &model.layers[pl.layer];
                        let bg = model.set.expert_data(lw.experts.refs[0], pl.cand as u64).map_err(|e| e.to_string())?;
                        let bu = model.set.expert_data(lw.experts.refs[1], pl.cand as u64).map_err(|e| e.to_string())?;
                        let bd = model.set.expert_data(lw.experts.refs[2], pl.cand as u64).map_err(|e| e.to_string())?;
                        set_dev(pl.dev)?;
                        cu(unsafe { cudaStreamWaitEvent(job.promote_stream, job.ev_moe_done, 0) }, "promo wait ev")?;
                        let direct_pinned = pinned_mmap.as_ref().map_or(false, |pm| {
                            pm.is_pinned(bg.as_ptr(), bg.len())
                                && pm.is_pinned(bu.as_ptr(), bu.len())
                                && pm.is_pinned(bd.as_ptr(), bd.len())
                        });
                        let stage = &mut h_stage[job.stage_idx];
                        let total_b = bg.len() + bu.len() + bd.len();
                        if direct_pinned {
                            cu(unsafe { cudaMemcpyAsync(pl.dg as *mut c_void, bg.as_ptr() as *const c_void, bg.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote g direct")?;
                            cu(unsafe { cudaMemcpyAsync(pl.du as *mut c_void, bu.as_ptr() as *const c_void, bu.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote u direct")?;
                            cu(unsafe { cudaMemcpyAsync(pl.dd as *mut c_void, bd.as_ptr() as *const c_void, bd.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote d direct")?;
                        } else if stage.m.bytes >= total_b {
                            unsafe {
                                let p = stage.host_mut::<u8>();
                                std::ptr::copy_nonoverlapping(bg.as_ptr(), p, bg.len());
                                std::ptr::copy_nonoverlapping(bu.as_ptr(), p.add(bg.len()), bu.len());
                                std::ptr::copy_nonoverlapping(bd.as_ptr(), p.add(bg.len() + bu.len()), bd.len());
                                cu(cudaMemcpyAsync(pl.dg as *mut c_void, p as *const c_void, bg.len(), CUDA_MEMCPY_H2D, job.promote_stream), "promote g")?;
                                cu(cudaMemcpyAsync(pl.du as *mut c_void, p.add(bg.len()) as *const c_void, bu.len(), CUDA_MEMCPY_H2D, job.promote_stream), "promote u")?;
                                cu(cudaMemcpyAsync(pl.dd as *mut c_void, p.add(bg.len() + bu.len()) as *const c_void, bd.len(), CUDA_MEMCPY_H2D, job.promote_stream), "promote d")?;
                            }
                        } else {
                            cu(unsafe { cudaMemcpyAsync(pl.dg as *mut c_void, bg.as_ptr() as *const c_void, bg.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote g")?;
                            cu(unsafe { cudaMemcpyAsync(pl.du as *mut c_void, bu.as_ptr() as *const c_void, bu.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote u")?;
                            cu(unsafe { cudaMemcpyAsync(pl.dd as *mut c_void, bd.as_ptr() as *const c_void, bd.len(), CUDA_MEMCPY_H2D, job.promote_stream) }, "promote d")?;
                        }
                        let pb = &mut h_ptrs[job.stage_idx];
                        let nbytes = pl.h_tg.len() * std::mem::size_of::<*const u8>();
                        unsafe {
                            let pp = pb.host_mut::<u8>();
                            std::ptr::copy_nonoverlapping(pl.h_tg.as_ptr() as *const u8, pp, nbytes);
                            std::ptr::copy_nonoverlapping(pl.h_tu.as_ptr() as *const u8, pp.add(nbytes), nbytes);
                            std::ptr::copy_nonoverlapping(pl.h_td.as_ptr() as *const u8, pp.add(2 * nbytes), nbytes);
                            cu(cudaMemcpyAsync(pl.d_tg as *mut c_void, pp as *const c_void, nbytes, CUDA_MEMCPY_H2D, job.promote_stream), "upd tg")?;
                            cu(cudaMemcpyAsync(pl.d_tu as *mut c_void, pp.add(nbytes) as *const c_void, nbytes, CUDA_MEMCPY_H2D, job.promote_stream), "upd tu")?;
                            cu(cudaMemcpyAsync(pl.d_td as *mut c_void, pp.add(2 * nbytes) as *const c_void, nbytes, CUDA_MEMCPY_H2D, job.promote_stream), "upd td")?;
                        }
                        Ok(())
                    })();
                    if let Err(err) = res {
                        let mut g = e_bg.lock().unwrap();
                        if g.is_none() {
                            *g = Some(err);
                        }
                    }
                    let (lk, cv) = &*p_bg;
                    let mut cnt = lk.lock().unwrap();
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        cv.notify_all();
                    }
                }
            })
            .map_err(|e| format!("spawn pym-promo: {e}"))?;
        Ok(PromoWorker { tx: Some(tx), pending, last_err, handle: Some(handle) })
    }

    fn submit(&self, job: PromoJob) {
        let (lk, _) = &*self.pending;
        *lk.lock().unwrap() += 1;
        if let Some(tx) = &self.tx {
            let _ = tx.send(job);
        }
    }

    fn drain(&self) -> Result<(), String> {
        let (lk, cv) = &*self.pending;
        let mut cnt = lk.lock().unwrap();
        while *cnt > 0 {
            cnt = cv.wait(cnt).unwrap();
        }
        if let Some(err) = self.last_err.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }
}

impl Drop for PromoWorker {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ------------------------------------------------------------------ Zero-copy GGUF ExpertSource for pym-cpu

struct DirectGgufExpertSource {
    model: Arc<Model>,
    fmts: Vec<[Format; 3]>,
}

impl ExpertSource for DirectGgufExpertSource {
    fn n_layers(&self) -> usize {
        self.model.n_layers()
    }
    fn n_experts(&self) -> usize {
        self.model.cfg.moe.n_experts as usize
    }
    fn hidden(&self) -> usize {
        self.model.dim()
    }
    fn inter(&self) -> usize {
        self.model.cfg.moe.ffn_dim as usize
    }
    fn format(&self, layer: usize, mat: CpuMat) -> Format {
        self.fmts[layer][mat as usize]
    }
    fn tensor(&self, layer: usize, expert: usize, mat: CpuMat) -> &[u8] {
        let lw = &self.model.layers[layer];
        self.model.set.expert_data(lw.experts.refs[mat as usize], expert as u64).expect("expert_data")
    }
}

// ------------------------------------------------------------------ Per-GPU Scratch & Device Context

struct GpuScratch {
    #[allow(dead_code)]
    dev: i32,
    stream: Stream,
    copy_stream: Stream,
    aux_stream: Stream,
    promote_stream: Stream,
    ev_xn: CudaEvent,
    ev_route: CudaEvent,
    ev_shared_done: CudaEvent,
    ev_mirror_kv_ready: CudaEvent,
    ev_kv_done: CudaEvent,
    ev_eng_ready: Vec<CudaEvent>,
    ev_promo: Vec<CudaEvent>,
    inv_freq_swa: DevBuf,
    inv_freq_comp: DevBuf,
    ones_hcd: DevBuf,
    // Activations (sized for max_t tokens)
    max_t: usize,
    exp_t: usize,
    part_acc_slots: usize,
    /// Single VRAM arena backing strictly disjoint Engram (eng_kv), Attention (part_acc + q_fp16), and MoE (cold_x..cold_acc) phases.
    _stage_arena: DevBuf,
    h_a: DevBuf,       // [max_t][hc][D] f32
    h_b: DevBuf,       // [max_t][hc][D] f32
    pre_a: DevBuf,     // [max_t][hc] f32
    pre_b: DevBuf,     // [max_t][hc] f32
    mixes: DevBuf,     // [max_t][24] f32
    post: DevBuf,      // [max_t][hc] f32
    comb: DevBuf,      // [max_t][hc*hc] f32
    xn: DevBuf,        // [max_t][D] f32
    xq: DevBuf,        // [max_t][D] i8
    xd: DevBuf,        // [max_t][D/32] f32
    // Attention scratch
    pos: DevBuf,       // [max_t] i32
    ncomp: DevBuf,     // [max_t] i32
    qr_raw: DevBuf,    // [max_t][q_lora] f32
    qr: DevBuf,        // [max_t][q_lora] f32
    qr_q: DevBuf,      // [max_t][q_lora] i8
    qr_d: DevBuf,      // [max_t][q_lora/32] f32
    q_raw: DevBuf,     // [max_t][nh*512] f32
    q_fp16: DevSlice,  // [max_t][nh*512] f16 (aliased in _stage_arena Phase B)
    kv_raw: DevBuf,    // [max_t][512] f32
    comp_kv: DevBuf,   // [max_t][512] f32
    comp_sc: DevBuf,   // [max_t][512] f32
    lat_pre: DevBuf,   // [max_t][512] f32
    idx_k_raw: DevBuf, // [max_t][idim] f32
    idx_q_raw: DevBuf, // [max_t][nhi*idim] f32
    idx_q_fp16: DevBuf,// [max_t][nhi*idim] f16
    idx_w: DevBuf,     // [max_t][nhi] f32
    idx_scores: DevBuf,// [max_t][max_comp] f32
    idx_bmax: DevBuf,  // [max_t][max_comp/8] f32
    cand_blk: DevBuf,  // [max_t][ctb] i32
    cand_bval: DevBuf, // [max_t][ctb] f32
    cidx: DevBuf,      // [max_t][idx_topk] i32
    part_acc: DevSlice,// [part_acc_slots][nh][512] f32 (aliased in _stage_arena Phase B)
    part_ml: DevBuf,   // [max_t][nh][16][2] f32
    attn_q8: DevBuf,   // [max_t][nh*512] i8
    attn_d8: DevBuf,   // [max_t][nh*16] f32
    oa_raw: DevBuf,      // [max_t][og_sc*o_lora] f32
    oa_q: DevBuf,        // [max_t][og_sc*o_lora] i8
    oa_d: DevBuf,        // [max_t][og_sc*o_lora/32] f32
    sub_out: DevBuf,     // [max_t][D] f32
    sub_partial: DevBuf, // [max_t][D] f32 (TP=2 local pre-reduce buffer)
    // MoE scratch
    router_logits: DevBuf, // [max_t][E] f32
    d_eidx: DevBuf,        // [max_t*k] i32 (GPU1-local route_topk output in TP=2)
    d_ew: DevBuf,          // [max_t*k] f32
    d_miss: DevBuf,        // [max_t] u32
    og: DevBuf,            // [max_t*k] ptr
    ou: DevBuf,            // [max_t*k] ptr
    od: DevBuf,            // [max_t*k] ptr
    ug: DevBuf,            // [max_t*k] ptr
    uu: DevBuf,            // [max_t*k] ptr
    ud: DevBuf,            // [max_t*k] ptr
    u_off: DevBuf,         // [max_t*k] i32
    u_cnt: DevBuf,         // [max_t*k] i32
    u_toks: DevBuf,        // [max_t*k] i32
    hit_pos: DevBuf,       // [max_t*k] i32
    d_nhits: DevBuf,       // [1] i32
    exp_mid: DevBuf,       // [max_t*k][inter] f32
    exp_mq: DevBuf,        // [max_t*k][inter] i8
    exp_md: DevBuf,        // [max_t*k][inter/32] f32
    exp_ys: DevBuf,        // [max_t*k][D] f32
    sh_mid: DevBuf,        // [max_t][sh_sc] f32
    sh_up: DevBuf,         // [max_t][sh_sc] f32 (for cuBLAS prefill shared expert)
    sh_mq: DevBuf,         // [max_t][sh_sc] i8
    sh_md: DevBuf,         // [max_t][sh_sc/32] f32
    sh_out: DevBuf,        // [max_t][D] f32
    // Engram scratch
    eng_in: Vec<DevBuf>,   // per Engram layer: [max_t][eng_in_cols] f32
    eng_q: DevBuf,         // [max_t][eng_in_cols] i8
    eng_d: DevBuf,         // [max_t][eng_in_cols/32] f32
    eng_kv: DevSlice,      // [max_t][(hc+1)*D] f32 (aliased in _stage_arena Phase A)
    // Breakthrough #3 + Run 48: 4-slot ring cold-expert streaming scratch for Roofline-Split Hybrid Prefill & Verify Steal
    cold_w: [DevBuf; 4],
    cold_x: DevSlice,      // (aliased in _stage_arena Phase C)
    cold_g: DevSlice,
    cold_u: DevSlice,
    cold_gu: DevSlice,     // contiguous [2 * max_t * inter] alias over cold_g + cold_u
    cold_mid: DevSlice,    // [max_t * inter] f32 SwiGLU output for fused stacked W_g+W_u GEMM
    cold_y: DevSlice,
    cold_acc: DevSlice,
    cold_xq: DevBuf,       // [16][D] i8 non-clobbering quantized x scratch for verify-steal m > 1
    cold_xd: DevBuf,       // [16][D/32] f32
    cold_meta: [DevBuf; 4],
    heavy_toks: DevBuf,    // [max_t * k] i32 flat heavy-expert token indices (1 H2D/layer/GPU)
    heavy_ew: DevBuf,      // [max_t * k] f32 flat heavy-expert routing weights (1 H2D/layer/GPU)
    ev_cold_h2d: [CudaEvent; 4],
    ev_cold_d_h2d: [CudaEvent; 4],
    ev_cold_comp: [CudaEvent; 4],
    ev_hit_h2d: CudaEvent,
    ev_heavy_meta_h2d: CudaEvent,
    ev_heavy_meta_done: CudaEvent,
    ev_prof: [CudaEvent; 6],
    // Logits scratch (last GPU in Design B, or both GPUs [V/2] in TP=2)
    logits: Option<DevBuf>,
}

const ROOFLINE_MIN_T: usize = 32;
const VERIFY_STEAL_MAX_T: usize = 15;
const COLD_STAGER_THREADS: usize = 12;

/// Persistent 12-thread pool for pipelined cold-expert DRAM -> pinned host staging (6 buffers split in 2 halves x 64-byte aligned in parallel).
#[derive(Clone, Copy, Default)]
struct ColdCopyTask {
    src: usize,
    dst: usize,
    len: usize,
}

struct ColdStagerShared {
    tasks: [UnsafeCell<ColdCopyTask>; COLD_STAGER_THREADS],
    gen: AtomicU64,
    done: AtomicUsize,
    sleepers: AtomicUsize,
    shutdown: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}
unsafe impl Sync for ColdStagerShared {}

struct ColdStagerPool {
    shared: Arc<ColdStagerShared>,
    cur_gen: u64,
    pending: bool,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl ColdStagerPool {
    fn new() -> Self {
        let shared = Arc::new(ColdStagerShared {
            tasks: std::array::from_fn(|_| UnsafeCell::new(ColdCopyTask::default())),
            gen: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            sleepers: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(COLD_STAGER_THREADS);
        for tid in 0..COLD_STAGER_THREADS {
            let sh = shared.clone();
            handles.push(std::thread::spawn(move || {
                let mut local_gen = 0u64;
                loop {
                    let mut spins = 0u32;
                    loop {
                        let g = sh.gen.load(Ordering::Acquire);
                        if g > local_gen {
                            local_gen = g;
                            break;
                        }
                        if sh.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 20_000 {
                            std::hint::spin_loop();
                        } else {
                            let mut guard = sh.mu.lock().unwrap();
                            sh.sleepers.fetch_add(1, Ordering::SeqCst);
                            while sh.gen.load(Ordering::SeqCst) == local_gen && !sh.shutdown.load(Ordering::Acquire) {
                                guard = sh.cv.wait(guard).unwrap();
                            }
                            sh.sleepers.fetch_sub(1, Ordering::Relaxed);
                            if sh.shutdown.load(Ordering::Acquire) && sh.gen.load(Ordering::SeqCst) == local_gen {
                                return;
                            }
                            local_gen = sh.gen.load(Ordering::Acquire);
                            break;
                        }
                    }
                    let task = unsafe { *sh.tasks[tid].get() };
                    if task.len > 0 {
                        unsafe {
                            std::ptr::copy_nonoverlapping(task.src as *const u8, task.dst as *mut u8, task.len);
                        }
                    }
                    sh.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, cur_gen: 0, pending: false, handles }
    }

    fn submit(&mut self, tasks: [ColdCopyTask; COLD_STAGER_THREADS]) {
        debug_assert!(!self.pending);
        for i in 0..COLD_STAGER_THREADS {
            unsafe { *self.shared.tasks[i].get() = tasks[i] };
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.cur_gen += 1;
        self.shared.gen.store(self.cur_gen, Ordering::SeqCst);
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        self.pending = true;
    }

    fn wait(&mut self) {
        if !self.pending {
            return;
        }
        while self.shared.done.load(Ordering::Acquire) < COLD_STAGER_THREADS {
            std::hint::spin_loop();
        }
        self.pending = false;
    }
}

impl Drop for ColdStagerPool {
    fn drop(&mut self) {
        self.wait();
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

const CS_HEAD_RANK: usize = 64;
const CS_HEAD_MAX_OUT: usize = 16384;

struct GpuCsHead {
    index: CsHeadIndex,
    d_c_mat: DevBuf,
    d_r_norm: DevBuf,
    d_x_proj: DevBuf,
    d_ub_buf: DevBuf,
    d_max_lb_int: DevBuf,
    d_out_idx: DevBuf,
    d_out_vals: DevBuf,
    d_out_count: DevBuf,
    h_x_proj: PinnedBuf,
    h_out_idx: PinnedBuf,
    h_out_vals: PinnedBuf,
    h_out_count: PinnedBuf,
}

impl GpuCsHead {
    fn build(dev: i32, mat: &crate::mat::Mat, row0: usize, v_rows: usize) -> Result<Self, String> {
        let index = CsHeadIndex::build_from_mat(mat, row0, v_rows, CS_HEAD_RANK);
        let d_c_mat = DevBuf::from_f32(dev, &index.c_mat)?;
        let d_r_norm = DevBuf::from_f32(dev, &index.r_norm)?;
        let d_x_proj = DevBuf::alloc(dev, index.rank * 4)?;
        let d_ub_buf = DevBuf::alloc(dev, v_rows * 4)?;
        let d_max_lb_int = DevBuf::alloc(dev, 64)?;
        let d_out_idx = DevBuf::alloc(dev, CS_HEAD_MAX_OUT * 4)?;
        let d_out_vals = DevBuf::alloc(dev, CS_HEAD_MAX_OUT * 4)?;
        let d_out_count = DevBuf::alloc(dev, 64)?;
        let h_x_proj = PinnedBuf::new(index.rank * 4)?;
        let h_out_idx = PinnedBuf::new(CS_HEAD_MAX_OUT * 4)?;
        let h_out_vals = PinnedBuf::new(CS_HEAD_MAX_OUT * 4)?;
        let h_out_count = PinnedBuf::new(64)?;
        Ok(GpuCsHead {
            index,
            d_c_mat,
            d_r_norm,
            d_x_proj,
            d_ub_buf,
            d_max_lb_int,
            d_out_idx,
            d_out_vals,
            d_out_count,
            h_x_proj,
            h_out_idx,
            h_out_vals,
            h_out_count,
        })
    }
}

/// Split shared FFN intermediate dim across 2 TP ranks on a 256-element boundary
/// (the K-quant superblock size for Q2_K..Q6_K) so `upload_col_slice` on `ffn_down_shexp`
/// is always superblock-aligned (e.g. 2304 -> rank 0: [0..1280), rank 1: [1280..2304)).
#[inline]
fn tp2_sh_split(sh_inter: usize, rank: usize) -> (usize, usize) {
    let s0 = if sh_inter >= 256 {
        ((sh_inter / 2) + 255) / 256 * 256
    } else {
        sh_inter / 2
    }
    .min(sh_inter);
    if rank == 0 { (0, s0) } else { (s0, sh_inter - s0) }
}

impl GpuScratch {
    fn new(dev: i32, model: &Model, max_t: usize, max_comp: usize, is_last: bool, tp2: bool, will_use_roofline_split: bool, fixed_nsplit16: bool) -> Result<Self, String> {
        let exp_t = if will_use_roofline_split { max_t.min(ROOFLINE_MIN_T - 1).max(16) } else { max_t };
        let d = model.dim();
        let hc = model.hc();
        let nh = model.cfg.n_heads as usize;
        let nh_sc = if tp2 { nh / 2 } else { nh };
        let hd = model.head_dim();
        let q_lora = model.layers[0].wq_a.rows;
        let o_groups = model.cfg.o_groups as usize;
        let og_sc = if tp2 { o_groups / 2 } else { o_groups };
        let o_lora = model.cfg.o_lora_rank as usize;
        let ne = model.cfg.moe.n_experts as usize;
        let k = model.cfg.moe.n_used as usize;
        let inter = model.cfg.moe.ffn_dim as usize;
        let sh_inter = model.layers.iter().map(|l| l.shared[0].rows).max().unwrap_or(0);
        let sh_sc = if tp2 {
            let (_, s0) = tp2_sh_split(sh_inter, 0);
            let (_, s1) = tp2_sh_split(sh_inter, 1);
            s0.max(s1)
        } else {
            sh_inter
        };
        let v_sc = if tp2 { (model.vocab + 1) / 2 } else { model.vocab };
        let nhi = (model.cfg.indexer.head_count as usize).max(1);
        let idim = (model.cfg.indexer.key_length as usize).max(128);
        let idx_topk = (model.cfg.indexer.top_k as usize).max(64);
        let ctb = (model.cfg.indexer.candidate_top_k_blocks as usize).max(64);
        let eng_in_cols = model.engram.as_ref().map(|e| (e.ngram - 1) * e.heads * e.head_dim).unwrap_or(256);
        let align256 = |n: usize| n.div_ceil(256) * 256;
        let max_eg = model.layers.iter().map(|lw| model.set.expert_data(lw.experts.refs[0], 0).map(|s| align256(s.len())).unwrap_or(256)).max().unwrap_or(256);
        let max_eu = model.layers.iter().map(|lw| model.set.expert_data(lw.experts.refs[1], 0).map(|s| align256(s.len())).unwrap_or(256)).max().unwrap_or(256);
        let max_ed = model.layers.iter().map(|lw| model.set.expert_data(lw.experts.refs[2], 0).map(|s| align256(s.len())).unwrap_or(256)).max().unwrap_or(256);

        let n_eng_layers = if dev == 0 || tp2 { model.engram.as_ref().map(|e| e.layers.len()).unwrap_or(0) } else { 0 };
        let ones = vec![1.0f32; hc * d];
        // Single VRAM scratch arena for strictly disjoint phases: Engram (Phase A) / Attention (Phase B) / Cold MoE (Phase C)
        let part_acc_slots = if fixed_nsplit16 { (max_t * 4).max(64) } else { max_t.max(128) };
        let eng_kv_bytes = align256(max_t * (hc + 1) * d * 4);
        let part_acc_bytes = align256(part_acc_slots * nh_sc * hd * 4);
        let q_fp16_bytes = align256(max_t * nh_sc * hd * 2);
        let phase_b_bytes = part_acc_bytes + q_fp16_bytes;
        let cold_x_bytes = align256(max_t * d * 4);
        let cold_g_bytes = align256(max_t * inter * 4);
        let cold_u_bytes = align256(max_t * inter * 4);
        let cold_mid_bytes = align256(max_t * inter * 4);
        let cold_y_bytes = align256(max_t * d * 4);
        let cold_acc_bytes = align256(max_t * d * 4);
        let phase_c_bytes = cold_x_bytes + cold_g_bytes + cold_u_bytes + cold_mid_bytes + cold_y_bytes + cold_acc_bytes;
        let stage_arena_bytes = eng_kv_bytes.max(phase_b_bytes).max(phase_c_bytes);
        let stage_arena = DevBuf::alloc(dev, stage_arena_bytes)?;
        let eng_kv = DevSlice::sub(&stage_arena, 0, eng_kv_bytes);
        let part_acc = DevSlice::sub(&stage_arena, 0, part_acc_bytes);
        let q_fp16 = DevSlice::sub(&stage_arena, part_acc_bytes, q_fp16_bytes);
        let mut c_off = 0usize;
        let cold_x = DevSlice::sub(&stage_arena, c_off, cold_x_bytes); c_off += cold_x_bytes;
        let cold_gu_off = c_off;
        let cold_g = DevSlice::sub(&stage_arena, c_off, cold_g_bytes); c_off += cold_g_bytes;
        let cold_u = DevSlice::sub(&stage_arena, c_off, cold_u_bytes); c_off += cold_u_bytes;
        let cold_gu = DevSlice::sub(&stage_arena, cold_gu_off, cold_g_bytes + cold_u_bytes);
        let cold_mid = DevSlice::sub(&stage_arena, c_off, cold_mid_bytes); c_off += cold_mid_bytes;
        let cold_y = DevSlice::sub(&stage_arena, c_off, cold_y_bytes); c_off += cold_y_bytes;
        let cold_acc = DevSlice::sub(&stage_arena, c_off, cold_acc_bytes);
        Ok(GpuScratch {
            dev,
            stream: Stream::new(dev)?,
            copy_stream: Stream::new(dev)?,
            aux_stream: Stream::new(dev)?,
            promote_stream: Stream::new(dev)?,
            ev_xn: CudaEvent::new(dev)?,
            ev_route: CudaEvent::new(dev)?,
            ev_shared_done: CudaEvent::new(dev)?,
            ev_mirror_kv_ready: CudaEvent::new(dev)?,
            ev_kv_done: CudaEvent::new(dev)?,
            ev_eng_ready: (0..n_eng_layers).map(|_| CudaEvent::new(dev)).collect::<Result<Vec<_>, _>>()?,
            ev_promo: (0..PROMO_SLOTS_PER_GPU).map(|_| CudaEvent::new(dev)).collect::<Result<Vec<_>, _>>()?,
            inv_freq_swa: DevBuf::from_f64(dev, &model.inv_freq_swa)?,
            inv_freq_comp: DevBuf::from_f64(dev, &model.inv_freq_comp)?,
            ones_hcd: DevBuf::from_f32(dev, &ones)?,
            max_t,
            exp_t,
            part_acc_slots,
            _stage_arena: stage_arena,
            h_a: DevBuf::alloc(dev, max_t * hc * d * 4)?,
            h_b: DevBuf::alloc(dev, max_t * hc * d * 4)?,
            pre_a: DevBuf::alloc(dev, max_t * hc * 4)?,
            pre_b: DevBuf::alloc(dev, max_t * hc * 4)?,
            mixes: DevBuf::alloc(dev, max_t * 24 * 4)?,
            post: DevBuf::alloc(dev, max_t * hc * 4)?,
            comb: DevBuf::alloc(dev, max_t * hc * hc * 4)?,
            xn: DevBuf::alloc(dev, max_t * d * 4)?,
            xq: DevBuf::alloc(dev, max_t * d)?,
            xd: DevBuf::alloc(dev, max_t * (d / 32) * 4)?,
            pos: DevBuf::alloc(dev, max_t * 4)?,
            ncomp: DevBuf::alloc(dev, max_t * 4)?,
            qr_raw: DevBuf::alloc(dev, max_t * q_lora * 4)?,
            qr: DevBuf::alloc(dev, max_t * q_lora * 4)?,
            qr_q: DevBuf::alloc(dev, max_t * q_lora)?,
            qr_d: DevBuf::alloc(dev, max_t * (q_lora / 32).max(1) * 4)?,
            q_raw: DevBuf::alloc(dev, max_t * nh_sc * hd * 4)?,
            q_fp16,
            kv_raw: DevBuf::alloc(dev, max_t * hd * 4)?,
            comp_kv: DevBuf::alloc(dev, max_t * hd * 4)?,
            comp_sc: DevBuf::alloc(dev, max_t * hd * 4)?,
            lat_pre: DevBuf::alloc(dev, max_t * hd * 4)?,
            idx_k_raw: DevBuf::alloc(dev, max_t * idim * 4)?,
            idx_q_raw: DevBuf::alloc(dev, max_t * nhi * idim * 4)?,
            idx_q_fp16: DevBuf::alloc(dev, max_t * nhi * idim * 2)?,
            idx_w: DevBuf::alloc(dev, max_t * nhi * 4)?,
            idx_scores: DevBuf::alloc(dev, max_t * max_comp.max(64) * 4)?,
            idx_bmax: DevBuf::alloc(dev, max_t * max_comp.div_ceil(8).max(64) * 4)?,
            cand_blk: DevBuf::alloc(dev, max_t * ctb * 4)?,
            cand_bval: DevBuf::alloc(dev, max_t * ctb * 4)?,
            cidx: DevBuf::alloc(dev, max_t * idx_topk * 4)?,
            part_acc,
            part_ml: DevBuf::alloc(dev, part_acc_slots * nh_sc * 2 * 4)?,
            attn_q8: DevBuf::alloc(dev, max_t * nh_sc * hd)?,
            attn_d8: DevBuf::alloc(dev, max_t * nh_sc * (hd / 32) * 4)?,
            oa_raw: DevBuf::alloc(dev, max_t * og_sc * o_lora * 4)?,
            oa_q: DevBuf::alloc(dev, max_t * og_sc * o_lora)?,
            oa_d: DevBuf::alloc(dev, max_t * (og_sc * o_lora / 32).max(1) * 4)?,
            sub_out: DevBuf::alloc(dev, max_t * d * 4)?,
            sub_partial: DevBuf::alloc(dev, max_t * d * 4)?,
            router_logits: DevBuf::alloc(dev, max_t * ne * 4)?,
            d_eidx: DevBuf::alloc(dev, max_t * k * 4)?,
            d_ew: DevBuf::alloc(dev, max_t * k * 4)?,
            d_miss: DevBuf::alloc(dev, max_t * 4)?,
            og: DevBuf::alloc(dev, max_t * k * 8)?,
            ou: DevBuf::alloc(dev, max_t * k * 8)?,
            od: DevBuf::alloc(dev, max_t * k * 8)?,
            ug: DevBuf::alloc(dev, max_t * k * 8)?,
            uu: DevBuf::alloc(dev, max_t * k * 8)?,
            ud: DevBuf::alloc(dev, max_t * k * 8)?,
            u_off: DevBuf::alloc(dev, max_t * k * 4)?,
            u_cnt: DevBuf::alloc(dev, max_t * k * 4)?,
            u_toks: DevBuf::alloc(dev, max_t * k * 4)?,
            hit_pos: DevBuf::alloc(dev, max_t * k * 4)?,
            d_nhits: DevBuf::alloc(dev, 64)?,
            exp_mid: DevBuf::alloc(dev, exp_t * k * inter * 4)?,
            exp_mq: DevBuf::alloc(dev, exp_t * k * inter)?,
            exp_md: DevBuf::alloc(dev, exp_t * k * (inter / 32).max(1) * 4)?,
            exp_ys: DevBuf::alloc(dev, (exp_t * k * d).max(max_t * og_sc * o_lora) * 4)?,
            sh_mid: DevBuf::alloc(dev, max_t * sh_sc * 4)?,
            sh_up: DevBuf::alloc(dev, max_t * sh_sc * 4)?,
            sh_mq: DevBuf::alloc(dev, max_t * sh_sc)?,
            sh_md: DevBuf::alloc(dev, max_t * (sh_sc / 32).max(1) * 4)?,
            sh_out: DevBuf::alloc(dev, max_t * d * 4)?,
            eng_in: (0..n_eng_layers).map(|_| DevBuf::alloc(dev, max_t * eng_in_cols * 4)).collect::<Result<Vec<_>, _>>()?,
            eng_q: DevBuf::alloc(dev, max_t * eng_in_cols)?,
            eng_d: DevBuf::alloc(dev, max_t * (eng_in_cols / 32).max(1) * 4)?,
            eng_kv,
            cold_w: [
                DevBuf::alloc(dev, max_eg + max_eu + max_ed)?,
                DevBuf::alloc(dev, max_eg + max_eu + max_ed)?,
                DevBuf::alloc(dev, max_eg + max_eu + max_ed)?,
                DevBuf::alloc(dev, max_eg + max_eu + max_ed)?,
            ],
            cold_x,
            cold_g,
            cold_u,
            cold_gu,
            cold_mid,
            cold_y,
            cold_acc,
            cold_xq: DevBuf::alloc(dev, 16 * d)?,
            cold_xd: DevBuf::alloc(dev, 16 * (d / 32).max(1) * 4)?,
            cold_meta: {
                let mb = (max_t * 4).div_ceil(256) * 256 + (max_t * 4).div_ceil(16) * 16 + 32;
                [DevBuf::alloc(dev, mb)?, DevBuf::alloc(dev, mb)?, DevBuf::alloc(dev, mb)?, DevBuf::alloc(dev, mb)?]
            },
            heavy_toks: DevBuf::alloc(dev, (max_t * k * 4).max(64))?,
            heavy_ew: DevBuf::alloc(dev, (max_t * k * 4).max(64))?,
            ev_cold_h2d: [CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?],
            ev_cold_d_h2d: [CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?],
            ev_cold_comp: [CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?, CudaEvent::new(dev)?],
            ev_hit_h2d: CudaEvent::new(dev)?,
            ev_heavy_meta_h2d: CudaEvent::new(dev)?,
            ev_heavy_meta_done: CudaEvent::new(dev)?,
            ev_prof: if profile_inner_enabled() {
                [
                    CudaEvent::new_timed(dev)?,
                    CudaEvent::new_timed(dev)?,
                    CudaEvent::new_timed(dev)?,
                    CudaEvent::new_timed(dev)?,
                    CudaEvent::new_timed(dev)?,
                    CudaEvent::new_timed(dev)?,
                ]
            } else {
                [
                    CudaEvent::new(dev)?,
                    CudaEvent::new(dev)?,
                    CudaEvent::new(dev)?,
                    CudaEvent::new(dev)?,
                    CudaEvent::new(dev)?,
                    CudaEvent::new(dev)?,
                ]
            },
            logits: if is_last || tp2 { Some(DevBuf::alloc(dev, max_t.min(64) * v_sc * 4)?) } else { None },
        })
    }
}

// ------------------------------------------------------------------ Per-Sequence GPU KV State

struct GpuCompState {
    dev: i32,
    ratio: usize,
    n: usize,
    lat: DevBuf,     // [max_comp][512] FP16
    idx: DevBuf,     // [max_comp][idim] FP16
    st_kv: DevBuf,   // [512] f32 pending even token
    st_sc: DevBuf,   // [512] f32 pending even token
    /// Ring of recent even-position `(comp_kv, comp_sc)` snapshots for exact lossless rollback
    snap_kv: DevBuf, // [COMP_SNAP_RING][512] f32
    snap_sc: DevBuf, // [COMP_SNAP_RING][512] f32
    /// Optional mirror on GPU1 when a kv_source layer on GPU0 feeds decoder layers on GPU1
    mirror_lat: Option<DevBuf>,
    mirror_idx: Option<DevBuf>,
}

struct GpuSeqState {
    len: usize,
    tokens: Vec<u32>,
    win_ring: usize,
    win_valid_streak: usize,
    last_even_snap_valid: bool,
    win: Vec<DevBuf>, // per layer on owning GPU: [win_ring][512] FP16
    comp: Vec<Option<GpuCompState>>,
    win_tp2: Option<[Vec<DevBuf>; 2]>,
    comp_tp2: Option<[Vec<Option<GpuCompState>>; 2]>,
    dspark_win: Option<DsparkSeqWin>,
}

// ------------------------------------------------------------------ GpuConfig & GpuBackend

#[derive(Clone, Debug, Default)]
pub struct GpuProfile {
    pub steps: u64,
    pub attn_us: u64,
    pub route_sync_us: u64,
    pub gpu_moe_us: u64,
    pub cpu_miss_us: u64,
    pub combine_post_us: u64,
    pub promote_us: u64,
    pub handoff_us: u64,
    pub head_us: u64,
    pub promotions: u64,
    pub v_steps: u64,
    pub v_attn_us: u64,
    pub v_route_sync_us: u64,
    pub v_gpu_moe_us: u64,
    pub v_cpu_miss_us: u64,
    pub v_combine_post_us: u64,
    pub v_handoff_us: u64,
}

#[derive(Clone, Debug)]
pub struct GpuConfig {
    pub max_seqs: usize,
    pub max_window: usize,
    pub ctx_len: usize,
    pub cpu_parts: usize,
    pub cpu_threads_per_part: usize,
    pub vram_cache_fraction: f64,
}

impl Default for GpuConfig {
    fn default() -> Self {
        GpuConfig {
            max_seqs: std::env::var("PYM_MAX_SEQS").ok().and_then(|s| s.parse().ok()).unwrap_or(1),
            max_window: std::env::var("PYM_MAX_WINDOW").ok().and_then(|s| s.parse().ok()).unwrap_or(1024),
            ctx_len: 16384,
            cpu_parts: 4,
            cpu_threads_per_part: std::env::var("PYM_CPU_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(9),
            vram_cache_fraction: 0.992,
        }
    }
}

#[derive(Clone, Copy)]
struct SendConstPtr<T>(*const T);
impl<T> SendConstPtr<T> {
    #[inline]
    fn get(&self) -> *const T {
        self.0
    }
}
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}

#[derive(Clone, Copy)]
struct SendMutPtr<T>(*mut T);
impl<T> SendMutPtr<T> {
    #[inline]
    fn get(&self) -> *mut T {
        self.0
    }
}
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

#[repr(align(64))]
struct CacheAlignedU64(AtomicU64);

struct Gpu1LauncherShared {
    gen: CacheAlignedU64,
    done: CacheAlignedU64,
    shutdown: AtomicBool,
    sleepers: AtomicUsize,
    mu: std::sync::Mutex<()>,
    cv: std::sync::Condvar,
    slot: std::cell::UnsafeCell<Option<(fn(*mut c_void) -> Result<(), String>, *mut c_void)>>,
    result: std::cell::UnsafeCell<Option<Result<(), String>>>,
}
unsafe impl Send for Gpu1LauncherShared {}
unsafe impl Sync for Gpu1LauncherShared {}

/// Dedicated low-latency OS thread pinned to CUDA device 1 so GPU0 and GPU1 launch
/// Stage 1 (Attention) and Stage 2 (HC + Gate) concurrently, eliminating arrival skew at AR1.
struct Gpu1Launcher {
    shared: Arc<Gpu1LauncherShared>,
    cur_gen: u64,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Gpu1Launcher {
    fn new() -> Self {
        let shared = Arc::new(Gpu1LauncherShared {
            gen: CacheAlignedU64(AtomicU64::new(0)),
            done: CacheAlignedU64(AtomicU64::new(0)),
            shutdown: AtomicBool::new(false),
            sleepers: AtomicUsize::new(0),
            mu: std::sync::Mutex::new(()),
            cv: std::sync::Condvar::new(),
            slot: std::cell::UnsafeCell::new(None),
            result: std::cell::UnsafeCell::new(None),
        });
        let sh = shared.clone();
        let handle = std::thread::Builder::new()
            .name("pym-gpu1-launch".into())
            .spawn(move || {
                let init_err = set_dev(1).err();
                let mut local_gen = 0u64;
                loop {
                    let mut spins = 0u32;
                    while sh.gen.0.load(Ordering::Acquire) == local_gen {
                        if sh.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 20_000 {
                            std::hint::spin_loop();
                        } else {
                            sh.sleepers.fetch_add(1, Ordering::SeqCst);
                            let mut guard = sh.mu.lock().unwrap();
                            while sh.gen.0.load(Ordering::SeqCst) == local_gen
                                && !sh.shutdown.load(Ordering::SeqCst)
                            {
                                guard = sh.cv.wait(guard).unwrap();
                            }
                            drop(guard);
                            sh.sleepers.fetch_sub(1, Ordering::SeqCst);
                            if sh.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            spins = 0;
                        }
                    }
                    local_gen = sh.gen.0.load(Ordering::Acquire);
                    let res = if let Some(ref e) = init_err {
                        Err(e.clone())
                    } else {
                        let (func, arg) = unsafe { (*sh.slot.get()).take().unwrap() };
                        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| func(arg))) {
                            Ok(r) => r,
                            Err(_) => Err("gpu1 worker panic".to_string()),
                        }
                    };
                    unsafe {
                        *sh.result.get() = Some(res);
                    }
                    sh.done.0.store(local_gen, Ordering::Release);
                }
            })
            .expect("spawn pym-gpu1-launch");
        Self { shared, cur_gen: 0, handle: Some(handle) }
    }

    fn join<F0, F1>(&mut self, f0: F0, f1: F1) -> Result<(), String>
    where
        F0: FnOnce() -> Result<(), String>,
        F1: FnOnce() -> Result<(), String> + Send,
    {
        fn trampoline<F: FnOnce() -> Result<(), String>>(p: *mut c_void) -> Result<(), String> {
            let opt = unsafe { &mut *(p as *mut Option<F>) };
            (opt.take().unwrap())()
        }
        struct WaitGuard<'a, F1> {
            shared: &'a Gpu1LauncherShared,
            target: u64,
            _f1: std::marker::PhantomData<&'a mut Option<F1>>,
        }
        impl<F1> Drop for WaitGuard<'_, F1> {
            fn drop(&mut self) {
                while self.shared.done.0.load(Ordering::Acquire) < self.target {
                    std::hint::spin_loop();
                }
            }
        }
        let mut f1_opt = Some(f1);
        let arg = &mut f1_opt as *mut Option<F1> as *mut c_void;
        self.cur_gen += 1;
        let target = self.cur_gen;
        unsafe {
            *self.shared.slot.get() = Some((trampoline::<F1>, arg));
        }
        self.shared.gen.0.store(target, Ordering::SeqCst);
        if self.shared.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_one();
        }
        let guard = WaitGuard::<F1> {
            shared: &self.shared,
            target,
            _f1: std::marker::PhantomData,
        };
        let r0 = f0();
        drop(guard);
        let r1 = unsafe { (*self.shared.result.get()).take().unwrap() };
        r0?;
        r1?;
        Ok(())
    }
}

impl Drop for Gpu1Launcher {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().unwrap();
            self.shared.cv.notify_all();
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

pub struct GpuBackend {
    model: Arc<Model>,
    info: ModelInfo,
    devices: Vec<DeviceInfo>,
    #[allow(dead_code)]
    split_layer: usize,
    tp2_mode: bool,
    /// Declared BEFORE `caches` and `scratch` so its Drop joins before GPU buffers/streams free.
    promo_worker: PromoWorker,
    gpu1_launcher: Option<Gpu1Launcher>,
    layers: Vec<GpuLayerW>,
    caches: Vec<LayerExpertCache>,
    layers_tp2: Option<[Vec<GpuLayerW>; 2]>,
    caches_tp2: Option<[Vec<LayerExpertCache>; 2]>,
    scratch: Vec<GpuScratch>,
    out_norm: Option<DevBuf>,
    head: Option<GpuMat>,
    out_norm_tp2: Option<[DevBuf; 2]>,
    head_tp2: Option<[GpuMat; 2]>,
    cs_head_tp2: Option<[GpuCsHead; 2]>,
    tp2_comm: Option<Tp2Comm>,
    /// Shared pinned host-mapped staging buffers (zero-copy visible to ALL GPUs & CPU!)
    h_xfer: PinnedBuf,    // [max_t * hc * D] f32 (embed H2D & cross-GPU handoff)
    h_pre: PinnedBuf,     // [max_t * hc] f32 (cross-GPU pre_mix handoff)
    h_xn: PinnedBuf,      // [max_t * D] f32 (CPU lane input)
    h_extra: PinnedBuf,   // [max_t * D] f32 (CPU lane output -> GPU combine)
    h_eidx: PinnedBuf,    // [max_t * k] i32
    h_ew: PinnedBuf,      // [max_t * k] f32
    h_miss: PinnedBuf,    // [max_t] u32
    h_logits: PinnedBuf,      // [max_t * vocab] f32
    h_pos: PinnedBuf,         // [max_t] i32 pinned H2D staging
    h_ncomp: PinnedBuf,       // [nl * max_t] i32 per-layer pinned H2D staging
    h_gpos: PinnedBuf,        // [nl * max_t] i32 per-layer pinned H2D staging for compressor gpos
    h_eng_in: Vec<PinnedBuf>, // per Engram layer pinned H2D staging for pre-Layer-0 prefetch
    h_mirror: PinnedBuf,      // deferred GPU0->GPU1 mirror_lat/mirror_idx pinned staging
    h_flag: PinnedBuf,        // mapped AtomicU32 for ~2.5 us GPU->CPU spin-flag handoff
    flag_seq: u32,
    /// Optional 3-stage DSpark lossless block drafter (`maya-dspark.bin` + `maya-dspark.json`)
    dspark: Option<DsparkDrafter>,
    /// Optional 4-NUMA CPU expert lane (created when VRAM cache cannot hold 100% of experts)
    cpu_lane: Option<CpuLane>,
    /// Breakthrough #3: 4-slot ring pinned staging + persistent 12-thread stager for Roofline-Split Hybrid Prefill
    h_cold_w: [[PinnedBuf; 4]; 2],
    h_cold_meta: [[PinnedBuf; 4]; 2],
    h_hit_toks: [PinnedBuf; 2],
    h_hit_ew: [PinnedBuf; 2],
    h_heavy_toks: [PinnedBuf; 2],
    h_heavy_ew: [PinnedBuf; 2],
    cold_stager: ColdStagerPool,
    /// Direct-DMA pinned mmap ranges for routed MoE expert shards
    pinned_mmap: Option<Arc<PinnedMmapGuard>>,
    /// Breakthrough #2: Deferred GPU0 promotions queued for idle DSpark draft windows (layer, expert, rhac_score)
    pending_draft_promos: Vec<(usize, usize, f32)>,
    /// Fair round-robin starting layer for decode promotions (prevents layer 0..7 starvation)
    promo_rr: usize,
    /// Cached env flags (read once in GpuBackend::new to avoid per-step std::env::var syscalls)
    verify_steal_enabled: bool,
    verify_steal_cap: usize,
    verify_steal_min_m: usize,
    prefill_inner_prof_done: bool,
    exact_fp32: bool,
    prefill_gpu_min_toks_override: Option<usize>,
    disable_roofline_split: bool,
    fixed_nsplit16: bool,
    /// Breakthrough #4: Async Engram rows pre-materialized during DSpark draft window
    engram_prefetch_key: Option<(SeqId, usize, Vec<u32>)>,
    seqs: Vec<Option<GpuSeqState>>,
    max_comp: usize,
    routing_on: bool,
    freeze_promotions: bool,
    promo_inflight: bool,
    pub profile: GpuProfile,
}

impl Drop for GpuBackend {
    fn drop(&mut self) {
        if let Some(ds) = &self.dspark {
            let _ = ds.sync_ingest();
        }
        let _ = self.promo_worker.drain();
        for sc in &self.scratch {
            let _ = sc.promote_stream.sync();
        }
    }
}

impl GpuBackend {
    pub fn new(model: Arc<Model>, cfg: GpuConfig) -> Result<Self, String> {
        let mut n_dev: c_int = 0;
        cu(unsafe { cudaGetDeviceCount(&mut n_dev) }, "cudaGetDeviceCount")?;
        if n_dev <= 0 {
            return Err("no CUDA devices found".into());
        }
        let n_gpus = (n_dev as usize).min(2);
        let mut devices = Vec::with_capacity(n_gpus);
        for d in 0..n_gpus {
            devices.push(device_info(d as i32).map_err(|e| format!("device_info({d}): cuda {}", e.0))?);
        }
        let nl = model.n_layers();
        let nh = model.cfg.n_heads as usize;
        let hd = model.head_dim();
        let o_groups = model.cfg.o_groups as usize;
        let o_lora = model.cfg.o_lora_rank as usize;
        let sh_inter = model.layers[0].shared[0].rows;
        let want_tp2 = std::env::var("PYM_TP2").ok().as_deref() == Some("1");
        let tp2_mode = want_tp2
            && n_gpus >= 2
            && nh % 2 == 0
            && o_groups % 2 == 0
            && sh_inter % 2 == 0
            && model.vocab % 2 == 0;
        if want_tp2 && !tp2_mode {
            eprintln!("[pym-gpu] PYM_TP2=1 requested but unsupported (n_gpus={n_gpus}, nh={nh}, o_groups={o_groups}, sh_inter={sh_inter}, vocab={}); falling back to Design B", model.vocab);
        }

        let default_split = if n_gpus >= 2 { if nl == 40 { 22 } else { nl / 2 } } else { nl };
        let split_layer = if n_gpus >= 2 {
            std::env::var("PYM_SPLIT_LAYER")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(default_split)
                .clamp(1, nl - 1)
        } else {
            nl
        };
        let dev_of = |l: usize| -> i32 { if l < split_layer { 0 } else { 1 } };
        let last_dev = if n_gpus >= 2 { 1 } else { 0 };

        eprintln!(
            "[pym-gpu] {} GPU(s) detected: {} | mode={}",
            n_gpus,
            devices.iter().map(|d| format!("{} (sm_{}, {:.1} GB)", d.name, d.sm, d.total_mem as f64 / 1e9)).collect::<Vec<_>>().join(", "),
            if tp2_mode { "TP2+EP2 (Design C)".to_string() } else { format!("Pipeline (Design B, split_layer={split_layer}/{nl})") }
        );

        // 1. Upload dense weights per layer (auto-repacking Q8_0 -> Q8_0_SOA!)
        let nhi = (model.cfg.indexer.head_count as usize).max(1);
        let idim = (model.cfg.indexer.key_length as usize).max(128);
        let idx_wscale = (idim as f32).powf(-0.5) * (nhi as f32).powf(-0.5);

        let upload_layer = |dev: i32, lw: &crate::weights::LayerW, tp2_rank: Option<usize>| -> Result<GpuLayerW, String> {
            let comp = match &lw.comp {
                Some(c) => Some(GpuCompW {
                    wkv: GpuMat::upload(dev, &c.wkv, None)?,
                    wgate: match &c.wgate {
                        Some(g) => Some(GpuMat::upload(dev, g, None)?),
                        None => None,
                    },
                    norm: DevBuf::from_f32(dev, &c.norm)?,
                }),
                None => None,
            };
            let idx = match &lw.idx {
                Some(iw) => Some(GpuIdxW {
                    wq_b: GpuMat::upload(dev, &iw.wq_b, None)?,
                    proj: GpuMat::upload(dev, &iw.proj, Some(idx_wscale))?,
                    wk: match &iw.wk {
                        Some(wk) => Some(GpuMat::upload(dev, wk, None)?),
                        None => None,
                    },
                    k_norm: match &iw.k_norm {
                        Some(kn) => Some(DevBuf::from_f32(dev, kn)?),
                        None => None,
                    },
                }),
                None => None,
            };
            let engram = match &lw.engram {
                Some(ew) => Some(GpuEngramW {
                    kv: GpuMat::upload(dev, &ew.kv, None)?,
                    gate: DevBuf::from_f32(dev, &ew.gate)?,
                }),
                None => None,
            };
            let (wq_b, wo_a, wo_b, sinks, shared_gate, shared_up, shared_down) = match tp2_rank {
                Some(rank) => {
                    let nh_h = nh / 2;
                    let og_h = o_groups / 2;
                    let (sh_start, sh_cnt) = tp2_sh_split(lw.shared[0].rows, rank);
                    (
                        GpuMat::upload_row_slice(dev, &lw.wq_b, rank * nh_h * hd, nh_h * hd)?,
                        GpuMat::upload_grouped_slice(dev, &lw.wo_a, o_groups, rank * og_h, og_h)?,
                        GpuMat::upload_col_slice(dev, &lw.wo_b, rank * og_h * o_lora, og_h * o_lora)?,
                        DevBuf::from_f32(dev, &lw.sinks[rank * nh_h..(rank + 1) * nh_h])?,
                        GpuMat::upload_row_slice(dev, &lw.shared[0], sh_start, sh_cnt)?,
                        GpuMat::upload_row_slice(dev, &lw.shared[1], sh_start, sh_cnt)?,
                        GpuMat::upload_col_slice(dev, &lw.shared[2], sh_start, sh_cnt)?,
                    )
                }
                None => (
                    GpuMat::upload(dev, &lw.wq_b, None)?,
                    GpuMat::upload_grouped(dev, &lw.wo_a, o_groups)?,
                    GpuMat::upload(dev, &lw.wo_b, None)?,
                    DevBuf::from_f32(dev, &lw.sinks)?,
                    GpuMat::upload(dev, &lw.shared[0], None)?,
                    GpuMat::upload(dev, &lw.shared[1], None)?,
                    GpuMat::upload(dev, &lw.shared[2], None)?,
                ),
            };
            let sh_ptrs: [*const u8; 2] = [shared_gate.buf.as_ptr(), shared_up.buf.as_ptr()];
            let shared_gu_ptrs = DevBuf::from_bytes(dev, unsafe {
                std::slice::from_raw_parts(sh_ptrs.as_ptr() as *const u8, std::mem::size_of_val(&sh_ptrs))
            })?;
            Ok(GpuLayerW {
                dev,
                attn_norm: DevBuf::from_f32(dev, &lw.attn_norm)?,
                ffn_norm: DevBuf::from_f32(dev, &lw.ffn_norm)?,
                wq_a: GpuMat::upload(dev, &lw.wq_a, None)?,
                q_norm: DevBuf::from_f32(dev, &lw.q_norm)?,
                wq_b,
                wkv: GpuMat::upload(dev, &lw.wkv, None)?,
                kv_norm: DevBuf::from_f32(dev, &lw.kv_norm)?,
                wo_a,
                wo_b,
                sinks,
                comp,
                idx,
                hc_attn: GpuHc::upload(dev, &lw.hc_attn)?,
                hc_ffn: GpuHc::upload(dev, &lw.hc_ffn)?,
                gate: GpuMat::upload(dev, &lw.gate, None)?,
                gate_bias: DevBuf::from_f32(dev, &lw.gate_bias)?,
                shared_gate,
                shared_up,
                shared_down,
                shared_gu_ptrs,
                shared_limit: lw.shared_limit,
                exp_limit: lw.exp_limit,
                exp_fmt: [
                    lw.experts.types[0].to_u32() as c_int,
                    lw.experts.types[1].to_u32() as c_int,
                    lw.experts.types[2].to_u32() as c_int,
                ],
                engram,
            })
        };

        let (layers, layers_tp2, out_norm, head, out_norm_tp2, head_tp2) = if tp2_mode {
            let mut l0 = Vec::with_capacity(nl);
            let mut l1 = Vec::with_capacity(nl);
            for l in 0..nl {
                l0.push(upload_layer(0, &model.layers[l], Some(0))?);
                l1.push(upload_layer(1, &model.layers[l], Some(1))?);
            }
            let v_half = model.vocab / 2;
            let on0 = DevBuf::from_f32(0, &model.out_norm)?;
            let on1 = DevBuf::from_f32(1, &model.out_norm)?;
            let h0 = GpuMat::upload_row_slice(0, &model.head, 0, v_half)?;
            let h1 = GpuMat::upload_row_slice(1, &model.head, v_half, model.vocab - v_half)?;
            (Vec::new(), Some([l0, l1]), None, None, Some([on0, on1]), Some([h0, h1]))
        } else {
            let mut ls = Vec::with_capacity(nl);
            for l in 0..nl {
                ls.push(upload_layer(dev_of(l), &model.layers[l], None)?);
            }
            let on = DevBuf::from_f32(last_dev, &model.out_norm)?;
            let hd_m = GpuMat::upload(last_dev, &model.head, None)?;
            (ls, None, Some(on), Some(hd_m), None, None)
        };

        if let Some(l0w) = model.layers.first() {
            eprintln!(
                "[pym-gpu] L0 weight types: hc_fnm={}({}x{}) wq_a={}({}x{}) wq_b={}({}x{}) wkv={}({}x{}) wo_a={}({}x{}) wo_b={}({}x{}) gate={}({}x{}) sh_g={}({}x{}) sh_u={}({}x{}) sh_d={}({}x{})",
                l0w.hc_attn.fnm.ty, l0w.hc_attn.fnm.rows, l0w.hc_attn.fnm.cols,
                l0w.wq_a.ty, l0w.wq_a.rows, l0w.wq_a.cols,
                l0w.wq_b.ty, l0w.wq_b.rows, l0w.wq_b.cols,
                l0w.wkv.ty, l0w.wkv.rows, l0w.wkv.cols,
                l0w.wo_a.ty, l0w.wo_a.rows, l0w.wo_a.cols,
                l0w.wo_b.ty, l0w.wo_b.rows, l0w.wo_b.cols,
                l0w.gate.ty, l0w.gate.rows, l0w.gate.cols,
                l0w.shared[0].ty, l0w.shared[0].rows, l0w.shared[0].cols,
                l0w.shared[1].ty, l0w.shared[1].rows, l0w.shared[1].cols,
                l0w.shared[2].ty, l0w.shared[2].rows, l0w.shared[2].cols,
            );
        }

        // Breakthrough #1: Cauchy-Schwarz Certified Sparse LM Head (100% lossless argmax, TP2)
        let cs_head_tp2 = if tp2_mode
            && std::env::var("PYM_ENABLE_CS_HEAD").ok().as_deref() == Some("1")
            && head_tp2.as_ref().map_or(false, |h| !h[0].is_float && !h[1].is_float)
        {
            let t_cs = std::time::Instant::now();
            let v_half = model.vocab / 2;
            let cs0 = GpuCsHead::build(0, &model.head, 0, v_half)?;
            let cs1 = GpuCsHead::build(1, &model.head, v_half, model.vocab - v_half)?;
            eprintln!(
                "[pym-cs] Built rank-{} Cauchy-Schwarz LM Head index (2x {:.1} MB VRAM) in {:.2}s",
                CS_HEAD_RANK,
                (cs0.d_c_mat.bytes + cs0.d_r_norm.bytes) as f64 / 1e6,
                t_cs.elapsed().as_secs_f64()
            );
            Some([cs0, cs1])
        } else {
            None
        };

        // 2. Allocate per-GPU scratch
        let max_t = cfg.max_window.max(16);
        let max_comp = cfg.ctx_len.max(1024);
        let exact_fp32 = std::env::var("PYM_EXACT_FP32").ok().as_deref() == Some("1");
        let disable_roofline_split = std::env::var("PYM_DISABLE_ROOFLINE_SPLIT").ok().as_deref() == Some("1");
        let fixed_nsplit16 = std::env::var("PYM_ATTN_FIXED_NSPLIT16").ok().as_deref() == Some("1");
        let prefill_gpu_min_toks_override = std::env::var("PYM_PREFILL_GPU_MIN_TOKS").ok().and_then(|s| s.parse().ok());
        let verify_steal_cap = std::env::var("PYM_VERIFY_STEAL_CAP").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(3).min(4);
        let verify_steal_min_m = std::env::var("PYM_VERIFY_STEAL_MIN_M").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(2).max(1);
        let will_use_roofline_split = if tp2_mode && !exact_fp32 && !disable_roofline_split {
            let ne_all = model.cfg.moe.n_experts as usize;
            let mut per_slot = 0usize;
            for l in 0..nl {
                let lw = &model.layers[l];
                per_slot += (0..3)
                    .map(|m| model.set.expert_data(lw.experts.refs[m], 0).map(|s| s.len().div_ceil(256) * 256).unwrap_or(0))
                    .sum::<usize>();
            }
            let total_exp = per_slot.saturating_mul(ne_all);
            let mut free_sum = 0usize;
            for g in 0..2 {
                set_dev(g as i32)?;
                let mut free: usize = 0;
                let mut total: usize = 0;
                cu(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
                free_sum = free_sum.saturating_add(free);
            }
            total_exp > free_sum
        } else {
            false
        };
        let mut scratch = Vec::with_capacity(n_gpus);
        for d in 0..n_gpus {
            scratch.push(GpuScratch::new(d as i32, &model, max_t, max_comp, d as i32 == last_dev, tp2_mode, will_use_roofline_split, fixed_nsplit16)?);
        }

        // 2b. Auto-load optional 3-stage DSpark lossless block drafter on last_dev (before VRAM expert cache sizing)
        let dspark = if let Some(dir) = model.set.files.first().and_then(|f| f.path.parent()) {
            DsparkDrafter::try_load(dir, last_dev, &model, max_t, cfg.cpu_parts, cfg.cpu_threads_per_part, tp2_mode)?
        } else {
            None
        };

        // 3. Allocate VRAM Expert Caches using remaining free VRAM on each GPU!
        let ne = model.cfg.moe.n_experts as usize;
        let mut caches = Vec::new();
        let mut caches_tp2: Option<[Vec<LayerExpertCache>; 2]> = None;
        let mut all_resident = true;
        let mut pinned_mmap: Option<Arc<PinnedMmapGuard>> = None;
        if tp2_mode {
            let mut c_pair: [Vec<LayerExpertCache>; 2] = [Vec::with_capacity(nl), Vec::with_capacity(nl)];
            let mut per_gpu_slots = [0usize; 2];
            let mut total_exp_bytes_per_slot = 0usize;
            for l in 0..nl {
                let lw = &model.layers[l];
                let eb: usize = (0..3)
                    .map(|m| model.set.expert_data(lw.experts.refs[m], 0).unwrap().len().div_ceil(256) * 256)
                    .sum();
                total_exp_bytes_per_slot += eb;
            }
            let win_ring = model.cfg.sliding_window as usize + crate::forward::ROLLBACK_SLACK;
            let n_kv_src = (0..nl).filter(|&l| model.is_kv_source(l)).count();
            let base_non_kv_reserve = std::env::var("PYM_NON_KV_RESERVE_MB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(64) * 1024 * 1024;
            // Warm up cuBLAS and query post-warmup free VRAM on both GPUs first so Step 3 and Step 5 agree on !all_resident.
            let mut gpu_free = [0usize; 2];
            let mut gpu_kv_res = [0usize; 2];
            let mut est_slots_no_pin = 0usize;
            for g in 0..2 {
                set_dev(g as i32)?;
                if cublas_enabled() {
                    let _ = unsafe { ffi::pym_cublas_warmup() };
                }
                let mut free: usize = 0;
                let mut total: usize = 0;
                cu(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
                let per_seq_kv_bytes = nl * win_ring * hd * 2
                    + n_kv_src * (max_comp * (hd + idim) * 2 + (2 + 2 * COMP_SNAP_RING) * hd * 4)
                    + if g == 1 && dspark.is_some() { 3 * DSPARK_WIN_RING * hd * 2 + DSPARK_WIN_RING * 3 * model.dim() * 4 } else { 0 };
                let kv_reserve = cfg.max_seqs * per_seq_kv_bytes;
                gpu_free[g] = free;
                gpu_kv_res[g] = kv_reserve;
                let max_owned = (ne.saturating_sub(g) + 1) / 2;
                let est_budget = ((free.saturating_sub(kv_reserve + base_non_kv_reserve)) as f64 * cfg.vram_cache_fraction) as usize;
                let est_pl = if total_exp_bytes_per_slot > 0 { (est_budget / total_exp_bytes_per_slot).min(max_owned) } else { 0 };
                est_slots_no_pin += est_pl;
            }
            // Reserve GPU MMU page-table VRAM (~387 MB/GPU for 184 GiB host mmap) while keeping cudaHostRegister AFTER ExpertStore::build_fast.
            let pin_mmu_reserve = if est_slots_no_pin < ne && std::env::var("PYM_DISABLE_HOST_REGISTER").ok().as_deref() != Some("1") {
                std::env::var("PYM_PIN_MMU_RESERVE_MB").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(392) * 1024 * 1024
            } else {
                0
            };
            let non_kv_reserve = base_non_kv_reserve + pin_mmu_reserve;
            let layer_exp_bytes: Vec<usize> = (0..nl)
                .map(|l| {
                    let lw = &model.layers[l];
                    (0..3)
                        .map(|m| model.set.expert_data(lw.experts.refs[m], 0).unwrap().len().div_ceil(256) * 256)
                        .sum()
                })
                .collect();
            for g in 0..2 {
                set_dev(g as i32)?;
                let free = gpu_free[g];
                let kv_reserve = gpu_kv_res[g];
                let budget = ((free.saturating_sub(kv_reserve + non_kv_reserve)) as f64 * cfg.vram_cache_fraction) as usize;
                let max_owned = (ne.saturating_sub(g) + 1) / 2;
                let per_layer = if total_exp_bytes_per_slot > 0 {
                    (budget / total_exp_bytes_per_slot).min(max_owned)
                } else {
                    0
                };
                per_gpu_slots[g] = per_layer;
                // Distribute leftover VRAM budget across layers (+1 extra slot per layer) with 2 MB per-layer allocator cushion.
                let mut rem_budget = budget.saturating_sub(per_layer * total_exp_bytes_per_slot);
                let mut extra_layers = 0usize;
                let mut layer_slots = vec![per_layer; nl];
                if per_layer < max_owned {
                    for l in 0..nl {
                        let cost = layer_exp_bytes[l] + 2 * 1024 * 1024;
                        if layer_slots[l] < max_owned && rem_budget >= cost {
                            layer_slots[l] += 1;
                            rem_budget -= cost;
                            extra_layers += 1;
                        }
                    }
                }
                let total_slots: usize = layer_slots.iter().sum();
                eprintln!(
                    "[pym-gpu] TP2 GPU{g} (parity={g}): free={:.2} GB, kv_res={:.0} MB, non_kv_res={:.0} MB, expert budget={:.2} GB -> {per_layer}/{max_owned} (+1 on {extra_layers}L) experts/layer cached ({total_slots} total slots)",
                    free as f64 / 1e9,
                    kv_reserve as f64 / 1e6,
                    non_kv_reserve as f64 / 1e6,
                    budget as f64 / 1e9
                );
                for l in 0..nl {
                    c_pair[g].push(LayerExpertCache::new_parity(g as i32, &model, l, layer_slots[l], Some(g))?);
                }
            }
            if per_gpu_slots[0] + per_gpu_slots[1] < ne {
                all_resident = false;
            }
            caches_tp2 = Some(c_pair);
        } else {
            let mut slots_per_layer = vec![0usize; nl];
            for g in 0..n_gpus {
                set_dev(g as i32)?;
                let mut free: usize = 0;
                let mut total: usize = 0;
                cu(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
                // Reserve headroom for KV caches (max_seqs * 96 MB) + CUDA workspace
                let kv_reserve = cfg.max_seqs * 96 * 1024 * 1024;
                let budget = ((free.saturating_sub(kv_reserve)) as f64 * cfg.vram_cache_fraction) as usize;
                let my_layers: Vec<usize> = (0..nl).filter(|&l| dev_of(l) == g as i32).collect();
                if !my_layers.is_empty() {
                    let mut total_exp_bytes_per_slot = 0usize;
                    for &l in &my_layers {
                        let lw = &model.layers[l];
                        let eb: usize = (0..3)
                            .map(|m| model.set.expert_data(lw.experts.refs[m], 0).unwrap().len().div_ceil(256) * 256)
                            .sum();
                        total_exp_bytes_per_slot += eb;
                    }
                    let per_layer = if total_exp_bytes_per_slot > 0 {
                        (budget / total_exp_bytes_per_slot).min(ne)
                    } else {
                        0
                    };
                    for &l in &my_layers {
                        slots_per_layer[l] = per_layer;
                    }
                    eprintln!(
                        "[pym-gpu] GPU{g}: free={:.2} GB, expert budget={:.2} GB -> {per_layer}/{ne} experts/layer cached ({} total slots)",
                        free as f64 / 1e9,
                        budget as f64 / 1e9,
                        per_layer * my_layers.len()
                    );
                }
            }
            caches.reserve(nl);
            for l in 0..nl {
                if slots_per_layer[l] < ne {
                    all_resident = false;
                }
                caches.push(LayerExpertCache::new(dev_of(l), &model, l, slots_per_layer[l])?);
            }
        }

        // 4. Build 4-NUMA pym-cpu lane ONLY if not 100% of experts fit in VRAM
        let cpu_lane = if !all_resident {
            let mut fmts = Vec::with_capacity(nl);
            for l in &model.layers {
                let mut f = [Format::Mxfp4; 3];
                for m in 0..3 {
                    f[m] = format_from_ggml(l.experts.types[m])
                        .ok_or_else(|| format!("expert type {} has no CPU lane kernel", l.experts.types[m]))?;
                }
                fmts.push(f);
            }
            let topo = Topology::detect();
            let parts = cfg.cpu_parts.min(topo.nodes.len()).max(1);
            let tpp = cfg.cpu_threads_per_part.max(1);
            let inter = model.cfg.moe.ffn_dim as usize;
            let split = if (inter / 256) >= parts && (inter / 256) % parts == 0 {
                Split::InterBlocks
            } else {
                Split::Rows
            };
            eprintln!(
                "[pym-gpu] Building 4-NUMA pym-cpu lane for cache misses ({} NUMA nodes detected, parts={parts}, threads/part={tpp}, split={split:?})...",
                topo.nodes.len()
            );
            let t0 = std::time::Instant::now();
            let pin_handle = if tp2_mode {
                let m_clone = model.clone();
                Some(std::thread::spawn(move || {
                    let _ = set_dev(0);
                    Arc::new(PinnedMmapGuard::register_experts(m_clone, n_gpus))
                }))
            } else {
                None
            };
            let src = DirectGgufExpertSource { model: model.clone(), fmts };
            let store = Arc::new(ExpertStore::build_fast(&src, &topo, parts, split));
            let k = model.cfg.moe.n_used as usize;
            let lcfg = LaneConfig {
                threads_per_part: tpp,
                spin_iters: 400_000,
                pin: true,
                max_picks: k * MAX_TOKENS,
                swiglu_limit: Some(model.layers[0].exp_limit),
                force_scalar: false,
            };
            let lane = CpuLane::new(store, &topo, lcfg);
            if let Some(h) = pin_handle {
                pinned_mmap = Some(h.join().map_err(|_| "PinnedMmapGuard register thread panicked".to_string())?);
            }
            eprintln!("[pym-gpu] pym-cpu lane ready in {:.2}s", t0.elapsed().as_secs_f64());
            Some(lane)
        } else {
            eprintln!("[pym-gpu] 100% of experts fit in VRAM — pure GPU mode (0 CPU lane overhead)");
            None
        };

        // 5. Shared pinned host-mapped buffers
        let d = model.dim();
        let hc = model.hc();
        let k = model.cfg.moe.n_used as usize;
        let tp2_comm = if tp2_mode { Some(Tp2Comm::new(max_t * d)?) } else { None };
        let h_xfer = PinnedBuf::new(max_t * hc * d * 4)?;
        let h_pre = PinnedBuf::new(max_t * hc * 4)?;
        let h_xn = PinnedBuf::new(max_t * d * 4)?;
        let h_extra = PinnedBuf::new(max_t * d * 4)?;
        let h_eidx = PinnedBuf::new(max_t * k * 4)?;
        let h_ew = PinnedBuf::new(max_t * k * 4)?;
        let h_miss = PinnedBuf::new(max_t * 4)?;
        let h_logits = PinnedBuf::new(max_t.min(64) * model.vocab * 4)?;
        let h_pos = PinnedBuf::new((max_t * 4).max(64))?;
        let h_ncomp = PinnedBuf::new((nl * max_t * 4).max(64))?;
        let h_gpos = PinnedBuf::new((nl * max_t * 4).max(64))?;
        let h_eng_in = if let Some(eg) = &model.engram {
            let eng_in_cols = (eg.ngram - 1) * eg.heads * eg.head_dim;
            (0..eg.layers.len())
                .map(|_| PinnedBuf::new((max_t * eng_in_cols * 4).max(64)))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let src_layers = model.kv_source_list();
        let n_src_gpu0 = src_layers.iter().filter(|&&l| l < split_layer).count();
        let h_mirror = PinnedBuf::new((n_src_gpu0 * max_t * (hd + idim) * 2).max(64))?;
        let max_exp_bytes = if let Some(cp) = &caches_tp2 {
            cp[0].iter().map(|c| c.bytes_g + c.bytes_u + c.bytes_d).max().unwrap_or(1024).max(1024)
        } else {
            caches.iter().map(|c| c.bytes_g + c.bytes_u + c.bytes_d).max().unwrap_or(1024).max(1024)
        };
        let ptr_bytes = ne * std::mem::size_of::<*const u8>();
        if pinned_mmap.is_none() && tp2_mode && !all_resident {
            pinned_mmap = Some(Arc::new(PinnedMmapGuard::register_experts(model.clone(), n_gpus)));
        }
        if pinned_mmap.as_ref().map_or(false, |pm| pm.all_pinned) {
            if let Some(lane) = cpu_lane.as_ref() {
                lane.set_yield_for_stager(false);
            }
        }
        let promo_worker = PromoWorker::new(model.clone(), pinned_mmap.clone(), n_gpus, max_exp_bytes, ptr_bytes)?;
        let gpu1_launcher = if tp2_mode {
            let _ = unsafe { ffi::pym_sm() };
            Some(Gpu1Launcher::new())
        } else {
            None
        };
        let h_cold_w = [
            [PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?],
            [PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?, PinnedBuf::new(max_exp_bytes)?],
        ];
        let cold_meta_bytes = (max_t * 4).div_ceil(256) * 256 + (max_t * 4).div_ceil(16) * 16 + 32;
        let h_cold_meta = [
            [PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?],
            [PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?, PinnedBuf::new(cold_meta_bytes)?],
        ];
        let h_hit_toks = [PinnedBuf::new((max_t * k * 4).max(64))?, PinnedBuf::new((max_t * k * 4).max(64))?];
        let h_hit_ew = [PinnedBuf::new((max_t * k * 4).max(64))?, PinnedBuf::new((max_t * k * 4).max(64))?];
        let h_heavy_toks = [PinnedBuf::new((max_t * k * 4).max(64))?, PinnedBuf::new((max_t * k * 4).max(64))?];
        let h_heavy_ew = [PinnedBuf::new((max_t * k * 4).max(64))?, PinnedBuf::new((max_t * k * 4).max(64))?];
        let cold_stager = ColdStagerPool::new();
        let verify_steal_enabled = std::env::var("PYM_DISABLE_VERIFY_STEAL").ok().as_deref() != Some("1")
            && std::env::var("PYM_VERIFY_STEAL").ok().as_deref() != Some("0");
        let h_flag = PinnedBuf::new(64)?;
        unsafe { *h_flag.host_mut::<u32>() = 0 };

        let comp_slot_bytes = ((hd + idim) * 2).max(2 * hd * 4);
        let kv_bytes = 8 + src_layers.len() * comp_slot_bytes + nl * hd * 2;
        let t = &model.cfg.tokenizer;
        let info = ModelInfo {
            name: model.cfg.name.clone().unwrap_or_else(|| "pym-gpu".into()),
            vocab_size: model.vocab,
            ctx_len: cfg.ctx_len.min(model.cfg.context_length as usize),
            n_layers: nl,
            n_experts: ne,
            topk: k,
            kv_bytes_per_token: kv_bytes,
            replay_window: 128,
            max_seqs: cfg.max_seqs,
            max_window: cfg.max_window,
            bos: Some(t.bos),
            eos: vec![t.eos],
        };
        if tp2_mode {
            for g in 0..2 {
                if set_dev(g as i32).is_ok() {
                    let (mut f, mut tot) = (0usize, 0usize);
                    if unsafe { cudaMemGetInfo(&mut f, &mut tot) } == 0 {
                        eprintln!("[pym-gpu] Post-init GPU{g} free VRAM: {:.0} MB / {:.0} MB", f as f64 / 1e6, tot as f64 / 1e6);
                    }
                }
            }
        }

        Ok(GpuBackend {
            model,
            info,
            devices,
            split_layer,
            tp2_mode,
            promo_worker,
            gpu1_launcher,
            layers,
            caches,
            layers_tp2,
            caches_tp2,
            scratch,
            out_norm,
            head,
            out_norm_tp2,
            head_tp2,
            cs_head_tp2,
            tp2_comm,
            h_xfer,
            h_pre,
            h_xn,
            h_extra,
            h_eidx,
            h_ew,
            h_miss,
            h_logits,
            h_pos,
            h_ncomp,
            h_gpos,
            h_eng_in,
            h_mirror,
            h_flag,
            flag_seq: 0,
            dspark,
            cpu_lane,
            h_cold_w,
            h_cold_meta,
            h_hit_toks,
            h_hit_ew,
            h_heavy_toks,
            h_heavy_ew,
            cold_stager,
            pinned_mmap,
            pending_draft_promos: Vec::new(),
            promo_rr: 0,
            verify_steal_enabled,
            verify_steal_cap,
            verify_steal_min_m,
            prefill_inner_prof_done: false,
            exact_fp32,
            prefill_gpu_min_toks_override,
            disable_roofline_split,
            fixed_nsplit16,
            engram_prefetch_key: None,
            seqs: (0..cfg.max_seqs).map(|_| None).collect(),
            max_comp,
            routing_on: false,
            freeze_promotions: false,
            promo_inflight: false,
            profile: GpuProfile::default(),
        })
    }

    pub fn set_freeze_promotions(&mut self, freeze: bool) {
        self.freeze_promotions = freeze;
        if freeze {
            self.pending_draft_promos.clear();
            let _ = self.promo_worker.drain();
            for sc in &self.scratch {
                let _ = sc.promote_stream.sync();
            }
            self.promo_inflight = false;
        }
        if let Some(ref mut ds) = self.dspark {
            ds.set_freeze_promotions(freeze);
        }
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        if let Some(cp) = &self.caches_tp2 {
            let hits: u64 = cp[0].iter().chain(cp[1].iter()).map(|c| c.hits).sum();
            let misses: u64 = cp[0].iter().chain(cp[1].iter()).map(|c| c.misses).sum();
            (hits, misses)
        } else {
            let hits: u64 = self.caches.iter().map(|c| c.hits).sum();
            let misses: u64 = self.caches.iter().map(|c| c.misses).sum();
            (hits, misses)
        }
    }

    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    pub fn dspark_stats(&self) -> (u64, u64) {
        self.dspark.as_ref().map(|d| (d.draft_calls, d.draft_us)).unwrap_or((0, 0))
    }

    pub fn dspark_profile(&self) -> Option<crate::dspark::DsparkProfile> {
        self.dspark.as_ref().map(|d| d.profile)
    }

    /// Breakthrough #4 helper: compute Engram rows into pinned host RAM and async-H2D to both GPUs.
    fn prefetch_engram_tp2(&self, history: &[u32], tokens: &[u32], start: usize, run_layers: usize) -> Result<(), String> {
        let Some(eg) = &self.model.engram else {
            return Ok(());
        };
        let t = tokens.len();
        let cols = (eg.ngram - 1) * eg.heads;
        let in_w = cols * eg.head_dim;
        let pad = eg.token_map[eg.pad_id as usize] as i64;
        for (li, &el) in eg.layers.iter().enumerate() {
            let el_u = el as usize;
            if el_u < run_layers && li < self.scratch[0].eng_in.len() {
                let dst = unsafe { std::slice::from_raw_parts_mut(self.h_eng_in[li].host_mut::<f32>(), t * in_w) };
                let fill_slice = |i0: usize, chunk_dst: &mut [f32]| {
                    let cnt = chunk_dst.len() / in_w;
                    let mut toks_buf = vec![0i64; eg.ngram];
                    for ii in 0..cnt {
                        let i = i0 + ii;
                        let p = start + i;
                        let mut blocked = false;
                        for (shift, tk) in toks_buf.iter_mut().enumerate() {
                            blocked |= p < shift;
                            if blocked {
                                *tk = pad;
                            } else {
                                let idx = p - shift;
                                let raw_tok = if idx >= start && idx - start < t {
                                    tokens[idx - start]
                                } else {
                                    history[idx]
                                };
                                *tk = eg.token_map[raw_tok as usize] as i64;
                            }
                        }
                        let mut rolling = toks_buf[0].wrapping_mul(eg.multipliers[li * eg.ngram]);
                        for ng in 1..eg.ngram {
                            rolling ^= toks_buf[ng].wrapping_mul(eg.multipliers[li * eg.ngram + ng]);
                            for hh in 0..eg.heads {
                                let col = (ng - 1) * eg.heads + hh;
                                let id = rolling.rem_euclid(eg.primes[li * cols + col]) + eg.offsets[li * cols + col];
                                eg.table.row_into(
                                    id as usize,
                                    &mut chunk_dst[(ii * cols + col) * eg.head_dim..(ii * cols + col + 1) * eg.head_dim],
                                );
                            }
                        }
                    }
                };
                if t >= 32 {
                    let nth = (t / 32).clamp(1, 32);
                    let chunk_t = t.div_ceil(nth);
                    std::thread::scope(|s| {
                        for (ci, chunk_dst) in dst.chunks_mut(chunk_t * in_w).enumerate() {
                            let i0 = ci * chunk_t;
                            s.spawn(move || fill_slice(i0, chunk_dst));
                        }
                    });
                } else {
                    fill_slice(0, dst);
                }
                for g in 0..2 {
                    set_dev(g as i32)?;
                    let sc = &self.scratch[g];
                    cu(unsafe { cudaMemcpyAsync(sc.eng_in[li].ptr as *mut c_void, self.h_eng_in[li].host_ptr(), t * in_w * 4, CUDA_MEMCPY_H2D, sc.copy_stream.raw) }, "tp2 eng_in H2D")?;
                    cu(unsafe { cudaEventRecord(sc.ev_eng_ready[li].raw, sc.copy_stream.raw) }, "tp2 eng_in ev_ready")?;
                }
            }
        }
        Ok(())
    }

    pub fn draft_dspark(&mut self, seq: SeqId, next_tok: u32) -> Result<Option<[u32; DSPARK_BLOCK]>, String> {
        let (pos_p, start_pos) = match self.seqs.get(seq as usize).and_then(|s| s.as_ref()) {
            Some(st) if st.len > 0 => (st.len - 1, st.len),
            _ => return Ok(None),
        };
        // Breakthrough #2: Idle-Draft-Window GPU0 VRAM promotions while GPU1 runs DSpark (~10 ms free window on GPU0!)
        if self.tp2_mode && !self.freeze_promotions && !self.pending_draft_promos.is_empty() {
            let mut cands = std::mem::take(&mut self.pending_draft_promos);
            cands.sort_unstable_by(|a, b| b.2.total_cmp(&a.2));
            if self.promo_inflight {
                self.promo_worker.drain()?;
                self.scratch[0].promote_stream.sync()?;
                self.promo_inflight = false;
            }
            let mut slot_idx = 0usize;
            if let Some(cp) = self.caches_tp2.as_mut() {
                for (l, e, _score) in cands {
                    if slot_idx >= PROMO_SLOTS_PER_GPU {
                        break;
                    }
                    if cp[0][l].expert_slot[e].is_some() {
                        continue;
                    }
                    if let Some(plan) = cp[0][l].plan_promote_existing(e) {
                        let sc0 = &self.scratch[0];
                        set_dev(0)?;
                        cu(unsafe { cudaEventRecord(sc0.ev_promo[slot_idx].raw, sc0.stream.raw) }, "draft record ev_promo")?;
                        self.promo_worker.submit(PromoJob {
                            plan,
                            stage_idx: slot_idx,
                            promote_stream: sc0.promote_stream.raw,
                            ev_moe_done: sc0.ev_promo[slot_idx].raw,
                        });
                        self.promo_inflight = true;
                        slot_idx += 1;
                        self.profile.promotions += 1;
                    }
                }
            }
        } else {
            self.pending_draft_promos.clear();
        }
        let (Some(ds), Some(st)) = (self.dspark.as_mut(), self.seqs[seq as usize].as_mut()) else {
            return Ok(None);
        };
        let Some(dwin) = st.dspark_win.as_mut() else {
            return Ok(None);
        };
        ds.flush_pending_ingest(dwin)?;
        if let Some(lane) = self.cpu_lane.as_ref() {
            lane.set_park_hint(true);
        }
        let main_head = if self.tp2_mode {
            let ht = self.head_tp2.as_ref().unwrap();
            let sc0 = &self.scratch[0];
            let sc1 = &self.scratch[1];
            MainHead::Tp2(Tp2HeadCtx {
                head0: &ht[0],
                head1: &ht[1],
                stream0: &sc0.stream,
                sc0_xn: &sc0.xn,
                sc0_xq: &sc0.xq,
                sc0_xd: &sc0.xd,
                sc0_logits: sc0.logits.as_ref().unwrap(),
                sc1_logits: sc1.logits.as_ref().unwrap(),
                h_xfer: &self.h_xfer,
                h_logits: &self.h_logits,
            })
        } else {
            MainHead::Single(self.head.as_ref().unwrap())
        };
        let res = ds.draft_block(&self.model, main_head, dwin, next_tok, pos_p);
        if res.is_err() {
            let _ = ds.sync_ingest();
        }
        if let Some(lane) = self.cpu_lane.as_ref() {
            lane.set_park_hint(false);
        }
        let drafted = res?;
        // Breakthrough #4: Async Engram Pre-Materialization for the upcoming [next_tok, d0..d4] verify window
        if self.tp2_mode && self.model.engram.is_some() {
            let verify_toks = vec![next_tok, drafted[0], drafted[1], drafted[2], drafted[3], drafted[4]];
            if let Some(st_ref) = self.seqs[seq as usize].as_ref() {
                if start_pos <= st_ref.tokens.len() && verify_toks.len() <= self.scratch[0].max_t {
                    self.prefetch_engram_tp2(&st_ref.tokens, &verify_toks, start_pos, self.model.n_layers())?;
                    self.engram_prefetch_key = Some((seq, start_pos, verify_toks));
                }
            }
        }
        Ok(Some(drafted))
    }

    fn new_seq_state(&self) -> Result<GpuSeqState, String> {
        let nl = self.model.n_layers();
        let hd = self.model.head_dim();
        let idim = (self.model.cfg.indexer.key_length as usize).max(128);
        let win_ring = self.model.cfg.sliding_window as usize + crate::forward::ROLLBACK_SLACK;
        let n_gpus = self.devices.len();
        let (win, comp, win_tp2, comp_tp2) = if self.tp2_mode {
            let mut w_pair: [Vec<DevBuf>; 2] = [Vec::with_capacity(nl), Vec::with_capacity(nl)];
            let mut c_pair: [Vec<Option<GpuCompState>>; 2] = [Vec::with_capacity(nl), Vec::with_capacity(nl)];
            for g in 0..2 {
                let dev = g as i32;
                let s = self.scratch[g].stream.raw;
                for l in 0..nl {
                    w_pair[g].push(DevBuf::alloc(dev, win_ring * hd * 2)?);
                    if self.model.is_kv_source(l) {
                        let ratio = self.model.ratio(l).max(1);
                        let st_kv = DevBuf::alloc(dev, hd * 4)?;
                        let st_sc = DevBuf::alloc(dev, hd * 4)?;
                        let snap_kv = DevBuf::alloc(dev, COMP_SNAP_RING * hd * 4)?;
                        let snap_sc = DevBuf::alloc(dev, COMP_SNAP_RING * hd * 4)?;
                        st_kv.zero(s)?;
                        st_sc.zero(s)?;
                        snap_kv.zero(s)?;
                        snap_sc.zero(s)?;
                        c_pair[g].push(Some(GpuCompState {
                            dev,
                            ratio,
                            n: 0,
                            lat: DevBuf::alloc(dev, self.max_comp * hd * 2)?,
                            idx: DevBuf::alloc(dev, self.max_comp * idim * 2)?,
                            st_kv,
                            st_sc,
                            snap_kv,
                            snap_sc,
                            mirror_lat: None,
                            mirror_idx: None,
                        }));
                    } else {
                        c_pair[g].push(None);
                    }
                }
            }
            (Vec::new(), Vec::new(), Some(w_pair), Some(c_pair))
        } else {
            let mut win = Vec::with_capacity(nl);
            let mut comp = Vec::with_capacity(nl);
            for l in 0..nl {
                let dev = self.layers[l].dev;
                win.push(DevBuf::alloc(dev, win_ring * hd * 2)?);
                if self.model.is_kv_source(l) {
                    let ratio = self.model.ratio(l).max(1);
                    let need_mirror = n_gpus >= 2 && dev == 0;
                    let (mirror_lat, mirror_idx) = if need_mirror {
                        (Some(DevBuf::alloc(1, self.max_comp * hd * 2)?), Some(DevBuf::alloc(1, self.max_comp * idim * 2)?))
                    } else {
                        (None, None)
                    };
                    let st_kv = DevBuf::alloc(dev, hd * 4)?;
                    let st_sc = DevBuf::alloc(dev, hd * 4)?;
                    let snap_kv = DevBuf::alloc(dev, COMP_SNAP_RING * hd * 4)?;
                    let snap_sc = DevBuf::alloc(dev, COMP_SNAP_RING * hd * 4)?;
                    let s = self.scratch[dev as usize].stream.raw;
                    st_kv.zero(s)?;
                    st_sc.zero(s)?;
                    snap_kv.zero(s)?;
                    snap_sc.zero(s)?;
                    comp.push(Some(GpuCompState {
                        dev,
                        ratio,
                        n: 0,
                        lat: DevBuf::alloc(dev, self.max_comp * hd * 2)?,
                        idx: DevBuf::alloc(dev, self.max_comp * idim * 2)?,
                        st_kv,
                        st_sc,
                        snap_kv,
                        snap_sc,
                        mirror_lat,
                        mirror_idx,
                    }));
                } else {
                    comp.push(None);
                }
            }
            (win, comp, None, None)
        };
        let dspark_win = match &self.dspark {
            Some(ds) => Some(ds.alloc_seq_win()?),
            None => None,
        };
        Ok(GpuSeqState { len: 0, tokens: Vec::new(), win_ring, win_valid_streak: 0, last_even_snap_valid: true, win, comp, win_tp2, comp_tp2, dspark_win })
    }

    fn run_chunk(&mut self, seq: SeqId, tokens: &[u32], start: usize, all_logits: bool, want_logits: bool, max_layer: usize) -> Result<(Vec<f32>, usize, Vec<u16>), String> {
        if self.tp2_mode {
            return self.run_chunk_tp2(seq, tokens, start, all_logits, want_logits, max_layer);
        }
        let t = tokens.len();
        let d = self.model.dim();
        let hc = self.model.hc();
        let nh = self.model.cfg.n_heads as usize;
        let hd = self.model.head_dim();
        let nl = self.model.n_layers();
        let run_layers = max_layer.min(nl);
        let k = self.model.cfg.moe.n_used as usize;
        let ne = self.model.cfg.moe.n_experts as usize;
        let inter = self.model.cfg.moe.ffn_dim as usize;
        let sh_inter = self.model.layers[0].shared[0].rows;
        let eps = self.model.cfg.rms_eps;
        let hc_eps = self.model.cfg.hyper.epsilon;
        let sinkhorn_iters = self.model.cfg.hyper.sinkhorn_iterations as c_int;
        let o_groups = self.model.cfg.o_groups as usize;
        let o_lora = self.model.cfg.o_lora_rank as usize;
        let win_size = self.model.cfg.sliding_window as c_int;

        let mut st = self.seqs[seq as usize].take().ok_or_else(|| format!("no such lane {seq}"))?;
        let res = (|| -> Result<(Vec<f32>, usize, Vec<u16>), String> {
            // 1. Update token history & build initial hc-replicated embedding in pinned host RAM
            for (i, &tk) in tokens.iter().enumerate() {
                if tk as usize >= self.model.vocab {
                    return Err(format!("token {tk} out of vocab {}", self.model.vocab));
                }
                if start + i < st.tokens.len() {
                    st.tokens[start + i] = tk;
                } else {
                    st.tokens.push(tk);
                }
            }
            unsafe {
                let dst = std::slice::from_raw_parts_mut(self.h_xfer.host_mut::<f32>(), t * hc * d);
                for (i, &tk) in tokens.iter().enumerate() {
                    let row = self.model.embed.row(tk as usize);
                    for c in 0..hc {
                        dst[(i * hc + c) * d..(i * hc + c + 1) * d].copy_from_slice(&row);
                    }
                }
                let pm = std::slice::from_raw_parts_mut(self.h_pre.host_mut::<f32>(), t * hc);
                pm.fill(0.0);
                for i in 0..t {
                    pm[i * hc] = 1.0;
                }
            }

            unsafe {
                let pp = self.h_pos.host_mut::<c_int>();
                for i in 0..t {
                    *pp.add(i) = (start + i) as c_int;
                }
            }

            // Upload initial h, pre_mix, and pos to GPU 0 (100% pinned async DMA)
            let mut cur_dev: i32 = 0;
            set_dev(0)?;
            {
                let sc = &self.scratch[0];
                cu(unsafe { cudaMemcpyAsync(sc.h_a.ptr as *mut c_void, self.h_xfer.host_ptr(), t * hc * d * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "embed H2D")?;
                cu(unsafe { cudaMemcpyAsync(sc.pre_a.ptr as *mut c_void, self.h_pre.host_ptr(), t * hc * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "pre H2D")?;
                cu(unsafe { cudaMemcpyAsync(sc.pos.ptr as *mut c_void, self.h_pos.host_ptr(), t * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "pos H2D")?;
            }
            if self.devices.len() >= 2 {
                set_dev(1)?;
                let sc1 = &self.scratch[1];
                cu(unsafe { cudaMemcpyAsync(sc1.pos.ptr as *mut c_void, self.h_pos.host_ptr(), t * 4, CUDA_MEMCPY_H2D, sc1.stream.raw) }, "pos1 H2D")?;
                set_dev(0)?;
            }

            // Pre-Layer-0 Engram prefetch: compute Engram rows into pinned host RAM & async H2D on copy_stream!
            if let Some(eg) = &self.model.engram {
                let cols = (eg.ngram - 1) * eg.heads;
                let in_w = cols * eg.head_dim;
                let pad = eg.token_map[eg.pad_id as usize] as i64;
                let sc0 = &self.scratch[0];
                let mut toks_buf = vec![0i64; eg.ngram];
                for (li, &el) in eg.layers.iter().enumerate() {
                    let el_u = el as usize;
                    if el_u < run_layers && self.layers[el_u].dev == 0 && li < sc0.eng_in.len() {
                        let dst = unsafe { std::slice::from_raw_parts_mut(self.h_eng_in[li].host_mut::<f32>(), t * in_w) };
                        for i in 0..t {
                            let p = start + i;
                            let mut blocked = false;
                            for (shift, tk) in toks_buf.iter_mut().enumerate() {
                                blocked |= p < shift;
                                *tk = if blocked { pad } else { eg.token_map[st.tokens[p - shift] as usize] as i64 };
                            }
                            let mut rolling = toks_buf[0].wrapping_mul(eg.multipliers[li * eg.ngram]);
                            for ng in 1..eg.ngram {
                                rolling ^= toks_buf[ng].wrapping_mul(eg.multipliers[li * eg.ngram + ng]);
                                for hh in 0..eg.heads {
                                    let col = (ng - 1) * eg.heads + hh;
                                    let id = rolling.rem_euclid(eg.primes[li * cols + col]) + eg.offsets[li * cols + col];
                                    let r = eg.table.row(id as usize);
                                    dst[(i * cols + col) * eg.head_dim..(i * cols + col + 1) * eg.head_dim].copy_from_slice(&r);
                                }
                            }
                        }
                        cu(unsafe { cudaMemcpyAsync(sc0.eng_in[li].ptr as *mut c_void, self.h_eng_in[li].host_ptr(), t * in_w * 4, CUDA_MEMCPY_H2D, sc0.copy_stream.raw) }, "eng_in prefetch H2D")?;
                        cu(unsafe { cudaEventRecord(sc0.ev_eng_ready[li].raw, sc0.copy_stream.raw) }, "eng_in ev_ready")?;
                    }
                }
            }

            let mut shared_comp_layer: Option<usize> = None;
            let mut has_cidx = false;
            let mut has_cand_pool = false;
            let mut cand_k_used: usize = 0;
            let mut pending_mirrors: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
            let mut mirror_off: usize = 0;
            let max_t = self.scratch[0].max_t;
            // Ensure any previous step's background promotions completed before reusing staging buffers
            if self.promo_inflight {
                self.promo_worker.drain()?;
                for sc_p in &self.scratch {
                    sc_p.promote_stream.sync()?;
                }
                self.promo_inflight = false;
            }
            let is_prefill = !all_logits;
            let mut promos_total_on_dev = [0usize; 2];
            let mut promos_slot_on_dev = [0usize; 2];
            let is_decode = t == 1;
            let is_verify = t > 1 && all_logits;
            if is_decode {
                self.profile.steps += 1;
            } else if is_verify {
                self.profile.v_steps += 1;
            }
            let mut routing = if self.routing_on { vec![0u16; t * nl * k] } else { vec![] };
            let mut all_picked = Vec::with_capacity(t * k);
            let mut miss_picks: Vec<LanePick> = Vec::with_capacity(t * k);
            set_dev(0)?;

            for l in 0..run_layers {
                let t_layer0 = std::time::Instant::now();
                let dev = self.layers[l].dev;
                // Cross-GPU activation handoff at split_layer (~10 us via pinned host RAM!) + deferred mirror flush
                if dev != cur_dev {
                    let t_h0 = std::time::Instant::now();
                    let prev_sc = &self.scratch[cur_dev as usize];
                    cu(unsafe { cudaMemcpyAsync(self.h_xfer.host_mut(), prev_sc.h_a.as_ptr(), t * hc * d * 4, CUDA_MEMCPY_D2H, prev_sc.stream.raw) }, "handoff h D2H")?;
                    cu(unsafe { cudaMemcpyAsync(self.h_pre.host_mut(), prev_sc.pre_a.as_ptr(), t * hc * 4, CUDA_MEMCPY_D2H, prev_sc.stream.raw) }, "handoff pre D2H")?;
                    prev_sc.stream.sync()?;
                    if !pending_mirrors.is_empty() {
                        prev_sc.copy_stream.sync()?;
                    }

                    cur_dev = dev;
                    set_dev(cur_dev)?;
                    let next_sc = &self.scratch[cur_dev as usize];
                    cu(unsafe { cudaMemcpyAsync(next_sc.h_a.ptr as *mut c_void, self.h_xfer.host_ptr(), t * hc * d * 4, CUDA_MEMCPY_H2D, next_sc.stream.raw) }, "handoff h H2D")?;
                    cu(unsafe { cudaMemcpyAsync(next_sc.pre_a.ptr as *mut c_void, self.h_pre.host_ptr(), t * hc * 4, CUDA_MEMCPY_H2D, next_sc.stream.raw) }, "handoff pre H2D")?;
                    if !pending_mirrors.is_empty() {
                        let idim = (self.model.cfg.indexer.key_length as usize).max(128);
                        for &(ml, old_n, added, lat_off, idx_off) in &pending_mirrors {
                            if let Some(cs) = st.comp[ml].as_ref() {
                                if let (Some(mlat), Some(midx)) = (&cs.mirror_lat, &cs.mirror_idx) {
                                    let lat_bytes = added * hd * 2;
                                    let idx_bytes = added * idim * 2;
                                    cu(unsafe { cudaMemcpyAsync(mlat.ptr.add(old_n * hd * 2) as *mut c_void, self.h_mirror.host_ptr::<u8>().add(lat_off) as *const c_void, lat_bytes, CUDA_MEMCPY_H2D, next_sc.stream.raw) }, "mirror lat H2D")?;
                                    cu(unsafe { cudaMemcpyAsync(midx.ptr.add(old_n * idim * 2) as *mut c_void, self.h_mirror.host_ptr::<u8>().add(idx_off) as *const c_void, idx_bytes, CUDA_MEMCPY_H2D, next_sc.stream.raw) }, "mirror idx H2D")?;
                                }
                            }
                        }
                        pending_mirrors.clear();
                        mirror_off = 0;
                    }
                    let h_us = t_h0.elapsed().as_micros() as u64;
                    if is_decode {
                        self.profile.handoff_us += h_us;
                    } else if is_verify {
                        self.profile.v_handoff_us += h_us;
                    }
                }
                let sc = &self.scratch[dev as usize];
                let s = sc.stream.raw;
                let lw = &self.layers[l];

                // ---- Engram (layers 1 & 14, prefetched pre-Layer-0 on GPU0 copy_stream)
                if let (Some(eg), Some(ew)) = (&self.model.engram, &lw.engram) {
                    if let Some(li) = eg.layers.iter().position(|&x| x as usize == l) {
                        let cols = (eg.ngram - 1) * eg.heads;
                        let in_w = cols * eg.head_dim;
                        if dev == 0 && li < sc.eng_in.len() {
                            cu(unsafe { cudaStreamWaitEvent(s, sc.ev_eng_ready[li].raw, 0) }, "wait eng_ready")?;
                            let eng_buf = &sc.eng_in[li];
                            if !ew.kv.is_float {
                                check(unsafe { ffi::pym_quant_act(eng_buf.as_ptr(), sc.eng_q.as_mut_ptr(), sc.eng_d.as_mut_ptr(), in_w as c_int, t as c_int, in_w as i64, s) })
                                    .map_err(|e| format!("eng quant_act: {}", e.0))?;
                            }
                            ew.kv.mul(eng_buf.as_ptr(), sc.eng_q.as_ptr(), sc.eng_d.as_ptr(), sc.eng_kv.as_mut_ptr(), t, s)?;
                            let kvw = (hc + 1) * d;
                            check(unsafe {
                                ffi::pym_engram_gate_strided(
                                    sc.h_a.as_mut_ptr::<f32>(),
                                    sc.eng_kv.as_ptr::<f32>(),
                                    sc.eng_kv.as_ptr::<f32>().add(hc * d),
                                    kvw as i64,
                                    ew.gate.as_ptr(),
                                    sc.ones_hcd.as_ptr(),
                                    std::ptr::null(),
                                    std::ptr::null_mut(),
                                    d as c_int,
                                    hc as c_int,
                                    eps,
                                    1e-6,
                                    t as c_int,
                                    s,
                                )
                            })
                            .map_err(|e| format!("engram_gate_strided: {}", e.0))?;
                        }
                    }
                }

                // ---- DSpark main_cat capture on last 3 layers (layers 37, 38, 39 on last_dev)
                if nl >= 3 && l >= nl - 3 {
                    if let Some(ds) = &self.dspark {
                        if dev == ds.dev {
                            let slot = l - (nl - 3);
                            check(unsafe {
                                ffi::pym_mean4(
                                    sc.h_a.as_ptr(),
                                    ds.main_cat.as_mut_ptr(),
                                    d as c_int,
                                    (3 * d) as c_int,
                                    (slot * d) as c_int,
                                    t as c_int,
                                    s,
                                )
                            })
                            .map_err(|e| format!("L{l} dspark mean4: {}", e.0))?;
                        }
                    }
                }

                // ---- HC Attn Pre (fused mixes + Sinkhorn + collapse + RMSNorm + int8 quant)
                check(unsafe { ffi::pym_hc_mixes_wt(sc.h_a.as_ptr(), lw.hc_attn.fnm.as_ptr(), lw.hc_attn.fnm_wt, sc.mixes.as_mut_ptr(), d as c_int, 24, eps, t as c_int, s) })
                    .map_err(|e| format!("L{l} hc_mixes attn: {}", e.0))?;
                check(unsafe {
                    ffi::pym_hc_pre(
                        sc.h_a.as_ptr(),
                        sc.mixes.as_ptr(),
                        lw.hc_attn.scale.as_ptr(),
                        lw.hc_attn.base.as_ptr(),
                        lw.attn_norm.as_ptr(),
                        sc.post.as_mut_ptr(),
                        sc.comb.as_mut_ptr(),
                        sc.xn.as_mut_ptr(),
                        sc.xq.as_mut_ptr(),
                        sc.xd.as_mut_ptr(),
                        d as c_int,
                        eps,
                        hc_eps,
                        sinkhorn_iters,
                        0,
                        sc.pre_a.as_ptr(),
                        sc.pre_b.as_mut_ptr(),
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} hc_pre attn: {}", e.0))?;

                // ---- Attention Q, KV
                let ratio = self.model.ratio(l);
                let inv_freq = if ratio > 0 { sc.inv_freq_comp.as_ptr::<f64>() } else { sc.inv_freq_swa.as_ptr::<f64>() };
                let q_lora = lw.wq_a.rows;
                lw.wq_a.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.qr_raw.as_mut_ptr(), t, s)?;
                check(unsafe {
                    ffi::pym_rmsnorm(
                        sc.qr_raw.as_ptr(),
                        lw.q_norm.as_ptr(),
                        sc.qr.as_mut_ptr(),
                        sc.qr_q.as_mut_ptr(),
                        sc.qr_d.as_mut_ptr(),
                        q_lora as c_int,
                        eps,
                        q_lora as i64,
                        q_lora as i64,
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} q_norm: {}", e.0))?;
                lw.wq_b.mul(sc.qr.as_ptr(), sc.qr_q.as_ptr(), sc.qr_d.as_ptr(), sc.q_raw.as_mut_ptr(), t, s)?;
                check(unsafe { ffi::pym_q_post(sc.q_raw.as_ptr(), sc.q_fp16.as_mut_ptr(), sc.pos.as_ptr(), inv_freq, nh as c_int, t as c_int, s) })
                    .map_err(|e| format!("L{l} q_post: {}", e.0))?;

                lw.wkv.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.kv_raw.as_mut_ptr(), t, s)?;
                check(unsafe {
                    ffi::pym_kv_post(
                        sc.kv_raw.as_ptr(),
                        lw.kv_norm.as_ptr(),
                        st.win[l].as_mut_ptr(),
                        sc.pos.as_ptr(),
                        inv_freq,
                        eps,
                        st.win_ring as c_int,
                        0,
                        0,
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} kv_post: {}", e.0))?;

                // ---- Compressor (kv source layers)
                if ratio > 0 && self.model.is_kv_source(l) {
                    let cw = lw.comp.as_ref().unwrap();
                    cw.wkv.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.comp_kv.as_mut_ptr(), t, s)?;
                    if let Some(wg) = &cw.wgate {
                        wg.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.comp_sc.as_mut_ptr(), t, s)?;
                    }
                    let cs = st.comp[l].as_mut().unwrap();
                    let old_n = cs.n;
                    if ratio == 2 {
                        check(unsafe {
                            ffi::pym_comp_snap_even(
                                sc.comp_kv.as_ptr(),
                                if cw.wgate.is_some() { sc.comp_sc.as_ptr() } else { std::ptr::null() },
                                cs.snap_kv.as_mut_ptr(),
                                if cw.wgate.is_some() { cs.snap_sc.as_mut_ptr() } else { std::ptr::null_mut() },
                                start as c_int,
                                t as c_int,
                                hd as c_int,
                                COMP_SNAP_RING as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} comp_snap_even: {}", e.0))?;
                    }
                    check(unsafe {
                        ffi::pym_comp_decode(
                            sc.comp_kv.as_ptr(),
                            sc.comp_sc.as_ptr(),
                            cs.st_kv.as_mut_ptr(),
                            cs.st_sc.as_mut_ptr(),
                            cw.norm.as_ptr(),
                            inv_freq,
                            cs.lat.as_mut_ptr(),
                            sc.lat_pre.as_mut_ptr(),
                            sc.pos.as_ptr(),
                            t as c_int,
                            ratio as c_int,
                            eps,
                            0,
                            s,
                        )
                    })
                    .map_err(|e| format!("L{l} comp_decode: {}", e.0))?;
                    let new_n = (start + t) / ratio;
                    let added = new_n.saturating_sub(old_n);
                    if added > 0 {
                        if let Some(iw) = &lw.idx {
                            if let (Some(wk), Some(kn)) = (&iw.wk, &iw.k_norm) {
                                // Gather completed lat_pre rows (positions where (p+1)%ratio==0) into dead sc.kv_raw (zero aliasing)
                                let h_nc = unsafe { self.h_gpos.host_mut::<c_int>().add(l * max_t) };
                                let mut row_idx = 0usize;
                                for i in 0..t {
                                    let p = start + i;
                                    if (p + 1) % ratio == 0 && p / ratio >= old_n {
                                        let g = p / ratio;
                                        unsafe { *h_nc.add(row_idx) = (g * ratio) as c_int; }
                                        row_idx += 1;
                                    }
                                }
                                check(unsafe {
                                    ffi::pym_comp_compact_lat(
                                        sc.lat_pre.as_ptr(),
                                        sc.kv_raw.as_mut_ptr(),
                                        start as c_int,
                                        t as c_int,
                                        ratio as c_int,
                                        old_n as c_int,
                                        hd as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("L{l} comp_compact_lat: {}", e.0))?;
                                if !wk.is_float {
                                    check(unsafe { ffi::pym_quant_act(sc.kv_raw.as_ptr(), sc.xq.as_mut_ptr(), sc.xd.as_mut_ptr(), hd as c_int, added as c_int, hd as i64, s) })
                                        .map_err(|e| format!("L{l} wk quant: {}", e.0))?;
                                }
                                wk.mul(sc.kv_raw.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.idx_k_raw.as_mut_ptr(), added, s)?;
                                cu(unsafe { cudaMemcpyAsync(sc.ncomp.ptr as *mut c_void, h_nc as *const c_void, added * 4, CUDA_MEMCPY_H2D, s) }, "gpos H2D")?;
                                check(unsafe {
                                    ffi::pym_idx_k_post(
                                        sc.idx_k_raw.as_ptr(),
                                        kn.as_ptr(),
                                        sc.ncomp.as_ptr(),
                                        inv_freq,
                                        cs.idx.as_mut_ptr(),
                                        old_n as c_int,
                                        eps,
                                        0,
                                        added as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("L{l} idx_k_post: {}", e.0))?;
                            }
                        }
                        // Deferred zero-sync mirror D2H on copy_stream; flushed to GPU1 at split_layer handoff!
                        if cs.mirror_lat.is_some() && cs.mirror_idx.is_some() {
                            let idim = (self.model.cfg.indexer.key_length as usize).max(128);
                            let lat_bytes = added * hd * 2;
                            let idx_bytes = added * idim * 2;
                            let lat_off = mirror_off;
                            let idx_off = mirror_off + lat_bytes;
                            cu(unsafe { cudaEventRecord(sc.ev_mirror_kv_ready.raw, s) }, "record ev_mirror_kv")?;
                            cu(unsafe { cudaStreamWaitEvent(sc.copy_stream.raw, sc.ev_mirror_kv_ready.raw, 0) }, "wait ev_mirror_kv")?;
                            cu(
                                unsafe {
                                    cudaMemcpyAsync(
                                        self.h_mirror.host_mut::<u8>().add(lat_off) as *mut c_void,
                                        cs.lat.ptr.add(old_n * hd * 2) as *const c_void,
                                        lat_bytes,
                                        CUDA_MEMCPY_D2H,
                                        sc.copy_stream.raw,
                                    )
                                },
                                "mirror lat D2H",
                            )?;
                            cu(
                                unsafe {
                                    cudaMemcpyAsync(
                                        self.h_mirror.host_mut::<u8>().add(idx_off) as *mut c_void,
                                        cs.idx.ptr.add(old_n * idim * 2) as *const c_void,
                                        idx_bytes,
                                        CUDA_MEMCPY_D2H,
                                        sc.copy_stream.raw,
                                    )
                                },
                                "mirror idx D2H",
                            )?;
                            pending_mirrors.push((l, old_n, added, lat_off, idx_off));
                            mirror_off = idx_off + idx_bytes;
                        }
                        cs.n = new_n;
                    }
                    shared_comp_layer = Some(l);
                }

                // ---- Indexer (index source layers)
                let comp_ptrs: Option<(*const c_void, *const c_void, usize)> = if ratio > 0 {
                    shared_comp_layer.and_then(|cl| {
                        st.comp[cl].as_ref().map(|cs| {
                            if cs.dev == dev {
                                (cs.lat.as_ptr(), cs.idx.as_ptr(), cs.n)
                            } else {
                                (cs.mirror_lat.as_ref().unwrap().as_ptr(), cs.mirror_idx.as_ref().unwrap().as_ptr(), cs.n)
                            }
                        })
                    })
                } else {
                    None
                };

                if ratio > 0 && self.model.is_index_source(l) {
                    let iw = lw.idx.as_ref().unwrap();
                    let (_, idx_keys_ptr, nc_avail) = comp_ptrs.ok_or("indexer before kv_source")?;
                    let nc_max = ((start + t) / ratio).min(nc_avail);
                    let nhi = self.model.cfg.indexer.head_count as usize;
                    let idx_topk = self.model.cfg.indexer.top_k as usize;
                    let cand_src = self.model.cfg.indexer.candidate_source_layer as usize;
                    let ctb = self.model.cfg.indexer.candidate_top_k_blocks as usize;
                    let k_idx = idx_topk.min(1024);
                    let nblk = nc_max.div_ceil(8).max(1);
                    let k_cand = ctb.min(1024);
                    let bypass_idx = nc_max == 0
                        || (nc_max <= k_idx
                            && (l != cand_src || k_cand == 0 || nblk <= k_cand)
                            && !(cand_src < l && has_cand_pool));
                    if !bypass_idx {
                        iw.wq_b.mul(sc.qr.as_ptr(), sc.qr_q.as_ptr(), sc.qr_d.as_ptr(), sc.idx_q_raw.as_mut_ptr(), t, s)?;
                        check(unsafe { ffi::pym_idx_q_post(sc.idx_q_raw.as_ptr(), sc.idx_q_fp16.as_mut_ptr(), sc.pos.as_ptr(), inv_freq, nhi as c_int, 0, t as c_int, s) })
                            .map_err(|e| format!("L{l} idx_q_post: {}", e.0))?;
                        iw.proj.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.idx_w.as_mut_ptr(), t, s)?;

                        let h_nc = unsafe { self.h_ncomp.host_mut::<c_int>().add(l * max_t) };
                        unsafe {
                            for i in 0..t {
                                *h_nc.add(i) = (((start + i + 1) / ratio).min(nc_max)) as c_int;
                            }
                        }
                        cu(unsafe { cudaMemcpyAsync(sc.ncomp.ptr as *mut c_void, h_nc as *const c_void, t * 4, CUDA_MEMCPY_H2D, s) }, "ncomp H2D")?;

                        let ld = nc_max.max(64) as i64;
                        check(unsafe {
                            ffi::pym_idx_scores(
                                nhi as c_int,
                                sc.idx_q_fp16.as_ptr(),
                                sc.idx_w.as_ptr(),
                                idx_keys_ptr,
                                sc.ncomp.as_ptr(),
                                nc_max as c_int,
                                sc.idx_scores.as_mut_ptr(),
                                ld,
                                t as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} idx_scores: {}", e.0))?;

                        if l == cand_src {
                            if k_cand > 0 && nblk > k_cand {
                                let bld = nblk as i64;
                                check(unsafe {
                                    ffi::pym_idx_block_max(sc.idx_scores.as_ptr(), ld, sc.ncomp.as_ptr(), nc_max as c_int, sc.idx_bmax.as_mut_ptr(), bld, t as c_int, s)
                                })
                                .map_err(|e| format!("L{l} block_max: {}", e.0))?;
                                check(unsafe {
                                    ffi::pym_topk(
                                        sc.idx_bmax.as_ptr(),
                                        bld,
                                        std::ptr::null(),
                                        nblk as c_int,
                                        k_cand as c_int,
                                        sc.cand_blk.as_mut_ptr(),
                                        sc.cand_bval.as_mut_ptr(),
                                        k_cand as c_int,
                                        t as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("L{l} cand topk: {}", e.0))?;
                                has_cand_pool = true;
                                cand_k_used = k_cand;
                            } else {
                                has_cand_pool = false;
                                cand_k_used = 0;
                            }
                        } else if cand_src < l && has_cand_pool {
                            check(unsafe {
                                ffi::pym_idx_pool_mask(
                                    sc.idx_scores.as_mut_ptr(),
                                    ld,
                                    sc.cand_blk.as_ptr(),
                                    sc.cand_bval.as_ptr(),
                                    cand_k_used as c_int,
                                    nc_max as c_int,
                                    t as c_int,
                                    s,
                                )
                            })
                            .map_err(|e| format!("L{l} pool_mask: {}", e.0))?;
                        }
                        check(unsafe {
                            ffi::pym_topk(
                                sc.idx_scores.as_ptr(),
                                ld,
                                sc.ncomp.as_ptr(),
                                nc_max as c_int,
                                k_idx as c_int,
                                sc.cidx.as_mut_ptr(),
                                std::ptr::null_mut(),
                                k_idx as c_int,
                                t as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} idx topk: {}", e.0))?;
                        check(unsafe { ffi::pym_idx_sort_pos(sc.cidx.as_mut_ptr(), k_idx as c_int, k_idx as c_int, sc.ncomp.as_ptr(), 0, t as c_int, s) })
                            .map_err(|e| format!("L{l} idx sort_pos: {}", e.0))?;
                        has_cidx = true;
                    } else {
                        has_cidx = false;
                        if l == cand_src {
                            has_cand_pool = false;
                            cand_k_used = 0;
                        }
                    }
                }

                // ---- Sparse Attention + Merge
                let idx_topk = (self.model.cfg.indexer.top_k as usize).min(1024) as c_int;
                let (kv_cmp_ptr, ncomp_max) = match comp_ptrs {
                    Some((lat_p, _, nc)) if nc > 0 => (lat_p, nc as c_int),
                    _ => (std::ptr::null(), 0),
                };
                let nsplit: c_int = if self.fixed_nsplit16 {
                    if t <= 4 { 16 } else { 4 }
                } else if t <= 8 {
                    4
                } else if t < 64 {
                    2
                } else {
                    1
                };
                assert!(t <= sc.max_t, "chunk t ({t}) exceeds max_t ({})", sc.max_t);
                assert!(t * (nsplit as usize) <= sc.part_acc_slots, "t*nsplit ({}) exceeds part_acc_slots ({})", t * (nsplit as usize), sc.part_acc_slots);
                let attn_cfg = PymAttn {
                    q: sc.q_fp16.as_ptr(),
                    kv_win: st.win[l].as_ptr(),
                    kv_cmp: kv_cmp_ptr,
                    pos: sc.pos.as_ptr(),
                    cidx: if ratio > 0 && has_cidx && ncomp_max > 0 { sc.cidx.as_ptr() } else { std::ptr::null() },
                    cidx_ld: idx_topk,
                    ncidx: if ratio > 0 && has_cidx && ncomp_max > 0 { idx_topk } else { 0 },
                    ratio: if ncomp_max > 0 { ratio as c_int } else { 0 },
                    ncomp_max,
                    ring: st.win_ring as c_int,
                    win_base: 0,
                    window: win_size,
                    sink: lw.sinks.as_ptr(),
                    scale: (hd as f32).powf(-0.5),
                    nh: nh as c_int,
                    nsplit,
                    part_acc: sc.part_acc.as_mut_ptr(),
                    part_ml: sc.part_ml.as_mut_ptr(),
                };
                check(unsafe { ffi::pym_attn(&attn_cfg, t as c_int, s) }).map_err(|e| format!("L{l} attn: {}", e.0))?;
                let hpg = (nh / o_groups) as c_int;
                check(unsafe {
                    ffi::pym_attn_merge(
                        sc.part_acc.as_ptr(),
                        sc.part_ml.as_ptr(),
                        lw.sinks.as_ptr(),
                        sc.pos.as_ptr(),
                        inv_freq,
                        std::ptr::null_mut(),
                        sc.attn_q8.as_mut_ptr(),
                        sc.attn_d8.as_mut_ptr(),
                        nh as c_int,
                        nsplit,
                        hpg,
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} attn_merge: {}", e.0))?;

                // ---- Grouped wo_a (single batched launch across all o_groups and all t tokens!)
                let chunk_k = (nh / o_groups) * hd;
                let oa_dim = o_groups * o_lora;
                let mut pa = PymMv::default();
                pa.wbase = lw.wo_a.buf.as_ptr();
                pa.wstride = o_lora * lw.wo_a.row_bytes;
                pa.xq = sc.attn_q8.as_ptr();
                pa.xd = sc.attn_d8.as_ptr();
                pa.xq_ms = (t * chunk_k) as i64;
                pa.xd_ms = (t * (chunk_k / 32)) as i64;
                pa.xdiv = 1;
                pa.y = sc.oa_raw.as_mut_ptr();
                pa.y_ms = (t * o_lora) as i64;
                pa.rows = o_lora as c_int;
                pa.k = chunk_k as c_int;
                pa.nt = t as c_int;
                check(unsafe { ffi::pym_mv(lw.wo_a.fmt, EPI_NONE, &pa, o_groups as c_int, s) })
                    .map_err(|e| format!("L{l} wo_a: {}", e.0))?;
                let oa_f32 = if t == 1 {
                    check(unsafe { ffi::pym_quant_act(sc.oa_raw.as_ptr(), sc.oa_q.as_mut_ptr(), sc.oa_d.as_mut_ptr(), oa_dim as c_int, 1, oa_dim as i64, s) })
                        .map_err(|e| format!("L{l} oa quant: {}", e.0))?;
                    sc.oa_raw.as_ptr()
                } else if t >= 16 && cublas_enabled() {
                    check(unsafe { ffi::pym_transpose_groups_f32(sc.oa_raw.as_ptr(), sc.exp_ys.as_mut_ptr(), o_groups as c_int, o_lora as c_int, t as c_int, s) })
                        .map_err(|e| format!("L{l} oa transpose_groups: {}", e.0))?;
                    sc.exp_ys.as_ptr()
                } else {
                    check(unsafe { ffi::pym_quant_act_groups(sc.oa_raw.as_ptr(), sc.oa_q.as_mut_ptr(), sc.oa_d.as_mut_ptr(), o_groups as c_int, o_lora as c_int, t as c_int, s) })
                        .map_err(|e| format!("L{l} oa quant_groups: {}", e.0))?;
                    std::ptr::null()
                };
                lw.wo_b.mul(oa_f32, sc.oa_q.as_ptr(), sc.oa_d.as_ptr(), sc.sub_out.as_mut_ptr(), t, s)?;

                // ---- HC Attn Post -> h_b
                check(unsafe { ffi::pym_hc_post(sc.sub_out.as_ptr(), sc.h_a.as_ptr(), sc.post.as_ptr(), sc.comb.as_ptr(), sc.h_b.as_mut_ptr(), d as c_int, t as c_int, s) })
                    .map_err(|e| format!("L{l} hc_post attn: {}", e.0))?;

                // ---- HC FFN Pre (uses h_b, pre_b -> produces pre_a for next layer)
                check(unsafe { ffi::pym_hc_mixes_wt(sc.h_b.as_ptr(), lw.hc_ffn.fnm.as_ptr(), lw.hc_ffn.fnm_wt, sc.mixes.as_mut_ptr(), d as c_int, 24, eps, t as c_int, s) })
                    .map_err(|e| format!("L{l} hc_mixes ffn: {}", e.0))?;
                check(unsafe {
                    ffi::pym_hc_pre(
                        sc.h_b.as_ptr(),
                        sc.mixes.as_ptr(),
                        lw.hc_ffn.scale.as_ptr(),
                        lw.hc_ffn.base.as_ptr(),
                        lw.ffn_norm.as_ptr(),
                        sc.post.as_mut_ptr(),
                        sc.comb.as_mut_ptr(),
                        sc.xn.as_mut_ptr(),
                        sc.xq.as_mut_ptr(),
                        sc.xd.as_mut_ptr(),
                        d as c_int,
                        eps,
                        hc_eps,
                        sinkhorn_iters,
                        0,
                        sc.pre_b.as_ptr(),
                        sc.pre_a.as_mut_ptr(),
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} hc_pre ffn: {}", e.0))?;

                // ---- MoE Routing
                lw.gate.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.router_logits.as_mut_ptr(), t, s)?;
                check(unsafe {
                    ffi::pym_route_topk(
                        sc.router_logits.as_ptr(),
                        lw.gate_bias.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        self.model.cfg.moe.weights_scale,
                        ne as c_int,
                        k as c_int,
                        self.h_eidx.dev_mut(),
                        self.h_ew.dev_mut(),
                        self.caches[l].d_tg.as_ptr(),
                        self.caches[l].d_tu.as_ptr(),
                        self.caches[l].d_td.as_ptr(),
                        sc.og.as_mut_ptr(),
                        sc.ou.as_mut_ptr(),
                        sc.od.as_mut_ptr(),
                        self.h_miss.dev_mut(),
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("L{l} route_topk: {}", e.0))?;

                // Overlap route_topk + xn D2H on copy_stream with GPU Shared + Routed Expert execution on stream s!
                let t_rs0 = std::time::Instant::now();
                let attn_el = t_layer0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.attn_us += attn_el;
                } else if is_verify {
                    self.profile.v_attn_us += attn_el;
                }
                let need_cpu_check = self.cpu_lane.is_some() || self.routing_on;
                let mut wait_flag_val: u32 = 0;
                if need_cpu_check {
                    cu(unsafe { cudaEventRecord(sc.ev_route.raw, s) }, "record ev_route")?;
                    cu(unsafe { cudaStreamWaitEvent(sc.copy_stream.raw, sc.ev_route.raw, 0) }, "wait ev_route")?;
                    if self.cpu_lane.is_some() {
                        cu(unsafe { cudaMemcpyAsync(self.h_xn.host_mut(), sc.xn.as_ptr(), t * d * 4, CUDA_MEMCPY_D2H, sc.copy_stream.raw) }, "xn D2H")?;
                    }
                    self.flag_seq = self.flag_seq.wrapping_add(1).max(1);
                    wait_flag_val = self.flag_seq;
                    check(unsafe { ffi::pym_signal_flag(self.h_flag.dev_mut(), wait_flag_val, sc.copy_stream.raw) })
                        .map_err(|e| format!("L{l} signal_flag: {}", e.0))?;
                }
                let t_gm0 = std::time::Instant::now();

                // ---- Launch GPU Shared Expert (batched nt=t) + GPU Resident Routed Experts BEFORE syncing copy_stream (0 GPU bubble!)
                {
                    if t >= 16 && cublas_enabled() {
                        lw.shared_gate.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.sh_mid.as_mut_ptr(), t, s)?;
                        lw.shared_up.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.sh_up.as_mut_ptr(), t, s)?;
                        check(unsafe { ffi::pym_swiglu_pair_f32(sc.sh_mid.as_ptr(), sc.sh_up.as_ptr(), sc.sh_mid.as_mut_ptr(), (t * sh_inter) as c_int, lw.shared_limit, s) })
                            .map_err(|e| format!("L{l} shared swiglu f32: {}", e.0))?;
                        lw.shared_down.mul(sc.sh_mid.as_ptr(), sc.sh_mq.as_ptr(), sc.sh_md.as_ptr(), sc.sh_out.as_mut_ptr(), t, s)?;
                    } else {
                        let sh_g_ptr = lw.shared_gu_ptrs.as_ptr::<*const u8>();
                        let sh_u_ptr = unsafe { sh_g_ptr.add(1) };
                        let mut ps = PymMv::default();
                        ps.wptrs = sh_g_ptr;
                        ps.wptrs2 = sh_u_ptr;
                        ps.xq = sc.xq.as_ptr();
                        ps.xd = sc.xd.as_ptr();
                        ps.y = sc.sh_mid.as_mut_ptr();
                        ps.limit = lw.shared_limit;
                        ps.rows = sh_inter as c_int;
                        ps.k = d as c_int;
                        ps.nt = t as c_int;
                        check(unsafe { ffi::pym_mv(lw.shared_gate.fmt, EPI_SWIGLU, &ps, 1, s) })
                            .map_err(|e| format!("L{l} shared swiglu: {}", e.0))?;
                        check(unsafe { ffi::pym_quant_act(sc.sh_mid.as_ptr(), sc.sh_mq.as_mut_ptr(), sc.sh_md.as_mut_ptr(), sh_inter as c_int, t as c_int, sh_inter as i64, s) })
                            .map_err(|e| format!("L{l} shared quant: {}", e.0))?;
                        lw.shared_down.mul(sc.sh_mid.as_ptr(), sc.sh_mq.as_ptr(), sc.sh_md.as_ptr(), sc.sh_out.as_mut_ptr(), t, s)?;
                    }
                }

                // Launch GPU Resident Routed Experts BEFORE route_sync for ALL t >= 1 (100% GPU/CPU overlap, 0 host race!).
                let use_dedup = t >= 2 && !self.exact_fp32;
                {
                    let tk = (t * k) as c_int;
                    if use_dedup {
                        check(unsafe {
                            ffi::pym_dedup_hits(
                                self.h_eidx.dev_ptr(),
                                sc.og.as_ptr(),
                                sc.ou.as_ptr(),
                                sc.od.as_ptr(),
                                sc.ug.as_mut_ptr(),
                                sc.uu.as_mut_ptr(),
                                sc.ud.as_mut_ptr(),
                                sc.u_off.as_mut_ptr(),
                                sc.u_cnt.as_mut_ptr(),
                                sc.u_toks.as_mut_ptr(),
                                sc.hit_pos.as_mut_ptr(),
                                sc.d_nhits.as_mut_ptr(),
                                tk,
                                k as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} dedup_hits: {}", e.0))?;
                        let mut p1 = PymMv::default();
                        p1.wptrs = sc.ug.as_ptr::<*const u8>();
                        p1.wptrs2 = sc.uu.as_ptr::<*const u8>();
                        p1.xq = sc.xq.as_ptr::<i8>();
                        p1.xd = sc.xd.as_ptr::<f32>();
                        p1.xq_ms = 0;
                        p1.xd_ms = 0;
                        p1.xdiv = 1 << 30;
                        p1.y = sc.exp_mid.as_mut_ptr();
                        p1.y_ms = 0;
                        p1.limit = lw.exp_limit;
                        p1.rows = inter as c_int;
                        p1.k = d as c_int;
                        p1.nt = t as c_int;
                        let nmat_dedup = (tk as usize).min(ne) as c_int;
                        check(unsafe {
                            ffi::pym_mv_grouped(
                                lw.exp_fmt[0],
                                EPI_SWIGLU,
                                &p1,
                                sc.u_off.as_ptr(),
                                sc.u_cnt.as_ptr(),
                                sc.u_toks.as_ptr(),
                                nmat_dedup,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} exp swiglu dedup: {}", e.0))?;
                        check(unsafe {
                            ffi::pym_quant_act_masked(
                                sc.exp_mid.as_ptr(),
                                sc.exp_mq.as_mut_ptr(),
                                sc.exp_md.as_mut_ptr(),
                                inter as c_int,
                                tk,
                                sc.d_nhits.as_ptr(),
                                inter as i64,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} exp quant dedup: {}", e.0))?;
                        let mut p2 = PymMv::default();
                        p2.wptrs = sc.ud.as_ptr::<*const u8>();
                        p2.xq = sc.exp_mq.as_ptr();
                        p2.xd = sc.exp_md.as_ptr();
                        p2.xq_ms = 0;
                        p2.xd_ms = 0;
                        p2.xdiv = 1;
                        p2.y = sc.exp_ys.as_mut_ptr::<f32>();
                        p2.y_ms = 0;
                        p2.rows = d as c_int;
                        p2.k = inter as c_int;
                        p2.nt = t as c_int;
                        check(unsafe {
                            ffi::pym_mv_grouped(
                                lw.exp_fmt[2],
                                EPI_NONE,
                                &p2,
                                sc.u_off.as_ptr(),
                                sc.u_cnt.as_ptr(),
                                std::ptr::null(),
                                nmat_dedup,
                                s,
                            )
                        })
                        .map_err(|e| format!("L{l} exp down dedup: {}", e.0))?;
                    } else {
                        let mut p1 = PymMv::default();
                        p1.wptrs = sc.og.as_ptr::<*const u8>();
                        p1.wptrs2 = sc.ou.as_ptr::<*const u8>();
                        p1.xq = sc.xq.as_ptr::<i8>();
                        p1.xd = sc.xd.as_ptr::<f32>();
                        p1.xq_ms = d as i64;
                        p1.xd_ms = (d / 32) as i64;
                        p1.xdiv = k as c_int;
                        p1.y = sc.exp_mid.as_mut_ptr();
                        p1.y_ms = inter as i64;
                        p1.limit = lw.exp_limit;
                        p1.rows = inter as c_int;
                        p1.k = d as c_int;
                        p1.nt = 1;
                        check(unsafe { ffi::pym_mv(lw.exp_fmt[0], EPI_SWIGLU, &p1, tk, s) })
                            .map_err(|e| format!("L{l} exp swiglu: {}", e.0))?;

                        check(unsafe { ffi::pym_quant_act_ptrs(sc.exp_mid.as_ptr(), sc.exp_mq.as_mut_ptr(), sc.exp_md.as_mut_ptr(), inter as c_int, tk, sc.od.as_ptr::<*const u8>(), inter as i64, s) })
                            .map_err(|e| format!("L{l} exp quant: {}", e.0))?;

                        let mut p2 = PymMv::default();
                        p2.wptrs = sc.od.as_ptr::<*const u8>();
                        p2.xq = sc.exp_mq.as_ptr();
                        p2.xd = sc.exp_md.as_ptr();
                        p2.xq_ms = inter as i64;
                        p2.xd_ms = (inter / 32) as i64;
                        p2.xdiv = 1;
                        p2.y = sc.exp_ys.as_mut_ptr::<f32>();
                        p2.y_ms = d as i64;
                        p2.rw = self.h_ew.dev_ptr::<f32>();
                        p2.rw_ts = 0;
                        p2.rw_ms = 1;
                        p2.rows = d as c_int;
                        p2.k = inter as c_int;
                        p2.nt = 1;
                        check(unsafe { ffi::pym_mv(lw.exp_fmt[2], EPI_SCALE, &p2, tk, s) })
                            .map_err(|e| format!("L{l} exp scale: {}", e.0))?;
                    }
                }

                let gm_el = t_gm0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.gpu_moe_us += gm_el;
                } else if is_verify {
                    self.profile.v_gpu_moe_us += gm_el;
                }
                // Spin-wait on mapped host AtomicU32 (~2.5 us user-space handoff, 0 driver syscall!)
                if need_cpu_check {
                    let t_cs0 = std::time::Instant::now();
                    let flag = unsafe { AtomicU32::from_ptr(self.h_flag.host_mut::<u32>()) };
                    let mut spins = 0u32;
                    while flag.load(Ordering::Acquire) != wait_flag_val {
                        spins += 1;
                        if spins < 20_000_000 {
                            std::hint::spin_loop();
                        } else {
                            sc.copy_stream.sync()?;
                            break;
                        }
                    }
                    let rs_el = (t_cs0.elapsed().as_micros() as u64) + (t_gm0.duration_since(t_rs0).as_micros() as u64);
                    if is_decode {
                        self.profile.route_sync_us += rs_el;
                    } else if is_verify {
                        self.profile.v_route_sync_us += rs_el;
                    }
                }
                // ---- Parse routing & run CONCURRENT CPU LANE for misses (overlapped with GPU MoE!)
                let t_cm0 = std::time::Instant::now();
                let mut has_cpu_misses = false;
                all_picked.clear();
                miss_picks.clear();
                if need_cpu_check {
                    let eidx_s = unsafe { std::slice::from_raw_parts(self.h_eidx.host_ptr::<c_int>(), t * k) };
                    let ew_s = unsafe { std::slice::from_raw_parts(self.h_ew.host_ptr::<f32>(), t * k) };
                    let miss_s = unsafe { std::slice::from_raw_parts(self.h_miss.host_ptr::<c_uint>(), t) };
                    for tok in 0..t {
                        let mm = miss_s[tok];
                        for j in 0..k {
                            let m = tok * k + j;
                            let e = eidx_s[m] as usize;
                            all_picked.push(e);
                            if self.routing_on {
                                routing[(tok * nl + l) * k + j] = e as u16;
                            }
                            if (mm & (1u32 << j)) != 0 {
                                miss_picks.push(LanePick { expert: e as u32, token: tok as u16, weight: ew_s[m] });
                            }
                        }
                    }
                    if let Some(lane) = self.cpu_lane.as_mut() {
                        if !miss_picks.is_empty() {
                            let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), t * d) };
                            let extra_s = unsafe { std::slice::from_raw_parts_mut(self.h_extra.host_mut::<f32>(), t * d) };
                            if t == 1 {
                                let tk = lane.submit(l, t, xn_s, &miss_picks);
                                lane.wait(&tk, extra_s);
                            } else if t >= 4 {
                                let tk = lane.submit_parallel(l, t, xn_s, &miss_picks);
                                lane.wait(&tk, extra_s);
                            } else {
                                lane.run(l, t, xn_s, &miss_picks, extra_s);
                            }
                            has_cpu_misses = true;
                        }
                    }
                }

                let cm_el = t_cm0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.cpu_miss_us += cm_el;
                } else if is_verify {
                    self.profile.v_cpu_miss_us += cm_el;
                }
                let t_cp0 = std::time::Instant::now();
                // ---- MoE Combine (GPU hits + shared + optional CPU miss partial sum)
                if use_dedup {
                    check(unsafe {
                        ffi::pym_moe_combine_dedup(
                            sc.exp_ys.as_ptr(),
                            sc.hit_pos.as_ptr(),
                            self.h_ew.dev_ptr(),
                            sc.sh_out.as_ptr(),
                            if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                            sc.sub_out.as_mut_ptr(),
                            d as c_int,
                            k as c_int,
                            t as c_int,
                            s,
                        )
                    })
                    .map_err(|e| format!("L{l} moe_combine_dedup: {}", e.0))?;
                } else {
                    check(unsafe {
                        ffi::pym_moe_combine(
                            sc.exp_ys.as_ptr(),
                            sc.og.as_ptr(),
                            sc.sh_out.as_ptr(),
                            if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                            sc.sub_out.as_mut_ptr(),
                            d as c_int,
                            k as c_int,
                            t as c_int,
                            s,
                        )
                    })
                    .map_err(|e| format!("L{l} moe_combine: {}", e.0))?;
                }

                // ---- HC FFN Post -> h_a (ready for next layer!)
                check(unsafe { ffi::pym_hc_post(sc.sub_out.as_ptr(), sc.h_b.as_ptr(), sc.post.as_ptr(), sc.comb.as_ptr(), sc.h_a.as_mut_ptr(), d as c_int, t as c_int, s) })
                    .map_err(|e| format!("L{l} hc_post ffn: {}", e.0))?;
                let cp_el = t_cp0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.combine_post_us += cp_el;
                } else if is_verify {
                    self.profile.v_combine_post_us += cp_el;
                }

                // ---- Dynamic LFU cache promotion (off-thread PromoWorker + 4-slot ring per GPU, < 3 us main thread)
                if !all_picked.is_empty() {
                    let t_pr0 = std::time::Instant::now();
                    let d_idx = (dev as usize).min(1);
                    let max_promos_dev = if is_prefill { 64 } else { PROMO_SLOTS_PER_GPU };
                    let max_promos_layer = if is_prefill { 4 } else { 1 };
                    let rem = if self.freeze_promotions { 0 } else { max_promos_dev.saturating_sub(promos_total_on_dev[d_idx]).min(max_promos_layer) };
                    let plans = self.caches[l].plan_promotes(&all_picked, None, rem);
                    for plan in plans {
                        if promos_slot_on_dev[d_idx] >= PROMO_SLOTS_PER_GPU {
                            self.promo_worker.drain()?;
                            sc.promote_stream.sync()?;
                            promos_slot_on_dev[d_idx] = 0;
                        }
                        let slot_idx = promos_slot_on_dev[d_idx];
                        cu(unsafe { cudaEventRecord(sc.ev_promo[slot_idx].raw, s) }, "record ev_promo")?;
                        let stage_idx = d_idx * PROMO_SLOTS_PER_GPU + slot_idx;
                        self.promo_worker.submit(PromoJob {
                            plan,
                            stage_idx,
                            promote_stream: sc.promote_stream.raw,
                            ev_moe_done: sc.ev_promo[slot_idx].raw,
                        });
                        self.promo_inflight = true;
                        promos_slot_on_dev[d_idx] += 1;
                        promos_total_on_dev[d_idx] += 1;
                        self.profile.promotions += 1;
                    }
                    if is_decode {
                        self.profile.promote_us += t_pr0.elapsed().as_micros() as u64;
                    }
                }
            }

            // ---- Stage captured main_cat into DSpark lazy ring buffer (flushed on demand in draft_dspark)
            if run_layers == nl {
                if let (Some(ds), Some(dwin)) = (&self.dspark, &mut st.dspark_win) {
                    set_dev(ds.dev)?;
                    let sc_ds = &self.scratch[ds.dev as usize];
                    ds.stage_pending_ingest(dwin, start, t, sc_ds.stream.raw)?;
                }
            }

            // ---- Final Collapse + RMSNorm + LM Head on last GPU
            let mut logits_out = Vec::new();
            let mut rows_out = 0usize;
            if want_logits {
                set_dev(cur_dev)?;
                let sc = &self.scratch[cur_dev as usize];
                let s = sc.stream.raw;
                let lw_last = &self.layers[nl - 1];
                // Collapse h_a with pre_a and apply out_norm + int8 quant!
                check(unsafe {
                    ffi::pym_hc_pre(
                        sc.h_a.as_ptr(),
                        sc.mixes.as_ptr(),
                        lw_last.hc_ffn.scale.as_ptr(),
                        lw_last.hc_ffn.base.as_ptr(),
                        self.out_norm.as_ref().unwrap().as_ptr(),
                        sc.post.as_mut_ptr(),
                        sc.comb.as_mut_ptr(),
                        sc.xn.as_mut_ptr(),
                        sc.xq.as_mut_ptr(),
                        sc.xd.as_mut_ptr(),
                        d as c_int,
                        eps,
                        hc_eps,
                        1,
                        0,
                        sc.pre_a.as_ptr(),
                        std::ptr::null_mut(),
                        t as c_int,
                        s,
                    )
                })
                .map_err(|e| format!("final hc_pre/norm: {}", e.0))?;

                let logits_dev = sc.logits.as_ref().unwrap();
                let (head_rows, x_off) = if all_logits { (t, 0usize) } else { (1, t - 1) };
                self.head.as_ref().unwrap().mul(
                    unsafe { sc.xn.as_ptr::<f32>().add(x_off * d) },
                    unsafe { sc.xq.as_ptr::<i8>().add(x_off * d) },
                    unsafe { sc.xd.as_ptr::<f32>().add(x_off * (d / 32)) },
                    logits_dev.as_mut_ptr(),
                    head_rows,
                    s,
                )?;
                let n_floats = head_rows * self.model.vocab;
                cu(unsafe { cudaMemcpyAsync(self.h_logits.host_mut(), logits_dev.as_ptr(), n_floats * 4, CUDA_MEMCPY_D2H, s) }, "logits D2H")?;
                sc.stream.sync()?;
                logits_out = unsafe { std::slice::from_raw_parts(self.h_logits.host_ptr::<f32>(), n_floats) }.to_vec();
                rows_out = head_rows;
            } else {
                set_dev(cur_dev)?;
                self.scratch[cur_dev as usize].stream.sync()?;
            }

            Ok((logits_out, rows_out, routing))
        })();

        self.seqs[seq as usize] = Some(st);
        res
    }

    fn run_chunk_tp2(&mut self, seq: SeqId, tokens: &[u32], start: usize, all_logits: bool, want_logits: bool, max_layer: usize) -> Result<(Vec<f32>, usize, Vec<u16>), String> {
        let t = tokens.len();
        let d = self.model.dim();
        let hc = self.model.hc();
        let nh = self.model.cfg.n_heads as usize;
        let nh_h = nh / 2;
        let hd = self.model.head_dim();
        let nl = self.model.n_layers();
        let run_layers = max_layer.min(nl);
        let k = self.model.cfg.moe.n_used as usize;
        let ne = self.model.cfg.moe.n_experts as usize;
        let inter = self.model.cfg.moe.ffn_dim as usize;

        let eps = self.model.cfg.rms_eps;
        let hc_eps = self.model.cfg.hyper.epsilon;
        let sinkhorn_iters = self.model.cfg.hyper.sinkhorn_iterations as c_int;
        let o_groups = self.model.cfg.o_groups as usize;
        let og_h = o_groups / 2;
        let o_lora = self.model.cfg.o_lora_rank as usize;
        let win_size = self.model.cfg.sliding_window as c_int;
        let max_t = self.scratch[0].max_t;

        let mut st = self.seqs[seq as usize].take().ok_or_else(|| format!("no such lane {seq}"))?;
        let res = (|| -> Result<(Vec<f32>, usize, Vec<u16>), String> {
            // 1. Update token history & build initial hc-replicated embedding in pinned host RAM
            for (i, &tk) in tokens.iter().enumerate() {
                if tk as usize >= self.model.vocab {
                    return Err(format!("token {tk} out of vocab {}", self.model.vocab));
                }
                if start + i < st.tokens.len() {
                    st.tokens[start + i] = tk;
                } else {
                    st.tokens.push(tk);
                }
            }
            unsafe {
                let dst = std::slice::from_raw_parts_mut(self.h_xfer.host_mut::<f32>(), t * hc * d);
                let embed = &self.model.embed;
                if t >= 64 {
                    let nth = (t / 64).clamp(1, 16);
                    let chunk_t = t.div_ceil(nth);
                    std::thread::scope(|s| {
                        for (ci, chunk_dst) in dst.chunks_mut(chunk_t * hc * d).enumerate() {
                            let i0 = ci * chunk_t;
                            let cnt = chunk_dst.len() / (hc * d);
                            s.spawn(move || {
                                for ii in 0..cnt {
                                    let tk = tokens[i0 + ii] as usize;
                                    let base = ii * hc * d;
                                    embed.row_into(tk, &mut chunk_dst[base..base + d]);
                                    for c in 1..hc {
                                        chunk_dst.copy_within(base..base + d, base + c * d);
                                    }
                                }
                            });
                        }
                    });
                } else {
                    for (i, &tk) in tokens.iter().enumerate() {
                        let base = i * hc * d;
                        embed.row_into(tk as usize, &mut dst[base..base + d]);
                        for c in 1..hc {
                            dst.copy_within(base..base + d, base + c * d);
                        }
                    }
                }
                let pm = std::slice::from_raw_parts_mut(self.h_pre.host_mut::<f32>(), t * hc);
                pm.fill(0.0);
                for i in 0..t {
                    pm[i * hc] = 1.0;
                }
                let pp = self.h_pos.host_mut::<c_int>();
                for i in 0..t {
                    *pp.add(i) = (start + i) as c_int;
                }
            }

            // Broadcast initial h, pre_mix, and pos to BOTH GPUs in parallel
            for g in 0..2 {
                set_dev(g as i32)?;
                let sc = &self.scratch[g];
                cu(unsafe { cudaMemcpyAsync(sc.h_a.ptr as *mut c_void, self.h_xfer.host_ptr(), t * hc * d * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "tp2 embed H2D")?;
                cu(unsafe { cudaMemcpyAsync(sc.pre_a.ptr as *mut c_void, self.h_pre.host_ptr(), t * hc * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "tp2 pre H2D")?;
                cu(unsafe { cudaMemcpyAsync(sc.pos.ptr as *mut c_void, self.h_pos.host_ptr(), t * 4, CUDA_MEMCPY_H2D, sc.stream.raw) }, "tp2 pos H2D")?;
            }

            // Pre-Layer-0 Engram prefetch to BOTH GPUs' copy_streams (skipped if Breakthrough #4 already pre-materialized during draft_dspark)
            let eng_already_prefetched = self
                .engram_prefetch_key
                .take()
                .map_or(false, |(s_id, s_pos, ref toks)| s_id == seq && s_pos == start && toks.as_slice() == tokens);
            if !eng_already_prefetched {
                self.prefetch_engram_tp2(&st.tokens, tokens, start, run_layers)?;
            }

            let mut shared_comp_layer: Option<usize> = None;
            let mut has_cidx = false;
            let mut has_cand_pool = false;
            let mut cand_k_used: usize = 0;
            if self.promo_inflight {
                self.promo_worker.drain()?;
                for sc_p in &self.scratch {
                    sc_p.promote_stream.sync()?;
                }
                self.promo_inflight = false;
            }
            let is_prefill = !all_logits;
            let mut promos_total_on_dev = [0usize; 2];
            let mut promos_slot_on_dev = [0usize; 2];
            let is_decode = t == 1;
            let is_verify = t > 1 && all_logits;
            if is_decode {
                self.profile.steps += 1;
            } else if is_verify {
                self.profile.v_steps += 1;
            }
            let exact_fp32 = self.exact_fp32;
            let prefill_gpu_min_toks: usize = self.prefill_gpu_min_toks_override.unwrap_or(if t >= 512 { 7 } else { 4 });
            let use_roofline_split = t >= ROOFLINE_MIN_T
                && !exact_fp32
                && self.cpu_lane.is_some()
                && !self.disable_roofline_split;
            let use_verify_steal = t >= 4
                && t <= VERIFY_STEAL_MAX_T
                && !exact_fp32
                && self.verify_steal_enabled
                && self.cpu_lane.is_some()
                && self.pinned_mmap.as_ref().map_or(false, |pm| !pm.regions.is_empty());
            if !is_prefill && !self.freeze_promotions && nl > 0 {
                self.promo_rr = (self.promo_rr + 13) % nl;
            }
            let do_prefill_inner_prof = t >= 512 && !self.prefill_inner_prof_done;
            let do_inner_prof = profile_inner_enabled()
                && ((is_decode && self.profile.steps == 32)
                    || (is_verify && self.profile.v_steps == 10)
                    || do_prefill_inner_prof);
            if do_inner_prof && do_prefill_inner_prof {
                self.prefill_inner_prof_done = true;
            }
            let mut prof_acc = [0.0f64; 5];
            let mut steal_step = [0usize; 2];
            let mut cold_step = [0usize; 2];
            let mut routing = if self.routing_on { vec![0u16; t * nl * k] } else { vec![] };
            let mut all_picked = Vec::with_capacity(t * k);
            let mut all_picked_w = Vec::with_capacity(t * k);
            let mut miss_picks: Vec<LanePick> = Vec::with_capacity(t * k);
            let win_tp2 = st.win_tp2.as_mut().unwrap();
            let comp_tp2 = st.comp_tp2.as_mut().unwrap();
            let layers_tp2 = self.layers_tp2.as_ref().unwrap();
            let nsplit: c_int = if self.fixed_nsplit16 {
                if t <= 4 { 16 } else { 4 }
            } else if t <= 2 {
                let est_keys = start + t;
                if est_keys <= 512 {
                    8
                } else {
                    16
                }
            } else if t <= 8 {
                let est_keys = start + t;
                if est_keys <= 512 {
                    4
                } else {
                    8
                }
            } else if t < 64 {
                2
            } else {
                1
            };
            assert!(t <= self.scratch[0].max_t, "tp2 chunk t ({t}) exceeds max_t ({})", self.scratch[0].max_t);
            assert!(t * (nsplit as usize) <= self.scratch[0].part_acc_slots, "tp2 t*nsplit ({}) exceeds part_acc_slots ({})", t * (nsplit as usize), self.scratch[0].part_acc_slots);
            let idx_topk_c = (self.model.cfg.indexer.top_k as usize).min(1024) as c_int;
            let hpg = (nh_h / og_h) as c_int;
            let chunk_k = (nh_h / og_h) * hd;
            let oa_dim = og_h * o_lora;
            let need_cpu_check = self.cpu_lane.is_some() || self.routing_on;
            let use_dedup = t >= 2 && !exact_fp32;
            let use_fused_ar_hc = t <= 2 && (d & 3) == 0;
            let use_shared_aux = false;
            let tk = (t * k) as c_int;
            let nmat_dedup = (tk as usize).min(ne) as c_int;
            let mut pf_cached_cnt = 0usize;
            let mut pf_cached_tc_us = 0u64;
            let mut pf_heavy_cnt = 0usize;
            let mut pf_light_cnt = 0usize;
            let mut pf_stage_us = 0u64;
            let mut pf_gpu_us = 0u64;
            let mut pf_cpu_wait_us = 0u64;
            let mut pf_cold_total_us = 0u64;
            let mut pf_route_sync_us = 0u64;
            let mut pf_combine_post_us = 0u64;
            let mut pf_layer_us = 0u64;

            for l in 0..run_layers {
                let t_layer0 = std::time::Instant::now();
                let ratio = self.model.ratio(l);
                let is_kv_src = ratio > 0 && self.model.is_kv_source(l);
                let is_idx_src = ratio > 0 && self.model.is_index_source(l);

                // Pre-fill host ncomp/gpos buffers and deterministic indexer flags before parallel GPU0+GPU1 launch
                let h_nc = unsafe { self.h_ncomp.host_mut::<c_int>().add(l * max_t) };
                let h_gpos = unsafe { self.h_gpos.host_mut::<c_int>().add(l * max_t) };
                let h_nc_p = SendConstPtr(h_nc as *const c_int);
                let h_gpos_p = SendConstPtr(h_gpos as *const c_int);
                let eng_li: Option<(usize, usize)> = self.model.engram.as_ref().and_then(|eg| {
                    eg.layers.iter().position(|&x| x as usize == l).map(|li| (li, (eg.ngram - 1) * eg.heads * eg.head_dim))
                });
                let ds_main_cat: Option<(i32, SendMutPtr<f32>)> = if nl >= 3 && l >= nl - 3 {
                    self.dspark.as_ref().map(|ds| (ds.dev, SendMutPtr(ds.main_cat.as_mut_ptr())))
                } else {
                    None
                };
                if is_kv_src {
                    let old_n = comp_tp2[0][l].as_ref().unwrap().n;
                    let new_n = (start + t) / ratio;
                    let added = new_n.saturating_sub(old_n);
                    if added > 0 {
                        if let Some(iw) = &layers_tp2[0][l].idx {
                            if iw.wk.is_some() && iw.k_norm.is_some() {
                                let mut row_idx = 0usize;
                                for i in 0..t {
                                    let p = start + i;
                                    if (p + 1) % ratio == 0 && p / ratio >= old_n {
                                        let gv = p / ratio;
                                        unsafe { *h_gpos.add(row_idx) = (gv * ratio) as c_int; }
                                        row_idx += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                let mut next_has_cidx = has_cidx;
                let mut next_has_cand_pool = has_cand_pool;
                let mut next_cand_k_used = cand_k_used;
                let nhi = self.model.cfg.indexer.head_count as usize;
                let idx_topk = self.model.cfg.indexer.top_k as usize;
                let cand_src = self.model.cfg.indexer.candidate_source_layer as usize;
                let ctb = self.model.cfg.indexer.candidate_top_k_blocks as usize;
                let k_idx = idx_topk.min(1024);
                let k_cand = ctb.min(1024);
                if is_idx_src {
                    let comp_layer_now = if is_kv_src { Some(l) } else { shared_comp_layer };
                    let nc_avail_after = if is_kv_src {
                        comp_tp2[0][l].as_ref().unwrap().n.max((start + t) / ratio)
                    } else {
                        comp_layer_now.and_then(|cl| comp_tp2[0][cl].as_ref().map(|cs| cs.n)).unwrap_or(0)
                    };
                    let nc_max = ((start + t) / ratio).min(nc_avail_after);
                    let nblk = nc_max.div_ceil(8).max(1);
                    let bypass_idx = nc_max == 0
                        || (nc_max <= k_idx
                            && (l != cand_src || k_cand == 0 || nblk <= k_cand)
                            && !(cand_src < l && has_cand_pool));
                    if !bypass_idx {
                        unsafe {
                            for i in 0..t {
                                *h_nc.add(i) = (((start + i + 1) / ratio).min(nc_max)) as c_int;
                            }
                        }
                        if l == cand_src {
                            if k_cand > 0 && nblk > k_cand {
                                next_has_cand_pool = true;
                                next_cand_k_used = k_cand;
                            } else {
                                next_has_cand_pool = false;
                                next_cand_k_used = 0;
                            }
                        }
                        next_has_cidx = true;
                    } else {
                        next_has_cidx = false;
                        if l == cand_src {
                            next_has_cand_pool = false;
                            next_cand_k_used = 0;
                        }
                    }
                }
                let win_ring_c = st.win_ring as c_int;

                // ---- Stage 1: Attention (TP=2 parallel host launch across GPU0 and GPU1 -> sub_partial)
                {
                    let run_s1 = |g: usize, sc: &GpuScratch, lw: &GpuLayerW, win_g: &mut Vec<DevBuf>, comp_g: &mut Vec<Option<GpuCompState>>| -> Result<(), String> {
                        let s = sc.stream.raw;
                        if g == 0 && do_inner_prof {
                            cu(unsafe { cudaEventRecord(sc.ev_prof[0].raw, s) }, "prof ev0")?;
                        }

                        // Engram (layers 1 & 14)
                        if let (Some((li, in_w)), Some(ew)) = (eng_li, &lw.engram) {
                            if li < sc.eng_in.len() {
                                cu(unsafe { cudaStreamWaitEvent(s, sc.ev_eng_ready[li].raw, 0) }, "tp2 wait eng_ready")?;
                                let eng_buf = &sc.eng_in[li];
                                if !ew.kv.is_float {
                                    check(unsafe { ffi::pym_quant_act(eng_buf.as_ptr(), sc.eng_q.as_mut_ptr(), sc.eng_d.as_mut_ptr(), in_w as c_int, t as c_int, in_w as i64, s) })
                                        .map_err(|e| format!("tp2 eng quant_act: {}", e.0))?;
                                }
                                ew.kv.mul(eng_buf.as_ptr(), sc.eng_q.as_ptr(), sc.eng_d.as_ptr(), sc.eng_kv.as_mut_ptr(), t, s)?;
                                let kvw = (hc + 1) * d;
                                check(unsafe {
                                    ffi::pym_engram_gate_strided(
                                        sc.h_a.as_mut_ptr::<f32>(),
                                        sc.eng_kv.as_ptr::<f32>(),
                                        sc.eng_kv.as_ptr::<f32>().add(hc * d),
                                        kvw as i64,
                                        ew.gate.as_ptr(),
                                        sc.ones_hcd.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null_mut(),
                                        d as c_int,
                                        hc as c_int,
                                        eps,
                                        1e-6,
                                        t as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("tp2 engram_gate_strided: {}", e.0))?;
                            }
                        }

                        // DSpark main_cat capture on GPU1 (last 3 layers)
                        if let Some((ds_dev, main_cat_p)) = ds_main_cat {
                            if g as i32 == ds_dev {
                                let slot = l - (nl - 3);
                                check(unsafe {
                                    ffi::pym_mean4(
                                        sc.h_a.as_ptr(),
                                        main_cat_p.0,
                                        d as c_int,
                                        (3 * d) as c_int,
                                        (slot * d) as c_int,
                                        t as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} dspark mean4: {}", e.0))?;
                            }
                        }

                        // HC Attn Pre (fused mixes reduce_norm + hc_pre for t <= 8)
                        check(unsafe {
                            ffi::pym_hc_mixes_pre_wt(
                                sc.h_a.as_ptr(),
                                lw.hc_attn.fnm.as_ptr(),
                                lw.hc_attn.fnm_wt,
                                sc.mixes.as_mut_ptr(),
                                lw.hc_attn.scale.as_ptr(),
                                lw.hc_attn.base.as_ptr(),
                                lw.attn_norm.as_ptr(),
                                sc.post.as_mut_ptr(),
                                sc.comb.as_mut_ptr(),
                                sc.xn.as_mut_ptr(),
                                sc.xq.as_mut_ptr(),
                                sc.xd.as_mut_ptr(),
                                d as c_int,
                                24,
                                eps,
                                hc_eps,
                                sinkhorn_iters,
                                0,
                                sc.pre_a.as_ptr(),
                                sc.pre_b.as_mut_ptr(),
                                t as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} hc_mixes_pre attn: {}", e.0))?;

                        // Attention Q (nh/2 heads), KV (replicated) — dual-stream Q vs KV+Comp overlap for t < 16 (no cuBLAS!)
                        let inv_freq = if ratio > 0 { sc.inv_freq_comp.as_ptr::<f64>() } else { sc.inv_freq_swa.as_ptr::<f64>() };
                        let q_lora = lw.wq_a.rows;
                        let dual_qkv = t < 16;
                        let kv_s = if dual_qkv {
                            cu(unsafe { cudaEventRecord(sc.ev_xn.raw, s) }, "tp2 record ev_xn qkv")?;
                            cu(unsafe { cudaStreamWaitEvent(sc.copy_stream.raw, sc.ev_xn.raw, 0) }, "tp2 wait ev_xn qkv")?;
                            sc.copy_stream.raw
                        } else {
                            s
                        };

                        // Launch KV + Compressor on kv_s first so it overlaps with Q projections on s when dual_qkv
                        lw.wkv.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.kv_raw.as_mut_ptr(), t, kv_s)?;
                        check(unsafe {
                            ffi::pym_kv_post(
                                sc.kv_raw.as_ptr(),
                                lw.kv_norm.as_ptr(),
                                win_g[l].as_mut_ptr(),
                                sc.pos.as_ptr(),
                                inv_freq,
                                eps,
                                win_ring_c,
                                0,
                                0,
                                t as c_int,
                                kv_s,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} kv_post: {}", e.0))?;

                        // Compressor (local on both GPUs — zero mirroring!)
                        let mut comp_added_info: Option<(usize, usize, bool)> = None;
                        if is_kv_src {
                            let cw = lw.comp.as_ref().unwrap();
                            cw.wkv.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.comp_kv.as_mut_ptr(), t, kv_s)?;
                            if let Some(wg) = &cw.wgate {
                                wg.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.comp_sc.as_mut_ptr(), t, kv_s)?;
                            }
                            let cs = comp_g[l].as_mut().unwrap();
                            let old_n = cs.n;
                            if ratio == 2 {
                                check(unsafe {
                                    ffi::pym_comp_snap_even(
                                        sc.comp_kv.as_ptr(),
                                        if cw.wgate.is_some() { sc.comp_sc.as_ptr() } else { std::ptr::null() },
                                        cs.snap_kv.as_mut_ptr(),
                                        if cw.wgate.is_some() { cs.snap_sc.as_mut_ptr() } else { std::ptr::null_mut() },
                                        start as c_int,
                                        t as c_int,
                                        hd as c_int,
                                        COMP_SNAP_RING as c_int,
                                        kv_s,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} comp_snap_even: {}", e.0))?;
                            }
                            let new_n = (start + t) / ratio;
                            let added = new_n.saturating_sub(old_n);
                            let use_comp_prefill = t >= 16 && (ratio == 1 || ratio == 2) && old_n == start / ratio;
                            if use_comp_prefill {
                                let has_wk = lw.idx.as_ref().map_or(false, |iw| iw.wk.is_some() && iw.k_norm.is_some());
                                if added > 0 {
                                    check(unsafe {
                                        ffi::pym_comp_prefill(
                                            sc.comp_kv.as_ptr(),
                                            sc.comp_sc.as_ptr(),
                                            cs.st_kv.as_ptr(),
                                            cs.st_sc.as_ptr(),
                                            cw.norm.as_ptr(),
                                            inv_freq,
                                            cs.lat.as_mut_ptr(),
                                            if has_wk { sc.kv_raw.as_mut_ptr() } else { std::ptr::null_mut() },
                                            ratio as c_int,
                                            start as c_int,
                                            eps,
                                            0,
                                            added as c_int,
                                            kv_s,
                                        )
                                    })
                                    .map_err(|e| format!("tp2 L{l} comp_prefill: {}", e.0))?;
                                }
                                if ratio == 2 {
                                    check(unsafe {
                                        ffi::pym_comp_state_save(
                                            sc.comp_kv.as_ptr(),
                                            sc.comp_sc.as_ptr(),
                                            cs.st_kv.as_mut_ptr(),
                                            cs.st_sc.as_mut_ptr(),
                                            t as c_int,
                                            start as c_int,
                                            kv_s,
                                        )
                                    })
                                    .map_err(|e| format!("tp2 L{l} comp_state_save: {}", e.0))?;
                                }
                            } else {
                                check(unsafe {
                                    ffi::pym_comp_decode(
                                        sc.comp_kv.as_ptr(),
                                        sc.comp_sc.as_ptr(),
                                        cs.st_kv.as_mut_ptr(),
                                        cs.st_sc.as_mut_ptr(),
                                        cw.norm.as_ptr(),
                                        inv_freq,
                                        cs.lat.as_mut_ptr(),
                                        sc.lat_pre.as_mut_ptr(),
                                        sc.pos.as_ptr(),
                                        t as c_int,
                                        ratio as c_int,
                                        eps,
                                        0,
                                        kv_s,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} comp_decode: {}", e.0))?;
                            }
                            if added > 0 {
                                cs.n = new_n;
                                comp_added_info = Some((old_n, added, use_comp_prefill));
                            }
                        }
                        if dual_qkv {
                            cu(unsafe { cudaEventRecord(sc.ev_kv_done.raw, kv_s) }, "tp2 record ev_kv_done")?;
                        }

                        // Branch Q on main stream s (runs concurrently with Branch KV+Comp on kv_s when dual_qkv)
                        lw.wq_a.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.qr_raw.as_mut_ptr(), t, s)?;
                        check(unsafe {
                            ffi::pym_rmsnorm(
                                sc.qr_raw.as_ptr(),
                                lw.q_norm.as_ptr(),
                                sc.qr.as_mut_ptr(),
                                sc.qr_q.as_mut_ptr(),
                                sc.qr_d.as_mut_ptr(),
                                q_lora as c_int,
                                eps,
                                q_lora as i64,
                                q_lora as i64,
                                t as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} q_norm: {}", e.0))?;
                        lw.wq_b.mul(sc.qr.as_ptr(), sc.qr_q.as_ptr(), sc.qr_d.as_ptr(), sc.q_raw.as_mut_ptr(), t, s)?;
                        check(unsafe { ffi::pym_q_post(sc.q_raw.as_ptr(), sc.q_fp16.as_mut_ptr(), sc.pos.as_ptr(), inv_freq, nh_h as c_int, t as c_int, s) })
                            .map_err(|e| format!("tp2 L{l} q_post: {}", e.0))?;

                        if dual_qkv {
                            cu(unsafe { cudaStreamWaitEvent(s, sc.ev_kv_done.raw, 0) }, "tp2 wait ev_kv_done")?;
                        }
                        if let Some((old_n, added, use_comp_prefill)) = comp_added_info {
                            if let Some(iw) = &lw.idx {
                                if let (Some(wk), Some(kn)) = (&iw.wk, &iw.k_norm) {
                                    let cs = comp_g[l].as_mut().unwrap();
                                    if !use_comp_prefill {
                                        check(unsafe {
                                            ffi::pym_comp_compact_lat(
                                                sc.lat_pre.as_ptr(),
                                                sc.kv_raw.as_mut_ptr(),
                                                start as c_int,
                                                t as c_int,
                                                ratio as c_int,
                                                old_n as c_int,
                                                hd as c_int,
                                                s,
                                            )
                                        })
                                        .map_err(|e| format!("tp2 L{l} comp_compact_lat: {}", e.0))?;
                                    }
                                    if !wk.is_float {
                                        check(unsafe { ffi::pym_quant_act(sc.kv_raw.as_ptr(), sc.xq.as_mut_ptr(), sc.xd.as_mut_ptr(), hd as c_int, added as c_int, hd as i64, s) })
                                            .map_err(|e| format!("tp2 L{l} wk quant: {}", e.0))?;
                                    }
                                    wk.mul(sc.kv_raw.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.idx_k_raw.as_mut_ptr(), added, s)?;
                                    cu(unsafe { cudaMemcpyAsync(sc.ncomp.ptr as *mut c_void, h_gpos_p.get() as *const c_void, added * 4, CUDA_MEMCPY_H2D, s) }, "tp2 gpos H2D")?;
                                    check(unsafe {
                                        ffi::pym_idx_k_post(
                                            sc.idx_k_raw.as_ptr(),
                                            kn.as_ptr(),
                                            sc.ncomp.as_ptr(),
                                            inv_freq,
                                            cs.idx.as_mut_ptr(),
                                            old_n as c_int,
                                            eps,
                                            0,
                                            added as c_int,
                                            s,
                                        )
                                    })
                                    .map_err(|e| format!("tp2 L{l} idx_k_post: {}", e.0))?;
                                }
                            }
                        }

                        let comp_layer_now = if is_kv_src { Some(l) } else { shared_comp_layer };
                        let comp_ptrs: Option<(*const c_void, *const c_void, usize)> = if ratio > 0 {
                            comp_layer_now.and_then(|cl| comp_g[cl].as_ref().map(|cs| (cs.lat.as_ptr(), cs.idx.as_ptr(), cs.n)))
                        } else {
                            None
                        };

                        // Indexer (local on both GPUs)
                        let mut g_has_cidx = has_cidx;
                        if is_idx_src {
                            let iw = lw.idx.as_ref().unwrap();
                            let (_, idx_keys_ptr, nc_avail) = comp_ptrs.ok_or("tp2 indexer before kv_source")?;
                            let nc_max = ((start + t) / ratio).min(nc_avail);
                            let nblk = nc_max.div_ceil(8).max(1);
                            let bypass_idx = nc_max == 0
                                || (nc_max <= k_idx
                                    && (l != cand_src || k_cand == 0 || nblk <= k_cand)
                                    && !(cand_src < l && has_cand_pool));
                            if !bypass_idx {
                                iw.wq_b.mul(sc.qr.as_ptr(), sc.qr_q.as_ptr(), sc.qr_d.as_ptr(), sc.idx_q_raw.as_mut_ptr(), t, s)?;
                                check(unsafe { ffi::pym_idx_q_post(sc.idx_q_raw.as_ptr(), sc.idx_q_fp16.as_mut_ptr(), sc.pos.as_ptr(), inv_freq, nhi as c_int, 0, t as c_int, s) })
                                    .map_err(|e| format!("tp2 L{l} idx_q_post: {}", e.0))?;
                                iw.proj.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.idx_w.as_mut_ptr(), t, s)?;
                                cu(unsafe { cudaMemcpyAsync(sc.ncomp.ptr as *mut c_void, h_nc_p.get() as *const c_void, t * 4, CUDA_MEMCPY_H2D, s) }, "tp2 ncomp H2D")?;

                                let ld = nc_max.max(64) as i64;
                                check(unsafe {
                                    ffi::pym_idx_scores(
                                        nhi as c_int,
                                        sc.idx_q_fp16.as_ptr(),
                                        sc.idx_w.as_ptr(),
                                        idx_keys_ptr,
                                        sc.ncomp.as_ptr(),
                                        nc_max as c_int,
                                        sc.idx_scores.as_mut_ptr(),
                                        ld,
                                        t as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} idx_scores: {}", e.0))?;

                                if l == cand_src {
                                    if k_cand > 0 && nblk > k_cand {
                                        let bld = nblk as i64;
                                        check(unsafe {
                                            ffi::pym_idx_block_max(sc.idx_scores.as_ptr(), ld, sc.ncomp.as_ptr(), nc_max as c_int, sc.idx_bmax.as_mut_ptr(), bld, t as c_int, s)
                                        })
                                        .map_err(|e| format!("tp2 L{l} block_max: {}", e.0))?;
                                        check(unsafe {
                                            ffi::pym_topk(sc.idx_bmax.as_ptr(), bld, std::ptr::null(), nblk as c_int, k_cand as c_int, sc.cand_blk.as_mut_ptr(), sc.cand_bval.as_mut_ptr(), k_cand as c_int, t as c_int, s)
                                        })
                                        .map_err(|e| format!("tp2 L{l} cand topk: {}", e.0))?;
                                    }
                                } else if cand_src < l && has_cand_pool {
                                    check(unsafe {
                                        ffi::pym_idx_pool_mask(sc.idx_scores.as_mut_ptr(), ld, sc.cand_blk.as_ptr(), sc.cand_bval.as_ptr(), cand_k_used as c_int, nc_max as c_int, t as c_int, s)
                                    })
                                    .map_err(|e| format!("tp2 L{l} pool_mask: {}", e.0))?;
                                }
                                check(unsafe {
                                    ffi::pym_topk(sc.idx_scores.as_ptr(), ld, sc.ncomp.as_ptr(), nc_max as c_int, k_idx as c_int, sc.cidx.as_mut_ptr(), std::ptr::null_mut(), k_idx as c_int, t as c_int, s)
                                })
                                .map_err(|e| format!("tp2 L{l} idx topk: {}", e.0))?;
                                check(unsafe { ffi::pym_idx_sort_pos(sc.cidx.as_mut_ptr(), k_idx as c_int, k_idx as c_int, sc.ncomp.as_ptr(), 0, t as c_int, s) })
                                    .map_err(|e| format!("tp2 L{l} idx sort_pos: {}", e.0))?;
                                g_has_cidx = true;
                            } else {
                                g_has_cidx = false;
                            }
                        }

                        // Sparse Attention + Merge (nh/2 heads)
                        let (kv_cmp_ptr, ncomp_max) = match comp_ptrs {
                            Some((lat_p, _, nc)) if nc > 0 => (lat_p, nc as c_int),
                            _ => (std::ptr::null(), 0),
                        };
                        let attn_cfg = PymAttn {
                            q: sc.q_fp16.as_ptr(),
                            kv_win: win_g[l].as_ptr(),
                            kv_cmp: kv_cmp_ptr,
                            pos: sc.pos.as_ptr(),
                            cidx: if ratio > 0 && g_has_cidx && ncomp_max > 0 { sc.cidx.as_ptr() } else { std::ptr::null() },
                            cidx_ld: idx_topk_c,
                            ncidx: if ratio > 0 && g_has_cidx && ncomp_max > 0 { idx_topk_c } else { 0 },
                            ratio: if ncomp_max > 0 { ratio as c_int } else { 0 },
                            ncomp_max,
                            ring: win_ring_c,
                            win_base: 0,
                            window: win_size,
                            sink: lw.sinks.as_ptr(),
                            scale: (hd as f32).powf(-0.5),
                            nh: nh_h as c_int,
                            nsplit,
                            part_acc: sc.part_acc.as_mut_ptr(),
                            part_ml: sc.part_ml.as_mut_ptr(),
                        };
                        if t >= 16 && !exact_fp32 && nh_h % 16 == 0 {
                            check(unsafe { ffi::pym_attn_tc(&attn_cfg, t as c_int, s) }).map_err(|e| format!("tp2 L{l} attn_tc: {}", e.0))?;
                        } else {
                            check(unsafe { ffi::pym_attn(&attn_cfg, t as c_int, s) }).map_err(|e| format!("tp2 L{l} attn: {}", e.0))?;
                        }
                        let use_wo_a_tc = t >= 16 && cublas_enabled() && !exact_fp32;
                        if use_wo_a_tc {
                            check(unsafe {
                                ffi::pym_attn_merge_gm(
                                    sc.part_acc.as_ptr(),
                                    sc.part_ml.as_ptr(),
                                    lw.sinks.as_ptr(),
                                    sc.pos.as_ptr(),
                                    inv_freq,
                                    sc.q_raw.as_mut_ptr(),
                                    std::ptr::null_mut(),
                                    std::ptr::null_mut(),
                                    nh_h as c_int,
                                    nsplit,
                                    hpg,
                                    t as c_int,
                                    s,
                                )
                            })
                            .map_err(|e| format!("tp2 L{l} attn_merge_gm: {}", e.0))?;
                            for gi in 0..og_h {
                                check(unsafe {
                                    ffi::pym_gemm_f16(
                                        lw.wo_a.fmt,
                                        lw.wo_a.buf.as_ptr::<u8>().add(gi * o_lora * lw.wo_a.row_bytes),
                                        sc.q_raw.as_ptr::<f32>().add(gi * t * chunk_k),
                                        sc.oa_raw.as_mut_ptr::<f32>().add(gi * t * o_lora),
                                        o_lora as c_int,
                                        chunk_k as c_int,
                                        t as c_int,
                                        s,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} wo_a_tc g{gi}: {}", e.0))?;
                            }
                        } else {
                            check(unsafe {
                                ffi::pym_attn_merge(
                                    sc.part_acc.as_ptr(),
                                    sc.part_ml.as_ptr(),
                                    lw.sinks.as_ptr(),
                                    sc.pos.as_ptr(),
                                    inv_freq,
                                    std::ptr::null_mut(),
                                    sc.attn_q8.as_mut_ptr(),
                                    sc.attn_d8.as_mut_ptr(),
                                    nh_h as c_int,
                                    nsplit,
                                    hpg,
                                    t as c_int,
                                    s,
                                )
                            })
                            .map_err(|e| format!("tp2 L{l} attn_merge: {}", e.0))?;

                            // Sharded wo_a (og/2 groups) -> quant -> sharded wo_b -> sub_partial
                            let mut pa = PymMv::default();
                            pa.wbase = lw.wo_a.buf.as_ptr();
                            pa.wstride = o_lora * lw.wo_a.row_bytes;
                            pa.xq = sc.attn_q8.as_ptr();
                            pa.xd = sc.attn_d8.as_ptr();
                            pa.xq_ms = (t * chunk_k) as i64;
                            pa.xd_ms = (t * (chunk_k / 32)) as i64;
                            pa.xdiv = 1;
                            pa.y = sc.oa_raw.as_mut_ptr();
                            pa.y_ms = (t * o_lora) as i64;
                            pa.rows = o_lora as c_int;
                            pa.k = chunk_k as c_int;
                            pa.nt = t as c_int;
                            check(unsafe { ffi::pym_mv(lw.wo_a.fmt, EPI_NONE, &pa, og_h as c_int, s) })
                                .map_err(|e| format!("tp2 L{l} wo_a: {}", e.0))?;
                        }
                        let oa_f32 = if t == 1 {
                            check(unsafe { ffi::pym_quant_act(sc.oa_raw.as_ptr(), sc.oa_q.as_mut_ptr(), sc.oa_d.as_mut_ptr(), oa_dim as c_int, 1, oa_dim as i64, s) })
                                .map_err(|e| format!("tp2 L{l} oa quant: {}", e.0))?;
                            sc.oa_raw.as_ptr()
                        } else if t >= 16 && cublas_enabled() {
                            check(unsafe { ffi::pym_transpose_groups_f32(sc.oa_raw.as_ptr(), sc.exp_ys.as_mut_ptr(), og_h as c_int, o_lora as c_int, t as c_int, s) })
                                .map_err(|e| format!("tp2 L{l} oa transpose_groups: {}", e.0))?;
                            sc.exp_ys.as_ptr()
                        } else {
                            check(unsafe { ffi::pym_quant_act_groups(sc.oa_raw.as_ptr(), sc.oa_q.as_mut_ptr(), sc.oa_d.as_mut_ptr(), og_h as c_int, o_lora as c_int, t as c_int, s) })
                                .map_err(|e| format!("tp2 L{l} oa quant_groups: {}", e.0))?;
                            std::ptr::null()
                        };
                        lw.wo_b.mul(oa_f32, sc.oa_q.as_ptr(), sc.oa_d.as_ptr(), sc.sub_partial.as_mut_ptr(), t, s)?;
                        if g == 0 && do_inner_prof {
                            cu(unsafe { cudaEventRecord(sc.ev_prof[1].raw, s) }, "prof ev1")?;
                        }
                        Ok(())
                    };
                    let (win0_sl, win1_sl) = win_tp2.split_at_mut(1);
                    let (comp0_sl, comp1_sl) = comp_tp2.split_at_mut(1);
                    let sc0 = &self.scratch[0];
                    let sc1 = &self.scratch[1];
                    let lw0 = &layers_tp2[0][l];
                    let lw1 = &layers_tp2[1][l];
                    self.gpu1_launcher.as_mut().unwrap().join(
                        || {
                            set_dev(0)?;
                            run_s1(0, sc0, lw0, &mut win0_sl[0], &mut comp0_sl[0])
                        },
                        || run_s1(1, sc1, lw1, &mut win1_sl[0], &mut comp1_sl[0]),
                    )?;
                }
                if is_kv_src {
                    shared_comp_layer = Some(l);
                }
                has_cidx = next_has_cidx;
                has_cand_pool = next_has_cand_pool;
                cand_k_used = next_cand_k_used;

                // ---- All-Reduce #1 (Attention sub_partial -> sub_out, or fused AR1 + HC Attn Post -> h_b for t <= 2)
                {
                    let comm = self.tp2_comm.as_mut().unwrap();
                    if use_fused_ar_hc {
                        comm.reduce_both_hc_post(
                            self.scratch[0].sub_partial.as_ptr(),
                            self.scratch[0].sub_out.as_mut_ptr(),
                            self.scratch[0].h_a.as_ptr(),
                            self.scratch[0].post.as_ptr(),
                            self.scratch[0].comb.as_ptr(),
                            self.scratch[0].h_b.as_mut_ptr(),
                            self.scratch[0].stream.raw,
                            self.scratch[1].sub_partial.as_ptr(),
                            self.scratch[1].sub_out.as_mut_ptr(),
                            self.scratch[1].h_a.as_ptr(),
                            self.scratch[1].post.as_ptr(),
                            self.scratch[1].comb.as_ptr(),
                            self.scratch[1].h_b.as_mut_ptr(),
                            self.scratch[1].stream.raw,
                            d,
                            t,
                        )?;
                    } else {
                        let use_dma_ar = t >= 16 && self.scratch[0].q_raw.bytes >= t * d * 4 && self.scratch[1].q_raw.bytes >= t * d * 4;
                        comm.reduce_both_dma_pipe(
                            self.scratch[0].sub_partial.as_ptr(),
                            self.scratch[0].sub_out.as_mut_ptr(),
                            self.scratch[0].stream.raw,
                            self.scratch[0].copy_stream.raw,
                            if use_dma_ar { Some(self.scratch[0].q_raw.as_mut_ptr()) } else { None },
                            self.scratch[1].sub_partial.as_ptr(),
                            self.scratch[1].sub_out.as_mut_ptr(),
                            self.scratch[1].stream.raw,
                            self.scratch[1].copy_stream.raw,
                            if use_dma_ar { Some(self.scratch[1].q_raw.as_mut_ptr()) } else { None },
                            t * d,
                        )?;
                    }
                }

                // ---- Stage 2 + Stage 3 + Stage 4 (merged into a single Gpu1Launcher::join to cut 40 thread wakeups/token):
                // GPU0: HC Attn Post + HC FFN Pre + xn D2H + Router Gate + route + signal_flag + shared #0 + even experts
                // GPU1: HC Attn Post + HC FFN Pre + Router Gate + route + shared #1 + odd experts + optional AR2 + HC post
                let (seq2, slot2) = self.tp2_comm.as_mut().unwrap().next_seq();
                let gpu1_ar2_plan = self.tp2_comm.as_ref().unwrap().plan_reduce_one(1, seq2, slot2)?;
                let wait_flag_val: u32 = if need_cpu_check {
                    self.flag_seq = self.flag_seq.wrapping_add(1).max(1);
                    self.flag_seq
                } else {
                    0
                };
                let mut attn_el = 0u64;
                let mut t_rs0 = std::time::Instant::now();
                {
                    let do_xn_d2h = need_cpu_check && self.cpu_lane.is_some();
                    let h_xn_p = SendMutPtr(self.h_xn.host_mut::<c_void>());
                    let run_s2 = |g: usize, sc: &GpuScratch, lw: &GpuLayerW| -> Result<(), String> {
                        let s = sc.stream.raw;
                        if g == 0 && do_inner_prof {
                            cu(unsafe { cudaEventRecord(sc.ev_prof[2].raw, s) }, "prof ev2")?;
                        }
                        if !use_fused_ar_hc {
                            check(unsafe { ffi::pym_hc_post(sc.sub_out.as_ptr(), sc.h_a.as_ptr(), sc.post.as_ptr(), sc.comb.as_ptr(), sc.h_b.as_mut_ptr(), d as c_int, t as c_int, s) })
                                .map_err(|e| format!("tp2 L{l} hc_post attn: {}", e.0))?;
                        }
                        check(unsafe {
                            ffi::pym_hc_mixes_pre_wt(
                                sc.h_b.as_ptr(),
                                lw.hc_ffn.fnm.as_ptr(),
                                lw.hc_ffn.fnm_wt,
                                sc.mixes.as_mut_ptr(),
                                lw.hc_ffn.scale.as_ptr(),
                                lw.hc_ffn.base.as_ptr(),
                                lw.ffn_norm.as_ptr(),
                                sc.post.as_mut_ptr(),
                                sc.comb.as_mut_ptr(),
                                sc.xn.as_mut_ptr(),
                                sc.xq.as_mut_ptr(),
                                sc.xd.as_mut_ptr(),
                                d as c_int,
                                24,
                                eps,
                                hc_eps,
                                sinkhorn_iters,
                                0,
                                sc.pre_b.as_ptr(),
                                sc.pre_a.as_mut_ptr(),
                                t as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} hc_mixes_pre ffn: {}", e.0))?;
                        if (g == 0 && do_xn_d2h) || use_shared_aux {
                            cu(unsafe { cudaEventRecord(sc.ev_xn.raw, s) }, "tp2 record ev_xn")?;
                        }
                        if g == 0 && do_xn_d2h {
                            cu(unsafe { cudaStreamWaitEvent(sc.copy_stream.raw, sc.ev_xn.raw, 0) }, "tp2 wait ev_xn")?;
                            cu(unsafe { cudaMemcpyAsync(h_xn_p.get(), sc.xn.as_ptr(), t * d * 4, CUDA_MEMCPY_D2H, sc.copy_stream.raw) }, "tp2 xn D2H")?;
                        }
                        lw.gate.mul(sc.xn.as_ptr(), sc.xq.as_ptr(), sc.xd.as_ptr(), sc.router_logits.as_mut_ptr(), t, s)?;
                        Ok(())
                    };
                    let caches_tp2 = self.caches_tp2.as_ref().unwrap();
                    let sc0 = &self.scratch[0];
                    let sc1 = &self.scratch[1];
                    let lw0 = &layers_tp2[0][l];
                    let lw1 = &layers_tp2[1][l];
                    let weights_scale = self.model.cfg.moe.weights_scale;
                    let h_eidx_dev = self.h_eidx.dev_mut::<c_int>();
                    let h_ew_dev = self.h_ew.dev_mut::<f32>();
                    let h_miss_dev = self.h_miss.dev_mut::<u32>();
                    let h_flag_dev = self.h_flag.dev_mut::<u32>();
                    let d_tg0 = caches_tp2[0][l].d_tg.as_ptr::<*const u8>();
                    let d_tu0 = caches_tp2[0][l].d_tu.as_ptr::<*const u8>();
                    let d_td0 = caches_tp2[0][l].d_td.as_ptr::<*const u8>();
                    let d_tg1 = caches_tp2[1][l].d_tg.as_ptr::<*const u8>() as usize;
                    let d_tu1 = caches_tp2[1][l].d_tu.as_ptr::<*const u8>() as usize;
                    let d_td1 = caches_tp2[1][l].d_td.as_ptr::<*const u8>() as usize;

                    let f0 = || -> Result<(), String> {
                        set_dev(0)?;
                        run_s2(0, sc0, lw0)?;
                        attn_el = t_layer0.elapsed().as_micros() as u64;
                        t_rs0 = std::time::Instant::now();
                        let s0 = sc0.stream.raw;
                        check(unsafe {
                            ffi::pym_route_topk(
                                sc0.router_logits.as_ptr(),
                                lw0.gate_bias.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                weights_scale,
                                ne as c_int,
                                k as c_int,
                                h_eidx_dev,
                                h_ew_dev,
                                d_tg0,
                                d_tu0,
                                d_td0,
                                sc0.og.as_mut_ptr(),
                                sc0.ou.as_mut_ptr(),
                                sc0.od.as_mut_ptr(),
                                h_miss_dev,
                                t as c_int,
                                s0,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} GPU0 route_topk: {}", e.0))?;
                        if do_inner_prof {
                            cu(unsafe { cudaEventRecord(sc0.ev_prof[3].raw, s0) }, "prof ev3")?;
                        }
                        if need_cpu_check {
                            cu(unsafe { cudaEventRecord(sc0.ev_route.raw, s0) }, "tp2 record ev_route")?;
                            cu(unsafe { cudaStreamWaitEvent(sc0.copy_stream.raw, sc0.ev_route.raw, 0) }, "tp2 wait ev_route")?;
                            check(unsafe { ffi::pym_signal_flag(h_flag_dev, wait_flag_val, sc0.copy_stream.raw) })
                                .map_err(|e| format!("tp2 L{l} signal_flag: {}", e.0))?;
                        }
                        // GPU0 Shared Expert half #0 (overlapped on aux_stream for t < 16)
                        {
                            let sh_g_ptr = lw0.shared_gu_ptrs.as_ptr::<*const u8>();
                            let sh_u_ptr = unsafe { sh_g_ptr.add(1) };
                            let mut ps = PymMv::default();
                            ps.wptrs = sh_g_ptr;
                            ps.wptrs2 = sh_u_ptr;
                            let sh_h0 = lw0.shared_gate.rows;
                            if t >= 16 && cublas_enabled() {
                                lw0.shared_gate.mul(sc0.xn.as_ptr(), sc0.xq.as_ptr(), sc0.xd.as_ptr(), sc0.sh_mid.as_mut_ptr(), t, s0)?;
                                lw0.shared_up.mul(sc0.xn.as_ptr(), sc0.xq.as_ptr(), sc0.xd.as_ptr(), sc0.sh_up.as_mut_ptr(), t, s0)?;
                                check(unsafe { ffi::pym_swiglu_pair_f32(sc0.sh_mid.as_ptr(), sc0.sh_up.as_ptr(), sc0.sh_mid.as_mut_ptr(), (t * sh_h0) as c_int, lw0.shared_limit, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 shared swiglu f32: {}", e.0))?;
                                lw0.shared_down.mul(sc0.sh_mid.as_ptr(), sc0.sh_mq.as_ptr(), sc0.sh_md.as_ptr(), sc0.sh_out.as_mut_ptr(), t, s0)?;
                            } else {
                                let sh_s0 = if use_shared_aux {
                                    cu(unsafe { cudaStreamWaitEvent(sc0.aux_stream.raw, sc0.ev_xn.raw, 0) }, "tp2 GPU0 aux wait ev_xn")?;
                                    sc0.aux_stream.raw
                                } else {
                                    s0
                                };
                                ps.xq = sc0.xq.as_ptr();
                                ps.xd = sc0.xd.as_ptr();
                                ps.y = sc0.sh_mid.as_mut_ptr();
                                ps.limit = lw0.shared_limit;
                                ps.rows = sh_h0 as c_int;
                                ps.k = d as c_int;
                                ps.nt = t as c_int;
                                check(unsafe { ffi::pym_mv(lw0.shared_gate.fmt, EPI_SWIGLU, &ps, 1, sh_s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 shared swiglu: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act(sc0.sh_mid.as_ptr(), sc0.sh_mq.as_mut_ptr(), sc0.sh_md.as_mut_ptr(), sh_h0 as c_int, t as c_int, sh_h0 as i64, sh_s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 shared quant: {}", e.0))?;
                                lw0.shared_down.mul(sc0.sh_mid.as_ptr(), sc0.sh_mq.as_ptr(), sc0.sh_md.as_ptr(), sc0.sh_out.as_mut_ptr(), t, sh_s0)?;
                                if use_shared_aux {
                                    cu(unsafe { cudaEventRecord(sc0.ev_shared_done.raw, sh_s0) }, "tp2 GPU0 record ev_shared_done")?;
                                }
                            }
                        }
                        // GPU0 Even Routed Experts (skipped when use_roofline_split; runs via BF16 TC below)
                        if !use_roofline_split {
                            assert!(t <= sc0.exp_t, "non-roofline GPU0 MoE requires t ({t}) <= exp_t ({})", sc0.exp_t);
                            if use_dedup {
                                check(unsafe {
                                    ffi::pym_dedup_hits(
                                        h_eidx_dev as *const c_int,
                                        sc0.og.as_ptr(),
                                        sc0.ou.as_ptr(),
                                        sc0.od.as_ptr(),
                                        sc0.ug.as_mut_ptr(),
                                        sc0.uu.as_mut_ptr(),
                                        sc0.ud.as_mut_ptr(),
                                        sc0.u_off.as_mut_ptr(),
                                        sc0.u_cnt.as_mut_ptr(),
                                        sc0.u_toks.as_mut_ptr(),
                                        sc0.hit_pos.as_mut_ptr(),
                                        sc0.d_nhits.as_mut_ptr(),
                                        tk,
                                        k as c_int,
                                        s0,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} GPU0 dedup_hits: {}", e.0))?;
                                let mut p1 = PymMv::default();
                                p1.wptrs = sc0.ug.as_ptr::<*const u8>();
                                p1.wptrs2 = sc0.uu.as_ptr::<*const u8>();
                                p1.xq = sc0.xq.as_ptr::<i8>();
                                p1.xd = sc0.xd.as_ptr::<f32>();
                                p1.xdiv = 1 << 30;
                                p1.y = sc0.exp_mid.as_mut_ptr();
                                p1.limit = lw0.exp_limit;
                                p1.rows = inter as c_int;
                                p1.k = d as c_int;
                                p1.nt = t as c_int;
                                check(unsafe { ffi::pym_mv_grouped(lw0.exp_fmt[0], EPI_SWIGLU, &p1, sc0.u_off.as_ptr(), sc0.u_cnt.as_ptr(), sc0.u_toks.as_ptr(), nmat_dedup, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp swiglu dedup: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act_masked(sc0.exp_mid.as_ptr(), sc0.exp_mq.as_mut_ptr(), sc0.exp_md.as_mut_ptr(), inter as c_int, tk, sc0.d_nhits.as_ptr(), inter as i64, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp quant dedup: {}", e.0))?;
                                let mut p2 = PymMv::default();
                                p2.wptrs = sc0.ud.as_ptr::<*const u8>();
                                p2.xq = sc0.exp_mq.as_ptr();
                                p2.xd = sc0.exp_md.as_ptr();
                                p2.xdiv = 1;
                                p2.y = sc0.exp_ys.as_mut_ptr::<f32>();
                                p2.rows = d as c_int;
                                p2.k = inter as c_int;
                                p2.nt = t as c_int;
                                check(unsafe { ffi::pym_mv_grouped(lw0.exp_fmt[2], EPI_NONE, &p2, sc0.u_off.as_ptr(), sc0.u_cnt.as_ptr(), std::ptr::null(), nmat_dedup, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp down dedup: {}", e.0))?;
                            } else {
                                let mut p1 = PymMv::default();
                                p1.wptrs = sc0.og.as_ptr::<*const u8>();
                                p1.wptrs2 = sc0.ou.as_ptr::<*const u8>();
                                p1.xq = sc0.xq.as_ptr::<i8>();
                                p1.xd = sc0.xd.as_ptr::<f32>();
                                p1.xq_ms = d as i64;
                                p1.xd_ms = (d / 32) as i64;
                                p1.xdiv = k as c_int;
                                p1.y = sc0.exp_mid.as_mut_ptr();
                                p1.y_ms = inter as i64;
                                p1.limit = lw0.exp_limit;
                                p1.rows = inter as c_int;
                                p1.k = d as c_int;
                                p1.nt = 1;
                                check(unsafe { ffi::pym_mv(lw0.exp_fmt[0], EPI_SWIGLU, &p1, tk, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp swiglu: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act_ptrs(sc0.exp_mid.as_ptr(), sc0.exp_mq.as_mut_ptr(), sc0.exp_md.as_mut_ptr(), inter as c_int, tk, sc0.od.as_ptr::<*const u8>(), inter as i64, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp quant: {}", e.0))?;
                                let mut p2 = PymMv::default();
                                p2.wptrs = sc0.od.as_ptr::<*const u8>();
                                p2.xq = sc0.exp_mq.as_ptr();
                                p2.xd = sc0.exp_md.as_ptr();
                                p2.xq_ms = inter as i64;
                                p2.xd_ms = (inter / 32) as i64;
                                p2.xdiv = 1;
                                p2.y = sc0.exp_ys.as_mut_ptr::<f32>();
                                p2.y_ms = d as i64;
                                p2.rw = h_ew_dev as *const f32;
                                p2.rw_ms = 1;
                                p2.rows = d as c_int;
                                p2.k = inter as c_int;
                                p2.nt = 1;
                                check(unsafe { ffi::pym_mv(lw0.exp_fmt[2], EPI_SCALE, &p2, tk, s0) })
                                    .map_err(|e| format!("tp2 L{l} GPU0 exp scale: {}", e.0))?;
                            }
                        }
                        if do_inner_prof {
                            cu(unsafe { cudaEventRecord(sc0.ev_prof[4].raw, s0) }, "prof ev4")?;
                        }
                        Ok(())
                    };

                    let f1 = || -> Result<(), String> {
                        run_s2(1, sc1, lw1)?;
                        let s1 = sc1.stream.raw;
                        check(unsafe {
                            ffi::pym_route_topk(
                                sc1.router_logits.as_ptr(),
                                lw1.gate_bias.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                weights_scale,
                                ne as c_int,
                                k as c_int,
                                sc1.d_eidx.as_mut_ptr(),
                                sc1.d_ew.as_mut_ptr(),
                                d_tg1 as *const *const u8,
                                d_tu1 as *const *const u8,
                                d_td1 as *const *const u8,
                                sc1.og.as_mut_ptr(),
                                sc1.ou.as_mut_ptr(),
                                sc1.od.as_mut_ptr(),
                                sc1.d_miss.as_mut_ptr(),
                                t as c_int,
                                s1,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} GPU1 route_topk: {}", e.0))?;
                        // GPU1 Shared Expert half #1 (overlapped on aux_stream for t < 16)
                        {
                            let sh_g_ptr = lw1.shared_gu_ptrs.as_ptr::<*const u8>();
                            let sh_u_ptr = unsafe { sh_g_ptr.add(1) };
                            let mut ps = PymMv::default();
                            ps.wptrs = sh_g_ptr;
                            let sh_h1 = lw1.shared_gate.rows;
                            if t >= 16 && cublas_enabled() {
                                lw1.shared_gate.mul(sc1.xn.as_ptr(), sc1.xq.as_ptr(), sc1.xd.as_ptr(), sc1.sh_mid.as_mut_ptr(), t, s1)?;
                                lw1.shared_up.mul(sc1.xn.as_ptr(), sc1.xq.as_ptr(), sc1.xd.as_ptr(), sc1.sh_up.as_mut_ptr(), t, s1)?;
                                check(unsafe { ffi::pym_swiglu_pair_f32(sc1.sh_mid.as_ptr(), sc1.sh_up.as_ptr(), sc1.sh_mid.as_mut_ptr(), (t * sh_h1) as c_int, lw1.shared_limit, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 shared swiglu f32: {}", e.0))?;
                                lw1.shared_down.mul(sc1.sh_mid.as_ptr(), sc1.sh_mq.as_ptr(), sc1.sh_md.as_ptr(), sc1.sh_out.as_mut_ptr(), t, s1)?;
                            } else {
                                let sh_s1 = if use_shared_aux {
                                    cu(unsafe { cudaStreamWaitEvent(sc1.aux_stream.raw, sc1.ev_xn.raw, 0) }, "tp2 GPU1 aux wait ev_xn")?;
                                    sc1.aux_stream.raw
                                } else {
                                    s1
                                };
                                ps.wptrs2 = sh_u_ptr;
                                ps.xq = sc1.xq.as_ptr();
                                ps.xd = sc1.xd.as_ptr();
                                ps.y = sc1.sh_mid.as_mut_ptr();
                                ps.limit = lw1.shared_limit;
                                ps.rows = sh_h1 as c_int;
                                ps.k = d as c_int;
                                ps.nt = t as c_int;
                                check(unsafe { ffi::pym_mv(lw1.shared_gate.fmt, EPI_SWIGLU, &ps, 1, sh_s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 shared swiglu: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act(sc1.sh_mid.as_ptr(), sc1.sh_mq.as_mut_ptr(), sc1.sh_md.as_mut_ptr(), sh_h1 as c_int, t as c_int, sh_h1 as i64, sh_s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 shared quant: {}", e.0))?;
                                lw1.shared_down.mul(sc1.sh_mid.as_ptr(), sc1.sh_mq.as_ptr(), sc1.sh_md.as_ptr(), sc1.sh_out.as_mut_ptr(), t, sh_s1)?;
                                if use_shared_aux {
                                    cu(unsafe { cudaEventRecord(sc1.ev_shared_done.raw, sh_s1) }, "tp2 GPU1 record ev_shared_done")?;
                                }
                            }
                        }
                        // GPU1 Odd Routed Experts (skipped when use_roofline_split; runs via BF16 TC below)
                        if !use_roofline_split {
                            assert!(t <= sc1.exp_t, "non-roofline GPU1 MoE requires t ({t}) <= exp_t ({})", sc1.exp_t);
                            if use_dedup {
                                check(unsafe {
                                    ffi::pym_dedup_hits(
                                        sc1.d_eidx.as_ptr(),
                                        sc1.og.as_ptr(),
                                        sc1.ou.as_ptr(),
                                        sc1.od.as_ptr(),
                                        sc1.ug.as_mut_ptr(),
                                        sc1.uu.as_mut_ptr(),
                                        sc1.ud.as_mut_ptr(),
                                        sc1.u_off.as_mut_ptr(),
                                        sc1.u_cnt.as_mut_ptr(),
                                        sc1.u_toks.as_mut_ptr(),
                                        sc1.hit_pos.as_mut_ptr(),
                                        sc1.d_nhits.as_mut_ptr(),
                                        tk,
                                        k as c_int,
                                        s1,
                                    )
                                })
                                .map_err(|e| format!("tp2 L{l} GPU1 dedup_hits: {}", e.0))?;
                                let mut p1 = PymMv::default();
                                p1.wptrs = sc1.ug.as_ptr::<*const u8>();
                                p1.wptrs2 = sc1.uu.as_ptr::<*const u8>();
                                p1.xq = sc1.xq.as_ptr::<i8>();
                                p1.xd = sc1.xd.as_ptr::<f32>();
                                p1.xdiv = 1 << 30;
                                p1.y = sc1.exp_mid.as_mut_ptr();
                                p1.limit = lw1.exp_limit;
                                p1.rows = inter as c_int;
                                p1.k = d as c_int;
                                p1.nt = t as c_int;
                                check(unsafe { ffi::pym_mv_grouped(lw1.exp_fmt[0], EPI_SWIGLU, &p1, sc1.u_off.as_ptr(), sc1.u_cnt.as_ptr(), sc1.u_toks.as_ptr(), nmat_dedup, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp swiglu dedup: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act_masked(sc1.exp_mid.as_ptr(), sc1.exp_mq.as_mut_ptr(), sc1.exp_md.as_mut_ptr(), inter as c_int, tk, sc1.d_nhits.as_ptr(), inter as i64, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp quant dedup: {}", e.0))?;
                                let mut p2 = PymMv::default();
                                p2.wptrs = sc1.ud.as_ptr::<*const u8>();
                                p2.xq = sc1.exp_mq.as_ptr();
                                p2.xd = sc1.exp_md.as_ptr();
                                p2.xdiv = 1;
                                p2.y = sc1.exp_ys.as_mut_ptr::<f32>();
                                p2.rows = d as c_int;
                                p2.k = inter as c_int;
                                p2.nt = t as c_int;
                                check(unsafe { ffi::pym_mv_grouped(lw1.exp_fmt[2], EPI_NONE, &p2, sc1.u_off.as_ptr(), sc1.u_cnt.as_ptr(), std::ptr::null(), nmat_dedup, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp down dedup: {}", e.0))?;
                                if use_shared_aux {
                                    cu(unsafe { cudaStreamWaitEvent(s1, sc1.ev_shared_done.raw, 0) }, "tp2 GPU1 wait ev_shared_done")?;
                                }
                                check(unsafe {
                                    ffi::pym_moe_combine_dedup(sc1.exp_ys.as_ptr(), sc1.hit_pos.as_ptr(), sc1.d_ew.as_ptr(), sc1.sh_out.as_ptr(), std::ptr::null(), sc1.sub_partial.as_mut_ptr(), d as c_int, k as c_int, t as c_int, s1)
                                })
                                .map_err(|e| format!("tp2 L{l} GPU1 moe_combine_dedup: {}", e.0))?;
                            } else {
                                let mut p1 = PymMv::default();
                                p1.wptrs = sc1.og.as_ptr::<*const u8>();
                                p1.wptrs2 = sc1.ou.as_ptr::<*const u8>();
                                p1.xq = sc1.xq.as_ptr::<i8>();
                                p1.xd = sc1.xd.as_ptr::<f32>();
                                p1.xq_ms = d as i64;
                                p1.xd_ms = (d / 32) as i64;
                                p1.xdiv = k as c_int;
                                p1.y = sc1.exp_mid.as_mut_ptr();
                                p1.y_ms = inter as i64;
                                p1.limit = lw1.exp_limit;
                                p1.rows = inter as c_int;
                                p1.k = d as c_int;
                                p1.nt = 1;
                                check(unsafe { ffi::pym_mv(lw1.exp_fmt[0], EPI_SWIGLU, &p1, tk, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp swiglu: {}", e.0))?;
                                check(unsafe { ffi::pym_quant_act_ptrs(sc1.exp_mid.as_ptr(), sc1.exp_mq.as_mut_ptr(), sc1.exp_md.as_mut_ptr(), inter as c_int, tk, sc1.od.as_ptr::<*const u8>(), inter as i64, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp quant: {}", e.0))?;
                                let mut p2 = PymMv::default();
                                p2.wptrs = sc1.od.as_ptr::<*const u8>();
                                p2.xq = sc1.exp_mq.as_ptr();
                                p2.xd = sc1.exp_md.as_ptr();
                                p2.xq_ms = inter as i64;
                                p2.xd_ms = (inter / 32) as i64;
                                p2.xdiv = 1;
                                p2.y = sc1.exp_ys.as_mut_ptr::<f32>();
                                p2.y_ms = d as i64;
                                p2.rw = sc1.d_ew.as_ptr::<f32>();
                                p2.rw_ms = 1;
                                p2.rows = d as c_int;
                                p2.k = inter as c_int;
                                p2.nt = 1;
                                check(unsafe { ffi::pym_mv(lw1.exp_fmt[2], EPI_SCALE, &p2, tk, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 exp scale: {}", e.0))?;
                                if use_shared_aux {
                                    cu(unsafe { cudaStreamWaitEvent(s1, sc1.ev_shared_done.raw, 0) }, "tp2 GPU1 wait ev_shared_done")?;
                                }
                                if !use_roofline_split && !use_verify_steal && use_fused_ar_hc && t == 1 {
                                    gpu1_ar2_plan.launch_moe_hc_post(
                                        sc1.exp_ys.as_ptr(),
                                        sc1.og.as_ptr(),
                                        sc1.sh_out.as_ptr(),
                                        std::ptr::null(),
                                        k,
                                        sc1.sub_partial.as_mut_ptr(),
                                        sc1.sub_out.as_mut_ptr(),
                                        sc1.h_b.as_ptr(),
                                        sc1.post.as_ptr(),
                                        sc1.comb.as_ptr(),
                                        sc1.h_a.as_mut_ptr(),
                                        d,
                                        t,
                                        s1,
                                    )?;
                                } else {
                                    check(unsafe {
                                        ffi::pym_moe_combine(sc1.exp_ys.as_ptr(), sc1.og.as_ptr(), sc1.sh_out.as_ptr(), std::ptr::null(), sc1.sub_partial.as_mut_ptr(), d as c_int, k as c_int, t as c_int, s1)
                                    })
                                    .map_err(|e| format!("tp2 L{l} GPU1 moe_combine: {}", e.0))?;
                                }
                            }
                        }
                        // When !use_roofline_split && !use_verify_steal, GPU1 publishes its partial sum and waits on GPU0 in-kernel with zero CPU wait!
                        if !use_roofline_split && !use_verify_steal && !(use_fused_ar_hc && t == 1 && !use_dedup) {
                            if use_fused_ar_hc {
                                gpu1_ar2_plan.launch_hc_post(
                                    sc1.sub_partial.as_ptr(),
                                    sc1.sub_out.as_mut_ptr(),
                                    sc1.h_b.as_ptr(),
                                    sc1.post.as_ptr(),
                                    sc1.comb.as_ptr(),
                                    sc1.h_a.as_mut_ptr(),
                                    d,
                                    t,
                                    s1,
                                )?;
                            } else {
                                gpu1_ar2_plan.launch(sc1.sub_partial.as_ptr(), sc1.sub_out.as_mut_ptr(), s1, t * d, None)?;
                                check(unsafe { ffi::pym_hc_post(sc1.sub_out.as_ptr(), sc1.h_b.as_ptr(), sc1.post.as_ptr(), sc1.comb.as_ptr(), sc1.h_a.as_mut_ptr(), d as c_int, t as c_int, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 hc_post ffn: {}", e.0))?;
                            }
                        }
                        Ok(())
                    };

                    self.gpu1_launcher.as_mut().unwrap().join(f0, f1)?;
                }
                if is_decode {
                    self.profile.attn_us += attn_el;
                } else if is_verify {
                    self.profile.v_attn_us += attn_el;
                }

                // Spin-wait on h_flag (~2.5 us)
                if need_cpu_check {
                    let flag = unsafe { AtomicU32::from_ptr(self.h_flag.host_mut::<u32>()) };
                    let mut spins = 0u32;
                    while flag.load(Ordering::Acquire) != wait_flag_val {
                        spins += 1;
                        if spins < 20_000_000 {
                            std::hint::spin_loop();
                        } else {
                            self.scratch[0].copy_stream.sync()?;
                            break;
                        }
                    }
                    let rs_el = t_rs0.elapsed().as_micros() as u64;
                    if is_decode {
                        self.profile.route_sync_us += rs_el;
                    } else if is_verify {
                        self.profile.v_route_sync_us += rs_el;
                    } else if t >= 256 {
                        pf_route_sync_us += rs_el;
                    }
                }

                // Parse routing & run 4-NUMA CPU lane (or Breakthrough #3 Roofline-Split Hybrid Prefill for t >= 16)
                let t_cm0 = std::time::Instant::now();
                let mut has_cpu_misses = false;
                let mut acc_used = [false; 2];
                let mut gpu1_ar2_launched = false;
                all_picked.clear();
                all_picked_w.clear();
                miss_picks.clear();
                if need_cpu_check {
                    let caches_tp2 = self.caches_tp2.as_ref().unwrap();
                    let eidx_s = unsafe { std::slice::from_raw_parts(self.h_eidx.host_ptr::<c_int>(), t * k) };
                    let ew_s = unsafe { std::slice::from_raw_parts(self.h_ew.host_ptr::<f32>(), t * k) };
                    let mut hit_picks: [Vec<(usize, i32, f32)>; 2] = [Vec::new(), Vec::new()];
                    for tok in 0..t {
                        for j in 0..k {
                            let m = tok * k + j;
                            let e = eidx_s[m] as usize;
                            all_picked.push(e);
                            all_picked_w.push(ew_s[m]);
                            if self.routing_on {
                                routing[(tok * nl + l) * k + j] = e as u16;
                            }
                            let owner = e & 1;
                            if caches_tp2[owner][l].expert_slot[e].is_none() {
                                miss_picks.push(LanePick { expert: e as u32, token: tok as u16, weight: ew_s[m] });
                            } else if use_roofline_split {
                                hit_picks[owner].push((e, tok as i32, ew_s[m]));
                            }
                        }
                    }
                    if use_roofline_split {
                        // Breakthrough #3 + Run 23: Online Roofline-Split Hybrid Prefill (100% lossless)
                        // 1) Cached VRAM experts run via BF16 Tensor Cores into cold_acc (skipping slow int8 mv_grouped);
                        // 2) Heavy cold experts (>= prefill_gpu_min_toks) stream over PCIe to GPU0/GPU1 Tensor Cores into cold_acc;
                        // 3) Light cold experts (< prefill_gpu_min_toks) run concurrently on the 4-NUMA CPU lane!
                        let t_cold0 = std::time::Instant::now();
                        miss_picks.sort_unstable_by_key(|p| (p.expert, p.token));
                        let mut heavy_all: Vec<(usize, Vec<(i32, f32)>)> = Vec::new();
                        let mut light_cpu: Vec<LanePick> = Vec::new();
                        let mut idx = 0usize;
                        while idx < miss_picks.len() {
                            let e = miss_picks[idx].expert as usize;
                            let mut end = idx + 1;
                            while end < miss_picks.len() && miss_picks[end].expert as usize == e {
                                end += 1;
                            }
                            if end - idx >= prefill_gpu_min_toks {
                                let grp: Vec<(i32, f32)> = miss_picks[idx..end]
                                    .iter()
                                    .map(|p| (p.token as i32, p.weight))
                                    .collect();
                                heavy_all.push((e, grp));
                                pf_heavy_cnt += 1;
                            } else {
                                light_cpu.extend_from_slice(&miss_picks[idx..end]);
                                pf_light_cnt += 1;
                            }
                            idx = end;
                        }
                        // Deterministic LPT scheduling: largest-m experts first so copy_stream fills the 4-slot cold_w ring
                        // while GPUs compute heavy BF16 TC GEMMs, balancing total token load evenly across GPU0 and GPU1.
                        heavy_all.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
                        let mut heavy_gpu: [Vec<(usize, Vec<(i32, f32)>)>; 2] = [Vec::new(), Vec::new()];
                        let mut heavy_toks = [0usize; 2];
                        for (e, grp) in heavy_all {
                            let g = if heavy_toks[0] <= heavy_toks[1] { 0 } else { 1 };
                            heavy_toks[g] += grp.len();
                            heavy_gpu[g].push((e, grp));
                        }
                        // Launch 4-NUMA CPU lane immediately so it overlaps with BOTH cached TC and heavy cold streaming!
                        let cpu_ticket = if !light_cpu.is_empty() {
                            let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), t * d) };
                            self.cpu_lane.as_mut().map(|lane| lane.submit_parallel(l, t, xn_s, &light_cpu))
                        } else {
                            None
                        };
                        let max_heavy = heavy_gpu[0].len().max(heavy_gpu[1].len());
                        let lw_cpu = &self.model.layers[l];
                        #[derive(Clone, Copy)]
                        struct ColdStageInfo {
                            u_off: usize,
                            d_off: usize,
                            total_w_len: usize,
                            ew_off: usize,
                            m: usize,
                            direct: Option<(usize, usize, usize, usize, usize, usize)>,
                        }
                        // 4-slot host pinned ring + direct-DMA bypass (when mmap is cudaHostRegister'd) or 12-thread stager fallback
                        let submit_stage = |step: usize,
                                            cold_step_base: &[usize; 2],
                                            h_cold_w: &[[PinnedBuf; 4]; 2],
                                            h_cold_meta: &[[PinnedBuf; 4]; 2],
                                            scratch: &[GpuScratch],
                                            pinned_mmap: Option<&PinnedMmapGuard>,
                                            stager: &mut ColdStagerPool|
                         -> Result<([Option<ColdStageInfo>; 2], bool), String> {
                            let mut lens: [Option<ColdStageInfo>; 2] = [None, None];
                            let mut tasks = [ColdCopyTask::default(); COLD_STAGER_THREADS];
                            let mut need_stager = false;
                            let push_split = |tasks: &mut [ColdCopyTask; COLD_STAGER_THREADS], slot: usize, src: usize, dst: usize, len: usize| {
                                let half = (len / 2) & !63;
                                tasks[slot * 2] = ColdCopyTask { src, dst, len: half };
                                tasks[slot * 2 + 1] = ColdCopyTask { src: src + half, dst: dst + half, len: len - half };
                            };
                            for g in 0..2 {
                                if step >= heavy_gpu[g].len() {
                                    continue;
                                }
                                let cur = cold_step_base[g] + step;
                                let hb = cur & 3;
                                let (e, ref grp) = heavy_gpu[g][step];
                                set_dev(g as i32)?;
                                cu(unsafe { cudaEventSynchronize(scratch[g].ev_cold_h2d[hb].raw) }, "cold wait h2d")?;
                                let bg = self.model.set.expert_data(lw_cpu.experts.refs[0], e as u64).map_err(|er| er.to_string())?;
                                let bu = self.model.set.expert_data(lw_cpu.experts.refs[1], e as u64).map_err(|er| er.to_string())?;
                                let bd = self.model.set.expert_data(lw_cpu.experts.refs[2], e as u64).map_err(|er| er.to_string())?;
                                let u_off = bg.len().div_ceil(256) * 256;
                                let d_off = u_off + bu.len().div_ceil(256) * 256;
                                let total_w_len = d_off + bd.len();
                                let all_pinned = pinned_mmap.map_or(false, |pm| {
                                    pm.is_pinned(bg.as_ptr(), bg.len())
                                        && pm.is_pinned(bu.as_ptr(), bu.len())
                                        && pm.is_pinned(bd.as_ptr(), bd.len())
                                });
                                let direct = if all_pinned {
                                    Some((bg.as_ptr() as usize, bg.len(), bu.as_ptr() as usize, bu.len(), bd.as_ptr() as usize, bd.len()))
                                } else {
                                    need_stager = true;
                                    let wp = h_cold_w[g][hb].host_mut::<u8>() as usize;
                                    push_split(&mut tasks, g * 3, bg.as_ptr() as usize, wp, bg.len());
                                    push_split(&mut tasks, g * 3 + 1, bu.as_ptr() as usize, wp + u_off, bu.len());
                                    push_split(&mut tasks, g * 3 + 2, bd.as_ptr() as usize, wp + d_off, bd.len());
                                    None
                                };
                                let ew_off = (grp.len() * 4).div_ceil(16) * 16;
                                unsafe {
                                    let mp = h_cold_meta[g][hb].host_mut::<u8>();
                                    let tp = mp as *mut c_int;
                                    let ep = mp.add(ew_off) as *mut f32;
                                    for (mi, &(tok_i, w_i)) in grp.iter().enumerate() {
                                        *tp.add(mi) = tok_i;
                                        *ep.add(mi) = w_i;
                                    }
                                }
                                lens[g] = Some(ColdStageInfo { u_off, d_off, total_w_len, ew_off, m: grp.len(), direct });
                            }
                            if need_stager {
                                stager.submit(tasks);
                            }
                            Ok((lens, need_stager))
                        };
                        let launch_exp_gu_swiglu = |g: usize,
                                                    sc: &GpuScratch,
                                                    lw: &GpuLayerW,
                                                    wg: *const u8,
                                                    wu: *const u8,
                                                    m: usize,
                                                    tag: &str|
                         -> Result<(), String> {
                            let s = sc.stream.raw;
                            let rc = unsafe {
                                ffi::pym_gemm_f16_swiglu(
                                    lw.exp_fmt[0],
                                    wg,
                                    lw.exp_fmt[1],
                                    wu,
                                    sc.cold_x.as_ptr(),
                                    sc.cold_gu.as_mut_ptr(),
                                    sc.cold_mid.as_mut_ptr(),
                                    inter as c_int,
                                    d as c_int,
                                    m as c_int,
                                    lw.exp_limit,
                                    s,
                                )
                            };
                            if rc == 0 {
                                return Ok(());
                            }
                            if rc != -2 {
                                return Err(format!("tp2 L{l} GPU{g} {tag} gemm_swiglu: cuda {rc}"));
                            }
                            check(unsafe { ffi::pym_gemm_f16(lw.exp_fmt[0], wg, sc.cold_x.as_ptr(), sc.cold_g.as_mut_ptr(), inter as c_int, d as c_int, m as c_int, s) })
                                .map_err(|er| format!("tp2 L{l} GPU{g} {tag} gemm g: {}", er.0))?;
                            check(unsafe { ffi::pym_gemm_f16(lw.exp_fmt[1], wu, sc.cold_x.as_ptr(), sc.cold_u.as_mut_ptr(), inter as c_int, d as c_int, m as c_int, s) })
                                .map_err(|er| format!("tp2 L{l} GPU{g} {tag} gemm u: {}", er.0))?;
                            check(unsafe { ffi::pym_swiglu_pair_f32(sc.cold_g.as_ptr(), sc.cold_u.as_ptr(), sc.cold_mid.as_mut_ptr(), (m * inter) as c_int, lw.exp_limit, s) })
                                .map_err(|er| format!("tp2 L{l} GPU{g} {tag} swiglu: {}", er.0))?;
                            Ok(())
                        };
                        // Default off: Run 50's direct-DMA + early_h2d_done + 4-slot backpressure loop is ~150ms faster on 1024-tok prefill
                        let all_pinned_direct = max_heavy > 0
                            && std::env::var("PYM_ALL_PINNED_DIRECT").ok().as_deref() == Some("1")
                            && self.pinned_mmap.as_ref().map_or(false, |pm| pm.all_pinned);
                        // Kick off DRAM -> pinned staging for heavy step 0 BEFORE cached-expert BF16 TC (fallback path only)
                        let cur_lens_init = if max_heavy > 0 && !all_pinned_direct {
                            Some(submit_stage(0, &cold_step, &self.h_cold_w, &self.h_cold_meta, &self.scratch, self.pinned_mmap.as_deref(), &mut self.cold_stager)?)
                        } else {
                            None
                        };
                        for g in 0..2 {
                            if !hit_picks[g].is_empty() || !heavy_gpu[g].is_empty() {
                                acc_used[g] = true;
                                set_dev(g as i32)?;
                                self.scratch[g].cold_acc.zero(self.scratch[g].stream.raw)?;
                            }
                        }
                        // Run VRAM-resident cached experts via BF16 Tensor Cores (1 batched H2D of toks+ew per GPU)
                        // Overlap step 0 heavy cold expert H2D on copy_stream right after hit metadata H2D so PCIe DMA
                        // runs concurrently with cached-expert BF16 TC compute, and parallelize both GPU launches.
                        let t_ctc0 = std::time::Instant::now();
                        let mut hit_groups: [Vec<(usize, usize, usize, usize, usize)>; 2] = [Vec::new(), Vec::new()];
                        for g in 0..2 {
                            if hit_picks[g].is_empty() {
                                continue;
                            }
                            let sc = &self.scratch[g];
                            set_dev(g as i32)?;
                            // Ensure prior layer's hit_picks H2D finished before overwriting h_hit_toks[g]/h_hit_ew[g]
                            cu(unsafe { cudaEventSynchronize(sc.ev_hit_h2d.raw) }, "hit wait prev h2d")?;
                            hit_picks[g].sort_unstable_by_key(|&(e, tok, _)| (e, tok));
                            let total_hits = hit_picks[g].len();
                            let cache_g = &caches_tp2[g][l];
                            unsafe {
                                let tp = self.h_hit_toks[g].host_mut::<c_int>();
                                let ep = self.h_hit_ew[g].host_mut::<f32>();
                                let mut hi = 0usize;
                                while hi < total_hits {
                                    let e = hit_picks[g][hi].0;
                                    let mut hend = hi + 1;
                                    while hend < total_hits && hit_picks[g][hend].0 == e {
                                        hend += 1;
                                    }
                                    for p in hi..hend {
                                        *tp.add(p) = hit_picks[g][p].1;
                                        *ep.add(p) = hit_picks[g][p].2;
                                    }
                                    hit_groups[g].push((cache_g.h_tg[e] as usize, cache_g.h_tu[e] as usize, cache_g.h_td[e] as usize, hi, hend - hi));
                                    hi = hend;
                                }
                            }
                            let cs = sc.copy_stream.raw;
                            let s = sc.stream.raw;
                            unsafe {
                                cu(cudaMemcpyAsync(sc.u_toks.ptr as *mut c_void, self.h_hit_toks[g].host_ptr(), total_hits * 4, CUDA_MEMCPY_H2D, cs), "hit_toks H2D")?;
                                cu(cudaMemcpyAsync(sc.d_ew.ptr as *mut c_void, self.h_hit_ew[g].host_ptr(), total_hits * 4, CUDA_MEMCPY_H2D, cs), "hit_ew H2D")?;
                                cu(cudaEventRecord(sc.ev_hit_h2d.raw, cs), "hit record h2d")?;
                                cu(cudaStreamWaitEvent(s, sc.ev_hit_h2d.raw, 0), "hit wait h2d")?;
                            }
                        }
                        // Early step == 0 direct-DMA cold H2D on copy_stream (fallback path only)
                        let mut early_h2d_done = [false; 2];
                        if let Some((ref lens0, _)) = cur_lens_init {
                            for g in 0..2 {
                                if let Some(info) = lens0[g] {
                                    if let Some((bgp, bgl, bup, bul, bdp, bdl)) = info.direct {
                                        let cur = cold_step[g];
                                        let hb = cur & 3;
                                        let db = cur & 3;
                                        let sc = &self.scratch[g];
                                        set_dev(g as i32)?;
                                        let cs = sc.copy_stream.raw;
                                        unsafe {
                                            cu(cudaStreamWaitEvent(cs, sc.ev_cold_comp[db].raw, 0), "cold wait comp early")?;
                                            let dst = sc.cold_w[db].ptr as *mut u8;
                                            cu(cudaMemcpyAsync(dst as *mut c_void, bgp as *const c_void, bgl, CUDA_MEMCPY_H2D, cs), "cold_w direct g H2D early")?;
                                            cu(cudaMemcpyAsync(dst.add(info.u_off) as *mut c_void, bup as *const c_void, bul, CUDA_MEMCPY_H2D, cs), "cold_w direct u H2D early")?;
                                            cu(cudaMemcpyAsync(sc.cold_meta[db].ptr as *mut c_void, self.h_cold_meta[g][hb].host_ptr(), info.ew_off + info.m * 4, CUDA_MEMCPY_H2D, cs), "cold_meta H2D early")?;
                                            cu(cudaEventRecord(sc.ev_cold_h2d[hb].raw, cs), "cold record h2d early")?;
                                            cu(cudaMemcpyAsync(dst.add(info.d_off) as *mut c_void, bdp as *const c_void, bdl, CUDA_MEMCPY_H2D, cs), "cold_w direct d H2D early")?;
                                            cu(cudaEventRecord(sc.ev_cold_d_h2d[hb].raw, cs), "cold record d h2d early")?;
                                        }
                                        early_h2d_done[g] = true;
                                    }
                                }
                            }
                        }
                        {
                            let run_cached = |g: usize, sc: &GpuScratch, lw: &GpuLayerW, groups: &[(usize, usize, usize, usize, usize)]| -> Result<(), String> {
                                let s = sc.stream.raw;
                                for &(wg, wu, wd, off, m) in groups {
                                    debug_assert!(m <= sc.max_t);
                                    let toks_p = unsafe { sc.u_toks.as_ptr::<c_int>().add(off) };
                                    let ew_p = unsafe { sc.d_ew.as_ptr::<f32>().add(off) };
                                    check(unsafe { ffi::pym_gather_rows_f32(sc.xn.as_ptr(), toks_p, sc.cold_x.as_mut_ptr(), d as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} hit gather: {}", er.0))?;
                                    launch_exp_gu_swiglu(g, sc, lw, wg as *const u8, wu as *const u8, m, "hit")?;
                                    check(unsafe { ffi::pym_gemm_f16(lw.exp_fmt[2], wd as *const u8, sc.cold_mid.as_ptr(), sc.cold_y.as_mut_ptr(), d as c_int, inter as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} hit gemm d: {}", er.0))?;
                                    check(unsafe { ffi::pym_scatter_add_weighted_f32(sc.cold_y.as_ptr(), toks_p, ew_p, sc.cold_acc.as_mut_ptr(), d as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} hit scatter: {}", er.0))?;
                                }
                                Ok(())
                            };
                            let sc0 = &self.scratch[0];
                            let sc1 = &self.scratch[1];
                            let lw0 = &layers_tp2[0][l];
                            let lw1 = &layers_tp2[1][l];
                            if !hit_groups[0].is_empty() && !hit_groups[1].is_empty() {
                                self.gpu1_launcher.as_mut().unwrap().join(
                                    || {
                                        set_dev(0)?;
                                        run_cached(0, sc0, lw0, &hit_groups[0])
                                    },
                                    || {
                                        set_dev(1)?;
                                        run_cached(1, sc1, lw1, &hit_groups[1])
                                    },
                                )?;
                            } else if !hit_groups[0].is_empty() {
                                set_dev(0)?;
                                run_cached(0, sc0, lw0, &hit_groups[0])?;
                            } else if !hit_groups[1].is_empty() {
                                set_dev(1)?;
                                run_cached(1, sc1, lw1, &hit_groups[1])?;
                            }
                            pf_cached_cnt += hit_groups[0].len() + hit_groups[1].len();
                        }
                        pf_cached_tc_us += t_ctc0.elapsed().as_micros() as u64;
                        // Stream heavy cold experts over PCIe to GPU0 & GPU1 Tensor Cores (accumulating into the same cold_acc)
                        if all_pinned_direct {
                            // Zero-stall async direct-DMA fast path: 1 batched metadata H2D/GPU/layer, zero host sync inside loop,
                            // independent parallel GPU0/GPU1 enqueueing with 4-slot GPU-side hardware ring events.
                            let t_gp0 = std::time::Instant::now();
                            let enqueue_heavy_gpu = |g: usize,
                                                     sc: &GpuScratch,
                                                     lw: &GpuLayerW,
                                                     heavy_list: &[(usize, Vec<(i32, f32)>)],
                                                     h_toks_ptr: usize,
                                                     h_ew_ptr: usize,
                                                     step_base: usize|
                             -> Result<(), String> {
                                if heavy_list.is_empty() {
                                    return Ok(());
                                }
                                set_dev(g as i32)?;
                                let cs = sc.copy_stream.raw;
                                let s = sc.stream.raw;
                                // Wait for previous layer's flat metadata H2D to finish before overwriting pinned host buffers
                                cu(unsafe { cudaEventSynchronize(sc.ev_heavy_meta_h2d.raw) }, "heavy wait prev meta h2d")?;
                                let max_pairs = sc.max_t * k;
                                let mut meta_items: Vec<(usize, usize, usize)> = Vec::with_capacity(heavy_list.len());
                                let mut total_pairs = 0usize;
                                unsafe {
                                    let tp = h_toks_ptr as *mut c_int;
                                    let ep = h_ew_ptr as *mut f32;
                                    for (e, grp) in heavy_list {
                                        let m = grp.len();
                                        if m == 0 {
                                            continue;
                                        }
                                        assert!(m <= sc.max_t, "heavy expert m ({m}) exceeds max_t ({})", sc.max_t);
                                        assert!(total_pairs + m <= max_pairs, "heavy total_pairs ({}) exceeds max_t*k ({max_pairs})", total_pairs + m);
                                        for (mi, &(tok_i, w_i)) in grp.iter().enumerate() {
                                            *tp.add(total_pairs + mi) = tok_i;
                                            *ep.add(total_pairs + mi) = w_i;
                                        }
                                        meta_items.push((*e, total_pairs, m));
                                        total_pairs += m;
                                    }
                                }
                                if meta_items.is_empty() {
                                    return Ok(());
                                }
                                // Close cross-layer WAR hazard on device heavy_toks/heavy_ew before overwriting via copy_stream
                                unsafe {
                                    cu(cudaStreamWaitEvent(cs, sc.ev_heavy_meta_done.raw, 0), "heavy wait prev meta done")?;
                                    cu(cudaMemcpyAsync(sc.heavy_toks.ptr as *mut c_void, h_toks_ptr as *const c_void, total_pairs * 4, CUDA_MEMCPY_H2D, cs), "heavy_toks H2D")?;
                                    cu(cudaMemcpyAsync(sc.heavy_ew.ptr as *mut c_void, h_ew_ptr as *const c_void, total_pairs * 4, CUDA_MEMCPY_H2D, cs), "heavy_ew H2D")?;
                                    cu(cudaEventRecord(sc.ev_heavy_meta_h2d.raw, cs), "heavy record meta h2d")?;
                                    cu(cudaStreamWaitEvent(s, sc.ev_heavy_meta_h2d.raw, 0), "heavy stream wait meta h2d")?;
                                }
                                for (step, &(e, off, m)) in meta_items.iter().enumerate() {
                                    let db = (step_base + step) & 3;
                                    let bg = self.model.set.expert_data(lw_cpu.experts.refs[0], e as u64).map_err(|er| er.to_string())?;
                                    let bu = self.model.set.expert_data(lw_cpu.experts.refs[1], e as u64).map_err(|er| er.to_string())?;
                                    let bd = self.model.set.expert_data(lw_cpu.experts.refs[2], e as u64).map_err(|er| er.to_string())?;
                                    let u_off = bg.len().div_ceil(256) * 256;
                                    let d_off = u_off + bu.len().div_ceil(256) * 256;
                                    unsafe {
                                        cu(cudaStreamWaitEvent(cs, sc.ev_cold_comp[db].raw, 0), "cold wait comp")?;
                                        let dst = sc.cold_w[db].ptr as *mut u8;
                                        cu(cudaMemcpyAsync(dst as *mut c_void, bg.as_ptr() as *const c_void, bg.len(), CUDA_MEMCPY_H2D, cs), "cold_w direct g H2D")?;
                                        cu(cudaMemcpyAsync(dst.add(u_off) as *mut c_void, bu.as_ptr() as *const c_void, bu.len(), CUDA_MEMCPY_H2D, cs), "cold_w direct u H2D")?;
                                        cu(cudaEventRecord(sc.ev_cold_h2d[db].raw, cs), "cold record h2d")?;
                                        cu(cudaMemcpyAsync(dst.add(d_off) as *mut c_void, bd.as_ptr() as *const c_void, bd.len(), CUDA_MEMCPY_H2D, cs), "cold_w direct d H2D")?;
                                        cu(cudaEventRecord(sc.ev_cold_d_h2d[db].raw, cs), "cold record d h2d")?;
                                    }
                                    let wg = sc.cold_w[db].as_ptr::<u8>();
                                    let wu = unsafe { wg.add(u_off) };
                                    let wd = unsafe { wg.add(d_off) };
                                    let toks_p = unsafe { sc.heavy_toks.as_ptr::<c_int>().add(off) };
                                    let ew_p = unsafe { sc.heavy_ew.as_ptr::<f32>().add(off) };
                                    // Launch gather BEFORE waiting on wg+wu H2D to overlap gather with PCIe DMA
                                    check(unsafe { ffi::pym_gather_rows_f32(sc.xn.as_ptr(), toks_p, sc.cold_x.as_mut_ptr(), d as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} cold gather: {}", er.0))?;
                                    cu(unsafe { cudaStreamWaitEvent(s, sc.ev_cold_h2d[db].raw, 0) }, "cold stream wait h2d")?;
                                    launch_exp_gu_swiglu(g, sc, lw, wg, wu, m, "cold")?;
                                    cu(unsafe { cudaStreamWaitEvent(s, sc.ev_cold_d_h2d[db].raw, 0) }, "cold stream wait d h2d")?;
                                    check(unsafe { ffi::pym_gemm_f16(lw.exp_fmt[2], wd, sc.cold_mid.as_ptr(), sc.cold_y.as_mut_ptr(), d as c_int, inter as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} cold gemm d: {}", er.0))?;
                                    check(unsafe { ffi::pym_scatter_add_weighted_f32(sc.cold_y.as_ptr(), toks_p, ew_p, sc.cold_acc.as_mut_ptr(), d as c_int, m as c_int, s) })
                                        .map_err(|er| format!("tp2 L{l} GPU{g} cold scatter: {}", er.0))?;
                                    cu(unsafe { cudaEventRecord(sc.ev_cold_comp[db].raw, s) }, "cold record comp")?;
                                }
                                cu(unsafe { cudaEventRecord(sc.ev_heavy_meta_done.raw, s) }, "heavy record meta done")?;
                                Ok(())
                            };
                            let sc0 = &self.scratch[0];
                            let sc1 = &self.scratch[1];
                            let lw0 = &layers_tp2[0][l];
                            let lw1 = &layers_tp2[1][l];
                            let c0 = cold_step[0];
                            let c1 = cold_step[1];
                            let h_toks0 = self.h_heavy_toks[0].host_mut::<c_int>() as usize;
                            let h_ew0 = self.h_heavy_ew[0].host_mut::<f32>() as usize;
                            let h_toks1 = self.h_heavy_toks[1].host_mut::<c_int>() as usize;
                            let h_ew1 = self.h_heavy_ew[1].host_mut::<f32>() as usize;
                            self.gpu1_launcher.as_mut().unwrap().join(
                                || enqueue_heavy_gpu(0, sc0, lw0, &heavy_gpu[0], h_toks0, h_ew0, c0),
                                || enqueue_heavy_gpu(1, sc1, lw1, &heavy_gpu[1], h_toks1, h_ew1, c1),
                            )?;
                            pf_gpu_us += t_gp0.elapsed().as_micros() as u64;
                            cold_step[0] += heavy_gpu[0].len();
                            cold_step[1] += heavy_gpu[1].len();
                        } else if max_heavy > 0 {
                            let (mut cur_lens, mut cur_need_stager) = cur_lens_init.unwrap();
                            for step in 0..max_heavy {
                                let t_st0 = std::time::Instant::now();
                                if cur_need_stager {
                                    self.cold_stager.wait();
                                }
                                // Kick off staging for step+1 into slot (cur+1)&3 BEFORE launching step on GPU,
                                // overlapping host-to-pinned memcpy with CUDA H2D + BF16 TC launch work!
                                let next_stage = if step + 1 < max_heavy {
                                    Some(submit_stage(step + 1, &cold_step, &self.h_cold_w, &self.h_cold_meta, &self.scratch, self.pinned_mmap.as_deref(), &mut self.cold_stager)?)
                                } else {
                                    None
                                };
                                pf_stage_us += t_st0.elapsed().as_micros() as u64;
                                let t_gp0 = std::time::Instant::now();
                                {
                                    let run_heavy_one = |g: usize,
                                                         info: ColdStageInfo,
                                                         cur: usize,
                                                         skip_h2d: bool,
                                                         sc: &GpuScratch,
                                                         lw: &GpuLayerW,
                                                         h_cold_w_ptr: usize,
                                                         h_cold_meta_ptr: usize|
                                     -> Result<(), String> {
                                        let hb = cur & 3;
                                        let db = cur & 3;
                                        let u_off = info.u_off;
                                        let d_off = info.d_off;
                                        let ew_off = info.ew_off;
                                        let m = info.m;
                                        let cs = sc.copy_stream.raw;
                                        let s = sc.stream.raw;
                                        let split_d = info.direct.is_some();
                                        unsafe {
                                            if skip_h2d {
                                                cu(cudaStreamWaitEvent(s, sc.ev_cold_h2d[hb].raw, 0), "cold stream wait h2d early")?;
                                            } else {
                                                cu(cudaStreamWaitEvent(cs, sc.ev_cold_comp[db].raw, 0), "cold wait comp")?;
                                                if let Some((bgp, bgl, bup, bul, bdp, bdl)) = info.direct {
                                                    // Split g+u+meta vs d H2D so BF16 TC g+u+swiglu overlaps with d PCIe DMA
                                                    let dst = sc.cold_w[db].ptr as *mut u8;
                                                    cu(cudaMemcpyAsync(dst as *mut c_void, bgp as *const c_void, bgl, CUDA_MEMCPY_H2D, cs), "cold_w direct g H2D")?;
                                                    cu(cudaMemcpyAsync(dst.add(u_off) as *mut c_void, bup as *const c_void, bul, CUDA_MEMCPY_H2D, cs), "cold_w direct u H2D")?;
                                                    cu(cudaMemcpyAsync(sc.cold_meta[db].ptr as *mut c_void, h_cold_meta_ptr as *const c_void, ew_off + m * 4, CUDA_MEMCPY_H2D, cs), "cold_meta H2D")?;
                                                    cu(cudaEventRecord(sc.ev_cold_h2d[hb].raw, cs), "cold record h2d")?;
                                                    cu(cudaStreamWaitEvent(s, sc.ev_cold_h2d[hb].raw, 0), "cold stream wait h2d")?;
                                                    cu(cudaMemcpyAsync(dst.add(d_off) as *mut c_void, bdp as *const c_void, bdl, CUDA_MEMCPY_H2D, cs), "cold_w direct d H2D")?;
                                                    cu(cudaEventRecord(sc.ev_cold_d_h2d[hb].raw, cs), "cold record d h2d")?;
                                                } else {
                                                    cu(cudaMemcpyAsync(sc.cold_w[db].ptr as *mut c_void, h_cold_w_ptr as *const c_void, info.total_w_len, CUDA_MEMCPY_H2D, cs), "cold_w H2D")?;
                                                    cu(cudaMemcpyAsync(sc.cold_meta[db].ptr as *mut c_void, h_cold_meta_ptr as *const c_void, ew_off + m * 4, CUDA_MEMCPY_H2D, cs), "cold_meta H2D")?;
                                                    cu(cudaEventRecord(sc.ev_cold_h2d[hb].raw, cs), "cold record h2d")?;
                                                    cu(cudaStreamWaitEvent(s, sc.ev_cold_h2d[hb].raw, 0), "cold stream wait h2d")?;
                                                }
                                            }
                                        }
                                        let wg = sc.cold_w[db].as_ptr::<u8>();
                                        let wu = unsafe { wg.add(u_off) };
                                        let wd = unsafe { wg.add(d_off) };
                                        let toks_p = sc.cold_meta[db].as_ptr::<c_int>();
                                        let ew_p = unsafe { sc.cold_meta[db].as_ptr::<u8>().add(ew_off) as *const f32 };
                                        check(unsafe { ffi::pym_gather_rows_f32(sc.xn.as_ptr(), toks_p, sc.cold_x.as_mut_ptr(), d as c_int, m as c_int, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} cold gather: {}", er.0))?;
                                        launch_exp_gu_swiglu(g, sc, lw, wg, wu, m, "cold")?;
                                        if split_d {
                                            cu(unsafe { cudaStreamWaitEvent(s, sc.ev_cold_d_h2d[hb].raw, 0) }, "cold stream wait d h2d")?;
                                        }
                                        check(unsafe { ffi::pym_gemm_f16(lw.exp_fmt[2], wd, sc.cold_mid.as_ptr(), sc.cold_y.as_mut_ptr(), d as c_int, inter as c_int, m as c_int, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} cold gemm d: {}", er.0))?;
                                        check(unsafe { ffi::pym_scatter_add_weighted_f32(sc.cold_y.as_ptr(), toks_p, ew_p, sc.cold_acc.as_mut_ptr(), d as c_int, m as c_int, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} cold scatter: {}", er.0))?;
                                        cu(unsafe { cudaEventRecord(sc.ev_cold_comp[db].raw, s) }, "cold record comp")?;
                                        Ok(())
                                    };
                                    let sc0 = &self.scratch[0];
                                    let sc1 = &self.scratch[1];
                                    let lw0 = &layers_tp2[0][l];
                                    let lw1 = &layers_tp2[1][l];
                                    let cur0 = cold_step[0] + step;
                                    let cur1 = cold_step[1] + step;
                                    let w0p = self.h_cold_w[0][cur0 & 3].host_ptr::<u8>() as usize;
                                    let m0p = self.h_cold_meta[0][cur0 & 3].host_ptr::<u8>() as usize;
                                    let w1p = self.h_cold_w[1][cur1 & 3].host_ptr::<u8>() as usize;
                                    let m1p = self.h_cold_meta[1][cur1 & 3].host_ptr::<u8>() as usize;
                                    let skip0 = step == 0 && early_h2d_done[0];
                                    let skip1 = step == 0 && early_h2d_done[1];
                                    match (cur_lens[0], cur_lens[1]) {
                                        (Some(info0), Some(info1)) => {
                                            self.gpu1_launcher.as_mut().unwrap().join(
                                                || {
                                                    set_dev(0)?;
                                                    run_heavy_one(0, info0, cur0, skip0, sc0, lw0, w0p, m0p)
                                                },
                                                || {
                                                    set_dev(1)?;
                                                    run_heavy_one(1, info1, cur1, skip1, sc1, lw1, w1p, m1p)
                                                },
                                            )?;
                                        }
                                        (Some(info0), None) => {
                                            set_dev(0)?;
                                            run_heavy_one(0, info0, cur0, skip0, sc0, lw0, w0p, m0p)?;
                                        }
                                        (None, Some(info1)) => {
                                            set_dev(1)?;
                                            run_heavy_one(1, info1, cur1, skip1, sc1, lw1, w1p, m1p)?;
                                        }
                                        (None, None) => {}
                                    }
                                }
                                pf_gpu_us += t_gp0.elapsed().as_micros() as u64;
                                if let Some((nl, ns)) = next_stage {
                                    cur_lens = nl;
                                    cur_need_stager = ns;
                                }
                            }
                            cold_step[0] += heavy_gpu[0].len();
                            cold_step[1] += heavy_gpu[1].len();
                        }
                        // Launch GPU1 combine_add3 + AR2 publish + hc_post BEFORE cpu_lane.wait()
                        // so GPU1 overlaps its 20.97 MB D2H publish with cpu_wait (~124ms at t=1024)!
                        {
                            let use_dma_ar2 = t >= 16 && self.scratch[0].q_raw.bytes >= t * d * 4 && self.scratch[1].q_raw.bytes >= t * d * 4;
                            set_dev(1)?;
                            let sc1 = &self.scratch[1];
                            let s1 = sc1.stream.raw;
                            check(unsafe {
                                ffi::pym_combine_add3_f32(
                                    sc1.sh_out.as_ptr(),
                                    if acc_used[1] { sc1.cold_acc.as_ptr() } else { std::ptr::null() },
                                    std::ptr::null(),
                                    sc1.sub_partial.as_mut_ptr(),
                                    (t * d) as c_int,
                                    s1,
                                )
                            })
                            .map_err(|e| format!("tp2 L{l} GPU1 combine_add3: {}", e.0))?;
                            self.tp2_comm.as_ref().unwrap().reduce_one_dma_pipe(1, seq2, slot2, sc1.sub_partial.as_ptr(), sc1.sub_out.as_mut_ptr(), s1, sc1.copy_stream.raw, t * d, if use_dma_ar2 { Some(sc1.q_raw.as_mut_ptr()) } else { None })?;
                            check(unsafe { ffi::pym_hc_post(sc1.sub_out.as_ptr(), sc1.h_b.as_ptr(), sc1.post.as_ptr(), sc1.comb.as_ptr(), sc1.h_a.as_mut_ptr(), d as c_int, t as c_int, s1) })
                                .map_err(|e| format!("tp2 L{l} GPU1 hc_post ffn: {}", e.0))?;
                            gpu1_ar2_launched = true;
                        }
                        if let Some(ticket) = cpu_ticket {
                            let t_cw0 = std::time::Instant::now();
                            let extra_s = unsafe { std::slice::from_raw_parts_mut(self.h_extra.host_mut::<f32>(), t * d) };
                            self.cpu_lane.as_mut().unwrap().wait(&ticket, extra_s);
                            pf_cpu_wait_us += t_cw0.elapsed().as_micros() as u64;
                            has_cpu_misses = true;
                        }
                        pf_cold_total_us += t_cold0.elapsed().as_micros() as u64;
                    } else if !miss_picks.is_empty() {
                        if use_verify_steal {
                            // Tri-Split Speculative Verify (t=2..15): steal heaviest pinned cold misses over direct PCIe DMA
                            // to idle GPU0 & GPU1 (exact Q8_0 pym_mv) concurrently with 4-NUMA CPU lane!
                            let mut grouped_map: std::collections::BTreeMap<usize, Vec<(c_int, f32)>> = std::collections::BTreeMap::new();
                            for mp in &miss_picks {
                                grouped_map.entry(mp.expert as usize).or_default().push((mp.token as c_int, mp.weight));
                            }
                            let mut grouped: Vec<(usize, Vec<(c_int, f32)>)> = grouped_map.into_iter().collect();
                            grouped.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));
                            let steal_cap: usize = self.verify_steal_cap;
                            let steal_min_m: usize = self.verify_steal_min_m;
                            let want_per_gpu = if grouped.len() >= 12 {
                                steal_cap.min(3)
                            } else if grouped.len() >= 6 {
                                steal_cap.min(2)
                            } else if grouped.len() >= 3 {
                                steal_cap.min(1)
                            } else {
                                0
                            };
                            let lw_cpu = &self.model.layers[l];
                            let pm = self.pinned_mmap.as_ref().unwrap();
                            let mut stolen_gpu: [Vec<(usize, Vec<(c_int, f32)>)>; 2] = [Vec::new(), Vec::new()];
                            let mut cpu_rem: Vec<LanePick> = Vec::with_capacity(miss_picks.len());
                            let mut steal_idx = 0usize;
                            for (e, grp) in grouped {
                                let g = steal_idx & 1;
                                let can_steal = want_per_gpu > 0
                                    && grp.len() >= steal_min_m
                                    && stolen_gpu[g].len() < want_per_gpu
                                    && {
                                        let ok_g = self.model.set.expert_data(lw_cpu.experts.refs[0], e as u64).map_or(false, |b| pm.is_pinned(b.as_ptr(), b.len()));
                                        let ok_u = self.model.set.expert_data(lw_cpu.experts.refs[1], e as u64).map_or(false, |b| pm.is_pinned(b.as_ptr(), b.len()));
                                        let ok_d = self.model.set.expert_data(lw_cpu.experts.refs[2], e as u64).map_or(false, |b| pm.is_pinned(b.as_ptr(), b.len()));
                                        ok_g && ok_u && ok_d
                                    };
                                if can_steal {
                                    stolen_gpu[g].push((e, grp));
                                    steal_idx += 1;
                                } else {
                                    for (tok_i, w_i) in grp {
                                        cpu_rem.push(LanePick { token: tok_i as u16, expert: e as u32, weight: w_i });
                                    }
                                }
                            }
                            let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), t * d) };
                            let cpu_ticket = if !cpu_rem.is_empty() {
                                self.cpu_lane.as_mut().map(|lane| {
                                    if t == 1 {
                                        lane.submit(l, t, xn_s, &cpu_rem)
                                    } else {
                                        lane.submit_parallel(l, t, xn_s, &cpu_rem)
                                    }
                                })
                            } else {
                                None
                            };
                            let max_stolen = stolen_gpu[0].len().max(stolen_gpu[1].len());
                            if max_stolen > 0 {
                                for g in 0..2 {
                                    if !stolen_gpu[g].is_empty() {
                                        acc_used[g] = true;
                                        set_dev(g as i32)?;
                                        self.scratch[g].cold_acc.zero(self.scratch[g].stream.raw)?;
                                    }
                                }
                                for step in 0..max_stolen {
                                    for g in 0..2 {
                                        if step >= stolen_gpu[g].len() {
                                            continue;
                                        }
                                        let cur = steal_step[g];
                                        let hb = cur & 3;
                                        let db = cur & 3;
                                        let (e, ref grp) = stolen_gpu[g][step];
                                        let m = grp.len();
                                        let sc = &self.scratch[g];
                                        set_dev(g as i32)?;
                                        cu(unsafe { cudaEventSynchronize(sc.ev_cold_h2d[hb].raw) }, "steal wait h2d")?;
                                        let bg = self.model.set.expert_data(lw_cpu.experts.refs[0], e as u64).map_err(|er| er.to_string())?;
                                        let bu = self.model.set.expert_data(lw_cpu.experts.refs[1], e as u64).map_err(|er| er.to_string())?;
                                        let bd = self.model.set.expert_data(lw_cpu.experts.refs[2], e as u64).map_err(|er| er.to_string())?;
                                        let u_off = bg.len().div_ceil(256) * 256;
                                        let d_off = u_off + bu.len().div_ceil(256) * 256;
                                        let ew_off = (m * 4).div_ceil(16) * 16;
                                        let gu_off = (ew_off + m * 4).div_ceil(16) * 16;
                                        let wg = sc.cold_w[db].as_ptr::<u8>();
                                        let wu = unsafe { wg.add(u_off) };
                                        let wd = unsafe { wg.add(d_off) };
                                        unsafe {
                                            let mp = self.h_cold_meta[g][hb].host_mut::<u8>();
                                            let tp = mp as *mut c_int;
                                            let ep = mp.add(ew_off) as *mut f32;
                                            for (mi, &(tok_i, w_i)) in grp.iter().enumerate() {
                                                *tp.add(mi) = tok_i;
                                                *ep.add(mi) = w_i;
                                            }
                                            let gp = mp.add(gu_off) as *mut u64;
                                            *gp = wg as u64;
                                            *gp.add(1) = wu as u64;
                                        }
                                        let cs = sc.copy_stream.raw;
                                        let s = sc.stream.raw;
                                        let lw = &layers_tp2[g][l];
                                        unsafe {
                                            // Always wait on ev_cold_comp[db] (no-op if unrecorded/complete) to prevent cross-call races.
                                            cu(cudaStreamWaitEvent(cs, sc.ev_cold_comp[db].raw, 0), "steal wait comp")?;
                                            let dst = sc.cold_w[db].ptr as *mut u8;
                                            cu(cudaMemcpyAsync(dst as *mut c_void, bg.as_ptr() as *const c_void, bg.len(), CUDA_MEMCPY_H2D, cs), "steal g H2D")?;
                                            cu(cudaMemcpyAsync(dst.add(u_off) as *mut c_void, bu.as_ptr() as *const c_void, bu.len(), CUDA_MEMCPY_H2D, cs), "steal u H2D")?;
                                            cu(cudaMemcpyAsync(sc.cold_meta[db].ptr as *mut c_void, self.h_cold_meta[g][hb].host_ptr(), gu_off + 16, CUDA_MEMCPY_H2D, cs), "steal meta H2D")?;
                                            cu(cudaEventRecord(sc.ev_cold_h2d[hb].raw, cs), "steal record h2d")?;
                                            cu(cudaStreamWaitEvent(s, sc.ev_cold_h2d[hb].raw, 0), "steal stream wait h2d")?;
                                            // Overlap down-weight H2D with gather + quant_x + fused gate/up/swiglu + quant_m.
                                            cu(cudaMemcpyAsync(dst.add(d_off) as *mut c_void, bd.as_ptr() as *const c_void, bd.len(), CUDA_MEMCPY_H2D, cs), "steal d H2D")?;
                                            cu(cudaEventRecord(sc.ev_cold_d_h2d[hb].raw, cs), "steal record d h2d")?;
                                        }
                                        let toks_p = sc.cold_meta[db].as_ptr::<c_int>();
                                        let ew_p = unsafe { sc.cold_meta[db].as_ptr::<u8>().add(ew_off) as *const f32 };
                                        let gu_ptrs_dev = unsafe { sc.cold_meta[db].as_ptr::<u8>().add(gu_off) as *const *const u8 };
                                        let (xq_ptr, xd_ptr) = if m == 1 {
                                            let tok_i = grp[0].0 as usize;
                                            unsafe { (sc.xq.as_ptr::<i8>().add(tok_i * d), sc.xd.as_ptr::<f32>().add(tok_i * (d / 32))) }
                                        } else {
                                            debug_assert!(m <= 16, "verify-steal m ({m}) exceeds cold_xq capacity 16");
                                            check(unsafe { ffi::pym_gather_rows_f32(sc.xn.as_ptr(), toks_p, sc.cold_x.as_mut_ptr(), d as c_int, m as c_int, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal gather: {}", er.0))?;
                                            check(unsafe { ffi::pym_quant_act(sc.cold_x.as_ptr(), sc.cold_xq.as_mut_ptr(), sc.cold_xd.as_mut_ptr(), d as c_int, m as c_int, d as i64, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal quant x: {}", er.0))?;
                                            (sc.cold_xq.as_ptr::<i8>(), sc.cold_xd.as_ptr::<f32>())
                                        };
                                        if lw.exp_fmt[0] == lw.exp_fmt[1] {
                                            let mut pg = PymMv::default();
                                            pg.wptrs = gu_ptrs_dev;
                                            pg.wptrs2 = unsafe { gu_ptrs_dev.add(1) };
                                            pg.xq = xq_ptr;
                                            pg.xd = xd_ptr;
                                            pg.y = sc.cold_g.as_mut_ptr();
                                            pg.limit = lw.exp_limit;
                                            pg.rows = inter as c_int;
                                            pg.k = d as c_int;
                                            pg.nt = m as c_int;
                                            check(unsafe { ffi::pym_mv(lw.exp_fmt[0], EPI_SWIGLU, &pg, 1, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal fused swiglu: {}", er.0))?;
                                        } else {
                                            let mut pg = PymMv::default();
                                            pg.wbase = wg;
                                            pg.xq = xq_ptr;
                                            pg.xd = xd_ptr;
                                            pg.y = sc.cold_g.as_mut_ptr();
                                            pg.rows = inter as c_int;
                                            pg.k = d as c_int;
                                            pg.nt = m as c_int;
                                            check(unsafe { ffi::pym_mv(lw.exp_fmt[0], EPI_NONE, &pg, 1, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal gate: {}", er.0))?;
                                            let mut pu = pg;
                                            pu.wbase = wu;
                                            pu.y = sc.cold_u.as_mut_ptr();
                                            check(unsafe { ffi::pym_mv(lw.exp_fmt[1], EPI_NONE, &pu, 1, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal up: {}", er.0))?;
                                            check(unsafe { ffi::pym_swiglu_pair_f32(sc.cold_g.as_ptr(), sc.cold_u.as_ptr(), sc.cold_g.as_mut_ptr(), (m * inter) as c_int, lw.exp_limit, s) })
                                                .map_err(|er| format!("tp2 L{l} GPU{g} steal swiglu: {}", er.0))?;
                                        }
                                        check(unsafe { ffi::pym_quant_act(sc.cold_g.as_ptr(), sc.exp_mq.as_mut_ptr(), sc.exp_md.as_mut_ptr(), inter as c_int, m as c_int, inter as i64, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} steal quant m: {}", er.0))?;
                                        cu(unsafe { cudaStreamWaitEvent(s, sc.ev_cold_d_h2d[hb].raw, 0) }, "steal stream wait d h2d")?;
                                        let mut pd = PymMv::default();
                                        pd.wbase = wd;
                                        pd.xq = sc.exp_mq.as_ptr();
                                        pd.xd = sc.exp_md.as_ptr();
                                        pd.y = sc.cold_y.as_mut_ptr();
                                        pd.rows = d as c_int;
                                        pd.k = inter as c_int;
                                        pd.nt = m as c_int;
                                        check(unsafe { ffi::pym_mv(lw.exp_fmt[2], EPI_NONE, &pd, 1, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} steal down: {}", er.0))?;
                                        check(unsafe { ffi::pym_scatter_add_weighted_f32(sc.cold_y.as_ptr(), toks_p, ew_p, sc.cold_acc.as_mut_ptr(), d as c_int, m as c_int, s) })
                                            .map_err(|er| format!("tp2 L{l} GPU{g} steal scatter: {}", er.0))?;
                                        cu(unsafe { cudaEventRecord(sc.ev_cold_comp[db].raw, s) }, "steal record comp")?;
                                        steal_step[g] += 1;
                                    }
                                }
                            }
                            // Launch GPU1 combine + All-Reduce #2 publish + HC post BEFORE waiting on CPU misses
                            // so GPU1 finishes and publishes its partial to host RAM in parallel with CPU execution!
                            {
                                set_dev(1)?;
                                let sc1 = &self.scratch[1];
                                let s1 = sc1.stream.raw;
                                if acc_used[1] {
                                    check(unsafe { ffi::pym_add_inplace_f32(sc1.sub_partial.as_mut_ptr(), sc1.cold_acc.as_ptr(), (t * d) as c_int, s1) })
                                        .map_err(|e| format!("tp2 L{l} GPU1 steal add_inplace: {}", e.0))?;
                                }
                                if use_fused_ar_hc {
                                    self.tp2_comm.as_ref().unwrap().reduce_one_hc_post(
                                        1,
                                        seq2,
                                        slot2,
                                        sc1.sub_partial.as_ptr(),
                                        sc1.sub_out.as_mut_ptr(),
                                        sc1.h_b.as_ptr(),
                                        sc1.post.as_ptr(),
                                        sc1.comb.as_ptr(),
                                        sc1.h_a.as_mut_ptr(),
                                        d,
                                        t,
                                        s1,
                                    )?;
                                } else {
                                    self.tp2_comm.as_ref().unwrap().reduce_one(1, seq2, slot2, sc1.sub_partial.as_ptr(), sc1.sub_out.as_mut_ptr(), s1, t * d)?;
                                    check(unsafe { ffi::pym_hc_post(sc1.sub_out.as_ptr(), sc1.h_b.as_ptr(), sc1.post.as_ptr(), sc1.comb.as_ptr(), sc1.h_a.as_mut_ptr(), d as c_int, t as c_int, s1) })
                                        .map_err(|e| format!("tp2 L{l} GPU1 hc_post ffn: {}", e.0))?;
                                }
                                gpu1_ar2_launched = true;
                            }
                            if let Some(ticket) = cpu_ticket {
                                let extra_s = unsafe { std::slice::from_raw_parts_mut(self.h_extra.host_mut::<f32>(), t * d) };
                                self.cpu_lane.as_mut().unwrap().wait(&ticket, extra_s);
                                has_cpu_misses = true;
                            }
                        } else if let Some(lane) = self.cpu_lane.as_mut() {
                            let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), t * d) };
                            let extra_s = unsafe { std::slice::from_raw_parts_mut(self.h_extra.host_mut::<f32>(), t * d) };
                            if t == 1 {
                                let tk = lane.submit(l, t, xn_s, &miss_picks);
                                lane.wait(&tk, extra_s);
                            } else if t >= 4 {
                                let tk = lane.submit_parallel(l, t, xn_s, &miss_picks);
                                lane.wait(&tk, extra_s);
                            } else {
                                lane.run(l, t, xn_s, &miss_picks, extra_s);
                            }
                            has_cpu_misses = true;
                        }
                    }
                }
                let cm_el = t_cm0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.cpu_miss_us += cm_el;
                } else if is_verify {
                    self.profile.v_cpu_miss_us += cm_el;
                }

                // GPU0 Combine (even hits + shared_0 + CPU misses + optional heavy GPU0 cold experts) -> All-Reduce #2 (seq2, slot2) -> HC FFN Post
                let t_cp0 = std::time::Instant::now();
                {
                    set_dev(0)?;
                    let sc0 = &self.scratch[0];
                    let s0 = sc0.stream.raw;
                    let use_dma_ar2 = t >= 16 && self.scratch[0].q_raw.bytes >= t * d * 4 && self.scratch[1].q_raw.bytes >= t * d * 4;
                    if use_roofline_split {
                        let extra_ptr = if has_cpu_misses {
                            if sc0.cold_x.bytes >= t * d * 4 {
                                cu(unsafe { cudaMemcpyAsync(sc0.cold_x.ptr as *mut c_void, self.h_extra.host_ptr(), t * d * 4, CUDA_MEMCPY_H2D, s0) }, "tp2 extra H2D")?;
                                sc0.cold_x.as_ptr()
                            } else {
                                self.h_extra.dev_ptr()
                            }
                        } else {
                            std::ptr::null()
                        };
                        check(unsafe {
                            ffi::pym_combine_add3_f32(
                                sc0.sh_out.as_ptr(),
                                if acc_used[0] { sc0.cold_acc.as_ptr() } else { std::ptr::null() },
                                extra_ptr,
                                sc0.sub_partial.as_mut_ptr(),
                                (t * d) as c_int,
                                s0,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} GPU0 combine_add3: {}", e.0))?;
                        if !gpu1_ar2_launched {
                            set_dev(1)?;
                            let sc1 = &self.scratch[1];
                            let s1 = sc1.stream.raw;
                            check(unsafe {
                                ffi::pym_combine_add3_f32(
                                    sc1.sh_out.as_ptr(),
                                    if acc_used[1] { sc1.cold_acc.as_ptr() } else { std::ptr::null() },
                                    std::ptr::null(),
                                    sc1.sub_partial.as_mut_ptr(),
                                    (t * d) as c_int,
                                    s1,
                                )
                            })
                            .map_err(|e| format!("tp2 L{l} GPU1 combine_add3: {}", e.0))?;
                            self.tp2_comm.as_ref().unwrap().reduce_one_dma_pipe(1, seq2, slot2, sc1.sub_partial.as_ptr(), sc1.sub_out.as_mut_ptr(), s1, sc1.copy_stream.raw, t * d, if use_dma_ar2 { Some(sc1.q_raw.as_mut_ptr()) } else { None })?;
                            check(unsafe { ffi::pym_hc_post(sc1.sub_out.as_ptr(), sc1.h_b.as_ptr(), sc1.post.as_ptr(), sc1.comb.as_ptr(), sc1.h_a.as_mut_ptr(), d as c_int, t as c_int, s1) })
                                .map_err(|e| format!("tp2 L{l} GPU1 hc_post ffn: {}", e.0))?;
                            set_dev(0)?;
                        }
                    } else if use_dedup {
                        if use_shared_aux {
                            cu(unsafe { cudaStreamWaitEvent(s0, sc0.ev_shared_done.raw, 0) }, "tp2 GPU0 wait ev_shared_done")?;
                        }
                        check(unsafe {
                            ffi::pym_moe_combine_dedup(
                                sc0.exp_ys.as_ptr(),
                                sc0.hit_pos.as_ptr(),
                                self.h_ew.dev_ptr(),
                                sc0.sh_out.as_ptr(),
                                if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                                sc0.sub_partial.as_mut_ptr(),
                                d as c_int,
                                k as c_int,
                                t as c_int,
                                s0,
                            )
                        })
                        .map_err(|e| format!("tp2 L{l} GPU0 moe_combine_dedup: {}", e.0))?;
                    } else {
                        if use_shared_aux {
                            cu(unsafe { cudaStreamWaitEvent(s0, sc0.ev_shared_done.raw, 0) }, "tp2 GPU0 wait ev_shared_done")?;
                        }
                        if !use_verify_steal && use_fused_ar_hc && t == 1 {
                            self.tp2_comm.as_ref().unwrap().reduce_one_moe_hc_post(
                                0,
                                seq2,
                                slot2,
                                sc0.exp_ys.as_ptr(),
                                sc0.og.as_ptr(),
                                sc0.sh_out.as_ptr(),
                                if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                                k,
                                sc0.sub_partial.as_mut_ptr(),
                                sc0.sub_out.as_mut_ptr(),
                                sc0.h_b.as_ptr(),
                                sc0.post.as_ptr(),
                                sc0.comb.as_ptr(),
                                sc0.h_a.as_mut_ptr(),
                                d,
                                t,
                                s0,
                            )?;
                        } else {
                            check(unsafe {
                                ffi::pym_moe_combine(
                                    sc0.exp_ys.as_ptr(),
                                    sc0.og.as_ptr(),
                                    sc0.sh_out.as_ptr(),
                                    if has_cpu_misses { self.h_extra.dev_ptr() } else { std::ptr::null() },
                                    sc0.sub_partial.as_mut_ptr(),
                                    d as c_int,
                                    k as c_int,
                                    t as c_int,
                                    s0,
                                )
                            })
                            .map_err(|e| format!("tp2 L{l} GPU0 moe_combine: {}", e.0))?;
                        }
                    }
                    if use_verify_steal {
                        if acc_used[0] {
                            check(unsafe { ffi::pym_add_inplace_f32(sc0.sub_partial.as_mut_ptr(), sc0.cold_acc.as_ptr(), (t * d) as c_int, s0) })
                                .map_err(|e| format!("tp2 L{l} GPU0 steal add_inplace: {}", e.0))?;
                        }
                        if !gpu1_ar2_launched {
                            set_dev(1)?;
                            let sc1 = &self.scratch[1];
                            let s1 = sc1.stream.raw;
                            if acc_used[1] {
                                check(unsafe { ffi::pym_add_inplace_f32(sc1.sub_partial.as_mut_ptr(), sc1.cold_acc.as_ptr(), (t * d) as c_int, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 steal add_inplace: {}", e.0))?;
                            }
                            if use_fused_ar_hc {
                                self.tp2_comm.as_ref().unwrap().reduce_one_hc_post(
                                    1,
                                    seq2,
                                    slot2,
                                    sc1.sub_partial.as_ptr(),
                                    sc1.sub_out.as_mut_ptr(),
                                    sc1.h_b.as_ptr(),
                                    sc1.post.as_ptr(),
                                    sc1.comb.as_ptr(),
                                    sc1.h_a.as_mut_ptr(),
                                    d,
                                    t,
                                    s1,
                                )?;
                            } else {
                                self.tp2_comm.as_ref().unwrap().reduce_one(1, seq2, slot2, sc1.sub_partial.as_ptr(), sc1.sub_out.as_mut_ptr(), s1, t * d)?;
                                check(unsafe { ffi::pym_hc_post(sc1.sub_out.as_ptr(), sc1.h_b.as_ptr(), sc1.post.as_ptr(), sc1.comb.as_ptr(), sc1.h_a.as_mut_ptr(), d as c_int, t as c_int, s1) })
                                    .map_err(|e| format!("tp2 L{l} GPU1 hc_post ffn: {}", e.0))?;
                            }
                            set_dev(0)?;
                        }
                    }
                    if !( !use_roofline_split && !use_dedup && !use_verify_steal && use_fused_ar_hc && t == 1 ) {
                        if use_fused_ar_hc {
                            self.tp2_comm.as_ref().unwrap().reduce_one_hc_post(
                                0,
                                seq2,
                                slot2,
                                sc0.sub_partial.as_ptr(),
                                sc0.sub_out.as_mut_ptr(),
                                sc0.h_b.as_ptr(),
                                sc0.post.as_ptr(),
                                sc0.comb.as_ptr(),
                                sc0.h_a.as_mut_ptr(),
                                d,
                                t,
                                s0,
                            )?;
                        } else {
                            self.tp2_comm.as_ref().unwrap().reduce_one_dma_pipe(0, seq2, slot2, sc0.sub_partial.as_ptr(), sc0.sub_out.as_mut_ptr(), s0, sc0.copy_stream.raw, t * d, if use_dma_ar2 { Some(sc0.q_raw.as_mut_ptr()) } else { None })?;
                            check(unsafe { ffi::pym_hc_post(sc0.sub_out.as_ptr(), sc0.h_b.as_ptr(), sc0.post.as_ptr(), sc0.comb.as_ptr(), sc0.h_a.as_mut_ptr(), d as c_int, t as c_int, s0) })
                                .map_err(|e| format!("tp2 L{l} GPU0 hc_post ffn: {}", e.0))?;
                        }
                    }
                    if do_inner_prof {
                        cu(unsafe { cudaEventRecord(sc0.ev_prof[5].raw, s0) }, "prof ev5")?;
                        cu(unsafe { cudaEventSynchronize(sc0.ev_prof[5].raw) }, "prof sync ev5")?;
                        for i in 0..5 {
                            prof_acc[i] += CudaEvent::elapsed_ms(&sc0.ev_prof[i], &sc0.ev_prof[i + 1])? as f64;
                        }
                    }
                }
                let cp_el = t_cp0.elapsed().as_micros() as u64;
                if is_decode {
                    self.profile.combine_post_us += cp_el;
                } else if is_verify {
                    self.profile.v_combine_post_us += cp_el;
                } else if t >= 256 {
                    pf_combine_post_us += cp_el;
                }

                // Dynamic RHAC promotions on BOTH GPU0 (even) and GPU1 (odd) with fair round-robin layer coverage
                if !all_picked.is_empty() {
                    let t_pr0 = std::time::Instant::now();
                    let max_promos_dev = if is_prefill { 160 } else { PROMO_SLOTS_PER_GPU };
                    let max_promos_layer = if is_prefill { 4 } else { 1 };
                    let in_rr_window = is_prefill || nl == 0 || ((l + nl - self.promo_rr) % nl) < PROMO_SLOTS_PER_GPU;
                    for g in 0..2 {
                        let has_untouched = self.caches_tp2.as_ref().unwrap()[g][l].untouched_slots > 0;
                        let rem = if self.freeze_promotions || (!in_rr_window && !has_untouched) {
                            0
                        } else {
                            max_promos_dev.saturating_sub(promos_total_on_dev[g]).min(max_promos_layer)
                        };
                        let plans = self.caches_tp2.as_mut().unwrap()[g][l].plan_promotes(&all_picked, Some(&all_picked_w), rem);
                        for plan in plans {
                            let sc = &self.scratch[g];
                            if promos_slot_on_dev[g] >= PROMO_SLOTS_PER_GPU {
                                self.promo_worker.drain()?;
                                sc.promote_stream.sync()?;
                                promos_slot_on_dev[g] = 0;
                            }
                            let slot_idx = promos_slot_on_dev[g];
                            set_dev(g as i32)?;
                            cu(unsafe { cudaEventRecord(sc.ev_promo[slot_idx].raw, sc.stream.raw) }, "tp2 record ev_promo")?;
                            let stage_idx = g * PROMO_SLOTS_PER_GPU + slot_idx;
                            self.promo_worker.submit(PromoJob {
                                plan,
                                stage_idx,
                                promote_stream: sc.promote_stream.raw,
                                ev_moe_done: sc.ev_promo[slot_idx].raw,
                            });
                            self.promo_inflight = true;
                            promos_slot_on_dev[g] += 1;
                            promos_total_on_dev[g] += 1;
                            self.profile.promotions += 1;
                        }
                    }
                    // Breakthrough #2: Queue remaining missed GPU0 even-parity experts for the idle DSpark draft window
                    if t <= 8 && !self.freeze_promotions {
                        let c0 = &self.caches_tp2.as_ref().unwrap()[0][l];
                        for &e in &all_picked {
                            if (e & 1) == 0 && e < c0.n_experts && c0.expert_slot[e].is_none() {
                                self.pending_draft_promos.push((l, e, c0.rhac_score(e)));
                            }
                        }
                    }
                    if is_decode {
                        self.profile.promote_us += t_pr0.elapsed().as_micros() as u64;
                    }
                }
                if t >= 256 {
                    pf_layer_us += t_layer0.elapsed().as_micros() as u64;
                }
            }
            for g in 0..2 {
                if steal_step[g] > 0 {
                    self.scratch[g].copy_stream.sync()?;
                }
            }

            if t >= 256 {
                eprintln!(
                    "[prefill-profile] t={t} min_toks={prefill_gpu_min_toks} cached_exp={pf_cached_cnt} heavy_exp={pf_heavy_cnt} light_exp={pf_light_cnt} | layer_sum={:.1}ms route_sync={:.1}ms cached_tc={:.1}ms stage={:.1}ms gpu_launch={:.1}ms cpu_wait={:.1}ms cold_total={:.1}ms combine_post={:.1}ms",
                    pf_layer_us as f64 / 1000.0,
                    pf_route_sync_us as f64 / 1000.0,
                    pf_cached_tc_us as f64 / 1000.0,
                    pf_stage_us as f64 / 1000.0,
                    pf_gpu_us as f64 / 1000.0,
                    pf_cpu_wait_us as f64 / 1000.0,
                    pf_cold_total_us as f64 / 1000.0,
                    pf_combine_post_us as f64 / 1000.0,
                );
            }
            if do_inner_prof {
                let tot: f64 = prof_acc.iter().sum();
                eprintln!(
                    "[inner-profile] t={t} layers={run_layers} | attn={:.2}ms ar1={:.2}ms pre_route={:.2}ms gpu_moe={:.2}ms combine_ar2={:.2}ms total={:.2}ms",
                    prof_acc[0], prof_acc[1], prof_acc[2], prof_acc[3], prof_acc[4], tot
                );
            }

            // ---- Stage captured main_cat into DSpark lazy ring buffer (flushed on demand in draft_dspark).
            // Costs ~0.13 us D2D for t=1 and eliminates ~92 MB/tok of GPU1 reads during plain decode.
            if run_layers == nl {
                if let (Some(ds), Some(dwin)) = (&self.dspark, &mut st.dspark_win) {
                    set_dev(ds.dev)?;
                    let sc_ds = &self.scratch[ds.dev as usize];
                    ds.stage_pending_ingest(dwin, start, t, sc_ds.stream.raw)?;
                }
            }

            // ---- Final Collapse + RMSNorm + Vocab-Sharded LM Head across GPU0 [0..V/2) & GPU1 [V/2..V)
            let mut logits_out = Vec::new();
            let mut rows_out = 0usize;
            if want_logits {
                let on_tp2 = self.out_norm_tp2.as_ref().unwrap();
                let hd_tp2 = self.head_tp2.as_ref().unwrap();
                let v_full = self.model.vocab;
                let v_half = v_full / 2;
                let (head_rows, x_off) = if all_logits { (t, 0usize) } else { (1, t - 1) };
                for g in 0..2 {
                    set_dev(g as i32)?;
                    let sc = &self.scratch[g];
                    let s = sc.stream.raw;
                    let lw_last = &layers_tp2[g][nl - 1];
                    check(unsafe {
                        ffi::pym_hc_pre(
                            sc.h_a.as_ptr(),
                            sc.mixes.as_ptr(),
                            lw_last.hc_ffn.scale.as_ptr(),
                            lw_last.hc_ffn.base.as_ptr(),
                            on_tp2[g].as_ptr(),
                            sc.post.as_mut_ptr(),
                            sc.comb.as_mut_ptr(),
                            sc.xn.as_mut_ptr(),
                            sc.xq.as_mut_ptr(),
                            sc.xd.as_mut_ptr(),
                            d as c_int,
                            eps,
                            hc_eps,
                            1,
                            0,
                            sc.pre_a.as_ptr(),
                            std::ptr::null_mut(),
                            t as c_int,
                            s,
                        )
                    })
                    .map_err(|e| format!("tp2 final hc_pre/norm: {}", e.0))?;
                }
                // Breakthrough #1: Cauchy-Schwarz Certified Sparse LM Head on single-row greedy decode (100% lossless argmax)
                if head_rows == 1 && self.cs_head_tp2.is_some() {
                    let cs_tp2 = self.cs_head_tp2.as_ref().unwrap();
                    set_dev(0)?;
                    let sc0 = &self.scratch[0];
                    cu(
                        unsafe {
                            cudaMemcpyAsync(
                                self.h_xn.host_mut::<f32>() as *mut c_void,
                                sc0.xn.as_ptr::<f32>().add(x_off * d) as *const c_void,
                                d * 4,
                                CUDA_MEMCPY_D2H,
                                sc0.stream.raw,
                            )
                        },
                        "cs xn D2H",
                    )?;
                    sc0.stream.sync()?;
                    let t_cs_head0 = if do_inner_prof { Some(std::time::Instant::now()) } else { None };
                    let xn_s = unsafe { std::slice::from_raw_parts(self.h_xn.host_ptr::<f32>(), d) };
                    for g in 0..2 {
                        set_dev(g as i32)?;
                        let sc = &self.scratch[g];
                        let s = sc.stream.raw;
                        let cs = &cs_tp2[g];
                        let rank = cs.index.rank;
                        let x_proj_s = unsafe { std::slice::from_raw_parts_mut(cs.h_x_proj.host_mut::<f32>(), rank) };
                        let x_res_norm = cs.index.project_query_into(xn_s, x_proj_s);
                        unsafe {
                            cu(cudaMemcpyAsync(cs.d_x_proj.ptr as *mut c_void, cs.h_x_proj.host_ptr(), rank * 4, CUDA_MEMCPY_H2D, s), "cs x_proj H2D")?;
                        }
                        let v_cnt = if g == 0 { v_half } else { v_full - v_half };
                        check(unsafe {
                            ffi::pym_cs_bounds_filter(
                                cs.d_x_proj.as_ptr(),
                                cs.d_c_mat.as_ptr(),
                                cs.d_r_norm.as_ptr(),
                                x_res_norm,
                                v_cnt as c_int,
                                rank as c_int,
                                cs.index.eps_margin,
                                cs.d_ub_buf.as_mut_ptr(),
                                cs.d_max_lb_int.as_mut_ptr(),
                                cs.d_out_idx.as_mut_ptr(),
                                cs.d_out_count.as_mut_ptr(),
                                CS_HEAD_MAX_OUT as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("tp2 GPU{g} cs_bounds_filter: {}", e.0))?;
                        check(unsafe {
                            ffi::pym_mv_gather_rows(
                                hd_tp2[g].fmt,
                                hd_tp2[g].buf.as_ptr(),
                                sc.xq.as_ptr::<i8>().add(x_off * d),
                                sc.xd.as_ptr::<f32>().add(x_off * (d / 32)),
                                cs.d_out_idx.as_ptr(),
                                cs.d_out_count.as_ptr(),
                                CS_HEAD_MAX_OUT as c_int,
                                cs.d_out_vals.as_mut_ptr(),
                                v_cnt as c_int,
                                d as c_int,
                                s,
                            )
                        })
                        .map_err(|e| format!("tp2 GPU{g} mv_gather_rows: {}", e.0))?;
                        cu(unsafe { cudaMemcpyAsync(cs.h_out_count.host_mut(), cs.d_out_count.as_ptr(), 4, CUDA_MEMCPY_D2H, s) }, "cs count D2H")?;
                        cu(unsafe { cudaMemcpyAsync(cs.h_out_idx.host_mut(), cs.d_out_idx.as_ptr(), CS_HEAD_MAX_OUT * 4, CUDA_MEMCPY_D2H, s) }, "cs idx D2H")?;
                        cu(unsafe { cudaMemcpyAsync(cs.h_out_vals.host_mut(), cs.d_out_vals.as_ptr(), CS_HEAD_MAX_OUT * 4, CUDA_MEMCPY_D2H, s) }, "cs vals D2H")?;
                    }
                    self.scratch[0].stream.sync()?;
                    self.scratch[1].stream.sync()?;
                    logits_out = vec![-1e30f32; v_full];
                    let mut cs_cnts = [0usize; 2];
                    let mut cs_fb = [false; 2];
                    for g in 0..2 {
                        let cs = &cs_tp2[g];
                        let cnt = unsafe { *cs.h_out_count.host_ptr::<c_int>() } as usize;
                        cs_cnts[g] = cnt;
                        let v_cnt = if g == 0 { v_half } else { v_full - v_half };
                        let v_off = if g == 0 { 0 } else { v_half };
                        if cnt > 0 && cnt <= CS_HEAD_MAX_OUT {
                            let idxs = unsafe { std::slice::from_raw_parts(cs.h_out_idx.host_ptr::<c_int>(), cnt) };
                            let vals = unsafe { std::slice::from_raw_parts(cs.h_out_vals.host_ptr::<f32>(), cnt) };
                            for i in 0..cnt {
                                let row = idxs[i] as usize;
                                if row < v_cnt {
                                    logits_out[v_off + row] = vals[i];
                                }
                            }
                        } else {
                            cs_fb[g] = true;
                            // Clean dense fallback if survivors exceeded CS_HEAD_MAX_OUT
                            set_dev(g as i32)?;
                            let sc = &self.scratch[g];
                            let s = sc.stream.raw;
                            let logits_dev = sc.logits.as_ref().unwrap();
                            hd_tp2[g].mul(
                                unsafe { sc.xn.as_ptr::<f32>().add(x_off * d) },
                                unsafe { sc.xq.as_ptr::<i8>().add(x_off * d) },
                                unsafe { sc.xd.as_ptr::<f32>().add(x_off * (d / 32)) },
                                logits_dev.as_mut_ptr(),
                                1,
                                s,
                            )?;
                            cu(unsafe { cudaMemcpyAsync(self.h_logits.host_mut::<f32>().add(v_off) as *mut c_void, logits_dev.as_ptr() as *const c_void, v_cnt * 4, CUDA_MEMCPY_D2H, s) }, "cs fallback D2H")?;
                            sc.stream.sync()?;
                            let dense_s = unsafe { std::slice::from_raw_parts(self.h_logits.host_ptr::<f32>().add(v_off), v_cnt) };
                            logits_out[v_off..v_off + v_cnt].copy_from_slice(dense_s);
                        }
                    }
                    if let Some(t0) = t_cs_head0 {
                        let ms = t0.elapsed().as_secs_f64() * 1e3;
                        let tot = cs_cnts[0] + cs_cnts[1];
                        eprintln!(
                            "[pym-cs] t=1 head={:.2}ms survivors={}+{}={}/{} ({:.1}% pruned) fallback={:?}",
                            ms,
                            cs_cnts[0],
                            cs_cnts[1],
                            tot,
                            v_full,
                            100.0 * (1.0 - (tot as f64) / (v_full as f64)),
                            cs_fb
                        );
                    }
                    rows_out = 1;
                } else {
                    let h_logits_base = self.h_logits.host_mut::<f32>() as usize;
                    let run_head_g = |g: usize, sc: &GpuScratch, hd: &GpuMat| -> Result<(), String> {
                        let s = sc.stream.raw;
                        let logits_dev = sc.logits.as_ref().unwrap();
                        hd.mul(
                            unsafe { sc.xn.as_ptr::<f32>().add(x_off * d) },
                            unsafe { sc.xq.as_ptr::<i8>().add(x_off * d) },
                            unsafe { sc.xd.as_ptr::<f32>().add(x_off * (d / 32)) },
                            logits_dev.as_mut_ptr(),
                            head_rows,
                            s,
                        )?;
                        let v_cnt = if g == 0 { v_half } else { v_full - v_half };
                        let v_off = if g == 0 { 0 } else { v_half };
                        let dst_base = h_logits_base as *mut f32;
                        for r in 0..head_rows {
                            cu(
                                unsafe {
                                    cudaMemcpyAsync(
                                        dst_base.add(r * v_full + v_off) as *mut c_void,
                                        logits_dev.as_ptr::<f32>().add(r * v_cnt) as *const c_void,
                                        v_cnt * 4,
                                        CUDA_MEMCPY_D2H,
                                        s,
                                    )
                                },
                                "tp2 logits D2H",
                            )?;
                        }
                        Ok(())
                    };
                    let sc0 = &self.scratch[0];
                    let sc1 = &self.scratch[1];
                    self.gpu1_launcher.as_mut().unwrap().join(
                        || {
                            set_dev(0)?;
                            run_head_g(0, sc0, &hd_tp2[0])
                        },
                        || run_head_g(1, sc1, &hd_tp2[1]),
                    )?;
                    self.scratch[0].stream.sync()?;
                    self.scratch[1].stream.sync()?;
                    let n_floats = head_rows * v_full;
                    logits_out = unsafe { std::slice::from_raw_parts(self.h_logits.host_ptr::<f32>(), n_floats) }.to_vec();
                    rows_out = head_rows;
                }
            } else {
                self.scratch[0].stream.sync()?;
                self.scratch[1].stream.sync()?;
            }



            Ok((logits_out, rows_out, routing))
        })();

        self.seqs[seq as usize] = Some(st);
        res
    }
}

fn invalid(m: impl Into<String>) -> BackendError {
    BackendError::new(BackendErrorKind::Invalid, m)
}

impl Backend for GpuBackend {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn open_seq(&mut self) -> Result<SeqId, BackendError> {
        match self.seqs.iter().position(|s| s.is_none()) {
            Some(i) => {
                let st = self.new_seq_state().map_err(BackendError::other)?;
                self.seqs[i] = Some(st);
                Ok(i as SeqId)
            }
            None => Err(BackendError::new(BackendErrorKind::OutOfLanes, "all lanes are in use")),
        }
    }

    fn close_seq(&mut self, seq: SeqId) {
        self.engram_prefetch_key = None;
        if let Some(ds) = &self.dspark {
            let _ = ds.sync_ingest();
        }
        if let Some(s) = self.seqs.get_mut(seq as usize) {
            *s = None;
        }
    }

    fn seq_len(&self, seq: SeqId) -> usize {
        self.seqs.get(seq as usize).and_then(|s| s.as_ref()).map(|s| s.len).unwrap_or(0)
    }

    fn prefill(&mut self, seq: SeqId, tokens: &[TokenId], want_logits: bool) -> Result<ForwardOut, BackendError> {
        if tokens.is_empty() {
            return Err(invalid("prefill of zero tokens"));
        }
        let start0 = self.seq_len(seq);
        if start0 + tokens.len() > self.info.ctx_len {
            return Err(invalid("context length exceeded"));
        }
        let chunk = self.info.max_window.min(MAX_TOKENS).max(1);
        let nl = self.model.n_layers();
        let win_size = self.model.cfg.sliding_window as usize;
        let max_kv_src = self.model.kv_source_list().last().copied();
        let mut out = ForwardOut::default();
        let mut off = 0;
        while off < tokens.len() {
            let n = chunk.min(tokens.len() - off);
            let last = off + n == tokens.len();
            let chunk_want_logits = want_logits && last;
            let rem_after = tokens.len() - (off + n);
            let max_layer = if !chunk_want_logits && rem_after >= win_size {
                max_kv_src.map_or(nl, |s| (s + 1).min(nl))
            } else {
                nl
            };
            let toks: Vec<u32> = tokens[off..off + n].iter().map(|&t| t as u32).collect();
            let (lg, rows, _) = self.run_chunk(seq, &toks, start0 + off, false, chunk_want_logits, max_layer).map_err(BackendError::other)?;
            if let Some(st) = self.seqs[seq as usize].as_mut() {
                st.len += n;
                if max_layer == nl {
                    st.win_valid_streak += n;
                } else {
                    st.win_valid_streak = 0;
                }
                st.last_even_snap_valid = true;
            }
            if last && want_logits && rows > 0 {
                out.logits.push(lg);
            }
            off += n;
        }
        Ok(out)
    }

    fn forward(&mut self, seq: SeqId, tokens: &[TokenId]) -> Result<ForwardOut, BackendError> {
        if tokens.is_empty() || tokens.len() > self.info.max_window {
            return Err(invalid(format!("verify window of {} tokens (max {})", tokens.len(), self.info.max_window)));
        }
        let start0 = self.seq_len(seq);
        if start0 + tokens.len() > self.info.ctx_len {
            return Err(invalid("context length exceeded"));
        }
        let nl = self.model.n_layers();
        let toks: Vec<u32> = tokens.iter().map(|&t| t as u32).collect();
        let (lg, rows, routing_ids) = self.run_chunk(seq, &toks, start0, true, true, nl).map_err(BackendError::other)?;
        if let Some(st) = self.seqs[seq as usize].as_mut() {
            st.len += tokens.len();
            st.win_valid_streak += tokens.len();
            st.last_even_snap_valid = true;
        }
        let mut out = ForwardOut::default();
        if rows == 1 {
            out.logits.push(lg);
        } else {
            for r in 0..rows {
                out.logits.push(lg[r * self.model.vocab..(r + 1) * self.model.vocab].to_vec());
            }
        }
        if self.routing_on {
            out.routing = Some(Routing {
                n_layers: self.info.n_layers,
                topk: self.info.topk,
                n_positions: tokens.len(),
                ids: routing_ids,
            });
        }
        Ok(out)
    }

    fn truncate(&mut self, seq: SeqId, new_len: usize) -> Result<(), BackendError> {
        self.engram_prefetch_key = None;
        let hd = self.model.head_dim();
        let streams: Vec<*mut c_void> = self.scratch.iter().map(|sc| sc.stream.raw).collect();
        let st = self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
        if new_len > st.len {
            return Err(invalid("truncate beyond sequence length"));
        }
        st.len = new_len;
        st.tokens.truncate(new_len);
        st.win_valid_streak = st.win_valid_streak.min(new_len);
        st.last_even_snap_valid = true;
        let restore_cs = |cs: &mut GpuCompState| -> Result<(), BackendError> {
            cs.n = new_len / cs.ratio;
            if cs.ratio == 2 && new_len % 2 == 1 {
                let slot = ((new_len - 1) / 2) % COMP_SNAP_RING;
                let s = streams[cs.dev as usize];
                set_dev(cs.dev).map_err(BackendError::other)?;
                cu(
                    unsafe {
                        cudaMemcpyAsync(
                            cs.st_kv.ptr as *mut c_void,
                            cs.snap_kv.ptr.add(slot * hd * 4) as *const c_void,
                            hd * 4,
                            CUDA_MEMCPY_D2D,
                            s,
                        )
                    },
                    "restore st_kv",
                )
                .map_err(BackendError::other)?;
                cu(
                    unsafe {
                        cudaMemcpyAsync(
                            cs.st_sc.ptr as *mut c_void,
                            cs.snap_sc.ptr.add(slot * hd * 4) as *const c_void,
                            hd * 4,
                            CUDA_MEMCPY_D2D,
                            s,
                        )
                    },
                    "restore st_sc",
                )
                .map_err(BackendError::other)?;
            }
            Ok(())
        };
        for cs in st.comp.iter_mut().flatten() {
            restore_cs(cs)?;
        }
        if let Some(cp) = st.comp_tp2.as_mut() {
            for g in 0..2 {
                for cs in cp[g].iter_mut().flatten() {
                    restore_cs(cs)?;
                }
            }
        }
        if let Some(dwin) = st.dspark_win.as_mut() {
            dwin.pending_pos.retain(|&p| (p as usize) < new_len);
        }
        Ok(())
    }

    fn export_kv(&mut self, seq: SeqId, start: usize, end: usize) -> Result<KvSegment, BackendError> {
        for sc in &self.scratch {
            sc.stream.sync().map_err(BackendError::other)?;
        }
        let st = self.seqs.get(seq as usize).and_then(|s| s.as_ref()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
        if end > st.len || start > end {
            return Err(invalid(format!("export range {start}..{end} outside the sequence of {}", st.len)));
        }
        let n = end - start;
        let bpt = self.info.kv_bytes_per_token;
        let mut data = vec![0u8; n * bpt];
        if n == 0 {
            return Ok(KvSegment::new(start, 0, bpt, data));
        }
        let src_layers = self.model.kv_source_list();
        let nl = self.model.n_layers();
        let hd = self.model.head_dim();
        let idim = (self.model.cfg.indexer.key_length as usize).max(128);
        let comp_slot_bytes = ((hd + idim) * 2).max(2 * hd * 4);
        let win_off = 8 + src_layers.len() * comp_slot_bytes;
        let win_live_from = st.len.saturating_sub(st.win_ring).max(st.len.saturating_sub(st.win_valid_streak));
        let last_even_idx = (st.len - 1) / 2;

        for i in 0..n {
            let p = start + i;
            let rec = &mut data[i * bpt..(i + 1) * bpt];
            rec[0..4].copy_from_slice(&st.tokens[p].to_le_bytes());
            let mut flags: u8 = 0;
            if p >= win_live_from {
                flags |= 0x01;
            }
            if p % 2 == 0 && last_even_idx - (p / 2) < COMP_SNAP_RING {
                flags |= 0x02;
            }
            rec[4] = flags;
        }

        let lat_row = hd * 2;
        let idx_row = idim * 2;
        let row_f32 = hd * 4;
        let snap_bytes = COMP_SNAP_RING * row_f32;
        let mut h_skv: Vec<u8> = Vec::new();
        let mut h_ssc: Vec<u8> = Vec::new();
        for (si, &l) in src_layers.iter().enumerate() {
            let cs = if let Some(cp) = st.comp_tp2.as_ref() {
                cp[0][l].as_ref().unwrap()
            } else {
                st.comp[l].as_ref().unwrap()
            };
            set_dev(cs.dev).map_err(BackendError::other)?;
            let r = cs.ratio;
            let g0 = start / r;
            let g1 = end / r;
            if g1 > cs.n {
                return Err(invalid(format!("layer {l}: group {} not finished (have {})", g1 - 1, cs.n)));
            }
            if g1 > g0 {
                let ng = g1 - g0;
                let mut h_lat = vec![0u8; ng * lat_row];
                let mut h_idx = vec![0u8; ng * idx_row];
                cu(unsafe { cudaMemcpy(h_lat.as_mut_ptr() as *mut c_void, cs.lat.ptr.add(g0 * lat_row) as *const c_void, h_lat.len(), CUDA_MEMCPY_D2H) }, "export comp lat")
                    .map_err(BackendError::other)?;
                cu(unsafe { cudaMemcpy(h_idx.as_mut_ptr() as *mut c_void, cs.idx.ptr.add(g0 * idx_row) as *const c_void, h_idx.len(), CUDA_MEMCPY_D2H) }, "export comp idx")
                    .map_err(BackendError::other)?;
                for g in g0..g1 {
                    let p = g * r + (r - 1);
                    let i = p - start;
                    let off = i * bpt + 8 + si * comp_slot_bytes;
                    let gi = g - g0;
                    data[off..off + lat_row].copy_from_slice(&h_lat[gi * lat_row..(gi + 1) * lat_row]);
                    data[off + lat_row..off + lat_row + idx_row].copy_from_slice(&h_idx[gi * idx_row..(gi + 1) * idx_row]);
                }
            }
            if r == 2 {
                let any_snap = (0..n).any(|i| (start + i) % 2 == 0 && (data[i * bpt + 4] & 0x02) != 0);
                if any_snap {
                    h_skv.resize(snap_bytes, 0);
                    h_ssc.resize(snap_bytes, 0);
                    cu(unsafe { cudaMemcpy(h_skv.as_mut_ptr() as *mut c_void, cs.snap_kv.ptr as *const c_void, snap_bytes, CUDA_MEMCPY_D2H) }, "export snap_kv")
                        .map_err(BackendError::other)?;
                    cu(unsafe { cudaMemcpy(h_ssc.as_mut_ptr() as *mut c_void, cs.snap_sc.ptr as *const c_void, snap_bytes, CUDA_MEMCPY_D2H) }, "export snap_sc")
                        .map_err(BackendError::other)?;
                    for i in 0..n {
                        let p = start + i;
                        if p % 2 == 0 && (data[i * bpt + 4] & 0x02) != 0 {
                            let slot = (p / 2) % COMP_SNAP_RING;
                            let off = i * bpt + 8 + si * comp_slot_bytes;
                            data[off..off + row_f32].copy_from_slice(&h_skv[slot * row_f32..(slot + 1) * row_f32]);
                            data[off + row_f32..off + 2 * row_f32].copy_from_slice(&h_ssc[slot * row_f32..(slot + 1) * row_f32]);
                        }
                    }
                }
            }
        }

        let w_start = start.max(win_live_from);
        let w_end = end;
        if w_start < w_end {
            let cnt = w_end - w_start;
            let w_row = hd * 2;
            let r0 = w_start % st.win_ring;
            let first = cnt.min(st.win_ring - r0);
            let second = cnt - first;
            let mut h_win = vec![0u8; cnt * w_row];
            for l in 0..nl {
                let (dev, wbuf) = if let Some(wp) = st.win_tp2.as_ref() {
                    (0i32, &wp[0][l])
                } else {
                    (self.layers[l].dev, &st.win[l])
                };
                set_dev(dev).map_err(BackendError::other)?;
                cu(unsafe { cudaMemcpy(h_win.as_mut_ptr() as *mut c_void, wbuf.ptr.add(r0 * w_row) as *const c_void, first * w_row, CUDA_MEMCPY_D2H) }, "export win 1")
                    .map_err(BackendError::other)?;
                if second > 0 {
                    cu(unsafe { cudaMemcpy(h_win.as_mut_ptr().add(first * w_row) as *mut c_void, wbuf.ptr as *const c_void, second * w_row, CUDA_MEMCPY_D2H) }, "export win 2")
                        .map_err(BackendError::other)?;
                }
                for j in 0..cnt {
                    let i = (w_start + j) - start;
                    let dst_off = i * bpt + win_off + l * w_row;
                    data[dst_off..dst_off + w_row].copy_from_slice(&h_win[j * w_row..(j + 1) * w_row]);
                }
            }
        }
        Ok(KvSegment::new(start, n, bpt, data))
    }

    fn import_kv(&mut self, seq: SeqId, seg: &KvSegment) -> Result<(), BackendError> {
        let src_layers = self.model.kv_source_list();
        let nl = self.model.n_layers();
        let hd = self.model.head_dim();
        let idim = (self.model.cfg.indexer.key_length as usize).max(128);
        let comp_slot_bytes = ((hd + idim) * 2).max(2 * hd * 4);
        let bpt = self.info.kv_bytes_per_token;
        let win_off = 8 + src_layers.len() * comp_slot_bytes;
        let st = self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
        if seg.start != st.len || seg.bpt != bpt {
            return Err(invalid("import not contiguous or wrong record size"));
        }
        let new_len = seg.end();
        if new_len > self.info.ctx_len {
            return Err(invalid("import exceeds context length"));
        }
        if seg.n == 0 {
            return Ok(());
        }
        for i in 0..seg.n {
            let rec = &seg.data[i * bpt..(i + 1) * bpt];
            st.tokens.push(u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]));
            if (rec[4] & 0x01) != 0 {
                st.win_valid_streak += 1;
            } else {
                st.win_valid_streak = 0;
            }
        }
        if new_len % 2 == 1 {
            st.last_even_snap_valid = (seg.data[(seg.n - 1) * bpt + 4] & 0x02) != 0;
        } else {
            st.last_even_snap_valid = true;
        }

        let lat_row = hd * 2;
        let idx_row = idim * 2;
        let row_f32 = hd * 4;
        let upload_comp = |cs: &mut GpuCompState, g0: usize, g1: usize, h_lat: &[u8], h_idx: &[u8]| -> Result<(), BackendError> {
            set_dev(cs.dev).map_err(BackendError::other)?;
            cu(unsafe { cudaMemcpy(cs.lat.ptr.add(g0 * lat_row) as *mut c_void, h_lat.as_ptr() as *const c_void, h_lat.len(), CUDA_MEMCPY_H2D) }, "import comp lat")
                .map_err(BackendError::other)?;
            cu(unsafe { cudaMemcpy(cs.idx.ptr.add(g0 * idx_row) as *mut c_void, h_idx.as_ptr() as *const c_void, h_idx.len(), CUDA_MEMCPY_H2D) }, "import comp idx")
                .map_err(BackendError::other)?;
            if let (Some(mlat), Some(midx)) = (&cs.mirror_lat, &cs.mirror_idx) {
                set_dev(1).map_err(BackendError::other)?;
                cu(unsafe { cudaMemcpy(mlat.ptr.add(g0 * lat_row) as *mut c_void, h_lat.as_ptr() as *const c_void, h_lat.len(), CUDA_MEMCPY_H2D) }, "import mirror lat")
                    .map_err(BackendError::other)?;
                cu(unsafe { cudaMemcpy(midx.ptr.add(g0 * idx_row) as *mut c_void, h_idx.as_ptr() as *const c_void, h_idx.len(), CUDA_MEMCPY_H2D) }, "import mirror idx")
                    .map_err(BackendError::other)?;
            }
            cs.n = g1;
            Ok(())
        };
        let upload_snap = |cs: &mut GpuCompState, slot: usize, kv: &[u8], sc: &[u8], set_st: bool| -> Result<(), BackendError> {
            set_dev(cs.dev).map_err(BackendError::other)?;
            cu(unsafe { cudaMemcpy(cs.snap_kv.ptr.add(slot * row_f32) as *mut c_void, kv.as_ptr() as *const c_void, row_f32, CUDA_MEMCPY_H2D) }, "import snap_kv")
                .map_err(BackendError::other)?;
            cu(unsafe { cudaMemcpy(cs.snap_sc.ptr.add(slot * row_f32) as *mut c_void, sc.as_ptr() as *const c_void, row_f32, CUDA_MEMCPY_H2D) }, "import snap_sc")
                .map_err(BackendError::other)?;
            if set_st {
                cu(unsafe { cudaMemcpy(cs.st_kv.ptr as *mut c_void, kv.as_ptr() as *const c_void, row_f32, CUDA_MEMCPY_H2D) }, "import st_kv")
                    .map_err(BackendError::other)?;
                cu(unsafe { cudaMemcpy(cs.st_sc.ptr as *mut c_void, sc.as_ptr() as *const c_void, row_f32, CUDA_MEMCPY_H2D) }, "import st_sc")
                    .map_err(BackendError::other)?;
            }
            Ok(())
        };

        for (si, &l) in src_layers.iter().enumerate() {
            let r = self.model.ratio(l).max(1);
            let g0 = seg.start / r;
            let g1 = new_len / r;
            if g1 > g0 {
                let ng = g1 - g0;
                let mut h_lat = vec![0u8; ng * lat_row];
                let mut h_idx = vec![0u8; ng * idx_row];
                for g in g0..g1 {
                    let p = g * r + (r - 1);
                    let i = p - seg.start;
                    let off = i * bpt + 8 + si * comp_slot_bytes;
                    let gi = g - g0;
                    h_lat[gi * lat_row..(gi + 1) * lat_row].copy_from_slice(&seg.data[off..off + lat_row]);
                    h_idx[gi * idx_row..(gi + 1) * idx_row].copy_from_slice(&seg.data[off + lat_row..off + lat_row + idx_row]);
                }
                if let Some(cp) = st.comp_tp2.as_mut() {
                    for g in 0..2 {
                        upload_comp(cp[g][l].as_mut().unwrap(), g0, g1, &h_lat, &h_idx)?;
                    }
                } else {
                    upload_comp(st.comp[l].as_mut().unwrap(), g0, g1, &h_lat, &h_idx)?;
                }
            }
            if r == 2 {
                for i in 0..seg.n {
                    let p = seg.start + i;
                    if p % 2 == 0 && (seg.data[i * bpt + 4] & 0x02) != 0 {
                        let slot = (p / 2) % COMP_SNAP_RING;
                        let off = i * bpt + 8 + si * comp_slot_bytes;
                        let kv = &seg.data[off..off + row_f32];
                        let sc = &seg.data[off + row_f32..off + 2 * row_f32];
                        let set_st = p + 1 == new_len;
                        if let Some(cp) = st.comp_tp2.as_mut() {
                            for g in 0..2 {
                                upload_snap(cp[g][l].as_mut().unwrap(), slot, kv, sc, set_st)?;
                            }
                        } else {
                            upload_snap(st.comp[l].as_mut().unwrap(), slot, kv, sc, set_st)?;
                        }
                    }
                }
            }
        }

        // Upload trailing valid sliding-window KV slots (up to win_ring)
        let mut trail_win = 0usize;
        while trail_win < seg.n && trail_win < st.win_ring {
            let idx_i = seg.n - 1 - trail_win;
            if (seg.data[idx_i * bpt + 4] & 0x01) != 0 {
                trail_win += 1;
            } else {
                break;
            }
        }
        if trail_win > 0 {
            let w_row = hd * 2;
            let i0 = seg.n - trail_win;
            let p0 = seg.start + i0;
            let r0 = p0 % st.win_ring;
            let first = trail_win.min(st.win_ring - r0);
            let second = trail_win - first;
            let mut h_win = vec![0u8; trail_win * w_row];
            for l in 0..nl {
                for j in 0..trail_win {
                    let src_off = (i0 + j) * bpt + win_off + l * w_row;
                    h_win[j * w_row..(j + 1) * w_row].copy_from_slice(&seg.data[src_off..src_off + w_row]);
                }
                if let Some(wp) = st.win_tp2.as_mut() {
                    for g in 0..2 {
                        set_dev(g as i32).map_err(BackendError::other)?;
                        cu(unsafe { cudaMemcpy(wp[g][l].ptr.add(r0 * w_row) as *mut c_void, h_win.as_ptr() as *const c_void, first * w_row, CUDA_MEMCPY_H2D) }, "import win 1")
                            .map_err(BackendError::other)?;
                        if second > 0 {
                            cu(unsafe { cudaMemcpy(wp[g][l].ptr as *mut c_void, h_win.as_ptr().add(first * w_row) as *const c_void, second * w_row, CUDA_MEMCPY_H2D) }, "import win 2")
                                .map_err(BackendError::other)?;
                        }
                    }
                } else {
                    let dev = self.layers[l].dev;
                    set_dev(dev).map_err(BackendError::other)?;
                    cu(unsafe { cudaMemcpy(st.win[l].ptr.add(r0 * w_row) as *mut c_void, h_win.as_ptr() as *const c_void, first * w_row, CUDA_MEMCPY_H2D) }, "import win 1")
                        .map_err(BackendError::other)?;
                    if second > 0 {
                        cu(unsafe { cudaMemcpy(st.win[l].ptr as *mut c_void, h_win.as_ptr().add(first * w_row) as *const c_void, second * w_row, CUDA_MEMCPY_H2D) }, "import win 2")
                            .map_err(BackendError::other)?;
                    }
                }
            }
        }
        st.len = new_len;
        Ok(())
    }

    fn rebuild_window(&mut self, seq: SeqId, tail: &[TokenId]) -> Result<(), BackendError> {
        if tail.is_empty() {
            return Ok(());
        }
        let (st_len, streak, snap_ok) = {
            let st = self.seqs.get(seq as usize).and_then(|s| s.as_ref()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
            (st.len, st.win_valid_streak, st.last_even_snap_valid)
        };
        if tail.len() > st_len {
            return Err(invalid("tail longer than the sequence"));
        }
        if streak >= tail.len() && snap_ok {
            return Ok(());
        }
        let mut s = st_len - tail.len();
        if s > 0 && s % 2 == 1 {
            s -= 1;
        }
        let replay_toks: Vec<u32> = {
            let streams: Vec<*mut c_void> = self.scratch.iter().map(|sc| sc.stream.raw).collect();
            let st = self.seqs.get_mut(seq as usize).and_then(|s| s.as_mut()).ok_or_else(|| invalid(format!("no such lane {seq}")))?;
            if let Some(wp) = st.win_tp2.as_mut() {
                for g in 0..2 {
                    set_dev(g as i32).map_err(BackendError::other)?;
                    for w in &wp[g] {
                        w.zero(streams[g]).map_err(BackendError::other)?;
                    }
                }
            } else {
                for (l, w) in st.win.iter().enumerate() {
                    let dev = self.layers[l].dev;
                    set_dev(dev).map_err(BackendError::other)?;
                    w.zero(streams[dev as usize]).map_err(BackendError::other)?;
                }
            }
            for cs in st.comp.iter_mut().flatten() {
                cs.n = s / cs.ratio;
            }
            if let Some(cp) = st.comp_tp2.as_mut() {
                for g in 0..2 {
                    for cs in cp[g].iter_mut().flatten() {
                        cs.n = s / cs.ratio;
                    }
                }
            }
            st.tokens[s..st_len].to_vec()
        };
        let chunk = self.info.max_window.min(MAX_TOKENS).max(1);
        let nl = self.model.n_layers();
        let mut off = 0;
        while off < replay_toks.len() {
            let n = chunk.min(replay_toks.len() - off);
            let _ = self.run_chunk(seq, &replay_toks[off..off + n], s + off, false, false, nl).map_err(BackendError::other)?;
            off += n;
        }
        if let Some(st) = self.seqs[seq as usize].as_mut() {
            st.win_valid_streak = st_len - s;
            st.last_even_snap_valid = true;
        }
        Ok(())
    }

    fn set_routing_trace(&mut self, on: bool) {
        self.routing_on = on;
    }

    fn draft_tokens(&mut self, seq: SeqId, pending: TokenId, max: usize) -> Option<Vec<TokenId>> {
        if max == 0 || !self.has_dspark() {
            return None;
        }
        match self.draft_dspark(seq, pending as u32) {
            Ok(Some(blk)) => Some(blk.iter().take(max).map(|&t| t as TokenId).collect()),
            _ => None,
        }
    }
}
