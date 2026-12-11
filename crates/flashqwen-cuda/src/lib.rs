//! CUDA layer for FlashQwen: device context, the embedded kernel module, raw device buffers and launches.
//!
//! The engine runs everything on one stream and later captures the token step into a CUDA graph, so buffers are
//! addressed by raw device pointers and cudarc's per-buffer event tracking is disabled.

mod nvml;

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use cudarc::driver::sys::CUdevice_attribute as Attr;
use cudarc::driver::{CudaContext, CudaEvent, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

pub use cudarc;

/// Every kernel in `kernels/*.cu`, compiled by build.rs into one fatbin.
static KERNELS_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/flashqwen_kernels.fatbin"));

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub total_mem: usize,
    pub sm_count: i32,
    pub l2_bytes: i32,
}

/// One kernel argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    Ptr(u64),
    I32(i32),
    I64(i64),
    F32(f32),
}

impl From<&DevBuf> for Arg {
    fn from(b: &DevBuf) -> Self {
        Arg::Ptr(b.ptr)
    }
}

/// A device allocation addressed by raw pointer, or a view into one (`view`).
pub struct DevBuf {
    _slice: Option<CudaSlice<u8>>,
    pub ptr: u64,
    pub bytes: usize,
}

impl DevBuf {
    /// `bytes` bytes from `off` on, without owning them: the buffer must outlive the view.
    pub fn view(&self, off: usize, bytes: usize) -> DevBuf {
        assert!(off + bytes <= self.bytes, "view past the buffer");
        DevBuf { _slice: None, ptr: self.ptr + off as u64, bytes }
    }

    /// Pointer `off` bytes into the buffer.
    pub fn at(&self, off: usize) -> u64 {
        debug_assert!(off <= self.bytes);
        self.ptr + off as u64
    }
}

/// One GPU: context, main stream, the loaded kernel module and its functions.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    pub module: Arc<CudaModule>,
    pub info: DeviceInfo,
    funcs: std::sync::Mutex<HashMap<String, CudaFunction>>,
    /// When set, every launch is bracketed by timing events (see `profile_start` / `profile_report`).
    prof: std::sync::Mutex<Option<Vec<(String, CudaEvent, CudaEvent)>>>,
    /// Section name prefixed to kernel names in the profile.
    tag: std::sync::Mutex<&'static str>,
    /// Host-mapped pinned landing buffer for small reads (READ_PINNED bytes, allocated on first use): fq_copy
    /// writes into it right behind the kernels (a copy into pageable memory waits for the host to stage it, ~30 us
    /// of an idle GPU after a decode step, and a copy-engine copy starts late on Windows).
    readback: std::sync::Mutex<Option<HostBuf>>,
}

const READ_PINNED: usize = 64 << 10;

impl Gpu {
    pub fn new(ordinal: usize) -> Result<Self> {
        // syncs spin instead of sleeping: a decode step's result reaches the host ~tens of microseconds sooner (a
        // sleeping thread's wake-up on Windows), and the next step launches that much earlier
        if !std::env::var("FLASHQWEN_SYNC_SLEEP").is_ok_and(|v| v == "1") {
            unsafe {
                use cudarc::driver::sys;
                let _ = sys::cuInit(0);
                let mut dev = 0;
                if sys::cuDeviceGet(&mut dev, ordinal as i32) == sys::CUresult::CUDA_SUCCESS {
                    let _ = sys::cuDevicePrimaryCtxSetFlags_v2(dev, sys::CUctx_flags_enum::CU_CTX_SCHED_SPIN as u32);
                }
            }
        }
        let ctx = CudaContext::new(ordinal).context("creating CUDA context (is an NVIDIA driver installed?)")?;
        // single stream + graph capture: cudarc's cross-stream event bookkeeping is unnecessary overhead
        unsafe { ctx.disable_event_tracking() };
        let attr = |a| ctx.attribute(a).map_err(anyhow::Error::from);
        let mut info = DeviceInfo {
            ordinal,
            name: ctx.name()?,
            compute_capability: (
                attr(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
                attr(Attr::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
            ),
            total_mem: ctx.total_mem()?,
            sm_count: attr(Attr::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
            l2_bytes: attr(Attr::CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE)?,
        };
        // (checks) FLASHQWEN_FORCE_CC=75: take the code paths of an older GPU (with a build of its PTX, which the
        // driver compiles for this one)
        if let Some(cc) = std::env::var("FLASHQWEN_FORCE_CC").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
            info.compute_capability = (cc / 10, cc % 10);
        }
        let (major, minor) = info.compute_capability;
        anyhow::ensure!(
            (major, minor) >= (7, 5),
            "{} has compute capability {major}.{minor}; FlashQwen needs 7.5 or newer (Turing / RTX 20xx and later)",
            info.name
        );
        let module = ctx
            .load_module(Ptx::from_binary(KERNELS_FATBIN.to_vec()))
            .context("loading kernel fatbin: this build may not include your GPU architecture (see FLASHQWEN_CUDA_ARCHS)")?;
        // a real stream: the legacy default stream cannot be captured into a CUDA graph
        let stream = ctx.new_stream()?;
        Ok(Self { ctx, stream, module, info, funcs: Default::default(), prof: Default::default(), tag: std::sync::Mutex::new(""), readback: Default::default() })
    }

    /// Free VRAM that can really be used: the smaller of CUDA's figure and NVML's device-wide one (on Windows CUDA
    /// counts other processes' memory as available because the driver can page it out to system RAM).
    pub fn free_vram(&self) -> Result<usize> {
        let (cu_free, _) = cudarc::driver::result::mem_get_info()?;
        let mut buf = [0 as std::ffi::c_char; 32];
        let r = unsafe { cudarc::driver::sys::cuDeviceGetPCIBusId(buf.as_mut_ptr(), buf.len() as i32, self.ctx.cu_device()) };
        let pci = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned();
        let nv_free = if r == cudarc::driver::sys::CUresult::CUDA_SUCCESS { nvml::free_bytes(&pci) } else { None };
        Ok(nv_free.map_or(cu_free, |n| cu_free.min(n as usize)))
    }

    pub fn func(&self, name: &str) -> Result<CudaFunction> {
        let mut f = self.funcs.lock().unwrap();
        if let Some(k) = f.get(name) {
            return Ok(k.clone());
        }
        let k = self.module.load_function(name).with_context(|| format!("kernel `{name}` not found"))?;
        f.insert(name.to_owned(), k.clone());
        Ok(k)
    }

    /// Allocate `bytes` of zeroed device memory.
    pub fn alloc(&self, bytes: usize) -> Result<DevBuf> {
        let slice = self.stream.alloc_zeros::<u8>(bytes.max(1))?;
        let ptr = raw_ptr(&slice, &self.stream);
        Ok(DevBuf { ptr, bytes, _slice: Some(slice) })
    }

    /// Upload host bytes into a new device buffer.
    pub fn upload(&self, data: &[u8]) -> Result<DevBuf> {
        let slice = self.stream.clone_htod(data)?;
        let ptr = raw_ptr(&slice, &self.stream);
        Ok(DevBuf { ptr, bytes: data.len(), _slice: Some(slice) })
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<DevBuf> {
        self.upload(as_bytes(data))
    }

    /// Copy host bytes into an existing device location.
    pub fn write(&self, dst: u64, data: &[u8]) -> Result<()> {
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, data, self.stream.cu_stream()) }?;
        Ok(())
    }

    /// Pinned host memory of `bytes` (page-locked: copies to and from it run at the full PCIe rate, asynchronously);
    /// `mapped`: also addressable by kernels and device copies (HostBuf::dev).
    pub fn alloc_host(&self, bytes: usize, mapped: bool) -> Result<HostBuf> {
        use cudarc::driver::sys;
        self.ctx.bind_to_thread()?;
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | if mapped { sys::CU_MEMHOSTALLOC_DEVICEMAP } else { 0 };
        let mut p = std::ptr::null_mut();
        let mut r = unsafe { sys::cuMemHostAlloc(&mut p, bytes.max(1), flags) };
        let mut layout = None;
        if r != sys::CUresult::CUDA_SUCCESS {
            // On Windows cuMemHostAlloc fails now and then with CUDA_ERROR_ALREADY_MAPPED (seen in a few loads of 30 with
            // gigabytes of offloaded experts) and keeps failing on retries. Pinning memory of our own still works.
            let first = r;
            let l = std::alloc::Layout::from_size_align(bytes.max(1).next_multiple_of(1 << 16), 1 << 16)?;
            let q = unsafe { std::alloc::alloc_zeroed(l) };
            anyhow::ensure!(!q.is_null(), "allocating {} MiB of system RAM failed", bytes >> 20);
            let rflags = sys::CU_MEMHOSTREGISTER_PORTABLE | if mapped { sys::CU_MEMHOSTREGISTER_DEVICEMAP } else { 0 };
            r = unsafe { sys::cuMemHostRegister_v2(q as *mut std::ffi::c_void, l.size(), rflags) };
            if r != sys::CUresult::CUDA_SUCCESS {
                unsafe { std::alloc::dealloc(q, l) };
                anyhow::bail!("pinning {} MiB of system RAM failed ({first:?}, then {r:?})", bytes >> 20);
            }
            p = q as *mut std::ffi::c_void;
            layout = Some(l);
        }
        let mut dev = 0;
        if mapped {
            let r = unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, p, 0) };
            if r != sys::CUresult::CUDA_SUCCESS {
                drop(HostBuf { ptr: p as *mut u8, dev: 0, bytes, layout, _ctx: self.ctx.clone() });
                anyhow::bail!("mapping pinned memory for the GPU failed ({r:?})");
            }
        }
        if layout.is_none() {
            unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        }
        Ok(HostBuf { ptr: p as *mut u8, dev, bytes, layout, _ctx: self.ctx.clone() })
    }

    /// Queue a call of `f(data)` on the CPU after the work before it (a host node when capturing a graph). `f` must not
    /// call CUDA and `data` must stay valid until it has run.
    pub fn launch_host(&self, f: unsafe extern "C" fn(*mut std::ffi::c_void), data: *mut std::ffi::c_void) -> Result<()> {
        let r = unsafe { cudarc::driver::sys::cuLaunchHostFunc(self.stream.cu_stream(), Some(f), data) };
        anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "queuing a host function failed ({r:?})");
        Ok(())
    }

    /// Copy `bytes` from pinned host memory at `src` to the device at `dst` on `stream` (asynchronously).
    pub fn write_from(&self, stream: &CudaStream, dst: u64, src: *const u8, bytes: usize) -> Result<()> {
        let data = unsafe { std::slice::from_raw_parts(src, bytes) };
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, data, stream.cu_stream()) }?;
        Ok(())
    }

    /// Copy `bytes` between device locations (on the stream, asynchronously).
    pub fn copy(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        unsafe { cudarc::driver::result::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream()) }?;
        Ok(())
    }

    /// Copy `n` f32 values from device to host (synchronizes the stream).
    pub fn read_f32(&self, src: u64, n: usize) -> Result<Vec<f32>> {
        let mut out = vec![0f32; n];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4),
                src,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// Copy `n` values of a plain type from device to host (synchronizes the stream).
    pub fn read<T: Copy + Default>(&self, src: u64, n: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); n];
        let bytes = std::mem::size_of_val(&out[..]);
        if bytes <= READ_PINNED {
            let mut rb = self.readback.lock().unwrap();
            if rb.is_none() {
                *rb = Some(self.alloc_host(READ_PINNED, true)?);
            }
            let h = rb.as_ref().unwrap();
            // a kernel writes the bytes into the host-mapped buffer: no copy-engine transfer to wait for
            if std::env::var_os("FLASHQWEN_DTOH_ENGINE").is_none() {
                let blocks = bytes.div_ceil(16 * 256).clamp(1, 64) as u32;
                self.launch("fq_copy", (blocks, 1), 256, &[Arg::Ptr(src), Arg::Ptr(h.dev), Arg::I64(bytes as i64)])?;
            } else {
                unsafe {
                    cudarc::driver::sys::cuMemcpyDtoHAsync_v2(h.ptr as *mut std::ffi::c_void, src, bytes, self.stream.cu_stream()).result()?;
                }
            }
            self.stream.synchronize()?;
            unsafe { std::ptr::copy_nonoverlapping(h.ptr, out.as_mut_ptr() as *mut u8, bytes) };
            return Ok(out);
        }
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, std::mem::size_of_val(&out[..])),
                src,
                self.stream.cu_stream(),
            )
        }?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub fn sync(&self) -> Result<()> {
        Ok(self.stream.synchronize()?)
    }

    /// Launch kernel `name` with a 1-D/2-D grid.
    pub fn launch(&self, name: &str, grid: (u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.launch3(name, (grid.0, grid.1, 1), block, 0, args)
    }

    /// Launch with a 3-D grid and dynamic shared memory.
    pub fn launch3(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[Arg]) -> Result<()> {
        let f = self.func(name)?;
        let mut l = self.stream.launch_builder(&f);
        for a in args {
            match a {
                Arg::Ptr(p) => l.arg(p),
                Arg::I32(v) => l.arg(v),
                Arg::I64(v) => l.arg(v),
                Arg::F32(v) => l.arg(v),
            };
        }
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: smem };
        let mut prof = self.prof.lock().unwrap();
        let ev0 = match prof.as_ref() {
            Some(_) => Some(self.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?),
            None => None,
        };
        unsafe { l.launch(cfg) }.with_context(|| format!("launching {name}"))?;
        if let (Some(p), Some(e0)) = (prof.as_mut(), ev0) {
            let e1 = self.stream.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            p.push((format!("{}{name}", self.tag.lock().unwrap()), e0, e1));
        }
        Ok(())
    }

    /// Name the section the next launches belong to in the profile (e.g. "moe/").
    pub fn set_tag(&self, tag: &'static str) {
        *self.tag.lock().unwrap() = tag;
    }

    pub fn profiling(&self) -> bool {
        self.prof.lock().unwrap().is_some()
    }

    /// Start timing every launch (GPU time between events around each kernel).
    pub fn profile_start(&self) {
        *self.prof.lock().unwrap() = Some(Vec::new());
    }

    /// Stop timing; returns (kernel, launches, total ms) sorted by time, the largest first.
    pub fn profile_report(&self) -> Result<Vec<(String, usize, f64)>> {
        let Some(v) = self.prof.lock().unwrap().take() else { return Ok(Vec::new()) };
        self.sync()?;
        let mut agg: HashMap<String, (usize, f64)> = HashMap::new();
        for (name, a, b) in &v {
            let e = agg.entry(name.clone()).or_default();
            e.0 += 1;
            e.1 += a.elapsed_ms(b)? as f64;
        }
        let mut out: Vec<(String, usize, f64)> = agg.into_iter().map(|(k, (n, t))| (k, n, t)).collect();
        out.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok(out)
    }
}

fn raw_ptr(slice: &CudaSlice<u8>, stream: &CudaStream) -> u64 {
    let (ptr, _guard) = slice.device_ptr(stream);
    ptr
}

/// Pinned (page-locked) host memory from `Gpu::alloc_host`.
pub struct HostBuf {
    pub ptr: *mut u8,
    /// the device address of mapped memory (0 when not mapped)
    pub dev: u64,
    pub bytes: usize,
    /// memory of our own registered with the driver (else from cuMemHostAlloc)
    layout: Option<std::alloc::Layout>,
    /// (freed before the context)
    _ctx: Arc<CudaContext>,
}

unsafe impl Send for HostBuf {}
unsafe impl Sync for HostBuf {}

impl Drop for HostBuf {
    fn drop(&mut self) {
        use cudarc::driver::sys;
        match self.layout {
            None => unsafe { sys::cuMemFreeHost(self.ptr as *mut std::ffi::c_void) },
            Some(l) => unsafe {
                sys::cuMemHostUnregister(self.ptr as *mut std::ffi::c_void);
                std::alloc::dealloc(self.ptr, l);
                sys::CUresult::CUDA_SUCCESS
            },
        };
    }
}

pub fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

