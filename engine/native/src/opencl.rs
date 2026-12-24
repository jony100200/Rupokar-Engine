//! Cross-platform OpenCL 3.0 packed ConvRot backend (Intel Arc Pro B60 DP4A + tiered VRAM/host cache).
//! Dynamically loads OpenCL runtime (`OpenCL.dll` / `libOpenCL.so.1`) with zero external crates.
//! No silent CPU fallback; every driver status and buffer budget check fails closed.

use crate::{
    checkpoint::{self, Checkpoint, Error},
    device_budget::DeviceBudget,
    opencl_ops,
    packed_gpu::{CachedHostTile, PackedBackend, PackedPlan, PackedTileKey},
};
use std::{
    cell::Cell,
    collections::{BTreeMap, HashMap, VecDeque},
    ffi::{c_char, c_void, CStr, CString},
    fmt::Write as _,
    marker::PhantomData,
    ptr,
    rc::Rc,
    thread::ThreadId,
};

type ClPlatformId = *mut c_void;
type ClDeviceId = *mut c_void;
type ClContext = *mut c_void;
type ClCommandQueue = *mut c_void;
pub(crate) type ClMem = *mut c_void;
type ClProgram = *mut c_void;
type ClKernel = *mut c_void;
type ClEvent = *mut c_void;

const CL_SUCCESS: i32 = 0;
const CL_FALSE: u32 = 0;
const CL_TRUE: u32 = 1;
const CL_EVENT_COMMAND_EXECUTION_STATUS: u32 = 0x11D3;
const CL_COMPLETE: i32 = 0;
const STAGING_POOL_CAP_BYTES: usize = 128 * 1024 * 1024;
const CL_PLATFORM_NAME: u32 = 0x0902;
const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_VENDOR_ID: u32 = 0x1001;
const CL_DEVICE_MAX_COMPUTE_UNITS: u32 = 0x1002;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: u32 = 0x1010;
const CL_DEVICE_SINGLE_FP_CONFIG: u32 = 0x101B;
const CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT: u64 = 1 << 7;
const CL_DEVICE_GLOBAL_MEM_SIZE: u32 = 0x101F;
const CL_DEVICE_LOCAL_MEM_SIZE: u32 = 0x1023;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DRIVER_VERSION: u32 = 0x102D;
const CL_DEVICE_EXTENSIONS: u32 = 0x1030;
const CL_MEM_READ_WRITE: u64 = 1 << 0;
const CL_MEM_READ_ONLY: u64 = 1 << 2;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
    fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
    fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
}

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

struct DynLib(*mut c_void);
impl DynLib {
    #[cfg(windows)]
    fn open_opencl() -> Result<Self, Error> {
        let h = unsafe { LoadLibraryA(c"OpenCL.dll".as_ptr()) };
        if h.is_null() {
            return Err(Error::Invalid("OpenCL.dll unavailable"));
        }
        Ok(Self(h))
    }
    #[cfg(unix)]
    fn open_opencl() -> Result<Self, Error> {
        const RTLD_NOW: i32 = 2;
        for name in [c"libOpenCL.so.1", c"libOpenCL.so"] {
            let h = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
            if !h.is_null() {
                return Ok(Self(h));
            }
        }
        Err(Error::Invalid("libOpenCL.so unavailable"))
    }
    unsafe fn symbol<T>(&self, name: &CStr) -> Result<T, Error> {
        if std::mem::size_of::<T>() != std::mem::size_of::<*mut c_void>() {
            return Err(Error::Invalid("OpenCL symbol size mismatch"));
        }
        #[cfg(windows)]
        let sym = unsafe { GetProcAddress(self.0, name.as_ptr()) };
        #[cfg(unix)]
        let sym = unsafe { dlsym(self.0, name.as_ptr()) };
        if sym.is_null() {
            return Err(Error::Invalid("missing OpenCL symbol"));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&sym) })
    }
}
impl Drop for DynLib {
    fn drop(&mut self) {
        if !self.0.is_null() {
            #[cfg(windows)]
            unsafe {
                let _ = FreeLibrary(self.0);
            }
            #[cfg(unix)]
            unsafe {
                let _ = dlclose(self.0);
            }
        }
    }
}

type FnGetPlatformIds = unsafe extern "system" fn(u32, *mut ClPlatformId, *mut u32) -> i32;
type FnGetPlatformInfo = unsafe extern "system" fn(ClPlatformId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnGetDeviceIds = unsafe extern "system" fn(ClPlatformId, u64, u32, *mut ClDeviceId, *mut u32) -> i32;
type FnGetDeviceInfo = unsafe extern "system" fn(ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnCreateContext = unsafe extern "system" fn(
    *const isize,
    u32,
    *const ClDeviceId,
    Option<unsafe extern "system" fn(*const c_char, *const c_void, usize, *mut c_void)>,
    *mut c_void,
    *mut i32,
) -> ClContext;
type FnReleaseContext = unsafe extern "system" fn(ClContext) -> i32;
type FnCreateCommandQueue = unsafe extern "system" fn(ClContext, ClDeviceId, u64, *mut i32) -> ClCommandQueue;
type FnReleaseCommandQueue = unsafe extern "system" fn(ClCommandQueue) -> i32;
type FnCreateProgramWithSource =
    unsafe extern "system" fn(ClContext, u32, *const *const c_char, *const usize, *mut i32) -> ClProgram;
type FnBuildProgram = unsafe extern "system" fn(
    ClProgram,
    u32,
    *const ClDeviceId,
    *const c_char,
    Option<unsafe extern "system" fn(ClProgram, *mut c_void)>,
    *mut c_void,
) -> i32;
type FnGetProgramBuildInfo =
    unsafe extern "system" fn(ClProgram, ClDeviceId, u32, usize, *mut c_void, *mut usize) -> i32;
type FnReleaseProgram = unsafe extern "system" fn(ClProgram) -> i32;
type FnCreateKernel = unsafe extern "system" fn(ClProgram, *const c_char, *mut i32) -> ClKernel;
type FnReleaseKernel = unsafe extern "system" fn(ClKernel) -> i32;
type FnSetKernelArg = unsafe extern "system" fn(ClKernel, u32, usize, *const c_void) -> i32;
type FnEnqueueNdRangeKernel = unsafe extern "system" fn(
    ClCommandQueue,
    ClKernel,
    u32,
    *const usize,
    *const usize,
    *const usize,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnCreateBuffer = unsafe extern "system" fn(ClContext, u64, usize, *mut c_void, *mut i32) -> ClMem;
type FnReleaseMemObject = unsafe extern "system" fn(ClMem) -> i32;
type FnEnqueueWriteBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    u32,
    usize,
    usize,
    *const c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnEnqueueReadBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    u32,
    usize,
    usize,
    *mut c_void,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnEnqueueCopyBuffer = unsafe extern "system" fn(
    ClCommandQueue,
    ClMem,
    ClMem,
    usize,
    usize,
    usize,
    u32,
    *const ClEvent,
    *mut ClEvent,
) -> i32;
type FnFinish = unsafe extern "system" fn(ClCommandQueue) -> i32;
type FnWaitForEvents = unsafe extern "system" fn(u32, *const ClEvent) -> i32;
type FnGetEventInfo = unsafe extern "system" fn(ClEvent, u32, usize, *mut c_void, *mut usize) -> i32;
type FnReleaseEvent = unsafe extern "system" fn(ClEvent) -> i32;

struct ClApi {
    get_platform_ids: FnGetPlatformIds,
    get_platform_info: FnGetPlatformInfo,
    get_device_ids: FnGetDeviceIds,
    get_device_info: FnGetDeviceInfo,
    create_context: FnCreateContext,
    release_context: FnReleaseContext,
    create_command_queue: FnCreateCommandQueue,
    release_command_queue: FnReleaseCommandQueue,
    create_program_with_source: FnCreateProgramWithSource,
    build_program: FnBuildProgram,
    get_program_build_info: FnGetProgramBuildInfo,
    release_program: FnReleaseProgram,
    create_kernel: FnCreateKernel,
    release_kernel: FnReleaseKernel,
    set_kernel_arg: FnSetKernelArg,
    enqueue_nd_range_kernel: FnEnqueueNdRangeKernel,
    create_buffer: FnCreateBuffer,
    release_mem_object: FnReleaseMemObject,
    enqueue_write_buffer: FnEnqueueWriteBuffer,
    enqueue_read_buffer: FnEnqueueReadBuffer,
    enqueue_copy_buffer: FnEnqueueCopyBuffer,
    finish: FnFinish,
    wait_for_events: FnWaitForEvents,
    get_event_info: FnGetEventInfo,
    release_event: FnReleaseEvent,
    // Keep shared library loaded after all function pointers and handles drop.
    _lib: DynLib,
}

impl ClApi {
    fn load() -> Result<Self, Error> {
        let lib = DynLib::open_opencl()?;
        // SAFETY: All symbols match standard OpenCL C ABI (`extern "system"`).
        unsafe {
            Ok(Self {
                get_platform_ids: lib.symbol(c"clGetPlatformIDs")?,
                get_platform_info: lib.symbol(c"clGetPlatformInfo")?,
                get_device_ids: lib.symbol(c"clGetDeviceIDs")?,
                get_device_info: lib.symbol(c"clGetDeviceInfo")?,
                create_context: lib.symbol(c"clCreateContext")?,
                release_context: lib.symbol(c"clReleaseContext")?,
                create_command_queue: lib.symbol(c"clCreateCommandQueue")?,
                release_command_queue: lib.symbol(c"clReleaseCommandQueue")?,
                create_program_with_source: lib.symbol(c"clCreateProgramWithSource")?,
                build_program: lib.symbol(c"clBuildProgram")?,
                get_program_build_info: lib.symbol(c"clGetProgramBuildInfo")?,
                release_program: lib.symbol(c"clReleaseProgram")?,
                create_kernel: lib.symbol(c"clCreateKernel")?,
                release_kernel: lib.symbol(c"clReleaseKernel")?,
                set_kernel_arg: lib.symbol(c"clSetKernelArg")?,
                enqueue_nd_range_kernel: lib.symbol(c"clEnqueueNDRangeKernel")?,
                create_buffer: lib.symbol(c"clCreateBuffer")?,
                release_mem_object: lib.symbol(c"clReleaseMemObject")?,
                enqueue_write_buffer: lib.symbol(c"clEnqueueWriteBuffer")?,
                enqueue_read_buffer: lib.symbol(c"clEnqueueReadBuffer")?,
                enqueue_copy_buffer: lib.symbol(c"clEnqueueCopyBuffer")?,
                finish: lib.symbol(c"clFinish")?,
                wait_for_events: lib.symbol(c"clWaitForEvents")?,
                get_event_info: lib.symbol(c"clGetEventInfo")?,
                release_event: lib.symbol(c"clReleaseEvent")?,
                _lib: lib,
            })
        }
    }
}

fn cl_check(code: i32, ctx: &str) -> Result<(), Error> {
    if code == CL_SUCCESS {
        Ok(())
    } else {
        eprintln!("OpenCL status {code} during {ctx}");
        Err(Error::Invalid("OpenCL driver failure"))
    }
}

thread_local! {
    static OCL_DEVICE_BUDGET: Cell<DeviceBudget> = const { Cell::new(DeviceBudget::new(usize::MAX)) };
}

fn ocl_account(f: impl FnOnce(&mut DeviceBudget)) {
    OCL_DEVICE_BUDGET.with(|cell| {
        let mut b = cell.get();
        f(&mut b);
        cell.set(b);
    });
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenClInfo {
    pub platform_name: String,
    pub device_name: String,
    pub vendor_id: u32,
    pub driver_version: String,
    pub compute_units: u32,
    pub global_mem_bytes: u64,
    pub max_alloc_bytes: u64,
    pub local_mem_bytes: u64,
    pub has_dp4a: bool,
    pub has_dpas: bool,
    /// Minimum subgroup size advertised by `CL_DEVICE_SUB_GROUP_SIZES_INTEL` (16 on Xe2/PVC, 8 on Xe1, 0 if unknown).
    pub min_sub_group_size: usize,
    /// True only when the device natively supports SIMD16 XMX DPAS (`has_dpas && min_sub_group_size >= 16`).
    pub has_dpas_sg16: bool,
}

struct ClRuntime {
    api: Rc<ClApi>,
    ctx: ClContext,
    queue: ClCommandQueue,
}
impl Drop for ClRuntime {
    fn drop(&mut self) {
        unsafe {
            if !self.queue.is_null() {
                let _ = (self.api.finish)(self.queue);
                let _ = (self.api.release_command_queue)(self.queue);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.release_context)(self.ctx);
            }
        }
    }
}

struct ClProgramWrap {
    api: Rc<ClApi>,
    raw: ClProgram,
}
impl Drop for ClProgramWrap {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.release_program)(self.raw);
            }
        }
    }
}

struct ClKernelWrap {
    api: Rc<ClApi>,
    raw: ClKernel,
    _prog: Rc<ClProgramWrap>,
}
impl Drop for ClKernelWrap {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.release_kernel)(self.raw);
            }
        }
    }
}

struct ClEventWrap {
    api: Rc<ClApi>,
    raw: ClEvent,
}
impl ClEventWrap {
    fn is_complete(&self) -> bool {
        if self.raw.is_null() {
            return true;
        }
        let mut status: i32 = 1;
        let rc = unsafe {
            (self.api.get_event_info)(
                self.raw,
                CL_EVENT_COMMAND_EXECUTION_STATUS,
                std::mem::size_of::<i32>(),
                (&mut status as *mut i32).cast(),
                ptr::null_mut(),
            )
        };
        rc == CL_SUCCESS && status <= CL_COMPLETE
    }
    fn wait(&self) -> Result<(), Error> {
        if self.raw.is_null() {
            return Ok(());
        }
        cl_check(unsafe { (self.api.wait_for_events)(1, &self.raw) }, "clWaitForEvents")
    }
}
impl Drop for ClEventWrap {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                let _ = (self.api.release_event)(self.raw);
            }
        }
    }
}

pub(crate) struct ClBuffer {
    rt: Option<Rc<ClRuntime>>,
    pub(crate) mem: ClMem,
    pub(crate) cap: usize,
    flags: u64,
    _thread: PhantomData<Rc<()>>,
}
impl ClBuffer {
    fn new(rt: &Rc<ClRuntime>, flags: u64) -> Self {
        Self { rt: Some(Rc::clone(rt)), mem: ptr::null_mut(), cap: 0, flags, _thread: PhantomData }
    }
    pub(crate) fn release(&mut self) {
        if !self.mem.is_null() {
            if let Some(rt) = &self.rt {
                unsafe {
                    let _ = (rt.api.release_mem_object)(self.mem);
                }
            }
            ocl_account(|b| b.released(self.cap));
            self.mem = ptr::null_mut();
            self.cap = 0;
        }
    }
    pub(crate) fn ensure(&mut self, n: usize) -> Result<(), Error> {
        if n <= self.cap {
            return Ok(());
        }
        OCL_DEVICE_BUDGET.with(|b| b.get().admit(self.cap, n))?;
        self.release();
        if n == 0 {
            return Ok(());
        }
        let rt = self.rt.as_ref().ok_or(Error::Invalid("uninitialized OpenCL buffer"))?;
        let mut status = CL_SUCCESS;
        let mem = unsafe { (rt.api.create_buffer)(rt.ctx, self.flags, n, ptr::null_mut(), &mut status) };
        cl_check(status, "clCreateBuffer")?;
        if mem.is_null() {
            return Err(Error::Invalid("null OpenCL buffer"));
        }
        self.mem = mem;
        self.cap = n;
        ocl_account(|b| b.allocated(n));
        Ok(())
    }
    pub(crate) fn write_async<T>(&self, data: &[T]) -> Result<(), Error> {
        let n = std::mem::size_of_val(data);
        if n > self.cap {
            return Err(Error::Budget);
        }
        if n == 0 {
            return Ok(());
        }
        let rt = self.rt.as_ref().ok_or(Error::Invalid("uninitialized OpenCL buffer"))?;
        let st = unsafe {
            (rt.api.enqueue_write_buffer)(
                rt.queue,
                self.mem,
                CL_FALSE,
                0,
                n,
                data.as_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(st, "clEnqueueWriteBuffer(async)")
    }
    fn write_async_event<T>(&self, data: &[T]) -> Result<ClEventWrap, Error> {
        let n = std::mem::size_of_val(data);
        if n > self.cap {
            return Err(Error::Budget);
        }
        let rt = self.rt.as_ref().ok_or(Error::Invalid("uninitialized OpenCL buffer"))?;
        if n == 0 {
            return Ok(ClEventWrap { api: Rc::clone(&rt.api), raw: ptr::null_mut() });
        }
        let mut ev: ClEvent = ptr::null_mut();
        let st = unsafe {
            (rt.api.enqueue_write_buffer)(
                rt.queue,
                self.mem,
                CL_FALSE,
                0,
                n,
                data.as_ptr().cast(),
                0,
                ptr::null(),
                &mut ev,
            )
        };
        cl_check(st, "clEnqueueWriteBuffer(async)")?;
        Ok(ClEventWrap { api: Rc::clone(&rt.api), raw: ev })
    }
    pub(crate) fn write_sync<T>(&self, data: &[T]) -> Result<(), Error> {
        self.write_sync_at(0, data)
    }
    pub(crate) fn write_sync_at<T>(&self, offset: usize, data: &[T]) -> Result<(), Error> {
        let n = std::mem::size_of_val(data);
        if offset.checked_add(n).is_none_or(|end| end > self.cap) {
            return Err(Error::Budget);
        }
        if n == 0 {
            return Ok(());
        }
        let rt = self.rt.as_ref().ok_or(Error::Invalid("uninitialized OpenCL buffer"))?;
        let st = unsafe {
            (rt.api.enqueue_write_buffer)(
                rt.queue,
                self.mem,
                CL_TRUE,
                offset,
                n,
                data.as_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(st, "clEnqueueWriteBuffer(sync)")
    }
    pub(crate) fn read_sync<T>(&self, out: &mut [T]) -> Result<(), Error> {
        self.read_sync_at(0, out)
    }
    pub(crate) fn read_sync_at<T>(&self, offset: usize, out: &mut [T]) -> Result<(), Error> {
        let n = std::mem::size_of_val(out);
        if offset.checked_add(n).is_none_or(|end| end > self.cap) {
            return Err(Error::Budget);
        }
        if n == 0 {
            return Ok(());
        }
        let rt = self.rt.as_ref().ok_or(Error::Invalid("uninitialized OpenCL buffer"))?;
        let st = unsafe {
            (rt.api.enqueue_read_buffer)(
                rt.queue,
                self.mem,
                CL_TRUE,
                offset,
                n,
                out.as_mut_ptr().cast(),
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(st, "clEnqueueReadBuffer")
    }
}
impl Drop for ClBuffer {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Hash, PartialEq, Eq)]
struct RawTensorKey {
    checkpoint_id: u64,
    offset: u64,
    len: usize,
    converted_f32: bool,
}
pub(crate) struct RawTensorKeyRange {
    pub(crate) file_offset: u64,
    pub(crate) tensor_offset: u64,
    pub(crate) len: usize,
}
#[derive(Clone)]
pub(crate) enum DeviceTensor {
    Cached(Rc<ClBuffer>),
    Fallback,
}
impl DeviceTensor {
    pub(crate) fn mem(&self, fallback: &ClBuffer) -> ClMem {
        match self {
            Self::Cached(rc) => rc.mem,
            Self::Fallback => fallback.mem,
        }
    }
}
struct CachedClTile {
    w: Rc<ClBuffer>,
    s: Rc<ClBuffer>,
    tick: u64,
    pinned: bool,
}
impl CachedClTile {
    fn bytes(&self) -> usize {
        self.w.cap + self.s.cap
    }
}
struct CachedRawTile {
    buf: Rc<ClBuffer>,
    tick: u64,
    pinned: bool,
}
impl CachedRawTile {
    fn bytes(&self) -> usize {
        self.buf.cap
    }
}

struct CachedHostEntry {
    tile: CachedHostTile,
    tick: u64,
}

fn query_platform_string(api: &ClApi, plat: ClPlatformId, param: u32) -> Result<String, Error> {
    let mut len = 0usize;
    cl_check(unsafe { (api.get_platform_info)(plat, param, 0, ptr::null_mut(), &mut len) }, "clGetPlatformInfo(len)")?;
    if len == 0 {
        return Ok(String::new());
    }
    let mut buf = vec![0u8; len];
    cl_check(
        unsafe { (api.get_platform_info)(plat, param, len, buf.as_mut_ptr().cast(), ptr::null_mut()) },
        "clGetPlatformInfo",
    )?;
    while buf.last() == Some(&0) {
        buf.pop();
    }
    Ok(String::from_utf8_lossy(&buf).trim().to_string())
}

fn query_device_string(api: &ClApi, dev: ClDeviceId, param: u32) -> Result<String, Error> {
    let mut len = 0usize;
    cl_check(unsafe { (api.get_device_info)(dev, param, 0, ptr::null_mut(), &mut len) }, "clGetDeviceInfo(len)")?;
    if len == 0 {
        return Ok(String::new());
    }
    let mut buf = vec![0u8; len];
    cl_check(
        unsafe { (api.get_device_info)(dev, param, len, buf.as_mut_ptr().cast(), ptr::null_mut()) },
        "clGetDeviceInfo",
    )?;
    while buf.last() == Some(&0) {
        buf.pop();
    }
    Ok(String::from_utf8_lossy(&buf).trim().to_string())
}

fn query_device_u32(api: &ClApi, dev: ClDeviceId, param: u32) -> Result<u32, Error> {
    let mut v = 0u32;
    cl_check(
        unsafe {
            (api.get_device_info)(dev, param, std::mem::size_of::<u32>(), (&mut v as *mut u32).cast(), ptr::null_mut())
        },
        "clGetDeviceInfo(u32)",
    )?;
    Ok(v)
}

fn query_device_u64(api: &ClApi, dev: ClDeviceId, param: u32) -> Result<u64, Error> {
    let mut v = 0u64;
    cl_check(
        unsafe {
            (api.get_device_info)(dev, param, std::mem::size_of::<u64>(), (&mut v as *mut u64).cast(), ptr::null_mut())
        },
        "clGetDeviceInfo(u64)",
    )?;
    Ok(v)
}

const CL_DEVICE_SUB_GROUP_SIZES_INTEL: u32 = 0x4108;

fn query_min_sub_group_size(api: &ClApi, dev: ClDeviceId) -> usize {
    let mut n = 0usize;
    let st = unsafe { (api.get_device_info)(dev, CL_DEVICE_SUB_GROUP_SIZES_INTEL, 0, ptr::null_mut(), &mut n) };
    if st != CL_SUCCESS || n == 0 || n % std::mem::size_of::<usize>() != 0 {
        return 0;
    }
    let mut sizes = vec![0usize; n / std::mem::size_of::<usize>()];
    let st = unsafe {
        (api.get_device_info)(dev, CL_DEVICE_SUB_GROUP_SIZES_INTEL, n, sizes.as_mut_ptr().cast(), ptr::null_mut())
    };
    if st != CL_SUCCESS {
        return 0;
    }
    sizes.into_iter().filter(|&s| s > 0).min().unwrap_or(0)
}

/// Battlemage Xe2 / PVC natively run SIMD16 XMX DPAS (`min_sub_group_size >= 16`);
/// Alchemist Xe1 advertises `min_sub_group_size == 8` and uses DP4A fallback cleanly.
pub fn supports_dpas_sg16(has_dpas: bool, min_sub_group_size: usize) -> bool {
    has_dpas && min_sub_group_size >= 16
}

fn dpas_disabled_by_env() -> bool {
    std::env::var("RUPOKAR_OCL_DPAS").is_ok_and(|v| v == "0")
        || std::env::var("RUPOKAR_FORCE_DP4A").is_ok_and(|v| v == "1")
}

fn build_device_info(api: &ClApi, plat: ClPlatformId, dev: ClDeviceId) -> Result<OpenClInfo, Error> {
    let platform_name = query_platform_string(api, plat, CL_PLATFORM_NAME)?;
    let device_name = query_device_string(api, dev, CL_DEVICE_NAME)?;
    let vendor_id = query_device_u32(api, dev, CL_DEVICE_VENDOR_ID)?;
    let driver_version = query_device_string(api, dev, CL_DRIVER_VERSION)?;
    let compute_units = query_device_u32(api, dev, CL_DEVICE_MAX_COMPUTE_UNITS)?;
    let global_mem_bytes = query_device_u64(api, dev, CL_DEVICE_GLOBAL_MEM_SIZE)?;
    let max_alloc_bytes = query_device_u64(api, dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE)?;
    let local_mem_bytes = query_device_u64(api, dev, CL_DEVICE_LOCAL_MEM_SIZE)?;
    let extensions = query_device_string(api, dev, CL_DEVICE_EXTENSIONS)?;
    let has_dp4a = extensions.split_whitespace().any(|e| e == "cl_khr_integer_dot_product");
    let has_dpas = extensions.split_whitespace().any(|e| e == "cl_intel_subgroup_matrix_multiply_accumulate");
    let min_sub_group_size = query_min_sub_group_size(api, dev);
    let has_dpas_sg16 = supports_dpas_sg16(has_dpas, min_sub_group_size);
    Ok(OpenClInfo {
        platform_name,
        device_name,
        vendor_id,
        driver_version,
        compute_units,
        global_mem_bytes,
        max_alloc_bytes,
        local_mem_bytes,
        has_dp4a,
        has_dpas,
        min_sub_group_size,
        has_dpas_sg16,
    })
}

fn select_gpu_device(api: &ClApi, expected: Option<&str>) -> Result<(ClPlatformId, ClDeviceId, OpenClInfo), Error> {
    let mut num_plats = 0u32;
    let st = unsafe { (api.get_platform_ids)(0, ptr::null_mut(), &mut num_plats) };
    if st != CL_SUCCESS || num_plats == 0 {
        return Err(Error::Invalid("no OpenCL platforms found"));
    }
    let mut plats = vec![ptr::null_mut(); num_plats as usize];
    cl_check(unsafe { (api.get_platform_ids)(num_plats, plats.as_mut_ptr(), ptr::null_mut()) }, "clGetPlatformIDs")?;

    let filter = std::env::var("RUPOKAR_OCL_DEVICE").ok().map(|s| s.to_ascii_lowercase());
    let mut best: Option<(ClPlatformId, ClDeviceId, OpenClInfo)> = None;
    for plat in plats {
        let mut num_devs = 0u32;
        let st = unsafe { (api.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut num_devs) };
        if st != CL_SUCCESS || num_devs == 0 {
            continue;
        }
        let mut devs = vec![ptr::null_mut(); num_devs as usize];
        cl_check(
            unsafe { (api.get_device_ids)(plat, CL_DEVICE_TYPE_GPU, num_devs, devs.as_mut_ptr(), ptr::null_mut()) },
            "clGetDeviceIDs",
        )?;
        for dev in devs {
            let info = build_device_info(api, plat, dev)?;
            if let Some(name)=expected {
                if info.device_name.eq_ignore_ascii_case(name) {
                    if best.is_some(){return Err(Error::Invalid("ambiguous OpenCL device identity"));}
                    best=Some((plat,dev,info));
                }
                continue;
            }
            if let Some(ref f) = filter {
                if info.device_name.to_ascii_lowercase().contains(f) {
                    return Ok((plat, dev, info));
                }
                continue;
            }
            let replace = match &best {
                None => true,
                Some((_, _, cur)) => {
                    let cur_intel = cur.vendor_id == 0x8086;
                    let new_intel = info.vendor_id == 0x8086;
                    (new_intel && !cur_intel)
                        || (new_intel == cur_intel && info.global_mem_bytes > cur.global_mem_bytes)
                }
            };
            if replace {
                best = Some((plat, dev, info));
            }
        }
    }
    best.ok_or(Error::Invalid("matching OpenCL GPU device not found"))
}

/// Generate self-contained OpenCL C 3.0 kernel source for packed `(bits, group, tile_tokens)`.
/// `cols` must be a multiple of 256 (`packed_gpu::PackedPlan` invariant), guaranteeing `k += 16`
/// aligned 4-byte `uint` loads for low nibbles, 6-bit high pairs, and int8 activations.
pub fn opencl_source(bits: u32, group: u32, tile_tokens: u32) -> Result<String, Error> {
    if !matches!(bits, 4 | 6) || !matches!(group, 16 | 32) || !matches!(tile_tokens, 16 | 32) {
        return Err(Error::Invalid("unsupported OpenCL packed variant"));
    }
    let gshift = group.trailing_zeros();
    let entry = format!("rupokar_packed_dot_w{bits}g{group}_b{tile_tokens}");
    let mut s = format!(
        r#"// Rupokar Native OpenCL 3.0 DP4A packed ConvRot dot kernel (W{bits}G{group}, tile={tile_tokens})
#ifdef __opencl_c_integer_dot_product_input_4x8bit_packed
#define RUPOKAR_DP4A(a, b, acc) (dot_4x8packed_ss_int((a), (b)) + (acc))
#else
inline int rupokar_dp4a_sw(uint a, uint b, int acc) {{
    return acc
        + (int)(char)(a & 0xffu) * (int)(char)(b & 0xffu)
        + (int)(char)((a >> 8) & 0xffu) * (int)(char)((b >> 8) & 0xffu)
        + (int)(char)((a >> 16) & 0xffu) * (int)(char)((b >> 16) & 0xffu)
        + (int)(char)((a >> 24) & 0xffu) * (int)(char)((b >> 24) & 0xffu);
}}
#define RUPOKAR_DP4A(a, b, acc) rupokar_dp4a_sw((a), (b), (acc))
#endif

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void {entry}(
    __global const uint* restrict weights,
    __global const uchar* restrict scales,
    __global const uint* restrict activations,
    __global const uint* restrict table,
    __global int* restrict output,
    const uint rows,
    const uint cols,
    const uint tokens)
{{"#
    );
    if tile_tokens == 16 && bits == 4 {
        s.push_str(
            r#"    __local uint smem_words[512];
    const uint lid = (uint)get_local_id(0);
    for (uint idx = lid; idx < 512u; idx += 128u) {
        smem_words[idx] = table[((idx >> 2) << 4) | (idx & 3u)];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const __local uchar* smem_lut = (const __local uchar*)smem_words;
"#,
        );
    } else {
        s.push_str(
            r#"    __local uint smem_words[2048];
    const uint lid = (uint)get_local_id(0);
    for (uint idx = lid; idx < 2048u; idx += 128u) {
        smem_words[idx] = table[idx];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const __local uchar* smem_lut = (const __local uchar*)smem_words;
"#,
        );
    }
    writeln!(
        s,
        r#"
    const uint row = (uint)get_global_id(0);
    const uint tok_base = (uint)get_global_id(1) * {tile_tokens}u;
    const ulong cols_u32 = (ulong)(cols >> 2);"#
    )
    .unwrap();
    if tile_tokens == 16 {
        writeln!(s, "    __attribute__((aligned(16))) __local uint smem_act[128];").unwrap();
        writeln!(s, "    const int active = (row < rows && tok_base < tokens);").unwrap();
        writeln!(s, "    const uint rem = (tok_base < tokens) ? (tokens - tok_base) : 0u;").unwrap();
        writeln!(s, "    const uint store_n = (rem < 16u) ? rem : 16u;").unwrap();
        writeln!(
            s,
            "    const __global uint* restrict act_u32_base = (tok_base < tokens) ? (activations + ((ulong)tok_base * cols_u32)) : activations;"
        )
        .unwrap();
    } else {
        writeln!(s, "    if (row >= rows || tok_base >= tokens) {{ return; }}").unwrap();
        writeln!(s, "    const uint rem = tokens - tok_base;").unwrap();
        writeln!(s, "    const __global uint* restrict act_u32_base = activations + ((ulong)tok_base * cols_u32);")
            .unwrap();
    }
    writeln!(s, "    const ulong w_stride_bytes = ((ulong)cols * {bits}u) >> 3;").unwrap();
    writeln!(s, "    const ulong row_w_word = ((ulong)row * w_stride_bytes) >> 2;").unwrap();
    writeln!(s, "    const ulong row_s_byte = (ulong)row * ((ulong)cols >> {gshift}u);").unwrap();
    if bits == 6 {
        writeln!(s, "    const ulong row_hi_word = row_w_word + ((ulong)cols >> 3);").unwrap();
    }
    writeln!(s, "    int acc[{tile_tokens}];").unwrap();
    writeln!(s, "    for (uint t = 0u; t < {tile_tokens}u; ++t) {{ acc[t] = 0; }}").unwrap();

    if tile_tokens == 16 {
        let emit_half_step = |s: &mut String, fast: bool| {
            s.push_str("    for (uint k = 0u; k < cols; k += 32u) {\n");
            s.push_str("        const uint a_tok = lid >> 3;\n");
            s.push_str("        const uint a_w = lid & 7u;\n");
            s.push_str("        smem_act[lid] = (a_tok < store_n) ? act_u32_base[(ulong)a_tok * cols_u32 + ((ulong)k >> 2) + a_w] : 0u;\n");
            s.push_str("        barrier(CLK_LOCAL_MEM_FENCE);\n");
            s.push_str("        if (active) {\n");
            s.push_str("            for (uint h = 0u; h < 2u; ++h) {\n");
            s.push_str("                const uint kc = k + (h << 4);\n");
            if !fast {
                s.push_str("                const uint s_off = h << 2;\n");
            }
            writeln!(s, "                const uint sc = (uint)scales[row_s_byte + ((ulong)kc >> {gshift}u)] & 127u;")
                .unwrap();
            s.push_str("                if (sc != 0u) {\n");
            let lut_shift = if bits == 4 { 4 } else { 6 };
            writeln!(s, "                    const uint tb = sc << {lut_shift};").unwrap();
            s.push_str("                    const ulong lidx = row_w_word + ((ulong)kc >> 3);\n");
            s.push_str("                    const uint2 lw = vload2(0, weights + lidx);\n");
            s.push_str("                    const uint lo0 = lw.x;\n");
            s.push_str("                    const uint lo1 = lw.y;\n");
            if bits == 6 {
                s.push_str("                    const uint hi = weights[row_hi_word + ((ulong)kc >> 4)];\n");
            }
            for p in 0..4u32 {
                let lword = if p < 2 { "lo0" } else { "lo1" };
                let lbase = (p & 1) * 16;
                writeln!(s, "                    uint c{p}_0 = ({lword} >> {lbase}u) & 15u;").unwrap();
                writeln!(s, "                    uint c{p}_1 = ({lword} >> {}u) & 15u;", lbase + 4).unwrap();
                writeln!(s, "                    uint c{p}_2 = ({lword} >> {}u) & 15u;", lbase + 8).unwrap();
                writeln!(s, "                    uint c{p}_3 = ({lword} >> {}u) & 15u;", lbase + 12).unwrap();
                if bits == 6 {
                    writeln!(s, "                    uint hb{p} = (hi >> {}u) & 255u;", p * 8).unwrap();
                    writeln!(s, "                    c{p}_0 |= (hb{p} & 3u) << 4;").unwrap();
                    writeln!(s, "                    c{p}_1 |= ((hb{p} >> 2) & 3u) << 4;").unwrap();
                    writeln!(s, "                    c{p}_2 |= ((hb{p} >> 4) & 3u) << 4;").unwrap();
                    writeln!(s, "                    c{p}_3 |= ((hb{p} >> 6) & 3u) << 4;").unwrap();
                }
                writeln!(
                    s,
                    "                    const uint wp{p} = (uint)smem_lut[tb | c{p}_0] | ((uint)smem_lut[tb | c{p}_1] << 8) | ((uint)smem_lut[tb | c{p}_2] << 16) | ((uint)smem_lut[tb | c{p}_3] << 24);"
                )
                .unwrap();
            }
            if fast {
                s.push_str("                    const __local uint4* smem_act4 = (const __local uint4*)smem_act;\n");
                for t in 0..16u32 {
                    writeln!(
                        s,
                        "                    {{ const uint4 av = smem_act4[({t}u << 1) | h]; acc[{t}] = RUPOKAR_DP4A(wp0, av.x, acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp1, av.y, acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp2, av.z, acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp3, av.w, acc[{t}]); }}"
                    )
                    .unwrap();
                }
            } else {
                s.push_str("                    for (uint t = 0u; t < store_n; ++t) {\n");
                s.push_str("                        const uint ab = (t << 3) + s_off;\n");
                s.push_str("                        acc[t] = RUPOKAR_DP4A(wp0, smem_act[ab], acc[t]);\n");
                s.push_str("                        acc[t] = RUPOKAR_DP4A(wp1, smem_act[ab + 1u], acc[t]);\n");
                s.push_str("                        acc[t] = RUPOKAR_DP4A(wp2, smem_act[ab + 2u], acc[t]);\n");
                s.push_str("                        acc[t] = RUPOKAR_DP4A(wp3, smem_act[ab + 3u], acc[t]);\n");
                s.push_str("                    }\n");
            }
            s.push_str("                }\n");
            s.push_str("            }\n");
            s.push_str("        }\n");
            s.push_str("        barrier(CLK_LOCAL_MEM_FENCE);\n");
            s.push_str("    }\n");
        };
        s.push_str("    if (rem >= 16u) {\n");
        emit_half_step(&mut s, true);
        s.push_str("    } else {\n");
        emit_half_step(&mut s, false);
        s.push_str("    }\n");
        s.push_str("    if (active) {\n");
        s.push_str("        for (uint t = 0u; t < store_n; ++t) {\n");
        s.push_str("            output[((ulong)(tok_base + t)) * (ulong)rows + (ulong)row] = acc[t];\n");
        s.push_str("        }\n");
        s.push_str("    }\n}\n");
    } else {
        // Shared decoding helper macro inside kernel body
        let emit_loop = |s: &mut String, fast: bool| {
            s.push_str("    for (uint k = 0u; k < cols; k += 16u) {\n");
            writeln!(s, "        const uint sc = (uint)scales[row_s_byte + ((ulong)k >> {gshift}u)] & 127u;").unwrap();
            s.push_str("        if (sc == 0u) continue;\n");
            s.push_str("        const uint tb = sc << 6;\n");
            s.push_str("        const ulong lidx = row_w_word + ((ulong)k >> 3);\n");
            s.push_str("        const uint lo0 = weights[lidx];\n");
            s.push_str("        const uint lo1 = weights[lidx + 1ul];\n");
            if bits == 6 {
                s.push_str("        const uint hi = weights[row_hi_word + ((ulong)k >> 4)];\n");
            }
            for p in 0..4u32 {
                let lword = if p < 2 { "lo0" } else { "lo1" };
                let lbase = (p & 1) * 16;
                writeln!(s, "        uint c{p}_0 = ({lword} >> {lbase}u) & 15u;").unwrap();
                writeln!(s, "        uint c{p}_1 = ({lword} >> {}u) & 15u;", lbase + 4).unwrap();
                writeln!(s, "        uint c{p}_2 = ({lword} >> {}u) & 15u;", lbase + 8).unwrap();
                writeln!(s, "        uint c{p}_3 = ({lword} >> {}u) & 15u;", lbase + 12).unwrap();
                if bits == 6 {
                    writeln!(s, "        uint hb{p} = (hi >> {}u) & 255u;", p * 8).unwrap();
                    writeln!(s, "        c{p}_0 |= (hb{p} & 3u) << 4;").unwrap();
                    writeln!(s, "        c{p}_1 |= ((hb{p} >> 2) & 3u) << 4;").unwrap();
                    writeln!(s, "        c{p}_2 |= ((hb{p} >> 4) & 3u) << 4;").unwrap();
                    writeln!(s, "        c{p}_3 |= ((hb{p} >> 6) & 3u) << 4;").unwrap();
                }
                writeln!(
                    s,
                    "        const uint wp{p} = (uint)smem_lut[tb | c{p}_0] | ((uint)smem_lut[tb | c{p}_1] << 8) | ((uint)smem_lut[tb | c{p}_2] << 16) | ((uint)smem_lut[tb | c{p}_3] << 24);"
                )
                .unwrap();
            }
            s.push_str("        const ulong ak = (ulong)k >> 2;\n");
            if fast {
                for t in 0..tile_tokens {
                    writeln!(
                        s,
                        "        {{ const __global uint* restrict at = act_u32_base + (ulong){t}u * cols_u32 + ak; acc[{t}] = RUPOKAR_DP4A(wp0, at[0], acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp1, at[1], acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp2, at[2], acc[{t}]); acc[{t}] = RUPOKAR_DP4A(wp3, at[3], acc[{t}]); }}"
                    )
                    .unwrap();
                }
            } else {
                s.push_str("        for (uint t = 0u; t < rem; ++t) {\n");
                s.push_str("            const __global uint* restrict at = act_u32_base + (ulong)t * cols_u32 + ak;\n");
                s.push_str("            acc[t] = RUPOKAR_DP4A(wp0, at[0], acc[t]);\n");
                s.push_str("            acc[t] = RUPOKAR_DP4A(wp1, at[1], acc[t]);\n");
                s.push_str("            acc[t] = RUPOKAR_DP4A(wp2, at[2], acc[t]);\n");
                s.push_str("            acc[t] = RUPOKAR_DP4A(wp3, at[3], acc[t]);\n");
                s.push_str("        }\n");
            }
            s.push_str("    }\n");
        };

        writeln!(s, "    if (rem >= {tile_tokens}u) {{").unwrap();
        emit_loop(&mut s, true);
        s.push_str("    } else {\n");
        emit_loop(&mut s, false);
        s.push_str("    }\n");
        writeln!(s, "    const uint store_n = (rem < {tile_tokens}u) ? rem : {tile_tokens}u;").unwrap();
        s.push_str("    for (uint t = 0u; t < store_n; ++t) {\n");
        s.push_str("        output[((ulong)(tok_base + t)) * (ulong)rows + (ulong)row] = acc[t];\n");
        s.push_str("    }\n}\n");
    }
    Ok(s)
}

/// XMX (DPAS) variant of the packed dot: one work-group = 128 weight rows x 64 tokens, one sub-group = 16 rows.
/// Each lane decodes its row's int8 weights through the same scale LUT as the DP4A kernels and feeds them as the
/// B operand of `intel_sub_group_i8_i8_matrix_mad_k32`; the output is the same int32 sum, so it is bit-identical.
/// A 64-token tile decodes each weight once per 64 tokens instead of once per 16. Requires `rows % 16 == 0`.
pub fn opencl_source_dpas64(bits: u32, group: u32) -> Result<String, Error> {
    if !matches!(bits, 4 | 6) || !matches!(group, 16 | 32) {
        return Err(Error::Invalid("unsupported OpenCL DPAS packed variant"));
    }
    let gshift = group.trailing_zeros();
    let lut_shift = if bits == 4 { 4 } else { 6 };
    let mut s = format!(
        "// Rupokar Native OpenCL XMX packed ConvRot dot kernel (W{bits}G{group}, tile=64)\n\
         __kernel __attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))\n\
         void rupokar_packed_dot_w{bits}g{group}_dpas64(\n\
         __global const uint* restrict weights, __global const uchar* restrict scales,\n\
         __global const uint* restrict activations, __global const uint* restrict table,\n\
         __global int* restrict output, const uint rows, const uint cols, const uint tokens)\n{{\n"
    );
    if bits == 4 {
        s.push_str("    __local uint smem_words[512];\n    const uint lid = (uint)get_local_id(0);\n");
        s.push_str("    for (uint idx = lid; idx < 512u; idx += 128u) { smem_words[idx] = table[((idx >> 2) << 4) | (idx & 3u)]; }\n");
    } else {
        s.push_str("    __local uint smem_words[2048];\n    const uint lid = (uint)get_local_id(0);\n");
        s.push_str("    for (uint idx = lid; idx < 2048u; idx += 128u) { smem_words[idx] = table[idx]; }\n");
    }
    s.push_str("    barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("    const __local uchar* smem_lut = (const __local uchar*)smem_words;\n");
    s.push_str("    __attribute__((aligned(16))) __local uint smem_act[512];\n");
    s.push_str("    const __local ushort* smem_a16 = (const __local ushort*)smem_act;\n");
    s.push_str("    const uint sgl = get_sub_group_local_id();\n");
    s.push_str("    const uint row = (uint)get_global_id(0);\n");
    s.push_str("    const uint tok_base = (uint)get_global_id(1) * 64u;\n");
    s.push_str("    const ulong cols_u32 = (ulong)(cols >> 2);\n");
    s.push_str("    const int active = (row < rows && tok_base < tokens);\n");
    s.push_str("    const uint rem = (tok_base < tokens) ? (tokens - tok_base) : 0u;\n");
    s.push_str("    const uint store_n = (rem < 64u) ? rem : 64u;\n");
    s.push_str("    const __global uint* restrict act_u32_base = (tok_base < tokens) ? (activations + ((ulong)tok_base * cols_u32)) : activations;\n");
    writeln!(s, "    const ulong w_stride_bytes = ((ulong)cols * {bits}u) >> 3;").unwrap();
    s.push_str("    const ulong row_w_word = ((ulong)row * w_stride_bytes) >> 2;\n");
    writeln!(s, "    const ulong row_s_byte = (ulong)row * ((ulong)cols >> {gshift}u);").unwrap();
    if bits == 6 {
        s.push_str("    const ulong row_hi_word = row_w_word + ((ulong)cols >> 3);\n");
    }
    for g in 0..8u32 {
        writeln!(s, "    int8 acc{g} = (int8)(0);").unwrap();
    }
    s.push_str("    for (uint k = 0u; k < cols; k += 32u) {\n");
    s.push_str("        for (uint idx = lid; idx < 512u; idx += 128u) {\n");
    s.push_str("            const uint a_tok = idx >> 3;\n");
    s.push_str("            smem_act[idx] = (a_tok < store_n) ? act_u32_base[(ulong)a_tok * cols_u32 + ((ulong)k >> 2) + (idx & 7u)] : 0u;\n");
    s.push_str("        }\n");
    s.push_str("        barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("        if (active) {\n");
    s.push_str("            uint wv0 = 0u, wv1 = 0u, wv2 = 0u, wv3 = 0u, wv4 = 0u, wv5 = 0u, wv6 = 0u, wv7 = 0u;\n");
    for h in 0..2u32 {
        writeln!(s, "            {{ const uint kc = k + {}u;", h * 16).unwrap();
        writeln!(s, "              const uint sc = (uint)scales[row_s_byte + ((ulong)kc >> {gshift}u)] & 127u;")
            .unwrap();
        s.push_str("              if (sc != 0u) {\n");
        writeln!(s, "                const uint tb = sc << {lut_shift};").unwrap();
        s.push_str("                const uint2 lw = vload2(0, weights + row_w_word + ((ulong)kc >> 3));\n");
        if bits == 6 {
            s.push_str("                const uint hi = weights[row_hi_word + ((ulong)kc >> 4)];\n");
        }
        for p in 0..4u32 {
            let lword = if p < 2 { "lw.x" } else { "lw.y" };
            let lbase = (p & 1) * 16;
            for j in 0..4u32 {
                writeln!(s, "                uint c{p}_{j} = ({lword} >> {}u) & 15u;", lbase + 4 * j).unwrap();
                if bits == 6 {
                    writeln!(s, "                c{p}_{j} |= ((hi >> {}u) & 3u) << 4;", p * 8 + 2 * j).unwrap();
                }
            }
            writeln!(
                s,
                "                wv{} = (uint)smem_lut[tb | c{p}_0] | ((uint)smem_lut[tb | c{p}_1] << 8) | ((uint)smem_lut[tb | c{p}_2] << 16) | ((uint)smem_lut[tb | c{p}_3] << 24);",
                h * 4 + p
            )
            .unwrap();
        }
        s.push_str("              }\n            }\n");
    }
    s.push_str("            const int8 bm = (int8)(as_int(wv0), as_int(wv1), as_int(wv2), as_int(wv3), as_int(wv4), as_int(wv5), as_int(wv6), as_int(wv7));\n");
    for g in 0..8u32 {
        write!(s, "            acc{g} = intel_sub_group_i8_i8_matrix_mad_k32((short8)(").unwrap();
        for m in 0..8u32 {
            let sep = if m == 7 { "" } else { ", " };
            write!(s, "as_short(smem_a16[{}u + sgl]){sep}", (g * 8 + m) * 16).unwrap();
        }
        writeln!(s, "), bm, acc{g});").unwrap();
    }
    s.push_str("        }\n");
    s.push_str("        barrier(CLK_LOCAL_MEM_FENCE);\n");
    s.push_str("    }\n");
    s.push_str("    if (active) {\n");
    s.push_str("        __global int* out_row = output + (ulong)tok_base * (ulong)rows + (ulong)row;\n");
    for g in 0..8u32 {
        for m in 0..8u32 {
            let t = g * 8 + m;
            writeln!(s, "        if ({t}u < store_n) {{ out_row[(ulong){t}u * (ulong)rows] = acc{g}.s{m}; }}").unwrap();
        }
    }
    s.push_str("    }\n}\n");
    Ok(s)
}

fn build_program(rt: &Rc<ClRuntime>, dev: ClDeviceId, src: &str, label: &str) -> Result<Rc<ClProgramWrap>, Error> {
    let c_src = CString::new(src).map_err(|_| Error::Invalid("invalid OpenCL source"))?;
    let src_ptr = c_src.as_ptr();
    let src_len = c_src.as_bytes().len();
    let mut st = CL_SUCCESS;
    let raw_prog = unsafe { (rt.api.create_program_with_source)(rt.ctx, 1, &src_ptr, &src_len, &mut st) };
    cl_check(st, "clCreateProgramWithSource")?;
    let prog = Rc::new(ClProgramWrap { api: Rc::clone(&rt.api), raw: raw_prog });
    let fp_cfg = query_device_u64(&rt.api, dev, CL_DEVICE_SINGLE_FP_CONFIG).unwrap_or(0);
    let opts = if (fp_cfg & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0 {
        c"-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"
    } else {
        c"-cl-std=CL3.0"
    };
    let build_st = unsafe { (rt.api.build_program)(prog.raw, 1, &dev, opts.as_ptr(), None, ptr::null_mut()) };
    if build_st != CL_SUCCESS {
        let mut log_len = 0usize;
        let _ = unsafe {
            (rt.api.get_program_build_info)(prog.raw, dev, CL_PROGRAM_BUILD_LOG, 0, ptr::null_mut(), &mut log_len)
        };
        if log_len > 0 {
            let mut log = vec![0u8; log_len];
            let _ = unsafe {
                (rt.api.get_program_build_info)(
                    prog.raw,
                    dev,
                    CL_PROGRAM_BUILD_LOG,
                    log_len,
                    log.as_mut_ptr().cast(),
                    ptr::null_mut(),
                )
            };
            eprintln!("OpenCL build log ({label}):\n{}", String::from_utf8_lossy(&log));
        }
        return Err(Error::Invalid("OpenCL kernel build failure"));
    }
    Ok(prog)
}

fn create_kernel(rt: &Rc<ClRuntime>, prog: &Rc<ClProgramWrap>, entry: &str) -> Result<ClKernelWrap, Error> {
    let c_entry = CString::new(entry).map_err(|_| Error::Invalid("invalid kernel name"))?;
    let mut kst = CL_SUCCESS;
    let raw_kern = unsafe { (rt.api.create_kernel)(prog.raw, c_entry.as_ptr(), &mut kst) };
    cl_check(kst, &format!("clCreateKernel({entry})"))?;
    Ok(ClKernelWrap { api: Rc::clone(&rt.api), raw: raw_kern, _prog: Rc::clone(prog) })
}

fn compile_kernel(
    rt: &Rc<ClRuntime>,
    dev: ClDeviceId,
    bits: u32,
    group: u32,
    tile_tokens: u32,
) -> Result<ClKernelWrap, Error> {
    let src = opencl_source(bits, group, tile_tokens)?;
    let entry = format!("rupokar_packed_dot_w{bits}g{group}_b{tile_tokens}");
    let prog = build_program(rt, dev, &src, &entry)?;
    create_kernel(rt, &prog, &entry)
}

/// XMX SIMD16 kernels are optional: enabled only on Xe2/PVC (`has_dpas_sg16`), disabled via `RUPOKAR_OCL_DPAS=0` or `RUPOKAR_FORCE_DP4A=1`.
fn compile_dpas64(rt: &Rc<ClRuntime>, dev: ClDeviceId, info: &OpenClInfo) -> Vec<ClKernelWrap> {
    if dpas_disabled_by_env() || !info.has_dpas_sg16 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    for bits in [4u32, 6] {
        for group in [16u32, 32] {
            let entry = format!("rupokar_packed_dot_w{bits}g{group}_dpas64");
            let built = opencl_source_dpas64(bits, group)
                .and_then(|src| build_program(rt, dev, &src, &entry))
                .and_then(|prog| create_kernel(rt, &prog, &entry));
            match built {
                Ok(k) => out.push(k),
                Err(_) => return Vec::new(),
            }
        }
    }
    out
}

/// Xe2 XMX DPAS64 kernel for `h3_svdquant_w4a4_v1` W4A8 group-256 (signed 4-bit nibbles, F16 w_scale, F32 act_scale).
/// Uses branchless 4-nibble sign extension and accumulates per-256-group int32 dots directly into FP32 output.
pub fn opencl_source_svdquant_dpas64() -> String {
    let mut s = String::from(
        "// Rupokar Native OpenCL XMX SVDQuant W4A8 Group-256 kernel (tile=64)\n\
         inline float rupokar_f16_to_f32_svd(ushort bits) {\n\
             uint sign = ((uint)(bits & 0x8000u)) << 16;\n\
             uint exp = (uint)((bits >> 10) & 0x1fu);\n\
             uint mant = (uint)(bits & 0x03ffu);\n\
             if (exp == 0u) { if (mant == 0u) return as_float(sign); float v = (float)mant * 5.960464477539063e-8f; return (sign != 0u) ? -v : v; }\n\
             if (exp == 31u) return as_float(sign | 0x7f800000u | (mant << 13));\n\
             return as_float(sign | ((exp + 112u) << 23) | (mant << 13));\n\
         }\n\
         inline uint rupokar_unpack_i4x4_svd(uint u16) {\n\
             uint b = (u16 & 0xfu) | ((u16 & 0xf0u) << 4) | ((u16 & 0xf00u) << 8) | ((u16 & 0xf000u) << 12);\n\
             return b | ((b & 0x08080808u) * 0x1Eu);\n\
         }\n\
         __kernel __attribute__((reqd_work_group_size(128, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))\n\
         void rupokar_svdquant_w4a8_dpas64(\n\
             __global const uint* restrict q_weight, __global const ushort* restrict w_scale,\n\
             __global const uint* restrict act, __global const float* restrict act_scale,\n\
             __global float* restrict dst, const uint dst_off,\n\
             const uint tile_rows, const uint cols, const uint tokens,\n\
             const uint total_rows, const uint base_row)\n{\n\
             __attribute__((aligned(16))) __local uint smem_act[512];\n\
             __local float smem_sx[64];\n\
             const __local ushort* smem_a16 = (const __local ushort*)smem_act;\n\
             const uint lid = (uint)get_local_id(0);\n\
             const uint sgl = get_sub_group_local_id();\n\
             const uint row = (uint)get_global_id(0);\n\
             const uint tok_base = (uint)get_global_id(1) * 64u;\n\
             const uint groups = cols >> 8;\n\
             const ulong cols_u32 = (ulong)(cols >> 2);\n\
             const int active = (row < tile_rows && tok_base < tokens);\n\
             const uint rem = (tok_base < tokens) ? (tokens - tok_base) : 0u;\n\
             const uint store_n = (rem < 64u) ? rem : 64u;\n\
             const __global uint* restrict act_u32_base = (tok_base < tokens) ? (act + ((ulong)tok_base * cols_u32)) : act;\n\
             const ulong row_w_u32 = (ulong)row * (ulong)(cols >> 3);\n"
    );
    for q in 0..8u32 {
        writeln!(s, "    float8 facc{q} = (float8)(0.0f);").unwrap();
    }
    s.push_str("    for (uint g = 0u; g < groups; ++g) {\n");
    for q in 0..8u32 {
        writeln!(s, "        int8 gacc{q} = (int8)(0);").unwrap();
    }
    s.push_str(
        "        for (uint sub = 0u; sub < 8u; ++sub) {\n\
             const uint kw = (g << 6) + (sub << 3);\n\
             for (uint idx = lid; idx < 512u; idx += 128u) {\n\
                 const uint a_tok = idx >> 3;\n\
                 smem_act[idx] = (a_tok < store_n) ? act_u32_base[(ulong)a_tok * cols_u32 + kw + (idx & 7u)] : 0u;\n\
             }\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
             if (active) {\n\
                 const uint4 wq = vload4(0, q_weight + row_w_u32 + (g << 5) + (sub << 2));\n\
                 const uint wv0 = rupokar_unpack_i4x4_svd(wq.x & 0xffffu);\n\
                 const uint wv1 = rupokar_unpack_i4x4_svd(wq.x >> 16);\n\
                 const uint wv2 = rupokar_unpack_i4x4_svd(wq.y & 0xffffu);\n\
                 const uint wv3 = rupokar_unpack_i4x4_svd(wq.y >> 16);\n\
                 const uint wv4 = rupokar_unpack_i4x4_svd(wq.z & 0xffffu);\n\
                 const uint wv5 = rupokar_unpack_i4x4_svd(wq.z >> 16);\n\
                 const uint wv6 = rupokar_unpack_i4x4_svd(wq.w & 0xffffu);\n\
                 const uint wv7 = rupokar_unpack_i4x4_svd(wq.w >> 16);\n\
                 const int8 bm = (int8)(as_int(wv0), as_int(wv1), as_int(wv2), as_int(wv3), as_int(wv4), as_int(wv5), as_int(wv6), as_int(wv7));\n"
    );
    for q in 0..8u32 {
        write!(s, "                 gacc{q} = intel_sub_group_i8_i8_matrix_mad_k32((short8)(").unwrap();
        for m in 0..8u32 {
            let sep = if m == 7 { "" } else { ", " };
            write!(s, "as_short(smem_a16[{}u + sgl]){sep}", (q * 8 + m) * 16).unwrap();
        }
        writeln!(s, "), bm, gacc{q});").unwrap();
    }
    s.push_str(
        "             }\n\
             barrier(CLK_LOCAL_MEM_FENCE);\n\
         }\n\
         if (lid < 64u) {\n\
             smem_sx[lid] = (lid < store_n) ? act_scale[(ulong)(tok_base + lid) * groups + g] : 0.0f;\n\
         }\n\
         barrier(CLK_LOCAL_MEM_FENCE);\n\
         if (active) {\n\
             const float ws = rupokar_f16_to_f32_svd(w_scale[(ulong)row * groups + g]);\n"
    );
    for q in 0..8u32 {
        writeln!(s, "             facc{q} = fma(convert_float8(gacc{q}), (float8)(ws) * vload8({q}u, smem_sx), facc{q});").unwrap();
    }
    s.push_str("        }\n        barrier(CLK_LOCAL_MEM_FENCE);\n    }\n    if (active) {\n        const uint gr = base_row + row;\n        __global float* out_row = dst + (ulong)dst_off + (ulong)tok_base * (ulong)total_rows + (ulong)gr;\n");
    for q in 0..8u32 {
        for m in 0..8u32 {
            let t = q * 8 + m;
            writeln!(s, "        if ({t}u < store_n) {{ out_row[(ulong){t}u * (ulong)total_rows] = facc{q}.s{m}; }}").unwrap();
        }
    }
    s.push_str("    }\n}\n");
    s
}

fn compile_svdquant_dpas64(rt: &Rc<ClRuntime>, dev: ClDeviceId, info: &OpenClInfo) -> Option<ClKernelWrap> {
    if dpas_disabled_by_env() || !info.has_dpas_sg16 {
        return None;
    }
    let src = opencl_source_svdquant_dpas64();
    build_program(rt, dev, &src, "rupokar_svdquant_w4a8_dpas64")
        .and_then(|prog| create_kernel(rt, &prog, "rupokar_svdquant_w4a8_dpas64"))
        .ok()
}

struct OpsKernels {
    rmsnorm_modulate: ClKernelWrap,
    convrot_quant: ClKernelWrap,
    scale_dots: ClKernelWrap,
    qk_norm_rope: ClKernelWrap,
    mh_attention_flash: ClKernelWrap,
    mh_attention_f64: ClKernelWrap,
    swiglu: ClKernelWrap,
    gated_add: ClKernelWrap,
    dense_gemm: ClKernelWrap,
    w8_gemm: ClKernelWrap,
    video_qkv_reorder: ClKernelWrap,
    layernorm: ClKernelWrap,
    mh_attention_indexed_64: ClKernelWrap,
    svdquant_prep: ClKernelWrap,
    svdquant_w4a8_dp4a: ClKernelWrap,
    bf16_gemm_add: ClKernelWrap,
    bf16_gemm_lowrank: ClKernelWrap,
    k_block_mean: ClKernelWrap,
    mh_attention_sparse: ClKernelWrap,
    groupnorm32_partials: ClKernelWrap,
    groupnorm32_stats: ClKernelWrap,
    groupnorm32_silu: ClKernelWrap,
    im2col_3d: ClKernelWrap,
    bias_add_res: ClKernelWrap,
    temporal_dwconv: ClKernelWrap,
    bilinear_resize_3d: ClKernelWrap,
}

impl OpsKernels {
    fn compile(rt: &Rc<ClRuntime>, dev: ClDeviceId) -> Result<Self, Error> {
        let prog = build_program(rt, dev, opencl_ops::source(), "rupokar_opencl_ops")?;
        Ok(Self {
            rmsnorm_modulate: create_kernel(rt, &prog, "rupokar_rmsnorm_modulate")?,
            convrot_quant: create_kernel(rt, &prog, "rupokar_convrot_quant")?,
            scale_dots: create_kernel(rt, &prog, "rupokar_scale_dots")?,
            qk_norm_rope: create_kernel(rt, &prog, "rupokar_qk_norm_rope")?,
            mh_attention_flash: create_kernel(rt, &prog, "rupokar_mh_attention_flash")?,
            mh_attention_f64: create_kernel(rt, &prog, "rupokar_mh_attention_f64")?,
            swiglu: create_kernel(rt, &prog, "rupokar_swiglu")?,
            gated_add: create_kernel(rt, &prog, "rupokar_gated_add")?,
            dense_gemm: create_kernel(rt, &prog, "rupokar_dense_gemm")?,
            w8_gemm: create_kernel(rt, &prog, "rupokar_w8_gemm")?,
            video_qkv_reorder: create_kernel(rt, &prog, "rupokar_video_qkv_reorder")?,
            layernorm: create_kernel(rt, &prog, "rupokar_layernorm")?,
            mh_attention_indexed_64: create_kernel(rt, &prog, "rupokar_mh_attention_indexed_64")?,
            svdquant_prep: create_kernel(rt, &prog, "rupokar_svdquant_prep")?,
            svdquant_w4a8_dp4a: create_kernel(rt, &prog, "rupokar_svdquant_w4a8_dp4a")?,
            bf16_gemm_add: create_kernel(rt, &prog, "rupokar_bf16_gemm_add")?,
            bf16_gemm_lowrank: create_kernel(rt, &prog, "rupokar_bf16_gemm_lowrank")?,
            k_block_mean: create_kernel(rt, &prog, "rupokar_k_block_mean")?,
            mh_attention_sparse: create_kernel(rt, &prog, "rupokar_mh_attention_sparse")?,
            groupnorm32_partials: create_kernel(rt, &prog, "rupokar_groupnorm32_partials")?,
            groupnorm32_stats: create_kernel(rt, &prog, "rupokar_groupnorm32_stats")?,
            groupnorm32_silu: create_kernel(rt, &prog, "rupokar_groupnorm32_silu")?,
            im2col_3d: create_kernel(rt, &prog, "rupokar_im2col_3d")?,
            bias_add_res: create_kernel(rt, &prog, "rupokar_bias_add_res")?,
            temporal_dwconv: create_kernel(rt, &prog, "rupokar_temporal_dwconv")?,
            bilinear_resize_3d: create_kernel(rt, &prog, "rupokar_bilinear_resize_3d")?,
        })
    }
}

enum ClArg {
    Mem(ClMem),
    U32(u32),
    F32(f32),
}

const MAX_CAPTURE_SAMPLES_PER_STEP: usize = 8;

/// Opt-in linear input activation capture (`ojon.linear_activation_trace.v1`)
/// for FITQ activation calibration. Adds zero work when detached (`None`).
pub struct ActivationCapture {
    pub source_sha256: String,
    pub provenance: String,
    pub cur_group: String,
    watched_prefixes: [&'static str; 5],
    all_blocks: bool,
    max_samples_per_step: usize,
    layers: BTreeMap<String, Vec<(String, Vec<f32>)>>,
}

impl ActivationCapture {
    pub fn new(source_sha256: String, provenance: String) -> Self {
        let all_blocks = std::env::var("RUPOKAR_CAPTURE_ALL_BLOCKS").ok().as_deref() == Some("1");
        let max_samples_per_step = std::env::var("RUPOKAR_CAPTURE_SAMPLES_PER_STEP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(MAX_CAPTURE_SAMPLES_PER_STEP, |n| n.clamp(1, 32));
        Self {
            source_sha256,
            provenance,
            cur_group: "step0".into(),
            watched_prefixes: ["blocks.0", "blocks.12", "blocks.24", "blocks.36", "blocks.49"],
            all_blocks,
            max_samples_per_step,
            layers: BTreeMap::new(),
        }
    }
    pub fn wants_prefix(&self, prefix: &str) -> bool {
        if self.all_blocks {
            prefix.starts_with("blocks.")
        } else {
            self.watched_prefixes.contains(&prefix)
        }
    }
    pub fn sample_count(&self) -> usize {
        self.layers.values().map(Vec::len).sum()
    }
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }
    pub fn to_json_value(&self) -> serde_json::Value {
        let mut layers_obj = serde_json::Map::new();
        for (layer, items) in &self.layers {
            let samples: Vec<serde_json::Value> = items
                .iter()
                .map(|(grp, vals)| serde_json::json!({ "group": grp, "input": vals }))
                .collect();
            layers_obj.insert(layer.clone(), serde_json::json!({ "samples": samples }));
        }
        serde_json::json!({
            "schema": "ojon.linear_activation_trace.v1",
            "source_sha256": self.source_sha256,
            "provenance": self.provenance,
            "layers": layers_obj,
        })
    }
}

pub struct OpenCl {
    info: OpenClInfo,
    kernels16: Vec<ClKernelWrap>,
    kernels32: Vec<ClKernelWrap>,
    kernels_dpas64: Vec<ClKernelWrap>,
    kernel_svdquant_dpas64: Option<ClKernelWrap>,
    ops: OpsKernels,
    preferred_tile: Option<u32>,
    pub fast_attention: bool,
    /// Opt-in Spark-H3/SpargeAttn centroid block-sparse threshold `tau` (`None` = dense FA2).
    pub sparse_attn_tau: Option<f32>,
    w: ClBuffer,
    s: ClBuffer,
    a: ClBuffer,
    lut: ClBuffer,
    y: ClBuffer,
    dummy: ClBuffer,
    vram_cache: HashMap<PackedTileKey, CachedClTile>,
    host_cache: HashMap<PackedTileKey, CachedHostEntry>,
    raw_vram_cache: HashMap<RawTensorKey, CachedRawTile>,
    lut_vram_cache: HashMap<[u8; 32], Rc<ClBuffer>>,
    last_lut: Option<Box<[[i8; 64]; 256]>>,
    pub(crate) budget: usize,
    vram_cache_budget: usize,
    vram_cache_used: usize,
    vram_pinned_used: usize,
    pin_prefix: bool,
    host_cache_budget: usize,
    host_cache_used: usize,
    arena_bytes: usize,
    lru_tick: u64,
    owner: ThreadId,
    pub launches: usize,
    pub uploaded_weight_bytes: u64,
    pub peak_device_bytes: usize,
    pub vram_cache_hits: usize,
    pub host_cache_hits: usize,
    pub cache_misses: usize,
    pub activation_capture: Option<ActivationCapture>,
    /// Host copies of weights whose non-blocking upload may still be queued; reclaimed per-event without `clFinish`.
    inflight_uploads: VecDeque<(ClEventWrap, Vec<u8>)>,
    inflight_upload_bytes: usize,
    inflight_upload_cap: usize,
    staging_pool: Vec<Vec<u8>>,
    staging_pool_bytes: usize,
    rt: Rc<ClRuntime>,
}

impl Drop for OpenCl {
    fn drop(&mut self) {
        let _ = unsafe { (self.rt.api.finish)(self.rt.queue) };
        self.vram_cache.clear();
        self.raw_vram_cache.clear();
        self.lut_vram_cache.clear();
        self.w.release();
        self.s.release();
        self.a.release();
        self.lut.release();
        self.y.release();
        self.dummy.release();
    }
}

impl OpenCl {
    /// Enforce a hard cap on OpenCL engine-owned buffer allocations on this thread.
    pub fn set_device_buffer_limit(limit: usize) -> Result<(), Error> {
        OCL_DEVICE_BUDGET.with(|cell| {
            if limit == 0 || cell.get().live != 0 {
                return Err(Error::Budget);
            }
            cell.set(DeviceBudget::new(limit));
            Ok(())
        })
    }
    pub fn device_buffer_stats() -> (usize, usize, usize) {
        OCL_DEVICE_BUDGET.with(|cell| {
            let b = cell.get();
            (b.live, b.peak, b.limit)
        })
    }
    pub fn reset_device_buffer_peak() {
        ocl_account(|b| b.peak = b.live);
    }
    pub fn new(staging_budget: usize) -> Result<Self, Error> {
        Self::with_cache(staging_budget, 0, 0)
    }
    pub fn with_cache(
        staging_budget: usize,
        vram_cache_budget: usize,
        host_cache_budget: usize,
    ) -> Result<Self, Error> {
        Self::with_cache_on_device(staging_budget,vram_cache_budget,host_cache_budget,None)
    }
    /// Bind externally measured free bytes to a unique exact OpenCL device name.
    /// No fallback to the default GPU when an explicit name is supplied.
    pub fn with_cache_on_device(staging_budget:usize,vram_cache_budget:usize,host_cache_budget:usize,expected:Option<&str>) -> Result<Self,Error>{
        if staging_budget == 0 {
            return Err(Error::Budget);
        }
        if expected.is_some_and(|name|name.trim().is_empty()){return Err(Error::Invalid("empty OpenCL device identity"));}
        let api = Rc::new(ClApi::load()?);
        let (_plat, dev, info) = select_gpu_device(&api,expected)?;
        let mut cst = CL_SUCCESS;
        let ctx = unsafe { (api.create_context)(ptr::null(), 1, &dev, None, ptr::null_mut(), &mut cst) };
        cl_check(cst, "clCreateContext")?;
        let mut qst = CL_SUCCESS;
        let queue = unsafe { (api.create_command_queue)(ctx, dev, 0, &mut qst) };
        if qst != CL_SUCCESS || queue.is_null() {
            unsafe {
                let _ = (api.release_context)(ctx);
            }
            cl_check(qst, "clCreateCommandQueue")?;
            return Err(Error::Invalid("null OpenCL queue"));
        }
        let rt = Rc::new(ClRuntime { api, ctx, queue });
        let mut kernels16 = Vec::with_capacity(4);
        let mut kernels32 = Vec::with_capacity(4);
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                kernels16.push(compile_kernel(&rt, dev, bits, group, 16)?);
                kernels32.push(compile_kernel(&rt, dev, bits, group, 32)?);
            }
        }
        let kernels_dpas64 = compile_dpas64(&rt, dev, &info);
        let kernel_svdquant_dpas64 = compile_svdquant_dpas64(&rt, dev, &info);
        let ops = OpsKernels::compile(&rt, dev)?;
        let mut dummy = ClBuffer::new(&rt, CL_MEM_READ_ONLY);
        dummy.ensure(4)?;
        dummy.write_sync(&[0u32])?;
        Ok(Self {
            info,
            kernels16,
            kernels32,
            kernels_dpas64,
            kernel_svdquant_dpas64,
            ops,
            preferred_tile: None,
            fast_attention: false,
            sparse_attn_tau: std::env::var("RUPOKAR_SPARSE_ATTN_TAU")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0),
            w: ClBuffer::new(&rt, CL_MEM_READ_ONLY),
            s: ClBuffer::new(&rt, CL_MEM_READ_ONLY),
            a: ClBuffer::new(&rt, CL_MEM_READ_ONLY),
            lut: ClBuffer::new(&rt, CL_MEM_READ_ONLY),
            y: ClBuffer::new(&rt, CL_MEM_READ_WRITE),
            dummy,
            vram_cache: HashMap::new(),
            host_cache: HashMap::new(),
            raw_vram_cache: HashMap::new(),
            lut_vram_cache: HashMap::new(),
            last_lut: None,
            budget: staging_budget,
            vram_cache_budget,
            vram_cache_used: 0,
            vram_pinned_used: 0,
            pin_prefix: std::env::var("RUPOKAR_VRAM_PIN_PREFIX").as_deref() == Ok("1"),
            host_cache_budget,
            host_cache_used: 0,
            arena_bytes: 0,
            lru_tick: 0,
            owner: std::thread::current().id(),
            launches: 0,
            uploaded_weight_bytes: 0,
            peak_device_bytes: 0,
            vram_cache_hits: 0,
            host_cache_hits: 0,
            cache_misses: 0,
            activation_capture: None,
            inflight_uploads: VecDeque::new(),
            inflight_upload_bytes: 0,
            inflight_upload_cap: std::env::var("RUPOKAR_OCL_UPLOAD_INFLIGHT_MIB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(512)
                .saturating_mul(1024 * 1024),
            staging_pool: Vec::new(),
            staging_pool_bytes: 0,
            rt,
        })
    }
    pub fn info(&self) -> &OpenClInfo {
        &self.info
    }
    /// Override token tile (`None` = auto-pick `16`, empirically 1.4-1.8x faster than `32` on Arc Pro B60; `Some(16 | 32)` = forced).
    /// Picks the packed-dot kernel and its token tile. XMX 64-token tiles when available and exact-safe
    /// (`rows % 16 == 0`, enough tokens to fill a tile); otherwise the DP4A 16/32-token kernels.
    fn packed_kernel(&self, idx: usize, rows: u32, tokens: u32) -> (ClKernel, u32) {
        if self.preferred_tile.is_none() && !self.kernels_dpas64.is_empty() && rows.is_multiple_of(16) && tokens >= 64 {
            return (self.kernels_dpas64[idx].raw, 64);
        }
        let tile_tok = self.preferred_tile.unwrap_or(16);
        let kernel = if tile_tok == 32 { self.kernels32[idx].raw } else { self.kernels16[idx].raw };
        (kernel, tile_tok)
    }
    pub fn dpas_available(&self) -> bool {
        !self.kernels_dpas64.is_empty()
    }
    pub fn set_preferred_tile(&mut self, tile: Option<u32>) -> Result<(), Error> {
        if let Some(t) = tile {
            if !matches!(t, 16 | 32) {
                return Err(Error::Invalid("invalid OpenCL tile_tokens (expected 16 or 32)"));
            }
        }
        self.preferred_tile = tile;
        Ok(())
    }
    /// Toggle fast FP32 FlashAttention-2 (`true`) vs exact FP64 attention (`false`).
    pub fn set_fast_attention(&mut self, enabled: bool) {
        self.fast_attention = enabled;
    }
    pub fn set_sparse_attention(&mut self, tau: Option<f32>) {
        self.sparse_attn_tau = tau.filter(|v| v.is_finite() && *v > 0.0);
    }
    pub fn vram_cache_budget(&self) -> usize {
        self.vram_cache_budget
    }
    /// Select an admitted phase cache allowance only at an empty boundary.
    /// The context's dummy buffer is intentionally retained.
    pub fn configure_phase_cache(&mut self, phase: crate::phase_memory::DevicePhase) -> Result<(), Error> {
        let (live,_,limit)=Self::device_buffer_stats();
        if self.arena_bytes!=0 || live!=self.dummy.cap || self.vram_cache_used!=0
            || self.host_cache_used!=0 || self.inflight_upload_bytes!=0
            || phase.engine_cap!=limit as u64 {return Err(Error::Budget);}
        let sum=phase.arena.checked_add(phase.workspace_reserve)
            .and_then(|v|v.checked_add(phase.cache_cap)).ok_or(Error::Budget)?;
        if sum>phase.engine_cap{return Err(Error::Budget);}
        self.vram_cache_budget=usize::try_from(phase.cache_cap).map_err(|_|Error::Budget)?;
        Ok(())
    }
    pub fn allocated_bytes(&self) -> usize {
        self.w.cap + self.s.cap + self.a.cap + self.lut.cap + self.y.cap + self.vram_cache_used + self.arena_bytes
    }
    pub(crate) fn set_arena_bytes(&mut self, bytes: usize) {
        self.arena_bytes = bytes;
        self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
    }
    pub(crate) fn new_buf(&self) -> ClBuffer {
        ClBuffer::new(&self.rt, CL_MEM_READ_WRITE)
    }
    pub(crate) fn new_ro_buf(&self) -> ClBuffer {
        ClBuffer::new(&self.rt, CL_MEM_READ_ONLY)
    }
    pub(crate) fn dummy_mem(&self) -> ClMem {
        self.dummy.mem
    }
    pub(crate) fn read_buffer<T>(&self, buf: &ClBuffer, out: &mut [T]) -> Result<(), Error> {
        self.finish()?;
        buf.read_sync(out)
    }
    pub(crate) fn capture_tensor_samples(
        &mut self,
        prefix: &str,
        proj: &str,
        buf: &ClBuffer,
        base_tok: usize,
        tokens: usize,
        cols: usize,
    ) -> Result<(), Error> {
        if !self.activation_capture.as_ref().is_some_and(|c| c.wants_prefix(prefix)) || tokens == 0 || cols == 0 {
            return Ok(());
        }
        let max_per_step = self.activation_capture.as_ref().map_or(MAX_CAPTURE_SAMPLES_PER_STEP, |c| c.max_samples_per_step);
        let n_take = tokens.min(max_per_step);
        let mut collected = Vec::with_capacity(n_take);
        self.finish()?;
        for s in 0..n_take {
            let t = if n_take == 1 { 0 } else { s * (tokens - 1) / (n_take - 1) };
            let off_bytes = (base_tok + t) * cols * 4;
            let mut row = vec![0.0f32; cols];
            buf.read_sync_at(off_bytes, &mut row)?;
            collected.push(row);
        }
        if let Some(cap) = self.activation_capture.as_mut() {
            let key = format!("{prefix}.{proj}.weight");
            let grp = cap.cur_group.clone();
            let entry = cap.layers.entry(key).or_default();
            for row in collected {
                if entry.len() < 128 {
                    entry.push((grp.clone(), row));
                }
            }
        }
        Ok(())
    }
    pub fn vram_cached_bytes(&self) -> usize {
        self.vram_cache_used
    }
    pub fn host_cached_bytes(&self) -> usize {
        self.host_cache_used
    }
    pub fn reset_stats(&mut self) {
        self.launches = 0;
        self.uploaded_weight_bytes = 0;
        self.vram_cache_hits = 0;
        self.host_cache_hits = 0;
        self.cache_misses = 0;
    }
    pub fn finish(&self) -> Result<(), Error> {
        cl_check(unsafe { (self.rt.api.finish)(self.rt.queue) }, "clFinish")
    }
    pub fn clear_caches(&mut self) -> Result<(), Error> {
        self.finish()?;
        self.inflight_uploads.clear();
        self.inflight_upload_bytes = 0;
        self.staging_pool.clear();
        self.staging_pool_bytes = 0;
        self.vram_cache.clear();
        self.host_cache.clear();
        self.raw_vram_cache.clear();
        self.lut_vram_cache.clear();
        self.last_lut = None;
        self.vram_cache_used = 0;
        self.vram_pinned_used = 0;
        self.host_cache_used = 0;
        self.w.release();
        self.s.release();
        self.a.release();
        self.lut.release();
        self.y.release();
        Ok(())
    }
    fn next_tick(&mut self) -> u64 {
        self.lru_tick = self.lru_tick.wrapping_add(1);
        self.lru_tick
    }
    fn check_staging(&self, w_need: usize, s_need: usize, a_bytes: usize, y_bytes: usize) -> Result<(), Error> {
        let sizes = [w_need, s_need, a_bytes, 16384, y_bytes];
        let caps = [self.w.cap, self.s.cap, self.a.cap, self.lut.cap, self.y.cap];
        let total = sizes
            .into_iter()
            .zip(caps)
            .try_fold(0usize, |sum, (n, cap)| sum.checked_add(n.max(cap)))
            .ok_or(Error::Budget)?;
        if total > self.budget {
            return Err(Error::Budget);
        }
        Ok(())
    }
    fn effective_vram_cap(&self) -> usize {
        let max_by_limit = OCL_DEVICE_BUDGET.with(|cell| {
            let b = cell.get();
            b.limit.saturating_sub(b.live.saturating_sub(self.vram_cache_used))
        });
        self.vram_cache_budget.min(max_by_limit)
    }
    fn should_pin_tile(&self, tile_bytes: usize) -> bool {
        if !self.pin_prefix {
            return false;
        }
        let effective_cap = self.effective_vram_cap();
        effective_cap > (256 << 20) && self.vram_pinned_used.saturating_add(tile_bytes) <= effective_cap - (256 << 20)
    }
    fn evict_vram_until(&mut self, needed: usize) -> bool {
        if needed > self.vram_cache_budget {
            return false;
        }
        let effective_cap = self.effective_vram_cap();
        if needed > effective_cap {
            return false;
        }
        for allow_pinned in [false, true] {
            while self.vram_cache_used + needed > effective_cap {
                let p_min = self
                    .vram_cache
                    .iter()
                    .filter(|(_, v)| allow_pinned || !v.pinned)
                    .min_by_key(|(_, v)| v.tick)
                    .map(|(&k, v)| (k, v.tick));
                let r_min = self
                    .raw_vram_cache
                    .iter()
                    .filter(|(_, v)| allow_pinned || !v.pinned)
                    .min_by_key(|(_, v)| v.tick)
                    .map(|(k, v)| (k.checkpoint_id, k.offset, k.len, k.converted_f32, v.tick));
                match (p_min, r_min) {
                    (Some((pk, pt)), Some((cid, off, len, cf, rt))) if pt <= rt => {
                        if let Some(old) = self.vram_cache.remove(&pk) {
                            self.vram_cache_used = self.vram_cache_used.saturating_sub(old.bytes());
                            if old.pinned {
                                self.vram_pinned_used = self.vram_pinned_used.saturating_sub(old.bytes());
                            }
                        }
                        let _ = (cid, off, len, cf);
                    }
                    (_, Some((checkpoint_id, offset, len, converted_f32, _))) => {
                        let rk = RawTensorKey { checkpoint_id, offset, len, converted_f32 };
                        if let Some(old) = self.raw_vram_cache.remove(&rk) {
                            self.vram_cache_used = self.vram_cache_used.saturating_sub(old.bytes());
                            if old.pinned {
                                self.vram_pinned_used = self.vram_pinned_used.saturating_sub(old.bytes());
                            }
                        }
                    }
                    (Some((pk, _)), None) => {
                        if let Some(old) = self.vram_cache.remove(&pk) {
                            self.vram_cache_used = self.vram_cache_used.saturating_sub(old.bytes());
                            if old.pinned {
                                self.vram_pinned_used = self.vram_pinned_used.saturating_sub(old.bytes());
                            }
                        }
                    }
                    (None, None) => break,
                }
            }
        }
        self.vram_cache_used + needed <= effective_cap
    }
    fn insert_host_cache(&mut self, key: PackedTileKey, w: &[u8], s: &[u8]) {
        if self.host_cache_budget == 0 {
            return;
        }
        let tile = CachedHostTile { w: w.to_vec(), s: s.to_vec() };
        let capacity = tile.bytes();
        if capacity > self.host_cache_budget {
            return;
        }
        while self.host_cache_used + capacity > self.host_cache_budget {
            let Some(victim) = self.host_cache.iter().min_by_key(|(_, v)| v.tick).map(|(&k, _)| k) else {
                break;
            };
            if let Some(old) = self.host_cache.remove(&victim) {
                self.host_cache_used = self.host_cache_used.saturating_sub(old.tile.bytes());
            }
        }
        if self.host_cache_used + capacity <= self.host_cache_budget {
            let tick = self.next_tick();
            if let Some(prev) = self.host_cache.insert(key, CachedHostEntry { tile, tick }) {
                self.host_cache_used = self.host_cache_used.saturating_sub(prev.tile.bytes());
            }
            self.host_cache_used += capacity;
        }
    }
    fn stage_weights(&mut self, w: &[u8], s: &[u8], a_bytes: usize, y_bytes: usize) -> Result<(), Error> {
        self.check_staging(w.len(), s.len(), a_bytes, y_bytes)?;
        self.w.ensure(w.len())?;
        self.s.ensure(s.len())?;
        self.w.write_async(w)?;
        self.s.write_async(s)?;
        self.uploaded_weight_bytes += (w.len() + s.len()) as u64;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch_batch(
        &mut self,
        p: PackedPlan,
        w_mem: ClMem,
        s_mem: ClMem,
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
        tokens: u32,
    ) -> Result<(), Error> {
        let a_bytes = a.len();
        let y_bytes = out.len().checked_mul(4).ok_or(Error::Budget)?;
        self.a.ensure(a_bytes)?;
        self.lut.ensure(16384)?;
        self.y.ensure(y_bytes)?;
        self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());

        let lut_changed = self.last_lut.as_deref() != Some(lut);
        if lut_changed {
            self.lut.write_async(lut.as_flattened())?;
        }
        self.a.write_async(a)?;

        let idx = usize::from(p.bits == 6) * 2 + usize::from(p.group == 32);
        let (kernel, tile_tok) = self.packed_kernel(idx, p.rows, tokens);

        let rows = p.rows;
        let cols = p.cols;
        let tok = tokens;
        let a_mem = self.a.mem;
        let l_mem = self.lut.mem;
        let y_mem = self.y.mem;
        let global = [p.rows.div_ceil(128) as usize * 128, tokens.div_ceil(tile_tok) as usize];
        let local = [128usize, 1usize];

        // SAFETY: All kernel arguments stay valid on stack until clEnqueueNDRangeKernel completes,
        // and OpenCL buffer handles remain alive and unmodified until `read_sync` finishes.
        unsafe {
            let api = &self.rt.api;
            cl_check(
                (api.set_kernel_arg)(kernel, 0, std::mem::size_of::<ClMem>(), (&w_mem as *const ClMem).cast()),
                "arg 0",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 1, std::mem::size_of::<ClMem>(), (&s_mem as *const ClMem).cast()),
                "arg 1",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 2, std::mem::size_of::<ClMem>(), (&a_mem as *const ClMem).cast()),
                "arg 2",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 3, std::mem::size_of::<ClMem>(), (&l_mem as *const ClMem).cast()),
                "arg 3",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 4, std::mem::size_of::<ClMem>(), (&y_mem as *const ClMem).cast()),
                "arg 4",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 5, std::mem::size_of::<u32>(), (&rows as *const u32).cast()),
                "arg 5",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 6, std::mem::size_of::<u32>(), (&cols as *const u32).cast()),
                "arg 6",
            )?;
            cl_check(
                (api.set_kernel_arg)(kernel, 7, std::mem::size_of::<u32>(), (&tok as *const u32).cast()),
                "arg 7",
            )?;
            cl_check(
                (api.enqueue_nd_range_kernel)(
                    self.rt.queue,
                    kernel,
                    2,
                    ptr::null(),
                    global.as_ptr(),
                    local.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "clEnqueueNDRangeKernel",
            )?;
        }
        self.y.read_sync(out)?;
        if lut_changed {
            self.last_lut = Some(Box::new(*lut));
        }
        self.launches += 1;
        Ok(())
    }
    pub fn execute(
        &mut self,
        p: PackedPlan,
        w: &[u8],
        s: &[u8],
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        if std::thread::current().id() != self.owner {
            return Err(Error::Invalid("OpenCL context thread mismatch"));
        }
        let k = p.cols as usize;
        let n = p.rows as usize;
        if k == 0 || n == 0 || a.is_empty() || !a.len().is_multiple_of(k) {
            return Err(Error::Invalid("OpenCL batch shape"));
        }
        let tokens = a.len() / k;
        if tokens.checked_mul(n) != Some(out.len()) || tokens > u32::MAX as usize {
            return Err(Error::Invalid("OpenCL batch shape"));
        }
        p.validate(w, s, &a[..k], lut.as_flattened())?;
        let a_bytes = a.len();
        let y_bytes = out.len().checked_mul(4).ok_or(Error::Budget)?;
        self.stage_weights(w, s, a_bytes, y_bytes)?;
        self.dispatch_batch(p, self.w.mem, self.s.mem, a, lut, out, tokens as u32)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn execute_resident_tile(
        &mut self,
        key: PackedTileKey,
        p: PackedPlan,
        w: Option<&[u8]>,
        s: Option<&[u8]>,
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        if std::thread::current().id() != self.owner {
            return Err(Error::Invalid("OpenCL context thread mismatch"));
        }
        if (key.rows, key.cols, key.bits, key.group) != (p.rows, p.cols, p.bits, p.group) {
            return Err(Error::Invalid("OpenCL resident key mismatch"));
        }
        let k = p.cols as usize;
        let n = p.rows as usize;
        if k == 0 || n == 0 || a.is_empty() || !a.len().is_multiple_of(k) {
            return Err(Error::Invalid("OpenCL batch shape"));
        }
        let tokens = a.len() / k;
        if tokens.checked_mul(n) != Some(out.len()) || tokens > u32::MAX as usize {
            return Err(Error::Invalid("OpenCL batch shape"));
        }
        let a_bytes = a.len();
        let y_bytes = out.len().checked_mul(4).ok_or(Error::Budget)?;
        let tick = self.next_tick();

        let (w_mem, s_mem) = if self.vram_cache.contains_key(&key) {
            self.check_staging(0, 0, a_bytes, y_bytes)?;
            let entry = self.vram_cache.get_mut(&key).unwrap();
            entry.tick = tick;
            self.vram_cache_hits += 1;
            (entry.w.mem, entry.s.mem)
        } else if self.host_cache.contains_key(&key) {
            self.check_staging(p.weight_bytes, p.scale_bytes, a_bytes, y_bytes)?;
            self.w.ensure(p.weight_bytes)?;
            self.s.ensure(p.scale_bytes)?;
            {
                let entry = self.host_cache.get_mut(&key).unwrap();
                entry.tick = tick;
                self.w.write_async(&entry.tile.w)?;
                self.s.write_async(&entry.tile.s)?;
                self.uploaded_weight_bytes += (entry.tile.w.len() + entry.tile.s.len()) as u64;
            }
            self.host_cache_hits += 1;
            (self.w.mem, self.s.mem)
        } else {
            let (Some(w), Some(s)) = (w, s) else {
                return Err(Error::Invalid("missing uncached OpenCL packed tile"));
            };
            p.validate(w, s, &a[..k], lut.as_flattened())?;
            let tile_bytes = w.len().checked_add(s.len()).ok_or(Error::Budget)?;
            self.cache_misses += 1;
            // Account headroom before deciding whether to allocate VRAM tile or stream through staging.
            if tile_bytes > 0 && self.evict_vram_until(tile_bytes) {
                self.check_staging(0, 0, a_bytes, y_bytes)?;
                let mut cw = ClBuffer::new(&self.rt, CL_MEM_READ_ONLY);
                let mut cs = ClBuffer::new(&self.rt, CL_MEM_READ_ONLY);
                cw.ensure(w.len())?;
                cs.ensure(s.len())?;
                cw.write_sync(w)?;
                cs.write_sync(s)?;
                let cw = Rc::new(cw);
                let cs = Rc::new(cs);
                let pair = (cw.mem, cs.mem);
                self.uploaded_weight_bytes += tile_bytes as u64;
                let pinned = self.should_pin_tile(tile_bytes);
                if let Some(prev) = self.vram_cache.insert(key, CachedClTile { w: cw, s: cs, tick, pinned }) {
                    self.vram_cache_used = self.vram_cache_used.saturating_sub(prev.bytes());
                    if prev.pinned {
                        self.vram_pinned_used = self.vram_pinned_used.saturating_sub(prev.bytes());
                    }
                }
                self.vram_cache_used += tile_bytes;
                if pinned {
                    self.vram_pinned_used += tile_bytes;
                }
                pair
            } else {
                self.stage_weights(w, s, a_bytes, y_bytes)?;
                self.insert_host_cache(key, w, s);
                (self.w.mem, self.s.mem)
            }
        };
        self.dispatch_batch(p, w_mem, s_mem, a, lut, out, tokens as u32)
    }

    fn enqueue_ops(
        &mut self,
        kernel: ClKernel,
        global: &[usize],
        local: &[usize],
        args: &[ClArg],
    ) -> Result<(), Error> {
        if std::thread::current().id() != self.owner {
            return Err(Error::Invalid("OpenCL context thread mismatch"));
        }
        unsafe {
            let api = &self.rt.api;
            for (idx, arg) in args.iter().enumerate() {
                let st = match arg {
                    ClArg::Mem(m) => (api.set_kernel_arg)(
                        kernel,
                        idx as u32,
                        std::mem::size_of::<ClMem>(),
                        (m as *const ClMem).cast(),
                    ),
                    ClArg::U32(v) => {
                        (api.set_kernel_arg)(kernel, idx as u32, std::mem::size_of::<u32>(), (v as *const u32).cast())
                    }
                    ClArg::F32(v) => {
                        (api.set_kernel_arg)(kernel, idx as u32, std::mem::size_of::<f32>(), (v as *const f32).cast())
                    }
                };
                cl_check(st, &format!("set_kernel_arg[{idx}]"))?;
            }
            cl_check(
                (api.enqueue_nd_range_kernel)(
                    self.rt.queue,
                    kernel,
                    global.len() as u32,
                    ptr::null(),
                    global.as_ptr(),
                    local.as_ptr(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "clEnqueueNDRangeKernel(ops)",
            )?;
        }
        self.launches += 1;
        Ok(())
    }

    fn recycle_staging_buf(&mut self, buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap > 0 && self.staging_pool_bytes.saturating_add(cap) <= STAGING_POOL_CAP_BYTES {
            self.staging_pool_bytes += cap;
            self.staging_pool.push(buf);
        }
    }

    fn reclaim_completed_uploads(&mut self) {
        while let Some((ev, _)) = self.inflight_uploads.front() {
            if !ev.is_complete() {
                break;
            }
            if let Some((_, buf)) = self.inflight_uploads.pop_front() {
                self.inflight_upload_bytes = self.inflight_upload_bytes.saturating_sub(buf.len());
                self.recycle_staging_buf(buf);
            }
        }
    }

    fn take_staging_buf(&mut self, len: usize) -> Result<Vec<u8>, Error> {
        self.reclaim_completed_uploads();
        let max_cap = len.saturating_mul(2).max(64 * 1024);
        let best = self
            .staging_pool
            .iter()
            .enumerate()
            .filter(|(_, b)| b.capacity() >= len && b.capacity() <= max_cap)
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        let mut buf = if let Some(idx) = best {
            let b = self.staging_pool.swap_remove(idx);
            self.staging_pool_bytes = self.staging_pool_bytes.saturating_sub(b.capacity());
            b
        } else {
            let mut b = Vec::new();
            b.try_reserve_exact(len).map_err(|_| Error::Budget)?;
            b
        };
        if buf.len() < len {
            buf.resize(len, 0);
        } else {
            buf.truncate(len);
        }
        Ok(buf)
    }

    pub(crate) fn ensure_checkpoint_bytes(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        fallback: &mut ClBuffer,
    ) -> Result<DeviceTensor, Error> {
        let info = c.tensors().get(name).ok_or(Error::Missing)?;
        let len = usize::try_from(info.bytes()).map_err(|_| Error::Budget)?;
        let offset = c.tensor_file_offset(name)?;
        let key = RawTensorKey { checkpoint_id: c.instance_id(), offset, len, converted_f32: false };
        let tick = self.next_tick();
        if let Some(entry) = self.raw_vram_cache.get_mut(&key) {
            entry.tick = tick;
            self.vram_cache_hits += 1;
            return Ok(DeviceTensor::Cached(Rc::clone(&entry.buf)));
        }
        let mut raw = self.take_staging_buf(len)?;
        c.read_range_cached(name, 0, &mut raw)?;
        self.cache_raw_bytes(key, tick, raw, fallback)
    }

    pub(crate) fn ensure_checkpoint_f32(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        expected_elems: usize,
        fallback: &mut ClBuffer,
    ) -> Result<DeviceTensor, Error> {
        let info = c.tensors().get(name).ok_or(Error::Missing)?;
        if info.dtype == "F32" {
            if info.bytes() as usize != expected_elems.checked_mul(4).ok_or(Error::Budget)? {
                return Err(Error::Invalid("unexpected F32 tensor size"));
            }
            return self.ensure_checkpoint_bytes(c, name, fallback);
        }
        let offset = c.tensor_file_offset(name)?;
        let byte_len = expected_elems.checked_mul(4).ok_or(Error::Budget)?;
        let key = RawTensorKey { checkpoint_id: c.instance_id(), offset, len: byte_len, converted_f32: true };
        let tick = self.next_tick();
        if let Some(entry) = self.raw_vram_cache.get_mut(&key) {
            entry.tick = tick;
            self.vram_cache_hits += 1;
            return Ok(DeviceTensor::Cached(Rc::clone(&entry.buf)));
        }
        let vals = c.read_f32(name, (expected_elems * 8).max(1024 * 1024))?;
        if vals.len() != expected_elems {
            return Err(Error::Invalid("unexpected F32 converted length"));
        }
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.cache_raw_bytes(key, tick, raw, fallback)
    }

    pub(crate) fn ensure_raw_range(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        range: RawTensorKeyRange,
        fallback: &mut ClBuffer,
    ) -> Result<DeviceTensor, Error> {
        let key = RawTensorKey {
            checkpoint_id: c.instance_id(),
            offset: range.file_offset,
            len: range.len,
            converted_f32: false,
        };
        let tick = self.next_tick();
        if let Some(entry) = self.raw_vram_cache.get_mut(&key) {
            entry.tick = tick;
            self.vram_cache_hits += 1;
            return Ok(DeviceTensor::Cached(Rc::clone(&entry.buf)));
        }
        let mut raw = self.take_staging_buf(range.len)?;
        c.read_range_cached(name, range.tensor_offset, &mut raw)?;
        self.cache_raw_bytes(key, tick, raw, fallback)
    }

    fn cache_raw_bytes(
        &mut self,
        key: RawTensorKey,
        tick: u64,
        raw: Vec<u8>,
        fallback: &mut ClBuffer,
    ) -> Result<DeviceTensor, Error> {
        let len = raw.len();
        self.cache_misses += 1;
        if len > 0 && self.evict_vram_until(len) {
            let mut buf = self.new_ro_buf();
            buf.ensure(len)?;
            if self.inflight_upload_cap == 0 {
                buf.write_sync(&raw)?;
                self.recycle_staging_buf(raw);
            } else {
                // Reclaim completed uploads per-event without stalling the entire GPU queue.
                self.reclaim_completed_uploads();
                while self.inflight_upload_bytes + len > self.inflight_upload_cap {
                    let Some((ev, old)) = self.inflight_uploads.pop_front() else {
                        break;
                    };
                    ev.wait()?;
                    self.inflight_upload_bytes = self.inflight_upload_bytes.saturating_sub(old.len());
                    self.recycle_staging_buf(old);
                    self.reclaim_completed_uploads();
                }
                let ev = buf.write_async_event(&raw)?;
                self.inflight_upload_bytes += len;
                self.inflight_uploads.push_back((ev, raw));
            }
            let rc = Rc::new(buf);
            let pinned = self.should_pin_tile(len);
            if let Some(prev) = self.raw_vram_cache.insert(key, CachedRawTile { buf: Rc::clone(&rc), tick, pinned }) {
                self.vram_cache_used = self.vram_cache_used.saturating_sub(prev.bytes());
                if prev.pinned {
                    self.vram_pinned_used = self.vram_pinned_used.saturating_sub(prev.bytes());
                }
            }
            self.vram_cache_used += len;
            if pinned {
                self.vram_pinned_used += len;
            }
            self.uploaded_weight_bytes += len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(DeviceTensor::Cached(rc))
        } else {
            if len > self.budget {
                return Err(Error::Budget);
            }
            fallback.ensure(len)?;
            fallback.write_sync(&raw)?;
            self.recycle_staging_buf(raw);
            self.uploaded_weight_bytes += len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(DeviceTensor::Fallback)
        }
    }

    pub(crate) fn ensure_lut(&mut self, lut: &[[i8; 64]; 256]) -> Result<DeviceTensor, Error> {
        let raw: Vec<u8> = lut.as_flattened().iter().map(|&v| v as u8).collect();
        let hash = checkpoint::sha256(&raw);
        if let Some(rc) = self.lut_vram_cache.get(&hash) {
            return Ok(DeviceTensor::Cached(Rc::clone(rc)));
        }
        let n = 16384usize;
        if self.evict_vram_until(n) {
            let mut buf = self.new_ro_buf();
            buf.ensure(n)?;
            buf.write_sync(&raw)?;
            let rc = Rc::new(buf);
            self.lut_vram_cache.insert(hash, Rc::clone(&rc));
            self.vram_cache_used += n;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(DeviceTensor::Cached(rc))
        } else {
            self.lut.ensure(n)?;
            self.lut.write_async(&raw)?;
            Ok(DeviceTensor::Fallback)
        }
    }

    pub(crate) fn ensure_packed_tile_mems(
        &mut self,
        c: &mut Checkpoint,
        weight: (&str, u64),
        scale: (&str, u64),
        key: PackedTileKey,
        p: PackedPlan,
    ) -> Result<(DeviceTensor, DeviceTensor), Error> {
        let (qname, w_off) = weight;
        let (sname, s_off) = scale;
        let tick = self.next_tick();
        if let Some(entry) = self.vram_cache.get_mut(&key) {
            entry.tick = tick;
            self.vram_cache_hits += 1;
            return Ok((DeviceTensor::Cached(Rc::clone(&entry.w)), DeviceTensor::Cached(Rc::clone(&entry.s))));
        }
        if self.host_cache.contains_key(&key) {
            self.check_staging(p.weight_bytes, p.scale_bytes, 0, 0)?;
            self.w.ensure(p.weight_bytes)?;
            self.s.ensure(p.scale_bytes)?;
            let entry = self.host_cache.get_mut(&key).unwrap();
            entry.tick = tick;
            self.w.write_async(&entry.tile.w)?;
            self.s.write_async(&entry.tile.s)?;
            self.uploaded_weight_bytes += (entry.tile.w.len() + entry.tile.s.len()) as u64;
            self.host_cache_hits += 1;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            return Ok((DeviceTensor::Fallback, DeviceTensor::Fallback));
        }

        let mut w = vec![0u8; p.weight_bytes];
        let mut s = vec![0u8; p.scale_bytes];
        c.read_range(qname, w_off, &mut w)?;
        c.read_range(sname, s_off, &mut s)?;
        if s.iter().any(|&v| v >= 127 && v != 128) {
            return Err(Error::Invalid("unsupported packed layout"));
        }
        let tile_bytes = w.len().checked_add(s.len()).ok_or(Error::Budget)?;
        self.cache_misses += 1;
        if tile_bytes > 0 && self.evict_vram_until(tile_bytes) {
            let mut cw = self.new_ro_buf();
            let mut cs = self.new_ro_buf();
            cw.ensure(w.len())?;
            cs.ensure(s.len())?;
            cw.write_sync(&w)?;
            cs.write_sync(&s)?;
            let cw = Rc::new(cw);
            let cs = Rc::new(cs);
            let res = (DeviceTensor::Cached(Rc::clone(&cw)), DeviceTensor::Cached(Rc::clone(&cs)));
            let pinned = self.should_pin_tile(tile_bytes);
            if let Some(prev) = self.vram_cache.insert(key, CachedClTile { w: cw, s: cs, tick, pinned }) {
                self.vram_cache_used = self.vram_cache_used.saturating_sub(prev.bytes());
                if prev.pinned {
                    self.vram_pinned_used = self.vram_pinned_used.saturating_sub(prev.bytes());
                }
            }
            self.vram_cache_used += tile_bytes;
            if pinned {
                self.vram_pinned_used += tile_bytes;
            }
            self.uploaded_weight_bytes += tile_bytes as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(res)
        } else {
            self.check_staging(w.len(), s.len(), 0, 0)?;
            self.w.ensure(w.len())?;
            self.s.ensure(s.len())?;
            self.w.write_sync(&w)?;
            self.s.write_sync(&s)?;
            self.uploaded_weight_bytes += tile_bytes as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            self.insert_host_cache(key, &w, &s);
            Ok((DeviceTensor::Fallback, DeviceTensor::Fallback))
        }
    }

    pub(crate) fn packed_staging(&self) -> (&ClBuffer, &ClBuffer, &ClBuffer) {
        (&self.w, &self.s, &self.lut)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_packed_dot_device(
        &mut self,
        p: PackedPlan,
        w_mem: ClMem,
        s_mem: ClMem,
        a_mem: ClMem,
        l_mem: ClMem,
        y_mem: ClMem,
        tokens: u32,
    ) -> Result<(), Error> {
        let idx = usize::from(p.bits == 6) * 2 + usize::from(p.group == 32);
        let (kernel, tile_tok) = self.packed_kernel(idx, p.rows, tokens);
        let global = [p.rows.div_ceil(128) as usize * 128, tokens.div_ceil(tile_tok) as usize];
        let local = [128usize, 1usize];
        self.enqueue_ops(
            kernel,
            &global,
            &local,
            &[
                ClArg::Mem(w_mem),
                ClArg::Mem(s_mem),
                ClArg::Mem(a_mem),
                ClArg::Mem(l_mem),
                ClArg::Mem(y_mem),
                ClArg::U32(p.rows),
                ClArg::U32(p.cols),
                ClArg::U32(tokens),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_rmsnorm_modulate(
        &mut self,
        src: ClMem,
        dst: ClMem,
        weight: ClMem,
        modulation: ClMem,
        rows: ClMem,
        src_off: u32,
        dst_off: u32,
        h: u32,
        chunk: u32,
        mode: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.rmsnorm_modulate.raw;
        self.enqueue_ops(
            k,
            &[tokens as usize * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(dst),
                ClArg::Mem(weight),
                ClArg::Mem(modulation),
                ClArg::Mem(rows),
                ClArg::U32(src_off),
                ClArg::U32(dst_off),
                ClArg::U32(h),
                ClArg::U32(chunk),
                ClArg::U32(mode),
                ClArg::F32(eps),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_convrot_quant(
        &mut self,
        src: ClMem,
        rot_tmp: ClMem,
        act_out: ClMem,
        scale_out: ClMem,
        src_off: u32,
        cols: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.convrot_quant.raw;
        self.enqueue_ops(
            k,
            &[tokens as usize * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(rot_tmp),
                ClArg::Mem(act_out),
                ClArg::Mem(scale_out),
                ClArg::U32(src_off),
                ClArg::U32(cols),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_scale_dots(
        &mut self,
        dots: ClMem,
        ch_scales: ClMem,
        act_scales: ClMem,
        dst: ClMem,
        dst_off: u32,
        tile_rows: u32,
        base_row: u32,
        total_rows: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.scale_dots.raw;
        self.enqueue_ops(
            k,
            &[tile_rows.div_ceil(256) as usize * 256, tokens as usize],
            &[256, 1],
            &[
                ClArg::Mem(dots),
                ClArg::Mem(ch_scales),
                ClArg::Mem(act_scales),
                ClArg::Mem(dst),
                ClArg::U32(dst_off),
                ClArg::U32(tile_rows),
                ClArg::U32(base_row),
                ClArg::U32(total_rows),
                ClArg::U32(tokens),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qk_norm_rope(
        &mut self,
        qkv: ClMem,
        q_norm: ClMem,
        k_norm: ClMem,
        cos_sin: ClMem,
        heads: u32,
        head_dim: u32,
        rope_pairs: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.qk_norm_rope.raw;
        self.enqueue_ops(
            k,
            &[heads as usize * 2 * 128, tokens as usize],
            &[128, 1],
            &[
                ClArg::Mem(qkv),
                ClArg::Mem(q_norm),
                ClArg::Mem(k_norm),
                ClArg::Mem(cos_sin),
                ClArg::U32(heads),
                ClArg::U32(head_dim),
                ClArg::U32(rope_pairs),
                ClArg::F32(eps),
            ],
        )
    }

    pub(crate) fn launch_mh_attention_flash(
        &mut self,
        qkv: ClMem,
        out: ClMem,
        tokens: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<(), Error> {
        let k = self.ops.mh_attention_flash.raw;
        self.enqueue_ops(
            k,
            &[heads as usize * 256, tokens.div_ceil(16) as usize],
            &[256, 1],
            &[
                ClArg::Mem(qkv),
                ClArg::Mem(out),
                ClArg::U32(tokens),
                ClArg::U32(heads),
                ClArg::U32(head_dim),
                ClArg::F32(scale),
            ],
        )
    }

    pub(crate) fn launch_mh_attention_f64(
        &mut self,
        qkv: ClMem,
        out: ClMem,
        tokens: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<(), Error> {
        let k = self.ops.mh_attention_f64.raw;
        self.enqueue_ops(
            k,
            &[heads as usize * 128, tokens as usize],
            &[128, 1],
            &[
                ClArg::Mem(qkv),
                ClArg::Mem(out),
                ClArg::U32(tokens),
                ClArg::U32(heads),
                ClArg::U32(head_dim),
                ClArg::F32(scale),
            ],
        )
    }

    pub(crate) fn launch_swiglu(&mut self, src: ClMem, dst: ClMem, ffn: u32, tokens: u32) -> Result<(), Error> {
        let k = self.ops.swiglu.raw;
        self.enqueue_ops(
            k,
            &[ffn.div_ceil(256) as usize * 256, tokens as usize],
            &[256, 1],
            &[ClArg::Mem(src), ClArg::Mem(dst), ClArg::U32(ffn), ClArg::U32(tokens)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gated_add(
        &mut self,
        hidden: ClMem,
        delta: ClMem,
        modulation: ClMem,
        rows: ClMem,
        h: u32,
        chunk: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.gated_add.raw;
        self.enqueue_ops(
            k,
            &[h.div_ceil(256) as usize * 256, tokens as usize],
            &[256, 1],
            &[
                ClArg::Mem(hidden),
                ClArg::Mem(delta),
                ClArg::Mem(modulation),
                ClArg::Mem(rows),
                ClArg::U32(h),
                ClArg::U32(chunk),
                ClArg::U32(tokens),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dense_gemm(
        &mut self,
        weight: ClMem,
        src: ClMem,
        bias: ClMem,
        dst: ClMem,
        src_off: u32,
        dst_off: u32,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        dtype_code: u32,
        total_rows: u32,
        base_row: u32,
        has_bias: u32,
    ) -> Result<(), Error> {
        let k = self.ops.dense_gemm.raw;
        self.enqueue_ops(
            k,
            &[tile_rows.div_ceil(128) as usize * 128, tokens.div_ceil(8) as usize],
            &[128, 1],
            &[
                ClArg::Mem(weight),
                ClArg::Mem(src),
                ClArg::Mem(bias),
                ClArg::Mem(dst),
                ClArg::U32(src_off),
                ClArg::U32(dst_off),
                ClArg::U32(tile_rows),
                ClArg::U32(cols),
                ClArg::U32(tokens),
                ClArg::U32(dtype_code),
                ClArg::U32(total_rows),
                ClArg::U32(base_row),
                ClArg::U32(has_bias),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_w8_gemm(
        &mut self,
        weights: ClMem,
        w_scales: ClMem,
        act: ClMem,
        act_scales: ClMem,
        bias: ClMem,
        dst: ClMem,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        total_rows: u32,
        base_row: u32,
        has_bias: u32,
    ) -> Result<(), Error> {
        let k = self.ops.w8_gemm.raw;
        self.enqueue_ops(
            k,
            &[tile_rows.div_ceil(128) as usize * 128, tokens.div_ceil(16) as usize],
            &[128, 1],
            &[
                ClArg::Mem(weights),
                ClArg::Mem(w_scales),
                ClArg::Mem(act),
                ClArg::Mem(act_scales),
                ClArg::Mem(bias),
                ClArg::Mem(dst),
                ClArg::U32(tile_rows),
                ClArg::U32(cols),
                ClArg::U32(tokens),
                ClArg::U32(total_rows),
                ClArg::U32(base_row),
                ClArg::U32(has_bias),
            ],
        )
    }

    pub(crate) fn launch_video_qkv_reorder(
        &mut self,
        src: ClMem,
        dst: ClMem,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Result<(), Error> {
        let total = tokens * 3 * heads * head_dim;
        let k = self.ops.video_qkv_reorder.raw;
        self.enqueue_ops(
            k,
            &[total.div_ceil(256) as usize * 256],
            &[256],
            &[ClArg::Mem(src), ClArg::Mem(dst), ClArg::U32(tokens), ClArg::U32(heads), ClArg::U32(head_dim)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layernorm(
        &mut self,
        src: ClMem,
        dst: ClMem,
        weight: ClMem,
        bias: ClMem,
        h: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.layernorm.raw;
        self.enqueue_ops(
            k,
            &[tokens as usize * 256],
            &[256],
            &[ClArg::Mem(src), ClArg::Mem(dst), ClArg::Mem(weight), ClArg::Mem(bias), ClArg::U32(h), ClArg::F32(eps)],
        )
    }

    pub(crate) fn copy_buffer(
        &self,
        src: ClMem,
        src_off: usize,
        dst: ClMem,
        dst_off: usize,
        bytes: usize,
    ) -> Result<(), Error> {
        if bytes == 0 {
            return Ok(());
        }
        let st = unsafe {
            (self.rt.api.enqueue_copy_buffer)(
                self.rt.queue,
                src,
                dst,
                src_off,
                dst_off,
                bytes,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(st, "clEnqueueCopyBuffer")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_mh_attention_indexed_64(
        &mut self,
        qkv_ring: ClMem,
        out_ring: ClMem,
        idx_buf: ClMem,
        q_off: u32,
        q_len: u32,
        k_off: u32,
        k_len: u32,
        heads: u32,
        scale: f32,
    ) -> Result<(), Error> {
        if q_len == 0 || k_len == 0 {
            return Ok(());
        }
        let k = self.ops.mh_attention_indexed_64.raw;
        self.enqueue_ops(
            k,
            &[heads as usize * 256, (q_len as usize).div_ceil(16)],
            &[256, 1],
            &[
                ClArg::Mem(qkv_ring),
                ClArg::Mem(out_ring),
                ClArg::Mem(idx_buf),
                ClArg::U32(q_off),
                ClArg::U32(q_len),
                ClArg::U32(k_off),
                ClArg::U32(k_len),
                ClArg::U32(heads),
                ClArg::F32(scale),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_svdquant_prep(
        &mut self,
        src: ClMem,
        smooth_scale: ClMem,
        smooth_out: ClMem,
        act_out: ClMem,
        scale_out: ClMem,
        src_off: u32,
        cols: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let k = self.ops.svdquant_prep.raw;
        self.enqueue_ops(
            k,
            &[tokens as usize * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(smooth_scale),
                ClArg::Mem(smooth_out),
                ClArg::Mem(act_out),
                ClArg::Mem(scale_out),
                ClArg::U32(src_off),
                ClArg::U32(cols),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_svdquant_w4a8(
        &mut self,
        q_weight: ClMem,
        w_scale: ClMem,
        act: ClMem,
        act_scale: ClMem,
        dst: ClMem,
        dst_off: u32,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        total_rows: u32,
        base_row: u32,
        force_dp4a: bool,
    ) -> Result<(), Error> {
        let use_dpas = !force_dp4a
            && self.kernel_svdquant_dpas64.is_some()
            && tile_rows.is_multiple_of(16)
            && tokens >= 64;
        let (k, tok_tile) = if use_dpas {
            (self.kernel_svdquant_dpas64.as_ref().unwrap().raw, 64usize)
        } else {
            (self.ops.svdquant_w4a8_dp4a.raw, 16usize)
        };
        self.enqueue_ops(
            k,
            &[(tile_rows as usize).div_ceil(128) * 128, (tokens as usize).div_ceil(tok_tile)],
            &[128, 1],
            &[
                ClArg::Mem(q_weight),
                ClArg::Mem(w_scale),
                ClArg::Mem(act),
                ClArg::Mem(act_scale),
                ClArg::Mem(dst),
                ClArg::U32(dst_off),
                ClArg::U32(tile_rows),
                ClArg::U32(cols),
                ClArg::U32(tokens),
                ClArg::U32(total_rows),
                ClArg::U32(base_row),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_bf16_gemm_add(
        &mut self,
        weight: ClMem,
        src: ClMem,
        dst: ClMem,
        src_off: u32,
        dst_off: u32,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        total_rows: u32,
        base_row: u32,
        scale: f32,
        accumulate: bool,
    ) -> Result<(), Error> {
        let args = [
            ClArg::Mem(weight),
            ClArg::Mem(src),
            ClArg::Mem(dst),
            ClArg::U32(src_off),
            ClArg::U32(dst_off),
            ClArg::U32(tile_rows),
            ClArg::U32(cols),
            ClArg::U32(tokens),
            ClArg::U32(total_rows),
            ClArg::U32(base_row),
            ClArg::F32(scale),
            ClArg::U32(u32::from(accumulate)),
        ];
        if tile_rows <= 64 && cols >= 256 && cols.is_multiple_of(8) {
            let k = self.ops.bf16_gemm_lowrank.raw;
            self.enqueue_ops(
                k,
                &[(tile_rows as usize).div_ceil(8) * 128, (tokens as usize).div_ceil(8)],
                &[128, 1],
                &args,
            )
        } else {
            let k = self.ops.bf16_gemm_add.raw;
            self.enqueue_ops(
                k,
                &[(tile_rows as usize).div_ceil(128) * 128, (tokens as usize).div_ceil(16)],
                &[128, 1],
                &args,
            )
        }
    }

    pub(crate) fn launch_k_block_mean(
        &mut self,
        qkv: ClMem,
        k_mean: ClMem,
        k_radius: ClMem,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Result<(), Error> {
        let n_blocks = (tokens as usize).div_ceil(16);
        let k = self.ops.k_block_mean.raw;
        self.enqueue_ops(
            k,
            &[(heads as usize) * n_blocks * 128],
            &[128],
            &[
                ClArg::Mem(qkv),
                ClArg::Mem(k_mean),
                ClArg::Mem(k_radius),
                ClArg::U32(tokens),
                ClArg::U32(heads),
                ClArg::U32(head_dim),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_mh_attention_sparse(
        &mut self,
        qkv: ClMem,
        k_mean: ClMem,
        k_radius: ClMem,
        out: ClMem,
        tokens: u32,
        heads: u32,
        scale: f32,
        sink_tokens: u32,
        tau: f32,
    ) -> Result<(), Error> {
        let k = self.ops.mh_attention_sparse.raw;
        self.enqueue_ops(
            k,
            &[(heads as usize) * 256, (tokens as usize).div_ceil(16)],
            &[256, 1],
            &[
                ClArg::Mem(qkv),
                ClArg::Mem(k_mean),
                ClArg::Mem(k_radius),
                ClArg::Mem(out),
                ClArg::U32(tokens),
                ClArg::U32(heads),
                ClArg::F32(scale),
                ClArg::U32(sink_tokens),
                ClArg::F32(tau),
            ],
        )
    }

    pub(crate) fn launch_groupnorm32_silu(
        &mut self,
        src: ClMem,
        partials: ClMem,
        stats: ClMem,
        weight: ClMem,
        bias: ClMem,
        dst: ClMem,
        pixels: u32,
        channels: u32,
        chunk_pix: u32,
        n_chunks: u32,
        eps: f32,
    ) -> Result<(), Error> {
        let kp = self.ops.groupnorm32_partials.raw;
        self.enqueue_ops(
            kp,
            &[32 * 256, n_chunks as usize],
            &[256, 1],
            &[
                ClArg::Mem(src),
                ClArg::Mem(partials),
                ClArg::U32(pixels),
                ClArg::U32(channels),
                ClArg::U32(chunk_pix),
            ],
        )?;
        let ks = self.ops.groupnorm32_stats.raw;
        self.enqueue_ops(
            ks,
            &[32 * 256],
            &[256],
            &[
                ClArg::Mem(partials),
                ClArg::Mem(stats),
                ClArg::U32(pixels),
                ClArg::U32(channels),
                ClArg::U32(n_chunks),
                ClArg::F32(eps),
            ],
        )?;
        let ka = self.ops.groupnorm32_silu.raw;
        let total = (pixels as usize) * (channels as usize);
        self.enqueue_ops(
            ka,
            &[total.div_ceil(256) * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(stats),
                ClArg::Mem(weight),
                ClArg::Mem(bias),
                ClArg::Mem(dst),
                ClArg::U32(pixels),
                ClArg::U32(channels),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_im2col_3d(
        &mut self,
        src: ClMem,
        dst: ClMem,
        t: u32,
        h: u32,
        w: u32,
        c_in: u32,
        pix_start: u32,
        tile_pix: u32,
    ) -> Result<(), Error> {
        let k = self.ops.im2col_3d.raw;
        let total = (tile_pix as usize) * (c_in as usize);
        self.enqueue_ops(
            k,
            &[total.div_ceil(256) * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(dst),
                ClArg::U32(t),
                ClArg::U32(h),
                ClArg::U32(w),
                ClArg::U32(c_in),
                ClArg::U32(pix_start),
                ClArg::U32(tile_pix),
            ],
        )
    }

    pub(crate) fn launch_bias_add_res(
        &mut self,
        dst: ClMem,
        bias: ClMem,
        residual: ClMem,
        total: u32,
        cols: u32,
        has_res: bool,
    ) -> Result<(), Error> {
        let k = self.ops.bias_add_res.raw;
        self.enqueue_ops(
            k,
            &[(total as usize).div_ceil(256) * 256],
            &[256],
            &[
                ClArg::Mem(dst),
                ClArg::Mem(bias),
                ClArg::Mem(residual),
                ClArg::U32(total),
                ClArg::U32(cols),
                ClArg::U32(u32::from(has_res)),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_temporal_dwconv(
        &mut self,
        src: ClMem,
        weight: ClMem,
        bias: ClMem,
        dst: ClMem,
        plane: u32,
        channels: u32,
        frames: u32,
        kernel_t: u32,
    ) -> Result<(), Error> {
        let k = self.ops.temporal_dwconv.raw;
        let total = (frames as usize) * (plane as usize) * (channels as usize);
        self.enqueue_ops(
            k,
            &[total.div_ceil(256) * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(weight),
                ClArg::Mem(bias),
                ClArg::Mem(dst),
                ClArg::U32(plane),
                ClArg::U32(channels),
                ClArg::U32(frames),
                ClArg::U32(kernel_t),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_bilinear_resize_3d(
        &mut self,
        src: ClMem,
        dst: ClMem,
        t: u32,
        h: u32,
        w: u32,
        c: u32,
        out_h: u32,
        out_w: u32,
    ) -> Result<(), Error> {
        let k = self.ops.bilinear_resize_3d.raw;
        let total = (t as usize) * (out_h as usize) * (out_w as usize) * (c as usize);
        self.enqueue_ops(
            k,
            &[total.div_ceil(256) * 256],
            &[256],
            &[
                ClArg::Mem(src),
                ClArg::Mem(dst),
                ClArg::U32(t),
                ClArg::U32(h),
                ClArg::U32(w),
                ClArg::U32(c),
                ClArg::U32(out_h),
                ClArg::U32(out_w),
            ],
        )
    }
}

impl PackedBackend for OpenCl {
    fn execute(
        &mut self,
        plan: PackedPlan,
        w: &[u8],
        s: &[u8],
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        OpenCl::execute(self, plan, w, s, a, lut, out)
    }
    fn has_resident(&self, key: &PackedTileKey) -> bool {
        self.vram_cache.contains_key(key) || self.host_cache.contains_key(key)
    }
    fn execute_resident(
        &mut self,
        key: PackedTileKey,
        plan: PackedPlan,
        w: Option<&[u8]>,
        s: Option<&[u8]>,
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        OpenCl::execute_resident_tile(self, key, plan, w, s, a, lut, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opencl_dpas64_source_variants() {
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                let src = opencl_source_dpas64(bits, group).unwrap();
                assert!(src.contains(&format!("rupokar_packed_dot_w{bits}g{group}_dpas64(")));
                assert!(src.contains("intel_reqd_sub_group_size(16)"));
                assert_eq!(src.matches("intel_sub_group_i8_i8_matrix_mad_k32(").count(), 8);
                assert!(!src.contains("return;"), "every lane must reach the SLM barriers");
                assert_eq!(src.contains("row_hi_word"), bits == 6);
            }
        }
        assert!(opencl_source_dpas64(8, 16).is_err());
        assert!(opencl_source_dpas64(4, 64).is_err());
    }

    #[test]
    fn opencl_kernel_source_variants_and_barrier_safety() {
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                for tile in [16u32, 32] {
                    let src = opencl_source(bits, group, tile).unwrap();
                    let entry = format!("rupokar_packed_dot_w{bits}g{group}_b{tile}");
                    assert!(src.contains(&entry));
                    assert!(src.contains("dot_4x8packed_ss_int("));
                    if bits == 4 && tile == 16 {
                        assert!(src.contains("__local uint smem_words[512];"));
                        assert!(src.contains("const __local uint4* smem_act4"));
                    } else {
                        assert!(src.contains("__local uint smem_words[2048];"));
                    }
                    assert!(src.contains("barrier(CLK_LOCAL_MEM_FENCE);"));
                    let barrier_pos = src.find("barrier(CLK_LOCAL_MEM_FENCE);").unwrap();
                    if tile == 16 {
                        assert!(src.contains("__local uint smem_act[128];"));
                        let act_barrier_pos = src.rfind("barrier(CLK_LOCAL_MEM_FENCE);").unwrap();
                        assert!(barrier_pos < act_barrier_pos);
                        assert!(!src.contains("return;"));
                    } else {
                        let guard_pos = src.find("if (row >= rows || tok_base >= tokens)").unwrap();
                        assert!(barrier_pos < guard_pos, "SLM barrier must run before early return");
                    }
                    if bits == 6 {
                        assert!(src.contains("row_hi_word"));
                    } else {
                        assert!(!src.contains("row_hi_word"));
                    }
                }
            }
        }
        assert!(opencl_source(8, 16, 16).is_err());
        assert!(opencl_source(4, 64, 16).is_err());
        assert!(opencl_source(4, 16, 8).is_err());
    }

    #[test]
    fn supports_dpas_sg16_guards_alchemist_xe1_and_igpu() {
        assert!(supports_dpas_sg16(true, 16)); // Battlemage Xe2 / PVC
        assert!(supports_dpas_sg16(true, 32));
        assert!(!supports_dpas_sg16(true, 8)); // Alchemist Xe1 (Arc A380/A750/A770)
        assert!(!supports_dpas_sg16(true, 0)); // Unknown driver subgroup sizes
        assert!(!supports_dpas_sg16(false, 16)); // Non-XMX / iGPU
    }

    #[test]
    fn activation_capture_prefix_filtering_preserves_default_and_supports_all_blocks() {
        let mut cap = ActivationCapture::new("sha".into(), "prov".into());
        cap.all_blocks = false;
        assert!(cap.wants_prefix("blocks.0"));
        assert!(cap.wants_prefix("blocks.49"));
        assert!(!cap.wants_prefix("blocks.1"));
        assert!(!cap.wants_prefix("token_refiner.blocks.0"));

        cap.all_blocks = true;
        assert!(cap.wants_prefix("blocks.0"));
        assert!(cap.wants_prefix("blocks.1"));
        assert!(cap.wants_prefix("blocks.49"));
        assert!(!cap.wants_prefix("token_refiner.blocks.0"));
    }
}
