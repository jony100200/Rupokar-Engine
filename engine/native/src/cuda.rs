//! Optional Linux CUDA packed + transformer backend with tiered VRAM/host weight cache and async stream execution.
//! Context, stream, and caches are thread-local. CUDA status checked on every call. No CPU fallback.
use crate::{
    checkpoint::{self, Checkpoint, Error},
    cuda_ops,
    device_budget::DeviceBudget,
    packed_gpu::{self, CachedHostTile, PackedBackend, PackedPlan, PackedTileKey},
};
use std::{
    cell::Cell,
    collections::HashMap,
    ffi::{c_void, CString},
    marker::PhantomData,
    path::Path,
    ptr,
    rc::Rc,
    thread::ThreadId,
};
type Handle = *mut c_void;
#[cfg_attr(windows, link(name = "nvcuda", kind = "raw-dylib"))]
#[cfg_attr(not(windows), link(name = "cuda"))]
extern "C" {
    fn cuInit(flags: u32) -> i32;
    fn cuDeviceGet(dev: *mut i32, ordinal: i32) -> i32;
    fn cuDevicePrimaryCtxRetain(ctx: *mut Handle, dev: i32) -> i32;
    fn cuCtxSetCurrent(ctx: Handle) -> i32;
    fn cuDevicePrimaryCtxRelease_v2(dev: i32) -> i32;
    fn cuModuleLoadData(m: *mut Handle, data: *const c_void) -> i32;
    fn cuModuleGetFunction(f: *mut Handle, m: Handle, name: *const i8) -> i32;
    fn cuModuleUnload(m: Handle) -> i32;
    fn cuMemAlloc_v2(p: *mut u64, n: usize) -> i32;
    fn cuMemFree_v2(p: u64) -> i32;
    fn cuMemcpyHtoD_v2(p: u64, h: *const c_void, n: usize) -> i32;
    fn cuMemcpyDtoH_v2(h: *mut c_void, p: u64, n: usize) -> i32;
    fn cuMemcpyHtoDAsync_v2(p: u64, h: *const c_void, n: usize, stream: Handle) -> i32;
    fn cuMemcpyDtoHAsync_v2(h: *mut c_void, p: u64, n: usize, stream: Handle) -> i32;
    fn cuStreamCreate(s: *mut Handle, flags: u32) -> i32;
    fn cuStreamDestroy_v2(s: Handle) -> i32;
    fn cuStreamSynchronize(s: Handle) -> i32;
    fn cuLaunchKernel(
        f: Handle,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shared: u32,
        stream: Handle,
        args: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> i32;
}

fn status(v: i32) -> Result<(), Error> {
    if v == 0 {
        Ok(())
    } else {
        eprintln!("CUDA status {v}");
        Err(Error::Invalid("CUDA driver failure"))
    }
}
// The backend is thread-affine. Count every Buffer, including scope-owned fallbacks.
thread_local! {
    static DEVICE_BUDGET: Cell<DeviceBudget> = const { Cell::new(DeviceBudget::new(usize::MAX)) };
}
fn account(f: impl FnOnce(&mut DeviceBudget)) {
    DEVICE_BUDGET.with(|cell| {
        let mut b = cell.get();
        f(&mut b);
        cell.set(b);
    });
}
pub(crate) struct Buffer {
    pub(crate) ptr: u64,
    pub(crate) cap: usize,
    _thread: PhantomData<Rc<()>>,
}
impl Buffer {
    pub(crate) fn new() -> Self {
        Self { ptr: 0, cap: 0, _thread: PhantomData }
    }
    pub(crate) fn ensure(&mut self, n: usize) -> Result<(), Error> {
        if n <= self.cap {
            return Ok(());
        }
        DEVICE_BUDGET.with(|b| b.get().admit(self.cap, n))?;
        if self.ptr != 0 {
            status(unsafe { cuMemFree_v2(self.ptr) })?;
            account(|b| b.released(self.cap));
            self.ptr = 0;
            self.cap = 0;
        }
        if n == 0 {
            return Ok(());
        }
        let mut ptr = 0;
        status(unsafe { cuMemAlloc_v2(&mut ptr, n) })?;
        self.ptr = ptr;
        self.cap = n;
        account(|b| b.allocated(n));
        Ok(())
    }
    pub(crate) fn put_sync<T>(&self, x: &[T]) -> Result<(), Error> {
        let n = std::mem::size_of_val(x);
        if n > self.cap {
            return Err(Error::Budget);
        }
        if n == 0 {
            return Ok(());
        }
        status(unsafe { cuMemcpyHtoD_v2(self.ptr, x.as_ptr().cast(), n) })
    }
    fn put_async<T>(&self, x: &[T], stream: Handle) -> Result<(), Error> {
        let n = std::mem::size_of_val(x);
        if n > self.cap {
            return Err(Error::Budget);
        }
        status(unsafe { cuMemcpyHtoDAsync_v2(self.ptr, x.as_ptr().cast(), n, stream) })
    }
}
impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ptr != 0 && unsafe { cuMemFree_v2(self.ptr) } == 0 {
            account(|b| b.released(self.cap));
        }
    }
}
struct Kernel {
    module: Handle,
    fun: Handle,
}
impl Drop for Kernel {
    fn drop(&mut self) {
        unsafe {
            cuModuleUnload(self.module);
        }
    }
}
struct Stream(Handle);
impl Drop for Stream {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                cuStreamDestroy_v2(self.0);
            }
        }
    }
}
pub(crate) struct SyncOnDrop(Handle, bool);
impl SyncOnDrop {
    pub(crate) fn disarm(&mut self) {
        self.1 = false;
    }
}
impl Drop for SyncOnDrop {
    fn drop(&mut self) {
        if self.1 && !self.0.is_null() {
            unsafe {
                let _ = cuStreamSynchronize(self.0);
            }
        }
    }
}
struct CachedVramTile {
    w: Buffer,
    s: Buffer,
}
impl CachedVramTile {
    fn bytes(&self) -> usize {
        self.w.cap + self.s.cap
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RawTensorKey {
    checkpoint_id: u64,
    offset: u64,
    len: usize,
    converted_f32: bool,
}
struct OpsKernels {
    rmsnorm_modulate: Handle,
    convrot_quant: Handle,
    scale_dots: Handle,
    qk_norm_rope: Handle,
    mh_attention: Handle,
    mh_attention_f32: Handle,
    mh_attention_flash: Handle,
    swiglu: Handle,
    gated_add: Handle,
    dense_gemm: Handle,
    w8_gemm: Handle,
    video_qkv_reorder: Handle,
    layernorm: Handle,
    module: Handle,
}
impl Drop for OpsKernels {
    fn drop(&mut self) {
        unsafe {
            cuModuleUnload(self.module);
        }
    }
}
fn load_fn(module: Handle, name: &str) -> Result<Handle, Error> {
    let cname = CString::new(name).map_err(|_| Error::Invalid("invalid kernel name"))?;
    let mut f = ptr::null_mut();
    status(unsafe { cuModuleGetFunction(&mut f, module, cname.as_ptr()) })?;
    Ok(f)
}
impl OpsKernels {
    fn compile() -> Result<Self, Error> {
        let ptx = CString::new(cuda_ops::ptx()).map_err(|_| Error::Invalid("invalid cuda_ops PTX"))?;
        let mut module = ptr::null_mut();
        status(unsafe { cuModuleLoadData(&mut module, ptx.as_ptr().cast()) })?;
        let res = (|| {
            Ok(Self {
                rmsnorm_modulate: load_fn(module, "rupokar_rmsnorm_modulate")?,
                convrot_quant: load_fn(module, "rupokar_convrot_quant")?,
                scale_dots: load_fn(module, "rupokar_scale_dots")?,
                qk_norm_rope: load_fn(module, "rupokar_qk_norm_rope")?,
                mh_attention: load_fn(module, "rupokar_mh_attention")?,
                mh_attention_f32: load_fn(module, "rupokar_mh_attention_f32")?,
                mh_attention_flash: load_fn(module, "rupokar_mh_attention_flash")?,
                swiglu: load_fn(module, "rupokar_swiglu")?,
                gated_add: load_fn(module, "rupokar_gated_add")?,
                dense_gemm: load_fn(module, "rupokar_dense_gemm")?,
                w8_gemm: load_fn(module, "rupokar_w8_gemm")?,
                video_qkv_reorder: load_fn(module, "rupokar_video_qkv_reorder")?,
                layernorm: load_fn(module, "rupokar_layernorm")?,
                module,
            })
        })();
        if res.is_err() {
            unsafe {
                cuModuleUnload(module);
            }
        }
        res
    }
}
struct Primary {
    i: i32,
    ctx: Handle,
}
impl Drop for Primary {
    fn drop(&mut self) {
        unsafe {
            cuCtxSetCurrent(ptr::null_mut());
            cuDevicePrimaryCtxRelease_v2(self.i);
        }
    }
}
pub struct Cuda {
    kernels: Vec<Kernel>,
    kernels16: Vec<Kernel>,
    kernels32: Vec<Kernel>,
    ops: OpsKernels,
    pub(crate) w: Buffer,
    s: Buffer,
    a: Buffer,
    lut: Buffer,
    y: Buffer,
    vram_cache: HashMap<PackedTileKey, CachedVramTile>,
    host_cache: HashMap<PackedTileKey, CachedHostTile>,
    host_scratch: CachedHostTile,
    raw_vram_cache: HashMap<RawTensorKey, Buffer>,
    lut_vram_cache: HashMap<[u8; 32], Buffer>,
    last_lut: Option<Box<[[i8; 64]; 256]>>,
    stream: Stream,
    pub(crate) budget: usize,
    vram_cache_budget: usize,
    vram_cache_used: usize,
    host_cache_budget: usize,
    host_cache_used: usize,
    arena_bytes: usize,
    pub fast_attention: bool,
    owner: ThreadId,
    pub launches: usize,
    pub uploaded_weight_bytes: u64,
    pub peak_device_bytes: usize,
    pub vram_cache_hits: usize,
    pub host_cache_hits: usize,
    pub cache_misses: usize,
    // Last field releases context after kernels, stream, and all device buffers drop.
    _ctx: Primary,
}
impl Drop for Cuda {
    fn drop(&mut self) {
        // Bind context and drain any queued stream work before freeing device buffers and modules.
        unsafe {
            let _ = cuCtxSetCurrent(self._ctx.ctx);
            if !self.stream.0.is_null() {
                let _ = cuStreamSynchronize(self.stream.0);
            }
        }
    }
}
impl Cuda {
    /// Set the engine Buffer limit before opening a context on this thread.
    pub fn set_device_buffer_limit(limit: usize) -> Result<(), Error> {
        DEVICE_BUDGET.with(|cell| {
            if limit == 0 || cell.get().live != 0 {
                return Err(Error::Budget);
            }
            cell.set(DeviceBudget::new(limit));
            Ok(())
        })
    }
    pub fn device_buffer_stats() -> (usize, usize, usize) {
        DEVICE_BUDGET.with(|cell| {
            let b = cell.get();
            (b.live, b.peak, b.limit)
        })
    }
    pub fn reset_device_buffer_peak() {
        account(|b| b.peak = b.live);
    }
    pub fn new(dir: &Path, budget: usize) -> Result<Self, Error> {
        Self::with_cache(dir, budget, 0, 0)
    }
    pub fn with_cache(
        _dir: &Path,
        staging_budget: usize,
        vram_cache_budget: usize,
        host_cache_budget: usize,
    ) -> Result<Self, Error> {
        if staging_budget == 0 {
            return Err(Error::Budget);
        }
        let mut dev = 0;
        let mut ctx = ptr::null_mut();
        // SAFETY: valid output addresses; primary context is retained for the lifetime of Self.
        unsafe {
            status(cuInit(0))?;
            status(cuDeviceGet(&mut dev, 0))?;
            status(cuDevicePrimaryCtxRetain(&mut ctx, dev))?;
        }
        let primary = Primary { i: dev, ctx };
        status(unsafe { cuCtxSetCurrent(ctx) })?;
        let mut stream = ptr::null_mut();
        status(unsafe { cuStreamCreate(&mut stream, 0) })?;
        let stream = Stream(stream);
        let mut kernels = Vec::with_capacity(4);
        let mut kernels16 = Vec::with_capacity(4);
        let mut kernels32 = Vec::with_capacity(4);
        let name = CString::new("rupokar_packed_dot_batch").unwrap();
        let name16 = CString::new("rupokar_packed_dot_batch16").unwrap();
        let name32 = CString::new("rupokar_packed_dot_batch32").unwrap();
        for bits in [4, 6] {
            for group in [16, 32] {
                let ptx = CString::new(packed_gpu::ptx_batch(bits, group)?)
                    .map_err(|_| Error::Invalid("invalid batched PTX"))?;
                let mut module = ptr::null_mut();
                status(unsafe { cuModuleLoadData(&mut module, ptx.as_ptr().cast()) })?;
                let mut k = Kernel { module, fun: ptr::null_mut() };
                status(unsafe { cuModuleGetFunction(&mut k.fun, module, name.as_ptr()) })?;
                kernels.push(k);

                let ptx16 = CString::new(packed_gpu::ptx_batch16(bits, group)?)
                    .map_err(|_| Error::Invalid("invalid batched16 PTX"))?;
                let mut m16 = ptr::null_mut();
                status(unsafe { cuModuleLoadData(&mut m16, ptx16.as_ptr().cast()) })?;
                let mut k16 = Kernel { module: m16, fun: ptr::null_mut() };
                status(unsafe { cuModuleGetFunction(&mut k16.fun, m16, name16.as_ptr()) })?;
                kernels16.push(k16);

                let ptx32 = CString::new(packed_gpu::ptx_batch32(bits, group)?)
                    .map_err(|_| Error::Invalid("invalid batched32 PTX"))?;
                let mut m32 = ptr::null_mut();
                status(unsafe { cuModuleLoadData(&mut m32, ptx32.as_ptr().cast()) })?;
                let mut k32 = Kernel { module: m32, fun: ptr::null_mut() };
                status(unsafe { cuModuleGetFunction(&mut k32.fun, m32, name32.as_ptr()) })?;
                kernels32.push(k32);
            }
        }
        let ops = OpsKernels::compile()?;
        Ok(Self {
            kernels,
            kernels16,
            kernels32,
            ops,
            w: Buffer::new(),
            s: Buffer::new(),
            a: Buffer::new(),
            lut: Buffer::new(),
            y: Buffer::new(),
            vram_cache: HashMap::new(),
            host_cache: HashMap::new(),
            host_scratch: CachedHostTile::default(),
            raw_vram_cache: HashMap::new(),
            lut_vram_cache: HashMap::new(),
            last_lut: None,
            stream,
            budget: staging_budget,
            vram_cache_budget,
            vram_cache_used: 0,
            host_cache_budget,
            host_cache_used: 0,
            arena_bytes: 0,
            fast_attention: false,
            owner: std::thread::current().id(),
            launches: 0,
            uploaded_weight_bytes: 0,
            peak_device_bytes: 0,
            vram_cache_hits: 0,
            host_cache_hits: 0,
            cache_misses: 0,
            _ctx: primary,
        })
    }
    pub fn set_fast_attention(&mut self, enabled: bool) {
        self.fast_attention = enabled;
    }
    pub fn vram_cache_budget(&self) -> usize {
        self.vram_cache_budget
    }
    pub fn allocated_bytes(&self) -> usize {
        self.w.cap + self.s.cap + self.a.cap + self.lut.cap + self.y.cap + self.vram_cache_used + self.arena_bytes
    }
    pub(crate) fn set_arena_bytes(&mut self, bytes: usize) {
        self.arena_bytes = bytes;
        self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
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
    fn stage_weights(&mut self, w: &[u8], s: &[u8], a_bytes: usize, y_bytes: usize) -> Result<(u64, u64), Error> {
        self.check_staging(w.len(), s.len(), a_bytes, y_bytes)?;
        self.w.ensure(w.len())?;
        self.s.ensure(s.len())?;
        self.w.put_async(w, self.stream.0)?;
        self.s.put_async(s, self.stream.0)?;
        self.uploaded_weight_bytes += (w.len() + s.len()) as u64;
        Ok((self.w.ptr, self.s.ptr))
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch_batch(
        &mut self,
        p: PackedPlan,
        dw_in: u64,
        ds_in: u64,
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
            self.lut.put_async(lut.as_flattened(), self.stream.0)?;
        }
        self.a.put_async(a, self.stream.0)?;
        let i = usize::from(p.bits == 6) * 2 + usize::from(p.group == 32);
        let (fun, tile_tok) = if tokens > 16 {
            (self.kernels32[i].fun, 32u32)
        } else if tokens > 4 {
            (self.kernels16[i].fun, 16u32)
        } else {
            (self.kernels[i].fun, 4u32)
        };
        let (mut dw, mut ds, mut da, mut dl, mut dy, mut rows, mut cols, mut tok) =
            (dw_in, ds_in, self.a.ptr, self.lut.ptr, self.y.ptr, p.rows, p.cols, tokens);
        let mut args = [
            (&mut dw as *mut u64).cast(),
            (&mut ds as *mut u64).cast(),
            (&mut da as *mut u64).cast(),
            (&mut dl as *mut u64).cast(),
            (&mut dy as *mut u64).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
        ];
        // SAFETY: validated shapes, matching batched PTX ABI, stream-ordered H2D/launch/D2H, synchronized below.
        unsafe {
            status(cuLaunchKernel(
                fun,
                p.rows.div_ceil(128),
                tok.div_ceil(tile_tok),
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            ))?;
            status(cuMemcpyDtoHAsync_v2(out.as_mut_ptr().cast(), self.y.ptr, y_bytes, self.stream.0))?;
            status(cuStreamSynchronize(self.stream.0))?;
        }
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
            return Err(Error::Invalid("CUDA context thread mismatch"));
        }
        status(unsafe { cuCtxSetCurrent(self._ctx.ctx) })?;
        let k = p.cols as usize;
        let n = p.rows as usize;
        if k == 0 || n == 0 || a.is_empty() || !a.len().is_multiple_of(k) {
            return Err(Error::Invalid("CUDA batch shape"));
        }
        let tokens = a.len() / k;
        if tokens.checked_mul(n) != Some(out.len()) || tokens > u32::MAX as usize {
            return Err(Error::Invalid("CUDA batch shape"));
        }
        p.validate(w, s, &a[..k], lut.as_flattened())?;
        let a_bytes = a.len();
        let y_bytes = out.len().checked_mul(4).ok_or(Error::Budget)?;
        let mut guard = SyncOnDrop(self.stream.0, true);
        let (dw, ds) = self.stage_weights(w, s, a_bytes, y_bytes)?;
        self.dispatch_batch(p, dw, ds, a, lut, out, tokens as u32)?;
        guard.disarm();
        Ok(())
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
            return Err(Error::Invalid("CUDA context thread mismatch"));
        }
        status(unsafe { cuCtxSetCurrent(self._ctx.ctx) })?;
        if (key.rows, key.cols, key.bits, key.group) != (p.rows, p.cols, p.bits, p.group) {
            return Err(Error::Invalid("CUDA resident key mismatch"));
        }
        let k = p.cols as usize;
        let n = p.rows as usize;
        if k == 0 || n == 0 || a.is_empty() || !a.len().is_multiple_of(k) {
            return Err(Error::Invalid("CUDA batch shape"));
        }
        let tokens = a.len() / k;
        if tokens.checked_mul(n) != Some(out.len()) || tokens > u32::MAX as usize {
            return Err(Error::Invalid("CUDA batch shape"));
        }
        let a_bytes = a.len();
        let y_bytes = out.len().checked_mul(4).ok_or(Error::Budget)?;
        let mut guard = SyncOnDrop(self.stream.0, true);
        let (dw, ds) = if let Some(entry) = self.vram_cache.get(&key) {
            self.check_staging(0, 0, a_bytes, y_bytes)?;
            self.vram_cache_hits += 1;
            (entry.w.ptr, entry.s.ptr)
        } else if self.host_cache.contains_key(&key) {
            self.check_staging(p.weight_bytes, p.scale_bytes, a_bytes, y_bytes)?;
            self.w.ensure(p.weight_bytes)?;
            self.s.ensure(p.scale_bytes)?;
            {
                let entry = self.host_cache.get(&key).unwrap();
                self.w.put_async(&entry.w, self.stream.0)?;
                self.s.put_async(&entry.s, self.stream.0)?;
                self.uploaded_weight_bytes += (entry.w.len() + entry.s.len()) as u64;
            }
            self.host_cache_hits += 1;
            (self.w.ptr, self.s.ptr)
        } else {
            let (Some(w), Some(s)) = (w, s) else {
                return Err(Error::Invalid("missing uncached CUDA packed tile"));
            };
            p.validate(w, s, &a[..k], lut.as_flattened())?;
            let tile_bytes = w.len().checked_add(s.len()).ok_or(Error::Budget)?;
            self.cache_misses += 1;
            if tile_bytes <= self.vram_cache_budget.saturating_sub(self.vram_cache_used) {
                self.check_staging(0, 0, a_bytes, y_bytes)?;
                let mut cw = Buffer::new();
                let mut cs = Buffer::new();
                cw.ensure(w.len())?;
                cs.ensure(s.len())?;
                cw.put_async(w, self.stream.0)?;
                cs.put_async(s, self.stream.0)?;
                let (dw, ds) = (cw.ptr, cs.ptr);
                self.uploaded_weight_bytes += tile_bytes as u64;
                if let Some(prev) = self.vram_cache.insert(key, CachedVramTile { w: cw, s: cs }) {
                    self.vram_cache_used = self.vram_cache_used.saturating_sub(prev.bytes());
                }
                self.vram_cache_used += tile_bytes;
                (dw, ds)
            } else {
                let (dw, ds) = self.stage_weights(w, s, a_bytes, y_bytes)?;
                if tile_bytes <= self.host_cache_budget.saturating_sub(self.host_cache_used) {
                    let tile = CachedHostTile { w: w.to_vec(), s: s.to_vec() };
                    let capacity = tile.bytes();
                    if capacity <= self.host_cache_budget.saturating_sub(self.host_cache_used) {
                        self.host_cache.insert(key, tile);
                        self.host_cache_used += capacity;
                    }
                }
                (dw, ds)
            }
        };
        self.dispatch_batch(p, dw, ds, a, lut, out, tokens as u32)?;
        guard.disarm();
        Ok(())
    }

    pub(crate) fn bind(&self) -> Result<SyncOnDrop, Error> {
        if std::thread::current().id() != self.owner {
            return Err(Error::Invalid("CUDA context thread mismatch"));
        }
        status(unsafe { cuCtxSetCurrent(self._ctx.ctx) })?;
        Ok(SyncOnDrop(self.stream.0, true))
    }
    pub(crate) fn sync_stream(&self) -> Result<(), Error> {
        status(unsafe { cuStreamSynchronize(self.stream.0) })
    }
    pub(crate) fn read_device_slice<T>(&self, ptr: u64, dst: &mut [T]) -> Result<(), Error> {
        self.sync_stream()?;
        let n = std::mem::size_of_val(dst);
        if n == 0 {
            return Ok(());
        }
        status(unsafe { cuMemcpyDtoH_v2(dst.as_mut_ptr().cast(), ptr, n) })
    }
    pub(crate) fn ensure_checkpoint_bytes(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        fallback: &mut Buffer,
    ) -> Result<u64, Error> {
        let info = c.tensors().get(name).ok_or(Error::Missing)?;
        let len = usize::try_from(info.bytes()).map_err(|_| Error::Budget)?;
        let offset = c.tensor_file_offset(name)?;
        let key = RawTensorKey { checkpoint_id: c.instance_id(), offset, len, converted_f32: false };
        if let Some(buf) = self.raw_vram_cache.get(&key) {
            self.vram_cache_hits += 1;
            return Ok(buf.ptr);
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(len).map_err(|_| Error::Budget)?;
        raw.resize(len, 0);
        c.read_range_cached(name, 0, &mut raw)?;
        self.cache_raw_bytes(key, &raw, fallback)
    }
    pub(crate) fn ensure_checkpoint_f32(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        expected_elems: usize,
        fallback: &mut Buffer,
    ) -> Result<u64, Error> {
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
        if let Some(buf) = self.raw_vram_cache.get(&key) {
            self.vram_cache_hits += 1;
            return Ok(buf.ptr);
        }
        let vals = c.read_f32(name, (expected_elems * 8).max(1024 * 1024))?;
        if vals.len() != expected_elems {
            return Err(Error::Invalid("unexpected F32 converted length"));
        }
        let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.cache_raw_bytes(key, &raw, fallback)
    }
    fn cache_raw_bytes(&mut self, key: RawTensorKey, raw: &[u8], fallback: &mut Buffer) -> Result<u64, Error> {
        let len = raw.len();
        self.cache_misses += 1;
        if len <= self.vram_cache_budget.saturating_sub(self.vram_cache_used) {
            let mut buf = Buffer::new();
            buf.ensure(len)?;
            buf.put_sync(raw)?;
            let ptr = buf.ptr;
            self.raw_vram_cache.insert(key, buf);
            self.vram_cache_used += len;
            self.uploaded_weight_bytes += len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(ptr)
        } else {
            if len > self.budget {
                return Err(Error::Budget);
            }
            fallback.ensure(len)?;
            fallback.put_sync(raw)?;
            self.uploaded_weight_bytes += len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(fallback.ptr)
        }
    }
    pub(crate) fn ensure_raw_range(
        &mut self,
        c: &mut Checkpoint,
        name: &str,
        key: RawTensorKeyRange,
        fallback: &mut Buffer,
    ) -> Result<u64, Error> {
        let rkey = RawTensorKey {
            checkpoint_id: c.instance_id(),
            offset: key.file_offset,
            len: key.len,
            converted_f32: false,
        };
        if let Some(buf) = self.raw_vram_cache.get(&rkey) {
            self.vram_cache_hits += 1;
            return Ok(buf.ptr);
        }
        let mut raw = Vec::new();
        raw.try_reserve_exact(key.len).map_err(|_| Error::Budget)?;
        raw.resize(key.len, 0);
        c.read_range_cached(name, key.tensor_offset, &mut raw)?;
        self.cache_misses += 1;
        if key.len <= self.vram_cache_budget.saturating_sub(self.vram_cache_used) {
            let mut buf = Buffer::new();
            buf.ensure(key.len)?;
            buf.put_sync(&raw)?;
            let ptr = buf.ptr;
            self.raw_vram_cache.insert(rkey, buf);
            self.vram_cache_used += key.len;
            self.uploaded_weight_bytes += key.len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(ptr)
        } else {
            if key.len > self.budget {
                return Err(Error::Budget);
            }
            fallback.ensure(key.len)?;
            fallback.put_sync(&raw)?;
            self.uploaded_weight_bytes += key.len as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(fallback.ptr)
        }
    }
    pub(crate) fn ensure_lut(&mut self, lut: &[[i8; 64]; 256]) -> Result<u64, Error> {
        let bytes = lut.as_flattened();
        let raw: Vec<u8> = bytes.iter().map(|&v| v as u8).collect();
        let hash = checkpoint::sha256(&raw);
        if let Some(buf) = self.lut_vram_cache.get(&hash) {
            return Ok(buf.ptr);
        }
        let n = 16384usize;
        if n <= self.vram_cache_budget.saturating_sub(self.vram_cache_used) {
            let mut buf = Buffer::new();
            buf.ensure(n)?;
            buf.put_sync(&raw)?;
            let ptr = buf.ptr;
            self.lut_vram_cache.insert(hash, buf);
            self.vram_cache_used += n;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            Ok(ptr)
        } else {
            self.lut.ensure(n)?;
            self.lut.put_async(bytes, self.stream.0)?;
            Ok(self.lut.ptr)
        }
    }
    pub(crate) fn ensure_packed_tile_ptrs(
        &mut self,
        c: &mut Checkpoint,
        weight: (&str, u64),
        scale: (&str, u64),
        key: PackedTileKey,
        p: PackedPlan,
    ) -> Result<(u64, u64), Error> {
        let (qname, w_off) = weight;
        let (sname, s_off) = scale;
        if let Some(entry) = self.vram_cache.get(&key) {
            self.vram_cache_hits += 1;
            return Ok((entry.w.ptr, entry.s.ptr));
        }
        if let Some(entry) = self.host_cache.get(&key) {
            self.check_staging(p.weight_bytes, p.scale_bytes, 0, 0)?;
            self.w.ensure(p.weight_bytes)?;
            self.s.ensure(p.scale_bytes)?;
            self.w.put_async(&entry.w, self.stream.0)?;
            self.s.put_async(&entry.s, self.stream.0)?;
            self.uploaded_weight_bytes += (entry.w.len() + entry.s.len()) as u64;
            self.host_cache_hits += 1;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            return Ok((self.w.ptr, self.s.ptr));
        }
        let tile_bytes = p.weight_bytes.checked_add(p.scale_bytes).ok_or(Error::Budget)?;
        let keep_vram = tile_bytes <= self.vram_cache_budget.saturating_sub(self.vram_cache_used);
        let keep_host = !keep_vram && tile_bytes <= self.host_cache_budget.saturating_sub(self.host_cache_used);
        if !keep_vram {
            self.check_staging(p.weight_bytes, p.scale_bytes, 0, 0)?;
        }
        let mut tile = if keep_host { CachedHostTile::default() } else { std::mem::take(&mut self.host_scratch) };
        tile.resize(p)?;
        let (w, s) = (&mut tile.w, &mut tile.s);
        c.read_range(qname, w_off, w)?;
        c.read_range(sname, s_off, s)?;
        if s.iter().any(|&v| v >= 127 && v != 128) {
            return Err(Error::Invalid("unsupported packed layout"));
        }
        self.cache_misses += 1;
        if keep_vram {
            let mut cw = Buffer::new();
            let mut cs = Buffer::new();
            cw.ensure(w.len())?;
            cs.ensure(s.len())?;
            cw.put_sync(w)?;
            cs.put_sync(s)?;
            let ptrs = (cw.ptr, cs.ptr);
            self.uploaded_weight_bytes += tile_bytes as u64;
            if let Some(prev) = self.vram_cache.insert(key, CachedVramTile { w: cw, s: cs }) {
                self.vram_cache_used = self.vram_cache_used.saturating_sub(prev.bytes());
            }
            self.vram_cache_used += tile_bytes;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            self.host_scratch = tile;
            Ok(ptrs)
        } else {
            self.w.ensure(w.len())?;
            self.s.ensure(s.len())?;
            self.w.put_sync(w)?;
            self.s.put_sync(s)?;
            self.uploaded_weight_bytes += tile_bytes as u64;
            self.peak_device_bytes = self.peak_device_bytes.max(self.allocated_bytes());
            let capacity = tile.bytes();
            if keep_host && capacity <= self.host_cache_budget.saturating_sub(self.host_cache_used) {
                self.host_cache.insert(key, tile);
                self.host_cache_used += capacity;
            } else if !keep_host {
                self.host_scratch = tile;
            }
            Ok((self.w.ptr, self.s.ptr))
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_packed_dot_device(
        &mut self,
        p: PackedPlan,
        dw: u64,
        ds: u64,
        da: u64,
        dl: u64,
        dy: u64,
        tokens: u32,
    ) -> Result<(), Error> {
        let idx = usize::from(p.bits == 6) * 2 + usize::from(p.group == 32);
        let (fun, tile_tok) = if tokens > 16 {
            (self.kernels32[idx].fun, 32u32)
        } else if tokens > 4 {
            (self.kernels16[idx].fun, 16u32)
        } else {
            (self.kernels[idx].fun, 4u32)
        };
        let (mut dw, mut ds, mut da, mut dl, mut dy, mut rows, mut cols, mut tok) =
            (dw, ds, da, dl, dy, p.rows, p.cols, tokens);
        let mut args = [
            (&mut dw as *mut u64).cast(),
            (&mut ds as *mut u64).cast(),
            (&mut da as *mut u64).cast(),
            (&mut dl as *mut u64).cast(),
            (&mut dy as *mut u64).cast(),
            (&mut rows as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                fun,
                p.rows.div_ceil(128),
                tokens.div_ceil(tile_tok),
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_rmsnorm_modulate(
        &mut self,
        src: u64,
        dst: u64,
        weight: u64,
        modulation: u64,
        rows: u64,
        h: u32,
        chunk: u32,
        mode: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut src, mut dst, mut w, mut m, mut r, mut h, mut c, mut mode, mut eps) =
            (src, dst, weight, modulation, rows, h, chunk, mode, eps);
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut w as *mut u64).cast(),
            (&mut m as *mut u64).cast(),
            (&mut r as *mut u64).cast(),
            (&mut h as *mut u32).cast(),
            (&mut c as *mut u32).cast(),
            (&mut mode as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.rmsnorm_modulate,
                tokens,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    pub(crate) fn launch_convrot_quant(
        &mut self,
        src: u64,
        rot_tmp: u64,
        act_out: u64,
        scale_out: u64,
        cols: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut src, mut rot, mut act, mut sc, mut cols) = (src, rot_tmp, act_out, scale_out, cols);
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut rot as *mut u64).cast(),
            (&mut act as *mut u64).cast(),
            (&mut sc as *mut u64).cast(),
            (&mut cols as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.convrot_quant,
                tokens,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_scale_dots(
        &mut self,
        dots: u64,
        ch_scales: u64,
        act_scales: u64,
        out: u64,
        tile_rows: u32,
        base_row: u32,
        total_rows: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut dots, mut ch, mut asc, mut out, mut tr, mut br, mut tot, mut tok) =
            (dots, ch_scales, act_scales, out, tile_rows, base_row, total_rows, tokens);
        let mut args = [
            (&mut dots as *mut u64).cast(),
            (&mut ch as *mut u64).cast(),
            (&mut asc as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut tr as *mut u32).cast(),
            (&mut br as *mut u32).cast(),
            (&mut tot as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.scale_dots,
                tile_rows.div_ceil(256),
                tokens,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_qk_norm_rope(
        &mut self,
        qkv: u64,
        q_norm: u64,
        k_norm: u64,
        cos_sin: u64,
        heads: u32,
        head_dim: u32,
        rope_pairs: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut qkv, mut qn, mut kn, mut cs, mut heads, mut hd, mut rp, mut eps) =
            (qkv, q_norm, k_norm, cos_sin, heads, head_dim, rope_pairs, eps);
        let mut args = [
            (&mut qkv as *mut u64).cast(),
            (&mut qn as *mut u64).cast(),
            (&mut kn as *mut u64).cast(),
            (&mut cs as *mut u64).cast(),
            (&mut heads as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut rp as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.qk_norm_rope,
                heads * 2,
                tokens,
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    pub(crate) fn launch_mh_attention(
        &mut self,
        qkv: u64,
        out: u64,
        tokens: u32,
        heads: u32,
        head_dim: u32,
        scale: f64,
    ) -> Result<(), Error> {
        let (mut qkv, mut out, mut tok, mut heads, mut hd, mut sc) = (qkv, out, tokens, heads, head_dim, scale);
        let mut args = [
            (&mut qkv as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut tok as *mut u32).cast(),
            (&mut heads as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut sc as *mut f64).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.mh_attention,
                heads,
                tokens,
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    pub(crate) fn launch_mh_attention_f32(
        &mut self,
        qkv: u64,
        out: u64,
        tokens: u32,
        heads: u32,
        head_dim: u32,
        scale: f32,
    ) -> Result<(), Error> {
        let (mut qkv, mut out, mut tok, mut heads, mut hd, mut sc) = (qkv, out, tokens, heads, head_dim, scale);
        let mut args = [
            (&mut qkv as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut tok as *mut u32).cast(),
            (&mut heads as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
            (&mut sc as *mut f32).cast(),
        ];
        let (fun, grid_y, block_x) = if head_dim <= 128 {
            (self.ops.mh_attention_flash, tokens.div_ceil(16), 256)
        } else {
            (self.ops.mh_attention_f32, tokens, 128)
        };
        status(unsafe {
            cuLaunchKernel(fun, heads, grid_y, 1, block_x, 1, 1, 0, self.stream.0, args.as_mut_ptr(), ptr::null_mut())
        })?;
        self.launches += 1;
        Ok(())
    }
    pub(crate) fn launch_swiglu(&mut self, src: u64, dst: u64, ffn: u32, tokens: u32) -> Result<(), Error> {
        let (mut src, mut dst, mut ffn, mut tok) = (src, dst, ffn, tokens);
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut ffn as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.swiglu,
                (tokens * ffn).div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_gated_add(
        &mut self,
        hidden: u64,
        delta: u64,
        modulation: u64,
        rows: u64,
        h: u32,
        chunk: u32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut hid, mut del, mut m, mut r, mut h, mut c, mut tok) =
            (hidden, delta, modulation, rows, h, chunk, tokens);
        let mut args = [
            (&mut hid as *mut u64).cast(),
            (&mut del as *mut u64).cast(),
            (&mut m as *mut u64).cast(),
            (&mut r as *mut u64).cast(),
            (&mut h as *mut u32).cast(),
            (&mut c as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.gated_add,
                (tokens * h).div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_dense_gemm(
        &mut self,
        weights: u64,
        x: u64,
        bias: u64,
        out: u64,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        dtype: u32,
        out_stride: u32,
        base_row: u32,
    ) -> Result<(), Error> {
        let (mut w, mut x, mut b, mut out, mut tr, mut cols, mut tok, mut dt, mut os, mut br) =
            (weights, x, bias, out, tile_rows, cols, tokens, dtype, out_stride, base_row);
        let mut args = [
            (&mut w as *mut u64).cast(),
            (&mut x as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut tr as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
            (&mut dt as *mut u32).cast(),
            (&mut os as *mut u32).cast(),
            (&mut br as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.dense_gemm,
                tile_rows.div_ceil(128),
                tokens.div_ceil(4),
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_w8_gemm(
        &mut self,
        weights: u64,
        w_scales: u64,
        act: u64,
        act_scales: u64,
        bias: u64,
        out: u64,
        tile_rows: u32,
        cols: u32,
        tokens: u32,
        out_stride: u32,
        base_row: u32,
    ) -> Result<(), Error> {
        let (mut w, mut ws, mut a, mut asc, mut b, mut out, mut tr, mut cols, mut tok, mut os, mut br) =
            (weights, w_scales, act, act_scales, bias, out, tile_rows, cols, tokens, out_stride, base_row);
        let mut args = [
            (&mut w as *mut u64).cast(),
            (&mut ws as *mut u64).cast(),
            (&mut a as *mut u64).cast(),
            (&mut asc as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut out as *mut u64).cast(),
            (&mut tr as *mut u32).cast(),
            (&mut cols as *mut u32).cast(),
            (&mut tok as *mut u32).cast(),
            (&mut os as *mut u32).cast(),
            (&mut br as *mut u32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.w8_gemm,
                tile_rows.div_ceil(128),
                tokens.div_ceil(8),
                1,
                128,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    pub(crate) fn launch_video_qkv_reorder(
        &mut self,
        src: u64,
        dst: u64,
        tokens: u32,
        heads: u32,
        head_dim: u32,
    ) -> Result<(), Error> {
        let (mut src, mut dst, mut tok, mut heads, mut hd) = (src, dst, tokens, heads, head_dim);
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut tok as *mut u32).cast(),
            (&mut heads as *mut u32).cast(),
            (&mut hd as *mut u32).cast(),
        ];
        let total = tokens * 3 * heads * head_dim;
        status(unsafe {
            cuLaunchKernel(
                self.ops.video_qkv_reorder,
                total.div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_layernorm(
        &mut self,
        src: u64,
        dst: u64,
        weight: u64,
        bias: u64,
        h: u32,
        eps: f32,
        tokens: u32,
    ) -> Result<(), Error> {
        let (mut src, mut dst, mut w, mut b, mut h, mut eps) = (src, dst, weight, bias, h, eps);
        let mut args = [
            (&mut src as *mut u64).cast(),
            (&mut dst as *mut u64).cast(),
            (&mut w as *mut u64).cast(),
            (&mut b as *mut u64).cast(),
            (&mut h as *mut u32).cast(),
            (&mut eps as *mut f32).cast(),
        ];
        status(unsafe {
            cuLaunchKernel(
                self.ops.layernorm,
                tokens,
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream.0,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        })?;
        self.launches += 1;
        Ok(())
    }
    /// Drains the CUDA stream and drops all resident VRAM/host caches between pipeline stages.
    pub fn clear_caches(&mut self) -> Result<(), Error> {
        let _guard = self.bind()?;
        self.sync_stream()?;
        self.vram_cache.clear();
        self.host_cache.clear();
        self.host_scratch = CachedHostTile::default();
        self.raw_vram_cache.clear();
        self.lut_vram_cache.clear();
        self.last_lut = None;
        self.vram_cache_used = 0;
        self.host_cache_used = 0;
        self.w = Buffer::new();
        self.s = Buffer::new();
        self.a = Buffer::new();
        self.lut = Buffer::new();
        self.y = Buffer::new();
        let mut g = _guard;
        g.disarm();
        Ok(())
    }
}
pub(crate) struct RawTensorKeyRange {
    pub(crate) file_offset: u64,
    pub(crate) tensor_offset: u64,
    pub(crate) len: usize,
}
impl PackedBackend for Cuda {
    fn execute(
        &mut self,
        plan: PackedPlan,
        w: &[u8],
        s: &[u8],
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        Cuda::execute(self, plan, w, s, a, lut, out)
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
        Cuda::execute_resident_tile(self, key, plan, w, s, a, lut, out)
    }
}
#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    #[test]
    fn native_device_limit_rejects_growth_and_releases_buffers() {
        Cuda::set_device_buffer_limit(8192).unwrap();
        let cuda = Cuda::new(Path::new("."), 1024 * 1024).unwrap();
        let _guard = cuda.bind().unwrap();
        {
            let mut a = Buffer::new();
            let mut b = Buffer::new();
            a.ensure(4096).unwrap();
            a.put_sync(&[0x5au8; 4096]).unwrap();
            b.ensure(4096).unwrap();
            let ptr = a.ptr;
            assert!(matches!(a.ensure(4097), Err(Error::Budget)));
            assert_eq!((a.ptr, a.cap), (ptr, 4096));
            let mut data = [0u8; 4096];
            status(unsafe { cuMemcpyDtoH_v2(data.as_mut_ptr().cast(), a.ptr, data.len()) }).unwrap();
            assert_eq!(data, [0x5au8; 4096]);
            assert_eq!(Cuda::device_buffer_stats(), (8192, 8192, 8192));
            assert!(Cuda::set_device_buffer_limit(16384).is_err());
        }
        assert_eq!(Cuda::device_buffer_stats(), (0, 8192, 8192));
        Cuda::set_device_buffer_limit(usize::MAX).unwrap();
    }
    #[test]
    fn batched_variants_tails_tokens_and_tiered_cache() {
        let mut cuda = Cuda::new(Path::new("."), 64 * 1024 * 1024).unwrap();
        let cols = 256u32;
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                let mut lut = [[0i8; 64]; 256];
                for (r, table) in lut.iter_mut().enumerate().take(127).skip(1) {
                    for (j, cell) in table.iter_mut().enumerate().take(1 << bits) {
                        *cell = (((r * 17 + j * 13) % 127) as i8) - 63;
                    }
                }
                for rows in [1u32, 7, 128, 129, 255] {
                    let plan = PackedPlan::new(rows, cols, bits, group, 64 * 1024 * 1024).unwrap();
                    let w: Vec<u8> = (0..plan.weight_bytes).map(|i| (i * 73 + 19) as u8).collect();
                    let s: Vec<u8> = (0..plan.scale_bytes).map(|i| ((i * 29) % 126 + 1) as u8).collect();
                    for tokens in [1usize, 2, 3, 4, 5, 9, 16, 17, 33] {
                        let a: Vec<i8> = (0..tokens * cols as usize).map(|i| (((i * 41) % 125) as i8) - 62).collect();
                        let mut gpu = vec![0i32; tokens * rows as usize];
                        cuda.execute(plan, &w, &s, &a, &lut, &mut gpu).unwrap();
                        for (t, act) in a.chunks_exact(cols as usize).enumerate() {
                            let expected = packed_gpu::emulate(plan, &w, &s, act, lut.as_flattened()).unwrap();
                            assert_eq!(
                                &gpu[t * rows as usize..(t + 1) * rows as usize],
                                expected.as_slice(),
                                "mismatch bits={bits} group={group} rows={rows} tokens={tokens} token={t}"
                            );
                        }
                    }
                }
            }
        }
        // Tier-1 VRAM cache miss -> hit, Tier-2 Host spillover miss -> hit, and fail-closed budget enforcement.
        let plan = PackedPlan::new(7, cols, 6, 16, 64 * 1024 * 1024).unwrap();
        let w: Vec<u8> = (0..plan.weight_bytes).map(|i| (i * 59 + 3) as u8).collect();
        let s: Vec<u8> = (0..plan.scale_bytes).map(|i| ((i * 17) % 126 + 1) as u8).collect();
        let mut lut = [[0i8; 64]; 256];
        for (r, table) in lut.iter_mut().enumerate().take(127).skip(1) {
            for (j, cell) in table.iter_mut().enumerate() {
                *cell = (((r * 11 + j * 7) % 127) as i8) - 63;
            }
        }
        let a: Vec<i8> = (0..5 * cols as usize).map(|i| (((i * 31) % 125) as i8) - 62).collect();
        let key = PackedTileKey {
            checkpoint_id: 123456,
            weight_offset: 64,
            scale_offset: 4096,
            rows: plan.rows,
            cols: plan.cols,
            bits: plan.bits,
            group: plan.group,
        };
        let mut out_vram1 = vec![0i32; 5 * 7];
        let mut out_vram2 = vec![0i32; 5 * 7];
        let mut vram_cuda = Cuda::with_cache(Path::new("."), 1024 * 1024, 1024 * 1024, 0).unwrap();
        vram_cuda.execute_resident_tile(key, plan, Some(&w), Some(&s), &a, &lut, &mut out_vram1).unwrap();
        assert_eq!((vram_cuda.cache_misses, vram_cuda.vram_cache_hits), (1, 0));
        vram_cuda.reset_stats();
        assert!(vram_cuda.has_resident(&key));
        vram_cuda.execute_resident_tile(key, plan, None, None, &a, &lut, &mut out_vram2).unwrap();
        assert_eq!((vram_cuda.vram_cache_hits, vram_cuda.uploaded_weight_bytes), (1, 0));
        assert_eq!(out_vram1, out_vram2);

        let mut host_cuda = Cuda::with_cache(Path::new("."), 1024 * 1024, 0, 1024 * 1024).unwrap();
        let mut out_host1 = vec![0i32; 5 * 7];
        let mut out_host2 = vec![0i32; 5 * 7];
        host_cuda.execute_resident_tile(key, plan, Some(&w), Some(&s), &a, &lut, &mut out_host1).unwrap();
        assert_eq!((host_cuda.cache_misses, host_cuda.host_cache_hits), (1, 0));
        assert!(host_cuda.has_resident(&key));
        host_cuda.execute_resident_tile(key, plan, None, None, &a, &lut, &mut out_host2).unwrap();
        assert_eq!(host_cuda.host_cache_hits, 1);
        assert_eq!(out_vram1, out_host1);
        assert_eq!(out_vram1, out_host2);

        let mut tiny = Cuda::with_cache(Path::new("."), 8192, 0, 0).unwrap();
        assert!(matches!(
            tiny.execute_resident_tile(key, plan, Some(&w), Some(&s), &a, &lut, &mut out_host2),
            Err(Error::Budget)
        ));
    }
    #[test]
    fn dense_accumulation_modes_and_residual_rounding_are_exact() {
        let mut cuda = Cuda::new(Path::new("."), 1024 * 1024).unwrap();
        let _guard = cuda.bind().unwrap();
        // Cancellation makes FP32 and FP64 accumulation observably different.
        let x = [16_777_216f32, 1., -16_777_216., 0.5, -0.25, 0.75, -2., 1.];
        let w = [1f32; 8];
        let bias = [0.125f32];
        let (mut dx, mut dw, mut db, mut dy) = (Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new());
        dx.ensure(32).unwrap();
        dw.ensure(32).unwrap();
        db.ensure(4).unwrap();
        dy.ensure(4).unwrap();
        dx.put_sync(&x).unwrap();
        dw.put_sync(&w).unwrap();
        db.put_sync(&bias).unwrap();
        let fp32 = x.iter().zip(w).map(|(&a, b)| a * b).sum::<f32>() + bias[0];
        let fp64 = x.iter().zip(w).map(|(&a, b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32 + bias[0];
        assert_ne!(fp32, fp64);
        for (mode, expected) in [(0, fp64), (4, fp32)] {
            cuda.launch_dense_gemm(dw.ptr, dx.ptr, db.ptr, dy.ptr, 1, 8, 1, mode, 1, 0).unwrap();
            let mut got = [0f32];
            cuda.read_device_slice(dy.ptr, &mut got).unwrap();
            assert_eq!(got[0].to_bits(), expected.to_bits());
        }
        // FMA cancellation: two-rounding reference yields zero, fused yields nonzero.
        let a = 1.0f32 + f32::EPSILON;
        let b = 1.0f32 - f32::EPSILON;
        let start = -1.0f32;
        assert_ne!(a.mul_add(b, start), start + a * b);
        let (mut dh, mut dd, mut dm, mut dr) = (Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new());
        for buf in [&mut dh, &mut dd, &mut dm, &mut dr] {
            buf.ensure(4).unwrap();
        }
        dh.put_sync(&[start]).unwrap();
        dd.put_sync(&[a]).unwrap();
        dm.put_sync(&[b]).unwrap();
        dr.put_sync(&[0u32]).unwrap();
        cuda.launch_gated_add(dh.ptr, dd.ptr, dm.ptr, dr.ptr, 1, 0, 1).unwrap();
        let mut got = [0f32];
        cuda.read_device_slice(dh.ptr, &mut got).unwrap();
        assert_eq!(got[0].to_bits(), (start + a * b).to_bits());
    }
    #[test]
    fn cuda_ops_kernels_match_cpu_oracles() {
        let mut cuda = Cuda::new(Path::new("."), 64 * 1024 * 1024).unwrap();
        let _guard = cuda.bind().unwrap();

        // 1. RMSNorm + AdaLN modulation parity vs CPU h3_block semantics
        let (tokens, h) = (5usize, 512usize);
        let x: Vec<f32> = (0..tokens * h).map(|i| ((i * 31) % 97) as f32 / 32.0 - 1.5).collect();
        let w: Vec<f32> = (0..h).map(|i| 0.5 + (i % 19) as f32 / 38.0).collect();
        let modulation: Vec<f32> = (0..12 * h).map(|i| ((i * 17) % 53) as f32 / 64.0 - 0.4).collect();
        let rows_u32 = [0u32, 1, 0, 1, 0];
        let mut dx = Buffer::new();
        let mut dy = Buffer::new();
        let mut dw = Buffer::new();
        let mut dm = Buffer::new();
        let mut dr = Buffer::new();
        dx.ensure(x.len() * 4).unwrap();
        dy.ensure(x.len() * 4).unwrap();
        dw.ensure(w.len() * 4).unwrap();
        dm.ensure(modulation.len() * 4).unwrap();
        dr.ensure(rows_u32.len() * 4).unwrap();
        dx.put_sync(&x).unwrap();
        dw.put_sync(&w).unwrap();
        dm.put_sync(&modulation).unwrap();
        dr.put_sync(&rows_u32).unwrap();
        cuda.launch_rmsnorm_modulate(dx.ptr, dy.ptr, dw.ptr, dm.ptr, dr.ptr, h as u32, 2, 1, 1e-5, tokens as u32)
            .unwrap();
        let mut got_norm = vec![0f32; x.len()];
        cuda.read_device_slice(dy.ptr, &mut got_norm).unwrap();
        for t in 0..tokens {
            let src = &x[t * h..(t + 1) * h];
            let mean = src.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / h as f64;
            let inv = (mean + 1e-5f64).sqrt().recip();
            let base = (rows_u32[t] as usize * 6 + 2) * h;
            for j in 0..h {
                let cpu =
                    ((src[j] as f64 * inv) as f32 * w[j]) * (1.0 + modulation[base + h + j]) + modulation[base + j];
                assert!((got_norm[t * h + j] - cpu).abs() < 1e-5);
            }
        }

        // 2. ConvRot + INT8 Quantization exact parity vs crate::packed::rotate
        let mut drot = Buffer::new();
        let mut dact = Buffer::new();
        let mut dsc = Buffer::new();
        drot.ensure(x.len() * 4).unwrap();
        dact.ensure(x.len()).unwrap();
        dsc.ensure(tokens * 4).unwrap();
        cuda.launch_convrot_quant(dx.ptr, drot.ptr, dact.ptr, dsc.ptr, h as u32, tokens as u32).unwrap();
        let mut got_act_u8 = vec![0u8; x.len()];
        let mut got_sc = vec![0f32; tokens];
        cuda.read_device_slice(dact.ptr, &mut got_act_u8).unwrap();
        cuda.read_device_slice(dsc.ptr, &mut got_sc).unwrap();
        for t in 0..tokens {
            let mut rot = x[t * h..(t + 1) * h].to_vec();
            crate::packed::rotate(&mut rot);
            let sc = (rot.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-30);
            assert!((got_sc[t] - sc).abs() < 1e-6);
            for j in 0..h {
                let qa = (rot[j] / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                let qb = got_act_u8[t * h + j] as i8;
                assert!((qa as i32 - qb as i32).abs() <= 1, "quant diff token={t} col={j}: {qa} vs {qb}");
            }
        }

        // 3. QK RMSNorm + RoPE + Multi-head attention vs scalar CPU oracle
        let (heads, hd, rp) = (4usize, 64usize, 16usize);
        let inner = heads * hd;
        let row3 = 3 * inner;
        let qkv: Vec<f32> = (0..tokens * row3).map(|i| ((i * 23) % 89) as f32 / 44.0 - 1.0).collect();
        let qn: Vec<f32> = (0..hd).map(|i| 0.7 + i as f32 / 128.0).collect();
        let kn: Vec<f32> = (0..hd).map(|i| 1.2 - i as f32 / 256.0).collect();
        let cos_sin: Vec<f32> = (0..tokens * 2 * rp)
            .map(|i| {
                let t = i / (2 * rp);
                let rem = i % (2 * rp);
                let ang = (t as f32 + 1.0) * 0.13 * ((rem % rp) as f32 + 0.5);
                if rem < rp {
                    ang.cos()
                } else {
                    ang.sin()
                }
            })
            .collect();
        let mut dqkv = Buffer::new();
        let mut dqn = Buffer::new();
        let mut dkn = Buffer::new();
        let mut dcs = Buffer::new();
        let mut dout = Buffer::new();
        dqkv.ensure(qkv.len() * 4).unwrap();
        dqn.ensure(qn.len() * 4).unwrap();
        dkn.ensure(kn.len() * 4).unwrap();
        dcs.ensure(cos_sin.len() * 4).unwrap();
        dout.ensure(tokens * inner * 4).unwrap();
        dqkv.put_sync(&qkv).unwrap();
        dqn.put_sync(&qn).unwrap();
        dkn.put_sync(&kn).unwrap();
        dcs.put_sync(&cos_sin).unwrap();
        cuda.launch_qk_norm_rope(
            dqkv.ptr,
            dqn.ptr,
            dkn.ptr,
            dcs.ptr,
            heads as u32,
            hd as u32,
            rp as u32,
            1e-5,
            tokens as u32,
        )
        .unwrap();
        cuda.launch_mh_attention(
            dqkv.ptr,
            dout.ptr,
            tokens as u32,
            heads as u32,
            hd as u32,
            (hd as f64).sqrt().recip(),
        )
        .unwrap();
        let mut got_att = vec![0f32; tokens * inner];
        cuda.read_device_slice(dout.ptr, &mut got_att).unwrap();
        // CPU reference for same QKV transform + attention
        let mut cpu_qkv = qkv;
        for t in 0..tokens {
            let row = &mut cpu_qkv[t * row3..(t + 1) * row3];
            let cs = &cos_sin[t * 2 * rp..(t + 1) * 2 * rp];
            for (slice, nw) in [(0..inner, &qn), (inner..2 * inner, &kn)] {
                for chunk in row[slice].chunks_exact_mut(hd) {
                    let mean = chunk.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hd as f64;
                    let inv = (mean + 1e-5f64).sqrt().recip();
                    for (v, &w) in chunk.iter_mut().zip(nw.iter()) {
                        *v = (*v as f64 * inv) as f32 * w;
                    }
                    for i in 0..rp {
                        let (a, b) = (chunk[i], chunk[i + rp]);
                        chunk[i] = a * cs[i] - b * cs[rp + i];
                        chunk[i + rp] = a * cs[rp + i] + b * cs[i];
                    }
                }
            }
        }
        let scale = (hd as f64).sqrt().recip();
        for t in 0..tokens {
            for head in 0..heads {
                let off = head * hd;
                let q = &cpu_qkv[t * row3 + off..t * row3 + off + hd];
                let mut acc = vec![0f64; hd];
                let (mut max, mut z) = (f64::NEG_INFINITY, 0f64);
                for row in cpu_qkv.chunks_exact(row3) {
                    let k = &row[inner + off..inner + off + hd];
                    let v = &row[2 * inner + off..2 * inner + off + hd];
                    let sc = q.iter().zip(k).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale;
                    let m = max.max(sc);
                    let (old, new) = ((max - m).exp(), (sc - m).exp());
                    z = z * old + new;
                    for (o, &vv) in acc.iter_mut().zip(v) {
                        *o = *o * old + vv as f64 * new;
                    }
                    max = m;
                }
                for j in 0..hd {
                    let expected = (acc[j] / z) as f32;
                    assert!((got_att[t * inner + off + j] - expected).abs() < 1e-5);
                }
            }
        }

        // 4. Dense GEMM BF16 + F16 parity
        let (rows_dg, cols_dg) = (17usize, 32usize);
        let bias: Vec<f32> = (0..rows_dg).map(|i| (i as f32) * 0.05 - 0.3).collect();
        let w_f32: Vec<f32> = (0..rows_dg * cols_dg).map(|i| ((i * 13) % 41) as f32 / 32.0 - 0.6).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
        let x_dg: Vec<f32> = (0..5 * cols_dg).map(|i| ((i * 7) % 29) as f32 / 16.0 - 0.8).collect();
        let mut dwg = Buffer::new();
        let mut dxg = Buffer::new();
        let mut dbg = Buffer::new();
        let mut dyg = Buffer::new();
        dwg.ensure(w_bf16.len() * 2).unwrap();
        dxg.ensure(x_dg.len() * 4).unwrap();
        dbg.ensure(bias.len() * 4).unwrap();
        dyg.ensure(5 * rows_dg * 4).unwrap();
        dwg.put_sync(&w_bf16).unwrap();
        dxg.put_sync(&x_dg).unwrap();
        dbg.put_sync(&bias).unwrap();
        cuda.launch_dense_gemm(
            dwg.ptr,
            dxg.ptr,
            dbg.ptr,
            dyg.ptr,
            rows_dg as u32,
            cols_dg as u32,
            5,
            1,
            rows_dg as u32,
            0,
        )
        .unwrap();
        let mut got_dg = vec![0f32; 5 * rows_dg];
        cuda.read_device_slice(dyg.ptr, &mut got_dg).unwrap();
        for t in 0..5 {
            for r in 0..rows_dg {
                let mut sum = 0f32;
                for c in 0..cols_dg {
                    let wf = f32::from_bits((w_bf16[r * cols_dg + c] as u32) << 16);
                    sum += x_dg[t * cols_dg + c] * wf;
                }
                sum += bias[r];
                assert!((got_dg[t * rows_dg + r] - sum).abs() < 1e-5);
            }
        }
    }
    #[test]
    fn w8_gemm_and_video_qkv_reorder_match_reference() {
        let mut cuda = Cuda::new(Path::new("."), 4 * 1024 * 1024).unwrap();
        let _guard = cuda.bind().unwrap();
        let (rows, cols, tokens) = (135usize, 256usize, 9usize);
        let w: Vec<i8> = (0..rows * cols).map(|i| ((i * 53 % 127) as i8) - 63).collect();
        let w_u8: Vec<u8> = w.iter().map(|&v| v as u8).collect();
        let ws: Vec<f32> = (0..rows).map(|r| 0.01 * ((r % 7) as f32 + 1.0)).collect();
        let act: Vec<i8> = (0..tokens * cols).map(|i| ((i * 37 % 125) as i8) - 62).collect();
        let act_u8: Vec<u8> = act.iter().map(|&v| v as u8).collect();
        let asc: Vec<f32> = (0..tokens).map(|t| 0.02 * (t as f32 + 1.5)).collect();
        let bias: Vec<f32> = (0..rows).map(|r| -0.5 + 0.01 * r as f32).collect();

        let (mut dw, mut dws, mut da, mut das, mut db, mut dy) =
            (Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new());
        dw.ensure(w_u8.len()).unwrap();
        dws.ensure(ws.len() * 4).unwrap();
        da.ensure(act_u8.len()).unwrap();
        das.ensure(asc.len() * 4).unwrap();
        db.ensure(bias.len() * 4).unwrap();
        dy.ensure(tokens * rows * 4).unwrap();
        dw.put_sync(&w_u8[64 * cols..]).unwrap();
        dws.put_sync(&ws).unwrap();
        da.put_sync(&act_u8).unwrap();
        das.put_sync(&asc).unwrap();
        db.put_sync(&bias).unwrap();
        // Launch two tiles: [0..64] via prefix pointer and [64..135] with base_row = 64.
        let mut dw0 = Buffer::new();
        dw0.ensure(64 * cols).unwrap();
        dw0.put_sync(&w_u8[..64 * cols]).unwrap();
        cuda.launch_w8_gemm(
            dw0.ptr,
            dws.ptr,
            da.ptr,
            das.ptr,
            db.ptr,
            dy.ptr,
            64,
            cols as u32,
            tokens as u32,
            rows as u32,
            0,
        )
        .unwrap();
        cuda.launch_w8_gemm(
            dw.ptr,
            dws.ptr,
            da.ptr,
            das.ptr,
            db.ptr,
            dy.ptr,
            (rows - 64) as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            64,
        )
        .unwrap();
        let mut got = vec![0f32; tokens * rows];
        cuda.read_device_slice(dy.ptr, &mut got).unwrap();
        for t in 0..tokens {
            for r in 0..rows {
                let d: i64 = (0..cols).map(|c| i64::from(w[r * cols + c]) * i64::from(act[t * cols + c])).sum();
                let exp = d as f32 * (ws[r] * asc[t]) + bias[r];
                assert_eq!(got[t * rows + r].to_bits(), exp.to_bits(), "w8 mismatch t={t} r={r}");
            }
        }

        // Video QKV reorder test: [T, H, 3, D] -> [T, 3, H, D]
        let (vtok, vheads, vhd) = (3usize, 4usize, 64usize);
        let qkv_src: Vec<f32> = (0..vtok * 3 * vheads * vhd).map(|i| i as f32 * 0.25).collect();
        let (mut dsrc, mut ddst) = (Buffer::new(), Buffer::new());
        dsrc.ensure(qkv_src.len() * 4).unwrap();
        ddst.ensure(qkv_src.len() * 4).unwrap();
        dsrc.put_sync(&qkv_src).unwrap();
        cuda.launch_video_qkv_reorder(dsrc.ptr, ddst.ptr, vtok as u32, vheads as u32, vhd as u32).unwrap();
        let mut qkv_got = vec![0f32; qkv_src.len()];
        cuda.read_device_slice(ddst.ptr, &mut qkv_got).unwrap();
        let h_dim = vheads * vhd;
        for t in 0..vtok {
            for q in 0..3 {
                for h in 0..vheads {
                    for d in 0..vhd {
                        let got_v = qkv_got[t * 3 * h_dim + q * h_dim + h * vhd + d];
                        let exp_v = qkv_src[t * 3 * h_dim + h * 3 * vhd + q * vhd + d];
                        assert_eq!(got_v.to_bits(), exp_v.to_bits());
                    }
                }
            }
        }
    }
    #[test]
    fn mh_attention_f32_and_layernorm_match_reference() {
        let mut cuda = Cuda::new(Path::new("."), 16 * 1024 * 1024).unwrap();
        let _guard = cuda.bind().unwrap();
        for (heads, hd, tok_list) in [
            (4usize, 64usize, vec![1usize, 7, 15, 16, 17, 33, 65]),
            (3usize, 128usize, vec![1usize, 7, 15, 16, 17, 31, 32, 33, 129]),
            (2usize, 48usize, vec![1usize, 17, 33]),
        ] {
            let inner = heads * hd;
            for tokens in tok_list {
                let qkv: Vec<f32> = (0..tokens * 3 * inner).map(|i| ((i * 29) % 101) as f32 / 50.0 - 1.0).collect();
                let (mut dqkv, mut d64, mut d32) = (Buffer::new(), Buffer::new(), Buffer::new());
                dqkv.ensure(qkv.len() * 4).unwrap();
                d64.ensure(tokens * inner * 4).unwrap();
                d32.ensure(tokens * inner * 4).unwrap();
                dqkv.put_sync(&qkv).unwrap();
                let scale = (hd as f64).sqrt().recip();
                cuda.launch_mh_attention(dqkv.ptr, d64.ptr, tokens as u32, heads as u32, hd as u32, scale).unwrap();
                cuda.launch_mh_attention_f32(dqkv.ptr, d32.ptr, tokens as u32, heads as u32, hd as u32, scale as f32)
                    .unwrap();
                let (mut o64, mut o32) = (vec![0f32; tokens * inner], vec![0f32; tokens * inner]);
                cuda.read_device_slice(d64.ptr, &mut o64).unwrap();
                cuda.read_device_slice(d32.ptr, &mut o32).unwrap();
                let max_err = o64.iter().zip(&o32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 1e-4, "mh_attention_flash mismatch heads={heads} hd={hd} tok={tokens}: {max_err}");
            }
        }
        let (tok, h) = (7usize, 2048usize);
        let src: Vec<f32> = (0..tok * h).map(|i| ((i * 19) % 127) as f32 / 32.0 - 1.8).collect();
        let w: Vec<f32> = (0..h).map(|i| 0.5 + ((i * 7) % 31) as f32 / 32.0).collect();
        let b: Vec<f32> = (0..h).map(|i| -0.25 + ((i * 11) % 23) as f32 / 46.0).collect();
        let mut cpu = src.clone();
        crate::video_vae::normalize_patches(&mut cpu, &w, &b).unwrap();
        let (mut dsrc, mut ddst, mut dw, mut db) = (Buffer::new(), Buffer::new(), Buffer::new(), Buffer::new());
        dsrc.ensure(src.len() * 4).unwrap();
        ddst.ensure(src.len() * 4).unwrap();
        dw.ensure(w.len() * 4).unwrap();
        db.ensure(b.len() * 4).unwrap();
        dsrc.put_sync(&src).unwrap();
        dw.put_sync(&w).unwrap();
        db.put_sync(&b).unwrap();
        cuda.launch_layernorm(dsrc.ptr, ddst.ptr, dw.ptr, db.ptr, h as u32, 1e-5, tok as u32).unwrap();
        let mut gpu = vec![0f32; src.len()];
        cuda.read_device_slice(ddst.ptr, &mut gpu).unwrap();
        let max_err = cpu.iter().zip(&gpu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-6, "layernorm mismatch: {max_err}");
    }

    #[test]
    fn batched32_smem_matches_reference_full_and_tail_rows() {
        let mut cuda = Cuda::new(Path::new("."), 64 * 1024 * 1024).unwrap();
        let cols = 512u32;
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                let mut lut = [[0i8; 64]; 256];
                for (r, table) in lut.iter_mut().enumerate().take(127).skip(1) {
                    for (j, cell) in table.iter_mut().enumerate().take(1 << bits) {
                        *cell = (((r * 19 + j * 11) % 127) as i8) - 63;
                    }
                }
                for rows in [17u32, 129, 256] {
                    let plan = PackedPlan::new(rows, cols, bits, group, 64 * 1024 * 1024).unwrap();
                    let w: Vec<u8> = (0..plan.weight_bytes).map(|i| (i * 67 + 23) as u8).collect();
                    let s: Vec<u8> = (0..plan.scale_bytes).map(|i| ((i * 31) % 126 + 1) as u8).collect();
                    for tokens in [17usize, 31, 32, 33, 65] {
                        let a: Vec<i8> = (0..tokens * cols as usize).map(|i| (((i * 37) % 125) as i8) - 62).collect();
                        let mut gpu = vec![0i32; tokens * rows as usize];
                        cuda.execute(plan, &w, &s, &a, &lut, &mut gpu).unwrap();
                        for (t, act) in a.chunks_exact(cols as usize).enumerate() {
                            let expected = packed_gpu::emulate(plan, &w, &s, act, lut.as_flattened()).unwrap();
                            assert_eq!(
                                &gpu[t * rows as usize..(t + 1) * rows as usize],
                                expected.as_slice(),
                                "batch32 mismatch bits={bits} group={group} rows={rows} tokens={tokens} token={t}"
                            );
                        }
                    }
                }
            }
        }
    }
}
