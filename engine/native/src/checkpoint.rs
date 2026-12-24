//! Bounded, read-only SafeTensors index and tensor loading.
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Invalid(&'static str),
    Json(serde_json::Error),
    Budget,
    Missing,
    Unsupported,
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}
impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "checkpoint: {self:?}")
    }
}
impl std::error::Error for Error {}
#[derive(Debug, Clone, Deserialize)]
pub struct Info {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}
impl Info {
    pub fn elements(&self) -> Result<usize, Error> {
        self.shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Error::Invalid("shape overflow"))
    }
    pub fn bytes(&self) -> u64 {
        self.data_offsets[1] - self.data_offsets[0]
    }
}
fn width(dtype: &str) -> Option<u64> {
    Some(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F8_E8M0" => 1,
        "I16" | "U16" | "F16" | "BF16" => 2,
        "I32" | "U32" | "F32" => 4,
        "I64" | "U64" | "F64" => 8,
        _ => return None,
    })
}
struct Unique<T>(BTreeMap<String, T>);
impl<'de, T: Deserialize<'de>> Deserialize<'de> for Unique<T> {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V<T>(std::marker::PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for V<T> {
            type Value = Unique<T>;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "unique tensor header")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut m: M) -> Result<Unique<T>, M::Error> {
                let mut map = BTreeMap::new();
                while let Some((key, value)) = m.next_entry::<String, T>()? {
                    if map.insert(key, value).is_some() {
                        return Err(serde::de::Error::custom("duplicate header key"));
                    }
                }
                Ok(Unique(map))
            }
        }
        d.deserialize_map(V(std::marker::PhantomData))
    }
}
pub(crate) fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, chunk) in block.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (dst, add) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *dst = dst.wrapping_add(add);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// Process-local identities distinguish immutable open checkpoints even when metadata matches.
static NEXT_CHECKPOINT_ID: AtomicU64 = AtomicU64::new(1);
fn checkpoint_id() -> Result<u64, Error> {
    let mut id = NEXT_CHECKPOINT_ID.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).ok_or(Error::Budget)?;
        match NEXT_CHECKPOINT_ID.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(actual) => id = actual,
        }
    }
}

pub struct Checkpoint {
    instance_id: u64,
    file: File,
    path: std::path::PathBuf,
    prefetch_budget: usize,
    prefetch: Option<crate::layer_prefetch::Feeder>,
    start: u64,
    file_len: u64,
    header_sha256: [u8; 32],
    tensors: BTreeMap<String, Info>,
    metadata: BTreeMap<String, String>,
    cache: HashMap<String, Vec<u8>>,
    retained_slabs: HashMap<usize, crate::layer_prefetch::Slab>,
    active_layer: Option<usize>,
    retained_slab_hits: u64,
    cache_used: usize,
    cache_budget: usize,
    cache_max_tensor: usize,
    read_bytes: u64,
    read_calls: u64,
    read_ns: u128,
}
impl Checkpoint {
    pub fn open(path: impl AsRef<Path>, header_budget: usize) -> Result<Self, Error> {
        let path=path.as_ref().to_owned();
        let mut file = File::open(&path)?;
        let len = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let n = u64::from_le_bytes(prefix);
        let start = n.checked_add(8).ok_or(Error::Invalid("header overflow"))?;
        if n == 0 || start > len {
            return Err(Error::Invalid("header size"));
        }
        if n > header_budget as u64 || n > 100_000_000 {
            return Err(Error::Budget);
        }
        let mut header = vec![0; usize::try_from(n).map_err(|_| Error::Budget)?];
        file.read_exact(&mut header)?;
        if header.first() != Some(&b'{') {
            return Err(Error::Invalid("header start"));
        }
        let Unique(map): Unique<Unique<serde_json::Value>> = serde_json::from_slice(&header)?;
        let mut tensors = BTreeMap::new();
        let mut metadata = BTreeMap::new();
        for (name, Unique(fields)) in map {
            let value = serde_json::to_value(fields)?;
            if name == "__metadata__" {
                metadata = serde_json::from_value(value)?;
                continue;
            }
            let t: Info = serde_json::from_value(value)?;
            let [a, b] = t.data_offsets;
            let bytes = (t.elements()? as u64)
                .checked_mul(width(&t.dtype).ok_or(Error::Unsupported)?)
                .ok_or(Error::Invalid("size overflow"))?;
            if a > b || b > len - start || b - a != bytes {
                return Err(Error::Invalid("tensor span"));
            }
            tensors.insert(name, t);
        }
        let mut spans: Vec<_> = tensors.values().map(|t| t.data_offsets).collect();
        spans.sort_unstable();
        let mut end = 0;
        for [a, b] in spans {
            if a != end {
                return Err(Error::Invalid("gap or overlap"));
            }
            end = b;
        }
        let header_sha256 = sha256(&header);
        if end != len - start {
            return Err(Error::Invalid("unindexed data"));
        }
        Ok(Self {
            instance_id: checkpoint_id()?,
            file,
            path,
            prefetch_budget:0,
            prefetch:None,
            start,
            file_len: len,
            header_sha256,
            tensors,
            metadata,
            cache: HashMap::new(),
            retained_slabs: HashMap::new(),
            active_layer: None,
            retained_slab_hits: 0,
            cache_used: 0,
            cache_budget: 0,
            cache_max_tensor: 0,
            read_bytes: 0,
            read_calls: 0,
            read_ns: 0,
        })
    }
    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }
    pub fn tensors(&self) -> &BTreeMap<String, Info> {
        &self.tensors
    }
    /// Identity is unique for each open handle; the file must remain immutable while open.
    pub fn instance_id(&self) -> u64 {
        self.instance_id
    }
    pub fn header_sha256(&self) -> [u8; 32] {
        self.header_sha256
    }
    pub fn file_len(&self) -> u64 {
        self.file_len
    }
    /// Verify the same open immutable file handle, not a separately reopened path.
    pub fn verify_sha256(&mut self, expected: &str, max_bytes: u64) -> Result<(), Error> {
        use sha2::{Digest, Sha256};
        if self.file_len > max_bytes || expected.len() != 64 { return Err(Error::Budget); }
        self.file.seek(SeekFrom::Start(0))?;
        let mut h = Sha256::new();
        let mut scratch = vec![0u8; 1<<20];
        let mut left = self.file_len;
        while left != 0 {
            let n = left.min(scratch.len() as u64) as usize;
            self.file.read_exact(&mut scratch[..n])?;
            h.update(&scratch[..n]); left -= n as u64;
        }
        if self.file.metadata()?.len() != self.file_len || !format!("{:x}", h.finalize()).eq_ignore_ascii_case(expected) {
            return Err(Error::Invalid("checkpoint content digest"));
        }
        Ok(())
    }
    pub fn io_stats(&self) -> (u64, u64) {
        (self.read_bytes, self.read_calls)
    }
    pub fn reset_io_stats(&mut self) {
        self.read_bytes = 0;
        self.read_calls = 0;
        self.read_ns = 0;
    }
    /// Wall time spent inside file seek+read calls since the last reset.
    pub fn io_read_s(&self) -> f64 {
        self.read_ns as f64 / 1e9
    }
    fn timed_read(&mut self, pos: u64, out: &mut [u8]) -> Result<(), Error> {
        let t = std::time::Instant::now();
        self.file.seek(SeekFrom::Start(pos))?;
        self.file.read_exact(out)?;
        self.read_ns += t.elapsed().as_nanos();
        Ok(())
    }
    pub fn tensor_file_offset(&self, name: &str) -> Result<u64, Error> {
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        self.start.checked_add(t.data_offsets[0]).ok_or(Error::Invalid("offset overflow"))
    }
    /// Configure opt-in bounded caching for tensors. Explicitly primed packed
    /// tensors are also served by read_range; unprimed packed ranges stay streamed.
    pub fn set_cache_budget(&mut self, budget: usize, max_single_tensor: usize) {
        self.cache_budget = budget;
        self.cache_max_tensor = max_single_tensor;
        if budget == 0 || max_single_tensor == 0 {
            self.cache.clear();
            self.retained_slabs.clear();
            self.cache_used = 0;
            return;
        }
        self.cache.retain(|_, v| v.len() <= max_single_tensor);
        let tensor_bytes: usize = self.cache.values().map(Vec::len).sum();
        let slab_bytes: usize = self.retained_slabs.values().map(crate::layer_prefetch::Slab::byte_len).sum();
        self.cache_used = tensor_bytes.saturating_add(slab_bytes);
        if self.cache_used > budget {
            self.retained_slabs.clear();
            self.cache_used = tensor_bytes;
            if self.cache_used > budget {
                self.cache.clear();
                self.cache_used = 0;
            }
        }
    }
    /// Explicitly fill one immutable tensor in the shared host cache. Unlike
    /// opportunistic reads, an allocation/budget failure is reported to the caller.
    pub fn prime_tensor(&mut self, name: &str) -> Result<(), Error> {
        if self.cache.contains_key(name) { return Ok(()); }
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        let n = usize::try_from(t.bytes()).map_err(|_| Error::Budget)?;
        if n > self.cache_max_tensor || n > self.cache_budget.saturating_sub(self.cache_used) {
            return Err(Error::Budget);
        }
        let start = self.start + t.data_offsets[0];
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        bytes.resize(n,0);
        self.timed_read(start,&mut bytes)?;
        self.read_bytes = self.read_bytes.checked_add(n as u64).ok_or(Error::Budget)?;
        self.read_calls = self.read_calls.checked_add(1).ok_or(Error::Budget)?;
        self.cache_used += n;
        self.cache.insert(name.to_owned(),bytes);
        Ok(())
    }
    /// Separate two-slot allowance, deducted from the caller's persistent cache cap.
    pub fn set_layer_prefetch_budget(&mut self,bytes:usize)->Result<(),Error>{
        if self.prefetch.is_some(){return Err(Error::Invalid("active layer prefetch"));}
        self.prefetch_budget=bytes;Ok(())
    }
    pub fn begin_layer_prefetch(&mut self,count:usize)->Result<(),Error>{
        self.active_layer=None;
        if self.prefetch_budget==0{return Ok(());}
        if self.prefetch.is_some()||count==0||count>50{return Err(Error::Invalid("layer prefetch count"));}
        let slot=self.prefetch_budget/2;
        let mut groups=vec![crate::layer_prefetch::Group::new();count];
        for(name,t)in &self.tensors{
            let Some(i)=name.strip_prefix("blocks.").and_then(|s|s.split('.').next()).and_then(|s|s.parse::<usize>().ok())else{continue};
            if i>=count||self.cache.contains_key(name)||self.retained_slabs.contains_key(&i)||t.bytes()==0{continue;}
            groups[i].push((name.clone(),self.start+t.data_offsets[0],usize::try_from(t.bytes()).map_err(|_|Error::Budget)?));
        }
        // Oversize layers bypass read-ahead and retain existing bounded reads.
        for g in &mut groups{
            let total=g.iter().try_fold(0usize,|n,t|n.checked_add(t.2).ok_or(Error::Budget))?;
            if total>slot{g.clear();}else{g.sort_unstable_by_key(|t|t.1);}
        }
        if groups.iter().all(Vec::is_empty){return Ok(());}
        // Independent file cursor; same trusted immutable checkpoint contract.
        let other=Self::open(&self.path,32<<20)?;
        if other.header_sha256!=self.header_sha256||other.file_len!=self.file_len{return Err(Error::Invalid("prefetch checkpoint identity"));}
        self.prefetch=Some(crate::layer_prefetch::Feeder::start(other.file,groups,slot)?);Ok(())
    }
    pub fn activate_layer(&mut self,layer:usize)->Result<(),Error>{
        let prev_layer=self.active_layer;
        if let Some(f)=&mut self.prefetch{
            let prev_bytes=f.active_read_bytes();
            let can_retain=prev_layer.is_some_and(|p|!self.retained_slabs.contains_key(&p))
                && prev_bytes>0
                && prev_bytes<=self.cache_budget.saturating_sub(self.cache_used);
            let(b,n,t,retained)=f.advance_with_retain(layer,can_retain)?;
            if let (Some(p),Some(slab))=(prev_layer,retained){
                self.cache_used=self.cache_used.saturating_add(slab.byte_len());
                self.retained_slabs.insert(p,slab);
            }
            self.read_bytes=self.read_bytes.checked_add(b).ok_or(Error::Budget)?;
            self.read_calls=self.read_calls.checked_add(n).ok_or(Error::Budget)?;
            // Includes overlapping worker I/O, not exclusive elapsed wall time.
            self.read_ns+=t;
        }
        self.active_layer=Some(layer);
        if self.retained_slabs.contains_key(&layer){
            self.retained_slab_hits=self.retained_slab_hits.saturating_add(1);
        }
        Ok(())
    }
    pub fn end_layer_prefetch(&mut self){
        if let (Some(last),Some(f))=(self.active_layer.take(),self.prefetch.as_mut()){
            let bytes=f.active_read_bytes();
            if !self.retained_slabs.contains_key(&last)
                && bytes>0
                && bytes<=self.cache_budget.saturating_sub(self.cache_used)
            {
                if let Some(slab)=f.take_active(){
                    self.cache_used=self.cache_used.saturating_add(slab.byte_len());
                    self.retained_slabs.insert(last,slab);
                }
            }
        }
        self.active_layer=None;
        self.prefetch.take();
    }
    pub fn retained_slab_stats(&self) -> (usize, usize, u64) {
        let bytes: usize = self.retained_slabs.values().map(crate::layer_prefetch::Slab::byte_len).sum();
        (self.retained_slabs.len(), bytes, self.retained_slab_hits)
    }
    pub fn cache_stats(&self) -> (usize, usize) {
        (self.cache_used, self.cache.len())
    }
    /// Caller-provided buffer bounds raw tensor residency. Partial ranges are allowed.
    pub fn read_range(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        if offset.checked_add(out.len() as u64).ok_or(Error::Budget)? > t.bytes() {
            return Err(Error::Invalid("read range"));
        }
        if let Some(cached) = self.cache.get(name) {
            let off = usize::try_from(offset).map_err(|_| Error::Budget)?;
            out.copy_from_slice(&cached[off..off+out.len()]);
            return Ok(());
        }
        let off = usize::try_from(offset).map_err(|_| Error::Budget)?;
        if let Some(layer) = self.active_layer {
            if let Some(slab) = self.retained_slabs.get(&layer) {
                if slab.get(name, off, out)? { return Ok(()); }
            }
        }
        if let Some(f)=&self.prefetch{
            if f.get(name,off,out)?{return Ok(());}
        }
        let pos = self.start + t.data_offsets[0] + offset;
        self.timed_read(pos, out)?;
        self.read_bytes += out.len() as u64;
        self.read_calls += 1;
        Ok(())
    }
    /// Bounded cached read for dense weights, norms, scales, and small metadata tensors.
    pub fn read_range_cached(&mut self, name: &str, offset: u64, out: &mut [u8]) -> Result<(), Error> {
        let (span_start, total_bytes) = {
            let t = self.tensors.get(name).ok_or(Error::Missing)?;
            let total = t.bytes();
            if offset.checked_add(out.len() as u64).ok_or(Error::Budget)? > total {
                return Err(Error::Invalid("read range"));
            }
            (self.start + t.data_offsets[0], total)
        };
        let off = usize::try_from(offset).map_err(|_| Error::Budget)?;
        let end = off.checked_add(out.len()).ok_or(Error::Budget)?;
        if let Some(cached) = self.cache.get(name) {
            out.copy_from_slice(&cached[off..end]);
            return Ok(());
        }
        if let Some(layer) = self.active_layer {
            if let Some(slab) = self.retained_slabs.get(&layer) {
                if slab.get(name, off, out)? { return Ok(()); }
            }
        }
        if let Some(f)=&self.prefetch{if f.get(name,off,out)?{return Ok(());}}
        if self.cache_budget > 0 && total_bytes <= self.cache_max_tensor as u64 {
            if let Ok(total_usize) = usize::try_from(total_bytes) {
                if total_usize <= self.cache_budget.saturating_sub(self.cache_used) {
                    #[allow(clippy::slow_vector_initialization)]
                    let mut full = Vec::new();
                    if full.try_reserve_exact(total_usize).is_ok() {
                        full.resize(total_usize, 0);
                        self.timed_read(span_start, &mut full)?;
                        self.read_bytes += total_usize as u64;
                        self.read_calls += 1;
                        out.copy_from_slice(&full[off..end]);
                        self.cache_used += total_usize;
                        self.cache.insert(name.to_owned(), full);
                        return Ok(());
                    }
                }
            }
        }
        self.timed_read(span_start + offset, out)?;
        self.read_bytes += out.len() as u64;
        self.read_calls += 1;
        Ok(())
    }
    /// Widen a bounded tensor in large sequential chunks. Budget includes output and temporary buffer.
    pub fn read_f32(&mut self, name: &str, budget: usize) -> Result<Vec<f32>, Error> {
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        let count = t.elements()?;
        let kind = t.dtype.clone();
        let stride = match kind.as_str() {
            "F32" => 4,
            "F16" | "BF16" => 2,
            _ => return Err(Error::Unsupported),
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        let out_bytes = count.checked_mul(4).ok_or(Error::Budget)?;
        let rem = budget.checked_sub(out_bytes).ok_or(Error::Budget)?;
        let chunk = count.min(262_144).min(rem / stride);
        if chunk == 0 {
            return Err(Error::Budget);
        }
        let mut result = Vec::new();
        result.try_reserve_exact(count).map_err(|_| Error::Budget)?;
        let mut buf = vec![0; chunk * stride];
        for start in (0..count).step_by(chunk) {
            let n = (count - start).min(chunk);
            let data = &mut buf[..n * stride];
            self.read_range_cached(name, (start * stride) as u64, data)?;
            for b in data.chunks_exact(stride) {
                let x = if stride == 4 {
                    f32::from_le_bytes(b.try_into().unwrap())
                } else {
                    let bits = u16::from_le_bytes(b.try_into().unwrap());
                    if kind == "BF16" {
                        f32::from_bits((bits as u32) << 16)
                    } else {
                        half(bits)
                    }
                };
                result.push(x);
            }
        }
        Ok(result)
    }
}
pub(crate) fn half(x: u16) -> f32 {
    let sign = (u32::from(x) & 0x8000) << 16;
    let e = (u32::from(x) >> 10) & 31;
    let m = u32::from(x) & 1023;
    match e {
        0 => f32::from_bits(sign | ((m as f32) * (1.0 / 16777216.0)).to_bits()),
        31 if m != 0 => f32::NAN,
        31 => f32::from_bits(sign | 0x7f800000),
        _ => f32::from_bits(sign | ((e + 112) << 23) | (m << 13)),
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn half_all_encodings_match_previous_arithmetic() {
        for x in 0..=u16::MAX {
            let sign = if x & 0x8000 != 0 { -1.0 } else { 1.0 };
            let e = (x >> 10) & 31;
            let m = x & 1023;
            let reference = match e {
                0 => sign * (m as f32) * 2f32.powi(-24),
                31 if m == 0 => sign * f32::INFINITY,
                31 => f32::NAN,
                _ => sign * (1.0 + m as f32 / 1024.0) * 2f32.powi(e as i32 - 15),
            };
            assert_eq!(half(x).to_bits(), reference.to_bits(), "half {x:04x}");
        }
    }
    #[test]
    fn large_chunk_read_and_bounded_cache() {
        let mut dir = std::env::temp_dir();
        dir.push(format!("rupokar_ckpt_cache_{}.safetensors", std::process::id()));
        let mut data = Vec::new();
        let vals: Vec<f32> = (0..2048).map(|i| (i as f32) * 0.25 - 10.0).collect();
        let mut raw_a = Vec::with_capacity(vals.len() * 4);
        for &v in &vals {
            raw_a.extend_from_slice(&v.to_le_bytes());
        }
        let raw_b = vec![7u8; 4096];
        let header = br#"{"a":{"dtype":"F32","shape":[2048],"data_offsets":[0,8192]},"b":{"dtype":"U8","shape":[4096],"data_offsets":[8192,12288]}}"#;
        data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        data.extend_from_slice(header);
        data.extend_from_slice(&raw_a);
        data.extend_from_slice(&raw_b);
        std::fs::write(&dir, &data).unwrap();
        let mut c = Checkpoint::open(&dir, 4096).unwrap();
        assert_eq!(c.tensor_file_offset("a").unwrap(), 8 + header.len() as u64);
        assert!(c.read_f32("a", 8192).is_err());
        let got_small = c.read_f32("a", 8192 + 64).unwrap();
        assert_eq!(got_small, vals);
        c.set_cache_budget(9000, 8192);
        let got_cached = c.read_f32("a", 65536).unwrap();
        assert_eq!(got_cached, vals);
        assert_eq!(c.cache_stats(), (8192, 1));
        let mut tail = [0u8; 32];
        c.read_range_cached("b", 128, &mut tail).unwrap();
        assert_eq!(tail, [7u8; 32]);
        assert_eq!(c.cache_stats(), (8192, 1));
        c.set_cache_budget(0, 0);
        assert_eq!(c.cache_stats(), (0, 0));
        let _ = std::fs::remove_file(&dir);
    }
    #[test]
    fn sha256_io_stats_and_eviction() {
        let expected = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03,
            0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(sha256(b"abc"), expected);
        let dir = std::env::temp_dir().join(format!("rupokar_ckpt_io_{}.safetensors", std::process::id()));
        let header = br#"{"a":{"dtype":"F32","shape":[1024],"data_offsets":[0,4096]},"b":{"dtype":"U8","shape":[2048],"data_offsets":[4096,6144]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        data.extend_from_slice(header);
        data.extend_from_slice(&vec![0u8; 6144]);
        std::fs::write(&dir, &data).unwrap();
        let mut c = Checkpoint::open(&dir, 4096).unwrap();
        assert_eq!(c.file_len(), data.len() as u64);
        assert_eq!(c.header_sha256(), sha256(header));
        c.set_cache_budget(8192, 4096);
        let mut buf = [0u8; 64];
        c.read_range_cached("a", 0, &mut buf).unwrap();
        c.read_range_cached("b", 0, &mut buf).unwrap();
        assert_eq!(c.io_stats(), (6144, 2));
        c.reset_io_stats();
        c.read_range_cached("a", 128, &mut buf).unwrap();
        c.read_range_cached("b", 128, &mut buf).unwrap();
        assert_eq!(c.io_stats(), (0, 0));
        c.set_cache_budget(8192, 2048);
        assert_eq!(c.cache_stats(), (2048, 1));
        c.set_cache_budget(1024, 2048);
        assert_eq!(c.cache_stats(), (0, 0));
        let _ = std::fs::remove_file(&dir);
    }
    #[test]
    fn layer_slab_retention_eliminates_repeat_pass_reads_within_budget() {
        let dir = std::env::temp_dir().join(format!("rupokar_ckpt_slab_{}.safetensors", std::process::id()));
        let header = br#"{"blocks.0.w":{"dtype":"U8","shape":[1024],"data_offsets":[0,1024]},"blocks.1.w":{"dtype":"U8","shape":[1024],"data_offsets":[1024,2048]},"blocks.2.w":{"dtype":"U8","shape":[1024],"data_offsets":[2048,3072]}}"#;
        let mut data = Vec::new();
        data.extend_from_slice(&(header.len() as u64).to_le_bytes());
        data.extend_from_slice(header);
        let b0: Vec<u8> = (0..1024).map(|i| (i % 251) as u8).collect();
        let b1: Vec<u8> = (0..1024).map(|i| ((i * 3 + 7) % 251) as u8).collect();
        let b2: Vec<u8> = (0..1024).map(|i| ((i * 5 + 13) % 251) as u8).collect();
        data.extend_from_slice(&b0);
        data.extend_from_slice(&b1);
        data.extend_from_slice(&b2);
        std::fs::write(&dir, &data).unwrap();

        let expected = [&b0[..], &b1[..], &b2[..]];
        let names = ["blocks.0.w", "blocks.1.w", "blocks.2.w"];

        // Case A: Partial retention (fits 2 of 3 blocks -> pass 1 & 2 read only block 2).
        let mut c = Checkpoint::open(&dir, 4096).unwrap();
        c.set_layer_prefetch_budget(2048).unwrap();
        c.set_cache_budget(2048, 2048);
        for pass in 0..3 {
            c.reset_io_stats();
            c.begin_layer_prefetch(3).unwrap();
            for i in 0..3 {
                c.activate_layer(i).unwrap();
                let mut got = vec![0u8; 1024];
                c.read_range(names[i], 0, &mut got).unwrap();
                assert_eq!(&got[..], expected[i], "pass {pass} layer {i}");
            }
            c.end_layer_prefetch();
            if pass == 0 {
                assert_eq!(c.io_stats().0, 3072);
            } else {
                assert_eq!(c.io_stats().0, 1024, "only unretained block 2 should read on pass {pass}");
            }
        }
        assert_eq!(c.retained_slab_stats(), (2, 2048, 4));
        c.set_cache_budget(0, 0);
        assert_eq!(c.retained_slab_stats(), (0, 0, 4));
        assert_eq!(c.cache_stats(), (0, 0));

        // Case B: Full retention (fits all 3 blocks -> pass 1 reads 0 bytes, 0 calls).
        c.set_cache_budget(4096, 4096);
        for pass in 0..2 {
            c.reset_io_stats();
            c.begin_layer_prefetch(3).unwrap();
            for i in 0..3 {
                c.activate_layer(i).unwrap();
                let mut got = vec![0u8; 1024];
                c.read_range(names[i], 0, &mut got).unwrap();
                assert_eq!(&got[..], expected[i]);
            }
            c.end_layer_prefetch();
            if pass == 0 {
                assert_eq!(c.io_stats().0, 3072);
            } else {
                assert_eq!(c.io_stats(), (0, 0), "full retention must perform zero disk reads on repeat pass");
            }
        }
        assert_eq!(c.retained_slab_stats(), (3, 3072, 7));
        let _ = std::fs::remove_file(&dir);
    }
}
