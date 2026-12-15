//! Little-endian GGUF v2/v3 bounded catalog and raw payload reads.
//! Type geometry follows Ojon's GGUF inspector and the GGUF format specification.
use crate::checkpoint::Error;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{BufReader, Read, Seek, SeekFrom},
    path::Path,
};
fn bad() -> Error {
    Error::Invalid("GGUF structure")
}
pub fn block_geometry(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),
        1 | 25 | 30 => (1, 2),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        9 => (32, 36),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66),
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1),
        26 => (1, 4),
        27 | 28 => (1, 8),
        29 => (256, 56),
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17),
        _ => return None,
    })
}
fn scalar(t: u32) -> Option<u64> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}
struct Reader {
    f: BufReader<File>,
    limit: u64,
    pos: u64,
}
impl Reader {
    fn advance(&mut self, n: u64) -> Result<(), Error> {
        let end = self.pos.checked_add(n).ok_or(Error::Budget)?;
        if end > self.limit {
            return Err(Error::Budget);
        }
        self.pos = end;
        Ok(())
    }
    fn raw<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        self.advance(N as u64)?;
        let mut b = [0; N];
        self.f.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.raw()?))
    }
    fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.raw()?))
    }
    fn skip(&mut self, n: u64) -> Result<(), Error> {
        self.advance(n)?;
        self.f.seek(SeekFrom::Start(self.pos))?;
        Ok(())
    }
    fn string(&mut self) -> Result<String, Error> {
        let n = self.u64()?;
        if n > 65535 {
            return Err(Error::Budget);
        }
        self.advance(n)?;
        let mut v = vec![0; n as usize];
        self.f.read_exact(&mut v)?;
        String::from_utf8(v).map_err(|_| bad())
    }
    fn skip_string(&mut self) -> Result<(), Error> {
        let n = self.u64()?;
        self.skip(n)
    }
    fn value(&mut self, t: u32) -> Result<(), Error> {
        if t == 8 {
            return self.skip_string();
        }
        if t == 9 {
            let el = self.u32()?;
            let n = self.u64()?;
            if el == 8 {
                if n > (self.limit - self.pos) / 8 {
                    return Err(Error::Budget);
                }
                for _ in 0..n {
                    self.skip_string()?;
                }
                return Ok(());
            }
            return self.skip(n.checked_mul(scalar(el).ok_or_else(bad)?).ok_or(Error::Budget)?);
        }
        self.skip(scalar(t).ok_or_else(bad)?)
    }
}
#[derive(Debug)]
pub struct Tensor {
    pub shape: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}
pub struct Gguf {
    f: File,
    pub version: u32,
    pub alignment: u32,
    pub data_start: u64,
    pub tensors: BTreeMap<String, Tensor>,
}
impl Gguf {
    pub fn open(path: impl AsRef<Path>, header_budget: u64) -> Result<Self, Error> {
        let f = File::open(path)?;
        let len = f.metadata()?.len();
        let mut r = Reader { f: BufReader::new(f), pos: 0, limit: len.min(header_budget) };
        if &r.raw::<4>()? != b"GGUF" {
            return Err(bad());
        }
        let version = r.u32()?;
        if !matches!(version, 2 | 3) {
            return Err(Error::Unsupported);
        }
        let nt = r.u64()?;
        let nm = r.u64()?;
        if nt > 100_000 || nm > 100_000 {
            return Err(Error::Budget);
        }
        let mut keys = BTreeSet::new();
        let mut alignment = 32u32;
        for _ in 0..nm {
            let key = r.string()?;
            let ty = r.u32()?;
            if !keys.insert(key.clone()) {
                return Err(bad());
            }
            if key == "general.alignment" {
                if ty != 4 {
                    return Err(bad());
                }
                alignment = r.u32()?;
                if !alignment.is_power_of_two() || !(8..=65536).contains(&alignment) {
                    return Err(bad());
                }
            } else {
                r.value(ty)?;
            }
        }
        drop(keys);
        let mut tensors = BTreeMap::new();
        for _ in 0..nt {
            let name = r.string()?;
            let rank = r.u32()?;
            if !(1..=4).contains(&rank) {
                return Err(bad());
            }
            let mut shape = Vec::with_capacity(rank as usize);
            for _ in 0..rank {
                let n = r.u64()?;
                if n == 0 {
                    return Err(bad());
                }
                shape.push(n);
            }
            let kind = r.u32()?;
            let offset = r.u64()?;
            let (block, size) = block_geometry(kind).ok_or(Error::Unsupported)?;
            if shape[0] % block != 0 || offset % u64::from(alignment) != 0 {
                return Err(bad());
            }
            let bytes = shape
                .iter()
                .skip(1)
                .try_fold(shape[0] / block, |a, b| a.checked_mul(*b))
                .and_then(|n| n.checked_mul(size))
                .ok_or_else(bad)?;
            if tensors.insert(name, Tensor { shape, kind, offset, bytes }).is_some() {
                return Err(bad());
            }
        }
        let a = u64::from(alignment);
        let data_start = r.pos.checked_add((a - r.pos % a) % a).ok_or_else(bad)?;
        if data_start > len || data_start > header_budget {
            return Err(Error::Budget);
        }
        let mut spans: Vec<_> = tensors.values().map(|t| (t.offset, t.bytes)).collect();
        spans.sort_unstable();
        let mut end = 0;
        for (off, n) in spans {
            if off < end {
                return Err(bad());
            }
            end = off.checked_add(n).ok_or_else(bad)?;
            if end > len - data_start {
                return Err(bad());
            }
        }
        Ok(Self { f: r.f.into_inner(), version, alignment, data_start, tensors })
    }
    pub fn read_range(&mut self, name: &str, off: u64, out: &mut [u8]) -> Result<(), Error> {
        let t = self.tensors.get(name).ok_or(Error::Missing)?;
        if off.checked_add(out.len() as u64).is_none_or(|n| n > t.bytes) {
            return Err(bad());
        }
        self.f.seek(SeekFrom::Start(self.data_start + t.offset + off))?;
        self.f.read_exact(out)?;
        Ok(())
    }
}
