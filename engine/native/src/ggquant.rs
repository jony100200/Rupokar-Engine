//! GGML block decoding and bounded matrix-vector reference execution.
use crate::{
    checkpoint::Error,
    gguf::{block_geometry, Gguf},
};
fn bad() -> Error {
    Error::Invalid("GGUF quantized projection")
}
fn half(b: &[u8]) -> f32 {
    crate::checkpoint::half(u16::from_le_bytes([b[0], b[1]]))
}
fn sm(j: usize, s: &[u8]) -> (f32, f32) {
    let (a, b) = if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
    };
    (a as f32, b as f32)
}
// Decode one 32-value scale group at a time. Hoist invariant arithmetic
// and specialize the optional high-bit plane outside the hot loop.
fn decode_k<const FIVE: bool>(b: &[u8], y: &mut [f32]) {
    let d = half(b);
    let dm = half(&b[2..]);
    let s = &b[4..16];
    let q = &b[if FIVE { 48 } else { 16 }..];
    let hi = &b[16..48];
    for (g, out) in y.chunks_exact_mut(32).enumerate() {
        let (sc, m) = sm(g, s);
        let scale = d * sc;
        let min = dm * m;
        let shift = 4 * (g % 2);
        let qs = &q[(g / 2) * 32..(g / 2 + 1) * 32];
        for (j, (o, &byte)) in out.iter_mut().zip(qs).enumerate() {
            let mut v = (byte >> shift) & 15;
            if FIVE {
                v |= ((hi[j] >> g) & 1) << 4;
            }
            *o = scale * v as f32 - min;
        }
    }
}
// Both standalone decode and fused projection share the exact Q6_K layout.
#[inline]
fn q6_group(b: &[u8], d: f32, k: usize) -> (f32, usize, usize, &[u8], &[u8]) {
    let c = k / 8;
    let g = (k % 8) / 2;
    let j = (k % 2) * 16;
    let lo = c * 64 + (g % 2) * 32 + j;
    let hi = 128 + c * 32 + j;
    (d * (b[192 + k] as i8) as f32, 4 * (g / 2), 2 * g,
     &b[lo..lo + 16], &b[hi..hi + 16])
}
#[inline]
fn q6_value(scale: f32, ls: usize, hs: usize, l: u8, h: u8) -> f32 {
    let q = (((l >> ls) & 15) | (((h >> hs) & 3) << 4)) as i32 - 32;
    scale * q as f32
}
// Preserve each rounded FP32 weight and the original ordered FP64 sum.
// Input lengths are checked at project admission; nonfinite products
// cannot yield a finite sum, including when multiplied by zero.
fn dot_q6(b: &[u8], x: &[f32]) -> f64 {
    let d = half(&b[208..]);
    let mut sum = -0.0f64;
    for (k, xs) in x.chunks_exact(16).enumerate() {
        let (scale, ls, hs, lo, hi) = q6_group(b, d, k);
        for ((&a, &l), &h) in xs.iter().zip(lo).zip(hi) {
            sum += a as f64 * q6_value(scale, ls, hs, l, h) as f64;
        }
    }
    sum
}
pub fn decode(kind: u32, b: &[u8], y: &mut [f32]) -> Result<(), Error> {
    let (n, size) = block_geometry(kind).ok_or(Error::Unsupported)?;
    if b.len() != size as usize || y.len() != n as usize {
        return Err(bad());
    }
    match kind {
        0 => y[0] = f32::from_le_bytes(b.try_into().unwrap()),
        1 => y[0] = half(b),
        30 => y[0] = f32::from_bits((u16::from_le_bytes(b.try_into().unwrap()) as u32) << 16),
        8 => {
            let d = half(b);
            for (v, &q) in y.iter_mut().zip(&b[2..]) {
                *v = d * (q as i8) as f32;
            }
        }
        12 => decode_k::<false>(b, y),
        13 => decode_k::<true>(b, y),
        14 => {
            let d = half(&b[208..]);
            for (k, out) in y.chunks_exact_mut(16).enumerate() {
                let (scale, ls, hs, lo, hi) = q6_group(b, d, k);
                for ((o, &l), &h) in out.iter_mut().zip(lo).zip(hi) {
                    *o = q6_value(scale, ls, hs, l, h);
                }
            }
        }
        _ => return Err(Error::Unsupported),
    }
    if y.iter().any(|x| !x.is_finite()) {
        return Err(bad());
    }
    Ok(())
}
/// One input vector, bounded streaming across output rows; never materializes the dense matrix.
pub fn project(
    g: &mut Gguf,
    name: &str,
    x: &[f32],
    start: usize,
    count: usize,
    budget: usize,
) -> Result<Vec<f32>, Error> {
    let t = g.tensors.get(name).ok_or(Error::Missing)?;
    if t.shape.len() != 2
        || t.shape[0] != x.len() as u64
        || start.checked_add(count).is_none_or(|n| n as u64 > t.shape[1])
        || x.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let kind = t.kind;
    if !matches!(kind, 0 | 1 | 8 | 12 | 13 | 14 | 30) {
        return Err(Error::Unsupported);
    }
    let (n, s) = block_geometry(kind).unwrap();
    let n = n as usize;
    let s = s as usize;
    let row = (x.len() / n).checked_mul(s).ok_or(Error::Budget)?;
    let fixed = count.checked_mul(4).and_then(|v| v.checked_add(1024)).ok_or(Error::Budget)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let rows = (budget.checked_sub(fixed).ok_or(Error::Budget)? / row).min(count).min(256);
    if rows == 0 {
        return Err(Error::Budget);
    }
    let mut buf = vec![0; rows * row];
    let mut block = [0f32; 256];
    let mut out = Vec::with_capacity(count);
    for base in (start..start + count).step_by(rows) {
        let m = (start + count - base).min(rows);
        g.read_range(name, (base as u64).checked_mul(row as u64).ok_or(Error::Budget)?, &mut buf[..m * row])?;
        for raw in buf[..m * row].chunks_exact(row) {
            let mut sum = 0f64;
            for (b, a) in raw.chunks_exact(s).zip(x.chunks_exact(n)) {
                if kind == 14 {
                    let v = dot_q6(b, a);
                    if !v.is_finite() { return Err(bad()); }
                    sum += v;
                } else {
                    decode(kind, b, &mut block[..n])?;
                    sum += a.iter().zip(&block[..n]).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
                }
            }
            let v = sum as f32;
            if !v.is_finite() {
                return Err(bad());
            }
            out.push(v);
        }
    }
    Ok(out)
}
/// Read a 1D GGUF tensor (`F32`, `F16`, or `BF16`) into an `f32` vector.
pub fn read_f32_vec(g: &mut Gguf, name: &str, expected_len: usize) -> Result<Vec<f32>, Error> {
    let t = g.tensors.get(name).ok_or(Error::Missing)?;
    if t.shape.len() != 1 || t.shape[0] != expected_len as u64 {
        return Err(bad());
    }
    let kind = t.kind;
    if !matches!(kind, 0 | 1 | 30) {
        return Err(Error::Unsupported);
    }
    let (_, elem_bytes) = block_geometry(kind).ok_or(Error::Unsupported)?;
    let elem_bytes = elem_bytes as usize;
    let mut raw = vec![0u8; expected_len.checked_mul(elem_bytes).ok_or(Error::Budget)?];
    g.read_range(name, 0, &mut raw)?;
    let mut out = vec![0f32; expected_len];
    for (dst, chunk) in out.iter_mut().zip(raw.chunks_exact(elem_bytes)) {
        let mut v = [0f32; 1];
        decode(kind, chunk, &mut v)?;
        *dst = v[0];
    }
    Ok(out)
}

/// Gather selected rows from a 2D GGUF embedding matrix (`ne0 = hidden`, `ne1 = vocab`).
pub fn gather_rows(g: &mut Gguf, name: &str, indices: &[u32]) -> Result<Vec<f32>, Error> {
    let t = g.tensors.get(name).ok_or(Error::Missing)?;
    if t.shape.len() != 2 {
        return Err(bad());
    }
    let cols = usize::try_from(t.shape[0]).map_err(|_| Error::Budget)?;
    let rows = usize::try_from(t.shape[1]).map_err(|_| Error::Budget)?;
    let kind = t.kind;
    if !matches!(kind, 0 | 1 | 8 | 12 | 13 | 14 | 30) {
        return Err(Error::Unsupported);
    }
    let (n, s) = block_geometry(kind).ok_or(Error::Unsupported)?;
    let (n, s) = (n as usize, s as usize);
    if cols == 0 || !cols.is_multiple_of(n) {
        return Err(bad());
    }
    let row_bytes = (cols / n).checked_mul(s).ok_or(Error::Budget)?;
    let mut raw = vec![0u8; row_bytes];
    let mut out = vec![0f32; indices.len().checked_mul(cols).ok_or(Error::Budget)?];
    for (ti, &id) in indices.iter().enumerate() {
        let idx = usize::try_from(id).map_err(|_| Error::Budget)?;
        if idx >= rows {
            return Err(bad());
        }
        g.read_range(name, (idx as u64).checked_mul(row_bytes as u64).ok_or(Error::Budget)?, &mut raw)?;
        let dst = &mut out[ti * cols..(ti + 1) * cols];
        for (b, o) in raw.chunks_exact(s).zip(dst.chunks_exact_mut(n)) {
            decode(kind, b, o)?;
        }
    }
    Ok(out)
}

/// Stream a 2D GGUF weight matrix (`ne0 = cols`, `ne1 = rows`) across `tokens` input rows.
/// Decodes each quantized row tile once in L1/L2 cache and evaluates all tokens with AVX2/FMA SIMD
/// across CPU threads, writing row-major `[tokens, rows]` into `out` with optional `bias`.
pub fn project_batch(
    g: &mut Gguf,
    name: &str,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
    bias: Option<&[f32]>,
    budget: usize,
) -> Result<(), Error> {
    let t = g.tensors.get(name).ok_or(Error::Missing)?;
    if t.shape.len() != 2 {
        return Err(bad());
    }
    let cols = usize::try_from(t.shape[0]).map_err(|_| Error::Budget)?;
    let rows = usize::try_from(t.shape[1]).map_err(|_| Error::Budget)?;
    if tokens == 0
        || cols == 0
        || rows == 0
        || x.len() != tokens.checked_mul(cols).ok_or(Error::Budget)?
        || out.len() != tokens.checked_mul(rows).ok_or(Error::Budget)?
        || bias.is_some_and(|b| b.len() != rows || b.iter().any(|v| !v.is_finite()))
        || x.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let kind = t.kind;
    if !matches!(kind, 0 | 1 | 8 | 12 | 13 | 14 | 30) {
        return Err(Error::Unsupported);
    }
    let (n, s) = block_geometry(kind).ok_or(Error::Unsupported)?;
    let (n, s) = (n as usize, s as usize);
    if !cols.is_multiple_of(n) {
        return Err(bad());
    }
    let row_bytes = (cols / n).checked_mul(s).ok_or(Error::Budget)?;
    let tile_rows = (budget / row_bytes).min(rows).min(512);
    if tile_rows == 0 {
        return Err(Error::Budget);
    }
    let mut raw = vec![0u8; tile_rows * row_bytes];
    let mut tile_out = vec![0f32; tile_rows * tokens];
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(tile_rows).max(1);

    for base in (0..rows).step_by(tile_rows) {
        let m = (rows - base).min(tile_rows);
        g.read_range(name, (base as u64).checked_mul(row_bytes as u64).ok_or(Error::Budget)?, &mut raw[..m * row_bytes])?;
        let raw_slice = &raw[..m * row_bytes];
        let rows_per = m.div_ceil(threads);
        let failed = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            for (ci, out_chunk) in tile_out[..m * tokens].chunks_mut(rows_per * tokens).enumerate() {
                let r_start = ci * rows_per;
                let r_cnt = out_chunk.len() / tokens;
                let r_raw = &raw_slice[r_start * row_bytes..(r_start + r_cnt) * row_bytes];
                let failed_ref = &failed;
                scope.spawn(move || {
                    let mut w_row = vec![0f32; cols];
                    for r in 0..r_cnt {
                        let src = &r_raw[r * row_bytes..(r + 1) * row_bytes];
                        for (blk, dst) in src.chunks_exact(s).zip(w_row.chunks_exact_mut(n)) {
                            if decode(kind, blk, dst).is_err() {
                                failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                        }
                        let b = bias.map_or(0.0f32, |bv| bv[base + r_start + r]);
                        let dst_row = &mut out_chunk[r * tokens..(r + 1) * tokens];
                        for tok in 0..tokens {
                            let v = crate::simd::dot_f32(&x[tok * cols..(tok + 1) * cols], &w_row) + b;
                            if !v.is_finite() {
                                failed_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                                return;
                            }
                            dst_row[tok] = v;
                        }
                    }
                });
            }
        });
        if failed.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(bad());
        }
        for r in 0..m {
            let out_col = base + r;
            let src_row = &tile_out[r * tokens..(r + 1) * tokens];
            for tok in 0..tokens {
                out[tok * rows + out_col] = src_row[tok];
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_signed_and_shape() {
        let mut b = [0u8; 34];
        b[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        b[2] = 128;
        b[33] = 127;
        let mut y = [0.; 32];
        decode(8, &b, &mut y).unwrap();
        assert_eq!(y[0], -64.);
        assert_eq!(y[31], 63.5);
        assert!(decode(8, &b[..33], &mut y).is_err());
        assert!(decode(8, &b, &mut y[..31]).is_err());
    }
    #[test]
    fn grouped_k_matches_scalar_bitwise() {
        let mut seed = 42u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for kind in [12, 13] {
            let (_, size) = block_geometry(kind).unwrap();
            let mut b = vec![0u8; size as usize];
            let mut y = [0f32; 256];
            for i in 0..8192 {
                for v in &mut b { *v = next() as u8; }
                // Finite half scales, including both signs and signed zero.
                let d = if i % 17 == 0 { 0x8000 } else { next() as u16 & 0xfbff };
                let dm = if i % 19 == 0 { 0 } else { next() as u16 & 0xfbff };
                b[..2].copy_from_slice(&d.to_le_bytes());
                b[2..4].copy_from_slice(&dm.to_le_bytes());
                decode(kind, &b, &mut y).unwrap();
                let d = half(&b);
                let dm = half(&b[2..]);
                let s = &b[4..16];
                let q = &b[if kind == 13 { 48 } else { 16 }..];
                for (i, out) in y.iter().enumerate() {
                    let g = i / 32;
                    let j = i % 32;
                    let (sc, m) = sm(g, s);
                    let byte = q[(g / 2) * 32 + j];
                    let mut v = (byte >> (4 * (g % 2))) & 15;
                    if kind == 13 { v |= ((b[16 + j] >> g) & 1) << 4; }
                    let expected = (d * sc) * v as f32 - dm * m;
                    assert_eq!(out.to_bits(), expected.to_bits());
                }
            }
        }
    }
    #[test]
    fn grouped_q6_matches_scalar_bitwise() {
        let mut seed = 42u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut b = [0u8; 210];
        let mut y = [0f32; 256];
        for i in 0..8192 {
            for v in &mut b { *v = next() as u8; }
            let d = if i % 17 == 0 { 0x8000 } else { next() as u16 & 0xfbff };
            b[208..].copy_from_slice(&d.to_le_bytes());
            decode(14, &b, &mut y).unwrap();
            let d = half(&b[208..]);
            for (i, out) in y.iter().enumerate() {
                let c = i / 128;
                let g = (i % 128) / 32;
                let j = i % 32;
                let lo = b[c * 64 + (g % 2) * 32 + j] >> (4 * (g / 2));
                let hi = b[128 + c * 32 + j] >> (2 * g);
                let q = ((lo & 15) | ((hi & 3) << 4)) as i32 - 32;
                let expected = (d * (b[192 + i / 16] as i8) as f32) * q as f32;
                assert_eq!(out.to_bits(), expected.to_bits());
            }
        }
    }
    #[test]
    fn fused_q6_matches_materialized_dot() {
        let mut seed = 42u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut b = [0u8; 210];
        let mut x = [0f32; 256];
        let mut y = [0f32; 256];
        for i in 0..8192 {
            for v in &mut b { *v = next() as u8; }
            let d = if i % 17 == 0 { 0x8000 } else { next() as u16 & 0xfbff };
            b[208..].copy_from_slice(&d.to_le_bytes());
            for a in &mut x {
                *a = if i % 13 == 0 { -0.0 } else { (next() as i16) as f32 / 1024.0 };
            }
            decode(14, &b, &mut y).unwrap();
            let expected = x.iter().zip(y).map(|(&a, w)| a as f64 * w as f64).sum::<f64>();
            assert_eq!(dot_q6(&b, &x).to_bits(), expected.to_bits());
        }
        for d in [0x7c00u16, 0xfc00, 0x7e00] {
            b[208..].copy_from_slice(&d.to_le_bytes());
            assert!(decode(14, &b, &mut y).is_err());
            assert!(!dot_q6(&b, &x).is_finite());
        }
    }
    #[test]
    fn rejects_nan_and_unsupported() {
        assert!(decode(1, &[0, 126], &mut [0.]).is_err());
        assert!(decode(2, &[0; 18], &mut [0.; 32]).is_err());
    }
    #[test]
    fn project_batch_matches_single_project_and_gather_rows() {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("rupokar_ggquant_batch_{}.gguf", std::process::id()));
        // Build minimal GGUF v3 with 1 Q6_K matrix [256, 4] and 1 F32 vector [4]
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes());
        hdr.extend_from_slice(&2u64.to_le_bytes()); // n_tensors
        hdr.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        let write_str = |v: &mut Vec<u8>, s: &str| {
            v.extend_from_slice(&(s.len() as u64).to_le_bytes());
            v.extend_from_slice(s.as_bytes());
        };
        write_str(&mut hdr, "w");
        hdr.extend_from_slice(&2u32.to_le_bytes());
        hdr.extend_from_slice(&256u64.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes());
        hdr.extend_from_slice(&14u32.to_le_bytes());
        hdr.extend_from_slice(&0u64.to_le_bytes());
        write_str(&mut hdr, "b");
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&4u64.to_le_bytes());
        hdr.extend_from_slice(&0u32.to_le_bytes());
        let b_off = ((4 * 210 + 31) / 32 * 32) as u64;
        hdr.extend_from_slice(&b_off.to_le_bytes());
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let mut payload = vec![0u8; b_off as usize + 16];
        for r in 0..4 {
            let blk = &mut payload[r * 210..(r + 1) * 210];
            for (i, b) in blk[..208].iter_mut().enumerate() {
                *b = ((r * 37 + i * 13) % 251) as u8;
            }
            blk[208..210].copy_from_slice(&0x3000u16.to_le_bytes()); // 0.125
        }
        let bias = [0.25f32, -0.5, 1.0, 0.125];
        for (i, &v) in bias.iter().enumerate() {
            payload[b_off as usize + i * 4..b_off as usize + (i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }
        {
            let mut f = std::fs::File::create(&path).unwrap();
            f.write_all(&hdr).unwrap();
            f.write_all(&payload).unwrap();
        }
        let mut g = Gguf::open(&path, 1 << 20).unwrap();
        let bv = read_f32_vec(&mut g, "b", 4).unwrap();
        assert_eq!(bv, bias);
        let gathered = gather_rows(&mut g, "w", &[2, 0]).unwrap();
        assert_eq!(gathered.len(), 512);
        let mut row0 = [0f32; 256];
        decode(14, &payload[0..210], &mut row0).unwrap();
        assert_eq!(&gathered[256..512], &row0);

        let x: Vec<f32> = (0..3 * 256).map(|i| (((i * 19) % 41) as f32 - 20.0) * 0.05).collect();
        let mut out = vec![0f32; 3 * 4];
        project_batch(&mut g, "w", &x, 3, &mut out, Some(&bias), 1 << 20).unwrap();
        for tok in 0..3 {
            let single = project(&mut g, "w", &x[tok * 256..(tok + 1) * 256], 0, 4, 1 << 20).unwrap();
            for j in 0..4 {
                let exp = single[j] + bias[j];
                let got = out[tok * 4 + j];
                let tol = 1e-5 * exp.abs().max(1.0);
                assert!((got - exp).abs() <= tol, "tok={tok} j={j} got={got} exp={exp} diff={}", (got - exp).abs());
            }
        }
        let _ = std::fs::remove_file(&path);
    }
}
