//! Exact signed-byte dot product. AVX2 dispatch is guarded at runtime.
pub fn dot(a: &[i8], b: &[i8]) -> Option<i64> {
    if a.len() != b.len() {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: feature checked; function handles tails and never reads past either slice.
        return Some(unsafe { avx2(a, b) });
    }
    Some(scalar(a, b))
}
fn scalar(a: &[i8], b: &[i8]) -> i64 {
    a.iter().zip(b).map(|(&a, &b)| i64::from(a) * i64::from(b)).sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(a: &[i8], b: &[i8]) -> i64 {
    use std::arch::x86_64::*;
    let mut sum = 0i64;
    // Bound lane sums even for arbitrary length inputs.
    for (aa, bb) in a.chunks(65536).zip(b.chunks(65536)) {
        let n = aa.len() / 32 * 32;
        let mut low = _mm256_setzero_si256();
        let mut high = low;
        for i in (0..n).step_by(32) {
            let x = unsafe { _mm256_loadu_si256(aa.as_ptr().add(i).cast()) };
            let y = unsafe { _mm256_loadu_si256(bb.as_ptr().add(i).cast()) };
            low = _mm256_add_epi32(low, _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(x)),
                _mm256_cvtepi8_epi16(_mm256_castsi256_si128(y))));
            high = _mm256_add_epi32(high, _mm256_madd_epi16(
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(x)),
                _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(y))));
        }
        // At most 8192 products per lane: even -128 * -128 cannot overflow i32.
        let mut lanes = [0i32; 8];
        unsafe {
            _mm256_storeu_si256(lanes.as_mut_ptr().cast(), _mm256_add_epi32(low, high));
        }
        sum += lanes.into_iter().map(i64::from).sum::<i64>() + scalar(&aa[n..], &bb[n..]);
    }
    sum
}
/// Computes FP32 dot product using runtime-guarded AVX2+FMA when available.
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: feature checked; reads are strictly within slices a and b.
        return unsafe { dot_f32_avx2(a, b) };
    }
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len() / 8 * 8;
    let mut acc = _mm256_setzero_ps();
    for i in (0..n).step_by(8) {
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        let vb = unsafe { _mm256_loadu_ps(b.as_ptr().add(i)) };
        acc = _mm256_fmadd_ps(va, vb, acc);
    }
    let mut lanes = [0f32; 8];
    unsafe {
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
    }
    let mut sum = lanes.into_iter().sum::<f32>();
    for (&x, &y) in a[n..].iter().zip(&b[n..]) {
        sum = x.mul_add(y, sum);
    }
    sum
}
/// Four FP32 dot products sharing `a`; each result is bit-identical to `dot_f32(a, b[i])`.
pub fn dot4_f32(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
    debug_assert!(b.iter().all(|r| r.len() == a.len()));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: feature checked; reads are strictly within slices a and b[i], all of length a.len().
        return unsafe { dot4_f32_avx2(a, b) };
    }
    b.map(|r| a.iter().zip(r).map(|(&x, &y)| x * y).sum())
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot4_f32_avx2(a: &[f32], b: [&[f32]; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = a.len() / 8 * 8;
    let mut acc = [_mm256_setzero_ps(); 4];
    for i in (0..n).step_by(8) {
        let va = unsafe { _mm256_loadu_ps(a.as_ptr().add(i)) };
        for (k, row) in b.iter().enumerate() {
            let vb = unsafe { _mm256_loadu_ps(row.as_ptr().add(i)) };
            acc[k] = _mm256_fmadd_ps(va, vb, acc[k]);
        }
    }
    let mut out = [0f32; 4];
    for (k, row) in b.iter().enumerate() {
        let mut lanes = [0f32; 8];
        unsafe {
            _mm256_storeu_ps(lanes.as_mut_ptr(), acc[k]);
        }
        let mut sum = lanes.into_iter().sum::<f32>();
        for (&x, &y) in a[n..].iter().zip(&row[n..]) {
            sum = x.mul_add(y, sum);
        }
        out[k] = sum;
    }
    out
}
/// Computes `dst[i] = w[i].mul_add(scale, dst[i])` using runtime-guarded AVX2+FMA.
pub fn axpy_f32(dst: &mut [f32], w: &[f32], scale: f32) {
    debug_assert_eq!(dst.len(), w.len());
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: feature checked; reads and writes stay within slices dst and w.
        unsafe { axpy_f32_avx2(dst, w, scale) };
        return;
    }
    for (d, &wi) in dst.iter_mut().zip(w) {
        *d = wi.mul_add(scale, *d);
    }
}
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], w: &[f32], scale: f32) {
    use std::arch::x86_64::*;
    let n = dst.len() / 8 * 8;
    let vs = _mm256_set1_ps(scale);
    for i in (0..n).step_by(8) {
        let vw = unsafe { _mm256_loadu_ps(w.as_ptr().add(i)) };
        let vd = unsafe { _mm256_loadu_ps(dst.as_ptr().add(i)) };
        let out = _mm256_fmadd_ps(vw, vs, vd);
        unsafe { _mm256_storeu_ps(dst.as_mut_ptr().add(i), out) };
    }
    for (d, &wi) in dst[n..].iter_mut().zip(&w[n..]) {
        *d = wi.mul_add(scale, *d);
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parity() {
        for n in [0, 1, 15, 16, 17, 127, 256, 65537, 131072] {
            let a: Vec<i8> = (0..n).map(|i| (i * 37) as i8).collect();
            let b: Vec<i8> = (0..n).map(|i| (i * 73 + 9) as i8).collect();
            assert_eq!(dot(&a, &b), Some(scalar(&a, &b)));
        }
        let a = vec![-128; 131072];
        assert_eq!(dot(&a, &a), Some(2147483648));
        assert!(dot(&[1], &[]).is_none());
    }
    #[test]
    fn signed_byte_dot_dual_accumulator_boundaries() {
        let mut state = 42u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as i8
        };
        let a: Vec<_> = (0..131073).map(|_| next()).collect();
        let b: Vec<_> = (0..131073).map(|_| next()).collect();
        for n in (0..1000).chain([1024, 4096, 65535, 65536, 65537, 131072, 131073]) {
            assert_eq!(dot(&a[..n], &b[..n]), Some(scalar(&a[..n], &b[..n])));
        }
        let worst = vec![-128; 131073];
        assert_eq!(dot(&worst, &worst), Some(131073 * 16384));
    }
    #[test]
    fn dot4_matches_dot_bitwise() {
        for n in [0usize, 1, 7, 8, 9, 64, 1029] {
            let a: Vec<f32> = (0..n).map(|i| ((i * 17) % 53) as f32 / 26.0 - 1.0).collect();
            let rows: Vec<Vec<f32>> =
                (0..4).map(|k| (0..n).map(|i| ((i * 31 + k * 7) % 47) as f32 / 23.0 - 1.0).collect()).collect();
            let got = dot4_f32(&a, [&rows[0], &rows[1], &rows[2], &rows[3]]);
            for k in 0..4 {
                assert_eq!(got[k].to_bits(), dot_f32(&a, &rows[k]).to_bits(), "len={n} k={k}");
            }
        }
    }
    #[test]
    fn f32_dot_and_axpy_parity() {
        for n in [0usize, 1, 7, 8, 15, 16, 64, 513] {
            let a: Vec<f32> = (0..n).map(|i| ((i * 17) % 53) as f32 / 26.0 - 1.0).collect();
            let b: Vec<f32> = (0..n).map(|i| ((i * 31) % 47) as f32 / 23.0 - 1.0).collect();
            let got_dot = dot_f32(&a, &b);
            let exp_dot: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            assert!((f64::from(got_dot) - exp_dot).abs() < 1e-4, "dot_f32 len={n}: {got_dot} vs {exp_dot}");

            let mut dst_got = a.clone();
            axpy_f32(&mut dst_got, &b, 0.375);
            for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
                let exp = y.mul_add(0.375, x);
                assert!((dst_got[i] - exp).abs() < 1e-6, "axpy_f32 len={n} idx={i}");
            }
        }
    }
}
