//! Scalar CPU oracle operations. Optimized GPU kernels must match these semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    Shape,
    NonFinite,
    Budget,
}
fn alloc(n: usize) -> Result<Vec<f32>, Error> {
    let mut x = Vec::new();
    x.try_reserve_exact(n).map_err(|_| Error::Budget)?;
    x.resize(n, 0.0);
    Ok(x)
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|x| x.is_finite())
}
pub fn linear(x: &[f32], w: &[f32], bias: Option<&[f32]>, input: usize, output: usize) -> Result<Vec<f32>, Error> {
    if input == 0
        || output == 0
        || !x.len().is_multiple_of(input)
        || input.checked_mul(output) != Some(w.len())
        || bias.is_some_and(|b| b.len() != output)
    {
        return Err(Error::Shape);
    }
    if !finite(x) || !finite(w) || bias.is_some_and(|b| !finite(b)) {
        return Err(Error::NonFinite);
    }
    let mut y = alloc((x.len() / input).checked_mul(output).ok_or(Error::Shape)?)?;
    for (src, dst) in x.chunks_exact(input).zip(y.chunks_exact_mut(output)) {
        for (i, (row, val)) in w.chunks_exact(input).zip(dst).enumerate() {
            *val = src.iter().zip(row).map(|(a, b)| a * b).sum::<f32>() + bias.map_or(0.0, |b| b[i]);
        }
    }
    if !finite(&y) {
        return Err(Error::NonFinite);
    }
    Ok(y)
}
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Result<Vec<f32>, Error> {
    let d = weight.len();
    if d == 0 || !x.len().is_multiple_of(d) || !eps.is_finite() || eps <= 0.0 {
        return Err(Error::Shape);
    }
    if !finite(x) || !finite(weight) {
        return Err(Error::NonFinite);
    }
    let mut y = alloc(x.len())?;
    for (src, dst) in x.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let variance = src.iter().map(|a| a * a).sum::<f32>() / d as f32;
        if !variance.is_finite() {
            return Err(Error::NonFinite);
        }
        let scale = (variance + eps).sqrt().recip();
        for ((v, &a), &w) in dst.iter_mut().zip(src).zip(weight) {
            *v = a * scale * w;
        }
    }
    if !finite(&y) {
        return Err(Error::NonFinite);
    }
    Ok(y)
}
/// One attention head, arbitrary Q/K sequence lengths; no quadratic score allocation.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], d: usize) -> Result<Vec<f32>, Error> {
    if d == 0
        || q.is_empty()
        || k.is_empty()
        || !q.len().is_multiple_of(d)
        || !k.len().is_multiple_of(d)
        || k.len() != v.len()
    {
        return Err(Error::Shape);
    }
    if !finite(q) || !finite(k) || !finite(v) {
        return Err(Error::NonFinite);
    }
    let mut y = alloc(q.len())?;
    let scale = (d as f32).sqrt().recip();
    for (query, out) in q.chunks_exact(d).zip(y.chunks_exact_mut(d)) {
        let mut max = f32::NEG_INFINITY;
        let mut z = 0.0;
        for (key, val) in k.chunks_exact(d).zip(v.chunks_exact(d)) {
            let score = query.iter().zip(key).map(|(a, b)| a * b).sum::<f32>() * scale;
            if !score.is_finite() {
                return Err(Error::NonFinite);
            }
            let m = max.max(score);
            let old = (max - m).exp();
            let new = (score - m).exp();
            z = z * old + new;
            for (o, &v) in out.iter_mut().zip(val) {
                *o = *o * old + v * new;
            }
            max = m;
        }
        for o in out {
            *o /= z;
        }
    }
    if !finite(&y) {
        return Err(Error::NonFinite);
    }
    Ok(y)
}
