//! Dense H3 transformer block reference. Modulation rows are preprojected
//! (timestep * 3 + modality), six chunks: shift, scale, gate, shift, scale, gate.
//! Sparse/VSA, checkpoint projection dispatch and GPU execution are separate gates.
use crate::ops::Error;
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub rope_pairs: usize,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Qkv,
    AttentionOut,
    FeedIn,
    FeedOut,
}
impl Geometry {
    pub fn h3() -> Self {
        Self { hidden: 5376, heads: 56, head_dim: 128, ffn: 14336, rope_pairs: 48 }
    }
    fn sizes(self, tokens: usize) -> Result<[usize; 3], Error> {
        let inner = self.heads.checked_mul(self.head_dim).ok_or(Error::Shape)?;
        if tokens == 0 || self.hidden == 0 || inner == 0 || self.ffn == 0 || self.rope_pairs > self.head_dim / 2 {
            return Err(Error::Shape);
        }
        let max_proj = inner.checked_mul(3).ok_or(Error::Shape)?.max(self.ffn.checked_mul(2).ok_or(Error::Shape)?);
        Ok([
            tokens.checked_mul(self.hidden).ok_or(Error::Budget)?,
            tokens.checked_mul(max_proj).ok_or(Error::Budget)?,
            tokens.checked_mul(inner).ok_or(Error::Budget)?,
        ])
    }
    pub fn scratch_bytes(self, tokens: usize) -> Result<usize, Error> {
        self.sizes(tokens)?
            .into_iter()
            .try_fold(0usize, usize::checked_add)
            .and_then(|v| v.checked_mul(4))
            .ok_or(Error::Budget)
    }
}
/// One bounded allocation reused across all blocks of the same geometry and token count.
pub struct Arena {
    buf: Vec<f32>,
    sizes: [usize; 3],
}
impl Arena {
    pub fn new(g: Geometry, tokens: usize, budget: usize) -> Result<Self, Error> {
        let sizes = g.sizes(tokens)?;
        let bytes = g.scratch_bytes(tokens)?;
        if bytes > budget {
            return Err(Error::Budget);
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(bytes / 4).map_err(|_| Error::Budget)?;
        buf.resize(bytes / 4, 0.);
        Ok(Self { buf, sizes })
    }
    pub fn bytes(&self) -> usize {
        self.buf.len() * 4
    }
}
pub struct Conditioning<'a> {
    pub norm1: &'a [f32],
    pub norm2: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub angles: &'a [f32],
    pub modulation: &'a [f32],
    pub rows: &'a [usize],
    pub epsilon: f32,
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn norm(row: &mut [f32], w: &[f32], eps: f32) {
    let mean = row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / row.len() as f64;
    let inv = (mean + eps as f64).sqrt().recip();
    for (x, &w) in row.iter_mut().zip(w) {
        *x = (*x as f64 * inv) as f32 * w;
    }
}
fn modulate(src: &[f32], dst: &mut [f32], c: &Conditioning<'_>, h: usize, chunk: usize, weights: &[f32]) {
    for (t, (a, b)) in src.chunks_exact(h).zip(dst.chunks_exact_mut(h)).enumerate() {
        b.copy_from_slice(a);
        norm(b, weights, c.epsilon);
        let base = (c.rows[t] * 6 + chunk) * h;
        for (j, v) in b.iter_mut().enumerate() {
            *v = *v * (1. + c.modulation[base + h + j]) + c.modulation[base + j];
        }
    }
}
fn gated(dst: &mut [f32], delta: &[f32], c: &Conditioning<'_>, h: usize, chunk: usize) {
    for (t, (x, y)) in dst.chunks_exact_mut(h).zip(delta.chunks_exact(h)).enumerate() {
        let base = (c.rows[t] * 6 + chunk) * h;
        for (j, (a, b)) in x.iter_mut().zip(y).enumerate() {
            *a += *b * c.modulation[base + j];
        }
    }
}
fn rope(x: &mut [f32], angles: &[f32]) {
    for (i, &angle) in angles.iter().enumerate() {
        let (s, c) = angle.sin_cos();
        let a = x[i];
        let b = x[i + angles.len()];
        x[i] = a * c - b * s;
        x[i + angles.len()] = a * s + b * c;
    }
}
/// Projector writes the requested shape into a caller-owned slice. On error,
/// discard the current hidden state: the attention residual may already be applied.
pub fn forward(
    g: Geometry,
    hidden: &mut [f32],
    c: &Conditioning<'_>,
    arena: &mut Arena,
    mut project: impl FnMut(Projection, &[f32], usize, &mut [f32], usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let h = g.hidden;
    if h == 0 || hidden.is_empty() || !hidden.len().is_multiple_of(h) {
        return Err(Error::Shape);
    }
    let tokens = hidden.len() / h;
    let sizes = g.sizes(tokens)?;
    let inner = g.heads * g.head_dim;
    let row3 = 3 * inner;
    let mod_stride = h.checked_mul(6).ok_or(Error::Shape)?;
    if arena.sizes != sizes
        || c.norm1.len() != h
        || c.norm2.len() != h
        || c.q_norm.len() != g.head_dim
        || c.k_norm.len() != g.head_dim
        || c.rows.len() != tokens
        || c.angles.len() != tokens.checked_mul(g.rope_pairs).ok_or(Error::Shape)?
        || !c.modulation.len().is_multiple_of(mod_stride)
        || c.rows.iter().any(|&r| r >= c.modulation.len() / mod_stride)
        || !c.epsilon.is_finite()
        || c.epsilon <= 0.
    {
        return Err(Error::Shape);
    }
    if [hidden as &[f32], c.norm1, c.norm2, c.q_norm, c.k_norm, c.angles, c.modulation].iter().any(|v| !finite(v)) {
        return Err(Error::NonFinite);
    }
    let (normalized, rest) = arena.buf.split_at_mut(sizes[0]);
    let (projected, attended) = rest.split_at_mut(sizes[1]);
    modulate(hidden, normalized, c, h, 0, c.norm1);
    if !finite(normalized) {
        return Err(Error::NonFinite);
    }
    let qkv = &mut projected[..tokens * row3];
    qkv.fill(0.);
    project(Projection::Qkv, normalized, h, qkv, row3)?;
    if !finite(qkv) {
        return Err(Error::NonFinite);
    }
    for (t, row) in qkv.chunks_exact_mut(row3).enumerate() {
        let (q, rest) = row.split_at_mut(inner);
        let (k, _) = rest.split_at_mut(inner);
        let angles = &c.angles[t * g.rope_pairs..(t + 1) * g.rope_pairs];
        for x in q.chunks_exact_mut(g.head_dim) {
            norm(x, c.q_norm, c.epsilon);
            rope(x, angles);
        }
        for x in k.chunks_exact_mut(g.head_dim) {
            norm(x, c.k_norm, c.epsilon);
            rope(x, angles);
        }
    }
    if !finite(qkv) {
        return Err(Error::NonFinite);
    }
    // Online softmax, no token-by-token score matrix, Q/K/V remain in one allocation.
    let scale = (g.head_dim as f64).sqrt().recip();
    attended.fill(0.);
    for t in 0..tokens {
        for head in 0..g.heads {
            let off = head * g.head_dim;
            let query = &qkv[t * row3 + off..t * row3 + off + g.head_dim];
            let out = &mut attended[t * inner + off..t * inner + off + g.head_dim];
            let mut max = f64::NEG_INFINITY;
            let mut z = 0f64;
            for row in qkv.chunks_exact(row3) {
                let key = &row[inner + off..inner + off + g.head_dim];
                let value = &row[2 * inner + off..2 * inner + off + g.head_dim];
                let score = query.iter().zip(key).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() * scale;
                let m = max.max(score);
                let old = (max - m).exp();
                let new = (score - m).exp();
                z = z * old + new;
                for (o, &v) in out.iter_mut().zip(value) {
                    *o = (*o as f64 * old + v as f64 * new) as f32;
                }
                max = m;
            }
            for o in out {
                *o = (*o as f64 / z) as f32;
            }
        }
    }
    if !finite(attended) {
        return Err(Error::NonFinite);
    }
    normalized.fill(0.);
    project(Projection::AttentionOut, attended, inner, normalized, h)?;
    if !finite(normalized) {
        return Err(Error::NonFinite);
    }
    gated(hidden, normalized, c, h, 2);
    modulate(hidden, normalized, c, h, 3, c.norm2);
    if !finite(normalized) {
        return Err(Error::NonFinite);
    }
    let f = g.ffn;
    let ff = &mut projected[..tokens * 2 * f];
    ff.fill(0.);
    project(Projection::FeedIn, normalized, h, ff, 2 * f)?;
    if !finite(ff) {
        return Err(Error::NonFinite);
    }
    // Compact SwiGLU into the first half of the same scratch buffer.
    for t in 0..tokens {
        for j in 0..f {
            let gate = ff[t * 2 * f + j];
            let up = ff[t * 2 * f + f + j];
            ff[t * f + j] = (gate / (1. + (-gate).exp())) * up;
        }
    }
    if !finite(&ff[..tokens * f]) {
        return Err(Error::NonFinite);
    }
    normalized.fill(0.);
    project(Projection::FeedOut, &ff[..tokens * f], f, normalized, h)?;
    if !finite(normalized) {
        return Err(Error::NonFinite);
    }
    gated(hidden, normalized, c, h, 5);
    if !finite(hidden) {
        return Err(Error::NonFinite);
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scratch_contract() {
        let g = Geometry::h3();
        assert_eq!(g.scratch_bytes(1).unwrap(), 164864);
        assert!(Arena::new(g, 10, 164863).is_err());
        assert!(g.scratch_bytes(usize::MAX).is_err());
    }
    #[test]
    fn nonzero_gated_attention_and_swiglu() {
        let g = Geometry { hidden: 2, heads: 1, head_dim: 2, ffn: 2, rope_pairs: 1 };
        let mut arena = Arena::new(g, 2, 1024).unwrap();
        let mut hidden = [1., 2., 3., 4.];
        let weights = [1., 1.];
        let mut m = [0.; 24];
        m[4..6].fill(1.);
        m[10..12].fill(1.);
        m[12 + 4..12 + 6].fill(2.);
        m[12 + 10..24].fill(0.5);
        let c = Conditioning {
            norm1: &weights,
            norm2: &weights,
            q_norm: &weights,
            k_norm: &weights,
            angles: &[0.3, -0.2],
            modulation: &m,
            rows: &[0, 1],
            epsilon: 1e-5,
        };
        let project = |p: Projection, _: &[f32], _: usize, y: &mut [f32], _: usize| {
            match p {
                Projection::Qkv => y.copy_from_slice(&[1., 0., 1., 0., 2., 4., 1., 0., 1., 0., 2., 4.]),
                Projection::AttentionOut => y.copy_from_slice(&[2., 4., 2., 4.]),
                Projection::FeedIn => y.copy_from_slice(&[0., 1., 1., 2., 0., 1., 1., 2.]),
                Projection::FeedOut => y.copy_from_slice(&[1., 2., 1., 2.]),
            }
            Ok(())
        };
        forward(g, &mut hidden, &c, &mut arena, project).unwrap();
        assert_eq!(hidden, [4., 8., 7.5, 13.]);
    }

    #[test]
    fn dense_multihead_numpy_oracle() {
        let g = Geometry { hidden: 3, heads: 2, head_dim: 2, ffn: 3, rope_pairs: 1 };
        let v = |n: usize, s: usize| (0..n).map(|i| (((i * 17 + s * 11) % 31) as f32 - 15.) / 32.).collect::<Vec<_>>();
        let n = |count, seed| v(count, seed).into_iter().map(|x| 1. + x).collect::<Vec<_>>();
        let mut hidden = v(9, 1);
        let n1 = n(3, 2);
        let n2 = n(3, 3);
        let qn = n(2, 4);
        let kn = n(2, 5);
        let angles = v(3, 6);
        let modulation = v(36, 7);
        let weights = [v(36, 8), v(12, 9), v(18, 10), v(9, 11)];
        let c = Conditioning {
            norm1: &n1,
            norm2: &n2,
            q_norm: &qn,
            k_norm: &kn,
            angles: &angles,
            modulation: &modulation,
            rows: &[0, 1, 0],
            epsilon: 1e-5,
        };
        let mut arena = Arena::new(g, 3, 1024).unwrap();
        forward(g, &mut hidden, &c, &mut arena, |p, x, k, y, n| {
            let w = &weights[match p {
                Projection::Qkv => 0,
                Projection::AttentionOut => 1,
                Projection::FeedIn => 2,
                Projection::FeedOut => 3,
            }];
            y.copy_from_slice(&crate::ops::linear(x, w, None, k, n)?);
            Ok(())
        })
        .unwrap();
        let expected = [
            0.003949984,
            0.34456946,
            -0.17865401,
            -0.4163322,
            -0.050819486,
            -0.45805332,
            0.050371185,
            -0.25398245,
            0.3550963,
        ];
        let err = hidden.iter().zip(expected).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
        println!("Dense H3 block oracle max absolute error {err}");
        assert!(err < 2e-6);
    }
}
