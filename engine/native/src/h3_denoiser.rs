//! Bounded dense H3 token assembly and output heads.
//! Context must already be encoded by the text encoder. No reference/keyframe or sparse path yet.
use crate::{
    checkpoint::{Checkpoint, Error},
    h3_block::{self, Arena, Conditioning, Geometry, Projection},
    h3_checkpoint::{self, Request},
    packed::PackedLinear,
    packed_gpu::PackedBackend,
};
use std::time::Instant;
fn bad() -> Error {
    Error::Invalid("H3 sequence contract")
}
const H: usize = 5376;
const BUDGET: usize = 16 * 1024 * 1024;
pub const DEFAULT_BUDGET: usize = BUDGET;
fn product(s: &[usize]) -> Result<usize, Error> {
    s.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Error::Budget)
}
fn load(c: &mut Checkpoint, name: &str, shape: &[usize]) -> Result<Vec<f32>, Error> {
    if c.tensors().get(name).ok_or(Error::Missing)?.shape != shape {
        return Err(bad());
    }
    c.read_f32(name, BUDGET)
}
/// Stream floating point weight rows, reuse the row for every activation.
pub(crate) fn dense(
    c: &mut Checkpoint,
    name: &str,
    x: &[f32],
    k: usize,
    y: &mut [f32],
    n: usize,
    bias: Option<&[f32]>,
) -> Result<(), Error> {
    if k == 0
        || n == 0
        || !x.len().is_multiple_of(k)
        || x.len() / k * n != y.len()
        || bias.is_some_and(|b| b.len() != n)
    {
        return Err(bad());
    }
    let info = c.tensors().get(name).ok_or(Error::Missing)?;
    if info.shape != [n, k] {
        return Err(bad());
    }
    let dtype = info.dtype.clone();
    let stride = match dtype.as_str() {
        "F32" => 4,
        "F16" | "BF16" => 2,
        _ => return Err(Error::Unsupported),
    };
    let row_bytes = k.checked_mul(stride).ok_or(Error::Budget)?;
    let tile = (BUDGET / (row_bytes + k * 4)).min(n);
    if tile == 0 {
        return Err(Error::Budget);
    }
    let mut raw = vec![0; tile * row_bytes];
    let mut w = vec![0.; k];
    for start in (0..n).step_by(tile) {
        let count = (n - start).min(tile);
        c.read_range_cached(name, (start * row_bytes) as u64, &mut raw[..count * row_bytes])?;
        for (r, row) in raw[..count * row_bytes].chunks_exact(row_bytes).enumerate() {
            for (v, b) in w.iter_mut().zip(row.chunks_exact(stride)) {
                *v = if stride == 4 {
                    f32::from_le_bytes(b.try_into().unwrap())
                } else {
                    let bits = u16::from_le_bytes(b.try_into().unwrap());
                    if dtype == "BF16" {
                        f32::from_bits((bits as u32) << 16)
                    } else {
                        crate::checkpoint::half(bits)
                    }
                };
            }
            for (t, a) in x.chunks_exact(k).enumerate() {
                let v = a.iter().zip(&w).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
                    + bias.map_or(0., |b| b[start + r]);
                if !v.is_finite() {
                    return Err(bad());
                }
                y[t * n + start + r] = v;
            }
        }
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
fn project<'a, 'b>(
    c: &mut Checkpoint,
    p: &str,
    x: &[f32],
    k: usize,
    y: &mut [f32],
    n: usize,
    has_bias: bool,
    backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
    packed_count: &mut usize,
) -> Result<(), Error> {
    if c.tensors().contains_key(&format!("{p}.comfy_quant")) {
        if has_bias {
            return Err(Error::Unsupported);
        }
        let l = PackedLinear::open(c, p)?;
        if l.layout.cols != k || l.layout.rows != n {
            return Err(bad());
        }
        *packed_count += 1;
        match backend {
            Some(b) => l.batch_with_backend(c, x, y, packed_budget, b),
            None => l.batch_into(c, x, y, packed_budget),
        }
    } else {
        let b = if has_bias { Some(load(c, &format!("{p}.bias"), &[n])?) } else { None };
        dense(c, &format!("{p}.weight"), x, k, y, n, b.as_deref())
    }
}
pub fn patchify(v: &[f32], s: [usize; 4], inverse: bool) -> Result<Vec<f32>, Error> {
    let [c, t, h, w] = s;
    if s.contains(&0) || !h.is_multiple_of(2) || !w.is_multiple_of(2) || product(&s)? != v.len() {
        return Err(bad());
    }
    let mut out = vec![0.; v.len()];
    let mut i = 0;
    for f in 0..t {
        for y in (0..h).step_by(2) {
            for x in (0..w).step_by(2) {
                for ch in 0..c {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let j = ((ch * t + f) * h + y + dy) * w + x + dx;
                            if inverse {
                                out[j] = v[i]
                            } else {
                                out[i] = v[j]
                            }
                            i += 1;
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}
pub fn audio_pack(v: &[f32], frames: usize, inverse: bool) -> Result<Vec<f32>, Error> {
    if frames.checked_mul(64) != Some(v.len()) {
        return Err(bad());
    }
    let mut out = vec![0.; v.len()];
    for side in 0..2 {
        for t in 0..frames {
            for c in 0..32 {
                let a = (c * 2 + side) * frames + t;
                let b = (side * frames + t) * 32 + c;
                if inverse {
                    out[a] = v[b]
                } else {
                    out[b] = v[a]
                }
            }
        }
    }
    Ok(out)
}
fn norm(x: &mut [f32], w: &[f32]) {
    for r in x.chunks_exact_mut(w.len()) {
        let inv = (r.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / w.len() as f64 + 1e-5).sqrt().recip();
        for (v, &a) in r.iter_mut().zip(w) {
            *v = (*v as f64 * inv) as f32 * a;
        }
    }
}
fn refine<'a, 'b>(
    c: &mut Checkpoint,
    context: &[f32],
    mut backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
    packed_count: &mut usize,
) -> Result<Vec<f32>, Error> {
    let tokens = context.len() / 5120;
    let mut hidden = vec![0.; tokens * H];
    project(
        c,
        "condition_proj",
        context,
        5120,
        &mut hidden,
        H,
        true,
        backend.as_deref_mut(),
        packed_budget,
        packed_count,
    )?;
    let mut g = Geometry::h3();
    g.rope_pairs = 0;
    let mut arena = Arena::new(g, tokens, BUDGET).map_err(|_| Error::Budget)?;
    let mut m = vec![0.; 6 * H];
    m[2 * H..3 * H].fill(1.);
    m[5 * H..].fill(1.);
    let rows = vec![0; tokens];
    let mut i = 0;
    while c.tensors().contains_key(&format!("token_refiner.blocks.{i}.norm1.weight")) {
        if i >= 16 {
            return Err(bad());
        }
        let p = format!("token_refiner.blocks.{i}");
        let n1 = load(c, &format!("{p}.norm1.weight"), &[H])?;
        let n2 = load(c, &format!("{p}.norm2.weight"), &[H])?;
        let qn = load(c, &format!("{p}.attn.q_norm.weight"), &[128])?;
        let kn = load(c, &format!("{p}.attn.k_norm.weight"), &[128])?;
        let cond = Conditioning {
            norm1: &n1,
            norm2: &n2,
            q_norm: &qn,
            k_norm: &kn,
            angles: &[],
            modulation: &m,
            rows: &rows,
            epsilon: 1e-5,
        };
        let mut failure = None;
        let result = h3_block::forward(g, &mut hidden, &cond, &mut arena, |kind, x, k, y, n| {
            let suffix = match kind {
                Projection::Qkv => "attn.qkv_proj",
                Projection::AttentionOut => "attn.out_proj",
                Projection::FeedIn => "mlp.fc1",
                Projection::FeedOut => "mlp.fc2",
            };
            project(c, &format!("{p}.{suffix}"), x, k, y, n, false, backend.as_deref_mut(), packed_budget, packed_count)
                .map_err(|e| {
                    failure = Some(e);
                    crate::ops::Error::Shape
                })
        });
        if let Some(e) = failure {
            return Err(e);
        }
        result.map_err(|_| bad())?;
        i += 1;
    }
    if i != 2 {
        return Err(bad());
    }
    let w = load(c, "token_refiner.final_norm.weight", &[H])?;
    norm(&mut hidden, &w);
    Ok(hidden)
}
pub fn refine_context<'a, 'b>(
    c: &mut Checkpoint,
    context: &[f32],
    backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
) -> Result<(Vec<f32>, usize), Error> {
    if context.is_empty() || !context.len().is_multiple_of(5120) || packed_budget == 0 {
        return Err(bad());
    }
    let mut packed_count = 0usize;
    let hidden = refine(c, context, backend, packed_budget, &mut packed_count)?;
    Ok((hidden, packed_count))
}
/// Axis coordinates of one latent frame's 2x2-patch rows (upstream `_frame_grid`), area-normalized.
fn frame_axes(h: usize, w: usize) -> (Vec<f64>, Vec<f64>) {
    let area = (h as f64 * w as f64).sqrt();
    let axis = |d: usize| {
        let ratio = d as f64 / area;
        (0..d / 2).map(|i| (i as f64 * (ratio / (d / 2) as f64) + (1. - ratio) / 2.) * 32.).collect::<Vec<_>>()
    };
    (axis(h), axis(w))
}

#[allow(dead_code)]
pub(crate) fn positions(text: usize, s: [usize; 4], audio: usize) -> Vec<[f64; 3]> {
    positions_with_refs(text, &[], s, audio)
}

/// Upstream `PackedLayout` coordinates for `text | ref_img... | audio | video`.
/// `refs` holds each reference's latent `(h, w)`; a reference is one frame, occupies one time unit
/// starting at the text end, and the target timeline starts after the references.
/// With no references the target video uses the legacy incremental time accumulation (bit-stable null path);
/// with references it uses upstream's `origin + exclusive cumsum` form.
pub fn positions_with_refs(text: usize, refs: &[(usize, usize)], s: [usize; 4], audio: usize) -> Vec<[f64; 3]> {
    let spec: Vec<(usize, usize, Option<usize>)> = refs.iter().map(|&(h, w)| (h, w, None)).collect();
    positions_for_refs(text, &spec, s, audio)
}

/// Upstream `PackedLayout` coordinates for `text | keyframes (Some(frame_idx)) | ref_img (None) | audio | video`.
/// Keyframes anchor directly onto the target timeline at `origin + (5/3) * frame_index` with target spatial axes,
/// while reference sheets (`None`) occupy one time unit each starting at `text` before `origin`.
pub fn positions_for_refs(
    text: usize,
    refs: &[(usize, usize, Option<usize>)],
    s: [usize; 4],
    audio: usize,
) -> Vec<[f64; 3]> {
    let [_, t, h, w] = s;
    let (ys, xs) = frame_axes(h, w);
    let mut pos: Vec<_> = (0..text).map(|i| [i as f64, 0., 0.]).collect();
    let sheet_count = refs.iter().filter(|r| r.2.is_none()).count();
    let origin = text + sheet_count;
    let mut sheet_k = 0usize;
    for &(rh, rw, frame_idx) in refs {
        if let Some(f_idx) = frame_idx {
            let cursor = origin as f64 + (5.0 / 3.0) * f_idx as f64;
            let (kys, kxs) = if rh == h && rw == w { (ys.clone(), xs.clone()) } else { frame_axes(rh, rw) };
            for &y in &kys {
                for &x in &kxs {
                    pos.push([cursor, y, x]);
                }
            }
        } else {
            let cursor = (text + sheet_k) as f64;
            sheet_k += 1;
            let (rys, rxs) = frame_axes(rh, rw);
            for &y in &rys {
                for &x in &rxs {
                    pos.push([cursor, y, x]);
                }
            }
        }
    }
    for side in [xs[0], xs[xs.len() - 1]] {
        for i in 0..audio {
            pos.push([origin as f64 + i as f64, 0., side]);
        }
    }
    if refs.is_empty() {
        let mut time = text as f64;
        for f in 0..t {
            for &y in &ys {
                for &x in &xs {
                    pos.push([time, y, x]);
                }
            }
            time += 5. / 3. * if f.is_multiple_of(5) { 1. } else { 4. };
        }
    } else {
        let mut cum = 0f64;
        for f in 0..t {
            let time = origin as f64 + cum;
            for &y in &ys {
                for &x in &xs {
                    pos.push([time, y, x]);
                }
            }
            cum += 5. / 3. * if f.is_multiple_of(5) { 1. } else { 4. };
        }
    }
    pos
}

/// Upstream `visual_cond_noise_aug` default (`VISUAL_COND_TIMESTEP`): reference rows are blended with seeded noise,
/// and their adaLN timestep is `max(t, REF_NOISE_AUG)`.
pub const REF_NOISE_AUG: f32 = 0.999;

/// One reference or keyframe image latent, channel-major `[24, 1, h, w]`, normalized (see `video_vae_encoder`).
/// `frame_index = None` is a reference sheet (`ref2v`); `Some(idx)` anchors a keyframe (`fl2v`/`i2v`) at pixel frame `idx`.
#[derive(Debug, Clone, PartialEq)]
pub struct RefLatent {
    pub latent: Vec<f32>,
    pub h: usize,
    pub w: usize,
    pub frame_index: Option<usize>,
}

/// Validates reference latents and returns their total packed token count.
pub fn ref_tokens(refs: &[RefLatent]) -> Result<usize, Error> {
    let mut total = 0usize;
    for r in refs {
        if r.h == 0
            || r.w == 0
            || !r.h.is_multiple_of(2)
            || !r.w.is_multiple_of(2)
            || r.latent.len() != 24 * r.h * r.w
            || r.latent.iter().any(|v| !v.is_finite())
        {
            return Err(bad());
        }
        total = total.checked_add(r.h / 2 * (r.w / 2)).ok_or(Error::Budget)?;
    }
    Ok(total)
}

/// Mersenne Twister MT19937 as used by torch CPU generators.
struct Mt19937 {
    st: [u32; 624],
    at: usize,
}

impl Mt19937 {
    fn new(seed: u32) -> Self {
        let mut st = [0u32; 624];
        st[0] = seed;
        for j in 1..624 {
            st[j] = 1_812_433_253u32.wrapping_mul(st[j - 1] ^ (st[j - 1] >> 30)).wrapping_add(j as u32);
        }
        Self { st, at: 624 }
    }

    fn next_u32(&mut self) -> u32 {
        if self.at >= 624 {
            for i in 0..624 {
                let y = (self.st[i] & 0x8000_0000) | (self.st[(i + 1) % 624] & 0x7fff_ffff);
                let mut v = self.st[(i + 397) % 624] ^ (y >> 1);
                if y & 1 != 0 {
                    v ^= 0x9908_b0df;
                }
                self.st[i] = v;
            }
            self.at = 0;
        }
        let mut y = self.st[self.at];
        self.at += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// torch `uniform_real_distribution<float>(0, 1)`: 24 random mantissa bits.
    fn uniform_f32(&mut self) -> f32 {
        (self.next_u32() & ((1 << 24) - 1)) as f32 * (1.0f32 / (1u32 << 24) as f32)
    }
}

/// Box-Muller over one 16-value block, following torch's `normal_fill_16` (scalar float path).
fn normal_fill_16(d: &mut [f32]) {
    for j in 0..8 {
        let u1 = 1. - d[j];
        let u2 = d[j + 8];
        let radius = (-2. * u1.ln()).sqrt();
        let theta = (2.0f64 * std::f64::consts::PI * u2 as f64) as f32;
        d[j] = radius * theta.cos();
        d[j + 8] = radius * theta.sin();
    }
}

/// Bit-compatible (up to torch's vectorized libm rounding) with `torch.Generator("cpu").manual_seed(seed)`
/// followed by `torch.randn(n, dtype=torch.float32)` for `n >= 16`.
pub fn torch_randn_f32(n: usize, seed: u64) -> Vec<f32> {
    let mut mt = Mt19937::new(seed as u32);
    let mut d: Vec<f32> = (0..n).map(|_| mt.uniform_f32()).collect();
    let mut i = 0;
    while i + 16 <= n {
        normal_fill_16(&mut d[i..i + 16]);
        i += 16;
    }
    if !n.is_multiple_of(16) {
        let s = n - 16;
        for v in d[s..].iter_mut() {
            *v = mt.uniform_f32();
        }
        normal_fill_16(&mut d[s..]);
    }
    d
}

/// Upstream `_cond_video_rows` for reference latents: patchify, then `aug * r + (1 - aug) * noise`
/// where each reference restarts the same seeded noise stream. Returns `[sum(tokens), 96]`.
pub fn ref_patch_rows(refs: &[RefLatent], seed: u64) -> Result<Vec<f32>, Error> {
    ref_tokens(refs)?;
    let aug = REF_NOISE_AUG;
    let beta = (1.0f64 - aug as f64) as f32;
    let mut out = Vec::new();
    for r in refs {
        let p = patchify(&r.latent, [24, 1, r.h, r.w], false)?;
        let n = torch_randn_f32(p.len(), seed);
        out.extend(p.iter().zip(&n).map(|(&x, &e)| aug * x + beta * e));
    }
    Ok(out)
}

pub struct Input<'a> {
    pub context: &'a [f32],
    pub pre_refined: Option<&'a [f32]>,
    pub video: &'a [f32],
    pub video_shape: [usize; 4],
    pub audio: &'a [f32],
    pub audio_frames: usize,
    pub video_t: f32,
    pub audio_t: f32,
    pub head: usize,
    pub next_sigma: Option<f32>,
    pub max_blocks: usize,
    /// Reference image latents (image kind, one frame each). Empty = no reference conditioning.
    pub refs: &'a [RefLatent],
    /// Seed of the reference noise augmentation (upstream payload `seed`).
    pub ref_seed: u64,
}
#[derive(Debug, Clone, Copy, Default)]
pub struct StageTiming {
    pub refine_s: f64,
    pub blocks_s: f64,
    pub head_s: f64,
    pub packed_projections: usize,
}
pub struct Output {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    pub blocks: usize,
    pub tokens: usize,
    pub scratch_bytes: usize,
    pub complete: bool,
    pub timing: StageTiming,
}
#[allow(clippy::too_many_arguments)]
fn final_head<'a, 'b>(
    c: &mut Checkpoint,
    x: &[f32],
    t: f32,
    head: &str,
    features: usize,
    weights: &[f32],
    mut backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
    packed_count: &mut usize,
) -> Result<Vec<f32>, Error> {
    if x.is_empty() {
        return Ok(vec![]);
    }
    let table_info = c.tensors().get("adaln_t_table").ok_or(Error::Missing)?;
    let [grid, t_dim] = table_info.shape.as_slice() else {
        return Err(bad());
    };
    let (grid, t_dim) = (*grid, *t_dim);
    if grid < 2 || !matches!(t_dim, 8 | 16) {
        return Err(bad());
    }
    let table = load(c, "adaln_t_table", &[grid, t_dim])?;
    let pos = t * (grid - 1) as f32;
    let lo = (pos.floor() as usize).min(grid - 2);
    let f = pos - lo as f32;
    let coord: Vec<f32> = (0..t_dim)
        .map(|j| {
            let a = table[lo * t_dim + j];
            a + f * (table[(lo + 1) * t_dim + j] - a)
        })
        .collect();
    let mut m = vec![0.; 2 * H];
    project(
        c,
        "final_layer.adaln_proj.linear",
        &coord,
        t_dim,
        &mut m,
        2 * H,
        true,
        backend.as_deref_mut(),
        packed_budget,
        packed_count,
    )?;
    let w = load(c, "final_layer.norm.weight", &[H])?;
    let mut a = x.to_vec();
    norm(&mut a, &w);
    for r in a.as_chunks_mut::<H>().0 {
        for j in 0..H {
            r[j] = r[j] * (1. + m[H + j]) + m[j];
        }
    }
    let p = format!("final_layer.{head}");
    let info = c.tensors().get(&format!("{p}.weight")).ok_or(Error::Missing)?;
    let n = info.shape.first().copied().ok_or_else(bad)?;
    if !n.is_multiple_of(features) || weights.len() != n / features {
        return Err(bad());
    }
    let mut y = vec![0.; a.len() / H * n];
    project(c, &p, &a, H, &mut y, n, true, backend, packed_budget, packed_count)?;
    Ok(crate::pdd::combine(&y, features, weights)?.into_iter().map(|v| -v).collect())
}
/// Tiny CPU correctness path. Explicit token cap protects the host; not a production resolution.
pub fn forward(c: &mut Checkpoint, i: Input<'_>, on_block: impl FnMut(usize)) -> Result<Output, Error> {
    forward_with_backend(c, i, None, BUDGET, on_block)
}
/// Shared H3 denoiser dispatch supporting an optional packed GPU backend (no automatic fallback).
pub fn forward_with_backend<'a, 'b>(
    c: &mut Checkpoint,
    i: Input<'_>,
    backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
    on_block: impl FnMut(usize),
) -> Result<Output, Error> {
    forward_observed(c, i, backend, packed_budget, on_block, None)
}

pub type HiddenObserver<'a> = &'a mut dyn FnMut(usize, &[f32]);

pub fn forward_observed<'a, 'b>(
    c: &mut Checkpoint,
    i: Input<'_>,
    mut backend: Option<&'a mut (dyn PackedBackend + 'b)>,
    packed_budget: usize,
    mut on_block: impl FnMut(usize),
    mut observer: Option<HiddenObserver<'_>>,
) -> Result<Output, Error> {
    if packed_budget == 0 {
        return Err(Error::Budget);
    }
    let s = i.video_shape;
    if s[0] != 24
        || s.contains(&0)
        || !s[2].is_multiple_of(2)
        || !s[3].is_multiple_of(2)
        || product(&s)? != i.video.len()
        || i.context.is_empty()
        || !i.context.len().is_multiple_of(5120)
        || i.audio_frames.checked_mul(64) != Some(i.audio.len())
        || [i.video_t, i.audio_t].iter().any(|t| !t.is_finite() || !(0. ..=1.).contains(t))
        || i.max_blocks == 0
        || i.max_blocks > 50
    {
        return Err(bad());
    }
    let ref_count = ref_tokens(i.refs)?;
    let refs_hw: Vec<(usize, usize, Option<usize>)> = i.refs.iter().map(|r| (r.h, r.w, r.frame_index)).collect();
    let text = i.context.len() / 5120;
    let video_tokens = i.video.len() / 96;
    let audio_tokens = i.audio.len() / 32;
    let tokens = text
        .checked_add(ref_count)
        .and_then(|x| x.checked_add(video_tokens))
        .and_then(|x| x.checked_add(audio_tokens))
        .ok_or(Error::Budget)?;
    let token_limit = if backend.is_some() { 1024 } else { 16 };
    if tokens > token_limit {
        return Err(Error::Budget);
    }
    let has_audio = c.tensors().contains_key("audio_patch_proj.weight");
    if audio_tokens > 0 && !has_audio {
        return Err(bad());
    }
    let use_audio = audio_tokens > 0;
    let mut packed_projections = 0usize;
    let refine_start = Instant::now();
    let mut hidden = if let Some(pre) = i.pre_refined {
        if pre.len() != text * H || pre.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        pre.to_vec()
    } else {
        refine(c, i.context, backend.as_deref_mut(), packed_budget, &mut packed_projections)?
    };
    hidden.resize(tokens * H, 0.);
    if ref_count > 0 {
        project(
            c,
            "video_patch_proj",
            &ref_patch_rows(i.refs, i.ref_seed)?,
            96,
            &mut hidden[text * H..(text + ref_count) * H],
            H,
            true,
            backend.as_deref_mut(),
            packed_budget,
            &mut packed_projections,
        )?;
    }
    if use_audio {
        project(
            c,
            "audio_patch_proj",
            &audio_pack(i.audio, i.audio_frames, false)?,
            32,
            &mut hidden[(text + ref_count) * H..(text + ref_count + audio_tokens) * H],
            H,
            true,
            backend.as_deref_mut(),
            packed_budget,
            &mut packed_projections,
        )?;
    }
    project(
        c,
        "video_patch_proj",
        &patchify(i.video, s, false)?,
        96,
        &mut hidden[(text + ref_count + audio_tokens) * H..],
        H,
        true,
        backend.as_deref_mut(),
        packed_budget,
        &mut packed_projections,
    )?;
    let refine_s = refine_start.elapsed().as_secs_f64();
    if let Some(f) = observer.as_deref_mut() {
        f(0, &hidden);
    }
    let freq = load(c, "rope.inv_freq", &[16])?;
    let angles: Vec<f32> = positions_for_refs(text, &refs_hw, s, i.audio_frames)
        .iter()
        .flat_map(|p| p.iter().flat_map(|&v| freq.iter().map(move |&f| v as f32 * f)))
        .collect();
    // adaLN timesteps: video, audio, then the reference pin (only with references); mod row = timestep * 3 + tag
    let mut times = vec![i.video_t, i.audio_t];
    if ref_count > 0 {
        times.push(i.video_t.max(REF_NOISE_AUG));
    }
    let ref_row = |k: usize| 2 * 3 + k;
    let rows: Vec<usize> = (0..tokens)
        .map(|t| {
            if t < text {
                1
            } else if t < text + ref_count {
                ref_row(0)
            } else if t < text + ref_count + audio_tokens {
                5
            } else {
                0
            }
        })
        .collect();
    let g = Geometry::h3();
    let scratch_budget = if backend.is_some() { packed_budget.max(BUDGET) } else { BUDGET };
    let mut arena = Arena::new(g, tokens, scratch_budget).map_err(|_| Error::Budget)?;
    let blocks_start = Instant::now();
    for layer in 0..i.max_blocks {
        let req = Request { layer, times: &times, rows: &rows, angles: &angles, budget: BUDGET, batched: true };
        if let Some(b) = backend.as_deref_mut() {
            h3_checkpoint::forward_with(c, &mut hidden, &mut arena, req, |p, c, x, _, y, _| {
                packed_projections += 1;
                p.batch_with_backend(c, x, y, packed_budget, b)
            })?;
        } else {
            packed_projections += 4;
            h3_checkpoint::forward(c, &mut hidden, &mut arena, req)?;
        }
        if let Some(f) = observer.as_deref_mut() {
            f(layer + 1, &hidden);
        }
        on_block(layer + 1);
    }
    let blocks_s = blocks_start.elapsed().as_secs_f64();
    let head_start = Instant::now();
    let weights = match crate::pdd::Pdd::from_checkpoint(c)? {
        Some(p) => {
            if let Some(next) = i.next_sigma {
                p.coefficients(1. - i.video_t, next)?
            } else {
                let mut w = vec![0.; p.grid().len() - 1];
                if i.head >= w.len() {
                    return Err(bad());
                }
                w[0] = 1.;
                w[i.head] = 1.;
                w
            }
        }
        None => {
            if i.head != 0 {
                return Err(bad());
            }
            vec![1.]
        }
    };
    let video = patchify(
        &final_head(
            c,
            &hidden[(text + ref_count + audio_tokens) * H..],
            i.video_t,
            "video_out",
            96,
            &weights,
            backend.as_deref_mut(),
            packed_budget,
            &mut packed_projections,
        )?,
        s,
        true,
    )?;
    let audio = audio_pack(
        &final_head(
            c,
            &hidden[(text + ref_count) * H..(text + ref_count + audio_tokens) * H],
            i.audio_t,
            "audio_out",
            32,
            &[1.],
            backend,
            packed_budget,
            &mut packed_projections,
        )?,
        i.audio_frames,
        true,
    )?;
    let head_s = head_start.elapsed().as_secs_f64();
    Ok(Output {
        video,
        audio,
        blocks: i.max_blocks,
        tokens,
        scratch_bytes: arena.bytes(),
        complete: i.max_blocks == 50,
        timing: StageTiming { refine_s, blocks_s, head_s, packed_projections },
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn latent_roundtrip() {
        let v: Vec<f32> = (0..144).map(|i| i as f32).collect();
        let s = [3, 2, 4, 6];
        let p = patchify(&v, s, false).unwrap();
        assert_eq!(&p[..4], &[0., 1., 6., 7.]);
        assert_eq!(patchify(&p, s, true).unwrap(), v);
        let a: Vec<f32> = (0..192).map(|i| i as f32).collect();
        let b = audio_pack(&a, 3, false).unwrap();
        assert_eq!(&b[..4], &[0., 6., 12., 18.]);
        assert_eq!(audio_pack(&b, 3, true).unwrap(), a);
    }
    #[test]
    fn positions_reference() {
        let p = positions(2, [24, 2, 2, 4], 1);
        assert_eq!(p.len(), 8);
        assert_eq!(p[0], [0., 0., 0.]);
        assert_eq!(p[1], [1., 0., 0.]);
        assert_eq!(p[2][0], 2.);
        assert!((p[6][0] - (2. + 5. / 3.)).abs() < 1e-12);
    }
}

#[cfg(test)]
mod ref_tests {
    use super::*;

    #[test]
    fn mt19937_default_seed_first_output() {
        // standard MT19937 reference value for the default seed 5489
        let mut mt = Mt19937::new(5489);
        assert_eq!(mt.next_u32(), 3_499_211_612);
    }

    #[test]
    #[allow(clippy::excessive_precision)]
    fn torch_randn_matches_torch_seed42_tail_path() {
        // values from torch.Generator("cpu").manual_seed(42); torch.randn(40) (tail block recomputed, n % 16 != 0)
        let expect: [f32; 40] = [
            1.9269152879714966,
            1.4872840642929077,
            0.9007171988487244,
            -2.1055209636688232,
            0.6784183979034424,
            -1.2345448732376099,
            -0.04306747764348984,
            -1.6046669483184814,
            -0.7521352767944336,
            1.6487230062484741,
            -0.3924786448478699,
            -1.4036071300506592,
            -0.7278813123703003,
            -0.5594301819801331,
            -0.7688388824462891,
            0.7624453902244568,
            1.6423169374465942,
            -0.1595974713563919,
            -0.4973975419998169,
            0.439589262008667,
            -0.7581311464309692,
            1.078317642211914,
            0.8008005619049072,
            1.680620551109314,
            0.0349123440682888,
            0.3211030066013336,
            1.573600172996521,
            -0.8454674482345581,
            1.312307596206665,
            0.6871595978736877,
            -1.0891753435134888,
            -0.3552866280078888,
            -1.4180599451065063,
            0.8962683081626892,
            0.049905385822057724,
            2.2667179107666016,
            1.1789509057998657,
            -0.43445441126823425,
            -1.386365532875061,
            -1.2862155437469482,
        ];
        let got = torch_randn_f32(40, 42);
        for (g, e) in got.iter().zip(expect) {
            assert!((g - e).abs() < 1e-5, "{g} vs {e}");
        }
    }

    #[test]
    fn ref_tokens_validates_shape() {
        let ok = RefLatent { latent: vec![0.5; 24 * 18 * 32], h: 18, w: 32, frame_index: None };
        assert_eq!(ref_tokens(std::slice::from_ref(&ok)).unwrap(), 9 * 16);
        assert!(ref_tokens(&[RefLatent { latent: vec![0.; 24 * 3 * 4], h: 3, w: 4, frame_index: None }]).is_err());
        assert!(ref_tokens(&[RefLatent { latent: vec![0.; 10], h: 2, w: 2, frame_index: None }]).is_err());
        assert_eq!(ref_tokens(&[]).unwrap(), 0);
    }

    #[test]
    fn fl2v_keyframe_positions_anchor_first_and_last_frames() {
        let s = [24, 12, 4, 4]; // 39 pixel frames -> last frame_index = 38
        let p = positions_for_refs(5, &[(4, 4, Some(0)), (4, 4, Some(38))], s, 2);
        assert_eq!(p.len(), 65);
        assert!((p[5][0] - 5.0).abs() < 1e-12);
        assert!((p[9][0] - (5.0 + (5.0 / 3.0) * 38.0)).abs() < 1e-12);
        assert!((p[13][0] - 5.0).abs() < 1e-12);
        assert_eq!(p[17], p[5]);
    }

    #[test]
    fn no_refs_layout_is_legacy_positions() {
        let s = [24, 3, 4, 6];
        assert_eq!(positions(5, s, 2), positions_with_refs(5, &[], s, 2));
        // text 5, audio 4 rows, video 3*2*3 tokens
        assert_eq!(positions(5, s, 2).len(), 5 + 4 + 18);
    }

    #[test]
    fn ref_layout_orders_text_ref_audio_video() {
        let s = [24, 2, 4, 4];
        let p = positions_with_refs(3, &[(4, 2)], s, 1);
        // text 3 + ref 2*1 tokens + audio 2 + video 2*4 tokens
        assert_eq!(p.len(), 3 + 2 + 2 + 8);
        assert_eq!(p[3][0], 3.0); // reference sits on the time slot after the text
        assert_eq!(p[5][0], 4.0); // audio starts after the single reference
        assert_eq!(p[7][0], 4.0); // target video starts at the same origin
    }
}
