//! Qwen3-VL vision tower (image -> merged visual tokens + DeepStack features), FP32 CPU reference.
//!
//! Follows ComfyUI `comfy/text_encoders/qwen35.py` (`Qwen35VisionModel`), `qwen3vl.py`
//! (`Qwen3VLVisionModel`, `Qwen3VLDeepstackMerger`, `Qwen3VL.preprocess_embed`) and `qwen_vl.py`
//! (`process_qwen2vl_images`, `qwen2vl_patchify`):
//!
//! 1. RGB8 / 255 -> `smart_resize` (factor patch*merge, Python round-half-even) -> bilinear
//!    (`align_corners=False`, no antialias) -> `(x - 0.5) / 0.5` -> frame repeated `temporal` times
//!    -> patches ordered `(merge-block row, merge-block col, intra row, intra col)`, each patch
//!    flattened `(channel, frame, y, x)`.
//! 2. Patch embed (the Conv3d with kernel == stride is a linear over the flattened patch) + learned
//!    position table bilinearly resampled to the patch grid (`fast_pos_embed_interpolate`).
//! 3. `depth` pre-norm blocks: LayerNorm(eps 1e-6) -> qkv -> 2D rotary (split half, theta 1e4,
//!    row freqs then column freqs) -> full attention over the image -> proj; LayerNorm -> fc1 ->
//!    tanh GELU -> fc2.
//! 4. After the DeepStack blocks: concat each 2x2 patch group, LayerNorm over the 4*hidden vector,
//!    fc1, exact GELU, fc2. Final merger: LayerNorm per patch, concat 2x2, fc1, exact GELU, fc2.
//!
//! Structure is read from tensor shapes; the head count (16) and the DeepStack layer indexes
//! (by depth) come from ComfyUI's `QWEN3VL_VISION*` tables, since the weights do not carry them.
//! Weights are widened to f32 block by block, so peak memory stays near one block.
use crate::checkpoint::{Checkpoint, Error};
use std::time::Instant;

/// `process_qwen2vl_images` defaults.
pub const MIN_PIXELS: usize = 3136;
pub const MAX_PIXELS: usize = 12_845_056;
/// `QWEN3VL_VISION_COMMON["num_heads"]`, shared by every Qwen3-VL size.
pub const NUM_HEADS: usize = 16;
const LN_EPS: f64 = 1e-6;
const ROPE_THETA: f64 = 10_000.0;
/// Qwen3-VL preprocess mean/std (maps [0, 1] to [-1, 1]).
const IMAGE_MEAN: f32 = 0.5;
const IMAGE_STD: f32 = 0.5;
const WEIGHT_BUDGET: usize = 256 << 20;
const PREFIXES: [&str; 2] = ["model.visual.", "visual."];

fn invalid(msg: &'static str) -> Error {
    Error::Invalid(msg)
}

/// Tower hyperparameters, inferred from a checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub prefix: String,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub depth: usize,
    pub in_channels: usize,
    pub temporal: usize,
    pub patch: usize,
    pub merge: usize,
    pub num_pos: usize,
    pub out_hidden: usize,
    pub deepstack: Vec<usize>,
}

/// DeepStack layer indexes from ComfyUI `QWEN3VL_VISION` (2B/4B: depth 24, 8B/32B: depth 27).
pub fn deepstack_indexes(depth: usize) -> Option<Vec<usize>> {
    match depth {
        24 => Some(vec![5, 11, 17]),
        27 => Some(vec![8, 16, 24]),
        _ => None,
    }
}

impl Config {
    pub fn from_checkpoint(c: &Checkpoint) -> Result<Self, Error> {
        let t = c.tensors();
        let prefix = PREFIXES
            .iter()
            .find(|p| t.contains_key(&format!("{p}patch_embed.proj.weight")))
            .ok_or(Error::Missing)?
            .to_string();
        let shape = |k: &str| t.get(&format!("{prefix}{k}")).map(|i| i.shape.clone()).ok_or(Error::Missing);
        let pe = shape("patch_embed.proj.weight")?;
        if pe.len() != 5 || pe[3] != pe[4] {
            return Err(invalid("patch_embed shape"));
        }
        let (hidden, in_channels, temporal, patch) = (pe[0], pe[1], pe[2], pe[3]);
        let depth = (0..).take_while(|i| t.contains_key(&format!("{prefix}blocks.{i}.norm1.weight"))).count();
        let intermediate = shape("blocks.0.mlp.linear_fc1.weight")?[0];
        let pos = shape("pos_embed.weight")?;
        let fc1 = shape("merger.linear_fc1.weight")?;
        let fc2 = shape("merger.linear_fc2.weight")?;
        let ratio = fc1[1].checked_div(hidden).ok_or(invalid("hidden"))?;
        let merge = (1..=4).find(|m| m * m == ratio).ok_or(invalid("merger width"))?;
        let ds_count =
            (0..).take_while(|i| t.contains_key(&format!("{prefix}deepstack_merger_list.{i}.norm.weight"))).count();
        let deepstack = if ds_count == 0 { Vec::new() } else { deepstack_indexes(depth).ok_or(Error::Unsupported)? };
        if deepstack.len() != ds_count {
            return Err(invalid("deepstack merger count"));
        }
        let side = (pos[0] as f64).sqrt() as usize;
        let cfg = Config {
            prefix,
            hidden,
            heads: NUM_HEADS,
            intermediate,
            depth,
            in_channels,
            temporal,
            patch,
            merge,
            num_pos: pos[0],
            out_hidden: fc2[0],
            deepstack,
        };
        if depth == 0
            || in_channels != 3
            || !hidden.is_multiple_of(NUM_HEADS)
            || !(hidden / NUM_HEADS).is_multiple_of(4)
            || side * side != cfg.num_pos
            || pos[1] != hidden
        {
            return Err(invalid("vision config"));
        }
        Ok(cfg)
    }
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal * self.patch * self.patch
    }
    pub fn grid_side(&self) -> usize {
        (self.num_pos as f64).sqrt() as usize
    }
}

/// Python `round()` on a non-negative float: ties go to the even integer.
pub fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

/// `qwen_vl.smart_resize`: target (height, width), multiples of `factor`, pixels within [min, max].
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    let mut h_bar = round_half_even(h / f) * f;
    let mut w_bar = round_half_even(w / f) * f;
    if h_bar * w_bar > max_pixels as f64 {
        let beta = ((h * w) / max_pixels as f64).sqrt();
        h_bar = f.max((h / beta / f).floor() * f);
        w_bar = f.max((w / beta / f).floor() * f);
    } else if h_bar * w_bar < min_pixels as f64 {
        let beta = (min_pixels as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    (h_bar as usize, w_bar as usize)
}

/// torch `F.interpolate(mode="bilinear", align_corners=False, antialias=False)` on `[c][h][w]`.
pub fn resize_bilinear(src: &[f32], c: usize, h: usize, w: usize, oh: usize, ow: usize) -> Vec<f32> {
    // torch area_pixel_compute_scale with an explicit size: in/out as float, source index clamped at 0.
    let axis = |input: usize, output: usize| -> Vec<(usize, usize, f32, f32)> {
        let scale = input as f32 / output as f32;
        (0..output)
            .map(|d| {
                let s = (scale * (d as f32 + 0.5) - 0.5).max(0.0);
                let i0 = (s as usize).min(input - 1);
                let i1 = i0 + usize::from(i0 < input - 1);
                let l1 = s - i0 as f32;
                (i0, i1, 1.0 - l1, l1)
            })
            .collect()
    };
    let (ys, xs) = (axis(h, oh), axis(w, ow));
    let mut out = vec![0f32; c * oh * ow];
    for ch in 0..c {
        let plane = &src[ch * h * w..(ch + 1) * h * w];
        for (oy, &(y0, y1, h0, h1)) in ys.iter().enumerate() {
            for (ox, &(x0, x1, w0, w1)) in xs.iter().enumerate() {
                let top = w0 * plane[y0 * w + x0] + w1 * plane[y0 * w + x1];
                let bot = w0 * plane[y1 * w + x0] + w1 * plane[y1 * w + x1];
                out[(ch * oh + oy) * ow + ox] = h0 * top + h1 * bot;
            }
        }
    }
    out
}

/// Flattened patches `[tokens][patch_dim]` in merge order and the patch grid `(t, h, w)`.
#[derive(Debug, Clone, PartialEq)]
pub struct Patches {
    pub data: Vec<f32>,
    pub grid: [usize; 3],
}

/// `qwen2vl_patchify` for one still image: `chw` is the normalized `[3][h][w]` frame, repeated
/// `temporal` times. Row = (bh, bw, mh, mw); column = (channel, frame, py, px).
pub fn patchify(chw: &[f32], h: usize, w: usize, cfg: &Config) -> Result<Patches, Error> {
    let (p, m, c, t) = (cfg.patch, cfg.merge, cfg.in_channels, cfg.temporal);
    if !h.is_multiple_of(p * m) || !w.is_multiple_of(p * m) || chw.len() != c * h * w {
        return Err(invalid("patchify shape"));
    }
    let (gh, gw) = (h / p, w / p);
    let dim = cfg.patch_dim();
    let mut data = Vec::with_capacity(gh * gw * dim);
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    let (py0, px0) = ((bh * m + mh) * p, (bw * m + mw) * p);
                    for ch in 0..c {
                        for _frame in 0..t {
                            for py in 0..p {
                                let row = (ch * h + py0 + py) * w + px0;
                                data.extend_from_slice(&chw[row..row + p]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(Patches { data, grid: [1, gh, gw] })
}

/// `process_qwen2vl_images` with Qwen3-VL mean/std 0.5: RGB8 `[h][w][3]` -> patches.
pub fn preprocess_rgb(rgb: &[u8], w: usize, h: usize, cfg: &Config) -> Result<Patches, Error> {
    if w == 0 || h == 0 || rgb.len() != w * h * 3 {
        return Err(invalid("rgb shape"));
    }
    let plane = w * h;
    let mut chw = vec![0f32; 3 * plane];
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
        for ch in 0..3 {
            chw[ch * plane + i] = f32::from(px[ch]) / 255.0;
        }
    }
    let (oh, ow) = smart_resize(h, w, cfg.patch * cfg.merge, MIN_PIXELS, MAX_PIXELS);
    let mut img = resize_bilinear(&chw, 3, h, w, oh, ow);
    for v in &mut img {
        *v = (*v - IMAGE_MEAN) / IMAGE_STD;
    }
    patchify(&img, oh, ow, cfg)
}

/// Raster index `y * gw + x` of each token in merge order (bh, bw, mh, mw).
pub fn merge_order(gh: usize, gw: usize, m: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(gh * gw);
    for bh in 0..gh / m {
        for bw in 0..gw / m {
            for mh in 0..m {
                for mw in 0..m {
                    out.push((bh * m + mh) * gw + bw * m + mw);
                }
            }
        }
    }
    out
}

/// `rot_pos_emb` position ids: (row, col) of each token in merge order.
pub fn rot_pos_ids(gh: usize, gw: usize, m: usize) -> Vec<[usize; 2]> {
    merge_order(gh, gw, m).into_iter().map(|r| [r / gw, r % gw]).collect()
}

/// `torch.linspace(start, end, steps)` in float32 (ATen CPU kernel: halves meet in the middle).
pub fn linspace_f32(start: f32, end: f32, steps: usize) -> Vec<f32> {
    match steps {
        0 => Vec::new(),
        1 => vec![start],
        _ => {
            let step = (end - start) / (steps - 1) as f32;
            let half = steps / 2;
            (0..steps)
                .map(|i| if i < half { start + step * i as f32 } else { end - step * (steps - i - 1) as f32 })
                .collect()
        }
    }
}

/// `fast_pos_embed_interpolate` taps for a `gh x gw` grid in raster order: table indexes
/// (floor/floor, floor/ceil, ceil/floor, ceil/ceil) and float32 weights.
pub fn pos_interp(gh: usize, gw: usize, side: usize) -> Vec<([usize; 4], [f32; 4])> {
    let axis = |n: usize| -> Vec<(usize, usize, f32)> {
        linspace_f32(0.0, (side - 1) as f32, n)
            .into_iter()
            .map(|v| {
                let f = v as i32 as usize;
                (f, (f + 1).min(side - 1), v - f as f32)
            })
            .collect()
    };
    let (hs, ws) = (axis(gh), axis(gw));
    let mut out = Vec::with_capacity(gh * gw);
    for &(hf, hc, dh) in &hs {
        for &(wf, wc, dw) in &ws {
            out.push((
                [hf * side + wf, hf * side + wc, hc * side + wf, hc * side + wc],
                [(1.0 - dh) * (1.0 - dw), (1.0 - dh) * dw, dh * (1.0 - dw), dh * dw],
            ));
        }
    }
    out
}

/// Rotary cos/sin per token in merge order, `[tokens][head_dim / 2]`: the first quarter of the
/// head uses the row position, the second the column (`emb = cat(rot, rot)`, split-half rotation).
pub fn rope_tables(gh: usize, gw: usize, m: usize, head_dim: usize) -> (Vec<f32>, Vec<f32>) {
    let dim = head_dim / 2; // Qwen35VisionRotaryEmbedding dim
    let inv: Vec<f32> = (0..dim)
        .step_by(2)
        .map(|i| {
            let e = (i as f32 / dim as f32) as f64;
            1.0f32 / (ROPE_THETA.powf(e) as f32)
        })
        .collect();
    let q = inv.len();
    let ids = rot_pos_ids(gh, gw, m);
    let mut cos = Vec::with_capacity(ids.len() * dim);
    let mut sin = Vec::with_capacity(ids.len() * dim);
    for [r, c] in ids {
        for (axis_pos, k) in [(r, 0usize), (c, 1)].into_iter().flat_map(|(p, a)| (0..q).map(move |k| (p, a * q + k))) {
            let f = axis_pos as f32 * inv[k % q];
            cos.push(f64::from(f).cos() as f32);
            sin.push(f64::from(f).sin() as f32);
        }
    }
    (cos, sin)
}

/// GELU, tanh approximation (`F.gelu(approximate="tanh")`).
pub fn gelu_tanh(x: f32) -> f32 {
    let x = f64::from(x);
    let k = (2.0 / std::f64::consts::PI).sqrt();
    (0.5 * x * (1.0 + (k * (x + 0.044_715 * x * x * x)).tanh())) as f32
}

/// Exact GELU (`F.gelu`): `0.5 x (1 + erf(x / sqrt 2))`.
pub fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// erf in f64: Maclaurin series below 3, erfc continued fraction above (both ~1e-15 relative).
pub fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return f64::NAN;
    }
    let two_over_sqrt_pi = 2.0 / std::f64::consts::PI.sqrt();
    let v = if a < 3.0 {
        let (mut term, mut sum, x2) = (a, a, a * a);
        for n in 1..200 {
            term *= -x2 / n as f64;
            let t = term / (2 * n + 1) as f64;
            sum += t;
            if t.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        two_over_sqrt_pi * sum
    } else if a < 9.0 {
        // erfc(a) = exp(-a^2)/sqrt(pi) / (a + (1/2)/(a + 1/(a + (3/2)/(a + ...)))), evaluated bottom-up.
        let mut f = a;
        for k in (1..80).rev() {
            f = a + (k as f64 / 2.0) / f;
        }
        1.0 - (-a * a).exp() / std::f64::consts::PI.sqrt() / f
    } else {
        1.0
    };
    v.copysign(x)
}

/// LayerNorm over rows of `width`, statistics in f64.
fn layer_norm(x: &[f32], width: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for (src, dst) in x.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let n = width as f64;
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
        let var = src.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / n;
        let inv = 1.0 / (var + LN_EPS).sqrt();
        for ((d, &s), (&g, &bt)) in dst.iter_mut().zip(src).zip(w.iter().zip(b)) {
            *d = ((f64::from(s) - mean) * inv * f64::from(g) + f64::from(bt)) as f32;
        }
    }
    out
}

fn threads(work: usize) -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get()).min(work).max(1)
}

/// `y[r][o] = b[o] + x[r] . w[o]`, `w` row-major `[out][inp]`. Threads own output-feature slabs;
/// each output is one `dot_f32`-equivalent sum, so results do not depend on the thread count.
pub fn linear(x: &[f32], rows: usize, inp: usize, w: &[f32], b: Option<&[f32]>, out: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * inp);
    assert_eq!(w.len(), out * inp);
    const ROW_BLOCK: usize = 32;
    let n_threads = threads(out.div_ceil(4));
    let per = out.div_ceil(n_threads).div_ceil(4) * 4;
    let mut y = vec![0f32; rows * out];
    let slabs: Vec<Vec<f32>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..out.div_ceil(per))
            .map(|ti| {
                scope.spawn(move || {
                    let (o0, o1) = (ti * per, ((ti + 1) * per).min(out));
                    let width = o1 - o0;
                    let mut slab = vec![0f32; rows * width];
                    for r0 in (0..rows).step_by(ROW_BLOCK) {
                        let r1 = (r0 + ROW_BLOCK).min(rows);
                        let mut o = o0;
                        while o < o1 {
                            if o + 4 <= o1 {
                                let wr = [0, 1, 2, 3].map(|k| &w[(o + k) * inp..(o + k + 1) * inp]);
                                for r in r0..r1 {
                                    let d = crate::simd::dot4_f32(&x[r * inp..(r + 1) * inp], wr);
                                    slab[r * width + o - o0..r * width + o - o0 + 4].copy_from_slice(&d);
                                }
                                o += 4;
                            } else {
                                let wr = &w[o * inp..(o + 1) * inp];
                                for r in r0..r1 {
                                    slab[r * width + o - o0] = crate::simd::dot_f32(&x[r * inp..(r + 1) * inp], wr);
                                }
                                o += 1;
                            }
                        }
                    }
                    slab
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("linear worker")).collect()
    });
    for (ti, slab) in slabs.iter().enumerate() {
        let o0 = ti * per;
        let width = slab.len() / rows.max(1);
        for r in 0..rows {
            y[r * out + o0..r * out + o0 + width].copy_from_slice(&slab[r * width..(r + 1) * width]);
        }
    }
    if let Some(b) = b {
        for row in y.chunks_exact_mut(out) {
            for (v, &bb) in row.iter_mut().zip(b) {
                *v += bb;
            }
        }
    }
    y
}

/// Split-half rotary on one head vector: `out1 = x1 cos - x2 sin`, `out2 = x2 cos + x1 sin`.
fn rope_head(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = x.len() / 2;
    let (x1, x2) = x.split_at_mut(half);
    for i in 0..half {
        let (a, b) = (x1[i], x2[i]);
        x1[i] = a * cos[i] + b * -sin[i];
        x2[i] = b * cos[i] + a * sin[i];
    }
}

/// Full (unmasked) multi-head attention over one image. `qkv` is `[n][3][heads][hd]`; returns `[n][heads*hd]`.
fn attention(qkv: &[f32], n: usize, heads: usize, hd: usize, cos: &[f32], sin: &[f32]) -> Vec<f32> {
    let hidden = heads * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let n_threads = threads(heads);
    let per = heads.div_ceil(n_threads);
    let mut by_head = vec![0f32; heads * n * hd];
    std::thread::scope(|scope| {
        for (ci, chunk) in by_head.chunks_mut(per * n * hd).enumerate() {
            scope.spawn(move || {
                let mut q = vec![0f32; n * hd];
                let mut k = vec![0f32; n * hd];
                let mut v = vec![0f32; n * hd];
                let mut s = vec![0f32; n];
                for (j, out) in chunk.chunks_mut(n * hd).enumerate() {
                    let h = ci * per + j;
                    for t in 0..n {
                        let base = t * 3 * hidden + h * hd;
                        q[t * hd..(t + 1) * hd].copy_from_slice(&qkv[base..base + hd]);
                        k[t * hd..(t + 1) * hd].copy_from_slice(&qkv[base + hidden..base + hidden + hd]);
                        v[t * hd..(t + 1) * hd].copy_from_slice(&qkv[base + 2 * hidden..base + 2 * hidden + hd]);
                        let (c, sn) = (&cos[t * hd / 2..(t + 1) * hd / 2], &sin[t * hd / 2..(t + 1) * hd / 2]);
                        rope_head(&mut q[t * hd..(t + 1) * hd], c, sn);
                        rope_head(&mut k[t * hd..(t + 1) * hd], c, sn);
                    }
                    for i in 0..n {
                        let qi = &q[i * hd..(i + 1) * hd];
                        let mut max = f32::NEG_INFINITY;
                        for (jj, sj) in s.iter_mut().enumerate() {
                            *sj = crate::simd::dot_f32(qi, &k[jj * hd..(jj + 1) * hd]) * scale;
                            max = max.max(*sj);
                        }
                        let mut sum = 0f64;
                        for sj in s.iter_mut() {
                            *sj = (*sj - max).exp();
                            sum += f64::from(*sj);
                        }
                        let inv = (1.0 / sum) as f32;
                        let o = &mut out[i * hd..(i + 1) * hd];
                        o.fill(0.0);
                        for (jj, &p) in s.iter().enumerate() {
                            crate::simd::axpy_f32(o, &v[jj * hd..(jj + 1) * hd], p * inv);
                        }
                    }
                }
            });
        }
    });
    let mut out = vec![0f32; n * hidden];
    for h in 0..heads {
        for t in 0..n {
            out[t * hidden + h * hd..t * hidden + (h + 1) * hd]
                .copy_from_slice(&by_head[(h * n + t) * hd..(h * n + t + 1) * hd]);
        }
    }
    out
}

struct Lin {
    w: Vec<f32>,
    b: Option<Vec<f32>>,
    inp: usize,
    out: usize,
}

impl Lin {
    fn load(c: &mut Checkpoint, name: &str, bias: bool) -> Result<Self, Error> {
        let shape = c.tensors().get(&format!("{name}.weight")).ok_or(Error::Missing)?.shape.clone();
        let (out, inp) = match shape.as_slice() {
            [o, i] => (*o, *i),
            [o, rest @ ..] => (*o, rest.iter().product()),
            _ => return Err(invalid("linear shape")),
        };
        let w = c.read_f32(&format!("{name}.weight"), WEIGHT_BUDGET)?;
        let b = if bias { Some(c.read_f32(&format!("{name}.bias"), WEIGHT_BUDGET)?) } else { None };
        if b.as_ref().is_some_and(|b| b.len() != out) {
            return Err(invalid("bias length"));
        }
        Ok(Lin { w, b, inp, out })
    }
    fn apply(&self, x: &[f32], rows: usize) -> Vec<f32> {
        linear(x, rows, self.inp, &self.w, self.b.as_deref(), self.out)
    }
}

fn load_norm(c: &mut Checkpoint, name: &str, width: usize) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let w = c.read_f32(&format!("{name}.weight"), WEIGHT_BUDGET)?;
    let b = c.read_f32(&format!("{name}.bias"), WEIGHT_BUDGET)?;
    if w.len() != width || b.len() != width {
        return Err(invalid("norm width"));
    }
    Ok((w, b))
}

/// Main merger (`postshuffle=false`: norm per patch, then 2x2 concat) or DeepStack merger
/// (concat first, norm over the 4*hidden vector). fc1 -> exact GELU -> fc2.
fn merger(c: &mut Checkpoint, name: &str, x: &[f32], cfg: &Config, postshuffle: bool) -> Result<Vec<f32>, Error> {
    let merge_dim = cfg.hidden * cfg.merge * cfg.merge;
    let rows = x.len() / merge_dim;
    let norm_width = if postshuffle { merge_dim } else { cfg.hidden };
    let (nw, nb) = load_norm(c, &format!("{name}.norm"), norm_width)?;
    let normed = layer_norm(x, norm_width, &nw, &nb);
    let fc1 = Lin::load(c, &format!("{name}.linear_fc1"), true)?;
    let mut h = fc1.apply(&normed, rows);
    drop(fc1);
    h.iter_mut().for_each(|v| *v = gelu_erf(*v));
    let fc2 = Lin::load(c, &format!("{name}.linear_fc2"), true)?;
    if fc2.out != cfg.out_hidden {
        return Err(invalid("merger output width"));
    }
    Ok(fc2.apply(&h, rows))
}

/// Tower output: tokens in merge order.
#[derive(Debug, Clone)]
pub struct VisionOutput {
    /// `[tokens][out_hidden]`, tokens = t * (gh/merge) * (gw/merge).
    pub merged: Vec<f32>,
    /// One `[tokens][out_hidden]` per DeepStack layer, in `Config::deepstack` order.
    pub deepstack: Vec<Vec<f32>>,
    pub tokens: usize,
    pub out_hidden: usize,
    /// Patch grid `(t, h, w)` (`grid_thw`), before merging.
    pub grid: [usize; 3],
    pub timings: Timings,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Timings {
    pub preprocess_s: f64,
    pub weights_s: f64,
    pub compute_s: f64,
    pub total_s: f64,
}

/// Runs the tower on preprocessed patches.
pub fn encode_patches(c: &mut Checkpoint, cfg: &Config, patches: &Patches) -> Result<VisionOutput, Error> {
    let [t, gh, gw] = patches.grid;
    let (m, hidden, hd) = (cfg.merge, cfg.hidden, cfg.head_dim());
    let n = t * gh * gw;
    if t != 1 || !gh.is_multiple_of(m) || !gw.is_multiple_of(m) || patches.data.len() != n * cfg.patch_dim() {
        return Err(invalid("patch grid"));
    }
    let p = &cfg.prefix;
    let mut weights_s = 0.0;
    let mut timed_load = |f: &mut dyn FnMut() -> Result<(), Error>| -> Result<(), Error> {
        let now = Instant::now();
        let r = f();
        weights_s += now.elapsed().as_secs_f64();
        r
    };
    let start = Instant::now();

    let mut pe = None;
    let mut table = Vec::new();
    timed_load(&mut || {
        pe = Some(Lin::load(c, &format!("{p}patch_embed.proj"), true)?);
        table = c.read_f32(&format!("{p}pos_embed.weight"), WEIGHT_BUDGET)?;
        Ok(())
    })?;
    let mut x = pe.take().ok_or(Error::Missing)?.apply(&patches.data, n);
    // Learned position table, resampled to the grid, then permuted into merge order.
    let taps = pos_interp(gh, gw, cfg.grid_side());
    for (tok, raster) in merge_order(gh, gw, m).into_iter().enumerate() {
        let (idx, wt) = taps[raster];
        let row = &mut x[tok * hidden..(tok + 1) * hidden];
        for (d, v) in row.iter_mut().enumerate() {
            let e = |k: usize| table[idx[k] * hidden + d] * wt[k];
            *v += ((e(0) + e(1)) + e(2)) + e(3);
        }
    }
    drop(table);
    let (cos, sin) = rope_tables(gh, gw, m, hd);

    let mut deepstack = Vec::with_capacity(cfg.deepstack.len());
    for layer in 0..cfg.depth {
        let b = format!("{p}blocks.{layer}");
        let mut blk = None;
        timed_load(&mut || {
            blk = Some((
                load_norm(c, &format!("{b}.norm1"), hidden)?,
                Lin::load(c, &format!("{b}.attn.qkv"), true)?,
                Lin::load(c, &format!("{b}.attn.proj"), true)?,
                load_norm(c, &format!("{b}.norm2"), hidden)?,
                Lin::load(c, &format!("{b}.mlp.linear_fc1"), true)?,
                Lin::load(c, &format!("{b}.mlp.linear_fc2"), true)?,
            ));
            Ok(())
        })?;
        let ((n1w, n1b), qkv, proj, (n2w, n2b), fc1, fc2) = blk.take().ok_or(Error::Missing)?;
        if qkv.out != 3 * hidden || fc1.out != cfg.intermediate {
            return Err(invalid("block shape"));
        }
        let h = layer_norm(&x, hidden, &n1w, &n1b);
        let qkv_out = qkv.apply(&h, n);
        let a = proj.apply(&attention(&qkv_out, n, cfg.heads, hd, &cos, &sin), n);
        x.iter_mut().zip(&a).for_each(|(v, d)| *v += d);
        let h = layer_norm(&x, hidden, &n2w, &n2b);
        let mut u = fc1.apply(&h, n);
        u.iter_mut().for_each(|v| *v = gelu_tanh(*v));
        let d = fc2.apply(&u, n);
        x.iter_mut().zip(&d).for_each(|(v, d)| *v += d);
        if let Some(i) = cfg.deepstack.iter().position(|&l| l == layer) {
            deepstack.push(merger(c, &format!("{p}deepstack_merger_list.{i}"), &x, cfg, true)?);
        }
    }
    let merged = merger(c, &format!("{p}merger"), &x, cfg, false)?;
    let total = start.elapsed().as_secs_f64();
    Ok(VisionOutput {
        merged,
        deepstack,
        tokens: n / (m * m),
        out_hidden: cfg.out_hidden,
        grid: patches.grid,
        timings: Timings { preprocess_s: 0.0, weights_s, compute_s: total - weights_s, total_s: total },
    })
}

/// RGB8 `[h][w][3]` -> preprocessing -> tower.
pub fn encode_image_rgb(c: &mut Checkpoint, rgb: &[u8], w: usize, h: usize) -> Result<VisionOutput, Error> {
    let cfg = Config::from_checkpoint(c)?;
    let now = Instant::now();
    let patches = preprocess_rgb(rgb, w, h, &cfg)?;
    let pre = now.elapsed().as_secs_f64();
    let mut out = encode_patches(c, &cfg, &patches)?;
    out.timings.preprocess_s = pre;
    out.timings.total_s += pre;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            prefix: "model.visual.".into(),
            hidden: 1024,
            heads: 16,
            intermediate: 4096,
            depth: 24,
            in_channels: 3,
            temporal: 2,
            patch: 16,
            merge: 2,
            num_pos: 2304,
            out_hidden: 2560,
            deepstack: vec![5, 11, 17],
        }
    }

    #[test]
    fn smart_resize_matches_python() {
        assert_eq!(smart_resize(256, 256, 32, MIN_PIXELS, MAX_PIXELS), (256, 256));
        assert_eq!(smart_resize(288, 512, 32, MIN_PIXELS, MAX_PIXELS), (288, 512));
        assert_eq!(smart_resize(200, 300, 32, MIN_PIXELS, MAX_PIXELS), (192, 288));
        // round(1.5) == 2 and round(2.5) == 2 in Python: 48/32 and 80/32.
        assert_eq!(smart_resize(48, 80, 32, MIN_PIXELS, MAX_PIXELS), (64, 64));
        // Below min_pixels: beta = sqrt(3136 / 400) = 2.8 -> ceil(20*2.8/32)*32 = 64.
        assert_eq!(smart_resize(20, 20, 32, MIN_PIXELS, MAX_PIXELS), (64, 64));
        // Above max_pixels: floor path.
        assert_eq!(smart_resize(4000, 4000, 32, MIN_PIXELS, MAX_PIXELS), (3584, 3584));
        assert_eq!(round_half_even(0.5), 0.0);
        assert_eq!(round_half_even(3.5), 4.0);
        assert_eq!(round_half_even(2.4999), 2.0);
    }

    #[test]
    fn bilinear_identity_and_half() {
        let src: Vec<f32> = (0..2 * 4 * 6).map(|i| i as f32 * 0.37).collect();
        assert_eq!(resize_bilinear(&src, 2, 4, 6, 4, 6), src);
        // 1x4 -> 1x2: src = 2*(d+0.5)-0.5 = 0.5, 2.5 -> averages of neighbours.
        assert_eq!(resize_bilinear(&[0.0, 1.0, 2.0, 3.0], 1, 1, 4, 1, 2), vec![0.5, 2.5]);
        // 1x2 -> 1x4 (upsample): src = 0.5*(d+0.5)-0.5 = -0.25->0, 0.25, 0.75, 1.25 (i0=1 clamps).
        assert_eq!(resize_bilinear(&[0.0, 4.0], 1, 1, 2, 1, 4), vec![0.0, 1.0, 3.0, 4.0]);
    }

    #[test]
    fn patchify_order_matches_permute() {
        let mut c = cfg();
        c.patch = 2;
        // 3 x 8 x 4 image, patch 2, merge 2 -> grid 4 x 2, value encodes (ch, y, x).
        let (h, w) = (8, 4);
        let img: Vec<f32> = (0..3 * h * w).map(|i| i as f32).collect();
        let p = patchify(&img, h, w, &c).unwrap();
        assert_eq!(p.grid, [1, 4, 2]);
        let dim = c.patch_dim();
        assert_eq!(dim, 3 * 2 * 2 * 2);
        // Reference from the 9-D permute (0,3,6,4,7,2,1,5,8) of [1,T,C,gh/m,m,p,gw/m,m,p].
        let (gh, gw, m, pp, t) = (4usize, 2usize, 2usize, 2usize, 2usize);
        let mut row = 0;
        for bh in 0..gh / m {
            for bw in 0..gw / m {
                for mh in 0..m {
                    for mw in 0..m {
                        let mut col = 0;
                        for ch in 0..3 {
                            for _ in 0..t {
                                for py in 0..pp {
                                    for px in 0..pp {
                                        let y = (bh * m + mh) * pp + py;
                                        let x = (bw * m + mw) * pp + px;
                                        assert_eq!(p.data[row * dim + col], img[(ch * h + y) * w + x]);
                                        col += 1;
                                    }
                                }
                            }
                        }
                        row += 1;
                    }
                }
            }
        }
    }

    #[test]
    fn rot_pos_ids_follow_merge_blocks() {
        let ids = rot_pos_ids(4, 4, 2);
        assert_eq!(&ids[..8], &[[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]]);
        assert_eq!(ids[8], [2, 0]);
        assert_eq!(merge_order(2, 4, 2), vec![0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    fn rope_tables_use_row_then_column() {
        let (cos, sin) = rope_tables(2, 4, 2, 64);
        assert_eq!(cos.len(), 8 * 32);
        // token 5 = (row 0, col 3): row quarter is angle 0, column quarter starts at 3 * inv[0] = 3.
        let t = 5;
        assert_eq!(cos[t * 32], 1.0);
        assert_eq!(sin[t * 32], 0.0);
        assert!((sin[t * 32 + 16] - 3f32.sin()).abs() < 1e-7);
        // inv[1] = 1e4^(-2/32)
        let inv1 = 10_000f64.powf(-2.0 / 32.0);
        assert!((f64::from(cos[t * 32 + 17]) - (3.0 * inv1).cos()).abs() < 1e-6);
        let mut x: Vec<f32> = (0..4).map(|i| i as f32 + 1.0).collect();
        rope_head(&mut x, &[0.0, 1.0], &[1.0, 0.0]);
        assert_eq!(x, vec![-3.0, 2.0, 1.0, 4.0]);
    }

    #[test]
    fn pos_interp_indices_and_weights() {
        let l = linspace_f32(0.0, 47.0, 16);
        assert_eq!(l[0], 0.0);
        assert_eq!(l[15], 47.0);
        assert!((l[1] - 47.0 / 15.0).abs() < 1e-6);
        let taps = pos_interp(16, 16, 48);
        assert_eq!(taps.len(), 256);
        assert_eq!(taps[0].0, [0, 1, 48, 49]);
        assert_eq!(taps[0].1, [1.0, 0.0, 0.0, 0.0]);
        // last: floor 47, ceil clipped to 47, d = 0
        assert_eq!(taps[255].0, [47 * 48 + 47; 4]);
        assert_eq!(taps[255].1, [1.0, 0.0, 0.0, 0.0]);
        // (0, 1): w = 47/15 = 3.1333 -> floor 3, ceil 4, dw = 0.1333
        let (idx, wt) = taps[1];
        assert_eq!(idx, [3, 4, 51, 52]);
        assert!((wt[1] - (47.0f32 / 15.0 - 3.0)).abs() < 1e-6);
        assert!((wt.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        // a 48 grid samples the table exactly
        let taps = pos_interp(48, 48, 48);
        assert!(taps.iter().enumerate().all(|(i, (idx, wt))| idx[0] == i && wt[0] == 1.0));
    }

    #[test]
    fn gelu_variants() {
        let erf_ref = [
            (0.0, 0.0),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (3.5, 0.999_999_256_901_627_7),
            (-1.0, -0.842_700_792_949_714_9),
        ];
        for (x, e) in erf_ref {
            assert!((erf(x) - e).abs() < 1e-14, "erf({x}) = {}", erf(x));
        }
        assert_eq!(erf(12.0), 1.0);
        // torch: F.gelu(1.0) = 0.8413447, tanh form = 0.8411920; F.gelu(-3) = -0.0040496
        assert!((gelu_erf(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_tanh(1.0) - 0.841_192).abs() < 1e-6);
        assert!((gelu_erf(-3.0) + 0.004_049_6).abs() < 1e-6);
        assert!((gelu_tanh(-3.0) + 0.003_637_4).abs() < 1e-6);
        assert_eq!(gelu_erf(0.0), 0.0);
    }

    #[test]
    fn linear_matches_naive_for_odd_widths() {
        let (rows, inp, out) = (37, 19, 11);
        let x: Vec<f32> = (0..rows * inp).map(|i| ((i * 13) % 29) as f32 / 14.0 - 1.0).collect();
        let w: Vec<f32> = (0..out * inp).map(|i| ((i * 7) % 31) as f32 / 15.0 - 1.0).collect();
        let b: Vec<f32> = (0..out).map(|i| i as f32 * 0.1).collect();
        let y = linear(&x, rows, inp, &w, Some(&b), out);
        for r in 0..rows {
            for o in 0..out {
                let e: f64 = (0..inp).map(|i| f64::from(x[r * inp + i]) * f64::from(w[o * inp + i])).sum::<f64>()
                    + f64::from(b[o]);
                assert!((f64::from(y[r * out + o]) - e).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn layer_norm_and_attention_sanity() {
        let y = layer_norm(&[1.0, 2.0, 3.0, 4.0], 4, &[1.0; 4], &[0.5; 4]);
        let s = (1.25f64 + 1e-6).sqrt();
        assert!((f64::from(y[0]) - (0.5 - 1.5 / s)).abs() < 1e-6);
        // One token, cos = 1, sin = 0: attention returns v.
        let (heads, hd) = (2, 4);
        let qkv: Vec<f32> = (0..3 * heads * hd).map(|i| i as f32).collect();
        let out = attention(&qkv, 1, heads, hd, &[1.0; 2], &[0.0; 2]);
        assert_eq!(out, qkv[16..24].to_vec());
    }

    /// Needs the real checkpoint: `RUPOKAR_TE_CKPT=<p-h3-image text encoder> cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn checkpoint_config_and_64px_encode() {
        let Some(path) = std::env::var_os("RUPOKAR_TE_CKPT") else { return };
        let mut c = Checkpoint::open(path, 32 << 20).unwrap();
        let cfg = Config::from_checkpoint(&c).unwrap();
        assert_eq!(cfg.head_dim() % 4, 0);
        let rgb: Vec<u8> = (0..64 * 64 * 3).map(|i| (i * 31 % 251) as u8).collect();
        let out = encode_image_rgb(&mut c, &rgb, 64, 64).unwrap();
        assert_eq!(out.grid, [1, 4, 4]);
        assert_eq!(out.merged.len(), 4 * cfg.out_hidden);
        assert_eq!(out.deepstack.len(), cfg.deepstack.len());
        assert!(out.merged.iter().all(|v| v.is_finite()));
    }
}
