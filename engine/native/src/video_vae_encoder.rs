//! H3 video-VAE encoder for one still image, FP32 CPU reference.
//!
//! Follows the single-frame path of `MiniMaxH3VideoVAE.encode` in ComfyUI `comfy/ldm/minimax/vae.py`:
//! ImageNet normalization, `EncoderFCN3D`, `quant_conv`, posterior mean (no sampling) and latent statistics.
//! With one frame every causal 3D conv reduces to its last temporal tap (`autopad="causal_zero"`), so the
//! encoder here is plain 2D. Structure comes from the checkpoint metadata (`source_config`) and tensor shapes.
//! Sides above 256 px use the upstream spatial tiling (256 px tiles, >= 64 px overlap, linear blend).
use crate::checkpoint::{Checkpoint, Error};

const GROUPS: usize = 32;
const GN_EPS: f64 = 1e-6;
const IMAGENET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Upstream `tile_size` default; a single tile covers any side up to this length.
pub const TILE_SIZE: usize = 256;
/// Upstream `tile_overlap_min`.
const TILE_SIZE_OVERLAP_MIN: usize = 64;
const WEIGHT_BUDGET: usize = 512 << 20;
const METADATA_KEY: &str = "minimax_h3_video_vae";

/// Normalized posterior mean, layout `[channels, 1, height, width]`, channel-major f32.
#[derive(Debug, Clone, PartialEq)]
pub struct Latent {
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

/// Channel-major feature map `[c][h][w]`.
#[derive(Clone)]
struct Map {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f32>,
}

/// Convolution with the temporal taps already reduced to the last one (single frame, causal zero pad).
/// `w` is `[cout][cin][k*k]`.
struct Conv {
    cin: usize,
    cout: usize,
    k: usize,
    stride: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Norm {
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

struct ResBlock {
    /// `None` for shortcut-only blocks (ComfyUI `ResnetShortcut3D`).
    full: Option<FullBlock>,
    nin: Option<Conv>,
}

struct FullBlock {
    norm1: Norm,
    conv1: Conv,
    norm2: Norm,
    conv2: Conv,
}

struct Level {
    blocks: Vec<ResBlock>,
    down: Option<Conv>,
}

/// Loaded encoder weights for one image VAE checkpoint.
pub struct Encoder {
    ratio: usize,
    conv_in: Conv,
    levels: Vec<Level>,
    norm_out: Norm,
    conv_out: Conv,
    quant: Conv,
    latents_mean: Vec<f32>,
    latents_std: Vec<f32>,
}

fn invalid(msg: &'static str) -> Error {
    Error::Invalid(msg)
}

fn load_conv(c: &mut Checkpoint, name: &str, k: usize, stride: usize) -> Result<Conv, Error> {
    let key = format!("{name}.weight");
    let shape = c.tensors().get(&key).ok_or(Error::Missing)?.shape.clone();
    if shape.len() != 5 || shape[3] != k || shape[4] != k || shape[2] > k || shape[2] == 0 {
        return Err(invalid("encoder conv shape"));
    }
    let (cout, cin, kt) = (shape[0], shape[1], shape[2]);
    let raw = c.read_f32(&key, WEIGHT_BUDGET)?;
    let kk = k * k;
    let mut w = Vec::with_capacity(cout * cin * kk);
    for oi in 0..cout * cin {
        // causal zero pad over one frame: only the last temporal tap sees data
        let base = oi * kt * kk + (kt - 1) * kk;
        w.extend_from_slice(raw.get(base..base + kk).ok_or(invalid("encoder conv data"))?);
    }
    let b = c.read_f32(&format!("{name}.bias"), WEIGHT_BUDGET)?;
    if b.len() != cout {
        return Err(invalid("encoder conv bias"));
    }
    Ok(Conv { cin, cout, k, stride, w, b })
}

fn load_norm(c: &mut Checkpoint, name: &str) -> Result<Norm, Error> {
    Ok(Norm {
        gamma: c.read_f32(&format!("{name}.weight"), WEIGHT_BUDGET)?,
        beta: c.read_f32(&format!("{name}.bias"), WEIGHT_BUDGET)?,
    })
}

fn has_key(c: &Checkpoint, key: &str) -> bool {
    c.tensors().contains_key(key)
}

fn metadata_usize_list(src: &serde_json::Value, key: &str) -> Result<Vec<usize>, Error> {
    let arr = src.get(key).and_then(|v| v.as_array()).ok_or(Error::Missing)?;
    arr.iter().map(|v| v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or(invalid("metadata integer"))).collect()
}

impl Encoder {
    /// Load the encoder from a checkpoint with `encoder.*`, `quant_conv.*` and latent statistics.
    pub fn load(c: &mut Checkpoint) -> Result<Self, Error> {
        let meta = c.metadata().get(METADATA_KEY).ok_or(Error::Missing)?.clone();
        let root: serde_json::Value = serde_json::from_str(&meta)?;
        let src = root.get("source_config").ok_or(Error::Missing)?;
        let space_down = metadata_usize_list(src, "space_down")?;
        let time_down = metadata_usize_list(src, "time_down")?;
        if space_down.len() != time_down.len() || space_down.iter().chain(&time_down).any(|&s| s == 0 || s > 2) {
            return Err(invalid("unsupported encoder striding"));
        }
        let num_res_blocks = src.get("num_res_blocks").and_then(|v| v.as_u64()).ok_or(Error::Missing)? as usize;
        let ratio: usize = space_down.iter().product();

        let conv_in = load_conv(c, "encoder.conv_in", 3, 1)?;
        let mut levels = Vec::with_capacity(space_down.len());
        for (i, (&sp, &tm)) in space_down.iter().zip(&time_down).enumerate() {
            let mut blocks = Vec::with_capacity(num_res_blocks);
            for j in 0..num_res_blocks {
                let prefix = format!("encoder.down.{i}.block.{j}");
                let nin = if has_key(c, &format!("{prefix}.nin_shortcut.weight")) {
                    Some(load_conv(c, &format!("{prefix}.nin_shortcut"), 1, 1)?)
                } else {
                    None
                };
                let full = if has_key(c, &format!("{prefix}.conv1.weight")) {
                    Some(FullBlock {
                        norm1: load_norm(c, &format!("{prefix}.norm1"))?,
                        conv1: load_conv(c, &format!("{prefix}.conv1"), 3, 1)?,
                        norm2: load_norm(c, &format!("{prefix}.norm2"))?,
                        conv2: load_conv(c, &format!("{prefix}.conv2"), 3, 1)?,
                    })
                } else {
                    None
                };
                blocks.push(ResBlock { full, nin });
            }
            let down = if sp * tm > 1 {
                Some(load_conv(c, &format!("encoder.down.{i}.downsample.conv"), 3, sp)?)
            } else {
                None
            };
            levels.push(Level { blocks, down });
        }
        let norm_out = load_norm(c, "encoder.norm_out")?;
        let conv_out = load_conv(c, "encoder.conv_out", 3, 1)?;
        let quant = load_conv(c, "quant_conv", 1, 1)?;
        if quant.cout % 2 != 0 {
            return Err(invalid("quant_conv must emit mean and logvar"));
        }
        let latents_mean = c.read_f32("latents_mean", WEIGHT_BUDGET)?;
        let latents_std = c.read_f32("latents_std", WEIGHT_BUDGET)?;
        let mean_channels = quant.cout / 2;
        if latents_mean.len() != mean_channels || latents_std.len() != mean_channels {
            return Err(invalid("latent statistics width"));
        }
        Ok(Self { ratio, conv_in, levels, norm_out, conv_out, quant, latents_mean, latents_std })
    }

    /// Encode an 8-bit RGB image (`h*w*3`, row-major) to the normalized latent `[channels, 1, h/ratio, w/ratio]`.
    /// Sides above [`TILE_SIZE`] use the upstream spatial tiling (`tiled_encode`): 256 px tiles, overlap
    /// at least 64 px, linear cross-fade of the overlap (rows first, then columns), trailing overlap cropped.
    pub fn encode(&self, rgb: &[u8], w: usize, h: usize) -> Result<Latent, Error> {
        if w == 0 || h == 0 || rgb.len() != w * h * 3 {
            return Err(invalid("rgb buffer size"));
        }
        if !w.is_multiple_of(self.ratio) || !h.is_multiple_of(self.ratio) {
            return Err(invalid("image sides must be multiples of the VAE ratio"));
        }
        if w <= TILE_SIZE && h <= TILE_SIZE {
            return self.encode_tile(rgb, w, h);
        }
        let (ys, th, yo) = split_tiles(h, self.ratio);
        let (xs, tw, xo) = split_tiles(w, self.ratio);
        let mut rows: Vec<Vec<Latent>> = Vec::with_capacity(ys.len());
        for &y0 in &ys {
            let mut row = Vec::with_capacity(xs.len());
            for &x0 in &xs {
                let mut tile = Vec::with_capacity(tw * th * 3);
                for y in y0..y0 + th {
                    tile.extend_from_slice(&rgb[(y * w + x0) * 3..(y * w + x0 + tw) * 3]);
                }
                row.push(self.encode_tile(&tile, tw, th)?);
            }
            rows.push(row);
        }
        let mut out_rows = Vec::with_capacity(rows.len());
        for i in 0..rows.len() {
            let mut out_row = Vec::with_capacity(rows[i].len());
            for j in 0..rows[i].len() {
                let mut t = rows[i][j].clone();
                if i > 0 {
                    t = blend(&rows[i - 1][j], &t, yo[i - 1] / self.ratio, true);
                }
                if j > 0 {
                    t = blend(&rows[i][j - 1], &t, xo[j - 1] / self.ratio, false);
                }
                if i + 1 < rows.len() {
                    t = crop_tail(&t, yo[i] / self.ratio, true);
                }
                if j + 1 < rows[i].len() {
                    t = crop_tail(&t, xo[j] / self.ratio, false);
                }
                out_row.push(t);
            }
            out_rows.push(concat(&out_row, false));
        }
        Ok(concat(&out_rows, true))
    }

    fn encode_tile(&self, rgb: &[u8], w: usize, h: usize) -> Result<Latent, Error> {
        let x = input_map(rgb, w, h);
        let mut z = conv(&reflect(&x, 1, 1, 1, 1)?, &self.conv_in)?;
        for level in &self.levels {
            for block in &level.blocks {
                z = resnet(&z, block)?;
            }
            if let Some(down) = &level.down {
                let padded = if down.stride == 2 { reflect(&z, 0, 1, 0, 1)? } else { z };
                z = conv(&padded, down)?;
            }
        }
        let z = silu(&group_norm(&z, &self.norm_out)?);
        let moments = conv(&reflect(&z, 1, 1, 1, 1)?, &self.conv_out)?;
        let moments = conv(&moments, &self.quant)?;
        let channels = self.latents_mean.len();
        let plane = moments.h * moments.w;
        let mut data = Vec::with_capacity(channels * plane);
        for ch in 0..channels {
            let mean_plane = &moments.d[ch * plane..(ch + 1) * plane];
            let (lm, ls) = (self.latents_mean[ch], self.latents_std[ch]);
            data.extend(mean_plane.iter().map(|&m| (m - lm) / ls));
        }
        if data.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite latent"));
        }
        Ok(Latent { channels, height: moments.h, width: moments.w, data })
    }
}

/// Upstream `split_tiles`: tile starts, tile length and the overlaps between consecutive tiles (pixels).
fn split_tiles(len: usize, ratio: usize) -> (Vec<usize>, usize, Vec<usize>) {
    if TILE_SIZE >= len {
        return (vec![0], len, Vec::new());
    }
    let mut n = len.div_ceil(TILE_SIZE);
    let remaining = loop {
        let used = TILE_SIZE_OVERLAP_MIN * (n - 1) + len;
        if TILE_SIZE * n >= used {
            break TILE_SIZE * n - used;
        }
        n += 1;
    };
    let mut overlaps = vec![TILE_SIZE_OVERLAP_MIN; n - 1];
    for i in 0..remaining / ratio {
        overlaps[i % (n - 1)] += ratio;
    }
    let mut starts = vec![0];
    for o in &overlaps {
        starts.push(starts[starts.len() - 1] + TILE_SIZE - o);
    }
    (starts, TILE_SIZE, overlaps)
}

/// Upstream `blend`: the first `extent` rows (`vertical`) or columns of `b` become a linear cross-fade
/// from the last `extent` of `a`; the rest of `b` is kept. Same shape as `b`.
fn blend(a: &Latent, b: &Latent, extent: usize, vertical: bool) -> Latent {
    let (la, lb) = if vertical { (a.height, b.height) } else { (a.width, b.width) };
    let e = extent.min(la).min(lb);
    let mut out = b.clone();
    if e == 0 {
        return out;
    }
    for c in 0..b.channels {
        for p in 0..e {
            let t = p as f32 / e as f32;
            let (wa, wb) = (1.0 - t, t);
            let span = if vertical { b.width } else { b.height };
            for q in 0..span {
                let (ia, ib) = if vertical {
                    ((c * a.height + la - e + p) * a.width + q, (c * b.height + p) * b.width + q)
                } else {
                    ((c * a.height + q) * a.width + la - e + p, (c * b.height + q) * b.width + p)
                };
                out.data[ib] = a.data[ia] * wa + b.data[ib] * wb;
            }
        }
    }
    out
}

/// Drop the last `n` rows (`vertical`) or columns.
fn crop_tail(t: &Latent, n: usize, vertical: bool) -> Latent {
    let (h, w) = if vertical { (t.height - n, t.width) } else { (t.height, t.width - n) };
    let mut data = Vec::with_capacity(t.channels * h * w);
    for c in 0..t.channels {
        for y in 0..h {
            let s = (c * t.height + y) * t.width;
            data.extend_from_slice(&t.data[s..s + w]);
        }
    }
    Latent { channels: t.channels, height: h, width: w, data }
}

/// Concatenate along height (`vertical`) or width.
fn concat(parts: &[Latent], vertical: bool) -> Latent {
    let ch = parts[0].channels;
    let (h, w) = if vertical {
        (parts.iter().map(|p| p.height).sum(), parts[0].width)
    } else {
        (parts[0].height, parts.iter().map(|p| p.width).sum())
    };
    let mut data = Vec::with_capacity(ch * h * w);
    for c in 0..ch {
        if vertical {
            for p in parts {
                data.extend_from_slice(&p.data[c * p.height * p.width..(c + 1) * p.height * p.width]);
            }
        } else {
            for y in 0..h {
                for p in parts {
                    let s = (c * p.height + y) * p.width;
                    data.extend_from_slice(&p.data[s..s + p.width]);
                }
            }
        }
    }
    Latent { channels: ch, height: h, width: w, data }
}

/// Convenience wrapper: load the encoder from `c` and encode one RGB8 image.
pub fn encode_image_rgb(c: &mut Checkpoint, rgb: &[u8], w: usize, h: usize) -> Result<Latent, Error> {
    Encoder::load(c)?.encode(rgb, w, h)
}

/// Parse a binary `P6` PPM with maxval 255. Returns `(width, height, rgb8)`.
pub fn parse_ppm(bytes: &[u8]) -> Result<(usize, usize, Vec<u8>), Error> {
    if !bytes.starts_with(b"P6") {
        return Err(invalid("PPM magic P6 required"));
    }
    let mut pos = 2;
    let mut fields = [0usize; 3];
    for field in &mut fields {
        // skip whitespace and comment lines
        loop {
            match bytes.get(pos) {
                Some(b'#') => {
                    while pos < bytes.len() && bytes[pos] != b'\n' {
                        pos += 1;
                    }
                }
                Some(b) if b.is_ascii_whitespace() => pos += 1,
                _ => break,
            }
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
        if start == pos {
            return Err(invalid("PPM header field"));
        }
        *field = std::str::from_utf8(&bytes[start..pos])
            .ok()
            .and_then(|s| s.parse().ok())
            .ok_or(invalid("PPM header number"))?;
    }
    let [w, h, maxval] = fields;
    if maxval != 255 {
        return Err(invalid("PPM maxval must be 255"));
    }
    // exactly one whitespace byte separates the header from the raster
    if !bytes.get(pos).is_some_and(|b| b.is_ascii_whitespace()) {
        return Err(invalid("PPM raster separator"));
    }
    let raster = &bytes[pos + 1..];
    let need = w.checked_mul(h).and_then(|v| v.checked_mul(3)).ok_or(invalid("PPM size overflow"))?;
    if raster.len() != need || w == 0 || h == 0 {
        return Err(invalid("PPM raster length"));
    }
    Ok((w, h, raster.to_vec()))
}

/// `(x/255*2-1 + 1) * 0.5`, then ImageNet mean/std: the order of ComfyUI's `process_input` and `_normalize_pixels`.
fn input_map(rgb: &[u8], w: usize, h: usize) -> Map {
    let mut d = vec![0f32; 3 * w * h];
    for ch in 0..3 {
        for (p, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            let v = f32::from(px[ch]) / 255.0 * 2.0 - 1.0;
            let v = (v + 1.0) * 0.5;
            d[ch * w * h + p] = (v - IMAGENET_MEAN[ch]) / IMAGENET_STD[ch];
        }
    }
    Map { c: 3, h, w, d }
}

/// Reflect padding (torch `F.pad(mode="reflect")`), amounts in the order left, right, top, bottom.
fn reflect(x: &Map, l: usize, r: usize, t: usize, b: usize) -> Result<Map, Error> {
    if l >= x.w || r >= x.w || t >= x.h || b >= x.h {
        return Err(invalid("reflect pad must be smaller than the input"));
    }
    let (nh, nw) = (x.h + t + b, x.w + l + r);
    let mut d = Vec::with_capacity(x.c * nh * nw);
    for ch in 0..x.c {
        let src = &x.d[ch * x.h * x.w..(ch + 1) * x.h * x.w];
        for y in 0..nh {
            let sy = reflect_index(y, t, x.h);
            for xx in 0..nw {
                d.push(src[sy * x.w + reflect_index(xx, l, x.w)]);
            }
        }
    }
    Ok(Map { c: x.c, h: nh, w: nw, d })
}

fn reflect_index(j: usize, lo: usize, n: usize) -> usize {
    let s = j as isize - lo as isize;
    let n = n as isize;
    if s < 0 {
        (-s) as usize
    } else if s >= n {
        (2 * (n - 1) - s) as usize
    } else {
        s as usize
    }
}

/// Valid convolution over the (already padded) map, f32 accumulation.
fn conv(x: &Map, p: &Conv) -> Result<Map, Error> {
    if x.c != p.cin || x.h < p.k || x.w < p.k {
        return Err(invalid("conv input shape"));
    }
    let (k, s) = (p.k, p.stride);
    let oh = (x.h - k) / s + 1;
    let ow = (x.w - k) / s + 1;
    let mut out = vec![0f32; p.cout * oh * ow];
    let in_plane = x.h * x.w;
    let one_channel = |o: usize, plane: &mut [f32]| {
        plane.fill(p.b[o]);
        for i in 0..p.cin {
            let src = &x.d[i * in_plane..(i + 1) * in_plane];
            for t in 0..k * k {
                let wv = p.w[(o * p.cin + i) * k * k + t];
                let (ky, kx) = (t / k, t % k);
                for oy in 0..oh {
                    let row = &src[(oy * s + ky) * x.w..];
                    let dst = &mut plane[oy * ow..(oy + 1) * ow];
                    for (ox, v) in dst.iter_mut().enumerate() {
                        *v += wv * row[ox * s + kx];
                    }
                }
            }
        }
    };
    // Output channels are independent: each thread owns whole planes, so the result is bit-identical.
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(p.cout).max(1);
    let per = p.cout.div_ceil(threads);
    std::thread::scope(|scope| {
        for (chunk_idx, chunk) in out.chunks_mut(per * oh * ow).enumerate() {
            let one_channel = &one_channel;
            scope.spawn(move || {
                for (j, plane) in chunk.chunks_mut(oh * ow).enumerate() {
                    one_channel(chunk_idx * per + j, plane);
                }
            });
        }
    });
    Ok(Map { c: p.cout, h: oh, w: ow, d: out })
}

/// Per-image GroupNorm (32 groups, eps 1e-6, affine), accumulated in f64.
fn group_norm(x: &Map, n: &Norm) -> Result<Map, Error> {
    if !x.c.is_multiple_of(GROUPS) || n.gamma.len() != x.c || n.beta.len() != x.c {
        return Err(invalid("group norm width"));
    }
    let cg = x.c / GROUPS;
    let plane = x.h * x.w;
    let mut d = vec![0f32; x.d.len()];
    for g in 0..GROUPS {
        let span = g * cg * plane..(g + 1) * cg * plane;
        let src = &x.d[span.clone()];
        let count = src.len() as f64;
        let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / count;
        let var = src.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / count;
        let inv = 1.0 / (var + GN_EPS).sqrt();
        for ch in g * cg..(g + 1) * cg {
            let (gm, bt) = (f64::from(n.gamma[ch]), f64::from(n.beta[ch]));
            let span = ch * plane..(ch + 1) * plane;
            for (dst, &src) in d[span.clone()].iter_mut().zip(&x.d[span]) {
                *dst = ((f64::from(src) - mean) * inv * gm + bt) as f32;
            }
        }
    }
    Ok(Map { d, ..*x })
}

fn silu(x: &Map) -> Map {
    let d = x.d.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    Map { c: x.c, h: x.h, w: x.w, d }
}

fn add_into(dst: &mut Map, src: &Map) {
    for (a, b) in dst.d.iter_mut().zip(&src.d) {
        *a += b;
    }
}

/// ComfyUI `ResnetBlock3D.forward`: norm, silu, reflect pad, conv (per conv), residual from the raw input.
fn resnet(x: &Map, b: &ResBlock) -> Result<Map, Error> {
    let Some(f) = &b.full else {
        return match &b.nin {
            Some(p) => conv(x, p),
            None => Ok(x.clone()),
        };
    };
    let h = conv(&reflect(&silu(&group_norm(x, &f.norm1)?), 1, 1, 1, 1)?, &f.conv1)?;
    let mut out = conv(&reflect(&silu(&group_norm(&h, &f.norm2)?), 1, 1, 1, 1)?, &f.conv2)?;
    let skip = match &b.nin {
        Some(p) => conv(x, p)?,
        None => x.clone(),
    };
    add_into(&mut out, &skip);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(c: usize, h: usize, w: usize, f: impl Fn(usize) -> f32) -> Map {
        Map { c, h, w, d: (0..c * h * w).map(f).collect() }
    }

    #[test]
    fn reflect_pad_matches_torch_rule() {
        let x = map(1, 1, 3, |i| i as f32 + 1.0);
        let g = map(1, 3, 3, |i| i as f32);
        let p = reflect(&g, 1, 1, 1, 1).unwrap();
        assert_eq!((p.h, p.w), (5, 5));
        assert_eq!(p.d[0], 4.0); // corner reflects to (1,1)
        assert_eq!(p.d[2 * 5 + 2], 4.0);
        assert!(reflect(&x, 0, 0, 1, 0).is_err());
        assert!(reflect(&g, 3, 0, 0, 0).is_err());
    }

    #[test]
    fn strided_conv_matches_direct_formula() {
        let x = map(2, 5, 5, |i| ((i * 7) % 11) as f32 - 4.0);
        let p = Conv {
            cin: 2,
            cout: 1,
            k: 3,
            stride: 2,
            w: (0..18).map(|i| (i as f32) * 0.25 - 2.0).collect(),
            b: vec![0.5],
        };
        let y = conv(&x, &p).unwrap();
        assert_eq!((y.h, y.w), (2, 2));
        for oy in 0..2 {
            for ox in 0..2 {
                let mut acc = 0.5f32;
                for i in 0..2 {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            acc += p.w[i * 9 + ky * 3 + kx] * x.d[i * 25 + (oy * 2 + ky) * 5 + ox * 2 + kx];
                        }
                    }
                }
                assert!((y.d[oy * 2 + ox] - acc).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn group_norm_constant_group_returns_beta() {
        let x = map(32, 2, 2, |i| if i < 4 { 3.0 } else { i as f32 });
        let n = Norm { gamma: vec![2.0; 32], beta: vec![0.25; 32] };
        let y = group_norm(&x, &n).unwrap();
        assert!(y.d[..4].iter().all(|&v| (v - 0.25).abs() < 1e-6));
        let mean: f32 = y.d[4..8].iter().sum::<f32>() / 4.0;
        assert!((mean - 0.25).abs() < 1e-5);
    }

    #[test]
    fn input_normalization_matches_comfy_order() {
        let m = input_map(&[0, 0, 0, 255, 255, 255], 2, 1);
        let expect_lo = (0.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        let expect_hi = (1.0 - IMAGENET_MEAN[0]) / IMAGENET_STD[0];
        assert!((m.d[0] - expect_lo).abs() < 1e-6);
        assert!((m.d[1] - expect_hi).abs() < 1e-6);
    }

    #[test]
    fn ppm_parse_accepts_comments_and_rejects_bad_length() {
        let mut ok = b"P6\n# comment\n2 1\n255\n".to_vec();
        ok.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        let (w, h, rgb) = parse_ppm(&ok).unwrap();
        assert_eq!((w, h, rgb.len()), (2, 1, 6));
        let mut short = b"P6 2 1 255\n".to_vec();
        short.extend_from_slice(&[1, 2, 3]);
        assert!(parse_ppm(&short).is_err());
        assert!(parse_ppm(b"P5 1 1 255\n\x00").is_err());
        assert!(parse_ppm(b"P6 1 1 65535\n\x00\x00\x00\x00\x00\x00").is_err());
    }

    #[test]
    fn shape_guards_reject_bad_images() {
        let c = Encoder {
            ratio: 16,
            conv_in: Conv { cin: 3, cout: 1, k: 3, stride: 1, w: vec![0.0; 9], b: vec![0.0] },
            levels: Vec::new(),
            norm_out: Norm { gamma: vec![], beta: vec![] },
            conv_out: Conv { cin: 1, cout: 1, k: 3, stride: 1, w: vec![0.0; 9], b: vec![0.0] },
            quant: Conv { cin: 1, cout: 2, k: 1, stride: 1, w: vec![0.0; 2], b: vec![0.0; 2] },
            latents_mean: vec![0.0],
            latents_std: vec![1.0],
        };
        assert!(c.encode(&[0; 12], 2, 2).is_err());
        assert!(c.encode(&vec![0; 17 * 16 * 3], 17, 16).is_err());
    }

    #[test]
    fn tiles_match_upstream_split_and_blend() {
        assert_eq!(split_tiles(256, 16), (vec![0], 256, vec![]));
        assert_eq!(split_tiles(288, 16), (vec![0, 32], 256, vec![224]));
        assert_eq!(split_tiles(512, 16), (vec![0, 128, 256], 256, vec![128, 128]));
        let lat = |v: f32, h: usize, w: usize| Latent { channels: 2, height: h, width: w, data: vec![v; 2 * h * w] };
        let b = blend(&lat(1.0, 4, 3), &lat(3.0, 4, 3), 2, true);
        assert_eq!(&b.data[0..6], &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        assert!(b.data[6..12].iter().all(|&v| v == 3.0));
        let c = concat(&[crop_tail(&lat(1.0, 2, 4), 1, false), lat(2.0, 2, 2)], false);
        assert_eq!((c.height, c.width), (2, 5));
        assert_eq!(&c.data[0..5], &[1.0, 1.0, 1.0, 2.0, 2.0]);
    }

    /// Needs the real checkpoint: `RUPOKAR_VAE_CKPT=<minimax_h3_video_vae_*.safetensors> cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn checkpoint_encodes_64_and_128() {
        let Some(path) = std::env::var_os("RUPOKAR_VAE_CKPT") else { return };
        let mut c = Checkpoint::open(path, 32 << 20).unwrap();
        for side in [64usize, 128] {
            let rgb: Vec<u8> = (0..side * side * 3).map(|i| (i * 31 % 251) as u8).collect();
            let lat = encode_image_rgb(&mut c, &rgb, side, side).unwrap();
            assert_eq!((lat.channels, lat.height, lat.width), (24, side / 16, side / 16));
            assert!(lat.data.iter().all(|v| v.is_finite()));
        }
    }
}
