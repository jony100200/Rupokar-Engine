//! Picture VAE output layout and bounded latent/pixel transforms.
//! Patch row -> [C,16,16] -> planar canvas.
//! No transformer decoder execution is implied.
use crate::checkpoint::Error;
pub const CHANNELS: usize = 24;
pub const PATCH: usize = 16;
pub const PIXELS_PER_TOKEN: usize = 3 * PATCH * PATCH;
pub const DIM: usize = 1024;
pub const HEADS: usize = 16;
pub const HEAD_DIM: usize = 64;
pub const FFN: usize = 4096;
pub const SUFFIX: usize = 5;
pub const ROPE_PAIRS: usize = 16;
fn bad() -> Error {
    Error::Invalid("picture VAE shape")
}
fn count(shape: &[usize]) -> Result<usize, Error> {
    if shape.contains(&0) {
        return Err(bad());
    }
    shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Error::Budget)
}
/// Caller owns both slices; no temporary allocation. Input token-major [h,w,3,16,16].
/// Output planar [3,h*16,w*16].
pub fn unpatchify(projection: &[f32], height: usize, width: usize, out: &mut [f32]) -> Result<(), Error> {
    let n = count(&[height, width, PIXELS_PER_TOKEN])?;
    if projection.len() != n || out.len() != n || projection.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let h = height * PATCH;
    let w = width * PATCH;
    for (token, row) in projection.as_chunks::<PIXELS_PER_TOKEN>().0.iter().enumerate() {
        let ty = token / width;
        let tx = token % width;
        for c in 0..3 {
            for dy in 0..PATCH {
                let src = (c * PATCH + dy) * PATCH;
                let dst = (c * h + ty * PATCH + dy) * w + tx * PATCH;
                out[dst..dst + PATCH].copy_from_slice(&row[src..src + PATCH]);
            }
        }
    }
    Ok(())
}
/// Convert normalized channel-major latent to denormalized token-major data.
/// The checkpoint supplies channel means/std; defaults must be supplied explicitly by caller.
pub fn denormalize(latent: &[f32], mean: &[f32], std: &[f32], out: &mut [f32]) -> Result<(), Error> {
    if latent.is_empty()
        || !latent.len().is_multiple_of(CHANNELS)
        || out.len() != latent.len()
        || mean.len() != CHANNELS
        || std.len() != CHANNELS
        || mean.iter().any(|v| !v.is_finite())
        || std.iter().any(|v| !v.is_finite() || *v <= 0.)
        || latent.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let n = latent.len() / CHANNELS;
    for (token, row) in out.as_chunks_mut::<CHANNELS>().0.iter_mut().enumerate() {
        for c in 0..CHANNELS {
            let v = latent[c * n + token] * std[c] + mean[c];
            if !v.is_finite() {
                return Err(bad());
            }
            row[c] = v;
        }
    }
    Ok(())
}

/// FP32 reference decoder for one image VAE tile (at most 256x256).
/// Uses the existing bounded dense projection and transformer arena.
/// FP16 GPU rounding, canvas overlap blending and video VAE are separate gates.
pub fn decode_tile(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    height: usize,
    width: usize,
    mean: &[f32],
    std: &[f32],
    budget: usize,
) -> Result<Vec<u8>, Error> {
    let planar = decode_tile_planar(c, latent, height, width, mean, std, budget)?;
    let mut rgb = vec![0; planar.len()];
    finalize_rgb(&planar, &mut rgb)?;
    Ok(rgb)
}
pub(crate) fn decode_tile_planar(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    height: usize,
    width: usize,
    mean: &[f32],
    std: &[f32],
    budget: usize,
) -> Result<Vec<f32>, Error> {
    use crate::h3_block::{self, Arena, Conditioning, Geometry, Projection};
    let patches = count(&[height, width])?;
    if height > 16 || width > 16 || latent.len() != patches * CHANNELS {
        return Err(bad());
    }
    let tokens = patches + SUFFIX;
    let g = Geometry { hidden: DIM, heads: HEADS, head_dim: HEAD_DIM, ffn: FFN, rope_pairs: ROPE_PAIRS };
    // Conservative explicit working budget: shared arena, hidden, projector scratch,
    // conditioning, postquant and pixel buffers. Excludes checkpoint index and caller input.
    let arena_bytes = g.scratch_bytes(tokens).map_err(|_| Error::Budget)?;
    let required = arena_bytes
        .checked_add(16 * 1024 * 1024)
        .and_then(|v| v.checked_add(tokens * DIM * 4 + patches * (CHANNELS * 8 + PIXELS_PER_TOKEN * 9) + 256 * 1024))
        .ok_or(Error::Budget)?;
    if required > budget {
        return Err(Error::Budget);
    }
    let read = |c: &mut crate::checkpoint::Checkpoint, n: &str, shape: &[usize]| {
        if c.tensors().get(n).ok_or(Error::Missing)?.shape != shape {
            return Err(bad());
        }
        c.read_f32(n, 1024 * 1024)
    };
    let project = |c: &mut crate::checkpoint::Checkpoint, n: &str, x: &[f32], k: usize, y: &mut [f32], out: usize| {
        let bias = read(c, &format!("{n}.bias"), &[out])?;
        crate::h3_denoiser::dense(c, &format!("{n}.weight"), x, k, y, out, Some(&bias))
    };
    let mut z = vec![0.; latent.len()];
    denormalize(latent, mean, std, &mut z)?;
    let post = read(c, "post_quant_conv.weight", &[CHANNELS, CHANNELS, 1, 1])?;
    let bias = read(c, "post_quant_conv.bias", &[CHANNELS])?;
    let z = crate::ops::linear(&z, &post, Some(&bias), CHANNELS, CHANNELS).map_err(|_| bad())?;
    let mut hidden = vec![0.; tokens * DIM];
    project(c, "decoder.x_embedder", &z, CHANNELS, &mut hidden[..patches * DIM], DIM)?;
    let reg = read(c, "decoder.register_tokens", &[1, 4, DIM])?;
    hidden[patches * DIM..(patches + 4) * DIM].copy_from_slice(&reg);
    let mut angles = vec![0.; tokens * ROPE_PAIRS];
    for (i, row) in angles[..patches * ROPE_PAIRS].as_chunks_mut::<ROPE_PAIRS>().0.iter_mut().enumerate() {
        let coords =
            [2. * ((i / width) as f32 + 0.5) / height as f32 - 1., 2. * ((i % width) as f32 + 0.5) / width as f32 - 1.];
        for axis in 0..2 {
            for k in 0..8 {
                row[axis * 8 + k] = std::f32::consts::TAU * coords[axis] * 100f32.powf(-(k as f32) / 8.);
            }
        }
    }
    let mut arena = Arena::new(g, tokens, arena_bytes).map_err(|_| Error::Budget)?;
    let mut modulation = vec![0.; 6 * DIM];
    let rows = vec![0; tokens];
    let qnorm = [1.; HEAD_DIM];
    let mut layers = 0;
    while c.tensors().contains_key(&format!("decoder.transformer_blocks.{layers}.norm1.weight")) {
        if layers >= 128 {
            return Err(bad());
        }
        let prefix = format!("decoder.transformer_blocks.{layers}");
        let n1 = read(c, &format!("{prefix}.norm1.weight"), &[DIM])?;
        let n2 = read(c, &format!("{prefix}.norm2.weight"), &[DIM])?;
        modulation[2 * DIM..3 * DIM].copy_from_slice(&read(c, &format!("{prefix}.scale1"), &[DIM])?);
        modulation[5 * DIM..6 * DIM].copy_from_slice(&read(c, &format!("{prefix}.scale2"), &[DIM])?);
        let cond = Conditioning {
            norm1: &n1,
            norm2: &n2,
            q_norm: &qnorm,
            k_norm: &qnorm,
            angles: &angles,
            modulation: &modulation,
            rows: &rows,
            epsilon: 1e-5,
        };
        let mut failure = None;
        let res = h3_block::forward(g, &mut hidden, &cond, &mut arena, |kind, x, k, y, n| {
            let suffix = match kind {
                Projection::Qkv => "attn.to_qkv",
                Projection::AttentionOut => "attn.to_out",
                Projection::FeedIn => "ff.w1",
                Projection::FeedOut => "ff.w2",
            };
            project(c, &format!("{prefix}.{suffix}"), x, k, y, n).map_err(|e| {
                failure = Some(e);
                crate::ops::Error::Shape
            })?;
            if kind == Projection::Qkv {
                // Checkpoint stores [head,QKV,head_dim]; block uses [QKV,head,head_dim].
                for row in y.as_chunks_mut::<{ 3 * DIM }>().0 {
                    reorder_qkv(row);
                }
            }
            Ok(())
        });
        if let Some(e) = failure {
            return Err(e);
        }
        res.map_err(|_| bad())?;
        layers += 1;
    }
    if layers == 0
        || c.tensors()
            .keys()
            .filter(|n| n.starts_with("decoder.transformer_blocks.") && n.ends_with(".norm1.weight"))
            .count()
            != layers
    {
        return Err(bad());
    }
    let w = read(c, "decoder.norm_out.weight", &[DIM])?;
    let b = read(c, "decoder.norm_out.bias", &[DIM])?;
    let x = &mut hidden[..patches * DIM];
    for row in x.as_chunks_mut::<DIM>().0 {
        let m = row.iter().map(|&v| v as f64).sum::<f64>() / DIM as f64;
        let inv = (row.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / DIM as f64 + 1e-5).sqrt().recip();
        for (j, v) in row.iter_mut().enumerate() {
            *v = (((*v as f64 - m) * inv) as f32) * w[j] + b[j];
        }
    }
    let mut proj = vec![0.; patches * PIXELS_PER_TOKEN];
    project(c, "decoder.proj_out", x, DIM, &mut proj, PIXELS_PER_TOKEN)?;
    let mut planar = vec![0.; proj.len()];
    unpatchify(&proj, height, width, &mut planar)?;
    Ok(planar)
}
fn reorder_qkv(row: &mut [f32]) {
    let mut tmp = [0.; 3 * DIM];
    for h in 0..HEADS {
        for q in 0..3 {
            let src = (h * 3 + q) * HEAD_DIM;
            let dst = q * DIM + h * HEAD_DIM;
            tmp[dst..dst + HEAD_DIM].copy_from_slice(&row[src..src + HEAD_DIM]);
        }
    }
    row.copy_from_slice(&tmp);
}
/// ImageNet de-normalization and ties-to-even RGB8 conversion.
pub fn finalize_rgb(planar: &[f32], rgb: &mut [u8]) -> Result<(), Error> {
    if planar.is_empty()
        || !planar.len().is_multiple_of(3)
        || rgb.len() != planar.len()
        || planar.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let mean = [0.485, 0.456, 0.406];
    let std = [0.229, 0.224, 0.225];
    let n = planar.len() / 3;
    for (i, p) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        for c in 0..3 {
            p[c] = ((planar[c * n + i] * std[c] + mean[c]).clamp(0., 1.) * 255.).round_ties_even() as u8;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn qkv_and_rgb_layout() {
        let mut row = [0.; 3 * DIM];
        for (i, v) in row.iter_mut().enumerate() {
            *v = i as f32;
        }
        reorder_qkv(&mut row);
        assert_eq!(row[HEAD_DIM], (3 * HEAD_DIM) as f32);
        assert_eq!(row[DIM], HEAD_DIM as f32);
        let mut rgb = [0; 6];
        finalize_rgb(&[0., 10., 0., -10., 0., 0.], &mut rgb).unwrap();
        assert_eq!(rgb, [124, 116, 104, 255, 0, 104]);
    }
    #[test]
    fn patch_layout() {
        let p: Vec<f32> = (0..2 * PIXELS_PER_TOKEN).map(|v| v as f32).collect();
        let mut y = vec![0.; p.len()];
        unpatchify(&p, 1, 2, &mut y).unwrap();
        assert_eq!(&y[..16], &p[..16]);
        assert_eq!(&y[16..32], &p[768..784]);
        assert_eq!(y[512], 256.);
        assert_eq!(y[528], 1024.);
        assert!(unpatchify(&p, 2, 2, &mut y).is_err());
    }
    #[test]
    fn channel_layout() {
        let x: Vec<f32> = (0..48).map(|v| v as f32).collect();
        let mut y = [0.; 48];
        denormalize(&x, &[1.; 24], &[2.; 24], &mut y).unwrap();
        assert_eq!(&y[..3], &[1., 5., 9.]);
        assert_eq!(&y[24..27], &[3., 7., 11.]);
        assert!(denormalize(&x, &[0.; 24], &[0.; 24], &mut y).is_err());
    }
}
