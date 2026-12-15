//! Sequential tile stitching in FP32 with vertical-then-horizontal blend order.
use crate::{
    checkpoint::{Checkpoint, Error},
    picture_vae::{self, CHANNELS, PATCH},
    vae_plan::Axis,
};
fn bad() -> Error {
    Error::Invalid("picture tile geometry")
}
pub struct Spec {
    pub height: usize,
    pub width: usize,
    pub tile: usize,
    pub overlap: usize,
    pub budget: usize,
}
/// Pixel dimensions in Spec; normalized latent is planar [24,H/16,W/16].
pub fn decode(c: &mut Checkpoint, latent: &[f32], mean: &[f32], std: &[f32], s: Spec) -> Result<Vec<u8>, Error> {
    let lh = s.height / PATCH;
    let lw = s.width / PATCH;
    if lh.checked_mul(lw).and_then(|n| n.checked_mul(CHANNELS)) != Some(latent.len()) || s.tile > 256 {
        return Err(bad());
    }
    let planar = stitch(&s, |y, x, h, w, budget| {
        let th = h / PATCH;
        let tw = w / PATCH;
        let mut z = Vec::with_capacity(CHANNELS * th * tw);
        for ch in 0..CHANNELS {
            for r in y / PATCH..y / PATCH + th {
                let start = (ch * lh + r) * lw + x / PATCH;
                z.extend_from_slice(&latent[start..start + tw]);
            }
        }
        picture_vae::decode_tile_planar(c, &z, th, tw, mean, std, budget)
    })?;
    let mut rgb = vec![0; planar.len()];
    picture_vae::finalize_rgb(&planar, &mut rgb)?;
    Ok(rgb)
}
pub(crate) fn stitch(
    s: &Spec,
    mut tile: impl FnMut(usize, usize, usize, usize, usize) -> Result<Vec<f32>, Error>,
) -> Result<Vec<f32>, Error> {
    let ys = Axis::new(s.height, s.tile, s.overlap)?;
    let xs = Axis::new(s.width, s.tile, s.overlap)?;
    let (h, w) = (ys.length, xs.length);
    let size = s.height.checked_mul(s.width).and_then(|n| n.checked_mul(3)).ok_or(Error::Budget)?;
    let strip = ys.overlaps.iter().copied().max().unwrap_or(0);
    let reserve = size
        .checked_mul(5)
        .and_then(|v| v.checked_add(strip.checked_mul(s.width)?.checked_mul(12)?))
        .and_then(|v| v.checked_add(h.checked_mul(w)?.checked_mul(16)?))
        .ok_or(Error::Budget)?;
    let budget = s.budget.checked_sub(reserve).ok_or(Error::Budget)?;
    let mut canvas = vec![0.; size];
    for (i, &y) in ys.starts.iter().enumerate() {
        let oy = if i == 0 { 0 } else { ys.overlaps[i - 1] };
        let mut top = Vec::with_capacity(3 * oy * s.width);
        for ch in 0..3 {
            for dy in 0..oy {
                let off = (ch * s.height + y + dy) * s.width;
                top.extend_from_slice(&canvas[off..off + s.width]);
            }
        }
        for (j, &x) in xs.starts.iter().enumerate() {
            let ox = if j == 0 { 0 } else { xs.overlaps[j - 1] };
            let mut a = tile(y, x, h, w, budget)?;
            if a.len() != 3 * h * w || a.iter().any(|v| !v.is_finite()) {
                return Err(bad());
            }
            for ch in 0..3 {
                for dy in 0..oy {
                    let b = dy as f32 / oy as f32;
                    for dx in 0..w {
                        let k = (ch * h + dy) * w + dx;
                        a[k] = top[(ch * oy + dy) * s.width + x + dx] * (1. - b) + a[k] * b;
                    }
                }
                for dy in 0..h {
                    for dx in 0..ox {
                        let b = dx as f32 / ox as f32;
                        let k = (ch * h + dy) * w + dx;
                        a[k] = canvas[(ch * s.height + y + dy) * s.width + x + dx] * (1. - b) + a[k] * b;
                    }
                }
                for dy in 0..h {
                    let dst = (ch * s.height + y + dy) * s.width + x;
                    let src = (ch * h + dy) * w;
                    canvas[dst..dst + w].copy_from_slice(&a[src..src + w]);
                }
            }
        }
    }
    Ok(canvas)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_axes_blend() {
        let s = Spec { height: 48, width: 48, tile: 32, overlap: 16, budget: 1024 * 1024 };
        let a = stitch(&s, |y, x, h, w, _| Ok(vec![(y + x) as f32; 3 * h * w])).unwrap();
        assert_eq!(a[0], 0.);
        assert_eq!(a[16], 0.);
        assert_eq!(a[24], 8.);
        assert_eq!(a[24 * 48 + 24], 16.);
        assert_eq!(a[47 * 48 + 47], 32.);
    }
    #[test]
    fn single_tile_and_budget() {
        let mut s = Spec { height: 32, width: 16, tile: 32, overlap: 16, budget: 1024 * 1024 };
        let a = stitch(&s, |_, _, h, w, _| Ok(vec![0.25; 3 * h * w])).unwrap();
        assert!(a.iter().all(|&v| v == 0.25));
        s.budget = 0;
        assert!(stitch(&s, |_, _, _, _, _| unreachable!()).is_err());
    }
}
