//! Checked VAE tile/chunk geometry. Decoder kernels are not implemented here.
use crate::checkpoint::Error;
fn bad() -> Error {
    Error::Invalid("VAE geometry")
}
#[derive(Debug, PartialEq, Eq)]
pub struct Axis {
    pub starts: Vec<usize>,
    pub length: usize,
    pub overlaps: Vec<usize>,
}
impl Axis {
    pub fn new(length: usize, tile: usize, overlap: usize) -> Result<Self, Error> {
        if length == 0 || tile == 0 || overlap >= tile || ![length, tile, overlap].iter().all(|v| v.is_multiple_of(16))
        {
            return Err(bad());
        }
        if length <= tile {
            return Ok(Self { starts: vec![0], length, overlaps: vec![] });
        }
        let stride = tile - overlap;
        let count = 1 + (length - tile).div_ceil(stride);
        if count > 65536 {
            return Err(Error::Budget);
        }
        let extra = (tile.checked_add((count - 1).checked_mul(stride).ok_or(Error::Budget)?).ok_or(Error::Budget)?
            - length)
            / 16;
        let mut overlaps = vec![overlap; count - 1];
        let n = overlaps.len();
        for (i, v) in overlaps.iter_mut().enumerate() {
            *v += 16 * (extra / n + usize::from(i < extra % n));
            if *v >= tile {
                return Err(bad());
            }
        }
        let mut starts = Vec::with_capacity(count);
        starts.push(0);
        for &o in &overlaps {
            starts.push(starts.last().copied().unwrap() + tile - o);
        }
        Ok(Self { starts, length: tile, overlaps })
    }
}
/// Nearest whole PCM sample to the video endpoint, for an integer frame rate.
/// Keep the untrimmed decoder waveform separately; this is the mux timeline.
pub fn pcm_samples_for_frames(frames: usize, fps: usize, rate: usize) -> Result<usize, Error> {
    if frames == 0 || fps == 0 || rate == 0 {
        return Err(bad());
    }
    frames.checked_mul(rate).and_then(|n| n.checked_add(fps / 2)).map(|n| n / fps).ok_or(Error::Budget)
}
#[derive(Debug, PartialEq, Eq)]
pub struct Temporal {
    pub pad_tokens: usize,
    pub chunks: usize,
    pub frames: usize,
    padded: usize,
    still: bool,
}
/// A decoder window keeps frames 3..20 and 23..28, clipped to its length.
/// The second segment is the overlap tail, not an additional emitted clip.
#[derive(Debug, PartialEq, Eq)]
pub struct KeptFrames {
    pub indices: [usize; 22],
    pub main: usize,
    pub tail: usize,
}
impl KeptFrames {
    pub fn as_slice(&self) -> &[usize] {
        &self.indices[..self.main + self.tail]
    }
}
impl Temporal {
    pub fn new(n: usize) -> Result<Self, Error> {
        if n == 0 || n > 1_000_000 {
            return Err(bad());
        }
        // One-latent still decode uses five repeated latent positions and retains frame 3.
        if n == 1 {
            return Ok(Self { pad_tokens: 4, chunks: 1, frames: 1, padded: 5, still: true });
        }
        let pseudo = n + 3;
        let mut pad = (5 - pseudo % 5) % 5;
        let mut chunks = (pseudo + pad) / 5 - 1;
        if chunks == 0 {
            pad += 5;
            chunks = 1;
        }
        let padded = n + pad;
        // Each full group of five contributes 17 frames, and a partial group loses three.
        let frames = 4 * n - 3 * n.div_ceil(5);
        Ok(Self { pad_tokens: pad, chunks, frames, padded, still: false })
    }
    pub fn chunk(&self, i: usize) -> Option<std::ops::Range<usize>> {
        (i < self.chunks).then(|| i * 5..(i * 5 + 7).min(self.padded))
    }
    pub fn kept(&self, i: usize) -> Option<KeptFrames> {
        let decoded = self.chunk(i)?.len() * 4;
        if self.still {
            let mut indices = [0; 22];
            indices[0] = 3;
            return Some(KeptFrames { indices, main: 1, tail: 0 });
        }
        let main = decoded.min(20).saturating_sub(3);
        let tail = decoded.saturating_sub(20).saturating_sub(3);
        let mut indices = [0; 22];
        for (j, x) in indices[..main].iter_mut().enumerate() {
            *x = j + 3;
        }
        for (j, x) in indices[main..main + tail].iter_mut().enumerate() {
            *x = j + 23;
        }
        Some(KeptFrames { indices, main, tail })
    }
}

/// Choose the largest safe CUDA Video VAE spatial tile size in `[256, 512]` (multiple of 16)
/// that fits inside an optional native GPU buffer cap while minimizing redundant tiled decodes.
pub fn choose_cuda_tile(px_h: usize, px_w: usize, device_cap_bytes: Option<usize>, vram_cache_bytes: usize) -> usize {
    let target = px_h.max(px_w).div_ceil(16).saturating_mul(16).clamp(256, 512);
    let Some(cap) = device_cap_bytes else {
        return target;
    };
    let mut candidates = [target, 384, 320, 256];
    for &cand in &candidates {
        if cand > target || cand < 256 {
            continue;
        }
        let tile_h = px_h.min(cand);
        let tile_w = px_w.min(cand);
        let tokens = 7usize.saturating_mul(tile_h / 16).saturating_mul(tile_w / 16).saturating_add(5);
        // 180,424 B/token Video VAE arena + 384 MiB margin for fallback staging & norms.
        let arena_bytes = tokens.saturating_mul(180_500);
        let needed = vram_cache_bytes.saturating_add(arena_bytes).saturating_add(384 * 1024 * 1024);
        if needed <= cap {
            return cand;
        }
    }
    let _ = &mut candidates;
    256
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_tiles() {
        assert_eq!(Axis::new(448, 256, 64).unwrap(), Axis { starts: vec![0, 192], length: 256, overlaps: vec![64] });
        assert_eq!(Axis::new(768, 256, 64).unwrap().starts, [0, 160, 336, 512]);
        assert_eq!(Axis::new(1344, 256, 64).unwrap().starts.len(), 7);
        assert_eq!(Axis::new(1344, 256, 32).unwrap().starts.len(), 6);
        assert_eq!(Axis::new(288, 512, 64).unwrap(), Axis { starts: vec![0], length: 288, overlaps: vec![] });
        assert_eq!(Axis::new(512, 512, 64).unwrap(), Axis { starts: vec![0], length: 512, overlaps: vec![] });
        assert!(Axis::new(448, 256, 256).is_err());
    }
    #[test]
    fn choose_cuda_tile_respects_caps_and_geometry() {
        assert_eq!(choose_cuda_tile(256, 256, None, 0), 256);
        assert_eq!(choose_cuda_tile(256, 384, None, 0), 384);
        assert_eq!(choose_cuda_tile(288, 512, None, 0), 512);
        assert_eq!(choose_cuda_tile(720, 1280, None, 0), 512);
        let gib = 1024 * 1024 * 1024;
        assert_eq!(choose_cuda_tile(288, 512, Some(3 * gib), 1536 * 1024 * 1024), 512);
        assert_eq!(choose_cuda_tile(288, 512, Some(2 * gib), 1536 * 1024 * 1024), 256);
    }
    #[test]
    fn pcm_mux_timeline_matches_nearest_sample() {
        assert_eq!(pcm_samples_for_frames(22, 24, 32000).unwrap(), 29333);
        assert_eq!(pcm_samples_for_frames(39, 24, 32000).unwrap(), 52000);
        assert_eq!(pcm_samples_for_frames(288, 24, 32000).unwrap(), 384000);
        for frames in 1..=100_000 {
            let n = pcm_samples_for_frames(frames, 24, 32000).unwrap();
            assert!((n * 24).abs_diff(frames * 32000) <= 12);
        }
        assert!(pcm_samples_for_frames(0, 24, 32000).is_err());
        assert!(pcm_samples_for_frames(1, 0, 32000).is_err());
        assert!(pcm_samples_for_frames(1, 24, 0).is_err());
        assert!(pcm_samples_for_frames(usize::MAX, 24, 32000).is_err());
    }
    #[test]
    fn reference_temporal() {
        for (n, ch, frames) in [(1, 1, 1), (2, 1, 5), (7, 1, 22), (12, 2, 39), (37, 7, 124)] {
            let p = Temporal::new(n).unwrap();
            assert_eq!(p.chunks, ch);
            assert_eq!(p.frames, frames);
        }
        assert_eq!(Temporal::new(12).unwrap().chunk(1), Some(5..12));
        let still = Temporal::new(1).unwrap();
        assert_eq!(still.chunk(0), Some(0..5));
        assert_eq!(still.kept(0).unwrap().as_slice(), [3]);
        assert!(Temporal::new(0).is_err());
    }
    #[test]
    fn frame_count_matches_window_enumeration() {
        for n in (2..=8192).chain(999_995..=1_000_000) {
            let p = Temporal::new(n).unwrap();
            let mut count = 0;
            let mut tail = 0;
            for i in 0..p.chunks {
                let clip = p.chunk(i).unwrap().len() * 4;
                count += clip.min(20).saturating_sub(3);
                tail = clip.saturating_sub(20).min(20).saturating_sub(3);
            }
            let trim = (0..p.pad_tokens).map(|i| if (n + i).is_multiple_of(5) { 1 } else { 4 }).sum::<usize>();
            assert_eq!(p.frames, count + tail - trim);
        }
    }
    #[test]
    fn kept_frames_match_chunk_geometry() {
        for n in 2..=2048 {
            let p = Temporal::new(n).unwrap();
            for i in 0..p.chunks {
                let frames = p.chunk(i).unwrap().len() * 4;
                let expected: Vec<_> = (0..frames).filter(|f| f % 20 >= 3).collect();
                let k = p.kept(i).unwrap();
                assert_eq!(k.as_slice(), expected);
                assert_eq!(k.main, expected.iter().filter(|&&f| f < 20).count());
                assert_eq!(k.tail, expected.iter().filter(|&&f| f >= 20).count());
            }
            assert!(p.kept(p.chunks).is_none());
        }
    }
}
