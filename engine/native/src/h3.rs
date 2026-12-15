//! MiniMax H3 video/audio grid contract, checked before allocating tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoShape {
    pub width: usize,
    pub height: usize,
    pub frames: usize,
    pub latent_frames: usize,
    pub audio_frames: usize,
}

impl VideoShape {
    pub fn new(width: usize, height: usize, requested: usize) -> Option<Self> {
        if width == 0 || height == 0 || !width.is_multiple_of(32) || !height.is_multiple_of(32) {
            return None;
        }
        let groups = requested.saturating_sub(5).div_ceil(17);
        let frames = groups.checked_mul(17)?.checked_add(5)?;
        let latent_frames = groups.checked_mul(5)?.checked_add(2)?;
        // 40 audio latent frames per second at 24 fps. Exact integer rounding.
        let audio_frames = frames.checked_mul(5)?.checked_add(1)? / 3;
        let s = Self { width, height, frames, latent_frames, audio_frames };
        s.video_elements()?;
        audio_frames.checked_mul(64)?;
        Some(s)
    }
    pub fn video_latents(self) -> [usize; 4] {
        [24, self.latent_frames, self.height / 16, self.width / 16]
    }
    pub fn audio_latents(self) -> [usize; 3] {
        [32, 2, self.audio_frames]
    }
    pub fn video_elements(self) -> Option<usize> {
        self.video_latents().into_iter().try_fold(1usize, usize::checked_mul)
    }
    pub fn video_tokens(self) -> Option<usize> {
        self.latent_frames.checked_mul(self.height / 32)?.checked_mul(self.width / 32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reference_grid() {
        let s = VideoShape::new(1344, 768, 120).unwrap();
        assert_eq!((s.frames, s.latent_frames, s.audio_frames), (124, 37, 207));
        assert_eq!(s.video_latents(), [24, 37, 48, 84]);
        assert_eq!(s.audio_latents(), [32, 2, 207]);
        assert_eq!(s.video_tokens(), Some(37 * 24 * 42));
        let s = VideoShape::new(448, 256, 22).unwrap();
        assert_eq!((s.frames, s.latent_frames, s.audio_frames), (22, 7, 37));
        assert_eq!(VideoShape::new(32, 32, 1).unwrap().frames, 5);
        assert!(VideoShape::new(1000, 768, 124).is_none());
        assert!(VideoShape::new(32, 32, usize::MAX).is_none());
    }
}
