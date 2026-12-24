//! Native rectified-flow schedule and checked Euler execution loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidSchedule,
    InvalidTensor,
    Cancelled,
    ModelFailed,
}
#[derive(Debug, Clone)]
pub struct Schedule {
    video: Vec<f32>,
    audio: Vec<f32>,
}
impl Schedule {
    pub fn uniform(steps: usize, video_shift: f32, audio_shift: f32) -> Result<Self, Error> {
        if steps == 0 || steps > 100_000 {
            return Err(Error::InvalidSchedule);
        }
        let base: Vec<f32> = (0..=steps).map(|i| 1.0 - i as f32 / steps as f32).collect();
        Self::from_base(&base, video_shift, audio_shift)
    }
    /// Pi-Flow rectified-flow schedule with compressed final step (`final_step_size_scale` in `(0, 10]`).
    /// Reduces identically to `uniform` when `final_step_size_scale == 1.0`; `0.5` is the pi-H3 1.5 default.
    pub fn piflow(
        steps: usize,
        video_shift: f32,
        audio_shift: f32,
        final_step_size_scale: f32,
    ) -> Result<Self, Error> {
        if steps == 0
            || steps > 100_000
            || !final_step_size_scale.is_finite()
            || final_step_size_scale <= 0.0
            || final_step_size_scale > 10.0
        {
            return Err(Error::InvalidSchedule);
        }
        if steps == 1 {
            return Self::from_base(&[1.0, 0.0], video_shift, audio_shift);
        }
        let s = f64::from(final_step_size_scale);
        let n = steps as f64;
        let end = s / (n - 1.0 + s);
        let mut base = Vec::with_capacity(steps + 1);
        for i in 0..steps {
            let frac = i as f64 / (n - 1.0);
            base.push((1.0 - frac * (1.0 - end)) as f32);
        }
        base.push(0.0);
        Self::from_base(&base, video_shift, audio_shift)
    }
    /// Beta(0.5, 0.7) two-step schedule on the 1000-point H3 base grid (`[1.0, 0.362, 0.0]`).
    /// Matches ComfyUI's rounded indices `[999, 361]` plus terminal zero.
    pub fn beta57_2step(video_shift: f32, audio_shift: f32) -> Result<Self, Error> {
        Self::from_base(&[1.0, 0.362, 0.0], video_shift, audio_shift)
    }
    /// Compatible partial-denoise schedule starting from `start_base` in `(0, 1]` down to `0.0`.
    pub fn partial(steps: usize, start_base: f32, video_shift: f32, audio_shift: f32) -> Result<Self, Error> {
        if steps == 0 || steps > 100_000 || !start_base.is_finite() || start_base <= 0.0 || start_base > 1.0 {
            return Err(Error::InvalidSchedule);
        }
        let base: Vec<f32> = (0..=steps).map(|i| start_base * (1.0 - i as f32 / steps as f32)).collect();
        Self::from_base(&base, video_shift, audio_shift)
    }
    pub fn from_base(base: &[f32], v: f32, a: f32) -> Result<Self, Error> {
        if base.len() < 2
            || base.last() != Some(&0.0)
            || base.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
            || base.windows(2).any(|w| w[0] <= w[1])
            || [v, a].iter().any(|x| !x.is_finite() || *x <= 0.0)
        {
            return Err(Error::InvalidSchedule);
        }
        let shift = |s: f32, k: f32| {
            if s == 0.0 || s == 1.0 {
                s
            } else {
                ((k as f64 * s as f64) / (1.0 + (k as f64 - 1.0) * s as f64)) as f32
            }
        };
        let video: Vec<_> = base.iter().map(|&s| shift(s, v)).collect();
        let audio: Vec<_> = base.iter().map(|&s| shift(s, a)).collect();
        if [&video, &audio].iter().any(|s| s.windows(2).any(|w| w[0] <= w[1])) {
            return Err(Error::InvalidSchedule);
        }
        Ok(Self { video, audio })
    }
    pub fn video(&self) -> &[f32] {
        &self.video
    }
    pub fn audio(&self) -> &[f32] {
        &self.audio
    }
}
pub struct Latents {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}
/// The model provides velocities, not pixels. Real model backends implement this contract.
pub trait Denoiser {
    fn velocity(&mut self, input: &Latents, sigma_video: f32, sigma_audio: f32) -> Result<Latents, Error>;
    fn step_velocity(&mut self, input: &Latents, video: [f32; 2], audio: [f32; 2]) -> Result<Latents, Error> {
        self.velocity(input, video[0], audio[0])
    }
}
fn finite(x: &[f32]) -> bool {
    x.iter().all(|v| v.is_finite())
}
pub fn euler(input: &[f32], velocity: &[f32], sigma: f32, next: f32) -> Result<Vec<f32>, Error> {
    if input.len() != velocity.len()
        || !finite(input)
        || !finite(velocity)
        || !sigma.is_finite()
        || !next.is_finite()
        || !(0.0..=1.0).contains(&sigma)
        || next < 0.0
        || next > sigma
    {
        return Err(Error::InvalidTensor);
    }
    let out: Vec<_> = input.iter().zip(velocity).map(|(&x, &v)| x + (next - sigma) * v).collect();
    if !finite(&out) {
        return Err(Error::InvalidTensor);
    }
    Ok(out)
}
/// Update an owned latent without allocating a replacement buffer.
/// On error the buffer may be partially modified; the sampler discards it.
fn euler_owned(input: &mut [f32], velocity: &[f32], sigma: f32, next: f32) -> Result<(), Error> {
    if input.len() != velocity.len()
        || !sigma.is_finite()
        || !next.is_finite()
        || !(0.0..=1.0).contains(&sigma)
        || next < 0.0
        || next > sigma
    {
        return Err(Error::InvalidTensor);
    }
    let dt = next - sigma;
    let mut bad = false;
    for (x, &v) in input.iter_mut().zip(velocity) {
        let y = *x + dt * v;
        bad |= !y.is_finite();
        *x = y;
    }
    if bad {
        Err(Error::InvalidTensor)
    } else {
        Ok(())
    }
}
/// Owned-buffer execution path. Cancellation checked before each model call and after it.
pub fn sample(
    model: &mut impl Denoiser,
    schedule: &Schedule,
    mut latent: Latents,
    cancel: impl Fn() -> bool,
) -> Result<Latents, Error> {
    if latent.video.is_empty() || !finite(&latent.video) || !finite(&latent.audio) {
        return Err(Error::InvalidTensor);
    }
    for (v, a) in schedule.video.windows(2).zip(schedule.audio.windows(2)) {
        if cancel() {
            return Err(Error::Cancelled);
        }
        let velocity = model.step_velocity(&latent, [v[0], v[1]], [a[0], a[1]])?;
        if cancel() {
            return Err(Error::Cancelled);
        }
        euler_owned(&mut latent.video, &velocity.video, v[0], v[1])?;
        euler_owned(&mut latent.audio, &velocity.audio, a[0], a[1])?;
    }
    Ok(latent)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn beta57_two_step_matches_h3_reference_grid() {
        let s = Schedule::beta57_2step(12.0, 3.0).unwrap();
        assert_eq!(s.video().len(), 3);
        assert_eq!(s.audio().len(), 3);
        assert_eq!(s.video()[0], 1.0);
        assert_eq!(s.audio()[0], 1.0);
        assert!((s.video()[1] - (12.0 * 0.362 / (1.0 + 11.0 * 0.362))).abs() < 1e-6);
        assert!((s.audio()[1] - (3.0 * 0.362 / (1.0 + 2.0 * 0.362))).abs() < 1e-6);
        assert_eq!(s.video()[2], 0.0);
        assert_eq!(s.audio()[2], 0.0);
        assert!(Schedule::beta57_2step(f32::NAN, 3.0).is_err());
        assert!(Schedule::beta57_2step(12.0, 0.0).is_err());
        assert_ne!(s.video(), Schedule::uniform(2, 12.0, 3.0).unwrap().video());
    }
    #[test]
    fn owned_euler_matches_reference() {
        let values = [
            0.,
            -0.,
            1.,
            -1.,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for x in values {
            for v in values {
                for (s, n) in [(1., 0.), (0.973, 0.9231), (0.8, 0.), (0.5, 0.5), (0., 0.), (f32::NAN, 0.), (0.5, 0.6)] {
                    let mut out = [x];
                    match (euler(&[x], &[v], s, n), euler_owned(&mut out, &[v], s, n)) {
                        (Ok(reference), Ok(())) => assert_eq!(reference[0].to_bits(), out[0].to_bits()),
                        (Err(a), Err(b)) => assert_eq!(a, b),
                        _ => panic!("owned Euler result differs"),
                    }
                }
            }
        }
        assert_eq!(euler_owned(&mut [1.], &[], 1., 0.), Err(Error::InvalidTensor));
        assert_eq!(euler_owned(&mut [], &[], 1., 0.), Ok(()));
        assert_eq!(euler_owned(&mut [1., 2.], &[1., f32::NAN], 1., 0.), Err(Error::InvalidTensor));
    }
    #[test]
    fn sampler_retains_owned_buffers_and_cancels_after_call() {
        let s = Schedule::uniform(4, 12., 3.).unwrap();
        let latent = Latents { video: vec![3.; 96], audio: vec![2.; 64] };
        let pointers = (latent.video.as_ptr(), latent.audio.as_ptr());
        let mut m = Constant { calls: 0 };
        let out = sample(&mut m, &s, latent, || false).unwrap();
        assert_eq!((out.video.as_ptr(), out.audio.as_ptr()), pointers);
        assert_eq!(m.calls, 4);
        let calls = std::cell::Cell::new(0);
        let mut m = Constant { calls: 0 };
        assert!(matches!(
            sample(&mut m, &s, Latents { video: vec![1.], audio: vec![] }, || {
                calls.set(calls.get() + 1);
                calls.get() == 2
            }),
            Err(Error::Cancelled)
        ));
        assert_eq!(m.calls, 1);
    }
    #[test]
    fn matches_h3_turbo_grid() {
        let s = Schedule::uniform(4, 12.0, 3.0).unwrap();
        for (&x, y) in s.video().iter().zip([1.0, 0.9730, 0.9231, 0.8, 0.0]) {
            assert!((x - y).abs() < 1e-4);
        }
        for (&x, y) in s.audio().iter().zip([1.0, 0.9, 0.75, 0.5, 0.0]) {
            assert!((x - y).abs() < 1e-4);
        }
    }
    #[test]
    fn piflow_schedule_matches_reference_grid() {
        let u = Schedule::uniform(4, 6.0, 3.0).unwrap();
        let p1 = Schedule::piflow(4, 6.0, 3.0, 1.0).unwrap();
        for (&a, &b) in u.video().iter().zip(p1.video()) {
            assert!((a - b).abs() < 1e-6);
        }
        let p_half = Schedule::piflow(4, 1.0, 1.0, 0.5).unwrap();
        for (&x, y) in p_half.video().iter().zip([1.0, 5.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, 0.0]) {
            assert!((x - y).abs() < 1e-6, "got {x}, expected {y}");
        }
        assert!(Schedule::piflow(4, 6.0, 3.0, 0.0).is_err());
        assert!(Schedule::piflow(4, 6.0, 3.0, -0.5).is_err());
        assert!(Schedule::piflow(4, 6.0, 3.0, f32::NAN).is_err());
        assert!(Schedule::piflow(4, 6.0, 3.0, 11.0).is_err());
    }
    struct Constant {
        calls: usize,
    }
    impl Denoiser for Constant {
        fn velocity(&mut self, x: &Latents, _: f32, _: f32) -> Result<Latents, Error> {
            self.calls += 1;
            Ok(Latents { video: vec![2.0; x.video.len()], audio: vec![1.0; x.audio.len()] })
        }
    }
    #[test]
    fn executes_all_steps() {
        let p = Schedule::partial(2, 0.35, 12.0, 3.0).unwrap();
        assert!((p.video()[0] - (12.0f64 * 0.35 / (1.0 + 11.0 * 0.35)) as f32).abs() < 1e-6);
        assert_eq!(p.video()[2], 0.0);
        assert!(Schedule::partial(2, 0.0, 12.0, 3.0).is_err());
        let s = Schedule::uniform(4, 12.0, 3.0).unwrap();
        let mut model = Constant { calls: 0 };
        let out = sample(&mut model, &s, Latents { video: vec![3.0], audio: vec![2.0] }, || false).unwrap();
        assert_eq!(model.calls, 4);
        assert!((out.video[0] - 1.0).abs() < 1e-6);
        assert!((out.audio[0] - 1.0).abs() < 1e-6);
    }
    #[test]
    fn rejects_bad_data_and_cancels() {
        assert!(Schedule::uniform(0, 1.0, 1.0).is_err());
        assert!(Schedule::uniform(4, f32::NAN, 1.0).is_err());
        assert!(euler(&[1.0], &[], 1.0, 0.0).is_err());
        let mut m = Constant { calls: 0 };
        let s = Schedule::uniform(4, 1.0, 1.0).unwrap();
        assert!(matches!(
            sample(&mut m, &s, Latents { video: vec![1.0], audio: vec![] }, || true),
            Err(Error::Cancelled)
        ));
        assert_eq!(m.calls, 0);
    }
}
