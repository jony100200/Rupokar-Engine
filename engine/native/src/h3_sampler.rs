//! Bridge the real dense H3 denoiser to the native sampler.
use crate::{
    checkpoint::{Checkpoint, Error},
    h3_denoiser::{self, Input, Output},
    packed_gpu::PackedBackend,
    sampling::{self, Denoiser, Latents},
};
use std::time::Instant;
/// Zero-VRAM CPU velocity history for damped 1st-order Taylor/FasterCache forecasting on reused steps.
const EXTRAP_DAMPING: f32 = 0.35;
const EXTRAP_MAX_RATIO: f32 = 1.5;

#[derive(Default)]
struct VelocityCache {
    prev: Option<(f32, f32, Latents)>,
    prev2: Option<(f32, f32, Latents)>,
}

impl VelocityCache {
    fn record(&mut self, v_sigma: f32, a_sigma: f32, lat: &Latents) {
        self.prev2 = self.prev.take();
        self.prev = Some((v_sigma, a_sigma, Latents { video: lat.video.clone(), audio: lat.audio.clone() }));
    }
    fn predict(&self, v_sigma: f32, a_sigma: f32) -> Option<Latents> {
        let (sv1, sa1, l1) = self.prev.as_ref()?;
        let Some((sv2, sa2, l2)) = self.prev2.as_ref() else {
            return Some(Latents { video: l1.video.clone(), audio: l1.audio.clone() });
        };
        let ratio = |cur: f32, s1: f32, s2: f32| -> f32 {
            let ds = s1 - s2;
            if ds.abs() > 1e-6 { ((cur - s1) / ds).clamp(0.0, EXTRAP_MAX_RATIO) * EXTRAP_DAMPING } else { 0.0 }
        };
        let extrap = |cur: &[f32], old: &[f32], w: f32| -> Vec<f32> {
            if w == 0.0 || cur.len() != old.len() {
                return cur.to_vec();
            }
            cur.iter()
                .zip(old)
                .map(|(&a, &b)| {
                    let y = a + w * (a - b);
                    if y.is_finite() { y } else { a }
                })
                .collect()
        };
        Some(Latents {
            video: extrap(&l1.video, &l2.video, ratio(v_sigma, *sv1, *sv2)),
            audio: extrap(&l1.audio, &l2.audio, ratio(a_sigma, *sa1, *sa2)),
        })
    }
}

pub struct Model<'a> {
    pub checkpoint: &'a mut Checkpoint,
    pub context: &'a [f32],
    pub video_shape: [usize; 4],
    pub audio_frames: usize,
    pub backend: Option<&'a mut dyn PackedBackend>,
    #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
    pub cuda_full: Option<&'a mut crate::cuda::Cuda>,
    pub opencl_full: Option<&'a mut crate::opencl::OpenCl>,
    pub packed_budget: usize,
    pub calls: usize,
    pub refine_s: f64,
    pub blocks_s: f64,
    pub head_s: f64,
    pub packed_projections: usize,
    pub step_seconds: Vec<f64>,
    pub last_error: Option<Error>,
    /// Reference image latents conditioning every denoiser call (empty = none).
    pub refs: Vec<h3_denoiser::RefLatent>,
    /// Seed of the reference noise augmentation (the generation seed).
    pub ref_seed: u64,
    cached_refined: Option<Vec<f32>>,
    h5_adapters: std::collections::BTreeMap<String, crate::h5_loader::Adapter>,
    lora_adapters: crate::lora::FfnBank,
    gpu_lora: crate::lora::GpuLoraStack,
    moe_bank: Option<crate::h3_moe::Bank>,
    teacache: Option<(crate::teacache::Config, crate::teacache::State, VelocityCache)>,
}
impl<'a> Model<'a> {
    pub fn cpu(
        checkpoint: &'a mut Checkpoint,
        context: &'a [f32],
        video_shape: [usize; 4],
        audio_frames: usize,
    ) -> Self {
        Self {
            checkpoint,
            context,
            video_shape,
            audio_frames,
            backend: None,
            #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
            cuda_full: None,
            opencl_full: None,
            packed_budget: h3_denoiser::DEFAULT_BUDGET,
            calls: 0,
            refine_s: 0.0,
            blocks_s: 0.0,
            head_s: 0.0,
            packed_projections: 0,
            step_seconds: Vec::new(),
            last_error: None,
            refs: Vec::new(),
            ref_seed: 0,
            cached_refined: None,
            h5_adapters: Default::default(),
            lora_adapters: Default::default(),
            gpu_lora: Default::default(),
            moe_bank: None,
            teacache: None,
        }
    }
    pub fn with_backend(
        checkpoint: &'a mut Checkpoint,
        context: &'a [f32],
        video_shape: [usize; 4],
        audio_frames: usize,
        backend: &'a mut dyn PackedBackend,
        packed_budget: usize,
    ) -> Self {
        let mut model = Self::cpu(checkpoint, context, video_shape, audio_frames);
        model.backend = Some(backend);
        model.packed_budget = packed_budget;
        model
    }
    #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
    pub fn with_cuda_full(
        checkpoint: &'a mut Checkpoint,
        context: &'a [f32],
        video_shape: [usize; 4],
        audio_frames: usize,
        cuda: &'a mut crate::cuda::Cuda,
        packed_budget: usize,
    ) -> Self {
        let mut model = Self::cpu(checkpoint, context, video_shape, audio_frames);
        model.cuda_full = Some(cuda);
        model.packed_budget = packed_budget;
        model
    }
    pub fn with_opencl_full(
        checkpoint: &'a mut Checkpoint,
        context: &'a [f32],
        video_shape: [usize; 4],
        audio_frames: usize,
        opencl: &'a mut crate::opencl::OpenCl,
        packed_budget: usize,
    ) -> Self {
        let mut model = Self::cpu(checkpoint, context, video_shape, audio_frames);
        model.opencl_full = Some(opencl);
        model.packed_budget = packed_budget;
        model
    }
    /// Opt-in correction; only the qualified full OpenCL path supports it.
    pub fn set_h5(
        &mut self,
        adapters: std::collections::BTreeMap<String, crate::h5_loader::Adapter>,
    ) -> Result<(), Error> {
        if !adapters.is_empty() && self.opencl_full.is_none() {
            return Err(Error::Unsupported);
        }
        self.h5_adapters = adapters;
        Ok(())
    }
    pub fn set_lora(&mut self, bank: crate::lora::FfnBank) -> Result<(), Error> {
        if !bank.is_empty() && self.opencl_full.is_none() { return Err(Error::Unsupported); }
        self.lora_adapters = bank;
        Ok(())
    }
    pub fn set_gpu_lora(&mut self, stack: crate::lora::GpuLoraStack) -> Result<(), Error> {
        if !stack.is_empty() && self.opencl_full.is_none() {
            return Err(Error::Unsupported);
        }
        self.gpu_lora = stack;
        Ok(())
    }
    pub fn set_moe(&mut self, bank: crate::h3_moe::Bank) -> Result<(), Error> {
        if self.opencl_full.is_none() { return Err(Error::Unsupported); }
        bank.compatible(self.checkpoint, &self.h5_adapters, &self.lora_adapters)?;
        self.moe_bank = Some(bank);
        Ok(())
    }
    /// Opt-in TeaCache adaptive step reuse; always computes first (step 0) and last (step N-1) steps.
    pub fn set_teacache(&mut self, threshold: f64, total_steps: usize) -> Result<(), Error> {
        if threshold <= 0.0 || !threshold.is_finite() || total_steps < 3 {
            return Err(Error::Invalid("teacache requires finite threshold > 0 and steps >= 3"));
        }
        let cfg = crate::teacache::Config::new(threshold, 1, -1, total_steps)
            .map_err(|_| Error::Invalid("teacache config"))?;
        self.teacache = Some((cfg, crate::teacache::State::default(), VelocityCache::default()));
        Ok(())
    }
    pub fn teacache_counts(&self) -> (usize, usize) {
        self.teacache.as_ref().map_or((0, 0), |(_, st, _)| st.counts())
    }
    pub fn moe_calls(&self) -> usize { self.moe_bank.as_ref().map_or(0, |b| b.calls()) }
    pub fn moe_residual_calls(&self) -> usize { self.moe_bank.as_ref().map_or(0, |b| b.residual_calls()) }
    pub fn lora_calls(&self) -> usize { self.lora_adapters.calls() }
    pub fn gpu_lora_calls(&self) -> usize { self.gpu_lora.calls }
    pub fn h5_calls(&self) -> usize {
        self.h5_adapters.values().map(|adapter| adapter.calls()).sum()
    }
    #[allow(clippy::type_complexity)]
    pub fn take_adapters(
        &mut self,
    ) -> (
        std::collections::BTreeMap<String, crate::h5_loader::Adapter>,
        crate::lora::FfnBank,
        crate::lora::GpuLoraStack,
        Option<crate::h3_moe::Bank>,
    ) {
        (
            std::mem::take(&mut self.h5_adapters),
            std::mem::take(&mut self.lora_adapters),
            std::mem::take(&mut self.gpu_lora),
            self.moe_bank.take(),
        )
    }
    fn record_output(
        &mut self,
        res: Result<Output, Error>,
        step_start: Instant,
        v_sigma: f32,
        a_sigma: f32,
    ) -> Result<Latents, sampling::Error> {
        match res {
            Ok(o) if o.complete => {
                self.calls += 1;
                self.refine_s += o.timing.refine_s;
                self.blocks_s += o.timing.blocks_s;
                self.head_s += o.timing.head_s;
                self.packed_projections += o.timing.packed_projections;
                self.step_seconds.push(step_start.elapsed().as_secs_f64());
                let lat = Latents { video: o.video, audio: o.audio };
                if let Some((_, _, cache)) = self.teacache.as_mut() {
                    cache.record(v_sigma, a_sigma, &lat);
                }
                Ok(lat)
            }
            Ok(_) => Err(sampling::Error::ModelFailed),
            Err(e) => {
                self.last_error = Some(e);
                Err(sampling::Error::ModelFailed)
            }
        }
    }
}
impl Denoiser for Model<'_> {
    fn velocity(&mut self, _: &Latents, _: f32, _: f32) -> Result<Latents, sampling::Error> {
        Err(sampling::Error::InvalidSchedule)
    }
    fn step_velocity(&mut self, input: &Latents, v: [f32; 2], a: [f32; 2]) -> Result<Latents, sampling::Error> {
        if let Some((cfg, state, cache)) = self.teacache.as_mut() {
            match state.advance(*cfg, &input.video) {
                Ok(crate::teacache::Decision::Reuse) => {
                    if let Some(pred) = cache.predict(v[0], a[0]) {
                        self.calls += 1;
                        self.step_seconds.push(0.0);
                        return Ok(pred);
                    }
                }
                Ok(crate::teacache::Decision::Compute) => {}
                Err(_) => {
                    self.last_error = Some(Error::Invalid("teacache advance failure"));
                    return Err(sampling::Error::ModelFailed);
                }
            }
        }
        let step_start = Instant::now();
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        if let Some(cuda) = self.cuda_full.as_deref_mut() {
            if self.cached_refined.is_none() {
                let start = Instant::now();
                match crate::h3_cuda::refine_context(self.checkpoint, self.context, cuda) {
                    Ok((refined, packed_count)) => {
                        self.refine_s += start.elapsed().as_secs_f64();
                        self.packed_projections += packed_count;
                        self.cached_refined = Some(refined);
                    }
                    Err(e) => {
                        self.last_error = Some(e);
                        return Err(sampling::Error::ModelFailed);
                    }
                }
            }
            let res = crate::h3_cuda::forward(
                self.checkpoint,
                Input {
                    context: self.context,
                    pre_refined: self.cached_refined.as_deref(),
                    video: &input.video,
                    video_shape: self.video_shape,
                    audio: &input.audio,
                    audio_frames: self.audio_frames,
                    video_t: 1. - v[0],
                    audio_t: 1. - a[0],
                    head: 0,
                    next_sigma: Some(v[1]),
                    max_blocks: 50,
                    refs: &self.refs,
                    ref_seed: self.ref_seed,
                },
                cuda,
                |_| {},
            );
            return self.record_output(res, step_start, v[0], a[0]);
        }
        if let Some(ocl) = self.opencl_full.as_deref_mut() {
            if self.cached_refined.is_none() {
                let start = Instant::now();
                let gpu_lora_ref = if self.gpu_lora.is_empty() { None } else { Some(&mut self.gpu_lora) };
                match crate::h3_opencl::refine_context_with_lora(self.checkpoint, self.context, ocl, gpu_lora_ref) {
                    Ok((refined, packed_count)) => {
                        self.refine_s += start.elapsed().as_secs_f64();
                        self.packed_projections += packed_count;
                        self.cached_refined = Some(refined);
                    }
                    Err(e) => {
                        self.last_error = Some(e);
                        return Err(sampling::Error::ModelFailed);
                    }
                }
            }
            let gpu_lora = if self.gpu_lora.is_empty() { None } else { Some(&mut self.gpu_lora) };
            let res = crate::h3_opencl::forward_with_moe_and_lora(
                self.checkpoint,
                Input {
                    context: self.context,
                    pre_refined: self.cached_refined.as_deref(),
                    video: &input.video,
                    video_shape: self.video_shape,
                    audio: &input.audio,
                    audio_frames: self.audio_frames,
                    video_t: 1. - v[0],
                    audio_t: 1. - a[0],
                    head: 0,
                    next_sigma: Some(v[1]),
                    max_blocks: 50,
                    refs: &self.refs,
                    ref_seed: self.ref_seed,
                },
                ocl,
                |_| {},
                Some(&self.h5_adapters),
                Some(&self.lora_adapters),
                self.moe_bank.as_mut(),
                gpu_lora,
            );
            return self.record_output(res, step_start, v[0], a[0]);
        }
        if self.cached_refined.is_none() {
            let start = Instant::now();
            match h3_denoiser::refine_context(
                self.checkpoint,
                self.context,
                self.backend.as_deref_mut(),
                self.packed_budget,
            ) {
                Ok((refined, packed_count)) => {
                    self.refine_s += start.elapsed().as_secs_f64();
                    self.packed_projections += packed_count;
                    self.cached_refined = Some(refined);
                }
                Err(e) => {
                    self.last_error = Some(e);
                    return Err(sampling::Error::ModelFailed);
                }
            }
        }
        let result = h3_denoiser::forward_with_backend(
            self.checkpoint,
            Input {
                context: self.context,
                pre_refined: self.cached_refined.as_deref(),
                video: &input.video,
                video_shape: self.video_shape,
                audio: &input.audio,
                audio_frames: self.audio_frames,
                video_t: 1. - v[0],
                audio_t: 1. - a[0],
                head: 0,
                next_sigma: Some(v[1]),
                max_blocks: 50,
                refs: &self.refs,
                ref_seed: self.ref_seed,
            },
            self.backend.as_deref_mut(),
            self.packed_budget,
            |_| {},
        );
        self.record_output(result, step_start, v[0], a[0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn velocity_cache_extrapolates_linear_trajectory_and_clamps() {
        let mut cache = VelocityCache::default();
        assert!(cache.predict(0.9, 0.9).is_none());
        cache.record(1.0, 1.0, &Latents { video: vec![2.0, -4.0], audio: vec![1.0] });
        let p0 = cache.predict(0.8, 0.8).unwrap();
        assert_eq!(p0.video, vec![2.0, -4.0]);
        assert_eq!(p0.audio, vec![1.0]);

        cache.record(0.8, 0.8, &Latents { video: vec![4.0, -2.0], audio: vec![3.0] });
        let p1 = cache.predict(0.6, 0.6).unwrap();
        // ratio = (0.6 - 0.8) / (0.8 - 1.0) = 1.0 -> weight = 0.35 -> 4.0 + 0.35 * 2.0 = 4.7
        assert!((p1.video[0] - 4.7).abs() < 1e-6);
        assert!((p1.video[1] - (-1.3)).abs() < 1e-6);
        assert!((p1.audio[0] - 3.7).abs() < 1e-6);

        // Large step jump clamps ratio at 1.5 -> weight = 0.525 -> 4.0 + 0.525 * 2.0 = 5.05
        let p_clamp = cache.predict(0.0, 0.0).unwrap();
        assert!((p_clamp.video[0] - 5.05).abs() < 1e-6);
    }
}
