//! CPU FP32 reference for H3 BigVGAN anti-aliased SnakeBeta.
//! Input/output are time-major rows; each stereo stream is processed separately.
//! Replicated boundaries and filter phase match the H3 audio decoder contract.
use crate::checkpoint::Error;

fn bad() -> Error {
    Error::Invalid("audio activation geometry or value")
}

pub struct AliasFilter<'a> {
    pub up: &'a [f32; 12],
    pub down: &'a [f32; 12],
    // Prepared exp(alpha), 1/(exp(beta)+1e-9).
    pub alpha: &'a [f32],
    pub inv_beta: &'a [f32],
}
fn validate(x: &[f32], y: &[f32], f: &AliasFilter<'_>) -> Result<(usize, usize), Error> {
    let c = f.alpha.len();
    if c == 0
        || f.inv_beta.len() != c
        || x.is_empty()
        || !x.len().is_multiple_of(c)
        || x.len() != y.len()
        || x.len() > isize::MAX as usize / 4
        || [x, f.alpha, f.inv_beta, f.up, f.down].iter().any(|s| s.iter().any(|v| !v.is_finite()))
        || f.alpha.iter().chain(f.inv_beta).any(|&v| v <= 0.)
    {
        return Err(bad());
    }
    Ok((x.len() / c, c))
}
fn up_row(x: &[f32], rows: usize, c: usize, u: usize, f: &AliasFilter<'_>, dst: &mut [f32]) {
    let q = (u / 2) as isize;
    let odd = u % 2;
    dst.fill(0.);
    for j in 0..6 {
        let tap = 2 * j + 1 - odd;
        let row = (q + 2 + odd as isize - j as isize).clamp(0, rows as isize - 1) as usize;
        let w = f.up[tap];
        for (a, &v) in dst.iter_mut().zip(&x[row * c..(row + 1) * c]) {
            *a = v.mul_add(w, *a);
        }
    }
    for ((v, &a), &ib) in dst.iter_mut().zip(f.alpha).zip(f.inv_beta) {
        let z = *v * 2.;
        let s = (a * z).sin();
        *v = (s * s).mul_add(ib, z);
    }
}
fn down_row(up: &[f32], rows: usize, c: usize, q: usize, ring: usize, f: &AliasFilter<'_>, dst: &mut [f32]) {
    dst.fill(0.);
    for (j, &w) in f.down.iter().enumerate() {
        let row = (2 * q as isize + j as isize - 5).clamp(0, 2 * rows as isize - 1) as usize % ring;
        for (a, &v) in dst.iter_mut().zip(&up[row * c..(row + 1) * c]) {
            *a = v.mul_add(w, *a);
        }
    }
}
/// Materialized independent scheduling baseline. Scratch is exactly 2*N*C floats.
pub fn alias_materialized(x: &[f32], y: &mut [f32], f: &AliasFilter<'_>, scratch: &mut [f32]) -> Result<(), Error> {
    let (n, c) = validate(x, y, f)?;
    if scratch.len() != 2 * x.len() {
        return Err(Error::Budget);
    }
    for (u, dst) in scratch.chunks_exact_mut(c).enumerate() {
        up_row(x, n, c, u, f, dst);
    }
    for (q, dst) in y.chunks_exact_mut(c).enumerate() {
        down_row(scratch, n, c, q, 2 * n, f, dst);
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(())
}
/// Streaming schedule: compute each oversampled row once, consume before reuse.
/// Only min(2*N,12)*C floats of caller-owned scratch, no heap allocation.
pub fn alias_ring(x: &[f32], y: &mut [f32], f: &AliasFilter<'_>, scratch: &mut [f32]) -> Result<(), Error> {
    let (n, c) = validate(x, y, f)?;
    let ring = (2 * n).min(12);
    if scratch.len() != ring * c {
        return Err(Error::Budget);
    }
    let mut next = 0;
    for (q, dst) in y.chunks_exact_mut(c).enumerate() {
        let last = (2 * q + 6).min(2 * n - 1);
        while next <= last {
            let i = next % ring * c;
            up_row(x, n, c, next, f, &mut scratch[i..i + c]);
            next += 1;
        }
        down_row(scratch, n, c, q, ring, f, dst);
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(())
}

/// H3 decoder-only audio VAE checkpoint contract.
pub const UP_RATES: [usize; 7] = [5, 5, 2, 2, 2, 2, 2];
pub const UP_KERNELS: [usize; 7] = [9, 9, 4, 4, 4, 4, 4];
pub const RES_KERNELS: [usize; 3] = [3, 7, 11];
pub const SAMPLE_RATE: usize = 32000;
pub const STEP_SAMPLES: usize = 800;
pub const LATENT_CHANNELS: usize = 32;
pub const STREAMS: usize = 2;
pub const CHUNK_CORE_STEPS: usize = 256;
pub const CHUNK_HALO_STEPS: usize = 32;
pub const MAX_CHUNK_STEPS: usize = CHUNK_CORE_STEPS + 2 * CHUNK_HALO_STEPS;

#[derive(Debug, Clone, Copy)]
pub struct DecodeSpec {
    pub steps: usize,
    pub budget: usize,
    pub ring: bool,
}

#[derive(Clone, Copy)]
struct DecoderDims {
    latent_ch: usize,
    mid_ch: usize,
    base_ch: usize,
    core_steps: usize,
    halo_steps: usize,
}
impl DecoderDims {
    const H3: Self = Self {
        latent_ch: LATENT_CHANNELS,
        mid_ch: 2048,
        base_ch: 1024,
        core_steps: CHUNK_CORE_STEPS,
        halo_steps: CHUNK_HALO_STEPS,
    };
    fn final_ch(self) -> usize {
        self.base_ch >> 7
    }
    fn max_stage_elems_per_step(self) -> usize {
        let mut max_e = self.mid_ch.max(self.base_ch);
        let mut mult = 1usize;
        for (stage, &rate) in UP_RATES.iter().enumerate() {
            mult *= rate;
            let c = self.base_ch >> (stage + 1);
            max_e = max_e.max(mult * c);
        }
        max_e
    }
}
#[derive(Debug, PartialEq, Eq)]
pub struct AudioContract {
    pub tensors: usize,
    pub bytes: u64,
}
fn visit_decoder_with(
    d: DecoderDims,
    mut expect: impl FnMut(&str, &[usize]) -> Result<(), Error>,
) -> Result<(), Error> {
    fn conv(
        e: &mut impl FnMut(&str, &[usize]) -> Result<(), Error>,
        name: &str,
        input: usize,
        output: usize,
        k: usize,
        transpose: bool,
    ) -> Result<(), Error> {
        let shape = if transpose { [input, output, k] } else { [output, input, k] };
        e(&format!("{name}.weight"), &shape)?;
        e(&format!("{name}.bias"), &[output])
    }
    fn act(e: &mut impl FnMut(&str, &[usize]) -> Result<(), Error>, name: &str, c: usize) -> Result<(), Error> {
        for sub in ["act.alpha", "act.beta"] {
            e(&format!("{name}.{sub}"), &[c])?;
        }
        for sub in ["upsample.filter", "downsample.lowpass.filter"] {
            e(&format!("{name}.{sub}"), &[1, 1, 12])?;
        }
        Ok(())
    }
    conv(&mut expect, "dec_in_proj", d.latent_ch, d.mid_ch, 1, false)?;
    conv(&mut expect, "decoder.conv_pre", d.mid_ch, d.base_ch, 7, false)?;
    let mut c = d.base_ch;
    for (stage, &k) in UP_KERNELS.iter().enumerate() {
        conv(&mut expect, &format!("decoder.ups.{stage}.0"), c, c / 2, k, true)?;
        c /= 2;
        for (j, &k) in RES_KERNELS.iter().enumerate() {
            let p = format!("decoder.resblocks.{}", stage * 3 + j);
            for a in 0..6 {
                act(&mut expect, &format!("{p}.activations.{a}"), c)?;
            }
            for m in 0..3 {
                for sub in ["convs1", "convs2"] {
                    conv(&mut expect, &format!("{p}.{sub}.{m}"), c, c, k, false)?;
                }
            }
        }
    }
    act(&mut expect, "decoder.activation_post", c)?;
    expect("decoder.conv_post.weight", &[1, c, 7])?;
    expect("latents_mean", &[d.latent_ch])?;
    expect("latents_std", &[d.latent_ch])
}
#[cfg(test)]
fn visit_decoder(expect: impl FnMut(&str, &[usize]) -> Result<(), Error>) -> Result<(), Error> {
    visit_decoder_with(DecoderDims::H3, expect)
}
pub fn inspect_decoder(c: &crate::checkpoint::Checkpoint) -> Result<AudioContract, Error> {
    catalog(c.tensors())
}
fn catalog_with(
    d: DecoderDims,
    t: &std::collections::BTreeMap<String, crate::checkpoint::Info>,
) -> Result<AudioContract, Error> {
    let mut r = AudioContract { tensors: 0, bytes: 0 };
    visit_decoder_with(d, |name, shape| {
        let i = t.get(name).ok_or(Error::Missing)?;
        if i.shape != shape || !matches!(i.dtype.as_str(), "F32" | "F16" | "BF16") {
            return Err(bad());
        }
        r.tensors += 1;
        r.bytes = r.bytes.checked_add(i.bytes()).ok_or(Error::Budget)?;
        Ok(())
    })?;
    Ok(r)
}
fn catalog(t: &std::collections::BTreeMap<String, crate::checkpoint::Info>) -> Result<AudioContract, Error> {
    catalog_with(DecoderDims::H3, t)
}
/// Checkpoint-native transposed convolution [input,output,tap].
/// Time-major activations, stride 2/kernel4 or stride5/kernel9.
/// FP32 FMA reference, not cuBLAS arithmetic parity.
pub struct UpConv<'a> {
    pub input: usize,
    pub output: usize,
    pub stride: usize,
    pub taps: usize,
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}
fn up_validate(x: &[f32], y: &[f32], p: &UpConv<'_>) -> Result<usize, Error> {
    if p.input == 0
        || p.output == 0
        || x.is_empty()
        || !x.len().is_multiple_of(p.input)
        || !matches!((p.stride, p.taps), (2, 4) | (5, 9))
        || p.input.checked_mul(p.output).and_then(|v| v.checked_mul(p.taps)) != Some(p.weight.len())
        || p.bias.len() != p.output
        || x.len() > isize::MAX as usize / 8
        || [x, p.weight, p.bias].iter().any(|s| s.iter().any(|v| !v.is_finite()))
    {
        return Err(bad());
    }
    let n = x.len() / p.input;
    if n.checked_mul(p.stride).and_then(|v| v.checked_mul(p.output)) != Some(y.len()) {
        return Err(bad());
    }
    Ok(n)
}
/// Direct output gather, testing all taps for stride compatibility.
pub fn upconv_reference(x: &[f32], y: &mut [f32], p: &UpConv<'_>) -> Result<(), Error> {
    let n = up_validate(x, y, p)?;
    let pad = (p.taps - p.stride) / 2;
    for (q, dst) in y.chunks_exact_mut(p.output).enumerate() {
        dst.copy_from_slice(p.bias);
        for tap in 0..p.taps {
            let v = q as isize + pad as isize - tap as isize;
            if v < 0 || v % p.stride as isize != 0 {
                continue;
            }
            let row = v as usize / p.stride;
            if row >= n {
                continue;
            }
            for (i, &a) in x[row * p.input..(row + 1) * p.input].iter().enumerate() {
                let w = &p.weight[i * p.output * p.taps..(i + 1) * p.output * p.taps];
                for (d, k) in dst.iter_mut().zip(w.chunks_exact(p.taps)) {
                    *d = a.mul_add(k[tap], *d);
                }
            }
        }
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(())
}
/// Polyphase schedule: only visit contributing taps, retaining ascending tap
/// and input order. No zero-inserted tensor, transposed weight copy or scratch.
pub fn upconv_polyphase(x: &[f32], y: &mut [f32], p: &UpConv<'_>) -> Result<(), Error> {
    let n = up_validate(x, y, p)?;
    match (p.stride, p.taps) {
        (2, 4) => upconv_phase::<2, 4>(x, y, p, n),
        (5, 9) => upconv_phase::<5, 9>(x, y, p, n),
        _ => return Err(bad()),
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(())
}
fn upconv_phase<const S: usize, const K: usize>(x: &[f32], y: &mut [f32], p: &UpConv<'_>, n: usize) {
    let pad = (K - S) / 2;
    for (q, dst) in y.chunks_exact_mut(p.output).enumerate() {
        dst.copy_from_slice(p.bias);
        let pos = q + pad;
        for tap in (pos % S..K).step_by(S) {
            if tap > pos {
                continue;
            }
            let row = (pos - tap) / S;
            if row >= n {
                continue;
            }
            for (i, &a) in x[row * p.input..(row + 1) * p.input].iter().enumerate() {
                let w = &p.weight[i * p.output * K..(i + 1) * p.output * K];
                for (d, k) in dst.iter_mut().zip(w.as_chunks::<K>().0) {
                    *d = a.mul_add(k[tap], *d);
                }
            }
        }
    }
}
/// Same-length, zero-padded checkpoint-native convolution [out,in,tap].
/// Accumulates tap then input channel, using FP32 FMA; not cuBLAS parity.
pub struct Conv<'a> {
    pub input: usize,
    pub output: usize,
    pub taps: usize,
    pub dilation: usize,
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}
pub fn conv_same(x: &[f32], y: &mut [f32], p: &Conv<'_>) -> Result<(), Error> {
    if p.input == 0
        || p.output == 0
        || x.is_empty()
        || !x.len().is_multiple_of(p.input)
        || !matches!(p.taps, 1 | 3 | 7 | 11)
        || !matches!(p.dilation, 1 | 3 | 5)
        || p.input.checked_mul(p.output).and_then(|v| v.checked_mul(p.taps)) != Some(p.weight.len())
        || p.bias.len() != p.output
        || (x.len() / p.input).checked_mul(p.output) != Some(y.len())
        || x.len() > isize::MAX as usize / 8
        || [x, p.weight, p.bias].iter().any(|v| v.iter().any(|a| !a.is_finite()))
    {
        return Err(bad());
    }
    let n = x.len() / p.input;
    let pad = (p.taps - 1) * p.dilation / 2;
    for (q, dst) in y.chunks_exact_mut(p.output).enumerate() {
        for (o, v) in dst.iter_mut().enumerate() {
            let w = &p.weight[o * p.input * p.taps..(o + 1) * p.input * p.taps];
            let mut sum = p.bias[o];
            for tap in 0..p.taps {
                let pos = q + tap * p.dilation;
                if pos < pad || pos - pad >= n {
                    continue;
                }
                let row = pos - pad;
                for (&a, k) in x[row * p.input..(row + 1) * p.input].iter().zip(w.chunks_exact(p.taps)) {
                    sum = a.mul_add(k[tap], sum);
                }
            }
            *v = sum;
        }
    }
    if y.iter().any(|a| !a.is_finite()) {
        return Err(bad());
    }
    Ok(())
}
/// A BigVGAN AMP residual unit with two anti-aliased activations and convolutions.
pub struct Residual<'a> {
    pub first: AliasFilter<'a>,
    pub second: AliasFilter<'a>,
    pub wide: Conv<'a>,
    pub narrow: Conv<'a>,
}
/// Required caller-owned scratch payload in f32 values. The input/output
/// residual state and parameters are excluded. Full and ring schedules
/// preserve the same order of arithmetic.
pub fn residual_scratch(rows: usize, channels: usize, ring: bool) -> Result<usize, Error> {
    if rows == 0 || channels == 0 {
        return Err(bad());
    }
    let n = rows.checked_mul(channels).ok_or(Error::Budget)?;
    let a = if ring {
        rows.saturating_mul(2).min(12).checked_mul(channels).ok_or(Error::Budget)?
    } else {
        n.checked_mul(2).ok_or(Error::Budget)?
    };
    n.checked_mul(2).and_then(|v| v.checked_add(a)).ok_or(Error::Budget)
}
/// Three sequential residual units (dilations 1,3,5), using the same
/// two work buffers across units. On error discard the modified state.
pub fn amp_block(state: &mut [f32], units: &[Residual<'_>; 3], scratch: &mut [f32], ring: bool) -> Result<(), Error> {
    let c = units[0].wide.input;
    if c == 0 || state.is_empty() || !state.len().is_multiple_of(c) {
        return Err(bad());
    }
    let n = state.len();
    if scratch.len() != residual_scratch(n / c, c, ring)? {
        return Err(Error::Budget);
    }
    // Validate architecture before mutating the residual.
    for (unit, d) in units.iter().zip([1, 3, 5]) {
        if [
            unit.wide.input,
            unit.wide.output,
            unit.narrow.input,
            unit.narrow.output,
            unit.first.alpha.len(),
            unit.second.alpha.len(),
        ]
        .iter()
        .any(|&v| v != c)
            || unit.wide.dilation != d
            || unit.narrow.dilation != 1
            || unit.wide.taps != units[0].wide.taps
            || unit.narrow.taps != unit.wide.taps
            || !RES_KERNELS.contains(&unit.wide.taps)
        {
            return Err(bad());
        }
    }
    let (a, rest) = scratch.split_at_mut(n);
    let (b, work) = rest.split_at_mut(n);
    let activation = if ring { alias_ring } else { alias_materialized };
    for u in units {
        activation(state, a, &u.first, work)?;
        conv_same(a, b, &u.wide)?;
        activation(b, a, &u.second, work)?;
        conv_same(a, b, &u.narrow)?;
        for (s, &v) in state.iter_mut().zip(b.iter()) {
            *s += v;
        }
        if state.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
    }
    Ok(())
}

struct OwnedAct {
    up: [f32; 12],
    down: [f32; 12],
    alpha: Vec<f32>,
    inv_beta: Vec<f32>,
}
impl OwnedAct {
    fn load(c: &mut crate::checkpoint::Checkpoint, prefix: &str, ch: usize, budget: usize) -> Result<Self, Error> {
        let up_v = c.read_f32(&format!("{prefix}.upsample.filter"), budget)?;
        let down_v = c.read_f32(&format!("{prefix}.downsample.lowpass.filter"), budget)?;
        let mut alpha = c.read_f32(&format!("{prefix}.act.alpha"), budget)?;
        let mut inv_beta = c.read_f32(&format!("{prefix}.act.beta"), budget)?;
        if up_v.len() != 12
            || down_v.len() != 12
            || alpha.len() != ch
            || inv_beta.len() != ch
            || [&up_v, &down_v, &alpha, &inv_beta].iter().any(|s| s.iter().any(|v| !v.is_finite()))
        {
            return Err(bad());
        }
        for v in &mut alpha {
            *v = v.exp();
            if !v.is_finite() || *v <= 0.0 {
                return Err(bad());
            }
        }
        for v in &mut inv_beta {
            *v = 1.0 / (v.exp() + 1e-9);
            if !v.is_finite() || *v <= 0.0 {
                return Err(bad());
            }
        }
        let up: [f32; 12] = up_v.try_into().map_err(|_| bad())?;
        let down: [f32; 12] = down_v.try_into().map_err(|_| bad())?;
        Ok(Self { up, down, alpha, inv_beta })
    }
    fn borrow(&self) -> AliasFilter<'_> {
        AliasFilter { up: &self.up, down: &self.down, alpha: &self.alpha, inv_beta: &self.inv_beta }
    }
}

struct OwnedConv {
    weight: Vec<f32>,
    taps_major: Vec<f32>,
    bias: Vec<f32>,
    input: usize,
    output: usize,
    taps: usize,
}
struct ConvLoad {
    input: usize,
    output: usize,
    taps: usize,
    has_bias: bool,
    upconv: bool,
}
impl OwnedConv {
    fn load(c: &mut crate::checkpoint::Checkpoint, prefix: &str, cfg: ConvLoad, budget: usize) -> Result<Self, Error> {
        let ConvLoad { input, output, taps, has_bias, upconv } = cfg;
        let weight = c.read_f32(&format!("{prefix}.weight"), budget)?;
        let expected_w = input.checked_mul(output).and_then(|v| v.checked_mul(taps)).ok_or(Error::Budget)?;
        if weight.len() != expected_w || weight.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        let bias = if has_bias {
            let b = c.read_f32(&format!("{prefix}.bias"), budget)?;
            if b.len() != output || b.iter().any(|v| !v.is_finite()) {
                return Err(bad());
            }
            b
        } else {
            vec![0.0; output]
        };
        // Pre-transpose from [outer, inner, taps] -> [taps, outer, inner] for unit-stride AVX2 loops.
        let (outer, inner) = if upconv { (input, output) } else { (output, input) };
        let mut taps_major = Vec::new();
        taps_major.try_reserve_exact(expected_w).map_err(|_| Error::Budget)?;
        taps_major.resize(expected_w, 0.0);
        for tap in 0..taps {
            for o in 0..outer {
                for i in 0..inner {
                    taps_major[(tap * outer + o) * inner + i] = weight[(o * inner + i) * taps + tap];
                }
            }
        }
        Ok(Self { weight, taps_major, bias, input, output, taps })
    }
    fn run_conv_same(&self, x: &[f32], y: &mut [f32], dilation: usize) -> Result<(), Error> {
        let p = Conv {
            input: self.input,
            output: self.output,
            taps: self.taps,
            dilation,
            weight: &self.weight,
            bias: &self.bias,
        };
        if p.input == 0
            || p.output == 0
            || x.is_empty()
            || !x.len().is_multiple_of(p.input)
            || !matches!(p.taps, 1 | 3 | 7 | 11)
            || !matches!(p.dilation, 1 | 3 | 5)
            || (x.len() / p.input).checked_mul(p.output) != Some(y.len())
            || x.iter().any(|v| !v.is_finite())
        {
            return Err(bad());
        }
        let n = x.len() / p.input;
        let pad = (p.taps - 1) * p.dilation / 2;
        let (input, output, taps) = (p.input, p.output, p.taps);
        let bias = p.bias;
        let w_tm = &self.taps_major;
        let run_range = |q_start: usize, dst_rows: &mut [f32]| {
            for (dq, dst) in dst_rows.chunks_exact_mut(output).enumerate() {
                let q = q_start + dq;
                dst.copy_from_slice(bias);
                for tap in 0..taps {
                    let pos = q + tap * dilation;
                    if pos < pad || pos - pad >= n {
                        continue;
                    }
                    let x_row = &x[(pos - pad) * input..(pos - pad + 1) * input];
                    let w_tap = &w_tm[tap * output * input..(tap + 1) * output * input];
                    for (d, w_row) in dst.iter_mut().zip(w_tap.chunks_exact(input)) {
                        *d += crate::simd::dot_f32(x_row, w_row);
                    }
                }
            }
        };
        let threads = std::thread::available_parallelism().map(|v| v.get().min(8)).unwrap_or(1);
        if threads > 1 && n >= 32 {
            let chunk_rows = n.div_ceil(threads);
            std::thread::scope(|s| {
                for (c_idx, chunk) in y.chunks_mut(chunk_rows * output).enumerate() {
                    let q0 = c_idx * chunk_rows;
                    s.spawn(move || run_range(q0, chunk));
                }
            });
        } else {
            run_range(0, y);
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        Ok(())
    }
    fn run_upconv(&self, x: &[f32], y: &mut [f32], stride: usize) -> Result<(), Error> {
        let p = UpConv {
            input: self.input,
            output: self.output,
            stride,
            taps: self.taps,
            weight: &self.weight,
            bias: &self.bias,
        };
        let n = up_validate(x, y, &p)?;
        let (input, output, taps) = (p.input, p.output, p.taps);
        let pad = (taps - stride) / 2;
        let q_total = n * stride;
        let bias = p.bias;
        let w_tm = &self.taps_major;
        let run_range = |q_start: usize, dst_rows: &mut [f32]| {
            for (dq, dst) in dst_rows.chunks_exact_mut(output).enumerate() {
                let q = q_start + dq;
                dst.copy_from_slice(bias);
                let pos = q + pad;
                for tap in (pos % stride..taps).step_by(stride) {
                    if tap > pos {
                        continue;
                    }
                    let row = (pos - tap) / stride;
                    if row >= n {
                        continue;
                    }
                    let x_row = &x[row * input..(row + 1) * input];
                    let w_tap = &w_tm[tap * input * output..(tap + 1) * input * output];
                    for (&a, w_row) in x_row.iter().zip(w_tap.chunks_exact(output)) {
                        crate::simd::axpy_f32(dst, w_row, a);
                    }
                }
            }
        };
        let threads = std::thread::available_parallelism().map(|v| v.get().min(8)).unwrap_or(1);
        if threads > 1 && q_total >= 32 {
            let chunk_rows = q_total.div_ceil(threads);
            std::thread::scope(|s| {
                for (c_idx, chunk) in y.chunks_mut(chunk_rows * output).enumerate() {
                    let q0 = c_idx * chunk_rows;
                    s.spawn(move || run_range(q0, chunk));
                }
            });
        } else {
            run_range(0, y);
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        Ok(())
    }
}

fn unnorm_stream(
    latent: &[f32],
    lo: usize,
    chunk_steps: usize,
    stream: usize,
    mean: &[f32],
    std: &[f32],
    out: &mut [f32],
) -> Result<(), Error> {
    let ch = mean.len();
    let total_steps = latent.len() / (ch * STREAMS);
    for (t_rel, dst) in out[..chunk_steps * ch].chunks_exact_mut(ch).enumerate() {
        let t = lo + t_rel;
        for c in 0..ch {
            let v = latent[(c * STREAMS + stream) * total_steps + t] * std[c] + mean[c];
            if !v.is_finite() {
                return Err(bad());
            }
            dst[c] = v;
        }
    }
    Ok(())
}

fn alloc_f32(n: usize) -> Result<Vec<f32>, Error> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| Error::Budget)?;
    v.resize(n, 0.0);
    Ok(v)
}

fn decode_pcm_impl(
    d: DecoderDims,
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: DecodeSpec,
    paired: bool,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>, Error> {
    if cancel() {
        return Err(Error::Invalid("cancelled"));
    }
    if spec.steps == 0 || d.base_ch == 0 || !d.base_ch.is_multiple_of(128) {
        return Err(bad());
    }
    catalog_with(d, c.tensors())?;
    let expected_lat = d.latent_ch.checked_mul(STREAMS).and_then(|v| v.checked_mul(spec.steps)).ok_or(Error::Budget)?;
    if latent.len() != expected_lat || latent.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let pcm_len = spec.steps.checked_mul(STEP_SAMPLES).and_then(|v| v.checked_mul(STREAMS)).ok_or(Error::Budget)?;
    let max_chunk =
        if spec.steps <= d.core_steps + 2 * d.halo_steps { spec.steps } else { d.core_steps + 2 * d.halo_steps };
    let stage_elems = d.max_stage_elems_per_step().checked_mul(max_chunk).ok_or(Error::Budget)?;
    let mut max_amp = 0usize;
    let mut mult = 1usize;
    for (stage, &rate) in UP_RATES.iter().enumerate() {
        mult *= rate;
        let rows = max_chunk.checked_mul(mult).ok_or(Error::Budget)?;
        let ch = d.base_ch >> (stage + 1);
        max_amp = max_amp.max(residual_scratch(rows, ch, spec.ring)?);
    }
    let post_rows = max_chunk.checked_mul(STEP_SAMPLES).ok_or(Error::Budget)?;
    let post_scratch = if spec.ring { (post_rows * 2).min(12) * d.final_ch() } else { post_rows * 2 * d.final_ch() };
    let work_scratch = max_amp.max(post_scratch);
    let arena_floats = if paired {
        stage_elems.checked_mul(8).and_then(|v| v.checked_add(work_scratch)).ok_or(Error::Budget)?
    } else {
        stage_elems.checked_mul(4).and_then(|v| v.checked_add(work_scratch)).ok_or(Error::Budget)?
    };
    let fixed_bytes = pcm_len.checked_add(arena_floats).and_then(|v| v.checked_mul(4)).ok_or(Error::Budget)?;
    // Peak resident weights: `conv_pre` (56 MiB for H3) or stage-0 resblock-2 with k=11 (66 MiB for H3).
    let peak_conv_pre = d
        .mid_ch
        .checked_mul(d.base_ch)
        .and_then(|v| v.checked_mul(7))
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(d.base_ch * 4))
        .ok_or(Error::Budget)?;
    let stage0_ch = d.base_ch / 2;
    let peak_resblock = stage0_ch
        .checked_mul(stage0_ch)
        .and_then(|v| v.checked_mul(11 * 6 * 4))
        .and_then(|v| v.checked_add(stage0_ch * 18 * 4))
        .ok_or(Error::Budget)?;
    let peak_weight_bytes = peak_conv_pre.max(peak_resblock);
    if fixed_bytes.checked_add(peak_weight_bytes).ok_or(Error::Budget)? > spec.budget {
        return Err(Error::Budget);
    }
    let weight_budget = spec.budget - fixed_bytes;

    let mean = c.read_f32("latents_mean", weight_budget)?;
    let std = c.read_f32("latents_std", weight_budget)?;
    if mean.len() != d.latent_ch
        || std.len() != d.latent_ch
        || mean.iter().any(|v| !v.is_finite())
        || std.iter().any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(bad());
    }

    let mut pcm = alloc_f32(pcm_len)?;
    let mut cur = [alloc_f32(stage_elems)?, if paired { alloc_f32(stage_elems)? } else { Vec::new() }];
    let mut up = [alloc_f32(stage_elems)?, if paired { alloc_f32(stage_elems)? } else { Vec::new() }];
    let mut rb = [alloc_f32(stage_elems)?, if paired { alloc_f32(stage_elems)? } else { Vec::new() }];
    let mut acc = [alloc_f32(stage_elems)?, if paired { alloc_f32(stage_elems)? } else { Vec::new() }];
    let mut scratch = alloc_f32(work_scratch)?;

    let single_chunk = spec.steps <= d.core_steps + 2 * d.halo_steps;
    let step_stride = if single_chunk { spec.steps } else { d.core_steps };
    let stream_count = if paired { STREAMS } else { 1 };
    let pass_streams: &[usize] = if paired { &[0] } else { &[0, 1] };

    for s0 in (0..spec.steps).step_by(step_stride) {
        let s1 = (s0 + step_stride).min(spec.steps);
        let lo = if single_chunk { 0 } else { s0.saturating_sub(d.halo_steps) };
        let hi = if single_chunk { spec.steps } else { (s1 + d.halo_steps).min(spec.steps) };
        let chunk_steps = hi - lo;

        for &outer_stream in pass_streams {
            if cancel() {
                return Err(Error::Invalid("cancelled"));
            }
            let in_proj = OwnedConv::load(
                c,
                "dec_in_proj",
                ConvLoad { input: d.latent_ch, output: d.mid_ch, taps: 1, has_bias: true, upconv: false },
                weight_budget,
            )?;
            for slot in 0..stream_count {
                let s = if paired { slot } else { outer_stream };
                let z_len = chunk_steps * d.latent_ch;
                unnorm_stream(latent, lo, chunk_steps, s, &mean, &std, &mut rb[slot][..z_len])?;
                in_proj.run_conv_same(&rb[slot][..z_len], &mut cur[slot][..chunk_steps * d.mid_ch], 1)?;
            }
            drop(in_proj);

            let conv_pre = OwnedConv::load(
                c,
                "decoder.conv_pre",
                ConvLoad { input: d.mid_ch, output: d.base_ch, taps: 7, has_bias: true, upconv: false },
                weight_budget,
            )?;
            for slot in 0..stream_count {
                conv_pre.run_conv_same(
                    &cur[slot][..chunk_steps * d.mid_ch],
                    &mut up[slot][..chunk_steps * d.base_ch],
                    1,
                )?;
                cur[slot][..chunk_steps * d.base_ch].copy_from_slice(&up[slot][..chunk_steps * d.base_ch]);
            }
            drop(conv_pre);

            let mut cur_rows = chunk_steps;
            let mut cur_ch = d.base_ch;
            for (stage, (&rate, &up_k)) in UP_RATES.iter().zip(&UP_KERNELS).enumerate() {
                if cancel() {
                    return Err(Error::Invalid("cancelled"));
                }
                let next_ch = cur_ch / 2;
                let next_rows = cur_rows * rate;
                let len = next_rows * next_ch;

                let up_layer = OwnedConv::load(
                    c,
                    &format!("decoder.ups.{stage}.0"),
                    ConvLoad { input: cur_ch, output: next_ch, taps: up_k, has_bias: true, upconv: true },
                    weight_budget,
                )?;
                for slot in 0..stream_count {
                    up_layer.run_upconv(&cur[slot][..cur_rows * cur_ch], &mut up[slot][..len], rate)?;
                }
                drop(up_layer);

                let amp_needed = residual_scratch(next_rows, next_ch, spec.ring)?;
                for (j, &res_k) in RES_KERNELS.iter().enumerate() {
                    if cancel() {
                        return Err(Error::Invalid("cancelled"));
                    }
                    let rb_p = format!("decoder.resblocks.{}", stage * 3 + j);
                    let a0 = OwnedAct::load(c, &format!("{rb_p}.activations.0"), next_ch, weight_budget)?;
                    let a1 = OwnedAct::load(c, &format!("{rb_p}.activations.1"), next_ch, weight_budget)?;
                    let a2 = OwnedAct::load(c, &format!("{rb_p}.activations.2"), next_ch, weight_budget)?;
                    let a3 = OwnedAct::load(c, &format!("{rb_p}.activations.3"), next_ch, weight_budget)?;
                    let a4 = OwnedAct::load(c, &format!("{rb_p}.activations.4"), next_ch, weight_budget)?;
                    let a5 = OwnedAct::load(c, &format!("{rb_p}.activations.5"), next_ch, weight_budget)?;
                    let res_cfg =
                        ConvLoad { input: next_ch, output: next_ch, taps: res_k, has_bias: true, upconv: false };
                    let c10 = OwnedConv::load(c, &format!("{rb_p}.convs1.0"), ConvLoad { ..res_cfg }, weight_budget)?;
                    let c11 = OwnedConv::load(c, &format!("{rb_p}.convs1.1"), ConvLoad { ..res_cfg }, weight_budget)?;
                    let c12 = OwnedConv::load(c, &format!("{rb_p}.convs1.2"), ConvLoad { ..res_cfg }, weight_budget)?;
                    let c20 = OwnedConv::load(c, &format!("{rb_p}.convs2.0"), ConvLoad { ..res_cfg }, weight_budget)?;
                    let c21 = OwnedConv::load(c, &format!("{rb_p}.convs2.1"), ConvLoad { ..res_cfg }, weight_budget)?;
                    let c22 = OwnedConv::load(c, &format!("{rb_p}.convs2.2"), res_cfg, weight_budget)?;
                    let fast_units = [
                        (a0.borrow(), a1.borrow(), &c10, 1usize, &c20),
                        (a2.borrow(), a3.borrow(), &c11, 3usize, &c21),
                        (a4.borrow(), a5.borrow(), &c12, 5usize, &c22),
                    ];
                    let activation = if spec.ring { alias_ring } else { alias_materialized };
                    for slot in 0..stream_count {
                        rb[slot][..len].copy_from_slice(&up[slot][..len]);
                        let (a, rest) = scratch[..amp_needed].split_at_mut(len);
                        let (b, work) = rest.split_at_mut(len);
                        for &(ref f1, ref f2, wide, dil, narrow) in &fast_units {
                            activation(&rb[slot][..len], a, f1, work)?;
                            wide.run_conv_same(a, b, dil)?;
                            activation(b, a, f2, work)?;
                            narrow.run_conv_same(a, b, 1)?;
                            for (s, &v) in rb[slot][..len].iter_mut().zip(b.iter()) {
                                *s += v;
                            }
                            if rb[slot][..len].iter().any(|v| !v.is_finite()) {
                                return Err(bad());
                            }
                        }
                        if j == 0 {
                            acc[slot][..len].copy_from_slice(&rb[slot][..len]);
                        } else {
                            for (a, &v) in acc[slot][..len].iter_mut().zip(&rb[slot][..len]) {
                                *a += v;
                            }
                        }
                    }
                }
                for slot in 0..stream_count {
                    for (dst, &a) in cur[slot][..len].iter_mut().zip(&acc[slot][..len]) {
                        *dst = a * (1.0 / 3.0);
                    }
                }
                cur_rows = next_rows;
                cur_ch = next_ch;
            }

            let act_post = OwnedAct::load(c, "decoder.activation_post", cur_ch, weight_budget)?;
            let conv_post = OwnedConv::load(
                c,
                "decoder.conv_post",
                ConvLoad { input: cur_ch, output: 1, taps: 7, has_bias: false, upconv: false },
                weight_budget,
            )?;
            let post_len = cur_rows * cur_ch;
            let ring_needed = if spec.ring { (cur_rows * 2).min(12) * cur_ch } else { cur_rows * 2 * cur_ch };
            let trim = (s0 - lo) * STEP_SAMPLES;
            let keep = (s1 - s0) * STEP_SAMPLES;
            for slot in 0..stream_count {
                let s = if paired { slot } else { outer_stream };
                if spec.ring {
                    alias_ring(
                        &cur[slot][..post_len],
                        &mut up[slot][..post_len],
                        &act_post.borrow(),
                        &mut scratch[..ring_needed],
                    )?;
                } else {
                    alias_materialized(
                        &cur[slot][..post_len],
                        &mut up[slot][..post_len],
                        &act_post.borrow(),
                        &mut scratch[..ring_needed],
                    )?;
                }
                conv_post.run_conv_same(&up[slot][..post_len], &mut cur[slot][..cur_rows], 1)?;
                for i in 0..keep {
                    pcm[(s0 * STEP_SAMPLES + i) * STREAMS + s] = cur[slot][trim + i].clamp(-1.0, 1.0);
                }
            }
        }
    }
    Ok(pcm)
}

/// Stage 1 baseline decoder: decodes left channel completely per chunk then right channel,
/// streaming checkpoint weights twice per chunk across independent streams.
pub fn decode_pcm_stream_by_stream(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: DecodeSpec,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>, Error> {
    decode_pcm_impl(DecoderDims::H3, c, latent, spec, false, cancel)
}

/// Stage 2 stereo-paired decoder: streams each weight tensor once per chunk across both
/// left and right channels, halving checkpoint I/O while remaining bit-exact.
pub fn decode_pcm(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: DecodeSpec,
    cancel: &mut impl FnMut() -> bool,
) -> Result<Vec<f32>, Error> {
    decode_pcm_impl(DecoderDims::H3, c, latent, spec, true, cancel)
}

/// Writes interleaved [-1.0, 1.0] PCM frames as standard 16-bit little-endian RIFF WAVE.
pub fn write_wav_pcm16(
    pcm: &[f32],
    sample_rate: u32,
    channels: u16,
    out: &mut impl std::io::Write,
) -> Result<(), Error> {
    if sample_rate == 0
        || channels == 0
        || !pcm.len().is_multiple_of(channels as usize)
        || pcm.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let data_bytes = u32::try_from(pcm.len().checked_mul(2).ok_or(Error::Budget)?).map_err(|_| Error::Budget)?;
    let riff_size = data_bytes.checked_add(36).ok_or(Error::Budget)?;
    let byte_rate = sample_rate.checked_mul(u32::from(channels)).and_then(|v| v.checked_mul(2)).ok_or(Error::Budget)?;
    let block_align = channels.checked_mul(2).ok_or(Error::Budget)?;
    let mut header = [0u8; 44];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    out.write_all(&header).map_err(|_| Error::Invalid("WAV header write failed"))?;
    let mut buf = [0u8; 4096];
    for chunk in pcm.chunks(buf.len() / 2) {
        for (i, &s) in chunk.iter().enumerate() {
            let q = (s.clamp(-1.0, 1.0) * 32767.0).round_ties_even() as i16;
            buf[i * 2..i * 2 + 2].copy_from_slice(&q.to_le_bytes());
        }
        out.write_all(&buf[..chunk.len() * 2]).map_err(|_| Error::Invalid("WAV sample write failed"))?;
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordinary_convolution_matches_scatter_oracle() {
        for n in 1..=9 {
            for (i, o) in [(1, 1), (3, 5), (8, 4)] {
                for k in [1, 3, 7, 11] {
                    for d in [1, 3, 5] {
                        let x: Vec<_> = (0..n * i).map(|j| ((j * 13 % 71) as f32 - 35.) / 32.).collect();
                        let w: Vec<_> = (0..i * o * k).map(|j| ((j * 17 % 97) as f32 - 48.) / 128.).collect();
                        let b = vec![0.125; o];
                        let p = Conv { input: i, output: o, taps: k, dilation: d, weight: &w, bias: &b };
                        let mut expected = b.repeat(n);
                        for tap in 0..k {
                            for (r, row) in x.chunks_exact(i).enumerate() {
                                let q = r as isize + ((k - 1) * d / 2) as isize - (tap * d) as isize;
                                if q < 0 || q >= n as isize {
                                    continue;
                                }
                                for (ch, &v) in row.iter().enumerate() {
                                    for out in 0..o {
                                        let j = q as usize * o + out;
                                        expected[j] = v.mul_add(w[(out * i + ch) * k + tap], expected[j]);
                                    }
                                }
                            }
                        }
                        let mut got = vec![0.; n * o];
                        conv_same(&x, &mut got, &p).unwrap();
                        assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                }
            }
        }
    }
    #[test]
    fn amp_block_ring_matches_materialized() {
        let up = std::array::from_fn(|i| (i as f32 - 4.) / 32.);
        let down = std::array::from_fn(|i| (7. - i as f32) / 64.);
        for n in [1, 2, 7, 19, 64] {
            for c in [1, 3, 8] {
                for k in RES_KERNELS {
                    let x: Vec<_> = (0..n * c).map(|j| ((j * 13 % 71) as f32 - 35.) / 64.).collect();
                    let w: Vec<_> = (0..c * c * k).map(|j| ((j * 17 % 97) as f32 - 48.) / 4096.).collect();
                    let b = vec![0.015625; c];
                    let alpha = vec![0.75; c];
                    let beta = vec![1.25; c];
                    let filter = || AliasFilter { up: &up, down: &down, alpha: &alpha, inv_beta: &beta };
                    let conv = |d| Conv { input: c, output: c, taps: k, dilation: d, weight: &w, bias: &b };
                    let units = [1, 3, 5].map(|d| Residual {
                        first: filter(),
                        second: filter(),
                        wide: conv(d),
                        narrow: conv(1),
                    });
                    let mut a = x.clone();
                    let mut z = x;
                    amp_block(&mut a, &units, &mut vec![0.; residual_scratch(n, c, false).unwrap()], false).unwrap();
                    amp_block(&mut z, &units, &mut vec![0.; residual_scratch(n, c, true).unwrap()], true).unwrap();
                    assert!(a.iter().zip(&z).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(amp_block(&mut z, &units, &mut [], true).is_err());
                }
            }
        }
    }
    #[test]
    fn audio_catalog_and_stage_geometry() {
        use crate::checkpoint::Info;
        let mut t = std::collections::BTreeMap::new();
        visit_decoder(|n, s| {
            assert!(t
                .insert(
                    n.into(),
                    Info {
                        dtype: "F32".into(),
                        shape: s.to_vec(),
                        data_offsets: [0, (s.iter().product::<usize>() * 4) as u64]
                    }
                )
                .is_none());
            Ok(())
        })
        .unwrap();
        assert_eq!(catalog(&t).unwrap().tensors, 781);
        assert_eq!(UP_RATES.iter().product::<usize>(), STEP_SAMPLES);
        let k = "decoder.ups.6.0.weight";
        let old = t.remove(k).unwrap();
        assert!(catalog(&t).is_err());
        t.insert(k.into(), old);
        t.get_mut(k).unwrap().shape.swap(0, 1);
        assert!(catalog(&t).is_err());
    }
    #[test]
    fn transposed_convolution_exact_against_scatter() {
        for (stride, taps) in [(2, 4), (5, 9)] {
            for n in 1..=12 {
                for (input, output) in [(1, 1), (3, 5), (8, 4)] {
                    let x: Vec<_> = (0..n * input).map(|i| ((i * 37 % 127) as f32 - 63.) / 64.).collect();
                    let w: Vec<_> = (0..input * output * taps).map(|i| ((i * 19 % 97) as f32 - 48.) / 128.).collect();
                    let b = vec![0.125; output];
                    let p = UpConv { input, output, stride, taps, weight: &w, bias: &b };
                    let mut expect = b.repeat(n * stride);
                    let pad = (taps - stride) / 2;
                    // Scatter by tap, then source row and input channel.
                    for tap in 0..taps {
                        for (r, row) in x.chunks_exact(input).enumerate() {
                            let v = r * stride + tap;
                            if v < pad || v - pad >= n * stride {
                                continue;
                            }
                            let q = v - pad;
                            for (i, &a) in row.iter().enumerate() {
                                for o in 0..output {
                                    expect[q * output + o] =
                                        a.mul_add(w[(i * output + o) * taps + tap], expect[q * output + o]);
                                }
                            }
                        }
                    }
                    let mut base = vec![0.; expect.len()];
                    let mut got = base.clone();
                    upconv_reference(&x, &mut base, &p).unwrap();
                    upconv_polyphase(&x, &mut got, &p).unwrap();
                    assert!(base.iter().zip(&expect).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(got.iter().zip(&expect).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(upconv_polyphase(&x, &mut [], &p).is_err());
                }
            }
        }
    }
    #[test]
    fn ring_exact_and_independent_scalar_oracle() {
        let up = std::array::from_fn(|i| (i as f32 - 4.) / 32.);
        let down = std::array::from_fn(|i| (7. - i as f32) / 64.);
        for n in 1..=35 {
            for c in [1, 3, 8, 17] {
                let x: Vec<_> = (0..n * c).map(|i| ((i * 37 % 127) as f32 - 63.) / 64.).collect();
                let a: Vec<_> = (0..c).map(|i| 0.5 + i as f32 / 16.).collect();
                let b: Vec<_> = (0..c).map(|i| 1. + i as f32 / 32.).collect();
                let f = AliasFilter { up: &up, down: &down, alpha: &a, inv_beta: &b };
                let mut base = vec![0.; n * c];
                let mut ring = base.clone();
                let mut full = vec![0.; 2 * n * c];
                alias_materialized(&x, &mut base, &f, &mut full).unwrap();
                alias_ring(&x, &mut ring, &f, &mut vec![0.; (2 * n).min(12) * c]).unwrap();
                for q in 0..n {
                    for ch in 0..c {
                        let mut y = 0f32;
                        for (j, &d) in down.iter().enumerate() {
                            let u = (2 * q as isize + j as isize - 5).clamp(0, 2 * n as isize - 1);
                            let mut z = 0f32;
                            for (tap, &w) in up.iter().enumerate() {
                                let pos = u + 5 - tap as isize;
                                if pos % 2 == 0 {
                                    let row = (pos / 2).clamp(0, n as isize - 1) as usize;
                                    z = x[row * c + ch].mul_add(w, z);
                                }
                            }
                            z *= 2.;
                            let s = (z * a[ch]).sin();
                            let v = (s * s).mul_add(b[ch], z);
                            y = v.mul_add(d, y);
                        }
                        assert_eq!(y.to_bits(), base[q * c + ch].to_bits());
                        assert_eq!(y.to_bits(), ring[q * c + ch].to_bits());
                    }
                }
                assert!(alias_ring(&x, &mut ring, &f, &mut []).is_err());
            }
        }
    }
    #[test]
    fn full_decoder_paired_matches_stream_and_ring_and_rejects_errors() {
        let dims = DecoderDims { latent_ch: 4, mid_ch: 256, base_ch: 128, core_steps: 2, halo_steps: 1 };
        let mut header = serde_json::Map::new();
        let mut payload = Vec::<u8>::new();
        let mut push_tensor = |name: &str, shape: &[usize]| {
            let count: usize = shape.iter().product();
            let start = payload.len();
            for i in 0..count {
                let v = if name.ends_with("latents_std") {
                    1.0 + (i as f32) * 0.05
                } else if name.ends_with(".act.alpha") || name.ends_with(".act.beta") {
                    ((i % 7) as f32 - 3.0) * 0.1
                } else if name.ends_with(".filter") {
                    1.0 / 12.0
                } else if name.ends_with(".bias") {
                    ((i % 5) as f32 - 2.0) * 0.01
                } else {
                    (((i * 19 + name.len() * 7) % 61) as f32 - 30.0) / 1024.0
                };
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len();
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [start, end]}),
            );
        };
        visit_decoder_with(dims, |n, s| {
            push_tensor(n, s);
            Ok(())
        })
        .unwrap();
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rupokar_audio_vae_test_{}.safetensors", std::process::id()));
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(&path, &file_bytes).unwrap();

        let steps = 5usize; // Exercises core=2 + halo=1 multi-chunk boundary
        let latent: Vec<f32> =
            (0..dims.latent_ch * STREAMS * steps).map(|i| ((i * 29 % 89) as f32 - 44.0) / 64.0).collect();
        let mut ckpt = crate::checkpoint::Checkpoint::open(&path, 4 * 1024 * 1024).unwrap();

        ckpt.reset_io_stats();
        let pcm_stream = decode_pcm_impl(
            dims,
            &mut ckpt,
            &latent,
            DecodeSpec { steps, budget: 64 << 20, ring: true },
            false,
            &mut || false,
        )
        .unwrap();
        let (stream_bytes, _) = ckpt.io_stats();

        ckpt.reset_io_stats();
        let pcm_paired_ring = decode_pcm_impl(
            dims,
            &mut ckpt,
            &latent,
            DecodeSpec { steps, budget: 64 << 20, ring: true },
            true,
            &mut || false,
        )
        .unwrap();
        let (paired_bytes, _) = ckpt.io_stats();

        let pcm_paired_mat = decode_pcm_impl(
            dims,
            &mut ckpt,
            &latent,
            DecodeSpec { steps, budget: 64 << 20, ring: false },
            true,
            &mut || false,
        )
        .unwrap();

        assert_eq!(pcm_stream.len(), steps * STEP_SAMPLES * STREAMS);
        assert!(pcm_stream.iter().zip(&pcm_paired_ring).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(pcm_paired_ring.iter().zip(&pcm_paired_mat).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(pcm_paired_ring.iter().all(|v| (-1.0..=1.0).contains(v)));
        let fixed_lat_bytes = (dims.latent_ch * 2 * 4) as u64;
        assert_eq!(stream_bytes - fixed_lat_bytes, (paired_bytes - fixed_lat_bytes) * 2);

        let mut wav = Vec::new();
        write_wav_pcm16(&pcm_paired_ring, SAMPLE_RATE as u32, STREAMS as u16, &mut wav).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(wav.len(), 44 + pcm_paired_ring.len() * 2);

        assert!(matches!(
            decode_pcm_impl(
                dims,
                &mut ckpt,
                &latent,
                DecodeSpec { steps, budget: 1024, ring: true },
                true,
                &mut || false
            ),
            Err(Error::Budget)
        ));
        assert!(decode_pcm_impl(
            dims,
            &mut ckpt,
            &latent[1..],
            DecodeSpec { steps, budget: 64 << 20, ring: true },
            true,
            &mut || false
        )
        .is_err());
        let mut nan_lat = latent.clone();
        nan_lat[0] = f32::NAN;
        assert!(decode_pcm_impl(
            dims,
            &mut ckpt,
            &nan_lat,
            DecodeSpec { steps, budget: 64 << 20, ring: true },
            true,
            &mut || false
        )
        .is_err());
        let mut ticks = 0usize;
        assert!(decode_pcm_impl(
            dims,
            &mut ckpt,
            &latent,
            DecodeSpec { steps, budget: 64 << 20, ring: true },
            true,
            &mut || {
                ticks += 1;
                ticks > 2
            }
        )
        .is_err());

        let _ = std::fs::remove_file(&path);
    }
}
