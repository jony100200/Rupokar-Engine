//! H3 video decoder output layout and dense final projection, FP32 reference.
//! Projected [T,H,W,3,4,16,16] -> selected [F,3,H*16,W*16].
use crate::checkpoint::Error;
pub(crate) const PATCH: usize = 16;
pub(crate) const TIME: usize = 4;
pub(crate) const PROJ: usize = 3 * TIME * PATCH * PATCH;
pub(crate) const PROJ_PH3: usize = 3 * PATCH * PATCH;
pub const PH3_IMAGE_FRAME_POSITION: f32 = 2.0 * (0.5 / 7.0) - 1.0;
pub(crate) const HIDDEN: usize = 2048;
const LAYERS: usize = 36;
const GEOMETRY: crate::h3_block::Geometry =
    crate::h3_block::Geometry { hidden: HIDDEN, heads: 32, head_dim: 64, ffn: 8192, rope_pairs: 24 };

/// FP32 reference adapter for a single video VAE tile, including four
/// register tokens and one zero suffix token.
pub struct DecoderArena {
    arena: crate::h3_block::Arena,
    angles: Vec<f32>,
    rows: Vec<usize>,
    modulation: Vec<f32>,
    qkv_row: Vec<f32>,
}

/// Borrowed static weights for the FP32 reference input path.
pub struct EmbedWeights<'a> {
    pub mean: &'a [f32],
    pub std: &'a [f32],
    pub post: &'a [f32],
    pub post_bias: &'a [f32],
    pub embed: &'a [f32],
    pub embed_bias: &'a [f32],
    pub registers: &'a [f32],
}
/// Gather normalized channel-major [24,T,H,W] into a destination token row.
/// Apply pointwise post-quant and embedding in that order, using only two
/// fixed 24-value scratch rows. Match the existing dense FP64 dot convention.
pub fn embed_window(
    latent: &[f32],
    source: [usize; 3],
    window: std::ops::Range<usize>,
    weights: &EmbedWeights<'_>,
    out: &mut [f32],
) -> Result<(), Error> {
    let [t, h, w] = source;
    if source.contains(&0) || window.is_empty() || window.len() > 7 || h > 80 || w > 80 {
        return Err(bad());
    }
    let plane = h * w;
    let tokens = t.checked_mul(plane).ok_or(Error::Budget)?;
    let patches = window.len() * plane;
    let q = weights;
    if tokens.checked_mul(24) != Some(latent.len())
        || out.len() != (patches + 5) * HIDDEN
        || q.mean.len() != 24
        || q.std.len() != 24
        || q.post.len() != 24 * 24
        || q.post_bias.len() != 24
        || q.embed.len() != HIDDEN * 24
        || q.embed_bias.len() != HIDDEN
        || q.registers.len() != 4 * HIDDEN
        || [q.mean, q.std, q.post, q.post_bias, q.embed, q.embed_bias, q.registers]
            .iter()
            .any(|v| v.iter().any(|x| !x.is_finite()))
        || q.std.iter().any(|&x| x <= 0.)
    {
        return Err(bad());
    }
    let mut z = [0.; 24];
    let mut p = [0.; 24];
    // Terminal padding repeats the same latent plane. Embed it once, then
    // copy only the completed rows; positional RoPE still uses each time index.
    let unique = window.len().min(t.saturating_sub(window.start).max(1));
    let computed = unique * plane;
    for (i, row) in out[..computed * HIDDEN].as_chunks_mut::<HIDDEN>().0.iter_mut().enumerate() {
        let at = (window.start + i / plane).min(t - 1) * plane + i % plane;
        for (c, v) in z.iter_mut().enumerate() {
            *v = latent[c * tokens + at] * q.std[c] + q.mean[c];
        }
        for (r, (dst, weight)) in p.iter_mut().zip(q.post.as_chunks::<24>().0).enumerate() {
            *dst = dot24(&z, weight) + q.post_bias[r];
        }
        for ((dst, weight), &bias) in row.iter_mut().zip(q.embed.as_chunks::<24>().0).zip(q.embed_bias) {
            *dst = dot24(&p, weight) + bias;
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
    }
    let plane_values = plane * HIDDEN;
    for i in unique..window.len() {
        out.copy_within((i - 1) * plane_values..i * plane_values, i * plane_values);
    }
    out[patches * HIDDEN..(patches + 4) * HIDDEN].copy_from_slice(q.registers);
    out[(patches + 4) * HIDDEN..].fill(0.);
    Ok(())
}
fn dot24(x: &[f32; 24], w: &[f32; 24]) -> f32 {
    x.iter().zip(w).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
}
/// Affine LayerNorm of patch tokens only. Register/suffix rows are excluded.
pub fn normalize_patches(hidden: &mut [f32], weight: &[f32], bias: &[f32]) -> Result<(), Error> {
    if hidden.is_empty()
        || !hidden.len().is_multiple_of(HIDDEN)
        || weight.len() != HIDDEN
        || bias.len() != HIDDEN
        || [weight, bias].iter().any(|v| v.iter().any(|x| !x.is_finite()))
    {
        return Err(bad());
    }
    for row in hidden.as_chunks_mut::<HIDDEN>().0 {
        let m = row.iter().map(|&v| v as f64).sum::<f64>() / HIDDEN as f64;
        let inv = (row.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / HIDDEN as f64 + 1e-5).sqrt().recip();
        for ((v, &w), &b) in row.iter_mut().zip(weight).zip(bias) {
            *v = ((*v as f64 - m) * inv) as f32 * w + b;
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
    }
    Ok(())
}

/// End-to-end FP32-reference tile path for the W8 checkpoint. The fixed
/// workspace cap covers arena, hidden, static tensors, widening and W8 scratch;
/// caller latent/output and the checkpoint's optional cache are separate.
pub struct WindowSpec<'a> {
    pub source: [usize; 3],
    pub window: std::ops::Range<usize>,
    pub kept: &'a [usize],
    pub budget: usize,
}
pub fn decode_window(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: WindowSpec<'_>,
    out: &mut [f32],
    cancelled: impl FnMut() -> bool,
) -> Result<(), Error> {
    inspect_decoder(c)?;
    decode_admitted_window(c, latent, spec, out, cancelled)
}
fn decode_admitted_window(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: WindowSpec<'_>,
    out: &mut [f32],
    mut cancelled: impl FnMut() -> bool,
) -> Result<(), Error> {
    let WindowSpec { source, window, kept, budget } = spec;
    let [_, h, w] = source;
    let shape = [window.len(), h, w];
    if source.contains(&0)
        || shape.contains(&0)
        || shape[0] > 7
        || h > 16
        || w > 16
        || kept.is_empty()
        || kept.iter().any(|&f| f >= shape[0] * TIME)
        || kept.len().checked_mul(3 * h * w * PATCH * PATCH) != Some(out.len())
        || source[0].checked_mul(h * w * 24) != Some(latent.len())
    {
        return Err(bad());
    }
    let patches = shape[0] * h * w;
    let hidden_bytes = (patches + 5) * HIDDEN * 4;
    let arena_bytes = GEOMETRY.scratch_bytes(patches + 5).map_err(|_| Error::Budget)?
        + (patches + 5) * (24 * 4 + std::mem::size_of::<usize>())
        + 9 * HIDDEN * 4;
    // Reserve up to 32 MiB for widened final projection and read buffer;
    // the same space is available for W8 scratch during the transformer.
    let weight_budget = 32 * 1024 * 1024;
    if budget < arena_bytes + hidden_bytes + weight_budget + 1024 * 1024 {
        return Err(Error::Budget);
    }
    if cancelled() {
        return Err(Error::Invalid("video VAE cancelled"));
    }
    let mut hidden = vec![0.; hidden_bytes / 4];
    {
        let mean = c.read_f32("latents_mean", 192)?;
        let std = c.read_f32("latents_std", 192)?;
        let post = c.read_f32("post_quant_conv.weight", 24 * 24 * 8)?;
        let post_bias = c.read_f32("post_quant_conv.bias", 192)?;
        let embed = c.read_f32("decoder.x_embedder.weight", HIDDEN * 24 * 8)?;
        let embed_bias = c.read_f32("decoder.x_embedder.bias", HIDDEN * 8)?;
        let registers = c.read_f32("decoder.register_tokens", 4 * HIDDEN * 8)?;
        embed_window(
            latent,
            source,
            window,
            &EmbedWeights {
                mean: &mean,
                std: &std,
                post: &post,
                post_bias: &post_bias,
                embed: &embed,
                embed_bias: &embed_bias,
                registers: &registers,
            },
            &mut hidden,
        )?;
    }
    let mut arena = DecoderArena::new(shape, arena_bytes)?;
    arena.decode_admitted_blocks(c, &mut hidden, weight_budget, &mut cancelled)?;
    drop(arena);
    let norm = c.read_f32("decoder.norm_out.weight", HIDDEN * 8)?;
    let bias = c.read_f32("decoder.norm_out.bias", HIDDEN * 8)?;
    let hidden = &mut hidden[..patches * HIDDEN];
    normalize_patches(hidden, &norm, &bias)?;
    if cancelled() {
        return Err(Error::Invalid("video VAE cancelled"));
    }
    let weights = c.read_f32("decoder.proj_out.weight", weight_budget)?;
    let bias = c.read_f32("decoder.proj_out.bias", PROJ * 8)?;
    project_kept(hidden, &weights, &bias, shape, kept, out)
}
impl DecoderArena {
    pub fn new(shape: [usize; 3], budget: usize) -> Result<Self, Error> {
        Self::new_with_time(shape, None, budget)
    }
    fn new_with_time(shape: [usize; 3], fixed_time: Option<f32>, budget: usize) -> Result<Self, Error> {
        let [t, h, w] = shape;
        if shape.contains(&0) || t > 7 || h > 16 || w > 16 {
            return Err(bad());
        }
        let patches = t * h * w;
        let tokens = patches + 5;
        let arena_bytes = GEOMETRY.scratch_bytes(tokens).map_err(|_| Error::Budget)?;
        let other = tokens * 24 * 4 + tokens * std::mem::size_of::<usize>() + 6 * HIDDEN * 4 + 3 * HIDDEN * 4;
        if arena_bytes.checked_add(other).ok_or(Error::Budget)? > budget {
            return Err(Error::Budget);
        }
        let mut angles = vec![0.; tokens * 24];
        let freq: [f32; 8] = std::array::from_fn(|k| 100f32.powf(-(k as f32) / 8.));
        for (i, row) in angles[..patches * 24].as_chunks_mut::<24>().0.iter_mut().enumerate() {
            let coords = [
                fixed_time.unwrap_or_else(|| 2. * ((i / (h * w)) as f32 + 0.5) / t as f32 - 1.),
                2. * (((i / w) % h) as f32 + 0.5) / h as f32 - 1.,
                2. * ((i % w) as f32 + 0.5) / w as f32 - 1.,
            ];
            for (axis, &v) in coords.iter().enumerate() {
                for (k, &f) in freq.iter().enumerate() {
                    row[axis * 8 + k] = std::f32::consts::TAU * v * f;
                }
            }
        }
        Ok(Self {
            arena: crate::h3_block::Arena::new(GEOMETRY, tokens, arena_bytes).map_err(|_| Error::Budget)?,
            angles,
            rows: vec![0; tokens],
            modulation: vec![0.; 6 * HIDDEN],
            qkv_row: vec![0.; 3 * HIDDEN],
        })
    }
    pub fn bytes(&self) -> usize {
        self.arena.bytes()
            + 4 * (self.angles.len() + self.modulation.len() + self.qkv_row.len())
            + self.rows.len() * std::mem::size_of::<usize>()
    }
    /// Projector produces checkpoint head-interleaved QKV; adapt to the
    /// shared H3 attention core without a second sequence-sized tensor.
    pub fn block(
        &mut self,
        hidden: &mut [f32],
        norm1: &[f32],
        norm2: &[f32],
        scale1: &[f32],
        scale2: &[f32],
        mut project: impl FnMut(crate::h3_block::Projection, &[f32], usize, &mut [f32], usize) -> Result<(), Error>,
    ) -> Result<(), Error> {
        use crate::h3_block::{self, Conditioning, Projection};
        if hidden.len() != self.rows.len() * HIDDEN || [norm1, norm2, scale1, scale2].iter().any(|x| x.len() != HIDDEN)
        {
            return Err(bad());
        }
        self.modulation[2 * HIDDEN..3 * HIDDEN].copy_from_slice(scale1);
        self.modulation[5 * HIDDEN..6 * HIDDEN].copy_from_slice(scale2);
        let ones = [1.; 64];
        let cond = Conditioning {
            norm1,
            norm2,
            q_norm: &ones,
            k_norm: &ones,
            angles: &self.angles,
            modulation: &self.modulation,
            rows: &self.rows,
            epsilon: 1e-5,
        };
        let mut failure = None;
        let scratch = &mut self.qkv_row;
        let result = h3_block::forward(GEOMETRY, hidden, &cond, &mut self.arena, |kind, x, k, y, n| {
            if let Err(e) = project(kind, x, k, y, n) {
                failure = Some(e);
                return Err(crate::ops::Error::Shape);
            }
            if kind == Projection::Qkv {
                for row in y.as_chunks_mut::<{ 3 * HIDDEN }>().0 {
                    reorder_video_qkv(row, scratch);
                }
            }
            Ok(())
        });
        if let Some(e) = failure {
            return Err(e);
        }
        result.map_err(|_| bad())
    }
    /// Execute all 36 W8 blocks on already embedded token rows. The caller
    /// owns hidden and the W8 workspace budget is separate from this arena.
    pub fn decode_blocks(
        &mut self,
        c: &mut crate::checkpoint::Checkpoint,
        hidden: &mut [f32],
        weight_budget: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        inspect_decoder(c)?;
        self.decode_admitted_blocks(c, hidden, weight_budget, &mut cancelled)
    }
    fn decode_admitted_blocks(
        &mut self,
        c: &mut crate::checkpoint::Checkpoint,
        hidden: &mut [f32],
        weight_budget: usize,
        mut cancelled: impl FnMut() -> bool,
    ) -> Result<(), Error> {
        use crate::h3_block::Projection;
        let (block_prefix, layers) = decoder_layout(c.tensors())?;
        for l in 0..layers {
            if cancelled() {
                return Err(Error::Invalid("video VAE cancelled"));
            }
            let p = format!("{block_prefix}.{l}");
            let n1 = c.read_f32(&format!("{p}.norm1.weight"), HIDDEN * 8)?;
            let n2 = c.read_f32(&format!("{p}.norm2.weight"), HIDDEN * 8)?;
            let s1 = c.read_f32(&format!("{p}.scale1"), HIDDEN * 8)?;
            let s2 = c.read_f32(&format!("{p}.scale2"), HIDDEN * 8)?;
            self.block(hidden, &n1, &n2, &s1, &s2, |kind, x, _k, y, n| {
                if cancelled() {
                    return Err(Error::Invalid("video VAE cancelled"));
                }
                let sub = match kind {
                    Projection::Qkv => "attn.to_qkv",
                    Projection::AttentionOut => "attn.to_out",
                    Projection::FeedIn => "ff.w1",
                    Projection::FeedOut => "ff.w2",
                };
                let prefix = format!("{p}.{sub}");
                let bias = c.read_f32(&format!("{prefix}.bias"), n * 8)?;
                crate::w8::batch_into(c, &prefix, x, y, Some(&bias), weight_budget)
            })?;
        }
        if cancelled() {
            return Err(Error::Invalid("video VAE cancelled"));
        }
        Ok(())
    }
}
fn reorder_video_qkv(row: &mut [f32], scratch: &mut [f32]) {
    for (h, head) in row.as_chunks::<192>().0.iter().enumerate() {
        for (q, src) in head.as_chunks::<64>().0.iter().enumerate() {
            let start = q * HIDDEN + h * 64;
            scratch[start..start + 64].copy_from_slice(src);
        }
    }
    row.copy_from_slice(scratch);
}
const LINEARS: [(&str, usize, usize); 4] =
    [("attn.to_qkv", 6144, 2048), ("attn.to_out", 2048, 2048), ("ff.w1", 16384, 2048), ("ff.w2", 2048, 8192)];

/// Header-only admission for the known H3 INT8 ConvRot video decoder.
/// This proves tensor geometry, not weight values or decoder correctness.
#[derive(Debug, PartialEq, Eq)]
pub struct DecoderContract {
    pub layers: usize,
    pub projections: usize,
    pub tensor_count: usize,
    pub weight_bytes: u64,
}
#[cfg(test)]
fn catalog(tensors: &std::collections::BTreeMap<String, crate::checkpoint::Info>) -> Result<DecoderContract, Error> {
    catalog_with_proj(tensors, PROJ)
}
pub fn decoder_layout(
    tensors: &std::collections::BTreeMap<String, crate::checkpoint::Info>,
) -> Result<(&'static str, usize), Error> {
    if tensors.keys().any(|k| k.starts_with("decoder.blocks.")) {
        if tensors.keys().any(|k| k.starts_with("decoder.transformer_blocks."))
            || tensors.contains_key("decoder.mask_token")
        {
            return Err(bad());
        }
        Ok(("decoder.blocks", 24))
    } else {
        Ok(("decoder.transformer_blocks", LAYERS))
    }
}

/// One local attention window inside Sol-H3-VAE (`NonCausalViT3DDecoder`).
#[derive(Debug, Clone)]
pub struct SolWindow {
    pub q_idx: Vec<u32>,
    pub k_idx: Vec<u32>,
}

/// Shifted-window schedule for one layer parity (`0` = unshifted, `1` = half-window shifted).
#[derive(Debug, Clone)]
pub struct SolShift {
    /// Per native 5-latent block: `[block_rows * 48]` (`24` cos then `24` sin per row).
    pub cos_sin_by_block: Vec<Vec<f32>>,
    /// Windows whose attention executes once native block `b` enters the 2-block ring.
    pub windows_at: Vec<Vec<SolWindow>>,
    /// Native blocks whose post-attention + FFN finish once block `b`'s windows complete.
    pub blocks_at: Vec<Vec<usize>>,
}

/// Whole-clip shifted-window geometry for Sol-H3-VAE (`window=16, block=5, time_shift=2, ring=2`).
#[derive(Debug, Clone)]
pub struct SolGeometry {
    pub t: usize,
    pub h: usize,
    pub w: usize,
    pub nb: usize,
    pub slot_rows: usize,
    pub block_t: Vec<usize>,
    pub block_rows: Vec<usize>,
    pub gslot: Vec<[u32; 5]>,
    pub shifts: [SolShift; 2],
}

fn sol_spans(n: usize, shift: usize, size: usize) -> Vec<(usize, usize)> {
    let count = (n + shift).div_ceil(size);
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let lo = (i * size).saturating_sub(shift);
        let hi = ((i + 1) * size).saturating_sub(shift).min(n);
        if hi > lo {
            out.push((lo, hi));
        }
    }
    out
}

impl SolGeometry {
    pub const WINDOW: usize = 16;
    pub const BLOCK: usize = 5;
    pub const GLOBAL: usize = 5;
    pub const RING: usize = 2;
    pub const TIME_SHIFT: usize = 2;
    pub const FRAMES_TO_TRIM: usize = 3;

    pub fn build(t: usize, h: usize, w: usize) -> Result<Self, Error> {
        if t == 0 || h == 0 || w == 0 {
            return Err(bad());
        }
        let hw = h.checked_mul(w).ok_or(Error::Budget)?;
        let slot_rows = Self::BLOCK.checked_mul(hw).and_then(|v| v.checked_add(Self::GLOBAL)).ok_or(Error::Budget)?;
        let ring_rows = Self::RING.checked_mul(slot_rows).ok_or(Error::Budget)?;
        if ring_rows > u32::MAX as usize {
            return Err(Error::Budget);
        }
        let nb = t.div_ceil(Self::BLOCK);
        let mut block_t = Vec::with_capacity(nb);
        let mut block_rows = Vec::with_capacity(nb);
        let mut gslot = Vec::with_capacity(nb);
        for b in 0..nb {
            let t0 = b * Self::BLOCK;
            let t1 = ((b + 1) * Self::BLOCK).min(t);
            let bt = t1 - t0;
            let rows = bt * hw + Self::GLOBAL;
            let s0 = (b % Self::RING) * slot_rows;
            let g0 = s0 + bt * hw;
            block_t.push(bt);
            block_rows.push(rows);
            gslot.push(std::array::from_fn(|g| (g0 + g) as u32));
        }

        let freq: [f32; 8] = std::array::from_fn(|k| 100f32.powf(-(k as f32) / 8.0));
        let build_shift = |s: usize, st: usize| -> SolShift {
            let mut cos_sin_by_block = Vec::with_capacity(nb);
            for b in 0..nb {
                let bt = block_t[b];
                let rows = block_rows[b];
                let mut cs_buf = vec![0.0f32; rows * 48];
                let mut row_i = 0usize;
                for lt in 0..bt {
                    let ti = b * Self::BLOCK + lt;
                    let id_t = (((ti + st) % Self::BLOCK) as f32 + 0.5) / Self::BLOCK as f32 * 2.0 - 1.0;
                    for y in 0..h {
                        let id_y = (((y + s) % Self::WINDOW) as f32 + 0.5) / Self::WINDOW as f32 * 2.0 - 1.0;
                        for x in 0..w {
                            let id_x = (((x + s) % Self::WINDOW) as f32 + 0.5) / Self::WINDOW as f32 * 2.0 - 1.0;
                            let coords = [id_t, id_y, id_x];
                            let base = row_i * 48;
                            for (axis, &v) in coords.iter().enumerate() {
                                for (k, &f) in freq.iter().enumerate() {
                                    let (sn, cs) = (std::f32::consts::TAU * v * f).sin_cos();
                                    cs_buf[base + axis * 8 + k] = cs;
                                    cs_buf[base + 24 + axis * 8 + k] = sn;
                                }
                            }
                            row_i += 1;
                        }
                    }
                }
                for _ in 0..Self::GLOBAL {
                    let base = row_i * 48;
                    cs_buf[base..base + 24].fill(1.0);
                    row_i += 1;
                }
                cos_sin_by_block.push(cs_buf);
            }

            let mut windows_at = vec![Vec::new(); nb];
            let mut done_at = vec![0usize; nb];
            let y_spans = sol_spans(h, s, Self::WINDOW);
            let x_spans = sol_spans(w, s, Self::WINDOW);
            for (t_lo, t_hi) in sol_spans(t, st, Self::BLOCK) {
                let b0 = t_lo / Self::BLOCK;
                let b1 = (t_hi - 1) / Self::BLOCK;
                let blocks: Vec<usize> = if b0 == b1 { vec![b0] } else { vec![b0, b1] };
                let last_b = *blocks.last().unwrap();
                let mut gk = Vec::with_capacity(blocks.len() * Self::GLOBAL);
                for &bk in &blocks {
                    gk.extend_from_slice(&gslot[bk]);
                }
                for &(y_lo, y_hi) in &y_spans {
                    for &(x_lo, x_hi) in &x_spans {
                        let q_len = (t_hi - t_lo) * (y_hi - y_lo) * (x_hi - x_lo);
                        let mut q_idx = Vec::with_capacity(q_len);
                        for ti in t_lo..t_hi {
                            let bk = ti / Self::BLOCK;
                            let s0 = (bk % Self::RING) * slot_rows + (ti - bk * Self::BLOCK) * hw;
                            for y in y_lo..y_hi {
                                let row_off = s0 + y * w;
                                for x in x_lo..x_hi {
                                    q_idx.push((row_off + x) as u32);
                                }
                            }
                        }
                        let mut k_idx = Vec::with_capacity(q_idx.len() + gk.len());
                        k_idx.extend_from_slice(&q_idx);
                        k_idx.extend_from_slice(&gk);
                        windows_at[last_b].push(SolWindow { q_idx, k_idx });
                    }
                }
                for &bk in &blocks {
                    done_at[bk] = done_at[bk].max(last_b);
                }
            }
            let blocks_at = (0..nb).map(|b| (0..nb).filter(|&c| done_at[c] == b).collect()).collect();
            SolShift { cos_sin_by_block, windows_at, blocks_at }
        };

        let shifts = [build_shift(0, 0), build_shift(Self::WINDOW / 2, Self::TIME_SHIFT)];
        Ok(Self { t, h, w, nb, slot_rows, block_t, block_rows, gslot, shifts })
    }
}

/// TileShare grid analysis for 36-block tiled VAE decoding: measures how many
/// overlapping spatial border patches exist and maps unique `[y, x]` coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct TileSharePlan {
    pub unique_patches: usize,
    pub total_tile_patches: usize,
    pub reused_patches: usize,
    pub visit_ratio: f64,
}

impl TileSharePlan {
    pub fn analyze(lat_h: usize, lat_w: usize, tile_px: usize, overlap_px: usize) -> Result<Self, Error> {
        use crate::vae_plan::Axis;
        let ys = Axis::new(lat_h * PATCH, tile_px, overlap_px)?;
        let xs = Axis::new(lat_w * PATCH, tile_px, overlap_px)?;
        let th = ys.length / PATCH;
        let tw = xs.length / PATCH;
        let tiles = ys.starts.len() * xs.starts.len();
        let unique = lat_h * lat_w;
        let total = tiles * th * tw;
        Ok(Self {
            unique_patches: unique,
            total_tile_patches: total,
            reused_patches: total.saturating_sub(unique),
            visit_ratio: total as f64 / unique as f64,
        })
    }
}

/// Embed all unique `[count, lat_h, lat_w]` spatial voxels once (`1.00x` visits)
/// so overlapping `TileShare` tiles gather exact Layer-0 inputs with zero recompute.
pub fn embed_unique_window(
    latent: &[f32],
    source: [usize; 3],
    window: std::ops::Range<usize>,
    weights: &EmbedWeights<'_>,
) -> Result<Vec<f32>, Error> {
    let [t, h, w] = source;
    if source.contains(&0) || window.is_empty() || window.len() > 7 || h > 90 || w > 120 {
        return Err(bad());
    }
    let plane = h * w;
    let total_tokens = t.checked_mul(plane).ok_or(Error::Budget)?;
    let unique = window.len().min(t.saturating_sub(window.start).max(1));
    let mut out = Vec::new();
    out.try_reserve_exact(window.len() * plane * HIDDEN).map_err(|_| Error::Budget)?;
    out.resize(window.len() * plane * HIDDEN, 0.0f32);
    let q = weights;
    let mut z = [0.0f32; 24];
    let mut p = [0.0f32; 24];
    for ti in 0..unique {
        let src_t = (window.start + ti).min(t - 1);
        for pos in 0..plane {
            let at = src_t * plane + pos;
            for (c, v) in z.iter_mut().enumerate() {
                *v = latent[c * total_tokens + at] * q.std[c] + q.mean[c];
            }
            for (r, (dst, weight)) in p.iter_mut().zip(q.post.as_chunks::<24>().0).enumerate() {
                *dst = dot24(&z, weight) + q.post_bias[r];
            }
            let row = &mut out[(ti * plane + pos) * HIDDEN..(ti * plane + pos + 1) * HIDDEN];
            for ((dst, weight), &bias) in row.iter_mut().zip(q.embed.as_chunks::<24>().0).zip(q.embed_bias) {
                *dst = dot24(&p, weight) + bias;
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(bad());
            }
        }
    }
    let plane_vals = plane * HIDDEN;
    for i in unique..window.len() {
        out.copy_within((i - 1) * plane_vals..i * plane_vals, i * plane_vals);
    }
    Ok(out)
}

pub fn gather_tile_from_shared(
    shared: &[f32],
    window_len: usize,
    lat_h: usize,
    lat_w: usize,
    y0: usize,
    x0: usize,
    th: usize,
    tw: usize,
    registers: &[f32],
    out: &mut [f32],
) -> Result<(), Error> {
    let patches = window_len * th * tw;
    if shared.len() != window_len * lat_h * lat_w * HIDDEN
        || out.len() != (patches + 5) * HIDDEN
        || registers.len() != 4 * HIDDEN
        || y0 + th > lat_h
        || x0 + tw > lat_w
    {
        return Err(bad());
    }
    for ti in 0..window_len {
        for dy in 0..th {
            let src_off = ((ti * lat_h + y0 + dy) * lat_w + x0) * HIDDEN;
            let dst_off = ((ti * th + dy) * tw) * HIDDEN;
            out[dst_off..dst_off + tw * HIDDEN].copy_from_slice(&shared[src_off..src_off + tw * HIDDEN]);
        }
    }
    out[patches * HIDDEN..(patches + 4) * HIDDEN].copy_from_slice(registers);
    out[(patches + 4) * HIDDEN..].fill(0.0);
    Ok(())
}

fn catalog_with_proj(
    tensors: &std::collections::BTreeMap<String, crate::checkpoint::Info>,
    proj_rows: usize,
) -> Result<DecoderContract, Error> {
    let (block_prefix, layers) = decoder_layout(tensors)?;
    let mut count = 0;
    let mut bytes = 0u64;
    let mut expect = |name: &str, shape: &[usize], dtypes: &[&str]| -> Result<(), Error> {
        let i = tensors.get(name).ok_or(Error::Missing)?;
        if i.shape != shape || !dtypes.contains(&i.dtype.as_str()) {
            return Err(bad());
        }
        count += 1;
        bytes = bytes.checked_add(i.bytes()).ok_or(Error::Budget)?;
        Ok(())
    };
    let float = &["F32", "F16", "BF16"];
    for (name, shape) in [
        ("latents_mean", &[24][..]),
        ("latents_std", &[24][..]),
        ("post_quant_conv.weight", &[24, 24, 1, 1, 1][..]),
        ("post_quant_conv.bias", &[24][..]),
        ("decoder.x_embedder.weight", &[2048, 24][..]),
        ("decoder.x_embedder.bias", &[2048][..]),
        ("decoder.register_tokens", &[1, 4, 2048][..]),
        ("decoder.norm_out.weight", &[2048][..]),
        ("decoder.norm_out.bias", &[2048][..]),
        ("decoder.proj_out.weight", &[proj_rows, 2048][..]),
        ("decoder.proj_out.bias", &[proj_rows][..]),
    ] {
        expect(name, shape, float)?;
    }
    for l in 0..layers {
        let prefix = format!("{block_prefix}.{l}");
        for sub in ["norm1.weight", "norm2.weight", "scale1", "scale2"] {
            expect(&format!("{prefix}.{sub}"), &[HIDDEN], float)?;
        }
        for (sub, rows, cols) in LINEARS {
            let key = format!("{prefix}.{sub}");
            expect(&format!("{key}.weight"), &[rows, cols], &["I8"])?;
            expect(&format!("{key}.bias"), &[rows], float)?;
            let scale = format!("{key}.weight_scale");
            let si = tensors.get(&scale).ok_or(Error::Missing)?;
            if si.shape != [rows] && si.shape != [rows, 1] {
                return Err(bad());
            }
            expect(&scale, &si.shape, &["F32"])?;
            let meta = format!("{key}.comfy_quant");
            let mi = tensors.get(&meta).ok_or(Error::Missing)?;
            if mi.shape.len() != 1 || !(1..=4096).contains(&mi.shape[0]) {
                return Err(bad());
            }
            expect(&meta, &mi.shape, &["U8"])?;
        }
    }
    let extra_prefix = format!("{block_prefix}.");
    for key in tensors.keys().filter(|k| k.starts_with(&extra_prefix)) {
        let suffix = key.strip_prefix(&extra_prefix).ok_or_else(bad)?;
        let (index, _) = suffix.split_once('.').ok_or_else(bad)?;
        let n = index.parse::<usize>().map_err(|_| bad())?;
        if n >= layers || index != n.to_string() {
            return Err(bad());
        }
    }
    Ok(DecoderContract {
        layers,
        projections: layers * LINEARS.len(),
        tensor_count: count,
        weight_bytes: bytes,
    })
}
/// Validate the header plus every small ConvRot metadata payload. No dense
/// weight matrix is read, no GPU allocation, no unsupported format fallback.
pub fn inspect_decoder(c: &mut crate::checkpoint::Checkpoint) -> Result<DecoderContract, Error> {
    inspect_decoder_with_proj(c, PROJ)
}
pub fn inspect_ph3_decoder(c: &mut crate::checkpoint::Checkpoint) -> Result<DecoderContract, Error> {
    inspect_decoder_with_proj(c, PROJ_PH3)
}
fn inspect_decoder_with_proj(
    c: &mut crate::checkpoint::Checkpoint,
    proj_rows: usize,
) -> Result<DecoderContract, Error> {
    let (block_prefix, layers) = decoder_layout(c.tensors())?;
    let report = catalog_with_proj(c.tensors(), proj_rows)?;
    for l in 0..layers {
        for (sub, rows, cols) in LINEARS {
            let prefix = format!("{block_prefix}.{l}.{sub}");
            let info = crate::w8::inspect(c, &prefix)?;
            if (info.rows, info.cols) != (rows, cols) {
                return Err(bad());
            }
        }
    }
    Ok(report)
}

fn decode_ph3_tile_planar(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    h: usize,
    w: usize,
    budget: usize,
) -> Result<Vec<f32>, Error> {
    if h == 0 || w == 0 || h > 16 || w > 16 || h.checked_mul(w).and_then(|v| v.checked_mul(24)) != Some(latent.len()) {
        return Err(bad());
    }
    let patches = h * w;
    let hidden_bytes = (patches + 5) * HIDDEN * 4;
    let arena_bytes = GEOMETRY.scratch_bytes(patches + 5).map_err(|_| Error::Budget)?
        + (patches + 5) * (24 * 4 + std::mem::size_of::<usize>())
        + 9 * HIDDEN * 4;
    let weight_budget = 32 * 1024 * 1024;
    if budget < arena_bytes + hidden_bytes + weight_budget + 1024 * 1024 {
        return Err(Error::Budget);
    }
    let mut hidden = vec![0f32; hidden_bytes / 4];
    {
        let mean = c.read_f32("latents_mean", 192)?;
        let std = c.read_f32("latents_std", 192)?;
        let post = c.read_f32("post_quant_conv.weight", 24 * 24 * 8)?;
        let post_bias = c.read_f32("post_quant_conv.bias", 192)?;
        let embed = c.read_f32("decoder.x_embedder.weight", HIDDEN * 24 * 8)?;
        let embed_bias = c.read_f32("decoder.x_embedder.bias", HIDDEN * 8)?;
        let registers = c.read_f32("decoder.register_tokens", 4 * HIDDEN * 8)?;
        embed_window(
            latent,
            [1, h, w],
            0..1,
            &EmbedWeights {
                mean: &mean,
                std: &std,
                post: &post,
                post_bias: &post_bias,
                embed: &embed,
                embed_bias: &embed_bias,
                registers: &registers,
            },
            &mut hidden,
        )?;
    }
    let mut arena = DecoderArena::new_with_time([1, h, w], Some(PH3_IMAGE_FRAME_POSITION), arena_bytes)?;
    arena.decode_admitted_blocks(c, &mut hidden, weight_budget, &mut || false)?;
    drop(arena);
    let norm = c.read_f32("decoder.norm_out.weight", HIDDEN * 8)?;
    let bias = c.read_f32("decoder.norm_out.bias", HIDDEN * 8)?;
    let hidden = &mut hidden[..patches * HIDDEN];
    normalize_patches(hidden, &norm, &bias)?;
    let weights = c.read_f32("decoder.proj_out.weight", weight_budget)?;
    let p_bias = c.read_f32("decoder.proj_out.bias", PROJ_PH3 * 8)?;
    if weights.len() != PROJ_PH3 * HIDDEN || p_bias.len() != PROJ_PH3 {
        return Err(bad());
    }
    let mut proj = vec![0f32; patches * PROJ_PH3];
    for (row_x, row_out) in hidden.as_chunks::<HIDDEN>().0.iter().zip(proj.as_chunks_mut::<PROJ_PH3>().0) {
        for (j, (dst, w_row)) in row_out.iter_mut().zip(weights.as_chunks::<HIDDEN>().0).enumerate() {
            let v = row_x.iter().zip(w_row).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32 + p_bias[j];
            if !v.is_finite() {
                return Err(bad());
            }
            *dst = v;
        }
    }
    let mut planar = vec![0f32; patches * PROJ_PH3];
    crate::picture_vae::unpatchify(&proj, h, w, &mut planar)?;
    Ok(planar)
}

/// Full-image CPU reference for p-h3-image_vae_int8_convrot (36 W8 ConvRot blocks + fixed PH3 RoPE time).
pub fn decode_ph3_rgb(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    height: usize,
    width: usize,
    tile: usize,
    overlap: usize,
    budget: usize,
) -> Result<Vec<u8>, Error> {
    if !height.is_multiple_of(PATCH) || !width.is_multiple_of(PATCH) {
        return Err(bad());
    }
    let lh = height / PATCH;
    let lw = width / PATCH;
    if lh.checked_mul(lw).and_then(|v| v.checked_mul(24)) != Some(latent.len()) {
        return Err(bad());
    }
    inspect_ph3_decoder(c)?;
    let planar = crate::picture_tiles::stitch(
        &crate::picture_tiles::Spec { height, width, tile, overlap, budget },
        |y, x, ph, pw, tile_budget| {
            let th = ph / PATCH;
            let tw = pw / PATCH;
            let mut sub = Vec::with_capacity(24 * th * tw);
            for ch in 0..24 {
                for r in y / PATCH..y / PATCH + th {
                    let off = (ch * lh + r) * lw + x / PATCH;
                    sub.extend_from_slice(&latent[off..off + tw]);
                }
            }
            decode_ph3_tile_planar(c, &sub, th, tw, tile_budget)
        },
    )?;
    let mut rgb = vec![0u8; planar.len()];
    crate::picture_vae::finalize_rgb(&planar, &mut rgb)?;
    Ok(rgb)
}

pub(crate) fn bad() -> Error {
    Error::Invalid("video VAE output layout")
}

/// Final dense projection, skipping discarded temporal phases. The weight is
/// row-major [3072,2048], hidden is token-major [T,H,W,2048].
/// Each dot uses the same FP64 accumulation and FP32 cast-before-bias as
/// h3_denoiser::dense. Output [F,3,H*16,W*16] belongs to caller.
/// Duplicate selections are supported; discarded weights need not be finite.
pub fn project_kept(
    hidden: &[f32],
    weights: &[f32],
    bias: &[f32],
    shape: [usize; 3],
    kept: &[usize],
    out: &mut [f32],
) -> Result<(), Error> {
    let [t, h, w] = shape;
    let tokens = t.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or(Error::Budget)?;
    let plane = h.checked_mul(w).and_then(|v| v.checked_mul(PATCH * PATCH)).ok_or(Error::Budget)?;
    let fs = plane.checked_mul(3).ok_or(Error::Budget)?;
    let frames = t.checked_mul(TIME).ok_or(Error::Budget)?;
    if shape.contains(&0)
        || kept.is_empty()
        || tokens.checked_mul(HIDDEN) != Some(hidden.len())
        || weights.len() != PROJ * HIDDEN
        || bias.len() != PROJ
        || kept.len().checked_mul(fs) != Some(out.len())
        || kept.iter().any(|&f| f >= frames)
        || bias.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let wp = w * PATCH;
    let mut invalid = false;
    // Weight rows are reused across all spatial tokens of the selected phase.
    // No full projection or intermediate pixel tensor is materialized.
    for (c, rows) in weights.as_chunks::<{ TIME * PATCH * PATCH * HIDDEN }>().0.iter().enumerate() {
        for (phase, rows) in rows.as_chunks::<{ PATCH * PATCH * HIDDEN }>().0.iter().enumerate() {
            if !kept.iter().any(|f| f % TIME == phase) {
                continue;
            }
            for (j, weight) in rows.as_chunks::<HIDDEN>().0.iter().enumerate() {
                let b = bias[(c * TIME + phase) * PATCH * PATCH + j];
                for (&f, dst) in kept.iter().zip(out.chunks_exact_mut(fs)) {
                    if f % TIME != phase {
                        continue;
                    }
                    let base = f / TIME * h * w * HIDDEN;
                    for (i, x) in hidden[base..base + h * w * HIDDEN].as_chunks::<HIDDEN>().0.iter().enumerate() {
                        let v = x.iter().zip(weight).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32 + b;
                        let at = c * plane + (i / w * PATCH + j / PATCH) * wp + i % w * PATCH + j % PATCH;
                        dst[at] = v;
                        invalid |= !v.is_finite();
                    }
                }
            }
        }
    }
    if invalid {
        Err(bad())
    } else {
        Ok(())
    }
}

/// Write only requested frames directly to caller-owned storage.
/// Projection excludes bias. Discard output on error.
/// Selection may reorder frames but must be nonempty and in bounds.
pub fn unpatchify_kept(
    projected: &[f32],
    bias: &[f32],
    shape: [usize; 3],
    kept: &[usize],
    out: &mut [f32],
) -> Result<(), Error> {
    let [t, h, w] = shape;
    if shape.contains(&0) || bias.len() != PROJ || kept.is_empty() {
        return Err(bad());
    }
    let count =
        t.checked_mul(h).and_then(|x| x.checked_mul(w)).and_then(|x| x.checked_mul(PROJ)).ok_or(Error::Budget)?;
    let frames = t.checked_mul(TIME).ok_or(Error::Budget)?;
    let hp = h.checked_mul(PATCH).ok_or(Error::Budget)?;
    let wp = w.checked_mul(PATCH).ok_or(Error::Budget)?;
    let plane = hp.checked_mul(wp).ok_or(Error::Budget)?;
    let output = kept.len().checked_mul(3).and_then(|x| x.checked_mul(plane)).ok_or(Error::Budget)?;
    if projected.len() != count
        || out.len() != output
        || kept.iter().any(|&f| f >= frames)
        || bias.iter().any(|v| !v.is_finite())
    {
        return Err(bad());
    }
    let mut bad_value = false;
    for (frame, dst) in kept.iter().zip(out.chunks_exact_mut(3 * plane)) {
        let base = (frame / TIME) * h * w;
        let phase = frame % TIME;
        for (c, channel) in dst.chunks_exact_mut(plane).enumerate() {
            let col = (c * TIME + phase) * PATCH * PATCH;
            for (y, row) in channel.chunks_exact_mut(wp).enumerate() {
                let tok = base + y / PATCH * w;
                let col = col + y % PATCH * PATCH;
                let b = &bias[col..col + PATCH];
                for (x, dst) in row.as_chunks_mut::<PATCH>().0.iter_mut().enumerate() {
                    let start = (tok + x) * PROJ + col;
                    for ((v, &p), &b) in dst.iter_mut().zip(&projected[start..start + PATCH]).zip(b) {
                        *v = p + b;
                        bad_value |= !v.is_finite();
                    }
                }
            }
        }
    }
    if bad_value {
        Err(bad())
    } else {
        Ok(())
    }
}

/// Stream an already spatially stitched FP32 video decoder's windows.
/// The decoder callback fills exactly the requested retained planar frames.
/// The sink consumes one borrowed RGB8 frame at a time; earlier frames remain
/// delivered if a later decode or sink fails. No FP16 device parity implied.
/// Budget covers owned scratch payload, not callback work or allocator metadata.
pub fn stream_rgb(
    latent_frames: usize,
    height: usize,
    width: usize,
    budget: usize,
    mut decode: impl FnMut(std::ops::Range<usize>, &[usize], &mut [f32]) -> Result<(), Error>,
    mut sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    use crate::vae_plan::Temporal;
    let plan = Temporal::new(latent_frames)?;
    if height == 0 || width == 0 || !height.is_multiple_of(PATCH) || !width.is_multiple_of(PATCH) {
        return Err(bad());
    }
    let frame = height.checked_mul(width).and_then(|v| v.checked_mul(3)).ok_or(Error::Budget)?;
    let first = plan.kept(0).ok_or_else(bad)?;
    let capacity = first.as_slice().len().checked_mul(frame).ok_or(Error::Budget)?;
    let tail_capacity = first.tail.checked_mul(frame).ok_or(Error::Budget)?;
    let bytes = capacity
        .checked_add(tail_capacity)
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(frame))
        .ok_or(Error::Budget)?;
    if bytes > budget {
        return Err(Error::Budget);
    }
    fn buffer<T: Clone>(n: usize, value: T) -> Result<Vec<T>, Error> {
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        v.resize(n, value);
        Ok(v)
    }
    let mut window = buffer(capacity, 0f32)?;
    let mut previous = buffer(tail_capacity, 0f32)?;
    let mut rgb = buffer(frame, 0u8)?;
    let mut previous_len = 0;
    let mut emitted = 0;
    for i in 0..plan.chunks {
        let kept = plan.kept(i).ok_or_else(bad)?;
        let count = kept.as_slice().len() * frame;
        let values = window.get_mut(..count).ok_or_else(bad)?;
        // Prevent a partially written callback from reusing a prior window.
        values.fill(f32::NAN);
        decode(plan.chunk(i).ok_or_else(bad)?, kept.as_slice(), values)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        let overlap = previous_len.min(kept.main).min(5);
        for (j, (a, b)) in previous[..overlap * frame]
            .chunks_exact(frame)
            .zip(values[..overlap * frame].chunks_exact_mut(frame))
            .enumerate()
        {
            let wb = j as f32 / overlap as f32;
            let wa = 1. - wb;
            for (&x, y) in a.iter().zip(b) {
                *y = x * wa + *y * wb;
            }
        }
        for f in values[..kept.main * frame].chunks_exact(frame) {
            if emitted == plan.frames {
                break;
            }
            crate::picture_vae::finalize_rgb(f, &mut rgb)?;
            sink(&rgb)?;
            emitted += 1;
        }
        previous_len = kept.tail;
        previous.get_mut(..previous_len * frame).ok_or_else(bad)?.copy_from_slice(&values[kept.main * frame..]);
    }
    for f in previous[..previous_len * frame].chunks_exact(frame) {
        if emitted == plan.frames {
            break;
        }
        crate::picture_vae::finalize_rgb(f, &mut rgb)?;
        sink(&rgb)?;
        emitted += 1;
    }
    if emitted != plan.frames {
        return Err(bad());
    }
    Ok(emitted)
}

/// Full-video CPU reference: spatial tiling inside each temporal window.
/// Decoder workspace, streaming canvas/tail, reusable tile and top strip,
/// and window-local latent staging share one scratch payload budget.
/// Input latent, sink storage, checkpoint index/cache and allocator metadata
/// are excluded. This is not an FP16 device-parity claim.
pub struct VideoSpec {
    pub source: [usize; 3],
    pub tile: usize,
    pub overlap: usize,
    pub budget: usize,
}
pub fn decode_rgb(
    c: &mut crate::checkpoint::Checkpoint,
    latent: &[f32],
    spec: VideoSpec,
    sink: impl FnMut(&[u8]) -> Result<(), Error>,
    mut cancelled: impl FnMut() -> bool,
) -> Result<usize, Error> {
    let [t, h, w] = spec.source;
    if spec.tile > 256
        || t.checked_mul(h).and_then(|v| v.checked_mul(w)).and_then(|v| v.checked_mul(24)) != Some(latent.len())
    {
        return Err(bad());
    }
    if cancelled() {
        return Err(Error::Invalid("video VAE cancelled"));
    }
    inspect_decoder(c)?;
    stitch_video(
        &spec,
        |window, kept, y, x, th, tw, stage, tile, budget| {
            if cancelled() {
                return Err(Error::Invalid("video VAE cancelled"));
            }
            let start = window.start.min(t - 1);
            let count = window.len().min(t - start);
            let plane = h * w;
            let patch = th * tw;
            let staging = &mut stage[..24 * count * patch];
            for (ch, dst) in staging.chunks_exact_mut(count * patch).enumerate() {
                for (i, frame) in dst.chunks_exact_mut(patch).enumerate() {
                    for (row, out) in frame.chunks_exact_mut(tw).enumerate() {
                        let offset = (ch * t + start + i) * plane + (y + row) * w + x;
                        out.copy_from_slice(&latent[offset..offset + tw]);
                    }
                }
            }
            decode_admitted_window(
                c,
                staging,
                WindowSpec { source: [count, th, tw], window: 0..window.len(), kept, budget },
                tile,
                &mut cancelled,
            )
        },
        sink,
    )
}

pub(crate) fn stitch_video(
    spec: &VideoSpec,
    mut decode: impl FnMut(
        std::ops::Range<usize>,
        &[usize],
        usize,
        usize,
        usize,
        usize,
        &mut [f32],
        &mut [f32],
        usize,
    ) -> Result<(), Error>,
    sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    use crate::vae_plan::{Axis, Temporal};
    let [t, lh, lw] = spec.source;
    if spec.source.contains(&0) || spec.tile > 512 {
        return Err(bad());
    }
    let h = lh.checked_mul(PATCH).ok_or(Error::Budget)?;
    let w = lw.checked_mul(PATCH).ok_or(Error::Budget)?;
    let ys = Axis::new(h, spec.tile, spec.overlap)?;
    let xs = Axis::new(w, spec.tile, spec.overlap)?;
    let plan = Temporal::new(t)?;
    let keep = plan.kept(0).ok_or_else(bad)?;
    let frames = keep.as_slice().len();
    let th = ys.length;
    let tw = xs.length;
    let channels = frames.checked_mul(3).ok_or(Error::Budget)?;
    let frame = h.checked_mul(w).and_then(|v| v.checked_mul(3)).ok_or(Error::Budget)?;
    let stream_bytes = frame.checked_mul((frames + keep.tail) * 4 + 1).ok_or(Error::Budget)?;
    let tile_len = channels.checked_mul(th).and_then(|v| v.checked_mul(tw)).ok_or(Error::Budget)?;
    let top_len = channels
        .checked_mul(ys.overlaps.iter().copied().max().unwrap_or(0))
        .and_then(|v| v.checked_mul(w))
        .ok_or(Error::Budget)?;
    let stage_len = 24 * 7 * (th / PATCH) * (tw / PATCH);
    let scratch = tile_len
        .checked_add(top_len)
        .and_then(|v| v.checked_add(stage_len))
        .and_then(|v| v.checked_mul(4))
        .ok_or(Error::Budget)?;
    let budget = spec.budget.checked_sub(stream_bytes).and_then(|v| v.checked_sub(scratch)).ok_or(Error::Budget)?;
    if budget == 0 {
        return Err(Error::Budget);
    }
    fn alloc(n: usize) -> Result<Vec<f32>, Error> {
        let mut v = Vec::new();
        v.try_reserve_exact(n).map_err(|_| Error::Budget)?;
        v.resize(n, 0.);
        Ok(v)
    }
    let mut tile = alloc(tile_len)?;
    let mut top = alloc(top_len)?;
    let mut stage = alloc(stage_len)?;
    stream_rgb(
        t,
        h,
        w,
        stream_bytes,
        |window, kept, canvas| {
            let planes = kept.len() * 3;
            let tile = &mut tile[..planes * th * tw];
            for (i, &y) in ys.starts.iter().enumerate() {
                let oy = if i == 0 { 0 } else { ys.overlaps[i - 1] };
                for ch in 0..planes {
                    for dy in 0..oy {
                        let off = (ch * h + y + dy) * w;
                        top[(ch * oy + dy) * w..(ch * oy + dy + 1) * w].copy_from_slice(&canvas[off..off + w]);
                    }
                }
                for (j, &x) in xs.starts.iter().enumerate() {
                    let ox = if j == 0 { 0 } else { xs.overlaps[j - 1] };
                    tile.fill(f32::NAN);
                    decode(
                        window.clone(),
                        kept,
                        y / PATCH,
                        x / PATCH,
                        th / PATCH,
                        tw / PATCH,
                        &mut stage,
                        tile,
                        budget,
                    )?;
                    if tile.iter().any(|v| !v.is_finite()) {
                        return Err(bad());
                    }
                    for ch in 0..planes {
                        for dy in 0..oy {
                            let b = dy as f32 / oy as f32;
                            for dx in 0..tw {
                                let k = (ch * th + dy) * tw + dx;
                                tile[k] = top[(ch * oy + dy) * w + x + dx] * (1. - b) + tile[k] * b;
                            }
                        }
                        for dy in 0..th {
                            for dx in 0..ox {
                                let b = dx as f32 / ox as f32;
                                let k = (ch * th + dy) * tw + dx;
                                tile[k] = canvas[(ch * h + y + dy) * w + x + dx] * (1. - b) + tile[k] * b;
                            }
                        }
                        for dy in 0..th {
                            let dst = (ch * h + y + dy) * w + x;
                            let src = (ch * th + dy) * tw;
                            canvas[dst..dst + tw].copy_from_slice(&tile[src..src + tw]);
                        }
                    }
                }
            }
            Ok(())
        },
        sink,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn video_spatial_temporal_stitch_matches_per_frame_reference() {
        use crate::{
            picture_tiles,
            vae_plan::{Axis, Temporal},
        };
        for (source, tile, overlap) in
            [([1, 1, 1], 32, 16), ([12, 3, 3], 32, 16), ([7, 5, 4], 48, 16), ([2, 3, 1], 32, 16)]
        {
            let [t, lh, lw] = source;
            let h = lh * PATCH;
            let w = lw * PATCH;
            let spec = VideoSpec { source, tile, overlap, budget: 16 << 20 };
            let plan = Temporal::new(t).unwrap();
            let mut actual = Vec::new();
            let value = |start: usize, f: usize, y: usize, x: usize, c: usize, dy: usize, dx: usize| {
                ((start * 13 + f * 7 + y * 3 + x * 5 + c * 11 + dy * 17 + dx * 19) % 123) as f32 / 64. - 1.
            };
            let mut calls = 0;
            let frames = stitch_video(
                &spec,
                |range, kept, y, x, th, tw, stage, out, _| {
                    calls += 1;
                    assert!(stage.len() >= 24 * range.len() * th * tw);
                    let ph = th * PATCH;
                    let pw = tw * PATCH;
                    for (&f, dst) in kept.iter().zip(out.chunks_exact_mut(3 * ph * pw)) {
                        for (c, plane) in dst.chunks_exact_mut(ph * pw).enumerate() {
                            for (dy, row) in plane.chunks_exact_mut(pw).enumerate() {
                                for (dx, v) in row.iter_mut().enumerate() {
                                    *v = value(range.start, f, y, x, c, dy, dx);
                                }
                            }
                        }
                    }
                    Ok(())
                },
                |rgb| {
                    actual.extend_from_slice(rgb);
                    Ok(())
                },
            )
            .unwrap();
            let ys = Axis::new(h, tile, overlap).unwrap();
            let xs = Axis::new(w, tile, overlap).unwrap();
            assert_eq!(calls, plan.chunks * ys.starts.len() * xs.starts.len());
            let mut expected = Vec::new();
            stream_rgb(
                t,
                h,
                w,
                16 << 20,
                |range, kept, canvas| {
                    for (&f, dst) in kept.iter().zip(canvas.chunks_exact_mut(3 * h * w)) {
                        let one = picture_tiles::stitch(
                            &picture_tiles::Spec { height: h, width: w, tile, overlap, budget: 16 << 20 },
                            |y, x, th, tw, _| {
                                Ok((0..3 * th * tw)
                                    .map(|i| {
                                        value(
                                            range.start,
                                            f,
                                            y / PATCH,
                                            x / PATCH,
                                            i / (th * tw),
                                            (i / tw) % th,
                                            i % tw,
                                        )
                                    })
                                    .collect())
                            },
                        )?;
                        dst.copy_from_slice(&one);
                    }
                    Ok(())
                },
                |rgb| {
                    expected.extend_from_slice(rgb);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(frames, plan.frames);
            assert_eq!(actual, expected);
            assert!(matches!(
                stitch_video(
                    &VideoSpec { budget: 1, ..spec },
                    |_, _, _, _, _, _, _, _, _| panic!("budget rejected too late"),
                    |_| Ok(())
                ),
                Err(Error::Budget)
            ));
        }
    }
    #[test]
    fn embedding_matches_materialized_oracle() {
        let mean: Vec<_> = (0..24).map(|i| i as f32 / 128.).collect();
        let std: Vec<_> = (0..24).map(|i| 1. + i as f32 / 64.).collect();
        let post: Vec<_> = (0..576).map(|i| ((i * 13 % 71) as f32 - 35.) / 256.).collect();
        let pb = vec![0.125; 24];
        let ew: Vec<_> = (0..HIDDEN * 24).map(|i| ((i * 17 % 97) as f32 - 48.) / 256.).collect();
        let eb = vec![0.0625; HIDDEN];
        let reg = vec![0.25; 4 * HIDDEN];
        let weights = EmbedWeights {
            mean: &mean,
            std: &std,
            post: &post,
            post_bias: &pb,
            embed: &ew,
            embed_bias: &eb,
            registers: &reg,
        };
        for (shape, window) in [([1, 1, 1], 0..5), ([3, 2, 3], 1..6), ([4, 3, 2], 0..4), ([3, 2, 2], 4..7)] {
            let n: usize = shape.iter().product();
            let latent: Vec<_> = (0..24 * n).map(|i| ((i * 37 % 127) as f32 - 63.) / 64.).collect();
            let plane = shape[1] * shape[2];
            let patches = window.len() * plane;
            let mut z = Vec::new();
            for t in window.clone() {
                for s in 0..plane {
                    for c in 0..24 {
                        z.push(latent[c * n + t.min(shape[0] - 1) * plane + s] * std[c] + mean[c]);
                    }
                }
            }
            let dense = |input: &[f32], w: &[f32], b: &[f32]| -> Vec<f32> {
                input
                    .as_chunks::<24>()
                    .0
                    .iter()
                    .flat_map(|x| {
                        w.as_chunks::<24>().0.iter().zip(b).map(move |(r, &b)| {
                            x.iter().zip(r).map(|(&a, &v)| a as f64 * v as f64).sum::<f64>() as f32 + b
                        })
                    })
                    .collect()
            };
            let p = dense(&z, &post, &pb);
            let mut expected = dense(&p, &ew, &eb);
            expected.extend_from_slice(&reg);
            expected.resize((patches + 5) * HIDDEN, 0.);
            let mut got = vec![0.; expected.len()];
            embed_window(&latent, shape, window, &weights, &mut got).unwrap();
            assert!(got.iter().zip(&expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            let mut norm = got[..patches * HIDDEN].to_vec();
            normalize_patches(&mut norm, &[1.; HIDDEN], &[0.; HIDDEN]).unwrap();
            for row in norm.as_chunks::<HIDDEN>().0 {
                let mean = row.iter().map(|&x| x as f64).sum::<f64>() / HIDDEN as f64;
                assert!(mean.abs() < 1e-6);
            }
        }
    }
    #[test]
    fn video_block_reuses_arena_and_exact_residuals() {
        use crate::h3_block::Projection;
        let mut arena = DecoderArena::new([1, 1, 1], 1 << 20).unwrap();
        let mut hidden = vec![0.25; 6 * HIDDEN];
        let norm = [1.; HIDDEN];
        let scale1 = [0.5; HIDDEN];
        let scale2 = [0.25; HIDDEN];
        let bytes = arena.bytes();
        let mut calls = 0;
        for _ in 0..36 {
            arena
                .block(&mut hidden, &norm, &norm, &scale1, &scale2, |kind, x, k, y, n| {
                    calls += 1;
                    assert_eq!(x.len(), 6 * k);
                    assert_eq!(y.len(), 6 * n);
                    y.fill(match kind {
                        Projection::Qkv => 0.,
                        Projection::AttentionOut => 0.5,
                        Projection::FeedIn => 0.,
                        Projection::FeedOut => 1.,
                    });
                    Ok(())
                })
                .unwrap();
            assert_eq!(arena.bytes(), bytes);
        }
        assert_eq!(calls, 144);
        assert!(hidden.iter().all(|&x| x == 18.25));
        assert!(DecoderArena::new([1, 1, 1], bytes - 1).is_err());
    }
    #[test]
    fn video_qkv_layout_matches_index_oracle() {
        let mut row: Vec<_> = (0..3 * HIDDEN).map(|x| x as f32).collect();
        let expected: Vec<_> =
            (0..3 * HIDDEN).map(|i| ((i % HIDDEN / 64) * 192 + (i / HIDDEN) * 64 + i % 64) as f32).collect();
        let mut scratch = vec![0.; row.len()];
        reorder_video_qkv(&mut row, &mut scratch);
        assert_eq!(row, expected);
    }
    #[test]
    fn decoder_catalog_admission() {
        use crate::checkpoint::Info;
        use std::collections::BTreeMap;
        let mut t = BTreeMap::new();
        let mut insert = |key: String, shape: &[usize], dtype: &str| {
            let width = if dtype == "F32" { 4 } else { 1 };
            t.insert(
                key,
                Info {
                    dtype: dtype.into(),
                    shape: shape.to_vec(),
                    data_offsets: [0, (shape.iter().product::<usize>() * width) as u64],
                },
            );
        };
        for (key, shape) in [
            ("latents_mean", &[24][..]),
            ("latents_std", &[24][..]),
            ("post_quant_conv.weight", &[24, 24, 1, 1, 1][..]),
            ("post_quant_conv.bias", &[24][..]),
            ("decoder.x_embedder.weight", &[2048, 24][..]),
            ("decoder.x_embedder.bias", &[2048][..]),
            ("decoder.register_tokens", &[1, 4, 2048][..]),
            ("decoder.norm_out.weight", &[2048][..]),
            ("decoder.norm_out.bias", &[2048][..]),
            ("decoder.proj_out.weight", &[3072, 2048][..]),
            ("decoder.proj_out.bias", &[3072][..]),
        ] {
            insert(key.into(), shape, "F32");
        }
        for l in 0..36 {
            let p = format!("decoder.transformer_blocks.{l}");
            for sub in ["norm1.weight", "norm2.weight", "scale1", "scale2"] {
                insert(format!("{p}.{sub}"), &[2048], "F32");
            }
            for (sub, r, c) in LINEARS {
                let k = format!("{p}.{sub}");
                insert(format!("{k}.weight"), &[r, c], "I8");
                insert(format!("{k}.bias"), &[r], "F32");
                let scale_shape = [r, 1];
                insert(format!("{k}.weight_scale"), &scale_shape[..if l % 2 == 0 { 1 } else { 2 }], "F32");
                insert(format!("{k}.comfy_quant"), &[128], "U8");
            }
        }
        let r = catalog(&t).unwrap();
        assert_eq!((r.layers, r.projections, r.tensor_count), (36, 144, 731));
        let key = "decoder.transformer_blocks.35.ff.w2.weight";
        let old = t.remove(key).unwrap();
        assert!(catalog(&t).is_err());
        t.insert(key.into(), old.clone());
        t.get_mut(key).unwrap().shape[1] = 2048;
        assert!(catalog(&t).is_err());
        t.insert(key.into(), old.clone());
        t.get_mut(key).unwrap().dtype = "F16".into();
        assert!(catalog(&t).is_err());
        t.insert(key.into(), old.clone());
        t.insert("decoder.transformer_blocks.36.ff.w2.weight".into(), old);
        assert!(catalog(&t).is_err());

        let mut sol = std::collections::BTreeMap::new();
        let mut insert_sol = |name: String, shape: &[usize], dtype: &str| {
            let bytes = shape.iter().product::<usize>() * if dtype == "F32" { 4 } else { 1 };
            sol.insert(
                name,
                crate::checkpoint::Info { dtype: dtype.into(), shape: shape.to_vec(), data_offsets: [0, bytes as u64] },
            );
        };
        for (key, shape) in [
            ("latents_mean", &[24][..]),
            ("latents_std", &[24][..]),
            ("post_quant_conv.weight", &[24, 24, 1, 1, 1][..]),
            ("post_quant_conv.bias", &[24][..]),
            ("decoder.x_embedder.weight", &[2048, 24][..]),
            ("decoder.x_embedder.bias", &[2048][..]),
            ("decoder.register_tokens", &[1, 4, 2048][..]),
            ("decoder.norm_out.weight", &[2048][..]),
            ("decoder.norm_out.bias", &[2048][..]),
            ("decoder.proj_out.weight", &[3072, 2048][..]),
            ("decoder.proj_out.bias", &[3072][..]),
        ] {
            insert_sol(key.into(), shape, "F32");
        }
        for l in 0..24 {
            let p = format!("decoder.blocks.{l}");
            for sub in ["norm1.weight", "norm2.weight", "scale1", "scale2"] {
                insert_sol(format!("{p}.{sub}"), &[2048], "F32");
            }
            for (sub, r, c) in LINEARS {
                let k = format!("{p}.{sub}");
                insert_sol(format!("{k}.weight"), &[r, c], "I8");
                insert_sol(format!("{k}.bias"), &[r], "F32");
                insert_sol(format!("{k}.weight_scale"), &[r, 1], "F32");
                insert_sol(format!("{k}.comfy_quant"), &[72], "U8");
            }
        }
        let sr = catalog(&sol).unwrap();
        assert_eq!((sr.layers, sr.projections), (24, 96));
        let mut mixed = sol.clone();
        mixed.insert(
            "decoder.transformer_blocks.0.norm1.weight".into(),
            crate::checkpoint::Info { dtype: "F32".into(), shape: vec![2048], data_offsets: [0, 8192] },
        );
        assert!(catalog(&mixed).is_err());
        let mut with_mask = sol;
        with_mask.insert(
            "decoder.mask_token".into(),
            crate::checkpoint::Info { dtype: "F32".into(), shape: vec![1, 1, 2048], data_offsets: [0, 8192] },
        );
        assert!(catalog(&with_mask).is_err());
    }
    #[test]
    fn fused_projection_matches_dense_reference() {
        let weights: Vec<f32> = (0..PROJ * HIDDEN).map(|i| ((i * 19 % 131) as f32 - 65.) / 256.).collect();
        let bias: Vec<f32> = (0..PROJ).map(|i| ((i * 17 % 73) as f32 - 36.) / 128.).collect();
        for (shape, kept) in [([1, 1, 1], vec![3]), ([2, 1, 2], vec![7, 0, 3, 3]), ([2, 2, 1], vec![1, 2, 4, 6, 7])] {
            let tokens: usize = shape.iter().product();
            let hidden: Vec<f32> = (0..tokens * HIDDEN).map(|i| ((i * 37 % 127) as f32 - 63.) / 128.).collect();
            let mut dense = Vec::with_capacity(tokens * PROJ);
            for x in hidden.as_chunks::<HIDDEN>().0 {
                for row in weights.as_chunks::<HIDDEN>().0 {
                    dense.push(x.iter().zip(row).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32);
                }
            }
            let mut expected = vec![0.; kept.len() * 3 * shape[1] * shape[2] * PATCH * PATCH];
            unpatchify_kept(&dense, &bias, shape, &kept, &mut expected).unwrap();
            let mut got = vec![0.; expected.len()];
            project_kept(&hidden, &weights, &bias, shape, &kept, &mut got).unwrap();
            assert!(got.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(project_kept(&hidden, &weights, &bias, shape, &[usize::MAX], &mut got).is_err());
        }
    }
    #[test]
    fn stream_matches_materialized_oracle() {
        let frame = 3 * 16 * 16;
        fn value(chunk: usize, f: usize, j: usize) -> f32 {
            ((chunk * 37 + f * 13 + j * 19) % 127) as f32 / 16. - 4.
        }
        for n in 1..=128 {
            // Independent reference verifies temporal padding and output frame rules.
            let mut chunks = Vec::new();
            let mut trim = 0;
            if n == 1 {
                chunks.push((0..5, vec![3], 1));
            } else {
                let mut padded = n;
                while (padded + 3) % 5 != 0 || padded + 3 < 10 {
                    padded += 1;
                }
                trim = (n..padded).map(|j| if j % 5 == 0 { 1 } else { 4 }).sum();
                for start in (0..((padded + 3) / 5 - 1) * 5).step_by(5) {
                    let end = (start + 7).min(padded);
                    let keep: Vec<_> = (0..(end - start) * 4).filter(|f| f % 20 >= 3).collect();
                    let main = keep.iter().filter(|&&f| f < 20).count();
                    chunks.push((start..end, keep, main));
                }
            }
            let mut all = Vec::<f32>::new();
            let mut tail = Vec::<f32>::new();
            for (i, (_, keep, main)) in chunks.iter().enumerate() {
                let mut v: Vec<_> = keep.iter().flat_map(|&f| (0..frame).map(move |j| value(i, f, j))).collect();
                let ext = (tail.len() / frame).min(*main).min(5);
                for j in 0..ext * frame {
                    let wb = (j / frame) as f32 / ext as f32;
                    v[j] = tail[j] * (1. - wb) + v[j] * wb;
                }
                all.extend_from_slice(&v[..main * frame]);
                tail = v[main * frame..].to_vec();
            }
            all.extend_from_slice(&tail);
            all.truncate(all.len() - trim * frame);
            let mut expected = vec![0u8; all.len()];
            for (a, b) in all.chunks_exact(frame).zip(expected.chunks_exact_mut(frame)) {
                crate::picture_vae::finalize_rgb(a, b).unwrap();
            }
            let mut i = 0;
            let mut actual = Vec::new();
            let frames = stream_rgb(
                n,
                16,
                16,
                frame * 109,
                |range, keep, out| {
                    assert_eq!(range, chunks[i].0);
                    assert_eq!(keep, chunks[i].1);
                    for (&f, dst) in keep.iter().zip(out.chunks_exact_mut(frame)) {
                        for (j, x) in dst.iter_mut().enumerate() {
                            *x = value(i, f, j);
                        }
                    }
                    i += 1;
                    Ok(())
                },
                |rgb| {
                    actual.extend_from_slice(rgb);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(i, chunks.len());
            assert_eq!(frames * frame, expected.len());
            assert_eq!(actual, expected);
        }
    }
    #[test]
    fn stream_rejects_budget_and_partial_decode_and_propagates_sink_failure() {
        let mut called = 0;
        assert!(matches!(
            stream_rgb(
                12,
                16,
                16,
                0,
                |_, _, _| {
                    called += 1;
                    Ok(())
                },
                |_| Ok(())
            ),
            Err(Error::Budget)
        ));
        assert_eq!(called, 0);
        assert!(stream_rgb(12, 16, 16, 1 << 20, |_, _, _| Ok(()), |_| panic!("partial decode emitted")).is_err());
        let mut emitted = 0;
        let mut decoded = 0;
        assert!(stream_rgb(
            12,
            16,
            16,
            1 << 20,
            |_, _, v| {
                decoded += 1;
                v.fill(0.);
                Ok(())
            },
            |_| {
                emitted += 1;
                Err(Error::Invalid("sink failure"))
            }
        )
        .is_err());
        assert_eq!((emitted, decoded), (1, 1));
    }
    fn oracle(p: &[f32], b: &[f32], [_, h, w]: [usize; 3], kept: &[usize]) -> Vec<f32> {
        let mut out = Vec::new();
        for &f in kept {
            for c in 0..3 {
                for y in 0..h * 16 {
                    for x in 0..w * 16 {
                        let tok = ((f / 4) * h + y / 16) * w + x / 16;
                        let col = ((c * 4 + f % 4) * 16 + y % 16) * 16 + x % 16;
                        out.push(p[tok * 3072 + col] + b[col]);
                    }
                }
            }
        }
        out
    }
    #[test]
    fn selected_frames_match_scalar_oracle() {
        for t in 1..=7 {
            for h in 1..=3 {
                for w in 1..=4 {
                    let p: Vec<f32> = (0..t * h * w * PROJ).map(|i| ((i * 37 % 1009) as f32 - 504.) / 128.).collect();
                    let b: Vec<f32> = (0..PROJ).map(|i| ((i * 13 % 73) as f32 - 36.) / 64.).collect();
                    let f: Vec<_> = (0..t * 4).rev().filter(|f| f % 3 != 1).collect();
                    let expected = oracle(&p, &b, [t, h, w], &f);
                    let mut out = vec![0.; expected.len()];
                    unpatchify_kept(&p, &b, [t, h, w], &f, &mut out).unwrap();
                    assert!(out.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }
    }
    #[test]
    fn ph3_fixed_time_angle_matches_formula() {
        let a = DecoderArena::new_with_time([1, 2, 2], Some(PH3_IMAGE_FRAME_POSITION), 16 << 20).unwrap();
        let expected_axis0_k0 = std::f32::consts::TAU * PH3_IMAGE_FRAME_POSITION;
        assert!((a.angles[0] - expected_axis0_k0).abs() < 1e-6);
        assert_eq!(&a.angles[4 * 24..], &[0.0; 5 * 24]);
    }
    #[test]
    fn rejects_invalid_and_overflow() {
        let mut p = vec![0.; PROJ];
        let mut b = vec![0.; PROJ];
        let mut out = vec![0.; 768];
        assert!(unpatchify_kept(&p, &b, [1, 1, 1], &[4], &mut out).is_err());
        assert!(unpatchify_kept(&p, &b, [usize::MAX, 2, 1], &[0], &mut out).is_err());
        assert!(unpatchify_kept(&p, &b, [1, 1, 1], &[], &mut out).is_err());
        assert!(unpatchify_kept(&p, &b, [1, 1, 1], &[0], &mut out[..767]).is_err());
        p[0] = f32::MAX;
        b[0] = f32::MAX;
        assert!(unpatchify_kept(&p, &b, [1, 1, 1], &[0], &mut out).is_err());
        b[0] = 0.;
        p[0] = f32::NAN;
        assert!(unpatchify_kept(&p, &b, [1, 1, 1], &[0], &mut out).is_err());
        // A discarded frame is never read, including its invalid projection.
        unpatchify_kept(&p, &b, [1, 1, 1], &[1], &mut out).unwrap();
    }
    #[test]
    fn sol_geometry_partitions_tokens_and_flushes_blocks_once() {
        for (t, h, w, expected_frames) in [(5, 16, 16, 17), (7, 18, 32, 22), (12, 18, 32, 39), (37, 18, 32, 124)] {
            let g = SolGeometry::build(t, h, w).unwrap();
            let frames: usize = g.block_t.iter().map(|&bt| bt * 4 - SolGeometry::FRAMES_TO_TRIM).sum();
            assert_eq!(frames, expected_frames);
            for (parity, sh) in g.shifts.iter().enumerate() {
                let mut flushed = Vec::new();
                let mut total_q = 0usize;
                for b in 0..g.nb {
                    for win in &sh.windows_at[b] {
                        total_q += win.q_idx.len();
                        assert!(win.k_idx.len() == win.q_idx.len() + 5 || win.k_idx.len() == win.q_idx.len() + 10);
                    }
                    flushed.extend_from_slice(&sh.blocks_at[b]);
                }
                assert_eq!(total_q, t * h * w, "parity {parity} must cover every patch token once");
                flushed.sort();
                assert_eq!(flushed, (0..g.nb).collect::<Vec<_>>(), "parity {parity} must flush every block once");
            }
        }
    }
    #[test]
    fn tileshare_eliminates_duplicate_border_embeddings_bit_exact() {
        let plan = TileSharePlan::analyze(45, 80, 256, 64).unwrap();
        assert_eq!(plan.unique_patches, 3600);
        assert!(plan.visit_ratio > 1.98 && plan.visit_ratio < 2.0, "visit_ratio={}", plan.visit_ratio);
        let [t, h, w] = [7usize, 24usize, 32usize];
        let latent: Vec<f32> = (0..24 * t * h * w).map(|i| ((i * 17 % 97) as f32 - 48.0) * 0.03).collect();
        let mean = [0.1f32; 24];
        let std = [1.2f32; 24];
        let post: Vec<f32> = (0..24 * 24).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let post_bias = [0.02f32; 24];
        let embed: Vec<f32> = (0..HIDDEN * 24).map(|i| ((i % 31) as f32 - 15.0) * 0.01).collect();
        let embed_bias = [0.01f32; HIDDEN];
        let registers = [0.05f32; 4 * HIDDEN];
        let ew = EmbedWeights {
            mean: &mean,
            std: &std,
            post: &post,
            post_bias: &post_bias,
            embed: &embed,
            embed_bias: &embed_bias,
            registers: &registers,
        };
        let win = 3..7;
        let shared = embed_unique_window(&latent, [t, h, w], win.clone(), &ew).unwrap();
        let (th, tw, y0, x0) = (16usize, 16usize, 8usize, 12usize);
        let mut tile_stage = vec![0.0f32; 24 * (t - 3) * th * tw];
        let plane = h * w;
        let patch = th * tw;
        for (ch, dst) in tile_stage.chunks_exact_mut((t - 3) * patch).enumerate() {
            for (i, frame) in dst.chunks_exact_mut(patch).enumerate() {
                for (row, out) in frame.chunks_exact_mut(tw).enumerate() {
                    let off = (ch * t + 3 + i) * plane + (y0 + row) * w + x0;
                    out.copy_from_slice(&latent[off..off + tw]);
                }
            }
        }
        let mut ref_hid = vec![0.0f32; (win.len() * th * tw + 5) * HIDDEN];
        embed_window(&tile_stage, [t - 3, th, tw], 0..win.len(), &ew, &mut ref_hid).unwrap();
        let mut got_hid = vec![0.0f32; ref_hid.len()];
        gather_tile_from_shared(&shared, win.len(), h, w, y0, x0, th, tw, &registers, &mut got_hid).unwrap();
        assert!(ref_hid.iter().zip(&got_hid).all(|(a, b)| a.to_bits() == b.to_bits()));
    }
}
