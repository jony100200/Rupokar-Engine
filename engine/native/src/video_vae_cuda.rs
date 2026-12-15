//! Full-GPU CUDA execution for the 36-layer INT8 ConvRot Video & PH3 Image VAE decoder.
//! Matches `video_vae` LayerNorm, 3D normalized RoPE, online-softmax attention,
//! SwiGLU, gated residuals, and W8A8 ConvRot GEMM without per-block host syncs.

use crate::{
    checkpoint::{Checkpoint, Error},
    cuda::{Buffer, Cuda, RawTensorKeyRange},
    picture_tiles, picture_vae, video_vae,
};

const HIDDEN: usize = video_vae::HIDDEN;
const HEADS: usize = 32;
const HEAD_DIM: usize = 64;
const FFN: usize = 8192;
const ROPE_PAIRS: usize = 24;
const PATCH: usize = video_vae::PATCH;
const PROJ_PH3: usize = video_vae::PROJ_PH3;
const PROJ: usize = video_vae::PROJ;

struct VaeGpuArena {
    hidden: Buffer,
    norm: Buffer,
    proj: Buffer,
    qkv: Buffer,
    mid: Buffer,
    rot_tmp: Buffer,
    act: Buffer,
    act_scale: Buffer,
    ones: Buffer,
    rows: Buffer,
    cos_sin: Buffer,
    w_fallback: Buffer,
    s_fallback: Buffer,
    b_fallback: Buffer,
}

impl VaeGpuArena {
    fn new() -> Self {
        Self {
            hidden: Buffer::new(),
            norm: Buffer::new(),
            proj: Buffer::new(),
            qkv: Buffer::new(),
            mid: Buffer::new(),
            rot_tmp: Buffer::new(),
            act: Buffer::new(),
            act_scale: Buffer::new(),
            ones: Buffer::new(),
            rows: Buffer::new(),
            cos_sin: Buffer::new(),
            w_fallback: Buffer::new(),
            s_fallback: Buffer::new(),
            b_fallback: Buffer::new(),
        }
    }
    fn ensure_tokens(&mut self, cuda: &mut Cuda, tokens: usize) -> Result<(), Error> {
        let prev_rows_cap = self.rows.cap;
        let ones_empty = self.ones.cap == 0;
        self.hidden.ensure(tokens.checked_mul(HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.norm.ensure(tokens.checked_mul(HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.proj.ensure(tokens.checked_mul(2 * FFN * 4).ok_or(Error::Budget)?)?;
        self.qkv.ensure(tokens.checked_mul(3 * HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.mid.ensure(tokens.checked_mul(FFN * 4).ok_or(Error::Budget)?)?;
        self.rot_tmp.ensure(tokens.checked_mul(FFN * 4).ok_or(Error::Budget)?)?;
        self.act.ensure(tokens.checked_mul(FFN).ok_or(Error::Budget)?)?;
        self.act_scale.ensure(tokens.checked_mul(4).ok_or(Error::Budget)?)?;
        self.ones.ensure(HEAD_DIM * 4)?;
        let rows_need = tokens.checked_mul(4).ok_or(Error::Budget)?;
        self.rows.ensure(rows_need)?;
        self.cos_sin.ensure(tokens.checked_mul(ROPE_PAIRS * 2 * 4).ok_or(Error::Budget)?)?;

        if ones_empty {
            self.ones.put_sync(&[1.0f32; HEAD_DIM])?;
        }
        if self.rows.cap > prev_rows_cap {
            self.rows.put_sync(&vec![0u32; self.rows.cap / 4])?;
        }

        let total = self.hidden.cap
            + self.norm.cap
            + self.proj.cap
            + self.qkv.cap
            + self.mid.cap
            + self.rot_tmp.cap
            + self.act.cap
            + self.act_scale.cap
            + self.ones.cap
            + self.rows.cap
            + self.cos_sin.cap;
        cuda.set_arena_bytes(total);
        Ok(())
    }
}

fn build_cos_sin(shape: [usize; 3], fixed_time: Option<f32>) -> Vec<f32> {
    let [t, h, w] = shape;
    let patches = t * h * w;
    let tokens = patches + 5;
    let mut cos_sin = vec![0.0f32; tokens * ROPE_PAIRS * 2];
    let freq: [f32; 8] = std::array::from_fn(|k| 100f32.powf(-(k as f32) / 8.));
    for i in 0..patches {
        let coords = [
            fixed_time.unwrap_or_else(|| 2. * ((i / (h * w)) as f32 + 0.5) / t as f32 - 1.),
            2. * (((i / w) % h) as f32 + 0.5) / h as f32 - 1.,
            2. * ((i % w) as f32 + 0.5) / w as f32 - 1.,
        ];
        let base = i * ROPE_PAIRS * 2;
        for (axis, &v) in coords.iter().enumerate() {
            for (k, &f) in freq.iter().enumerate() {
                let (sn, cs) = (std::f32::consts::TAU * v * f).sin_cos();
                cos_sin[base + axis * 8 + k] = cs;
                cos_sin[base + ROPE_PAIRS + axis * 8 + k] = sn;
            }
        }
    }
    for reg in patches..tokens {
        let base = reg * ROPE_PAIRS * 2;
        cos_sin[base..base + ROPE_PAIRS].fill(1.0);
    }
    cos_sin
}

#[allow(clippy::too_many_arguments)]
fn run_w8_linear(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut VaeGpuArena,
    prefix: &str,
    x_ptr: u64,
    cols: usize,
    y_ptr: u64,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    cuda.launch_convrot_quant(
        x_ptr,
        arena.rot_tmp.ptr,
        arena.act.ptr,
        arena.act_scale.ptr,
        cols as u32,
        tokens as u32,
    )?;
    let wname = format!("{prefix}.weight");
    let sname = format!("{prefix}.weight_scale");
    let bname = format!("{prefix}.bias");
    let d_ws = cuda.ensure_checkpoint_f32(c, &sname, rows, &mut arena.s_fallback)?;
    let d_bias = cuda.ensure_checkpoint_f32(c, &bname, rows, &mut arena.b_fallback)?;
    let total_bytes = rows.checked_mul(cols).ok_or(Error::Budget)?;
    if total_bytes <= cuda.budget {
        let d_w = cuda.ensure_checkpoint_bytes(c, &wname, &mut arena.w_fallback)?;
        cuda.launch_w8_gemm(
            d_w,
            d_ws,
            arena.act.ptr,
            arena.act_scale.ptr,
            d_bias,
            y_ptr,
            rows as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            0,
        )?;
        return Ok(());
    }
    let tile_rows = (cuda.budget / cols).min(rows).max(1);
    let w_off = c.tensor_file_offset(&wname)?;
    for base in (0..rows).step_by(tile_rows) {
        let n = (rows - base).min(tile_rows);
        let tensor_off = (base * cols) as u64;
        let d_w = cuda.ensure_raw_range(
            c,
            &wname,
            RawTensorKeyRange { file_offset: w_off + tensor_off, tensor_offset: tensor_off, len: n * cols },
            &mut arena.w_fallback,
        )?;
        cuda.launch_w8_gemm(
            d_w,
            d_ws,
            arena.act.ptr,
            arena.act_scale.ptr,
            d_bias,
            y_ptr,
            n as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            base as u32,
        )?;
    }
    Ok(())
}

fn dense_dtype_code(dtype: &str) -> Result<(u32, usize), Error> {
    match dtype {
        "F32" => Ok((0, 4)),
        "BF16" => Ok((1, 2)),
        "F16" => Ok((2, 2)),
        _ => Err(Error::Unsupported),
    }
}

/// Runs all 36 W8 blocks + GPU LayerNorm + GPU FP32 `decoder.proj_out` and returns `[patches, proj_rows]`.
fn run_36_blocks_and_head_cuda(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut VaeGpuArena,
    hidden: &[f32],
    shape: [usize; 3],
    fixed_time: Option<f32>,
    proj_rows: usize,
) -> Result<Vec<f32>, Error> {
    let [t, h, w] = shape;
    if shape.contains(&0) || t > 7 || h > 80 || w > 80 {
        return Err(video_vae::bad());
    }
    let patches = t * h * w;
    let tokens = patches + 5;
    if hidden.len() != tokens * HIDDEN || hidden.iter().any(|v| !v.is_finite()) {
        return Err(video_vae::bad());
    }
    let cos_sin = build_cos_sin(shape, fixed_time);

    let mut guard = cuda.bind()?;
    arena.ensure_tokens(cuda, tokens)?;
    let res = (|| {
        arena.hidden.put_sync(hidden)?;
        arena.cos_sin.put_sync(&cos_sin)?;
        let (p_hid, p_norm, p_proj, p_qkv, p_mid, p_ones, p_rows, p_cs) = (
            arena.hidden.ptr,
            arena.norm.ptr,
            arena.proj.ptr,
            arena.qkv.ptr,
            arena.mid.ptr,
            arena.ones.ptr,
            arena.rows.ptr,
            arena.cos_sin.ptr,
        );
        let scale = (HEAD_DIM as f64).sqrt().recip();
        let (block_prefix, vae_layers) = crate::video_vae::decoder_layout(c.tensors())?;
        if block_prefix == "decoder.blocks" {
            return Err(Error::Invalid(
                "Sol-H3-VAE Swin-3D CUDA PTX is pending live NVIDIA qualification; use Stock36 VAE on CUDA or OpenCL for Sol24",
            ));
        }
        for l in 0..vae_layers {
            let p = format!("{block_prefix}.{l}");
            let d_n1 = cuda.ensure_checkpoint_f32(c, &format!("{p}.norm1.weight"), HIDDEN, &mut arena.b_fallback)?;
            cuda.launch_rmsnorm_modulate(p_hid, p_norm, d_n1, 0, 0, HIDDEN as u32, 0, 0, 1e-5, tokens as u32)?;
            run_w8_linear(c, cuda, arena, &format!("{p}.attn.to_qkv"), p_norm, HIDDEN, p_proj, 3 * HIDDEN, tokens)?;
            cuda.launch_video_qkv_reorder(p_proj, p_qkv, tokens as u32, HEADS as u32, HEAD_DIM as u32)?;
            cuda.launch_qk_norm_rope(
                p_qkv,
                p_ones,
                p_ones,
                p_cs,
                HEADS as u32,
                HEAD_DIM as u32,
                ROPE_PAIRS as u32,
                1e-5,
                tokens as u32,
            )?;
            if cuda.fast_attention {
                cuda.launch_mh_attention_f32(p_qkv, p_mid, tokens as u32, HEADS as u32, HEAD_DIM as u32, scale as f32)?;
            } else {
                cuda.launch_mh_attention(p_qkv, p_mid, tokens as u32, HEADS as u32, HEAD_DIM as u32, scale)?;
            }
            run_w8_linear(c, cuda, arena, &format!("{p}.attn.to_out"), p_mid, HIDDEN, p_proj, HIDDEN, tokens)?;
            let d_s1 = cuda.ensure_checkpoint_f32(c, &format!("{p}.scale1"), HIDDEN, &mut arena.b_fallback)?;
            cuda.launch_gated_add(p_hid, p_proj, d_s1, p_rows, HIDDEN as u32, 0, tokens as u32)?;

            let d_n2 = cuda.ensure_checkpoint_f32(c, &format!("{p}.norm2.weight"), HIDDEN, &mut arena.b_fallback)?;
            cuda.launch_rmsnorm_modulate(p_hid, p_norm, d_n2, 0, 0, HIDDEN as u32, 0, 0, 1e-5, tokens as u32)?;
            run_w8_linear(c, cuda, arena, &format!("{p}.ff.w1"), p_norm, HIDDEN, p_proj, 2 * FFN, tokens)?;
            cuda.launch_swiglu(p_proj, p_mid, FFN as u32, tokens as u32)?;
            run_w8_linear(c, cuda, arena, &format!("{p}.ff.w2"), p_mid, FFN, p_proj, HIDDEN, tokens)?;
            let d_s2 = cuda.ensure_checkpoint_f32(c, &format!("{p}.scale2"), HIDDEN, &mut arena.b_fallback)?;
            cuda.launch_gated_add(p_hid, p_proj, d_s2, p_rows, HIDDEN as u32, 0, tokens as u32)?;
        }

        let d_nw = cuda.ensure_checkpoint_f32(c, "decoder.norm_out.weight", HIDDEN, &mut arena.b_fallback)?;
        let d_nb = cuda.ensure_checkpoint_f32(c, "decoder.norm_out.bias", HIDDEN, &mut arena.s_fallback)?;
        cuda.launch_layernorm(p_hid, p_norm, d_nw, d_nb, HIDDEN as u32, 1e-5, patches as u32)?;

        let info = c.tensors().get("decoder.proj_out.weight").ok_or(Error::Missing)?;
        if info.shape != [proj_rows, HIDDEN] {
            return Err(video_vae::bad());
        }
        let (dtype_code, elem_bytes) = dense_dtype_code(&info.dtype)?;
        let d_pb = cuda.ensure_checkpoint_f32(c, "decoder.proj_out.bias", proj_rows, &mut arena.b_fallback)?;
        let row_bytes = HIDDEN * elem_bytes;
        let total_bytes = proj_rows * row_bytes;
        if total_bytes <= cuda.budget {
            let d_pw = cuda.ensure_checkpoint_bytes(c, "decoder.proj_out.weight", &mut arena.w_fallback)?;
            cuda.launch_dense_gemm(
                d_pw,
                p_norm,
                d_pb,
                p_proj,
                proj_rows as u32,
                HIDDEN as u32,
                patches as u32,
                dtype_code | 4,
                proj_rows as u32,
                0,
            )?;
        } else {
            let tile_rows = (cuda.budget / row_bytes).min(proj_rows).max(1);
            let w_off = c.tensor_file_offset("decoder.proj_out.weight")?;
            for base in (0..proj_rows).step_by(tile_rows) {
                let n = (proj_rows - base).min(tile_rows);
                let tensor_off = (base * row_bytes) as u64;
                let d_pw = cuda.ensure_raw_range(
                    c,
                    "decoder.proj_out.weight",
                    RawTensorKeyRange {
                        file_offset: w_off + tensor_off,
                        tensor_offset: tensor_off,
                        len: n * row_bytes,
                    },
                    &mut arena.w_fallback,
                )?;
                cuda.launch_dense_gemm(
                    d_pw,
                    p_norm,
                    d_pb,
                    p_proj,
                    n as u32,
                    HIDDEN as u32,
                    patches as u32,
                    dtype_code | 4,
                    proj_rows as u32,
                    base as u32,
                )?;
            }
        }
        let mut projected = vec![0f32; patches * proj_rows];
        cuda.read_device_slice(p_proj, &mut projected)?;
        if projected.iter().any(|v| !v.is_finite()) {
            return Err(video_vae::bad());
        }
        Ok(projected)
    })();
    if res.is_ok() {
        guard.disarm();
    }
    res
}

struct SharedHeader {
    mean: Vec<f32>,
    std: Vec<f32>,
    post: Vec<f32>,
    post_bias: Vec<f32>,
    embed: Vec<f32>,
    embed_bias: Vec<f32>,
    registers: Vec<f32>,
}

impl SharedHeader {
    fn load(c: &mut Checkpoint) -> Result<Self, Error> {
        Ok(Self {
            mean: c.read_f32("latents_mean", 192)?,
            std: c.read_f32("latents_std", 192)?,
            post: c.read_f32("post_quant_conv.weight", 24 * 24 * 8)?,
            post_bias: c.read_f32("post_quant_conv.bias", 192)?,
            embed: c.read_f32("decoder.x_embedder.weight", HIDDEN * 24 * 8)?,
            embed_bias: c.read_f32("decoder.x_embedder.bias", HIDDEN * 8)?,
            registers: c.read_f32("decoder.register_tokens", 4 * HIDDEN * 8)?,
        })
    }
    fn embed_weights(&self) -> video_vae::EmbedWeights<'_> {
        video_vae::EmbedWeights {
            mean: &self.mean,
            std: &self.std,
            post: &self.post,
            post_bias: &self.post_bias,
            embed: &self.embed,
            embed_bias: &self.embed_bias,
            registers: &self.registers,
        }
    }
}

/// GPU-accelerated tiled decoder for `p-h3-image_vae_int8_convrot.safetensors`.
pub fn decode_ph3_rgb_cuda(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    latent: &[f32],
    spec: picture_tiles::Spec,
) -> Result<Vec<u8>, Error> {
    let picture_tiles::Spec { height, width, tile, overlap, budget } = spec;
    if !height.is_multiple_of(PATCH) || !width.is_multiple_of(PATCH) {
        return Err(video_vae::bad());
    }
    let lh = height / PATCH;
    let lw = width / PATCH;
    if lh.checked_mul(lw).and_then(|v| v.checked_mul(24)) != Some(latent.len()) {
        return Err(video_vae::bad());
    }
    video_vae::inspect_ph3_decoder(c)?;
    let hdr = SharedHeader::load(c)?;
    let mut arena = VaeGpuArena::new();
    let planar =
        picture_tiles::stitch(&picture_tiles::Spec { height, width, tile, overlap, budget }, |y, x, ph, pw, _| {
            let th = ph / PATCH;
            let tw = pw / PATCH;
            let mut sub = Vec::with_capacity(24 * th * tw);
            for ch in 0..24 {
                for r in y / PATCH..y / PATCH + th {
                    let off = (ch * lh + r) * lw + x / PATCH;
                    sub.extend_from_slice(&latent[off..off + tw]);
                }
            }
            let patches = th * tw;
            let mut hidden = vec![0f32; (patches + 5) * HIDDEN];
            video_vae::embed_window(&sub, [1, th, tw], 0..1, &hdr.embed_weights(), &mut hidden)?;
            let proj = run_36_blocks_and_head_cuda(
                c,
                cuda,
                &mut arena,
                &hidden,
                [1, th, tw],
                Some(video_vae::PH3_IMAGE_FRAME_POSITION),
                PROJ_PH3,
            )?;
            let mut out = vec![0f32; patches * PROJ_PH3];
            picture_vae::unpatchify(&proj, th, tw, &mut out)?;
            Ok(out)
        });
    cuda.set_arena_bytes(0);
    let planar = planar?;
    let mut rgb = vec![0u8; planar.len()];
    picture_vae::finalize_rgb(&planar, &mut rgb)?;
    Ok(rgb)
}

/// GPU-accelerated temporal+spatial tiled decoder for `minimax_h3_video_vae_int8_convrot.safetensors`.
pub fn decode_video_rgb_cuda(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    latent: &[f32],
    spec: video_vae::VideoSpec,
) -> Result<(usize, Vec<u8>), Error> {
    let mut rgb = Vec::new();
    let frames = stream_video_rgb_cuda(c, cuda, latent, spec, |frame| {
        rgb.try_reserve(frame.len()).map_err(|_| Error::Budget)?;
        rgb.extend_from_slice(frame);
        Ok(())
    })?;
    Ok((frames, rgb))
}

/// Emit completed frames directly to a caller-owned sink; no full-clip RGB allocation.
pub fn stream_video_rgb_cuda(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    latent: &[f32],
    spec: video_vae::VideoSpec,
    sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    let [t, h, w] = spec.source;
    if t.checked_mul(h).and_then(|v| v.checked_mul(w)).and_then(|v| v.checked_mul(24)) != Some(latent.len()) {
        return Err(video_vae::bad());
    }
    video_vae::inspect_decoder(c)?;
    let hdr = SharedHeader::load(c)?;
    let zero_bias = [0.0f32; PROJ];
    let mut arena = VaeGpuArena::new();
    let res = video_vae::stitch_video(
        &spec,
        |window, kept, y, x, th, tw, stage, tile_out, _| {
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
            let shape = [window.len(), th, tw];
            let patches = shape[0] * th * tw;
            let mut hidden = vec![0f32; (patches + 5) * HIDDEN];
            video_vae::embed_window(staging, [count, th, tw], 0..window.len(), &hdr.embed_weights(), &mut hidden)?;
            let proj = run_36_blocks_and_head_cuda(c, cuda, &mut arena, &hidden, shape, None, PROJ)?;
            video_vae::unpatchify_kept(&proj, &zero_bias, shape, kept, tile_out)
        },
        sink,
    );
    cuda.set_arena_bytes(0);
    res
}
