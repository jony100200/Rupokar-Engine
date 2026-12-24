//! Native OpenCL 3.0 implementation of the MiniMax-H3 3D Latent Upscaler
//! (`minimax_h3_latent_upscaler_3d_bf16.safetensors`), doubling or scaling spatial
//! resolution `[24, T, H, W] -> [24, T, out_H, out_W]` in latent space prior to
//! optional partial-denoise refinement and Sol-H3-VAE HD decode.

use crate::{
    checkpoint::{half, Checkpoint, Error},
    opencl::{ClBuffer, ClMem, OpenCl},
};

pub const CHANNELS: usize = 24;
pub const GROUPS: usize = 32;
pub const NORM_EPS: f32 = 1e-5;
const TILE_PIX: usize = 1024;
const NORM_CHUNK_PIX: usize = 1024;

pub const MEAN: [f32; CHANNELS] = [
    0.858_090_34, -0.960_659_1, 1.066_164, -0.509_032_6, -0.272_758_2, -1.367_541_4,
    -0.255_325_5, -0.269_075_55, -0.537_684_1, -0.046_409_73, 0.665_737, 0.196_901_28,
    -0.546_060_8, -0.403_534_2, -0.236_830_25, 0.259_284_53, -0.301_339_45, 0.211_341_99,
    -1.120_684_9, 0.358_193_34, -0.042_251_44, 0.260_483, 0.228_640_93, 0.705_603_2,
];

pub const STD: [f32; CHANNELS] = [
    1.222_377_4, 1.276_726_4, 1.683_177_5, 1.754_945_5, 1.563_621_6, 2.194_143_5,
    0.965_313_8, 1.056_988_6, 0.841_948_9, 0.772_995_3, 1.895_593_8, 0.946_841_8,
    0.799_680_95, 0.449_889, 0.719_74, 0.693_629_3, 2.961_095, 2.769_42,
    3.049_618_5, 2.108_805_4, 3.276_226_3, 3.162_735_7, 2.281_681_3, 2.612_784_4,
];

fn bad(msg: &'static str) -> Error {
    Error::Invalid(msg)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BlockKind {
    Residual,
    Temporal { kernel: usize },
}

fn read_checkpoint_bf16_raw(c: &mut Checkpoint, name: &str, expected_shape: &[usize]) -> Result<Vec<u8>, Error> {
    let info = c.tensors().get(name).ok_or(Error::Missing)?;
    if info.dtype != "BF16" || info.shape != expected_shape {
        return Err(bad("latent upscaler BF16 tensor contract"));
    }
    let nbytes = usize::try_from(info.bytes()).map_err(|_| Error::Budget)?;
    let mut out = vec![0u8; nbytes];
    c.read_range(name, 0, &mut out)?;
    Ok(out)
}

fn read_checkpoint_floats_exact(c: &mut Checkpoint, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>, Error> {
    let info = c.tensors().get(name).ok_or(Error::Missing)?;
    if info.shape != expected_shape {
        return Err(bad("latent upscaler tensor shape mismatch"));
    }
    let elem_budget = info.elements()?.checked_mul(8).ok_or(Error::Budget)?;
    let vals = c.read_f32(name, elem_budget.max(4096))?;
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(bad("non-finite upscaler weight"));
    }
    Ok(vals)
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn linear_f32(c: &mut Checkpoint, prefix: &str, input: &[f32]) -> Result<Vec<f32>, Error> {
    let wname = format!("{prefix}.weight");
    let info = c.tensors().get(&wname).ok_or(Error::Missing)?.clone();
    if info.shape.len() != 2 || info.shape[1] != input.len() {
        return Err(bad("latent upscaler linear shape"));
    }
    let rows = info.shape[0];
    let cols = info.shape[1];
    let w = read_checkpoint_floats_exact(c, &wname, &[rows, cols])?;
    let b = read_checkpoint_floats_exact(c, &format!("{prefix}.bias"), &[rows])?;
    Ok((0..rows)
        .map(|r| b[r] + (0..cols).map(|k| w[r * cols + k] * input[k]).sum::<f32>())
        .collect())
}

fn detect_blocks(c: &Checkpoint, prefix: &str) -> Result<Vec<BlockKind>, Error> {
    let mut blocks = Vec::new();
    loop {
        let name = format!("{prefix}.{}", blocks.len());
        if let Some(info) = c.tensors().get(&format!("{name}.dwconv.weight")) {
            if info.shape.len() != 5 || info.shape[1] != 1 || info.shape[3] != 1 || info.shape[4] != 1 {
                return Err(bad("latent upscaler dwconv shape"));
            }
            blocks.push(BlockKind::Temporal { kernel: info.shape[2] });
        } else if c.tensors().contains_key(&format!("{name}.in_layers.2.weight")) {
            blocks.push(BlockKind::Residual);
        } else {
            break;
        }
    }
    if blocks.is_empty() {
        return Err(bad("latent upscaler missing block sequence"));
    }
    Ok(blocks)
}

/// Convert `[24, T, H, W]` latent into normalized pixel-major `[T * H * W * 24]`.
pub fn latent_to_normalized_rows(latent: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<f32>, Error> {
    let plane = t.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or(Error::Budget)?;
    if latent.len() != CHANNELS.checked_mul(plane).ok_or(Error::Budget)? {
        return Err(bad("upscaler input latent length"));
    }
    let mut rows = vec![0.0f32; plane * CHANNELS];
    for ch in 0..CHANNELS {
        let m = MEAN[ch];
        let inv_s = 1.0 / STD[ch];
        let slice = &latent[ch * plane..(ch + 1) * plane];
        for (p, &v) in slice.iter().enumerate() {
            rows[p * CHANNELS + ch] = (v - m) * inv_s;
        }
    }
    Ok(rows)
}

/// Convert normalized pixel-major `[T * H * W * 24]` back into `[24, T, H, W]`.
pub fn normalized_rows_to_latent(rows: &[f32], t: usize, h: usize, w: usize) -> Result<Vec<f32>, Error> {
    let plane = t.checked_mul(h).and_then(|v| v.checked_mul(w)).ok_or(Error::Budget)?;
    if rows.len() != plane.checked_mul(CHANNELS).ok_or(Error::Budget)? {
        return Err(bad("upscaler output rows length"));
    }
    let mut out = vec![0.0f32; CHANNELS * plane];
    for p in 0..plane {
        let row = &rows[p * CHANNELS..(p + 1) * CHANNELS];
        for ch in 0..CHANNELS {
            out[ch * plane + p] = row[ch] * STD[ch] + MEAN[ch];
        }
    }
    Ok(out)
}

fn hidden_channels(c: &Checkpoint) -> Result<usize, Error> {
    let info = c.tensors().get("conv_in.weight").ok_or(Error::Missing)?;
    if info.shape.len() != 5 || info.shape[1] != CHANNELS || info.shape[2] != 3 || info.shape[3] != 3 || info.shape[4] != 3
    {
        return Err(bad("latent upscaler conv_in shape"));
    }
    let h = info.shape[0];
    if h == 0 || !h.is_multiple_of(GROUPS) || !h.is_multiple_of(8) {
        return Err(bad("latent upscaler hidden channels must be multiple of 32 and 8"));
    }
    Ok(h)
}

fn modulated_norm(c: &mut Checkpoint, block: &str, emb_act: &[f32], ch: usize) -> Result<(Vec<f32>, Vec<f32>), Error> {
    let modv = linear_f32(c, &format!("{block}.emb_layers.1"), emb_act)?;
    if modv.len() != 2 * ch {
        return Err(bad("latent upscaler modulation size mismatch"));
    }
    let nw = read_checkpoint_floats_exact(c, &format!("{block}.out_norm.weight"), &[ch])?;
    let nb = read_checkpoint_floats_exact(c, &format!("{block}.out_norm.bias"), &[ch])?;
    let (scale, shift) = modv.split_at(ch);
    let mut w = Vec::with_capacity(ch);
    let mut b = Vec::with_capacity(ch);
    for i in 0..ch {
        w.push(nw[i] * (1.0 + scale[i]));
        b.push(nb[i] * (1.0 + scale[i]) + shift[i]);
    }
    Ok((w, b))
}

struct UpscalerScratch {
    w_bf16: ClBuffer,
    bias: ClBuffer,
    norm_w: ClBuffer,
    norm_b: ClBuffer,
    dw_w: ClBuffer,
    dw_b: ClBuffer,
    partials: ClBuffer,
    stats: ClBuffer,
    im2col: ClBuffer,
}

impl UpscalerScratch {
    fn new(ocl: &OpenCl, hidden: usize, out_pix: usize) -> Result<Self, Error> {
        let mut w_bf16 = ocl.new_ro_buf();
        let mut bias = ocl.new_ro_buf();
        let mut norm_w = ocl.new_ro_buf();
        let mut norm_b = ocl.new_ro_buf();
        let mut dw_w = ocl.new_ro_buf();
        let mut dw_b = ocl.new_ro_buf();
        let mut partials = ocl.new_buf();
        let mut stats = ocl.new_buf();
        let mut im2col = ocl.new_buf();

        w_bf16.ensure(hidden * hidden * 27 * 2)?;
        bias.ensure(hidden * 4)?;
        norm_w.ensure(hidden * 4)?;
        norm_b.ensure(hidden * 4)?;
        dw_w.ensure(hidden * 9 * 4)?;
        dw_b.ensure(hidden * 4)?;
        let n_chunks = out_pix.div_ceil(NORM_CHUNK_PIX).max(1);
        partials.ensure(n_chunks * GROUPS * 2 * 4)?;
        stats.ensure(GROUPS * 2 * 4)?;
        im2col.ensure(TILE_PIX * hidden * 27 * 4)?;

        Ok(Self { w_bf16, bias, norm_w, norm_b, dw_w, dw_b, partials, stats, im2col })
    }
}

fn run_conv3d(
    ocl: &mut OpenCl,
    scr: &mut UpscalerScratch,
    w_raw: &[u8],
    b_raw: &[f32],
    src_mem: ClMem,
    dst_mem: ClMem,
    res_mem: Option<ClMem>,
    [t, h, w]: [usize; 3],
    c_in: usize,
    c_out: usize,
    kernel: usize,
) -> Result<(), Error> {
    let pixels = t * h * w;
    scr.w_bf16.write_sync(w_raw)?;
    scr.bias.write_sync(b_raw)?;
    let cols = c_in * kernel * kernel * kernel;
    if kernel == 1 {
        ocl.launch_bf16_gemm_add(
            scr.w_bf16.mem,
            src_mem,
            dst_mem,
            0,
            0,
            c_out as u32,
            cols as u32,
            pixels as u32,
            c_out as u32,
            0,
            1.0,
            false,
        )?;
    } else if kernel == 3 {
        for pix0 in (0..pixels).step_by(TILE_PIX) {
            let cn = (pixels - pix0).min(TILE_PIX);
            ocl.launch_im2col_3d(src_mem, scr.im2col.mem, t as u32, h as u32, w as u32, c_in as u32, pix0 as u32, cn as u32)?;
            ocl.launch_bf16_gemm_add(
                scr.w_bf16.mem,
                scr.im2col.mem,
                dst_mem,
                0,
                (pix0 * c_out) as u32,
                c_out as u32,
                cols as u32,
                cn as u32,
                c_out as u32,
                0,
                1.0,
                false,
            )?;
        }
    } else {
        return Err(bad("unsupported upscaler kernel size"));
    }
    let total = u32::try_from(pixels * c_out).map_err(|_| Error::Budget)?;
    ocl.launch_bias_add_res(
        dst_mem,
        scr.bias.mem,
        res_mem.unwrap_or_else(|| ocl.dummy_mem()),
        total,
        c_out as u32,
        res_mem.is_some(),
    )
}

fn run_block_sequence(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    scr: &mut UpscalerScratch,
    prefix: &str,
    kinds: &[BlockKind],
    emb_act: &[f32],
    dims: [usize; 3],
    ch: usize,
    buf_hid: &ClBuffer,
    buf_norm: &ClBuffer,
    buf_tmp: &ClBuffer,
) -> Result<(), Error> {
    let [t, h, w] = dims;
    let pixels = t * h * w;
    let n_chunks = pixels.div_ceil(NORM_CHUNK_PIX);
    for (idx, &kind) in kinds.iter().enumerate() {
        let name = format!("{prefix}.{idx}");
        match kind {
            BlockKind::Residual => {
                let n1_w = read_checkpoint_floats_exact(c, &format!("{name}.in_layers.0.weight"), &[ch])?;
                let n1_b = read_checkpoint_floats_exact(c, &format!("{name}.in_layers.0.bias"), &[ch])?;
                scr.norm_w.write_sync(&n1_w)?;
                scr.norm_b.write_sync(&n1_b)?;
                ocl.launch_groupnorm32_silu(
                    buf_hid.mem,
                    scr.partials.mem,
                    scr.stats.mem,
                    scr.norm_w.mem,
                    scr.norm_b.mem,
                    buf_norm.mem,
                    pixels as u32,
                    ch as u32,
                    NORM_CHUNK_PIX as u32,
                    n_chunks as u32,
                    NORM_EPS,
                )?;
                let w1 = read_checkpoint_bf16_raw(c, &format!("{name}.in_layers.2.weight"), &[ch, ch, 3, 3, 3])?;
                let b1 = read_checkpoint_floats_exact(c, &format!("{name}.in_layers.2.bias"), &[ch])?;
                run_conv3d(ocl, scr, &w1, &b1, buf_norm.mem, buf_tmp.mem, None, dims, ch, ch, 3)?;

                let (n2_w, n2_b) = modulated_norm(c, &name, emb_act, ch)?;
                scr.norm_w.write_sync(&n2_w)?;
                scr.norm_b.write_sync(&n2_b)?;
                ocl.launch_groupnorm32_silu(
                    buf_tmp.mem,
                    scr.partials.mem,
                    scr.stats.mem,
                    scr.norm_w.mem,
                    scr.norm_b.mem,
                    buf_norm.mem,
                    pixels as u32,
                    ch as u32,
                    NORM_CHUNK_PIX as u32,
                    n_chunks as u32,
                    NORM_EPS,
                )?;
                let w2 = read_checkpoint_bf16_raw(c, &format!("{name}.out_layers.2.weight"), &[ch, ch, 3, 3, 3])?;
                let b2 = read_checkpoint_floats_exact(c, &format!("{name}.out_layers.2.bias"), &[ch])?;
                run_conv3d(ocl, scr, &w2, &b2, buf_norm.mem, buf_tmp.mem, Some(buf_hid.mem), dims, ch, ch, 3)?;
                ocl.copy_buffer(buf_tmp.mem, 0, buf_hid.mem, 0, pixels * ch * 4)?;
            }
            BlockKind::Temporal { kernel } => {
                let nw = read_checkpoint_floats_exact(c, &format!("{name}.norm.weight"), &[ch])?;
                let nb = read_checkpoint_floats_exact(c, &format!("{name}.norm.bias"), &[ch])?;
                scr.norm_w.write_sync(&nw)?;
                scr.norm_b.write_sync(&nb)?;
                ocl.launch_groupnorm32_silu(
                    buf_hid.mem,
                    scr.partials.mem,
                    scr.stats.mem,
                    scr.norm_w.mem,
                    scr.norm_b.mem,
                    buf_norm.mem,
                    pixels as u32,
                    ch as u32,
                    NORM_CHUNK_PIX as u32,
                    n_chunks as u32,
                    NORM_EPS,
                )?;
                let dw_w = read_checkpoint_floats_exact(c, &format!("{name}.dwconv.weight"), &[ch, 1, kernel, 1, 1])?;
                let dw_b = read_checkpoint_floats_exact(c, &format!("{name}.dwconv.bias"), &[ch])?;
                scr.dw_w.write_sync(&dw_w)?;
                scr.dw_b.write_sync(&dw_b)?;
                ocl.launch_temporal_dwconv(
                    buf_norm.mem,
                    scr.dw_w.mem,
                    scr.dw_b.mem,
                    buf_tmp.mem,
                    (h * w) as u32,
                    ch as u32,
                    t as u32,
                    kernel as u32,
                )?;
                let pw_w = read_checkpoint_bf16_raw(c, &format!("{name}.pwconv.weight"), &[ch, ch, 1, 1, 1])?;
                let pw_b = read_checkpoint_floats_exact(c, &format!("{name}.pwconv.bias"), &[ch])?;
                run_conv3d(ocl, scr, &pw_w, &pw_b, buf_tmp.mem, buf_norm.mem, Some(buf_hid.mem), dims, ch, ch, 1)?;
                ocl.copy_buffer(buf_norm.mem, 0, buf_hid.mem, 0, pixels * ch * 4)?;
            }
        }
    }
    Ok(())
}

/// Upscale a clean MiniMax-H3 video latent `[24, T, in_H, in_W]` -> `[24, T, out_H, out_W]`
/// on OpenCL, allocating and releasing temporary buffers inside the active engine budget.
pub fn upscale_opencl(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    latent: &[f32],
    in_dims: [usize; 3],
    out_hw: [usize; 2],
) -> Result<Vec<f32>, Error> {
    let [t, in_h, in_w] = in_dims;
    let [out_h, out_w] = out_hw;
    if t == 0 || in_h < 2 || in_w < 2 || out_h < in_h || out_w < in_w {
        return Err(bad("upscaler dimensions"));
    }
    let ch = hidden_channels(c)?;
    let in_blocks = detect_blocks(c, "in_blocks")?;
    let out_blocks = detect_blocks(c, "out_blocks")?;
    let scale = 0.5 * ((out_h as f32 / in_h as f32) + (out_w as f32 / in_w as f32));
    let emb0 = linear_f32(c, "embed.0", &[scale - 1.0])?;
    let emb0_act: Vec<f32> = emb0.into_iter().map(silu).collect();
    let emb = linear_f32(c, "embed.2", &emb0_act)?;
    let emb_act: Vec<f32> = emb.into_iter().map(silu).collect();

    let in_pix = t * in_h * in_w;
    let out_pix = t * out_h * out_w;
    let rows_in = latent_to_normalized_rows(latent, t, in_h, in_w)?;

    let mut buf_in = ocl.new_buf();
    let mut buf_hid = ocl.new_buf();
    let mut buf_norm = ocl.new_buf();
    let mut buf_tmp = ocl.new_buf();
    let mut buf_out = ocl.new_buf();
    buf_in.ensure(in_pix * CHANNELS * 4)?;
    buf_hid.ensure(out_pix * ch * 4)?;
    buf_norm.ensure(out_pix * ch * 4)?;
    buf_tmp.ensure(out_pix * ch * 4)?;
    buf_out.ensure(out_pix * CHANNELS * 4)?;
    let mut scr = UpscalerScratch::new(ocl, ch, out_pix)?;

    buf_in.write_sync(&rows_in)?;
    let w_in = read_checkpoint_bf16_raw(c, "conv_in.weight", &[ch, CHANNELS, 3, 3, 3])?;
    let b_in = read_checkpoint_floats_exact(c, "conv_in.bias", &[ch])?;
    run_conv3d(ocl, &mut scr, &w_in, &b_in, buf_in.mem, buf_hid.mem, None, [t, in_h, in_w], CHANNELS, ch, 3)?;

    run_block_sequence(c, ocl, &mut scr, "in_blocks", &in_blocks, &emb_act, [t, in_h, in_w], ch, &buf_hid, &buf_norm, &buf_tmp)?;

    ocl.launch_bilinear_resize_3d(
        buf_hid.mem,
        buf_tmp.mem,
        t as u32,
        in_h as u32,
        in_w as u32,
        ch as u32,
        out_h as u32,
        out_w as u32,
    )?;
    ocl.copy_buffer(buf_tmp.mem, 0, buf_hid.mem, 0, out_pix * ch * 4)?;

    run_block_sequence(c, ocl, &mut scr, "out_blocks", &out_blocks, &emb_act, [t, out_h, out_w], ch, &buf_hid, &buf_norm, &buf_tmp)?;

    let no_w = read_checkpoint_floats_exact(c, "norm_out.weight", &[ch])?;
    let no_b = read_checkpoint_floats_exact(c, "norm_out.bias", &[ch])?;
    scr.norm_w.write_sync(&no_w)?;
    scr.norm_b.write_sync(&no_b)?;
    let out_chunks = out_pix.div_ceil(NORM_CHUNK_PIX);
    ocl.launch_groupnorm32_silu(
        buf_hid.mem,
        scr.partials.mem,
        scr.stats.mem,
        scr.norm_w.mem,
        scr.norm_b.mem,
        buf_norm.mem,
        out_pix as u32,
        ch as u32,
        NORM_CHUNK_PIX as u32,
        out_chunks as u32,
        NORM_EPS,
    )?;
    let w_out = read_checkpoint_bf16_raw(c, "conv_out.weight", &[CHANNELS, ch, 3, 3, 3])?;
    let b_out = read_checkpoint_floats_exact(c, "conv_out.bias", &[CHANNELS])?;
    run_conv3d(ocl, &mut scr, &w_out, &b_out, buf_norm.mem, buf_out.mem, None, [t, out_h, out_w], ch, CHANNELS, 3)?;

    let mut rows_out = vec![0.0f32; out_pix * CHANNELS];
    ocl.read_buffer(&buf_out, &mut rows_out)?;
    if rows_out.iter().any(|v| !v.is_finite()) {
        return Err(bad("upscaler produced non-finite values"));
    }
    normalized_rows_to_latent(&rows_out, t, out_h, out_w)
}

#[allow(dead_code)]
fn bf16_bytes_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(2).map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect()
}
#[allow(dead_code)]
fn _half_unused_check(v: u16) -> f32 {
    half(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_rows_roundtrip_matches_channel_stats() {
        let [t, h, w] = [2usize, 3usize, 4usize];
        let src: Vec<f32> = (0..CHANNELS * t * h * w).map(|i| ((i % 53) as f32 - 26.0) * 0.1).collect();
        let rows = latent_to_normalized_rows(&src, t, h, w).unwrap();
        assert!((rows[1] - (src[t * h * w] - MEAN[1]) / STD[1]).abs() < 1e-6);
        let back = normalized_rows_to_latent(&rows, t, h, w).unwrap();
        for (a, b) in src.iter().zip(&back) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
