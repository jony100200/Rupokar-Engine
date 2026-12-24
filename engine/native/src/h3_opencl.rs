//! Full-GPU OpenCL 3.0 execution for H3/TriPRISM denoiser, 36-layer W8A8 Video VAE, and kernel parity self-tests.
//! Keeps activations, RMSNorm/AdaLN, ConvRot+INT8 quant, packed DP4A GEMM, Q/K norm + 3D RoPE,
//! SIMD16 FlashAttention-2, SwiGLU, gated residuals, and W8A8/Dense output heads on device.

use crate::{
    checkpoint::{Checkpoint, Error},
    h3_block::Geometry,
    h3_denoiser::{
        audio_pack, patchify, positions_for_refs, ref_patch_rows, ref_tokens, Input, Output, StageTiming,
        REF_NOISE_AUG,
    },
    opencl::{ClBuffer, ClMem, OpenCl, RawTensorKeyRange},
    packed::{self, PackedLinear},
    packed_gpu::{PackedPlan, PackedTileKey},
    pdd::Pdd,
    video_vae,
};
use std::time::Instant;

const H: usize = 5376;
const INNER: usize = 7168;
const MAX_QKV: usize = 3 * INNER;
const FFN: usize = 14336;
const MAX_PROJ: usize = 2 * FFN;

const VAE_HIDDEN: usize = video_vae::HIDDEN;
const VAE_HEADS: usize = 32;
const VAE_HEAD_DIM: usize = 64;
const VAE_FFN: usize = 8192;
const VAE_ROPE_PAIRS: usize = 24;
const VAE_PROJ: usize = video_vae::PROJ;

fn bad() -> Error {
    Error::Invalid("H3 OpenCL full execution contract")
}

fn product(shape: &[usize; 4]) -> Result<usize, Error> {
    shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)).ok_or(Error::Budget)
}

fn dense_dtype_code(dtype: &str) -> Result<(u32, usize), Error> {
    match dtype {
        "F32" => Ok((0, 4)),
        "BF16" => Ok((1, 2)),
        "F16" => Ok((2, 2)),
        _ => Err(Error::Unsupported),
    }
}

struct DeviceArena {
    hidden: ClBuffer,
    norm: ClBuffer,
    proj: ClBuffer,
    mid: ClBuffer,
    rot_tmp: ClBuffer,
    act: ClBuffer,
    act_scale: ClBuffer,
    dots: ClBuffer,
    modulation: ClBuffer,
    coords: ClBuffer,
    rows: ClBuffer,
    cos_sin: ClBuffer,
    fallback: ClBuffer,
    bias_fallback: ClBuffer,
    norm_slots: [ClBuffer; 4],
    final_norm_slot: ClBuffer,
    dots_cap_elems: usize,
    ffn_chunk_tokens: usize,
}

impl DeviceArena {
    fn new(ocl: &mut OpenCl, tokens: usize) -> Result<Self, Error> {
        let mut hidden = ocl.new_buf();
        let mut norm = ocl.new_buf();
        let mut proj = ocl.new_buf();
        let mut mid = ocl.new_buf();
        let mut rot_tmp = ocl.new_buf();
        let mut act = ocl.new_buf();
        let mut act_scale = ocl.new_buf();
        let mut dots = ocl.new_buf();
        let mut modulation = ocl.new_buf();
        let mut coords = ocl.new_buf();
        let mut rows = ocl.new_buf();
        let mut cos_sin = ocl.new_buf();

        let ffn_chunk_tokens = crate::phase_memory::dit_ffn_chunk_tokens(tokens)?;
        let p_elems = tokens
            .checked_mul(MAX_QKV)
            .ok_or(Error::Budget)?
            .max(ffn_chunk_tokens.checked_mul(MAX_PROJ).ok_or(Error::Budget)?);
        let m_elems = tokens
            .checked_mul(INNER)
            .ok_or(Error::Budget)?
            .max(ffn_chunk_tokens.checked_mul(FFN).ok_or(Error::Budget)?);
        let rot_elems = tokens.min(ffn_chunk_tokens).checked_mul(FFN).ok_or(Error::Budget)?;
        let h_bytes = tokens.checked_mul(H * 4).ok_or(Error::Budget)?;
        let p_bytes = p_elems.checked_mul(4).ok_or(Error::Budget)?;
        let m_bytes = m_elems.checked_mul(4).ok_or(Error::Budget)?;
        let rot_bytes = rot_elems.checked_mul(4).ok_or(Error::Budget)?;
        let a_bytes = rot_elems;
        let sc_bytes = tokens.checked_mul(4).ok_or(Error::Budget)?;
        let dots_elems = crate::phase_memory::dit_dot_elems(tokens)?;
        let dots_bytes = dots_elems.checked_mul(4).ok_or(Error::Budget)?;
        let mod_bytes = 4 * 18 * H * 4;
        let cs_bytes = tokens.checked_mul(48 * 2 * 4).ok_or(Error::Budget)?;

        hidden.ensure(h_bytes)?;
        norm.ensure(h_bytes)?;
        proj.ensure(p_bytes)?;
        mid.ensure(m_bytes)?;
        rot_tmp.ensure(rot_bytes)?;
        act.ensure(a_bytes)?;
        act_scale.ensure(sc_bytes)?;
        dots.ensure(dots_bytes)?;
        modulation.ensure(mod_bytes)?;
        coords.ensure(4 * 16 * 4)?;
        rows.ensure(sc_bytes)?;
        cos_sin.ensure(cs_bytes)?;

        let mut norm_slots = [ocl.new_ro_buf(), ocl.new_ro_buf(), ocl.new_ro_buf(), ocl.new_ro_buf()];
        for (slot, elems) in norm_slots.iter_mut().zip([H, H, 128, 128]) {
            slot.ensure(elems * 4)?;
        }
        let mut final_norm_slot = ocl.new_ro_buf();
        final_norm_slot.ensure(H * 4)?;

        let total = hidden.cap
            + norm.cap
            + proj.cap
            + mid.cap
            + rot_tmp.cap
            + act.cap
            + act_scale.cap
            + dots.cap
            + modulation.cap
            + coords.cap
            + rows.cap
            + cos_sin.cap
            + norm_slots.iter().map(|b| b.cap).sum::<usize>()
            + final_norm_slot.cap;
        if total as u64 != crate::phase_memory::dit_arena_bytes(tokens)? {
            return Err(Error::Invalid("DiT arena accounting"));
        }
        ocl.set_arena_bytes(total);

        Ok(Self {
            hidden,
            norm,
            proj,
            mid,
            rot_tmp,
            act,
            act_scale,
            dots,
            modulation,
            coords,
            rows,
            cos_sin,
            fallback: ocl.new_ro_buf(),
            bias_fallback: ocl.new_ro_buf(),
            norm_slots,
            final_norm_slot,
            dots_cap_elems: dots_elems,
            ffn_chunk_tokens,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_packed(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    p: &PackedLinear,
    src_mem: ClMem,
    src_off: usize,
    dst_mem: ClMem,
    dst_off: usize,
    tokens: usize,
) -> Result<(), Error> {
    let l = p.layout;
    if tokens == 0 {
        return Ok(());
    }
    let lut = p.build_lut_box();
    let d_lut = ocl.ensure_lut(&lut)?;
    let cname = format!("{}.weight_s_channel", p.prefix());
    let d_ch = ocl.ensure_checkpoint_f32(c, &cname, l.rows, &mut arena.bias_fallback)?;

    let stride = l.cols * l.bits / 8;
    let groups = l.cols / l.group;
    let qname = format!("{}.weight", p.prefix());
    let sname = format!("{}.weight_s_rel", p.prefix());
    let q_off = c.tensor_file_offset(&qname)?;
    let s_off = c.tensor_file_offset(&sname)?;
    let checkpoint_id = c.instance_id();

    let max_rot_tok = (arena.act.cap / l.cols.max(1)).min(arena.ffn_chunk_tokens).max(1);
    for tok0 in (0..tokens).step_by(max_rot_tok) {
        let cn = (tokens - tok0).min(max_rot_tok);
        let cur_src_off = src_off + tok0 * l.cols;
        let cur_dst_off = dst_off + tok0 * l.rows;
        ocl.launch_convrot_quant(
            src_mem,
            arena.rot_tmp.mem,
            arena.act.mem,
            arena.act_scale.mem,
            cur_src_off as u32,
            l.cols as u32,
            cn as u32,
        )?;
        let max_tile_by_dots = (arena.dots_cap_elems / cn.max(1)).min(l.rows).max(1);
        let max_tile_by_staging = (ocl.budget.max(stride + groups) / (stride + groups)).min(l.rows).max(1);
        let tile = if (l.rows * (stride + groups)) <= ocl.budget {
            l.rows.min(max_tile_by_dots)
        } else {
            max_tile_by_staging.min(max_tile_by_dots)
        };
        let tile = if ocl.dpas_available() && cn >= 64 && l.rows.is_multiple_of(16) && tile >= 16 {
            tile / 16 * 16
        } else {
            tile
        };
        if tile == 0 {
            return Err(Error::Budget);
        }

        for base in (0..l.rows).step_by(tile) {
            let n = (l.rows - base).min(tile);
            let plan = PackedPlan::new(n as u32, l.cols as u32, l.bits as u32, l.group as u32, usize::MAX / 2)?;
            let key = PackedTileKey {
                checkpoint_id,
                weight_offset: q_off + (base * stride) as u64,
                scale_offset: s_off + (base * groups) as u64,
                rows: n as u32,
                cols: l.cols as u32,
                bits: l.bits as u32,
                group: l.group as u32,
            };
            let (tw, ts) = ocl.ensure_packed_tile_mems(
                c,
                (&qname, (base * stride) as u64),
                (&sname, (base * groups) as u64),
                key,
                plan,
            )?;
            let (st_w, st_s, st_lut) = ocl.packed_staging();
            let w_mem = tw.mem(st_w);
            let s_mem = ts.mem(st_s);
            let l_mem = d_lut.mem(st_lut);
            let ch_mem = d_ch.mem(&arena.bias_fallback);
            ocl.launch_packed_dot_device(plan, w_mem, s_mem, arena.act.mem, l_mem, arena.dots.mem, cn as u32)?;
            ocl.launch_scale_dots(
                arena.dots.mem,
                ch_mem,
                arena.act_scale.mem,
                dst_mem,
                cur_dst_off as u32,
                n as u32,
                base as u32,
                l.rows as u32,
                cn as u32,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dense(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    prefix: &str,
    has_bias: bool,
    src_mem: ClMem,
    src_off: usize,
    cols: usize,
    dst_mem: ClMem,
    dst_off: usize,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    let wname = format!("{prefix}.weight");
    let info = c.tensors().get(&wname).ok_or(Error::Missing)?;
    if info.shape != [rows, cols] {
        return Err(bad());
    }
    let (dtype_code, elem_bytes) = dense_dtype_code(&info.dtype)?;
    let dtype_code = dtype_code
        | if ocl.fast_attention || (prefix.starts_with("blocks.") && prefix.ends_with(".adaln_proj.linear")) {
            4
        } else {
            0
        };
    let row_bytes = cols.checked_mul(elem_bytes).ok_or(Error::Budget)?;
    let total_bytes = rows.checked_mul(row_bytes).ok_or(Error::Budget)?;
    let w_file_off = c.tensor_file_offset(&wname)?;

    let d_bias = if has_bias {
        Some(ocl.ensure_checkpoint_f32(c, &format!("{prefix}.bias"), rows, &mut arena.bias_fallback)?)
    } else {
        None
    };

    if total_bytes <= ocl.budget {
        let dw = ocl.ensure_checkpoint_bytes(c, &wname, &mut arena.fallback)?;
        let w_mem = dw.mem(&arena.fallback);
        let b_mem = d_bias.as_ref().map_or_else(|| ocl.dummy_mem(), |t| t.mem(&arena.bias_fallback));
        ocl.launch_dense_gemm(
            w_mem,
            src_mem,
            b_mem,
            dst_mem,
            src_off as u32,
            dst_off as u32,
            rows as u32,
            cols as u32,
            tokens as u32,
            dtype_code,
            rows as u32,
            0,
            u32::from(has_bias),
        )?;
    } else {
        let tile = (ocl.budget / row_bytes).min(rows);
        if tile == 0 {
            return Err(Error::Budget);
        }
        for base in (0..rows).step_by(tile) {
            let n = (rows - base).min(tile);
            let t_off = (base * row_bytes) as u64;
            let dw = ocl.ensure_raw_range(
                c,
                &wname,
                RawTensorKeyRange { file_offset: w_file_off + t_off, tensor_offset: t_off, len: n * row_bytes },
                &mut arena.fallback,
            )?;
            let w_mem = dw.mem(&arena.fallback);
            let b_mem = d_bias.as_ref().map_or_else(|| ocl.dummy_mem(), |t| t.mem(&arena.bias_fallback));
            ocl.launch_dense_gemm(
                w_mem,
                src_mem,
                b_mem,
                dst_mem,
                src_off as u32,
                dst_off as u32,
                n as u32,
                cols as u32,
                tokens as u32,
                dtype_code,
                rows as u32,
                base as u32,
                u32::from(has_bias),
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bf16_matrix_tiled(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    fallback: &mut ClBuffer,
    wname: &str,
    src_mem: ClMem,
    src_off: usize,
    dst_mem: ClMem,
    dst_off: usize,
    rows: usize,
    cols: usize,
    tokens: usize,
    scale: f32,
    accumulate: bool,
) -> Result<(), Error> {
    let info = c.tensors().get(wname).ok_or(Error::Missing)?;
    if info.dtype != "BF16" || info.shape != [rows, cols] {
        return Err(bad());
    }
    let row_bytes = cols.checked_mul(2).ok_or(Error::Budget)?;
    let total_bytes = rows.checked_mul(row_bytes).ok_or(Error::Budget)?;
    if total_bytes <= ocl.budget {
        let dw = ocl.ensure_checkpoint_bytes(c, wname, fallback)?;
        let w_mem = dw.mem(fallback);
        ocl.launch_bf16_gemm_add(
            w_mem,
            src_mem,
            dst_mem,
            src_off as u32,
            dst_off as u32,
            rows as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            0,
            scale,
            accumulate,
        )?;
    } else {
        let w_file_off = c.tensor_file_offset(wname)?;
        let tile = (ocl.budget / row_bytes).min(rows);
        if tile == 0 {
            return Err(Error::Budget);
        }
        for base in (0..rows).step_by(tile) {
            let n = (rows - base).min(tile);
            let t_off = (base * row_bytes) as u64;
            let dw = ocl.ensure_raw_range(
                c,
                wname,
                RawTensorKeyRange { file_offset: w_file_off + t_off, tensor_offset: t_off, len: n * row_bytes },
                fallback,
            )?;
            let w_mem = dw.mem(fallback);
            ocl.launch_bf16_gemm_add(
                w_mem,
                src_mem,
                dst_mem,
                src_off as u32,
                dst_off as u32,
                n as u32,
                cols as u32,
                tokens as u32,
                rows as u32,
                base as u32,
                scale,
                accumulate,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_bf16_lora_pair(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    a_key: &str,
    b_key: &str,
    rank: usize,
    cols: usize,
    rows: usize,
    src_mem: ClMem,
    src_off: usize,
    dst_mem: ClMem,
    dst_off: usize,
    tokens: usize,
    scale: f32,
) -> Result<(), Error> {
    if scale == 0.0 || rank == 0 || tokens == 0 {
        return Ok(());
    }
    let chunk_tok = (arena.dots_cap_elems / rank).min(tokens);
    if chunk_tok == 0 {
        return Err(Error::Budget);
    }
    let m_dots = arena.dots.mem;
    for t0 in (0..tokens).step_by(chunk_tok) {
        let nt = (tokens - t0).min(chunk_tok);
        let s_off = src_off.checked_add(t0.checked_mul(cols).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        let d_off = dst_off.checked_add(t0.checked_mul(rows).ok_or(Error::Budget)?).ok_or(Error::Budget)?;
        run_bf16_matrix_tiled(c, ocl, &mut arena.fallback, a_key, src_mem, s_off, m_dots, 0, rank, cols, nt, 1.0, false)?;
        run_bf16_matrix_tiled(c, ocl, &mut arena.fallback, b_key, m_dots, 0, dst_mem, d_off, rows, rank, nt, scale, true)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_svdquant(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    prefix: &str,
    src_mem: ClMem,
    src_off: usize,
    cols: usize,
    dst_mem: ClMem,
    dst_off: usize,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    if !cols.is_multiple_of(256) || tokens == 0 || rows == 0 {
        return Err(bad());
    }
    let groups = cols / 256;
    let qname = format!("{prefix}.q_weight");
    let sname = format!("{prefix}.w_scale");
    let smname = format!("{prefix}.smooth_scale");
    let ldname = format!("{prefix}.lora_down");
    let luname = format!("{prefix}.lora_up");

    let qi = c.tensors().get(&qname).ok_or(Error::Missing)?;
    let si = c.tensors().get(&sname).ok_or(Error::Missing)?;
    let smi = c.tensors().get(&smname).ok_or(Error::Missing)?;
    if qi.dtype != "U8"
        || qi.shape != [rows, cols / 2]
        || si.dtype != "F16"
        || si.shape != [rows, groups]
        || smi.dtype != "BF16"
        || smi.shape != [cols]
    {
        return Err(bad());
    }
    let max_rot_tok = (arena.act.cap / cols.max(1)).min(arena.ffn_chunk_tokens).max(1);
    let max_chunk = tokens.min(max_rot_tok);
    let sx_elems = max_chunk.checked_mul(groups).ok_or(Error::Budget)?;
    if sx_elems > arena.dots_cap_elems {
        return Err(Error::Budget);
    }

    let lora_rank = if let (Some(ldi), Some(lui)) = (c.tensors().get(&ldname), c.tensors().get(&luname)) {
        if ldi.dtype != "BF16" || lui.dtype != "BF16" || ldi.shape.len() != 2 || lui.shape.len() != 2 {
            return Err(bad());
        }
        let rank = ldi.shape[0];
        if ldi.shape[1] != cols || lui.shape != [rows, rank] {
            return Err(bad());
        }
        Some(rank)
    } else {
        None
    };

    let w_row_bytes = cols / 2;
    let s_row_bytes = groups * 2;
    let row_pair = w_row_bytes + s_row_bytes;
    let q_file_off = c.tensor_file_offset(&qname)?;
    let s_file_off = c.tensor_file_offset(&sname)?;

    for tok0 in (0..tokens).step_by(max_rot_tok) {
        let cn = (tokens - tok0).min(max_rot_tok);
        let cur_src_off = src_off + tok0 * cols;
        let cur_dst_off = dst_off + tok0 * rows;
        let d_sm = ocl.ensure_checkpoint_bytes(c, &smname, &mut arena.bias_fallback)?;
        let sm_mem_now = d_sm.mem(&arena.bias_fallback);
        ocl.launch_svdquant_prep(
            src_mem,
            sm_mem_now,
            arena.rot_tmp.mem,
            arena.act.mem,
            arena.dots.mem,
            cur_src_off as u32,
            cols as u32,
            cn as u32,
        )?;
        drop(d_sm);

        let mut tile = (ocl.budget.max(row_pair) / row_pair).min(rows).max(1);
        if ocl.dpas_available() && cn >= 64 && rows.is_multiple_of(16) && tile >= 16 {
            tile = tile / 16 * 16;
        }
        for base in (0..rows).step_by(tile) {
            let n = (rows - base).min(tile);
            let q_off = (base * w_row_bytes) as u64;
            let s_off = (base * s_row_bytes) as u64;
            let dq = ocl.ensure_raw_range(
                c,
                &qname,
                RawTensorKeyRange { file_offset: q_file_off + q_off, tensor_offset: q_off, len: n * w_row_bytes },
                &mut arena.fallback,
            )?;
            let ds = ocl.ensure_raw_range(
                c,
                &sname,
                RawTensorKeyRange { file_offset: s_file_off + s_off, tensor_offset: s_off, len: n * s_row_bytes },
                &mut arena.bias_fallback,
            )?;
            let q_mem = dq.mem(&arena.fallback);
            let s_mem = ds.mem(&arena.bias_fallback);
            ocl.launch_svdquant_w4a8(
                q_mem,
                s_mem,
                arena.act.mem,
                arena.dots.mem,
                dst_mem,
                cur_dst_off as u32,
                n as u32,
                cols as u32,
                cn as u32,
                rows as u32,
                base as u32,
                false,
            )?;
        }

        if let Some(rank) = lora_rank {
            let m_smooth = arena.rot_tmp.mem;
            run_bf16_lora_pair(c, ocl, arena, &ldname, &luname, rank, cols, rows, m_smooth, 0, dst_mem, cur_dst_off, cn, 1.0)?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_gpu_lora(
    gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    prefix: &str,
    src_mem: ClMem,
    src_off: usize,
    cols: usize,
    dst_mem: ClMem,
    dst_off: usize,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    let Some(stack) = gpu_lora else {
        return Ok(());
    };
    for adapter in &mut stack.adapters {
        let Some(t) = adapter.targets.get(prefix).cloned() else {
            continue;
        };
        if t.input != cols || t.output != rows {
            return Err(bad());
        }
        run_bf16_lora_pair(
            &mut adapter.ckpt,
            ocl,
            arena,
            &t.a_key,
            &t.b_key,
            t.rank,
            cols,
            rows,
            src_mem,
            src_off,
            dst_mem,
            dst_off,
            tokens,
            t.scale,
        )?;
        stack.calls += 1;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_linear(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    prefix: &str,
    has_bias: bool,
    src_mem: ClMem,
    src_off: usize,
    cols: usize,
    dst_mem: ClMem,
    dst_off: usize,
    rows: usize,
    tokens: usize,
    packed_count: &mut usize,
    gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
) -> Result<(), Error> {
    if c.tensors().contains_key(&format!("{prefix}.comfy_quant")) {
        if has_bias {
            return Err(Error::Unsupported);
        }
        let p = PackedLinear::open(c, prefix)?;
        if p.layout.cols != cols || p.layout.rows != rows {
            return Err(bad());
        }
        *packed_count += 1;
        run_packed(c, ocl, arena, &p, src_mem, src_off, dst_mem, dst_off, tokens)?;
    } else if c.tensors().contains_key(&format!("{prefix}.q_weight")) {
        if has_bias {
            return Err(Error::Unsupported);
        }
        *packed_count += 1;
        run_svdquant(c, ocl, arena, prefix, src_mem, src_off, cols, dst_mem, dst_off, rows, tokens)?;
    } else {
        run_dense(c, ocl, arena, prefix, has_bias, src_mem, src_off, cols, dst_mem, dst_off, rows, tokens)?;
    }
    apply_gpu_lora(gpu_lora, ocl, arena, prefix, src_mem, src_off, cols, dst_mem, dst_off, rows, tokens)
}

#[allow(clippy::too_many_arguments)]
fn apply_ffn_lora(
    bank: Option<&crate::lora::FfnBank>,
    target: &str,
    src: &ClBuffer,
    src_byte_off: usize,
    dst: &ClBuffer,
    dst_byte_off: usize,
    input: usize,
    output: usize,
    tokens: usize,
) -> Result<(), Error> {
    let Some(bank) = bank.filter(|b| b.get(target).is_some()) else {
        return Ok(());
    };
    bank.scratch_admit(input, output, tokens)?;
    let mut x = vec![0f32; input.checked_mul(tokens).ok_or(Error::Budget)?];
    let mut y = vec![0f32; output.checked_mul(tokens).ok_or(Error::Budget)?];
    src.read_sync_at(src_byte_off, &mut x)?;
    dst.read_sync_at(dst_byte_off, &mut y)?;
    bank.apply(target, &x, &mut y)?;
    dst.write_sync_at(dst_byte_off, &y)
}

/// Host bridge only: attention/residual stay on OpenCL. A failed chunk aborts the
/// complete denoiser step, so partially written activations are never published.
fn apply_routed_ffn(
    c: &mut Checkpoint,
    bank: &mut crate::h3_moe::Bank,
    layer: usize,
    norm: &ClBuffer,
    tokens: usize,
    ocl: &mut OpenCl,
) -> Result<(), Error> {
    let chunk = bank.chunk_tokens();
    if chunk == 0 || tokens == 0 {
        return Err(Error::Budget);
    }
    let bytes = tokens.checked_mul(H).and_then(|n| n.checked_mul(4)).ok_or(Error::Budget)?;
    if bytes > norm.cap {
        return Err(Error::Budget);
    }
    for start in (0..tokens).step_by(chunk) {
        let n = chunk.min(tokens - start);
        let offset = start.checked_mul(H).and_then(|n| n.checked_mul(4)).ok_or(Error::Budget)?;
        let mut input = vec![0f32; n * H];
        norm.read_sync_at(offset, &mut input)?;
        let result = if bank.gpu_projections() {
            bank.execute_with_backend(c, layer, &input, Some(ocl))?
        } else {
            bank.execute(c, layer, &input)?
        };
        if result.values.len() != input.len() {
            return Err(Error::Invalid("routed FFN output shape"));
        }
        norm.write_sync_at(offset, &result.values)?;
    }
    Ok(())
}

/// Numerical probe of the exact inference bridge, no attention or media decode.
pub fn qualify_routed_ffn_bridge(
    c: &mut Checkpoint,
    bank: &mut crate::h3_moe::Bank,
    ocl: &mut OpenCl,
    layer: usize,
    input: &[f32],
) -> Result<Vec<f32>, Error> {
    if input.is_empty() || input.len() % H != 0 || input.len() / H > 256 {
        return Err(Error::Budget);
    }
    let mut buffer = ocl.new_buf();
    buffer.ensure(input.len().checked_mul(4).ok_or(Error::Budget)?)?;
    buffer.write_sync(input)?;
    apply_routed_ffn(c, bank, layer, &buffer, input.len() / H, ocl)?;
    let mut output = vec![0.; input.len()];
    buffer.read_sync(&mut output)?;
    Ok(output)
}

fn run_transformer_block(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    g: Geometry,
    prefix: &str,
    qkv_name: &str,
    out_name: &str,
    fc1_name: &str,
    fc2_name: &str,
    tokens: usize,
    sink_tokens: usize,
    packed_count: &mut usize,
    h5: Option<&std::collections::BTreeMap<String, crate::h5_loader::Adapter>>,
    lora: Option<&crate::lora::FfnBank>,
    moe: Option<&mut crate::h3_moe::Bank>,
    mut gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
) -> Result<(), Error> {
    let h = g.hidden;
    let inner = g.heads * g.head_dim;
    let row3 = 3 * inner;

    let (m_hidden, m_norm, m_proj, m_mid, m_mod, m_rows, m_cs) = (
        arena.hidden.mem,
        arena.norm.mem,
        arena.proj.mem,
        arena.mid.mem,
        arena.modulation.mem,
        arena.rows.mem,
        arena.cos_sin.mem,
    );

    let d_n1 = ocl.ensure_checkpoint_f32(c, &format!("{prefix}.norm1.weight"), h, &mut arena.norm_slots[0])?;
    let m_n1 = d_n1.mem(&arena.norm_slots[0]);
    ocl.launch_rmsnorm_modulate(m_hidden, m_norm, m_n1, m_mod, m_rows, 0, 0, h as u32, 0, 1, 1e-5, tokens as u32)?;
    drop(d_n1);
    ocl.capture_tensor_samples(prefix, qkv_name, &arena.norm, 0, tokens, h)?;

    run_linear(
        c,
        ocl,
        arena,
        &format!("{prefix}.{qkv_name}"),
        false,
        m_norm,
        0,
        h,
        m_proj,
        0,
        row3,
        tokens,
        packed_count,
        gpu_lora.as_deref_mut(),
    )?;

    let d_qn =
        ocl.ensure_checkpoint_f32(c, &format!("{prefix}.attn.q_norm.weight"), g.head_dim, &mut arena.norm_slots[2])?;
    let d_kn =
        ocl.ensure_checkpoint_f32(c, &format!("{prefix}.attn.k_norm.weight"), g.head_dim, &mut arena.norm_slots[3])?;
    let (m_qn, m_kn) = (d_qn.mem(&arena.norm_slots[2]), d_kn.mem(&arena.norm_slots[3]));
    ocl.launch_qk_norm_rope(
        m_proj,
        m_qn,
        m_kn,
        m_cs,
        g.heads as u32,
        g.head_dim as u32,
        g.rope_pairs as u32,
        1e-5,
        tokens as u32,
    )?;
    drop((d_qn, d_kn));

    let attn_scale = (g.head_dim as f64).sqrt().recip() as f32;
    if ocl.fast_attention {
        let n_blocks = tokens.div_ceil(16);
        let k_mean_elems = g.heads.checked_mul(n_blocks).and_then(|v| v.checked_mul(g.head_dim));
        let k_rad_elems = g.heads.checked_mul(n_blocks);
        // Keep boundary DiT layers (blocks 0..2 and 48..50) dense for global layout & facial/eye fidelity.
        let dense_boundary = prefix.starts_with("blocks.")
            && prefix
                .strip_prefix("blocks.")
                .and_then(|s| s.parse::<usize>().ok())
                .is_some_and(|l| l < 2 || l >= 48);
        if let (Some(tau), Some(elems), Some(rad_elems)) = (ocl.sparse_attn_tau, k_mean_elems, k_rad_elems) {
            if !dense_boundary
                && g.head_dim == 128
                && tokens >= 256
                && elems <= arena.dots_cap_elems
                && rad_elems * 4 <= arena.rot_tmp.cap
            {
                ocl.launch_k_block_mean(
                    m_proj,
                    arena.dots.mem,
                    arena.rot_tmp.mem,
                    tokens as u32,
                    g.heads as u32,
                    128,
                )?;
                ocl.launch_mh_attention_sparse(
                    m_proj,
                    arena.dots.mem,
                    arena.rot_tmp.mem,
                    m_mid,
                    tokens as u32,
                    g.heads as u32,
                    attn_scale,
                    sink_tokens.min(tokens) as u32,
                    tau,
                )?;
            } else {
                ocl.launch_mh_attention_flash(m_proj, m_mid, tokens as u32, g.heads as u32, g.head_dim as u32, attn_scale)?;
            }
        } else {
            ocl.launch_mh_attention_flash(m_proj, m_mid, tokens as u32, g.heads as u32, g.head_dim as u32, attn_scale)?;
        }
    } else {
        ocl.launch_mh_attention_f64(m_proj, m_mid, tokens as u32, g.heads as u32, g.head_dim as u32, attn_scale)?;
    }
    ocl.capture_tensor_samples(prefix, out_name, &arena.mid, 0, tokens, inner)?;

    run_linear(
        c,
        ocl,
        arena,
        &format!("{prefix}.{out_name}"),
        false,
        m_mid,
        0,
        inner,
        m_norm,
        0,
        h,
        tokens,
        packed_count,
        gpu_lora.as_deref_mut(),
    )?;
    ocl.launch_gated_add(m_hidden, m_norm, m_mod, m_rows, h as u32, 2, tokens as u32)?;

    let d_n2 = ocl.ensure_checkpoint_f32(c, &format!("{prefix}.norm2.weight"), h, &mut arena.norm_slots[1])?;
    let m_n2 = d_n2.mem(&arena.norm_slots[1]);
    ocl.launch_rmsnorm_modulate(m_hidden, m_norm, m_n2, m_mod, m_rows, 0, 0, h as u32, 3, 1, 1e-5, tokens as u32)?;
    drop(d_n2);
    ocl.capture_tensor_samples(prefix, fc1_name, &arena.norm, 0, tokens, h)?;

    if let Some(bank) = moe {
        if let Some(layer) = bank.layer_for(prefix) {
            if h != H || g.ffn != FFN {
                return Err(Error::Unsupported);
            }
            apply_routed_ffn(c, bank, layer, &arena.norm, tokens, ocl)?;
            ocl.launch_gated_add(m_hidden, m_norm, m_mod, m_rows, h as u32, 5, tokens as u32)?;
            return Ok(());
        }
    }
    let ffn_chunk = arena.ffn_chunk_tokens.min(tokens).max(1);
    for tok_off in (0..tokens).step_by(ffn_chunk) {
        let n_tok = (tokens - tok_off).min(ffn_chunk);
        let tok_elems = tok_off.checked_mul(h).ok_or(Error::Budget)?;
        let tok_bytes = tok_elems.checked_mul(4).ok_or(Error::Budget)?;
        let mut dummy_packed = 0usize;
        let pc1 = if tok_off == 0 { &mut *packed_count } else { &mut dummy_packed };
        run_linear(
            c,
            ocl,
            arena,
            &format!("{prefix}.{fc1_name}"),
            false,
            m_norm,
            tok_elems,
            h,
            m_proj,
            0,
            2 * g.ffn,
            n_tok,
            pc1,
            gpu_lora.as_deref_mut(),
        )?;
        if lora.is_some_and(|b| !b.is_empty()) {
            apply_ffn_lora(
                lora,
                &format!("{prefix}.{fc1_name}"),
                &arena.norm,
                tok_bytes,
                &arena.proj,
                0,
                h,
                2 * g.ffn,
                n_tok,
            )?;
        }
        ocl.launch_swiglu(m_proj, m_mid, g.ffn as u32, n_tok as u32)?;
        if tok_off == 0 || (tok_off <= tokens / 2 && tok_off + ffn_chunk > tokens / 2) {
            ocl.capture_tensor_samples(prefix, fc2_name, &arena.mid, 0, n_tok, g.ffn)?;
        }
        let pc2 = if tok_off == 0 { &mut *packed_count } else { &mut dummy_packed };
        run_linear(
            c,
            ocl,
            arena,
            &format!("{prefix}.{fc2_name}"),
            false,
            m_mid,
            0,
            g.ffn,
            m_norm,
            tok_elems,
            h,
            n_tok,
            pc2,
            gpu_lora.as_deref_mut(),
        )?;
        if lora.is_some_and(|b| !b.is_empty()) {
            apply_ffn_lora(
                lora,
                &format!("{prefix}.{fc2_name}"),
                &arena.mid,
                0,
                &arena.norm,
                tok_bytes,
                g.ffn,
                h,
                n_tok,
            )?;
        }
    }
    if let Some(adapter) = h5.and_then(|a| a.get(prefix)) {
        let mut host = vec![0.0f32; tokens.checked_mul(h).ok_or(Error::Budget)?];
        arena.norm.read_sync(&mut host)?;
        adapter.apply(&mut host)?;
        arena.norm.write_sync(&host)?;
    }
    ocl.launch_gated_add(m_hidden, m_norm, m_mod, m_rows, h as u32, 5, tokens as u32)?;
    Ok(())
}

fn refine_device(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    context: &[f32],
    packed_count: &mut usize,
    mut gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
) -> Result<(), Error> {
    let tokens = context.len() / 5120;
    let byte_len = context.len() * 4;
    if byte_len > arena.proj.cap {
        return Err(Error::Budget);
    }
    arena.proj.write_sync(context)?;
    let (p_in, p_hid) = (arena.proj.mem, arena.hidden.mem);
    run_linear(c, ocl, arena, "condition_proj", true, p_in, 0, 5120, p_hid, 0, H, tokens, packed_count, gpu_lora.as_deref_mut())?;

    let mut m = vec![0f32; 6 * H];
    m[2 * H..3 * H].fill(1.0);
    m[5 * H..].fill(1.0);
    arena.modulation.write_sync(&m)?;
    let rows = vec![0u32; tokens];
    arena.rows.write_sync(&rows)?;

    let mut g = Geometry::h3();
    g.rope_pairs = 0;
    let mut i = 0usize;
    while c.tensors().contains_key(&format!("token_refiner.blocks.{i}.norm1.weight")) {
        if i >= 16 {
            return Err(bad());
        }
        run_transformer_block(
            c,
            ocl,
            arena,
            g,
            &format!("token_refiner.blocks.{i}"),
            "attn.qkv_proj",
            "attn.out_proj",
            "mlp.fc1",
            "mlp.fc2",
            tokens,
            tokens,
            packed_count,
            None,
            None,
            None,
            gpu_lora.as_deref_mut(),
        )?;
        i += 1;
    }
    if i != 2 {
        return Err(bad());
    }
    let d_fw = ocl.ensure_checkpoint_f32(c, "token_refiner.final_norm.weight", H, &mut arena.fallback)?;
    let m_fw = d_fw.mem(&arena.fallback);
    let m_dummy = ocl.dummy_mem();
    ocl.launch_rmsnorm_modulate(
        arena.hidden.mem,
        arena.hidden.mem,
        m_fw,
        m_dummy,
        m_dummy,
        0,
        0,
        H as u32,
        0,
        0,
        1e-5,
        tokens as u32,
    )?;
    ocl.finish()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_final_head(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut DeviceArena,
    table: &[f32],
    grid: usize,
    t_dim: usize,
    src_tok_off: usize,
    n_tok: usize,
    _total_tokens: usize,
    t_val: f32,
    head_name: &str,
    feat: usize,
    wts: &[f32],
    packed_projections: &mut usize,
) -> Result<Vec<f32>, Error> {
    if n_tok == 0 {
        return Ok(Vec::new());
    }
    let pos = t_val * (grid - 1) as f32;
    let lo = (pos.floor() as usize).min(grid - 2);
    let f = pos - lo as f32;
    let mut hc = Vec::with_capacity(t_dim);
    for j in 0..t_dim {
        let a = table[lo * t_dim + j];
        hc.push(a + f * (table[(lo + 1) * t_dim + j] - a));
    }
    arena.coords.write_sync(&hc)?;
    let (m_coords, m_mod, m_hid, m_norm, m_proj) =
        (arena.coords.mem, arena.modulation.mem, arena.hidden.mem, arena.norm.mem, arena.proj.mem);
    run_linear(
        c,
        ocl,
        arena,
        "final_layer.adaln_proj.linear",
        true,
        m_coords,
        0,
        t_dim,
        m_mod,
        0,
        2 * H,
        1,
        packed_projections,
        None,
    )?;
    let d_fn = ocl.ensure_checkpoint_f32(c, "final_layer.norm.weight", H, &mut arena.final_norm_slot)?;
    let m_fn = d_fn.mem(&arena.final_norm_slot);
    let m_dummy = ocl.dummy_mem();
    ocl.launch_rmsnorm_modulate(
        m_hid,
        m_norm,
        m_fn,
        m_mod,
        m_dummy,
        (src_tok_off * H) as u32,
        0,
        H as u32,
        0,
        2,
        1e-5,
        n_tok as u32,
    )?;
    drop(d_fn);

    let pname = format!("final_layer.{head_name}");
    let info = c.tensors().get(&format!("{pname}.weight")).ok_or(Error::Missing)?;
    let out_dim = info.shape.first().copied().ok_or_else(bad)?;
    if !out_dim.is_multiple_of(feat)
        || wts.len() != out_dim / feat
        || n_tok.checked_mul(out_dim).and_then(|v| v.checked_mul(4)).is_none_or(|b| b > arena.proj.cap)
    {
        return Err(bad());
    }
    run_linear(c, ocl, arena, &pname, true, m_norm, 0, H, m_proj, 0, out_dim, n_tok, packed_projections, None)?;
    let mut host_y = vec![0f32; n_tok * out_dim];
    ocl.read_buffer(&arena.proj, &mut host_y)?;
    if host_y.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("non-finite OpenCL final_head output"));
    }
    Ok(crate::pdd::combine(&host_y, feat, wts)?.into_iter().map(|v| -v).collect())
}

/// Refines text conditioning context completely on OpenCL device using cached weights/kernels.
pub fn refine_context(c: &mut Checkpoint, context: &[f32], ocl: &mut OpenCl) -> Result<(Vec<f32>, usize), Error> {
    refine_context_with_lora(c, context, ocl, None)
}

pub fn refine_context_with_lora(
    c: &mut Checkpoint,
    context: &[f32],
    ocl: &mut OpenCl,
    gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
) -> Result<(Vec<f32>, usize), Error> {
    if context.is_empty() || !context.len().is_multiple_of(5120) || context.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let tokens = context.len() / 5120;
    let mut arena = DeviceArena::new(ocl, tokens)?;
    let mut packed_count = 0usize;
    let res = (|| {
        refine_device(c, ocl, &mut arena, context, &mut packed_count, gpu_lora)?;
        let mut hidden = vec![0f32; tokens * H];
        ocl.read_buffer(&arena.hidden, &mut hidden)?;
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite OpenCL refined context"));
        }
        Ok((hidden, packed_count))
    })();
    ocl.set_arena_bytes(0);
    res
}

/// Full-GPU OpenCL H3/TriPRISM denoiser execution matching `h3_denoiser::forward_with_backend`.
pub fn forward(
    c: &mut Checkpoint,
    i: Input<'_>,
    ocl: &mut OpenCl,
    on_block: impl FnMut(usize),
) -> Result<Output, Error> {
    forward_with_h5(c, i, ocl, on_block, None)
}

/// Opt-in H5 candidate; baseline path remains unchanged.
pub fn forward_with_h5(
    c: &mut Checkpoint,
    i: Input<'_>,
    ocl: &mut OpenCl,
    on_block: impl FnMut(usize),
    h5: Option<&std::collections::BTreeMap<String, crate::h5_loader::Adapter>>,
) -> Result<Output, Error> {
    forward_with_adapters(c, i, ocl, on_block, h5, None)
}
pub fn forward_with_adapters(
    c: &mut Checkpoint,
    i: Input<'_>,
    ocl: &mut OpenCl,
    on_block: impl FnMut(usize),
    h5: Option<&std::collections::BTreeMap<String, crate::h5_loader::Adapter>>,
    lora: Option<&crate::lora::FfnBank>,
) -> Result<Output, Error> {
    forward_with_moe(c, i, ocl, on_block, h5, lora, None)
}
pub fn forward_with_moe(
    c: &mut Checkpoint,
    i: Input<'_>,
    ocl: &mut OpenCl,
    on_block: impl FnMut(usize),
    h5: Option<&std::collections::BTreeMap<String, crate::h5_loader::Adapter>>,
    lora: Option<&crate::lora::FfnBank>,
    moe: Option<&mut crate::h3_moe::Bank>,
) -> Result<Output, Error> {
    forward_with_moe_and_lora(c, i, ocl, on_block, h5, lora, moe, None)
}
#[allow(clippy::too_many_arguments)]
pub fn forward_with_moe_and_lora(
    c: &mut Checkpoint,
    i: Input<'_>,
    ocl: &mut OpenCl,
    on_block: impl FnMut(usize),
    h5: Option<&std::collections::BTreeMap<String, crate::h5_loader::Adapter>>,
    lora: Option<&crate::lora::FfnBank>,
    mut moe: Option<&mut crate::h3_moe::Bank>,
    mut gpu_lora: Option<&mut crate::lora::GpuLoraStack>,
) -> Result<Output, Error> {
    if let Some(bank) = moe.as_deref() {
        if i.max_blocks != 50 {
            return Err(Error::Unsupported);
        }
        let empty_h5 = Default::default();
        let empty_lora = Default::default();
        bank.compatible(c, h5.unwrap_or(&empty_h5), lora.unwrap_or(&empty_lora))?;
    }
    if lora.is_some_and(|b| !b.is_empty()) && i.max_blocks != 50 {
        return Err(Error::Unsupported);
    }
    let s = i.video_shape;
    if s[0] != 24
        || s.contains(&0)
        || !s[2].is_multiple_of(2)
        || !s[3].is_multiple_of(2)
        || product(&s)? != i.video.len()
        || i.context.is_empty()
        || !i.context.len().is_multiple_of(5120)
        || i.audio_frames.checked_mul(64) != Some(i.audio.len())
        || [i.video_t, i.audio_t].iter().any(|t| !t.is_finite() || !(0. ..=1.).contains(t))
        || i.max_blocks == 0
        || i.max_blocks > 50
    {
        return Err(bad());
    }
    let ref_count = ref_tokens(i.refs)?;
    let refs_hw: Vec<(usize, usize, Option<usize>)> = i.refs.iter().map(|r| (r.h, r.w, r.frame_index)).collect();
    let text = i.context.len() / 5120;
    let video_tokens = i.video.len() / 96;
    let audio_tokens = i.audio.len() / 32;
    let tokens = text
        .checked_add(ref_count)
        .and_then(|x| x.checked_add(video_tokens))
        .and_then(|x| x.checked_add(audio_tokens))
        .ok_or(Error::Budget)?;
    let _ = crate::phase_memory::dit_arena_bytes(tokens)?;
    if let Some(b) = lora.filter(|b| !b.is_empty()) {
        b.scratch_admit(H, 2 * FFN, tokens)?;
    }
    let has_audio = c.tensors().contains_key("audio_patch_proj.weight");
    if audio_tokens > 0 && !has_audio {
        return Err(bad());
    }
    let use_audio = audio_tokens > 0;

    let mut arena = DeviceArena::new(ocl, tokens)?;
    let arena_bytes =
        arena.hidden.cap + arena.norm.cap + arena.proj.cap + arena.mid.cap + arena.rot_tmp.cap + arena.act.cap;

    let mut on_block = on_block;
    let res = (|| {
        let mut packed_projections = 0usize;
        let refine_start = Instant::now();

        if let Some(pre) = i.pre_refined {
            if pre.len() != text * H || pre.iter().any(|v| !v.is_finite()) {
                return Err(bad());
            }
            arena.hidden.write_sync(pre)?;
        } else {
            refine_device(c, ocl, &mut arena, i.context, &mut packed_projections, gpu_lora.as_deref_mut())?;
        }

        if ref_count > 0 {
            let rp = ref_patch_rows(i.refs, i.ref_seed)?;
            arena.proj.write_sync(&rp)?;
            let (m_src, m_dst) = (arena.proj.mem, arena.hidden.mem);
            run_linear(
                c,
                ocl,
                &mut arena,
                "video_patch_proj",
                true,
                m_src,
                0,
                96,
                m_dst,
                text * H,
                H,
                ref_count,
                &mut packed_projections,
                None,
            )?;
            ocl.finish()?;
        }
        if use_audio {
            let ap = audio_pack(i.audio, i.audio_frames, false)?;
            arena.proj.write_sync(&ap)?;
            let (m_src, m_dst) = (arena.proj.mem, arena.hidden.mem);
            run_linear(
                c,
                ocl,
                &mut arena,
                "audio_patch_proj",
                true,
                m_src,
                0,
                32,
                m_dst,
                (text + ref_count) * H,
                H,
                audio_tokens,
                &mut packed_projections,
                None,
            )?;
            ocl.finish()?;
        }
        let vp = patchify(i.video, s, false)?;
        arena.proj.write_sync(&vp)?;
        let (m_src, m_dst) = (arena.proj.mem, arena.hidden.mem);
        run_linear(
            c,
            ocl,
            &mut arena,
            "video_patch_proj",
            true,
            m_src,
            0,
            96,
            m_dst,
            (text + ref_count + audio_tokens) * H,
            H,
            video_tokens,
            &mut packed_projections,
            None,
        )?;
        let refine_s = refine_start.elapsed().as_secs_f64();

        let freq = c.read_f32("rope.inv_freq", 4096)?;
        if freq.len() != 16 {
            return Err(bad());
        }
        let g = Geometry::h3();
        let mut cos_sin = Vec::with_capacity(tokens * g.rope_pairs * 2);
        for pos in positions_for_refs(text, &refs_hw, s, i.audio_frames) {
            let base = cos_sin.len();
            cos_sin.resize(base + g.rope_pairs * 2, 0.0);
            for (ax, &p) in pos.iter().enumerate() {
                for (k, &f) in freq.iter().enumerate() {
                    let ang = p as f32 * f;
                    let (sn, cs) = ang.sin_cos();
                    let idx = ax * 16 + k;
                    cos_sin[base + idx] = cs;
                    cos_sin[base + g.rope_pairs + idx] = sn;
                }
            }
        }
        // adaLN timesteps: video, audio, then the reference pin (only with references); mod row = timestep * 3 + tag
        let mut times = vec![i.video_t, i.audio_t];
        if ref_count > 0 {
            times.push(i.video_t.max(REF_NOISE_AUG));
        }
        let rows: Vec<u32> = (0..tokens)
            .map(|t| {
                if t < text {
                    1
                } else if t < text + ref_count {
                    6
                } else if t < text + ref_count + audio_tokens {
                    5
                } else {
                    0
                }
            })
            .collect();
        arena.cos_sin.write_sync(&cos_sin)?;
        arena.rows.write_sync(&rows)?;

        let table_info = c.tensors().get("adaln_t_table").ok_or(Error::Missing)?;
        let [grid, t_dim] = table_info.shape.as_slice() else {
            return Err(bad());
        };
        let (grid, t_dim) = (*grid, *t_dim);
        if grid < 2 || !matches!(t_dim, 8 | 16) {
            return Err(bad());
        }
        let table = c.read_f32("adaln_t_table", 1024 * 1024)?;
        if table.len() != grid * t_dim {
            return Err(bad());
        }
        let interp = |t: f32, out: &mut Vec<f32>| {
            let pos = t * (grid - 1) as f32;
            let lo = (pos.floor() as usize).min(grid - 2);
            let f = pos - lo as f32;
            for j in 0..t_dim {
                let a = table[lo * t_dim + j];
                out.push(a + f * (table[(lo + 1) * t_dim + j] - a));
            }
        };
        let mut coords = Vec::with_capacity(times.len() * t_dim);
        for &t in &times {
            interp(t, &mut coords);
        }
        arena.coords.write_sync(&coords)?;

        if let Some(cap) = ocl.activation_capture.as_mut() {
            cap.cur_group = format!("vsig{:.3}_asig{:.3}", 1.0 - i.video_t, 1.0 - i.audio_t);
        }
        let blocks_start = Instant::now();
        c.begin_layer_prefetch(i.max_blocks)?;
        for layer in 0..i.max_blocks {
            c.activate_layer(layer)?;
            let prefix = format!("blocks.{layer}");
            if c.tensors().contains_key(&format!("{prefix}.attn.to_gate_compress.weight")) {
                return Err(Error::Unsupported);
            }
            let (m_coords, m_mod) = (arena.coords.mem, arena.modulation.mem);
            run_linear(
                c,
                ocl,
                &mut arena,
                &format!("{prefix}.adaln_proj.linear"),
                true,
                m_coords,
                0,
                t_dim,
                m_mod,
                0,
                18 * H,
                times.len(),
                &mut packed_projections,
                None,
            )?;
            run_transformer_block(
                c,
                ocl,
                &mut arena,
                g,
                &prefix,
                "attn.qkv_proj",
                "attn.out_proj",
                "mlp.fc1",
                "mlp.fc2",
                tokens,
                text + ref_count + audio_tokens + 16,
                &mut packed_projections,
                h5,
                lora,
                moe.as_deref_mut(),
                gpu_lora.as_deref_mut(),
            )?;
            on_block(layer + 1);
        }
        c.end_layer_prefetch();
        let blocks_s = blocks_start.elapsed().as_secs_f64();

        let head_start = Instant::now();
        let weights = match Pdd::from_checkpoint(c)? {
            Some(p) => {
                if let Some(next) = i.next_sigma {
                    p.coefficients(1.0 - i.video_t, next)?
                } else {
                    let mut w = vec![0.0; p.grid().len() - 1];
                    if i.head >= w.len() {
                        return Err(bad());
                    }
                    w[0] = 1.0;
                    w[i.head] = 1.0;
                    w
                }
            }
            None => {
                if i.head != 0 {
                    return Err(bad());
                }
                vec![1.0]
            }
        };

        let video_raw = run_final_head(
            c,
            ocl,
            &mut arena,
            &table,
            grid,
            t_dim,
            text + ref_count + audio_tokens,
            video_tokens,
            tokens,
            i.video_t,
            "video_out",
            96,
            &weights,
            &mut packed_projections,
        )?;
        let video = patchify(&video_raw, s, true)?;
        let audio_raw = if audio_tokens > 0 {
            run_final_head(
                c,
                ocl,
                &mut arena,
                &table,
                grid,
                t_dim,
                text + ref_count,
                audio_tokens,
                tokens,
                i.audio_t,
                "audio_out",
                32,
                &[1.0],
                &mut packed_projections,
            )?
        } else {
            Vec::new()
        };
        let audio = audio_pack(&audio_raw, i.audio_frames, true)?;
        let head_s = head_start.elapsed().as_secs_f64();

        Ok(Output {
            video,
            audio,
            blocks: i.max_blocks,
            tokens,
            scratch_bytes: arena_bytes,
            complete: i.max_blocks == 50,
            timing: StageTiming { refine_s, blocks_s, head_s, packed_projections },
        })
    })();

    c.end_layer_prefetch();
    ocl.set_arena_bytes(0);
    res
}

struct VaeGpuArena {
    hidden: ClBuffer,
    norm: ClBuffer,
    proj: ClBuffer,
    qkv: ClBuffer,
    mid: ClBuffer,
    rot_tmp: ClBuffer,
    act: ClBuffer,
    act_scale: ClBuffer,
    ones: ClBuffer,
    rows: ClBuffer,
    cos_sin: ClBuffer,
    w_fallback: ClBuffer,
    s_fallback: ClBuffer,
    b_fallback: ClBuffer,
}

impl VaeGpuArena {
    fn new(ocl: &OpenCl) -> Self {
        Self {
            hidden: ocl.new_buf(),
            norm: ocl.new_buf(),
            proj: ocl.new_buf(),
            qkv: ocl.new_buf(),
            mid: ocl.new_buf(),
            rot_tmp: ocl.new_buf(),
            act: ocl.new_buf(),
            act_scale: ocl.new_buf(),
            ones: ocl.new_ro_buf(),
            rows: ocl.new_ro_buf(),
            cos_sin: ocl.new_ro_buf(),
            w_fallback: ocl.new_ro_buf(),
            s_fallback: ocl.new_ro_buf(),
            b_fallback: ocl.new_ro_buf(),
        }
    }
    fn total_bytes(&self) -> usize {
        self.hidden.cap
            + self.norm.cap
            + self.proj.cap
            + self.qkv.cap
            + self.mid.cap
            + self.rot_tmp.cap
            + self.act.cap
            + self.act_scale.cap
            + self.ones.cap
            + self.rows.cap
            + self.cos_sin.cap
    }
    fn ensure_tokens(&mut self, ocl: &mut OpenCl, tokens: usize) -> Result<(), Error> {
        let prev_rows_cap = self.rows.cap;
        let ones_empty = self.ones.cap == 0;
        self.hidden.ensure(tokens.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.norm.ensure(tokens.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.proj.ensure(tokens.checked_mul(2 * VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.qkv.ensure(tokens.checked_mul(3 * VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.mid.ensure(tokens.checked_mul(VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.rot_tmp.ensure(tokens.checked_mul(VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.act.ensure(tokens.checked_mul(VAE_FFN).ok_or(Error::Budget)?)?;
        self.act_scale.ensure(tokens.checked_mul(4).ok_or(Error::Budget)?)?;
        self.ones.ensure(VAE_HEAD_DIM * 4)?;
        let rows_need = tokens.checked_mul(4).ok_or(Error::Budget)?;
        self.rows.ensure(rows_need)?;
        self.cos_sin.ensure(tokens.checked_mul(VAE_ROPE_PAIRS * 2 * 4).ok_or(Error::Budget)?)?;

        if ones_empty {
            self.ones.write_sync(&[1.0f32; VAE_HEAD_DIM])?;
        }
        if self.rows.cap > prev_rows_cap {
            self.rows.write_sync(&vec![0u32; self.rows.cap / 4])?;
        }

        let total = self.total_bytes();
        // Buffers grow monotonically over tiles, so the current capacity
        // may exceed the estimate for a smaller final window.
        if (total as u64) < crate::phase_memory::vae_arena_bytes(tokens)? {
            return Err(Error::Invalid("VAE arena accounting"));
        }
        ocl.set_arena_bytes(total);
        Ok(())
    }
    fn ensure_sol_tokens(&mut self, ocl: &mut OpenCl, slot_rows: usize, chunk_rows: usize) -> Result<(), Error> {
        let ones_empty = self.ones.cap == 0;
        let prev_rows_cap = self.rows.cap;
        self.hidden.ensure(slot_rows.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.cos_sin.ensure(slot_rows.checked_mul(VAE_ROPE_PAIRS * 2 * 4).ok_or(Error::Budget)?)?;
        self.norm.ensure(chunk_rows.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.proj.ensure(chunk_rows.checked_mul(2 * VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.qkv.ensure(chunk_rows.checked_mul(3 * VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        self.mid.ensure(chunk_rows.checked_mul(VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.rot_tmp.ensure(chunk_rows.checked_mul(VAE_FFN * 4).ok_or(Error::Budget)?)?;
        self.act.ensure(chunk_rows.checked_mul(VAE_FFN).ok_or(Error::Budget)?)?;
        self.act_scale.ensure(chunk_rows.checked_mul(4).ok_or(Error::Budget)?)?;
        self.ones.ensure(VAE_HEAD_DIM * 4)?;
        self.rows.ensure(chunk_rows.checked_mul(4).ok_or(Error::Budget)?)?;
        if ones_empty {
            self.ones.write_sync(&[1.0f32; VAE_HEAD_DIM])?;
        }
        if self.rows.cap > prev_rows_cap {
            self.rows.write_sync(&vec![0u32; self.rows.cap / 4])?;
        }
        ocl.set_arena_bytes(self.total_bytes());
        Ok(())
    }
}

/// Allocate the actual production arenas without model weights or generation.
/// Each is released before the next phase, and measured against its plan.
pub fn qualify_device_phases(
    ocl: &mut OpenCl,
    dit_tokens: usize,
    vae_tokens: usize,
    dit_plan: crate::phase_memory::DevicePhase,
    vae_plan: crate::phase_memory::DevicePhase,
) -> Result<(u64, u64), Error> {
    ocl.configure_phase_cache(dit_plan)?;
    let baseline = OpenCl::device_buffer_stats().0;
    let arena = DeviceArena::new(ocl, dit_tokens)?;
    let dit = (OpenCl::device_buffer_stats().0.checked_sub(baseline).ok_or(Error::Budget)?) as u64;
    if dit != crate::phase_memory::dit_arena_bytes(dit_tokens)? {
        return Err(bad());
    }
    drop(arena);
    ocl.set_arena_bytes(0);
    if OpenCl::device_buffer_stats().0 != baseline {
        return Err(bad());
    }
    ocl.configure_phase_cache(vae_plan)?;
    let mut arena = VaeGpuArena::new(ocl);
    arena.ensure_tokens(ocl, vae_tokens)?;
    let vae = (OpenCl::device_buffer_stats().0.checked_sub(baseline).ok_or(Error::Budget)?) as u64;
    if vae != crate::phase_memory::vae_arena_bytes(vae_tokens)? {
        return Err(bad());
    }
    drop(arena);
    ocl.set_arena_bytes(0);
    if OpenCl::device_buffer_stats().0 != baseline {
        return Err(bad());
    }
    Ok((dit, vae))
}

fn build_vae_cos_sin(shape: [usize; 3]) -> Vec<f32> {
    let [t, h, w] = shape;
    let patches = t * h * w;
    let tokens = patches + 5;
    let mut cos_sin = vec![0.0f32; tokens * VAE_ROPE_PAIRS * 2];
    let freq: [f32; 8] = std::array::from_fn(|k| 100f32.powf(-(k as f32) / 8.));
    for i in 0..patches {
        let coords = [
            2. * ((i / (h * w)) as f32 + 0.5) / t as f32 - 1.,
            2. * (((i / w) % h) as f32 + 0.5) / h as f32 - 1.,
            2. * ((i % w) as f32 + 0.5) / w as f32 - 1.,
        ];
        let base = i * VAE_ROPE_PAIRS * 2;
        for (axis, &v) in coords.iter().enumerate() {
            for (k, &f) in freq.iter().enumerate() {
                let (sn, cs) = (std::f32::consts::TAU * v * f).sin_cos();
                cos_sin[base + axis * 8 + k] = cs;
                cos_sin[base + VAE_ROPE_PAIRS + axis * 8 + k] = sn;
            }
        }
    }
    for reg in patches..tokens {
        let base = reg * VAE_ROPE_PAIRS * 2;
        cos_sin[base..base + VAE_ROPE_PAIRS].fill(1.0);
    }
    cos_sin
}

#[allow(clippy::too_many_arguments)]
fn run_w8_linear(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut VaeGpuArena,
    prefix: &str,
    src_mem: ClMem,
    cols: usize,
    dst_mem: ClMem,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    ocl.launch_convrot_quant(
        src_mem,
        arena.rot_tmp.mem,
        arena.act.mem,
        arena.act_scale.mem,
        0,
        cols as u32,
        tokens as u32,
    )?;
    let wname = format!("{prefix}.weight");
    let sname = format!("{prefix}.weight_scale");
    let bname = format!("{prefix}.bias");
    let d_ws = ocl.ensure_checkpoint_f32(c, &sname, rows, &mut arena.s_fallback)?;
    let d_bias = ocl.ensure_checkpoint_f32(c, &bname, rows, &mut arena.b_fallback)?;
    let total_bytes = rows.checked_mul(cols).ok_or(Error::Budget)?;
    if total_bytes <= ocl.budget {
        let d_w = ocl.ensure_checkpoint_bytes(c, &wname, &mut arena.w_fallback)?;
        let (m_w, m_s, m_b) = (d_w.mem(&arena.w_fallback), d_ws.mem(&arena.s_fallback), d_bias.mem(&arena.b_fallback));
        ocl.launch_w8_gemm(
            m_w,
            m_s,
            arena.act.mem,
            arena.act_scale.mem,
            m_b,
            dst_mem,
            rows as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            0,
            1,
        )?;
        return Ok(());
    }
    let tile_rows = (ocl.budget / cols).min(rows).max(1);
    let w_off = c.tensor_file_offset(&wname)?;
    for base in (0..rows).step_by(tile_rows) {
        let n = (rows - base).min(tile_rows);
        let tensor_off = (base * cols) as u64;
        let d_w = ocl.ensure_raw_range(
            c,
            &wname,
            RawTensorKeyRange { file_offset: w_off + tensor_off, tensor_offset: tensor_off, len: n * cols },
            &mut arena.w_fallback,
        )?;
        let (m_w, m_s, m_b) = (d_w.mem(&arena.w_fallback), d_ws.mem(&arena.s_fallback), d_bias.mem(&arena.b_fallback));
        ocl.launch_w8_gemm(
            m_w,
            m_s,
            arena.act.mem,
            arena.act_scale.mem,
            m_b,
            dst_mem,
            n as u32,
            cols as u32,
            tokens as u32,
            rows as u32,
            base as u32,
            1,
        )?;
    }
    Ok(())
}

fn run_36_blocks_and_head_opencl(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    arena: &mut VaeGpuArena,
    hidden: &[f32],
    shape: [usize; 3],
    proj_rows: usize,
) -> Result<Vec<f32>, Error> {
    let [t, h, w] = shape;
    if shape.contains(&0) || t > 7 || h > 32 || w > 32 {
        return Err(video_vae::bad());
    }
    let patches = t * h * w;
    let tokens = patches + 5;
    if hidden.len() != tokens * VAE_HIDDEN || hidden.iter().any(|v| !v.is_finite()) {
        return Err(video_vae::bad());
    }
    let cos_sin = build_vae_cos_sin(shape);
    arena.ensure_tokens(ocl, tokens)?;
    arena.hidden.write_sync(hidden)?;
    arena.cos_sin.write_sync(&cos_sin)?;

    let (m_hid, m_norm, m_proj, m_qkv, m_mid, m_ones, m_rows, m_cs, m_dummy) = (
        arena.hidden.mem,
        arena.norm.mem,
        arena.proj.mem,
        arena.qkv.mem,
        arena.mid.mem,
        arena.ones.mem,
        arena.rows.mem,
        arena.cos_sin.mem,
        ocl.dummy_mem(),
    );
    let scale = (VAE_HEAD_DIM as f64).sqrt().recip() as f32;
    let (block_prefix, vae_layers) = crate::video_vae::decoder_layout(c.tensors())?;
    for l in 0..vae_layers {
        let p = format!("{block_prefix}.{l}");
        let d_n1 = ocl.ensure_checkpoint_f32(c, &format!("{p}.norm1.weight"), VAE_HIDDEN, &mut arena.b_fallback)?;
        let m_n1 = d_n1.mem(&arena.b_fallback);
        ocl.launch_rmsnorm_modulate(
            m_hid,
            m_norm,
            m_n1,
            m_dummy,
            m_dummy,
            0,
            0,
            VAE_HIDDEN as u32,
            0,
            0,
            1e-5,
            tokens as u32,
        )?;
        drop(d_n1);

        run_w8_linear(c, ocl, arena, &format!("{p}.attn.to_qkv"), m_norm, VAE_HIDDEN, m_proj, 3 * VAE_HIDDEN, tokens)?;
        ocl.launch_video_qkv_reorder(m_proj, m_qkv, tokens as u32, VAE_HEADS as u32, VAE_HEAD_DIM as u32)?;
        ocl.launch_qk_norm_rope(
            m_qkv,
            m_ones,
            m_ones,
            m_cs,
            VAE_HEADS as u32,
            VAE_HEAD_DIM as u32,
            VAE_ROPE_PAIRS as u32,
            1e-5,
            tokens as u32,
        )?;
        if ocl.fast_attention {
            ocl.launch_mh_attention_flash(m_qkv, m_mid, tokens as u32, VAE_HEADS as u32, VAE_HEAD_DIM as u32, scale)?;
        } else {
            ocl.launch_mh_attention_f64(m_qkv, m_mid, tokens as u32, VAE_HEADS as u32, VAE_HEAD_DIM as u32, scale)?;
        }
        run_w8_linear(c, ocl, arena, &format!("{p}.attn.to_out"), m_mid, VAE_HIDDEN, m_proj, VAE_HIDDEN, tokens)?;
        let d_s1 = ocl.ensure_checkpoint_f32(c, &format!("{p}.scale1"), VAE_HIDDEN, &mut arena.b_fallback)?;
        let m_s1 = d_s1.mem(&arena.b_fallback);
        ocl.launch_gated_add(m_hid, m_proj, m_s1, m_rows, VAE_HIDDEN as u32, 0, tokens as u32)?;
        drop(d_s1);

        let d_n2 = ocl.ensure_checkpoint_f32(c, &format!("{p}.norm2.weight"), VAE_HIDDEN, &mut arena.b_fallback)?;
        let m_n2 = d_n2.mem(&arena.b_fallback);
        ocl.launch_rmsnorm_modulate(
            m_hid,
            m_norm,
            m_n2,
            m_dummy,
            m_dummy,
            0,
            0,
            VAE_HIDDEN as u32,
            0,
            0,
            1e-5,
            tokens as u32,
        )?;
        drop(d_n2);

        run_w8_linear(c, ocl, arena, &format!("{p}.ff.w1"), m_norm, VAE_HIDDEN, m_proj, 2 * VAE_FFN, tokens)?;
        ocl.launch_swiglu(m_proj, m_mid, VAE_FFN as u32, tokens as u32)?;
        run_w8_linear(c, ocl, arena, &format!("{p}.ff.w2"), m_mid, VAE_FFN, m_proj, VAE_HIDDEN, tokens)?;
        let d_s2 = ocl.ensure_checkpoint_f32(c, &format!("{p}.scale2"), VAE_HIDDEN, &mut arena.b_fallback)?;
        let m_s2 = d_s2.mem(&arena.b_fallback);
        ocl.launch_gated_add(m_hid, m_proj, m_s2, m_rows, VAE_HIDDEN as u32, 0, tokens as u32)?;
        drop(d_s2);
    }

    let d_nw = ocl.ensure_checkpoint_f32(c, "decoder.norm_out.weight", VAE_HIDDEN, &mut arena.b_fallback)?;
    let d_nb = ocl.ensure_checkpoint_f32(c, "decoder.norm_out.bias", VAE_HIDDEN, &mut arena.s_fallback)?;
    let (m_nw, m_nb) = (d_nw.mem(&arena.b_fallback), d_nb.mem(&arena.s_fallback));
    ocl.launch_layernorm(m_hid, m_norm, m_nw, m_nb, VAE_HIDDEN as u32, 1e-5, patches as u32)?;
    drop((d_nw, d_nb));

    let info = c.tensors().get("decoder.proj_out.weight").ok_or(Error::Missing)?;
    if info.shape != [proj_rows, VAE_HIDDEN] {
        return Err(video_vae::bad());
    }
    let (dtype_code, elem_bytes) = dense_dtype_code(&info.dtype)?;
    let d_pb = ocl.ensure_checkpoint_f32(c, "decoder.proj_out.bias", proj_rows, &mut arena.b_fallback)?;
    let row_bytes = VAE_HIDDEN * elem_bytes;
    let total_bytes = proj_rows * row_bytes;
    if total_bytes <= ocl.budget {
        let d_pw = ocl.ensure_checkpoint_bytes(c, "decoder.proj_out.weight", &mut arena.w_fallback)?;
        let (m_pw, m_pb) = (d_pw.mem(&arena.w_fallback), d_pb.mem(&arena.b_fallback));
        ocl.launch_dense_gemm(
            m_pw,
            m_norm,
            m_pb,
            m_proj,
            0,
            0,
            proj_rows as u32,
            VAE_HIDDEN as u32,
            patches as u32,
            dtype_code | 4,
            proj_rows as u32,
            0,
            1,
        )?;
    } else {
        let tile_rows = (ocl.budget / row_bytes).min(proj_rows).max(1);
        let w_off = c.tensor_file_offset("decoder.proj_out.weight")?;
        for base in (0..proj_rows).step_by(tile_rows) {
            let n = (proj_rows - base).min(tile_rows);
            let tensor_off = (base * row_bytes) as u64;
            let d_pw = ocl.ensure_raw_range(
                c,
                "decoder.proj_out.weight",
                RawTensorKeyRange { file_offset: w_off + tensor_off, tensor_offset: tensor_off, len: n * row_bytes },
                &mut arena.w_fallback,
            )?;
            let (m_pw, m_pb) = (d_pw.mem(&arena.w_fallback), d_pb.mem(&arena.b_fallback));
            ocl.launch_dense_gemm(
                m_pw,
                m_norm,
                m_pb,
                m_proj,
                0,
                0,
                n as u32,
                VAE_HIDDEN as u32,
                patches as u32,
                dtype_code | 4,
                proj_rows as u32,
                base as u32,
                1,
            )?;
        }
    }
    drop(d_pb);

    let mut projected = vec![0f32; patches * proj_rows];
    ocl.read_buffer(&arena.proj, &mut projected)?;
    if projected.iter().any(|v| !v.is_finite()) {
        return Err(video_vae::bad());
    }
    Ok(projected)
}

/// GPU-accelerated temporal+spatial tiled Video VAE decoder on OpenCL.
pub fn decode_video_rgb_opencl(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    latent: &[f32],
    spec: video_vae::VideoSpec,
) -> Result<(usize, Vec<u8>), Error> {
    let mut rgb = Vec::new();
    let frames = stream_video_rgb_opencl(c, ocl, latent, spec, |frame| {
        rgb.try_reserve(frame.len()).map_err(|_| Error::Budget)?;
        rgb.extend_from_slice(frame);
        Ok(())
    })?;
    Ok((frames, rgb))
}

/// Whole-clip Swin-3D shifted-window decoder for Sol-H3-VAE (`NonCausalViT3DDecoder`, 24 layers).
/// Runs layer-by-layer across native 5-latent blocks with a 2-block QKV/attention ring on GPU,
/// eliminating spatial tiling and temporal overlap recompute while matching ComfyUI bit-for-geometry.
fn stream_sol_video_rgb_opencl(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    latent: &[f32],
    source: [usize; 3],
    ew: &video_vae::EmbedWeights<'_>,
    mut sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    use crate::video_vae::SolGeometry;
    let [t, h, w] = source;
    if source.contains(&0) {
        return Err(video_vae::bad());
    }
    let still = t == 1;
    let repeated;
    let (work_t, work_latent): (usize, &[f32]) = if still {
        let plane = h.checked_mul(w).ok_or(Error::Budget)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(24 * SolGeometry::BLOCK * plane).map_err(|_| Error::Budget)?;
        for ch in 0..24 {
            let src = &latent[ch * plane..(ch + 1) * plane];
            for _ in 0..SolGeometry::BLOCK {
                buf.extend_from_slice(src);
            }
        }
        repeated = buf;
        (SolGeometry::BLOCK, &repeated)
    } else {
        (t, latent)
    };

    let geo = SolGeometry::build(work_t, h, w)?;
    let mut idx_data: Vec<u32> = Vec::new();
    let mut win_spans: [Vec<Vec<(u32, u32, u32, u32)>>; 2] = [vec![Vec::new(); geo.nb], vec![Vec::new(); geo.nb]];
    for parity in 0..2 {
        for b in 0..geo.nb {
            for win in &geo.shifts[parity].windows_at[b] {
                let off = u32::try_from(idx_data.len()).map_err(|_| Error::Budget)?;
                let q_len = u32::try_from(win.q_idx.len()).map_err(|_| Error::Budget)?;
                let k_len = u32::try_from(win.k_idx.len()).map_err(|_| Error::Budget)?;
                // `SolGeometry::build` guarantees `k_idx[..q_len] == q_idx`.
                idx_data.extend_from_slice(&win.k_idx);
                win_spans[parity][b].push((off, q_len, off, k_len));
            }
        }
    }
    let mut global_spans: Vec<(u32, u32, u32, u32)> = Vec::with_capacity(geo.nb);
    for b in 0..geo.nb {
        let s0 = (b % SolGeometry::RING) * geo.slot_rows;
        let rows = geo.block_rows[b];
        let k_off = u32::try_from(idx_data.len()).map_err(|_| Error::Budget)?;
        let k_len = u32::try_from(rows).map_err(|_| Error::Budget)?;
        let q_len = SolGeometry::GLOBAL as u32;
        let q_off = k_off + k_len - q_len;
        for r in s0..s0 + rows {
            idx_data.push(r as u32);
        }
        global_spans.push((q_off, q_len, k_off, k_len));
    }

    let mut x_blocks: Vec<Vec<f32>> = Vec::with_capacity(geo.nb);
    for b in 0..geo.nb {
        let t0 = b * SolGeometry::BLOCK;
        let t1 = t0 + geo.block_t[b];
        let elems = geo.block_rows[b].checked_mul(VAE_HIDDEN).ok_or(Error::Budget)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(elems).map_err(|_| Error::Budget)?;
        buf.resize(elems, 0.0f32);
        video_vae::embed_window(work_latent, [work_t, h, w], t0..t1, ew, &mut buf)?;
        x_blocks.push(buf);
    }

    let chunk_rows = geo.slot_rows.min(crate::phase_memory::SOL_VAE_CHUNK_ROWS);
    let res = (|| -> Result<usize, Error> {
        let mut arena = VaeGpuArena::new(ocl);
        arena.ensure_sol_tokens(ocl, geo.slot_rows, chunk_rows)?;

        let ring_rows = SolGeometry::RING.checked_mul(geo.slot_rows).ok_or(Error::Budget)?;
        let qkv_ring_bytes = ring_rows.checked_mul(3 * VAE_HIDDEN * 4).ok_or(Error::Budget)?;
        let attn_ring_bytes = ring_rows.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?;
        let idx_bytes = idx_data.len().checked_mul(4).ok_or(Error::Budget)?;

        let mut qkv_ring = ocl.new_buf();
        let mut attn_ring = ocl.new_buf();
        let mut idx_buf = ocl.new_ro_buf();
        let mut hid_chunk = ocl.new_buf();
        let mut cs_chunk = ocl.new_ro_buf();
        qkv_ring.ensure(qkv_ring_bytes)?;
        attn_ring.ensure(attn_ring_bytes)?;
        idx_buf.ensure(idx_bytes)?;
        hid_chunk.ensure(chunk_rows.checked_mul(VAE_HIDDEN * 4).ok_or(Error::Budget)?)?;
        cs_chunk.ensure(chunk_rows.checked_mul(VAE_ROPE_PAIRS * 2 * 4).ok_or(Error::Budget)?)?;
        idx_buf.write_sync(&idx_data)?;

        ocl.set_arena_bytes(arena.total_bytes() + qkv_ring.cap + attn_ring.cap + idx_buf.cap + hid_chunk.cap + cs_chunk.cap);

        let (m_hid, m_norm, m_proj, m_qkv, m_mid, m_ones, m_rows, m_cs, m_dummy) = (
            arena.hidden.mem,
            arena.norm.mem,
            arena.proj.mem,
            arena.qkv.mem,
            arena.mid.mem,
            arena.ones.mem,
            arena.rows.mem,
            arena.cos_sin.mem,
            ocl.dummy_mem(),
        );
        let (m_qkv_ring, m_attn_ring, m_idx, m_hid_chunk, m_cs_chunk) =
            (qkv_ring.mem, attn_ring.mem, idx_buf.mem, hid_chunk.mem, cs_chunk.mem);
        let scale = (VAE_HEAD_DIM as f64).sqrt().recip() as f32;

        for li in 0..24 {
            let p = format!("decoder.blocks.{li}");
            let parity = li % 2;
            let sh = &geo.shifts[parity];
            for b in 0..geo.nb {
                let rows = geo.block_rows[b];
                let s0 = (b % SolGeometry::RING) * geo.slot_rows;
                arena.hidden.write_sync(&x_blocks[b])?;
                arena.cos_sin.write_sync(&sh.cos_sin_by_block[b])?;
                let mut loaded_blk = Some(b);

                for row0 in (0..rows).step_by(chunk_rows) {
                    let cn = (rows - row0).min(chunk_rows);
                    let d_n1 =
                        ocl.ensure_checkpoint_f32(c, &format!("{p}.norm1.weight"), VAE_HIDDEN, &mut arena.b_fallback)?;
                    let m_n1 = d_n1.mem(&arena.b_fallback);
                    ocl.launch_rmsnorm_modulate(
                        m_hid,
                        m_norm,
                        m_n1,
                        m_dummy,
                        m_dummy,
                        (row0 * VAE_HIDDEN) as u32,
                        0,
                        VAE_HIDDEN as u32,
                        0,
                        0,
                        1e-5,
                        cn as u32,
                    )?;
                    drop(d_n1);

                    run_w8_linear(c, ocl, &mut arena, &format!("{p}.attn.to_qkv"), m_norm, VAE_HIDDEN, m_proj, 3 * VAE_HIDDEN, cn)?;
                    ocl.launch_video_qkv_reorder(m_proj, m_qkv, cn as u32, VAE_HEADS as u32, VAE_HEAD_DIM as u32)?;
                    ocl.copy_buffer(m_cs, row0 * VAE_ROPE_PAIRS * 2 * 4, m_cs_chunk, 0, cn * VAE_ROPE_PAIRS * 2 * 4)?;
                    ocl.launch_qk_norm_rope(
                        m_qkv,
                        m_ones,
                        m_ones,
                        m_cs_chunk,
                        VAE_HEADS as u32,
                        VAE_HEAD_DIM as u32,
                        VAE_ROPE_PAIRS as u32,
                        1e-5,
                        cn as u32,
                    )?;
                    ocl.copy_buffer(
                        m_qkv,
                        0,
                        m_qkv_ring,
                        (s0 + row0) * 3 * VAE_HIDDEN * 4,
                        cn * 3 * VAE_HIDDEN * 4,
                    )?;
                }

                for &(q_off, q_len, k_off, k_len) in &win_spans[parity][b] {
                    ocl.launch_mh_attention_indexed_64(
                        m_qkv_ring,
                        m_attn_ring,
                        m_idx,
                        q_off,
                        q_len,
                        k_off,
                        k_len,
                        VAE_HEADS as u32,
                        scale,
                    )?;
                }
                let (gq_off, gq_len, gk_off, gk_len) = global_spans[b];
                ocl.launch_mh_attention_indexed_64(
                    m_qkv_ring,
                    m_attn_ring,
                    m_idx,
                    gq_off,
                    gq_len,
                    gk_off,
                    gk_len,
                    VAE_HEADS as u32,
                    scale,
                )?;

                for &c_blk in &sh.blocks_at[b] {
                    let c_rows = geo.block_rows[c_blk];
                    let cs = (c_blk % SolGeometry::RING) * geo.slot_rows;
                    if loaded_blk != Some(c_blk) {
                        arena.hidden.write_sync(&x_blocks[c_blk])?;
                        loaded_blk = Some(c_blk);
                    }
                    for row0 in (0..c_rows).step_by(chunk_rows) {
                        let cn = (c_rows - row0).min(chunk_rows);
                        ocl.copy_buffer(m_hid, row0 * VAE_HIDDEN * 4, m_hid_chunk, 0, cn * VAE_HIDDEN * 4)?;
                        ocl.copy_buffer(m_attn_ring, (cs + row0) * VAE_HIDDEN * 4, m_mid, 0, cn * VAE_HIDDEN * 4)?;
                        run_w8_linear(c, ocl, &mut arena, &format!("{p}.attn.to_out"), m_mid, VAE_HIDDEN, m_proj, VAE_HIDDEN, cn)?;
                        let d_s1 = ocl.ensure_checkpoint_f32(c, &format!("{p}.scale1"), VAE_HIDDEN, &mut arena.b_fallback)?;
                        let m_s1 = d_s1.mem(&arena.b_fallback);
                        ocl.launch_gated_add(m_hid_chunk, m_proj, m_s1, m_rows, VAE_HIDDEN as u32, 0, cn as u32)?;
                        drop(d_s1);

                        let d_n2 =
                            ocl.ensure_checkpoint_f32(c, &format!("{p}.norm2.weight"), VAE_HIDDEN, &mut arena.b_fallback)?;
                        let m_n2 = d_n2.mem(&arena.b_fallback);
                        ocl.launch_rmsnorm_modulate(
                            m_hid_chunk,
                            m_norm,
                            m_n2,
                            m_dummy,
                            m_dummy,
                            0,
                            0,
                            VAE_HIDDEN as u32,
                            0,
                            0,
                            1e-5,
                            cn as u32,
                        )?;
                        drop(d_n2);

                        run_w8_linear(c, ocl, &mut arena, &format!("{p}.ff.w1"), m_norm, VAE_HIDDEN, m_proj, 2 * VAE_FFN, cn)?;
                        ocl.launch_swiglu(m_proj, m_mid, VAE_FFN as u32, cn as u32)?;
                        run_w8_linear(c, ocl, &mut arena, &format!("{p}.ff.w2"), m_mid, VAE_FFN, m_proj, VAE_HIDDEN, cn)?;
                        let d_s2 = ocl.ensure_checkpoint_f32(c, &format!("{p}.scale2"), VAE_HIDDEN, &mut arena.b_fallback)?;
                        let m_s2 = d_s2.mem(&arena.b_fallback);
                        ocl.launch_gated_add(m_hid_chunk, m_proj, m_s2, m_rows, VAE_HIDDEN as u32, 0, cn as u32)?;
                        drop(d_s2);

                        ocl.copy_buffer(m_hid_chunk, 0, m_hid, row0 * VAE_HIDDEN * 4, cn * VAE_HIDDEN * 4)?;
                    }
                    ocl.read_buffer(&arena.hidden, &mut x_blocks[c_blk])?;
                }
            }
        }

        drop((qkv_ring, attn_ring, idx_buf, hid_chunk, cs_chunk));
        ocl.set_arena_bytes(arena.total_bytes());

        let info = c.tensors().get("decoder.proj_out.weight").ok_or(Error::Missing)?;
        if info.shape != [VAE_PROJ, VAE_HIDDEN] {
            return Err(video_vae::bad());
        }
        let (dtype_code, elem_bytes) = dense_dtype_code(&info.dtype)?;
        let row_bytes = VAE_HIDDEN * elem_bytes;
        let total_bytes = VAE_PROJ * row_bytes;
        let zero_bias = [0.0f32; VAE_PROJ];
        let plane = h * w;
        let frame_f32 = 3 * h * 16 * w * 16;
        let mut rgb = vec![0u8; frame_f32];
        let mut projected_lt = vec![0f32; plane * VAE_PROJ];
        let mut emitted = 0usize;

        for b in 0..geo.nb {
            let bt = geo.block_t[b];
            for lt in 0..bt {
                let local_kept: Vec<usize> = if still {
                    if lt == 0 {
                        vec![SolGeometry::FRAMES_TO_TRIM]
                    } else {
                        Vec::new()
                    }
                } else {
                    let lo = if lt == 0 { SolGeometry::FRAMES_TO_TRIM } else { 0 };
                    (lo..4).collect()
                };
                if local_kept.is_empty() {
                    continue;
                }
                let lt_off = lt * plane * VAE_HIDDEN;
                arena.hidden.write_sync(&x_blocks[b][lt_off..lt_off + plane * VAE_HIDDEN])?;

                for row0 in (0..plane).step_by(chunk_rows) {
                    let cn = (plane - row0).min(chunk_rows);
                    let d_nw =
                        ocl.ensure_checkpoint_f32(c, "decoder.norm_out.weight", VAE_HIDDEN, &mut arena.b_fallback)?;
                    let d_nb = ocl.ensure_checkpoint_f32(c, "decoder.norm_out.bias", VAE_HIDDEN, &mut arena.s_fallback)?;
                    let (m_nw, m_nb) = (d_nw.mem(&arena.b_fallback), d_nb.mem(&arena.s_fallback));
                    ocl.copy_buffer(m_hid, row0 * VAE_HIDDEN * 4, m_mid, 0, cn * VAE_HIDDEN * 4)?;
                    ocl.launch_layernorm(m_mid, m_norm, m_nw, m_nb, VAE_HIDDEN as u32, 1e-5, cn as u32)?;
                    drop((d_nw, d_nb));

                    let d_pb =
                        ocl.ensure_checkpoint_f32(c, "decoder.proj_out.bias", VAE_PROJ, &mut arena.b_fallback)?;
                    if total_bytes <= ocl.budget {
                        let d_pw =
                            ocl.ensure_checkpoint_bytes(c, "decoder.proj_out.weight", &mut arena.w_fallback)?;
                        let (m_pw, m_pb) = (d_pw.mem(&arena.w_fallback), d_pb.mem(&arena.b_fallback));
                        ocl.launch_dense_gemm(
                            m_pw,
                            m_norm,
                            m_pb,
                            m_proj,
                            0,
                            0,
                            VAE_PROJ as u32,
                            VAE_HIDDEN as u32,
                            cn as u32,
                            dtype_code | 4,
                            VAE_PROJ as u32,
                            0,
                            1,
                        )?;
                    } else {
                        let tile_rows = (ocl.budget / row_bytes).min(VAE_PROJ).max(1);
                        let w_off = c.tensor_file_offset("decoder.proj_out.weight")?;
                        for base in (0..VAE_PROJ).step_by(tile_rows) {
                            let n = (VAE_PROJ - base).min(tile_rows);
                            let tensor_off = (base * row_bytes) as u64;
                            let d_pw = ocl.ensure_raw_range(
                                c,
                                "decoder.proj_out.weight",
                                RawTensorKeyRange {
                                    file_offset: w_off + tensor_off,
                                    tensor_offset: tensor_off,
                                    len: n * row_bytes,
                                },
                                &mut arena.w_fallback,
                            )?;
                            let (m_pw, m_pb) = (d_pw.mem(&arena.w_fallback), d_pb.mem(&arena.b_fallback));
                            ocl.launch_dense_gemm(
                                m_pw,
                                m_norm,
                                m_pb,
                                m_proj,
                                0,
                                0,
                                n as u32,
                                VAE_HIDDEN as u32,
                                cn as u32,
                                dtype_code | 4,
                                VAE_PROJ as u32,
                                base as u32,
                                1,
                            )?;
                        }
                    }
                    drop(d_pb);
                    ocl.read_buffer(&arena.proj, &mut projected_lt[row0 * VAE_PROJ..(row0 + cn) * VAE_PROJ])?;
                }
                if projected_lt.iter().any(|v| !v.is_finite()) {
                    return Err(video_vae::bad());
                }
                let mut lt_f32 = vec![0.0f32; local_kept.len() * frame_f32];
                video_vae::unpatchify_kept(&projected_lt, &zero_bias, [1, h, w], &local_kept, &mut lt_f32)?;
                for f in lt_f32.chunks_exact(frame_f32) {
                    crate::picture_vae::finalize_rgb(f, &mut rgb)?;
                    sink(&rgb)?;
                    emitted += 1;
                }
                if still {
                    return Ok(emitted);
                }
            }
        }
        Ok(emitted)
    })();

    ocl.set_arena_bytes(0);
    res
}

/// Emit completed RGB24 frames directly to a caller-owned sink with reusable GPU arena.
pub fn stream_video_rgb_opencl(
    c: &mut Checkpoint,
    ocl: &mut OpenCl,
    latent: &[f32],
    spec: video_vae::VideoSpec,
    sink: impl FnMut(&[u8]) -> Result<(), Error>,
) -> Result<usize, Error> {
    let [t, h, w] = spec.source;
    if t.checked_mul(h).and_then(|v| v.checked_mul(w)).and_then(|v| v.checked_mul(24)) != Some(latent.len()) {
        return Err(video_vae::bad());
    }
    video_vae::inspect_decoder(c)?;
    let mean = c.read_f32("latents_mean", 192)?;
    let std = c.read_f32("latents_std", 192)?;
    let post = c.read_f32("post_quant_conv.weight", 24 * 24 * 8)?;
    let post_bias = c.read_f32("post_quant_conv.bias", 192)?;
    let embed = c.read_f32("decoder.x_embedder.weight", VAE_HIDDEN * 24 * 8)?;
    let embed_bias = c.read_f32("decoder.x_embedder.bias", VAE_HIDDEN * 8)?;
    let registers = c.read_f32("decoder.register_tokens", 4 * VAE_HIDDEN * 8)?;
    let ew = video_vae::EmbedWeights {
        mean: &mean,
        std: &std,
        post: &post,
        post_bias: &post_bias,
        embed: &embed,
        embed_bias: &embed_bias,
        registers: &registers,
    };

    if video_vae::decoder_layout(c.tensors())? == ("decoder.blocks", 24) {
        return stream_sol_video_rgb_opencl(c, ocl, latent, spec.source, &ew, sink);
    }

    let zero_bias = [0.0f32; VAE_PROJ];
    let mut arena = VaeGpuArena::new(ocl);
    let mut cached_window: Option<(std::ops::Range<usize>, Vec<f32>)> = None;
    let res = video_vae::stitch_video(
        &spec,
        |window, kept, y, x, th, tw, stage, tile_out, _| {
            let patches = window.len() * th * tw;
            let mut hidden = vec![0f32; (patches + 5) * VAE_HIDDEN];
            let shape = [window.len(), th, tw];
            if h <= 90 && w <= 120 && h > th && w > tw {
                if cached_window.as_ref().is_none_or(|(wr, _)| *wr != window) {
                    cached_window = Some((window.clone(), video_vae::embed_unique_window(latent, spec.source, window.clone(), &ew)?));
                }
                if let Some((_, ref shared)) = cached_window {
                    video_vae::gather_tile_from_shared(shared, window.len(), h, w, y, x, th, tw, ew.registers, &mut hidden)?;
                    let proj = run_36_blocks_and_head_opencl(c, ocl, &mut arena, &hidden, shape, VAE_PROJ)?;
                    return video_vae::unpatchify_kept(&proj, &zero_bias, shape, kept, tile_out);
                }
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
            video_vae::embed_window(staging, [count, th, tw], 0..window.len(), &ew, &mut hidden)?;
            let proj = run_36_blocks_and_head_opencl(c, ocl, &mut arena, &hidden, shape, VAE_PROJ)?;
            video_vae::unpatchify_kept(&proj, &zero_bias, shape, kept, tile_out)
        },
        sink,
    );
    ocl.set_arena_bytes(0);
    res
}

fn encode_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 1 } else { 0 };
    }
    let e = exp - 112;
    if e <= 0 {
        return sign;
    }
    if e >= 31 {
        return sign | 0x7c00;
    }
    sign | ((e as u16) << 10) | ((mant >> 13) as u16)
}

/// On-GPU differential verification of all 11 OpenCL 3.0 kernels against exact CPU references.
pub fn run_ops_self_test(ocl: &mut OpenCl) -> Result<serde_json::Value, Error> {
    let max_diff = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).fold(0.0f32, |m, (&x, &y)| m.max((x - y).abs())) };

    // 1. rupokar_rmsnorm_modulate (mode 0, 1, 2 + non-zero offsets)
    let h_dim = 320usize;
    let n_tok = 4usize;
    let src_off = 320usize;
    let dst_off = 640usize;
    let x_rms: Vec<f32> = (0..(src_off + n_tok * h_dim)).map(|i| (((i * 19) % 41) as f32 - 20.0) * 0.1).collect();
    let w_rms: Vec<f32> = (0..h_dim).map(|i| 0.5 + ((i * 7) % 17) as f32 * 0.05).collect();
    let m_rms: Vec<f32> = (0..12 * h_dim).map(|i| (((i * 13) % 29) as f32 - 14.0) * 0.02).collect();
    let rows_rms = [1u32, 0, 1, 0];
    let mut b_x = ocl.new_ro_buf();
    let mut b_w = ocl.new_ro_buf();
    let mut b_m = ocl.new_ro_buf();
    let mut b_r = ocl.new_ro_buf();
    let mut b_y = ocl.new_buf();
    b_x.ensure(x_rms.len() * 4)?;
    b_w.ensure(w_rms.len() * 4)?;
    b_m.ensure(m_rms.len() * 4)?;
    b_r.ensure(rows_rms.len() * 4)?;
    b_y.ensure((dst_off + n_tok * h_dim) * 4)?;
    b_x.write_sync(&x_rms)?;
    b_w.write_sync(&w_rms)?;
    b_m.write_sync(&m_rms)?;
    b_r.write_sync(&rows_rms)?;

    let mut rms_max_err = 0.0f32;
    for (mode, chunk) in [(0u32, 0u32), (1, 3), (2, 0)] {
        let dummy = ocl.dummy_mem();
        let (m_mod, m_rows) = if mode == 0 { (dummy, dummy) } else { (b_m.mem, b_r.mem) };
        ocl.launch_rmsnorm_modulate(
            b_x.mem,
            b_y.mem,
            b_w.mem,
            m_mod,
            m_rows,
            src_off as u32,
            dst_off as u32,
            h_dim as u32,
            chunk,
            mode,
            1e-5,
            n_tok as u32,
        )?;
        let mut gpu = vec![0f32; dst_off + n_tok * h_dim];
        ocl.read_buffer(&b_y, &mut gpu)?;
        let mut cpu = vec![0f32; n_tok * h_dim];
        for t in 0..n_tok {
            let row = &x_rms[src_off + t * h_dim..src_off + (t + 1) * h_dim];
            let mean_sq = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / h_dim as f64;
            let inv = (mean_sq + 1e-5).sqrt().recip();
            for j in 0..h_dim {
                let mut v = (f64::from(row[j]) * inv) as f32 * w_rms[j];
                if mode == 1 {
                    let base = (rows_rms[t] as usize * 6 + chunk as usize) * h_dim;
                    v = v * (1.0 + m_rms[base + h_dim + j]) + m_rms[base + j];
                } else if mode == 2 {
                    v = v * (1.0 + m_rms[h_dim + j]) + m_rms[j];
                }
                cpu[t * h_dim + j] = v;
            }
        }
        rms_max_err = rms_max_err.max(max_diff(&gpu[dst_off..], &cpu));
    }
    if rms_max_err > 1e-5 {
        return Err(Error::Invalid("OpenCL rmsnorm_modulate parity failure"));
    }

    // 2. rupokar_convrot_quant + 3. rupokar_scale_dots
    let cols_cr = 512usize;
    let tok_cr = 5usize;
    let src_cr_off = 256usize;
    let x_cr: Vec<f32> = (0..src_cr_off + tok_cr * cols_cr).map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.05).collect();
    let mut b_cr_src = ocl.new_ro_buf();
    let mut b_cr_rot = ocl.new_buf();
    let mut b_cr_act = ocl.new_buf();
    let mut b_cr_sc = ocl.new_buf();
    b_cr_src.ensure(x_cr.len() * 4)?;
    b_cr_rot.ensure(tok_cr * cols_cr * 4)?;
    b_cr_act.ensure(tok_cr * cols_cr)?;
    b_cr_sc.ensure(tok_cr * 4)?;
    b_cr_src.write_sync(&x_cr)?;
    ocl.launch_convrot_quant(
        b_cr_src.mem,
        b_cr_rot.mem,
        b_cr_act.mem,
        b_cr_sc.mem,
        src_cr_off as u32,
        cols_cr as u32,
        tok_cr as u32,
    )?;
    let mut gpu_rot = vec![0f32; tok_cr * cols_cr];
    let mut gpu_act_u8 = vec![0u8; tok_cr * cols_cr];
    let mut gpu_sc = vec![0f32; tok_cr];
    ocl.read_buffer(&b_cr_rot, &mut gpu_rot)?;
    ocl.read_buffer(&b_cr_act, &mut gpu_act_u8)?;
    ocl.read_buffer(&b_cr_sc, &mut gpu_sc)?;
    let mut rot_ref = x_cr[src_cr_off..].to_vec();
    packed::rotate(&mut rot_ref);
    let cr_rot_err = max_diff(&gpu_rot, &rot_ref);
    let mut act_mismatch = 0usize;
    for t in 0..tok_cr {
        let r_slice = &rot_ref[t * cols_cr..(t + 1) * cols_cr];
        let sc = (r_slice.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-30);
        if (gpu_sc[t] - sc).abs() > 1e-6 {
            return Err(Error::Invalid("OpenCL convrot scale mismatch"));
        }
        for (j, &rv) in r_slice.iter().enumerate() {
            let q = (rv / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
            let got = gpu_act_u8[t * cols_cr + j] as i8;
            if (i32::from(got) - i32::from(q)).abs() > 1 {
                act_mismatch += 1;
            }
        }
    }
    if cr_rot_err > 1e-5 || act_mismatch > 0 {
        return Err(Error::Invalid("OpenCL convrot_quant parity failure"));
    }

    let (sd_tile, sd_base, sd_total, sd_tok, sd_off) = (37usize, 13usize, 100usize, 4usize, 200usize);
    let dots_in: Vec<i32> = (0..sd_tok * sd_tile).map(|i| (i as i32 * 17) - 500).collect();
    let ch_in: Vec<f32> = (0..sd_total).map(|i| (i as f32 + 1.0) * 0.01).collect();
    let asc_in: Vec<f32> = (0..sd_tok).map(|i| 0.25 + i as f32 * 0.5).collect();
    let mut b_dots = ocl.new_ro_buf();
    let mut b_ch = ocl.new_ro_buf();
    let mut b_asc = ocl.new_ro_buf();
    let mut b_sd_dst = ocl.new_buf();
    b_dots.ensure(dots_in.len() * 4)?;
    b_ch.ensure(ch_in.len() * 4)?;
    b_asc.ensure(asc_in.len() * 4)?;
    b_sd_dst.ensure((sd_off + sd_tok * sd_total) * 4)?;
    b_dots.write_sync(&dots_in)?;
    b_ch.write_sync(&ch_in)?;
    b_asc.write_sync(&asc_in)?;
    b_sd_dst.write_sync(&vec![0f32; sd_off + sd_tok * sd_total])?;
    ocl.launch_scale_dots(
        b_dots.mem,
        b_ch.mem,
        b_asc.mem,
        b_sd_dst.mem,
        sd_off as u32,
        sd_tile as u32,
        sd_base as u32,
        sd_total as u32,
        sd_tok as u32,
    )?;
    let mut gpu_sd = vec![0f32; sd_off + sd_tok * sd_total];
    ocl.read_buffer(&b_sd_dst, &mut gpu_sd)?;
    for t in 0..sd_tok {
        for r in 0..sd_tile {
            let exp = dots_in[t * sd_tile + r] as f32 * (ch_in[sd_base + r] * asc_in[t]);
            if (gpu_sd[sd_off + t * sd_total + sd_base + r] - exp).abs() > 1e-6 {
                return Err(Error::Invalid("OpenCL scale_dots parity failure"));
            }
        }
    }

    // 4. rupokar_qk_norm_rope & 5. rupokar_mh_attention_flash (head_dim 64 and 128 across boundary tokens)
    let mut qk_max_err = 0.0f32;
    let mut attn_max_err = 0.0f32;
    let mut attn_f64_max_err = 0.0f32;
    for (heads, head_dim, rope_pairs) in [(4usize, 64usize, 24usize), (4usize, 128usize, 48usize)] {
        for tokens in [1usize, 15, 16, 17, 65] {
            let inner = heads * head_dim;
            let row3 = 3 * inner;
            let mut qkv_host: Vec<f32> = (0..tokens * row3).map(|i| (((i * 29) % 53) as f32 - 26.0) * 0.05).collect();
            let qn: Vec<f32> = (0..head_dim).map(|i| 0.8 + i as f32 * 0.01).collect();
            let kn: Vec<f32> = (0..head_dim).map(|i| 1.1 - i as f32 * 0.005).collect();
            let cs: Vec<f32> =
                (0..tokens * rope_pairs * 2)
                    .map(|i| {
                        if i % (rope_pairs * 2) < rope_pairs {
                            (i as f32 * 0.03).cos()
                        } else {
                            (i as f32 * 0.03).sin()
                        }
                    })
                    .collect();

            let mut b_qkv = ocl.new_buf();
            let mut b_qn = ocl.new_ro_buf();
            let mut b_kn = ocl.new_ro_buf();
            let mut b_cs = ocl.new_ro_buf();
            let mut b_out = ocl.new_buf();
            b_qkv.ensure(qkv_host.len() * 4)?;
            b_qn.ensure(qn.len() * 4)?;
            b_kn.ensure(kn.len() * 4)?;
            b_cs.ensure(cs.len() * 4)?;
            b_out.ensure(tokens * inner * 4)?;
            b_qkv.write_sync(&qkv_host)?;
            b_qn.write_sync(&qn)?;
            b_kn.write_sync(&kn)?;
            b_cs.write_sync(&cs)?;

            ocl.launch_qk_norm_rope(
                b_qkv.mem,
                b_qn.mem,
                b_kn.mem,
                b_cs.mem,
                heads as u32,
                head_dim as u32,
                rope_pairs as u32,
                1e-5,
                tokens as u32,
            )?;
            let mut gpu_qkv = vec![0f32; tokens * row3];
            ocl.read_buffer(&b_qkv, &mut gpu_qkv)?;

            for t in 0..tokens {
                for hd_idx in 0..heads {
                    for (slot, nw) in [(hd_idx, &qn), (heads + hd_idx, &kn)] {
                        let base = t * row3 + slot * head_dim;
                        let sl = &mut qkv_host[base..base + head_dim];
                        let mean = sl.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / head_dim as f64;
                        let inv = (mean + 1e-5).sqrt().recip();
                        for (v, &w) in sl.iter_mut().zip(nw.iter()) {
                            *v = (f64::from(*v) * inv) as f32 * w;
                        }
                        let cb = t * rope_pairs * 2;
                        for k in 0..rope_pairs {
                            let c_v = cs[cb + k];
                            let s_v = cs[cb + rope_pairs + k];
                            let a = sl[k];
                            let b = sl[k + rope_pairs];
                            sl[k] = a * c_v - b * s_v;
                            sl[k + rope_pairs] = a * s_v + b * c_v;
                        }
                    }
                }
            }
            if tokens == 15 {
                qk_max_err = qk_max_err.max(max_diff(&gpu_qkv, &qkv_host));
            }

            let scale = (head_dim as f64).sqrt().recip();
            b_qkv.write_sync(&qkv_host)?;
            ocl.launch_mh_attention_flash(
                b_qkv.mem,
                b_out.mem,
                tokens as u32,
                heads as u32,
                head_dim as u32,
                scale as f32,
            )?;
            let mut gpu_attn = vec![0f32; tokens * inner];
            ocl.read_buffer(&b_out, &mut gpu_attn)?;

            ocl.launch_mh_attention_f64(
                b_qkv.mem,
                b_out.mem,
                tokens as u32,
                heads as u32,
                head_dim as u32,
                scale as f32,
            )?;
            let mut gpu_attn_f64 = vec![0f32; tokens * inner];
            ocl.read_buffer(&b_out, &mut gpu_attn_f64)?;

            let mut cpu_attn = vec![0f32; tokens * inner];
            for t in 0..tokens {
                for hd_idx in 0..heads {
                    let off = hd_idx * head_dim;
                    let q = &qkv_host[t * row3 + off..t * row3 + off + head_dim];
                    let dst = &mut cpu_attn[t * inner + off..t * inner + off + head_dim];
                    let mut mx = f64::NEG_INFINITY;
                    let mut z = 0f64;
                    for j in 0..tokens {
                        let k = &qkv_host[j * row3 + inner + off..j * row3 + inner + off + head_dim];
                        let v = &qkv_host[j * row3 + 2 * inner + off..j * row3 + 2 * inner + off + head_dim];
                        let sc = q.iter().zip(k).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * scale;
                        let m = mx.max(sc);
                        let old = (mx - m).exp();
                        let cur = (sc - m).exp();
                        z = z * old + cur;
                        for (o, &val) in dst.iter_mut().zip(v) {
                            *o = (f64::from(*o) * old + f64::from(val) * cur) as f32;
                        }
                        mx = m;
                    }
                    for o in dst {
                        *o = (f64::from(*o) / z) as f32;
                    }
                }
            }
            attn_max_err = attn_max_err.max(max_diff(&gpu_attn, &cpu_attn));
            attn_f64_max_err = attn_f64_max_err.max(max_diff(&gpu_attn_f64, &cpu_attn));
        }
    }
    if qk_max_err > 1e-5 || attn_max_err > 1e-4 || attn_f64_max_err > 1e-6 {
        return Err(Error::Invalid("OpenCL qk_norm_rope / mh_attention parity failure"));
    }

    // 6. rupokar_swiglu & 7. rupokar_gated_add
    let (sw_ffn, sw_tok) = (512usize, 5usize);
    let sw_in: Vec<f32> = (0..sw_tok * 2 * sw_ffn).map(|i| (((i * 11) % 37) as f32 - 18.0) * 0.1).collect();
    let mut b_sw_in = ocl.new_ro_buf();
    let mut b_sw_out = ocl.new_buf();
    b_sw_in.ensure(sw_in.len() * 4)?;
    b_sw_out.ensure(sw_tok * sw_ffn * 4)?;
    b_sw_in.write_sync(&sw_in)?;
    ocl.launch_swiglu(b_sw_in.mem, b_sw_out.mem, sw_ffn as u32, sw_tok as u32)?;
    let mut gpu_sw = vec![0f32; sw_tok * sw_ffn];
    ocl.read_buffer(&b_sw_out, &mut gpu_sw)?;
    let mut cpu_sw = vec![0f32; sw_tok * sw_ffn];
    for t in 0..sw_tok {
        for j in 0..sw_ffn {
            let g = sw_in[t * 2 * sw_ffn + j];
            let u = sw_in[t * 2 * sw_ffn + sw_ffn + j];
            cpu_sw[t * sw_ffn + j] = (g / (1.0 + (-g).exp())) * u;
        }
    }
    let sw_err = max_diff(&gpu_sw, &cpu_sw);
    if sw_err > 1e-5 {
        return Err(Error::Invalid("OpenCL swiglu parity failure"));
    }

    let (ga_h, ga_tok, ga_chunk) = (256usize, 4usize, 2usize);
    let ga_hid: Vec<f32> = (0..ga_tok * ga_h).map(|i| i as f32 * 0.01).collect();
    let ga_del: Vec<f32> = (0..ga_tok * ga_h).map(|i| (i as f32 - 100.0) * 0.02).collect();
    let ga_mod: Vec<f32> = (0..12 * ga_h).map(|i| 0.5 + (i % 9) as f32 * 0.1).collect();
    let ga_rows = [1u32, 0, 1, 0];
    let mut b_gh = ocl.new_buf();
    let mut b_gd = ocl.new_ro_buf();
    let mut b_gm = ocl.new_ro_buf();
    let mut b_gr = ocl.new_ro_buf();
    b_gh.ensure(ga_hid.len() * 4)?;
    b_gd.ensure(ga_del.len() * 4)?;
    b_gm.ensure(ga_mod.len() * 4)?;
    b_gr.ensure(ga_rows.len() * 4)?;
    b_gh.write_sync(&ga_hid)?;
    b_gd.write_sync(&ga_del)?;
    b_gm.write_sync(&ga_mod)?;
    b_gr.write_sync(&ga_rows)?;
    ocl.launch_gated_add(b_gh.mem, b_gd.mem, b_gm.mem, b_gr.mem, ga_h as u32, ga_chunk as u32, ga_tok as u32)?;
    let mut gpu_ga = vec![0f32; ga_tok * ga_h];
    ocl.read_buffer(&b_gh, &mut gpu_ga)?;
    let mut cpu_ga = ga_hid.clone();
    for t in 0..ga_tok {
        let base = (ga_rows[t] as usize * 6 + ga_chunk) * ga_h;
        for j in 0..ga_h {
            cpu_ga[t * ga_h + j] += ga_del[t * ga_h + j] * ga_mod[base + j];
        }
    }
    let ga_err = max_diff(&gpu_ga, &cpu_ga);
    if ga_err > 1e-6 {
        return Err(Error::Invalid("OpenCL gated_add parity failure"));
    }

    // 8. rupokar_dense_gemm (F32, BF16, F16 + bias/no-bias + offset/base_row + tokens=9)
    let (dg_rows, dg_cols, dg_tok, dg_soff, dg_doff) = (19usize, 64usize, 9usize, 32usize, 40usize);
    let dg_x: Vec<f32> = (0..dg_soff + dg_tok * dg_cols).map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.1).collect();
    let dg_w: Vec<f32> = (0..dg_rows * dg_cols).map(|i| (((i * 23) % 29) as f32 - 14.0) * 0.0625).collect();
    let dg_b: Vec<f32> = (0..dg_rows + 5).map(|i| (i as f32 - 4.0) * 0.25).collect();
    let mut b_dg_x = ocl.new_ro_buf();
    let mut b_dg_b = ocl.new_ro_buf();
    let mut b_dg_y = ocl.new_buf();
    b_dg_x.ensure(dg_x.len() * 4)?;
    b_dg_b.ensure(dg_b.len() * 4)?;
    b_dg_y.ensure((dg_doff + dg_tok * (dg_rows + 5)) * 4)?;
    b_dg_x.write_sync(&dg_x)?;
    b_dg_b.write_sync(&dg_b)?;

    let mut dense_max_err = 0.0f32;
    for dtype_code in [0u32, 1, 2, 4, 5, 6] {
        let kind = dtype_code & 3;
        let (w_bytes, dec_w): (Vec<u8>, Vec<f32>) = match kind {
            0 => (dg_w.iter().flat_map(|v| v.to_le_bytes()).collect(), dg_w.clone()),
            1 => {
                let b: Vec<u16> = dg_w.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
                let f = b.iter().map(|&u| f32::from_bits(u32::from(u) << 16)).collect();
                (b.iter().flat_map(|u| u.to_le_bytes()).collect(), f)
            }
            _ => {
                let b: Vec<u16> = dg_w.iter().map(|&v| encode_f16(v)).collect();
                let f = b.iter().map(|&u| crate::checkpoint::half(u)).collect();
                (b.iter().flat_map(|u| u.to_le_bytes()).collect(), f)
            }
        };
        let mut b_dg_w = ocl.new_ro_buf();
        b_dg_w.ensure(w_bytes.len())?;
        b_dg_w.write_sync(&w_bytes)?;
        b_dg_y.write_sync(&vec![0f32; dg_doff + dg_tok * (dg_rows + 5)])?;
        ocl.launch_dense_gemm(
            b_dg_w.mem,
            b_dg_x.mem,
            b_dg_b.mem,
            b_dg_y.mem,
            dg_soff as u32,
            dg_doff as u32,
            dg_rows as u32,
            dg_cols as u32,
            dg_tok as u32,
            dtype_code,
            (dg_rows + 5) as u32,
            5,
            1,
        )?;
        let mut gpu_dg = vec![0f32; dg_doff + dg_tok * (dg_rows + 5)];
        ocl.read_buffer(&b_dg_y, &mut gpu_dg)?;
        for t in 0..dg_tok {
            for r in 0..dg_rows {
                let xv = &dg_x[dg_soff + t * dg_cols..dg_soff + (t + 1) * dg_cols];
                let wv = &dec_w[r * dg_cols..(r + 1) * dg_cols];
                let dot = if (dtype_code & 4) != 0 {
                    xv.iter().zip(wv).map(|(&a, &b)| a * b).sum::<f32>()
                } else {
                    xv.iter().zip(wv).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32
                };
                let exp = dot + dg_b[5 + r];
                let got = gpu_dg[dg_doff + t * (dg_rows + 5) + 5 + r];
                dense_max_err = dense_max_err.max((got - exp).abs());
            }
        }
    }
    if dense_max_err > 1e-5 {
        return Err(Error::Invalid("OpenCL dense_gemm parity failure"));
    }

    // 9. rupokar_w8_gemm (tokens = 25 -> 16-token SLM tile + 9-token tail, base_row = 7, total_rows = 50)
    let (w8_rows, w8_cols, w8_tok, w8_base, w8_tot) = (37usize, 256usize, 25usize, 7usize, 50usize);
    let w8_w: Vec<i8> = (0..w8_rows * w8_cols).map(|i| (((i * 31) % 127) as i8) - 63).collect();
    let w8_a: Vec<i8> = (0..w8_tok * w8_cols).map(|i| (((i * 19) % 125) as i8) - 62).collect();
    let w8_ws: Vec<f32> = (0..w8_tot).map(|i| 0.01 + i as f32 * 0.002).collect();
    let w8_as: Vec<f32> = (0..w8_tok).map(|i| 0.25 + i as f32 * 0.1).collect();
    let w8_b: Vec<f32> = (0..w8_tot).map(|i| (i as f32 - 20.0) * 0.05).collect();
    let mut b_w8_w = ocl.new_ro_buf();
    let mut b_w8_ws = ocl.new_ro_buf();
    let mut b_w8_a = ocl.new_ro_buf();
    let mut b_w8_as = ocl.new_ro_buf();
    let mut b_w8_b = ocl.new_ro_buf();
    let mut b_w8_y = ocl.new_buf();
    b_w8_w.ensure(w8_w.len())?;
    b_w8_ws.ensure(w8_ws.len() * 4)?;
    b_w8_a.ensure(w8_a.len())?;
    b_w8_as.ensure(w8_as.len() * 4)?;
    b_w8_b.ensure(w8_b.len() * 4)?;
    b_w8_y.ensure(w8_tok * w8_tot * 4)?;
    b_w8_w.write_sync(&w8_w)?;
    b_w8_ws.write_sync(&w8_ws)?;
    b_w8_a.write_sync(&w8_a)?;
    b_w8_as.write_sync(&w8_as)?;
    b_w8_b.write_sync(&w8_b)?;
    ocl.launch_w8_gemm(
        b_w8_w.mem,
        b_w8_ws.mem,
        b_w8_a.mem,
        b_w8_as.mem,
        b_w8_b.mem,
        b_w8_y.mem,
        w8_rows as u32,
        w8_cols as u32,
        w8_tok as u32,
        w8_tot as u32,
        w8_base as u32,
        1,
    )?;
    let mut gpu_w8 = vec![0f32; w8_tok * w8_tot];
    ocl.read_buffer(&b_w8_y, &mut gpu_w8)?;
    let mut w8_max_err = 0.0f32;
    for t in 0..w8_tok {
        for r in 0..w8_rows {
            let dot: i32 =
                (0..w8_cols).map(|c_i| i32::from(w8_w[r * w8_cols + c_i]) * i32::from(w8_a[t * w8_cols + c_i])).sum();
            let exp = (dot as f32) * (w8_ws[w8_base + r] * w8_as[t]) + w8_b[w8_base + r];
            w8_max_err = w8_max_err.max((gpu_w8[t * w8_tot + w8_base + r] - exp).abs());
        }
    }
    if w8_max_err > 1e-5 {
        return Err(Error::Invalid("OpenCL w8_gemm parity failure"));
    }

    // 10. rupokar_video_qkv_reorder & 11. rupokar_layernorm
    let (vq_t, vq_h, vq_d) = (5usize, 4usize, 64usize);
    let vq_src: Vec<f32> = (0..vq_t * 3 * vq_h * vq_d).map(|i| i as f32 * 0.25).collect();
    let mut b_vq_s = ocl.new_ro_buf();
    let mut b_vq_d = ocl.new_buf();
    b_vq_s.ensure(vq_src.len() * 4)?;
    b_vq_d.ensure(vq_src.len() * 4)?;
    b_vq_s.write_sync(&vq_src)?;
    ocl.launch_video_qkv_reorder(b_vq_s.mem, b_vq_d.mem, vq_t as u32, vq_h as u32, vq_d as u32)?;
    let mut gpu_vq = vec![0f32; vq_src.len()];
    ocl.read_buffer(&b_vq_d, &mut gpu_vq)?;
    for tok in 0..vq_t {
        for qkv in 0..3 {
            for hd_i in 0..vq_h {
                for dm in 0..vq_d {
                    let s_idx = ((tok * vq_h + hd_i) * 3 + qkv) * vq_d + dm;
                    let d_idx = ((tok * 3 + qkv) * vq_h + hd_i) * vq_d + dm;
                    if gpu_vq[d_idx] != vq_src[s_idx] {
                        return Err(Error::Invalid("OpenCL video_qkv_reorder parity failure"));
                    }
                }
            }
        }
    }

    let (ln_h, ln_tok) = (2048usize, 5usize);
    let ln_x: Vec<f32> = (0..ln_tok * ln_h).map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.1).collect();
    let ln_w: Vec<f32> = (0..ln_h).map(|i| 0.75 + (i % 13) as f32 * 0.05).collect();
    let ln_b: Vec<f32> = (0..ln_h).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let mut b_ln_x = ocl.new_ro_buf();
    let mut b_ln_w = ocl.new_ro_buf();
    let mut b_ln_b = ocl.new_ro_buf();
    let mut b_ln_y = ocl.new_buf();
    b_ln_x.ensure(ln_x.len() * 4)?;
    b_ln_w.ensure(ln_w.len() * 4)?;
    b_ln_b.ensure(ln_b.len() * 4)?;
    b_ln_y.ensure(ln_x.len() * 4)?;
    b_ln_x.write_sync(&ln_x)?;
    b_ln_w.write_sync(&ln_w)?;
    b_ln_b.write_sync(&ln_b)?;
    ocl.launch_layernorm(b_ln_x.mem, b_ln_y.mem, b_ln_w.mem, b_ln_b.mem, ln_h as u32, 1e-5, ln_tok as u32)?;
    let mut gpu_ln = vec![0f32; ln_x.len()];
    ocl.read_buffer(&b_ln_y, &mut gpu_ln)?;
    let mut ln_max_err = 0.0f32;
    for t in 0..ln_tok {
        let sl = &ln_x[t * ln_h..(t + 1) * ln_h];
        let mean = sl.iter().map(|&v| f64::from(v)).sum::<f64>() / ln_h as f64;
        let var = sl
            .iter()
            .map(|&v| {
                let d = f64::from(v) - mean;
                d * d
            })
            .sum::<f64>()
            / ln_h as f64;
        let inv = (var + 1e-5).sqrt().recip();
        for j in 0..ln_h {
            let exp = ((f64::from(sl[j]) - mean) * inv) as f32 * ln_w[j] + ln_b[j];
            ln_max_err = ln_max_err.max((gpu_ln[t * ln_h + j] - exp).abs());
        }
    }
    if ln_max_err > 1e-5 {
        return Err(Error::Invalid("OpenCL layernorm parity failure"));
    }

    // 12. rupokar_mh_attention_indexed_64 + clEnqueueCopyBuffer (non-contiguous ring slots across tile boundaries)
    let (ix_slots, ix_heads, ix_hd) = (40usize, 4usize, 64usize);
    let ix_inner = ix_heads * ix_hd;
    let ix_row3 = ix_inner * 3;
    let ix_qkv: Vec<f32> = (0..ix_slots * ix_row3).map(|i| (((i * 29) % 53) as f32 - 26.0) * 0.04).collect();
    let ix_q: Vec<u32> = vec![3, 17, 1, 29, 8, 35, 12, 0, 22, 14, 38, 6, 25, 19, 31, 9, 4, 27, 11];
    let ix_k: Vec<u32> = vec![
        3, 17, 1, 29, 8, 35, 12, 0, 22, 14, 38, 6, 25, 19, 31, 9, 4, 27, 11, 39, 37, 36, 2, 5, 34,
    ];
    let mut ix_idx_all = ix_q.clone();
    let ix_k_off = ix_idx_all.len() as u32;
    ix_idx_all.extend_from_slice(&ix_k);
    let mut b_ix_src = ocl.new_ro_buf();
    let mut b_ix_ring = ocl.new_buf();
    let mut b_ix_out = ocl.new_buf();
    let mut b_ix_idx = ocl.new_ro_buf();
    b_ix_src.ensure(ix_qkv.len() * 4)?;
    b_ix_ring.ensure(ix_qkv.len() * 4)?;
    b_ix_out.ensure(ix_slots * ix_inner * 4)?;
    b_ix_idx.ensure(ix_idx_all.len() * 4)?;
    b_ix_src.write_sync(&ix_qkv)?;
    b_ix_out.write_sync(&vec![0f32; ix_slots * ix_inner])?;
    b_ix_idx.write_sync(&ix_idx_all)?;
    ocl.copy_buffer(b_ix_src.mem, 0, b_ix_ring.mem, 0, ix_qkv.len() * 4)?;
    let ix_scale = (ix_hd as f64).sqrt().recip();
    ocl.launch_mh_attention_indexed_64(
        b_ix_ring.mem,
        b_ix_out.mem,
        b_ix_idx.mem,
        0,
        ix_q.len() as u32,
        ix_k_off,
        ix_k.len() as u32,
        ix_heads as u32,
        ix_scale as f32,
    )?;
    let mut gpu_ix_out = vec![0f32; ix_slots * ix_inner];
    ocl.read_buffer(&b_ix_out, &mut gpu_ix_out)?;
    let mut cpu_ix_out = vec![0f32; ix_slots * ix_inner];
    for &qr in &ix_q {
        let q_row = qr as usize;
        for hd_idx in 0..ix_heads {
            let off = hd_idx * ix_hd;
            let q = &ix_qkv[q_row * ix_row3 + off..q_row * ix_row3 + off + ix_hd];
            let dst = &mut cpu_ix_out[q_row * ix_inner + off..q_row * ix_inner + off + ix_hd];
            let mut mx = f64::NEG_INFINITY;
            let mut z = 0f64;
            for &kr in &ix_k {
                let k_row = kr as usize;
                let k = &ix_qkv[k_row * ix_row3 + ix_inner + off..k_row * ix_row3 + ix_inner + off + ix_hd];
                let v = &ix_qkv[k_row * ix_row3 + 2 * ix_inner + off..k_row * ix_row3 + 2 * ix_inner + off + ix_hd];
                let sc = q.iter().zip(k).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() * ix_scale;
                let m = mx.max(sc);
                let old = (mx - m).exp();
                let cur = (sc - m).exp();
                z = z * old + cur;
                for (o, &val) in dst.iter_mut().zip(v) {
                    *o = (f64::from(*o) * old + f64::from(val) * cur) as f32;
                }
                mx = m;
            }
            for o in dst {
                *o = (f64::from(*o) / z) as f32;
            }
        }
    }
    let attn_indexed_max_err = max_diff(&gpu_ix_out, &cpu_ix_out);
    if attn_indexed_max_err > 1e-4 {
        return Err(Error::Invalid("OpenCL mh_attention_indexed_64 parity failure"));
    }

    // 10c. SVDQuant W4A8 group-256 (prep + DP4A + DPAS64 + BF16 rank-32 LoRA add) parity vs FP64 CPU ref
    let (svd_dp4a_max_err, svd_dpas_vs_dp4a_max_err, bf16_lora_max_err) = {
        let (stoks, scols, srows, srank) = (70usize, 512usize, 48usize, 32usize);
        let sgroups = scols / 256;
        let x_host: Vec<f32> = (0..stoks * scols).map(|i| (((i * 19 + 7) % 41) as f32 - 20.0) * 0.05).collect();
        let ss_bf16: Vec<u16> = (0..scols)
            .map(|c| {
                let v = 0.75f32 + ((c * 13) % 17) as f32 * 0.1;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let qw_host: Vec<u8> = (0..srows * (scols / 2)).map(|i| ((i * 53 + 11) & 0xff) as u8).collect();
        // F16 scales using clean power-of-2 / exact half values: 0x3000=0.125, 0x2c00=0.0625, 0x2e00=0.09375, 0x3200=0.1875
        let f16_pool: [u16; 4] = [0x3000, 0x2c00, 0x2e00, 0x3200];
        let ws_f16: Vec<u16> = (0..srows * sgroups).map(|i| f16_pool[(i * 7 + 1) & 3]).collect();
        let ld_bf16: Vec<u16> = (0..srank * scols)
            .map(|i| ((((i * 11) % 23) as f32 - 11.0) * 0.02).to_bits() >> 16)
            .map(|u| u as u16)
            .collect();
        let lu_bf16: Vec<u16> = (0..srows * srank)
            .map(|i| ((((i * 17) % 19) as f32 - 9.0) * 0.03).to_bits() >> 16)
            .map(|u| u as u16)
            .collect();

        let mut b_x = ocl.new_ro_buf();
        let mut b_ss = ocl.new_ro_buf();
        let mut b_sm = ocl.new_buf();
        let mut b_act = ocl.new_buf();
        let mut b_sx = ocl.new_buf();
        let mut b_qw = ocl.new_ro_buf();
        let mut b_ws = ocl.new_ro_buf();
        let mut b_y_dp4a = ocl.new_buf();
        let mut b_y_dpas = ocl.new_buf();
        let mut b_ld = ocl.new_ro_buf();
        let mut b_lu = ocl.new_ro_buf();
        let mut b_lt = ocl.new_buf();
        b_x.ensure(x_host.len() * 4)?;
        b_ss.ensure(ss_bf16.len() * 2)?;
        b_sm.ensure(x_host.len() * 4)?;
        b_act.ensure(x_host.len())?;
        b_sx.ensure(stoks * sgroups * 4)?;
        b_qw.ensure(qw_host.len())?;
        b_ws.ensure(ws_f16.len() * 2)?;
        b_y_dp4a.ensure(stoks * srows * 4)?;
        b_y_dpas.ensure(stoks * srows * 4)?;
        b_ld.ensure(ld_bf16.len() * 2)?;
        b_lu.ensure(lu_bf16.len() * 2)?;
        b_lt.ensure(stoks * srank * 4)?;
        b_x.write_sync(&x_host)?;
        b_ss.write_sync(&ss_bf16)?;
        b_qw.write_sync(&qw_host)?;
        b_ws.write_sync(&ws_f16)?;
        b_ld.write_sync(&ld_bf16)?;
        b_lu.write_sync(&lu_bf16)?;

        ocl.launch_svdquant_prep(b_x.mem, b_ss.mem, b_sm.mem, b_act.mem, b_sx.mem, 0, scols as u32, stoks as u32)?;
        ocl.launch_svdquant_w4a8(
            b_qw.mem, b_ws.mem, b_act.mem, b_sx.mem, b_y_dp4a.mem, 0, srows as u32, scols as u32, stoks as u32,
            srows as u32, 0, true,
        )?;
        ocl.launch_svdquant_w4a8(
            b_qw.mem, b_ws.mem, b_act.mem, b_sx.mem, b_y_dpas.mem, 0, srows as u32, scols as u32, stoks as u32,
            srows as u32, 0, false,
        )?;
        let mut y_dp4a = vec![0f32; stoks * srows];
        let mut y_dpas = vec![0f32; stoks * srows];
        ocl.read_buffer(&b_y_dp4a, &mut y_dp4a)?;
        ocl.read_buffer(&b_y_dpas, &mut y_dpas)?;
        let dpas_diff = max_diff(&y_dp4a, &y_dpas);
        if dpas_diff > 1e-4 {
            return Err(Error::Invalid("OpenCL svdquant DPAS64 vs DP4A mismatch"));
        }

        // Now add scaled BF16 rank-32 LoRA onto b_y_dpas
        ocl.launch_bf16_gemm_add(
            b_ld.mem, b_sm.mem, b_lt.mem, 0, 0, srank as u32, scols as u32, stoks as u32, srank as u32, 0, 1.0, false,
        )?;
        ocl.launch_bf16_gemm_add(
            b_lu.mem, b_lt.mem, b_y_dpas.mem, 0, 0, srows as u32, srank as u32, stoks as u32, srows as u32, 0, 0.5, true,
        )?;
        let mut y_total_gpu = vec![0f32; stoks * srows];
        ocl.read_buffer(&b_y_dpas, &mut y_total_gpu)?;

        // CPU FP64 reference
        let mut y_q_cpu = vec![0f32; stoks * srows];
        let mut y_tot_cpu = vec![0f32; stoks * srows];
        let mut sm_cpu = vec![0f32; stoks * scols];
        let mut qx_cpu = vec![0i8; stoks * scols];
        let mut sx_cpu = vec![0f32; stoks * sgroups];
        for t in 0..stoks {
            for g in 0..sgroups {
                let mut v = [0f32; 256];
                for j in 0..256 {
                    let c_idx = g * 256 + j;
                    let ss = f32::from_bits((ss_bf16[c_idx] as u32) << 16);
                    let s = x_host[t * scols + c_idx] / ss;
                    sm_cpu[t * scols + c_idx] = s;
                    v[j] = s;
                }
                for stage in 0..8 {
                    let stride = 1usize << stage;
                    for p in 0..128 {
                        let pair = ((p >> stage) << (stage + 1)) + (p & (stride - 1));
                        let a = v[pair];
                        let b = v[pair + stride];
                        v[pair] = a + b;
                        v[pair + stride] = a - b;
                    }
                }
                let mut amax = 0f32;
                for x in &mut v {
                    *x *= 0.0625;
                    amax = amax.max(x.abs());
                }
                let sc = (amax / 127.0).clamp(1e-7, 65504.0);
                sx_cpu[t * sgroups + g] = sc;
                for j in 0..256 {
                    qx_cpu[t * scols + g * 256 + j] = (v[j] / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        for t in 0..stoks {
            let mut lt = vec![0f64; srank];
            for r in 0..srank {
                let mut acc = 0f64;
                for c_idx in 0..scols {
                    let w = f32::from_bits((ld_bf16[r * scols + c_idx] as u32) << 16) as f64;
                    acc += w * sm_cpu[t * scols + c_idx] as f64;
                }
                lt[r] = acc;
            }
            for row in 0..srows {
                let mut fsum = 0f64;
                for g in 0..sgroups {
                    let mut isum = 0i32;
                    for j in 0..256 {
                        let c_idx = g * 256 + j;
                        let byte = qw_host[row * (scols / 2) + (c_idx / 2)];
                        let nib = if c_idx % 2 == 0 { byte & 0xf } else { byte >> 4 } as i32;
                        let w4 = if nib >= 8 { nib - 16 } else { nib };
                        isum += w4 * qx_cpu[t * scols + c_idx] as i32;
                    }
                    let ws = crate::checkpoint::half(ws_f16[row * sgroups + g]) as f64;
                    fsum += (isum as f64) * ws * (sx_cpu[t * sgroups + g] as f64);
                }
                y_q_cpu[t * srows + row] = fsum as f32;
                let mut lsum = 0f64;
                for r in 0..srank {
                    let w = f32::from_bits((lu_bf16[row * srank + r] as u32) << 16) as f64;
                    lsum += w * lt[r];
                }
                y_tot_cpu[t * srows + row] = (fsum + 0.5 * lsum) as f32;
            }
        }
        let q_err = max_diff(&y_dp4a, &y_q_cpu);
        let tot_err = max_diff(&y_total_gpu, &y_tot_cpu);
        if q_err > 1e-3 || tot_err > 1e-3 {
            return Err(Error::Invalid("OpenCL svdquant W4A8/LoRA CPU parity failure"));
        }
        (q_err, dpas_diff, tot_err)
    };

    // 11. Warm GPU microbenchmarks for tuning targets:
    //     (a) HD FA2 kernel (tokens=1896, heads=42, head_dim=128)
    //     (b) Up-proj W8A8 DP4A GEMM (rows=16384, cols=2048, tokens=581)
    let fa2_1896_h42_d128_ms = {
        let (b_tok, b_heads, b_hd) = (1896usize, 42usize, 128usize);
        let b_inner = b_heads * b_hd;
        let b_qkv_stride = b_inner * 3;
        let fa_host: Vec<f32> = (0..b_tok * b_qkv_stride).map(|i| (((i * 17) % 31) as f32 - 15.0) * 0.015).collect();
        let mut b_fa_qkv = ocl.new_ro_buf();
        let mut b_fa_out = ocl.new_buf();
        b_fa_qkv.ensure(fa_host.len() * 4)?;
        b_fa_out.ensure(b_tok * b_inner * 4)?;
        b_fa_qkv.write_sync(&fa_host)?;
        let scale = (b_hd as f64).sqrt().recip() as f32;
        ocl.launch_mh_attention_flash(b_fa_qkv.mem, b_fa_out.mem, b_tok as u32, b_heads as u32, b_hd as u32, scale)?;
        ocl.finish()?;
        let mut min_ms = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            ocl.launch_mh_attention_flash(
                b_fa_qkv.mem,
                b_fa_out.mem,
                b_tok as u32,
                b_heads as u32,
                b_hd as u32,
                scale,
            )?;
            ocl.finish()?;
            min_ms = min_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        drop((b_fa_qkv, b_fa_out, fa_host));
        min_ms
    };
    // 12. Spark-H3/SpargeAttn block-sparse FA2 exactness gate (tau=1e9 -> 100% dense parity) + 124f 5635-token benchmark
    let (sparse_attn_exact_max_err, fa2_5635_dense_ms, fa2_5635_sparse_ms) = {
        let (st, sh, sd) = (193usize, 4usize, 128usize);
        let sinner = sh * sd;
        let sqkv: Vec<f32> = (0..st * 3 * sinner)
            .map(|i| (((i.wrapping_mul(1103515245).wrapping_add(12345)) & 0xFFFF) as f32 / 32768.0 - 1.0) * 0.5)
            .collect();
        let sscale = (sd as f64).sqrt().recip() as f32;
        let mut b_qkv = ocl.new_ro_buf();
        let mut b_km = ocl.new_buf();
        let mut b_kr = ocl.new_buf();
        let mut b_out_dense = ocl.new_buf();
        let mut b_out_sparse = ocl.new_buf();
        b_qkv.ensure(sqkv.len() * 4)?;
        b_km.ensure(sh * st.div_ceil(16) * sd * 4)?;
        b_kr.ensure(sh * st.div_ceil(16) * 4)?;
        b_out_dense.ensure(st * sinner * 4)?;
        b_out_sparse.ensure(st * sinner * 4)?;
        b_qkv.write_sync(&sqkv)?;
        ocl.launch_mh_attention_f64(b_qkv.mem, b_out_dense.mem, st as u32, sh as u32, sd as u32, sscale)?;
        ocl.launch_k_block_mean(b_qkv.mem, b_km.mem, b_kr.mem, st as u32, sh as u32, sd as u32)?;
        ocl.launch_mh_attention_sparse(b_qkv.mem, b_km.mem, b_kr.mem, b_out_sparse.mem, st as u32, sh as u32, sscale, 32, 1e9)?;
        ocl.finish()?;
        let mut out_d = vec![0.0f32; st * sinner];
        let mut out_s = vec![0.0f32; st * sinner];
        b_out_dense.read_sync(&mut out_d)?;
        b_out_sparse.read_sync(&mut out_s)?;
        let exact_err = out_d.iter().zip(&out_s).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        if exact_err > 2e-6 {
            return Err(Error::Invalid("sparse attention tau=1e9 parity mismatch"));
        }
        drop((b_qkv, b_km, b_kr, b_out_dense, b_out_sparse, sqkv, out_d, out_s));

        let (bt, bh, bd) = (5635usize, 56usize, 128usize);
        let binner = bh * bd;
        let mut bqkv = vec![0.0f32; bt * 3 * binner];
        for t in 0..bt {
            let blk = t / 16;
            let base = t * 3 * binner;
            for h in 0..bh {
                let c0 = (blk + h) % 128;
                let c1 = (blk / 8 + h * 3) % 128;
                bqkv[base + h * bd + c0] = 10.0;
                bqkv[base + h * bd + c1] = 3.0;
                bqkv[base + binner + h * bd + c0] = 10.0;
                bqkv[base + binner + h * bd + c1] = 3.0;
                bqkv[base + 2 * binner + h * bd + (t % 128)] = 1.0;
            }
        }
        let bscale = (bd as f64).sqrt().recip() as f32;
        let mut bm_qkv = ocl.new_ro_buf();
        let mut bm_km = ocl.new_buf();
        let mut bm_kr = ocl.new_buf();
        let mut bm_out = ocl.new_buf();
        bm_qkv.ensure(bqkv.len() * 4)?;
        bm_km.ensure(bh * bt.div_ceil(16) * bd * 4)?;
        bm_kr.ensure(bh * bt.div_ceil(16) * 4)?;
        bm_out.ensure(bt * binner * 4)?;
        bm_qkv.write_sync(&bqkv)?;
        ocl.launch_mh_attention_flash(bm_qkv.mem, bm_out.mem, bt as u32, bh as u32, bd as u32, bscale)?;
        ocl.finish()?;
        let t_d = Instant::now();
        ocl.launch_mh_attention_flash(bm_qkv.mem, bm_out.mem, bt as u32, bh as u32, bd as u32, bscale)?;
        ocl.finish()?;
        let dense_ms = t_d.elapsed().as_secs_f64() * 1000.0;
        ocl.launch_k_block_mean(bm_qkv.mem, bm_km.mem, bm_kr.mem, bt as u32, bh as u32, bd as u32)?;
        ocl.launch_mh_attention_sparse(bm_qkv.mem, bm_km.mem, bm_kr.mem, bm_out.mem, bt as u32, bh as u32, bscale, 720, 4.0)?;
        ocl.finish()?;
        let t_s = Instant::now();
        ocl.launch_k_block_mean(bm_qkv.mem, bm_km.mem, bm_kr.mem, bt as u32, bh as u32, bd as u32)?;
        ocl.launch_mh_attention_sparse(bm_qkv.mem, bm_km.mem, bm_kr.mem, bm_out.mem, bt as u32, bh as u32, bscale, 720, 4.0)?;
        ocl.finish()?;
        let sparse_ms = t_s.elapsed().as_secs_f64() * 1000.0;
        drop((bm_qkv, bm_km, bm_kr, bm_out, bqkv));
        (exact_err, dense_ms, sparse_ms)
    };
    let w8_16384x2048_t581_ms = {
        let (bw_rows, bw_cols, bw_tok) = (16384usize, 2048usize, 581usize);
        let bw_w = vec![17i8; bw_rows * bw_cols];
        let bw_a = vec![11i8; bw_tok * bw_cols];
        let bw_ws = vec![0.02f32; bw_rows];
        let bw_as = vec![0.5f32; bw_tok];
        let bw_b = vec![0.01f32; bw_rows];
        let mut b_bw = ocl.new_ro_buf();
        let mut b_bws = ocl.new_ro_buf();
        let mut b_ba = ocl.new_ro_buf();
        let mut b_bas = ocl.new_ro_buf();
        let mut b_bb = ocl.new_ro_buf();
        let mut b_by = ocl.new_buf();
        b_bw.ensure(bw_w.len())?;
        b_bws.ensure(bw_ws.len() * 4)?;
        b_ba.ensure(bw_a.len())?;
        b_bas.ensure(bw_as.len() * 4)?;
        b_bb.ensure(bw_b.len() * 4)?;
        b_by.ensure(bw_tok * bw_rows * 4)?;
        b_bw.write_sync(&bw_w)?;
        b_bws.write_sync(&bw_ws)?;
        b_ba.write_sync(&bw_a)?;
        b_bas.write_sync(&bw_as)?;
        b_bb.write_sync(&bw_b)?;
        ocl.launch_w8_gemm(
            b_bw.mem,
            b_bws.mem,
            b_ba.mem,
            b_bas.mem,
            b_bb.mem,
            b_by.mem,
            bw_rows as u32,
            bw_cols as u32,
            bw_tok as u32,
            bw_rows as u32,
            0,
            1,
        )?;
        ocl.finish()?;
        let mut min_ms = f64::MAX;
        for _ in 0..3 {
            let t0 = Instant::now();
            ocl.launch_w8_gemm(
                b_bw.mem,
                b_bws.mem,
                b_ba.mem,
                b_bas.mem,
                b_bb.mem,
                b_by.mem,
                bw_rows as u32,
                bw_cols as u32,
                bw_tok as u32,
                bw_rows as u32,
                0,
                1,
            )?;
            ocl.finish()?;
            min_ms = min_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        drop((b_bw, b_bws, b_ba, b_bas, b_bb, b_by, bw_w, bw_a));
        min_ms
    };

    let upscaler_kernels_max_err = {
        let (ut, uh, uw, uc) = (2usize, 3usize, 4usize, 64usize);
        let upix = ut * uh * uw;
        let x_up: Vec<f32> = (0..upix * uc).map(|i| ((i * 29 % 71) as f32 - 35.0) * 0.05).collect();
        let gw: Vec<f32> = (0..uc).map(|i| 0.7 + (i % 11) as f32 * 0.04).collect();
        let gb: Vec<f32> = (0..uc).map(|i| ((i % 9) as f32 - 4.0) * 0.03).collect();
        let mut b_x = ocl.new_ro_buf();
        let mut b_p = ocl.new_buf();
        let mut b_s = ocl.new_buf();
        let mut b_w = ocl.new_ro_buf();
        let mut b_b = ocl.new_ro_buf();
        let mut b_y = ocl.new_buf();
        b_x.ensure(x_up.len() * 4)?;
        b_p.ensure(32 * 2 * 4)?;
        b_s.ensure(32 * 2 * 4)?;
        b_w.ensure(uc * 4)?;
        b_b.ensure(uc * 4)?;
        b_y.ensure(x_up.len() * 4)?;
        b_x.write_sync(&x_up)?;
        b_w.write_sync(&gw)?;
        b_b.write_sync(&gb)?;
        ocl.launch_groupnorm32_silu(b_x.mem, b_p.mem, b_s.mem, b_w.mem, b_b.mem, b_y.mem, upix as u32, uc as u32, upix as u32, 1, 1e-5)?;
        let mut got_gn = vec![0.0f32; x_up.len()];
        ocl.read_buffer(&b_y, &mut got_gn)?;
        let mut err_up = 0.0f32;
        let gs = uc / 32;
        for g in 0..32 {
            let mut sum = 0.0f64;
            let mut sq = 0.0f64;
            for p in 0..upix {
                for d in 0..gs {
                    let v = f64::from(x_up[p * uc + g * gs + d]);
                    sum += v;
                    sq += v * v;
                }
            }
            let n = (upix * gs) as f64;
            let mean = sum / n;
            let inv = (sq / n - mean * mean + 1e-5).sqrt().recip();
            for p in 0..upix {
                for d in 0..gs {
                    let c = g * gs + d;
                    let nrm = ((f64::from(x_up[p * uc + c]) - mean) * inv) as f32 * gw[c] + gb[c];
                    let silu_ref = nrm / (1.0 + (-nrm).exp());
                    err_up = err_up.max((got_gn[p * uc + c] - silu_ref).abs());
                }
            }
        }
        // Temporal dwconv + bilinear resize parity
        let (out_h, out_w) = (uh * 2, uw * 2);
        let mut b_res = ocl.new_buf();
        b_res.ensure(ut * out_h * out_w * uc * 4)?;
        ocl.launch_bilinear_resize_3d(b_x.mem, b_res.mem, ut as u32, uh as u32, uw as u32, uc as u32, out_h as u32, out_w as u32)?;
        let mut got_res = vec![0.0f32; ut * out_h * out_w * uc];
        ocl.read_buffer(&b_res, &mut got_res)?;
        for t in 0..ut {
            for r in 0..out_h {
                let sy = ((r as f32 + 0.5) * uh as f32 / out_h as f32 - 0.5).max(0.0);
                let top = (sy as usize).min(uh - 1);
                let bot = (top + 1).min(uh - 1);
                let dy = sy - top as f32;
                for col in 0..out_w {
                    let sx = ((col as f32 + 0.5) * uw as f32 / out_w as f32 - 0.5).max(0.0);
                    let left = (sx as usize).min(uw - 1);
                    let right = (left + 1).min(uw - 1);
                    let dx = sx - left as f32;
                    for c in 0..uc {
                        let at = |yy: usize, xx: usize| x_up[((t * uh + yy) * uw + xx) * uc + c];
                        let u = at(top, left) + (at(top, right) - at(top, left)) * dx;
                        let l = at(bot, left) + (at(bot, right) - at(bot, left)) * dx;
                        let ref_v = u + (l - u) * dy;
                        let got_v = got_res[((t * out_h + r) * out_w + col) * uc + c];
                        err_up = err_up.max((got_v - ref_v).abs());
                    }
                }
            }
        }
        drop((b_x, b_p, b_s, b_w, b_b, b_y, b_res));
        if err_up > 1e-4 {
            return Err(Error::Invalid("OpenCL upscaler kernel parity failure"));
        }
        err_up
    };

    Ok(serde_json::json!({
        "all_11_kernels_passed": true,
        "rmsnorm_modulate_max_err": rms_max_err,
        "convrot_rot_max_err": cr_rot_err,
        "convrot_act_mismatches": act_mismatch,
        "scale_dots_exact": true,
        "qk_norm_rope_max_err": qk_max_err,
        "mh_attention_flash_max_err": attn_max_err,
        "mh_attention_f64_max_err": attn_f64_max_err,
        "swiglu_max_err": sw_err,
        "gated_add_max_err": ga_err,
        "dense_gemm_max_err": dense_max_err,
        "w8_gemm_max_err": w8_max_err,
        "video_qkv_reorder_exact": true,
        "layernorm_max_err": ln_max_err,
        "mh_attention_indexed_64_max_err": attn_indexed_max_err,
        "svdquant_dp4a_max_err": svd_dp4a_max_err,
        "svdquant_dpas_vs_dp4a_max_err": svd_dpas_vs_dp4a_max_err,
        "svdquant_total_with_bf16_lora_max_err": bf16_lora_max_err,
        "min_sub_group_size": ocl.info().min_sub_group_size,
        "dpas_sg16_active": ocl.dpas_available(),
        "fa2_1896_h42_d128_ms": fa2_1896_h42_d128_ms,
        "fa2_50blocks_est_s": fa2_1896_h42_d128_ms * 50.0 / 1000.0,
        "sparse_attn_exact_max_err": sparse_attn_exact_max_err,
        "fa2_5635_dense_ms": fa2_5635_dense_ms,
        "fa2_5635_sparse_ms": fa2_5635_sparse_ms,
        "fa2_5635_speedup": fa2_5635_dense_ms / fa2_5635_sparse_ms.max(1e-6),
        "w8_16384x2048_t581_ms": w8_16384x2048_t581_ms,
        "upscaler_kernels_max_err": upscaler_kernels_max_err,
    }))
}
