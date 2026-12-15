//! Full-GPU H3 transformer denoiser & sampler dispatch on CUDA.
//! Keeps activations, RMSNorm, AdaLN, ConvRot+INT8 quant, packed dp4a GEMM,
//! Q/K norm + 3D RoPE, online-softmax attention, SwiGLU, gated residuals, and
//! final projections resident on the device stream without per-block syncs.

use crate::{
    checkpoint::{Checkpoint, Error},
    cuda::{Buffer, Cuda, RawTensorKeyRange},
    h3_block::Geometry,
    h3_denoiser::{
        audio_pack, patchify, positions_for_refs, ref_patch_rows, ref_tokens, Input, Output, StageTiming,
        REF_NOISE_AUG,
    },
    packed::PackedLinear,
    packed_gpu::{PackedPlan, PackedTileKey},
    pdd::Pdd,
};
use std::time::Instant;

const H: usize = 5376;
const INNER: usize = 7168;
const MAX_QKV: usize = 3 * INNER;
const FFN: usize = 14336;
const MAX_PROJ: usize = 2 * FFN;
const MAX_GPU_TOKENS: usize = 16384;

fn bad() -> Error {
    Error::Invalid("H3 CUDA full execution contract")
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
    hidden: Buffer,
    norm: Buffer,
    proj: Buffer,
    mid: Buffer,
    rot_tmp: Buffer,
    act: Buffer,
    act_scale: Buffer,
    dots: Buffer,
    modulation: Buffer,
    coords: Buffer,
    rows: Buffer,
    cos_sin: Buffer,
    fallback: Buffer,
    bias_fallback: Buffer,
    // Distinct scope-owned slots: all four normalization vectors are live simultaneously.
    norm_slots: [Buffer; 4],
    final_norm_slot: Buffer,
    dots_cap_elems: usize,
    ffn_chunk_tokens: usize,
}

impl DeviceArena {
    fn new(cuda: &mut Cuda, tokens: usize) -> Result<Self, Error> {
        let mut hidden = Buffer::new();
        let mut norm = Buffer::new();
        let mut proj = Buffer::new();
        let mut mid = Buffer::new();
        let mut rot_tmp = Buffer::new();
        let mut act = Buffer::new();
        let mut act_scale = Buffer::new();
        let mut dots = Buffer::new();
        let mut modulation = Buffer::new();
        let mut coords = Buffer::new();
        let mut rows = Buffer::new();
        let mut cos_sin = Buffer::new();

        let ffn_chunk_tokens = crate::phase_memory::dit_ffn_chunk_tokens(tokens)?;
        let p_elems = tokens
            .checked_mul(MAX_QKV)
            .ok_or(Error::Budget)?
            .max(ffn_chunk_tokens.checked_mul(MAX_PROJ).ok_or(Error::Budget)?);
        let m_elems = tokens
            .checked_mul(INNER)
            .ok_or(Error::Budget)?
            .max(ffn_chunk_tokens.checked_mul(FFN).ok_or(Error::Budget)?);
        let h_bytes = tokens.checked_mul(H * 4).ok_or(Error::Budget)?;
        let p_bytes = p_elems.checked_mul(4).ok_or(Error::Budget)?;
        let m_bytes = m_elems.checked_mul(4).ok_or(Error::Budget)?;
        let a_bytes = m_elems;
        let sc_bytes = tokens.checked_mul(4).ok_or(Error::Budget)?;
        let dots_elems = crate::phase_memory::dit_dot_elems(tokens)?;
        let dots_bytes = dots_elems.checked_mul(4).ok_or(Error::Budget)?;
        let mod_bytes = 4 * 18 * H * 4;
        let cs_bytes = tokens.checked_mul(48 * 2 * 4).ok_or(Error::Budget)?;

        hidden.ensure(h_bytes)?;
        norm.ensure(h_bytes)?;
        proj.ensure(p_bytes)?;
        mid.ensure(m_bytes)?;
        rot_tmp.ensure(m_bytes)?;
        act.ensure(a_bytes)?;
        act_scale.ensure(sc_bytes)?;
        dots.ensure(dots_bytes)?;
        modulation.ensure(mod_bytes)?;
        coords.ensure(4 * 16 * 4)?;
        rows.ensure(sc_bytes)?;
        cos_sin.ensure(cs_bytes)?;

        let mut norm_slots = std::array::from_fn::<_, 4, _>(|_| Buffer::new());
        for (slot, elems) in norm_slots.iter_mut().zip([H, H, 128, 128]) {
            slot.ensure(elems * 4)?;
        }
        let mut final_norm_slot = Buffer::new();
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
        cuda.set_arena_bytes(total);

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
            fallback: Buffer::new(),
            bias_fallback: Buffer::new(),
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
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    p: &PackedLinear,
    x_ptr: u64,
    y_ptr: u64,
    tokens: usize,
) -> Result<(), Error> {
    let l = p.layout;
    cuda.launch_convrot_quant(
        x_ptr,
        arena.rot_tmp.ptr,
        arena.act.ptr,
        arena.act_scale.ptr,
        l.cols as u32,
        tokens as u32,
    )?;
    let lut = p.build_lut_box();
    let d_lut = cuda.ensure_lut(&lut)?;
    let cname = format!("{}.weight_s_channel", p.prefix());
    let d_ch = cuda.ensure_checkpoint_f32(c, &cname, l.rows, &mut arena.bias_fallback)?;

    let stride = l.cols * l.bits / 8;
    let groups = l.cols / l.group;
    let max_tile_by_dots = (arena.dots_cap_elems / tokens.max(1)).min(l.rows).max(1);
    let max_tile_by_staging = (cuda.budget.max(stride + groups) / (stride + groups)).min(l.rows).max(1);
    let tile = if (l.rows * (stride + groups)) <= cuda.budget {
        l.rows.min(max_tile_by_dots)
    } else {
        max_tile_by_staging.min(max_tile_by_dots)
    };
    if tile == 0 {
        return Err(Error::Budget);
    }

    let qname = format!("{}.weight", p.prefix());
    let sname = format!("{}.weight_s_rel", p.prefix());
    let q_off = c.tensor_file_offset(&qname)?;
    let s_off = c.tensor_file_offset(&sname)?;
    let checkpoint_id = c.instance_id();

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
        let (dw, ds) = cuda.ensure_packed_tile_ptrs(
            c,
            (&qname, (base * stride) as u64),
            (&sname, (base * groups) as u64),
            key,
            plan,
        )?;
        cuda.launch_packed_dot_device(plan, dw, ds, arena.act.ptr, d_lut, arena.dots.ptr, tokens as u32)?;
        cuda.launch_scale_dots(
            arena.dots.ptr,
            d_ch,
            arena.act_scale.ptr,
            y_ptr,
            n as u32,
            base as u32,
            l.rows as u32,
            tokens as u32,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dense(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    prefix: &str,
    has_bias: bool,
    x_ptr: u64,
    cols: usize,
    y_ptr: u64,
    rows: usize,
    tokens: usize,
) -> Result<(), Error> {
    let wname = format!("{prefix}.weight");
    let info = c.tensors().get(&wname).ok_or(Error::Missing)?;
    if info.shape != [rows, cols] {
        return Err(bad());
    }
    let (dtype_code, elem_bytes) = dense_dtype_code(&info.dtype)?;
    // Block AdaLN uses the reference's separate FP32 multiply/add; other dense layers use FP64 accumulation.
    let dtype_code =
        dtype_code | if prefix.starts_with("blocks.") && prefix.ends_with(".adaln_proj.linear") { 4 } else { 0 };
    let row_bytes = cols.checked_mul(elem_bytes).ok_or(Error::Budget)?;
    let total_bytes = rows.checked_mul(row_bytes).ok_or(Error::Budget)?;
    let w_file_off = c.tensor_file_offset(&wname)?;

    let d_bias = if has_bias {
        cuda.ensure_checkpoint_f32(c, &format!("{prefix}.bias"), rows, &mut arena.bias_fallback)?
    } else {
        0
    };

    if total_bytes <= cuda.budget {
        let dw = cuda.ensure_checkpoint_bytes(c, &wname, &mut arena.fallback)?;
        cuda.launch_dense_gemm(
            dw,
            x_ptr,
            d_bias,
            y_ptr,
            rows as u32,
            cols as u32,
            tokens as u32,
            dtype_code,
            rows as u32,
            0,
        )?;
    } else {
        let tile = (cuda.budget / row_bytes).min(rows);
        if tile == 0 {
            return Err(Error::Budget);
        }
        for base in (0..rows).step_by(tile) {
            let n = (rows - base).min(tile);
            let t_off = (base * row_bytes) as u64;
            let dw = cuda.ensure_raw_range(
                c,
                &wname,
                RawTensorKeyRange { file_offset: w_file_off + t_off, tensor_offset: t_off, len: n * row_bytes },
                &mut arena.fallback,
            )?;
            cuda.launch_dense_gemm(
                dw,
                x_ptr,
                d_bias,
                y_ptr,
                n as u32,
                cols as u32,
                tokens as u32,
                dtype_code,
                rows as u32,
                base as u32,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_linear(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    prefix: &str,
    has_bias: bool,
    x_ptr: u64,
    cols: usize,
    y_ptr: u64,
    rows: usize,
    tokens: usize,
    packed_count: &mut usize,
) -> Result<(), Error> {
    if c.tensors().contains_key(&format!("{prefix}.q_weight")) {
        return Err(Error::Invalid(
            "SVDQuant INT4 CUDA PTX is pending live NVIDIA qualification; use Ojon W4A8/W6A8 on CUDA or OpenCL for SVDQuant",
        ));
    }
    if c.tensors().contains_key(&format!("{prefix}.comfy_quant")) {
        if has_bias {
            return Err(Error::Unsupported);
        }
        let p = PackedLinear::open(c, prefix)?;
        if p.layout.cols != cols || p.layout.rows != rows {
            return Err(bad());
        }
        *packed_count += 1;
        run_packed(c, cuda, arena, &p, x_ptr, y_ptr, tokens)
    } else {
        run_dense(c, cuda, arena, prefix, has_bias, x_ptr, cols, y_ptr, rows, tokens)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_transformer_block(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    g: Geometry,
    prefix: &str,
    qkv_name: &str,
    out_name: &str,
    fc1_name: &str,
    fc2_name: &str,
    tokens: usize,
    packed_count: &mut usize,
) -> Result<(), Error> {
    let h = g.hidden;
    let inner = g.heads * g.head_dim;
    let row3 = 3 * inner;

    let d_n1 = cuda.ensure_checkpoint_f32(c, &format!("{prefix}.norm1.weight"), h, &mut arena.norm_slots[0])?;
    let d_n2 = cuda.ensure_checkpoint_f32(c, &format!("{prefix}.norm2.weight"), h, &mut arena.norm_slots[1])?;
    let d_qn =
        cuda.ensure_checkpoint_f32(c, &format!("{prefix}.attn.q_norm.weight"), g.head_dim, &mut arena.norm_slots[2])?;
    let d_kn =
        cuda.ensure_checkpoint_f32(c, &format!("{prefix}.attn.k_norm.weight"), g.head_dim, &mut arena.norm_slots[3])?;

    let (p_hidden, p_norm, p_proj, p_mid, p_mod, p_rows, p_cs) = (
        arena.hidden.ptr,
        arena.norm.ptr,
        arena.proj.ptr,
        arena.mid.ptr,
        arena.modulation.ptr,
        arena.rows.ptr,
        arena.cos_sin.ptr,
    );

    cuda.launch_rmsnorm_modulate(p_hidden, p_norm, d_n1, p_mod, p_rows, h as u32, 0, 1, 1e-5, tokens as u32)?;
    run_linear(c, cuda, arena, &format!("{prefix}.{qkv_name}"), false, p_norm, h, p_proj, row3, tokens, packed_count)?;
    cuda.launch_qk_norm_rope(
        p_proj,
        d_qn,
        d_kn,
        p_cs,
        g.heads as u32,
        g.head_dim as u32,
        g.rope_pairs as u32,
        1e-5,
        tokens as u32,
    )?;
    let attn_scale = (g.head_dim as f64).sqrt().recip();
    if cuda.fast_attention {
        cuda.launch_mh_attention_f32(
            p_proj,
            p_mid,
            tokens as u32,
            g.heads as u32,
            g.head_dim as u32,
            attn_scale as f32,
        )?;
    } else {
        cuda.launch_mh_attention(p_proj, p_mid, tokens as u32, g.heads as u32, g.head_dim as u32, attn_scale)?;
    }
    run_linear(c, cuda, arena, &format!("{prefix}.{out_name}"), false, p_mid, inner, p_norm, h, tokens, packed_count)?;
    cuda.launch_gated_add(p_hidden, p_norm, p_mod, p_rows, h as u32, 2, tokens as u32)?;

    cuda.launch_rmsnorm_modulate(p_hidden, p_norm, d_n2, p_mod, p_rows, h as u32, 3, 1, 1e-5, tokens as u32)?;
    let ffn_chunk = arena.ffn_chunk_tokens.min(tokens).max(1);
    for tok_off in (0..tokens).step_by(ffn_chunk) {
        let n_tok = (tokens - tok_off).min(ffn_chunk);
        let tok_bytes = tok_off.checked_mul(h).and_then(|v| v.checked_mul(4)).ok_or(Error::Budget)? as u64;
        let mut dummy_packed = 0usize;
        let pc1 = if tok_off == 0 { &mut *packed_count } else { &mut dummy_packed };
        run_linear(
            c,
            cuda,
            arena,
            &format!("{prefix}.{fc1_name}"),
            false,
            p_norm + tok_bytes,
            h,
            p_proj,
            2 * g.ffn,
            n_tok,
            pc1,
        )?;
        cuda.launch_swiglu(p_proj, p_mid, g.ffn as u32, n_tok as u32)?;
        let pc2 = if tok_off == 0 { &mut *packed_count } else { &mut dummy_packed };
        run_linear(
            c,
            cuda,
            arena,
            &format!("{prefix}.{fc2_name}"),
            false,
            p_mid,
            g.ffn,
            p_norm + tok_bytes,
            h,
            n_tok,
            pc2,
        )?;
    }
    cuda.launch_gated_add(p_hidden, p_norm, p_mod, p_rows, h as u32, 5, tokens as u32)?;
    Ok(())
}

fn refine_device(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    context: &[f32],
    packed_count: &mut usize,
) -> Result<(), Error> {
    let tokens = context.len() / 5120;
    // Use d_proj (sized tokens * 28672 floats >= tokens * 5120 floats) for condition_proj input.
    let mut ctx_buf = Buffer::new();
    let d_in = if tokens * 5120 <= tokens * MAX_PROJ {
        let byte_len = context.len() * 4;
        if byte_len > arena.proj.cap {
            return Err(Error::Budget);
        }
        status_put(&arena.proj, context)?;
        arena.proj.ptr
    } else {
        ctx_buf.ensure(context.len() * 4)?;
        ctx_buf.put_sync(context)?;
        ctx_buf.ptr
    };
    let p_hid = arena.hidden.ptr;
    run_linear(c, cuda, arena, "condition_proj", true, d_in, 5120, p_hid, H, tokens, packed_count)?;

    let mut m = vec![0f32; 6 * H];
    m[2 * H..3 * H].fill(1.0);
    m[5 * H..].fill(1.0);
    arena.modulation.put_sync(&m)?;
    let rows = vec![0u32; tokens];
    arena.rows.put_sync(&rows)?;

    let mut g = Geometry::h3();
    g.rope_pairs = 0;
    let mut i = 0usize;
    while c.tensors().contains_key(&format!("token_refiner.blocks.{i}.norm1.weight")) {
        if i >= 16 {
            return Err(bad());
        }
        run_transformer_block(
            c,
            cuda,
            arena,
            g,
            &format!("token_refiner.blocks.{i}"),
            "attn.qkv_proj",
            "attn.out_proj",
            "mlp.fc1",
            "mlp.fc2",
            tokens,
            packed_count,
        )?;
        i += 1;
    }
    if i != 2 {
        return Err(bad());
    }
    let d_fw = cuda.ensure_checkpoint_f32(c, "token_refiner.final_norm.weight", H, &mut arena.fallback)?;
    cuda.launch_rmsnorm_modulate(arena.hidden.ptr, arena.hidden.ptr, d_fw, 0, 0, H as u32, 0, 0, 1e-5, tokens as u32)?;
    cuda.sync_stream()?;
    Ok(())
}

fn status_put(buf: &Buffer, data: &[f32]) -> Result<(), Error> {
    buf.put_sync(data)
}

#[allow(clippy::too_many_arguments)]
fn run_final_head(
    c: &mut Checkpoint,
    cuda: &mut Cuda,
    arena: &mut DeviceArena,
    table: &[f32],
    grid: usize,
    t_dim: usize,
    d_fn: u64,
    x_ptr: u64,
    n_tok: usize,
    total_tokens: usize,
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
    arena.coords.put_sync(&hc)?;
    let (p_coords, p_mod, p_norm, p_proj) = (arena.coords.ptr, arena.modulation.ptr, arena.norm.ptr, arena.proj.ptr);
    run_linear(
        c,
        cuda,
        arena,
        "final_layer.adaln_proj.linear",
        true,
        p_coords,
        t_dim,
        p_mod,
        2 * H,
        1,
        packed_projections,
    )?;
    cuda.launch_rmsnorm_modulate(x_ptr, p_norm, d_fn, p_mod, 0, H as u32, 0, 2, 1e-5, n_tok as u32)?;
    let pname = format!("final_layer.{head_name}");
    let info = c.tensors().get(&format!("{pname}.weight")).ok_or(Error::Missing)?;
    let out_dim = info.shape.first().copied().ok_or_else(bad)?;
    if !out_dim.is_multiple_of(feat) || wts.len() != out_dim / feat || n_tok * out_dim > total_tokens * MAX_PROJ {
        return Err(bad());
    }
    run_linear(c, cuda, arena, &pname, true, p_norm, H, p_proj, out_dim, n_tok, packed_projections)?;
    let mut host_y = vec![0f32; n_tok * out_dim];
    cuda.read_device_slice(p_proj, &mut host_y)?;
    if host_y.iter().any(|v| !v.is_finite()) {
        return Err(Error::Invalid("non-finite CUDA final_head output"));
    }
    Ok(crate::pdd::combine(&host_y, feat, wts)?.into_iter().map(|v| -v).collect())
}

/// Refines text conditioning context completely on GPU using cached weights/kernels.
pub fn refine_context(c: &mut Checkpoint, context: &[f32], cuda: &mut Cuda) -> Result<(Vec<f32>, usize), Error> {
    if context.is_empty() || !context.len().is_multiple_of(5120) || context.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let _guard = cuda.bind()?;
    let tokens = context.len() / 5120;
    let mut arena = DeviceArena::new(cuda, tokens)?;
    let mut packed_count = 0usize;
    let res = (|| {
        refine_device(c, cuda, &mut arena, context, &mut packed_count)?;
        let mut hidden = vec![0f32; tokens * H];
        cuda.read_device_slice(arena.hidden.ptr, &mut hidden)?;
        if hidden.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("non-finite refined context"));
        }
        Ok((hidden, packed_count))
    })();
    cuda.set_arena_bytes(0);
    if res.is_ok() {
        let mut g = _guard;
        g.disarm();
    }
    res
}

/// Full-GPU H3 denoiser execution matching `h3_denoiser::forward_with_backend` semantics.
pub fn forward(
    c: &mut Checkpoint,
    i: Input<'_>,
    cuda: &mut Cuda,
    on_block: impl FnMut(usize),
) -> Result<Output, Error> {
    forward_observed(c, i, cuda, on_block, None)
}

pub fn forward_observed(
    c: &mut Checkpoint,
    i: Input<'_>,
    cuda: &mut Cuda,
    mut on_block: impl FnMut(usize),
    mut observer: Option<crate::h3_denoiser::HiddenObserver<'_>>,
) -> Result<Output, Error> {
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
    if tokens > MAX_GPU_TOKENS {
        return Err(Error::Budget);
    }
    let has_audio = c.tensors().contains_key("audio_patch_proj.weight");
    if audio_tokens > 0 && !has_audio {
        return Err(bad());
    }
    let use_audio = audio_tokens > 0;

    let mut guard = cuda.bind()?;
    let mut arena = DeviceArena::new(cuda, tokens)?;
    let arena_bytes =
        arena.hidden.cap + arena.norm.cap + arena.proj.cap + arena.mid.cap + arena.rot_tmp.cap + arena.act.cap;

    let res = (|| {
        let mut packed_projections = 0usize;
        let refine_start = Instant::now();

        if let Some(pre) = i.pre_refined {
            if pre.len() != text * H || pre.iter().any(|v| !v.is_finite()) {
                return Err(bad());
            }
            arena.hidden.put_sync(pre)?;
        } else {
            refine_device(c, cuda, &mut arena, i.context, &mut packed_projections)?;
        }

        if ref_count > 0 {
            let rp = ref_patch_rows(i.refs, i.ref_seed)?;
            arena.proj.put_sync(&rp)?;
            let dst_ref = arena.hidden.ptr + (text * H * 4) as u64;
            let src_ptr = arena.proj.ptr;
            run_linear(
                c,
                cuda,
                &mut arena,
                "video_patch_proj",
                true,
                src_ptr,
                96,
                dst_ref,
                H,
                ref_count,
                &mut packed_projections,
            )?;
            cuda.sync_stream()?;
        }
        if use_audio {
            let ap = audio_pack(i.audio, i.audio_frames, false)?;
            arena.proj.put_sync(&ap)?;
            let dst_audio = arena.hidden.ptr + ((text + ref_count) * H * 4) as u64;
            let src_ptr = arena.proj.ptr;
            run_linear(
                c,
                cuda,
                &mut arena,
                "audio_patch_proj",
                true,
                src_ptr,
                32,
                dst_audio,
                H,
                audio_tokens,
                &mut packed_projections,
            )?;
            cuda.sync_stream()?;
        }
        let vp = patchify(i.video, s, false)?;
        arena.proj.put_sync(&vp)?;
        let dst_video = arena.hidden.ptr + ((text + ref_count + audio_tokens) * H * 4) as u64;
        let src_ptr = arena.proj.ptr;
        run_linear(
            c,
            cuda,
            &mut arena,
            "video_patch_proj",
            true,
            src_ptr,
            96,
            dst_video,
            H,
            video_tokens,
            &mut packed_projections,
        )?;
        let refine_s = refine_start.elapsed().as_secs_f64();
        let mut snapshot = if observer.is_some() { vec![0f32; tokens * H] } else { Vec::new() };
        if let Some(f) = observer.as_deref_mut() {
            cuda.sync_stream()?;
            cuda.read_device_slice(arena.hidden.ptr, &mut snapshot)?;
            f(0, &snapshot);
        }

        // Precompute cos/sin for 3D RoPE and token modality rows once on host.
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
        arena.cos_sin.put_sync(&cos_sin)?;
        arena.rows.put_sync(&rows)?;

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
        arena.coords.put_sync(&coords)?;

        let blocks_start = Instant::now();
        for layer in 0..i.max_blocks {
            let prefix = format!("blocks.{layer}");
            if c.tensors().contains_key(&format!("{prefix}.attn.to_gate_compress.weight")) {
                return Err(Error::Unsupported);
            }
            let (coords_ptr, mod_ptr) = (arena.coords.ptr, arena.modulation.ptr);
            run_linear(
                c,
                cuda,
                &mut arena,
                &format!("{prefix}.adaln_proj.linear"),
                true,
                coords_ptr,
                t_dim,
                mod_ptr,
                18 * H,
                times.len(),
                &mut packed_projections,
            )?;
            run_transformer_block(
                c,
                cuda,
                &mut arena,
                g,
                &prefix,
                "attn.qkv_proj",
                "attn.out_proj",
                "mlp.fc1",
                "mlp.fc2",
                tokens,
                &mut packed_projections,
            )?;
            if let Some(f) = observer.as_deref_mut() {
                cuda.sync_stream()?;
                cuda.read_device_slice(arena.hidden.ptr, &mut snapshot)?;
                f(layer + 1, &snapshot);
            }
            on_block(layer + 1);
        }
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

        let d_fn = cuda.ensure_checkpoint_f32(c, "final_layer.norm.weight", H, &mut arena.final_norm_slot)?;
        let dst_audio = arena.hidden.ptr + ((text + ref_count) * H * 4) as u64;
        let video_raw = run_final_head(
            c,
            cuda,
            &mut arena,
            &table,
            grid,
            t_dim,
            d_fn,
            dst_video,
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
                cuda,
                &mut arena,
                &table,
                grid,
                t_dim,
                d_fn,
                dst_audio,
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

    cuda.set_arena_bytes(0);
    if res.is_ok() {
        guard.disarm();
    }
    res
}
