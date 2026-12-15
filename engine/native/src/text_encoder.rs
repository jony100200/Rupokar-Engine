//! Native P-H3-Image text encoder (Qwen3-VL-4B W4A8/W8 + 5-layer tap + TextConnector -> 5120).
//! Streams checkpoint weights per projection row tile and gathers only needed embedding rows
//! so 36 layers run cleanly under a bounded host memory budget.

use crate::{
    checkpoint::{Checkpoint, Error},
    ops,
    packed::{rotate, PackedLinear},
    w8,
};
use std::io::Write;
use std::path::Path;

pub const VOCAB_SIZE: usize = 151_936;
pub const HIDDEN: usize = 2560;
pub const HEADS: usize = 32;
pub const KV_HEADS: usize = 8;
pub const HEAD_DIM: usize = 128;
pub const INNER: usize = HEADS * HEAD_DIM; // 4096
pub const KV_INNER: usize = KV_HEADS * HEAD_DIM; // 1024
pub const FFN: usize = 9728;
pub const LAYERS: usize = 36;
pub const TAP_LAYERS: [usize; 5] = [13, 19, 25, 31, 36];
pub const CONNECTOR_IN: usize = TAP_LAYERS.len() * HIDDEN; // 12800
pub const OUT_DIM: usize = 5120;
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 5_000_000.0;

fn bad() -> Error {
    Error::Invalid("PH3 text encoder contract")
}

#[derive(Clone, Copy, Debug)]
enum ProjKind {
    W4,
    W8,
}

fn inspect_proj(c: &mut Checkpoint, prefix: &str, rows: usize, cols: usize) -> Result<ProjKind, Error> {
    if let Ok(p) = PackedLinear::open(c, prefix) {
        if p.layout.rows != rows || p.layout.cols != cols || c.tensors().contains_key(&format!("{prefix}.bias")) {
            return Err(bad());
        }
        return Ok(ProjKind::W4);
    }
    let l = w8::inspect(c, prefix)?;
    if l.rows != rows || l.cols != cols || c.tensors().contains_key(&format!("{prefix}.bias")) {
        return Err(bad());
    }
    Ok(ProjKind::W8)
}

#[allow(clippy::too_many_arguments)]
fn project_quantized(
    c: &mut Checkpoint,
    prefix: &str,
    rows: usize,
    cols: usize,
    x: &[f32],
    y: &mut [f32],
    budget: usize,
    backend: &mut Option<&mut dyn crate::packed_gpu::PackedBackend>,
) -> Result<(), Error> {
    match inspect_proj(c, prefix, rows, cols)? {
        ProjKind::W4 => {
            let p = PackedLinear::open(c, prefix)?;
            match backend {
                Some(b) => p.batch_with_backend(c, x, y, budget, *b),
                None => p.batch_into(c, x, y, budget),
            }
        }
        ProjKind::W8 => w8::batch_into(c, prefix, x, y, None, budget),
    }
}

pub fn inspect_ph3(c: &mut Checkpoint) -> Result<(), Error> {
    let ew = c.tensors().get("model.language_model.embed_tokens.weight").ok_or(Error::Missing)?;
    let es = c.tensors().get("model.language_model.embed_tokens.weight_scale").ok_or(Error::Missing)?;
    let ecq = c.tensors().get("model.language_model.embed_tokens.comfy_quant").ok_or(Error::Missing)?;
    if ew.dtype != "I8"
        || ew.shape != [VOCAB_SIZE, HIDDEN]
        || es.dtype != "F32"
        || (es.shape != [VOCAB_SIZE, 1] && es.shape != [VOCAB_SIZE])
        || ecq.dtype != "U8"
        || ecq.bytes() == 0
        || ecq.bytes() > 4096
    {
        return Err(bad());
    }
    let mut cq_bytes = vec![0u8; ecq.bytes() as usize];
    c.read_range_cached("model.language_model.embed_tokens.comfy_quant", 0, &mut cq_bytes)?;
    let cq: serde_json::Value = serde_json::from_slice(&cq_bytes)?;
    if cq["format"] != "int8_tensorwise" || cq["convrot"] != true || cq["convrot_groupsize"] != 256 {
        return Err(bad());
    }

    let float_ok = |d: &str| matches!(d, "F32" | "F16" | "BF16");
    let check_vec = |tensors: &std::collections::BTreeMap<String, crate::checkpoint::Info>,
                     name: &str,
                     len: usize|
     -> Result<(), Error> {
        let info = tensors.get(name).ok_or(Error::Missing)?;
        if info.shape != [len] || !float_ok(&info.dtype) {
            return Err(bad());
        }
        Ok(())
    };
    check_vec(c.tensors(), "model.language_model.norm.weight", HIDDEN)?;

    for l in 0..LAYERS {
        let p = format!("model.language_model.layers.{l}");
        check_vec(c.tensors(), &format!("{p}.input_layernorm.weight"), HIDDEN)?;
        check_vec(c.tensors(), &format!("{p}.post_attention_layernorm.weight"), HIDDEN)?;
        check_vec(c.tensors(), &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM)?;
        check_vec(c.tensors(), &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM)?;
        inspect_proj(c, &format!("{p}.self_attn.q_proj"), INNER, HIDDEN)?;
        inspect_proj(c, &format!("{p}.self_attn.k_proj"), KV_INNER, HIDDEN)?;
        inspect_proj(c, &format!("{p}.self_attn.v_proj"), KV_INNER, HIDDEN)?;
        inspect_proj(c, &format!("{p}.self_attn.o_proj"), HIDDEN, INNER)?;
        inspect_proj(c, &format!("{p}.mlp.gate_proj"), FFN, HIDDEN)?;
        inspect_proj(c, &format!("{p}.mlp.up_proj"), FFN, HIDDEN)?;
        inspect_proj(c, &format!("{p}.mlp.down_proj"), HIDDEN, FFN)?;
    }

    for (name, len) in [
        ("text_connector.input_mean", CONNECTOR_IN),
        ("text_connector.input_std", CONNECTOR_IN),
        ("text_connector.output_mean", OUT_DIM),
        ("text_connector.output_std", OUT_DIM),
        ("text_connector.sink_embedding", OUT_DIM),
    ] {
        check_vec(c.tensors(), name, len)?;
    }
    let pw = c.tensors().get("text_connector.proj.weight").ok_or(Error::Missing)?;
    if pw.shape != [OUT_DIM, CONNECTOR_IN] || !float_ok(&pw.dtype) {
        return Err(bad());
    }
    Ok(())
}

fn rms_norm_rows(x: &mut [f32], w: &[f32]) {
    let dim = w.len();
    for row in x.chunks_exact_mut(dim) {
        let mean_sq = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64;
        let inv = (mean_sq + f64::from(EPS)).sqrt().recip();
        for (v, &weight) in row.iter_mut().zip(w) {
            *v = (f64::from(*v) * inv) as f32 * weight;
        }
    }
}

fn rope_1d_tables_theta(seq_len: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = HEAD_DIM / 2;
    let mut inv_freq = [0f32; HEAD_DIM / 2];
    for (k, dst) in inv_freq.iter_mut().enumerate() {
        let exp = (2 * k) as f32 / HEAD_DIM as f32;
        *dst = theta.powf(-exp);
    }
    let mut cos = vec![0f32; seq_len * half];
    let mut sin = vec![0f32; seq_len * half];
    for t in 0..seq_len {
        let pos = t as f32;
        for k in 0..half {
            let (s, c) = (pos * inv_freq[k]).sin_cos();
            cos[t * half + k] = c;
            sin[t * half + k] = s;
        }
    }
    (cos, sin)
}

fn rope_1d_tables(seq_len: usize) -> (Vec<f32>, Vec<f32>) {
    rope_1d_tables_theta(seq_len, ROPE_THETA)
}

fn apply_rope_split_half(x: &mut [f32], heads: usize, cos: &[f32], sin: &[f32]) {
    let half = HEAD_DIM / 2;
    let tokens = cos.len() / half;
    for (t, tok) in x.chunks_exact_mut(heads * HEAD_DIM).enumerate() {
        let c = &cos[t * half..(t + 1) * half];
        let s = &sin[t * half..(t + 1) * half];
        for h in tok.as_chunks_mut::<HEAD_DIM>().0 {
            for k in 0..half {
                let x1 = h[k];
                let x2 = h[k + half];
                h[k] = x1 * c[k] - x2 * s[k];
                h[k + half] = x1 * s[k] + x2 * c[k];
            }
        }
    }
    debug_assert_eq!(tokens * heads * HEAD_DIM, x.len());
}

fn gather_convrot_embeddings(c: &mut Checkpoint, token_ids: &[u32]) -> Result<Vec<f32>, Error> {
    let mut out = vec![0f32; token_ids.len() * HIDDEN];
    let mut raw_q = vec![0u8; HIDDEN];
    let mut raw_s = [0u8; 4];
    for (t, &id) in token_ids.iter().enumerate() {
        let idx = usize::try_from(id).map_err(|_| Error::Budget)?;
        if idx >= VOCAB_SIZE {
            return Err(bad());
        }
        c.read_range("model.language_model.embed_tokens.weight", (idx * HIDDEN) as u64, &mut raw_q)?;
        c.read_range("model.language_model.embed_tokens.weight_scale", (idx * 4) as u64, &mut raw_s)?;
        let sc = f32::from_le_bytes(raw_s);
        if !sc.is_finite() {
            return Err(bad());
        }
        let dst = &mut out[t * HIDDEN..(t + 1) * HIDDEN];
        for (d, &b) in dst.iter_mut().zip(&raw_q) {
            *d = f32::from(b as i8) * sc;
        }
        // Reverse symmetric H4 ConvRot stored in the checkpoint weights.
        rotate(dst);
        if dst.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub fn apply_text_connector(
    x: &[f32],
    tokens: usize,
    in_mean: &[f32],
    in_std: &[f32],
    proj_row_major: &[f32],
    out_mean: &[f32],
    out_std: &[f32],
    sink_embedding: &[f32],
) -> Result<Vec<f32>, Error> {
    if tokens == 0
        || x.len() != tokens * CONNECTOR_IN
        || in_mean.len() != CONNECTOR_IN
        || in_std.len() != CONNECTOR_IN
        || proj_row_major.len() != OUT_DIM * CONNECTOR_IN
        || out_mean.len() != OUT_DIM
        || out_std.len() != OUT_DIM
        || sink_embedding.len() != OUT_DIM
    {
        return Err(bad());
    }
    let mut norm = vec![0f32; x.len()];
    for row in 0..tokens {
        for j in 0..CONNECTOR_IN {
            norm[row * CONNECTOR_IN + j] = (x[row * CONNECTOR_IN + j] - in_mean[j]) / in_std[j];
        }
    }
    let mut y = ops::linear(&norm, proj_row_major, None, CONNECTOR_IN, OUT_DIM).map_err(|_| bad())?;
    for row in 1..tokens {
        for j in 0..OUT_DIM {
            y[row * OUT_DIM + j] = y[row * OUT_DIM + j] * out_std[j] + out_mean[j];
        }
    }
    y[..OUT_DIM].copy_from_slice(sink_embedding);
    Ok(y)
}

fn apply_text_connector_streaming(
    c: &mut Checkpoint,
    x: &[f32],
    tokens: usize,
    budget: usize,
) -> Result<Vec<f32>, Error> {
    let in_mean = c.read_f32("text_connector.input_mean", CONNECTOR_IN * 8)?;
    let in_std = c.read_f32("text_connector.input_std", CONNECTOR_IN * 8)?;
    let out_mean = c.read_f32("text_connector.output_mean", OUT_DIM * 8)?;
    let out_std = c.read_f32("text_connector.output_std", OUT_DIM * 8)?;
    let sink = c.read_f32("text_connector.sink_embedding", OUT_DIM * 8)?;

    let mut norm = vec![0f32; x.len()];
    for row in 0..tokens {
        for j in 0..CONNECTOR_IN {
            norm[row * CONNECTOR_IN + j] = (x[row * CONNECTOR_IN + j] - in_mean[j]) / in_std[j];
        }
    }

    let proj_info = c.tensors().get("text_connector.proj.weight").ok_or(Error::Missing)?;
    if proj_info.dtype != "F32" {
        // Fallback for non-F32 connector projections via read_f32.
        let proj = c.read_f32("text_connector.proj.weight", OUT_DIM * CONNECTOR_IN * 4)?;
        return apply_text_connector(x, tokens, &in_mean, &in_std, &proj, &out_mean, &out_std, &sink);
    }

    let row_bytes = CONNECTOR_IN * 4;
    let tile_rows = (budget / row_bytes).clamp(1, OUT_DIM).min(512);
    let mut raw = vec![0u8; tile_rows * row_bytes];
    let mut tile_f32 = vec![0f32; tile_rows * CONNECTOR_IN];
    let mut tile_out = vec![0f32; tile_rows * tokens];
    let mut out = vec![0f32; tokens * OUT_DIM];
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(tile_rows).max(1);

    for base in (0..OUT_DIM).step_by(tile_rows) {
        let count = (OUT_DIM - base).min(tile_rows);
        c.read_range("text_connector.proj.weight", (base * row_bytes) as u64, &mut raw[..count * row_bytes])?;
        for (dst, b) in tile_f32[..count * CONNECTOR_IN].iter_mut().zip(raw[..count * row_bytes].as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*b);
        }
        let rows_per = count.div_ceil(threads);
        let norm_ref = &norm;
        let out_std_ref = &out_std[..];
        let out_mean_ref = &out_mean[..];
        std::thread::scope(|scope| {
            for (ci, out_chunk) in tile_out[..count * tokens].chunks_mut(rows_per * tokens).enumerate() {
                let r_start = ci * rows_per;
                let r_cnt = out_chunk.len() / tokens;
                let weights = &tile_f32[r_start * CONNECTOR_IN..(r_start + r_cnt) * CONNECTOR_IN];
                scope.spawn(move || {
                    for r in 0..r_cnt {
                        let w_row = &weights[r * CONNECTOR_IN..(r + 1) * CONNECTOR_IN];
                        let out_row = base + r_start + r;
                        let dst_row = &mut out_chunk[r * tokens..(r + 1) * tokens];
                        let scale = out_std_ref[out_row];
                        let bias = out_mean_ref[out_row];
                        for (tok, dst) in dst_row.iter_mut().enumerate().skip(1) {
                            let x_row = &norm_ref[tok * CONNECTOR_IN..(tok + 1) * CONNECTOR_IN];
                            *dst = crate::simd::dot_f32(x_row, w_row) * scale + bias;
                        }
                    }
                });
            }
        });
        for r in 0..count {
            let out_row = base + r;
            for tok in 1..tokens {
                out[tok * OUT_DIM + out_row] = tile_out[r * tokens + tok];
            }
        }
    }
    out[..OUT_DIM].copy_from_slice(&sink);
    if out.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(out)
}

/// Encode raw P-H3-Image Qwen3-VL-4B token IDs into [tokens, 5120] conditioning embeddings.
pub fn encode_ph3_tokens(
    c: &mut Checkpoint,
    token_ids: &[u32],
    budget: usize,
    on_layer: impl FnMut(usize),
) -> Result<Vec<f32>, Error> {
    encode_ph3_tokens_with_backend(c, token_ids, budget, None, on_layer)
}

/// Encode raw P-H3-Image Qwen3-VL-4B token IDs using an optional packed GPU backend.
pub fn encode_ph3_tokens_with_backend(
    c: &mut Checkpoint,
    token_ids: &[u32],
    budget: usize,
    mut backend: Option<&mut dyn crate::packed_gpu::PackedBackend>,
    mut on_layer: impl FnMut(usize),
) -> Result<Vec<f32>, Error> {
    if token_ids.is_empty() || token_ids.len() > 256 || budget < 32 * 1024 * 1024 {
        return Err(bad());
    }
    inspect_ph3(c)?;
    let tokens = token_ids.len();
    let mut hidden = gather_convrot_embeddings(c, token_ids)?;
    let mut norm_buf = vec![0f32; tokens * HIDDEN];
    let mut q = vec![0f32; tokens * INNER];
    let mut k = vec![0f32; tokens * KV_INNER];
    let mut v = vec![0f32; tokens * KV_INNER];
    let mut attended = vec![0f32; tokens * INNER];
    let mut gate = vec![0f32; tokens * FFN];
    let mut up = vec![0f32; tokens * FFN];
    let mut taps = vec![0f32; tokens * CONNECTOR_IN];
    let (cos, sin) = rope_1d_tables(tokens);
    let attn_scale = (HEAD_DIM as f64).sqrt().recip();
    let gqa_group = HEADS / KV_HEADS;

    for l in 0..LAYERS {
        if let Some(slot) = TAP_LAYERS.iter().position(|&idx| idx == l) {
            for t in 0..tokens {
                taps[t * CONNECTOR_IN + slot * HIDDEN..t * CONNECTOR_IN + (slot + 1) * HIDDEN]
                    .copy_from_slice(&hidden[t * HIDDEN..(t + 1) * HIDDEN]);
            }
        }
        let p = format!("model.language_model.layers.{l}");
        let in_ln = c.read_f32(&format!("{p}.input_layernorm.weight"), HIDDEN * 8)?;
        let post_ln = c.read_f32(&format!("{p}.post_attention_layernorm.weight"), HIDDEN * 8)?;
        let qn = c.read_f32(&format!("{p}.self_attn.q_norm.weight"), HEAD_DIM * 8)?;
        let kn = c.read_f32(&format!("{p}.self_attn.k_norm.weight"), HEAD_DIM * 8)?;

        norm_buf.copy_from_slice(&hidden);
        rms_norm_rows(&mut norm_buf, &in_ln);
        project_quantized(c, &format!("{p}.self_attn.q_proj"), INNER, HIDDEN, &norm_buf, &mut q, budget, &mut backend)?;
        project_quantized(
            c,
            &format!("{p}.self_attn.k_proj"),
            KV_INNER,
            HIDDEN,
            &norm_buf,
            &mut k,
            budget,
            &mut backend,
        )?;
        project_quantized(
            c,
            &format!("{p}.self_attn.v_proj"),
            KV_INNER,
            HIDDEN,
            &norm_buf,
            &mut v,
            budget,
            &mut backend,
        )?;

        rms_norm_rows(&mut q, &qn);
        rms_norm_rows(&mut k, &kn);
        apply_rope_split_half(&mut q, HEADS, &cos, &sin);
        apply_rope_split_half(&mut k, KV_HEADS, &cos, &sin);

        // Causal GQA attention
        attended.fill(0.0);
        for t in 0..tokens {
            for h in 0..HEADS {
                let kvh = h / gqa_group;
                let q_slice = &q[t * INNER + h * HEAD_DIM..t * INNER + (h + 1) * HEAD_DIM];
                let out_slice = &mut attended[t * INNER + h * HEAD_DIM..t * INNER + (h + 1) * HEAD_DIM];
                let mut max_s = f64::NEG_INFINITY;
                let mut denom = 0f64;
                for j in 0..=t {
                    let k_slice = &k[j * KV_INNER + kvh * HEAD_DIM..j * KV_INNER + (kvh + 1) * HEAD_DIM];
                    let v_slice = &v[j * KV_INNER + kvh * HEAD_DIM..j * KV_INNER + (kvh + 1) * HEAD_DIM];
                    let score = q_slice.iter().zip(k_slice).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
                        * attn_scale;
                    let m = max_s.max(score);
                    let old = (max_s - m).exp();
                    let new = (score - m).exp();
                    denom = denom * old + new;
                    for (dst, &val) in out_slice.iter_mut().zip(v_slice) {
                        *dst = (f64::from(*dst) * old + f64::from(val) * new) as f32;
                    }
                    max_s = m;
                }
                for dst in out_slice {
                    *dst = (f64::from(*dst) / denom) as f32;
                }
            }
        }
        project_quantized(
            c,
            &format!("{p}.self_attn.o_proj"),
            HIDDEN,
            INNER,
            &attended,
            &mut norm_buf,
            budget,
            &mut backend,
        )?;
        for (h, &d) in hidden.iter_mut().zip(&norm_buf) {
            *h += d;
        }

        norm_buf.copy_from_slice(&hidden);
        rms_norm_rows(&mut norm_buf, &post_ln);
        project_quantized(c, &format!("{p}.mlp.gate_proj"), FFN, HIDDEN, &norm_buf, &mut gate, budget, &mut backend)?;
        project_quantized(c, &format!("{p}.mlp.up_proj"), FFN, HIDDEN, &norm_buf, &mut up, budget, &mut backend)?;
        for (g_val, &u_val) in gate.iter_mut().zip(&up) {
            *g_val = (*g_val / (1.0 + (-*g_val).exp())) * u_val;
        }
        project_quantized(c, &format!("{p}.mlp.down_proj"), HIDDEN, FFN, &gate, &mut norm_buf, budget, &mut backend)?;
        for (h, &d) in hidden.iter_mut().zip(&norm_buf) {
            *h += d;
        }
        on_layer(l + 1);
    }

    let final_ln = c.read_f32("model.language_model.norm.weight", HIDDEN * 8)?;
    rms_norm_rows(&mut hidden, &final_ln);
    let last_slot = TAP_LAYERS.iter().position(|&idx| idx == LAYERS).ok_or_else(bad)?;
    for t in 0..tokens {
        taps[t * CONNECTOR_IN + last_slot * HIDDEN..t * CONNECTOR_IN + (last_slot + 1) * HIDDEN]
            .copy_from_slice(&hidden[t * HIDDEN..(t + 1) * HIDDEN]);
    }

    apply_text_connector_streaming(c, &taps, tokens, budget)
}

pub const MOLMO_VOCAB_SIZE: usize = 152_064;
pub const MOLMO_HIDDEN: usize = 4096;
pub const MOLMO_HEADS: usize = 32;
pub const MOLMO_KV_HEADS: usize = 8;
pub const MOLMO_INNER: usize = MOLMO_HEADS * HEAD_DIM; // 4096
pub const MOLMO_KV_INNER: usize = MOLMO_KV_HEADS * HEAD_DIM; // 1024
pub const MOLMO_FFN: usize = 12288;
pub const MOLMO_LAYERS: usize = 24;
pub const MOLMO_MLP_HIDDEN: usize = 16384;
pub const MOLMO_ROPE_THETA: f32 = 1_000_000.0;

#[inline]
fn gelu_exact(x: f32) -> f32 {
    let z = f64::from(x) * std::f64::consts::FRAC_1_SQRT_2;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let ax = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t) + 0.254829592) * t;
    let erf = sign * (1.0 - poly * (-ax * ax).exp());
    (0.5 * f64::from(x) * (1.0 + erf)) as f32
}

/// Validate a trimmed 24-layer Molmo2-8B H3 encoder GGUF (`Molmo2-8B-H3Encoder-Ojon-Q6_K.gguf`).
pub fn inspect_molmo2_gguf(g: &crate::gguf::Gguf) -> Result<(), Error> {
    let check_2d = |name: &str, cols: usize, rows: usize| -> Result<(), Error> {
        let t = g.tensors.get(name).ok_or(Error::Missing)?;
        if t.shape != [cols as u64, rows as u64] {
            return Err(bad());
        }
        Ok(())
    };
    let check_1d = |name: &str, len: usize| -> Result<(), Error> {
        let t = g.tensors.get(name).ok_or(Error::Missing)?;
        if t.shape != [len as u64] {
            return Err(bad());
        }
        Ok(())
    };
    check_2d("model.embed_tokens.weight", MOLMO_HIDDEN, MOLMO_VOCAB_SIZE)?;
    for l in 0..MOLMO_LAYERS {
        let p = format!("model.layers.{l}");
        check_1d(&format!("{p}.input_layernorm.weight"), MOLMO_HIDDEN)?;
        check_1d(&format!("{p}.post_attention_layernorm.weight"), MOLMO_HIDDEN)?;
        check_1d(&format!("{p}.self_attn.q_norm.weight"), HEAD_DIM)?;
        check_1d(&format!("{p}.self_attn.k_norm.weight"), HEAD_DIM)?;
        check_2d(&format!("{p}.self_attn.q_proj.weight"), MOLMO_HIDDEN, MOLMO_INNER)?;
        check_2d(&format!("{p}.self_attn.k_proj.weight"), MOLMO_HIDDEN, MOLMO_KV_INNER)?;
        check_2d(&format!("{p}.self_attn.v_proj.weight"), MOLMO_HIDDEN, MOLMO_KV_INNER)?;
        check_2d(&format!("{p}.self_attn.o_proj.weight"), MOLMO_INNER, MOLMO_HIDDEN)?;
        check_2d(&format!("{p}.mlp.gate_proj.weight"), MOLMO_HIDDEN, MOLMO_FFN)?;
        check_2d(&format!("{p}.mlp.up_proj.weight"), MOLMO_HIDDEN, MOLMO_FFN)?;
        check_2d(&format!("{p}.mlp.down_proj.weight"), MOLMO_FFN, MOLMO_HIDDEN)?;
    }
    check_1d("molmo_h3_projector.mean_in", MOLMO_HIDDEN)?;
    check_1d("molmo_h3_projector.std_in", MOLMO_HIDDEN)?;
    check_1d("molmo_h3_projector.mean_out", OUT_DIM)?;
    check_1d("molmo_h3_projector.std_out", OUT_DIM)?;
    check_1d("molmo_h3_projector.sink_out", OUT_DIM)?;
    check_2d("molmo_h3_projector.proj.weight", MOLMO_HIDDEN, OUT_DIM)?;
    check_2d("molmo_h3_projector.mlp.0.weight", MOLMO_HIDDEN, MOLMO_MLP_HIDDEN)?;
    check_1d("molmo_h3_projector.mlp.0.bias", MOLMO_MLP_HIDDEN)?;
    check_2d("molmo_h3_projector.mlp.2.weight", MOLMO_MLP_HIDDEN, OUT_DIM)?;
    check_1d("molmo_h3_projector.mlp.2.bias", OUT_DIM)?;
    Ok(())
}

/// Encode token IDs via our trimmed 24-layer Molmo2-8B Ojon GGUF + calibrated H3 projector
/// into `[tokens, 5120]` MiniMax-H3 conditioning embeddings (`0` GPU VRAM, bounded CPU RAM).
pub fn encode_molmo2_gguf(
    g: &mut crate::gguf::Gguf,
    token_ids: &[u32],
    budget: usize,
    mut on_layer: impl FnMut(usize),
) -> Result<Vec<f32>, Error> {
    use crate::ggquant;
    if token_ids.is_empty() || token_ids.len() > 1024 || budget < 32 * 1024 * 1024 {
        return Err(bad());
    }
    inspect_molmo2_gguf(g)?;
    let tokens = token_ids.len();
    let mut hidden = ggquant::gather_rows(g, "model.embed_tokens.weight", token_ids)?;
    let mut norm_buf = vec![0f32; tokens * MOLMO_HIDDEN];
    let mut q = vec![0f32; tokens * MOLMO_INNER];
    let mut k = vec![0f32; tokens * MOLMO_KV_INNER];
    let mut v = vec![0f32; tokens * MOLMO_KV_INNER];
    let mut attended = vec![0f32; tokens * MOLMO_INNER];
    let mut gate = vec![0f32; tokens * MOLMO_FFN];
    let mut up = vec![0f32; tokens * MOLMO_FFN];
    let (cos, sin) = rope_1d_tables_theta(tokens, MOLMO_ROPE_THETA);
    let attn_scale = (HEAD_DIM as f64).sqrt().recip();
    let gqa_group = MOLMO_HEADS / MOLMO_KV_HEADS;

    for l in 0..MOLMO_LAYERS {
        let p = format!("model.layers.{l}");
        let in_ln = ggquant::read_f32_vec(g, &format!("{p}.input_layernorm.weight"), MOLMO_HIDDEN)?;
        let post_ln = ggquant::read_f32_vec(g, &format!("{p}.post_attention_layernorm.weight"), MOLMO_HIDDEN)?;
        let qn = ggquant::read_f32_vec(g, &format!("{p}.self_attn.q_norm.weight"), HEAD_DIM)?;
        let kn = ggquant::read_f32_vec(g, &format!("{p}.self_attn.k_norm.weight"), HEAD_DIM)?;

        norm_buf.copy_from_slice(&hidden);
        rms_norm_rows(&mut norm_buf, &in_ln);
        ggquant::project_batch(g, &format!("{p}.self_attn.q_proj.weight"), &norm_buf, tokens, &mut q, None, budget)?;
        ggquant::project_batch(g, &format!("{p}.self_attn.k_proj.weight"), &norm_buf, tokens, &mut k, None, budget)?;
        ggquant::project_batch(g, &format!("{p}.self_attn.v_proj.weight"), &norm_buf, tokens, &mut v, None, budget)?;

        rms_norm_rows(&mut q, &qn);
        rms_norm_rows(&mut k, &kn);
        apply_rope_split_half(&mut q, MOLMO_HEADS, &cos, &sin);
        apply_rope_split_half(&mut k, MOLMO_KV_HEADS, &cos, &sin);

        attended.fill(0.0);
        for t in 0..tokens {
            for h in 0..MOLMO_HEADS {
                let kvh = h / gqa_group;
                let q_slice = &q[t * MOLMO_INNER + h * HEAD_DIM..t * MOLMO_INNER + (h + 1) * HEAD_DIM];
                let out_slice = &mut attended[t * MOLMO_INNER + h * HEAD_DIM..t * MOLMO_INNER + (h + 1) * HEAD_DIM];
                let mut max_s = f64::NEG_INFINITY;
                let mut denom = 0f64;
                for j in 0..=t {
                    let k_slice = &k[j * MOLMO_KV_INNER + kvh * HEAD_DIM..j * MOLMO_KV_INNER + (kvh + 1) * HEAD_DIM];
                    let v_slice = &v[j * MOLMO_KV_INNER + kvh * HEAD_DIM..j * MOLMO_KV_INNER + (kvh + 1) * HEAD_DIM];
                    let score = q_slice.iter().zip(k_slice).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>()
                        * attn_scale;
                    let m = max_s.max(score);
                    let old = (max_s - m).exp();
                    let new = (score - m).exp();
                    denom = denom * old + new;
                    for (dst, &val) in out_slice.iter_mut().zip(v_slice) {
                        *dst = (f64::from(*dst) * old + f64::from(val) * new) as f32;
                    }
                    max_s = m;
                }
                for dst in out_slice {
                    *dst = (f64::from(*dst) / denom) as f32;
                }
            }
        }
        ggquant::project_batch(
            g,
            &format!("{p}.self_attn.o_proj.weight"),
            &attended,
            tokens,
            &mut norm_buf,
            None,
            budget,
        )?;
        for (h, &d) in hidden.iter_mut().zip(&norm_buf) {
            *h += d;
        }

        norm_buf.copy_from_slice(&hidden);
        rms_norm_rows(&mut norm_buf, &post_ln);
        ggquant::project_batch(g, &format!("{p}.mlp.gate_proj.weight"), &norm_buf, tokens, &mut gate, None, budget)?;
        ggquant::project_batch(g, &format!("{p}.mlp.up_proj.weight"), &norm_buf, tokens, &mut up, None, budget)?;
        for (g_val, &u_val) in gate.iter_mut().zip(&up) {
            *g_val = (*g_val / (1.0 + (-*g_val).exp())) * u_val;
        }
        ggquant::project_batch(g, &format!("{p}.mlp.down_proj.weight"), &gate, tokens, &mut norm_buf, None, budget)?;
        for (h, &d) in hidden.iter_mut().zip(&norm_buf) {
            *h += d;
        }
        on_layer(l + 1);
    }

    // Calibrated ClipProj + 1-hidden GELU residual MLP (`molmo2-8b-h3-tap24-phaseb-pilot`)
    let mean_in = ggquant::read_f32_vec(g, "molmo_h3_projector.mean_in", MOLMO_HIDDEN)?;
    let std_in = ggquant::read_f32_vec(g, "molmo_h3_projector.std_in", MOLMO_HIDDEN)?;
    let mean_out = ggquant::read_f32_vec(g, "molmo_h3_projector.mean_out", OUT_DIM)?;
    let std_out = ggquant::read_f32_vec(g, "molmo_h3_projector.std_out", OUT_DIM)?;
    let sink_out = ggquant::read_f32_vec(g, "molmo_h3_projector.sink_out", OUT_DIM)?;
    let mlp0_bias = ggquant::read_f32_vec(g, "molmo_h3_projector.mlp.0.bias", MOLMO_MLP_HIDDEN)?;
    let mlp2_bias = ggquant::read_f32_vec(g, "molmo_h3_projector.mlp.2.bias", OUT_DIM)?;

    for tok in 0..tokens {
        let dst = &mut norm_buf[tok * MOLMO_HIDDEN..(tok + 1) * MOLMO_HIDDEN];
        let src = &hidden[tok * MOLMO_HIDDEN..(tok + 1) * MOLMO_HIDDEN];
        for j in 0..MOLMO_HIDDEN {
            dst[j] = (src[j] - mean_in[j]) / std_in[j];
        }
    }
    let mut yn = vec![0f32; tokens * OUT_DIM];
    ggquant::project_batch(g, "molmo_h3_projector.proj.weight", &norm_buf, tokens, &mut yn, None, budget)?;

    let mut mlp_h = vec![0f32; tokens * MOLMO_MLP_HIDDEN];
    ggquant::project_batch(
        g,
        "molmo_h3_projector.mlp.0.weight",
        &norm_buf,
        tokens,
        &mut mlp_h,
        Some(&mlp0_bias),
        budget,
    )?;
    for v in &mut mlp_h {
        *v = gelu_exact(*v);
    }
    let mut mlp_r = vec![0f32; tokens * OUT_DIM];
    ggquant::project_batch(
        g,
        "molmo_h3_projector.mlp.2.weight",
        &mlp_h,
        tokens,
        &mut mlp_r,
        Some(&mlp2_bias),
        budget,
    )?;

    for tok in 1..tokens {
        let base = tok * OUT_DIM;
        for j in 0..OUT_DIM {
            yn[base + j] = (yn[base + j] + mlp_r[base + j]) * std_out[j] + mean_out[j];
        }
    }
    yn[..OUT_DIM].copy_from_slice(&sink_out);
    if yn.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    Ok(yn)
}

/// Write a ComfyUI SaveConditioning-compatible SafeTensors file consumed by `image_input::pack_comfy_text`.
pub fn write_comfy_text_conditioning(context: &[f32], output: impl AsRef<Path>) -> Result<usize, Error> {
    if context.is_empty() || !context.len().is_multiple_of(OUT_DIM) || context.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let tokens = context.len() / OUT_DIM;
    let cond_bytes = context.len() * 4;
    let tag_bytes = tokens * 8;
    let mut header = serde_json::to_vec(&serde_json::json!({
        "__metadata__": {"conditioning_options": "{}"},
        "conditioning": {"dtype": "F32", "shape": [1, tokens, OUT_DIM], "data_offsets": [0, cond_bytes]},
        "minimax_token_tags": {"dtype": "I64", "shape": [tokens], "data_offsets": [cond_bytes, cond_bytes + tag_bytes]}
    }))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let path = output.as_ref();
    let file = std::fs::File::create(path)?;
    let mut out = std::io::BufWriter::new(file);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(&header)?;
    for &v in context {
        out.write_all(&v.to_le_bytes())?;
    }
    let tag = 1i64.to_le_bytes();
    for _ in 0..tokens {
        out.write_all(&tag)?;
    }
    out.flush()?;
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_connector_standardizes_projects_and_replaces_sink() {
        let mut x = vec![0f32; 2 * CONNECTOR_IN];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 17) as f32 - 8.0) * 0.25;
        }
        let in_mean = vec![0.5f32; CONNECTOR_IN];
        let in_std = vec![2.0f32; CONNECTOR_IN];
        let mut proj = vec![0f32; OUT_DIM * CONNECTOR_IN];
        for r in 0..OUT_DIM {
            proj[r * CONNECTOR_IN + r] = 2.0;
        }
        let out_mean = vec![1.0f32; OUT_DIM];
        let out_std = vec![0.5f32; OUT_DIM];
        let sink = vec![42.0f32; OUT_DIM];

        let y = apply_text_connector(&x, 2, &in_mean, &in_std, &proj, &out_mean, &out_std, &sink).unwrap();
        assert_eq!(&y[..OUT_DIM], sink.as_slice());
        for j in 0..OUT_DIM {
            let expected = ((x[CONNECTOR_IN + j] - 0.5) / 2.0) * 2.0 * 0.5 + 1.0;
            assert!((y[OUT_DIM + j] - expected).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_split_half_rotates_expected_pairs() {
        let (cos, sin) = rope_1d_tables(2);
        assert_eq!(cos[..HEAD_DIM / 2], [1.0; HEAD_DIM / 2]);
        assert_eq!(sin[..HEAD_DIM / 2], [0.0; HEAD_DIM / 2]);
        let mut x = vec![0f32; 2 * HEAD_DIM];
        x[HEAD_DIM] = 1.0;
        x[HEAD_DIM + HEAD_DIM / 2] = 0.0;
        apply_rope_split_half(&mut x, 1, &cos, &sin);
        assert!((x[HEAD_DIM] - cos[HEAD_DIM / 2]).abs() < 1e-6);
        assert!((x[HEAD_DIM + HEAD_DIM / 2] - sin[HEAD_DIM / 2]).abs() < 1e-6);
    }

    #[test]
    fn write_comfy_roundtrips_through_image_input() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("rupokar_te_test_{}.safetensors", std::process::id()));
        let mut ctx = vec![0f32; 3 * OUT_DIM];
        for (i, v) in ctx.iter_mut().enumerate() {
            *v = ((i * 13 % 29) as f32 - 14.0) * 0.1;
        }
        let n = write_comfy_text_conditioning(&ctx, &path).unwrap();
        assert_eq!(n, 3);
        let loaded = crate::image_input::load_comfy_text(&path, 16).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, ctx);
    }

    #[test]
    fn gelu_exact_matches_known_values() {
        let cases = [
            (0.0f32, 0.0f32),
            (1.0, 0.84134475),
            (-1.0, -0.15865525),
            (2.0, 1.9544997),
            (-2.0, -0.04550026),
            (0.5, 0.34573123),
        ];
        for (x, exp) in cases {
            assert!((gelu_exact(x) - exp).abs() < 1e-6, "gelu({x})={} != {exp}", gelu_exact(x));
        }
    }
}
