//! Bounded batched INT8 ConvRot projection with explicit per-row FP32 scale contract.
use crate::{
    checkpoint::{Checkpoint, Error},
    packed::rotate,
    simd,
};
fn bad() -> Error {
    Error::Invalid("unsupported W8A8 layout")
}
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub rows: usize,
    pub cols: usize,
}
pub fn inspect(c: &mut Checkpoint, prefix: &str) -> Result<Layout, Error> {
    let key = |s: &str| format!("{prefix}.{s}");
    let m = c.tensors().get(&key("comfy_quant")).ok_or(Error::Missing)?;
    if m.dtype != "U8" || m.bytes() == 0 || m.bytes() > 4096 || m.shape != [m.bytes() as usize] {
        return Err(bad());
    }
    let mut raw = vec![0; m.bytes() as usize];
    c.read_range(&key("comfy_quant"), 0, &mut raw)?;
    let v: serde_json::Value = serde_json::from_slice(&raw)?;
    let obj = v.as_object().ok_or_else(bad)?;
    if v["format"] != "int8_tensorwise"
        || v["convrot"] != true
        || v["convrot_groupsize"] != 256
        || v.get("per_row").is_some_and(|x| x != true)
        || obj.keys().any(|x| !matches!(x.as_str(), "format" | "convrot" | "convrot_groupsize" | "per_row"))
        || ["weight_s_channel", "weight_s_rel", "weight_codebook"].iter().any(|s| c.tensors().contains_key(&key(s)))
    {
        return Err(bad());
    }
    let w = c.tensors().get(&key("weight")).ok_or(Error::Missing)?;
    let s = c.tensors().get(&key("weight_scale")).ok_or(Error::Missing)?;
    if w.dtype != "I8"
        || w.shape.len() != 2
        || w.shape[0] == 0
        || w.shape[1] == 0
        || w.shape[1] > 131072
        || !w.shape[1].is_multiple_of(256)
        || s.dtype != "F32"
        || (s.shape != [w.shape[0]] && s.shape != [w.shape[0], 1])
    {
        return Err(bad());
    }
    Ok(Layout { rows: w.shape[0], cols: w.shape[1] })
}
pub fn project(c: &mut Checkpoint, prefix: &str, x: &[f32], count: usize, budget: usize) -> Result<Vec<f32>, Error> {
    let l = inspect(c, prefix)?;
    if x.len() != l.cols || count > l.rows {
        return Err(bad());
    }
    let bytes = count.checked_mul(4).ok_or(Error::Budget)?;
    let rem = budget.checked_sub(bytes).ok_or(Error::Budget)?;
    let mut out = vec![0.; count];
    if count > 0 {
        batch_inner(c, prefix, l, x, &mut out, count, None, rem, false)?;
    }
    Ok(out)
}
/// Caller owns inputs, outputs and optional bias. Stream each weight row once per batch.
pub fn batch_into(
    c: &mut Checkpoint,
    prefix: &str,
    x: &[f32],
    out: &mut [f32],
    bias: Option<&[f32]>,
    budget: usize,
) -> Result<(), Error> {
    let l = inspect(c, prefix)?;
    batch_inner(c, prefix, l, x, out, l.rows, bias, budget, false)
}
/// Qualification-only scalar integer dot, identical rotation/scale and row order.
pub fn batch_scalar_reference(
    c: &mut Checkpoint,
    prefix: &str,
    x: &[f32],
    out: &mut [f32],
    bias: Option<&[f32]>,
    budget: usize,
) -> Result<(), Error> {
    let l = inspect(c, prefix)?;
    batch_inner(c, prefix, l, x, out, l.rows, bias, budget, true)
}
#[allow(clippy::too_many_arguments)]
fn batch_inner(
    c: &mut Checkpoint,
    prefix: &str,
    l: Layout,
    x: &[f32],
    out: &mut [f32],
    count: usize,
    bias: Option<&[f32]>,
    budget: usize,
    scalar: bool,
) -> Result<(), Error> {
    let k = l.cols;
    if x.is_empty() || !x.len().is_multiple_of(k) || x.iter().any(|v| !v.is_finite()) || count == 0 || count > l.rows {
        return Err(bad());
    }
    let tokens = x.len() / k;
    if tokens.checked_mul(count) != Some(out.len())
        || bias.is_some_and(|b| b.len() != count || b.iter().any(|v| !v.is_finite()))
    {
        return Err(bad());
    }
    // activation codes/scales, one rotated row, one signed row; caller inputs/output excluded.
    let fixed = tokens.checked_mul(k + 4).and_then(|v| v.checked_add(k.checked_mul(5)?)).ok_or(Error::Budget)?;
    let rows = (budget.checked_sub(fixed).ok_or(Error::Budget)? / (k + 4)).min(count).min(1024);
    if rows == 0 {
        return Err(Error::Budget);
    }
    let mut acts = vec![0i8; tokens * k];
    let mut ascales = vec![0f32; tokens];
    let mut xr = vec![0.; k];
    for (t, row) in x.chunks_exact(k).enumerate() {
        xr.copy_from_slice(row);
        rotate(&mut xr);
        if xr.iter().any(|v| !v.is_finite()) {
            return Err(bad());
        }
        let scale = (xr.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.).max(1e-30);
        ascales[t] = scale;
        for (a, &v) in acts[t * k..(t + 1) * k].iter_mut().zip(&xr) {
            *a = (v / scale).round_ties_even().clamp(-127., 127.) as i8;
        }
    }
    let mut raw = vec![0u8; rows * k];
    let mut scales = vec![0u8; rows * 4];
    let mut signed = vec![0i8; k];
    let wn = format!("{prefix}.weight");
    let sn = format!("{prefix}.weight_scale");
    for base in (0..count).step_by(rows) {
        let n = (count - base).min(rows);
        c.read_range(&wn, (base * k) as u64, &mut raw[..n * k])?;
        c.read_range(&sn, (base * 4) as u64, &mut scales[..n * 4])?;
        for row in 0..n {
            for (d, &b) in signed.iter_mut().zip(&raw[row * k..(row + 1) * k]) {
                *d = b as i8;
            }
            let ws = f32::from_le_bytes(scales[row * 4..row * 4 + 4].try_into().unwrap());
            if !ws.is_finite() || ws < 0. {
                return Err(bad());
            }
            for (t, a) in acts.chunks_exact(k).enumerate() {
                let d = if scalar {
                    a.iter().zip(&signed).map(|(&x, &y)| i64::from(x) * i64::from(y)).sum::<i64>()
                } else {
                    simd::dot(a, &signed).ok_or_else(bad)?
                };
                let y = d as f32 * (ws * ascales[t]) + bias.map_or(0., |b| b[base + row]);
                if !y.is_finite() {
                    return Err(bad());
                }
                out[t * count + base + row] = y;
            }
        }
    }
    Ok(())
}
