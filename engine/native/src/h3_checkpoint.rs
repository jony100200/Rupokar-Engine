//! Checkpoint-backed dense H3 block, FP32 reference path.
use crate::{
    checkpoint::{Checkpoint, Error},
    h3_block::{self, Arena, Conditioning, Geometry, Projection},
    packed::PackedLinear,
};
fn bad() -> Error {
    Error::Invalid("H3 checkpoint block contract")
}
pub struct Request<'a> {
    pub layer: usize,
    pub times: &'a [f32],
    pub rows: &'a [usize],
    pub angles: &'a [f32],
    pub budget: usize,
    pub batched: bool,
}
pub fn forward(c: &mut Checkpoint, hidden: &mut [f32], arena: &mut Arena, request: Request<'_>) -> Result<(), Error> {
    let budget = request.budget;
    let batched = request.batched;
    forward_with(c, hidden, arena, request, |p, c, x, k, y, n| {
        if batched {
            p.batch_into(c, x, y, budget)
        } else {
            x.chunks_exact(k).zip(y.chunks_exact_mut(n)).try_for_each(|(a, b)| {
                b.copy_from_slice(&p.forward(c, a, 0, n, budget)?);
                Ok(())
            })
        }
    })
}
pub fn forward_with(
    c: &mut Checkpoint,
    hidden: &mut [f32],
    arena: &mut Arena,
    request: Request<'_>,
    mut project: impl FnMut(&PackedLinear, &mut Checkpoint, &[f32], usize, &mut [f32], usize) -> Result<(), Error>,
) -> Result<(), Error> {
    let Request { layer, times, rows, angles, budget, batched: _ } = request;
    let g = Geometry::h3();
    let h = g.hidden;
    if times.is_empty()
        || times.len() > 4
        || times.iter().any(|v| !v.is_finite() || *v < 0. || *v > 1.)
        || hidden.len() != rows.len().checked_mul(h).ok_or(Error::Budget)?
        || rows.iter().any(|&r| r >= times.len() * 3)
    {
        return Err(bad());
    }
    let prefix = format!("blocks.{layer}");
    // This reference implementation is dense only; do not silently ignore trained sparse gates.
    if c.tensors().contains_key(&format!("{prefix}.attn.to_gate_compress.weight")) {
        return Err(Error::Unsupported);
    }
    let key = |s: &str| format!("{prefix}.{s}");
    let specs = [("attn.qkv_proj", h, 21504), ("attn.out_proj", 7168, h), ("mlp.fc1", h, 28672), ("mlp.fc2", 14336, h)];
    let mut projections = Vec::new();
    for (name, k, n) in specs {
        let p = PackedLinear::open(c, &key(name))?;
        if p.layout.cols != k || p.layout.rows != n || c.tensors().contains_key(&key(&format!("{name}.bias"))) {
            return Err(bad());
        }
        projections.push(p);
    }
    let load = |c: &mut Checkpoint, name: &str, shape: &[usize]| -> Result<Vec<f32>, Error> {
        if c.tensors().get(name).ok_or(Error::Missing)?.shape != shape {
            return Err(bad());
        }
        c.read_f32(name, budget)
    };
    let n1 = load(c, &key("norm1.weight"), &[h])?;
    let n2 = load(c, &key("norm2.weight"), &[h])?;
    let qn = load(c, &key("attn.q_norm.weight"), &[128])?;
    let kn = load(c, &key("attn.k_norm.weight"), &[128])?;
    let table_info = c.tensors().get("adaln_t_table").ok_or(Error::Missing)?;
    let [grid, t_dim] = table_info.shape.as_slice() else {
        return Err(bad());
    };
    let (grid, t_dim) = (*grid, *t_dim);
    if grid < 2 || !matches!(t_dim, 8 | 16) {
        return Err(bad());
    }
    let table = load(c, "adaln_t_table", &[grid, t_dim])?;
    let m = 18 * h;
    let required = (m.checked_mul(9 + times.len()).ok_or(Error::Budget)?).checked_mul(4).ok_or(Error::Budget)?;
    if required > budget {
        return Err(Error::Budget);
    }
    let w = load(c, &key("adaln_proj.linear.weight"), &[m, t_dim])?;
    let b = load(c, &key("adaln_proj.linear.bias"), &[m])?;
    let mut coords = Vec::with_capacity(times.len() * t_dim);
    for &t in times {
        let pos = t * (grid - 1) as f32;
        let lo = (pos.floor() as usize).min(grid - 2);
        let f = pos - lo as f32;
        for j in 0..t_dim {
            let a = table[lo * t_dim + j];
            coords.push(a + f * (table[(lo + 1) * t_dim + j] - a));
        }
    }
    let modulation = crate::ops::linear(&coords, &w, Some(&b), t_dim, m).map_err(|_| bad())?;
    drop(w);
    drop(b);
    drop(table);
    let cond = Conditioning {
        norm1: &n1,
        norm2: &n2,
        q_norm: &qn,
        k_norm: &kn,
        angles,
        modulation: &modulation,
        rows,
        epsilon: 1e-5,
    };
    let mut failure = None;
    let result = h3_block::forward(g, hidden, &cond, arena, |kind, x, k, y, n| {
        let p = &projections[match kind {
            Projection::Qkv => 0,
            Projection::AttentionOut => 1,
            Projection::FeedIn => 2,
            Projection::FeedOut => 3,
        }];
        let r = project(p, c, x, k, y, n);
        r.map_err(|e| {
            failure = Some(e);
            crate::ops::Error::Shape
        })
    });
    if let Some(e) = failure {
        return Err(e);
    }
    result.map_err(|_| bad())
}
