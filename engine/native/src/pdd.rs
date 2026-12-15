//! PDD metadata and base-plus-residual head composition.
use crate::{
    checkpoint::{Checkpoint, Error},
    sampling::Schedule,
};
fn bad() -> Error {
    Error::Invalid("PDD schedule/head contract")
}
#[derive(Clone, Debug)]
pub struct Pdd {
    grid: Vec<f32>,
}
impl Pdd {
    pub fn new(grid: Vec<f32>) -> Result<Self, Error> {
        if grid.len() < 2
            || grid.len() > 65
            || grid[0] != 1.
            || grid.last() != Some(&0.)
            || grid.iter().any(|x| !x.is_finite() || !(0. ..=1.).contains(x))
            || grid.windows(2).any(|x| x[0] <= x[1])
        {
            return Err(bad());
        }
        Ok(Self { grid })
    }
    pub fn from_checkpoint(c: &Checkpoint) -> Result<Option<Self>, Error> {
        let n = c
            .tensors()
            .get("final_layer.video_out.weight")
            .ok_or(Error::Missing)?
            .shape
            .first()
            .copied()
            .ok_or_else(bad)?;
        if n == 0 || !n.is_multiple_of(96) {
            return Err(bad());
        }
        if n == 96 {
            return Ok(None);
        }
        let cfg: serde_json::Value = serde_json::from_str(c.metadata().get("config").ok_or_else(bad)?)?;
        let v = &cfg["transformer"];
        if v["pdd_steps"].as_u64() != Some((n / 96) as u64) {
            return Err(bad());
        }
        let grid: Vec<f32> = serde_json::from_value(v["pdd_sigmas"].clone())?;
        if grid.len() != n / 96 + 1 {
            return Err(bad());
        }
        Ok(Some(Self::new(grid)?))
    }
    pub fn grid(&self) -> &[f32] {
        &self.grid
    }
    pub fn coefficients(&self, current: f32, next: f32) -> Result<Vec<f32>, Error> {
        if !current.is_finite() || !next.is_finite() || current > 1. || next < 0. || current <= next {
            return Err(bad());
        }
        let n = self.grid.len() - 1;
        let nearest = |x: f32| {
            let mut best = 0;
            for i in 1..self.grid.len() {
                if (self.grid[i] - x).abs() < (self.grid[best] - x).abs() {
                    best = i;
                }
            }
            best
        };
        let start = nearest(current).min(n - 1);
        let stop = nearest(next).max(start + 1).min(n);
        let mut w = vec![0.; n];
        w[0] = 1.;
        let sum = self.grid[start] - self.grid[stop];
        for (k, v) in w.iter_mut().enumerate().take(stop).skip(start.max(1)) {
            *v = (self.grid[k] - self.grid[k + 1]) / sum;
        }
        Ok(w)
    }
    pub fn schedule(&self) -> Result<Schedule, Error> {
        Schedule::from_base(&self.grid, 1., 1.).map_err(|_| bad())
    }
}
pub fn combine(rows: &[f32], features: usize, weights: &[f32]) -> Result<Vec<f32>, Error> {
    let stride = features.checked_mul(weights.len()).ok_or(Error::Budget)?;
    if stride == 0 || !rows.len().is_multiple_of(stride) || weights.iter().any(|v| !v.is_finite()) {
        return Err(bad());
    }
    let mut out = Vec::with_capacity(rows.len() / weights.len());
    for r in rows.chunks_exact(stride) {
        for j in 0..features {
            let y = weights.iter().enumerate().map(|(k, &w)| w * r[k * features + j]).sum::<f32>();
            if !y.is_finite() {
                return Err(bad());
            }
            out.push(y);
        }
    }
    Ok(out)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn base_and_residual() {
        let p = Pdd::new(vec![1., 0.75, 0.5, 0.]).unwrap();
        assert_eq!(p.coefficients(1., 0.75).unwrap(), [1., 0., 0.]);
        assert_eq!(p.coefficients(0.75, 0.5).unwrap(), [1., 1., 0.]);
        let w = p.coefficients(0.75, 0.).unwrap();
        assert!((w[1] - 1. / 3.).abs() < 1e-6);
        assert!((w[2] - 2. / 3.).abs() < 1e-6);
        assert_eq!(combine(&[2., 4., 3., 6., 9., 12.], 2, &[1., 1., 0.]).unwrap(), [5., 10.]);
        assert!(Pdd::new(vec![1., 0.5, 0.5, 0.]).is_err());
        assert!(p.coefficients(0.2, 0.3).is_err());
    }
}
