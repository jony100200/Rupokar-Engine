//! Small exact pre-norm attention block. This is a reusable primitive, not the full H3 DiT.
use crate::ops::{self, Error};
pub struct AttentionBlock<'a> {
    pub dimension: usize,
    pub norm: &'a [f32],
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub output: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub epsilon: f32,
}
impl AttentionBlock<'_> {
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, Error> {
        let d = self.dimension;
        if self.norm.len() != d {
            return Err(Error::Shape);
        }
        let norm = ops::rms_norm(input, self.norm, self.epsilon)?;
        let q = ops::linear(&norm, self.q, None, d, d)?;
        let k = ops::linear(&norm, self.k, None, d, d)?;
        let v = ops::linear(&norm, self.v, None, d, d)?;
        let a = ops::attention(&q, &k, &v, d)?;
        let mut y = ops::linear(&a, self.output, self.bias, d, d)?;
        for (out, &x) in y.iter_mut().zip(input) {
            *out += x;
            if !out.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        Ok(y)
    }
}
