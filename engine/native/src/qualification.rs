//! Bounded, allocation-free numerical comparison for inference qualification.
//! Keep the acceptance predicate separate from metrics so failed runs retain evidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metrics {
    pub count: usize,
    pub exact: usize,
    pub max_abs: f64,
    pub relative_l2: f64,
    pub cosine: f64,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Shape,
    NonFinite,
}
/// Compare borrowed slices in order, without materializing a concatenated tensor.
/// Inputs are f32; products and accumulations are f64 to avoid f32 overflow.
pub fn compare(parts: &[(&[f32], &[f32])]) -> Result<Metrics, Error> {
    let (mut count, mut exact) = (0usize, 0usize);
    let (mut error, mut ref_energy, mut candidate_energy, mut dot, mut max_abs) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for &(reference, candidate) in parts {
        if reference.len() != candidate.len() {
            return Err(Error::Shape);
        }
        count = count.checked_add(reference.len()).ok_or(Error::Shape)?;
        for (&a, &b) in reference.iter().zip(candidate) {
            if !a.is_finite() || !b.is_finite() {
                return Err(Error::NonFinite);
            }
            exact += usize::from(a == b);
            let (a, b) = (f64::from(a), f64::from(b));
            let d = a - b;
            error += d * d;
            ref_energy += a * a;
            candidate_energy += b * b;
            dot += a * b;
            max_abs = max_abs.max(d.abs());
        }
    }
    if count == 0 {
        return Err(Error::Shape);
    }
    let relative_l2 = if ref_energy > 0. { (error / ref_energy).sqrt() } else { error.sqrt() };
    let cosine =
        if ref_energy > 0. && candidate_energy > 0. { dot / (ref_energy.sqrt() * candidate_energy.sqrt()) } else { 0. };
    if !relative_l2.is_finite() || !cosine.is_finite() {
        return Err(Error::NonFinite);
    }
    Ok(Metrics { count, exact, max_abs, relative_l2, cosine })
}
impl Metrics {
    pub fn accepted(self, exact_required: bool, threshold: f64) -> bool {
        if exact_required {
            self.exact == self.count
        } else {
            threshold.is_finite() && threshold > 0. && self.relative_l2 < threshold
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_matches_unsplit() {
        let a = [1., -2., 3., 4.];
        let b = [1., -1., 2., 4.];
        let x = compare(&[(&a, &b)]).unwrap();
        let y = compare(&[(&a[..2], &b[..2]), (&a[2..], &b[2..])]).unwrap();
        assert_eq!(x, y);
        assert_eq!(x.count, 4);
        assert_eq!(x.exact, 2);
        assert_eq!(x.max_abs, 1.);
        assert_eq!(x.relative_l2, (2f64 / 30.).sqrt());
        assert!(!x.accepted(true, 1e-3));
        assert!(!x.accepted(false, 1e-3));
    }
    #[test]
    fn zero_reference_and_extremes() {
        let x = compare(&[(&[0., 0.], &[0., 0.])]).unwrap();
        assert!(x.accepted(true, 1e-3));
        assert!(x.accepted(false, 1e-3));
        assert_eq!(compare(&[(&[0.], &[2.])]).unwrap().relative_l2, 2.);
        let x = compare(&[(&[f32::MAX], &[-f32::MAX])]).unwrap();
        assert_eq!(x.relative_l2, 2.);
        assert!(x.max_abs.is_finite());
    }
    #[test]
    fn fail_closed() {
        assert_eq!(compare(&[]), Err(Error::Shape));
        assert_eq!(compare(&[(&[1.], &[])]), Err(Error::Shape));
        assert_eq!(compare(&[(&[1.], &[f32::NAN])]), Err(Error::NonFinite));
        assert_eq!(compare(&[(&[f32::INFINITY], &[1.])]), Err(Error::NonFinite));
        let x = compare(&[(&[1.], &[1.])]).unwrap();
        assert!(!x.accepted(false, f64::NAN));
    }
}
