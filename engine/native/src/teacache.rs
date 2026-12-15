//! Reference-compatible TeaCache decision state for valid finite inputs.
//! A caller must keep the last successful model output when reuse is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    Compute,
    Reuse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidInput,
    Finished,
    ShapeChanged,
}

#[derive(Debug, Clone, Copy)]
pub struct Config {
    threshold: f64,
    start: usize,
    end: usize,
    total: usize,
}

impl Config {
    pub fn new(threshold: f64, start: usize, end: i64, total: usize) -> Result<Self, Error> {
        let total_i = i64::try_from(total).map_err(|_| Error::InvalidConfig)?;
        let end = if end < 0 { total_i.checked_add(end).ok_or(Error::InvalidConfig)? } else { end };
        if !threshold.is_finite() || threshold < 0.0 || total == 0 || end < 0 || end > total_i || start > total {
            return Err(Error::InvalidConfig);
        }
        Ok(Self { threshold, start, end: end as usize, total })
    }
}

/// CPU scalar correctness oracle; GPU implementations may use parallel reductions.
pub fn relative_l1(current: &[f32], previous: &[f32]) -> Result<f32, Error> {
    if current.is_empty() || current.len() != previous.len() {
        return Err(Error::InvalidInput);
    }
    let mut delta = 0.0_f32;
    let mut norm = 0.0_f32;
    for (&a, &b) in current.iter().zip(previous) {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::InvalidInput);
        }
        delta += (a - b).abs();
        norm += b.abs();
    }
    let n = current.len() as f32;
    let value = (delta / n) / (norm / n).max(1e-8);
    if !value.is_finite() {
        return Err(Error::InvalidInput);
    }
    Ok(value)
}

#[derive(Debug, Default, Clone)]
pub struct State {
    step: usize,
    previous: Option<Vec<f32>>,
    accumulated: f64,
    computed: usize,
    reused: usize,
}

impl State {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    pub fn counts(&self) -> (usize, usize) {
        (self.computed, self.reused)
    }
    pub fn accumulated(&self) -> f64 {
        self.accumulated
    }

    /// Called only when a compute decision can be fulfilled by the caller.
    /// If the model forward fails, discard the entire sampling state.
    pub fn advance(&mut self, config: Config, input: &[f32]) -> Result<Decision, Error> {
        if self.step >= config.total {
            return Err(Error::Finished);
        }
        if input.is_empty() || input.iter().any(|v| !v.is_finite()) {
            return Err(Error::InvalidInput);
        }
        if self.previous.as_ref().is_some_and(|p| p.len() != input.len()) {
            return Err(Error::ShapeChanged);
        }
        let mut decision = Decision::Compute;
        if self.step >= config.start && self.step < config.end {
            if let Some(previous) = &self.previous {
                let delta = f64::from(relative_l1(input, previous)?);
                let next = self.accumulated + delta;
                if next < config.threshold {
                    self.accumulated = next;
                    decision = Decision::Reuse;
                } else {
                    self.accumulated = 0.0;
                }
            }
        }
        match decision {
            Decision::Compute => {
                self.previous = Some(input.to_vec());
                self.computed += 1;
            }
            Decision::Reuse => self.reused += 1,
        }
        self.step += 1;
        Ok(decision)
    }
}
