//! CodecOPSD-compatible post-codec ranking and keep-mask primitives.
//! Codec signal extraction and distilled model integration are separate work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    InvalidInput,
    InvalidDrop,
}

pub fn frame_starts(frames: usize, chunk: Option<usize>, step: usize) -> Result<Vec<usize>, Error> {
    if frames == 0 || step == 0 || chunk == Some(0) {
        return Err(Error::InvalidInput);
    }
    let mut out = Vec::new();
    let chunk = chunk.unwrap_or(frames);
    for start in (0..frames).step_by(chunk) {
        out.push(start);
        let end = start.saturating_add(chunk).min(frames);
        out.extend((start + 1..end).step_by(step));
    }
    Ok(out)
}

fn ranks(input: &[f32]) -> Vec<f32> {
    let n = input.len();
    let mut result = vec![0.0; n];
    if n < 2 {
        return result;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| input[a].partial_cmp(&input[b]).expect("validated finite"));
    if input[order[0]] == input[order[n - 1]] {
        return result;
    }
    let mut begin = 0;
    while begin < n {
        let mut end = begin + 1;
        while end < n && input[order[begin]] == input[order[end]] {
            end += 1;
        }
        let r = (begin as f32 + (end - begin - 1) as f32 / 2.0) / (n - 1) as f32;
        for &idx in &order[begin..end] {
            result[idx] = r;
        }
        begin = end;
    }
    result
}

pub fn priority_keep(motion: &[f32], residual: &[f32], drop: f64) -> Result<Vec<bool>, Error> {
    if motion.is_empty()
        || motion.len() != residual.len()
        || motion.iter().chain(residual).any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(Error::InvalidInput);
    }
    if !(0.0 < drop && drop < 1.0) {
        return Err(Error::InvalidDrop);
    }
    let m = ranks(motion);
    let r = ranks(residual);
    let score: Vec<f32> = r.iter().zip(m).map(|(&r, m)| r * (1.0 + m)).collect();
    let n = score.len();
    let k = ((1.0 - drop) * n as f64).round_ties_even().max(1.0) as usize;
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).expect("finite ranks"));
    let mut keep = vec![false; n];
    for &idx in &order[..k.min(n)] {
        keep[idx] = true;
    }
    Ok(keep)
}
