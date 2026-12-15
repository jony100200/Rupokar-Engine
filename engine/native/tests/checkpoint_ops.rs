use rupokar_native::{
    block::AttentionBlock,
    checkpoint::{Checkpoint, Error},
    ops,
};
use std::path::PathBuf;
fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}
fn get(c: &mut Checkpoint, n: &str) -> Vec<f32> {
    c.read_f32(n, 1_000_000).unwrap()
}
fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    let max = a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0_f32, f32::max);
    println!("max abs error: {max}");
    assert!(max <= tol, "{max} > {tol}");
}
#[test]
fn real_checkpoint_and_weighted_forward() {
    let mut c = Checkpoint::open(fixture("tiny_block.safetensors"), 1_000_000).unwrap();
    assert_eq!(c.tensors()["x"].shape, [5, 8]);
    assert_eq!(c.tensors().len(), 15);
    assert!(matches!(c.read_f32("x", 10), Err(Error::Budget)));
    let x = get(&mut c, "x");
    let norm = get(&mut c, "norm");
    let wq = get(&mut c, "wq");
    let wk = get(&mut c, "wk");
    let wv = get(&mut c, "wv");
    let wo = get(&mut c, "wo");
    let bias = get(&mut c, "bias");
    let z = ops::rms_norm(&x, &norm, 1e-6).unwrap();
    close(&z, &get(&mut c, "z"), 2e-6);
    let q = ops::linear(&z, &wq, None, 8, 8).unwrap();
    close(&q, &get(&mut c, "q"), 2e-6);
    let k = ops::linear(&z, &wk, None, 8, 8).unwrap();
    let v = ops::linear(&z, &wv, None, 8, 8).unwrap();
    close(&ops::attention(&q, &k, &v, 8).unwrap(), &get(&mut c, "attn"), 2e-6);
    let block = AttentionBlock {
        dimension: 8,
        norm: &norm,
        q: &wq,
        k: &wk,
        v: &wv,
        output: &wo,
        bias: Some(&bias),
        epsilon: 1e-6,
    };
    close(&block.forward(&x).unwrap(), &get(&mut c, "expected"), 3e-6);
    assert_eq!(get(&mut c, "half"), vec![0.0, -0.0, 1.0, -2.0, 65504.0, 2f32.powi(-24)]);
    assert_eq!(get(&mut c, "bfloat"), vec![0.0, -0.0, 1.0, -2.0, 3.25]);
    let mut bytes = [0u8; 4];
    c.read_range("x", 0, &mut bytes).unwrap();
    assert_eq!(f32::from_le_bytes(bytes), x[0]);
    assert!(c.read_range("x", u64::MAX, &mut bytes).is_err());
}
#[test]
fn attention_matches_torch() {
    for i in 0..4 {
        let mut c = Checkpoint::open(fixture(&format!("attention_{i}.safetensors")), 1_000_000).unwrap();
        let d = c.tensors()["q"].shape[1];
        let q = get(&mut c, "q");
        let k = get(&mut c, "k");
        let v = get(&mut c, "v");
        close(&ops::attention(&q, &k, &v, d).unwrap(), &get(&mut c, "expected"), 3e-6);
    }
}
#[test]
fn malformed_and_budget_rejected() {
    for n in ["bad_duplicate", "bad_span", "bad_gap"] {
        assert!(Checkpoint::open(fixture(&format!("{n}.safetensors")), 1_000_000).is_err());
    }
    assert!(matches!(Checkpoint::open(fixture("tiny_block.safetensors"), 4), Err(Error::Budget)));
}
