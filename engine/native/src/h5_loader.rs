use crate::checkpoint::{Checkpoint, Error};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Read,
    path::{Component, Path},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const H: usize = 5376;
#[derive(Deserialize)]
struct Config {
    format: String,
    base_model: String,
    base_bytes: u64,
    base_header_sha256: String,
    adapter_file: String,
    adapter_sha256: String,
    adapter_bytes: u64,
    blocks: Vec<usize>,
    ranks: Vec<usize>,
    operator: String,
    placement: String,
    calibration_input: Option<String>,
    enabled: bool,
}
pub struct Adapter {
    rank: usize,
    a: Vec<f32>,
    b: Vec<f32>,
    calls: std::sync::atomic::AtomicUsize,
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}
impl Adapter {
    pub fn calls(&self) -> usize {
        self.calls.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn apply(&self, y: &mut [f32]) -> std::result::Result<(), Error> {
        if y.len() % H != 0 {
            return Err(Error::Invalid("H5 output shape"));
        }
        let mut z = [0f32; 16];
        for v in y.chunks_exact_mut(H) {
            for (k, a) in self.a.chunks_exact(H).enumerate() {
                z[k] = dot(a, v);
            }
            for (j, b) in self.b.chunks_exact(self.rank).enumerate() {
                v[j] += dot(b, &z[..self.rank]);
            }
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid("H5 nonfinite output"));
        }
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}
fn sha(data: &[u8]) -> String {
    format!("{:X}", Sha256::digest(data))
}
fn single_name(s: &str) -> bool {
    let mut c = Path::new(s).components();
    matches!(c.next(), Some(Component::Normal(_))) && c.next().is_none() && !s.contains(['/', '\\', ':'])
}
fn require(ok: bool, why: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(why.to_string().into())
    }
}
pub fn load(config: &Path, base: &Path) -> Result<BTreeMap<String, Adapter>> {
    require(fs::metadata(config)?.len() <= 16384, "H5 config cap")?;
    let raw = fs::read_to_string(config)?;
    let c: Config = serde_json::from_str(raw.trim_start_matches('\u{feff}'))?;
    require(
        c.format == "bunon_dense_quant_residual_bundle_v1"
            && c.operator == "y+B(Ay)"
            && c.placement == "post_fc2_pre_residual_gate",
        "H5 operator/format mismatch",
    )?;
    require(c.blocks == [15, 24, 34] && c.ranks == [16, 8, 16], "H5 unsupported blocks/ranks")?;
    require(
        c.calibration_input
            .as_deref()
            .map_or(true, |v| v == "exact packed FC2 output from original Ojon FC1->SiLU*up->FC2"),
        "H5 calibration input mismatch",
    )?;
    if !c.enabled {
        return Ok(BTreeMap::new());
    }
    require(single_name(&c.adapter_file) && single_name(&c.base_model), "H5 invalid filename")?;
    require(
        base.file_name().and_then(|s| s.to_str()) == Some(&c.base_model) && fs::metadata(base)?.len() == c.base_bytes,
        "H5 base identity mismatch",
    )?;
    let mut f = File::open(base)?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n)?;
    let n = u64::from_le_bytes(n);
    require(n > 0 && n <= 16 << 20, "H5 base header cap")?;
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header)?;
    require(sha(&header).eq_ignore_ascii_case(&c.base_header_sha256), "H5 base header hash mismatch")?;
    let path = config.parent().ok_or("H5 config parent")?.join(&c.adapter_file);
    require(c.adapter_bytes <= 2 << 20 && fs::metadata(&path)?.len() == c.adapter_bytes, "H5 adapter size mismatch")?;
    require(sha(&fs::read(&path)?).eq_ignore_ascii_case(&c.adapter_sha256), "H5 adapter hash mismatch")?;
    let mut a = Checkpoint::open(&path, 2 << 20)?;
    require(a.tensors().len() == 6, "H5 tensor count")?;
    let mut out = BTreeMap::new();
    for (&layer, &rank) in c.blocks.iter().zip(&c.ranks) {
        let prefix = format!("blocks.{layer}.mlp.output_residual");
        let ka = format!("{prefix}.lora_A.weight");
        let kb = format!("{prefix}.lora_B.weight");
        for (key, shape) in [(&ka, [rank, H]), (&kb, [H, rank])] {
            let t = a.tensors().get(key).ok_or("H5 missing tensor")?;
            require(t.shape == shape && t.dtype == "BF16", "H5 tensor shape/dtype mismatch")?;
        }
        let aa = a.read_f32(&ka, 2 << 20)?;
        let bb = a.read_f32(&kb, 2 << 20)?;
        require(aa.iter().chain(&bb).all(|v| v.is_finite()), "H5 nonfinite weights")?;
        out.insert(format!("blocks.{layer}"), Adapter { rank, a: aa, b: bb, calls: Default::default() });
    }
    Ok(out)
}
