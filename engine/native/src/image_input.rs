//! Bounded image-only input exchange. Encoder output is supplied by the caller;
//! this is not an encoder, tokenizer, or authentication of model provenance.
use crate::checkpoint::{Checkpoint, Error};
use std::io::{Read, Write};
use std::path::Path;
pub const SCHEMA: &str = "rupokar.h3-image-input/1";
const WIDTH: usize = 5120;
const MAX_CONTEXT: usize = 256;
const MAX_SIDE: usize = 64;
const MAX_TOKENS: usize = 1024;
const HEADER_BUDGET: usize = 64 * 1024;
const READ_BUDGET: usize = 16 * 1024 * 1024;
#[derive(Debug)]
pub struct ImageInput {
    pub context: Vec<f32>,
    pub latent: Vec<f32>,
    pub side: usize,
    pub encoder: String,
}
fn invalid() -> Error {
    Error::Invalid("H3 image input contract")
}
/// Import one upstream SaveConditioning entry. Text-only: tags must all be 1,
/// and any attention mask must be all-valid. No references or scheduled options.
pub fn load_comfy_text(path: impl AsRef<Path>, side: usize) -> Result<Vec<f32>, Error> {
    if side == 0 || side > MAX_SIDE || !side.is_multiple_of(2) {
        return Err(invalid());
    }
    let mut c = Checkpoint::open(path, HEADER_BUDGET)?;
    let options = c.metadata().get("conditioning_options").ok_or_else(invalid)?;
    if !serde_json::from_str::<serde_json::Value>(options)?.as_object().is_some_and(|m| m.is_empty()) {
        return Err(invalid());
    }
    if c.tensors().keys().any(|k| !matches!(k.as_str(), "conditioning" | "minimax_token_tags" | "attention_mask")) {
        return Err(invalid());
    }
    let t = c.tensors().get("conditioning").ok_or(Error::Missing)?;
    let [1, n, WIDTH] = t.shape.as_slice() else {
        return Err(invalid());
    };
    let n = *n;
    if !(1..=MAX_CONTEXT).contains(&n) || !matches!(t.dtype.as_str(), "F32" | "F16" | "BF16") {
        return Err(invalid());
    }
    if n + side * side / 4 > MAX_TOKENS {
        return Err(Error::Budget);
    }
    let tags = c.tensors().get("minimax_token_tags").ok_or(Error::Missing)?;
    if tags.shape != [n] || tags.dtype != "I64" {
        return Err(invalid());
    }
    let mut raw = vec![0; n * 8];
    c.read_range("minimax_token_tags", 0, &mut raw)?;
    if raw.as_chunks::<8>().0.iter().any(|v| *v != 1i64.to_le_bytes()) {
        return Err(invalid());
    }
    if let Some(mask) = c.tensors().get("attention_mask") {
        if mask.shape != [1, n] && mask.shape != [n] {
            return Err(invalid());
        }
        let width = match mask.dtype.as_str() {
            "BOOL" | "U8" => 1,
            "I64" => 8,
            "I32" => 4,
            _ => return Err(invalid()),
        };
        raw.resize(n * width, 0);
        c.read_range("attention_mask", 0, &mut raw)?;
        if raw.chunks_exact(width).any(|v| v[0] != 1 || v[1..].iter().any(|&b| b != 0)) {
            return Err(invalid());
        }
    }
    let context = c.read_f32("conditioning", READ_BUDGET)?;
    if context.iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    Ok(context)
}
/// Convert external conditioning and an exact little-endian F32 starting latent
/// to the existing native exchange format; never replace an existing output.
pub fn pack_comfy_text(
    conditioning: impl AsRef<Path>,
    latent: impl AsRef<Path>,
    side: usize,
    encoder: &str,
    output: impl AsRef<Path>,
) -> Result<usize, Error> {
    if encoder.trim().is_empty() || encoder.len() > 512 {
        return Err(invalid());
    }
    let context = load_comfy_text(conditioning, side)?;
    let mut file = std::fs::File::open(latent)?;
    let size = 24 * side * side * 4;
    if file.metadata()?.len() != size as u64 {
        return Err(invalid());
    }
    let mut z = vec![0; size];
    file.read_exact(&mut z)?;
    if file.read(&mut [0; 1])? != 0 || z.as_chunks::<4>().0.iter().any(|v| !f32::from_le_bytes(*v).is_finite()) {
        return Err(invalid());
    }
    let n = context.len() / WIDTH;
    let offset = context.len() * 4;
    let mut header = serde_json::to_vec(&serde_json::json!({
        "__metadata__":{"schema":SCHEMA,"encoder":encoder},
        "context":{"dtype":"F32","shape":[n,WIDTH],"data_offsets":[0,offset]},
        "initial_latent":{"dtype":"F32","shape":[24,1,side,side],"data_offsets":[offset,offset+size]}
    }))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let path = output.as_ref();
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
    let result = (|| -> std::io::Result<()> {
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(&header)?;
        for v in context {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&z)?;
        out.flush()
    })();
    if let Err(e) = result {
        let _ = std::fs::remove_file(path);
        return Err(e.into());
    }
    Ok(n)
}
pub fn load(path: impl AsRef<Path>, side: usize) -> Result<ImageInput, Error> {
    if side == 0 || side > MAX_SIDE || !side.is_multiple_of(2) {
        return Err(invalid());
    }
    let mut c = Checkpoint::open(path, HEADER_BUDGET)?;
    if c.metadata().get("schema").map(String::as_str) != Some(SCHEMA) || c.tensors().len() != 2 {
        return Err(invalid());
    }
    let encoder =
        c.metadata().get("encoder").filter(|s| !s.trim().is_empty() && s.len() <= 512).ok_or_else(invalid)?.clone();
    let t = c.tensors().get("context").ok_or(Error::Missing)?;
    if t.shape.len() != 2
        || t.shape[1] != WIDTH
        || !(1..=MAX_CONTEXT).contains(&t.shape[0])
        || !matches!(t.dtype.as_str(), "F32" | "F16" | "BF16")
    {
        return Err(invalid());
    }
    if t.shape[0] + side * side / 4 > MAX_TOKENS {
        return Err(Error::Budget);
    }
    let z = c.tensors().get("initial_latent").ok_or(Error::Missing)?;
    if z.shape != [24, 1, side, side] || z.dtype != "F32" {
        return Err(invalid());
    }
    let context = c.read_f32("context", READ_BUDGET)?;
    let latent = c.read_f32("initial_latent", READ_BUDGET)?;
    if context.iter().chain(&latent).any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    Ok(ImageInput { context, latent, side, encoder })
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        io::Write,
        sync::atomic::{AtomicUsize, Ordering},
    };
    static ID: AtomicUsize = AtomicUsize::new(0);
    struct Fixture(std::path::PathBuf);
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }
    fn fixture(schema: &str, shape: [usize; 2], nan: bool, extra: bool) -> Fixture {
        let name = std::env::temp_dir().join(format!(
            "rpk-h3-input-{}-{}.st",
            std::process::id(),
            ID.fetch_add(1, Ordering::Relaxed)
        ));
        let n = shape.iter().product::<usize>();
        let mut header = serde_json::json!({
            "__metadata__":{"schema":schema,"encoder":"synthetic-test"},
            "context":{"dtype":"F32","shape":shape,"data_offsets":[0,n*4]},
            "initial_latent":{"dtype":"F32","shape":[24,1,2,2],"data_offsets":[n*4,(n+96)*4]}
        });
        if extra {
            header["extra"] = serde_json::json!({"dtype":"F32","shape":[0],"data_offsets":[(n+96)*4,(n+96)*4]});
        }
        let h = serde_json::to_vec(&header).unwrap();
        let mut f = fs::File::create(&name).unwrap();
        f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&h).unwrap();
        for i in 0..n + 96 {
            let v = if nan && i == 0 { f32::NAN } else { i as f32 / 1024. };
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        Fixture(name)
    }
    #[test]
    fn valid_order_and_shape() {
        let f = fixture(SCHEMA, [2, 5120], false, false);
        let i = load(&f.0, 2).unwrap();
        assert_eq!(i.context.len(), 10240);
        assert_eq!(i.latent.len(), 96);
        assert_eq!(i.context[5120], 5.);
        assert_eq!(i.latent[0], 10.);
        assert_eq!(i.encoder, "synthetic-test");
    }
    #[test]
    fn comfy_text_roundtrip_and_rejections() {
        fn temp() -> Fixture {
            Fixture(std::env::temp_dir().join(format!(
                "rpk-h3-comfy-{}-{}.st",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            )))
        }
        let latent = temp();
        let z: Vec<f32> = (0..96).map(|i| i as f32 / 16.).collect();
        fs::write(&latent.0, z.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
        for (dtype, width, unit) in [
            ("F32", 4, 1f32.to_le_bytes().to_vec()),
            ("F16", 2, 0x3c00u16.to_le_bytes().to_vec()),
            ("BF16", 2, 0x3f80u16.to_le_bytes().to_vec()),
        ] {
            let bytes = 2 * WIDTH * width;
            for (tag, mask, options, accepted) in [
                (1i64, 1u8, "{}", true),
                (0, 1, "{}", false),
                (1, 0, "{}", false),
                (1, 1, r#"{"strength":0.5}"#, false),
            ] {
                let c = temp();
                let out = temp();
                let header = serde_json::to_vec(&serde_json::json!({
                    "__metadata__":{"conditioning_options":options},
                    "conditioning":{"dtype":dtype,"shape":[1,2,WIDTH],"data_offsets":[0,bytes]},
                    "minimax_token_tags":{"dtype":"I64","shape":[2],"data_offsets":[bytes,bytes+16]},
                    "attention_mask":{"dtype":"BOOL","shape":[1,2],"data_offsets":[bytes+16,bytes+18]}
                }))
                .unwrap();
                let mut f = fs::File::create(&c.0).unwrap();
                f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
                f.write_all(&header).unwrap();
                f.write_all(&unit.repeat(2 * WIDTH)).unwrap();
                f.write_all(&tag.to_le_bytes().repeat(2)).unwrap();
                f.write_all(&[mask; 2]).unwrap();
                drop(f);
                let result = pack_comfy_text(&c.0, &latent.0, 2, "fixture", &out.0);
                assert_eq!(result.is_ok(), accepted);
                if accepted {
                    let loaded = load(&out.0, 2).unwrap();
                    assert_eq!(loaded.context, vec![1.; 2 * WIDTH]);
                    assert_eq!(loaded.latent, z);
                    assert_eq!(loaded.encoder, "fixture");
                    assert!(pack_comfy_text(&c.0, &latent.0, 2, "fixture", &out.0).is_err());
                } else {
                    assert!(!out.0.exists());
                }
            }
        }
    }
    #[test]
    fn rejects_duplicate_header_fields() {
        let valid = r#"{"__metadata__":{"schema":"rupokar.h3-image-input/1","encoder":"fixture"},"context":{"dtype":"F32","shape":[1,5120],"data_offsets":[0,20480]},"initial_latent":{"dtype":"F32","shape":[24,1,2,2],"data_offsets":[20480,20864]}}"#;
        for (needle, duplicate) in [
            (r#""schema":"rupokar.h3-image-input/1""#, r#""schema":"wrong","schema":"rupokar.h3-image-input/1""#),
            (r#""dtype":"F32""#, r#""dtype":"I8","dtype":"F32""#),
            (r#""shape":[1,5120]"#, r#""shape":[1],"shape":[1,5120]"#),
            (r#""data_offsets":[0,20480]"#, r#""data_offsets":[0,0],"data_offsets":[0,20480]"#),
        ] {
            let header = valid.replacen(needle, duplicate, 1);
            let f = Fixture(std::env::temp_dir().join(format!(
                "rpk-h3-duplicate-{}-{}.st",
                std::process::id(),
                ID.fetch_add(1, Ordering::Relaxed)
            )));
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(header.as_bytes());
            bytes.resize(bytes.len() + 20864, 0);
            fs::write(&f.0, bytes).unwrap();
            assert!(load(&f.0, 2).is_err(), "accepted duplicate {needle}");
        }
    }
    #[test]
    fn rejects_invalid_contract() {
        for (schema, shape, nan, extra) in [
            ("wrong", [1, 5120], false, false),
            (SCHEMA, [1, 5119], false, false),
            (SCHEMA, [1, 5120], true, false),
            (SCHEMA, [1, 5120], false, true),
        ] {
            let f = fixture(schema, shape, nan, extra);
            assert!(load(&f.0, 2).is_err());
        }
        let f = fixture(SCHEMA, [1, 5120], false, false);
        for side in [0, 1, 4, 64, 66, usize::MAX] {
            assert!(load(&f.0, side).is_err());
        }
    }
}
