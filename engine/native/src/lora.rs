//! Explicit-target, bounded rank-factor loading and CPU reference application.
//! Conventional weight LoRA: y += strength * alpha/r * B(Ax).
//! H5 output-residual adapters are deliberately a different contract.
use crate::checkpoint::{Checkpoint, Error};

pub struct Projection {
    input: usize,
    output: usize,
    rank: usize,
    scale: f32,
    a: Vec<f32>,
    b: Vec<f32>,
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x,&y)| x as f64*y as f64).sum::<f64>() as f32
}
fn bad() -> Error { Error::Invalid("weight LoRA contract") }
impl Projection {
    pub fn new(input: usize, output: usize, rank: usize, alpha: f32, strength: f32, a: Vec<f32>, b: Vec<f32>) -> Result<Self, Error> {
        if input == 0 || output == 0 || rank == 0 || rank > 256
            || rank.checked_mul(input) != Some(a.len())
            || rank.checked_mul(output) != Some(b.len())
            || !alpha.is_finite() || !strength.is_finite()
            || a.iter().chain(&b).any(|x| !x.is_finite()) { return Err(bad()); }
        let scale = (alpha/rank as f32)*strength;
        if !scale.is_finite() { return Err(bad()); }
        Ok(Self { input, output, rank, scale, a, b })
    }
    pub fn dimensions(&self) -> (usize,usize,usize) { (self.input,self.output,self.rank) }
    pub fn resident_bytes(&self) -> usize { (self.a.len()+self.b.len())*4 }
    /// Load exactly one pair from an explicitly selected checkpoint target.
    /// No auto-remapping or assumption that H5 output corrections are weight LoRAs.
    /// The caller must authenticate the target/base compatibility and supply alpha.
    pub fn load(c: &mut Checkpoint, target: &str, input: usize, output: usize,
                alpha: f32, strength: f32, budget: usize) -> Result<Self, Error> {
        if target.is_empty() || target.contains("output_residual") { return Err(bad()); }
        let names = [(".lora_A.weight",".lora_B.weight"),
                     (".lora_down.weight",".lora_up.weight"),
                     (".lora_A.default.weight",".lora_B.default.weight")];
        let mut pair = None;
        for (ka,kb) in names {
            let a=format!("{target}{ka}"); let b=format!("{target}{kb}");
            match (c.tensors().contains_key(&a), c.tensors().contains_key(&b)) {
                (true,true) if pair.is_none() => pair=Some((a,b)),
                (false,false) => {},
                _ => return Err(bad()),
            }
        }
        let (ka,kb)=pair.ok_or(Error::Missing)?;
        let a=&c.tensors()[&ka]; let b=&c.tensors()[&kb];
        let rank=*a.shape.first().ok_or_else(bad)?;
        if rank==0 || rank>256 || a.shape != [rank,input] || b.shape != [output,rank] || input==0 || output==0
            || !matches!(a.dtype.as_str(),"F32"|"F16"|"BF16") || !matches!(b.dtype.as_str(),"F32"|"F16"|"BF16") {
            return Err(bad());
        }
        let abytes=a.elements()?.checked_mul(4).ok_or(Error::Budget)?;
        let bbytes=b.elements()?.checked_mul(4).ok_or(Error::Budget)?;
        // Decoded factors plus the read_f32 transient buffer, which is <= 1 MiB.
        let need=abytes.checked_add(bbytes).and_then(|v|v.checked_add(1<<20)).ok_or(Error::Budget)?;
        if need>budget { return Err(Error::Budget); }
        let aa=c.read_f32(&ka,budget)?;
        let bb=c.read_f32(&kb,budget-abytes)?;
        Self::new(input,output,rank,alpha,strength,aa,bb)
    }
    /// Input and output are token-major. Scratch is bounded to one rank vector.
    /// A zero strength is an exact no-op.
    pub fn add(&self, x: &[f32], y: &mut [f32]) -> Result<(),Error> {
        if x.len()%self.input!=0 || (x.len()/self.input).checked_mul(self.output)!=Some(y.len())
            || x.iter().chain(y.iter()).any(|v|!v.is_finite()) { return Err(bad()); }
        if self.scale==0. {return Ok(());}
        let mut z=[0f32;256];
        for (u,v) in x.chunks_exact(self.input).zip(y.chunks_exact_mut(self.output)) {
            for (dst,row) in z[..self.rank].iter_mut().zip(self.a.chunks_exact(self.input)) { *dst=dot(row,u); }
            for (dst,row) in v.iter_mut().zip(self.b.chunks_exact(self.rank)) { *dst+=self.scale*dot(row,&z[..self.rank]); }
        }
        if y.iter().any(|v|!v.is_finite()) {return Err(bad());}
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_matches_explicit_fold_and_stack() {
        let a=vec![1.,2.,3.,-1.,0.,2.]; let b=vec![2.,1.,-1.,3.];
        let x=[1.,-2.,3.,4.,0.,-1.]; let mut y=[3.,5.,7.,9.]; let orig=y;
        let l=Projection::new(3,2,2,4.,0.25,a.clone(),b.clone()).unwrap();
        l.add(&x,&mut y).unwrap();l.add(&x,&mut y).unwrap();
        for t in 0..2 {for o in 0..2 {
            let delta:f32=(0..3).map(|i| (0..2).map(|r|b[o*2+r]*a[r*3+i]).sum::<f32>()*x[t*3+i]).sum();
            assert_eq!(y[t*2+o],orig[t*2+o]+delta);
        }}
        assert_eq!(l.resident_bytes(),40);
    }
    #[test]
    fn zero_strength_and_invalid_shapes() {
        let p=Projection::new(2,1,1,1.,0.,vec![1.,1.],vec![2.]).unwrap();
        let mut y=[-0.0f32];
        p.add(&[4.,5.],&mut y).unwrap(); assert_eq!(y[0].to_bits(),(-0.0f32).to_bits());
        assert!(p.add(&[1.],&mut y).is_err());
        assert!(p.add(&[f32::NAN,1.],&mut y).is_err());
        assert!(Projection::new(1,1,0,1.,1.,vec![],vec![]).is_err());
        assert!(Projection::new(1,1,1,f32::NAN,1.,vec![1.],vec![1.]).is_err());
        assert!(Projection::new(1,1,1,1.,1.,vec![f32::INFINITY],vec![1.]).is_err());
    }
}

/// Explicit dense H3 FFN adapter bank. Memory cap includes all resident factors
/// and one shared transfer scratch, not the base checkpoint's own cache.
pub struct FfnBank {
    entries: std::collections::BTreeMap<String, Vec<Projection>>,
    resident: usize,
    budget: usize,
    calls: std::sync::atomic::AtomicUsize,
}
impl Default for FfnBank {
    fn default() -> Self { Self {entries:Default::default(),resident:0,budget:0,calls:Default::default()} }
}
impl FfnBank {
    pub fn len(&self)->usize { self.entries.values().map(Vec::len).sum() }
    pub fn is_empty(&self)->bool { self.entries.is_empty() }
    pub fn calls(&self)->usize {self.calls.load(std::sync::atomic::Ordering::Relaxed)}
    pub fn resident_bytes(&self)->usize {self.resident}
    pub fn get(&self,target:&str)->Option<&[Projection]> {self.entries.get(target).map(Vec::as_slice)}
    pub fn scratch_admit(&self,input:usize,output:usize,tokens:usize)->Result<(),Error>{
        let bytes=input.checked_add(output).and_then(|v|v.checked_mul(tokens)).and_then(|v|v.checked_mul(4)).and_then(|v|v.checked_add(self.resident)).and_then(|v|v.checked_add(1024)).ok_or(Error::Budget)?;
        if bytes>self.budget {return Err(Error::Budget);} Ok(())
    }
    pub fn apply(&self,target:&str,x:&[f32],y:&mut [f32])->Result<(),Error>{
        if let Some(ps)=self.get(target){for p in ps{p.add(x,y)?;self.calls.fetch_add(1,std::sync::atomic::Ordering::Relaxed);}}
        Ok(())
    }
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {format:String,base_header_sha256:String,budget_mib:usize,adapters:Vec<Entry>}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {file:String,sha256:String,target:String,source_target:String,alpha:f32,strength:f32}
/// Load only explicit main-block FFN targets. No silent format fallback.
pub fn load_ffn_bank(config:&std::path::Path,base:&mut Checkpoint)->Result<FfnBank,Error>{
    use std::io::Read;
    use sha2::{Digest,Sha256};
    if std::fs::metadata(config)?.len()>1<<20{return Err(Error::Budget);}
    let m:Manifest=serde_json::from_slice(&std::fs::read(config)?)?;
    let base_hash=base.header_sha256().iter().map(|b|format!("{b:02x}")).collect::<String>();
    if m.format!="rupokar_dense_ffn_lora_v1" || !base_hash.eq_ignore_ascii_case(&m.base_header_sha256) || m.adapters.len()>256 || m.budget_mib>2048{return Err(bad());}
    let mut bank=FfnBank{budget:m.budget_mib.checked_mul(1<<20).ok_or(Error::Budget)?,..Default::default()};
    for e in m.adapters {
        let parts:Vec<_>=e.target.split('.').collect();
        if parts.len()!=4 || parts[0]!="blocks" || parts[2]!="mlp" || parts[1].parse::<usize>().ok().filter(|&v|v<50&&v.to_string()==parts[1]).is_none(){return Err(bad());}
        let (input,output)=match parts[3]{"fc1"=>(5376,28672),"fc2"=>(14336,5376),_=>return Err(bad())};
        if !base.tensors().contains_key(&format!("{}.weight",e.target)){return Err(Error::Missing);}
        if base.tensors().contains_key(&format!("{}.comfy_quant",e.target)){
            let p=crate::packed::PackedLinear::open(base,&e.target)?;
            if (p.layout.cols,p.layout.rows)!=(input,output){return Err(bad());}
        }else if base.tensors()[&format!("{}.weight",e.target)].shape!=[output,input]{return Err(bad());}
        let f=std::path::Path::new(&e.file);
        if e.file.contains(['/', '\\', ':']) || !matches!(f.components().next(),Some(std::path::Component::Normal(_))) || f.components().count()!=1{return Err(bad());}
        let path=config.parent().ok_or_else(bad)?.join(f);
        let mut file=std::fs::File::open(&path)?;
        let mut digest=Sha256::new();let mut buf=[0u8;65536];
        loop {let n=file.read(&mut buf)?;if n==0{break;}digest.update(&buf[..n]);}
        if !format!("{:x}",digest.finalize()).eq_ignore_ascii_case(&e.sha256){return Err(bad());}
        let mut c=Checkpoint::open(&path,4<<20)?;
        let p=Projection::load(&mut c,&e.source_target,input,output,e.alpha,e.strength,bank.budget.checked_sub(bank.resident).ok_or(Error::Budget)?)?;
        bank.resident=bank.resident.checked_add(p.resident_bytes()).ok_or(Error::Budget)?;
        bank.entries.entry(e.target).or_default().push(p);
    }
    Ok(bank)
}

#[cfg(test)]
mod bank_tests {
    use super::*;
    #[test]
    fn distinct_adapters_add_and_budget_checked() {
        let mut bank=FfnBank{budget:1056,..Default::default()};
        let a=Projection::new(2,1,1,1.,1.,vec![1.,2.],vec![3.]).unwrap();
        let b=Projection::new(2,1,1,2.,-0.5,vec![2.,1.],vec![4.]).unwrap();
        bank.resident=a.resident_bytes()+b.resident_bytes();
        bank.entries.insert("blocks.0.mlp.fc1".into(),vec![a,b]);
        assert_eq!(bank.len(),2);
        assert_eq!(bank.resident_bytes(),24);
        assert!(bank.scratch_admit(2,1,1).is_err());
        bank.budget=1060;
        assert!(bank.scratch_admit(2,1,1).is_ok());
        assert!(bank.scratch_admit(usize::MAX,1,1).is_err());
        let mut y=[5.];
        bank.apply("missing",&[2.,3.],&mut y).unwrap();
        assert_eq!(y,[5.]);assert_eq!(bank.calls(),0);
        bank.apply("blocks.0.mlp.fc1",&[2.,3.],&mut y).unwrap();
        assert_eq!(y,[1.]);assert_eq!(bank.calls(),2);
    }
}

/// GPU-streamed ComfyUI / Diffusers BF16 LoRA target entry.
#[derive(Clone, Debug)]
pub struct GpuLoraTarget {
    pub a_key: String,
    pub b_key: String,
    pub rank: usize,
    pub input: usize,
    pub output: usize,
    pub scale: f32,
}

/// One safetensors LoRA checkpoint opened for direct on-GPU streaming (zero CPU round-trip).
pub struct GpuLora {
    pub ckpt: Checkpoint,
    pub targets: std::collections::HashMap<String, GpuLoraTarget>,
    pub strength: f32,
}

/// Ordered stack of GPU-streamed LoRAs applied after base linear projections.
#[derive(Default)]
pub struct GpuLoraStack {
    pub adapters: Vec<GpuLora>,
    pub calls: usize,
}

impl GpuLoraStack {
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }
    pub fn total_targets(&self) -> usize {
        self.adapters.iter().map(|a| a.targets.len()).sum()
    }
    pub fn add_file(&mut self, path: &std::path::Path, strength: f32) -> Result<usize, String> {
        if !strength.is_finite() || strength.abs() > 10.0 {
            return Err(format!("invalid LoRA strength `{strength}` for {} (must be finite in [-10, 10])", path.display()));
        }
        let mut ckpt = Checkpoint::open(path, 32 << 20).map_err(|e| {
            format!("failed to open LoRA {}: {e} (check that the file exists and is a complete safetensors file)", path.display())
        })?;
        let keys: Vec<String> = ckpt.tensors().keys().cloned().collect();
        let mut targets = std::collections::HashMap::new();
        for k in &keys {
            let (raw_prefix, b_key) = if let Some(p) = k.strip_suffix(".lora_A.weight") {
                (p, format!("{p}.lora_B.weight"))
            } else if let Some(p) = k.strip_suffix(".lora_down.weight") {
                (p, format!("{p}.lora_up.weight"))
            } else {
                continue;
            };
            if !ckpt.tensors().contains_key(&b_key) {
                return Err(format!("invalid LoRA {}: missing paired tensor `{b_key}` for `{k}`", path.display()));
            }
            let a_info = &ckpt.tensors()[k];
            let b_info = &ckpt.tensors()[&b_key];
            if a_info.dtype != "BF16" || b_info.dtype != "BF16" {
                return Err(format!(
                    "unsupported LoRA dtype in {} for `{raw_prefix}`: found A={} B={}, but native OpenCL LoRA requires BF16",
                    path.display(),
                    a_info.dtype,
                    b_info.dtype
                ));
            }
            if a_info.shape.len() != 2 || b_info.shape.len() != 2 {
                return Err(format!(
                    "invalid LoRA rank shape in {} for `{raw_prefix}`: expected 2D factors, got A={:?} B={:?}",
                    path.display(),
                    a_info.shape,
                    b_info.shape
                ));
            }
            let rank = a_info.shape[0];
            let input = a_info.shape[1];
            let output = b_info.shape[0];
            if rank == 0 || b_info.shape[1] != rank || input == 0 || output == 0 {
                return Err(format!(
                    "invalid LoRA dimensions in {} for `{raw_prefix}`: A={:?} B={:?}",
                    path.display(),
                    a_info.shape,
                    b_info.shape
                ));
            }
            let alpha_key = format!("{raw_prefix}.alpha");
            let scale = if ckpt.tensors().contains_key(&alpha_key) {
                let vals = ckpt.read_f32(&alpha_key, 4096).map_err(|e| {
                    format!("failed to read LoRA alpha `{alpha_key}` in {}: {e}", path.display())
                })?;
                if vals.len() != 1 || !vals[0].is_finite() {
                    return Err(format!("invalid LoRA alpha `{alpha_key}` in {}", path.display()));
                }
                (vals[0] / rank as f32) * strength
            } else {
                strength
            };
            let norm_prefix = raw_prefix.strip_prefix("diffusion_model.").unwrap_or(raw_prefix).to_string();
            targets.insert(norm_prefix, GpuLoraTarget { a_key: k.clone(), b_key, rank, input, output, scale });
        }
        if targets.is_empty() {
            return Err(format!(
                "no compatible LoRA weight pairs (.lora_A/.lora_B or .lora_down/.lora_up) found in {}",
                path.display()
            ));
        }
        let count = targets.len();
        if strength == 0.0 {
            return Ok(0);
        }
        self.adapters.push(GpuLora { ckpt, targets, strength });
        Ok(count)
    }

    /// Verify every loaded adapter matches at least one linear projection in the base DiT checkpoint.
    pub fn validate_against_base(&self, base: &Checkpoint) -> Result<(), String> {
        let base_keys = base.tensors();
        for (idx, adapter) in self.adapters.iter().enumerate() {
            let matched = adapter.targets.keys().any(|prefix| {
                base_keys.contains_key(&format!("{prefix}.weight"))
                    || base_keys.contains_key(&format!("{prefix}.qweight"))
                    || base_keys.contains_key(&format!("diffusion_model.{prefix}.weight"))
                    || base_keys.contains_key(&format!("diffusion_model.{prefix}.qweight"))
            });
            if !matched {
                let sample = adapter.targets.keys().next().map(String::as_str).unwrap_or("<none>");
                return Err(format!(
                    "LoRA #{idx} does not match any target linear layer in the base DiT checkpoint (sample target `{sample}`)"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod gpu_stack_tests {
    use super::*;
    use std::io::Write;

    fn write_st(path: &std::path::Path, entries: &[(&str, &str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, dtype, shape, bytes) in entries {
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes.len()],
                }),
            );
            offset += bytes.len();
            payload.extend_from_slice(bytes);
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&payload).unwrap();
    }

    #[test]
    fn gpu_lora_rejects_bad_dtype_truncated_unmatched_and_handles_zero_strength() {
        let dir = std::env::temp_dir().join(format!("rupokar_lora_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unsupported F16 dtype produces clear message.
        let f16_path = dir.join("bad_f16.safetensors");
        write_st(
            &f16_path,
            &[
                ("blocks.0.mlp.fc1.lora_A.weight", "F16", &[2, 4], &[0u8; 16]),
                ("blocks.0.mlp.fc1.lora_B.weight", "F16", &[4, 2], &[0u8; 16]),
            ],
        );
        let mut stack = GpuLoraStack::default();
        let err = stack.add_file(&f16_path, 1.0).unwrap_err();
        assert!(err.contains("requires BF16"), "{err}");

        // 2. Truncated safetensors produces actionable open error.
        let trunc_path = dir.join("trunc.safetensors");
        std::fs::write(&trunc_path, [100u8, 0, 0, 0, 0, 0, 0, 0, b'{']).unwrap();
        let err = stack.add_file(&trunc_path, 1.0).unwrap_err();
        assert!(err.contains("failed to open LoRA"), "{err}");

        // 3. Valid BF16 at strength 0.0 validates and skips adding adapter (exact no-op).
        let bf16_path = dir.join("good_bf16.safetensors");
        write_st(
            &bf16_path,
            &[
                ("diffusion_model.blocks.0.mlp.fc1.lora_A.weight", "BF16", &[2, 4], &[0u8; 16]),
                ("diffusion_model.blocks.0.mlp.fc1.lora_B.weight", "BF16", &[4, 2], &[0u8; 16]),
            ],
        );
        assert_eq!(stack.add_file(&bf16_path, 0.0).unwrap(), 0);
        assert!(stack.is_empty());

        // 4. Out-of-range / NaN strength rejected.
        assert!(stack.add_file(&bf16_path, f32::NAN).is_err());
        assert!(stack.add_file(&bf16_path, 25.0).is_err());

        // 5. Unmatched target against base DiT checkpoint rejected clearly.
        assert_eq!(stack.add_file(&bf16_path, 0.7).unwrap(), 1);
        let base_path = dir.join("base.safetensors");
        write_st(&base_path, &[("blocks.99.other.weight", "BF16", &[4, 4], &[0u8; 32])]);
        let base = Checkpoint::open(&base_path, 1 << 20).unwrap();
        let err = stack.validate_against_base(&base).unwrap_err();
        assert!(err.contains("does not match any target"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
