//! Bounded CPU reference for Agnes E8T1 + shared expert H3 FFN.
//! The packed base is read once per projection, not copied per expert.
//! Separate FC2 scatters preserve original per-expert A8 quantization.
use crate::{checkpoint::{Checkpoint,Error},lora::Projection,packed::PackedLinear};
use serde::de::{self,MapAccess,Visitor,DeserializeSeed,IgnoredAny};
use serde::Deserialize;
use std::{fmt,io::BufReader,path::Path};

const H:usize=5376;
const D:usize=14336;
const SHARED:usize=3072;
const PRIVATE:usize=6144;
const R:usize=64;
const MAX_TOKENS:usize=64;
const TILE_BUDGET:usize=32<<20;
const FACTOR_BUDGET:usize=16<<20;
const MAP_BUDGET:usize=32<<20;
fn invalid()->Error{Error::Invalid("Agnes routed FFN contract")}
#[derive(Deserialize)]
struct MapEntry{shared_indices:Vec<usize>,private_indices:Vec<Vec<usize>>}
struct LayerSeed{layer:String}
impl<'de> DeserializeSeed<'de> for LayerSeed {
 type Value=MapEntry;
 fn deserialize<T:de::Deserializer<'de>>(self,d:T)->Result<MapEntry,T::Error>{
  struct V(String);
  impl<'de> Visitor<'de> for V{
   type Value=MapEntry;
   fn expecting(&self,f:&mut fmt::Formatter)->fmt::Result{write!(f,"Agnes layer map")}
   fn visit_map<M:MapAccess<'de>>(self,mut m:M)->Result<MapEntry,M::Error>{
    let mut found=None;
    while let Some(k)=m.next_key::<String>()?{
     if k==self.0{if found.is_some(){return Err(de::Error::custom("duplicate layer"));}found=Some(m.next_value()?);}
     else{m.next_value::<IgnoredAny>()?;}
    }
    found.ok_or_else(||de::Error::custom("missing layer"))
   }
  }
  d.deserialize_map(V(self.layer))
 }
}
fn validate_indices(v:&[usize],len:usize,width:usize)->Result<(),Error>{
 if v.len()!=len{return Err(invalid());}
 let mut seen=vec![false;width];
 for &i in v{if i>=width||seen[i]{return Err(invalid());}seen[i]=true;}
 Ok(())
}
fn route(router:&[f32],x:&[f32],experts:usize)->Result<usize,Error>{
 if experts==0||x.is_empty()||router.len()!=x.len().checked_mul(experts).ok_or(Error::Budget)?||x.iter().chain(router).any(|v|!v.is_finite()){return Err(invalid());}
 let norm=x.iter().map(|&v|v as f64*v as f64).sum::<f64>().sqrt().max(1e-12);
 let mut best=0;let mut score=f64::NEG_INFINITY;
 for(i,w)in router.chunks_exact(x.len()).enumerate(){
  let s=w.iter().zip(x).map(|(&a,&b)|a as f64*(b as f64/norm)).sum::<f64>();
  if s>score{score=s;best=i;}
 }
 Ok(best)
}
fn selected_hidden(base:&[f32],delta:&[f32],ix:&[usize],width:usize,out:&mut[f32])->Result<(),Error>{
 if base.len()!=2*width||delta.len()!=2*ix.len()||out.len()!=ix.len(){return Err(invalid());}
 for (j,&i) in ix.iter().enumerate(){if i>=width{return Err(invalid());}
  let g=base[i]+delta[j];let u=base[width+i]+delta[ix.len()+j];out[j]=g/(1.+(-g).exp())*u;
 }
 if out.iter().any(|v|!v.is_finite()){return Err(invalid());}Ok(())
}
/// A verified explicit layer map. Caller must bind immutable base/map/adapter identities
/// to its job manifest; loading this structure alone does not authenticate files.
pub struct ExpertPlan{layer:usize,m:MapEntry,router:Vec<f32>,adapter_id:u64}
pub struct Output{pub values:Vec<f32>,pub routes:[usize;8]}
impl ExpertPlan{
 pub fn load(layer:usize,map:&Path,adapters:&mut Checkpoint)->Result<Self,Error>{
  if !(15..35).contains(&layer){return Err(invalid());}
  let f=std::fs::File::open(map)?;
  if f.metadata()?.len()>MAP_BUDGET as u64{return Err(Error::Budget);}
  Self::load_reader(layer,BufReader::new(f),adapters)
 }
 fn load_reader(layer:usize,reader:impl std::io::Read,adapters:&mut Checkpoint)->Result<Self,Error>{
  if !(15..35).contains(&layer){return Err(invalid());}
  let mut d=serde_json::Deserializer::from_reader(reader);
  let m=LayerSeed{layer:layer.to_string()}.deserialize(&mut d)?;d.end()?;
  validate_indices(&m.shared_indices,SHARED,D)?;
  if m.private_indices.len()!=8{return Err(invalid());}
  for ix in &m.private_indices{validate_indices(ix,PRIVATE,D)?;}
  let key=format!("blocks.{layer}.mlp.router.weight");
  let t=adapters.tensors().get(&key).ok_or(Error::Missing)?;
  if t.shape!=[8,H]||!matches!(t.dtype.as_str(),"F32"|"BF16"|"F16"){return Err(invalid());}
  let router=adapters.read_f32(&key,1<<20)?;
  if router.iter().any(|v|!v.is_finite()){return Err(invalid());}
  // Preflight all factor shapes, including experts not visited in a particular batch.
  for e in 0..9{
   let name=if e==0{"shared".to_owned()}else{format!("experts.{}",e-1)};
   let w=if e==0{SHARED}else{PRIVATE};
   for (proj,i,o) in [("fc1",H,2*w),("fc2",w,H)]{
    for (suffix,shape) in [("A",[R,i]),("B",[o,R])]{
     let k=format!("blocks.{layer}.mlp.{name}.{proj}.lora_{suffix}.default.weight");
     let t=adapters.tensors().get(&k).ok_or(Error::Missing)?;
     if t.shape!=shape||!matches!(t.dtype.as_str(),"F32"|"BF16"|"F16"){return Err(invalid());}
    }
   }
  }
  Ok(Self{layer,m,router,adapter_id:adapters.instance_id()})
 }
 /// Conservative scratch reservation (excludes caller input, open checkpoint headers
 /// and any separately configured checkpoint cache). One expert's factors at a time.
 pub fn required_bytes(tokens:usize)->Result<usize,Error>{
  if tokens==0||tokens>MAX_TOKENS{return Err(Error::Budget);}
  tokens.checked_mul(4*D+6*H+8*PRIVATE).and_then(|v|v.checked_mul(4))
   .and_then(|v|v.checked_add(TILE_BUDGET+FACTOR_BUDGET+2*1024*1024)).ok_or(Error::Budget)
 }
 /// Shared union, retaining gate/up row coordinates and per-expert multiplicity.
 pub fn pool_rows(&self)->Vec<usize>{
  let mut used=vec![false;D];
  for ix in std::iter::once(&self.m.shared_indices).chain(self.m.private_indices.iter()){
   for &i in ix{used[i]=true;}
  }
  (0..2*D).filter(|&i|used[i%D]).collect()
 }
 pub fn export_pool(&self,base:&mut Checkpoint,out:&mut impl std::io::Write)->Result<usize,Error>{
  let rows=self.pool_rows();let p=PackedLinear::open(base,&format!("blocks.{}.mlp.fc1",self.layer))?;
  if(p.layout.rows,p.layout.cols)!=(2*D,H){return Err(invalid());}
  p.export_row_pool(base,&rows,out)?;Ok(rows.len())
 }
 pub fn forward(&self,base:&mut Checkpoint,adapters:&mut Checkpoint,x:&[f32],budget:usize)->Result<Output,Error>{
  self.forward_with_backend(base,adapters,x,budget,None)
 }
 pub fn forward_with_backend(&self,base:&mut Checkpoint,adapters:&mut Checkpoint,x:&[f32],budget:usize,
  backend:Option<&mut dyn crate::packed_gpu::PackedBackend>)->Result<Output,Error>{
  self.forward_with_pool(base,adapters,x,budget,backend,None)
 }
 fn forward_with_pool(&self,base:&mut Checkpoint,adapters:&mut Checkpoint,x:&[f32],budget:usize,
  mut backend:Option<&mut dyn crate::packed_gpu::PackedBackend>,pool:Option<&mut RowPool>)->Result<Output,Error>{
  if adapters.instance_id()!=self.adapter_id||x.len()%H!=0||x.iter().any(|v|!v.is_finite()){return Err(invalid());}
  let n=x.len()/H;if Self::required_bytes(n)?>budget{return Err(Error::Budget);}
  let p=format!("blocks.{}.mlp",self.layer);
  let f1=PackedLinear::open(base,&format!("{p}.fc1"))?;
  let f2=PackedLinear::open(base,&format!("{p}.fc2"))?;
  if(f1.layout.rows,f1.layout.cols,f2.layout.rows,f2.layout.cols)!=(2*D,H,H,D){return Err(invalid());}
  let mut chosen=Vec::with_capacity(n);let mut routes=[0;8];
  for row in x.chunks_exact(H){let e=route(&self.router,row,8)?;chosen.push(e);routes[e]+=1;}
  let mut pre=vec![0.;n*2*D];
  if let Some(pool)=pool{
   let mut used=vec![false;D];
   for &i in &self.m.shared_indices{used[i]=true;}
   for(e,&count)in routes.iter().enumerate(){if count!=0{for &i in &self.m.private_indices[e]{used[i]=true;}}}
   let rows=pool.ids.len();
   let f=PackedLinear::open(&mut pool.file,&format!("{p}.fc1"))?;
   // Reuse the existing preactivation allocation; expand in reverse order,
   // preserving original coordinates without a second dense activation buffer.
   let selected:Vec<_>=pool.ids.iter().enumerate().filter_map(|(j,&i)|used[i%D].then_some(j)).collect();
   let compact=&mut pre[..n*rows];
   if let Some(b)=backend.as_deref_mut(){f.batch_selected_with_backend(&mut pool.file,x,&selected,compact,TILE_BUDGET,b)?;}
   else{f.batch_into(&mut pool.file,x,compact,TILE_BUDGET)?;}
   for t in (0..n).rev(){
    for (j,&i) in pool.ids.iter().enumerate().rev(){pre[t*2*D+i]=pre[t*rows+j];}
   }
  }else if let Some(b)=backend.as_deref_mut(){
   let mut used=vec![false;D];
   for &i in &self.m.shared_indices{used[i]=true;}
   for (e,&count) in routes.iter().enumerate(){if count!=0{for &i in &self.m.private_indices[e]{used[i]=true;}}}
   let mut selected=Vec::with_capacity(2*D);
   for offset in [0,D]{for(i,&v)in used.iter().enumerate(){if v{selected.push(offset+i);}}}
   f1.batch_selected_with_backend(base,x,&selected,&mut pre,TILE_BUDGET,b)?;
  }else{f1.batch_into(base,x,&mut pre,TILE_BUDGET)?;}
  let mut scatter=vec![0.;n*2*D];let mut corr=vec![0.;n*H];
  for e in 0..9{
   let ix=if e==0{&self.m.shared_indices}else{&self.m.private_indices[e-1]};
   let w=ix.len();let rows:Vec<_>=(0..n).filter(|&i|e==0||chosen[i]==e-1).collect();
   if rows.is_empty(){continue;}
   let ep=if e==0{format!("{p}.shared")}else{format!("{p}.experts.{}",e-1)};
   let mut input=Vec::with_capacity(rows.len()*H);
   for &i in &rows{input.extend_from_slice(&x[i*H..(i+1)*H]);}
   let mut delta=vec![0.;rows.len()*2*w];
   let a=Projection::load(adapters,&format!("{ep}.fc1"),H,2*w,R as f32,1.,FACTOR_BUDGET)?;
   a.add(&input,&mut delta)?;drop(a);drop(input);
   let mut z=vec![0.;rows.len()*w];
   for(j,&i)in rows.iter().enumerate(){
    let h=&mut z[j*w..(j+1)*w];
    selected_hidden(&pre[i*2*D..(i+1)*2*D],&delta[j*2*w..(j+1)*2*w],ix,D,h)?;
    let slot=i*2+usize::from(e!=0);
    for(&k,&v)in ix.iter().zip(h.iter()){scatter[slot*D+k]=v;}
   }
   drop(delta);
   let b=Projection::load(adapters,&format!("{ep}.fc2"),w,H,R as f32,1.,FACTOR_BUDGET)?;
   let mut add=vec![0.;rows.len()*H];b.add(&z,&mut add)?;
   for(j,&i)in rows.iter().enumerate(){for k in 0..H{corr[i*H+k]+=add[j*H+k];}}
  }
  drop(pre);
  let mut out=vec![0.;n*2*H];
  if let Some(b)=backend{f2.batch_with_backend(base,&scatter,&mut out,TILE_BUDGET,b)?;}
  else{f2.batch_into(base,&scatter,&mut out,TILE_BUDGET)?;}
  for i in 0..n{for j in 0..H{corr[i*H+j]=out[i*2*H+j]+out[(i*2+1)*H+j]+corr[i*H+j];}}
  if corr.iter().any(|v|!v.is_finite()){return Err(invalid());}
  Ok(Output{values:corr,routes})
 }
}
/// Explicit experimental hybrid bank. Routed layers must not receive dense-trained
/// residuals or dense-shape LoRA factors; the expert's own rank-64 LoRA is internal.
struct RowPool{file:Checkpoint,ids:Vec<usize>}
/// S91 residuals calibrated against S55 routed packed outputs, never dense RC1.
/// Deliberately pinned to the measured student identities; layer 15 was fitted to
/// a different pooled/requantized student and must not be loaded here.
const S55_BASE:&str="BD0019DF7857150FF962697B5B1B332A62EFA6E5C17ADD40AE2FD246160CBE49";
const S55_MAP:&str="C31FBB8F2F52F29242908A42A12E1321DD88658872EA91A0FCBFD6CBA3899B22";
const S55_ADAPTER:&str="BE9D41E2349416A9D62E4B0378A89BCCC3A464D5EB999C9DDE1A88AF6C935CBE";
const S99_POOL24:&str="E32C6DD74F25DCD30D421CA4BE01C75BD77E1C07B68C4941853401573B4149B9";
fn residual_identity(layer:usize)->Result<(usize,&'static str),Error>{
 match layer{
  24=>Ok((20,"802d4f5ac7029a6a43449641ea1fe4e848b7ea9b3f2c8e39c8952ca549f13c26")),
  34=>Ok((28,"7105c2e65c319a7fb979b43949f5e6598d3d5c4b19152794c59428ae97e4d5d9")),
  _=>Err(Error::Unsupported)
 }
}
pub struct RoutedResidual{projection:Projection}
impl RoutedResidual{
 pub fn load(layer:usize,path:&Path,sha:&str)->Result<Self,Error>{
  let(rank,expected)=residual_identity(layer)?;
  if !expected.eq_ignore_ascii_case(sha){return Err(invalid());}
  let mut c=Checkpoint::open(path,1<<20)?;
  c.verify_sha256(expected,2<<20)?;
  let p=format!("blocks.{layer}.mlp.output_residual");
  let ka=format!("{p}.lora_A.weight");let kb=format!("{p}.lora_B.weight");
  if c.tensors().len()!=2{return Err(invalid());}
  for(k,shape)in [(&ka,[rank,H]),(&kb,[H,rank])]{
   let t=c.tensors().get(k).ok_or(Error::Missing)?;
   if t.dtype!="BF16"||t.shape!=shape{return Err(invalid());}
  }
  let a=c.read_f32(&ka,2<<20)?;let b=c.read_f32(&kb,2<<20)?;
  Ok(Self{projection:Projection::new(H,H,rank,rank as f32,1.,a,b)?})
 }
 pub fn resident_bytes(&self)->usize{self.projection.resident_bytes()}
 /// Apply y+B(Ay), one token at a time, preserving the original input row.
 pub fn apply(&self,y:&mut[f32])->Result<(),Error>{
  if y.is_empty()||y.len()%H!=0||y.iter().any(|v|!v.is_finite()){return Err(invalid());}
  let mut x=vec![0.;H];
  for row in y.chunks_exact_mut(H){x.copy_from_slice(row);self.projection.add(&x,row)?;}
  Ok(())
 }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResidualSpec{layer:usize,file:String,sha256:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PoolSpec{layer:usize,file:String,sha256:String}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct BankManifest{
 format:String,base_header_sha256:String,base_bytes:u64,
 map_file:String,map_sha256:String,adapter_file:String,adapter_sha256:String,
 layers:Vec<usize>,scratch_mib:usize,
 #[serde(default)] gpu_projections:bool,
 #[serde(default)] pools:Vec<PoolSpec>,
 #[serde(default)] residuals:Vec<ResidualSpec>,
}
pub struct Bank{
 base_id:u64, adapters:Checkpoint,plans:std::collections::BTreeMap<usize,ExpertPlan>,
 budget:usize,calls:usize,gpu_projections:bool,
 pools:std::collections::BTreeMap<usize,RowPool>,
 residuals:std::collections::BTreeMap<usize,RoutedResidual>,residual_calls:usize,
}
fn single(s:&str)->bool{
 let mut c=Path::new(s).components();
 matches!(c.next(),Some(std::path::Component::Normal(_)))&&c.next().is_none()&&!s.contains(['/', '\\', ':'])
}
impl Bank{
 pub fn load(config:&Path,base:&mut Checkpoint)->Result<Self,Error>{
  use std::io::Read;
  use sha2::{Digest,Sha256};
  let mut raw=Vec::new();std::fs::File::open(config)?.take(65537).read_to_end(&mut raw)?;
  if raw.len()>65536{return Err(Error::Budget);}
  let m:BankManifest=serde_json::from_slice(&raw)?;
  let hash=base.header_sha256().iter().map(|b|format!("{b:02x}")).collect::<String>();
  if m.format!="rupokar_agnes_hybrid_v1"||m.base_bytes!=base.file_len()||!hash.eq_ignore_ascii_case(&m.base_header_sha256)
   ||!single(&m.map_file)||!single(&m.adapter_file)||m.layers.is_empty()||m.layers.len()>20||!(64..=256).contains(&m.scratch_mib){return Err(invalid());}
  let parent=config.parent().ok_or_else(invalid)?;
  let mut map=Vec::new();std::fs::File::open(parent.join(&m.map_file))?.take((MAP_BUDGET+1)as u64).read_to_end(&mut map)?;
  if map.len()>MAP_BUDGET||!format!("{:x}",Sha256::digest(&map)).eq_ignore_ascii_case(&m.map_sha256){return Err(invalid());}
  let mut adapters=Checkpoint::open(parent.join(&m.adapter_file),4<<20)?;
  adapters.verify_sha256(&m.adapter_sha256,1<<30)?;
  let mut plans=std::collections::BTreeMap::new();
  for layer in m.layers{
   if plans.contains_key(&layer){return Err(invalid());}
   let plan=ExpertPlan::load_reader(layer,map.as_slice(),&mut adapters)?;
   let p=format!("blocks.{layer}.mlp");
   let a=PackedLinear::open(base,&format!("{p}.fc1"))?;
   let b=PackedLinear::open(base,&format!("{p}.fc2"))?;
   if(a.layout.rows,a.layout.cols,b.layout.rows,b.layout.cols)!=(2*D,H,H,D){return Err(invalid());}
   plans.insert(layer,plan);
  }
  if !m.residuals.is_empty(){
   if !m.base_header_sha256.eq_ignore_ascii_case(S55_BASE)||m.base_bytes!=14497573789
    ||!m.map_sha256.eq_ignore_ascii_case(S55_MAP)||!m.adapter_sha256.eq_ignore_ascii_case(S55_ADAPTER){return Err(invalid());}
   for spec in &m.pools{
    if m.residuals.iter().any(|r|r.layer==spec.layer)&&(spec.layer!=24||!spec.sha256.eq_ignore_ascii_case(S99_POOL24)){return Err(invalid());}
   }
  }
  let mut pools=std::collections::BTreeMap::new();
  if m.pools.len()>plans.len(){return Err(invalid());}
  for spec in m.pools{
   let plan=plans.get(&spec.layer).ok_or_else(invalid)?;
   if pools.contains_key(&spec.layer)||!single(&spec.file){return Err(invalid());}
   let mut file=Checkpoint::open(parent.join(&spec.file),1<<20)?;
   file.verify_sha256(&spec.sha256,256<<20)?;
   let ids=plan.pool_rows();let info=file.tensors().get("more.row_ids").ok_or(Error::Missing)?;
   if info.dtype!="U32"||info.shape!=[ids.len()]{return Err(invalid());}
   let mut raw=vec![0;ids.len()*4];file.read_range("more.row_ids",0,&mut raw)?;
   if raw.chunks_exact(4).zip(&ids).any(|(b,&i)|u32::from_le_bytes(b.try_into().unwrap())as usize!=i){return Err(invalid());}
   let p=format!("blocks.{}.mlp.fc1",spec.layer);
   let f=PackedLinear::open(&mut file,&p)?;
   let original=PackedLinear::open(base,&p)?;
   if (f.layout.rows,f.layout.cols,f.layout.bits,f.layout.group)!=(ids.len(),H,original.layout.bits,original.layout.group){return Err(invalid());}
   pools.insert(spec.layer,RowPool{file,ids});
  }
  let mut residuals=std::collections::BTreeMap::new();
  if m.residuals.len()>plans.len(){return Err(invalid());}
  for spec in m.residuals{
   if !plans.contains_key(&spec.layer)||residuals.contains_key(&spec.layer)||!single(&spec.file){return Err(invalid());}
   residuals.insert(spec.layer,RoutedResidual::load(spec.layer,&parent.join(&spec.file),&spec.sha256)?);
  }
  let budget=m.scratch_mib*(1<<20);
  // Reserve map/router residency and a bounded input/output transfer pair separately.
  let resident=plans.len().checked_mul((SHARED+8*PRIVATE)*std::mem::size_of::<usize>()+8*H*4).ok_or(Error::Budget)?;
  let resident=resident.checked_add(pools.values().map(|p|p.ids.capacity()*std::mem::size_of::<usize>()).sum::<usize>()).ok_or(Error::Budget)?;
  let resident=resident.checked_add(residuals.values().map(|r|r.resident_bytes()).sum::<usize>()).and_then(|n|n.checked_add(if residuals.is_empty(){0}else{H*4})).ok_or(Error::Budget)?;
  let budget=budget.checked_sub(resident).ok_or(Error::Budget)?;
  if budget<ExpertPlan::required_bytes(1)?+2*H*4{return Err(Error::Budget);}
  Ok(Self{base_id:base.instance_id(),adapters,plans,budget,calls:0,gpu_projections:m.gpu_projections,pools,residuals,residual_calls:0})
 }
 pub fn len(&self)->usize{self.plans.len()}
 pub fn calls(&self)->usize{self.calls}
 pub fn gpu_projections(&self)->bool{self.gpu_projections}
 pub fn pool_count(&self)->usize{self.pools.len()}
 pub fn residual_count(&self)->usize{self.residuals.len()}
 pub fn residual_calls(&self)->usize{self.residual_calls}
 pub fn contains(&self,layer:usize)->bool{self.plans.contains_key(&layer)}
 pub fn layer_for(&self,prefix:&str)->Option<usize>{
  prefix.strip_prefix("blocks.").and_then(|x|x.parse::<usize>().ok()).filter(|i|self.contains(*i)&&prefix==format!("blocks.{i}"))
 }
 pub fn compatible(&self,base:&Checkpoint,h5:&std::collections::BTreeMap<String,crate::h5_loader::Adapter>,lora:&crate::lora::FfnBank)->Result<(),Error>{
  if self.base_id!=base.instance_id(){return Err(invalid());}
  for layer in self.plans.keys(){
   let p=format!("blocks.{layer}");
   if h5.contains_key(&p)||lora.get(&format!("{p}.mlp.fc1")).is_some()||lora.get(&format!("{p}.mlp.fc2")).is_some(){return Err(Error::Unsupported);}
  } Ok(())
 }
 pub fn chunk_tokens(&self)->usize{
  (1..=MAX_TOKENS).rev().find(|&n|ExpertPlan::required_bytes(n).is_ok_and(|b|b+2*n*H*4<=self.budget)).unwrap_or(0)
 }
 /// One bounded chunk. Caller writes results only into the corresponding token range.
 pub fn execute(&mut self,base:&mut Checkpoint,layer:usize,x:&[f32])->Result<Output,Error>{
  self.execute_with_backend(base,layer,x,None)
 }
 pub fn execute_with_backend(&mut self,base:&mut Checkpoint,layer:usize,x:&[f32],
  backend:Option<&mut dyn crate::packed_gpu::PackedBackend>)->Result<Output,Error>{
  if self.gpu_projections!=backend.is_some(){return Err(Error::Unsupported);}
  if base.instance_id()!=self.base_id||x.len()%H!=0||x.len()/H>self.chunk_tokens(){return Err(invalid());}
  let p=self.plans.get(&layer).ok_or(Error::Missing)?;
  let reserved=2*x.len()*4;
  let mut out=p.forward_with_pool(base,&mut self.adapters,x,self.budget.checked_sub(reserved).ok_or(Error::Budget)?,backend,self.pools.get_mut(&layer))?;
  if let Some(r)=self.residuals.get(&layer){
   r.apply(&mut out.values)?;
   self.residual_calls=self.residual_calls.checked_add(1).ok_or(Error::Budget)?;
  }
  self.calls=self.calls.checked_add(1).ok_or(Error::Budget)?;
  Ok(out)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn routing_ties_and_zero(){assert_eq!(route(&[1.,0.,1.,0.],&[2.,0.],2).unwrap(),0);assert_eq!(route(&[1.,0.,2.,0.],&[2.,0.],2).unwrap(),1);assert_eq!(route(&[1.,0.,2.,0.],&[0.,0.],2).unwrap(),0);assert!(route(&[1.],&[1.,0.],2).is_err());}
 #[test]fn index_guards_and_overlap(){assert!(validate_indices(&[0,2],2,3).is_ok());assert!(validate_indices(&[0,0],2,3).is_err());assert!(validate_indices(&[0,3],2,3).is_err());let mut y=[0.;2];selected_hidden(&[0.,2.,3.,4.,5.,6.],&[1.,-1.,2.,3.],&[2,0],3,&mut y).unwrap();assert!((y[0]-4./(1.+(-4f32).exp())*8.).abs()<1e-6);assert!((y[1]-(-1.)/(1.+1f32.exp())*7.).abs()<1e-6);}
 #[test]fn budget_guards(){assert!(ExpertPlan::required_bytes(0).is_err());assert!(ExpertPlan::required_bytes(65).is_err());assert!(ExpertPlan::required_bytes(64).unwrap()<128<<20);}
 #[test]fn map_select_and_duplicate(){let mut d=serde_json::Deserializer::from_str(r#"{"0":{"irrelevant":true},"15":{"shared_indices":[1],"private_indices":[[2]]}}"#);let m=LayerSeed{layer:"15".into()}.deserialize(&mut d).unwrap();assert_eq!(m.shared_indices,[1]);let mut d=serde_json::Deserializer::from_str(r#"{"15":{"shared_indices":[],"private_indices":[]},"15":{"shared_indices":[],"private_indices":[]}}"#);assert!(LayerSeed{layer:"15".into()}.deserialize(&mut d).is_err());}
}
