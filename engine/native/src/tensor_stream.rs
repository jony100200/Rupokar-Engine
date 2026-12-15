//! Desktop-authored tensor range plans for bounded remote/shared-file reads.
//! Transport-independent: Checkpoint can open a local path or an authenticated SMB mount.
//! A trusted plan binds the exact file header, length, range and per-chunk payload digest.
//! A failed or interrupted consumer must discard its incomplete result; no silent fallback.
use crate::checkpoint::{Checkpoint,Error};
use serde::{Serialize,Deserialize};
use sha2::{Digest,Sha256};

const MAX_CHUNK:usize=8<<20;
const MAX_CHUNKS:usize=32768;
#[derive(Clone,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorStreamPlan{
 pub header_sha256:[u8;32],
 pub file_bytes:u64,
 pub tensor:String,
 pub offset:u64,
 pub bytes:u64,
 pub chunk_bytes:usize,
 pub hashes:Vec<[u8;32]>,
}
fn digest(b:&[u8])->[u8;32]{Sha256::digest(b).into()}
fn count(bytes:u64,chunk:usize,budget:usize)->Result<usize,Error>{
 if bytes==0||chunk==0||chunk>MAX_CHUNK||chunk>budget{return Err(Error::Budget);}
 let n=usize::try_from(bytes.div_ceil(chunk as u64)).map_err(|_|Error::Budget)?;
 if n>MAX_CHUNKS||chunk.checked_add(n.checked_mul(32).ok_or(Error::Budget)?).ok_or(Error::Budget)?>budget{return Err(Error::Budget);}
 Ok(n)
}
fn bounds(c:&Checkpoint,tensor:&str,offset:u64,bytes:u64)->Result<(),Error>{
 if offset.checked_add(bytes).ok_or(Error::Budget)?>c.tensors().get(tensor).ok_or(Error::Missing)?.bytes(){return Err(Error::Invalid("stream range"));}
 Ok(())
}
impl TensorStreamPlan{
 /// Author on the authoritative immutable checkpoint; no full tensor allocation.
 pub fn build(c:&mut Checkpoint,tensor:&str,offset:u64,bytes:u64,chunk:usize,budget:usize)->Result<Self,Error>{
  bounds(c,tensor,offset,bytes)?;
  let n=count(bytes,chunk,budget)?;
  let mut scratch=vec![0u8;chunk];
  let mut hashes=Vec::with_capacity(n);
  let mut pos=0;
  while pos<bytes{
   let k=(bytes-pos).min(chunk as u64) as usize;
   c.read_range(tensor,offset+pos,&mut scratch[..k])?;
   hashes.push(digest(&scratch[..k]));pos+=k as u64;
  }
  Ok(Self{header_sha256:c.header_sha256(),file_bytes:c.file_len(),tensor:tensor.into(),offset,bytes,chunk_bytes:chunk,hashes})
 }
 /// Read a verified range, starting at a chunk boundary. Only verified bytes
 /// reach the callback. The caller owns durable checkpointing and job identity.
 /// Budget covers plan digests and transfer scratch, not checkpoint index or sink.
 pub fn read_from(&self,c:&mut Checkpoint,first:usize,budget:usize,mut sink:impl FnMut(u64,&[u8])->Result<(),Error>)->Result<u64,Error>{
  if c.header_sha256()!=self.header_sha256||c.file_len()!=self.file_bytes{return Err(Error::Invalid("stream checkpoint identity"));}
  bounds(c,&self.tensor,self.offset,self.bytes)?;
  let n=count(self.bytes,self.chunk_bytes,budget)?;
  if n!=self.hashes.len()||first>n{return Err(Error::Invalid("stream chunk index"));}
  let mut scratch=vec![0u8;self.chunk_bytes];
  let mut pos=(first as u64*self.chunk_bytes as u64).min(self.bytes);
  let start=pos;
  for i in first..n{
   let k=(self.bytes-pos).min(self.chunk_bytes as u64) as usize;
   c.read_range(&self.tensor,self.offset+pos,&mut scratch[..k])?;
   if digest(&scratch[..k])!=self.hashes[i]{return Err(Error::Invalid("stream payload digest"));}
   sink(self.offset+pos,&scratch[..k])?;pos+=k as u64;
  }
  Ok(pos-start)
 }
}
#[cfg(test)]
mod tests{
 use super::*;
 #[test]fn resume_corruption_and_budget(){
  let f=std::env::temp_dir().join(format!("rupokar_stream_{}.safetensors",std::process::id()));
  let h=br#"{"w":{"dtype":"U8","shape":[23],"data_offsets":[0,23]}}"#;
  let mut raw=(h.len() as u64).to_le_bytes().to_vec();raw.extend(h);raw.extend(0u8..23);
  std::fs::write(&f,&raw).unwrap();
  let mut c=Checkpoint::open(&f,4096).unwrap();
  let p=TensorStreamPlan::build(&mut c,"w",3,19,8,104).unwrap();
  assert_eq!(p.hashes.len(),3);
  assert!(TensorStreamPlan::build(&mut c,"w",3,19,8,103).is_err());
  assert!(TensorStreamPlan::build(&mut c,"w",u64::MAX,2,8,104).is_err());
  let mut got:Vec<u8>=vec![];
  assert_eq!(p.read_from(&mut c,1,104,|off,b|{assert_eq!(off,11+got.len() as u64);got.extend(b);Ok(())}).unwrap(),11);
  assert_eq!(got,(11u8..22).collect::<Vec<_>>());
  assert_eq!(p.read_from(&mut c,3,104,|_,_|panic!()).unwrap(),0);
  assert!(p.read_from(&mut c,4,104,|_,_|panic!()).is_err());
  assert!(p.read_from(&mut c,0,104,|_,_|Err(Error::Invalid("sink disconnected"))).is_err());
  drop(c);raw[8+h.len()+12]^=1;std::fs::write(&f,&raw).unwrap();
  let mut c=Checkpoint::open(&f,4096).unwrap();let mut accepted=0;
  assert!(p.read_from(&mut c,0,104,|_,b|{accepted+=b.len();Ok(())}).is_err());assert_eq!(accepted,8);
  drop(c);let _=std::fs::remove_file(f);
 }
}
