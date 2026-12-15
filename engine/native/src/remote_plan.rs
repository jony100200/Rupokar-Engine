//! Conservative, transport-independent admission and cost model for remote jobs.
//! Estimates use measured application goodput, not nominal link speed.
//! The scheduler must revalidate a chosen worker's lease and memory before dispatch.
//! Cache hits are supplied only after exact immutable tensor identity verification.
use serde::{Deserialize,Serialize};
const MAX_AGE_MS:u64=30_000;
#[derive(Clone,Copy,Debug,PartialEq,Eq,PartialOrd,Ord,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Mode { Local, RemoteInference, RemoteCachedCompute, RemoteWeightStream }
#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
 pub upload_bytes_s:u64,pub download_bytes_s:u64,pub rtt_ms:u64,pub age_ms:u64,
}
#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Candidate {
 pub mode:Mode,pub online:bool,pub compatible:bool,pub lease_free:bool,pub telemetry_age_ms:u64,
 pub ram_available:u64,pub vram_available:u64,pub ram_required:u64,pub vram_required:u64,
 pub ram_reserve:u64,pub vram_reserve:u64,pub queue_ms:u64,pub compute_ms:u64,
 // Direction relative to the job's authoritative desktop. Includes protocol data.
 pub input_bytes:u64,pub output_bytes:u64,pub weight_bytes:u64,pub verified_cached_bytes:u64,
 pub round_trips:u64,pub link:Option<Link>,
}
#[derive(Clone,Copy,Debug,Serialize,Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits{pub deadline_ms:u64,pub max_network_bytes:u64}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
#[serde(rename_all="snake_case")]
pub enum Rejection{Offline,Incompatible,Leased,Stale,Memory,Invalid,Link,Traffic,Deadline,Overflow}
#[derive(Clone,Copy,Debug,PartialEq,Eq,Serialize,Deserialize)]
pub struct Estimate{pub mode:Mode,pub network_bytes:u64,pub transfer_ms:u64,pub total_ms:u64}
fn duration(bytes:u64,rate:u64)->Result<u64,Rejection>{
 if bytes==0{return Ok(0);}if rate==0{return Err(Rejection::Link);}
 u64::try_from((bytes as u128*1000).div_ceil(rate as u128)).map_err(|_|Rejection::Overflow)
}
fn add(a:u64,b:u64)->Result<u64,Rejection>{a.checked_add(b).ok_or(Rejection::Overflow)}
pub fn estimate(c:&Candidate,l:Limits)->Result<Estimate,Rejection>{
 if !c.online{return Err(Rejection::Offline);}
 if !c.compatible{return Err(Rejection::Incompatible);}
 if !c.lease_free{return Err(Rejection::Leased);}
 if c.telemetry_age_ms>MAX_AGE_MS{return Err(Rejection::Stale);}
 if add(c.ram_required,c.ram_reserve)?>c.ram_available||
    add(c.vram_required,c.vram_reserve)?>c.vram_available{return Err(Rejection::Memory);}
 let missing=c.weight_bytes.checked_sub(c.verified_cached_bytes).ok_or(Rejection::Invalid)?;
 let (network_bytes,transfer_ms)=match c.mode{
  Mode::Local=>{
   if c.input_bytes!=0||c.output_bytes!=0||c.round_trips!=0||c.link.is_some()||c.weight_bytes!=0{return Err(Rejection::Invalid);}
   (0,0)
  }
  mode=>{
   if c.round_trips==0{return Err(Rejection::Invalid);}
   // RemoteInference must already possess the model; cached compute needs
   // all required weight bytes. No silent transition into streaming.
   if matches!(mode,Mode::RemoteInference|Mode::RemoteCachedCompute)&&missing!=0{return Err(Rejection::Invalid);}
   let link=c.link.ok_or(Rejection::Link)?;
   if link.age_ms>MAX_AGE_MS{return Err(Rejection::Stale);}
   if link.upload_bytes_s==0||link.download_bytes_s==0{return Err(Rejection::Link);}
   let send=add(c.input_bytes,missing)?;
   let bytes=add(send,c.output_bytes)?;
   if bytes>l.max_network_bytes{return Err(Rejection::Traffic);}
   let wire=add(duration(send,link.upload_bytes_s)?,duration(c.output_bytes,link.download_bytes_s)?)?;
   let rtt=c.round_trips.checked_mul(link.rtt_ms).ok_or(Rejection::Overflow)?;
   (bytes,add(wire,rtt)?)
  }
 };
 let total_ms=add(add(c.queue_ms,c.compute_ms)?,transfer_ms)?;
 if total_ms>l.deadline_ms{return Err(Rejection::Deadline);}
 Ok(Estimate{mode:c.mode,network_bytes,transfer_ms,total_ms})
}
/// Stable selection: fastest admitted plan, then fewest transferred bytes,
/// then mode order (local first), then input order. Never chooses a rejected plan.
pub fn choose(candidates:&[Candidate],l:Limits)->Option<(usize,Estimate)>{
 candidates.iter().enumerate().filter_map(|(i,c)|estimate(c,l).ok().map(|e|(i,e)))
  .min_by_key(|(i,e)|(e.total_ms,e.network_bytes,e.mode,*i))
}
#[cfg(test)]
mod tests{
 use super::*;
 const M:u64=1<<20;
 fn base(mode:Mode)->Candidate{
  Candidate{mode,online:true,compatible:true,lease_free:true,telemetry_age_ms:0,
   ram_available:8*M,vram_available:4*M,ram_required:2*M,vram_required:M,
   ram_reserve:M,vram_reserve:M,queue_ms:0,compute_ms:1000,input_bytes:0,output_bytes:0,
   weight_bytes:0,verified_cached_bytes:0,round_trips:0,link:None}
 }
 fn remote(mode:Mode,rate:u64)->Candidate{
  Candidate{mode,input_bytes:4096,output_bytes:16384,round_trips:1,
   link:Some(Link{upload_bytes_s:rate,download_bytes_s:rate,rtt_ms:40,age_ms:0}),
   ..base(mode)}
 }
 const LIM:Limits=Limits{deadline_ms:u64::MAX,max_network_bytes:u64::MAX};
 #[test]fn low_bandwidth_prefers_existing_model(){
  let mut local=base(Mode::Local);local.compute_ms=2000;
  let infer=remote(Mode::RemoteInference,625000);
  let mut stream=remote(Mode::RemoteWeightStream,625000);stream.weight_bytes=16*M;stream.compute_ms=100;
  let a=choose(&[local,infer,stream],LIM).unwrap();assert_eq!(a.0,1);
  assert_eq!(a.1.transfer_ms,74);assert_eq!(a.1.network_bytes,20480);
 }
 #[test]fn fast_link_and_verified_cache(){
  let local=base(Mode::Local);
  let mut r=remote(Mode::RemoteWeightStream,100*M);r.weight_bytes=16*M;r.compute_ms=100;
  assert_eq!(choose(&[local,r],LIM).unwrap().0,1);
  r.mode=Mode::RemoteCachedCompute;assert_eq!(estimate(&r,LIM),Err(Rejection::Invalid));
  r.verified_cached_bytes=r.weight_bytes;
  assert_eq!(estimate(&r,LIM).unwrap().network_bytes,20480);
  r.verified_cached_bytes+=1;assert_eq!(estimate(&r,LIM),Err(Rejection::Invalid));
 }
 #[test]fn unavailable_and_expired_never_selected(){
  let a=base(Mode::Local);let mut r=remote(Mode::RemoteInference,M);
  r.compute_ms=1;r.online=false;assert_eq!(choose(&[r,a],LIM).unwrap().0,1);
  r.online=true;r.telemetry_age_ms=30001;assert_eq!(estimate(&r,LIM),Err(Rejection::Stale));
  r.telemetry_age_ms=0;r.link.as_mut().unwrap().age_ms=30001;assert_eq!(estimate(&r,LIM),Err(Rejection::Stale));
  r.link.as_mut().unwrap().age_ms=0;r.lease_free=false;assert_eq!(estimate(&r,LIM),Err(Rejection::Leased));
  r.lease_free=true;r.vram_available=1;assert_eq!(estimate(&r,LIM),Err(Rejection::Memory));
 }
 #[test]fn bounded_and_overflow_safe(){
  let mut r=remote(Mode::RemoteWeightStream,1);r.weight_bytes=u64::MAX;
  assert_eq!(estimate(&r,LIM),Err(Rejection::Overflow));
  r.weight_bytes=0;r.round_trips=u64::MAX;assert_eq!(estimate(&r,LIM),Err(Rejection::Overflow));
  r.round_trips=1;assert_eq!(estimate(&r,Limits{deadline_ms:1,max_network_bytes:1}),Err(Rejection::Traffic));
  assert_eq!(estimate(&r,Limits{deadline_ms:1,max_network_bytes:u64::MAX}),Err(Rejection::Deadline));
  assert_eq!(choose(&[],LIM),None);
 }
 #[test]fn integer_transfer_oracle(){
  for b in 0..100u64{for rate in 1..100u64{
   assert_eq!(duration(b,rate).unwrap(),(b*1000+rate-1)/rate);
  }}
  assert_eq!(duration(1,0),Err(Rejection::Link));
  assert_eq!(duration(u64::MAX,1),Err(Rejection::Overflow));
 }
}
