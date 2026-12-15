//! Portable roofline execution-cost planner for bounded VRAM layer residency.
//! Device driver queries and kernel execution deliberately stay outside this module.
use crate::checkpoint::Error;
#[derive(Clone,Copy,Debug)]
pub struct OptionCost<'a>{
 pub fixed:u64,pub workspace:u64,pub ring:u64,pub extra:&'a[u64],
 pub extra_ms:f64,pub non_overlap_ms:f64,pub allow_graph:bool,
}
#[derive(Clone,Copy,Debug,PartialEq,Eq,serde::Serialize)]
pub struct Pick{pub index:Option<usize>,pub resident:usize,pub peak:u64}
fn sum(v:&[u64])->u64{v.iter().fold(0u64,|a,&b|a.saturating_add(b))}
pub fn usable(cuda_free:u64,nvml_free:Option<u64>,owned:u64,cap:u64,fixed:u64)->u64{
 let hw=nvml_free.map_or(cuda_free,|n|n.min(cuda_free)).saturating_add(owned);
 let raw=if cap==0{hw}else{hw.min(cap.saturating_sub(450<<20))};
 raw.saturating_sub((raw/16).clamp(128<<20,512<<20)).saturating_sub(fixed)
}
pub fn pick(budget:u64,blocks:&[u64],opts:&[OptionCost<'_>],pcie_gbps:f64,compute_ms:f64)->Result<Pick,Error>{
 if blocks.len()>4096||opts.len()>4096||!pcie_gbps.is_finite()||!compute_ms.is_finite()||compute_ms<0.0{return Err(Error::Invalid("roofline input"));}
 for o in opts{
  if (!o.extra.is_empty()&&o.extra.len()!=blocks.len())||!o.extra_ms.is_finite()||!o.non_overlap_ms.is_finite()||o.extra_ms<0.0||o.non_overlap_ms<0.0{return Err(Error::Invalid("roofline option"));}
 }
 let n=blocks.len();let total=sum(blocks);let max=blocks.iter().copied().max().unwrap_or(0);
 let dma=max as f64/(pcie_gbps.max(0.1)*1e6);
 let stall=(dma-compute_ms).max(0.15*dma);
 let mut best=Pick{index:None,resident:0,peak:0};
 let mut score=f64::INFINITY;let mut min_base=None::<u64>;
 for(i,o)in opts.iter().enumerate(){
  if n>0{
   let full=o.fixed.saturating_add(total).saturating_add(sum(o.extra).saturating_add(o.workspace));
   if full<=budget{
    let p=Pick{index:Some(i),resident:n,peak:full};
    if i==0{return Ok(p);}
    let s=o.extra_ms-if o.allow_graph{2.0}else{0.0};
    if s<score{score=s;best=p;}continue;
   }
  }
  let base=o.fixed.saturating_add(o.workspace).saturating_add(o.ring);
  min_base=Some(min_base.map_or(base,|m|m.min(base)));
  if base>budget{continue;}
  let mut prefix=0u64;let mut resident=0;
  for(j,&b)in blocks.iter().enumerate(){
   let next=prefix.saturating_add(b.saturating_add(o.extra.get(j).copied().unwrap_or(0)));
   if next>budget-base{break;}prefix=next;resident+=1;
  }
  let s=o.extra_ms+(n-resident)as f64*(stall+o.non_overlap_ms);
  if s<score{score=s;best=Pick{index:Some(i),resident,peak:base.saturating_add(prefix)};}
 }
 if best.index.is_none(){best.peak=min_base.unwrap_or(0);}
 Ok(best)
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn validity_and_boundaries(){
  let a=OptionCost{fixed:10,workspace:20,ring:30,extra:&[],extra_ms:0.0,non_overlap_ms:0.0,allow_graph:true};
  assert_eq!(pick(90,&[30,30],&[a],5.,1.).unwrap(),Pick{index:Some(0),resident:2,peak:90});
  assert_eq!(pick(60,&[30,30],&[a],5.,1.).unwrap(),Pick{index:Some(0),resident:0,peak:60});
  assert_eq!(pick(59,&[30,30],&[a],5.,1.).unwrap(),Pick{index:None,resident:0,peak:60});
  assert!(pick(100,&[30],&[OptionCost{extra:&[1,2],..a}],5.,1.).is_err());
  assert!(pick(100,&[30],&[a],f64::NAN,1.).is_err());
  assert_eq!(usable(4096<<20,Some(3072<<20),0,0,0),2880<<20);
 }
}
