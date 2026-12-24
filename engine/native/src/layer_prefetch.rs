//! Bounded two-slot read-ahead for immutable packed checkpoint layers.
//! One producer owns the file cursor; one consumer owns the active slab.
//! A slot is recycled only after its layer is finished.
use crate::checkpoint::Error;
use std::{collections::HashMap,fs::File,io::{Read,Seek,SeekFrom},sync::mpsc,thread,ops::Range,time::Instant};
pub(crate) type Group=Vec<(String,u64,usize)>;
pub(crate) struct Slab{bytes:Vec<u8>,spans:HashMap<String,Range<usize>>,pub reads:u64,pub read_bytes:u64,pub read_ns:u128}
impl Slab{
 pub(crate) fn get(&self,name:&str,off:usize,out:&mut[u8])->Result<bool,Error>{
  let Some(r)=self.spans.get(name) else{return Ok(false)};
  let end=off.checked_add(out.len()).ok_or(Error::Budget)?;
  if end>r.len(){return Err(Error::Invalid("prefetch range"));}
  out.copy_from_slice(&self.bytes[r.start+off..r.start+end]);Ok(true)
 }
 pub(crate) fn byte_len(&self)->usize{self.read_bytes as usize}
}
fn fill(file:&mut File,group:&Group,mut bytes:Vec<u8>,cap:usize)->Result<Slab,Error>{
 let total=group.iter().try_fold(0usize,|n,t|n.checked_add(t.2).ok_or(Error::Budget))?;
 if total>cap{return Err(Error::Budget);}
 // Both slots were reserved for the maximum layer. Reuse initialized
 // storage instead of clearing and zeroing the entire slab every layer.
 if bytes.capacity()<total{return Err(Error::Budget);}
 if bytes.len()<total{bytes.resize(total,0);}
 let mut spans=HashMap::with_capacity(group.len());
 let mut cursor=0usize;
 for (name,_,n) in group{let end=cursor.checked_add(*n).ok_or(Error::Budget)?;spans.insert(name.clone(),cursor..end);cursor=end;}
 let mut i=0;let mut dst=0;let mut reads=0;let t=Instant::now();
 while i<group.len(){
  let start=group[i].1;let mut n=group[i].2;i+=1;
  while i<group.len()&&start.checked_add(n as u64)==Some(group[i].1){
   n=n.checked_add(group[i].2).ok_or(Error::Budget)?;i+=1;
  }
  file.seek(SeekFrom::Start(start))?;file.read_exact(&mut bytes[dst..dst+n])?;
  dst+=n;reads+=1;
 }
 Ok(Slab{bytes,spans,reads,read_bytes:total as u64,read_ns:t.elapsed().as_nanos()})
}
pub(crate) struct Feeder{
 tx:Option<mpsc::SyncSender<(usize,Vec<u8>)>>,rx:mpsc::Receiver<Result<Slab,Error>>,
 worker:Option<thread::JoinHandle<()>>,active:Option<Slab>,spare:Option<Vec<u8>>,next:usize,count:usize,slot_max:usize,
}
impl Feeder{
 pub fn start(mut file:File,groups:Vec<Group>,cap:usize)->Result<Self,Error>{
  if groups.is_empty()||cap==0{return Err(Error::Budget);}
  let max=groups.iter().try_fold(0usize,|m,g|{
   let n=g.iter().try_fold(0usize,|s,t|s.checked_add(t.2).ok_or(Error::Budget))?;Ok::<_,Error>(m.max(n))
  })?;
  if max>cap{return Err(Error::Budget);}
  let(mut first,mut spare)=(Vec::new(),Vec::new());
  first.try_reserve_exact(max).map_err(|_|Error::Budget)?;
  spare.try_reserve_exact(max).map_err(|_|Error::Budget)?;
  let count=groups.len();let(tx,requests)=mpsc::sync_channel::<(usize,Vec<u8>)>(1);
  let(results,rx)=mpsc::sync_channel(1);
  let worker=thread::Builder::new().name("rupokar-layer-io".into()).spawn(move||{
   while let Ok((i,recycle))=requests.recv(){
    let result=groups.get(i).ok_or(Error::Missing).and_then(|g|fill(&mut file,g,recycle,cap));
    let failed=result.is_err();if results.send(result).is_err()||failed{break;}
   }
  })?;
  let this=Self{tx:Some(tx),rx,worker:Some(worker),active:None,spare:Some(spare),next:0,count,slot_max:max};
  this.tx.as_ref().unwrap().send((0,first)).map_err(|_|Error::Invalid("prefetch worker"))?;
  Ok(this)
 }
 pub fn active_read_bytes(&self)->usize{self.active.as_ref().map_or(0,Slab::byte_len)}
 pub fn take_active(&mut self)->Option<Slab>{
  let mut s=self.active.take()?;
  let used=s.byte_len();
  if used==0{return None;}
  s.bytes.truncate(used);s.bytes.shrink_to_fit();
  Some(s)
 }
 pub fn advance_with_retain(&mut self,i:usize,retain_prev:bool)->Result<(u64,u64,u128,Option<Slab>),Error>{
  if i!=self.next||i>=self.count{return Err(Error::Invalid("prefetch order"));}
  let mut retained=None;
  let recycle=if let Some(mut s)=self.active.take(){
   let used=s.byte_len();
   let need_more=self.next+1<self.count;
   if retain_prev&&used>0{
    if !need_more{
     s.bytes.truncate(used);s.bytes.shrink_to_fit();retained=Some(s);Vec::new()
    }else{
     let mut fresh=Vec::new();
     if fresh.try_reserve_exact(self.slot_max).is_ok(){
      s.bytes.truncate(used);s.bytes.shrink_to_fit();retained=Some(s);fresh
     }else{s.bytes}
    }
   }else{s.bytes}
  }else{self.spare.take().ok_or(Error::Missing)?};
  let slab=self.rx.recv().map_err(|_|Error::Invalid("prefetch worker"))??;
  let stats=(slab.read_bytes,slab.reads,slab.read_ns);self.active=Some(slab);self.next+=1;
  if self.next<self.count{self.tx.as_ref().ok_or(Error::Missing)?.send((self.next,recycle)).map_err(|_|Error::Invalid("prefetch worker"))?;}
  Ok((stats.0,stats.1,stats.2,retained))
 }
 #[cfg(test)]
 pub fn advance(&mut self,i:usize)->Result<(u64,u64,u128),Error>{
  let(b,n,t,_)=self.advance_with_retain(i,false)?;Ok((b,n,t))
 }
 pub fn get(&self,name:&str,off:usize,out:&mut[u8])->Result<bool,Error>{
  let Some(s)=&self.active else{return Ok(false)};
  s.get(name,off,out)
 }
}
impl Drop for Feeder{
 fn drop(&mut self){
  self.tx.take(); // At most one outstanding result fits in the result channel.
  if let Some(w)=self.worker.take(){let _=w.join();}
 }
}
#[cfg(test)]mod tests{
 use super::*;
 #[test]fn ordered_reuse_and_cancel(){
  let p=std::env::temp_dir().join(format!("rpk-prefetch-{}.bin",std::process::id()));
  let data:Vec<_>=(0..128u8).collect();std::fs::write(&p,&data).unwrap();
  let g=vec![vec![("a".into(),4,8),("b".into(),12,4)],vec![],vec![("c".into(),32,9),("d".into(),64,7)]];
  let mut f=Feeder::start(File::open(&p).unwrap(),g,16).unwrap();let mut out=[0;4];
  assert!(f.advance(1).is_err());assert_eq!(f.advance(0).unwrap().0,12);
  assert!(f.get("a",2,&mut out).unwrap());assert_eq!(out,[6,7,8,9]);
  assert!(f.get("b",1,&mut out).is_err());assert_eq!(f.advance(1).unwrap().0,0);
  assert!(!f.get("a",0,&mut out).unwrap());assert_eq!(f.advance(2).unwrap().1,2);
  assert!(f.get("d",1,&mut out).unwrap());assert_eq!(out,[65,66,67,68]);drop(f);
  assert!(Feeder::start(File::open(&p).unwrap(),vec![vec![("bad".into(),0,17)]],16).is_err());
  let f=Feeder::start(File::open(&p).unwrap(),vec![vec![("bad".into(),128,1)]],16).unwrap();drop(f);
  std::fs::remove_file(p).unwrap();
 }
}
