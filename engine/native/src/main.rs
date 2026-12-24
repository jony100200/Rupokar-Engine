use rupokar_native::checkpoint::Checkpoint;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if let Some(mib) = std::env::var_os("RUPOKAR_DEVICE_CAP_MIB") {
        let bytes = mib
            .to_str()
            .ok_or("invalid device cap")?
            .parse::<usize>()?
            .checked_mul(1 << 20)
            .ok_or("device cap overflow")?;
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        rupokar_native::cuda::Cuda::set_device_buffer_limit(bytes)?;
        rupokar_native::opencl::OpenCl::set_device_buffer_limit(bytes)?;
    }
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("text-encode-ph3")=>{
            let path=args.next().ok_or("text encoder checkpoint required")?;
            let tok_path=args.next().ok_or("token IDs JSON required")?;
            let out_path=args.next().ok_or("output conditioning safetensors required")?;
            let budget_mib=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(128);
            if budget_mib<32||args.next().is_some(){return Err("usage: text-encode-ph3 <checkpoint> <tokens.json> <out.safetensors> [budget_mib>=32]".into());}
            let raw=std::fs::read_to_string(&tok_path)?;
            let parsed:serde_json::Value=serde_json::from_str(raw.trim_start_matches('\u{feff}'))?;
            let arr=if let Some(a)=parsed.as_array(){a}else{parsed.get("token_ids").and_then(|v|v.as_array()).ok_or("token_ids array required")?};
            let ids:Vec<u32>=arr.iter().map(|v|v.as_u64().and_then(|x|u32::try_from(x).ok())).collect::<Option<Vec<_>>>().ok_or("invalid token id")?;
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            c.reset_io_stats();
            let now=std::time::Instant::now();
            let ctx=rupokar_native::text_encoder::encode_ph3_tokens(&mut c,&ids,budget_mib*(1<<20),|l|{if l%9==0{eprintln!("TE LAYER {l}/36");}})?;
            let tokens=rupokar_native::text_encoder::write_comfy_text_conditioning(&ctx,&out_path)?;
            let (io_bytes,io_calls)=c.io_stats();
            println!("{}",serde_json::json!({"tokens":tokens,"dim":5120,"elapsed_seconds":now.elapsed().as_secs_f64(),"io_bytes":io_bytes,"io_calls":io_calls,"output":out_path}));
        }
        Some("tokenize-qwen")=>{
            let tok_path=args.next().ok_or("tokenizer.json path required")?;
            let prompt=args.next().ok_or("prompt string required")?;
            if args.next().is_some(){return Err("usage: tokenize-qwen <tokenizer.json> <prompt>".into());}
            let now=std::time::Instant::now();
            let tok=rupokar_native::tokenizer::BpeTokenizer::load(&tok_path)?;
            let ids=tok.encode(&prompt);
            println!("{}",serde_json::json!({"token_ids":ids,"count":ids.len(),"vocab_size":tok.vocab_size(),"elapsed_seconds":now.elapsed().as_secs_f64()}));
        }
        Some("text-encode-prompt")=>{
            let ckpt_path=args.next().ok_or("text encoder checkpoint required")?;
            let tok_path=args.next().ok_or("tokenizer.json path required")?;
            let prompt_arg=args.next().ok_or("prompt string or @file required")?;
            let out_path=args.next().ok_or("output conditioning safetensors required")?;
            let budget_mib=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(128);
            if budget_mib<32||args.next().is_some(){return Err("usage: text-encode-prompt <checkpoint|molmo2.gguf> <tokenizer.json> <prompt|@file> <out.safetensors> [budget_mib>=32]".into());}
            let prompt=if let Some(p)=prompt_arg.strip_prefix('@'){std::fs::read_to_string(p)?}else{prompt_arg};
            let tok=rupokar_native::tokenizer::BpeTokenizer::load(&tok_path)?;
            let ids=tok.encode(&prompt);
            let now=std::time::Instant::now();
            let (ctx,io_bytes,io_calls,encoder_kind)=if ckpt_path.to_ascii_lowercase().ends_with(".gguf"){
                let mut g=rupokar_native::gguf::Gguf::open(&ckpt_path,32*1024*1024)?;
                let ctx=rupokar_native::text_encoder::encode_molmo2_gguf(&mut g,&ids,budget_mib*(1<<20),|l|{if l%6==0{eprintln!("MOLMO2 LAYER {l}/24");}})?;
                (ctx,0u64,0u64,"molmo2_gguf")
            }else{
                let mut c=Checkpoint::open(&ckpt_path,32*1024*1024)?;
                c.reset_io_stats();
                let ctx=rupokar_native::text_encoder::encode_ph3_tokens(&mut c,&ids,budget_mib*(1<<20),|l|{if l%9==0{eprintln!("TE LAYER {l}/36");}})?;
                let (b,calls)=c.io_stats();
                (ctx,b,calls,"ph3_safetensors")
            };
            let tokens=rupokar_native::text_encoder::write_comfy_text_conditioning(&ctx,&out_path)?;
            println!("{}",serde_json::json!({"encoder":encoder_kind,"tokens":tokens,"token_ids":ids,"dim":5120,"elapsed_seconds":now.elapsed().as_secs_f64(),"io_bytes":io_bytes,"io_calls":io_calls,"output":out_path}));
        }
        Some("audio-vae-inspect")=>{
            let path=args.next().ok_or("audio VAE checkpoint required")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let now=std::time::Instant::now();
            let c=Checkpoint::open(path,32*1024*1024)?;
            let r=rupokar_native::audio_vae::inspect_decoder(&c)?;
            println!("{}",serde_json::json!({"tensors":r.tensors,"bytes":r.bytes,"sample_rate":rupokar_native::audio_vae::SAMPLE_RATE,"step_samples":rupokar_native::audio_vae::STEP_SAMPLES,"elapsed_seconds":now.elapsed().as_secs_f64()}));
        }
        Some("audio-vae-decode-wav")=>{
            use std::io::Read;
            use rupokar_native::audio_vae::{self,DecodeSpec,LATENT_CHANNELS,SAMPLE_RATE,STEP_SAMPLES,STREAMS};
            let path=args.next().ok_or("audio VAE checkpoint required")?;
            let lat_arg=args.next().ok_or("latent path or synth:<steps> required")?;
            let out_wav=args.next().ok_or("output WAV path required")?;
            let out_f32=args.next();
            let budget_mib=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(256);
            let mode=args.next().unwrap_or_else(||"paired".to_string());
            if !matches!(mode.as_str(),"paired"|"stream")||budget_mib==0||args.next().is_some(){
                return Err("usage: audio-vae-decode-wav <checkpoint> <latent_f32le|synth:STEPS> <out_wav> [out_f32|none] [budget_mib] [paired|stream]".into());
            }
            let (steps,latent)=if let Some(rest)=lat_arg.strip_prefix("synth:"){
                let steps=rest.parse::<usize>()?;
                let count=LATENT_CHANNELS.checked_mul(STREAMS).and_then(|v|v.checked_mul(steps)).ok_or("latent overflow")?;
                let v:Vec<f32>=(0..count).map(|i|((i*37%127)as f32-63.0)/64.0).collect();
                (steps,v)
            }else{
                let mut f=std::fs::File::open(&lat_arg)?;
                let byte_len=usize::try_from(f.metadata()?.len())?;
                let stride=LATENT_CHANNELS*STREAMS*4;
                if byte_len==0||!byte_len.is_multiple_of(stride){return Err("invalid audio latent length".into());}
                let steps=byte_len/stride;
                let mut raw=vec![0u8;byte_len];
                f.read_exact(&mut raw)?;
                let mut v=Vec::with_capacity(byte_len/4);
                for b in raw.as_chunks::<4>().0{v.push(f32::from_le_bytes(*b));}
                (steps,v)
            };
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            c.reset_io_stats();
            let spec=DecodeSpec{steps,budget:budget_mib*(1<<20),ring:true};
            let now=std::time::Instant::now();
            let pcm=if mode=="paired"{
                audio_vae::decode_pcm(&mut c,&latent,spec,&mut ||false)?
            }else{
                audio_vae::decode_pcm_stream_by_stream(&mut c,&latent,spec,&mut ||false)?
            };
            let elapsed_s=now.elapsed().as_secs_f64();
            let (io_bytes,io_calls)=c.io_stats();
            let mut wav_file=std::io::BufWriter::new(std::fs::File::create(&out_wav)?);
            audio_vae::write_wav_pcm16(&pcm,SAMPLE_RATE as u32,STREAMS as u16,&mut wav_file)?;
            std::io::Write::flush(&mut wav_file)?;
            if let Some(ref fpath)=out_f32{
                if fpath!="none"{
                    let mut raw=Vec::with_capacity(pcm.len()*4);
                    for s in &pcm{raw.extend_from_slice(&s.to_le_bytes());}
                    std::fs::write(fpath,raw)?;
                }
            }
            let min_s=pcm.iter().copied().fold(f32::INFINITY,f32::min);
            let max_s=pcm.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let rms=(pcm.iter().map(|&v|f64::from(v)*f64::from(v)).sum::<f64>()/pcm.len() as f64).sqrt();
            println!("{}",serde_json::json!({"mode":mode,"steps":steps,"sample_rate":SAMPLE_RATE,"channels":STREAMS,"samples_per_channel":steps*STEP_SAMPLES,"elapsed_seconds":elapsed_s,"io_bytes":io_bytes,"io_calls":io_calls,"min_sample":min_s,"max_sample":max_s,"rms":rms,"wav_output":out_wav,"f32_output":out_f32}));
        }
        Some("video-vae-decode-rgb")=>{
            use std::io::{Read,Write};
            use rupokar_native::video_vae::{decode_rgb,VideoSpec};
            let path=args.next().ok_or("video VAE checkpoint required")?;
            let input=args.next().ok_or("normalized planar F32LE latent required")?;
            let output=args.next().ok_or("new RGB24 output file required")?;
            let t=args.next().ok_or("latent frames required")?.parse::<usize>()?;
            let h=args.next().ok_or("latent height required")?.parse::<usize>()?;
            let w=args.next().ok_or("latent width required")?.parse::<usize>()?;
            let tile=args.next().ok_or("tile pixels required")?.parse::<usize>()?;
            let overlap=args.next().ok_or("overlap pixels required")?.parse::<usize>()?;
            let budget=args.next().ok_or("scratch budget MiB required")?.parse::<usize>()?.checked_mul(1<<20).ok_or("budget overflow")?;
            if args.next().is_some() || [t,h,w].contains(&0) || budget>512*1024*1024 {return Err("invalid geometry or budget (maximum 512 MiB)".into());}
            let count=t.checked_mul(h).and_then(|v|v.checked_mul(w)).and_then(|v|v.checked_mul(24)).ok_or("latent shape overflow")?;
            let bytes=count.checked_mul(4).ok_or("latent size overflow")?;
            if bytes>64*1024*1024{return Err("latent exceeds 64 MiB probe limit".into());}
            let mut file=std::fs::File::open(input)?;
            if file.metadata()?.len()!=bytes as u64{return Err("latent file length mismatch".into());}
            let mut latent=Vec::new();latent.try_reserve_exact(count)?;
            let mut buf=[0u8;8192];
            while latent.len()<count{
                let n=((count-latent.len())*4).min(buf.len());
                file.read_exact(&mut buf[..n])?;
                for b in buf[..n].as_chunks::<4>().0{
                    let v=f32::from_le_bytes(*b);
                    if !v.is_finite(){return Err("nonfinite latent".into());}
                    latent.push(v);
                }
            }
            if file.read(&mut buf[..1])?!=0{return Err("trailing latent data".into());}
            let width=w.checked_mul(16).ok_or("width overflow")?;
            let height=h.checked_mul(16).ok_or("height overflow")?;
            let plan=rupokar_native::vae_plan::Temporal::new(t)?;
            let total=width.checked_mul(height).and_then(|v|v.checked_mul(3)).and_then(|v|v.checked_mul(plan.frames)).ok_or("output overflow")?;
            if total>512*1024*1024{return Err("output exceeds 512 MiB probe limit".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let now=std::time::Instant::now();
            let mut writer=std::io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(&output)?);
            let result=decode_rgb(&mut c,&latent,VideoSpec{source:[t,h,w],tile,overlap,budget},|rgb|{writer.write_all(rgb)?;Ok(())},||false)
                .and_then(|frames|{writer.flush()?;Ok(frames)});
            drop(writer);
            let frames=match result{Ok(v)=>v,Err(e)=>{std::fs::remove_file(&output)?;return Err(e.into());}};
            println!("{}",serde_json::json!({"frames":frames,"width":width,"height":height,"rgb_bytes":total,"elapsed_seconds":now.elapsed().as_secs_f64(),"io":c.io_stats(),"output":output,"scope":"FP32 reference RGB24, no audio or codec"}));
        }
        Some("video-vae-encode-image")=>{
            let path=args.next().ok_or("video VAE checkpoint required")?;
            let input=args.next().ok_or("input binary PPM (P6, maxval 255) required")?;
            let output=args.next().ok_or("output latent F32LE path required")?;
            if args.next().is_some(){return Err("usage: video-vae-encode-image <vae_ckpt> <in.ppm> <out_latent.f32>".into());}
            let (w,h,rgb)=rupokar_native::video_vae_encoder::parse_ppm(&std::fs::read(&input)?)?;
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let now=std::time::Instant::now();
            let lat=rupokar_native::video_vae_encoder::encode_image_rgb(&mut c,&rgb,w,h)?;
            let elapsed_s=now.elapsed().as_secs_f64();
            let mut bytes=Vec::with_capacity(lat.data.len()*4);
            for v in &lat.data{bytes.extend_from_slice(&v.to_le_bytes());}
            std::fs::write(&output,&bytes)?;
            let min=lat.data.iter().copied().fold(f32::INFINITY,f32::min);
            let max=lat.data.iter().copied().fold(f32::NEG_INFINITY,f32::max);
            let mean=lat.data.iter().map(|&v|f64::from(v)).sum::<f64>()/lat.data.len() as f64;
            println!("{}",serde_json::json!({"shape":[lat.channels,1,lat.height,lat.width],"min":min,"max":max,"mean":mean,"elapsed_s":elapsed_s}));
        }
        Some("qwen3vl-vision-encode")=>{
            let path=args.next().ok_or("text encoder checkpoint required")?;
            let input=args.next().ok_or("input binary PPM (P6, maxval 255) required")?;
            let prefix=args.next().ok_or("output prefix required")?;
            if args.next().is_some(){return Err("usage: qwen3vl-vision-encode <te_ckpt> <in.ppm> <out_prefix>".into());}
            let (w,h,rgb)=rupokar_native::video_vae_encoder::parse_ppm(&std::fs::read(&input)?)?;
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let cfg=rupokar_native::qwen3vl_vision::Config::from_checkpoint(&c)?;
            let out=rupokar_native::qwen3vl_vision::encode_image_rgb(&mut c,&rgb,w,h)?;
            let write=|name:String,data:&[f32]|->Result<String,std::io::Error>{
                let mut bytes=Vec::with_capacity(data.len()*4);
                for v in data{bytes.extend_from_slice(&v.to_le_bytes());}
                std::fs::write(&name,&bytes)?;
                Ok(name)
            };
            let merged=write(format!("{prefix}.merged.f32"),&out.merged)?;
            let mut ds=Vec::new();
            for (i,d) in out.deepstack.iter().enumerate(){ds.push(write(format!("{prefix}.deepstack{i}.f32"),d)?);}
            let finite=out.merged.iter().chain(out.deepstack.iter().flatten()).all(|v|v.is_finite());
            println!("{}",serde_json::json!({"image":[w,h],"grid_thw":out.grid,"merged_shape":[out.tokens,out.out_hidden],"deepstack_shapes":vec![[out.tokens,out.out_hidden];out.deepstack.len()],"deepstack_layers":cfg.deepstack,"config":{"hidden":cfg.hidden,"heads":cfg.heads,"intermediate":cfg.intermediate,"depth":cfg.depth,"patch":cfg.patch,"temporal":cfg.temporal,"merge":cfg.merge,"num_pos":cfg.num_pos,"out_hidden":cfg.out_hidden,"prefix":cfg.prefix},"finite":finite,"timings":out.timings,"io":c.io_stats(),"outputs":{"merged":merged,"deepstack":ds},"scope":"FP32 CPU reference, little-endian f32, tokens in merge order"}));
        }
        Some("video-vae-inspect")=>{
            let path=args.next().ok_or("video VAE checkpoint required")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let now=std::time::Instant::now();
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let before=c.io_stats();
            let r=rupokar_native::video_vae::inspect_decoder(&mut c)?;
            let after=c.io_stats();
            println!("{}",serde_json::json!({"layers":r.layers,"projections":r.projections,"required_tensors":r.tensor_count,"required_tensor_bytes":r.weight_bytes,"io_before":before,"io_after":after,"elapsed_seconds":now.elapsed().as_secs_f64(),"scope":"header and ConvRot metadata only"}));
        }
        Some("ph3-vae-decode-rgb")=>{
            use std::io::Read;
            let path=args.next().ok_or("PH3 VAE checkpoint required")?;
            let input=args.next().ok_or("normalized planar F32LE latent required")?;
            let output=args.next().ok_or("output RGB24/PPM path required")?;
            let h=args.next().ok_or("latent height required")?.parse::<usize>()?;
            let w=args.next().ok_or("latent width required")?.parse::<usize>()?;
            let tile=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(256);
            let overlap=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(64);
            let budget=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(256).checked_mul(1<<20).ok_or("budget overflow")?;
            if args.next().is_some()||h==0||w==0||budget>512*1024*1024{return Err("usage: ph3-vae-decode-rgb <ckpt> <latent_f32le> <out_ppm_or_rgb24> <lat_h> <lat_w> [tile_px=256] [overlap_px=64] [budget_mib=256]".into());}
            let mut f=std::fs::File::open(&input)?;
            let expected=h.checked_mul(w).and_then(|v|v.checked_mul(24*4)).ok_or("size overflow")?;
            if f.metadata()?.len()!=expected as u64{return Err("latent length mismatch".into());}
            let mut raw=vec![0u8;expected];
            f.read_exact(&mut raw)?;
            let latent:Vec<f32>=raw.as_chunks::<4>().0.iter().map(|b|f32::from_le_bytes(*b)).collect();
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            c.reset_io_stats();
            let now=std::time::Instant::now();
            let (px_h,px_w)=(h*16,w*16);
            let rgb=rupokar_native::video_vae::decode_ph3_rgb(&mut c,&latent,px_h,px_w,tile,overlap,budget)?;
            let elapsed_s=now.elapsed().as_secs_f64();
            if output.ends_with(".ppm")||output.ends_with(".PPM"){
                let mut ppm=format!("P6\n{px_w} {px_h}\n255\n").into_bytes();
                ppm.extend_from_slice(&rgb);
                std::fs::write(&output,ppm)?;
            }else{
                std::fs::write(&output,&rgb)?;
            }
            println!("{}",serde_json::json!({"width":px_w,"height":px_h,"rgb_bytes":rgb.len(),"elapsed_seconds":elapsed_s,"io":c.io_stats(),"output":output}));
        }
        Some(mode @ ("picture-vae-probe" | "picture-tiled-probe"))=>{
            let path=args.next().ok_or("VAE path required")?;
            let latent_path=args.next().ok_or("latent JSON required")?;
            let out_path=args.next().ok_or("output PPM required")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let raw=std::fs::read_to_string(latent_path)?;
            let v:serde_json::Value=serde_json::from_str(raw.trim_start_matches('\u{feff}'))?;
            let latent:Vec<f32>=serde_json::from_value(v["video"].clone())?;
            let mean=[0.85809034,-0.96065915,1.066164,-0.50903255,-0.2727582,-1.3675414,-0.2553255,-0.26907554,-0.5376841,-0.04640973,0.66573703,0.19690128,-0.5460608,-0.4035342,-0.23683025,0.25928453,-0.30133945,0.211342,-1.1206849,0.35819334,-0.042251438,0.260483,0.22864093,0.7056032];
            let std=[1.2223774,1.2767264,1.6831775,1.7549455,1.5636216,2.1941435,0.9653138,1.0569886,0.8419489,0.7729953,1.8955938,0.94684184,0.79968095,0.449889,0.71974,0.6936293,2.961095,2.76942,3.0496185,2.1088054,3.2762263,3.1627357,2.2816813,2.6127844];
            let (mean,std)=match (c.tensors().contains_key("latents_mean"),c.tensors().contains_key("latents_std")){
                (true,true)=>(c.read_f32("latents_mean",4096)?,c.read_f32("latents_std",4096)?),
                (false,false)=>(mean.to_vec(),std.to_vec()),
                _=>return Err("incomplete latent statistics".into())
            };
            let now=std::time::Instant::now();
            let (rgb,side)=if mode=="picture-tiled-probe"{
                let rgb=rupokar_native::picture_tiles::decode(&mut c,&latent,&mean,&std,rupokar_native::picture_tiles::Spec{height:48,width:48,tile:32,overlap:16,budget:32*1024*1024})?;
                (rgb,48)
            }else{(rupokar_native::picture_vae::decode_tile(&mut c,&latent,2,2,&mean,&std,32*1024*1024)?,32)};
            let mut ppm=format!("P6\n{side} {side}\n255\n").into_bytes();ppm.extend_from_slice(&rgb);std::fs::write(&out_path,ppm)?;
            println!("{}",serde_json::json!({"width":side,"height":side,"rgb_bytes":rgb.len(),"min":rgb.iter().min(),"max":rgb.iter().max(),"elapsed_seconds":now.elapsed().as_secs_f64(),"output":out_path}));
        }
        Some("export-gpu-fixture")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let layer=args.next().ok_or("layer prefix required")?;
            let output=args.next().ok_or("output path required")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let p=rupokar_native::packed::PackedLinear::open(&mut c,&layer)?;
            let k=p.layout.cols;
            let x:Vec<f32>=(0..2*k).map(|i|if i<k{((i*37%127)as f32-63.)/64.}else{((i*19%131)as f32-65.)/32.}).collect();
            let mut w=std::io::BufWriter::new(std::fs::File::create(output)?);
            p.export_gpu_fixture(&mut c,&x,&mut w,256*1024*1024)?;
            std::io::Write::flush(&mut w)?;
            println!("{}",serde_json::json!({"layer":layer,"rows":p.layout.rows,"cols":k,"bits":p.layout.bits,"group":p.layout.group,"tokens":2}));
        }
        Some("h3-sample-probe")=>{
            use rupokar_native::{h3_sampler::Model,pdd::Pdd,sampling::{self,Latents,Schedule}};
            let path=args.next().ok_or("checkpoint required")?;
            let steps=args.next().ok_or("steps required")?.parse::<usize>()?;
            if !(1..=6).contains(&steps)||args.next().is_some(){return Err("probe requires 1..6 steps".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let p=Pdd::from_checkpoint(&c)?.ok_or("PDD checkpoint required for this probe")?;
            let n=p.grid().len()-1;
            let grid:Vec<f32>=(0..=steps).map(|j|p.grid()[j*n/steps]).collect();
            let schedule=Schedule::from_base(&grid,1.,1.).map_err(|e|format!("{e:?}"))?;
            let context:Vec<f32>=(0..5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let video:Vec<f32>=(0..96).map(|i|((i*19%127)as f32-63.)/64.).collect();
            let mut model=Model::cpu(&mut c,&context,[24,1,2,2],0);
            let now=std::time::Instant::now();
            let result=sampling::sample(&mut model,&schedule,Latents{video,audio:vec![]},||false);
            let out=result.map_err(|e|format!("{e:?} {:?}",model.last_error))?;
            println!("{}",serde_json::json!({"steps":model.calls,"grid":grid,"video":out.video,"elapsed_seconds":now.elapsed().as_secs_f64()}));
        }
        Some("h3-denoiser-probe")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let blocks=args.next().ok_or("block count required")?.parse::<usize>()?;
            let head=args.next().ok_or("head required")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let context:Vec<f32>=(0..5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let video:Vec<f32>=(0..96).map(|i|((i*19%127)as f32-63.)/64.).collect();
            let audio_frames=usize::from(c.tensors().contains_key("audio_patch_proj.weight"));
            let audio:Vec<f32>=(0..audio_frames*64).map(|i|((i*13%127)as f32-63.)/64.).collect();
            let now=std::time::Instant::now();
            let o=rupokar_native::h3_denoiser::forward(&mut c,rupokar_native::h3_denoiser::Input{context:&context,pre_refined:None,video:&video,video_shape:[24,1,2,2],audio:&audio,audio_frames,video_t:0.25,audio_t:0.5,head,next_sigma:None,max_blocks:blocks,refs:&[],ref_seed:0},|layer|{if layer%10==0{eprintln!("BLOCK {layer}");}})?;
            if o.video.iter().chain(&o.audio).any(|v|!v.is_finite()){return Err("nonfinite output".into());}
            println!("{}",serde_json::json!({"blocks":o.blocks,"complete":o.complete,"tokens":o.tokens,"scratch_bytes":o.scratch_bytes,"video":o.video,"audio":o.audio,"elapsed_seconds":now.elapsed().as_secs_f64()}));
        }
        #[cfg(all(feature="cuda",target_os="linux"))]
        Some("h3-cuda-block-probe")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let layer=args.next().ok_or("layer required")?.parse::<usize>()?;
            let kernels=args.next().ok_or("kernel directory required")?;
            let trials=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(1);
            let tokens=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(2);
            if trials==0||tokens==0||args.next().is_some(){return Err("usage: h3-cuda-block-probe <checkpoint> <layer> <kernels> [trials] [tokens]".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let g=rupokar_native::h3_block::Geometry::h3();
            let init_x:Vec<f32>=(0..tokens*g.hidden).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let angles:Vec<f32>=(0..tokens*48).map(|i|((i*11%31)as f32-15.)/32.).collect();
            let rows:Vec<usize>=(0..tokens).map(|t|(t%2)*4).collect();
            let mut arena=rupokar_native::h3_block::Arena::new(g,tokens,64*1024*1024).map_err(|e|format!("{e:?}"))?;
            let request=||rupokar_native::h3_checkpoint::Request{layer,times:&[0.25,0.75],rows:&rows,angles:&angles,budget:128*1024*1024,batched:true};
            let mut cuda=rupokar_native::cuda::Cuda::new(std::path::Path::new(&kernels),256*1024*1024)?;
            let run_cpu=|c:&mut Checkpoint,arena:&mut rupokar_native::h3_block::Arena|->Result<(Vec<f32>,f64),Box<dyn std::error::Error>>{
                let mut x=init_x.clone();
                let t=std::time::Instant::now();
                rupokar_native::h3_checkpoint::forward(c,&mut x,arena,request())?;
                Ok((x,t.elapsed().as_secs_f64()))
            };
            let run_gpu=|c:&mut Checkpoint,arena:&mut rupokar_native::h3_block::Arena,cuda:&mut rupokar_native::cuda::Cuda|->Result<(Vec<f32>,f64),Box<dyn std::error::Error>>{
                let mut x=init_x.clone();
                cuda.reset_stats();
                let t=std::time::Instant::now();
                rupokar_native::h3_checkpoint::forward_with(c,&mut x,arena,request(),|p,c,x,_,y,_|p.batch_with_backend(c,x,y,128*1024*1024,cuda))?;
                Ok((x,t.elapsed().as_secs_f64()))
            };
            if trials==1{
                let (a,cpu_s)=run_cpu(&mut c,&mut arena)?;
                let (b,gpu_s)=run_gpu(&mut c,&mut arena,&mut cuda)?;
                let exact=a.iter().zip(&b).filter(|(a,b)|a==b).count();
                println!("{}",serde_json::json!({"layer":layer,"outputs":a.len(),"exact":exact,"cpu_s":cpu_s,"gpu_s":gpu_s,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"peak_device_bytes":cuda.peak_device_bytes,"scratch_bytes":arena.bytes()}));
                if a!=b{return Err("GPU block mismatch".into());}
            }else{
                let (ref_a,_)=run_cpu(&mut c,&mut arena)?;
                let (ref_b,_)=run_gpu(&mut c,&mut arena,&mut cuda)?;
                if ref_a!=ref_b{return Err("GPU block warmup mismatch".into());}
                let mut cpu_trials=Vec::with_capacity(trials);
                let mut gpu_trials=Vec::with_capacity(trials);
                for idx in 0..trials{
                    if idx%2==0{
                        let (b,gs)=run_gpu(&mut c,&mut arena,&mut cuda)?;
                        let (a,cs)=run_cpu(&mut c,&mut arena)?;
                        if a!=b||a!=ref_a{return Err("GPU block mismatch".into());}
                        gpu_trials.push(gs);
                        cpu_trials.push(cs);
                    }else{
                        let (a,cs)=run_cpu(&mut c,&mut arena)?;
                        let (b,gs)=run_gpu(&mut c,&mut arena,&mut cuda)?;
                        if a!=b||a!=ref_a{return Err("GPU block mismatch".into());}
                        cpu_trials.push(cs);
                        gpu_trials.push(gs);
                    }
                }
                println!("{}",serde_json::json!({"layer":layer,"outputs":ref_a.len(),"exact":ref_a.len(),"trials":trials,"order":"alternating_after_warmup","cpu_trials_s":cpu_trials,"gpu_trials_s":gpu_trials,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"peak_device_bytes":cuda.peak_device_bytes,"scratch_bytes":arena.bytes()}));
            }
        }
        #[cfg(all(feature="cuda",target_os="linux"))]
        Some("h3-cuda-denoiser-probe")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let blocks=args.next().ok_or("block count required")?.parse::<usize>()?;
            let head=args.next().ok_or("head required")?.parse::<usize>()?;
            let kernels=args.next().ok_or("kernel directory required")?;
            let mode=args.next().unwrap_or_else(||"compare".to_string());
            let trials=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(1);
            if trials==0||args.next().is_some(){return Err("usage: h3-cuda-denoiser-probe <checkpoint> <blocks> <head> <kernels> [mode] [trials]".into());}
            let four_tok=matches!(mode.as_str(),"compare-4tok"|"gpu-4tok");
            let init_start=std::time::Instant::now();
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let text_tokens=if four_tok{2}else{1};
            let video_shape=if four_tok{[24,1,2,4]}else{[24,1,2,2]};
            let video_len:usize=video_shape.iter().product();
            let context:Vec<f32>=(0..text_tokens*5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let video:Vec<f32>=(0..video_len).map(|i|((i*19%127)as f32-63.)/64.).collect();
            let audio_frames=if four_tok{0}else{usize::from(c.tensors().contains_key("audio_patch_proj.weight"))};
            let audio:Vec<f32>=(0..audio_frames*64).map(|i|((i*13%127)as f32-63.)/64.).collect();
            let mut cuda=rupokar_native::cuda::Cuda::new(std::path::Path::new(&kernels),128*1024*1024)?;
            let init_s=init_start.elapsed().as_secs_f64();
            let packed_budget=64*1024*1024;
            let make_input=||rupokar_native::h3_denoiser::Input{context:&context,pre_refined:None,video:&video,video_shape,audio:&audio,audio_frames,video_t:0.25,audio_t:0.5,head,next_sigma:None,max_blocks:blocks,refs:&[],ref_seed:42};
            let run_cpu=|c:&mut Checkpoint|->Result<(rupokar_native::h3_denoiser::Output,f64),Box<dyn std::error::Error>>{
                let t=std::time::Instant::now();
                let o=rupokar_native::h3_denoiser::forward_with_backend(c,make_input(),None,packed_budget,|layer|{if layer%10==0{eprintln!("CPU BLOCK {layer}");}})?;
                Ok((o,t.elapsed().as_secs_f64()))
            };
            let run_gpu=|c:&mut Checkpoint,cuda:&mut rupokar_native::cuda::Cuda|->Result<(rupokar_native::h3_denoiser::Output,f64),Box<dyn std::error::Error>>{
                cuda.reset_stats();
                let t=std::time::Instant::now();
                let o=rupokar_native::h3_denoiser::forward_with_backend(c,make_input(),Some(cuda),packed_budget,|layer|{if layer%10==0{eprintln!("GPU BLOCK {layer}");}})?;
                Ok((o,t.elapsed().as_secs_f64()))
            };
            match mode.as_str(){
                "gpu-only"|"gpu-4tok"=>{
                    let mut trial_stats=Vec::with_capacity(trials);
                    let mut last_out=None;
                    for idx in 0..trials{
                        let (o,total_s)=run_gpu(&mut c,&mut cuda)?;
                        trial_stats.push(serde_json::json!({"trial":idx,"refine_s":o.timing.refine_s,"blocks_s":o.timing.blocks_s,"head_s":o.timing.head_s,"total_s":total_s,"packed_projections":o.timing.packed_projections,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"peak_device_bytes":cuda.peak_device_bytes}));
                        last_out=Some((o,total_s));
                    }
                    let (o,total_s)=last_out.unwrap();
                    println!("{}",serde_json::json!({"mode":mode,"blocks":o.blocks,"complete":o.complete,"tokens":o.tokens,"scratch_bytes":o.scratch_bytes,"init_s":init_s,"refine_s":o.timing.refine_s,"blocks_s":o.timing.blocks_s,"head_s":o.timing.head_s,"total_s":total_s,"packed_projections":o.timing.packed_projections,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"peak_device_bytes":cuda.peak_device_bytes,"host_vmhwm_kib":read_proc_status_kib().1,"trials":trial_stats,"video":o.video,"audio":o.audio}));
                }
                "cpu-only"=>{
                    let (o,total_s)=run_cpu(&mut c)?;
                    println!("{}",serde_json::json!({"mode":mode,"blocks":o.blocks,"complete":o.complete,"tokens":o.tokens,"scratch_bytes":o.scratch_bytes,"init_s":init_s,"refine_s":o.timing.refine_s,"blocks_s":o.timing.blocks_s,"head_s":o.timing.head_s,"total_s":total_s,"packed_projections":o.timing.packed_projections,"host_vmhwm_kib":read_proc_status_kib().1,"video":o.video,"audio":o.audio}));
                }
                "compare"|"compare-gpu-first"|"compare-4tok"=>{
                    let gpu_first=mode=="compare-gpu-first";
                    let (cpu_o,cpu_s,gpu_o,gpu_s)=if gpu_first{
                        let (g,gs)=run_gpu(&mut c,&mut cuda)?;
                        let (a,cs)=run_cpu(&mut c)?;
                        (a,cs,g,gs)
                    }else{
                        let (a,cs)=run_cpu(&mut c)?;
                        let (g,gs)=run_gpu(&mut c,&mut cuda)?;
                        (a,cs,g,gs)
                    };
                    let cpu_all:Vec<f32>=cpu_o.video.iter().chain(&cpu_o.audio).copied().collect();
                    let gpu_all:Vec<f32>=gpu_o.video.iter().chain(&gpu_o.audio).copied().collect();
                    let exact=cpu_all.iter().zip(&gpu_all).filter(|(a,b)|a==b).count();
                    let max_abs=cpu_all.iter().zip(&gpu_all).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max);
                    let diff_sq:f64=cpu_all.iter().zip(&gpu_all).map(|(&a,&b)|{let d=a as f64-b as f64;d*d}).sum();
                    let ref_sq:f64=cpu_all.iter().map(|&a|(a as f64)*(a as f64)).sum();
                    let rel_l2=if ref_sq>0.{(diff_sq/ref_sq).sqrt()}else{diff_sq.sqrt()};
                    println!("{}",serde_json::json!({"mode":mode,"gpu_first":gpu_first,"blocks":gpu_o.blocks,"complete":gpu_o.complete,"tokens":gpu_o.tokens,"scratch_bytes":gpu_o.scratch_bytes,"total_outputs":cpu_all.len(),"exact":exact,"max_abs_err":max_abs,"rel_l2":rel_l2,"init_s":init_s,"cpu_s":cpu_s,"cpu_refine_s":cpu_o.timing.refine_s,"cpu_blocks_s":cpu_o.timing.blocks_s,"cpu_head_s":cpu_o.timing.head_s,"gpu_s":gpu_s,"gpu_refine_s":gpu_o.timing.refine_s,"gpu_blocks_s":gpu_o.timing.blocks_s,"gpu_head_s":gpu_o.timing.head_s,"packed_projections":gpu_o.timing.packed_projections,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"peak_device_bytes":cuda.peak_device_bytes,"host_vmhwm_kib":read_proc_status_kib().1,"video":gpu_o.video,"audio":gpu_o.audio}));
                    if exact!=cpu_all.len(){return Err("CUDA denoiser mismatch".into());}
                }
                _=>return Err("unknown mode; expected compare|compare-gpu-first|gpu-only|cpu-only|compare-4tok|gpu-4tok".into()),
            }
        }
        #[cfg(all(feature="cuda",target_os="linux"))]
        Some("h3-cuda-sample-probe")=>{
            use rupokar_native::{h3_sampler::Model,pdd::Pdd,sampling::{self,Latents,Schedule}};
            let path=args.next().ok_or("checkpoint required")?;
            let steps=args.next().ok_or("steps required")?.parse::<usize>()?;
            let kernels=args.next().ok_or("kernel directory required")?;
            let out_json=args.next();
            let vae_path=args.next();
            let out_ppm=args.next();
            let vram_mib=args.next().map(|v|v.parse::<usize>()).transpose()?;
            let host_mib=args.next().map(|v|v.parse::<usize>()).transpose()?;
            let dense_mib=args.next().map(|v|v.parse::<usize>()).transpose()?;
            let exec_mode=args.next().unwrap_or_else(||"exact".to_string());
            let lat_side=args.next().map(|v|v.parse::<usize>()).transpose()?.unwrap_or(2);
            let input_path=args.next();
            if !(1..=32).contains(&steps)||vae_path.is_some()!=out_ppm.is_some()||!matches!(exec_mode.as_str(),"exact"|"full-gpu")||lat_side==0||!lat_side.is_multiple_of(2)||args.next().is_some(){
                return Err("usage: h3-cuda-sample-probe <checkpoint> <steps> <kernels> [out_json] [vae_path out_ppm] [vram_mib host_mib dense_mib] [exact|full-gpu] [lat_side] [image_input.safetensors]".into());
            }
            let init_start=std::time::Instant::now();
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            if let Some(dm)=dense_mib{
                let max_single=(dm.max(128)/2)*1024*1024;
                c.set_cache_budget(dm*1024*1024,max_single);
            }
            c.reset_io_stats();
            let (grid, schedule) = if let Some(p) = Pdd::from_checkpoint(&c)? {
                let n = p.grid().len() - 1;
                let g: Vec<f32> = (0..=steps).map(|j| p.grid()[j * n / steps]).collect();
                let s = Schedule::from_base(&g, 1., 1.).map_err(|e| format!("{e:?}"))?;
                (g, s)
            } else if steps == 8 {
                let g = vec![1.0f32, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0];
                let s = Schedule::from_base(&g, 1., 1.).map_err(|e| format!("{e:?}"))?;
                (g, s)
            } else {
                let s = Schedule::uniform(steps, 1., 1.).map_err(|e| format!("{e:?}"))?;
                (s.video().to_vec(), s)
            };
            if lat_side>128{return Err("latent side exceeds probe limit".into());}
            let (context,video,input_kind,encoder)=if let Some(ref p)=input_path{
                let i=rupokar_native::image_input::load(p,lat_side)?;
                (i.context,i.latent,"external",Some(i.encoder))
            }else{
                let context:Vec<f32>=(0..5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
                let vlen=24*lat_side*lat_side;
                let video:Vec<f32>=(0..vlen).map(|i|((i*19%127)as f32-63.)/64.).collect();
                (context,video,"synthetic",None)
            };
            let staging_mib=if lat_side>32{768}else{512};
            let mut cuda=match (vram_mib,host_mib){
                (Some(vm),Some(hm))=>rupokar_native::cuda::Cuda::with_cache(std::path::Path::new(&kernels),staging_mib*1024*1024,vm*1024*1024,hm*1024*1024)?,
                (Some(vm),None)=>rupokar_native::cuda::Cuda::with_cache(std::path::Path::new(&kernels),staging_mib*1024*1024,vm*1024*1024,0)?,
                _=>rupokar_native::cuda::Cuda::new(std::path::Path::new(&kernels),128*1024*1024)?,
            };
            cuda.set_fast_attention(true);
            let init_s=init_start.elapsed().as_secs_f64();
            let packed_budget=if vram_mib.is_some(){128*1024*1024}else{64*1024*1024};
            let mut model=if exec_mode=="full-gpu"{
                Model::with_cuda_full(&mut c,&context,[24,1,lat_side,lat_side],0,&mut cuda,packed_budget)
            }else{
                Model::with_backend(&mut c,&context,[24,1,lat_side,lat_side],0,&mut cuda,packed_budget)
            };
            let sample_start=std::time::Instant::now();
            let result=sampling::sample(&mut model,&schedule,Latents{video,audio:vec![]},||false);
            let sampling_s=sample_start.elapsed().as_secs_f64();
            let out=result.map_err(|e|format!("{e:?} {:?}",model.last_error))?;
            let (calls,refine_s,blocks_s,head_s,packed_projections)=(model.calls,model.refine_s,model.blocks_s,model.head_s,model.packed_projections);
            drop(model);
            let (launches,weight_upload_bytes,peak_device_bytes)=(cuda.launches,cuda.uploaded_weight_bytes,cuda.peak_device_bytes);
            let (vram_hits,host_hits,misses,vram_bytes,host_bytes)=(cuda.vram_cache_hits,cuda.host_cache_hits,cuda.cache_misses,cuda.vram_cached_bytes(),cuda.host_cached_bytes());
            let (dense_cached_bytes,dense_cached_entries)=c.cache_stats();
            let (ckpt_read_bytes,ckpt_read_calls)=c.io_stats();
            let (vmrss_kib,vmhwm_kib)=read_proc_status_kib();
            let mut report=serde_json::json!({"exec_mode":exec_mode,"input_kind":input_kind,"encoder_label":encoder,"context_tokens":context.len()/5120,"lat_side":lat_side,"steps":calls,"grid":grid,"video":out.video,"init_s":init_s,"sampling_s":sampling_s,"refine_s":refine_s,"blocks_s":blocks_s,"head_s":head_s,"packed_projections":packed_projections,"launches":launches,"weight_upload_bytes":weight_upload_bytes,"peak_device_bytes":peak_device_bytes,"vram_cache_hits":vram_hits,"host_cache_hits":host_hits,"cache_misses":misses,"vram_cached_bytes":vram_bytes,"host_cached_bytes":host_bytes,"dense_cached_bytes":dense_cached_bytes,"dense_cached_entries":dense_cached_entries,"ckpt_read_bytes":ckpt_read_bytes,"ckpt_read_calls":ckpt_read_calls,"host_vmrss_kib":vmrss_kib,"host_vmhwm_kib":vmhwm_kib});
            if let (Some(vp),Some(pp))=(vae_path,out_ppm){
                cuda.clear_caches()?;
                let vo_start=std::time::Instant::now();
                let mut vc=Checkpoint::open(vp,32*1024*1024)?;
                vc.set_cache_budget(512*1024*1024,64*1024*1024);
                let vae_open_s=vo_start.elapsed().as_secs_f64();
                let mean=[0.85809034,-0.96065915,1.066164,-0.50903255,-0.2727582,-1.3675414,-0.2553255,-0.26907554,-0.5376841,-0.04640973,0.66573703,0.19690128,-0.5460608,-0.4035342,-0.23683025,0.25928453,-0.30133945,0.211342,-1.1206849,0.35819334,-0.042251438,0.260483,0.22864093,0.7056032];
                let std=[1.2223774,1.2767264,1.6831775,1.7549455,1.5636216,2.1941435,0.9653138,1.0569886,0.8419489,0.7729953,1.8955938,0.94684184,0.79968095,0.449889,0.71974,0.6936293,2.961095,2.76942,3.0496185,2.1088054,3.2762263,3.1627357,2.2816813,2.6127844];
                let (mean,std)=match (vc.tensors().contains_key("latents_mean"),vc.tensors().contains_key("latents_std")){
                    (true,true)=>(vc.read_f32("latents_mean",4096)?,vc.read_f32("latents_std",4096)?),
                    (false,false)=>(mean.to_vec(),std.to_vec()),
                    _=>return Err("incomplete latent statistics".into())
                };
                let (px_w,px_h)=(lat_side*16,lat_side*16);
                let vd_start=std::time::Instant::now();
                let is_ph3_vae = vc.tensors().get("decoder.x_embedder.weight").is_some_and(|t| t.shape == [2048, 24]);
                let rgb = if is_ph3_vae {
                    rupokar_native::video_vae_cuda::decode_ph3_rgb_cuda(&mut vc, &mut cuda, &out.video, rupokar_native::picture_tiles::Spec { height: px_h, width: px_w, tile: 256, overlap: 64, budget: 256 * 1024 * 1024 })?
                } else if lat_side <= 16 {
                    rupokar_native::picture_vae::decode_tile(&mut vc, &out.video, lat_side, lat_side, &mean, &std, 128 * 1024 * 1024)?
                } else {
                    rupokar_native::picture_tiles::decode(&mut vc, &out.video, &mean, &std, rupokar_native::picture_tiles::Spec { height: px_h, width: px_w, tile: 256, overlap: 64, budget: 256 * 1024 * 1024 })?
                };
                let vae_decode_s=vd_start.elapsed().as_secs_f64();
                let mut ppm=format!("P6\n{px_w} {px_h}\n255\n").into_bytes();
                ppm.extend_from_slice(&rgb);
                std::fs::write(&pp,ppm)?;
                report["vae_open_s"]=serde_json::json!(vae_open_s);
                report["vae_decode_s"]=serde_json::json!(vae_decode_s);
                report["vae_backend"]=serde_json::json!(if is_ph3_vae { "cuda" } else { "cpu" });
                report["width"]=serde_json::json!(px_w);
                report["height"]=serde_json::json!(px_h);
                report["rgb_bytes"]=serde_json::json!(rgb.len());
                report["ppm_output"]=serde_json::json!(pp);
                report["vae_peak_device_bytes"]=serde_json::json!(cuda.peak_device_bytes);
                let (rss,hwm)=read_proc_status_kib();
                report["host_vmrss_kib"]=serde_json::json!(rss);
                report["host_vmhwm_kib"]=serde_json::json!(hwm);
            }
            let text=serde_json::to_string(&report)?;
            if let Some(jp)=out_json{std::fs::write(&jp,&text)?;}
            println!("{text}");
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        Some("h3-cuda-video-vae-probe") => {
            let mode = args.next().ok_or("mode (ph3|video) required")?;
            let path = args.next().ok_or("vae checkpoint required")?;
            let lat_path = args.next().ok_or("latent f32le required")?;
            let out_path = args.next().ok_or("output rgb/ppm path required")?;
            let t = args.next().ok_or("lat_t required")?.parse::<usize>()?;
            let lh = args.next().ok_or("lat_h required")?.parse::<usize>()?;
            let lw = args.next().ok_or("lat_w required")?.parse::<usize>()?;
            let vram_mib = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(4096);
            let runs = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(1);
            if !matches!(mode.as_str(), "ph3" | "video") || t == 0 || lh == 0 || lw == 0 || runs == 0 || args.next().is_some() {
                return Err("usage: h3-cuda-video-vae-probe <ph3|video> <vae_ckpt> <latent_f32le> <out_rgb_or_ppm> <t> <lat_h> <lat_w> [vram_mib=4096] [runs=1]".into());
            }
            let raw = std::fs::read(&lat_path)?;
            if raw.len() != t * lh * lw * 24 * 4 {
                return Err(format!("latent size mismatch: {} vs expected {}", raw.len(), t * lh * lw * 24 * 4).into());
            }
            let latent: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let init_t = std::time::Instant::now();
            let mut cuda = rupokar_native::cuda::Cuda::with_cache(std::path::Path::new("."), 64 * 1024 * 1024, vram_mib * 1024 * 1024, 0)?;
            cuda.set_fast_attention(true);
            let mut c = Checkpoint::open(path, 32 * 1024 * 1024)?;
            c.set_cache_budget(512 * 1024 * 1024, 64 * 1024 * 1024);
            let open_s = init_t.elapsed().as_secs_f64();
            c.reset_io_stats();
            let (px_h, px_w) = (lh * 16, lw * 16);
            let mut run_times = Vec::with_capacity(runs);
            let mut frames = 1usize;
            let mut rgb_last = Vec::new();
            for _ in 0..runs {
                let ts = std::time::Instant::now();
                let (f_count, rgb) = if mode == "ph3" {
                    if t != 1 { return Err("ph3 requires lat_t == 1".into()); }
                    (1, rupokar_native::video_vae_cuda::decode_ph3_rgb_cuda(&mut c, &mut cuda, &latent, rupokar_native::picture_tiles::Spec { height: px_h, width: px_w, tile: 256, overlap: 64, budget: 256 * 1024 * 1024 })?)
                } else {
                    rupokar_native::video_vae_cuda::decode_video_rgb_cuda(
                        &mut c,
                        &mut cuda,
                        &latent,
                        rupokar_native::video_vae::VideoSpec { source: [t, lh, lw], tile: 256, overlap: 64, budget: 256 * 1024 * 1024 },
                    )?
                };
                run_times.push(ts.elapsed().as_secs_f64());
                frames = f_count;
                rgb_last = rgb;
            }
            if out_path.ends_with(".ppm") {
                if frames != 1 { return Err("ppm output requires 1 frame".into()); }
                let mut ppm = format!("P6\n{px_w} {px_h}\n255\n").into_bytes();
                ppm.extend_from_slice(&rgb_last);
                std::fs::write(&out_path, ppm)?;
            } else {
                std::fs::write(&out_path, &rgb_last)?;
            }
            let (ckpt_read_bytes, ckpt_read_calls) = c.io_stats();
            println!("{}", serde_json::json!({
                "mode": mode, "frames": frames, "width": px_w, "height": px_h, "rgb_bytes": rgb_last.len(),
                "open_s": open_s, "run_times_s": run_times,
                "peak_device_bytes": cuda.peak_device_bytes, "vram_cache_hits": cuda.vram_cache_hits,
                "cache_misses": cuda.cache_misses, "launches": cuda.launches,
                "ckpt_read_bytes": ckpt_read_bytes, "ckpt_read_calls": ckpt_read_calls
            }));
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        Some("text-encode-prompt-cuda") => {
            let ckpt_path = args.next().ok_or("text encoder checkpoint required")?;
            let tok_path = args.next().ok_or("tokenizer.json required")?;
            let prompt = args.next().ok_or("prompt string required")?;
            let out_path = args.next().ok_or("output conditioning safetensors required")?;
            let vram_mib = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(4096);
            let budget_mib = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(128);
            if budget_mib < 32 || args.next().is_some() {
                return Err("usage: text-encode-prompt-cuda <checkpoint> <tokenizer.json> <prompt> <out.safetensors> [vram_mib=4096] [budget_mib>=32]".into());
            }
            let t0 = std::time::Instant::now();
            let tok = rupokar_native::tokenizer::BpeTokenizer::load(&tok_path)?;
            let ids = tok.encode(&prompt);
            let tokenize_s = t0.elapsed().as_secs_f64();
            let mut cuda = rupokar_native::cuda::Cuda::with_cache(
                std::path::Path::new("."),
                256 * 1024 * 1024,
                vram_mib * 1024 * 1024,
                0,
            )?;
            let mut c = Checkpoint::open(ckpt_path, 32 * 1024 * 1024)?;
            c.reset_io_stats();
            let now = std::time::Instant::now();
            let ctx = rupokar_native::text_encoder::encode_ph3_tokens_with_backend(
                &mut c,
                &ids,
                budget_mib * (1 << 20),
                Some(&mut cuda),
                |l| {
                    if l % 9 == 0 {
                        eprintln!("TE CUDA LAYER {l}/36");
                    }
                },
            )?;
            let tokens = rupokar_native::text_encoder::write_comfy_text_conditioning(&ctx, &out_path)?;
            let encode_s = now.elapsed().as_secs_f64();
            let (io_bytes, io_calls) = c.io_stats();
            println!(
                "{}",
                serde_json::json!({
                    "tokens": tokens,
                    "token_ids": ids,
                    "dim": 5120,
                    "tokenize_s": tokenize_s,
                    "encode_s": encode_s,
                    "io_bytes": io_bytes,
                    "io_calls": io_calls,
                    "peak_device_bytes": cuda.peak_device_bytes,
                    "launches": cuda.launches,
                    "output": out_path
                })
            );
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        Some("h3-cuda-generate-av") => {
            let tok_path = args.next().ok_or("tokenizer.json required")?;
            let te_ckpt = args.next().ok_or("text encoder checkpoint required")?;
            let prompt = args.next().ok_or("prompt string required")?;
            let dit_ckpt = args.next().ok_or("dit checkpoint required")?;
            let steps = args.next().ok_or("steps required")?.parse::<usize>()?;
            let out_json = args.next().ok_or("out_json required")?;
            let video_vae_ckpt = args.next().ok_or("video_vae_ckpt required")?;
            let out_rgb24 = args.next().ok_or("out_rgb24 required")?;
            let audio_vae_ckpt = args.next().ok_or("audio_vae_ckpt required")?;
            let out_wav = args.next().ok_or("out_wav required")?;
            let vram_mib = args.next().ok_or("vram_mib required")?.parse::<usize>()?;
            let host_mib = args.next().ok_or("host_mib required")?.parse::<usize>()?;
            let dense_mib = args.next().ok_or("dense_mib required")?.parse::<usize>()?;
            let lat_t = args.next().ok_or("lat_t required")?.parse::<usize>()?;
            let lat_h = args.next().ok_or("lat_h required")?.parse::<usize>()?;
            let lat_w = args.next().ok_or("lat_w required")?.parse::<usize>()?;
            let audio_frames = args.next().ok_or("audio_frames required")?.parse::<usize>()?;
            let usage = "usage: h3-cuda-generate-av <tokenizer.json> <text_encoder_ckpt> <prompt> <dit_ckpt> <steps> <out_json> <video_vae_ckpt> <out_rgb24> <audio_vae_ckpt> <out_wav> <vram_mib> <host_mib> <dense_mib> <lat_t> <lat_h> <lat_w> <audio_frames> [seed=42] [v_shift=12.0] [a_shift=3.0] [--ref-image <ppm>] [--first-frame <ppm>] [--last-frame <ppm>] [--uniform-schedule] [--teacache <thresh>]";
            let rest: Vec<String> = args.collect();
            let mut opt = Vec::new();
            let mut ref_path = None;
            let mut first_frame_path = None;
            let mut last_frame_path = None;
            let mut uniform_schedule = false;
            let mut teacache_thresh: Option<f64> = None;
            let mut tail = rest.into_iter();
            while let Some(arg) = tail.next() {
                match arg.as_str() {
                    "--ref-image" if ref_path.is_none() => ref_path = Some(tail.next().ok_or(usage)?),
                    "--first-frame" if first_frame_path.is_none() => first_frame_path = Some(tail.next().ok_or(usage)?),
                    "--last-frame" if last_frame_path.is_none() => last_frame_path = Some(tail.next().ok_or(usage)?),
                    "--uniform-schedule" if !uniform_schedule => uniform_schedule = true,
                    "--teacache" if teacache_thresh.is_none() => {
                        teacache_thresh = Some(tail.next().ok_or(usage)?.parse::<f64>()?)
                    }
                    _ if !arg.starts_with("--")
                        && ref_path.is_none()
                        && first_frame_path.is_none()
                        && last_frame_path.is_none()
                        && !uniform_schedule
                        && teacache_thresh.is_none()
                        && opt.len() < 3 =>
                    {
                        opt.push(arg)
                    }
                    _ => return Err(usage.into()),
                }
            }
            let seed = opt.first().map(|v| v.parse::<u64>()).transpose()?.unwrap_or(42);
            let v_shift = opt.get(1).map(|v| v.parse::<f32>()).transpose()?.unwrap_or(12.0);
            let a_shift = opt.get(2).map(|v| v.parse::<f32>()).transpose()?.unwrap_or(3.0);
            if !(1..=32).contains(&steps)
                || lat_t == 0
                || lat_h == 0
                || lat_w == 0
                || !lat_h.is_multiple_of(2)
                || !lat_w.is_multiple_of(2)
                || audio_frames == 0
            {
                return Err(usage.into());
            }
            let total_start = std::time::Instant::now();
            let is_molmo_gguf = te_ckpt.to_ascii_lowercase().ends_with(".gguf");
            let effective_prompt = resolve_prompt_arg(&prompt, is_molmo_gguf, ref_path.is_some())?;
            let t0 = std::time::Instant::now();
            let tok = rupokar_native::tokenizer::BpeTokenizer::load(&tok_path)?;
            let ids = tok.encode(&effective_prompt);
            let tokenize_s = t0.elapsed().as_secs_f64();

            let cuda_init_start = std::time::Instant::now();
            let mut cuda = rupokar_native::cuda::Cuda::with_cache(
                std::path::Path::new("."),
                768 * 1024 * 1024,
                vram_mib * 1024 * 1024,
                host_mib * 1024 * 1024,
            )?;
            cuda.set_fast_attention(true);
            let cuda_init_s = cuda_init_start.elapsed().as_secs_f64();

            let te_start = std::time::Instant::now();
            let context = if is_molmo_gguf {
                let mut g = rupokar_native::gguf::Gguf::open(&te_ckpt, 32 * 1024 * 1024)?;
                rupokar_native::text_encoder::encode_molmo2_gguf(&mut g, &ids, 256 * 1024 * 1024, |_| {})?
            } else {
                let mut tc = Checkpoint::open(te_ckpt, 32 * 1024 * 1024)?;
                rupokar_native::text_encoder::encode_ph3_tokens_with_backend(
                    &mut tc,
                    &ids,
                    128 * 1024 * 1024,
                    Some(&mut cuda),
                    |_| {},
                )?
            };
            let text_encode_s = te_start.elapsed().as_secs_f64();
            let te_peak_device_bytes = rupokar_native::cuda::Cuda::device_buffer_stats().1;
            cuda.clear_caches()?;
            cuda.reset_stats();
            cuda.peak_device_bytes = 0;
            rupokar_native::cuda::Cuda::reset_device_buffer_peak();

            let refs = encode_conditioning_refs(
                &video_vae_ckpt,
                lat_t,
                lat_h,
                lat_w,
                first_frame_path.as_deref(),
                last_frame_path.as_deref(),
                ref_path.as_deref(),
            )?;

            let mut report = run_cuda_av_pipeline(
                &mut cuda,
                &CudaAvJob {
                    dit_ckpt: &dit_ckpt,
                    video_vae_ckpt: &video_vae_ckpt,
                    audio_vae_ckpt: &audio_vae_ckpt,
                    out_rgb24: &out_rgb24,
                    out_wav: &out_wav,
                    context: &context,
                    refs: &refs,
                    steps,
                    dense_mib,
                    lat_t,
                    lat_h,
                    lat_w,
                    audio_frames,
                    seed,
                    v_shift,
                    a_shift,
                    uniform_schedule,
                    teacache_thresh,
                    init_s: cuda_init_s,
                },
            )?;
            if let Some(obj) = report.as_object_mut() {
                obj.insert("prompt".into(), serde_json::json!(prompt));
                obj.insert("token_ids".into(), serde_json::json!(ids));
                obj.insert("tokenize_s".into(), serde_json::json!(tokenize_s));
                obj.insert("text_encode_s".into(), serde_json::json!(text_encode_s));
                obj.insert("te_peak_device_bytes".into(), serde_json::json!(te_peak_device_bytes));
                obj.insert("total_s".into(), serde_json::json!(total_start.elapsed().as_secs_f64()));
            }
            std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
            println!("{report}");
        }
        #[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
        Some("h3-cuda-av-sample-probe") => {
            let path = args.next().ok_or("dit checkpoint required")?;
            let steps = args.next().ok_or("steps required")?.parse::<usize>()?;
            let kernels = args.next().ok_or("kernel dir required")?;
            let out_json = args.next().ok_or("out_json required")?;
            let video_vae_path = args.next().ok_or("video_vae_ckpt required")?;
            let out_rgb24 = args.next().ok_or("out_rgb24 required")?;
            let audio_vae_path = args.next().ok_or("audio_vae_ckpt required")?;
            let out_wav = args.next().ok_or("out_wav required")?;
            let vram_mib = args.next().ok_or("vram_mib required")?.parse::<usize>()?;
            let host_mib = args.next().ok_or("host_mib required")?.parse::<usize>()?;
            let dense_mib = args.next().ok_or("dense_mib required")?.parse::<usize>()?;
            let lat_t = args.next().ok_or("lat_t required")?.parse::<usize>()?;
            let lat_h = args.next().ok_or("lat_h required")?.parse::<usize>()?;
            let lat_w = args.next().ok_or("lat_w required")?.parse::<usize>()?;
            let audio_frames = args.next().ok_or("audio_frames required")?.parse::<usize>()?;
            let cond_path = args.next().ok_or("cond_safetensors required")?;
            let seed = args.next().map(|v| v.parse::<u64>()).transpose()?.unwrap_or(42);
            let v_shift = args.next().map(|v| v.parse::<f32>()).transpose()?.unwrap_or(12.0);
            let a_shift = args.next().map(|v| v.parse::<f32>()).transpose()?.unwrap_or(3.0);
            if !(1..=32).contains(&steps)
                || lat_t == 0
                || lat_h == 0
                || lat_w == 0
                || !lat_h.is_multiple_of(2)
                || !lat_w.is_multiple_of(2)
                || audio_frames == 0
                || args.next().is_some()
            {
                return Err("usage: h3-cuda-av-sample-probe <dit_ckpt> <steps> <kernels> <out_json> <video_vae_ckpt> <out_rgb24> <audio_vae_ckpt> <out_wav> <vram_mib> <host_mib> <dense_mib> <lat_t> <lat_h> <lat_w> <audio_frames> <cond_safetensors> [seed=42] [v_shift=12.0] [a_shift=3.0]".into());
            }
            let init_start = std::time::Instant::now();
            let context = rupokar_native::image_input::load_comfy_text(&cond_path, 2)?;
            let mut cuda = rupokar_native::cuda::Cuda::with_cache(
                std::path::Path::new(&kernels),
                768 * 1024 * 1024,
                vram_mib * 1024 * 1024,
                host_mib * 1024 * 1024,
            )?;
            cuda.set_fast_attention(true);
            let init_s = init_start.elapsed().as_secs_f64();
            let report = run_cuda_av_pipeline(
                &mut cuda,
                &CudaAvJob {
                    dit_ckpt: &path,
                    video_vae_ckpt: &video_vae_path,
                    audio_vae_ckpt: &audio_vae_path,
                    out_rgb24: &out_rgb24,
                    out_wav: &out_wav,
                    context: &context,
                    refs: &[],
                    steps,
                    dense_mib,
                    lat_t,
                    lat_h,
                    lat_w,
                    audio_frames,
                    seed,
                    v_shift,
                    a_shift,
                    uniform_schedule: false,
                    teacache_thresh: None,
                    init_s,
                },
            )?;
            std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
            println!("{report}");
        }
        Some("h3-image-input-pack")=>{
            let cond=args.next().ok_or("ComfyUI conditioning file required")?;
            let latent=args.next().ok_or("little-endian F32 latent file required")?;
            let side=args.next().ok_or("latent side required")?.parse::<usize>()?;
            let encoder=args.next().ok_or("encoder label required")?;
            let out=args.next().ok_or("output file required")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let n=rupokar_native::image_input::pack_comfy_text(cond,latent,side,&encoder,&out)?;
            println!("{}",serde_json::json!({"context_tokens":n,"side":side,"output":out,"encoder_label":encoder}));
        }
        Some("h3-image-input-check")=>{
            let path=args.next().ok_or("input file required")?;
            let side=args.next().ok_or("latent side required")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let i=rupokar_native::image_input::load(path,side)?;
            println!("{}",serde_json::json!({"schema":rupokar_native::image_input::SCHEMA,"context_tokens":i.context.len()/5120,"latent_values":i.latent.len(),"side":i.side,"encoder_label":i.encoder}));
        }
        Some("h3-block-probe")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let layer=args.next().ok_or("layer required")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let g=rupokar_native::h3_block::Geometry::h3();
            let mut a:Vec<f32>=(0..2*g.hidden).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let mut b=a.clone();
            let angles:Vec<f32>=(0..96).map(|i|((i*11%31)as f32-15.)/32.).collect();
            let mut arena=rupokar_native::h3_block::Arena::new(g,2,1024*1024).map_err(|e|format!("{e:?}"))?;
            rupokar_native::h3_checkpoint::forward(&mut c,&mut a,&mut arena,rupokar_native::h3_checkpoint::Request{layer,times:&[0.25,0.75],rows:&[0,4],angles:&angles,budget:16*1024*1024,batched:true})?;
            rupokar_native::h3_checkpoint::forward(&mut c,&mut b,&mut arena,rupokar_native::h3_checkpoint::Request{layer,times:&[0.25,0.75],rows:&[0,4],angles:&angles,budget:16*1024*1024,batched:false})?;
            if a!=b{return Err("batch reference mismatch".into());}
            println!("{}",serde_json::json!({"outputs":a.len(),"exact_batch_vs_single":a.len(),"values":a,"scratch_bytes":arena.bytes()}));
        }
        #[cfg(all(feature="cuda",target_os="linux"))]
        Some("h3-cuda-trace-compare")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let blocks=args.next().ok_or("blocks required")?.parse::<usize>()?;
            if !(1..=50).contains(&blocks)||args.next().is_some(){return Err("blocks 1..50 required".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            c.set_cache_budget(1024*1024*1024,512*1024*1024);
            let mut cuda=rupokar_native::cuda::Cuda::with_cache(std::path::Path::new("."),512*1024*1024,11264*1024*1024,3072*1024*1024)?;
            let context:Vec<f32>=(0..5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let video:Vec<f32>=(0..96).map(|i|((i*19%127)as f32-63.)/64.).collect();
            let af=usize::from(c.tensors().contains_key("audio_patch_proj.weight"));
            let audio:Vec<f32>=(0..af*64).map(|i|((i*13%127)as f32-63.)/64.).collect();
            let input=||rupokar_native::h3_denoiser::Input{context:&context,pre_refined:None,video:&video,video_shape:[24,1,2,2],audio:&audio,audio_frames:af,video_t:0.25,audio_t:0.5,head:0,next_sigma:None,max_blocks:blocks,refs:&[],ref_seed:42};
            let mut snapshots=Vec::with_capacity(blocks+1);
            let gpu=rupokar_native::h3_cuda::forward_observed(&mut c,input(),&mut cuda,|_|{},Some(&mut |_,x|snapshots.push(x.to_vec())))?;
            let mut trace=Vec::with_capacity(blocks+1);
            let reference=rupokar_native::h3_denoiser::forward_observed(&mut c,input(),Some(&mut cuda),128*1024*1024,|_|{},Some(&mut |layer,x|{
                let y=&snapshots[layer];
                let e=x.iter().zip(y).map(|(&a,&b)|(f64::from(a)-f64::from(b)).powi(2)).sum::<f64>();
                let z=x.iter().map(|&a|f64::from(a).powi(2)).sum::<f64>();
                let rel=(e/z.max(1e-300)).sqrt();
                let max=x.iter().zip(y).map(|(&a,&b)|(a-b).abs()).fold(0f32,f32::max);
                let j=serde_json::json!({"layer":layer,"relative_l2":rel,"max_abs":max,"count":x.len()});
                eprintln!("{}",j);trace.push(j);
            }))?;
            let a:Vec<_>=reference.video.iter().chain(&reference.audio).copied().collect();
            let b:Vec<_>=gpu.video.iter().chain(&gpu.audio).copied().collect();
            let e=a.iter().zip(&b).map(|(&a,&b)|(f64::from(a)-f64::from(b)).powi(2)).sum::<f64>();
            let z=a.iter().map(|&a|f64::from(a).powi(2)).sum::<f64>();
            println!("{}",serde_json::json!({"trace":trace,"output_relative_l2":(e/z.max(1e-300)).sqrt(),"output_count":a.len()}));
        }
        #[cfg(all(feature="cuda",target_os="linux"))]
        Some("h3-cuda-bench-probe")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let blocks=args.next().ok_or("blocks required")?.parse::<usize>()?;
            let head=args.next().ok_or("head required")?.parse::<usize>()?;
            let lat_spec=args.next().ok_or("latent side required")?;
            let lat_sides:Vec<usize>=lat_spec.split(',').map(|s|s.parse::<usize>()).collect::<Result<Vec<_>,_>>()?;
            let trials=args.next().ok_or("trials required")?.parse::<usize>()?;
            let vram_mib=args.next().ok_or("vram_mib required")?.parse::<usize>()?;
            let host_mib=args.next().ok_or("host_mib required")?.parse::<usize>()?;
            let dense_mib=args.next().ok_or("dense_mib required")?.parse::<usize>()?;
            let mode=args.next().unwrap_or_else(||"bench".to_string());
            if trials==0||lat_sides.is_empty()||lat_sides.iter().any(|&s|s==0||!s.is_multiple_of(2))||!matches!(mode.as_str(),"bench"|"compare"|"no-audio"|"full-gpu"|"full-gpu-no-audio"|"full-gpu-compare")||args.next().is_some(){
                return Err("usage: h3-cuda-bench-probe <checkpoint> <blocks> <head> <lat_side[,...]> <trials> <vram_mib> <host_mib> <dense_mib> [bench|compare|no-audio|full-gpu|full-gpu-no-audio|full-gpu-compare]".into());
            }
            let full_gpu=mode.starts_with("full-gpu");
            let max_lat=*lat_sides.iter().max().unwrap_or(&2);
            let staging_mib=if max_lat>32{768}else{512};
            let init_start=std::time::Instant::now();
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let max_single=(dense_mib.max(128)/2)*1024*1024;
            c.set_cache_budget(dense_mib*1024*1024,max_single);
            let has_audio=c.tensors().contains_key("audio_patch_proj.weight");
            let context:Vec<f32>=(0..5120).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let mut cuda=rupokar_native::cuda::Cuda::with_cache(std::path::Path::new("."),staging_mib*1024*1024,vram_mib*1024*1024,host_mib*1024*1024)?;
            let init_s=init_start.elapsed().as_secs_f64();
            let packed_budget=128*1024*1024;
            let mut size_reports=Vec::with_capacity(lat_sides.len());
            let mut single_payload=None;
            let mut comparison_failed=false;
            for &lat_side in &lat_sides{
                let video_shape=[24,1,lat_side,lat_side];
                let video_len:usize=video_shape.iter().product();
                let video:Vec<f32>=(0..video_len).map(|i|((i*19%127)as f32-63.)/64.).collect();
                let audio_frames=if mode!="no-audio"&&mode!="full-gpu-no-audio"&&lat_side==2{usize::from(has_audio)}else{0};
                let audio:Vec<f32>=(0..audio_frames*64).map(|i|((i*13%127)as f32-63.)/64.).collect();
                let make_input=||rupokar_native::h3_denoiser::Input{context:&context,pre_refined:None,video:&video,video_shape,audio:&audio,audio_frames,video_t:0.25,audio_t:0.5,head,next_sigma:None,max_blocks:blocks,refs:&[],ref_seed:42};
                let mut trial_stats=Vec::with_capacity(trials);
                let mut first_out=None;
                let mut last_out=None;
                for idx in 0..trials{
                    cuda.reset_stats();
                    c.reset_io_stats();
                    let t=std::time::Instant::now();
                    let o=if full_gpu{
                        rupokar_native::h3_cuda::forward(&mut c,make_input(),&mut cuda,|layer|{if layer%10==0{eprintln!("GPU BLOCK {layer}");}})?
                    }else{
                        rupokar_native::h3_denoiser::forward_with_backend(&mut c,make_input(),Some(&mut cuda),packed_budget,|layer|{if layer%10==0{eprintln!("GPU BLOCK {layer}");}})?
                    };
                    let total_s=t.elapsed().as_secs_f64();
                    let (dc_bytes,dc_entries)=c.cache_stats();
                    let (io_bytes,io_calls)=c.io_stats();
                    trial_stats.push(serde_json::json!({"trial":idx,"refine_s":o.timing.refine_s,"blocks_s":o.timing.blocks_s,"head_s":o.timing.head_s,"total_s":total_s,"packed_projections":o.timing.packed_projections,"launches":cuda.launches,"weight_upload_bytes":cuda.uploaded_weight_bytes,"vram_cache_hits":cuda.vram_cache_hits,"host_cache_hits":cuda.host_cache_hits,"cache_misses":cuda.cache_misses,"vram_cached_bytes":cuda.vram_cached_bytes(),"host_cached_bytes":cuda.host_cached_bytes(),"dense_cached_bytes":dc_bytes,"dense_cached_entries":dc_entries,"ckpt_read_bytes":io_bytes,"ckpt_read_calls":io_calls,"peak_device_bytes":cuda.peak_device_bytes}));
                    if first_out.is_none(){first_out=Some(o);}else{last_out=Some(o);}
                }
                let reference=first_out.as_ref().unwrap();
                let active=last_out.as_ref().unwrap_or(reference);
                if reference.video!=active.video||reference.audio!=active.audio{return Err("warm vs cold CUDA cache mismatch".into());}
                let mut compare_info=serde_json::Value::Null;
                if mode=="compare"||mode=="full-gpu-compare"{
                    let ct=std::time::Instant::now();
                    let ref_o=if mode=="full-gpu-compare"{
                        rupokar_native::h3_denoiser::forward_with_backend(&mut c,make_input(),Some(&mut cuda),packed_budget,|layer|{if layer%10==0{eprintln!("REF BLOCK {layer}");}})?
                    }else{
                        rupokar_native::h3_denoiser::forward_with_backend(&mut c,make_input(),None,packed_budget,|layer|{if layer%10==0{eprintln!("CPU BLOCK {layer}");}})?
                    };
                    let ref_s=ct.elapsed().as_secs_f64();
                    let metrics=rupokar_native::qualification::compare(&[(&ref_o.video,&active.video),(&ref_o.audio,&active.audio)]).map_err(|e|format!("invalid numerical comparison: {e:?}"))?;
                    let accepted=metrics.accepted(mode=="compare",1e-3);
                    comparison_failed|=!accepted;
                    compare_info=serde_json::json!({"ref_s":ref_s,"total_outputs":metrics.count,"exact":metrics.exact,"max_abs_err":metrics.max_abs,"rel_l2":metrics.relative_l2,"cosine_sim":metrics.cosine,"accepted":accepted});

                }
                let entry=serde_json::json!({"lat_side":lat_side,"tokens":active.tokens,"scratch_bytes":active.scratch_bytes,"trials":trial_stats,"compare":compare_info});
                if lat_sides.len()==1{single_payload=Some((active.blocks,active.complete,active.tokens,active.scratch_bytes,active.video.clone(),active.audio.clone(),trial_stats,compare_info));}
                size_reports.push(entry);
            }
            let (vmrss_kib,vmhwm_kib)=read_proc_status_kib();
            if let Some((b,complete,tokens,scratch_bytes,video,audio,trial_stats,compare_info))=single_payload{
                println!("{}",serde_json::json!({"mode":mode,"blocks":b,"complete":complete,"tokens":tokens,"lat_side":lat_sides[0],"scratch_bytes":scratch_bytes,"init_s":init_s,"vram_cached_bytes":cuda.vram_cached_bytes(),"host_cached_bytes":cuda.host_cached_bytes(),"peak_device_bytes":cuda.peak_device_bytes,"host_vmrss_kib":vmrss_kib,"host_vmhwm_kib":vmhwm_kib,"trials":trial_stats,"compare":compare_info,"video":video,"audio":audio}));
            }else{
                println!("{}",serde_json::json!({"mode":mode,"blocks":blocks,"init_s":init_s,"vram_cached_bytes":cuda.vram_cached_bytes(),"host_cached_bytes":cuda.host_cached_bytes(),"peak_device_bytes":cuda.peak_device_bytes,"host_vmrss_kib":vmrss_kib,"host_vmhwm_kib":vmhwm_kib,"sizes":size_reports}));
            }
            if comparison_failed{return Err("numerical acceptance failed; full metrics emitted".into());}
        }
        Some("emit-packed-gpu") => {
            let target=args.next().ok_or("missing target")?;
            let bits=args.next().ok_or("missing bits")?.parse::<u32>()?;
            let group=args.next().ok_or("missing group")?.parse::<u32>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            match target.as_str(){
              "ptx"=>print!("{}",rupokar_native::packed_gpu::ptx(bits,group)?),
              "ptx-batch"=>print!("{}",rupokar_native::packed_gpu::ptx_batch(bits,group)?),
              "ptx-batch16"=>print!("{}",rupokar_native::packed_gpu::ptx_batch16(bits,group)?),
              "spirv"=>print!("{}",rupokar_native::packed_gpu::spirv(bits,group)?),
              _=>return Err("expected ptx, ptx-batch, ptx-batch16 or spirv".into())
            }
        }
        Some("emit-gpu") => {
            match args.next().as_deref(){
                Some("ptx")=>print!("{}",rupokar_native::gpu::PTX),
                Some("cuda-ops")=>print!("{}",rupokar_native::cuda_ops::ptx()),
                Some("spirv")=>print!("{}",rupokar_native::gpu::spirv_assembly()),
                _=>return Err("expected ptx, cuda-ops or spirv".into())
            }
            if args.next().is_some(){return Err("unexpected argument".into());}
        }
        Some("w8-batch-compare")=>{
            let path=args.next().ok_or("checkpoint required")?;
            let prefix=args.next().ok_or("prefix required")?;
            let tokens=args.next().ok_or("token count required")?.parse::<usize>()?;
            if !(1..=16).contains(&tokens)||args.next().is_some(){return Err("tokens 1..16 required".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let l=rupokar_native::w8::inspect(&mut c,&prefix)?;
            let bias=if c.tensors().contains_key(&format!("{prefix}.bias")){Some(c.read_f32(&format!("{prefix}.bias"),1024*1024)?)}else{None};
            let x:Vec<f32>=(0..tokens*l.cols).map(|i|((i*37%127)as f32-63.)/64.).collect();
            let mut a=vec![0.;tokens*l.rows];let mut b=a.clone();
            c.reset_io_stats();let t=std::time::Instant::now();
            rupokar_native::w8::batch_into(&mut c,&prefix,&x,&mut a,bias.as_deref(),16*1024*1024)?;
            let batch_s=t.elapsed().as_secs_f64();let batch_io=c.io_stats();
            c.reset_io_stats();let t=std::time::Instant::now();
            rupokar_native::w8::batch_scalar_reference(&mut c,&prefix,&x,&mut b,bias.as_deref(),16*1024*1024)?;
            let scalar_s=t.elapsed().as_secs_f64();let scalar_io=c.io_stats();
            if a!=b{return Err("W8 batch reference mismatch".into());}
            let mut single=vec![0.;tokens*l.rows];c.reset_io_stats();
            let t=std::time::Instant::now();
            for (i,row) in x.chunks_exact(l.cols).enumerate(){
                let mut r=rupokar_native::w8::project(&mut c,&prefix,row,l.rows,16*1024*1024)?;
                if let Some(bb)=&bias{for (v,b) in r.iter_mut().zip(bb){*v+=b;}}
                single[i*l.rows..(i+1)*l.rows].copy_from_slice(&r);
            }
            let single_s=t.elapsed().as_secs_f64();let single_io=c.io_stats();
            if a!=single{return Err("W8 batch vs single mismatch".into());}
            println!("{}",serde_json::json!({"prefix":prefix,"rows":l.rows,"cols":l.cols,"tokens":tokens,"exact":a.len(),"bias":bias.is_some(),"batch_s":batch_s,"scalar_s":scalar_s,"single_s":single_s,"batch_io":batch_io,"scalar_io":scalar_io,"single_io":single_io}));
        }
        Some("w8-probe") => {
            let path=args.next().ok_or("missing checkpoint")?;
            let name=args.next().ok_or("missing prefix")?;
            let count=args.next().ok_or("missing rows")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let k=c.tensors().get(&format!("{name}.weight")).ok_or("missing tensor")?.shape.get(1).copied().ok_or("invalid rank")?;
            if k>131072{return Err("probe width limit".into());}
            let x:Vec<f32>=(0..k).map(|i|((i*37%127)as f32-63.0)/64.0).collect();
            let y=rupokar_native::w8::project(&mut c,&name,&x,count,2*1024*1024)?;
            println!("{}",serde_json::json!({"cols":k,"values":y}));
        }
        Some("gguf-probe") => {
            let path=args.next().ok_or("missing checkpoint")?;
            let name=args.next().ok_or("missing tensor")?;
            let count=args.next().ok_or("missing rows")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut g=rupokar_native::gguf::Gguf::open(path,64*1024*1024)?;
            let t=g.tensors.get(&name).ok_or("missing tensor")?;
            let k=usize::try_from(t.shape[0])?;
            if k>131072{return Err("probe width limit".into());}
            let kind=t.kind;
            let x:Vec<f32>=(0..k).map(|i|((i*37%127)as f32-63.0)/64.0).collect();
            let y=rupokar_native::ggquant::project(&mut g,&name,&x,0,count,2*1024*1024)?;
            println!("{}",serde_json::json!({"kind":kind,"cols":k,"values":y}));
        }
        Some("inspect-gguf") => {
            let path=args.next().ok_or("missing GGUF path")?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let g=rupokar_native::gguf::Gguf::open(path,64*1024*1024)?;
            let mut histogram=std::collections::BTreeMap::<u32,usize>::new();
            let mut bytes=0u64;
            for t in g.tensors.values(){*histogram.entry(t.kind).or_default()+=1;bytes=bytes.checked_add(t.bytes).ok_or("overflow")?;}
            println!("{}",serde_json::json!({"version":g.version,"alignment":g.alignment,"data_start":g.data_start,"tensors":g.tensors.len(),"data_bytes":bytes,"types":histogram,"qualified_for_generation":false}));
        }
        Some("inspect") => {
            let path = args.next().ok_or("missing checkpoint path")?;
            if args.next().is_some() {
                return Err("unexpected argument".into());
            }
            let c = Checkpoint::open(path, 32 * 1024 * 1024)?;
            let mut dtypes = std::collections::BTreeMap::<&str, usize>::new();
            let mut bytes = 0u64;
            for t in c.tensors().values() {
                *dtypes.entry(&t.dtype).or_default() += 1;
                bytes = bytes.checked_add(t.bytes()).ok_or("total overflow")?;
            }
            println!(
                "{}",
                serde_json::json!({"tensors":c.tensors().len(),"data_bytes":bytes,"dtypes":dtypes,"qualified_for_generation":false})
            );
        }
        Some("tensor") => {
            let path = args.next().ok_or("missing checkpoint path")?;
            let name = args.next().ok_or("missing tensor name")?;
            if args.next().is_some() {
                return Err("unexpected argument".into());
            }
            let mut c = Checkpoint::open(path, 32 * 1024 * 1024)?;
            let info = c.tensors().get(&name).ok_or("missing tensor")?.clone();
            let values = c.read_f32(&name, 1024 * 1024)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite tensor values".into());
            }
            println!("{}", serde_json::json!({"name":name,"shape":info.shape,"dtype":info.dtype,"values":values}));
        }
        Some("text-encode-prompt-opencl") => {
            run_opencl_text_encode(&mut args)?;
        }
        Some("opencl-probe") => {
            run_opencl_probe(&mut args)?;
        }
        Some("opencl-ops-test") => {
            if args.next().is_some() {
                return Err("usage: opencl-ops-test".into());
            }
            let mut ocl = rupokar_native::opencl::OpenCl::with_cache(128 * 1024 * 1024, 128 * 1024 * 1024, 0)?;
            let res = rupokar_native::h3_opencl::run_ops_self_test(&mut ocl)?;
            println!("{res}");
        }
        Some("h3-opencl-block-bench") => {
            run_opencl_block_bench(&mut args)?;
        }
        Some("h3-opencl-full-bench") => {
            run_opencl_full_bench(&mut args)?;
        }
        Some("video-vae-opencl-probe") => {
            run_opencl_video_vae_probe(&mut args)?;
        }
        Some("h3-packed-layout") => {
            run_packed_layout(&mut args)?;
        }
        Some("h3-ref-rows") => {
            run_ref_rows(&mut args)?;
        }
        Some("h3-opencl-generate-av") => {
            run_opencl_generate_av(&mut args)?;
        }
        Some("h3-opencl-upscale-latent") => {
            run_opencl_upscale_latent(&mut args)?;
        }
        Some(mode @ ("packed-probe" | "packed-gpu-host-probe")) => {
            let path=args.next().ok_or("missing checkpoint")?;
            let name=args.next().ok_or("missing prefix")?;
            let count=args.next().ok_or("missing row count")?.parse::<usize>()?;
            if args.next().is_some(){return Err("unexpected argument".into());}
            let mut c=Checkpoint::open(path,32*1024*1024)?;
            let p=rupokar_native::packed::PackedLinear::open(&mut c,&name)?;
            let l=p.layout;
            let x:Vec<f32>=(0..l.cols).map(|i| ((i*37%127) as f32-63.0)/64.0).collect();
            let y=if mode=="packed-gpu-host-probe"{p.qualify_gpu_host(&mut c,&x,0,count,2*1024*1024)?}else{p.forward(&mut c,&x,0,count,2*1024*1024)?};
            println!("{}",serde_json::json!({"rows":l.rows,"cols":l.cols,"bits":l.bits,"group":l.group,"values":y}));
        }
        _ => return Err("usage: rupokar-native inspect <checkpoint> | tensor <checkpoint> <name> | packed-probe <checkpoint> <prefix> <row-count>".into()),
    }
    Ok(())
}
fn gaussian_noise(len: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut out = Vec::with_capacity(len);
    while out.len() < len {
        let u1 = ((next_u64() >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        let u2 = ((next_u64() >> 11) + 1) as f64 / ((1u64 << 53) as f64);
        let r = (-2.0 * u1.ln()).sqrt();
        let (sn, cs) = (std::f64::consts::TAU * u2).sin_cos();
        out.push((r * cs) as f32);
        if out.len() < len {
            out.push((r * sn) as f32);
        }
    }
    out
}

#[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
fn read_proc_status_kib() -> (Option<u64>, Option<u64>) {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return (None, None);
    };
    let mut rss = None;
    let mut hwm = None;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            rss = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            hwm = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok());
        }
    }
    (rss, hwm)
}

fn write_wav_atomic(pcm: &[f32], out_wav: &str) -> Result<(), String> {
    use rupokar_native::audio_vae;
    use std::io::Write;
    let wav_part = format!("{out_wav}.part-{}", std::process::id());
    let res = (|| -> Result<(), String> {
        let file =
            std::fs::OpenOptions::new().write(true).create_new(true).open(&wav_part).map_err(|e| e.to_string())?;
        let mut wav_file = std::io::BufWriter::new(file);
        audio_vae::write_wav_pcm16(pcm, audio_vae::SAMPLE_RATE as u32, audio_vae::STREAMS as u16, &mut wav_file)
            .map_err(|e| e.to_string())?;
        wav_file.flush().map_err(|e| e.to_string())?;
        drop(wav_file);
        std::fs::rename(&wav_part, out_wav).map_err(|e| e.to_string())
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(&wav_part);
    }
    res
}

fn maybe_mux_mp4(
    out_rgb24: &str,
    out_wav: &str,
    px_w: usize,
    px_h: usize,
    mux_samples: usize,
) -> Result<(Option<String>, Option<f64>), Box<dyn std::error::Error>> {
    match std::env::var("RUPOKAR_OUT_MP4") {
        Ok(mp4_path) if !mp4_path.trim().is_empty() => {
            let mux_start = std::time::Instant::now();
            let mp4_part = format!("{mp4_path}.part-{}.mp4", std::process::id());
            let status = std::process::Command::new("ffmpeg")
                .args([
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    &format!("{px_w}x{px_h}"),
                    "-r",
                    "24",
                    "-i",
                    out_rgb24,
                    "-i",
                    out_wav,
                    "-af",
                    &format!("atrim=end_sample={mux_samples}"),
                    "-c:v",
                    "libx264",
                    "-crf",
                    "17",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movie_timescale",
                    "96000",
                    "-f",
                    "mp4",
                    &mp4_part,
                ])
                .status();
            match status {
                Ok(s) if s.success() => {
                    std::fs::rename(&mp4_part, &mp4_path)?;
                }
                Ok(s) => {
                    let _ = std::fs::remove_file(&mp4_part);
                    return Err(format!("ffmpeg mux exited with {s}").into());
                }
                Err(e) => {
                    let _ = std::fs::remove_file(&mp4_part);
                    return Err(e.into());
                }
            }
            Ok((Some(mp4_path), Some(mux_start.elapsed().as_secs_f64())))
        }
        _ => Ok((None, None)),
    }
}

fn resize_rgb_bilinear(rgb: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return rgb.to_vec();
    }
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let fy = ((y as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        for x in 0..dw {
            let fx = ((x as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;
            for c in 0..3 {
                let p00 = rgb[(y0 * sw + x0) * 3 + c] as f64;
                let p01 = rgb[(y0 * sw + x1) * 3 + c] as f64;
                let p10 = rgb[(y1 * sw + x0) * 3 + c] as f64;
                let p11 = rgb[(y1 * sw + x1) * 3 + c] as f64;
                let v = (1.0 - wy) * ((1.0 - wx) * p00 + wx * p01) + wy * ((1.0 - wx) * p10 + wx * p11);
                out[(y * dw + x) * 3 + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

#[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
struct CudaAvJob<'a> {
    dit_ckpt: &'a str,
    video_vae_ckpt: &'a str,
    audio_vae_ckpt: &'a str,
    out_rgb24: &'a str,
    out_wav: &'a str,
    context: &'a [f32],
    refs: &'a [rupokar_native::h3_denoiser::RefLatent],
    steps: usize,
    dense_mib: usize,
    lat_t: usize,
    lat_h: usize,
    lat_w: usize,
    audio_frames: usize,
    seed: u64,
    v_shift: f32,
    a_shift: f32,
    uniform_schedule: bool,
    teacache_thresh: Option<f64>,
    init_s: f64,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", windows)))]
fn run_cuda_av_pipeline(
    cuda: &mut rupokar_native::cuda::Cuda,
    job: &CudaAvJob<'_>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use rupokar_native::{
        audio_vae,
        h3_sampler::Model,
        pdd::Pdd,
        sampling::{self, Latents, Schedule},
        video_vae::VideoSpec,
        video_vae_cuda,
    };
    let mut c = Checkpoint::open(job.dit_ckpt, 32 * 1024 * 1024)?;
    let max_single = (job.dense_mib.max(128) / 2) * 1024 * 1024;
    c.set_cache_budget(job.dense_mib * 1024 * 1024, max_single);
    c.reset_io_stats();
    let schedule = if job.uniform_schedule {
        Schedule::uniform(job.steps, job.v_shift, job.a_shift).map_err(|e| format!("{e:?}"))?
    } else if let Some(p) = Pdd::from_checkpoint(&c)? {
        let n = p.grid().len() - 1;
        let g: Vec<f32> = (0..=job.steps).map(|j| p.grid()[j * n / job.steps]).collect();
        Schedule::from_base(&g, job.v_shift, job.a_shift).map_err(|e| format!("{e:?}"))?
    } else if job.steps == 8 {
        let base = [1.0f32, 0.8893981, 0.71928564, 0.5356855, 0.3610839, 0.21090817, 0.09617666, 0.02440695, 0.0];
        Schedule::from_base(&base, job.v_shift, job.a_shift).map_err(|e| format!("{e:?}"))?
    } else {
        Schedule::uniform(job.steps, job.v_shift, job.a_shift).map_err(|e| format!("{e:?}"))?
    };
    let video_noise = gaussian_noise(24 * job.lat_t * job.lat_h * job.lat_w, job.seed);
    let audio_noise = gaussian_noise(64 * job.audio_frames, job.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut model = Model::with_cuda_full(
        &mut c,
        job.context,
        [24, job.lat_t, job.lat_h, job.lat_w],
        job.audio_frames,
        cuda,
        128 * 1024 * 1024,
    );
    model.refs = job.refs.to_vec();
    model.ref_seed = job.seed;
    if let Some(th) = job.teacache_thresh {
        model.set_teacache(th, job.steps)?;
    }
    let sample_start = std::time::Instant::now();
    let out = sampling::sample(&mut model, &schedule, Latents { video: video_noise, audio: audio_noise }, || false)
        .map_err(|e| format!("{e:?} {:?}", model.last_error))?;
    let sampling_s = sample_start.elapsed().as_secs_f64();
    let (calls, refine_s, blocks_s, head_s, packed_projections, step_seconds) = (
        model.calls,
        model.refine_s,
        model.blocks_s,
        model.head_s,
        model.packed_projections,
        model.step_seconds.clone(),
    );
    let (teacache_computed, teacache_reused) = model.teacache_counts();
    drop(model);
    let dit_peak_device_bytes = rupokar_native::cuda::Cuda::device_buffer_stats().1;
    let (vram_hits, host_hits, misses) = (cuda.vram_cache_hits, cuda.host_cache_hits, cuda.cache_misses);
    let (ckpt_read_bytes, ckpt_read_calls) = c.io_stats();
    drop(c);

    cuda.clear_caches()?;
    cuda.peak_device_bytes = cuda.allocated_bytes();
    rupokar_native::cuda::Cuda::reset_device_buffer_peak();
    let (px_h, px_w) = (job.lat_h * 16, job.lat_w * 16);
    let vae_tile = match std::env::var("RUPOKAR_VAE_TILE") {
        Ok(raw) if !raw.trim().is_empty() => {
            let t = raw.trim().parse::<usize>()?;
            if !(256..=512).contains(&t) || !t.is_multiple_of(16) {
                return Err("RUPOKAR_VAE_TILE must be a multiple of 16 in 256..=512".into());
            }
            t
        }
        _ => {
            let cap = rupokar_native::cuda::Cuda::device_buffer_stats().2;
            rupokar_native::vae_plan::choose_cuda_tile(
                px_h,
                px_w,
                (cap < usize::MAX).then_some(cap),
                cuda.vram_cache_budget(),
            )
        }
    };
    let decode_start = std::time::Instant::now();
    let (frames, rgb_bytes, video_vae_s, vae_peak_device_bytes, audio_samples_per_ch, audio_vae_s) =
        std::thread::scope(|scope| -> Result<_, Box<dyn std::error::Error>> {
            let audio_handle = scope.spawn(|| -> Result<(usize, f64), String> {
                let avae_start = std::time::Instant::now();
                let mut ac = Checkpoint::open(job.audio_vae_ckpt, 32 * 1024 * 1024).map_err(|e| e.to_string())?;
                ac.set_cache_budget(256 * 1024 * 1024, 128 * 1024 * 1024);
                let pcm = audio_vae::decode_pcm(
                    &mut ac,
                    &out.audio,
                    audio_vae::DecodeSpec { steps: job.audio_frames, budget: 256 * 1024 * 1024, ring: true },
                    &mut || false,
                )
                .map_err(|e| e.to_string())?;
                write_wav_atomic(&pcm, job.out_wav)?;
                Ok((pcm.len() / 2, avae_start.elapsed().as_secs_f64()))
            });

            let vvae_start = std::time::Instant::now();
            let mut vc = Checkpoint::open(job.video_vae_ckpt, 32 * 1024 * 1024)?;
            vc.set_cache_budget(512 * 1024 * 1024, 64 * 1024 * 1024);
            let partial = format!("{}.part-{}", job.out_rgb24, std::process::id());
            let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial)?;
            let result = (|| -> Result<(usize, usize), Box<dyn std::error::Error>> {
                use std::io::Write;
                let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
                let mut bytes = 0usize;
                let frames = video_vae_cuda::stream_video_rgb_cuda(
                    &mut vc,
                    cuda,
                    &out.video,
                    VideoSpec {
                        source: [job.lat_t, job.lat_h, job.lat_w],
                        tile: vae_tile,
                        overlap: 64,
                        budget: 256 * 1024 * 1024,
                    },
                    |frame| {
                        bytes = bytes.checked_add(frame.len()).ok_or(rupokar_native::checkpoint::Error::Budget)?;
                        writer.write_all(frame)?;
                        Ok(())
                    },
                )?;
                writer.flush()?;
                drop(writer);
                std::fs::rename(&partial, job.out_rgb24)?;
                Ok((frames, bytes))
            })();
            if result.is_err() {
                let _ = std::fs::remove_file(&partial);
            }
            let (frames, rgb_bytes) = result?;
            let video_vae_s = vvae_start.elapsed().as_secs_f64();
            let vae_peak_device_bytes = rupokar_native::cuda::Cuda::device_buffer_stats().1;
            drop(vc);
            cuda.clear_caches()?;

            let (audio_samples_per_ch, audio_vae_s) =
                audio_handle.join().map_err(|_| "audio VAE worker panicked")?.map_err(std::io::Error::other)?;
            Ok((frames, rgb_bytes, video_vae_s, vae_peak_device_bytes, audio_samples_per_ch, audio_vae_s))
        })?;
    let decode_wall_s = decode_start.elapsed().as_secs_f64();
    let mux_samples = rupokar_native::vae_plan::pcm_samples_for_frames(frames, 24, audio_vae::SAMPLE_RATE)?;
    let (mp4_output, mux_s) = maybe_mux_mp4(job.out_rgb24, job.out_wav, px_w, px_h, mux_samples)?;
    let (rss, hwm) = read_proc_status_kib();

    let mut report = serde_json::json!({
        "context_tokens": job.context.len() / 5120,
        "lat_shape": [24, job.lat_t, job.lat_h, job.lat_w],
        "audio_frames": job.audio_frames,
        "vae_tile": vae_tile,
        "steps": calls,
        "step_seconds": step_seconds,
        "video_schedule": schedule.video(),
        "audio_schedule": schedule.audio(),
        "init_s": job.init_s,
        "sampling_s": sampling_s,
        "refine_s": refine_s,
        "blocks_s": blocks_s,
        "head_s": head_s,
        "packed_projections": packed_projections,
        "video_vae_s": video_vae_s,
        "audio_vae_s": audio_vae_s,
        "decode_wall_s": decode_wall_s,
        "mux_s": mux_s,
        "mp4_output": mp4_output,
        "frames": frames,
        "width": px_w,
        "height": px_h,
        "rgb_bytes": rgb_bytes,
        "audio_pcm_samples_per_ch": audio_samples_per_ch,
        "audio_mux_samples_per_ch": mux_samples,
        "video_fps": 24,
        "audio_sample_rate": audio_vae::SAMPLE_RATE,
        "dit_peak_device_bytes": dit_peak_device_bytes,
        "vae_peak_device_bytes": vae_peak_device_bytes,
        "device_buffer_cap_bytes": rupokar_native::cuda::Cuda::device_buffer_stats().2,
        "device_buffer_live_after_release": rupokar_native::cuda::Cuda::device_buffer_stats().0,
        "dit_vram_cache_hits": vram_hits,
        "dit_host_cache_hits": host_hits,
        "dit_cache_misses": misses,
        "dit_ckpt_read_bytes": ckpt_read_bytes,
        "dit_ckpt_read_calls": ckpt_read_calls,
        "host_vmrss_kib": rss,
        "host_vmhwm_kib": hwm
    });
    if let Some(obj) = report.as_object_mut() {
        obj.insert("teacache_computed".into(), serde_json::json!(teacache_computed));
        obj.insert("teacache_reused".into(), serde_json::json!(teacache_reused));
    }
    Ok(report)
}

fn run_opencl_probe(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{
        opencl::OpenCl,
        packed_gpu::{self, PackedPlan, PackedTileKey},
    };

    let mut fixtures = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--real-fixture" => {
                fixtures.push(args.next().ok_or("missing path after --real-fixture")?);
            }
            other => return Err(format!("usage: opencl-probe [--real-fixture <path> ...] (unknown: {other})").into()),
        }
    }

    let mut ocl = OpenCl::with_cache(256 * 1024 * 1024, 512 * 1024 * 1024, 0)?;
    let info = ocl.info().clone();
    let mut synthetic_exact = 0usize;

    for tile in [16u32, 32] {
        ocl.set_preferred_tile(Some(tile))?;
        for bits in [4u32, 6] {
            for group in [16u32, 32] {
                let mut lut = [[0i8; 64]; 256];
                for (r, table) in lut.iter_mut().enumerate().take(127).skip(1) {
                    for (j, cell) in table.iter_mut().enumerate().take(1 << bits) {
                        *cell = (((r * 17 + j * 13) % 127) as i8) - 63;
                    }
                }
                for rows in [1u32, 7, 128, 129, 255] {
                    let cols = 256u32;
                    let plan = PackedPlan::new(rows, cols, bits, group, 64 * 1024 * 1024)?;
                    let w: Vec<u8> = (0..plan.weight_bytes).map(|i| (i * 73 + 19) as u8).collect();
                    let s: Vec<u8> = (0..plan.scale_bytes)
                        .map(|i| if i % 5 == 0 { 128 } else { ((i * 29) % 126 + 1) as u8 })
                        .collect();
                    for tokens in [1usize, 2, 3, 4, 5, 9, 16, 17, 32, 33] {
                        let a: Vec<i8> = (0..tokens * cols as usize).map(|i| (((i * 41) % 125) as i8) - 62).collect();
                        let mut gpu = vec![0i32; tokens * rows as usize];
                        ocl.execute(plan, &w, &s, &a, &lut, &mut gpu)?;
                        for (t, act) in a.chunks_exact(cols as usize).enumerate() {
                            let expected = packed_gpu::emulate(plan, &w, &s, act, lut.as_flattened())?;
                            if gpu[t * rows as usize..(t + 1) * rows as usize] != expected[..] {
                                return Err(format!(
                                    "OpenCL mismatch tile={tile} W{bits}G{group} rows={rows} tok={tokens}/{t}"
                                )
                                .into());
                            }
                            synthetic_exact += rows as usize;
                        }
                    }
                }
            }
        }
    }
    ocl.set_preferred_tile(None)?;

    // Tier-1 VRAM cache + Tier-2 Host cache + fail-closed staging budget verification.
    let cache_plan = PackedPlan::new(64, 512, 6, 16, 64 * 1024 * 1024)?;
    let cw: Vec<u8> = (0..cache_plan.weight_bytes).map(|i| (i * 59 + 3) as u8).collect();
    let cs: Vec<u8> = (0..cache_plan.scale_bytes).map(|i| ((i * 17) % 126 + 1) as u8).collect();
    let mut clut = [[0i8; 64]; 256];
    for (r, table) in clut.iter_mut().enumerate().take(127).skip(1) {
        for (j, cell) in table.iter_mut().enumerate() {
            *cell = (((r * 11 + j * 7) % 127) as i8) - 63;
        }
    }
    let ca: Vec<i8> = (0..5 * 512).map(|i| (((i * 31) % 125) as i8) - 62).collect();
    let key = PackedTileKey {
        checkpoint_id: 987654,
        weight_offset: 64,
        scale_offset: 4096,
        rows: cache_plan.rows,
        cols: cache_plan.cols,
        bits: cache_plan.bits,
        group: cache_plan.group,
    };
    let mut v1 = vec![0i32; 5 * 64];
    let mut v2 = vec![0i32; 5 * 64];
    ocl.clear_caches()?;
    ocl.reset_stats();
    ocl.execute_resident_tile(key, cache_plan, Some(&cw), Some(&cs), &ca, &clut, &mut v1)?;
    if (ocl.cache_misses, ocl.vram_cache_hits) != (1, 0) {
        return Err("expected initial VRAM cache miss".into());
    }
    ocl.reset_stats();
    ocl.execute_resident_tile(key, cache_plan, None, None, &ca, &clut, &mut v2)?;
    if (ocl.vram_cache_hits, ocl.uploaded_weight_bytes) != (1, 0) || v1 != v2 {
        return Err("expected zero-upload VRAM cache hit".into());
    }
    drop(ocl);

    let mut host_ocl = OpenCl::with_cache(1024 * 1024, 0, 1024 * 1024)?;
    let mut h1 = vec![0i32; 5 * 64];
    let mut h2 = vec![0i32; 5 * 64];
    host_ocl.execute_resident_tile(key, cache_plan, Some(&cw), Some(&cs), &ca, &clut, &mut h1)?;
    host_ocl.execute_resident_tile(key, cache_plan, None, None, &ca, &clut, &mut h2)?;
    if (host_ocl.cache_misses, host_ocl.host_cache_hits) != (1, 1) || h1 != v1 || h2 != v1 {
        return Err("OpenCL Tier-2 host cache verification failed".into());
    }
    drop(host_ocl);

    let mut tiny = OpenCl::with_cache(8192, 0, 0)?;
    if !matches!(
        tiny.execute_resident_tile(key, cache_plan, Some(&cw), Some(&cs), &ca, &clut, &mut h2),
        Err(rupokar_native::checkpoint::Error::Budget)
    ) {
        return Err("OpenCL tiny budget should reject oversized tile".into());
    }
    drop(tiny);

    let mut ocl = OpenCl::with_cache(256 * 1024 * 1024, 512 * 1024 * 1024, 0)?;
    let mut fixture_reports = Vec::new();
    for path in &fixtures {
        fixture_reports.push(verify_opencl_fixture(&mut ocl, path)?);
    }

    // Resident microbenchmark comparing batch16 vs batch32 on real H3 shapes (tokens = 563).
    ocl.clear_caches()?;
    let mut bench_reports = Vec::new();
    let mut blot = [[0i8; 64]; 256];
    for (r, table) in blot.iter_mut().enumerate().take(127).skip(1) {
        for (j, cell) in table.iter_mut().enumerate() {
            *cell = (((r * 13 + j * 19) % 127) as i8) - 63;
        }
    }
    for (label, rows, cols, bits, group, toks) in [
        ("5376x5376_W4G16", 5376u32, 5376u32, 4u32, 16u32, 563usize),
        ("14336x5376_W4G16", 14336u32, 5376u32, 4u32, 16u32, 563usize),
        ("5376x5376_W6G16", 5376u32, 5376u32, 6u32, 16u32, 563usize),
    ] {
        let plan = PackedPlan::new(rows, cols, bits, group, 256 * 1024 * 1024)?;
        let w: Vec<u8> = (0..plan.weight_bytes).map(|i| (i.wrapping_mul(73).wrapping_add(11)) as u8).collect();
        let s: Vec<u8> = (0..plan.scale_bytes).map(|i| ((i * 29) % 126 + 1) as u8).collect();
        let a: Vec<i8> = (0..toks * cols as usize).map(|i| (((i * 37) % 125) as i8) - 62).collect();
        let mut out16 = vec![0i32; toks * rows as usize];
        let mut out32 = vec![0i32; toks * rows as usize];
        let bkey = PackedTileKey {
            checkpoint_id: 777,
            weight_offset: rows as u64 * 1024 + bits as u64,
            scale_offset: cols as u64,
            rows,
            cols,
            bits,
            group,
        };
        ocl.set_preferred_tile(Some(16))?;
        ocl.execute_resident_tile(bkey, plan, Some(&w), Some(&s), &a, &blot, &mut out16)?;
        let mut b16_times = Vec::new();
        for _ in 0..4 {
            let t = std::time::Instant::now();
            ocl.execute_resident_tile(bkey, plan, None, None, &a, &blot, &mut out16)?;
            b16_times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        ocl.set_preferred_tile(Some(32))?;
        ocl.execute_resident_tile(bkey, plan, None, None, &a, &blot, &mut out32)?;
        if out16 != out32 {
            return Err(format!("microbench batch16 vs batch32 mismatch on {label}").into());
        }
        let mut b32_times = Vec::new();
        for _ in 0..4 {
            let t = std::time::Instant::now();
            ocl.execute_resident_tile(bkey, plan, None, None, &a, &blot, &mut out32)?;
            b32_times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        // Automatic kernel choice (XMX 64-token tiles when the device has DPAS) must equal batch16 exactly.
        let mut out_auto = vec![0i32; toks * rows as usize];
        ocl.set_preferred_tile(None)?;
        ocl.execute_resident_tile(bkey, plan, None, None, &a, &blot, &mut out_auto)?;
        if out_auto != out16 {
            return Err(format!("microbench auto vs batch16 mismatch on {label}").into());
        }
        let mut auto_times = Vec::new();
        for _ in 0..4 {
            let t = std::time::Instant::now();
            ocl.execute_resident_tile(bkey, plan, None, None, &a, &blot, &mut out_auto)?;
            auto_times.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let auto_ms = auto_times.iter().copied().fold(f64::INFINITY, f64::min);
        let b16_ms = b16_times.iter().copied().fold(f64::INFINITY, f64::min);
        let b32_ms = b32_times.iter().copied().fold(f64::INFINITY, f64::min);
        let ops = 2.0 * (rows as f64) * (cols as f64) * (toks as f64);
        let bytes = (plan.weight_bytes + plan.scale_bytes + a.len() + out32.len() * 4) as f64;
        bench_reports.push(serde_json::json!({
            "shape": label,
            "tokens": toks,
            "batch16_min_ms": b16_ms,
            "auto_min_ms": auto_ms,
            "auto_dpas": ocl.dpas_available(),
            "batch32_min_ms": b32_ms,
            "speedup_32_vs_16": b16_ms / b32_ms,
            "best_effective_tops": (ops / (b16_ms.min(b32_ms) * 1e-3)) / 1e12,
            "best_effective_gb_s": (bytes / (b16_ms.min(b32_ms) * 1e-3)) / 1e9,
        }));
    }

    println!(
        "{}",
        serde_json::json!({
            "device": {
                "platform": info.platform_name,
                "name": info.device_name,
                "vendor_id": format!("0x{:04x}", info.vendor_id),
                "driver": info.driver_version,
                "compute_units": info.compute_units,
                "global_mem_bytes": info.global_mem_bytes,
                "max_alloc_bytes": info.max_alloc_bytes,
                "local_mem_bytes": info.local_mem_bytes,
                "has_dp4a": info.has_dp4a,
            },
            "synthetic_exact_outputs": synthetic_exact,
            "cache_and_budget_verified": true,
            "fixtures": fixture_reports,
            "microbench": bench_reports,
            "peak_device_bytes": ocl.peak_device_bytes,
        })
    );
    Ok(())
}

fn verify_opencl_fixture(
    ocl: &mut rupokar_native::opencl::OpenCl,
    path: &str,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    use rupokar_native::packed_gpu::{self, PackedPlan};
    use std::io::Read;

    let read_vec =
        |r: &mut std::io::BufReader<std::fs::File>, len: usize| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)?;
            Ok(buf)
        };
    let read_u32 = |r: &mut std::io::BufReader<std::fs::File>| -> Result<u32, Box<dyn std::error::Error>> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };

    let mut f = std::io::BufReader::new(std::fs::File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != b"RPKGPU1\n" {
        return Err(format!("{path}: invalid RPKGPU1 magic").into());
    }
    let rows = read_u32(&mut f)?;
    let cols = read_u32(&mut f)?;
    let bits = read_u32(&mut f)?;
    let group = read_u32(&mut f)?;
    let tokens = read_u32(&mut f)?;
    if tokens == 0 || tokens > 16 {
        return Err(format!("{path}: invalid token count {tokens}").into());
    }
    let plan = PackedPlan::new(rows, cols, bits, group, 512 * 1024 * 1024)?;
    let w = read_vec(&mut f, plan.weight_bytes)?;
    let s = read_vec(&mut f, plan.scale_bytes)?;
    let lb = read_vec(&mut f, 16384)?;
    let mut lut = [[0i8; 64]; 256];
    for (dst, &src) in lut.as_flattened_mut().iter_mut().zip(&lb) {
        *dst = src as i8;
    }
    let ch_raw = read_vec(&mut f, rows as usize * 4)?;
    let ch: Vec<f32> = ch_raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();

    let mut a_all = Vec::with_capacity(tokens as usize * cols as usize);
    let mut act_scales = Vec::with_capacity(tokens as usize);
    let mut exp_all = Vec::with_capacity(tokens as usize * rows as usize);
    for _ in 0..tokens {
        let ab = read_vec(&mut f, cols as usize)?;
        for &b in &ab {
            a_all.push(b as i8);
        }
        let mut sb = [0u8; 4];
        f.read_exact(&mut sb)?;
        act_scales.push(f32::from_le_bytes(sb));
        let exp_raw = read_vec(&mut f, rows as usize * 4)?;
        for b in exp_raw.as_chunks::<4>().0 {
            exp_all.push(f32::from_le_bytes(*b));
        }
    }

    let mut host_dots = vec![0i32; rows as usize];
    let mut gpu_dots = vec![0i32; tokens as usize * rows as usize];
    let t0 = std::time::Instant::now();
    ocl.execute(plan, &w, &s, &a_all, &lut, &mut gpu_dots)?;
    let elapsed_s = t0.elapsed().as_secs_f64();

    let mut exact_dots = 0usize;
    let mut exact_f32 = 0usize;
    let mut max_abs_f32 = 0f32;
    for t in 0..tokens as usize {
        let a_slice = &a_all[t * cols as usize..(t + 1) * cols as usize];
        packed_gpu::emulate_into(plan, &w, &s, a_slice, lut.as_flattened(), &mut host_dots)?;
        for r in 0..rows as usize {
            let dot = gpu_dots[t * rows as usize + r];
            if dot != host_dots[r] {
                return Err(format!("{path} token {t} row {r}: GPU dot {dot} != host {}", host_dots[r]).into());
            }
            exact_dots += 1;
            let val = dot as f32 * (ch[r] * act_scales[t]);
            let exp = exp_all[t * rows as usize + r];
            let diff = (val - exp).abs();
            max_abs_f32 = max_abs_f32.max(diff);
            if val == exp {
                exact_f32 += 1;
            } else if diff > 1e-5 {
                return Err(format!("{path} token {t} row {r}: f32 {val} != expected {exp} (diff {diff})").into());
            }
        }
    }
    Ok(serde_json::json!({
        "path": path,
        "shape": format!("{rows}x{cols}"),
        "variant": format!("W{bits}G{group}"),
        "tokens": tokens,
        "exact_dots": exact_dots,
        "exact_f32": exact_f32,
        "max_abs_f32": max_abs_f32,
        "elapsed_s": elapsed_s,
    }))
}

fn run_opencl_text_encode(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{opencl::OpenCl, text_encoder, tokenizer::BpeTokenizer};

    let ckpt_path = args.next().ok_or("text encoder checkpoint required")?;
    let tok_path = args.next().ok_or("tokenizer.json path required")?;
    let prompt = args.next().ok_or("prompt string required")?;
    let out_path = args.next().ok_or("output path required")?;
    let mut vram_mib = 4096usize;
    let mut budget_mib = 128usize;
    let mut warm = false;
    let mut pos = 0usize;
    for arg in args {
        if arg == "--warm" {
            warm = true;
        } else if pos == 0 {
            vram_mib = arg.parse::<usize>()?;
            pos += 1;
        } else if pos == 1 {
            budget_mib = arg.parse::<usize>()?;
            pos += 1;
        } else {
            return Err("usage: text-encode-prompt-opencl <checkpoint> <tokenizer.json> <prompt> <out_path> [vram_mib=4096] [budget_mib=128] [--warm]".into());
        }
    }
    if budget_mib < 32 {
        return Err("budget_mib must be >= 32".into());
    }

    let tok = BpeTokenizer::load(&tok_path)?;
    let ids = tok.encode(&prompt);
    let mut c = Checkpoint::open(&ckpt_path, 32 * 1024 * 1024)?;
    let mut ocl = OpenCl::with_cache(budget_mib * (1 << 20), vram_mib * (1 << 20), 0)?;
    let info = ocl.info().clone();

    c.reset_io_stats();
    ocl.reset_stats();
    let t0 = std::time::Instant::now();
    let ctx =
        text_encoder::encode_ph3_tokens_with_backend(&mut c, &ids, budget_mib * (1 << 20), Some(&mut ocl), |l| {
            if l % 9 == 0 {
                eprintln!("OCL TE LAYER {l}/36");
            }
        })?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    let (io_bytes, io_calls) = c.io_stats();
    let cold_stats = serde_json::json!({
        "elapsed_s": elapsed_s,
        "launches": ocl.launches,
        "vram_cache_hits": ocl.vram_cache_hits,
        "cache_misses": ocl.cache_misses,
        "uploaded_weight_bytes": ocl.uploaded_weight_bytes,
        "vram_cached_bytes": ocl.vram_cached_bytes(),
        "io_bytes": io_bytes,
        "io_calls": io_calls,
    });

    let warm_stats = if warm {
        c.reset_io_stats();
        ocl.reset_stats();
        let t1 = std::time::Instant::now();
        let ctx2 =
            text_encoder::encode_ph3_tokens_with_backend(&mut c, &ids, budget_mib * (1 << 20), Some(&mut ocl), |_| {})?;
        if ctx2 != ctx {
            return Err("OpenCL text encoder warm vs cold mismatch".into());
        }
        let (w_io_bytes, w_io_calls) = c.io_stats();
        serde_json::json!({
            "elapsed_s": t1.elapsed().as_secs_f64(),
            "launches": ocl.launches,
            "vram_cache_hits": ocl.vram_cache_hits,
            "cache_misses": ocl.cache_misses,
            "uploaded_weight_bytes": ocl.uploaded_weight_bytes,
            "io_bytes": w_io_bytes,
            "io_calls": w_io_calls,
        })
    } else {
        serde_json::Value::Null
    };

    let tokens = ctx.len() / text_encoder::OUT_DIM;
    if out_path.ends_with(".bin") {
        let mut raw = Vec::with_capacity(ctx.len() * 4);
        for &v in &ctx {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&out_path, raw)?;
    } else {
        let written = text_encoder::write_comfy_text_conditioning(&ctx, &out_path)?;
        if written != tokens {
            return Err("conditioning write token count mismatch".into());
        }
    }

    let l2_norm = ctx.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
    println!(
        "{}",
        serde_json::json!({
            "device": info.device_name,
            "has_dp4a": info.has_dp4a,
            "tokens": tokens,
            "token_ids": ids,
            "dim": text_encoder::OUT_DIM,
            "first_8": &ctx[..ctx.len().min(8)],
            "l2_norm": l2_norm,
            "cold": cold_stats,
            "warm": warm_stats,
            "peak_device_bytes": ocl.peak_device_bytes,
            "output": out_path,
        })
    );
    Ok(())
}

fn run_opencl_block_bench(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{
        h3_denoiser::{self, Input},
        opencl::OpenCl,
        qualification,
    };

    let ckpt_path = args.next().ok_or("dit checkpoint required")?;
    let max_blocks = args.next().ok_or("max_blocks required")?.parse::<usize>()?;
    let tokens = args.next().ok_or("tokens required")?.parse::<usize>()?;
    let vram_mib = args.next().ok_or("vram_mib required")?.parse::<usize>()?;
    let mut compare_cpu = false;
    let mut trials = 2usize;
    for arg in args {
        if arg == "compare-cpu" {
            compare_cpu = true;
        } else {
            trials = arg.parse::<usize>()?;
        }
    }
    if !(1..=50).contains(&max_blocks) || !(2..=1024).contains(&tokens) || trials == 0 {
        return Err("usage: h3-opencl-block-bench <checkpoint> <max_blocks 1..=50> <tokens 2..=1024> <vram_mib> [compare-cpu] [trials=2]".into());
    }

    let mut c = Checkpoint::open(&ckpt_path, 32 * 1024 * 1024)?;
    c.set_cache_budget(512 * 1024 * 1024, 256 * 1024 * 1024);
    let has_audio = c.tensors().contains_key("audio_patch_proj.weight");
    let audio_frames = usize::from(has_audio);
    let video_side = if tokens >= 8 { 4usize } else { 2usize };
    let video_shape = [24usize, 1, video_side, video_side];
    let video_tokens = (video_side / 2) * (video_side / 2);
    let text_tokens =
        tokens.checked_sub(video_tokens + audio_frames).ok_or("requested tokens too small for selected geometry")?;
    if text_tokens == 0 {
        return Err("text_tokens must be >= 1".into());
    }

    let context: Vec<f32> = (0..text_tokens * 5120).map(|i| ((i * 37 % 127) as f32 - 63.0) / 64.0).collect();
    let video: Vec<f32> =
        (0..video_shape.iter().product::<usize>()).map(|i| ((i * 19 % 127) as f32 - 63.0) / 64.0).collect();
    let audio: Vec<f32> = (0..audio_frames * 64).map(|i| ((i * 13 % 127) as f32 - 63.0) / 64.0).collect();
    let make_input = || Input {
        context: &context,
        pre_refined: None,
        video: &video,
        video_shape,
        audio: &audio,
        audio_frames,
        video_t: 0.25,
        audio_t: 0.5,
        head: 0,
        next_sigma: None,
        max_blocks,
        refs: &[],
        ref_seed: 0,
    };

    let init_t = std::time::Instant::now();
    let mut ocl = OpenCl::with_cache(256 * 1024 * 1024, vram_mib * (1 << 20), 0)?;
    let init_s = init_t.elapsed().as_secs_f64();
    let info = ocl.info().clone();
    let packed_budget = 128 * 1024 * 1024;

    let mut trial_reports = Vec::with_capacity(trials);
    let mut first_out = None;
    let mut last_out = None;
    for t in 0..trials {
        ocl.reset_stats();
        c.reset_io_stats();
        let t0 = std::time::Instant::now();
        let out = h3_denoiser::forward_with_backend(&mut c, make_input(), Some(&mut ocl), packed_budget, |layer| {
            if layer % 10 == 0 {
                eprintln!("OCL H3 BLOCK {layer}/{max_blocks}");
            }
        })?;
        let total_s = t0.elapsed().as_secs_f64();
        let (io_bytes, io_calls) = c.io_stats();
        trial_reports.push(serde_json::json!({
            "trial": t,
            "refine_s": out.timing.refine_s,
            "blocks_s": out.timing.blocks_s,
            "head_s": out.timing.head_s,
            "total_s": total_s,
            "packed_projections": out.timing.packed_projections,
            "launches": ocl.launches,
            "vram_cache_hits": ocl.vram_cache_hits,
            "host_cache_hits": ocl.host_cache_hits,
            "cache_misses": ocl.cache_misses,
            "uploaded_weight_bytes": ocl.uploaded_weight_bytes,
            "vram_cached_bytes": ocl.vram_cached_bytes(),
            "ckpt_read_bytes": io_bytes,
            "ckpt_read_calls": io_calls,
            "peak_device_bytes": ocl.peak_device_bytes,
        }));
        if first_out.is_none() {
            first_out = Some(out);
        } else {
            last_out = Some(out);
        }
    }
    let ref_out = first_out.as_ref().unwrap();
    let active_out = last_out.as_ref().unwrap_or(ref_out);
    if ref_out.video != active_out.video || ref_out.audio != active_out.audio {
        return Err("OpenCL warm vs cold H3 block mismatch".into());
    }

    let mut compare_info = serde_json::Value::Null;
    if compare_cpu {
        let ct = std::time::Instant::now();
        let cpu = h3_denoiser::forward(&mut c, make_input(), |layer| {
            eprintln!("CPU H3 BLOCK {layer}/{max_blocks}");
        })?;
        let cpu_s = ct.elapsed().as_secs_f64();
        let metrics = qualification::compare(&[(&cpu.video, &active_out.video), (&cpu.audio, &active_out.audio)])
            .map_err(|e| format!("invalid compare metrics: {e:?}"))?;
        let accepted = metrics.accepted(true, 1e-4);
        compare_info = serde_json::json!({
            "cpu_total_s": cpu_s,
            "total_outputs": metrics.count,
            "exact": metrics.exact,
            "max_abs_err": metrics.max_abs,
            "rel_l2": metrics.relative_l2,
            "cosine_sim": metrics.cosine,
            "accepted": accepted,
        });
        if !accepted {
            return Err("OpenCL vs CPU H3 acceptance failed".into());
        }
    }

    println!(
        "{}",
        serde_json::json!({
            "device": info.device_name,
            "has_dp4a": info.has_dp4a,
            "max_blocks": max_blocks,
            "complete": active_out.complete,
            "tokens": active_out.tokens,
            "text_tokens": text_tokens,
            "video_tokens": video_tokens,
            "audio_frames": audio_frames,
            "init_s": init_s,
            "vram_cached_bytes": ocl.vram_cached_bytes(),
            "peak_device_bytes": ocl.peak_device_bytes,
            "trials": trial_reports,
            "compare": compare_info,
        })
    );
    Ok(())
}

fn run_opencl_full_bench(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{
        h3_denoiser::{self, Input, RefLatent},
        h3_opencl,
        opencl::OpenCl,
        qualification,
    };

    let ckpt_path = args.next().ok_or("dit checkpoint required")?;
    let max_blocks = args.next().ok_or("max_blocks required")?.parse::<usize>()?;
    let tokens = args.next().ok_or("tokens required")?.parse::<usize>()?;
    let vram_mib = args.next().ok_or("vram_mib required")?.parse::<usize>()?;
    let mut compare_cpu = false;
    let mut ref_on = false;
    let mut trials = 2usize;
    for arg in args {
        if arg == "compare-cpu" {
            compare_cpu = true;
        } else if arg == "ref-image" {
            ref_on = true;
        } else {
            trials = arg.parse::<usize>()?;
        }
    }
    if !(1..=50).contains(&max_blocks)
        || !(2..=rupokar_native::phase_memory::MAX_DIT_TOKENS_CHUNKED).contains(&tokens)
        || trials == 0
    {
        return Err("usage: h3-opencl-full-bench <checkpoint> <max_blocks 1..=50> <tokens 2..=16384> <vram_mib> [compare-cpu] [ref-image] [trials=2]".into());
    }

    let mut c = Checkpoint::open(&ckpt_path, 32 * 1024 * 1024)?;
    c.set_cache_budget(512 * 1024 * 1024, 256 * 1024 * 1024);
    let has_audio = c.tensors().contains_key("audio_patch_proj.weight");
    let audio_frames = usize::from(has_audio);
    let video_side = if tokens >= 8 { 4usize } else { 2usize };
    let video_shape = [24usize, 1, video_side, video_side];
    let video_tokens = (video_side / 2) * (video_side / 2);
    // synthetic reference latent (same side as the target frame) to exercise the reference path
    let refs: Vec<RefLatent> = if ref_on {
        vec![RefLatent {
            latent: (0..24 * video_side * video_side).map(|i| ((i * 29 % 113) as f32 - 56.0) / 56.0).collect(),
            h: video_side,
            w: video_side,
            frame_index: None,
        }]
    } else {
        Vec::new()
    };
    let ref_token_count = refs.len() * video_tokens;
    let text_tokens = tokens.checked_sub(video_tokens + ref_token_count + audio_frames).ok_or("tokens too small")?;
    if text_tokens == 0 {
        return Err("text_tokens must be >= 1".into());
    }

    let context: Vec<f32> = (0..text_tokens * 5120).map(|i| ((i * 37 % 127) as f32 - 63.0) / 64.0).collect();
    let video: Vec<f32> =
        (0..video_shape.iter().product::<usize>()).map(|i| ((i * 19 % 127) as f32 - 63.0) / 64.0).collect();
    let audio: Vec<f32> = (0..audio_frames * 64).map(|i| ((i * 13 % 127) as f32 - 63.0) / 64.0).collect();
    let make_input = || Input {
        context: &context,
        pre_refined: None,
        video: &video,
        video_shape,
        audio: &audio,
        audio_frames,
        video_t: 0.25,
        audio_t: 0.5,
        head: 0,
        next_sigma: None,
        max_blocks,
        refs: &refs,
        ref_seed: 7,
    };

    let init_t = std::time::Instant::now();
    let mut ocl = OpenCl::with_cache(512 * 1024 * 1024, vram_mib * (1 << 20), 0)?;
    if std::env::var("RUPOKAR_FAST_ATTENTION").as_deref() == Ok("1") {
        ocl.set_fast_attention(true);
    }
    let init_s = init_t.elapsed().as_secs_f64();
    let info = ocl.info().clone();

    let mut trial_reports = Vec::with_capacity(trials);
    let mut first_out = None;
    let mut last_out = None;
    for t in 0..trials {
        ocl.reset_stats();
        c.reset_io_stats();
        let t0 = std::time::Instant::now();
        let out = h3_opencl::forward(&mut c, make_input(), &mut ocl, |layer| {
            if layer % 10 == 0 {
                eprintln!("OCL FULL BLOCK {layer}/{max_blocks}");
            }
        })?;
        let total_s = t0.elapsed().as_secs_f64();
        let (io_bytes, io_calls) = c.io_stats();
        trial_reports.push(serde_json::json!({
            "trial": t,
            "refine_s": out.timing.refine_s,
            "blocks_s": out.timing.blocks_s,
            "head_s": out.timing.head_s,
            "total_s": total_s,
            "packed_projections": out.timing.packed_projections,
            "launches": ocl.launches,
            "vram_cache_hits": ocl.vram_cache_hits,
            "cache_misses": ocl.cache_misses,
            "uploaded_weight_bytes": ocl.uploaded_weight_bytes,
            "vram_cached_bytes": ocl.vram_cached_bytes(),
            "ckpt_read_bytes": io_bytes,
            "ckpt_read_calls": io_calls,
            "peak_device_bytes": ocl.peak_device_bytes,
        }));
        if first_out.is_none() {
            first_out = Some(out);
        } else {
            last_out = Some(out);
        }
    }
    let ref_out = first_out.as_ref().unwrap();
    let active_out = last_out.as_ref().unwrap_or(ref_out);
    let mut compare_info = serde_json::Value::Null;
    if compare_cpu {
        let ct = std::time::Instant::now();
        let mut ref_c = Checkpoint::open(&ckpt_path, 32 * 1024 * 1024)?;
        let ref_out_h3 =
            h3_denoiser::forward_with_backend(&mut ref_c, make_input(), Some(&mut ocl), 128 * 1024 * 1024, |layer| {
                if layer % 10 == 0 {
                    eprintln!("REF BLOCK {layer}/{max_blocks}");
                }
            })?;
        let ref_s = ct.elapsed().as_secs_f64();
        if ref_out.video != active_out.video || ref_out.audio != active_out.audio {
            let m0 =
                qualification::compare(&[(&ref_out_h3.video, &ref_out.video), (&ref_out_h3.audio, &ref_out.audio)])
                    .map_err(|e| format!("{e:?}"))?;
            let m1 = qualification::compare(&[
                (&ref_out_h3.video, &active_out.video),
                (&ref_out_h3.audio, &active_out.audio),
            ])
            .map_err(|e| format!("{e:?}"))?;
            let wc =
                qualification::compare(&[(&ref_out.video, &active_out.video), (&ref_out.audio, &active_out.audio)])
                    .map_err(|e| format!("{e:?}"))?;
            eprintln!(
                "COLD_VS_REF rel_l2={:.6e} cos={:.12} | WARM_VS_REF rel_l2={:.6e} cos={:.12} | WARM_VS_COLD rel_l2={:.6e} max_abs={:.6e}",
                m0.relative_l2, m0.cosine, m1.relative_l2, m1.cosine, wc.relative_l2, wc.max_abs
            );
        }
        let metrics =
            qualification::compare(&[(&ref_out_h3.video, &active_out.video), (&ref_out_h3.audio, &active_out.audio)])
                .map_err(|e| format!("invalid compare metrics: {e:?}"))?;
        let accepted = metrics.accepted(false, 1e-3);
        compare_info = serde_json::json!({
            "ref_total_s": ref_s,
            "total_outputs": metrics.count,
            "exact": metrics.exact,
            "max_abs_err": metrics.max_abs,
            "rel_l2": metrics.relative_l2,
            "cosine_sim": metrics.cosine,
            "accepted": accepted,
        });
        if !accepted {
            eprintln!(
                "OPENCL_COMPARE_FAIL max_abs={:.6e} rel_l2={:.6e} cos={:.12} exact={}/{}",
                metrics.max_abs, metrics.relative_l2, metrics.cosine, metrics.exact, metrics.count
            );
            return Err("OpenCL full-GPU vs hybrid reference failed".into());
        }
    }
    if ref_out.video != active_out.video || ref_out.audio != active_out.audio {
        let wc_metrics =
            qualification::compare(&[(&ref_out.video, &active_out.video), (&ref_out.audio, &active_out.audio)])
                .map_err(|e| format!("invalid warm vs cold compare: {e:?}"))?;
        eprintln!(
            "OPENCL_WARM_COLD_DIFF max_abs={:.6e} rel_l2={:.6e} cos={:.12} exact={}/{} cold0={:?} warm0={:?}",
            wc_metrics.max_abs,
            wc_metrics.relative_l2,
            wc_metrics.cosine,
            wc_metrics.exact,
            wc_metrics.count,
            &ref_out.video[..ref_out.video.len().min(4)],
            &active_out.video[..active_out.video.len().min(4)],
        );
        return Err("OpenCL full-GPU warm vs cold mismatch".into());
    }

    println!(
        "{}",
        serde_json::json!({
            "device": info.device_name,
            "max_blocks": max_blocks,
            "complete": active_out.complete,
            "tokens": active_out.tokens,
            "scratch_bytes": active_out.scratch_bytes,
            "init_s": init_s,
            "vram_cached_bytes": ocl.vram_cached_bytes(),
            "peak_device_bytes": ocl.peak_device_bytes,
            "trials": trial_reports,
            "compare": compare_info,
        })
    );
    Ok(())
}

fn run_opencl_video_vae_probe(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{h3_opencl, opencl::OpenCl, video_vae::VideoSpec};
    use std::io::Read;

    let ckpt_path = args.next().ok_or("video_vae checkpoint required")?;
    let lat_arg = args.next().ok_or("latent path or 'synth' required")?;
    let out_rgb24 = args.next().ok_or("out_rgb24 required")?;
    let t = args.next().ok_or("t required")?.parse::<usize>()?;
    let h = args.next().ok_or("h required")?.parse::<usize>()?;
    let w = args.next().ok_or("w required")?.parse::<usize>()?;
    let tile = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(512);
    let overlap = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(64);
    let vram_mib = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(4096);
    let trials = args.next().map(|v| v.parse::<usize>()).transpose()?.unwrap_or(2);
    if args.next().is_some() || trials == 0 {
        return Err("usage: video-vae-opencl-probe <ckpt> <latent_f32le|synth> <out_rgb24> <t> <h> <w> [tile=512] [overlap=64] [vram_mib=4096] [trials=2]".into());
    }

    let count = 24 * t * h * w;
    let latent: Vec<f32> = if lat_arg == "synth" {
        (0..count).map(|i| ((i * 37 % 127) as f32 - 63.0) / 64.0).collect()
    } else {
        let mut f = std::fs::File::open(&lat_arg)?;
        let mut raw = vec![0u8; count * 4];
        f.read_exact(&mut raw)?;
        raw.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };

    let mut c = Checkpoint::open(&ckpt_path, 32 * 1024 * 1024)?;
    c.set_cache_budget(512 * 1024 * 1024, 64 * 1024 * 1024);
    let mut ocl = OpenCl::with_cache(256 * 1024 * 1024, vram_mib * (1 << 20), 0)?;
    if std::env::var("RUPOKAR_FAST_ATTENTION").as_deref() == Ok("1") {
        ocl.set_fast_attention(true);
    }
    let mut timings = Vec::with_capacity(trials);
    let mut first_rgb = Vec::new();
    let mut frames_out = 0usize;
    for tr in 0..trials {
        ocl.reset_stats();
        let t0 = std::time::Instant::now();
        let spec = VideoSpec { source: [t, h, w], tile, overlap, budget: 256 * 1024 * 1024 };
        let (frames, rgb) = h3_opencl::decode_video_rgb_opencl(&mut c, &mut ocl, &latent, spec)?;
        timings.push(serde_json::json!({
            "trial": tr,
            "elapsed_s": t0.elapsed().as_secs_f64(),
            "launches": ocl.launches,
            "vram_cache_hits": ocl.vram_cache_hits,
            "cache_misses": ocl.cache_misses,
            "uploaded_weight_bytes": ocl.uploaded_weight_bytes,
            "vram_cached_bytes": ocl.vram_cached_bytes(),
        }));
        frames_out = frames;
        if tr == 0 {
            first_rgb = rgb;
        } else if first_rgb != rgb {
            return Err("OpenCL Video VAE cold vs warm mismatch".into());
        }
    }
    std::fs::write(&out_rgb24, &first_rgb)?;
    println!(
        "{}",
        serde_json::json!({
            "device": ocl.info().device_name,
            "frames": frames_out,
            "width": w * 16,
            "height": h * 16,
            "rgb_bytes": first_rgb.len(),
            "output": out_rgb24,
            "peak_device_bytes": ocl.peak_device_bytes,
            "trials": timings,
        })
    );
    Ok(())
}

/// Dumps the native packed-layout coordinates (text | ref_img... | audio | video) as JSON for the ComfyUI oracle.
fn run_packed_layout(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: h3-packed-layout <text_len> <lat_t> <lat_h> <lat_w> <audio_frames> [ref_h,ref_w ...]";
    let mut nums = [0usize; 5];
    for n in nums.iter_mut() {
        *n = args.next().ok_or(usage)?.parse::<usize>()?;
    }
    let mut refs = Vec::new();
    for a in args {
        let (h, w) = a.split_once(',').ok_or(usage)?;
        refs.push((h.parse::<usize>()?, w.parse::<usize>()?));
    }
    let [text, lat_t, lat_h, lat_w, audio] = nums;
    if text == 0 || lat_t == 0 || lat_h == 0 || lat_w == 0 || !lat_h.is_multiple_of(2) || !lat_w.is_multiple_of(2) {
        return Err(usage.into());
    }
    let pos = rupokar_native::h3_denoiser::positions_with_refs(text, &refs, [24, lat_t, lat_h, lat_w], audio);
    let mut segments = vec![serde_json::json!(["text", 0, text])];
    let mut off = text;
    for &(h, w) in &refs {
        let n = (h / 2) * (w / 2);
        segments.push(serde_json::json!(["ref_img", off, off + n]));
        off += n;
    }
    segments.push(serde_json::json!(["audio", off, off + audio * 2]));
    off += audio * 2;
    segments.push(serde_json::json!(["video", off, off + lat_t * (lat_h / 2) * (lat_w / 2)]));
    off += lat_t * (lat_h / 2) * (lat_w / 2);
    println!("{}", serde_json::json!({"seq_len": off, "positions": pos, "segments": segments}));
    Ok(())
}

/// Writes the reference packed rows (patchify + upstream noise blend) for one f32le latent as f32le, for the oracle.
fn run_ref_rows(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    let usage = "usage: h3-ref-rows <latent_f32le [24,1,h,w]> <h> <w> <seed> <out_f32le>";
    let input = args.next().ok_or(usage)?;
    let h = args.next().ok_or(usage)?.parse::<usize>()?;
    let w = args.next().ok_or(usage)?.parse::<usize>()?;
    let seed = args.next().ok_or(usage)?.parse::<u64>()?;
    let out = args.next().ok_or(usage)?;
    let bytes = std::fs::read(&input)?;
    let latent: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let refs = [rupokar_native::h3_denoiser::RefLatent { latent, h, w, frame_index: None }];
    let rows = rupokar_native::h3_denoiser::ref_patch_rows(&refs, seed)?;
    let out_bytes: Vec<u8> = rows.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, out_bytes)?;
    println!("{}", serde_json::json!({"values": rows.len(), "tokens": rows.len() / 96}));
    Ok(())
}

fn resolve_prompt_arg(prompt: &str, is_molmo_gguf: bool, has_ref: bool) -> Result<String, Box<dyn std::error::Error>> {
    let raw = match prompt.strip_prefix('@') {
        Some(path) => std::fs::read_to_string(path)?,
        None => prompt.to_string(),
    };
    if is_molmo_gguf && has_ref && !raw.starts_with("<Picture 1>") {
        Ok(format!("<Picture 1>: {raw}"))
    } else {
        Ok(raw)
    }
}

fn sha256_file_hex(path: &str) -> Result<String, Box<dyn std::error::Error>> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn write_f32_latents_safetensors(
    path: &str,
    video: &[f32],
    v_shape: [usize; 4],
    audio: Option<(&[f32], [usize; 2])>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let v_bytes = video.len().checked_mul(4).ok_or("video latent size overflow")?;
    let mut hdr = serde_json::Map::new();
    hdr.insert(
        "video".into(),
        serde_json::json!({ "dtype": "F32", "shape": v_shape, "data_offsets": [0, v_bytes] }),
    );
    let mut end = v_bytes;
    if let Some((aud, a_shape)) = audio {
        let a_bytes = aud.len().checked_mul(4).ok_or("audio latent size overflow")?;
        hdr.insert(
            "audio".into(),
            serde_json::json!({ "dtype": "F32", "shape": a_shape, "data_offsets": [end, end + a_bytes] }),
        );
        end += a_bytes;
    }
    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }
    let _ = end;
    let tmp = format!("{path}.part-{}", std::process::id());
    {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&header_bytes)?;
        for &v in video {
            f.write_all(&v.to_le_bytes())?;
        }
        if let Some((aud, _)) = audio {
            for &v in aud {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        f.flush()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

type LoadedLatents = (Vec<f32>, [usize; 4], Option<(Vec<f32>, [usize; 2])>);

fn read_f32_latents_safetensors(path: &str) -> Result<LoadedLatents, Box<dyn std::error::Error>> {
    let mut c = Checkpoint::open(path, 32 << 20)?;
    let vi = c.tensors().get("video").ok_or("missing `video` tensor in latent safetensors")?.clone();
    if vi.shape.len() != 4 {
        return Err(format!("expected 4D `video` latent [24,T,H,W], got {:?}", vi.shape).into());
    }
    let v_shape = [vi.shape[0], vi.shape[1], vi.shape[2], vi.shape[3]];
    let v_budget = vi.elements()?.checked_mul(8).ok_or("video latent budget overflow")?.max(4096);
    let video = c.read_f32("video", v_budget)?;
    let audio = if let Some(ai) = c.tensors().get("audio").cloned() {
        if ai.shape.len() != 2 {
            return Err(format!("expected 2D `audio` latent [64,A], got {:?}", ai.shape).into());
        }
        let a_shape = [ai.shape[0], ai.shape[1]];
        let a_budget = ai.elements()?.checked_mul(8).ok_or("audio latent budget overflow")?.max(4096);
        Some((c.read_f32("audio", a_budget)?, a_shape))
    } else {
        None
    };
    Ok((video, v_shape, audio))
}

fn parse_upscale_target(spec: &str) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let (h, w) = spec.split_once('x').ok_or("expected --upscale-target <lat_h>x<lat_w>")?;
    let lh = h.parse::<usize>()?;
    let lw = w.parse::<usize>()?;
    if lh < 2 || lw < 2 {
        return Err("invalid --upscale-target dimensions".into());
    }
    Ok((lh, lw))
}

fn run_opencl_upscale_latent(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{latent_upscaler, opencl::OpenCl};
    let ckpt = args.next().ok_or("upscaler ckpt required")?;
    let in_path = args.next().ok_or("in latent safetensors required")?;
    let out_path = args.next().ok_or("out latent safetensors required")?;
    let out_h = args.next().ok_or("out_h required")?.parse::<usize>()?;
    let out_w = args.next().ok_or("out_w required")?.parse::<usize>()?;
    if args.next().is_some() {
        return Err("usage: h3-opencl-upscale-latent <upscaler.safetensors> <in.safetensors> <out.safetensors> <out_h> <out_w>".into());
    }
    let (video, [c_ch, t, h, w], audio) = read_f32_latents_safetensors(&in_path)?;
    if c_ch != latent_upscaler::CHANNELS {
        return Err(format!("expected {} channels, got {c_ch}", latent_upscaler::CHANNELS).into());
    }
    let mut ocl = OpenCl::new(768 * 1024 * 1024)?;
    let mut uc = Checkpoint::open(&ckpt, 32 << 20)?;
    let now = std::time::Instant::now();
    let up = latent_upscaler::upscale_opencl(&mut uc, &mut ocl, &video, [t, h, w], [out_h, out_w])?;
    let elapsed_s = now.elapsed().as_secs_f64();
    let aud_ref = audio.as_ref().map(|(a, s)| (a.as_slice(), *s));
    write_f32_latents_safetensors(&out_path, &up, [c_ch, t, out_h, out_w], aud_ref)?;
    println!(
        "{}",
        serde_json::json!({
            "in_shape": [c_ch, t, h, w],
            "out_shape": [c_ch, t, out_h, out_w],
            "elapsed_s": elapsed_s,
            "output": out_path,
        })
    );
    Ok(())
}

fn encode_conditioning_refs(
    video_vae_ckpt: &str,
    lat_t: usize,
    lat_h: usize,
    lat_w: usize,
    first_frame_path: Option<&str>,
    last_frame_path: Option<&str>,
    ref_path: Option<&str>,
) -> Result<Vec<rupokar_native::h3_denoiser::RefLatent>, Box<dyn std::error::Error>> {
    let mut refs = Vec::new();
    if first_frame_path.is_none() && last_frame_path.is_none() && ref_path.is_none() {
        return Ok(refs);
    }
    let (target_w, target_h) = (lat_w * 16, lat_h * 16);
    let last_idx = rupokar_native::vae_plan::Temporal::new(lat_t)?.frames.saturating_sub(1);
    let mut vc = Checkpoint::open(video_vae_ckpt, 32 * 1024 * 1024)?;
    let entries = [
        (first_frame_path, Some(0usize), "FIRST_FRAME", true),
        (last_frame_path, Some(last_idx), "LAST_FRAME", true),
        (ref_path, None, "REF_IMAGE", false),
    ];
    for (maybe_path, frame_index, tag, fit_target) in entries {
        let Some(path) = maybe_path else { continue };
        let (rw, rh, rgb) = rupokar_native::video_vae_encoder::parse_ppm(&std::fs::read(path)?)?;
        let lat = if fit_target {
            let fitted = resize_rgb_bilinear(&rgb, rw, rh, target_w, target_h);
            rupokar_native::video_vae_encoder::encode_image_rgb(&mut vc, &fitted, target_w, target_h)?
        } else {
            rupokar_native::video_vae_encoder::encode_image_rgb(&mut vc, &rgb, rw, rh)?
        };
        if lat.channels != 24 {
            return Err(format!("{tag} latent must have 24 channels").into());
        }
        eprintln!("{tag} {path} {rw}x{rh} -> latent [24,1,{},{}] frame={frame_index:?}", lat.height, lat.width);
        refs.push(rupokar_native::h3_denoiser::RefLatent { latent: lat.data, h: lat.height, w: lat.width, frame_index });
    }
    Ok(refs)
}

fn run_opencl_generate_av(args: &mut impl Iterator<Item = String>) -> Result<(), Box<dyn std::error::Error>> {
    use rupokar_native::{
        audio_vae, h3_opencl,
        h3_sampler::Model,
        opencl::OpenCl,
        pdd::Pdd,
        sampling::{self, Latents, Schedule},
        text_encoder,
        tokenizer::BpeTokenizer,
        vae_plan,
        video_vae::VideoSpec,
    };

    let tok_path = args.next().ok_or("tokenizer.json required")?;
    let te_ckpt = args.next().ok_or("text encoder checkpoint required")?;
    let prompt = args.next().ok_or("prompt string required")?;
    let dit_ckpt = args.next().ok_or("dit checkpoint required")?;
    let steps = args.next().ok_or("steps required")?.parse::<usize>()?;
    let out_json = args.next().ok_or("out_json required")?;
    let video_vae_ckpt = args.next().ok_or("video_vae_ckpt required")?;
    let out_rgb24 = args.next().ok_or("out_rgb24 required")?;
    let audio_vae_ckpt = args.next().ok_or("audio_vae_ckpt required")?;
    let out_wav = args.next().ok_or("out_wav required")?;
    let vram_mib = args.next().ok_or("vram_mib required")?.parse::<usize>()?;
    let host_mib = args.next().ok_or("host_mib required")?.parse::<usize>()?;
    let dense_mib = args.next().ok_or("dense_mib required")?.parse::<usize>()?;
    let lat_t = args.next().ok_or("lat_t required")?.parse::<usize>()?;
    let lat_h = args.next().ok_or("lat_h required")?.parse::<usize>()?;
    let lat_w = args.next().ok_or("lat_w required")?.parse::<usize>()?;
    let audio_frames = args.next().ok_or("audio_frames required")?.parse::<usize>()?;
    let usage = "usage: h3-opencl-generate-av <tokenizer.json> <te_ckpt> <prompt> <dit_ckpt> <steps> <out_json> <video_vae_ckpt> <out_rgb24> <audio_vae_ckpt> <out_wav> <vram_mib> <host_mib> <dense_mib> <lat_t> <lat_h> <lat_w> <audio_frames> [seed=42] [v_shift=12.0] [a_shift=3.0] [--ref-image <ppm>] [--h5-config <json>] [--lora-config <json>] [--moe-config <json>] [--prime-host-cache] [--phase-host-cache] [--phase-device-free-mib <admitted-free-MiB> --phase-device-name <exact OpenCL device name>]";
    let rest: Vec<String> = args.collect();
    let mut opt = Vec::new();
    let mut ref_path = None;
    let mut first_frame_path = None;
    let mut last_frame_path = None;
    let mut h5_path = None;
    let mut lora_path = None;
    let mut gpu_lora_specs: Vec<String> = Vec::new();
    let mut moe_path = None;
    let mut prime_host_cache = false;
    let mut phase_host_cache = false;
    let mut uniform_schedule = false;
    let mut piflow_final_scale: Option<f32> = None;
    let mut beta57_2step = false;
    let mut teacache_thresh: Option<f64> = None;
    let mut sparse_attn_tau: Option<f32> = None;
    let mut phase_device_free: Option<u64> = None;
    let mut phase_device_name: Option<String> = None;
    let mut save_latent_path: Option<String> = None;
    let mut init_latent_path: Option<String> = None;
    let mut latent_upscaler_path: Option<String> = None;
    let mut upscale_target_hw: Option<(usize, usize)> = None;
    let mut refine_denoise: Option<f32> = None;
    let mut refine_steps: usize = 2;
    let mut capture_activations_path: Option<String> = None;
    let mut tail = rest.into_iter();
    while let Some(arg) = tail.next() {
        match arg.as_str() {
            "--ref-image" if ref_path.is_none() => ref_path = Some(tail.next().ok_or(usage)?),
            "--first-frame" if first_frame_path.is_none() => first_frame_path = Some(tail.next().ok_or(usage)?),
            "--last-frame" if last_frame_path.is_none() => last_frame_path = Some(tail.next().ok_or(usage)?),
            "--h5-config" if h5_path.is_none() => h5_path = Some(tail.next().ok_or(usage)?),
            "--lora-config" if lora_path.is_none() => lora_path = Some(tail.next().ok_or(usage)?),
            "--lora" => gpu_lora_specs.push(tail.next().ok_or(usage)?),
            "--moe-config" if moe_path.is_none() => moe_path = Some(tail.next().ok_or(usage)?),
            "--prime-host-cache" => prime_host_cache = true,
            "--phase-host-cache" => phase_host_cache = true,
            "--uniform-schedule" => uniform_schedule = true,
            "--beta57-2step" => beta57_2step = true,
            "--piflow-final-scale" => {
                piflow_final_scale = Some(tail.next().ok_or(usage)?.parse::<f32>()?)
            }
            "--teacache" => {
                teacache_thresh = Some(tail.next().ok_or(usage)?.parse::<f64>()?)
            }
            "--sparse-attn" => {
                sparse_attn_tau = Some(tail.next().ok_or(usage)?.parse::<f32>()?)
            }
            "--save-latent" if save_latent_path.is_none() => save_latent_path = Some(tail.next().ok_or(usage)?),
            "--init-latent" if init_latent_path.is_none() => init_latent_path = Some(tail.next().ok_or(usage)?),
            "--latent-upscaler" if latent_upscaler_path.is_none() => {
                latent_upscaler_path = Some(tail.next().ok_or(usage)?)
            }
            "--upscale-target" if upscale_target_hw.is_none() => {
                upscale_target_hw = Some(parse_upscale_target(&tail.next().ok_or(usage)?)?)
            }
            "--refine-denoise" if refine_denoise.is_none() => {
                refine_denoise = Some(tail.next().ok_or(usage)?.parse::<f32>()?)
            }
            "--refine-steps" => {
                refine_steps = tail.next().ok_or(usage)?.parse::<usize>()?;
            }
            "--capture-activations" if capture_activations_path.is_none() => {
                capture_activations_path = Some(tail.next().ok_or(usage)?)
            }
            "--phase-device-free-mib" if phase_device_free.is_none() => {
                phase_device_free =
                    Some(tail.next().ok_or(usage)?.parse::<u64>()?.checked_mul(1 << 20).ok_or("device free overflow")?)
            }
            "--phase-device-name" if phase_device_name.is_none() => phase_device_name = Some(tail.next().ok_or(usage)?),
            _ if !arg.starts_with("--")
                && ref_path.is_none()
                && first_frame_path.is_none()
                && last_frame_path.is_none()
                && h5_path.is_none()
                && lora_path.is_none()
                && gpu_lora_specs.is_empty()
                && moe_path.is_none()
                && !prime_host_cache
                && !phase_host_cache
                && !uniform_schedule
                && piflow_final_scale.is_none()
                && !beta57_2step
                && teacache_thresh.is_none()
                && sparse_attn_tau.is_none()
                && phase_device_free.is_none()
                && phase_device_name.is_none()
                && opt.len() < 3 =>
            {
                opt.push(arg)
            }
            _ => return Err(usage.into()),
        }
    }
    let seed = opt.first().map(|v| v.parse::<u64>()).transpose()?.unwrap_or(42);
    let v_shift = opt.get(1).map(|v| v.parse::<f32>()).transpose()?.unwrap_or(12.0);
    let a_shift = opt.get(2).map(|v| v.parse::<f32>()).transpose()?.unwrap_or(3.0);
    if !(1..=32).contains(&steps)
        || lat_t == 0
        || lat_h == 0
        || lat_w == 0
        || !lat_h.is_multiple_of(2)
        || !lat_w.is_multiple_of(2)
        || audio_frames == 0
    {
        return Err(usage.into());
    }

    if beta57_2step && (steps != 2 || uniform_schedule || piflow_final_scale.is_some()) {
        return Err("--beta57-2step requires exactly two steps and no conflicting schedule".into());
    }
    if let Some(d) = refine_denoise {
        if !d.is_finite() || d <= 0.0 || d > 1.0 || !(1..=16).contains(&refine_steps) {
            return Err("--refine-denoise requires float in (0, 1] and --refine-steps in 1..=16".into());
        }
    }
    if upscale_target_hw.is_some() && latent_upscaler_path.is_none() {
        return Err("--upscale-target requires --latent-upscaler".into());
    }
    let post_up_hw = if latent_upscaler_path.is_some() {
        upscale_target_hw.unwrap_or((lat_h * 2, lat_w * 2))
    } else {
        (lat_h, lat_w)
    };
    if refine_denoise.is_some() && (!post_up_hw.0.is_multiple_of(2) || !post_up_hw.1.is_multiple_of(2)) {
        return Err(format!(
            "--refine-denoise requires even post-upscale latent dims for DiT 2x2 patching (got {}x{}); use --latent-upscaler alone for odd target sizes like 45x80 (1280x720) or target an even grid such as 44x80 (1280x704)",
            post_up_hw.0, post_up_hw.1
        ).into());
    }
    let cinematic_schedule = if beta57_2step {
        Some(Schedule::beta57_2step(v_shift, a_shift).map_err(|e| format!("{e:?}"))?)
    } else {
        None
    };
    // Authenticate the opt-in adapter before initializing GPU or loading encoders.
    let h5_adapters = match h5_path.as_deref() {
        Some(path) => rupokar_native::h5_loader::load(std::path::Path::new(path), std::path::Path::new(&dit_ckpt))?,
        None => Default::default(),
    };
    let h5_blocks = h5_adapters.len();
    let lora_adapters = if let Some(path) = lora_path.as_deref() {
        let mut base = Checkpoint::open(&dit_ckpt, 32 << 20)?;
        rupokar_native::lora::load_ffn_bank(std::path::Path::new(path), &mut base)?
    } else {
        Default::default()
    };
    let lora_count = lora_adapters.len();
    let lora_bytes = lora_adapters.resident_bytes();
    let mut gpu_lora_stack = rupokar_native::lora::GpuLoraStack::default();
    for spec in &gpu_lora_specs {
        let (path_str, strength) = if let Some((p, s)) = spec.rsplit_once('@') {
            if std::path::Path::new(spec).exists() {
                (spec.as_str(), 1.0f32)
            } else {
                let val = s.parse::<f32>().map_err(|_| {
                    format!("invalid LoRA strength `{s}` in `--lora {spec}` (expected path or path@strength)")
                })?;
                (p, val)
            }
        } else {
            (spec.as_str(), 1.0f32)
        };
        let n = gpu_lora_stack.add_file(std::path::Path::new(path_str), strength)?;
        if strength == 0.0 {
            eprintln!("GPU_LORA {path_str} strength=0 (validated no-op)");
        } else {
            eprintln!("GPU_LORA {path_str} strength={strength} targets={n}");
        }
    }
    let gpu_lora_files = gpu_lora_stack.adapters.len();
    let gpu_lora_targets = gpu_lora_stack.total_targets();
    // Keep the authenticated base handle open for the lifetime of the routed bank.
    let mut c = Checkpoint::open(&dit_ckpt, 32 * 1024 * 1024).map_err(|e| {
        format!("failed to open DiT checkpoint {dit_ckpt}: {e} (verify the file exists and is not truncated)")
    })?;
    gpu_lora_stack.validate_against_base(&c)?;
    let moe_bank = if let Some(path) = moe_path.as_deref() {
        let bank = rupokar_native::h3_moe::Bank::load(std::path::Path::new(path), &mut c)?;
        bank.compatible(&c, &h5_adapters, &lora_adapters)?;
        Some(bank)
    } else {
        None
    };
    let moe_layers = moe_bank.as_ref().map_or(0, |b| b.len());
    let moe_residual_layers = moe_bank.as_ref().map_or(0, |b| b.residual_count());
    use rupokar_native::phase_memory;
    let cache_bytes = dense_mib.checked_mul(1 << 20).ok_or("cache limit overflow")?;
    let backend_host_bytes = host_mib.checked_mul(1 << 20).ok_or("backend cache overflow")?;
    let phase_cap = || -> Result<u64, rupokar_native::checkpoint::Error> {
        // Cache envelopes are not workspace guarantees. Keep a separate
        // 2GiB physical headroom and at least 1GiB non-cache margin.
        let other =
            (backend_host_bytes as u64).checked_add(1 << 30).ok_or(rupokar_native::checkpoint::Error::Budget)?;
        phase_memory::phase_cache_budget(phase_memory::available_host_bytes()?, 2 << 30, other, cache_bytes as u64)
    };

    let total_start = std::time::Instant::now();
    let is_molmo_gguf = te_ckpt.to_ascii_lowercase().ends_with(".gguf");
    let effective_prompt = resolve_prompt_arg(&prompt, is_molmo_gguf, ref_path.is_some())?;
    let t0 = std::time::Instant::now();
    let tok = BpeTokenizer::load(&tok_path)?;
    let ids = tok.encode(&effective_prompt);
    let tokenize_s = t0.elapsed().as_secs_f64();

    let ocl_init_start = std::time::Instant::now();
    let requested_vram_bytes = vram_mib.checked_mul(1 << 20).ok_or("VRAM cache overflow")?;
    // OpenCL does not expose a portable live-free memory query. The caller
    // supplies fresh admitted free bytes for the uniquely identified device and lease.
    if phase_device_free.is_some() != phase_device_name.is_some() {
        return Err(usage.into());
    }
    let opencl_stage = phase_memory::opencl_stage_for(lat_h, lat_w);
    let te_device_plan = if let Some(free) = phase_device_free {
        let cap = phase_memory::engine_cap(free, OpenCl::device_buffer_stats().2 as u64)?;
        OpenCl::set_device_buffer_limit(usize::try_from(cap)?)?;
        Some(phase_memory::device_phase(cap, 0, opencl_stage, requested_vram_bytes as u64)?)
    } else {
        None
    };
    let mut ocl = OpenCl::with_cache_on_device(
        opencl_stage as usize,
        te_device_plan.map_or(requested_vram_bytes, |p| p.cache_cap as usize),
        backend_host_bytes,
        phase_device_name.as_deref(),
    )?;
    if let Some(free) = phase_device_free {
        if free > ocl.info().global_mem_bytes {
            return Err("admitted device free exceeds selected device total".into());
        }
    }
    ocl.set_fast_attention(true);
    if sparse_attn_tau.is_some() {
        ocl.set_sparse_attention(sparse_attn_tau);
    }
    let init_s = ocl_init_start.elapsed().as_secs_f64();
    let dev_name = ocl.info().device_name.clone();

    let need_dit_run = init_latent_path.is_none() || refine_denoise.is_some();
    let mut lat_h = lat_h;
    let mut lat_w = lat_w;
    let (context, te_cache_budget, te_cached_bytes, text_encode_s) = if !need_dit_run {
        (Vec::new(), 0u64, 0usize, 0.0)
    } else {
        let te_start = std::time::Instant::now();
        let (ctx, b, c_b) = if is_molmo_gguf {
            let mut g = rupokar_native::gguf::Gguf::open(&te_ckpt, 32 * 1024 * 1024)?;
            let ctx = text_encoder::encode_molmo2_gguf(&mut g, &ids, 128 * 1024 * 1024, |_| {})?;
            (ctx, 0u64, 0usize)
        } else {
            let mut tc = Checkpoint::open(&te_ckpt, 32 * 1024 * 1024)?;
            let budget = if phase_host_cache { phase_memory::configure_lazy(&mut tc, phase_cap()?)? } else { 0 };
            let ctx =
                text_encoder::encode_ph3_tokens_with_backend(&mut tc, &ids, 128 * 1024 * 1024, Some(&mut ocl), |_| {})?;
            let cached = tc.cache_stats().0;
            (ctx, budget, cached)
        };
        let s = te_start.elapsed().as_secs_f64();
        if phase_device_free.is_some() {
            eprintln!("PHASE text complete {:.3}s", s);
        }
        (ctx, b, c_b, s)
    };
    let te_peak_device_bytes = OpenCl::device_buffer_stats().1;
    ocl.clear_caches()?;
    ocl.reset_stats();
    ocl.peak_device_bytes = ocl.allocated_bytes();
    OpenCl::reset_device_buffer_peak();

    if let Some(cap_path) = capture_activations_path.as_deref() {
        let _ = cap_path;
        let sha = sha256_file_hex(&dit_ckpt)?;
        ocl.activation_capture = Some(rupokar_native::opencl::ActivationCapture::new(
            sha,
            format!("live_rupokar_opencl_{lat_t}x{lat_h}x{lat_w}_steps{steps}_seed{seed}"),
        ));
    }

    let refs = if need_dit_run && init_latent_path.is_none() {
        encode_conditioning_refs(
            &video_vae_ckpt,
            lat_t,
            lat_h,
            lat_w,
            first_frame_path.as_deref(),
            last_frame_path.as_deref(),
            ref_path.as_deref(),
        )?
    } else {
        Vec::new()
    };

    let dit_device_plan = if te_device_plan.is_some() && init_latent_path.is_none() {
        let ref_count = rupokar_native::h3_denoiser::ref_tokens(&refs)?;
        let tokens = (context.len() / 5120)
            .checked_add(ref_count)
            .and_then(|v| {
                lat_t.checked_mul(lat_h / 2).and_then(|w| w.checked_mul(lat_w / 2)).and_then(|w| v.checked_add(w))
            })
            .and_then(|v| audio_frames.checked_mul(2).and_then(|w| v.checked_add(w)))
            .ok_or("DiT token overflow")?;
        let cap = OpenCl::device_buffer_stats().2 as u64;
        let arena = phase_memory::dit_arena_bytes(tokens).map_err(|e| {
            format!("DiT planning failed for {tokens} tokens: {e}. Use a shorter/smaller clip, fewer references, or restore the default scratch/chunk settings.")
        })?;
        let p = phase_memory::device_phase(cap, arena, opencl_stage, requested_vram_bytes as u64)
            .map_err(|e| format!("DiT memory admission failed: {e}; {tokens} tokens, arena {} MiB, engine cap {} MiB. Close other GPU workloads or choose a smaller supported clip/budget combination.", arena / phase_memory::MIB, cap / phase_memory::MIB))?;
        ocl.configure_phase_cache(p)?;
        Some(p)
    } else {
        None
    };
    if let Some(p) = dit_device_plan {
        eprintln!("PHASE denoiser admitted {:?}", p);
    }
    let dit_cache_budget = if phase_host_cache { phase_cap()? } else { cache_bytes as u64 };
    let requested_prefetch = match std::env::var("RUPOKAR_LAYER_PREFETCH_MIB") {
        Ok(s) => s.parse::<u64>()?.checked_mul(1 << 20).ok_or("prefetch limit overflow")?,
        Err(std::env::VarError::NotPresent) => {
            if phase_host_cache && !prime_host_cache && dit_cache_budget >= (640 << 20) {
                ((dit_cache_budget / 3) & !((1 << 20) - 1)).min(640 << 20)
            } else {
                0
            }
        }
        Err(e) => return Err(e.into()),
    };
    if requested_prefetch > 0 && !phase_host_cache {
        return Err("layer prefetch requires --phase-host-cache".into());
    }
    let prefetch_bytes = if prime_host_cache && dit_cache_budget >= phase_memory::payload(&c)? {
        0
    } else {
        requested_prefetch.min(dit_cache_budget)
    };
    c.set_layer_prefetch_budget(usize::try_from(prefetch_bytes)?)?;
    let persistent_budget = dit_cache_budget - prefetch_bytes;
    let max_single = (dense_mib.max(128) / 2).checked_mul(1 << 20).ok_or("cache limit overflow")?;
    let mut primed_host_bytes = 0u64;
    let mut primed_host_groups = 0usize;
    let mut host_prime_s = 0.0;
    if prime_host_cache {
        // Reuse the caller's admitted dense_mib cache budget; never add to it.
        // The caller still owns system-wide resource admission including host_mib.
        use rupokar_native::phase_memory::{self, Resources};
        let groups = phase_memory::inventory(&c)?;
        let cap = persistent_budget;
        let plan = phase_memory::plan(
            &groups,
            Resources {
                host_available: cap,
                host_reserve: 0,
                host_fixed: 0,
                host_cache_cap: cap,
                device_available: 0,
                device_reserve: 0,
                device_fixed: 0,
            },
        )?;
        let t = std::time::Instant::now();
        phase_memory::prime(&mut c, &groups, &plan)?;
        host_prime_s = t.elapsed().as_secs_f64();
        primed_host_bytes = plan.host_resident;
        primed_host_groups = plan.host_groups;
    } else if phase_host_cache {
        phase_memory::configure_lazy(&mut c, persistent_budget)?;
    } else {
        c.set_cache_budget(cache_bytes, max_single);
    }
    c.reset_io_stats();
    let schedule = if let Some(s) = cinematic_schedule {
        eprintln!("BETA57_2STEP video={:?} audio={:?}", s.video(), s.audio());
        s
    } else if let Some(scale) = piflow_final_scale {
        Schedule::piflow(steps, v_shift, a_shift, scale).map_err(|e| format!("{e:?}"))?
    } else if let Some(p) = Pdd::from_checkpoint(&c)? {
        let n = p.grid().len() - 1;
        let g: Vec<f32> = (0..=steps).map(|j| p.grid()[j * n / steps]).collect();
        Schedule::from_base(&g, v_shift, a_shift).map_err(|e| format!("{e:?}"))?
    } else if !uniform_schedule && steps == 8 {
        let base = [1.0f32, 0.8893981, 0.71928564, 0.5356855, 0.3610839, 0.21090817, 0.09617666, 0.02440695, 0.0];
        Schedule::from_base(&base, v_shift, a_shift).map_err(|e| format!("{e:?}"))?
    } else {
        Schedule::uniform(steps, v_shift, a_shift).map_err(|e| format!("{e:?}"))?
    };

    let (
        h5_adapters,
        lora_adapters,
        mut gpu_lora_stack,
        moe_bank,
        mut out,
        sampling_s,
        mut calls,
        mut refine_s,
        mut blocks_s,
        mut head_s,
        mut packed_projections,
        mut step_seconds,
        mut h5_calls,
        mut lora_calls,
        mut gpu_lora_calls,
        mut moe_chunk_calls,
        mut moe_residual_calls,
        teacache_computed,
        teacache_reused,
        mut dit_peak_device_bytes,
    ) = if let Some(init_path) = init_latent_path.as_deref() {
        let (iv, [ic, it, ih, iw], ia) = read_f32_latents_safetensors(init_path)?;
        if ic != 24 || it != lat_t || ih != lat_h || iw != lat_w {
            return Err(format!("--init-latent shape [24,{lat_t},{lat_h},{lat_w}] mismatch: got [{ic},{it},{ih},{iw}]").into());
        }
        let audio = match ia {
            Some((av, [ac, af])) if ac == 64 && af == audio_frames => av,
            Some((_, ash)) => return Err(format!("--init-latent audio shape mismatch: expected [64,{audio_frames}], got {ash:?}").into()),
            None => vec![0.0f32; 64 * audio_frames],
        };
        (
            h5_adapters, lora_adapters, gpu_lora_stack, moe_bank,
            Latents { video: iv, audio }, 0.0, 0, 0.0, 0.0, 0.0, 0, Vec::new(), 0, 0, 0, 0, 0, 0, 0, 0usize,
        )
    } else {
        let video_noise = gaussian_noise(24 * lat_t * lat_h * lat_w, seed);
        let audio_noise = gaussian_noise(64 * audio_frames, seed ^ 0x9E37_79B9_7F4A_7C15);
        let mut model =
            Model::with_opencl_full(&mut c, &context, [24, lat_t, lat_h, lat_w], audio_frames, &mut ocl, 128 * 1024 * 1024);
        model.refs = refs;
        model.ref_seed = seed;
        model.set_h5(h5_adapters)?;
        model.set_lora(lora_adapters)?;
        model.set_gpu_lora(gpu_lora_stack)?;
        if let Some(th) = teacache_thresh {
            model.set_teacache(th, steps)?;
        }
        if let Some(bank) = moe_bank {
            model.set_moe(bank)?;
        }
        let sample_start = std::time::Instant::now();
        let out = sampling::sample(&mut model, &schedule, Latents { video: video_noise, audio: audio_noise }, || false)
            .map_err(|e| format!("{e:?} {:?}", model.last_error))?;
        let sampling_s = sample_start.elapsed().as_secs_f64();
        let (calls, refine_s, blocks_s, head_s, packed_projections, step_seconds) = (
            model.calls,
            model.refine_s,
            model.blocks_s,
            model.head_s,
            model.packed_projections,
            model.step_seconds.clone(),
        );
        let h5_calls = model.h5_calls();
        let lora_calls = model.lora_calls();
        let gpu_lora_calls = model.gpu_lora_calls();
        let (teacache_computed, teacache_reused) = model.teacache_counts();
        let computed_calls = calls.saturating_sub(teacache_reused);
        let moe_chunk_calls = model.moe_calls();
        let moe_residual_calls = model.moe_residual_calls();
        if moe_residual_calls < computed_calls.checked_mul(moe_residual_layers).ok_or("MoE residual count overflow")?
            || moe_residual_calls > moe_chunk_calls
        {
            return Err("MoE residual execution count mismatch".into());
        }
        if moe_chunk_calls < computed_calls.checked_mul(moe_layers).ok_or("MoE count overflow")? {
            return Err("MoE execution count mismatch".into());
        }
        if Some(lora_calls) != computed_calls.checked_mul(lora_count) {
            return Err("LoRA projection call count mismatch".into());
        }
        if h5_calls != computed_calls * h5_blocks {
            return Err("H5 correction call count mismatch".into());
        }
        let (h5_a, lora_a, mut gpu_l, moe_b) = model.take_adapters();
        gpu_l.calls = 0;
        drop(model);
        let dit_peak_device_bytes = OpenCl::device_buffer_stats().1;
        (
            h5_a, lora_a, gpu_l, moe_b,
            out, sampling_s, calls, refine_s, blocks_s, head_s, packed_projections, step_seconds, h5_calls,
            lora_calls, gpu_lora_calls, moe_chunk_calls, moe_residual_calls, teacache_computed, teacache_reused,
            dit_peak_device_bytes,
        )
    };
    if let Some(save_path) = save_latent_path.as_deref() {
        write_f32_latents_safetensors(
            save_path,
            &out.video,
            [24, lat_t, lat_h, lat_w],
            Some((&out.audio, [64, audio_frames])),
        )?;
    }

    let mut upscale_s = 0.0f64;
    let mut upscaler_peak_device_bytes = 0usize;
    if let Some(up_path) = latent_upscaler_path.as_deref() {
        ocl.clear_caches()?;
        OpenCl::reset_device_buffer_peak();
        let mut uc = Checkpoint::open(up_path, 32 << 20)?;
        let up_start = std::time::Instant::now();
        let up_video = rupokar_native::latent_upscaler::upscale_opencl(
            &mut uc,
            &mut ocl,
            &out.video,
            [lat_t, lat_h, lat_w],
            [post_up_hw.0, post_up_hw.1],
        )?;
        upscale_s = up_start.elapsed().as_secs_f64();
        upscaler_peak_device_bytes = OpenCl::device_buffer_stats().1;
        out.video = up_video;
        lat_h = post_up_hw.0;
        lat_w = post_up_hw.1;
        ocl.clear_caches()?;
        eprintln!(
            "PHASE latent_upscale complete -> [24,{lat_t},{lat_h},{lat_w}] in {upscale_s:.2}s peak {:.1} MiB",
            upscaler_peak_device_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut refine_sampling_s = 0.0f64;
    let mut refine_peak_device_bytes = 0usize;
    if let Some(sigma_start) = refine_denoise {
        ocl.clear_caches()?;
        OpenCl::reset_device_buffer_peak();
        let ref_refs = encode_conditioning_refs(
            &video_vae_ckpt,
            lat_t,
            lat_h,
            lat_w,
            first_frame_path.as_deref(),
            last_frame_path.as_deref(),
            ref_path.as_deref(),
        )?;
        if te_device_plan.is_some() {
            let ref_count = rupokar_native::h3_denoiser::ref_tokens(&ref_refs)?;
            let tokens = (context.len() / 5120)
                .checked_add(ref_count)
                .and_then(|v| {
                    lat_t.checked_mul(lat_h / 2).and_then(|w| w.checked_mul(lat_w / 2)).and_then(|w| v.checked_add(w))
                })
                .and_then(|v| audio_frames.checked_mul(2).and_then(|w| v.checked_add(w)))
                .ok_or("Refine DiT token overflow")?;
            let cap = OpenCl::device_buffer_stats().2 as u64;
            let arena = phase_memory::dit_arena_bytes(tokens)?;
            let p = phase_memory::device_phase(cap, arena, opencl_stage, requested_vram_bytes as u64)?;
            ocl.configure_phase_cache(p)?;
            eprintln!("PHASE refine denoiser admitted tokens={} {:?}", tokens, p);
        }
        let ref_sched = Schedule::partial(refine_steps, sigma_start, v_shift, a_shift).map_err(|e| format!("{e:?}"))?;
        let sv0 = ref_sched.video()[0];
        let sa0 = ref_sched.audio()[0];
        let vid_eps = gaussian_noise(out.video.len(), seed.wrapping_add(1000));
        for (x, e) in out.video.iter_mut().zip(vid_eps) {
            *x = (1.0 - sv0) * *x + sv0 * e;
        }
        let saved_audio = out.audio.clone();
        let aud_eps = gaussian_noise(out.audio.len(), seed.wrapping_add(2000) ^ 0x9E37_79B9_7F4A_7C15);
        for (x, e) in out.audio.iter_mut().zip(aud_eps) {
            *x = (1.0 - sa0) * *x + sa0 * e;
        }
        gpu_lora_stack.calls = 0;
        let mut ref_model =
            Model::with_opencl_full(&mut c, &context, [24, lat_t, lat_h, lat_w], audio_frames, &mut ocl, 128 * 1024 * 1024);
        ref_model.refs = ref_refs;
        ref_model.ref_seed = seed.wrapping_add(1000);
        ref_model.set_h5(h5_adapters)?;
        ref_model.set_lora(lora_adapters)?;
        ref_model.set_gpu_lora(gpu_lora_stack)?;
        if let Some(bank) = moe_bank {
            ref_model.set_moe(bank)?;
        }
        let r_start = std::time::Instant::now();
        out = sampling::sample(&mut ref_model, &ref_sched, out, || false)
            .map_err(|e| format!("{e:?} {:?}", ref_model.last_error))?;
        refine_sampling_s = r_start.elapsed().as_secs_f64();
        out.audio = saved_audio;
        calls += ref_model.calls;
        refine_s += ref_model.refine_s;
        blocks_s += ref_model.blocks_s;
        head_s += ref_model.head_s;
        packed_projections += ref_model.packed_projections;
        step_seconds.extend(ref_model.step_seconds.iter().copied());
        h5_calls += ref_model.h5_calls();
        lora_calls += ref_model.lora_calls();
        gpu_lora_calls += ref_model.gpu_lora_calls();
        moe_chunk_calls += ref_model.moe_calls();
        moe_residual_calls += ref_model.moe_residual_calls();
        drop(ref_model);
        refine_peak_device_bytes = OpenCl::device_buffer_stats().1;
        dit_peak_device_bytes = dit_peak_device_bytes.max(refine_peak_device_bytes);
        eprintln!(
            "PHASE refine complete {refine_sampling_s:.2}s peak {:.1} MiB",
            refine_peak_device_bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mut captured_samples = 0usize;
    let mut captured_layers = 0usize;
    if let (Some(cap_path), Some(cap)) = (capture_activations_path.as_deref(), ocl.activation_capture.take()) {
        captured_samples = cap.sample_count();
        captured_layers = cap.layer_count();
        let tmp = format!("{cap_path}.part-{}", std::process::id());
        std::fs::write(&tmp, serde_json::to_string_pretty(&cap.to_json_value())?)?;
        std::fs::rename(&tmp, cap_path)?;
        eprintln!("CAPTURED {captured_samples} real H3 activations across {captured_layers} layers -> {cap_path}");
    }

    let (vram_hits, host_hits, misses) = (ocl.vram_cache_hits, ocl.host_cache_hits, ocl.cache_misses);
    let (ckpt_read_bytes, ckpt_read_calls) = c.io_stats();
    let ckpt_read_s = c.io_read_s();
    let dit_cached_bytes = c.cache_stats().0;
    let (dit_retained_slabs, dit_retained_slab_bytes, dit_retained_slab_hits) = c.retained_slab_stats();
    if phase_device_free.is_some() {
        eprintln!(
            "PHASE denoiser complete {:.3}s",
            sampling_s + refine_sampling_s
        );
    }
    drop(c);

    ocl.clear_caches()?;
    ocl.peak_device_bytes = ocl.allocated_bytes();
    OpenCl::reset_device_buffer_peak();
    let (px_h, px_w) = (lat_h * 16, lat_w * 16);
    let forced_vae_tile = match std::env::var("RUPOKAR_VAE_TILE") {
        Ok(raw) if !raw.trim().is_empty() => {
            let t = raw.trim().parse::<usize>()?;
            if !(256..=512).contains(&t) || !t.is_multiple_of(16) {
                return Err("RUPOKAR_VAE_TILE must be a multiple of 16 in 256..=512".into());
            }
            Some(t)
        }
        _ => None,
    };
    let decode_start = std::time::Instant::now();
    // Headers only: no weight cache is allocated before the joint admission.
    let mut ac = Checkpoint::open(&audio_vae_ckpt, 32 * 1024 * 1024)?;
    let mut vc = Checkpoint::open(&video_vae_ckpt, 32 * 1024 * 1024)?;
    let is_sol_vae = rupokar_native::video_vae::decoder_layout(vc.tensors())? == ("decoder.blocks", 24);
    let (vae_tile, vae_device_plan) = if te_device_plan.is_some() {
        let (tile, p) = if is_sol_vae && forced_vae_tile.is_none() {
            phase_memory::sol_vae_phase(
                OpenCl::device_buffer_stats().2 as u64,
                requested_vram_bytes as u64,
                opencl_stage,
                [lat_t, lat_h, lat_w],
            )?
        } else {
            phase_memory::video_phase(
                OpenCl::device_buffer_stats().2 as u64,
                requested_vram_bytes as u64,
                opencl_stage,
                [lat_t, lat_h, lat_w],
                forced_vae_tile,
            )?
        };
        ocl.configure_phase_cache(p)?;
        (tile, Some(p))
    } else {
        let cap = OpenCl::device_buffer_stats().2;
        (
            forced_vae_tile.unwrap_or_else(|| {
                vae_plan::choose_cuda_tile(px_h, px_w, (cap < usize::MAX).then_some(cap), ocl.vram_cache_budget())
            }),
            None,
        )
    };

    if let Some(p) = vae_device_plan {
        eprintln!("PHASE decode admitted tile={} sol_vae={} {:?}", vae_tile, is_sol_vae, p);
    }
    let (audio_cache_budget, video_cache_budget) = if phase_host_cache {
        let (a, v) =
            phase_memory::split_decode_cache(phase_cap()?, phase_memory::payload(&ac)?, phase_memory::payload(&vc)?)?;
        (phase_memory::configure_lazy(&mut ac, a)?, phase_memory::configure_lazy(&mut vc, v)?)
    } else {
        ac.set_cache_budget(256 * 1024 * 1024, 128 * 1024 * 1024);
        vc.set_cache_budget(512 * 1024 * 1024, 64 * 1024 * 1024);
        (256 << 20, 512 << 20)
    };
    let (frames, rgb_bytes, video_vae_s, vae_peak_device_bytes, audio_samples_per_ch, audio_vae_s) =
        std::thread::scope(|scope| -> Result<_, Box<dyn std::error::Error>> {
            let audio_handle = scope.spawn(|| -> Result<(usize, f64), String> {
                let avae_start = std::time::Instant::now();
                let mut ac = ac;
                let pcm = audio_vae::decode_pcm(
                    &mut ac,
                    &out.audio,
                    audio_vae::DecodeSpec { steps: audio_frames, budget: 256 * 1024 * 1024, ring: true },
                    &mut || false,
                )
                .map_err(|e| e.to_string())?;
                write_wav_atomic(&pcm, &out_wav)?;
                Ok((pcm.len() / 2, avae_start.elapsed().as_secs_f64()))
            });

            let vvae_start = std::time::Instant::now();
            let partial = format!("{out_rgb24}.part-{}", std::process::id());
            let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&partial)?;
            let result = (|| -> Result<(usize, usize), Box<dyn std::error::Error>> {
                use std::io::Write;
                let mut writer = std::io::BufWriter::with_capacity(64 * 1024, file);
                let mut bytes = 0usize;
                let frames = h3_opencl::stream_video_rgb_opencl(
                    &mut vc,
                    &mut ocl,
                    &out.video,
                    VideoSpec { source: [lat_t, lat_h, lat_w], tile: vae_tile, overlap: 64, budget: 256 * 1024 * 1024 },
                    |frame| {
                        bytes = bytes.checked_add(frame.len()).ok_or(rupokar_native::checkpoint::Error::Budget)?;
                        writer.write_all(frame)?;
                        Ok(())
                    },
                )?;
                writer.flush()?;
                drop(writer);
                std::fs::rename(&partial, &out_rgb24)?;
                Ok((frames, bytes))
            })();
            if result.is_err() {
                let _ = std::fs::remove_file(&partial);
            }
            let (frames, rgb_bytes) = result?;
            let video_vae_s = vvae_start.elapsed().as_secs_f64();
            let vae_peak_device_bytes = OpenCl::device_buffer_stats().1;
            drop(vc);
            ocl.clear_caches()?;

            let (audio_samples_per_ch, audio_vae_s) =
                audio_handle.join().map_err(|_| "audio VAE worker panicked")?.map_err(std::io::Error::other)?;
            Ok((frames, rgb_bytes, video_vae_s, vae_peak_device_bytes, audio_samples_per_ch, audio_vae_s))
        })?;
    let decode_wall_s = decode_start.elapsed().as_secs_f64();
    let mux_samples = vae_plan::pcm_samples_for_frames(frames, 24, audio_vae::SAMPLE_RATE)?;
    let (mp4_output, mux_s) = maybe_mux_mp4(&out_rgb24, &out_wav, px_w, px_h, mux_samples)?;

    let mut report = serde_json::json!({
        "backend": "opencl",
        "h5_enabled": h5_blocks != 0,
        "h5_blocks": h5_blocks,
        "h5_calls": h5_calls,
        "lora_count": lora_count,
        "lora_calls": lora_calls,
        "moe_layers": moe_layers,
        "moe_chunk_calls": moe_chunk_calls,
        "moe_residual_layers": moe_residual_layers,
        "moe_residual_calls": moe_residual_calls,
        "primed_host_bytes":primed_host_bytes,
        "primed_host_groups":primed_host_groups,
        "host_prime_s":host_prime_s,
        "phase_host_cache":phase_host_cache,
        "layer_prefetch_bytes":prefetch_bytes,
        "te_cache_budget":te_cache_budget,
        "te_cached_bytes":te_cached_bytes,
        "dit_cache_budget":dit_cache_budget,
        "dit_cached_bytes":dit_cached_bytes,
        "audio_cache_budget":audio_cache_budget,
        "video_cache_budget":video_cache_budget,
        "lora_resident_bytes": lora_bytes,
        "device": dev_name,
        "prompt": prompt,
        "token_ids": ids,
        "context_tokens": context.len() / 5120,
        "lat_shape": [24, lat_t, lat_h, lat_w],
        "audio_frames": audio_frames,
        "vae_tile": vae_tile,
        "steps": calls,
        "step_seconds": step_seconds,
        "video_schedule": schedule.video(),
        "audio_schedule": schedule.audio(),
        "init_s": init_s,
        "tokenize_s": tokenize_s,
        "text_encode_s": text_encode_s,
        "sampling_s": sampling_s,
        "refine_s": refine_s,
        "blocks_s": blocks_s,
        "head_s": head_s,
        "packed_projections": packed_projections,
    });
    if let Some(obj) = report.as_object_mut() {
        obj.insert("upscale_s".into(), serde_json::json!(upscale_s));
        obj.insert("upscaler_peak_device_bytes".into(), serde_json::json!(upscaler_peak_device_bytes));
        obj.insert("refine_sampling_s".into(), serde_json::json!(refine_sampling_s));
        obj.insert("refine_peak_device_bytes".into(), serde_json::json!(refine_peak_device_bytes));
        obj.insert("captured_activation_samples".into(), serde_json::json!(captured_samples));
        obj.insert("captured_activation_layers".into(), serde_json::json!(captured_layers));
        obj.insert("dit_retained_slabs".into(), serde_json::json!(dit_retained_slabs));
        obj.insert("dit_retained_slab_bytes".into(), serde_json::json!(dit_retained_slab_bytes));
        obj.insert("dit_retained_slab_hits".into(), serde_json::json!(dit_retained_slab_hits));
        obj.insert("gpu_lora_files".into(), serde_json::json!(gpu_lora_files));
        obj.insert("gpu_lora_targets".into(), serde_json::json!(gpu_lora_targets));
        obj.insert("gpu_lora_calls".into(), serde_json::json!(gpu_lora_calls));
        obj.insert("teacache_computed".into(), serde_json::json!(teacache_computed));
        obj.insert("teacache_reused".into(), serde_json::json!(teacache_reused));
        obj.insert("sparse_attn_tau".into(), serde_json::json!(ocl.sparse_attn_tau));
        obj.insert("video_vae_s".into(), serde_json::json!(video_vae_s));
        obj.insert("audio_vae_s".into(), serde_json::json!(audio_vae_s));
        obj.insert("decode_wall_s".into(), serde_json::json!(decode_wall_s));
        obj.insert("mux_s".into(), serde_json::json!(mux_s));
        obj.insert("mp4_output".into(), serde_json::json!(mp4_output));
        obj.insert("total_s".into(), serde_json::json!(total_start.elapsed().as_secs_f64()));
        obj.insert("frames".into(), serde_json::json!(frames));
        obj.insert("width".into(), serde_json::json!(px_w));
        obj.insert("height".into(), serde_json::json!(px_h));
        obj.insert("rgb_bytes".into(), serde_json::json!(rgb_bytes));
        obj.insert("audio_pcm_samples_per_ch".into(), serde_json::json!(audio_samples_per_ch));
        obj.insert("audio_mux_samples_per_ch".into(), serde_json::json!(mux_samples));
        obj.insert("video_fps".into(), serde_json::json!(24));
        obj.insert("audio_sample_rate".into(), serde_json::json!(audio_vae::SAMPLE_RATE));
        obj.insert("te_peak_device_bytes".into(), serde_json::json!(te_peak_device_bytes));
        obj.insert("dit_peak_device_bytes".into(), serde_json::json!(dit_peak_device_bytes));
        obj.insert("vae_peak_device_bytes".into(), serde_json::json!(vae_peak_device_bytes));
        obj.insert("dit_vram_cache_hits".into(), serde_json::json!(vram_hits));
        obj.insert("dit_host_cache_hits".into(), serde_json::json!(host_hits));
        obj.insert("dit_cache_misses".into(), serde_json::json!(misses));
        obj.insert("dit_ckpt_read_bytes".into(), serde_json::json!(ckpt_read_bytes));
        obj.insert("dit_ckpt_read_s".into(), serde_json::json!(ckpt_read_s));
        obj.insert("dit_ckpt_read_calls".into(), serde_json::json!(ckpt_read_calls));
        obj.insert("te_device_plan".into(), serde_json::to_value(te_device_plan)?);
        obj.insert("dit_device_plan".into(), serde_json::to_value(dit_device_plan)?);
        obj.insert("vae_device_plan".into(), serde_json::to_value(vae_device_plan)?);
    }
    std::fs::write(&out_json, serde_json::to_string_pretty(&report)?)?;
    println!("{report}");
    Ok(())
}
