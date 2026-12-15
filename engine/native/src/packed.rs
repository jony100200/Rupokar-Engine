//! Bounded reference execution of Ojon/Comfy grouped ConvRot weights.
use crate::checkpoint::{Checkpoint, Error};
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,
    pub group: usize,
}
pub struct PackedLinear {
    pub layout: Layout,
    prefix: String,
    codebook: Option<Vec<f32>>,
}
fn invalid() -> Error {
    Error::Invalid("unsupported packed layout")
}
fn fp8(b: u8) -> f32 {
    let sign = if b & 128 == 0 { 1.0 } else { -1.0 };
    let e = ((b >> 3) & 15) as i32;
    let m = (b & 7) as f32;
    if b & 127 == 127 {
        return f32::NAN;
    }
    sign * if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}
/// Normalized regular H4 Kronecker rotation; in-place butterflies.
pub(crate) fn rotate(x: &mut [f32]) {
    for g in x.as_chunks_mut::<256>().0 {
        let mut stride = 1;
        while stride < 256 {
            for start in (0..256).step_by(4 * stride) {
                for j in 0..stride {
                    let a = start + j;
                    let b = a + stride;
                    let c = b + stride;
                    let d = c + stride;
                    let (w, x, y, z) = (g[a], g[b], g[c], g[d]);
                    g[a] = w + x + y - z;
                    g[b] = w + x - y + z;
                    g[c] = w - x + y + z;
                    g[d] = -w + x + y + z;
                }
            }
            stride *= 4;
        }
        for v in g {
            *v *= 0.0625;
        }
    }
}
struct PreparedBatch {
    tile: usize,
    activations: Vec<i8>,
    scales: Vec<f32>,
    lut: Box<[[i8; 64]; 256]>,
}
fn scale_dots_into(
    n: usize,
    base: usize,
    rows: usize,
    ch: &[u8],
    scales: &[f32],
    dots: &[i32],
    out: &mut [f32],
) -> Result<(), Error> {
    for row in 0..n {
        let channel = f32::from_le_bytes(ch[row * 4..row * 4 + 4].try_into().unwrap());
        if !channel.is_finite() || channel < 0. {
            return Err(invalid());
        }
        for (t, &scale) in scales.iter().enumerate() {
            let v = dots[t * n + row] as f32 * (channel * scale);
            if !v.is_finite() {
                return Err(invalid());
            }
            out[t * rows + base + row] = v;
        }
    }
    Ok(())
}
fn build_lut(bits: usize, codebook: Option<&[f32]>) -> Box<[[i8; 64]; 256]> {
    let mut lut = Box::new([[0i8; 64]; 256]);
    for (raw, table) in lut.iter_mut().enumerate().take(127) {
        let rel = fp8(raw as u8);
        for (j, v) in table.iter_mut().enumerate().take(1 << bits) {
            let level = codebook.map_or(j as f32 - 32., |t| t[j]);
            *v = (level * rel).round_ties_even().clamp(-127., 127.) as i8;
        }
    }
    lut
}
impl PackedLinear {
    pub fn prefix(&self) -> &str {
        &self.prefix
    }
    pub(crate) fn build_lut_box(&self) -> Box<[[i8; 64]; 256]> {
        build_lut(self.layout.bits, self.codebook.as_deref())
    }
    pub fn open(c: &mut Checkpoint, prefix: &str) -> Result<Self, Error> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let marker = key("comfy_quant");
        let m = c.tensors().get(&marker).ok_or(Error::Missing)?;
        if m.dtype != "U8" || m.bytes() > 4096 {
            return Err(invalid());
        }
        let mut buf = vec![0; m.bytes() as usize];
        c.read_range_cached(&marker, 0, &mut buf)?;
        let cfg: serde_json::Value = serde_json::from_slice(&buf)?;
        let bits = match cfg["format"].as_str() {
            Some("asym_w4a8_int8") => 4,
            Some("w6a8_int8") => 6,
            _ => return Err(invalid()),
        };
        let group = cfg
            .get("group_size")
            .map_or(Some(16), |v| v.as_u64())
            .and_then(|v| usize::try_from(v).ok())
            .ok_or_else(invalid)?;
        if !matches!(group, 16 | 32)
            || cfg.get("convrot").is_some_and(|v| v.as_bool() != Some(true))
            || cfg.get("convrot_groupsize").is_some_and(|v| v.as_u64() != Some(256))
        {
            return Err(invalid());
        }
        if cfg.as_object().is_none_or(|o| {
            o.keys().any(|k| !matches!(k.as_str(), "format" | "group_size" | "convrot" | "convrot_groupsize"))
        }) {
            return Err(invalid());
        }
        let q = c.tensors().get(&key("weight")).ok_or(Error::Missing)?;
        let s = c.tensors().get(&key("weight_s_rel")).ok_or(Error::Missing)?;
        let ch = c.tensors().get(&key("weight_s_channel")).ok_or(Error::Missing)?;
        if q.dtype != "I8" || s.dtype != "F8_E4M3" || ch.dtype != "F32" || q.shape.len() != 2 || s.shape.len() != 2 {
            return Err(invalid());
        }
        let rows = q.shape[0];
        let cols = s.shape[1].checked_mul(group).ok_or_else(invalid)?;
        if rows == 0
            || cols == 0
            || !cols.is_multiple_of(256)
            || cols > 131072
            || s.shape[0] != rows
            || ch.shape != [rows]
            || cols.checked_mul(bits).map(|n| n / 8) != Some(q.shape[1])
        {
            return Err(invalid());
        }
        if c.tensors().contains_key(&key("weight_correction")) || c.tensors().contains_key(&key("weight_zero")) {
            return Err(invalid());
        }
        let codebook = if bits == 4 {
            let v = c.read_f32(&key("weight_codebook"), 256)?;
            if v.len() != 16 || v.iter().any(|x| !x.is_finite()) {
                return Err(invalid());
            }
            Some(v)
        } else {
            if c.tensors().contains_key(&key("weight_codebook")) {
                return Err(invalid());
            }
            None
        };
        Ok(Self { layout: Layout { rows, cols, bits, group }, prefix: prefix.into(), codebook })
    }
    /// Batched activations, caller-owned output. Read each weight tile only once.
    pub fn batch_into(&self, c: &mut Checkpoint, x: &[f32], out: &mut [f32], budget: usize) -> Result<(), Error> {
        self.batch_with(c, x, out, budget, |plan, q, s, a, lut, y| {
            let layout = Layout {
                rows: plan.rows as usize,
                cols: plan.cols as usize,
                bits: plan.bits as usize,
                group: plan.group as usize,
            };
            let stride = layout.cols * layout.bits / 8;
            let groups = layout.cols / layout.group;
            for (t, activation) in a.chunks_exact(layout.cols).enumerate() {
                for row in 0..layout.rows {
                    y[t * layout.rows + row] = dot(
                        &q[row * stride..(row + 1) * stride],
                        &s[row * groups..(row + 1) * groups],
                        activation,
                        lut,
                        layout,
                    )?;
                }
            }
            Ok(())
        })
    }
    fn prepare_batch(&self, x: &[f32], out_len: usize, budget: usize, max_tile: usize) -> Result<PreparedBatch, Error> {
        let l = self.layout;
        if l.cols == 0
            || l.group == 0
            || l.rows == 0
            || !matches!(l.bits, 4 | 6)
            || !matches!(l.group, 16 | 32)
            || !l.cols.is_multiple_of(256)
            || x.is_empty()
            || !x.len().is_multiple_of(l.cols)
            || x.iter().any(|v| !v.is_finite())
        {
            return Err(invalid());
        }
        let tokens = x.len() / l.cols;
        if tokens.checked_mul(l.rows) != Some(out_len) {
            return Err(invalid());
        }
        let stride = l.cols * l.bits / 8;
        let groups = l.cols / l.group;
        let fixed = x
            .len()
            .checked_add(l.cols.checked_mul(4).ok_or(Error::Budget)?)
            .and_then(|n| n.checked_add(tokens.checked_mul(4)?))
            .and_then(|n| n.checked_add(16384))
            .ok_or(Error::Budget)?;
        let tile = (budget.checked_sub(fixed).ok_or(Error::Budget)?
            / (stride + groups + 4 + tokens.checked_mul(4).ok_or(Error::Budget)?))
        .min(l.rows)
        .min(max_tile);
        if tile == 0 {
            return Err(Error::Budget);
        }
        let mut activations = vec![0i8; x.len()];
        let mut scales = vec![0f32; tokens];
        let mut rotated = vec![0f32; l.cols];
        for (t, row) in x.chunks_exact(l.cols).enumerate() {
            rotated.copy_from_slice(row);
            rotate(&mut rotated);
            if rotated.iter().any(|v| !v.is_finite()) {
                return Err(invalid());
            }
            let scale = (rotated.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.).max(1e-30);
            scales[t] = scale;
            for (a, &v) in activations[t * l.cols..(t + 1) * l.cols].iter_mut().zip(&rotated) {
                *a = (v / scale).round_ties_even().clamp(-127., 127.) as i8;
            }
        }
        let lut = self.build_lut_box();
        Ok(PreparedBatch { tile, activations, scales, lut })
    }
    /// Backend receives a bounded packed tile and all quantized activation rows; output is token-major integer dots.
    pub fn batch_with(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        out: &mut [f32],
        budget: usize,
        mut execute: impl FnMut(
            crate::packed_gpu::PackedPlan,
            &[u8],
            &[u8],
            &[i8],
            &[[i8; 64]; 256],
            &mut [i32],
        ) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let l = self.layout;
        let tokens = x.len().checked_div(l.cols.max(1)).unwrap_or(0);
        let PreparedBatch { tile, activations, scales, lut } = self.prepare_batch(x, out.len(), budget, 4096)?;
        let stride = l.cols * l.bits / 8;
        let groups = l.cols / l.group;
        let mut q = vec![0; tile * stride];
        let mut s = vec![0; tile * groups];
        let mut ch = vec![0; tile * 4];
        let mut dots = vec![0i32; tile * tokens];
        let qname = format!("{}.weight", self.prefix);
        let sname = format!("{}.weight_s_rel", self.prefix);
        let cname = format!("{}.weight_s_channel", self.prefix);
        for base in (0..l.rows).step_by(tile) {
            let n = (l.rows - base).min(tile);
            c.read_range(&qname, (base * stride) as u64, &mut q[..n * stride])?;
            c.read_range(&sname, (base * groups) as u64, &mut s[..n * groups])?;
            c.read_range_cached(&cname, (base * 4) as u64, &mut ch[..n * 4])?;
            let plan =
                crate::packed_gpu::PackedPlan::new(n as u32, l.cols as u32, l.bits as u32, l.group as u32, budget)?;
            if s[..n * groups].iter().any(|&v| v >= 127 && v != 128) {
                return Err(invalid());
            }
            execute(plan, &q[..n * stride], &s[..n * groups], &activations, &lut, &mut dots[..n * tokens])?;
            scale_dots_into(n, base, l.rows, &ch, &scales, &dots, out)?;
        }
        Ok(())
    }
    /// Resident-aware batched execution: skips weight/scale disk reads when backend holds tile `key`.
    pub fn batch_with_backend(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        out: &mut [f32],
        budget: usize,
        backend: &mut dyn crate::packed_gpu::PackedBackend,
    ) -> Result<(), Error> {
        let l = self.layout;
        let tokens = x.len().checked_div(l.cols.max(1)).unwrap_or(0);
        let PreparedBatch { tile, activations, scales, lut } =
            self.prepare_batch(x, out.len(), budget, l.rows.max(1))?;
        let stride = l.cols * l.bits / 8;
        let groups = l.cols / l.group;
        let mut q = Vec::new();
        let mut s = Vec::new();
        let mut ch = vec![0; tile * 4];
        let mut dots = vec![0i32; tile * tokens];
        let qname = format!("{}.weight", self.prefix);
        let sname = format!("{}.weight_s_rel", self.prefix);
        let cname = format!("{}.weight_s_channel", self.prefix);
        let q_off = c.tensor_file_offset(&qname)?;
        let s_off = c.tensor_file_offset(&sname)?;
        let checkpoint_id = c.instance_id();
        for base in (0..l.rows).step_by(tile) {
            let n = (l.rows - base).min(tile);
            c.read_range_cached(&cname, (base * 4) as u64, &mut ch[..n * 4])?;
            let plan =
                crate::packed_gpu::PackedPlan::new(n as u32, l.cols as u32, l.bits as u32, l.group as u32, budget)?;
            let key = crate::packed_gpu::PackedTileKey {
                checkpoint_id,
                weight_offset: q_off + (base * stride) as u64,
                scale_offset: s_off + (base * groups) as u64,
                rows: n as u32,
                cols: l.cols as u32,
                bits: l.bits as u32,
                group: l.group as u32,
            };
            if backend.has_resident(&key) {
                backend.execute_resident(key, plan, None, None, &activations, &lut, &mut dots[..n * tokens])?;
            } else {
                if q.len() < tile * stride {
                    q.resize(tile * stride, 0);
                    s.resize(tile * groups, 0);
                }
                c.read_range(&qname, (base * stride) as u64, &mut q[..n * stride])?;
                c.read_range(&sname, (base * groups) as u64, &mut s[..n * groups])?;
                if s[..n * groups].iter().any(|&v| v >= 127 && v != 128) {
                    return Err(invalid());
                }
                backend.execute_resident(
                    key,
                    plan,
                    Some(&q[..n * stride]),
                    Some(&s[..n * groups]),
                    &activations,
                    &lut,
                    &mut dots[..n * tokens],
                )?;
            }
            scale_dots_into(n, base, l.rows, &ch, &scales, &dots, out)?;
        }
        Ok(())
    }
    /// Compute a sorted union of selected output rows. The original row and
    /// rotation coordinates are preserved; omitted rows remain zero. Read each
    /// bounded contiguous tile span once, compact it in-place, and upload only
    /// the selected rows. No cache alias with a contiguous resident tile.
    pub fn batch_selected_with_backend(
        &self, c: &mut Checkpoint, x: &[f32], selected: &[usize],
        out: &mut [f32], budget: usize, backend: &mut dyn crate::packed_gpu::PackedBackend,
    ) -> Result<(), Error> {
        let l = self.layout;
        if selected.is_empty() || selected.last().is_some_and(|&r| r >= l.rows)
            || selected.windows(2).any(|w| w[0] >= w[1]) { return Err(invalid()); }
        let tokens = x.len().checked_div(l.cols.max(1)).unwrap_or(0);
        let PreparedBatch { tile, activations, scales, lut } =
            self.prepare_batch(x, out.len(), budget, 4096)?;
        let stride = l.cols * l.bits / 8;
        let groups = l.cols / l.group;
        let mut q = vec![0; tile * stride];
        let mut s = vec![0; tile * groups];
        let mut ch = vec![0; tile * 4];
        let mut dots = vec![0i32; tile * tokens];
        let qname = format!("{}.weight", self.prefix);
        let sname = format!("{}.weight_s_rel", self.prefix);
        let cname = format!("{}.weight_s_channel", self.prefix);
        out.fill(0.);
        let mut start = 0;
        while start < selected.len() {
            let base = selected[start];
            let end = start + selected[start..].partition_point(|&r| r - base < tile);
            let span = selected[end-1] - base + 1;
            let n = end - start;
            c.read_range(&qname, (base * stride) as u64, &mut q[..span * stride])?;
            c.read_range(&sname, (base * groups) as u64, &mut s[..span * groups])?;
            c.read_range_cached(&cname, (base * 4) as u64, &mut ch[..span * 4])?;
            for (j, &r) in selected[start..end].iter().enumerate() {
                let src = r - base;
                q.copy_within(src*stride..(src+1)*stride, j*stride);
                s.copy_within(src*groups..(src+1)*groups, j*groups);
                ch.copy_within(src*4..(src+1)*4, j*4);
            }
            let plan = crate::packed_gpu::PackedPlan::new(n as u32, l.cols as u32, l.bits as u32, l.group as u32, budget)?;
            if s[..n*groups].iter().any(|&v| v >= 127 && v != 128) { return Err(invalid()); }
            backend.execute(plan, &q[..n*stride], &s[..n*groups], &activations, &lut, &mut dots[..n*tokens])?;
            for (j, &r) in selected[start..end].iter().enumerate() {
                let channel = f32::from_le_bytes(ch[j*4..j*4+4].try_into().unwrap());
                if !channel.is_finite() || channel < 0. { return Err(invalid()); }
                for (t, &scale) in scales.iter().enumerate() {
                    let v = dots[t*n+j] as f32 * (channel*scale);
                    if !v.is_finite() { return Err(invalid()); }
                    out[t*l.rows+r] = v;
                }
            }
            start = end;
        }
        Ok(())
    }
    /// Export one exact shared row pool, in original sorted row coordinates.
    /// Copies packed bytes and all quantization metadata without requantization.
    /// Caller owns the output file transaction.
    pub fn export_row_pool(&self, c:&mut Checkpoint, selected:&[usize],
                           out:&mut impl std::io::Write) -> Result<(),Error> {
        let l=self.layout;
        if selected.is_empty() || selected.last().is_some_and(|&r|r>=l.rows)
            || selected.windows(2).any(|w|w[0]>=w[1]) {return Err(invalid());}
        let mut header=serde_json::Map::new();
        let mut offset=0u64;
        let mut entries=Vec::new();
        for suffix in ["comfy_quant","weight","weight_s_rel","weight_s_channel","weight_codebook"] {
            let key=format!("{}.{suffix}",self.prefix);
            let Some(info)=c.tensors().get(&key) else {
                if suffix=="weight_codebook" && l.bits==6 {continue;}return Err(Error::Missing);
            };
            let row_data=matches!(suffix,"weight"|"weight_s_rel"|"weight_s_channel");
            let stride=if row_data{info.bytes()/l.rows as u64}else{info.bytes()};
            let bytes=if row_data{stride.checked_mul(selected.len() as u64).ok_or(Error::Budget)?}else{stride};
            let mut shape=info.shape.clone();if row_data{shape[0]=selected.len();}
            let end=offset.checked_add(bytes).ok_or(Error::Budget)?;
            header.insert(key.clone(),serde_json::json!({"dtype":info.dtype,"shape":shape,"data_offsets":[offset,end]}));
            entries.push((key,row_data,stride));offset=end;
        }
        let end=offset.checked_add(selected.len() as u64*4).ok_or(Error::Budget)?;
        header.insert("more.row_ids".into(),serde_json::json!({"dtype":"U32","shape":[selected.len()],"data_offsets":[offset,end]}));
        let mut raw=serde_json::to_vec(&header)?;
        while raw.len()%8!=0{raw.push(b' ');}
        out.write_all(&(raw.len() as u64).to_le_bytes())?;out.write_all(&raw)?;
        for (key,row_data,stride) in entries{
            let stride=usize::try_from(stride).map_err(|_|Error::Budget)?;
            if stride==0||stride>2<<20{return Err(Error::Budget);}
            if !row_data{
                let mut buf=vec![0;stride];c.read_range(&key,0,&mut buf)?;out.write_all(&buf)?;
                continue;
            }
            let tile=(2<<20)/stride;
            let mut buf=vec![0;tile*stride];let mut start=0;
            while start<selected.len(){
                let base=selected[start];
                let end=start+selected[start..].partition_point(|&r|r-base<tile);
                let span=selected[end-1]-base+1;
                c.read_range(&key,(base*stride)as u64,&mut buf[..span*stride])?;
                for &r in &selected[start..end]{
                    let i=(r-base)*stride;out.write_all(&buf[i..i+stride])?;
                }
                start=end;
            }
        }
        for &r in selected{out.write_all(&u32::try_from(r).map_err(|_|Error::Budget)?.to_le_bytes())?;}
        Ok(())
    }
    /// Export a bounded, real-weight qualification fixture. No expanded weight matrix.
    /// RPKGPU1: 5 u32 LE (N,K,bits,group,tokens), packed weights, scales, LUT,
    /// channel scales, then per token: i8 activation, f32 activation scale, CPU f32 results.
    pub fn export_gpu_fixture(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        out: &mut impl std::io::Write,
        budget: usize,
    ) -> Result<(), Error> {
        self.export_gpu_fixture_rows(c, x, self.layout.rows, out, budget)
    }
    /// Export a prefix of real packed rows for low-bandwidth remote qualification.
    pub fn export_gpu_fixture_rows(
        &self, c: &mut Checkpoint, x: &[f32], rows: usize,
        out: &mut impl std::io::Write, budget: usize,
    ) -> Result<(), Error> {
        if rows == 0 || rows > self.layout.rows { return Err(invalid()); }
        let l = Layout { rows, ..self.layout };
        if x.is_empty() || !x.len().is_multiple_of(l.cols) || x.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let tokens = x.len() / l.cols;
        if tokens > 4 {
            return Err(invalid());
        }
        let plan = crate::packed_gpu::PackedPlan::new(
            u32::try_from(l.rows).map_err(|_| Error::Budget)?,
            u32::try_from(l.cols).map_err(|_| Error::Budget)?,
            l.bits as u32,
            l.group as u32,
            budget,
        )?;
        let overhead = l
            .cols
            .checked_mul(6)
            .and_then(|v| v.checked_add(l.rows.checked_mul(8)?))
            .and_then(|v| v.checked_add(2 * 1024 * 1024))
            .ok_or(Error::Budget)?;
        if plan.device_bytes.checked_add(overhead).is_none_or(|v| v > budget) {
            return Err(Error::Budget);
        }
        let mut q = vec![0; plan.weight_bytes];
        let mut s = vec![0; plan.scale_bytes];
        let mut ch = vec![0; l.rows * 4];
        c.read_range(&format!("{}.weight", self.prefix), 0, &mut q)?;
        c.read_range(&format!("{}.weight_s_rel", self.prefix), 0, &mut s)?;
        c.read_range(&format!("{}.weight_s_channel", self.prefix), 0, &mut ch)?;
        let mut lut = [[0i8; 64]; 256];
        for (raw, table) in lut.iter_mut().enumerate().take(127) {
            let rel = fp8(raw as u8);
            for (j, v) in table.iter_mut().enumerate().take(1 << l.bits) {
                let level = self.codebook.as_ref().map_or(j as f32 - 32., |t| t[j]);
                *v = (level * rel).round_ties_even().clamp(-127., 127.) as i8;
            }
        }
        out.write_all(b"RPKGPU1\n")?;
        for v in [plan.rows, plan.cols, plan.bits, plan.group, tokens as u32] {
            out.write_all(&v.to_le_bytes())?;
        }
        out.write_all(&q)?;
        out.write_all(&s)?;
        for table in &lut {
            out.write_all(&table.map(|v| v as u8))?;
        }
        out.write_all(&ch)?;
        drop(q);
        drop(s);
        drop(ch);
        for row in x.chunks_exact(l.cols) {
            let mut xr = row.to_vec();
            rotate(&mut xr);
            if xr.iter().any(|v| !v.is_finite()) {
                return Err(invalid());
            }
            let scale = (xr.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.).max(1e-30);
            let a: Vec<u8> = xr.iter().map(|v| (v / scale).round_ties_even().clamp(-127., 127.) as i8 as u8).collect();
            out.write_all(&a)?;
            out.write_all(&scale.to_le_bytes())?;
            let expected = self.forward(c, row, 0, l.rows, 2 * 1024 * 1024)?;
            for v in expected {
                out.write_all(&v.to_le_bytes())?;
            }
        }
        Ok(())
    }
    /// Single activation row, bounded output rows. No dense weight or INT8 matrix allocation.
    pub fn forward(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        start: usize,
        count: usize,
        budget: usize,
    ) -> Result<Vec<f32>, Error> {
        self.forward_inner(c, x, start, count, budget, false)
    }
    /// Compare four-product device ABI emulation with the scalar packed reference.
    pub fn qualify_gpu_host(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        start: usize,
        count: usize,
        budget: usize,
    ) -> Result<Vec<f32>, Error> {
        self.forward_inner(c, x, start, count, budget, true)
    }
    fn forward_inner(
        &self,
        c: &mut Checkpoint,
        x: &[f32],
        start: usize,
        count: usize,
        budget: usize,
        qualify: bool,
    ) -> Result<Vec<f32>, Error> {
        let l = self.layout;
        if x.len() != l.cols || x.iter().any(|v| !v.is_finite()) || start.checked_add(count).is_none_or(|n| n > l.rows)
        {
            return Err(invalid());
        }
        let row_bytes = l.cols * l.bits / 8;
        let groups = l.cols / l.group;
        let row_cost = row_bytes + groups + 8;
        // Account for activation scratch, output and the per-layer scale LUT.
        let fixed = l
            .cols
            .checked_mul(5)
            .and_then(|n| n.checked_add(count.checked_mul(4)?))
            .and_then(|n| n.checked_add(256 * 64))
            .ok_or(Error::Budget)?;
        let batch = budget.checked_sub(fixed).ok_or(Error::Budget)? / row_cost;
        if count == 0 {
            return Ok(Vec::new());
        }
        if batch == 0 {
            return Err(Error::Budget);
        }
        let batch = batch.min(count).min(256);
        let mut xr = x.to_vec();
        rotate(&mut xr);
        if xr.iter().any(|v| !v.is_finite()) {
            return Err(invalid());
        }
        let scale = (xr.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0).max(1e-30);
        let a: Vec<i8> = xr.iter().map(|v| (v / scale).round_ties_even().clamp(-127.0, 127.0) as i8).collect();
        drop(xr);
        let mut lut = [[0i8; 64]; 256];
        for (raw, table) in lut.iter_mut().enumerate().take(127) {
            let rel = fp8(raw as u8);
            for (j, v) in table.iter_mut().enumerate().take(1 << l.bits) {
                let level = self.codebook.as_ref().map_or(j as f32 - 32.0, |t| t[j]);
                *v = (level * rel).round_ties_even().clamp(-127.0, 127.0) as i8;
            }
        }
        let mut q = vec![0; batch * row_bytes];
        let mut s = vec![0; batch * groups];
        let mut ch = vec![0; batch * 4];
        let mut out = Vec::with_capacity(count);
        let qname = format!("{}.weight", self.prefix);
        let sname = format!("{}.weight_s_rel", self.prefix);
        let cname = format!("{}.weight_s_channel", self.prefix);
        for base in (start..start + count).step_by(batch) {
            let n = (start + count - base).min(batch);
            c.read_range(&qname, (base * row_bytes) as u64, &mut q[..n * row_bytes])?;
            c.read_range(&sname, (base * groups) as u64, &mut s[..n * groups])?;
            c.read_range(&cname, (base * 4) as u64, &mut ch[..n * 4])?;
            let emulated = if qualify {
                let plan =
                    crate::packed_gpu::PackedPlan::new(n as u32, l.cols as u32, l.bits as u32, l.group as u32, budget)?;
                Some(crate::packed_gpu::emulate(plan, &q[..n * row_bytes], &s[..n * groups], &a, lut.as_flattened())?)
            } else {
                None
            };
            for row in 0..n {
                let channel = f32::from_le_bytes(ch[row * 4..row * 4 + 4].try_into().unwrap());
                if !channel.is_finite() || channel < 0.0 {
                    return Err(invalid());
                }
                let qr = &q[row * row_bytes..(row + 1) * row_bytes];
                let sr = &s[row * groups..(row + 1) * groups];
                let acc = dot(qr, sr, &a, &lut, l)?;
                if emulated.as_ref().is_some_and(|v| v[row] != acc) {
                    return Err(Error::Invalid("GPU host emulation mismatch"));
                }
                let v = acc as f32 * (channel * scale);
                if !v.is_finite() {
                    return Err(invalid());
                }
                out.push(v);
            }
        }
        Ok(out)
    }
}
fn dot(q: &[u8], s: &[u8], a: &[i8], lut: &[[i8; 64]; 256], l: Layout) -> Result<i32, Error> {
    // Max K=131072: 127*127*K < i32::MAX.
    let mut acc = 0i32;
    for (g, &raw) in s.iter().enumerate() {
        if raw >= 127 && raw != 128 {
            return Err(invalid());
        }
        let table = &lut[if raw == 128 { 0 } else { raw as usize }];
        let base = g * l.group;
        if l.bits == 4 {
            for (j, &byte) in q[base / 2..(base + l.group) / 2].iter().enumerate() {
                let col = base + j * 2;
                acc += i32::from(a[col]) * i32::from(table[(byte & 15) as usize]);
                acc += i32::from(a[col + 1]) * i32::from(table[(byte >> 4) as usize]);
            }
        } else {
            for col in base..base + l.group {
                let code =
                    ((q[col / 2] >> (4 * (col % 2))) & 15) | (((q[l.cols / 2 + col / 4] >> (2 * (col % 4))) & 3) << 4);
                acc += i32::from(a[col]) * i32::from(table[code as usize]);
            }
        }
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_dot_matches_scalar_reference() {
        for bits in [4, 6] {
            for group in [16, 32] {
                let l = Layout { rows: 1, cols: 256, bits, group };
                let q: Vec<u8> = (0..256 * bits / 8).map(|i| (i * 73 + 11) as u8).collect();
                let a: Vec<i8> = (0..256).map(|i| ((i * 31 % 255) as i16 - 127) as i8).collect();
                let s: Vec<u8> = (0..256 / group).map(|i| (i * 11 % 127) as u8).collect();
                let mut lut = [[0i8; 64]; 256];
                for (raw, table) in lut.iter_mut().enumerate().take(127) {
                    for (j, v) in table.iter_mut().enumerate().take(1 << bits) {
                        *v = ((j as f32 - (1 << (bits - 1)) as f32) * fp8(raw as u8))
                            .round_ties_even()
                            .clamp(-127.0, 127.0) as i8;
                    }
                }
                let expected = (0..256)
                    .map(|col| {
                        let mut code = if col % 2 == 0 { q[col / 2] & 15 } else { q[col / 2] >> 4 };
                        if bits == 6 {
                            code |= ((q[128 + col / 4] >> (2 * (col % 4))) & 3) << 4;
                        }
                        i32::from(a[col]) * i32::from(lut[s[col / group] as usize][code as usize])
                    })
                    .sum::<i32>();
                assert_eq!(dot(&q, &s, &a, &lut, l).unwrap(), expected);
                let mut bad = s.clone();
                bad[0] = 127;
                assert!(dot(&q, &bad, &a, &lut, l).is_err());
            }
        }
    }
    struct EmulatedBackend;
    impl crate::packed_gpu::PackedBackend for EmulatedBackend {
        fn execute(
            &mut self,
            plan: crate::packed_gpu::PackedPlan,
            w: &[u8],
            s: &[u8],
            a: &[i8],
            lut: &[[i8; 64]; 256],
            out: &mut [i32],
        ) -> Result<(), Error> {
            let k = plan.cols as usize;
            let n = plan.rows as usize;
            if k == 0 || n == 0 || !a.len().is_multiple_of(k) || (a.len() / k).checked_mul(n) != Some(out.len()) {
                return Err(Error::Invalid("emulated batch shape"));
            }
            for (acts, dst) in a.chunks(2 * k).zip(out.chunks_mut(2 * n)) {
                if acts.len() == 2 * k {
                    crate::packed_gpu::emulate_pair_into(
                        plan,
                        w,
                        s,
                        [&acts[..k], &acts[k..]],
                        lut.as_flattened(),
                        dst,
                    )?;
                } else {
                    crate::packed_gpu::emulate_into(plan, w, s, acts, lut.as_flattened(), dst)?;
                }
            }
            Ok(())
        }
    }
    struct FailingBackend;
    impl crate::packed_gpu::PackedBackend for FailingBackend {
        fn execute(
            &mut self,
            _: crate::packed_gpu::PackedPlan,
            _: &[u8],
            _: &[u8],
            _: &[i8],
            _: &[[i8; 64]; 256],
            _: &mut [i32],
        ) -> Result<(), Error> {
            Err(Error::Invalid("injected backend error"))
        }
    }
    fn write_test_packed_checkpoint(path: &std::path::Path, rows: usize, cols: usize) {
        use std::io::Write;
        let quant = br#"{"format":"asym_w4a8_int8","group_size":16,"convrot":true,"convrot_groupsize":256}"#;
        let w: Vec<u8> = (0..rows * cols / 2).map(|i| (i * 53 + 7) as u8).collect();
        let s: Vec<u8> = (0..rows * cols / 16).map(|i| (i * 11 % 60 + 20) as u8).collect();
        let ch: Vec<u8> = (0..rows).flat_map(|r| ((r as f32 + 1.0) * 0.01).to_le_bytes()).collect();
        let cb: Vec<u8> = (0..16).flat_map(|i| ((i as f32 - 7.5) * 0.25).to_le_bytes()).collect();
        let entries: [(&str, &str, Vec<usize>, &[u8]); 5] = [
            ("p.comfy_quant", "U8", vec![quant.len()], quant),
            ("p.weight", "I8", vec![rows, cols / 2], &w),
            ("p.weight_s_rel", "F8_E4M3", vec![rows, cols / 16], &s),
            ("p.weight_s_channel", "F32", vec![rows], &ch),
            ("p.weight_codebook", "F32", vec![16], &cb),
        ];
        let mut hdr = serde_json::Map::new();
        let mut off = 0u64;
        for (name, dtype, shape, bytes) in &entries {
            let end = off + bytes.len() as u64;
            hdr.insert(
                (*name).to_string(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [off, end]}),
            );
            off = end;
        }
        let hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(hdr)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        for (_, _, _, bytes) in entries {
            f.write_all(bytes).unwrap();
        }
    }
    #[test]
    fn packed_backend_emulated_and_fail_closed() {
        let path = std::env::temp_dir().join(format!("rupokar_packed_backend_{}.safetensors", std::process::id()));
        write_test_packed_checkpoint(&path, 8, 256);
        let mut c = Checkpoint::open(&path, 1024 * 1024).unwrap();
        let p = PackedLinear::open(&mut c, "p").unwrap();
        let x: Vec<f32> = (0..512).map(|i| ((i * 19 % 127) as f32 - 63.0) / 64.0).collect();
        let mut cpu = vec![0f32; 16];
        let mut gpu = vec![0f32; 16];
        p.batch_into(&mut c, &x, &mut cpu, 1024 * 1024).unwrap();
        let mut emu = EmulatedBackend;
        p.batch_with(&mut c, &x, &mut gpu, 1024 * 1024, |plan, w, s, a, lut, out| {
            crate::packed_gpu::PackedBackend::execute(&mut emu, plan, w, s, a, lut, out)
        })
        .unwrap();
        assert_eq!(cpu, gpu);
        let mut fail = FailingBackend;
        let err = p
            .batch_with(&mut c, &x, &mut gpu, 1024 * 1024, |plan, w, s, a, lut, out| {
                crate::packed_gpu::PackedBackend::execute(&mut fail, plan, w, s, a, lut, out)
            })
            .unwrap_err();
        assert!(matches!(err, Error::Invalid("injected backend error")));
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn shared_row_pool_preserves_packed_outputs() {
        let path = std::env::temp_dir().join(format!("rupokar_pool_source_{}.safetensors",std::process::id()));
        let pool = std::env::temp_dir().join(format!("rupokar_pool_compact_{}.safetensors",std::process::id()));
        write_test_packed_checkpoint(&path,17,256);
        let mut c=Checkpoint::open(&path,1<<20).unwrap();
        let p=PackedLinear::open(&mut c,"p").unwrap();
        let ids=[0,2,7,16];
        let mut bytes=Vec::new();p.export_row_pool(&mut c,&ids,&mut bytes).unwrap();
        assert!(p.export_row_pool(&mut c,&[2,2],&mut Vec::new()).is_err());
        std::fs::write(&pool,&bytes).unwrap();
        let mut cp=Checkpoint::open(&pool,1<<20).unwrap();
        let f=PackedLinear::open(&mut cp,"p").unwrap();
        let x:Vec<f32>=(0..768).map(|i|((i*19%127)as f32-63.)/64.).collect();
        let mut a=vec![0.;51];let mut b=vec![0.;12];
        p.batch_into(&mut c,&x,&mut a,1<<20).unwrap();
        f.batch_into(&mut cp,&x,&mut b,1<<20).unwrap();
        for t in 0..3{for(j,&r)in ids.iter().enumerate(){assert_eq!(a[t*17+r],b[t*4+j]);}}
        let mut raw=[0u8;16];cp.read_range("more.row_ids",0,&mut raw).unwrap();
        assert_eq!(raw.chunks_exact(4).map(|b|u32::from_le_bytes(b.try_into().unwrap())as usize).collect::<Vec<_>>(),ids);
        drop(c);drop(cp);let _=std::fs::remove_file(path);let _=std::fs::remove_file(pool);
    }
    #[test]
    fn selected_rows_match_full_and_reject_invalid() {
        let path = std::env::temp_dir().join(format!("rupokar_selected_{}.safetensors", std::process::id()));
        write_test_packed_checkpoint(&path, 17, 256);
        let mut c = Checkpoint::open(&path, 1<<20).unwrap();
        let p = PackedLinear::open(&mut c,"p").unwrap();
        let x:Vec<f32>=(0..768).map(|i|((i*19%127)as f32-63.)/64.).collect();
        let mut expected=vec![0.;51];let mut got=vec![0.;51];
        p.batch_into(&mut c,&x,&mut expected,1<<20).unwrap();
        let selected=[0,2,5,9,16];
        p.batch_selected_with_backend(&mut c,&x,&selected,&mut got,19000,&mut EmulatedBackend).unwrap();
        for t in 0..3{for r in 0..17{assert_eq!(got[t*17+r],if selected.contains(&r){expected[t*17+r]}else{0.});}}
        for bad in [&[][..],&[2,2],&[5,2],&[17]]{
            assert!(p.batch_selected_with_backend(&mut c,&x,bad,&mut got,1<<20,&mut EmulatedBackend).is_err());
        }
        assert!(p.batch_selected_with_backend(&mut c,&x,&selected,&mut got,1<<20,&mut FailingBackend).is_err());
        drop(c);let _=std::fs::remove_file(path);
    }
    #[derive(Default)]
    struct MockResidentBackend {
        cache: std::collections::HashMap<crate::packed_gpu::PackedTileKey, (Vec<u8>, Vec<u8>)>,
        hits: usize,
        misses: usize,
    }
    impl crate::packed_gpu::PackedBackend for MockResidentBackend {
        fn execute(
            &mut self,
            plan: crate::packed_gpu::PackedPlan,
            w: &[u8],
            s: &[u8],
            a: &[i8],
            lut: &[[i8; 64]; 256],
            out: &mut [i32],
        ) -> Result<(), Error> {
            let k = plan.cols as usize;
            let n = plan.rows as usize;
            for (act, dst) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                dst.copy_from_slice(&crate::packed_gpu::emulate(plan, w, s, act, lut.as_flattened())?);
            }
            Ok(())
        }
        fn has_resident(&self, key: &crate::packed_gpu::PackedTileKey) -> bool {
            self.cache.contains_key(key)
        }
        fn execute_resident(
            &mut self,
            key: crate::packed_gpu::PackedTileKey,
            plan: crate::packed_gpu::PackedPlan,
            w: Option<&[u8]>,
            s: Option<&[u8]>,
            a: &[i8],
            lut: &[[i8; 64]; 256],
            out: &mut [i32],
        ) -> Result<(), Error> {
            let (cw, cs) = if let Some(entry) = self.cache.get(&key) {
                assert!(w.is_none() && s.is_none());
                self.hits += 1;
                entry
            } else {
                self.misses += 1;
                let entry = (w.unwrap().to_vec(), s.unwrap().to_vec());
                self.cache.entry(key).or_insert(entry)
            };
            let k = plan.cols as usize;
            let n = plan.rows as usize;
            for (act, dst) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
                dst.copy_from_slice(&crate::packed_gpu::emulate(plan, cw, cs, act, lut.as_flattened())?);
            }
            Ok(())
        }
    }
    #[test]
    fn packed_resident_cache_hits_on_second_call() {
        let path = std::env::temp_dir().join(format!("rupokar_packed_res_{}.safetensors", std::process::id()));
        write_test_packed_checkpoint(&path, 8, 256);
        let mut c = Checkpoint::open(&path, 1024 * 1024).unwrap();
        let p = PackedLinear::open(&mut c, "p").unwrap();
        let x: Vec<f32> = (0..512).map(|i| ((i * 23 % 127) as f32 - 63.0) / 64.0).collect();
        let mut cpu = vec![0f32; 16];
        let mut pass1 = vec![0f32; 16];
        let mut pass2 = vec![0f32; 16];
        let mut pass3 = vec![0f32; 16];
        p.batch_into(&mut c, &x, &mut cpu, 1024 * 1024).unwrap();
        let mut mock = MockResidentBackend::default();
        p.batch_with_backend(&mut c, &x, &mut pass1, 1024 * 1024, &mut mock).unwrap();
        assert_eq!((mock.misses, mock.hits), (1, 0));
        assert_eq!(cpu, pass1);
        p.batch_with_backend(&mut c, &x, &mut pass2, 1024 * 1024, &mut mock).unwrap();
        assert_eq!((mock.misses, mock.hits), (1, 1));
        assert_eq!(cpu, pass2);
        // Smaller budget yields 2x4-row tiles with distinct keys and zero stale aliasing.
        p.batch_with_backend(&mut c, &x, &mut pass3, 18600, &mut mock).unwrap();
        assert_eq!((mock.misses, mock.hits), (3, 1));
        assert_eq!(cpu, pass3);
        let _ = std::fs::remove_file(path);
    }
    #[test]
    fn packed_cache_distinguishes_same_header_checkpoints() {
        let a = std::env::temp_dir().join(format!("rupokar_packed_identity_a_{}.safetensors", std::process::id()));
        let b = std::env::temp_dir().join(format!("rupokar_packed_identity_b_{}.safetensors", std::process::id()));
        write_test_packed_checkpoint(&a, 8, 256);
        let mut first = Checkpoint::open(&a, 1024 * 1024).unwrap();
        let mut bytes = std::fs::read(&a).unwrap();
        let start = first.tensor_file_offset("p.weight").unwrap() as usize;
        for value in &mut bytes[start..start + 8 * 256 / 2] {
            *value ^= 0xff;
        }
        std::fs::write(&b, bytes).unwrap();
        let mut second = Checkpoint::open(&b, 1024 * 1024).unwrap();
        assert_eq!(first.header_sha256(), second.header_sha256());
        assert_eq!(first.file_len(), second.file_len());
        assert_ne!(first.instance_id(), second.instance_id());
        let reopened = Checkpoint::open(&a, 1024 * 1024).unwrap();
        assert_ne!(first.instance_id(), reopened.instance_id());
        let x: Vec<f32> = (0..512).map(|i| ((i * 23 % 127) as f32 - 63.0) / 64.0).collect();
        let mut backend = MockResidentBackend::default();
        let mut reference = [[0f32; 16]; 2];
        for (i, c) in [&mut first, &mut second].into_iter().enumerate() {
            let p = PackedLinear::open(c, "p").unwrap();
            p.batch_into(c, &x, &mut reference[i], 1024 * 1024).unwrap();
            for _ in 0..2 {
                let mut actual = [0f32; 16];
                p.batch_with_backend(c, &x, &mut actual, 1024 * 1024, &mut backend).unwrap();
                assert_eq!(actual, reference[i]);
            }
        }
        assert_ne!(reference[0], reference[1]);
        assert_eq!((backend.misses, backend.hits), (2, 2));
        drop((first, second, reopened));
        std::fs::remove_file(a).unwrap();
        std::fs::remove_file(b).unwrap();
    }
}
