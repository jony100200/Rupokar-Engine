//! Fused Ojon ConvRot packed-weight integer dot kernels.
//! Host supplies rotated/quantized activations and the exact FP8-scale/codebook LUT.
//! The output is an i32 dot; channel and activation scaling is a separate operation.
use crate::checkpoint::Error;
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedPlan {
    pub rows: u32,
    pub cols: u32,
    pub bits: u32,
    pub group: u32,
    pub weight_bytes: usize,
    pub scale_bytes: usize,
    pub device_bytes: usize,
}
impl PackedPlan {
    pub fn new(rows: u32, cols: u32, bits: u32, group: u32, budget: usize) -> Result<Self, Error> {
        if rows == 0
            || cols == 0
            || cols > 131068
            || !cols.is_multiple_of(256)
            || !matches!(bits, 4 | 6)
            || !matches!(group, 16 | 32)
        {
            return Err(Error::Invalid("packed GPU shape"));
        }
        let k = cols as usize;
        let n = rows as usize;
        let weight_bytes = n.checked_mul(k * bits as usize / 8).ok_or(Error::Budget)?;
        let scale_bytes = n.checked_mul(k / group as usize).ok_or(Error::Budget)?;
        if weight_bytes > u32::MAX as usize || scale_bytes > u32::MAX as usize {
            return Err(Error::Budget);
        }
        let device_bytes = weight_bytes
            .checked_add(scale_bytes)
            .and_then(|v| v.checked_add(k))
            .and_then(|v| v.checked_add(n.checked_mul(4)?))
            .and_then(|v| v.checked_add(16384))
            .ok_or(Error::Budget)?;
        if device_bytes > budget {
            return Err(Error::Budget);
        }
        Ok(Self { rows, cols, bits, group, weight_bytes, scale_bytes, device_bytes })
    }
    pub fn validate(self, w: &[u8], s: &[u8], a: &[i8], lut: &[i8]) -> Result<(), Error> {
        if Self::new(self.rows, self.cols, self.bits, self.group, usize::MAX)? != self {
            return Err(Error::Invalid("forged packed plan"));
        }
        if w.len() != self.weight_bytes
            || s.len() != self.scale_bytes
            || a.len() != self.cols as usize
            || lut.len() != 16384
            || s.iter().any(|&v| v >= 127 && v != 128)
            || lut[..64].iter().any(|&v| v != 0)
        {
            return Err(Error::Invalid("packed GPU inputs"));
        }
        Ok(())
    }
}
fn variant(bits: u32, group: u32) -> Result<(), Error> {
    PackedPlan::new(1, 256, bits, group, usize::MAX).map(|_| ())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedTileKey {
    pub checkpoint_id: u64,
    pub weight_offset: u64,
    pub scale_offset: u64,
    pub rows: u32,
    pub cols: u32,
    pub bits: u32,
    pub group: u32,
}

#[derive(Default)]
pub(crate) struct CachedHostTile {
    pub(crate) w: Vec<u8>,
    pub(crate) s: Vec<u8>,
}
impl CachedHostTile {
    pub(crate) fn bytes(&self) -> usize {
        self.w.capacity() + self.s.capacity()
    }
    #[cfg(any(test, all(feature = "cuda", any(target_os = "linux", windows))))]
    pub(crate) fn resize(&mut self, plan: PackedPlan) -> Result<(), Error> {
        self.w.try_reserve_exact(plan.weight_bytes.saturating_sub(self.w.len())).map_err(|_| Error::Budget)?;
        self.s.try_reserve_exact(plan.scale_bytes.saturating_sub(self.s.len())).map_err(|_| Error::Budget)?;
        self.w.resize(plan.weight_bytes, 0);
        self.s.resize(plan.scale_bytes, 0);
        Ok(())
    }
}

pub trait PackedBackend {
    fn execute(
        &mut self,
        plan: PackedPlan,
        w: &[u8],
        s: &[u8],
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error>;
    fn has_resident(&self, _key: &PackedTileKey) -> bool {
        false
    }
    #[allow(clippy::too_many_arguments)]
    fn execute_resident(
        &mut self,
        _key: PackedTileKey,
        plan: PackedPlan,
        w: Option<&[u8]>,
        s: Option<&[u8]>,
        a: &[i8],
        lut: &[[i8; 64]; 256],
        out: &mut [i32],
    ) -> Result<(), Error> {
        let (Some(w), Some(s)) = (w, s) else {
            return Err(Error::Invalid("missing resident packed tile"));
        };
        self.execute(plan, w, s, a, lut, out)
    }
}

fn ptx_batch_n(bits: u32, group: u32, tile_tokens: u32, entry: &str) -> Result<String, Error> {
    variant(bits, group)?;
    if !matches!(tile_tokens, 4 | 16) {
        return Err(Error::Invalid("unsupported batch token tile"));
    }
    let gshift = group.trailing_zeros();
    let tok_shift = tile_tokens.trailing_zeros();
    let mut s = format!(
        r#".version 6.4
.target sm_61
.address_size 64
.visible .entry {entry}(
 .param .u64 weights, .param .u64 scales, .param .u64 activations, .param .u64 table, .param .u64 output,
 .param .u32 rows, .param .u32 cols, .param .u32 tokens
){{
 .shared .align 4 .b8 smem[8192];
 .reg .pred %p<4>;
 .reg .b32 %r<34>;
 .reg .b32 %acc<{tile_tokens}>;
 .reg .b64 %d<24>;
 ld.param.u64 %d0,[weights];
 ld.param.u64 %d1,[scales];
 ld.param.u64 %d2,[activations];
 ld.param.u64 %d3,[table];
 ld.param.u64 %d4,[output];
 ld.param.u32 %r0,[rows];
 ld.param.u32 %r1,[cols];
 ld.param.u32 %r2,[tokens];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ntid.x;
 mad.lo.u32 %r6,%r4,%r5,%r3;
 mov.u32 %r7,%ctaid.y;
 shl.b32 %r8,%r7,{tok_shift};
 mov.u64 %d15,smem;
 mov.u32 %r10,%r3;
 LUT_LOAD:
 setp.ge.u32 %p0,%r10,2048;
 @%p0 bra LUT_DONE;
 mul.wide.u32 %d8,%r10,4;
 add.u64 %d9,%d3,%d8;
 ld.global.u32 %r11,[%d9];
 add.u64 %d10,%d15,%d8;
 st.shared.u32 [%d10],%r11;
 add.u32 %r10,%r10,128;
 bra LUT_LOAD;
 LUT_DONE:
 bar.sync 0;
 setp.ge.u32 %p0,%r6,%r0;
 @%p0 bra DONE;
 setp.ge.u32 %p0,%r8,%r2;
 @%p0 bra DONE;
 sub.u32 %r9,%r2,%r8;
 mul.lo.u32 %r10,%r1,{bits};
 shr.u32 %r10,%r10,3;
 mul.wide.u32 %d5,%r6,%r10;
 add.u64 %d5,%d0,%d5;
 shr.u32 %r11,%r1,{gshift};
 mul.wide.u32 %d6,%r6,%r11;
 add.u64 %d6,%d1,%d6;
 shr.u32 %r12,%r1,1;
 cvt.u64.u32 %d7,%r12;
 add.u64 %d7,%d5,%d7;
 mul.wide.u32 %d8,%r8,%r1;
 add.u64 %d20,%d2,%d8;
 cvt.u64.u32 %d21,%r1;
 mov.u32 %r14,0;
"#
    );
    for t in 0..tile_tokens {
        writeln!(s, " mov.u32 %acc{t},0;").unwrap();
    }
    if tile_tokens == 16 {
        s.push_str(" setp.ge.u32 %p0,%r9,16;\n @%p0 bra FAST_LOOP;\n");
        emit_packed_k_loop(&mut s, bits, gshift, tile_tokens, "LOOP", false);
        emit_packed_k_loop(&mut s, bits, gshift, tile_tokens, "FAST_LOOP", true);
    } else {
        emit_packed_k_loop(&mut s, bits, gshift, tile_tokens, "LOOP", false);
    }
    s.push_str(
        r#" STORE:
 mul.wide.u32 %d8,%r8,%r0;
 cvt.u64.u32 %d9,%r6;
 add.u64 %d8,%d8,%d9;
 shl.b64 %d8,%d8,2;
 add.u64 %d8,%d4,%d8;
 st.global.u32 [%d8],%acc0;
 cvt.u64.u32 %d9,%r0;
 shl.b64 %d9,%d9,2;
"#,
    );
    for t in 1..tile_tokens {
        writeln!(
            s,
            " setp.gt.u32 %p0,%r9,{t};\n @!%p0 bra DONE;\n add.u64 %d8,%d8,%d9;\n st.global.u32 [%d8],%acc{t};"
        )
        .unwrap();
    }
    s.push_str(" DONE:\n ret;\n}\n");
    Ok(s)
}

fn emit_packed_k_loop(s: &mut String, bits: u32, gshift: u32, tile_tokens: u32, label: &str, fast: bool) {
    s.push_str(&format!(
        r#" {label}:
 setp.ge.u32 %p0,%r14,%r1;
 @%p0 bra STORE;
 shr.u32 %r15,%r14,{gshift};
 cvt.u64.u32 %d8,%r15;
 add.u64 %d8,%d6,%d8;
 ld.global.u8 %r16,[%d8];
 and.b32 %r16,%r16,127;
 shl.b32 %r16,%r16,6;
 shr.u32 %r17,%r14,1;
 cvt.u64.u32 %d8,%r17;
 add.u64 %d8,%d5,%d8;
 ld.global.u32 %r18,[%d8];
 ld.global.u32 %r19,[%d8+4];
"#
    ));
    if bits == 6 {
        s.push_str(
            " shr.u32 %r17,%r14,2;\n cvt.u64.u32 %d8,%r17;\n add.u64 %d8,%d7,%d8;\n ld.global.u32 %r20,[%d8];\n",
        );
    }
    for q in 0..4usize {
        let low_reg = if q < 2 { "%r18" } else { "%r19" };
        let low_base = (q % 2) * 16;
        for j in 0..4usize {
            writeln!(s, " bfe.u32 %r21,{low_reg},{},4;", low_base + j * 4).unwrap();
            if bits == 6 {
                writeln!(
                    s,
                    " bfe.u32 %r22,%r20,{},2;\n shl.b32 %r22,%r22,4;\n or.b32 %r21,%r21,%r22;",
                    (q * 4 + j) * 2
                )
                .unwrap();
            }
            writeln!(
                s,
                " add.u32 %r21,%r21,%r16;\n cvt.u64.u32 %d8,%r21;\n add.u64 %d8,%d15,%d8;\n ld.shared.u8 %r23,[%d8];"
            )
            .unwrap();
            if j == 0 {
                s.push_str(" mov.u32 %r28,%r23;\n");
            } else {
                writeln!(s, " shl.b32 %r23,%r23,{};\n or.b32 %r28,%r28,%r23;", j * 8).unwrap();
            }
        }
        if q == 0 {
            s.push_str(" cvt.u64.u32 %d8,%r14;\n");
        } else {
            writeln!(s, " add.u32 %r29,%r14,{};\n cvt.u64.u32 %d8,%r29;", q * 4).unwrap();
        }
        s.push_str(" add.u64 %d22,%d20,%d8;\n ld.global.u32 %r30,[%d22];\n dp4a.s32.s32 %acc0,%r28,%r30,%acc0;\n");
        for t in 1..tile_tokens {
            if fast {
                writeln!(
                    s,
                    " add.u64 %d22,%d22,%d21;\n ld.global.u32 %r30,[%d22];\n dp4a.s32.s32 %acc{t},%r28,%r30,%acc{t};"
                )
                .unwrap();
            } else {
                writeln!(
                    s,
                    " setp.gt.u32 %p1,%r9,{t};\n selp.u64 %d10,%d21,0,%p1;\n add.u64 %d22,%d22,%d10;\n ld.global.u32 %r30,[%d22];\n dp4a.s32.s32 %acc{t},%r28,%r30,%acc{t};"
                )
                .unwrap();
            }
        }
    }
    writeln!(s, " add.u32 %r14,%r14,16;\n bra {label};").unwrap();
}

/// Batched device ABI (up to 4 tokens/CTA, shared-memory LUT, K unrolled by 16):
/// pointers weights, relative scales, i8 activations [tokens, cols], i8 LUT, i32 output [tokens, rows]; u32 rows, cols, tokens.
pub fn ptx_batch(bits: u32, group: u32) -> Result<String, Error> {
    ptx_batch_n(bits, group, 4, "rupokar_packed_dot_batch")
}

/// Wide batched device ABI (up to 16 tokens/CTA, shared-memory LUT, K unrolled by 16).
pub fn ptx_batch16(bits: u32, group: u32) -> Result<String, Error> {
    ptx_batch_n(bits, group, 16, "rupokar_packed_dot_batch16")
}

/// Cooperative-SMEM wide batched device ABI (up to 32 tokens/CTA, LUT + 512B activation tile in SMEM).
pub fn ptx_batch32(bits: u32, group: u32) -> Result<String, Error> {
    variant(bits, group)?;
    let gshift = group.trailing_zeros();
    let mut s = format!(
        r#".version 6.4
.target sm_61
.address_size 64
.visible .entry rupokar_packed_dot_batch32(
 .param .u64 weights, .param .u64 scales, .param .u64 activations, .param .u64 table, .param .u64 output,
 .param .u32 rows, .param .u32 cols, .param .u32 tokens
){{
 .shared .align 4 .b8 smem[8704];
 .reg .pred %p<4>;
 .reg .b32 %r<34>;
 .reg .b32 %acc<32>;
 .reg .b64 %d<24>;
 ld.param.u64 %d0,[weights];
 ld.param.u64 %d1,[scales];
 ld.param.u64 %d2,[activations];
 ld.param.u64 %d3,[table];
 ld.param.u64 %d4,[output];
 ld.param.u32 %r0,[rows];
 ld.param.u32 %r1,[cols];
 ld.param.u32 %r2,[tokens];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ntid.x;
 mad.lo.u32 %r6,%r4,%r5,%r3;
 mov.u32 %r7,%ctaid.y;
 shl.b32 %r8,%r7,5;
 mov.u64 %d15,smem;
 mov.u32 %r10,%r3;
 LUT_LOAD:
 setp.ge.u32 %p0,%r10,2048;
 @%p0 bra LUT_DONE;
 mul.wide.u32 %d8,%r10,4;
 add.u64 %d9,%d3,%d8;
 ld.global.u32 %r11,[%d9];
 add.u64 %d10,%d15,%d8;
 st.shared.u32 [%d10],%r11;
 add.u32 %r10,%r10,128;
 bra LUT_LOAD;
 LUT_DONE:
 bar.sync 0;
 setp.ge.u32 %p0,%r8,%r2;
 @%p0 bra DONE;
 setp.lt.u32 %p2,%r6,%r0;
 sub.u32 %r9,%r2,%r8;
 mul.lo.u32 %r10,%r1,{bits};
 shr.u32 %r10,%r10,3;
 mul.wide.u32 %d5,%r6,%r10;
 add.u64 %d5,%d0,%d5;
 shr.u32 %r11,%r1,{gshift};
 mul.wide.u32 %d6,%r6,%r11;
 add.u64 %d6,%d1,%d6;
 shr.u32 %r12,%r1,1;
 cvt.u64.u32 %d7,%r12;
 add.u64 %d7,%d5,%d7;
 mul.wide.u32 %d8,%r8,%r1;
 add.u64 %d20,%d2,%d8;
 add.u64 %d16,%d15,8192;
 shr.u32 %r31,%r3,2;
 and.b32 %r32,%r3,3;
 shl.b32 %r32,%r32,2;
 setp.lt.u32 %p3,%r31,%r9;
 mul.wide.u32 %d8,%r31,%r1;
 add.u64 %d17,%d20,%d8;
 cvt.u64.u32 %d8,%r32;
 add.u64 %d17,%d17,%d8;
 shl.b32 %r33,%r3,2;
 cvt.u64.u32 %d8,%r33;
 add.u64 %d18,%d16,%d8;
 mov.u32 %r14,0;
"#
    );
    for t in 0..32usize {
        writeln!(s, " mov.u32 %acc{t},0;").unwrap();
    }
    s.push_str(&format!(
        r#" LOOP:
 setp.ge.u32 %p0,%r14,%r1;
 @%p0 bra STORE_CHECK;
 mov.u32 %r30,0;
 @%p3 cvt.u64.u32 %d8,%r14;
 @%p3 add.u64 %d8,%d17,%d8;
 @%p3 ld.global.u32 %r30,[%d8];
 st.shared.u32 [%d18],%r30;
 bar.sync 0;
 @!%p2 bra NEXT_K;
 shr.u32 %r15,%r14,{gshift};
 cvt.u64.u32 %d8,%r15;
 add.u64 %d8,%d6,%d8;
 ld.global.u8 %r16,[%d8];
 and.b32 %r16,%r16,127;
 shl.b32 %r16,%r16,6;
 shr.u32 %r17,%r14,1;
 cvt.u64.u32 %d8,%r17;
 add.u64 %d8,%d5,%d8;
 ld.global.u32 %r18,[%d8];
 ld.global.u32 %r19,[%d8+4];
"#
    ));
    if bits == 6 {
        s.push_str(
            " shr.u32 %r17,%r14,2;\n cvt.u64.u32 %d8,%r17;\n add.u64 %d8,%d7,%d8;\n ld.global.u32 %r20,[%d8];\n",
        );
    }
    for q in 0..4usize {
        let low_reg = if q < 2 { "%r18" } else { "%r19" };
        let low_base = (q % 2) * 16;
        for j in 0..4usize {
            writeln!(s, " bfe.u32 %r21,{low_reg},{},4;", low_base + j * 4).unwrap();
            if bits == 6 {
                writeln!(
                    s,
                    " bfe.u32 %r22,%r20,{},2;\n shl.b32 %r22,%r22,4;\n or.b32 %r21,%r21,%r22;",
                    (q * 4 + j) * 2
                )
                .unwrap();
            }
            writeln!(
                s,
                " add.u32 %r21,%r21,%r16;\n cvt.u64.u32 %d8,%r21;\n add.u64 %d8,%d15,%d8;\n ld.shared.u8 %r23,[%d8];"
            )
            .unwrap();
            if j == 0 {
                s.push_str(" mov.u32 %r28,%r23;\n");
            } else {
                writeln!(s, " shl.b32 %r23,%r23,{};\n or.b32 %r28,%r28,%r23;", j * 8).unwrap();
            }
        }
        for g in (0..32usize).step_by(4) {
            for k in 0..4usize {
                let off = (g + k) * 16 + q * 4;
                writeln!(s, " ld.shared.u32 %r{},[%d16+{off}];", 24 + k).unwrap();
            }
            for k in 0..4usize {
                writeln!(s, " dp4a.s32.s32 %acc{},%r28,%r{},%acc{};", g + k, 24 + k, g + k).unwrap();
            }
        }
    }
    s.push_str(
        r#" NEXT_K:
 bar.sync 0;
 add.u32 %r14,%r14,16;
 bra LOOP;
 STORE_CHECK:
 @!%p2 bra DONE;
 mul.wide.u32 %d8,%r8,%r0;
 cvt.u64.u32 %d9,%r6;
 add.u64 %d8,%d8,%d9;
 shl.b64 %d8,%d8,2;
 add.u64 %d8,%d4,%d8;
 st.global.u32 [%d8],%acc0;
 cvt.u64.u32 %d9,%r0;
 shl.b64 %d9,%d9,2;
"#,
    );
    for t in 1..32usize {
        writeln!(
            s,
            " setp.gt.u32 %p0,%r9,{t};\n @!%p0 bra DONE;\n add.u64 %d8,%d8,%d9;\n st.global.u32 [%d8],%acc{t};"
        )
        .unwrap();
    }
    s.push_str(" DONE:\n ret;\n}\n");
    Ok(s)
}

/// Device ABI: pointers weights, relative scales, i8 activations, i8 LUT, i32 output; u32 rows, cols.
pub fn ptx(bits: u32, group: u32) -> Result<String, Error> {
    variant(bits, group)?;
    let mut s = format!(
        r#".version 6.4
.target sm_61
.address_size 64
.visible .entry rupokar_packed_dot(
 .param .u64 weights, .param .u64 scales, .param .u64 activations, .param .u64 table, .param .u64 output,
 .param .u32 rows, .param .u32 cols
){{
 .reg .pred %p;
 .reg .b32 %r<32>;
 .reg .b64 %d<16>;
 ld.param.u64 %d0,[weights];
 ld.param.u64 %d1,[scales];
 ld.param.u64 %d2,[activations];
 ld.param.u64 %d3,[table];
 ld.param.u64 %d4,[output];
 ld.param.u32 %r0,[rows];
 ld.param.u32 %r1,[cols];
 mov.u32 %r2,%ctaid.x;
 mov.u32 %r3,%ntid.x;
 mov.u32 %r4,%tid.x;
 mad.lo.u32 %r2,%r2,%r3,%r4;
 setp.ge.u32 %p,%r2,%r0;
 @%p bra DONE;
 mul.lo.u32 %r3,%r1,{bits};
 shr.u32 %r3,%r3,3;
 mul.wide.u32 %d5,%r2,%r3;
 add.u64 %d5,%d0,%d5;
 shr.u32 %r4,%r1,{gshift};
 mul.wide.u32 %d6,%r2,%r4;
 add.u64 %d6,%d1,%d6;
 shr.u32 %r9,%r1,1;
 cvt.u64.u32 %d9,%r9;
 add.u64 %d9,%d5,%d9;
 mov.u32 %r5,0;
 mov.u32 %r6,0;
 LOOP:
 setp.ge.u32 %p,%r5,%r1;
 @%p bra STORE;
 shr.u32 %r7,%r5,1;
 cvt.u64.u32 %d7,%r7;
 add.u64 %d7,%d5,%d7;
 ld.global.u16 %r10,[%d7];
 shr.u32 %r8,%r5,{gshift};
 cvt.u64.u32 %d8,%r8;
 add.u64 %d8,%d6,%d8;
 ld.global.u8 %r11,[%d8];
 and.b32 %r11,%r11,127;
 shl.b32 %r11,%r11,6;
 mov.u32 %r12,0;
"#,
        gshift = group.trailing_zeros()
    );
    if bits == 6 {
        s.push_str(" shr.u32 %r7,%r5,2;\n cvt.u64.u32 %d7,%r7;\n add.u64 %d7,%d9,%d7;\n ld.global.u8 %r13,[%d7];\n");
    }
    for j in 0..4 {
        writeln!(s, " bfe.u32 %r14,%r10,{},4;", j * 4).unwrap();
        if bits == 6 {
            writeln!(s, " bfe.u32 %r15,%r13,{},2;\n shl.b32 %r15,%r15,4;\n or.b32 %r14,%r14,%r15;", j * 2).unwrap();
        }
        writeln!(s," add.u32 %r14,%r14,%r11;\n cvt.u64.u32 %d10,%r14;\n add.u64 %d10,%d3,%d10;\n ld.global.u8 %r16,[%d10];\n shl.b32 %r16,%r16,{};\n or.b32 %r12,%r12,%r16;",j*8).unwrap();
    }
    s.push_str(
        r#" cvt.u64.u32 %d11,%r5;
 add.u64 %d11,%d2,%d11;
 ld.global.u32 %r17,[%d11];
 dp4a.s32.s32 %r6,%r12,%r17,%r6;
 add.u32 %r5,%r5,4;
 bra LOOP;
 STORE:
 mul.wide.u32 %d12,%r2,4;
 add.u64 %d12,%d4,%d12;
 st.global.u32 [%d12],%r6;
 DONE:
 ret;
}
"#,
    );
    Ok(s)
}

/// Level Zero OpenCL SPIR-V assembly; scalar reference with no dense weight buffer.
pub fn spirv(bits: u32, group: u32) -> Result<String, Error> {
    variant(bits, group)?;
    let mut s = r#"OpCapability Addresses
OpCapability Kernel
OpCapability Int64
OpMemoryModel Physical64 OpenCL
OpEntryPoint Kernel %kernel "rupokar_packed_dot" %gid
OpDecorate %gid BuiltIn GlobalInvocationId
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%u64 = OpTypeInt 64 0
%v3 = OpTypeVector %u64 3
%in = OpTypePointer Input %v3
%ptr = OpTypePointer CrossWorkgroup %u32
%ft = OpTypeFunction %void %ptr %ptr %ptr %ptr %ptr %u32 %u32
"#
    .to_owned();
    for v in [0, 1, 2, 3, 4, 6, 7, 8, 15, 16, 24, 32, 63, 64, 127, 128, 255] {
        writeln!(s, "%c{v} = OpConstant %u32 {v}").unwrap();
    }
    s.push_str(
        r#"%gid = OpVariable %in Input
%kernel = OpFunction %void None %ft
%w = OpFunctionParameter %ptr
%sc = OpFunctionParameter %ptr
%a = OpFunctionParameter %ptr
%lut = OpFunctionParameter %ptr
%out = OpFunctionParameter %ptr
%rows = OpFunctionParameter %u32
%cols = OpFunctionParameter %u32
%entry = OpLabel
%ids = OpLoad %v3 %gid
%id64 = OpCompositeExtract %u64 %ids 0
%id = OpUConvert %u32 %id64
%valid = OpULessThan %bool %id %rows
OpBranchConditional %valid %setup %done
%setup = OpLabel
"#,
    );
    writeln!(s,"%nb = OpIMul %u32 %cols %c{bits}\n%rb = OpShiftRightLogical %u32 %nb %c3\n%wb = OpIMul %u32 %id %rb\n%groups = OpUDiv %u32 %cols %c{group}\n%sb = OpIMul %u32 %id %groups").unwrap();
    s.push_str(
        r#"OpBranch %loop
%loop = OpLabel
%i = OpPhi %u32 %c0 %setup %next %body
%sum = OpPhi %u32 %c0 %setup %nsum %body
%more = OpULessThan %bool %i %cols
OpBranchConditional %more %body %store
%body = OpLabel
%loidx = OpShiftRightLogical %u32 %i %c1
%loaddr = OpIAdd %u32 %wb %loidx
"#,
    );
    // Read a byte through a u32 buffer, in little-endian order.
    fn byte(s: &mut String, name: &str, ptr: &str, idx: &str) {
        writeln!(s,"%{name}wi = OpShiftRightLogical %u32 %{idx} %c2\n%{name}p = OpPtrAccessChain %ptr %{ptr} %{name}wi\n%{name}word = OpLoad %u32 %{name}p Aligned 4\n%{name}bi = OpBitwiseAnd %u32 %{idx} %c3\n%{name}sh = OpIMul %u32 %{name}bi %c8\n%{name}sr = OpShiftRightLogical %u32 %{name}word %{name}sh\n%{name} = OpBitwiseAnd %u32 %{name}sr %c255").unwrap();
    }
    byte(&mut s, "low", "w", "loaddr");
    s.push_str(
        r#"%odd = OpBitwiseAnd %u32 %i %c1
%nsh = OpIMul %u32 %odd %c4
%nl = OpShiftRightLogical %u32 %low %nsh
%lo = OpBitwiseAnd %u32 %nl %c15
"#,
    );
    let code = if bits == 6 {
        s.push_str(
            r#"%half = OpShiftRightLogical %u32 %cols %c1
%hbase = OpIAdd %u32 %wb %half
%hiidx = OpShiftRightLogical %u32 %i %c2
%hiaddr = OpIAdd %u32 %hbase %hiidx
"#,
        );
        byte(&mut s, "high", "w", "hiaddr");
        s.push_str(
            r#"%hpos = OpBitwiseAnd %u32 %i %c3
%hshift = OpIMul %u32 %hpos %c2
%hr = OpShiftRightLogical %u32 %high %hshift
%hm = OpBitwiseAnd %u32 %hr %c3
%hs = OpShiftLeftLogical %u32 %hm %c4
%code = OpBitwiseOr %u32 %lo %hs
"#,
        );
        "code"
    } else {
        "lo"
    };
    writeln!(s, "%g = OpUDiv %u32 %i %c{group}\n%si = OpIAdd %u32 %sb %g").unwrap();
    byte(&mut s, "scale", "sc", "si");
    writeln!(s, "%sm = OpBitwiseAnd %u32 %scale %c127\n%tb = OpIMul %u32 %sm %c64\n%ti = OpIAdd %u32 %tb %{code}")
        .unwrap();
    byte(&mut s, "weight", "lut", "ti");
    byte(&mut s, "act", "a", "i");
    s.push_str(
        r#"%wx = OpBitwiseXor %u32 %weight %c128
%ws = OpISub %u32 %wx %c128
%ax = OpBitwiseXor %u32 %act %c128
%as = OpISub %u32 %ax %c128
%prod = OpIMul %u32 %ws %as
%nsum = OpIAdd %u32 %sum %prod
%next = OpIAdd %u32 %i %c1
OpBranch %loop
%store = OpLabel
%op = OpPtrAccessChain %ptr %out %id
OpStore %op %sum Aligned 4
OpBranch %done
%done = OpLabel
OpReturn
OpFunctionEnd
"#,
    );
    Ok(s)
}
/// Host emulation of the CUDA four-product packing, independent of the existing scalar dot.
pub fn emulate(p: PackedPlan, w: &[u8], s: &[u8], a: &[i8], lut: &[i8]) -> Result<Vec<i32>, Error> {
    p.validate(w, s, a, lut)?;
    let k = p.cols as usize;
    let stride = k * p.bits as usize / 8;
    let groups = k / p.group as usize;
    let mut out = Vec::with_capacity(p.rows as usize);
    for (row, scales) in w.chunks_exact(stride).zip(s.chunks_exact(groups)) {
        let mut sum = 0i32;
        for (j, acts) in a.as_chunks::<4>().0.iter().enumerate() {
            let lows = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]);
            let highs = if p.bits == 6 { row[k / 2 + j] } else { 0 };
            let raw = scales[j * 4 / p.group as usize] & 127;
            let mut packed = [0i8; 4];
            for (i, v) in packed.iter_mut().enumerate() {
                let code = ((lows >> (i * 4)) & 15) as usize | ((((highs >> (i * 2)) & 3) as usize) << 4);
                *v = lut[raw as usize * 64 + code];
            }
            sum += acts.iter().zip(packed).map(|(&a, b)| i32::from(a) * i32::from(b)).sum::<i32>();
        }
        out.push(sum);
    }
    Ok(out)
}
/// Destination-first host reference for a packed tile. The original
/// `emulate` remains a separate four-product oracle for GPU qualification.
pub fn emulate_into(p: PackedPlan, w: &[u8], s: &[u8], a: &[i8], lut: &[i8], out: &mut [i32]) -> Result<(), Error> {
    p.validate(w, s, a, lut)?;
    if out.len() != p.rows as usize {
        return Err(Error::Invalid("packed GPU output"));
    }
    match (p.bits, p.group) {
        (4, 16) => emulate_groups::<4, 16>(p, w, s, a, lut, out),
        (4, 32) => emulate_groups::<4, 32>(p, w, s, a, lut, out),
        (6, 16) => emulate_groups::<6, 16>(p, w, s, a, lut, out),
        (6, 32) => emulate_groups::<6, 32>(p, w, s, a, lut, out),
        _ => return Err(Error::Invalid("packed GPU variant")),
    }
    Ok(())
}
fn emulate_groups<const B: usize, const G: usize>(
    p: PackedPlan,
    w: &[u8],
    s: &[u8],
    a: &[i8],
    lut: &[i8],
    out: &mut [i32],
) {
    let k = p.cols as usize;
    let stride = k * B / 8;
    let groups = k / G;
    for ((row, sc), dst) in w.chunks_exact(stride).zip(s.chunks_exact(groups)).zip(out) {
        let (lo, hi) = row.split_at(k / 2);
        let mut sum = 0i32;
        for (g, (&scale, acts)) in sc.iter().zip(a.as_chunks::<G>().0).enumerate() {
            let scale = (scale & 127) as usize;
            // Admission proves that the entire zero-scale LUT row is zero.
            if scale == 0 {
                continue;
            }
            let table = &lut[scale * 64..scale * 64 + 64];
            let low = &lo[g * (G / 2)..(g + 1) * (G / 2)];
            let high = if B == 6 { &hi[g * (G / 4)..(g + 1) * (G / 4)] } else { &[] };
            for (j, (&b, aa)) in low.iter().zip(acts.as_chunks::<2>().0).enumerate() {
                let (h0, h1) = if B == 6 {
                    let v = high[j / 2] >> ((j % 2) * 4);
                    (((v & 3) as usize) << 4, (((v >> 2) & 3) as usize) << 4)
                } else {
                    (0, 0)
                };
                sum += i32::from(table[h0 | (b & 15) as usize]) * i32::from(aa[0])
                    + i32::from(table[h1 | (b >> 4) as usize]) * i32::from(aa[1]);
            }
        }
        *dst = sum;
    }
}
/// Two token-major output rows from one traversal of the packed weights.
/// No allocation; decode every weight once for both activations.
pub fn emulate_pair_into(
    p: PackedPlan,
    w: &[u8],
    s: &[u8],
    a: [&[i8]; 2],
    lut: &[i8],
    out: &mut [i32],
) -> Result<(), Error> {
    p.validate(w, s, a[0], lut)?;
    if a[1].len() != p.cols as usize || (p.rows as usize).checked_mul(2) != Some(out.len()) {
        return Err(Error::Invalid("packed GPU pair shape"));
    }
    match (p.bits, p.group) {
        (4, 16) => emulate_pair_groups::<4, 16>(p, w, s, a, lut, out),
        (4, 32) => emulate_pair_groups::<4, 32>(p, w, s, a, lut, out),
        (6, 16) => emulate_pair_groups::<6, 16>(p, w, s, a, lut, out),
        (6, 32) => emulate_pair_groups::<6, 32>(p, w, s, a, lut, out),
        _ => return Err(Error::Invalid("packed GPU variant")),
    }
    Ok(())
}
fn emulate_pair_groups<const B: usize, const G: usize>(
    p: PackedPlan,
    w: &[u8],
    s: &[u8],
    a: [&[i8]; 2],
    lut: &[i8],
    out: &mut [i32],
) {
    let k = p.cols as usize;
    let (o0, o1) = out.split_at_mut(p.rows as usize);
    for (((row, sc), d0), d1) in w.chunks_exact(k * B / 8).zip(s.chunks_exact(k / G)).zip(o0).zip(o1) {
        let (lo, hi) = row.split_at(k / 2);
        let (mut x, mut y) = (0i32, 0i32);
        for (g, ((&scale, aa), bb)) in sc.iter().zip(a[0].as_chunks::<G>().0).zip(a[1].as_chunks::<G>().0).enumerate() {
            let v = (scale & 127) as usize;
            if v == 0 {
                continue;
            }
            let tab = &lut[v * 64..v * 64 + 64];
            let low = &lo[g * (G / 2)..(g + 1) * (G / 2)];
            let high = if B == 6 { &hi[g * (G / 4)..(g + 1) * (G / 4)] } else { &[] };
            for (j, ((&b, a), c)) in low.iter().zip(aa.as_chunks::<2>().0).zip(bb.as_chunks::<2>().0).enumerate() {
                let (h0, h1) = if B == 6 {
                    let v = high[j / 2] >> ((j % 2) * 4);
                    (((v & 3) as usize) << 4, (((v >> 2) & 3) as usize) << 4)
                } else {
                    (0, 0)
                };
                let w0 = i32::from(tab[h0 | (b & 15) as usize]);
                let w1 = i32::from(tab[h1 | (b >> 4) as usize]);
                x += w0 * i32::from(a[0]) + w1 * i32::from(a[1]);
                y += w0 * i32::from(c[0]) + w1 * i32::from(c[1]);
            }
        }
        *d0 = x;
        *d1 = y;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streaming_tile_reuses_capacity() {
        let large = PackedPlan::new(128, 5376, 6, 16, usize::MAX).unwrap();
        let small = PackedPlan::new(17, 256, 4, 32, usize::MAX).unwrap();
        let mut tile = CachedHostTile::default();
        tile.resize(large).unwrap();
        let initial = (tile.w.as_ptr(), tile.s.as_ptr(), tile.bytes());
        for i in 0..1024 {
            let p = if i % 2 == 0 { small } else { large };
            tile.resize(p).unwrap();
            assert_eq!((tile.w.as_ptr(), tile.s.as_ptr(), tile.bytes()), initial);
            assert_eq!((tile.w.len(), tile.s.len()), (p.weight_bytes, p.scale_bytes));
            tile.w.fill(i as u8);
            tile.s.fill((i % 126) as u8);
        }
        assert_eq!(std::mem::size_of::<PackedTileKey>(), 40);
    }
    #[test]
    fn pair_matches_independent_reference_and_rejects_bad_shapes() {
        for bits in [4, 6] {
            for group in [16, 32] {
                for (rows, cols) in [(1, 256), (7, 1024), (1, 130816)] {
                    let p = PackedPlan::new(rows, cols, bits, group, 2 << 20).unwrap();
                    let w: Vec<_> = (0..p.weight_bytes).map(|i| (i * 73 + 31) as u8).collect();
                    let a: Vec<_> = (0..cols as usize).map(|i| (i * 37 + 19) as i8).collect();
                    let b = vec![-128i8; cols as usize];
                    let lut: Vec<_> = (0..16384).map(|i| if i < 64 { 0 } else { (i * 11 + 7) as i8 }).collect();
                    for sparse in [false, true] {
                        let mut s: Vec<_> = (0..p.scale_bytes)
                            .map(|i| if sparse && i % 4 == 0 { 128 } else { (1 + i * 13 % 126) as u8 })
                            .collect();
                        let mut expect = emulate(p, &w, &s, &a, &lut).unwrap();
                        expect.extend(emulate(p, &w, &s, &b, &lut).unwrap());
                        let mut out = vec![i32::MIN; 2 * rows as usize];
                        emulate_pair_into(p, &w, &s, [&a, &b], &lut, &mut out).unwrap();
                        assert_eq!(out, expect);
                        assert!(emulate_pair_into(p, &w, &s, [&a, &b[..1]], &lut, &mut out).is_err());
                        assert!(emulate_pair_into(p, &w, &s, [&a, &b], &lut, &mut out[..1]).is_err());
                        s[0] = 127;
                        assert!(emulate_pair_into(p, &w, &s, [&a, &b], &lut, &mut out).is_err());
                    }
                }
            }
        }
    }
    #[test]
    fn destination_first_matches_original_oracle() {
        for bits in [4, 6] {
            for group in [16, 32] {
                for (rows, cols) in [(1, 256), (7, 1024), (1, 130816)] {
                    let p = PackedPlan::new(rows, cols, bits, group, 2 << 20).unwrap();
                    let w: Vec<_> = (0..p.weight_bytes).map(|i| (i * 73 + 31) as u8).collect();
                    let a: Vec<_> = (0..cols as usize).map(|i| (i * 37 + 19) as i8).collect();
                    let mut lut: Vec<_> = (0..16384).map(|i| if i < 64 { 0 } else { (i * 11 + 7) as i8 }).collect();
                    for sparse in [false, true] {
                        let mut s: Vec<_> = (0..p.scale_bytes)
                            .map(|i| if sparse && i % 4 == 0 { 128 } else { (1 + i * 13 % 126) as u8 })
                            .collect();
                        let expected = emulate(p, &w, &s, &a, &lut).unwrap();
                        let mut actual = vec![i32::MIN; rows as usize];
                        emulate_into(p, &w, &s, &a, &lut, &mut actual).unwrap();
                        assert_eq!(actual, expected);
                        assert!(emulate_into(p, &w, &s, &a, &lut, &mut []).is_err());
                        s[0] = 127;
                        assert!(emulate_into(p, &w, &s, &a, &lut, &mut actual).is_err());
                        s.fill(128);
                        emulate_into(p, &w, &s, &a, &lut, &mut actual).unwrap();
                        assert!(actual.iter().all(|&v| v == 0));
                        lut[0] = 1;
                        assert!(emulate_into(p, &w, &s, &a, &lut, &mut actual).is_err());
                        lut[0] = 0;
                    }
                }
            }
        }
    }
    #[test]
    fn variants_and_budget() {
        for bits in [4, 6] {
            for group in [16, 32] {
                let p = PackedPlan::new(7, 256, bits, group, 100000).unwrap();
                assert!(ptx(bits, group).unwrap().contains("dp4a.s32.s32"));
                let batch = ptx_batch(bits, group).unwrap();
                assert!(batch.contains("rupokar_packed_dot_batch"));
                assert!(batch.contains("smem[8192]"));
                assert!(batch.contains("bar.sync 0"));
                assert!(batch.contains("ld.shared.u8"));
                assert!(batch.contains("dp4a.s32.s32"));
                let batch16 = ptx_batch16(bits, group).unwrap();
                assert!(batch16.contains("rupokar_packed_dot_batch16"));
                assert!(batch16.contains("%acc15"));
                assert!(batch16.contains("FAST_LOOP:"));
                let batch32 = ptx_batch32(bits, group).unwrap();
                assert!(batch32.contains("rupokar_packed_dot_batch32"));
                assert!(batch32.contains("smem[8704]"));
                assert!(batch32.contains("STORE_CHECK:"));
                assert!(batch32.contains("%acc31"));
                assert!(spirv(bits, group).unwrap().contains("OpPtrAccessChain"));
                assert!(PackedPlan::new(7, 256, bits, group, p.device_bytes - 1).is_err());
            }
        }
        assert!(ptx(8, 16).is_err());
        assert!(ptx_batch(8, 16).is_err());
        assert!(ptx_batch16(8, 16).is_err());
        assert!(ptx_batch32(8, 16).is_err());
    }
    #[test]
    fn packed_plan_checked_bounds() {
        assert!(PackedPlan::new(0, 256, 4, 16, usize::MAX).is_err());
        assert!(PackedPlan::new(1, 0, 4, 16, usize::MAX).is_err());
        assert!(PackedPlan::new(1, 300, 4, 16, usize::MAX).is_err());
        assert!(PackedPlan::new(1, 256, 5, 16, usize::MAX).is_err());
        assert!(PackedPlan::new(1, 256, 4, 64, usize::MAX).is_err());
        assert!(PackedPlan::new(u32::MAX, 131068, 6, 16, usize::MAX).is_err());
    }
}
