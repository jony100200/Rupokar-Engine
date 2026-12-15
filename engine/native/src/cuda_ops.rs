//! Hand-authored PTX compute kernels for full-GPU H3 transformer execution:
//! RMSNorm/AdaLN modulation, Kronecker ConvRot + symmetric INT8 quantization,
//! packed dot float dequantization, Q/K RMSNorm + RoPE, online-softmax attention,
//! SwiGLU, gated residual add, and streamed F32/BF16/F16 dense GEMM.

use std::fmt::Write;

const ONE_F64: &str = "0d3FF0000000000000";
const ZERO_F64: &str = "0d0000000000000000";

fn emit_header(s: &mut String) {
    s.push_str(".version 6.4\n.target sm_61\n.address_size 64\n\n");
}

fn emit_tree_reduce_f64(s: &mut String, prefix: &str, tid: &str, smem_base: &str, mut stride: u32) {
    while stride >= 1 {
        writeln!(
            s,
            " setp.lt.u32 %p0,{tid},{stride};\n @!%p0 bra {prefix}_N{stride};\n add.u32 %r_idx,{tid},{stride};\n mul.wide.u32 %rd_o,%r_idx,8;\n add.u64 %rd_p,{smem_base},%rd_o;\n ld.shared.f64 %fd_b,[%rd_p];\n mul.wide.u32 %rd_o,{tid},8;\n add.u64 %rd_p,{smem_base},%rd_o;\n ld.shared.f64 %fd_a,[%rd_p];\n add.rn.f64 %fd_a,%fd_a,%fd_b;\n st.shared.f64 [%rd_p],%fd_a;\n{prefix}_N{stride}:\n bar.sync 0;"
        )
        .unwrap();
        stride /= 2;
    }
}

fn emit_tree_reduce_f32(s: &mut String, prefix: &str, tid: &str, smem_base: &str, op: &str, mut stride: u32) {
    while stride >= 1 {
        writeln!(
            s,
            " setp.lt.u32 %p0,{tid},{stride};\n @!%p0 bra {prefix}_N{stride};\n add.u32 %r_idx,{tid},{stride};\n mul.wide.u32 %rd_o,%r_idx,4;\n add.u64 %rd_p,{smem_base},%rd_o;\n ld.shared.f32 %f_b,[%rd_p];\n mul.wide.u32 %rd_o,{tid},4;\n add.u64 %rd_p,{smem_base},%rd_o;\n ld.shared.f32 %f_a,[%rd_p];\n {op} %f_a,%f_a,%f_b;\n st.shared.f32 [%rd_p],%f_a;\n{prefix}_N{stride}:\n bar.sync 0;"
        )
        .unwrap();
        stride /= 2;
    }
}

// Range reduction around nearest integer multiple of ln(2), then a
// degree-16 Taylor polynomial on [-ln(2)/2, ln(2)/2]. The two-piece ln2
// avoids cancellation. The double result is rounded at the same points as
// the reference, without approximate single-precision ex2.
fn emit_exp64(s: &mut String) {
    s.push_str(
        r#".func (.param .f64 result) rpk_exp64(.param .f64 arg) {
 .reg .pred %p<2>;
 .reg .b32 %r<4>;
 .reg .b64 %rd<3>;
 .reg .f64 %d<6>;
 ld.param.f64 %d0,[arg];
 setp.lt.f64 %p0,%d0,0dC087500000000000;
 @%p0 bra EX_ZERO;
 setp.gt.f64 %p0,%d0,0d40862E42FEFA39EF;
 @%p0 bra EX_INF;
 mul.rn.f64 %d1,%d0,0d3FF71547652B82FE;
 cvt.rni.s32.f64 %r0,%d1;
 cvt.rn.f64.s32 %d1,%r0;
 neg.f64 %d1,%d1;
 fma.rn.f64 %d2,%d1,0d3FE62E42FEE00000,%d0;
 fma.rn.f64 %d2,%d1,0d3DEA39EF35793C76,%d2;
"#,
    );
    let mut factorial = 1.0_f64;
    let mut coefficients = [1.0_f64; 17];
    for (k, c) in coefficients.iter_mut().enumerate().skip(1) {
        factorial *= k as f64;
        *c = 1.0 / factorial;
    }
    writeln!(s, " mov.f64 %d3,0d{:016X};", coefficients[16].to_bits()).unwrap();
    for &c in coefficients[..16].iter().rev() {
        writeln!(s, " fma.rn.f64 %d3,%d3,%d2,0d{:016X};", c.to_bits()).unwrap();
    }
    s.push_str(
        r#" max.s32 %r1,%r0,-1022;
 min.s32 %r1,%r1,1023;
 sub.s32 %r2,%r0,%r1;
 add.s32 %r1,%r1,1023;
 add.s32 %r2,%r2,1023;
 cvt.u64.u32 %rd0,%r1;
 cvt.u64.u32 %rd1,%r2;
 shl.b64 %rd0,%rd0,52;
 shl.b64 %rd1,%rd1,52;
 mov.b64 %d4,%rd0;
 mov.b64 %d5,%rd1;
 mul.rn.f64 %d3,%d3,%d5;
 mul.rn.f64 %d3,%d3,%d4;
 st.param.f64 [result],%d3;
 ret;
EX_ZERO:
 st.param.f64 [result],0d0000000000000000;
 ret;
EX_INF:
 st.param.f64 [result],0d7FF0000000000000;
 ret;
}

"#,
    );
}

/// Emits all 12 transformer, Flash FP32 attention, LayerNorm, W8 GEMM, & VAE kernels in a single PTX 6.4 module.
pub fn ptx() -> String {
    let mut s = String::with_capacity(24 * 1024);
    emit_header(&mut s);
    emit_exp64(&mut s);

    let one_f32 = format!("0f{:08X}", 1.0f32.to_bits());
    let rot_scale_f32 = format!("0f{:08X}", 0.0625f32.to_bits());
    let act_div_f32 = format!("0f{:08X}", 127.0f32.to_bits());
    let min_scale_f32 = format!("0f{:08X}", 1e-30f32.to_bits());
    let q_min_f32 = format!("0f{:08X}", (-127.0f32).to_bits());
    let q_max_f32 = format!("0f{:08X}", 127.0f32.to_bits());

    // 1. RMSNorm + optional AdaLN modulation: Grid(tokens,1,1), Block(256,1,1)
    // mode 0: dst = norm(src) * weight
    // mode 1: dst = norm(src) * weight * (1 + mod[(rows[t]*6+chunk)*h + h + j]) + mod[(rows[t]*6+chunk)*h + j]
    // mode 2: dst = norm(src) * weight * (1 + mod[h + j]) + mod[j]
    s.push_str(&format!(
        r#".visible .entry rupokar_rmsnorm_modulate(
 .param .u64 src, .param .u64 dst, .param .u64 weight, .param .u64 modulation, .param .u64 rows,
 .param .u32 h, .param .u32 chunk, .param .u32 mode, .param .f32 eps
){{
 .shared .align 8 .b8 smem[2048];
 .reg .pred %p<2>;
 .reg .b32 %r<10>, %r_idx;
 .reg .b64 %rd<10>, %rd_smem, %rd_o, %rd_p;
 .reg .f32 %f<8>;
 .reg .f64 %fd<8>, %fd_a, %fd_b;
 ld.param.u64 %rd0,[src];
 ld.param.u64 %rd1,[dst];
 ld.param.u64 %rd2,[weight];
 ld.param.u64 %rd3,[modulation];
 ld.param.u64 %rd4,[rows];
 ld.param.u32 %r0,[h];
 ld.param.u32 %r1,[chunk];
 ld.param.u32 %r2,[mode];
 ld.param.f32 %f0,[eps];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mul.wide.u32 %rd5,%r4,%r0;
 shl.b64 %rd5,%rd5,2;
 add.u64 %rd0,%rd0,%rd5;
 add.u64 %rd1,%rd1,%rd5;
 mov.f64 %fd0,{ZERO_F64};
 mov.u32 %r5,%r3;
RMS_SUM:
 setp.lt.u32 %p0,%r5,%r0;
 @!%p0 bra RMS_SUM_END;
 mul.wide.u32 %rd_o,%r5,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 fma.rn.f64 %fd0,%fd1,%fd1,%fd0;
 add.u32 %r5,%r5,256;
 bra RMS_SUM;
RMS_SUM_END:
 mov.u64 %rd_smem,smem;
 mul.wide.u32 %rd_o,%r3,8;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f64 [%rd_p],%fd0;
 bar.sync 0;
"#
    ));
    emit_tree_reduce_f64(&mut s, "RMS_RED", "%r3", "%rd_smem", 128);
    s.push_str(&format!(
        r#" setp.eq.u32 %p0,%r3,0;
 @!%p0 bra RMS_BCAST;
 ld.shared.f64 %fd2,[%rd_smem];
 cvt.rn.f64.u32 %fd3,%r0;
 div.rn.f64 %fd2,%fd2,%fd3;
 cvt.f64.f32 %fd4,%f0;
 add.rn.f64 %fd2,%fd2,%fd4;
 sqrt.rn.f64 %fd2,%fd2;
 div.rn.f64 %fd2,{ONE_F64},%fd2;
 st.shared.f64 [%rd_smem],%fd2;
RMS_BCAST:
 bar.sync 0;
 ld.shared.f64 %fd2,[%rd_smem];
 mov.u64 %rd6,0;
 setp.eq.u32 %p0,%r2,1;
 @!%p0 bra RMS_WRITE_LOOP_INIT;
 mul.wide.u32 %rd_o,%r4,4;
 add.u64 %rd_p,%rd4,%rd_o;
 ld.global.u32 %r6,[%rd_p];
 mul.lo.u32 %r6,%r6,6;
 add.u32 %r6,%r6,%r1;
 mul.wide.u32 %rd6,%r6,%r0;
 shl.b64 %rd6,%rd6,2;
RMS_WRITE_LOOP_INIT:
 mul.wide.u32 %rd7,%r0,4;
 add.u64 %rd8,%rd3,%rd6;
 add.u64 %rd9,%rd8,%rd7;
 mov.u32 %r5,%r3;
RMS_WRITE:
 setp.lt.u32 %p0,%r5,%r0;
 @!%p0 bra RMS_DONE;
 mul.wide.u32 %rd_o,%r5,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 add.u64 %rd_p,%rd2,%rd_o;
 ld.global.f32 %f2,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 mul.rn.f64 %fd1,%fd1,%fd2;
 cvt.rn.f32.f64 %f3,%fd1;
 mul.rn.f32 %f3,%f3,%f2;
 setp.eq.u32 %p0,%r2,0;
 @%p0 bra RMS_STORE;
 add.u64 %rd_p,%rd8,%rd_o;
 ld.global.f32 %f4,[%rd_p];
 add.u64 %rd_p,%rd9,%rd_o;
 ld.global.f32 %f5,[%rd_p];
 add.rn.f32 %f5,{one_f32},%f5;
 mul.rn.f32 %f3,%f3,%f5;
 add.rn.f32 %f3,%f3,%f4;
RMS_STORE:
 add.u64 %rd_p,%rd1,%rd_o;
 st.global.f32 [%rd_p],%f3;
 add.u32 %r5,%r5,256;
 bra RMS_WRITE;
RMS_DONE:
 ret;
}}

"#
    ));

    // 2. Kronecker ConvRot (group=256) + symmetric INT8 quant: Grid(tokens,1,1), Block(256,1,1)
    s.push_str(
        r#".visible .entry rupokar_convrot_quant(
 .param .u64 src, .param .u64 rot_tmp, .param .u64 act_out, .param .u64 scale_out, .param .u32 cols
){
 .shared .align 4 .b8 smem[1024];
 .reg .pred %p<2>;
 .reg .b32 %r<16>, %r_idx;
 .reg .b64 %rd<10>, %rd_smem, %rd_o, %rd_p;
 .reg .f32 %f<16>, %f_a, %f_b;
 ld.param.u64 %rd0,[src];
 ld.param.u64 %rd1,[rot_tmp];
 ld.param.u64 %rd2,[act_out];
 ld.param.u64 %rd3,[scale_out];
 ld.param.u32 %r0,[cols];
 mov.u32 %r1,%tid.x;
 mov.u32 %r2,%ctaid.x;
 mul.wide.u32 %rd4,%r2,%r0;
 add.u64 %rd2,%rd2,%rd4;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd0,%rd0,%rd4;
 add.u64 %rd1,%rd1,%rd4;
 mov.u64 %rd_smem,smem;
 mov.f32 %f0,0f00000000;
 mov.u32 %r3,0;
CR_CHUNK:
 setp.lt.u32 %p0,%r3,%r0;
 @!%p0 bra CR_CHUNK_END;
 add.u32 %r4,%r3,%r1;
 mul.wide.u32 %rd_o,%r4,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 mul.wide.u32 %rd_o,%r1,4;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f32 [%rd_p],%f1;
 bar.sync 0;
"#,
    );
    for stage in 0..4u32 {
        let stride = 1u32 << (2 * stage);
        let shift = 2 * stage;
        let shl = 2 * stage + 2;
        let mask = stride - 1;
        writeln!(
            s,
            " setp.lt.u32 %p0,%r1,64;\n @!%p0 bra CR_S{stage};\n shr.u32 %r5,%r1,{shift};\n shl.b32 %r5,%r5,{shl};\n and.b32 %r6,%r1,{mask};\n add.u32 %r7,%r5,%r6;\n add.u32 %r8,%r7,{stride};\n add.u32 %r9,%r8,{stride};\n add.u32 %r10,%r9,{stride};\n mul.wide.u32 %rd_o,%r7,4;\n add.u64 %rd5,%rd_smem,%rd_o;\n ld.shared.f32 %f2,[%rd5];\n mul.wide.u32 %rd_o,%r8,4;\n add.u64 %rd6,%rd_smem,%rd_o;\n ld.shared.f32 %f3,[%rd6];\n mul.wide.u32 %rd_o,%r9,4;\n add.u64 %rd7,%rd_smem,%rd_o;\n ld.shared.f32 %f4,[%rd7];\n mul.wide.u32 %rd_o,%r10,4;\n add.u64 %rd8,%rd_smem,%rd_o;\n ld.shared.f32 %f5,[%rd8];\n add.rn.f32 %f6,%f2,%f3;\n add.rn.f32 %f7,%f6,%f4;\n sub.rn.f32 %f8,%f7,%f5;\n sub.rn.f32 %f9,%f6,%f4;\n add.rn.f32 %f9,%f9,%f5;\n sub.rn.f32 %f10,%f2,%f3;\n add.rn.f32 %f11,%f10,%f4;\n add.rn.f32 %f11,%f11,%f5;\n neg.f32 %f12,%f2;\n add.rn.f32 %f13,%f12,%f3;\n add.rn.f32 %f13,%f13,%f4;\n add.rn.f32 %f13,%f13,%f5;\n st.shared.f32 [%rd5],%f8;\n st.shared.f32 [%rd6],%f9;\n st.shared.f32 [%rd7],%f11;\n st.shared.f32 [%rd8],%f13;\nCR_S{stage}:\n bar.sync 0;"
        )
        .unwrap();
    }
    s.push_str(&format!(
        r#" mul.wide.u32 %rd_o,%r1,4;
 add.u64 %rd_p,%rd_smem,%rd_o;
 ld.shared.f32 %f1,[%rd_p];
 mul.rn.f32 %f1,%f1,{rot_scale_f32};
 mul.wide.u32 %rd_o,%r4,4;
 add.u64 %rd_p,%rd1,%rd_o;
 st.global.f32 [%rd_p],%f1;
 abs.f32 %f2,%f1;
 max.f32 %f0,%f0,%f2;
 bar.sync 0;
 add.u32 %r3,%r3,256;
 bra CR_CHUNK;
CR_CHUNK_END:
 mul.wide.u32 %rd_o,%r1,4;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f32 [%rd_p],%f0;
 bar.sync 0;
"#
    ));
    emit_tree_reduce_f32(&mut s, "CR_MAX", "%r1", "%rd_smem", "max.f32", 128);
    s.push_str(&format!(
        r#" setp.eq.u32 %p0,%r1,0;
 @!%p0 bra CR_SC_DONE;
 ld.shared.f32 %f1,[%rd_smem];
 div.rn.f32 %f1,%f1,{act_div_f32};
 max.f32 %f1,%f1,{min_scale_f32};
 mul.wide.u32 %rd_o,%r2,4;
 add.u64 %rd_p,%rd3,%rd_o;
 st.global.f32 [%rd_p],%f1;
 st.shared.f32 [%rd_smem],%f1;
CR_SC_DONE:
 bar.sync 0;
 ld.shared.f32 %f2,[%rd_smem];
 mov.u32 %r4,%r1;
CR_QUANT:
 setp.lt.u32 %p0,%r4,%r0;
 @!%p0 bra CR_DONE;
 mul.wide.u32 %rd_o,%r4,4;
 add.u64 %rd_p,%rd1,%rd_o;
 ld.global.f32 %f3,[%rd_p];
 div.rn.f32 %f3,%f3,%f2;
 cvt.rni.f32.f32 %f3,%f3;
 max.f32 %f3,%f3,{q_min_f32};
 min.f32 %f3,%f3,{q_max_f32};
 cvt.rni.s32.f32 %r5,%f3;
 cvt.u64.u32 %rd_o,%r4;
 add.u64 %rd_p,%rd2,%rd_o;
 st.global.u8 [%rd_p],%r5;
 add.u32 %r4,%r4,256;
 bra CR_QUANT;
CR_DONE:
 ret;
}}

"#
    ));

    // 3. Scale packed i32 dots into FP32 output: Grid(div_ceil(tile_rows,256), tokens, 1), Block(256,1,1)
    s.push_str(
        r#".visible .entry rupokar_scale_dots(
 .param .u64 dots, .param .u64 ch_scales, .param .u64 act_scales, .param .u64 out,
 .param .u32 tile_rows, .param .u32 base_row, .param .u32 total_rows, .param .u32 tokens
){
 .reg .pred %p<2>;
 .reg .b32 %r<10>;
 .reg .b64 %rd<6>;
 .reg .f32 %f<4>;
 ld.param.u64 %rd0,[dots];
 ld.param.u64 %rd1,[ch_scales];
 ld.param.u64 %rd2,[act_scales];
 ld.param.u64 %rd3,[out];
 ld.param.u32 %r0,[tile_rows];
 ld.param.u32 %r1,[base_row];
 ld.param.u32 %r2,[total_rows];
 ld.param.u32 %r3,[tokens];
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%tid.x;
 mad.lo.u32 %r4,%r4,256,%r5;
 mov.u32 %r6,%ctaid.y;
 setp.ge.u32 %p0,%r4,%r0;
 @%p0 bra SD_DONE;
 setp.ge.u32 %p0,%r6,%r3;
 @%p0 bra SD_DONE;
 mul.wide.u32 %rd4,%r6,%r0;
 cvt.u64.u32 %rd5,%r4;
 add.u64 %rd4,%rd4,%rd5;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd4,%rd0,%rd4;
 ld.global.s32 %r7,[%rd4];
 add.u32 %r8,%r1,%r4;
 mul.wide.u32 %rd4,%r8,4;
 add.u64 %rd4,%rd1,%rd4;
 ld.global.f32 %f0,[%rd4];
 mul.wide.u32 %rd4,%r6,4;
 add.u64 %rd4,%rd2,%rd4;
 ld.global.f32 %f1,[%rd4];
 cvt.rn.f32.s32 %f2,%r7;
 mul.rn.f32 %f0,%f0,%f1;
 mul.rn.f32 %f2,%f2,%f0;
 mul.wide.u32 %rd4,%r6,%r2;
 cvt.u64.u32 %rd5,%r8;
 add.u64 %rd4,%rd4,%rd5;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd4,%rd3,%rd4;
 st.global.f32 [%rd4],%f2;
SD_DONE:
 ret;
}

"#,
    );

    // 4. Q/K per-head RMSNorm + 3D RoPE: Grid(heads*2, tokens, 1), Block(128,1,1)
    s.push_str(&format!(
        r#".visible .entry rupokar_qk_norm_rope(
 .param .u64 qkv, .param .u64 q_norm, .param .u64 k_norm, .param .u64 cos_sin,
 .param .u32 heads, .param .u32 head_dim, .param .u32 rope_pairs, .param .f32 eps
){{
 .shared .align 8 .b8 smem[1536];
 .reg .pred %p<3>;
 .reg .b32 %r<12>, %r_idx;
 .reg .b64 %rd<10>, %rd_smem, %rd_smem_f, %rd_o, %rd_p;
 .reg .f32 %f<8>;
 .reg .f64 %fd<4>, %fd_a, %fd_b;
 ld.param.u64 %rd0,[qkv];
 ld.param.u64 %rd1,[q_norm];
 ld.param.u64 %rd2,[k_norm];
 ld.param.u64 %rd3,[cos_sin];
 ld.param.u32 %r0,[heads];
 ld.param.u32 %r1,[head_dim];
 ld.param.u32 %r2,[rope_pairs];
 ld.param.f32 %f0,[eps];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ctaid.y;
 div.u32 %r6,%r4,%r0;
 mul.lo.u32 %r7,%r6,%r0;
 sub.u32 %r7,%r4,%r7;
 mul.lo.u32 %r8,%r0,%r1;
 mul.lo.u32 %r9,%r8,3;
 mul.wide.u32 %rd4,%r5,%r9;
 mul.wide.u32 %rd5,%r4,%r1;
 add.u64 %rd4,%rd4,%rd5;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd0,%rd0,%rd4;
 setp.eq.u32 %p0,%r6,0;
 selp.u64 %rd6,%rd1,%rd2,%p0;
 mov.f64 %fd0,{ZERO_F64};
 mov.f32 %f1,0f00000000;
 setp.lt.u32 %p1,%r3,%r1;
 @!%p1 bra QK_ZERO;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 mul.rn.f64 %fd0,%fd1,%fd1;
QK_ZERO:
 mov.u64 %rd_smem,smem;
 add.u64 %rd_smem_f,%rd_smem,1024;
 mul.wide.u32 %rd_o,%r3,8;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f64 [%rd_p],%fd0;
 bar.sync 0;
"#
    ));
    emit_tree_reduce_f64(&mut s, "QK_RED", "%r3", "%rd_smem", 64);
    s.push_str(&format!(
        r#" setp.eq.u32 %p0,%r3,0;
 @!%p0 bra QK_BCAST;
 ld.shared.f64 %fd2,[%rd_smem];
 cvt.rn.f64.u32 %fd3,%r1;
 div.rn.f64 %fd2,%fd2,%fd3;
 cvt.f64.f32 %fd3,%f0;
 add.rn.f64 %fd2,%fd2,%fd3;
 sqrt.rn.f64 %fd2,%fd2;
 div.rn.f64 %fd2,{ONE_F64},%fd2;
 st.shared.f64 [%rd_smem],%fd2;
QK_BCAST:
 bar.sync 0;
 ld.shared.f64 %fd2,[%rd_smem];
 @!%p1 bra QK_NORM_SYNC;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd6,%rd_o;
 ld.global.f32 %f2,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 mul.rn.f64 %fd1,%fd1,%fd2;
 cvt.rn.f32.f64 %f1,%fd1;
 mul.rn.f32 %f1,%f1,%f2;
 add.u64 %rd_p,%rd_smem_f,%rd_o;
 st.shared.f32 [%rd_p],%f1;
QK_NORM_SYNC:
 bar.sync 0;
 setp.lt.u32 %p0,%r3,%r2;
 @!%p0 bra QK_TAIL;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd_smem_f,%rd_o;
 ld.shared.f32 %f1,[%rd_p];
 add.u32 %r10,%r3,%r2;
 mul.wide.u32 %rd7,%r10,4;
 add.u64 %rd_p,%rd_smem_f,%rd7;
 ld.shared.f32 %f2,[%rd_p];
 shl.b32 %r11,%r2,1;
 mul.wide.u32 %rd8,%r5,%r11;
 cvt.u64.u32 %rd9,%r3;
 add.u64 %rd8,%rd8,%rd9;
 shl.b64 %rd8,%rd8,2;
 add.u64 %rd_p,%rd3,%rd8;
 ld.global.f32 %f3,[%rd_p];
 mul.wide.u32 %rd9,%r2,4;
 add.u64 %rd_p,%rd_p,%rd9;
 ld.global.f32 %f4,[%rd_p];
 mul.rn.f32 %f5,%f1,%f3;
 mul.rn.f32 %f6,%f2,%f4;
 sub.rn.f32 %f5,%f5,%f6;
 mul.rn.f32 %f6,%f1,%f4;
 mul.rn.f32 %f7,%f2,%f3;
 add.rn.f32 %f6,%f6,%f7;
 add.u64 %rd_p,%rd0,%rd_o;
 st.global.f32 [%rd_p],%f5;
 add.u64 %rd_p,%rd0,%rd7;
 st.global.f32 [%rd_p],%f6;
 bra QK_DONE;
QK_TAIL:
 shl.b32 %r11,%r2,1;
 setp.ge.u32 %p0,%r3,%r11;
 and.pred %p0,%p0,%p1;
 @!%p0 bra QK_DONE;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd_smem_f,%rd_o;
 ld.shared.f32 %f1,[%rd_p];
 add.u64 %rd_p,%rd0,%rd_o;
 st.global.f32 [%rd_p],%f1;
QK_DONE:
 ret;
}}

"#
    ));

    // 5. Multi-head online-softmax attention: Grid(heads, tokens, 1), Block(128,1,1)
    s.push_str(
        r#".visible .entry rupokar_mh_attention(
 .param .u64 qkv, .param .u64 out, .param .u32 tokens, .param .u32 heads, .param .u32 head_dim, .param .f64 scale
){
 .shared .align 8 .b8 smem[1024];
 .reg .pred %p<4>;
 .reg .b32 %r<12>, %r_idx;
 .reg .b64 %rd<12>, %rd_smem, %rd_o, %rd_p;
 .reg .f32 %f<16>;
 .reg .f64 %fd<16>, %fd_a, %fd_b;
 ld.param.u64 %rd0,[qkv];
 ld.param.u64 %rd1,[out];
 ld.param.u32 %r0,[tokens];
 ld.param.u32 %r1,[heads];
 ld.param.u32 %r2,[head_dim];
 ld.param.f64 %fd0,[scale];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ctaid.y;
 mul.lo.u32 %r6,%r1,%r2;
 mul.lo.u32 %r7,%r6,3;
 mul.lo.u32 %r8,%r4,%r2;
 add.u32 %r9,%r8,%r3;
 setp.lt.u32 %p1,%r3,%r2;
 mov.f32 %f1,0f00000000;
 @!%p1 bra AT_Q_DONE;
 mul.wide.u32 %rd2,%r5,%r7;
 cvt.u64.u32 %rd3,%r9;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd0,%rd2;
 ld.global.f32 %f1,[%rd2];
AT_Q_DONE:
 mul.wide.u32 %rd4,%r7,4;
 add.u32 %r10,%r6,%r9;
 mul.wide.u32 %rd5,%r10,4;
 add.u64 %rd5,%rd0,%rd5;
 mul.wide.u32 %rd6,%r6,4;
 add.u64 %rd6,%rd5,%rd6;
 mov.u64 %rd_smem,smem;
 mov.f32 %f2,0f00000000;
 mov.f64 %fd3,0d0000000000000000;
 mov.f64 %fd4,0d0000000000000000;
 mov.u32 %r11,0;
AT_LOOP:
 setp.lt.u32 %p0,%r11,%r0;
 @!%p0 bra AT_STORE;
 mov.f64 %fd5,0d0000000000000000;
 @!%p1 bra AT_K_DONE;
 ld.global.f32 %f6,[%rd5];
 cvt.f64.f32 %fd5,%f1;
 cvt.f64.f32 %fd6,%f6;
 mul.rn.f64 %fd5,%fd5,%fd6;
AT_K_DONE:
 mul.wide.u32 %rd_o,%r3,8;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f64 [%rd_p],%fd5;
 bar.sync 0;
"#,
    );
    emit_tree_reduce_f64(&mut s, "AT_DOT", "%r3", "%rd_smem", 64);
    s.push_str(
        r#" ld.shared.f64 %fd7,[%rd_smem];
 mul.rn.f64 %fd7,%fd7,%fd0;
 mov.f32 %f8,0f00000000;
 @!%p1 bra AT_V_DONE;
 ld.global.f32 %f8,[%rd6];
AT_V_DONE:
 setp.eq.u32 %p2,%r11,0;
 @!%p2 bra AT_STEP;
 mov.f64 %fd4,%fd7;
 mov.f64 %fd3,0d3FF0000000000000;
 mov.f32 %f2,%f8;
 bra AT_NEXT;
AT_STEP:
 max.f64 %fd9,%fd4,%fd7;
 sub.rn.f64 %fd10,%fd4,%fd9;
 sub.rn.f64 %fd11,%fd7,%fd9;
 {
  .param .f64 arg1;
  .param .f64 res1;
  st.param.f64 [arg1],%fd10;
  call.uni (res1),rpk_exp64,(arg1);
  ld.param.f64 %fd10,[res1];
 }
 {
  .param .f64 arg2;
  .param .f64 res2;
  st.param.f64 [arg2],%fd11;
  call.uni (res2),rpk_exp64,(arg2);
  ld.param.f64 %fd11,[res2];
 }
 mul.rn.f64 %fd3,%fd3,%fd10;
 add.rn.f64 %fd3,%fd3,%fd11;
 cvt.f64.f32 %fd12,%f2;
 cvt.f64.f32 %fd13,%f8;
 mul.rn.f64 %fd12,%fd12,%fd10;
 mul.rn.f64 %fd13,%fd13,%fd11;
 add.rn.f64 %fd12,%fd12,%fd13;
 cvt.rn.f32.f64 %f2,%fd12;
 mov.f64 %fd4,%fd9;
AT_NEXT:
 bar.sync 0;
 add.u64 %rd5,%rd5,%rd4;
 add.u64 %rd6,%rd6,%rd4;
 add.u32 %r11,%r11,1;
 bra AT_LOOP;
AT_STORE:
 @!%p1 bra AT_DONE;
 cvt.f64.f32 %fd12,%f2;
 div.rn.f64 %fd12,%fd12,%fd3;
 cvt.rn.f32.f64 %f2,%fd12;
 mul.wide.u32 %rd7,%r5,%r6;
 cvt.u64.u32 %rd8,%r9;
 add.u64 %rd7,%rd7,%rd8;
 shl.b64 %rd7,%rd7,2;
 add.u64 %rd7,%rd1,%rd7;
 st.global.f32 [%rd7],%f2;
AT_DONE:
 ret;
}

"#,
    );

    // 6. Out-of-place SwiGLU: Grid(div_ceil(tokens*ffn,256), 1, 1), Block(256,1,1)
    s.push_str(&format!(
        r#".visible .entry rupokar_swiglu(
 .param .u64 src, .param .u64 dst, .param .u32 ffn, .param .u32 tokens
){{
 .reg .pred %p0;
 .reg .b32 %r<7>;
 .reg .b64 %rd<5>;
 .reg .f32 %f<5>;
 .reg .f64 %fd<2>;
 ld.param.u64 %rd0,[src];
 ld.param.u64 %rd1,[dst];
 ld.param.u32 %r0,[ffn];
 ld.param.u32 %r1,[tokens];
 mul.lo.u32 %r2,%r0,%r1;
 mov.u32 %r3,%ctaid.x;
 mov.u32 %r4,%tid.x;
 mad.lo.u32 %r3,%r3,256,%r4;
 setp.lt.u32 %p0,%r3,%r2;
 @!%p0 bra SW_DONE;
 div.u32 %r4,%r3,%r0;
 mul.lo.u32 %r5,%r4,%r0;
 sub.u32 %r5,%r3,%r5;
 shl.b32 %r6,%r0,1;
 mul.wide.u32 %rd2,%r4,%r6;
 cvt.u64.u32 %rd3,%r5;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd0,%rd2;
 ld.global.f32 %f0,[%rd2];
 mul.wide.u32 %rd4,%r0,4;
 add.u64 %rd4,%rd2,%rd4;
 ld.global.f32 %f1,[%rd4];
 neg.f32 %f2,%f0;
 cvt.f64.f32 %fd0,%f2;
 {{
  .param .f64 arg;
  .param .f64 res;
  st.param.f64 [arg],%fd0;
  call.uni (res),rpk_exp64,(arg);
  ld.param.f64 %fd1,[res];
 }}
 cvt.rn.f32.f64 %f2,%fd1;
 add.rn.f32 %f2,{one_f32},%f2;
 div.rn.f32 %f0,%f0,%f2;
 mul.rn.f32 %f0,%f0,%f1;
 mul.wide.u32 %rd2,%r3,4;
 add.u64 %rd2,%rd1,%rd2;
 st.global.f32 [%rd2],%f0;
SW_DONE:
 ret;
}}

"#
    ));

    // 7. Gated residual add: Grid(div_ceil(tokens*h,256), 1, 1), Block(256,1,1)
    s.push_str(
        r#".visible .entry rupokar_gated_add(
 .param .u64 hidden, .param .u64 delta, .param .u64 modulation, .param .u64 rows,
 .param .u32 h, .param .u32 chunk, .param .u32 tokens
){
 .reg .pred %p0;
 .reg .b32 %r<9>;
 .reg .b64 %rd<7>;
 .reg .f32 %f<3>;
 ld.param.u64 %rd0,[hidden];
 ld.param.u64 %rd1,[delta];
 ld.param.u64 %rd2,[modulation];
 ld.param.u64 %rd3,[rows];
 ld.param.u32 %r0,[h];
 ld.param.u32 %r1,[chunk];
 ld.param.u32 %r2,[tokens];
 mul.lo.u32 %r3,%r0,%r2;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%tid.x;
 mad.lo.u32 %r4,%r4,256,%r5;
 setp.lt.u32 %p0,%r4,%r3;
 @!%p0 bra GA_DONE;
 div.u32 %r5,%r4,%r0;
 mul.lo.u32 %r6,%r5,%r0;
 sub.u32 %r6,%r4,%r6;
 mul.wide.u32 %rd4,%r5,4;
 add.u64 %rd4,%rd3,%rd4;
 ld.global.u32 %r7,[%rd4];
 mul.lo.u32 %r7,%r7,6;
 add.u32 %r7,%r7,%r1;
 mul.wide.u32 %rd4,%r7,%r0;
 cvt.u64.u32 %rd5,%r6;
 add.u64 %rd4,%rd4,%rd5;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd4,%rd2,%rd4;
 ld.global.f32 %f0,[%rd4];
 mul.wide.u32 %rd6,%r4,4;
 add.u64 %rd4,%rd1,%rd6;
 ld.global.f32 %f1,[%rd4];
 add.u64 %rd5,%rd0,%rd6;
 ld.global.f32 %f2,[%rd5];
 mul.rn.f32 %f1,%f1,%f0;
 add.rn.f32 %f2,%f2,%f1;
 st.global.f32 [%rd5],%f2;
GA_DONE:
 ret;
}

"#,
    );

    // 8. Streamed F32 / BF16 / F16 dense GEMM (up to 4 tokens/CTA): Grid(div_ceil(tile_rows,128), div_ceil(tokens,4), 1), Block(128,1,1)
    // dtype: 0=F32, 1=BF16, 2=F16
    s.push_str(
        r#".visible .entry rupokar_dense_gemm(
 .param .u64 weights, .param .u64 x, .param .u64 bias, .param .u64 out,
 .param .u32 tile_rows, .param .u32 cols, .param .u32 tokens, .param .u32 dtype, .param .u32 out_stride, .param .u32 base_row
){
 .reg .pred %p<5>;
 .reg .b16 %h0;
 .reg .b32 %r<16>;
 .reg .b64 %rd<16>;
 .reg .f32 %f<11>;
 .reg .f64 %fd<6>;
 ld.param.u64 %rd0,[weights];
 ld.param.u64 %rd1,[x];
 ld.param.u64 %rd2,[bias];
 ld.param.u64 %rd3,[out];
 ld.param.u32 %r0,[tile_rows];
 ld.param.u32 %r1,[cols];
 ld.param.u32 %r2,[tokens];
 ld.param.u32 %r3,[dtype];
 and.b32 %r15,%r3,4;
 setp.ne.u32 %p4,%r15,0;
 and.b32 %r3,%r3,3;
 ld.param.u32 %r4,[out_stride];
 ld.param.u32 %r5,[base_row];
 mov.u32 %r6,%ctaid.x;
 mov.u32 %r7,%tid.x;
 mad.lo.u32 %r6,%r6,128,%r7;
 mov.u32 %r8,%ctaid.y;
 shl.b32 %r8,%r8,2;
 setp.ge.u32 %p0,%r6,%r0;
 @%p0 bra DG_DONE;
 setp.ge.u32 %p0,%r8,%r2;
 @%p0 bra DG_DONE;
 sub.u32 %r9,%r2,%r8;
 setp.eq.u32 %p1,%r3,0;
 selp.u32 %r10,4,2,%p1;
 mul.wide.u32 %rd4,%r6,%r1;
 cvt.u64.u32 %rd5,%r10;
 mul.lo.u64 %rd4,%rd4,%rd5;
 add.u64 %rd4,%rd0,%rd4;
 mul.wide.u32 %rd6,%r8,%r1;
 shl.b64 %rd6,%rd6,2;
 add.u64 %rd6,%rd1,%rd6;
 mul.wide.u32 %rd7,%r1,4;
 setp.gt.u32 %p0,%r9,1;
 selp.u64 %rd8,%rd7,0,%p0;
 add.u64 %rd9,%rd6,%rd8;
 shl.b64 %rd10,%rd7,1;
 setp.gt.u32 %p0,%r9,2;
 selp.u64 %rd8,%rd10,0,%p0;
 add.u64 %rd11,%rd6,%rd8;
 add.u64 %rd12,%rd10,%rd7;
 setp.gt.u32 %p0,%r9,3;
 selp.u64 %rd8,%rd12,0,%p0;
 add.u64 %rd13,%rd6,%rd8;
 mov.f32 %f0,0f00000000;
 mov.f32 %f1,0f00000000;
 mov.f32 %f2,0f00000000;
 mov.f32 %f3,0f00000000;
 mov.f64 %fd0,0d0000000000000000;
 mov.f64 %fd1,0d0000000000000000;
 mov.f64 %fd2,0d0000000000000000;
 mov.f64 %fd3,0d0000000000000000;
 setp.eq.u32 %p2,%r3,1;
 mov.u32 %r11,0;
DG_LOOP:
 setp.lt.u32 %p0,%r11,%r1;
 @!%p0 bra DG_STORE;
 @%p1 bra DG_F32;
 @%p2 bra DG_BF16;
 ld.global.b16 %h0,[%rd4];
 cvt.f32.f16 %f4,%h0;
 add.u64 %rd4,%rd4,2;
 bra DG_ACC;
DG_BF16:
 ld.global.u16 %r12,[%rd4];
 shl.b32 %r12,%r12,16;
 mov.b32 %f4,%r12;
 add.u64 %rd4,%rd4,2;
 bra DG_ACC;
DG_F32:
 ld.global.f32 %f4,[%rd4];
 add.u64 %rd4,%rd4,4;
DG_ACC:
 ld.global.f32 %f5,[%rd6];
 ld.global.f32 %f6,[%rd9];
 ld.global.f32 %f7,[%rd11];
 ld.global.f32 %f8,[%rd13];
 @%p4 bra DG_ACC32;
 cvt.f64.f32 %fd4,%f4;
 cvt.f64.f32 %fd5,%f5;
 fma.rn.f64 %fd0,%fd5,%fd4,%fd0;
 cvt.f64.f32 %fd5,%f6;
 fma.rn.f64 %fd1,%fd5,%fd4,%fd1;
 cvt.f64.f32 %fd5,%f7;
 fma.rn.f64 %fd2,%fd5,%fd4,%fd2;
 cvt.f64.f32 %fd5,%f8;
 fma.rn.f64 %fd3,%fd5,%fd4,%fd3;
 bra DG_ADVANCE;
DG_ACC32:
 mul.rn.f32 %f10,%f5,%f4;
 add.rn.f32 %f0,%f0,%f10;
 mul.rn.f32 %f10,%f6,%f4;
 add.rn.f32 %f1,%f1,%f10;
 mul.rn.f32 %f10,%f7,%f4;
 add.rn.f32 %f2,%f2,%f10;
 mul.rn.f32 %f10,%f8,%f4;
 add.rn.f32 %f3,%f3,%f10;
DG_ADVANCE:
 add.u64 %rd6,%rd6,4;
 add.u64 %rd9,%rd9,4;
 add.u64 %rd11,%rd11,4;
 add.u64 %rd13,%rd13,4;
 add.u32 %r11,%r11,1;
 bra DG_LOOP;
DG_STORE:
 @%p4 bra DG_BIAS;
 cvt.rn.f32.f64 %f0,%fd0;
 cvt.rn.f32.f64 %f1,%fd1;
 cvt.rn.f32.f64 %f2,%fd2;
 cvt.rn.f32.f64 %f3,%fd3;
DG_BIAS:
 mov.f32 %f9,0f00000000;
 setp.eq.u64 %p0,%rd2,0;
 @%p0 bra DG_NO_BIAS;
 add.u32 %r13,%r5,%r6;
 mul.wide.u32 %rd14,%r13,4;
 add.u64 %rd14,%rd2,%rd14;
 ld.global.f32 %f9,[%rd14];
DG_NO_BIAS:
 add.rn.f32 %f0,%f0,%f9;
 add.rn.f32 %f1,%f1,%f9;
 add.rn.f32 %f2,%f2,%f9;
 add.rn.f32 %f3,%f3,%f9;
 add.u32 %r13,%r5,%r6;
 mul.wide.u32 %rd14,%r8,%r4;
 cvt.u64.u32 %rd15,%r13;
 add.u64 %rd14,%rd14,%rd15;
 shl.b64 %rd14,%rd14,2;
 add.u64 %rd14,%rd3,%rd14;
 st.global.f32 [%rd14],%f0;
 mul.wide.u32 %rd15,%r4,4;
 setp.gt.u32 %p0,%r9,1;
 @!%p0 bra DG_DONE;
 add.u64 %rd14,%rd14,%rd15;
 st.global.f32 [%rd14],%f1;
 setp.gt.u32 %p0,%r9,2;
 @!%p0 bra DG_DONE;
 add.u64 %rd14,%rd14,%rd15;
 st.global.f32 [%rd14],%f2;
 setp.gt.u32 %p0,%r9,3;
 @!%p0 bra DG_DONE;
 add.u64 %rd14,%rd14,%rd15;
 st.global.f32 [%rd14],%f3;
DG_DONE:
 ret;
}
"#,
    );

    // 9. INT8 ConvRot W8 GEMM (up to 8 tokens/CTA): Grid(div_ceil(tile_rows,128), div_ceil(tokens,8), 1), Block(128,1,1)
    s.push_str(
        r#".visible .entry rupokar_w8_gemm(
 .param .u64 weights, .param .u64 w_scales, .param .u64 act, .param .u64 act_scales, .param .u64 bias, .param .u64 out,
 .param .u32 tile_rows, .param .u32 cols, .param .u32 tokens, .param .u32 out_stride, .param .u32 base_row
){
 .reg .pred %p<2>;
 .reg .b32 %r<22>;
 .reg .b64 %rd<19>;
 .reg .f32 %f<5>;
 ld.param.u64 %rd0,[weights];
 ld.param.u64 %rd1,[w_scales];
 ld.param.u64 %rd2,[act];
 ld.param.u64 %rd3,[act_scales];
 ld.param.u64 %rd4,[bias];
 ld.param.u64 %rd5,[out];
 ld.param.u32 %r0,[tile_rows];
 ld.param.u32 %r1,[cols];
 ld.param.u32 %r2,[tokens];
 ld.param.u32 %r3,[out_stride];
 ld.param.u32 %r4,[base_row];
 mov.u32 %r5,%ctaid.x;
 mov.u32 %r6,%tid.x;
 mad.lo.u32 %r5,%r5,128,%r6;
 setp.ge.u32 %p0,%r5,%r0;
 @%p0 bra W8_DONE;
 mov.u32 %r6,%ctaid.y;
 shl.b32 %r6,%r6,3;
 setp.ge.u32 %p0,%r6,%r2;
 @%p0 bra W8_DONE;
 mul.wide.u32 %rd6,%r5,%r1;
 add.u64 %rd6,%rd0,%rd6;
"#,
    );
    for k in 0..8usize {
        writeln!(
            s,
            " add.u32 %r8,%r6,{k};\n setp.lt.u32 %p0,%r8,%r2;\n selp.u32 %r8,%r8,%r6,%p0;\n mul.wide.u32 %rd{},%r8,%r1;\n add.u64 %rd{},%rd2,%rd{};\n mov.u32 %r{},0;",
            7 + k,
            7 + k,
            7 + k,
            11 + k
        )
        .unwrap();
    }
    s.push_str(
        r#" shr.u32 %r9,%r1,2;
 mov.u32 %r10,0;
W8_LOOP:
 setp.lt.u32 %p0,%r10,%r9;
 @!%p0 bra W8_STORE;
 ld.global.u32 %r19,[%rd6];
 add.u64 %rd6,%rd6,4;
"#,
    );
    for k in 0..8usize {
        writeln!(
            s,
            " ld.global.u32 %r20,[%rd{}];\n dp4a.s32.s32 %r{},%r19,%r20,%r{};\n add.u64 %rd{},%rd{},4;",
            7 + k,
            11 + k,
            11 + k,
            7 + k,
            7 + k
        )
        .unwrap();
    }
    s.push_str(
        r#" add.u32 %r10,%r10,1;
 bra W8_LOOP;
W8_STORE:
 add.u32 %r21,%r4,%r5;
 mul.wide.u32 %rd15,%r21,4;
 add.u64 %rd16,%rd1,%rd15;
 ld.global.f32 %f0,[%rd16];
 mov.f32 %f1,0f00000000;
 setp.eq.u64 %p0,%rd4,0;
 @%p0 bra W8_NO_BIAS;
 add.u64 %rd16,%rd4,%rd15;
 ld.global.f32 %f1,[%rd16];
W8_NO_BIAS:
"#,
    );
    for k in 0..8usize {
        writeln!(
            s,
            " add.u32 %r8,%r6,{k};\n setp.lt.u32 %p0,%r8,%r2;\n @!%p0 bra W8_DONE;\n mul.wide.u32 %rd16,%r8,4;\n add.u64 %rd16,%rd3,%rd16;\n ld.global.f32 %f2,[%rd16];\n cvt.rn.f32.s32 %f3,%r{};\n mul.rn.f32 %f4,%f0,%f2;\n mul.rn.f32 %f3,%f3,%f4;\n add.rn.f32 %f3,%f3,%f1;\n mul.wide.u32 %rd17,%r8,%r3;\n cvt.u64.u32 %rd18,%r21;\n add.u64 %rd17,%rd17,%rd18;\n shl.b64 %rd17,%rd17,2;\n add.u64 %rd17,%rd5,%rd17;\n st.global.f32 [%rd17],%f3;",
            11 + k
        )
        .unwrap();
    }
    s.push_str(
        r#"W8_DONE:
 ret;
}

// 10. Video VAE head-interleaved [T,H,3,D] -> [T,3,H,D] QKV reorder: Grid(div_ceil(tokens*3*heads*head_dim,256),1,1), Block(256,1,1)
.visible .entry rupokar_video_qkv_reorder(
 .param .u64 src, .param .u64 dst, .param .u32 tokens, .param .u32 heads, .param .u32 head_dim
){
 .reg .pred %p0;
 .reg .b32 %r<12>;
 .reg .b64 %rd<4>;
 .reg .f32 %f0;
 ld.param.u64 %rd0,[src];
 ld.param.u64 %rd1,[dst];
 ld.param.u32 %r0,[tokens];
 ld.param.u32 %r1,[heads];
 ld.param.u32 %r2,[head_dim];
 mul.lo.u32 %r3,%r1,%r2;
 mul.lo.u32 %r4,%r3,3;
 mul.lo.u32 %r5,%r0,%r4;
 mov.u32 %r6,%ctaid.x;
 mov.u32 %r7,%tid.x;
 mad.lo.u32 %r6,%r6,256,%r7;
 setp.lt.u32 %p0,%r6,%r5;
 @!%p0 bra VQ_DONE;
 div.u32 %r7,%r6,%r4;
 mul.lo.u32 %r8,%r7,%r4;
 sub.u32 %r8,%r6,%r8;
 div.u32 %r9,%r8,%r3;
 mul.lo.u32 %r10,%r9,%r3;
 sub.u32 %r10,%r8,%r10;
 div.u32 %r11,%r10,%r2;
 mul.lo.u32 %r8,%r11,%r2;
 sub.u32 %r8,%r10,%r8;
 mul.lo.u32 %r11,%r11,3;
 add.u32 %r11,%r11,%r9;
 mul.lo.u32 %r11,%r11,%r2;
 add.u32 %r11,%r11,%r8;
 mad.lo.u32 %r11,%r7,%r4,%r11;
 mul.wide.u32 %rd2,%r11,4;
 add.u64 %rd2,%rd0,%rd2;
 ld.global.f32 %f0,[%rd2];
 mul.wide.u32 %rd3,%r6,4;
 add.u64 %rd3,%rd1,%rd3;
 st.global.f32 [%rd3],%f0;
VQ_DONE:
 ret;
}
"#,
    );

    // 11. Flash-style FP32 warp-reduced online-softmax attention: Grid(heads, tokens, 1), Block(128,1,1)
    s.push_str(
        r#".visible .entry rupokar_mh_attention_f32(
 .param .u64 qkv, .param .u64 out, .param .u32 tokens, .param .u32 heads, .param .u32 head_dim, .param .f32 scale
){
 .shared .align 4 .b8 smem[32];
 .reg .pred %p<3>;
 .reg .b32 %r<16>;
 .reg .b64 %rd<10>, %rd_smem, %rd_o, %rd_p;
 .reg .f32 %f<16>;
 ld.param.u64 %rd0,[qkv];
 ld.param.u64 %rd1,[out];
 ld.param.u32 %r0,[tokens];
 ld.param.u32 %r1,[heads];
 ld.param.u32 %r2,[head_dim];
 ld.param.f32 %f0,[scale];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ctaid.y;
 mul.lo.u32 %r6,%r1,%r2;
 mul.lo.u32 %r7,%r6,3;
 mul.lo.u32 %r8,%r4,%r2;
 add.u32 %r9,%r8,%r3;
 setp.lt.u32 %p1,%r3,%r2;
 mov.f32 %f1,0f00000000;
 @!%p1 bra ATF_Q_DONE;
 mul.wide.u32 %rd2,%r5,%r7;
 cvt.u64.u32 %rd3,%r9;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd0,%rd2;
 ld.global.f32 %f1,[%rd2];
ATF_Q_DONE:
 mul.wide.u32 %rd4,%r7,4;
 add.u32 %r10,%r6,%r9;
 mul.wide.u32 %rd5,%r10,4;
 add.u64 %rd5,%rd0,%rd5;
 mul.wide.u32 %rd6,%r6,4;
 add.u64 %rd6,%rd5,%rd6;
 mov.u64 %rd_smem,smem;
 mov.f32 %f2,0f00000000;
 mov.f32 %f3,0f00000000;
 mov.f32 %f4,0f00000000;
 mov.u32 %r11,0;
ATF_LOOP:
 setp.lt.u32 %p0,%r11,%r0;
 @!%p0 bra ATF_STORE;
 mov.f32 %f5,0f00000000;
 @!%p1 bra ATF_K_DONE;
 ld.global.f32 %f6,[%rd5];
 mul.rn.f32 %f5,%f1,%f6;
ATF_K_DONE:
 mov.b32 %r12,%f5;
"#,
    );
    for off in [16u32, 8, 4, 2, 1] {
        writeln!(
            s,
            " shfl.sync.bfly.b32 %r13,%r12,{off},31,0xffffffff;\n mov.b32 %f7,%r12;\n mov.b32 %f8,%r13;\n add.rn.f32 %f7,%f7,%f8;\n mov.b32 %r12,%f7;"
        )
        .unwrap();
    }
    s.push_str(
        r#" mov.b32 %f7,%r12;
 and.b32 %r13,%r3,31;
 setp.eq.u32 %p0,%r13,0;
 @!%p0 bra ATF_NO_WST;
 shr.u32 %r14,%r3,5;
 mul.wide.u32 %rd_o,%r14,4;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f32 [%rd_p],%f7;
ATF_NO_WST:
 bar.sync 0;
 setp.eq.u32 %p0,%r3,0;
 @!%p0 bra ATF_SCALED;
 ld.shared.f32 %f8,[%rd_smem];
 ld.shared.f32 %f9,[%rd_smem+4];
 add.rn.f32 %f8,%f8,%f9;
 ld.shared.f32 %f9,[%rd_smem+8];
 add.rn.f32 %f8,%f8,%f9;
 ld.shared.f32 %f9,[%rd_smem+12];
 add.rn.f32 %f9,%f8,%f9;
 mul.rn.f32 %f9,%f9,%f0;
 setp.eq.u32 %p2,%r11,0;
 @!%p2 bra ATF_STEP;
 mov.f32 %f3,%f9;
 mov.f32 %f4,0f3F800000;
 mov.f32 %f10,0f00000000;
 mov.f32 %f11,0f3F800000;
 bra ATF_W_SC;
ATF_STEP:
 max.f32 %f12,%f3,%f9;
 sub.rn.f32 %f10,%f3,%f12;
 mul.rn.f32 %f10,%f10,0f3FB8AA3B;
 max.f32 %f10,%f10,0fC2FC0000;
 ex2.approx.f32 %f10,%f10;
 sub.rn.f32 %f11,%f9,%f12;
 mul.rn.f32 %f11,%f11,0f3FB8AA3B;
 max.f32 %f11,%f11,0fC2FC0000;
 ex2.approx.f32 %f11,%f11;
 fma.rn.f32 %f4,%f4,%f10,%f11;
 mov.f32 %f3,%f12;
ATF_W_SC:
 st.shared.f32 [%rd_smem+16],%f10;
 st.shared.f32 [%rd_smem+20],%f11;
ATF_SCALED:
 bar.sync 0;
 ld.shared.f32 %f10,[%rd_smem+16];
 ld.shared.f32 %f11,[%rd_smem+20];
 mov.f32 %f13,0f00000000;
 @!%p1 bra ATF_V_DONE;
 ld.global.f32 %f13,[%rd6];
ATF_V_DONE:
 mul.rn.f32 %f2,%f2,%f10;
 fma.rn.f32 %f2,%f13,%f11,%f2;
 bar.sync 0;
 add.u64 %rd5,%rd5,%rd4;
 add.u64 %rd6,%rd6,%rd4;
 add.u32 %r11,%r11,1;
 bra ATF_LOOP;
ATF_STORE:
 setp.eq.u32 %p0,%r3,0;
 @!%p0 bra ATF_ST_SYNC;
 div.rn.f32 %f14,0f3F800000,%f4;
 st.shared.f32 [%rd_smem+24],%f14;
ATF_ST_SYNC:
 bar.sync 0;
 @!%p1 bra ATF_DONE;
 ld.shared.f32 %f14,[%rd_smem+24];
 mul.rn.f32 %f2,%f2,%f14;
 mul.wide.u32 %rd7,%r5,%r6;
 cvt.u64.u32 %rd8,%r9;
 add.u64 %rd7,%rd7,%rd8;
 shl.b64 %rd7,%rd7,2;
 add.u64 %rd7,%rd1,%rd7;
 st.global.f32 [%rd7],%f2;
ATF_DONE:
 ret;
}

// 12. Affine LayerNorm (FP64 mean/var matching video_vae::normalize_patches): Grid(tokens,1,1), Block(256,1,1)
.visible .entry rupokar_layernorm(
 .param .u64 src, .param .u64 dst, .param .u64 weight, .param .u64 bias, .param .u32 h, .param .f32 eps
){
 .shared .align 8 .b8 smem[2064];
 .reg .pred %p0;
 .reg .b32 %r<8>, %r_idx;
 .reg .b64 %rd<8>, %rd_smem, %rd_o, %rd_p;
 .reg .f32 %f<5>;
 .reg .f64 %fd<6>, %fd_a, %fd_b;
 ld.param.u64 %rd0,[src];
 ld.param.u64 %rd1,[dst];
 ld.param.u64 %rd2,[weight];
 ld.param.u64 %rd3,[bias];
 ld.param.u32 %r0,[h];
 ld.param.f32 %f0,[eps];
 mov.u32 %r1,%tid.x;
 mov.u32 %r2,%ctaid.x;
 mul.wide.u32 %rd4,%r2,%r0;
 shl.b64 %rd4,%rd4,2;
 add.u64 %rd0,%rd0,%rd4;
 add.u64 %rd1,%rd1,%rd4;
 mov.f64 %fd0,0d0000000000000000;
 mov.u32 %r3,%r1;
LN_MEAN:
 setp.lt.u32 %p0,%r3,%r0;
 @!%p0 bra LN_MEAN_END;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 add.rn.f64 %fd0,%fd0,%fd1;
 add.u32 %r3,%r3,256;
 bra LN_MEAN;
LN_MEAN_END:
 mov.u64 %rd_smem,smem;
 mul.wide.u32 %rd_o,%r1,8;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f64 [%rd_p],%fd0;
 bar.sync 0;
"#,
    );
    emit_tree_reduce_f64(&mut s, "LN_RED1", "%r1", "%rd_smem", 128);
    s.push_str(
        r#" setp.eq.u32 %p0,%r1,0;
 @!%p0 bra LN_M_BCAST;
 ld.shared.f64 %fd2,[%rd_smem];
 cvt.rn.f64.u32 %fd3,%r0;
 div.rn.f64 %fd2,%fd2,%fd3;
 st.shared.f64 [%rd_smem+2048],%fd2;
LN_M_BCAST:
 bar.sync 0;
 ld.shared.f64 %fd2,[%rd_smem+2048];
 mov.f64 %fd0,0d0000000000000000;
 mov.u32 %r3,%r1;
LN_VAR:
 setp.lt.u32 %p0,%r3,%r0;
 @!%p0 bra LN_VAR_END;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 sub.rn.f64 %fd1,%fd1,%fd2;
 fma.rn.f64 %fd0,%fd1,%fd1,%fd0;
 add.u32 %r3,%r3,256;
 bra LN_VAR;
LN_VAR_END:
 mul.wide.u32 %rd_o,%r1,8;
 add.u64 %rd_p,%rd_smem,%rd_o;
 st.shared.f64 [%rd_p],%fd0;
 bar.sync 0;
"#,
    );
    emit_tree_reduce_f64(&mut s, "LN_RED2", "%r1", "%rd_smem", 128);
    s.push_str(
        r#" setp.eq.u32 %p0,%r1,0;
 @!%p0 bra LN_V_BCAST;
 ld.shared.f64 %fd3,[%rd_smem];
 cvt.rn.f64.u32 %fd4,%r0;
 div.rn.f64 %fd3,%fd3,%fd4;
 cvt.f64.f32 %fd5,%f0;
 add.rn.f64 %fd3,%fd3,%fd5;
 sqrt.rn.f64 %fd3,%fd3;
 div.rn.f64 %fd3,0d3FF0000000000000,%fd3;
 st.shared.f64 [%rd_smem+2056],%fd3;
LN_V_BCAST:
 bar.sync 0;
 ld.shared.f64 %fd3,[%rd_smem+2056];
 mov.u32 %r3,%r1;
LN_WRITE:
 setp.lt.u32 %p0,%r3,%r0;
 @!%p0 bra LN_DONE;
 mul.wide.u32 %rd_o,%r3,4;
 add.u64 %rd_p,%rd0,%rd_o;
 ld.global.f32 %f1,[%rd_p];
 add.u64 %rd_p,%rd2,%rd_o;
 ld.global.f32 %f2,[%rd_p];
 add.u64 %rd_p,%rd3,%rd_o;
 ld.global.f32 %f3,[%rd_p];
 cvt.f64.f32 %fd1,%f1;
 sub.rn.f64 %fd1,%fd1,%fd2;
 mul.rn.f64 %fd1,%fd1,%fd3;
 cvt.rn.f32.f64 %f4,%fd1;
 fma.rn.f32 %f4,%f4,%f2,%f3;
 add.u64 %rd_p,%rd1,%rd_o;
 st.global.f32 [%rd_p],%f4;
 add.u32 %r3,%r3,256;
 bra LN_WRITE;
LN_DONE:
 ret;
}
"#,
    );
    // 13. Tiled FlashAttention-2 (FP32 online softmax, Br=16, Bc=16 SMEM): Grid(heads, tokens.div_ceil(16), 1), Block(256, 1, 1), head_dim <= 128
    s.push_str(
        r#"
.visible .entry rupokar_mh_attention_flash(
 .param .u64 qkv, .param .u64 out, .param .u32 tokens, .param .u32 heads, .param .u32 head_dim, .param .f32 scale
){
 .shared .align 4 .b8 smem[16384];
 .reg .pred %p<10>;
 .reg .b32 %r<28>;
 .reg .b64 %rd<16>;
 .reg .f32 %f<16>;
 .reg .f32 %qA<4>, %qB<4>, %oA<4>, %oB<4>, %k<4>, %v<4>;
 .reg .f32 %mA, %lA, %mB, %lB;
 ld.param.u64 %rd0,[qkv];
 ld.param.u64 %rd1,[out];
 ld.param.u32 %r0,[tokens];
 ld.param.u32 %r1,[heads];
 ld.param.u32 %r2,[head_dim];
 ld.param.f32 %f0,[scale];
 mov.u32 %r3,%tid.x;
 mov.u32 %r4,%ctaid.x;
 mov.u32 %r5,%ctaid.y;
 shr.u32 %r10,%r3,5;
 and.b32 %r11,%r3,31;
 mul.lo.u32 %r6,%r1,%r2;
 mul.lo.u32 %r7,%r6,3;
 mul.lo.u32 %r8,%r4,%r2;
 shl.b32 %r12,%r5,4;
 shl.b32 %r13,%r10,1;
 add.u32 %r12,%r12,%r13;
 add.u32 %r13,%r12,1;
 setp.lt.u32 %p2,%r12,%r0;
 setp.lt.u32 %p3,%r13,%r0;
 setp.lt.u32 %p4,%r11,%r2;
 add.u32 %r14,%r11,32;
 setp.lt.u32 %p5,%r14,%r2;
 add.u32 %r14,%r11,64;
 setp.lt.u32 %p6,%r14,%r2;
 add.u32 %r14,%r11,96;
 setp.lt.u32 %p7,%r14,%r2;
 mul.wide.u32 %rd4,%r7,4;
 mul.wide.u32 %rd7,%r6,4;
 mov.u64 %rd14,smem;
"#,
    );
    for c in 0..4usize {
        writeln!(s, " mov.f32 %qA{c},0f00000000;\n mov.f32 %qB{c},0f00000000;\n mov.f32 %oA{c},0f00000000;\n mov.f32 %oB{c},0f00000000;").unwrap();
    }
    s.push_str(
        r#" mov.f32 %mA,0f00000000;
 mov.f32 %lA,0f00000000;
 mov.f32 %mB,0f00000000;
 mov.f32 %lB,0f00000000;
 @!%p2 bra FL_QB;
 mul.wide.u32 %rd2,%r12,%r7;
 add.u32 %r14,%r8,%r11;
 cvt.u64.u32 %rd3,%r14;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd0,%rd2;
 @%p4 ld.global.f32 %qA0,[%rd2];
 @%p5 ld.global.f32 %qA1,[%rd2+128];
 @%p6 ld.global.f32 %qA2,[%rd2+256];
 @%p7 ld.global.f32 %qA3,[%rd2+384];
FL_QB:
 @!%p3 bra FL_Q_DONE;
 add.u64 %rd2,%rd2,%rd4;
 @%p4 ld.global.f32 %qB0,[%rd2];
 @%p5 ld.global.f32 %qB1,[%rd2+128];
 @%p6 ld.global.f32 %qB2,[%rd2+256];
 @%p7 ld.global.f32 %qB3,[%rd2+384];
FL_Q_DONE:
 mul.wide.u32 %rd5,%r10,%r7;
 add.u32 %r14,%r6,%r8;
 add.u32 %r14,%r14,%r11;
 cvt.u64.u32 %rd3,%r14;
 add.u64 %rd5,%rd5,%rd3;
 shl.b64 %rd5,%rd5,2;
 add.u64 %rd5,%rd0,%rd5;
 add.u64 %rd6,%rd5,%rd7;
 shl.b64 %rd10,%rd4,3;
 shl.b64 %rd11,%rd4,4;
 shl.b32 %r14,%r10,7;
 add.u32 %r14,%r14,%r11;
 cvt.u64.u32 %rd3,%r14;
 shl.b64 %rd3,%rd3,2;
 add.u64 %rd12,%rd14,%rd3;
 mov.u32 %r20,0;
FL_OUTER:
 setp.lt.u32 %p0,%r20,%r0;
 @!%p0 bra FL_STORE;
 add.u32 %r14,%r20,%r10;
 setp.lt.u32 %p8,%r14,%r0;
 add.u32 %r14,%r14,8;
 setp.lt.u32 %p9,%r14,%r0;
 add.u64 %rd8,%rd5,%rd10;
 add.u64 %rd9,%rd6,%rd10;
"#,
    );
    for c in 0..4usize {
        let off = c * 128;
        let off_v = 8192 + off;
        let off_r1 = 4096 + off;
        let off_vr1 = 12288 + off;
        let pdim = 4 + c;
        writeln!(
            s,
            " mov.f32 %f1,0f00000000;\n mov.f32 %f2,0f00000000;\n and.pred %p0,%p8,%p{pdim};\n @%p0 ld.global.f32 %f1,[%rd5+{off}];\n @%p0 ld.global.f32 %f2,[%rd6+{off}];\n st.shared.f32 [%rd12+{off}],%f1;\n st.shared.f32 [%rd12+{off_v}],%f2;\n mov.f32 %f3,0f00000000;\n mov.f32 %f4,0f00000000;\n and.pred %p0,%p9,%p{pdim};\n @%p0 ld.global.f32 %f3,[%rd8+{off}];\n @%p0 ld.global.f32 %f4,[%rd9+{off}];\n st.shared.f32 [%rd12+{off_r1}],%f3;\n st.shared.f32 [%rd12+{off_vr1}],%f4;"
        )
        .unwrap();
    }
    s.push_str(
        r#" bar.sync 0;
 sub.u32 %r21,%r0,%r20;
 min.u32 %r21,%r21,16;
 cvt.u64.u32 %rd3,%r11;
 shl.b64 %rd3,%rd3,2;
 add.u64 %rd13,%rd14,%rd3;
 mov.u32 %r22,0;
FL_INNER:
 setp.lt.u32 %p0,%r22,%r21;
 @!%p0 bra FL_INNER_DONE;
 ld.shared.f32 %k0,[%rd13];
 ld.shared.f32 %k1,[%rd13+128];
 ld.shared.f32 %k2,[%rd13+256];
 ld.shared.f32 %k3,[%rd13+384];
 ld.shared.f32 %v0,[%rd13+8192];
 ld.shared.f32 %v1,[%rd13+8320];
 ld.shared.f32 %v2,[%rd13+8448];
 ld.shared.f32 %v3,[%rd13+8576];
 mul.rn.f32 %f1,%qA0,%k0;
 fma.rn.f32 %f1,%qA1,%k1,%f1;
 fma.rn.f32 %f1,%qA2,%k2,%f1;
 fma.rn.f32 %f1,%qA3,%k3,%f1;
 mul.rn.f32 %f2,%qB0,%k0;
 fma.rn.f32 %f2,%qB1,%k1,%f2;
 fma.rn.f32 %f2,%qB2,%k2,%f2;
 fma.rn.f32 %f2,%qB3,%k3,%f2;
 mov.b32 %r24,%f1;
 mov.b32 %r26,%f2;
"#,
    );
    for off in [16u32, 8, 4, 2, 1] {
        writeln!(
            s,
            " shfl.sync.bfly.b32 %r25,%r24,{off},31,0xffffffff;\n mov.b32 %f3,%r24;\n mov.b32 %f4,%r25;\n add.rn.f32 %f3,%f3,%f4;\n mov.b32 %r24,%f3;\n shfl.sync.bfly.b32 %r27,%r26,{off},31,0xffffffff;\n mov.b32 %f5,%r26;\n mov.b32 %f6,%r27;\n add.rn.f32 %f5,%f5,%f6;\n mov.b32 %r26,%f5;"
        )
        .unwrap();
    }
    s.push_str(
        r#" mov.b32 %f1,%r24;
 mov.b32 %f2,%r26;
 mul.rn.f32 %f1,%f1,%f0;
 mul.rn.f32 %f2,%f2,%f0;
 add.u32 %r23,%r20,%r22;
 setp.eq.u32 %p0,%r23,0;
 @!%p2 bra FL_UP_B;
 @!%p0 bra FL_STEP_A;
 mov.f32 %mA,%f1;
 mov.f32 %lA,0f3F800000;
 mov.f32 %oA0,%v0;
 mov.f32 %oA1,%v1;
 mov.f32 %oA2,%v2;
 mov.f32 %oA3,%v3;
 bra FL_UP_B;
FL_STEP_A:
 max.f32 %f3,%mA,%f1;
 sub.rn.f32 %f4,%mA,%f3;
 mul.rn.f32 %f4,%f4,0f3FB8AA3B;
 max.f32 %f4,%f4,0fC2FC0000;
 ex2.approx.f32 %f4,%f4;
 sub.rn.f32 %f5,%f1,%f3;
 mul.rn.f32 %f5,%f5,0f3FB8AA3B;
 max.f32 %f5,%f5,0fC2FC0000;
 ex2.approx.f32 %f5,%f5;
 fma.rn.f32 %lA,%lA,%f4,%f5;
 mov.f32 %mA,%f3;
 mul.rn.f32 %oA0,%oA0,%f4;
 fma.rn.f32 %oA0,%v0,%f5,%oA0;
 mul.rn.f32 %oA1,%oA1,%f4;
 fma.rn.f32 %oA1,%v1,%f5,%oA1;
 mul.rn.f32 %oA2,%oA2,%f4;
 fma.rn.f32 %oA2,%v2,%f5,%oA2;
 mul.rn.f32 %oA3,%oA3,%f4;
 fma.rn.f32 %oA3,%v3,%f5,%oA3;
FL_UP_B:
 @!%p3 bra FL_NEXT_J;
 @!%p0 bra FL_STEP_B;
 mov.f32 %mB,%f2;
 mov.f32 %lB,0f3F800000;
 mov.f32 %oB0,%v0;
 mov.f32 %oB1,%v1;
 mov.f32 %oB2,%v2;
 mov.f32 %oB3,%v3;
 bra FL_NEXT_J;
FL_STEP_B:
 max.f32 %f3,%mB,%f2;
 sub.rn.f32 %f4,%mB,%f3;
 mul.rn.f32 %f4,%f4,0f3FB8AA3B;
 max.f32 %f4,%f4,0fC2FC0000;
 ex2.approx.f32 %f4,%f4;
 sub.rn.f32 %f5,%f2,%f3;
 mul.rn.f32 %f5,%f5,0f3FB8AA3B;
 max.f32 %f5,%f5,0fC2FC0000;
 ex2.approx.f32 %f5,%f5;
 fma.rn.f32 %lB,%lB,%f4,%f5;
 mov.f32 %mB,%f3;
 mul.rn.f32 %oB0,%oB0,%f4;
 fma.rn.f32 %oB0,%v0,%f5,%oB0;
 mul.rn.f32 %oB1,%oB1,%f4;
 fma.rn.f32 %oB1,%v1,%f5,%oB1;
 mul.rn.f32 %oB2,%oB2,%f4;
 fma.rn.f32 %oB2,%v2,%f5,%oB2;
 mul.rn.f32 %oB3,%oB3,%f4;
 fma.rn.f32 %oB3,%v3,%f5,%oB3;
FL_NEXT_J:
 add.u64 %rd13,%rd13,512;
 add.u32 %r22,%r22,1;
 bra FL_INNER;
FL_INNER_DONE:
 bar.sync 0;
 add.u64 %rd5,%rd5,%rd11;
 add.u64 %rd6,%rd6,%rd11;
 add.u32 %r20,%r20,16;
 bra FL_OUTER;
FL_STORE:
 @!%p2 bra FL_STORE_B;
 div.rn.f32 %f1,0f3F800000,%lA;
 mul.rn.f32 %oA0,%oA0,%f1;
 mul.rn.f32 %oA1,%oA1,%f1;
 mul.rn.f32 %oA2,%oA2,%f1;
 mul.rn.f32 %oA3,%oA3,%f1;
 mul.wide.u32 %rd2,%r12,%r6;
 add.u32 %r14,%r8,%r11;
 cvt.u64.u32 %rd3,%r14;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd1,%rd2;
 @%p4 st.global.f32 [%rd2],%oA0;
 @%p5 st.global.f32 [%rd2+128],%oA1;
 @%p6 st.global.f32 [%rd2+256],%oA2;
 @%p7 st.global.f32 [%rd2+384],%oA3;
FL_STORE_B:
 @!%p3 bra FL_DONE;
 div.rn.f32 %f1,0f3F800000,%lB;
 mul.rn.f32 %oB0,%oB0,%f1;
 mul.rn.f32 %oB1,%oB1,%f1;
 mul.rn.f32 %oB2,%oB2,%f1;
 mul.rn.f32 %oB3,%oB3,%f1;
 mul.wide.u32 %rd2,%r13,%r6;
 add.u32 %r14,%r8,%r11;
 cvt.u64.u32 %rd3,%r14;
 add.u64 %rd2,%rd2,%rd3;
 shl.b64 %rd2,%rd2,2;
 add.u64 %rd2,%rd1,%rd2;
 @%p4 st.global.f32 [%rd2],%oB0;
 @%p5 st.global.f32 [%rd2+128],%oB1;
 @%p6 st.global.f32 [%rd2+256],%oB2;
 @%p7 st.global.f32 [%rd2+384],%oB3;
FL_DONE:
 ret;
}
"#,
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn emits_all_twelve_kernels() {
        let code = ptx();
        for name in [
            "rupokar_rmsnorm_modulate",
            "rupokar_convrot_quant",
            "rupokar_scale_dots",
            "rupokar_qk_norm_rope",
            "rupokar_mh_attention",
            "rupokar_mh_attention_f32",
            "rupokar_mh_attention_flash",
            "rupokar_swiglu",
            "rupokar_gated_add",
            "rupokar_dense_gemm",
            "rupokar_w8_gemm",
            "rupokar_video_qkv_reorder",
            "rupokar_layernorm",
        ] {
            assert!(code.contains(name), "missing kernel {name}");
        }
        assert!(code.contains("bar.sync 0;"));
        assert!(code.contains("rpk_exp64"));
    }
}
