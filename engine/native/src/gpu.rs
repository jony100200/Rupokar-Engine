//! Shared checked GPU ABI and first native assembly kernels.
//! One output row per GPU invocation; i8 weights and activations packed four per u32.
use crate::checkpoint::Error;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    pub rows: u32,
    pub cols: u32,
    pub words_per_row: u32,
    pub device_bytes: usize,
}
impl Plan {
    pub fn new(rows: u32, cols: u32, budget: usize) -> Result<Self, Error> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(4) || cols > 131068 {
            return Err(Error::Invalid("GPU dot shape"));
        }
        // Signed byte worst case: 128*128*K <= i32::MAX.
        let weights = (rows as usize).checked_mul(cols as usize).ok_or(Error::Budget)?;
        // Device uses u32 word indexes and byte buffers; cap at 4 GiB.
        if weights > u32::MAX as usize {
            return Err(Error::Budget);
        }
        let bytes =
            weights.checked_add(cols as usize).and_then(|v| v.checked_add(rows as usize * 4)).ok_or(Error::Budget)?;
        if bytes > budget {
            return Err(Error::Budget);
        }
        Ok(Self { rows, cols, words_per_row: cols / 4, device_bytes: bytes })
    }
    pub fn grid(self, local: u32) -> Result<u32, Error> {
        if local == 0 || local > 1024 {
            return Err(Error::Invalid("GPU group"));
        }
        Ok(self.rows.div_ceil(local))
    }
}
/// NVIDIA PTX assembly: four signed products per dp4a.
pub const PTX: &str = r#".version 6.4
.target sm_61
.address_size 64
.visible .entry rupokar_i8_dot(
 .param .u64 weights, .param .u64 activations, .param .u64 output,
 .param .u32 rows, .param .u32 words
){
 .reg .pred %p;
 .reg .b32 %r<10>;
 .reg .b64 %d<7>;
 ld.param.u64 %d0,[weights];
 ld.param.u64 %d1,[activations];
 ld.param.u64 %d2,[output];
 ld.param.u32 %r0,[rows];
 ld.param.u32 %r1,[words];
 mov.u32 %r2,%ctaid.x;
 mov.u32 %r3,%ntid.x;
 mov.u32 %r4,%tid.x;
 mad.lo.u32 %r2,%r2,%r3,%r4;
 setp.ge.u32 %p,%r2,%r0;
 @%p bra DONE;
 mul.wide.u32 %d3,%r2,%r1;
 shl.b64 %d3,%d3,2;
 add.u64 %d3,%d0,%d3;
 mov.u32 %r5,0;
 mov.u32 %r6,0;
 LOOP:
 setp.ge.u32 %p,%r5,%r1;
 @%p bra STORE;
 mul.wide.u32 %d4,%r5,4;
 add.u64 %d5,%d3,%d4;
 add.u64 %d6,%d1,%d4;
 ld.global.u32 %r7,[%d5];
 ld.global.u32 %r8,[%d6];
 dp4a.s32.s32 %r6,%r7,%r8,%r6;
 add.u32 %r5,%r5,1;
 bra LOOP;
 STORE:
 mul.wide.u32 %d4,%r2,4;
 add.u64 %d5,%d2,%d4;
 st.global.u32 [%d5],%r6;
 DONE:
 ret;
}
"#;
/// Intel Level Zero OpenCL SPIR-V assembly. Scalar reference, four bytes per word.
/// Signed products use bitwise sign extension and modular integer arithmetic.
pub fn spirv_assembly() -> String {
    let mut s = r#"OpCapability Addresses
OpCapability Kernel
OpCapability Int64
OpMemoryModel Physical64 OpenCL
OpEntryPoint Kernel %kernel "rupokar_i8_dot" %gid
OpDecorate %gid BuiltIn GlobalInvocationId
%void = OpTypeVoid
%bool = OpTypeBool
%u32 = OpTypeInt 32 0
%u64 = OpTypeInt 64 0
%v3 = OpTypeVector %u64 3
%in = OpTypePointer Input %v3
%ptr = OpTypePointer CrossWorkgroup %u32
%ft = OpTypeFunction %void %ptr %ptr %ptr %u32 %u32
%c0 = OpConstant %u32 0
%c1 = OpConstant %u32 1
%c8 = OpConstant %u32 8
%c16 = OpConstant %u32 16
%c24 = OpConstant %u32 24
%c128 = OpConstant %u32 128
%c255 = OpConstant %u32 255
%gid = OpVariable %in Input
%kernel = OpFunction %void None %ft
%w = OpFunctionParameter %ptr
%a = OpFunctionParameter %ptr
%o = OpFunctionParameter %ptr
%rows = OpFunctionParameter %u32
%words = OpFunctionParameter %u32
%entry = OpLabel
%ids = OpLoad %v3 %gid
%id64 = OpCompositeExtract %u64 %ids 0
%id = OpUConvert %u32 %id64
%valid = OpULessThan %bool %id %rows
OpBranchConditional %valid %setup %done
%setup = OpLabel
%base = OpIMul %u32 %id %words
OpBranch %loop
%loop = OpLabel
%i = OpPhi %u32 %c0 %setup %next %body
%sum = OpPhi %u32 %c0 %setup %s3 %body
%more = OpULessThan %bool %i %words
OpBranchConditional %more %body %store
%body = OpLabel
%wi = OpIAdd %u32 %base %i
%wp = OpPtrAccessChain %ptr %w %wi
%ap = OpPtrAccessChain %ptr %a %i
%wv = OpLoad %u32 %wp Aligned 4
%av = OpLoad %u32 %ap Aligned 4
"#
    .to_owned();
    for (j, shift) in [0, 8, 16, 24].into_iter().enumerate() {
        let prev = if j == 0 { "%sum".to_owned() } else { format!("%s{}", j - 1) };
        for (name, word) in [("w", "wv"), ("a", "av")] {
            s.push_str(&format!("%{name}r{j} = OpShiftRightLogical %u32 %{word} %c{shift}\n%{name}m{j} = OpBitwiseAnd %u32 %{name}r{j} %c255\n%{name}x{j} = OpBitwiseXor %u32 %{name}m{j} %c128\n%{name}s{j} = OpISub %u32 %{name}x{j} %c128\n"));
        }
        s.push_str(&format!("%p{j} = OpIMul %u32 %ws{j} %as{j}\n%s{j} = OpIAdd %u32 {prev} %p{j}\n"));
    }
    s.push_str(
        r#"%next = OpIAdd %u32 %i %c1
OpBranch %loop
%store = OpLabel
%op = OpPtrAccessChain %ptr %o %id
OpStore %op %sum Aligned 4
OpBranch %done
%done = OpLabel
OpReturn
OpFunctionEnd
"#,
    );
    s
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_plan() {
        let p = Plan::new(2048, 1024, 3 * 1024 * 1024).unwrap();
        assert_eq!(p.words_per_row, 256);
        assert_eq!(p.grid(64).unwrap(), 32);
        assert_eq!(p.device_bytes, 2106368);
        assert!(Plan::new(1, 131072, usize::MAX).is_err());
        assert!(Plan::new(1, 3, 100).is_err());
        assert!(Plan::new(2048, 1024, 1024).is_err());
        assert!(Plan::new(u32::MAX, 4, usize::MAX).is_err());
    }
    #[test]
    fn generated_kernel() {
        let s = spirv_assembly();
        assert_eq!(s.matches("OpIMul %u32 %ws").count(), 4);
        assert!(s.contains("%sum = OpPhi"));
        assert!(PTX.contains("dp4a.s32.s32"));
    }
}
