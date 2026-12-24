//! Hand-authored OpenCL C 3.0 kernels for full-GPU H3/TriPRISM transformer and W8A8 Video VAE execution.
//! Covers RMSNorm/AdaLN, ConvRot H4 butterfly + INT8 quant, packed dot scaling, Q/K RMSNorm + 3D RoPE,
//! SIMD16 FlashAttention-2 online softmax, SwiGLU, gated residuals, dense F32/BF16/F16 GEMM,
//! W8A8 DP4A GEMM, Video QKV reorder, and affine LayerNorm.

pub fn source() -> &'static str {
    r#"// Rupokar Native OpenCL 3.0 GPU Ops Kernels
#pragma OPENCL FP_CONTRACT OFF
#if defined(cl_khr_fp64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double rpk_f64;
#else
typedef float rpk_f64;
#endif

#if defined(cl_khr_subgroups)
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

#ifdef __opencl_c_integer_dot_product_input_4x8bit_packed
#define RUPOKAR_DP4A(a, b, acc) (dot_4x8packed_ss_int((a), (b)) + (acc))
#else
inline int rupokar_dp4a_sw(uint a, uint b, int acc) {
    return acc
        + (int)(char)(a & 0xffu) * (int)(char)(b & 0xffu)
        + (int)(char)((a >> 8) & 0xffu) * (int)(char)((b >> 8) & 0xffu)
        + (int)(char)((a >> 16) & 0xffu) * (int)(char)((b >> 16) & 0xffu)
        + (int)(char)((a >> 24) & 0xffu) * (int)(char)((b >> 24) & 0xffu);
}
#define RUPOKAR_DP4A(a, b, acc) rupokar_dp4a_sw((a), (b), (acc))
#endif

inline float rupokar_f16_to_f32(ushort bits) {
    uint sign = ((uint)(bits & 0x8000u)) << 16;
    uint exp = (uint)((bits >> 10) & 0x1fu);
    uint mant = (uint)(bits & 0x03ffu);
    if (exp == 0u) {
        if (mant == 0u) {
            return as_float(sign);
        }
        float v = (float)mant * 5.960464477539063e-8f; // 2^-24
        return (sign != 0u) ? -v : v;
    }
    if (exp == 31u) {
        return as_float(sign | 0x7f800000u | (mant << 13));
    }
    return as_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

// 1. RMSNorm + optional AdaLN modulation: Grid(tokens * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_rmsnorm_modulate(
    __global const float* src,
    __global float* dst,
    __global const float* restrict weight,
    __global const float* restrict modulation,
    __global const uint* restrict rows,
    const uint src_off,
    const uint dst_off,
    const uint h,
    const uint chunk,
    const uint mode,
    const float eps)
{
    __local rpk_f64 ssum[256];
    const uint lid = (uint)get_local_id(0);
    const uint tok = (uint)get_group_id(0);
    const ulong s_base = (ulong)src_off + (ulong)tok * h;
    const ulong d_base = (ulong)dst_off + (ulong)tok * h;

    rpk_f64 acc = (rpk_f64)0.0;
    for (uint j = lid; j < h; j += 256u) {
        rpk_f64 v = (rpk_f64)src[s_base + j];
        acc += v * v;
    }
    ssum[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            ssum[lid] += ssum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const rpk_f64 inv = (rpk_f64)1.0 / sqrt(ssum[0] / (rpk_f64)h + (rpk_f64)eps);

    ulong mod_base = 0ul;
    if (mode == 1u) {
        mod_base = ((ulong)rows[tok] * 6ul + (ulong)chunk) * h;
    }
    for (uint j = lid; j < h; j += 256u) {
        float y = (float)((rpk_f64)src[s_base + j] * inv) * weight[j];
        if (mode != 0u) {
            float sh = modulation[mod_base + j];
            float sc = modulation[mod_base + h + j];
            y = y * (1.0f + sc) + sh;
        }
        dst[d_base + j] = y;
    }
}

// 2. Normalized H4 Kronecker ConvRot + symmetric INT8 quantization: Grid(tokens * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_convrot_quant(
    __global const float* restrict src,
    __global float* restrict rot_tmp,
    __global char* restrict act_out,
    __global float* restrict scale_out,
    const uint src_off,
    const uint cols)
{
    __local float buf[256];
    __local float smax[256];
    const uint lid = (uint)get_local_id(0);
    const uint tok = (uint)get_group_id(0);
    const ulong s_base = (ulong)src_off + (ulong)tok * cols;
    const ulong t_base = (ulong)tok * cols;

    float local_max = 0.0f;
    for (uint g = 0u; g < cols; g += 256u) {
        buf[lid] = src[s_base + g + lid];
        barrier(CLK_LOCAL_MEM_FENCE);

        // 4 radix-4 Walsh-Hadamard stages matching packed::rotate
        for (uint stage = 0u; stage < 4u; ++stage) {
            if (lid < 64u) {
                uint stride = 1u << (2u * stage);
                uint shift = 2u * stage;
                uint shl = shift + 2u;
                uint mask = stride - 1u;
                uint a = ((lid >> shift) << shl) + (lid & mask);
                uint b = a + stride;
                uint c = b + stride;
                uint d = c + stride;
                float w = buf[a];
                float x = buf[b];
                float y = buf[c];
                float z = buf[d];
                buf[a] = w + x + y - z;
                buf[b] = w + x - y + z;
                buf[c] = w - x + y + z;
                buf[d] = -w + x + y + z;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        float rv = buf[lid] * 0.0625f;
        rot_tmp[t_base + g + lid] = rv;
        local_max = fmax(local_max, fabs(rv));
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    smax[lid] = local_max;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            smax[lid] = fmax(smax[lid], smax[lid + stride]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float sc = fmax(smax[0] / 127.0f, 1e-30f);
    if (lid == 0u) {
        scale_out[tok] = sc;
    }
    for (uint j = lid; j < cols; j += 256u) {
        float q = rint(rot_tmp[t_base + j] / sc);
        q = clamp(q, -127.0f, 127.0f);
        act_out[t_base + j] = (char)convert_int_rte(q);
    }
}

// 3. Dequantize packed i32 dots into FP32 output: Grid(div_ceil(tile_rows,256)*256, tokens), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_scale_dots(
    __global const int* restrict dots,
    __global const float* restrict ch_scales,
    __global const float* restrict act_scales,
    __global float* restrict dst,
    const uint dst_off,
    const uint tile_rows,
    const uint base_row,
    const uint total_rows,
    const uint tokens)
{
    const uint r = (uint)get_global_id(0);
    const uint t = (uint)get_global_id(1);
    if (r >= tile_rows || t >= tokens) {
        return;
    }
    const uint gr = base_row + r;
    const float d = (float)dots[(ulong)t * tile_rows + r];
    const float sc = ch_scales[gr] * act_scales[t];
    dst[(ulong)dst_off + (ulong)t * total_rows + gr] = d * sc;
}

// 4. Q/K per-head RMSNorm + 3D/2D split-half RoPE: Grid(heads * 2 * 128, tokens), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_qk_norm_rope(
    __global float* restrict qkv,
    __global const float* restrict q_norm,
    __global const float* restrict k_norm,
    __global const float* restrict cos_sin,
    const uint heads,
    const uint head_dim,
    const uint rope_pairs,
    const float eps)
{
    __local rpk_f64 ssum[128];
    const uint lid = (uint)get_local_id(0);
    const uint qk_head = (uint)get_group_id(0);
    const uint tok = (uint)get_group_id(1);
    const uint is_k = qk_head / heads;
    const uint inner = heads * head_dim;
    const ulong off = (ulong)tok * (3ul * inner) + (ulong)qk_head * head_dim;
    __global float* x = qkv + off;
    __global const float* nw = (is_k != 0u) ? k_norm : q_norm;

    rpk_f64 acc = (rpk_f64)0.0;
    for (uint d = lid; d < head_dim; d += 128u) {
        rpk_f64 v = (rpk_f64)x[d];
        acc += v * v;
    }
    ssum[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            ssum[lid] += ssum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const rpk_f64 inv = (rpk_f64)1.0 / sqrt(ssum[0] / (rpk_f64)head_dim + (rpk_f64)eps);
    for (uint d = lid; d < head_dim; d += 128u) {
        x[d] = (float)((rpk_f64)x[d] * inv) * nw[d];
    }
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);

    if (rope_pairs > 0u && lid < rope_pairs) {
        const ulong cs_base = (ulong)tok * (2ul * rope_pairs);
        const float cs = cos_sin[cs_base + lid];
        const float sn = cos_sin[cs_base + rope_pairs + lid];
        const float a = x[lid];
        const float b = x[lid + rope_pairs];
        x[lid] = a * cs - b * sn;
        x[lid + rope_pairs] = a * sn + b * cs;
    }
}

// 5. Tiled FlashAttention-2 (Br=16 queries, Bc=16 K/V in 16KB SLM, head_dim <= 128):
//    Grid(heads * 256, div_ceil(tokens, 16)), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
#ifdef cl_intel_required_subgroup_size
__attribute__((intel_reqd_sub_group_size(16)))
#endif
void rupokar_mh_attention_flash(
    __global const float* restrict qkv,
    __global float* restrict out,
    const uint tokens,
    const uint heads,
    const uint head_dim,
    const float scale)
{
    __local float sk[16 * 128];
    __local float sv[16 * 128];
    __local float ss[16 * 16];
#if !defined(cl_intel_required_subgroup_size)
    __local float sred[16 * 16];
#endif
    const uint lid = (uint)get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;
    const uint head = (uint)get_group_id(0);
    const uint q_tok = (uint)get_group_id(1) * 16u + sg;
    const uint inner = heads * head_dim;
    const uint qkv_stride = inner * 3u;
    const uint h_off = head * head_dim;

    float qv[8];
    float ov[8];
    if (head_dim == 128u) {
        const ulong q_base = (ulong)q_tok * qkv_stride + h_off + lane;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            ov[c] = 0.0f;
            qv[c] = (q_tok < tokens) ? qkv[q_base + (ulong)(c * 16u)] : 0.0f;
        }
    } else if (head_dim == 64u) {
        const ulong q_base = (ulong)q_tok * qkv_stride + h_off + lane;
        ov[0] = 0.0f;
        ov[1] = 0.0f;
        ov[2] = 0.0f;
        ov[3] = 0.0f;
        qv[0] = (q_tok < tokens) ? qkv[q_base] : 0.0f;
        qv[1] = (q_tok < tokens) ? qkv[q_base + 16ul] : 0.0f;
        qv[2] = (q_tok < tokens) ? qkv[q_base + 32ul] : 0.0f;
        qv[3] = (q_tok < tokens) ? qkv[q_base + 48ul] : 0.0f;
    } else {
        for (uint c = 0u; c < 8u; ++c) {
            const uint d = lane + c * 16u;
            ov[c] = 0.0f;
            if (q_tok < tokens && d < head_dim) {
                qv[c] = qkv[(ulong)q_tok * qkv_stride + h_off + d];
            } else {
                qv[c] = 0.0f;
            }
        }
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (uint k_base = 0u; k_base < tokens; k_base += 16u) {
        const uint rem = tokens - k_base;
        const uint bc = (rem < 16u) ? rem : 16u;
        const uint total_kv = bc * head_dim;
        if (head_dim == 128u) {
            for (uint u = lid; u < total_kv; u += 256u) {
                const uint kt = u >> 7;
                const uint kd = u & 127u;
                const ulong kv_idx = (ulong)(k_base + kt) * qkv_stride + inner + h_off + kd;
                sk[(kt << 7) | kd] = qkv[kv_idx];
                sv[(kt << 7) | kd] = qkv[kv_idx + inner];
            }
        } else if (head_dim == 64u) {
            for (uint u = lid; u < total_kv; u += 256u) {
                const uint kt = u >> 6;
                const uint kd = u & 63u;
                const ulong kv_idx = (ulong)(k_base + kt) * qkv_stride + inner + h_off + kd;
                sk[(kt << 6) | kd] = qkv[kv_idx];
                sv[(kt << 6) | kd] = qkv[kv_idx + inner];
            }
        } else {
            for (uint u = lid; u < total_kv; u += 256u) {
                const uint kt = u / head_dim;
                const uint kd = u - kt * head_dim;
                const ulong kv_idx = (ulong)(k_base + kt) * qkv_stride + inner + h_off + kd;
                sk[kt * 128u + kd] = qkv[kv_idx];
                sv[kt * 128u + kd] = qkv[kv_idx + inner];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float m_tile = -INFINITY;
        if (head_dim == 128u) {
            if (bc == 16u) {
                for (uint j0 = 0u; j0 < 16u; j0 += 4u) {
                    const uint k0 = (j0 << 7) + lane;
                    const uint k1 = k0 + 128u;
                    const uint k2 = k0 + 256u;
                    const uint k3 = k0 + 384u;
                    float p0 = qv[0] * sk[k0];
                    float p1 = qv[0] * sk[k1];
                    float p2 = qv[0] * sk[k2];
                    float p3 = qv[0] * sk[k3];
                    p0 = mad(qv[1], sk[k0 + 16u], p0);
                    p1 = mad(qv[1], sk[k1 + 16u], p1);
                    p2 = mad(qv[1], sk[k2 + 16u], p2);
                    p3 = mad(qv[1], sk[k3 + 16u], p3);
                    p0 = mad(qv[2], sk[k0 + 32u], p0);
                    p1 = mad(qv[2], sk[k1 + 32u], p1);
                    p2 = mad(qv[2], sk[k2 + 32u], p2);
                    p3 = mad(qv[2], sk[k3 + 32u], p3);
                    p0 = mad(qv[3], sk[k0 + 48u], p0);
                    p1 = mad(qv[3], sk[k1 + 48u], p1);
                    p2 = mad(qv[3], sk[k2 + 48u], p2);
                    p3 = mad(qv[3], sk[k3 + 48u], p3);
                    p0 = mad(qv[4], sk[k0 + 64u], p0);
                    p1 = mad(qv[4], sk[k1 + 64u], p1);
                    p2 = mad(qv[4], sk[k2 + 64u], p2);
                    p3 = mad(qv[4], sk[k3 + 64u], p3);
                    p0 = mad(qv[5], sk[k0 + 80u], p0);
                    p1 = mad(qv[5], sk[k1 + 80u], p1);
                    p2 = mad(qv[5], sk[k2 + 80u], p2);
                    p3 = mad(qv[5], sk[k3 + 80u], p3);
                    p0 = mad(qv[6], sk[k0 + 96u], p0);
                    p1 = mad(qv[6], sk[k1 + 96u], p1);
                    p2 = mad(qv[6], sk[k2 + 96u], p2);
                    p3 = mad(qv[6], sk[k3 + 96u], p3);
                    p0 = mad(qv[7], sk[k0 + 112u], p0);
                    p1 = mad(qv[7], sk[k1 + 112u], p1);
                    p2 = mad(qv[7], sk[k2 + 112u], p2);
                    p3 = mad(qv[7], sk[k3 + 112u], p3);
#ifdef cl_intel_required_subgroup_size
                    const float s0 = sub_group_reduce_add(p0) * scale;
                    const float s1 = sub_group_reduce_add(p1) * scale;
                    const float s2 = sub_group_reduce_add(p2) * scale;
                    const float s3 = sub_group_reduce_add(p3) * scale;
#else
                    const float ps[4] = { p0, p1, p2, p3 };
                    float sr[4];
                    for (uint q = 0u; q < 4u; ++q) {
                        sred[sg * 16u + lane] = ps[q];
                        barrier(CLK_LOCAL_MEM_FENCE);
                        float red = sred[sg * 16u];
                        for (uint r = 1u; r < 16u; ++r) {
                            red += sred[sg * 16u + r];
                        }
                        sr[q] = red * scale;
                        barrier(CLK_LOCAL_MEM_FENCE);
                    }
                    const float s0 = sr[0];
                    const float s1 = sr[1];
                    const float s2 = sr[2];
                    const float s3 = sr[3];
#endif
                    if (lane == 0u) {
                        ss[sg * 16u + j0] = s0;
                        ss[sg * 16u + j0 + 1u] = s1;
                        ss[sg * 16u + j0 + 2u] = s2;
                        ss[sg * 16u + j0 + 3u] = s3;
                    }
                    m_tile = fmax(m_tile, fmax(fmax(s0, s1), fmax(s2, s3)));
                }
            } else {
                for (uint j = 0u; j < bc; ++j) {
                    const uint k_off = (j << 7) + lane;
                    float part = qv[0] * sk[k_off];
                    part = mad(qv[1], sk[k_off + 16u], part);
                    part = mad(qv[2], sk[k_off + 32u], part);
                    part = mad(qv[3], sk[k_off + 48u], part);
                    part = mad(qv[4], sk[k_off + 64u], part);
                    part = mad(qv[5], sk[k_off + 80u], part);
                    part = mad(qv[6], sk[k_off + 96u], part);
                    part = mad(qv[7], sk[k_off + 112u], part);
#ifdef cl_intel_required_subgroup_size
                    const float score = sub_group_reduce_add(part) * scale;
#else
                    sred[sg * 16u + lane] = part;
                    barrier(CLK_LOCAL_MEM_FENCE);
                    float red = sred[sg * 16u];
                    for (uint r = 1u; r < 16u; ++r) {
                        red += sred[sg * 16u + r];
                    }
                    const float score = red * scale;
                    barrier(CLK_LOCAL_MEM_FENCE);
#endif
                    if (lane == 0u) {
                        ss[sg * 16u + j] = score;
                    }
                    m_tile = fmax(m_tile, score);
                }
            }
        } else if (head_dim == 64u) {
            for (uint j = 0u; j < bc; ++j) {
                const uint k_off = (j << 6) + lane;
                float part = qv[0] * sk[k_off];
                part = mad(qv[1], sk[k_off + 16u], part);
                part = mad(qv[2], sk[k_off + 32u], part);
                part = mad(qv[3], sk[k_off + 48u], part);
#ifdef cl_intel_required_subgroup_size
                const float score = sub_group_reduce_add(part) * scale;
#else
                sred[sg * 16u + lane] = part;
                barrier(CLK_LOCAL_MEM_FENCE);
                float red = sred[sg * 16u];
                for (uint r = 1u; r < 16u; ++r) {
                    red += sred[sg * 16u + r];
                }
                const float score = red * scale;
                barrier(CLK_LOCAL_MEM_FENCE);
#endif
                if (lane == 0u) {
                    ss[sg * 16u + j] = score;
                }
                m_tile = fmax(m_tile, score);
            }
        } else {
            for (uint j = 0u; j < bc; ++j) {
                float part = 0.0f;
                for (uint c = 0u; c < 8u; ++c) {
                    const uint d = lane + c * 16u;
                    if (d < head_dim) {
                        part = mad(qv[c], sk[j * 128u + d], part);
                    }
                }
#ifdef cl_intel_required_subgroup_size
                const float score = sub_group_reduce_add(part) * scale;
#else
                sred[sg * 16u + lane] = part;
                barrier(CLK_LOCAL_MEM_FENCE);
                float red = sred[sg * 16u];
                for (uint r = 1u; r < 16u; ++r) {
                    red += sred[sg * 16u + r];
                }
                const float score = red * scale;
                barrier(CLK_LOCAL_MEM_FENCE);
#endif
                if (lane == 0u) {
                    ss[sg * 16u + j] = score;
                }
                m_tile = fmax(m_tile, score);
            }
        }
#ifdef cl_intel_required_subgroup_size
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        const float m_new = fmax(m, m_tile);
        const float old_w = (k_base == 0u) ? 0.0f : native_exp2((m - m_new) * 1.4426950408889634f);
        l *= old_w;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            ov[c] *= old_w;
        }
        m = m_new;
        if (head_dim == 128u) {
            for (uint j = 0u; j < bc; ++j) {
                const float p = native_exp2((ss[sg * 16u + j] - m) * 1.4426950408889634f);
                l += p;
                const uint v_off = (j << 7) + lane;
                ov[0] = mad(sv[v_off], p, ov[0]);
                ov[1] = mad(sv[v_off + 16u], p, ov[1]);
                ov[2] = mad(sv[v_off + 32u], p, ov[2]);
                ov[3] = mad(sv[v_off + 48u], p, ov[3]);
                ov[4] = mad(sv[v_off + 64u], p, ov[4]);
                ov[5] = mad(sv[v_off + 80u], p, ov[5]);
                ov[6] = mad(sv[v_off + 96u], p, ov[6]);
                ov[7] = mad(sv[v_off + 112u], p, ov[7]);
            }
        } else if (head_dim == 64u) {
            for (uint j = 0u; j < bc; ++j) {
                const float p = native_exp2((ss[sg * 16u + j] - m) * 1.4426950408889634f);
                l += p;
                const uint v_off = (j << 6) + lane;
                ov[0] = mad(sv[v_off], p, ov[0]);
                ov[1] = mad(sv[v_off + 16u], p, ov[1]);
                ov[2] = mad(sv[v_off + 32u], p, ov[2]);
                ov[3] = mad(sv[v_off + 48u], p, ov[3]);
            }
        } else {
            for (uint j = 0u; j < bc; ++j) {
                const float p = native_exp2((ss[sg * 16u + j] - m) * 1.4426950408889634f);
                l += p;
                for (uint c = 0u; c < 8u; ++c) {
                    const uint d = lane + c * 16u;
                    if (d < head_dim) {
                        ov[c] = mad(sv[j * 128u + d], p, ov[c]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (q_tok < tokens) {
        const float inv_l = 1.0f / l;
        const ulong o_base = (ulong)q_tok * inner + h_off;
        if (head_dim == 128u) {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                out[o_base + lane + c * 16u] = ov[c] * inv_l;
            }
        } else if (head_dim == 64u) {
            out[o_base + lane] = ov[0] * inv_l;
            out[o_base + lane + 16u] = ov[1] * inv_l;
            out[o_base + lane + 32u] = ov[2] * inv_l;
            out[o_base + lane + 48u] = ov[3] * inv_l;
        } else {
            for (uint c = 0u; c < 8u; ++c) {
                const uint d = lane + c * 16u;
                if (d < head_dim) {
                    out[o_base + d] = ov[c] * inv_l;
                }
            }
        }
    }
}

// 5b. Exact FP64 multi-head attention (matches CPU FP64 online softmax): Grid(heads * 128, tokens), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_mh_attention_f64(
    __global const float* restrict qkv,
    __global float* restrict out,
    const uint tokens,
    const uint heads,
    const uint head_dim,
    const float scale)
{
    __local rpk_f64 sdot[128];
    const uint d = (uint)get_local_id(0);
    const uint h = (uint)get_group_id(0);
    const uint t = (uint)get_group_id(1);
    if (h >= heads || t >= tokens) {
        return;
    }
    const uint inner = heads * head_dim;
    const uint row3 = 3u * inner;
    const uint h_off = h * head_dim;
    const rpk_f64 dscale = (rpk_f64)1.0 / sqrt((rpk_f64)head_dim);

    const rpk_f64 qv = (d < head_dim) ? (rpk_f64)qkv[(ulong)t * row3 + h_off + d] : (rpk_f64)0.0;
    rpk_f64 mx = (rpk_f64)(-INFINITY);
    rpk_f64 z = (rpk_f64)0.0;
    float ov = 0.0f;

    for (uint j = 0u; j < tokens; ++j) {
        const ulong kv_base = (ulong)j * row3 + inner + h_off;
        const rpk_f64 kv = (d < head_dim) ? (rpk_f64)qkv[kv_base + d] : (rpk_f64)0.0;
        sdot[d] = (d < head_dim) ? (qv * kv) : (rpk_f64)0.0;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = 64u; stride > 0u; stride >>= 1u) {
            if (d < stride) {
                sdot[d] += sdot[d + stride];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const rpk_f64 sc = sdot[0] * dscale;
        barrier(CLK_LOCAL_MEM_FENCE);
        const rpk_f64 m = fmax(mx, sc);
        const rpk_f64 old_w = (j == 0u) ? (rpk_f64)0.0 : exp(mx - m);
        const rpk_f64 cur_w = exp(sc - m);
        z = z * old_w + cur_w;
        if (d < head_dim) {
            const rpk_f64 vv = (rpk_f64)qkv[kv_base + inner + d];
            ov = (float)((rpk_f64)ov * old_w + vv * cur_w);
        }
        mx = m;
    }
    if (d < head_dim) {
        out[(ulong)t * inner + h_off + d] = (float)((rpk_f64)ov / z);
    }
}

// 6. SwiGLU compaction: Grid(div_ceil(ffn,256)*256, tokens), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_swiglu(
    __global const float* restrict src,
    __global float* restrict dst,
    const uint ffn,
    const uint tokens)
{
    const uint j = (uint)get_global_id(0);
    const uint t = (uint)get_global_id(1);
    if (j >= ffn || t >= tokens) {
        return;
    }
    const ulong s_base = (ulong)t * (2ul * ffn) + j;
    const float gate = src[s_base];
    const float up = src[s_base + ffn];
    const float e = (float)exp(-(rpk_f64)gate);
    dst[(ulong)t * ffn + j] = (gate / (1.0f + e)) * up;
}

// 7. Gated residual add: Grid(div_ceil(h,256)*256, tokens), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_gated_add(
    __global float* restrict hidden,
    __global const float* restrict delta,
    __global const float* restrict modulation,
    __global const uint* restrict rows,
    const uint h,
    const uint chunk,
    const uint tokens)
{
    const uint j = (uint)get_global_id(0);
    const uint t = (uint)get_global_id(1);
    if (j >= h || t >= tokens) {
        return;
    }
    const ulong idx = (ulong)t * h + j;
    const ulong mod_idx = ((ulong)rows[t] * 6ul + (ulong)chunk) * h + j;
    hidden[idx] += delta[idx] * modulation[mod_idx];
}

// 8. SLM-tiled F32/BF16/F16 dense GEMM (up to 8 tokens/thread): Grid(div_ceil(tile_rows,128)*128, div_ceil(tokens,8)), Local(128, 1)
// dtype_code bits [0..1]: 0=F32, 1=BF16, 2=F16; bit [2]: 0=FP64 accum, 1=FP32 accum
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_dense_gemm(
    __global const uchar* restrict weight,
    __global const float* restrict src,
    __global const float* restrict bias,
    __global float* restrict dst,
    const uint src_off,
    const uint dst_off,
    const uint tile_rows,
    const uint cols,
    const uint tokens,
    const uint dtype_code,
    const uint total_rows,
    const uint base_row,
    const uint has_bias)
{
    __local float smem_src[8 * 16];
    const uint lid = (uint)get_local_id(0);
    const uint r = (uint)get_global_id(0);
    const uint tb = (uint)get_global_id(1) * 8u;
    const uint rem = (tb < tokens) ? (tokens - tb) : 0u;
    const uint count = (rem < 8u) ? rem : 8u;
    const int active = (r < tile_rows && count > 0u);
    const uint kind = dtype_code & 3u;
    const uint fp32_acc = (dtype_code >> 2) & 1u;

    rpk_f64 acc64[8];
    float acc32[8];
    for (uint i = 0u; i < 8u; ++i) {
        acc64[i] = (rpk_f64)0.0;
        acc32[i] = 0.0f;
    }

    __global const float* restrict w_f32 = (__global const float*)weight;
    __global const ushort* restrict w_u16 = (__global const ushort*)weight;
    const ulong row_w_idx = (ulong)r * cols;
    const uint a_tok = lid >> 4;
    const uint a_k = lid & 15u;

#define RPK_DENSE_8_F32(W0, W1, W2, W3, W4, W5, W6, W7, OFF) \
    do { \
        for (uint i = 0u; i < count; ++i) { \
            const uint sb = (i << 4) + (OFF); \
            float cur = acc32[i]; \
            cur = fma((W0), smem_src[sb + 0u], cur); \
            cur = fma((W1), smem_src[sb + 1u], cur); \
            cur = fma((W2), smem_src[sb + 2u], cur); \
            cur = fma((W3), smem_src[sb + 3u], cur); \
            cur = fma((W4), smem_src[sb + 4u], cur); \
            cur = fma((W5), smem_src[sb + 5u], cur); \
            cur = fma((W6), smem_src[sb + 6u], cur); \
            acc32[i] = fma((W7), smem_src[sb + 7u], cur); \
        } \
    } while (0)

#define RPK_DENSE_8_F64(W0, W1, W2, W3, W4, W5, W6, W7, OFF) \
    do { \
        const rpk_f64 d0 = (rpk_f64)(W0), d1 = (rpk_f64)(W1), d2 = (rpk_f64)(W2), d3 = (rpk_f64)(W3); \
        const rpk_f64 d4 = (rpk_f64)(W4), d5 = (rpk_f64)(W5), d6 = (rpk_f64)(W6), d7 = (rpk_f64)(W7); \
        for (uint i = 0u; i < count; ++i) { \
            const uint sb = (i << 4) + (OFF); \
            rpk_f64 cur = acc64[i]; \
            cur += d0 * (rpk_f64)smem_src[sb + 0u]; \
            cur += d1 * (rpk_f64)smem_src[sb + 1u]; \
            cur += d2 * (rpk_f64)smem_src[sb + 2u]; \
            cur += d3 * (rpk_f64)smem_src[sb + 3u]; \
            cur += d4 * (rpk_f64)smem_src[sb + 4u]; \
            cur += d5 * (rpk_f64)smem_src[sb + 5u]; \
            cur += d6 * (rpk_f64)smem_src[sb + 6u]; \
            cur += d7 * (rpk_f64)smem_src[sb + 7u]; \
            acc64[i] = cur; \
        } \
    } while (0)

    for (uint k = 0u; k < cols; k += 16u) {
        smem_src[lid] = (a_tok < count && (k + a_k) < cols)
            ? src[(ulong)src_off + (ulong)(tb + a_tok) * cols + k + a_k]
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);

        if (active) {
            const uint lim = (cols - k < 16u) ? (cols - k) : 16u;
            if (lim == 16u) {
                if (kind == 1u) {
                    const ushort8 v0 = vload8(0, w_u16 + row_w_idx + k);
                    const ushort8 v1 = vload8(1, w_u16 + row_w_idx + k);
                    const float w0 = as_float(((uint)v0.s0) << 16);
                    const float w1 = as_float(((uint)v0.s1) << 16);
                    const float w2 = as_float(((uint)v0.s2) << 16);
                    const float w3 = as_float(((uint)v0.s3) << 16);
                    const float w4 = as_float(((uint)v0.s4) << 16);
                    const float w5 = as_float(((uint)v0.s5) << 16);
                    const float w6 = as_float(((uint)v0.s6) << 16);
                    const float w7 = as_float(((uint)v0.s7) << 16);
                    const float u0 = as_float(((uint)v1.s0) << 16);
                    const float u1 = as_float(((uint)v1.s1) << 16);
                    const float u2 = as_float(((uint)v1.s2) << 16);
                    const float u3 = as_float(((uint)v1.s3) << 16);
                    const float u4 = as_float(((uint)v1.s4) << 16);
                    const float u5 = as_float(((uint)v1.s5) << 16);
                    const float u6 = as_float(((uint)v1.s6) << 16);
                    const float u7 = as_float(((uint)v1.s7) << 16);
                    if (fp32_acc != 0u) {
                        RPK_DENSE_8_F32(w0, w1, w2, w3, w4, w5, w6, w7, 0u);
                        RPK_DENSE_8_F32(u0, u1, u2, u3, u4, u5, u6, u7, 8u);
                    } else {
                        RPK_DENSE_8_F64(w0, w1, w2, w3, w4, w5, w6, w7, 0u);
                        RPK_DENSE_8_F64(u0, u1, u2, u3, u4, u5, u6, u7, 8u);
                    }
                } else if (kind == 0u) {
                    const float8 v0 = vload8(0, w_f32 + row_w_idx + k);
                    const float8 v1 = vload8(1, w_f32 + row_w_idx + k);
                    if (fp32_acc != 0u) {
                        RPK_DENSE_8_F32(v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7, 0u);
                        RPK_DENSE_8_F32(v1.s0, v1.s1, v1.s2, v1.s3, v1.s4, v1.s5, v1.s6, v1.s7, 8u);
                    } else {
                        RPK_DENSE_8_F64(v0.s0, v0.s1, v0.s2, v0.s3, v0.s4, v0.s5, v0.s6, v0.s7, 0u);
                        RPK_DENSE_8_F64(v1.s0, v1.s1, v1.s2, v1.s3, v1.s4, v1.s5, v1.s6, v1.s7, 8u);
                    }
                } else {
                    const ushort8 v0 = vload8(0, w_u16 + row_w_idx + k);
                    const ushort8 v1 = vload8(1, w_u16 + row_w_idx + k);
                    const float w0 = rupokar_f16_to_f32(v0.s0);
                    const float w1 = rupokar_f16_to_f32(v0.s1);
                    const float w2 = rupokar_f16_to_f32(v0.s2);
                    const float w3 = rupokar_f16_to_f32(v0.s3);
                    const float w4 = rupokar_f16_to_f32(v0.s4);
                    const float w5 = rupokar_f16_to_f32(v0.s5);
                    const float w6 = rupokar_f16_to_f32(v0.s6);
                    const float w7 = rupokar_f16_to_f32(v0.s7);
                    const float u0 = rupokar_f16_to_f32(v1.s0);
                    const float u1 = rupokar_f16_to_f32(v1.s1);
                    const float u2 = rupokar_f16_to_f32(v1.s2);
                    const float u3 = rupokar_f16_to_f32(v1.s3);
                    const float u4 = rupokar_f16_to_f32(v1.s4);
                    const float u5 = rupokar_f16_to_f32(v1.s5);
                    const float u6 = rupokar_f16_to_f32(v1.s6);
                    const float u7 = rupokar_f16_to_f32(v1.s7);
                    if (fp32_acc != 0u) {
                        RPK_DENSE_8_F32(w0, w1, w2, w3, w4, w5, w6, w7, 0u);
                        RPK_DENSE_8_F32(u0, u1, u2, u3, u4, u5, u6, u7, 8u);
                    } else {
                        RPK_DENSE_8_F64(w0, w1, w2, w3, w4, w5, w6, w7, 0u);
                        RPK_DENSE_8_F64(u0, u1, u2, u3, u4, u5, u6, u7, 8u);
                    }
                }
            } else {
                for (uint s = 0u; s < lim; ++s) {
                    float w = 0.0f;
                    if (kind == 1u) {
                        w = as_float(((uint)w_u16[row_w_idx + k + s]) << 16);
                    } else if (kind == 0u) {
                        w = w_f32[row_w_idx + k + s];
                    } else {
                        w = rupokar_f16_to_f32(w_u16[row_w_idx + k + s]);
                    }
                    if (fp32_acc != 0u) {
                        for (uint i = 0u; i < count; ++i) {
                            acc32[i] = fma(w, smem_src[(i << 4) + s], acc32[i]);
                        }
                    } else {
                        const rpk_f64 wd = (rpk_f64)w;
                        for (uint i = 0u; i < count; ++i) {
                            acc64[i] += wd * (rpk_f64)smem_src[(i << 4) + s];
                        }
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

#undef RPK_DENSE_8_F32
#undef RPK_DENSE_8_F64

    if (active) {
        const uint gr = base_row + r;
        const float b = (has_bias != 0u) ? bias[gr] : 0.0f;
        for (uint i = 0u; i < count; ++i) {
            float val = (fp32_acc != 0u) ? acc32[i] : (float)acc64[i];
            dst[(ulong)dst_off + (ulong)(tb + i) * total_rows + gr] = val + b;
        }
    }
}

// 9. W8A8 DP4A GEMM (16 tokens/thread, cooperative SLM activation tile): Grid(div_ceil(tile_rows,128)*128, div_ceil(tokens,16)), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_w8_gemm(
    __global const uint* restrict weights,
    __global const float* restrict w_scales,
    __global const uint* restrict act,
    __global const float* restrict act_scales,
    __global const float* restrict bias,
    __global float* restrict dst,
    const uint tile_rows,
    const uint cols,
    const uint tokens,
    const uint total_rows,
    const uint base_row,
    const uint has_bias)
{
    __attribute__((aligned(16))) __local uint smem_act[128];
    const uint lid = (uint)get_local_id(0);
    const uint r = (uint)get_global_id(0);
    const uint tb = (uint)get_global_id(1) * 16u;
    const int active = (r < tile_rows && tb < tokens);
    const uint rem = (tb < tokens) ? (tokens - tb) : 0u;
    const uint count = (rem < 16u) ? rem : 16u;
    const uint k_words = cols >> 2;
    const ulong w_base = (ulong)r * k_words;

    int acc[16];
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = 0;
    }
    for (uint kw = 0u; kw < k_words; kw += 8u) {
        const uint a_tok = lid >> 3;
        const uint a_w = lid & 7u;
        smem_act[lid] = (a_tok < count && (kw + a_w) < k_words) ? act[(ulong)(tb + a_tok) * k_words + kw + a_w] : 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            const uint s_lim = (k_words - kw < 8u) ? (k_words - kw) : 8u;
            if (count == 16u && s_lim == 8u) {
                const __local uint4* smem_act4 = (const __local uint4*)smem_act;
                const uint4 w0 = vload4(0, weights + w_base + kw);
                const uint4 w1 = vload4(0, weights + w_base + kw + 4u);
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    const uint4 a0 = smem_act4[i << 1];
                    const uint4 a1 = smem_act4[(i << 1) | 1u];
                    int cur = acc[i];
                    cur = RUPOKAR_DP4A(w0.x, a0.x, cur);
                    cur = RUPOKAR_DP4A(w0.y, a0.y, cur);
                    cur = RUPOKAR_DP4A(w0.z, a0.z, cur);
                    cur = RUPOKAR_DP4A(w0.w, a0.w, cur);
                    cur = RUPOKAR_DP4A(w1.x, a1.x, cur);
                    cur = RUPOKAR_DP4A(w1.y, a1.y, cur);
                    cur = RUPOKAR_DP4A(w1.z, a1.z, cur);
                    acc[i] = RUPOKAR_DP4A(w1.w, a1.w, cur);
                }
            } else {
                for (uint s = 0u; s < s_lim; ++s) {
                    const uint wv = weights[w_base + kw + s];
                    for (uint i = 0u; i < count; ++i) {
                        acc[i] = RUPOKAR_DP4A(wv, smem_act[i * 8u + s], acc[i]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active) {
        const uint gr = base_row + r;
        const float ws = w_scales[gr];
        const float b = (has_bias != 0u) ? bias[gr] : 0.0f;
        for (uint i = 0u; i < count; ++i) {
            const float sc = ws * act_scales[tb + i];
            dst[(ulong)(tb + i) * total_rows + gr] = (float)acc[i] * sc + b;
        }
    }
}

// 10. Video VAE head-interleaved [T, H, 3, D] -> [T, 3, H, D]: Grid(div_ceil(N, 256)*256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_video_qkv_reorder(
    __global const float* restrict src,
    __global float* restrict dst,
    const uint tokens,
    const uint heads,
    const uint head_dim)
{
    const uint idx = (uint)get_global_id(0);
    const uint inner = heads * head_dim;
    const uint row3 = 3u * inner;
    const ulong total = (ulong)tokens * row3;
    if ((ulong)idx >= total) {
        return;
    }
    const uint tok = idx / row3;
    const uint rem_tok = idx - tok * row3;
    const uint qkv = rem_tok / inner;
    const uint rem_inner = rem_tok - qkv * inner;
    const uint head = rem_inner / head_dim;
    const uint dim = rem_inner - head * head_dim;
    const ulong src_idx = (ulong)tok * row3 + ((ulong)head * 3ul + qkv) * head_dim + dim;
    dst[idx] = src[src_idx];
}

// 11. Affine LayerNorm (two-pass FP64 mean & variance): Grid(tokens * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_layernorm(
    __global const float* restrict src,
    __global float* restrict dst,
    __global const float* restrict weight,
    __global const float* restrict bias,
    const uint h,
    const float eps)
{
    __local rpk_f64 ssum[256];
    const uint lid = (uint)get_local_id(0);
    const uint tok = (uint)get_group_id(0);
    const ulong base = (ulong)tok * h;

    rpk_f64 sum = (rpk_f64)0.0;
    for (uint j = lid; j < h; j += 256u) {
        sum += (rpk_f64)src[base + j];
    }
    ssum[lid] = sum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            ssum[lid] += ssum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const rpk_f64 mean = ssum[0] / (rpk_f64)h;
    barrier(CLK_LOCAL_MEM_FENCE);

    rpk_f64 vsum = (rpk_f64)0.0;
    for (uint j = lid; j < h; j += 256u) {
        rpk_f64 d = (rpk_f64)src[base + j] - mean;
        vsum += d * d;
    }
    ssum[lid] = vsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (lid < stride) {
            ssum[lid] += ssum[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const rpk_f64 inv = (rpk_f64)1.0 / sqrt(ssum[0] / (rpk_f64)h + (rpk_f64)eps);
    for (uint j = lid; j < h; j += 256u) {
        float norm = (float)(((rpk_f64)src[base + j] - mean) * inv);
        dst[base + j] = norm * weight[j] + bias[j];
    }
}

// 13. Indexed FlashAttention-2 for head_dim=64 (Sol-H3-VAE shifted-window + global attention):
//     Grid(heads * 256, div_ceil(q_len, 16)), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
#ifdef cl_intel_required_subgroup_size
__attribute__((intel_reqd_sub_group_size(16)))
#endif
void rupokar_mh_attention_indexed_64(
    __global const float* restrict qkv_ring,
    __global float* restrict out_ring,
    __global const uint* restrict idx_buf,
    const uint q_off,
    const uint q_len,
    const uint k_off,
    const uint k_len,
    const uint heads,
    const float scale)
{
    __local float sk[16 * 64];
    __local float sv[16 * 64];
    __local float ss[16 * 16];
    __local uint sk_idx[16];
#if !defined(cl_intel_required_subgroup_size)
    __local float sred[16 * 16];
#endif
    const uint lid = (uint)get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;
    const uint head = (uint)get_group_id(0);
    const uint q_pos = (uint)get_group_id(1) * 16u + sg;
    const uint inner = heads * 64u;
    const uint qkv_stride = inner * 3u;
    const uint h_off = head * 64u;

    const uint qr = (q_pos < q_len) ? idx_buf[q_off + q_pos] : 0u;
    const ulong q_base = (ulong)qr * qkv_stride + h_off + lane;
    float qv0 = (q_pos < q_len) ? qkv_ring[q_base] : 0.0f;
    float qv1 = (q_pos < q_len) ? qkv_ring[q_base + 16ul] : 0.0f;
    float qv2 = (q_pos < q_len) ? qkv_ring[q_base + 32ul] : 0.0f;
    float qv3 = (q_pos < q_len) ? qkv_ring[q_base + 48ul] : 0.0f;
    float ov0 = 0.0f, ov1 = 0.0f, ov2 = 0.0f, ov3 = 0.0f;
    float m = -INFINITY;
    float l = 0.0f;

    for (uint k_base = 0u; k_base < k_len; k_base += 16u) {
        const uint rem = k_len - k_base;
        const uint bc = (rem < 16u) ? rem : 16u;
        if (lid < bc) {
            sk_idx[lid] = idx_buf[k_off + k_base + lid];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const uint total_kv = bc * 64u;
        for (uint u = lid; u < total_kv; u += 256u) {
            const uint kt = u >> 6;
            const uint kd = u & 63u;
            const ulong kv_idx = (ulong)sk_idx[kt] * qkv_stride + inner + h_off + kd;
            sk[(kt << 6) | kd] = qkv_ring[kv_idx];
            sv[(kt << 6) | kd] = qkv_ring[kv_idx + inner];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        float m_tile = -INFINITY;
        for (uint j = 0u; j < bc; ++j) {
            const uint ko = (j << 6) + lane;
            float part = qv0 * sk[ko];
            part = mad(qv1, sk[ko + 16u], part);
            part = mad(qv2, sk[ko + 32u], part);
            part = mad(qv3, sk[ko + 48u], part);
#ifdef cl_intel_required_subgroup_size
            const float score = sub_group_reduce_add(part) * scale;
#else
            sred[sg * 16u + lane] = part;
            barrier(CLK_LOCAL_MEM_FENCE);
            float red = sred[sg * 16u];
            for (uint r = 1u; r < 16u; ++r) {
                red += sred[sg * 16u + r];
            }
            const float score = red * scale;
            barrier(CLK_LOCAL_MEM_FENCE);
#endif
            if (lane == 0u) {
                ss[sg * 16u + j] = score;
            }
            m_tile = fmax(m_tile, score);
        }
#ifdef cl_intel_required_subgroup_size
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#else
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
        const float m_new = fmax(m, m_tile);
        const float alpha = (m == -INFINITY) ? 0.0f : native_exp2((m - m_new) * 1.44269504f);
        l *= alpha;
        ov0 *= alpha;
        ov1 *= alpha;
        ov2 *= alpha;
        ov3 *= alpha;
        for (uint j = 0u; j < bc; ++j) {
            const float p = native_exp2((ss[sg * 16u + j] - m_new) * 1.44269504f);
            l += p;
            const uint vo = (j << 6) + lane;
            ov0 = mad(p, sv[vo], ov0);
            ov1 = mad(p, sv[vo + 16u], ov1);
            ov2 = mad(p, sv[vo + 32u], ov2);
            ov3 = mad(p, sv[vo + 48u], ov3);
        }
        m = m_new;
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (q_pos < q_len) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const ulong o_base = (ulong)qr * inner + h_off + lane;
        out_ring[o_base] = ov0 * inv_l;
        out_ring[o_base + 16ul] = ov1 * inv_l;
        out_ring[o_base + 32ul] = ov2 * inv_l;
        out_ring[o_base + 48ul] = ov3 * inv_l;
    }
}

inline uint rupokar_unpack_i4x4(uint u16) {
    uint b = (u16 & 0xfu) | ((u16 & 0xf0u) << 4) | ((u16 & 0xf00u) << 8) | ((u16 & 0xf000u) << 12);
    return b | ((b & 0x08080808u) * 0x1Eu);
}

// 14. SVDQuant SmoothQuant + Sylvester/Walsh FWHT-256 + per-group-256 INT8 quant:
//     Grid(tokens * 256), Local(256). Writes smoothed F32 activations to smooth_out for rank-R lora_down.
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_svdquant_prep(
    __global const float* restrict src,
    __global const ushort* restrict smooth_scale,
    __global float* restrict smooth_out,
    __global char* restrict act_out,
    __global float* restrict scale_out,
    const uint src_off,
    const uint cols)
{
    __local float buf[256];
    __local float smax[256];
    const uint lid = (uint)get_local_id(0);
    const uint tok = (uint)get_group_id(0);
    const ulong s_base = (ulong)src_off + (ulong)tok * cols;
    const ulong t_base = (ulong)tok * cols;
    const uint groups = cols >> 8;

    for (uint g = 0u; g < groups; ++g) {
        const uint col = (g << 8) + lid;
        const float ss = as_float(((uint)smooth_scale[col]) << 16);
        const float sm = src[s_base + col] / ss;
        smooth_out[t_base + col] = sm;
        buf[lid] = sm;
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint stage = 0u; stage < 8u; ++stage) {
            const uint stride = 1u << stage;
            if (lid < 128u) {
                const uint pair = ((lid >> stage) << (stage + 1u)) + (lid & (stride - 1u));
                const float a = buf[pair];
                const float b = buf[pair + stride];
                buf[pair] = a + b;
                buf[pair + stride] = a - b;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }

        const float rv = buf[lid] * 0.0625f;
#if defined(cl_khr_subgroups)
        const float sg_m = sub_group_reduce_max(fabs(rv));
        const uint sg_id = (uint)get_sub_group_id();
        const uint sg_n = (uint)get_num_sub_groups();
        if (get_sub_group_local_id() == 0u) {
            smax[sg_id] = sg_m;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float gmax = smax[0];
        for (uint s = 1u; s < sg_n; ++s) {
            gmax = fmax(gmax, smax[s]);
        }
        const float sc = fmin(fmax(gmax / 127.0f, 1e-7f), 65504.0f);
#else
        smax[lid] = fabs(rv);
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (lid < stride) {
                smax[lid] = fmax(smax[lid], smax[lid + stride]);
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        const float sc = fmin(fmax(smax[0] / 127.0f, 1e-7f), 65504.0f);
#endif
        if (lid == 0u) {
            scale_out[(ulong)tok * groups + g] = sc;
        }
        const int q = clamp((int)rint(rv / sc), -127, 127);
        act_out[t_base + col] = (char)q;
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 15. SVDQuant W4A8 Group-256 DP4A GEMM (16 tokens/thread, branchless signed int4 unpack):
//     Grid(div_ceil(tile_rows, 128)*128, div_ceil(tokens, 16)), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_svdquant_w4a8_dp4a(
    __global const uint* restrict q_weight,
    __global const ushort* restrict w_scale,
    __global const uint* restrict act,
    __global const float* restrict act_scale,
    __global float* restrict dst,
    const uint dst_off,
    const uint tile_rows,
    const uint cols,
    const uint tokens,
    const uint total_rows,
    const uint base_row)
{
    __attribute__((aligned(16))) __local uint smem_act[128];
    const uint lid = (uint)get_local_id(0);
    const uint r = (uint)get_global_id(0);
    const uint tb = (uint)get_global_id(1) * 16u;
    const int active = (r < tile_rows && tb < tokens);
    const uint rem = (tb < tokens) ? (tokens - tb) : 0u;
    const uint count = (rem < 16u) ? rem : 16u;
    const uint groups = cols >> 8;
    const uint k_words = cols >> 2;
    const ulong row_w_u32 = (ulong)r * (cols >> 3);

    float facc[16];
    for (uint i = 0u; i < 16u; ++i) {
        facc[i] = 0.0f;
    }

    for (uint g = 0u; g < groups; ++g) {
        int gacc[16];
        for (uint i = 0u; i < 16u; ++i) {
            gacc[i] = 0;
        }
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint kw = (g << 6) + (sub << 3);
            const uint a_tok = lid >> 3;
            const uint a_w = lid & 7u;
            smem_act[lid] = (a_tok < count) ? act[(ulong)(tb + a_tok) * k_words + kw + a_w] : 0u;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (active) {
                const uint4 wq = vload4(0, q_weight + row_w_u32 + (g << 5) + (sub << 2));
                const uint w0 = rupokar_unpack_i4x4(wq.x & 0xffffu);
                const uint w1 = rupokar_unpack_i4x4(wq.x >> 16);
                const uint w2 = rupokar_unpack_i4x4(wq.y & 0xffffu);
                const uint w3 = rupokar_unpack_i4x4(wq.y >> 16);
                const uint w4 = rupokar_unpack_i4x4(wq.z & 0xffffu);
                const uint w5 = rupokar_unpack_i4x4(wq.z >> 16);
                const uint w6 = rupokar_unpack_i4x4(wq.w & 0xffffu);
                const uint w7 = rupokar_unpack_i4x4(wq.w >> 16);
                const __local uint4* smem_act4 = (const __local uint4*)smem_act;
                for (uint i = 0u; i < count; ++i) {
                    const uint4 a0 = smem_act4[i << 1];
                    const uint4 a1 = smem_act4[(i << 1) | 1u];
                    int cur = gacc[i];
                    cur = RUPOKAR_DP4A(w0, a0.x, cur);
                    cur = RUPOKAR_DP4A(w1, a0.y, cur);
                    cur = RUPOKAR_DP4A(w2, a0.z, cur);
                    cur = RUPOKAR_DP4A(w3, a0.w, cur);
                    cur = RUPOKAR_DP4A(w4, a1.x, cur);
                    cur = RUPOKAR_DP4A(w5, a1.y, cur);
                    cur = RUPOKAR_DP4A(w6, a1.z, cur);
                    gacc[i] = RUPOKAR_DP4A(w7, a1.w, cur);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (active) {
            const float ws = rupokar_f16_to_f32(w_scale[(ulong)r * groups + g]);
            for (uint i = 0u; i < count; ++i) {
                facc[i] = fma((float)gacc[i], ws * act_scale[(ulong)(tb + i) * groups + g], facc[i]);
            }
        }
    }

    if (active) {
        const uint gr = base_row + r;
        for (uint i = 0u; i < count; ++i) {
            dst[(ulong)dst_off + (ulong)(tb + i) * total_rows + gr] = facc[i];
        }
    }
}

// 16. SLM-tiled BF16 GEMM with scale & optional accumulate (SVDQuant rank-32 + external LoRA):
//     Grid(div_ceil(tile_rows, 128)*128, div_ceil(tokens, 16)), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_bf16_gemm_add(
    __global const ushort* restrict weight,
    __global const float* restrict src,
    __global float* restrict dst,
    const uint src_off,
    const uint dst_off,
    const uint tile_rows,
    const uint cols,
    const uint tokens,
    const uint total_rows,
    const uint base_row,
    const float scale,
    const uint accumulate)
{
    __local float smem_src[128];
    const uint lid = (uint)get_local_id(0);
    const uint r = (uint)get_global_id(0);
    const uint tb = (uint)get_global_id(1) * 16u;
    const int active = (r < tile_rows && tb < tokens);
    const uint rem = (tb < tokens) ? (tokens - tb) : 0u;
    const uint count = (rem < 16u) ? rem : 16u;
    const ulong row_w_base = (ulong)r * cols;

    float acc[16];
    for (uint i = 0u; i < 16u; ++i) {
        acc[i] = 0.0f;
    }

    for (uint k = 0u; k < cols; k += 8u) {
        const uint a_tok = lid >> 3;
        const uint a_k = lid & 7u;
        smem_src[lid] = (a_tok < count && (k + a_k) < cols)
            ? src[(ulong)src_off + (ulong)(tb + a_tok) * cols + k + a_k]
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            const uint lim = (cols - k < 8u) ? (cols - k) : 8u;
            if (lim == 8u) {
                const ushort8 wv = vload8(0, weight + row_w_base + k);
                const float w0 = as_float(((uint)wv.s0) << 16);
                const float w1 = as_float(((uint)wv.s1) << 16);
                const float w2 = as_float(((uint)wv.s2) << 16);
                const float w3 = as_float(((uint)wv.s3) << 16);
                const float w4 = as_float(((uint)wv.s4) << 16);
                const float w5 = as_float(((uint)wv.s5) << 16);
                const float w6 = as_float(((uint)wv.s6) << 16);
                const float w7 = as_float(((uint)wv.s7) << 16);
                for (uint i = 0u; i < count; ++i) {
                    const uint sb = i << 3;
                    float cur = acc[i];
                    cur = fma(w0, smem_src[sb + 0u], cur);
                    cur = fma(w1, smem_src[sb + 1u], cur);
                    cur = fma(w2, smem_src[sb + 2u], cur);
                    cur = fma(w3, smem_src[sb + 3u], cur);
                    cur = fma(w4, smem_src[sb + 4u], cur);
                    cur = fma(w5, smem_src[sb + 5u], cur);
                    cur = fma(w6, smem_src[sb + 6u], cur);
                    acc[i] = fma(w7, smem_src[sb + 7u], cur);
                }
            } else {
                for (uint s = 0u; s < lim; ++s) {
                    const float wv = as_float(((uint)weight[row_w_base + k + s]) << 16);
                    for (uint i = 0u; i < count; ++i) {
                        acc[i] = fma(wv, smem_src[(i << 3) + s], acc[i]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (active) {
        const uint gr = base_row + r;
        for (uint i = 0u; i < count; ++i) {
            const ulong idx = (ulong)dst_off + (ulong)(tb + i) * total_rows + gr;
            if (accumulate != 0u) {
                dst[idx] = fma(scale, acc[i], dst[idx]);
            } else {
                dst[idx] = scale * acc[i];
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_k_block_mean(
    __global const float* restrict qkv,
    __global float* restrict k_mean,
    __global float* restrict k_radius,
    const uint tokens,
    const uint heads,
    const uint head_dim)
{
    __local float s_var[128];
    const uint n_blocks = (tokens + 15u) >> 4;
    const uint bid = (uint)get_group_id(0);
    const uint head = bid / n_blocks;
    const uint blk = bid - head * n_blocks;
    const uint d = (uint)get_local_id(0);
    const uint inner = heads * head_dim;
    const uint qkv_stride = inner * 3u;
    float mean_d = 0.0f;
    float var_d = 0.0f;
    if (head < heads && d < head_dim) {
        const uint k_base = blk << 4;
        const uint rem = tokens - k_base;
        const uint bc = (rem < 16u) ? rem : 16u;
        const float inv_bc = 1.0f / (float)bc;
        const ulong base = (ulong)k_base * qkv_stride + inner + (ulong)head * head_dim + d;
        float acc = 0.0f;
        float sq = 0.0f;
        for (uint t = 0u; t < bc; ++t) {
            const float v = qkv[base + (ulong)t * qkv_stride];
            acc += v;
            sq = fma(v, v, sq);
        }
        mean_d = acc * inv_bc;
        var_d = fmax(0.0f, sq * inv_bc - mean_d * mean_d);
        k_mean[((ulong)head * n_blocks + blk) * head_dim + d] = mean_d;
    }
    s_var[d] = var_d;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 64u; s > 0u; s >>= 1) {
        if (d < s) s_var[d] += s_var[d + s];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (d == 0u && head < heads) {
        k_radius[(ulong)head * n_blocks + blk] = sqrt(s_var[0]);
    }
}

__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
#ifdef cl_intel_required_subgroup_size
__attribute__((intel_reqd_sub_group_size(16)))
#endif
void rupokar_mh_attention_sparse(
    __global const float* restrict qkv,
    __global const float* restrict k_mean,
    __global const float* restrict k_radius,
    __global float* restrict out,
    const uint tokens,
    const uint heads,
    const float scale,
    const uint sink_tokens,
    const float tau)
{
    __local float sk[16 * 128];
    __local float sv[16 * 128];
    __local float ss[16 * 16];
    __local float s_rad[16];
    __local uint keep_mask;
#if !defined(cl_intel_required_subgroup_size)
    __local float sred[16 * 16];
#endif
    const uint lid = (uint)get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;
    const uint head = (uint)get_group_id(0);
    const uint q_grp = (uint)get_group_id(1);
    const uint q_tok = q_grp * 16u + sg;
    const uint inner = heads * 128u;
    const uint qkv_stride = inner * 3u;
    const uint h_off = head * 128u;
    const uint n_blocks = (tokens + 15u) >> 4;
    const uint sink_blocks = min(n_blocks, (sink_tokens + 15u) >> 4);

    float qv[8];
    float ov[8];
    const ulong q_base = (ulong)q_tok * qkv_stride + h_off + lane;
    float q_sq = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 8u; ++c) {
        ov[c] = 0.0f;
        const float qx = (q_tok < tokens) ? qkv[q_base + (ulong)(c * 16u)] : 0.0f;
        qv[c] = qx;
        q_sq = fma(qx, qx, q_sq);
    }

    float m = -INFINITY;
    float l = 0.0f;
    int first = 1;

#ifdef cl_intel_required_subgroup_size
#define RPK_SG_SUM(val) sub_group_reduce_add(val)
#else
#define RPK_SG_SUM(val) ({ \
    sred[sg * 16u + lane] = (val); \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float _r = sred[sg * 16u]; \
    for (uint _i = 1u; _i < 16u; ++_i) _r += sred[sg * 16u + _i]; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    _r; \
})
#endif
    const float q_norm = sqrt(RPK_SG_SUM(q_sq));

#define RPK_ATTEND_BLK128(BLK_IDX) do { \
    const uint _kb = (BLK_IDX) << 4; \
    const uint _rem = tokens - _kb; \
    const uint _bc = (_rem < 16u) ? _rem : 16u; \
    const uint _total_kv = _bc << 7; \
    for (uint _u = lid; _u < _total_kv; _u += 256u) { \
        const uint _kt = _u >> 7; \
        const uint _kd = _u & 127u; \
        const ulong _kvi = (ulong)(_kb + _kt) * qkv_stride + inner + h_off + _kd; \
        sk[(_kt << 7) | _kd] = qkv[_kvi]; \
        sv[(_kt << 7) | _kd] = qkv[_kvi + inner]; \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    float _mt = -INFINITY; \
    if (_bc == 16u) { \
        for (uint _j0 = 0u; _j0 < 16u; _j0 += 4u) { \
            const uint _k0 = (_j0 << 7) + lane; \
            float _p0 = qv[0] * sk[_k0], _p1 = qv[0] * sk[_k0 + 128u], _p2 = qv[0] * sk[_k0 + 256u], _p3 = qv[0] * sk[_k0 + 384u]; \
            _p0 = mad(qv[1], sk[_k0 + 16u], _p0); _p1 = mad(qv[1], sk[_k0 + 144u], _p1); _p2 = mad(qv[1], sk[_k0 + 272u], _p2); _p3 = mad(qv[1], sk[_k0 + 400u], _p3); \
            _p0 = mad(qv[2], sk[_k0 + 32u], _p0); _p1 = mad(qv[2], sk[_k0 + 160u], _p1); _p2 = mad(qv[2], sk[_k0 + 288u], _p2); _p3 = mad(qv[2], sk[_k0 + 416u], _p3); \
            _p0 = mad(qv[3], sk[_k0 + 48u], _p0); _p1 = mad(qv[3], sk[_k0 + 176u], _p1); _p2 = mad(qv[3], sk[_k0 + 304u], _p2); _p3 = mad(qv[3], sk[_k0 + 432u], _p3); \
            _p0 = mad(qv[4], sk[_k0 + 64u], _p0); _p1 = mad(qv[4], sk[_k0 + 192u], _p1); _p2 = mad(qv[4], sk[_k0 + 320u], _p2); _p3 = mad(qv[4], sk[_k0 + 448u], _p3); \
            _p0 = mad(qv[5], sk[_k0 + 80u], _p0); _p1 = mad(qv[5], sk[_k0 + 208u], _p1); _p2 = mad(qv[5], sk[_k0 + 336u], _p2); _p3 = mad(qv[5], sk[_k0 + 464u], _p3); \
            _p0 = mad(qv[6], sk[_k0 + 96u], _p0); _p1 = mad(qv[6], sk[_k0 + 224u], _p1); _p2 = mad(qv[6], sk[_k0 + 352u], _p2); _p3 = mad(qv[6], sk[_k0 + 480u], _p3); \
            _p0 = mad(qv[7], sk[_k0 + 112u], _p0); _p1 = mad(qv[7], sk[_k0 + 240u], _p1); _p2 = mad(qv[7], sk[_k0 + 368u], _p2); _p3 = mad(qv[7], sk[_k0 + 496u], _p3); \
            const float _s0 = RPK_SG_SUM(_p0) * scale; \
            const float _s1 = RPK_SG_SUM(_p1) * scale; \
            const float _s2 = RPK_SG_SUM(_p2) * scale; \
            const float _s3 = RPK_SG_SUM(_p3) * scale; \
            if (lane == 0u) { \
                ss[sg * 16u + _j0] = _s0; ss[sg * 16u + _j0 + 1u] = _s1; \
                ss[sg * 16u + _j0 + 2u] = _s2; ss[sg * 16u + _j0 + 3u] = _s3; \
            } \
            _mt = fmax(_mt, fmax(fmax(_s0, _s1), fmax(_s2, _s3))); \
        } \
    } else { \
        for (uint _j = 0u; _j < _bc; ++_j) { \
            const uint _ko = (_j << 7) + lane; \
            float _p = qv[0] * sk[_ko]; \
            _p = mad(qv[1], sk[_ko + 16u], _p); _p = mad(qv[2], sk[_ko + 32u], _p); \
            _p = mad(qv[3], sk[_ko + 48u], _p); _p = mad(qv[4], sk[_ko + 64u], _p); \
            _p = mad(qv[5], sk[_ko + 80u], _p); _p = mad(qv[6], sk[_ko + 96u], _p); \
            _p = mad(qv[7], sk[_ko + 112u], _p); \
            const float _s = RPK_SG_SUM(_p) * scale; \
            if (lane == 0u) ss[sg * 16u + _j] = _s; \
            _mt = fmax(_mt, _s); \
        } \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const float _mn = fmax(m, _mt); \
    const float _ow = first ? 0.0f : native_exp2((m - _mn) * 1.4426950408889634f); \
    first = 0; \
    l *= _ow; \
    ov[0] *= _ow; ov[1] *= _ow; ov[2] *= _ow; ov[3] *= _ow; \
    ov[4] *= _ow; ov[5] *= _ow; ov[6] *= _ow; ov[7] *= _ow; \
    m = _mn; \
    for (uint _j = 0u; _j < _bc; ++_j) { \
        const float _w = native_exp2((ss[sg * 16u + _j] - m) * 1.4426950408889634f); \
        l += _w; \
        const uint _vo = (_j << 7) + lane; \
        ov[0] = mad(sv[_vo], _w, ov[0]); ov[1] = mad(sv[_vo + 16u], _w, ov[1]); \
        ov[2] = mad(sv[_vo + 32u], _w, ov[2]); ov[3] = mad(sv[_vo + 48u], _w, ov[3]); \
        ov[4] = mad(sv[_vo + 64u], _w, ov[4]); ov[5] = mad(sv[_vo + 80u], _w, ov[5]); \
        ov[6] = mad(sv[_vo + 96u], _w, ov[6]); ov[7] = mad(sv[_vo + 112u], _w, ov[7]); \
    } \
    barrier(CLK_LOCAL_MEM_FENCE); \
} while (0)

    // 1. Always-dense sink blocks (text + ref + audio + initial video sink).
    for (uint b = 0u; b < sink_blocks; ++b) {
        RPK_ATTEND_BLK128(b);
    }
    // 2. Always-dense local diagonal window [q_grp-1 .. q_grp+1] past sink_blocks.
    const uint loc_lo = max(sink_blocks, (q_grp > 0u) ? (q_grp - 1u) : 0u);
    const uint loc_hi = min(n_blocks, q_grp + 2u);
    for (uint b = loc_lo; b < loc_hi; ++b) {
        RPK_ATTEND_BLK128(b);
    }
    // 3. Super-tiled centroid-pruned scan over remaining blocks (16 blocks = 256 tokens per super-tile).
    const ulong km_head = (ulong)head * n_blocks;
    for (uint b0 = sink_blocks; b0 < n_blocks; b0 += 16u) {
        const uint sb_cnt = min(16u, n_blocks - b0);
        if (lid == 0u) keep_mask = 0u;
        if (lid < sb_cnt) s_rad[lid] = k_radius[km_head + (b0 + lid)];
        const uint total_km = sb_cnt << 7;
        for (uint u = lid; u < total_km; u += 256u) {
            const uint bj = u >> 7;
            const uint kd = u & 127u;
            sk[(bj << 7) | kd] = k_mean[(km_head + (b0 + bj)) * 128ul + kd];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint my_mask = 0u;
        for (uint bj = 0u; bj < sb_cnt; ++bj) {
            const uint b = b0 + bj;
            if (b >= loc_lo && b < loc_hi) continue;
            const uint ko = (bj << 7) + lane;
            float p = qv[0] * sk[ko];
            p = mad(qv[1], sk[ko + 16u], p); p = mad(qv[2], sk[ko + 32u], p);
            p = mad(qv[3], sk[ko + 48u], p); p = mad(qv[4], sk[ko + 64u], p);
            p = mad(qv[5], sk[ko + 80u], p); p = mad(qv[6], sk[ko + 96u], p);
            p = mad(qv[7], sk[ko + 112u], p);
            // Cauchy-Schwarz RMS-radius compensation for intra-block 3D RoPE oscillation.
            const float c_score = (RPK_SG_SUM(p) + 0.35f * q_norm * s_rad[bj]) * scale;
            if (lane == 0u && q_tok < tokens && c_score >= (m - tau)) {
                my_mask |= (1u << bj);
            }
        }
        if (lane == 0u && my_mask != 0u) {
            atomic_or(&keep_mask, my_mask);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        uint mask = keep_mask;
        barrier(CLK_LOCAL_MEM_FENCE);
        while (mask != 0u) {
            const uint bj = (uint)ctz(mask);
            mask &= (mask - 1u);
            RPK_ATTEND_BLK128(b0 + bj);
        }
    }
#undef RPK_ATTEND_BLK128
#undef RPK_SG_SUM

    if (q_tok < tokens) {
        const float inv_l = 1.0f / l;
        const ulong o_base = (ulong)q_tok * inner + h_off;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            out[o_base + lane + c * 16u] = ov[c] * inv_l;
        }
    }
}

// 19. K-split coalesced BF16 GEMM for low-rank projections (lora_A: tile_rows <= 64, cols >= 256):
//     16 K-lanes per output row x 8 rows = 128 threads/WG; 8 tokens per WG.
//     100% coalesced 256-byte ushort8 weight bursts + 4 KB SLM activation tile.
//     Grid(div_ceil(tile_rows, 8)*128, div_ceil(tokens, 8)), Local(128, 1)
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void rupokar_bf16_gemm_lowrank(
    __global const ushort* restrict weight,
    __global const float* restrict src,
    __global float* restrict dst,
    const uint src_off,
    const uint dst_off,
    const uint tile_rows,
    const uint cols,
    const uint tokens,
    const uint total_rows,
    const uint base_row,
    const float scale,
    const uint accumulate)
{
    __local float smem_src[8 * 128];
    __local float sred[8 * 16];
    const uint lid = (uint)get_local_id(0);
    const uint sg = lid >> 4;
    const uint lane = lid & 15u;
    const uint r = (uint)get_group_id(0) * 8u + sg;
    const uint tb = (uint)get_group_id(1) * 8u;
    const uint rem = (tb < tokens) ? (tokens - tb) : 0u;
    const uint count = (rem < 8u) ? rem : 8u;
    const int active = (r < tile_rows && count > 0u);
    const ulong row_w_base = (ulong)r * cols;

    float acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        acc[i] = 0.0f;
    }

    for (uint k = 0u; k < cols; k += 128u) {
        const uint col_load = k + lid;
        const int col_ok = (col_load < cols);
        for (uint i = 0u; i < count; ++i) {
            smem_src[(i << 7) + lid] = col_ok
                ? src[(ulong)src_off + (ulong)(tb + i) * cols + col_load]
                : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        const uint k_lane = k + (lane << 3);
        if (active && k_lane < cols) {
            const uint lim = (cols - k_lane < 8u) ? (cols - k_lane) : 8u;
            if (lim == 8u) {
                const ushort8 wv = vload8(0, weight + row_w_base + k_lane);
                const float w0 = as_float(((uint)wv.s0) << 16);
                const float w1 = as_float(((uint)wv.s1) << 16);
                const float w2 = as_float(((uint)wv.s2) << 16);
                const float w3 = as_float(((uint)wv.s3) << 16);
                const float w4 = as_float(((uint)wv.s4) << 16);
                const float w5 = as_float(((uint)wv.s5) << 16);
                const float w6 = as_float(((uint)wv.s6) << 16);
                const float w7 = as_float(((uint)wv.s7) << 16);
                const uint lane_off = lane << 3;
                for (uint i = 0u; i < count; ++i) {
                    const uint sb = (i << 7) + lane_off;
                    float cur = acc[i];
                    cur = fma(w0, smem_src[sb + 0u], cur);
                    cur = fma(w1, smem_src[sb + 1u], cur);
                    cur = fma(w2, smem_src[sb + 2u], cur);
                    cur = fma(w3, smem_src[sb + 3u], cur);
                    cur = fma(w4, smem_src[sb + 4u], cur);
                    cur = fma(w5, smem_src[sb + 5u], cur);
                    cur = fma(w6, smem_src[sb + 6u], cur);
                    acc[i] = fma(w7, smem_src[sb + 7u], cur);
                }
            } else {
                const uint lane_off = lane << 3;
                for (uint s = 0u; s < lim; ++s) {
                    const float wv = as_float(((uint)weight[row_w_base + k_lane + s]) << 16);
                    for (uint i = 0u; i < count; ++i) {
                        acc[i] = fma(wv, smem_src[(i << 7) + lane_off + s], acc[i]);
                    }
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const uint gr = base_row + r;
    for (uint i = 0u; i < count; ++i) {
        sred[(sg << 4) + lane] = acc[i];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active && lane == 0u) {
            const uint rb = sg << 4;
            float sum = sred[rb] + sred[rb + 1u] + sred[rb + 2u] + sred[rb + 3u]
                + sred[rb + 4u] + sred[rb + 5u] + sred[rb + 6u] + sred[rb + 7u]
                + sred[rb + 8u] + sred[rb + 9u] + sred[rb + 10u] + sred[rb + 11u]
                + sred[rb + 12u] + sred[rb + 13u] + sred[rb + 14u] + sred[rb + 15u];
            const ulong idx = (ulong)dst_off + (ulong)(tb + i) * total_rows + gr;
            if (accumulate != 0u) {
                dst[idx] += sum * scale;
            } else {
                dst[idx] = sum * scale;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 20. Whole-clip GroupNorm (32 groups) partials pass: Grid(32 * 256, n_chunks), Local(256, 1)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_groupnorm32_partials(
    __global const float* restrict src,
    __global float* restrict partials,
    const uint pixels,
    const uint channels,
    const uint chunk_pix)
{
    __local rpk_f64 ssum[256];
    __local rpk_f64 ssq[256];
    const uint g = (uint)get_group_id(0);
    const uint ch = (uint)get_group_id(1);
    const uint lid = (uint)get_local_id(0);
    const uint group_size = channels >> 5;
    const uint c0 = g * group_size;
    const uint p0 = ch * chunk_pix;
    const uint p1 = min(p0 + chunk_pix, pixels);
    const uint n = (p1 > p0) ? ((p1 - p0) * group_size) : 0u;

    rpk_f64 a = (rpk_f64)0.0;
    rpk_f64 b = (rpk_f64)0.0;
    for (uint idx = lid; idx < n; idx += 256u) {
        const uint p = p0 + idx / group_size;
        const uint d = c0 + idx % group_size;
        const rpk_f64 v = (rpk_f64)src[(ulong)p * channels + d];
        a += v;
        b += v * v;
    }
    ssum[lid] = a;
    ssq[lid] = b;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            ssum[lid] += ssum[lid + s];
            ssq[lid] += ssq[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        const ulong base = ((ulong)ch * 32ul + g) * 2ul;
        partials[base] = (float)ssum[0];
        partials[base + 1ul] = (float)ssq[0];
    }
}

// 21. GroupNorm32 stats reduction: Grid(32 * 256), Local(256) -> stats[0..32]=mean, stats[32..64]=inv_std
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_groupnorm32_stats(
    __global const float* restrict partials,
    __global float* restrict stats,
    const uint pixels,
    const uint channels,
    const uint n_chunks,
    const float eps)
{
    __local rpk_f64 ssum[256];
    __local rpk_f64 ssq[256];
    const uint g = (uint)get_group_id(0);
    const uint lid = (uint)get_local_id(0);
    rpk_f64 a = (rpk_f64)0.0;
    rpk_f64 b = (rpk_f64)0.0;
    for (uint ch = lid; ch < n_chunks; ch += 256u) {
        const ulong base = ((ulong)ch * 32ul + g) * 2ul;
        a += (rpk_f64)partials[base];
        b += (rpk_f64)partials[base + 1ul];
    }
    ssum[lid] = a;
    ssq[lid] = b;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lid < s) {
            ssum[lid] += ssum[lid + s];
            ssq[lid] += ssq[lid + s];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0u) {
        const rpk_f64 count = (rpk_f64)pixels * (rpk_f64)(channels >> 5);
        const rpk_f64 mean = ssum[0] / count;
        const rpk_f64 var = fmax((rpk_f64)0.0, ssq[0] / count - mean * mean);
        stats[g] = (float)mean;
        stats[32u + g] = (float)((rpk_f64)1.0 / sqrt(var + (rpk_f64)eps));
    }
}

// 22. GroupNorm32 + affine + SiLU: Grid(div_ceil(pixels * channels, 256)*256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_groupnorm32_silu(
    __global const float* restrict src,
    __global const float* restrict stats,
    __global const float* restrict weight,
    __global const float* restrict bias,
    __global float* restrict dst,
    const uint pixels,
    const uint channels)
{
    const ulong i = (ulong)get_global_id(0);
    const ulong total = (ulong)pixels * channels;
    if (i >= total) {
        return;
    }
    const uint c = (uint)(i % channels);
    const uint g = c / (channels >> 5);
    const float norm = (src[i] - stats[g]) * stats[32u + g] * weight[c] + bias[c];
    dst[i] = norm / (1.0f + exp(-norm));
}

// 23. Zero-padded 3x3x3 Conv3D im2col matching PyTorch [C_out, C_in, 3, 3, 3] memory layout
//     Grid(div_ceil(tile_pix * C_in, 256) * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_im2col_3d(
    __global const float* restrict src,
    __global float* restrict dst,
    const uint T,
    const uint H,
    const uint W,
    const uint C_in,
    const uint pix_start,
    const uint tile_pix)
{
    const ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)tile_pix * C_in) {
        return;
    }
    const uint lp = (uint)(gid / C_in);
    const uint ci = (uint)(gid - (ulong)lp * C_in);
    const uint gp = pix_start + lp;
    const uint hw = H * W;
    const int ot = (int)(gp / hw);
    const uint rem = gp - (uint)ot * hw;
    const int oy = (int)(rem / W);
    const int ox = (int)(rem - (uint)oy * W);
    const ulong out_base = ((ulong)lp * C_in + ci) * 27ul;

    uint tap = 0u;
    for (int kt = 0; kt < 3; ++kt) {
        const int st = ot + kt - 1;
        const int tok = (st >= 0 && st < (int)T);
        for (int ky = 0; ky < 3; ++ky) {
            const int sy = oy + ky - 1;
            const int yok = (tok && sy >= 0 && sy < (int)H);
            for (int kx = 0; kx < 3; ++kx) {
                const int sx = ox + kx - 1;
                float val = 0.0f;
                if (yok && sx >= 0 && sx < (int)W) {
                    const ulong sp = ((ulong)st * H + (ulong)sy) * W + (ulong)sx;
                    val = src[sp * C_in + ci];
                }
                dst[out_base + tap] = val;
                ++tap;
            }
        }
    }
}

// 24. Bias add + optional residual add: Grid(div_ceil(total, 256) * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_bias_add_res(
    __global float* restrict dst,
    __global const float* restrict bias,
    __global const float* restrict residual,
    const uint total,
    const uint cols,
    const uint has_res)
{
    const uint gid = (uint)get_global_id(0);
    if (gid >= total) {
        return;
    }
    const uint c = gid % cols;
    float v = dst[gid] + bias[c];
    if (has_res != 0u) {
        v += residual[gid];
    }
    dst[gid] = v;
}

// 25. Depthwise temporal Conv1D along T (kernel centered, zero-padded):
//     Grid(div_ceil(T * plane * C, 256) * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_temporal_dwconv(
    __global const float* restrict src,
    __global const float* restrict weight,
    __global const float* restrict bias,
    __global float* restrict dst,
    const uint plane,
    const uint channels,
    const uint frames,
    const uint kernel_t)
{
    const ulong gid = (ulong)get_global_id(0);
    const ulong total = (ulong)frames * plane * channels;
    if (gid >= total) {
        return;
    }
    const uint c = (uint)(gid % channels);
    const ulong frame_vals = (ulong)plane * channels;
    const int t = (int)(gid / frame_vals);
    const ulong in_frame = gid - (ulong)t * frame_vals;
    const int half_k = (int)(kernel_t >> 1);
    float sum = bias[c];
    for (uint tap = 0u; tap < kernel_t; ++tap) {
        const int st = t + (int)tap - half_k;
        if (st >= 0 && st < (int)frames) {
            sum = fma(weight[(ulong)c * kernel_t + tap], src[(ulong)st * frame_vals + in_frame], sum);
        }
    }
    dst[gid] = sum;
}

// 26. Spatial bilinear resize (align_corners=False) of [T, H, W, C] -> [T, H_out, W_out, C]
//     Grid(div_ceil(T * H_out * W_out * C, 256) * 256), Local(256)
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void rupokar_bilinear_resize_3d(
    __global const float* restrict src,
    __global float* restrict dst,
    const uint T,
    const uint H,
    const uint W,
    const uint C,
    const uint out_H,
    const uint out_W)
{
    const ulong gid = (ulong)get_global_id(0);
    const ulong total = (ulong)T * out_H * out_W * C;
    if (gid >= total) {
        return;
    }
    const uint c = (uint)(gid % C);
    const ulong pix = gid / C;
    const uint col = (uint)(pix % out_W);
    const ulong tr = pix / out_W;
    const uint row = (uint)(tr % out_H);
    const uint t = (uint)(tr / out_H);

    const float sy = fmax(((float)row + 0.5f) * (float)H / (float)out_H - 0.5f, 0.0f);
    const float sx = fmax(((float)col + 0.5f) * (float)W / (float)out_W - 0.5f, 0.0f);
    const uint top = min((uint)sy, H - 1u);
    const uint bottom = min(top + 1u, H - 1u);
    const uint left = min((uint)sx, W - 1u);
    const uint right = min(left + 1u, W - 1u);
    const float dy = sy - (float)top;
    const float dx = sx - (float)left;

    __global const float* plane = src + (ulong)t * H * W * C + c;
    const float u0 = plane[((ulong)top * W + left) * C];
    const float u1 = plane[((ulong)top * W + right) * C];
    const float l0 = plane[((ulong)bottom * W + left) * C];
    const float l1 = plane[((ulong)bottom * W + right) * C];
    const float upper = u0 + (u1 - u0) * dx;
    const float lower = l0 + (l1 - l0) * dx;
    dst[gid] = upper + (lower - upper) * dy;
}
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn emits_all_eleven_opencl_ops_with_safe_barriers() {
        let code = source();
        for name in [
            "rupokar_rmsnorm_modulate",
            "rupokar_convrot_quant",
            "rupokar_scale_dots",
            "rupokar_qk_norm_rope",
            "rupokar_mh_attention_flash",
            "rupokar_mh_attention_f64",
            "rupokar_swiglu",
            "rupokar_gated_add",
            "rupokar_dense_gemm",
            "rupokar_w8_gemm",
            "rupokar_video_qkv_reorder",
            "rupokar_layernorm",
            "rupokar_mh_attention_indexed_64",
            "rupokar_svdquant_prep",
            "rupokar_svdquant_w4a8_dp4a",
            "rupokar_bf16_gemm_add",
            "rupokar_bf16_gemm_lowrank",
            "rupokar_k_block_mean",
            "rupokar_mh_attention_sparse",
            "rupokar_groupnorm32_partials",
            "rupokar_groupnorm32_stats",
            "rupokar_groupnorm32_silu",
            "rupokar_im2col_3d",
            "rupokar_bias_add_res",
            "rupokar_temporal_dwconv",
            "rupokar_bilinear_resize_3d",
        ] {
            assert!(code.contains(name), "missing OpenCL ops kernel {name}");
        }
        assert!(code.contains("barrier(CLK_LOCAL_MEM_FENCE);"));
        assert!(code.contains("barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);"));
        assert!(code.contains("intel_reqd_sub_group_size(16)"));
        assert!(code.contains("dot_4x8packed_ss_int"));
    }
}
