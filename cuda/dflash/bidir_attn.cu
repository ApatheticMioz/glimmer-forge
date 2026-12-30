#include "dflash/common.cuh"

// DFlash noise QK-norm/RoPE, bidirectional attention + combine, and
// selector lattice kernels, with their extern "C" entry points
// (moved verbatim from cuda/glimmer_dflash.cu).

// ----------------------------------------------------------------------------
// 6. DFlash-2 Noise-Block QK-Norm + NeoX RoPE
// ----------------------------------------------------------------------------
__global__ void dflash_noise_qk_norm_rope_kernel(
    half* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const int32_t* __restrict__ pos_a,
    int M, float rope_base, float rms_eps
) {
    const int t = blockIdx.x;
    const int item = blockIdx.y;
    const int tid = threadIdx.x;
    if (t >= M) return;

    const int pos = pos_a[t];
    half* ptr = qkv + (size_t)t * DF_QKV_DIM + item * 128;
    const float* nw = (item < DF_N_HEAD) ? q_norm : k_norm;

    float x0 = __half2float(ptr[tid]);
    float x1 = __half2float(ptr[tid + 64]);
    float ss = x0 * x0 + x1 * x1;
    __shared__ float wsum[2];
    ss = warp_reduce_sum(ss);
    if ((tid & 31) == 0) wsum[tid >> 5] = ss;
    __syncthreads();
    float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
    x0 = x0 * inv * nw[tid];
    x1 = x1 * inv * nw[tid + 64];

    float s, c;
    glimmer_rope_sincos(pos, tid, rope_base, s, c);
    ptr[tid]      = __float2half(x0 * c - x1 * s);
    ptr[tid + 64] = __float2half(x0 * s + x1 * c);
}

// ----------------------------------------------------------------------------
// 7. Tensor-Core Split-K Bidirectional Attention (4 Q heads x 16 tokens share 16-key SMEM tile!)
//    - 64x less K/V ring bandwidth than scalar per-(token,head) kernel!
//    - Q pre-scaled & cached in registers (0 s_Q SMEM -> 8.5 KB SMEM; register-bound at 128 regs/CTA on sm_86, so 1 CTA/SM)
//    - mma.m16n8k16.f32 for QK + FP16-accum mma.m16n8k16.f16 flushed to FP32 accO for PV!
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
dflash_bidir_attn_tc_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ ring_k,
    const half* __restrict__ ring_v,
    const int32_t* __restrict__ slot_a,
    const int32_t* __restrict__ ctx_len_a,
    const int32_t* __restrict__ ctx_beg_a,
    float* __restrict__ part_o,   // [batch_size * n_parts, 32, block_len, 128]
    float* __restrict__ part_l,   // [batch_size * n_parts, 32, block_len] (lse)
    half* __restrict__ out_direct,// [batch_size * block_len, 32, 128] (used when n_parts == 1)
    int batch_size, int block_len, int n_parts, int il, float kq_scale
) {
    const int blk_idx = blockIdx.x / n_parts;
    const int part    = blockIdx.x % n_parts;
    const int hkv     = blockIdx.y; // 0..7
    const int tid     = threadIdx.x; // 0..127
    const int warp    = tid >> 5;    // 0..3 -> 4 Q heads of this KV head!
    const int lane    = tid & 31;
    const int r       = lane >> 2;   // 0..7
    const int c       = lane & 3;    // 0..3
    if (blk_idx >= batch_size) return;

    const int h       = hkv * 4 + warp;
    const int blk_beg = blk_idx * block_len;
    const int slot    = slot_a[blk_idx];
    const int ctx_len = ctx_len_a[blk_idx];
    const int ctx_beg = ctx_beg_a ? ctx_beg_a[blk_idx] : 0;

    int ctx_lo = ctx_len - (GL_SWA_WINDOW - block_len);
    if (ctx_lo < ctx_beg) ctx_lo = ctx_beg;
    if (ctx_lo < 0) ctx_lo = 0;
    const int n_ctx = (ctx_len > ctx_lo) ? (ctx_len - ctx_lo) : 0;
    const int total_k = n_ctx + block_len;
    const int k_per_part = (total_k + n_parts - 1) / n_parts;
    const int s_beg = part * k_per_part;
    const int s_end = (s_beg + k_per_part < total_k) ? (s_beg + k_per_part) : total_k;

    // Cache Q[block_len <= 16, 128] in registers (pre-scaled by kq_scale!)
    const half2 h_scale = __float2half2_rn(kq_scale);
    uint32_t q_reg[8][4];
    const bool r0_ok = (r < block_len);
    const bool r1_ok = (r + 8 < block_len);
    const half* q_row0 = r0_ok ? (qkv + (size_t)(blk_beg + r) * DF_QKV_DIM + h * 128) : nullptr;
    const half* q_row1 = r1_ok ? (qkv + (size_t)(blk_beg + r + 8) * DF_QKV_DIM + h * 128) : nullptr;
    #pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int d0 = kd * 16 + 2 * c;
        if (r0_ok) {
            half2 a = __hmul2(*reinterpret_cast<const half2*>(q_row0 + d0), h_scale);
            half2 b = __hmul2(*reinterpret_cast<const half2*>(q_row0 + d0 + 8), h_scale);
            q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(&a);
            q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(&b);
        } else {
            q_reg[kd][0] = 0u; q_reg[kd][2] = 0u;
        }
        if (r1_ok) {
            half2 a = __hmul2(*reinterpret_cast<const half2*>(q_row1 + d0), h_scale);
            half2 b = __hmul2(*reinterpret_cast<const half2*>(q_row1 + d0 + 8), h_scale);
            q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(&a);
            q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(&b);
        } else {
            q_reg[kd][1] = 0u; q_reg[kd][3] = 0u;
        }
    }

    __shared__ half s_K[16][136];
    __shared__ half s_V[16][136];
    const size_t ring_layer_base = ((size_t)slot * DF_N_LAYER + il) * DF_RING_CAP;

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = s_beg; kb < s_end; kb += 16) {
        // 4 warps x 4 keys = 16 keys cooperatively loaded (32 lanes x 4 halfs = 128 dims!)
        #pragma unroll
        for (int kl = 0; kl < 4; ++kl) {
            const int ki = warp * 4 + kl;
            const int k_idx = kb + ki;
            if (k_idx < s_end) {
                if (k_idx < n_ctx) {
                    const int rpos = (ctx_lo + k_idx) % DF_RING_CAP;
                    const size_t off = (ring_layer_base + rpos) * DF_KV_DIM + hkv * 128 + lane * 4;
                    reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2*>(ring_k + off);
                    reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2*>(ring_v + off);
                } else {
                    const int j = k_idx - n_ctx;
                    const half* row = qkv + (size_t)(blk_beg + j) * DF_QKV_DIM;
                    reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = *reinterpret_cast<const uint2*>(row + DF_Q_DIM + hkv * 128 + lane * 4);
                    reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = *reinterpret_cast<const uint2*>(row + DF_Q_DIM + DF_KV_DIM + hkv * 128 + lane * 4);
                }
            } else {
                reinterpret_cast<uint2*>(&s_K[ki][0])[lane] = make_uint2(0, 0);
                reinterpret_cast<uint2*>(&s_V[ki][0])[lane] = make_uint2(0, 0);
            }
        }
        __syncthreads();

        float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f;
        float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c]);
            uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c + 8]);
            uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c]);
            uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sl0), "+f"(sl1), "+f"(sl2), "+f"(sl3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bl0), "r"(bl1)
            );
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(sh0), "+f"(sh1), "+f"(sh2), "+f"(sh3)
                : "r"(q_reg[kd][0]), "r"(q_reg[kd][1]), "r"(q_reg[kd][2]), "r"(q_reg[kd][3]), "r"(bh0), "r"(bh1)
            );
        }

        const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
        const int kh0 = kl0 + 8,    kh1 = kh0 + 1;
        const bool vl0 = (kl0 < s_end);
        const bool vl1 = (kl1 < s_end);
        const bool vh0 = (kh0 < s_end);
        const bool vh1 = (kh1 < s_end);
        if (!vl0) { sl0 = -1e30f; sl2 = -1e30f; }
        if (!vl1) { sl1 = -1e30f; sl3 = -1e30f; }
        if (!vh0) { sh0 = -1e30f; sh2 = -1e30f; }
        if (!vh1) { sh1 = -1e30f; sh3 = -1e30f; }

        float rm0 = fmaxf(fmaxf(sl0, sl1), fmaxf(sh0, sh1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
        float rm1 = fmaxf(fmaxf(sl2, sl3), fmaxf(sh2, sh3));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));

        float nm0 = fmaxf(m0, rm0);
        float nm1 = fmaxf(m1, rm1);
        float sc0 = (m0 > -1e20f) ? __expf(m0 - nm0) : 0.0f;
        float sc1 = (m1 > -1e20f) ? __expf(m1 - nm1) : 0.0f;

        float pl0 = (vl0 && nm0 > -1e20f) ? __expf(sl0 - nm0) : 0.0f;
        float pl1 = (vl1 && nm0 > -1e20f) ? __expf(sl1 - nm0) : 0.0f;
        float ph0 = (vh0 && nm0 > -1e20f) ? __expf(sh0 - nm0) : 0.0f;
        float ph1 = (vh1 && nm0 > -1e20f) ? __expf(sh1 - nm0) : 0.0f;
        float pl2 = (vl0 && nm1 > -1e20f) ? __expf(sl2 - nm1) : 0.0f;
        float pl3 = (vl1 && nm1 > -1e20f) ? __expf(sl3 - nm1) : 0.0f;
        float ph2 = (vh0 && nm1 > -1e20f) ? __expf(sh2 - nm1) : 0.0f;
        float ph3 = (vh1 && nm1 > -1e20f) ? __expf(sh3 - nm1) : 0.0f;

        float sp0 = pl0 + pl1 + ph0 + ph1;
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 2);
        sp0 += __shfl_xor_sync(0xffffffffu, sp0, 1);
        float sp1 = pl2 + pl3 + ph2 + ph3;
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 2);
        sp1 += __shfl_xor_sync(0xffffffffu, sp1, 1);

        l0 = l0 * sc0 + sp0;
        l1 = l1 * sc1 + sp1;
        m0 = nm0;
        m1 = nm1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            accO[dt][0] *= sc0; accO[dt][1] *= sc0;
            accO[dt][2] *= sc1; accO[dt][3] *= sc1;
        }

        half2 pa0 = __floats2half2_rn(pl0, pl1);
        half2 pa1 = __floats2half2_rn(pl2, pl3);
        half2 pa2 = __floats2half2_rn(ph0, ph1);
        half2 pa3 = __floats2half2_rn(ph2, ph3);
        uint32_t a0 = *reinterpret_cast<uint32_t*>(&pa0);
        uint32_t a1 = *reinterpret_cast<uint32_t*>(&pa1);
        uint32_t a2 = *reinterpret_cast<uint32_t*>(&pa2);
        uint32_t a3 = *reinterpret_cast<uint32_t*>(&pa3);

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + r;
            half2 bv0 = __halves2half2(s_V[2 * c][d],     s_V[2 * c + 1][d]);
            half2 bv1 = __halves2half2(s_V[2 * c + 8][d], s_V[2 * c + 9][d]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&bv0);
            uint32_t b1 = *reinterpret_cast<uint32_t*>(&bv1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accO[dt][0]), "+f"(accO[dt][1]), "+f"(accO[dt][2]), "+f"(accO[dt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (n_parts == 1) {
        if (r0_ok) {
            half* dst0 = out_direct + (size_t)(blk_beg + r) * DF_Q_DIM + h * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2*>(dst0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv0, accO[dt][1] * inv0);
            }
        }
        if (r1_ok) {
            half* dst1 = out_direct + (size_t)(blk_beg + r + 8) * DF_Q_DIM + h * 128;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                reinterpret_cast<half2*>(dst1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv1, accO[dt][3] * inv1);
            }
        }
    } else {
        if (r0_ok) {
            const size_t p0 = (((size_t)(blk_beg + r) * n_parts + part) * DF_N_HEAD + h);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p0 * 128 + dt * 8 + 2 * c]     = accO[dt][0] * inv0;
                part_o[p0 * 128 + dt * 8 + 2 * c + 1] = accO[dt][1] * inv0;
            }
            if (c == 0) part_l[p0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -1e30f;
        }
        if (r1_ok) {
            const size_t p1 = (((size_t)(blk_beg + r + 8) * n_parts + part) * DF_N_HEAD + h);
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                part_o[p1 * 128 + dt * 8 + 2 * c]     = accO[dt][2] * inv1;
                part_o[p1 * 128 + dt * 8 + 2 * c + 1] = accO[dt][3] * inv1;
            }
            if (c == 0) part_l[p1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -1e30f;
        }
    }
}

__global__ void dflash_bidir_attn_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_l,
    half* __restrict__ out,
    int M, int n_parts
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x; // 0..127
    if (t >= M) return;

    float max_lse = -1e30f;
    for (int p = 0; p < n_parts; ++p) {
        float lse = part_l[((size_t)t * n_parts + p) * DF_N_HEAD + h];
        max_lse = fmaxf(max_lse, lse);
    }
    float sum_w = 0.0f, acc = 0.0f;
    for (int p = 0; p < n_parts; ++p) {
        const size_t idx = ((size_t)t * n_parts + p) * DF_N_HEAD + h;
        float lse = part_l[idx];
        if (lse > -1e20f) {
            float w = __expf(lse - max_lse);
            sum_w += w;
            acc = fmaf(w, part_o[idx * 128 + d], acc);
        }
    }
    out[(size_t)t * DF_Q_DIM + h * 128 + d] = __float2half((sum_w > 0.0f) ? (acc / sum_w) : 0.0f);
}

// ----------------------------------------------------------------------------
// 7B. GPU DFlash-2 Bilinear Selector Lattice Kernel (~0.03 ms vs 10-25 ms on CPU!)
//     Grid: (batch_size, block_len - 1), Block: 256 threads (8 warps)
//     Computes scores[b, e, p, c] = vals[row, c] + dot(prev[pid] * gate[row], next[cid])
// ----------------------------------------------------------------------------
__device__ __forceinline__ float df_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

__global__ void __launch_bounds__(256)
dflash_selector_lattice_kernel(
    const int32_t* __restrict__ tokens,     // [batch_size * block_len] (anchors at b * block_len)
    const int32_t* __restrict__ topk_ids,   // [batch_size * (block_len - 1), 16]
    const float* __restrict__ topk_vals,    // [batch_size * (block_len - 1), 16]
    const float* __restrict__ gate,         // [batch_size * (block_len - 1), 256]
    const uint16_t* __restrict__ sel_prev,  // [202048, 256] bf16
    const uint16_t* __restrict__ sel_next,  // [202048, 256] bf16
    float* __restrict__ scores_out,         // [batch_size * (block_len - 1), 16, 16]
    int batch_size, int block_len
) {
    const int b = blockIdx.x;
    const int e = blockIdx.y; // 0 .. block_len - 2
    const int tid = threadIdx.x; // 0..255
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int n_slots = block_len - 1;
    if (b >= batch_size || e >= n_slots) return;

    const int row = b * n_slots + e;
    const int32_t* cur_ids = topk_ids + (size_t)row * 16;
    const float* cur_vals  = topk_vals + (size_t)row * 16;

    __shared__ float s_succ[16][256]; // 16 KB
    __shared__ float s_cond[16][256]; // 16 KB
    __shared__ float s_vals[16];

    const float g_val = gate[(size_t)row * 256 + tid];
    if (tid < 16) s_vals[tid] = cur_vals[tid];

    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        const int cid = cur_ids[c];
        // The screen head returns id -1 for a row without finite logits: never index with it.
        s_succ[c][tid] = (cid >= 0) ? df_bf16_to_f32(sel_next[(size_t)cid * 256 + tid]) : 0.0f;
    }

    const int n_pred = (e == 0) ? 1 : 16;
    for (int p = 0; p < n_pred; ++p) {
        const int pid = (e == 0) ? tokens[b * block_len] : topk_ids[(size_t)(row - 1) * 16 + p];
        s_cond[p][tid] = (pid >= 0) ? df_bf16_to_f32(sel_prev[(size_t)pid * 256 + tid]) * g_val : 0.0f;
    }
    __syncthreads();

    float* out_row = scores_out + (size_t)row * 256;
    const int total_pairs = n_pred * 16;
    for (int idx = warp; idx < total_pairs; idx += 8) {
        const int p = idx >> 4;
        const int c = idx & 15;
        float dot = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int r = k * 32 + lane;
            dot = fmaf(s_cond[p][r], s_succ[c][r], dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            const float sc = s_vals[c] + dot;
            if (e == 0) {
                #pragma unroll
                for (int pp = 0; pp < 16; ++pp) out_row[pp * 16 + c] = sc;
            } else {
                out_row[p * 16 + c] = sc;
            }
        }
    }
}

extern "C" void glimmer_dflash_noise_qk_rope(
    void* qkv, const float* q_norm, const float* k_norm, const int32_t* pos_a,
    int M, float rope_base, float rms_eps, cudaStream_t stream
) {
    dim3 grid(M, DF_N_HEAD + DF_N_HEAD_KV);
    dflash_noise_qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
        (half*)qkv, q_norm, k_norm, pos_a, M, rope_base, rms_eps
    );
}

extern "C" void glimmer_dflash_bidir_attn(
    const void* qkv, const void* ring_k, const void* ring_v,
    const int32_t* slot_a, const int32_t* ctx_len_a, const int32_t* ctx_beg_a,
    float* part_o, float* part_l, void* out,
    int M, int block_len, int il, float kq_scale, cudaStream_t stream
) {
    static int df_sms = 0;
    if (df_sms == 0) {
        int dev = 0, sms = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
            df_sms = sms;
        } else {
            df_sms = 82;
        }
    }
    const int batch_size = M / block_len;
    // 1 CTA/SM (128 regs/CTA on sm_86, see kernel header): fill one wave.
    // On 82 SMs target_pairs = 82 / 8 = 10, so B=1 -> n_parts=10 and
    // B=8 -> n_parts=1 (no combine pass) instead of 4 waves + combine.
    const int target_pairs = df_sms / DF_N_HEAD_KV;
    int n_parts = target_pairs / batch_size;
    if (n_parts < 1) n_parts = 1;
    if (n_parts > 10) n_parts = 10; // attn_part_o / attn_part_l cap: [max_m * 10, ...]
    dim3 grid(batch_size * n_parts, DF_N_HEAD_KV);
    dflash_bidir_attn_tc_kernel<<<grid, 128, 0, stream>>>(
        (const half*)qkv, (const half*)ring_k, (const half*)ring_v,
        slot_a, ctx_len_a, ctx_beg_a, part_o, part_l, (half*)out,
        batch_size, block_len, n_parts, il, kq_scale
    );
    if (n_parts > 1) {
        dim3 cgrid(M, DF_N_HEAD);
        dflash_bidir_attn_combine_kernel<<<cgrid, 128, 0, stream>>>(part_o, part_l, (half*)out, M, n_parts);
    }
}

extern "C" void glimmer_dflash_selector_lattice(
    const int32_t* tokens, const int32_t* topk_ids, const float* topk_vals,
    const float* gate, const void* sel_prev, const void* sel_next,
    float* scores_out, int batch_size, int block_len, cudaStream_t stream
) {
    dim3 grid(batch_size, block_len - 1);
    dflash_selector_lattice_kernel<<<grid, 256, 0, stream>>>(
        tokens, topk_ids, topk_vals, gate, (const uint16_t*)sel_prev, (const uint16_t*)sel_next,
        scores_out, batch_size, block_len
    );
}
