#include "common.cuh"

// Legacy fa8 INT8 attention chunk kernel (moved verbatim from
// cuda/glimmer_attn.cu).

// 285-TOPS INT8 Tensor-Core Attention Chunk Kernel (8 warps/CTA = 8 queries x 16 Q heads = 128 Q heads/CTA!)
// Cooperatively stages each 64-key tile (K8+V8+SK+SV = 16.5 KB SMEM) ONCE per CTA -> 8x less K8/V8 L2/HBM traffic!
__global__ void __launch_bounds__(256)
fa8_attention_chunk_kernel(
    const half* __restrict__ Q,          // [M, 32, 128]
    const TokenMeta* __restrict__ meta,  // [M]
    const uint2* __restrict__ K8,
    const uint2* __restrict__ V8,
    const float* __restrict__ SK,
    const float* __restrict__ SV,
    float* __restrict__ state_O,         // [M, 32, 128] f32 (unused when single chunk!)
    float* __restrict__ state_ML,        // [M, 32, 2] f32 (m_log2, l)
    half* __restrict__ out,              // [M, 32, 128] half
    int M, int chunk_beg, int chunk_len, int n_tiles,
    int is_first_chunk, int is_last_chunk
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int r    = lane >> 2; // 0..7
    const int c    = lane & 3;  // 0..3
    const int q_beg = blockIdx.x * 8;
    const int q     = q_beg + warp;
    const int hkv   = blockIdx.y;
    const bool q_ok = (q < M);

    // Causal upper bound across all 8 queries in this CTA (prefill queries are monotonically increasing in kv_pos!)
    const int q_last = (q_beg + 7 < M) ? (q_beg + 7) : (M - 1);
    const TokenMeta tm_last = meta[q_last];
    int cta_k_hi = tm_last.kv_pos + 1;
    if (tm_last.kv_len < cta_k_hi) cta_k_hi = tm_last.kv_len;
    const int cta_local_end = (cta_k_hi - chunk_beg < chunk_len) ? (cta_k_hi - chunk_beg) : chunk_len;
    const int cta_tiles = (cta_local_end > 0) ? ((cta_local_end + FA8_TILE - 1) / FA8_TILE) : 0;

    int local_end = 0;
    int q_tiles = 0;
    if (q_ok) {
        const TokenMeta tm = meta[q];
        int q_k_hi = tm.kv_pos + 1;
        if (tm.kv_len < q_k_hi) q_k_hi = tm.kv_len;
        local_end = (q_k_hi - chunk_beg < chunk_len) ? (q_k_hi - chunk_beg) : chunk_len;
        q_tiles = (local_end > 0) ? ((local_end + FA8_TILE - 1) / FA8_TILE) : 0;
    }

    // Load & quantize 16 Q heads of query `q` directly into INT8 MMA A-fragments qw[4][4]!
    uint32_t qw[4][4];
    float sq[2] = { 1.0f, 1.0f };
    if (q_ok) {
        #pragma unroll
        for (int a = 0; a < 2; ++a) {
            const half* q_ptr = Q + ((size_t)q * GL_N_HEAD + hkv * 16 + r + a * 8) * GL_HEAD_DIM;
            float qv[8][4];
            float am = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint2 u = *reinterpret_cast<const uint2*>(q_ptr + i * 16 + c * 4);
                const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&u.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&u.y));
                qv[i][0] = f0.x; qv[i][1] = f0.y; qv[i][2] = f1.x; qv[i][3] = f1.y;
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            sq[a] = (am > 1e-30f) ? (am * (1.0f / 127.0f)) : 1.0f;
            const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int q0 = (int)clamp_s8(__float2int_rn(qv[i][0] * inv));
                int q1 = (int)clamp_s8(__float2int_rn(qv[i][1] * inv));
                int q2 = (int)clamp_s8(__float2int_rn(qv[i][2] * inv));
                int q3 = (int)clamp_s8(__float2int_rn(qv[i][3] * inv));
                uint32_t pk = ((uint32_t)(uint8_t)q0)       | ((uint32_t)(uint8_t)q1 << 8)  |
                              ((uint32_t)(uint8_t)q2 << 16) | ((uint32_t)(uint8_t)q3 << 24);
                qw[i >> 1][a + 2 * (i & 1)] = pk;
            }
        }
    }

    float m_log2[2], l_acc[2];
    float accO[16][4];
    if (is_first_chunk || !q_ok) {
        m_log2[0] = m_log2[1] = -1e30f;
        l_acc[0]  = l_acc[1]  = 0.0f;
        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            accO[gd][0] = accO[gd][1] = accO[gd][2] = accO[gd][3] = 0.0f;
        }
    } else {
        const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
        const size_t h1 = h0 + 8;
        m_log2[0] = state_ML[h0 * 2 + 0];
        l_acc[0]  = (c == 0) ? state_ML[h0 * 2 + 1] : 0.0f;
        m_log2[1] = state_ML[h1 * 2 + 0];
        l_acc[1]  = (c == 0) ? state_ML[h1 * 2 + 1] : 0.0f;
        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            accO[gd][0] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c];
            accO[gd][1] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1];
            accO[gd][2] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c];
            accO[gd][3] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1];
        }
    }

    const float* sk_base = SK + (size_t)hkv * (n_tiles * FA8_TILE);
    const float* sv_base = SV + (size_t)hkv * (n_tiles * FA8_TILE);
    const uint2* k8_base = K8 + (size_t)hkv * n_tiles * 32 * 32;
    const uint2* v8_base = V8 + (size_t)hkv * n_tiles * 16 * 64;

    __shared__ uint2 s_K8[1024]; // 8 KB
    __shared__ uint2 s_V8[1024]; // 8 KB
    __shared__ float s_SK[64];   // 256 B
    __shared__ float s_SV[64];   // 256 B

    for (int t = 0; t < cta_tiles; ++t) {
        const uint2* kt_glob = k8_base + (size_t)t * 1024;
        const uint2* vt_glob = v8_base + (size_t)t * 1024;
        const int tk0 = t * FA8_TILE;

        // 256 threads cooperatively load entire 16.5 KB K8+V8+SK+SV tile ONCE (8x less global/L2 bandwidth!)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = it * 256 + tid;
            s_K8[idx] = kt_glob[idx];
            s_V8[idx] = vt_glob[idx];
        }
        if (tid < 64) {
            s_SK[tid] = sk_base[tk0 + tid];
            s_SV[tid] = sv_base[tk0 + tid];
        }
        __syncthreads();

        if (q_ok && t < q_tiles) {
            const uint2* kt_ptr = s_K8 + lane;
            const uint2* vt_ptr = s_V8 + lane;
            const bool is_tail = (tk0 + FA8_TILE > local_end);

            // 1+2. FUSED QK + float4 scale + row-max per 16-key group h=0..3
            float y[2][4][4];
            float mt[2] = { -1e30f, -1e30f };
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                int32_t x0[4], x1[4];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint2 kb0 = kt_ptr[((2 * h + 0) * 4 + s) * 32];
                    fa8_mma_s8(x0, qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb0.x, kb0.y, s == 0);
                }
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint2 kb1 = kt_ptr[((2 * h + 1) * 4 + s) * 32];
                    fa8_mma_s8(x1, qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb1.x, kb1.y, s == 0);
                }
                const int kl_off = h * 16 + c * 4;
                const int k_base = tk0 + kl_off;
                const float4 sk4 = *reinterpret_cast<const float4*>(s_SK + kl_off);
                const bool v0 = !is_tail || (k_base + 0 < local_end);
                const bool v1 = !is_tail || (k_base + 1 < local_end);
                const bool v2 = !is_tail || (k_base + 2 < local_end);
                const bool v3 = !is_tail || (k_base + 3 < local_end);

                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const float s0 = sq[a] * sk4.x;
                    const float s1 = sq[a] * sk4.y;
                    const float s2 = sq[a] * sk4.z;
                    const float s3 = sq[a] * sk4.w;
                    float f0 = v0 ? fmaf(__int_as_float(x0[2 * a + 0]), s0, -FA8_MAGIC * s0) : -1e30f;
                    float f1 = v1 ? fmaf(__int_as_float(x0[2 * a + 1]), s1, -FA8_MAGIC * s1) : -1e30f;
                    float f2 = v2 ? fmaf(__int_as_float(x1[2 * a + 0]), s2, -FA8_MAGIC * s2) : -1e30f;
                    float f3 = v3 ? fmaf(__int_as_float(x1[2 * a + 1]), s3, -FA8_MAGIC * s3) : -1e30f;
                    y[a][h][0] = f0; y[a][h][1] = f1; y[a][h][2] = f2; y[a][h][3] = f3;
                    mt[a] = fmaxf(mt[a], fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)));
                }
            }
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                mt[a] = fmaxf(mt[a], __shfl_xor_sync(0xffffffffu, mt[a], 2));
                mt[a] = fmaxf(mt[a], __shfl_xor_sync(0xffffffffu, mt[a], 1));
                if (mt[a] > m_log2[a]) {
                    const float f = (m_log2[a] > -1e20f) ? exp2f(m_log2[a] - mt[a]) : 0.0f;
                    m_log2[a] = mt[a];
                    l_acc[a] *= f;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        accO[gd][2 * a + 0] *= f;
                        accO[gd][2 * a + 1] *= f;
                    }
                }
            }

            // 3. Exponentiate, fold float4 SV scale, and golden-ratio dither-pack into u8 P[2][4]!
            float zm[2] = { 0.0f, 0.0f };
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const int kl_off = h * 16 + c * 4;
                const float4 sv4 = *reinterpret_cast<const float4*>(s_SV + kl_off);
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    const float ma = m_log2[a];
                    float e0 = (y[a][h][0] > -1e20f) ? exp2f(y[a][h][0] - ma) : 0.0f;
                    float e1 = (y[a][h][1] > -1e20f) ? exp2f(y[a][h][1] - ma) : 0.0f;
                    float e2 = (y[a][h][2] > -1e20f) ? exp2f(y[a][h][2] - ma) : 0.0f;
                    float e3 = (y[a][h][3] > -1e20f) ? exp2f(y[a][h][3] - ma) : 0.0f;
                    l_acc[a] += (e0 + e1 + e2 + e3);
                    y[a][h][0] = e0 * sv4.x;
                    y[a][h][1] = e1 * sv4.y;
                    y[a][h][2] = e2 * sv4.z;
                    y[a][h][3] = e3 * sv4.w;
                    zm[a] = fmaxf(zm[a], fmaxf(fmaxf(y[a][h][0], y[a][h][1]), fmaxf(y[a][h][2], y[a][h][3])));
                }
            }

            uint32_t P[2][4];
            float sp[2];
            #pragma unroll
            for (int a = 0; a < 2; ++a) {
                zm[a] = fmaxf(zm[a], __shfl_xor_sync(0xffffffffu, zm[a], 2));
                zm[a] = fmaxf(zm[a], __shfl_xor_sync(0xffffffffu, zm[a], 1));
                const bool ok = (zm[a] > 0.0f);
                const float inv = ok ? (255.0f / zm[a]) : 0.0f;
                sp[a] = ok ? (zm[a] * (1.0f / 255.0f)) : 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    uint32_t b0 = __float_as_uint(__fmaf_rz(y[a][h][0], inv, (h == 0 ? Fa8Dither<0>::v : h == 1 ? Fa8Dither<4>::v : h == 2 ? Fa8Dither<8>::v  : Fa8Dither<12>::v)));
                    uint32_t b1 = __float_as_uint(__fmaf_rz(y[a][h][1], inv, (h == 0 ? Fa8Dither<1>::v : h == 1 ? Fa8Dither<5>::v : h == 2 ? Fa8Dither<9>::v  : Fa8Dither<13>::v)));
                    uint32_t b2 = __float_as_uint(__fmaf_rz(y[a][h][2], inv, (h == 0 ? Fa8Dither<2>::v : h == 1 ? Fa8Dither<6>::v : h == 2 ? Fa8Dither<10>::v : Fa8Dither<14>::v)));
                    uint32_t b3 = __float_as_uint(__fmaf_rz(y[a][h][3], inv, (h == 0 ? Fa8Dither<3>::v : h == 1 ? Fa8Dither<7>::v : h == 2 ? Fa8Dither<11>::v : Fa8Dither<15>::v)));
                    P[a][h] = __byte_perm(__byte_perm(b0, b1, 0x0051), __byte_perm(b2, b3, 0x0051), 0x5410);
                }
            }

            // 4. PV: 32 u8*s8 mma.m16n8k32 ops (16 dim groups x 2 key-steps)!
            #pragma unroll
            for (int gd = 0; gd < 16; ++gd) {
                int32_t Y[4];
                uint2 v0 = vt_ptr[gd * 64 + 0];
                uint2 v1 = vt_ptr[gd * 64 + 32];
                fa8_mma_u8(Y, P[0][0], P[1][0], P[0][1], P[1][1], v0.x, v0.y, true);
                fa8_mma_u8(Y, P[0][2], P[1][2], P[0][3], P[1][3], v1.x, v1.y, false);
                accO[gd][0] = fmaf(__int_as_float(Y[0]) - FA8_MAGIC, sp[0], accO[gd][0]);
                accO[gd][1] = fmaf(__int_as_float(Y[1]) - FA8_MAGIC, sp[0], accO[gd][1]);
                accO[gd][2] = fmaf(__int_as_float(Y[2]) - FA8_MAGIC, sp[1], accO[gd][2]);
                accO[gd][3] = fmaf(__int_as_float(Y[3]) - FA8_MAGIC, sp[1], accO[gd][3]);
            }
        }
        __syncthreads();
    }

    if (!q_ok) return;
    const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
    const size_t h1 = h0 + 8;

    if (is_last_chunk) {
        // Reduce l_acc across 4 c-lanes ONLY at finalization!
        l_acc[0] += __shfl_xor_sync(0xffffffffu, l_acc[0], 2);
        l_acc[0] += __shfl_xor_sync(0xffffffffu, l_acc[0], 1);
        l_acc[1] += __shfl_xor_sync(0xffffffffu, l_acc[1], 2);
        l_acc[1] += __shfl_xor_sync(0xffffffffu, l_acc[1], 1);
        const float inv0 = (l_acc[0] > 0.0f) ? (1.0f / l_acc[0]) : 0.0f;
        const float inv1 = (l_acc[1] > 0.0f) ? (1.0f / l_acc[1]) : 0.0f;
        half* dst0 = out + h0 * GL_HEAD_DIM;
        half* dst1 = out + h1 * GL_HEAD_DIM;
        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            reinterpret_cast<half2*>(dst0 + gd * 8)[c] = __floats2half2_rn(accO[gd][0] * inv0, accO[gd][1] * inv0);
            reinterpret_cast<half2*>(dst1 + gd * 8)[c] = __floats2half2_rn(accO[gd][2] * inv1, accO[gd][3] * inv1);
        }
    } else {
        // Save partial state (keep unreduced per-lane l_acc? NO: reduce on first write OR keep per-c-lane?
        // Careful: each lane c accumulates ONLY its own c-lane's keys, so we MUST reduce l_acc across c OR
        // store l_acc per lane? Reducing l_acc BEFORE saving would double-count if all 4 lanes reload it!
        // Solution: store reduced l_acc ONLY on c==0, and on reload set l_acc = (c == 0) ? saved_l : 0.0f!
        //Wait: check rescale! When mt > m_log2, l_acc *= f scales EVERY lane linearly, so SUM_c(l_acc_c) scales identically!
        // Putting saved_l on c==0 and 0 on c=1..3 preserves SUM_c(l_acc_c) EXACTLY with ZERO extra memory!!
        float l0_sum = l_acc[0];
        l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 2);
        l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 1);
        float l1_sum = l_acc[1];
        l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 2);
        l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 1);
        if (c == 0) {
            state_ML[h0 * 2 + 0] = m_log2[0];
            state_ML[h0 * 2 + 1] = l0_sum;
            state_ML[h1 * 2 + 0] = m_log2[1];
            state_ML[h1 * 2 + 1] = l1_sum;
        }
        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][0];
            state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][1];
            state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][2];
            state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][3];
        }
    }
}
