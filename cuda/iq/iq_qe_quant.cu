#include "common.cuh"
// IQ-QE activation quantizer: xq in the Q4K-QE uint4 layout, one global
// per-token sx[tok], xs8 as short4 per (g, tok, kc).
// xq mirrors warp_quant_store_group_q4kqe (glimmer_common.cuh:358):
// M == 1 -> uint2[g][32]; M >= 2 -> uint4 [g][nt][4 k4][32 mma_lane],
// even kc only, neighbour packed via __shfl_xor_sync(..., 4).
// xs8[((size_t)g * m_pad + tok) * 8 + kc] holds make_short4(sum_c0..
// sum_c3), each a lane's own q0..q7 sum ([-1016, 1016], exact in
// int16_t); 8 kc x 8 B = 64 B = 4 x uint4 per (g, tok). xs8 == nullptr
// skips the sum write. sx is global: inv_s = 127 / row-amax,
// sx[tok] = amax * (1/127), reduced over the whole row before storing.
// Norm weights are f32. The embd residual is the raw RMS-normalised
// embedding (iq_quant.cuh embd kernel); post-norm uses post_eps for the
// post RMS pass and pre_eps for the pre RMS pass, and returns after the
// residual update when next_pre_w_f32 == nullptr. The embd kernel
// reads vis_embds_f16 when tok_id < 0 (see iq_quant.cuh:119-122);
// the post-norm kernel writes the updated residual to tap_dst_f16
// when non-null and t >= tap_t0, at stride 5 * GL_N_EMBD.
static __device__ __forceinline__ float iq_qe_bf16_bits_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}
static __device__ __forceinline__ void warp_quant_store_group_iqqe(
    const float v[8], int g, int tok, int M, int m_pad, float inv_s,
    uint2* __restrict__ xq, short4* __restrict__ xs8
) {
    const int lane = threadIdx.x & 31;
    const int kc   = lane >> 2;
    const int c    = lane & 3;
    const int q0 = (int)clamp_s8(__float2int_rn(v[0] * inv_s));
    const int q1 = (int)clamp_s8(__float2int_rn(v[1] * inv_s));
    const int q2 = (int)clamp_s8(__float2int_rn(v[2] * inv_s));
    const int q3 = (int)clamp_s8(__float2int_rn(v[3] * inv_s));
    const int q4 = (int)clamp_s8(__float2int_rn(v[4] * inv_s));
    const int q5 = (int)clamp_s8(__float2int_rn(v[5] * inv_s));
    const int q6 = (int)clamp_s8(__float2int_rn(v[6] * inv_s));
    const int q7 = (int)clamp_s8(__float2int_rn(v[7] * inv_s));
    const uint32_t b0 = ((uint32_t)(uint8_t)q0)       |
                        ((uint32_t)(uint8_t)q1 << 8)  |
                        ((uint32_t)(uint8_t)q2 << 16) |
                        ((uint32_t)(uint8_t)q3 << 24);
    const uint32_t b1 = ((uint32_t)(uint8_t)q4)       |
                        ((uint32_t)(uint8_t)q5 << 8)  |
                        ((uint32_t)(uint8_t)q6 << 16) |
                        ((uint32_t)(uint8_t)q7 << 24);
    if (M == 1) {
        xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(b0, b1);
    } else {
        // QE uint4 layout (all M >= 2): uint4 [g][nt][4 k4][32 mma_lanes].
        const int total_nt = (m_pad + 7) >> 3;
        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, b0, 4);
        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, b1, 4);
        if ((kc & 1) == 0) {
            const int nt = tok >> 3;
            const int r  = tok & 7;
            const int mma_lane = (r << 2) | c;
            reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + (kc >> 1)) * 32 + mma_lane] =
                make_uint4(b0, b1, o0, o1);
        }
    }
    if (xs8 != nullptr) {
        // Per-lane sum over its own q0..q7; c == 0 gathers the four
        // lanes sharing this kc. All lanes execute the shuffles
        // (uniform xs8 branch), so the full-warp mask is safe.
        const int s8 = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
        const int s0 = __shfl_sync(0xffffffffu, s8, (lane & ~3) + 0);
        const int s1 = __shfl_sync(0xffffffffu, s8, (lane & ~3) + 1);
        const int s2 = __shfl_sync(0xffffffffu, s8, (lane & ~3) + 2);
        const int s3 = __shfl_sync(0xffffffffu, s8, (lane & ~3) + 3);
        if (c == 0) {
            xs8[((size_t)g * m_pad + tok) * 8 + kc] = make_short4(
                static_cast<short>(s0), static_cast<short>(s1),
                static_cast<short>(s2), static_cast<short>(s3));
        }
    }
}
// Zero a padded tail token (blockIdx.x >= M when launched with
// gx = (M == 1) ? 1 : m_pad). The group loop strides by the actual
// number of warps in the CTA (blockDim.x >> 5), so every group is
// covered on 256- and 512-thread CTAs alike; there is no tid cap.
// xs8 is zeroed per kc by the c == 0 lane of each kc (one short4
// per kc, not a uint4 write from lane 0, which would overwrite the
// neighbouring kc entry). M == 1 uses the same xq index as
// warp_quant_store_group_iqqe (xq[g][32]); that branch is unreachable
// from the (M == 1) ? 1 : m_pad launches, but kept consistent.
static __device__ __forceinline__ void zero_tail_token_iqqe(
    int t, int n_groups, int M, int m_pad,
    uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx
) {
    const int tid  = threadIdx.x; const int warp = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3; const int total_nt = (m_pad + 7) >> 3; const int nt = t >> 3; const int r  = t & 7;
    if (tid == 0 && sx != nullptr) sx[t] = 0.0f;
    for (int g = warp; g < n_groups; g += (blockDim.x >> 5)) {
        if (xs8 != nullptr && c == 0) {
            xs8[((size_t)g * m_pad + t) * 8 + kc] = make_short4(0, 0, 0, 0);
        }
        if (M >= 2) {
            if (lane < 16) {
                const int k4 = lane >> 2, c2 = lane & 3;
                reinterpret_cast<uint4*>(xq)[(((size_t)g * total_nt + nt) * 4 + k4) * 32 + ((r << 2) | c2)] =
                    make_uint4(0, 0, 0, 0);
            }
        } else {
            xq[(size_t)g * 32 + c * 8 + kc] = make_uint2(0, 0);
        }
    }
}
// Generic half -> IQ-QE. One 256-thread block per token; streaming
// amax pass, then a reload-and-store pass (mirrors
// quant_half_to_q4kqe_kernel in cuda/kernels/norm_quant.cu).
__global__ void quant_half_iqqe_kernel( const half* __restrict__ X, uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx, int M, int K, int m_pad) {
    const int t = blockIdx.x;
    if (t >= M) {
        zero_tail_token_iqqe(t, K >> 8, M, m_pad, xq, xs8, sx);
        return;
    }
    const int tid  = threadIdx.x; const int warp = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3; const int n_groups = K >> 8; const half* xt = X + (size_t)t * K; __shared__ float s_max[8]; __shared__ float s_inv;
    if (tid < 8) s_max[tid] = 0.0f;
    __syncthreads();
    float am = 0.0f;
    for (int g = warp; g < n_groups; g += 8) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float v[8];
        load_half4(xt + k0, v[0], v[1], v[2], v[3]);
        load_half4(xt + k1, v[4], v[5], v[6], v[7]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();
    if (tid < 32) { float m = (tid < 8) ? s_max[tid] : 0.0f; m = warp_reduce_max(m);
        if (tid == 0) { sx[t] = m * (1.0f / 127.0f); s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f; } }
    __syncthreads();
    const float inv = s_inv;
    for (int g = warp; g < n_groups; g += 8) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float v[8];
        load_half4(xt + k0, v[0], v[1], v[2], v[3]);
        load_half4(xt + k1, v[4], v[5], v[6], v[7]);
        warp_quant_store_group_iqqe(v, g, t, M, m_pad, inv, xq, xs8);
    }
}
// bf16 embedding lookup + RMSNorm -> IQ-QE. 416 threads (13 warps),
// 2 groups per warp, GL_N_EMBD / 256 == 26 groups. The residual is
// the raw RMS-normalised embedding; the quantised values carry the
// f32 norm weight (mirrors embd_lookup_bf16_host_rmsnorm_kernel in
// cuda/iq/iq_quant.cuh). vis_embds_f16 is read only when
// tok_id < 0 (row -1-tok_id, iq_quant.cuh:119-122); otherwise an
// out-of-range text id still reads row 0.
__global__ void embd_rmsnorm_iqqe_kernel( const uint16_t* __restrict__ bf16_embd, const int32_t* __restrict__ tok_ids, const half* __restrict__ vis_embds_f16, const float* __restrict__ norm_w, half* __restrict__ residual_out, uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx, int M, int m_pad, float eps) {
    const int t = blockIdx.x;
    if (t >= M) {
        zero_tail_token_iqqe(t, GL_N_EMBD / 256, M, m_pad, xq, xs8, sx);
        return;
    }
    const int tid  = threadIdx.x; const int wid  = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3;
    constexpr int N_WARPS = 13;
    __shared__ float s_x[GL_N_EMBD]; __shared__ float s_warp[N_WARPS]; __shared__ float s_inv; __shared__ float s_bcast; const int32_t tok_id = tok_ids[t]; const bool use_vis = (tok_id < 0 && vis_embds_f16 != nullptr); const int32_t safe_id = (tok_id >= 0 && tok_id < GL_N_VOCAB) ? tok_id : 0; const size_t row_off = use_vis ? static_cast<size_t>(-1 - tok_id) * GL_N_EMBD : static_cast<size_t>(safe_id) * GL_N_EMBD;
    float ss = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = wid + it * N_WARPS;
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if (use_vis) {
            load_half4(vis_embds_f16 + row_off + col0, v0, v1, v2, v3);
            load_half4(vis_embds_f16 + row_off + col1, v4, v5, v6, v7);
        } else {
            const ushort4 a = *reinterpret_cast<const ushort4*>(bf16_embd + row_off + col0);
            const ushort4 b = *reinterpret_cast<const ushort4*>(bf16_embd + row_off + col1);
            v0 = iq_qe_bf16_bits_to_float(a.x); v1 = iq_qe_bf16_bits_to_float(a.y);
            v2 = iq_qe_bf16_bits_to_float(a.z); v3 = iq_qe_bf16_bits_to_float(a.w);
            v4 = iq_qe_bf16_bits_to_float(b.x); v5 = iq_qe_bf16_bits_to_float(b.y);
            v6 = iq_qe_bf16_bits_to_float(b.z); v7 = iq_qe_bf16_bits_to_float(b.w);
        }
        *reinterpret_cast<float4*>(s_x + col0) = make_float4(v0, v1, v2, v3);
        *reinterpret_cast<float4*>(s_x + col1) = make_float4(v4, v5, v6, v7);
        ss += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3 +
              v4 * v4 + v5 * v5 + v6 * v6 + v7 * v7;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_warp[wid] = ss;
    __syncthreads();
    if (tid == 0) { float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < N_WARPS; ++i) tot += s_warp[i]; s_bcast = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + eps); }
    __syncthreads();
    const float inv_rms = s_bcast; const size_t res_base = static_cast<size_t>(t) * GL_N_EMBD;
    // Residual from the raw normalised values; s_x is then overwritten
    // in place with the weighted values (each thread owns its slots),
    // which the global-amax pass below consumes directly.
    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = wid + it * N_WARPS;
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 x0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 x1 = *reinterpret_cast<const float4*>(s_x + col1);
        store_half4(residual_out + res_base + col0,
                    x0.x * inv_rms, x0.y * inv_rms, x0.z * inv_rms, x0.w * inv_rms);
        store_half4(residual_out + res_base + col1,
                    x1.x * inv_rms, x1.y * inv_rms, x1.z * inv_rms, x1.w * inv_rms);
        const float4 w0 = *reinterpret_cast<const float4*>(norm_w + col0);
        const float4 w1 = *reinterpret_cast<const float4*>(norm_w + col1);
        const float4 y0 = make_float4(x0.x * inv_rms * w0.x, x0.y * inv_rms * w0.y,
                                      x0.z * inv_rms * w0.z, x0.w * inv_rms * w0.w);
        const float4 y1 = make_float4(x1.x * inv_rms * w1.x, x1.y * inv_rms * w1.y,
                                      x1.z * inv_rms * w1.z, x1.w * inv_rms * w1.w);
        *reinterpret_cast<float4*>(s_x + col0) = y0;
        *reinterpret_cast<float4*>(s_x + col1) = y1;
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y0.x), fabsf(y0.y)), fmaxf(fabsf(y0.z), fabsf(y0.w))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y1.x), fabsf(y1.y)), fmaxf(fabsf(y1.z), fabsf(y1.w))));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_warp[wid] = am;
    __syncthreads();
    if (tid < 32) { float m = (tid < N_WARPS) ? s_warp[tid] : 0.0f; m = warp_reduce_max(m);
        if (tid == 0) { sx[t] = m * (1.0f / 127.0f); s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f; } }
    __syncthreads();
    const float inv = s_inv;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = wid + it * N_WARPS;
        const int col0 = g * 256 + kc * 32 + c * 4;
        const int col1 = col0 + 16;
        const float4 y0 = *reinterpret_cast<const float4*>(s_x + col0);
        const float4 y1 = *reinterpret_cast<const float4*>(s_x + col1);
        const float v[8] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
        warp_quant_store_group_iqqe(v, g, t, M, m_pad, inv, xq, xs8);
    }
}
// Post-norm add -> IQ-QE. Residual <- residual + sub_out * inv_post
// * post_w (post RMS over the sub_out row), then the updated residual
// is RMS-normalised with next_pre_w and quantised (mirrors
// post_norm_add_rmsnorm_to_iq8_kernel in cuda/iq/iq_quant.cuh, but
// with post_eps for the post RMS pass and pre_eps for the pre RMS pass,
// and a tap write when tap_dst_f16 != nullptr).
// 256 threads (8 warps), 4 groups per warp: GL_N_EMBD / 256 == 26 groups,
// 4 groups per warp. Delta and updated-residual values stay in
// registers (vd) between the RMS passes and the global-amax pass.
__global__ void post_norm_add_iqqe_kernel( const half* __restrict__ sub_out, const float* __restrict__ post_w, const float* __restrict__ next_pre_w, half* __restrict__ residual, half* __restrict__ tap_dst_f16, uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx, int M, int m_pad, float post_eps, float pre_eps, int tap_t0) {
    const int t = blockIdx.x;
    if (t >= M) {
        if (next_pre_w != nullptr) zero_tail_token_iqqe(t, GL_N_EMBD / 256, M, m_pad, xq, xs8, sx);
        return;
    }
    const int tid  = threadIdx.x; const int warp = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3;
    constexpr int GPS = GL_N_EMBD / 256; // 26
    const size_t base = static_cast<size_t>(t) * GL_N_EMBD; __shared__ float s_warp[8]; __shared__ float s_inv; __shared__ float s_bcast; __shared__ float s_bcast2;
    float4 vd[4][2];
    float ss_d = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            float4 d0, d1;
            load_half4(sub_out + base + k0, d0.x, d0.y, d0.z, d0.w);
            load_half4(sub_out + base + k1, d1.x, d1.y, d1.z, d1.w);
            vd[it][0] = d0;
            vd[it][1] = d1;
            ss_d += d0.x * d0.x + d0.y * d0.y + d0.z * d0.z + d0.w * d0.w +
                    d1.x * d1.x + d1.y * d1.y + d1.z * d1.z + d1.w * d1.w;
        }
    }
    ss_d = warp_reduce_sum(ss_d);
    if (lane == 0) s_warp[warp] = ss_d;
    __syncthreads();
    if (tid == 0) { float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_warp[i]; s_bcast = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + post_eps); }
    __syncthreads();
    const float inv_post = s_bcast;
    float ss_r = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            const float4 pw0 = *reinterpret_cast<const float4*>(post_w + k0);
            const float4 pw1 = *reinterpret_cast<const float4*>(post_w + k1);
            float4 r0, r1;
            load_half4(residual + base + k0, r0.x, r0.y, r0.z, r0.w);
            load_half4(residual + base + k1, r1.x, r1.y, r1.z, r1.w);
            const float4 n0 = make_float4(
                r0.x + vd[it][0].x * inv_post * pw0.x,
                r0.y + vd[it][0].y * inv_post * pw0.y,
                r0.z + vd[it][0].z * inv_post * pw0.z,
                r0.w + vd[it][0].w * inv_post * pw0.w);
            const float4 n1 = make_float4(
                r1.x + vd[it][1].x * inv_post * pw1.x,
                r1.y + vd[it][1].y * inv_post * pw1.y,
                r1.z + vd[it][1].z * inv_post * pw1.z,
                r1.w + vd[it][1].w * inv_post * pw1.w);
            store_half4(residual + base + k0, n0.x, n0.y, n0.z, n0.w);
            store_half4(residual + base + k1, n1.x, n1.y, n1.z, n1.w);
            if (tap_dst_f16 != nullptr && t >= tap_t0) {
                const size_t tap_base = static_cast<size_t>(t - tap_t0) * (5 * GL_N_EMBD);
                store_half4(tap_dst_f16 + tap_base + k0, n0.x, n0.y, n0.z, n0.w);
                store_half4(tap_dst_f16 + tap_base + k1, n1.x, n1.y, n1.z, n1.w);
            }
            vd[it][0] = n0;
            vd[it][1] = n1;
            ss_r += n0.x * n0.x + n0.y * n0.y + n0.z * n0.z + n0.w * n0.w +
                    n1.x * n1.x + n1.y * n1.y + n1.z * n1.z + n1.w * n1.w;
        }
    }
    if (next_pre_w == nullptr) return;
    ss_r = warp_reduce_sum(ss_r);
    if (lane == 0) s_warp[warp] = ss_r;
    __syncthreads();
    if (tid == 0) { float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += s_warp[i]; s_bcast2 = rsqrtf(tot / static_cast<float>(GL_N_EMBD) + pre_eps); }
    __syncthreads();
    const float inv_pre = s_bcast2;
    float v[4][8];
    float am = 0.0f;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            const float4 w0 = *reinterpret_cast<const float4*>(next_pre_w + k0);
            const float4 w1 = *reinterpret_cast<const float4*>(next_pre_w + k1);
            v[it][0] = vd[it][0].x * inv_pre * w0.x;
            v[it][1] = vd[it][0].y * inv_pre * w0.y;
            v[it][2] = vd[it][0].z * inv_pre * w0.z;
            v[it][3] = vd[it][0].w * inv_pre * w0.w;
            v[it][4] = vd[it][1].x * inv_pre * w1.x;
            v[it][5] = vd[it][1].y * inv_pre * w1.y;
            v[it][6] = vd[it][1].z * inv_pre * w1.z;
            v[it][7] = vd[it][1].w * inv_pre * w1.w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[it][i]));
        }
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_warp[warp] = am;
    __syncthreads();
    if (tid < 32) { float m = (tid < 8) ? s_warp[tid] : 0.0f; m = warp_reduce_max(m);
        if (tid == 0) { sx[t] = m * (1.0f / 127.0f); s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f; } }
    __syncthreads();
    const float inv = s_inv;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int g = warp + it * 8;
        if (g < GPS) {
            warp_quant_store_group_iqqe(v[it], g, t, M, m_pad, inv, xq, xs8);
        }
    }
}
// Attn-output gate -> IQ-QE. v = attn_out / (1 + exp(-gate)), where
// gate is the slice of qkvg at offset GL_Q_DIM + 2 * GL_KV_DIM (4608)
// (mirrors attn_gate_to_iq8_kernel in cuda/iq/iq_quant.cuh and
// attn_gate_mul_to_qe_kernel in cuda/kernels/gate_swiglu.cu).
// 256 threads (8 warps), GL_Q_DIM / 256 == 16 groups, 2 per warp.
__global__ void attn_gate_iqqe_kernel( const half* __restrict__ attn_out, const half* __restrict__ qkvg, uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx, int M, int m_pad) {
    const int t = blockIdx.x;
    if (t >= M) {
        zero_tail_token_iqqe(t, GL_Q_DIM / 256, M, m_pad, xq, xs8, sx);
        return;
    }
    const int tid  = threadIdx.x; const int warp = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3;
    constexpr int GPS = GL_Q_DIM / 256; // 16
    __shared__ float s_max[8]; __shared__ float s_inv;
    if (tid < 8) s_max[tid] = 0.0f;
    __syncthreads();
    const half* at = attn_out + (size_t)t * GL_Q_DIM; const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + (GL_Q_DIM + 2 * GL_KV_DIM);
    float v[2][8];
    float am = 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float a0, a1, a2, a3, a4, a5, a6, a7;
        float z0, z1, z2, z3, z4, z5, z6, z7;
        load_half4(at + k0, a0, a1, a2, a3);
        load_half4(at + k1, a4, a5, a6, a7);
        load_half4(gt + k0, z0, z1, z2, z3);
        load_half4(gt + k1, z4, z5, z6, z7);
        v[idx][0] = a0 / (1.0f + __expf(-z0));
        v[idx][1] = a1 / (1.0f + __expf(-z1));
        v[idx][2] = a2 / (1.0f + __expf(-z2));
        v[idx][3] = a3 / (1.0f + __expf(-z3));
        v[idx][4] = a4 / (1.0f + __expf(-z4));
        v[idx][5] = a5 / (1.0f + __expf(-z5));
        v[idx][6] = a6 / (1.0f + __expf(-z6));
        v[idx][7] = a7 / (1.0f + __expf(-z7));
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[idx][i]));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();
    if (tid < 32) { float m = (tid < 8) ? s_max[tid] : 0.0f; m = warp_reduce_max(m);
        if (tid == 0) { sx[t] = m * (1.0f / 127.0f); s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f; } }
    __syncthreads();
    const float inv = s_inv;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        warp_quant_store_group_iqqe(v[idx], g, t, M, m_pad, inv, xq, xs8);
    }
}
// SwiGLU -> IQ-QE. v = (gate / (1 + exp(-gate))) * up, with gate in
// gu[t, GL_GU_DIM) and up at gu[t, GL_GU_DIM) + GL_N_FF (mirrors
// swiglu_to_iq8_kernel in cuda/iq/iq_quant.cuh and
// swiglu_to_q4kqe_kernel in cuda/kernels/gate_swiglu.cu).
// 512 threads (16 warps), GL_N_FF / 256 == 78 groups; the gated row
// is staged in extern shared memory (GL_N_FF halfs)
// between the amax pass and the store pass.
__global__ void swiglu_iqqe_kernel( const half* __restrict__ gu, uint2* __restrict__ xq, short4* __restrict__ xs8, float* __restrict__ sx, int M, int m_pad) {
    const int t = blockIdx.x;
    if (t >= M) {
        zero_tail_token_iqqe(t, GL_N_FF / 256, M, m_pad, xq, xs8, sx);
        return;
    }
    const int tid  = threadIdx.x; const int warp = tid >> 5; const int lane = tid & 31; const int kc   = lane >> 2; const int c    = lane & 3;
    constexpr int GPS = GL_N_FF / 256; // 78
    extern __shared__ half s_swiglu[];
    __shared__ float s_max[16]; __shared__ float s_inv;
    if (tid < 16) s_max[tid] = 0.0f;
    __syncthreads();
    const half* g_ptr = gu + (size_t)t * GL_GU_DIM; const half* u_ptr = g_ptr + GL_N_FF;
    float am = 0.0f;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        load_half4(g_ptr + k0, g0, g1, g2, g3);
        load_half4(g_ptr + k1, g4, g5, g6, g7);
        load_half4(u_ptr + k0, u0, u1, u2, u3);
        load_half4(u_ptr + k1, u4, u5, u6, u7);
        const float y0 = (g0 / (1.0f + __expf(-g0))) * u0;
        const float y1 = (g1 / (1.0f + __expf(-g1))) * u1;
        const float y2 = (g2 / (1.0f + __expf(-g2))) * u2;
        const float y3 = (g3 / (1.0f + __expf(-g3))) * u3;
        const float y4 = (g4 / (1.0f + __expf(-g4))) * u4;
        const float y5 = (g5 / (1.0f + __expf(-g5))) * u5;
        const float y6 = (g6 / (1.0f + __expf(-g6))) * u6;
        const float y7 = (g7 / (1.0f + __expf(-g7))) * u7;
        store_half4(s_swiglu + k0, y0, y1, y2, y3);
        store_half4(s_swiglu + k1, y4, y5, y6, y7);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
        am = fmaxf(am, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();
    if (tid < 32) { float m = (tid < 16) ? s_max[tid] : 0.0f; m = warp_reduce_max(m);
        if (tid == 0) { sx[t] = m * (1.0f / 127.0f); s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f; } }
    __syncthreads();
    const float inv = s_inv;
    for (int g = warp; g < GPS; g += 16) {
        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float v[8];
        load_half4(s_swiglu + k0, v[0], v[1], v[2], v[3]);
        load_half4(s_swiglu + k1, v[4], v[5], v[6], v[7]);
        warp_quant_store_group_iqqe(v, g, t, M, m_pad, inv, xq, xs8);
    }
}
extern "C" {
void glimmer_iq_qe_quant_half(const void* x_f16, void* xq, void* xs8, float* sx, int M, int K, int m_pad, cudaStream_t stream) {
    if (M <= 0) return;
    const int gx = (M == 1) ? 1 : m_pad;
    quant_half_iqqe_kernel<<<gx, 256, 0, stream>>>( reinterpret_cast<const half*>(x_f16), reinterpret_cast<uint2*>(xq), reinterpret_cast<short4*>(xs8), sx, M, K, m_pad);
}
void glimmer_iq_qe_embd_rmsnorm(const void* embd_bf16, const int* tok_ids, const void* vis_embds_f16, const float* norm_w_f32, void* residual_f16, void* xq, void* xs8, float* sx, int M, int m_pad, float eps, cudaStream_t stream) {
    if (M <= 0) return;
    const int gx = (M == 1) ? 1 : m_pad;
    embd_rmsnorm_iqqe_kernel<<<gx, 416, 0, stream>>>( reinterpret_cast<const uint16_t*>(embd_bf16), reinterpret_cast<const int32_t*>(tok_ids), reinterpret_cast<const half*>(vis_embds_f16), norm_w_f32, reinterpret_cast<half*>(residual_f16), reinterpret_cast<uint2*>(xq), reinterpret_cast<short4*>(xs8), sx, M, m_pad, eps);
}
void glimmer_iq_qe_post_norm_add(const void* sub_out_f16, const float* post_w_f32, void* residual_f16, void* tap_dst_f16, const float* next_pre_w_f32, void* xq, void* xs8, float* sx, int M, int m_pad, float post_eps, float pre_eps, int tap_t0, cudaStream_t stream) {
    if (M <= 0) return;
    const int gx = (M == 1) ? 1 : m_pad;
    post_norm_add_iqqe_kernel<<<gx, 256, 0, stream>>>( reinterpret_cast<const half*>(sub_out_f16), post_w_f32, next_pre_w_f32, reinterpret_cast<half*>(residual_f16), reinterpret_cast<half*>(tap_dst_f16), reinterpret_cast<uint2*>(xq), reinterpret_cast<short4*>(xs8), sx, M, m_pad, post_eps, pre_eps, tap_t0);
}
void glimmer_iq_qe_swiglu(const void* gu_f16, void* xq, void* xs8, float* sx, int M, int m_pad, cudaStream_t stream) {
    if (M <= 0) return;
    const int gx = (M == 1) ? 1 : m_pad; const size_t smem = static_cast<size_t>(GL_N_FF) * sizeof(half);
    swiglu_iqqe_kernel<<<gx, 512, smem, stream>>>( reinterpret_cast<const half*>(gu_f16), reinterpret_cast<uint2*>(xq), reinterpret_cast<short4*>(xs8), sx, M, m_pad);
}
void glimmer_iq_qe_attn_gate(const void* attn_out_f16, const void* qkvg_f16, void* xq, void* xs8, float* sx, int M, int m_pad, cudaStream_t stream) {
    if (M <= 0) return;
    const int gx = (M == 1) ? 1 : m_pad;
    attn_gate_iqqe_kernel<<<gx, 256, 0, stream>>>( reinterpret_cast<const half*>(attn_out_f16), reinterpret_cast<const half*>(qkvg_f16), reinterpret_cast<uint2*>(xq), reinterpret_cast<short4*>(xs8), sx, M, m_pad);
}
} // extern "C"
