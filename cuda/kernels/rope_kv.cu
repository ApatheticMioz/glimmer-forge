#include "glimmer_common.cuh"

// QK-norm + RoPE + paged KV store, RoPE precompute, and SWA commit
// stage kernels, with their extern "C" entry points (moved verbatim
// from cuda/glimmer_kernels.cu).

// ============================================================================
// 7. Fused QK-Norm + Interleaved NORM RoPE (SWA only) + Paged KV Store
// ============================================================================
// Fast Q path: one warp per Q head (2 half2 pairs per lane), no shared memory / barriers.
// 8 warps (8 heads) per CTA -> grid (M, 4) instead of 32 separate 64-thread CTAs per token.
__global__ void __launch_bounds__(256)
qk_norm_rope_q_fast_kernel(
    const half* __restrict__ qkvg,
    const float* __restrict__ q_norm_w,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ q_out,
    int M, int is_swa, float rope_base, float rms_eps, const float2* __restrict__ rope_tab
) {
    const int t = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= M) return;
    // Each warp owns 4 consecutive Q heads; norm weights & per-token RoPE are loaded once.
    const float4 w = reinterpret_cast<const float4*>(q_norm_w)[lane];
    float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
    if (is_swa) {
        if (rope_tab) {
            const float4 sc = reinterpret_cast<const float4*>(rope_tab + (size_t)t * 64)[lane];
            s0 = sc.x; c0 = sc.y; s1 = sc.z; c1 = sc.w;
        } else {
            const int pos = meta[t].pos;
            glimmer_rope_sincos(pos, 2 * lane, rope_base, s0, c0);
            glimmer_rope_sincos(pos, 2 * lane + 1, rope_base, s1, c1);
        }
    }
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        const int head = warp * 4 + hh;
        const half* row = qkvg + (size_t)t * GL_QKVG_DIM + (size_t)head * GL_HEAD_DIM;
        const uint2 raw = reinterpret_cast<const uint2*>(row)[lane];
        const float2 a01 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 a23 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        float x0 = a01.x, x1 = a01.y, x2 = a23.x, x3 = a23.y;
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = warp_reduce_sum(ss);
        const float inv = rsqrtf(ss * (1.0f / 128.0f) + rms_eps);
        x0 = x0 * inv * w.x;
        x1 = x1 * inv * w.y;
        x2 = x2 * inv * w.z;
        x3 = x3 * inv * w.w;

        if (is_swa) {
            const float rx0 = x0 * c0 - x1 * s0;
            const float rx1 = x0 * s0 + x1 * c0;
            const float rx2 = x2 * c1 - x3 * s1;
            const float rx3 = x2 * s1 + x3 * c1;
            x0 = rx0; x1 = rx1; x2 = rx2; x3 = rx3;
        }
        const half2 h01 = __floats2half2_rn(x0, x1);
        const half2 h23 = __floats2half2_rn(x2, x3);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&h01);
        out.y = *reinterpret_cast<const uint32_t*>(&h23);
        reinterpret_cast<uint2*>(q_out + ((size_t)t * GL_N_HEAD + head) * GL_HEAD_DIM)[lane] = out;
    }
}

__global__ void qk_norm_rope_kv_store_kernel(
    const half* __restrict__ qkvg,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const TokenMeta* __restrict__ meta,
    const int32_t* __restrict__ page_tbl,
    half* __restrict__ q_out,
    uint8_t* __restrict__ kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, const float2* __restrict__ rope_tab,
    int item_off, int swa_q4
) {
    const int t = blockIdx.x;
    const int item = blockIdx.y + item_off;
    const int tid = threadIdx.x;
    if (t >= M) return;

    const int pos = meta[t].pos;
    const half* row = qkvg + (size_t)t * GL_QKVG_DIM;

    if (item < GL_N_HEAD) {
        const half2 h = reinterpret_cast<const half2*>(row + item * GL_HEAD_DIM)[tid];
        float2 xf = __half22float2(h);
        float x0 = xf.x, x1 = xf.y;
        float ss = x0 * x0 + x1 * x1;
        __shared__ float wsum[2];
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) wsum[tid >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
        float2 qw = reinterpret_cast<const float2*>(q_norm_w)[tid];
        x0 = x0 * inv * qw.x;
        x1 = x1 * inv * qw.y;

        if (is_swa) {
            float s, c;
            if (rope_tab) {
                const float2 sc = rope_tab[(size_t)t * 64 + tid];
                s = sc.x; c = sc.y;
            } else {
                glimmer_rope_sincos(pos, tid, rope_base, s, c);
            }
            float rx0 = x0 * c - x1 * s;
            float rx1 = x0 * s + x1 * c;
            x0 = rx0;
            x1 = rx1;
        }
        reinterpret_cast<half2*>(q_out + ((size_t)t * GL_N_HEAD + item) * GL_HEAD_DIM)[tid] =
            __floats2half2_rn(x0, x1);
    } else {
        const int hkv = item - GL_N_HEAD;
        const half2 kh = reinterpret_cast<const half2*>(row + 4096 + hkv * GL_HEAD_DIM)[tid];
        const half2 vh = reinterpret_cast<const half2*>(row + 4352 + hkv * GL_HEAD_DIM)[tid];
        float2 kf = __half22float2(kh);
        float2 vf = __half22float2(vh);
        float k0 = kf.x, k1 = kf.y;
        float ss = k0 * k0 + k1 * k1;
        __shared__ float wsum[2];
        ss = warp_reduce_sum(ss);
        if ((tid & 31) == 0) wsum[tid >> 5] = ss;
        __syncthreads();
        float inv = rsqrtf((wsum[0] + wsum[1]) * (1.0f / 128.0f) + rms_eps);
        float2 kw = reinterpret_cast<const float2*>(k_norm_w)[tid];
        k0 = k0 * inv * kw.x;
        k1 = k1 * inv * kw.y;

        if (is_swa) {
            float s, c;
            if (rope_tab) {
                const float2 sc = rope_tab[(size_t)t * 64 + tid];
                s = sc.x; c = sc.y;
            } else {
                glimmer_rope_sincos(pos, tid, rope_base, s, c);
            }
            float rk0 = k0 * c - k1 * s;
            float rk1 = k0 * s + k1 * c;
            k0 = rk0;
            k1 = rk1;
        }

        __shared__ float sk[128];
        __shared__ float sv[128];
        sk[2 * tid]     = k0;
        sk[2 * tid + 1] = k1;
        sv[2 * tid]     = vf.x;
        sv[2 * tid + 1] = vf.y;
        __syncthreads();

        const int kv_pos = meta[t].kv_pos;
        if (is_swa == 2) {
            // Exact SWA Prefill Staging Mode: write token `t` to contiguous single-layer staging buffer
            // so persistent 2112-slot SWA ring is NEVER overwritten before attention reads prior context!
            const int page_in_stage = t / KV_SWA_PAGE;
            const int off_in_page   = t % KV_SWA_PAGE;
            if (swa_q4) {
                const size_t head_base = (size_t)page_in_stage * KV_SWA_Q4_1_LAYER_BYTES
                                       + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
                uint8_t* k_qs = kv_pool + head_base;
                uint8_t* v_qs = kv_pool + head_base + KV_SWA_Q4_1_PLANE_BYTES;
                half2*   k_dm = (half2*)(kv_pool + head_base + KV_SWA_Q4_1_QS_BYTES);
                half2*   v_dm = (half2*)(kv_pool + head_base + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES);
                const int w = tid >> 5;
                const int l = tid & 31;
                quant_store_q4_1_token((w == 0) ? sk : sv, (w == 0) ? k_qs : v_qs,
                                       (w == 0) ? k_dm : v_dm, off_in_page, l);
            } else {
            const size_t head_base  = (size_t)page_in_stage * KV_SWA_LAYER_BYTES
                                    + (size_t)hkv * KV_SWA_HEAD_BYTES;
            int8_t* k_qs = (int8_t*)(kv_pool + head_base);
            int8_t* v_qs = (int8_t*)(kv_pool + head_base + 8192);
            half*   k_d  = (half*)(kv_pool + head_base + 16384);
            half*   v_d  = (half*)(kv_pool + head_base + 16384 + 512);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            int8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            half*   dst_d  = (w == 0) ? k_d  : v_d;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float val = src_arr[g * 32 + l];
                float am = warp_reduce_max(fabsf(val));
                float d = am * (1.0f / 127.0f);
                float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                dst_qs[off_in_page * 128 + g * 32 + l] = clamp_s8(__float2int_rn(val * inv_d));
                if (l == 0) dst_d[off_in_page * 4 + g] = __float2half(d);
            }
            }
        } else if (is_swa == 1) {
            const int swa_slot = meta[t].swa_slot;
            if (swa_slot < 0 || meta[t].page_off < 0 || kv_pos < 0 || meta[t].kv_len <= 0) return;
            const int ring_pos = kv_pos % (33 * KV_SWA_PAGE);
            const int page_in_slot = ring_pos / KV_SWA_PAGE;
            const int off_in_page  = ring_pos % KV_SWA_PAGE;
            if (swa_q4) {
                const size_t head_base = ((size_t)(swa_slot * 33 + page_in_slot) * n_layers_in_pool + layer_idx_in_pool) * KV_SWA_Q4_1_LAYER_BYTES
                                       + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
                uint8_t* k_qs = kv_pool + head_base;
                uint8_t* v_qs = kv_pool + head_base + KV_SWA_Q4_1_PLANE_BYTES;
                half2*   k_dm = (half2*)(kv_pool + head_base + KV_SWA_Q4_1_QS_BYTES);
                half2*   v_dm = (half2*)(kv_pool + head_base + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES);
                const int w = tid >> 5;
                const int l = tid & 31;
                quant_store_q4_1_token((w == 0) ? sk : sv, (w == 0) ? k_qs : v_qs,
                                       (w == 0) ? k_dm : v_dm, off_in_page, l);
            } else {
            const size_t head_base = ((size_t)(swa_slot * 33 + page_in_slot) * n_layers_in_pool + layer_idx_in_pool) * KV_SWA_LAYER_BYTES
                                   + (size_t)hkv * KV_SWA_HEAD_BYTES;
            int8_t* k_qs = (int8_t*)(kv_pool + head_base);
            int8_t* v_qs = (int8_t*)(kv_pool + head_base + 8192);
            half*   k_d  = (half*)(kv_pool + head_base + 16384);
            half*   v_d  = (half*)(kv_pool + head_base + 16384 + 512);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            int8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            half*   dst_d  = (w == 0) ? k_d  : v_d;

            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float val = src_arr[g * 32 + l];
                float am = warp_reduce_max(fabsf(val));
                float d = am * (1.0f / 127.0f);
                float inv_d = (am > 0.0f) ? (127.0f / am) : 0.0f;
                dst_qs[off_in_page * 128 + g * 32 + l] = clamp_s8(__float2int_rn(val * inv_d));
                if (l == 0) dst_d[off_in_page * 4 + g] = __float2half(d);
            }
            }
        } else {
            const int page_off = meta[t].page_off;
            if (page_off < 0 || meta[t].swa_slot < 0 || kv_pos < 0 || meta[t].kv_len <= 0) return;
            const int logical_page = kv_pos / KV_GLOBAL_PAGE;
            const int off_in_page  = kv_pos % KV_GLOBAL_PAGE;
            const int phys_page = page_tbl[page_off + logical_page];
            if (phys_page < 0) return;

            const size_t head_base = ((size_t)phys_page * n_layers_in_pool + layer_idx_in_pool) * KV_GLOBAL_LAYER_BYTES
                                   + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                   + global_kv_tile_off(off_in_page);
            const int tk = off_in_page & 63;
            uint8_t* k_qs = kv_pool + head_base + KV_GLOBAL_T_KQS_OFF;
            uint8_t* v_qs = kv_pool + head_base + KV_GLOBAL_T_VQS_OFF;
            uint32_t* k_dm = (uint32_t*)(kv_pool + head_base + KV_GLOBAL_T_KDM_OFF);
            uint32_t* v_dm = (uint32_t*)(kv_pool + head_base + KV_GLOBAL_T_VDM_OFF);

            const int w = tid >> 5;
            const int l = tid & 31;
            const float* src_arr = (w == 0) ? sk : sv;
            uint8_t* dst_qs = (w == 0) ? k_qs : v_qs;
            uint32_t* dst_dm = (w == 0) ? k_dm : v_dm;

            float d_arr[4], vmin_arr[4], big = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float val = src_arr[g * 32 + l];
                float vmax = warp_reduce_max(val);
                float vmin = -warp_reduce_max(-val);
                float span = vmax - vmin;
                float d = fmaxf(span * (1.0f / 15.0f), 0.0f);
                float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int q = __float2int_rn((val - vmin) * inv_d);
                q = q < 0 ? 0 : (q > 15 ? 15 : q);
                int q_hi = __shfl_down_sync(0xffffffffu, q, 16);
                if (l < 16) {
                    dst_qs[tk * 64 + g * 16 + l] = (uint8_t)(q | (q_hi << 4));
                }
                d_arr[g] = d;
                vmin_arr[g] = vmin;
                big = fmaxf(big, fmaxf(fabsf(vmin), fabsf(fmaf(15.0f, d, vmin))));
            }
            if (l == 0) {
                const float S_min = (w == 1) ? 0x1p-14f : 1e-30f;
                const float S = __uint_as_float(
                    (__float_as_uint(fmaxf(big * (1.0f / 127.0f), S_min)) + 0x0007ffffu) & 0xfff80000u
                );
                const float z = 256.0f / S;
                const uint32_t s12 = __float_as_uint(S) >> 19;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t m = (uint32_t)min(8191, max(0, __float2int_rn(d_arr[g] * z)));
                    const uint32_t c_u = (uint32_t)min(65408, max(384, __float2int_rn(vmin_arr[g] * z) + 32896));
                    const uint32_t sb = (s12 >> (3 * g)) & 7u;
                    dst_dm[tk * 4 + g] = m | (sb << 13) | (c_u << 16);
                }
            }
        }
    }
}

extern "C" void glimmer_qk_norm_rope_kv_store(
    const void* qkvg, const float* q_norm_w, const float* k_norm_w,
    const void* meta, const int32_t* page_tbl,
    void* q_out, void* kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, int swa_q4, cudaStream_t stream
) {
    dim3 qgrid(M);
    qk_norm_rope_q_fast_kernel<<<qgrid, 256, 0, stream>>>(
        (const half*)qkvg, q_norm_w, (const TokenMeta*)meta, (half*)q_out,
        M, is_swa, rope_base, rms_eps, nullptr
    );
    dim3 grid(M, GL_N_HEAD_KV);
    qk_norm_rope_kv_store_kernel<<<grid, 64, 0, stream>>>(
        (const half*)qkvg, q_norm_w, k_norm_w, (const TokenMeta*)meta, page_tbl,
        (half*)q_out, (uint8_t*)kv_pool,
        M, is_swa, layer_idx_in_pool, n_layers_in_pool, rope_base, rms_eps, nullptr, GL_N_HEAD, swa_q4
    );
}

extern "C" void glimmer_qk_norm_rope_kv_store_tab(
    const void* qkvg, const float* q_norm_w, const float* k_norm_w,
    const void* meta, const int32_t* page_tbl, void* q_out, void* kv_pool,
    int M, int is_swa, int layer_idx_in_pool, int n_layers_in_pool,
    float rope_base, float rms_eps, const void* rope_tab, int swa_q4, cudaStream_t stream
) {
    dim3 qgrid(M);
    qk_norm_rope_q_fast_kernel<<<qgrid, 256, 0, stream>>>(
        (const half*)qkvg, q_norm_w, (const TokenMeta*)meta, (half*)q_out,
        M, is_swa, rope_base, rms_eps, (const float2*)rope_tab
    );
    dim3 grid(M, GL_N_HEAD_KV);
    qk_norm_rope_kv_store_kernel<<<grid, 64, 0, stream>>>(
        (const half*)qkvg, q_norm_w, k_norm_w, (const TokenMeta*)meta, page_tbl,
        (half*)q_out, (uint8_t*)kv_pool,
        M, is_swa, layer_idx_in_pool, n_layers_in_pool, rope_base, rms_eps, (const float2*)rope_tab, GL_N_HEAD, swa_q4
    );
}

__global__ void precompute_rope_kernel(
    const TokenMeta* __restrict__ meta,
    float2* __restrict__ rope_tab,
    int M, float rope_base
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 64) return;
    const int t = idx >> 6;
    const int pair = idx & 63;
    float s, c;
    glimmer_rope_sincos(meta[t].pos, pair, rope_base, s, c);
    rope_tab[idx] = make_float2(s, c);
}

extern "C" void glimmer_precompute_rope(
    const void* meta, void* rope_tab, int M, float rope_base, cudaStream_t stream
) {
    const int total = M * 64;
    const int grid = (total + 255) / 256;
    precompute_rope_kernel<<<grid, 256, 0, stream>>>(
        (const TokenMeta*)meta, (float2*)rope_tab, M, rope_base
    );
}

// Commit trailing min(M, GL_SWA_WINDOW) tokens from contiguous SWA prefill staging buffer
// into persistent 33-page (2112-slot) SWA ring AFTER SWA prefill attention completes!
__global__ void swa_commit_stage_kernel(
    const uint8_t* __restrict__ swa_stage,
    uint8_t* __restrict__ swa_pool,
    const TokenMeta* __restrict__ meta,
    int M, int t_start, int layer_idx, int n_layers, int swa_q4
) {
    const int t = t_start + blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (t >= M) return;
    const int swa_slot = meta[t].swa_slot;
    if (swa_slot < 0 || meta[t].page_off < 0 || meta[t].kv_pos < 0 || meta[t].kv_len <= 0) return;

    const int sp = t / KV_SWA_PAGE;
    const int soff = t % KV_SWA_PAGE;
    const int kv_pos = meta[t].kv_pos;
    const int ring_pos = kv_pos % (33 * KV_SWA_PAGE);
    const int dp = ring_pos / KV_SWA_PAGE;
    const int doff = ring_pos % KV_SWA_PAGE;
    if (swa_q4) {
        // Q4_1 stage layout: 64-byte qs rows per plane, half2(d, m) dm at
        // +KV_SWA_Q4_1_QS_BYTES within each plane (K: 4096, V: 9216).
        const size_t sbase = (size_t)sp * KV_SWA_Q4_1_LAYER_BYTES + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
        const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_layers + layer_idx) * KV_SWA_Q4_1_LAYER_BYTES
                           + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
        if (tid < 64) {
            swa_pool[dbase + doff * 64 + tid] = swa_stage[sbase + soff * 64 + tid];
            swa_pool[dbase + KV_SWA_Q4_1_PLANE_BYTES + doff * 64 + tid] =
                swa_stage[sbase + KV_SWA_Q4_1_PLANE_BYTES + soff * 64 + tid];
        }
        if (tid < 4) {
            ((half2*)(swa_pool + dbase + KV_SWA_Q4_1_QS_BYTES))[doff * 4 + tid] =
                ((const half2*)(swa_stage + sbase + KV_SWA_Q4_1_QS_BYTES))[soff * 4 + tid];
            ((half2*)(swa_pool + dbase + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES))[doff * 4 + tid] =
                ((const half2*)(swa_stage + sbase + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES))[soff * 4 + tid];
        }
        return;
    }
    const size_t sbase = (size_t)sp * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
    const size_t dbase = ((size_t)(swa_slot * 33 + dp) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                       + (size_t)hkv * KV_SWA_HEAD_BYTES;
    swa_pool[dbase + doff * 128 + tid]        = swa_stage[sbase + soff * 128 + tid];
    swa_pool[dbase + 8192 + doff * 128 + tid] = swa_stage[sbase + 8192 + soff * 128 + tid];
    if (tid < 4) {
        ((half*)(swa_pool + dbase + 16384))[doff * 4 + tid]       = ((const half*)(swa_stage + sbase + 16384))[soff * 4 + tid];
        ((half*)(swa_pool + dbase + 16384 + 512))[doff * 4 + tid] = ((const half*)(swa_stage + sbase + 16384 + 512))[soff * 4 + tid];
    }
}

extern "C" void glimmer_swa_commit_stage(
    const void* swa_stage, void* swa_pool, const void* meta,
    int M, int layer_idx, int n_layers, int swa_q4, cudaStream_t stream
) {
    const int n_copy = (M > GL_SWA_WINDOW) ? GL_SWA_WINDOW : M;
    const int t_start = M - n_copy;
    dim3 grid(n_copy, GL_N_HEAD_KV);
    swa_commit_stage_kernel<<<grid, 128, 0, stream>>>(
        (const uint8_t*)swa_stage, (uint8_t*)swa_pool, (const TokenMeta*)meta,
        M, t_start, layer_idx, n_layers, swa_q4
    );
}
