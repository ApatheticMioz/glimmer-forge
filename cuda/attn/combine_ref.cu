#include "common.cuh"

// Split-KV combine, fused combine + attn-gate-to-Q8/QE epilogues, and the
// FP32 reference kernel (moved verbatim from cuda/glimmer_attn.cu).

__global__ void gqa16_splitkv_combine_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int n_splits
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= M) return;

    float max_lse = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        float lse = part_L[((size_t)t * n_splits + s) * GL_N_HEAD + h];
        max_lse = fmaxf(max_lse, lse);
    }

    float sum_w = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = ((size_t)t * n_splits + s) * GL_N_HEAD + h;
        float lse = part_L[idx];
        if (lse > -1e20f) {
            float w = expf(lse - max_lse);
            sum_w += w;
            acc = fmaf(w, part_O[idx * GL_HEAD_DIM + d], acc);
        }
    }
    out[((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM + d] = __float2half((sum_w > 0.0f) ? (acc / sum_w) : 0.0f);
}

// B5: Fused Split-KV Combine + SiLU Attn Gate + Q8G256 Quantize (K = 4096, 16 groups, 1 slab)
// Eliminates attn_out FP16 round-trip & separate attn_gate_mul_to_q8_kernel launch whenever n_splits > 1!
__global__ void __launch_bounds__(256)
gqa16_combine_gate_to_q8_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad, int n_splits
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 16;

    if (t >= M) {
        zero_tail_token(t, 0, 0, GPS, total_nt, m_pad, xq, ratios, scales, sums);
        return;
    }

    const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + 4608;
    __shared__ float gamax[32];
    __shared__ float gsums[32];
    __shared__ float slab_amax;

    float v[2][8];
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g  = warp + idx * 8;
        const int h  = (g << 1) + (kc >> 2);
        const int d0 = ((kc & 3) << 5) + (c << 2);
        const int d1 = d0 + 16;

        float max_lse = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            float lse = part_L[((size_t)t * n_splits + s) * GL_N_HEAD + h];
            max_lse = fmaxf(max_lse, lse);
        }

        float sum_w = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t pidx = ((size_t)t * n_splits + s) * GL_N_HEAD + h;
            float lse = part_L[pidx];
            if (lse > -1e20f) {
                float w = __expf(lse - max_lse);
                sum_w += w;
                const float* po = part_O + pidx * GL_HEAD_DIM;
                float4 p0 = *reinterpret_cast<const float4*>(po + d0);
                float4 p1 = *reinterpret_cast<const float4*>(po + d1);
                acc0 = fmaf(w, p0.x, acc0);
                acc1 = fmaf(w, p0.y, acc1);
                acc2 = fmaf(w, p0.z, acc2);
                acc3 = fmaf(w, p0.w, acc3);
                acc4 = fmaf(w, p1.x, acc4);
                acc5 = fmaf(w, p1.y, acc5);
                acc6 = fmaf(w, p1.z, acc6);
                acc7 = fmaf(w, p1.w, acc7);
            }
        }
        const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        load_half4(gt + k0, g0, g1, g2, g3);
        load_half4(gt + k1, g4, g5, g6, g7);

        v[idx][0] = (acc0 * inv_w) / (1.0f + __expf(-g0));
        v[idx][1] = (acc1 * inv_w) / (1.0f + __expf(-g1));
        v[idx][2] = (acc2 * inv_w) / (1.0f + __expf(-g2));
        v[idx][3] = (acc3 * inv_w) / (1.0f + __expf(-g3));
        v[idx][4] = (acc4 * inv_w) / (1.0f + __expf(-g4));
        v[idx][5] = (acc5 * inv_w) / (1.0f + __expf(-g5));
        v[idx][6] = (acc6 * inv_w) / (1.0f + __expf(-g6));
        v[idx][7] = (acc7 * inv_w) / (1.0f + __expf(-g7));

        float am = fmaxf(
            fmaxf(fmaxf(fabsf(v[idx][0]), fabsf(v[idx][1])), fmaxf(fabsf(v[idx][2]), fabsf(v[idx][3]))),
            fmaxf(fmaxf(fabsf(v[idx][4]), fabsf(v[idx][5])), fmaxf(fabsf(v[idx][6]), fabsf(v[idx][7])))
        );
        am = warp_reduce_max(am);
        if (lane == 0) gamax[g] = am;
    }
    if (tid < 32) gsums[tid] = 0.0f;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < GPS) ? gamax[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            slab_amax = m;
            scales[t] = m * (1.0f / 127.0f);
        }
    }
    __syncthreads();

    const float sam = slab_amax;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        warp_quant_store_group(v[idx], gamax[g], sam, g, g, t, M, total_nt, m_pad, lane, xq, ratios, gsums);
    }
    __syncthreads();
    write_slab_sums(gsums, 0, t, total_nt, sums);
}

// WRITE_LORA_X (Slice 2.2b): when true, also store the gated attention
// output (attn_out * silu(gate)) as F16 to lora_x_out [M, GL_Q_DIM]
// (tight row stride) from registers, right before QE quantization, so
// wo-LoRA A-projections skip the separate attn_gate_f16 pass. When false
// (lora_x_out == nullptr, Profile 1) the `if constexpr` block is compiled
// out entirely: bit-identical kernel.
template <bool WRITE_LORA_X>
__global__ void __launch_bounds__(256)
gqa16_combine_gate_to_qe_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, int n_splits,
    half* __restrict__ lora_x_out, int prefill
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kc = lane >> 2;
    const int c  = lane & 3;
    const int total_nt = m_pad >> 3;
    constexpr int GPS = 16;

    if (t >= M) {
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx, prefill);
        return;
    }

    const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + 4608;
    __shared__ float s_max[8];
    __shared__ float s_inv;

    // Hoisted once: the gated store below reuses this base for both
    // unrolled iterations instead of recomputing it per iteration.
    half* xo = nullptr;
    if constexpr (WRITE_LORA_X) {
        xo = lora_x_out + (size_t)t * GL_Q_DIM;
    }
    float v[2][8];
    float am = 0.0f;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g  = warp + idx * 8;
        const int h  = (g << 1) + (kc >> 2);
        const int d0 = ((kc & 3) << 5) + (c << 2);
        const int d1 = d0 + 16;

        float max_lse = -1e30f;
        for (int s = 0; s < n_splits; ++s) {
            float lse = part_L[((size_t)t * n_splits + s) * GL_N_HEAD + h];
            max_lse = fmaxf(max_lse, lse);
        }

        float sum_w = 0.0f;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t pidx = ((size_t)t * n_splits + s) * GL_N_HEAD + h;
            float lse = part_L[pidx];
            if (lse > -1e20f) {
                float w = __expf(lse - max_lse);
                sum_w += w;
                const float* po = part_O + pidx * GL_HEAD_DIM;
                float4 p0 = *reinterpret_cast<const float4*>(po + d0);
                float4 p1 = *reinterpret_cast<const float4*>(po + d1);
                acc0 = fmaf(w, p0.x, acc0);
                acc1 = fmaf(w, p0.y, acc1);
                acc2 = fmaf(w, p0.z, acc2);
                acc3 = fmaf(w, p0.w, acc3);
                acc4 = fmaf(w, p1.x, acc4);
                acc5 = fmaf(w, p1.y, acc5);
                acc6 = fmaf(w, p1.z, acc6);
                acc7 = fmaf(w, p1.w, acc7);
            }
        }
        const float inv_w = (sum_w > 0.0f) ? (1.0f / sum_w) : 0.0f;

        const int k0 = g * 256 + kc * 32 + c * 4;
        const int k1 = k0 + 16;
        float g0, g1, g2, g3, g4, g5, g6, g7;
        load_half4(gt + k0, g0, g1, g2, g3);
        load_half4(gt + k1, g4, g5, g6, g7);

        v[idx][0] = (acc0 * inv_w) / (1.0f + __expf(-g0));
        v[idx][1] = (acc1 * inv_w) / (1.0f + __expf(-g1));
        v[idx][2] = (acc2 * inv_w) / (1.0f + __expf(-g2));
        v[idx][3] = (acc3 * inv_w) / (1.0f + __expf(-g3));
        v[idx][4] = (acc4 * inv_w) / (1.0f + __expf(-g4));
        v[idx][5] = (acc5 * inv_w) / (1.0f + __expf(-g5));
        v[idx][6] = (acc6 * inv_w) / (1.0f + __expf(-g6));
        v[idx][7] = (acc7 * inv_w) / (1.0f + __expf(-g7));

        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[idx][i]));
    }
    am = warp_reduce_max(am);
    if (lane == 0) s_max[warp] = am;
    __syncthreads();

    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
        m = warp_reduce_max(m);
        if (tid == 0) {
            sx[t] = m * (1.0f / 127.0f);
            s_inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        }
    }
    __syncthreads();

    const float inv = s_inv;
    #pragma unroll
    for (int idx = 0; idx < 2; ++idx) {
        const int g = warp + idx * 8;
        // Store after the am reduction, where gate/accumulator registers
        // are dead, reusing the v[] values the quant store below reads.
        if constexpr (WRITE_LORA_X) {
            const int k0 = g * 256 + kc * 32 + c * 4;
            const int k1 = k0 + 16;
            store_half4(xo + k0, v[idx][0], v[idx][1], v[idx][2], v[idx][3]);
            store_half4(xo + k1, v[idx][4], v[idx][5], v[idx][6], v[idx][7]);
        }
        warp_quant_store_group_qe(v[idx], inv, g, t, M, total_nt, m_pad, lane, xq, xs, prefill);
    }
}

// Reference FP32 scalar paged attention kernel (for exact parity testing)
template <int IS_SWA>
__global__ void gqa16_ref_fp32_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float kq_scale, int swa_q4
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= M) return;
    const int hkv = h >> 4;
    const TokenMeta tm = meta[t];
    const float qv = __half2float(Q[((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM + d]);

    int k_lo = 0, k_hi = tm.kv_len;
    if (IS_SWA) {
        int ref_pos = (tm.tree_base_kv >= 0) ? tm.pos : tm.kv_pos;
        int swa_lo = ref_pos - GL_SWA_WINDOW + 1;
        if (swa_lo > k_lo) k_lo = swa_lo;
    } else if (tm.tree_base_kv < 0 && tm.kv_pos + 1 < k_hi) {
        k_hi = tm.kv_pos + 1;
    }

    __shared__ float wsum[4];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int k = k_lo; k < k_hi; ++k) {
        if (!key_visible(tm, k, IS_SWA)) continue;
        float kv = IS_SWA
            ? load_kv_elem_swa(kv_pool, tm.swa_slot, layer_idx, n_layers, hkv, k, d, false, swa_q4)
            : load_kv_elem_global(kv_pool, page_tbl, tm.page_off, layer_idx, n_layers, hkv, k, d, false);
        float prod = warp_reduce_sum(qv * kv);
        if ((d & 31) == 0) wsum[d >> 5] = prod;
        __syncthreads();
        float sc = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * kq_scale;
        float vv = IS_SWA
            ? load_kv_elem_swa(kv_pool, tm.swa_slot, layer_idx, n_layers, hkv, k, d, true, swa_q4)
            : load_kv_elem_global(kv_pool, page_tbl, tm.page_off, layer_idx, n_layers, hkv, k, d, true);
        float nm = fmaxf(m, sc);
        float a = (m > -1e20f) ? expf(m - nm) : 0.0f;
        float b = expf(sc - nm);
        acc = acc * a + b * vv;
        l = l * a + b;
        m = nm;
        __syncthreads();
    }
    out[((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM + d] = __float2half(l > 0.0f ? acc / l : 0.0f);
}

// Explicit instantiations of the template specializations launched from
// dispatch.cu (which sees only the declarations in common.cuh).
template __global__ void gqa16_ref_fp32_kernel<0>(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float kq_scale, int swa_q4
);

// Explicit instantiations for both WRITE_LORA_X specializations: dispatch.cu
// launches from the declaration in common.cuh only, so the defining TU must
// instantiate <false> (Profile 1) and <true> (wo-LoRA QE path) here.
template __global__ void gqa16_combine_gate_to_qe_kernel<false>(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, int n_splits,
    half* __restrict__ lora_x_out, int prefill
);

template __global__ void gqa16_combine_gate_to_qe_kernel<true>(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, int n_splits,
    half* __restrict__ lora_x_out, int prefill
);

template __global__ void gqa16_ref_fp32_kernel<1>(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float kq_scale, int swa_q4
);
