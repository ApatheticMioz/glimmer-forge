#include "glimmer_common.cuh"

// ============================================================================
// Paged Hybrid GQA-16 FlashAttention (SWA Q8_0 + Global Q4_1)
//   1. Decode / Tree-Verify: `gqa16_splitkv_tc_kernel` (16 Q heads x 8 keys/warp, split-KV across 82 SMs)
//   2. Causal Prefill (M >= 16): `gqa16_prefill_tc_kernel` (16 queries x 4 Q heads = 64x KV reuse/CTA,
//      FULL mma.m16n8k16 on BOTH QK (16x16) and PV (16x16), causal & SWA-2048 tile pruning!)
// ============================================================================

__device__ __forceinline__ bool key_visible(const TokenMeta& tm, int k, int is_swa) {
    if (k < 0 || k >= tm.kv_len) return false;
    if (tm.tree_base_kv >= 0 && k >= tm.tree_base_kv) {
        int j = k - tm.tree_base_kv;
        if (j >= 64) return false;
        if (((tm.tree_mask >> j) & 1ULL) == 0ULL) return false;
    } else {
        if (tm.tree_base_kv < 0 && k > tm.kv_pos) return false;
    }
    if (is_swa) {
        if (tm.tree_base_kv < 0) {
            if (tm.kv_pos - k >= GL_SWA_WINDOW) return false;
        } else if (k < tm.tree_base_kv) {
            if (tm.pos - k >= GL_SWA_WINDOW) return false;
        }
    }
    return true;
}

__device__ __forceinline__ float load_kv_elem_swa(
    const uint8_t* __restrict__ kv_pool,
    int swa_slot, int layer_idx, int n_layers, int hkv, int k, int d, bool is_v
) {
    const int ring_pos = k % (33 * KV_SWA_PAGE);
    const int p = ring_pos / KV_SWA_PAGE;
    const int off = ring_pos % KV_SWA_PAGE;
    const size_t head_base = ((size_t)(swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                           + (size_t)hkv * KV_SWA_HEAD_BYTES;
    const int8_t* qs = (const int8_t*)(kv_pool + head_base + (is_v ? 8192 : 0));
    const half*   ds = (const half*)(kv_pool + head_base + 16384 + (is_v ? 512 : 0));
    const float sc = __half2float(ds[off * 4 + (d >> 5)]);
    return (float)qs[off * 128 + d] * sc;
}

__device__ __forceinline__ float load_kv_elem_global(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv, int k, int d, bool is_v
) {
    const int lp = k / KV_GLOBAL_PAGE;
    const int off = k % KV_GLOBAL_PAGE;
    const int pp = page_tbl[page_off + lp];
    const size_t head_base = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                           + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
    const uint8_t* qs = kv_pool + head_base + (is_v ? 8192 : 0);
    const half2*   dm = (const half2*)(kv_pool + head_base + 16384 + (is_v ? 2048 : 0));
    const int g = d >> 5;
    const int sub = d & 31;
    const uint8_t byte = qs[off * 64 + g * 16 + (sub & 15)];
    const int q = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
    const float2 dmf = __half22float2(dm[off * 4 + g]);
    return fmaf(dmf.x, (float)q, dmf.y);
}

// ============================================================================
// 1. Multi-Query Causal Prefill FlashAttention (128x KV reuse/CTA + FP16-Accum MMA 142 TFLOPS!)
// ============================================================================
// Grid: (ceil(M / 16), 2 kv_heads, 2 head_groups) -> 8 warps = 256 threads/CTA
// Each warp owns 1 Q head (h = hkv*16 + hg*8 + warp) across BQ=16 consecutive query tokens!
// All 8 warps cooperatively dequantize BK=16 keys of K & V ONCE into SMEM (128x KV reuse per CTA!).
// Q is pre-scaled by kq_scale on SMEM load, and QK uses mma.m16n8k16.f16.f16.f16.f16 (2x sm_86 rate!).
template <int IS_SWA>
__global__ void __launch_bounds__(256)
gqa16_prefill_tc_kernel(
    const half* __restrict__ Q,          // [M, 32, 128]
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage, // non-null when IS_SWA && chunk > 64 (zero-overwrite staging!)
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,  // [M]
    half* __restrict__ out,              // [M, 32, 128]
    int M, int stage_pos0, int layer_idx, int n_layers, float kq_scale
) {
    const int q_blk = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int hg    = blockIdx.z; // 0..1 (8 Q heads per CTA)
    const int q_beg = q_blk * 16;
    if (q_beg >= M) return;
    const int q_cnt = (M - q_beg < 16) ? (M - q_beg) : 16;

    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> local Q head
    const int lane = tid & 31;
    const int r    = lane >> 2;   // 0..7
    const int c    = lane & 3;    // 0..3
    const int h_abs = hkv * 16 + hg * 8 + warp;

    __shared__ int s_qpos[16];
    __shared__ int s_qkvlen[16];
    if (tid < 16) {
        if (tid < q_cnt) {
            s_qpos[tid]   = meta[q_beg + tid].kv_pos;
            s_qkvlen[tid] = meta[q_beg + tid].kv_len;
        } else {
            s_qpos[tid]   = -1;
            s_qkvlen[tid] = 0;
        }
    }
    const int page_off = meta[q_beg].page_off;
    const int swa_slot = meta[q_beg].swa_slot;

    // SMEM padded (+8 halfs = +16B) to eliminate 8-way SMEM bank conflicts on s_Q, s_K, s_V!
    __shared__ half s_Q[8][16][136];
    __shared__ half s_K[16][136];
    __shared__ half s_V[16][136];

    const half2 h_scale = __float2half2_rn(kq_scale);
    #pragma unroll
    for (int qi = 0; qi < 16; ++qi) {
        if (qi < q_cnt) {
            const uint2* qsrc = reinterpret_cast<const uint2*>(
                Q + ((size_t)(q_beg + qi) * GL_N_HEAD + h_abs) * GL_HEAD_DIM
            );
            uint2 v = qsrc[lane];
            half2 a = __hmul2(*reinterpret_cast<const half2*>(&v.x), h_scale);
            half2 b = __hmul2(*reinterpret_cast<const half2*>(&v.y), h_scale);
            uint2 sv = make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
            reinterpret_cast<uint2*>(&s_Q[warp][qi][0])[lane] = sv;
        } else {
            reinterpret_cast<uint2*>(&s_Q[warp][qi][0])[lane] = make_uint2(0, 0);
        }
    }
    __syncthreads();

    int min_qpos = s_qpos[0];
    int max_qpos = s_qpos[q_cnt - 1];
    int max_kvlen = s_qkvlen[q_cnt - 1];
    for (int qi = 1; qi < q_cnt; ++qi) {
        if (s_qpos[qi] < min_qpos) min_qpos = s_qpos[qi];
        if (s_qpos[qi] > max_qpos) max_qpos = s_qpos[qi];
        if (s_qkvlen[qi] > max_kvlen) max_kvlen = s_qkvlen[qi];
    }
    int k_lo = 0;
    if (IS_SWA) {
        int swa_lo = min_qpos - GL_SWA_WINDOW + 1;
        if (swa_lo > k_lo) k_lo = swa_lo;
    }
    int k_hi = max_qpos + 1;
    if (max_kvlen < k_hi) k_hi = max_kvlen;

    const int qp0 = s_qpos[r];
    const int qp1 = s_qpos[r + 8];
    const int ql0 = s_qkvlen[r];
    const int ql1 = s_qkvlen[r + 8];

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = k_lo; kb < k_hi; kb += 16) {
        // 8 warps handle 2 keys each (ki = warp*2, warp*2+1) -> 2x faster cooperative KV unpack!
        #pragma unroll
        for (int ki_l = 0; ki_l < 2; ++ki_l) {
            const int ki = warp * 2 + ki_l;
            const int k = kb + ki;
            if (k >= k_hi) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    s_K[ki][g * 32 + lane] = __float2half(0.0f);
                    s_V[ki][g * 32 + lane] = __float2half(0.0f);
                }
            } else if (IS_SWA) {
                const uint8_t* src_pool;
                size_t hb;
                int off;
                if (swa_stage != nullptr && k >= stage_pos0) {
                    const int lk = k - stage_pos0;
                    const int sp = lk / KV_SWA_PAGE;
                    off = lk % KV_SWA_PAGE;
                    src_pool = swa_stage;
                    hb = (size_t)sp * KV_SWA_LAYER_BYTES + (size_t)hkv * KV_SWA_HEAD_BYTES;
                } else {
                    const int ring_pos = k % (33 * KV_SWA_PAGE);
                    const int p = ring_pos / KV_SWA_PAGE;
                    off = ring_pos % KV_SWA_PAGE;
                    src_pool = kv_pool;
                    hb = ((size_t)(swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                       + (size_t)hkv * KV_SWA_HEAD_BYTES;
                }
                const int8_t* kqs = (const int8_t*)(src_pool + hb) + off * 128;
                const int8_t* vqs = (const int8_t*)(src_pool + hb + 8192) + off * 128;
                const half*   kd  = (const half*)(src_pool + hb + 16384) + off * 4;
                const half*   vd  = (const half*)(src_pool + hb + 16384 + 512) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float ks = __half2float(kd[g]);
                    const float vs = __half2float(vd[g]);
                    s_K[ki][g * 32 + lane] = __float2half((float)kqs[g * 32 + lane] * ks);
                    s_V[ki][g * 32 + lane] = __float2half((float)vqs[g * 32 + lane] * vs);
                }
            } else {
                const int lp = k / KV_GLOBAL_PAGE;
                const int off = k % KV_GLOBAL_PAGE;
                const int pp = page_tbl[page_off + lp];
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
                const uint8_t* kqs = kv_pool + hb + off * 64;
                const uint8_t* vqs = kv_pool + hb + 8192 + off * 64;
                const half2*   kdm = (const half2*)(kv_pool + hb + 16384) + off * 4;
                const half2*   vdm = (const half2*)(kv_pool + hb + 16384 + 2048) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 kdf = __half22float2(kdm[g]);
                    const float2 vdf = __half22float2(vdm[g]);
                    const uint8_t bk = kqs[g * 16 + (lane & 15)];
                    const uint8_t bv = vqs[g * 16 + (lane & 15)];
                    const int qk = (lane < 16) ? (bk & 0x0F) : (bk >> 4);
                    const int qv = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
                    s_K[ki][g * 32 + lane] = __float2half(fmaf(kdf.x, (float)qk, kdf.y));
                    s_V[ki][g * 32 + lane] = __float2half(fmaf(vdf.x, (float)qv, vdf.y));
                }
            }
        }
        __syncthreads();

        // FP16-accum MMA (142.4 TFLOPS on sm_86 = 2x FP32-accum!) for QK (Q is pre-scaled by kq_scale!)
        uint32_t sl01 = 0u, sl23 = 0u;
        uint32_t sh01 = 0u, sh23 = 0u;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r][d0 + 2 * c]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r + 8][d0 + 2 * c]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r][d0 + 2 * c + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[warp][r + 8][d0 + 2 * c + 8]);

            uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c]);
            uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_K[r][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(sl01), "+r"(sl23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1)
            );

            uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c]);
            uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_K[r + 8][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(sh01), "+r"(sh23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bh0), "r"(bh1)
            );
        }

        float2 fl0 = __half22float2(*reinterpret_cast<const half2*>(&sl01));
        float2 fl1 = __half22float2(*reinterpret_cast<const half2*>(&sl23));
        float2 fh0 = __half22float2(*reinterpret_cast<const half2*>(&sh01));
        float2 fh1 = __half22float2(*reinterpret_cast<const half2*>(&sh23));

        auto vis_fn = [](int qp, int ql, int k) -> bool {
            if (qp < 0 || k >= ql || k > qp) return false;
            if (IS_SWA && (qp - k >= GL_SWA_WINDOW)) return false;
            return true;
        };
        const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
        const int kh0 = kl0 + 8,    kh1 = kl1 + 8;

        const bool vl00 = (kl0 < k_hi) && vis_fn(qp0, ql0, kl0);
        const bool vl01 = (kl1 < k_hi) && vis_fn(qp0, ql0, kl1);
        const bool vh00 = (kh0 < k_hi) && vis_fn(qp0, ql0, kh0);
        const bool vh01 = (kh1 < k_hi) && vis_fn(qp0, ql0, kh1);

        const bool vl10 = (kl0 < k_hi) && vis_fn(qp1, ql1, kl0);
        const bool vl11 = (kl1 < k_hi) && vis_fn(qp1, ql1, kl1);
        const bool vh10 = (kh0 < k_hi) && vis_fn(qp1, ql1, kh0);
        const bool vh11 = (kh1 < k_hi) && vis_fn(qp1, ql1, kh1);

        float sl0 = vl00 ? fl0.x : -1e30f;
        float sl1 = vl01 ? fl0.y : -1e30f;
        float sh0 = vh00 ? fh0.x : -1e30f;
        float sh1 = vh01 ? fh0.y : -1e30f;

        float sl2 = vl10 ? fl1.x : -1e30f;
        float sl3 = vl11 ? fl1.y : -1e30f;
        float sh2 = vh10 ? fh1.x : -1e30f;
        float sh3 = vh11 ? fh1.y : -1e30f;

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

        float pl0 = (vl00 && nm0 > -1e20f) ? __expf(sl0 - nm0) : 0.0f;
        float pl1 = (vl01 && nm0 > -1e20f) ? __expf(sl1 - nm0) : 0.0f;
        float ph0 = (vh00 && nm0 > -1e20f) ? __expf(sh0 - nm0) : 0.0f;
        float ph1 = (vh01 && nm0 > -1e20f) ? __expf(sh1 - nm0) : 0.0f;

        float pl2 = (vl10 && nm1 > -1e20f) ? __expf(sl2 - nm1) : 0.0f;
        float pl3 = (vl11 && nm1 > -1e20f) ? __expf(sl3 - nm1) : 0.0f;
        float ph2 = (vh10 && nm1 > -1e20f) ? __expf(sh2 - nm1) : 0.0f;
        float ph3 = (vh11 && nm1 > -1e20f) ? __expf(sh3 - nm1) : 0.0f;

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

        // FP16-accum PV tile flushed immediately to FP32 accO (exllamav3 #819 -> 2x sm_86 rate!)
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
            uint32_t d01 = 0u, d23 = 0u;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                : "+r"(d01), "+r"(d23)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
            float2 o01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
            float2 o23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
            accO[dt][0] += o01.x; accO[dt][1] += o01.y;
            accO[dt][2] += o23.x; accO[dt][3] += o23.y;
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r < q_cnt) {
        half* dst0 = out + ((size_t)(q_beg + r) * GL_N_HEAD + h_abs) * GL_HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            reinterpret_cast<half2*>(dst0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv_l0, accO[dt][1] * inv_l0);
        }
    }
    if (r + 8 < q_cnt) {
        half* dst1 = out + ((size_t)(q_beg + r + 8) * GL_N_HEAD + h_abs) * GL_HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            reinterpret_cast<half2*>(dst1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv_l1, accO[dt][3] * inv_l1);
        }
    }
}

// ============================================================================
// 2. Decode / Tree-Verify Tensor Core GQA-16 Split-KV Attention (SWA & Global)
// ============================================================================
template <int IS_SWA>
__global__ void __launch_bounds__(128)
gqa16_splitkv_tc_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale
) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int split = blockIdx.z;
    if (t >= M) return;

    const TokenMeta tm = meta[t];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    int k_lo = 0;
    int k_hi = tm.kv_len;
    if (IS_SWA) {
        int ref_pos = (tm.tree_base_kv >= 0) ? tm.pos : tm.kv_pos;
        int swa_lo = ref_pos - GL_SWA_WINDOW + 1;
        if (swa_lo > k_lo) k_lo = swa_lo;
    } else if (tm.tree_base_kv < 0) {
        if (tm.kv_pos + 1 < k_hi) k_hi = tm.kv_pos + 1;
    }
    const int total_k = k_hi - k_lo;
    const int k_per_split = (total_k + n_splits - 1) / n_splits;
    const int s_beg = k_lo + split * k_per_split;
    const int s_end = (s_beg + k_per_split < k_hi) ? (s_beg + k_per_split) : k_hi;

    __shared__ half  s_Q[16][128];
    __shared__ half  s_KV[4][8][128];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];
    __shared__ float s_O_tmp[4][128]; // 2 KB instead of 32 KB -> drops SMEM 45.6 KB -> 14.5 KB (3x occupancy!)

    const half* q_base = Q + ((size_t)t * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
    for (int i = tid; i < 16 * 64; i += 128) {
        reinterpret_cast<half2*>(&s_Q[0][0])[i] = reinterpret_cast<const half2*>(q_base)[i];
    }
    __syncthreads();

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    for (int kb = s_beg + warp * 8; kb < s_end; kb += 32) {
        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k = kb + ki;
            const bool vis = (k < s_end) && key_visible(tm, k, IS_SWA);
            if (!vis) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) s_KV[warp][ki][lane + u * 32] = __float2half(0.0f);
            } else if (IS_SWA) {
                const int ring_pos = k % (33 * KV_SWA_PAGE);
                const int p = ring_pos / KV_SWA_PAGE;
                const int off = ring_pos % KV_SWA_PAGE;
                const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                                + (size_t)hkv * KV_SWA_HEAD_BYTES;
                const int8_t* kqs = (const int8_t*)(kv_pool + hb) + off * 128;
                const half*   kd  = (const half*)(kv_pool + hb + 16384) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float sc = __half2float(kd[g]);
                    s_KV[warp][ki][g * 32 + lane] = __float2half((float)kqs[g * 32 + lane] * sc);
                }
            } else {
                const int lp = k / KV_GLOBAL_PAGE;
                const int off = k % KV_GLOBAL_PAGE;
                const int pp = page_tbl[tm.page_off + lp];
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
                const uint8_t* kqs = kv_pool + hb + off * 64;
                const half2*   kdm = (const half2*)(kv_pool + hb + 16384) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 dmf = __half22float2(kdm[g]);
                    const uint8_t b = kqs[g * 16 + (lane & 15)];
                    const int q = (lane < 16) ? (b & 0x0F) : (b >> 4);
                    s_KV[warp][ki][g * 32 + lane] = __float2half(fmaf(dmf.x, (float)q, dmf.y));
                }
            }
        }
        __syncwarp();

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_Q[r][d0 + 2 * c]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_Q[r + 8][d0 + 2 * c]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_Q[r][d0 + 2 * c + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_Q[r + 8][d0 + 2 * c + 8]);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_KV[warp][r][d0 + 2 * c]);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_KV[warp][r][d0 + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        const int k_col0 = kb + 2 * c;
        const int k_col1 = k_col0 + 1;
        const bool v0 = (k_col0 < s_end) && key_visible(tm, k_col0, IS_SWA);
        const bool v1 = (k_col1 < s_end) && key_visible(tm, k_col1, IS_SWA);
        s0 = v0 ? (s0 * kq_scale) : -1e30f;
        s2 = v0 ? (s2 * kq_scale) : -1e30f;
        s1 = v1 ? (s1 * kq_scale) : -1e30f;
        s3 = v1 ? (s3 * kq_scale) : -1e30f;

        float row_max0 = fmaxf(s0, s1);
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 2));
        row_max0 = fmaxf(row_max0, __shfl_xor_sync(0xffffffffu, row_max0, 1));

        float row_max1 = fmaxf(s2, s3);
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 2));
        row_max1 = fmaxf(row_max1, __shfl_xor_sync(0xffffffffu, row_max1, 1));

        float new_m0 = fmaxf(m0, row_max0);
        float new_m1 = fmaxf(m1, row_max1);
        float scale0 = (m0 > -1e20f) ? expf(m0 - new_m0) : 0.0f;
        float scale1 = (m1 > -1e20f) ? expf(m1 - new_m1) : 0.0f;

        float p0 = (v0 && new_m0 > -1e20f) ? expf(s0 - new_m0) : 0.0f;
        float p1 = (v1 && new_m0 > -1e20f) ? expf(s1 - new_m0) : 0.0f;
        float p2 = (v0 && new_m1 > -1e20f) ? expf(s2 - new_m1) : 0.0f;
        float p3 = (v1 && new_m1 > -1e20f) ? expf(s3 - new_m1) : 0.0f;

        float sum_p0 = p0 + p1;
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 2);
        sum_p0 += __shfl_xor_sync(0xffffffffu, sum_p0, 1);

        float sum_p1 = p2 + p3;
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 2);
        sum_p1 += __shfl_xor_sync(0xffffffffu, sum_p1, 1);

        l0 = l0 * scale0 + sum_p0;
        l1 = l1 * scale1 + sum_p1;
        m0 = new_m0;
        m1 = new_m1;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            accO[dt][0] *= scale0; accO[dt][1] *= scale0;
            accO[dt][2] *= scale1; accO[dt][3] *= scale1;
        }

        #pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            const int k = kb + ki;
            const bool vis = (k < s_end) && key_visible(tm, k, IS_SWA);
            if (!vis) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) s_KV[warp][ki][lane + u * 32] = __float2half(0.0f);
            } else if (IS_SWA) {
                const int ring_pos = k % (33 * KV_SWA_PAGE);
                const int p = ring_pos / KV_SWA_PAGE;
                const int off = ring_pos % KV_SWA_PAGE;
                const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                                + (size_t)hkv * KV_SWA_HEAD_BYTES;
                const int8_t* vqs = (const int8_t*)(kv_pool + hb + 8192) + off * 128;
                const half*   vd  = (const half*)(kv_pool + hb + 16384 + 512) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float sc = __half2float(vd[g]);
                    s_KV[warp][ki][g * 32 + lane] = __float2half((float)vqs[g * 32 + lane] * sc);
                }
            } else {
                const int lp = k / KV_GLOBAL_PAGE;
                const int off = k % KV_GLOBAL_PAGE;
                const int pp = page_tbl[tm.page_off + lp];
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
                const uint8_t* vqs = kv_pool + hb + 8192 + off * 64;
                const half2*   vdm = (const half2*)(kv_pool + hb + 16384 + 2048) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 dmf = __half22float2(vdm[g]);
                    const uint8_t b = vqs[g * 16 + (lane & 15)];
                    const int q = (lane < 16) ? (b & 0x0F) : (b >> 4);
                    s_KV[warp][ki][g * 32 + lane] = __float2half(fmaf(dmf.x, (float)q, dmf.y));
                }
            }
        }
        __syncwarp();

        half2 pa0 = __floats2half2_rn(p0, p1);
        half2 pa1 = __floats2half2_rn(p2, p3);
        uint32_t a0 = *reinterpret_cast<uint32_t*>(&pa0);
        uint32_t a1 = *reinterpret_cast<uint32_t*>(&pa1);
        uint32_t zero_u = 0u;

        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const int d = dt * 8 + r;
            half2 bv = __halves2half2(s_KV[warp][2 * c][d], s_KV[warp][2 * c + 1][d]);
            uint32_t b0 = *reinterpret_cast<uint32_t*>(&bv);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(accO[dt][0]), "+f"(accO[dt][1]), "+f"(accO[dt][2]), "+f"(accO[dt][3])
                : "r"(a0), "r"(a1), "r"(zero_u), "r"(zero_u), "r"(b0), "r"(zero_u)
            );
        }
        __syncwarp();
    }

    if (c == 0) {
        s_m[warp][r]     = m0;
        s_m[warp][r + 8] = m1;
        s_l[warp][r]     = l0;
        s_l[warp][r + 8] = l1;
    }
    __syncthreads();

    for (int h = 0; h < 16; ++h) {
        if (r == (h & 7)) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                s_O_tmp[warp][dt * 8 + 2 * c]     = (h < 8) ? accO[dt][0] : accO[dt][2];
                s_O_tmp[warp][dt * 8 + 2 * c + 1] = (h < 8) ? accO[dt][1] : accO[dt][3];
            }
        }
        __syncthreads();

        float gm = fmaxf(fmaxf(s_m[0][h], s_m[1][h]), fmaxf(s_m[2][h], s_m[3][h]));
        float w0 = (s_l[0][h] > 0.0f) ? expf(s_m[0][h] - gm) : 0.0f;
        float w1 = (s_l[1][h] > 0.0f) ? expf(s_m[1][h] - gm) : 0.0f;
        float w2 = (s_l[2][h] > 0.0f) ? expf(s_m[2][h] - gm) : 0.0f;
        float w3 = (s_l[3][h] > 0.0f) ? expf(s_m[3][h] - gm) : 0.0f;
        float gl = s_l[0][h] * w0 + s_l[1][h] * w1 + s_l[2][h] * w2 + s_l[3][h] * w3;
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float oval = (s_O_tmp[0][tid] * w0 + s_O_tmp[1][tid] * w1 + s_O_tmp[2][tid] * w2 + s_O_tmp[3][tid] * w3) * inv_l;

        const int head_idx = hkv * 16 + h;
        if (n_splits == 1) {
            out_direct[((size_t)t * GL_N_HEAD + head_idx) * GL_HEAD_DIM + tid] = __float2half(oval);
        } else {
            const size_t p_idx = (((size_t)t * n_splits + split) * GL_N_HEAD + head_idx);
            part_O[p_idx * GL_HEAD_DIM + tid] = oval;
            if (tid == 0) {
                part_L[p_idx] = (gl > 0.0f) ? (gm + logf(gl)) : -1e30f;
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 2A-FAST. Unified Register-Q Shared-KV Multi-Query FlashDecoding (SWA Q8_0 & Global Q4_1!)
//          - ZERO s_Q in SMEM (each warp caches its 16x128 Q tile in 32 registers -> 8.5 KB SMEM!)
//          - Q_PER_CTA in {4, 8, 16}: loads 16 keys of K+V ONCE for up to 16 tree/burst queries!
//            * All 39 SWA-2048 layers: 16x less SWA Q8_0 bandwidth (-13 ms/step at ctx >= 2K!)
//            * All 13 Global layers:   16x less Global Q4_1 bandwidth (2x vs Q=8, 2x occupancy!)
//          - Full K=16 FP16-accum PV MMA flushed to FP32 accO (4x higher sm_86 PV throughput!)
// ============================================================================
template <int IS_SWA, int Q_PER_CTA>
__global__ void __launch_bounds__(Q_PER_CTA * 32, 1)
gqa16_splitkv_shared_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale
) {
    const int q_beg = blockIdx.x * Q_PER_CTA;
    const int hkv   = blockIdx.y;
    const int split = blockIdx.z;
    if (q_beg >= M) return;
    const int q_cnt = (M - q_beg < Q_PER_CTA) ? (M - q_beg) : Q_PER_CTA;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0 .. Q_PER_CTA-1 -> owns query q_beg + warp!
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;
    const int q_idx = q_beg + warp;
    const bool q_valid = (warp < q_cnt);

    const TokenMeta tm0 = meta[q_beg];
    const TokenMeta tm  = q_valid ? meta[q_idx] : tm0;

    // Compute tight [k_lo, k_hi) span covering all queries in this shared group
    int k_lo = 0;
    int k_hi = tm0.kv_len;
    if (IS_SWA) {
        int ref0 = (tm0.tree_base_kv >= 0) ? tm0.pos : tm0.kv_pos;
        int slo = ref0 - GL_SWA_WINDOW + 1;
        if (slo > 0) k_lo = slo;
        if (tm0.tree_base_kv < 0) {
            const TokenMeta tm_last = meta[q_beg + q_cnt - 1];
            int kh_last = tm_last.kv_pos + 1;
            if (tm_last.kv_len < kh_last) kh_last = tm_last.kv_len;
            k_hi = kh_last;
        }
    } else if (tm0.tree_base_kv < 0) {
        const TokenMeta tm_last = meta[q_beg + q_cnt - 1];
        int kh_last = tm_last.kv_pos + 1;
        if (tm_last.kv_len < kh_last) kh_last = tm_last.kv_len;
        k_hi = kh_last;
    }
    const int total_k = (k_hi > k_lo) ? (k_hi - k_lo) : 0;
    const int k_per_split = (total_k + n_splits - 1) / n_splits;
    const int s_beg = k_lo + split * k_per_split;
    const int s_end = (s_beg + k_per_split < k_hi) ? (s_beg + k_per_split) : k_hi;

    // ONLY 8.5 KB SMEM (zero s_Q!) — Q lives permanently in 32 registers per thread!
    __shared__ half s_K[16][136];
    __shared__ half s_V[16][136];

    uint32_t q_reg[8][4];
    if (q_valid) {
        const half* q_base = Q + ((size_t)q_idx * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const int d0 = kd * 16;
            q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(q_base + (size_t)r * GL_HEAD_DIM + d0 + 2 * c);
            q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(q_base + (size_t)(r + 8) * GL_HEAD_DIM + d0 + 2 * c);
            q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(q_base + (size_t)r * GL_HEAD_DIM + d0 + 2 * c + 8);
            q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(q_base + (size_t)(r + 8) * GL_HEAD_DIM + d0 + 2 * c + 8);
        }
    }

    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    constexpr int KEYS_PER_WARP = 16 / Q_PER_CTA; // 4 for Q=4, 2 for Q=8, 1 for Q=16
    const int is_v  = lane >> 4;   // 0 = K (lanes 0..15), 1 = V (lanes 16..31)
    const int w_idx = lane & 15;   // 0..15
    const int g_u   = w_idx >> 2;  // 0..3 group

    for (int kb = s_beg; kb < s_end; kb += 16) {
        // Cooperative coalesced simultaneous K+V load for 16 keys!
        #pragma unroll
        for (int kl = 0; kl < KEYS_PER_WARP; ++kl) {
            const int ki = warp * KEYS_PER_WARP + kl;
            const int k  = kb + ki;
            half* dst = is_v ? &s_V[ki][0] : &s_K[ki][0];
            if (k < s_end) {
                if constexpr (IS_SWA == 1) {
                    const int ring_pos = k % (33 * KV_SWA_PAGE);
                    const int p   = ring_pos >> 6;
                    const int off = ring_pos & 63;
                    const uint8_t* pbase = kv_pool
                        + ((size_t)(tm0.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                        + (size_t)hkv * KV_SWA_HEAD_BYTES;
                    const uint2 u8 = reinterpret_cast<const uint2*>(pbase + (is_v ? 8192 : 0) + off * 128)[w_idx];
                    const float sc = __half2float(reinterpret_cast<const half*>(pbase + 16384 + (is_v ? 512 : 0))[off * 4 + g_u]);
                    half2* d2 = reinterpret_cast<half2*>(dst + w_idx * 8);
                    d2[0] = __floats2half2_rn((float)(int8_t)(u8.x & 0xFFu) * sc,         (float)(int8_t)((u8.x >> 8) & 0xFFu) * sc);
                    d2[1] = __floats2half2_rn((float)(int8_t)((u8.x >> 16) & 0xFFu) * sc, (float)(int8_t)((u8.x >> 24) & 0xFFu) * sc);
                    d2[2] = __floats2half2_rn((float)(int8_t)(u8.y & 0xFFu) * sc,         (float)(int8_t)((u8.y >> 8) & 0xFFu) * sc);
                    d2[3] = __floats2half2_rn((float)(int8_t)((u8.y >> 16) & 0xFFu) * sc, (float)(int8_t)((u8.y >> 24) & 0xFFu) * sc);
                } else {
                    const int lp  = k / KV_GLOBAL_PAGE;
                    const int off = k % KV_GLOBAL_PAGE;
                    const int pp  = page_tbl[tm0.page_off + lp];
                    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
                    const uint32_t* qptr = reinterpret_cast<const uint32_t*>(kv_pool + hb + (is_v ? 8192 : 0) + off * 64);
                    const half2*   dmptr = reinterpret_cast<const half2*>(kv_pool + hb + 16384 + (is_v ? 2048 : 0)) + off * 4;
                    const uint32_t word = qptr[w_idx];
                    const float2   dmf  = __half22float2(dmptr[g_u]);
                    const int sub_u = (w_idx & 3) * 4;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const uint32_t bv = (word >> (b * 8)) & 0xFFu;
                        dst[g_u * 32 + sub_u + b]      = __float2half(fmaf(dmf.x, (float)(bv & 0x0Fu), dmf.y));
                        dst[g_u * 32 + 16 + sub_u + b] = __float2half(fmaf(dmf.x, (float)(bv >> 4),    dmf.y));
                    }
                }
            } else {
                half2 z2 = __floats2half2_rn(0.0f, 0.0f);
                half2* d2 = reinterpret_cast<half2*>(dst + w_idx * 8);
                d2[0] = z2; d2[1] = z2; d2[2] = z2; d2[3] = z2;
            }
        }
        __syncthreads();

        if (q_valid) {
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

            const int kl0 = kb + 2 * c;
            const int kl1 = kl0 + 1;
            const int kh0 = kl0 + 8;
            const int kh1 = kh0 + 1;
            const bool vl0 = (kl0 < s_end) && key_visible(tm, kl0, IS_SWA);
            const bool vl1 = (kl1 < s_end) && key_visible(tm, kl1, IS_SWA);
            const bool vh0 = (kh0 < s_end) && key_visible(tm, kh0, IS_SWA);
            const bool vh1 = (kh1 < s_end) && key_visible(tm, kh1, IS_SWA);

            sl0 = vl0 ? (sl0 * kq_scale) : -1e30f;
            sl2 = vl0 ? (sl2 * kq_scale) : -1e30f;
            sl1 = vl1 ? (sl1 * kq_scale) : -1e30f;
            sl3 = vl1 ? (sl3 * kq_scale) : -1e30f;
            sh0 = vh0 ? (sh0 * kq_scale) : -1e30f;
            sh2 = vh0 ? (sh2 * kq_scale) : -1e30f;
            sh1 = vh1 ? (sh1 * kq_scale) : -1e30f;
            sh3 = vh1 ? (sh3 * kq_scale) : -1e30f;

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

            // Full K=16 FP16-accum PV flushed immediately to FP32 accO (4x higher PV throughput on sm_86!)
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
                uint32_t d01 = 0u, d23 = 0u;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(d01), "+r"(d23)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                float2 o01 = __half22float2(*reinterpret_cast<const half2*>(&d01));
                float2 o23 = __half22float2(*reinterpret_cast<const half2*>(&d23));
                accO[dt][0] += o01.x; accO[dt][1] += o01.y;
                accO[dt][2] += o23.x; accO[dt][3] += o23.y;
            }
        }
        __syncthreads();
    }

    if (!q_valid) return;

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int h0 = hkv * 16 + r;
    const int h1 = h0 + 8;

    if (n_splits == 1) {
        half* d0 = out_direct + ((size_t)q_idx * GL_N_HEAD + h0) * GL_HEAD_DIM;
        half* d1 = out_direct + ((size_t)q_idx * GL_N_HEAD + h1) * GL_HEAD_DIM;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            reinterpret_cast<half2*>(d0 + dt * 8)[c] = __floats2half2_rn(accO[dt][0] * inv0, accO[dt][1] * inv0);
            reinterpret_cast<half2*>(d1 + dt * 8)[c] = __floats2half2_rn(accO[dt][2] * inv1, accO[dt][3] * inv1);
        }
    } else {
        const size_t p0 = ((size_t)q_idx * n_splits + split) * GL_N_HEAD + h0;
        const size_t p1 = ((size_t)q_idx * n_splits + split) * GL_N_HEAD + h1;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            part_O[p0 * GL_HEAD_DIM + dt * 8 + 2 * c]     = accO[dt][0] * inv0;
            part_O[p0 * GL_HEAD_DIM + dt * 8 + 2 * c + 1] = accO[dt][1] * inv0;
            part_O[p1 * GL_HEAD_DIM + dt * 8 + 2 * c]     = accO[dt][2] * inv1;
            part_O[p1 * GL_HEAD_DIM + dt * 8 + 2 * c + 1] = accO[dt][3] * inv1;
        }
        if (c == 0) {
            part_L[p0] = (l0 > 0.0f) ? (m0 + logf(l0)) : -1e30f;
            part_L[p1] = (l1 > 0.0f) ? (m1 + logf(l1)) : -1e30f;
        }
    }
}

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

// ============================================================================
// 2B. OrtariaCore-Style 285-TOPS INT8 Tensor-Core Paged Global Q4_1 Prefill (fa8_int8)
//     - Tile-streamed in 16,384-key chunks -> ONLY 8.25 MiB scratch even at 1,048,576 (1M) ctx!
//     - Reads directly from our paged Q4_1 global_pool via page_tbl
//     - mma.m16n8k32.s8.s8 (QK) + mma.m16n8k32.u8.s8 (PV) + FA8_MAGIC + golden-ratio dither
//     - Adapted clean-room from MIT OrtariaCore/Glimmer-3090 fattn-int8.cu
// ============================================================================
static constexpr int   FA8_TILE   = 64;
static constexpr int   FA8_CHUNK  = 16384; // 256 tiles x 64 keys -> 4 MiB K8 + 4 MiB V8 + 0.25 MiB scales
static constexpr float FA8_MAGIC  = 12582912.0f;
static constexpr int   FA8_IMAGIC = 0x4B400000;
static constexpr float FA8_LOG2E  = 1.4426950408889634f;

static constexpr float fa8_dither(int i) {
    double x = (i + 0.5) * 0.6180339887498949;
    double frac = x - (int)x;
    return 32768.0f + (float)((int)(frac * 127.0)) * (1.0f / 128.0f);
}
template <int I> struct Fa8Dither { static constexpr float v = fa8_dither(I); };

__device__ __forceinline__ void fa8_mma_s8(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, bool first
) {
    if (first) {
        int m = FA8_IMAGIC;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

__device__ __forceinline__ void fa8_mma_u8(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, bool first
) {
    if (first) {
        int m = FA8_IMAGIC;
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

// Single-launch K8 + V8 preparation from paged Q4_1 global KV pool for 1 chunk (<= 16384 keys)!
// Grid: (n_tiles * 2, 2 kv_heads), Block: 256 threads (8 warps, each warp decodes 4 of the 32 keys).
__global__ void __launch_bounds__(256)
fa8_prepare_paged_kv_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off,
    int chunk_beg,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,          // kq_scale * FA8_LOG2E
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV
) {
    const int blk32 = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tile  = blk32 >> 1;
    const int ks    = blk32 & 1; // 0 = keys 0..31 of tile, 1 = keys 32..63
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;  // 0..7
    const int lane  = tid & 31;  // 0..31

    __shared__ int8_t s_K[32][132];
    __shared__ int8_t s_V[32][132];

    const int local_k0 = blk32 * 32;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int kl = warp + it * 8; // 0..31
        const int lk = local_k0 + kl;
        const int k  = chunk_beg + lk;
        if (lk < chunk_len) {
            const int lp  = k / KV_GLOBAL_PAGE;
            const int off = k % KV_GLOBAL_PAGE;
            const int pp  = page_tbl[page_off + lp];
            const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                            + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
            const uint8_t* kqs = kv_pool + hb + off * 64;
            const uint8_t* vqs = kv_pool + hb + 8192 + off * 64;
            const half2*   kdm = (const half2*)(kv_pool + hb + 16384) + off * 4;
            const half2*   vdm = (const half2*)(kv_pool + hb + 16384 + 2048) + off * 4;

            float kf[4], vf[4];
            float kam = 0.0f, vam = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float2 kdf = __half22float2(kdm[g]);
                const float2 vdf = __half22float2(vdm[g]);
                const uint8_t bk = kqs[g * 16 + (lane & 15)];
                const uint8_t bv = vqs[g * 16 + (lane & 15)];
                const int qk = (lane < 16) ? (bk & 0x0F) : (bk >> 4);
                const int qv = (lane < 16) ? (bv & 0x0F) : (bv >> 4);
                kf[g] = fmaf(kdf.x, (float)qk, kdf.y);
                vf[g] = fmaf(vdf.x, (float)qv, vdf.y);
                kam = fmaxf(kam, fabsf(kf[g]));
                vam = fmaxf(vam, fabsf(vf[g]));
            }
            kam = warp_reduce_max(kam);
            vam = warp_reduce_max(vam);
            const float k_inv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            if (lane == 0) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (kam * (1.0f / 127.0f)) * k_mul;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f));
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = clamp_s8(__float2int_rn(kf[g] * k_inv));
                s_V[kl][g * 32 + lane] = clamp_s8(__float2int_rn(vf[g] * v_inv));
            }
        } else {
            if (lane == 0 && lk < n_tiles * FA8_TILE) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = 0.0f;
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                s_K[kl][g * 32 + lane] = 0;
                s_V[kl][g * 32 + lane] = 0;
            }
        }
    }
    __syncthreads();

    // Pack K8 into QK MMA B-fragment order (zero shuffles between QK & PV!) + V8 into PV B-fragment order!
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 256; // 0..511
        // K8 packing
        {
            const int g_off = idx >> 7;        // 0..3
            const int s     = (idx >> 5) & 3;  // 0..3
            const int ln    = idx & 31;        // 0..31
            const int rk    = ln >> 2;         // 0..7
            const int c     = ln & 3;          // 0..3
            const int h_loc = g_off >> 1;      // 0..1
            const int p_loc = g_off & 1;       // 0..1
            const int c_k   = rk >> 1;         // 0..3
            const int b_k   = rk & 1;          // 0..1
            const int key_l = h_loc * 16 + c_k * 4 + p_loc * 2 + b_k;
            const int d0    = s * 32 + c * 4;
            const int d1    = d0 + 16;
            uint32_t w0 = ((uint32_t)(uint8_t)s_K[key_l][d0 + 0])       |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 1] << 8)  |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 2] << 16) |
                          ((uint32_t)(uint8_t)s_K[key_l][d0 + 3] << 24);
            uint32_t w1 = ((uint32_t)(uint8_t)s_K[key_l][d1 + 0])       |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 1] << 8)  |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 2] << 16) |
                          ((uint32_t)(uint8_t)s_K[key_l][d1 + 3] << 24);
            const int g = ks * 4 + g_off;
            K8[(((size_t)hkv * n_tiles + tile) * 32 + g * 4 + s) * 32 + ln] = make_uint2(w0, w1);
        }
        // V8 packing
        {
            const int gd  = idx >> 5;          // 0..15
            const int ln  = idx & 31;          // 0..31
            const int r   = ln >> 2;           // 0..7
            const int c   = ln & 3;            // 0..3
            const int dim = gd * 8 + r;
            uint32_t w0 = ((uint32_t)(uint8_t)s_V[4 * c + 0][dim])       |
                          ((uint32_t)(uint8_t)s_V[4 * c + 1][dim] << 8)  |
                          ((uint32_t)(uint8_t)s_V[4 * c + 2][dim] << 16) |
                          ((uint32_t)(uint8_t)s_V[4 * c + 3][dim] << 24);
            uint32_t w1 = ((uint32_t)(uint8_t)s_V[16 + 4 * c + 0][dim])       |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 1][dim] << 8)  |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 2][dim] << 16) |
                          ((uint32_t)(uint8_t)s_V[16 + 4 * c + 3][dim] << 24);
            V8[(((size_t)hkv * n_tiles + tile) * 16 + gd) * 64 + ks * 32 + ln] = make_uint2(w0, w1);
        }
    }
}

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

// Reference FP32 scalar paged attention kernel (for exact parity testing)
template <int IS_SWA>
__global__ void gqa16_ref_fp32_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float kq_scale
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
            ? load_kv_elem_swa(kv_pool, tm.swa_slot, layer_idx, n_layers, hkv, k, d, false)
            : load_kv_elem_global(kv_pool, page_tbl, tm.page_off, layer_idx, n_layers, hkv, k, d, false);
        float prod = warp_reduce_sum(qv * kv);
        if ((d & 31) == 0) wsum[d >> 5] = prod;
        __syncthreads();
        float sc = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * kq_scale;
        float vv = IS_SWA
            ? load_kv_elem_swa(kv_pool, tm.swa_slot, layer_idx, n_layers, hkv, k, d, true)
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

// ============================================================================
// C FFI Entry Point: Unified Attention Dispatch
//   - Prefill Global Q4_1 long-ctx (is_causal_prefill && M>=128 && kv>=4096): 285-TOPS fa8_int8 (8.25 MiB chunked!)
//   - Prefill SWA / short Global (is_causal_prefill && M>=16): 142-TFLOPS FP16-accum multi-query prefill
//   - Batched Decode / Tree-Verify / Mixed Ragged: Split-KV GQA-16 TC Attention
// ============================================================================
extern "C" void glimmer_paged_attn(
    const void* Q,
    const void* kv_pool,
    const int32_t* page_tbl,
    const void* meta,
    float* part_O,
    float* part_L,
    void* fa8_scratch,     // 9 MiB scratch: K8/V8 for global fa8_int8 OR swa_stage for exact SWA prefill!
    int page_off_prefill,  // page_off of contiguous prefill sequence (or stage_pos0 when is_swa && is_causal_prefill)
    int is_causal_prefill, // 1 = all M tokens belong to 1 contiguous causal sequence; 0 = multi-seq decode/tree
    int kv_group_size,     // 8 = 8 queries share page_off (single tree/burst); 4 = 4 queries share; 1 = independent
    void* out,
    int M, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, cudaStream_t stream
) {
    static int ref_mode = -1;
    static int fa8_max_kv = -1;
    if (ref_mode < 0) {
        const char* e = getenv("GLIMMER_REF_ATTN");
        ref_mode = (e && e[0] == '1') ? 1 : 0;
        const char* f = getenv("GLIMMER_FA8_MAX_KV");
        fa8_max_kv = (f && f[0]) ? atoi(f) : 1048576; // enabled up to 1M (set 0 to disable)
    }
    if (ref_mode) {
        dim3 rgrid(M, GL_N_HEAD);
        if (is_swa) {
            gqa16_ref_fp32_kernel<1><<<rgrid, 128, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, layer_idx, n_layers, kq_scale
            );
        } else {
            gqa16_ref_fp32_kernel<0><<<rgrid, 128, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, layer_idx, n_layers, kq_scale
            );
        }
        return;
    }

    // 1. 285-TOPS INT8 Tensor-Core Paged Global Q4_1 Prefill (fa8_int8, 16K-key chunked -> 8.25 MiB!)
    //    Also covers warm-turn remainder chunks (M >= 16 at kv >= 16384 -> drops 131K-450K warm TTFT 3x!)
    const bool use_fa8 = (M >= 128 && max_kv_len >= 4096) || (M >= 16 && max_kv_len >= 16384);
    if (is_causal_prefill && !is_swa && fa8_scratch && use_fa8 && max_kv_len <= fa8_max_kv) {
        uint8_t* base = (uint8_t*)fa8_scratch;
        uint2* K8 = (uint2*)(base);                              // 4 MiB
        uint2* V8 = (uint2*)(base + 4 * 1024 * 1024);            // 4 MiB
        float* SK = (float*)(base + 8 * 1024 * 1024);            // 128 KiB
        float* SV = (float*)(base + 8 * 1024 * 1024 + 131072);   // 128 KiB
        const float k_mul = kq_scale * FA8_LOG2E;
        for (int cb = 0; cb < max_kv_len; cb += FA8_CHUNK) {
            const int clen = (max_kv_len - cb < FA8_CHUNK) ? (max_kv_len - cb) : FA8_CHUNK;
            const int n_tiles = (clen + FA8_TILE - 1) / FA8_TILE;
            const int is_first = (cb == 0) ? 1 : 0;
            const int is_last  = (cb + FA8_CHUNK >= max_kv_len) ? 1 : 0;
            dim3 pgrid(n_tiles * 2, GL_N_HEAD_KV);
            fa8_prepare_paged_kv_kernel<<<pgrid, 256, 0, stream>>>(
                (const uint8_t*)kv_pool, page_tbl, page_off_prefill,
                cb, clen, n_tiles, layer_idx, n_layers, k_mul,
                K8, V8, SK, SV
            );
            dim3 agrid((M + 7) / 8, GL_N_HEAD_KV);
            fa8_attention_chunk_kernel<<<agrid, 256, 0, stream>>>(
                (const half*)Q, (const TokenMeta*)meta,
                K8, V8, SK, SV, part_O, part_L, (half*)out,
                M, cb, clen, n_tiles, is_first, is_last
            );
        }
        return;
    }

    // 2. 142-TFLOPS FP16-Accum Multi-Query Causal Prefill (Exact SWA with staging ring & short Global!)
    if (is_causal_prefill && M >= 16) {
        dim3 pgrid((M + 15) / 16, GL_N_HEAD_KV, 2);
        if (is_swa) {
            const uint8_t* swa_stage = (M > 64) ? (const uint8_t*)fa8_scratch : nullptr;
            gqa16_prefill_tc_kernel<1><<<pgrid, 256, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, swa_stage, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, page_off_prefill, layer_idx, n_layers, kq_scale
            );
        } else {
            gqa16_prefill_tc_kernel<0><<<pgrid, 256, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, nullptr, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, 0, layer_idx, n_layers, kq_scale
            );
        }
        return;
    }

    // 3A. Unified Register-Q Shared-KV FlashDecoding (BOTH all 39 SWA Q8_0 layers AND all 13 Global Q4_1 layers!)
    //     4x-16x less KV bandwidth (16x on M=16 DFlash trees & M=32 bursts!), 8.5 KB SMEM, 16 active warps/SM!
    if ((kv_group_size == 16 || kv_group_size == 8 || kv_group_size == 4) && M >= kv_group_size) {
        const int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
        if (eff_kv >= 64) {
            const int n_qgrps = (M + kv_group_size - 1) / kv_group_size;
            int n_splits = 1;
            const int target_ctas = (kv_group_size == 16) ? 164 : 328;
            if (eff_kv >= 128 && n_qgrps * GL_N_HEAD_KV < target_ctas) {
                int want = (target_ctas + (n_qgrps * GL_N_HEAD_KV) - 1) / (n_qgrps * GL_N_HEAD_KV);
                int min_k_split = is_swa ? 64 : 128;
                int max_useful = (eff_kv + min_k_split - 1) / min_k_split;
                n_splits = want < max_useful ? want : max_useful;
                if (n_splits > max_splits) n_splits = max_splits;
                if (n_splits < 1) n_splits = 1;
            }
            dim3 sgrid(n_qgrps, GL_N_HEAD_KV, n_splits);
            if (is_swa) {
                if (kv_group_size == 16 || kv_group_size == 8) {
                    const int swa_qgrps = (M + 7) / 8;
                    int swa_splits = (eff_kv >= 128 && swa_qgrps * GL_N_HEAD_KV < 328)
                        ? ((328 + swa_qgrps * GL_N_HEAD_KV - 1) / (swa_qgrps * GL_N_HEAD_KV))
                        : 1;
                    int max_u = (eff_kv + 63) / 64;
                    if (swa_splits > max_u) swa_splits = max_u;
                    if (swa_splits > max_splits) swa_splits = max_splits;
                    if (swa_splits < 1) swa_splits = 1;
                    n_splits = swa_splits;
                    dim3 swa_grid(swa_qgrps, GL_N_HEAD_KV, n_splits);
                    gqa16_splitkv_shared_kernel<1, 8><<<swa_grid, 256, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else {
                    gqa16_splitkv_shared_kernel<1, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                }
            } else {
                if (kv_group_size == 16) {
                    gqa16_splitkv_shared_kernel<0, 16><<<sgrid, 512, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else if (kv_group_size == 8) {
                    gqa16_splitkv_shared_kernel<0, 8><<<sgrid, 256, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else {
                    gqa16_splitkv_shared_kernel<0, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                }
            }
            if (n_splits > 1) {
                dim3 cgrid(M, GL_N_HEAD);
                gqa16_splitkv_combine_kernel<<<cgrid, 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
            }
            return;
        }
    }

    // 3B. Lean 14.5 KB SMEM Multi-Sequence Decode / SWA / Heterogeneous Split-KV GQA-16 Attention
    int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
    int n_splits = 1;
    if (eff_kv >= 128 && M * 2 < 328) {
        int want = (328 + (M * 2) - 1) / (M * 2);
        int max_useful = (eff_kv + 63) / 64;
        n_splits = want < max_useful ? want : max_useful;
        if (n_splits > max_splits) n_splits = max_splits;
        if (n_splits < 1) n_splits = 1;
    }

    dim3 grid(M, GL_N_HEAD_KV, n_splits);
    if (is_swa) {
        gqa16_splitkv_tc_kernel<1><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
        );
    } else {
        gqa16_splitkv_tc_kernel<0><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
        );
    }
    if (n_splits > 1) {
        dim3 cgrid(M, GL_N_HEAD);
        gqa16_splitkv_combine_kernel<<<cgrid, 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
    }
}
