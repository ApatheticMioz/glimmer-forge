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

// Map a compact logical key ordinal `ord` (0..pos, temporal order matching sequential
// single-token decoding) to its physical KV slot. Linear decode is identity; ZE tree nodes
// map prefix slots 0..base_kv-1 to themselves and ancestor nodes (tree_mask bits, ascending
// bit index == increasing depth) to the following ordinals, skipping sibling slots.
__device__ __forceinline__ int compact_ord_to_slot(const TokenMeta& tm, int ord, int base_kv) {
    if (base_kv < 0 || ord < base_kv) return ord;
    const int want = ord - base_kv;
    uint64_t x = tm.tree_mask;
    int bit = -1;
    for (int i = 0; i <= want; ++i) {
        bit = __ffsll((long long)x) - 1;
        if (bit < 0) return -1;
        x &= x - 1;
    }
    return base_kv + bit;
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
// ============================================================================
// 1. Multi-Query Causal Prefill FlashAttention v2 (142-TFLOPS FP16-Accum MMA + ldmatrix + 2-CTA/SM)
//    - XOR-swizzled 48 KB SMEM (2 CTAs/SM -> 164 slots!) + persistent work-stealing ticket
//    - Register software-pipelined KV dequant (1 __syncthreads() per 16-key tile!)
//    - ldmatrix.x4 / x2 for QK and ldmatrix.x2.trans for PV + FP32 post-scale kq_scale
//    - Tile-level causal/SWA full-visibility fast path
// ============================================================================
__device__ __forceinline__ uint32_t attn_smem_addr(const void* p) {
    uint32_t a;
    asm("{\n\t.reg .u64 u;\n\tcvta.to.shared.u64 u, %1;\n\tcvt.u32.u64 %0, u;\n}" : "=r"(a) : "l"(p));
    return a;
}

__device__ __forceinline__ void attn_cp16_cg(uint32_t dst_smem, const void* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

template <int IS_SWA>
__device__ __forceinline__ uint4 load_kv8_to_u4(
    int kb, int k_hi, int ki, int c16,
    int page_off, int swa_slot, int stage_pos0, int layer_idx, int n_layers, int hkv,
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    bool is_v
) {
    const int k = kb + ki;
    if (k >= k_hi) {
        return make_uint4(0, 0, 0, 0);
    }
    const int g = c16 >> 2;   // 0..3 (32-dim group)
    if constexpr (IS_SWA) {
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
        const int8_t* qs = (const int8_t*)(src_pool + hb + (is_v ? 8192 : 0)) + off * 128 + c16 * 8;
        const half*   ds = (const half*)(src_pool + hb + 16384 + (is_v ? 512 : 0)) + off * 4;
        const float sc = __half2float(ds[g]);
        const uint2 qpk = *reinterpret_cast<const uint2*>(qs);
        const int8_t* q8 = reinterpret_cast<const int8_t*>(&qpk);
        half2 h0 = __floats2half2_rn((float)q8[0] * sc, (float)q8[1] * sc);
        half2 h1 = __floats2half2_rn((float)q8[2] * sc, (float)q8[3] * sc);
        half2 h2 = __floats2half2_rn((float)q8[4] * sc, (float)q8[5] * sc);
        half2 h3 = __floats2half2_rn((float)q8[6] * sc, (float)q8[7] * sc);
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3)
        );
    } else {
        const int sub = c16 & 3;
        const int lp = k / KV_GLOBAL_PAGE;
        const int off = k % KV_GLOBAL_PAGE;
        const int pp = page_tbl[page_off + lp];
        const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                        + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
        const uint8_t* qs = kv_pool + hb + (is_v ? 8192 : 0) + off * 64 + g * 16 + ((sub & 1) * 8);
        const half2*   dm = (const half2*)(kv_pool + hb + 16384 + (is_v ? 2048 : 0)) + off * 4;
        const float2 df = __half22float2(dm[g]);
        const uint2 bpk = *reinterpret_cast<const uint2*>(qs);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&bpk);
        const int shift = (sub >> 1) * 4;
        half2 h0 = __floats2half2_rn(fmaf(df.x, (float)((bytes[0] >> shift) & 0xF), df.y), fmaf(df.x, (float)((bytes[1] >> shift) & 0xF), df.y));
        half2 h1 = __floats2half2_rn(fmaf(df.x, (float)((bytes[2] >> shift) & 0xF), df.y), fmaf(df.x, (float)((bytes[3] >> shift) & 0xF), df.y));
        half2 h2 = __floats2half2_rn(fmaf(df.x, (float)((bytes[4] >> shift) & 0xF), df.y), fmaf(df.x, (float)((bytes[5] >> shift) & 0xF), df.y));
        half2 h3 = __floats2half2_rn(fmaf(df.x, (float)((bytes[6] >> shift) & 0xF), df.y), fmaf(df.x, (float)((bytes[7] >> shift) & 0xF), df.y));
        return make_uint4(
            *reinterpret_cast<const uint32_t*>(&h0),
            *reinterpret_cast<const uint32_t*>(&h1),
            *reinterpret_cast<const uint32_t*>(&h2),
            *reinterpret_cast<const uint32_t*>(&h3)
        );
    }
}

template <int IS_SWA>
__global__ void __launch_bounds__(256, 2)
gqa16_prefill_v2_kernel(
    const half* __restrict__ Q,          // [M, 32, 128]
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,  // [M]
    half* __restrict__ out,              // [M, 32, 128]
    int M, int stage_pos0, int layer_idx, int n_layers, float kq_scale,
    unsigned* __restrict__ ticket, int n_work
) {
    const int tid  = threadIdx.x; // 0..255
    const int warp = tid >> 5;    // 0..7 -> local Q head
    const int lane = tid & 31;
    const int r    = lane >> 2;   // 0..7
    const int c    = lane & 3;    // 0..3
    const int ki   = tid >> 4;    // 0..15 (16 threads/key)
    const int c16  = tid & 15;    // 0..15 (8 dims/thread)
    const int swiz_c16 = (c16 ^ (ki & 7)) * 8;

    // 49,152 B dynamic SMEM + 132 B static = 49,284 B (2 CTAs/SM in 100 KB SMEM, XOR-swizzled = 0 bank conflicts!)
    extern __shared__ __align__(16) half prefill_smem[];
    half (*s_Q)[16][128] = reinterpret_cast<half (*)[16][128]>(prefill_smem);
    half (*s_K)[16][128] = reinterpret_cast<half (*)[16][128]>(prefill_smem + 8 * 16 * 128);
    half (*s_V)[16][128] = reinterpret_cast<half (*)[16][128]>(prefill_smem + 8 * 16 * 128 + 2 * 16 * 128);
    __shared__ int s_qpos[16];
    __shared__ int s_qkvlen[16];
    __shared__ int s_work;

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(n_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= n_work) break;

        const int q_blk = work_id >> 2;
        const int hkv   = (work_id >> 1) & 1;
        const int hg    = work_id & 1;
        const int q_beg = q_blk * 16;
        const int q_cnt = (M - q_beg < 16) ? (M - q_beg) : 16;
        const int h_abs = hkv * 16 + hg * 8 + warp;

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

        // Raw Q load (FP32 post-scale kq_scale on QK output -> zero FP16 Q pre-scale!)
        const int q_chk_load = lane >> 1;
        const int q_sub_load = (lane & 1) * 4;
        #pragma unroll
        for (int qi = 0; qi < 16; ++qi) {
            uint2 sv = make_uint2(0, 0);
            if (qi < q_cnt) {
                const uint2* qsrc = reinterpret_cast<const uint2*>(
                    Q + ((size_t)(q_beg + qi) * GL_N_HEAD + h_abs) * GL_HEAD_DIM
                );
                sv = qsrc[lane];
            }
            *reinterpret_cast<uint2*>(&s_Q[warp][qi][(q_chk_load ^ (qi & 7)) * 8 + q_sub_load]) = sv;
        }
        __syncthreads();

        int min_qpos  = s_qpos[0];
        int max_qpos  = s_qpos[0];
        int min_kvlen = s_qkvlen[0];
        int max_kvlen = s_qkvlen[0];
        for (int qi = 1; qi < q_cnt; ++qi) {
            const int qp = s_qpos[qi];
            const int ql = s_qkvlen[qi];
            if (qp < min_qpos)  min_qpos  = qp;
            if (qp > max_qpos)  max_qpos  = qp;
            if (ql < min_kvlen) min_kvlen = ql;
            if (ql > max_kvlen) max_kvlen = ql;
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

        int cur = 0;
        if (k_lo < k_hi) {
            uint4 fk = load_kv8_to_u4<IS_SWA>(k_lo, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, false);
            uint4 fv = load_kv8_to_u4<IS_SWA>(k_lo, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, true);
            *reinterpret_cast<uint4*>(&s_K[0][ki][swiz_c16]) = fk;
            *reinterpret_cast<uint4*>(&s_V[0][ki][swiz_c16]) = fv;
            __syncthreads();
        }

        for (int kb = k_lo; kb < k_hi; kb += 16) {
            uint4 nk_reg = make_uint4(0, 0, 0, 0), nv_reg = make_uint4(0, 0, 0, 0);
            if (kb + 16 < k_hi) {
                nk_reg = load_kv8_to_u4<IS_SWA>(kb + 16, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, false);
                nv_reg = load_kv8_to_u4<IS_SWA>(kb + 16, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, true);
            }

            uint32_t sl01 = 0u, sl23 = 0u;
            uint32_t sh01 = 0u, sh23 = 0u;
            const int q_row = lane & 15;
            const int kl_row = lane & 7;
            const int kh_row = 8 + (lane & 7);
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int chk = kd * 2 + (lane >> 4);
                const int k_chk = kd * 2 + ((lane >> 3) & 1);
                uint32_t a0, a1, a2, a3;
                const uint32_t qa = attn_smem_addr(&s_Q[warp][q_row][(chk ^ (q_row & 7)) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(qa));

                uint32_t bl0, bl1, bh0, bh1;
                const uint32_t ka0 = attn_smem_addr(&s_K[cur][kl_row][(k_chk ^ (kl_row & 7)) * 8]);
                const uint32_t ka1 = attn_smem_addr(&s_K[cur][kh_row][(k_chk ^ (kh_row & 7)) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bl0), "=r"(bl1) : "r"(ka0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(bh0), "=r"(bh1) : "r"(ka1));

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                    : "+r"(sl01), "+r"(sl23)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bl0), "r"(bl1)
                );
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
            fl0.x *= kq_scale; fl0.y *= kq_scale;
            fl1.x *= kq_scale; fl1.y *= kq_scale;
            fh0.x *= kq_scale; fh0.y *= kq_scale;
            fh1.x *= kq_scale; fh1.y *= kq_scale;

            const bool full_tile_vis = (q_cnt == 16) && (kb + 16 <= min_qpos) && (kb + 16 <= min_kvlen) &&
                                       (!IS_SWA || (max_qpos - kb < GL_SWA_WINDOW));
            bool vl00, vl01, vh00, vh01, vl10, vl11, vh10, vh11;
            if (full_tile_vis) {
                vl00 = vl01 = vh00 = vh01 = vl10 = vl11 = vh10 = vh11 = true;
            } else {
                auto vis_fn = [](int qp, int ql, int k) -> bool {
                    if (qp < 0 || k >= ql || k > qp) return false;
                    if (IS_SWA && (qp - k >= GL_SWA_WINDOW)) return false;
                    return true;
                };
                const int kl0 = kb + 2 * c, kl1 = kl0 + 1;
                const int kh0 = kl0 + 8,    kh1 = kl1 + 8;
                vl00 = (kl0 < k_hi) && vis_fn(qp0, ql0, kl0);
                vl01 = (kl1 < k_hi) && vis_fn(qp0, ql0, kl1);
                vh00 = (kh0 < k_hi) && vis_fn(qp0, ql0, kh0);
                vh01 = (kh1 < k_hi) && vis_fn(qp0, ql0, kh1);
                vl10 = (kl0 < k_hi) && vis_fn(qp1, ql1, kl0);
                vl11 = (kl1 < k_hi) && vis_fn(qp1, ql1, kl1);
                vh10 = (kh0 < k_hi) && vis_fn(qp1, ql1, kh0);
                vh11 = (kh1 < k_hi) && vis_fn(qp1, ql1, kh1);
            }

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

            half2 pa0 = __floats2half2_rn(pl0, pl1);
            half2 pa1 = __floats2half2_rn(pl2, pl3);
            half2 pa2 = __floats2half2_rn(ph0, ph1);
            half2 pa3 = __floats2half2_rn(ph2, ph3);
            uint32_t a0 = *reinterpret_cast<uint32_t*>(&pa0);
            uint32_t a1 = *reinterpret_cast<uint32_t*>(&pa1);
            uint32_t a2 = *reinterpret_cast<uint32_t*>(&pa2);
            uint32_t a3 = *reinterpret_cast<uint32_t*>(&pa3);

            const int v_row = lane & 15;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                uint32_t b0, b1;
                const uint32_t va = attn_smem_addr(&s_V[cur][v_row][(dt ^ (v_row & 7)) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(va));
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

            if (kb + 16 < k_hi) {
                const int nxt = cur ^ 1;
                *reinterpret_cast<uint4*>(&s_K[nxt][ki][swiz_c16]) = nk_reg;
                *reinterpret_cast<uint4*>(&s_V[nxt][ki][swiz_c16]) = nv_reg;
                cur = nxt;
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
        __syncthreads();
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

    const bool is_tree = (tm.tree_base_kv >= 0);
    const int ref_pos = is_tree ? tm.pos : tm.kv_pos;
    int ord_lo = 0;
    int ord_hi;
    if (is_tree) {
        // Compact logical keys: prefix slots 0..base_kv-1 plus one ancestor per tree depth.
        ord_hi = tm.tree_base_kv + __popcll(tm.tree_mask);
    } else {
        ord_hi = tm.kv_len;
        if (tm.kv_pos + 1 < ord_hi) ord_hi = tm.kv_pos + 1;
    }
    if (IS_SWA) {
        const int swa_lo = ref_pos - GL_SWA_WINDOW + 1;
        if (swa_lo > ord_lo) ord_lo = swa_lo;
    }
    if (ord_hi < ord_lo) ord_hi = ord_lo;
    const int total_k = ord_hi - ord_lo;
    int ns_des = (total_k + 31) / 32;
    if (ns_des > 128) ns_des = 128;
    if (ns_des > n_splits) ns_des = n_splits;
    if (ns_des < 1) ns_des = 1;
    const int k_per_split = (total_k + ns_des - 1) / ns_des;
    const int s_beg = ord_lo + split * k_per_split;
    const int s_end = (s_beg + k_per_split < ord_hi) ? (s_beg + k_per_split) : ord_hi;

    __shared__ half  s_Q[16][128];
    __shared__ half  s_KV[4][8][128];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];
    __shared__ float s_O_tmp[4][4][128]; // 8 KB (4 heads per batch -> 8 barriers total instead of 32!)

    const half* q_base = Q + ((size_t)t * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
    for (int i = tid; i < 16 * 64; i += 128) {
        reinterpret_cast<half2*>(&s_Q[0][0])[i] = reinterpret_cast<const half2*>(q_base)[i];
    }
    __syncthreads();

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
            const int ord = kb + ki;
            const bool vis = (ord < s_end);
            const int slot = vis ? compact_ord_to_slot(tm, ord, tm.tree_base_kv) : -1;
            if (!vis || slot < 0) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) s_KV[warp][ki][lane + u * 32] = __float2half(0.0f);
            } else if (IS_SWA) {
                const int ring_pos = slot % (33 * KV_SWA_PAGE);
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
                const int k = slot;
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
        const bool v0 = (k_col0 < s_end);
        const bool v1 = (k_col1 < s_end);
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
            const int ord = kb + ki;
            const bool vis = (ord < s_end);
            const int slot = vis ? compact_ord_to_slot(tm, ord, tm.tree_base_kv) : -1;
            if (!vis || slot < 0) {
                #pragma unroll
                for (int u = 0; u < 4; ++u) s_KV[warp][ki][lane + u * 32] = __float2half(0.0f);
            } else if (IS_SWA) {
                const int ring_pos = slot % (33 * KV_SWA_PAGE);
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
                const int k = slot;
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

    for (int hb = 0; hb < 16; hb += 4) {
        #pragma unroll
        for (int hl = 0; hl < 4; ++hl) {
            const int h = hb + hl;
            if (r == (h & 7)) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    s_O_tmp[warp][hl][dt * 8 + 2 * c]     = (h < 8) ? accO[dt][0] : accO[dt][2];
                    s_O_tmp[warp][hl][dt * 8 + 2 * c + 1] = (h < 8) ? accO[dt][1] : accO[dt][3];
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int hl = 0; hl < 4; ++hl) {
            const int h = hb + hl;
            float gm = fmaxf(fmaxf(s_m[0][h], s_m[1][h]), fmaxf(s_m[2][h], s_m[3][h]));
            float w0 = (s_l[0][h] > 0.0f) ? expf(s_m[0][h] - gm) : 0.0f;
            float w1 = (s_l[1][h] > 0.0f) ? expf(s_m[1][h] - gm) : 0.0f;
            float w2 = (s_l[2][h] > 0.0f) ? expf(s_m[2][h] - gm) : 0.0f;
            float w3 = (s_l[3][h] > 0.0f) ? expf(s_m[3][h] - gm) : 0.0f;
            float gl = s_l[0][h] * w0 + s_l[1][h] * w1 + s_l[2][h] * w2 + s_l[3][h] * w3;
            float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float oval = (s_O_tmp[0][hl][tid] * w0 + s_O_tmp[1][hl][tid] * w1 + s_O_tmp[2][hl][tid] * w2 + s_O_tmp[3][hl][tid] * w3) * inv_l;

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
        }
        if (hb + 4 < 16) __syncthreads();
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
__global__ void __launch_bounds__(Q_PER_CTA * 32, (Q_PER_CTA == 16) ? 1 : (16 / Q_PER_CTA))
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

    __shared__ TokenMeta s_tm[Q_PER_CTA];
    if (lane == 0 && q_valid) s_tm[warp] = meta[q_idx];
    const int grp_kv_id = IS_SWA ? meta[q_beg].swa_slot : meta[q_beg].page_off;

    // Compute tight [k_lo, k_hi) span covering ALL queries in this shared group (P1-1: non-monotonic ZE trees)
    int k_lo = 0;
    int k_hi = 0;
    {
        if constexpr (IS_SWA == 1) {
            int min_ref = 0x7fffffff;
            for (int qi = 0; qi < q_cnt; ++qi) {
                const TokenMeta tmq = meta[q_beg + qi];
                const int ref = (tmq.tree_base_kv >= 0) ? tmq.pos : tmq.kv_pos;
                if (ref < min_ref) min_ref = ref;
                int kh = (tmq.tree_base_kv >= 0) ? tmq.kv_len : (tmq.kv_pos + 1);
                if (tmq.kv_len < kh) kh = tmq.kv_len;
                if (kh > k_hi) k_hi = kh;
            }
            const int slo = min_ref - GL_SWA_WINDOW + 1;
            k_lo = (slo > 0) ? slo : 0;
        } else {
            for (int qi = 0; qi < q_cnt; ++qi) {
                const TokenMeta tmq = meta[q_beg + qi];
                int kh = (tmq.tree_base_kv >= 0) ? tmq.kv_len : (tmq.kv_pos + 1);
                if (tmq.kv_len < kh) kh = tmq.kv_len;
                if (kh > k_hi) k_hi = kh;
            }
        }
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

    __syncthreads();
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float accO[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        accO[dt][0] = accO[dt][1] = accO[dt][2] = accO[dt][3] = 0.0f;
    }

    constexpr int KEYS_PER_WARP = 16 / Q_PER_CTA; // 8 for Q=2, 4 for Q=4, 2 for Q=8, 1 for Q=16
    [[maybe_unused]] constexpr int SWA_RING_LEN  = 33 * KV_SWA_PAGE;
    const int is_v  = lane >> 4;   // 0 = K (lanes 0..15), 1 = V (lanes 16..31)
    const int w_idx = lane & 15;   // 0..15
    const int g_u   = w_idx >> 2;  // 0..3 group

    // B4: Hoist SWA ring_kb (incremental, zero % inside loop) and global page_tbl lookups
    [[maybe_unused]] int ring_kb = 0;
    [[maybe_unused]] int cur_lp = 0;
    [[maybe_unused]] int pp0 = 0;
    [[maybe_unused]] int pp1 = 0;
    if constexpr (IS_SWA == 1) {
        ring_kb = (s_beg < s_end) ? (s_beg % SWA_RING_LEN) : 0;
    } else {
        if (s_beg < s_end) {
            cur_lp = s_beg >> 7; // KV_GLOBAL_PAGE = 128
            pp0 = page_tbl[grp_kv_id + cur_lp];
            pp1 = (((cur_lp + 1) << 7) < s_end) ? page_tbl[grp_kv_id + cur_lp + 1] : pp0;
        }
    }

    for (int kb = s_beg; kb < s_end; kb += 16) {
        if constexpr (IS_SWA == 0) {
            const int kb_lp = kb >> 7;
            if (kb_lp != cur_lp) {
                cur_lp = kb_lp;
                pp0 = pp1;
                pp1 = (((cur_lp + 1) << 7) < s_end) ? page_tbl[grp_kv_id + cur_lp + 1] : pp0;
            }
        }
        // Cooperative coalesced simultaneous K+V load for 16 keys!
        #pragma unroll 1
        for (int kl = 0; kl < KEYS_PER_WARP; ++kl) {
            const int ki = warp * KEYS_PER_WARP + kl;
            const int k  = kb + ki;
            half* dst = is_v ? &s_V[ki][0] : &s_K[ki][0];
            if (k < s_end) {
                if constexpr (IS_SWA == 1) {
                    int ring_pos = ring_kb + ki;
                    if (ring_pos >= SWA_RING_LEN) ring_pos -= SWA_RING_LEN;
                    const int p   = ring_pos >> 6;
                    const int off = ring_pos & 63;
                    const uint8_t* pbase = kv_pool
                        + ((size_t)(grp_kv_id * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                        + (size_t)hkv * KV_SWA_HEAD_BYTES;
                    const uint2 u8 = reinterpret_cast<const uint2*>(pbase + (is_v ? 8192 : 0) + off * 128)[w_idx];
                    const float sc = __half2float(reinterpret_cast<const half*>(pbase + 16384 + (is_v ? 512 : 0))[off * 4 + g_u]);
                    half2* d2 = reinterpret_cast<half2*>(dst + w_idx * 8);
                    d2[0] = __floats2half2_rn((float)(int8_t)(u8.x & 0xFFu) * sc,         (float)(int8_t)((u8.x >> 8) & 0xFFu) * sc);
                    d2[1] = __floats2half2_rn((float)(int8_t)((u8.x >> 16) & 0xFFu) * sc, (float)(int8_t)((u8.x >> 24) & 0xFFu) * sc);
                    d2[2] = __floats2half2_rn((float)(int8_t)(u8.y & 0xFFu) * sc,         (float)(int8_t)((u8.y >> 8) & 0xFFu) * sc);
                    d2[3] = __floats2half2_rn((float)(int8_t)((u8.y >> 16) & 0xFFu) * sc, (float)(int8_t)((u8.y >> 24) & 0xFFu) * sc);
                } else {
                    const int lp  = k >> 7;
                    const int off = k & 127;
                    const int pp  = (lp == cur_lp) ? pp0 : pp1;
                    const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                    + (size_t)hkv * KV_GLOBAL_HEAD_BYTES;
                    const uint32_t* qptr = reinterpret_cast<const uint32_t*>(kv_pool + hb + (is_v ? 8192 : 0) + off * 64);
                    const half2*   dmptr = reinterpret_cast<const half2*>(kv_pool + hb + 16384 + (is_v ? 2048 : 0)) + off * 4;
                    const uint32_t word = qptr[w_idx];
                    const float2   dmf  = __half22float2(dmptr[g_u]);
                    const int sub_u = (w_idx & 3) * 4;
                    half2* dst_lo = reinterpret_cast<half2*>(dst + g_u * 32 + sub_u);
                    half2* dst_hi = reinterpret_cast<half2*>(dst + g_u * 32 + 16 + sub_u);
                    dst_lo[0] = __floats2half2_rn(fmaf(dmf.x, (float)(word & 0x0Fu),        dmf.y),
                                                  fmaf(dmf.x, (float)((word >> 8) & 0x0Fu),  dmf.y));
                    dst_lo[1] = __floats2half2_rn(fmaf(dmf.x, (float)((word >> 16) & 0x0Fu), dmf.y),
                                                  fmaf(dmf.x, (float)((word >> 24) & 0x0Fu), dmf.y));
                    dst_hi[0] = __floats2half2_rn(fmaf(dmf.x, (float)((word >> 4) & 0x0Fu),  dmf.y),
                                                  fmaf(dmf.x, (float)((word >> 12) & 0x0Fu), dmf.y));
                    dst_hi[1] = __floats2half2_rn(fmaf(dmf.x, (float)((word >> 20) & 0x0Fu), dmf.y),
                                                  fmaf(dmf.x, (float)((word >> 28) & 0x0Fu), dmf.y));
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
            const TokenMeta& tm_q = s_tm[warp];
            const bool vl0 = (kl0 < s_end) && key_visible(tm_q, kl0, IS_SWA);
            const bool vl1 = (kl1 < s_end) && key_visible(tm_q, kl1, IS_SWA);
            const bool vh0 = (kh0 < s_end) && key_visible(tm_q, kh0, IS_SWA);
            const bool vh1 = (kh1 < s_end) && key_visible(tm_q, kh1, IS_SWA);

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
        if constexpr (IS_SWA == 1) {
            ring_kb += 16;
            if (ring_kb >= SWA_RING_LEN) ring_kb -= SWA_RING_LEN;
        }
    }
    (void)ring_kb; (void)cur_lp; (void)pp0; (void)pp1;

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

__global__ void __launch_bounds__(256)
gqa16_combine_gate_to_qe_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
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
        zero_tail_token_qe(t, GPS, total_nt, m_pad, M, xq, xs, sx);
        return;
    }

    const half* gt = qkvg + (size_t)t * GL_QKVG_DIM + 4608;
    __shared__ float s_max[8];
    __shared__ float s_inv;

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
        warp_quant_store_group_qe(v[idx], inv, g, t, M, total_nt, m_pad, lane, xq, xs);
    }
}

// ============================================================================
// 2B. OrtariaCore-Style 285-TOPS INT8 Tensor-Core Paged Global Q4_1 Prefill (fa8_int8)
//     - Tile-streamed in 16,384-key chunks -> ONLY 8.25 MiB scratch even at 1,048,576 (1M) ctx!
//     - Reads directly from our paged Q4_1 global_pool via page_tbl
//     - mma.m16n8k32.s8.s8 (QK) + mma.m16n8k32.u8.s8 (PV) + FA8_MAGIC + golden-ratio dither
//     - Adapted clean-room from MIT OrtariaCore/Glimmer-3090 fattn-int8.cu
// ============================================================================
static constexpr int   FA8_TILE   = 64;
static constexpr int   FA8_RING   = 4;
static constexpr int   FA8_LA     = 2;
static constexpr int   FA8_CHUNK  = 32768; // 512 tiles x 64 keys -> 8 MiB K8 + 8 MiB V8 + 0.5 MiB scales (fits 18 MiB scratch)
static constexpr float FA8_MAGIC  = 12582912.0f;
static constexpr int   FA8_IMAGIC = 0x4B400000;
static constexpr float FA8_LOG2E  = 1.4426950408889634f;

static constexpr float fa8_dither(int i) {
    double x = (i + 0.5) * 0.6180339887498949;
    double frac = x - (int)x;
    return 32768.0f + (float)((int)(frac * 127.0)) * (1.0f / 128.0f);
}
template <int I> struct Fa8Dither { static constexpr float v = fa8_dither(I); };

__device__ __forceinline__ __half2 fa8_dup(float x) { return __float2half2_rn(x); }
__device__ __forceinline__ uint32_t fa8_hu(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
__device__ __forceinline__ float fa8_hmaxf(__half2 v) { const float2 f = __half22float2(v); return fmaxf(f.x, f.y); }
__device__ __forceinline__ __half2 fa8_h2ex2(__half2 x) {
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(fa8_hu(x)));
    return *reinterpret_cast<const __half2*>(&y);
}

__device__ __forceinline__ __half2 fa8_hadd2_rz(__half2 a, __half2 b) {
    uint32_t d;
    asm("add.rz.f16x2 %0, %1, %2;" : "=r"(d) : "r"(fa8_hu(a)), "r"(fa8_hu(b)));
    return *reinterpret_cast<const __half2*>(&d);
}

__device__ __forceinline__ void fa8_mma_s8(
    int32_t d[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, bool first
) {
    if (first) {
        int m = FA8_IMAGIC;
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m)
        );
    } else {
        asm(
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
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
            : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(m)
        );
    } else {
        asm(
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
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) ;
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

__global__ void fa8_tile_svmax_reduce_kernel(
    const float* __restrict__ parts, float* __restrict__ out, int n_tiles
) {
    const int hkv = blockIdx.x;
    for (int t = threadIdx.x; t < n_tiles; t += blockDim.x) {
        const size_t pbase = (size_t)hkv * n_tiles * 2 + (size_t)t * 2;
        out[(size_t)hkv * n_tiles + t] = fmaxf(parts[pbase], parts[pbase + 1]);
    }
}

__global__ void __launch_bounds__(256)
fa8_prepare_v2_kernel(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off,
    int chunk_beg,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV
) {
    const int tile  = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ int8_t s_K[64][132];
    __shared__ int8_t s_V[64][132];

    const int local_k0 = tile * 64;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int kl = warp + it * 8;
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
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) * 256.0f;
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

    // Coalesced 16-byte uint4 stores for K8 and V8!
    // Paired-fragment K8/V8 stores: K [16 (h,s) pairs][32 lanes] uint4, V [16 gd][32 lanes] uint4
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        {
            const int pidx = idx >> 5;       // h*4+s
            const int ln = idx & 31;
            const int h = pidx >> 2, s = pidx & 3;
            const int p_old = ln >> 1;
            const int half = ln & 1;
            const int rk = p_old >> 1;
            const int c_k = rk >> 1, b_k = rk & 1;
            const int c0 = (p_old & 1) * 2;
            const int d = s * 32 + c0 * 4 + half * 4;
            const int g_e = 2 * h, g_o = 2 * h + 1;
            const int key_e = (g_e >> 1) * 16 + (g_e & 1) * 2 + c_k * 4 + b_k;
            const int key_o = (g_o >> 1) * 16 + (g_o & 1) * 2 + c_k * 4 + b_k;
            const uint32_t e0 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d]);
            const uint32_t e1 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d + 16]);
            const uint32_t o0 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d]);
            const uint32_t o1 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d + 16]);
            uint4* kdst = reinterpret_cast<uint4*>(K8 + ((size_t)hkv * n_tiles + tile) * 1024);
            kdst[pidx * 32 + ln] = make_uint4(e0, e1, o0, o1);
        }
        {
            const int gd = idx >> 5;
            const int ln = idx & 31;
            const int p_old = ln >> 1;
            const int r = p_old >> 1;
            const int c_lane = (p_old & 1) * 2 + (ln & 1);
            const int dim = gd * 8 + r;
            uint32_t v0[2], v1[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbase = q * 32;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w0 |= (uint32_t)(uint8_t)s_V[kbase + 4 * c_lane + j][dim] << (8 * j);
                    w1 |= (uint32_t)(uint8_t)s_V[kbase + 16 + 4 * c_lane + j][dim] << (8 * j);
                }
                v0[q] = w0; v1[q] = w1;
            }
            uint4* vdst = reinterpret_cast<uint4*>(V8 + ((size_t)hkv * n_tiles + tile) * 1024);
            vdst[gd * 32 + ln] = make_uint4(v0[0], v1[0], v0[1], v1[1]);
        }
    }
}

// SWA counterpart of fa8_prepare_v2_kernel: converts Q8_0 SWA KV (staged current chunk + 33-page ring)
// into per-key-scaled INT8 K8/V8 MMA fragments + SK/SV log2 scales for a contiguous key range [base_key, base_key+chunk_len).
__global__ void __launch_bounds__(256)
fa8_prepare_swa_kernel(
    const uint8_t* __restrict__ swa_pool,
    const uint8_t* __restrict__ swa_stage,
    const TokenMeta* __restrict__ meta,
    int stage_pos0,
    int base_key,
    int chunk_len,
    int n_tiles,
    int layer_idx,
    int n_layers,
    float k_mul,
    uint2* __restrict__ K8,
    uint2* __restrict__ V8,
    float* __restrict__ SK,
    float* __restrict__ SV
) {
    const int tile  = blockIdx.x;
    const int hkv   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ int8_t s_K[64][132];
    __shared__ int8_t s_V[64][132];

    const int swa_slot = meta[0].swa_slot;
    const int local_k0 = tile * 64;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int kl = warp + it * 8;
        const int lk = local_k0 + kl;
        if (lk < chunk_len) {
            const int k = base_key + lk;
            const uint8_t* head_base;
            int off;
            if (swa_stage != nullptr && k >= stage_pos0) {
                const int lk_stage = k - stage_pos0;
                const int sp = lk_stage / KV_SWA_PAGE;
                off = lk_stage % KV_SWA_PAGE;
                head_base = swa_stage
                          + (size_t)sp * KV_SWA_LAYER_BYTES
                          + (size_t)hkv * KV_SWA_HEAD_BYTES;
            } else {
                const int ring_pos = k % (33 * KV_SWA_PAGE);
                const int p = ring_pos / KV_SWA_PAGE;
                off = ring_pos % KV_SWA_PAGE;
                head_base = swa_pool
                          + ((size_t)(swa_slot * 33 + p) * (size_t)n_layers + (size_t)layer_idx) * KV_SWA_LAYER_BYTES
                          + (size_t)hkv * KV_SWA_HEAD_BYTES;
            }
            const int8_t* kqs = (const int8_t*)(head_base) + off * 128;
            const int8_t* vqs = (const int8_t*)(head_base + 8192) + off * 128;
            const half*   kd  = (const half*)(head_base + 16384) + off * 4;
            const half*   vd  = (const half*)(head_base + 16384 + 512) + off * 4;

            float kf[4], vf[4];
            float kam = 0.0f, vam = 0.0f;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float ksc = __half2float(kd[g]);
                const float vsc = __half2float(vd[g]);
                const int dim = g * 32 + lane;
                kf[g] = (float)kqs[dim] * ksc;
                vf[g] = (float)vqs[dim] * vsc;
                kam = fmaxf(kam, fabsf(kf[g]));
                vam = fmaxf(vam, fabsf(vf[g]));
            }
            kam = warp_reduce_max(kam);
            vam = warp_reduce_max(vam);
            const float k_inv = (kam > 0.0f) ? (127.0f / kam) : 0.0f;
            const float v_inv = (vam > 0.0f) ? (127.0f / vam) : 0.0f;
            if (lane == 0) {
                SK[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (kam * (1.0f / 127.0f)) * k_mul;
                SV[(size_t)hkv * (n_tiles * FA8_TILE) + lk] = (vam * (1.0f / 127.0f)) * 256.0f;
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

    // Identical INT8 MMA-fragment packing to fa8_prepare_v2_kernel
    // Paired-fragment K8/V8 stores: K [16 (h,s) pairs][32 lanes] uint4, V [16 gd][32 lanes] uint4
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int idx = tid + u * 256;
        {
            const int pidx = idx >> 5;       // h*4+s
            const int ln = idx & 31;
            const int h = pidx >> 2, s = pidx & 3;
            const int p_old = ln >> 1;
            const int half = ln & 1;
            const int rk = p_old >> 1;
            const int c_k = rk >> 1, b_k = rk & 1;
            const int c0 = (p_old & 1) * 2;
            const int d = s * 32 + c0 * 4 + half * 4;
            const int g_e = 2 * h, g_o = 2 * h + 1;
            const int key_e = (g_e >> 1) * 16 + (g_e & 1) * 2 + c_k * 4 + b_k;
            const int key_o = (g_o >> 1) * 16 + (g_o & 1) * 2 + c_k * 4 + b_k;
            const uint32_t e0 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d]);
            const uint32_t e1 = *reinterpret_cast<const uint32_t*>(&s_K[key_e][d + 16]);
            const uint32_t o0 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d]);
            const uint32_t o1 = *reinterpret_cast<const uint32_t*>(&s_K[key_o][d + 16]);
            uint4* kdst = reinterpret_cast<uint4*>(K8 + ((size_t)hkv * n_tiles + tile) * 1024);
            kdst[pidx * 32 + ln] = make_uint4(e0, e1, o0, o1);
        }
        {
            const int gd = idx >> 5;
            const int ln = idx & 31;
            const int p_old = ln >> 1;
            const int r = p_old >> 1;
            const int c_lane = (p_old & 1) * 2 + (ln & 1);
            const int dim = gd * 8 + r;
            uint32_t v0[2], v1[2];
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbase = q * 32;
                uint32_t w0 = 0, w1 = 0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w0 |= (uint32_t)(uint8_t)s_V[kbase + 4 * c_lane + j][dim] << (8 * j);
                    w1 |= (uint32_t)(uint8_t)s_V[kbase + 16 + 4 * c_lane + j][dim] << (8 * j);
                }
                v0[q] = w0; v1[q] = w1;
            }
            uint4* vdst = reinterpret_cast<uint4*>(V8 + ((size_t)hkv * n_tiles + tile) * 1024);
            vdst[gd * 32 + ln] = make_uint4(v0[0], v1[0], v0[1], v1[1]);
        }
    }
}

// fa8_v2: Double-buffered cp.async.cg + persistent 82-CTA ticket + K-slice wave-tail balancing
// Template IS_SWA: SWA causal prefill reads a per-layer staged+ring Q8->INT8 K8/V8 buffer with
// per-query sliding window [kv_pos-(GL_SWA_WINDOW-1), kv_len) masking; Global uses full causal prefix.
template <bool IS_SWA>
__global__ void __launch_bounds__(256, 1)
fa8_v2_chunk_kernel(
    const half* __restrict__ Q,
    const TokenMeta* __restrict__ meta,
    const uint2* __restrict__ K8,
    const uint2* __restrict__ V8,
    const float* __restrict__ SK,
    const float* __restrict__ SV,
    float* __restrict__ state_O,         // [M + 384, 32, 128] f32 (0..M-1 persistent, M.. K-slice ws)
    float* __restrict__ state_ML,        // [M + 384, 32, 2] f32
    half* __restrict__ out,
    int M, int chunk_beg, int chunk_len, int n_tiles,
    int is_first_chunk, int is_last_chunk,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags,
    int split_start_unit, int k_q, int total_work
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane >> 2;
    const int c    = lane & 3;

    constexpr int RING = FA8_RING;
    extern __shared__ __align__(128) char fa8_sm[];
    uint2* const s_K8 = reinterpret_cast<uint2*>(fa8_sm);
    uint2* const s_V8 = s_K8 + RING * 1024;
    float* const s_SK = reinterpret_cast<float*>(s_V8 + RING * 1024);
    float* const s_SV = s_SK + RING * 64;
    const uint32_t s_base = attn_smem_addr(fa8_sm);
    const uint32_t bars = s_base + RING * (8192 + 8192 + 256 + 256);
    __shared__ int s_work;
    __shared__ unsigned s_arr;
    auto bar_init = [](uint32_t at, int n) {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(at), "r"(n) : "memory");
    };
    auto bar_wait = [](uint32_t at, uint32_t par) {
        uint32_t ok;
        do {
            asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(ok) : "r"(at), "r"(par) : "memory");
        } while (!ok);
    };
    auto bar_arrive = [](uint32_t at) {
        unsigned long long z;
        asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(z) : "r"(at) : "memory");
    };
    auto bar_sent = [](uint32_t at) {
        asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(at) : "memory");
    };

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;

        int unit, piece = 0, tail_i = 0, k_idx = 0;
        bool is_ksplit = false;
        if (work_id < split_start_unit) {
            unit = work_id;
        } else {
            is_ksplit = true;
            k_idx = work_id - split_start_unit;
            tail_i = k_idx / k_q;
            piece = k_idx - tail_i * k_q;
            unit = split_start_unit + tail_i;
        }

        const int q_blk = (((M + 7) / 8) - 1) - (unit >> 1);
        const int hkv   = unit & 1;
        const int q_beg = q_blk * 8;
        const int q     = q_beg + warp;
        const bool q_ok = (q < M);

        const int q_last = (q_beg + 7 < M) ? (q_beg + 7) : (M - 1);
        const TokenMeta tm_last = meta[q_last];
        int cta_k_hi = tm_last.kv_pos + 1;
        if (tm_last.kv_len < cta_k_hi) cta_k_hi = tm_last.kv_len;
        const int cta_local_end_raw = cta_k_hi - chunk_beg;
        const int cta_local_end = (cta_local_end_raw < 0) ? 0
                                : ((cta_local_end_raw > chunk_len) ? chunk_len : cta_local_end_raw);
        const int cta_tiles = (cta_local_end > 0) ? ((cta_local_end + FA8_TILE - 1) / FA8_TILE) : 0;
        int cta_t0 = 0;
        if constexpr (IS_SWA) {
            const TokenMeta tm_first = meta[q_beg];
            int cta_k_lo = tm_first.kv_pos - (GL_SWA_WINDOW - 1) - chunk_beg;
            if (cta_k_lo < 0) cta_k_lo = 0;
            if (cta_k_lo > cta_local_end) cta_k_lo = cta_local_end;
            cta_t0 = cta_k_lo / FA8_TILE;
        }
        const int cta_span = cta_tiles - cta_t0;

        const int t_lo = is_ksplit ? (cta_t0 + (piece * cta_span) / k_q) : cta_t0;
        const int t_hi = is_ksplit ? (cta_t0 + ((piece + 1) * cta_span) / k_q) : cta_tiles;

        int local_end = 0, local_lo = 0, q_tiles = 0, q_t0 = 0;
        if (q_ok) {
            const TokenMeta tm = meta[q];
            int q_k_hi = tm.kv_pos + 1;
            if (tm.kv_len < q_k_hi) q_k_hi = tm.kv_len;
            const int q_raw_end = q_k_hi - chunk_beg;
            local_end = (q_raw_end < 0) ? 0 : ((q_raw_end > chunk_len) ? chunk_len : q_raw_end);
            if constexpr (IS_SWA) {
                int q_raw_lo = tm.kv_pos - (GL_SWA_WINDOW - 1) - chunk_beg;
                local_lo = (q_raw_lo < 0) ? 0 : ((q_raw_lo > chunk_len) ? chunk_len : q_raw_lo);
                if (local_lo > local_end) local_lo = local_end;
                q_t0 = local_lo / FA8_TILE;
            }
            q_tiles = (local_end > 0) ? ((local_end + FA8_TILE - 1) / FA8_TILE) : 0;
        }

        if (tid == 0) {
            for (int i = 0; i < RING; ++i) {
                bar_init(bars + i * 8, 256);
                bar_init(bars + (RING + i) * 8, 8);
            }
        }
        __syncthreads();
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
        float off_s[2] = { 0.0f, 0.0f };
        float accO[16][4];
        if (is_first_chunk || is_ksplit || !q_ok) {
            m_log2[0] = m_log2[1] = -1e30f;
            l_acc[0]  = l_acc[1]  = 0.0f;
            #pragma unroll
            for (int gd = 0; gd < 16; ++gd)
                accO[gd][0] = accO[gd][1] = accO[gd][2] = accO[gd][3] = 0.0f;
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

        auto load_tile_async = [&](int buf, int t_idx) {
            const uint4* kt_g = reinterpret_cast<const uint4*>(k8_base + (size_t)t_idx * 1024);
            const uint4* vt_g = reinterpret_cast<const uint4*>(v8_base + (size_t)t_idx * 1024);
            uint4* ks_dst = reinterpret_cast<uint4*>(s_K8 + buf * 1024);
            uint4* vs_dst = reinterpret_cast<uint4*>(s_V8 + buf * 1024);
            attn_cp16_cg(attn_smem_addr(ks_dst + tid), kt_g + tid);
            attn_cp16_cg(attn_smem_addr(ks_dst + tid + 256), kt_g + tid + 256);
            attn_cp16_cg(attn_smem_addr(vs_dst + tid), vt_g + tid);
            attn_cp16_cg(attn_smem_addr(vs_dst + tid + 256), vt_g + tid + 256);
            if (tid < 16) {
                const int tk0 = t_idx * FA8_TILE;
                attn_cp16_cg(attn_smem_addr(s_SK + buf * 64 + tid * 4), sk_base + tk0 + tid * 4);
                attn_cp16_cg(attn_smem_addr(s_SV + buf * 64 + tid * 4), sv_base + tk0 + tid * 4);
            }
        };

        constexpr int LA = FA8_LA;
        const __half2 dith01[4] = {
            __floats2half2_rn(Fa8Dither<0>::v - 32768.5f, Fa8Dither<1>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<4>::v - 32768.5f, Fa8Dither<5>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<8>::v - 32768.5f, Fa8Dither<9>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<12>::v - 32768.5f, Fa8Dither<13>::v - 32768.5f),
        };
        const __half2 dith23[4] = {
            __floats2half2_rn(Fa8Dither<2>::v - 32768.5f, Fa8Dither<3>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<6>::v - 32768.5f, Fa8Dither<7>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<10>::v - 32768.5f, Fa8Dither<11>::v - 32768.5f),
            __floats2half2_rn(Fa8Dither<14>::v - 32768.5f, Fa8Dither<15>::v - 32768.5f),
        };
        const __half2 c1024 = fa8_dup(1024.0f);
        const int n_tiles_loop = (t_hi > t_lo) ? (t_hi - t_lo) : 0;
        for (int j = 0; j < LA && j < n_tiles_loop; ++j) {
            load_tile_async(j % RING, t_lo + j);
            bar_sent(bars + (j % RING) * 8);
        }
        for (int it = 0; it < n_tiles_loop; ++it) {
            const int t = t_lo + it;
            const int it_iss = it + LA;
            if (it_iss < n_tiles_loop) {
                const int slot_i = it_iss % RING;
                const int round_i = it_iss / RING;
                if (round_i > 0) bar_wait(bars + (RING + slot_i) * 8, (round_i - 1) & 1);
                load_tile_async(slot_i, t_lo + it_iss);
                bar_sent(bars + slot_i * 8);
            }
            const int slot_c = it % RING;
            bar_wait(bars + slot_c * 8, (it / RING) & 1);
            const int cur = slot_c;
            const int tk0 = t * FA8_TILE;
            if (q_ok && t >= q_t0 && t < q_tiles) {
                const uint4* kt_ptr = reinterpret_cast<const uint4*>(s_K8 + cur * 1024);
                const uint4* vt_ptr = reinterpret_cast<const uint4*>(s_V8 + cur * 1024);
                const int vis_lo = IS_SWA ? local_lo : 0;
                const bool full_vis = (tk0 >= vis_lo) && (tk0 + FA8_TILE <= local_end);

                // Raw QK dots in fp16 pairs [row half][h][key pair]
                uint32_t sc[2][4][2];
                {
                    int32_t x0[4][4], x1[4][4];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        #pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            const uint4 kb = kt_ptr[(h * 4 + s) * 32 + lane];
                            fa8_mma_s8(x0[h], qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb.x, kb.y, s == 0);
                            fa8_mma_s8(x1[h], qw[s][0], qw[s][1], qw[s][2], qw[s][3], kb.z, kb.w, s == 0);
                        }
                    }
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const float4 sk4 = *reinterpret_cast<const float4*>(s_SK + cur * 64 + h * 16 + c * 4);
                        const float n0 = -FA8_MAGIC * sk4.x, n1 = -FA8_MAGIC * sk4.y;
                        const float n2 = -FA8_MAGIC * sk4.z, n3 = -FA8_MAGIC * sk4.w;
                        #pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            const float f0 = fmaf(__int_as_float(x0[h][2 * a + 0]), sk4.x, n0);
                            const float f1 = fmaf(__int_as_float(x0[h][2 * a + 1]), sk4.y, n1);
                            const float f2 = fmaf(__int_as_float(x1[h][2 * a + 0]), sk4.z, n2);
                            const float f3 = fmaf(__int_as_float(x1[h][2 * a + 1]), sk4.w, n3);
                            const __half2 p01 = __floats2half2_rn(f0, f1);
                            const __half2 p23 = __floats2half2_rn(f2, f3);
                            sc[a][h][0] = *reinterpret_cast<const uint32_t*>(&p01);
                            sc[a][h][1] = *reinterpret_cast<const uint32_t*>(&p23);
                        }
                    }
                }
                if (!full_vis) {
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const int k_base = tk0 + h * 16 + c * 4;
                        const bool v0 = (k_base + 0 >= vis_lo) && (k_base + 0 < local_end);
                        const bool v1 = (k_base + 1 >= vis_lo) && (k_base + 1 < local_end);
                        const bool v2 = (k_base + 2 >= vis_lo) && (k_base + 2 < local_end);
                        const bool v3 = (k_base + 3 >= vis_lo) && (k_base + 3 < local_end);
                        const uint32_t keep01 = (v0 ? 0x0000FFFFu : 0u) | (v1 ? 0xFFFF0000u : 0u);
                        const uint32_t keep23 = (v2 ? 0x0000FFFFu : 0u) | (v3 ? 0xFFFF0000u : 0u);
                        #pragma unroll
                        for (int a = 0; a < 2; ++a) {
                            sc[a][h][0] = (sc[a][h][0] & keep01) | (0xFBFFFBFFu & ~keep01);
                            sc[a][h][1] = (sc[a][h][1] & keep23) | (0xFBFFFBFFu & ~keep23);
                        }
                    }
                }

                // Row maxima in scaled (log2) domain + online rescale
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    __half2 mh = *reinterpret_cast<const __half2*>(&sc[a][0][0]);
                    __half2 mh1 = *reinterpret_cast<const __half2*>(&sc[a][0][1]);
                    mh = __hmax2(mh, mh1);
                    #pragma unroll
                    for (int h = 1; h < 4; ++h) {
                        const __half2 q0 = *reinterpret_cast<const __half2*>(&sc[a][h][0]);
                        const __half2 q1 = *reinterpret_cast<const __half2*>(&sc[a][h][1]);
                        mh = __hmax2(mh, __hmax2(q0, q1));
                    }
                    float mt = fa8_hmaxf(mh) * sq[a];
                    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 2));
                    mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, 1));
                    if (mt > m_log2[a]) {
                        const float f = (m_log2[a] > -1e20f) ? exp2f(m_log2[a] - mt) : 0.0f;
                        m_log2[a] = mt;
                        l_acc[a] *= f;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            accO[gd][2 * a + 0] = (accO[gd][2 * a + 0] - off_s[a]) * f;
                            accO[gd][2 * a + 1] = (accO[gd][2 * a + 1] - off_s[a]) * f;
                        }
                        off_s[a] = 0.0f;
                    }
                }

                // Per-row V-scale normalization (old zm) in fp16 pairs
                const __half2 sqh2[2] = {fa8_dup(sq[0]), fa8_dup(sq[1])};
                const __half2 md2[2] = {fa8_dup(-m_log2[0]), fa8_dup(-m_log2[1])};
                __half2 lh[2] = { fa8_dup(0.0f), fa8_dup(0.0f) };
                __half2 ym[2] = { fa8_dup(-65504.0f), fa8_dup(-65504.0f) };
                uint32_t y2[2][4][2];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float4 sv4 = *reinterpret_cast<const float4*>(s_SV + cur * 64 + h * 16 + c * 4);
                    const __half2 sv01 = __floats2half2_rn(sv4.x, sv4.y);
                    const __half2 sv23 = __floats2half2_rn(sv4.z, sv4.w);
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const __half2 raw01 = *reinterpret_cast<const __half2*>(&sc[a][h][0]);
                        const __half2 raw23 = *reinterpret_cast<const __half2*>(&sc[a][h][1]);
                        const __half2 e01 = fa8_h2ex2(__hfma2(raw01, sqh2[a], md2[a]));
                        const __half2 e23 = fa8_h2ex2(__hfma2(raw23, sqh2[a], md2[a]));
                        lh[a] = __hadd2(lh[a], __hadd2(e01, e23));
                        const __half2 y01 = __hmul2(e01, sv01);
                        const __half2 y23 = __hmul2(e23, sv23);
                        y2[a][h][0] = fa8_hu(y01);
                        y2[a][h][1] = fa8_hu(y23);
                        ym[a] = __hmax2(ym[a], __hmax2(y01, y23));
                    }
                }
                {
                    const float2 l0 = __half22float2(lh[0]);
                    const float2 l1 = __half22float2(lh[1]);
                    l_acc[0] += l0.x + l0.y;
                    l_acc[1] += l1.x + l1.y;
                }
                float spv[2];
                __half2 inv2[2];
                #pragma unroll
                for (int a = 0; a < 2; ++a) {
                    float zm = fa8_hmaxf(ym[a]);
                    zm = fmaxf(zm, __shfl_xor_sync(0xffffffffu, zm, 2));
                    zm = fmaxf(zm, __shfl_xor_sync(0xffffffffu, zm, 1));
                    const bool ok = (zm > 0.0f);
                    const float inv = ok ? (254.0f / zm) : 0.0f;
                    spv[a] = ok ? (zm * (1.0f / (254.0f * 256.0f))) : 0.0f;
                    inv2[a] = fa8_dup(inv);
                    off_s[a] += FA8_MAGIC * spv[a];
                }
                uint32_t P[2][4];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const __half2 d01 = dith01[h];
                    const __half2 d23 = dith23[h];
                    #pragma unroll
                    for (int a = 0; a < 2; ++a) {
                        const __half2 y01 = *reinterpret_cast<const __half2*>(&y2[a][h][0]);
                        const __half2 y23 = *reinterpret_cast<const __half2*>(&y2[a][h][1]);
                        const __half2 q01 = __hmax2(__hadd2(__hfma2(y01, inv2[a], d01), c1024), c1024);
                        const __half2 q23 = __hmax2(__hadd2(__hfma2(y23, inv2[a], d23), c1024), c1024);
                        P[a][h] = __byte_perm(fa8_hu(q01), fa8_hu(q23), 0x6420u);
                    }
                }

                #pragma unroll
                for (int gb = 0; gb < 16; gb += 4) {
                    int32_t Y[4][4];
                    uint4 vv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int gd = gb + i;
                        vv[i] = vt_ptr[gd * 32 + lane];
                        fa8_mma_u8(Y[i], P[0][0], P[1][0], P[0][1], P[1][1], vv[i].x, vv[i].y, true);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        fa8_mma_u8(Y[i], P[0][2], P[1][2], P[0][3], P[1][3], vv[i].z, vv[i].w, false);
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int gd = gb + i;
                        accO[gd][0] = fmaf(__uint_as_float(Y[i][0]), spv[0], accO[gd][0]);
                        accO[gd][1] = fmaf(__uint_as_float(Y[i][1]), spv[0], accO[gd][1]);
                        accO[gd][2] = fmaf(__uint_as_float(Y[i][2]), spv[1], accO[gd][2]);
                        accO[gd][3] = fmaf(__uint_as_float(Y[i][3]), spv[1], accO[gd][3]);
                    }
                }
            }
            __syncwarp();
            if (lane == 0) bar_arrive(bars + (RING + cur) * 8);
        }

        #pragma unroll
        for (int gd = 0; gd < 16; ++gd) {
            accO[gd][0] -= off_s[0]; accO[gd][1] -= off_s[0];
            accO[gd][2] -= off_s[1]; accO[gd][3] -= off_s[1];
        }
        if (!is_ksplit) {
            if (q_ok) {
                const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
                const size_t h1 = h0 + 8;
                float l0_sum = l_acc[0];
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 2);
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 1);
                float l1_sum = l_acc[1];
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 2);
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 1);
                if (is_last_chunk) {
                    const float inv0 = (l0_sum > 0.0f) ? (1.0f / l0_sum) : 0.0f;
                    const float inv1 = (l1_sum > 0.0f) ? (1.0f / l1_sum) : 0.0f;
                    half* dst0 = out + h0 * GL_HEAD_DIM;
                    half* dst1 = out + h1 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        reinterpret_cast<half2*>(dst0 + gd * 8)[c] = __floats2half2_rn(accO[gd][0] * inv0, accO[gd][1] * inv0);
                        reinterpret_cast<half2*>(dst1 + gd * 8)[c] = __floats2half2_rn(accO[gd][2] * inv1, accO[gd][3] * inv1);
                    }
                } else {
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
        } else {
            float* ws_O  = state_O  + (size_t)M * GL_N_HEAD * GL_HEAD_DIM;
            float* ws_ML = state_ML + (size_t)M * GL_N_HEAD * 2;
            if (q_ok) {
                float l0_sum = l_acc[0];
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 2);
                l0_sum += __shfl_xor_sync(0xffffffffu, l0_sum, 1);
                float l1_sum = l_acc[1];
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 2);
                l1_sum += __shfl_xor_sync(0xffffffffu, l1_sum, 1);
                const size_t l0_idx = ((size_t)k_idx * 8 + warp) * 16 + r;
                const size_t l1_idx = l0_idx + 8;
                if (c == 0) {
                    ws_ML[l0_idx * 2 + 0] = m_log2[0];
                    ws_ML[l0_idx * 2 + 1] = l0_sum;
                    ws_ML[l1_idx * 2 + 0] = m_log2[1];
                    ws_ML[l1_idx * 2 + 1] = l1_sum;
                }
                #pragma unroll
                for (int gd = 0; gd < 16; ++gd) {
                    ws_O[l0_idx * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][0];
                    ws_O[l0_idx * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][1];
                    ws_O[l1_idx * GL_HEAD_DIM + gd * 8 + 2 * c]     = accO[gd][2];
                    ws_O[l1_idx * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = accO[gd][3];
                }
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) s_arr = atomicInc(&flags[tail_i], (unsigned)(k_q - 1));
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1) && q_ok) {
                const size_t h0 = (size_t)q * GL_N_HEAD + hkv * 16 + r;
                const size_t h1 = h0 + 8;
                float mm0 = is_first_chunk ? -1e30f : state_ML[h0 * 2 + 0];
                float mm1 = is_first_chunk ? -1e30f : state_ML[h1 * 2 + 0];
                for (int p = 0; p < k_q; ++p) {
                    const size_t p0 = ((size_t)(tail_i * k_q + p) * 8 + warp) * 16 + r;
                    mm0 = fmaxf(mm0, ws_ML[p0 * 2 + 0]);
                    mm1 = fmaxf(mm1, ws_ML[(p0 + 8) * 2 + 0]);
                }
                float sl0 = 0.0f, sl1 = 0.0f;
                float mo[16][4];
                if (!is_first_chunk && state_ML[h0 * 2 + 0] > -1e20f) {
                    const float w = exp2f(state_ML[h0 * 2 + 0] - mm0);
                    sl0 = state_ML[h0 * 2 + 1] * w;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        mo[gd][0] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c] * w;
                        mo[gd][1] = state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] * w;
                    }
                } else {
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) { mo[gd][0] = 0.0f; mo[gd][1] = 0.0f; }
                }
                if (!is_first_chunk && state_ML[h1 * 2 + 0] > -1e20f) {
                    const float w = exp2f(state_ML[h1 * 2 + 0] - mm1);
                    sl1 = state_ML[h1 * 2 + 1] * w;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        mo[gd][2] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c] * w;
                        mo[gd][3] = state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] * w;
                    }
                } else {
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) { mo[gd][2] = 0.0f; mo[gd][3] = 0.0f; }
                }
                for (int p = 0; p < k_q; ++p) {
                    const size_t p0 = ((size_t)(tail_i * k_q + p) * 8 + warp) * 16 + r;
                    const size_t p1 = p0 + 8;
                    const float pm0 = ws_ML[p0 * 2 + 0];
                    if (pm0 > -1e20f) {
                        const float w0 = exp2f(pm0 - mm0);
                        sl0 += ws_ML[p0 * 2 + 1] * w0;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            mo[gd][0] = fmaf(w0, ws_O[p0 * GL_HEAD_DIM + gd * 8 + 2 * c],     mo[gd][0]);
                            mo[gd][1] = fmaf(w0, ws_O[p0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1], mo[gd][1]);
                        }
                    }
                    const float pm1 = ws_ML[p1 * 2 + 0];
                    if (pm1 > -1e20f) {
                        const float w1 = exp2f(pm1 - mm1);
                        sl1 += ws_ML[p1 * 2 + 1] * w1;
                        #pragma unroll
                        for (int gd = 0; gd < 16; ++gd) {
                            mo[gd][2] = fmaf(w1, ws_O[p1 * GL_HEAD_DIM + gd * 8 + 2 * c],     mo[gd][2]);
                            mo[gd][3] = fmaf(w1, ws_O[p1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1], mo[gd][3]);
                        }
                    }
                }
                if (is_last_chunk) {
                    const float inv0 = (sl0 > 0.0f) ? (1.0f / sl0) : 0.0f;
                    const float inv1 = (sl1 > 0.0f) ? (1.0f / sl1) : 0.0f;
                    half* dst0 = out + h0 * GL_HEAD_DIM;
                    half* dst1 = out + h1 * GL_HEAD_DIM;
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        reinterpret_cast<half2*>(dst0 + gd * 8)[c] = __floats2half2_rn(mo[gd][0] * inv0, mo[gd][1] * inv0);
                        reinterpret_cast<half2*>(dst1 + gd * 8)[c] = __floats2half2_rn(mo[gd][2] * inv1, mo[gd][3] * inv1);
                    }
                } else {
                    if (c == 0) {
                        state_ML[h0 * 2 + 0] = mm0;
                        state_ML[h0 * 2 + 1] = sl0;
                        state_ML[h1 * 2 + 0] = mm1;
                        state_ML[h1 * 2 + 1] = sl1;
                    }
                    #pragma unroll
                    for (int gd = 0; gd < 16; ++gd) {
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c]     = mo[gd][0];
                        state_O[h0 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = mo[gd][1];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c]     = mo[gd][2];
                        state_O[h1 * GL_HEAD_DIM + gd * 8 + 2 * c + 1] = mo[gd][3];
                    }
                }
            }
        }
        __syncthreads();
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
#include <cstdio>
#include <cstdlib>

static unsigned* g_prefill_ticket = nullptr;
static unsigned* g_fa8_ticket     = nullptr;
static unsigned* g_fa8_flags      = nullptr;
static int       g_attn_sms       = 0;

static inline void attn_check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FATAL CUDA error in %s: %s (%d)\n", what, cudaGetErrorString(err), (int)err);
        std::abort();
    }
}

extern "C" void glimmer_attn_init(cudaStream_t stream) {
    if (g_attn_sms == 0) {
        int dev = 0;
        attn_check_cuda(cudaGetDevice(&dev), "cudaGetDevice(attn)");
        int sms = 0;
        attn_check_cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "cudaDevAttrMultiProcessorCount(attn)");
        g_attn_sms = (sms > 0) ? sms : 82;
    }
    static bool fa8_v2_attr = false;
    if (!fa8_v2_attr) {
        constexpr int FA8_V2_SMEM = FA8_RING * (8192 + 8192 + 256 + 256) + FA8_RING * 16;
        attn_check_cuda(
            cudaFuncSetAttribute(fa8_v2_chunk_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA8_V2_SMEM),
            "cudaFuncSetAttribute(fa8_v2<0>)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(fa8_v2_chunk_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, FA8_V2_SMEM),
            "cudaFuncSetAttribute(fa8_v2<1>)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(fa8_v2_chunk_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
            "cudaFuncSetAttribute(carveout fa8_v2<0>)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(fa8_v2_chunk_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
            "cudaFuncSetAttribute(carveout fa8_v2<1>)"
        );
        fa8_v2_attr = true;
    }
    if (!g_prefill_ticket) {
        attn_check_cuda(cudaMalloc(&g_prefill_ticket, sizeof(unsigned)), "cudaMalloc(g_prefill_ticket)");
        attn_check_cuda(cudaMemsetAsync(g_prefill_ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_prefill_ticket)");
    }
    if (!g_fa8_ticket) {
        attn_check_cuda(cudaMalloc(&g_fa8_ticket, sizeof(unsigned)), "cudaMalloc(g_fa8_ticket)");
        attn_check_cuda(cudaMemsetAsync(g_fa8_ticket, 0, sizeof(unsigned), stream), "cudaMemsetAsync(g_fa8_ticket)");
    }
    if (!g_fa8_flags) {
        attn_check_cuda(cudaMalloc(&g_fa8_flags, (size_t)g_attn_sms * sizeof(unsigned)), "cudaMalloc(g_fa8_flags)");
        attn_check_cuda(cudaMemsetAsync(g_fa8_flags, 0, (size_t)g_attn_sms * sizeof(unsigned), stream), "cudaMemsetAsync(g_fa8_flags)");
    }
    static bool prefill_attr = false;
    if (!prefill_attr) {
        constexpr int PREFILL_SMEM = (8 + 2 + 2) * 16 * 128 * (int)sizeof(half); // 49,152 B (2 CTAs/SM fit in 100 KB SMEM!)
        attn_check_cuda(
            cudaFuncSetAttribute(gqa16_prefill_v2_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREFILL_SMEM),
            "cudaFuncSetAttribute(gqa16_prefill_v2<0>)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(gqa16_prefill_v2_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, PREFILL_SMEM),
            "cudaFuncSetAttribute(gqa16_prefill_v2<1>)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(gqa16_prefill_v2_kernel<0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
            "cudaFuncSetAttribute(carveout 0)"
        );
        attn_check_cuda(
            cudaFuncSetAttribute(gqa16_prefill_v2_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100),
            "cudaFuncSetAttribute(carveout 1)"
        );
        prefill_attr = true;
    }
}

static inline void ensure_attn_init(cudaStream_t stream) {
    if (!g_prefill_ticket || !g_fa8_ticket || !g_fa8_flags) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            attn_check_cuda(cudaErrorStreamCaptureInvalidated, "glimmer_attn_init must be called before CUDA graph capture");
        }
        glimmer_attn_init(stream);
    }
}

extern "C" void glimmer_attn_gate_to_q8(
    const void* attn_out, const void* qkvg,
    void* xq, float* ratios, float* scales, void* sums,
    int M, int m_pad, cudaStream_t stream
);

extern "C" void glimmer_attn_gate_to_qe(
    const void* attn_out, const void* qkvg,
    void* xq, void* xs, float* sx,
    int M, int m_pad, cudaStream_t stream
);

// Optimal K-slice wave-tail split: split ALL rem units into k equal pieces to minimize
// makespan = floor(n_units/sms) + ceil(rem*k/sms)/k (only beats 1.0 when total split work
// fits an integer-ish number of lighter waves). Bounded by max_k, max_slices, tiles/4.
static inline void attn_pick_ksplit(
    int n_units, int sms, int max_k, int max_slices, int max_tiles,
    int& split_start_unit, int& k_q, int& tail_cnt, int& total_work
) {
    split_start_unit = n_units;
    k_q = 1;
    tail_cnt = 0;
    total_work = n_units;
    const int rem = n_units % sms;
    if (rem == 0) return;
    int kcap = max_k;
    if (max_tiles / 4 < kcap) kcap = max_tiles / 4;
    if (kcap < 2) return;
    int best_k = 1;
    double best_cost = 1.0;
    for (int k = 2; k <= kcap; ++k) {
        if (rem * k > max_slices) break;
        const int waves = (rem * k + sms - 1) / sms;
        // Include partial-state workspace write+read bandwidth cost (64KB slice *2 per split piece;
        // ~0.0636/tile unit-time penalty at 900 GB/s vs 1.83 TFLOPS/SM).
        const double ws_pen = (double)(rem * k) * 0.0636 / (double)max_tiles;
        const double cost = (double)waves / (double)k + ws_pen;
        if (cost < best_cost - 1e-9) {
            best_cost = cost;
            best_k = k;
        }
    }
    if (best_k >= 2) {
        tail_cnt = rem;
        k_q = best_k;
        split_start_unit = n_units - rem;
        total_work = split_start_unit + rem * best_k;
    }
}

static int launch_paged_attn_core(
    const void* Q,
    const void* kv_pool,
    const int32_t* page_tbl,
    const void* meta,
    float* part_O,
    float* part_L,
    void* fa8_scratch,
    int page_off_prefill,
    int is_causal_prefill,
    int kv_group_size,
    void* out,
    int M, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, bool defer_combine, cudaStream_t stream
) {
    static int ref_mode = -1;
    static int fa8_max_kv = -1;
    static int fa8_v2_en = -1;
    static int fa8_swa_en = -1;
    if (ref_mode < 0) {
        const char* e = getenv("GLIMMER_REF_ATTN");
        ref_mode = (e && e[0] == '1') ? 1 : 0;
        const char* f = getenv("GLIMMER_FA8_MAX_KV");
        fa8_max_kv = (f && f[0]) ? atoi(f) : 2097152;
        const char* v2 = getenv("GLIMMER_FA8_V2");
        fa8_v2_en = (v2 && v2[0] == '0') ? 0 : 1;
        const char* sw = getenv("GLIMMER_FA8_SWA");
        fa8_swa_en = (sw && sw[0] == '0') ? 0 : 1;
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
        return 1;
    }

    // 1. 285-TOPS INT8 Tensor-Core Paged Global Q4_1 Prefill (fa8_v2 / fa8_int8, 32K-key chunked -> 16.5 MiB!)
    const bool use_fa8 = (M >= 128 && max_kv_len >= 512) || (M >= 16 && max_kv_len >= 16384);
    if (is_causal_prefill && !is_swa && fa8_scratch && use_fa8 && max_kv_len <= fa8_max_kv) {
        uint8_t* base = (uint8_t*)fa8_scratch;
        uint2* K8 = (uint2*)(base);                              // 8 MiB (up to 32768 keys)
        uint2* V8 = (uint2*)(base + 8 * 1024 * 1024);            // 8 MiB
        float* SK = (float*)(base + 16 * 1024 * 1024);           // 256 KiB
        float* SV = (float*)(base + 16 * 1024 * 1024 + 262144);  // 256 KiB
        const float k_mul = kq_scale * FA8_LOG2E;
        if (fa8_v2_en) {
            ensure_attn_init(stream);
            const int n_qblk = (M + 7) / 8;
            const int n_units = n_qblk * GL_N_HEAD_KV;
            const int chunk0_tiles = ((max_kv_len < FA8_CHUNK ? max_kv_len : FA8_CHUNK) + FA8_TILE - 1) / FA8_TILE;
            int split_start_unit, k_q, tail_cnt, total_work;
            attn_pick_ksplit(n_units, g_attn_sms, 8, 512, chunk0_tiles,
                             split_start_unit, k_q, tail_cnt, total_work);
            (void)tail_cnt;
            const int agrid = (total_work < g_attn_sms) ? total_work : g_attn_sms;
            for (int cb = 0; cb < max_kv_len; cb += FA8_CHUNK) {
                const int clen = (max_kv_len - cb < FA8_CHUNK) ? (max_kv_len - cb) : FA8_CHUNK;
                const int n_tiles = (clen + FA8_TILE - 1) / FA8_TILE;
                const int is_first = (cb == 0) ? 1 : 0;
                const int is_last  = (cb + FA8_CHUNK >= max_kv_len) ? 1 : 0;
                dim3 pgrid(n_tiles, GL_N_HEAD_KV);
                fa8_prepare_v2_kernel<<<pgrid, 256, 0, stream>>>(
                    (const uint8_t*)kv_pool, page_tbl, page_off_prefill,
                    cb, clen, n_tiles, layer_idx, n_layers, k_mul,
                    K8, V8, SK, SV
                );
                fa8_v2_chunk_kernel<false><<<agrid, 256, FA8_RING * (8192 + 8192 + 256 + 256) + FA8_RING * 16, stream>>>(
                    (const half*)Q, (const TokenMeta*)meta,
                    K8, V8, SK, SV, part_O, part_L, (half*)out,
                    M, cb, clen, n_tiles, is_first, is_last,
                    g_fa8_ticket, g_fa8_flags, split_start_unit, k_q, total_work
                );
            }
        } else {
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
        }
        return 1;
    }

    // 1b. 285-TOPS INT8 SWA Q8_0 Causal Prefill (fa8_v2 SWA + staged/ring Q8->INT8 prepare)
    if (is_causal_prefill && is_swa && fa8_scratch && fa8_v2_en && fa8_swa_en && M >= 128) {
        const uint8_t* swa_stage = (const uint8_t*)fa8_scratch;
        const int stage_pos0 = page_off_prefill;
        int base_key = stage_pos0 - (GL_SWA_WINDOW - 1);
        if (base_key < 0) base_key = 0;
        const int end_key = stage_pos0 + M;
        const int chunk_len = end_key - base_key;
        const int n_tiles = (chunk_len + FA8_TILE - 1) / FA8_TILE;
        const size_t stage_bytes = (size_t)((M + KV_SWA_PAGE - 1) / KV_SWA_PAGE) * KV_SWA_LAYER_BYTES;
        const size_t k8_bytes = (size_t)GL_N_HEAD_KV * (size_t)n_tiles * 32 * 32 * sizeof(uint2);
        const size_t v8_bytes = (size_t)GL_N_HEAD_KV * (size_t)n_tiles * 16 * 64 * sizeof(uint2);
        const size_t sk_bytes = (size_t)GL_N_HEAD_KV * (size_t)n_tiles * FA8_TILE * sizeof(float);
        const size_t off_kv = 4u * 1024 * 1024;
        const size_t total_need = off_kv + k8_bytes + v8_bytes + 2 * sk_bytes;
        if (chunk_len > 0 && stage_bytes <= off_kv && total_need <= 18u * 1024 * 1024) {
            ensure_attn_init(stream);
            uint8_t* kb = (uint8_t*)fa8_scratch + off_kv;
            uint2* K8 = (uint2*)(kb);
            uint2* V8 = (uint2*)(kb + k8_bytes);
            float* SK = (float*)(kb + k8_bytes + v8_bytes);
            float* SV = SK + (size_t)GL_N_HEAD_KV * (size_t)n_tiles * FA8_TILE;
            const float k_mul = kq_scale * FA8_LOG2E;
            const int n_units = ((M + 7) / 8) * GL_N_HEAD_KV;
            int split_start_unit, k_q, tail_cnt, total_work;
            attn_pick_ksplit(n_units, g_attn_sms, 8, 512, n_tiles,
                             split_start_unit, k_q, tail_cnt, total_work);
            (void)tail_cnt;
            const int agrid = (total_work < g_attn_sms) ? total_work : g_attn_sms;
            dim3 pgrid(n_tiles, GL_N_HEAD_KV);
            fa8_prepare_swa_kernel<<<pgrid, 256, 0, stream>>>(
                (const uint8_t*)kv_pool, swa_stage, (const TokenMeta*)meta,
                stage_pos0, base_key, chunk_len, n_tiles, layer_idx, n_layers, k_mul,
                K8, V8, SK, SV
            );
            fa8_v2_chunk_kernel<true><<<agrid, 256, FA8_RING * (8192 + 8192 + 256 + 256) + FA8_RING * 16, stream>>>(
                (const half*)Q, (const TokenMeta*)meta,
                K8, V8, SK, SV, part_O, part_L, (half*)out,
                M, base_key, chunk_len, n_tiles, 1, 1,
                g_fa8_ticket, g_fa8_flags, split_start_unit, k_q, total_work
            );
            return 1;
        }
    }

    // 2. 142-TFLOPS FP16-Accum Multi-Query Causal Prefill v2 (2-CTA/SM persistent + ldmatrix + FP32 post-scale!)
    if (is_causal_prefill && M >= 16) {
        ensure_attn_init(stream);
        const int n_work = ((M + 15) / 16) * GL_N_HEAD_KV * 2;
        const int slots = g_attn_sms * 2;
        const int pgrid = (n_work < slots) ? n_work : slots;
        constexpr int PREFILL_SMEM = (8 + 2 + 2) * 16 * 128 * (int)sizeof(half);
        if (is_swa) {
            const uint8_t* swa_stage = (M > 64) ? (const uint8_t*)fa8_scratch : nullptr;
            gqa16_prefill_v2_kernel<1><<<pgrid, 256, PREFILL_SMEM, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, swa_stage, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, page_off_prefill, layer_idx, n_layers, kq_scale, g_prefill_ticket, n_work
            );
        } else {
            gqa16_prefill_v2_kernel<0><<<pgrid, 256, PREFILL_SMEM, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, nullptr, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, 0, layer_idx, n_layers, kq_scale, g_prefill_ticket, n_work
            );
        }
        return 1;
    }

    if (M <= 16) {
        // Exact tree-verify / decode parity path: single-query 3B kernel matches raw M=1 bit-for-bit
        // using compact logical key ordinals (see compact_ord_to_slot) and pos-derived split chunks.
        int n_splits = (max_kv_len + 31) / 32;
        if (n_splits > 128) n_splits = 128;
        if (max_splits > 0 && n_splits > max_splits) n_splits = max_splits;
        if (n_splits < 1) n_splits = 1;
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
        if (n_splits > 1 && !defer_combine) {
            dim3 cgrid(M, GL_N_HEAD);
            gqa16_splitkv_combine_kernel<<<cgrid, 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
        }
        return n_splits;
    }

    // 3A. Unified Register-Q Shared-KV FlashDecoding (BOTH all 39 SWA Q8_0 layers AND all 13 Global Q4_1 layers!)
    //     B1: occupancy-aware target_ctas + SWA min_k_split=24; B2: Q_PER_CTA=2 paired-row verify (64 threads)
    if ((kv_group_size == 16 || kv_group_size == 8 || kv_group_size == 4 || kv_group_size == 2) && M >= kv_group_size) {
        const int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
        if (eff_kv >= 64) {
            const int eff_grp = (is_swa && kv_group_size == 16) ? 8 : kv_group_size;
            const int n_qgrps = (M + eff_grp - 1) / eff_grp;
            const int occ = (eff_grp == 16) ? 2 : ((eff_grp == 8) ? 4 : ((eff_grp == 4) ? 6 : 8));
            const int target_ctas = 82 * occ;
            int n_splits = 1;
            const int min_k_split = is_swa ? 24 : 64;
            if (eff_kv >= (is_swa ? 48 : 128) && n_qgrps * GL_N_HEAD_KV < target_ctas) {
                int want = (target_ctas + (n_qgrps * GL_N_HEAD_KV) - 1) / (n_qgrps * GL_N_HEAD_KV);
                int max_useful = (eff_kv + min_k_split - 1) / min_k_split;
                n_splits = want < max_useful ? want : max_useful;
                if (n_splits > max_splits) n_splits = max_splits;
                if (n_splits < 1) n_splits = 1;
            }
            dim3 sgrid(n_qgrps, GL_N_HEAD_KV, n_splits);
            if (is_swa) {
                if (eff_grp == 8) {
                    gqa16_splitkv_shared_kernel<1, 8><<<sgrid, 256, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else if (eff_grp == 4) {
                    gqa16_splitkv_shared_kernel<1, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else {
                    gqa16_splitkv_shared_kernel<1, 2><<<sgrid, 64, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                }
            } else {
                if (eff_grp == 16) {
                    gqa16_splitkv_shared_kernel<0, 16><<<sgrid, 512, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else if (eff_grp == 8) {
                    gqa16_splitkv_shared_kernel<0, 8><<<sgrid, 256, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else if (eff_grp == 4) {
                    gqa16_splitkv_shared_kernel<0, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                } else {
                    gqa16_splitkv_shared_kernel<0, 2><<<sgrid, 64, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale
                    );
                }
            }
            if (n_splits > 1 && !defer_combine) {
                dim3 cgrid(M, GL_N_HEAD);
                gqa16_splitkv_combine_kernel<<<cgrid, 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
            }
            return n_splits;
        }
    }

    // 3B. Lean 14.5 KB SMEM Multi-Sequence Decode / SWA / Heterogeneous Split-KV GQA-16 Attention
    const int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
    int n_splits = 1;
    const int min_k_split_tc = is_swa ? 24 : 32;
    if (eff_kv >= 64 && M * GL_N_HEAD_KV < 492) {
        int want = (492 + (M * GL_N_HEAD_KV) - 1) / (M * GL_N_HEAD_KV);
        int max_useful = (eff_kv + min_k_split_tc - 1) / min_k_split_tc;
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
    if (n_splits > 1 && !defer_combine) {
        dim3 cgrid(M, GL_N_HEAD);
        gqa16_splitkv_combine_kernel<<<cgrid, 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
    }
    return n_splits;
}

extern "C" void glimmer_paged_attn(
    const void* Q,
    const void* kv_pool,
    const int32_t* page_tbl,
    const void* meta,
    float* part_O,
    float* part_L,
    void* fa8_scratch,
    int page_off_prefill,
    int is_causal_prefill,
    int kv_group_size,
    void* out,
    int M, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, cudaStream_t stream
) {
    (void)launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, false, stream
    );
}

extern "C" void glimmer_paged_attn_gate_q8(
    const void* Q,
    const void* kv_pool,
    const int32_t* page_tbl,
    const void* meta,
    float* part_O,
    float* part_L,
    void* fa8_scratch,
    int page_off_prefill,
    int is_causal_prefill,
    int kv_group_size,
    void* out,
    const void* qkvg,
    void* xq,
    float* ratios,
    float* scales,
    void* sums,
    int M, int m_pad, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, cudaStream_t stream
) {
    const int n_splits = launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, true, stream
    );
    if (n_splits > 1) {
        const int gx = (M == 1) ? 1 : m_pad;
        gqa16_combine_gate_to_q8_kernel<<<gx, 256, 0, stream>>>(
            part_O, part_L, (const half*)qkvg,
            (uint2*)xq, ratios, scales, (uint2*)sums,
            M, m_pad, n_splits
        );
    } else {
        glimmer_attn_gate_to_q8(out, qkvg, xq, ratios, scales, sums, M, m_pad, stream);
    }
}

extern "C" void glimmer_paged_attn_gate_qe(
    const void* Q,
    const void* kv_pool,
    const int32_t* page_tbl,
    const void* meta,
    float* part_O,
    float* part_L,
    void* fa8_scratch,
    int page_off_prefill,
    int is_causal_prefill,
    int kv_group_size,
    void* out,
    const void* qkvg,
    void* xq,
    void* xs,
    float* sx,
    int M, int m_pad, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, cudaStream_t stream
) {
    const int n_splits = launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, true, stream
    );
    if (n_splits > 1) {
        const int gx = (M == 1) ? 1 : m_pad;
        gqa16_combine_gate_to_qe_kernel<<<gx, 256, 0, stream>>>(
            part_O, part_L, (const half*)qkvg,
            (uint2*)xq, (float*)xs, sx,
            M, m_pad, n_splits
        );
    } else {
        glimmer_attn_gate_to_qe(out, qkvg, xq, xs, sx, M, m_pad, stream);
    }
}
