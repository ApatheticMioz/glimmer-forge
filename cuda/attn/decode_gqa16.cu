#include "common.cuh"

// GQA-16 FP16-accum kernels: split-KV tensor-core decode and the multi-query
// prefill fallback (both moved verbatim from cuda/glimmer_attn.cu).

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
    unsigned* __restrict__ ticket, int n_work, int swa_q4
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
            uint4 fk = load_kv8_to_u4<IS_SWA>(k_lo, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, false, swa_q4);
            uint4 fv = load_kv8_to_u4<IS_SWA>(k_lo, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, true, swa_q4);
            *reinterpret_cast<uint4*>(&s_K[0][ki][swiz_c16]) = fk;
            *reinterpret_cast<uint4*>(&s_V[0][ki][swiz_c16]) = fv;
            __syncthreads();
        }

        for (int kb = k_lo; kb < k_hi; kb += 16) {
            uint4 nk_reg = make_uint4(0, 0, 0, 0), nv_reg = make_uint4(0, 0, 0, 0);
            if (kb + 16 < k_hi) {
                nk_reg = load_kv8_to_u4<IS_SWA>(kb + 16, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, false, swa_q4);
                nv_reg = load_kv8_to_u4<IS_SWA>(kb + 16, k_hi, ki, c16, page_off, swa_slot, stage_pos0, layer_idx, n_layers, hkv, kv_pool, swa_stage, page_tbl, true, swa_q4);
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
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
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
    if (tm.swa_slot < 0 || tm.page_off < 0 || tm.kv_len <= 0) {
        if (n_splits == 1) {
            half* od = out_direct + ((size_t)t * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
            for (int i = tid; i < 16 * GL_HEAD_DIM; i += 128) od[i] = __float2half(0.0f);
        } else if (tid < 16) {
            part_L[((size_t)t * n_splits + split) * GL_N_HEAD + hkv * 16 + tid] = -1e30f;
        }
        return;
    }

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
                if (swa_q4) {
                    const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_Q4_1_LAYER_BYTES
                                    + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
                    const uint8_t* kqs = kv_pool + hb + off * 64;
                    const half2*   kdm = (const half2*)(kv_pool + hb + KV_SWA_Q4_1_QS_BYTES) + off * 4;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float2 dmf = __half22float2(kdm[g]);
                        const uint8_t b = kqs[g * 16 + (lane & 15)];
                        const int q = (lane < 16) ? (b & 0x0F) : (b >> 4);
                        s_KV[warp][ki][g * 32 + lane] = __float2half(fmaf(dmf.x, (float)q, dmf.y));
                    }
                } else {
                const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                                + (size_t)hkv * KV_SWA_HEAD_BYTES;
                const int8_t* kqs = (const int8_t*)(kv_pool + hb) + off * 128;
                const half*   kd  = (const half*)(kv_pool + hb + 16384) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float sc = __half2float(kd[g]);
                    s_KV[warp][ki][g * 32 + lane] = __float2half((float)kqs[g * 32 + lane] * sc);
                }
                }
            } else {
                const int k = slot;
                const int lp = k / KV_GLOBAL_PAGE;
                const int off = k % KV_GLOBAL_PAGE;
                const int pp = page_tbl[tm.page_off + lp];
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                + global_kv_tile_off(off);
                const int tk = off & 63;
                const uint8_t* kqs = kv_pool + hb + KV_GLOBAL_T_KQS_OFF + tk * 64;
                const uint4    kr4 = reinterpret_cast<const uint4*>(kv_pool + hb + KV_GLOBAL_T_KDM_OFF)[tk];
                const float    ks_256 = global_kv_rec_scale_u4(kr4) * (1.0f / 256.0f);
                const uint32_t kr[4] = { kr4.x, kr4.y, kr4.z, kr4.w };
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 dmf = global_kv_decode_dm(kr[g], ks_256);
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
                if (swa_q4) {
                    const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_Q4_1_LAYER_BYTES
                                    + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
                    const uint8_t* vqs = kv_pool + hb + KV_SWA_Q4_1_PLANE_BYTES + off * 64;
                    const half2*   vdm = (const half2*)(kv_pool + hb + KV_SWA_Q4_1_PLANE_BYTES + KV_SWA_Q4_1_QS_BYTES) + off * 4;
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const float2 dmf = __half22float2(vdm[g]);
                        const uint8_t b = vqs[g * 16 + (lane & 15)];
                        const int q = (lane < 16) ? (b & 0x0F) : (b >> 4);
                        s_KV[warp][ki][g * 32 + lane] = __float2half(fmaf(dmf.x, (float)q, dmf.y));
                    }
                } else {
                const size_t hb = ((size_t)(tm.swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                                + (size_t)hkv * KV_SWA_HEAD_BYTES;
                const int8_t* vqs = (const int8_t*)(kv_pool + hb + 8192) + off * 128;
                const half*   vd  = (const half*)(kv_pool + hb + 16384 + 512) + off * 4;
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    float sc = __half2float(vd[g]);
                    s_KV[warp][ki][g * 32 + lane] = __float2half((float)vqs[g * 32 + lane] * sc);
                }
                }
            } else {
                const int k = slot;
                const int lp = k / KV_GLOBAL_PAGE;
                const int off = k % KV_GLOBAL_PAGE;
                const int pp = page_tbl[tm.page_off + lp];
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                + global_kv_tile_off(off);
                const int tk = off & 63;
                const uint8_t* vqs = kv_pool + hb + KV_GLOBAL_T_VQS_OFF + tk * 64;
                const uint4    vr4 = reinterpret_cast<const uint4*>(kv_pool + hb + KV_GLOBAL_T_VDM_OFF)[tk];
                const float    vs_256 = global_kv_rec_scale_u4(vr4) * (1.0f / 256.0f);
                const uint32_t vr[4] = { vr4.x, vr4.y, vr4.z, vr4.w };
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const float2 dmf = global_kv_decode_dm(vr[g], vs_256);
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

// Explicit instantiations of the template specializations launched from
// dispatch.cu (which sees only the declarations in common.cuh).
template __global__ void
gqa16_prefill_v2_kernel<0>(
    const half* __restrict__ Q,          // [M, 32, 128]
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,  // [M]
    half* __restrict__ out,              // [M, 32, 128]
    int M, int stage_pos0, int layer_idx, int n_layers, float kq_scale,
    unsigned* __restrict__ ticket, int n_work, int swa_q4
);

template __global__ void
gqa16_prefill_v2_kernel<1>(
    const half* __restrict__ Q,          // [M, 32, 128]
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,  // [M]
    half* __restrict__ out,              // [M, 32, 128]
    int M, int stage_pos0, int layer_idx, int n_layers, float kq_scale,
    unsigned* __restrict__ ticket, int n_work, int swa_q4
);

template __global__ void
gqa16_splitkv_tc_kernel<0>(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
);

template __global__ void
gqa16_splitkv_tc_kernel<1>(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
);
