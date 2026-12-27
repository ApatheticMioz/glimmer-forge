#include "common.cuh"

// Shared-KV multi-query split-KV kernel (Q_PER_CTA in {2,4,8,16}), moved
// verbatim from cuda/glimmer_attn.cu.

// ============================================================================
// 2A-FAST. Unified Register-Q Shared-KV Multi-Query FlashDecoding (SWA Q8_0 & Global Q4_1!)
//          - ZERO s_Q in SMEM (each warp caches its 16x128 Q tile in 32 registers -> 17.4 KB ping-pong SMEM!)
//          - Q_PER_CTA in {4, 8, 16}: loads 16 keys of K+V ONCE for up to 16 tree/burst queries!
//            * All 39 SWA-2048 layers: 16x less SWA Q8_0 bandwidth (-13 ms/step at ctx >= 2K!)
//            * All 13 Global layers:   16x less Global Q4_1 bandwidth (2x vs Q=8, 2x occupancy!)
//          - Full K=16 FP16-accum PV MMA flushed to FP32 accO (4x higher sm_86 PV throughput!)
// ============================================================================
// 2-stage ping-pong load helper: dequantize 16 keys for tile `kb` into
// `s_K[buf]` / `s_V[buf]` (17.4 KB for both buffers). `ring_kb` /
// `cur_lp, pp0, pp1` are the page/ring state for `kb` itself (already
// advanced by the caller for a prefetch), so the caller can prefetch
// into `buf ^ 1` while compute reads `buf`. Dequant math & page
// lookups are identical to the original single-buffered load.
template <int IS_SWA, int Q_PER_CTA>
__device__ __forceinline__ void load_shared_kv_tile(
    int kb, int buf, int s_end,
    [[maybe_unused]] int ring_kb, [[maybe_unused]] int cur_lp,
    [[maybe_unused]] int pp0, [[maybe_unused]] int pp1,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int grp_kv_id, int hkv, int layer_idx, int n_layers, int swa_q4,
    int warp, int lane,
    half (*s_K)[16][136], half (*s_V)[16][136])
{
    constexpr int KEYS_PER_WARP = 16 / Q_PER_CTA; // 8 for Q=2, 4 for Q=4, 2 for Q=8, 1 for Q=16
    constexpr int SWA_RING_LEN = 33 * KV_SWA_PAGE;
    const int is_v = lane >> 4;   // 0 = K (lanes 0..15), 1 = V (lanes 16..31)
    const int w_idx = lane & 15;  // 0..15
    const int g_u = w_idx >> 2;   // 0..3 group
    // Cooperative coalesced simultaneous K+V load for 16 keys!
    #pragma unroll 1
    for (int kl = 0; kl < KEYS_PER_WARP; ++kl) {
        const int ki = warp * KEYS_PER_WARP + kl;
        const int k  = kb + ki;
        half* dst = is_v ? &s_V[buf][ki][0] : &s_K[buf][ki][0];
        if (k < s_end) {
            if constexpr (IS_SWA == 1) {
                int ring_pos = ring_kb + ki;
                if (ring_pos >= SWA_RING_LEN) ring_pos -= SWA_RING_LEN;
                const int p   = ring_pos >> 6;
                const int off = ring_pos & 63;
                if (swa_q4) {
                    // Q4_1 decode, mirroring the global Q4_1 branch below.
                    const uint8_t* pbase = kv_pool
                        + ((size_t)(grp_kv_id * 33 + p) * n_layers + layer_idx) * KV_SWA_Q4_1_LAYER_BYTES
                        + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
                    const uint32_t* qptr = reinterpret_cast<const uint32_t*>(
                        pbase + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0) + off * 64);
                    const half2* dmptr = reinterpret_cast<const half2*>(
                        pbase + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0) + KV_SWA_Q4_1_QS_BYTES) + off * 4;
                    const uint32_t word = qptr[w_idx];
                    const float2 dmf = __half22float2(dmptr[g_u]);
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
                } else {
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
                }
            } else {
                const int lp  = k >> 7;
                const int off = k & 127;
                const int pp  = (lp == cur_lp) ? pp0 : pp1;
                const size_t hb = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                                + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                                + global_kv_tile_off(off);
                const int tk = off & 63;
                const uint32_t* qptr = reinterpret_cast<const uint32_t*>(kv_pool + hb + (is_v ? KV_GLOBAL_T_VQS_OFF : KV_GLOBAL_T_KQS_OFF) + tk * 64);
                const uint4    r4    = reinterpret_cast<const uint4*>(kv_pool + hb + (is_v ? KV_GLOBAL_T_VDM_OFF : KV_GLOBAL_T_KDM_OFF))[tk];
                const uint32_t rg    = (g_u == 0) ? r4.x : (g_u == 1) ? r4.y : (g_u == 2) ? r4.z : r4.w;
                const uint32_t word  = qptr[w_idx];
                const float2   dmf   = global_kv_decode_dm(rg, global_kv_rec_scale_u4(r4) * (1.0f / 256.0f));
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
}

template <int IS_SWA, int Q_PER_CTA, bool VAR_GRP>
__global__ void __launch_bounds__(Q_PER_CTA * 32, (Q_PER_CTA == 16) ? 1 : (16 / Q_PER_CTA))
gqa16_splitkv_shared_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
) {
    const int hkv   = blockIdx.y;
    const int split = blockIdx.z;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;   // 0 .. Q_PER_CTA-1 -> owns query q_beg + warp!
    const int lane  = tid & 31;
    const int r     = lane >> 2;
    const int c     = lane & 3;
    int q_beg = blockIdx.x * Q_PER_CTA;
    int q_cnt = (M - q_beg < Q_PER_CTA) ? (M - q_beg) : Q_PER_CTA;
    if constexpr (VAR_GRP) {
        if (blockIdx.x == 0) {
            for (int di = 0; di < M; ++di) {
                const TokenMeta td = meta[di];
                if (td.swa_slot < 0 || td.page_off < 0 || td.kv_len <= 0) {
                    if (n_splits == 1) {
                        half* od = out_direct + ((size_t)di * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
                        for (int x = tid; x < 16 * GL_HEAD_DIM; x += Q_PER_CTA * 32) od[x] = __float2half(0.0f);
                    } else if (tid < 16) {
                        part_L[((size_t)di * n_splits + split) * GL_N_HEAD + hkv * 16 + tid] = -1e30f;
                    }
                }
            }
        }
        __shared__ int s_grp[2];
        if (tid == 0) {
            int g = 0, i = 0, fb = -1, fc = 0;
            while (i < M) {
                const TokenMeta tm = meta[i];
                if (tm.swa_slot < 0 || tm.page_off < 0 || tm.kv_len <= 0) { ++i; continue; }
                const int s0 = tm.swa_slot;
                int j = i + 1;
                while (j < M && (j - i) < Q_PER_CTA) {
                    const TokenMeta tj = meta[j];
                    if (tj.swa_slot != s0 || tj.page_off < 0 || tj.kv_len <= 0) break;
                    ++j;
                }
                if (g == (int)blockIdx.x) { fb = i; fc = j - i; break; }
                ++g;
                i = j;
            }
            s_grp[0] = fb;
            s_grp[1] = fc;
        }
        __syncthreads();
        q_beg = s_grp[0];
        q_cnt = s_grp[1];
        if (q_beg < 0) return;
    } else {
        if (q_beg >= M) return;
    }

    const int q_idx = q_beg + warp;
    bool q_valid = (warp < q_cnt);
    __shared__ TokenMeta s_tm[Q_PER_CTA];
    if (q_valid) {
        const TokenMeta tmw = meta[q_idx];
        const bool is_dummy = (tmw.swa_slot < 0 || tmw.page_off < 0 || tmw.kv_len <= 0);
        if (is_dummy) {
            q_valid = false;
            if (n_splits == 1) {
                half* od = out_direct + ((size_t)q_idx * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
                for (int x = lane; x < 16 * GL_HEAD_DIM; x += 32) od[x] = __float2half(0.0f);
            } else if (lane < 16) {
                part_L[((size_t)q_idx * n_splits + split) * GL_N_HEAD + hkv * 16 + lane] = -1e30f;
            }
        } else if (lane == 0) {
            s_tm[warp] = tmw;
        }
    }
    int grp_kv_id = -1;
    int k_lo = 0;
    int k_hi = 0;
    {
        int min_ref = 0x7fffffff;
        for (int qi = 0; qi < q_cnt; ++qi) {
            const TokenMeta tmq = meta[q_beg + qi];
            if (tmq.swa_slot < 0 || tmq.page_off < 0 || tmq.kv_len <= 0) continue;
            if (grp_kv_id < 0) grp_kv_id = IS_SWA ? tmq.swa_slot : tmq.page_off;
            int kh = (tmq.tree_base_kv >= 0) ? tmq.kv_len : (tmq.kv_pos + 1);
            if (tmq.kv_len < kh) kh = tmq.kv_len;
            if (kh > k_hi) k_hi = kh;
            if constexpr (IS_SWA == 1) {
                const int ref = (tmq.tree_base_kv >= 0) ? tmq.pos : tmq.kv_pos;
                if (ref < min_ref) min_ref = ref;
            }
        }
        if (grp_kv_id < 0) return;
        if constexpr (IS_SWA == 1) {
            const int slo = min_ref - GL_SWA_WINDOW + 1;
            k_lo = (slo > 0) ? slo : 0;
        }
    }
    const int total_k = (k_hi > k_lo) ? (k_hi - k_lo) : 0;
    const int k_per_split = (total_k + n_splits - 1) / n_splits;
    const int s_beg = k_lo + split * k_per_split;
    const int s_end = (s_beg + k_per_split < k_hi) ? (s_beg + k_per_split) : k_hi;

    // 2-stage ping-pong s_K / s_V: 2 x 16 x 136 x 2 B x 2 buffers = 17.4 KB
    // SMEM total (fits the default 48 KB for all Q_PER_CTA in {2, 4, 8, 16}).
    // Q lives permanently in 32 registers per thread (zero s_Q!).
    __shared__ half s_K[2][16][136];
    __shared__ half s_V[2][16][136];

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

    constexpr int SWA_RING_LEN = 33 * KV_SWA_PAGE;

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

    int buf = 0;
    if (s_beg < s_end) {
        load_shared_kv_tile<IS_SWA, Q_PER_CTA>(s_beg, buf, s_end, ring_kb, cur_lp, pp0, pp1,
            kv_pool, page_tbl, grp_kv_id, hkv, layer_idx, n_layers, swa_q4, warp, lane, s_K, s_V);
        __syncthreads();
    }
    for (int kb = s_beg; kb < s_end; kb += 16) {
        const int next_kb = kb + 16;
        const bool has_next = (next_kb < s_end);
        if (has_next) {
            // Advance ring_kb / cur_lp, pp0, pp1 to next_kb BEFORE
            // prefetching into s_K[buf ^ 1] / s_V[buf ^ 1], so the
            // buffer being computed from (buf) is untouched while
            // buf ^ 1 fills. A 16-key step crosses at most one
            // 128-key page, so pp0 = pp1 preserves the next page.
            if constexpr (IS_SWA == 1) {
                ring_kb += 16;
                if (ring_kb >= SWA_RING_LEN) ring_kb -= SWA_RING_LEN;
            } else {
                const int next_lp = next_kb >> 7;
                if (next_lp != cur_lp) {
                    cur_lp = next_lp;
                    pp0 = pp1;
                    pp1 = (((cur_lp + 1) << 7) < s_end) ? page_tbl[grp_kv_id + cur_lp + 1] : pp0;
                }
            }
            load_shared_kv_tile<IS_SWA, Q_PER_CTA>(next_kb, buf ^ 1, s_end, ring_kb, cur_lp, pp0, pp1,
                kv_pool, page_tbl, grp_kv_id, hkv, layer_idx, n_layers, swa_q4, warp, lane, s_K, s_V);
        }

        if (q_valid) {
            float sl0 = 0.0f, sl1 = 0.0f, sl2 = 0.0f, sl3 = 0.0f;
            float sh0 = 0.0f, sh1 = 0.0f, sh2 = 0.0f, sh3 = 0.0f;
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                const int d0 = kd * 16;
                uint32_t bl0 = *reinterpret_cast<const uint32_t*>(&s_K[buf][r][d0 + 2 * c]);
                uint32_t bl1 = *reinterpret_cast<const uint32_t*>(&s_K[buf][r][d0 + 2 * c + 8]);
                uint32_t bh0 = *reinterpret_cast<const uint32_t*>(&s_K[buf][r + 8][d0 + 2 * c]);
                uint32_t bh1 = *reinterpret_cast<const uint32_t*>(&s_K[buf][r + 8][d0 + 2 * c + 8]);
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
                half2 bv0 = __halves2half2(s_V[buf][2 * c][d],     s_V[buf][2 * c + 1][d]);
                half2 bv1 = __halves2half2(s_V[buf][2 * c + 8][d], s_V[buf][2 * c + 9][d]);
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
        if (has_next) {
            __syncthreads();
            buf ^= 1;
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

// Explicit instantiations of the template specializations launched from
// dispatch.cu (which sees only the declarations in common.cuh).
template __global__ void
gqa16_splitkv_shared_kernel<0, 2>(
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
gqa16_splitkv_shared_kernel<0, 4>(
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
gqa16_splitkv_shared_kernel<0, 8>(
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
gqa16_splitkv_shared_kernel<0, 16>(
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
gqa16_splitkv_shared_kernel<1, 2>(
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
gqa16_splitkv_shared_kernel<1, 4>(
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
gqa16_splitkv_shared_kernel<1, 8, false>(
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
gqa16_splitkv_shared_kernel<1, 8, true>(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
);
