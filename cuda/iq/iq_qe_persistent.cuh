#pragma once
#include "../gemm/common.cuh"
#include "iq_decode.cuh"

// Native IQ3_XXS / IQ3_S persistent cp.async.cg + mbarrier Tensor-Core kernel,
// modelled on cuda/gemm/q4k_qe_persistent.cuh.  Reuses g_qe_ticket/g_qe_flags/
// g_qe_ws (cuda/gemm/common.cuh:20-23), wave-tail K-split (rem*k_q <= 512)
// and the rgrp L2 swizzle.
//
// W slabs are [tile][g] (ZERO pack.rs changes): IQ3_XXS 1568 B, IQ3_S 1760 B.
// Per k4 (2 x k32) the cp.async stage holds, per 16-row tile, only the qs
// bytes and the sign/scale words (WB = ROWS*24 for XXS = 16 uint4 qs + 8
// uint4 aux; WB = ROWS*26 for IQ3_S = 16 uint4 qs + 8 uint4 signs + 2 uint4
// qh).  Headers (d, and scales for IQ3_S) are __ldg-loaded once per g.
// No s_w SMEM transpose: each MMA lane decodes its own 16 weights straight
// from the staged qs/aux/signs/qh words into a0..a3. Grid lookups are served
// from a bank-interleaved SMEM LUT, s_lut[idx*LUT_R + (lane & (LUT_R-1))]
// (LUT_R = 32 for IQ3_XXS: 256*32*4 = 32 KiB, one replica per lane, 0
// bank conflicts; LUT_R = 16 for IQ3_S: 512*16*4 = 32 KiB), populated
// once at kernel entry from c_iq3xxs_grid / c_iq3s_grid. Sign application
// is done in registers by apply_ksigns7 (XXS) / apply_sign4 (IQ3_S) from
// iq_decode.cuh -- there is NO s_ksigns / s_sign SMEM table.
// Per k32, one zeroed-C mma.m16n8k32.s32.s8.s8; the integer sum
// sq[MR][NT][4] accumulates u_sc * d_mma exactly in int32 across all
// 8 k32s of group g (XXS: u_sc in {1,3,...,31}, folded as (d_f*0.25f)*sq;
// IQ3_S: u_sc = 1+2*nibble, folded as d_f*sq) and is folded into acc ONCE
// per g.  sx[tok] is applied ONCE at the store.
// xq is uint4 [g][total_nt][4 k4][32 lanes], as in q4k_qe_persistent.cuh.

static __device__ __forceinline__ void iq_qe_mma_zero(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
static __device__ __forceinline__ uint32_t iq_qe_lds32(uint32_t s) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s));
    return v;
}
// Single-argument LDS.32 for the replicated LUT: callers hoist the
// lane-replicated base (lut_lane_base) once and pass the absolute shared
// address, so each lookup is one shift + one add + one LDS.32.
static __device__ __forceinline__ uint32_t iq_qe_lut32(uint32_t s) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(s));
    return v;
}

template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK = 1>
__global__ void __launch_bounds__(256, MIN_BLK)
gemm_iq_qe_persistent_kernel(
    const uint4* __restrict__ W, const uint4* __restrict__ xq4,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad, int n_tiles,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work,
    int nrb, int ntb, int rgrp, int y_stride
) {
    static_assert(RW * TW == 8, "persistent IQ-QE CTA must be 8 warps");
    static_assert(NS >= 2 && NS <= 11, "NS must fit the mbarrier ring safely");
    static_assert(MR * NT <= 16, "K-split workspace assumes MR*NT <= 16");
    constexpr bool IS_XXS = (KIND == IQ_KIND_IQ3_XXS);
    constexpr int CTA_TILES = RW * MR, ROWS = CTA_TILES * 16, TOK = TW * NT * 8, NTC = TOK / 8;
    constexpr int SLAB_BYTES = IS_XXS ? 1568 : 1760;
    constexpr int SLAB_U4 = SLAB_BYTES / 16;
    constexpr int TILE_U4 = IS_XXS ? 24 : 26;          // uint4 per tile per k4
    constexpr int TILE_B = TILE_U4 * 16;               // bytes per tile per k4
    constexpr int WB = ROWS * (IS_XXS ? 24 : 26);      // staged W bytes per k4
    constexpr int XB = TOK * 64;                       // staged xq bytes per k4
    constexpr int ST = WB + XB;
    constexpr int NW_TOTAL = WB / 16, NX_TOTAL = XB / 16;
    constexpr int NW = (NW_TOTAL + 255) / 256, NX = (NX_TOTAL + 255) / 256;
    static_assert(MIN_BLK == 1, "MIN_BLK must be 1");
    // LUT_R is fixed by kind (pre-turbo): 32 for XXS (256*32*4 = 32 KiB,
    // conflict-free) and 16 for IQ3_S (512*16*4 = 32 KiB). No sign table.
    constexpr int LUT_R = IS_XXS ? 32 : 16;
    constexpr int LUT_R_SHIFT = IS_XXS ? 5 : 4;
    constexpr int LUT_ENTRIES = IS_XXS ? 256 : 512;
    constexpr int LUT_BYTES = LUT_ENTRIES * LUT_R * 4;              // s_lut
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + LUT_BYTES;
    static_assert((SLAB_BYTES % 16) == 0 && (WB % 16) == 0 && (XB % 16) == 0, "cp.async.cg 16 B alignment");
    static_assert(SMEM_BYTES <= 101376, "IQ-QE SMEM over sm_86/89/120 opt-in limit");
    static_assert(MIN_BLK != 2 || SMEM_BYTES <= 50688, "MIN_BLK=2 requires SMEM <= 50688 B for 2 CTAs/SM");

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0 = chunk_smem_addr(sm);
    const uint32_t full = s0 + NS * ST, empty = full + NS * 8;
    const uint32_t lut_base = empty + NS * 8;
    __shared__ int s_work; __shared__ unsigned s_arr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rw = warp / TW, tw = warp % TW;
    const int r = lane >> 2, c = lane & 3, total_nt = m_pad >> 3;
    // Lane-replicated LUT base, hoisted once outside the persistent loop.
    // XXS: lane & 31 = lane (one replica per lane, 0 bank conflicts).
    // IQ3_S: lane & 15 (two lanes share a replica).
    const uint32_t lut_lane_base = lut_base + (uint32_t)(lane & (LUT_R - 1)) * 4u;
    bool bar_live = false;

    // Populate the bank-interleaved LUT once at kernel entry: every
    // replica of an entry is identical; replication only removes bank
    // conflicts. s_lut holds grid[idx] for each LUT_R replica; sign
    // application stays in registers (apply_ksigns7 / apply_sign4).
    {
        const uint32_t* grid = IS_XXS ? c_iq3xxs_grid : c_iq3s_grid;
        uint32_t* lut_ptr = reinterpret_cast<uint32_t*>(sm + NS * ST + 2 * NS * 8);
        constexpr int LUT_U4 = (LUT_ENTRIES * LUT_R) / 4;
        for (int i = tid; i < LUT_U4; i += 256) {
            const uint32_t v = grid[(i * 4) / LUT_R];
            reinterpret_cast<uint4*>(lut_ptr)[i] = make_uint4(v, v, v, v);
        }
    }
    __syncthreads();

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;

        int unit, g_beg, g_end;
        bool is_ksplit = false;
        int tail_i = 0, k_idx = 0;
        if (work_id < full_units) {
            unit = work_id; g_beg = 0; g_end = n_groups;
        } else {
            is_ksplit = true;
            k_idx = work_id - full_units;
            tail_i = k_idx / k_q;
            const int piece = k_idx - tail_i * k_q;
            unit = full_units + tail_i;
            g_beg = (piece * n_groups) / k_q;
            g_end = ((piece + 1) * n_groups) / k_q;
        }
        const int grp = unit / (rgrp * ntb);
        const int gsz = (rgrp < nrb - grp * rgrp) ? rgrp : (nrb - grp * rgrp);
        const int ix = unit - grp * rgrp * ntb;
        const int row_blk = grp * rgrp + ix % gsz;
        const int tok_blk = ix / gsz;
        const int tile0 = row_blk * CTA_TILES;
        const int tok_nt0 = tok_blk * NTC;

        if (tid == 0) {
            if (bar_live) for (int i = 0; i < NS; ++i) { chunk_bar_inval(full + i * 8); chunk_bar_inval(empty + i * 8); }
            for (int i = 0; i < NS; ++i) { chunk_bar_init(full + i * 8, 256); chunk_bar_init(empty + i * 8, 8); }
            bar_live = true;
        }
        __syncthreads();

        const int g_cnt = g_end - g_beg;
        const int NK = g_cnt * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;

        const uint4* wp[NW]; bool wvalid[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = tid + u * 256;
            if (idx < NW_TOTAL) {
                const int tile_local = idx / TILE_U4, local = idx % TILE_U4;
                const int tile = tile0 + tile_local;
                wvalid[u] = (tile < n_tiles);
                const uint4* base = W + ((size_t)tile * n_groups + g_beg) * SLAB_U4;
                if constexpr (IS_XXS) {
                    wp[u] = base + (local < 16 ? 34 + local : 2 + (local - 16));
                } else {
                    wp[u] = base + (local < 16 ? 14 + local : (local < 24 ? 78 + (local - 16) : 6 + (local - 24)));
                }
                if (!wvalid[u]) wp[u] = W;  // guarded tile: no OOB source
            } else { wvalid[u] = false; wp[u] = W; }
        }
        const uint4* xp[NX]; bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int idx = tid + u * 256;
            if (idx < NX_TOTAL) {
                const int nt = tok_nt0 + (idx >> 5);
                xok[u] = (nt < total_nt);
                xp[u] = xok[u] ? (xq4 + ((size_t)g_beg * total_nt + nt) * 128 + (idx & 31)) : xq4;
            } else { xok[u] = false; xp[u] = xq4; }
        }
        const size_t xg_step = (size_t)total_nt * 128 - 96;
        auto issue = [&](int k4) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL) chunk_cp16_pred(d + idx * 16, wp[u], wvalid[u]);
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) {
                const int idx = tid + u * 256;
                if (idx < NX_TOTAL) chunk_cp16_pred(d + WB + idx * 16, xp[u], xok[u]);
            }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL && wvalid[u]) {
                    const int local = idx % TILE_U4;
                    if (k4 == 3) {
                        wp[u] += (local < 16) ? (SLAB_U4 - 48) : ((local < 24) ? (SLAB_U4 - 24) : (SLAB_U4 - 6));
                    } else {
                        wp[u] += (local < 16) ? 16 : ((local < 24) ? 8 : 2);
                    }
                }
            }
            if (k4 == 3) {
                #pragma unroll
                for (int u = 0; u < NX; ++u) if (xok[u]) xp[u] += xg_step;
            } else {
                #pragma unroll
                for (int u = 0; u < NX; ++u) if (xok[u]) xp[u] += 32;
            }
        };

        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) issue(k & 3);
        int k_issued = k_pref;

        float acc[MR][NT][4];
        #pragma unroll
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                acc[rr][n][0] = acc[rr][n][1] = acc[rr][n][2] = acc[rr][n][3] = 0.0f;

        const uint8_t* w_bytes = reinterpret_cast<const uint8_t*>(W);
        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            const int g = g_beg + kg;
            float d_lo[MR], d_hi[MR];
            // sq[MR][NT][4] accumulates across all 8 k32s of g and is
            // folded into acc ONCE per g (below), not per k4.
            int32_t sq[MR][NT][4];
            #pragma unroll
            for (int rr0 = 0; rr0 < MR; ++rr0)
                #pragma unroll
                for (int n0 = 0; n0 < NT; ++n0)
                    sq[rr0][n0][0] = sq[rr0][n0][1] = sq[rr0][n0][2] = sq[rr0][n0][3] = 0;
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const size_t slab_off = ((size_t)tile * n_groups + g) * (size_t)SLAB_BYTES;
                if (tile < n_tiles) {
                    half2_to_floats(__ldg(reinterpret_cast<const uint32_t*>(w_bytes + slab_off + r * 4)), d_lo[rr], d_hi[rr]);
                } else {
                    d_lo[rr] = d_hi[rr] = 0.0f;
                }
            }
            // No #pragma unroll here: unrolling all 4 k4 iterations
            // spills at MR*NT == 16 (120 B stack on 128x128); the
            // sub/rr/n loops below are fully unrolled instead.
            #pragma unroll 1
            for (int k4 = 0; k4 < 4; ++k4) {
                chunk_bar_wait(full + ci * 8, cs & 1);
                const uint32_t so = ci * ST;
                // IQ3_S qh depends only on the stage (so) and rr, not on
                // sub: load once per k4 per rr, not once per sub.
                [[maybe_unused]] uint32_t qh_arr[MR];
                if constexpr (!IS_XXS) {
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr)
                        qh_arr[rr] = iq_qe_lds32(s0 + so + (rw * MR + rr) * TILE_B + 384 + r * 4);
                }
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    // IQ3_S scales depend only on (tile, g, r): load once
                    // per rr per k4 (not per sub, not across the k4 loop).
                    [[maybe_unused]] const uint2 scales =
                        (tile0 + rw * MR + rr < n_tiles)
                            ? __ldg(reinterpret_cast<const uint2*>(w_bytes +
                                (((size_t)(tile0 + rw * MR + rr) * n_groups + g) * (size_t)SLAB_BYTES) + 32 + r * 8))
                            : make_uint2(0u, 0u);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        [[maybe_unused]] const int k32 = 2 * k4 + sub;
                        // Decode one rr, then MMA it over all n: a/usc
                        // live for a single rr only. bv is reloaded per rr.
                        const uint32_t wbase = s0 + so + (rw * MR + rr) * TILE_B;
                        const uint4 qs = chunk_lds4(wbase + (sub * 8 + r) * 16);
                        const int sh = c * 8;
                        uint32_t a0, a1, a2, a3;
                        int32_t usc_lo, usc_hi;
                        if constexpr (IS_XXS) {
                            const uint2 aux = chunk_lds2(wbase + 256 + (sub * 8 + r) * 8);
                            const int l0 = c >> 1, l1 = 2 + (c >> 1);
                            const uint32_t v0 = iq_qe_lut32(lut_lane_base + (((qs.x >> sh) & 0xFFu) << (LUT_R_SHIFT + 2)));
                            a0 = apply_ksigns7(v0, (aux.x >> (7 * l0)) & 127u, c & 1);
                            const uint32_t v2 = iq_qe_lut32(lut_lane_base + (((qs.y >> sh) & 0xFFu) << (LUT_R_SHIFT + 2)));
                            a2 = apply_ksigns7(v2, (aux.x >> (7 * l1)) & 127u, c & 1);
                            const uint32_t v1 = iq_qe_lut32(lut_lane_base + (((qs.z >> sh) & 0xFFu) << (LUT_R_SHIFT + 2)));
                            a1 = apply_ksigns7(v1, (aux.y >> (7 * l0)) & 127u, c & 1);
                            const uint32_t v3 = iq_qe_lut32(lut_lane_base + (((qs.w >> sh) & 0xFFu) << (LUT_R_SHIFT + 2)));
                            a3 = apply_ksigns7(v3, (aux.y >> (7 * l1)) & 127u, c & 1);
                            usc_lo = (int32_t)(2 * (aux.x >> 28) + 1);
                            usc_hi = (int32_t)(2 * (aux.y >> 28) + 1);
                        } else {
                            const uint2 sg = chunk_lds2(wbase + 256 + (sub * 8 + r) * 8);
                            const uint32_t qh = qh_arr[rr];  // hoisted once per k4
                            const uint32_t qhr = (qh >> ((k32 & 1) * 8)) & 0xFFu;
                            const uint32_t qhhi = (qh >> (16 + (k32 & 1) * 8)) & 0xFFu;
                            const uint32_t i0 = ((qs.x >> sh) & 0xFFu) | (((qhr >> c) & 1u) << 8);
                            const uint32_t v0 = iq_qe_lut32(lut_lane_base + (i0 << (LUT_R_SHIFT + 2)));
                            a0 = apply_sign4(v0, (sg.x >> (c * 4)) & 0xFu);
                            const uint32_t i2 = ((qs.y >> sh) & 0xFFu) | (((qhr >> (4 + c)) & 1u) << 8);
                            const uint32_t v2 = iq_qe_lut32(lut_lane_base + (i2 << (LUT_R_SHIFT + 2)));
                            a2 = apply_sign4(v2, (sg.x >> (16 + c * 4)) & 0xFu);
                            const uint32_t i1 = ((qs.z >> sh) & 0xFFu) | (((qhhi >> c) & 1u) << 8);
                            const uint32_t v1 = iq_qe_lut32(lut_lane_base + (i1 << (LUT_R_SHIFT + 2)));
                            a1 = apply_sign4(v1, (sg.y >> (c * 4)) & 0xFu);
                            const uint32_t i3 = ((qs.w >> sh) & 0xFFu) | (((qhhi >> (4 + c)) & 1u) << 8);
                            const uint32_t v3 = iq_qe_lut32(lut_lane_base + (i3 << (LUT_R_SHIFT + 2)));
                            a3 = apply_sign4(v3, (sg.y >> (16 + c * 4)) & 0xFu);
                            usc_lo = (int32_t)(1 + 2 * ((scales.x >> (4 * k32)) & 0xFu));
                            usc_hi = (int32_t)(1 + 2 * ((scales.y >> (4 * k32)) & 0xFu));
                        }
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) {
                            const uint4 bv = chunk_lds4(s0 + so + WB + (tw * NT + n) * 512 + lane * 16);
                            const uint32_t bv0 = sub ? bv.z : bv.x, bv1 = sub ? bv.w : bv.y;
                            int32_t d0, d1, d2, d3;
                            iq_qe_mma_zero(d0, d1, d2, d3, a0, a1, a2, a3, bv0, bv1);
                            sq[rr][n][0] += usc_lo * d0;
                            sq[rr][n][1] += usc_lo * d1;
                            sq[rr][n][2] += usc_hi * d2;
                            sq[rr][n][3] += usc_hi * d3;
                        }
                    }
                }
                __syncwarp();
                chunk_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) { ci = 0; cs++; }
                if (k_issued < NK) { issue((k4 + NS - 1) & 3); ++k_issued; }
            }
            // Fold sq into acc ONCE per g (all 8 k32s accumulated above).
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if constexpr (IS_XXS) {
                        acc[rr][n][0] += (d_lo[rr] * 0.25f) * (float)sq[rr][n][0];
                        acc[rr][n][1] += (d_lo[rr] * 0.25f) * (float)sq[rr][n][1];
                        acc[rr][n][2] += (d_hi[rr] * 0.25f) * (float)sq[rr][n][2];
                        acc[rr][n][3] += (d_hi[rr] * 0.25f) * (float)sq[rr][n][3];
                    } else {
                        acc[rr][n][0] += d_lo[rr] * (float)sq[rr][n][0];
                        acc[rr][n][1] += d_lo[rr] * (float)sq[rr][n][1];
                        acc[rr][n][2] += d_hi[rr] * (float)sq[rr][n][2];
                        acc[rr][n][3] += d_hi[rr] * (float)sq[rr][n][3];
                    }
                }
            }
        }

        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                if (tile >= n_tiles) continue;
                const int row0 = tile * 16 + r, row1 = row0 + 8;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    if (tok0 < m_pad) {
                        if (tok0 < M) {
                            Y[(size_t)tok0 * y_stride + row0] = __float2half(acc[rr][n][0] * sx[tok0]);
                            Y[(size_t)tok0 * y_stride + row1] = __float2half(acc[rr][n][2] * sx[tok0]);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(acc[rr][n][1] * sx[tok0 + 1]);
                            Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(acc[rr][n][3] * sx[tok0 + 1]);
                        }
                    }
                }
            }
        } else {
            constexpr int NELEM = MR * NT;
            uint4* ws4 = reinterpret_cast<uint4*>(ws);
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int elem = rr * NT + n;
                    ws4[((size_t)k_idx * NELEM + elem) * 256 + tid] = make_uint4(
                        __float_as_uint(acc[rr][n][0]), __float_as_uint(acc[rr][n][1]),
                        __float_as_uint(acc[rr][n][2]), __float_as_uint(acc[rr][n][3]));
                }
            __threadfence();
            __syncthreads();
            if (tid == 0) s_arr = atomicInc(&flags[tail_i], (unsigned)(k_q - 1));
            __syncthreads();
            if (s_arr == (unsigned)(k_q - 1)) {
                __threadfence();
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const int tile = tile0 + rw * MR + rr;
                    if (tile >= n_tiles) continue;
                    const int row0 = tile * 16 + r, row1 = row0 + 8;
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                        if (tok0 >= m_pad) continue;
                        const int elem = rr * NT + n;
                        float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                        for (int p = 0; p < k_q; ++p) {
                            const uint4 v = __ldcg(ws4 + ((size_t)(tail_i * k_q + p) * NELEM + elem) * 256 + tid);
                            f0 += __uint_as_float(v.x); f1 += __uint_as_float(v.y);
                            f2 += __uint_as_float(v.z); f3 += __uint_as_float(v.w);
                        }
                        if (tok0 < M) {
                            Y[(size_t)tok0 * y_stride + row0] = __float2half(f0 * sx[tok0]);
                            Y[(size_t)tok0 * y_stride + row1] = __float2half(f2 * sx[tok0]);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * y_stride + row0] = __float2half(f1 * sx[tok0 + 1]);
                            Y[(size_t)(tok0 + 1) * y_stride + row1] = __float2half(f3 * sx[tok0 + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" void glimmer_iq_qe_init(cudaStream_t stream);

template <int KIND, int RW, int TW, int MR, int NT, int NS, int MIN_BLK = 1>
inline void launch_iq_qe_persistent_cfg(
    const void* W, const void* xq, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int y_stride, cudaStream_t stream
) {
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                            "glimmer_iq_qe_init must be called before CUDA graph capture");
        }
    }
    glimmer_iq_qe_init(stream);
    constexpr int CTA_TILES = RW * MR;
    constexpr int ROWS = CTA_TILES * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int NTC = TOK / 8;
    constexpr int WB = ROWS * (KIND == IQ_KIND_IQ3_XXS ? 24 : 26);
    constexpr int XB = TOK * 64;
    constexpr int ST = WB + XB;
    // LUT_R fixed by kind (see kernel): 32 for XXS, 16 for IQ3_S.
    // LUT_BYTES = 32768 for both; no sign-table SMEM.
    constexpr int LUT_BYTES = (KIND == IQ_KIND_IQ3_XXS ? 256 : 512) * (KIND == IQ_KIND_IQ3_XXS ? 32 : 16) * 4;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + LUT_BYTES;
    static_assert(SMEM_BYTES <= 101376, "launch SMEM over sm_86/89/120 opt-in limit");
    const int n_groups = cols / GL_GROUP;
    const int n_tiles = rows / 16;
    const int total_nt = m_pad >> 3;
    const int ntb = (total_nt + NTC - 1) / NTC;              // n_mb: token blocks
    const int nrb = (n_tiles + CTA_TILES - 1) / CTA_TILES;   // ceil: guarded tiles
    const int n_units = nrb * ntb;
    const int max_k = ((n_groups / 2) < 16) ? (n_groups / 2) : 16;
    const int rem = (g_qe_sms > 0) ? (n_units % g_qe_sms) : 0;
    int k_q = 1;
    if (rem > 0 && max_k >= 2) {
        const int full_rounds = (n_units - rem) / g_qe_sms;
        const double full_cost = (double)full_rounds * (double)n_groups;
        double best_cost = full_cost + (double)n_groups;
        for (int k = 2; k <= max_k; ++k) {
            if (rem * k > 512) break;
            const int piece_waves = (rem * k + g_qe_sms - 1) / g_qe_sms;
            const double piece_groups = (double)((n_groups + k - 1) / k) + 2.0;
            const double cost = full_cost + (double)piece_waves * piece_groups;
            if (cost < best_cost - 1e-9) { best_cost = cost; k_q = k; }
        }
    }
    static int iq_qe_kq_env = -2, iq_qe_rgrp_env = -2;
    if (iq_qe_kq_env == -2) {
        const char* e = getenv("GLIMMER_IQ_QE_KQ");
        iq_qe_kq_env = (e && e[0]) ? atoi(e) : -1;
        const char* r = getenv("GLIMMER_IQ_QE_RGRP");
        iq_qe_rgrp_env = (r && r[0]) ? atoi(r) : -1;
    }
    if (iq_qe_kq_env > 0 && rem > 0 && iq_qe_kq_env <= 16) {
        k_q = iq_qe_kq_env;
        if (rem * k_q > 512) k_q = 512 / rem;
    }
    // All remaining instantiations satisfy MR*NT <= 16 (static_assert in
    // the kernel), so K-split stays enabled for every dispatch, including
    // 128x128 (MR=2, NT=8).
    const int tail_cnt = (k_q > 1) ? rem : 0;
    const int full_units = n_units - tail_cnt;
    const int total_work = full_units + tail_cnt * k_q;
    const int max_grid = (g_qe_sms > 0) ? (g_qe_sms * MIN_BLK) : 1;
    const int grid = (total_work < max_grid) ? total_work : max_grid;
    int rgrp = (int)((3u << 20) / ((size_t)ROWS * (size_t)cols / 2));
    if (rgrp < 1) rgrp = 1;
    if (iq_qe_rgrp_env > 0) rgrp = iq_qe_rgrp_env;
    gemm_iq_qe_persistent_kernel<KIND, RW, TW, MR, NT, NS, MIN_BLK><<<grid, 256, SMEM_BYTES, stream>>>(
        (const uint4*)W, (const uint4*)xq, sx, (half*)Y,
        M, rows, n_groups, m_pad, n_tiles,
        g_qe_ticket, g_qe_flags, g_qe_ws,
        n_units, full_units, k_q, total_work, nrb, ntb, rgrp, y_stride
    );
    q4tc_check_cuda(cudaGetLastError(), "gemm_iq_qe_persistent_kernel launch");
}
