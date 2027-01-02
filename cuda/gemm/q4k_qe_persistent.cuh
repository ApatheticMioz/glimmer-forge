#pragma once
#include "common.cuh"

// Native non-uniform Q4_K ("Q4K-QE") persistent cp.async.cg + mbarrier kernel.
// Layouts (qe_repack.rs:172-188, iq_decode.cuh:233-268): W [tile][group]
// [4 k4][32 lanes][16 B], low nibble q_r (0..15), high nibble
// (q_{r+8}^8)&0xF so a1 bytes are signed 16*(q_{r+8}-8).  H [tile][group]
// [8 r][2 rows][16 B] = 256 B/slab, raw GGUF half2(d,dmin) + 12 B packed
// 6-bit sc/mn via the exact extract_sc_m rule.  xq uint4 [g][nt][4 k4]
// [32 lanes] (x,y=k32 2*k4, z,w=2*k4+1).  xs32 int16_t[((g*m_pad+tok)*8)+k32].
// Per k32, zero float: one zeroed-C mma.m16n8k32.s32.s8.s8; sum_q_lo +=
// sc_lo*d_lo, sum_m_lo += mn_lo*xs32, sum_q_hi += sc_hi*((d_hi>>4)+(xs32<<3)),
// sum_m_hi += mn_hi*xs32 (d_hi multiple of 16, >>4 exact).  Once per group:
// acc += fmaf(d_f,(float)sum_q,-dmin_f*(float)sum_m); sx[tok] at store.
// No QE_MAGIC trick: sc/mn are non-uniform per k32.  SMEM = NS*ST+2*NS*8
// +4*RB, ST=ROWS*32+TOK*64, RB=ROWS*16+TOK*16; all shapes <= 101,376 B
// (128x128 needs NS=6, not NS=7).

static __device__ __forceinline__ void q4kqe_extract_sc_m(const uint4& h, int k32,
                                                         uint32_t& sc, uint32_t& mn) {
    if (k32 < 4) {
        sc = (h.y >> (k32 * 8)) & 63u;
        mn = (h.z >> (k32 * 8)) & 63u;
    } else {
        const int j = k32 - 4;
        const uint32_t b2 = (h.w >> (j * 8)) & 0xFFu;
        const uint32_t b0 = (h.y >> (j * 8)) & 0xFFu;
        const uint32_t b1 = (h.z >> (j * 8)) & 0xFFu;
        sc = (b2 & 0x0Fu) | ((b0 >> 6) << 4);
        mn = (b2 >> 4) | ((b1 >> 6) << 4);
    }
}
static __device__ __forceinline__ void q4kqe_header_dm(const uint4& h, float& d, float& dmin) {
    const half2 v = *reinterpret_cast<const half2*>(&h.x); d = __low2float(v); dmin = __high2float(v);
}
static __device__ __forceinline__ void q4kqe_mma_zero(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                      uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(0), "r"(0), "r"(0), "r"(0));
}
// Token-pair integer accumulation for one k32 (d0,d1 = lo rows; d2,d3 = hi rows).
static __device__ __forceinline__ void q4kqe_k32_contrib(
    int32_t d0, int32_t d1, int32_t d2, int32_t d3, int32_t xs0, int32_t xs1,
    uint32_t sc_lo, uint32_t mn_lo, uint32_t sc_hi, uint32_t mn_hi,
    int32_t& sq_lo0, int32_t& sq_lo1, int32_t& sm_lo0, int32_t& sm_lo1,
    int32_t& sq_hi0, int32_t& sq_hi1, int32_t& sm_hi0, int32_t& sm_hi1) {
    sq_lo0 += (int32_t)sc_lo * d0;
    sq_lo1 += (int32_t)sc_lo * d1;
    sm_lo0 += (int32_t)mn_lo * xs0;
    sm_lo1 += (int32_t)mn_lo * xs1;
    sq_hi0 += (int32_t)sc_hi * ((d2 >> 4) + (xs0 << 3));
    sq_hi1 += (int32_t)sc_hi * ((d3 >> 4) + (xs1 << 3));
    sm_hi0 += (int32_t)mn_hi * xs0;
    sm_hi1 += (int32_t)mn_hi * xs1;
}
// sq-only variant: persistent kernel defers sm (mn*xs32, weight-independent)
// to after the k4 loop so only sq lives across k4.
static __device__ __forceinline__ void q4kqe_k32_sq(int32_t d0, int32_t d1, int32_t d2, int32_t d3,
    int32_t xs0, int32_t xs1, uint32_t sc_lo, uint32_t sc_hi,
    int32_t& sq_lo0, int32_t& sq_lo1, int32_t& sq_hi0, int32_t& sq_hi1) {
    sq_lo0 += (int32_t)sc_lo * d0; sq_lo1 += (int32_t)sc_lo * d1;
    sq_hi0 += (int32_t)sc_hi * ((d2 >> 4) + (xs0 << 3)); sq_hi1 += (int32_t)sc_hi * ((d3 >> 4) + (xs1 << 3));
}
// Scalar (single-token) variant used by the M==1 dp4a kernel.
static __device__ __forceinline__ void q4kqe_k32_scalar(
    int32_t d_lo, int32_t d_hi, int32_t xs,
    uint32_t sc_lo, uint32_t mn_lo, uint32_t sc_hi, uint32_t mn_hi,
    int32_t& sq_lo, int32_t& sm_lo, int32_t& sq_hi, int32_t& sm_hi) {
    sq_lo += (int32_t)sc_lo * d_lo;
    sm_lo += (int32_t)mn_lo * xs;
    sq_hi += (int32_t)sc_hi * ((d_hi >> 4) + (xs << 3));
    sm_hi += (int32_t)mn_hi * xs;
}
// xs32 chunk is one uint4 holding 8 int16_t (k32 0..7); word = k32>>1.
static __device__ __forceinline__ int32_t q4kqe_xs32_from_u4(uint4 v, int k32) {
    const uint32_t w = (k32 >> 1) == 0 ? v.x : (k32 >> 1) == 1 ? v.y : (k32 >> 1) == 2 ? v.z : v.w;
    return (int32_t)(int16_t)((w >> ((k32 & 1) * 16)) & 0xFFFFu);
}

template <int RW, int TW, int MR, int NT, int NS>
__global__ void __launch_bounds__(256, 1)
gemm_q4kqe_persistent_kernel(
    const uint4* __restrict__ W, const uint4* __restrict__ H,
    const uint4* __restrict__ xq4, const int16_t* __restrict__ xs32,
    const float* __restrict__ sx, half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work,
    int nrb, int ntb, int rgrp, int y_stride
) {
    static_assert(RW * TW == 8, "persistent Q4K-QE CTA must be 8 warps");
    static_assert(NS >= 2 && NS <= 11, "NS must fit 4-slot rec ring safely");
    constexpr int CTA_TILES = RW * MR, ROWS = CTA_TILES * 16, TOK = TW * NT * 8, NTC = TOK / 8;
    constexpr int WB = ROWS * 32, XB = TOK * 64, ST = WB + XB, RB = ROWS * 16 + TOK * 16;
    constexpr int NW_TOTAL = WB / 16, NX_TOTAL = XB / 16, NW = (NW_TOTAL + 255) / 256, NX = (NX_TOTAL + 255) / 256;
    static_assert(MR * NT <= 16, "K-split workspace assumes MR*NT <= 16");
    static_assert(NS * ST + 2 * NS * 8 + 4 * RB <= 101376, "Q4K-QE SMEM over sm_86/89/120 opt-in limit");

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0 = chunk_smem_addr(sm), full = s0 + NS * ST, empty = full + NS * 8, rec = empty + NS * 8;
    __shared__ int s_work; __shared__ unsigned s_arr;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, rw = warp / TW, tw = warp % TW;
    const int r = lane >> 2, c = lane & 3, total_nt = m_pad >> 3;
    bool bar_live = false;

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
        const uint4* wp[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) { const int idx = tid + u * 256;
            if (idx < NW_TOTAL) wp[u] = W + ((size_t)(tile0 + (idx >> 5)) * n_groups + g_beg) * 128 + (idx & 31); else wp[u] = W; }
        const uint4* xp[NX]; bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) { const int idx = tid + u * 256;
            if (idx < NX_TOTAL) { const int nt = tok_nt0 + (idx >> 5); xok[u] = (nt < total_nt); xp[u] = xok[u] ? (xq4 + ((size_t)g_beg * total_nt + nt) * 128 + (idx & 31)) : xq4; }
            else { xok[u] = false; xp[u] = xq4; } }
        int iss_kg = 0;
        const size_t xg_step = (size_t)total_nt * 128 - 96;
        auto issue = [&](int k4) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL) chunk_cp16_pred(d + idx * 16, wp[u], true);
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) {
                const int idx = tid + u * 256;
                if (idx < NX_TOTAL) chunk_cp16_pred(d + WB + idx * 16, xp[u], xok[u]);
            }
            if (k4 == 0) {
                const int g = g_beg + iss_kg;
                const uint32_t rbase = rec + (iss_kg & 3) * RB;
                for (int idx = tid; idx < ROWS + TOK; idx += 256) {
                    if (idx < ROWS) {
                        const uint4* src = H + ((size_t)(tile0 + (idx >> 4)) * n_groups + g) * 16 + (idx & 15);
                        chunk_cp16_pred(rbase + idx * 16, src, true);
                    } else {
                        const int j = idx - ROWS;
                        const int tok_abs = tok_blk * TOK + j;
                        const bool ok = (tok_abs < m_pad);
                        const uint4* src = reinterpret_cast<const uint4*>(
                            xs32 + ((size_t)g * m_pad + (ok ? tok_abs : 0)) * 8);
                        chunk_cp16_pred(rbase + ROWS * 16 + j * 16, src, ok);
                    }
                }
                iss_kg++;
            }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                if (idx < NW_TOTAL) wp[u] += 32;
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

        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            int32_t sq_lo[MR][NT][2], sq_hi[MR][NT][2];
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n)
                    sq_lo[rr][n][0] = sq_lo[rr][n][1] = sq_hi[rr][n][0] = sq_hi[rr][n][1] = 0;
            const uint32_t rbase = rec + (kg & 3) * RB;
            for (int k4 = 0; k4 < 4; ++k4) {
                chunk_bar_wait(full + ci * 8, cs & 1);
                // Record for this group was issued with its k4==0 issue() and
                // chunk_bar_sent, so the first full wait covers it; the
                // record slot stays valid for this kg (reused 4 groups on).
                const uint32_t so = ci * ST;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k32 = 2 * k4 + sub;
                    uint32_t sc_lo[MR], sc_hi[MR];
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr) {
                        const uint32_t hb = rbase + (rw * MR + rr) * 256 + r * 32;
                        uint32_t mn_dummy;
                        q4kqe_extract_sc_m(chunk_lds4(hb), k32, sc_lo[rr], mn_dummy);
                        q4kqe_extract_sc_m(chunk_lds4(hb + 16), k32, sc_hi[rr], mn_dummy);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const uint4 bv = chunk_lds4(s0 + so + WB + (tw * NT + n) * 512 + lane * 16);
                        const int rel0 = (tw * NT + n) * 8 + 2 * c;
                        const int32_t xs0 = q4kqe_xs32_from_u4(chunk_lds4(rbase + ROWS * 16 + rel0 * 16), k32);
                        const int32_t xs1 = q4kqe_xs32_from_u4(chunk_lds4(rbase + ROWS * 16 + (rel0 + 1) * 16), k32);
                        #pragma unroll
                        for (int rr = 0; rr < MR; ++rr) {
                            const uint4 w = chunk_lds4(s0 + so + (rw * MR + rr) * 512 + lane * 16);
                            const uint32_t word0 = sub ? w.z : w.x, word1 = sub ? w.w : w.y;
                            int32_t d0, d1, d2, d3;
                            q4kqe_mma_zero(d0, d1, d2, d3,
                                           word0 & 0x0F0F0F0Fu, word0 & 0xF0F0F0F0u,
                                           word1 & 0x0F0F0F0Fu, word1 & 0xF0F0F0F0u,
                                           sub ? bv.z : bv.x, sub ? bv.w : bv.y);
                            q4kqe_k32_sq(d0, d1, d2, d3, xs0, xs1, sc_lo[rr], sc_hi[rr],
                                         sq_lo[rr][n][0], sq_lo[rr][n][1],
                                         sq_hi[rr][n][0], sq_hi[rr][n][1]);
                        }
                    }
                }
                __syncwarp();
                chunk_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) { ci = 0; cs++; }
                if (k_issued < NK) { issue((k4 + NS - 1) & 3); ++k_issued; }
            }
            // sm (mn*xs32) is weight-independent: recompute from the record
            // and fold in with the retained sq, once per group.
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const uint32_t hb = rbase + (rw * MR + rr) * 256 + r * 32;
                const uint4 h_lo = chunk_lds4(hb), h_hi = chunk_lds4(hb + 16);
                float d_lo_f, dmin_lo_f, d_hi_f, dmin_hi_f;
                q4kqe_header_dm(h_lo, d_lo_f, dmin_lo_f);
                q4kqe_header_dm(h_hi, d_hi_f, dmin_hi_f);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int rel0 = (tw * NT + n) * 8 + 2 * c;
                    const uint4 xu0 = chunk_lds4(rbase + ROWS * 16 + rel0 * 16);
                    const uint4 xu1 = chunk_lds4(rbase + ROWS * 16 + (rel0 + 1) * 16);
                    int32_t sm_lo[2] = {}, sm_hi[2] = {};
                    #pragma unroll
                    for (int k32 = 0; k32 < 8; ++k32) {
                        uint32_t s0_, m_lo, s1_, m_hi;
                        q4kqe_extract_sc_m(h_lo, k32, s0_, m_lo);
                        q4kqe_extract_sc_m(h_hi, k32, s1_, m_hi);
                        (void)s0_; (void)s1_;
                        const int32_t x0 = q4kqe_xs32_from_u4(xu0, k32);
                        const int32_t x1 = q4kqe_xs32_from_u4(xu1, k32);
                        sm_lo[0] += (int32_t)m_lo * x0; sm_lo[1] += (int32_t)m_lo * x1;
                        sm_hi[0] += (int32_t)m_hi * x0; sm_hi[1] += (int32_t)m_hi * x1;
                    }
                    acc[rr][n][0] += fmaf(d_lo_f, (float)sq_lo[rr][n][0], -dmin_lo_f * (float)sm_lo[0]);
                    acc[rr][n][1] += fmaf(d_lo_f, (float)sq_lo[rr][n][1], -dmin_lo_f * (float)sm_lo[1]);
                    acc[rr][n][2] += fmaf(d_hi_f, (float)sq_hi[rr][n][0], -dmin_hi_f * (float)sm_hi[0]);
                    acc[rr][n][3] += fmaf(d_hi_f, (float)sq_hi[rr][n][1], -dmin_hi_f * (float)sm_hi[1]);
                }
            }
        }

        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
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
            // K-split workspace: [k_idx][MR*NT][256 threads] uint4 of acc float bits.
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
                    const int row0 = tile * 16 + r;
                    const int row1 = row0 + 8;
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

extern "C" void glimmer_q4kqe_init(cudaStream_t stream);
void launch_gemm_q4kqe_decode_persistent(const void* W, const void* H,
    const void* xq, const int16_t* xs32, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    int shape_tok, int y_stride, cudaStream_t stream);

template <int RW, int TW, int MR, int NT, int NS>
inline void launch_q4kqe_persistent_cfg(
    const void* W, const void* H, const void* xq, const int16_t* xs32,
    const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    double ks_ov, int max_ctas_per_sm, int y_stride, cudaStream_t stream
) {
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated,
                            "glimmer_q4kqe_init must be called before CUDA graph capture");
        }
    }
    glimmer_q4kqe_init(stream);
    const QeWorkspace qws = qe_workspace_get(stream);
    constexpr int CTA_TILES = RW * MR;
    constexpr int ROWS = CTA_TILES * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int NTC = TOK / 8;
    constexpr int ST = ROWS * 32 + TOK * 64;
    constexpr int RB = ROWS * 16 + TOK * 16;
    constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
    const int n_groups = cols / GL_GROUP;
    const int ntb = (total_nt + NTC - 1) / NTC;
    const int max_k = ((n_groups / 2) < 16) ? (n_groups / 2) : 16;
    const int nrb = n_tiles / CTA_TILES;
    const int n_units = nrb * ntb;
    const int rem = n_units % g_qe_sms;
    int k_q = 1;
    if (rem > 0 && max_k >= 2) {
        const int full_rounds = (n_units - rem) / g_qe_sms;
        const double full_cost = (double)full_rounds * (double)n_groups;
        double best_cost = full_cost + (double)n_groups;
        for (int k = 2; k <= max_k; ++k) {
            if (rem * k > 512) break;
            const int piece_waves = (rem * k + g_qe_sms - 1) / g_qe_sms;
            const double piece_groups = (double)((n_groups + k - 1) / k) + ks_ov;
            const double cost = full_cost + (double)piece_waves * piece_groups;
            if (cost < best_cost - 1e-9) { best_cost = cost; k_q = k; }
        }
    }
    static int q4kqe_kq_env = -2, q4kqe_rgrp_env = -2;
    if (q4kqe_kq_env == -2) {
        const char* e = getenv("GLIMMER_Q4KQE_KQ");
        q4kqe_kq_env = (e && e[0]) ? atoi(e) : -1;
        const char* r = getenv("GLIMMER_Q4KQE_RGRP");
        q4kqe_rgrp_env = (r && r[0]) ? atoi(r) : -1;
    }
    if (q4kqe_kq_env > 0 && rem > 0 && q4kqe_kq_env <= 16) {
        k_q = q4kqe_kq_env;
        if (rem * k_q > 512) k_q = 512 / rem;
    }
    const int tail_cnt = (k_q > 1) ? rem : 0;
    const int full_units = n_units - tail_cnt;
    const int total_work = full_units + tail_cnt * k_q;
    const int max_grid = g_qe_sms * max_ctas_per_sm;
    const int grid = (total_work < max_grid) ? total_work : max_grid;
    int rgrp = (int)((3u << 20) / ((size_t)ROWS * (size_t)cols / 2));
    if (rgrp < 1) rgrp = 1;
    if (q4kqe_rgrp_env > 0) rgrp = q4kqe_rgrp_env;
    gemm_q4kqe_persistent_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
        (const uint4*)W, (const uint4*)H, (const uint4*)xq, xs32, sx, (half*)Y,
        M, rows, n_groups, m_pad,
        qws.ticket, qws.flags, qws.ws,
        n_units, full_units, k_q, total_work, nrb, ntb, rgrp, y_stride
    );
    q4tc_check_cuda(cudaGetLastError(), "gemm_q4kqe_persistent_kernel launch");
}
