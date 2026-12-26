#include "common.cuh"

// Q4TC-QE persistent prefill kernel and its launch wrapper.

// ============================================================================
// QEngine-style Persistent Prefill Kernel (sm_86)
//   - 128x128 token/row tile: RW=4 row-warps x TW=2 token-warps, per warp MR=2 row tiles x NT=8 token groups
//   - 7-stage cp.async.cg ring (64 columns/stage) + mbarriers full/empty, 0 __syncthreads() in group loop
//   - Activation layout: uint4 [g][nt][4 k4][32 lanes] = two k32 B fragments per LDS.128
//   - Per-group scale/offset + activation sums staged via cp.async into a 4-slot SMEM record ring
//   - Precomputed rolling loader pointers (no address recomputation per stage)
//   - QEngine rgrp L2 unit order (groups of rgrp row blocks, token blocks outer)
// ============================================================================

template <int RW, int TW, int MR, int NT, int NS>
__global__ void __launch_bounds__(256, 1)
gemm_q4tcqe_prefill_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint4* __restrict__ xq4,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work,
    int nrb, int ntb, int rgrp, int glu
) {
    static_assert(RW * TW == 8, "prefill CTA must be 8 warps");
    constexpr int CTA_TILES = RW * MR;
    constexpr int ROWS = CTA_TILES * 16;
    constexpr int TOK = TW * NT * 8;
    constexpr int NTC = TOK / 8;
    constexpr int WB = ROWS * 32;
    constexpr int XB = TOK * 64;
    constexpr int ST = WB + XB;
    constexpr int RB = ROWS * 4 + TOK * 4;
    constexpr int NRW = ROWS * 4 / 16;
    constexpr int NRX = TOK * 4 / 16;
    constexpr int NW = (WB / 16 + 255) / 256;
    constexpr int NX = (XB / 16 + 255) / 256;
    static_assert(NRW + NRX <= 256, "record copy threads exceed block");

    extern __shared__ __align__(128) char sm[];
    const uint32_t s0 = chunk_smem_addr(sm);
    const uint32_t full = s0 + NS * ST;
    const uint32_t empty = full + NS * 8;
    const uint32_t rec = empty + NS * 8;

    __shared__ int s_work;
    __shared__ unsigned s_arr;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rw = warp / TW;
    const int tw = warp % TW;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int total_nt = m_pad >> 3;

    for (;;) {
        if (tid == 0) s_work = (int)atomicInc(ticket, (unsigned)(total_work + gridDim.x - 1));
        __syncthreads();
        const int work_id = s_work;
        if (work_id >= total_work) break;

        int unit, g_beg, g_end;
        bool is_ksplit = false;
        int tail_i = 0, k_idx = 0;
        if (work_id < full_units) {
            unit = work_id;
            g_beg = 0;
            g_end = n_groups;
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
            for (int i = 0; i < NS; ++i) {
                chunk_bar_init(full + i * 8, 256);
                chunk_bar_init(empty + i * 8, 8);
            }
        }
        __syncthreads();

        const int g_cnt = g_end - g_beg;
        const int NK = g_cnt * 4;
        int ii = 0, is = 0, ci = 0, cs = 0;

        const uint4* wp[NW];
        #pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int idx = tid + u * 256;
            const int tl = idx >> 5, ln = idx & 31;
            wp[u] = W + ((size_t)(tile0 + tl) * n_groups + g_beg) * 128 + ln;
        }
        const uint4* xp[NX];
        bool xok[NX];
        #pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int idx = tid + u * 256;
            const int nt_l = idx >> 5, ln = idx & 31;
            const int nt = tok_nt0 + nt_l;
            xok[u] = (nt < total_nt);
            xp[u] = xok[u] ? (xq4 + ((size_t)g_beg * total_nt + nt) * 128 + ln) : xq4;
        }
        int iss_kg = 0;
        const size_t xg_step = (size_t)total_nt * 128 - 96;

        auto issue = [&](int k4) {
            if (is) chunk_bar_wait(empty + ii * 8, (is - 1) & 1);
            const uint32_t d = s0 + ii * ST;
            #pragma unroll
            for (int u = 0; u < NW; ++u) {
                const int idx = tid + u * 256;
                chunk_cp16_pred(d + idx * 16, wp[u], true);
            }
            #pragma unroll
            for (int u = 0; u < NX; ++u) {
                const int idx = tid + u * 256;
                chunk_cp16_pred(d + WB + idx * 16, xp[u], xok[u]);
            }
            if (k4 == 0) {
                const int g = g_beg + iss_kg;
                const uint32_t rbase = rec + (iss_kg & 3) * RB;
                if (tid < NRW) {
                    const int tl = tid >> 2, part = tid & 3;
                    const uint2* src = OS + ((size_t)(tile0 + tl) * n_groups + g) * 8 + part * 2;
                    chunk_cp16_pred(rbase + tid * 16, src, true);
                } else if (tid < NRW + NRX) {
                    const int j = tid - NRW;
                    const int tok_abs = tok_blk * TOK + j * 4;
                    const bool ok = (tok_abs < m_pad);
                    const float* src = ok ? (xs + (size_t)g * m_pad + tok_abs) : xs;
                    chunk_cp16_pred(rbase + NRW * 16 + j * 16, src, ok);
                }
                iss_kg++;
            }
            chunk_bar_sent(full + ii * 8);
            if (++ii == NS) { ii = 0; is++; }
            #pragma unroll
            for (int u = 0; u < NW; ++u) wp[u] += 32;
            if (k4 == 3) {
                #pragma unroll
                for (int u = 0; u < NX; ++u) xp[u] += xg_step;
            } else {
                #pragma unroll
                for (int u = 0; u < NX; ++u) xp[u] += 32;
            }
        };

        const int k_pref = ((NS - 1) < NK) ? (NS - 1) : NK;
        for (int k = 0; k < k_pref; ++k) issue(k & 3);
        int k_issued = k_pref;

        // Magic fixed-point accumulator: f is the uint32 bit-pattern of a float in the [2^23,2^24)
        // binade, so += is an EXACT integer add. init = -(g_cnt)*QE_MAGIC_U cancels the per-group
        // +QE_MAGIC_F bias (applied inside qe_term_magic). Bit-identical to the warpsplit/tc_fast path.
        uint32_t f[MR][NT][4];
        const uint32_t init_f = (uint32_t)(-(int64_t)g_cnt * (int64_t)QE_MAGIC_U);
        #pragma unroll
        for (int rr = 0; rr < MR; ++rr)
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                f[rr][n][0] = f[rr][n][1] = f[rr][n][2] = f[rr][n][3] = init_f;

        #pragma unroll 1
        for (int kg = 0; kg < g_cnt; ++kg) {
            uint32_t d[MR][NT][4];

            #pragma unroll
            for (int k4 = 0; k4 < 4; ++k4) {
                chunk_bar_wait(full + ci * 8, cs & 1);
                const uint32_t so = ci * ST;
                uint32_t a0[MR][4], a1[MR][4];
                #pragma unroll
                for (int rr = 0; rr < MR; ++rr) {
                    const uint4 w = chunk_lds4(s0 + so + (rw * MR + rr) * 512 + lane * 16);
                    a0[rr][0] = w.x & 0x0F0F0F0Fu; a0[rr][1] = w.x & 0xF0F0F0F0u;
                    a0[rr][2] = w.y & 0x0F0F0F0Fu; a0[rr][3] = w.y & 0xF0F0F0F0u;
                    a1[rr][0] = w.z & 0x0F0F0F0Fu; a1[rr][1] = w.z & 0xF0F0F0F0u;
                    a1[rr][2] = w.w & 0x0F0F0F0Fu; a1[rr][3] = w.w & 0xF0F0F0F0u;
                }
                uint4 bv_cur = chunk_lds4(s0 + so + WB + (tw * NT + 0) * 512 + lane * 16);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    uint4 bv = bv_cur;
                    if (n + 1 < NT) {
                        bv_cur = chunk_lds4(s0 + so + WB + (tw * NT + n + 1) * 512 + lane * 16);
                    }
                    const bool first_k = (k4 == 0);
                    const uint32_t magic_u = QE_MAGIC_U;
                    #pragma unroll
                    for (int rr = 0; rr < MR; ++rr) {
                        qe_mma_magic_s8(
                            d[rr][n][0], d[rr][n][1], d[rr][n][2], d[rr][n][3],
                            a0[rr][0], a0[rr][1], a0[rr][2], a0[rr][3], bv.x, bv.y, first_k, magic_u
                        );
                        qe_mma_magic_s8(
                            d[rr][n][0], d[rr][n][1], d[rr][n][2], d[rr][n][3],
                            a1[rr][0], a1[rr][1], a1[rr][2], a1[rr][3], bv.z, bv.w, false, magic_u
                        );
                    }
                }
                chunk_bar_arrive_lane0(empty + ci * 8, lane);
                if (++ci == NS) { ci = 0; cs++; }
                if (k_issued < NK) { issue((k4 + NS - 1) & 3); ++k_issued; }
            }

            const uint32_t rbase = rec + (kg & 3) * RB;
            float xv0[NT], xv1[NT];
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int rel = (tw * NT + n) * 8 + 2 * c;
                const uint2 q = chunk_lds2(rbase + ROWS * 4 + rel * 4);
                xv0[n] = __uint_as_float(q.x);
                xv1[n] = __uint_as_float(q.y);
            }
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const uint2 osv = chunk_lds2(rbase + (rw * MR + rr) * 64 + r * 8);
                const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
                const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const float x0 = xv0[n], x1 = xv1[n];
                    f[rr][n][0] += qe_term_magic(d[rr][n][0], x0, os0.x, os0.y);
                    f[rr][n][1] += qe_term_magic(d[rr][n][1], x1, os0.x, os0.y);
                    f[rr][n][2] += qe_term_magic(d[rr][n][2], x0, os1.x, os1.y);
                    f[rr][n][3] += qe_term_magic(d[rr][n][3], x1, os1.x, os1.y);
                }
            }
        }

        if (!is_ksplit) {
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr) {
                const int tile = tile0 + rw * MR + rr;
                const int row0 = tile * 16 + r;
                const int row1 = row0 + 8;
                const float gr0 = __ldg(GRID + row0);
                const float gr1 = __ldg(GRID + row1);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                    if (tok0 >= m_pad) continue;
                    const float2 s2 = __ldg(reinterpret_cast<const float2*>(sx + tok0));
                    if (glu == 1) {
                        const int ffn_col = tile * 8 + r;
                        if (tok0 < M) {
                            Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half(f[rr][n][0], gr0, s2.x, f[rr][n][2], gr1, s2.x);
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half(f[rr][n][1], gr0, s2.y, f[rr][n][3], gr1, s2.y);
                        }
                    } else if (glu == 2) {
                        const int ffn_col = tile * 8 + r;
                        if (tok0 < M) {
                            qe_glu_split_store(Y, tok0, rows, ffn_col, f[rr][n][0], gr0, s2.x, f[rr][n][2], gr1, s2.x);
                        }
                        if (tok0 + 1 < M) {
                            qe_glu_split_store(Y, tok0 + 1, rows, ffn_col, f[rr][n][1], gr0, s2.y, f[rr][n][3], gr1, s2.y);
                        }
                    } else {
                        if (tok0 < M) {
                            Y[(size_t)tok0 * rows + row0] = __float2half((float)(int32_t)f[rr][n][0] * (gr0 * s2.x));
                            Y[(size_t)tok0 * rows + row1] = __float2half((float)(int32_t)f[rr][n][2] * (gr1 * s2.x));
                        }
                        if (tok0 + 1 < M) {
                            Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((float)(int32_t)f[rr][n][1] * (gr0 * s2.y));
                            Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((float)(int32_t)f[rr][n][3] * (gr1 * s2.y));
                        }
                    }
                }
            }
        } else {
            // Coalesced uint4 workspace: [piece][MR*NT][256 threads] uint4 — a uint4 holds four magic
            // fixed-point accumulators, so the cross-piece K-split reduction is an EXACT integer add
            // (bit-identical to the single-piece path and to warpsplit/tc_fast).
            constexpr int NELEM = MR * NT;
            uint4* ws4 = reinterpret_cast<uint4*>(ws);
            #pragma unroll
            for (int rr = 0; rr < MR; ++rr)
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int elem = rr * NT + n;
                    ws4[((size_t)k_idx * NELEM + elem) * 256 + tid] =
                        make_uint4(f[rr][n][0], f[rr][n][1], f[rr][n][2], f[rr][n][3]);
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
                    const float gr0 = __ldg(GRID + row0);
                    const float gr1 = __ldg(GRID + row1);
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        const int tok0 = (tok_nt0 + tw * NT + n) * 8 + 2 * c;
                        if (tok0 >= m_pad) continue;
                        const int elem = rr * NT + n;
                        uint32_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
                        for (int p = 0; p < k_q; ++p) {
                            const uint4* p_ws = ws4 + ((size_t)(tail_i * k_q + p) * NELEM + elem) * 256 + tid;
                            const uint4 v = __ldcg(p_ws);
                            acc0 += v.x; acc1 += v.y; acc2 += v.z; acc3 += v.w;
                        }
                        const float2 s2 = __ldg(reinterpret_cast<const float2*>(sx + tok0));
                        if (glu == 1) {
                            const int ffn_col = tile * 8 + r;
                            if (tok0 < M) {
                                Y[(size_t)tok0 * GL_N_FF + ffn_col] = qe_glu_half(acc0, gr0, s2.x, acc2, gr1, s2.x);
                            }
                            if (tok0 + 1 < M) {
                                Y[(size_t)(tok0 + 1) * GL_N_FF + ffn_col] = qe_glu_half(acc1, gr0, s2.y, acc3, gr1, s2.y);
                            }
                        } else if (glu == 2) {
                            const int ffn_col = tile * 8 + r;
                            if (tok0 < M) {
                                qe_glu_split_store(Y, tok0, rows, ffn_col, acc0, gr0, s2.x, acc2, gr1, s2.x);
                            }
                            if (tok0 + 1 < M) {
                                qe_glu_split_store(Y, tok0 + 1, rows, ffn_col, acc1, gr0, s2.y, acc3, gr1, s2.y);
                            }
                        } else {
                            if (tok0 < M) {
                                Y[(size_t)tok0 * rows + row0] = __float2half((float)(int32_t)acc0 * (gr0 * s2.x));
                                Y[(size_t)tok0 * rows + row1] = __float2half((float)(int32_t)acc2 * (gr1 * s2.x));
                            }
                            if (tok0 + 1 < M) {
                                Y[(size_t)(tok0 + 1) * rows + row0] = __float2half((float)(int32_t)acc1 * (gr0 * s2.y));
                                Y[(size_t)(tok0 + 1) * rows + row1] = __float2half((float)(int32_t)acc3 * (gr1 * s2.y));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}
void launch_gemm_q4tcqe_prefill(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    bool use256, int glu, cudaStream_t stream) {
    if (!g_qe_ticket || !g_qe_flags || !g_qe_ws) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            q4tc_check_cuda(cudaErrorStreamCaptureInvalidated, "glimmer_q4tcqe_init must be called before CUDA graph capture");
        }
        glimmer_q4tcqe_init(stream);
    }
    const bool small = (M < 128);
    const int rows_sel = small ? 128 : (use256 ? 256 : 128);
    const int ntc_sel = small ? 8 : (use256 ? 8 : 16);
    const int ntb = (total_nt + ntc_sel - 1) / ntc_sel;
    const int max_k = ((cols / GL_GROUP / 2) < 16) ? (cols / GL_GROUP / 2) : 16;
    const int cta_tiles_sel = small ? 8 : (use256 ? 16 : 8);
    const int nrb = n_tiles / cta_tiles_sel;
    const int n_units = nrb * ntb;
    const int rem = n_units % g_qe_sms;
    int k_q = 1;
    if (rem > 0 && max_k >= 2) {
        const int full_rounds = (n_units - rem) / g_qe_sms;
        const double full_cost = (double)full_rounds * (double)(cols / GL_GROUP);
        double best_cost = full_cost + (double)(cols / GL_GROUP);   // k = 1
        for (int k = 2; k <= max_k; ++k) {
            if (rem * k > 512) break;
            const int piece_waves = (rem * k + g_qe_sms - 1) / g_qe_sms;
            const double piece_groups = (double)(((cols / GL_GROUP) + k - 1) / k) + 4.0;
            const double cost = full_cost + (double)piece_waves * piece_groups;
            if (cost < best_cost - 1e-9) {
                best_cost = cost;
                k_q = k;
            }
        }
    }
    static int qe_kq_env = -2, qe_rgrp_env = -2;
    if (qe_kq_env == -2) {
        const char* e = getenv("GLIMMER_QE_KQ");
        qe_kq_env = (e && e[0]) ? atoi(e) : -1;
        const char* r = getenv("GLIMMER_QE_RGRP");
        qe_rgrp_env = (r && r[0]) ? atoi(r) : -1;
    }
    if (qe_kq_env > 0 && rem > 0 && qe_kq_env <= 16) k_q = qe_kq_env;
    const int tail_cnt = (k_q > 1) ? rem : 0;
    const int full_units = n_units - tail_cnt;
    const int total_work = full_units + tail_cnt * k_q;
    const int grid = (total_work < g_qe_sms) ? total_work : g_qe_sms;
    int rgrp = (int)((3u << 20) / ((size_t)rows_sel * (size_t)cols / 2));
    if (qe_rgrp_env > 0) rgrp = qe_rgrp_env;
    if (small) {
        constexpr int RW = 4, TW = 2, MR = 2, NT = 4, NS = 7;
        constexpr int ROWS = RW * MR * 16;
        constexpr int TOK = TW * NT * 8;
        constexpr int ST = ROWS * 32 + TOK * 64;
        constexpr int RB = ROWS * 4 + TOK * 4;
        constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
        gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
            (const uint4*)W, (const uint2*)OS, (const float*)GRID,
            (const uint4*)xq, (const float*)xs, sx, (half*)Y,
            M, rows, cols / GL_GROUP, m_pad,
            g_qe_ticket, g_qe_flags, g_qe_ws,
            n_units, full_units, k_q, total_work,
            nrb, ntb, rgrp, glu
        );
    } else if (use256) {
        constexpr int RW = 4, TW = 2, MR = 4, NT = 4, NS = 7;
        constexpr int ROWS = RW * MR * 16;
        constexpr int TOK = TW * NT * 8;
        constexpr int ST = ROWS * 32 + TOK * 64;
        constexpr int RB = ROWS * 4 + TOK * 4;
        constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
        gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
            (const uint4*)W, (const uint2*)OS, (const float*)GRID,
            (const uint4*)xq, (const float*)xs, sx, (half*)Y,
            M, rows, cols / GL_GROUP, m_pad,
            g_qe_ticket, g_qe_flags, g_qe_ws,
            n_units, full_units, k_q, total_work,
            nrb, ntb, rgrp, glu
        );
    } else {
        constexpr int RW = 4, TW = 2, MR = 2, NT = 8, NS = 7;
        constexpr int ROWS = RW * MR * 16;
        constexpr int TOK = TW * NT * 8;
        constexpr int ST = ROWS * 32 + TOK * 64;
        constexpr int RB = ROWS * 4 + TOK * 4;
        constexpr int SMEM_BYTES = NS * ST + 2 * NS * 8 + 4 * RB;
        gemm_q4tcqe_prefill_kernel<RW, TW, MR, NT, NS><<<grid, 256, SMEM_BYTES, stream>>>(
            (const uint4*)W, (const uint2*)OS, (const float*)GRID,
            (const uint4*)xq, (const float*)xs, sx, (half*)Y,
            M, rows, cols / GL_GROUP, m_pad,
            g_qe_ticket, g_qe_flags, g_qe_ws,
            n_units, full_units, k_q, total_work,
            nrb, ntb, rgrp, glu
        );
    }
    q4tc_check_cuda(cudaGetLastError(), "gemm_q4tcqe_prefill_kernel launch");
}

// Explicit instantiations for the prefill specializations also used by
// glimmer_q4tcqe_init (cudaFuncSetAttribute) in dispatch.cu.
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 4, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 2, 8, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
template __global__ void gemm_q4tcqe_prefill_kernel<4, 2, 4, 4, 7>(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);
