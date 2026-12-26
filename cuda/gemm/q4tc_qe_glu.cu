#include "common.cuh"

// Q4TC-QE M==1 GEMV kernel (glu / glu_split epilogue) and its launch wrapper.

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
gemv_q4tcqe_dp4a_kernel(
    const uint4* __restrict__ W,
    const uint2* __restrict__ OS,
    const float* __restrict__ GRID,
    const uint4* __restrict__ xq_m1,
    const float* __restrict__ xs,
    const float* __restrict__ sx,
    half* __restrict__ Y,
    int rows, int n_groups, int m_pad, int glu
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int tile = blockIdx.x * WARPS + warp;
    if (tile * 16 >= rows) return;

    const size_t tile_w_base  = (size_t)tile * n_groups * 128 + lane;
    const size_t tile_os_base = (size_t)tile * n_groups * 8 + r;

    uint32_t f0 = (uint32_t)(-(int64_t)n_groups * (int64_t)QE_MAGIC_U);
    uint32_t f1 = f0;

    uint4 next0 = W[tile_w_base + 0];
    uint4 next1 = W[tile_w_base + 32];
    uint4 next2 = W[tile_w_base + 64];
    uint4 next3 = W[tile_w_base + 96];

    for (int g = 0; g < n_groups; ++g) {
        const uint4 q0 = next0, q1 = next1, q2 = next2, q3 = next3;
        if (g + 1 < n_groups) {
            const size_t nw = tile_w_base + (size_t)(g + 1) * 128;
            next0 = W[nw + 0];
            next1 = W[nw + 32];
            next2 = W[nw + 64];
            next3 = W[nw + 96];
        }

        const uint4* xg = xq_m1 + (size_t)g * 16 + c * 4;
        const uint4 x0 = xg[0], x1 = xg[1], x2 = xg[2], x3 = xg[3];

        int d0 = 0, d1 = 0;
        #define QE_DP4A(w_val, x_val) do { \
            uint32_t a0 = (w_val) & 0x0F0F0F0Fu; \
            uint32_t a1 = (w_val) & 0xF0F0F0F0u; \
            d0 = __dp4a((int)a0, (int)(x_val), d0); \
            d1 = __dp4a((int)a1, (int)(x_val), d1); \
        } while (0)
        QE_DP4A(q0.x, x0.x); QE_DP4A(q0.y, x0.y); QE_DP4A(q0.z, x0.z); QE_DP4A(q0.w, x0.w);
        QE_DP4A(q1.x, x1.x); QE_DP4A(q1.y, x1.y); QE_DP4A(q1.z, x1.z); QE_DP4A(q1.w, x1.w);
        QE_DP4A(q2.x, x2.x); QE_DP4A(q2.y, x2.y); QE_DP4A(q2.z, x2.z); QE_DP4A(q2.w, x2.w);
        QE_DP4A(q3.x, x3.x); QE_DP4A(q3.y, x3.y); QE_DP4A(q3.z, x3.z); QE_DP4A(q3.w, x3.w);
        #undef QE_DP4A

        d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
        d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
        d1 += __shfl_xor_sync(0xffffffffu, d1, 1);

        if (c == 0) {
            const uint2 osv = OS[tile_os_base + (size_t)g * 8];
            const float2 os0 = __half22float2(*reinterpret_cast<const half2*>(&osv.x));
            const float2 os1 = __half22float2(*reinterpret_cast<const half2*>(&osv.y));
            const float xsv = xs[(size_t)g * m_pad];
            f0 += qe_term_f32(d0, xsv, os0.x, os0.y);
            f1 += qe_term_f32(d1, xsv, os1.x, os1.y);
        }
    }

    if (c == 0) {
        const float tok_sc = sx[0];
        const int base_row = tile * 16 + r;
        if (glu == 1) {
            Y[tile * 8 + r] = qe_glu_half(f0, GRID[base_row], tok_sc, f1, GRID[base_row + 8], tok_sc);
        } else if (glu == 2) {
            qe_glu_split_store(Y, 0, rows, tile * 8 + r, f0, GRID[base_row], tok_sc, f1, GRID[base_row + 8], tok_sc);
        } else {
            Y[base_row]     = __float2half((float)(int32_t)f0 * (GRID[base_row]     * tok_sc));
            Y[base_row + 8] = __float2half((float)(int32_t)f1 * (GRID[base_row + 8] * tok_sc));
        }
    }
}

void launch_gemv_q4tcqe_dp4a(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int rows, int n_groups, int m_pad, int warps, int glu, cudaStream_t stream) {
    if (warps == 8) {
        const int grid = (rows / 16 + warps - 1) / warps;
        gemv_q4tcqe_dp4a_kernel<8><<<grid, warps * 32, 0, stream>>>(
            (const uint4*)W, (const uint2*)OS, (const float*)GRID,
            (const uint4*)xq, (const float*)xs, sx, (half*)Y,
            rows, n_groups, m_pad, glu);
    } else {
        q4tc_check_cuda(cudaErrorInvalidValue, "launch_gemv_q4tcqe_dp4a: unsupported warps");
    }
}
