#include "dflash/common.cuh"

// Double-buffered cp.async Tensor-Core FP16 GEMM for conv_proj [1664, 6656]
// and selector_hidden [256, 6656]. Grid: (ceil(M/16), ceil(rows/16)), Block: 128 (4 warps split K).
// Each warp issues 2x16-byte cp.async loads for X and W per stage, overlapping
// global DRAM latency with the 4 mma.sync.m16n8k16 instructions of the prior stage.

__device__ __forceinline__ void df_cp_async_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ void df_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void df_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__global__ void __launch_bounds__(128, 4)
dflash_f16_tc_gemm_kernel(
    const half* __restrict__ W,
    const half* __restrict__ X,
    float* __restrict__ Y,
    int M, int rows, int cols
) {
    const int t_blk = blockIdx.x * 16;
    const int r_blk = blockIdx.y * 16;
    const int tid   = threadIdx.x; // 0..127
    const int warp  = tid >> 5;    // 0..3 -> splits K
    const int lane  = tid & 31;
    const int r     = lane >> 2;   // 0..7
    const int c     = lane & 3;    // 0..3

    // Double-buffered SMEM: 2 * 2 * 4 * 16 * 40 * 2B = 20 KB + 4 KB s_out = 24 KB.
    // Row stride 40 halfs (80 B) is 16-byte aligned for cp.async.cg and avoids bank conflicts.
    __shared__ __align__(16) half s_X[2][4][16][40];
    __shared__ __align__(16) half s_W[2][4][16][40];

    float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f;
    float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f;

    const int k_first = warp * 32;
    const int n_iters = (cols > k_first) ? ((cols - k_first + 127) >> 7) : 0;
    const int ri0 = lane >> 2;         // 0..7
    const int ri1 = ri0 + 8;           // 8..15
    const int ki  = (lane & 3) << 3;   // 0, 8, 16, 24 (16 bytes each)
    const int gt0 = t_blk + ri0;
    const int gt1 = t_blk + ri1;
    const int gr0 = r_blk + ri0;
    const int gr1 = r_blk + ri1;

    // Precompute valid row predicates (cols is a multiple of 32 for 6656).
    const bool vx0 = (gt0 < M);
    const bool vx1 = (gt1 < M);
    const bool vw0 = (gr0 < rows);
    const bool vw1 = (gr1 < rows);

    if (n_iters > 0) {
        const int kb = k_first;
        const bool vk = (kb + ki + 8 <= cols);
        df_cp_async_16(&s_X[0][warp][ri0][ki], X + (size_t)(vx0 ? gt0 : 0) * cols + kb + ki, vx0 && vk);
        df_cp_async_16(&s_X[0][warp][ri1][ki], X + (size_t)(vx1 ? gt1 : 0) * cols + kb + ki, vx1 && vk);
        df_cp_async_16(&s_W[0][warp][ri0][ki], W + (size_t)(vw0 ? gr0 : 0) * cols + kb + ki, vw0 && vk);
        df_cp_async_16(&s_W[0][warp][ri1][ki], W + (size_t)(vw1 ? gr1 : 0) * cols + kb + ki, vw1 && vk);
        df_cp_async_commit();
    }

    for (int it = 0; it < n_iters; ++it) {
        const int cur = it & 1;
        const int nxt = cur ^ 1;
        const bool has_nxt = (it + 1 < n_iters);

        if (has_nxt) {
            const int kb = k_first + (it + 1) * 128;
            const bool vk = (kb + ki + 8 <= cols);
            df_cp_async_16(&s_X[nxt][warp][ri0][ki], X + (size_t)(vx0 ? gt0 : 0) * cols + kb + ki, vx0 && vk);
            df_cp_async_16(&s_X[nxt][warp][ri1][ki], X + (size_t)(vx1 ? gt1 : 0) * cols + kb + ki, vx1 && vk);
            df_cp_async_16(&s_W[nxt][warp][ri0][ki], W + (size_t)(vw0 ? gr0 : 0) * cols + kb + ki, vw0 && vk);
            df_cp_async_16(&s_W[nxt][warp][ri1][ki], W + (size_t)(vw1 ? gr1 : 0) * cols + kb + ki, vw1 && vk);
            df_cp_async_commit();
            df_cp_async_wait<1>();
        } else {
            df_cp_async_wait<0>();
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int dk = ks * 16;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_W[cur][warp][r][dk + 2 * c]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_W[cur][warp][r + 8][dk + 2 * c]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_W[cur][warp][r][dk + 2 * c + 8]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_W[cur][warp][r + 8][dk + 2 * c + 8]);

            uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_X[cur][warp][r][dk + 2 * c]);
            uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_X[cur][warp][r][dk + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d00), "+f"(d01), "+f"(d02), "+f"(d03)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01)
            );

            uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_X[cur][warp][r + 8][dk + 2 * c]);
            uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_X[cur][warp][r + 8][dk + 2 * c + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(d10), "+f"(d11), "+f"(d12), "+f"(d13)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11)
            );
        }
        __syncwarp();
    }

    __shared__ float s_out[4][16][16];
    s_out[warp][r][2 * c]             = d00;
    s_out[warp][r][2 * c + 1]         = d01;
    s_out[warp][r + 8][2 * c]         = d02;
    s_out[warp][r + 8][2 * c + 1]     = d03;
    s_out[warp][r][8 + 2 * c]         = d10;
    s_out[warp][r][8 + 2 * c + 1]     = d11;
    s_out[warp][r + 8][8 + 2 * c]     = d12;
    s_out[warp][r + 8][8 + 2 * c + 1] = d13;
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = it * 128 + tid;
        const int ri = idx >> 4;
        const int ti = idx & 15;
        const int gr = r_blk + ri;
        const int gt = t_blk + ti;
        if (gr < rows && gt < M) {
            Y[(size_t)gt * rows + gr] =
                s_out[0][ri][ti] + s_out[1][ri][ti] + s_out[2][ri][ti] + s_out[3][ri][ti];
        }
    }
}

extern "C" void glimmer_dflash_f16_gemm(
    const void* W, const void* X, float* Y, int M, int rows, int cols, cudaStream_t stream
) {
    dim3 grid((M + 15) / 16, (rows + 15) / 16);
    dflash_f16_tc_gemm_kernel<<<grid, 128, 0, stream>>>((const half*)W, (const half*)X, Y, M, rows, cols);
}
