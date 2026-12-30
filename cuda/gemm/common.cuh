#pragma once
// cuda/gemm/common.cuh -- shared GEMM device helpers, QE constants, cross-TU
// state, and non-templated launch_* declarations for cuda/gemm/*.cu.
//
// Device helpers are `static __device__ __forceinline__` so each translation
// unit gets its own internal-linkage copy (no duplicate-symbol link errors).
// State is declared `extern` here and defined exactly once in dispatch.cu.
// launch_* wrappers are non-templated and defined beside their kernels in
// the defining .cu, so dispatch.cu needs no kernel template definitions.

#include "glimmer_common.cuh"
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>

// Shared host-side GEMM state (defined once in dispatch.cu).
extern unsigned* g_q4tc_ticket;
extern float*    g_q4tc_ws;
extern int       g_q4tc_sms;
extern unsigned* g_qe_ticket;
extern unsigned* g_qe_flags;
extern int32_t*  g_qe_ws;
extern int       g_qe_sms;

static inline void q4tc_check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "FATAL CUDA error in %s: %s (%d)\n", what, cudaGetErrorString(err), (int)err);
        std::abort();
    }
}

// ============================================================================
// Shared device helpers (moved verbatim from cuda/glimmer_gemm.cu)
// ============================================================================

static __device__ __forceinline__ void cp_async_ca_16(void* dst_smem, const void* src_glob) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(src_glob));
}

static __device__ __forceinline__ uint4 ldg_cg_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 ldg_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t chunk_smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
static __device__ __forceinline__ void chunk_cp16_pred(uint32_t s, const void* g, bool valid) {
    const int src_bytes = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(g), "r"(src_bytes) : "memory");
}
static __device__ __forceinline__ uint4 chunk_lds4(uint32_t s) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(s));
    return v;
}
static __device__ __forceinline__ uint2 chunk_lds2(uint32_t s) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(s));
    return v;
}
static __device__ __forceinline__ void chunk_bar_init(uint32_t a, int n) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory");
}
static __device__ __forceinline__ void chunk_bar_inval(uint32_t addr) {
    asm volatile("mbarrier.inval.shared.b64 [%0];\n" :: "r"(addr) : "memory");
}
static __device__ __forceinline__ void chunk_bar_wait(uint32_t a, uint32_t par) {
    uint32_t ok;
    do {
        asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }\n"
            : "=r"(ok) : "r"(a), "r"(par) : "memory");
    } while (!ok);
}
static __device__ __forceinline__ void chunk_bar_arrive(uint32_t a) {
    [[maybe_unused]] unsigned long long z;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];\n" : "=l"(z) : "r"(a) : "memory");
}
static __device__ __forceinline__ void chunk_bar_arrive_lane0(uint32_t a, int lane) {
    [[maybe_unused]] unsigned long long z;
    asm volatile("{ .reg .pred p; setp.eq.u32 p, %2, 0; @p mbarrier.arrive.shared.b64 %0, [%1]; }\n"
        : "=l"(z) : "r"(a), "r"(lane) : "memory");
}
static __device__ __forceinline__ void chunk_bar_sent(uint32_t a) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" :: "r"(a) : "memory");
}

static constexpr uint32_t QE_MAGIC_U = 0x4B400000u;
static constexpr float    QE_MAGIC_F = 12582912.0f;

// Single source of truth for every Q4TC_QE persistent kernel shape
// <RW, TW, MR, NT, NS>: glimmer_q4tcqe_init registers exactly these entries
// (dispatch.cu), launch_q4tcqe_persistent_cfg refuses to launch any shape not
// in this list (static_assert), and each entry has one explicit instantiation
// across q4tc_qe_prefill.cu / q4tc_qe_decode_persistent.cu.
struct QePersistentShape {
    int rw, tw, mr, nt, ns;
    const char* name;
};

constexpr QePersistentShape QE_PERSISTENT_SHAPES[] = {
    {4, 2, 2, 8, 7,  "cudaFuncSetAttribute(prefill_128x128)"},
    {4, 2, 4, 4, 7,  "cudaFuncSetAttribute(prefill_256x64)"},
    {4, 2, 2, 4, 11, "cudaFuncSetAttribute(decode_128x64)"},
    {4, 2, 4, 3, 8,  "cudaFuncSetAttribute(decode_256x48)"},
    {4, 2, 2, 3, 11, "cudaFuncSetAttribute(decode_128x48)"},
    {8, 1, 2, 5, 8,  "cudaFuncSetAttribute(decode_256x40)"},
    {8, 1, 1, 5, 11, "cudaFuncSetAttribute(decode_128x40)"},
    {4, 2, 4, 2, 9,  "cudaFuncSetAttribute(decode_256x32)"},
    {4, 2, 4, 1, 10, "cudaFuncSetAttribute(decode_256x16)"},
};
constexpr int QE_PERSISTENT_SHAPE_COUNT =
    (int)(sizeof(QE_PERSISTENT_SHAPES) / sizeof(QE_PERSISTENT_SHAPES[0]));

constexpr bool qe_persistent_shape_registered(int rw, int tw, int mr, int nt, int ns) {
    for (int i = 0; i < QE_PERSISTENT_SHAPE_COUNT; ++i) {
        const QePersistentShape& s = QE_PERSISTENT_SHAPES[i];
        if (s.rw == rw && s.tw == tw && s.mr == mr && s.nt == nt && s.ns == ns) return true;
    }
    return false;
}

constexpr int qe_persistent_smem_bytes(int rw, int tw, int mr, int nt, int ns) {
    const int rows = rw * mr * 16;
    const int tok = tw * nt * 8;
    const int st = rows * 32 + tok * 64;
    const int rb = rows * 4 + tok * 4;
    return ns * st + 2 * ns * 8 + 4 * rb;
}

static __device__ __forceinline__ uint32_t qe_term_u32(int mma_d, int xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf((float)xsum, o, (float)mma_d), sog, QE_MAGIC_F));
}
static __device__ __forceinline__ uint32_t qe_term_f32(int mma_d, float xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf(xsum, o, (float)mma_d), sog, QE_MAGIC_F));
}

static __device__ __forceinline__ half qe_glu_half(uint32_t fg, float grg, float sxg, uint32_t fu, float gru, float sxu) {
    const float g = (float)(int32_t)fg * (grg * sxg);
    const float u = (float)(int32_t)fu * (gru * sxu);
    const half gh = __float2half(g), uh = __float2half(u);
    const float gf = __half2float(gh), uf = __half2float(uh);
    return __float2half((gf / (1.0f + __expf(-gf))) * uf);
}

static __device__ __forceinline__ half qe_glu_half_f(float fg, float grg, float sxg, float fu, float gru, float sxu) {
    const float g = fg * (grg * sxg);
    const float u = fu * (gru * sxu);
    const half gh = __float2half(g), uh = __float2half(u);
    const float gf = __half2float(gh), uf = __half2float(uh);
    return __float2half((gf / (1.0f + __expf(-gf))) * uf);
}

static __device__ __forceinline__ void qe_glu_split_store_f(
    half* __restrict__ Y, int tok, int rows, int ffn_col,
    float fg, float grg, float sxg, float fu, float gru, float sxu
) {
    const int up_off = rows >> 1;
    Y[(size_t)tok * rows + ffn_col]          = __float2half(fg * (grg * sxg));
    Y[(size_t)tok * rows + up_off + ffn_col] = __float2half(fu * (gru * sxu));
}

// Deinterleaved GLU write for LoRA-capable ffn_gu: standard [M, 2*n_ff] layout (gate rows
// [0,n_ff), up rows [n_ff,2*n_ff)) identical to a non-interleaved pack so LoRA row slices
// apply directly and glimmer_swiglu_to_qe produces the exact same gated activations.
static __device__ __forceinline__ void qe_glu_split_store(
    half* __restrict__ Y, int tok, int rows, int ffn_col,
    uint32_t fg, float grg, float sxg, uint32_t fu, float gru, float sxu
) {
    const int up_off = rows >> 1;
    Y[(size_t)tok * rows + ffn_col]          = __float2half((float)(int32_t)fg * (grg * sxg));
    Y[(size_t)tok * rows + up_off + ffn_col] = __float2half((float)(int32_t)fu * (gru * sxu));
}

static __device__ __forceinline__ uint32_t qe_term_magic(uint32_t d, float xsum, float o, float sog) {
    return __float_as_uint(fmaf(fmaf(xsum, o, __uint_as_float(d) - QE_MAGIC_F), sog, QE_MAGIC_F));
}

// Magic-biased mma.m16n8k32.s8.s8: first k32 chunk loads the magic bias directly through the
// C operand (no per-group 64-register d init MOVs); subsequent chunks accumulate in place.
static __device__ __forceinline__ void qe_mma_magic_s8(
    uint32_t &d0, uint32_t &d1, uint32_t &d2, uint32_t &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, bool first, uint32_t magic
) {
    if (first) {
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};\n"
            : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(magic)
        );
    } else {
        asm(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

// ============================================================================
// Internal non-templated launch_* declarations (definitions in defining .cu)
// ============================================================================

extern "C" void glimmer_q4tcqe_init(cudaStream_t stream);

// Prefill kernel declaration (definition in q4tc_qe_prefill.cu); needed so
// glimmer_q4tcqe_init can set attributes on its specializations.
template <int RW, int TW, int MR, int NT, int NS>
__global__ void gemm_q4tcqe_prefill_kernel(
    const uint4* __restrict__ W, const uint2* __restrict__ OS, const float* __restrict__ GRID,
    const uint4* __restrict__ xq4, const float* __restrict__ xs, const float* __restrict__ sx,
    half* __restrict__ Y, int M, int rows, int n_groups, int m_pad,
    unsigned* __restrict__ ticket, unsigned* __restrict__ flags, int32_t* __restrict__ ws,
    int n_units, int full_units, int k_q, int total_work, int nrb, int ntb, int rgrp, int glu);

void launch_gemv_q4g256_dp4a(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int warps, cudaStream_t stream);
void launch_gemv_q4g256_dp4a_warpsplit(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, cudaStream_t stream);
void launch_gemm_q4g256_tc_smallm(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int tn, cudaStream_t stream);
void launch_gemm_q4g256_tc_warpsplit(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int n_tiles, int tn, cudaStream_t stream);
void launch_gemm_q4g256_tc_fast(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int n_groups, int n_slabs, int gps, int m_pad,
    int warps, int tn, bool single_slab, bool db, int mb, bool ilp_b,
    cudaStream_t stream);
void launch_chunk_variant(const void* W, const void* S, const void* Z,
    const void* xq, const float* ratios, const float* scales, const void* sums,
    void* Y, int M, int rows, int cols, int n_groups, int n_slabs, int gps, int m_pad,
    int total_nt, int n_tiles, int shape, bool multi_slab, bool use_ws,
    cudaStream_t stream);

void launch_gemv_q4tcqe_dp4a(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int rows, int n_groups, int m_pad, int warps, int glu, cudaStream_t stream);
void launch_gemv_q4tcqe_dp4a_warpsplit(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int rows, int n_groups, int m_pad, cudaStream_t stream);
void launch_gemm_q4tcqe_tc_warpsplit(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int n_groups, int m_pad, int tn, int glu, cudaStream_t stream);
void launch_gemm_q4tcqe_tc_fast(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int n_groups, int m_pad, int warps, int tn, int glu,
    cudaStream_t stream);
void launch_gemm_q4tcqe_prefill(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    bool use256, int glu, cudaStream_t stream);
void launch_gemm_q4tcqe_decode_persistent(const void* W, const void* OS, const void* GRID,
    const void* xq, const void* xs, const float* sx, void* Y,
    int M, int rows, int cols, int m_pad, int total_nt, int n_tiles,
    int shape_tok, int glu, cudaStream_t stream);
