#pragma once
// cuda/attn/common.cuh -- shared attention device helpers, FA8 constants,
// cross-TU state, and kernel declarations for cuda/attn/*.cu.
//
// Device helpers are `static __device__ __forceinline__` so each translation
// unit gets its own internal-linkage copy (no duplicate-symbol link errors).
// Global state is declared `extern` here and defined exactly once in
// dispatch.cu; kernel declarations below let dispatch.cu launch / set
// attributes on kernels defined in the other units.

#include "glimmer_common.cuh"

// Shared host-side attention state (defined once in dispatch.cu).
extern unsigned* g_prefill_ticket;
extern unsigned* g_fa8_ticket;
extern unsigned* g_fa8_flags;
extern int       g_attn_sms;

// ============================================================================
// Shared KV helpers (moved verbatim from cuda/glimmer_attn.cu)
// ============================================================================

static __device__ __forceinline__ bool key_visible(const TokenMeta& tm, int k, int is_swa) {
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
static __device__ __forceinline__ int compact_ord_to_slot(const TokenMeta& tm, int ord, int base_kv) {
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

static __device__ __forceinline__ float load_kv_elem_swa(
    const uint8_t* __restrict__ kv_pool,
    int swa_slot, int layer_idx, int n_layers, int hkv, int k, int d, bool is_v, int swa_q4
) {
    const int ring_pos = k % (33 * KV_SWA_PAGE);
    const int p = ring_pos / KV_SWA_PAGE;
    const int off = ring_pos % KV_SWA_PAGE;
    if (swa_q4) {
        const size_t head_base = ((size_t)(swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_Q4_1_LAYER_BYTES
                               + (size_t)hkv * KV_SWA_Q4_1_HEAD_BYTES;
        const uint8_t* qs = kv_pool + head_base + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0);
        const half2*   dm = (const half2*)(kv_pool + head_base + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0) + KV_SWA_Q4_1_QS_BYTES);
        const int g = d >> 5;
        const int sub = d & 31;
        const uint8_t byte = qs[off * 64 + g * 16 + (sub & 15)];
        const int q = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
        const float2 dmf = __half22float2(dm[off * 4 + g]);
        return fmaf(dmf.x, (float)q, dmf.y);
    }
    const size_t head_base = ((size_t)(swa_slot * 33 + p) * n_layers + layer_idx) * KV_SWA_LAYER_BYTES
                           + (size_t)hkv * KV_SWA_HEAD_BYTES;
    const int8_t* qs = (const int8_t*)(kv_pool + head_base + (is_v ? 8192 : 0));
    const half*   ds = (const half*)(kv_pool + head_base + 16384 + (is_v ? 512 : 0));
    const float sc = __half2float(ds[off * 4 + (d >> 5)]);
    return (float)qs[off * 128 + d] * sc;
}

static __device__ __forceinline__ float load_kv_elem_global(
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    int page_off, int layer_idx, int n_layers, int hkv, int k, int d, bool is_v
) {
    const int lp = k / KV_GLOBAL_PAGE;
    const int off = k % KV_GLOBAL_PAGE;
    const int pp = page_tbl[page_off + lp];
    const size_t head_base = ((size_t)pp * n_layers + layer_idx) * KV_GLOBAL_LAYER_BYTES
                           + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                           + global_kv_tile_off(off);
    const int tk = off & 63;
    const uint8_t* qs = kv_pool + head_base + (is_v ? KV_GLOBAL_T_VQS_OFF : KV_GLOBAL_T_KQS_OFF);
    const uint4    r4 = reinterpret_cast<const uint4*>(kv_pool + head_base + (is_v ? KV_GLOBAL_T_VDM_OFF : KV_GLOBAL_T_KDM_OFF))[tk];
    const float    S_over_256 = global_kv_rec_scale_u4(r4) * (1.0f / 256.0f);
    const int g = d >> 5;
    const int sub = d & 31;
    const uint8_t byte = qs[tk * 64 + g * 16 + (sub & 15)];
    const int q = (sub < 16) ? (byte & 0x0F) : (byte >> 4);
    const uint32_t rg = (g == 0) ? r4.x : (g == 1) ? r4.y : (g == 2) ? r4.z : r4.w;
    const float2 dmf = global_kv_decode_dm(rg, S_over_256);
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
static __device__ __forceinline__ uint32_t attn_smem_addr(const void* p) {
    uint32_t a;
    asm("{\n\t.reg .u64 u;\n\tcvta.to.shared.u64 u, %1;\n\tcvt.u32.u64 %0, u;\n}" : "=r"(a) : "l"(p));
    return a;
}

static __device__ __forceinline__ void attn_cp16_cg(uint32_t dst_smem, const void* src_glob) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst_smem), "l"(src_glob) : "memory");
}

template <int IS_SWA>
static __device__ __forceinline__ uint4 load_kv8_to_u4(
    int kb, int k_hi, int ki, int c16,
    int page_off, int swa_slot, int stage_pos0, int layer_idx, int n_layers, int hkv,
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    bool is_v, int swa_q4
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
        const int layer_bytes = swa_q4 ? KV_SWA_Q4_1_LAYER_BYTES : KV_SWA_LAYER_BYTES;
        const int head_bytes  = swa_q4 ? KV_SWA_Q4_1_HEAD_BYTES : KV_SWA_HEAD_BYTES;
        if (swa_stage != nullptr && k >= stage_pos0) {
            const int lk = k - stage_pos0;
            const int sp = lk / KV_SWA_PAGE;
            off = lk % KV_SWA_PAGE;
            src_pool = swa_stage;
            hb = (size_t)sp * layer_bytes + (size_t)hkv * head_bytes;
        } else {
            const int ring_pos = k % (33 * KV_SWA_PAGE);
            const int p = ring_pos / KV_SWA_PAGE;
            off = ring_pos % KV_SWA_PAGE;
            src_pool = kv_pool;
            hb = ((size_t)(swa_slot * 33 + p) * n_layers + layer_idx) * layer_bytes
               + (size_t)hkv * head_bytes;
        }
        if (swa_q4) {
            // Q4_1 decode, mirroring the global branch below: 8 dims/thread
            // as nibbles, half2(d, m) per 32-dim group.
            const int sub = c16 & 3;
            const uint8_t* qs = src_pool + hb + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0)
                              + off * 64 + g * 16 + ((sub & 1) * 8);
            const half2*   dm = (const half2*)(src_pool + hb + (is_v ? KV_SWA_Q4_1_PLANE_BYTES : 0) + KV_SWA_Q4_1_QS_BYTES) + off * 4;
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
                        + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                        + global_kv_tile_off(off);
        const int tk = off & 63;
        const uint8_t* qs = kv_pool + hb + (is_v ? KV_GLOBAL_T_VQS_OFF : KV_GLOBAL_T_KQS_OFF) + tk * 64 + g * 16 + ((sub & 1) * 8);
        const uint4    r4 = reinterpret_cast<const uint4*>(kv_pool + hb + (is_v ? KV_GLOBAL_T_VDM_OFF : KV_GLOBAL_T_KDM_OFF))[tk];
        const uint32_t rg = (g == 0) ? r4.x : (g == 1) ? r4.y : (g == 2) ? r4.z : r4.w;
        const float2 df = global_kv_decode_dm(rg, global_kv_rec_scale_u4(r4) * (1.0f / 256.0f));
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

// ============================================================================
// FA8 INT8 constants / device helpers (moved verbatim from cuda/glimmer_attn.cu)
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

static __device__ __forceinline__ __half2 fa8_dup(float x) { return __float2half2_rn(x); }
static __device__ __forceinline__ uint32_t fa8_hu(__half2 v) { return *reinterpret_cast<const uint32_t*>(&v); }
static __device__ __forceinline__ float fa8_hmaxf(__half2 v) { const float2 f = __half22float2(v); return fmaxf(f.x, f.y); }
static __device__ __forceinline__ __half2 fa8_h2ex2(__half2 x) {
    uint32_t y;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(y) : "r"(fa8_hu(x)));
    return *reinterpret_cast<const __half2*>(&y);
}

static __device__ __forceinline__ __half2 fa8_hadd2_rz(__half2 a, __half2 b) {
    uint32_t d;
    asm("add.rz.f16x2 %0, %1, %2;" : "=r"(d) : "r"(fa8_hu(a)), "r"(fa8_hu(b)));
    return *reinterpret_cast<const __half2*>(&d);
}

static __device__ __forceinline__ void fa8_mma_s8(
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

static __device__ __forceinline__ void fa8_mma_u8(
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

// ============================================================================
// Kernel declarations (definitions in cuda/attn/*.cu; signatures verbatim)
// ============================================================================

template <int IS_SWA>
__global__ void
gqa16_prefill_v2_kernel(
    const half* __restrict__ Q,          // [M, 32, 128]
    const uint8_t* __restrict__ kv_pool,
    const uint8_t* __restrict__ swa_stage,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,  // [M]
    half* __restrict__ out,              // [M, 32, 128]
    int M, int stage_pos0, int layer_idx, int n_layers, float kq_scale,
    unsigned* __restrict__ ticket, int n_work, int swa_q4
);

template <int IS_SWA>
__global__ void
gqa16_splitkv_tc_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
);

template <int IS_SWA, int Q_PER_CTA, bool VAR_GRP = false>
__global__ void
gqa16_splitkv_shared_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    float* __restrict__ part_O,
    float* __restrict__ part_L,
    half* __restrict__ out_direct,
    int M, int n_splits, int layer_idx, int n_layers, float kq_scale, int swa_q4
);

__global__ void gqa16_splitkv_combine_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    half* __restrict__ out,
    int M, int n_splits
);

__global__ void
gqa16_combine_gate_to_q8_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ ratios,
    float* __restrict__ scales,
    uint2* __restrict__ sums,
    int M, int m_pad, int n_splits
);

template <bool WRITE_LORA_X>
__global__ void
gqa16_combine_gate_to_qe_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_L,
    const half* __restrict__ qkvg,
    uint2* __restrict__ xq,
    float* __restrict__ xs,
    float* __restrict__ sx,
    int M, int m_pad, int n_splits,
    half* __restrict__ lora_x_out
);

__global__ void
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
);

__global__ void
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
    float* __restrict__ SV, int swa_q4
);

template <bool IS_SWA>
__global__ void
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
);

template <int IS_SWA>
__global__ void gqa16_ref_fp32_kernel(
    const half* __restrict__ Q,
    const uint8_t* __restrict__ kv_pool,
    const int32_t* __restrict__ page_tbl,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ out,
    int M, int layer_idx, int n_layers, float kq_scale, int swa_q4
);

void global_i8_configure_attrs(int* out_smem_bytes, int* out_active_blocks);
void launch_gqa16_global_i8_persistent(
    const half* Q,
    const uint8_t* kv_pool,
    const int32_t* page_tbl,
    const TokenMeta* meta,
    float* part_O,
    float* part_L,
    half* out,
    int grid_sms,
    int M, int layer_idx, int n_layers, float kq_scale,
    cudaStream_t stream
);

void global_i8_48k_configure_attrs(int* out_smem_bytes, int* out_active_blocks);
void launch_gqa16_global_i8_48k(
    const half* Q,
    const uint8_t* kv_pool,
    const int32_t* page_tbl,
    const TokenMeta* meta,
    float* part_O,
    float* part_L,
    half* out,
    int grid_sms,
    int M, int kv_group_size, int layer_idx, int n_layers, float kq_scale,
    cudaStream_t stream
);

void global_i8_fast12_configure_attrs(int* out_smem_bytes, int* out_active_blocks);
void launch_gqa16_global_i8_fast12(
    const half* Q,
    const uint8_t* kv_pool,
    const int32_t* page_tbl,
    const TokenMeta* meta,
    float* part_O,
    float* part_L,
    half* out,
    int grid_sms,
    int M, int layer_idx, int n_layers, float kq_scale,
    cudaStream_t stream
);
