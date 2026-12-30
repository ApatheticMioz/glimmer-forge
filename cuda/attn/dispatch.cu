#include "common.cuh"

// extern "C" attention entry points and host dispatch (moved verbatim from
// cuda/glimmer_attn.cu); state above is the sole definition for common.cuh.

// ============================================================================
// C FFI Entry Point: Unified Attention Dispatch
//   - Prefill Global Q4_1 long-ctx (is_causal_prefill && M>=128 && kv>=4096): 285-TOPS fa8_int8 (16.5 MiB 32K-chunked!)
//   - Prefill SWA / short Global (is_causal_prefill && M>=16): 142-TFLOPS FP16-accum multi-query prefill
//   - Batched Decode / Tree-Verify / Mixed Ragged: Split-KV GQA-16 TC Attention
// ============================================================================
#include <cstdio>
#include <cstdlib>

// Single definition of the state declared `extern` in common.cuh.
unsigned* g_prefill_ticket = nullptr;
unsigned* g_fa8_ticket     = nullptr;
unsigned* g_fa8_flags      = nullptr;
int       g_attn_sms       = 0;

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
    static bool gi8_attr = false;
    if (!gi8_attr) {
        int smem_b = 0, occ = 0;
        global_i8_configure_attrs(&smem_b, &occ);
        if (occ < 1) {
            std::fprintf(stderr, "FATAL: gqa16_global_i8_persistent_kernel occ=%d smem=%d\n", occ, smem_b);
            std::abort();
        }
        int smem_48 = 0, occ_48 = 0;
        global_i8_48k_configure_attrs(&smem_48, &occ_48);
        if (occ_48 < 2) {
            std::fprintf(stderr, "FATAL: gqa16_global_i8_48k_kernel occ=%d smem=%d (need >= 2)\n", occ_48, smem_48);
            std::abort();
        }
        int smem_f12 = 0, occ_f12 = 0;
        global_i8_fast12_configure_attrs(&smem_f12, &occ_f12);
        if (occ_f12 < 1) {
            std::fprintf(stderr, "FATAL: gqa16_global_i8_fast12_kernel occ=%d smem=%d\n", occ_f12, smem_f12);
            std::abort();
        }
        gi8_attr = true;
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
    int M, int m_pad, void* lora_x_out, cudaStream_t stream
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
    float kq_scale, bool defer_combine, cudaStream_t stream, int swa_q4
) {
    if (swa_q4 != 0 && swa_q4 != 1) attn_check_cuda(cudaErrorInvalidValue, "swa_q4 must be 0 or 1");
    static int ref_mode = -1;
    static int fa8_max_kv = -1;
    static int fa8_swa_en = -1;
    static int global_i8_en = -1;
    if (ref_mode < 0) {
        const char* e = getenv("GLIMMER_REF_ATTN");
        ref_mode = (e && e[0] == '1') ? 1 : 0;
        const char* f = getenv("GLIMMER_FA8_MAX_KV");
        fa8_max_kv = (f && f[0]) ? atoi(f) : 2097152;
        const char* sw = getenv("GLIMMER_FA8_SWA");
        fa8_swa_en = (sw && sw[0] == '0') ? 0 : 1;
        const char* gi = getenv("GLIMMER_GLOBAL_I8");
        global_i8_en = (gi && gi[0] == '0') ? 0 : 1;
    }
    if (ref_mode) {
        dim3 rgrid(M, GL_N_HEAD);
        if (is_swa) {
            gqa16_ref_fp32_kernel<1><<<rgrid, 128, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, layer_idx, n_layers, kq_scale, swa_q4
            );
        } else {
            gqa16_ref_fp32_kernel<0><<<rgrid, 128, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, layer_idx, n_layers, kq_scale, swa_q4
            );
        }
        return 1;
    }

    // 1. 285-TOPS INT8 Tensor-Core Paged Global Q4_1 Prefill (fa8_v2, 32K-key chunked -> 16.5 MiB!)
    const bool use_fa8 = (M >= 128 && max_kv_len >= 512) || (M >= 16 && max_kv_len >= 16384);
    if (is_causal_prefill && !is_swa && fa8_scratch && use_fa8 && max_kv_len <= fa8_max_kv) {
        uint8_t* base = (uint8_t*)fa8_scratch;
        uint2* K8 = (uint2*)(base);                              // 8 MiB (up to 32768 keys)
        uint2* V8 = (uint2*)(base + 8 * 1024 * 1024);            // 8 MiB
        float* SK = (float*)(base + 16 * 1024 * 1024);           // 256 KiB
        float* SV = (float*)(base + 16 * 1024 * 1024 + 262144);  // 256 KiB
        const float k_mul = kq_scale * FA8_LOG2E;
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
        return 1;
    }

    // 1b. 285-TOPS INT8 SWA Q8_0 Causal Prefill (fa8_v2 SWA + staged/ring Q8->INT8 prepare)
    if (is_causal_prefill && is_swa && fa8_scratch && fa8_swa_en && M >= 128) {
        const uint8_t* swa_stage = (const uint8_t*)fa8_scratch;
        const int stage_pos0 = page_off_prefill;
        int base_key = stage_pos0 - (GL_SWA_WINDOW - 1);
        if (base_key < 0) base_key = 0;
        const int end_key = stage_pos0 + M;
        const int chunk_len = end_key - base_key;
        const int n_tiles = (chunk_len + FA8_TILE - 1) / FA8_TILE;
        const size_t stage_bytes = (size_t)((M + KV_SWA_PAGE - 1) / KV_SWA_PAGE) * (swa_q4 ? KV_SWA_Q4_1_LAYER_BYTES : KV_SWA_LAYER_BYTES);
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
                K8, V8, SK, SV, swa_q4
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
                (half*)out, M, page_off_prefill, layer_idx, n_layers, kq_scale, g_prefill_ticket, n_work, swa_q4
            );
        } else {
            gqa16_prefill_v2_kernel<0><<<pgrid, 256, PREFILL_SMEM, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, nullptr, page_tbl, (const TokenMeta*)meta,
                (half*)out, M, 0, layer_idx, n_layers, kq_scale, g_prefill_ticket, n_work, swa_q4
            );
        }
        return 1;
    }

    // 2B. INT8 TC Global Q4_1 Attention:
    //     - fast12 TILE=64 4-slot mbarrier (0 spills, no fence!) for single-seq shared-KV M=1..12
    //       (including 480K/900K decode at M=12 — 2x faster than 48k TILE=32!).
    //     - 48 KB 2-CTA/SM kernel for M=13..64 (or multi-seq M=2..12). launch_gqa16_global_i8_48k
    //       routes kv_group_size-qualified M=9..64 shapes to Cfg<8,8,2,2,16,2> (2 CTAs/SM);
    //       unqualified shapes fall back to 1-CTA Cfg<16,16,4,2,64,4>.
    //     - persistent 101 KB kernel for M=65..256 (shared-KV or <=24 distinct).
    if (!is_swa && global_i8_en && M >= 1 && M <= 12 && max_kv_len > 256 && (M == 1 || kv_group_size == M)) {
        ensure_attn_init(stream);
        launch_gqa16_global_i8_fast12(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, g_attn_sms,
            M, layer_idx, n_layers, kq_scale, stream
        );
        return 1;
    }
    if (!is_swa && global_i8_en && M >= 1 && M <= 64 && max_kv_len > 256) {
        ensure_attn_init(stream);
        launch_gqa16_global_i8_48k(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, g_attn_sms,
            M, kv_group_size, layer_idx, n_layers, kq_scale, stream
        );
        return 1;
    }
    // Maximum groups gi8::build_plan (A_W = 12, MAX_GRPS = 24) can create:
    // - kv_group_size > 1: M/g equal groups, each splitting into ceil(g/12) gi8 groups.
    // - kv_group_size < 0: -kv_group_size is the rounded-up count of <=8-row SWA groups (A_W=12 >= 8).
    const int est_max_gi8_grps = (kv_group_size > 1)
        ? (((M + kv_group_size - 1) / kv_group_size) * ((kv_group_size + 11) / 12))
        : (kv_group_size < 0 ? (-kv_group_size) : 999);
    if (!is_swa && global_i8_en && M >= 65 && M <= 256 && max_kv_len > 256 && est_max_gi8_grps <= 24) {
        ensure_attn_init(stream);
        launch_gqa16_global_i8_persistent(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, g_attn_sms,
            M, layer_idx, n_layers, kq_scale, stream
        );
        return 1;
    }

    // Keep bit-exact tc kernel for M < 16 (except shared-KV SWA long-ctx M=2..12) or short <= 256 parity path.
    const bool swa_shared_m2_12 =
        is_swa && max_kv_len > 256 && M >= 2 && M <= 12 &&
        (kv_group_size == M || (M == 12 && (kv_group_size == 4 || kv_group_size < 0)));
    if ((M < 16 && !swa_shared_m2_12)
        || (M == 16 && max_kv_len <= 256)) {
        const int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
        int n_splits = (eff_kv + 31) / 32;
        if (n_splits > 128) n_splits = 128;
        if (max_splits > 0 && n_splits > max_splits) n_splits = max_splits;
        if (n_splits < 1) n_splits = 1;
        dim3 grid(M, GL_N_HEAD_KV, n_splits);
        if (is_swa)
            gqa16_splitkv_tc_kernel<1><<<grid, 128, 0, stream>>>((const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta, part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4);
        else
            gqa16_splitkv_tc_kernel<0><<<grid, 128, 0, stream>>>((const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta, part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4);
        if (n_splits > 1 && !defer_combine)
            gqa16_splitkv_combine_kernel<<<dim3(M, GL_N_HEAD), 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
        return n_splits;
    }

    // 3A-var. Variable-group SWA Shared-KV FlashDecoding: consecutive runs sharing swa_slot, <= 8 rows per CTA.
    //         kv_group_size == -n: the KvGroupTable behind the M meta rows holds at most n groups.
    if (is_swa && kv_group_size < 0 && M >= 12 && M <= 128) {
        const int eff_kv = max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW;
        if (eff_kv >= 64) {
            const int n_qgrps = -kv_group_size;
            // One full hardware wave at 2 CTAs/SM (see the occupancy note in 3A).
            int n_splits = g_attn_sms * 2 / (n_qgrps * GL_N_HEAD_KV);
            const int max_useful = (eff_kv + 23) / 24;
            if (n_splits > max_useful) n_splits = max_useful;
            if (n_splits > max_splits) n_splits = max_splits;
            if (n_splits < 1) n_splits = 1;
            dim3 sgrid(n_qgrps, GL_N_HEAD_KV, n_splits);
            gqa16_splitkv_shared_kernel<1, 8, true><<<sgrid, 256, 0, stream>>>(
                (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
            );
            if (n_splits > 1 && !defer_combine)
                gqa16_splitkv_combine_kernel<<<dim3(M, GL_N_HEAD), 128, 0, stream>>>(part_O, part_L, (half*)out, M, n_splits);
            return n_splits;
        }
    }

    // 3A. Unified Register-Q Shared-KV FlashDecoding (BOTH all 39 SWA Q8_0 layers AND all 13 Global Q4_1 layers!)
    //     B1: occupancy-aware target_ctas + SWA min_k_split=96 (fits part_O in 6 MB L2 for M<=16!);
    //     B2: Q_PER_CTA=2 paired-row verify (64 threads)
    if (((kv_group_size == 16 || kv_group_size == 12 || kv_group_size == 8 || kv_group_size == 4 || kv_group_size == 2) && M >= kv_group_size)
        || (is_swa && max_kv_len > 256 && M >= 2 && M <= 12 && kv_group_size == M)) {
        const int eff_kv = is_swa ? (max_kv_len < GL_SWA_WINDOW ? max_kv_len : GL_SWA_WINDOW) : max_kv_len;
        if (eff_kv >= 64) {
            int eff_grp;
            if (is_swa && kv_group_size == M && M >= 2 && M <= 12) {
                eff_grp = (M == 2) ? 2 : ((M <= 4 || M == 12) ? 4 : 8);
            } else {
                eff_grp = (kv_group_size == 12) ? (is_swa ? 8 : 4) : ((is_swa && kv_group_size == 16) ? 8 : kv_group_size);
            }
            const int n_qgrps = (M + eff_grp - 1) / eff_grp;
            // Exact sm_86 register occupancy for gqa16_splitkv_shared_kernel at 128 regs/thread:
            //   Q=16 (512 thr) -> 1 CTA/SM, Q=8 (256 thr) -> 2, Q=4 (128 thr) -> 4, Q=2 (64 thr) -> 8.
            const int occ = (eff_grp == 16) ? 1 : ((eff_grp == 8) ? 2 : ((eff_grp == 4) ? 4 : 8));
            const int target_ctas = g_attn_sms * occ;
            int n_splits = 1;
            const int min_k_split = (is_swa && !(M == 12 && eff_grp == 4)) ? 96 : 64;
            const int base_ctas = n_qgrps * GL_N_HEAD_KV;
            if (eff_kv >= (is_swa ? 48 : 128) && base_ctas < target_ctas) {
                // Fit exactly within one full hardware wave (floor) to avoid spilling a tiny
                // tail into a second wave and doubling latency (e.g. M=64 grp=8: 10 splits = 160/164 CTAs).
                int want = target_ctas / base_ctas;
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
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                } else if (eff_grp == 4) {
                    gqa16_splitkv_shared_kernel<1, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                } else {
                    gqa16_splitkv_shared_kernel<1, 2><<<sgrid, 64, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                }
            } else {
                if (eff_grp == 16) {
                    gqa16_splitkv_shared_kernel<0, 16><<<sgrid, 512, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                } else if (eff_grp == 8) {
                    gqa16_splitkv_shared_kernel<0, 8><<<sgrid, 256, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                } else if (eff_grp == 4) {
                    gqa16_splitkv_shared_kernel<0, 4><<<sgrid, 128, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
                    );
                } else {
                    gqa16_splitkv_shared_kernel<0, 2><<<sgrid, 64, 0, stream>>>(
                        (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
                        part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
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
            part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
        );
    } else {
        gqa16_splitkv_tc_kernel<0><<<grid, 128, 0, stream>>>(
            (const half*)Q, (const uint8_t*)kv_pool, page_tbl, (const TokenMeta*)meta,
            part_O, part_L, (half*)out, M, n_splits, layer_idx, n_layers, kq_scale, swa_q4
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
    float kq_scale, int swa_q4, cudaStream_t stream
) {
    (void)launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, false, stream, swa_q4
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
    float kq_scale, int swa_q4, cudaStream_t stream
) {
    const int n_splits = launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, true, stream, swa_q4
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

// lora_x_out != nullptr (wo LoRA, Profile 3 QE) selects the
// WRITE_LORA_X=true epilogue on both the split-KV combine and the
// single-split gate path; nullptr selects the Profile 1 <false> kernel.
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
    void* lora_x_out,
    int M, int m_pad, int max_kv_len, int max_splits, int is_swa, int layer_idx, int n_layers,
    float kq_scale, int swa_q4, cudaStream_t stream
) {
    const int n_splits = launch_paged_attn_core(
        Q, kv_pool, page_tbl, meta, part_O, part_L, fa8_scratch,
        page_off_prefill, is_causal_prefill, kv_group_size, out,
        M, max_kv_len, max_splits, is_swa, layer_idx, n_layers,
        kq_scale, true, stream, swa_q4
    );
    if (n_splits > 1) {
        const int gx = (M == 1) ? 1 : m_pad;
        if (lora_x_out != nullptr) {
            gqa16_combine_gate_to_qe_kernel<true><<<gx, 256, 0, stream>>>(
                part_O, part_L, (const half*)qkvg,
                (uint2*)xq, (float*)xs, sx,
                M, m_pad, n_splits, (half*)lora_x_out
            );
        } else {
            gqa16_combine_gate_to_qe_kernel<false><<<gx, 256, 0, stream>>>(
                part_O, part_L, (const half*)qkvg,
                (uint2*)xq, (float*)xs, sx,
                M, m_pad, n_splits, nullptr
            );
        }
    } else {
        glimmer_attn_gate_to_qe(out, qkvg, xq, xs, sx, M, m_pad, lora_x_out, stream);
    }
}
