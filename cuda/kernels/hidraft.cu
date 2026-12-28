#include "glimmer_common.cuh"
#include "dflash/common.cuh"

// HiDraft Q-tap, commit Q path, context KV capture, page scoring,
// and Q8-to-ring staging kernels, with their extern "C" entry
// points (moved verbatim from cuda/glimmer_dflash.cu).

// ============================================================================
// 9. Native Glimmer Forge HiDraft (arXiv:2612.14420) Kernels — Zero WDDM Shared Bloat!
//    - HD_PAGE = 64 (exact half of KV_GLOBAL_PAGE = 128!)
//    - Q8_G32 pre-RoPE draft K/V capture: 136 B/head (128 int8 + 4x2B f16 scales)
//    - 10,880 B/tok -> 680 KiB / 64-tok page in ordinary Rust host Vec<u8>!
//    - Stages selected far + local pages directly into df.ring_k/ring_v (0 extra VRAM!)
// ============================================================================
static constexpr int HD_PAGE           = 64;
static constexpr int HD_Q_RING         = 8;
static constexpr int HD_HEAD_Q8_BYTES  = 136; // 128B int8 + 4x2B half scales (Q8_G32: 4 groups of 32 dims!)
static constexpr int HD_TOK_Q8_BYTES   = DF_N_LAYER * 2 * DF_N_HEAD_KV * HD_HEAD_Q8_BYTES; // 10,880 B

__global__ void hidraft_tap_q_kernel(
    const half* __restrict__ q_buf,
    const TokenMeta* __restrict__ meta,
    half* __restrict__ q_ring,    // [max_slots, 8, 32, 128]
    int32_t* __restrict__ q_pos,  // [max_slots, 8]
    half* __restrict__ q_tmp,     // [128, 32, 128] (holds full tree-verify Qs until commit!)
    int M
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y; // 0..31
    const int tid = threadIdx.x; // 0..63 (each thread copies 1 half2 = 2 dims)
    if (t >= M) return;
    const TokenMeta tm = meta[t];
    if (tm.swa_slot < 0 || tm.page_off < 0 || tm.kv_len <= 0) return;

    const half2* src = reinterpret_cast<const half2*>(q_buf + ((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM);
    if (tm.tree_base_kv >= 0) {
        if (t < 128 && q_tmp != nullptr) {
            half2* dst_tmp = reinterpret_cast<half2*>(q_tmp + ((size_t)t * GL_N_HEAD + h) * GL_HEAD_DIM);
            dst_tmp[tid] = src[tid];
        }
        return;
    }
    // Only a prompt's last 8 rows survive in the 8-entry ring. They are not always the last rows of the batch:
    // decode passes carry prompt rows between tree rows and padding.
    if (t + HD_Q_RING < M && tm.swa_slot == meta[t + HD_Q_RING].swa_slot) return;

    const int rslot = tm.pos & (HD_Q_RING - 1);
    half2* dst = reinterpret_cast<half2*>(q_ring + (((size_t)tm.swa_slot * HD_Q_RING + rslot) * GL_N_HEAD + h) * GL_HEAD_DIM);
    dst[tid] = src[tid];
    if (h == 0 && tid == 0) {
        q_pos[tm.swa_slot * HD_Q_RING + rslot] = tm.pos;
    }
}

__global__ void hidraft_commit_q_path_kernel(
    const half* __restrict__ q_tmp,     // [128, 32, 128]
    const int32_t* __restrict__ path,   // [n_keep]
    half* __restrict__ q_ring,          // [max_slots, 8, 32, 128]
    int32_t* __restrict__ q_pos,        // [max_slots, 8]
    int swa_slot, int src_off, int base_pos, int n_keep
) {
    // Grid: (n_keep, 32), Block: 64 threads
    const int i = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    if (i >= n_keep || swa_slot < 0) return;
    // Only the last min(n_keep, 8) tokens survive in the 8-entry ring
    if (n_keep > HD_Q_RING && i < n_keep - HD_Q_RING) return;
    const int src_row = src_off + (path ? path[i] : i);
    if (src_row < 0 || src_row >= 128) return;
    const int abs_pos = base_pos + i;
    const int rslot = abs_pos & (HD_Q_RING - 1);
    const half2* src = reinterpret_cast<const half2*>(q_tmp + ((size_t)src_row * GL_N_HEAD + h) * GL_HEAD_DIM);
    half2* dst = reinterpret_cast<half2*>(q_ring + (((size_t)swa_slot * HD_Q_RING + rslot) * GL_N_HEAD + h) * GL_HEAD_DIM);
    dst[tid] = src[tid];
    if (h == 0 && tid == 0) {
        q_pos[swa_slot * HD_Q_RING + rslot] = abs_pos;
    }
}

__global__ void dflash_ctx_kv_capture_q8_kernel(
    const half* __restrict__ kv_all5,       // [M, 10240]
    const float* __restrict__ k_norms_all5, // [5, 128]
    uint8_t* __restrict__ out_q8,           // [M, 10880] (Q8_G32: 4 groups of 32 dims!)
    int M, float rms_eps
) {
    // Grid: (M, 5 * 8 = 40), Block: 64 threads (2 warps)
    const int t    = blockIdx.x;
    const int item = blockIdx.y;
    const int il   = item >> 3;
    const int hkv  = item & 7;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0 or 1
    const int lane = tid & 31;   // 0..31 -> exact 32-dim group!
    if (t >= M) return;

    const half* row   = kv_all5 + (size_t)t * 10240 + (size_t)il * 2048;
    const half* k_src = row + hkv * 128;
    const half* v_src = row + 1024 + hkv * 128;
    const float* kn   = k_norms_all5 + il * 128;

    // Each warp owns 2 groups of 32 dims: warp 0 -> groups 0, 2; warp 1 -> groups 1, 3 (exact warp_reduce_max!)
    const int d0 = warp * 32 + lane;       // group 0 (warp 0) or group 1 (warp 1)
    const int d1 = (warp + 2) * 32 + lane; // group 2 (warp 0) or group 3 (warp 1)
    float k0 = __half2float(k_src[d0]);
    float k1 = __half2float(k_src[d1]);
    float ss = k0 * k0 + k1 * k1;
    __shared__ float wtmp[2];
    ss = warp_reduce_sum(ss);
    if (lane == 0) wtmp[warp] = ss;
    __syncthreads();
    const float inv = rsqrtf((wtmp[0] + wtmp[1]) * (1.0f / 128.0f) + rms_eps);
    k0 = k0 * inv * kn[d0];
    k1 = k1 * inv * kn[d1];

    // Quantize K (pre-RoPE!) per 32-dim group (Q8_G32: zero outlier crushing!)
    uint8_t* k_dst = out_q8 + (size_t)t * HD_TOK_Q8_BYTES
                   + ((size_t)il * 2 * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    float km0 = warp_reduce_max(fabsf(k0));
    float km1 = warp_reduce_max(fabsf(k1));
    ((int8_t*)k_dst)[d0] = clamp_s8(__float2int_rn(k0 * ((km0 > 0.0f) ? (127.0f / km0) : 0.0f)));
    ((int8_t*)k_dst)[d1] = clamp_s8(__float2int_rn(k1 * ((km1 > 0.0f) ? (127.0f / km1) : 0.0f)));
    if (lane == 0) {
        reinterpret_cast<half*>(k_dst + 128)[warp]     = __float2half_rn(km0 * (1.0f / 127.0f));
        reinterpret_cast<half*>(k_dst + 128)[warp + 2] = __float2half_rn(km1 * (1.0f / 127.0f));
    }

    // Quantize V per 32-dim group (Q8_G32)
    float v0 = __half2float(v_src[d0]);
    float v1 = __half2float(v_src[d1]);
    uint8_t* v_dst = out_q8 + (size_t)t * HD_TOK_Q8_BYTES
                   + ((size_t)(il * 2 + 1) * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    float vm0 = warp_reduce_max(fabsf(v0));
    float vm1 = warp_reduce_max(fabsf(v1));
    ((int8_t*)v_dst)[d0] = clamp_s8(__float2int_rn(v0 * ((vm0 > 0.0f) ? (127.0f / vm0) : 0.0f)));
    ((int8_t*)v_dst)[d1] = clamp_s8(__float2int_rn(v1 * ((vm1 > 0.0f) ? (127.0f / vm1) : 0.0f)));
    if (lane == 0) {
        reinterpret_cast<half*>(v_dst + 128)[warp]     = __float2half_rn(vm0 * (1.0f / 127.0f));
        reinterpret_cast<half*>(v_dst + 128)[warp + 2] = __float2half_rn(vm1 * (1.0f / 127.0f));
    }
}

__global__ void hidraft_stage_q8_to_ring_kernel(
    const uint8_t* __restrict__ src_q8, // [count, 10880]
    half* __restrict__ ring_k,
    half* __restrict__ ring_v,
    int dslot, int dst_pos_base, int count, float rope_base
) {
    // Grid: (count, 40), Block: 64 threads (tid in 0..63 -> NeoX pair (tid, tid+64)!)
    const int i    = blockIdx.x;
    const int item = blockIdx.y;
    const int il   = item >> 3;
    const int hkv  = item & 7;
    const int tid  = threadIdx.x;
    if (i >= count) return;

    const uint8_t* k_src = src_q8 + (size_t)i * HD_TOK_Q8_BYTES
                         + ((size_t)il * 2 * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;
    const uint8_t* v_src = src_q8 + (size_t)i * HD_TOK_Q8_BYTES
                         + ((size_t)(il * 2 + 1) * DF_N_HEAD_KV + hkv) * HD_HEAD_Q8_BYTES;

    const int g0 = tid >> 5;       // 0 or 1
    const int g1 = (tid + 64) >> 5;// 2 or 3
    const half* k_scs = reinterpret_cast<const half*>(k_src + 128);
    const half* v_scs = reinterpret_cast<const half*>(v_src + 128);
    const float k0 = (float)((const int8_t*)k_src)[tid]      * __half2float(k_scs[g0]);
    const float k1 = (float)((const int8_t*)k_src)[tid + 64] * __half2float(k_scs[g1]);
    const float v0 = (float)((const int8_t*)v_src)[tid]      * __half2float(v_scs[g0]);
    const float v1 = (float)((const int8_t*)v_src)[tid + 64] * __half2float(v_scs[g1]);

    const int syn_pos = dst_pos_base + i;
    float s, c;
    glimmer_rope_sincos(syn_pos, tid, rope_base, s, c);

    const int rpos = syn_pos % DF_RING_CAP;
    const size_t dst_off = (((size_t)dslot * DF_N_LAYER + il) * DF_RING_CAP + rpos) * DF_KV_DIM + hkv * 128;
    ring_k[dst_off + tid]      = __float2half_rn(k0 * c - k1 * s);
    ring_k[dst_off + tid + 64] = __float2half_rn(k0 * s + k1 * c);
    ring_v[dst_off + tid]      = __float2half_rn(v0);
    ring_v[dst_off + tid + 64] = __float2half_rn(v1);
}

// Fast FP16 Tensor-Core persistent page LSE scorer over native Q4_1 128-tok global KV pages.
// Each CTA handles 1 KV head (hkv = blockIdx.y) across a grid-stride of 64-tok pages;
// warp q (0..7) keeps all 16 Q heads for q_ring[q] in m16n8k16 A-fragment registers across pages.
// Base-2 online softmax (exp2f) cuts 881K scoring from 31.1 ms to ~2.3 ms (13.4x, max_diff < 1e-8).
__device__ __forceinline__ void hd_mma_f16_f32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])
    );
}

__global__ void __launch_bounds__(256, 4)
hidraft_score_pages_q4_tc_kernel(
    const half* __restrict__ q_ring,    // [max_slots, 8, 32, 128]
    const int32_t* __restrict__ q_pos,  // [max_slots, 8]
    const uint8_t* __restrict__ global_pool,
    const int32_t* __restrict__ page_tbl,
    int swa_slot, int valid_tokens, int score_layer_idx, int n_global_layers,
    float scale, int n_pages,
    float* __restrict__ parts_m,        // [n_pages, 256] (base-2)
    float* __restrict__ parts_l         // [n_pages, 256]
) {
    __shared__ __align__(128) half sK[HD_PAGE][128]; // 16 KB SMEM -> 4 CTAs/SM

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> q_ring slot
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3
    const int hkv  = blockIdx.y; // 0 or 1

    const int qp = q_pos[swa_slot * HD_Q_RING + warp];
    const bool q_valid = (qp >= 0 && qp < valid_tokens);

    uint32_t q_frag[8][4];
    if (q_valid) {
        const half* qb = q_ring + (((size_t)swa_slot * HD_Q_RING + warp) * GL_N_HEAD + hkv * 16) * GL_HEAD_DIM;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16 + t * 2;
            const half2 h00 = *reinterpret_cast<const half2*>(qb + (size_t)g       * GL_HEAD_DIM + d0);
            const half2 h10 = *reinterpret_cast<const half2*>(qb + (size_t)(g + 8) * GL_HEAD_DIM + d0);
            const half2 h01 = *reinterpret_cast<const half2*>(qb + (size_t)g       * GL_HEAD_DIM + d0 + 8);
            const half2 h11 = *reinterpret_cast<const half2*>(qb + (size_t)(g + 8) * GL_HEAD_DIM + d0 + 8);
            q_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&h00);
            q_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&h10);
            q_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&h01);
            q_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&h11);
        }
    }

    const float log2e_scale = scale * 1.4426950408889634f;
    for (int b = blockIdx.x; b < n_pages; b += gridDim.x) {
        const int lp = b >> 1;
        const int sub_off = (b & 1) * HD_PAGE;
        const int pp = page_tbl[lp];

        // 256 threads = 64 keys x 4 Q4_1 groups (exact 1:1!)
        const int tok = tid >> 2;
        const int gg  = tid & 3;
        const int abs_pos = b * HD_PAGE + tok;
        half* dst = &sK[tok][gg * 32];
        if (abs_pos < valid_tokens && pp >= 0) {
            const int off_in_page = sub_off + tok;
            const size_t hb = ((size_t)pp * n_global_layers + score_layer_idx) * KV_GLOBAL_LAYER_BYTES
                            + (size_t)hkv * KV_GLOBAL_HEAD_BYTES
                            + global_kv_tile_off(off_in_page);
            const uint4 k4 = *reinterpret_cast<const uint4*>(global_pool + hb + KV_GLOBAL_T_KQS_OFF + (size_t)tok * 64 + gg * 16);
            const uint4 r4 = reinterpret_cast<const uint4*>(global_pool + hb + KV_GLOBAL_T_KDM_OFF)[tok];
            const uint32_t rg = (gg == 0) ? r4.x : (gg == 1) ? r4.y : (gg == 2) ? r4.z : r4.w;
            const float2 dmf = global_kv_decode_dm(rg, global_kv_rec_scale_u4(r4) * (1.0f / 256.0f));
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k4);
            half2* dst2 = reinterpret_cast<half2*>(dst);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t b0 = kb[2 * j], b1 = kb[2 * j + 1];
                dst2[j]     = __floats2half2_rn(fmaf(dmf.x, (float)(b0 & 0x0Fu), dmf.y),
                                                fmaf(dmf.x, (float)(b1 & 0x0Fu), dmf.y));
                dst2[j + 8] = __floats2half2_rn(fmaf(dmf.x, (float)(b0 >> 4),    dmf.y),
                                                fmaf(dmf.x, (float)(b1 >> 4),    dmf.y));
            }
        } else {
            uint4 z4 = make_uint4(0, 0, 0, 0);
            uint4* dst4 = reinterpret_cast<uint4*>(dst);
            dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
        }
        __syncthreads();

        if (q_valid) {
            float m0 = -1e30f, m1 = -1e30f;
            float l0 = 0.0f,   l1 = 0.0f;
            const int page_base_pos = b * HD_PAGE;
            const bool full_vis = (page_base_pos + HD_PAGE - 1 <= qp) && (page_base_pos + HD_PAGE <= valid_tokens);

            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int key_base = nt * 8;
                const int pos0 = page_base_pos + key_base + t * 2;
                const int pos1 = pos0 + 1;
                if (!full_vis && page_base_pos + key_base > qp) break;

                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int d0 = ks * 16 + t * 2;
                    const uint32_t bb[2] = {
                        *reinterpret_cast<const uint32_t*>(&sK[key_base + g][d0]),
                        *reinterpret_cast<const uint32_t*>(&sK[key_base + g][d0 + 8])
                    };
                    hd_mma_f16_f32(acc, q_frag[ks], bb);
                }
                const bool v0 = full_vis || (pos0 <= qp && pos0 < valid_tokens);
                const bool v1 = full_vis || (pos1 <= qp && pos1 < valid_tokens);
                const float s00 = v0 ? acc[0] * log2e_scale : -1e30f;
                const float s01 = v1 ? acc[1] * log2e_scale : -1e30f;
                const float s10 = v0 ? acc[2] * log2e_scale : -1e30f;
                const float s11 = v1 ? acc[3] * log2e_scale : -1e30f;

                const float nm0 = fmaxf(m0, fmaxf(s00, s01));
                const float nm1 = fmaxf(m1, fmaxf(s10, s11));
                if (nm0 > -1e20f) {
                    l0 = l0 * exp2f(m0 - nm0) + (v0 ? exp2f(s00 - nm0) : 0.f) + (v1 ? exp2f(s01 - nm0) : 0.f);
                    m0 = nm0;
                }
                if (nm1 > -1e20f) {
                    l1 = l1 * exp2f(m1 - nm1) + (v0 ? exp2f(s10 - nm1) : 0.f) + (v1 ? exp2f(s11 - nm1) : 0.f);
                    m1 = nm1;
                }
            }
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float om0 = __shfl_xor_sync(0xffffffffu, m0, off);
                const float ol0 = __shfl_xor_sync(0xffffffffu, l0, off);
                const float nm0 = fmaxf(m0, om0);
                if (nm0 > -1e20f) {
                    l0 = l0 * exp2f(m0 - nm0) + ol0 * exp2f(om0 - nm0);
                    m0 = nm0;
                }
                const float om1 = __shfl_xor_sync(0xffffffffu, m1, off);
                const float ol1 = __shfl_xor_sync(0xffffffffu, l1, off);
                const float nm1 = fmaxf(m1, om1);
                if (nm1 > -1e20f) {
                    l1 = l1 * exp2f(m1 - nm1) + ol1 * exp2f(om1 - nm1);
                    m1 = nm1;
                }
            }
            if (t == 0) {
                const size_t base_out = (size_t)b * 256 + warp * GL_N_HEAD + hkv * 16 + g;
                parts_m[base_out]     = m0;
                parts_l[base_out]     = l0;
                parts_m[base_out + 8] = m1;
                parts_l[base_out + 8] = l1;
            }
        } else if (lane < 16) {
            const size_t base_out = (size_t)b * 256 + warp * GL_N_HEAD + hkv * 16 + lane;
            parts_m[base_out] = -1e30f;
            parts_l[base_out] = 0.0f;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
hidraft_score_merge_s1_kernel(
    const float* __restrict__ parts_m,
    const float* __restrict__ parts_l,
    int n_pages,
    float* __restrict__ tmp_m,
    float* __restrict__ tmp_l
) {
    const int tid = threadIdx.x;
    const int cid = blockIdx.x;
    const int n_ctas = gridDim.x;
    float m = -1e30f;
    float l = 0.0f;
    for (int p = cid; p < n_pages; p += n_ctas) {
        const float mp = parts_m[(size_t)p * 256 + tid];
        const float lp = parts_l[(size_t)p * 256 + tid];
        if (lp <= 0.0f || !isfinite(lp)) continue;
        const float nm = fmaxf(m, mp);
        l = l * exp2f(m - nm) + lp * exp2f(mp - nm);
        m = nm;
    }
    tmp_m[(size_t)cid * 256 + tid] = m;
    tmp_l[(size_t)cid * 256 + tid] = l;
}

__global__ void __launch_bounds__(256)
hidraft_score_merge_kernel(
    const float* __restrict__ parts_m,
    const float* __restrict__ parts_l,
    int n_pages,
    float* __restrict__ final_m,
    float* __restrict__ final_l
) {
    const int tid = threadIdx.x;
    float m = -1e30f;
    float l = 0.0f;
    for (int p = 0; p < n_pages; ++p) {
        const float mp = parts_m[(size_t)p * 256 + tid];
        const float lp = parts_l[(size_t)p * 256 + tid];
        if (lp <= 0.0f || !isfinite(lp)) continue;
        const float nm = fmaxf(m, mp);
        l = l * exp2f(m - nm) + lp * exp2f(mp - nm);
        m = nm;
    }
    final_m[tid] = m;
    final_l[tid] = l;
}

__global__ void __launch_bounds__(256)
hidraft_score_finalize_kernel(
    const float* __restrict__ parts_m,
    const float* __restrict__ parts_l,
    const float* __restrict__ final_m,
    const float* __restrict__ final_l,
    int n_far,
    float* __restrict__ scores
) {
    __shared__ float sRed[256];
    const int b = blockIdx.x;
    if (b >= n_far) return;
    const int tid = threadIdx.x;
    const float mp = parts_m[(size_t)b * 256 + tid];
    const float lp = parts_l[(size_t)b * 256 + tid];
    const float fm = final_m[tid];
    const float fl = final_l[tid];
    float mass = 0.0f;
    if (lp > 0.0f && fl > 0.0f && isfinite(mp) && isfinite(fm)) {
        mass = lp * exp2f(mp - fm) / fl;
    }
    sRed[tid] = mass;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) sRed[tid] += sRed[tid + stride];
        __syncthreads();
    }
    if (tid == 0) scores[b] = sRed[0];
}

extern "C" void glimmer_hidraft_tap_q(
    const void* q_buf, const void* meta, void* q_ring, int32_t* q_pos, void* q_tmp, int M, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, GL_N_HEAD);
    hidraft_tap_q_kernel<<<grid, 64, 0, stream>>>(
        (const half*)q_buf, (const TokenMeta*)meta, (half*)q_ring, q_pos, (half*)q_tmp, M
    );
}

extern "C" void glimmer_hidraft_commit_q_path(
    const void* q_tmp, const int32_t* path, void* q_ring, int32_t* q_pos,
    int swa_slot, int src_off, int base_pos, int n_keep, cudaStream_t stream
) {
    if (n_keep <= 0 || swa_slot < 0) return;
    dim3 grid(n_keep, GL_N_HEAD);
    hidraft_commit_q_path_kernel<<<grid, 64, 0, stream>>>(
        (const half*)q_tmp, path, (half*)q_ring, q_pos, swa_slot, src_off, base_pos, n_keep
    );
}

extern "C" void glimmer_dflash_ctx_kv_capture_q8(
    const void* kv_all5, const float* k_norms_all5, void* out_q8, int M, float rms_eps, cudaStream_t stream
) {
    if (M <= 0) return;
    dim3 grid(M, DF_N_LAYER * DF_N_HEAD_KV);
    dflash_ctx_kv_capture_q8_kernel<<<grid, 64, 0, stream>>>(
        (const half*)kv_all5, k_norms_all5, (uint8_t*)out_q8, M, rms_eps
    );
}

extern "C" void glimmer_hidraft_stage_q8_to_ring(
    const void* src_q8, void* ring_k, void* ring_v,
    int dslot, int dst_pos_base, int count, float rope_base, cudaStream_t stream
) {
    if (count <= 0) return;
    dim3 grid(count, DF_N_LAYER * DF_N_HEAD_KV);
    hidraft_stage_q8_to_ring_kernel<<<grid, 64, 0, stream>>>(
        (const uint8_t*)src_q8, (half*)ring_k, (half*)ring_v, dslot, dst_pos_base, count, rope_base
    );
}

extern "C" void glimmer_hidraft_score_pages(
    const void* q_ring, const int32_t* q_pos, const void* global_pool, const int32_t* page_tbl,
    int swa_slot, int valid_tokens, int score_layer_idx, int n_global_layers,
    float scale, int n_pages, int n_far,
    float* parts_m, float* parts_l, float* final_m, float* final_l, float* scores_dev,
    cudaStream_t stream
) {
    if (n_pages <= 0 || n_far <= 0) return;
    int score_grid = n_pages;
    if (score_grid > 164) score_grid = 164;
    dim3 pgrid(score_grid, 2);
    hidraft_score_pages_q4_tc_kernel<<<pgrid, 256, 0, stream>>>(
        (const half*)q_ring, q_pos, (const uint8_t*)global_pool, page_tbl,
        swa_slot, valid_tokens, score_layer_idx, n_global_layers,
        scale, n_pages, parts_m, parts_l
    );
    // Reuse trailing parts_m/parts_l slots for 64-CTA stage-1 merge when capacity permits
    // (HD_MAX_SCORE_PAGES = 32768; zero extra VRAM, zero FFI changes).
    constexpr int MERGE_CTAS = 64;
    if (n_pages > 256 && n_pages + MERGE_CTAS <= 32768) {
        float* tmp_m = parts_m + (size_t)n_pages * 256;
        float* tmp_l = parts_l + (size_t)n_pages * 256;
        hidraft_score_merge_s1_kernel<<<MERGE_CTAS, 256, 0, stream>>>(parts_m, parts_l, n_pages, tmp_m, tmp_l);
        hidraft_score_merge_kernel<<<1, 256, 0, stream>>>(tmp_m, tmp_l, MERGE_CTAS, final_m, final_l);
    } else {
        hidraft_score_merge_kernel<<<1, 256, 0, stream>>>(parts_m, parts_l, n_pages, final_m, final_l);
    }
    hidraft_score_finalize_kernel<<<n_far, 256, 0, stream>>>(parts_m, parts_l, final_m, final_l, n_far, scores_dev);
}
