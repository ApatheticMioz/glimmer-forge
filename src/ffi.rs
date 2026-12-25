use crate::cuda::CudaStream;
use std::ffi::{c_int, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct TokenMeta {
    pub pos: i32,
    pub kv_pos: i32,
    pub kv_len: i32,
    pub page_off: i32,
    pub swa_slot: i32,
    pub tree_base_kv: i32,
    pub tree_mask: u64,
}

// C ABI layout must stay byte-identical to `struct TokenMeta` in cuda/glimmer_common.cuh.
const _: () = assert!(std::mem::size_of::<TokenMeta>() == 32);
const _: () = assert!(std::mem::offset_of!(TokenMeta, tree_mask) == 24);

extern "C" {
    pub fn glimmer_embd_lookup_rmsnorm(
        qs: *const c_void,
        sm: *const c_void,
        tokens: *const i32,
        vis_embds: *const c_void,
        out: *mut c_void,
        m: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_quant_half_to_q8(
        x: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        k: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_rmsnorm_to_q8(
        x: *const c_void,
        weight: *const f32,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_post_norm_add(
        delta: *const c_void,
        post_w: *const f32,
        residual: *mut c_void,
        m: c_int,
        post_eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_post_norm_add_rmsnorm_to_q8(
        delta: *const c_void,
        post_w: *const f32,
        next_pre_w: *const f32,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_attn_gate_to_q8(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_swiglu_to_q8(
        gu: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_qk_norm_rope_kv_store(
        qkvg: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        meta: *const c_void,
        page_tbl: *const i32,
        q_out: *mut c_void,
        kv_pool: *mut c_void,
        m: c_int,
        is_swa: c_int,
        layer_idx_in_pool: c_int,
        n_layers_in_pool: c_int,
        rope_base: f32,
        rms_eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_qk_norm_rope_kv_store_tab(
        qkvg: *const c_void,
        q_norm_w: *const f32,
        k_norm_w: *const f32,
        meta: *const c_void,
        page_tbl: *const i32,
        q_out: *mut c_void,
        kv_pool: *mut c_void,
        m: c_int,
        is_swa: c_int,
        layer_idx_in_pool: c_int,
        n_layers_in_pool: c_int,
        rope_base: f32,
        rms_eps: f32,
        rope_tab: *const c_void,
        stream: CudaStream,
    );

    pub fn glimmer_precompute_rope(
        meta: *const c_void,
        rope_tab: *mut c_void,
        m: c_int,
        rope_base: f32,
        stream: CudaStream,
    );

    pub fn glimmer_swa_commit_stage(
        swa_stage: *const c_void,
        swa_pool: *mut c_void,
        meta: *const c_void,
        m: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_q4tc_matmul(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        xq: *const c_void,
        ratios: *const f32,
        scales: *const f32,
        sums: *const c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_q4tcqe_matmul_glu(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_q4tcqe_matmul_glu_split(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_swiglu_gated_to_qe(
        gated: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_q4tc_matmul_chunk_ws(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        xq: *const c_void,
        ratios: *const f32,
        scales: *const f32,
        sums: *const c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        n_slabs: c_int,
        gps: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_paged_attn(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        m: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        stream: CudaStream,
    );

    pub fn glimmer_paged_attn_gate_q8(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        stream: CudaStream,
    );

    pub fn glimmer_q4tcqe_init(stream: CudaStream);
    pub fn glimmer_attn_init(stream: CudaStream);

    pub fn glimmer_quant_half_to_qe(
        x: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        k: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_rmsnorm_to_qe(
        x: *const c_void,
        weight_f16: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_post_norm_add_rmsnorm_to_qe(
        delta: *const c_void,
        post_w_f16: *const c_void,
        next_pre_w_f16: *const c_void,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_attn_gate_to_qe(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_swiglu_to_qe(
        gu: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_q4tcqe_matmul(
        w: *const c_void,
        os: *const c_void,
        grid: *const c_void,
        xq: *const c_void,
        xs: *const c_void,
        sx: *const f32,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_paged_attn_gate_qe(
        q: *const c_void,
        kv_pool: *const c_void,
        page_tbl: *const i32,
        meta: *const c_void,
        part_o: *mut f32,
        part_l: *mut f32,
        fa8_scratch: *mut c_void,
        page_off_prefill: c_int,
        is_causal_prefill: c_int,
        kv_group_size: c_int,
        out: *mut c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        xs: *mut c_void,
        sx: *mut f32,
        m: c_int,
        m_pad: c_int,
        max_kv_len: c_int,
        max_splits: c_int,
        is_swa: c_int,
        layer_idx: c_int,
        n_layers: c_int,
        kq_scale: f32,
        stream: CudaStream,
    );

    pub fn glimmer_logit_softcap_topk(
        raw_logits: *const c_void,
        tmp_ids: *mut i32,
        tmp_vals: *mut f32,
        lse_tmp_max: *mut f32,
        lse_tmp_sum: *mut f32,
        topk_ids: *mut i32,
        topk_vals: *mut f32,
        row_lse: *mut f32,
        m: c_int,
        n_vocab: c_int,
        k_out: c_int,
        logit_scale: f32,
        softcap: f32,
        stream: CudaStream,
    );

    // DFlash-2 Drafter + Tree Compaction kernels
    pub fn glimmer_dflash_embd_raw(
        qs: *const c_void,
        sm: *const c_void,
        tokens: *const i32,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_embd_bf16_raw(
        bf16_embd_uva: *const c_void,
        tokens: *const i32,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );

    // Profile 2 (MixedIq) Kernels (cuda/glimmer_iq.cu)
    pub fn glimmer_iq_embd_rmsnorm(
        bf16_embd_uva: *const c_void,
        tokens: *const i32,
        vis_embds: *const c_void,
        layer0_attn_norm: *const f32,
        residual_out: *mut c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_iq_post_norm_add(
        delta: *const c_void,
        post_w: *const f32,
        next_pre_w: *const f32,
        residual: *mut c_void,
        tap_dst: *mut c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        post_eps: f32,
        pre_eps: f32,
        tap_t0: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_attn_gate(
        attn_out: *const c_void,
        qkvg: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_swiglu(
        gu: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_rmsnorm_only(
        x: *const c_void,
        weight: *const f32,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        cols: c_int,
        m_pad: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_iq_quant_half(
        x: *const c_void,
        xq: *mut c_void,
        sx32: *mut f32,
        xsum16: *mut c_void,
        m: c_int,
        cols: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_q8_kv_pair_mma(
        data_k: *const c_void,
        data_v: *const c_void,
        kv_rows: c_int,
        cols: c_int,
        xq: *const c_void,
        sx32: *const f32,
        yk: *mut c_void,
        yv: *mut c_void,
        y_stride: c_int,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_q8_kv_pair_m1(
        data_k: *const c_void,
        data_v: *const c_void,
        kv_rows: c_int,
        cols: c_int,
        xq: *const c_void,
        sx32: *const f32,
        yk: *mut c_void,
        yv: *mut c_void,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_iq_matmul(
        data: *const c_void,
        rows: c_int,
        cols: c_int,
        kind: c_int,
        xq: *const c_void,
        sx32: *const f32,
        xsum16: *const c_void,
        y: *mut c_void,
        y_stride: c_int,
        m: c_int,
        m_pad: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_rmsnorm_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        m: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_rmsnorm_non_anchor_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        batch_size: c_int,
        block_len: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_f16_gemm(
        w: *const c_void,
        x: *const c_void,
        y: *mut f32,
        m: c_int,
        rows: c_int,
        cols: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_conv_side0_to_q8(
        h_in: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        xq: *mut c_void,
        ratios: *mut f32,
        scales: *mut f32,
        sums: *mut c_void,
        m: c_int,
        m_pad: c_int,
        block_len: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_conv_side1_add(
        delta: *const c_void,
        dyn_buf: *const f32,
        base: *const f32,
        residual: *mut c_void,
        m: c_int,
        block_len: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_ctx_kv_store_all5(
        kv_all5: *const c_void,
        k_norms_all5: *const f32,
        pos_a: *const i32,
        slot_a: *const i32,
        ring_k: *mut c_void,
        ring_v: *mut c_void,
        m: c_int,
        rope_base: f32,
        rms_eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_noise_qk_rope(
        qkv: *mut c_void,
        q_norm: *const f32,
        k_norm: *const f32,
        pos_a: *const i32,
        m: c_int,
        rope_base: f32,
        rms_eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_bidir_attn(
        qkv: *const c_void,
        ring_k: *const c_void,
        ring_v: *const c_void,
        slot_a: *const i32,
        ctx_len_a: *const i32,
        ctx_beg_a: *const i32,
        part_o: *mut f32,
        part_l: *mut f32,
        out: *mut c_void,
        m: c_int,
        block_len: c_int,
        il: c_int,
        kq_scale: f32,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_selector_lattice(
        tokens: *const i32,
        topk_ids: *const i32,
        topk_vals: *const f32,
        gate: *const f32,
        sel_prev: *const c_void,
        sel_next: *const c_void,
        scores_out: *mut f32,
        batch_size: c_int,
        block_len: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_compact_tree(
        swa_pool: *mut c_void,
        global_pool: *mut c_void,
        page_tbl: *const i32,
        taps_buf: *mut c_void,
        path_dev: *const i32,
        n_keep: c_int,
        base_kv: c_int,
        swa_slot: c_int,
        page_off: c_int,
        n_swa_layers: c_int,
        n_global_layers: c_int,
        stream: CudaStream,
    );

    // Native Glimmer Forge HiDraft (arXiv:2612.14420) kernels
    pub fn glimmer_hidraft_tap_q(
        q_buf: *const c_void,
        meta: *const c_void,
        q_ring: *mut c_void,
        q_pos: *mut i32,
        q_tmp: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_hidraft_commit_q_path(
        q_tmp: *const c_void,
        path: *const i32,
        q_ring: *mut c_void,
        q_pos: *mut i32,
        swa_slot: c_int,
        src_off: c_int,
        base_pos: c_int,
        n_keep: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_dflash_ctx_kv_capture_q8(
        kv_all5: *const c_void,
        k_norms_all5: *const f32,
        out_q8: *mut c_void,
        m: c_int,
        rms_eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_hidraft_stage_q8_to_ring(
        src_q8: *const c_void,
        ring_k: *mut c_void,
        ring_v: *mut c_void,
        dslot: c_int,
        dst_pos_base: c_int,
        count: c_int,
        rope_base: f32,
        stream: CudaStream,
    );

    pub fn glimmer_hidraft_score_pages(
        q_ring: *const c_void,
        q_pos: *const i32,
        global_pool: *const c_void,
        page_tbl: *const i32,
        swa_slot: c_int,
        valid_tokens: c_int,
        score_layer_idx: c_int,
        n_global_layers: c_int,
        scale: f32,
        n_pages: c_int,
        n_far: c_int,
        parts_m: *mut f32,
        parts_l: *mut f32,
        final_m: *mut f32,
        final_l: *mut f32,
        scores_dev: *mut f32,
        stream: CudaStream,
    );

    // 50-Layer ViT-G/14 Vision Encoder kernels
    pub fn glimmer_vit_layernorm_f16(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut c_void,
        n: c_int,
        d: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_vit_layernorm_inplace(
        x: *mut f32,
        w: *const f32,
        b: *const f32,
        n: c_int,
        d: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_vit_add_pos_permute(
        patch_proj: *const f32,
        pos_embd: *const f32,
        sp_perm: *const i32,
        h_out: *mut f32,
        n: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_vit_gemm(
        w: *const c_void,
        x: *const c_void,
        bias: *const f32,
        y: *mut c_void,
        m: c_int,
        n_out: c_int,
        k: c_int,
        wt_type: c_int,
        epilogue: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_vit_rope_2d(
        q: *mut c_void,
        k: *mut c_void,
        pos_w: *const i32,
        pos_h: *const i32,
        n: c_int,
        rope_base: f32,
        stream: CudaStream,
    );

    pub fn glimmer_vit_flash_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        win_bounds: *const c_void,
        out: *mut c_void,
        n: c_int,
        scale: f32,
        stream: CudaStream,
    );

    pub fn glimmer_vit_pixel_shuffle(
        h_win: *const f32,
        inv_perm: *const i32,
        ds_perm: *const i32,
        out: *mut c_void,
        n_out: c_int,
        stream: CudaStream,
    );

    // WHT-256 Rotated cuBLAS INT8 Prefill kernels (200+ TOPS for M >= 768!)
    pub fn glimmer_w8a8_init() -> c_int;

    pub fn glimmer_w8a8_quant_act(
        x0: *const c_void,
        x1: *const c_void,
        norm_w: *const f32,
        x_i8: *mut c_void,
        x_scale: *mut f32,
        m: c_int,
        cols: c_int,
        eps: f32,
        mode: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_w8a8_iq_qkvg_matmul(
        dq: *const c_void,
        rq: c_int,
        kq: c_int,
        dk: *const c_void,
        rk: c_int,
        kk: c_int,
        dv: *const c_void,
        rv: c_int,
        kv: c_int,
        dg: *const c_void,
        rg: c_int,
        kg: c_int,
        cols: c_int,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        y_stride: c_int,
        m: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_w8a8_iq_matmul(
        data: *const c_void,
        rows: c_int,
        cols: c_int,
        kind: c_int,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        y_stride: c_int,
        y_row_off: c_int,
        m: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_w8a8_q4tc_matmul(
        w: *const c_void,
        s: *const c_void,
        z: *const c_void,
        x_i8: *const c_void,
        x_scale: *const f32,
        w_i8_scratch: *mut c_void,
        w_scale_scratch: *mut f32,
        c_i32_scratch: *mut c_void,
        y: *mut c_void,
        m: c_int,
        rows: c_int,
        cols: c_int,
        slabs: c_int,
        gps: c_int,
        c_i32_budget_bytes: c_int,
        stream: CudaStream,
    );

    // Runtime LoRA Epilogue kernels
    pub fn glimmer_rmsnorm_f16(
        x: *const c_void,
        weight: *const f32,
        out: *mut c_void,
        m: c_int,
        cols: c_int,
        eps: f32,
        stream: CudaStream,
    );

    pub fn glimmer_attn_gate_f16(
        attn_out: *const c_void,
        qkvg: *const c_void,
        out: *mut c_void,
        m: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_swiglu_f16(
        gu: *const c_void,
        out: *mut c_void,
        m: c_int,
        n_ff: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_lora_a_proj(
        a_f16: *const c_void,
        x_f16: *const c_void,
        h_f32: *mut f32,
        m: c_int,
        rank: c_int,
        k: c_int,
        stream: CudaStream,
    );

    pub fn glimmer_lora_b_add(
        b_f16: *const c_void,
        h_f32: *const f32,
        y_f16: *mut c_void,
        m: c_int,
        n_slice: c_int,
        rank: c_int,
        y_stride: c_int,
        out_offset: c_int,
        eff_scale: f32,
        stream: CudaStream,
    );
}
