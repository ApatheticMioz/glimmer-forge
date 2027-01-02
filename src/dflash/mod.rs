//! DFlash-2 draft model: GGUF weight loading, tap injection, HiDraft page
//! scoring/staging, and CUDA-graph draft-block execution.

mod draft;
mod graph;
mod hidraft;
mod weights;

pub use weights::{ConvProjWeights, DraftLayerWeights, DraftLattice, DraftWeightMat};

use crate::config::DraftConfig;
use crate::cuda::{DevBuf, GraphExec, PinnedBuf};
use std::collections::HashMap;
use std::sync::Mutex;
pub const DF_RING_CAP: usize = 2592;
pub const DF_TOP_K: usize = 16;
pub const DF_RANK: usize = 256;
pub const DF_MAX_BLOCK: usize = 16;

// Native Glimmer Forge HiDraft (arXiv:2612.14420) constants — zero WDDM Shared GPU bloat!
pub const HD_PAGE: usize = 64;
/// Default far-page count staged by HiDraft. 31 far pages (1984 tokens)
/// + 512 local tokens = 2496 tokens exceed the single combined
///   `HD_STAGE_CHUNK_TOKS` transfer, so the far pages stage in one
///   1984-token chunk (<= 2048) and the local window stages separately;
///   see `hidraft_score_and_stage`.
pub const HD_TOP_PAGES: usize = 31;
pub const HD_LOCAL_TOKENS: usize = 512;
pub const HD_TOK_Q8_BYTES: usize = 5 * 2 * 8 * 136; // 10,880 B/tok (Q8_G32 pre-RoPE K+V all 5 layers)
pub const HD_PAGE_Q8_BYTES: usize = HD_PAGE * HD_TOK_Q8_BYTES; // 696,320 B = 680 KiB / 64-tok page
pub const HD_STAGE_CHUNK_TOKS: usize = 2048; // One far batch: <= 32 pages (2048 toks), local window staged separately!

/// Runtime HiDraft far-page count: `GLIMMER_HD_TOP_PAGES` (cached).
/// Unset or malformed values fall back to `HD_TOP_PAGES` (31), so
/// paired GPU A/B runs can reproduce the 23-page regime without a
/// rebuild. Values are clamped to `1..=32` (`32 * HD_PAGE = 2048`
/// fits one `HD_STAGE_CHUNK_TOKS` far batch).
pub fn hd_top_pages() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("GLIMMER_HD_TOP_PAGES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| (1..=32).contains(&v))
            .unwrap_or(HD_TOP_PAGES)
    })
}
pub const HD_MAX_SCORE_PAGES: usize = 32768; // Supports up to 2,097,152 tokens (2M)!

pub(crate) const DFLASH_N_EMBD: usize = 6656;

/// GPU-resident 1-bit bmma (`xor.popc`) draft vocabulary screen head, lazily
/// packed from the target's `output` weight matrix (zero extra model files).
pub struct LmHeadScreen {
    pub output_ptr: usize,
    pub n_vocab: usize,
    pub w_sign: DevBuf,    // [n_vtiles][26][32][16 B]
    pub row_scale: DevBuf, // [n_vocab] f32
    pub col_abs: DevBuf,   // [6656] f32
    pub h_bits: DevBuf,    // [3][2][26][32] uint2
    pub h_alpha: DevBuf,   // [3][16] f32
    pub cand_ids: DevBuf,  // [16][4096] i32
    pub cand_vals: DevBuf, // [16][4096] f32
    pub dense_ids: DevBuf,  // [128][DF_TOP_K] i32: exact top-k over the first SCREEN_DENSE_VOCAB ids
    pub dense_vals: DevBuf, // [128][DF_TOP_K] f32
}

pub struct DFlash2Drafter {
    pub cfg: DraftConfig,
    // `Some` iff at least one packed matrix is Q4kQe; int16 sub-block sums
    // [130][max_m_pad][8] (260 KiB). `act_xq` / `act_scales` are reused.
    pub xs32_buf: Option<DevBuf>,
    pub fc: DraftWeightMat,         // [6656, 33280]
    pub enc_output_norm: DevBuf,    // [6656] f32
    pub enc_output_norm_f16: DevBuf, // [6656] fp16 (for `glimmer_rmsnorm_to_qe` on `kv_ctx_all5`)
    pub kv_ctx_all5: DraftWeightMat,// FUSED [10240, 6656] = all 5 layers' (K|V) in ONE GEMM!
    pub k_norms_all5: DevBuf,       // [5, 128] f32
    pub layers: Vec<DraftLayerWeights>,
    pub output_norm: DevBuf,        // [6656] f32
    pub selector_hidden: DevBuf,    // [256, 6656] fp16
    pub selector_prev_dev: DevBuf, // [202048, 256] bf16 on GPU (0.03 ms GPU lattice)
    pub selector_next_dev: DevBuf, // [202048, 256] bf16 on GPU
    pub max_slots: usize,
    pub ring_k: DevBuf,
    pub ring_v: DevBuf,
    pub max_m: usize,
    pub tokens_dev: DevBuf,
    pub pos_dev: DevBuf,
    pub slot_dev: DevBuf,
    pub ctx_len_dev: DevBuf,
    pub ctx_beg_dev: DevBuf,
    pub path_dev: DevBuf,
    pub hidden: DevBuf,
    pub norm_buf: DevBuf,
    pub dyn_buf: DevBuf,
    pub qkv_buf: DevBuf,            // sized for max(6144, 10240) * max_m * 2!
    pub attn_part_o: DevBuf,        // [max_m * 10, 32, 128] f32 (for TC split-K bidir attn!)
    pub attn_part_l: DevBuf,        // [max_m * 10, 32] f32
    pub attn_out: DevBuf,
    pub proj_out: DevBuf,
    pub ffn_gu: DevBuf,
    pub gate_buf: DevBuf,
    pub lattice_scores_dev: DevBuf, // [max_m, 256] f32 (GPU bilinear lattice output!)
    pub ids_host: Mutex<PinnedBuf>, // tiny pinned D2H staging (<= 64 KB -> 0 MB WDDM impact!)
    pub scores_host: Mutex<PinnedBuf>,
    // Native Glimmer Forge HiDraft tiny staging + GPU page scorer scratch (<= 3.3 MiB pinned -> 0 WDDM bloat!)
    pub hd_cap_dev: DevBuf,
    pub hd_cap_host: Mutex<PinnedBuf>,
    pub hd_stage_dev: DevBuf,
    pub hd_stage_host: Mutex<PinnedBuf>,
    pub hd_parts_m: DevBuf,
    pub hd_parts_l: DevBuf,
    pub hd_final_m: DevBuf,
    pub hd_final_l: DevBuf,
    pub hd_scores_dev: DevBuf,
    pub act_xq: DevBuf,
    pub act_ratios: DevBuf,
    pub act_scales: DevBuf,
    pub act_sums: DevBuf,
    pub lm_screen: Mutex<Option<LmHeadScreen>>,
    pub draft_graphs: Mutex<HashMap<(usize, usize), GraphExec>>, // (batch_size, block_len)
}

impl Drop for DFlash2Drafter {
    fn drop(&mut self) {
        // `Drop::drop` runs before any field is dropped, so
        // `self.tokens_dev.ptr` is still the live key used by
        // `draft_stage_pin` / `draft_graph_lru_map`. Remove both global
        // entries (freeing the `cudaMallocHost` staging slab via
        // `PinnedBuf::drop`) before the `DevBuf`/`GraphExec` fields drop,
        // so a reloaded drafter never inherits stale LRU state if CUDA
        // reuses this address. Callers sync the stream before dropping
        // (see `ParkedVisionSwap` in `scheduler/admission.rs`); this
        // impl only removes bookkeeping and frees the staging buffer.
        if !self.tokens_dev.ptr.is_null() {
            draft::cleanup_dflash_global_state(self.tokens_dev.ptr as usize);
        }
    }
}
