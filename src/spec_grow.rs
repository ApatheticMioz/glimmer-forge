//! Cross-stream best-first speculative tree growth (`grow_together`),
//! canonical CUDA Graph batch padding, and dummy-row metadata helpers.

use crate::ffi::TokenMeta;
use crate::spec::DraftTree;

/// Soft marginal-gain floor applied once total allocated rows reach `n_spec * 4`,
/// avoiding low-value tail nodes that bloat `M`.
pub const GROW_TAIL_LAMBDA: f32 = 0.04;

/// Maximum verify batch size for speculative waves, smart by
/// concurrency (the `M=33..64` IQ-QE cliff is fixed by the
/// single-token-warp `<8,1,1,8,5,1>` persistent shape, but `M=32`
/// RM4 remains the cheapest shape, so small waves stay narrow):
/// Q4TC: `64` for `n_spec <= 4`, `40` for `5..=8` (K=6 tier), `96`
/// for `n_spec >= 9` (TOK=96 decode wave, K=12/8).
/// MixedIq: `32` for `n_spec <= 4` (RM4), `48` for `n_spec >= 5`
/// (K=6, TW1 persistent). `GLIMMER_BATCH_MAX_M=32|40|48|64|96`
/// (cached) overrides the `n_spec >= 5` tiers for both backends so
/// paired GPU A/B runs can sweep 32 vs 48 vs 64 without a rebuild;
/// unset/malformed/other values fall back to the defaults above and
/// `n_spec <= 4` keeps its default.
/// Maximum rows in a batched speculative verify wave.
pub const SPEC_BATCH_MAX_M: usize = 64;

fn batch_max_m_env() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("GLIMMER_BATCH_MAX_M").ok().as_deref() {
        Some("32") => Some(32),
        Some("40") => Some(40),
        Some("48") => Some(48),
        Some("64") => Some(64),
        Some("96") => Some(96),
        _ => None,
    })
}

pub fn batch_max_m_for(is_mixed: bool, n_spec: usize) -> usize {
    if n_spec <= 4 {
        // Q4TC keeps the 64-row wave; MixedIq stays on the cheap M=32
        // RM4 shape for small waves.
        if is_mixed { 32 } else { SPEC_BATCH_MAX_M }
    } else if let Some(cap) = batch_max_m_env() {
        cap
    } else if is_mixed {
        48
    } else if n_spec <= 8 {
        40
    } else {
        96
    }
}

/// Tail-marginal floor for `grow_together`: `GROW_TAIL_LAMBDA` (`0.04`) for
/// `n_spec <= 4`, and a gentle positive fairness slope for `5..=8` streams
/// (`0.01` at 5, rising by `0.01` per stream to `0.04` at 8), clamped to
/// `GROW_TAIL_LAMBDA` above 8. The `>= 5` floor was previously `0.0`, which
/// let a single high-marginal stream fill the compact `M=40` wave unchecked;
/// the slope prunes only sub-`lambda` tail nodes after the fair floor (see
/// `grow_together`) has been met, so high-acceptance streams still win
/// surplus slots when peers have low confidence.
pub fn grow_tail_lambda_for(n_spec: usize) -> f32 {
    match n_spec {
        0..=4 => GROW_TAIL_LAMBDA,
        5 => 0.01,
        6 => 0.02,
        7 => 0.03,
        // 8 reaches the `n_spec <= 4` floor; > 8 clamps there rather than
        // penalising wide waves further.
        _ => GROW_TAIL_LAMBDA,
    }
}

/// Per-stream suffix reservation (`max_nodes` for a suffix-hit cursor).
///
/// For `n_spec <= 4` the legacy `max_verify_m` tiers are preserved exactly
/// (`10` / `14` / `24`): the `M=64` wave has enough budget for a long suffix
/// continuation. For `n_spec >= 5` a single stream may reserve at most
/// `((max_verify_m / n_spec) + 3)` rows — one fair share plus a small
/// surplus — hard-capped at `8` for `M <= 48` (the A/B-proven fairness
/// tier: at `M=40`, `N=8` this is `8`, not the legacy `14`, so one suffix
/// hit cannot take `14/40` rows and starve the other seven streams) and
/// at `12` for `M >= 64`, so a code/suffix stream unlocks 12 rows at
/// `M=96`, `N=8` instead of being capped at 8 while peers use the wave.
pub fn suffix_cap_for(n_spec: usize, max_verify_m: usize) -> usize {
    if n_spec <= 4 {
        if max_verify_m <= 32 {
            10
        } else if max_verify_m <= 48 {
            14
        } else {
            24
        }
    } else {
        // `n_spec >= 5` here, so the division is safe.
        let cap = if max_verify_m >= 64 { 12 } else { 8 };
        (max_verify_m / n_spec + 3).min(cap)
    }
}

/// Canonical padded batch size for `grow_together` / piggybacked prefill waves.
/// Maps every wave into `{16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128}` so CUDA Graph
/// caches stay bounded at `<= 11` entries per `(kv_bucket, capture_taps, grp, lse)`.
#[inline]
pub fn canonical_pad_m(used: usize) -> usize {
    canonical_pad_m_cap(used, 128)
}

#[inline]
pub fn canonical_pad_m_cap(used: usize, max_m: usize) -> usize {
    let cap = max_m.min(128);
    let p = if used <= 16 {
        16
    } else if used <= 64 {
        used.div_ceil(8).saturating_mul(8)
    } else {
        used.div_ceil(16).saturating_mul(16)
    };
    p.min(cap)
}

/// Sentinel metadata for padded dummy rows. All KV stores and attention kernels
/// treat `swa_slot < 0 || page_off < 0 || kv_len <= 0` as strict no-ops.
#[inline]
pub fn dummy_token_meta() -> TokenMeta {
    TokenMeta {
        pos: 0,
        kv_pos: -1,
        kv_len: 0,
        page_off: -1,
        swa_slot: -1,
        tree_base_kv: -1,
        tree_mask: 0,
    }
}

/// Draft-lattice block length for `grow_together` waves.
/// For `5..=8` streams: `4` when `max_verify_m <= 32` (exact `8 * 4 = 32` 1:1,
/// the `M=32 K=4` A/B tier), else `6` when `max_verify_m <= 48` (the `M=40/48 K=6`
/// tier), else `12` at `M >= 96` when 12 fits the verify budget but 16
/// would overflow it (7..=8 streams: `7*12=84`, `8*12=96`; 5..=6 keep
/// `16` since `6*16=96`), else `16` when `n_spec <= 8` and
/// `n_spec * 16` fits inside `df_max_m` and `max_verify_m`, else `8` for
/// `n_spec <= 8`, else `8` for `n_spec > 8` at `M >= 96` (wide-wave
/// TOK=96 scaling: `16*8=128 = df_max_m`), else `4` for `n_spec <= 16`.
/// Each tier only applies when `n_spec * k` fits inside `df_max_m`.
pub fn choose_grow_k_draft_for(n_spec: usize, df_max_m: usize, max_verify_m: usize) -> usize {
    if n_spec == 0 || n_spec > 16 {
        return 0;
    }
    if (5..=8).contains(&n_spec) && max_verify_m <= 32 && n_spec * 4 <= df_max_m {
        4
    } else if (5..=8).contains(&n_spec) && max_verify_m <= 48 && n_spec * 6 <= df_max_m {
        6
    } else if (5..=8).contains(&n_spec)
        && max_verify_m >= 96
        && n_spec * 12 <= df_max_m
        && n_spec * 12 <= max_verify_m
        && n_spec * 16 > max_verify_m
    {
        12
    } else if n_spec > 8 && max_verify_m >= 96 && n_spec * 8 <= df_max_m {
        8
    } else if n_spec <= 8 && n_spec * 16 <= df_max_m && (n_spec <= 4 || max_verify_m >= 96) {
        16
    } else if n_spec <= 8 && n_spec * 8 <= df_max_m && (n_spec <= 4 || max_verify_m >= 48) {
        8
    } else if n_spec <= 8 && n_spec * 6 <= df_max_m && max_verify_m >= 24 {
        6
    } else if n_spec * 4 <= df_max_m {
        4
    } else {
        0
    }
}

#[cfg(test)]
pub fn choose_grow_k_draft(n_spec: usize, df_max_m: usize) -> usize {
    choose_grow_k_draft_for(n_spec, df_max_m, 64)
}

/// Incremental best-first growth cursor over one stream's candidate draft tree.
/// Every stream starts with its 1-node `[anchor]` root and yields one node at a
/// time in planner-worth order. Truncating at any prefix `used` produces a valid,
/// topologically sorted, distribution-exact `DraftTree` once `finish()` clears
/// any `drawn` reference that points past `used`.
pub struct DraftGrowthCursor {
    tree: DraftTree,
    worths: Vec<f32>,
    used: usize,
    max_nodes: usize,
}

impl DraftGrowthCursor {
    /// Wrap a `HybridDraftPlanner::build_tree_with_worths` tree.
    pub fn from_planner_tree(tree: DraftTree, worths: Vec<f32>, max_nodes: usize) -> Self {
        debug_assert!(!tree.tokens.is_empty());
        debug_assert_eq!(tree.tokens.len(), worths.len());
        let cap = max_nodes.max(1).min(tree.tokens.len());
        Self { tree, worths, used: 1, max_nodes: cap }
    }

    /// Wrap a `SuffixDrafterV5` linear continuation with high marginal gains
    /// (`0.92 * 0.98^j`) so copy/code streams naturally win up to `16..=24` rows.
    pub fn from_suffix_linear(anchor: u32, draft: &[u32], max_nodes: usize) -> Self {
        let cap_draft = max_nodes.saturating_sub(1).min(draft.len());
        let tree = DraftTree::from_linear(anchor, &draft[..cap_draft]);
        let mut worths = Vec::with_capacity(1 + cap_draft);
        worths.push(1.0);
        for j in 0..cap_draft {
            worths.push(0.92 * 0.98_f32.powi(j as i32));
        }
        Self { tree, worths, used: 1, max_nodes: 1 + cap_draft }
    }

    /// Wrap a legacy ZE tree (`GLIMMER_TREE_MODE=ze`) with a depth-decaying proxy.
    pub fn from_ze_tree(tree: DraftTree, max_nodes: usize) -> Self {
        let cap = max_nodes.max(1).min(tree.tokens.len());
        let worths: Vec<f32> = tree
            .depths
            .iter()
            .map(|&d| if d == 0 { 1.0 } else { 0.85_f32.powi(d as i32) })
            .collect();
        Self { tree, worths, used: 1, max_nodes: cap }
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.used
    }

    /// Expected marginal accepted-token gain of appending this cursor's next node.
    #[inline]
    pub fn peek_marginal(&self) -> Option<f32> {
        if self.used < self.max_nodes && self.used < self.tree.tokens.len() {
            Some(self.worths[self.used])
        } else {
            None
        }
    }

    /// Commit the next node from this cursor into the stream's verified tree.
    #[inline]
    pub fn take_next(&mut self) -> bool {
        if self.peek_marginal().is_some() {
            self.used += 1;
            true
        } else {
            false
        }
    }

    /// Materialize the truncated `DraftTree` while preserving distribution-exactness:
    /// removes pruned child edges and resets any `drawn` pointer >= `used` so
    /// `HybridDraftPlanner::verify_tree` falls back to exact full-`p` sampling there.
    pub fn finish(mut self) -> DraftTree {
        let n = self.used;
        self.tree.tokens.truncate(n);
        self.tree.depths.truncate(n);
        self.tree.masks.truncate(n);
        self.tree.children.truncate(n);
        self.tree.drawn.truncate(n);
        self.tree.odds.truncate(n);
        for i in 0..n {
            self.tree.children[i].retain(|&ch| ch < n);
            if self.tree.drawn[i] >= n as i32 {
                self.tree.drawn[i] = -1;
                self.tree.odds[i].clear();
            }
        }
        self.tree
    }
}

/// Truncate a `DraftTree` to at most `cap` nodes, preserving
/// distribution-exactness exactly as `DraftGrowthCursor::finish` does
/// (pruned child edges removed, `drawn` pointers past the cut reset so
/// verification falls back to exact full-`p` sampling). Used by the
/// non-grow batched path to enforce a per-sequence node budget (e.g.
/// the remaining reasoning tokens) that the tree builders' own
/// 2-node minimum would otherwise exceed.
pub fn truncate_tree_to(mut tree: DraftTree, cap: usize) -> DraftTree {
    if tree.tokens.is_empty() {
        return tree;
    }
    let n = cap.clamp(1, tree.tokens.len());
    tree.tokens.truncate(n);
    tree.depths.truncate(n);
    tree.masks.truncate(n);
    tree.children.truncate(n);
    tree.drawn.truncate(n);
    tree.odds.truncate(n);
    for i in 0..n {
        tree.children[i].retain(|&ch| ch < n);
        if tree.drawn[i] >= n as i32 {
            tree.drawn[i] = -1;
            tree.odds[i].clear();
        }
    }
    tree
}

/// Highest-marginal cursor that still has a next node (`None` when all are
/// exhausted). Ties keep the earliest cursor, matching the pre-fairness loop.
fn best_marginal(cursors: &[DraftGrowthCursor]) -> Option<(usize, f32)> {
    let mut best_i: Option<usize> = None;
    let mut best_w = f32::NEG_INFINITY;
    for (i, c) in cursors.iter().enumerate() {
        if let Some(w) = c.peek_marginal() {
            if w > best_w {
                best_w = w;
                best_i = Some(i);
            }
        }
    }
    best_i.map(|i| (i, best_w))
}

/// `best_marginal` under the `n_spec >= 5` fairness floor: while any cursor
/// still has a next node and sits below `fair_share` (`spec_budget / n`), a
/// cursor at or above `fair_share + 2` is ineligible, so no stream can run
/// ahead by more than two rows over a fair share before every peer has had
/// its fair share. Once every cursor is at/above the floor or exhausted,
/// all cursors are eligible again, so a genuine high-acceptance stream can
/// take the surplus (up to its own `max_nodes` reservation) instead of
/// being starved by low-confidence peers.
fn fair_best_marginal(cursors: &[DraftGrowthCursor], fair_share: usize) -> Option<(usize, f32)> {
    let surplus_cap = fair_share.saturating_add(2);
    let floor_open = cursors
        .iter()
        .any(|c| c.used() < fair_share && c.peek_marginal().is_some());
    let mut best_i: Option<usize> = None;
    let mut best_w = f32::NEG_INFINITY;
    for (i, c) in cursors.iter().enumerate() {
        if floor_open && c.used() >= surplus_cap {
            continue;
        }
        if let Some(w) = c.peek_marginal() {
            if w > best_w {
                best_w = w;
                best_i = Some(i);
            }
        }
    }
    best_i.map(|i| (i, best_w))
}

/// Whether the `n_spec >= 5` fair floor is still open (some cursor has a
/// next node and sits below `fair_share`). While open, the `tail_lambda`
/// gate is bypassed in `grow_together` so low-marginal peers still reach
/// their fair share.
fn fair_floor_open(cursors: &[DraftGrowthCursor], fair_share: usize) -> bool {
    cursors
        .iter()
        .any(|c| c.used() < fair_share && c.peek_marginal().is_some())
}

/// Greedily allocate `spec_budget` verify rows across all speculative streams
/// by marginal expected gain. Stops when `total_used == spec_budget`, when all
/// cursors are exhausted, or when `total_used >= cursors.len() * 4` and the best
/// remaining marginal gain drops below `tail_lambda`.
///
/// For `cursors.len() >= 5` the fair floor in `fair_best_marginal` applies:
/// no stream grows past `spec_budget / n + 2` while a peer with a next node
/// sits below `spec_budget / n`, and the `tail_lambda` gate is suspended
/// until that floor is met. For `cursors.len() <= 4` (including a single
/// stream) the loop is exactly the pre-fairness greedy allocation.
pub fn grow_together(
    cursors: &mut [DraftGrowthCursor],
    spec_budget: usize,
    tail_lambda: f32,
) -> usize {
    let mut total_used: usize = cursors.iter().map(|c| c.used()).sum();
    let soft_floor_start = cursors.len() * 4;
    let fair_share = if cursors.len() >= 5 {
        spec_budget / cursors.len()
    } else {
        0
    };
    while total_used < spec_budget {
        let picked = if cursors.len() >= 5 {
            fair_best_marginal(cursors, fair_share)
        } else {
            best_marginal(cursors)
        };
        let Some((i, best_w)) = picked else { break };
        // The fair floor guarantees a minimum share regardless of marginal
        // gain; `tail_lambda` only prunes tails once every peer is floored
        // or exhausted.
        let floor_open = cursors.len() >= 5 && fair_floor_open(cursors, fair_share);
        if !floor_open && total_used >= soft_floor_start && best_w < tail_lambda {
            break;
        }
        if cursors[i].take_next() {
            total_used += 1;
        } else {
            break;
        }
    }
    total_used
}

/// Fill any remaining free slots up to the current canonical CUDA Graph bucket
/// (zero extra GPU cost vs dummy zero rows) with the highest-worth remaining candidates.
pub fn fill_bucket_free_slots(
    cursors: &mut [DraftGrowthCursor],
    spec_budget: usize,
    n_plain: usize,
    mut total_used: usize,
) -> usize {
    let target_spec = canonical_pad_m(total_used + n_plain)
        .min(spec_budget + n_plain)
        .saturating_sub(n_plain);
    while total_used < target_spec {
        let mut best_i: Option<usize> = None;
        let mut best_w = f32::NEG_INFINITY;
        for (i, c) in cursors.iter().enumerate() {
            if let Some(w) = c.peek_marginal() {
                if w > best_w {
                    best_w = w;
                    best_i = Some(i);
                }
            }
        }
        let Some(i) = best_i else { break };
        if cursors[i].take_next() {
            total_used += 1;
        } else {
            break;
        }
    }
    total_used
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_planner_tree(worths: &[f32]) -> DraftGrowthCursor {
        let n = worths.len();
        let mut tree = DraftTree::from_linear(1, &(10..10 + (n - 1) as u32).collect::<Vec<_>>());
        tree.drawn[0] = 1;
        tree.odds[0] = vec![(10, 0.7), (11, 0.3)];
        if n > 2 {
            tree.drawn[1] = 2;
            tree.odds[1] = vec![(11, 0.5), (12, 0.5)];
        }
        DraftGrowthCursor::from_planner_tree(tree, worths.to_vec(), 16)
    }

    #[test]
    fn grow_together_favors_suffix_and_high_worth_streams() {
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut cursors = vec![
            DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 24),
            synthetic_planner_tree(&[1.0, 0.45, 0.25, 0.12, 0.05, 0.02]),
        ];
        let used = grow_together(&mut cursors, 28, GROW_TAIL_LAMBDA);
        assert!(used <= 28);
        assert_eq!(cursors[0].used(), 24);
        assert!(cursors[1].used() >= 2 && cursors[1].used() <= 4);
    }

    #[test]
    fn grow_together_stops_at_tail_lambda_after_soft_floor() {
        let mut cursors = vec![
            synthetic_planner_tree(&[1.0, 0.50, 0.30, 0.10, 0.04, 0.02]),
            synthetic_planner_tree(&[1.0, 0.50, 0.30, 0.10, 0.04, 0.02]),
        ];
        let used = grow_together(&mut cursors, 32, 0.06);
        // Both streams take their 0.50, 0.30, 0.10 nodes (8 total == 2*4 soft floor);
        // 0.04 tail nodes are pruned cleanly.
        assert_eq!(used, 8);
        assert_eq!(cursors[0].used(), 4);
        assert_eq!(cursors[1].used(), 4);
    }

    #[test]
    fn cursor_finish_resets_truncated_drawn_child() {
        let mut c = synthetic_planner_tree(&[1.0, 0.8, 0.6, 0.4]);
        assert!(c.take_next()); // used = 2 (nodes 0, 1)
        let t = c.finish();
        assert_eq!(t.tokens.len(), 2);
        assert_eq!(t.children[0], vec![1]);
        assert!(t.children[1].is_empty());
        assert_eq!(t.drawn[0], 1);
        assert!(!t.odds[0].is_empty());
        // Node 1's drawn child was 2 (>= 2), so it must reset to -1 with empty odds.
        assert_eq!(t.drawn[1], -1);
        assert!(t.odds[1].is_empty());
    }

    #[test]
    fn canonical_pad_m_maps_to_eleven_buckets() {
        assert_eq!(canonical_pad_m(1), 16);
        assert_eq!(canonical_pad_m(16), 16);
        assert_eq!(canonical_pad_m(17), 24);
        assert_eq!(canonical_pad_m(24), 24);
        assert_eq!(canonical_pad_m(25), 32);
        assert_eq!(canonical_pad_m(33), 40);
        assert_eq!(canonical_pad_m(41), 48);
        assert_eq!(canonical_pad_m(49), 56);
        assert_eq!(canonical_pad_m(57), 64);
        assert_eq!(canonical_pad_m(64), 64);
        assert_eq!(canonical_pad_m(65), 80);
        assert_eq!(canonical_pad_m(80), 80);
        assert_eq!(canonical_pad_m(81), 96);
        assert_eq!(canonical_pad_m(97), 112);
        assert_eq!(canonical_pad_m(113), 128);
        assert_eq!(canonical_pad_m(140), 128);
        assert_eq!(canonical_pad_m_cap(97, 96), 96);
    }

    #[test]
    fn choose_grow_k_draft_matches_spec_tiers() {
        // `choose_grow_k_draft` pins max_verify_m=64, so >=5 streams take 8
        // there (the <=32 / <=48 rules are exercised via the `_for` form).
        assert_eq!(choose_grow_k_draft(1, 64), 16);
        assert_eq!(choose_grow_k_draft(4, 64), 16);
        assert_eq!(choose_grow_k_draft(5, 64), 8);
        assert_eq!(choose_grow_k_draft(8, 64), 8);
        assert_eq!(choose_grow_k_draft(9, 64), 4);
        assert_eq!(choose_grow_k_draft(16, 64), 4);
        assert_eq!(choose_grow_k_draft(17, 64), 0);
        assert_eq!(choose_grow_k_draft(0, 64), 0);
        assert_eq!(choose_grow_k_draft_for(8, 128, 128), 16);
        // TOK=96 scaling: K=12 for 7..=8 (12 fits the verify budget,
        // 16 would overflow it); K=16 for 5..=6 (6*16=96 exactly).
        assert_eq!(choose_grow_k_draft_for(8, 128, 96), 12);
        assert_eq!(choose_grow_k_draft_for(7, 128, 96), 12);
        assert_eq!(choose_grow_k_draft_for(6, 128, 96), 16);
        assert_eq!(choose_grow_k_draft_for(5, 128, 96), 16);
        // Wide waves at M>=96 take K=8 (16*8=128 = df_max_m).
        assert_eq!(choose_grow_k_draft_for(9, 128, 96), 8);
        assert_eq!(choose_grow_k_draft_for(16, 128, 96), 8);
        assert_eq!(choose_grow_k_draft_for(9, 128, 128), 8);
        assert_eq!(choose_grow_k_draft_for(16, 128, 128), 8);
        assert_eq!(choose_grow_k_draft_for(8, 128, 64), 8);
        // M=32: k=4 for 5..=8 streams (8*4=32 exact 1:1).
        assert_eq!(choose_grow_k_draft_for(8, 128, 32), 4);
        assert_eq!(choose_grow_k_draft_for(8, 128, 24), 4);
        assert_eq!(choose_grow_k_draft_for(5, 64, 32), 4);
        assert_eq!(choose_grow_k_draft_for(8, 32, 32), 4);
        assert_eq!(choose_grow_k_draft_for(5, 20, 32), 4);
        // M=40/48: k=6 for 5..=8 streams (the default M=40 tier).
        assert_eq!(choose_grow_k_draft_for(8, 128, 40), 6);
        assert_eq!(choose_grow_k_draft_for(5, 64, 40), 6);
        assert_eq!(choose_grow_k_draft_for(8, 128, 48), 6);
        assert_eq!(choose_grow_k_draft_for(5, 64, 48), 6);
        assert_eq!(choose_grow_k_draft_for(8, 64, 48), 6);
        // Q4TC 5..=8 (M=40) and MixedIq >=5 (M=48) both pair with K=6;
        // Q4TC >=9 (M=96) pairs with K=12 for 8 streams' worth of
        // budget (here n=9, K=8 via the wide-wave rule).
        // (Assumes no GLIMMER_BATCH_MAX_M override.)
        assert_eq!(choose_grow_k_draft_for(8, 128, batch_max_m_for(false, 8)), 6);
        assert_eq!(choose_grow_k_draft_for(8, 128, batch_max_m_for(true, 8)), 6);
        assert_eq!(choose_grow_k_draft_for(9, 128, batch_max_m_for(false, 9)), 8);
        assert_eq!(choose_grow_k_draft_for(16, 128, batch_max_m_for(false, 16)), 8);
        // <=4 streams are unaffected by the <=32 / <=48 rules (k=16 tier
        // has no max_verify_m gate for n_spec <= 4).
        assert_eq!(choose_grow_k_draft_for(4, 128, 32), 16);
        assert_eq!(choose_grow_k_draft_for(4, 128, 48), 16);
        assert_eq!(choose_grow_k_draft_for(1, 64, 48), 16);
        // >8 streams still fall through to k=4 at M=32 / M=48 (< 96).
        assert_eq!(choose_grow_k_draft_for(9, 128, 32), 4);
        assert_eq!(choose_grow_k_draft_for(9, 128, 48), 4);
        // The <=32 / <=48 rules require the draft batch to fit; a too-small
        // df_max_m falls back instead of returning an over-cap k.
        assert_eq!(choose_grow_k_draft_for(8, 24, 32), 0);
        assert_eq!(choose_grow_k_draft_for(8, 40, 48), 4);
        // Q4TC: 64 at <=4, 40 at 5..=8, 96 at >=9.
        for n_spec in [0usize, 1, 4] {
            assert_eq!(batch_max_m_for(false, n_spec), 64);
        }
        for n_spec in 5..=8 {
            assert_eq!(batch_max_m_for(false, n_spec), 40);
        }
        for n_spec in [9usize, 16] {
            assert_eq!(batch_max_m_for(false, n_spec), 96);
        }
        // MixedIq: 32 at <=4, 48 at >=5.
        for n_spec in [0usize, 1, 4] {
            assert_eq!(batch_max_m_for(true, n_spec), 32);
        }
        for n_spec in [5usize, 8, 9, 16] {
            assert_eq!(batch_max_m_for(true, n_spec), 48);
        }
    }

    #[test]
    fn grow_tail_lambda_baked_by_stream_count() {
        // `<= 4` streams keep the original floor exactly.
        assert_eq!(grow_tail_lambda_for(0), GROW_TAIL_LAMBDA);
        assert_eq!(grow_tail_lambda_for(1), GROW_TAIL_LAMBDA);
        assert_eq!(grow_tail_lambda_for(4), GROW_TAIL_LAMBDA);
        // `5..=8` get a gentle positive fairness slope, reaching the
        // `<= 4` floor at 8; above 8 the floor is clamped, not raised.
        assert_eq!(grow_tail_lambda_for(5), 0.01);
        assert_eq!(grow_tail_lambda_for(6), 0.02);
        assert_eq!(grow_tail_lambda_for(7), 0.03);
        assert_eq!(grow_tail_lambda_for(8), 0.04);
        assert_eq!(grow_tail_lambda_for(9), GROW_TAIL_LAMBDA);
        assert_eq!(grow_tail_lambda_for(16), GROW_TAIL_LAMBDA);
    }

    #[test]
    fn suffix_cap_for_keeps_legacy_tiers_for_up_to_four_streams() {
        // Bit-identical to the pre-fairness inline tiers in `spec_batch.rs`.
        assert_eq!(suffix_cap_for(0, 64), 24);
        assert_eq!(suffix_cap_for(1, 32), 10);
        assert_eq!(suffix_cap_for(1, 48), 14);
        assert_eq!(suffix_cap_for(4, 64), 24);
        assert_eq!(suffix_cap_for(2, 128), 24);
    }

    #[test]
    fn suffix_cap_for_scales_fairly_for_five_or_more_streams() {
        // One fair share (`max_m / n_spec`) plus at most 3, hard-capped
        // at 8 for M<=48 (never the legacy 14 at the `M=40` tier) and at
        // 12 for M>=64 (12-row code/suffix unlock at M=96, N=8).
        assert_eq!(suffix_cap_for(5, 40), 8);
        assert_eq!(suffix_cap_for(6, 40), 8);
        assert_eq!(suffix_cap_for(7, 40), 8);
        assert_eq!(suffix_cap_for(8, 40), 8);
        assert_eq!(suffix_cap_for(8, 32), 7);
        assert_eq!(suffix_cap_for(9, 40), 7);
        assert_eq!(suffix_cap_for(16, 40), 5);
        assert_eq!(suffix_cap_for(32, 40), 4);
        assert_eq!(suffix_cap_for(8, 48), 8);
        assert_eq!(suffix_cap_for(5, 64), 12);
        assert_eq!(suffix_cap_for(8, 64), 11);
        assert_eq!(suffix_cap_for(8, 96), 12);
        assert_eq!(suffix_cap_for(16, 96), 9);
        assert_eq!(suffix_cap_for(8, 128), 12);
        for n_spec in 5..=16 {
            let cap = suffix_cap_for(n_spec, 40);
            assert!(cap <= 8, "n_spec={n_spec} cap={cap}");
            assert!(cap <= 40 / n_spec + 3, "n_spec={n_spec} cap={cap}");
        }
        for n_spec in 5..=16 {
            let cap = suffix_cap_for(n_spec, 96);
            assert!(cap <= 12, "n_spec={n_spec} cap={cap}");
            assert!(cap <= 96 / n_spec + 3, "n_spec={n_spec} cap={cap}");
        }
    }

    #[test]
    fn grow_together_eight_stream_suffix_hit_does_not_starve_peers() {
        // `N=8, M=40` fairness shape (explicit budget, now the
        // `GLIMMER_BATCH_MAX_M=40` A/B tier): one hot suffix stream
        // reserved at the fair suffix cap (8, not 14), three
        // higher-confidence and four lower-confidence planner streams.
        // The fair floor must keep every peer at >= 4 rows while the hot
        // stream still beats the low-confidence peers.
        let max_m = 40usize;
        let suf_cap = suffix_cap_for(8, max_m);
        assert_eq!(suf_cap, 8);
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut cursors: Vec<DraftGrowthCursor> =
            vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, suf_cap)];
        for _ in 0..3 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.65, 0.50, 0.35, 0.20, 0.12, 0.08, 0.05]));
        }
        for _ in 0..4 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.45, 0.30, 0.15, 0.08]));
        }
        let used = grow_together(&mut cursors, max_m, grow_tail_lambda_for(8));
        assert_eq!(used, 40);
        // Fair + 2 soft cap (5 + 2): the hot stream never takes 14/40, and
        // no peer drops below the 4-row floor the old greedy left them at.
        assert_eq!(cursors[0].used(), 7);
        assert!(cursors[0].used() <= suf_cap);
        assert!(cursors[1..].iter().all(|c| c.used() >= 4));
        assert!(cursors[1..].iter().all(|c| c.used() <= 7));
        // The hot stream still gets slightly more than low-confidence peers.
        assert!(cursors[0].used() > cursors[4].used());
        assert!(cursors[0].used() > cursors[7].used());
        // The `M=40 K=6` tier is untouched by the fairness change.
        assert_eq!(choose_grow_k_draft_for(8, 128, max_m), 6);
    }

    #[test]
    fn grow_together_eight_stream_at_m96_unlocks_suffix_cap_12() {
        // TOK=96 Q4TC wave (the n>=9 tier, batch_max_m_for(false, 9)):
        // suffix cap 12 (was 8 at M=40) and K=12. Cursors exhaust
        // before the budget: suffix 12 + 3 high peers x 8 + 4 low
        // peers x 5 = 56.
        let max_m = batch_max_m_for(false, 9);
        let suf_cap = suffix_cap_for(8, max_m);
        assert_eq!(max_m, 96);
        assert_eq!(suf_cap, 12);
        assert_eq!(choose_grow_k_draft_for(8, 128, max_m), 12);
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut cursors: Vec<DraftGrowthCursor> =
            vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, suf_cap)];
        for _ in 0..3 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.65, 0.50, 0.35, 0.20, 0.12, 0.08, 0.05]));
        }
        for _ in 0..4 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.45, 0.30, 0.15, 0.08]));
        }
        let used = grow_together(&mut cursors, max_m, grow_tail_lambda_for(8));
        assert_eq!(used, 56);
        assert_eq!(cursors[0].used(), 12);
        assert!(cursors[1..].iter().all(|c| c.used() >= 4));
        assert!(cursors[0].used() > cursors[7].used());
    }

    #[test]
    fn grow_together_fair_gate_caps_even_an_uncapped_suffix_hit() {
        // Defence in depth: even a suffix cursor reserved at 14 rows is
        // held to fair + 2 while peers sit below their fair share.
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut cursors: Vec<DraftGrowthCursor> =
            vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 14)];
        for _ in 0..7 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.55, 0.40, 0.25, 0.15, 0.10, 0.06]));
        }
        let used = grow_together(&mut cursors, 40, grow_tail_lambda_for(8));
        assert_eq!(used, 40);
        assert_eq!(cursors[0].used(), 7);
        assert!(cursors[1..].iter().all(|c| c.used() >= 4));
    }

    #[test]
    fn grow_together_hot_stream_takes_surplus_when_peers_exhausted() {
        // Peers have only 3 nodes each: once they are exhausted the floor
        // is met, so the hot stream must be allowed its full suffix cap
        // rather than being starved by low-confidence peers.
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut cursors: Vec<DraftGrowthCursor> =
            vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 8)];
        for _ in 0..7 {
            cursors.push(synthetic_planner_tree(&[1.0, 0.40, 0.25]));
        }
        let used = grow_together(&mut cursors, 40, grow_tail_lambda_for(8));
        assert_eq!(used, 29);
        assert_eq!(cursors[0].used(), 8);
        assert!(cursors[1..].iter().all(|c| c.used() == 3));
    }

    #[test]
    fn grow_together_one_to_four_streams_is_unchanged() {
        // Single stream: no fair gate, grows to its own cap.
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut single = vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 24)];
        assert_eq!(grow_together(&mut single, 28, GROW_TAIL_LAMBDA), 24);
        assert_eq!(single[0].used(), 24);
        // Two streams: the pre-fairness suffix hog is preserved exactly.
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut pair = vec![
            DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 24),
            synthetic_planner_tree(&[1.0, 0.45, 0.25, 0.12, 0.05, 0.02]),
        ];
        assert_eq!(grow_together(&mut pair, 28, GROW_TAIL_LAMBDA), 28);
        assert_eq!(pair[0].used(), 24);
        // Four streams: the hot stream still exceeds fair + 2 (9 at
        // `28 / 4`), proving the `>= 5` fair gate does not leak into `<= 4`.
        let suf_draft: Vec<u32> = (100..123).collect();
        let mut quad: Vec<DraftGrowthCursor> =
            vec![DraftGrowthCursor::from_suffix_linear(99, &suf_draft, 24)];
        for _ in 0..3 {
            quad.push(synthetic_planner_tree(&[1.0, 0.45, 0.25, 0.12, 0.05, 0.02]));
        }
        assert_eq!(grow_together(&mut quad, 28, GROW_TAIL_LAMBDA), 28);
        assert_eq!(quad[0].used(), 24);
        // The surrounding policy knobs for `1..=4` are bit-identical too,
        // except batch_max_m_for which is now concurrency/backend-aware:
        // Q4TC stays 64, MixedIq drops to the M=32 RM4 shape.
        for n_spec in 1..=4 {
            assert_eq!(grow_tail_lambda_for(n_spec), GROW_TAIL_LAMBDA);
            assert_eq!(batch_max_m_for(false, n_spec), 64);
            assert_eq!(batch_max_m_for(true, n_spec), 32);
            assert_eq!(choose_grow_k_draft_for(n_spec, 128, 64), 16);
        }
    }

    #[test]
    fn fill_bucket_free_slots_fills_up_to_canonical_bucket() {
        let mut cursors = vec![
            synthetic_planner_tree(&[1.0, 0.50, 0.30, 0.10, 0.03, 0.02, 0.01]),
            synthetic_planner_tree(&[1.0, 0.50, 0.30, 0.10, 0.035, 0.025, 0.015]),
        ];
        // total_used = 8, n_plain = 1 -> total = 9 -> canonical_pad_m(9) = 16 -> target_spec = 15 (capped at 14 available).
        let used = grow_together(&mut cursors, 32, GROW_TAIL_LAMBDA);
        assert_eq!(used, 8);
        let filled = fill_bucket_free_slots(&mut cursors, 32, 1, used);
        assert_eq!(filled, 14);
        assert_eq!(cursors[0].used(), 7);
        assert_eq!(cursors[1].used(), 7);
    }
}
