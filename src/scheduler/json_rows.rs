//! JSON-mode candidate filtering, for one sampled row and for the rows of a draft tree.

use super::state::ServerMetrics;
use crate::chat::FastJsonGuard;
use crate::spec::DraftTree;
use anyhow::Result;
use llguidance::toktrie::SimpleVob;

const NO_CANDIDATE: &str = "JSON guard excluded all top-k candidate tokens (no silent unfiltered fallback)";

type FallbackFn<'a> = dyn FnMut(&SimpleVob) -> Result<(Vec<i32>, Vec<f32>)> + 'a;
type TreeFallbackFn<'a> = dyn FnMut(usize, &SimpleVob) -> Result<(Vec<i32>, Vec<f32>)> + 'a;

/// The candidates of one row that keep the output valid under the active
/// `llguidance` grammar, in their original order. If none of the GPU top-k
/// candidates are allowed, `fallback_fn` is asked for exact full-vocab
/// candidates under the guard's mask (e.g. `GlimmerEngine::masked_topk_row`);
/// with no `fallback_fn`, the lowest allowed token is used. Returns
/// `(ids, vals, used_fallback)`.
pub(super) fn allowed_candidates(
    ids: &[i32],
    vals: &[f32],
    guard: &mut FastJsonGuard,
    mut fallback_fn: Option<&mut FallbackFn<'_>>,
    metrics: Option<&ServerMetrics>,
) -> Result<(Vec<i32>, Vec<f32>, bool)> {
    let kept: (Vec<i32>, Vec<f32>) = ids
        .iter()
        .zip(vals)
        .filter(|&(&id, _)| id >= 0 && guard.allow_token(id as u32))
        .unzip();
    if !kept.0.is_empty() {
        return Ok((kept.0, kept.1, false));
    }
    if let Some(mask) = guard.mask() {
        match &mut fallback_fn {
            Some(f) => {
                let (fb_ids, fb_vals) = f(mask)?;
                if !fb_ids.is_empty() {
                    if let Some(m) = metrics {
                        m.note_json_guard_fallback(1);
                    }
                    tracing::info!(
                        fallback = "full_vocab",
                        candidates = fb_ids.len(),
                        "json guard full-vocab fallback triggered"
                    );
                    return Ok((fb_ids, fb_vals, true));
                }
            }
            None => {
                if let Some(fb) = mask.first_bit_set() {
                    if let Some(m) = metrics {
                        m.note_json_guard_fallback(1);
                    }
                    tracing::info!(
                        fallback = "first_allowed",
                        token_id = fb,
                        "json guard fallback triggered"
                    );
                    return Ok((vec![fb as i32], vec![0.0], true));
                }
            }
        }
    }
    anyhow::bail!(NO_CANDIDATE)
}

/// Target rows of a draft tree with every candidate removed that JSON mode forbids at that node.
/// Verifying the tree on them samples from the same distribution as `allowed_candidates` on one token at a time.
pub(super) struct GuardedTreeRows {
    pub ids: Vec<i32>,
    pub vals: Vec<f32>,
    /// Nodes without any allowed candidate.
    dead: Vec<bool>,
    /// Nodes whose row was filled by `fallback_fn` / the first allowed token
    /// because the GPU top-k row had no allowed candidate.
    pub(super) used_fallback: Vec<bool>,
}

impl GuardedTreeRows {
    /// `guard` is the state after the root token, which was already emitted.
    pub fn new(
        tree: &DraftTree,
        ids: &[i32],
        vals: &[f32],
        k: usize,
        guard: &FastJsonGuard,
        mut fallback_fn: Option<&mut TreeFallbackFn<'_>>,
        metrics: Option<&ServerMetrics>,
    ) -> Result<Self> {
        let n = tree.tokens.len();
        let mut rows = Self {
            ids: ids[..n * k].to_vec(),
            vals: vals[..n * k].to_vec(),
            dead: vec![false; n],
            used_fallback: vec![false; n],
        };
        let mut g = guard.clone();
        Self::visit(tree, &mut rows, k, 0, &mut g, &mut fallback_fn, metrics)?;
        Ok(rows)
    }

    /// Reachable DFS over `tree` on a single cloned guard: advance into a
    /// child, filter its row, recurse into reachable children only, then
    /// `rollback(1)` back to the parent state (restoring a pre-advance clone
    /// only when the rollback is declined).
    fn visit(
        tree: &DraftTree,
        rows: &mut Self,
        k: usize,
        node: usize,
        g: &mut FastJsonGuard,
        fallback_fn: &mut Option<&mut TreeFallbackFn<'_>>,
        metrics: Option<&ServerMetrics>,
    ) -> Result<()> {
        // Generation stops at the token that completes the grammar: the row after it is never emitted.
        if g.finished {
            return Ok(());
        }
        let (row_ids, row_vals) = (&mut rows.ids[node * k..][..k], &mut rows.vals[node * k..][..k]);
        let mut kept = 0;
        for i in 0..k {
            if row_ids[i] >= 0 && g.allow_token(row_ids[i] as u32) {
                row_ids[kept] = row_ids[i];
                row_vals[kept] = row_vals[i];
                kept += 1;
            }
        }
        if kept == 0 {
            rows.used_fallback[node] = true;
            if let Some(mask) = g.mask() {
                let fb: Option<(Vec<i32>, Vec<f32>)> = match &mut *fallback_fn {
                    Some(f) => Some(f(node, mask)?),
                    None => mask.first_bit_set().map(|fb| (vec![fb as i32], vec![0.0])),
                };
                if let Some((fb_ids, fb_vals)) = fb {
                    if let Some(m) = metrics {
                        m.note_json_guard_fallback(1);
                    }
                    tracing::info!(
                        fallback = if fallback_fn.is_some() { "full_vocab" } else { "first_allowed" },
                        node = node,
                        candidates = fb_ids.len(),
                        "json guard tree fallback triggered"
                    );
                    let copy = fb_ids.len().min(fb_vals.len()).min(k);
                    row_ids[..copy].copy_from_slice(&fb_ids[..copy]);
                    row_vals[..copy].copy_from_slice(&fb_vals[..copy]);
                    kept = copy;
                }
            }
        }
        // Zero-probability tail so the sampler sees kept candidates only.
        row_ids[kept..].fill(-1);
        row_vals[kept..].fill(f32::NEG_INFINITY);
        rows.dead[node] = kept == 0;
        if kept == 0 {
            return Ok(());
        }
        let kept_ids: Vec<i32> = row_ids[..kept].to_vec();
        for &child in &tree.children[node] {
            if !kept_ids.contains(&(tree.tokens[child] as i32)) {
                continue;
            }
            let before = g.clone();
            if !g.try_advance_token(tree.tokens[child]) {
                continue;
            }
            Self::visit(tree, rows, k, child, g, fallback_fn, metrics)?;
            if !g.rollback(1) {
                *g = before;
            }
        }
        Ok(())
    }

    /// The logit emitted for `tok_id` at `node`, only when that node's row
    /// came from the full-vocab fallback; otherwise `None`.
    pub fn emitted_logit(&self, node: usize, tok_id: u32) -> Option<f32> {
        if !self.used_fallback.get(node).copied().unwrap_or(false) {
            return None;
        }
        let n = self.dead.len();
        if n == 0 {
            return None;
        }
        let k = self.ids.len() / n;
        let row_ids = self.ids.get(node * k..(node + 1) * k)?;
        let row_vals = self.vals.get(node * k..(node + 1) * k)?;
        row_ids
            .iter()
            .zip(row_vals)
            .find(|(id, _)| **id == tok_id as i32)
            .map(|(_, val)| *val)
    }

    /// Fails when the verified path ends on a node where JSON mode allows no candidate.
    pub fn check(&self, path: &[usize]) -> Result<()> {
        if path.iter().any(|&node| self.dead[node]) {
            anyhow::bail!(NO_CANDIDATE);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat::{FastJsonGuard, GrammarEngine};
    use crate::planner::HybridDraftPlanner;
    use crate::spec::{exp_race_draw, target_dist, verify_ze_tree, SampleParams};
    use serde_json::{json, Value};
    use std::cmp::Ordering;

    const K: usize = 4;

    fn feed(g: &mut FastJsonGuard, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| g.try_advance_token(b as u32))
    }

    fn schema_guard(engine: &GrammarEngine, schema: Value) -> FastJsonGuard {
        FastJsonGuard::from_matcher(engine.compile_json_schema(schema).unwrap())
    }

    fn integer_schema() -> Value {
        json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false})
    }

    /// Guard in the state after the anchor token `{`.
    fn opened_schema(engine: &GrammarEngine) -> FastJsonGuard {
        let mut g = schema_guard(engine, integer_schema());
        assert!(feed(&mut g, b"{"));
        g
    }

    fn opened_json_object() -> FastJsonGuard {
        let mut g = FastJsonGuard::new(true);
        assert!(g.try_advance_token(b'{' as u32));
        g
    }

    /// The tree verifiers must return exactly what one guarded token at a time returns.
    #[test]
    fn guarded_tree_equals_one_guarded_token_at_a_time() {
        let engine = GrammarEngine::single_byte().unwrap();
        let draft = [b'"' as u32, b'a' as u32, b'"' as u32, b':' as u32, b'1' as u32, b'}' as u32];
        let tree = DraftTree::from_linear(b'{' as u32, &draft);
        // Each row's top candidate is forbidden; the draft token is the top
        // allowed candidate, with whitespace as a second allowed candidate
        // where it is a safe continuation.
        let ids: [i32; 28] = [
            b'x' as i32, b'"' as i32, b' ' as i32, b'1' as i32, //
            10, b'a' as i32, 1, 2, //
            10, b'"' as i32, 1, 2, //
            b'1' as i32, b':' as i32, b'a' as i32, 1, //
            b'"' as i32, b'1' as i32, b' ' as i32, 1, //
            b'x' as i32, b'}' as i32, b' ' as i32, 1, //
            b'x' as i32, b' ' as i32, 1, 2,
        ];
        let vals: Vec<f32> = (0..7).flat_map(|_| [3.0f32, 2.5, 0.5, 0.1]).collect();
        let rows = GuardedTreeRows::new(&tree, &ids, &vals, K, &opened_schema(&engine), None, None).unwrap();
        assert!(rows.used_fallback.iter().all(|&used| !used));
        for (temperature, seeds) in [(0.0f32, 1u64), (1.0, 400)] {
            for seed in 0..seeds {
                let params = SampleParams { temperature, top_p: 0.95, top_k: 64, min_p: 0.0, seed };
                let (path, accepted, bonus) = verify_ze_tree(&tree, &rows.ids, &rows.vals, K, 7, &params);
                rows.check(&path).unwrap();
                let mut got = accepted.clone();
                got.push(bonus);
                let mut g = opened_schema(&engine);
                for (i, &id) in got.iter().enumerate() {
                    if g.finished {
                        break;
                    }
                    let row = i * K..(i + 1) * K;
                    let (a_ids, a_vals, used) = allowed_candidates(&ids[row.clone()], &vals[row], &mut g, None, None).unwrap();
                    assert!(!used, "row {i} should keep a top-k candidate");
                    let dist = target_dist(&a_ids, &a_vals, &params);
                    let want = if temperature <= 1e-5 {
                        dist[0].0
                    } else {
                        exp_race_draw(&dist, seed, 7 + i).0
                    };
                    assert_eq!(id, want, "seed {seed} token {i}");
                    assert!(g.try_advance_token(id), "sampled token {id} must be allowed");
                }
                if temperature == 0.0 {
                    assert_eq!(accepted, draft);
                }
            }
        }
    }

    /// The planner accepts by rejection sampling: with a draft drawn from `odds`,
    /// the first token must follow the guarded distribution.
    #[test]
    fn planner_samples_the_guarded_distribution() {
        let engine = GrammarEngine::single_byte().unwrap();
        let drafts = [b'x' as u32, b'"' as u32].map(|id| {
            let mut tree = DraftTree::from_linear(b'{' as u32, &[id]);
            tree.drawn = vec![1, -1];
            tree.odds = vec![vec![(b'x' as u32, 0.6), (b'"' as u32, 0.4)], Vec::new()];
            tree
        });
        // Row 0 keeps only `"`; row 1 (after `"`) keeps at least `a`.
        let (ids, vals) = (
            [b'x' as i32, b'"' as i32, b'1' as i32, b'a' as i32, b'a' as i32, b'1' as i32, b'"' as i32, 10],
            [2.0f32, 1.4, 0.7, -0.2, 1.0, 0.5, 0.2, 0.1],
        );
        let params = SampleParams { temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0, seed: 1 };
        let rows = drafts
            .each_ref()
            .map(|tree| GuardedTreeRows::new(tree, &ids, &vals, K, &opened_schema(&engine), None, None).unwrap());
        let (a_ids, a_vals, _used) = allowed_candidates(&ids[..K], &vals[..K], &mut opened_schema(&engine), None, None).unwrap();
        assert!(!a_ids.contains(&(b'x' as i32)));
        let want = target_dist(&a_ids, &a_vals, &params);
        let mut planner = HybridDraftPlanner::new(3);
        let (mut counts, trials) = ([0u32; 128], 100_000);
        for i in 0..trials {
            let d = usize::from(i % 5 >= 3); // 60% / 40%, as in `odds`
            let (_, accepted, bonus) = planner.verify_tree(&drafts[d], &rows[d].ids, &rows[d].vals, K, &params);
            assert!(d == 1 || accepted.is_empty(), "accepted a forbidden token");
            counts[accepted.first().copied().unwrap_or(bonus) as usize] += 1;
        }
        for id in 0..128u32 {
            let p = want.iter().find(|w| w.0 == id).map_or(0.0, |w| w.1);
            assert!((counts[id as usize] as f32 / trials as f32 - p).abs() < 0.006, "token {id}");
        }
    }

    /// Mock of `masked_topk_row`: exact full-vocab scan over a byte-id logit
    /// table, restricted to the mask, sorted by logit descending (ties by
    /// lower id), truncated to `k`.
    fn full_vocab_fallback<'a>(table: &'a [(u32, f32)], k: usize) -> impl FnMut(&SimpleVob) -> Result<(Vec<i32>, Vec<f32>)> + 'a {
        move |mask| {
            let mut cand: Vec<(i32, f32)> = (0u32..256)
                .filter(|&id| mask.is_allowed(id))
                .map(|id| {
                    (
                        id as i32,
                        table.iter().find(|&&(tid, _)| tid == id).map_or(0.0, |&(_, v)| v),
                    )
                })
                .collect();
            cand.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(Ordering::Equal).then(a.0.cmp(&b.0)));
            cand.truncate(k);
            Ok(cand.into_iter().unzip())
        }
    }

    fn bool_int_schema() -> Value {
        json!({"type": "object", "properties": {"ok": {"type": "boolean"}, "count": {"type": "integer"}}, "required": ["ok", "count"], "additionalProperties": false})
    }

    fn guard_after(engine: &GrammarEngine, prefix: &[u8]) -> FastJsonGuard {
        let mut g = schema_guard(engine, bool_int_schema());
        assert!(feed(&mut g, prefix), "prefix {prefix:?} must feed");
        g
    }

    fn check_fallback_case(
        engine: &GrammarEngine,
        prefix: &[u8],
        row_ids: &[i32],
        row_vals: &[f32],
        table: &[(u32, f32)],
        want_first: u32,
    ) {
        let mut fb = full_vocab_fallback(table, K);
        let (ids, vals, used) = allowed_candidates(row_ids, row_vals, &mut guard_after(engine, prefix), Some(&mut fb), None).unwrap();
        assert!(used);
        assert_eq!(ids[0], want_first as i32, "highest-logit allowed token must win");
        let mut fb2 = full_vocab_fallback(table, K);
        let tree = DraftTree::from_linear(b'{' as u32, &[]);
        let rows = GuardedTreeRows::new(
            &tree,
            row_ids,
            row_vals,
            K,
            &guard_after(engine, prefix),
            Some(&mut |_node, mask| fb2(mask)),
            None,
        )
        .unwrap();
        assert!(rows.used_fallback[0]);
        assert_eq!(&rows.ids[..ids.len()], &ids[..]);
        assert_eq!(&rows.vals[..vals.len()], &vals[..]);
        assert_eq!(rows.emitted_logit(0, want_first), Some(vals[0]));
        assert_eq!(rows.emitted_logit(0, b'x' as u32), None);
    }

    /// `kept == 0` full-vocab fallback: the highest-logit allowed token beats
    /// a lower-ID allowed token, with exact parity between the two entry points.
    #[test]
    fn full_vocab_fallback_picks_highest_logit_allowed_token() {
        let engine = GrammarEngine::single_byte().unwrap();
        // After `{"ok":` only `t`/`f` (and whitespace) are allowed: `t` (116)
        // beats lower-ID `f` (102) on logit, not on id.
        check_fallback_case(
            &engine,
            br#"{"ok":"#,
            &[b'x' as i32, b'1' as i32, b'"' as i32, b'a' as i32],
            &[4.0, 3.0, 2.0, 1.0],
            &[(b't' as u32, 5.0), (b'f' as u32, 1.0)],
            b't' as u32,
        );
        // After `{"ok":true,"count":` digits are allowed: `2` beats lower-ID `0`.
        check_fallback_case(
            &engine,
            br#"{"ok":true,"count":"#,
            &[b'"' as i32, b't' as i32, b'x' as i32, b'a' as i32],
            &[4.0, 3.0, 2.0, 1.0],
            &[(b'2' as u32, 4.0), (b'0' as u32, 1.0), (b'1' as u32, 2.0)],
            b'2' as u32,
        );
    }

    /// Children whose draft token was excluded at the parent are never
    /// visited, so their rows never trigger a full-vocab fallback.
    #[test]
    fn unreachable_subtree_is_not_visited() {
        let tree = DraftTree {
            tokens: vec![b'{' as u32, b'"' as u32, b'1' as u32],
            depths: vec![0, 1, 1],
            masks: vec![1, 0b11, 0b101],
            children: vec![vec![1, 2], Vec::new(), Vec::new()],
            drawn: vec![-1; 3],
            odds: vec![Vec::new(); 3],
        };
        // Root keeps only `"` (child 1); child 2's token `1` is excluded.
        // Both child rows have no allowed candidate, so only child 1's
        // fallback may fire.
        let ids = [b'x' as i32, b'"' as i32, b'1' as i32, 97, 10, 1, 2, 3, 10, 1, 2, 3];
        let vals = [3.0f32, 2.5, 0.5, 0.1, 2.0, 1.9, 1.8, 1.7, 2.0, 1.9, 1.8, 1.7];
        let mut calls: Vec<usize> = Vec::new();
        let mut fallback = |node: usize, _mask: &SimpleVob| -> Result<(Vec<i32>, Vec<f32>)> {
            calls.push(node);
            Ok((vec![b'a' as i32], vec![9.0]))
        };
        let rows = GuardedTreeRows::new(&tree, &ids, &vals, K, &opened_json_object(), Some(&mut fallback), None).unwrap();
        assert_eq!(calls, vec![1]);
        assert_eq!(rows.used_fallback, vec![false, true, false]);
        assert_eq!(rows.dead, vec![false; 3]);
        assert_eq!(rows.ids[4], b'a' as i32);
        assert_eq!(rows.vals[4], 9.0);
        assert_eq!(&rows.ids[8..], &[10, 1, 2, 3]);
    }

    #[test]
    fn a_reached_node_without_candidates_is_an_error() {
        let engine = GrammarEngine::single_byte().unwrap();
        let tree = DraftTree::from_linear(b'{' as u32, &[b'"' as u32]);
        // Row 1 (after `"`) has no allowed candidate and the fallback
        // returns nothing: the node is dead, `check` fails on a path
        // through it, and `allowed_candidates` bails.
        let ids = [b'x' as i32, b'"' as i32, b'1' as i32, 97, 10, 1, 2, 3];
        let vals = [3.0f32, 2.5, 0.5, 0.1, 3.0, 2.5, 0.5, 0.1];
        let mut fallback = |_node: usize, _mask: &SimpleVob| -> Result<(Vec<i32>, Vec<f32>)> { Ok((Vec::new(), Vec::new())) };
        let rows = GuardedTreeRows::new(&tree, &ids, &vals, K, &opened_schema(&engine), Some(&mut fallback), None).unwrap();
        assert!(rows.used_fallback[1]);
        assert!(rows.dead[1]);
        assert!(!rows.dead[0]);
        assert!(rows.check(&[0, 1]).unwrap_err().to_string().contains(NO_CANDIDATE));
        assert!(rows.check(&[0]).is_ok());
        let mut g = opened_schema(&engine);
        assert!(g.try_advance_token(b'"' as u32));
        let mut empty = |_mask: &SimpleVob| -> Result<(Vec<i32>, Vec<f32>)> { Ok((Vec::new(), Vec::new())) };
        let err = allowed_candidates(&ids[K..], &vals[K..], &mut g, Some(&mut empty), None).unwrap_err();
        assert!(err.to_string().contains(NO_CANDIDATE));
    }
}
