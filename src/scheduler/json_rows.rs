//! JSON-mode candidate filtering, for one sampled row and for the rows of a draft tree.

use crate::chat::FastJsonGuard;
use crate::spec::DraftTree;
use crate::tokenizer::Tokenizer;
use anyhow::Result;

const NO_CANDIDATE: &str = "JSON guard excluded all top-k candidate tokens (no silent unfiltered fallback)";

/// The candidates of one row that keep the output valid under the active
/// `llguidance` grammar, in their original order. If none of the GPU top-64
/// candidates are allowed, falls back to `guard.fallback_allowed_token()` to
/// avoid a mid-generation `NO_CANDIDATE` deadlock.
pub(super) fn allowed_candidates(ids: &[i32], vals: &[f32], guard: &mut FastJsonGuard, _tok: &Tokenizer) -> Result<(Vec<i32>, Vec<f32>)> {
    let kept: (Vec<i32>, Vec<f32>) = ids
        .iter()
        .zip(vals)
        .filter(|&(&id, _)| id >= 0 && guard.allow_token(id as u32))
        .unzip();
    if kept.0.is_empty() {
        if let Some(fb) = guard.fallback_allowed_token() {
            tracing::debug!(
                "grammar guard: top-k had 0 allowed candidates; falling back to allowed token {}",
                fb
            );
            return Ok((vec![fb as i32], vec![0.0]));
        }
        anyhow::bail!(NO_CANDIDATE);
    }
    Ok(kept)
}

/// Target rows of a draft tree with every candidate removed that JSON mode forbids at that node.
/// Verifying the tree on them samples from the same distribution as `allowed_candidates` on one token at a time,
/// which includes its fallback for a row without any allowed candidate.
pub(super) struct GuardedTreeRows {
    pub ids: Vec<i32>,
    pub vals: Vec<f32>,
    /// Nodes where not even the fallback finds an allowed token.
    dead: Vec<bool>,
}

impl GuardedTreeRows {
    /// `guard` is the state after the root token, which was already emitted.
    pub fn new(tree: &DraftTree, ids: &[i32], vals: &[f32], k: usize, guard: &FastJsonGuard) -> Self {
        let n = tree.tokens.len();
        let mut rows = Self { ids: ids[..n * k].to_vec(), vals: vals[..n * k].to_vec(), dead: vec![false; n] };
        let mut guards = vec![guard.clone(); n];
        for node in 0..n {
            // Parents come before their children.
            for &child in &tree.children[node] {
                let mut g = guards[node].clone();
                g.advance_token(tree.tokens[child]);
                guards[child] = g;
            }
            // Generation stops at the token that completes the grammar: the row after it is never emitted.
            if guards[node].finished {
                continue;
            }
            let (row_ids, row_vals) = (&mut rows.ids[node * k..][..k], &mut rows.vals[node * k..][..k]);
            let mut kept = 0;
            for i in 0..k {
                if row_ids[i] >= 0 && guards[node].allow_token(row_ids[i] as u32) {
                    row_ids[kept] = row_ids[i];
                    row_vals[kept] = row_vals[i];
                    kept += 1;
                }
            }
            if kept == 0 {
                if let Some(fb) = guards[node].fallback_allowed_token() {
                    (row_ids[0], row_vals[0]) = (fb as i32, 0.0);
                    kept = 1;
                }
            }
            // Zero-probability tail so the sampler sees kept candidates only.
            row_ids[kept..].fill(-1);
            row_vals[kept..].fill(f32::NEG_INFINITY);
            rows.dead[node] = kept == 0;
        }
        rows
    }

    #[cfg(test)]
    fn with_bytes<'a>(
        tree: &DraftTree,
        ids: &[i32],
        vals: &[f32],
        k: usize,
        guard: &FastJsonGuard,
        bytes: impl Fn(u32) -> &'a [u8],
    ) -> Self {
        let n = tree.tokens.len();
        let mut rows = Self { ids: ids[..n * k].to_vec(), vals: vals[..n * k].to_vec(), dead: vec![false; n] };
        let mut guards = vec![guard.clone(); n];
        for node in 0..n {
            // Parents come before their children.
            for &child in &tree.children[node] {
                let mut g = guards[node].clone();
                g.advance(bytes(tree.tokens[child]));
                guards[child] = g;
            }
            // Generation stops at the token that completes the JSON: the row after it is never emitted.
            if guards[node].finished {
                continue;
            }
            let (row_ids, row_vals) = (&mut rows.ids[node * k..][..k], &mut rows.vals[node * k..][..k]);
            let mut kept = 0;
            for i in 0..k {
                if row_ids[i] >= 0 && guards[node].allow_bytes(bytes(row_ids[i] as u32)) {
                    row_ids[kept] = row_ids[i];
                    row_vals[kept] = row_vals[i];
                    kept += 1;
                }
            }
            // Zero-probability tail so the sampler sees kept candidates only.
            row_ids[kept..].fill(-1);
            row_vals[kept..].fill(f32::NEG_INFINITY);
            rows.dead[node] = kept == 0;
        }
        rows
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
    use crate::chat::GrammarEngine;
    use crate::planner::HybridDraftPlanner;
    use crate::spec::{exp_race_draw, target_dist, verify_ze_tree, SampleParams};

    const K: usize = 4;
    const PIECES: [&[u8]; 8] = [b"{", b"\"a", b"\"", b":1", b"}", b"}}", b"x\n", b"]"];

    fn bytes(id: u32) -> &'static [u8] {
        PIECES[id as usize]
    }

    /// Output so far: `{`.
    fn opened() -> FastJsonGuard {
        let mut g = FastJsonGuard::new(true);
        g.advance(b"{");
        g
    }

    fn allowed(row: &[i32], vals: &[f32], g: &FastJsonGuard) -> (Vec<i32>, Vec<f32>) {
        row.iter().zip(vals).filter(|&(&id, _)| id >= 0 && g.allow_bytes(bytes(id as u32))).unzip()
    }

    /// The tree verifiers must return exactly what one guarded token at a time returns.
    #[test]
    fn guarded_tree_equals_one_guarded_token_at_a_time() {
        let draft = [1u32, 2, 3, 4]; // `"a` `"` `:1` `}` completes the JSON
        let tree = DraftTree::from_linear(0, &draft);
        // The best candidate of rows 0 and 3 (`}}`) and of row 1 (`x\n`, a raw newline in a string) is forbidden.
        let ids = [5, 1, 4, 3, 6, 2, 1, 3, 3, 4, 1, 0, 5, 4, 3, 1, 0, 1, 2, 3];
        let vals: Vec<f32> = (0..5).flat_map(|_| [3.0f32, 2.5, 0.5, 0.1]).collect();
        let rows = GuardedTreeRows::with_bytes(&tree, &ids, &vals, K, &opened(), bytes);
        for (temperature, seeds) in [(0.0f32, 1u64), (1.0, 400)] {
            for seed in 0..seeds {
                let params = SampleParams { temperature, top_p: 0.95, top_k: 64, min_p: 0.0, seed };
                let (path, accepted, bonus) = verify_ze_tree(&tree, &rows.ids, &rows.vals, K, 7, &params);
                rows.check(&path).unwrap();
                let mut got = accepted.clone();
                got.push(bonus);
                let mut g = opened();
                for (i, &id) in got.iter().enumerate() {
                    if g.finished {
                        break;
                    }
                    let row = i * K..(i + 1) * K;
                    let (a_ids, a_vals) = allowed(&ids[row.clone()], &vals[row], &g);
                    let dist = target_dist(&a_ids, &a_vals, &params);
                    let want = if temperature <= 1e-5 { dist[0].0 } else { exp_race_draw(&dist, seed, 7 + i).0 };
                    assert_eq!(id, want, "seed {seed} token {i}");
                    g.advance(bytes(id));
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
        // `}}` is drafted most often, but forbidden after `{`.
        let drafts = [5u32, 1].map(|id| {
            let mut tree = DraftTree::from_linear(0, &[id]);
            tree.drawn = vec![1, -1];
            tree.odds = vec![vec![(5, 0.6), (1, 0.4)], Vec::new()];
            tree
        });
        let (ids, vals) = ([5, 1, 4, 3, 1, 2, 3, 4], [2.0f32, 1.4, 0.7, -0.2, 1.0, 0.5, 0.2, 0.1]);
        let params = SampleParams { temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0, seed: 1 };
        let rows = drafts.each_ref().map(|tree| GuardedTreeRows::with_bytes(tree, &ids, &vals, K, &opened(), bytes));
        let (a_ids, a_vals) = allowed(&ids[..K], &vals[..K], &opened());
        assert!(!a_ids.contains(&5));
        let want = target_dist(&a_ids, &a_vals, &params);
        let mut planner = HybridDraftPlanner::new(3);
        let (mut counts, trials) = ([0u32; 8], 100_000);
        for i in 0..trials {
            let d = usize::from(i % 5 >= 3); // 60% / 40%, as in `odds`
            let (_, accepted, bonus) = planner.verify_tree(&drafts[d], &rows[d].ids, &rows[d].vals, K, &params);
            assert!(d == 1 || accepted.is_empty(), "accepted a forbidden token");
            counts[accepted.first().copied().unwrap_or(bonus) as usize] += 1;
        }
        for id in 0..8u32 {
            let p = want.iter().find(|w| w.0 == id).map_or(0.0, |w| w.1);
            assert!((counts[id as usize] as f32 / trials as f32 - p).abs() < 0.006, "token {id}");
        }
    }

    /// The model does not know the schema: after `{"` it offers no token of the only allowed key.
    #[test]
    fn a_node_without_candidates_takes_the_fallback_of_one_token_at_a_time() {
        let schema = serde_json::json!({
            "type": "object", "required": ["engine"], "additionalProperties": false, "properties": { "engine": { "type": "string" } }
        });
        let mut g = FastJsonGuard::from_matcher(GrammarEngine::single_byte().unwrap().compile_json_schema(schema).unwrap());
        g.advance_token(u32::from(b'{'));
        let tree = DraftTree::from_linear(u32::from(b'{'), &[u32::from(b'"'), u32::from(b's')]);
        let ids: Vec<i32> = b"\"sabstabtabs".iter().map(|&b| i32::from(b)).collect();
        let vals = [3.0f32, 2.0, 1.0, 0.5].repeat(3);
        let rows = GuardedTreeRows::new(&tree, &ids, &vals, K, &g);
        for (temperature, top_k) in [(0.0, 64), (1.0, 64)] {
            let params = SampleParams { temperature, top_p: 0.95, top_k, min_p: 0.0, seed: 1 };
            let (path, accepted, bonus) = verify_ze_tree(&tree, &rows.ids, &rows.vals, K, 1, &params);
            rows.check(&path).unwrap();
            assert_eq!((accepted, bonus), (vec![u32::from(b'"')], u32::from(b'e')));
        }
    }

    #[test]
    fn a_reached_node_without_candidates_is_an_error() {
        let tree = DraftTree::from_linear(0, &[1]);
        // `"a` is all but certain after `{`, and then only a raw newline is offered.
        let ids = [1, 2, 3, 4, 6, 6, 6, 6];
        let vals = [90.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let rows = GuardedTreeRows::with_bytes(&tree, &ids, &vals, K, &opened(), bytes);
        for (temperature, top_k) in [(0.0, 64), (1.0, 1), (1.0, 64)] {
            let params = SampleParams { temperature, top_p: 0.95, top_k, min_p: 0.0, seed: 1 };
            let (path, _, _) = verify_ze_tree(&tree, &rows.ids, &rows.vals, K, 1, &params);
            assert_eq!(path, [0, 1]);
            assert!(rows.check(&path).is_err());
            assert!(rows.check(&[0]).is_ok());
        }
    }
}
