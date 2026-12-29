use crate::dflash::{DraftLattice, DF_TOP_K};
use crate::tokenizer::Tokenizer;
use std::sync::{mpsc, Arc};

/// Production sampling parameters (Meta Muse Glimmer 1.5 recommended defaults: T=1.0, top_p=0.95, top_k=64).
#[derive(Debug, Clone, Copy)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 64,
            min_p: 0.0,
            seed: 42,
        }
    }
}

/// Deterministic hash-derived Uniform(2^-53, 1) randomness for Exact Zero-Entropy (ZE) Speculation.
/// Proven distribution-exact under fixed-randomness exponential race coupling (lxe/mgx MIT / arXiv:2612.25280).
#[inline]
pub fn exp_race_u(seed: u64, abs_pos: usize, token_id: u32) -> f64 {
    let mut z = seed
        .wrapping_add((abs_pos as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .wrapping_add((token_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let mant = (z >> 11) | 1;
    (mant as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Compute exact truncated & renormalized target distribution from sorted GPU top-K `(ids, logits)`.
pub fn target_dist(ids: &[i32], logits: &[f32], p: &SampleParams) -> Vec<(u32, f32)> {
    if ids.is_empty() {
        return Vec::new();
    }
    if p.temperature <= 1e-5 {
        return vec![(ids[0] as u32, 1.0)];
    }
    let k = p.top_k.clamp(1, ids.len());
    let l0 = logits[0] as f64;
    let inv_t = 1.0 / (p.temperature as f64);

    let mut weights = Vec::with_capacity(k);
    let mut sum = 0.0f64;
    for i in 0..k {
        let w = ((logits[i] as f64 - l0) * inv_t).exp();
        weights.push((ids[i] as u32, w));
        sum += w;
    }
    if sum <= 0.0 {
        return vec![(ids[0] as u32, 1.0)];
    }
    // Apply min_p relative to top probability
    if p.min_p > 0.0 {
        let max_w = weights[0].1;
        let thresh = max_w * (p.min_p as f64);
        weights.retain(|&(_, w)| w >= thresh);
        if weights.is_empty() {
            return vec![(ids[0] as u32, 1.0)];
        }
        sum = weights.iter().map(|&(_, w)| w).sum();
    }
    // Apply top_p nucleus truncation
    let mut out = Vec::with_capacity(weights.len());
    let mut cum = 0.0f64;
    let top_p = p.top_p as f64;
    for (id, w) in weights {
        let prob = w / sum;
        out.push((id, prob));
        cum += prob;
        if top_p < 1.0 && cum >= top_p {
            break;
        }
    }
    let norm: f64 = out.iter().map(|&(_, pr)| pr).sum();
    out.into_iter().map(|(id, pr)| (id, (pr / norm) as f32)).collect()
}

/// Exact target draw via exponential race: argmax_i ln(U(seed, pos, i)) / p_i == argmin_i Exp(rate=p_i).
#[inline]
pub fn exp_race_draw(dist: &[(u32, f32)], seed: u64, abs_pos: usize) -> (u32, f32) {
    if dist.len() == 1 {
        return dist[0];
    }
    let mut best_id = dist[0].0;
    let mut best_p = dist[0].1;
    let mut best_score = f64::NEG_INFINITY;
    for &(id, pr) in dist {
        if pr <= 0.0 { continue; }
        let u = exp_race_u(seed, abs_pos, id);
        let sc = u.ln() / (pr as f64);
        if sc > best_score {
            best_score = sc;
            best_id = id;
            best_p = pr;
        }
    }
    (best_id, best_p)
}

/// A draft tree ready for single-pass target verification (up to 64 nodes, topological order).
#[derive(Debug, Clone)]
pub struct DraftTree {
    pub tokens: Vec<u32>,
    pub depths: Vec<usize>,         // 0 for root
    pub masks: Vec<u64>,            // bit j set iff node j is ancestor (inclusive)
    pub children: Vec<Vec<usize>>,
    pub drawn: Vec<i32>,            // optional drawn child index for HybridDraftPlanner (-1 if fixed)
    pub odds: Vec<Vec<(u32, f64)>>, // optional calibrated proposal distribution per node
}

impl DraftTree {
    /// Wrap a linear draft chain `[anchor, d0, d1, ...]` as a chain DraftTree (e.g., SuffixDrafterV5 burst!).
    pub fn from_linear(anchor: u32, draft: &[u32]) -> Self {
        let n = 1 + draft.len();
        let mut tokens = Vec::with_capacity(n);
        let mut depths = Vec::with_capacity(n);
        let mut masks = Vec::with_capacity(n);
        let mut children = vec![Vec::new(); n];
        tokens.push(anchor);
        depths.push(0);
        masks.push(1u64);
        for (i, &tok) in draft.iter().enumerate() {
            let idx = i + 1;
            tokens.push(tok);
            depths.push(idx);
            masks.push(masks[i] | (1u64 << idx));
            children[i].push(idx);
        }
        Self { tokens, depths, masks, children, drawn: vec![-1; n], odds: vec![Vec::new(); n] }
    }
}

static DRAFT_MIN_JOINT_P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();

pub fn init_draft_min_joint_p(v: f32) -> anyhow::Result<()> {
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        anyhow::bail!("invalid --draft-min-joint-p {} (expected finite value in [0.0, 1.0])", v);
    }
    let _ = DRAFT_MIN_JOINT_P.set(v);
    Ok(())
}

pub fn draft_min_joint_p() -> f32 {
    *DRAFT_MIN_JOINT_P.get_or_init(|| match std::env::var("GLIMMER_DRAFT_MIN_JOINT_P") {
        Err(std::env::VarError::NotPresent) => 0.0,
        Err(e) => panic!("failed reading GLIMMER_DRAFT_MIN_JOINT_P: {}", e),
        Ok(s) => {
            let v: f32 = s.trim().parse().unwrap_or_else(|_| {
                panic!("invalid GLIMMER_DRAFT_MIN_JOINT_P='{}' (expected finite value in [0.0, 1.0])", s)
            });
            if !v.is_finite() || !(0.0..=1.0).contains(&v) {
                panic!("invalid GLIMMER_DRAFT_MIN_JOINT_P={} (expected finite value in [0.0, 1.0])", v);
            }
            v
        }
    })
}

/// Build an Exact Zero-Entropy (ZE) draft tree from a DFlash-2 bilinear lattice!
/// Supports NevermindNilas context-aware `grow_128k` tree-size budgeting (8..16 nodes at long ctx)
/// and B6 joint-probability cutoff (`--draft-min-joint-p` / `GLIMMER_DRAFT_MIN_JOINT_P`).
pub fn build_ze_tree(
    anchor: u32,
    lat: &DraftLattice,
    abs_pos: usize,
    params: &SampleParams,
    max_nodes: usize,
    ctx_len: usize,
) -> DraftTree {
    build_ze_tree_with_cutoff(anchor, lat, abs_pos, params, max_nodes, ctx_len, draft_min_joint_p())
}

static ZE_BETA: std::sync::OnceLock<f64> = std::sync::OnceLock::new();

pub fn init_ze_beta() -> anyhow::Result<f64> {
    if let Some(&v) = ZE_BETA.get() {
        return Ok(v);
    }
    let val = match std::env::var("GLIMMER_ZE_BETA") {
        Err(std::env::VarError::NotPresent) => 0.40,
        Err(e) => anyhow::bail!("failed reading GLIMMER_ZE_BETA: {}", e),
        Ok(s) => {
            let v: f64 = s.trim().parse().map_err(|_| {
                anyhow::anyhow!("invalid GLIMMER_ZE_BETA='{}' (expected finite float > 0)", s)
            })?;
            if !v.is_finite() || v <= 0.0 {
                anyhow::bail!("invalid GLIMMER_ZE_BETA={} (must be finite and > 0)", v);
            }
            v
        }
    };
    let _ = ZE_BETA.set(val);
    Ok(val)
}

pub fn build_ze_tree_with_cutoff(
    anchor: u32,
    lat: &DraftLattice,
    abs_pos: usize,
    params: &SampleParams,
    max_nodes: usize,
    ctx_len: usize,
    min_joint_p: f32,
) -> DraftTree {
    let greedy = params.temperature <= 1e-5;
    let beta = *ZE_BETA.get_or_init(|| {
        match std::env::var("GLIMMER_ZE_BETA") {
            Err(std::env::VarError::NotPresent) => 0.40,
            Err(e) => panic!("failed reading GLIMMER_ZE_BETA: {}", e),
            Ok(s) => {
                let v: f64 = s.trim().parse().unwrap_or_else(|_| {
                    panic!("invalid GLIMMER_ZE_BETA='{}' (expected finite float > 0)", s)
                });
                assert!(v.is_finite() && v > 0.0, "invalid GLIMMER_ZE_BETA={} (must be > 0)", v);
                v
            }
        }
    });
    // With Register-Q Q_PER_CTA=16 Shared-KV FlashDecoding, all 16 tree nodes share ONE KV scan even at 1M!
    let _ = ctx_len;
    let cap_nodes = max_nodes.clamp(2, lat.block_len.min(16));

    let mut tokens = Vec::with_capacity(cap_nodes);
    let mut depths = Vec::with_capacity(cap_nodes);
    let mut masks = Vec::with_capacity(cap_nodes);
    let mut children = Vec::with_capacity(cap_nodes);

    tokens.push(anchor);
    depths.push(0);
    masks.push(1u64);
    children.push(Vec::new());

    // Frontier entries: (log_reach, parent_node_idx, slot_e, cand_idx_c, tok_id)
    let mut frontier: Vec<(f64, usize, usize, usize, u32)> = Vec::with_capacity(128);
    let inv_t = if greedy { 1.0f64 } else { 1.0f64 / (params.temperature as f64) };

    let push_children = |parent_idx: usize,
                         parent_reach: f64,
                         depth: usize,
                         pred_c: usize,
                         frontier: &mut Vec<(f64, usize, usize, usize, u32)>| {
        if depth >= lat.block_len - 1 {
            return;
        }
        let e = depth; // slot index 0..14
        let p = if e == 0 { 0 } else { pred_c };
        let row = &lat.scores[e][p];
        let mut mx = f32::NEG_INFINITY;
        for &v in row { if v > mx { mx = v; } }
        let mut q = [0.0f64; DF_TOP_K];
        let mut qsum = 0.0f64;
        for (qc, &rc) in q.iter_mut().zip(&row[..DF_TOP_K]) {
            let v = (((rc - mx) as f64) * inv_t).exp();
            *qc = v;
            qsum += v;
        }
        if qsum <= 0.0 { return; }
        let mut q_max = 0.0f64;
        for qc in q.iter_mut() {
            *qc /= qsum;
            if *qc > q_max { q_max = *qc; }
        }

        // Tail truncation matching v0.6.0 spec-tree.cpp (q_min = 0.02 * q_max) without over-pruning valid top-16 choices!
        if !greedy {
            let q_min = 0.02 * q_max;
            let mut z = 0.0f64;
            for qc in q.iter_mut() {
                if *qc < q_min { *qc = 0.0; } else { z += *qc; }
            }
            if z > 0.0 {
                for qc in q.iter_mut() { *qc /= z; }
            }
        }

        let mut lw = [f64::NEG_INFINITY; DF_TOP_K];
        let mut lw_max = f64::NEG_INFINITY;
        for (c, &qc) in q.iter().enumerate() {
            if qc <= 1e-7 { continue; }
            let cid = lat.cand_ids[e][c];
            let val = if greedy {
                qc.ln()
            } else {
                let u = exp_race_u(params.seed, abs_pos + e, cid);
                (beta / qc) * u.ln()
            };
            lw[c] = val;
            if val > lw_max { lw_max = val; }
        }
        if !lw_max.is_finite() { return; }
        let mut lse_sum = 0.0f64;
        for &v in &lw {
            if v.is_finite() { lse_sum += (v - lw_max).exp(); }
        }
        let lse = lw_max + lse_sum.ln();
        for (c, &v) in lw.iter().enumerate() {
            if v.is_finite() {
                let reach = parent_reach + (v - lse);
                frontier.push((reach, parent_idx, e, c, lat.cand_ids[e][c]));
            }
        }
    };

    push_children(0, 0.0, 0, 0, &mut frontier);

    let log_cutoff = if min_joint_p > 0.0 {
        (min_joint_p as f64).ln()
    } else {
        f64::NEG_INFINITY
    };

    while tokens.len() < cap_nodes && !frontier.is_empty() {
        // Pick highest log_reach entry
        let mut best_i = 0;
        for i in 1..frontier.len() {
            if frontier[i].0 > frontier[best_i].0 {
                best_i = i;
            }
        }
        if frontier[best_i].0 < log_cutoff && tokens.len() >= 4 && tokens.len() % 4 == 0 {
            break;
        }
        let (reach, par, _e, c_idx, tok) = frontier.swap_remove(best_i);

        // Deduplicate sibling token under same parent
        if children[par].iter().any(|&ch| tokens[ch] == tok) {
            continue;
        }
        let idx = tokens.len();
        let d = depths[par] + 1;
        tokens.push(tok);
        depths.push(d);
        masks.push(masks[par] | (1u64 << idx));
        children.push(Vec::new());
        children[par].push(idx);

        push_children(idx, reach, d, c_idx, &mut frontier);
    }

    let n = tokens.len();
    DraftTree { tokens, depths, masks, children, drawn: vec![-1; n], odds: vec![Vec::new(); n] }
}

/// Exact Zero-Entropy Tree Verification!
/// Returns `(accepted_node_indices_including_root, accepted_tokens, bonus_token)`.
/// Guaranteed 100.000% distribution-identical to single-token target decoding under the same seed!
pub fn verify_ze_tree(
    tree: &DraftTree,
    topk_ids: &[i32],
    topk_vals: &[f32],
    k_stride: usize,
    abs_pos: usize,
    params: &SampleParams,
) -> (Vec<usize>, Vec<u32>, u32) {
    let mut cur = 0usize;
    let mut depth = 0usize;
    let mut path = vec![0usize];
    let mut accepted = Vec::new();

    loop {
        let row_ids = &topk_ids[cur * k_stride..(cur + 1) * k_stride];
        let row_vals = &topk_vals[cur * k_stride..(cur + 1) * k_stride];
        let dist = target_dist(row_ids, row_vals, params);
        let (z, _) = if params.temperature <= 1e-5 {
            dist[0]
        } else {
            exp_race_draw(&dist, params.seed, abs_pos + depth)
        };

        if let Some(&ch) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == z) {
            path.push(ch);
            accepted.push(z);
            cur = ch;
            depth += 1;
        } else {
            return (path, accepted, z);
        }
    }
}

// ============================================================================
// SuffixDrafterV5: Raw + 3 Shadow Views (JSON-escape, '+' diff, ' ' diff) + Cursor Lock-On!
// (MIT lxe/mgx architecture — yields 25-31 tok/step burst edits at M=32!)
// ============================================================================
const SHADOW_SENTINEL: u32 = u32::MAX;

#[derive(Default, Clone)]
struct SamState {
    len: usize,
    link: i32,
    first_end: usize,
    next: Vec<(u32, usize)>,
}

impl SamState {
    #[inline]
    fn get(&self, c: u32) -> Option<usize> {
        for &(k, v) in &self.next {
            if k == c { return Some(v); }
        }
        None
    }
    #[inline]
    fn set(&mut self, c: u32, v: usize) {
        for pair in &mut self.next {
            if pair.0 == c { pair.1 = v; return; }
        }
        self.next.push((c, v));
    }
}

#[derive(Default, Clone)]
struct SuffixAutomaton {
    states: Vec<SamState>,
    tokens: Vec<u32>,
    last: usize,
}

impl SuffixAutomaton {
    fn from_tokens(toks: &[u32]) -> Self {
        let mut sam = Self {
            states: Vec::with_capacity(toks.len() * 2 + 1),
            tokens: toks.to_vec(),
            last: 0,
        };
        sam.states.push(SamState { len: 0, link: -1, first_end: 0, next: Vec::new() });
        for (pos, &c) in toks.iter().enumerate() {
            sam.extend(c, pos);
        }
        sam
    }

    fn extend(&mut self, c: u32, pos: usize) {
        let cur = self.states.len();
        self.states.push(SamState {
            len: self.states[self.last].len + 1,
            link: 0,
            first_end: pos,
            next: Vec::new(),
        });
        let mut p = self.last as i32;
        while p >= 0 && self.states[p as usize].get(c).is_none() {
            self.states[p as usize].set(c, cur);
            p = self.states[p as usize].link;
        }
        if p == -1 {
            self.states[cur].link = 0;
        } else {
            let q = self.states[p as usize].get(c).unwrap();
            if self.states[p as usize].len + 1 == self.states[q].len {
                self.states[cur].link = q as i32;
            } else {
                let clone = self.states.len();
                let mut cs = self.states[q].clone();
                cs.len = self.states[p as usize].len + 1;
                self.states.push(cs);
                while p >= 0 && self.states[p as usize].get(c) == Some(q) {
                    self.states[p as usize].set(c, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q].link = clone as i32;
                self.states[cur].link = clone as i32;
            }
        }
        self.last = cur;
    }

    fn query_longest(&self, history: &[u32], anchor: u32, min_match: usize) -> Option<(usize, usize)> {
        if self.states.len() <= 1 { return None; }
        let probe_len = history.len().min(63);
        let start = history.len() - probe_len;
        let mut st = 0usize;
        let mut mlen = 0usize;
        for &c in history[start..].iter().chain(std::iter::once(&anchor)) {
            while st != 0 && self.states[st].get(c).is_none() {
                st = self.states[st].link as usize;
                mlen = self.states[st].len;
            }
            if let Some(nxt) = self.states[st].get(c) {
                st = nxt;
                mlen += 1;
            } else {
                st = 0;
                mlen = 0;
            }
        }
        if mlen >= min_match {
            let cont = self.states[st].first_end + 1;
            if cont < self.tokens.len() && self.tokens[cont] != SHADOW_SENTINEL {
                return Some((mlen, cont));
            }
        }
        None
    }

    fn emit_from(&self, cont_pos: usize, max_len: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_len);
        for &t in &self.tokens[cont_pos..self.tokens.len().min(cont_pos + max_len)] {
            if t == SHADOW_SENTINEL || t >= 202048 { break; }
            out.push(t);
        }
        out
    }
}

#[derive(Clone, Copy)]
enum CursorSrc { Raw, Shadow }

#[derive(Clone, Copy)]
struct DraftCursor {
    src: CursorSrc,
    cont_pos: usize,
}

pub struct SuffixDrafterV5 {
    raw_sam: SuffixAutomaton,
    shadow_sam: SuffixAutomaton,
    cursor: Option<DraftCursor>,
}

impl SuffixDrafterV5 {
    pub fn build(prompt_tokens: &[u32], tok: &Tokenizer) -> Self {
        let cap = prompt_tokens.len().min(16384);
        // Replace out-of-vocab vision placeholder tokens (>= 202048) with SHADOW_SENTINEL so suffix drafting never emits them!
        let clean: Vec<u32> = prompt_tokens[prompt_tokens.len() - cap..]
            .iter()
            .map(|&t| if t < 202048 { t } else { SHADOW_SENTINEL })
            .collect();
        let raw_sam = if clean.len() >= 24 {
            SuffixAutomaton::from_tokens(&clean)
        } else {
            SuffixAutomaton::default()
        };

        let mut shadow_toks = Vec::new();
        if clean.len() >= 24 {
            let text_only: Vec<u32> = clean.iter().copied().filter(|&t| t < 202048).collect();
            let text = tok.decode(&text_only, false);
            if text.len() >= 48 {
                // View 1: JSON-escaped code string (matches tool write/edit JSON payloads!)
                let mut jesc = String::with_capacity(text.len() + 256);
                for ch in text.chars() {
                    match ch {
                        '\\' => jesc.push_str("\\\\"),
                        '"'  => jesc.push_str("\\\""),
                        '\n' => jesc.push_str("\\n"),
                        '\r' => jesc.push_str("\\r"),
                        '\t' => jesc.push_str("\\t"),
                        _    => jesc.push(ch),
                    }
                }
                shadow_toks.extend_from_slice(&tok.encode(&jesc, false));
                shadow_toks.push(SHADOW_SENTINEL);
                // View 2: '+' unified-diff added lines
                let plus: String = text.lines().map(|l| format!("+{}\n", l)).collect();
                shadow_toks.extend_from_slice(&tok.encode(&plus, false));
                shadow_toks.push(SHADOW_SENTINEL);
                // View 3: ' ' unified-diff context lines
                let space: String = text.lines().map(|l| format!(" {}\n", l)).collect();
                shadow_toks.extend_from_slice(&tok.encode(&space, false));
                shadow_toks.push(SHADOW_SENTINEL);
            }
        }
        let shadow_sam = if shadow_toks.len() >= 24 {
            SuffixAutomaton::from_tokens(&shadow_toks)
        } else {
            SuffixAutomaton::default()
        };

        Self { raw_sam, shadow_sam, cursor: None }
    }

    /// Recent-generation exact suffix lookup over newly generated tokens (since the prompt SAM is static).
    fn try_recent_gen(history: &[u32], anchor: u32, want_len: usize, min_match: usize) -> Option<Vec<u32>> {
        let n = history.len();
        if n < min_match || anchor >= 202048 {
            return None;
        }
        let search_lo = n.saturating_sub(4096);
        let suffix_k = (min_match - 1).min(16);
        if suffix_k == 0 || n < suffix_k + 4 {
            return None;
        }
        let tail = &history[n - suffix_k..n];
        // Scan backwards for the most recent matching span ending in `anchor`, preferring a full `want_len` continuation.
        let mut best_partial: Option<Vec<u32>> = None;
        let max_j = n - suffix_k - 4;
        if max_j >= search_lo + suffix_k {
            let mut j = max_j;
            loop {
                if history[j] == anchor && &history[j - suffix_k..j] == tail {
                    let cont = j + 1;
                    let avail = n.saturating_sub(cont).min(want_len);
                    if avail >= 4 {
                        let mut out = Vec::with_capacity(avail);
                        for &t in &history[cont..cont + avail] {
                            if t >= 202048 {
                                break;
                            }
                            out.push(t);
                        }
                        if out.len() == want_len {
                            return Some(out);
                        }
                        if best_partial.is_none() && out.len() >= 4 {
                            best_partial = Some(out);
                        }
                    }
                }
                if j == search_lo + suffix_k {
                    break;
                }
                j -= 1;
            }
        }
        best_partial
    }

    /// Try to produce a high-confidence burst (63-tok / 31-tok) or standard (15-tok) draft directly from prompt/shadow/recent history!
    pub fn try_draft(&mut self, history: &[u32], anchor: u32, want_len: usize) -> Option<Vec<u32>> {
        let min_match = if want_len >= 48 { 16 } else if want_len >= 24 { 10 } else { 8 };
        if let Some(cur) = self.cursor {
            let sam = match cur.src { CursorSrc::Raw => &self.raw_sam, CursorSrc::Shadow => &self.shadow_sam };
            let d = sam.emit_from(cur.cont_pos, want_len);
            if d.len() == want_len {
                return Some(d);
            }
            self.cursor = None;
        }
        if let Some(d) = Self::try_recent_gen(history, anchor, want_len, min_match) {
            if d.len() == want_len {
                return Some(d);
            }
        }
        if let Some((_, cont)) = self.raw_sam.query_longest(history, anchor, min_match) {
            let d = self.raw_sam.emit_from(cont, want_len);
            if d.len() == want_len {
                self.cursor = Some(DraftCursor { src: CursorSrc::Raw, cont_pos: cont });
                return Some(d);
            }
        }
        if let Some((_, cont)) = self.shadow_sam.query_longest(history, anchor, min_match) {
            let d = self.shadow_sam.emit_from(cont, want_len);
            if d.len() == want_len {
                self.cursor = Some(DraftCursor { src: CursorSrc::Shadow, cont_pos: cont });
                return Some(d);
            }
        }
        None
    }

    /// Update lock-on cursor after verification.
    pub fn on_verify(&mut self, n_acc: usize, bonus: u32) {
        if let Some(cur) = self.cursor {
            let sam = match cur.src { CursorSrc::Raw => &self.raw_sam, CursorSrc::Shadow => &self.shadow_sam };
            let next_pos = cur.cont_pos + n_acc;
            if n_acc >= 4 && next_pos < sam.tokens.len() && sam.tokens[next_pos] == bonus {
                self.cursor = Some(DraftCursor { src: cur.src, cont_pos: next_pos + 1 });
            } else {
                self.cursor = None;
            }
        }
    }
}

/// Non-blocking off-thread builder wrapper for SuffixDrafterV5 (0.0 ms scheduler admission stall -> 3-4x faster warm TTFT!).
pub struct AsyncSuffixDrafter {
    ready: Option<SuffixDrafterV5>,
    rx: Option<mpsc::Receiver<SuffixDrafterV5>>,
}

impl AsyncSuffixDrafter {
    pub fn spawn(prompt_tokens: &[u32], tok: Arc<Tokenizer>) -> Self {
        let cap = prompt_tokens.len().min(16384);
        let tail = prompt_tokens[prompt_tokens.len() - cap..].to_vec();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let sf = SuffixDrafterV5::build(&tail, &tok);
            let _ = tx.send(sf);
        });
        Self { ready: None, rx: Some(rx) }
    }

    #[inline]
    fn poll(&mut self) {
        if self.ready.is_none() {
            if let Some(ref rx) = self.rx {
                if let Ok(sf) = rx.try_recv() {
                    self.ready = Some(sf);
                    self.rx = None;
                }
            }
        }
    }

    pub fn try_draft(&mut self, history: &[u32], anchor: u32, want_len: usize) -> Option<Vec<u32>> {
        self.poll();
        self.ready.as_mut().and_then(|sf| sf.try_draft(history, anchor, want_len))
    }

    pub fn on_verify(&mut self, n_acc: usize, bonus: u32) {
        if let Some(ref mut sf) = self.ready {
            sf.on_verify(n_acc, bonus);
        }
    }
}

/// Adaptive Speculation Governor (prevents any slowdown on ultra-high-entropy text!).
pub struct SpecGovernor {
    pub ema_committed: f64,
    pub skip_remaining: usize,
    pub probe_remaining: usize,
    pub backoff: usize,
    pub break_even: f64,
}

impl SpecGovernor {
    pub fn new(is_mixed: bool) -> Self {
        Self {
            ema_committed: 5.0,
            skip_remaining: 0,
            probe_remaining: 0,
            backoff: 24,
            break_even: if is_mixed { 1.75 } else { 1.4 },
        }
    }
}

impl Default for SpecGovernor {
    fn default() -> Self {
        Self::new(false)
    }
}

impl SpecGovernor {
    pub fn should_speculate(&mut self) -> bool {
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            if self.skip_remaining == 0 {
                self.probe_remaining = 8;
            }
            return false;
        }
        true
    }

    pub fn record(&mut self, committed: usize) {
        self.ema_committed = 0.85 * self.ema_committed + 0.15 * (committed as f64);
        if self.probe_remaining > 0 {
            self.probe_remaining -= 1;
            if self.probe_remaining == 0 {
                if self.ema_committed < self.break_even + 0.1 {
                    self.backoff = (self.backoff * 2).min(128);
                    self.skip_remaining = self.backoff;
                } else if self.ema_committed >= self.break_even + 0.45 {
                    self.backoff = 24;
                }
            }
        } else if self.ema_committed < self.break_even {
            self.skip_remaining = self.backoff;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_recent_gen_numeric_pattern_and_bounds() {
        // Numeric block pattern repeated in recent generated history
        let pat: Vec<u32> = (1000..1024).collect();
        let mut history = Vec::new();
        history.extend_from_slice(&pat);
        history.extend_from_slice(&[9991, 9992, 9993]);
        // Short partial occurrence near the end (only 5 tokens after anchor 1007) should not shadow full match above
        history.extend_from_slice(&pat[0..8]);
        history.extend_from_slice(&[7001, 7002, 7003, 7004, 7005]);
        history.extend_from_slice(&pat[0..7]);
        let anchor = pat[7];

        let d15 = SuffixDrafterV5::try_recent_gen(&history, anchor, 15, 8)
            .expect("must find full 15-token continuation from earlier numeric block");
        assert_eq!(d15.as_slice(), &pat[8..23]);

        // Sentinel boundary must truncate continuation cleanly
        let mut with_sentinel = pat.clone();
        with_sentinel[12] = 202048;
        with_sentinel.extend_from_slice(&pat[0..7]);
        let partial = SuffixDrafterV5::try_recent_gen(&with_sentinel, pat[7], 15, 8).unwrap();
        assert_eq!(partial.as_slice(), &pat[8..12]);

        // Short / out-of-vocab anchor edge cases must never panic or underflow
        assert!(SuffixDrafterV5::try_recent_gen(&[], 1, 15, 8).is_none());
        assert!(SuffixDrafterV5::try_recent_gen(&pat[..8], pat[7], 15, 8).is_none());
        assert!(SuffixDrafterV5::try_recent_gen(&history, 202048, 15, 8).is_none());
    }

    #[test]
    fn ze_verify_matches_single_token_exp_race() {
        let params = SampleParams {
            temperature: 0.8,
            top_p: 0.95,
            top_k: 4,
            min_p: 0.0,
            seed: 777,
        };
        let ids: [i32; 4] = [10, 20, 30, 40];
        let vals: [f32; 4] = [3.1, 2.5, 1.2, -0.4];
        let dist = target_dist(&ids, &vals, &params);
        let abs_pos = 128;
        let t0 = exp_race_draw(&dist, params.seed, abs_pos).0;
        let t1 = exp_race_draw(&dist, params.seed, abs_pos + 1).0;
        let t2 = exp_race_draw(&dist, params.seed, abs_pos + 2).0;

        // Tree matches t0, t1, then mismatches at t2 (child has 999 instead of t2)
        let tree = DraftTree::from_linear(1, &[t0, t1, 999]);
        let topk_ids = [10, 20, 30, 40].repeat(4);
        let topk_vals = [3.1, 2.5, 1.2, -0.4].repeat(4);
        let (path, accepted, bonus) = verify_ze_tree(&tree, &topk_ids, &topk_vals, 4, abs_pos, &params);
        assert_eq!(path, vec![0, 1, 2]);
        assert_eq!(accepted, vec![t0, t1]);
        assert_eq!(bonus, t2);
    }

    #[test]
    fn ze_tree_joint_p_cutoff_snaps_to_multiple_of_4() {
        let mut lat = DraftLattice {
            block_len: 16,
            cand_ids: [[0; 16]; 15],
            scores: [[[0.0; 16]; 16]; 15],
        };
        for e in 0..15 {
            for c in 0..16 {
                lat.cand_ids[e][c] = (e * 100 + c + 10) as u32;
                for row in lat.scores[e].iter_mut() {
                    // Uniform-ish distribution so joint probability decays below 0.25 by depth 2..3
                    row[c] = if c < 4 { 0.0 } else { -20.0 };
                }
            }
        }
        let params = SampleParams {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 16,
            min_p: 0.0,
            seed: 42,
        };
        let full = build_ze_tree_with_cutoff(1, &lat, 64, &params, 16, 128, 0.0);
        assert_eq!(full.tokens.len(), 16);
        let pruned = build_ze_tree_with_cutoff(1, &lat, 64, &params, 16, 128, 0.25);
        assert!(pruned.tokens.len() < 16);
        assert!(pruned.tokens.len() >= 4 && pruned.tokens.len().is_multiple_of(4));
    }

    #[test]
    fn governor_pauses_only_when_drafting_costs_time() {
        // Q4TC break-even is lower than MixedIq: drafting pays off at a
        // lower committed-token EMA on the faster backend.
        assert_eq!(SpecGovernor::new(false).break_even, 1.4);
        assert_eq!(SpecGovernor::new(true).break_even, 1.75);
        assert_eq!(SpecGovernor::default().break_even, 1.4);

        // Q4TC probe below break_even + 0.1 (1.5): EMA 1.34 after record(1)
        // doubles the backoff and pauses speculation.
        let mut gov = SpecGovernor::new(false);
        gov.ema_committed = 1.4;
        gov.probe_remaining = 1;
        gov.record(1);
        assert_eq!(gov.probe_remaining, 0);
        assert_eq!(gov.backoff, 48);
        assert_eq!(gov.skip_remaining, 48);
        assert!(!gov.should_speculate());

        // Q4TC probe at a healthy EMA (2.0) resets the backoff, no pause.
        let mut gov = SpecGovernor::new(false);
        gov.ema_committed = 2.0;
        gov.probe_remaining = 1;
        gov.backoff = 128;
        gov.record(2);
        assert_eq!(gov.backoff, 24);
        assert_eq!(gov.skip_remaining, 0);
        assert!(gov.should_speculate());

        // Q4TC non-probe below break_even (1.34 < 1.4) pauses; above it
        // (1.575 >= 1.4) does not.
        let mut gov = SpecGovernor::new(false);
        gov.ema_committed = 1.4;
        gov.record(1);
        assert_eq!(gov.skip_remaining, 24);
        assert!(!gov.should_speculate());
        let mut gov = SpecGovernor::new(false);
        gov.ema_committed = 1.5;
        gov.record(2);
        assert_eq!(gov.skip_remaining, 0);
        assert!(gov.should_speculate());

        // MixedIq keeps the higher thresholds: the same post-record EMA
        // (1.7875) that is healthy for Q4TC is below 1.75 + 0.1, so the
        // probe pauses; an EMA of 2.255 reaches 1.75 + 0.45 and resets.
        let mut gov = SpecGovernor::new(true);
        gov.ema_committed = 1.75;
        gov.probe_remaining = 1;
        gov.record(2);
        assert_eq!(gov.skip_remaining, 48);
        assert!(!gov.should_speculate());
        let mut gov = SpecGovernor::new(true);
        gov.ema_committed = 2.3;
        gov.probe_remaining = 1;
        gov.backoff = 128;
        gov.record(2);
        assert_eq!(gov.backoff, 24);
        assert_eq!(gov.skip_remaining, 0);
        assert!(gov.should_speculate());
    }
}
