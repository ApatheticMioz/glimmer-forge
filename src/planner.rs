//! Dynamic Hybrid Speculative Tree Planner (`HybridDraftPlanner`) + Bigram `DraftEcho`.
//!
//! Adapted cleanly in Rust from `oscarsantanaarias/Sneo` (`src/drafttree.h`, `src/draftodds.h`, MIT License).
//! Mathematically distribution-exact: at each tree node, the first child is drawn from calibrated proposal `q`
//! and accepted with probability `min(1, p / q)`, while any rejection samples the exact residual `max(0, p - q)`
//! and continues down any matching backup sibling in the tree:
//!     P(emit x) = q(x) * min(1, p(x) / q(x)) + max(0, p(x) - q(x)) = p(x)  for every token x.
//! Dynamic tree budget grows in canonical 8-node steps (`8 -> 16 -> 24 -> 32`) gated by expected marginal worth.

use crate::dflash::{DraftLattice, DF_TOP_K};
use crate::spec::{target_dist, DraftTree, SampleParams};
use rustc_hash::FxHashMap;

const WIDE: usize = DF_TOP_K; // 16
const ROWS: usize = 15;
const INPUTS: usize = 15;
const HIDDEN: usize = 32;
const HEADS: usize = 4;
const ECHO_REACH: usize = 24;
const ECHO_WINDOW: usize = 16384;
const MAX_TEXT_VOCAB: u32 = 202048;
// Greedy-only (T <= 1e-5) calibration: a sharp softmax over the raw draft
// lattice scores, far sharper than the stochastic ODDS_NET heat of 1.0, so the
// top-1 chain and close top-2/3 forks dominate low-probability tails. A strong
// DraftEcho match (majority share, match length >= 3) donates up to this much
// probability mass to its word, ramping from length 3 to full at length 4.
const GREEDY_TAU: f64 = 0.35;
const GREEDY_ECHO_MIN_SHARE: f32 = 0.5;
const GREEDY_ECHO_MIN_LENGTH: f32 = 3.0;
const GREEDY_ECHO_MAX_WEIGHT: f64 = 0.55;
/// Conservative reach calibration for greedy `weigh_greedy` only, applied
/// only at depth > 8: `GREEDY_TAU` softmax is slightly sharper than the real
/// target match probability there, so deep child `hope`/`after` are damped by
/// this factor per step (reach accumulation compounds it with depth).
const GREEDY_REACH_CAL: f64 = 0.92;

/// Muse Glimmer 1.5 + DFlash-2 fitted 15 -> 32 (LeakyReLU 0.1) -> 4 MLP weights (MIT: oscarsantanaarias/Sneo).
const DRAFT_ODDS_TABLE: [f32; HIDDEN * (INPUTS + 1) + HEADS * (HIDDEN + 1)] = [
    0.46758, -0.45875, -0.64466, 2.03936, 0.55730, 0.24319, 0.31916, 1.22826, -0.32050, -0.07450, 0.40444, -1.98605,
    -0.02379, -0.82322, -0.09342, 0.04278, 1.02255, 0.43000, 0.62329, 0.26513, 0.77701, -1.41979, -0.40561, -0.13090,
    0.00992, 0.16278, -0.16944, -0.84035, -1.78270, -1.24317, -0.83873, 0.93319, 0.27967, 0.95682, 0.57387, 1.17854,
    -0.16787, -1.45227, -0.41398, 0.00713, -0.10854, -0.14176, -0.37125, 0.01336, 0.32746, 0.63909, -0.39239, -0.12792,
    0.68058, 0.12335, -0.17996, 1.41140, 0.49394, -0.04915, -0.09728, 0.39234, -0.15452, -0.11741, -1.78265, -1.31120,
    0.33630, -0.16756, -0.07940, 0.00615, -0.43598, -0.14583, 1.23519, 0.11740, -0.23367, -0.04900, 0.38791, 0.10633,
    0.49839, -1.14662, -1.47850, -0.24132, 0.07745, 0.07874, 0.34259, -0.09541, 0.54910, -0.67156, 0.24753, 1.21077,
    0.00354, 0.77447, 0.80344, -0.60169, -0.50294, -0.10174, 0.08990, 0.01124, 0.06659, 0.21994, 0.01779, -0.03833,
    -5.31435, -0.09713, 0.53864, 0.37279, 0.20692, -0.01490, -0.42274, 0.49541, -0.44991, -0.25920, -0.07129, 0.79918,
    -0.50657, -0.04509, 0.13148, 1.31760, 0.15342, 0.53545, 0.02901, -0.67148, 0.31559, -0.08952, 0.09321, -0.34537,
    -0.13063, 0.18001, 0.46277, -0.22309, -0.21547, 0.17068, 0.75546, -0.65605, 0.16986, 0.16616, -0.38872, 0.20615,
    -0.48761, -0.07085, -0.30421, -0.07647, -0.12052, 0.17230, 0.24057, -0.33839, -0.43094, -4.41538, 0.31743, 0.53037,
    0.01597, 0.53668, 0.41652, -0.54352, -0.22361, -0.43204, -0.03471, -0.08336, -0.17302, -1.36649, -0.70202, 0.64038,
    0.69172, -0.00968, -0.11918, -0.30141, 0.32980, 0.36650, -1.69684, 0.26742, -0.63479, 0.10105, 0.25437, -0.16380,
    0.46370, -0.11620, -0.13560, -5.04001, -0.03944, 0.39495, 0.26197, 0.45126, -0.05046, -0.90035, 0.21037, -0.31662,
    -0.29960, -0.28022, -0.47611, -0.21390, 0.19815, -0.53277, 0.74851, -0.34512, -0.28360, -0.29233, -1.69907, -0.00003,
    0.43555, 0.00398, 0.69429, -0.10895, -0.30871, -0.48486, -0.07210, -0.71212, 0.35265, -0.98095, 0.03448, 0.53123,
    -0.57140, 0.63615, 0.71748, 0.04170, -0.86662, 0.18701, 0.02480, -0.21992, -0.52148, 0.61507, -0.00008, -0.16151,
    -1.10608, 0.06208, 0.48604, -0.47430, 0.49919, -0.08648, 0.19552, -0.72957, -0.03552, 0.21331, 0.10721, -0.25791,
    0.59876, 0.34844, -0.22849, -0.79777, -2.34353, -0.42021, -0.39261, 0.67376, 0.72644, -0.02104, 0.30823, -0.37000,
    0.01706, -0.20434, -0.06513, -0.12971, 0.00924, -0.26701, -1.71677, 0.24816, 0.11866, -0.20060, 0.87236, -0.71051,
    1.13261, -0.26640, 0.09949, -0.80000, 0.40440, 0.31678, 0.53700, 0.32582, 0.61878, 0.76582, 0.37424, -0.54414,
    0.61816, -0.48654, 0.16518, 0.01518, 0.18065, 0.14145, -0.17993, 0.05794, -0.29950, 0.31846, -0.07455, -0.27753,
    0.75201, -0.61990, 1.20727, -0.61921, 0.66534, -0.90422, 1.22948, -0.70029, -0.76041, 0.11519, -0.10191, 0.05523,
    -0.77517, 0.01963, 0.10418, -3.31084, -0.33213, 0.54329, -0.12571, 0.77885, 0.42395, 0.04979, 1.32317, -0.03966,
    0.00426, 0.02709, -0.11707, 0.20292, 0.03094, -0.04762, -5.76433, -0.28925, 0.70870, 0.64939, 0.43648, 0.17064,
    0.00822, -0.04553, -0.36868, 0.34425, 0.12145, 0.15328, 1.34067, -0.16089, 0.50877, -3.53437, -1.19901, 0.11599,
    -0.26606, -0.14908, 0.09725, -1.63900, 0.25427, -0.67126, 0.38782, 0.00659, 0.18982, -0.18052, -0.08234, 0.13915,
    -1.30575, -0.42456, 0.73238, 0.23231, -0.21738, 0.17837, -0.03470, -0.13346, 0.46895, 0.00913, 0.10512, 0.06322,
    0.06931, -0.02495, 0.52487, 0.32350, -1.74574, 0.31128, -0.71614, 0.49233, 0.55950, 0.04467, -0.24038, 0.66544,
    0.33653, -0.05515, -0.52181, 0.88409, -0.04376, -0.31984, -0.78254, 0.83911, 0.64491, -0.49878, 0.28891, -0.34398,
    0.38665, -0.60839, -0.11558, -1.21080, 0.64784, 0.27920, 0.39590, -0.05423, 0.15284, -0.17351, -0.06695, 0.50856,
    -0.00294, 0.26758, -0.01144, 0.66707, 0.66544, -0.22842, 0.57255, 0.10273, -0.24399, -0.94334, 0.21042, -0.19109,
    -0.05987, -1.06315, -0.21082, -0.47804, -0.58643, 0.41154, 0.65245, 0.24783, 0.65325, 0.02615, -0.00312, 0.32436,
    -0.18449, 0.11386, -0.31011, -0.48523, -0.73237, -0.37147, -0.36965, -0.61711, 0.12665, -0.43849, -0.37131, -0.65072,
    -0.03729, 0.15925, -0.12686, 0.16202, 0.11912, 0.22420, -6.95098, -0.03292, 0.38132, -0.23210, -0.70084, 0.45762,
    -0.39583, 1.19821, 0.57979, -0.00353, -0.07186, 0.07619, -0.19457, -0.01060, 0.06615, -4.48481, 0.12495, 0.60034,
    0.39446, 0.15426, 0.04252, 0.01957, -0.22376, 0.20058, 0.06145, -0.08583, 0.28511, 0.68281, 0.34423, -0.20966,
    -0.98418, -0.05413, 0.60604, 0.09128, -1.02446, 0.34398, -0.76088, -0.07510, 0.84429, 0.08374, -0.34344, -0.31130,
    0.46248, 0.09677, -0.04573, -0.35941, -1.83250, -0.51740, -0.26374, -0.01526, 0.60662, 0.43202, 0.18986, -0.39912,
    -0.41294, 0.25678, 0.09674, -0.10387, -0.07211, 0.06187, -0.11684, 0.55093, 0.55865, -0.02077, -0.23790, -0.04669,
    -0.05356, -0.18727, -0.13911, -0.01512, 0.27046, 0.13296, 0.06443, 0.17023, -0.09339, 0.19121, 0.08288, 0.11222,
    -0.23871, 0.31678, 0.00706, 0.28756, -0.04658, -0.01903, 0.17265, -0.23720, -1.03830, 0.85540, 0.43696, -0.53902,
    -0.53559, -0.30029, 1.06490, -0.94399, -0.28609, 0.25497, -0.69397, 0.84184, 0.32382, -0.21781, -0.06359, 0.51219,
    -0.22111, 0.17110, -1.07498, -0.55092, 0.80869, 1.59634, -0.31784, -0.20145, -0.34613, -0.30649, 0.46356, 0.11486,
    -2.74518, -1.31714, -0.43843, 0.43067, 6.51898, -0.88346, 0.67792, 0.64811, -0.55307, -0.56231, -0.43451, 0.13951,
    0.02421, 0.04171, 0.33101, -0.32050, 0.35225, 0.23102, -0.04864, 0.08346, 1.39309, 0.47502, -0.20250, 0.12648,
    -0.20743, 0.09509, 0.82286, 0.04764, -0.22499, 0.21197, -0.04613, -0.79476, -0.01282, -2.56315, 0.07037, -0.26167,
    0.56923, 0.02767, -0.42425, 0.19828, 0.19945, 0.69348, 0.37884, -0.06886, 2.21207, 0.45213, 0.39493, 0.82084,
    0.17362, 1.52739, 0.85458, -0.85219, -0.60006, 0.08676, 0.19692, 0.54365, -1.14641, 0.00328, 2.24276, 0.84634,
    0.46283, -0.76996, -0.88070, 0.07298, 0.00794, -1.21232, -0.59276, 2.14864, 0.34297, 0.49582, 0.25149, -0.93029,
    0.57154, 0.05461, -0.75353, -0.63308, -0.98935, -1.58301, -0.03561, -0.17503, -2.52768, -1.13966, -1.73788, 0.47483,
    -0.19599, -0.19022, 0.48997, -0.95459, 0.51043, -1.23671, -2.55878, -1.36806, 1.67512, -0.69096, -0.37599, -0.39719,
    -0.73074, 0.19061, 0.04602, -1.24424, -1.13211, -0.47052, 0.44703, -0.01249,
];

#[inline]
fn next_u01(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Inputs that are the same for all children of a tree node; the other seven describe one child.
const SHARED: usize = 8;

/// `DRAFT_ODDS_TABLE` with every input's (and every hidden unit's) weights side by side, so that the
/// inner loops vectorize. Sums run in the table's order: same result as the plain matrix form.
struct OddsNet {
    input: [[f32; HIDDEN]; INPUTS],
    bias: [f32; HIDDEN],
    head: [[f32; HEADS]; HIDDEN],
    head_bias: [f32; HEADS],
}

static ODDS_NET: std::sync::LazyLock<OddsNet> = std::sync::LazyLock::new(|| {
    let head_off = HIDDEN * (INPUTS + 1);
    let head = |k: usize, j: usize| DRAFT_ODDS_TABLE[head_off + k * (HIDDEN + 1) + j];
    OddsNet {
        input: std::array::from_fn(|i| std::array::from_fn(|j| DRAFT_ODDS_TABLE[j * INPUTS + i])),
        bias: std::array::from_fn(|j| DRAFT_ODDS_TABLE[HIDDEN * INPUTS + j]),
        head: std::array::from_fn(|j| std::array::from_fn(|k| head(k, j))),
        head_bias: std::array::from_fn(|k| head(k, HIDDEN)),
    }
});

impl OddsNet {
    fn add_inputs(&self, first: usize, x: &[f32], sum: &mut [f32; HIDDEN]) {
        for (w, &v) in self.input[first..].iter().zip(x) {
            if v != 0.0 {
                for (s, w) in sum.iter_mut().zip(w) {
                    *s += w * v;
                }
            }
        }
    }

    fn shared(&self, x: &[f32; SHARED]) -> [f32; HIDDEN] {
        let mut sum = self.bias;
        self.add_inputs(0, x, &mut sum);
        sum
    }

    fn judge(&self, shared: &[f32; HIDDEN], x: &[f32; INPUTS - SHARED]) -> [f32; HEADS] {
        let mut sum = *shared;
        self.add_inputs(SHARED, x, &mut sum);
        let mut y = self.head_bias;
        for (s, w) in sum.iter().zip(&self.head) {
            let v = if *s < 0.0 { *s * 0.1 } else { *s };
            for (y, w) in y.iter_mut().zip(w) {
                *y += w * v;
            }
        }
        y
    }
}

#[derive(Default)]
struct DraftEcho {
    places: FxHashMap<u64, Vec<usize>>,
    text: Vec<u32>,
    base_len: usize,
}

#[derive(Clone, Copy, Default)]
struct EchoVote {
    word: i32,
    share: f32,
    length: f32,
    count: f32,
}

impl DraftEcho {
    #[inline]
    fn pair_of(a: u32, b: u32) -> u64 {
        ((a as u64) << 32) | (b as u64)
    }

    fn follow(&mut self, history: &[u32], anchor: u32) {
        let total_len = history.len() + 1;
        let want_base = total_len.saturating_sub(ECHO_WINDOW);
        let need_reset = self.text.is_empty()
            || want_base > self.base_len + 2048
            || self.base_len > total_len;

        if need_reset {
            self.places.clear();
            self.text.clear();
            self.base_len = want_base;
            let start = want_base.min(history.len());
            self.text.extend_from_slice(&history[start..]);
            self.text.push(anchor);
            for i in 1..self.text.len() {
                self.places.entry(Self::pair_of(self.text[i - 1], self.text[i])).or_default().push(i);
            }
            return;
        }

        let cur_end = self.base_len + self.text.len();
        if total_len < cur_end {
            // Sequence shrunk/reset
            self.places.clear();
            self.text.clear();
            self.base_len = want_base;
            let start = want_base.min(history.len());
            self.text.extend_from_slice(&history[start..]);
            self.text.push(anchor);
            for i in 1..self.text.len() {
                self.places.entry(Self::pair_of(self.text[i - 1], self.text[i])).or_default().push(i);
            }
            return;
        }

        // Incremental append of newly committed tokens + anchor!
        let old_len = self.text.len();
        for abs_i in cur_end..total_len {
            let tok = if abs_i < history.len() { history[abs_i] } else { anchor };
            self.text.push(tok);
        }
        let start_i = old_len.max(1);
        for i in start_i..self.text.len() {
            self.places.entry(Self::pair_of(self.text[i - 1], self.text[i])).or_default().push(i);
        }
    }

    fn ask(&self, branch: &[u32]) -> EchoVote {
        let mut best = EchoVote { word: -1, share: 0.0, length: 0.0, count: 0.0 };
        let tlen = self.text.len();
        let size = tlen + branch.len();
        if size < 2 {
            return best;
        }
        let word = |i: usize| -> u32 { if i < tlen { self.text[i] } else { branch[i - tlen] } };
        let key = Self::pair_of(word(size - 2), word(size - 1));
        let Some(locs) = self.places.get(&key) else {
            return best;
        };
        let mut votes: Vec<(u32, f32)> = Vec::with_capacity(8);
        let mut all = 0.0f32;
        let mut n = 0usize;
        for &at in locs.iter().rev() {
            if n >= 64 { break; }
            if at + 1 >= tlen { continue; }
            let cand = self.text[at + 1];
            if cand >= MAX_TEXT_VOCAB { continue; }
            let mut length = 2usize;
            while length < ECHO_REACH && at >= length && self.text[at - length] == word(size - 1 - length) {
                length += 1;
            }
            let w = (length * length) as f32;
            if let Some(v) = votes.iter_mut().find(|v| v.0 == cand) {
                v.1 += w;
            } else {
                votes.push((cand, w));
            }
            all += w;
            if (length as f32) > best.length {
                best.length = length as f32;
            }
            n += 1;
            best.count = n as f32;
        }
        if all > 0.0 {
            for (tok, v) in votes {
                if v > best.share * all {
                    best.word = tok as i32;
                    best.share = v / all;
                }
            }
        }
        best
    }
}

struct Child {
    id: i32,
    hope: f64,
    draw: f64,
    kept: f32,
    after: f64,
    used: bool,
}

struct Branch {
    children: Vec<Child>,
    words: Vec<u32>,
    drawn: i32,
    draws: bool,
    reach: f32,
    next: i32,
    worth: f32,
}

pub struct HybridDraftPlanner {
    pub doubt: f32,
    echo: DraftEcho,
    rng_state: u64,
}

impl HybridDraftPlanner {
    pub fn new(seed: u64) -> Self {
        Self {
            doubt: 0.3,
            echo: DraftEcho::default(),
            rng_state: seed ^ 0xa076_1d64_78bd_642f,
        }
    }

    fn weigh(&self, b: &mut Branch, depth: usize, lat: &DraftLattice, before: i32, heat: f64, greedy: bool) {
        let mut raw = [0.0f64; WIDE];
        if before >= 0 && (before as usize) < WIDE {
            let p = before as usize;
            for k in 0..WIDE {
                raw[k] = lat.scores[depth][p][k] as f64;
            }
        } else {
            for k in 0..WIDE {
                let mut acc = 0.0f64;
                for row in &lat.scores[depth] {
                    acc += row[k] as f64;
                }
                raw[k] = acc / (WIDE as f64);
            }
        }

        let vote = self.echo.ask(&b.words);
        let said: i32 = if vote.word < 0 {
            -1
        } else {
            lat.cand_ids[depth]
                .iter()
                .position(|&id| id == vote.word as u32)
                .map(|p| p as i32)
                .unwrap_or(WIDE as i32)
        };
        if greedy {
            self.weigh_greedy(b, depth, lat, &raw, &vote, said);
            return;
        }

        let mut logs = raw;
        let mut top = f64::NEG_INFINITY;
        for &v in &logs {
            if v > top { top = v; }
        }
        let mut sum = 0.0f64;
        for &v in &logs {
            sum += ((v - top) / heat).exp();
        }
        let log_sum = sum.ln();
        let mut spread = 0.0f64;
        for x in &mut logs {
            *x = (*x - top) / heat - log_sum;
            spread -= *x * x.exp();
        }
        let top_log = -log_sum;

        let net = &*ODDS_NET;
        let shared = net.shared(&[
            depth as f32 / 15.0,
            if depth == 0 { 1.0 } else { 0.0 },
            if before >= 0 { 1.0 } else { 0.0 },
            vote.length / (ECHO_REACH as f32),
            vote.share,
            (1.0 + vote.count).ln() / 4.0,
            (spread as f32) / 2.0,
            self.doubt / 2.0,
        ]);

        let count = if said == WIDE as i32 { WIDE + 1 } else { WIDE };
        let mut hopes = 0.0f64;
        let mut max_draw = 0.0f64;
        let mut afters = 0.0f64;
        b.children.clear();
        b.children.reserve(count + 1);

        for k in 0..=count {
            let rest = k == count;
            let extra = !rest && k == WIDE;
            let log_v = if rest { -2.0 } else if extra { -6.0 } else { logs[k].max(-12.0) };
            let y = net.judge(&shared, &[
                if rest { 0.0 } else { (log_v / 4.0) as f32 },
                if rest { 0.0 } else { ((log_v - top_log) / 4.0) as f32 },
                if rest || extra { 0.0 } else { log_v.exp() as f32 },
                if !rest && k as i32 == said { 1.0 } else { 0.0 },
                if rest || extra { 0.0 } else { (k as f32) / 16.0 },
                if extra { 1.0 } else { 0.0 },
                if rest { 1.0 } else { 0.0 },
            ]);
            let cid = if extra {
                vote.word
            } else if rest {
                -1
            } else {
                lat.cand_ids[depth][k] as i32
            };
            let hope = (log_v + y[0] as f64).exp();
            let draw = if rest { 0.0 } else { (log_v + y[1] as f64).exp() };
            let kept = 1.0f32 / (1.0f32 + (-y[2]).exp());
            let after = (log_v + y[3] as f64).exp();
            hopes += hope;
            if draw > max_draw { max_draw = draw; }
            afters += after;
            b.children.push(Child { id: cid, hope, draw, kept, after, used: false });
        }

        let least = max_draw / 50.0;
        let mut draw_sum = 0.0f64;
        for c in &b.children {
            if c.draw >= least {
                draw_sum += c.draw;
            }
        }
        for c in &mut b.children {
            c.hope = if hopes > 0.0 { c.hope / hopes } else { 0.0 };
            c.draw = if c.draw >= least && draw_sum > 0.0 { c.draw / draw_sum } else { 0.0 };
            c.after = if afters > 0.0 { c.after / afters } else { 0.0 };
        }
        b.children.pop(); // remove `rest` bucket
    }

    /// Greedy-only scoring: sharp `GREEDY_TAU` softmax over the raw lattice
    /// scores, with a strong `DraftEcho` match donating probability mass.
    /// No ODDS_NET: `draw` stays 0, `kept` is 1, and `offer` ranks by
    /// `hope`/`after`, damped per-step by `GREEDY_REACH_CAL` at depth > 8.
    fn weigh_greedy(&self, b: &mut Branch, depth: usize, lat: &DraftLattice, raw: &[f64; WIDE], vote: &EchoVote, said: i32) {
        let top = raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probs = [0.0f64; WIDE];
        let mut sum = 0.0f64;
        for (p, &v) in probs.iter_mut().zip(raw.iter()) {
            *p = ((v - top) / GREEDY_TAU).exp();
            sum += *p;
        }
        if !sum.is_finite() || sum <= 0.0 {
            probs = [1.0 / WIDE as f64; WIDE];
        } else {
            for p in &mut probs {
                *p /= sum;
            }
        }
        let echo_mass = if vote.word >= 0 && vote.length >= GREEDY_ECHO_MIN_LENGTH && vote.share >= GREEDY_ECHO_MIN_SHARE {
            GREEDY_ECHO_MAX_WEIGHT * vote.share as f64 * ((vote.length - 2.0) / 2.0).clamp(0.0, 1.0) as f64
        } else {
            0.0
        };
        let scale = 1.0 - echo_mass;
        let cal = if depth > 8 { GREEDY_REACH_CAL } else { 1.0 }; // deep worth/reach only
        b.children.clear();
        b.children.reserve(WIDE + 1);
        for (k, &q) in probs.iter().enumerate() {
            let mut hope = scale * q;
            if echo_mass > 0.0 && k as i32 == said {
                hope += echo_mass;
            }
            hope *= cal;
            b.children.push(Child { id: lat.cand_ids[depth][k] as i32, hope, draw: 0.0, kept: 1.0, after: hope, used: false });
        }
        if echo_mass > 0.0 && said == WIDE as i32 {
            // Strong echo word absent from the lattice: add it as a child.
            b.children.push(Child { id: vote.word, hope: echo_mass * cal, draw: 0.0, kept: 1.0, after: echo_mass * cal, used: false });
        }
    }

    fn offer(b: &mut Branch) {
        b.next = -1;
        b.worth = 0.0;
        if b.draws && b.drawn < 0 {
            let mut w = 0.0f64;
            for c in &b.children {
                w += c.draw * (c.kept as f64);
            }
            b.worth = (w as f32) * b.reach;
            return;
        }
        let lost = if b.drawn < 0 { 1.0f32 } else { 1.0f32 - b.children[b.drawn as usize].kept };
        for (k, c) in b.children.iter().enumerate() {
            if c.used || c.id < 0 || (c.id as u32) >= MAX_TEXT_VOCAB {
                continue;
            }
            let p = if b.drawn < 0 { c.hope } else { (lost as f64) * c.after };
            let worth = b.reach * (p as f32);
            if worth > b.worth {
                b.next = k as i32;
                b.worth = worth;
            }
        }
    }

    /// Build a dynamic `8 / 16 / 24 / 32`-node hybrid tree from DFlash-2 lattice + DraftEcho.
    pub fn build_tree(
        &mut self,
        anchor: u32,
        lat: &DraftLattice,
        params: &SampleParams,
        max_nodes: usize,
        floors: [f32; 3],
        history: &[u32],
    ) -> DraftTree {
        self.build_tree_with_cutoff(
            anchor,
            lat,
            params,
            max_nodes,
            floors,
            history,
            crate::spec::draft_min_joint_p(),
        )
    }

    pub fn build_tree_with_cutoff(
        &mut self,
        anchor: u32,
        lat: &DraftLattice,
        params: &SampleParams,
        max_nodes: usize,
        floors: [f32; 3],
        history: &[u32],
        min_joint_p: f32,
    ) -> DraftTree {
        self.build_tree_with_worths(anchor, lat, params, max_nodes, floors, history, min_joint_p).0
    }

    /// Build a hybrid draft tree and return the per-node marginal expected gain
    /// recorded when each node was added (`worths[0] = 1.0`).
    pub fn build_tree_with_worths(
        &mut self,
        anchor: u32,
        lat: &DraftLattice,
        params: &SampleParams,
        max_nodes: usize,
        floors: [f32; 3],
        history: &[u32],
        min_joint_p: f32,
    ) -> (DraftTree, Vec<f32>) {
        let most = max_nodes.clamp(2, 32);
        let max_depth = (lat.block_len.saturating_sub(1)).min(ROWS);
        let greedy = params.temperature <= 1e-5;
        let heat = if greedy { GREEDY_TAU } else { params.temperature as f64 };

        self.echo.follow(history, anchor);

        let mut tokens: Vec<u32> = Vec::with_capacity(most);
        let mut depths: Vec<usize> = Vec::with_capacity(most);
        let mut masks: Vec<u64> = Vec::with_capacity(most);
        let mut children: Vec<Vec<usize>> = Vec::with_capacity(most);
        let mut drawn_child: Vec<i32> = Vec::with_capacity(most);
        let mut odds: Vec<Vec<(u32, f64)>> = Vec::with_capacity(most);
        let mut branches: Vec<Branch> = Vec::with_capacity(most);
        let mut worths: Vec<f32> = Vec::with_capacity(most);

        let plant = |id: u32,
                     parent: i32,
                     before: i32,
                     reach: f32,
                     planner: &Self,
                     tokens: &mut Vec<u32>,
                     depths: &mut Vec<usize>,
                     masks: &mut Vec<u64>,
                     children: &mut Vec<Vec<usize>>,
                     drawn_child: &mut Vec<i32>,
                     odds: &mut Vec<Vec<(u32, f64)>>,
                     branches: &mut Vec<Branch>| {
            let idx = tokens.len();
            let depth = if parent < 0 { 0 } else { depths[parent as usize] + 1 };
            let mask = if parent < 0 { 1u64 } else { masks[parent as usize] | (1u64 << idx) };
            tokens.push(id);
            depths.push(depth);
            masks.push(mask);
            children.push(Vec::new());
            if parent >= 0 {
                children[parent as usize].push(idx);
            }
            drawn_child.push(-1);
            odds.push(Vec::new());

            let mut b = Branch {
                children: Vec::new(),
                words: if parent < 0 {
                    Vec::new()
                } else {
                    let mut w = branches[parent as usize].words.clone();
                    w.push(id);
                    w
                },
                drawn: -1,
                draws: false,
                reach,
                next: -1,
                worth: 0.0,
            };
            if depth < max_depth {
                planner.weigh(&mut b, depth, lat, before, heat, greedy);
                let n_draw = b.children.iter().filter(|c| c.draw > 0.0 && c.id >= 0 && (c.id as u32) < MAX_TEXT_VOCAB).count();
                b.draws = !greedy && n_draw > 1;
                Self::offer(&mut b);
            }
            branches.push(b);
        };

        plant(
            anchor, -1, 0, 1.0, self,
            &mut tokens, &mut depths, &mut masks, &mut children, &mut drawn_child, &mut odds, &mut branches,
        );
        worths.push(1.0);

        for count in 1..most {
            let mut at = 0usize;
            let mut best_worth = -1.0f32;
            for (i, b) in branches.iter().enumerate() {
                if b.worth > best_worth {
                    best_worth = b.worth;
                    at = i;
                }
            }
            if best_worth <= 0.0 {
                break;
            }
            if count % 8 == 0 && (count / 8) <= 3 && best_worth <= floors[(count / 8) - 1] {
                break;
            }
            if min_joint_p > 0.0 && count >= 4 && count % 4 == 0 && best_worth < min_joint_p {
                break;
            }

            let (pick, child_worth, child_id) = {
                let b = &mut branches[at];
                let mut pick = b.next;
                let mut w = best_worth;
                if pick < 0 {
                    let mut roll = next_u01(&mut self.rng_state);
                    let mut chosen: Option<usize> = None;
                    for (k, c) in b.children.iter().enumerate() {
                        if c.draw > 0.0 && c.id >= 0 && (c.id as u32) < MAX_TEXT_VOCAB {
                            chosen = Some(k);
                            roll -= c.draw;
                            if roll <= 0.0 { break; }
                        }
                    }
                    let Some(pk) = chosen else {
                        b.draws = false;
                        Self::offer(b);
                        continue;
                    };
                    pick = pk as i32;
                    b.drawn = pick;
                    w = b.reach * b.children[pk].kept;
                    drawn_child[at] = count as i32;
                    let mut node_odds = Vec::with_capacity(b.children.len());
                    for c in &b.children {
                        if c.draw > 0.0 && c.id >= 0 && (c.id as u32) < MAX_TEXT_VOCAB {
                            node_odds.push((c.id as u32, c.draw));
                        }
                    }
                    odds[at] = node_odds;
                }
                let pk = pick as usize;
                b.children[pk].used = true;
                let cid = b.children[pk].id as u32;
                Self::offer(b);
                (pk, w, cid)
            };

            let before = if pick < WIDE { pick as i32 } else { -1 };
            plant(
                child_id, at as i32, before, child_worth, self,
                &mut tokens, &mut depths, &mut masks, &mut children, &mut drawn_child, &mut odds, &mut branches,
            );
            worths.push(best_worth);
        }

        (
            DraftTree {
                tokens,
                depths,
                masks,
                children,
                drawn: drawn_child,
                odds,
            },
            worths,
        )
    }

    /// Distribution-exact hybrid verification of a `DraftTree`!
    /// Returns `(accepted_node_indices_including_root, accepted_tokens, bonus_token)`.
    pub fn verify_tree(
        &mut self,
        tree: &DraftTree,
        topk_ids: &[i32],
        topk_vals: &[f32],
        k_stride: usize,
        params: &SampleParams,
    ) -> (Vec<usize>, Vec<u32>, u32) {
        let mut cur = 0usize;
        let mut path = vec![0usize];
        let mut accepted = Vec::new();
        let greedy = params.temperature <= 1e-5;

        loop {
            let row_ids = &topk_ids[cur * k_stride..(cur + 1) * k_stride];
            let row_vals = &topk_vals[cur * k_stride..(cur + 1) * k_stride];
            let dist = target_dist(row_ids, row_vals, params);

            // Track EMA target entropy for next-step MLP tree shaping
            let mut spread = 0.0f32;
            for &(_, pr) in &dist {
                if pr > 0.0 {
                    spread -= pr * pr.ln();
                }
            }
            self.doubt += (spread - self.doubt) * 0.125;

            let tok = if greedy || dist.len() == 1 {
                dist[0].0
            } else {
                let mut picked: Option<u32> = None;
                let drawn_idx = tree.drawn.get(cur).copied().unwrap_or(-1);
                if drawn_idx >= 0 {
                    let id = tree.tokens[drawn_idx as usize];
                    let p = dist.iter().find(|&&(tid, _)| tid == id).map(|&(_, pr)| pr as f64).unwrap_or(0.0);
                    let q = tree.odds[cur].iter().find(|&&(tid, _)| tid == id).map(|&(_, pr)| pr).unwrap_or(0.0);
                    if q > 0.0 && (p >= q || next_u01(&mut self.rng_state) < p / q) {
                        picked = Some(id);
                    }
                }
                if let Some(id) = picked {
                    id
                } else {
                    // Sample exact residual max(0, p - q) (or full p when node had no drawn child)
                    let mut sum = 0.0f64;
                    let mut left: Vec<(u32, f64)> = Vec::with_capacity(dist.len());
                    let node_odds = tree.odds.get(cur).map(|v| v.as_slice()).unwrap_or(&[]);
                    for &(tid, pr) in &dist {
                        let mut w = pr as f64;
                        if drawn_idx >= 0 {
                            if let Some(&(_, q)) = node_odds.iter().find(|&&(oid, _)| oid == tid) {
                                w = (w - q).max(0.0);
                            }
                        }
                        if w > 0.0 {
                            left.push((tid, w));
                            sum += w;
                        }
                    }
                    if sum <= 0.0 {
                        dist[0].0
                    } else {
                        let mut r = next_u01(&mut self.rng_state) * sum;
                        let mut last = left[0].0;
                        for (tid, w) in left {
                            last = tid;
                            r -= w;
                            if r <= 0.0 { break; }
                        }
                        last
                    }
                }
            };

            if let Some(&ch) = tree.children[cur].iter().find(|&&ch| tree.tokens[ch] == tok) {
                path.push(ch);
                accepted.push(tok);
                cur = ch;
            } else {
                return (path, accepted, tok);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The odds decide which draft tokens are verified: the reordered loops must not change a single bit.
    #[test]
    fn odds_net_matches_the_plain_matrix_form() {
        let mut rng = 7u64;
        for round in 0..2_000 {
            let x: [f32; INPUTS] = std::array::from_fn(|i| if (round + i) % 3 == 0 { 0.0 } else { (next_u01(&mut rng) * 4.0 - 2.0) as f32 });
            let head_off = HIDDEN * (INPUTS + 1);
            let mut want: [f32; HEADS] = std::array::from_fn(|k| DRAFT_ODDS_TABLE[head_off + k * (HIDDEN + 1) + HIDDEN]);
            for j in 0..HIDDEN {
                let row = &DRAFT_ODDS_TABLE[j * INPUTS..][..INPUTS];
                let sum = row.iter().zip(&x).fold(DRAFT_ODDS_TABLE[HIDDEN * INPUTS + j], |s, (w, v)| s + w * v);
                let v = if sum < 0.0 { sum * 0.1 } else { sum };
                for (k, y) in want.iter_mut().enumerate() {
                    *y += DRAFT_ODDS_TABLE[head_off + k * (HIDDEN + 1) + j] * v;
                }
            }
            let (shared, child) = x.split_at(SHARED);
            let got = ODDS_NET.judge(&ODDS_NET.shared(shared.try_into().unwrap()), child.try_into().unwrap());
            assert_eq!(got.map(f32::to_bits), want.map(f32::to_bits));
        }
    }

    #[test]
    fn hybrid_tree_distribution_exact_monte_carlo() {
        // Proves empirically over 200,000 trials that HybridDraftPlanner's rejection + residual-sibling
        // verification produces the EXACT target distribution P(x) (max |P_obs - P_target| < 0.005)!
        let params = SampleParams { temperature: 1.0, top_p: 0.95, top_k: 64, min_p: 0.0, seed: 12345 };
        let ids: [i32; 4] = [10, 20, 30, 40];
        let logits: [f32; 4] = [2.0, 1.4, 0.7, -0.2];
        let dist = target_dist(&ids, &logits, &params);

        let mut planner = HybridDraftPlanner::new(98765);
        let mut counts = [0u64; 4];
        let trials = 200_000u64;

        // Deliberately mismatched draft proposal q to stress both acceptance (p < q) and residual (p > q) paths!
        let odds = vec![(10u32, 0.35), (20u32, 0.40), (30u32, 0.20), (40u32, 0.05)];
        for _ in 0..trials {
            // Draw root's first child from q
            let mut r = next_u01(&mut planner.rng_state);
            let mut drawn_tok = odds[0].0;
            for &(tid, q) in &odds {
                drawn_tok = tid;
                r -= q;
                if r <= 0.0 { break; }
            }
            let backup_tok = if drawn_tok == 10 { 20 } else { 10 };
            let tree = DraftTree {
                tokens: vec![1, drawn_tok, backup_tok],
                depths: vec![0, 1, 1],
                masks: vec![1, 3, 5],
                children: vec![vec![1, 2], vec![], vec![]],
                drawn: vec![1, -1, -1],
                odds: vec![odds.clone(), vec![], vec![]],
            };
            let topk_ids = vec![10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40];
            let topk_vals = vec![2.0, 1.4, 0.7, -0.2, 2.0, 1.4, 0.7, -0.2, 2.0, 1.4, 0.7, -0.2];
            let (_, accepted, bonus) = planner.verify_tree(&tree, &topk_ids, &topk_vals, 4, &params);
            let emitted = if !accepted.is_empty() { accepted[0] } else { bonus };
            let idx = ids.iter().position(|&x| x as u32 == emitted).unwrap();
            counts[idx] += 1;
        }

        for (k, &(_, p_true)) in dist.iter().enumerate() {
            let p_obs = counts[k] as f64 / trials as f64;
            let err = (p_obs - p_true as f64).abs();
            assert!(err < 0.005, "token {} mismatch: obs={:.5} true={:.5} err={:.5}", ids[k], p_obs, p_true, err);
        }
    }

    #[test]
    fn planner_joint_p_cutoff_stops_on_multiple_of_4() {
        let mut lat = DraftLattice {
            block_len: 16,
            cand_ids: [[0; 16]; 15],
            scores: [[[0.0; 16]; 16]; 15],
        };
        for e in 0..15 {
            for c in 0..16 {
                lat.cand_ids[e][c] = (e * 100 + c + 10) as u32;
                for row in lat.scores[e].iter_mut() {
                    row[c] = if c < 4 { 0.0 } else { -20.0 };
                }
            }
        }
        let params = SampleParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 16,
            min_p: 0.0,
            seed: 42,
        };
        let mut planner = HybridDraftPlanner::new(42);
        let tree = planner.build_tree_with_cutoff(1, &lat, &params, 32, [0.0; 3], &[1], 0.30);
        assert!(tree.tokens.len() < 32);
        assert!(tree.tokens.len() >= 4 && tree.tokens.len().is_multiple_of(4));
    }

    #[test]
    fn stochastic_tpos_path_unchanged_snapshot() {
        let mut lat = DraftLattice {
            block_len: 16,
            cand_ids: [[0; 16]; 15],
            scores: [[[0.0; 16]; 16]; 15],
        };
        for e in 0..15 {
            for c in 0..16 {
                lat.cand_ids[e][c] = (e * 100 + c + 10) as u32;
                for (p, row) in lat.scores[e].iter_mut().enumerate() {
                    row[c] = -0.35 * c as f32 - 0.05 * p as f32;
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
        let mut planner = HybridDraftPlanner::new(42);
        let (tree, worths) = planner.build_tree_with_worths(1, &lat, &params, 32, [0.0; 3], &[1], 0.0);
        // Golden snapshot: any change to the T>0 ODDS_NET path moves order/worths.
        assert_eq!(tree.tokens, vec![1, 13, 111, 10, 11, 12, 14, 15, 16, 17, 18, 211, 111, 112, 111, 19, 117, 20, 112, 112, 110, 113, 21, 114, 110, 115, 22, 115, 116, 23, 315, 111]);
        assert_eq!(tree.depths, vec![0, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 3, 2, 2, 2, 1, 2, 1, 2, 2, 2, 2, 1, 2, 2, 2, 1, 2, 2, 1, 4, 2]);
        assert_eq!(tree.drawn, vec![1, 2, 11, 12, 13, 14, 16, 18, 24, 27, 31, 30, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1]);
        assert_eq!(tree.odds[0].len(), 10);
        assert_eq!(worths.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), vec![1065353216, 1049757243, 1032104223, 1032002195, 1031951714, 1030816657, 1027630918, 1025294564, 1023013660, 1019779381, 1017074533, 1016755895, 1016014431, 1015959310, 1015256147, 1014702622, 1012012274, 1011144594, 1009461251, 1008869366, 1008497863, 1008438547, 1008316868, 1007579820, 1007187248, 1006601386, 1005542339, 1004210084, 1003515044, 1002047285, 1001698706, 1001256708]);
    }

    #[test]
    fn greedy_tree_puts_budget_on_primary_chain_and_strong_echo() {
        // Ambiguity lattice: top 0, close forks -0.4/-0.8, tail -5.
        let mut lat = DraftLattice { block_len: 16, cand_ids: [[0; 16]; 15], scores: [[[0.0; 16]; 16]; 15] };
        for e in 0..15 {
            for c in 0..16 {
                lat.cand_ids[e][c] = (e * 100 + c + 10) as u32;
                for row in lat.scores[e].iter_mut() { row[c] = [0.0f32, -0.4, -0.8, -5.0][c.min(3)]; }
            }
        }
        let params = SampleParams { temperature: 0.0, top_p: 1.0, top_k: 16, min_p: 0.0, seed: 42 };
        let mut planner = HybridDraftPlanner::new(42);
        let (tree, worths) = planner.build_tree_with_worths(1, &lat, &params, 32, [0.0; 3], &[1], 0.0);
        assert_eq!(tree.tokens.len(), 32);
        // First four expansions follow the top-1 chain; worths[2] is a chain step.
        assert_eq!(&tree.tokens[1..5], &[10, 110, 210, 310]);
        assert!(worths[2] > 0.4, "worths={worths:?}");
        for d in 0..=8 {
            assert!(tree.tokens.contains(&(d * 100 + 10)), "primary chain missing slot {d}");
        }
        // Deep (>8) calibration: pure top-1 chain, worths[10] is 0.92 (not 1.0).
        let mut deep = lat.clone();
        for depth in deep.scores.iter_mut() { for row in depth.iter_mut() { row.iter_mut().skip(1).for_each(|v| *v = -20.0); } }
        let mut planner = HybridDraftPlanner::new(42);
        let (_, deep_w) = planner.build_tree_with_worths(1, &deep, &params, 16, [0.0; 3], &[1], 0.0);
        assert!(deep_w.len() >= 11 && deep_w[10] > 0.9 && deep_w[10] < 0.95, "deep_w={deep_w:?}");
        assert!(tree.tokens.contains(&11) && tree.tokens.contains(&12)); // genuine forks kept
        assert!(!tree.tokens.contains(&13)); // -5 tail pruned
        assert!(tree.drawn.iter().all(|&d| d == -1));
        // Strong echo: history repeats 100,200,300 -> length 4, share 1.0.
        let history = [100, 200, 300, 400, 100, 200, 300];
        let mut lat2 = lat.clone();
        for (c, id) in lat2.cand_ids[0].iter_mut().enumerate() { *id = 900 + c as u32; }
        let mut planner = HybridDraftPlanner::new(42);
        let tree = planner.build_tree_with_cutoff(400, &lat2, &params, 8, [0.0; 3], &history, 0.0);
        assert_eq!(tree.tokens[1], 100); // echo word absent from the lattice
        assert!(tree.drawn.iter().all(|&d| d == -1));
        // Resident echo: lattice second choice boosted above the top choice.
        let mut lat3 = lat.clone();
        lat3.cand_ids[0][0] = 900; lat3.cand_ids[0][1] = 100;
        for (c, id) in lat3.cand_ids[0].iter_mut().enumerate().skip(2) { *id = 900 + c as u32; }
        let mut planner = HybridDraftPlanner::new(42);
        let tree = planner.build_tree_with_cutoff(400, &lat3, &params, 8, [0.0; 3], &history, 0.0);
        assert_eq!(tree.tokens[1], 100);
        // Weak echo (no repeated pair ending at the anchor): no boost.
        let mut planner = HybridDraftPlanner::new(42);
        let tree = planner.build_tree_with_cutoff(400, &lat2, &params, 8, [0.0; 3], &[100, 200, 300, 400, 500], 0.0);
        assert_eq!(tree.tokens[1], 900);
    }

    #[test]
    fn greedy_verify_tree_is_bit_exact_argmax() {
        let params = SampleParams { temperature: 0.0, top_p: 1.0, top_k: 16, min_p: 0.0, seed: 42 };
        let tree = DraftTree {
            tokens: vec![1, 10, 20, 30],
            depths: vec![0, 1, 1, 2],
            masks: vec![1, 3, 5, 7],
            children: vec![vec![1, 2], vec![3], vec![], vec![]],
            drawn: vec![-1; 4],
            odds: vec![Vec::new(); 4],
        };
        // Rows are (argmax, ...): root hits 10, its child hits 30, leaf misses 42.
        let ids = vec![10, 20, 30, 40, 30, 10, 20, 40, 99, 10, 20, 30, 42, 10, 20, 30];
        let mut planner = HybridDraftPlanner::new(7);
        let (path, accepted, bonus) = planner.verify_tree(&tree, &ids, &[0.0; 16], 4, &params);
        assert_eq!((path, accepted, bonus), (vec![0, 1, 3], vec![10, 30], 42));
        let ids = vec![99, 10, 20, 30, 99, 10, 20, 30, 99, 10, 20, 30, 99, 10, 20, 30]; // miss -> bonus
        let mut planner = HybridDraftPlanner::new(7);
        let (path, accepted, bonus) = planner.verify_tree(&tree, &ids, &[0.0; 16], 4, &params);
        assert_eq!((path, accepted, bonus), (vec![0], Vec::new(), 99));
        // Same on a tree actually built by the greedy planner (77 is in no row's children).
        let mut lat = DraftLattice { block_len: 16, cand_ids: [[0; 16]; 15], scores: [[[0.0; 16]; 16]; 15] };
        for e in 0..15 {
            for c in 0..16 {
                lat.cand_ids[e][c] = (e * 100 + c + 10) as u32;
                for row in lat.scores[e].iter_mut() { row[c] = -0.4 * c as f32; }
            }
        }
        let mut planner = HybridDraftPlanner::new(42);
        let tree = planner.build_tree_with_cutoff(1, &lat, &params, 8, [0.0; 3], &[1], 0.0);
        let ids: Vec<i32> = (0..tree.tokens.len()).flat_map(|_| [77, 10, 20, 30]).collect();
        let mut planner = HybridDraftPlanner::new(7);
        assert_eq!(planner.verify_tree(&tree, &ids, &vec![0.0; ids.len()], 4, &params), (vec![0], Vec::new(), 77));
    }
}
