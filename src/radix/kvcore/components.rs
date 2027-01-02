//! Component model and tail-only window rules ported from OSS designs.
//!
//! * One tree node carries independent per-component data (`Full`, `Swa`,
//!   `Draft`, `State`) with per-component lock refs and LRU stamps.
//! * SWA (`SlidingWindowManager`) and DFlash (`DFlashSlidingWindowManager`)
//!   allocate/retain only the reachable window tail blocks; earlier positions
//!   are null and are never copied as whole-ring snapshot blobs.
//! * Recurrent `State` checkpoints are sparse CoW records; disabled unless a
//!   model actually has recurrent layers.

use super::keys::BlockKey;

pub const COMP_COUNT: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ComponentKind {
    Full = 0,
    Swa = 1,
    Draft = 2,
    State = 3,
}

impl ComponentKind {
    pub const ALL: [ComponentKind; 4] = [
        ComponentKind::Full,
        ComponentKind::Swa,
        ComponentKind::Draft,
        ComponentKind::State,
    ];

    pub fn idx(self) -> usize {
        self as usize
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Cascade priority from SGLang: evicting Full on an internal node
    /// cascades to lower-priority component data on the same node.
    #[cfg(test)]
    pub fn cascade_lower(self) -> &'static [ComponentKind] {
        match self {
            Self::Full => &[ComponentKind::Swa, ComponentKind::Draft, ComponentKind::State],
            Self::Swa => &[ComponentKind::Draft],
            Self::Draft => &[],
            Self::State => &[],
        }
    }
}

/// Per-component data attached to one tree node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompState {
    /// Component payload currently resident in any tier (GPU/RAM/disk).
    pub present: bool,
    /// Data was evicted/tombstoned while the node was retained as a prefix.
    pub tombstoned: bool,
    /// Component lock reference count (active sequences / restore leases).
    pub lock_ref: u32,
    /// Component LRU timestamp (logical tick).
    pub last_use: u64,
    /// Pointer to the component tail block record, if this component stores
    /// its data as paged tail blocks instead of a full page payload.
    pub tail_key: Option<BlockKey>,
    /// Disk bytes currently charged for this component data.
    pub bytes: u64,
}

impl CompState {
    pub fn with_data(touch: u64) -> Self {
        Self {
            present: true,
            tombstoned: false,
            lock_ref: 0,
            last_use: touch,
            tail_key: None,
            bytes: 0,
        }
    }

    #[cfg(test)]
    pub fn mark_tombstone(&mut self) {
        self.present = false;
        self.tombstoned = true;
        self.tail_key = None;
        self.bytes = 0;
    }
}

/// Sliding-window tail rule (vLLM `SlidingWindowManager`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowRule {
    pub window_tokens: usize,
    pub page_tokens: usize,
}

impl WindowRule {
    pub fn new(window_tokens: usize, page_tokens: usize) -> Self {
        Self {
            window_tokens,
            page_tokens: page_tokens.max(1),
        }
    }

    /// Number of complete/partial pages in a prefix of `token_end` tokens.
    pub fn num_blocks(&self, token_end: usize) -> u32 {
        token_end.div_ceil(self.page_tokens) as u32
    }

    /// First block index that overlaps the retained window ending at
    /// `token_end`. Earlier blocks are unreachable (`null_block`) and are not
    /// allocated, cached, or required for a prefix hit.
    pub fn first_reachable_block(&self, token_end: usize) -> u32 {
        if token_end <= self.window_tokens {
            return 0;
        }
        let window_start = token_end - self.window_tokens;
        (window_start / self.page_tokens) as u32
    }

    /// Reachable tail range `[first, num_blocks)` (empty for 0 tokens).
    pub fn reachable_range(&self, token_end: usize) -> std::ops::Range<u32> {
        if token_end == 0 {
            return 0..0;
        }
        let first = self.first_reachable_block(token_end);
        let last = self.num_blocks(token_end);
        first.min(last)..last
    }

    /// Minimum contiguous cached tail blocks required for a hit at `token_end`
    /// (vLLM `find_longest_cache_hit` right-to-left tail requirement).
    #[cfg(test)]
    #[cfg(test)]
    pub fn required_tail_blocks(&self, token_end: usize) -> usize {
        let r = self.reachable_range(token_end);
        (r.end - r.start) as usize
    }

    /// Whether block `idx` at prefix length `token_end` is reachable.
    #[cfg(test)]
    pub fn is_reachable(&self, token_end: usize, idx: u32) -> bool {
        self.reachable_range(token_end).contains(&idx)
    }

    /// Check that a cached tail is contiguous through the final block.
    #[cfg(test)]
    pub fn tail_hit(&self, token_end: usize, cached_blocks: &[u32]) -> bool {
        let mut range = self.reachable_range(token_end);
        if range.is_empty() {
            return true;
        }
        let mut have = std::collections::BTreeSet::new();
        for &b in cached_blocks {
            if range.contains(&b) {
                have.insert(b);
            }
        }
        // A hit requires every block in the reachable window.
        range.all(|b| have.contains(&b))
    }
}

/// DFlash draft rule: draft KV is a projection of target hidden states and
/// only needs blocks from `num_tokens_main_model - tail_tokens` onward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftWindowRule {
    pub window_tokens: usize,
    pub page_tokens: usize,
    pub spec_tokens: usize,
    pub max_in_flight_steps: usize,
    /// Physical ring capacity in tokens when the rule is used to capture or
    /// prune a real circular ring (the speculative margin cannot make pages
    /// that were already overwritten by ring wrap resident again).
    pub ring_tokens: Option<usize>,
}

impl DraftWindowRule {
    pub fn new(
        window_tokens: usize,
        page_tokens: usize,
        spec_tokens: usize,
        max_in_flight_steps: usize,
    ) -> Self {
        Self {
            window_tokens,
            page_tokens: page_tokens.max(1),
            spec_tokens,
            max_in_flight_steps,
            ring_tokens: None,
        }
    }

    /// Rule bound to a physical ring of `ring_tokens` tokens.
    pub fn with_ring_tokens(mut self, ring_tokens: usize) -> Self {
        self.ring_tokens = Some(ring_tokens);
        self
    }

    /// `tail_tokens = sliding_window + num_speculative_tokens * max_in_flight_steps`.
    pub fn tail_tokens(&self) -> usize {
        self.window_tokens + self.spec_tokens.saturating_mul(self.max_in_flight_steps)
    }

    pub fn num_blocks(&self, token_end: usize) -> u32 {
        token_end.div_ceil(self.page_tokens) as u32
    }

    pub fn first_reachable_block(&self, token_end: usize) -> u32 {
        let tail = self.tail_tokens();
        if token_end <= tail {
            return 0;
        }
        ((token_end - tail) / self.page_tokens) as u32
    }

    pub fn reachable_range(&self, token_end: usize) -> std::ops::Range<u32> {
        if token_end == 0 {
            return 0..0;
        }
        let first = self.first_reachable_block(token_end);
        let last = self.num_blocks(token_end);
        first.min(last)..last
    }

    #[cfg(test)]
    pub fn required_tail_blocks(&self, token_end: usize) -> usize {
        let r = self.reachable_range(token_end);
        (r.end - r.start) as usize
    }
}

/// Sparse recurrent-state checkpoint spacing. Only fork points and request
/// ends are checkpointed at the default level; every prefill chunk is opt-in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
pub struct StateCheckpointPolicy {
    pub enabled: bool,
    pub max_states_per_path: usize,
    pub prefill_chunk_tokens: usize,
}

#[cfg(test)]
impl Default for StateCheckpointPolicy {
    fn default() -> Self {
        // Recurrent state is off unless the model graph has true recurrent
        // layers; SWA/DFlash are paged tail blocks instead.
        Self {
            enabled: false,
            max_states_per_path: 1,
            prefill_chunk_tokens: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swa_tail_range_matches_vllm_window_rule() {
        let rule = WindowRule::new(2048, 128);
        assert_eq!(rule.reachable_range(0), 0..0);
        assert_eq!(rule.reachable_range(1024), 0..8);
        assert_eq!(rule.reachable_range(2048), 0..16);
        assert_eq!(rule.reachable_range(4096), 16..32);
        assert_eq!(rule.reachable_range(4100), 16..33);
        assert_eq!(rule.required_tail_blocks(396_000), 17); // partial last page
        assert!(rule.tail_hit(2048, &(0..16).collect::<Vec<_>>()));
        assert!(!rule.tail_hit(4096, &(0..16).collect::<Vec<_>>()));
        assert!(rule.tail_hit(4096, &(16..32).collect::<Vec<_>>()));
        assert!(!rule.is_reachable(4096, 15));
        assert!(rule.is_reachable(4096, 16));
    }

    #[test]
    fn dflash_tail_range_includes_spec_margin() {
        let rule = DraftWindowRule::new(512, 64, 4, 4);
        assert_eq!(rule.tail_tokens(), 528);
        assert_eq!(rule.reachable_range(1024), 7..16);
        assert_eq!(rule.required_tail_blocks(1024), 9);
        // A 512-token window alone would need 8 blocks; margin adds 1.
        assert_eq!(rule.required_tail_blocks(512), 8);
    }

    #[test]
    fn cascade_priority_full_to_swa_draft_state() {
        assert_eq!(
            ComponentKind::Full.cascade_lower(),
            &[ComponentKind::Swa, ComponentKind::Draft, ComponentKind::State]
        );
        let mut c = CompState::with_data(3);
        c.tail_key = Some(BlockKey(1));
        c.mark_tombstone();
        assert!(!c.present && c.tombstoned && c.tail_key.is_none());
    }
}
