//! 128-bit chained prefix keys and namespace/layout identity.
//!
//! Durable cache keys are a chained 128-bit key that binds:
//!
//! * the namespace/layout fingerprint (model + tokenizer revision, KV
//!   layout hash, quant/dtype, page size, rank/world),
//! * cache salt,
//! * LoRA / multimodal extra keys,
//! * the exact parent key and exact token span.
//!
//! This follows vLLM's prefix-caching rule (parent hash + exact tokens +
//! extra keys) while staying dependency-free via `xxh3_128`. The chain is
//! validated structurally on every attach/restore (parent/block_idx and
//! token length), so a collision cannot silently splice a mismatched chain.

use xxhash_rust::xxh3::xxh3_128;

/// Tokens per full-attention KV page.
pub const PAGE_TOKENS: usize = 128;

/// A 128-bit content-addressed key (hex encoded in file paths and SQL).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Default)]
pub struct BlockKey(pub u128);

impl BlockKey {
    pub const ZERO: BlockKey = BlockKey(0);

    pub fn to_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        BlockKey(u128::from_le_bytes(bytes))
    }

    pub fn hex(self) -> String {
        format!("{:032x}", self.0)
    }
}

impl std::fmt::Debug for BlockKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Key({:032x})", self.0)
    }
}

impl std::fmt::Display for BlockKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

/// Namespace and layout identity shared by every key in one cache namespace.
///
/// A change to any field changes every derived key, so stale disk files can
/// never be matched across model/tokenizer/layout/salt changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespaceKey {
    pub model_rev: u64,
    pub tokenizer_rev: u64,
    pub layout_fp: u128,
    /// Quant/dtype tag (for example Q4_1 KV or Q8_0 KV).
    pub kv_quant: u32,
    pub page_tokens: u16,
    pub rank: u16,
    pub world: u16,
    /// Per-request cache salt (isolation for unsalted/salted requests).
    pub salt: u64,
    /// Hash of the active LoRA adapter set / scales.
    pub lora_fp: u128,
    /// Hash of multimodal projector identity / layout, if any.
    pub mm_fp: u128,
}

impl NamespaceKey {
    pub fn new(layout_fp: u128, kv_quant: u32, rank: u16, world: u16) -> Self {
        Self {
            model_rev: 0,
            tokenizer_rev: 0,
            layout_fp,
            kv_quant,
            page_tokens: PAGE_TOKENS as u16,
            rank,
            world,
            salt: 0,
            lora_fp: 0,
            mm_fp: 0,
        }
    }

    /// Stable fingerprint of the whole namespace identity.
    pub fn fingerprint(&self) -> u128 {
        let mut buf = Vec::with_capacity(8 * 4 + 16 * 4);
        buf.extend_from_slice(&self.model_rev.to_le_bytes());
        buf.extend_from_slice(&self.tokenizer_rev.to_le_bytes());
        buf.extend_from_slice(&self.layout_fp.to_le_bytes());
        buf.extend_from_slice(&self.kv_quant.to_le_bytes());
        buf.extend_from_slice(&self.page_tokens.to_le_bytes());
        buf.extend_from_slice(&self.rank.to_le_bytes());
        buf.extend_from_slice(&self.world.to_le_bytes());
        buf.extend_from_slice(&self.salt.to_le_bytes());
        buf.extend_from_slice(&self.lora_fp.to_le_bytes());
        buf.extend_from_slice(&self.mm_fp.to_le_bytes());
        xxh3_128(&buf)
    }

    /// Chained full-attention page key: parent key + exact tokens + extras.
    ///
    /// `parent = None` denotes the root (first page) and binds block index 0.
    pub fn page_key(&self, parent: Option<BlockKey>, block_idx: u32, tokens: &[u32]) -> BlockKey {
        let mut buf = Vec::with_capacity(16 + 16 + 4 + 4 + tokens.len() * 4 + 32);
        buf.extend_from_slice(&self.fingerprint().to_le_bytes());
        buf.extend_from_slice(&parent.unwrap_or(BlockKey::ZERO).0.to_le_bytes());
        buf.extend_from_slice(&block_idx.to_le_bytes());
        buf.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
        for token in tokens {
            buf.extend_from_slice(&token.to_le_bytes());
        }
        // Extra keys are already folded into the namespace fingerprint, but
        // append them explicitly so the hash input is self-describing.
        buf.extend_from_slice(&self.lora_fp.to_le_bytes());
        buf.extend_from_slice(&self.mm_fp.to_le_bytes());
        BlockKey(xxh3_128(&buf))
    }

    /// Content address for a component tail block (SWA / Draft / recurrent
    /// state checkpoint). Tail blocks are hashed by component kind, prefix
    /// anchor and the exact retained window range, never by a whole ring.
    pub fn tail_key(
        &self,
        component: u8,
        prefix_anchor: BlockKey,
        range_start: u32,
        range_end: u32,
    ) -> BlockKey {
        let mut buf = Vec::with_capacity(16 + 16 + 4 + 4 + 4);
        buf.extend_from_slice(&self.fingerprint().to_le_bytes());
        buf.push(component);
        buf.extend_from_slice(&prefix_anchor.0.to_le_bytes());
        buf.extend_from_slice(&range_start.to_le_bytes());
        buf.extend_from_slice(&range_end.to_le_bytes());
        BlockKey(xxh3_128(&buf))
    }

    /// Content address for a snapshot manifest/checkpoint record anchored at
    /// `anchor_page`. The snapshot references the full page chain; it does
    /// not contain a whole-tail SWA ring copy.
    pub fn snap_key(&self, anchor_page: BlockKey, token_end: usize, tier: u8) -> BlockKey {
        let mut buf = Vec::with_capacity(16 + 16 + 8 + 1);
        buf.extend_from_slice(&self.fingerprint().to_le_bytes());
        buf.extend_from_slice(&anchor_page.0.to_le_bytes());
        buf.extend_from_slice(&(token_end as u64).to_le_bytes());
        buf.push(tier);
        BlockKey(xxh3_128(&buf))
    }
}

