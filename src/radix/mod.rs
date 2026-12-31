//! 1M Unified Paged KV Manager, 16-Token Sub-Page CoW Radix Prefix Cache,
//! and SWA/DFlash-2 Tail Snapshots. Adapted clean-room from MIT
//! `fjlmcm/glimmer-apex` radix prefix design.
//!
//!   - `blocks`: refcounted 128-token global Q4_1 pages (up to 8,192
//!     pages = 1,048,576 tokens) and 16-token sub-page radix blocks.
//!   - `snaps`: byte-budgeted LRU `SnapCache` of SWA-2048 / DFlash-2 /
//!     HiDraft tail host snapshots (0 WDDM Shared GPU bloat).
//!   - `restore`: `find_best_match`, CoW restore, and `insert_prefix`.
//!   - `ram_tier` / `disk_tier`: opt-in RAM spill and disk spill tiers.
//!   - In-flight prefix deduplication for multi-agent swarms sharing a
//!     system prompt (see `blocks::InFlightPrefix`).

mod blocks;
mod disk_fingerprint;
mod disk_index;
mod disk_index_format;
mod disk_tier;
mod namespace_lock;
mod ram_tier;
mod restore;
mod snaps;
#[cfg(test)]
mod tests;

pub use blocks::{hash_span, InFlightPrefix, RadixKvManager};
#[cfg(test)]
pub(crate) use blocks::{BlockLoc, RadixBlock};
#[cfg(test)]
pub(crate) use snaps::SwaTailSnap;
pub use disk_fingerprint::hash_file_content;
pub use disk_tier::{compute_layout_fingerprint, DiscoveredBlock, DiskKvTier, LayoutFingerprintInputs};
pub use snaps::{resolve_snap_budget_bytes, set_snap_budget_override_bytes, SnapTier, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS};
