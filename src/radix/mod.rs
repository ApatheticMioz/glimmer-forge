//! 1M Unified Paged KV Manager, 16-Token Sub-Page CoW Radix Prefix Cache,
//! and SWA/DFlash-2 Tail Snapshots. Adapted clean-room from MIT
//! `fjlmcm/glimmer-apex` radix prefix design.
//!
//!   - `blocks`: refcounted 128-token global Q4_1 pages (up to 8,192
//!     pages = 1,048,576 tokens) and 16-token sub-page radix blocks.
//!   - `snaps`: byte-budgeted LRU `SnapCache` of SWA-2048 / DFlash-2 /
//!     HiDraft tail host snapshots (0 WDDM Shared GPU bloat).
//!   - `restore`: `find_best_match`, CoW restore, and `insert_prefix`.
//!   - In-flight prefix deduplication for multi-agent swarms sharing a
//!     system prompt (see `blocks::InFlightPrefix`).

mod blocks;
mod restore;
mod snaps;

pub use blocks::{hash_span, InFlightPrefix, RadixKvManager};
pub use snaps::{resolve_snap_budget_bytes, SNAP_MIN_TOKENS};
