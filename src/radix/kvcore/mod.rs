//! Clean-slate KV cache / radix / disk / snapshot control plane.
//!
//! Decision summary (merged attack spec + OSS prior art):
//! - One `CacheStateMachine` owns every page/snapshot/tail record, the byte
//!   ledger, dependency closure, retention/eviction planning, restore leases
//!   and crash recovery. No mirror maps/sets exist in another component.
//! - SQLite (`rusqlite` bundled, WAL, synchronous=FULL, single writer
//!   connection) is authoritative for durable disk rows, totals, the
//!   eviction index and bounded drop graves. Payloads stay as plain
//!   content-addressed files published temp->fsync->rename; eviction deletes
//!   the row first then best-effort unlinks; startup sweeps orphans/temp
//!   files and reconciles missing/corrupt rows.
//! - Component model: one tree with per-component Full/Swa/Draft/State data,
//!   per-component lock receipts, leaf-LRU tombstones and Full cascade.
//!   SWA/DFlash state is paged tail blocks keyed by prefix hash; whole-ring
//!   `SwaTailSnap` blobs are removed. Recurrent state checkpoints are sparse
//!   CoW records and disabled unless the model has true recurrent layers.
//! - Restore leases pin the snapshot + full closure across tiers, validate
//!   closure before GPU allocation, verify payloads, atomically invalidate
//!   corrupt assets and report exact attribution (never_cached / evicted_cap /
//!   evicted_low_space / corrupt / in_flight / invalid_closure).
//! - Keys are chained 128-bit xxh3 over namespace/layout + salt + LoRA/MM
//!   extras + parent + exact tokens (`keys.rs`).
//!
//! The legacy `disk_index*`, `disk_tier*`, `snaps.rs` blob path and old
//! parallel block maps are deleted; `RadixKvManager` is a thin GPU-binding
//! adapter over this core.

pub mod adapter;
pub(crate) mod closure;
pub mod components;
pub mod db;
pub mod files;
pub mod keys;
pub mod leases;
pub mod machine;
pub mod metrics;
pub mod publish;
pub mod records;
pub mod recovery;
pub mod restore;
pub(crate) mod restore_diag;
pub mod retention;
pub mod tail;
pub mod tree;
pub(crate) mod window;

#[cfg(test)]
mod tests;
