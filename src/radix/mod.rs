//! Single-owner radix KV cache: `kvcore` owns the radix tree, snapshots,
//! paged component tail blocks (SWA/DFlash/recurrent state), SQLite metadata
//! and content-addressed disk payloads with one byte ledger, restore leases
//! and recovery. This module exposes the engine-facing GPU binding adapter
//! (`RadixKvManager`), restore/insert helpers and the disk-tier shim.

mod adapter_capture;
mod blocks;
mod blocks_capture;
mod blocks_evict;
mod disk_fingerprint;
mod namespace_lock;
pub mod kvcore;
mod restore;
mod restore_insert;
mod restore_report;
mod restore_tails;
mod restore_types;
mod tail_blocks;
mod tier;
#[cfg(test)]
mod brutal_tests;
#[cfg(test)]
mod attack_tests;
#[cfg(test)]
mod attack_tests2;
#[cfg(test)]
mod attack_tests3;
#[cfg(test)]
mod attack_tests4;
#[cfg(test)]
mod attack_tests5;
#[cfg(test)]
mod p1_fix_tests;

pub use blocks::{
    hidraft_snap_budget_bytes, resolve_snap_budget_bytes, set_snap_budget_override_bytes,
    InFlightPrefix, RadixKvManager, SnapTier, SNAP_BUDGET_BYTES, SNAP_MIN_TOKENS,
    SNAP_SYSTEM_MIN_TOKENS,
};
pub use disk_fingerprint::hash_file_content;
pub use tier::{
    compute_layout_fingerprint, DiscoveredBlock, DiskKvTier, LayoutFingerprintInputs,
};

pub use restore_types::RestoreReport;
