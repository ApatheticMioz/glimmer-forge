//! Engine-facing adapter over the single-owner KV core.
//!
//! `CoreFacade` is the translation seam used by `RadixKvManager`:
//! `RadixKvManager` keeps only GPU page-table refs/spill staging and maps
//! legacy call shapes onto `CacheStateMachine` (`put_page_with_slot`,
//! `put_snap_with_tails`, paged component tail blocks, `spill_page`,
//! `write_payload_now`, `restore`, and the single byte ledger). There is no
//! second radix/disk/snapshot authority: SQLite + content-addressed blobs
//! own durability, startup recovery runs before the scheduler signals ready,
//! and `/metrics` derives gauges/counters from `CoreMetrics` while keeping
//! the existing `forge_kv_*` Prometheus names plus correlation metrics
//! (`forge_kv_disk_orphan_bytes`, `forge_kv_disk_retained_closure_bytes`,
//! `forge_kv_snap_lineage_count`, `forge_kv_restore_truncated_total{reason}`,
//! `forge_kv_restore_fallback_total{reason}`, `forge_kv_delete_retry_total`).

use super::machine::CacheStateMachine;
use super::records::CoreMetrics;

/// Thin facade around the single-owner state machine. It contains no policy
/// and no state of its own; it only translates call shapes.
pub struct CoreFacade {
    machine: CacheStateMachine,
}

impl CoreFacade {
    pub fn new(machine: CacheStateMachine) -> Self {
        Self { machine }
    }

    pub fn machine(&self) -> &CacheStateMachine {
        &self.machine
    }

    pub fn machine_mut(&mut self) -> &mut CacheStateMachine {
        &mut self.machine
    }

    pub fn metrics(&self) -> CoreMetrics {
        self.machine.metrics_snapshot()
    }
}
