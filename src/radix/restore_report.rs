//! Restore-failure reporting helpers (split from `restore.rs` to keep
//! every source file under the hygiene line limit).

use super::blocks::RadixKvManager;
use super::kvcore::keys::BlockKey;
use super::kvcore::records::RecordKind;
use super::restore_types::RestoreReport;

impl RadixKvManager {
    pub(super) fn prompt_chain_for_restore(&self, tokens: &[u32]) -> Vec<BlockKey> {
        self.prompt_chain(tokens)
    }

    pub(super) fn restore_failure_report(
        &self,
        core_report: &super::kvcore::records::RestoreReport,
        t_total: f64,
    ) -> RestoreReport {
        let structural = core_report.structural_tokens;
        let selected = core_report.selected.is_some();
        let (tier, reason): (&'static str, &'static str) = if selected {
            ("vram", "ok")
        } else {
            match core_report.final_reason.as_str() {
                "no_snap_match" => {
                    if structural == 0 {
                        ("cold", "cold")
                    } else {
                        ("cold", "no_snap_match")
                    }
                }
                "snap_missing_dependency" => ("cold", "snap_missing_dependency"),
                "transient_error" => ("cold", "transient"),
                "not_ready" => ("cold", "not_ready"),
                _ => ("cold", "no_snap_match"),
            }
        };
        let retries = core_report
            .fallback_chain
            .iter()
            .filter(|c| c.failure.is_some())
            .count() as u32;
        let missing_page_idx = core_report.first_unmatched_page_idx.or_else(|| {
            core_report.fallback_chain.iter().find_map(|c| {
                (!c.accepted).then_some(c.block_idx as usize)
            })
        });
        let failed_idx = missing_page_idx;
        let failed_evict = core_report.eviction_id.or_else(|| {
            core_report
                .fallback_chain
                .iter()
                .find(|c| !c.accepted)
                .and_then(|c| c.eviction_id)
        });
        let failed_asset = core_report.missing_asset.or_else(|| {
            core_report
                .fallback_chain
                .iter()
                .find(|c| !c.accepted)
                .and_then(|c| c.missing_asset)
        });
        let (planned_tier, current_tier) = match failed_asset {
            Some(asset) => {
                let planned = match asset.kind {
                    RecordKind::Snap => "snapshot_manifest",
                    RecordKind::Page | RecordKind::SwaTail | RecordKind::DraftTail | RecordKind::StateCheckpoint => "disk",
                };
                let current = match self.core.machine().record_loc(asset) {
                    Some(loc) if loc.gpu.is_some() => "gpu",
                    Some(loc) if loc.ram => "ram",
                    Some(loc) if loc.disk.is_some_and(|d| d.phase == crate::radix::kvcore::records::DiskPhase::Durable) => "disk",
                    Some(loc) if loc.disk.is_some() => "pending_disk",
                    Some(_) => "dead",
                    None => "missing",
                };
                (planned, current)
            }
            None if failed_idx.is_some() => ("disk", "missing"),
            None => ("none", "none"),
        };
        RestoreReport {
            tier,
            initial_structural_tokens: structural,
            effective_tokens: core_report.effective_tokens,
            retries,
            missing_page_idx,
            first_unmatched_page_idx: core_report.first_unmatched_page_idx,
            first_unmatched_token_pos: core_report.first_unmatched_token_pos,
            deepest_matching_page_idx: core_report.deepest_matching_page_idx,
            structural_stop_reason: core_report
                .structural_stop_reason
                .map(|r| r.as_str()),
            structural_stop_drop_reason: core_report
                .structural_stop_drop_reason
                .map(|r| r.as_str()),
            deepest_usable_page_idx: core_report.deepest_usable_page_idx,
            deepest_usable_tokens: core_report.deepest_usable_tokens,
            eviction_id: core_report.eviction_id,
            reason,
            pages_resident: 0,
            pages_ram: 0,
            pages_disk: 0,
            pages_pending_disk: 0,
            pages_deferred: 0,
            pages_dead: 0,
            bytes_spilled: 0,
            pages_attempted: retries,
            scan_ms: t_total * 1_000.0,
            snap_resolve_ms: 0.0,
            alloc_ms: 0.0,
            ram_ms: 0.0,
            disk_ms: 0.0,
            h2d_ms: 0.0,
            ack_reconcile_ms: 0.0,
            ack_reconcile_count: 0,
            free_pages_before: 0,
            free_pages_after: 0,
            destination_pages_requested: 0,
            bulk_reserve_ok: false,
            bulk_reserve_ms: 0.0,
            bulk_reserved_pages: 0,
            lazy_alloc_pages: 0,
            lazy_alloc_ms: 0.0,
            evict_select_ms: 0.0,
            evict_select_count: 0,
            pages_freed: 0,
            pages_spilled: 0,
            d2h_ms: 0.0,
            backpressure_ms: 0.0,
            peak_pending_jobs: 0,
            peak_pending_bytes: 0,
            first_failed_page_idx: failed_idx,
            first_failed_page_planned_tier: planned_tier,
            first_failed_page_current_tier: current_tier,
            first_failed_page_eviction_id: failed_evict,
        }
    }
}
