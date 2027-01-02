//! Structural walk and exact restore-miss diagnostics.
//!
//! The structural walk validates the contiguous prompt prefix against live,
//! readable page records and records the first unmatched page index/token
//! position, the deepest contiguous matching page, and why the walk stopped
//! (`never_cached` / exact eviction reason / `in_flight` / `corrupt` /
//! `invalid_closure`). Grave sequence numbers are reused as run-local opaque
//! eviction event IDs so a miss joins the bounded drop ring.

use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StructuralWalk {
    pub first_unmatched_page_idx: Option<usize>,
    pub first_unmatched_token_pos: Option<usize>,
    pub deepest_matching_page_idx: Option<usize>,
    pub structural_stop_reason: Option<RestoreFailure>,
    pub structural_stop_drop_reason: Option<DropReason>,
    pub structural_stop_asset: Option<RecordKey>,
    pub eviction_id: Option<u64>,
}

impl CacheStateMachine {
    pub(crate) fn structural_walk(&self, prompt: &[BlockKey]) -> StructuralWalk {
        let pt = self.ns.page_tokens as usize;
        if prompt.is_empty() {
            return StructuralWalk {
                first_unmatched_page_idx: None,
                first_unmatched_token_pos: None,
                deepest_matching_page_idx: None,
                structural_stop_reason: None,
                structural_stop_drop_reason: None,
                structural_stop_asset: None,
                eviction_id: None,
            };
        }
        let mut deepest = None;
        for (idx, h) in prompt.iter().enumerate() {
            let node = self.tree.node(*h);
            if node.is_some_and(|n| n.loc.has_readable_source()) {
                deepest = Some(idx);
                continue;
            }
            let key = RecordKey::page(*h);
            let (failure, drop_reason, eviction_id) = if let Some(node) = node {
                let writing = node
                    .loc
                    .disk
                    .is_some_and(|d| d.phase == DiskPhase::Writing)
                    && node.loc.gpu.is_none()
                    && !node.loc.ram;
                if writing {
                    (RestoreFailure::InFlight, None, None)
                } else if let Some(g) = self.graves.get(&key) {
                    (
                        RestoreFailure::from_drop(g.reason),
                        Some(g.reason),
                        Some(g.eviction_id()),
                    )
                } else if let Some(drop) = node.drop {
                    (
                        RestoreFailure::from_drop(drop),
                        Some(drop),
                        self.graves.get(&key).map(Grave::eviction_id),
                    )
                } else {
                    (RestoreFailure::InvalidClosure, None, None)
                }
            } else if let Some(g) = self.graves.get(&key) {
                (
                    RestoreFailure::from_drop(g.reason),
                    Some(g.reason),
                    Some(g.eviction_id()),
                )
            } else {
                (RestoreFailure::NeverCached, None, None)
            };
            return StructuralWalk {
                first_unmatched_page_idx: Some(idx),
                first_unmatched_token_pos: Some(idx * pt),
                deepest_matching_page_idx: deepest,
                structural_stop_reason: Some(failure),
                structural_stop_drop_reason: drop_reason,
                structural_stop_asset: Some(key),
                eviction_id,
            };
        }
        StructuralWalk {
            first_unmatched_page_idx: None,
            first_unmatched_token_pos: None,
            deepest_matching_page_idx: deepest,
            structural_stop_reason: None,
            structural_stop_drop_reason: None,
            structural_stop_asset: None,
            eviction_id: None,
        }
    }

    /// Build a CandidateReport with verdict derived from the exact failure
    /// and drop reason, preserving the eviction event ID when attributed to
    /// a grave/drop event.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn candidate_report(
        snap: BlockKey,
        anchor_page: BlockKey,
        block_idx: u32,
        token_end: usize,
        failure: Option<RestoreFailure>,
        drop_reason: Option<DropReason>,
        eviction_id: Option<u64>,
        missing_asset: Option<RecordKey>,
        detail: String,
    ) -> CandidateReport {
        CandidateReport {
            snap,
            anchor_page,
            block_idx,
            token_end,
            accepted: failure.is_none(),
            verdict: CandidateVerdict::from_failure(failure, drop_reason),
            failure,
            drop_reason,
            eviction_id,
            missing_asset,
            detail,
        }
    }

    /// Produce absent-snapshot candidate verdicts at a boundary page when no
    /// live snapshot or grave exists for the deterministic key tiers. Only
    /// called for pages deeper than the selected checkpoint so the report
    /// stays bounded (at most one page * three tiers) while still answering
    /// "was the next candidate snapshot absent, evicted, or unusable?".
    pub(crate) fn absent_candidates_at(
        &self,
        idx: usize,
        page: BlockKey,
        existing: &[CandidateReport],
    ) -> Vec<CandidateReport> {
        let token_end = (idx + 1) * self.ns.page_tokens as usize;
        let mut out = Vec::new();
        for tier in [SnapTier::Reply, SnapTier::Turn, SnapTier::System] {
            let derived = self.ns.snap_key(page, token_end, tier as u8);
            if self.snaps.contains_key(&derived)
                || self.graves.contains_key(&RecordKey::snap(derived))
                || existing.iter().any(|c| {
                    c.snap == derived && c.anchor_page == page && c.block_idx as usize == idx
                })
            {
                continue;
            }
            out.push(Self::candidate_report(
                derived,
                page,
                idx as u32,
                token_end,
                Some(RestoreFailure::NeverCached),
                None,
                None,
                Some(RecordKey::snap(derived)),
                format!("snapshot absent (never cached) at page {idx}"),
            ));
        }
        out
    }

    /// Bump bounded restore diagnostic counters for a completed report.
    pub(crate) fn record_restore_diag_counts(&mut self, report: &RestoreReport) {
        if let Some(reason) = report.structural_stop_reason {
            self.counters.bump_restore_structural_stop(reason.as_str());
        }
        for c in &report.fallback_chain {
            if let CandidateVerdict::Evicted(reason) = c.verdict {
                self.counters.bump_restore_eviction_miss(reason.as_str());
            }
        }
        // Count the structural stop once per distinct reason even when it
        // also appears as a rejected deeper candidate.
    }
}
