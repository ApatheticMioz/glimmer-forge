//! Tail-compression helpers for adapter snapshot insertion (split from
//! restore.rs to keep every source file under the hygiene line limit).

use super::blocks::RadixKvManager;
use super::kvcore::components::ComponentKind;
use super::kvcore::keys::BlockKey;
use super::kvcore::records::{DropReason, RecordKey, RecordKind};
use super::tail_blocks::{
    capture_dflash_block, capture_swa_page, draft_capture_range, draft_window_rule,
    swa_capture_range, swa_window_rule, SWA_PAGE_TOKENS, SWA_RING_PAGES,
};
#[cfg(test)]
use super::tail_blocks::dflash_geom;
use super::kvcore::tail::TailRule;
use crate::dflash::DFlash2Drafter;
use crate::engine::{PagedKvPool, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;
#[cfg(test)]
use super::adapter_capture::synthetic_payload;

impl RadixKvManager {
    pub(super) fn cleanup_tails(&mut self, rks: &[RecordKey], preexisting: &BTreeSet<BlockKey>) {
        for rk in rks {
            if rk.kind.is_tail() {
                // Rollback may delete only newly created tails that are not
                // shared with any retained snapshot or pinned/leased.
                if preexisting.contains(&rk.hash)
                    || self.core.machine().tail_referenced_by_snapshot(rk.hash)
                    || self.core.machine().is_pinned_key(*rk)
                {
                    continue;
                }
            }
            let durable = self
                .core
                .machine()
                .record_loc(*rk)
                .is_some_and(|l| l.has_durable_disk());
            if durable {
                let evicted = self
                    .core
                    .machine_mut()
                    .evict_asset(*rk, DropReason::Explicit)
                    .unwrap_or(false);
                if !evicted {
                    continue;
                }
            }
            self.core.machine_mut().drop_mem_payload(*rk);
            self.core.machine_mut().tails.remove(&rk.hash);
        }
        let _ = self.core.machine_mut().gc_orphans_now(DropReason::Explicit);
        self.core.machine_mut().bump_version();
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_swa_tail_blocks(
        &mut self,
        kv: &PagedKvPool,
        chain: &[BlockKey],
        token_end: usize,
        captured_end: usize,
        swa_slot: usize,
        stream: *mut c_void,
        pending: &mut Vec<(RecordKey, Arc<[u8]>)>,
        deps: &mut Vec<BlockKey>,
    ) -> Result<()> {
        let swa_page_bytes = kv.n_swa_layers * kv.swa_layer_bytes;
        if swa_page_bytes == 0 || chain.is_empty() {
            return Ok(());
        }
        let range = swa_capture_range(token_end, captured_end);
        if range.len() > SWA_RING_PAGES {
            anyhow::bail!(
                "SWA capture range {:?} exceeds physical ring capacity {} pages",
                range,
                SWA_RING_PAGES
            );
        }
        for logical_page in range {
            let token_start = logical_page * SWA_PAGE_TOKENS;
            let gidx = (token_start / KV_GLOBAL_PAGE).min(chain.len() - 1);
            let anchor = chain[gidx];
            #[cfg(test)]
            let captured = if self.test_capture_mode() {
                synthetic_payload(
                    BlockKey(((anchor.0 as u32) as u128) << 32 | (logical_page as u128) | 1),
                    swa_page_bytes,
                )
            } else {
                capture_swa_page(kv, swa_slot, logical_page, swa_page_bytes, stream)?
            };
            #[cfg(not(test))]
            let captured = capture_swa_page(kv, swa_slot, logical_page, swa_page_bytes, stream)?;
            let payload: Arc<[u8]> = Arc::from(captured.as_slice());
            let block_end = ((logical_page + 1) * SWA_PAGE_TOKENS).min(token_end.max(1));
            let key = self.insert_tail_payload_block(
                ComponentKind::Swa,
                anchor,
                logical_page as u32,
                logical_page as u32 + 1,
                block_end,
                payload.clone(),
            );
            deps.push(key);
            pending.push((RecordKey::new(RecordKind::SwaTail, key), payload));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_draft_tail_blocks(
        &mut self,
        df: &DFlash2Drafter,
        chain: &[BlockKey],
        token_end: usize,
        captured_end: usize,
        dflash_slot: usize,
        stream: *mut c_void,
        pending: &mut Vec<(RecordKey, Arc<[u8]>)>,
        deps: &mut Vec<BlockKey>,
    ) -> Result<()> {
        if chain.is_empty() {
            return Ok(());
        }
        let range = draft_capture_range(token_end, captured_end);
        let start_page = range.start;
        let end_page = range.end.min(chain.len());
        for (offset, anchor) in chain[start_page..end_page].iter().enumerate() {
            let page_idx = start_page + offset;
            let anchor = *anchor;
            #[cfg(test)]
            let captured = if self.test_capture_mode() {
                let geom = dflash_geom(df);
                let token_start = page_idx * KV_GLOBAL_PAGE;
                let len = token_end.saturating_sub(token_start).min(KV_GLOBAL_PAGE);
                if len == 0 || geom.n_layer == 0 || geom.kv_dim_bytes == 0 {
                    Vec::new()
                } else {
                    synthetic_payload(
                        BlockKey(((anchor.0 as u32) as u128) << 32 | (page_idx as u128) | 2),
                        geom.n_layer * 2 * len * geom.kv_dim_bytes,
                    )
                }
            } else {
                capture_dflash_block(df, dflash_slot, page_idx, token_end, stream)?
            };
            #[cfg(not(test))]
            let captured = capture_dflash_block(df, dflash_slot, page_idx, token_end, stream)?;
            let payload: Arc<[u8]> = Arc::from(captured.as_slice());
            if payload.is_empty() {
                continue;
            }
            let block_end = ((page_idx + 1) * KV_GLOBAL_PAGE).min(token_end.max(1));
            let key = self.insert_tail_payload_block(
                ComponentKind::Draft,
                anchor,
                page_idx as u32,
                page_idx as u32 + 1,
                block_end,
                payload.clone(),
            );
            deps.push(key);
            pending.push((RecordKey::new(RecordKind::DraftTail, key), payload));
        }
        Ok(())
    }

    pub(super) fn spill_pending_tails(&mut self, pending: &[(RecordKey, Arc<[u8]>)]) -> bool {
        let mut ok = true;
        for (rk, payload) in pending {
            if !self.spill_tail_payload(rk.kind, rk.hash, &payload[..]) {
                ok = false;
                break;
            }
        }
        ok
    }

    /// Derive `required_mask` from the closure actually derived at the
    /// single `(token_end, token_end)` horizon for `tail_deps`. The
    /// candidate mask is built-tail kinds plus presence bits; the returned
    /// mask is folded from the derived entries, never from presence alone.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn derived_required_mask(
        &self,
        snap_anchor: BlockKey,
        snap_tick_end: usize,
        snap_chain: &[BlockKey],
        tail_deps: &[BlockKey],
        has_swa: bool,
        has_draft: bool,
    ) -> Result<u32> {
        let mut candidate = self.core.machine().closure_mask_for_deps(tail_deps);
        if has_swa {
            candidate |= super::kvcore::closure::closure_mask_bit(RecordKind::SwaTail);
        }
        if has_draft {
            candidate |= super::kvcore::closure::closure_mask_bit(RecordKind::DraftTail);
        }
        let entries = self
            .core
            .machine()
            .derive_expected_closure_at(
                snap_anchor,
                snap_tick_end,
                snap_chain,
                candidate,
                snap_tick_end,
            )
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(entries.iter().fold(0u32, |m, e| {
            m | super::kvcore::closure::closure_mask_bit(e.kind)
        }))
    }

    pub(super) fn prune_tails_for(&mut self, anchor: BlockKey, token_end: usize) {
        let swa_rule = TailRule::Swa(swa_window_rule());
        let _ = self.core.machine_mut().prune_component_tails(
            ComponentKind::Swa,
            anchor,
            token_end,
            swa_rule,
            DropReason::Superseded,
        );
        let draft_rule = TailRule::Draft(draft_window_rule());
        let _ = self.core.machine_mut().prune_component_tails(
            ComponentKind::Draft,
            anchor,
            token_end,
            draft_rule,
            DropReason::Superseded,
        );
    }

}
