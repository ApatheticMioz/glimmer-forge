//! Prefix insertion and snapshot publication helpers split from `restore.rs`
//! to keep both files comfortably under the hygiene line limit.

use super::blocks::{
    capture_gpu_page_public, RadixKvManager, SnapTier,
    RADIX_SUB_ALIGN, SNAP_MIN_TOKENS, SNAP_SYSTEM_MIN_TOKENS,
};
use super::kvcore::components::ComponentKind;
use super::kvcore::keys::BlockKey;
use super::kvcore::records::{RecordKey, RecordKind};
use crate::dflash::DFlash2Drafter;
use crate::engine::{GlimmerEngine, PagedKvPool, KV_GLOBAL_PAGE};
use anyhow::Result;
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::sync::Arc;
#[cfg(test)]
use super::adapter_capture::synthetic_payload;

impl RadixKvManager {
    pub fn insert_prefix_with_tier(
        &mut self,
        eng: &mut GlimmerEngine,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        df_slot: Option<usize>,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        tier: SnapTier,
    ) -> Result<()> {
        self.insert_prefix_impl(
            &mut eng.kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            df_slot.unwrap_or(0),
            hidraft_arc,
            eng.stream.raw,
            tier,
        )
    }

    pub fn insert_prefix(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
    ) -> Result<()> {
        self.insert_prefix_impl(
            kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            dflash_slot,
            hidraft_arc,
            stream,
            SnapTier::Reply,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn insert_prefix_with_tier_kv(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
        tier: SnapTier,
    ) -> Result<()> {
        self.insert_prefix_impl(
            kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            dflash_slot,
            hidraft_arc,
            stream,
            tier,
        )
    }

    fn insert_prefix_impl(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
        tier: SnapTier,
    ) -> Result<()> {
        let aligned_len = (tokens.len() / RADIX_SUB_ALIGN) * RADIX_SUB_ALIGN;
        if aligned_len < RADIX_SUB_ALIGN {
            return Ok(());
        }
        let tick = self.core.machine().tick.max(self.tick) + 1;
        self.tick = tick;
        self.core.machine_mut().tick = tick;
        let page_bytes = kv.n_global_layers * crate::engine::KV_GLOBAL_LAYER_BYTES;
        let mut chain_keys: Vec<BlockKey> = Vec::new();
        let res = self.insert_prefix_body(
            kv,
            drafter,
            tokens,
            page_tbl,
            swa_slot,
            dflash_slot,
            hidraft_arc,
            stream,
            tier,
            aligned_len,
            tick,
            page_bytes,
            &mut chain_keys,
        );
        if self.ram_budget_bytes < page_bytes {
            for &key in &chain_keys {
                self.core
                    .machine_mut()
                    .drop_mem_payload(RecordKey::page(key));
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_prefix_body(
        &mut self,
        kv: &mut PagedKvPool,
        drafter: Option<&DFlash2Drafter>,
        tokens: &[u32],
        page_tbl: &[i32],
        swa_slot: usize,
        dflash_slot: usize,
        hidraft_arc: Option<Arc<Vec<u8>>>,
        stream: *mut c_void,
        tier: SnapTier,
        aligned_len: usize,
        tick: u64,
        page_bytes: usize,
        chain_keys: &mut Vec<BlockKey>,
    ) -> Result<()> {
        self.validate_insert_capture(kv, drafter, stream, page_bytes)?;
        // Derive a stable branch lineage from the existing tree structure:
        // linear multi-turn extensions inherit the parent's lineage (so
        // `max_snaps_per_lineage` bounds turns of one conversation), while a
        // new fork off an existing node with children starts its own branch
        // lineage (so sibling branches do not evict each other).
        let root_keys = self.chained_page_keys(tokens);
        let lineage = if let Some(first) = root_keys.first() {
            let mut cur_lineage = self
                .core
                .machine()
                .page(*first)
                .filter(|n| !n.lineage.is_empty())
                .map(|n| n.lineage.clone())
                .unwrap_or_else(|| first.hex());
            for pair in root_keys.windows(2) {
                let (pk, ck) = (pair[0], pair[1]);
                if let Some(cn) = self.core.machine().page(ck) {
                    if !cn.lineage.is_empty() {
                        cur_lineage = cn.lineage.clone();
                    }
                    continue;
                }
                if let Some(pn) = self.core.machine().page(pk) {
                    if pn.children.iter().any(|&c| c != ck) {
                        cur_lineage = format!("{}:{}", pk.hex(), ck.hex());
                        break;
                    }
                    if !pn.lineage.is_empty() {
                        cur_lineage = pn.lineage.clone();
                    }
                }
            }
            cur_lineage
        } else {
            let end = aligned_len.min(KV_GLOBAL_PAGE);
            self.page_key_for(None, 0, &tokens[..end]).hex()
        };
        let need_d2h =
            self.test_capture_mode() || self.ram_budget_bytes >= page_bytes || self.disk_tier.is_some();
        let mut parent: Option<BlockKey> = None;
        let mut off = 0usize;
        let mut bidx = 0usize;
        while off < aligned_len {
            let blen = (aligned_len - off).min(KV_GLOBAL_PAGE);
            if blen < KV_GLOBAL_PAGE && off + blen != aligned_len {
                break;
            }
            if bidx >= page_tbl.len() {
                break;
            }
            let key = self.page_key_for(parent, bidx as u32, &tokens[off..off + blen]);
            let p_new = page_tbl[bidx];
            let existed = self.core.machine().page(key).is_some();
            if existed {
                let prev_gpu = self.core.machine().page(key).and_then(|n| n.loc.gpu);
                let _ = self.core.machine_mut().put_page_with_slot(
                    key,
                    parent,
                    bidx as u32,
                    blen as u16,
                    &lineage,
                    prev_gpu,
                );
                if let Some(node) = self.core.machine_mut().page_mut(key) {
                    node.touch = tick;
                    if node.lineage.is_empty() {
                        node.lineage = lineage.clone();
                    }
                    let c = node.comp_mut(ComponentKind::Full);
                    c.present = true;
                    c.last_use = tick;
                }
            } else {
                self.core.machine_mut().put_page_with_slot(
                    key,
                    parent,
                    bidx as u32,
                    blen as u16,
                    &lineage,
                    None,
                )?;
            }
            self.bind_gpu_slot(Some(kv), key, Some(p_new as u32));
            if need_d2h && page_bytes > 0 {
                let payload = {
                    #[cfg(test)]
                    {
                        if self.test_capture_mode() {
                            synthetic_payload(key, page_bytes)
                        } else {
                            capture_gpu_page_public(kv, p_new, page_bytes, stream)?
                        }
                    }
                    #[cfg(not(test))]
                    {
                        capture_gpu_page_public(kv, p_new, page_bytes, stream)?
                    }
                };
                if !payload.is_empty() {
                    if self.ram_budget_bytes >= page_bytes {
                        self.core
                            .machine_mut()
                            .store_mem_payload(RecordKey::page(key), Arc::from(payload));
                    } else {
                        // Temporary staging payload for disk spill; dropped
                        // after snapshot persistence when `--kv-ram-mib == 0`.
                        self.core
                            .machine_mut()
                            .mem_payloads
                            .insert(RecordKey::page(key), Arc::from(payload));
                    }
                }
            }
            chain_keys.push(key);
            parent = Some(key);
            off += blen;
            bidx += 1;
        }
        let min_tok = if tier == SnapTier::System {
            SNAP_SYSTEM_MIN_TOKENS
        } else {
            SNAP_MIN_TOKENS
        };
        if aligned_len >= min_tok && off == aligned_len && !chain_keys.is_empty() {
            // Anchor snapshots on a full 128-token page boundary so any
            // longer prompt sharing this prefix matches the chained anchor
            // page (partial-page anchors only match the exact same length).
            let tick_end = aligned_len;
            let last_anchor = *chain_keys.last().expect("non-empty");
            let bidx_u32 = (bidx - 1) as u32;
            let full_pages = tick_end / KV_GLOBAL_PAGE;
            let (snap_anchor, snap_chain, snap_bidx, snap_tick_end) = if full_pages >= 1 {
                (
                    chain_keys[full_pages - 1],
                    chain_keys[..full_pages].to_vec(),
                    (full_pages - 1) as u32,
                    full_pages * KV_GLOBAL_PAGE,
                )
            } else {
                (last_anchor, chain_keys.clone(), bidx_u32, tick_end)
            };
            // Single authority: this insert alone decides snap token_end,
            // tail capture horizon and required_mask. If capturing at
            // `aligned_len` would clamp away a page required at
            // `snap_tick_end`, publish nothing (structural pages stay).
            let has_swa = kv.n_swa_layers * kv.swa_layer_bytes > 0;
            let has_draft = drafter.is_some();
            let mut snap_anchor = snap_anchor;
            let mut snap_chain = snap_chain;
            let mut snap_bidx = snap_bidx;
            let mut snap_tick_end = snap_tick_end;
            let mut clamps = super::kvcore::window::capture_clamps_required(
                snap_tick_end,
                aligned_len,
                has_swa,
                has_draft,
            );
            if clamps && tick_end > full_pages * KV_GLOBAL_PAGE {
                let partial_clamps = super::kvcore::window::capture_clamps_required(
                    tick_end,
                    aligned_len,
                    has_swa,
                    has_draft,
                );
                if !partial_clamps {
                    snap_anchor = last_anchor;
                    snap_chain = chain_keys.clone();
                    snap_bidx = bidx_u32;
                    snap_tick_end = tick_end;
                    clamps = false;
                }
            }
            let existing = self
                .core
                .machine()
                .snaps
                .values()
                .find(|s| s.anchor_page == snap_anchor && s.token_end == snap_tick_end)
                .map(|s| s.key);
            let existing_durable = existing.is_some_and(|key| {
                self.core
                    .machine()
                    .snapped(key)
                    .is_some_and(|s| s.loc.has_durable_disk())
            });
            if let Some(existing_key) = existing.filter(|_| existing_durable) {
                if let Some(s) = self.core.machine_mut().snaps.get_mut(&existing_key) {
                    s.touch = tick;
                }
                let needs_upgrade = !clamps
                    && self.existing_tail_missing(existing_key, RecordKind::DraftTail);
                if needs_upgrade {
                    if let Some(df) = drafter {
                        let mut pending = Vec::new();
                        let mut deps = Vec::new();
                        let snap_rec = self.core.machine().snapped(existing_key).cloned();
                        let (chain, snap_te) = match snap_rec
                            .as_ref()
                            .and_then(|s| self.core.machine().chain_of(s.anchor_page).map(|c| (c, s.token_end)))
                        {
                            Some((c, te)) => (c, te),
                            None => (chain_keys.clone(), tick_end),
                        };
                        let preexisting: BTreeSet<BlockKey> =
                            self.core.machine().tails.keys().copied().collect();
                        if let Err(e) = self.build_draft_tail_blocks(
                            df,
                            &chain,
                            snap_te,
                            snap_te,
                            dflash_slot,
                            stream,
                            &mut pending,
                            &mut deps,
                        ) {
                            let rks: Vec<RecordKey> = pending.iter().map(|(rk, _)| *rk).collect();
                            self.cleanup_tails(&rks, &preexisting);
                            return Err(e);
                        }
                        if !pending.is_empty() && self.spill_pending_tails(&pending) {
                            let _ = self
                                .core
                                .machine_mut()
                                .attach_tails_to_snap(existing_key, &deps);
                            self.enforce_snap_budget(Some(existing_key));
                        } else if !pending.is_empty() {
                            let rks: Vec<RecordKey> = pending.iter().map(|(rk, _)| *rk).collect();
                            self.cleanup_tails(&rks, &preexisting);
                        }
                    }
                }
                self.core.machine_mut().bump_version();
                return Ok(());
            }
            if let Some(stale_key) = existing.filter(|_| !existing_durable) {
                self.core.machine_mut().snaps.remove(&stale_key);
                self.core.machine_mut().snap_closure_expected.remove(&stale_key);
            }
            if clamps {
                return Ok(());
            }
            let snap_key = self.snap_key_for(snap_anchor, snap_tick_end, tier);
            let mut tail_deps: Vec<BlockKey> = Vec::new();
            let mut pending_tails: Vec<(RecordKey, Arc<[u8]>)> = Vec::new();
            let preexisting_tails: BTreeSet<BlockKey> =
                self.core.machine().tails.keys().copied().collect();
            if let Err(e) = self.build_swa_tail_blocks(
                kv,
                &snap_chain,
                snap_tick_end,
                snap_tick_end,
                swa_slot,
                stream,
                &mut pending_tails,
                &mut tail_deps,
            ) {
                let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                self.cleanup_tails(&rks, &preexisting_tails);
                return Err(e);
            }
            if let Some(df) = drafter {
                if let Err(e) = self.build_draft_tail_blocks(
                    df,
                    &snap_chain,
                    snap_tick_end,
                    snap_tick_end,
                    dflash_slot,
                    stream,
                    &mut pending_tails,
                    &mut tail_deps,
                ) {
                    let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                    self.cleanup_tails(&rks, &preexisting_tails);
                    return Err(e);
                }
            }
            if let Some(hd_arc) = hidraft_arc {
                if !hd_arc.is_empty() && hd_arc.len() <= self.hidraft_budget {
                    let payload: Arc<[u8]> = Arc::from(hd_arc.as_slice());
                    let key = self.insert_tail_payload_block(
                        ComponentKind::State,
                        snap_anchor,
                        snap_tick_end as u32,
                        snap_tick_end as u32 + 1,
                        snap_tick_end,
                        payload.clone(),
                    );
                    pending_tails.push((RecordKey::new(RecordKind::StateCheckpoint, key), payload));
                    tail_deps.push(key);
                }
            }
            let required_mask = match self.derived_required_mask(
                snap_anchor, snap_tick_end, &snap_chain, &tail_deps, has_swa, has_draft,
            ) {
                Ok(mask) => mask,
                Err(_) => {
                    let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                    self.cleanup_tails(&rks, &preexisting_tails);
                    return Ok(());
                }
            };
            let spilled = self.spill_pending_tails(&pending_tails);
            let admitted = spilled
                && self.persist_snapshot(
                    snap_key,
                    snap_anchor,
                    snap_bidx,
                    &lineage,
                    tier,
                    tail_deps,
                    required_mask,
                );
            if !admitted {
                let rks: Vec<RecordKey> = pending_tails.iter().map(|(rk, _)| *rk).collect();
                self.cleanup_tails(&rks, &preexisting_tails);
            } else {
                self.prune_tails_for(snap_anchor, snap_tick_end);
            }
        }
        Ok(())
    }

    fn existing_tail_missing(&self, snap_key: BlockKey, kind: RecordKind) -> bool {
        let Some(snap) = self.core.machine().snapped(snap_key) else {
            return true;
        };
        !snap.tail_deps.iter().any(|t| {
            self.core
                .machine()
                .tail(*t)
                .is_some_and(|r| r.kind == kind)
        })
    }
}
