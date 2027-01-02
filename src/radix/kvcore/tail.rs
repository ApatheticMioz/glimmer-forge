//! Paged component tail blocks (SWA / DFlash draft / sparse recurrent state).
//!
//! SWA and DFlash state is represented as tail blocks/segments in the same
//! paged store, keyed by component + prefix page + window range, and only
//! reachable window tails are retained. There is no whole-ring snapshot blob
//! path: a snapshot manifest references tail blocks via `tail_deps`.

use super::components::{ComponentKind, DraftWindowRule, WindowRule};
#[cfg(test)]
use super::components::StateCheckpointPolicy;
use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
use anyhow::Result;

#[derive(Clone, Copy, Debug)]
pub enum TailRule {
    Swa(WindowRule),
    Draft(DraftWindowRule),
}

impl TailRule {
    #[cfg(test)]
    pub fn page_tokens(&self) -> usize {
        match self {
            Self::Swa(r) => r.page_tokens.max(1),
            Self::Draft(r) => r.page_tokens.max(1),
        }
    }

    pub fn reachable_range(&self, token_end: usize) -> std::ops::Range<u32> {
        let clamp_start = |base: std::ops::Range<u32>, ring: usize, page: usize| {
            if base.is_empty() || ring == 0 {
                return base;
            }
            let page = page.max(1);
            let covered_start = if token_end > ring {
                (token_end - ring).div_ceil(page) as u32
            } else {
                0
            };
            let start = base.start.max(covered_start).min(base.end);
            start..base.end
        };
        match self {
            Self::Swa(r) => {
                clamp_start(r.reachable_range(token_end), r.window_tokens, r.page_tokens)
            }
            Self::Draft(r) => {
                let base = r.reachable_range(token_end);
                match r.ring_tokens {
                    Some(ring) => clamp_start(base, ring, r.page_tokens),
                    None => base,
                }
            }
        }
    }
}

impl CacheStateMachine {
    pub fn tail_kind_for(component: ComponentKind) -> RecordKind {
        match component {
            ComponentKind::Swa => RecordKind::SwaTail,
            ComponentKind::Draft => RecordKind::DraftTail,
            ComponentKind::Full | ComponentKind::State => RecordKind::StateCheckpoint,
        }
    }

    /// Materialize/refresh only the reachable window tail blocks for a
    /// component at `token_end`. Every tail block is content-addressed by
    /// `(component, prefix page key, block range)` and attached to the page
    /// node component data.
    #[cfg(test)]
    pub fn insert_window_tail_blocks(
        &mut self,
        component: ComponentKind,
        anchor_page: BlockKey,
        token_end: usize,
        rule: TailRule,
        block_bytes: u64,
    ) -> Result<Vec<BlockKey>> {
        self.ensure_writable()?;
        if component == ComponentKind::Full {
            anyhow::bail!("Full component uses paged Full pages, not tail blocks");
        }
        let chain = self
            .tree
            .chain_of(anchor_page)
            .ok_or_else(|| anyhow::anyhow!("tail anchor chain invalid"))?;
        let range = rule.reachable_range(token_end);
        let kind = Self::tail_kind_for(component);
        let now = self.tick;
        let mut out = Vec::new();
        // Tail pages are sized by the rule, not by the full-page size: a
        // 64-token SWA page anchors on the full page containing its
        // first token, and its `token_end` is the end of that 64-token
        // page (clamped to the horizon) -- exactly what
        // `derive_expected_closure_at` re-derives canonically.
        let page_tokens = rule.page_tokens();
        for idx in range {
            let anchor_idx = (idx as usize * page_tokens) / (self.ns.page_tokens as usize).max(1);
            let page_key = match chain.get(anchor_idx) {
                Some(k) => *k,
                None => anyhow::bail!(
                    "tail block idx {idx} beyond chain len {} (token_end {token_end})",
                    chain.len()
                ),
            };
            let key = self
                .ns
                .tail_key(component.as_u8(), page_key, idx, idx + 1);
            let token_end_block = (((idx + 1) as usize) * page_tokens).min(token_end.max(1));
            let lineage = self
                .tree
                .node(page_key)
                .map(|n| n.lineage.clone())
                .unwrap_or_default();
            if let Some(t) = self.tails.get_mut(&key) {
                t.touch = now;
                t.bytes = block_bytes;
                t.token_end = token_end_block;
            } else {
                self.tails.insert(
                    key,
                    TailRecord {
                        key,
                        kind,
                        anchor_page: page_key,
                        range_start: idx,
                        range_end: idx + 1,
                        lineage,
                        token_end: token_end_block,
                        bytes: block_bytes,
                        loc: Loc {
                            gpu: Some(1),
                            ram: false,
                            disk: None,
                        },
                        pins: 0,
                        lease: 0,
                        touch: now,
                        drop: None,
                    },
                );
            }
            // Attach component data on the page node.
            if let Some(node) = self.tree.node_mut(page_key) {
                let c = node.comp_mut(component);
                c.present = true;
                c.tombstoned = false;
                c.last_use = now;
                c.tail_key = Some(key);
                c.bytes = block_bytes;
            }
            out.push(key);
        }
        self.bump_version();
        Ok(out)
    }

    /// Remove component tail blocks outside the reachable window, including
    /// their durable disk rows/files. Never leaves an unreachable tail ring
    /// segment behind; earlier positions are null/tombstoned.
    pub fn prune_component_tails(
        &mut self,
        component: ComponentKind,
        anchor_page: BlockKey,
        token_end: usize,
        rule: TailRule,
        reason: DropReason,
    ) -> Result<usize> {
        self.ensure_writable()?;
        let Some(chain) = self.tree.chain_of(anchor_page) else {
            return Ok(0);
        };
        let range = rule.reachable_range(token_end);
        let kind = Self::tail_kind_for(component);
        let chain_set: std::collections::BTreeSet<BlockKey> = chain.iter().copied().collect();
        let mut victims_keys: Vec<(RecordKey, BlockKey)> = Vec::new();
        let snapshot_refs: std::collections::BTreeSet<BlockKey> = self
            .snaps
            .values()
            .flat_map(|s| s.tail_deps.iter().copied())
            .collect();
        for t in self.tails.values() {
            if t.kind == kind
                && chain_set.contains(&t.anchor_page)
                && !range.contains(&t.range_start)
                && !snapshot_refs.contains(&t.key)
                && t.pins == 0
                && t.lease == 0
            {
                victims_keys.push((RecordKey::new(kind, t.key), t.key));
            }
        }
        let mut disk_victims: Vec<(RecordKey, DropReason)> = Vec::new();
        let mut mem_victims: Vec<BlockKey> = Vec::new();
        let mut count = 0usize;
        for (rk, tk) in victims_keys {
            let has_disk = self
                .tails
                .get(&tk)
                .is_some_and(|t| t.loc.disk.is_some());
            if has_disk {
                disk_victims.push((rk, reason));
            } else {
                mem_victims.push(tk);
            }
            let anchor = self.tails.get(&tk).map(|t| t.anchor_page);
            if let Some(a) = anchor {
                if let Some(node) = self.tree.node_mut(a) {
                    let c = node.comp_mut(component);
                    if c.tail_key == Some(tk) {
                        c.present = false;
                        c.tombstoned = true;
                        c.tail_key = None;
                        c.bytes = 0;
                    }
                }
            }
            count += 1;
        }
        if !disk_victims.is_empty() {
            self.apply_victims_commit(&disk_victims, Vec::new(), &[], Vec::new(), Vec::new())?;
        }
        for tk in mem_victims {
            self.tails.remove(&tk);
            // Record a grave/drop for exact tail missing diagnostics.
            let g = Grave {
                key: RecordKey::new(kind, tk),
                reason,
                block_idx: 0,
                token_end,
                lineage: String::new(),
                seq: self.next_seq,
            };
            self.next_seq += 1;
            self.graves.insert(g.key, g);
        }
        self.bump_version();
        Ok(count)
    }

    /// Spill a window tail block to the durable paged store.
    #[cfg(test)]
    pub fn spill_tail_block(&mut self, tail_key: BlockKey, bytes: u64) -> bool {
        let Some(t) = self.tails.get(&tail_key) else {
            return false;
        };
        if let Some(d) = t.loc.disk {
            if d.phase == DiskPhase::Durable {
                return true;
            }
            if d.phase == DiskPhase::Writing {
                return false;
            }
        }
        let kind = t.kind;
        let saved_gpu = t.loc.gpu;
        let saved_ram = t.loc.ram;
        if let Some(t) = self.tails.get_mut(&tail_key) {
            t.loc.gpu = None;
            t.loc.ram = false;
        }
        let key_rk = RecordKey::new(kind, tail_key);
        let payload = self
            .mem_payloads
            .get(&key_rk)
            .map(|p| p.to_vec())
            .unwrap_or_else(|| Self::synthetic_payload(tail_key, bytes));
        let bytes = payload.len() as u64;
        match self.write_now(key_rk, bytes, &payload) {
            Ok(ReserveOutcome::Reserved { .. }) | Ok(ReserveOutcome::Duplicate { .. }) => true,
            _ => {
                if let Some(t) = self.tails.get_mut(&tail_key) {
                    t.loc.gpu = saved_gpu;
                    t.loc.ram = saved_ram;
                }
                false
            }
        }
    }

    /// Sparse recurrent-state checkpoint (disabled by default; CoW block in
    /// the same paged store, never a whole-ring copy). Returns Err when the
    /// model policy has not enabled recurrent state.
    #[cfg(test)]
    pub fn insert_state_checkpoint(
        &mut self,
        policy: &StateCheckpointPolicy,
        anchor_page: BlockKey,
        token_end: usize,
        bytes: u64,
    ) -> Result<Option<BlockKey>> {
        if !policy.enabled {
            return Ok(None);
        }
        let Some(chain) = self.tree.chain_of(anchor_page) else {
            anyhow::bail!("state checkpoint anchor chain invalid");
        };
        let last_page = *chain.last().expect("non-empty chain");
        let key = self.ns.tail_key(
            ComponentKind::State.as_u8(),
            last_page,
            token_end as u32,
            token_end as u32 + 1,
        );
        let lineage = self
            .tree
            .node(anchor_page)
            .map(|n| n.lineage.clone())
            .unwrap_or_default();
        self.tails.insert(
            key,
            TailRecord {
                key,
                kind: RecordKind::StateCheckpoint,
                anchor_page: last_page,
                range_start: token_end as u32,
                range_end: token_end as u32 + 1,
                lineage,
                token_end,
                bytes,
                loc: Loc { gpu: Some(1), ram: false, disk: None },
                pins: 0,
                lease: 0,
                touch: self.tick,
                drop: None,
            },
        );
        if let Some(node) = self.tree.node_mut(last_page) {
            let c = node.comp_mut(ComponentKind::State);
            c.present = true;
            c.tombstoned = false;
            c.last_use = self.tick;
            c.tail_key = Some(key);
            c.bytes = bytes;
        }
        self.bump_version();
        Ok(Some(key))
    }

    pub fn attach_tails_to_snap(&mut self, snap_key: BlockKey, tail_keys: &[BlockKey]) -> bool {
        if self.ensure_writable().is_err() {
            return false;
        }
        let Some(snap) = self.snaps.get(&snap_key).cloned() else {
            return false;
        };
        let Some(chain) = self.tree.chain_of(snap.anchor_page) else {
            return false;
        };
        if chain.len() as u32 != snap.block_idx + 1 {
            return false;
        }
        let mut deps = snap.tail_deps.clone();
        let mut changed = false;
        for t in tail_keys {
            let Some(rec) = self.tails.get(t) else {
                return false;
            };
            if super::closure::tail_component_for_kind(rec.kind).is_none()
                || chain.len() as u32 != snap.block_idx + 1
                || !chain.contains(&rec.anchor_page)
                || rec.range_start >= rec.range_end
                || rec.range_end as usize > snap.token_end.max(1)
                || rec.token_end == 0
                || rec.token_end > snap.token_end
            {
                return false;
            }
            if !deps.contains(t) {
                deps.push(*t);
                changed = true;
            }
        }
        if !changed {
            return true;
        }
        if self
            .validate_tail_deps_coherent_impl(&chain, snap.token_end, &deps, true)
            .is_some()
        {
            return false;
        }
        let Some(entries) = self.closure_entries_for(&deps) else {
            return false;
        };
        let mut new_mask = snap.closure_mask;
        for t in &deps {
            if let Some(rec) = self.tails.get(t) {
                new_mask |= super::closure::closure_mask_bit(rec.kind);
            }
        }
        let cand = SnapRecord {
            tail_deps: deps.clone(),
            closure_mask: new_mask,
            ..snap.clone()
        };
        let required_mask =
            self.evidenced_closure_mask(&cand, &chain, &deps, None, None);
        let expected = match self.derive_expected_closure_at(
            snap.anchor_page,
            snap.token_end,
            &chain,
            required_mask,
            snap.token_end,
        ) {
            Ok(v) => v,
            Err(_) => return false,
        };
        if expected != entries {
            return false;
        }
        let pairs: Vec<(BlockKey, BlockKey)> =
            deps.iter().map(|t| (snap_key, *t)).collect();
        if self.db.apply(
            &[],
            &pairs,
            &[],
            &[],
            &[],
            self.cfg.grave_cap,
        ).is_err()
        {
            return false;
        }
        if let Some(s) = self.snaps.get_mut(&snap_key) {
            s.tail_deps = deps;
            s.closure_mask = required_mask;
        }
        self.snap_closure_expected.insert(snap_key, expected);
        if self.db.update_snap_closure_mask(snap_key, required_mask).is_err() {
            return false;
        }
        self.bump_version();
        true
    }

    #[cfg(test)]
    pub fn attach_tail_to_snap(&mut self, snap_key: BlockKey, tail_key: BlockKey) -> bool {
        self.attach_tails_to_snap(snap_key, &[tail_key])
    }

    /// Insert one content-addressed paged tail block with a real payload.
    /// The block is keyed by `(component, prefix anchor page, exact token
    /// block range)` and attached to the anchor node's component state; it is
    /// never a whole-ring snapshot blob.
    #[allow(clippy::too_many_arguments)]
    pub fn insert_tail_payload_block(
        &mut self,
        component: ComponentKind,
        anchor_page: BlockKey,
        range_start: u32,
        range_end: u32,
        token_end: usize,
        payload: std::sync::Arc<[u8]>,
    ) -> Result<BlockKey> {
        self.ensure_writable()?;
        if component == ComponentKind::Full {
            anyhow::bail!("Full component uses paged Full pages, not tail blocks");
        }
        if !self.tree.contains(anchor_page) {
            anyhow::bail!("tail block anchor page missing");
        }
        let kind = Self::tail_kind_for(component);
        let key = self
            .ns
            .tail_key(component.as_u8(), anchor_page, range_start, range_end);
        let now = self.tick;
        let bytes = payload.len() as u64;
        let rk = RecordKey::new(kind, key);
        if let Some(existing) = self.tails.get(&key).cloned() {
            // Content-addressed tail keys are immutable. A duplicate insert
            // with the same payload is a touched no-op; a different payload
            // (size or bytes) never mutates metadata, memory bytes, or the
            // durable row/file under the same key.
            let canonical = if let Some(p) = self.mem_payloads.get(&rk) {
                Some(p.to_vec())
            } else if existing.loc.has_durable_disk() {
                self.read_record_payload(rk)
            } else {
                None
            };
            let same = match canonical {
                Some(ref c) => c.as_slice() == payload.as_ref(),
                None => existing.bytes == bytes,
            };
            if !same {
                return Ok(key);
            }
            if let Some(t) = self.tails.get_mut(&key) {
                t.touch = now;
            }
            if !self.mem_payloads.contains_key(&rk) && !existing.loc.has_durable_disk() {
                self.store_mem_payload(rk, payload);
            }
            if let Some(node) = self.tree.node_mut(anchor_page) {
                let c = node.comp_mut(component);
                c.present = true;
                c.tombstoned = false;
                c.last_use = now;
                c.tail_key = Some(key);
                c.bytes = existing.bytes;
            }
            self.bump_version();
            return Ok(key);
        }
        let lineage = self
            .tree
            .node(anchor_page)
            .map(|n| n.lineage.clone())
            .unwrap_or_default();
        self.tails.insert(
            key,
            TailRecord {
                key,
                kind,
                anchor_page,
                range_start,
                range_end,
                lineage,
                token_end,
                bytes,
                loc: Loc { gpu: None, ram: true, disk: None },
                pins: 0,
                lease: 0,
                touch: now,
                drop: None,
            },
        );
        self.store_mem_payload(rk, payload);
        if let Some(node) = self.tree.node_mut(anchor_page) {
            let c = node.comp_mut(component);
            c.present = true;
            c.tombstoned = false;
            c.last_use = now;
            c.tail_key = Some(key);
            c.bytes = bytes;
        }
        self.bump_version();
        Ok(key)
    }
}
