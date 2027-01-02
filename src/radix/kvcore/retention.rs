//! Dependency-aware retention and capacity planning.
//!
//! All planning is a pure read-only pass over the single owner's records
//! (with a virtual "removed" set), so a rejected write leaves state
//! unchanged. Ported from the Python model's `_retained_selection`,
//! `_lineage_keep_candidates`, `_evict_one_victim`, `ensure_space`, plus the
//! orphan GC invariant.

use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Debug, Default)]
pub(crate) struct RetentionSelection {
    pub protected_snaps: BTreeSet<BlockKey>,
    pub protected_pages: BTreeSet<BlockKey>,
    pub mandatory_pages: BTreeSet<BlockKey>,
    pub protected_tails: BTreeSet<BlockKey>,
}

impl CacheStateMachine {
    pub(crate) fn lineage_hotness(&self) -> BTreeMap<String, u64> {
        let mut hot: BTreeMap<String, u64> = BTreeMap::new();
        for node in self.tree.nodes() {
            let e = hot.entry(node.lineage.clone()).or_insert(0);
            *e = (*e).max(node.touch);
        }
        for s in self.snaps.values() {
            let e = hot.entry(s.lineage.clone()).or_insert(0);
            *e = (*e).max(s.touch);
        }
        for t in self.tails.values() {
            let e = hot.entry(t.lineage.clone()).or_insert(0);
            *e = (*e).max(t.touch);
        }
        hot
    }

    pub(crate) fn lineage_keep_candidates_virtual(
        &self,
        removed: &BTreeSet<RecordKey>,
    ) -> BTreeMap<String, Vec<BlockKey>> {
        let mut by_line: BTreeMap<String, Vec<&SnapRecord>> = BTreeMap::new();
        for s in self.snaps.values() {
            if removed.contains(&RecordKey::snap(s.key)) {
                continue;
            }
            by_line.entry(s.lineage.clone()).or_default().push(s);
        }
        let max_n = self.cfg.max_snaps_per_lineage.max(1);
        let mut keep: BTreeMap<String, Vec<BlockKey>> = BTreeMap::new();
        for (lin, snaps) in by_line {
            let mut chosen: Vec<BlockKey> = Vec::new();
            let push = |h: BlockKey, chosen: &mut Vec<BlockKey>| {
                if !chosen.contains(&h) {
                    chosen.push(h);
                }
            };
            // Mandatory pinned/leased snapshots are always retained.
            for s in &snaps {
                if s.pins > 0 || s.lease > 0 {
                    push(s.key, &mut chosen);
                }
            }
            // Deepest snapshot by (block_idx, touch).
            if let Some(deepest) = snaps
                .iter()
                .max_by_key(|s| (s.block_idx, s.touch, s.key))
            {
                push(deepest.key, &mut chosen);
            }
            // Most recently touched snapshot (keeps recent usable checkpoints,
            // not only the shallow root/system boundary).
            if let Some(recent) = snaps
                .iter()
                .max_by_key(|s| (s.touch, s.block_idx, s.key))
            {
                push(recent.key, &mut chosen);
            }
            // Best system boundary.
            if chosen.len() < max_n {
                if let Some(sbest) = snaps
                    .iter()
                    .filter(|s| s.tier == SnapTier::System)
                    .max_by_key(|s| (s.block_idx, s.touch, s.key))
                {
                    push(sbest.key, &mut chosen);
                }
            }
            // Best turn checkpoint (tool-call step 2 shares the prefix up to
            // the prefill TurnCkpt, which may diverge from the Reply tail).
            if chosen.len() < max_n {
                if let Some(tbest) = snaps
                    .iter()
                    .filter(|s| s.tier == SnapTier::Turn)
                    .max_by_key(|s| (s.touch, s.block_idx, s.key))
                {
                    push(tbest.key, &mut chosen);
                }
            }
            // Geometric fallbacks from the deepest index halving downward.
            let deepest_idx = snaps
                .iter()
                .map(|s| s.block_idx)
                .max()
                .unwrap_or(0);
            let mut limit = deepest_idx / 2;
            let mut rest: Vec<&SnapRecord> = snaps
                .iter()
                .copied()
                .filter(|s| !chosen.contains(&s.key))
                .collect();
            while !rest.is_empty() && chosen.len() < max_n {
                let pool: Vec<&SnapRecord> = rest
                    .iter()
                    .copied()
                    .filter(|s| s.block_idx <= limit)
                    .collect();
                if pool.is_empty() {
                    break;
                }
                let pick = pool
                    .into_iter()
                    .max_by_key(|s| (s.block_idx, s.touch, s.key))
                    .expect("pool non-empty");
                push(pick.key, &mut chosen);
                rest.retain(|s| s.key != pick.key);
                limit = pick.block_idx / 2;
            }
            // Never discard unused `max_snaps_per_lineage` slots when a recent
            // checkpoint sits deeper than `deepest_idx / 2`: backfill up to
            // `max_n` by recency then depth so a Reply never immediately
            // evicts the TurnCkpt/previous turn it just extended.
            rest.sort_by_key(|s| std::cmp::Reverse((s.touch, s.block_idx, s.key)));
            for s in rest {
                if chosen.len() >= max_n {
                    break;
                }
                push(s.key, &mut chosen);
            }
            keep.insert(lin, chosen);
        }
        keep
    }

    fn popcount(a: &BTreeSet<BlockKey>, b: &BTreeSet<BlockKey>) -> usize {
        a.intersection(b).count()
    }

    pub(crate) fn retained_selection_virtual(
        &self,
        protect: &BTreeSet<RecordKey>,
        removed: &BTreeSet<RecordKey>,
        reserve_bytes: u64,
    ) -> RetentionSelection {
        let mut sel = RetentionSelection::default();
        let is_page_removed = |p: BlockKey, removed: &BTreeSet<RecordKey>| {
            removed.contains(&RecordKey::page(p))
        };
        let is_snap_removed = |s: BlockKey, removed: &BTreeSet<RecordKey>| {
            removed.contains(&RecordKey::snap(s))
        };
        // Leases/pins first: snap leases protect full chain; page guards keep
        // their chain mandatory too.
        for s in self.snaps.values() {
            if (s.pins > 0 || s.lease > 0) && !is_snap_removed(s.key, removed) {
                    sel.protected_snaps.insert(s.key);
                    if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                        for p in chain {
                            sel.protected_pages.insert(p);
                            sel.mandatory_pages.insert(p);
                        }
                    }
                    for t in &s.tail_deps {
                        sel.protected_tails.insert(*t);
                    }
            }
        }
        for node in self.tree.nodes() {
            if (node.pins > 0 || node.lease > 0) && !is_page_removed(node.key, removed) {
                sel.protected_pages.insert(node.key);
                sel.mandatory_pages.insert(node.key);
            }
        }
        for t in self.tails.values() {
            if (t.pins > 0 || t.lease > 0) && !removed.contains(&RecordKey::new(t.kind, t.key)) {
                sel.protected_tails.insert(t.key);
                if let Some(chain) = self.tree.chain_of(t.anchor_page) {
                    for p in chain {
                        sel.protected_pages.insert(p);
                        sel.mandatory_pages.insert(p);
                    }
                }
            }
        }
        for lease in self.leases.values() {
            for k in &lease.keys {
                if removed.contains(k) {
                    continue;
                }
                match k.kind {
                    RecordKind::Page => {
                        sel.protected_pages.insert(k.hash);
                        sel.mandatory_pages.insert(k.hash);
                    }
                    RecordKind::Snap => {
                        if let Some(s) = self.snaps.get(&k.hash) {
                            sel.protected_snaps.insert(k.hash);
                            if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                                for p in chain {
                                    sel.protected_pages.insert(p);
                                    sel.mandatory_pages.insert(p);
                                }
                            }
                        }
                    }
                    _ => {
                        sel.protected_tails.insert(k.hash);
                    }
                }
            }
        }
        // Incoming/protected asset.
        for key in protect {
            if removed.contains(key) {
                continue;
            }
            match key.kind {
                RecordKind::Snap => {
                    if let Some(s) = self.snaps.get(&key.hash) {
                        sel.protected_snaps.insert(key.hash);
                        if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                            for p in chain {
                                sel.protected_pages.insert(p);
                            }
                        }
                        for t in &s.tail_deps {
                            sel.protected_tails.insert(*t);
                        }
                    }
                }
                RecordKind::Page => {
                    if self.tree.contains(key.hash) {
                        sel.protected_pages.insert(key.hash);
                    }
                }
                _ => {
                    sel.protected_tails.insert(key.hash);
                }
            }
        }

        let hot = self.lineage_hotness();
        let keep = self.lineage_keep_candidates_virtual(removed);
        let mut candidates: Vec<&SnapRecord> = Vec::new();
        for (lin, keys) in &keep {
            for h in keys {
                if sel.protected_snaps.contains(h) || is_snap_removed(*h, removed) {
                    continue;
                }
                if let Some(s) = self.snaps.get(h) {
                    let _ = lin;
                    candidates.push(s);
                }
            }
        }
        candidates.sort_by(|a, b| {
            let ka = (
                *hot.get(&a.lineage).unwrap_or(&0),
                a.tier as u8,
                a.block_idx,
                a.touch,
                a.key,
            );
            let kb = (
                *hot.get(&b.lineage).unwrap_or(&0),
                b.tier as u8,
                b.block_idx,
                b.touch,
                b.key,
            );
            kb.cmp(&ka)
        });

        let virtual_disk = |kind: RecordKind, h: BlockKey, removed: &BTreeSet<RecordKey>| -> u64 {
            let k = RecordKey::new(kind, h);
            if removed.contains(&k) {
                0
            } else {
                self.disk_bytes_of(k)
            }
        };
        let virtual_page_source = |p: BlockKey| -> bool {
            if removed.contains(&RecordKey::page(p)) {
                return false;
            }
            self.page_has_source(p)
        };
        let virtual_tail_source = |t: BlockKey| -> bool {
            if self.tails.get(&t).is_some_and(|r| removed.contains(&RecordKey::new(r.kind, t))) {
                return false;
            }
            self.tail_has_source(t)
        };

        let mut closure_pages: BTreeSet<BlockKey> = sel.protected_pages.clone();
        let mut closure_tails: BTreeSet<BlockKey> = sel.protected_tails.clone();
        let mut closure_bytes = 0u64;
        for s in &sel.protected_snaps {
            closure_bytes += virtual_disk(RecordKind::Snap, *s, removed);
        }
        for p in &closure_pages {
            closure_bytes += virtual_disk(RecordKind::Page, *p, removed);
        }
        for t in &closure_tails {
            if let Some(rec) = self.tails.get(t) {
                closure_bytes += virtual_disk(rec.kind, *t, removed);
            }
        }
        let mut lineage_snap_bytes: BTreeMap<String, u64> = BTreeMap::new();
        for h in &sel.protected_snaps {
            if let Some(s) = self.snaps.get(h) {
                *lineage_snap_bytes.entry(s.lineage.clone()).or_default() += s.bytes;
            }
        }

        for s in candidates {
            let Some(chain) = self.tree.chain_of(s.anchor_page) else {
                continue;
            };
            if chain.len() as u32 != s.block_idx + 1 {
                continue;
            }
            if chain.iter().any(|p| !virtual_page_source(*p)) {
                continue;
            }
            if s.tail_deps.iter().any(|t| !virtual_tail_source(*t)) {
                continue;
            }
            if self.cfg.max_snap_bytes_per_lineage > 0 {
                let used_line = lineage_snap_bytes.get(&s.lineage).copied().unwrap_or(0);
                if used_line + s.bytes > self.cfg.max_snap_bytes_per_lineage {
                    continue;
                }
            }
            let mut inc = s.bytes;
            for p in &chain {
                if !closure_pages.contains(p) {
                    let disk = virtual_disk(RecordKind::Page, *p, removed);
                    let node_disk_durable = self
                        .tree
                        .node(*p)
                        .and_then(|n| n.loc.disk)
                        .is_some_and(|d| d.is_durable());
                    if node_disk_durable && disk > 0 {
                        inc += disk;
                    } else {
                        inc += self
                            .mem_payloads
                            .get(&RecordKey::page(*p))
                            .map(|b| b.len() as u64)
                            .unwrap_or(self.cfg.page_disk_hint);
                    }
                }
            }
            for t in &s.tail_deps {
                if !closure_tails.contains(t) {
                    let rec = self.tails.get(t);
                    if let Some(r) = rec {
                        let disk = virtual_disk(r.kind, *t, removed);
                        inc += if r.loc.has_durable_disk() && disk > 0 {
                            disk
                        } else {
                            r.bytes
                        };
                    }
                }
            }
            if closure_bytes
                .saturating_add(inc)
                .saturating_add(reserve_bytes)
                <= self.cfg.cap_bytes
            {
                sel.protected_snaps.insert(s.key);
                for p in &chain {
                    sel.protected_pages.insert(*p);
                    closure_pages.insert(*p);
                }
                for t in &s.tail_deps {
                    sel.protected_tails.insert(*t);
                    closure_tails.insert(*t);
                }
                closure_bytes += inc;
                *lineage_snap_bytes.entry(s.lineage.clone()).or_default() += s.bytes;
            }
        }
        let _ = (is_page_removed, Self::popcount);
        sel
    }

    /// Virtual needed closure (snapshots + pins/leases + protect keys).
    pub(crate) fn needed_closure_virtual(
        &self,
        protect: &BTreeSet<RecordKey>,
        removed: &BTreeSet<RecordKey>,
    ) -> (BTreeSet<BlockKey>, BTreeSet<BlockKey>) {
        let (mut pages, mut tails) = self.needed_closure_pages_tails(removed);
        for key in protect {
            if removed.contains(key) {
                continue;
            }
            match key.kind {
                RecordKind::Page => {
                    pages.insert(key.hash);
                    if let Some(chain) = self.tree.chain_of(key.hash) {
                        pages.extend(chain);
                    }
                }
                RecordKind::Snap => {
                    if let Some(s) = self.snaps.get(&key.hash) {
                        if let Some(chain) = self.tree.chain_of(s.anchor_page) {
                            pages.extend(chain);
                        }
                        tails.extend(s.tail_deps.iter().copied());
                    }
                }
                _ => {
                    tails.insert(key.hash);
                    if let Some(t) = self.tails.get(&key.hash) {
                        if let Some(chain) = self.tree.chain_of(t.anchor_page) {
                            pages.extend(chain);
                        }
                    }
                }
            }
        }
        for k in removed {
            if k.kind == RecordKind::Page {
                pages.remove(&k.hash);
            } else if k.kind.is_tail() {
                tails.remove(&k.hash);
            }
        }
        (pages, tails)
    }

    /// Add unreferenced disk pages/tails (outside remaining snapshot closure,
    /// pins/leases/protect) to the virtual victim plan.
    fn add_virtual_orphan_gc(
        &self,
        removed: &mut BTreeSet<RecordKey>,
        victims: &mut Vec<(RecordKey, DropReason)>,
        removed_bytes: &mut u64,
        protect: &BTreeSet<RecordKey>,
        reason: DropReason,
    ) {
        let (needed_pages, needed_tails) = self.needed_closure_virtual(protect, removed);
        let mut page_victims: Vec<BlockKey> = Vec::new();
        for node in self.tree.nodes() {
            let key = RecordKey::page(node.key);
            if node.loc.disk.is_some()
                && !removed.contains(&key)
                && !needed_pages.contains(&node.key)
            {
                page_victims.push(node.key);
            }
        }
        // Deeper pages first so leaf nodes can be removed in order.
        page_victims.sort_by_key(|h| {
            std::cmp::Reverse(self.tree.node(*h).map_or(0, |n| n.block_idx))
        });
        for h in page_victims {
            let key = RecordKey::page(h);
            if removed.insert(key) {
                *removed_bytes += self.disk_bytes_of(key);
                victims.push((key, reason));
            }
        }
        let mut tail_victims: Vec<BlockKey> = Vec::new();
        for t in self.tails.values() {
            let key = RecordKey::new(t.kind, t.key);
            if t.loc.disk.is_some() && !removed.contains(&key) && !needed_tails.contains(&t.key) {
                tail_victims.push(t.key);
            }
        }
        for h in tail_victims {
            if let Some(t) = self.tails.get(&h) {
                let key = RecordKey::new(t.kind, h);
                if removed.insert(key) {
                    *removed_bytes += self.disk_bytes_of(key);
                    victims.push((key, reason));
                }
            }
        }
    }

    /// Plan evictions to fit `need` bytes and the low-space reserve without
    /// mutating state. Returns victims in eviction order or a deterministic
    /// rejection.
    pub(crate) fn plan_space(
        &self,
        need: u64,
        protect: &BTreeSet<RecordKey>,
    ) -> Result<Vec<(RecordKey, DropReason)>, WriteReject> {
        if need > self.cfg.cap_bytes {
            return Err(WriteReject::Oversize);
        }
        let mut removed: BTreeSet<RecordKey> = BTreeSet::new();
        let mut victims: Vec<(RecordKey, DropReason)> = Vec::new();
        let mut removed_bytes = 0u64;
        let start_used = self.used_bytes();
        let free_now = self.free_space.free_bytes();
        let hot = self.lineage_hotness();
        // Pages that are ancestors/prefix of the incoming protected write:
        // snapshots sharing this active path must not be evicted to admit a
        // continuation of their own chain.
        let mut incoming_ancestors: BTreeSet<BlockKey> = BTreeSet::new();
        for key in protect {
            match key.kind {
                RecordKind::Page => {
                    if let Some(chain) = self.tree.chain_of(key.hash) {
                        incoming_ancestors.extend(chain);
                    }
                    incoming_ancestors.insert(key.hash);
                }
                RecordKind::Snap => {
                    if let Some(sn) = self.snaps.get(&key.hash) {
                        if let Some(chain) = self.tree.chain_of(sn.anchor_page) {
                            incoming_ancestors.extend(chain);
                        }
                    }
                }
                k if k.is_tail() => {
                    if let Some(t) = self.tails.get(&key.hash) {
                        if let Some(chain) = self.tree.chain_of(t.anchor_page) {
                            incoming_ancestors.extend(chain);
                        }
                    }
                }
                _ => {}
            }
        }
        loop {
            let used_after = start_used.saturating_sub(removed_bytes);
            let cap_breach = used_after.saturating_add(need) > self.cfg.cap_bytes;
            let free_breach = free_now
                .saturating_add(removed_bytes)
                < need.saturating_add(self.cfg.min_free_bytes);
            if !cap_breach && !free_breach {
                return Ok(victims);
            }
            let reason = if cap_breach {
                DropReason::EvictedCap
            } else {
                DropReason::EvictedLowSpace
            };
            // Pending reservations are already charged in `used_bytes`; the
            // greedy candidate fit follows the model's retention selection
            // without double-reserving the incoming write (which could evict a
            // retained snapshot before an impossible snapshot closure is
            // rejected by the precheck).
            let sel = self.retained_selection_virtual(protect, &removed, 0);
            // Candidate snapshots: any retained snapshot that is not
            // mandatory (pinned/leased/incoming-protected). Policy keep
            // candidates are preferred victims over mandatory assets but are
            // still evictable under cap pressure, ordered extras first
            // (non-keep / cold / old / geometric), never wedging the tier.
            let keep_sets = self.lineage_keep_candidates_virtual(&removed);
            let keep_all: BTreeSet<BlockKey> = keep_sets
                .values()
                .flat_map(|v| v.iter().copied())
                .collect();
            let mut ancestor_protected_pages: BTreeSet<BlockKey> = BTreeSet::new();
            let mut snap_cands: Vec<&SnapRecord> = Vec::new();
            for s in self.snaps.values() {
                let key = RecordKey::snap(s.key);
                if s.loc.disk.is_none()
                    || removed.contains(&key)
                    || s.pins > 0
                    || s.lease > 0
                    || protect.contains(&key)
                    || s.touch > self.tick
                {
                    continue;
                }
                let chain = self.tree.chain_of(s.anchor_page).unwrap_or_default();
                if incoming_ancestors.contains(&s.anchor_page) {
                    ancestor_protected_pages.extend(chain);
                    continue;
                }
                snap_cands.push(s);
            }
            snap_cands.sort_by(|a, b| {
                let in_keep_a = if keep_all.contains(&a.key) { 1u8 } else { 0u8 };
                let in_keep_b = if keep_all.contains(&b.key) { 1u8 } else { 0u8 };
                let ka = (
                    in_keep_a,
                    *hot.get(&a.lineage).unwrap_or(&0),
                    a.tier as u8,
                    a.touch,
                    a.block_idx,
                    a.key,
                );
                let kb = (
                    in_keep_b,
                    *hot.get(&b.lineage).unwrap_or(&0),
                    b.tier as u8,
                    b.touch,
                    b.block_idx,
                    b.key,
                );
                ka.cmp(&kb)
            });
            // Policy-retained snapshots are evictable only one at a time (the
            // lowest-priority keep candidate) and only when another retained
            // snapshot remains protected. A single surviving retained
            // snapshot stays usable (active chain + last checkpoint), while
            // cap-full with many lineages still evicts old/extras instead of
            // wedging new writes.
            let keep_eligible: Vec<BlockKey> = snap_cands
                .iter()
                .filter(|s| keep_all.contains(&s.key))
                .map(|s| s.key)
                .collect();
            if !keep_eligible.is_empty() {
                // If another snapshot is already mandatory/protected (pinned,
                // leased, active-path ancestor, or newer-than-tick hot), the
                // remaining policy keep snapshot may be evicted too; only a
                // lone unbacked usable snapshot is preserved.
                let other_protected_keep = self.snaps.values().any(|s| {
                    let key = RecordKey::snap(s.key);
                    s.loc.disk.is_some()
                        && !removed.contains(&key)
                        && !(keep_eligible.len() == 1 && s.key == keep_eligible[0])
                        && (s.pins > 0
                            || s.lease > 0
                            || s.touch > self.tick
                            || protect.contains(&key)
                            || self
                                .tree
                                .chain_of(s.anchor_page)
                                .is_some_and(|c| c.iter().any(|p| incoming_ancestors.contains(p))))
                });
                let evictable_keep = if keep_eligible.len() >= 2
                    || other_protected_keep
                    || self.used_bytes() > self.cfg.cap_bytes
                {
                    Some(keep_eligible[0])
                } else {
                    None
                };
                snap_cands.retain(|s| {
                    if !keep_all.contains(&s.key) {
                        return true;
                    }
                    Some(s.key) == evictable_keep
                });
            }
            if let Some(s) = snap_cands.first() {
                let key = RecordKey::snap(s.key);
                if removed.insert(key) {
                    removed_bytes += self.disk_bytes_of(key);
                    victims.push((key, reason));
                    self.add_virtual_orphan_gc(
                        &mut removed,
                        &mut victims,
                        &mut removed_bytes,
                        protect,
                        reason,
                    );
                }
                continue;
            }
            // Candidate pages: tree leaves (all children already removed)
            // with a disk copy, not protected/mandatory/pinned, deepest and
            // oldest first.
            let mut page_cands: Vec<BlockKey> = Vec::new();
            for node in self.tree.nodes() {
                let key = RecordKey::page(node.key);
                if node.loc.disk.is_none()
                    || removed.contains(&key)
                    || sel.protected_pages.contains(&node.key)
                    || ancestor_protected_pages.contains(&node.key)
                    || node.pins > 0
                    || node.lease > 0
                    || protect.contains(&key)
                {
                    continue;
                }
                let all_children_removed = node
                    .children
                    .iter()
                    .all(|c| removed.contains(&RecordKey::page(*c)));
                if all_children_removed {
                    page_cands.push(node.key);
                }
            }
            page_cands.sort_by_key(|h| {
                let n = self.tree.node(*h).expect("candidate node");
                (std::cmp::Reverse(n.block_idx), n.touch, *h)
            });
            if let Some(h) = page_cands.first().copied() {
                let key = RecordKey::page(h);
                if removed.insert(key) {
                    removed_bytes += self.disk_bytes_of(key);
                    victims.push((key, reason));
                    self.add_virtual_orphan_gc(
                        &mut removed,
                        &mut victims,
                        &mut removed_bytes,
                        protect,
                        reason,
                    );
                }
                continue;
            }
            return Err(if cap_breach {
                WriteReject::CapFullNoVictim
            } else {
                WriteReject::LowSpaceUnwinnable
            });
        }
    }

    /// Evict unreferenced disk pages/tails now (lineage bound / rejected
    /// snapshot closure cleanup), using the same transactional victim path.
    pub(crate) fn gc_orphans_now(&mut self, reason: DropReason) -> anyhow::Result<usize> {
        let empty = BTreeSet::new();
        let (needed_pages, needed_tails) = self.needed_closure_pages_tails(&empty);
        let mut victims: Vec<(RecordKey, DropReason)> = Vec::new();
        let mut pages: Vec<BlockKey> = self
            .tree
            .nodes()
            .filter(|n| {
                n.loc.disk.is_some()
                    && !needed_pages.contains(&n.key)
            })
            .map(|n| n.key)
            .collect();
        pages.sort_by_key(|h| {
            std::cmp::Reverse(self.tree.node(*h).map_or(0, |n| n.block_idx))
        });
        victims.extend(pages.into_iter().map(|h| (RecordKey::page(h), reason)));
        let tails: Vec<RecordKey> = self
            .tails
            .values()
            .filter(|t| t.loc.disk.is_some() && !needed_tails.contains(&t.key))
            .map(|t| RecordKey::new(t.kind, t.key))
            .collect();
        victims.extend(tails.into_iter().map(|k| (k, reason)));
        let mem_only_tails: Vec<(RecordKey, BlockKey)> = self
            .tails
            .values()
            .filter(|t| {
                !t.loc.has_durable_disk()
                    && !needed_tails.contains(&t.key)
                    && t.pins == 0
                    && t.lease == 0
            })
            .map(|t| (RecordKey::new(t.kind, t.key), t.key))
            .collect();
        for (rk, key) in mem_only_tails {
            self.tails.remove(&key);
            self.mem_payloads.remove(&rk);
        }
        let mut removed = 0usize;
        if !victims.is_empty() {
            removed = victims.len();
            self.apply_victims_commit(&victims, Vec::new(), &[], Vec::new(), Vec::new())?;
        }
        // Bottom-up fixpoint pruning of sourceless leaf nodes so default
        // no-disk + no-RAM eviction never leaks zombie `PageNode` chains.
        loop {
            let dead_leaves: Vec<BlockKey> = self
                .tree
                .nodes()
                .filter(|n| {
                    !n.loc.has_readable_source()
                        && n.children.is_empty()
                        && n.pins == 0
                        && n.lease == 0
                        && !self.snaps.values().any(|s| s.anchor_page == n.key)
                })
                .map(|n| n.key)
                .collect();
            if dead_leaves.is_empty() {
                break;
            }
            for key in dead_leaves {
                if self.tree.remove_leaf(key) {
                    self.mem_payloads.remove(&RecordKey::page(key));
                    removed += 1;
                }
            }
            self.bump_version();
        }
        Ok(removed)
    }


    /// Enforce the per-lineage snapshot bound after a snapshot insert.
    pub(crate) fn enforce_lineage_bound(&mut self, lineage: &str) -> anyhow::Result<()> {
        self.ensure_writable()?;
        let empty = BTreeSet::new();
        let keep = self.lineage_keep_candidates_virtual(&empty);
        let keep_hashes: BTreeSet<BlockKey> = keep
            .get(lineage)
            .cloned()
            .unwrap_or_default()
            .into_iter()
            .collect();
        let mut victims: Vec<(RecordKey, DropReason)> = Vec::new();
        let mut drop_ram_only: Vec<BlockKey> = Vec::new();
        for s in self.snaps.values() {
            if s.lineage != lineage || keep_hashes.contains(&s.key) || s.pins > 0 || s.lease > 0 {
                continue;
            }
            if s.loc.disk.is_some() {
                victims.push((RecordKey::snap(s.key), DropReason::LineageBound));
            } else {
                drop_ram_only.push(s.key);
            }
        }
        for h in drop_ram_only {
            self.snaps.remove(&h);
            self.counters.bump_eviction_kind(DropReason::LineageBound, RecordKind::Snap);
        }
        if !victims.is_empty() {
            self.apply_victims_commit(&victims, Vec::new(), &[], Vec::new(), Vec::new())?;
        }
        self.gc_orphans_now(DropReason::LineageBound)?;
        Ok(())
    }
}
