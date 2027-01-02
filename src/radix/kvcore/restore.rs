//! Restore planning with leases and exact diagnostics.
//!
//! No fixed retry ladder: candidates are validated deepest-first, leases pin
//! snapshots plus every ancestor page (and tail dep) across all tiers while
//! reads are verified, and each rejected candidate records exact attribution
//! (`never_cached`, `evicted_cap`, `evicted_low_space`, `corrupt`,
//! `in_flight`, `invalid_closure`).

use super::files::BlobReadError;
use super::keys::BlockKey;
use super::leases::VerifyFailure;
use super::machine::CacheStateMachine;
use super::records::*;

#[derive(Clone, Debug)]
pub(crate) struct ClosureIssue {
    pub asset: RecordKey,
    pub failure: RestoreFailure,
    pub drop_reason: Option<DropReason>,
    pub eviction_id: Option<u64>,
    pub detail: String,
}


impl CacheStateMachine {
    fn failure_for_missing_asset(
        &self,
        key: RecordKey,
        writing_hint: bool,
        default: RestoreFailure,
    ) -> (RestoreFailure, Option<DropReason>, Option<u64>) {
        if writing_hint {
            return (RestoreFailure::InFlight, None, None);
        }
        if let Some(g) = self.graves.get(&key) {
            return (
                RestoreFailure::from_drop(g.reason),
                Some(g.reason),
                Some(g.eviction_id()),
            );
        }
        if let Some(node) = self.tree.node(key.hash) {
            if key.kind == RecordKind::Page {
                if let Some(d) = node.loc.disk {
                    if d.phase == DiskPhase::Writing && node.loc.gpu.is_none() && !node.loc.ram {
                        return (RestoreFailure::InFlight, None, None);
                    }
                }
            }
        }
        (default, None, None)
    }

    /// Validate full dependency closure of a live snapshot. When
    /// `require_pages_durable` is set (snapshot admission), every ancestor page
    /// (and tail dep) must already have a durable disk slot.
    pub(crate) fn bump_restore_reason(&mut self, fallback: bool, reason: Option<RestoreFailure>) {
        let label = reason.map_or("none", |r| r.as_str()).to_string();
        let list = if fallback {
            &mut self.counters.restore_fallback_by_reason
        } else {
            &mut self.counters.restore_truncated_by_reason
        };
        if let Some((_, n)) = list.iter_mut().find(|(r, _)| *r == label) {
            *n += 1;
        } else {
            list.push((label, 1));
        }
    }

    pub(crate) fn check_snap_closure(
        &self,
        snap: &SnapRecord,
        require_pages_durable: bool,
    ) -> Option<ClosureIssue> {
        self.check_snap_closure_impl(snap, require_pages_durable, true, false)
    }

    pub(crate) fn check_snap_closure_impl(
        &self,
        snap: &SnapRecord,
        require_pages_durable: bool,
        enforce_expected: bool,
        allow_noncanonical_tail_key: bool,
    ) -> Option<ClosureIssue> {
        let chain = match self.tree.chain_of(snap.anchor_page) {
            Some(c) => c,
            None => {
                // Structural hole: find the exact missing asset by walking.
                let mut cur = Some(snap.anchor_page);
                let mut missing = snap.anchor_page;
                while let Some(h) = cur {
                    match self.tree.node(h) {
                        None => {
                            missing = h;
                            break;
                        }
                        Some(n) => {
                            missing = h;
                            cur = n.parent;
                        }
                    }
                }
                let key = RecordKey::page(missing);
                let (failure, drop_reason, eviction_id) =
                    self.failure_for_missing_asset(key, false, RestoreFailure::InvalidClosure);
                return Some(ClosureIssue {
                    asset: key,
                    failure,
                    drop_reason,
                    eviction_id,
                    detail: format!("snapshot chain hole at page {}", missing),
                });
            }
        };
        if chain.len() as u32 != snap.block_idx + 1 {
            return Some(ClosureIssue {
                asset: RecordKey::page(snap.anchor_page),
                failure: RestoreFailure::InvalidClosure,
                drop_reason: None,
                eviction_id: None,
                detail: format!(
                    "snapshot block_idx {} does not match chain length {}",
                    snap.block_idx,
                    chain.len()
                ),
            });
        }
        let anchor_node = match self.tree.node(snap.anchor_page) {
            Some(n) => n,
            None => {
                let key = RecordKey::page(snap.anchor_page);
                return Some(ClosureIssue {
                    asset: key,
                    failure: RestoreFailure::InvalidClosure,
                    drop_reason: None,
                    eviction_id: None,
                    detail: "snapshot anchor node missing".into(),
                });
            }
        };
        if anchor_node.block_idx != snap.block_idx || anchor_node.token_end != snap.token_end {
            return Some(ClosureIssue {
                asset: RecordKey::page(snap.anchor_page),
                failure: RestoreFailure::InvalidClosure,
                drop_reason: None,
                eviction_id: None,
                detail: format!(
                    "snapshot token_end/block_idx ({},{}) does not match anchor node ({},{})",
                    snap.token_end, snap.block_idx, anchor_node.token_end, anchor_node.block_idx
                ),
            });
        }
        for p in &chain {
            let node = self.tree.node(*p);
            let ok = match node {
                None => false,
                Some(n) => {
                    if require_pages_durable {
                        n.loc.has_durable_disk()
                    } else {
                        n.loc.has_readable_source()
                    }
                }
            };
            if !ok {
                let key = RecordKey::page(*p);
                let writing = node.is_some_and(|n| {
                    n.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing)
                        && n.loc.gpu.is_none()
                        && !n.loc.ram
                });
                let desc = match node {
                    None => "page node missing".to_string(),
                    Some(n) => {
                        if require_pages_durable {
                            format!("page not durable on disk (loc {:?})", n.loc.disk)
                        } else {
                            format!("page has no readable source (loc {:?})", n.loc.disk)
                        }
                    }
                };
                let (failure, drop_reason, eviction_id) =
                    self.failure_for_missing_asset(key, writing, RestoreFailure::InvalidClosure);
                return Some(ClosureIssue {
                    asset: key,
                    failure,
                    drop_reason,
                    eviction_id,
                    detail: format!("ancestor page {}: {}", p, desc),
                });
            }
        }
        let tail_pairs: Vec<BlockKey> = snap.tail_deps.clone();
        for t in &tail_pairs {
            let rec = self.tails.get(t);
            let ok = match rec {
                None => false,
                Some(r) => {
                    if require_pages_durable {
                        r.loc.has_durable_disk()
                    } else {
                        r.loc.has_readable_source()
                    }
                }
            };
            if !ok {
                let rec_kind = rec.map(|r| r.kind).unwrap_or(RecordKind::SwaTail);
                let key = RecordKey::new(rec_kind, *t);
                let writing = rec.is_some_and(|r| {
                    r.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing)
                        && r.loc.gpu.is_none()
                        && !r.loc.ram
                });
                let (failure, drop_reason, eviction_id) =
                    self.failure_for_missing_asset(key, writing, RestoreFailure::InvalidClosure);
                return Some(ClosureIssue {
                    asset: key,
                    failure,
                    drop_reason,
                    eviction_id,
                    detail: format!("snapshot tail dep {:?} missing", t),
                });
            }
        }
        if let Some((asset, detail)) = self.validate_tail_deps_coherent_impl(
            &chain,
            snap.token_end,
            &tail_pairs,
            allow_noncanonical_tail_key,
        ) {
            return Some(ClosureIssue {
                asset,
                failure: RestoreFailure::InvalidClosure,
                drop_reason: None,
                eviction_id: None,
                detail,
            });
        }
        if enforce_expected {
            if let Some((asset, detail)) =
                self.validate_expected_closure(snap, &chain, &tail_pairs)
            {
                return Some(ClosureIssue {
                    asset,
                    failure: RestoreFailure::InvalidClosure,
                    drop_reason: None,
                    eviction_id: None,
                    detail,
                });
            }
        }
        // Snapshot's own payload source (skipped for admission before its disk
        // row exists; caller checks closure pages only when require_pages_durable
        // for an existing snapshot record with no disk yet).
        if require_pages_durable {
            if let Some(d) = snap.loc.disk {
                if d.phase != DiskPhase::Writing {
                    return Some(ClosureIssue {
                        asset: RecordKey::snap(snap.key),
                        failure: RestoreFailure::InvalidClosure,
                        drop_reason: None,
                        eviction_id: None,
                        detail: "unexpected durable snapshot state during closure check".into(),
                    });
                }
            }
        } else if !snap.loc.has_readable_source() {
            let key = RecordKey::snap(snap.key);
            let writing = snap.loc.disk.is_some_and(|d| d.phase == DiskPhase::Writing)
                && snap.loc.gpu.is_none()
                && !snap.loc.ram;
            let (failure, drop_reason, eviction_id) =
                self.failure_for_missing_asset(key, writing, RestoreFailure::InvalidClosure);
            return Some(ClosureIssue {
                asset: key,
                failure,
                drop_reason,
                eviction_id,
                detail: "snapshot record has no readable source".into(),
            });
        }
        None
    }

    /// Discover restoration candidates for a prompt chain. Live snapshots are
    /// matched by anchor page position; evicted deeper snapshots are derived
    /// from deterministic snapshot keys and the grave table for exact
    /// attribution.
    fn collect_candidates(&self, prompt: &[BlockKey]) -> (Vec<BlockKey>, Vec<CandidateReport>) {
        let mut live: Vec<BlockKey> = Vec::new();
        let mut pos: std::collections::HashMap<BlockKey, usize> =
            std::collections::HashMap::with_capacity(prompt.len());
        for (i, h) in prompt.iter().enumerate() {
            pos.entry(*h).or_insert(i);
        }
        for s in self.snaps.values() {
            if let Some(i) = pos.get(&s.anchor_page) {
                if *i == s.block_idx as usize {
                    live.push(s.key);
                }
            }
        }
        live.sort_by(|a, b| {
            let sa = self.snaps.get(a).expect("live");
            let sb = self.snaps.get(b).expect("live");
            (sb.block_idx, sb.touch, sb.key).cmp(&(sa.block_idx, sa.touch, sa.key))
        });
        let mut evicted: Vec<(BlockKey, CandidateReport)> = Vec::new();
        for (idx, page) in prompt.iter().enumerate() {
            let token_end = (idx + 1) * self.ns.page_tokens as usize;
            for tier in [SnapTier::Reply, SnapTier::Turn, SnapTier::System] {
                let derived = self.ns.snap_key(*page, token_end, tier as u8);
                let key = if self.graves.contains_key(&RecordKey::snap(derived)) {
                    derived
                } else if self.graves.contains_key(&RecordKey::snap(*page)) {
                    *page
                } else {
                    continue;
                };
                if self.snaps.contains_key(&key) {
                    continue;
                }
                let g = self.graves.get(&RecordKey::snap(key)).cloned();
                let (failure, drop_reason, eviction_id, detail) = match g {
                    Some(g) => (
                        RestoreFailure::from_drop(g.reason),
                        Some(g.reason),
                        Some(g.eviction_id()),
                        format!("snapshot evicted: {}", g.reason.as_str()),
                    ),
                    None => (
                        RestoreFailure::NeverCached,
                        None,
                        None,
                        "not cached".into(),
                    ),
                };
                evicted.push((
                    key,
                    Self::candidate_report(
                        key,
                        *page,
                        idx as u32,
                        token_end,
                        Some(failure),
                        drop_reason,
                        eviction_id,
                        Some(RecordKey::snap(key)),
                        detail,
                    ),
                ));
            }
        }
        evicted.sort_by(|a, b| {
            (b.1.block_idx, b.0).cmp(&(a.1.block_idx, a.0))
        });
        evicted.dedup_by_key(|(k, _)| *k);
        // Only report evicted candidates deeper than the deepest live valid
        // candidate at plan time; report generation filters later.
        (live, evicted.into_iter().map(|(_, r)| r).collect())
    }

    /// Read-only restore plan (no mutation, no lease). Full validation does
    /// not touch disk files: missing/corrupt payloads are discovered and
    /// reconciled by `restore`.
    #[cfg(test)]
    pub fn plan_restore(&self, prompt: &[BlockKey]) -> RestoreReport {
        let (live, evicted) = self.collect_candidates(prompt);
        let walk = self.structural_walk(prompt);
        let pt = self.ns.page_tokens as usize;
        let structural_pages = walk
            .deepest_matching_page_idx
            .map_or(0, |idx| idx + 1);
        let structural_tokens = structural_pages * pt;
        let initial_deepest = live
            .iter()
            .map(|k| self.snaps.get(k).expect("live"))
            .max_by_key(|s| (s.block_idx, s.touch, s.key))
            .map(|s| s.key)
            .or_else(|| {
                evicted
                    .iter()
                    .max_by_key(|r| (r.block_idx, r.snap))
                    .map(|r| r.snap)
            });
        let mut fallback_chain: Vec<CandidateReport> = Vec::new();
        let selected = live.iter().copied().find(|key| {
            let Some(s) = self.snaps.get(key) else {
                return false;
            };
            if let Some(issue) = self.check_snap_closure(s, false) {
                fallback_chain.push(Self::candidate_report(
                    s.key,
                    s.anchor_page,
                    s.block_idx,
                    s.token_end,
                    Some(issue.failure),
                    issue.drop_reason,
                    issue.eviction_id,
                    Some(issue.asset),
                    issue.detail,
                ));
                false
            } else {
                true
            }
        });
        let selected_snap = selected.and_then(|k| self.snaps.get(&k));
        let selected_idx = selected_snap.map_or(-1i64, |s| s.block_idx as i64);
        for ev in evicted {
            if ev.block_idx as i64 > selected_idx {
                fallback_chain.push(ev);
            }
        }
        if let (Some(dm), Some(page)) = (
            walk.deepest_matching_page_idx,
            walk.deepest_matching_page_idx.and_then(|i| prompt.get(i).copied()),
        ) {
            if dm as i64 > selected_idx {
                let existing = fallback_chain.clone();
                for c in self.absent_candidates_at(dm, page, &existing) {
                    if !fallback_chain.iter().any(|e| e.snap == c.snap && e.block_idx == c.block_idx) {
                        fallback_chain.push(c);
                    }
                }
            }
        }
        let first_failure = fallback_chain.iter().find(|c| !c.accepted).cloned();
        let structural_tokens = structural_tokens.max(
            selected_snap
                .map(|s| s.token_end.min(prompt.len() * pt))
                .unwrap_or(0),
        );
        let effective_tokens = selected_snap
            .map(|s| (s.block_idx as usize + 1) * pt)
            .unwrap_or(0);
        let truncated = !fallback_chain.is_empty();
        let (final_reason, missing_asset, drop_reason) = match selected_snap {
            Some(_) => (
                if fallback_chain.iter().any(|c| c.failure.is_some()) {
                    "ok_after_fallback".to_string()
                } else {
                    "ok".to_string()
                },
                first_failure.as_ref().and_then(|c| c.missing_asset),
                first_failure.as_ref().and_then(|c| c.drop_reason),
            ),
            None => {
                if let Some(f) = first_failure.as_ref() {
                    (
                        "snap_missing_dependency".to_string(),
                        f.missing_asset,
                        f.drop_reason,
                    )
                } else {
                    ("no_snap_match".to_string(), None, None)
                }
            }
        };
        let eviction_id = fallback_chain
            .iter()
            .find_map(|c| c.eviction_id)
            .or(walk.eviction_id);
        let fallback_chain = if selected_snap.is_some() {
            fallback_chain
        } else {
            fallback_chain.into_iter().filter(|c| !c.accepted).collect()
        };
        RestoreReport {
            correlation_id: self.state_version,
            initial_deepest_candidate: initial_deepest,
            selected,
            fallback_chain,
            final_reason,
            effective_tokens,
            structural_tokens,
            truncated,
            missing_asset,
            drop_reason,
            first_unmatched_page_idx: walk.first_unmatched_page_idx,
            first_unmatched_token_pos: walk.first_unmatched_token_pos,
            deepest_matching_page_idx: walk.deepest_matching_page_idx,
            structural_stop_reason: walk.structural_stop_reason,
            structural_stop_drop_reason: walk.structural_stop_drop_reason,
            structural_stop_asset: walk.structural_stop_asset,
            deepest_usable_snapshot: selected,
            deepest_usable_page_idx: selected_snap.map(|s| s.block_idx as usize),
            deepest_usable_tokens: effective_tokens,
            eviction_id,
            lease: None,
            pages_from_gpu: 0,
            pages_from_ram: 0,
            pages_from_disk: 0,
            tail_blocks_needed: selected_snap.map_or(0, |s| s.tail_deps.len()),
        }
    }

    /// Execute a full restore with leases, payload verification, atomic
    /// invalidation of corrupt snapshots and exact fallback diagnostics.
    /// There is no fixed retry ladder: every invalidation is real, driven by
    /// an actual failed asset, and loops until no deeper candidate remains.
    #[cfg(test)]
    pub fn restore(&mut self, prompt: &[BlockKey]) -> RestoreReport {
        self.restore_inner(prompt, false)
    }

    /// Restore while keeping the closure lease active until the caller
    /// finishes `alloc_pages` and payload reads, then calls `release_lease`.
    pub(crate) fn restore_holding_lease(&mut self, prompt: &[BlockKey]) -> RestoreReport {
        self.restore_inner(prompt, true)
    }

    fn restore_inner(&mut self, prompt: &[BlockKey], hold_lease: bool) -> RestoreReport {
        if self.ensure_writable().is_err() {
            return RestoreReport {
                correlation_id: self.state_version,
                initial_deepest_candidate: None,
                selected: None,
                fallback_chain: Vec::new(),
                final_reason: "not_ready".into(),
                effective_tokens: 0,
                structural_tokens: 0,
                truncated: false,
                missing_asset: None,
                drop_reason: None,
                first_unmatched_page_idx: None,
                first_unmatched_token_pos: None,
                deepest_matching_page_idx: None,
                structural_stop_reason: None,
                structural_stop_drop_reason: None,
                structural_stop_asset: None,
                deepest_usable_snapshot: None,
                deepest_usable_page_idx: None,
                deepest_usable_tokens: 0,
                eviction_id: None,
                lease: None,
                pages_from_gpu: 0,
                pages_from_ram: 0,
                pages_from_disk: 0,
                tail_blocks_needed: 0,
            };
        }
        self.tick += 1;
        let walk = self.structural_walk(prompt);
        let (live, evicted_all) = self.collect_candidates(prompt);
        let structural_tokens = walk
            .deepest_matching_page_idx
            .map_or(0, |idx| idx + 1)
            * self.ns.page_tokens as usize;
        let initial_deepest = live
            .first()
            .copied()
            .or_else(|| evicted_all.first().map(|r| r.snap));
        let mut fallback_chain: Vec<CandidateReport> = Vec::new();
        let mut any_live_failed = false;
        let mut selected: Option<BlockKey> = None;
        let mut transient: Option<(RecordKey, String)> = None;

        for snap_key in &live {
            let Some(snap) = self.snaps.get(snap_key).cloned() else {
                continue;
            };
            if let Some(issue) = self.check_snap_closure(&snap, false) {
                any_live_failed = true;
                let eviction_id = issue.eviction_id;
                let detail = issue.detail.clone();
                let failure = issue.failure;
                let drop_reason = issue.drop_reason;
                let asset = issue.asset;
                fallback_chain.push(Self::candidate_report(
                    snap.key,
                    snap.anchor_page,
                    snap.block_idx,
                    snap.token_end,
                    Some(failure),
                    drop_reason,
                    eviction_id,
                    Some(asset),
                    detail,
                ));
                let reason = drop_reason.unwrap_or(DropReason::DanglingDuringRestore);
                let _ = self.invalidate_snapshot(snap.key, reason);
                continue;
            }
            let Some(lease_id) = self.lease_snapshot(snap.key).unwrap_or(None) else {
                any_live_failed = true;
                fallback_chain.push(Self::candidate_report(
                    snap.key,
                    snap.anchor_page,
                    snap.block_idx,
                    snap.token_end,
                    Some(RestoreFailure::InvalidClosure),
                    None,
                    None,
                    Some(RecordKey::snap(snap.key)),
                    "lease acquisition failed".into(),
                ));
                continue;
            };
            let lease = self.leases.get(&lease_id).cloned().expect("lease inserted");
            let mut verify = self.verify_lease_assets(&lease);
            let mut transient_attempts = 0usize;
            while let Err(VerifyFailure::Transient(_, _)) = &verify {
                if transient_attempts >= 2 {
                    break;
                }
                transient_attempts += 1;
                std::thread::yield_now();
                verify = self.verify_lease_assets(&lease);
            }
            match verify {
                Ok(()) => {
                    // Compute tier counts before releasing.
                    let mut from_gpu = 0usize;
                    let mut from_ram = 0usize;
                    let mut from_disk = 0usize;
                    for k in &lease.keys {
                        if k.kind != RecordKind::Page {
                            continue;
                        }
                        if let Some(n) = self.tree.node(k.hash) {
                            if n.loc.gpu.is_some() {
                                from_gpu += 1;
                            } else if n.loc.ram {
                                from_ram += 1;
                            } else {
                                from_disk += 1;
                            }
                        }
                    }
                    let returned_lease = if hold_lease {
                        Some(lease_id)
                    } else {
                        self.release_lease(lease_id);
                        None
                    };
                    // Touch selected snap + chain recency (recency independent
                    // of transfer pins; pins were separate lease counters).
                    let touch = self.tick;
                    if let Some(s) = self.snaps.get_mut(&snap.key) {
                        s.touch = touch;
                    }
                    if let Some(chain) = self.tree.chain_of(snap.anchor_page) {
                        for p in &chain {
                            if let Some(n) = self.tree.node_mut(*p) {
                                n.touch = touch;
                                n.comp_mut(super::components::ComponentKind::Full).last_use = touch;
                            }
                        }
                    }
                    selected = Some(snap.key);
                    let idx = snap.block_idx as usize;
                    let mut chain = self
                        .tree
                        .chain_of(snap.anchor_page)
                        .unwrap_or_default();
                    let mut touch_keys: Vec<RecordKey> = Vec::new();
                    touch_keys.push(RecordKey::snap(snap.key));
                    for p in chain.drain(..) {
                        touch_keys.push(RecordKey::page(p));
                    }
                    // Persist recency seq in SQLite only on disk restores:
                    // pure VRAM/RAM hits must never stall the GPU scheduler
                    // thread with a synchronous FULL fsync.
                    let mut touches: Vec<(RecordKey, u64)> = Vec::new();
                    for k in &touch_keys {
                        if self.has_disk_slot(*k) {
                            let s = self.next_seq;
                            self.next_seq += 1;
                            touches.push((*k, s));
                        }
                    }
                    if !self.in_memory && from_disk > 0 && !touches.is_empty() {
                        let _ = self.commit_db(&[], &[], &[], &touches, &[]);
                    }
                    // Update stored seq fields for touched records.
                    for (k, seq) in &touches {
                        match k.kind {
                            RecordKind::Page => {
                                if let Some(n) = self.tree.node_mut(k.hash) {
                                    if let Some(d) = n.loc.disk.as_mut() {
                                        d.seq = *seq;
                                    }
                                }
                            }
                            RecordKind::Snap => {
                                if let Some(s) = self.snaps.get_mut(&k.hash) {
                                    if let Some(d) = s.loc.disk.as_mut() {
                                        d.seq = *seq;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let effective = (idx + 1) * self.ns.page_tokens as usize;
                    // Insert evicted deeper candidates for diagnostics before
                    // the selected snapshot.
                    let mut all_fallback = fallback_chain.clone();
                    for ev in &evicted_all {
                        if ev.block_idx as usize > idx {
                            all_fallback.push(ev.clone());
                        }
                    }
                    if let (Some(dm), Some(page)) = (
                        walk.deepest_matching_page_idx,
                        walk.deepest_matching_page_idx
                            .and_then(|i| prompt.get(i).copied()),
                    ) {
                        if dm > idx {
                            let existing = all_fallback.clone();
                            for c in self.absent_candidates_at(dm, page, &existing) {
                                if !all_fallback
                                    .iter()
                                    .any(|e| e.snap == c.snap && e.block_idx == c.block_idx)
                                {
                                    all_fallback.push(c);
                                }
                            }
                        }
                    }
                    let truncated = any_live_failed || !all_fallback.is_empty();
                    let first_failure = all_fallback.first().cloned();
                    if truncated {
                        self.counters.restores_truncated += 1;
                    }
                    if any_live_failed {
                        self.counters.restore_fallbacks += 1;
                        let reason = all_fallback.first().and_then(|c| c.failure);
                        self.bump_restore_reason(true, reason);
                        self.bump_restore_reason(false, reason);
                    }
                    self.counters.restores_ok += 1;
                    self.bump_version();
                    let eviction_id = all_fallback
                        .iter()
                        .find_map(|c| c.eviction_id)
                        .or(walk.eviction_id);
                    let report = RestoreReport {
                        correlation_id: self.state_version,
                        initial_deepest_candidate: initial_deepest,
                        selected,
                        fallback_chain: all_fallback,
                        final_reason: if truncated {
                            "ok_after_fallback".to_string()
                        } else {
                            "ok".to_string()
                        },
                        effective_tokens: effective,
                        structural_tokens: structural_tokens.max(effective),
                        truncated,
                        missing_asset: first_failure.as_ref().and_then(|c| c.missing_asset),
                        drop_reason: first_failure.as_ref().and_then(|c| c.drop_reason),
                        first_unmatched_page_idx: walk.first_unmatched_page_idx,
                        first_unmatched_token_pos: walk.first_unmatched_token_pos,
                        deepest_matching_page_idx: walk.deepest_matching_page_idx,
                        structural_stop_reason: walk.structural_stop_reason,
                        structural_stop_drop_reason: walk.structural_stop_drop_reason,
                        structural_stop_asset: walk.structural_stop_asset,
                        deepest_usable_snapshot: selected,
                        deepest_usable_page_idx: Some(idx),
                        deepest_usable_tokens: effective,
                        eviction_id,
                        lease: returned_lease,
                        pages_from_gpu: from_gpu,
                        pages_from_ram: from_ram,
                        pages_from_disk: from_disk,
                        tail_blocks_needed: snap.tail_deps.len(),
                    };
                    self.record_restore_diag_counts(&report);
                    return report;
                }
                Err(VerifyFailure::Transient(asset, msg)) => {
                    self.release_lease(lease_id);
                    transient = Some((asset, msg));
                    break;
                }
                Err(VerifyFailure::Invalid(asset, failure, drop_reason, detail)) => {
                    self.release_lease(lease_id);
                    any_live_failed = true;
                    let eviction_id = drop_reason
                        .and_then(|_| self.graves.get(&asset).map(Grave::eviction_id))
                        .or(walk.eviction_id);
                    fallback_chain.push(Self::candidate_report(
                        snap.key,
                        snap.anchor_page,
                        snap.block_idx,
                        snap.token_end,
                        Some(failure),
                        drop_reason,
                        eviction_id,
                        Some(asset),
                        detail,
                    ));
                    let _ = self.invalidate_snapshot(snap.key, DropReason::DanglingDuringRestore);
                }
                Err(VerifyFailure::Corrupt(asset, err)) => {
                    self.release_lease(lease_id);
                    any_live_failed = true;
                    let reason = match &err {
                        BlobReadError::Missing => DropReason::MissingFile,
                        _ => DropReason::Corrupt,
                    };
                    let failure = RestoreFailure::Corrupt;
                    let eviction_id = self.graves.get(&asset).map(Grave::eviction_id);
                    fallback_chain.push(Self::candidate_report(
                        snap.key,
                        snap.anchor_page,
                        snap.block_idx,
                        snap.token_end,
                        Some(failure),
                        Some(reason),
                        eviction_id,
                        Some(asset),
                        format!("payload verify failed: {}", err.as_str()),
                    ));
                    // Atomically reconcile bad asset row + invalidate snapshot
                    // and unreachable pages, then re-plan on remaining
                    // candidates (real invalidation, no fixed ladder).
                    let snap_reason = if self.snaps.get(&snap.key).and_then(|s| s.loc.disk).is_some() {
                        let _ = self.remove_records_atomically(
                            &[(asset, reason), (RecordKey::snap(snap.key), reason)],
                        );
                        reason
                    } else {
                        let _ = self.remove_records_atomically(&[(asset, reason)]);
                        if let Some(s) = self.snaps.get_mut(&snap.key) {
                            s.drop = Some(reason);
                        }
                        self.snaps.remove(&snap.key);
                        reason
                    };
                    let _ = snap_reason;
                    let _ = self.gc_orphans_now(reason);
                    // Rebuild candidate list because invalidation changed state.
                    let (new_live, _) = self.collect_candidates(prompt);
                    // Continue looping over any remaining live candidates via
                    // recursive replay of the remaining tail below.
                    let remaining: Vec<BlockKey> = new_live
                        .into_iter()
                        .filter(|k| {
                            *k != snap.key
                                && self
                                    .snaps
                                    .get(k)
                                    .is_some_and(|s| s.block_idx <= snap.block_idx)
                        })
                        .collect();
                    if !remaining.is_empty() {
                        let sub = self.restore_inner(prompt, hold_lease);
                        let mut merged: RestoreReport = sub;
                        merged.initial_deepest_candidate = initial_deepest;
                        merged.structural_tokens = structural_tokens.max(merged.structural_tokens);
                        merged.first_unmatched_page_idx = walk.first_unmatched_page_idx;
                        merged.first_unmatched_token_pos = walk.first_unmatched_token_pos;
                        merged.deepest_matching_page_idx = walk.deepest_matching_page_idx;
                        merged.structural_stop_reason = walk.structural_stop_reason;
                        merged.structural_stop_drop_reason = walk.structural_stop_drop_reason;
                        merged.structural_stop_asset = walk.structural_stop_asset;
                        let mut chain = fallback_chain;
                        chain.append(&mut merged.fallback_chain);
                        merged.fallback_chain = chain;
                        merged.missing_asset = merged
                            .fallback_chain
                            .first()
                            .and_then(|c| c.missing_asset);
                        merged.drop_reason = merged
                            .fallback_chain
                            .first()
                            .and_then(|c| c.drop_reason);
                        merged.eviction_id = merged
                            .fallback_chain
                            .iter()
                            .find_map(|c| c.eviction_id)
                            .or(walk.eviction_id);
                        merged.truncated = true;
                        if merged.final_reason == "ok" {
                            merged.final_reason = "ok_after_fallback".into();
                        }
                        return merged;
                    }
                    continue;
                }
            }
        }
        if let Some((asset, _msg)) = transient {
            let report = RestoreReport {
                correlation_id: self.state_version,
                initial_deepest_candidate: initial_deepest,
                selected: None,
                fallback_chain,
                final_reason: "transient_error".into(),
                effective_tokens: 0,
                structural_tokens,
                truncated: false,
                missing_asset: Some(asset),
                drop_reason: None,
                first_unmatched_page_idx: walk.first_unmatched_page_idx,
                first_unmatched_token_pos: walk.first_unmatched_token_pos,
                deepest_matching_page_idx: walk.deepest_matching_page_idx,
                structural_stop_reason: walk.structural_stop_reason,
                structural_stop_drop_reason: walk.structural_stop_drop_reason,
                structural_stop_asset: walk.structural_stop_asset,
                deepest_usable_snapshot: None,
                deepest_usable_page_idx: None,
                deepest_usable_tokens: 0,
                eviction_id: walk.eviction_id,
                lease: None,
                pages_from_gpu: 0,
                pages_from_ram: 0,
                pages_from_disk: 0,
                tail_blocks_needed: 0,
            };
            return report;
        }
        // No live candidate succeeded. Provide evicted attribution when no
        // live snapshots matched at all.
        let selected_idx = -1i64;
        for ev in evicted_all {
            if ev.block_idx as i64 > selected_idx {
                fallback_chain.push(ev);
            }
        }
        let first_failure = fallback_chain.first().cloned();
        let final_reason = if fallback_chain.is_empty() {
            "no_snap_match".to_string()
        } else {
            "snap_missing_dependency".to_string()
        };
        if selected.is_none() && any_live_failed {
            self.counters.restore_fallbacks += 1;
            let reason = first_failure.as_ref().and_then(|c| c.failure);
            self.bump_restore_reason(true, reason);
        }
        if !fallback_chain.is_empty() {
            self.counters.restores_truncated += 1;
            let reason = fallback_chain.first().and_then(|c| c.failure);
            self.bump_restore_reason(false, reason);
        }
        let truncated = !fallback_chain.is_empty();
        let eviction_id = fallback_chain
            .iter()
            .find_map(|c| c.eviction_id)
            .or(walk.eviction_id);
        let report = RestoreReport {
            correlation_id: self.state_version,
            initial_deepest_candidate: initial_deepest,
            selected: None,
            fallback_chain,
            final_reason,
            effective_tokens: 0,
            structural_tokens,
            truncated,
            missing_asset: first_failure.as_ref().and_then(|c| c.missing_asset),
            drop_reason: first_failure.as_ref().and_then(|c| c.drop_reason),
            first_unmatched_page_idx: walk.first_unmatched_page_idx,
            first_unmatched_token_pos: walk.first_unmatched_token_pos,
            deepest_matching_page_idx: walk.deepest_matching_page_idx,
            structural_stop_reason: walk.structural_stop_reason,
            structural_stop_drop_reason: walk.structural_stop_drop_reason,
            structural_stop_asset: walk.structural_stop_asset,
            deepest_usable_snapshot: None,
            deepest_usable_page_idx: None,
            deepest_usable_tokens: 0,
            eviction_id,
            lease: None,
            pages_from_gpu: 0,
            pages_from_ram: 0,
            pages_from_disk: 0,
            tail_blocks_needed: 0,
        };
        self.record_restore_diag_counts(&report);
        report
    }
}
