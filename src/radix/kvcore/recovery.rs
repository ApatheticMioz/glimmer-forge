//! Startup recovery from SQLite + content-addressed files.
//!
//! No journal replay: SQLite is authoritative for durable rows/totals and
//! `blobs/` is the payload evidence. Startup:
//! 1. discards any `Writing` rows (uncommitted reservations),
//! 2. validates durable rows against files (missing/size-mismatch -> drop row
//!    + grave; totally lazy CRC verification happens on read/restore),
//! 3. validates page chains and durable snapshot closures, dropping orphan
//!    snapshots/tails/pages (delete wins),
//! 4. sweeps stale `*.tmp*` files and orphan `.bin` files,
//! 5. recomputes/validates totals and evicts if a smaller cap is configured,
//! 6. marks the state machine ready only after all of this succeeds.

use super::components::ComponentKind;
use super::db::PersistedRow;
use super::files::{blob_path, sweep_blob_dir};
use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RecoveryReport {
    pub writing_reset: u64,
    pub rows_dropped_missing_file: u64,
    pub rows_dropped_corrupt_file: u64,
    pub orphan_pages: u64,
    pub orphan_snaps: u64,
    pub orphan_tails: u64,
    pub temp_removed: u64,
    pub orphan_files_removed: u64,
    pub totals_repaired: bool,
    pub evicted_over_cap: u64,
    pub graves_loaded: u64,
    pub used_bytes: u64,
    pub rows_loaded: u64,
}

pub(crate) fn recover(machine: &mut CacheStateMachine) -> Result<()> {
    let mut report = RecoveryReport::default();
    let snap = machine.db.load_snapshot()?;
    let db_used_before = snap.used_bytes;
    machine.graves.clear();
    for g in &snap.graves {
        machine.graves.insert(g.key, g.clone());
    }
    report.graves_loaded = snap.graves.len() as u64;
    let mut max_seq = snap.graves.iter().map(|g| g.seq).max().unwrap_or(0);
    let mut max_gen = 0u64;
    for r in &snap.rows {
        max_seq = max_seq.max(r.seq);
        max_gen = max_gen.max(r.generation);
    }

    let mut deletes: Vec<RecordKey> = Vec::new();
    let mut graves: Vec<Grave> = Vec::new();
    let make_grave = |key: RecordKey, reason: DropReason, seq: &mut u64, graves: &mut Vec<Grave>| {
        let g = Grave {
            key,
            reason,
            block_idx: 0,
            token_end: 0,
            lineage: String::new(),
            seq: *seq,
        };
        *seq += 1;
        graves.push(g);
    };

    // 1. Discard Writing rows (uncommitted reservations) and invalid phase.
    let mut durable_rows: Vec<PersistedRow> = Vec::new();
    for row in snap.rows {
        if row.phase == DiskPhase::Writing {
            report.writing_reset += 1;
            deletes.push(row.key());
            continue;
        }
        durable_rows.push(row);
    }

    // 2. Validate durable rows against files (existence + exact size).
    let mut present_rows: Vec<PersistedRow> = Vec::new();
    for row in durable_rows {
        let path = blob_path(&machine.base_dir, row.kind, row.hash);
        match std::fs::metadata(&path) {
            Ok(meta) if meta.len() == row.bytes => present_rows.push(row),
            Ok(_) => {
                report.rows_dropped_corrupt_file += 1;
                deletes.push(row.key());
                make_grave(row.key(), DropReason::Corrupt, &mut max_seq, &mut graves);
            }
            Err(_) => {
                report.rows_dropped_missing_file += 1;
                deletes.push(row.key());
                make_grave(row.key(), DropReason::MissingFile, &mut max_seq, &mut graves);
            }
        }
    }

    // Split rows by kind.
    let mut page_rows: Vec<PersistedRow> = Vec::new();
    let mut snap_rows: Vec<PersistedRow> = Vec::new();
    let mut tail_rows: Vec<PersistedRow> = Vec::new();
    for row in present_rows {
        match row.kind {
            RecordKind::Page => page_rows.push(row),
            RecordKind::Snap => snap_rows.push(row),
            _ => tail_rows.push(row),
        }
    }
    page_rows.sort_by_key(|r| (r.block_idx, r.hash));
    let mut page_map: BTreeMap<BlockKey, PersistedRow> =
        page_rows.iter().cloned().map(|r| (r.hash, r)).collect();
    let mut child_count: HashMap<BlockKey, usize> = HashMap::new();
    for row in &page_rows {
        if let Some(p) = row.parent {
            *child_count.entry(p).or_default() += 1;
        }
    }
    let page_tokens = machine.ns.page_tokens as usize;

    // 3a. Validate page chains; drop invalid/orphan pages.
    let all_page_keys: BTreeSet<BlockKey> = page_map.keys().copied().collect();
    let mut valid_pages: BTreeSet<BlockKey> = BTreeSet::new();
    for row in &page_rows {
        let mut cur = Some(row.hash);
        let mut ok = true;
        let mut seen: HashSet<BlockKey> = HashSet::new();
        while let Some(h) = cur {
            if !seen.insert(h) {
                ok = false;
                break;
            }
            let Some(r) = page_map.get(&h) else {
                ok = false;
                break;
            };
            if r.block_len == 0
                || r.block_len as usize > page_tokens
                || ((r.block_len as usize) < page_tokens
                    && child_count.get(&r.hash).copied().unwrap_or(0) > 0)
            {
                ok = false;
                break;
            }
            match r.parent {
                Some(p) => {
                    let Some(pr) = page_map.get(&p) else {
                        ok = false;
                        break;
                    };
                    if pr.block_idx + 1 != r.block_idx || !all_page_keys.contains(&p) {
                        ok = false;
                        break;
                    }
                    cur = Some(p);
                }
                None => {
                    if r.block_idx != 0 {
                        ok = false;
                    }
                    break;
                }
            }
        }
        if ok {
            valid_pages.insert(row.hash);
        }
    }
    // A page is valid only if all ancestors are valid too.
    loop {
        let mut changed = false;
        let keys: Vec<BlockKey> = valid_pages.iter().copied().collect();
        for h in keys {
            if let Some(r) = page_map.get(&h) {
                if let Some(p) = r.parent {
                    if !valid_pages.contains(&p) {
                        valid_pages.remove(&h);
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    for row in &page_rows {
        if !valid_pages.contains(&row.hash) {
            report.orphan_pages += 1;
            deletes.push(row.key());
            // Preserve useful metadata if possible.
            let mut g = Grave {
                key: row.key(),
                reason: DropReason::Corrupt,
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                seq: max_seq,
            };
            max_seq += 1;
            if let Some(g_ref) = machine.graves.get(&row.key()) {
                g = g_ref.clone();
            }
            graves.push(g);
            page_map.remove(&row.hash);
        }
    }
    // Insert valid pages into the tree (ascending parent order).
    for row in &page_rows {
        if !valid_pages.contains(&row.hash) {
            continue;
        }
        let disk = DiskSlot::durable(row.bytes, row.generation, row.seq, row.crc32);
        machine
            .tree
            .insert_page(
                row.hash,
                row.parent,
                row.block_idx,
                row.block_len,
                &row.lineage,
                row.token_end,
                row.seq,
            )
            .map_err(|e| anyhow::anyhow!("recovering page {:?}: {e:?}", row.hash))?;
        if let Some(node) = machine.tree.node_mut(row.hash) {
            node.loc = Loc {
                gpu: None,
                ram: false,
                disk: Some(disk),
            };
            let full = node.comp_mut(ComponentKind::Full);
            full.present = true;
            full.tombstoned = false;
            full.bytes = row.bytes;
            full.last_use = row.seq;
        }
        report.rows_loaded += 1;
    }

    machine.snap_closure_expected.clear();
    // 3b. Validate tail rows: anchor page must exist/valid, key must re-derive
    //     from (kind/component, anchor, exact range), and metadata must be sane.
    let mut valid_tails: BTreeSet<BlockKey> = BTreeSet::new();
    for row in &tail_rows {
        let anchor_ok = row.anchor.is_some_and(|a| machine.tree.contains(a));
        let anchor_parent_chain_ok = row
            .anchor
            .and_then(|a| machine.tree.chain_of(a))
            .is_some();
        let comp = super::closure::tail_component_for_kind(row.kind);
        // Stored manifest entries never launder a stale key: the row hash
        // must always re-derive canonically from (component, anchor, range).
        let key_binding_ok = match (comp, row.anchor) {
            (Some(c), Some(a)) => {
                row.kind.is_tail()
                    && row.range_start < row.range_end
                    && row.token_end > 0
                    && row.bytes > 0
                    && machine.ns.tail_key(c, a, row.range_start, row.range_end) == row.hash
            }
            _ => false,
        };
        if !anchor_ok || !anchor_parent_chain_ok || !key_binding_ok || row.phase != DiskPhase::Durable {
            report.orphan_tails += 1;
            deletes.push(row.key());
            let g = Grave {
                key: row.key(),
                reason: DropReason::Corrupt,
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                seq: max_seq,
            };
            max_seq += 1;
            graves.push(g.clone());
            machine.graves.insert(g.key, g);
            continue;
        }
        let disk = DiskSlot::durable(row.bytes, row.generation, row.seq, row.crc32);
        machine.tails.insert(
            row.hash,
            TailRecord {
                key: row.hash,
                kind: row.kind,
                anchor_page: row.anchor.unwrap(),
                range_start: row.range_start,
                range_end: row.range_end,
                lineage: row.lineage.clone(),
                token_end: row.token_end,
                bytes: row.bytes,
                loc: Loc {
                    gpu: None,
                    ram: false,
                    disk: Some(disk),
                },
                pins: 0,
                lease: 0,
                touch: row.seq,
                drop: None,
            },
        );
        valid_tails.insert(row.hash);
        if let Some(node) = machine.tree.node_mut(row.anchor.unwrap()) {
            let comp = match row.kind {
                RecordKind::SwaTail => Some(ComponentKind::Swa),
                RecordKind::DraftTail => Some(ComponentKind::Draft),
                RecordKind::StateCheckpoint => Some(ComponentKind::State),
                _ => None,
            };
            if let Some(comp) = comp {
                let c = node.comp_mut(comp);
                c.present = true;
                c.tombstoned = false;
                c.last_use = row.seq;
                c.tail_key = Some(row.hash);
                c.bytes = row.bytes;
            }
        }
        report.rows_loaded += 1;
    }

    // Build snapshot tail dependency map from DB.
    let mut deps_by_snap: BTreeMap<BlockKey, Vec<BlockKey>> = BTreeMap::new();
    for (snap_key, tail_key) in &snap.snap_tail_deps {
        deps_by_snap.entry(*snap_key).or_default().push(*tail_key);
    }
    // 3c. Validate durable snapshots: complete page chain + complete durable
    //     tail deps. Load the persisted canonical closure metadata so every
    //     restore/admission check can enforce the exact admitted closure.
    //     The payload requirement marker (when present) independently carries
    //     the admitted component mask so DB row mask tampering alone cannot
    //     collapse a tail-bearing snapshot to an empty closure.
    let mut snap_payload_masks: BTreeMap<BlockKey, Result<Option<u32>, String>> =
        BTreeMap::new();
    for row in &snap_rows {
        if row.bytes < 16 {
            snap_payload_masks.insert(row.hash, Ok(None));
            continue;
        }
        let path = blob_path(&machine.base_dir, RecordKind::Snap, row.hash);
        let decoded = match std::fs::read(&path) {
            Ok(payload) if payload.len() as u64 == row.bytes => {
                super::window::decode_snap_payload_mask(&payload)
            }
            Ok(_) => Err("snapshot payload size mismatch".into()),
            Err(e) => Err(format!("snapshot payload unreadable: {e}")),
        };
        snap_payload_masks.insert(row.hash, decoded);
    }
    for row in &snap_rows {
        let anchor = row.anchor.unwrap_or(BlockKey::ZERO);
        let chain = machine.tree.chain_of(anchor);
        let chain_ok = chain
            .as_ref()
            .is_some_and(|c| c.len() as u32 == row.block_idx + 1);
        let mut deps = deps_by_snap.get(&row.hash).cloned().unwrap_or_default();
        deps.sort();
        deps.dedup();
        let payload_mask_res = snap_payload_masks
            .get(&row.hash)
            .cloned()
            .unwrap_or(Ok(None));
        let payload_mask = match payload_mask_res {
            Ok(m) => m,
            Err(_) => {
                machine.snap_closure_expected.remove(&row.hash);
                report.orphan_snaps += 1;
                deletes.push(row.key());
                let g = Grave {
                    key: row.key(),
                    reason: DropReason::Corrupt,
                    block_idx: row.block_idx,
                    token_end: row.token_end,
                    lineage: row.lineage.clone(),
                    seq: max_seq,
                };
                max_seq += 1;
                graves.push(g.clone());
                machine.graves.insert(g.key, g);
                continue;
            }
        };
        let stored_entries = snap.snap_closures.get(&row.hash);
        // The persisted `closure_mask` is one evidence input only (like the
        // payload marker), never sole authority: it is OR'd with the marker
        // and still must be corroborated by a derivation that matches the
        // stored closure below. Without it, deleting every deps/manifest/
        // tail row would launder a tail-bearing snapshot into an empty
        // closure. Zeroing it alone still fails closed via the other
        // evidence sources (stored entries, tail rows, page components).
        let evidence_mask = payload_mask.unwrap_or(0) | row.closure_mask;
        let required_mask = if chain_ok {
            let chain_ref = chain.as_ref().expect("chain_ok");
            let pre = SnapRecord {
                key: row.hash,
                anchor_page: anchor,
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                tier: row.tier.unwrap_or(SnapTier::Reply),
                bytes: row.bytes,
                tail_deps: deps.clone(),
                closure_mask: 0,
                loc: Loc { gpu: None, ram: false, disk: None },
                pins: 0,
                lease: 0,
                touch: row.seq,
                drop: None,
            };
            machine.evidenced_closure_mask(
                &pre,
                chain_ref,
                &deps,
                stored_entries.map(|v| v.as_slice()),
                Some(evidence_mask),
            )
        } else {
            0
        };
        let derived_expected = if chain_ok {
            let chain_ref = chain.as_ref().expect("chain_ok");
            machine
                .derive_expected_closure_at(
                    anchor,
                    row.token_end,
                    chain_ref,
                    required_mask,
                    row.token_end,
                )
                .ok()
        } else {
            None
        };
        // An absent manifest implies an empty closure only when the
        // evidence-derived mask is also empty (no tail rows, stored entries
        // or payload marker for this chain). A tails-stripped snapshot whose
        // tails/marker still evidence a non-zero mask is rejected here, and
        // a zeroed persisted `closure_mask` cannot manufacture that emptiness.
        let manifest_match = match snap.snap_tail_manifests.get(&row.hash) {
            Some(expected) => *expected == deps,
            None => deps.is_empty() && required_mask == 0,
        };
        let closure_match = match (stored_entries, &derived_expected) {
            (Some(stored), Some(expected)) => {
                let mut stored_sorted = stored.clone();
                stored_sorted.sort_by_key(|e| (e.key, e.kind));
                stored_sorted.iter().all(|e| machine.closure_entry_canonical(e))
                    && stored_sorted == *expected
            }
            (None, Some(expected)) => expected.is_empty() && required_mask == 0,
            (_, None) => false,
        };
        let deps_present = deps.iter().all(|t| valid_tails.contains(t));
        let coherent = if chain_ok && manifest_match
            && closure_match
            && deps_present
        {
            let candidate = SnapRecord {
                key: row.hash,
                anchor_page: anchor,
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                tier: row.tier.unwrap_or(SnapTier::Reply),
                bytes: row.bytes,
                tail_deps: deps.clone(),
                closure_mask: required_mask,
                loc: Loc { gpu: None, ram: false, disk: None },
                pins: 0,
                lease: 0,
                touch: row.seq,
                drop: None,
            };
            machine.check_snap_closure_impl(&candidate, true, false, false).is_none()
        } else {
            false
        };
        let deps_ok = manifest_match && closure_match && deps_present && coherent;
        if row.phase != DiskPhase::Durable || !chain_ok || !deps_ok {
            machine.snap_closure_expected.remove(&row.hash);
            report.orphan_snaps += 1;
            deletes.push(row.key());
            let g = Grave {
                key: row.key(),
                reason: if !chain_ok {
                    DropReason::DanglingDuringRestore
                } else {
                    DropReason::Corrupt
                },
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                seq: max_seq,
            };
            max_seq += 1;
            graves.push(g.clone());
            machine.graves.insert(g.key, g);
            continue;
        }
        let disk = DiskSlot::durable(row.bytes, row.generation, row.seq, row.crc32);
        if let Some(expected) = derived_expected {
            machine.snap_closure_expected.insert(row.hash, expected);
        }
        machine.snaps.insert(
            row.hash,
            SnapRecord {
                key: row.hash,
                anchor_page: anchor,
                block_idx: row.block_idx,
                token_end: row.token_end,
                lineage: row.lineage.clone(),
                tier: row.tier.unwrap_or(SnapTier::Reply),
                bytes: row.bytes,
                tail_deps: deps,
                closure_mask: required_mask,
                loc: Loc {
                    gpu: None,
                    ram: false,
                    disk: Some(disk),
                },
                pins: 0,
                lease: 0,
                touch: row.seq,
                drop: None,
            },
        );
        report.rows_loaded += 1;
    }

    // Persist deletions/graves/recomputed totals in one transaction.
    for g in &graves {
        machine.graves.insert(g.key, g.clone());
    }
    if !deletes.is_empty() || !graves.is_empty() {
        machine
            .db
            .apply(&[], &[], &deletes, &[], &graves, machine.cfg.grave_cap)?;
    }

    // 4. Sweep temp + orphan payload files.
    let mut referenced: Vec<PathBuf> = Vec::new();
    for node in machine.tree.nodes() {
        if node.loc.disk.is_some() {
            referenced.push(blob_path(&machine.base_dir, RecordKind::Page, node.key));
        }
    }
    for s in machine.snaps.values() {
        if s.loc.disk.is_some() {
            referenced.push(blob_path(&machine.base_dir, RecordKind::Snap, s.key));
        }
    }
    for t in machine.tails.values() {
        if t.loc.disk.is_some() {
            referenced.push(blob_path(&machine.base_dir, t.kind, t.key));
        }
    }
    let (temps, orphans) = sweep_blob_dir(&machine.base_dir, &referenced)?;
    report.temp_removed = temps;
    report.orphan_files_removed = orphans;

    // 5. Validate totals against the single ledger; DB apply above already
    //    recomputed totals from remaining rows.
    let (db_used, db_reserved) = machine.db.totals()?;
    let ledger_used = machine.used_bytes();
    let ledger_reserved = machine.reserved_bytes();
    if db_used != ledger_used || db_reserved != ledger_reserved {
        // Recompute once from rows and assert.
        machine.db.apply(&[], &[], &[], &[], &[], machine.cfg.grave_cap)?;
        let (du, dr) = machine.db.totals()?;
        if du != ledger_used || dr != ledger_reserved {
            bail!(
                "recovery totals mismatch: db=({du},{dr}) ledger=({ledger_used},{ledger_reserved})"
            );
        }
    }
    report.totals_repaired = db_used_before != ledger_used
        || snap.reserved_bytes != ledger_reserved
        || !deletes.is_empty()
        || !graves.is_empty();

    // Drop durable pages/tails outside retained snapshot closure, pins or
    // leases (startup pins are gone). This keeps the no-orphan invariant.
    let _ = machine.gc_orphans_now(DropReason::Explicit)?;
    report.used_bytes = machine.used_bytes();

    // 6. Shrunk-cap eviction over durable rows while preserving closure.
    let mut guard = 0usize;
    while machine.used_bytes() > machine.cfg.cap_bytes {
        guard += 1;
        if guard > 1_000_000 {
            bail!("recovery over-cap eviction did not converge");
        }
        let empty = BTreeSet::new();
        match machine.plan_space(0, &empty) {
            Ok(victims) if !victims.is_empty() => {
                report.evicted_over_cap += victims.len() as u64;
                machine.apply_victims_commit(&victims, Vec::new(), &[], Vec::new(), Vec::new())?;
            }
            _ => break,
        }
    }

    // Restore monotonic counters.
    machine.next_seq = max_seq.max(1);
    machine.next_gen = max_gen.max(1) + 1;
    machine.tick = machine.next_seq;
    machine.ready = false;
    report.used_bytes = machine.used_bytes();
    machine.recovery = report;
    machine.bump_version();
    Ok(())
}
