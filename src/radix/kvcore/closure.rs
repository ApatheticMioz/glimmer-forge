//! Snapshot tail-dependency coherence validation.

use super::components::ComponentKind;
use super::keys::BlockKey;
use super::machine::CacheStateMachine;
use super::records::*;
use super::window::{
    canonical_tail_range, DRAFT_PAGE_TOKENS, SWA_PAGE_TOKENS, SWA_RING_TOKENS,
};
use crate::dflash::DF_RING_CAP;

pub(crate) const CLOSURE_ALL_MASK: u32 = 1 | 2 | 4;

pub(crate) fn closure_mask_bit(kind: RecordKind) -> u32 {
    match kind {
        RecordKind::SwaTail => 1,
        RecordKind::DraftTail => 2,
        RecordKind::StateCheckpoint => 4,
        _ => 0,
    }
}

fn kinds_in_bits(mask: u32) -> u32 {
    mask & CLOSURE_ALL_MASK
}

fn mask_has(mask: u32, kind: RecordKind) -> bool {
    mask & closure_mask_bit(kind) != 0
}

/// Canonical metadata of one expected tail dependency, persisted in the
/// snapshot's closure manifest. Bind key + kind + anchor + range + token_end
/// so recovery can reject range/anchor/key metadata tampering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosureEntry {
    pub key: BlockKey,
    pub kind: RecordKind,
    pub anchor: BlockKey,
    pub range_start: u32,
    pub range_end: u32,
    pub token_end: usize,
}

const CLOSURE_ENTRY_LEN: usize = 16 + 1 + 16 + 4 + 4 + 8;

pub fn encode_closure_entries(entries: &[ClosureEntry]) -> Vec<u8> {
    let mut sorted = entries.to_vec();
    sorted.sort_by_key(|e| (e.key, e.kind));
    let mut out = Vec::with_capacity(sorted.len() * CLOSURE_ENTRY_LEN);
    for e in &sorted {
        out.extend_from_slice(&e.key.to_bytes());
        out.push(e.kind as u8);
        out.extend_from_slice(&e.anchor.to_bytes());
        out.extend_from_slice(&e.range_start.to_le_bytes());
        out.extend_from_slice(&e.range_end.to_le_bytes());
        out.extend_from_slice(&(e.token_end as u64).to_le_bytes());
    }
    out
}

pub fn decode_closure_entries(bytes: &[u8]) -> Option<Vec<ClosureEntry>> {
    if !bytes.len().is_multiple_of(CLOSURE_ENTRY_LEN) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / CLOSURE_ENTRY_LEN);
    for chunk in bytes.chunks_exact(CLOSURE_ENTRY_LEN) {
        let key = BlockKey::from_bytes(chunk[0..16].try_into().ok()?);
        let kind = RecordKind::from_i64(chunk[16] as i64)?;
        if !kind.is_tail() {
            return None;
        }
        let anchor = BlockKey::from_bytes(chunk[17..33].try_into().ok()?);
        let range_start = u32::from_le_bytes(chunk[33..37].try_into().ok()?);
        let range_end = u32::from_le_bytes(chunk[37..41].try_into().ok()?);
        let token_end = u64::from_le_bytes(chunk[41..49].try_into().ok()?) as usize;
        out.push(ClosureEntry { key, kind, anchor, range_start, range_end, token_end });
    }
    out.sort_by_key(|e| (e.key, e.kind));
    Some(out)
}

pub(crate) fn tail_component_for_kind(kind: RecordKind) -> Option<u8> {
    match kind {
        RecordKind::SwaTail => Some(ComponentKind::Swa.as_u8()),
        RecordKind::DraftTail => Some(ComponentKind::Draft.as_u8()),
        RecordKind::StateCheckpoint => Some(ComponentKind::State.as_u8()),
        _ => None,
    }
}

impl CacheStateMachine {
    pub(crate) fn closure_mask_for_deps(&self, deps: &[BlockKey]) -> u32 {
        let mut mask = 0u32;
        for dep in deps {
            if let Some(rec) = self.tails.get(dep) {
                mask |= closure_mask_bit(rec.kind);
            }
        }
        mask
    }

    pub(crate) fn closure_entry_canonical(&self, e: &ClosureEntry) -> bool {
        let Some(comp) = tail_component_for_kind(e.kind) else {
            return false;
        };
        e.range_start < e.range_end
            && e.token_end > 0
            && self.ns.tail_key(comp, e.anchor, e.range_start, e.range_end) == e.key
    }

    /// Canonical `token_end` for a paged (SWA/Draft) closure entry at a
    /// snapshot horizon: the end of the entry's page, clamped to the
    /// horizon. A stored entry whose `token_end` does not satisfy this
    /// under the canonical page size is geometrically impossible and must
    /// not be able to self-justify a different page size.
    pub(crate) fn closure_entry_token_end_canonical(
        e: &ClosureEntry,
        snapshot_token_end: usize,
    ) -> bool {
        let page_size = match e.kind {
            RecordKind::SwaTail => SWA_PAGE_TOKENS,
            RecordKind::DraftTail => DRAFT_PAGE_TOKENS,
            _ => return false,
        };
        e.token_end == ((e.range_end as usize) * page_size).min(snapshot_token_end)
    }

    /// Component mask evidenced by metadata admitted *for this snapshot*.
    /// Evidence comes only from this snapshot's stored closure entries, its
    /// own tail dependency keys (`tail_pairs`) and the snapshot payload
    /// requirement marker. The persisted `closure_mask` is never an input.
    /// In particular, tail rows or per-page component state that merely
    /// touch the shared prefix chain are NOT evidence: a later
    /// draft-bearing checkpoint anchored in the same chain must not force
    /// a `DraftTail` requirement onto an earlier SWA-only snapshot.
    /// `_snap`/`_chain` are retained for call-site stability; existence of
    /// other records on the chain is deliberately not consulted.
    pub(crate) fn evidenced_closure_mask(
        &self,
        _snap: &SnapRecord,
        _chain: &[BlockKey],
        tail_pairs: &[BlockKey],
        stored_entries: Option<&[ClosureEntry]>,
        payload_mask: Option<u32>,
    ) -> u32 {
        let mut mask = kinds_in_bits(payload_mask.unwrap_or(0));
        for e in stored_entries.unwrap_or(&[]) {
            mask |= closure_mask_bit(e.kind);
        }
        for t in tail_pairs {
            if let Some(rec) = self.tails.get(t) {
                mask |= closure_mask_bit(rec.kind);
            }
        }
        mask
    }

    /// Derive the exact expected tail closure for a snapshot from its anchor,
    /// token_end, page chain, required component mask and the canonical shared
    /// window/ring rule. `capture_end` is the ring horizon being read
    /// (`token_end` for admission/restore validation).
    pub(crate) fn derive_expected_closure_at(
        &self,
        anchor_page: BlockKey,
        token_end: usize,
        chain: &[BlockKey],
        mask: u32,
        capture_end: usize,
    ) -> Result<Vec<ClosureEntry>, String> {
        if token_end == 0 || chain.is_empty() {
            return Err("snapshot token_end/chain empty".into());
        }
        let mask = kinds_in_bits(mask);
        let mut out = Vec::new();
        // Page size and window come only from the canonical specs below,
        // never from stored tail rows: a geometrically impossible tail
        // (e.g. an SWA page claiming 128 tokens) must not be able to
        // re-justify itself by supplying a page size that fits it. Only
        // kinds present in `mask` are derived; tail rows belonging to
        // other snapshots on the shared chain never force a kind here.
        for kind in [RecordKind::SwaTail, RecordKind::DraftTail] {
            if !mask_has(mask, kind) {
                continue;
            }
            let (comp, page_size, ring) = match kind {
                RecordKind::SwaTail => (ComponentKind::Swa, SWA_PAGE_TOKENS, SWA_RING_TOKENS),
                _ => (ComponentKind::Draft, DRAFT_PAGE_TOKENS, DF_RING_CAP),
            };
            let spec = super::window::TailSpec {
                window_tokens: ring,
                page_tokens: page_size,
                ring_tokens: ring,
            };
            let range = canonical_tail_range(spec, token_end, capture_end.max(token_end));
            if range.start >= range.end {
                return Err(format!(
                    "{} expected closure range {}..{} empty at token_end {} capture_end {}",
                    kind.as_str(),
                    range.start,
                    range.end,
                    token_end,
                    capture_end
                ));
            }
            for p in range {
                let anchor_idx = (p * page_size) / (self.ns.page_tokens as usize).max(1);
                let Some(anchor) = chain.get(anchor_idx).copied() else {
                    return Err(format!(
                        "{} expected tail page {} anchor {} outside chain {}",
                        kind.as_str(),
                        p,
                        anchor_idx,
                        chain.len()
                    ));
                };
                let token_end_block = ((p + 1) * page_size).min(token_end.max(1));
                let key = self.ns.tail_key(comp.as_u8(), anchor, p as u32, p as u32 + 1);
                let entry = ClosureEntry {
                    key,
                    kind,
                    anchor,
                    range_start: p as u32,
                    range_end: p as u32 + 1,
                    token_end: token_end_block,
                };
                if !self.closure_entry_canonical(&entry)
                    || !Self::closure_entry_token_end_canonical(&entry, token_end)
                {
                    return Err(format!("derived closure entry for {} noncanonical", kind.as_str()));
                }
                out.push(entry);
            }
        }
        // State checkpoints are likewise derived canonically from the mask
        // alone (single entry at this snapshot's horizon on its anchor),
        // never copied from whatever state rows other snapshots left on
        // the shared chain.
        if mask_has(mask, RecordKind::StateCheckpoint) {
            let entry = ClosureEntry {
                key: self.ns.tail_key(
                    ComponentKind::State.as_u8(),
                    anchor_page,
                    token_end as u32,
                    token_end as u32 + 1,
                ),
                kind: RecordKind::StateCheckpoint,
                anchor: anchor_page,
                range_start: token_end as u32,
                range_end: token_end as u32 + 1,
                token_end,
            };
            if !self.closure_entry_canonical(&entry) {
                return Err("derived state checkpoint entry noncanonical".into());
            }
            out.push(entry);
        }
        out.sort_by_key(|e| (e.key, e.kind));
        out.dedup_by_key(|e| (e.key, e.kind));
        Ok(out)
    }

    /// Validate that the snapshot's live tail deps equal the exact expected
    /// closure metadata re-derived from anchor/token_end/window rules. A
    /// missing stored manifest is fail-closed (never an empty closure) and
    /// the persisted `closure_mask` is never consulted as authority.
    pub(crate) fn validate_expected_closure(
        &self,
        snap: &SnapRecord,
        chain: &[BlockKey],
        tail_pairs: &[BlockKey],
    ) -> Option<(RecordKey, String)> {
        let Some(stored) = self.snap_closure_expected.get(&snap.key) else {
            return Some((
                RecordKey::snap(snap.key),
                "snapshot closure manifest missing".into(),
            ));
        };
        let mask = self.evidenced_closure_mask(snap, chain, tail_pairs, Some(stored.as_slice()), None);
        let derived = match self.derive_expected_closure_at(
            snap.anchor_page,
            snap.token_end,
            chain,
            mask,
            snap.token_end,
        ) {
            Ok(v) => v,
            Err(detail) => {
                return Some((
                    RecordKey::snap(snap.key),
                    format!("snapshot closure derivation failed: {detail}"),
                ))
            }
        };
        {
            let mut stored_sorted = stored.clone();
            stored_sorted.sort_by_key(|e| (e.key, e.kind));
            // Stored paged entries must independently satisfy the
            // canonical token_end formula (equality with `derived`
            // below enforces the same, this makes the rejection explicit).
            if let Some(bad) = stored_sorted
                .iter()
                .find(|e| matches!(e.kind, RecordKind::SwaTail | RecordKind::DraftTail)
                    && !Self::closure_entry_token_end_canonical(e, snap.token_end))
            {
                return Some((
                    RecordKey::new(bad.kind, bad.key),
                    format!(
                        "stored closure entry {:?} token_end {} is not canonical for range {}..{} at horizon {}",
                        bad.key, bad.token_end, bad.range_start, bad.range_end, snap.token_end
                    ),
                ));
            }
            if stored_sorted != derived {
                let bad = stored_sorted
                    .iter()
                    .chain(derived.iter())
                    .find(|e| !stored_sorted.contains(e) || !derived.contains(e))
                    .copied()
                    .unwrap_or_else(|| derived.first().copied().unwrap());
                return Some((
                    RecordKey::new(bad.kind, bad.key),
                    format!(
                        "snapshot closure manifest mismatch: stored {} expected {} entries",
                        stored_sorted.len(),
                        derived.len()
                    ),
                ));
            }
        }
        let expected = derived;
        let mut exp_keys: Vec<BlockKey> = expected.iter().map(|e| e.key).collect();
        let mut act_keys = tail_pairs.to_vec();
        exp_keys.sort();
        act_keys.sort();
        if exp_keys != act_keys {
            let missing_entry = expected
                .iter()
                .find(|e| !act_keys.contains(&e.key))
                .copied();
            let (asset, detail) = match missing_entry {
                Some(e) => (
                    RecordKey::new(e.kind, e.key),
                    format!(
                        "snapshot required closure tail {:?} missing (range {}..{} token_end {})",
                        e.key, e.range_start, e.range_end, e.token_end
                    ),
                ),
                None => (
                    RecordKey::snap(snap.key),
                    format!(
                        "snapshot closure has {} tail deps, expected {}",
                        act_keys.len(),
                        exp_keys.len()
                    ),
                ),
            };
            return Some((asset, detail));
        }
        for e in &expected {
            let rec_kind = e.kind;
            match self.tails.get(&e.key) {
                None => {
                    return Some((
                        RecordKey::new(rec_kind, e.key),
                        format!("expected closure tail {:?} missing", e.key),
                    ))
                }
                Some(r)
                    if r.kind != e.kind
                        || r.anchor_page != e.anchor
                        || r.range_start != e.range_start
                        || r.range_end != e.range_end
                        || r.token_end != e.token_end =>
                {
                    return Some((
                        RecordKey::new(r.kind, e.key),
                        format!(
                            "closure tail {:?} metadata differs from expected manifest",
                            e.key
                        ),
                    ))
                }
                Some(_) => {}
            }
        }
        None
    }

    pub(crate) fn closure_entries_for(&self, deps: &[BlockKey]) -> Option<Vec<ClosureEntry>> {
        let mut out = Vec::with_capacity(deps.len());
        for t in deps {
            let rec = self.tails.get(t)?;
            tail_component_for_kind(rec.kind)?;
            out.push(ClosureEntry {
                key: rec.key,
                kind: rec.kind,
                anchor: rec.anchor_page,
                range_start: rec.range_start,
                range_end: rec.range_end,
                token_end: rec.token_end,
            });
        }
        out.sort_by_key(|e| (e.key, e.kind));
        Some(out)
    }

    /// Validate tail-dependency coherence: every dep anchors on a page in the
    /// snapshot chain, has a valid non-empty range, lies within the snapshot
    /// token horizon, its key re-derives from (kind, anchor, range), and each
    /// component's ranges form one contiguous run (no hole, duplicate, or
    /// overlap). Returns the first offending record.
    pub(crate) fn validate_tail_deps_coherent(
        &self,
        chain: &[BlockKey],
        token_end: usize,
        deps: &[BlockKey],
    ) -> Option<(RecordKey, String)> {
        self.validate_tail_deps_coherent_impl(chain, token_end, deps, false)
    }

    pub(crate) fn validate_tail_deps_coherent_impl(
        &self,
        chain: &[BlockKey],
        token_end: usize,
        deps: &[BlockKey],
        allow_noncanonical_key: bool,
    ) -> Option<(RecordKey, String)> {
        let chain_set: std::collections::BTreeSet<BlockKey> = chain.iter().copied().collect();
        let mut by_kind: std::collections::BTreeMap<
            RecordKind,
            Vec<(u32, u32, BlockKey)>,
        > = std::collections::BTreeMap::new();
        let mut seen: std::collections::BTreeSet<BlockKey> = std::collections::BTreeSet::new();
        for t in deps {
            if !seen.insert(*t) {
                let rec = self.tails.get(t);
                let kind = rec.map_or(RecordKind::SwaTail, |r| r.kind);
                return Some((
                    RecordKey::new(kind, *t),
                    format!("duplicate snapshot tail dependency {:?}", t),
                ));
            }
            let Some(rec) = self.tails.get(t) else {
                return Some((
                    RecordKey::new(RecordKind::SwaTail, *t),
                    format!("snapshot tail dep {:?} missing", t),
                ));
            };
            let rk = RecordKey::new(rec.kind, *t);
            let Some(comp) = tail_component_for_kind(rec.kind) else {
                return Some((rk, format!("tail dep {:?} has non-tail kind {}", t, rec.kind.as_str())));
            };
            if !chain_set.contains(&rec.anchor_page) {
                return Some((
                    rk,
                    format!(
                        "tail dep {:?} anchored at {:?} outside snapshot chain",
                        t, rec.anchor_page
                    ),
                ));
            }
            if rec.range_start >= rec.range_end {
                return Some((
                    rk,
                    format!(
                        "tail dep {:?} invalid range {}..{}",
                        t, rec.range_start, rec.range_end
                    ),
                ));
            }
            if rec.token_end == 0 || rec.token_end > token_end {
                return Some((
                    rk,
                    format!(
                        "tail dep {:?} token_end {} outside snapshot horizon {}",
                        t, rec.token_end, token_end
                    ),
                ));
            }
            if rec.range_end == 0 || rec.range_end as usize > token_end.max(1) {
                return Some((
                    rk,
                    format!(
                        "tail dep {:?} range {}..{} outside snapshot horizon {}",
                        t, rec.range_start, rec.range_end, token_end
                    ),
                ));
            }
            let expected_key = self.ns.tail_key(comp, rec.anchor_page, rec.range_start, rec.range_end);
            if (expected_key != *t || rec.key != *t) && !allow_noncanonical_key {
                return Some((
                    rk,
                    format!(
                        "tail dep {:?} metadata (anchor {:?}, range {}..{}) does not match key binding",
                        t, rec.anchor_page, rec.range_start, rec.range_end
                    ),
                ));
            }
            by_kind
                .entry(rec.kind)
                .or_default()
                .push((rec.range_start, rec.range_end, *t));
        }
        for (kind, mut ranges) in by_kind {
            ranges.sort_by_key(|(s, e, _)| (*s, *e));
            for pair in ranges.windows(2) {
                let (_, prev_end, _) = pair[0];
                let (next_start, _, next_key) = pair[1];
                if next_start != prev_end {
                    return Some((
                        RecordKey::new(kind, next_key),
                        format!(
                            "{} tail dependency ranges not contiguous: {}..{} followed by {}..{}",
                            kind.as_str(),
                            pair[0].0,
                            prev_end,
                            next_start,
                            pair[1].1
                        ),
                    ));
                }
            }
        }
        None
    }

}
