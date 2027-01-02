//! Canonical tail window geometry shared by capture, closure derivation,
//! admission, recovery and restore.
//!
//! One function derives the expected logical page range for a component at
//! `token_end` given the horizon whose physical ring state is being read
//! (`capture_end` for capture, `token_end` for restore/admission). A capture
//! horizon beyond the snapshot boundary can only shrink the range via the
//! physical ring safe-start clamp; every consumer uses the same rule.

use super::components::WindowRule;
use crate::dflash::DF_RING_CAP;

pub(crate) const SWA_PAGE_TOKENS: usize = 64;
pub(crate) const SWA_RING_PAGES: usize = 33;
pub(crate) const SWA_RING_TOKENS: usize = SWA_RING_PAGES * SWA_PAGE_TOKENS;
pub(crate) const DRAFT_PAGE_TOKENS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TailSpec {
    pub window_tokens: usize,
    pub page_tokens: usize,
    pub ring_tokens: usize,
}

pub(crate) const SWA_SPEC: TailSpec = TailSpec {
    window_tokens: SWA_RING_TOKENS,
    page_tokens: SWA_PAGE_TOKENS,
    ring_tokens: SWA_RING_TOKENS,
};

pub(crate) const DRAFT_SPEC: TailSpec = TailSpec {
    window_tokens: DF_RING_CAP,
    page_tokens: DRAFT_PAGE_TOKENS,
    ring_tokens: DF_RING_CAP,
};

/// Canonical reachable logical tail-page range `[start, end)` for a component
/// at `token_end`, restricted to pages still physically resident after the
/// ring has been written through `capture_end`.
pub(crate) fn canonical_tail_range(
    spec: TailSpec,
    token_end: usize,
    capture_end: usize,
) -> std::ops::Range<usize> {
    let base = WindowRule::new(spec.window_tokens, spec.page_tokens).reachable_range(token_end);
    let ring_start = if capture_end > spec.ring_tokens {
        (capture_end - spec.ring_tokens).div_ceil(spec.page_tokens)
    } else {
        0
    };
    let start = (base.start as usize).max(ring_start).min(base.end as usize);
    start..base.end as usize
}

/// True when capturing `token_end` at a later `capture_end` horizon would clamp
/// away at least one page required by the canonical closure at `token_end`.
pub(crate) fn capture_clamps_required(
    token_end: usize,
    capture_end: usize,
    has_swa: bool,
    has_draft: bool,
) -> bool {
    if capture_end <= token_end {
        return false;
    }
    let swa_changed = has_swa
        && canonical_tail_range(SWA_SPEC, token_end, capture_end)
            != canonical_tail_range(SWA_SPEC, token_end, token_end);
    let draft_changed = has_draft
        && canonical_tail_range(DRAFT_SPEC, token_end, capture_end)
            != canonical_tail_range(DRAFT_SPEC, token_end, token_end);
    swa_changed || draft_changed
}

const SNAP_MARKER_MAGIC: [u8; 4] = *b"GLM1";
const SNAP_MARKER_LEN: usize = 16;

/// Encode the canonical snapshot requirement marker into the snapshot payload
/// (for payloads at least 16 bytes). The marker independently records the
/// component closure mask admitted for this snapshot so DB row tampering alone
/// cannot turn a tail-bearing snapshot into an empty-closure one.
pub(crate) fn encode_snap_payload(
    hash: super::keys::BlockKey,
    bytes: usize,
    required_mask: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; bytes];
    if bytes >= SNAP_MARKER_LEN {
        out[0..4].copy_from_slice(&SNAP_MARKER_MAGIC);
        out[4..8].copy_from_slice(&required_mask.to_le_bytes());
        let hb = hash.0.to_le_bytes();
        out[8..16].copy_from_slice(&hb[0..8]);
        for (i, b) in out.iter_mut().enumerate().skip(SNAP_MARKER_LEN) {
            *b = hb[i % 16] ^ 0xA5;
        }
    } else {
        let hb = hash.0.to_le_bytes();
        for (i, b) in out.iter_mut().enumerate() {
            *b = hb[i % 16] ^ 0xA5;
        }
    }
    out
}

/// Decode the requirement marker when present. Returns `Ok(None)` for legacy
/// synthetic payloads without a marker, `Ok(Some(mask))` for a valid marker,
/// and `Err` for a corrupt marked payload.
pub(crate) fn decode_snap_payload_mask(payload: &[u8]) -> Result<Option<u32>, String> {
    if payload.len() < SNAP_MARKER_LEN || payload[0..4] != SNAP_MARKER_MAGIC {
        return Ok(None);
    }
    let mask = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let valid_bits = super::closure::CLOSURE_ALL_MASK;
    if mask & !valid_bits != 0 {
        return Err(format!("snapshot marker has unknown mask bits {mask:#x}"));
    }
    Ok(Some(mask))
}
