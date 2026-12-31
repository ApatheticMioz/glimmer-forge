//! Pure, GPU-free admission room, HoL lookahead, and starvation policy.
//!
//! Kept separate from `admission.rs` so every branch can be unit-tested
//! without a CUDA context while `admit_waiting` uses the exact same logic.
use super::admission::decode_reserve_pages;
use crate::engine::KV_GLOBAL_PAGE;
use crate::radix::RadixKvManager;
use crate::vision::EncodedImage;
use lru::LruCache;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

/// Encoded images (host RAM, ~13 MB each) by content hash. Byte-budgeted true
/// LRU (512 MiB default, capped at 256 entries as a safety backstop) so long
/// agent conversations do not re-encode their image history or blow host RAM.
pub(super) struct VisCache {
    map: LruCache<u64, Arc<EncodedImage>>,
    total_bytes: usize,
}

impl Default for VisCache {
    fn default() -> Self {
        Self {
            map: LruCache::new(NonZeroUsize::new(Self::MAX).expect("non-zero VisCache::MAX")),
            total_bytes: 0,
        }
    }
}

impl VisCache {
    pub(super) const MAX: usize = 256;
    pub(super) const MAX_BYTES: usize = 512 * 1024 * 1024; // 512 MiB

    #[inline]
    fn image_bytes(image: &EncodedImage) -> usize {
        image
            .embds_f16
            .len()
            .saturating_mul(std::mem::size_of::<u16>())
            .saturating_add(image.token_ids.len().saturating_mul(std::mem::size_of::<i32>()))
    }

    pub(super) fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    pub(super) fn get(&mut self, hash: u64) -> Option<Arc<EncodedImage>> {
        self.map.get(&hash).cloned()
    }

    pub(super) fn insert(&mut self, hash: u64, image: Arc<EncodedImage>) {
        let add_bytes = Self::image_bytes(&image);
        if add_bytes > Self::MAX_BYTES {
            return;
        }
        if let Some(old) = self.map.pop(&hash) {
            self.total_bytes = self.total_bytes.saturating_sub(Self::image_bytes(&old));
        }
        while !self.map.is_empty()
            && (self.map.len() >= Self::MAX
                || self.total_bytes.saturating_add(add_bytes) > Self::MAX_BYTES)
        {
            if let Some((_, evicted)) = self.map.pop_lru() {
                self.total_bytes = self.total_bytes.saturating_sub(Self::image_bytes(&evicted));
            } else {
                break;
            }
        }
        self.total_bytes = self.total_bytes.saturating_add(add_bytes);
        self.map.put(hash, image);
    }
}

/// Maximum number of requests scanned past a room-blocked head in one pass.
pub(super) const ADMISSION_LOOKAHEAD_CAP: usize = 8;

/// Once the oldest room-blocked request has waited at least this long, stop
/// letting smaller/warm requests bypass it so it cannot starve indefinitely.
pub(super) const ADMISSION_HEAD_STARVE_LIMIT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RoomDecision {
    Admit {
        est_matched_tokens: usize,
        est_matched_pages: usize,
    },
    DeferInflight {
        est_matched_tokens: usize,
    },
    DeferRoom {
        extra_needed: usize,
        reserve_pages: usize,
        avail_plus_evict: usize,
    },
}

/// Evaluate whether a queued request can be admitted right now without
/// running a mutating restore pass. Uses the side-effect-free prefix
/// estimator so warm hits are charged only for their uncached delta and
/// in-flight dedup compares against the real matched prefix.
pub(super) fn evaluate_admission_room(
    rkv: &RadixKvManager,
    kv_free_pages: usize,
    ptoks: &[u32],
    cache_prompt: bool,
    req_max_tokens: usize,
    active_pairs: &[(usize, usize)],
) -> RoomDecision {
    let (est_matched_tokens, est_matched_pages) = if cache_prompt {
        rkv.estimate_matched_prefix(ptoks)
    } else {
        (0, 0)
    };
    if active_pairs.is_empty() {
        return RoomDecision::Admit {
            est_matched_tokens,
            est_matched_pages,
        };
    }
    if cache_prompt && rkv.should_defer_for_inflight(ptoks, est_matched_tokens) {
        return RoomDecision::DeferInflight { est_matched_tokens };
    }
    let need_initial_pages = (ptoks.len() + 1).div_ceil(KV_GLOBAL_PAGE);
    let extra_needed = need_initial_pages.saturating_sub(est_matched_pages);
    let reserve_pages = decode_reserve_pages(active_pairs, req_max_tokens, true);
    // Restore allocations `estimate_matched_prefix` hides: a resident
    // partial tail is CoW-copied to a fresh page (`restore.rs:639`) and
    // every spilled matched page is allocated fresh on restore
    // (`restore.rs:405`). Inactive resident matched pages are evictable
    // before restore but pinned by it, so they cannot fund the
    // post-restore allocation.
    let (inactive_resident_matched, spilled_matched, resident_partial) =
        if cache_prompt && est_matched_tokens > 0 {
            rkv.matched_prefix_loc_counts(ptoks, est_matched_tokens)
        } else {
            (0, 0, false)
        };
    let restore_allocations = spilled_matched + usize::from(resident_partial);
    let raw_avail_plus_evict = kv_free_pages + rkv.count_evictable_pages();
    let effective_avail = raw_avail_plus_evict.saturating_sub(inactive_resident_matched);
    // Report the post-pinning pool when a restore allocation is pending;
    // a resident-only match has no restore allocation, so report the raw
    // pool while the decision below still uses `effective_avail`.
    let avail_plus_evict = if restore_allocations > 0 {
        effective_avail
    } else {
        raw_avail_plus_evict
    };
    let demand = extra_needed + reserve_pages + restore_allocations;
    if demand > effective_avail {
        RoomDecision::DeferRoom {
            extra_needed,
            reserve_pages,
            avail_plus_evict,
        }
    } else {
        RoomDecision::Admit {
            est_matched_tokens,
            est_matched_pages,
        }
    }
}

/// Whether `admit_waiting` may look past another room-blocked request.
#[inline]
pub(super) fn can_look_ahead_past_room_block(
    skipped_for_room: usize,
    oldest_wait: Duration,
    lookahead_cap: usize,
    starve_limit: Duration,
) -> bool {
    skipped_for_room < lookahead_cap && oldest_wait < starve_limit
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::radix::{hash_span, BlockLoc, InFlightPrefix, RadixBlock, SnapTier, SwaTailSnap};
    use std::collections::VecDeque;

    /// Populate a fake resident full-page chain with a snap on the last page.
    fn seed_resident_prefix(rkv: &mut RadixKvManager, tokens: &[u32], active_pages: usize) {
        let mut parent = 0u64;
        let mut off = 0usize;
        let mut idx = 0usize;
        let mut last = 0u64;
        while off + KV_GLOBAL_PAGE <= tokens.len() {
            let h = hash_span(parent, &tokens[off..off + KV_GLOBAL_PAGE]);
            let phys = idx as i32;
            rkv.blocks.insert(
                h,
                RadixBlock {
                    hash: h,
                    parent_hash: parent,
                    block_idx: idx,
                    block_len: KV_GLOBAL_PAGE,
                    loc: BlockLoc::Resident(phys),
                    pin_children: 0,
                    resident_children: 0,
                    last_tick: 1,
                },
            );
            if idx < active_pages {
                rkv.active_refs[idx] = 1;
            }
            rkv.block_refs[idx] = 1;
            if parent != 0 {
                if let Some(par) = rkv.blocks.get_mut(&parent) {
                    par.pin_children += 1;
                    par.resident_children += 1;
                }
            }
            parent = h;
            last = h;
            off += KV_GLOBAL_PAGE;
            idx += 1;
        }
        if last != 0 {
            let _ = rkv.swa_snaps.insert(SwaTailSnap {
                hash: last,
                swa_bytes: vec![0u8; 8],
                dflash_k: None,
                dflash_v: None,
                hidraft_q8: None,
                last_tick: 1,
                tier: SnapTier::Reply,
            });
        }
    }

    fn make_tokens(n: usize, seed: u32) -> Vec<u32> {
        (0..n).map(|i| seed.wrapping_mul(1_000_003) ^ (i as u32)).collect()
    }

    #[derive(Clone)]
    struct FakeReq {
        id: u64,
        ptoks: Vec<u32>,
        max_tokens: usize,
        cache_prompt: bool,
        wait: Duration,
    }

    /// Mirrors `admit_waiting`'s room-check + bounded-lookahead + FIFO restore.
    fn simulate_admit_pass(
        rkv: &RadixKvManager,
        kv_free_pages: usize,
        waiting: &mut VecDeque<FakeReq>,
        active_pairs: &[(usize, usize)],
        lookahead_cap: usize,
        starve_limit: Duration,
    ) -> Vec<u64> {
        let mut admitted = Vec::new();
        let mut deferred = VecDeque::new();
        let mut skipped_for_room = 0usize;
        let mut oldest_room_wait = Duration::ZERO;
        while let Some(req) = waiting.pop_front() {
            match evaluate_admission_room(
                rkv,
                kv_free_pages,
                &req.ptoks,
                req.cache_prompt,
                req.max_tokens,
                active_pairs,
            ) {
                RoomDecision::Admit { .. } => admitted.push(req.id),
                RoomDecision::DeferInflight { .. } => deferred.push_back(req),
                RoomDecision::DeferRoom { .. } => {
                    skipped_for_room += 1;
                    oldest_room_wait = oldest_room_wait.max(req.wait);
                    deferred.push_back(req);
                    if !can_look_ahead_past_room_block(
                        skipped_for_room,
                        oldest_room_wait,
                        lookahead_cap,
                        starve_limit,
                    ) {
                        break;
                    }
                }
            }
        }
        while let Some(d) = deferred.pop_back() {
            waiting.push_front(d);
        }
        admitted
    }

    #[test]
    fn warm_50k_prefix_hit_admitted_while_active_slot_holds_80_percent() {
        // 512 pages = 64K tokens total. Active slot holds ~80% (410 pages),
        // leaving only 102 free pages. A 50K prompt (391 pages) that hits a
        // 50,048-token prefix (391 pages? use 49,920 cached -> 390 pages,
        // prompt 50,000 -> 391 pages) needs only 1 extra page + reserve.
        let pool_pages = 512;
        let mut rkv = RadixKvManager::new(pool_pages);
        let cached = make_tokens(49_920, 7); // 390 full pages
        seed_resident_prefix(&mut rkv, &cached, 390);
        let mut prompt = cached.clone();
        prompt.extend_from_slice(&make_tokens(80, 99)); // 50,000 total -> 391 pages
        let kv_free_pages = 102;
        let active_pairs = [(512usize, 256usize)]; // reserve = 2 + new(1) = 3

        let d = evaluate_admission_room(&rkv, kv_free_pages, &prompt, true, 128, &active_pairs);
        assert_eq!(
            d,
            RoomDecision::Admit {
                est_matched_tokens: 49_920,
                est_matched_pages: 390,
            }
        );

        // Same prompt with cache_prompt=false cannot fit (needs 391 + 3 > 102).
        let cold = evaluate_admission_room(&rkv, kv_free_pages, &prompt, false, 128, &active_pairs);
        assert!(matches!(cold, RoomDecision::DeferRoom { extra_needed: 391, .. }));
    }

    #[test]
    fn large_cold_head_does_not_hol_block_smaller_or_warm_requests() {
        let mut rkv = RadixKvManager::new(512);
        let warm_base = make_tokens(20_480, 42); // 160 full pages
        seed_resident_prefix(&mut rkv, &warm_base, 160);
        let mut warm_prompt = warm_base.clone();
        warm_prompt.extend_from_slice(&make_tokens(50, 123));

        let mut waiting = VecDeque::from([
            FakeReq { id: 1, ptoks: make_tokens(40_000, 1), max_tokens: 256, cache_prompt: true, wait: Duration::from_secs(1) },
            FakeReq { id: 2, ptoks: make_tokens(1_024, 2), max_tokens: 128, cache_prompt: true, wait: Duration::from_secs(1) },
            FakeReq { id: 3, ptoks: warm_prompt, max_tokens: 128, cache_prompt: true, wait: Duration::from_secs(1) },
        ]);
        let admitted = simulate_admit_pass(
            &rkv,
            32, // enough for small (9p) and warm (1p), not for cold 40K (313p)
            &mut waiting,
            &[(256, 128)],
            ADMISSION_LOOKAHEAD_CAP,
            ADMISSION_HEAD_STARVE_LIMIT,
        );
        assert_eq!(admitted, vec![2, 3]);
        // Blocked head remains at front of waiting queue (FIFO preserved).
        assert_eq!(waiting.iter().map(|r| r.id).collect::<Vec<_>>(), vec![1]);
    }

    #[test]
    fn bounded_lookahead_and_starvation_guard_protect_head_request() {
        let rkv = RadixKvManager::new(512);
        let big = |id| FakeReq {
            id,
            ptoks: make_tokens(40_000, id as u32),
            max_tokens: 128,
            cache_prompt: true,
            wait: Duration::from_secs(1),
        };
        let small = |id| FakeReq {
            id,
            ptoks: make_tokens(512, id as u32),
            max_tokens: 128,
            cache_prompt: true,
            wait: Duration::from_secs(1),
        };

        // Lookahead cap = 2: stops after 2 room-blocked requests, leaving
        // later requests untouched and preserving exact FIFO order.
        let mut q = VecDeque::from([big(1), small(2), big(3), small(4)]);
        let admitted = simulate_admit_pass(&rkv, 32, &mut q, &[(128, 64)], 2, Duration::from_secs(30));
        assert_eq!(admitted, vec![2]);
        assert_eq!(q.iter().map(|r| r.id).collect::<Vec<_>>(), vec![1, 3, 4]);

        // Starvation guard: once head wait >= starve_limit, no smaller
        // request may bypass it.
        let mut starved = big(10);
        starved.wait = Duration::from_secs(30);
        let mut q2 = VecDeque::from([starved, small(11), small(12)]);
        let admitted2 = simulate_admit_pass(&rkv, 32, &mut q2, &[(128, 64)], 8, Duration::from_secs(30));
        assert!(admitted2.is_empty());
        assert_eq!(q2.iter().map(|r| r.id).collect::<Vec<_>>(), vec![10, 11, 12]);
    }

    #[test]
    fn should_defer_for_inflight_uses_real_matched_prefix() {
        let mut rkv = RadixKvManager::new(512);
        let tokens = make_tokens(2_048, 55);
        // Seed first 1024 tokens as matched resident prefix.
        seed_resident_prefix(&mut rkv, &tokens[..1024], 8);
        // In-flight request has a checkpoint right at 1024 (already matched!).
        let h_1024 = {
            let mut cur = 0u64;
            let mut off = 0usize;
            while off + KV_GLOBAL_PAGE <= 1024 {
                cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
                off += KV_GLOBAL_PAGE;
            }
            cur
        };
        rkv.in_flight.push(InFlightPrefix {
            req_id: 7,
            prefix_hashes: vec![(1024, h_1024)],
        });
        // Passing 0 (old bug) would defer; passing real matched=1024 admits.
        assert!(rkv.should_defer_for_inflight(&tokens, 0));
        assert!(!rkv.should_defer_for_inflight(&tokens, 1024));
        assert_eq!(
            evaluate_admission_room(&rkv, 64, &tokens, true, 128, &[(128, 64)]),
            RoomDecision::Admit {
                est_matched_tokens: 1024,
                est_matched_pages: 8,
            }
        );

        // If the in-flight request extends past matched + 64 (to 1536), defer.
        let h_1536 = {
            let mut cur = h_1024;
            let mut off = 1024usize;
            while off + KV_GLOBAL_PAGE <= 1536 {
                cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
                off += KV_GLOBAL_PAGE;
            }
            cur
        };
        rkv.in_flight.push(InFlightPrefix {
            req_id: 8,
            prefix_hashes: vec![(1536, h_1536)],
        });
        assert_eq!(
            evaluate_admission_room(&rkv, 64, &tokens, true, 128, &[(128, 64)]),
            RoomDecision::DeferInflight {
                est_matched_tokens: 1024,
            }
        );
    }

    /// Seed one Resident full page plus a Resident 16-token partial tail
    /// with a snap on the partial hash, so `estimate_matched_prefix`
    /// reports the partial page as a matched page.
    fn seed_resident_full_and_partial(rkv: &mut RadixKvManager, tokens: &[u32]) {
        let h0 = hash_span(0, &tokens[0..KV_GLOBAL_PAGE]);
        rkv.blocks.insert(
            h0,
            RadixBlock {
                hash: h0,
                parent_hash: 0,
                block_idx: 0,
                block_len: KV_GLOBAL_PAGE,
                loc: BlockLoc::Resident(0),
                pin_children: 1,
                resident_children: 1,
                last_tick: 1,
            },
        );
        let h1 = hash_span(h0, &tokens[KV_GLOBAL_PAGE..KV_GLOBAL_PAGE + 16]);
        rkv.blocks.insert(
            h1,
            RadixBlock {
                hash: h1,
                parent_hash: h0,
                block_idx: 1,
                block_len: 16,
                loc: BlockLoc::Resident(1),
                pin_children: 0,
                resident_children: 0,
                last_tick: 1,
            },
        );
        let _ = rkv.swa_snaps.insert(SwaTailSnap {
            hash: h1,
            swa_bytes: vec![0u8; 8],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: 1,
            tier: SnapTier::Reply,
        });
    }

    /// Seed a two-page chain spilled to Ram/Disk with a snap on the last
    /// page. `estimate_matched_prefix` reports both pages as matched, but
    /// `match_and_restore` must allocate one fresh Resident page per
    /// spilled page (`restore_spilled_page`) — none of which is charged
    /// by `evaluate_admission_room` (only the uncached delta is).
    fn seed_spilled_chain(rkv: &mut RadixKvManager, tokens: &[u32]) {
        let h0 = hash_span(0, &tokens[0..KV_GLOBAL_PAGE]);
        rkv.blocks.insert(
            h0,
            RadixBlock {
                hash: h0,
                parent_hash: 0,
                block_idx: 0,
                block_len: KV_GLOBAL_PAGE,
                loc: BlockLoc::Ram(h0),
                pin_children: 1,
                resident_children: 0,
                last_tick: 1,
            },
        );
        let h1 = hash_span(h0, &tokens[KV_GLOBAL_PAGE..2 * KV_GLOBAL_PAGE]);
        rkv.blocks.insert(
            h1,
            RadixBlock {
                hash: h1,
                parent_hash: h0,
                block_idx: 1,
                block_len: KV_GLOBAL_PAGE,
                loc: BlockLoc::Disk(h1),
                pin_children: 0,
                resident_children: 0,
                last_tick: 1,
            },
        );
        let _ = rkv.swa_snaps.insert(SwaTailSnap {
            hash: h1,
            swa_bytes: vec![0u8; 8],
            dflash_k: None,
            dflash_v: None,
            hidraft_q8: None,
            last_tick: 1,
            tier: SnapTier::Reply,
        });
    }

    fn chain_hash(tokens: &[u32], len: usize) -> u64 {
        let mut cur = 0u64;
        let mut off = 0usize;
        while off + KV_GLOBAL_PAGE <= len {
            cur = hash_span(cur, &tokens[off..off + KV_GLOBAL_PAGE]);
            off += KV_GLOBAL_PAGE;
        }
        cur
    }

    #[test]
    fn adversarial_partial_tail_cow_plus_one_page_is_charged() {
        // Prompt: 128 full + 16 partial (snap-backed) + 80 new = 224.
        // estimate -> (144, 2 pages); need_initial = (224+1).div_ceil(128)
        // = 2, so extra_needed = 0. Reserve: active (512, 256) -> 2 pages
        // + new max_tokens 128 -> 1 page = 3. `match_and_restore` still
        // allocates +1 CoW page for the partial tail (restore.rs:639),
        // so total demand is 0 + 1 (CoW) + 3 (reserve) = 4 pages.
        let mut rkv = RadixKvManager::new(512);
        let mut prompt = make_tokens(144, 11);
        seed_resident_full_and_partial(&mut rkv, &prompt);
        prompt.extend_from_slice(&make_tokens(80, 22));
        assert_eq!(rkv.estimate_matched_prefix(&prompt), (144, 2));
        // Control: 4 free pages genuinely cover CoW + reserve.
        assert_eq!(
            evaluate_admission_room(&rkv, 4, &prompt, true, 128, &[(512, 256)]),
            RoomDecision::Admit {
                est_matched_tokens: 144,
                est_matched_pages: 2,
            }
        );
        // 3 free pages cover extra + reserve on paper but NOT the CoW
        // page: admission must defer, not steal the active reserve.
        assert!(matches!(
            evaluate_admission_room(&rkv, 3, &prompt, true, 128, &[(512, 256)]),
            RoomDecision::DeferRoom { extra_needed: 0, reserve_pages: 3, avail_plus_evict: 3 }
        ));
    }

    #[test]
    fn adversarial_spilled_warm_hit_charges_restore_allocations() {
        // 256 spilled tokens + 10 new = 266. estimate -> (256, 2);
        // need_initial = 3, extra_needed = 1; reserve = 3 as above.
        // Restoring two spilled pages allocates 2 fresh pages before the
        // post-restore alloc, so demand is 2 + 1 + 3 = 6, not 4.
        let mut rkv = RadixKvManager::new(512);
        let mut prompt = make_tokens(256, 44);
        seed_spilled_chain(&mut rkv, &prompt);
        prompt.extend_from_slice(&make_tokens(10, 55));
        assert_eq!(rkv.estimate_matched_prefix(&prompt), (256, 2));
        assert_eq!(
            evaluate_admission_room(&rkv, 6, &prompt, true, 128, &[(512, 256)]),
            RoomDecision::Admit {
                est_matched_tokens: 256,
                est_matched_pages: 2,
            }
        );
        assert!(matches!(
            evaluate_admission_room(&rkv, 4, &prompt, true, 128, &[(512, 256)]),
            RoomDecision::DeferRoom { extra_needed: 1, reserve_pages: 3, avail_plus_evict: 4 }
        ));
    }

    #[test]
    fn adversarial_matched_leaf_is_not_double_counted_as_evictable() {
        // 256-token Resident chain, inactive: count_evictable_pages
        // peels leaf then parent = 2. But match_and_restore pins both
        // matched pages (active_refs += 1), so neither can fund the
        // post-restore alloc. Prompt 336 -> est (256, 2), extra 1,
        // reserve 3: demand 4, evictable-after-restore 0.
        let mut rkv = RadixKvManager::new(512);
        let cached = make_tokens(256, 33);
        seed_resident_prefix(&mut rkv, &cached, 0);
        assert_eq!(rkv.count_evictable_pages(), 2);
        let mut prompt = cached.clone();
        prompt.extend_from_slice(&make_tokens(80, 34));
        assert_eq!(rkv.estimate_matched_prefix(&prompt), (256, 2));
        assert!(matches!(
            evaluate_admission_room(&rkv, 2, &prompt, true, 128, &[(512, 256)]),
            RoomDecision::DeferRoom { extra_needed: 1, reserve_pages: 3, avail_plus_evict: 4 }
        ));
    }

    #[test]
    fn adversarial_cache_prompt_false_never_defers_for_inflight() {
        // An in-flight request holds a 1024 checkpoint for this prompt.
        // With cache_prompt=false, match_and_restore is skipped entirely
        // (admission.rs:729), so waiting for the in-flight snap gains
        // nothing; the request must admit instead of deferring forever
        // behind an unrelated prefill.
        let mut rkv = RadixKvManager::new(512);
        let tokens = make_tokens(2_048, 55);
        rkv.in_flight.push(InFlightPrefix {
            req_id: 7,
            prefix_hashes: vec![(1024, chain_hash(&tokens, 1024))],
        });
        // Control: cache_prompt=true defers (dedup is real there).
        assert!(matches!(
            evaluate_admission_room(&rkv, 64, &tokens, true, 128, &[(128, 64)]),
            RoomDecision::DeferInflight { .. }
        ));
        assert!(matches!(
            evaluate_admission_room(&rkv, 64, &tokens, false, 128, &[(128, 64)]),
            RoomDecision::Admit { est_matched_tokens: 0, est_matched_pages: 0 }
        ));
    }

    #[test]
    fn adversarial_should_defer_for_inflight_at_exact_prompt_length() {
        // Checkpoint at exactly the incoming prompt length (1024):
        // restore caps at len-1, so a deferred request could still hit
        // up to 1008 tokens once the in-flight prefill lands, versus 0
        // if admitted now. The strict `len < tokens.len()` in
        // blocks.rs:910 excludes this boundary.
        let mut rkv = RadixKvManager::new(512);
        let tokens = make_tokens(1_024, 55);
        seed_resident_prefix(&mut rkv, &tokens, 8);
        rkv.in_flight.push(InFlightPrefix {
            req_id: 7,
            prefix_hashes: vec![(1024, chain_hash(&tokens, 1024))],
        });
        // Controls: already-matched and longer prompts behave.
        assert!(!rkv.should_defer_for_inflight(&tokens, 1024));
        assert!(rkv.should_defer_for_inflight(&make_tokens(2_048, 55), 0));
        assert!(rkv.should_defer_for_inflight(&tokens, 0));
    }
}
