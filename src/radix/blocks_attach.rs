//! Attach discovered disk-tier blocks and snaps into `RadixKvManager`.
//!
//! Used both synchronously by `new_with_tiers` and lazily by
//! `attach_ready_disk_warmup` once a non-blocking background scan completes.
use super::{BlockLoc, RadixBlock, RadixKvManager, RADIX_SUB_ALIGN};
use super::super::disk_tier::DiscoveredBlock;
use crate::engine::KV_GLOBAL_PAGE;
use rustc_hash::{FxHashMap, FxHashSet};

impl RadixKvManager {
    /// Validate chain integrity for discovered disk blocks and insert valid
    /// ones into `blocks` / `disk_persisted` / `disk_snaps`. Never overwrites
    /// or prunes entries created by live traffic while warm-up was running.
    pub(super) fn attach_discovered_disk_blocks(
        &mut self,
        discovered: &[DiscoveredBlock],
        snaps: Vec<u64>,
    ) {
        let by_hash: FxHashMap<u64, &DiscoveredBlock> =
            discovered.iter().map(|d| (d.hash, d)).collect();
        let chain_ok = |start: &DiscoveredBlock| -> bool {
            let mut seen: FxHashSet<u64> = FxHashSet::default();
            let mut cur = start;
            let mut is_leaf = true;
            loop {
                if !seen.insert(cur.hash) {
                    return false;
                }
                let len = cur.block_len as usize;
                if !(RADIX_SUB_ALIGN..=KV_GLOBAL_PAGE).contains(&len)
                    || !len.is_multiple_of(RADIX_SUB_ALIGN)
                {
                    return false;
                }
                if !is_leaf && len != KV_GLOBAL_PAGE {
                    return false;
                }
                if cur.parent_hash == 0 {
                    return cur.block_idx == 0;
                }
                let Some(par) = by_hash.get(&cur.parent_hash) else {
                    // Accept a branch whose parent was already created live
                    // during non-blocking warm-up.
                    return self.blocks.get(&cur.parent_hash).is_some_and(|p| {
                        p.block_len == KV_GLOBAL_PAGE
                            && cur.block_idx as usize == p.block_idx + 1
                    });
                };
                if cur.block_idx as usize != par.block_idx as usize + 1 {
                    return false;
                }
                is_leaf = false;
                cur = par;
            }
        };
        let (mut kept, mut pruned): (Vec<&DiscoveredBlock>, Vec<&DiscoveredBlock>) =
            (Vec::new(), Vec::new());
        for d in discovered {
            if chain_ok(d) {
                kept.push(d);
            } else {
                pruned.push(d);
            }
        }
        let mut inserted: Vec<u64> = Vec::new();
        for d in &kept {
            if self.blocks.contains_key(&d.hash) {
                continue;
            }
            self.disk_persisted.insert(d.hash);
            self.insert_block(RadixBlock {
                hash: d.hash,
                parent_hash: d.parent_hash,
                block_idx: d.block_idx as usize,
                block_len: d.block_len as usize,
                loc: BlockLoc::Disk(d.hash),
                pin_children: 0,
                resident_children: 0,
                last_tick: 0,
            });
            inserted.push(d.hash);
        }
        for h in inserted {
            let parent_hash = self.blocks.get(&h).map_or(0, |b| b.parent_hash);
            if parent_hash != 0 {
                if let Some(par) = self.blocks.get_mut(&parent_hash) {
                    par.pin_children += 1;
                }
            }
        }
        if let Some(tier) = self.disk_tier.as_ref() {
            for d in &pruned {
                if !self.blocks.contains_key(&d.hash)
                    && !self.pending_disk_pages.contains_key(&d.hash)
                {
                    tier.remove_record_now(false, d.hash);
                }
            }
            for &h in &snaps {
                if !self.blocks.contains_key(&h)
                    && !self.pending_disk_snaps.contains_key(&h)
                {
                    tier.remove_record_now(true, h);
                }
            }
        }
        self.disk_snaps
            .extend(snaps.into_iter().filter(|h| self.blocks.contains_key(h)));
    }

    /// Attach discovered blocks/snaps from a completed non-blocking disk
    /// warm-up, if any are pending. Cheap atomic check when idle.
    pub fn attach_ready_disk_warmup(&mut self) -> bool {
        let Some((blocks, snaps, _used)) = self
            .disk_tier
            .as_ref()
            .and_then(|t| t.take_discovered())
        else {
            return false;
        };
        let n_blocks = blocks.len();
        let n_snaps = snaps.len();
        self.attach_discovered_disk_blocks(&blocks, snaps);
        if n_blocks > 0 || n_snaps > 0 {
            self.restore_miss_cache.clear();
            tracing::info!(
                blocks = n_blocks,
                snaps = n_snaps,
                "attached background disk KV warm-up blocks into radix tree"
            );
        }
        true
    }
}
