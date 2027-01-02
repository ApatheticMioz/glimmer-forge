//! GPU leaf eviction, evictable-page counting, snapshot budget enforcement,
//! and runtime invariant verification for `RadixKvManager`.

use super::blocks::RadixKvManager;
use super::blocks_capture::capture_gpu_page;
use super::kvcore::components::ComponentKind;
use super::kvcore::keys::BlockKey;
use super::kvcore::records::{DropReason, RecordKey};
use crate::engine::PagedKvPool;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

impl RadixKvManager {
    pub(crate) fn enforce_snap_budget(&mut self, protect: Option<BlockKey>) {
        if self.snap_budget == 0 {
            return;
        }
        loop {
            if self.swa_dflash_total_bytes() <= self.snap_budget || self.swa_snaps_len() <= 1 {
                break;
            }
            let victim = self
                .core
                .machine()
                .snaps
                .values()
                .filter(|s| Some(s.key) != protect && s.pins == 0 && s.lease == 0)
                .min_by_key(|s| (s.touch, s.key))
                .map(|s| s.key);
            let Some(key) = victim else {
                break;
            };
            let invalidated = self
                .core
                .machine_mut()
                .invalidate_snapshot(key, DropReason::EvictedCap)
                .is_ok()
                && !self.core.machine().snaps.contains_key(&key);
            if !invalidated {
                break;
            }
            self.snap_evictions += 1;
        }
    }

    /// Returns `true` ONLY when a physical GPU page is actually freed to
    /// `kv.free_pages`. Loops over eligible GPU leaves until `free_pages`
    /// grows so aliased prefix leaves sharing one physical slot (e.g.
    /// 528-tok and 544-tok partial leaves sharing `p4`) can both detach
    /// and release the slot instead of triggering false KV OOM.
    /// Never calls `evict_one_snapshot` / `invalidate_snapshot` solely to
    /// reclaim a page that still has a RAM or disk copy.
    pub(crate) fn evict_one_leaf(&mut self, kv: &mut PagedKvPool) -> bool {
        let free_before = kv.free_pages.len();
        let mut detached_any = false;
        loop {
            let t_select = std::time::Instant::now();
            let victim = {
                let m = self.core.machine();
                m.tree
                    .nodes()
                    .filter(|n| {
                        n.pins == 0
                            && n.lease == 0
                            && n.comp(ComponentKind::Full).present
                            && n.loc.gpu.is_some_and(|slot| {
                                let s = slot as usize;
                                s < self.active_refs.len() && self.active_refs[s] == 0
                            })
                            && !n.children.iter().any(|c| {
                                m.tree.node(*c).is_some_and(|cn| cn.loc.gpu.is_some())
                            })
                    })
                    .min_by_key(|n| (n.comp(ComponentKind::Full).last_use, n.key))
                    .map(|n| (n.key, n.block_idx, n.loc))
            };
            self.evict_select_ms += t_select.elapsed().as_secs_f64() * 1000.0;
            self.evict_select_count += 1;

            let Some((key, block_idx, loc)) = victim else {
                if !detached_any {
                    self.log_eviction_blocked_diag();
                }
                return kv.free_pages.len() > free_before;
            };

            let hash = key.0 as u64;
            let gpu = loc.gpu.expect("filtered to gpu.is_some()") as i32;
            let had_durable = loc.has_durable_disk();
            let hit_turn = self
                .core
                .machine()
                .snapped(key)
                .is_some_and(|s| s.tier == super::blocks::SnapTier::Turn);

            let want_disk = self.disk_tier.is_some() && !had_durable && self.page_bytes > 0;
            let want_ram = self.ram_budget_bytes >= self.page_bytes && self.page_bytes > 0;
            let mut spilled_disk = false;
            if want_disk || want_ram {
                let rk = RecordKey::page(key);
                let have_mem = self.core.machine().mem_payloads.contains_key(&rk);
                let payload_opt = if have_mem {
                    None
                } else {
                    let t_d2h = std::time::Instant::now();
                    let p = capture_gpu_page(kv, gpu, self.page_bytes, self.spill_stream);
                    self.evict_d2h_ms += t_d2h.elapsed().as_secs_f64() * 1000.0;
                    if p.is_some() {
                        self.evict_d2h_pages += 1;
                    }
                    p
                };
                if let Some(payload) = payload_opt {
                    if want_ram {
                        self.core
                            .machine_mut()
                            .store_mem_payload(rk, Arc::from(payload));
                        self.ram_spills += 1;
                    } else {
                        // Temporary staging buffer for disk spill; dropped below
                        // so `loc.ram` never wedges when `--kv-ram-mib == 0`.
                        self.core
                            .machine_mut()
                            .mem_payloads
                            .insert(rk, Arc::from(payload));
                    }
                }
                if want_disk && self.core.machine().mem_payloads.contains_key(&rk) {
                    let t_spill = std::time::Instant::now();
                    spilled_disk = self
                        .core
                        .machine_mut()
                        .persist_page_copy(key, self.page_bytes as u64);
                    self.evict_spill_ms += t_spill.elapsed().as_secs_f64() * 1000.0;
                    if spilled_disk {
                        self.evict_spill_pages += 1;
                        self.evict_spill_bytes += self.page_bytes as u64;
                    }
                }
                if !want_ram {
                    self.core.machine_mut().drop_mem_payload(rk);
                }
            }

            // Detach GPU residency through the single `bind_gpu_slot` path so
            // `block_refs` stays in exact lockstep with `node.loc.gpu`.
            self.bind_gpu_slot(Some(kv), key, None);
            detached_any = true;

            // If this page now has NO readable source anywhere (no-disk +
            // no-RAM eviction), tombstone Full and invalidate any unpinned,
            // unleased snapshots depending on it so zombie snaps/nodes cannot
            // accumulate unboundedly.
            let sourceless = self
                .core
                .machine()
                .page(key)
                .is_some_and(|n| !n.loc.has_readable_source());
            if sourceless {
                if let Some(n) = self.core.machine_mut().page_mut(key) {
                    let full = n.comp_mut(ComponentKind::Full);
                    full.present = false;
                    full.tombstoned = true;
                }
                let dead_snaps: Vec<BlockKey> = {
                    let m = self.core.machine();
                    m.snaps
                        .values()
                        .filter(|s| {
                            s.pins == 0
                                && s.lease == 0
                                && m.tree
                                    .chain_of(s.anchor_page)
                                    .is_some_and(|c| c.contains(&key))
                        })
                        .map(|s| s.key)
                        .collect()
                };
                for sk in dead_snaps {
                    let _ = self
                        .core
                        .machine_mut()
                        .invalidate_snapshot(sk, DropReason::EvictedCap);
                }
                let _ = self.core.machine_mut().gc_orphans_now(DropReason::EvictedCap);
            }

            if kv.free_pages.len() > free_before {
                self.evictions += 1;
                self.record_prune(
                    hash,
                    block_idx as usize,
                    if spilled_disk || want_ram { "spilled" } else { "evicted" },
                    had_durable || spilled_disk,
                    hit_turn,
                );
                return true;
            }
            // Slot is still referenced by another aliased leaf node; keep
            // peeling eligible leaves until `free_pages` grows or none remain.
        }
    }

    fn log_eviction_blocked_diag(&self) {
        let m = self.core.machine();
        let mut gpu_nodes = 0usize;
        let mut active_gt_0 = 0usize;
        let mut has_gpu_child = 0usize;
        let mut pinned_or_leased = 0usize;
        let mut slot_counts: HashMap<usize, u32> = HashMap::new();
        for n in m.tree.nodes() {
            let Some(slot) = n.loc.gpu else { continue };
            let s = slot as usize;
            gpu_nodes += 1;
            *slot_counts.entry(s).or_insert(0) += 1;
            if self.active_refs.get(s).copied().unwrap_or(0) > 0 {
                active_gt_0 += 1;
            }
            if n.children
                .iter()
                .any(|c| m.tree.node(*c).is_some_and(|cn| cn.loc.gpu.is_some()))
            {
                has_gpu_child += 1;
            }
            if n.pins > 0 || n.lease > 0 {
                pinned_or_leased += 1;
            }
        }
        let mut block_refs_mismatch = 0usize;
        for (p, &br) in self.block_refs.iter().enumerate() {
            let actual = slot_counts.get(&p).copied().unwrap_or(0);
            if br != actual {
                block_refs_mismatch += 1;
            }
        }
        eprintln!(
            "kv-evict: no reclaimable GPU leaf (gpu_nodes={gpu_nodes}, active_refs>0={active_gt_0}, has_gpu_child={has_gpu_child}, pinned_or_leased={pinned_or_leased}, block_refs_mismatch={block_refs_mismatch}, snaps={}, active_pages={})",
            m.snaps.len(),
            self.active_pages(),
        );
    }

    /// Count physical GPU pages reclaimable by repeated `evict_one_leaf` calls
    /// using the exact same GPU-leaf predicate, accounting for aliased leaves
    /// that share one physical slot via per-slot remaining `block_refs`.
    pub fn count_evictable_pages(&self) -> usize {
        let m = self.core.machine();
        let is_eligible = |n: &super::kvcore::tree::PageNode| -> bool {
            n.pins == 0
                && n.lease == 0
                && n.comp(ComponentKind::Full).present
                && n.loc.gpu.is_some_and(|slot| {
                    let s = slot as usize;
                    s < self.active_refs.len() && self.active_refs[s] == 0
                })
        };
        let mut sim_gpu_children: HashMap<BlockKey, u32> = HashMap::new();
        for n in m.tree.nodes() {
            if n.loc.gpu.is_some() {
                sim_gpu_children.entry(n.key).or_insert(0);
            }
        }
        for n in m.tree.nodes() {
            if n.loc.gpu.is_none() {
                continue;
            }
            if let Some(p) = n.parent {
                if let Some(c) = sim_gpu_children.get_mut(&p) {
                    *c += 1;
                }
            }
        }
        let mut queue: Vec<BlockKey> = Vec::new();
        for n in m.tree.nodes() {
            if sim_gpu_children.get(&n.key).copied().unwrap_or(0) == 0 && is_eligible(n) {
                queue.push(n.key);
            }
        }
        let mut sim_slot_refs = self.block_refs.clone();
        let mut freed_slots = 0usize;
        let mut peeled: HashSet<BlockKey> = HashSet::new();
        while let Some(h) = queue.pop() {
            if !peeled.insert(h) {
                continue;
            }
            let Some(n) = m.tree.node(h) else { continue };
            if let Some(slot) = n.loc.gpu {
                let s = slot as usize;
                if s < sim_slot_refs.len() && sim_slot_refs[s] > 0 {
                    sim_slot_refs[s] -= 1;
                    if sim_slot_refs[s] == 0
                        && self.active_refs.get(s).copied().unwrap_or(0) == 0
                    {
                        freed_slots += 1;
                    }
                }
            }
            if let Some(p) = n.parent {
                if let Some(c) = sim_gpu_children.get_mut(&p) {
                    *c = c.saturating_sub(1);
                    if *c == 0 {
                        if let Some(pn) = m.tree.node(p) {
                            if is_eligible(pn) {
                                queue.push(p);
                            }
                        }
                    }
                }
            }
        }
        freed_slots
    }

    /// Assert all GPU/RAM/snapshot accounting invariants on `RadixKvManager`
    /// and `PagedKvPool`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn check_invariants(&self, kv: &PagedKvPool) {
        let total = kv.max_global_pages;
        assert_eq!(
            self.active_refs.len(),
            total,
            "active_refs len {} != total_pages {total}",
            self.active_refs.len()
        );
        assert_eq!(
            self.block_refs.len(),
            total,
            "block_refs len {} != total_pages {total}",
            self.block_refs.len()
        );

        // (a) block_refs[p] == count(nodes in m.tree where loc.gpu == Some(p))
        let m = self.core.machine();
        let mut actual_refs = vec![0u32; total];
        for n in m.tree.nodes() {
            if let Some(slot) = n.loc.gpu {
                let s = slot as usize;
                assert!(s < total, "node {} has out-of-range GPU slot {s} >= {total}", n.key.hex());
                actual_refs[s] += 1;
            }
        }
        for p in 0..total {
            assert_eq!(
                self.block_refs[p], actual_refs[p],
                "block_refs[{p}] = {} != tree count {}",
                self.block_refs[p], actual_refs[p]
            );
        }

        // (b) free_pages.len() + count(p where active_refs[p] > 0 || block_refs[p] > 0) == total_pages
        let mut free_seen: HashSet<i32> = HashSet::new();
        for &fp in &kv.free_pages {
            assert!(fp >= 0 && (fp as usize) < total, "out-of-range free page {fp}");
            assert!(free_seen.insert(fp), "duplicate free page {fp}");
            let idx = fp as usize;
            assert!(
                self.active_refs[idx] == 0 && self.block_refs[idx] == 0,
                "free page {fp} still referenced (active={}, block={})",
                self.active_refs[idx],
                self.block_refs[idx]
            );
        }
        let in_use = (0..total)
            .filter(|&p| self.active_refs[p] > 0 || self.block_refs[p] > 0)
            .count();
        assert_eq!(
            kv.free_pages.len() + in_use,
            total,
            "page conservation violated: free={} + in_use={in_use} != total={total}",
            kv.free_pages.len()
        );

        // (c) count_evictable_pages() equals independent fixed-point peeling
        // counted in physical GPU slots (handles aliased leaves).
        let mut removed: HashSet<BlockKey> = HashSet::new();
        loop {
            let mut next = Vec::new();
            for n in m.tree.nodes() {
                if removed.contains(&n.key) || n.loc.gpu.is_none() {
                    continue;
                }
                if !n.comp(ComponentKind::Full).present || n.pins > 0 || n.lease > 0 {
                    continue;
                }
                let s = n.loc.gpu.unwrap() as usize;
                if self.active_refs[s] != 0 {
                    continue;
                }
                let has_live_gpu_child = n.children.iter().any(|c| {
                    !removed.contains(c)
                        && m.tree.node(*c).is_some_and(|cn| cn.loc.gpu.is_some())
                });
                if !has_live_gpu_child {
                    next.push(n.key);
                }
            }
            if next.is_empty() {
                break;
            }
            removed.extend(next);
        }
        let mut rem_refs = self.block_refs.clone();
        let mut exact_slots = 0usize;
        for key in &removed {
            if let Some(slot) = m.tree.node(*key).and_then(|n| n.loc.gpu) {
                let s = slot as usize;
                if s < rem_refs.len() && rem_refs[s] > 0 {
                    rem_refs[s] -= 1;
                    if rem_refs[s] == 0 && self.active_refs[s] == 0 {
                        exact_slots += 1;
                    }
                }
            }
        }
        assert_eq!(
            self.count_evictable_pages(),
            exact_slots,
            "count_evictable_pages() = {} != exact reclaimable GPU slots {exact_slots}",
            self.count_evictable_pages(),
        );

        // (d) RAM and snapshot byte budgets.
        if self.ram_budget_bytes > 0 {
            let ram_used = self.ram_used_bytes();
            assert!(
                ram_used <= self.ram_budget_bytes,
                "ram_used_bytes {ram_used} > ram_budget_bytes {}",
                self.ram_budget_bytes
            );
        }
        if self.snap_budget > 0 && self.swa_snaps_len() > 1 {
            let snap_used = self.swa_dflash_total_bytes();
            assert!(
                snap_used <= self.snap_budget,
                "swa_dflash_total_bytes {snap_used} > snap_budget {}",
                self.snap_budget
            );
        }
    }
}
