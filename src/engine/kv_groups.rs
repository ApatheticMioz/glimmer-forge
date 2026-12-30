//! Which consecutive rows of a decode batch share one KV cache: the grouping that lets a single KV scan
//! serve up to 8 (or 16) queries.

use crate::ffi::TokenMeta;

/// Queries per block of the variable-group SWA kernel (`gqa16_splitkv_shared_kernel<1, 8, true>`).
const ROWS_PER_GROUP: usize = 8;
const MAX_ROWS: usize = 128;

/// Host-built plan of the variable-group kernel, staged right behind the batch's `TokenMeta` rows.
/// Must stay byte-identical to `struct KvGroupTable` in `cuda/attn/kv_group_table.cuh`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KvGroupTable {
    n_groups: i32,
    /// First padding row (`>= M` when there is none); padding rows only sit at the end of a batch.
    first_dummy: i32,
    beg: [u8; MAX_ROWS],
    cnt: [u8; MAX_ROWS],
    _pad: [u8; 24],
}

/// `TokenMeta`-sized rows the table occupies: the metadata buffers need this much slack.
pub(crate) const KV_GROUP_TABLE_ROWS: usize = std::mem::size_of::<KvGroupTable>() / std::mem::size_of::<TokenMeta>();
const _: () = assert!(std::mem::size_of::<KvGroupTable>() == 288);
const _: () = assert!(std::mem::size_of::<KvGroupTable>().is_multiple_of(std::mem::size_of::<TokenMeta>()));
const _: () = assert!(std::mem::align_of::<KvGroupTable>() <= std::mem::align_of::<TokenMeta>());
const _: () = assert!(std::mem::offset_of!(KvGroupTable, first_dummy) == 4);
const _: () = assert!(std::mem::offset_of!(KvGroupTable, beg) == 8);
const _: () = assert!(std::mem::offset_of!(KvGroupTable, cnt) == 136);

fn is_dummy(tm: &TokenMeta) -> bool {
    tm.swa_slot < 0 || tm.page_off < 0 || tm.kv_len <= 0
}

/// `m` when all `m <= 16` rows share one KV cache, `16 / 12 / 8 / 4 / 2` when all rows form equal groups on
/// one KV cache each, `-n` for variable groups (`n` blocks cover all of them, see [`with_group_table`]),
/// `1` when no rows share a cache.
pub(crate) fn detect_kv_group_size(meta: &[TokenMeta]) -> i32 {
    let m = meta.len();
    // One shared KV cache for the whole small batch (optionally followed by
    // trailing `dummy_token_meta()` padding from `single_verify_pad_m`): every
    // real row shares `swa_slot`, `page_off`, and `tree_base_kv >= 0`, and all
    // dummy rows sit strictly at the tail. Returning `m` itself (not a divisor
    // such as 2, and not 1) routes padded and unpadded M=2..=12 to `fast12` /
    // `swa_shared_m2_12` and M=13..=16 to the single ROW_CAP=16 group of 48k.
    // Every kernel on those paths explicitly skips dummy rows.
    if (2..=16).contains(&m) {
        let first = &meta[0];
        let real_len = meta.iter().take_while(|tm| !is_dummy(tm)).count();
        if real_len >= 1
            && meta[real_len..].iter().all(is_dummy)
            && meta[..real_len].iter().all(|tm| {
                tm.swa_slot == first.swa_slot
                    && tm.page_off == first.page_off
                    && (tm.tree_base_kv >= 0) == (first.tree_base_kv >= 0)
            })
        {
            return m as i32;
        }
    }
    for g in [16usize, 12, 8, 4, 2] {
        if m >= g && m.is_multiple_of(g) && meta.chunks(g).all(|ch| {
            let first = &ch[0];
            ch.iter().all(|tm| {
                tm.page_off == first.page_off
                    && tm.swa_slot == first.swa_slot
                    && (tm.tree_base_kv >= 0) == (first.tree_base_kv >= 0)
            })
        }) {
            return g as i32;
        }
    }
    let shares = |w: &[TokenMeta]| {
        !is_dummy(&w[0]) && !is_dummy(&w[1])
            && w[0].swa_slot == w[1].swa_slot
            && w[0].page_off == w[1].page_off
    };
    if (16..=MAX_ROWS).contains(&m) && meta.windows(2).any(shares) {
        // Rounded up so that the CUDA graph cache sees few distinct values.
        let n = group_table(meta).n_groups as usize;
        let step = if n <= 16 { 2 } else { 8 };
        return -(n.next_multiple_of(step).min(m) as i32);
    }
    1
}

fn group_table(meta: &[TokenMeta]) -> KvGroupTable {
    let mut t: KvGroupTable = bytemuck::Zeroable::zeroed();
    let m = meta.len();
    t.first_dummy = meta.iter().position(is_dummy).unwrap_or(m) as i32;
    let mut i = 0;
    while i < m {
        if is_dummy(&meta[i]) {
            i += 1;
            continue;
        }
        let n = meta[i..].iter().take(ROWS_PER_GROUP).take_while(|tm| {
            !is_dummy(tm) && tm.swa_slot == meta[i].swa_slot && tm.page_off == meta[i].page_off
        }).count();
        let g = t.n_groups as usize;
        (t.beg[g], t.cnt[g]) = (i as u8, n as u8);
        t.n_groups += 1;
        i += n;
    }
    t
}

/// The rows followed by their group table, as the variable-group kernel expects them on the device.
pub(crate) fn with_group_table(meta: &[TokenMeta]) -> Vec<TokenMeta> {
    let table = [group_table(meta)];
    [meta, bytemuck::cast_slice(&table)].concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(slot: i32, n: usize) -> Vec<TokenMeta> {
        vec![TokenMeta { kv_len: 100, swa_slot: slot, ..Default::default() }; n]
    }
    fn dummies(n: usize) -> Vec<TokenMeta> {
        vec![TokenMeta { kv_len: 0, page_off: -1, swa_slot: -1, ..Default::default() }; n]
    }

    #[test]
    fn equal_trees_use_the_fixed_group_kernels() {
        let meta = [rows(0, 16), rows(1, 16)].concat();
        assert_eq!(detect_kv_group_size(&meta), 16);
        assert_eq!(detect_kv_group_size(&(0..32).flat_map(|s| rows(s, 1)).collect::<Vec<_>>()), 1);
    }

    #[test]
    fn odd_single_sequence_batches_report_their_whole_batch_as_one_group() {
        for m in [3usize, 5, 6, 7, 9, 10, 11, 13, 14, 15] {
            assert_eq!(detect_kv_group_size(&rows(7, m)), m as i32, "m={m}");
        }
        // A shared negative tree base is still one shared cache.
        let mut meta = rows(7, 7);
        for tm in &mut meta {
            tm.tree_base_kv = -1;
        }
        assert_eq!(detect_kv_group_size(&meta), 7);
        // Differing page_off, tree-base flag, or a dummy row breaks the group.
        let mut meta = rows(7, 7);
        meta[3].page_off = 1;
        assert_eq!(detect_kv_group_size(&meta), 1);
        let mut meta = rows(7, 7);
        meta[3].tree_base_kv = -1;
        assert_eq!(detect_kv_group_size(&meta), 1);
        // Trailing dummy padding keeps the shared batch fast path (every kernel
        // on M=2..=16 skips dummy rows); a dummy in the middle breaks it.
        assert_eq!(detect_kv_group_size(&[rows(7, 6), dummies(1)].concat()), 7);
        assert_eq!(detect_kv_group_size(&[rows(7, 3), dummies(1), rows(7, 3)].concat()), 1);
        assert_eq!(detect_kv_group_size(&dummies(5)), 1);
    }

    #[test]
    fn sixteen_distinct_sequences_are_not_a_shared_group() {
        assert_eq!(
            detect_kv_group_size(&(0..16).flat_map(|s| rows(s, 1)).collect::<Vec<_>>()),
            1
        );
        // 13 + 3 rows share adjacent caches, but no divisor chunking aligns
        // with the boundary, so the variable-group path reports 3 groups
        // rounded up to -4.
        assert_eq!(detect_kv_group_size(&[rows(3, 13), rows(5, 3)].concat()), -4);
    }

    #[test]
    fn variable_trees_are_split_into_blocks_of_eight_rows() {
        let meta = [rows(3, 13), rows(5, 9), rows(1, 1), dummies(9)].concat();
        let t = group_table(&meta);
        assert_eq!(t.n_groups, 5);
        assert_eq!(t.first_dummy, 23);
        assert_eq!(t.beg[..5], [0, 8, 13, 21, 22]);
        assert_eq!(t.cnt[..5], [8, 5, 8, 1, 1]);
        assert_eq!(detect_kv_group_size(&meta), -6);
        let ext = with_group_table(&meta);
        assert_eq!(ext.len(), meta.len() + KV_GROUP_TABLE_ROWS);
        assert_eq!(bytemuck::cast_slice::<_, i32>(&ext[meta.len()..])[..2], [5, 23]);
    }
}
