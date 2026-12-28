#pragma once
#include <cstddef>
#include <cstdint>

// Host-built plan of the variable-group shared-KV kernel, staged right behind
// the batch's M TokenMeta rows (kv_group_size < 0). Dedicated header so
// adding it does not invalidate every TU that includes glimmer_common.cuh.
// Must stay byte-identical to `KvGroupTable` in src/engine/kv_groups.rs.
struct KvGroupTable {
    int32_t n_groups;
    int32_t first_dummy;  // first padding row, >= M if none
    uint8_t beg[128];
    uint8_t cnt[128];
    uint8_t pad[24];
};

static_assert(sizeof(KvGroupTable) == 288, "KvGroupTable must be 288 bytes (9 * sizeof(TokenMeta))");
static_assert(alignof(KvGroupTable) <= 8, "KvGroupTable must fit TokenMeta alignment");
static_assert(offsetof(KvGroupTable, first_dummy) == 4, "KvGroupTable::first_dummy offset");
static_assert(offsetof(KvGroupTable, beg) == 8, "KvGroupTable::beg offset");
static_assert(offsetof(KvGroupTable, cnt) == 136, "KvGroupTable::cnt offset");
