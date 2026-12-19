// Strata. src/dsv41/ds4_kvgrow.hpp - the sizing arithmetic of --kv-grow for DeepSeek, with no GPU in it.
//
// The engine allocates every K/V source of the trunk whole at --max-context (ds4_model.cu: Src::cap = (max_context + ratio - 1)
// / ratio + 1 rows of the compressed K/V, and of the index keys where an indexer reads the source).  This header holds the
// same formulas as pure functions, so the report of --kv-grow (what the card's K/V costs, what a start at a smaller size
// would return, in expert slots) and its unit tests (tests/dsv41/kvgrow_arith_test.cpp) use one set of numbers.  Growing the
// K/V is not built yet: see docs/KV-GROW-ds.md for why, and for what it would need.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::ds4::kvgrow {

/// One K/V source of the trunk: a layer whose compressed K/V the attention reads.
struct Source {
    int ratio = 1;         ///< the compress ratio: one compressed row per `ratio` tokens
    uint64_t ckv_row = 0;  ///< bytes of one compressed K/V row (kv_row_bytes(kKvFp4, hd))
    uint64_t ik_row = 0;   ///< bytes of one index-key row (kv_row_bytes(kKvFp4p, ix_hd)); 0: no indexer reads this source
};

/// Rows a source allocates for `cells` cells: the engine's Src::cap, (cells + ratio - 1) / ratio + 1.
inline int64_t source_rows(int64_t cells, int ratio) {
    const int64_t r = ratio < 1 ? 1 : ratio;
    const int64_t c = cells < 0 ? 0 : cells;
    return (c + r - 1) / r + 1;
}

/// Bytes on the card (or in RAM, the same count) for the K/V of `cells` cells over all the sources.
inline uint64_t card_bytes(int64_t cells, const std::vector<Source>& srcs) {
    uint64_t b = 0;
    for (const Source& s : srcs) b += (uint64_t) source_rows(cells, s.ratio) * (s.ckv_row + s.ik_row);
    return b;
}

/// The cells the K/V starts with: the --kv-grow init, at least 1 and at most the context.
inline int64_t start_cells(int64_t init, int64_t max_context) {
    return std::clamp<int64_t>(init, 1, std::max<int64_t>(max_context, 1));
}

/// The cells a pass that writes or reads K/V cells [0, end) needs mapped: `end` clamped to the context, covered when it does not
/// exceed the mapped cells. A pass past them is a bug (a path without kvg_ensure); the engine says so before it launches.
inline bool covers(int64_t end, int64_t mapped_cells, int64_t max_context) {
    const int64_t e = std::min<int64_t>(end, std::max<int64_t>(max_context, 1));
    return e <= mapped_cells;
}

/// The most cells one source's rows hold in `mapped_bytes` of its K/V range: the whole rows that fit, less the spare row that
/// source_rows counts, times the ratio. Chunk 0 of a ratio-1 source (2 MiB / 288 B rows) holds 7280 cells: cell 7281 is unmapped.
inline int64_t cells_mapped(uint64_t mapped_bytes, uint64_t row, int ratio) {
    if (row == 0) return 0;
    const int64_t rows = (int64_t) (mapped_bytes / row);
    const int64_t r = ratio < 1 ? 1 : ratio;
    return rows <= 1 ? 0 : (rows - 1) * r;
}

/// The cells the K/V must hold for `need` cells, in whole steps and never above the context: ceil(need / step) * step,
/// clamped to max_context.  need <= 0 needs no cells.
inline int64_t target_cells(int64_t need, int64_t step, int64_t max_context) {
    if (need <= 0) return 0;
    const int64_t st = step < 1 ? 1 : step;
    const int64_t mc = std::max<int64_t>(max_context, 1);
    const int64_t t = (need + st - 1) / st * st;
    return std::min(t, mc);
}

/// The bytes a grow from `from` cells to `to` cells adds (zero when `to` does not exceed `from`).
inline uint64_t grow_bytes(int64_t from, int64_t to, const std::vector<Source>& srcs) {
    if (to <= from) return 0;
    return card_bytes(to, srcs) - card_bytes(from, srcs);
}

/// Whole expert slots of `slot_bytes` in `bytes` (zero when the slot size is unknown).
inline int64_t slots_for(uint64_t bytes, uint64_t slot_bytes) {
    return slot_bytes == 0 ? 0 : (int64_t) (bytes / slot_bytes);
}

/// --kv-grow step 1: the layout of device 0's expert arrays in one VMM range (the arena).  Array i starts at offs[i] and takes
/// sizes[i] bytes; each array starts on a 256-byte boundary, the alignment cudaMalloc gives every array today.  Returns the
/// arena's bytes (the sum of the rounded sizes).  Pure: the engine calls it once with the sizes in its own visiting order.
inline uint64_t arena_layout(const std::vector<uint64_t>& sizes, std::vector<uint64_t>& offs) {
    offs.clear();
    uint64_t at = 0;
    for (const uint64_t s : sizes) {
        offs.push_back(at);
        at += (s + 255) & ~(uint64_t) 255;
    }
    return at;
}

/// The report's numbers: the whole K/V at max_context, at the start size, and what a start at the smaller size would return.
struct Plan {
    int64_t max_context = 0, start = 0;
    uint64_t whole = 0, at_start = 0, back = 0;   ///< bytes: all the K/V, the start size's K/V, whole - at_start
    int64_t slot_bytes = 0, slots_back = 0;       ///< one expert's blob, and the whole expert slots `back` holds
};

inline Plan plan(int64_t max_context, int64_t init, const std::vector<Source>& srcs, uint64_t slot_bytes) {
    Plan p;
    p.max_context = std::max<int64_t>(max_context, 1);
    p.start = start_cells(init, p.max_context);
    p.whole = card_bytes(p.max_context, srcs);
    p.at_start = card_bytes(p.start, srcs);
    p.back = p.whole - p.at_start;
    p.slot_bytes = (int64_t) slot_bytes;
    p.slots_back = slots_for(p.back, slot_bytes);
    return p;
}

}  // namespace strata::ds4::kvgrow
