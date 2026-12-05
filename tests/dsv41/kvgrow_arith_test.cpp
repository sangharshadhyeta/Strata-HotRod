// Strata. tests/dsv41/kvgrow_arith_test.cpp - the --kv-grow sizing arithmetic (src/dsv41/ds4_kvgrow.hpp), CPU only: no GPU, no model.
// Exit 0 when every check holds.  The row sizes are DeepSeek's: kv_row_bytes(kKvFp4, 512) = 288 and kv_row_bytes(kKvFp4p, 128) = 80.
#include "../../src/dsv41/ds4_kvgrow.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace strata::ds4::kvgrow;

    // rows: the engine's cap formula, (cells + ratio - 1) / ratio + 1
    check(source_rows(262144, 4) == 65537, "262144 cells at ratio 4 is 65537 rows");
    check(source_rows(32768, 4) == 8193, "32768 cells at ratio 4 is 8193 rows");
    check(source_rows(262144, 128) == 2049, "262144 cells at ratio 128 is 2049 rows");
    check(source_rows(1, 4) == 2, "one cell at ratio 4 is 2 rows (the partial group's)");
    check(source_rows(0, 4) == 1, "no cells at ratio 4 is 1 row (the engine's cap is never 0)");
    check(source_rows(5, 1) == 6, "ratio 1 is one row a cell plus the spare");
    check(source_rows(7, 0) == 8, "a ratio below 1 is taken as 1");
    check(source_rows(-3, 4) == 1, "negative cells are taken as 0");

    // one ratio-4 source with index keys, one ratio-128 source without
    const std::vector<Source> srcs = {{4, 288, 80}, {128, 288, 0}};
    check(card_bytes(262144, srcs) == (uint64_t) 65537 * 368 + (uint64_t) 2049 * 288, "card bytes at 262144 cells");
    check(card_bytes(0, srcs) == (uint64_t) 1 * 368 + (uint64_t) 1 * 288, "card bytes at 0 cells: one row each");
    check(card_bytes(131072, srcs) > card_bytes(32768, srcs), "card bytes grow with the cells");

    // start size and steps
    check(start_cells(4096, 32768) == 4096, "start at the init when it fits the context");
    check(start_cells(999999, 32768) == 32768, "a start above the context is the context");
    check(start_cells(0, 32768) == 1, "an init below 1 is 1 cell (the caller passes the default)");
    check(start_cells(4096, 0) == 1, "a context below 1 is treated as 1");

    check(target_cells(0, 8192, 262144) == 0, "no need, no cells");
    check(target_cells(1, 8192, 262144) == 8192, "one cell rounds up to a step");
    check(target_cells(8192, 8192, 262144) == 8192, "an exact step is that step");
    check(target_cells(8193, 8192, 262144) == 16384, "one past a step takes the next");
    check(target_cells(300000, 8192, 262144) == 262144, "a need above the context is the context");
    check(target_cells(5000, 8192, 4000) == 4000, "a step past the context is clamped to the context");
    check(target_cells(5000, 0, 262144) == 5000, "a step below 1 is 1 cell");

    // grow arithmetic: additive over a split point, zero when not growing
    const uint64_t a = card_bytes(4096, srcs), b = card_bytes(16384, srcs);
    check(grow_bytes(4096, 16384, srcs) == b - a, "a grow adds the difference of the two sizes");
    check(grow_bytes(4096, 4096, srcs) == 0, "a grow to the same size adds nothing");
    check(grow_bytes(16384, 4096, srcs) == 0, "a shrink is not a grow");
    check(grow_bytes(0, 8192, srcs) + card_bytes(0, srcs) == card_bytes(8192, srcs),
          "grow bytes from 0 plus the 0-cell bytes is the 8192-cell bytes");

    // expert slots
    check(slots_for(10 * 1000 * 1000, 9800 * 1000) == 1, "10 MB is one 9.8 MB slot");
    check(slots_for(19600 * 1000, 9800 * 1000) == 2, "19.6 MB is two slots");
    check(slots_for(1000, 0) == 0, "an unknown slot size gives no slots");

    // the report's plan: whole - at_start is the bytes back, and the slots are whole slots of them
    const Plan p = plan(262144, 4096, srcs, 9800 * 1000);
    check(p.whole == card_bytes(262144, srcs), "plan: whole is the max-context K/V");
    check(p.at_start == card_bytes(4096, srcs), "plan: at_start is the start-size K/V");
    check(p.back == p.whole - p.at_start, "plan: back is whole less at_start");
    check(p.slots_back == slots_for(p.back, 9800 * 1000), "plan: slots back come from the bytes back");
    check(p.start == 4096 && p.max_context == 262144, "plan: start and context are kept");
    const Plan none = plan(4096, 4096, srcs, 9800 * 1000);
    check(none.back == 0 && none.slots_back == 0, "a start at the whole context gives nothing back");

    // step 1: the expert arena's layout. Each array starts on a 256-byte boundary; the total is the sum of the rounded sizes.
    {
        std::vector<uint64_t> offs;
        const uint64_t tot = arena_layout({100, 256, 257, 1}, offs);
        check(offs.size() == 4, "arena: one offset per array");
        check(offs[0] == 0 && offs[1] == 256 && offs[2] == 512 && offs[3] == 1024, "arena: offsets round each size up to 256");
        check(tot == 1280, "arena: the total is the sum of the rounded sizes");
        check(arena_layout({}, offs) == 0 && offs.empty(), "arena: no arrays, no bytes");
        const uint64_t layer = (uint64_t) 9800 * 1024 * 37;   // a multiple of 256: a layer's slots, unrounded
        std::vector<uint64_t> big({layer, layer});
        check(arena_layout(big, offs) == 2 * layer && offs[1] == layer, "arena: two layers' slots, back to back");
    }

    // the assertion of a pass (kvg_pass_ok): cells [0, end) must be mapped; the end is clamped to the context
    check(covers(4096, 4096, 131072), "covers: the start cells are mapped");
    check(!covers(4097, 4096, 131072), "covers: one cell past the mapped cells is a miss (the 11k-token prompt's case)");
    check(covers(0, 4096, 131072), "covers: an empty pass needs nothing");
    check(covers(200000, 131072, 131072), "covers: an end past the context is clamped to it");
    check(!covers(200000, 4096, 131072), "covers: a clamped end past the mapped cells is still a miss");

    // the cells one chunk of a source's rows holds: 2 MiB / 288 B = 7281 rows, so ratio 1 holds 7280 cells, ratio 4 holds 29120
    const uint64_t chunk = 2u << 20;
    check(cells_mapped(chunk, 288, 1) == 7280, "cells_mapped: a ratio-1 K/V row of 288 B: chunk 0 holds 7280 cells");
    check(cells_mapped(chunk, 288, 4) == 7280 * 4, "cells_mapped: the ratio multiplies the cells");
    check(cells_mapped(chunk, 80, 4) == (int64_t) (chunk / 80 - 1) * 4, "cells_mapped: index keys (80 B) of a ratio-4 source");
    check(cells_mapped(0, 288, 1) == 0 && cells_mapped(288, 288, 1) == 0, "cells_mapped: no rows, no cells");
    check(cells_mapped(chunk, 0, 1) == 0, "cells_mapped: an unknown row size holds nothing");

    if (failures == 0) std::printf("kvgrow_arith_test: all checks hold\n");
    return failures == 0 ? 0 : 1;
}
