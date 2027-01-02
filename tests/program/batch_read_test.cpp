// batch_read.hpp: the pieces of a --batch prompt read, where the concurrent read runs (synthetic: no model, no GPU).
#include "strata/program/batch_read.hpp"

#include <cstdio>
#include <cstring>
#include <iterator>

using strata::program::batch_read_mode;
using strata::program::batch_read_piece;
using strata::program::ReadMode;
using strata::program::concurrent_read_off;
using strata::program::ConcurrentReadSetup;
using strata::program::piped_decode_budget_ms;
using strata::program::piped_read_lead_in;
using strata::program::piped_read_piece;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // no --batch, or the pipelined groups: one run
    CHECK(batch_read_piece(false, false, false, false, 2048, 8) == 0);
    CHECK(batch_read_piece(true, true, true, false, 2048, 8) == 0);
    // one GPU: a chunk per piece, whether or not a slot decodes (the yield point is the chunk boundary)
    CHECK(batch_read_piece(true, false, false, false, 2048, 8) == 8 * 2048);   // a single GPU, no slot decoding: several chunks (layer-major applies)
    CHECK(batch_read_piece(true, false, false, false, 2048, 4) == 4 * 2048);
    CHECK(batch_read_piece(true, false, false, false, 2048, 0) == 0);
    CHECK(batch_read_piece(true, false, false, true, 2048, 8) == 2 * 2048);   // beside decoding slots: two chunks (layer-major)
    CHECK(batch_read_piece(true, false, false, true, 2048, 8, 1) == 2048);    // --batch-quantum-ms: one
    // layer split with slots decoding: a chunk per piece as before
    CHECK(batch_read_piece(true, false, true, true, 2048, 8) == 2048);
    // layer split, nobody decoding: pieces of 8 chunks - the BYIELD of a shorter request can be taken (it was one run)
    CHECK(batch_read_piece(true, false, true, false, 2048, 8) == 8 * 2048);
    CHECK(batch_read_piece(true, false, true, false, 1024, 4) == 4096);
    // STRATA_BATCH_YIELD_CHUNKS=0 keeps the old single run
    CHECK(batch_read_piece(true, false, true, false, 2048, 0) == 0);
    // a degenerate chunk never gives a zero piece
    CHECK(batch_read_piece(true, false, false, true, 0, 8) == 2);   // beside decoding slots: two chunks (never 0)
    CHECK(batch_read_piece(true, false, false, false, 0, 8) == 8);  // no slot decoding: 8 chunks of at least 1 token
    // a piece is always a multiple of the chunk
    for (int64_t c : {256, 1000, 2048, 4096})
        for (int64_t k : {1, 3, 8, 16}) CHECK(batch_read_piece(true, false, true, false, c, k) % c == 0);
    // concurrent_read_off (STRATA_PIPED_CONCURRENT): runs with nothing set; each setting alone keeps it off, named
    CHECK(concurrent_read_off({}) == nullptr);
    bool ConcurrentReadSetup::*const each[] = {
        &ConcurrentReadSetup::prefill_help, &ConcurrentReadSetup::split_mtp_batch, &ConcurrentReadSetup::fs_slots,
        &ConcurrentReadSetup::pcie_dma,     &ConcurrentReadSetup::helper_caches,   &ConcurrentReadSetup::staged_source,
        &ConcurrentReadSetup::other_source};
    const char* named[std::size(each)] = {};
    auto same = [](const char* a, const char* b) { return a != nullptr && b != nullptr && std::strcmp(a, b) == 0; };
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        s.*each[i] = true;
        named[i] = concurrent_read_off(s);
        CHECK(named[i] != nullptr);
        for (size_t j = 0; j < i; ++j) CHECK(!same(named[i], named[j]));   // a reason of its own
    }
    CHECK(same(named[0], "STRATA_PREFILL_HELP"));
    CHECK(same(named[3], "--pcie-mode dma"));
    // with several, the first in the struct's order is named
    for (size_t i = 0; i < std::size(each); ++i) {
        ConcurrentReadSetup s;
        for (size_t j = i; j < std::size(each); ++j) s.*each[j] = true;
        CHECK(same(concurrent_read_off(s), named[i]));
    }
    // piped_read_piece (#1906): off -> one run; whole chunks, at least one, at most 32
    CHECK(piped_read_piece(0, 8192) == 0);
    CHECK(piped_read_piece(-5, 8192) == 0);
    CHECK(piped_read_piece(32768, 8192) == 32768);
    CHECK(piped_read_piece(20000, 8192) == 16384);      // rounded down to whole chunks
    CHECK(piped_read_piece(4096, 8192) == 8192);        // never below one chunk
    CHECK(piped_read_piece(1 << 30, 8192) == 32 * 8192);
    CHECK(piped_read_piece(5000, 0) == 32);             // chunk 0 guarded as 1 (and the cap applies)
    for (int64_t c : {1024, 2048, 6144, 8192})
        for (int64_t p : {1, 1000, 9000, 50000, 300000}) CHECK(piped_read_piece(p, c) % c == 0);   // the header's rule
    // piped_decode_budget_ms: share x piece, capped, floored; negatives are 0
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 400.0, 0.0) == 400.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.35, 3000.0, 0.0) == 700.0);
    CHECK(piped_decode_budget_ms(2000.0, 0.0, 400.0, 150.0) == 150.0);
    CHECK(piped_decode_budget_ms(2000.0, 2.0, 0.0, 0.0) == 4000.0);   // no cap
    CHECK(piped_decode_budget_ms(-5.0, -1.0, 400.0, -3.0) == 0.0);
    // piped_read_lead_in: on, beside decoding slots, within 1000 ms + the budget of the previous piecewise read's end
    CHECK(piped_read_lead_in(true, true, 0.0, 400.0));
    CHECK(piped_read_lead_in(true, true, 1400.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, 1401.0, 400.0));
    CHECK(!piped_read_lead_in(true, true, -1.0, 400.0));
    CHECK(!piped_read_lead_in(false, true, 0.0, 400.0));
    CHECK(!piped_read_lead_in(true, false, 0.0, 400.0));
    // the read policy: efficient interleaving stays; otherwise Smith's order
    const std::vector<double> three_shorts = {55000.0, 55000.0, 55000.0};   // 3 slots with ~55 s of decoding left, the read 41 s alone
    using strata::program::batch_tokens_left;
    CHECK(batch_tokens_left(0, 0, 8000) == 256);          // no reply yet
    CHECK(batch_tokens_left(500, 100, 8000) == 400);      // short of the last reply
    CHECK(batch_tokens_left(500, 495, 8000) == 16);       // nearly there
    CHECK(batch_tokens_left(58, 2000, 12000) == 2000);    // past it: a long one, as much again
    CHECK(batch_tokens_left(58, 2000, 100) == 100);       // never past the request's limit
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.9, 0.9, 50) == ReadMode::kInterleave);       // both efficient
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.6, 0.67, 50) == ReadMode::kInterleave);      // 0.6 and 0.67 pass a 50% gate (the speeds the user called good)
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.6, 0.57, 75) == ReadMode::kDecodeFirst);     // the measured 21 Nov numbers fail a 75% gate: 3/55000 > 1/41000, decode first
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.4, 0.9, 50) == ReadMode::kDecodeFirst);      // decode efficiency below the gate
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.9, 0.4, 50) == ReadMode::kDecodeFirst);      // read efficiency below the gate
    CHECK(batch_read_mode({200000.0, 200000.0, 200000.0}, 41000.0, 0.4, 0.4, 50) == ReadMode::kReadFirst);   // slots with 200 s left each: the read first (3/200000 < 1/41000)
    CHECK(batch_read_mode({2000.0, 2000.0, 90000.0}, 41000.0, 0.4, 0.4, 50) == ReadMode::kDecodeFirst);      // two nearly done: m = 2 gives 2/2000 = 1e-3 > 1/41000
    CHECK(batch_read_mode(three_shorts, 500.0, 0.4, 0.4, 50) == ReadMode::kReadFirst);          // a short read (0.5 s) beats any slot group: 1/500 > 3/55000
    CHECK(batch_read_mode(three_shorts, 41000.0, 0.1, 0.1, 0) == ReadMode::kInterleave);        // gate 0: always interleave
    CHECK(batch_read_mode({}, 41000.0, 0.1, 0.1, 50) == ReadMode::kInterleave);                 // no slot: nothing to order
    if (fails == 0) std::printf("batch_read_test: ok\n");
    return fails == 0 ? 0 : 1;
}
