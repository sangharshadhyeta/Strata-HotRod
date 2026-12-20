// Strata. tests/dsv41/arena_bands_test.cpp - the two-band expert arena arithmetic (src/dsv41/ds4_arena_bands.hpp), CPU only.
// Exit 0 when every check holds.  Build: g++ -std=c++17 -Wall -Wextra -I. tests/dsv41/arena_bands_test.cpp -o arena_bands_test
#include "../../src/dsv41/ds4_arena_bands.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using namespace strata::ds4::arena_bands;

// Four layers with unequal floors and maxima, unit sizes 512 and 1024 (multiples of 256), demands in a fixed order.
std::vector<LayerIn> sample() {
    return {
        {2, 5, 512, 3.0},    // layer 0: floor 2, 3 growth slots, hottest
        {2, 3, 512, 1.0},    // layer 1: floor 2, 1 growth slot
        {1, 4, 1024, 2.0},   // layer 2: floor 1, 3 growth slots, bigger slots
        {3, 3, 512, 0.5},    // layer 3: floor 3, no growth (full == floor)
    };
}

}  // namespace

int main() {
    const uint64_t gran = 2048;
    const Layout L = make(sample(), gran);

    // floor band: 2*512 + 2*512 + 1*1024 + 3*512 = 4608 bytes, rounded to whole chunks
    check(L.floor_bytes == 6144, "floor band is the floors rounded to whole chunks");
    check(L.rounds == 3, "growth rounds = the largest growth count (3)");
    // growth slots: layer 0 has 3 (512 each), layer 1 has 1 (512), layer 2 has 3 (1024), layer 3 has none
    check(L.total == 6144 + 3 * 512 + 512 + 3 * 1024, "the arena is the floor band plus every growth slot");

    // every slot of every layer is inside the arena and no two slots overlap
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    bool in_bounds = true;
    for (size_t l = 0; l < L.in.size(); ++l)
        for (int64_t s = 0; s < L.in[l].full; ++s) {
            const uint64_t off = slot_offset(L, l, s);
            if (off == kNone || off + L.in[l].unit > L.total) in_bounds = false;
            else spans.emplace_back(off, off + L.in[l].unit);
        }
    check(in_bounds, "every slot addresses bytes inside the arena");
    std::sort(spans.begin(), spans.end());
    bool disjoint = true;
    for (size_t i = 1; i < spans.size(); ++i)
        if (spans[i].first < spans[i - 1].second) disjoint = false;
    check(disjoint, "no two slots overlap");

    // slots below the floor sit in the floor band; a growth slot never does
    bool floor_in_band = true;
    for (size_t l = 0; l < L.in.size(); ++l)
        for (int64_t s = 0; s < L.in[l].floor; ++s) {
            const uint64_t off = slot_offset(L, l, s);
            if (off + L.in[l].unit > L.floor_bytes) floor_in_band = false;
        }
    check(floor_in_band, "a floor slot lies inside the floor band");
    check(slot_offset(L, 0, 5) == kNone && slot_offset(L, 9, 0) == kNone && slot_offset(L, 0, -1) == kNone,
          "slots outside the layout have no offset");

    // the floor is mapped from the smallest budget: budget 0 maps the floor band and every layer keeps its floor
    const uint64_t m0 = mapped_for_budget(L, 0);
    check(m0 == L.floor_bytes, "a zero budget maps exactly the floor band");
    check(floor_mapped(L, m0), "the floor is mapped at the smallest budget");
    const auto c0 = slots_mapped(L, m0);
    bool floor_kept = true;
    for (size_t l = 0; l < L.in.size(); ++l)
        if (c0[l] < L.in[l].floor) floor_kept = false;
    check(floor_kept, "every layer keeps its floor slots at the smallest budget");
    check(c0[0] == 2 && c0[1] == 2 && c0[2] == 1 && c0[3] == 3, "the smallest budget maps the floors only");

    // growth is even: at each whole-round boundary every layer has min(round, its growth) extra slots
    bool even = true;
    for (int64_t k = 0; k <= L.rounds; ++k) {
        uint64_t bytes = L.floor_bytes;
        for (int64_t r = 0; r < k; ++r)
            for (size_t l = 0; l < L.in.size(); ++l)
                if (L.in[l].full - L.in[l].floor > r) bytes += round_up(L.in[l].unit, kAlign);
        const auto c = slots_mapped(L, bytes);
        for (size_t l = 0; l < L.in.size(); ++l) {
            const int64_t want = L.in[l].floor + std::min<int64_t>(k, L.in[l].full - L.in[l].floor);
            if (c[l] != want) even = false;
        }
    }
    check(even, "at each whole round every layer has one more slot than at the round before");

    // the whole arena maps every slot
    const auto call = slots_mapped(L, mapped_for_budget(L, ~(uint64_t) 0));
    bool all = true;
    for (size_t l = 0; l < L.in.size(); ++l)
        if (call[l] != L.in[l].full) all = false;
    check(all, "a budget past the arena maps every slot of every layer");

    // a partial round: one byte past the floor band plus one slot of the first round maps the hottest layer's slot first
    // (round 0 order by demand: layer 0 (3.0), layer 2 (2.0), layer 1 (1.0)); the slot of layer 0 ends at floor + 512 (its size)
    const auto c1 = slots_mapped(L, L.floor_bytes + 512);
    check(c1[0] == 3 && c1[1] == 2 && c1[2] == 1, "a partial round gives its slot to the hottest layer first");

    // cut monotone: a smaller mapped prefix never keeps more slots than a larger one
    bool mono = true;
    std::vector<int64_t> prev = slots_mapped(L, 0);
    for (uint64_t p = 0; p <= L.total; p += 256) {
        const auto cur = slots_mapped(L, p);
        for (size_t l = 0; l < cur.size(); ++l)
            if (cur[l] < prev[l]) mono = false;
        prev = cur;
    }
    check(mono, "the mapped slots never shrink as the mapped prefix grows");

    // zero growth: an empty arena (no layers) and a chunkless layout (gran 0) behave
    const Layout E = make({}, gran);
    check(E.total == 0 && E.floor_bytes == 0 && mapped_for_budget(E, 100) == 0, "an empty layout is empty");
    const Layout B = make(sample(), 0);
    check(B.floor_bytes == 4608 && mapped_for_budget(B, 100) == 4608, "without chunks the budget is clamped to the floor band");

    if (failures == 0) std::printf("arena_bands_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
