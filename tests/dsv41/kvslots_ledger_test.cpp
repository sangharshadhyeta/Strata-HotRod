// Strata. tests/dsv41/kvslots_ledger_test.cpp - the --kv-grow ownership ledger (src/dsv41/ds4_kvslots.hpp), CPU only.
// Exit 0 when every check holds.  Covers the moves a grow and a trim make (expert -> K/V and back), and their refusals:
// a refused move must leave the ledger exactly as it was.
#include "../../src/dsv41/ds4_kvslots.hpp"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

using strata::ds4::kvslots::Kind;
using strata::ds4::kvslots::Ledger;
using strata::ds4::kvslots::Owner;

}  // namespace

int main() {
    // a 10-granule arena with experts 100..103 in granules 0..3 and the rest free
    Ledger L(10);
    std::string why;
    for (int64_t g = 0; g < 4; ++g) check(L.assign_expert(g, 100 + g, why), "assign a free granule to an expert");
    check(L.count(Kind::Expert) == 4 && L.count(Kind::Free) == 6, "4 experts and 6 free after the setup");
    check(L.check(4, 0).empty(), "the setup is consistent");

    // a grow: evict the expert in granule 3 and give the granule to K/V pool 0
    check(L.give_to_kv(3, 0, 103, why), "expert 103 is evicted and its granule goes to K/V pool 0");
    check(L.owner(3) == Owner{Kind::Kv, 0}, "granule 3 is now K/V pool 0");
    check(L.check(3, 1).empty(), "after the grow: 3 experts, 1 K/V granule, consistent");

    // a free granule goes to K/V with no eviction (evict is ignored for a free granule)
    check(L.give_to_kv(4, 0, -1, why), "a free granule goes to K/V");
    check(L.check(3, 2).empty(), "two K/V granules, three experts");

    // a trim: K/V pool 0 gives granule 4 back, it becomes free; then an expert takes it again
    check(L.release_kv(4, 0, why), "K/V pool 0 releases granule 4");
    check(L.owner(4) == Owner{}, "granule 4 is free again");
    check(L.assign_expert(4, 200, why), "a free granule takes an expert again");
    check(L.check(4, 1).empty(), "back to four experts, one K/V granule");

    // the refusals below each leave the ledger as it was (checked per case)
    // refusal: assign to a granule that is not free
    check(!L.assign_expert(0, 300, why) && !why.empty(), "an expert cannot take a granule that holds one");
    check(L.owner(0) == Owner{Kind::Expert, 100}, "granule 0 still holds expert 100 after the refusal");

    // refusal: give to K/V a granule that is already K/V
    why.clear();
    check(!L.give_to_kv(3, 1, -1, why) && !why.empty(), "a granule the K/V holds cannot be given to K/V again");
    check(L.owner(3) == Owner{Kind::Kv, 0}, "granule 3 still belongs to pool 0");

    // refusal: evict the wrong expert
    why.clear();
    check(!L.give_to_kv(1, 0, 999, why), "evicting an expert other than the one there is refused");
    check(L.owner(1) == Owner{Kind::Expert, 101}, "granule 1 still holds expert 101");

    // refusal: release K/V by the wrong pool, or release a granule that is not K/V
    why.clear();
    check(!L.release_kv(3, 1, why), "a K/V granule cannot be released by another pool");
    check(L.owner(3) == Owner{Kind::Kv, 0}, "granule 3 still belongs to pool 0 after the wrong release");
    check(!L.release_kv(0, 0, why), "an expert granule is not released as K/V");

    // refusal: release an expert that is not there
    why.clear();
    check(!L.release_expert(1, 999, why), "releasing an expert that is not on the granule is refused");
    check(L.release_expert(1, 101, why), "releasing the expert that is there works");
    check(L.owner(1) == Owner{}, "granule 1 is free after its expert left");

    // refusals: out of range
    why.clear();
    check(!L.assign_expert(10, 1, why) && !why.empty(), "granule 10 is out of range (size 10)");
    check(!L.assign_expert(-1, 1, why), "granule -1 is out of range");
    check(!L.give_to_kv(99, 0, -1, why), "a far granule is out of range");
    check(L.owner(99) == Owner{}, "an out-of-range owner reads as free, not as an error");

    // the engine's counts: a mismatch is reported, not hidden
    const auto bad = L.check(99, 0);
    check(bad.size() == 2, "a wrong expert count and a wrong K/V count are both reported");

    // a zero-size and a negative-size arena are empty, not a crash
    Ledger z(0);
    check(z.size() == 0 && z.check(0, 0).empty(), "an empty arena is consistent with zero counts");
    Ledger neg(-5);
    check(neg.size() == 0, "a negative size is an empty arena");

    if (failures == 0) std::printf("kvslots_ledger_test: all checks hold\n");
    return failures == 0 ? 0 : 1;
}
