// The automatic VRAM reserve's arithmetic (vram_reserve_rules.hpp): no GPU, no model.
#include <cstdio>
#include <cstdint>
#include <vector>

#include "strata/program/vram_reserve_rules.hpp"

using namespace strata::program::vram_reserve_rules;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    const int64_t kSafe = 512;   // kVramSafeMib on Linux

    // a new key with nothing measured: the base is the default, the extras are the priced windows only (the seed per window)
    {
        Terms t;
        t.windows = 4;   // verify sizes 1..4
        CHECK(base_mib(kFloorMib, -1, -1) == 700);
        CHECK(extra_mib(t, kSafe) == (4 * kWindowSeedBytes + kMiB - 1) / kMiB);   // 4 x 14 MiB = 56
        CHECK(extra_mib(t, kSafe) == 56);
        CHECK(margin_mib(t, kSafe) == 0);
    }

    // never below the old number: no windows, nothing measured -> exactly the base (QFN's 700 is unchanged)
    {
        Terms t;
        t.windows = 0;
        CHECK(extra_mib(t, kSafe) == 0);
        CHECK(base_mib(700, -1, -1) + extra_mib(t, kSafe) == 700);
    }

    // measured overhead and margin: min free 100 MiB seen -> margin 412; overhead 300 MiB
    {
        Terms t;
        t.windows = 2;
        t.window_bytes = 10 * kMiB;
        t.overhead_bytes = 300 * kMiB;
        t.min_free_mib = 100;
        CHECK(margin_mib(t, kSafe) == 412);
        CHECK(extra_mib(t, kSafe) == 20 + 300 + 412);
    }

    // a lowest free above the safe line: the margin keeps its floor of 128 MiB
    {
        Terms t;
        t.min_free_mib = 2000;
        CHECK(margin_mib(t, kSafe) == kMarginMinMib);
        CHECK(extra_mib(t, kSafe) == kMarginMinMib);
    }

    // the extras never make the reserve smaller: a negative overhead (the lowest free above the cache's free) counts as nothing
    {
        Terms t;
        t.overhead_bytes = -50 * kMiB;
        t.windows = -3;
        CHECK(extra_mib(t, kSafe) == 0);
    }

    // the base: the learned value wins but never goes below the default (a Windows floor of 2560 stays)
    CHECK(base_mib(700, 900, 1200) == 900);
    CHECK(base_mib(700, 400, 1200) == 700);
    CHECK(base_mib(700, -1, 1200) == 1200);
    CHECK(base_mib(700, -1, 300) == 700);
    CHECK(base_mib(2560, 1000, -1) == 2560);

    // nearest seed: the same GPU's seed with the closest context; ties keep the first listed; none -> -1
    {
        std::vector<Seed> none;
        CHECK(nearest_seed(none, 32768) == -1);
        const std::vector<Seed> s{{8192, 900}, {65536, 1500}, {32768, 1100}};
        CHECK(nearest_seed(s, 32768) == 1100);   // exact
        CHECK(nearest_seed(s, 40000) == 1100);   // 7232 away, 25536 from 65536
        CHECK(nearest_seed(s, 60000) == 1500);   // 5536 away from 65536
        CHECK(nearest_seed(s, 10000) == 900);    // 1808 away from 8192
        const std::vector<Seed> tie{{1000, 5}, {3000, 7}};
        CHECK(nearest_seed(tie, 2000) == 5);
    }

    if (failed == 0) std::printf("vram_reserve_test: all checks passed\n");
    return failed == 0 ? 0 : 1;
}
