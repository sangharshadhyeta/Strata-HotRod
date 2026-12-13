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

    // a first start (new key, nothing measured): the base is the default, the window graphs are priced at the seed
    {
        Terms t;
        t.default_mib = kFloorMib;
        t.base_mib = base_mib(kFloorMib, -1, -1);
        t.windows = 4;   // verify sizes 1..4
        CHECK(!closed_loop(t));
        CHECK(t.base_mib == 700);
        CHECK(window_mib(t) == 56);   // 4 x 14 MiB
        CHECK(reserve_mib(t, kSafe) == 756);
        CHECK(seed_base_mib(t, kSafe) == 700);   // a first start seeds with its base
    }

    // a first start on a seed: the seed is the base, the windows are priced on top
    {
        Terms t;
        t.base_mib = base_mib(kFloorMib, -1, 900);
        t.windows = 6;
        t.window_bytes = 10 * kMiB;
        CHECK(reserve_mib(t, kSafe) == 900 + 60);
    }

    // never below the old number: no windows, nothing measured -> exactly the base (QFN's 700 is unchanged)
    {
        Terms t;
        t.base_mib = base_mib(700, -1, -1);
        t.windows = 0;
        CHECK(window_mib(t) == 0);
        CHECK(reserve_mib(t, kSafe) == 700);
    }

    // the example of the bug: the last run used 700 MiB, its lowest free was 208 MiB, the safe line is 512 MiB -> 1004 MiB, rounded up to the 64 MiB step: 1024 MiB
    // (no separate overhead or margin: the measurement already holds every allocation made after the cache)
    {
        Terms t;
        t.used_mib = 700;
        t.min_free_mib = 208;
        t.windows = 6;
        t.windows_prev = 6;
        t.window_bytes = 16 * kMiB;
        CHECK(closed_loop(t));
        CHECK(loop_base_mib(t, kSafe) == 1088);
        CHECK(window_mib(t) == 0);   // the same windows as the last run: already in its reserve
        CHECK(reserve_mib(t, kSafe) == 1088);
    }

    // the closed loop's floor: a lowest free far above the safe line cannot take the reserve below the default
    {
        Terms t;
        t.default_mib = kFloorMib;
        t.used_mib = 700;
        t.min_free_mib = 900;   // 700 - 900 + 512 = 312
        CHECK(loop_base_mib(t, kSafe) == 700);
        CHECK(reserve_mib(t, kSafe) == 700);
    }

    // a Windows floor (2560) is the closed loop's floor too
    {
        Terms t;
        t.default_mib = 2560;
        t.used_mib = 2600;
        t.min_free_mib = 2400;   // 2600 - 2400 + 1024 = 1224
        CHECK(loop_base_mib(t, 1024) == 2560);
    }

    // extra window graphs: 6 this start, 4 captured by the last run -> 2 more, 10 MiB each = 20 MiB on the closed loop's base
    {
        Terms t;
        t.used_mib = 700;
        t.min_free_mib = 208;
        t.windows = 6;
        t.windows_prev = 4;
        t.window_bytes = 10 * kMiB;
        CHECK(window_mib(t) == 20);
        CHECK(reserve_mib(t, kSafe) == 1088 + 20);
    }

    // fewer window graphs than the last run captured add nothing (the reserve it ended with already holds them)
    {
        Terms t;
        t.used_mib = 700;
        t.min_free_mib = 208;
        t.windows = 2;
        t.windows_prev = 4;
        t.window_bytes = 10 * kMiB;
        CHECK(window_mib(t) == 0);
        CHECK(reserve_mib(t, kSafe) == 1088);
    }

    // the window cost is in bytes: a capture of one MiB + 1 KiB prices 2 MiB for one window (rounded up to whole MiB)
    {
        Terms t;
        t.used_mib = 700;
        t.min_free_mib = 208;
        t.windows = 1;
        t.windows_prev = 0;
        t.window_bytes = kMiB + 1024;
        CHECK(window_mib(t) == 2);
        CHECK(reserve_mib(t, kSafe) == 1088 + 2);
    }

    // a new context seeded from a closed-loop run: the seed holds the base without the window graphs that run captured
    // (4 x 14 MiB = 56): 1088 (1004 + 32 rounded up to the step) - 56 = 1032, and never below the default
    {
        Terms t;
        t.used_mib = 700;
        t.min_free_mib = 208;
        t.windows = 4;
        t.windows_prev = 4;
        CHECK(seed_base_mib(t, kSafe) == 1032);
        Terms low;
        low.default_mib = kFloorMib;
        low.used_mib = 700;
        low.min_free_mib = 500;   // loop base 712 + 32 rounded up to 768, less 56 -> 712, above the 700 floor
        low.windows_prev = 4;
        CHECK(seed_base_mib(low, kSafe) == 712);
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
