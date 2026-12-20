// CPU-only test of include/strata/core/gpu_budget.hpp with a fake device-free reader (no CUDA).
#include "strata/core/gpu_budget.hpp"

#include <cstdio>
#include <cstdlib>

using strata::core::GpuBudget;
using strata::core::gpu_budget;

static int g_fail = 0;
#define EXPECT_EQ(a, b)                                                                              \
    do {                                                                                             \
        long long va = (long long) (a), vb = (long long) (b);                                        \
        if (va != vb) {                                                                              \
            std::fprintf(stderr, "%s:%d: %s = %lld, expected %lld\n", __FILE__, __LINE__, #a, va, vb); \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

static const int64_t kGiB = 1ll << 30;
static int64_t g_device_free = 0;   // the fake card's free bytes, shared by both engines

int main() {
    GpuBudget& b = gpu_budget();
    b.set_free_fn([] { return g_device_free; });

    // no grant: avail returns its argument, held is 0 (single-engine behaviour)
    g_device_free = 10 * kGiB;
    b.begin_load(0);
    g_device_free = 7 * kGiB;
    EXPECT_EQ(b.granted(0), 0);
    EXPECT_EQ(b.avail(0, 7 * kGiB), 7 * kGiB);
    EXPECT_EQ(b.held(0), 3 * kGiB);   // held is reported even without a grant; avail ignores it then

    // grant 5 GiB, start free 10, now free 7 -> held 3, avail = min(7, 5 - 3) = 2
    b.set_grant(1, 5 * kGiB);
    g_device_free = 10 * kGiB;
    b.begin_load(1);
    g_device_free = 7 * kGiB;
    EXPECT_EQ(b.granted(1), 5 * kGiB);
    EXPECT_EQ(b.held(1), 3 * kGiB);
    EXPECT_EQ(b.avail(1, 7 * kGiB), 2 * kGiB);
    // device free below the remaining grant: the device figure wins
    EXPECT_EQ(b.avail(1, 1 * kGiB), 1 * kGiB);

    // clamps: free rising above the start gives held 0; using more than the grant gives avail 0
    g_device_free = 12 * kGiB;
    EXPECT_EQ(b.held(1), 0);
    EXPECT_EQ(b.avail(1, 12 * kGiB), 5 * kGiB);
    g_device_free = 2 * kGiB;   // engine 1 took 8 GiB, grant 5
    EXPECT_EQ(b.held(1), 8 * kGiB);
    EXPECT_EQ(b.avail(1, 2 * kGiB), 0);

    // negative grant is no grant
    b.set_grant(2, -4 * kGiB);
    EXPECT_EQ(b.granted(2), 0);
    EXPECT_EQ(b.avail(2, 3 * kGiB), 3 * kGiB);

    // two engines are independent: engine 2 has no begin_load, so held 0
    b.set_grant(2, 4 * kGiB);
    EXPECT_EQ(b.held(2), 0);
    EXPECT_EQ(b.avail(2, 2 * kGiB), 2 * kGiB);
    EXPECT_EQ(b.held(1), 8 * kGiB);

    if (g_fail == 0) std::printf("gpu_budget_test: all checks passed\n");
    return g_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
