// tests/core/loop_shape_cpu_test.cpp - the loop's host-side shape rules for both model shapes (CPU only, no CUDA).
//   Qwen3.8-Flash-Next : 48 layers, n_embd 2560, hc 4, top-10 (512 experts), core [16, 32).
//   Qwen4-35B-A3B      : 40 layers, n_embd 2048, hc 4, top-8 (256 experts),  core [13, 27).
// Covers the header-only pieces: the default core range, the record byte math, the pick status of a later pass (type 3) and the
// pinned picks of type 8, each at the route's k.  The device side (loop_adapter.cu) is covered by tests/cuda/loop_shape_parity_test.cu.
#include "strata/kernels/loop_adapter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace strata::kernels;

namespace {

int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

void test_core_range() {
    int lo = -1, hi = -1;
    loop_default_core_range(48, lo, hi);
    CHECK(lo == 16 && hi == 32, "Qwen3.8 (48 layers): default core is [16, 32)");
    loop_default_core_range(40, lo, hi);
    CHECK(lo == 13 && hi == 27, "Qwen4 (40 layers): default core is [13, 27)");
    // Qwen4's core holds 14 layers, 3 of them QSA (l % 4 == 3: 15, 19, 23); the QSA count from the two bounds must agree with a count
    int qsa = 0;
    for (int l = lo; l < hi; ++l)
        if (l % 4 == 3) ++qsa;
    CHECK(qsa == hi / 4 - lo / 4, "Qwen4 core: QSA count = hi/4 - lo/4 (the formula the loop's state carve uses)");
    CHECK(qsa == 3, "Qwen4 core: three QSA layers");
}

void test_record_bytes() {
    // the record of a core layer is k picks x n_embd fp16: it scales with k (Qwen4 at 8 is 8/10 of Qwen3.8 at 10 per core layer and width)
    CHECK(loop_record_per_token(16, 8, 2048) * 10 == loop_record_per_token(16, 10, 2048) * 8, "record bytes scale with k");
    CHECK(loop_record_per_token(14, 8, 2048) == 14 * 8 * 2048 * 2, "Qwen4 record: 14 core layers x 8 picks x 2048 x 2 bytes");
    CHECK(loop_keeps(6) && loop_keeps(4) && loop_keeps(7) && loop_keeps(8), "types 4, 6, 7, 8 keep pass 1's outputs");
    CHECK(!loop_keeps(1) && !loop_keeps(2) && !loop_keeps(3) && !loop_keeps(5), "types 1, 2, 3, 5 keep no record");
}

void test_pick_status(int k) {
    // row 0 of pass 1 picked experts 5, 9, 1, ... (k of them); the substitute served rank 1 (expert 9)
    std::vector<int32_t> orig((size_t) 2 * (size_t) k, -1);
    for (int q = 0; q < k; ++q) {
        orig[(size_t) q] = 5 + 4 * q;            // row 0
        orig[(size_t) k + (size_t) q] = 100 + q;  // row 1
    }
    const uint16_t sub[2] = {0x2, 0x0};   // row 0: rank 1 served by a substitute
    LoopPick lp;
    lp.orig = orig.data();
    lp.sub = sub;
    lp.on = true;
    const std::string tag = "k=" + std::to_string(k);
    CHECK(loop_pick_status(lp, 0, 9, k) == 1, (tag + ": a pass-1 substitute pick is status 1").c_str());
    CHECK(loop_pick_status(lp, 0, 5, k) == 2, (tag + ": a pass-1 real pick is status 2").c_str());
    CHECK(loop_pick_status(lp, 0, 1000, k) == 0, (tag + ": a new pick is status 0").c_str());
    // the last rank of the row is found at its own stride (a stride bug would read row 1's picks here)
    CHECK(loop_pick_status(lp, 0, 5 + 4 * (k - 1), k) == 2, (tag + ": the last rank of row 0 is found").c_str());
    CHECK(loop_pick_status(lp, 1, 100 + (k - 1), k) == 2, (tag + ": row 1 is found at row stride k").c_str());
    LoopPick off = lp;
    off.on = false;
    CHECK(loop_pick_status(off, 0, 5, k) == 0, (tag + ": the record is ignored when the rule is off").c_str());
}

void test_pin_row(int k) {
    // type 8: the row's k picks are pass 1's, in pass 1's order; the weights are the softmax of their logits over the k picks
    std::vector<float> logits(256, -10.0f);
    const int32_t pin[10] = {3, 17, 42, 99, 120, 200, 201, 202, 203, 204};
    for (int r = 0; r < k; ++r) logits[(size_t) pin[r]] = 0.5f * (float) (k - r);
    int32_t id[10] = {0};
    float w[10] = {0};
    loop_pin_row(logits.data(), pin, id, w, k);
    float sum = 0.0f;
    for (int r = 0; r < k; ++r) {
        CHECK(id[r] == pin[r], (std::string("pinned ids keep pass 1's order, k=") + std::to_string(k)).c_str());
        sum += w[r];
    }
    CHECK(std::fabs(sum - 1.0f) < 1e-5f, (std::string("pinned weights sum to 1, k=") + std::to_string(k)).c_str());
    CHECK(w[0] > w[k - 1], (std::string("the highest logit gets the largest weight, k=") + std::to_string(k)).c_str());
}

}  // namespace

int main() {
    test_core_range();
    test_record_bytes();
    test_pick_status(8);    // Qwen4
    test_pick_status(10);   // Qwen3.8
    test_pin_row(8);
    test_pin_row(10);
    std::fprintf(stderr, failures == 0 ? "loop_shape_cpu: ok\n" : "loop_shape_cpu: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
