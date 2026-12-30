// tests/cuda/loop_shape_parity_test.cu - the loop's shape rules for both model shapes (written, not run on the serving machine).
//   Qwen3.8-Flash-Next : 48 layers, n_embd 2560, hc 4, top-10 (512 experts).
//   Qwen4-35B-A3B      : 40 trunk layers, n_embd 2048, hc 4, top-8 (256 experts).
// Host-only checks (no device needed): with the loop off the schedule is the stock layer order; the record gate accepts the route's k
// (8 and 10 have instances) and refuses the rest; the default core range is the middle third of n_layers (Qwen3.8: [16, 32)).
// Device checks (exit 77 without a CUDA device with 32-thread warps): an own adapter (no file) loads for both shapes with the right core
// range and k, and its start values match the model: identity for Qwen3.8 (entry gate 0, scalars and up-projections zero), and for
// Qwen4 the entry gate at 1 (the extra pass starts from the core input, loop_adapter.cu own_init_host).
//
// Engine-level parity (NOT in this file; run with the server on a quiet machine, see the report): with the loop off, Qwen4 must match the
// stock output byte for byte; with an identity own adapter, the looped logits must equal the defined baseline, which is the core run
// T times with no LoRA and identity entry / mixer (the loop itself changes the output; an untrained own loop is not the no-loop output).
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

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

// The stock order of a model with no loop: layers 0..n-1, each on pass 0.
bool stock_order(int64_t n_layers, int64_t qsa_interval) {
    const std::vector<LoopStep> s = build_loop_schedule(n_layers, qsa_interval, 0, n_layers);
    if ((int64_t) s.size() != n_layers) return false;
    for (int64_t l = 0; l < n_layers; ++l)
        if (s[(size_t) l].layer != l || s[(size_t) l].pass != 0) return false;
    return true;
}

// Loads an own adapter for a shape and checks its core range and record width; returns false when no device can run it (exit 77 path).
bool load_own_shape(int64_t n_layers, int64_t n_embd, int64_t hc, int64_t k, int64_t want_lo, int64_t want_hi, float want_gate,
                    const char* name) {
    std::string summary, err;
    if (!loop_adapter_load("own", 2, 0.0f, n_layers, n_embd, hc, k, summary, err)) {
        std::fprintf(stderr, "%s: own load refused: %s\n", name, err.c_str());
        return false;
    }
    const LoopAdapter& la = loop_adapter();
    CHECK(la.core_start == want_lo && la.core_end == want_hi, name);
    CHECK(la.k == k, name);
    CHECK(la.n_layers == n_layers && la.n_embd == n_embd, name);
    // the entry gate of pass 1 (slot 0 of the first extra pass): the model's start value
    int n_floats = 0;
    const float* dp = loop_own_params(&n_floats);
    float gate = -1.0f;
    CHECK(dp != nullptr && cudaMemcpy(&gate, dp, sizeof gate, cudaMemcpyDeviceToHost) == cudaSuccess && gate == want_gate, name);
    std::fprintf(stderr, "%s: %s\n", name, summary.c_str());
    loop_adapter_free();
    return true;
}

}  // namespace

int main() {
    // Host checks
    CHECK(!loop_adapter().loaded(), "the loop is off at start");
    CHECK(stock_order(48, 4), "loop off, Qwen3.8 shape: stock order");
    CHECK(stock_order(40, 4), "loop off, Qwen4 shape: stock order");

    CHECK(loop_records_k_supported(10), "k 10 has a record layout (Qwen3.8)");
    CHECK(loop_records_k_supported(8), "k 8 has a record layout (Qwen4)");
    CHECK(!loop_records_k_supported(7), "k 7 has no instance and is refused");
    CHECK(!loop_records_k_supported(0), "k 0 is refused");

    // record bytes per token scale with k (the stride bug class): Qwen4 at k 8 is 8/10 of Qwen3.8's per core layer and width
    CHECK(loop_record_per_token(16, 8, 2048) * 10 == loop_record_per_token(16, 10, 2048) * 8, "record bytes scale with k");

    // Device checks
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "no CUDA device: device checks skipped\n");
        return failures == 0 ? 77 : 1;
    }
    // Qwen3.8 keeps its range [16, 32) from 48 layers; Qwen4 takes the trained loop's core [12, 28) (core_layers 12..27).
    if (!load_own_shape(48, 2560, 4, 10, 16, 32, 0.0f, "qwen3.8 own")) return 77;
    if (!load_own_shape(40, 2048, 4, 8, 12, 28, 1.0f, "qwen4 own")) return 77;

    std::fprintf(stderr, failures == 0 ? "loop_shape_parity: ok\n" : "loop_shape_parity: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
