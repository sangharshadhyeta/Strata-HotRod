// tests/cuda/route_resident_generic_test.cu - the stand-in kernels' generic instance (K = 0: the run-time top-k of the config).
//   (512, 10) and (256, 8): the generic instance and the compiled instance, on the same logits, residency and router picks, must give
//   bit-identical ids and weights.  This is the check that the run-time bounds reproduce the compiled code.
//   (128, 6) and (64, 16): no compiled instance; the generic one runs.  Invariants only (the rule is not re-implemented on the CPU here):
//   ids in range and unique per row, weights finite and >= 0, and a row the stand-ins changed has weights summing to 1 (the kernel's
//   softmax over its picks; no learned pair correction is set).  The k = 16 case reaches the last detail counter (index 33 + 15).
// Exit 77 without a CUDA device.  Written, not built or run on the serving machine.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/route_shapes.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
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

bool cuda_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
    ++failures;
    return false;
}

// One (experts, k) case.  The router writes the picks; the stand-in stage runs on them.  compare = true: the compiled instance (generic = false)
// and the generic instance (generic = true) must agree bit for bit.  compare = false: only the generic one runs (no compiled instance exists),
// and the invariants are checked.
void run_case(int ne, int k, int n_tok, bool compare, unsigned seed, cudaStream_t s) {
    const size_t L = (size_t) n_tok * (size_t) ne, P = (size_t) n_tok * (size_t) k;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::bernoulli_distribution resident(0.5);
    std::vector<float> h_logits(L);
    for (auto& v : h_logits) v = nd(rng);
    std::vector<int32_t> h_res(ne);
    for (int e = 0; e < ne; ++e) h_res[e] = resident(rng) ? e : -1;   // >= 0: resident (the kernel's `res` test)

    float *d_logits = nullptr, *d_w0 = nullptr, *d_wA = nullptr, *d_wB = nullptr;
    int32_t *d_res = nullptr, *d_id0 = nullptr, *d_idA = nullptr, *d_idB = nullptr;
    bool ok = cuda_ok(cudaMalloc(&d_logits, L * sizeof(float)), "malloc logits") &&
              cuda_ok(cudaMalloc(&d_w0, P * sizeof(float)), "malloc w0") && cuda_ok(cudaMalloc(&d_wA, P * sizeof(float)), "malloc wA") &&
              cuda_ok(cudaMalloc(&d_wB, P * sizeof(float)), "malloc wB") && cuda_ok(cudaMalloc(&d_res, ne * sizeof(int32_t)), "malloc res") &&
              cuda_ok(cudaMalloc(&d_id0, P * sizeof(int32_t)), "malloc id0") && cuda_ok(cudaMalloc(&d_idA, P * sizeof(int32_t)), "malloc idA") &&
              cuda_ok(cudaMalloc(&d_idB, P * sizeof(int32_t)), "malloc idB");
    if (!ok) return;
    cuda_ok(cudaMemcpy(d_logits, h_logits.data(), L * sizeof(float), cudaMemcpyHostToDevice), "copy logits");
    cuda_ok(cudaMemcpy(d_res, h_res.data(), ne * sizeof(int32_t), cudaMemcpyHostToDevice), "copy res");

    route_cfg_set_experts(ne, k);
    // the router's own picks (the stand-in stage's input); the generic router path for every shape that is not pinned
    native_router_topk(d_logits, d_id0, d_w0, ne, k, n_tok, s);
    cuda_ok(cudaStreamSynchronize(s), "router");
    cuda_ok(cudaMemcpy(d_idA, d_id0, P * sizeof(int32_t), cudaMemcpyDeviceToDevice), "copy picks A");
    cuda_ok(cudaMemcpy(d_wA, d_w0, P * sizeof(float), cudaMemcpyDeviceToDevice), "copy weights A");
    cuda_ok(cudaMemcpy(d_idB, d_id0, P * sizeof(int32_t), cudaMemcpyDeviceToDevice), "copy picks B");
    cuda_ok(cudaMemcpy(d_wB, d_w0, P * sizeof(float), cudaMemcpyDeviceToDevice), "copy weights B");

    // the stand-in stage with every optional input off (defaults): margin and floor from route_cfg_init
    // (args after `stream`: want, rows, repl, ring, cheap, bstats, row_shift, pair_c, lrn_rec, layer, pair_pe, mev, row_base, margin_out,
    //  sub, lp, cand, generic_instance)
    auto standin = [&](int32_t* ids, float* w, bool generic) {
        native_route_resident(d_logits, ids, w, d_res, n_tok, nullptr, s, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                              nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr, nullptr, nullptr, nullptr, generic);
    };
    if (compare) {
        standin(d_idA, d_wA, false);   // the compiled instance for (ne, k)
        standin(d_idB, d_wB, true);    // the generic instance
    } else {
        standin(d_idA, d_wA, false);   // no compiled instance: the generic one by the dispatch
    }
    cuda_ok(cudaStreamSynchronize(s), "stand-ins");

    std::vector<int32_t> h_id0(P), h_idA(P), h_idB(P);
    std::vector<float> h_w0(P), h_wA(P), h_wB(P);
    cuda_ok(cudaMemcpy(h_id0.data(), d_id0, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "read id0");
    cuda_ok(cudaMemcpy(h_w0.data(), d_w0, P * sizeof(float), cudaMemcpyDeviceToHost), "read w0");
    cuda_ok(cudaMemcpy(h_idA.data(), d_idA, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "read idA");
    cuda_ok(cudaMemcpy(h_wA.data(), d_wA, P * sizeof(float), cudaMemcpyDeviceToHost), "read wA");
    cuda_ok(cudaMemcpy(h_idB.data(), d_idB, P * sizeof(int32_t), cudaMemcpyDeviceToHost), "read idB");
    cuda_ok(cudaMemcpy(h_wB.data(), d_wB, P * sizeof(float), cudaMemcpyDeviceToHost), "read wB");

    std::printf("case experts=%d k=%d rows=%d %s\n", ne, k, n_tok, compare ? "(compiled vs generic)" : "(generic invariants)");

    if (compare) {
        CHECK(std::memcmp(h_idA.data(), h_idB.data(), P * sizeof(int32_t)) == 0, "compiled and generic ids differ");
        CHECK(std::memcmp(h_wA.data(), h_wB.data(), P * sizeof(float)) == 0, "compiled and generic weights differ");
    }
    // invariants on the instance whose output is checked (A), both modes
    int changed_rows = 0;
    for (int r = 0; r < n_tok; ++r) {
        std::set<int32_t> seen;
        bool row_ok = true, row_changed = false;
        float sum = 0.0f;
        for (int q = 0; q < k; ++q) {
            const size_t i = (size_t) r * k + q;
            const int32_t e = h_idA[i];
            if (e < 0 || e >= ne) row_ok = false;
            if (!seen.insert(e).second) row_ok = false;
            if (!std::isfinite(h_wA[i]) || h_wA[i] < 0.0f) row_ok = false;
            sum += h_wA[i];
            if (e != h_id0[i]) row_changed = true;
        }
        CHECK(row_ok, "a row's ids are out of range, repeated, or a weight is not finite and >= 0");
        if (row_changed) {
            ++changed_rows;
            CHECK(std::fabs(sum - 1.0f) < 1e-4f, "a changed row's weights do not sum to 1 (the softmax over its picks)");
        }
    }
    CHECK(changed_rows > 0, "the stand-ins changed no row: the case tests nothing");
    std::printf("  rows changed by stand-ins: %d of %d\n", changed_rows, n_tok);

    cudaFree(d_logits); cudaFree(d_w0); cudaFree(d_wA); cudaFree(d_wB);
    cudaFree(d_res); cudaFree(d_id0); cudaFree(d_idA); cudaFree(d_idB);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::fprintf(stderr, "route_resident_generic_test: no CUDA device, skipped\n");
        return 77;
    }
    cudaStream_t s = nullptr;
    if (!cuda_ok(cudaStreamCreate(&s), "stream")) return 1;
    // lo = 0 (every rank may take a stand-in), hi = the last rank, margin 2 logits, no edge rank
    route_cfg_init(0, kRouteMaxK - 1, 2.0f, -1.0f);
    route_detail_alloc();   // the detail counters (rows <= 8) are written, so the index 33 + k - 1 is exercised

    // compiled shapes: the generic instance must reproduce the compiled one bit for bit
    run_case(512, 10, 8, true, 1, s);
    run_case(256, 8, 8, true, 2, s);
    run_case(512, 10, 3, true, 3, s);
    // no compiled instance: invariants of the generic instance
    run_case(128, 6, 8, false, 4, s);
    run_case(64, 16, 8, false, 5, s);

    cudaStreamDestroy(s);
    if (failures != 0) {
        std::fprintf(stderr, "route_resident_generic_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("route_resident_generic_test: ok\n");
    return 0;
}
