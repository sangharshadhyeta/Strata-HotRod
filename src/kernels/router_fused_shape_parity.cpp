// src/kernels/router_fused_shape_parity.cpp - the shape-selected fused router (native_router.cu) against the generic router on the
// same inputs, for both compiled (experts, top-k) pairs: 512 x 10 (Qwen3.8 Flash-Next, n_embd 2560) and 256 x 8 (Qwen4-35B-A3B, n_embd 2048).
//
//   A. logits given (random gaussian, kTokens tokens x kSeeds seeds):
//        reference  router_top10 (generic: softmax with the sum in double, stable argsort, renormalised with the 2^-14 clamp)
//        candidate  native_router_topk(NE, K) (the fused top-k: float expf and sum, the same selection order and tie rule, the same clamp)
//   B. GEMV + top-k in one launch (STRATA_ROUTER_FUSED):
//        reference  bf16_gemv_fp32_mmvf_multi (the router GEMV, one launch) then router_top10
//        candidate  native_router_gemv_topk_fused(NE, K) on the same activations and bf16 weights
//
// Checks, per (shape, part):
//   * ids as a SET per token: the candidate's K ids must be the reference's K ids (order is not compared; both are in rank order,
//     but the set is what the routing uses).  Any token whose sets differ counts as a mismatch.
//   * weights, on tokens whose id sets match: each id's weight is compared with the same id's weight in the reference.
//     Max relative error |a - b| / max(|b|, 1e-6) must stay <= 1e-5.
//   * part B also compares the logits: a bit-exact match is expected (the GEMV emulates the two-launch arithmetic), and the number of
//     differing logits is printed.
// Exit 0 when every check passes, 1 otherwise.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr int kTokens = 2048;          // part A: tokens per seed
constexpr int kSeeds = 2;
constexpr int kRowsB = 4;              // part B: activation rows per launch (the fused kernel's staging bound)
constexpr int kLaunchesB = 64;         // part B: launches per seed (each with kRowsB rows)
constexpr double kWeightTol = 1e-5;    // relative, on the candidate's weights
constexpr double kWeightFloor = 1e-6;  // the relative error's denominator floor

struct Shape {
    int n_expert;
    int k;
    int n_in;   // the router GEMV's input width (n_embd): 2560 for Qwen3.8, 2048 for Qwen4-35B-A3B
};
constexpr Shape kShapes[] = {{512, 10, 2560}, {256, 8, 2048}};

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <typename T>
T* up(const std::vector<T>& h) {
    void* p = nullptr;
    check(cudaMalloc(&p, h.size() * sizeof(T) + 64), "malloc");
    check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}

template <typename T>
std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

struct Stats {
    long tokens = 0;
    long set_mismatches = 0;
    long weight_tokens = 0;
    double max_rel = 0.0;
    long logit_diffs = 0;   // part B only
};

// Compares one token's candidate (ids, weights) with the reference's, as sets; updates the weight error on a match.
void compare_token(const int32_t* ri, const float* rw, const int32_t* ci, const float* cw, int k, Stats& s) {
    ++s.tokens;
    std::vector<std::pair<int32_t, float>> ref(k), cand(k);
    for (int j = 0; j < k; ++j) {
        ref[j] = {ri[j], rw[j]};
        cand[j] = {ci[j], cw[j]};
    }
    std::sort(ref.begin(), ref.end());
    std::sort(cand.begin(), cand.end());
    for (int j = 0; j < k; ++j) {
        if (ref[j].first != cand[j].first) {
            ++s.set_mismatches;
            return;
        }
    }
    ++s.weight_tokens;
    for (int j = 0; j < k; ++j) {
        const double a = cand[j].second, b = ref[j].second;
        const double rel = std::fabs(a - b) / std::max(std::fabs(b), kWeightFloor);
        if (std::isnan(rel)) s.max_rel = HUGE_VAL;   // a NaN fails the tolerance
        else if (rel > s.max_rel) s.max_rel = rel;
    }
}

// Part A: native_router_topk(NE, K) against router_top10 on the same random logits.
Stats part_a(const Shape& sh, cudaStream_t st) {
    Stats s;
    const size_t nk = (size_t) kTokens * (size_t) sh.k;
    for (int seed = 0; seed < kSeeds; ++seed) {
        std::mt19937 rng(0x5eed1000u + 31u * (unsigned) seed + (unsigned) sh.n_expert);
        std::normal_distribution<float> gauss(0.0f, 1.0f);
        std::vector<float> lg((size_t) kTokens * (size_t) sh.n_expert);
        for (float& v : lg) v = gauss(rng);
        float* d_l = up(lg);
        int32_t* d_ri = nullptr;
        float* d_rw = nullptr;
        int32_t* d_ci = nullptr;
        float* d_cw = nullptr;
        check(cudaMalloc((void**) &d_ri, nk * sizeof(int32_t)), "ref ids");
        check(cudaMalloc((void**) &d_rw, nk * sizeof(float)), "ref weights");
        check(cudaMalloc((void**) &d_ci, nk * sizeof(int32_t)), "cand ids");
        check(cudaMalloc((void**) &d_cw, nk * sizeof(float)), "cand weights");

        strata::kernels::router_top10(d_l, kTokens, sh.n_expert, sh.k, d_ri, d_rw, st);
        strata::kernels::native_router_topk(d_l, d_ci, d_cw, sh.n_expert, sh.k, kTokens, st);
        check(cudaStreamSynchronize(st), "sync A");

        const std::vector<int32_t> ri = down(d_ri, nk), ci = down(d_ci, nk);
        const std::vector<float> rw = down(d_rw, nk), cw = down(d_cw, nk);
        for (int t = 0; t < kTokens; ++t) {
            const size_t o = (size_t) t * (size_t) sh.k;
            compare_token(ri.data() + o, rw.data() + o, ci.data() + o, cw.data() + o, sh.k, s);
        }
        cudaFree(d_l);
        cudaFree(d_ri);
        cudaFree(d_rw);
        cudaFree(d_ci);
        cudaFree(d_cw);
    }
    return s;
}

// Part B: the fused GEMV + top-k against the two-launch path (bf16 GEMV, then router_top10) on the same activations and weights.
Stats part_b(const Shape& sh, cudaStream_t st) {
    Stats s;
    std::mt19937 rng(0x5eed2000u + 17u * (unsigned) sh.n_expert);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    // the bf16 router weight [NE][n_in], rounded from gaussian values (the engine's router weight is bf16)
    std::vector<uint16_t> wbits((size_t) sh.n_expert * (size_t) sh.n_in);
    for (uint16_t& b : wbits) {
        const __nv_bfloat16 q = __float2bfloat16(0.05f * gauss(rng));
        std::memcpy(&b, &q, sizeof b);
    }
    uint16_t* d_w = up(wbits);
    const size_t nin = (size_t) kRowsB * (size_t) sh.n_in;
    const size_t nk = (size_t) kRowsB * (size_t) sh.k;
    const size_t nl = (size_t) kRowsB * (size_t) sh.n_expert;
    float* d_x = nullptr;
    float* d_lr = nullptr;
    float* d_lc = nullptr;
    int32_t* d_ri = nullptr;
    float* d_rw = nullptr;
    int32_t* d_ci = nullptr;
    float* d_cw = nullptr;
    check(cudaMalloc((void**) &d_x, nin * sizeof(float)), "x");
    check(cudaMalloc((void**) &d_lr, nl * sizeof(float)), "ref logits");
    check(cudaMalloc((void**) &d_lc, nl * sizeof(float)), "cand logits");
    check(cudaMalloc((void**) &d_ri, nk * sizeof(int32_t)), "ref ids");
    check(cudaMalloc((void**) &d_rw, nk * sizeof(float)), "ref weights");
    check(cudaMalloc((void**) &d_ci, nk * sizeof(int32_t)), "cand ids");
    check(cudaMalloc((void**) &d_cw, nk * sizeof(float)), "cand weights");
    strata::kernels::native_router_fused_init();   // the fused path's CTA counter (this harness runs outside any graph capture)
    if (!strata::kernels::native_router_fused_topk_supported(sh.n_in, sh.n_expert, sh.k, kRowsB, d_x, sh.n_in, d_w)) {
        std::fprintf(stderr, "fused top-k not supported for %d x %d\n", sh.n_expert, sh.k);
        std::exit(1);
    }

    for (int seed = 0; seed < kSeeds; ++seed) {
        for (int launch = 0; launch < kLaunchesB; ++launch) {
            std::vector<float> x(nin);
            for (float& v : x) v = gauss(rng);
            check(cudaMemcpy(d_x, x.data(), nin * sizeof(float), cudaMemcpyHostToDevice), "x h2d");

            strata::kernels::bf16_gemv_fp32_mmvf_multi(d_x, sh.n_in, d_w, d_lr, sh.n_expert, sh.n_in, sh.n_expert, kRowsB, st);
            strata::kernels::router_top10(d_lr, kRowsB, sh.n_expert, sh.k, d_ri, d_rw, st);
            strata::kernels::native_router_gemv_topk_fused(d_x, sh.n_in, d_w, d_lc, d_ci, d_cw, sh.n_in, sh.n_expert, sh.k, kRowsB, st);
            check(cudaStreamSynchronize(st), "sync B");

            const std::vector<float> lr = down(d_lr, nl), lc = down(d_lc, nl);
            for (size_t i = 0; i < nl; ++i) {
                uint32_t a = 0, b = 0;
                std::memcpy(&a, &lr[i], sizeof a);
                std::memcpy(&b, &lc[i], sizeof b);
                if (a != b) ++s.logit_diffs;
            }
            const std::vector<int32_t> ri = down(d_ri, nk), ci = down(d_ci, nk);
            const std::vector<float> rw = down(d_rw, nk), cw = down(d_cw, nk);
            for (int t = 0; t < kRowsB; ++t) {
                const size_t o = (size_t) t * (size_t) sh.k;
                compare_token(ri.data() + o, rw.data() + o, ci.data() + o, cw.data() + o, sh.k, s);
            }
        }
    }
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_lr);
    cudaFree(d_lc);
    cudaFree(d_ri);
    cudaFree(d_rw);
    cudaFree(d_ci);
    cudaFree(d_cw);
    return s;
}

bool report(const char* part, const Shape& sh, const Stats& s) {
    const bool ok = s.set_mismatches == 0 && s.max_rel <= kWeightTol && s.logit_diffs == 0;
    std::printf("  %s %3d x %d: tokens %ld, id-set mismatches %ld, weight rel err max %.3e (tol %.0e), logit bit diffs %ld  %s\n",
                part, sh.n_expert, sh.k, s.tokens, s.set_mismatches, s.max_rel, kWeightTol, s.logit_diffs, ok ? "ok" : "FAIL");
    return ok;
}

}  // namespace

int main() {
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    bool all_ok = true;
    std::printf("router_fused_shape parity: fused vs generic routing, random inputs, both compiled shapes\n");
    for (const Shape& sh : kShapes) {
        all_ok = report("A (topk, logits given)  ", sh, part_a(sh, st)) && all_ok;
        all_ok = report("B (gemv + topk, fused)  ", sh, part_b(sh, st)) && all_ok;
    }
    std::printf(all_ok ? "PASS\n" : "FAIL\n");
    cudaStreamDestroy(st);
    return all_ok ? 0 : 1;
}
