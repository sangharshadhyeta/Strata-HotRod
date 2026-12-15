// src/kernels/router_topk_parity.cpp - native_router_topk's (256 experts, k 8) route_topk<256, 8> against the generic
// reference router (router_top10, CUDA) on the same logits, with the production (512 experts, k 10) path as the baseline.
//
//   * reference: router_top10 - softmax with exp and the sum in double, stable argsort (ties to the lower index),
//     weights renormalised with the 2^-14 clamp;
//   * candidate: native_router_topk(256, 8) - float expf and float sum, the same selection order, the same clamp;
//   * baseline:  native_router_topk(512, 10) - the QFN fast path (route_multi for n_tok > 1), against the same reference.
//
// Logit categories, each over kTokens tokens x kSeeds seeds, run identically for both shapes:
//   random            gaussian logits
//   exact ties        logits on 8 levels (0.5 steps): many exact ties at the cut and at the top
//   near ties         half the experts on 1.0 + j * 1e-7 (j < 32: differences of about one float ulp), half far below
//   large magnitude   alternating tokens: 300 * gaussian, and 1000 + 2 * gaussian
//   all equal         every expert of a token carries the same logit (the ids must be 0 .. k-1)
//
// Checks:
//   * ids are compared exactly, in rank order.  A token mismatches when any rank differs from the reference.
//   * the 256/8 mismatch count in a category must not exceed the 512/10 baseline count in the same category.
//   * weights are compared on tokens whose ids match: max abs error, and max relative error |a - b| / max(|b|, 1e-6).
//     The 256/8 max relative error must stay <= 1e-5.  (The 1e-6 floor only matters for weights below 1e-6, where
//     the absolute error is what counts.)
// Each mismatch is printed with its token, seed, both id lists, the first diverging rank with both logits and their
// gap, and the cut gap (the reference's k-th logit minus the best logit it did not pick).
// Exit 0 when every category passes, 1 otherwise.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kTokens = 4096;
constexpr int kSeeds = 3;
constexpr int kSamples = 3;             // mismatches printed per (shape, category)
constexpr double kWeightTol = 1e-5;     // relative, on the 256/8 candidate
constexpr double kWeightFloor = 1e-6;   // the relative error's denominator floor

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

enum class Cat { Random, ExactTies, NearTies, Large, AllEqual };
const Cat kCats[] = {Cat::Random, Cat::ExactTies, Cat::NearTies, Cat::Large, Cat::AllEqual};

const char* cat_name(Cat c) {
    switch (c) {
        case Cat::Random: return "random";
        case Cat::ExactTies: return "exact ties";
        case Cat::NearTies: return "near ties ~1e-7";
        case Cat::Large: return "large magnitude";
        case Cat::AllEqual: return "all equal";
    }
    return "?";
}

// logits for kTokens rows of n_expert values
void make_logits(Cat c, int n_expert, std::mt19937& rng, std::vector<float>& lg) {
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    lg.assign((size_t) kTokens * (size_t) n_expert, 0.0f);
    for (int t = 0; t < kTokens; ++t) {
        float* row = lg.data() + (size_t) t * (size_t) n_expert;
        switch (c) {
            case Cat::Random:
                for (int e = 0; e < n_expert; ++e) row[e] = 2.0f * gauss(rng);
                break;
            case Cat::ExactTies:
                for (int e = 0; e < n_expert; ++e) row[e] = 0.5f * (float) (rng() % 8u);
                break;
            case Cat::NearTies:
                for (int e = 0; e < n_expert; ++e)
                    row[e] = (rng() & 1u) ? 1.0f + 1e-7f * (float) (rng() % 32u) : 0.5f * gauss(rng);
                break;
            case Cat::Large:
                if (t & 1) {
                    for (int e = 0; e < n_expert; ++e) row[e] = 1000.0f + 2.0f * gauss(rng);
                } else {
                    for (int e = 0; e < n_expert; ++e) row[e] = 300.0f * gauss(rng);
                }
                break;
            case Cat::AllEqual: {
                const float v = (float) ((int) (rng() % 5u) - 2);
                for (int e = 0; e < n_expert; ++e) row[e] = v;
                break;
            }
        }
    }
}

struct Stats {
    long tokens = 0, mismatches = 0, weight_tokens = 0;
    double max_abs = 0.0, max_rel = 0.0;
    std::vector<std::string> samples;
};

std::string ids_text(const int32_t* v, int k) {
    std::string s = "[";
    for (int j = 0; j < k; ++j) {
        if (j) s += ' ';
        s += std::to_string(v[j]);
    }
    return s + "]";
}

std::string describe(int token, int seed, const float* row, int n_expert, int k, const int32_t* r, const int32_t* c) {
    int j = 0;
    while (j < k && r[j] == c[j]) ++j;
    std::string out = "token " + std::to_string(token) + " (seed " + std::to_string(seed) + ") ref " + ids_text(r, k) +
                      " native " + ids_text(c, k);
    char buf[256];
    if (j < k) {
        const double lr = row[r[j]], lc = row[c[j]];
        std::snprintf(buf, sizeof buf, " | first diverges at rank %d: ref e%d logit %.9g, native e%d logit %.9g, gap(ref-native) %.3e",
                      j, (int) r[j], lr, (int) c[j], lc, lr - lc);
        out += buf;
    }
    double best_excluded = -INFINITY;
    for (int e = 0; e < n_expert; ++e)
        if (std::find(r, r + k, e) == r + k) best_excluded = std::max(best_excluded, (double) row[e]);
    std::snprintf(buf, sizeof buf, " | cut gap (ref rank %d logit - best unpicked logit) %.3e", k - 1,
                  (double) row[r[k - 1]] - best_excluded);
    out += buf;
    return out;
}

// the candidate shape (native_router_topk(n_expert, k)) against router_top10 on the same logits, kSeeds x kTokens tokens
Stats run(int n_expert, int k, Cat c, cudaStream_t st) {
    Stats s;
    const size_t nk = (size_t) kTokens * (size_t) k;
    for (int seed = 0; seed < kSeeds; ++seed) {
        std::mt19937 rng(0x5eed0000u + 97u * (unsigned) seed + 13u * (unsigned) c + (unsigned) n_expert);
        std::vector<float> lg;
        make_logits(c, n_expert, rng, lg);
        float* d_l = up(lg);
        int32_t* d_ri = nullptr;
        float* d_rw = nullptr;
        int32_t* d_ci = nullptr;
        float* d_cw = nullptr;
        check(cudaMalloc((void**) &d_ri, nk * sizeof(int32_t)), "ref ids");
        check(cudaMalloc((void**) &d_rw, nk * sizeof(float)), "ref weights");
        check(cudaMalloc((void**) &d_ci, nk * sizeof(int32_t)), "native ids");
        check(cudaMalloc((void**) &d_cw, nk * sizeof(float)), "native weights");

        strata::kernels::router_top10(d_l, kTokens, n_expert, k, d_ri, d_rw, nullptr);
        strata::kernels::native_router_topk(d_l, d_ci, d_cw, n_expert, k, kTokens, st);
        check(cudaStreamSynchronize(st), "sync");

        const std::vector<int32_t> ri = down(d_ri, nk), ci = down(d_ci, nk);
        const std::vector<float> rw = down(d_rw, nk), cw = down(d_cw, nk);
        cudaFree(d_l);
        cudaFree(d_ri);
        cudaFree(d_rw);
        cudaFree(d_ci);
        cudaFree(d_cw);

        for (int t = 0; t < kTokens; ++t) {
            const size_t o = (size_t) t * (size_t) k;
            ++s.tokens;
            if (!std::equal(ri.data() + o, ri.data() + o + k, ci.data() + o)) {
                ++s.mismatches;
                if ((int) s.samples.size() < kSamples)
                    s.samples.push_back(describe(seed * kTokens + t, seed,
                                                 lg.data() + (size_t) t * (size_t) n_expert, n_expert, k,
                                                 ri.data() + o, ci.data() + o));
                continue;
            }
            ++s.weight_tokens;
            for (int j = 0; j < k; ++j) {
                const double a = cw[o + (size_t) j], b = rw[o + (size_t) j];
                const double abs_err = std::fabs(a - b);
                const double rel = abs_err / std::max(std::fabs(b), kWeightFloor);
                s.max_abs = std::max(s.max_abs, abs_err);
                // a NaN sticks (it fails the tolerance): once max_rel is NaN nothing overwrites it
                if (std::isnan(rel) || (!std::isnan(s.max_rel) && rel > s.max_rel)) s.max_rel = rel;
            }
        }
    }
    return s;
}

// The verify window's batched routing (router_top10 over all kTokens rows in one launch) against the per-row calls
// moe_route makes (router_top10 on one row at a time, the same kernel).  Bitwise: every id and every weight's bit
// pattern must match.  Returns the number of values that differ.
long batched_vs_per_row(int n_expert, int k, Cat c) {
    long diff = 0;
    const size_t nk = (size_t) kTokens * (size_t) k;
    for (int seed = 0; seed < kSeeds; ++seed) {
        std::mt19937 rng(0x5eed0000u + 97u * (unsigned) seed + 13u * (unsigned) c + (unsigned) n_expert);
        std::vector<float> lg;
        make_logits(c, n_expert, rng, lg);
        float* d_l = up(lg);
        int32_t* d_bi = nullptr;
        float* d_bw = nullptr;
        int32_t* d_pi = nullptr;
        float* d_pw = nullptr;
        check(cudaMalloc((void**) &d_bi, nk * sizeof(int32_t)), "batched ids");
        check(cudaMalloc((void**) &d_bw, nk * sizeof(float)), "batched weights");
        check(cudaMalloc((void**) &d_pi, nk * sizeof(int32_t)), "per-row ids");
        check(cudaMalloc((void**) &d_pw, nk * sizeof(float)), "per-row weights");

        strata::kernels::router_top10(d_l, kTokens, n_expert, k, d_bi, d_bw, nullptr);
        for (int t = 0; t < kTokens; ++t)
            strata::kernels::router_top10(d_l + (size_t) t * (size_t) n_expert, 1, n_expert, k,
                                          d_pi + (size_t) t * (size_t) k, d_pw + (size_t) t * (size_t) k, nullptr);
        check(cudaDeviceSynchronize(), "sync");

        const std::vector<int32_t> bi = down(d_bi, nk), pi = down(d_pi, nk);
        const std::vector<float> bw = down(d_bw, nk), pw = down(d_pw, nk);
        cudaFree(d_l);
        cudaFree(d_bi);
        cudaFree(d_bw);
        cudaFree(d_pi);
        cudaFree(d_pw);
        for (size_t i = 0; i < nk; ++i) {
            if (bi[i] != pi[i]) ++diff;
            if (std::memcmp(&bw[i], &pw[i], sizeof(float)) != 0) ++diff;
        }
    }
    return diff;
}

}  // namespace

int main() {
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st), "stream");
    const long total = (long) kTokens * kSeeds;
    int failed = 0;

    std::printf("router_topk parity: reference router_top10 vs native_router_topk, %ld tokens per category (%d seeds x %d)\n",
                total, kSeeds, kTokens);
    std::printf("ids exact (rank order); 256/8 mismatches must not exceed the 512/10 baseline; 256/8 weight rel err <= %.0e\n\n",
                kWeightTol);

    for (Cat c : kCats) {
        const Stats cand = run(256, 8, c, st);
        const Stats base = run(512, 10, c, st);
        const bool ids_ok = cand.mismatches <= base.mismatches;
        const bool weights_ok = cand.max_rel <= kWeightTol;
        if (!ids_ok || !weights_ok) ++failed;

        std::printf("[%s]\n", cat_name(c));
        std::printf("  256/8 (candidate): %ld id mismatches / %ld tokens (%.4f%%)\n", cand.mismatches, cand.tokens,
                    100.0 * (double) cand.mismatches / (double) cand.tokens);
        std::printf("  512/10 (baseline): %ld id mismatches / %ld tokens (%.4f%%)\n", base.mismatches, base.tokens,
                    100.0 * (double) base.mismatches / (double) base.tokens);
        std::printf("  256/8 weights on id-matching tokens (%ld ranks): max abs %.3e, max rel %.3e\n",
                    cand.weight_tokens * 8, cand.max_abs, cand.max_rel);
        std::printf("  512/10 weights on id-matching tokens (%ld ranks, info only): max abs %.3e, max rel %.3e\n",
                    base.weight_tokens * 10, base.max_abs, base.max_rel);
        std::printf("  verdict: ids %s, weights %s\n", ids_ok ? "ok" : "FAIL (more than the baseline)",
                    weights_ok ? "ok" : "FAIL (above tolerance)");
        for (const std::string& line : cand.samples) std::printf("    256/8 mismatch: %s\n", line.c_str());
        for (const std::string& line : base.samples) std::printf("    512/10 mismatch (baseline): %s\n", line.c_str());
        std::printf("\n");
    }

    // The verify window's batched routing at the Qwen4 shape: one router_top10 over all rows against one call per row.
    // It must be bitwise equal (the same kernel, one block per row), so any difference is a failure.
    std::printf("batched vs per-row router (256 x 8, bitwise ids and weights, %ld rows per category):\n", total);
    for (Cat c : kCats) {
        const long diff = batched_vs_per_row(256, 8, c);
        if (diff != 0) ++failed;
        std::printf("  [%s] %ld differing values: %s\n", cat_name(c), diff, diff == 0 ? "ok" : "FAIL");
    }
    std::printf("\n");

    cudaStreamDestroy(st);
    std::printf("router_topk_parity: %s (%d of %zu categories failed)\n", failed ? "FAIL" : "PASS", failed,
                sizeof(kCats) / sizeof(kCats[0]));
    return failed ? 1 : 0;
}
