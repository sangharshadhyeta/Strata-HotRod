// src/kernels/qwen4_multi_parity.cpp - the multi-row kernels of a Qwen4-35B-A3B decode window at that model's real
// shapes (kQwen4Geometry: n_embd 2048, 256 experts, top-8, expert ff 512, hc 4, hc_lr 256), each batched call compared
// bit for bit with n_tok single-row calls on the same inputs.  Synthetic data, no model file.
//
//     build-cuda/qwen4_multi_parity            (prints one line per case; exit 1 on any difference)
//
// The three sections, each with T = 2..8 rows:
//   A. bf16_gemv_fp32_mmvf_multi at the BF16 projection shapes of the model (router 2048->256, shared router 2048->1,
//      PLE key/value, hyper-connection up/down/inject, GDN alpha/beta, indexer q/k), plus bf16_gemv_fp32_mmvf_multi3
//      (router fuse) where the build takes it (STRATA_MMVF_ROWS=1); otherwise that call is reported as not launched.
//   B. native_router_topk(256 experts, k = 8) over n_tok rows, with exact ties in some rows: ids and weights.
//   C. native_moe_combine_multi (k = 8, n_embd 2048) against native_moe_combine per row, with and without the
//      shared row.
// The per-token expert GEMV and grouped kernels are NOT here (native_expert_grouped is in native_grouped_parity /
// s2_expert_grouped_parity with --qwen4); the Q8_0 / Q4_K / Q5_K / Q6_K gemv shapes are in mmvq_multi_parity --qwen4.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
int g_cases = 0;
int g_not_launched = 0;

constexpr int kNEmbd = 2048;
constexpr int kExperts = 256;
constexpr int kTopK = 8;

bool ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::printf("CUDA error in %s: %s\n", what, cudaGetErrorString(e));
    ++g_fail;
    return false;
}

template <typename T>
T* to_dev(const std::vector<T>& h) {
    void* p = nullptr;
    ck(cudaMalloc(&p, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return (T*) p;
}

template <typename T>
T* dev_zero(size_t n) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return (T*) p;
}

template <typename T>
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

// Bitwise comparison of two float arrays: the largest |a - b| (NaN in a differing pair counts as infinite) and the
// number of differing words.  Equal words are skipped, so identical NaNs compare equal.
double max_abs(const float* a, const float* b, size_t n, long long& bits_differ) {
    double m = 0.0;
    bits_differ = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua == ub) continue;
        ++bits_differ;
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (std::isnan(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

void report(const char* kernel, const char* shape, int T, double mad, long long bits, bool ok) {
    std::printf("%-30s %-40s T=%d  max abs diff %-10.3g bits differ %-8lld %s\n", kernel, shape, T, mad, bits,
                ok ? "PASS" : "FAIL");
    ++g_cases;
    if (!ok) ++g_fail;
}

uint16_t bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) (u >> 16);
}

// ---------------------------------------------------------------------------------------------------- A. BF16 gemv
struct BfDim {
    const char* role;   // the GGUF role (blk.N. prefix dropped)
    int n_in;
    int n_out;
};

// the BF16 projections of the pack (dense.bin, --compat-bf16 and the F32 routers converted to BF16)
const BfDim BF_DIMS[] = {
    {"ffn_gate_inp (router)", 2048, 256},
    {"ffn_gate_inp_shexp", 2048, 1},
    {"ple_key", 2048, 8192},
    {"ple_value", 2048, 2048},
    {"hc_attn_up / hc_ffn_up", 256, 8192},
    {"hc_attn_down / hc_ffn_down", 8192, 256},
    {"hc_attn_inject / hc_ffn_inject", 8192, 4},
    {"ssm_alpha / ssm_beta (GDN)", 2048, 32},
    {"indexer.k_proj", 2048, 128},
    {"indexer.q_proj", 2048, 512},
};

void run_bf16_multi(const BfDim& d, cudaStream_t s) {
    std::mt19937 rng(7001u + (unsigned) d.n_out);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<uint16_t> w((size_t) d.n_in * d.n_out);
    for (auto& v : w) v = bf16_bits(g(rng) * 0.05f);
    uint16_t* dw = to_dev(w);
    char shape[64];
    std::snprintf(shape, sizeof shape, "%s %d->%d", d.role, d.n_in, d.n_out);
    for (int T = 2; T <= 8; ++T) {
        std::vector<float> x((size_t) T * d.n_in);
        for (auto& v : x) v = g(rng);
        float* dx = to_dev(x);
        float* ym = dev_zero<float>((size_t) T * d.n_out);
        float* ys = dev_zero<float>((size_t) T * d.n_out);
        k::bf16_gemv_fp32_mmvf_multi(dx, d.n_in, dw, ym, d.n_out, d.n_in, d.n_out, T, s);
        for (int t = 0; t < T; ++t)
            k::bf16_gemv_fp32_mmvf(dx + (size_t) t * d.n_in, dw, ys + (size_t) t * d.n_out, d.n_in, d.n_out, s);
        ck(cudaStreamSynchronize(s), "bf16 sync");
        const auto hm = to_host(ym, (size_t) T * d.n_out);
        const auto hs = to_host(ys, (size_t) T * d.n_out);
        long long bits = 0;
        const double mad = max_abs(hm.data(), hs.data(), hm.size(), bits);
        report("bf16_gemv_fp32_mmvf_multi", shape, T, mad, bits, bits == 0);
        cudaFree(dx);
        cudaFree(ym);
        cudaFree(ys);
    }
    cudaFree(dw);
}

// The router fuse: three projections of one input in one launch (router logits and two more of the same shape).
void run_bf16_multi3(cudaStream_t s) {
    const int n_in = 2048, n_out = 256;
    std::mt19937 rng(7101u);
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<uint16_t> wh[3];
    uint16_t* wd[3];
    for (int i = 0; i < 3; ++i) {
        wh[i].resize((size_t) n_in * n_out);
        for (auto& v : wh[i]) v = bf16_bits(g(rng) * 0.05f);
        wd[i] = to_dev(wh[i]);
    }
    const uint16_t* const wp[3] = {wd[0], wd[1], wd[2]};
    for (int T = 2; T <= 8; ++T) {
        std::vector<float> x((size_t) T * n_in);
        for (auto& v : x) v = g(rng);
        float* dx = to_dev(x);
        float* ym = dev_zero<float>(3 * (size_t) T * n_out);   // y[d * ldy_d + t * ldy + j]
        const bool launched = k::bf16_gemv_fp32_mmvf_multi3(dx, n_in, wp, 0x7u, ym, n_out, (int64_t) T * n_out, n_in,
                                                            n_out, T, s);
        if (!launched) {
            std::printf("%-30s %-40s T=%d  NOT LAUNCHED (the build takes the single calls: STRATA_MMVF_ROWS=1 needed)\n",
                        "bf16_gemv_fp32_mmvf_multi3", "router fuse 2048->256 x3", T);
            ++g_not_launched;
            cudaFree(dx);
            cudaFree(ym);
            continue;
        }
        for (int dd = 0; dd < 3; ++dd) {
            float* ys = dev_zero<float>((size_t) T * n_out);
            for (int t = 0; t < T; ++t)
                k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, wd[dd], ys + (size_t) t * n_out, n_in, n_out, s);
            ck(cudaStreamSynchronize(s), "multi3 sync");
            const auto hm = to_host(ym + (size_t) dd * T * n_out, (size_t) T * n_out);
            const auto hs = to_host(ys, (size_t) T * n_out);
            long long bits = 0;
            const double mad = max_abs(hm.data(), hs.data(), hm.size(), bits);
            char shape[64];
            std::snprintf(shape, sizeof shape, "projection %d of 3, 2048->256", dd);
            report("bf16_gemv_fp32_mmvf_multi3", shape, T, mad, bits, bits == 0);
            cudaFree(ys);
        }
        cudaFree(dx);
        cudaFree(ym);
    }
    for (int i = 0; i < 3; ++i) cudaFree(wd[i]);
}

// ---------------------------------------------------------------------------------------------------- B. router
void run_router_top8(cudaStream_t s) {
    const char* kernel = "native_router_topk";
    if (!k::native_router_topk_supported(kExperts, kTopK)) {
        std::printf("%-30s 256 experts, k=8: NOT SUPPORTED by this build\n", kernel);
        ++g_fail;
        return;
    }
    std::mt19937 rng(7201u);
    std::normal_distribution<float> g(0.f, 3.f);
    for (int T = 2; T <= 8; ++T) {
        std::vector<float> logits((size_t) T * kExperts);
        for (auto& v : logits) v = g(rng);
        // exact ties in every other row: the two largest logits equal, and a tie at the k-th place
        for (int t = 0; t < T; t += 2) {
            logits[(size_t) t * kExperts + 5] = 9.0f;
            logits[(size_t) t * kExperts + 77] = 9.0f;
            logits[(size_t) t * kExperts + 130] = 4.0f;
            logits[(size_t) t * kExperts + 201] = 4.0f;
        }
        float* dl = to_dev(logits);
        int32_t* im = dev_zero<int32_t>((size_t) T * kTopK);
        int32_t* is = dev_zero<int32_t>((size_t) T * kTopK);
        float* wm = dev_zero<float>((size_t) T * kTopK);
        float* wsg = dev_zero<float>((size_t) T * kTopK);
        k::native_router_topk(dl, im, wm, kExperts, kTopK, T, s);
        for (int t = 0; t < T; ++t)
            k::native_router_topk(dl + (size_t) t * kExperts, is + (size_t) t * kTopK, wsg + (size_t) t * kTopK, kExperts,
                                  kTopK, 1, s);
        ck(cudaStreamSynchronize(s), "router sync");
        const auto id_m = to_host(im, (size_t) T * kTopK), id_s = to_host(is, (size_t) T * kTopK);
        const auto w_m = to_host(wm, (size_t) T * kTopK), w_s = to_host(wsg, (size_t) T * kTopK);
        long long id_bad = 0, w_bad = 0;
        for (size_t i = 0; i < id_m.size(); ++i) id_bad += id_m[i] != id_s[i];
        const double mad = max_abs(w_m.data(), w_s.data(), w_m.size(), w_bad);
        char shape[64];
        std::snprintf(shape, sizeof shape, "256 experts, k=8, ids differ %lld", id_bad);
        report(kernel, shape, T, mad, w_bad, id_bad == 0 && w_bad == 0);
        cudaFree(dl);
        cudaFree(im);
        cudaFree(is);
        cudaFree(wm);
        cudaFree(wsg);
    }
}

// ---------------------------------------------------------------------------------------------------- C. combine
void run_combine_k8(cudaStream_t s) {
    const int K = kTopK, N = kNEmbd;
    for (int with_shared = 0; with_shared < 2; ++with_shared) {
        for (int T = 2; T <= 8; ++T) {
            std::mt19937 rng(7301u + (unsigned) T + 100u * (unsigned) with_shared);
            std::normal_distribution<float> g(0.f, 1.f);
            std::uniform_real_distribution<float> u(0.f, 0.5f);
            std::vector<float> parts((size_t) T * K * N), wts((size_t) T * K), sh((size_t) T * N);
            for (auto& v : parts) v = g(rng);
            for (auto& v : wts) v = u(rng);
            for (auto& v : sh) v = g(rng);
            float* dp = to_dev(parts);
            float* dwt = to_dev(wts);
            float* dsh = with_shared ? to_dev(sh) : nullptr;
            float* om = dev_zero<float>((size_t) T * N);
            float* os = dev_zero<float>((size_t) T * N);
            k::native_moe_combine_multi(dp, dwt, dsh, om, N, K, T, s);
            for (int t = 0; t < T; ++t)
                k::native_moe_combine(dp + (size_t) t * K * N, dwt + (size_t) t * K, dsh ? dsh + (size_t) t * N : nullptr,
                                      os + (size_t) t * N, N, K, s);
            ck(cudaStreamSynchronize(s), "combine sync");
            const auto hm = to_host(om, (size_t) T * N), hs = to_host(os, (size_t) T * N);
            long long bits = 0;
            const double mad = max_abs(hm.data(), hs.data(), hm.size(), bits);
            char shape[64];
            std::snprintf(shape, sizeof shape, "native_moe_combine k=8 n_embd=2048 %s",
                          with_shared ? "shared" : "no shared");
            report("native_moe_combine_multi", shape, T, mad, bits, bits == 0);
            cudaFree(dp);
            cudaFree(dwt);
            if (dsh) cudaFree(dsh);
            cudaFree(om);
            cudaFree(os);
        }
    }
}

}  // namespace

int main() {
    cudaStream_t s;
    if (!ck(cudaStreamCreate(&s), "stream create")) return 1;
    std::printf("qwen4_multi_parity: Qwen4-35B-A3B shapes (n_embd %d, experts %d, top-%d)\n", kNEmbd, kExperts, kTopK);

    std::printf("\n[A] bf16_gemv_fp32_mmvf_multi vs n_tok bf16_gemv_fp32_mmvf calls\n");
    for (const BfDim& d : BF_DIMS) run_bf16_multi(d, s);
    run_bf16_multi3(s);

    std::printf("\n[B] native_router_topk multi vs per-row\n");
    run_router_top8(s);

    std::printf("\n[C] native_moe_combine_multi vs per-row native_moe_combine\n");
    run_combine_k8(s);

    cudaStreamDestroy(s);
    std::printf("\nqwen4_multi_parity: %d cases, %d failures, %d not launched\n", g_cases, g_fail, g_not_launched);
    return g_fail ? 1 : 0;
}
