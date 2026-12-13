// router_q8_parity - STRATA_LA_GEMV_Q8: the 8-bit router copy's picks against the bf16 router's, on random inputs, for both look-ahead shapes.
//
// Per shape (Qwen3.8: 512 experts, top-10, n_embd 2560; Qwen4: 256 experts, top-8, n_embd 2048): random router weights at router scale
// (bf16), then per trial a random activation row.  The bf16 GEMV (bf16_gemv_fp32_mmvf_multi3) and the int8 GEMV
// (bf16_gemv_fp32_mmvf_multi3_q8_need, rows from router_q8_quantize) run on the same input.  On the host each logit vector's top-K ids
// (K = the shape's top-k) are compared: the overlap is the shared ids / K.  Also the largest |logit difference| / the largest |logit|.
// The copy changes only the logits' rounding (per-row scale, 8-bit rows), so the picks differ only where two logits are nearly tied:
// the check requires the mean overlap of each shape to reach kMinMeanOverlap; it prints the minimum too.
//
// Run: router_q8_parity   (GPU, synthetic, no model; about 2 x 10 MB)
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace K = strata::kernels;

namespace {

struct Shape {
    const char* name;
    int n_expert;
    int k;
    int n_embd;
};
constexpr Shape kShapes[] = {{"qwen3.8 512x10 n_embd 2560", 512, 10, 2560}, {"qwen4 256x8 n_embd 2048", 256, 8, 2048}};
constexpr int kTrials = 200;              // random activation rows per shape
constexpr double kMinMeanOverlap = 0.98;  // the picks agree on at least this share of the top-k slots, on average

// bf16 = the top 16 bits of an fp32 (truncation: a test input, not a rounding study)
uint16_t bf16_bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return (uint16_t) (u >> 16);
}

#define CUDA_OK(call)                                                                                  \
    do {                                                                                               \
        const cudaError_t e_ = (call);                                                                 \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "router_q8_parity: %s: %s\n", #call, cudaGetErrorString(e_));         \
            return 2;                                                                                  \
        }                                                                                              \
    } while (0)

// the top-k ids of one logit row (largest first)
std::vector<int> top_ids(const std::vector<float>& logits, int k) {
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    ids.resize(k);
    return ids;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int bad = 0;
    std::mt19937 rng(17);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    for (const Shape& sh : kShapes) {
        const int64_t NE = sh.n_expert, N = sh.n_embd;
        const size_t n_w = (size_t) NE * (size_t) N;
        // router weights at router scale: the unit-variance gauss over the input width, as a trained router's rows are
        const float wscale = 1.0f / std::sqrt((float) N);
        std::vector<uint16_t> h_w(n_w);
        for (auto& v : h_w) v = bf16_bits_of(gauss(rng) * wscale);

        uint16_t* d_w = nullptr;
        int8_t* d_q = nullptr;
        float *d_s = nullptr, *d_x = nullptr, *d_ref = nullptr, *d_q_out = nullptr;
        CUDA_OK(cudaMalloc((void**) &d_w, n_w * sizeof(uint16_t)));
        CUDA_OK(cudaMalloc((void**) &d_q, n_w * sizeof(int8_t)));
        CUDA_OK(cudaMalloc((void**) &d_s, (size_t) NE * sizeof(float)));
        CUDA_OK(cudaMalloc((void**) &d_x, (size_t) N * sizeof(float)));
        CUDA_OK(cudaMalloc((void**) &d_ref, (size_t) NE * sizeof(float)));
        CUDA_OK(cudaMalloc((void**) &d_q_out, (size_t) NE * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_w, h_w.data(), n_w * sizeof(uint16_t), cudaMemcpyHostToDevice));
        if (!K::router_q8_quantize(d_w, d_q, d_s, N, NE, nullptr)) {
            std::fprintf(stderr, "router_q8_parity: %s: the copy was refused\n", sh.name);
            return 2;
        }
        CUDA_OK(cudaDeviceSynchronize());

        const uint16_t* w_bf[3] = {d_w, nullptr, nullptr};
        const int8_t* w_q8[3] = {d_q, nullptr, nullptr};
        const float* w_s[3] = {d_s, nullptr, nullptr};
        std::vector<float> h_x((size_t) N), h_ref((size_t) NE), h_q((size_t) NE);
        double sum_overlap = 0.0, min_overlap = 1.0, sum_rel = 0.0, max_rel = 0.0;
        for (int trial = 0; trial < kTrials; ++trial) {
            for (auto& v : h_x) v = gauss(rng);
            CUDA_OK(cudaMemcpy(d_x, h_x.data(), (size_t) N * sizeof(float), cudaMemcpyHostToDevice));
            if (!K::bf16_gemv_fp32_mmvf_multi3(d_x, N, w_bf, 1u, d_ref, NE, 8 * NE, N, NE, 1, nullptr) ||
                !K::bf16_gemv_fp32_mmvf_multi3_q8_need(d_x, N, w_q8, w_s, 1u, nullptr, d_q_out, NE, 8 * NE, N, NE, 1, nullptr)) {
                std::fprintf(stderr, "router_q8_parity: %s: a GEMV was refused\n", sh.name);
                return 2;
            }
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(h_ref.data(), d_ref, (size_t) NE * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(h_q.data(), d_q_out, (size_t) NE * sizeof(float), cudaMemcpyDeviceToHost));

            const std::vector<int> top_ref = top_ids(h_ref, sh.k), top_q = top_ids(h_q, sh.k);
            int shared = 0;
            for (int a : top_ref)
                shared += std::find(top_q.begin(), top_q.end(), a) != top_q.end() ? 1 : 0;
            const double overlap = (double) shared / sh.k;
            sum_overlap += overlap;
            min_overlap = std::min(min_overlap, overlap);

            float max_abs = 0.0f, max_diff = 0.0f;
            for (int64_t e = 0; e < NE; ++e) {
                max_abs = std::max(max_abs, std::fabs(h_ref[(size_t) e]));
                max_diff = std::max(max_diff, std::fabs(h_ref[(size_t) e] - h_q[(size_t) e]));
            }
            const double rel = max_abs > 0.0f ? (double) max_diff / (double) max_abs : 0.0;
            sum_rel += rel;
            max_rel = std::max(max_rel, rel);
        }
        const double mean_overlap = sum_overlap / kTrials;
        const bool pass = mean_overlap >= kMinMeanOverlap;
        if (!pass) ++bad;
        std::printf("%s: top-%d overlap mean %.4f min %.2f over %d rows; logit diff / max |logit| mean %.4f max %.4f; "
                    "VRAM %.2f MiB per layer (int8 %lld B + fp32 scales %lld B): %s\n",
                    sh.name, sh.k, mean_overlap, min_overlap, kTrials, sum_rel / kTrials, max_rel,
                    (double) (NE * N + NE * (int64_t) sizeof(float)) / (1024.0 * 1024.0), (long long) (NE * N), (long long) (NE * (int64_t) sizeof(float)),
                    pass ? "PASS" : "FAIL");

        cudaFree(d_w);
        cudaFree(d_q);
        cudaFree(d_s);
        cudaFree(d_x);
        cudaFree(d_ref);
        cudaFree(d_q_out);
    }
    return bad != 0 ? 1 : 0;
}
