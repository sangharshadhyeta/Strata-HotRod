// tests/cuda/pf_qsa_fuse_nr_parity_test.cu - parity for STRATA_PF_QSA_FUSE_NR (not run by the port's check; built by hand).
//
// prefill::rms_rope_rows against the chain it replaces: [split_q +] rms_rows + rope, on the same input. The outputs must be
// equal as fp32 bit patterns, in place and into a second buffer. Three uses, at the runtime shapes:
//   K:       n_head_kv heads of head_dim (the rows are contiguous; in_ts = heads * dim)
//   Q:       n_head query heads, read from the q | gate rows (in_ts = 2 * n_head * dim, in_hs = 2 * dim), out packed
//   indexer: idx_n_head query heads of idx_dim, in place
// n_head is 24 (Qwen3.8-Flash-Next) and 16 (Qwen4-35B-A3B); n_head_kv, head_dim, idx shapes come from qsa_real_shapes().
// The epsilon is prefill.cpp's EPS (1e-6). Positions 0 and 1000 exercise the rope's position term.
//
// Build (manual): nvcc -std=c++20 -arch=sm_80 -O1 -I include -I <ggml include> tests/cuda/pf_qsa_fuse_nr_parity_test.cu
//   -L <build lib dir> -lstrata_kernels ... ; run ./a.out [T=300].  Exit 0 = every case equal.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace pk = strata::prefill;

namespace {
constexpr float kEps = 1e-6f;   // prefill.cpp's EPS

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
float* dev(const std::vector<float>& h) {
    float* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(float) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice), "upload");
    return d;
}
std::vector<float> host(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "download");
    return h;
}

// Compares the T * heads * dim outputs at `got` (a row stride `out_ts` between tokens) with `ref` (packed). Returns mismatches.
int64_t compare(const std::vector<float>& ref, const std::vector<float>& got, int64_t T, int64_t heads, int64_t dim,
                int64_t out_ts) {
    int64_t bad = 0;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t c = 0; c < heads * dim; ++c) {
            uint32_t a, b;
            const float fa = ref[(size_t) (t * heads * dim + c)], fb = got[(size_t) (t * out_ts + c)];
            std::memcpy(&a, &fa, 4);
            std::memcpy(&b, &fb, 4);
            if (a != b) ++bad;
        }
    return bad;
}

// One case. gated_q: the input is q | gate rows and the reference splits them first (split_q); otherwise it is packed.
int64_t check_case(const char* name, int64_t T, int64_t heads, int64_t dim, bool gated_q, int64_t pos0, bool in_place,
                   int64_t n_head_for_split) {
    const auto& scaling = strata::kernels::rope_scaling();
    const int64_t in_ts = gated_q ? 2 * n_head_for_split * dim : heads * dim;
    const int64_t in_hs = gated_q ? 2 * dim : dim;
    std::mt19937 rng((unsigned) (heads * 131 + dim + pos0 + (gated_q ? 7 : 0)));
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> in((size_t) (T * in_ts)), w((size_t) dim);
    for (auto& x : in) x = nd(rng) * 2.0f;
    for (auto& x : w) x = 1.0f + 0.25f * nd(rng);
    const float* d_in = dev(in);
    const float* d_w = dev(w);
    // reference: [split_q] + rms_rows + rope, on the packed rows of the chain
    float* d_ref = nullptr;
    ck(cudaMalloc(&d_ref, (size_t) (T * heads * dim) * sizeof(float)), "malloc ref");
    if (gated_q) {
        pk::split_q(d_in, d_ref, T, nullptr, n_head_for_split, dim);
    } else {
        ck(cudaMemcpy(d_ref, d_in, (size_t) (T * heads * dim) * sizeof(float), cudaMemcpyDeviceToDevice), "copy ref");
    }
    pk::rms_rows(d_ref, d_w, T * heads, dim, dim, kEps, nullptr);
    pk::rope(d_ref, T, heads, dim, heads * dim, pos0, scaling, nullptr);
    const std::vector<float> ref = host(d_ref, (size_t) (T * heads * dim));
    // fused, into a second buffer (out_ts = heads * dim, packed)
    float* d_out = nullptr;
    ck(cudaMalloc(&d_out, (size_t) (T * heads * dim) * sizeof(float)), "malloc out");
    pk::rms_rope_rows(d_in, in_ts, in_hs, d_out, heads * dim, d_w, T, heads, dim, kEps, pos0, scaling, nullptr);
    ck(cudaDeviceSynchronize(), "sync");
    int64_t bad = compare(ref, host(d_out, (size_t) (T * heads * dim)), T, heads, dim, heads * dim);
    // fused, in place (the K and indexer uses: in and out are one buffer with the same row stride)
    if (in_place && !gated_q) {
        float* d_buf = dev(in);
        pk::rms_rope_rows(d_buf, in_ts, in_hs, d_buf, in_ts, d_w, T, heads, dim, kEps, pos0, scaling, nullptr);
        ck(cudaDeviceSynchronize(), "sync in place");
        bad += compare(ref, host(d_buf, (size_t) (T * in_ts)), T, heads, dim, in_ts);
        cudaFree(d_buf);
    }
    std::printf("%-22s T %lld heads %lld dim %lld pos0 %lld: %lld of %lld fp32 outputs differ\n", name, (long long) T,
                (long long) heads, (long long) dim, (long long) pos0, (long long) bad,
                (long long) (T * heads * dim));
    cudaFree((void*) d_in); cudaFree((void*) d_w); cudaFree(d_ref); cudaFree(d_out);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t T = argc > 1 ? std::atoll(argv[1]) : 300;
    const strata::kernels::QsaShapes base = strata::kernels::qsa_real_shapes();
    // Qwen3.8-Flash-Next (24 query heads) and Qwen4-35B-A3B (16 query heads), 2 KV heads each; head_dim and the indexer from the shapes
    const int64_t n_heads[] = {24, 16};
    const int64_t positions[] = {0, 1000};
    int64_t bad = 0;
    for (const int64_t nh : n_heads) {
        for (const int64_t pos0 : positions) {
            bad += check_case("K (n_head_kv)", T, base.n_head_kv, base.head_dim, false, pos0, true, nh);
            bad += check_case("Q (q | gate rows)", T, nh, base.head_dim, true, pos0, false, nh);
            bad += check_case("indexer query", T, base.idx_n_head, base.idx_dim, false, pos0, true, nh);
        }
    }
    std::printf(bad == 0 ? "PASS: rms_rope_rows == rms_rows + rope (+ split_q), bit for bit\n"
                         : "FAIL: %lld outputs differ\n", (long long) bad);
    return bad == 0 ? 0 : 1;
}
