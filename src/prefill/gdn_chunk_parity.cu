// src/prefill/gdn_chunk_parity.cu - chunked GDN recurrence (STRATA_GDN_CHUNKED) against the generic recurrence, at both
// models' GDN shapes, on random inputs.  Written, not run: build it like the other parity tools against the objects of
// src/prefill/kernels.cu (the same flags as the engine).
//
//   gdn_chunk_parity [T ...]     default T: 128 129 1000 4096 4099
//
// Per model (shape read from core/geometry.hpp: kCompiledGeometry = Qwen3.8-Flash-Next, kQwen4Geometry = Qwen4-35B-A3B)
// and per T: the output y (after the output norm, as the engine's prompt reads it) and the final state, from
//   generic:  gdn_recurrence_variant(2, ...)   the one-block-per-head kernel, always the generic recurrence
//   chunked:  gdn_recurrence_variant(0, ...)   with STRATA_GDN_CHUNKED=1 (set here before the first call: the switch is
//                                              read once per process), T >= 128 takes the chunked scan
// Inputs: q and k L2-normalised per key head as gdn_l2_kernel leaves them, v, gate < 0, beta in (0, 1), a non-zero
// starting state (as after an earlier chunk).  Reported: max |difference| / max |value| for y and for the state, and the
// max absolute difference.  PASS when both relative errors are within 1e-4 (the bar gdn_rec_parity uses).
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"

namespace {

constexpr double kTolerance = 1e-4;

struct Err {
    double max_abs = 0, max_ref = 0;
    void add(double ref, double got) {
        max_abs = std::fmax(max_abs, std::fabs(ref - got));
        max_ref = std::fmax(max_ref, std::fabs(ref));
    }
    double rel() const { return max_ref > 0 ? max_abs / max_ref : max_abs; }
};

template <typename T>
T* to_device(const std::vector<T>& host) {
    T* d = nullptr;
    if (cudaMalloc((void**) &d, host.size() * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "gdn_chunk_parity: cudaMalloc of %zu bytes failed\n", host.size() * sizeof(T));
        std::exit(2);
    }
    cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <typename T>
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> host(n);
    cudaMemcpy(host.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return host;
}

// one model's shape, as the geometry states it: value heads, key heads, head dim (the state's S), conv channels
struct Shape {
    const char* name;
    int64_t hv, hk, s, conv_ch;
    float eps;
};

Shape shape_of(const strata::core::ModelGeometry& g, const char* name) {
    const int64_t s = g.ssm_state_size;
    return {name, g.ssm_v_heads, g.ssm_k_heads, s, (2 * g.ssm_k_heads + g.ssm_v_heads) * s, (float) g.rms_eps};
}

// returns false when the two recurrences disagree beyond kTolerance at this T
bool run_case(const Shape& sh, int64_t T, std::mt19937& rng) {
    const int64_t hv = sh.hv, hk = sh.hk, S = sh.s, C = sh.conv_ch;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    // inputs: h = [T][C] (q: hk heads, k: hk heads, v: hv heads, each S wide), gate = [T][hv], beta = [T][hv]
    std::vector<float> h((size_t) T * C), gate((size_t) T * hv), beta((size_t) T * hv), z((size_t) T * hv * S);
    std::vector<float> gamma(S), state0((size_t) S * hv * S);
    for (auto& x : h) x = normal(rng);
    for (int64_t t = 0; t < T; ++t) {   // q and k: L2-normalised per key head
        for (int64_t part = 0; part < 2; ++part)
            for (int64_t hh = 0; hh < hk; ++hh) {
                float* p = &h[(size_t) t * C + (size_t) (part * hk + hh) * S];
                double ss = 0;
                for (int64_t d = 0; d < S; ++d) ss += (double) p[d] * p[d];
                const float inv = (float) (1.0 / std::sqrt(ss + 1e-12));
                for (int64_t d = 0; d < S; ++d) p[d] *= inv;
            }
    }
    for (auto& x : gate) x = -0.3f * unit(rng) - 0.01f;   // log-decay: negative
    for (auto& x : beta) x = 0.05f + 0.9f * unit(rng);    // a sigmoid output
    for (auto& x : z) x = normal(rng);
    for (auto& x : gamma) x = 0.5f + unit(rng);
    for (auto& x : state0) x = 0.1f * normal(rng);

    const float* d_h = to_device(h);
    const float* d_gate = to_device(gate);
    const float* d_beta = to_device(beta);
    const float* d_z = to_device(z);
    const float* d_gamma = to_device(gamma);
    float* d_state_g = to_device(state0);   // generic leg's state
    float* d_state_c = to_device(state0);   // chunked leg's state
    const size_t ny = (size_t) T * hv * S;
    float* d_y_g = to_device(std::vector<float>(ny, 0.0f));
    float* d_y_c = to_device(std::vector<float>(ny, 0.0f));
    uint16_t* d_y16_g = to_device(std::vector<uint16_t>(ny, 0));
    uint16_t* d_y16_c = to_device(std::vector<uint16_t>(ny, 0));

    // generic (variant 2) then chunked (variant 0 with the switch on), both on the default stream
    strata::prefill::gdn_recurrence_variant(2, d_state_g, d_h, d_gate, d_beta, d_z, d_gamma, sh.eps, d_y_g, d_y16_g, T, nullptr,
                                            0, hv, C);
    strata::prefill::gdn_recurrence_variant(0, d_state_c, d_h, d_gate, d_beta, d_z, d_gamma, sh.eps, d_y_c, d_y16_c, T, nullptr,
                                            0, hv, C);
    cudaDeviceSynchronize();

    const std::vector<float> yg = to_host(d_y_g, ny), yc = to_host(d_y_c, ny);
    const std::vector<float> sg = to_host(d_state_g, (size_t) S * hv * S), sc = to_host(d_state_c, (size_t) S * hv * S);
    Err ey, es;
    for (size_t i = 0; i < ny; ++i) ey.add(yg[i], yc[i]);
    for (size_t i = 0; i < sg.size(); ++i) es.add(sg[i], sc[i]);
    const bool ok = ey.rel() <= kTolerance && es.rel() <= kTolerance;
    std::printf("%-12s T=%-6lld y: max|d| %.3e rel %.3e   state: max|d| %.3e rel %.3e   %s\n", sh.name, (long long) T,
                ey.max_abs, ey.rel(), es.max_abs, es.rel(), ok ? "PASS" : "FAIL");

    cudaFree((void*) d_h);
    cudaFree((void*) d_gate);
    cudaFree((void*) d_beta);
    cudaFree((void*) d_z);
    cudaFree((void*) d_gamma);
    cudaFree(d_state_g);
    cudaFree(d_state_c);
    cudaFree(d_y_g);
    cudaFree(d_y_c);
    cudaFree(d_y16_g);
    cudaFree(d_y16_c);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    // the switch is read once, on the first call: set it before any recurrence runs
    setenv("STRATA_GDN_CHUNKED", "1", 1);
    std::vector<int64_t> lengths;
    for (int i = 1; i < argc; ++i) lengths.push_back(std::atoll(argv[i]));
    if (lengths.empty()) lengths = {128, 129, 1000, 4096, 4099};

    const Shape shapes[] = {
        shape_of(strata::core::kCompiledGeometry, "Qwen3.8-FN"),
        shape_of(strata::core::kQwen4Geometry, "Qwen4-35B"),
    };
    std::mt19937 rng(20260613u);
    bool all = true;
    for (const Shape& sh : shapes)
        for (int64_t T : lengths) all = run_case(sh, T, rng) && all;
    std::printf("%s\n", all ? "all cases PASS" : "some cases FAIL");
    return all ? 0 : 1;
}
