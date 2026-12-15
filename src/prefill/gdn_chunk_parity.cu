// src/prefill/gdn_chunk_parity.cu - the chunked GDN recurrence against the generic one, on random inputs.  Written, not run:
// build it like the other parity tools against the objects of src/prefill/kernels.cu (the engine's flags).
//
//   gdn_chunk_parity [T ...]     default T: 128 129 1000 4096 4099
//
// Shapes: the two models' (read from core/geometry.hpp: kCompiledGeometry = Qwen3.8-Flash-Next, kQwen4Geometry =
// Qwen4-35B-A3B) and one refused shape (50 value heads on 16 key heads: 50 is not a multiple of 16, so kernels.cu's
// gdn_chunk_shape_for refuses it and both chunked legs run the generic kernels).
// Per shape and T, the output y (after the output norm, as the engine's prompt reads it) and the final state from:
//   generic:   gdn_recurrence_variant(2, ...)                          the one-block-per-head kernel
//   chunk 1:   gdn_recurrence_variant(0, ...) with STRATA_GDN_CHUNKED=1  the FP32 chunked scan (T >= 128)
//   chunk 2:   gdn_recurrence_variant(0, ...) with STRATA_GDN_CHUNKED=2  the tensor-core scan, FP16 operands
// The switch is read per call, so the legs run in one process.
// Gate: chunk 1 must match the generic leg within 1e-4 (max |difference| over max |value|, output and state: the bar
// gdn_rec_parity uses), and so must the refused shape's chunk-1 leg.  Chunk 2 is FP16-operand: its numbers are reported
// and not gated; the answers are checked on the server.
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

// one shape: value heads, key heads, head dim, conv channels (q and k: hk heads each, v: hv heads, each S wide)
struct Shape {
    const char* name;
    int64_t hv, hk, s, conv_ch;
    float eps;
    bool gated;   // the chunk-1 leg is checked against the generic leg
};

Shape shape_of(const strata::core::ModelGeometry& g, const char* name) {
    const int64_t s = g.ssm_state_size;
    return {name, g.ssm_v_heads, g.ssm_k_heads, s, (2 * g.ssm_k_heads + g.ssm_v_heads) * s, (float) g.rms_eps, true};
}

// the output of one leg: y (normalised) and the final state
struct Leg {
    std::vector<float> y, state;
};

// the inputs on the device
struct Inputs {
    const float *h, *gate, *beta, *z, *gamma;
};

Leg run_leg(int variant, const char* mode, const Shape& sh, int64_t T, const Inputs& in, const std::vector<float>& state0) {
    if (mode != nullptr) setenv("STRATA_GDN_CHUNKED", mode, 1);
    else unsetenv("STRATA_GDN_CHUNKED");
    const size_t ny = (size_t) T * sh.hv * sh.s, ns = (size_t) sh.s * sh.hv * sh.s;
    float* d_state = to_device(state0);
    float* d_y = to_device(std::vector<float>(ny, 0.0f));
    uint16_t* d_y16 = to_device(std::vector<uint16_t>(ny, 0));
    strata::prefill::gdn_recurrence_variant(variant, d_state, in.h, in.gate, in.beta, in.z, in.gamma, sh.eps, d_y, d_y16, T,
                                            nullptr, 0, sh.hv, sh.conv_ch);
    cudaDeviceSynchronize();
    Leg leg{to_host(d_y, ny), to_host(d_state, ns)};
    cudaFree(d_state);
    cudaFree(d_y);
    cudaFree(d_y16);
    return leg;
}

// prints one leg against the generic one; returns the worse of the relative errors of y and of the state
double report(const char* label, const Leg& ref, const Leg& got, const Shape& sh, int64_t T) {
    Err ey, es;
    for (size_t i = 0; i < ref.y.size(); ++i) ey.add(ref.y[i], got.y[i]);
    for (size_t i = 0; i < ref.state.size(); ++i) es.add(ref.state[i], got.state[i]);
    std::printf("%-12s T=%-6lld %-18s y: max|d| %.3e rel %.3e   state: max|d| %.3e rel %.3e\n", sh.name, (long long) T, label,
                ey.max_abs, ey.rel(), es.max_abs, es.rel());
    return std::fmax(ey.rel(), es.rel());
}

// returns true when the gated leg agrees with the generic one within kTolerance at this T
bool run_case(const Shape& sh, int64_t T, std::mt19937& rng) {
    const int64_t hv = sh.hv, hk = sh.hk, S = sh.s, C = sh.conv_ch;
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);

    // inputs: h = [T][C], gate and beta = [T][hv], z = [T][hv][S], gamma = [S], state = [S][hv][S]
    std::vector<float> h((size_t) T * C), gate((size_t) T * hv), beta((size_t) T * hv), z((size_t) T * hv * S);
    std::vector<float> gamma(S), state0((size_t) S * hv * S);
    for (auto& x : h) x = normal(rng);
    for (int64_t t = 0; t < T; ++t)   // q and k: L2-normalised per key head, as gdn_l2_kernel leaves them
        for (int64_t part = 0; part < 2; ++part)
            for (int64_t hh = 0; hh < hk; ++hh) {
                float* p = &h[(size_t) t * C + (size_t) (part * hk + hh) * S];
                double ss = 0;
                for (int64_t d = 0; d < S; ++d) ss += (double) p[d] * p[d];
                const float inv = (float) (1.0 / std::sqrt(ss + 1e-12));
                for (int64_t d = 0; d < S; ++d) p[d] *= inv;
            }
    for (auto& x : gate) x = -0.3f * unit(rng) - 0.01f;   // log-decay: negative
    for (auto& x : beta) x = 0.05f + 0.9f * unit(rng);    // a sigmoid output
    for (auto& x : z) x = normal(rng);
    for (auto& x : gamma) x = 0.5f + unit(rng);
    for (auto& x : state0) x = 0.1f * normal(rng);        // non-zero, as after an earlier chunk

    const Inputs in{to_device(h), to_device(gate), to_device(beta), to_device(z), to_device(gamma)};
    const Leg generic = run_leg(2, nullptr, sh, T, in, state0);
    const Leg fp32 = run_leg(0, "1", sh, T, in, state0);
    const Leg tc = run_leg(0, "2", sh, T, in, state0);
    cudaFree((void*) in.h);
    cudaFree((void*) in.gate);
    cudaFree((void*) in.beta);
    cudaFree((void*) in.z);
    cudaFree((void*) in.gamma);

    const double err1 = report("chunk 1 (FP32)", generic, fp32, sh, T);
    report("chunk 2 (FP16 TC)", generic, tc, sh, T);   // reported, not gated
    const bool ok = !sh.gated || err1 <= kTolerance;
    std::printf("%-12s T=%-6lld %s\n", sh.name, (long long) T, ok ? "PASS (chunk 1)" : "FAIL (chunk 1)");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int64_t> lengths;
    for (int i = 1; i < argc; ++i) lengths.push_back(std::atoll(argv[i]));
    if (lengths.empty()) lengths = {128, 129, 1000, 4096, 4099};

    const strata::core::ModelGeometry& base = strata::core::kCompiledGeometry;
    const Shape shapes[] = {
        shape_of(strata::core::kCompiledGeometry, "Qwen3.8-FN"),
        shape_of(strata::core::kQwen4Geometry, "Qwen4-35B"),
        // refused by the rule (50 is not a multiple of 16): both chunked legs run the generic kernels
        {"refused-50/16", 50, 16, base.ssm_state_size, (2 * 16 + 50) * base.ssm_state_size, (float) base.rms_eps, true},
    };
    std::mt19937 rng(20260613u);
    bool all = true;
    for (const Shape& sh : shapes)
        for (int64_t T : lengths) all = run_case(sh, T, rng) && all;
    std::printf("%s\n", all ? "all gated cases PASS" : "some gated cases FAIL");
    return all ? 0 : 1;
}
