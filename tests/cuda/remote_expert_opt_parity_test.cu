// tests/cuda/remote_expert_opt_parity_test.cu - the remote-expert decode optimization's kernels against the plain remote path,
// at both shapes, on random data (written, not run on the serving machine).
//   Qwen3.8 Flash-Next : n_embd 2560, top-10.     Qwen4-35B-A3B : n_embd 2048, top-8.
// Plain path reference: the helper returns the rows it computed, packed in routing order (RemoteExperts::finish copies them
// out), and the host sums each token's routing entries that the helper owns, weighted, in routing order j = 0..k-1.  The CPU
// rows then take the rows the helper did not answer.  The optimized path (reduce_experts, copy_cpu_rows) must match it: the
// reduce to 1e-5 relative (the device may contract multiply-add), the row copy exactly.
// Also checked: remote_expert_opt_shape_supported admits the two shapes and refuses the mixed pairs.
//
// Build against the engine (the .cu defines RemoteExpertOpt, which references RemoteExperts and ExpertSource, so link the
// strata_engine objects as the other CUDA tests do); e.g.
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin <g++> -I include -I <ggml/include> tests/cuda/remote_expert_opt_parity_test.cu <engine objs> -o rxo_parity
#include "../../src/core/remote_expert_opt.cu"   // the kernels under test (same translation unit: they live in an anonymous namespace)

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr int kExitNoDevice = 77;           // the convention of the other CUDA tests
constexpr float kRelTol = 1.0e-5f;          // reduce: float sums in a fixed order; the device may fuse multiply-add
constexpr int kReduceBlock = 256;           // the launch shape RemoteExpertOpt::reduce uses
constexpr int kCopyBlock = 128;             // the launch shape RemoteExpertOpt::copy_rows uses

struct Case { int64_t hid, k; };
constexpr Case kCases[] = {{2560, 10}, {2048, 8}};   // Qwen3.8 Flash-Next, Qwen4-35B-A3B

#define CUDA_OK(expr)                                                                   \
    do {                                                                                \
        const cudaError_t e_ = (expr);                                                  \
        if (e_ != cudaSuccess) {                                                        \
            std::fprintf(stderr, "CUDA error '%s' at line %d\n", cudaGetErrorString(e_), __LINE__); \
            return 1;                                                                   \
        }                                                                               \
    } while (0)

// One case: T tokens, k routing entries each, a random subset of the routing entries answered by the helper.
int run_case(int64_t hid, int64_t k, int T, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> uf(-1.0f, 1.0f);
    std::bernoulli_distribution owned_p(0.5), mask_p(0.2);
    const int64_t n = (int64_t) T * k;

    std::vector<float> w((size_t) n);
    std::vector<int32_t> hit;                   // routing entries the helper answered, in routing order (= the helper's row order)
    std::vector<int32_t> row((size_t) n, -1);   // routing entry -> helper row, -1 when the helper did not answer it
    for (int64_t i = 0; i < n; ++i) {
        w[(size_t) i] = uf(rng);
        if (owned_p(rng)) {
            row[(size_t) i] = (int32_t) hit.size();
            hit.push_back((int32_t) i);
        }
    }
    const int64_t R = (int64_t) hit.size();
    std::vector<float> parts((size_t) (R > 0 ? R : 1) * (size_t) hid);
    for (auto& v : parts) v = uf(rng);

    // plain path reference, host, routing order
    std::vector<float> ref((size_t) T * (size_t) hid, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int64_t c = 0; c < hid; ++c) {
            float v = 0.0f;
            for (int64_t j = 0; j < k; ++j) {
                const int64_t i = (int64_t) t * k + j;
                if (row[(size_t) i] >= 0) v += parts[(size_t) row[(size_t) i] * hid + c] * w[(size_t) i];
            }
            ref[(size_t) t * hid + c] = v;
        }

    // optimized path: the decode path's ReduceMeta, filled as RemoteExpertOpt::prepare fills it
    strata::core::ReduceMeta meta{};
    for (int64_t i = 0; i < n; ++i) {
        meta.row[i] = row[(size_t) i];
        meta.weight[i] = w[(size_t) i];
    }
    float *d_parts = nullptr, *d_sum = nullptr;
    strata::core::ReduceMeta* d_meta = nullptr;
    CUDA_OK(cudaMalloc(&d_parts, sizeof(float) * (size_t) (R > 0 ? R : 1) * (size_t) hid));
    CUDA_OK(cudaMalloc(&d_sum, sizeof(float) * (size_t) T * (size_t) hid));
    CUDA_OK(cudaMalloc(&d_meta, sizeof(strata::core::ReduceMeta)));
    CUDA_OK(cudaMemcpy(d_parts, parts.data(), sizeof(float) * parts.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));
    strata::core::reduce_experts<<<dim3((unsigned) ((hid + kReduceBlock - 1) / kReduceBlock), (unsigned) T), kReduceBlock>>>(
        d_parts, d_meta, d_sum, hid, k);
    CUDA_OK(cudaGetLastError());
    std::vector<float> got((size_t) T * (size_t) hid);
    CUDA_OK(cudaMemcpy(got.data(), d_sum, sizeof(float) * got.size(), cudaMemcpyDeviceToHost));

    int fails = 0;
    float worst = 0.0f;
    for (size_t x = 0; x < got.size(); ++x) {
        const float scale = std::fmax(1.0f, std::fabs(ref[x]));
        worst = std::fmax(worst, std::fabs(got[x] - ref[x]) / scale);
    }
    if (!(worst <= kRelTol)) {
        std::fprintf(stderr, "FAIL reduce hid=%lld k=%lld T=%d seed=%u: worst relative error %g\n", (long long) hid,
                     (long long) k, T, seed, (double) worst);
        ++fails;
    }

    // CPU rows: the decode path's mapped copy skips the rows the helper answered and the rows the mask marks
    std::vector<float> src((size_t) n * (size_t) hid), exp_dst((size_t) n * (size_t) hid, 0.0f);
    for (auto& v : src) v = uf(rng);
    std::vector<int32_t> mask((size_t) n);
    for (auto& m : mask) m = mask_p(rng) ? 1 : 0;
    std::vector<char> skip((size_t) n);
    for (int64_t r = 0; r < n; ++r) skip[(size_t) r] = (char) (mask[(size_t) r] != 0);
    for (int32_t h : hit) skip[(size_t) h] = 1;
    for (int64_t r = 0; r < n; ++r)
        for (int64_t c = 0; c < hid; ++c)
            exp_dst[(size_t) r * hid + c] = skip[(size_t) r] ? 0.0f : src[(size_t) r * hid + c];

    float *d_src = nullptr, *d_dst = nullptr;
    int32_t *d_mask = nullptr, *d_hit = nullptr, *d_count = nullptr;
    const int32_t count = (int32_t) hit.size();
    CUDA_OK(cudaMalloc(&d_src, sizeof(float) * src.size()));
    CUDA_OK(cudaMalloc(&d_dst, sizeof(float) * src.size()));
    CUDA_OK(cudaMalloc(&d_mask, sizeof(int32_t) * (size_t) n));
    CUDA_OK(cudaMalloc(&d_hit, sizeof(int32_t) * (size_t) (count > 0 ? count : 1)));
    CUDA_OK(cudaMalloc(&d_count, sizeof(int32_t)));
    CUDA_OK(cudaMemcpy(d_src, src.data(), sizeof(float) * src.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mask, mask.data(), sizeof(int32_t) * (size_t) n, cudaMemcpyHostToDevice));
    if (count > 0) CUDA_OK(cudaMemcpy(d_hit, hit.data(), sizeof(int32_t) * hit.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_count, &count, sizeof(int32_t), cudaMemcpyHostToDevice));
    strata::core::copy_cpu_rows<<<(unsigned) n, kCopyBlock>>>((float4*) d_dst, (const volatile float4*) d_src, d_mask, d_hit,
                                                             d_count, hid);
    CUDA_OK(cudaGetLastError());
    std::vector<float> dst(src.size());
    CUDA_OK(cudaMemcpy(dst.data(), d_dst, sizeof(float) * dst.size(), cudaMemcpyDeviceToHost));
    if (dst != exp_dst) {
        std::fprintf(stderr, "FAIL copy_cpu_rows hid=%lld k=%lld T=%d seed=%u\n", (long long) hid, (long long) k, T, seed);
        ++fails;
    }

    cudaFree(d_parts); cudaFree(d_sum); cudaFree(d_meta);
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_mask); cudaFree(d_hit); cudaFree(d_count);
    return fails;
}

} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::fprintf(stderr, "remote_expert_opt_parity_test: no CUDA device\n");
        return kExitNoDevice;
    }
    int fails = 0;
    // the refusal predicate: both shapes admitted, the mixed pairs and an unrelated width refused
    for (const Case& c : kCases)
        if (!strata::core::remote_expert_opt_shape_supported(c.hid, c.k)) {
            std::fprintf(stderr, "FAIL shape (%lld, %lld) not admitted\n", (long long) c.hid, (long long) c.k);
            ++fails;
        }
    const Case refused[] = {{2560, 8}, {2048, 10}, {4096, 8}};
    for (const Case& c : refused)
        if (strata::core::remote_expert_opt_shape_supported(c.hid, c.k)) {
            std::fprintf(stderr, "FAIL shape (%lld, %lld) admitted\n", (long long) c.hid, (long long) c.k);
            ++fails;
        }
    // kernels: both shapes, one token and a full decode window, three seeds
    for (const Case& c : kCases)
        for (int T : {1, strata::kernels::cpu::MAXT})
            for (unsigned seed : {1u, 2u, 3u}) fails += run_case(c.hid, c.k, T, seed);
    std::printf("remote_expert_opt_parity_test: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
