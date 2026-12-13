// tests/cuda/moe_combine_parity_test.cu - the MoE combine's old kernels against the shared moe_sum template, bitwise.
//
// Old = the two kernels as they were before the unification, copied verbatim here (decode: combine_k10_vec4 without the learn
// tap, which is a no-op on a null tap; prefill: moe_combine4_kernel). New = the public entry points that now run the template:
// native_moe_combine_multi (decode) and strata::prefill::moe_combine (prefill). Both phases, both shapes (Qwen3.8: n_embd 2560,
// K 10; Qwen4-35B-A3B: n_embd 2048, K 8), T = 1, 4, 300. Prefill runs with and without the NVFP4 row scale.
// The comparison is on the float bit patterns (memcmp), so a sign of zero or a rounding difference fails.
//
// Build (manual, not run here): nvcc -std=c++20 -arch=sm_86 -O1 -I include -I <ggml include> tests/cuda/moe_combine_parity_test.cu
//   -c -o /tmp/moe_combine_parity.o
#include "strata/kernels/native_moe.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace old {

// ---- decode: combine_k10_vec4 as it was (native_moe.cu before the unification, tap removed)
template <int K>
__global__ void combine_k10_vec4(const float4* __restrict__ parts4, const float* __restrict__ weights,
                                 const float4* __restrict__ shared4, float4* __restrict__ output4, int64_t n4) {
    const int64_t tk = blockIdx.y;
    parts4 += tk * K * n4;
    weights += tk * K;
    shared4 += tk * n4;
    output4 += tk * n4;
    const int64_t c4 = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c4 >= n4) return;
    const float w0 = __ldg(weights + 0);
    const float4 p0 = parts4[c4];
    float4 sum = make_float4(p0.x * w0, p0.y * w0, p0.z * w0, p0.w * w0);
#pragma unroll
    for (int expert = 1; expert < K; ++expert) {
        const float w = __ldg(weights + expert);
        const float4 p = parts4[int64_t(expert) * n4 + c4];
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared4[c4];
    sum.x += sh.x;
    sum.y += sh.y;
    sum.z += sh.z;
    sum.w += sh.w;
    output4[c4] = sum;
}

// ---- prefill: moe_combine4_kernel as it was (prefill/kernels.cu before the unification)
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
template <int KC>
__global__ void moe_combine4_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                    const float* __restrict__ w, const float4* __restrict__ shared,
                                    const float* __restrict__ sg, float4* __restrict__ bo, int64_t T,
                                    const float* __restrict__ row_sd, int64_t n_e) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (n_e / 4)) return;
    const int64_t t = i / (n_e / 4), d = (i % (n_e / 4)) * 4;
    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v[KC];
    float ww[KC];
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        ww[k] = w[t * KC + k];
        const int64_t r = slot[t * KC + k];
        v[k] = *reinterpret_cast<const float4*>(Dm + r * n_e + d);
        if (row_sd) {
            const float sd = row_sd[r];
            v[k] = make_float4(v[k].x * sd, v[k].y * sd, v[k].z * sd, v[k].w * sd);
        }
    }
#pragma unroll
    for (int k = 0; k < KC; ++k) {
        s.x = fmaf(ww[k], v[k].x, s.x); s.y = fmaf(ww[k], v[k].y, s.y);
        s.z = fmaf(ww[k], v[k].z, s.z); s.w = fmaf(ww[k], v[k].w, s.w);
    }
    const float g = sigm(sg[t]);
    const float4 sh = shared[i];
    bo[i] = make_float4(s.x + sh.x * g, s.y + sh.y * g, s.z + sh.z * g, s.w + sh.w * g);
}

}  // namespace old

namespace {

constexpr int kThreadsDecode = 128;   // the decode vec4 launch's block (native_moe.cu)
constexpr int kThreadsPrefill = 256;  // the prefill moe_combine4 launch's block (prefill/kernels.cu)

#define CHECK_CUDA(call)                                                                          \
    do {                                                                                          \
        const cudaError_t e_ = (call);                                                            \
        if (e_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));      \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

template <class T>
T* to_device(const std::vector<T>& host) {
    T* d = nullptr;
    CHECK_CUDA(cudaMalloc(&d, host.size() * sizeof(T)));
    CHECK_CUDA(cudaMemcpy(d, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

std::vector<float> to_host(const float* d, size_t n) {
    std::vector<float> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return h;
}

// bitwise: same size and the same float bit patterns (a sign of zero counts)
int count_mismatches(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return -1;
    int bad = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) ++bad;
    return bad;
}

std::vector<float> random_floats(std::mt19937& rng, size_t n, float lo, float hi) {
    std::uniform_real_distribution<float> u(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = u(rng);
    // some exact zeros of both signs: the sign of a zero is a bit the orders can disagree on
    for (size_t i = 0; i < n; i += 97) v[i] = (i & 1) ? -0.0f : 0.0f;
    return v;
}

// decode: T tokens, K experts each; old launch of combine_k10_vec4<K> vs native_moe_combine_multi
template <int K>
int run_decode(std::mt19937& rng, int64_t n_embd, int T) {
    const int64_t n4 = n_embd / 4;
    auto parts = random_floats(rng, size_t(T) * K * n_embd, -2.0f, 2.0f);
    auto weights = random_floats(rng, size_t(T) * K, 0.0f, 1.0f);
    auto shared = random_floats(rng, size_t(T) * n_embd, -2.0f, 2.0f);
    float *d_parts = to_device(parts), *d_w = to_device(weights), *d_sh = to_device(shared);
    float *d_old = nullptr, *d_new = nullptr;
    CHECK_CUDA(cudaMalloc(&d_old, size_t(T) * n_embd * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_new, size_t(T) * n_embd * sizeof(float)));
    const dim3 grid(unsigned((n4 + kThreadsDecode - 1) / kThreadsDecode), unsigned(T));
    old::combine_k10_vec4<K><<<grid, kThreadsDecode>>>(reinterpret_cast<const float4*>(d_parts), d_w,
                                                      reinterpret_cast<const float4*>(d_sh), reinterpret_cast<float4*>(d_old), n4);
    CHECK_CUDA(cudaGetLastError());
    strata::kernels::native_moe_combine_multi(d_parts, d_w, d_sh, d_new, n_embd, K, T, nullptr, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    const int bad = count_mismatches(to_host(d_old, size_t(T) * n_embd), to_host(d_new, size_t(T) * n_embd));
    std::printf("decode  K=%d n_embd=%lld T=%3d: %s (%d mismatching floats)\n", K, (long long) n_embd, T,
                bad == 0 ? "bit-identical" : "MISMATCH", bad);
    cudaFree(d_parts); cudaFree(d_w); cudaFree(d_sh); cudaFree(d_old); cudaFree(d_new);
    return bad;
}

// prefill: T tokens, K slots each into D (rows R = T * K); old moe_combine4 vs strata::prefill::moe_combine
template <int K>
int run_prefill(std::mt19937& rng, int64_t n_embd, int T, bool with_row_sd) {
    const int64_t n4 = n_embd / 4;
    const int64_t R = int64_t(T) * K;
    auto D = random_floats(rng, size_t(R) * n_embd, -2.0f, 2.0f);
    std::vector<int32_t> slot(size_t(T) * K);
    std::uniform_int_distribution<int32_t> pick(0, int32_t(R - 1));
    for (auto& s : slot) s = pick(rng);
    auto w = random_floats(rng, size_t(T) * K, 0.0f, 1.0f);
    auto shared = random_floats(rng, size_t(T) * n_embd, -2.0f, 2.0f);
    auto sg = random_floats(rng, size_t(T), -3.0f, 3.0f);
    auto row_sd = random_floats(rng, size_t(R), 0.5f, 1.5f);
    float* d_D = to_device(D);
    int32_t* d_slot = to_device(slot);
    float* d_w = to_device(w);
    float* d_sh = to_device(shared);
    float* d_sg = to_device(sg);
    float* d_rs = with_row_sd ? to_device(row_sd) : nullptr;
    float *d_old = nullptr, *d_new = nullptr;
    CHECK_CUDA(cudaMalloc(&d_old, size_t(T) * n_embd * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_new, size_t(T) * n_embd * sizeof(float)));
    const unsigned blocks = unsigned((int64_t(T) * n4 + kThreadsPrefill - 1) / kThreadsPrefill);
    old::moe_combine4_kernel<K><<<blocks, kThreadsPrefill>>>(d_D, d_slot, d_w, reinterpret_cast<const float4*>(d_sh), d_sg,
                                                            reinterpret_cast<float4*>(d_old), T, d_rs, n_embd);
    CHECK_CUDA(cudaGetLastError());
    strata::prefill::moe_combine(d_D, d_slot, d_w, d_sh, d_sg, d_new, T, nullptr, d_rs, K, n_embd);
    CHECK_CUDA(cudaDeviceSynchronize());
    const int bad = count_mismatches(to_host(d_old, size_t(T) * n_embd), to_host(d_new, size_t(T) * n_embd));
    std::printf("prefill K=%d n_embd=%lld T=%3d row_sd=%d: %s (%d mismatching floats)\n", K, (long long) n_embd, T,
                with_row_sd ? 1 : 0, bad == 0 ? "bit-identical" : "MISMATCH", bad);
    cudaFree(d_D); cudaFree(d_slot); cudaFree(d_w); cudaFree(d_sh); cudaFree(d_sg); cudaFree(d_old); cudaFree(d_new);
    if (d_rs) cudaFree(d_rs);
    return bad;
}

}  // namespace

int main() {
    std::mt19937 rng(20261214u);
    const int token_counts[] = {1, 4, 300};   // T: decode n_tok / prefill chunk tokens
    int failures = 0;
    for (int T : token_counts) {
        failures += run_decode<10>(rng, 2560, T) != 0;   // Qwen3.8 Flash-Next
        failures += run_decode<8>(rng, 2048, T) != 0;    // Qwen4-35B-A3B
        failures += run_prefill<10>(rng, 2560, T, false) != 0;
        failures += run_prefill<10>(rng, 2560, T, true) != 0;
        failures += run_prefill<8>(rng, 2048, T, false) != 0;
        failures += run_prefill<8>(rng, 2048, T, true) != 0;
    }
    std::printf("%s: %d failing cases\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
