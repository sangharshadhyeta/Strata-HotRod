// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/la_cadence.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/subfit_apply.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/core/subfit_rule.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <set>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <system_error>
#include <cstdio>
#include <filesystem>
#include <iterator>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {
std::atomic<bool> enabled{false};
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    if (threadIdx.y != 0) return;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    __syncthreads();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// One warp's top-10 of one token's 512 logits (the route_multi body, shared with the fused router below): lane = the warp's lane.
// The logits are read through L2 (__ldcg), so a warp may read a row another CTA of the same launch just wrote.
// A load through L2 (see route_warp_top10).  HIP has no float __ldcg: a relaxed device-scope atomic load is the same
// visibility there (it bypasses the per-CU cache, which another workgroup's stores do not update).
__device__ __forceinline__ float ld_l2(const float* p) {
#if defined(__HIPCC__)
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return __ldcg(p);
#endif
}
__device__ __forceinline__ void route_warp_top10(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                 float* __restrict__ weights, const int lane) {
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = ld_l2(logits + lane + i * 32);
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < 10; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
}
// The same warp top-k for any compiled (experts, k): NE / 32 values per lane, K picks.  Its operations are route_warp_top10's with
// NE = 512, K = 10 (the same loads through L2, the same selection order and tie rule), so route_warp_topk<512, 10> is that code.
// Used by the look-ahead's fused selection (route_pred_sel_k), whose rows are NE wide and K picks.
template <int NE, int K>
__device__ __forceinline__ void route_warp_topk(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                float* __restrict__ weights, const int lane) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = ld_l2(logits + lane + i * 32);
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
__launch_bounds__(256, 1)
__global__ void route_multi(const float* __restrict__ logits, int32_t* __restrict__ ids,
                            float* __restrict__ weights, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    route_warp_top10(logits + (size_t) tk * 512, ids + (size_t) tk * 10, weights + (size_t) tk * 10, threadIdx.x);
}
// STRATA_ROUTER_FUSED (opt-in): the router GEMV (bf16_f32_mmvf_multi_kernel, NT = n_tok, n_in = 2560, 256 threads: the 224/256
// choice is mmvf_block_size's) and the 512 x 10 top-10 in ONE launch.  kFusedRows rows per CTA, one warp per row.  The CTA
// stages the n_tok activation rows in shared memory once (40 KB at 4 x 2560).  Each row keeps the GEMV's arithmetic exactly: the
// 256 "virtual threads" of the 256-thread kernel are emulated by the warp's 32 lanes x 8 (virtual thread v = lane + 32 s, pairs
// v, v + 256, ...), each with its own fp32 accumulator per token, in the same pair order and two ordered FMAs; the 8 virtual
// warps are then reduced with the same xor butterfly, the warp partials sit in lanes 0..7 and lanes 8..31 hold 0.  The logits are
// therefore bit-identical to the two-launch path.  The CTA that finishes LAST (atomic counter, fenced) runs the top-10 of every
// token with route_warp_top10, the very code route_multi runs, so the ids and weights (ties: the lower index) are identical too.
// R = 16 rows (warps) per CTA: the 40 KB of staged activations allow 2 CTAs per SM (100 KB shared on GA106), so 512 / 16 = 32 CTAs
// are all resident in one wave (R = 8 would be 64 CTAs, 8 of them queued behind a full wave; R = 4 or 2 queue far more).
constexpr int kFusedRows = 16;
constexpr int kFusedThreads = 32 * kFusedRows;
constexpr int kFusedMaxTok = 4;               // the shared-memory staging bound (n_tok * n_in * 4 bytes, under 48 KB)
static unsigned int* g_fused_done = nullptr;  // the CTA counter: the last CTA to finish resets it to 0 (allocated at init)
// NE experts (the GEMV's output rows: NE / kFusedRows CTAs) and K picks per token: the compiled pairs of native_router_topk_supported.
template <int NE, int K>
__launch_bounds__(kFusedThreads, 1)
__global__ void router_gemv_topk_fused_k(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                         float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                         int n_in, int n_tok, unsigned int* __restrict__ done) {
    static_assert(NE % kFusedRows == 0 && K <= 32, "whole CTAs of rows; at most 32 picks");
    extern __shared__ float2 sx[];   // [n_tok][n_in / 2]: the activations, read once per CTA
    __shared__ bool last;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int half = n_in / 2;
    for (int i = tid; i < n_tok * half; i += kFusedThreads) {
        const int k = i / half, p = i - k * half;
        sx[i] = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[p];
    }
    __syncthreads();
    const int row = (int) blockIdx.x * kFusedRows + warp;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w + (size_t) row * n_in);
    float acc[8][kFusedMaxTok];      // [virtual warp s][token k]
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int k = 0; k < kFusedMaxTok; ++k) acc[s][k] = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        for (int pair = lane + 32 * s; pair < half; pair += 256) {   // virtual thread v = lane + 32 s, stride 256 pairs
            const uint32_t weight = weights2[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < kFusedMaxTok; ++k) {
                if (k < n_tok) {
                    const float2 input = sx[k * half + pair];
                    acc[s][k] = __fmaf_rn(w0, input.x, acc[s][k]);
                    acc[s][k] = __fmaf_rn(w1, input.y, acc[s][k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < kFusedMaxTok; ++k) {
        // the 8 virtual warps' sums: warp s's total is in every lane; lane s keeps it, lanes 8..31 keep 0 (as partials[k][8..31])
        float keep = 0.0f;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float total = warp_sum(acc[s][k]);
            if (lane == s) keep = total;
        }
        const float out = warp_sum(keep);
        if (k < n_tok && lane == 0) logits[(size_t) k * NE + row] = out;
    }
    __threadfence();                 // this CTA's logits are visible device-wide before the counter moves
    __syncthreads();
    if (tid == 0) last = atomicAdd(done, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!last) return;
    // the last CTA: one warp per token, the route_multi selection on the 512 logits every CTA wrote
    if (tid == 0) *done = 0u;        // the next launch starts from zero
    if (warp < n_tok) route_warp_topk<NE, K>(logits + (size_t) warp * NE, ids + (size_t) warp * K, weights + (size_t) warp * K, lane);
}
// The same contract for other (experts, top-k) shapes - Qwen3.6-35B-A3B's 256 / 8 - one warp per token, n_tok tokens
// (8 per block).  The 512 / 10 path keeps its own kernels above (the Flash-Next bits), this template is only used
// for the other shapes.
template <int NE, int K>
__launch_bounds__(256, 1)
__global__ void route_topk(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    logits += (size_t) tk * NE; ids += (size_t) tk * K; weights += (size_t) tk * K;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += best;
        }
        if (rank == lane) selected = best;
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < K) weights[lane] = selected * inverse_selected_sum;
}
bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
}
void native_router_set_enabled(bool value) { enabled.store(value, std::memory_order_relaxed); }
bool native_router_enabled() { return enabled.load(std::memory_order_relaxed); }
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream) {
    if (!stream || !valid(logits, 512 * 4) || !valid(ids, 10 * 4) || !valid(weights, 10 * 4)
        || overlap(logits, 512 * 4, ids, 10 * 4) || overlap(logits, 512 * 4, weights, 10 * 4)
        || overlap(ids, 10 * 4, weights, 10 * 4))
        throw std::invalid_argument("native router requires a stream, aligned spans, and disjoint outputs");
    route<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        throw std::invalid_argument("native router (multi) requires a stream and aligned [n,512]/[n,10] buffers");
    route_multi<<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
bool native_router_fused_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_ROUTER_FUSED"); return v != nullptr && v[0] == '1'; }();
    return on;
}
void native_router_fused_init() {   // before any graph capture: the CTA counter is a device allocation
    if (g_fused_done != nullptr) return;
    if (cudaMalloc((void**) &g_fused_done, sizeof(unsigned int)) != cudaSuccess) { cudaGetLastError(); g_fused_done = nullptr; return; }
    cudaMemset(g_fused_done, 0, sizeof(unsigned int));
}
bool native_router_fused_topk_supported(int64_t n_in, int64_t n_out, int k, int n_tok, const void* x, int64_t ldx, const void* w) {
    // (n_out, k) a compiled pair, n_in even and staged in shared memory for up to kFusedMaxTok rows (under 48 KB), aligned
    return g_fused_done != nullptr && n_out >= 0 && n_out <= INT32_MAX && native_router_topk_supported((int) n_out, k) && n_tok >= 1 &&
           n_tok <= kFusedMaxTok && n_in > 0 && (n_in & 1) == 0 && n_in <= 3072 && (ldx & 1) == 0 && x != nullptr && w != nullptr &&
           (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && (reinterpret_cast<uintptr_t>(w) & 3u) == 0;
}
bool native_router_fused_supported(int64_t n_in, int64_t n_out, int n_tok, const void* x, int64_t ldx, const void* w) {
    return native_router_fused_topk_supported(n_in, n_out, 10, n_tok, x, ldx, w) && n_out == 512;   // the 512 x 10 router
}
// The compiled (experts, k) pairs of the fused kernel: the same pairs as native_router_topk_supported, each one instance.
template <class F>
static void with_fused_shape(int n_out, int k, F&& f) {
    if (n_out == 512 && k == 10) f(std::integral_constant<int, 512>{}, std::integral_constant<int, 10>{});
    else if (n_out == 256 && k == 8) f(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
    else throw std::invalid_argument("native router (fused): no instance for " + std::to_string(n_out) + " experts, top-" + std::to_string(k));
}
void native_router_gemv_topk_fused(const float* x, int64_t ldx, const uint16_t* w, float* logits, int32_t* ids, float* weights,
                                   int64_t n_in, int64_t n_out, int k, int n_tok, void* stream) {
    if (!stream || !native_router_fused_topk_supported(n_in, n_out, k, n_tok, x, ldx, w))
        throw std::invalid_argument("native router (fused): needs a stream, init, a compiled (experts, k), 1..4 rows and aligned spans");
    const size_t shared = (size_t) n_tok * (size_t) n_in * sizeof(float);   // [n_tok][n_in / 2] float2
    with_fused_shape((int) n_out, k, [&](auto nc, auto kc) {
        constexpr int NE = decltype(nc)::value, K = decltype(kc)::value;
        router_gemv_topk_fused_k<NE, K><<<(unsigned) (NE / kFusedRows), kFusedThreads, shared, static_cast<cudaStream_t>(stream)>>>(
            x, ldx, w, logits, ids, weights, (int) n_in, n_tok, g_fused_done);
    });
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_router_gemv_top10_fused(const float* x, int64_t ldx, const uint16_t* w, float* logits, int32_t* ids, float* weights,
                                    int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_out != 512) throw std::invalid_argument("native router (fused): needs 512 outputs (the 512 x 10 router)");
    native_router_gemv_topk_fused(x, ldx, w, logits, ids, weights, n_in, n_out, 10, n_tok, stream);
}
bool native_router_topk_supported(int n_expert, int k) { return route_shape_pinned(n_expert, k); }   // the pinned pairs of route_shapes.hpp
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream) {
    if (n_expert == 512 && k == 10) {   // Flash-Next: the pinned kernels above, unchanged
        if (n_tok == 1) native_router_top10(logits, ids, weights, stream);
        else native_router_top10_multi(logits, ids, weights, n_tok, stream);
        return;
    }
    if (!stream || n_tok < 1 || !native_router_topk_supported(n_expert, k) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native_router_topk: a stream, a supported (experts, k) and aligned buffers");
    route_topk<256, 8><<<(unsigned) ((n_tok + 7) / 8), dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(
        logits, ids, weights, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTER_TRACE_SCORES (opt-in, measurement only; launched only when the switch is on): the router's own top-N of each row, for the
// trace's score records.  The selection is route_warp_topk's (the same softmax of the same logits, the same rank loop and tie rule: the
// higher value, then the lower index), run to N picks instead of K, so its first K entries are the engine's picks when no stand-in or mask
// moved one.  The raw logit of each pick is written beside its id, rank 1 first.  logits is only read.  512 and 256 experts, N = 9..16.
template <int NE, int N>
__device__ __forceinline__ void route_topn_record_warp(const float* __restrict__ logits, uint16_t* __restrict__ ids,
                                                       float* __restrict__ lg, const int lane) {
    static_assert(NE % 32 == 0 && N <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = ld_l2(logits + lane + i * 32);
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    for (int rank = 0; rank < N; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            ids[rank] = (uint16_t) expert;
            lg[rank] = ld_l2(logits + expert);
        }
    }
}
template <int NE, int N>
__launch_bounds__(256, 1)
__global__ void route_topn_record_k(const float* __restrict__ logits, uint16_t* __restrict__ ids, float* __restrict__ lg, int n_tok) {
    const int tk = (int) blockIdx.x * 8 + (int) threadIdx.y;
    if (tk >= n_tok) return;
    route_topn_record_warp<NE, N>(logits + (size_t) tk * NE, ids + (size_t) tk * N, lg + (size_t) tk * N, (int) threadIdx.x);
}
template <int NE>
static void launch_topn_record(const float* logits, uint16_t* ids, float* lg, int top_n, int n_tok, cudaStream_t s) {
    const unsigned blocks = (unsigned) ((n_tok + 7) / 8);
    const dim3 threads(32, 8);
    switch (top_n) {
        case 9: route_topn_record_k<NE, 9><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 10: route_topn_record_k<NE, 10><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 11: route_topn_record_k<NE, 11><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 12: route_topn_record_k<NE, 12><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 13: route_topn_record_k<NE, 13><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 14: route_topn_record_k<NE, 14><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 15: route_topn_record_k<NE, 15><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        case 16: route_topn_record_k<NE, 16><<<blocks, threads, 0, s>>>(logits, ids, lg, n_tok); break;
        default: break;
    }
}
void native_router_topn_record(const float* logits, uint16_t* ids, float* lg, int n_expert, int top_n, int n_tok, void* stream) {
    if (!stream || n_tok < 1 || top_n < 9 || top_n > 16 || !(n_expert == 512 || n_expert == 256) ||
        !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * top_n * 2) ||
        !valid(lg, (size_t) n_tok * top_n * 4))
        throw std::invalid_argument("native_router_topn_record: a stream, 256 or 512 experts, top-N 9..16 and aligned buffers");
    if (n_expert == 512) launch_topn_record<512>(logits, ids, lg, top_n, n_tok, static_cast<cudaStream_t>(stream));
    else launch_topn_record<256>(logits, ids, lg, top_n, n_tok, static_cast<cudaStream_t>(stream));
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// STRATA_ROUTE_RESIDENT (EXPERIMENTAL, opt-in, changes the output): residency-biased routing for 512 x 10.
// After the top-10: for the ranks lo..hi a non-resident expert is replaced by the best resident expert not already
// picked when its logit is within `margin` of the replaced one; the weights are then the softmax of the selected
// logits (the router's renormalisation).  Tokens without a swap keep the router's exact bits.
// stats (device, 4 x uint64): [0] tail entries seen, [1] swaps, [2] non-resident entries before, [3] after.
// latent-experts branch: a latent pack's expert groups.  g_grp_labels is the device table [n_layers][ne] of group labels, ne = the model's routed experts (route_cfg_set_experts; the same count the labels.bin holds per layer; null: not a latent pack).
// g_grp_mode 0: stand-ins as before, only counted; 1: a stand-in must carry the missing expert's group label (an expert of another group would
// be fed a different latent vector, so it is a worse match).  g_grp_stats: [0] stand-ins taken, [1] of them in another group than the pick.
__device__ const int32_t* g_grp_labels = nullptr;
__device__ int g_grp_mode = 0;
__device__ float g_grp_bonus = 0.0f;   // mode 2: a resident candidate of the missing expert's group gets this many logits on top (a soft preference)
__device__ unsigned long long g_grp_stats[2];
static unsigned long long* g_detail = nullptr;   // the decode rows' detail counters (route_detail_alloc), see below
// The router's device scratch (the look-ahead's logits and weights, its skip counter, the ring flags, and the want / rows / repl /
// detail counters) is allocated once, on the GPU of the first verifier that asks.  A multi-GPU layer split's other stages run on
// other GPUs: there these buffers are another device's memory (an illegal address without peer access, a shared scratch with it),
// so their accessors answer null on any other GPU and the stage runs without them (as with the features off).
static int g_scratch_dev = -1;
static void note_scratch_dev() {
    if (g_scratch_dev < 0 && cudaGetDevice(&g_scratch_dev) != cudaSuccess) { (void) cudaGetLastError(); g_scratch_dev = -1; }
}
static bool scratch_here() {
    if (g_scratch_dev < 0) return true;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return dev == g_scratch_dev;
}
//
// One warp per token (upstream 0.1.45's form).  This was one THREAD per token scanning all 512 experts for every rank (4 ranks x 512 x 12 scalar
// ops on up to 6 threads, on the critical stream, once per layer): upstream measured the swap at 2.2-2.75 ms of a 19-22 ms window and 0.33 ms in
// the warp form.  The ranks are still visited in order (a swap changes the set already picked), but the scan is coalesced (lane j reads f = j,
// j + 32, ...) and reduced within the warp.  The bits are unchanged: a strictly greater logit wins, the smallest expert index breaks ties, and the
// softmax is the same expression.  Our options ride on lane 0 (the counters, the wanted-expert count, the per-row record, the CCE bias) or are
// reduced in the warp (the stand-in's place in the router's ranking).
// The fragile hold bitmask (route_fragile_hold; SPEC-recheck-gated step A): bit r set = window row r keeps the router's picks; 0xFFFFFFFF
// holds every row (the control window).  Rows >= 32 are held only by the all-ones mask.  Read at each launch (uniform across the warp).
__device__ __forceinline__ bool fragile_held(const uint32_t* fctrl, int row) {
    if (fctrl == nullptr) return false;
    const uint32_t b = *fctrl;
    return row < 32 ? ((b >> row) & 1u) != 0u : b == 0xFFFFFFFFu;
}
// SPEC-substitute-fit stage 2: the fitted slot of pair (e, s) in this layer's LUT, or -1 (no table, or no fit).
__device__ __forceinline__ int sub_slot(const SubfitRoute& sub, int e, int s, int ne) {
    if (sub.lut == nullptr || e < 0 || e >= ne || s < 0 || s >= ne) return -1;
    int slot = (int) sub.lut[e * ne + s];                              // the ladder: the pair,
    if (slot < 0 && sub.elut != nullptr) slot = (int) sub.elut[e];      // else the (layer, expert) group,
    if (slot < 0 && sub.llut != nullptr) slot = (int) sub.llut[0];      // else the layer's group
    return slot;
}
// STRATA_LA_STANDIN_READ: the landed table.  One byte per (layer, expert), host-mapped like the RAM-tier table: the host sets 1 when a
// stand-in-rank read-ahead of the expert has landed in RAM (the CPU computes it exactly), and clears it when the layer's dispatch has resolved.
// g_landed_dev is the table's device address (nullptr = off: the router's decision is then the one it always was).  g_landed_kept counts the
// stand-in picks the mark kept exact (a stand-in the router would have made, not made), taken by the request's log line.
__device__ const uint8_t* g_landed_dev = nullptr;
__device__ unsigned long long g_landed_kept = 0ull;
// one warp of token t (SPEC-router-fuse step 2: a device function, shared by route_resident_k and the post-routing kernel).
// margin_out / cap / cap_stats (SPEC-recheck-gated C, F; nullptr = off): the early margin (layers 0-3), the row's shift cap and its refusal counters.
template<int K>
__device__ __forceinline__ void route_resident_warp(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int t, const RouteCfg* cfg,
                                 unsigned long long* __restrict__ stats, float* __restrict__ want,
                                 unsigned long long* __restrict__ detail, int32_t* __restrict__ rows, float* __restrict__ repl,
                                 const uint8_t* __restrict__ ring, const uint8_t* __restrict__ cheap, float cheap_margin,
                                 int cheap_rank0, int cheap_anytier, unsigned long long* __restrict__ bstats,
                                 float* __restrict__ row_shift, const float* __restrict__ pair_c,
                                 int32_t* __restrict__ lrn_rec, int layer, const float* __restrict__ pair_pe,
                                 MaskEvs* __restrict__ mev, int row_base, const uint32_t* __restrict__ fctrl,
                                 float* __restrict__ margin_out = nullptr, const float* __restrict__ cap = nullptr,
                                 unsigned long long* __restrict__ cap_stats = nullptr, const SubfitRoute sub = SubfitRoute{},
                                 const LoopPick lp = LoopPick{}, int32_t* __restrict__ cand = nullptr) {
    // K > 0: the compiled top-k (10 or 8).  K == 0: the generic instance, the config's run-time k (1..kRouteMaxK).  The register arrays are
    // sized KMAX; every loop, stride and count uses kk.  For K > 0 both fold to constants (KMAX = K, kk = K, and the cfg read is in the
    // untaken branch, so it is not emitted): the K = 10 and K = 8 instances are the code they were before this change.
    constexpr int KMAX = K > 0 ? K : kRouteMaxK;
    const int lane = (int) threadIdx.x;
    const int kk = K > 0 ? K : ((const volatile RouteCfg*) cfg)->k;   // the top-k of the row: the compiled K, or the config's k (generic)
    // STRATA_CAPTURE (cand != nullptr, [T*kk] like ids): the stand-in this rule chose as its candidate for each pick that is KEPT (not taken).
    // -1 everywhere else: resident picks, ranks the rule never reaches, a refused candidate (place past maxrank), a taken pick.
    if (cand != nullptr && lane == 0)
        for (int r = 0; r < kk; ++r) cand[(size_t) t * kk + r] = -1;
    // the floor lives in host-mapped memory, read at every launch, so a captured graph follows a change the host makes between
    // windows: the floor, the margin and the edge margin
    const int lo = lp.lo >= 0 ? lp.lo : ((const volatile RouteCfg*) cfg)->lo;   // --loop-adapter type 5, a later pass: the floor is overridden (0)
    const int hi = lp.hi >= 0 ? lp.hi : ((const volatile RouteCfg*) cfg)->hi;   // STRATA_LOOP_P2_STANDIN_RANKS, a later pass: the last stand-in rank
    const float margin = ((const volatile RouteCfg*) cfg)->margin;
    const float edge = lp.lo >= 0 ? -1.0f : ((const volatile RouteCfg*) cfg)->edge;   // (no exact edge rank under the override)
    const float bias = ((const volatile RouteCfg*) cfg)->bias;
    const int maxrank = ((const volatile RouteCfg*) cfg)->maxrank;
    const float want_lo = ((const volatile RouteCfg*) cfg)->want_lo;
    const float repl_gap = ((const volatile RouteCfg*) cfg)->repl_gap;
    const float wmax = ((const volatile RouteCfg*) cfg)->wmax;
    const float bm = (layer >= 0 && layer < 256) ? ((const volatile RouteCfg*) cfg)->bmult[layer] : 1.0f;   // STRATA_LAYER_SUB: this layer's share of the budgets (1 when off)
    const float budget = (lp.lo >= 0 || lp.open) ? 0.0f : ((const volatile RouteCfg*) cfg)->budget * bm;   // (type 5, a later pass: no budget bound either - every pick takes a stand-in)
    const float budget_tail = (lp.lo >= 0 || lp.open) ? 0.0f : ((const volatile RouteCfg*) cfg)->budget_tail * bm;
    const int ne = ((const volatile RouteCfg*) cfg)->ne;   // routed experts per layer (512 unless the model has fewer)
    const float* l = logits + (size_t) t * ne;
    int32_t* id = ids + (size_t) t * kk;
    // SPEC-recheck-gated (C): the early margin, the router's top-1 minus top-2 raw logit over all 512 experts, before any stand-in, min'd into
    // margin_out[row] by the routers of layers 0-3 (the host sets the array to a large value before each window; predicated, uniform per warp)
    if (margin_out != nullptr && layer < 4) {
        float m1 = -INFINITY, m2 = -INFINITY;
        for (int f = lane; f < ne; f += 32) {
            const float v = l[f];
            if (v > m1) { m2 = m1; m1 = v; }
            else if (v > m2) m2 = v;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o1 = __shfl_xor_sync(0xffffffffu, m1, off);
            const float o2 = __shfl_xor_sync(0xffffffffu, m2, off);
            if (o1 > m1) { m2 = fmaxf(m1, o2); m1 = o1; }
            else m2 = fmaxf(m2, o1);
        }
        if (lane == 0) margin_out[row_base + t] = fminf(margin_out[row_base + t], m1 - m2);
    }
    // --loop-adapter type 8 (STRATA_LOOP_P2_NEW=none), a later pass: the row's ten picks are pass 1's, so the router's own top-ten is replaced
    // here, before any count below (want, rows, detail) reads the picks.  The row's logits are this pass's; the pinned ids come from the record
    // (lp.orig, indexed by the window row).  Lane 0 writes the row's ids and weights, as the bias path below does.
    if (lane == 0 && lp.pin && lp.orig != nullptr) loop_pin_row(l, lp.orig + (size_t) (row_base + t) * kk, id, weights + (size_t) t * kk, kk);
    if (lane == 0) {
        // detail (decode rows, cumulative, STRATA_TRACE_ADAPT): [r] picks of rank r not resident, [10] the router weight on them
        // (x1e6), [11] rows, [12] rows whose top-1 is not resident, [13] rows with a non-resident pick among the top 5
        if (detail != nullptr) {
            int top5 = 0;
            for (int r = 0; r < kk; ++r) {
                if (res[id[r]] < 0) {
                    atomicAdd(detail + r, 1ull);
                    atomicAdd(detail + 10, (unsigned long long) (weights[(size_t) t * kk + r] * 1e6f));
                    if (r == 0) atomicAdd(detail + 12, 1ull);
                    if (r < 5) top5 = 1;
                }
            }
            atomicAdd(detail + 11, 1ull);
            if (top5) atomicAdd(detail + 13, 1ull);
            // the router weight at each rank (x1e6, summed over rows): [33 + r]
            for (int r = 0; r < kk; ++r) atomicAdd(detail + 33 + r, (unsigned long long) (weights[(size_t) t * kk + r] * 1e6f));
        }
        // what the router WANTS, counted before any swap: the picks the host sees afterwards are confined to resident experts
        // and cannot say which expert the swap round should bring in (`want` is the layer's slice of the usage counter)
        if (want != nullptr)
            for (int r = 0; r < kk; ++r) atomicAdd(want + id[r], r < lo ? 1.0f : want_lo);   // STRATA_WANT_LOW: a pick the floor replaces counts less
        // SPEC 13.40: the same picks, kept per ROW of the window instead of summed, so the host can count only the rows whose input token was
        // kept once the acceptance is known (`rows` is the layer's [8 rows][10] slice; the atomic count above is then off)
        if (rows != nullptr)
            for (int r = 0; r < kk; ++r) rows[t * kk + r] = id[r];
        // CCE router bias (Cache-Conditional Experts, arXiv 2412.00099; solid.cpp LLAMA_MOE_CACHE_BIAS): the top-10 is chosen again on the
        // logits with `bias` (= ln(1 + beta), i.e. the score times 1 + beta) added to every resident expert, so a near tie goes to the expert
        // that costs nothing to fetch.  Counted above (want, rows, detail) from the router's own picks.  The weights stay the softmax of the
        // UNBIASED logits of the chosen experts: every chosen expert is computed exactly as the router would score it.
        if (bias > 0.f && !lp.pin) {   // (type 8: the row's picks are pass 1's, pinned above; the bias chooses no pick)
            int32_t pick[KMAX];
            for (int r = 0; r < kk; ++r) {
                int best = -1;
                float bs = -INFINITY;
                for (int f = 0; f < ne; ++f) {
                    bool used = false;
                    for (int q = 0; q < r; ++q) used |= pick[q] == f;
                    const float s = l[f] + (res[f] >= 0 ? bias : 0.f);
                    // (best < 0: the first unused expert is taken even when every score is NaN or -inf - else best stayed -1
                    // and l[-1] / res[-1] were read)
                    if (!used && (best < 0 || s > bs)) { bs = s; best = f; }
                }
                pick[r] = best;
            }
            float m = -INFINITY;
            for (int r = 0; r < kk; ++r) m = fmaxf(m, l[pick[r]]);
            float ex[KMAX], sum = 0.f;
            for (int r = 0; r < kk; ++r) { ex[r] = expf(l[pick[r]] - m); sum += ex[r]; }
            for (int r = 0; r < kk; ++r) { id[r] = pick[r]; weights[(size_t) t * kk + r] = ex[r] / sum; }
        }
    }
    __syncwarp();   // lane 0's writes to the ids and weights are what the other lanes read next
    int32_t my[KMAX];
    for (int r = 0; r < kk; ++r) my[r] = id[r];
    // STRATA_STANDIN_LEARN: the router's picks (orig) and the stand-in each swapped rank took (sub_s, -1: none)
    int32_t orig[KMAX], sub_s[KMAX];
    for (int r = 0; r < kk; ++r) { orig[r] = my[r]; sub_s[r] = -1; }
    // SPEC-substitute-fit stage 2: the router's own pick of each slot (a mask move before this stage left it in sub.orig); the pair is (pick, s)
    int pair_orig[KMAX];
    for (int r = 0; r < kk; ++r) {
        pair_orig[r] = orig[r];
        if (sub.orig != nullptr && sub.orig[(size_t) t * kk + r] >= 0) pair_orig[r] = sub.orig[(size_t) t * kk + r];
    }
    // STRATA_RING: an expert whose look-ahead ring copy has landed counts as resident (the host plan finds it in the ring)
    auto have = [&](int f) { return res[f] >= 0 || (ring != nullptr && ring[f] != 0); };
    int swaps = 0, tail = 0, before = 0;
    if (lane == 0)
        for (int r = 0; r < kk; ++r) before += !have(my[r]);
    // STRATA_ROUTE_RAM_FLOOR (cheap != nullptr): the loop starts at rank 0, but only ranks 0-1 are new here.  A non-resident rank 0 or 1 pick
    // whose expert is in the RAM tier stays exact (the CPU computes it from RAM); any other one takes the stand-in like a rank 2-9 pick.
    // Measured 20 Oct (210 MMLU-Pro questions): 26% of decode time was the CPU path waiting on SSD fetches for such picks.  Ranks 2 and up
    // below the floor are skipped as before.  `first` is the floor's first rank: the fractional edge rank lo - 1, else lo.
    const int first = (edge >= 0.f && lo > 0) ? lo - 1 : lo;
    int cheap_subs = 0;   // lane 0 only: rank 0-1 stand-ins made because the expert was not in the RAM tier
    // STRATA_ROUTE_BUDGET (budget > 0): the loop starts at rank 0, as with `cheap`.  A rank below lo (`brank`) takes the budget test below
    // instead of the margin / edge, and skips none of the RAM floor's rules (the budget wins for those ranks); ranks lo and up are as before.
    const bool bud = budget > 0.f;
    // STRATA_FRAGILE_CTRL_EVERY (route_fragile_control): a control window moves no pick, so every pick stays at its router rank and row_shift
    // stays 0.  *fctrl is the same for every lane (uniform), so the loop is skipped by the whole warp.
    const bool fctl = fragile_held(fctrl, row_base + t);
    // SPEC-recheck-gated step F: this row's shift cap (+inf = none; rows past 32 are never capped) and the row's shift so far (a uniform value:
    // read once, then followed by each applied move).  A refused move is counted in cap_stats[0] (moves), the row once in cap_stats[1].
    const float cap_row = (cap != nullptr && row_base + t < 32) ? cap[row_base + t] : INFINITY;
    float shift_acc = row_shift != nullptr ? row_shift[t] : 0.0f;
    bool cap_hit = false;
    for (int r = (cheap != nullptr || bud || lp.sub_stay) ? 0 : first; r <= hi && r < kk && !fctl; ++r) {
        const int e = my[r];
        if (have(e)) continue;                          // already resident: uniform across the warp
        // --loop-adapter type 3 (uniform across the warp: e is): a pick that pass 1 served with a stand-in is served real on this pass
        const int lps = loop_pick_status(lp, row_base + t, e, kk);
        if ((lps == 1 && !lp.sub_stay) || (lps == 2 && lp.reuse)) continue;   // (type 4: a reused real pick stays real; its output is restored; type 6: a pass-1 stand-in pick is not skipped)
        if (lp.sub_stay && r < first && lps != 1) continue;   // type 6 visits ranks below the floor only for a pick that pass 1 served with a stand-in
        const bool brank = bud && r < lo;               // STRATA_ROUTE_BUDGET: this rank takes the budget test (uniform across the warp)
        const bool trank = budget_tail > 0.f && r >= lo;   // STRATA_ROUTE_BUDGET_TAIL: this rank (at or above lo) takes the tail test (uniform across the warp)
        if (!brank) {
            if (r >= 2 && r < first) continue;          // below the floor and not rank 0-1: exact, as before (never reached without `cheap`)
            // RAM-tier expert: exact, the CPU computes it from RAM (e is the same for the warp); STRATA_ROUTE_RAM_FLOOR_ANYTIER=1 lets a close
            // stand-in (within the margin) replace it too, so the CPU skips it as well
            if (cheap != nullptr && r < 2 && cheap[e] != 0 && cheap_anytier == 0) continue;
            // the safety margin (SPEC E1, 10 Oct: rank 1 replaced only by a stand-in within 1 logit stayed sound, 49/50 maths, 29/30 code;
            // an unlimited margin on ranks 0-1 collapsed the answers, T22/T27/9v): rank 0 stays exact unless STRATA_ROUTE_RAM_FLOOR_RANK0=1
            if (cheap != nullptr && r == 0 && cheap_rank0 == 0) continue;
        }
        if (wmax > 0.f && weights[(size_t) t * kk + r] >= wmax) continue;   // a heavy pick stays exact: fetched / computed on the CPU
        if (lane == 0) ++tail;
        float bv = -INFINITY;
        int bi = -1;
        const int32_t* glab = (g_grp_labels != nullptr && layer >= 0) ? g_grp_labels + (size_t) layer * ne : nullptr;
        const bool gonly = glab != nullptr && g_grp_mode == 1;
        const float gbonus = (glab != nullptr && g_grp_mode == 2) ? g_grp_bonus : 0.0f;
        for (int f = lane; f < ne; f += 32) {
            if (!have(f)) continue;
            if (gonly && glab[f] != glab[e]) continue;   // latent packs: a stand-in of the missing expert's group only
            bool used = false;
            for (int q = 0; q < kk; ++q) used |= my[q] == f;
            if (used) continue;
            const float sc = l[f] + ((gbonus != 0.0f && glab[f] == glab[e]) ? gbonus : 0.0f);
            if (sc > bv) { bv = sc; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        bv = __shfl_sync(0xffffffffu, bv, 0);           // every lane decides the same way from here
        bi = __shfl_sync(0xffffffffu, bi, 0);
        if (bi >= 0 && gbonus != 0.0f) bv = l[bi];      // the bonus only chose the candidate: the margin, place and gap below are the true logit's
        // item 21: the stand-in's place in the router's own ranking of all 512 experts (10 = the router's next choice after its ten
        // picks); a stand-in further down than `maxrank` is refused and the exact expert is fetched instead
        if (bi >= 0 && maxrank > 0) {
            int place = 0;
            for (int f = lane; f < ne; f += 32) place += l[f] > bv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) place += __shfl_xor_sync(0xffffffffu, place, off);
            if (place >= maxrank) bi = -1;
        }
        // the edge rank (lo - 1, a fractional floor such as 1.5) is replaced only by a close substitute (within `edge`); the other
        // ranks below it (STRATA_ROUTE_RAM_FLOOR's ranks 0-1) take the margin, as the ranks 2-9 do
        // STRATA_ROUTE_RAM_FLOOR's ranks 0-1 take its own safety margin (STRATA_ROUTE_RAM_FLOOR_MARGIN, default 1 logit): no stand-in
        // that close = the exact expert, computed on the CPU after its fetch as before
        // STRATA_ROUTE_BUDGET: a rank below lo is replaced when w * gap <= budget, w = the pick's routing weight (the router's renormalised
        // softmax over the ten, read here before any swap changes the weights), gap = the pick's logit minus the stand-in's (>= 0; clamped)
        const float gap = l[e] - bv;
        // STRATA_ROUTE_BUDGET_TAIL: a rank at or above lo is replaced when w * max(gap, 0) <= budget_tail (the same rule, its own bound); the
        // margin does not apply to it.  A tail pick that the bound refuses stays exact (counted below when a stand-in was there)
        bool take = brank ? weights[(size_t) t * kk + r] * fmaxf(gap, 0.f) <= budget
                        : trank ? weights[(size_t) t * kk + r] * fmaxf(gap, 0.f) <= budget_tail
                        : gap <= ((cheap != nullptr && r < 2) ? cheap_margin
                                  : (edge >= 0.f && lo > 0 && r == lo - 1) ? edge : margin);
        // --loop-adapter type 3: a pick that pass 1 served real takes its stand-in whenever the rule has one (the margin does not decide it)
        if (lps == 2 && !lp.reuse && bi >= 0) take = true;
        if (lps == 0 && lp.new_sub && bi >= 0) take = true;   // type 7: a pick pass 1 did not make takes a stand-in too, whatever the margin says
        if (lps == 1 && lp.sub_stay && bi >= 0) take = true;   // type 6: a pick pass 1 served with a stand-in takes one again, whatever the margin and the budget say
        if (bi >= 0 && trank && bstats != nullptr && lane == 0) atomicAdd(bstats + (take ? 3 : 4), 1ull);   // bstats [3] tail replaced, [4] tail kept exact by the bound
        // STRATA_SUBFIT_APPLY=flip: in the flip re-check's exact window a pick the budget would read exactly takes its stand-in when the pair has a
        // fitted slot (the apply kernel corrects it); unfitted pairs stay exact (gate[4] is the same for the warp: uniform)
        const bool flip_win = sub.mode == strata::core::subfit_rule::kModeFlip && sub.gate != nullptr && sub.gate[4] != 0;
        // (not the slot the learner samples y_e from in this window: gate[0] == 2 at gate[1] = layer, gate[2] = rank - it must stay exact)
        const bool learn_slot = sub.gate != nullptr && sub.gate[0] == 2 && sub.gate[1] == layer && sub.gate[2] == r;
        if (flip_win && !learn_slot && !take && bi >= 0 && sub_slot(sub, pair_orig[r], bi, ne) >= 0) take = true;
        // STRATA_LA_STANDIN_READ: a rank >= lo pick whose read-ahead has landed in RAM is kept (the CPU computes it exactly from RAM), not replaced.
        // The loop-adapter's forced takes (types 3, 6, 7) are not changed: their pass-1 consistency decides those.  Uniform across the warp.
        if (g_landed_dev != nullptr && layer >= 0 && r >= lo && take && !((lps == 2 && !lp.reuse) || (lps == 0 && lp.new_sub) || (lps == 1 && lp.sub_stay))
            && g_landed_dev[(size_t) layer * ne + e] != 0) {
            take = false;
            if (lane == 0) atomicAdd(&g_landed_kept, 1ull);
        }
        // SPEC-recheck-gated step F: a move that would take the row's accumulated shift past its cap stays the router's pick (refused).
        // cap_row and shift_acc are the same in every lane (warp-reduced values; shift_acc starts at the row's shift and follows each move).
        // SPEC-substitute-fit stage 2 (steps 4-5): a fitted pair (its LUT entry) is taken corrected by subfit_rule::decide: dynamic past the
        // cap (refused otherwise), all on every move.  No table (sub.lut == nullptr): the old cap test, as before.
        bool corr = false;
        float corr_add = 0.f;
        const int fslot = (bi >= 0 && take) ? sub_slot(sub, pair_orig[r], bi, ne) : -1;
        if (bi >= 0 && take && (cap_row < INFINITY || fslot >= 0)) {
            const float pf_c = pair_pe != nullptr ? pair_pe[(size_t) orig[r] * ne + bi] : 1.0f;
            const float resid = (fslot >= 0 && sub.resid != nullptr) ? sub.resid[fslot] : 1.0f;
            const strata::core::subfit_rule::Move mv = strata::core::subfit_rule::decide(
                shift_acc, cap_row, cap_row < INFINITY, weights[(size_t) t * kk + r] * fmaxf(gap, 0.f) * pf_c, fslot >= 0, resid, sub.mode, flip_win);
            if (!mv.take) {
                take = false;
                if (lane == 0) {
                    cap_hit = true;
                    if (cap_stats != nullptr) atomicAdd(cap_stats, 1ull);
                }
            } else if (mv.corrected) {
                corr = true;
                corr_add = mv.add;
            }
        }
        // STRATA_CAPTURE: a kept pick's would-be stand-in (bi: the best resident expert the rule ranked, past the place cap and the margin
        // checks above); written here, after every check that can keep the pick, so a taken pick's slot stays -1
        if (cand != nullptr && !take && lane == 0) cand[(size_t) t * kk + r] = bi;
        if (bi >= 0 && take && glab != nullptr && lane == 0) {
            atomicAdd(g_grp_stats, 1ull);
            if (glab[bi] != glab[e]) atomicAdd(g_grp_stats + 1, 1ull);
        }
        if (bi >= 0 && take) {
            if (detail != nullptr) {
                // what was replaced and by what (per replacement): the weight of the replaced pick, the substitute's place in
                // the router's own ranking of all 512 experts, and the score gap to it
                int gr = 0;
                for (int f = lane; f < ne; f += 32) gr += l[f] > bv;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) gr += __shfl_xor_sync(0xffffffffu, gr, off);
                if (lane == 0) {
                    const float w = weights[(size_t) t * kk + r];
                    const int wb = w < 0.01f ? 0 : w < 0.02f ? 1 : w < 0.05f ? 2 : w < 0.10f ? 3 : w < 0.20f ? 4 : 5;
                    const int rb = gr < 20 ? 0 : gr < 40 ? 1 : gr < 80 ? 2 : gr < 160 ? 3 : 4;
                    const float gap = l[e] - bv;
                    const int gb = gap < 0.5f ? 0 : gap < 1.f ? 1 : gap < 2.f ? 2 : gap < 4.f ? 3 : gap < 8.f ? 4 : 5;
                    atomicAdd(detail + 16 + wb, 1ull);
                    atomicAdd(detail + 22 + rb, 1ull);
                    atomicAdd(detail + 27 + gb, 1ull);
                }
            }
            // SWAP2: this expert was wanted and a stand-in served it; counted for a quality swap only when the stand-in is poor (STRATA_SWAP2_GAP logits)
            if (lane == 0 && repl != nullptr && l[e] - bv >= repl_gap) atomicAdd(repl + e, 1.0f);
            if (lane == 0 && brank && bstats != nullptr && r < 3) atomicAdd(bstats + r, 1ull);   // budget replacements per rank 0-2
            // STRATA_FRAGILE_RECHECK: how far this row's picks moved (any rule): the replaced pick's router weight times its score gap to
            // the stand-in (the quantity the budget test uses), summed over the layers and the picks of the row (read by the host)
            // STRATA_STANDIN_BALANCE (pair_pe, opt-in): a ready pair's risk is scaled by its relative error (clip 0.25-4; 1 until ready)
            const float pf = pair_pe != nullptr ? pair_pe[(size_t) orig[r] * ne + bi] : 1.0f;
            const float add_shift = corr ? corr_add : weights[(size_t) t * kk + r] * fmaxf(gap, 0.f) * pf;   // a corrected move adds plain x resid
            if (lane == 0 && row_shift != nullptr) atomicAdd(row_shift + t, add_shift);
            shift_acc += add_shift;   // (the cap's running shift, every lane)
            // STRATA_MASK=learn: the replaced pick (orig[r]) and its risk, in this row's list
            if (lane == 0 && mev != nullptr && row_base + t < kMaskEvRows) {
                const unsigned q = mev->n[row_base + t]++;
                if (q < kMaskEvCap) mev->e[row_base + t][q] = MaskEv{layer, orig[r], weights[(size_t) t * kk + r] * fmaxf(gap, 0.f), (int32_t) ((r & 15) << 1) /* mask_ev_pack(0, r) */};
            }
            my[r] = bi;
            sub_s[r] = bi;
            ++swaps;
            // SPEC-substitute-fit stage 2: the pair (router's pick, s) and whether the move is corrected; counts [2] corrected, [3] substituted
            if (lane == 0 && sub.orig != nullptr) {
                sub.orig[(size_t) t * kk + r] = (int16_t) pair_orig[r];
                sub.flag[(size_t) t * kk + r] = corr ? 1 : 0;
                if (cap_stats != nullptr) {
                    atomicAdd(cap_stats + 3, 1ull);
                    if (corr) atomicAdd(cap_stats + 2, 1ull);
                }
            }
            // STRATA_STANDIN_LEARN: this row's first stand-in (layer, rank, true expert, stand-in); the buffer is reset each decode window
            if (lane == 0 && lrn_rec != nullptr && lrn_rec[(size_t) t * 4] < 0) {
                lrn_rec[(size_t) t * 4] = layer;
                lrn_rec[(size_t) t * 4 + 1] = r;
                lrn_rec[(size_t) t * 4 + 2] = orig[r];
                lrn_rec[(size_t) t * 4 + 3] = bi;
            }
            // SPEC-substitute-fit shadow samples: every substitution of the row (reservoir past the cap), for the exact successor's capture
            if (lane == 0 && sub.list != nullptr && sub.list_n != nullptr && sub.list_cap > 0) {
                const unsigned q = atomicAdd(sub.list_n + t, 1u);
                unsigned j = q;
                if (q >= (unsigned) sub.list_cap) {
                    unsigned h = q * 2654435761u ^ (unsigned) layer * 40503u ^ (unsigned) r * 97u ^ sub.salt;
                    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
                    j = h % (q + 1u);
                }
                if (j < (unsigned) sub.list_cap) {
                    int32_t* o = sub.list + ((size_t) t * (size_t) sub.list_cap + j) * 4;
                    o[0] = layer; o[1] = r; o[2] = pair_orig[r]; o[3] = bi;
                }
            }
            if (lane == 0 && cheap != nullptr && r < 2) ++cheap_subs;
        }
    }
    int after = 0;
    if (lane == 0)
        for (int r = 0; r < kk; ++r) after += !have(my[r]);
    if (lane == 0) {
        if (swaps) {
            float m = -INFINITY;
            for (int r = 0; r < kk; ++r) m = fmaxf(m, l[my[r]]);
            float ex[KMAX], sum = 0.0f;
            for (int r = 0; r < kk; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
            for (int r = 0; r < kk; ++r) weights[(size_t) t * kk + r] = ex[r] / sum;
            // STRATA_STANDIN_LEARN: a stand-in's weight is scaled by its pair's learned correction (1 until the pair is ready)
            if (pair_c != nullptr)
                for (int r = 0; r < kk; ++r)
                    if (sub_s[r] >= 0) weights[(size_t) t * kk + r] *= pair_c[(size_t) orig[r] * ne + sub_s[r]];
        }
        for (int r = 0; r < kk; ++r) id[r] = my[r];
        if (stats) {
            atomicAdd(stats + 0, (unsigned long long) tail);
            atomicAdd(stats + 1, (unsigned long long) swaps);
            atomicAdd(stats + 2, (unsigned long long) before);
            atomicAdd(stats + 3, (unsigned long long) after);
            // STRATA_ROUTE_RAM_FLOOR only (the caller's block then has 5+ entries): rank 0-1 stand-ins for an expert not in the RAM tier
            if (cheap != nullptr) atomicAdd(stats + 4, (unsigned long long) cheap_subs);
        }
    }
    if (lane == 0 && cap_hit && cap_stats != nullptr) atomicAdd(cap_stats + 1, 1ull);   // step F: this row had a refused move in this launch
}
template<int K>
__global__ void route_resident_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                 const int32_t* __restrict__ res, int n_tok, const RouteCfg* cfg,
                                 unsigned long long* __restrict__ stats, float* __restrict__ want,
                                 unsigned long long* __restrict__ detail, int32_t* __restrict__ rows, float* __restrict__ repl,
                                 const uint8_t* __restrict__ ring, const uint8_t* __restrict__ cheap, float cheap_margin,
                                 int cheap_rank0, int cheap_anytier, unsigned long long* __restrict__ bstats,
                                 float* __restrict__ row_shift, const float* __restrict__ pair_c,
                                 int32_t* __restrict__ lrn_rec, int layer, const float* __restrict__ pair_pe,
                                 MaskEvs* __restrict__ mev, int row_base, const uint32_t* __restrict__ fctrl,
                                 float* __restrict__ margin_out, const float* __restrict__ cap,
                                 unsigned long long* __restrict__ cap_stats, const SubfitRoute sub, const LoopPick lp,
                                 int32_t* __restrict__ cand) {
    const int t = blockIdx.x;   // one warp (32 threads) per token
    if (t >= n_tok) return;
    route_resident_warp<K>(logits, ids, weights, res, t, cfg, stats, want, detail, rows, repl, ring, cheap, cheap_margin, cheap_rank0,
                        cheap_anytier, bstats, row_shift, pair_c, lrn_rec, layer, pair_pe, mev, row_base, fctrl, margin_out, cap, cap_stats, sub,
                        lp, cand);
}
// ---- the floor: one small struct in host-mapped memory, read by the kernel at every launch.  The host sets it once (route_cfg_init)
// and could move it between windows (route_cfg_set_floor; nothing does today).  A higher floor replaces less.  SPEC 17's per-part
// floors (thinking / answer / code, a fence tracker) lived here and were removed after the benchmark showed no gain (SPEC 18.1).
static RouteCfg* g_cfg_host = nullptr;
static RouteCfg* g_cfg_dev = nullptr;
// route_cfg_set_experts has been called: the model's expert count and top-k are known. Until then every route launch refuses to run
// (route_k_checked), so the 512 x 10 defaults can never serve a 256-expert model silently.
static bool g_cfg_shape_set = false;
// These setters run on the host between launches, so their fence is the host fence the core uses everywhere
// (std::atomic_thread_fence seq_cst).  GCC's __sync_synchronize is not in MSVC's host, which builds this file too.
void route_cfg_init(int lo, int hi, float margin, float edge, float bias, int maxrank, float want_lo, float repl_gap, float wmax, float budget, float budget_tail) {
    if (g_cfg_host == nullptr) {
        if (cudaHostAlloc((void**) &g_cfg_host, sizeof(RouteCfg), cudaHostAllocMapped) != cudaSuccess) { g_cfg_host = nullptr; return; }
        if (cudaHostGetDevicePointer((void**) &g_cfg_dev, g_cfg_host, 0) != cudaSuccess) { g_cfg_dev = nullptr; return; }
        g_cfg_host->ne = 512;   // (cudaHostAlloc does not clear it) the Flash-Next default; route_cfg_set_experts moves it
        g_cfg_host->k = 10;     // the Flash-Next top-10 with ne above; route_cfg_set_experts(n, k) sets both
        for (int i = 0; i < 256; ++i) g_cfg_host->bmult[i] = 1.0f;
    }
    g_cfg_host->lo = lo;
    g_cfg_host->hi = hi;
    g_cfg_host->margin = margin;
    g_cfg_host->edge = edge;
    g_cfg_host->bias = bias;
    g_cfg_host->maxrank = maxrank;
    g_cfg_host->want_lo = want_lo;
    g_cfg_host->repl_gap = repl_gap;
    g_cfg_host->wmax = wmax;
    g_cfg_host->budget = budget;
    g_cfg_host->budget_tail = budget_tail;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
void route_cfg_set_layer_budget_mult(int layer, float m) {
    if (g_cfg_host == nullptr || layer < 0 || layer >= 256 || !(m > 0.0f)) return;
    g_cfg_host->bmult[layer] = m;
}
void route_group_set(const int32_t* labels_dev, int mode, float bonus) {
    if (cudaMemcpyToSymbol(g_grp_labels, &labels_dev, sizeof labels_dev) != cudaSuccess ||
        cudaMemcpyToSymbol(g_grp_mode, &mode, sizeof mode) != cudaSuccess ||
        cudaMemcpyToSymbol(g_grp_bonus, &bonus, sizeof bonus) != cudaSuccess)
        throw std::runtime_error("route_group_set: the symbol copy failed");
}
void route_group_stats(unsigned long long out[2]) {
    out[0] = out[1] = 0;
    if (cudaMemcpyFromSymbol(out, g_grp_stats, 2 * sizeof(unsigned long long)) != cudaSuccess) (void) cudaGetLastError();
}
// The model's routed experts per layer (1..512): the stand-in stage then reads the logits rows at this stride and scans this many experts.
// Once, after route_cfg_init and before graph capture (the value is read at every launch from host-mapped memory, like the floor).
// top_k: the experts each token uses, 1..kRouteMaxK. The plain routing takes any of them (router_top10 / the runtime-K kernels); the
// stand-in kernels run any k (route_resident_k_supported: 10 and 8 compiled, the rest the generic instance). The mask, post and loop
// kernels have instances for k 10 and 8 only (route_k_supported), and their features are switched off for another k (route_shape_off_note). The count is a stride and a bound in those kernels. Anything else throws here, not at a launch.
void route_cfg_set_experts(int n_expert, int top_k) {
    // The shape is needed by every route launch (the mask too), not only the stand-ins: with stand-ins off (STRATA_ROUTE_RESIDENT=0)
    // route_cfg_init never ran, so this returned early and the mask's launch refused ("route_cfg_set_experts was not called").  The
    // config is created here then, with the stand-ins off (margin 0: no replacement), and the stand-ins' own init fills it as before.
    if (g_cfg_host == nullptr) route_cfg_init(0, 0, 0.0f, 0.0f, 0.0f, 0, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    if (g_cfg_host == nullptr) return;
    if (n_expert < 1 || n_expert > kRouteMaxExperts || top_k < 1 || top_k > kRouteMaxK)
        throw std::invalid_argument("route_cfg_set_experts: the experts must be 1..512 and k 1..16");
    g_cfg_host->ne = n_expert;
    g_cfg_host->k = top_k;
    g_cfg_shape_set = true;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// The launchers' instantiation: the config's top-k, valid only after route_cfg_set_experts set the model's shape.
static int route_k_checked() {
    if (g_cfg_host == nullptr || !g_cfg_shape_set)
        throw std::invalid_argument("route_cfg_set_experts(n_expert, top_k) was not called: the model's expert count and k are needed before a route launch");
    return g_cfg_host->k;
}
// Runs f with the config's k as a compile-time constant (the kernels are template<int K>; K = 10 is the 512 x 10 code).  Only the
// compiled instances run: any other k is refused with a message (until 13 Dec every k but 10 silently ran the k = 8 code).
template<class F>
static void with_route_k(F&& f) {
    const int k = route_k_checked();
    if (k == 10) f(std::integral_constant<int, 10>{});
    else if (k == 8) f(std::integral_constant<int, 8>{});
    else throw std::invalid_argument("the route kernels have no instance for top-" + std::to_string(k) + " routing (compiled: 8, 10)");
}
bool route_k_supported(int k) { return k == 10 || k == 8; }   // the instances with_route_k runs
// The stand-ins (route_resident_k) and their subfit apply: the compiled 10 and 8, or the generic instance (K = 0) for any other k the
// shape allows.  with_route_k_resident runs the generic instance only when asked: the mask, post and loop kernels have no generic
// instance yet, so they keep with_route_k and route_k_supported.
bool route_resident_k_supported(int k) { return k >= 1 && k <= kRouteMaxK; }
template<class F>
static void with_route_k_resident(F&& f, bool generic) {
    const int k = route_k_checked();
    if (!generic && k == 10) f(std::integral_constant<int, 10>{});
    else if (!generic && k == 8) f(std::integral_constant<int, 8>{});
    else if (route_resident_k_supported(k)) f(std::integral_constant<int, 0>{});   // K = 0: the config's k at run time (kRouteMaxK bound)
    else throw std::invalid_argument("the stand-in kernels take top-k 1.." + std::to_string(kRouteMaxK) + " (got " + std::to_string(k) + ")");
}
// One note per feature, the first time it is asked for under a shape it has no instance for (the feature stays off; routing itself is unchanged).
void route_shape_off_note(const char* feature, int n_expert, int k) {
    static std::mutex m;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(m);
    if (!said.insert(feature).second) return;
    std::fprintf(stderr, "strata: %s is off for %d experts, top-%d: its kernels have no instance for that shape (compiled: 512 x 10, 256 x 8 for the mask, post and look-ahead; top-8 and top-10 for the loop records); the routing itself runs the generic path\n",
                 feature, n_expert, k);
}
int route_cfg_k() { return route_k_checked(); }
int route_cfg_floor() { return g_cfg_host == nullptr ? -1 : g_cfg_host->lo; }
void route_cfg_set_floor(int lo) {
    if (g_cfg_host == nullptr) return;
    g_cfg_host->lo = lo;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// STRATA_ROUTE_BUDGET_DYN: the verifier moves the budget between windows (after a window's sync, before the next launch).
void route_cfg_set_budget(float budget) {
    if (g_cfg_host == nullptr) return;
    g_cfg_host->budget = budget;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// STRATA_ROUTE_BUDGET_AUTO: both budgets together, between windows (as route_cfg_set_budget)
void route_cfg_set_budgets(float budget, float budget_tail) {
    if (g_cfg_host == nullptr) return;
    g_cfg_host->budget = budget;
    g_cfg_host->budget_tail = budget_tail;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
const RouteCfg* route_cfg_device() { return g_cfg_dev; }
// STRATA_LA_TAIL_READ: the open rule as the host holds it now (the same values the kernels read): any resident stand-in serves a rank at or above lo
bool route_cfg_tail_open() { return g_cfg_host != nullptr && g_cfg_host->margin >= 1e30f && g_cfg_host->budget_tail <= 0.f; }
namespace {
// STRATA_MTP_TALLY (measurement only): per (rank, expert) the router weight the drafter gave it; row 10 the rank-2 picks within one
// logit of rank 1; [11*512] the routed tokens.  One warp per token.
template<int NE, int K>
__global__ void route_tally_k(const float* __restrict__ logits, const int32_t* __restrict__ ids, const float* __restrict__ w,
                              float* __restrict__ acc, int32_t* __restrict__ seq_ids, float* __restrict__ seq_w,
                              unsigned int* __restrict__ seq_n, unsigned int seq_cap) {
    const int t = (int) blockIdx.x, lane = (int) threadIdx.x;
    unsigned int slot = 0;
    if (lane == 0 && seq_n != nullptr) slot = atomicAdd(seq_n, 1u);
    slot = __shfl_sync(0xffffffffu, slot, 0);
    if (lane >= K) return;
    const int e = ids[t * K + lane];
    const float v = w[t * K + lane];
    if (seq_n != nullptr && slot < seq_cap) { seq_ids[(size_t) slot * K + lane] = e; seq_w[(size_t) slot * K + lane] = v; }
    atomicAdd(&acc[lane * NE + e], v);
    if (lane == 2 && logits[(size_t) t * NE + e] >= logits[(size_t) t * NE + ids[t * K + 1]] - 1.0f) atomicAdd(&acc[10 * NE + e], v);
    if (lane == 0) atomicAdd(&acc[11 * NE], 1.0f);
}
}
template<int NE, int K>
static void native_route_tally_t(const float* logits, const int32_t* ids, const float* weights, int n_tok, float* acc, void* stream,
                        int32_t* seq_ids, float* seq_w, unsigned int* seq_n, unsigned int seq_cap) {
    route_tally_k<NE, K><<<n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, acc, seq_ids, seq_w, seq_n, seq_cap);
}
namespace {
// STRATA_MTP_SLOTS: one warp per token (see mtp_slot_remap).  Every lane runs the same decisions (the argmax is a butterfly, so all
// lanes hold the winner); lane 0 does the atomics and the final writes, after all ten picks were read into registers.
template<int NE, int K>
__global__ void mtp_slot_remap_k(const float* __restrict__ logits, int32_t* __restrict__ ids, const int32_t* __restrict__ d_slot,
                                 uint8_t* __restrict__ ref, int32_t* __restrict__ want, unsigned int* __restrict__ want_n,
                                 unsigned int want_cap, unsigned long long* __restrict__ stats) {
    const int t = (int) blockIdx.x, lane = (int) threadIdx.x;
    int orig[K], chosen[K], fin[K];
    for (int r = 0; r < K; ++r) { orig[r] = ids[t * K + r]; chosen[r] = -1; }
    for (int r = 0; r < K; ++r) {
        const int e = orig[r];
        const int s = (e >= 0 && e < NE) ? d_slot[e] : -1;
        if (lane == 0) atomicAdd(&stats[r], 1ull);
        if (s >= 0) {
            fin[r] = s;
            if (lane == 0) { ref[s] = 1; atomicAdd(&stats[10 + r], 1ull); }
            continue;
        }
        if (r < 2 && lane == 0) {
            const unsigned int i = atomicAdd(want_n, 1u);
            if (i < want_cap) want[i] = e;
        }
        float bv = -FLT_MAX;
        int bi = -1;
        for (int x = lane; x < NE; x += 32) {
            if (d_slot[x] < 0) continue;
            bool used = false;
            for (int q = 0; q < K; ++q) if (orig[q] == x || chosen[q] == x) { used = true; break; }
            if (used) continue;
            const float v = logits[(size_t) t * NE + x];
            if (bi < 0 || v > bv) { bv = v; bi = x; }   // this lane's x ascend: the first (lowest id) of equal values stays
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        const int best = __shfl_sync(0xffffffffu, bi, 0);
        chosen[r] = best;
        fin[r] = best >= 0 ? d_slot[best] : 0;
    }
    if (lane == 0) for (int r = 0; r < K; ++r) ids[t * K + r] = fin[r];
}
}  // namespace
template<int NE, int K>
static void mtp_slot_remap_t(const float* logits, int32_t* ids, const int32_t* d_slot, int n_tok, uint8_t* ref, int32_t* want, unsigned int* want_n,
                    unsigned int want_cap, unsigned long long* stats, void* stream) {
    mtp_slot_remap_k<NE, K><<<n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, d_slot, ref, want, want_n, want_cap, stats);
}
// STRATA_MTP_ZC (opt-in, with STRATA_MTP_SLOTS): one thread per (token, rank).  Marks the slot of a resident pick (ref = 1, a hit) and
// writes the rank 0-1 misses to `want`; the ids are NOT changed (a miss is computed from its pinned RAM copy, see moe_group_ptr).
template<int NE, int K>
__global__ void mtp_zc_mark_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ d_slot, int n_thr,
                              uint8_t* __restrict__ ref, int32_t* __restrict__ want, unsigned int* __restrict__ want_n,
                              unsigned int want_cap, unsigned long long* __restrict__ stats) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_thr) return;
    const int r = idx % K;
    const int e = ids[idx];
    atomicAdd(&stats[r], 1ull);
    const int s = (e >= 0 && e < NE) ? d_slot[e] : -1;
    if (s >= 0) {
        ref[s] = 1;
        atomicAdd(&stats[10 + r], 1ull);
    } else if (r < 2) {
        const unsigned int i = atomicAdd(want_n, 1u);
        if (i < want_cap) want[i] = e;
    }
}
template<int NE, int K>
static void mtp_zc_mark_t(const int32_t* ids, const int32_t* d_slot, int n_tok, uint8_t* ref, int32_t* want, unsigned int* want_n,
                 unsigned int want_cap, unsigned long long* stats, void* stream) {
    const int n_thr = n_tok * K;
    const int block = 128;
    mtp_zc_mark_k<NE, K><<<(n_thr + block - 1) / block, block, 0, static_cast<cudaStream_t>(stream)>>>(ids, d_slot, n_thr, ref, want, want_n,
                                                                                              want_cap, stats);
}
// The public MTP entry points: each runs its _t body at the drafter's own (n_expert, k), not the trunk's route config (a drafter's
// shape can differ from the trunk's).  The pairs are the compiled ones of native_router_topk_supported (512 x 10, 256 x 8).
namespace {
template<class F>
void with_mtp_shape(int n_expert, int k, F&& f) {
    if (n_expert == 512 && k == 10) f(std::integral_constant<int, 512>{}, std::integral_constant<int, 10>{});
    else if (n_expert == 256 && k == 8) f(std::integral_constant<int, 256>{}, std::integral_constant<int, 8>{});
    else throw std::invalid_argument("the drafter's route kernels have no instance for " + std::to_string(n_expert) + " experts, top-" +
                                     std::to_string(k) + " (compiled: 512 x 10, 256 x 8)");
}
}  // namespace
void native_route_tally(const float* logits, const int32_t* ids, const float* weights, int n_tok, int n_expert, int k, float* acc, void* stream,
                        int32_t* seq_ids, float* seq_w, unsigned int* seq_n, unsigned int seq_cap) {
    with_mtp_shape(n_expert, k, [&](auto nc, auto kc) {
        native_route_tally_t<decltype(nc)::value, decltype(kc)::value>(logits, ids, weights, n_tok, acc, stream, seq_ids, seq_w, seq_n, seq_cap);
    });
}
void mtp_slot_remap(const float* logits, int32_t* ids, const int32_t* d_slot, int n_tok, int n_expert, int k, uint8_t* ref, int32_t* want,
                    unsigned int* want_n, unsigned int want_cap, unsigned long long* stats, void* stream) {
    with_mtp_shape(n_expert, k, [&](auto nc, auto kc) {
        mtp_slot_remap_t<decltype(nc)::value, decltype(kc)::value>(logits, ids, d_slot, n_tok, ref, want, want_n, want_cap, stats, stream);
    });
}
void mtp_zc_mark(const int32_t* ids, const int32_t* d_slot, int n_tok, int n_expert, int k, uint8_t* ref, int32_t* want, unsigned int* want_n,
                 unsigned int want_cap, unsigned long long* stats, void* stream) {
    with_mtp_shape(n_expert, k, [&](auto nc, auto kc) {
        mtp_zc_mark_t<decltype(nc)::value, decltype(kc)::value>(ids, d_slot, n_tok, ref, want, want_n, want_cap, stats, stream);
    });
}
// STRATA_FRAGILE_CTRL_EVERY: the fragile control flag, a host-mapped int (1 = this window is a control: no stand-in or mask move), written
// between windows by route_fragile_control.  Its device alias is read by route_resident_k and route_mask_k at each launch, as the mask's
// control flag is.  Allocated on the first request for it; nullptr until then (no control windows).
static uint32_t* g_frag_ctrl_host = nullptr;   // the hold bitmask (route_fragile_hold)
static uint32_t* g_frag_ctrl_dev = nullptr;
// SPEC-recheck-gated step F: the per-row shift cap, host-mapped float [32] (+inf = none), written between windows; and the refusal counters
// [2] (device: [0] refused moves, [1] row launches with a refusal), read and reset by route_shift_cap_read.  Allocated before any capture.
static float* g_cap_host = nullptr;
static float* g_cap_dev = nullptr;
static unsigned long long* g_cap_stats = nullptr;
// The RAM floor's environment (read once): shared by native_route_resident and native_route_post.
static void resident_env(float& cheap_margin, int& cheap_rank0, int& cheap_anytier) {
    // STRATA_ROUTE_RAM_FLOOR's safety: the stand-in for a rank 0-1 pick must be within STRATA_ROUTE_RAM_FLOOR_MARGIN logits (default 1,
    // the margin SPEC E1 found sound for rank 1), and rank 0 is replaced only with STRATA_ROUTE_RAM_FLOOR_RANK0=1 (off: it leaked
    // <|im_start|>user into an answer at 94K tokens, 20 Oct)
    static const float cm = [] { const char* v = std::getenv("STRATA_ROUTE_RAM_FLOOR_MARGIN"); return v ? (float) std::atof(v) : 1.0f; }();
    static const int r0 = [] { const char* v = std::getenv("STRATA_ROUTE_RAM_FLOOR_RANK0"); return v != nullptr && std::atoi(v) != 0 ? 1 : 0; }();
    // STRATA_ROUTE_RAM_FLOOR_ANYTIER (default ON since 20 Oct, =0 turns it off): a close stand-in replaces a rank 0-1 pick in the
    // RAM tier too, not only one that would come from the SSD
    static const int at = [] { const char* v = std::getenv("STRATA_ROUTE_RAM_FLOOR_ANYTIER"); return v == nullptr || std::atoi(v) != 0 ? 1 : 0; }();
    cheap_margin = cm;
    cheap_rank0 = r0;
    cheap_anytier = at;
}
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok,
                           unsigned long long* stats, void* stream, float* want, int32_t* rows, float* repl,
                           const uint8_t* ring, const uint8_t* cheap, unsigned long long* bstats, float* row_shift,
                           const float* pair_c, int32_t* lrn_rec, int layer, const float* pair_pe, MaskEvs* mev, int row_base,
                           float* margin_out, const SubfitRoute* sub, const LoopPick* lp, int32_t* cand, bool generic_instance) {
    if (!stream || n_tok < 1 || !res_layer || g_cfg_dev == nullptr) throw std::invalid_argument("native_route_resident: bad arguments");
    float cheap_margin;
    int cheap_rank0, cheap_anytier;
    resident_env(cheap_margin, cheap_rank0, cheap_anytier);
    with_route_k_resident([&](auto kc) {
        constexpr int K = decltype(kc)::value;
        route_resident_k<K><<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(   // one warp (32 threads) per token
            logits, ids, weights, res_layer, n_tok, g_cfg_dev, stats, want, n_tok <= 8 ? g_detail : nullptr, n_tok <= 8 ? rows : nullptr,
            n_tok <= 8 ? repl : nullptr, ring, cheap, cheap_margin, cheap_rank0, cheap_anytier, bstats, row_shift,
            pair_c, lrn_rec, layer, pair_pe, mev, row_base, g_frag_ctrl_dev, margin_out, g_cap_dev, g_cap_stats,
            sub != nullptr ? *sub : SubfitRoute{}, lp != nullptr ? *lp : LoopPick{}, cand);
    }, generic_instance);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_MASK=<share> (opt-in, changes the output): the least-used experts of each layer (the tail of the expert profile) are masked.
// After the router's top-k, a masked pick of rank >= lo moves to the best unmasked expert the token did not pick; rank lo-1 moves only
// when that expert is within `edge` logits (edge > 0); ranks below lo-1 stay.  The rule and the settings are route-resident's.  A move is
// a substitution: its w x gap (w the router's weight on the pick, gap the pick's logit minus the substitute's, >= 0) joins the row's
// row_shift, so the flip re-check sees the close calls the mask makes.  The flip re-check's exact re-run is launched without the mask by
// the verifier.  One warp per token; the weights are the softmax of the new picks when any moved (as route-resident does).
static uint8_t* g_mask_dev = nullptr;                // device [layers][n_expert], 1 = masked
static unsigned long long* g_mask_stats = nullptr;  // device [2]: masked picks seen, picks moved
static int* g_mask_ctrl_host = nullptr;             // host-mapped int: 1 = a control window (no mask moves); g_mask_ctrl_dev is its device alias (STRATA_MASK_RESIDENT)
static int* g_mask_ctrl_dev = nullptr;
static uint32_t* g_mask_cost = nullptr;             // device [layers][ne]: the router's picks that are not cheap (the SSD demand; STRATA_MASK_RESIDENT)
static size_t g_mask_cost_n = 0;
static int g_mask_dev_id = -1;
static int64_t g_mask_layers = 0, g_mask_ne = 0;
static int g_mask_lo = 6;
static int g_mask_cost_lo = 6;                      // STRATA_MASK_RESIDENT: the SSD demand counts ranks below this (the stand-ins' first rank)
static std::vector<uint8_t> g_mask_host;            // the same mask on the host, [layers][n_expert] (the RAM tier reads it; empty: unset)
static float g_mask_edge = -1.0f;
namespace {
// STRATA_MASK_RESIDENT: an expert is cheap when the router reads it without an SSD fetch: on the card (res), in the look-ahead ring, or in the
// RAM tier (route_resident_k's `have` and the RAM floor's table, as one rule).  `res` is the layer's slice, ring and cheap may be nullptr.
__device__ __forceinline__ bool mask_cheap(int f, const int32_t* res, const uint8_t* ring, const uint8_t* cheap) {
    return res[f] >= 0 || (ring != nullptr && ring[f] != 0) || (cheap != nullptr && cheap[f] != 0);
}
// The mask's rule for one token t of a warp (lane = threadIdx.x; one warp per token).  SPEC-router-fuse step 1/2: a device function, so the
// fused selection kernel and the post-routing kernel run the same code as the one-kernel launch below.
template<int K>
__device__ __forceinline__ void route_mask_warp(float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                                                const uint8_t* __restrict__ mask, int t, int lo, float edge,
                                                float* __restrict__ row_shift, unsigned long long* __restrict__ stats, MaskEvs* __restrict__ mev,
                                                int layer, int row_base, bool reset, const int32_t* __restrict__ res,
                                                const uint8_t* __restrict__ ring, const uint8_t* __restrict__ cheap,
                                                uint32_t* __restrict__ cost, const int* __restrict__ ctrl, int cost_lo,
                                                const uint32_t* __restrict__ fctrl, int ne, const float* __restrict__ cap = nullptr,
                                                unsigned long long* __restrict__ cap_stats = nullptr, const SubfitRoute sub = SubfitRoute{},
                                                const LoopPick lp = LoopPick{}) {
    const int lane = (int) threadIdx.x;
    const int row = row_base + t;
    // SPEC-substitute-fit stage 2: this row's substitution record starts empty (the resident stage fills what it moves; the apply consumes)
    if (sub.orig != nullptr && lane == 0)
        for (int r = 0; r < K; ++r) {
            sub.orig[(size_t) t * K + r] = -1;
            sub.flag[(size_t) t * K + r] = 0;
        }
    // SPEC-recheck-gated step F: the row's shift cap and its running shift (as route_resident_warp: uniform values)
    const float cap_row = (cap != nullptr && row < 32) ? cap[row] : INFINITY;
    float shift_acc = row_shift != nullptr ? row_shift[t] : 0.0f;
    bool cap_hit = false;
    if (mev != nullptr && reset && lane == 0 && row < kMaskEvRows) mev->n[row] = 0u;   // (this row's list starts empty)
    // ne: the routed experts per token (the logits row stride and the expert range; 512 for the 512-expert router and for the look-ahead's
    // 8 x 512 logits, the model's own count otherwise). A fixed 512 here read another row's logits and scanned 256 extra experts for a 256-expert model.
    const float* l = logits + (size_t) t * ne;
    int32_t* id = ids + (size_t) t * K;
    int my[K];
    for (int r = 0; r < K; ++r) my[r] = id[r];
    // STRATA_MASK_RESIDENT: the router's own picks that would be read from the SSD are this decode row's demand.  Counted before any move, so
    // a masked expert keeps its count and the mask does not flip it in and out.  Only decode rows (mev) count; the look-ahead's guesses do not.
    // Only ranks below cost_lo count: the stand-ins (ranks at or above it) serve those reads, so they are not paid SSD demand.
    if (res != nullptr && cost != nullptr && mev != nullptr && lane == 0)
        for (int r = 0; r < K && r < cost_lo; ++r)
            if (my[r] >= 0 && my[r] < ne && !mask_cheap(my[r], res, ring, cheap)) atomicAdd(cost + (size_t) layer * ne + my[r], 1u);
    // STRATA_MASK_RESIDENT control window (route_mask_control): nothing moves, the router's picks stay; the masked picks still count as seen
    // (moved adds nothing).  *ctrl is the same for every lane, so the return is uniform across the warp.
    // STRATA_FRAGILE_CTRL_EVERY (fctrl): a fragile control window moves nothing here either (its row_shift stays 0), and counts the same way.
    if ((ctrl != nullptr && *ctrl != 0) || fragile_held(fctrl, row)) {
        if (lane == 0 && stats != nullptr) {
            unsigned long long masked = 0;
            for (int r = 0; r < K; ++r)
                if (my[r] >= 0 && my[r] < ne && mask[my[r]] != 0) ++masked;
            atomicAdd(stats, masked);
        }
        return;
    }
    int seen = 0, moved = 0;
    for (int r = 0; r < K; ++r) {
        const int e = my[r];
        if (e < 0 || e >= ne || mask[e] == 0) continue;   // uniform across the warp
        ++seen;
        // --loop-adapter type 3: a pick that pass 1 served with a stand-in is served real on this pass (not moved by the mask either)
        {
            const int lps = loop_pick_status(lp, row, e, K);   // (uniform across the warp)
            if ((lps == 1 && !lp.sub_stay) || (lps == 2 && lp.reuse)) continue;   // (type 4: a reused real pick is not moved either)
        }
        // --loop-adapter type 8: a later pass takes pass 1's picks as they are; the mask moves nothing on it (a move would be a new pick)
        if (lp.pin) continue;
        // STRATA_MASK_RESIDENT: a masked pick that is already cheap stays (it costs no SSD read); it is still counted as seen
        if (res != nullptr && mask_cheap(e, res, ring, cheap)) continue;   // uniform across the warp
        const bool all = mask[e] == 2;   // level 2 (graduated, STRATA_MASK=learn): moves at every rank
        if (!all && r < lo - 1) continue;
        float bv = -INFINITY;
        int bi = -1;
        for (int f = lane; f < ne; f += 32) {   // the best unmasked expert the token did not pick (a strictly greater logit wins; lowest id on ties)
            if (mask[f] != 0) continue;
            if (res != nullptr && !mask_cheap(f, res, ring, cheap)) continue;   // STRATA_MASK_RESIDENT: the substitute must be cheap too
            bool used = false;
            for (int q = 0; q < K; ++q) used |= my[q] == f;
            if (used) continue;
            if (bi < 0 || l[f] > bv) { bv = l[f]; bi = f; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if (bi < 0) continue;                                // uniform
        const float gap = fmaxf(0.0f, l[e] - bv);
        if (!all && r == lo - 1 && !(edge > 0.0f && gap <= edge)) continue;
        // STRATA_MASK_RESIDENT: below the stand-ins' first rank (cost_lo) a move is gated as the stand-ins gate theirs - the substitute must be
        // within the stand-ins' edge (STRATA_ROUTE_RESIDENT_EDGE; none: no move) - at every level, so STRATA_MASK_FLOOR=all keeps the top ranks'
        // logit check (7 Nov: without it, rank-0 swaps cut answers short and looped the reasoning).  Uniform across the warp (gap is reduced).
        if (res != nullptr && r < cost_lo && !(edge > 0.0f && gap <= edge)) continue;
        // SPEC-recheck-gated step F: a move past the row's shift cap is refused (the pick stays; uniform: gap and the weight are warp-reduced).
        // SPEC-substitute-fit stage 2: a fitted pair is taken corrected instead (subfit_rule::decide; no table: the old test)
        bool corr = false;
        float add_shift = weights[(size_t) t * K + r] * gap;
        const int fslot = sub.lut != nullptr ? sub_slot(sub, e, bi, ne) : -1;   // (uniform: e and bi are warp-uniform)
        if (cap_row < INFINITY || fslot >= 0) {
            const float resid = (fslot >= 0 && sub.resid != nullptr) ? sub.resid[fslot] : 1.0f;
            const strata::core::subfit_rule::Move mv = strata::core::subfit_rule::decide(
                shift_acc, cap_row, cap_row < INFINITY, weights[(size_t) t * K + r] * gap, fslot >= 0, resid, sub.mode);
            if (!mv.take) {
                if (lane == 0) {
                    cap_hit = true;
                    if (cap_stats != nullptr) atomicAdd(cap_stats, 1ull);
                }
                continue;
            }
            if (mv.corrected) {
                corr = true;
                add_shift = mv.add;
            }
        }
        shift_acc += add_shift;
        if (lane == 0 && row_shift != nullptr) atomicAdd(row_shift + t, add_shift);
        if (lane == 0 && mev != nullptr && row < kMaskEvRows) {   // STRATA_MASK=learn: the replaced pick and its risk
            const unsigned q = mev->n[row]++;
            if (q < kMaskEvCap) mev->e[row][q] = MaskEv{layer, e, weights[(size_t) t * K + r] * gap, (int32_t) (1 | ((r & 15) << 1)) /* mask_ev_pack(1, r) */};
        }
        my[r] = bi;
        ++moved;
        if (lane == 0 && sub.orig != nullptr) {   // SPEC-substitute-fit stage 2: the router's pick e and the move's correction flag
            sub.orig[(size_t) t * K + r] = (int16_t) e;
            sub.flag[(size_t) t * K + r] = corr ? 1 : 0;
            if (cap_stats != nullptr) {
                atomicAdd(cap_stats + 3, 1ull);
                if (corr) atomicAdd(cap_stats + 2, 1ull);
            }
        }
    }
    if (lane == 0 && stats != nullptr) {
        atomicAdd(stats, (unsigned long long) seen);
        atomicAdd(stats + 1, (unsigned long long) moved);
    }
    if (lane == 0 && cap_hit && cap_stats != nullptr) atomicAdd(cap_stats + 1, 1ull);   // step F: this row had a refused move in this launch
    if (moved == 0) return;                                  // uniform: no move, the router's bits stay
    if (lane == 0) {
        float m = -INFINITY;
        for (int r = 0; r < K; ++r) m = fmaxf(m, l[my[r]]);
        float ex[K], sum = 0.0f;
        for (int r = 0; r < K; ++r) { ex[r] = expf(l[my[r]] - m); sum += ex[r]; }
        for (int r = 0; r < K; ++r) { id[r] = my[r]; weights[(size_t) t * K + r] = ex[r] / sum; }
    }
}
template<int K>
__global__ void route_mask_k(float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                             const uint8_t* __restrict__ mask, int n_tok, int lo, float edge, float* __restrict__ row_shift,
                             unsigned long long* __restrict__ stats, MaskEvs* __restrict__ mev, int layer, int row_base, bool reset,
                             const int32_t* __restrict__ res, const uint8_t* __restrict__ ring, const uint8_t* __restrict__ cheap,
                             uint32_t* __restrict__ cost, const int* __restrict__ ctrl, int cost_lo, const uint32_t* __restrict__ fctrl,
                             const float* __restrict__ cap, unsigned long long* __restrict__ cap_stats, const SubfitRoute sub,
                             const LoopPick lp, int ne) {
    const int t = (int) blockIdx.x;   // one warp (32 threads) per token
    if (t >= n_tok) return;
    route_mask_warp<K>(logits, ids, weights, mask, t, lo, edge, row_shift, stats, mev, layer, row_base, reset, res, ring, cheap, cost, ctrl,
                    cost_lo, fctrl, ne, cap, cap_stats, sub, lp);
}
}  // namespace
bool route_mask_set(const uint8_t* host, int64_t n_layers, int64_t n_expert, int lo, float edge, std::string& msg, int cost_lo) {
    if (g_mask_dev != nullptr) { msg = "already set"; return false; }
    // the mask's expert count is the route config's (the launchers index both with it); a mismatch is refused here, not at a launch
    if (g_cfg_shape_set && g_cfg_host->ne != n_expert) { msg = "the mask's expert count differs from route_cfg_set_experts"; return false; }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); msg = "no CUDA device"; return false; }
    const size_t n = (size_t) n_layers * (size_t) n_expert;
    uint8_t* dm = nullptr;
    unsigned long long* st = nullptr;
    if (cudaMalloc((void**) &dm, n) != cudaSuccess || cudaMemcpy(dm, host, n, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMalloc((void**) &st, 2 * sizeof(unsigned long long)) != cudaSuccess ||
        cudaMemset(st, 0, 2 * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (dm != nullptr) (void) cudaFree(dm);
        if (st != nullptr) (void) cudaFree(st);
        msg = "no room on the GPU for it";
        return false;
    }
    // the SSD-demand counters (STRATA_MASK_RESIDENT): [layers][n_expert], zeroed, indexed by the model's own expert count (the kernel's ne).
    // route_mask_cost_read hands them out at the same [layers][n_expert] stride the learner reads with. On failure they stay nullptr and the feature has
    // no cost data (the mask itself is unaffected).
    uint32_t* cst = nullptr;
    const size_t cn = (size_t) n_layers * (size_t) n_expert;
    {
        if (cudaMalloc((void**) &cst, cn * sizeof(uint32_t)) != cudaSuccess || cudaMemset(cst, 0, cn * sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            if (cst != nullptr) (void) cudaFree(cst);
            cst = nullptr;
        }
    }
    // the control flag (STRATA_MASK_RESIDENT): a host-mapped int beside the stats, as g_cheap_host is (read by the kernel at launch, written
    // between windows by route_mask_control).  On failure: nullptr, so no control windows.
    int* ctl = nullptr;
    int* ctl_d = nullptr;
    if (cudaHostAlloc((void**) &ctl, sizeof(int), cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        ctl = nullptr;
    } else if (cudaHostGetDevicePointer((void**) &ctl_d, ctl, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(ctl);
        ctl = nullptr;
        ctl_d = nullptr;
    } else {
        *ctl = 0;
    }
    if (ctl == nullptr) std::fprintf(stderr, "strata: STRATA_MASK_RESIDENT: no host-mapped control flag, so no control windows\n");
    g_mask_dev = dm;
    g_mask_host.assign(host, host + n);
    g_mask_stats = st;
    g_mask_ctrl_host = ctl;
    g_mask_ctrl_dev = ctl_d;
    g_mask_cost = cst;
    g_mask_cost_n = cst != nullptr ? cn : 0;
    g_mask_dev_id = dev;
    g_mask_layers = n_layers;
    g_mask_ne = n_expert;
    g_mask_lo = lo;
    g_mask_cost_lo = cost_lo < 0 ? lo : cost_lo;
    g_mask_edge = edge;
    return true;
}
const uint8_t* route_mask_layer(int64_t layer, int64_t n_expert) {
    if (g_mask_dev == nullptr || n_expert != g_mask_ne || layer < 0 || layer >= g_mask_layers) return nullptr;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    return dev == g_mask_dev_id ? g_mask_dev + (size_t) layer * (size_t) n_expert : nullptr;   // another GPU's router keeps its own picks
}
const std::vector<uint8_t>* route_mask_host() { return &g_mask_host; }
bool route_mask_cost_read(std::vector<uint32_t>& out) {   // the SSD-demand counters, [layers][n_expert] (not reset: the learner takes the deltas)
    out.clear();
    if (g_mask_cost == nullptr) return false;
    // the device counters are [layers][ne] and the readers use the same stride (the model's own expert count): copied as they are
    out.assign(g_mask_cost_n, 0u);
    if (cudaMemcpy(out.data(), g_mask_cost, g_mask_cost_n * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        out.clear();
        return false;
    }
    return true;
}
void native_route_mask(float* logits, int32_t* ids, float* weights, const uint8_t* mask, int n_tok, float* row_shift, void* stream,
                       MaskEvs* mev, int layer, int row_base, const int32_t* res, const uint8_t* ring, const uint8_t* cheap,
                       const SubfitRoute* sub, const LoopPick* lp) {
    if (!mask || !logits || !ids || !weights || n_tok < 1 || g_mask_stats == nullptr) return;
    // the mask's control flag (STRATA_MASK_RESIDENT, or STRATA_MASK_CTRL under the old rule: the window moves nothing in either case) and the
    // fragile control flag (STRATA_FRAGILE_CTRL_EVERY: the same window, no move), both read at launch
    with_route_k([&](auto kc) {
        constexpr int K = decltype(kc)::value;
        route_mask_k<K><<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights, mask, n_tok, g_mask_lo,
                                                                                  g_mask_edge, row_shift, g_mask_stats, mev, layer, row_base,
                                                                                  layer == 0, res, ring, cheap, g_mask_cost,
                                                                                  g_mask_ctrl_dev, g_mask_cost_lo, g_frag_ctrl_dev, g_cap_dev, g_cap_stats,
                                                                                  sub != nullptr ? *sub : SubfitRoute{}, lp != nullptr ? *lp : LoopPick{},
                                                                                  (int) g_mask_ne);
    });
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_MASK_RESIDENT: the window's control flag, written between windows (no kernel of the previous window still reads it: run() syncs its
// stream and joins the look-ahead's before it returns).  The write is a host store to mapped memory, as route_cfg_set_budgets' is.
void route_mask_control(bool on) {
    if (g_mask_ctrl_host == nullptr) return;
    *(volatile int*) g_mask_ctrl_host = on ? 1 : 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
// STRATA_FRAGILE_CTRL_EVERY: the window's fragile control flag, written between windows (same contract as route_mask_control).  on = true
// allocates the flag on first use; false when it cannot be had (then this window is not a control window).  off is a no-op until it exists.
// The flag is allocated once, before any graph capture (route_fragile_control_alloc at the verifier's init): a kernel captured while the
// device alias is still nullptr would never read the flag.  Without it, route_fragile_control(true) is false and no window is a control.
bool route_fragile_control_alloc() {
    if (g_frag_ctrl_host != nullptr) return true;
    uint32_t* h = nullptr;
    uint32_t* d = nullptr;
    if (cudaHostAlloc((void**) &h, sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(h);
        return false;
    }
    *h = 0;
    g_frag_ctrl_host = h;
    g_frag_ctrl_dev = d;
    return true;
}
bool route_fragile_hold_ready() { return g_frag_ctrl_host != nullptr; }
bool route_fragile_hold(uint32_t bits) {
    if (g_frag_ctrl_host == nullptr) return false;
    *(volatile uint32_t*) g_frag_ctrl_host = bits;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}
// A row count n (the SPEC-recheck-cheap form): rows 0..n-1 held.  n >= 32 holds every row (the all-ones mask).
bool route_fragile_rows(int n) {
    if (n < 0) n = 0;
    return route_fragile_hold(n >= 32 ? 0xFFFFFFFFu : ((1u << n) - 1u));
}
bool route_fragile_control(bool on) { return route_fragile_hold(on ? 0xFFFFFFFFu : 0u); }
// SPEC-recheck-gated step F: the cap array (host-mapped, all +inf to start) and the refusal counters (device).  false when one cannot be had;
// then the kernels get nullptr and nothing is capped.
bool route_shift_cap_alloc() {
    if (g_cap_host != nullptr) return true;
    float* h = nullptr;
    float* d = nullptr;
    if (cudaHostAlloc((void**) &h, 32 * sizeof(float), cudaHostAllocMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(h);
        return false;
    }
    for (int i = 0; i < 32; ++i) h[i] = INFINITY;
    unsigned long long* st = nullptr;
    if (cudaMalloc((void**) &st, 4 * sizeof(unsigned long long)) != cudaSuccess || cudaMemset(st, 0, 4 * sizeof(unsigned long long)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (st != nullptr) (void) cudaFree(st);
        (void) cudaFreeHost(h);
        return false;
    }
    g_cap_host = h;
    g_cap_dev = d;
    g_cap_stats = st;
    return true;
}
// Between windows: the caps of rows 0..n-1 (n <= 32); the rest stay +inf.  Graph-safe as the fragile hold is (read at each launch).
bool route_shift_cap_set(const float* caps, int n) {
    if (g_cap_host == nullptr) return false;
    for (int i = 0; i < 32; ++i) ((volatile float*) g_cap_host)[i] = (caps != nullptr && i < n) ? caps[i] : INFINITY;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return true;
}
// Between requests: the refusals since the last read (moves, row launches), read and reset.  false when none exists.
bool route_shift_cap_read(unsigned long long& moves, unsigned long long& rows, unsigned long long* corrected, unsigned long long* substituted) {
    moves = rows = 0;
    if (corrected != nullptr) *corrected = 0;
    if (substituted != nullptr) *substituted = 0;
    if (g_cap_stats == nullptr) return false;
    unsigned long long v[4] = {0, 0, 0, 0};
    if (cudaMemcpy(v, g_cap_stats, sizeof v, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMemset(g_cap_stats, 0, sizeof v) != cudaSuccess) (void) cudaGetLastError();
    moves = v[0];
    rows = v[1];
    if (corrected != nullptr) *corrected = v[2];
    if (substituted != nullptr) *substituted = v[3];
    return true;
}
bool route_mask_update(const std::vector<uint8_t>& host) {
    if (g_mask_dev == nullptr || host.size() != g_mask_host.size()) return false;
    const size_t ne = (size_t) g_mask_ne;
    if (host == g_mask_host) return true;   // nothing differs: no wait, no copy
    // the look-ahead learner's batch reads these rows on its own non-blocking stream (la_b_grad_k): wait for all work before rewriting them
    // (7 Nov review: a synchronous copy does not order against non-blocking streams).  Rare: a mask change, every 256 tokens at most.
    if (cudaDeviceSynchronize() != cudaSuccess) { (void) cudaGetLastError(); return false; }
    for (int64_t il = 0; il < g_mask_layers; ++il) {
        const size_t o = (size_t) il * ne;
        if (std::equal(host.begin() + (ptrdiff_t) o, host.begin() + (ptrdiff_t) (o + ne), g_mask_host.begin() + (ptrdiff_t) o)) continue;
        if (cudaMemcpy(g_mask_dev + o, host.data() + o, ne, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::copy(host.begin() + (ptrdiff_t) o, host.begin() + (ptrdiff_t) (o + ne), g_mask_host.begin() + (ptrdiff_t) o);
    }
    return true;
}
bool route_mask_read(unsigned long long& seen, unsigned long long& moved) {   // the request's counts (read and reset; between requests)
    if (g_mask_stats == nullptr) return false;
    unsigned long long h[2] = {0, 0};
    if (cudaMemcpy(h, g_mask_stats, sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    (void) cudaMemset(g_mask_stats, 0, sizeof h);
    seen = h[0];
    moved = h[1];
    return true;
}
struct PostArgs {
    float* logits;
    int32_t* ids;
    float* weights;
    int n_tok;
    int ne;                  // the routed experts per token (the logits stride of the mask's scan; g_mask_ne)
    int lne;                 // the logits row stride of the label copy: the model's expert count (route config ne, set for every model)
    int layer;
    int row_base;
    const uint8_t* mask;
    int mask_lo;
    float mask_edge;
    int cost_lo;
    const int* mctrl;
    unsigned long long* mstats;
    uint32_t* cost;
    MaskEvs* mev;
    const int32_t* mres;
    const uint8_t* mring;
    const uint8_t* mcheap;
    float* row_shift;
    const int32_t* res;
    unsigned long long* rstats;
    float* want;
    int32_t* rows;
    float* repl;
    const uint8_t* rring;
    const uint8_t* rcheap;
    float cheap_margin;
    int cheap_rank0;
    int cheap_anytier;
    unsigned long long* bstats;
    const float* pair_c;
    int32_t* lrn_rec;
    const float* pair_pe;
    unsigned long long* detail;
    const uint32_t* fctrl;
    const RouteCfg* cfg;
    float* label;
    float* margin_out;          // SPEC-recheck-gated C (layers 0-3; nullptr = off)
    const float* cap;           // SPEC-recheck-gated F: the per-row shift caps (nullptr = off)
    unsigned long long* cap_stats;
    SubfitRoute sub;            // SPEC-substitute-fit stage 2 (all null = off)
    LoopPick lp;                // --loop-adapter type 3 (off unless on)
    int32_t* cand;              // STRATA_CAPTURE: the rule's per-pick stand-in candidate [T*K] (nullptr = off)
};
// SPEC-router-fuse step 2: the layer's own post-routing stages in ONE launch, one warp per token: the learner's label copy (the logits,
// unchanged by the stages), the layer's mask (route_mask_warp), then route_resident_warp.  The same bodies in the same order as the
// separate launches, so every output is the same.  Off (STRATA_ROUTER_FUSE=0 or STRATA_ROUTER_FUSE_POST=0) the verifier makes the calls.
template<int K>
__global__ void route_post_k(PostArgs a) {
    const int t = (int) blockIdx.x;   // one warp (32 threads) per token
    if (t >= a.n_tok) return;
    const int lane = (int) threadIdx.x;
    if (a.label != nullptr)
        for (int i = lane; i < a.lne; i += 32) a.label[(size_t) t * a.lne + i] = a.logits[(size_t) t * a.lne + i];   // row stride: the model's expert count
    if (a.mask != nullptr)
        route_mask_warp<K>(a.logits, a.ids, a.weights, a.mask, t, a.mask_lo, a.mask_edge, a.row_shift, a.mstats, a.mev, a.layer, a.row_base,
                        a.layer == 0, a.mres, a.mring, a.mcheap, a.cost, a.mctrl, a.cost_lo, a.fctrl, a.ne, a.cap, a.cap_stats, a.sub, a.lp);
    __syncwarp();   // the mask's ids and weights are what the resident stage reads
    if (a.res != nullptr)
        route_resident_warp<K>(a.logits, a.ids, a.weights, a.res, t, a.cfg, a.rstats, a.want, a.detail, a.rows, a.repl, a.rring, a.rcheap,
                            a.cheap_margin, a.cheap_rank0, a.cheap_anytier, a.bstats, a.row_shift, a.pair_c, a.lrn_rec, a.layer, a.pair_pe,
                            a.mev, a.row_base, a.fctrl, a.margin_out, a.cap, a.cap_stats, a.sub, a.lp, a.cand);
}
// --loop-adapter (loop types 1-4): the pass-1 record of a core layer and the later passes' counts (loop_adapter.hpp).  One thread per
// element; the rows are the window's rows row_base + t.  No host round trip: the counters are read where the stats are printed.
template<int K>
__global__ void loop_pick_save_k(const int32_t* __restrict__ ids, int32_t* __restrict__ orig, int n_el, int row_base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_el) return;
    orig[(int64_t) row_base * K + i] = ids[i];
}
template<int K>
__global__ void loop_pick_mark_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ orig, uint16_t* __restrict__ sub, int n_tok,
                                 int row_base, unsigned long long* __restrict__ cnt) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    const int row = row_base + t;
    unsigned bits = 0;
    for (int r = 0; r < K; ++r)
        if (ids[(int64_t) t * K + r] != orig[(int64_t) row * K + r]) bits |= 1u << r;
    sub[row] = (uint16_t) bits;
    if (cnt != nullptr && bits != 0) atomicAdd(cnt, (unsigned long long) __popc(bits));
}
template<int K>
__global__ void loop_pick_count_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ orig, const uint16_t* __restrict__ sub,
                                  int n_tok, int row_base, unsigned long long* __restrict__ cnt) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    const int row = row_base + t;
    const unsigned bits = sub[row];
    unsigned long long hits = 0;
    for (int r = 0; r < K; ++r) {
        const int32_t e = ids[(int64_t) t * K + r];
        for (int q = 0; q < K; ++q)
            if (((bits >> q) & 1u) != 0u && orig[(int64_t) row * K + q] == e) {   // a later-pass pick of a pass-1 substituted expert
                ++hits;
                break;
            }
    }
    if (cnt != nullptr) {
        atomicAdd(cnt + 1, hits);
        atomicAdd(cnt + 2, (unsigned long long) K);
    }
}
template<int K>
static void loop_pick_save_t(const int32_t* ids, int32_t* orig, int n_tok, int row_base, void* stream) {
    if (!ids || !orig || n_tok < 1) throw std::invalid_argument("loop_pick_save: bad arguments");
    const int n_el = n_tok * K;
    loop_pick_save_k<K><<<(unsigned) ((n_el + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, orig, n_el, row_base);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_pick_mark_t(const int32_t* ids, const int32_t* orig, uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt, void* stream) {
    if (!ids || !orig || !sub || n_tok < 1) throw std::invalid_argument("loop_pick_mark: bad arguments");
    loop_pick_mark_k<K><<<(unsigned) ((n_tok + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, orig, sub, n_tok, row_base, cnt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_pick_count_t(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt,
                     void* stream) {
    if (!ids || !orig || !sub || n_tok < 1) throw std::invalid_argument("loop_pick_count: bad arguments");
    loop_pick_count_k<K><<<(unsigned) ((n_tok + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, orig, sub, n_tok, row_base, cnt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// --loop-adapter type 4 (loop_adapter.hpp): the reuse of pass-1 real outputs.  Entry e = t*10 + r of a group; its window row is row_base + t.
template<int K>
__global__ void loop_reuse_mark_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ orig, const uint16_t* __restrict__ sub,
                                  int n_tok, int row_base, int32_t* __restrict__ reuse, unsigned long long* __restrict__ cnt) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tok) return;
    const int row = row_base + t;
    const unsigned bits = sub[row];
    unsigned long long hits = 0;
    for (int r = 0; r < K; ++r) {
        const int32_t e = ids[(int64_t) t * K + r];
        int32_t found = -1;
        for (int q = 0; q < K; ++q)
            if (orig[(int64_t) row * K + q] == e && ((bits >> q) & 1u) == 0u) {   // pass 1 served this expert real
                found = q;
                break;
            }
        reuse[(int64_t) row * K + r] = found;
        hits += found >= 0 ? 1ull : 0ull;
    }
    if (cnt != nullptr && hits != 0) atomicAdd(cnt + 3, hits);
}
template<int K>
__global__ void loop_reuse_encode_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ reuse, int32_t* __restrict__ enc, int n_el,
                                    int row_base) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_el) return;
    enc[i] = reuse[(int64_t) row_base * K + i] >= 0 ? -ids[i] - 2 : ids[i];
}
template<int K>
__global__ void loop_reuse_save_k(const float* __restrict__ parts, const int32_t* __restrict__ slot, const float* __restrict__ row_sd,
                                  const uint16_t* __restrict__ sub, uint16_t* __restrict__ rec, int n_el, int row_base, int ncols) {
    const int e = blockIdx.x;
    if (e >= n_el) return;
    const int t = e / K, r = e % K;
    const int row = row_base + t;
    if (((sub[row] >> r) & 1u) != 0u) return;   // a substitute's output is not kept (its pick is not the router's)
    const int64_t prow = slot != nullptr ? (int64_t) slot[e] : (int64_t) e;
    const float s = row_sd != nullptr ? row_sd[prow] : 1.0f;
    const float* src = parts + prow * ncols;
    uint16_t* dst = rec + ((int64_t) row * K + r) * ncols;
    for (int j = threadIdx.x; j < ncols; j += blockDim.x) dst[j] = __half_as_ushort(__float2half(src[j] * s));
}
template<int K>
__global__ void loop_reuse_restore_k(float* __restrict__ parts, const int32_t* __restrict__ slot, const int32_t* __restrict__ reuse,
                                     const uint16_t* __restrict__ rec, int n_el, int row_base, int ncols, float* __restrict__ row_sd) {
    const int e = blockIdx.x;
    if (e >= n_el) return;
    const int t = e / K, r = e % K;
    const int row = row_base + t;
    const int32_t q = reuse[(int64_t) row * K + r];
    if (q < 0) return;
    const int64_t prow = slot != nullptr ? (int64_t) slot[e] : (int64_t) e;
    const uint16_t* src = rec + ((int64_t) row * K + q) * ncols;
    float* dst = parts + prow * ncols;
    for (int j = threadIdx.x; j < ncols; j += blockDim.x) dst[j] = __half2float(__ushort_as_half(src[j]));
    if (row_sd != nullptr && threadIdx.x == 0) row_sd[prow] = 1.0f;   // the saved value already holds the scale
}
template<int K>
static void loop_reuse_mark_t(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, int32_t* reuse,
                     unsigned long long* cnt, void* stream) {
    if (!ids || !orig || !sub || !reuse || n_tok < 1) throw std::invalid_argument("loop_reuse_mark: bad arguments");
    loop_reuse_mark_k<K><<<(unsigned) ((n_tok + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, orig, sub, n_tok, row_base, reuse, cnt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_DECODE_STAGE_TIMERS counters of a later pass's plan (lp_cnt_ [4..6]): [4] += 1 per call (one step and group), [5] += 1 when the device
// planned the group (*skip == ring), [6] += the reused entries whose raw id is not resident in the layer's table res (the H1 count: a miss
// the device plan would have seen before loop_reuse_encode).  Read only at the print; nothing on the decode path waits for it.
template<int K>
__global__ void loop_plan_count_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ reuse, const int32_t* __restrict__ res,
                                  int n_expert, int n_el, int row_base, const uint32_t* __restrict__ skip, uint32_t ring,
                                  unsigned long long* __restrict__ cnt) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(cnt + 4, 1ull);
        if (skip != nullptr && *skip == ring) atomicAdd(cnt + 5, 1ull);
    }
    unsigned long long miss = 0;
    if (reuse != nullptr)
        for (int i = threadIdx.x; i < n_el; i += blockDim.x) {
            const int t = i / K, r = i - t * K;
            if (reuse[(int64_t) (row_base + t) * K + r] < 0) continue;
            const int32_t id = ids[i];
            if (id < 0 || id >= n_expert || res[id] < 0) ++miss;
        }
    if (miss != 0) atomicAdd(cnt + 6, miss);
}
template<int K>
static void loop_plan_count_t(const int32_t* ids, const int32_t* reuse, const int32_t* res, int n_expert, int n_tok, int row_base,
                     const uint32_t* skip, uint32_t ring, unsigned long long* cnt, void* stream) {
    if (!ids || !res || !cnt || n_tok < 1) throw std::invalid_argument("loop_plan_count: bad arguments");
    loop_plan_count_k<K><<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, reuse, res, n_expert, n_tok * K, row_base, skip, ring, cnt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_reuse_encode_t(const int32_t* ids, const int32_t* reuse, int32_t* enc, int n_tok, int row_base, void* stream) {
    if (!ids || !reuse || !enc || n_tok < 1) throw std::invalid_argument("loop_reuse_encode: bad arguments");
    const int n_el = n_tok * K;
    loop_reuse_encode_k<K><<<(unsigned) ((n_el + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, reuse, enc, n_el, row_base);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_reuse_save_t(const float* parts, const int32_t* slot, const float* row_sd, const uint16_t* sub, uint16_t* rec, int n_tok,
                     int row_base, int ncols, void* stream) {
    if (!parts || !sub || !rec || n_tok < 1 || ncols < 1) throw std::invalid_argument("loop_reuse_save: bad arguments");
    loop_reuse_save_k<K><<<(unsigned) (n_tok * K), 128, 0, static_cast<cudaStream_t>(stream)>>>(parts, slot, row_sd, sub, rec, n_tok * K,
                                                                                            row_base, ncols);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_reuse_restore_t(float* parts, const int32_t* slot, const int32_t* reuse, const uint16_t* rec, int n_tok, int row_base, int ncols,
                        float* row_sd, void* stream) {
    if (!parts || !reuse || !rec || n_tok < 1 || ncols < 1) throw std::invalid_argument("loop_reuse_restore: bad arguments");
    loop_reuse_restore_k<K><<<(unsigned) (n_tok * K), 128, 0, static_cast<cudaStream_t>(stream)>>>(parts, slot, reuse, rec, n_tok * K, row_base,
                                                                                              ncols, row_sd);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_LOOP_SUBERR (measurement only; loop_adapter.hpp): for a pass-2 reused real pick, the resident stand-in the rule would pick (the
// best resident expert by logit that is not one of the row's final picks), its plan, and the error against the stored real output.
// One block per entry (entry = t * 10 + r of the group); 128 threads.
template<int K>
__global__ void loop_suberr_pick_k(const int32_t* __restrict__ ids, const int32_t* __restrict__ reuse, const float* __restrict__ logits,
                                   const int32_t* __restrict__ res, int n_expert, int n_slots, int32_t* __restrict__ shadow) {
    __shared__ float s_v[128];
    __shared__ int s_i[128];
    const int i = blockIdx.x;
    const int t = i / K;
    if (reuse[i] < 0) {
        if (threadIdx.x == 0) shadow[i] = -1;
        return;
    }
    float bv = -INFINITY;
    int bi = -1;
    for (int f = threadIdx.x; f < n_expert; f += blockDim.x) {
        // a candidate must have a slot of the arena: its offset is slot_off[slot] (or slot * blob), so an out-of-range slot is no stand-in
        if (res[f] < 0 || res[f] >= n_slots) continue;
        bool used = false;
        for (int q = 0; q < K; ++q) used |= ids[t * K + q] == f;
        if (used) continue;
        const float v = logits[(int64_t) t * n_expert + f];
        if (bi < 0 || v > bv) { bv = v; bi = f; }
    }
    s_v[threadIdx.x] = bv;
    s_i[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const int oi = s_i[threadIdx.x + s];
            const float ov = s_v[threadIdx.x + s];
            if (oi >= 0 && (s_i[threadIdx.x] < 0 || ov > s_v[threadIdx.x] || (ov == s_v[threadIdx.x] && oi < s_i[threadIdx.x]))) {
                s_v[threadIdx.x] = ov;
                s_i[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) shadow[i] = s_i[0];
}
// The plan of the shadow groups: one group per valid entry (its stand-in expert, entries [idx, idx + 1)), in the layout of resident_plan
// (counts | start | dst | tok | pad | ptr | ptr2 | start2).  n_el <= 128.
// The slot of entry j's stand-in, or -1 when the entry has none (the same rule as the pick kernel, checked again so that no offset is read
// outside the arena).
__device__ __forceinline__ int32_t suberr_slot(const int32_t* __restrict__ shadow, const int32_t* __restrict__ res, int j, int n_slots) {
    const int32_t e = shadow[j];
    if (e < 0) return -1;
    const int32_t s = res[e];
    return (s >= 0 && s < n_slots) ? s : -1;
}
__global__ void loop_suberr_plan_k(const int32_t* __restrict__ shadow, const int32_t* __restrict__ res, const uint8_t* __restrict__ cache_base,
                                   const unsigned long long* __restrict__ slot_off, long long blob, int n_slots, int n_el, int k,
                                   int32_t* __restrict__ pl, long long capx) {
    const int i = threadIdx.x;
    int32_t* counts = pl;
    int32_t* start = pl + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (pl + ptr_off);
    int32_t* start2 = pl + ptr_off + 4 * capx;
    int total = 0, before = 0;
    for (int j = 0; j < n_el; ++j) {
        const int v = suberr_slot(shadow, res, j, n_slots) >= 0;
        total += v;
        if (j < i) before += v;
    }
    const int32_t slot_i = i < n_el ? suberr_slot(shadow, res, i, n_slots) : -1;
    if (slot_i >= 0) {
        const int32_t slot = slot_i;
        ptr[before] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        start[before] = before;
        dst[before] = i;
        tok[before] = i / k;
    }
    if (i == 0) {
        start[total] = total;
        start2[0] = total;
        counts[0] = total;
        counts[1] = total;
        counts[2] = 0;
    }
}
// Error of the shadow outputs against the stored real outputs of the reused entries, weighted by the combine's routing weight:
// acc[0] += sum (w (shadow - real))^2, acc[1] += sum (w real)^2, acc[2] += 1 per entry.  shadow [n_el][ncols] (entry-major), rec the layer's
// record [rows][10][ncols] (fp16; row = row_base + t, rank q = reuse), reuse, w and shadow_id [n_el].
template<int K>
__global__ void loop_suberr_k(const float* __restrict__ shadow, const uint16_t* __restrict__ rec, const int32_t* __restrict__ reuse,
                              const float* __restrict__ w, const int32_t* __restrict__ shadow_id, int row_base, int ncols,
                              double* __restrict__ acc) {
    __shared__ double s_d[128], s_r[128];
    const int i = blockIdx.x;
    const int t = i / K;
    const bool on = shadow_id[i] >= 0 && reuse[i] >= 0;
    const int q = on ? reuse[i] : 0;
    const double wt = (double) w[i];
    const uint16_t* real = rec + ((int64_t) (row_base + t) * K + q) * ncols;
    const float* sh = shadow + (int64_t) i * ncols;
    double sd = 0.0, sr = 0.0;
    if (on) {
        for (int j = threadIdx.x; j < ncols; j += blockDim.x) {
            const double rv = (double) __half2float(__ushort_as_half(real[j]));
            const double dv = (double) sh[j] - rv;
            sd += wt * wt * dv * dv;
            sr += wt * wt * rv * rv;
        }
    }
    s_d[threadIdx.x] = sd;
    s_r[threadIdx.x] = sr;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
            s_r[threadIdx.x] += s_r[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && on) {
        atomicAdd(acc, s_d[0]);
        atomicAdd(acc + 1, s_r[0]);
        atomicAdd(acc + 2, 1.0);
    }
}
template<int K>
static void loop_suberr_pick_t(const int32_t* ids, const int32_t* reuse, const float* logits, const int32_t* res, int n_expert, int n_slots, int n_el,
                      int32_t* shadow, void* stream) {
    if (!ids || !reuse || !logits || !res || !shadow || n_el < 1 || n_el > 128 || n_expert < 1 || n_slots < 1)
        throw std::invalid_argument("loop_suberr_pick: bad arguments");
    loop_suberr_pick_k<K><<<(unsigned) n_el, 128, 0, static_cast<cudaStream_t>(stream)>>>(ids, reuse, logits, res, n_expert, n_slots, shadow);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void loop_suberr_plan(const int32_t* shadow, const int32_t* res, const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
                      int n_slots, int n_el, int k, int32_t* pl, long long capx, void* stream) {
    if (!shadow || !res || !cache_base || !pl || n_el < 1 || n_el > 128 || k < 1 || capx < n_el || n_slots < 1)
        throw std::invalid_argument("loop_suberr_plan: bad arguments");
    loop_suberr_plan_k<<<1, 128, 0, static_cast<cudaStream_t>(stream)>>>(shadow, res, cache_base, slot_off, blob, n_slots, n_el, k, pl, capx);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
template<int K>
static void loop_suberr_t(const float* shadow, const uint16_t* rec, const int32_t* reuse, const float* w, const int32_t* shadow_id, int n_el,
                 int row_base, int ncols, double* acc, void* stream) {
    if (!shadow || !rec || !reuse || !w || !shadow_id || !acc || n_el < 1 || ncols < 1) throw std::invalid_argument("loop_suberr: bad arguments");
    loop_suberr_k<K><<<(unsigned) n_el, 128, 0, static_cast<cudaStream_t>(stream)>>>(shadow, rec, reuse, w, shadow_id, row_base, ncols, acc);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// The loop's record width is the route's k (the instances of with_route_k: 10 and 8).  loop_adapter.hpp declares the gate.
bool loop_records_k_supported(int64_t k) { return route_k_supported((int) k); }
// The public loop entry points (loop_adapter.hpp): each runs its _t body at the route config's k (10 or 8; K = 10 is the code these were before).
void loop_pick_save(const int32_t* ids, int32_t* orig, int n_tok, int row_base, void* stream) {
    with_route_k([&](auto kc) { loop_pick_save_t<decltype(kc)::value>(ids, orig, n_tok, row_base, stream); });
}
void loop_pick_mark(const int32_t* ids, const int32_t* orig, uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt, void* stream) {
    with_route_k([&](auto kc) { loop_pick_mark_t<decltype(kc)::value>(ids, orig, sub, n_tok, row_base, cnt, stream); });
}
void loop_pick_count(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, unsigned long long* cnt,
                     void* stream) {
    with_route_k([&](auto kc) { loop_pick_count_t<decltype(kc)::value>(ids, orig, sub, n_tok, row_base, cnt, stream); });
}
void loop_reuse_mark(const int32_t* ids, const int32_t* orig, const uint16_t* sub, int n_tok, int row_base, int32_t* reuse,
                     unsigned long long* cnt, void* stream) {
    with_route_k([&](auto kc) { loop_reuse_mark_t<decltype(kc)::value>(ids, orig, sub, n_tok, row_base, reuse, cnt, stream); });
}
void loop_reuse_encode(const int32_t* ids, const int32_t* reuse, int32_t* enc, int n_tok, int row_base, void* stream) {
    with_route_k([&](auto kc) { loop_reuse_encode_t<decltype(kc)::value>(ids, reuse, enc, n_tok, row_base, stream); });
}
void loop_plan_count(const int32_t* ids, const int32_t* reuse, const int32_t* res, int n_expert, int n_tok, int row_base,
                     const uint32_t* skip, uint32_t ring, unsigned long long* cnt, void* stream) {
    with_route_k([&](auto kc) { loop_plan_count_t<decltype(kc)::value>(ids, reuse, res, n_expert, n_tok, row_base, skip, ring, cnt, stream); });
}
void loop_reuse_save(const float* parts, const int32_t* slot, const float* row_sd, const uint16_t* sub, uint16_t* rec, int n_tok,
                     int row_base, int ncols, void* stream) {
    with_route_k([&](auto kc) { loop_reuse_save_t<decltype(kc)::value>(parts, slot, row_sd, sub, rec, n_tok, row_base, ncols, stream); });
}
void loop_reuse_restore(float* parts, const int32_t* slot, const int32_t* reuse, const uint16_t* rec, int n_tok, int row_base, int ncols,
                        float* row_sd, void* stream) {
    with_route_k([&](auto kc) { loop_reuse_restore_t<decltype(kc)::value>(parts, slot, reuse, rec, n_tok, row_base, ncols, row_sd, stream); });
}
void loop_suberr_pick(const int32_t* ids, const int32_t* reuse, const float* logits, const int32_t* res, int n_expert, int n_slots, int n_el,
                      int32_t* shadow, void* stream) {
    with_route_k([&](auto kc) { loop_suberr_pick_t<decltype(kc)::value>(ids, reuse, logits, res, n_expert, n_slots, n_el, shadow, stream); });
}
void loop_suberr(const float* shadow, const uint16_t* rec, const int32_t* reuse, const float* w, const int32_t* shadow_id, int n_el,
                 int row_base, int ncols, double* acc, void* stream) {
    with_route_k([&](auto kc) { loop_suberr_t<decltype(kc)::value>(shadow, rec, reuse, w, shadow_id, n_el, row_base, ncols, acc, stream); });
}
// STRATA_LOOP_STOPP (measurement only): per row, the softmax probability of the stop ids (ids[0] = count, ids[1..] = the ids; the mapped
// host memory the host fills before the window).  One block per row, 256 threads.
__global__ void loop_stopp_k(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids, float* __restrict__ out) {
    __shared__ float s[256];
    const float* l = logits + (size_t) blockIdx.x * (size_t) n_vocab;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < n_vocab; j += blockDim.x) m = fmaxf(m, l[j]);
    s[threadIdx.x] = m;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] = fmaxf(s[threadIdx.x], s[threadIdx.x + k]);
        __syncthreads();
    }
    const float mx = s[0];
    __syncthreads();
    float z = 0.0f;
    for (int j = threadIdx.x; j < n_vocab; j += blockDim.x) z += expf(l[j] - mx);
    s[threadIdx.x] = z;
    __syncthreads();
    for (int k = blockDim.x / 2; k > 0; k >>= 1) {
        if (threadIdx.x < k) s[threadIdx.x] += s[threadIdx.x + k];
        __syncthreads();
    }
    const float zs = s[0];
    __syncthreads();
    if (threadIdx.x == 0) {
        float ze = 0.0f;
        const int cnt = ids[0] < 0 ? 0 : (ids[0] > 8 ? 8 : ids[0]);
        for (int q = 0; q < cnt; ++q) {
            const int32_t e = ids[1 + q];
            if (e >= 0 && e < n_vocab) ze += expf(l[e] - mx);
        }
        out[blockIdx.x] = zs > 0.0f ? ze / zs : 0.0f;
    }
}
void loop_stopp_rows(const float* logits, int n_vocab, int T, const int32_t* ids, float* out, void* stream) {
    if (!logits || !ids || !out || T < 1 || n_vocab < 1) throw std::invalid_argument("loop_stopp_rows: bad arguments");
    loop_stopp_k<<<(unsigned) T, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, n_vocab, ids, out);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_LOOP_SKIP=measure (measurement only; loop_adapter.hpp): acc[0] += sum (x - y)^2, acc[1] += sum x^2 over n_el floats, acc[2] += n_rows.
// Grid-stride over the floats, 256 threads per block, at most 64 blocks; the block sums go to the double accumulators with atomicAdd (as
// loop_suberr_k does).  Only reads x and y.
__global__ void loop_skip_k(const float* __restrict__ x, const float* __restrict__ y, int64_t n_el, int n_rows, double* __restrict__ acc) {
    __shared__ double s_d[256], s_b[256];
    double sd = 0.0, sb = 0.0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n_el; i += (int64_t) gridDim.x * blockDim.x) {
        const double xv = (double) x[i];
        const double dv = xv - (double) y[i];
        sd += dv * dv;
        sb += xv * xv;
    }
    s_d[threadIdx.x] = sd;
    s_b[threadIdx.x] = sb;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            s_d[threadIdx.x] += s_d[threadIdx.x + s];
            s_b[threadIdx.x] += s_b[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(acc, s_d[0]);
        atomicAdd(acc + 1, s_b[0]);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) atomicAdd(acc + 2, (double) n_rows);
}
void loop_skip_measure(const float* x, const float* y, int64_t n_el, int n_rows, double* acc, void* stream) {
    if (!x || !y || !acc || n_el < 1 || n_rows < 1) throw std::invalid_argument("loop_skip_measure: bad arguments");
    const unsigned blocks = (unsigned) std::min<int64_t>((n_el + 255) / 256, 64);
    loop_skip_k<<<blocks, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n_el, n_rows, acc);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_LOOP_SKIP=on / STRATA_LOOP_MORE=on (loop_adapter.hpp): the per-window pass decision.  The signal and the threshold are read here, on
// the device, so the graph that follows is chosen by what this window measured.  The signal is written first and fenced, then the word the
// host spins on (both are mapped host memory), so a host that sees the word sees the signal.
__global__ void loop_seg_decide_k(const double* __restrict__ acc, const float* __restrict__ thr, int strict, int32_t* __restrict__ word,
                                  const int32_t* __restrict__ tag, double* __restrict__ sigout) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const double e = acc[1];
    const double sig = e > 0.0 ? sqrt(acc[0] / e) : (double) NAN;
    const double th = (double) thr[0];
    const bool stop = strict ? (sig < th) : (sig <= th);   // false for a NaN on either side
    sigout[0] = sig;
    __threadfence_system();
    *(volatile int32_t*) word = tag[0] + (stop ? 1 : 0);
    __threadfence_system();
}
void loop_seg_decide(const double* acc, const float* thr, int strict, int32_t* word, const int32_t* tag, double* sigout, void* stream) {
    if (!acc || !thr || !word || !tag || !sigout) throw std::invalid_argument("loop_seg_decide: bad arguments");
    loop_seg_decide_k<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(acc, thr, strict, word, tag, sigout);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void native_route_post(const RoutePostArgs& r, void* stream) {
    if (!stream || r.n_tok < 1) throw std::invalid_argument("native_route_post: a stream and at least one row");
    const bool mask_on = r.mask != nullptr && r.logits != nullptr && r.ids != nullptr && r.weights != nullptr && g_mask_stats != nullptr;
    if (r.res != nullptr && g_cfg_dev == nullptr) throw std::invalid_argument("native_route_post: the resident stage needs route_cfg_init");
    const bool res_on = r.res != nullptr;
    if (!mask_on && !res_on && r.label == nullptr) return;
    PostArgs a{};
    a.logits = r.logits; a.ids = r.ids; a.weights = r.weights; a.n_tok = r.n_tok; a.layer = r.layer; a.row_base = r.row_base;
    a.mask = mask_on ? r.mask : nullptr;
    a.mask_lo = g_mask_lo; a.mask_edge = g_mask_edge; a.cost_lo = g_mask_cost_lo; a.ne = (int) g_mask_ne; a.lne = g_cfg_host != nullptr ? (int) g_cfg_host->ne : 0; a.mctrl = g_mask_ctrl_dev; a.mstats = g_mask_stats;
    a.cost = g_mask_cost; a.mev = r.mev; a.mres = r.mres; a.mring = r.mring; a.mcheap = r.mcheap; a.row_shift = r.row_shift;
    a.res = res_on ? r.res : nullptr;
    a.rstats = r.rstats; a.want = r.want; a.rows = r.n_tok <= 8 ? r.rows : nullptr; a.repl = r.n_tok <= 8 ? r.repl : nullptr;
    a.rring = r.rring; a.rcheap = r.rcheap; a.bstats = r.bstats; a.pair_c = r.pair_c; a.lrn_rec = r.lrn_rec; a.pair_pe = r.pair_pe;
    a.detail = r.n_tok <= 8 ? g_detail : nullptr; a.fctrl = g_frag_ctrl_dev; a.cfg = g_cfg_dev;
    resident_env(a.cheap_margin, a.cheap_rank0, a.cheap_anytier);
    a.label = r.label;
    a.margin_out = r.margin_out; a.cap = g_cap_dev; a.cap_stats = g_cap_stats;
    a.sub = r.sub != nullptr ? *r.sub : SubfitRoute{};
    a.lp = r.lp != nullptr ? *r.lp : LoopPick{};
    a.cand = r.cand;
    with_route_k([&](auto kc) {
        constexpr int K = decltype(kc)::value;
        route_post_k<K><<<(unsigned) r.n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
    });
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
static int32_t* g_pred_host = nullptr;
static int32_t* g_pred_dev = nullptr;
static float* g_pred_logits = nullptr;
static float* g_pred_w = nullptr;
// The look-ahead's shape, fixed at allocation: its logits rows are n_expert wide, its ids and weights k wide (per row of 8 tokens).
// Every reader and writer takes its stride from these, never from a compiled width.
static int g_pred_ne = 0;
static int g_pred_k = 0;
// STRATA_LA_NEED: the dists this window's look-ahead computes, one bit per slot (route_pred_slot).  A device word (cudaMalloc, stream-ordered
// writes from route_pred_need_set): the graph's look-ahead kernels read it at each launch, so a dist whose bit is 0 costs no more than its exit.
// two words: [0] the dists whose picks (top-10, mask, edge skip, tail read) this window computes; [1] the dists whose GEMV it computes
// (a learning graph's learner needs its base logits for every dist it learns, so [1] can be wider than [0]; [0] is a subset of [1])
static constexpr int kNeedWords = 2;
static uint32_t* g_need_dev = nullptr;
bool route_pred_alloc(int64_t n_layers, int n_expert, int k) {
    if (g_pred_host != nullptr) return n_expert == g_pred_ne && k == g_pred_k;   // allocated once: the same shape again is fine
    if (n_layers <= 0 || !native_router_topk_supported(n_expert, k)) return false;   // no compiled instance for this shape: the look-ahead stays off
    const size_t n = (size_t) n_layers * kRoutePredDists * 8 * (size_t) k;
    if (cudaHostAlloc((void**) &g_pred_host, n * sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) { cudaGetLastError(); g_pred_host = nullptr; return false; }
    if (cudaHostGetDevicePointer((void**) &g_pred_dev, g_pred_host, 0) != cudaSuccess ||
        cudaMalloc((void**) &g_pred_logits, (size_t) kRoutePredDists * 8 * (size_t) n_expert * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void**) &g_pred_w, (size_t) kRoutePredDists * 8 * (size_t) k * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        g_pred_host = nullptr;
        g_pred_dev = nullptr;
        return false;
    }
    g_pred_ne = n_expert;
    g_pred_k = k;
    for (size_t i = 0; i < n; ++i) g_pred_host[i] = -1;
    // every dist on until a window says otherwise (the first launch sets the word anyway); no word: the kernels run every dist as before
    const uint32_t all_dists[kNeedWords] = {~0u, ~0u};
    if (cudaMalloc((void**) &g_need_dev, sizeof all_dists) != cudaSuccess || cudaMemcpy(g_need_dev, all_dists, sizeof all_dists, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        if (g_need_dev != nullptr) cudaFree(g_need_dev);
        g_need_dev = nullptr;
    }
    note_scratch_dev();
    return true;
}
// issue #10: like the router's other scratch, the look-ahead's buffers live on the GPU that allocated them; on any other GPU of a layer split
// the accessors answer null (that stage runs without the look-ahead) - handing them out made the other stage's graph touch another device's
// memory (an illegal address without peer access: "layer 0 never rang" on a 4080 + 2080 Ti split)
// route_pred_park: the look-ahead has no consumer (nothing reads its picks: no ring, no file tier to warm, no learner), so its per-layer
// prediction is not launched at all - it would only cost decode time (Qwen4 with every expert in RAM: 13 Dec, about 6% of decode).
static bool g_pred_parked = false;
void route_pred_park(bool parked) { g_pred_parked = parked; }
bool route_pred_active() { return g_pred_host != nullptr && !g_pred_parked && scratch_here(); }
// STRATA_LA_NEED: the dists this window computes (bit = route_pred_slot).  Stream-ordered: the copy runs on `stream` after the work already
// queued there, so the window's graph reads the word the host chose for it.  No word (or another GPU's scratch): nothing is written.
void route_pred_need_set(uint32_t picks, uint32_t gemv, void* stream) {
    if (g_need_dev == nullptr || stream == nullptr || !scratch_here()) return;
    const uint32_t words[kNeedWords] = {picks, gemv};
    cudaMemcpyAsync(g_need_dev, words, sizeof words, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
    cudaGetLastError();
}
const uint32_t* route_pred_need_dev() { return g_need_dev != nullptr && scratch_here() ? g_need_dev : nullptr; }
const uint32_t* route_pred_need_gemv_dev() { return g_need_dev != nullptr && scratch_here() ? g_need_dev + 1 : nullptr; }
const int32_t* route_pred_host() { return g_pred_host; }
int route_pred_k() { return g_pred_host != nullptr ? g_pred_k : 0; }
int32_t* route_pred_dev(int64_t target_layer, int dist) {
    const int slot = route_pred_slot(dist);
    return g_pred_dev && slot >= 0 && scratch_here() ? g_pred_dev + ((size_t) target_layer * kRoutePredDists + (size_t) slot) * 8 * (size_t) g_pred_k : nullptr;
}
float* route_pred_logits() { return scratch_here() ? g_pred_logits : nullptr; }
float* route_pred_weights() { return scratch_here() ? g_pred_w : nullptr; }
// SPEC-router-fuse step 1: the per-slot scratch (slot = route_pred_slot(dist)); slot 0 is route_pred_logits / route_pred_weights.
float* route_pred_logits_at(int slot) {
    return g_pred_logits != nullptr && slot >= 0 && slot < kRoutePredDists ? g_pred_logits + (size_t) slot * 8 * (size_t) g_pred_ne : nullptr;
}
float* route_pred_weights_at(int slot) {
    return g_pred_w != nullptr && slot >= 0 && slot < kRoutePredDists ? g_pred_w + (size_t) slot * 8 * (size_t) g_pred_k : nullptr;
}
// STRATA_LA_GEMV_Q8 (opt-in; VRAM only when on): an 8-bit copy of every layer's router, [n_layers][n_expert][n_embd] int8 and
// [n_layers][n_expert] fp32 scales, made once at load (router_q8_quantize).  The look-ahead ranks the experts, so the copy serves its GEMV.
static int8_t* g_q8_w = nullptr;
static float* g_q8_s = nullptr;
static int64_t g_q8_layers = 0, g_q8_embd = 0;
static bool g_q8_ready = false;   // every layer's copy is made (a partial copy is never read)
bool route_pred_q8_alloc(int64_t n_layers, int64_t n_embd) {
    if (g_q8_w != nullptr) return n_layers == g_q8_layers && n_embd == g_q8_embd;
    if (g_pred_host == nullptr || n_layers <= 0 || n_embd <= 0 || !scratch_here()) return false;
    const size_t rows = (size_t) n_layers * (size_t) g_pred_ne;
    if (cudaMalloc((void**) &g_q8_w, rows * (size_t) n_embd) != cudaSuccess) { cudaGetLastError(); g_q8_w = nullptr; return false; }
    if (cudaMalloc((void**) &g_q8_s, rows * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        cudaFree(g_q8_w);
        g_q8_w = nullptr;
        g_q8_s = nullptr;
        return false;
    }
    g_q8_layers = n_layers;
    g_q8_embd = n_embd;
    return true;
}
void route_pred_q8_set_ready(bool ready) { g_q8_ready = ready; }
int64_t route_pred_q8_bytes() { return g_q8_w != nullptr ? g_q8_layers * g_pred_ne * (g_q8_embd + (int64_t) sizeof(float)) : 0; }
bool route_pred_q8_ready() { return g_q8_ready && scratch_here(); }
// the layer's copy (the loader writes it through these; the GEMV reads it only once route_pred_q8_ready())
int8_t* route_pred_q8_w(int64_t layer) {
    return g_q8_w != nullptr && scratch_here() && layer >= 0 && layer < g_q8_layers ? g_q8_w + (size_t) layer * (size_t) g_pred_ne * (size_t) g_q8_embd : nullptr;
}
float* route_pred_q8_s(int64_t layer) {
    return g_q8_s != nullptr && scratch_here() && layer >= 0 && layer < g_q8_layers ? g_q8_s + (size_t) layer * (size_t) g_pred_ne : nullptr;
}
// STRATA_LA_MODEL=<file> (opt-in): the published per-layer d=1 linear predictors (tools/predictor/export_la_model.py folds their
// standardisation in): for each target layer a bf16 [n_expert x H] matrix and a float bias, applied to the previous layer's router input.
static uint16_t* g_lam_w = nullptr;
static float* g_lam_b = nullptr;
static std::vector<char> g_lam_has;
static int64_t g_lam_h = 0;
static int g_lam_ne = 0;     // the expert count the matrices were written for (the file's header's); the look-ahead's rows must match it
static int g_lam_dev = -1;   // the GPU the matrices live on: another GPU's look-ahead keeps its router
// the predictor file's magics: "LAM1" (the published file: no shape words beyond experts, no identity) and "LAM2" (+ top-k, + the identity)
static constexpr uint32_t kLamV1Magic = 0x314D414Cu;
static constexpr uint32_t kLamV2Magic = 0x324D414Cu;
// the only shape a LAM1 file can describe: the published Qwen3.8 predictors (512 experts, top-10)
static constexpr int kLamV1Experts = 512;
static constexpr int kLamV1TopK = 10;
// The look-ahead's shape is the one route_pred_alloc fixed (g_pred_ne, g_pred_k), and the route config must be that shape too: the
// kernels read the config's ne and k at every launch, so a mismatch is refused here with a clear error, not misread.
static bool pred_shape_ok() {
    return g_cfg_shape_set && g_pred_ne > 0 && g_cfg_host->ne == g_pred_ne && g_cfg_host->k == g_pred_k && native_router_topk_supported(g_pred_ne, g_pred_k);
}
static const char* pred_shape_msg = "the look-ahead needs its allocated (experts, k) to match the route config, a compiled shape (route_cfg_set_experts)";
// The learner (la_*) takes its (experts, k) from the route config at allocation (LaLearn::NE, ::K); la_learn_shape_ok refuses any other.
bool route_pred_model_load(const char* path, int64_t n_layers, int64_t n_embd, int n_expert, int k, uint64_t model_fp, std::string& msg) {
    if (g_lam_w != nullptr) {
        int dev = -1;
        const bool same = cudaGetDevice(&dev) == cudaSuccess && dev == g_lam_dev;
        msg = same ? "already loaded" : "loaded on another GPU only (this GPU's look-ahead keeps the router)";
        return same && g_lam_h == n_embd && g_lam_ne == n_expert && (int64_t) g_lam_has.size() == n_layers;
    }
    if (n_expert <= 0 || n_expert != g_pred_ne || k != g_pred_k) {
        msg = "the look-ahead's shape (" + std::to_string(g_pred_ne) + " experts, top-" + std::to_string(g_pred_k) + ") is not the model's (" +
              std::to_string(n_expert) + " experts, top-" + std::to_string(k) + ")";
        return false;
    }
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) { msg = std::string("cannot open ") + path; return false; }
    // LAM1 (the published file, 4 words: magic, layers, experts, hidden) or LAM2 (the same 4 and then top-k and the model's identity,
    // low word then high word, as the LAL1 header).  A LAM1 file has no identity and describes the 512 x 10 model only.  A LAM2 file is
    // refused unless its identity is this model's (set by la_learn_set_model) and its shape is this model's.
    uint32_t hdr[7] = {0, 0, 0, 0, 0, 0, 0};
    bool hdr_ok = std::fread(hdr, 4 * sizeof(uint32_t), 1, f) == 1 && (hdr[0] == kLamV1Magic || hdr[0] == kLamV2Magic);
    if (hdr_ok && hdr[0] == kLamV2Magic) hdr_ok = std::fread(hdr + 4, 3 * sizeof(uint32_t), 1, f) == 1;
    std::string refuse;
    if (!hdr_ok) {
        refuse = "not an LAM1 or LAM2 file";
    } else {
        const bool shape_ok = (int64_t) hdr[1] == n_layers && hdr[2] == (uint32_t) n_expert && (int64_t) hdr[3] == n_embd;
        if (hdr[0] == kLamV1Magic) {
            if (!shape_ok || n_expert != kLamV1Experts || k != kLamV1TopK)
                refuse = "a LAM1 file (" + std::to_string(kLamV1Experts) + " experts, top-" + std::to_string(kLamV1TopK) +
                         ", no model identity) for this model";
        } else {
            const uint64_t fp_file = (uint64_t) hdr[5] | ((uint64_t) hdr[6] << 32);
            char a[24], b[24];
            std::snprintf(a, sizeof a, "%016llx", (unsigned long long) fp_file);
            std::snprintf(b, sizeof b, "%016llx", (unsigned long long) model_fp);
            if (model_fp == 0) refuse = "the model's identity is not set yet (a LAM2 file is keyed to it)";
            else if (fp_file != model_fp) refuse = std::string("a LAM2 file of another model (identity ") + a + ", this model " + b + ")";
            else if (!shape_ok || hdr[4] != (uint32_t) k)
                refuse = "a LAM2 file for " + std::to_string(hdr[2]) + " experts, top-" + std::to_string(hdr[4]) + " (layers " +
                         std::to_string(hdr[1]) + ")";
        }
    }
    if (!refuse.empty()) {
        std::fclose(f);
        msg = refuse + ": not loaded (the routers stay the look-ahead)";
        return false;
    }
    const size_t per_w = (size_t) n_expert * (size_t) n_embd;
    std::vector<uint16_t> w((size_t) n_layers * per_w);
    std::vector<float> b((size_t) n_layers * (size_t) n_expert, 0.0f);
    std::vector<char> has((size_t) n_layers, 0);
    bool ok = true;
    for (int64_t l = 0; l < n_layers && ok; ++l) {
        uint8_t present = 0;
        ok = std::fread(&present, 1, 1, f) == 1;
        if (!ok || present == 0) continue;
        ok = std::fread(w.data() + (size_t) l * per_w, sizeof(uint16_t), per_w, f) == per_w &&
             std::fread(b.data() + (size_t) l * n_expert, sizeof(float), (size_t) n_expert, f) == (size_t) n_expert;
        has[(size_t) l] = ok ? 1 : 0;
    }
    std::fclose(f);
    if (!ok) { msg = "the file is cut short"; return false; }
    if (cudaMalloc((void**) &g_lam_w, w.size() * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc((void**) &g_lam_b, b.size() * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        if (g_lam_w != nullptr) (void) cudaFree(g_lam_w);
        g_lam_w = nullptr;
        g_lam_b = nullptr;
        msg = "no room on the GPU for it";
        return false;
    }
    if (cudaMemcpy(g_lam_w, w.data(), w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_lam_b, b.data(), b.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaGetLastError();
        (void) cudaFree(g_lam_w);
        (void) cudaFree(g_lam_b);
        g_lam_w = nullptr;
        g_lam_b = nullptr;
        msg = "the copy to the GPU failed";
        return false;
    }
    g_lam_has = std::move(has);
    g_lam_h = n_embd;
    g_lam_ne = n_expert;
    if (cudaGetDevice(&g_lam_dev) != cudaSuccess) g_lam_dev = -1;
    int64_t n = 0;
    for (char c : g_lam_has) n += c;
    msg = std::to_string(n) + " layers, " + std::to_string((w.size() * 2 + b.size() * 4) >> 20) + " MiB of VRAM";
    return true;
}
const uint16_t* route_pred_model_w(int64_t target_layer) {
    if (g_lam_w == nullptr || target_layer < 0 || target_layer >= (int64_t) g_lam_has.size() || !g_lam_has[(size_t) target_layer]) return nullptr;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev != g_lam_dev) return nullptr;   // recorded for another GPU
    return g_lam_w + (size_t) target_layer * (size_t) g_lam_ne * (size_t) g_lam_h;
}
const float* route_pred_model_b(int64_t target_layer) {
    return route_pred_model_w(target_layer) != nullptr ? g_lam_b + (size_t) target_layer * (size_t) g_lam_ne : nullptr;
}
// logits [n_tok x ne] += bias[ne], the row stride and the bias length both the look-ahead's expert count
__global__ void pred_bias_add_k(float* __restrict__ logits, const float* __restrict__ bias, int n_tok, int ne) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_tok * ne) logits[i] += bias[i % ne];
}
void route_pred_bias_add(float* logits, const float* bias, int n_tok, void* stream) {
    if (g_lam_ne != g_pred_ne) throw std::invalid_argument("route_pred_bias_add: the predictor's and the look-ahead's expert counts differ");
    pred_bias_add_k<<<(n_tok * g_pred_ne + 255) / 256, 256, 0, (cudaStream_t) stream>>>(logits, bias, n_tok, g_pred_ne);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_LA_EDGE_SKIP (default on since 21 Oct, =0 off; decode look-ahead only: verify.cpp lookahead_node): the predicted rank lo-1 pick (the edge rank of the
// floor, route_resident_k's `edge`) is not read ahead when a resident expert outside the predicted ten scores within `edge` logits of it
// in the predicted logits: the router takes that stand-in, so the read would be wasted.  Its slot is set to -1 (the host's warm path skips
// a negative id) and counted.  One warp per token; the reads of ids finish before lane 0 writes (the shuffle is a warp barrier).
// Approximation: the router also refuses a stand-in past its maxrank or a heavy pick (wmax) and counts ring-landed experts as resident;
// neither is seen here.
// one warp of token t (SPEC-router-fuse step 1: a device function, shared by pred_edge_skip_k and the fused selection kernel)
__device__ __forceinline__ void pred_edge_skip_warp(const float* __restrict__ logits, int32_t* __restrict__ ids, const int32_t* __restrict__ res,
                                                    const RouteCfg* cfg, unsigned long long* __restrict__ skipped, int t) {
    const int lane = (int) threadIdx.x;
    const int lo = ((const volatile RouteCfg*) cfg)->lo;
    const float edge = ((const volatile RouteCfg*) cfg)->edge;
    const int ne = ((const volatile RouteCfg*) cfg)->ne, k = ((const volatile RouteCfg*) cfg)->k;   // the model's experts and picks (row strides)
    if (edge < 0.f || lo <= 0 || lo - 1 >= k) return;   // uniform across the warp
    const int r = lo - 1;
    const int32_t* id = ids + (size_t) t * k;
    const int e = id[r];
    if (e < 0 || e >= ne || res[e] >= 0) return;   // uniform: no pick, or already resident (not read ahead anyway)
    const float* l = logits + (size_t) t * ne;
    float bv = -INFINITY;
    for (int f = lane; f < ne; f += 32) {
        if (res[f] < 0) continue;   // not resident (the router's stand-in candidates are the resident experts)
        bool used = false;
        for (int q = 0; q < k; ++q) used |= id[q] == f;   // the router's stand-in is not one of the k picks
        if (!used && l[f] > bv) bv = l[f];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
    if (lane == 0 && bv > -INFINITY && l[e] - bv <= edge) {
        ids[(size_t) t * k + r] = -1;
        atomicAdd(skipped, 1ull);
    }
}
__global__ void pred_edge_skip_k(const float* __restrict__ logits, int32_t* __restrict__ ids, const int32_t* __restrict__ res,
                                 const RouteCfg* cfg, unsigned long long* __restrict__ skipped, int n_tok) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    pred_edge_skip_warp(logits, ids, res, cfg, skipped, t);
}
static unsigned long long* g_pred_skip = nullptr;   // device counter: skipped predictions since the last take
void route_pred_edge_skip_alloc() {
    if (g_pred_skip != nullptr) return;
    if (cudaMalloc((void**) &g_pred_skip, sizeof(unsigned long long)) != cudaSuccess) { cudaGetLastError(); g_pred_skip = nullptr; return; }
    cudaMemset(g_pred_skip, 0, sizeof(unsigned long long));
    note_scratch_dev();
}
void route_pred_edge_skip(const float* pred_logits, int32_t* pred_ids, const int32_t* res_layer, int n_tok, void* stream) {
    if (!pred_shape_ok()) throw std::invalid_argument(pred_shape_msg);
    const RouteCfg* cfg = route_cfg_device();
    if (cfg == nullptr || g_pred_skip == nullptr || !scratch_here() || pred_logits == nullptr || pred_ids == nullptr || res_layer == nullptr || !stream || n_tok < 1)
        return;
    pred_edge_skip_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(pred_logits, pred_ids, res_layer, cfg, g_pred_skip, n_tok);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// the skips counted since the last take (the request's stats line), then the counter is zeroed.  Called between requests, when the
// decode's stream is idle.
unsigned long long route_pred_edge_skips_take() {
    if (g_pred_skip == nullptr) return 0;
    unsigned long long v = 0;
    if (cudaMemcpy(&v, g_pred_skip, sizeof v, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return 0; }
    cudaMemset(g_pred_skip, 0, sizeof v);
    return v;
}
// STRATA_LA_TAIL_READ (opt-in; decode look-ahead only, verify.cpp lookahead_node): a predicted pick at rank lo..hi that the router would
// replace with a resident stand-in is not read ahead (its id becomes -1; the host warm skips a negative id).  The test is route_resident_k's
// for a rank at or above lo: the stand-in is the best resident expert outside the predicted ten, the place cap (maxrank) and the heavy-pick
// cap (wmax) refuse as there, and the replacement is taken when w * max(gap, 0) <= budget_tail (budget_tail > 0) or gap <= margin (else).
// The open rule (margin unlimited, tail budget 0) is not tested here: the host leaves every such guess unread (la_tail_read_mode 2).
// The config is the host-mapped RouteCfg, read at every launch, so the window's budgets reach this kernel as they reach the router.
// Approximations: the router's own picks before a swap (its `used` set) and the ring's landed copies (counted resident there) are not seen.
// one warp of token t (SPEC-router-fuse step 1: a device function, shared by pred_tail_read_k and the fused selection kernel)
__device__ __forceinline__ void pred_tail_read_warp(const float* __restrict__ logits, int32_t* __restrict__ ids, const float* __restrict__ w,
                                                    const int32_t* __restrict__ res, const RouteCfg* cfg, unsigned long long* __restrict__ skipped,
                                                    int t, int all_ranks) {
    const int lane = (int) threadIdx.x;
    const int lo = ((const volatile RouteCfg*) cfg)->lo;
    const int hi = ((const volatile RouteCfg*) cfg)->hi;
    const float margin = ((const volatile RouteCfg*) cfg)->margin;
    const float budget_tail = ((const volatile RouteCfg*) cfg)->budget_tail;
    const float budget = ((const volatile RouteCfg*) cfg)->budget;
    const int maxrank = ((const volatile RouteCfg*) cfg)->maxrank;
    const float wmax = ((const volatile RouteCfg*) cfg)->wmax;
    const bool tail_open = margin >= 1e30f && budget_tail <= 0.f;   // the open rule: the host leaves those ranks unread (no test)
    // STRATA_LA_TAIL_READ=2 (all_ranks): ranks below lo take the router's budget test too (w * gap <= budget), so a rank 0..lo-1
    // pick a stand-in will serve is not read either - only the picks that will be computed exactly are read ahead
    const int r0 = all_ranks != 0 && budget > 0.f ? 0 : lo;
    const int ne = ((const volatile RouteCfg*) cfg)->ne, k = ((const volatile RouteCfg*) cfg)->k;   // the model's experts and picks (row strides)
    const float* l = logits + (size_t) t * ne;
    int32_t* id = ids + (size_t) t * k;
    for (int r = r0; r <= hi && r < k; ++r) {   // uniform across the warp: every value below is reduced or read from the same place
        if (r >= lo && tail_open) break;
        const int e = id[r];
        if (e < 0 || e >= ne || res[e] >= 0) continue;   // no pick, or resident (no stand-in is needed)
        if (wmax > 0.f && w[(size_t) t * k + r] >= wmax) continue;   // a heavy pick stays exact (the router's wmax)
        float bv = -INFINITY;
        for (int f = lane; f < ne; f += 32) {
            if (res[f] < 0) continue;   // the router's stand-in candidates are the resident experts
            bool used = false;
            for (int q = 0; q < k; ++q) used |= id[q] == f;
            if (!used && l[f] > bv) bv = l[f];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bv = fmaxf(bv, __shfl_xor_sync(0xffffffffu, bv, off));
        if (bv == -INFINITY) continue;   // no resident stand-in: the pick is computed exactly
        if (maxrank > 0) {
            int place = 0;   // the stand-in's place in the router's ranking of all ne experts
            for (int f = lane; f < ne; f += 32) place += l[f] > bv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) place += __shfl_xor_sync(0xffffffffu, place, off);
            if (place >= maxrank) continue;   // refused by the place cap: exact
        }
        const float gap = l[e] - bv;
        const bool take = r < lo ? w[(size_t) t * k + r] * fmaxf(gap, 0.f) <= budget
                        : budget_tail > 0.f ? w[(size_t) t * k + r] * fmaxf(gap, 0.f) <= budget_tail : gap <= margin;
        if (lane == 0 && take) {
            id[r] = -1;
            atomicAdd(skipped, 1ull);
        }
        __syncwarp();   // lane 0's write is what the next rank's reads see
    }
}
__global__ void pred_tail_read_k(const float* __restrict__ logits, int32_t* __restrict__ ids, const float* __restrict__ w, const int32_t* __restrict__ res,
                                 const RouteCfg* cfg, unsigned long long* __restrict__ skipped, int n_tok, int all_ranks) {
    const int t = blockIdx.x;
    if (t >= n_tok) return;
    pred_tail_read_warp(logits, ids, w, res, cfg, skipped, t, all_ranks);
}
static unsigned long long* g_pred_tail = nullptr;   // device counter: stand-in-served predictions not read since the last take
void route_pred_tail_read_alloc() {
    if (g_pred_tail != nullptr) return;
    if (cudaMalloc((void**) &g_pred_tail, sizeof(unsigned long long)) != cudaSuccess) { cudaGetLastError(); g_pred_tail = nullptr; return; }
    cudaMemset(g_pred_tail, 0, sizeof(unsigned long long));
    note_scratch_dev();
}
void route_pred_tail_read(const int32_t* res_layer, int32_t* pred_ids, int n_tok, void* stream, int all_ranks) {
    if (!pred_shape_ok()) throw std::invalid_argument(pred_shape_msg);
    const RouteCfg* cfg = route_cfg_device();
    if (cfg == nullptr || g_pred_tail == nullptr || g_pred_w == nullptr || !scratch_here() || pred_ids == nullptr || res_layer == nullptr || !stream || n_tok < 1)
        return;
    pred_tail_read_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(g_pred_logits, pred_ids, g_pred_w, res_layer, cfg, g_pred_tail, n_tok, all_ranks);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
unsigned long long route_pred_tail_read_take() {
    if (g_pred_tail == nullptr) return 0;
    unsigned long long v = 0;
    if (cudaMemcpy(&v, g_pred_tail, sizeof v, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); return 0; }
    cudaMemset(g_pred_tail, 0, sizeof v);
    return v;
}
// SPEC-router-fuse step 1: the look-ahead's post-GEMV chain of ALL distances in one launch.  Block (token t, dist slot d) runs one warp:
// the top-10 of the dist's logits, then the same bodies as the one-kernel launches, in the same order: the layer mask of the target layer,
// route_pred_edge_skip, route_pred_tail_read (__syncwarp between them: each reads the ids the previous one wrote).  Dists are independent
// (their own logits, ids, weights, target layer), so the per-dist results equal the sequential chain's.
struct PredSelArgs {
    float* logits[kRoutePredDists];
    int32_t* ids[kRoutePredDists];
    float* w[kRoutePredDists];
    const uint8_t* mask[kRoutePredDists];
    const int32_t* mres[kRoutePredDists];
    const uint8_t* ring[kRoutePredDists];
    const uint8_t* cheap[kRoutePredDists];
    const int32_t* res[kRoutePredDists];
    int layer[kRoutePredDists];
    unsigned flags[kRoutePredDists];   // bit 0 mask, bit 1 edge skip, bit 2 tail read
    int n_tok;
    int lo_mask;
    float edge_mask;
    int cost_lo;
    const int* ctrl;
    const uint32_t* fctrl;
    unsigned long long* mstats;
    const RouteCfg* cfg;
    unsigned long long* eskip;
    unsigned long long* tskip;
    int tail_all;
    const uint32_t* need;   // STRATA_LA_NEED: the device word of the dists this launch computes (nullptr: all)
    int phase;              // 0: the fused chain; 1: the top-k only; 2: the post steps only (route_pred_select's phase)
};
template <int NE, int K>
__global__ void route_pred_sel_k(PredSelArgs a) {
    const int t = (int) blockIdx.x, d = (int) blockIdx.y;   // (one warp per block)
    if (t >= a.n_tok || a.logits[d] == nullptr) return;   // uniform across the block
    if (a.need != nullptr && ((*a.need >> d) & 1u) == 0u) return;   // this dist is not needed in this window: no top-k, mask or tail work
    float* lg = a.logits[d];
    int32_t* id = a.ids[d];
    float* w = a.w[d];
    // the look-ahead's logits are its own [8][NE] slot rows (route_pred_logits), its picks and weights [8][K]: the model's shape
    if (a.phase != 2) route_warp_topk<NE, K>(lg + (size_t) t * NE, id + (size_t) t * K, w + (size_t) t * K, (int) threadIdx.x);
    __syncwarp();
    if (a.phase == 1) return;   // uniform across the block
    if (a.flags[d] & 1u) {
        route_mask_warp<K>(lg, id, w, a.mask[d], t, a.lo_mask, a.edge_mask, nullptr, a.mstats, nullptr, a.layer[d], 0, a.layer[d] == 0,
                        a.mres[d], a.ring[d], a.cheap[d], nullptr, a.ctrl, a.cost_lo, a.fctrl, NE);
    }
    __syncwarp();
    if (a.flags[d] & 2u) pred_edge_skip_warp(lg, id, a.res[d], a.cfg, a.eskip, t);
    __syncwarp();
    if (a.flags[d] & 4u) pred_tail_read_warp(lg, id, w, a.res[d], a.cfg, a.tskip, t, a.tail_all);
}
void route_pred_select(const RoutePredDist (&dd)[kRoutePredDists], int n_tok, int tail_all, void* stream, const uint32_t* need, int phase) {
    if (!pred_shape_ok()) throw std::invalid_argument(pred_shape_msg);
    if (!stream || n_tok < 1 || n_tok > 8) throw std::invalid_argument("route_pred_select: a stream and 1..8 rows");
    PredSelArgs a{};
    const RouteCfg* cfg = route_cfg_device();
    bool any = false;
    for (int i = 0; i < kRoutePredDists; ++i) {
        const RoutePredDist& d = dd[i];
        a.logits[i] = d.logits; a.ids[i] = d.ids; a.w[i] = d.w; a.mask[i] = d.mask; a.mres[i] = d.mres; a.ring[i] = d.ring;
        a.cheap[i] = d.cheap; a.res[i] = d.res; a.layer[i] = d.layer; a.flags[i] = 0;
        if (d.logits == nullptr || d.ids == nullptr || d.w == nullptr) { a.logits[i] = nullptr; continue; }
        any = true;
        // the same guards as the one-kernel wrappers (native_route_mask, route_pred_edge_skip, route_pred_tail_read)
        if (d.mask != nullptr && g_mask_stats != nullptr) a.flags[i] |= 1u;
        if (d.res != nullptr && d.edge_on && cfg != nullptr && g_pred_skip != nullptr && scratch_here()) a.flags[i] |= 2u;
        if (d.res != nullptr && d.tail_on && cfg != nullptr && g_pred_tail != nullptr && scratch_here()) a.flags[i] |= 4u;
    }
    if (!any) return;
    a.n_tok = n_tok; a.lo_mask = g_mask_lo; a.edge_mask = g_mask_edge; a.cost_lo = g_mask_cost_lo; a.ctrl = g_mask_ctrl_dev;
    a.fctrl = g_frag_ctrl_dev; a.mstats = g_mask_stats; a.cfg = cfg; a.eskip = g_pred_skip; a.tskip = g_pred_tail; a.tail_all = tail_all;
    a.need = need;
    a.phase = phase;
    // the instance of the look-ahead's shape (the compiled (experts, k) pairs of native_router_topk_supported; pred_shape_ok checked it)
    const dim3 grid((unsigned) n_tok, kRoutePredDists);
    if (g_pred_ne == 512 && g_pred_k == 10)
        route_pred_sel_k<512, 10><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
    else if (g_pred_ne == 256 && g_pred_k == 8)
        route_pred_sel_k<256, 8><<<grid, 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
    else
        throw std::invalid_argument("route_pred_select: no instance for this look-ahead shape");
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
static uint8_t* g_ring = nullptr;
void route_ring_alloc(size_t n) {
    if (g_ring != nullptr || n == 0) return;
    if (cudaMalloc((void**) &g_ring, n) != cudaSuccess) { cudaGetLastError(); g_ring = nullptr; return; }
    cudaMemset(g_ring, 0, n);
    note_scratch_dev();
}
uint8_t* route_ring_ptr() { return g_ring; }
const uint8_t* route_ring_layer(int64_t layer, int64_t n_expert) { return g_ring && scratch_here() ? g_ring + (size_t) (layer * n_expert) : nullptr; }
// ---- STRATA_ROUTE_RAM_FLOOR: one byte per (layer, expert), 1 while the expert has a RAM-tier place (the CPU can compute it from RAM).  Host-mapped,
// not cudaMalloc like the ring above: the host writes it at every change of the tier and the kernel reads it at each launch (as RouteCfg does).
// Allocated once, outside graph capture; a null table is "off" in the kernel.
static uint8_t* g_cheap_host = nullptr;
static uint8_t* g_cheap_dev = nullptr;
static size_t g_cheap_n = 0;
void route_cheap_alloc(size_t n) {
    if (g_cheap_host != nullptr || n == 0) return;
    if (cudaHostAlloc((void**) &g_cheap_host, n, cudaHostAllocMapped) != cudaSuccess) { cudaGetLastError(); g_cheap_host = nullptr; return; }
    if (cudaHostGetDevicePointer((void**) &g_cheap_dev, g_cheap_host, 0) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(g_cheap_host);
        g_cheap_host = nullptr;
        g_cheap_dev = nullptr;
        return;
    }
    for (size_t i = 0; i < n; ++i) g_cheap_host[i] = 0;   // not zeroed by cudaHostAlloc: every expert starts outside the RAM tier
    g_cheap_n = n;
}
uint8_t* route_cheap_host() { return g_cheap_host; }

// STRATA_LA_STANDIN_READ: the landed table (see g_landed_dev).  Allocated once, before any graph capture, when the stand-in read-ahead can run.
static uint8_t* g_landed_host = nullptr;
static size_t g_landed_n = 0;
void route_landed_alloc(size_t n) {
    if (g_landed_host != nullptr || n == 0) return;
    uint8_t* h = nullptr;
    uint8_t* d = nullptr;
    if (cudaHostAlloc((void**) &h, n, cudaHostAllocMapped) != cudaSuccess) { cudaGetLastError(); return; }
    if (cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess || cudaMemcpyToSymbol(g_landed_dev, &d, sizeof d) != cudaSuccess) {
        cudaGetLastError();
        cudaFreeHost(h);
        return;
    }
    for (size_t i = 0; i < n; ++i) h[i] = 0;   // not zeroed by cudaHostAlloc: nothing has landed yet
    g_landed_host = h;
    g_landed_n = n;
}
uint8_t* route_landed_host() { return g_landed_host; }
size_t route_landed_size() { return g_landed_n; }
unsigned long long route_landed_kept_take() {
    if (g_landed_host == nullptr) return 0;
    unsigned long long v = 0;
    if (cudaMemcpyFromSymbol(&v, g_landed_kept, sizeof v) != cudaSuccess) { cudaGetLastError(); return 0; }
    const unsigned long long zero = 0;
    cudaMemcpyToSymbol(g_landed_kept, &zero, sizeof zero);
    return v;
}
const uint8_t* route_cheap_layer(int64_t layer, int64_t n_expert) {
    if (g_cheap_dev == nullptr || layer < 0 || n_expert <= 0 || (size_t) (layer + 1) * (size_t) n_expert > g_cheap_n) return nullptr;
    return g_cheap_dev + (size_t) (layer * n_expert);
}
static float* g_repl = nullptr;
static size_t g_repl_n = 0;
void route_repl_alloc(size_t n) {
    if (g_repl != nullptr || n == 0) return;
    if (cudaMalloc((void**) &g_repl, n * sizeof(float)) != cudaSuccess) { g_repl = nullptr; return; }
    cudaMemset(g_repl, 0, n * sizeof(float));
    g_repl_n = n;
    note_scratch_dev();
}
float* route_repl_layer(int64_t layer, int64_t n_expert) { return g_repl && scratch_here() ? g_repl + (size_t) (layer * n_expert) : nullptr; }
bool route_repl_active() { return g_repl != nullptr; }
void route_repl_drain(float* usage2, size_t n) {
    if (g_repl == nullptr || usage2 == nullptr || n < g_repl_n) return;
    std::vector<float> h(g_repl_n);
    if (cudaMemcpy(h.data(), g_repl, g_repl_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    cudaMemset(g_repl, 0, g_repl_n * sizeof(float));
    for (size_t i = 0; i < g_repl_n; ++i) usage2[i] += h[i];
}
void route_detail_alloc() {
    if (g_detail != nullptr) return;
    if (cudaMalloc((void**) &g_detail, kRouteDetailEntries * sizeof(unsigned long long)) != cudaSuccess) { g_detail = nullptr; return; }
    cudaMemset(g_detail, 0, kRouteDetailEntries * sizeof(unsigned long long));
    note_scratch_dev();
}
void route_detail_read(unsigned long long* out16) {
    if (g_detail == nullptr) { for (int i = 0; i < kRouteDetailEntries; ++i) out16[i] = 0; return; }
    cudaMemcpy(out16, g_detail, kRouteDetailEntries * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
}

// ---- STRATA_ROUTE_WEIGHT_STATS (measurement): the router's own weights per rank, read right after the router writes them (before any
// mask, prior or stand-in).  One block of 32 threads per token row; the ranks are strided over the lanes, so any k works.  The buffer layout
// is the header's; a weight outside [0, 1] (or NaN) counts as its nearest end (0 for NaN).
static unsigned long long* g_wstat = nullptr;
static size_t g_wstat_n = 0;
static int g_wstat_k = 0;
__global__ void route_wstat_k(const float* __restrict__ w, int k, unsigned long long* __restrict__ st) {
    const int t = (int) blockIdx.x;
    if (threadIdx.x == 0) atomicAdd(st, 1ull);
    for (int r = (int) threadIdx.x; r < k; r += (int) blockDim.x) {
        float v = w[(size_t) t * (size_t) k + (size_t) r];
        v = v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f;
        atomicAdd(st + 1 + r, (unsigned long long) ((double) v * kRouteWeightFixed));
        const int b = min((int) (v * (float) kRouteWeightBins), kRouteWeightBins - 1);
        atomicAdd(st + 1 + k + (size_t) r * kRouteWeightBins + b, 1ull);
    }
}
void route_weight_stats_alloc(int k) {
    if (g_wstat != nullptr || k <= 0) return;
    const size_t n = 1 + (size_t) k + (size_t) k * kRouteWeightBins;
    if (cudaMalloc((void**) &g_wstat, n * sizeof(unsigned long long)) != cudaSuccess) { g_wstat = nullptr; return; }
    cudaMemset(g_wstat, 0, n * sizeof(unsigned long long));
    g_wstat_n = n;
    g_wstat_k = k;
    note_scratch_dev();
}
size_t route_weight_stats_size() { return g_wstat != nullptr && scratch_here() ? g_wstat_n : 0; }
void route_weight_stats_record(const float* w, int n_tok, int k, void* stream) {
    if (g_wstat == nullptr || k != g_wstat_k || n_tok < 1 || w == nullptr || !scratch_here()) return;
    route_wstat_k<<<(unsigned) n_tok, 32, 0, static_cast<cudaStream_t>(stream)>>>(w, k, g_wstat);
}
bool route_weight_stats_take(unsigned long long* out, size_t n) {
    if (g_wstat == nullptr || out == nullptr || n != g_wstat_n || !scratch_here()) return false;
    if (cudaMemcpy(out, g_wstat, n * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    cudaMemset(g_wstat, 0, n * sizeof(unsigned long long));
    return true;
}

// ---- the router's wanted-expert counter (step 3 of SPEC.md 13.20): n_layers * n_expert floats on the device, filled by
// route_resident_k, drained into the host usage table before each swap round.
static float* g_want = nullptr;
static size_t g_want_n = 0;
void route_want_alloc(size_t n) {
    if (g_want != nullptr || n == 0) return;
    if (cudaMalloc((void**) &g_want, n * sizeof(float)) != cudaSuccess) { g_want = nullptr; return; }
    cudaMemset(g_want, 0, n * sizeof(float));
    g_want_n = n;
    note_scratch_dev();
}
float* route_want_layer(int64_t layer, int64_t n_expert) { return g_want && scratch_here() ? g_want + (size_t) (layer * n_expert) : nullptr; }
static bool g_want_swaps = true;
static double* g_want_rec = nullptr;
bool route_want_active() { return g_want != nullptr && g_want_swaps; }
void route_want_swaps(bool on) { g_want_swaps = on; }
void route_want_record(double* dst, size_t n) { g_want_rec = dst != nullptr && n >= g_want_n ? dst : nullptr; }
// A pick counted between the copy and the clear is lost: the counts are approximate by nature.
void route_want_drain(float* usage, size_t n) {
    if (g_want == nullptr || usage == nullptr || n < g_want_n) return;
    std::vector<float> h(g_want_n);
    if (cudaMemcpy(h.data(), g_want, g_want_n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    cudaMemset(g_want, 0, g_want_n * sizeof(float));
    if (g_want_swaps)
        for (size_t i = 0; i < g_want_n; ++i) usage[i] += h[i];
    if (g_want_rec != nullptr)
        for (size_t i = 0; i < g_want_n; ++i) g_want_rec[i] += (double) h[i];
}
// ---- SPEC 13.40 (T5): the router's original top-10 per window row and layer ([layer][8 rows][10]), for counting only the rows whose input
// token was kept.  The kernel writes it every window (rows beyond the window keep older values: the host reads only the kept rows).
static int32_t* g_rows = nullptr;
static int64_t g_rows_layers = 0;
static bool g_rows_count = false;   // the record also feeds the swap round (STRATA_COUNT_KEPT); else it is only read (STRATA_PICK_TRACE)
// The record's picks per row: the model's top-k. The writer (route_resident_warp) stores row t at t * K + r of its layer's slice, so a layer
// is [8 rows][k] and every reader takes the stride from here (set at route_rows_alloc from the model's k).
static int g_rows_k = 0;
int route_rows_k() { return g_rows_k; }
static size_t route_rows_stride() { return (size_t) 8 * (size_t) g_rows_k; }
void route_rows_set_counting() { g_rows_count = true; }
bool route_rows_counting() { return g_rows != nullptr && g_rows_count; }
// The record of the last window ([layer][8 rows][10]), copied on a stream of its own: the window that wrote it has finished.
bool route_rows_read(int32_t* out, int64_t n_layers) {
    static cudaStream_t st = nullptr;
    if (g_rows == nullptr || out == nullptr || n_layers > g_rows_layers) return false;
    if (st == nullptr && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) { st = nullptr; return false; }
    return cudaMemcpyAsync(out, g_rows, (size_t) n_layers * route_rows_stride() * sizeof(int32_t), cudaMemcpyDeviceToHost, st) == cudaSuccess &&
           cudaStreamSynchronize(st) == cudaSuccess;
}
void route_rows_alloc(int64_t n_layers, int k) {
    if (g_rows != nullptr || n_layers <= 0 || k < 1 || k > 32) return;
    if (cudaMalloc((void**) &g_rows, (size_t) n_layers * 8 * (size_t) k * sizeof(int32_t)) != cudaSuccess) { g_rows = nullptr; return; }
    cudaMemset(g_rows, 0xff, (size_t) n_layers * 8 * (size_t) k * sizeof(int32_t));   // -1 everywhere
    g_rows_layers = n_layers;
    g_rows_k = k;
    note_scratch_dev();
}
int32_t* route_rows_layer(int64_t layer) { return g_rows && scratch_here() ? g_rows + (size_t) layer * route_rows_stride() : nullptr; }
bool route_rows_active() { return g_rows != nullptr; }
void route_rows_apply(int kept, float* usage, int64_t n_layers, int64_t n_expert) {
    if (g_rows == nullptr || usage == nullptr || kept < 1 || n_layers > g_rows_layers) return;
    if (kept > 8) kept = 8;
    std::vector<int32_t> h((size_t) n_layers * route_rows_stride());
    if (cudaMemcpy(h.data(), g_rows, h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return;
    for (int64_t l = 0; l < n_layers; ++l)
        for (int t = 0; t < kept; ++t)
            for (int r = 0; r < g_rows_k; ++r) {
                const int32_t e = h[(size_t) l * route_rows_stride() + (size_t) t * (size_t) g_rows_k + (size_t) r];
                if (e >= 0 && e < n_expert) usage[(size_t) (l * n_expert + e)] += (g_cfg_host == nullptr || r < g_cfg_host->lo) ? 1.0f : g_cfg_host->want_lo;
            }
}
// STRATA_LA_LEARN=1 (opt-in): the look-ahead's learned correction.  For each source layer s and dist d (kLaDist) the read-ahead's guess
// of layer s+d's experts is that layer's router applied to x_s (the plain router; STRATA_LA_MODEL: its published matrix for d=1)
// plus a learned low-rank correction B (A x_s).  Four slots per (s,d): slot 0 is the plain router, slots 1-3 corrections of rank
// 4, 8 and 16, all trained on the same inputs and labels (AdamW; centred MSE on the true top 32 plus a hinge below their 32nd logit).
// Within a window: the forward (the slots' logits) runs in lookahead_node on cs, where the look-ahead already runs; each layer's
// router logits (the label of the sources behind it) are copied into a per-window buffer on cs.  The training is ONE batch per window,
// on a side stream (la_learn_post_launch): rank, score, prep, grad, the B and A updates, the window's decision (leader, freeze, reset)
// and the resets, one launch per kernel type over every (source, dist, slot).  The batch waits for the window's graph (an event recorded
// after its launch); the next window's launch waits for the batch's done event (la_learn_pre_launch, on the host side of the launch);
// the window's own completion never waits for the batch.  A frozen (layer, dist) trains its leader every 4th window and no other slot.
// Everything the graph and the batch use is device memory (leader, live flags, counters, tick), so nothing per window is baked.
constexpr int kLaSlots = 4;
constexpr int kLaRows = 28;      // the window's projection rows: slot 1 rows 0-3, slot 2 rows 4-11, slot 3 rows 12-27
// The expert count is per instance (LaLearn::NE, the route config's ne) and the kernels take it as a runtime `ne` in LaBatch / LaFwdArgs,
// or as the template NE where a shared array or a block size needs it (la_b_rank_k, la_b_grad_k; with_la_ne).
// kLaTop: the centred block of the loss (the true top-N experts, rank 0 .. kLaTop-1) and the rank the thr reads.  It is a loss knob, not a
// function of the shape: the same 32 for every (ne, k) the learner runs (chosen on Qwen3.8, 512 x 10).  kLaRmax: the widest slot (rank 16),
// the width of the grad's per-rank partial sums.
constexpr int kLaTop = 32;
constexpr int kLaRmax = 16;
// STRATA_LA_EXACT_W's default (the weight of a true pick below the stand-in floor in the loss): a loss knob that does not depend on the
// shape.  4 was chosen on Qwen3.8 (512 x 10) and is not re-tuned for other models.
constexpr float kLaExactWDefault = 4.0f;
constexpr int kLaTok = 8;
// the look-ahead's distances: the one table.  A distance is one entry here and needs its route_pred_slot (native_router.hpp: 1, 2, 4
// are slots 0, 1, 2 of the table); the (s,d) lists below grow with kLaNd.  Everything below takes its count from here.
constexpr int kLaDist[] = {1, 2, 4};
constexpr int kLaNd = (int) (sizeof kLaDist / sizeof kLaDist[0]);
constexpr int kLaNSlots = kLaSlots - 1;   // the trained slots per (s,d): ranks 4, 8, 16
constexpr int kLaKernels = 8;             // the batch's kernels, in launch order: rank, score, prep, grad, upd_b, upd_a, decide, reinit
constexpr int kLaCnt = 18;       // counters per (s,d): [0] picks since change, [1] picks in the recent 500, [2] picks all,
                                 // [3+c] hits since change, [7+c] hits recent, [11+c] hits all, [15] changes, [16] resets,
                                 // [17] recent blocks in a row where the plain router beat the leader
constexpr int kLaMinPicks = 200, kLaFreezePicks = 2000, kLaRecPicks = 500;
constexpr float kLaLr = 1e-3f, kLaB1 = 0.9f, kLaB2 = 0.999f, kLaEps = 1e-8f, kLaWd = 1e-3f;
// STRATA_LA_LEARN_NEXT=2 (pipelined, see la_learn_pipe_window): the training inputs (x, u, pred, lab) come in kLaIn copies; a batch reads
// one while a later window writes another (a copy is free once the batch that read it is done).  Copy kLaIn is the scratch copy: a window
// whose real copies are all still read takes its writes there, and its batch is skipped.  The published weights (A, B, lead) come in kLaPub
// slots: a window reads the latest finished batch's slot; a batch writes a slot that is neither that one nor a pending batch's slot.  One
// read slot and at most two pending ones leave a free slot among three.
constexpr int kLaIn = 3;
constexpr int kLaCopies = kLaIn + 1;   // the real input copies and the scratch copy: the device word is copy + kLaCopies * slot
constexpr int kLaPub = 3;
constexpr int kLaWords = 4;            // the pinned host ring the window words go through (a memcpy from pageable memory would sync the stream)

static int la_dist_index(int dist) {
    for (int i = 0; i < kLaNd; ++i)
        if (kLaDist[i] == dist) return i;
    return -1;
}
__host__ __device__ inline int la_rank(int c) { return c == 1 ? 4 : c == 2 ? 8 : c == 3 ? 16 : 0; }
__host__ __device__ inline int la_row_off(int c) { return c == 1 ? 0 : c == 2 ? 4 : c == 3 ? 12 : 0; }
// uniform in [-sqrt(3)e-3, sqrt(3)e-3]: standard deviation 1e-3 (the initial draws and the reset draws)
__host__ __device__ inline float la_rand_pm(unsigned long long key) {
    key ^= key >> 33; key *= 0xff51afd7ed558ccdULL; key ^= key >> 33; key *= 0xc4ceb9fe1a85ec53ULL; key ^= key >> 33;
    return (2.0f * (float) (key >> 40) * (1.0f / 16777216.0f) - 1.0f) * 1.7320508e-3f;
}
__host__ __device__ inline unsigned long long la_key(int sd, int c, long long i, unsigned long long nre) {
    return (unsigned long long) (sd * kLaSlots + c) * 0x9E3779B97F4A7C15ULL + (unsigned long long) i * 0xD1B54A32D192ED03ULL +
           nre * 0x2545F4914F6CDD1DULL + 1ULL;
}
__device__ __forceinline__ void la_adam(float& p, float& m, float& v, float g, int t) {
    m = kLaB1 * m + (1.0f - kLaB1) * g;
    v = kLaB2 * v + (1.0f - kLaB2) * g * g;
    const float c1 = 1.0f - powf(kLaB1, (float) t), c2 = 1.0f - powf(kLaB2, (float) t);
    p -= kLaLr * ((m / c1) / (sqrtf(v / c2) + kLaEps) + kLaWd * p);   // AdamW: the decay is decoupled from the gradient
}
// the sum over the block's threads, returned to all of them; sh: 32 floats
__device__ __forceinline__ float la_block_sum(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) sh[w] = v;
    __syncthreads();
    if (w == 0) {
        float s = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (threadIdx.x == 0) sh[0] = s;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();   // every thread has read sh[0] before a following call writes sh[w] (24 Oct review: a race on the second sum)
    return r;
}
__device__ __forceinline__ unsigned long long la_now() {   // the GPU's clock (ns), for the timing only
    unsigned long long now;
#if defined(STRATA_HIP_GFX906)
    now = wall_clock64() * 40ull;   // gfx906: a 25 MHz wall clock -> ns (as verify_kernels.cu)
#elif defined(__HIPCC__)
    now = wall_clock64() * 10ull;   // gfx10.3 / gfx11 / gfx12: a constant 100 MHz counter -> ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#endif
    return now;
}

// forward (per source s and dist d, in lookahead_node after the router GEMV and its bias): u = A x for the 28 rows (a block per row,
// all n tokens), then each slot's logits = plain + B u (a thread per token and expert); the leader's go to route_pred_logits
struct LaFwdArgs {
    const float* x;              // the source's MoE input, n x H
    float* xsave;                // the first dist: the window's copy of x for the training batch (else nullptr)
    float* u;                    // n x 28
    float* pred;                 // 4 x 8 x ne: the slots' logits (slot 0: the plain router)
    float* route;                // route_pred_logits: the plain logits on entry, the leader's on exit
    const float* A[kLaSlots];
    const float* B[kLaSlots];
    const int* lead;
    int n, H, ne;               // ne: the expert count (the route config's; pred, route and B are ne wide)
    const uint32_t* gate;       // STRATA_LA_SCORE_ON_TRAIN: the need word's GEMV bits (device); nullptr: always run
    int gbit;                   // this forward's dist bit in gate: 0 = no forward in this window
    // STRATA_LA_LEARN_NEXT=2: word (device) = copy + kLaCopies * slot.  The forward reads the published slot's A, B, lead (sA, sB, sL: the
    // slot strides); copy_on: the forward also writes the window's input copy (xsave, u, pred: strides sx, su, sp).  word nullptr: as before.
    const int* word;
    bool copy_on;
    size_t sA[kLaSlots], sB[kLaSlots], sL, sx, su, sp;
};
// the pipelined forward's pointers for this window: the copy and the published slot of the word (la_fwd_sel)
__device__ LaFwdArgs la_fwd_sel(LaFwdArgs a) {
    if (a.word == nullptr) return a;
    const int w = *a.word;
    const size_t c = (size_t) (w % kLaCopies), p = (size_t) (w / kLaCopies);
    for (int i = 1; i < kLaSlots; ++i) {
        a.A[i] += p * a.sA[i];
        a.B[i] += p * a.sB[i];
    }
    a.lead += p * a.sL;
    if (a.copy_on) {
        if (a.xsave != nullptr) a.xsave += c * a.sx;
        a.u += c * a.su;
        a.pred += c * a.sp;
    }
    return a;
}
__global__ void la_fwd_u_k(LaFwdArgs a) {   // grid 28, block 256
    a = la_fwd_sel(a);
    if (a.gate != nullptr && !((*a.gate >> a.gbit) & 1u)) return;   // (uniform per block)
    const int k = blockIdx.x, c = k < 4 ? 1 : (k < 12 ? 2 : 3);
    const float* row = a.A[c] + (size_t) (k - la_row_off(c)) * a.H;
    __shared__ float sh[32];
    if (a.xsave != nullptr && k == 0)
        for (int i = threadIdx.x; i < a.n * a.H; i += blockDim.x) a.xsave[i] = a.x[i];
    for (int t = 0; t < a.n; ++t) {
        float s = 0.0f;
        for (int h = threadIdx.x; h < a.H; h += blockDim.x) s += row[h] * a.x[(size_t) t * a.H + h];
        s = la_block_sum(s, sh);
        if (threadIdx.x == 0) a.u[t * kLaRows + k] = s;
    }
}
__global__ void la_fwd_pred_k(LaFwdArgs a) {   // grid ceil(n * 512 / 256), block 256
    a = la_fwd_sel(a);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n * a.ne) return;
    if (a.gate != nullptr && !((*a.gate >> a.gbit) & 1u)) return;
    const int t = i / a.ne, e = i % a.ne;
    const int lead = *a.lead;
    const float p0 = a.route[i];
    float sel = p0;
    a.pred[i] = p0;
    for (int c = 1; c < kLaSlots; ++c) {
        const int r = la_rank(c);
        const float* b = a.B[c] + (size_t) e * r;
        const float* uu = a.u + t * kLaRows + la_row_off(c);
        float v = p0;
        for (int q = 0; q < r; ++q) v += b[q] * uu[q];
        a.pred[c * kLaTok * a.ne + i] = v;
        if (lead == c) sel = v;
    }
    a.route[i] = sel;
}

// STRATA_LA_LEARN_NEXT=2: a visit's label copy into the input copy the word selects (in the window's graph, the way la_learn_label's copy is)
__global__ void la_lab_copy_k(float* lab, size_t cstr, size_t voff, const float* src, int cnt, const int* word) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cnt) return;
    lab[(size_t) (*word % kLaCopies) * cstr + voff + i] = src[i];
}

// the batch (one window, after its graph): every (source visit s, dist d, slot c) at once.  sd = s * kLaNd + dd is the (visit, dist)
// index, its target is the visit tgt[sd] (-1: none; the next schedule step at that dist), and z = sd * kLaNSlots + (c - 1) the trained set.
struct LaBatch {
    float* A[kLaSlots]; float* B[kLaSlots]; float* mA[kLaSlots]; float* vA[kLaSlots]; float* mB[kLaSlots]; float* vB[kLaSlots];
    const float* x;              // [V][8][H]: each source visit's MoE input (this window)
    const float* u;              // [Nsd][8][28]
    const float* pred;           // [Nsd][4][8][NE]: the slots' logits from the source's forward (this window)
    const float* lab;            // [V][8][NE]: each visit's router logits (this window)
    const int* res;              // [L][NE]: the card-resident flags (>= 0: resident), by physical layer
    int* rk;                     // [V][8][NE]: the true rank of each expert
    float* thr;                  // [V][8]: the true 32nd logit
    float* g;                    // [Nset][8][NE]: d loss / d logit, batch-averaged
    float* du;                   // [Nset][8][16]: g B for the set's rows
    int* act;                    // [Nset]: 1 when the set trains this window
    int* tstep;                  // [Nset]: this window's Adam step
    int* steps;                  // [Nsd][4]
    int* live;                   // [Nsd][4]
    int* lead;                   // [Nsd]
    int* frozen;                 // [Nsd]
    int* reset;                  // [Nsd]
    int* tick;                   // [Nsd]: windows seen by the (s,d)
    unsigned long long* cnt;     // [Nsd][kLaCnt]
    unsigned long long* st;      // [3]: the batch's start, the window's end (timing)
    unsigned long long* tot_ns;  // timing: the batch's time on the side stream
    unsigned long long* wait_ns; // timing: how far the batch ran past the window's end (the next window's wait bound)
    unsigned long long* nwin;    // the windows whose batch ran
    unsigned long long* rinfo;   // [Nsd][4]: the last reset's recent picks, plain hits, old leader's hits, old leader's slot
    unsigned long long* kst;     // timing: the per-kernel profile (kst: starts, kacc: sums), [kLaKernels]
    unsigned long long* kacc;
    la_cadence::State* cad;      // [Nsd]: the cadence state (SPEC-adaptive-la change 2; read and written when cad_on)
    unsigned long long* ntrain;  // the batches where some set trained (the stats line's N)
    int* gate_min;               // host-mapped: the next window with a trainer over all sets (decide's output when cad_on)
    int* gate_done;              // host-mapped: the window of the batch whose decide wrote gate_min (written after it)
    int cad_on;                  // STRATA_LA_CADENCE (default 1): the due-based leader cadence; 0 = the legacy every-4th-batch rule
    int win;                     // this batch's window index (every window counts, batched or not)
    int dist[kLaNd];
    int V, H, lo, n, Nd, Nsd, Nset, timing;
    float exact_w;               // STRATA_LA_EXACT_W: the weight of a true pick below the stand-in floor in the loss (1: as the rest)
    const uint8_t* mask;         // [L][ne]: the route mask's base (route_mask_layer(0, ne)); nullptr: no mask, or another GPU's
    int ne;                      // the expert count of every [.][ne] buffer here (the instance's NE)
    const int* pair_ok;          // [Nsd]: 1 = the (visit, dist) pair learns and scores this window (0: no target this window)
    const int* tgt;              // [Nsd]: the target visit of the pair (-1: none)
    const int* tgt_layer;        // [Nsd]: the target visit's physical layer (the residency and the mask rows)
    const int* trn;              // STRATA_LA_SCORE_ON_TRAIN: [0] 1 when this window trains (device gate); nullptr: no gate (as before)
};
// the true rank of each expert (ties by index) and the true 32nd logit: grid (n, V), a thread per expert
template <int NE>
__global__ void la_b_rank_k(LaBatch a) {
    __shared__ float s[NE];
    const int t = blockIdx.x, m = blockIdx.y, e = threadIdx.x;
    if (a.timing && t == 0 && m == 0 && e == 0) a.st[0] = la_now();
    if (a.trn != nullptr && !a.trn[0]) return;   // (uniform per block) no training window: the ranks feed only training and scoring
    const size_t row = (size_t) m * kLaTok + t;
    const float v = a.lab[row * NE + e];
    s[e] = v;
    __syncthreads();
    int c = 0;
    for (int f = 0; f < NE; ++f) c += (s[f] > v) || (s[f] == v && f < e);
    a.rk[row * NE + e] = c;
    if (c == kLaTop - 1) a.thr[row] = v;
}
// the prequential score: grid (n, Nsd, 4), a thread per expert that is a true pick below the floor and not resident; a hit when fewer
// than 2 * lo non-resident predictions of the slot are above it.  A non-live candidate is not scored.
__global__ void la_b_score_k(LaBatch a) {
    const int t = blockIdx.x, sd = blockIdx.y, c = blockIdx.z, e = threadIdx.x;
    const int m = a.tgt[sd];   // the target visit (its label rows); tl is its physical layer (its residency)
    if (m < 0) return;
    if (!a.pair_ok[sd]) return;   // no target this window: not scored
    if (a.trn != nullptr && !a.trn[0]) return;   // (uniform per block) no training window: the forward did not run, nothing is scored
    const int tl = a.tgt_layer[sd];
    if (c > 0 && !a.live[sd * kLaSlots + c]) return;
    const size_t row = (size_t) m * kLaTok + t;
    if (a.rk[row * a.ne + e] >= a.lo || a.res[(size_t) tl * a.ne + e] >= 0) return;
    const float* p = a.pred + ((size_t) sd * kLaSlots + c) * kLaTok * a.ne + (size_t) t * a.ne;
    const float pe = p[e];
    int above = 0;
    for (int f = 0; f < a.ne; ++f) above += (a.res[(size_t) tl * a.ne + f] < 0) && (p[f] > pe || (p[f] == pe && f < e));
    unsigned long long* cc = a.cnt + (size_t) sd * kLaCnt;
    if (c == 0) {
        atomicAdd(cc + 0, 1ull);
        atomicAdd(cc + 1, 1ull);
        atomicAdd(cc + 2, 1ull);
    }
    if (above < 2 * a.lo) {
        atomicAdd(cc + 3 + c, 1ull);
        atomicAdd(cc + 7 + c, 1ull);
        atomicAdd(cc + 11 + c, 1ull);
    }
}
// which sets train this window: the (s,d) has a target layer; a live candidate trains; a frozen (s,d) trains its leader only every 4th window
__global__ void la_b_prep_k(LaBatch a) {   // grid ceil(Nset / 64), block 64
    const int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= a.Nset) return;
    const int sd = z / kLaNSlots, c = z % kLaNSlots + 1;
    int ok = a.tgt[sd] >= 0 && a.live[sd * kLaSlots + c] && a.pair_ok[sd];
    if (a.trn != nullptr && !a.trn[0]) ok = 0;   // STRATA_LA_SCORE_ON_TRAIN: a window that does not train sets nothing
    if (a.frozen[sd]) {   // the frozen leader alone, in its cadence's windows (STRATA_LA_CADENCE=0: every 4th batch)
        const bool due = a.cad_on ? la_cadence::trains_at(a.cad[sd].due, a.win) : la_cadence::legacy_trains(a.tick[sd]);
        if (a.lead[sd] != c || !due) ok = 0;
    }
    a.act[z] = ok;
    if (ok) a.tstep[z] = a.steps[sd * kLaSlots + c] + 1;
}
// the gradient: block per (token, set), thread per expert.  Loss per token: the centred MSE over the true top 32 (the centre is the mean
// over those 32; its gradient is 2/32 (pc - tc)) plus the hinge mean over the other 480 (gradient 1/480 where the logit is above thr - 0.1).
// du = g B for the set's rows (before B changes).
template <int NE>
__global__ void la_b_grad_k(LaBatch a) {   // grid (n, Nset), block 512
    const int t = blockIdx.x, z = blockIdx.y, e = threadIdx.x;
    if (!a.act[z]) return;
    const int sd = z / kLaNSlots, c = z % kLaNSlots + 1, r = la_rank(c);
    const int m = a.tgt[sd], tl = a.tgt_layer[sd];
    __shared__ float sh[32];
    __shared__ float P[kLaRmax][NE];
    const size_t row = (size_t) m * kLaTok + t;
    const float p = a.pred[((size_t) sd * kLaSlots + c) * kLaTok * NE + (size_t) t * NE + e];
    const float tv = a.lab[row * NE + e];
    const bool top = a.rk[row * NE + e] < kLaTop;
    const float mP = la_block_sum(top ? p : 0.0f, sh) / (float) kLaTop;
    const float mT = la_block_sum(top ? tv : 0.0f, sh) / (float) kLaTop;
    float g = top ? (2.0f / (float) kLaTop) * ((p - mP) - (tv - mT)) : (p > a.thr[row] - 0.1f ? 1.0f / (float) (NE - kLaTop) : 0.0f);
    // STRATA_LA_EXACT_W (a.exact_w, 1: off): the true picks below the stand-in floor (ranks 0 .. lo-1, the ones a miss reads from RAM or
    // the SSD) weigh w times as much as the rest of the top 32 - the placement solver's rank weighting, in the learner's loss
    if (top && a.rk[row * NE + e] < a.lo) g *= a.exact_w;
    // STRATA_MASK=learn: an expert at level 2 (masked at every rank, never routed or read) has no weight in the loss.  tl is the TARGET
    // visit's layer (its label row is m); level 1 stays in the loss (exact below its rank lo-1)
    if (a.mask != nullptr && a.mask[(size_t) tl * NE + e] == 2) g = 0.0f;
    g /= (float) a.n;
    a.g[((size_t) z * kLaTok + t) * NE + e] = g;
    for (int k = 0; k < r; ++k) P[k][e] = g * a.B[c][(size_t) sd * NE * r + e * r + k];
    __syncthreads();
    // the rank sums: warp w takes ranks w, w + (NE / 32), ...  (for NE 512 that is the one rank w; fewer warps would miss ranks)
    const int w = e >> 5, nw = NE >> 5;
    for (int k = w; k < r; k += nw) {
        float sum = 0.0f;
        for (int i = e & 31; i < NE; i += 32) sum += P[k][i];
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if ((e & 31) == 0) a.du[((size_t) z * kLaTok + t) * kLaRmax + k] = sum;
    }
}
__global__ void la_b_upd_b_k(LaBatch a) {   // grid (ceil(ne * kLaRmax / 256), Nset), block 256: ne x kLaRmax entries per set
    const int z = blockIdx.y;
    if (!a.act[z]) return;
    const int sd = z / kLaNSlots, c = z % kLaNSlots + 1, r = la_rank(c), off = la_row_off(c);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = idx / kLaRmax, k = idx % kLaRmax;
    if (e >= a.ne || k >= r) return;
    float g = 0.0f;
    for (int t = 0; t < a.n; ++t) g += a.g[((size_t) z * kLaTok + t) * a.ne + e] * a.u[((size_t) sd * kLaTok + t) * kLaRows + off + k];
    const size_t i = (size_t) sd * a.ne * r + (size_t) e * r + k;
    la_adam(a.B[c][i], a.mB[c][i], a.vB[c][i], g, a.tstep[z]);
}
// the A update, tiled: a thread per column h updates all r rows of the set, so each x element is read once per window (not once per row);
// du for the set sits in shared memory.  grid (ceil(H / 256), Nset), block 256.
__global__ void la_b_upd_a_k(LaBatch a) {
    const int z = blockIdx.y;
    if (!a.act[z]) return;
    const int sd = z / kLaNSlots, c = z % kLaNSlots + 1, r = la_rank(c);
    const int s = sd / a.Nd;
    __shared__ float du_s[kLaTok][kLaRmax];
    for (int i = threadIdx.x; i < kLaTok * kLaRmax; i += blockDim.x) du_s[i / kLaRmax][i % kLaRmax] = a.du[(size_t) z * kLaTok * kLaRmax + i];
    __syncthreads();
    const int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h < a.H) {
        float xt[kLaTok];
        for (int t = 0; t < a.n; ++t) xt[t] = a.x[((size_t) s * kLaTok + t) * a.H + h];
        for (int k = 0; k < r; ++k) {
            float g = 0.0f;
            for (int t = 0; t < a.n; ++t) g += du_s[t][k] * xt[t];
            const size_t i = ((size_t) sd * r + k) * a.H + h;
            la_adam(a.A[c][i], a.mA[c][i], a.vA[c][i], g, a.tstep[z]);
        }
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) a.steps[sd * kLaSlots + c] = a.tstep[z];
}
// the batch's per-kernel profile (STRATA_LA_LEARN_TIMING=1): kst[k] is the start of kernel k on the side stream, kacc[k] the sum of its spans
__global__ void la_b_mark_k(unsigned long long* kst, unsigned long long* kacc, int k, int end) {
    const unsigned long long now = la_now();
    if (!end) kst[k] = now;
    else kacc[k] += now - kst[k];
}

// the window's decision, one (s,d) at a time (la_b_decide_k): the leader (a candidate beats the leader by a Newcombe Wilson 90% interval
// on >= 200 picks since the last change), the freeze (2000 picks without a change), the reset (the plain router beats a leader over the
// recent 500), and (cad_on) the cadence of the frozen leader (la_cadence.hpp).  mn: the set's next training window, any: a set trained
__device__ __forceinline__ void la_decide_one(const LaBatch& a, int sd, int w, int& mn, int& any) {
    unsigned long long* c = a.cnt + (size_t) sd * kLaCnt;
    a.reset[sd] = 0;
    if (!a.pair_ok[sd]) return;   // no target this window: no leader, cadence or gate change
    a.tick[sd] += 1;
    const bool was_frozen = a.frozen[sd] != 0;
    int L = a.lead[sd];
    const bool tgt = a.tgt[sd] >= 0;
    bool trained_leader = false;
    if (a.cad_on) {
        // what this window's training trains, from the state before this window's decision (the training kernels may be skipped
        // when nothing is due, so the act flags cannot be read): the same test as la_b_prep_k
        if (!was_frozen) {
            for (int k = 1; k < kLaSlots; ++k) any |= (tgt && a.live[sd * kLaSlots + k] != 0);
        } else {
            trained_leader = L != 0 && tgt && a.live[sd * kLaSlots + L] != 0 && la_cadence::trains_at(a.cad[sd].due, w);
            any |= trained_leader;
        }
    } else {
        for (int k = 0; k < kLaNSlots; ++k) any |= a.act[(size_t) sd * kLaNSlots + k] != 0;
        trained_leader = L != 0 && a.act[(size_t) sd * kLaNSlots + L - 1] != 0;
    }
    const float nS = (float) c[0];
    if (!a.frozen[sd] && nS >= kLaMinPicks) {
        int best = -1;
        float bestp = -1.0f;
        const float pL = (float) c[3 + L] / nS;
        for (int k = 0; k < kLaSlots; ++k) {
            if (k == L) continue;
            const float p = (float) c[3 + k] / nS;
            if (p > bestp && la_cadence::diff_lo(p, nS, pL, nS) > 0.0f) { best = k; bestp = p; }
        }
        if (best >= 0) {
            L = best;
            a.lead[sd] = L;
            c[15] += 1;
            c[0] = 0;
            for (int k = 0; k < kLaSlots; ++k) c[3 + k] = 0;
            for (int k = 1; k < kLaSlots; ++k) a.live[sd * kLaSlots + k] = 1;
        }
    }
    if (!a.frozen[sd] && c[0] >= kLaFreezePicks) {   // 2000 picks without a change: the non-leader candidates stop training
        a.frozen[sd] = 1;
        for (int k = 1; k < kLaSlots; ++k)
            if (k != L) a.live[sd * kLaSlots + k] = 0;
    }
    const float nR = (float) c[1];
    if (L != 0 && nR >= kLaRecPicks) {   // the plain router beats the leader over the recent picks: back to the plain router
        const float p0 = (float) c[7] / nR, pL = (float) c[7 + L] / nR;
        // two failing blocks in a row (25 Oct): one 90% test per 500 picks over 144 (layer, head) pairs fired ~1 in 20 by chance -
        // 35 resets in a 62K-token run while the leaders kept winning - each one throwing a good correction away
        c[17] = la_cadence::diff_lo(p0, nR, pL, nR) > 0.0f ? c[17] + 1 : 0;
        if (c[17] >= 2) {
            c[17] = 0;
            a.lead[sd] = 0;
            a.frozen[sd] = 0;
            a.reset[sd] = 1;
            c[16] += 1;
            // why it fired (the host logs the last one): the recent picks, the plain router's and the old leader's hits, the old leader's slot
            a.rinfo[sd * kLaSlots + 0] = (unsigned long long) nR;
            a.rinfo[sd * kLaSlots + 1] = c[7];
            a.rinfo[sd * kLaSlots + 2] = c[7 + L];
            a.rinfo[sd * kLaSlots + 3] = (unsigned long long) L;
            c[0] = 0;
            for (int k = 0; k < kLaSlots; ++k) c[3 + k] = 0;
            for (int k = 1; k < kLaSlots; ++k) {
                a.live[sd * kLaSlots + k] = 1;
                a.steps[sd * kLaSlots + k] = 0;
            }
        }
    }
    if (a.cad_on) {   // the cadence reads the recent block before its reset below
        la_cadence::State& st = a.cad[sd];
        if (!a.frozen[sd]) {
            la_cadence::set_live(st, w);
        } else if (!was_frozen) {
            la_cadence::set_frozen(st, w, c[0]);
            if (L == 0) st.due = la_cadence::kNever;   // a plain leader while frozen: no set trains
        } else if (L != 0) {
            la_cadence::after_window(st, w, trained_leader, c[0], c[3 + L], c[1], c[7 + L]);
        }
        const int next = !tgt ? la_cadence::kNever : (a.frozen[sd] ? st.due : w + 1);
        mn = min(mn, next);
    }
    if (nR >= kLaRecPicks) {
        c[1] = 0;
        for (int k = 0; k < kLaSlots; ++k) c[7 + k] = 0;
    }
}
// one block of 256 threads: every (s,d) in turn per thread, then the block's reductions: the next training window over all sets (the
// host's gate, written after it: the fence orders the two words for the host) and whether any set trained (the stats line's N)
__global__ void la_b_decide_k(LaBatch a) {
    __shared__ int s_min[256];
    __shared__ int s_any[256];
    if (threadIdx.x == 0) atomicAdd(a.nwin, 1ull);
    int mn = la_cadence::kNever, any = 0;
    for (int sd = threadIdx.x; sd < a.Nsd; sd += blockDim.x) la_decide_one(a, sd, a.win, mn, any);
    s_min[threadIdx.x] = mn;
    s_any[threadIdx.x] = any;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int) threadIdx.x < o) {
            s_min[threadIdx.x] = min(s_min[threadIdx.x], s_min[threadIdx.x + o]);
            s_any[threadIdx.x] |= s_any[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (s_any[0]) atomicAdd(a.ntrain, 1ull);
        if (a.cad_on) {
            *a.gate_min = s_min[0];
            __threadfence_system();
            *a.gate_done = a.win;
        }
    }
}
__global__ void la_b_reinit_k(LaBatch a) {   // grid (160, Nsd), block 256: a reset slot starts fresh (A random, B and moments zero)
    const int sd = blockIdx.y;
    if (!a.reset[sd]) return;
    const unsigned long long nre = a.cnt[(size_t) sd * kLaCnt + 16];
    const int stride = gridDim.x * blockDim.x;
    for (int c = 1; c < kLaSlots; ++c) {
        const int r = la_rank(c);
        const size_t oa = (size_t) sd * r * a.H, ob = (size_t) sd * a.ne * r;
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < r * a.H; i += stride) {
            a.A[c][oa + i] = la_rand_pm(la_key(sd, c, i, nre));
            a.mA[c][oa + i] = 0.0f;
            a.vA[c][oa + i] = 0.0f;
        }
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < a.ne * r; i += stride) {
            a.B[c][ob + i] = 0.0f;
            a.mB[c][ob + i] = 0.0f;
            a.vB[c][ob + i] = 0.0f;
        }
    }
}
// timing (STRATA_LA_LEARN_TIMING=1): the window's end stamp (on cs, after the last layer) and the batch's end (one thread, the last kernel)
__global__ void la_b_wend_k(unsigned long long* st) { st[1] = la_now(); }
__global__ void la_b_end_k(LaBatch a) {
    const unsigned long long now = la_now();
    a.tot_ns[0] += now - a.st[0];
    if (now > a.st[1]) a.wait_ns[0] += now - a.st[1];
}

struct LaLearn {
    int L = 0, V = 0, H = 0, lo = 6, Nd = kLaNd, Nsd = 0, Nset = 0;   // L physical layers, V visits (V == L without a loop)
    int NE = 0, K = 0;           // the experts and top-k of the route config this instance runs (la_learn_shape_ok; every [.][NE] buffer)
    int dist[kLaNd] = {};        // the instance's distances (kLaDist for the main learner; {1} for the drafter's)
    bool timing = false;
    bool pending = false;        // a batch was launched and its done event is not yet waited on by a launch
    cudaStream_t side = nullptr; // the batch's stream (non-blocking): never the stream the host waits on at a window's end
    cudaEvent_t ev_end = nullptr, ev_done = nullptr;
    float* A[kLaSlots] = {};     // slot c: [Nsd][r_c][H]
    float* B[kLaSlots] = {};     // slot c: [Nsd][NE][r_c]
    float* mA[kLaSlots] = {};
    float* vA[kLaSlots] = {};
    float* mB[kLaSlots] = {};
    float* vB[kLaSlots] = {};
    float* x = nullptr;          // [V][8][H]: each visit's input
    float* u = nullptr;          // [Nsd][8][28]
    float* pred = nullptr;       // [Nsd][4][8][NE]
    float* lab = nullptr;        // [V][8][NE]: each visit's label
    int* rk = nullptr;           // [V][8][NE]
    float* thr = nullptr;        // [V][8]
    float* g = nullptr;          // [Nset][8][NE]
    float* du = nullptr;         // [Nset][8][kLaRmax]
    int* act = nullptr;          // [Nset]
    int* tstep = nullptr;        // [Nset]
    int* steps = nullptr;        // [Nsd][4]
    int* tick = nullptr;         // [Nsd]
    int* live = nullptr;         // [Nsd][4]
    int* lead = nullptr;         // [Nsd]
    int* frozen = nullptr;       // [Nsd]
    int* reset = nullptr;        // [Nsd]
    int* pair_ok = nullptr;      // [Nsd]: 1 = the pair is learned this window (la_learn_set_pairs; without a loop every pair is 1)
    int* tgt = nullptr;          // [Nsd]: the pair's target visit (-1: none)
    int* tgt_layer = nullptr;    // [Nsd]: the target visit's physical layer
    std::vector<int> vis_layer, vis_pass;   // host: each visit's physical layer and pass (-1: unknown, the learner has no schedule)
    std::vector<int> tgt_h;                 // host: tgt
    float* u_scr = nullptr;      // [kLaTok][kLaRows]: one pair's projections for a forward that does not train (la_learn_forward_scratch_at)
    float* pred_scr = nullptr;   // [kLaSlots][kLaTok][NE]: the same, the slots' logits
    unsigned long long* cnt = nullptr;   // [Nsd][kLaCnt]
    unsigned long long* st = nullptr;    // [3]
    unsigned long long* tot_ns = nullptr;
    unsigned long long* wait_ns = nullptr;
    unsigned long long* nwin = nullptr;
    unsigned long long* rinfo = nullptr;   // [Nsd][4]: the last reset's facts (LaBatch::rinfo)
    unsigned long long* kst = nullptr;     // [kLaKernels]: the per-kernel profile (timing)
    unsigned long long* kacc = nullptr;    // [kLaKernels]
    la_cadence::State* cad = nullptr;      // [Nsd]: the cadence state (device)
    unsigned long long* ntrain = nullptr;  // the batches where some set trained (device)
    int* gate_min_h = nullptr;             // host-mapped [2]: [0] the next window with a trainer (decide), [1] the window of that decide
    int* gate_min_d = nullptr;             // the device view of gate_min_h (its words: [0] gate_min, [1] gate_done)
    int win = 0;                           // windows seen (batched or skipped): the index of the next window
    int last_launch = -1;                  // the window of the last batch launched (-1: none)
    bool cad_on = true;                    // STRATA_LA_CADENCE (default on): the due-based cadence and the batch gate; 0 = as before
    bool sot = false;                      // STRATA_LA_SCORE_ON_TRAIN (default off): the forward, the learned GEMV and the scoring run only in training windows
    int* trn = nullptr;                    // sot: [1] this window's train flag (device), written by la_fwd_gate_k before the window's graph
    unsigned long long* fwd_cnt = nullptr; // sot: [0] windows gated, [1] training windows, [2] windows where a forward ran (device)
    unsigned long long skipped = 0;        // windows whose batch was not launched (no set trained in them)
    unsigned long long stopped = 0;        // windows the per-window pass choice stopped early (verify.cpp seg_*): they ran only some visits, so their batch is not launched and they are not in `win`
    // host: the real main-stream waits (the batch not done when a window's launch came): windows that found it pending, and the timed ones
    unsigned long long win_pending = 0, win_waited = 0;
    double wait_ms_total = 0.0;   // the timed waits so far (ms)
    unsigned long long train_host_ns = 0;   // timing (STRATA_LA_LEARN_TIMING / STRATA_LA_TIMING): the host's time enqueuing the training kernels, summed
    std::vector<std::pair<cudaEvent_t, cudaEvent_t>> wait_ev;   // timing: before/after the wait on cs, read at the request's end
    std::vector<unsigned long long> resets_seen;                  // host: per (s,d), the resets already logged
    std::vector<char> logged;    // host: the (s,d) whose chosen r was logged
    size_t bytes = 0;
    // STRATA_LA_LEARN_NEXT=2 (pipelined; the main learner only, not with STRATA_LA_SCORE_ON_TRAIN): the window reads the published weights
    // (PA, PB, PL: kLaPub slots) and the batch writes the working ones and publishes them at its end; the training inputs are kLaCopies
    // copies (cstr_* elements each).  See la_learn_pipe_window.
    bool pipe = false;
    float* PA[kLaSlots] = {};    // slot c: [kLaPub][Nsd][r_c][H]
    float* PB[kLaSlots] = {};    // slot c: [kLaPub][Nsd][NE][r_c]
    int* PL = nullptr;           // [kLaPub][Nsd]
    size_t pA_str[kLaSlots] = {}, pB_str[kLaSlots] = {};   // one published slot's size of A and B per slot c (elements)
    size_t pL_str = 0;
    size_t cstr_x = 0, cstr_u = 0, cstr_p = 0, cstr_l = 0; // one input copy's size of x, u, pred, lab (elements)
    int* dw = nullptr;           // device: the window's word, copy + kLaCopies * slot (written on cs before the window's graph)
    int* wh = nullptr;           // pinned host ring [kLaWords] of the words; ev_wh: each entry's copy (read on cs) is done
    cudaEvent_t ev_wh[kLaWords] = {};
    int wh_i = 0;
    cudaEvent_t ev_in[kLaCopies] = {}, ev_pub[kLaPub] = {};   // recorded after a batch: its input copy is read, its slot is written
    bool in_pend[kLaCopies] = {}, pub_pend[kLaPub] = {};      // host: a pending batch reads the copy / writes the slot
    long long pub_w[kLaPub] = {};   // host: the batch index a slot holds (its batch's window)
    int wcopy = 0, wscratch = 0;    // host: the current learning window's input copy (wscratch: it is the scratch copy: no batch)
    int pub_L = 0;                  // host: the published slot a window reads (the latest finished batch's)
    long long pub_Lw = -1;         // host: that batch's window (-1: the initial weights)
    unsigned long long pipe_busy = 0;   // learning windows whose batch was skipped (scratch copy, or no free published slot)
    unsigned long long pipe_wins = 0;   // learning windows of the pipelined learner
    double stale_sum = 0.0;             // host: the sum over those windows of (window - pub_Lw): the windows between the weights read and the window
};
static LaLearn* g_la = nullptr;

// The expert counts the learner's kernels have instances for (la_b_rank_k, la_b_grad_k are templates on NE).  The route config's (ne, k)
// must also be one native_router_topk_supported runs.  Any other shape is refused at allocation with a message (no silent misread).
static bool la_ne_compiled(int ne) { return ne == 512 || ne == 256; }
template <class F>
static void with_la_ne(int ne, F&& f) {
    if (ne == 512) f(std::integral_constant<int, 512>{});
    else if (ne == 256) f(std::integral_constant<int, 256>{});
    else throw std::invalid_argument("the look-ahead learner has no instance for " + std::to_string(ne) + " experts (compiled: 512, 256)");
}
static bool la_cfg_shape_ok() {
    return g_cfg_shape_set && la_ne_compiled(g_cfg_host->ne) && native_router_topk_supported(g_cfg_host->ne, g_cfg_host->k);
}
// the model's identity (the session fingerprint, serve's session_identity): every LAL1 file carries it and a file of another model is refused
static uint64_t g_la_fp = 0;
// Set once early (generate.cpp, before the predictor loads) and again at the learner's open: the same value is a no-op; a different
// one is said loudly, since the LAL1 and LAM2 files of the old identity would no longer match.
void la_learn_set_model(uint64_t fp) {
    if (g_la_fp != 0 && g_la_fp != fp)
        std::fprintf(stderr, "strata: the model identity changed (%016llx -> %016llx): the predictor and learner files are keyed to the new one\n",
                     (unsigned long long) g_la_fp, (unsigned long long) fp);
    g_la_fp = fp;
}
uint64_t la_learn_model() { return g_la_fp; }
bool la_learn_shape_ok(int64_t ne, int64_t k) { return g_la != nullptr && g_la->NE == ne && g_la->K == k; }

// STRATA_LA_LEARN_NEXT=2: the working weights (A, B, lead) copied into every published slot, synchronously (at the start, and after a load
// when no batch is pending).  The slots hold the batch of window w (-1: the initial weights), which the next window reads.
static void la_pipe_publish_all(LaLearn& s, long long w) {
    for (int p = 0; p < kLaPub; ++p) {
        for (int c = 1; c < kLaSlots; ++c) {
            cudaMemcpy(s.PA[c] + (size_t) p * s.pA_str[c], s.A[c], s.pA_str[c] * sizeof(float), cudaMemcpyDeviceToDevice);
            cudaMemcpy(s.PB[c] + (size_t) p * s.pB_str[c], s.B[c], s.pB_str[c] * sizeof(float), cudaMemcpyDeviceToDevice);
        }
        cudaMemcpy(s.PL + (size_t) p * s.pL_str, s.lead, s.pL_str * sizeof(int), cudaMemcpyDeviceToDevice);
        s.pub_pend[p] = false;
        s.pub_w[p] = -1;
    }
    s.pub_L = 0;
    s.pub_w[0] = w;
    s.pub_Lw = w;
    (void) cudaGetLastError();
}

// one learner instance: L layers, V visits (0: V = L, no loop), H wide, Nd distances per visit (the caller sets the dists), lo the stand-in floor,
// ne experts and top-k (the route config's)
static LaLearn* la_new(int L, int H, int lo, int Nd, bool timing, std::string& msg, int V, int ne, int k, bool main_inst) {
    LaLearn* s = new LaLearn();
    s->L = L;
    s->V = V > 0 ? V : L;
    s->H = H;
    s->lo = lo;
    s->timing = timing;
    s->Nd = Nd;
    s->Nsd = Nd * s->V;
    s->Nset = s->Nsd * kLaNSlots;
    s->NE = ne;
    s->K = k;
    // STRATA_LA_SCORE_ON_TRAIN=1 (opt-in, default off): the learner's forward and scoring only in the windows the cadence trains
    s->sot = [] { const char* v = std::getenv("STRATA_LA_SCORE_ON_TRAIN"); return v != nullptr && std::atoi(v) != 0; }();
    // STRATA_LA_LEARN_NEXT=2 (opt-in, default off): the pipelined learner (la_learn_pipe_window).  The main instance only, and not with
    // STRATA_LA_SCORE_ON_TRAIN (its gate reads the batch's decision inside the window)
    {
        const char* nx = std::getenv("STRATA_LA_LEARN_NEXT");
        const bool want = main_inst && nx != nullptr && nx[0] == '2';
        s->pipe = want && !s->sot;
        if (want && s->sot) std::fprintf(stderr, "strata: STRATA_LA_LEARN_NEXT=2 needs STRATA_LA_SCORE_ON_TRAIN off: the learner runs as 1\n");
    }
    bool ok = true;
    auto dalloc = [&](void** p, size_t bytes) {
        *p = nullptr;
        if (!ok) return;
        if (cudaMalloc(p, bytes) != cudaSuccess) { (void) cudaGetLastError(); ok = false; return; }
        cudaMemset(*p, 0, bytes);
        s->bytes += bytes;
    };
    for (int c = 1; c < kLaSlots; ++c) {
        const size_t ra = (size_t) s->Nsd * la_rank(c) * s->H * sizeof(float), rb = (size_t) s->Nsd * s->NE * la_rank(c) * sizeof(float);
        dalloc((void**) &s->A[c], ra);
        dalloc((void**) &s->B[c], rb);
        dalloc((void**) &s->mA[c], ra);
        dalloc((void**) &s->vA[c], ra);
        dalloc((void**) &s->mB[c], rb);
        dalloc((void**) &s->vB[c], rb);
    }
    // the training inputs: one copy, or kLaCopies copies when pipelined (a copy's size is its stride)
    const size_t ncp = s->pipe ? (size_t) kLaCopies : 1;
    s->cstr_x = (size_t) s->V * kLaTok * s->H;
    s->cstr_u = (size_t) s->Nsd * kLaTok * kLaRows;
    s->cstr_p = (size_t) s->Nsd * kLaSlots * kLaTok * s->NE;
    s->cstr_l = (size_t) s->V * kLaTok * s->NE;
    dalloc((void**) &s->x, ncp * s->cstr_x * sizeof(float));
    dalloc((void**) &s->u, ncp * s->cstr_u * sizeof(float));
    dalloc((void**) &s->pred, ncp * s->cstr_p * sizeof(float));
    dalloc((void**) &s->lab, ncp * s->cstr_l * sizeof(float));
    if (s->pipe) {   // the published weights (kLaPub slots of A, B and lead) and the device word
        for (int c = 1; c < kLaSlots; ++c) {
            s->pA_str[c] = (size_t) s->Nsd * la_rank(c) * s->H;
            s->pB_str[c] = (size_t) s->Nsd * s->NE * la_rank(c);
            dalloc((void**) &s->PA[c], kLaPub * s->pA_str[c] * sizeof(float));
            dalloc((void**) &s->PB[c], kLaPub * s->pB_str[c] * sizeof(float));
        }
        s->pL_str = (size_t) s->Nsd;
        dalloc((void**) &s->PL, kLaPub * s->pL_str * sizeof(int));
        dalloc((void**) &s->dw, sizeof(int));
    }
    dalloc((void**) &s->rk, (size_t) s->V * kLaTok * s->NE * sizeof(int));
    dalloc((void**) &s->thr, (size_t) s->V * kLaTok * sizeof(float));
    dalloc((void**) &s->g, (size_t) s->Nset * kLaTok * s->NE * sizeof(float));
    dalloc((void**) &s->du, (size_t) s->Nset * kLaTok * kLaRmax * sizeof(float));
    dalloc((void**) &s->act, (size_t) s->Nset * sizeof(int));
    dalloc((void**) &s->tstep, (size_t) s->Nset * sizeof(int));
    dalloc((void**) &s->steps, (size_t) s->Nsd * kLaSlots * sizeof(int));
    dalloc((void**) &s->tick, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->live, (size_t) s->Nsd * kLaSlots * sizeof(int));
    dalloc((void**) &s->lead, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->frozen, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->reset, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->pair_ok, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->tgt, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->tgt_layer, (size_t) s->Nsd * sizeof(int));
    dalloc((void**) &s->u_scr, (size_t) kLaTok * kLaRows * sizeof(float));
    dalloc((void**) &s->pred_scr, (size_t) kLaSlots * kLaTok * s->NE * sizeof(float));
    dalloc((void**) &s->cnt, (size_t) s->Nsd * kLaCnt * sizeof(unsigned long long));
    if (s->sot) {   // the device train flag and the window counters (STRATA_LA_SCORE_ON_TRAIN only)
        dalloc((void**) &s->trn, sizeof(int));
        dalloc((void**) &s->fwd_cnt, 3 * sizeof(unsigned long long));
    }
    dalloc((void**) &s->st, 3 * sizeof(unsigned long long));
    dalloc((void**) &s->tot_ns, sizeof(unsigned long long));
    dalloc((void**) &s->wait_ns, sizeof(unsigned long long));
    dalloc((void**) &s->nwin, sizeof(unsigned long long));
    dalloc((void**) &s->rinfo, (size_t) s->Nsd * kLaSlots * sizeof(unsigned long long));
    dalloc((void**) &s->kst, kLaKernels * sizeof(unsigned long long));
    dalloc((void**) &s->kacc, kLaKernels * sizeof(unsigned long long));
    dalloc((void**) &s->cad, (size_t) s->Nsd * sizeof(la_cadence::State));
    dalloc((void**) &s->ntrain, sizeof(unsigned long long));
    if (ok && (cudaHostAlloc((void**) &s->gate_min_h, 2 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
               cudaHostGetDevicePointer((void**) &s->gate_min_d, s->gate_min_h, 0) != cudaSuccess)) {
        (void) cudaGetLastError();
        ok = false;
    }
    if (ok) {
        s->gate_min_h[0] = la_cadence::kNever;
        s->gate_min_h[1] = -2;   // no decide yet: the gate is not valid
    }
    {   // STRATA_LA_CADENCE=0 (opt-out): the legacy every-4th-batch rule, every window's batch launched
        static const bool cad_env = [] { const char* v = std::getenv("STRATA_LA_CADENCE"); return v == nullptr || std::atoi(v) != 0; }();
        s->cad_on = cad_env;
    }
    if (ok && (cudaStreamCreateWithFlags(&s->side, cudaStreamNonBlocking) != cudaSuccess ||
               cudaEventCreateWithFlags(&s->ev_end, cudaEventDisableTiming) != cudaSuccess ||
               cudaEventCreateWithFlags(&s->ev_done, cudaEventDisableTiming) != cudaSuccess)) {
        (void) cudaGetLastError();
        ok = false;
    }
    if (ok && s->pipe) {   // the pipelined learner's events: one per input copy and per published slot
        for (int i = 0; i < kLaCopies && ok; ++i) ok = cudaEventCreateWithFlags(&s->ev_in[i], cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; i < kLaPub && ok; ++i) ok = cudaEventCreateWithFlags(&s->ev_pub[i], cudaEventDisableTiming) == cudaSuccess;
        for (int i = 0; i < kLaWords && ok; ++i) ok = cudaEventCreateWithFlags(&s->ev_wh[i], cudaEventDisableTiming) == cudaSuccess;
        if (ok) ok = cudaHostAlloc((void**) &s->wh, kLaWords * sizeof(int), cudaHostAllocDefault) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
    }
    if (!ok) {
        msg = "no room on the GPU for it (or no stream and events)";
        for (int c = 1; c < kLaSlots; ++c) {
            cudaFree(s->A[c]); cudaFree(s->B[c]); cudaFree(s->mA[c]); cudaFree(s->vA[c]); cudaFree(s->mB[c]); cudaFree(s->vB[c]);
            cudaFree(s->PA[c]); cudaFree(s->PB[c]);
        }
        cudaFree(s->PL); cudaFree(s->dw);
        for (cudaEvent_t e : s->ev_in) if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t e : s->ev_pub) if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t e : s->ev_wh) if (e != nullptr) cudaEventDestroy(e);
        if (s->wh != nullptr) cudaFreeHost(s->wh);
        cudaFree(s->x); cudaFree(s->u); cudaFree(s->pred); cudaFree(s->lab); cudaFree(s->rk); cudaFree(s->thr); cudaFree(s->g);
        cudaFree(s->du); cudaFree(s->act); cudaFree(s->tstep); cudaFree(s->steps); cudaFree(s->tick); cudaFree(s->live);
        cudaFree(s->lead); cudaFree(s->frozen); cudaFree(s->reset); cudaFree(s->pair_ok); cudaFree(s->tgt); cudaFree(s->tgt_layer);
        cudaFree(s->u_scr); cudaFree(s->pred_scr);
        cudaFree(s->cnt); cudaFree(s->st); cudaFree(s->tot_ns);
        cudaFree(s->wait_ns); cudaFree(s->nwin); cudaFree(s->rinfo); cudaFree(s->kst); cudaFree(s->kacc);
        cudaFree(s->cad); cudaFree(s->ntrain); cudaFree(s->trn); cudaFree(s->fwd_cnt);
        if (s->gate_min_h != nullptr) cudaFreeHost(s->gate_min_h);
        if (s->side != nullptr) cudaStreamDestroy(s->side);
        if (s->ev_end != nullptr) cudaEventDestroy(s->ev_end);
        if (s->ev_done != nullptr) cudaEventDestroy(s->ev_done);
        (void) cudaGetLastError();
        delete s;
        return nullptr;
    }
    // the initial draws (the reset's function, nothing learned yet): A random, B zero; slot 0 has no parameters
    for (int c = 1; c < kLaSlots; ++c) {
        const int r = la_rank(c);
        std::vector<float> hA((size_t) s->Nsd * r * s->H);
        for (int sd = 0; sd < s->Nsd; ++sd)
            for (int i = 0; i < r * s->H; ++i) hA[(size_t) sd * r * s->H + i] = la_rand_pm(la_key(sd, c, i, 0));
        cudaMemcpy(s->A[c], hA.data(), hA.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    std::vector<int> live((size_t) s->Nsd * kLaSlots, 1);
    cudaMemcpy(s->live, live.data(), live.size() * sizeof(int), cudaMemcpyHostToDevice);
    s->logged.assign((size_t) s->Nsd, 0);
    if (s->pipe) la_pipe_publish_all(*s, -1);   // the initial weights are every slot's (no batch yet)
    char buf[160];
    if (s->V == s->L)
        std::snprintf(buf, sizeof buf, "%lld layers, %zu MiB of VRAM%s", (long long) L, s->bytes >> 20, timing ? ", timing on" : "");
    else
        std::snprintf(buf, sizeof buf, "%lld layers, %d visits, %zu MiB of VRAM%s", (long long) L, s->V, s->bytes >> 20, timing ? ", timing on" : "");
    msg = buf;
    return s;
}
// the pair tables before a schedule is given (the dists must be set): without a loop, visit v's target at dist d is visit v + d (the next layer)
// when that exists, every pair learns (as before the visits).  With more visits than layers nothing learns until la_learn_set_pairs.
static void la_default_pairs(LaLearn& s) {
    const bool identity = s.V == s.L;
    s.vis_layer.assign((size_t) s.V, -1);
    s.vis_pass.assign((size_t) s.V, -1);
    if (identity)
        for (int v = 0; v < s.V; ++v) { s.vis_layer[(size_t) v] = v; s.vis_pass[(size_t) v] = 0; }
    s.tgt_h.assign((size_t) s.Nsd, -1);
    std::vector<int> ok((size_t) s.Nsd, identity ? 1 : 0), tl((size_t) s.Nsd, 0);
    for (int sd = 0; identity && sd < s.Nsd; ++sd) {
        const int t = sd / s.Nd + s.dist[sd % s.Nd];
        if (t < s.V) s.tgt_h[(size_t) sd] = t;
        tl[(size_t) sd] = s.tgt_h[(size_t) sd] >= 0 ? s.tgt_h[(size_t) sd] : 0;
    }
    cudaMemcpy(s.pair_ok, ok.data(), ok.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.tgt, s.tgt_h.data(), s.tgt_h.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.tgt_layer, tl.data(), tl.size() * sizeof(int), cudaMemcpyHostToDevice);
}
bool la_learn_alloc(int64_t n_layers, int64_t n_embd, int lo, bool timing, std::string& msg, int64_t n_visits) {
    if (!la_cfg_shape_ok()) { msg = "the look-ahead learner needs a compiled route shape (512 x 10 or 256 x 8: route_cfg_set_experts)"; return false; }
    if (g_la != nullptr) { msg = "already on"; return true; }
    if (n_layers <= 0 || n_embd <= 0) { msg = "no layers"; return false; }
    if (n_visits != 0 && n_visits < n_layers) { msg = "fewer visits than layers"; return false; }
    note_scratch_dev();
    if (!scratch_here()) { msg = "not on the scratch GPU"; return false; }
    LaLearn* s = la_new((int) n_layers, (int) n_embd, lo, kLaNd, timing, msg, (int) n_visits, (int) g_cfg_host->ne, (int) g_cfg_host->k, true);
    if (s == nullptr) return false;
    for (int i = 0; i < kLaNd; ++i) s->dist[i] = kLaDist[i];
    la_default_pairs(*s);
    g_la = s;
    return true;
}
bool la_learn_active() { return g_la != nullptr && scratch_here(); }
// the learner's VRAM per visit (every array of it is a multiple of the visit count V, see la_new), 0 when it is not allocated: what one more
// pass of the loop costs the learner is this times the core's layers (--loop-passes auto's cap check, generate.cpp)
uint64_t la_learn_bytes_per_visit() { return g_la != nullptr && g_la->V > 0 ? (uint64_t) (g_la->bytes / (size_t) g_la->V) : 0ull; }

// STRATA_LA_LEARN_NEXT=2: the forward's word and strides (la_fwd_sel); copy: the forward also writes the window's input copy.  Not pipelined: nothing set.
static void la_fwd_fill(LaFwdArgs& a, const LaLearn& s, bool copy) {
    if (!s.pipe) return;
    a.word = s.dw;
    a.copy_on = copy;
    for (int c = 1; c < kLaSlots; ++c) {
        a.sA[c] = s.pA_str[c];
        a.sB[c] = s.pB_str[c];
    }
    a.sL = s.pL_str;
    a.sx = s.cstr_x;
    a.su = s.cstr_u;
    a.sp = s.cstr_p;
}

// the forward, on cs (in the window's graph)
void la_learn_forward(int64_t visit, int dist, const float* x, int n, void* stream) {
    la_learn_forward_at(visit, dist, x, n, stream, route_pred_logits());
}
// SPEC-router-fuse step 1: the same forward with its route scratch given (the dist's slot: route_pred_logits_at).
void la_learn_forward_at(int64_t visit, int dist, const float* x, int n, void* stream, float* route) {
    if (!la_learn_active() || n < 1 || n > kLaTok || la_dist_index(dist) < 0 || route == nullptr) return;
    LaLearn& s = *g_la;
    if (visit < 0 || visit >= s.V) return;
    const int sd = (int) visit * kLaNd + la_dist_index(dist);
    LaFwdArgs a{};
    a.x = x;
    a.xsave = dist == kLaDist[0] ? s.x + (size_t) visit * kLaTok * s.H : nullptr;   // the first distance saves the input
    a.u = s.u + (size_t) sd * kLaTok * kLaRows;
    a.pred = s.pred + (size_t) sd * kLaSlots * kLaTok * s.NE;
    a.route = route;
    a.lead = (s.pipe ? s.PL : s.lead) + sd;
    a.n = n;
    a.H = s.H;
    a.ne = s.NE;
    for (int c = 1; c < kLaSlots; ++c) {
        a.A[c] = (s.pipe ? s.PA[c] : s.A[c]) + (size_t) sd * la_rank(c) * s.H;
        a.B[c] = (s.pipe ? s.PB[c] : s.B[c]) + (size_t) sd * s.NE * la_rank(c);
    }
    la_fwd_fill(a, s, true);
    // STRATA_LA_SCORE_ON_TRAIN: the forward runs for this dist only when its GEMV bit is on (a training window, or a reader needs its picks)
    if (s.sot && g_need_dev != nullptr) {
        a.gate = g_need_dev + 1;
        a.gbit = route_pred_slot(dist);
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    la_fwd_u_k<<<kLaRows, 256, 0, cs>>>(a);
    la_fwd_pred_k<<<(n * s.NE + 255) / 256, 256, 0, cs>>>(a);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the same forward (the same leader's correction on the route) with its projections in the scratch and no input saved: the visit's own
// buffers (u, pred, x) are left as they are
void la_learn_forward_scratch_at(int64_t visit, int dist, const float* x, int n, void* stream, float* route) {
    if (!la_learn_active() || n < 1 || n > kLaTok || la_dist_index(dist) < 0 || route == nullptr) return;
    LaLearn& s = *g_la;
    if (visit < 0 || visit >= s.V) return;
    const int sd = (int) visit * kLaNd + la_dist_index(dist);
    LaFwdArgs a{};
    a.x = x;
    a.xsave = nullptr;
    a.u = s.u_scr;
    a.pred = s.pred_scr;
    a.route = route;
    a.lead = (s.pipe ? s.PL : s.lead) + sd;
    a.n = n;
    a.H = s.H;
    a.ne = s.NE;
    for (int c = 1; c < kLaSlots; ++c) {
        a.A[c] = (s.pipe ? s.PA[c] : s.A[c]) + (size_t) sd * la_rank(c) * s.H;
        a.B[c] = (s.pipe ? s.PB[c] : s.B[c]) + (size_t) sd * s.NE * la_rank(c);
    }
    la_fwd_fill(a, s, false);   // (the scratch projections are not a copy: only the published slot is read)
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    la_fwd_u_k<<<kLaRows, 256, 0, cs>>>(a);
    la_fwd_pred_k<<<(n * s.NE + 255) / 256, 256, 0, cs>>>(a);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the schedule's visits (before the first window): each visit's physical layer and pass, and per (visit, dist) index (la_learn_dist_index)
// its target visit (-1: none) and ok (1: the pair learns and scores this window).  The arrays are [n_visits * la_learn_num_dists()].
bool la_learn_set_pairs(const int* visit_layer, const int* visit_pass, const int* tgt, const int* ok, int n_visits) {
    if (!la_learn_active() || visit_layer == nullptr || visit_pass == nullptr || tgt == nullptr || ok == nullptr) return false;
    LaLearn& s = *g_la;
    if (n_visits != s.V) return false;
    const size_t n = (size_t) s.Nsd;
    std::vector<int> tl(n, 0), ts(n, -1), oks(n, 0);
    for (int v = 0; v < s.V; ++v) {
        if (visit_layer[v] < 0 || visit_layer[v] >= s.L) return false;
        s.vis_layer[(size_t) v] = visit_layer[v];
        s.vis_pass[(size_t) v] = visit_pass[v];
    }
    for (size_t sd = 0; sd < n; ++sd) {
        const int t = tgt[sd];
        if (t < -1 || t >= s.V) return false;
        ts[sd] = t;
        oks[sd] = ok[sd] != 0 && t >= 0 ? 1 : 0;
        tl[sd] = t >= 0 ? visit_layer[t] : 0;
    }
    s.tgt_h = ts;
    return cudaMemcpy(s.pair_ok, oks.data(), n * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(s.tgt, ts.data(), n * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(s.tgt_layer, tl.data(), n * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess;
}
int la_learn_num_dists() { return kLaNd; }
int la_learn_dist_index(int dist) { return la_dist_index(dist); }

// SPEC-router-fuse step 2: the label slab of layer l (rows 0..n-1 of this window), for the post-routing kernel's label copy; nullptr when off.
// (pipelined: nullptr, the label is copied by la_learn_label into the window's input copy)
float* la_learn_label_dev(int64_t visit, int n) {
    if (!la_learn_active() || n < 1 || n > kLaTok || visit < 0 || visit >= g_la->V || g_la->pipe) return nullptr;
    return g_la->lab + (size_t) visit * kLaTok * g_la->NE;
}
// the label of visit `visit` for this window (on cs, in the graph): its router logits, kept for the batch
void la_learn_label(int64_t visit, const float* tl, int n, void* stream) {
    if (!la_learn_active() || n < 1 || n > kLaTok || visit < 0 || visit >= g_la->V) return;
    LaLearn& s = *g_la;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (s.pipe) {   // the copy the window's word selects (a kernel: a memcpy's destination cannot follow the word)
        const int cnt = n * s.NE;
        la_lab_copy_k<<<(cnt + 255) / 256, 256, 0, cs>>>(s.lab, s.cstr_l, (size_t) visit * kLaTok * s.NE, tl, cnt, s.dw);
        const auto error = cudaGetLastError();
        if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
        return;
    }
    if (cudaMemcpyAsync(s.lab + (size_t) visit * kLaTok * s.NE, tl, (size_t) n * s.NE * sizeof(float), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
        const auto error = cudaGetLastError();
        throw std::runtime_error(cudaGetErrorString(error));
    }
}

// the window's end (on cs, in the graph): a stamp for the timing only
void la_learn_window_end(void* stream) {
    if (!la_learn_active() || g_la->timing == false) return;
    la_b_wend_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(g_la->st);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// before a window's graph is launched on cs: the previous window's batch must be done (its weights, its inputs)
// The real wait: the batch is pending when this window's launch comes, so the query tells whether cs will stall on it.  A window that
// finds it not done is counted, and under TIMING an event before and after the wait on cs is kept (read at the request's end).
// (pipelined: no wait at all: the window reads published weights and writes a copy no pending batch reads; see la_learn_pipe_window)
void la_learn_pre_launch(void* stream) {
    if (!la_learn_active() || !g_la->pending || g_la->pipe) return;
    LaLearn& s = *g_la;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    s.win_pending += 1;
    if (cudaEventQuery(s.ev_done) == cudaSuccess) {   // done already: the wait costs nothing
        cudaStreamWaitEvent(cs, s.ev_done, 0);
        return;
    }
    (void) cudaGetLastError();   // cudaErrorNotReady: the batch is still running
    s.win_waited += 1;
    cudaEvent_t before = nullptr, after = nullptr;
    if (s.timing && cudaEventCreate(&before) == cudaSuccess && cudaEventCreate(&after) == cudaSuccess) {
        cudaEventRecord(before, cs);
        cudaStreamWaitEvent(cs, s.ev_done, 0);
        cudaEventRecord(after, cs);
        s.wait_ev.emplace_back(before, after);
        return;
    }
    (void) cudaGetLastError();
    cudaStreamWaitEvent(cs, s.ev_done, 0);
}

// STRATA_LA_LEARN_NEXT=2 (pipelined, opt-in): a learning window's batch runs during the NEXT window, and no stream of the decode waits for it.
// The host keeps the bookkeeping, with queries only (cudaEventQuery: done or not), so a window is never held back by a batch:
//  - input copies: a learning window writes the lowest copy no pending batch reads.  When all kLaIn are read, it writes the scratch copy
//    (kLaIn) and its batch is skipped.  A batch reads its copy during the next window, which writes another copy.
//  - published weights: a window reads the slot of the latest finished batch (pub_L).  A batch writes, at its end, a slot that is neither
//    pub_L nor a pending batch's slot; when there is none, the batch is skipped.  The next window reads pub_L, never a slot being written.
//  - the window's word (copy + kLaCopies * slot) goes to the device on cs before the window's graph (one memcpy from a pinned ring: the
//    graph's kernels read it), so the captured nodes follow the host's choice.
// Staleness: the windows between the batch whose weights a window reads and the window (1 when the previous batch has finished).
static void la_pipe_refresh(LaLearn& s) {
    for (int c = 0; c < kLaIn; ++c) {
        if (!s.in_pend[c]) continue;
        if (cudaEventQuery(s.ev_in[c]) == cudaSuccess) s.in_pend[c] = false;
        else (void) cudaGetLastError();
    }
    for (int p = 0; p < kLaPub; ++p) {
        if (!s.pub_pend[p]) continue;
        if (cudaEventQuery(s.ev_pub[p]) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        s.pub_pend[p] = false;
        if (s.pub_w[p] > s.pub_Lw) {   // the batches finish in order (one side stream): the newest finished one is the latest
            s.pub_Lw = s.pub_w[p];
            s.pub_L = p;
        }
    }
}
// a learning window's copy and slot, before its graph (la_learn_before_launch, after the pre launch): the word on cs
void la_learn_pipe_window(void* stream) {
    if (!la_learn_active() || !g_la->pipe) return;
    LaLearn& s = *g_la;
    la_pipe_refresh(s);
    s.wscratch = 1;
    s.wcopy = kLaIn;
    for (int c = 0; c < kLaIn; ++c) {
        if (s.in_pend[c]) continue;
        s.wcopy = c;
        s.wscratch = 0;
        break;
    }
    s.pipe_wins += 1;
    s.stale_sum += (double) (s.win - s.pub_Lw);
    const int word = s.wcopy + kLaCopies * s.pub_L;
    const int i = s.wh_i;
    s.wh_i = (s.wh_i + 1) % kLaWords;
    if (cudaEventQuery(s.ev_wh[i]) != cudaSuccess) {   // the entry's last copy still queued (not expected): the host waits for it
        (void) cudaGetLastError();
        cudaEventSynchronize(s.ev_wh[i]);
    }
    s.wh[i] = word;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(s.dw, s.wh + i, sizeof(int), cudaMemcpyHostToDevice, cs) != cudaSuccess || cudaEventRecord(s.ev_wh[i], cs) != cudaSuccess) {
        const auto error = cudaGetLastError();
        throw std::runtime_error(cudaGetErrorString(error));
    }
}
bool la_learn_pipe() { return g_la != nullptr && g_la->pipe; }
// a learning window's batch (pipelined): after the window's graph.  The batch waits for the window's end (the side stream only); a window
// that wrote the scratch copy, or a batch with no free published slot, is skipped (pipe_busy).  The cadence reads the decision of the latest
// finished batch (gate_done == pub_Lw); until one is finished every window trains (the cadence has nothing to go on).
static void la_batch(LaLearn& s, const int* res, int n, const int* dist, int Nd, const uint8_t* mask, int win, bool train, const int* trn,
                     int copy, int pub);
static void la_pipe_post(LaLearn& s, void* stream, const int* res, int n, int w) {
    la_pipe_refresh(s);
    if (s.wscratch != 0) { s.pipe_busy += 1; return; }
    int P = -1;
    for (int p = 0; p < kLaPub && P < 0; ++p)
        if (p != s.pub_L && !s.pub_pend[p]) P = p;
    if (P < 0) { s.pipe_busy += 1; return; }
    bool train = true;
    if (s.cad_on) {
        const bool valid = *static_cast<volatile int*>(&s.gate_min_h[1]) == (int) s.pub_Lw;
        const int min_due = *static_cast<volatile int*>(&s.gate_min_h[0]);
        train = la_cadence::launch_needed(valid, min_due, w);
        if (!train) s.skipped += 1;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(s.ev_end, cs);
    cudaStreamWaitEvent(s.side, s.ev_end, 0);
    s.last_launch = w;
    s.in_pend[s.wcopy] = true;
    s.pub_pend[P] = true;
    s.pub_w[P] = w;
    la_batch(s, res, n, kLaDist, kLaNd, route_mask_layer(0, s.NE), w, train, nullptr, s.wcopy, P);
}

// STRATA_LA_SCORE_ON_TRAIN: this window's train flag, on the device, after the last batch (the pre launch waits for it): the cadence's rule
// (la_cadence::launch_needed: no batch yet, or a set is due in w).  trn[0] gates the forward, the rank, the score and the training kernels;
// the GEMV word [1] is all dists when the window trains and the picks (word [0]) otherwise.  cnt: windows gated, trained, and with a forward.
__global__ void la_fwd_gate_k(const int* gate_min, int w, int valid, uint32_t* need, int* trn, unsigned long long* cnt) {
    const int t = la_cadence::launch_needed(valid != 0, gate_min[0], w) ? 1 : 0;
    trn[0] = t;
    if (need != nullptr) need[1] = t != 0 ? ~0u : need[0];
    cnt[0] += 1ull;
    cnt[1] += (unsigned long long) t;
    cnt[2] += (t != 0 || (need != nullptr && need[0] != 0u)) ? 1ull : 0ull;
}
// before a window's graph is launched on cs (after la_learn_pre_launch and the picks' word): the device gate above for the learner's window
void la_learn_window_gate(void* stream) {
    if (!la_learn_active() || !g_la->sot) return;
    LaLearn& s = *g_la;
    la_fwd_gate_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(s.gate_min_d, s.win, s.pending ? 1 : 0, g_need_dev, s.trn, s.fwd_cnt);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
// STRATA_LA_SCORE_ON_TRAIN is on for the learner (the window's GEMV word is then set by la_learn_window_gate)
bool la_learn_score_on_train() { return g_la != nullptr && g_la->sot && scratch_here(); }
// A window the pass choice stopped before its last pass: the visits it did not run left their forward/label buffers as the last full window
// wrote them, so a batch over all visits would train on stale rows.  The window trains nothing and is not counted in `win` (the cadence's
// window index and the decide/reinit counters only advance on windows that ran every visit); it is counted here and reported.
void la_learn_stopped_window() {
    if (!la_learn_active()) return;
    g_la->stopped += 1;
}
// after a learning window's graph is launched on cs: the batch on the side stream, which waits for the window's end and records done
void la_learn_post_launch(void* stream, const int* res, int n) {
    if (!la_learn_active() || n < 1 || n > kLaTok) return;
    LaLearn& s = *g_la;
    const int w = s.win++;   // every window counts
    if (s.pipe) {   // STRATA_LA_LEARN_NEXT=2: the batch runs during the next window (la_pipe_post)
        la_pipe_post(s, stream, res, n, w);
        return;
    }
    // the batch always runs its scoring and decision (rank, score, decide, reinit: the counters and the cadence advance every window);
    // the training kernels only when a set is due (SPEC-adaptive-la change 2).  The gate: the last batch is done (its decide wrote the
    // next training window, a host-mapped word read with no CUDA call) and no set is due in w.  STRATA_LA_CADENCE=0: always trains.
    // STRATA_LA_SCORE_ON_TRAIN: the same rule is read on device (la_fwd_gate_k, before the window's graph) and gates the rank, the score
    // and the training kernels there; the host launches the batch every window (its kernels early-exit where the device says no).
    bool train = true;
    if (s.cad_on && !s.sot) {
        std::atomic_thread_fence(std::memory_order_acquire);
        const bool valid = *static_cast<volatile int*>(&s.gate_min_h[1]) == s.last_launch;
        const int min_due = *static_cast<volatile int*>(&s.gate_min_h[0]);
        train = la_cadence::launch_needed(valid, min_due, w);
        if (!train) s.skipped += 1;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaEventRecord(s.ev_end, cs);
    cudaStreamWaitEvent(s.side, s.ev_end, 0);
    s.last_launch = w;
    // the mask's base ([layers][NE]; route_mask_layer(0) is the base): nullptr when no mask is set or it lives on another GPU
    la_batch(s, res, n, kLaDist, kLaNd, route_mask_layer(0, s.NE), w, train, s.sot ? s.trn : nullptr, 0, 0);
}
// the batch of n token rows on the instance's side stream (the caller ordered it after the work it reads): the LaBatch from the instance,
// the dists (Nd of them), every kernel in launch order, and the done event.  The main learner's post launch and the drafter's batch share it.
// mask: the route mask's base for the target layers (nullptr: none; the drafter's label is its own router, not a main layer, so it passes none).
static void la_batch(LaLearn& s, const int* res, int n, const int* dist, int Nd, const uint8_t* mask, int win, bool train, const int* trn,
                     int copy, int pub) {
    LaBatch a{};
    for (int c = 1; c < kLaSlots; ++c) {
        a.A[c] = s.A[c]; a.B[c] = s.B[c]; a.mA[c] = s.mA[c]; a.vA[c] = s.vA[c]; a.mB[c] = s.mB[c]; a.vB[c] = s.vB[c];
    }
    // the training inputs of the copy this batch reads (copy 0 when not pipelined: the only copy)
    a.x = s.x + (size_t) copy * s.cstr_x; a.u = s.u + (size_t) copy * s.cstr_u; a.pred = s.pred + (size_t) copy * s.cstr_p;
    a.lab = s.lab + (size_t) copy * s.cstr_l; a.res = res;
    a.rk = s.rk; a.thr = s.thr; a.mask = mask; a.ne = s.NE; a.g = s.g; a.du = s.du; a.act = s.act; a.tstep = s.tstep;
    a.steps = s.steps; a.live = s.live; a.lead = s.lead; a.frozen = s.frozen; a.reset = s.reset; a.tick = s.tick;
    a.cnt = s.cnt; a.st = s.st; a.tot_ns = s.tot_ns; a.wait_ns = s.wait_ns; a.nwin = s.nwin;
    a.rinfo = s.rinfo; a.kst = s.kst; a.kacc = s.kacc; a.pair_ok = s.pair_ok; a.tgt = s.tgt; a.tgt_layer = s.tgt_layer;
    a.cad = s.cad; a.ntrain = s.ntrain; a.gate_min = s.gate_min_d; a.gate_done = s.gate_min_d + 1; a.cad_on = s.cad_on ? 1 : 0; a.win = win;
    a.trn = trn;
    for (int i = 0; i < Nd; ++i) a.dist[i] = dist[i];
    a.V = s.V; a.H = s.H; a.lo = s.lo; a.n = n; a.Nd = Nd; a.Nsd = s.Nsd; a.Nset = s.Nset; a.timing = s.timing ? 1 : 0;
    static const float exact_w = [] { const char* v = std::getenv("STRATA_LA_EXACT_W"); const float w = v != nullptr ? (float) std::atof(v) : kLaExactWDefault; return w > 0.0f ? w : 1.0f; }();   // (default 4 since 7 Nov: the weight v2 was trained with; =1 the old loss)
    a.exact_w = exact_w;
    cudaStream_t sd_s = s.side;
    // TIMING: a one-thread mark before and after each kernel, in launch order (la_b_mark_k: the per-kernel sums)
    auto mark = [&](int k, int end) {
        if (s.timing) la_b_mark_k<<<1, 1, 0, sd_s>>>(s.kst, s.kacc, k, end);
    };
    mark(0, 0);
    with_la_ne(s.NE, [&](auto nc) {
        constexpr int NE = decltype(nc)::value;
        la_b_rank_k<NE><<<dim3(n, s.V), NE, 0, sd_s>>>(a);
    });
    mark(0, 1);
    mark(1, 0);
    la_b_score_k<<<dim3(n, s.Nsd, kLaSlots), s.NE, 0, sd_s>>>(a);
    mark(1, 1);
    mark(2, 0);
    const auto train_t0 = s.timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};   // (timing only)
    if (train) {   // the training kernels: skipped when no set is due (their act flags would all be 0: nothing changes)
        la_b_prep_k<<<(s.Nset + 63) / 64, 64, 0, sd_s>>>(a);
        mark(2, 1);
        mark(3, 0);
        with_la_ne(s.NE, [&](auto nc) {
            constexpr int NE = decltype(nc)::value;
            la_b_grad_k<NE><<<dim3(n, s.Nset), NE, 0, sd_s>>>(a);
        });
        mark(3, 1);
        mark(4, 0);
        la_b_upd_b_k<<<dim3((s.NE * kLaRmax + 255) / 256, s.Nset), 256, 0, sd_s>>>(a);
        mark(4, 1);
        mark(5, 0);
        la_b_upd_a_k<<<dim3((s.H + 255) / 256, s.Nset), 256, 0, sd_s>>>(a);
        mark(5, 1);
    }
    if (s.timing && train)   // the host's launch time of the training kernels (the GPU runs them on the side stream, later)
        s.train_host_ns += (unsigned long long) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - train_t0).count();
    mark(6, 0);
    la_b_decide_k<<<1, 256, 0, sd_s>>>(a);   // one block: the (s,d) loop and the block's gate and count
    mark(6, 1);
    mark(7, 0);
    la_b_reinit_k<<<dim3(160, s.Nsd), 256, 0, sd_s>>>(a);
    mark(7, 1);
    if (s.timing) la_b_end_k<<<1, 1, 0, sd_s>>>(a);
    if (s.pipe) {   // STRATA_LA_LEARN_NEXT=2: publish the new weights into the slot (after the batch's last kernel, on its stream), then the events
        for (int c = 1; c < kLaSlots; ++c) {
            cudaMemcpyAsync(s.PA[c] + (size_t) pub * s.pA_str[c], s.A[c], s.pA_str[c] * sizeof(float), cudaMemcpyDeviceToDevice, sd_s);
            cudaMemcpyAsync(s.PB[c] + (size_t) pub * s.pB_str[c], s.B[c], s.pB_str[c] * sizeof(float), cudaMemcpyDeviceToDevice, sd_s);
        }
        cudaMemcpyAsync(s.PL + (size_t) pub * s.pL_str, s.lead, s.pL_str * sizeof(int), cudaMemcpyDeviceToDevice, sd_s);
        cudaEventRecord(s.ev_pub[pub], sd_s);
        cudaEventRecord(s.ev_in[copy], sd_s);
    }
    cudaEventRecord(s.ev_done, sd_s);
    s.pending = true;
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the host's reads, between requests: the counters, the leaders and the freezes
static bool la_learn_read(LaLearn& s, std::vector<unsigned long long>& cnt, std::vector<int>& lead, std::vector<int>& frozen) {
    if (s.pending) cudaEventSynchronize(s.ev_done);   // the last batch (side stream) is not waited by cudaMemcpy: wait for it here, between requests
    cnt.assign((size_t) s.Nsd * kLaCnt, 0);
    lead.assign((size_t) s.Nsd, 0);
    frozen.assign((size_t) s.Nsd, 0);
    return cudaMemcpy(cnt.data(), s.cnt, cnt.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(lead.data(), s.lead, lead.size() * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess &&
           cudaMemcpy(frozen.data(), s.frozen, frozen.size() * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess;
}
// a visit's name in the stats lines: its layer, and its pass when the learner has a loop (more visits than layers)
static std::string la_vis_name(const LaLearn& s, int v) {
    std::string n = "layer " + std::to_string(s.vis_layer[(size_t) v]);
    if (s.V != s.L) n += " pass " + std::to_string(s.vis_pass[(size_t) v]);
    return n;
}
// the timed waits of the main stream (events before/after each wait on cs, see la_learn_pre_launch): their elapsed time into wait_ms_total
static void la_flush_waits(LaLearn& s) {
    for (auto& p : s.wait_ev) {
        float ms = 0.0f;
        if (cudaEventSynchronize(p.second) == cudaSuccess && cudaEventElapsedTime(&ms, p.first, p.second) == cudaSuccess) s.wait_ms_total += ms;
        else (void) cudaGetLastError();
        cudaEventDestroy(p.first);
        cudaEventDestroy(p.second);
    }
    s.wait_ev.clear();
}
// the stats line(s) of one learner instance since its start, "" when there are none: name is the instance's name in the lines
static std::string la_report_inst(LaLearn& s, const char* name) {
    const std::string pre = std::string("strata serve: ") + name;
    std::vector<unsigned long long> cnt;
    std::vector<int> lead, frozen;
    if (!la_learn_read(s, cnt, lead, frozen)) { (void) cudaGetLastError(); return ""; }
    std::string out;
    double hit_l[kLaNd] = {}, hit_p[kLaNd] = {}, tot[kLaNd] = {};
    unsigned long long resets = 0;
    for (int sd = 0; sd < s.Nsd; ++sd) {
        const int dd = sd % s.Nd, L = lead[sd];
        const unsigned long long* c = cnt.data() + (size_t) sd * kLaCnt;
        resets += c[16];
        tot[dd] += (double) c[0];
        hit_l[dd] += (double) c[3 + L];
        hit_p[dd] += (double) c[3];
        if (frozen[sd] && !s.logged[sd]) {   // the chosen r of each layer, logged once
            s.logged[sd] = 1;
            out += pre + ": " + la_vis_name(s, sd / s.Nd) + " d=" + std::to_string(s.dist[dd]) + " chose r=" +
                   std::to_string(la_rank(L)) + " (" + std::to_string(c[15]) + " changes, " + std::to_string(c[2]) + " picks)\n";
        }
    }
    auto hist_of = [&](int dd) {
        std::string h = "{";
        for (int r : {0, 4, 8, 16}) {
            int k = 0;
            for (int sd = dd; sd < s.Nsd; sd += s.Nd) k += la_rank(lead[sd]) == r;
            if (k > 0) h += (h.size() > 1 ? "," : "") + std::to_string(r) + ":" + std::to_string(k);
        }
        return h + "}";
    };
    auto pct = [](double a, double b) {
        if (!(b > 0)) return std::string("-");
        char buf[16];
        std::snprintf(buf, sizeof buf, "%.1f%%", 100.0 * a / b);
        return std::string(buf);
    };
    out += pre + ":";
    for (int dd = 0; dd < s.Nd; ++dd)
        out += (dd > 0 ? ", " : " layers ") + std::string("d=") + std::to_string(s.dist[dd]) + " r=" + hist_of(dd);
    out += ", leader hit rate";
    for (int dd = 0; dd < s.Nd; ++dd)
        out += (dd > 0 ? ", " : " ") + std::string("d=") + std::to_string(s.dist[dd]) + " " + pct(hit_l[dd], tot[dd]) + " vs plain " +
               pct(hit_p[dd], tot[dd]);
    out += " (non-resident ranks < lo; picks since each layer's last change), resets " + std::to_string(resets);
    if (s.sot && s.timing) {   // STRATA_LA_SCORE_ON_TRAIN under STRATA_LA_TIMING: the windows where the learner's forward ran (device counters)
        unsigned long long fc[3] = {0ull, 0ull, 0ull};
        if (cudaMemcpy(fc, s.fwd_cnt, sizeof fc, cudaMemcpyDeviceToHost) == cudaSuccess)
            out += ", learner forward in " + std::to_string(fc[2]) + " of " + std::to_string(fc[0]) + " windows (trained in " +
                   std::to_string(fc[1]) + ")";
        else
            (void) cudaGetLastError();
    }
    out += "\n";
    // the training cadence (SPEC-adaptive-la change 2): the windows whose batch trained a set, of the windows seen; the median period of the
    // (s,d) with a target layer (1 live, 4..16 frozen; STRATA_LA_CADENCE=0: no period is kept)
    if (s.win > 0) {
        unsigned long long nt = 0;
        std::vector<la_cadence::State> cd((size_t) s.Nsd);
        if (cudaMemcpy(&nt, s.ntrain, sizeof nt, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(cd.data(), s.cad, cd.size() * sizeof(la_cadence::State), cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void) cudaGetLastError();
        } else {
            std::vector<int> per;
            for (int sd = 0; sd < s.Nsd; ++sd)
                if (s.tgt_h[(size_t) sd] >= 0 && cd[sd].per > 0) per.push_back(cd[sd].per);
            std::sort(per.begin(), per.end());
            const int med = per.empty() ? 0 : per[per.size() / 2];
            out += pre + ": trained in " + std::to_string(nt) + " of " + std::to_string(s.win) + " windows";
            if (s.cad_on) out += " (cadence median " + std::to_string(med) + ")";
            out += ", " + std::to_string(s.skipped) + " windows whose training launch was skipped (no set due)";
            if (s.pipe) {   // STRATA_LA_LEARN_NEXT=2: the batches not launched (no free copy or slot) and the weights' staleness per window
                char pb[200];
                std::snprintf(pb, sizeof pb, ", %llu batches skipped (no free input copy or published slot), mean staleness %.2f windows over %llu learning windows",
                              s.pipe_busy, s.pipe_wins > 0 ? s.stale_sum / (double) s.pipe_wins : 0.0, s.pipe_wins);
                out += pb;
            }
            if (s.stopped > 0)   // the per-window pass choice's stopped windows: outside the count above (they ran only some visits)
                out += "; " + std::to_string(s.stopped) + " more windows were stopped early by the pass choice and did not train (" +
                       std::to_string(s.win + s.stopped > 0 ? (int) (100 * s.stopped / (s.win + s.stopped)) : 0) + "% of all windows)";
            out += "\n";
        }
    }
    // the resets: each (s,d)'s last one, logged when its count has grown (the recent picks, the plain router's hits, the old leader's)
    if (s.resets_seen.size() != (size_t) s.Nsd) s.resets_seen.assign((size_t) s.Nsd, 0);
    std::vector<unsigned long long> ri((size_t) s.Nsd * kLaSlots, 0);
    if (cudaMemcpy(ri.data(), s.rinfo, ri.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess) (void) cudaGetLastError();
    for (int sd = 0; sd < s.Nsd; ++sd) {
        const unsigned long long n_rs = cnt[(size_t) sd * kLaCnt + 16];
        if (n_rs == s.resets_seen[(size_t) sd]) continue;
        s.resets_seen[(size_t) sd] = n_rs;
        const unsigned long long* q = ri.data() + (size_t) sd * kLaSlots;
        out += pre + ": " + la_vis_name(s, sd / s.Nd) + " d=" + std::to_string(s.dist[sd % s.Nd]) +
               " reset (" + std::to_string(n_rs) + " so far): at " + std::to_string(q[0]) + " recent picks the plain router had " +
               std::to_string(q[1]) + " hits, the leader r=" + std::to_string(la_rank((int) q[3])) + " " + std::to_string(q[2]) + "\n";
    }
    // the main stream's real waits on the batch: the windows that found it pending, and (TIMING) the time cs spent waiting
    la_flush_waits(s);
    char wbuf[200];
    std::snprintf(wbuf, sizeof wbuf, "%s: main stream waited on the batch in %llu of %llu windows%s\n", pre.c_str(),
                  s.win_waited, s.win_pending, s.timing ? "" : " (not timed: STRATA_LA_LEARN_TIMING=1 times it)");
    out += wbuf;
    if (s.timing) {
        std::snprintf(wbuf, sizeof wbuf, "%s: waited %.3f ms in total (measured on cs)\n", pre.c_str(), s.wait_ms_total);
        out += wbuf;
        if (s.win > 0) {
            std::snprintf(wbuf, sizeof wbuf, "%s: training launch %.3f ms/window (host, %llu windows)\n", pre.c_str(),
                          (double) s.train_host_ns / 1e6 / (double) s.win, s.win);
            out += wbuf;
        }
    }
    if (!s.timing) return out;
    unsigned long long tot_ns = 0, wait_ns = 0, nwin = 0, kacc[kLaKernels] = {};
    if (cudaMemcpy(&tot_ns, s.tot_ns, sizeof tot_ns, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&wait_ns, s.wait_ns, sizeof wait_ns, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(&nwin, s.nwin, sizeof nwin, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(kacc, s.kacc, sizeof kacc, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return out;
    }
    const double w = nwin > 0 ? (double) nwin : 1.0;
    static const char* const kname[kLaKernels] = {"rank", "score", "prep", "grad", "upd_b", "upd_a", "decide", "reinit"};
    std::string per;
    for (int k = 0; k < kLaKernels; ++k) {
        char kb[48];
        std::snprintf(kb, sizeof kb, "%s %.3f", kname[k], (double) kacc[k] / 1e6 / w);
        per += (k > 0 ? ", " : "") + std::string(kb);
    }
    char buf[320];
    std::snprintf(buf, sizeof buf, "%s: batch on the side stream %.3f ms/window (per kernel ms: %s), "
                  "end-of-window wait bound %.3f ms/window, over %llu windows\n",
                  pre.c_str(), (double) tot_ns / 1e6 / w, per.c_str(), (double) wait_ns / 1e6 / w, nwin);
    return out + buf;
}
std::string la_learn_report() {
    if (g_la == nullptr) return "";
    return la_report_inst(*g_la, "look-ahead learner");
}
// the learner's cumulative cost for the per-request line (STRATA_LA_TIMING): windows seen, batches that trained, the host time of the
// training launches and the main stream's timed waits (ms). Syncs the last batch and the timed waits, so it runs at a request's end.
void la_learn_cost(LaLearnCost& out) {
    out = LaLearnCost{};
    if (g_la == nullptr) return;
    LaLearn& s = *g_la;
    out.on = true;
    out.timed = s.timing;
    if (s.pending) cudaEventSynchronize(s.ev_done);   // the last batch may still run: its training counter is not final until then
    unsigned long long nt = 0;
    if (cudaMemcpy(&nt, s.ntrain, sizeof nt, cudaMemcpyDeviceToHost) != cudaSuccess) (void) cudaGetLastError();
    la_flush_waits(s);
    out.windows = (uint64_t) s.win;
    out.trained = (uint64_t) nt;
    out.waited = (uint64_t) s.win_waited;
    out.launch_ms = (double) s.train_host_ns / 1e6;
    out.wait_ms = s.wait_ms_total;
}

// The file (STRATA_LA_LEARN): "LAL1", version (5: one visit per layer, 6: a loop), n_layers, n_embd, n_expert, top-k, the model's identity
// (fingerprint, low word then high word); a loop: the visit count and each visit's (layer, pass); then per (s,d) the leader's rank (0, 4, 8
// or 16) | 256 when frozen; then for each (s,d) with a rank, the leader's A (r x n_embd) and B (n_expert x r) as fp16.  Written to a
// temporary file and renamed.  Versions 1 to 4 (no identity, no shape words) are refused by the reader.
static bool la_save_inst(LaLearn& s, const char* path, std::string& msg) {
    if (g_la_fp == 0) { msg = "the model's identity is not set: nothing saved"; return false; }
    std::vector<unsigned long long> cnt;
    std::vector<int> lead, frozen;
    if (!la_learn_read(s, cnt, lead, frozen)) { (void) cudaGetLastError(); msg = "cannot read the GPU state"; return false; }
    const std::string tmp = std::string(path) + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) { msg = "cannot write " + tmp; return false; }
    // one word per (s,d) of the instance's dists (Nd per visit): the leader's rank, | 256 when the (s,d) is frozen (its leader alone trains,
    // every 4th window); a loop (more visits than layers): after the header, the visit count and each visit's (layer, pass); the (s,d) words
    // and data are then per visit, sd = visit * Nd + dd
    const bool looped = s.V != s.L;
    const uint32_t fp_lo = (uint32_t) (g_la_fp & 0xffffffffull), fp_hi = (uint32_t) (g_la_fp >> 32);
    const uint32_t hdr[8] = {0x314C414Cu, looped ? 6u : 5u, (uint32_t) s.L, (uint32_t) s.H, (uint32_t) s.NE, (uint32_t) s.K, fp_lo, fp_hi};
    bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1;
    if (looped) {
        const uint32_t nv = (uint32_t) s.V;
        ok = ok && std::fwrite(&nv, sizeof nv, 1, f) == 1;
        for (int v = 0; ok && v < s.V; ++v) {
            const uint32_t lp[2] = {(uint32_t) s.vis_layer[(size_t) v], (uint32_t) s.vis_pass[(size_t) v]};
            ok = std::fwrite(lp, sizeof lp, 1, f) == 1;
        }
    }
    for (int sd = 0; ok && sd < s.Nsd; ++sd) {
        const uint32_t r = (uint32_t) la_rank(lead[sd]) | (frozen[sd] ? 256u : 0u);
        ok = std::fwrite(&r, sizeof r, 1, f) == 1;
    }
    for (int sd = 0; ok && sd < s.Nsd; ++sd) {
        const int c = lead[sd], r = la_rank(c);
        if (c == 0) continue;
        std::vector<float> fa((size_t) r * s.H), fb((size_t) s.NE * r);
        std::vector<uint16_t> ha(fa.size()), hb(fb.size());
        ok = cudaMemcpy(fa.data(), s.A[c] + (size_t) sd * r * s.H, fa.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess &&
             cudaMemcpy(fb.data(), s.B[c] + (size_t) sd * s.NE * r, fb.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
        for (size_t i = 0; i < fa.size(); ++i) ha[i] = __half_as_ushort(__float2half(fa[i]));
        for (size_t i = 0; i < fb.size(); ++i) hb[i] = __half_as_ushort(__float2half(fb[i]));
        ok = ok && std::fwrite(ha.data(), sizeof(uint16_t), ha.size(), f) == ha.size() &&
             std::fwrite(hb.data(), sizeof(uint16_t), hb.size(), f) == hb.size();
    }
    const bool closed = std::fclose(f) == 0;
    if (!ok || !closed) { std::remove(tmp.c_str()); msg = "write failed"; return false; }
    std::error_code ec;   // replaces an existing file on Windows too (std::rename does not; issue #8)
    std::filesystem::rename(tmp, path, ec);
    if (ec) { std::remove(tmp.c_str()); msg = "rename failed"; return false; }
    return true;
}
bool la_learn_save(const char* path, std::string& msg) {
    if (!la_learn_active()) { msg = "off"; return false; }
    return la_save_inst(*g_la, path, msg);
}
// Loads a file saved for this model shape.  Each (s,d) takes the file's leader in its rank's slot; the other slots start from the
// leader's first rows and columns (the rest random / zero), all live, with fresh moments.  Called between requests, before any window.
static bool la_load_inst(LaLearn& s, const char* path, std::string& msg) {
    if (s.pipe) cudaStreamSynchronize(s.side);   // the load writes the working weights: no batch may still be running (between requests)
    FILE* f = std::fopen(path, "rb");
    if (f == nullptr) { msg = "no file"; return false; }
    uint32_t hdr[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (std::fread(hdr, 5 * sizeof(uint32_t), 1, f) != 1 || hdr[0] != 0x314C414Cu) { std::fclose(f); msg = "not a LAL1 file"; return false; }
    const bool v56 = hdr[1] == 5u || hdr[1] == 6u;
    if (v56 && std::fread(hdr + 5, 3 * sizeof(uint32_t), 1, f) != 1) { std::fclose(f); msg = "the file is cut short"; return false; }
    if (v56) {
        // version 5 / 6: the header carries the shape (experts, top-k) and the model's identity (fingerprint).  Refused, said once:
        // a file of another model, a file of another shape
        if (g_la_fp == 0) { std::fclose(f); msg = "the model's identity is not set: nothing loaded"; return false; }
        const uint64_t fp_file = (uint64_t) hdr[6] | ((uint64_t) hdr[7] << 32);
        if (fp_file != g_la_fp) {
            std::fclose(f);
            char a[24], b[24];
            std::snprintf(a, sizeof a, "%016llx", (unsigned long long) fp_file);
            std::snprintf(b, sizeof b, "%016llx", (unsigned long long) g_la_fp);
            msg = std::string("a LAL1 file learned on another model (identity ") + a + ", this model " + b + "): not loaded, the learner starts fresh";
            return false;
        }
        if ((int) hdr[2] != s.L || (int) hdr[3] != s.H || (int) hdr[4] != s.NE || (int) hdr[5] != s.K) {
            std::fclose(f);
            msg = "a LAL1 file for " + std::to_string(hdr[4]) + " experts, top-" + std::to_string(hdr[5]) + " (this model: " +
                  std::to_string(s.NE) + ", top-" + std::to_string(s.K) + "): not loaded";
            return false;
        }
    } else {
        // versions 1 to 4 (before the identity was recorded): the only shape that learner supported was 512 experts x top-10, so only that
        // learner imports one, with the same layers and width.  Read in the old layout; the next save writes version 5 / 6 with this model's
        // identity, so the file is keyed from then on.  Any other learner, or any other shape, refuses it.
        const bool legacy_ok = hdr[1] >= 1u && hdr[1] <= 4u && hdr[4] == 512u && s.NE == 512 && s.K == 10 &&
                               (int) hdr[2] == s.L && (int) hdr[3] == s.H && (hdr[1] >= 3u || s.Nd == kLaNd);
        if (!legacy_ok) {
            std::fclose(f);
            msg = "a LAL1 file from before the model identity was recorded (version " + std::to_string(hdr[1]) + ", " + std::to_string(hdr[4]) +
                  " experts, layers " + std::to_string(hdr[2]) + "): not loaded, the learner starts fresh";
            return false;
        }
        std::fprintf(stderr, "strata: look-ahead learner: imported a legacy LAL1 file (version %u, no model identity; 512 experts x top-10); it is keyed to this model on the next save\n",
                     (unsigned) hdr[1]);
        msg = "legacy file imported (version " + std::to_string(hdr[1]) + "); ";
    }
    const bool loop_file = hdr[1] == 4u || hdr[1] == 6u;
    bool ok = true;
    // the file's visits: a non-loop file has one per layer (pass 0); a loop file lists them.  Each file visit goes to this learner's visit of
    // the same layer and pass; a file visit this schedule does not have (-1) is read and dropped.  The file's (s,d) list has this
    // instance's dists (Nd per visit).
    std::vector<int> fv_layer, fv_pass;
    if (loop_file) {
        uint32_t nv = 0;
        ok = std::fread(&nv, sizeof nv, 1, f) == 1 && nv >= (uint32_t) s.L && nv <= (1u << 16);
        for (uint32_t v = 0; ok && v < nv; ++v) {
            uint32_t lp[2] = {0, 0};
            ok = std::fread(lp, sizeof lp, 1, f) == 1 && lp[0] < (uint32_t) s.L;
            fv_layer.push_back((int) lp[0]);
            fv_pass.push_back((int) lp[1]);
        }
    } else {
        for (int l = 0; l < s.L; ++l) { fv_layer.push_back(l); fv_pass.push_back(0); }
    }
    const int file_nd = hdr[1] >= 3u ? s.Nd : 2;   // versions 1 and 2 had dists 1 and 2 only
    const int n_fv = (int) fv_layer.size();
    const int n_file = file_nd * n_fv;
    std::vector<int> fv_cur((size_t) n_fv, -1);
    int n_skip = 0;
    for (int fv = 0; fv < n_fv; ++fv) {
        for (int v = 0; v < s.V && fv_cur[(size_t) fv] < 0; ++v)
            if (s.vis_layer[(size_t) v] == fv_layer[(size_t) fv] && s.vis_pass[(size_t) v] == fv_pass[(size_t) fv]) fv_cur[(size_t) fv] = v;
        if (fv_cur[(size_t) fv] < 0) n_skip += 1;
    }
    std::vector<int> fzv((size_t) s.Nsd, 0), fsd((size_t) n_file, -1), frl((size_t) n_file, 0);
    for (int fi = 0; ok && fi < n_file; ++fi) {
        uint32_t w = 0;
        ok = std::fread(&w, sizeof w, 1, f) == 1;
        const uint32_t r = w & 255u;
        ok = ok && (r == 0 || r == 4 || r == 8 || r == 16) && (w >> 9) == 0;
        frl[(size_t) fi] = (int) r;
        const int v = fv_cur[(size_t) (fi / file_nd)];
        if (v < 0) continue;
        const int sd = v * s.Nd + fi % file_nd;
        fsd[(size_t) fi] = sd;
        fzv[(size_t) sd] = (int) ((w >> 8) & 1u);
    }
    std::vector<float> hA[kLaSlots], hB[kLaSlots];
    for (int c = 1; c < kLaSlots; ++c) {
        const int r = la_rank(c);
        hA[c].assign((size_t) s.Nsd * r * s.H, 0.0f);
        hB[c].assign((size_t) s.Nsd * s.NE * r, 0.0f);
        for (int sd = 0; sd < s.Nsd; ++sd)
            for (int i = 0; i < r * s.H; ++i) hA[c][(size_t) sd * r * s.H + i] = la_rand_pm(la_key(sd, c, i, 0));
    }
    std::vector<int> lead((size_t) s.Nsd, 0);
    for (int fi = 0; ok && fi < n_file; ++fi) {   // the data follow the words in the file's order
        const int rL = frl[(size_t) fi];
        if (rL == 0) continue;
        const int cL = rL == 4 ? 1 : (rL == 8 ? 2 : 3);
        std::vector<uint16_t> ra((size_t) rL * s.H), rb((size_t) s.NE * rL);
        ok = std::fread(ra.data(), sizeof(uint16_t), ra.size(), f) == ra.size() && std::fread(rb.data(), sizeof(uint16_t), rb.size(), f) == rb.size();
        if (!ok) break;
        const int sd = fsd[(size_t) fi];
        if (sd < 0) continue;
        lead[(size_t) sd] = cL;
        std::vector<float> al(ra.size()), bl(rb.size());
        for (size_t i = 0; i < ra.size(); ++i) al[i] = __half2float(__ushort_as_half(ra[i]));
        for (size_t i = 0; i < rb.size(); ++i) bl[i] = __half2float(__ushort_as_half(rb[i]));
        for (int c = 1; c < kLaSlots; ++c) {
            const int r = la_rank(c), m = r < rL ? r : rL;
            for (int kk = 0; kk < m; ++kk) {
                for (int h = 0; h < s.H; ++h) hA[c][((size_t) sd * r + kk) * s.H + h] = al[(size_t) kk * s.H + h];
                for (int e = 0; e < s.NE; ++e) hB[c][((size_t) sd * s.NE + e) * r + kk] = bl[(size_t) e * rL + kk];
            }
        }
    }
    std::fclose(f);
    if (!ok) { msg = "the file is cut short or damaged"; return false; }
    for (int c = 1; c < kLaSlots; ++c) {
        const size_t na = hA[c].size() * sizeof(float), nb = hB[c].size() * sizeof(float);
        cudaMemcpy(s.A[c], hA[c].data(), na, cudaMemcpyHostToDevice);
        cudaMemcpy(s.B[c], hB[c].data(), nb, cudaMemcpyHostToDevice);
        cudaMemset(s.mA[c], 0, na);
        cudaMemset(s.vA[c], 0, na);
        cudaMemset(s.mB[c], 0, nb);
        cudaMemset(s.vB[c], 0, nb);
    }
    std::vector<int> live((size_t) s.Nsd * kLaSlots, 1), zero((size_t) s.Nsd * kLaSlots, 0), zsd((size_t) s.Nsd, 0);
    // a frozen (s,d) keeps only its leader training (every 4th window); its candidates are not restarted
    for (int sd = 0; sd < s.Nsd; ++sd)
        if (fzv[(size_t) sd])
            for (int k = 1; k < kLaSlots; ++k) live[(size_t) sd * kLaSlots + k] = lead[(size_t) sd] == k ? 1 : 0;
    cudaMemcpy(s.lead, lead.data(), lead.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.live, live.data(), live.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.steps, zero.data(), zero.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.frozen, fzv.data(), fzv.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.reset, zsd.data(), zsd.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(s.tick, zsd.data(), zsd.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(s.cnt, 0, (size_t) s.Nsd * kLaCnt * sizeof(unsigned long long));
    {   // the cadence restarts: a loaded frozen (s,d) trains its leader in the next window; the batch gate is not valid until a batch has run
        std::vector<la_cadence::State> cd((size_t) s.Nsd);
        for (int sd = 0; sd < s.Nsd; ++sd) {
            la_cadence::State& st = cd[(size_t) sd];
            st.base = 0;
            st.per = fzv[(size_t) sd] ? la_cadence::kBasePeriod : 1;
            st.due = fzv[(size_t) sd] ? s.win : s.win + 1;
        }
        cudaMemcpy(s.cad, cd.data(), cd.size() * sizeof(la_cadence::State), cudaMemcpyHostToDevice);
        s.last_launch = -1;
    }
    s.logged.assign((size_t) s.Nsd, 0);
    s.resets_seen.assign((size_t) s.Nsd, 0);
    if (cudaGetLastError() != cudaSuccess) { msg = "the copy to the GPU failed"; return false; }
    int nfrozen = 0;
    for (int v : fzv) nfrozen += v;
    if (s.pipe) la_pipe_publish_all(s, (long long) s.win - 1);   // the loaded weights are what the next window reads
    msg = "loaded, " + std::to_string(nfrozen) + " of " + std::to_string(s.Nsd) + " frozen";
    if (n_skip > 0) msg += ", " + std::to_string(n_skip) + " file visits not in this schedule";
    return true;
}
bool la_learn_load(const char* path, std::string& msg) {
    if (!la_learn_active()) { msg = "off"; return false; }
    return la_load_inst(*g_la, path, msg);
}

// ---- STRATA_MTP_LA=1 (opt-in; mtp.cpp, verify.cpp): the drafter's look-ahead.  A second instance g_lam: L = 2 (layer 0 is the main model's
// layer src's router input, layer 1 the drafter), Nd = 1, dist {1}, lo 2.  Each decode window's graph runs la_mtp_forward on that layer's
// input rows: the drafter's own router (its gate, the plain logits in la_mtp_route) with the learned correction, the leader's top K per row
// (K = the drafter's top-k), written to the mapped record (pred_h, its sequence last) for the drafter's loader.  The drafter's first round
// writes its router logits as the label (la_mtp_label, in its graph) and starts from window row a: la_mtp_take_source copies that row's
// source, slot logits and u into token 0 of the instance's own buffers before the round.  The batch (la_mtp_batch) runs when the drafter's
// stream is idle and reads only those buffers: the window's forward buffers are written by the next window before the batch, so they cannot
// be what the batch reads.  The shape (NE x K) is the drafter's own (la_mtp_alloc); no route config of the trunk is read here.
static LaLearn* g_lam = nullptr;
struct MtpLaBuf {
    int H = 0;
    int NE = 0;                 // the drafter's experts: route, pscr, res2 rows are NE wide
    int K = 0;                  // the drafter's top-k: pids, pw and the record hold K picks per row
    float* route = nullptr;     // [8][NE]: the plain logits in, the leader's out
    float* xall = nullptr;      // [8][H]: the window's source rows
    float* pscr = nullptr;      // [4][8][NE]: the window's slot logits (LaFwdArgs::pred)
    float* uscr = nullptr;      // [8][kLaRows]: the window's u (LaFwdArgs::u)
    int* res2 = nullptr;        // [2][NE]: row 0 all -1, row 1 the drafter's slot map (device copy of d_slot_)
    int32_t* pids = nullptr;    // [8][K]: the leader's top K per row
    float* pw = nullptr;        // [8][K]: their weights
    int* pred_h = nullptr;      // mapped: [0] the sequence, [1] the rows, [2 + K t + r] row t's rank r id
    int* pred_d = nullptr;      // the device alias of pred_h
    cudaEvent_t ev_src = nullptr;   // recorded after take_source's copies
    bool src_recorded = false;
};
static MtpLaBuf g_mla;

// the window's publish, one block of 128 threads: the ids of the rows (n * k of them: k <= 10, so at most 80 <= 128), then the rows, then the
// sequence (after the ids, system-wide)
__global__ void la_mtp_pub_k(const int32_t* pids, int n, int k, int* rec) {
    const int i = threadIdx.x;
    if (i < n * k) rec[2 + i] = pids[i];
    if (i == 0) rec[1] = n;
    __threadfence_system();
    __syncthreads();
    if (i == 0) {
        __threadfence_system();
        rec[0] = rec[0] + 1;
    }
}

static void la_mtp_free_buf() {
    MtpLaBuf& m = g_mla;
    cudaFree(m.route);
    cudaFree(m.xall);
    cudaFree(m.pscr);
    cudaFree(m.uscr);
    cudaFree(m.res2);
    cudaFree(m.pids);
    cudaFree(m.pw);
    if (m.pred_h != nullptr) cudaFreeHost(m.pred_h);
    if (m.ev_src != nullptr) cudaEventDestroy(m.ev_src);
    m = MtpLaBuf();
}

bool la_mtp_alloc(int64_t n_embd, int64_t ne, int64_t k, bool timing, std::string& msg) {
    // the drafter's own shape: it must be a compiled instance (native_router_topk_supported, which the learner's la_ne_compiled also covers)
    if (!native_router_topk_supported((int) ne, (int) k) || !la_ne_compiled((int) ne)) {
        msg = "the drafter's look-ahead has no instance for " + std::to_string(ne) + " experts, top-" + std::to_string(k) +
              " (compiled: 512 x 10, 256 x 8)";
        return false;
    }
    if (g_lam != nullptr) { msg = "already on"; return true; }
    if (g_la == nullptr) { msg = "the look-ahead learner is off"; return false; }
    if (n_embd <= 0) { msg = "no width"; return false; }
    note_scratch_dev();
    if (!scratch_here()) { msg = "not on the scratch GPU"; return false; }
    MtpLaBuf& m = g_mla;
    m.H = (int) n_embd;
    m.NE = (int) ne;
    m.K = (int) k;
    const int rec_n = 2 + kLaTok * m.K;   // the mapped record: the sequence, the rows, then K ids per row
    bool ok = true;
    auto dalloc = [&](void** p, size_t bytes) {
        *p = nullptr;
        if (!ok) return;
        if (cudaMalloc(p, bytes) != cudaSuccess) { (void) cudaGetLastError(); ok = false; return; }
        cudaMemset(*p, 0, bytes);
    };
    dalloc((void**) &m.route, (size_t) kLaTok * m.NE * sizeof(float));
    dalloc((void**) &m.xall, (size_t) kLaTok * m.H * sizeof(float));
    dalloc((void**) &m.pscr, (size_t) kLaSlots * kLaTok * m.NE * sizeof(float));
    dalloc((void**) &m.uscr, (size_t) kLaTok * kLaRows * sizeof(float));
    dalloc((void**) &m.res2, (size_t) 2 * m.NE * sizeof(int));
    dalloc((void**) &m.pids, (size_t) kLaTok * m.K * sizeof(int32_t));
    dalloc((void**) &m.pw, (size_t) kLaTok * m.K * sizeof(float));
    if (ok) {
        cudaMemset(m.res2, 0xff, (size_t) 2 * m.NE * sizeof(int));   // -1: not resident (row 1 is copied in by the drafter)
        if (cudaHostAlloc((void**) &m.pred_h, rec_n * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &m.pred_d, m.pred_h, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        } else {
            for (int i = 0; i < rec_n; ++i) m.pred_h[i] = 0;
        }
    }
    if (ok && cudaEventCreateWithFlags(&m.ev_src, cudaEventDisableTiming) != cudaSuccess) { (void) cudaGetLastError(); ok = false; }
    if (!ok) {
        la_mtp_free_buf();
        msg = "no room on the GPU for the drafter's look-ahead (or no events)";
        return false;
    }
    LaLearn* s = la_new(2, (int) n_embd, 2, 1, timing, msg, 0, m.NE, m.K, false);
    if (s == nullptr) {
        la_mtp_free_buf();
        return false;
    }
    s->dist[0] = 1;
    la_default_pairs(*s);
    g_lam = s;
    return true;
}
bool la_mtp_active() { return g_lam != nullptr && scratch_here(); }
// the drafter's shape the instance was allocated for (set_la_mtp checks the drafter's own (ne, k) against it)
bool la_mtp_shape_is(int64_t ne, int64_t k) { return g_lam != nullptr && g_mla.NE == ne && g_mla.K == k; }
float* la_mtp_route() { return la_mtp_active() ? g_mla.route : nullptr; }
int* la_mtp_res_row() { return la_mtp_active() ? g_mla.res2 + g_mla.NE : nullptr; }
const int* la_mtp_pred_host() { return la_mtp_active() ? g_mla.pred_h : nullptr; }

// the window's forward (on the window's stream, in its graph): the source rows into xall, the drafter's plain logits (la_mtp_route, written by
// the caller) through the leader of the instance's sd 0, then the top K per row (the drafter's compiled top-k) and the record
void la_mtp_forward(const float* x, int n, void* stream) {
    if (!la_mtp_active() || n < 1 || n > kLaTok) return;
    LaLearn& s = *g_lam;
    MtpLaBuf& m = g_mla;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaMemcpyAsync(m.xall, x, (size_t) n * m.H * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    LaFwdArgs a{};
    a.x = m.xall;
    a.xsave = nullptr;
    a.u = m.uscr;
    a.pred = m.pscr;
    a.route = m.route;
    a.lead = s.lead;
    a.n = n;
    a.H = m.H;
    a.ne = s.NE;
    for (int c = 1; c < kLaSlots; ++c) {
        a.A[c] = s.A[c];
        a.B[c] = s.B[c];
    }
    la_fwd_u_k<<<kLaRows, 256, 0, cs>>>(a);
    la_fwd_pred_k<<<(n * s.NE + 255) / 256, 256, 0, cs>>>(a);
    // the drafter's compiled (NE, K): native_router_topk picks the instance by shape (512 x 10 the pinned top-10, the other compiled shape its own)
    native_router_topk(m.route, m.pids, m.pw, m.NE, m.K, n, stream);
    la_mtp_pub_k<<<1, 128, 0, cs>>>(m.pids, n, m.K, m.pred_d);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the drafter's round starts from window row `row`: its source, the slot logits and u of that row into token 0 of the instance's buffers
// (after the last batch, which reads them), and the event the window waits on before it overwrites the window's buffers
void la_mtp_take_source(int row, void* stream) {
    if (!la_mtp_active() || row < 0 || row >= kLaTok) return;
    LaLearn& s = *g_lam;
    MtpLaBuf& m = g_mla;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (s.pending) cudaStreamWaitEvent(cs, s.ev_done, 0);
    cudaMemcpyAsync(s.x, m.xall + (size_t) row * m.H, (size_t) m.H * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    for (int c = 0; c < kLaSlots; ++c)   // slot c, token 0 (the batch's layout: sd 0, token 0 of each slot)
        cudaMemcpyAsync(s.pred + (size_t) c * kLaTok * s.NE, m.pscr + ((size_t) c * kLaTok + row) * m.NE, (size_t) m.NE * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs);
    cudaMemcpyAsync(s.u, m.uscr + (size_t) row * kLaRows, (size_t) kLaRows * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    cudaEventRecord(m.ev_src, cs);
    m.src_recorded = true;
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the drafter's first step's router logits (NE floats) as the label of layer 1, token 0 (in the drafter's round graph)
void la_mtp_label(const float* logits_row, void* stream) {
    if (!la_mtp_active()) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaMemcpyAsync(g_lam->lab + (size_t) kLaTok * g_lam->NE, logits_row, (size_t) g_lam->NE * sizeof(float), cudaMemcpyDeviceToDevice, cs);   // (NE: the drafter's)
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

// the batch of the last round, on the instance's side stream (the caller found the drafter's stream idle: the label and the copies are done)
void la_mtp_batch() {
    if (!la_mtp_active()) return;
    static const int kDist1[1] = {1};
    la_batch(*g_lam, g_mla.res2, 1, kDist1, 1, nullptr, g_lam->win++, true, nullptr, 0, 0);
}

// before a window's graph is launched on its stream: the last batch is done, and the source copies are (the forward overwrites them)
void la_mtp_pre_launch(void* stream) {
    if (!la_mtp_active()) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (g_lam->pending) cudaStreamWaitEvent(cs, g_lam->ev_done, 0);
    if (g_mla.src_recorded) cudaStreamWaitEvent(cs, g_mla.ev_src, 0);
}

bool la_mtp_save(const char* path, std::string& msg) {
    if (!la_mtp_active()) { msg = "off"; return false; }
    return la_save_inst(*g_lam, path, msg);
}
bool la_mtp_load(const char* path, std::string& msg) {
    if (!la_mtp_active()) { msg = "off"; return false; }
    return la_load_inst(*g_lam, path, msg);
}
std::string la_mtp_report() {
    if (!la_mtp_active()) return "";
    return la_report_inst(*g_lam, "drafter look-ahead learner");
}
}
