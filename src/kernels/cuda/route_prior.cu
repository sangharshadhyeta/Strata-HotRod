// src/kernels/cuda/route_prior.cu - STRATA_ROUTE_PRIOR=lambda: cache-conditioned routing (opt-in, changes the output).
//
// "Mixture of Cache-Conditional Experts" (arXiv 2412.00099), without training: when a token's K experts are picked,
// an expert already in VRAM gets a `lambda` bonus on its logit.  The SELECTION uses the biased logits; the WEIGHTS stay
// the router's (softmax over the NE unbiased logits), renormalised over the K picked like the native router.  Fewer
// missed experts to copy over PCIe or compute on the CPU.  Unlike STRATA_ROUTE_RESIDENT (a missed tail expert swapped
// for the best resident one within a logit margin), every rank can move, by an amount the logits decide.
#include "strata/kernels/route_prior.hpp"
#include "strata/kernels/route_shapes.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp per token; the NE experts = NE / 32 values per lane (as the native router); the K picks per token.  Instanced for the
// compiled (experts, k) pairs of native_router_topk_supported: 512 x 10 and 256 x 8.  The 32 is the warp width (the shuffles' width).
template <int NE, int K>
__global__ void route_prior_k(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                  int32_t* __restrict__ ids, float* __restrict__ weights) {
    constexpr int kPer = NE / 32;   // experts per lane
    const float* lg = logits + (size_t) blockIdx.x * NE;
    int32_t* id = ids + (size_t) blockIdx.x * K;
    float* w = weights + (size_t) blockIdx.x * K;
    const int lane = threadIdx.x;
    float p[kPer], s[kPer];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < kPer; ++i) { p[i] = lg[lane + 32 * i]; mx = fmaxf(mx, p[i]); }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        const int e = lane + 32 * i;
        s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);      // the selection score
        p[i] = expf(p[i] - mx);                            // the router's probability (unnormalised)
        sum += p[i];
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < kPer; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        if ((be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { id[rank] = be; sel_p = bp; }
        sel_sum += bp;                                      // the same on every lane
    }
    if (lane < K) w[lane] = sel_p / fmaxf(sel_sum, 1e-30f);
}

template <int NE, int K>
void launch_route_prior(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights, int n_tok,
                        void* stream) {
    route_prior_k<NE, K><<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights);
}

// The generic shapes (route_shapes.hpp: any experts up to kRouteMaxExperts, any k up to kRouteMaxK), one instance with the experts and
// the k at run time.  The same arithmetic as route_prior_k: a warp per token, lane l holds experts l + 32 i for i < kPerMax; an expert
// past NE holds -inf in the selection score and 0 in the probability, so it is never picked (k <= NE).  The 16 values per lane are the
// slots of the largest expert count; the loop bounds are the run-time NE / 32 rounded up.
constexpr int kPerMaxLane = kRouteMaxExperts / 32;
__global__ void route_prior_any(const float* __restrict__ logits, const int32_t* __restrict__ res, float lambda,
                                int32_t* __restrict__ ids, float* __restrict__ weights, int NE, int K) {
    const float* lg = logits + (size_t) blockIdx.x * NE;
    int32_t* id = ids + (size_t) blockIdx.x * K;
    float* w = weights + (size_t) blockIdx.x * K;
    const int lane = threadIdx.x;
    float p[kPerMaxLane], s[kPerMaxLane];
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < kPerMaxLane; ++i) {
        const int e = lane + 32 * i;
        p[i] = e < NE ? lg[e] : -INFINITY;
        mx = fmaxf(mx, p[i]);
    }
    mx = wmax(mx);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerMaxLane; ++i) {
        const int e = lane + 32 * i;
        if (e < NE) {
            s[i] = p[i] + (res[e] >= 0 ? lambda : 0.0f);
            p[i] = expf(p[i] - mx);
            sum += p[i];
        } else {
            s[i] = -INFINITY;
            p[i] = 0.0f;
        }
    }
    (void) wsum(sum);
    float sel_p = 0.0f, sel_sum = 0.0f;
    for (int rank = 0; rank < K; ++rank) {
        float best = -FLT_MAX, bp = 0.0f;
        int be = 1 << 30;
#pragma unroll
        for (int i = 0; i < kPerMaxLane; ++i)
            if (s[i] > best) { best = s[i]; be = lane + 32 * i; bp = p[i]; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, be, m, 32);
            const float op = __shfl_xor_sync(0xffffffffu, bp, m, 32);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; bp = op; }
        }
        if ((be & 31) == lane) s[be >> 5] = -FLT_MAX;
        if (lane == rank) { id[rank] = be; sel_p = bp; }
        sel_sum += bp;
    }
    if (lane < K) w[lane] = sel_p / fmaxf(sel_sum, 1e-30f);
}

}  // namespace

void route_prior_top10(const float* logits, const int32_t* res_layer, float lambda, int32_t* ids, float* weights, int n_tok,
                       int n_expert, int k, void* stream) {
    if (n_tok <= 0) return;
    if (n_expert == 512 && k == 10) launch_route_prior<512, 10>(logits, res_layer, lambda, ids, weights, n_tok, stream);
    else if (n_expert == 256 && k == 8) launch_route_prior<256, 8>(logits, res_layer, lambda, ids, weights, n_tok, stream);
    else if (route_shape_generic(n_expert, k))
        route_prior_any<<<n_tok, 32, 0, (cudaStream_t) stream>>>(logits, res_layer, lambda, ids, weights, n_expert, k);
    else throw std::invalid_argument("route_prior_top10: no instance for " + std::to_string(n_expert) + " experts, top-" + std::to_string(k) +
                                     " (experts 1..512, top-k 1..16)");
}

}  // namespace strata::kernels
