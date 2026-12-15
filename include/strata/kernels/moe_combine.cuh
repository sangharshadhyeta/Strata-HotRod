// include/strata/kernels/moe_combine.cuh - the MoE combine's arithmetic, shared by the decode and prefill kernels.
//
// A token's output row is the routing-weighted sum of its K experts' rows, plus the shared expert's row. The kernels move
// four floats at a time (a float4), so combine4 forms one column group: the caller supplies the K parts as a function of the
// expert index (its own addressing, its own learn tap), and the weights, the shared row and the gate.
//
// The order is the contract that keeps each phase bit-identical to the kernel it replaced:
//   SEED_PRODUCT = true  (decode vec4, native_moe.cu):  sum = part(0) * w[0] (one rounded product), then for e = 1..K-1
//                                                        sum = fmaf(part(e), w[e], sum).
//   SEED_PRODUCT = false (prefill moe_combine4, and the fused COMBINE of gr_hc_tok in prefill/kernels.cu): sum = 0, then for
//                                                        e = 0..K-1 sum = fmaf(part(e), w[e], sum).
//   GATED = false (decode): the shared row is already scaled, out = sum + sh, one add after the experts.
//   GATED = true  (prefill): out = sum + sh * gate, with gate = sigm(sg[t]) from the caller; the product stays inside the add
//                            expression as it was, so the compiler contracts it exactly as before.
// Both orders run the experts in slot order (e ascending). Neither phase's order is changed.
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#elif defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::kernels::moe_sum {

// The row of expert e: slot_t[e] when the parts are reached through a routing table (prefill), else row0 + e (decode, where
// the parts of a token are contiguous rows [token * K + e]).
__device__ __forceinline__ int64_t row_of(const int32_t* slot_t, int64_t row0, int64_t e) {
    return slot_t != nullptr ? int64_t(slot_t[e]) : row0 + e;
}

// Column group c4 (four floats) of row `row` in a table of rows n4 float4 wide. row_sd (NVFP4 in MMQ, prefill only; null
// elsewhere) scales the row's four values first, as the prefill kernel always did.
__device__ __forceinline__ float4 load_row4(const float4* __restrict__ base, int64_t n4, int64_t row, int64_t c4,
                                            const float* __restrict__ row_sd) {
    float4 v = base[row * n4 + c4];
    if (row_sd != nullptr) {
        const float sd = row_sd[row];
        v = make_float4(v.x * sd, v.y * sd, v.z * sd, v.w * sd);
    }
    return v;
}

// One column group of a token's combine. part(e) returns expert e's float4 (its raw value, before the weight); w is the token's
// K weights; sh the shared row's group; gate the shared gate (used only when GATED). K is the experts a token takes.
template <bool SEED_PRODUCT, bool GATED, class Part>
__device__ __forceinline__ float4 combine4(int64_t K, Part&& part, const float* __restrict__ w, float4 sh, float gate) {
    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);   // the zero seed of the FMA chain (prefill); overwritten under SEED_PRODUCT
    int64_t e = 0;   // the first expert of the FMA chain: 0 (the zero seed takes it), or 1 after the product seed takes expert 0
    if constexpr (SEED_PRODUCT) {
        const float4 p = part(0);
        const float w0 = w[0];
        sum = make_float4(p.x * w0, p.y * w0, p.z * w0, p.w * w0);
        e = 1;
    }
#pragma unroll
    for (; e < K; ++e) {
        const float4 p = part(e);
        const float we = w[e];
        sum.x = fmaf(p.x, we, sum.x);
        sum.y = fmaf(p.y, we, sum.y);
        sum.z = fmaf(p.z, we, sum.z);
        sum.w = fmaf(p.w, we, sum.w);
    }
    if constexpr (GATED) {
        sum.x = sum.x + sh.x * gate;
        sum.y = sum.y + sh.y * gate;
        sum.z = sum.z + sh.z * gate;
        sum.w = sum.w + sh.w * gate;
    } else {
        sum.x += sh.x;
        sum.y += sh.y;
        sum.z += sh.z;
        sum.w += sh.w;
    }
    return sum;
}

}  // namespace strata::kernels::moe_sum
