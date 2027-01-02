// include/strata/kernels/q8_1_store.cuh - one q8_1 block from a warp's 32 values (iq_kernels.cu's quantizer).
// The block layout is ggml-common.h's block_q8_1: fp16 scale + fp16 sum (one half2), then the 32 int8 quants.
// A warp calling q8_1_store_warp with the element index i = block * 32 + lane writes the block the same way
// quantize_q8_1_rows does, so kernels that produce a row can quantize it without a second launch.
#pragma once

#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cstdint>

namespace strata::kernels {

struct Q8_1Block {
    __half2 ds;
    int8_t qs[32];
};

__device__ __forceinline__ void q8_1_store_warp(const float xi, Q8_1Block* __restrict__ y, const long long i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = q;
    if (iqs == 0) y[ib].ds = q8_1_ds(d, sum);
}

}  // namespace strata::kernels
