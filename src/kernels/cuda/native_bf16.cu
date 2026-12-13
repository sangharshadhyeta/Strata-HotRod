#include "strata/kernels/bf16_gemv.hpp"
#include "s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <climits>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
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
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}

template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in) {
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ float partials[32];
    if (t < 32) partials[t] = 0.0f;
    __syncthreads();
    float acc = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = weights2[pair];
        const float2 input = inputs2[pair];
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(partials[t]);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true>
__global__ void bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok) {
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    int q = 0;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
        const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
        const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (EXACT_T || k < n_tok) {
                const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + blockIdx.x] = acc[k];
}

// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)
template <int BLOCK_SIZE, int NT, int RPB, bool TS = false, bool AUX = false>
__global__ void bf16_f32_mmvf_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
                                          int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ float partials[RPB][NT][32];
    if constexpr (BLOCK_SIZE > 32) {
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
        __syncthreads();
    }
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = reinterpret_cast<const float2*>(x + (size_t) k * ldx)[pair];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const uint32_t weight = reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in)[pair];
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
    if constexpr (TS) {   // S26 STRATA_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t / 32] = sum;
            __syncthreads();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = q < V ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && k < n_tok) y[(size_t) k * ldy + o0 + r] = sum;
        return;
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) partials[r][k][t / 32] = acc[r][k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
#pragma unroll
                for (int k = 0; k < NT; ++k) acc[r][k] = mmvf_warp_sum(partials[r][k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < n_out)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}

template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 cudaStream_t st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int RPB = 4;
    const unsigned nb = (unsigned) ((n_out + RPB - 1) / RPB);
    static const bool ts = [] { const char* v = std::getenv("STRATA_TSUM"); return v && v[0] == '1'; }();
    if (w_aux != nullptr) {   // S26 STRATA_LFUSE: + one aux row block
#define S26_AUX(TSV) \
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux); \
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, TSV, true><<<nb + 1, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
        if (ts) { S26_AUX(true) } else { S26_AUX(false) }
#undef S26_AUX
        return;
    }
    if (ts) {
        if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        else bf16_f32_mmvf_rows_kernel<B, 8, RPB, true><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
        return;
    }
    if (n_tok <= 4) bf16_f32_mmvf_rows_kernel<B, 4, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
    else bf16_f32_mmvf_rows_kernel<B, 8, RPB><<<nb, B, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok);
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

}  // namespace

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (!rows || n_out < 64 || n_tok < 2 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int ni = (int) n_in, no = (int) n_out;
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi_aux launch: ") + cudaGetErrorString(result));
    return true;
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok == 1 && ldy >= n_out) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    if (n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        w == nullptr || y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: 1..8 rows, even n_in/ldx, aligned pointers");
    const cudaStream_t st = (cudaStream_t) stream;
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (rows && n_out >= 64) {
        const int ni = (int) n_in, no = (int) n_out;
        switch (mmvf_block_size(n_in)) {
            case 32: launch_rows<32>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 64: launch_rows<64>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 96: launch_rows<96>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 128: launch_rows<128>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 160: launch_rows<160>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 192: launch_rows<192>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            case 224: launch_rows<224>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
            default: launch_rows<256>(x, ldx, w, y, ldy, ni, no, n_tok, st); break;
        }
        const cudaError_t result = cudaGetLastError();
        if (result != cudaSuccess)
            throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
        return;
    }
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        case 1: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 1, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi launch: ") + cudaGetErrorString(result));
}

// SPEC-router-fuse step 1: the three look-ahead projections in one launch.  Block (d * n_out + row) computes row `row` of dist d's
// matrix for NT tokens with bf16_f32_mmvf_multi_kernel's arithmetic (the same pairs, the same two ordered FMAs per pair and token,
// the same warp and block sums); the PDL prefetch is the only thing left out (no programmatic launch here).
template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi3_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w0,
                                            const uint16_t* __restrict__ w1, const uint16_t* __restrict__ w2, uint32_t live,
                                            const uint32_t* live_dev, float* __restrict__ y, int64_t ldy, int64_t ldy_d, int n_in,
                                            int n_out, int n_tok) {
    const int d = (int) blockIdx.x / n_out;
    const int row = (int) blockIdx.x - d * n_out;
    // live_dev (STRATA_LA_NEED: a device word the host sets before each window): the dists this window needs, ANDed with the
    // capture-time mask.  A dist whose bit is 0 exits here at once, so its rows cost no more than the launch.
    const uint32_t live_now = live_dev != nullptr ? (live & *live_dev) : live;
    if (((live_now >> d) & 1u) == 0u) return;   // uniform across the block
    const uint16_t* wd = d == 0 ? w0 : (d == 1 ? w1 : w2);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(wd + (size_t) row * n_in);
    const int t = threadIdx.x;
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float wa = f32_from_bf16((uint16_t) weight), wb = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
            acc[k] = __fmaf_rn(wa, input.x, acc[k]);
            acc[k] = __fmaf_rn(wb, input.y, acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k) y[(size_t) d * ldy_d + (size_t) k * ldy + row] = acc[k];
}

bool bf16_gemv_fp32_mmvf_multi3(const float* x, int64_t ldx, const uint16_t* const w[3], uint32_t live, float* y, int64_t ldy,
                                int64_t ldy_d, int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    return bf16_gemv_fp32_mmvf_multi3_need(x, ldx, w, live, nullptr, y, ldy, ldy_d, n_in, n_out, n_tok, stream);
}

bool bf16_gemv_fp32_mmvf_multi3_need(const float* x, int64_t ldx, const uint16_t* const w[3], uint32_t live, const uint32_t* live_dev,
                                     float* y, int64_t ldy, int64_t ldy_d, int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    static const bool rows = [] { const char* v = std::getenv("STRATA_MMVF_ROWS"); return v && v[0] == '1'; }();
    if (rows || live == 0u || n_tok < 1 || n_tok > 8 || n_in <= 0 || (n_in & 1) != 0 || n_out <= 0 || (ldx & 1) != 0 || x == nullptr ||
        y == nullptr || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || n_in > 0x7fffffff)
        return false;
    for (int d = 0; d < 3; ++d)
        if (((live >> d) & 1u) != 0u && w[d] == nullptr) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned nb = (unsigned) (3 * n_out);
    const uint16_t* w0 = w[0] != nullptr ? w[0] : (w[1] != nullptr ? w[1] : w[2]);   // (a dead dist's pointer is never read)
    const uint16_t* w1 = w[1] != nullptr ? w[1] : w0;
    const uint16_t* w2 = w[2] != nullptr ? w[2] : w0;
    const int ni = (int) n_in, no = (int) n_out;
#define STRATA_MMVF3_NT(B, NTV) \
    case NTV: bf16_f32_mmvf_multi3_kernel<B, NTV><<<nb, B, 0, st>>>(x, ldx, w0, w1, w2, live, live_dev, y, ldy, ldy_d, ni, no, n_tok); break
#define STRATA_MMVF3_B(B) \
    case B: switch (n_tok) { STRATA_MMVF3_NT(B, 1); STRATA_MMVF3_NT(B, 2); STRATA_MMVF3_NT(B, 3); STRATA_MMVF3_NT(B, 4); \
                             STRATA_MMVF3_NT(B, 5); STRATA_MMVF3_NT(B, 6); STRATA_MMVF3_NT(B, 7); STRATA_MMVF3_NT(B, 8); } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF3_B(32); STRATA_MMVF3_B(64); STRATA_MMVF3_B(96); STRATA_MMVF3_B(128);
        STRATA_MMVF3_B(160); STRATA_MMVF3_B(192); STRATA_MMVF3_B(224); STRATA_MMVF3_B(256);
    }
#undef STRATA_MMVF3_B
#undef STRATA_MMVF3_NT
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi3 launch: ") + cudaGetErrorString(result));
    return true;
}

// STRATA_LA_GEMV_Q8 (opt-in): the router GEMV on an 8-bit copy of the router.  router_q8_quant_k: one block per output row, the row's
// scale = max|w| / kQ8Max, q = round(w / scale) clamped to +-kQ8Max (the symmetric int8 range; -128 is unused).  The GEMV reads four
// int8 per 32-bit word and sums q * x in fp32, then multiplies the row's sum by its scale (the scale is per row, so it factors out).
constexpr int kQ8Max = 127;      // the largest magnitude of a signed 8-bit value
constexpr int kQ8Block = 256;    // the quantizer's threads per row (a power of two: the reduction halves it)
constexpr int kQ8Word = (int) sizeof(uint32_t) / (int) sizeof(int8_t);   // int8 values per 32-bit word read by the GEMV
__global__ void router_q8_quant_k(const uint16_t* __restrict__ w, int8_t* __restrict__ q, float* __restrict__ scale, int n_in) {
    extern __shared__ float s_amax[];   // kQ8Block floats
    const int row = (int) blockIdx.x;
    const uint16_t* wr = w + (size_t) row * n_in;
    float m = 0.0f;
    for (int i = (int) threadIdx.x; i < n_in; i += kQ8Block) m = fmaxf(m, fabsf(f32_from_bf16(wr[i])));
    s_amax[threadIdx.x] = m;
    __syncthreads();
    for (int s = kQ8Block / 2; s > 0; s >>= 1) {
        if ((int) threadIdx.x < s) s_amax[threadIdx.x] = fmaxf(s_amax[threadIdx.x], s_amax[threadIdx.x + s]);
        __syncthreads();
    }
    const float sc = s_amax[0] / (float) kQ8Max;
    if (threadIdx.x == 0) scale[row] = sc;
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    int8_t* qr = q + (size_t) row * n_in;
    for (int i = (int) threadIdx.x; i < n_in; i += kQ8Block) {
        const float v = fminf(fmaxf(rintf(f32_from_bf16(wr[i]) * inv), (float) -kQ8Max), (float) kQ8Max);
        qr[i] = (int8_t) (int) v;
    }
}
bool router_q8_quantize(const uint16_t* w, int8_t* q, float* scale, int64_t n_in, int64_t n_out, void* stream) {
    if (w == nullptr || q == nullptr || scale == nullptr || n_in <= 0 || n_out <= 0 || n_in > std::numeric_limits<int>::max() ||
        n_out > std::numeric_limits<int>::max() || n_in % kQ8Word != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    router_q8_quant_k<<<(unsigned) n_out, kQ8Block, kQ8Block * sizeof(float), st>>>(w, q, scale, (int) n_in);
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("router_q8_quantize launch: ") + cudaGetErrorString(result));
    return true;
}
// the int8 multi3 GEMV: the bf16 multi3 kernel's grid, live masks, reduction and output layout, on the int8 rows
template <int BLOCK_SIZE, int NT>
__global__ void q8_f32_mmvf_multi3_kernel(const float* __restrict__ x, int64_t ldx, const int8_t* __restrict__ w0, const int8_t* __restrict__ w1,
                                          const int8_t* __restrict__ w2, const float* __restrict__ s0, const float* __restrict__ s1,
                                          const float* __restrict__ s2, uint32_t live, const uint32_t* live_dev, float* __restrict__ y,
                                          int64_t ldy, int64_t ldy_d, int n_in, int n_out, int n_tok) {
    const int d = (int) blockIdx.x / n_out;
    const int row = (int) blockIdx.x - d * n_out;
    const uint32_t live_now = live_dev != nullptr ? (live & *live_dev) : live;
    if (((live_now >> d) & 1u) == 0u) return;   // uniform across the block
    const int8_t* wd = d == 0 ? w0 : (d == 1 ? w1 : w2);
    const float sc = d == 0 ? s0[row] : (d == 1 ? s1[row] : s2[row]);
    const uint32_t* words = reinterpret_cast<const uint32_t*>(wd + (size_t) row * n_in);
    const int t = threadIdx.x;
    __shared__ float partials[NT][32];
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) partials[k][t] = 0.0f;
    }
    __syncthreads();
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    const int n_words = n_in / kQ8Word;
    for (int wi = t; wi < n_words; wi += BLOCK_SIZE) {
        const uint32_t word = __ldg(words + wi);
#pragma unroll
        for (int j = 0; j < kQ8Word; ++j) {
            const float v = (float) (int8_t) (word >> (j * CHAR_BIT));
            const int i = kQ8Word * wi + j;
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = __fmaf_rn(v, __ldg(x + (size_t) k * ldx + i), acc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[k][t / 32] = acc[k];
        __syncthreads();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(partials[k][t]);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k) y[(size_t) d * ldy_d + (size_t) k * ldy + row] = sc * acc[k];
}

bool bf16_gemv_fp32_mmvf_multi3_q8_need(const float* x, int64_t ldx, const int8_t* const wq[3], const float* const ws[3], uint32_t live,
                                        const uint32_t* live_dev, float* y, int64_t ldy, int64_t ldy_d, int64_t n_in, int64_t n_out,
                                        int n_tok, void* stream) {
    if (live == 0u || n_tok < 1 || n_tok > 8 || n_in <= 0 || n_in % kQ8Word != 0 || n_out <= 0 || x == nullptr || y == nullptr ||
        n_in > std::numeric_limits<int>::max() || n_out > std::numeric_limits<int>::max())
        return false;
    for (int d = 0; d < 3; ++d)
        if (((live >> d) & 1u) != 0u && (wq[d] == nullptr || ws[d] == nullptr)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned nb = (unsigned) (3 * n_out);
    const int8_t* q0 = wq[0] != nullptr ? wq[0] : (wq[1] != nullptr ? wq[1] : wq[2]);   // (a dead dist's pointer is never read)
    const int8_t* q1 = wq[1] != nullptr ? wq[1] : q0;
    const int8_t* q2 = wq[2] != nullptr ? wq[2] : q0;
    const float* s0 = ws[0] != nullptr ? ws[0] : (ws[1] != nullptr ? ws[1] : ws[2]);
    const float* s1 = ws[1] != nullptr ? ws[1] : s0;
    const float* s2 = ws[2] != nullptr ? ws[2] : s0;
    const int ni = (int) n_in, no = (int) n_out;
#define STRATA_Q8MMVF3_NT(B, NTV) \
    case NTV: q8_f32_mmvf_multi3_kernel<B, NTV><<<nb, B, 0, st>>>(x, ldx, q0, q1, q2, s0, s1, s2, live, live_dev, y, ldy, ldy_d, ni, no, n_tok); break
#define STRATA_Q8MMVF3_B(B) \
    case B: switch (n_tok) { STRATA_Q8MMVF3_NT(B, 1); STRATA_Q8MMVF3_NT(B, 2); STRATA_Q8MMVF3_NT(B, 3); STRATA_Q8MMVF3_NT(B, 4); \
                             STRATA_Q8MMVF3_NT(B, 5); STRATA_Q8MMVF3_NT(B, 6); STRATA_Q8MMVF3_NT(B, 7); STRATA_Q8MMVF3_NT(B, 8); } break
    switch (mmvf_block_size(n_in)) {
        STRATA_Q8MMVF3_B(32); STRATA_Q8MMVF3_B(64); STRATA_Q8MMVF3_B(96); STRATA_Q8MMVF3_B(128);
        STRATA_Q8MMVF3_B(160); STRATA_Q8MMVF3_B(192); STRATA_Q8MMVF3_B(224); STRATA_Q8MMVF3_B(256);
    }
#undef STRATA_Q8MMVF3_B
#undef STRATA_Q8MMVF3_NT
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf_multi3_q8 launch: ") + cudaGetErrorString(result));
    return true;
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || (n_in & 1) != 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive even n_in and positive n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0)
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    const cudaStream_t st = (cudaStream_t) stream;
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("bf16_gemv_fp32_mmvf launch: ") + cudaGetErrorString(result));
}



void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    // columns contiguous: the existing multi-row kernel (weight read once, each output bitwise its one-row call),
    // up to 8 rows per launch
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = ncols - c0 < 8 ? ncols - c0 : 8;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
    }
}

}  // namespace strata::kernels
