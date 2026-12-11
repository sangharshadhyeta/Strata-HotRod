// src/kernels/cuda/loop_own_row.cu - per-row measurements for STRATA_LOOP_SKIP=measure (the own-delta size and the router margin).
// Measurement only: the kernels read their inputs and add into their own sums; nothing they read is written.  Each row t of a call adds
// to acc[3t] (a value sum), acc[3t+1] (a second sum) and acc[3t+2] (1: the row was measured).  The caller zeroes acc before a window, so a
// row with a count of 0 was not measured in that window.
#include "strata/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::kernels {

namespace {

// The logical reduction width: 256 lanes, fixed.  Lane l sums the row's elements j = l, l + 256, ..., and the lanes are then combined by a
// tree of halves.  That order is the same whatever block the device runs, so the sums do not depend on the device.  The physical block
// (row_block) only decides how many threads share the 256 lanes.  256 is the width the sums were first taken at; it is a fixed order, not
// a tuned size.
constexpr int kLanes = 256;

// The physical block for a row of dim values: the largest power of two no bigger than the device's threads per block, the logical width and
// the row length.  A device whose attribute cannot be read runs the logical width (the sums are the same either way).
int row_block(int dim) {
    int dev = 0;
    int maxt = kLanes;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&maxt, cudaDevAttrMaxThreadsPerBlock, dev) != cudaSuccess) {
        (void) cudaGetLastError();   // the failed query must not surface as the launch's error
        maxt = kLanes;
    }
    const int cap = std::min(std::min(kLanes, maxt), dim);
    int b = 1;
    while (b * 2 <= cap) b *= 2;
    return b;
}

// One block per row t: acc[3t] += sum delta^2, acc[3t+1] += sum base^2 (the delta and the residual it is added to), acc[3t+2] += 1.
__global__ void own_row_ratio_k(const float* __restrict__ delta, const float* __restrict__ base, int dim, double* __restrict__ acc) {
    const int t = blockIdx.x;
    const float* dr = delta + (size_t) t * (size_t) dim;
    const float* br = base + (size_t) t * (size_t) dim;
    __shared__ double s1[kLanes], s2[kLanes];
    for (int lane = threadIdx.x; lane < kLanes; lane += blockDim.x) {
        double sd = 0.0, sb = 0.0;
        for (int j = lane; j < dim; j += kLanes) {
            const double a = (double) dr[j], b = (double) br[j];
            sd += a * a;
            sb += b * b;
        }
        s1[lane] = sd;
        s2[lane] = sb;
    }
    __syncthreads();
    for (int s = kLanes / 2; s > 0; s >>= 1) {
        for (int i = threadIdx.x; i < s; i += blockDim.x) {
            s1[i] += s1[i + s];
            s2[i] += s2[i + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        acc[3 * t] += s1[0];
        acc[3 * t + 1] += s2[0];
        acc[3 * t + 2] += 1.0;
    }
}

// One block of one thread per row t: acc[3t] += w[t*K] - w[t*K+1], the router's top-1 minus top-2 weight.  The router writes its K ranks in
// descending order (router_top10: the stable descending argsort), so rank 0 and rank 1 are the two largest weights of the row.
__global__ void row_margin_k(const float* __restrict__ w, int K, double* __restrict__ acc) {
    const int t = blockIdx.x;
    if (threadIdx.x != 0) return;
    const float w0 = w[(size_t) t * (size_t) K];
    const float w1 = K > 1 ? w[(size_t) t * (size_t) K + 1] : 0.0f;
    acc[3 * t] += (double) (w0 - w1);
    acc[3 * t + 2] += 1.0;
}

}  // namespace

void loop_own_row_ratio(const float* delta, const float* base, int dim, int nt, double* acc, void* stream) {
    if (!delta || !base || !acc || dim < 1 || nt < 1) throw std::invalid_argument("loop_own_row_ratio: bad arguments");
    own_row_ratio_k<<<(unsigned) nt, row_block(dim), 0, static_cast<cudaStream_t>(stream)>>>(delta, base, dim, acc);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("loop_own_row_ratio: ") + cudaGetErrorString(error));
}

void loop_row_margin(const float* w, int K, int nt, double* acc, void* stream) {
    if (!w || !acc || K < 1 || nt < 1) throw std::invalid_argument("loop_row_margin: bad arguments");
    row_margin_k<<<(unsigned) nt, 1, 0, static_cast<cudaStream_t>(stream)>>>(w, K, acc);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("loop_row_margin: ") + cudaGetErrorString(error));
}

}  // namespace strata::kernels
