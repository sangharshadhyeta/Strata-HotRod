// src/kernels/cuda/qdh_row_apply.cu - QDH phase 2, step M5: the donor row on the decode path (see the header for the arithmetic).
#include "strata/kernels/qdh_row_apply.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int kThreads = 256;

// One block per window row.  The rows with g == 0 return before any write (no compute, no add).  Shared memory: q [Q] (then ye - b_in
// [Q], once h is done), h [F].  Every thread of the block reads the same g, so the early return is uniform.
__global__ void k_qdh_row_apply(QdhRowArgs a) {
    const int t = (int) blockIdx.x;
    if (t >= a.n) return;
    const int tid = (int) threadIdx.x;
    const int bd = (int) blockDim.x;
    if (tid == 0) atomicAdd(a.counters + 1, 1u);                       // rows seen
    const float g = a.g[t];
    if (g == 0.0f) return;                                             // g = 0: untouched (never + 0 * y)
    __shared__ int s_slot;                                             // the dump slot of this row (-1: none)
    if (tid == 0) {
        atomicAdd(a.counters, 1u);                                     // rows applied
        const unsigned s = a.dump_n != nullptr ? atomicAdd(a.dump_n, 1u) : 0u;
        s_slot = (a.dump_n != nullptr && s < (unsigned) a.dump_slots) ? (int) s : -1;
    }

    extern __shared__ float sm[];
    float* q = sm;                 // [Q]
    float* h = sm + a.Q;           // [F]
    const float* xr = a.x + (size_t) t * a.H;

    // q = (x - fwd_in) @ fwd_W + fwd_out
    for (int j = tid; j < a.Q; j += bd) {
        float acc = a.fwd_out[j];
        for (int i = 0; i < a.H; ++i) acc += (xr[i] - a.fwd_in[i]) * a.fwd_W[(size_t) i * a.Q + j];
        q[j] = acc;
    }
    __syncthreads();
    if (s_slot >= 0)   // dump: the row's input
        for (int i = tid; i < a.H; i += bd) a.dump_x[(size_t) s_slot * a.H + i] = xr[i];

    // h = silu(gate q) * (up q), silu(s) = s / (1 + exp(-s))
    for (int f = tid; f < a.F; f += bd) {
        const float* gr = a.gate + (size_t) f * a.Q;
        const float* ur = a.up + (size_t) f * a.Q;
        float s = 0.0f, u = 0.0f;
        for (int j = 0; j < a.Q; ++j) {
            s += q[j] * gr[j];
            u += q[j] * ur[j];
        }
        h[f] = s / (1.0f + expf(-s)) * u;
    }
    __syncthreads();

    // q is free now: q = ye - bwd_in, ye = down h
    for (int j = tid; j < a.Q; j += bd) {
        const float* dr = a.down + (size_t) j * a.F;
        float s = 0.0f;
        for (int f = 0; f < a.F; ++f) s += h[f] * dr[f];
        q[j] = s - a.bwd_in[j];
    }
    __syncthreads();

    // y = q @ bwd_W + bwd_out;  bo[t] += g * (y - routed[t])   (each thread owns its output columns)
    for (int i = tid; i < a.H; i += bd) {
        float acc = a.bwd_out[i];
        for (int j = 0; j < a.Q; ++j) acc += q[j] * a.bwd_W[(size_t) j * a.H + i];
        const size_t at = (size_t) t * a.H + i;
        if (s_slot >= 0) {   // dump: the routed part and the unweighted y of this row
            a.dump_r[(size_t) s_slot * a.H + i] = a.routed[at];
            a.dump_y[(size_t) s_slot * a.H + i] = acc;
        }
        a.bo[at] += g * (acc - a.routed[at]);
    }
}

}  // namespace

void qdh_row_apply(const QdhRowArgs& a, void* stream) {
    if (a.x == nullptr || a.bo == nullptr || a.routed == nullptr || a.g == nullptr || a.counters == nullptr || a.fwd_W == nullptr ||
        a.fwd_in == nullptr || a.fwd_out == nullptr || a.bwd_W == nullptr || a.bwd_in == nullptr || a.bwd_out == nullptr ||
        a.gate == nullptr || a.up == nullptr || a.down == nullptr)
        return;
    if (a.n <= 0 || a.H <= 0 || a.Q <= 0 || a.F <= 0) return;
    const size_t smem = (size_t) (a.Q + a.F) * sizeof(float);
    k_qdh_row_apply<<<(unsigned) a.n, kThreads, smem, static_cast<cudaStream_t>(stream)>>>(a);
}

}  // namespace strata::kernels
