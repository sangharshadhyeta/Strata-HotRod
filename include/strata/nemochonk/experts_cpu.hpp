// include/strata/nemochonk/experts_cpu.hpp - the routed-expert CPU pool of the NemoChonk engine.
// In its own C++ translation unit (not engine.cu) so the OpenMP flags reach it: nvcc does not take
// -fopenmp for a .cu, and the pragma would be silently dropped (single-threaded experts, ~10x slower).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nemochonk {

struct CpuExperts {
    const uint8_t* up = nullptr;   // mapped GGUF, 512 experts, `up_stride` bytes apart
    int up_type = -1;
    size_t up_row = 0, up_stride = 0;
    const uint8_t* down = nullptr;
    int down_type = -1;
    size_t down_row = 0, down_stride = 0;
    int latent = 768, ff = 4096, topk = 10;
};

/// The routed experts of one MoE layer for T tokens (one call = one OpenMP region):
///   latent [T][latent]  (host), ids [T*topk], wts [T*topk]
///   parts [T*topk][latent] <- wts * down(relu2(up(latent)))   (host; the caller sums over topk)
/// scratch: aq [T*topk][latent/256*73] u32, fq [T*topk][ff/256*73] u32, ff [T*topk][ff] float.
void run_cpu_experts(const CpuExperts& e, const float* latent, const int32_t* ids, const float* wts, float* parts,
                     int T, int threads, uint32_t* aq, uint32_t* fq, float* ff);

}  // namespace strata::nemochonk
