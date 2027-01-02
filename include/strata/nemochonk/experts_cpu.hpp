// include/strata/nemochonk/experts_cpu.hpp - the routed-expert CPU pool of the NemoChonk engine.
// In its own C++ translation unit (not engine.cu) so the OpenMP flags reach it: nvcc does not take
// -fopenmp for a .cu, and the pragma would be silently dropped (single-threaded experts, ~10x slower).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu { class ExpertPool; }
namespace strata::nemochonk {

struct CpuExperts {
    const uint8_t* up = nullptr;   // mapped GGUF, 512 experts, `up_stride` bytes apart
    int up_type = -1;
    size_t up_row = 0, up_stride = 0;
    const uint8_t* down = nullptr;
    int down_type = -1;
    size_t down_row = 0, down_stride = 0;
    int latent = 768, ff = 4096, topk = 10;
    // per expert id (a RAM tier holds some of them elsewhere); null: up/down + id * stride
    const uint8_t* const* up_of = nullptr;
    const uint8_t* const* down_of = nullptr;
    const uint8_t* up_at(int ex) const { return up_of ? up_of[ex] : up + (size_t) ex * up_stride; }
    const uint8_t* down_at(int ex) const { return down_of ? down_of[ex] : down + (size_t) ex * down_stride; }
};

/// The routed experts of one MoE layer for T tokens (persistent HotRod pool or OpenMP fallback):
///   latent [T][latent]  (host), ids [T*topk]
///   parts [T*topk][latent] <- down(relu2(up(latent)))   (host, unweighted; the caller applies the router weights)
/// scratch: aq [T*topk][latent/256*73] u32, fq [T*topk][ff/256*73] u32, ff [T*topk][ff] float.
void run_cpu_experts(const CpuExperts& e, const float* latent, const int32_t* ids, float* parts,
                     int T, int threads, uint32_t* aq, uint32_t* fq, float* ff, strata::kernels::cpu::ExpertPool* pool = nullptr);

/// A general task list, using the persistent pool or OpenMP fallback: task k applies expert ids[k] to latent row tok[k]
/// (an index into latent's rows) and writes parts + k * latent.  A prompt chunk's misses of a layer, whose
/// per-token lists have different lengths, go through this in one call.
void run_cpu_experts_list(const CpuExperts& e, const float* latent, const int32_t* tok, const int32_t* ids,
                          float* parts, int tasks, int threads, uint32_t* aq, uint32_t* fq, float* ff, strata::kernels::cpu::ExpertPool* pool = nullptr);

}  // namespace strata::nemochonk
