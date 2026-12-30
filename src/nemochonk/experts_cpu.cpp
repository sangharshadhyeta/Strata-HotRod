// src/nemochonk/experts_cpu.cpp - the routed-expert CPU pool (AVX2 i-quant rows, Q8_K activations).
#include "strata/nemochonk/experts_cpu.hpp"

#include "strata/kernels/cpu/iq_avx2.hpp"

#include <cmath>

#include <omp.h>

namespace strata::nemochonk {

void run_cpu_experts(const CpuExperts& e, const float* latent, const int32_t* ids, const float* wts, float* parts,
                     int T, int threads, uint32_t* aq, uint32_t* fq, float* ff) {
    namespace KC = strata::kernels::cpu;
    const int tasks = T * e.topk;
    const int lat = e.latent, nff = e.ff;
    const size_t aq_stride = (size_t)(lat / 256) * 73;
    const size_t fq_stride = (size_t)(nff / 256) * 73;
    const int up_chunk = 256;   // rows per (task, chunk) piece of the up projection
    const int dn_chunk = 128;   // rows per (task, chunk) piece of the down projection
    const int up_pieces = (nff + up_chunk - 1) / up_chunk;
    const int dn_pieces = (lat + dn_chunk - 1) / dn_chunk;
    if (threads < 1) threads = 1;

#pragma omp parallel num_threads(threads)
    {
        // 1. Q8_K activations of the latent rows
#pragma omp for schedule(static)
        for (int i = 0; i < tasks; ++i) {
            const int t = i / e.topk;
            KC::q8k_quant_avx2(latent + (size_t)t * lat, aq + (size_t)i * aq_stride, lat);
        }
        // 2. up projection + relu2, pieces of rows so 10 experts spread over the pool
#pragma omp for schedule(dynamic, 1)
        for (int p = 0; p < tasks * up_pieces; ++p) {
            const int i = p / up_pieces;
            const int r0 = (p % up_pieces) * up_chunk;
            const int r1 = r0 + up_chunk < nff ? r0 + up_chunk : nff;
            const int ex = ids[i];
            const void* act = aq + (size_t)i * aq_stride;
            float* out = ff + (size_t)i * nff;
            KC::iq256_rows(e.up_type, e.up + (size_t)ex * e.up_stride, e.up_row, lat, &act, 1, &out, r0, r1);
            for (int r = r0; r < r1; ++r) {
                const float v = out[r] > 0.f ? out[r] : 0.f;
                const float c = 16.f * std::tanh(v * 0.0625f);
                out[r] = c * c;
            }
        }
        // 3. Q8_K activations of the expert hidden rows
#pragma omp for schedule(static)
        for (int i = 0; i < tasks; ++i) {
            KC::q8k_quant_avx2(ff + (size_t)i * nff, fq + (size_t)i * fq_stride, nff);
        }
        // 4. down projection, scaled by the router weight straight into parts
#pragma omp for schedule(dynamic, 1)
        for (int p = 0; p < tasks * dn_pieces; ++p) {
            const int i = p / dn_pieces;
            const int r0 = (p % dn_pieces) * dn_chunk;
            const int r1 = r0 + dn_chunk < lat ? r0 + dn_chunk : lat;
            const int ex = ids[i];
            const float w = wts[i];
            const void* act = fq + (size_t)i * fq_stride;
            float* dst = parts + (size_t)i * lat;
            float* outp = dst;
            KC::iq256_rows(e.down_type, e.down + (size_t)ex * e.down_stride, e.down_row, nff, &act, 1, &outp, r0, r1);
            for (int r = r0; r < r1; ++r) dst[r] *= w;
        }
    }
}

}  // namespace strata::nemochonk
