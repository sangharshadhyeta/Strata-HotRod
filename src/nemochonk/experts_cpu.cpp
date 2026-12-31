// src/nemochonk/experts_cpu.cpp - the routed-expert CPU pool (AVX2 i-quant rows, Q8_K activations).
#include "strata/nemochonk/experts_cpu.hpp"

#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include <omp.h>

namespace strata::nemochonk {
using strata::kernels::cpu::ExpertPool;

// The existing HotRod pool pins workers, lets the host participate and
// shares the same epoch/park protocol as Qwen. Partition row work into
// bounded jobs, so even a large prompt does not publish tens of thousands
// of tiny atomics. The optional OpenMP arm remains for comparison.
template<class F> static void dispatch(ExpertPool* pool, int threads, int n, const F& fn) {
    if (n <= 0) return;
    if (pool) {
        const int jobs = std::min(n, std::max(1, threads * 4));
        pool->run_indexed(jobs, [&](int job) {
            const int begin = (int)((int64_t)n * job / jobs);
            const int end = (int)((int64_t)n * (job + 1) / jobs);
            for (int i = begin; i < end; ++i) fn(i);
        }, std::max(0, threads - 1));
    } else {
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int i = 0; i < n; ++i) fn(i);
    }
}


// Reuse decoded IQ weights across prompt rows routed to the same expert. Keep the original
// singleton path for decode; all intermediate/output arrays retain their original task order.
static void run_grouped(const CpuExperts& e, const float* latent, const int32_t* tok, const int32_t* ids,
                        float* parts, int tasks, int threads, uint32_t* aq, uint32_t* fq, float* ff, ExpertPool* pool) {
    namespace KC = strata::kernels::cpu;
    const int lat = e.latent, nff = e.ff;
    const size_t aq_stride = (size_t)(lat / 256) * 73, fq_stride = (size_t)(nff / 256) * 73;
    constexpr int up_chunk = 128, dn_chunk = 48, max_cols = 4;
    const int up_pieces = (nff + up_chunk - 1) / up_chunk, dn_pieces = (lat + dn_chunk - 1) / dn_chunk;
    std::vector<int> order((size_t)tasks);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return ids[a] < ids[b]; });
    struct Group { int start, n; };
    std::vector<Group> groups;
    for (int i = 0; i < tasks;) {
        int n = 1;
        while (i + n < tasks && n < max_cols && ids[order[i + n]] == ids[order[i]]) ++n;
        groups.push_back({i, n});
        i += n;
    }
    const int ng = (int)groups.size();
    // Token-major miss list: each token's latent activation is identical
    // for all routed experts. Quantize it once, then share the read-only
    // Q8_K row across the expert tasks (as the HotRod native pool does).
    std::vector<int> qrow((size_t)tasks);
    for (int i = 0; i < tasks; ++i)
        qrow[i] = i > 0 && tok[i] == tok[i - 1] ? qrow[i - 1] : i;
    if (threads < 1) threads = 1;
    dispatch(pool, threads, tasks, [&](int i) {
        if (qrow[i] == i)
            KC::q8k_quant_avx2(latent + (size_t)tok[i] * lat, aq + (size_t)i * aq_stride, lat);
    });
    // Enough independent groups: keep each intermediate on its worker and
    // remove two global barriers. The same rows, quantizer and activation
    // are used as the row-split fallback for smaller batches.
    if (pool && ng >= 2 * threads) {
        dispatch(pool, threads, ng, [&](int p) {
            const Group g = groups[p];
            const int ex = ids[order[g.start]];
            const void* acts[max_cols];
            float* outs[max_cols];
            for (int j = 0; j < g.n; ++j) {
                const int i = order[g.start + j];
                acts[j] = aq + (size_t)qrow[i] * aq_stride;
                outs[j] = ff + (size_t)i * nff;
            }
            KC::iq256_rows(e.up_type, e.up + (size_t)ex * e.up_stride, e.up_row, lat, acts, g.n, outs, 0, nff);
            for (int j = 0; j < g.n; ++j) {
                const int i = order[g.start + j];
                for (int r = 0; r < nff; ++r) {
                    const float v = outs[j][r] > 0.f ? outs[j][r] : 0.f;
                    const float c = 16.f * std::tanh(v * 0.0625f);
                    outs[j][r] = c * c;
                }
                KC::q8k_quant_avx2(outs[j], fq + (size_t)i * fq_stride, nff);
                acts[j] = fq + (size_t)i * fq_stride;
                outs[j] = parts + (size_t)i * lat;
            }
            KC::iq256_rows(e.down_type, e.down + (size_t)ex * e.down_stride, e.down_row, nff, acts, g.n, outs, 0, lat);
        });
        return;
    }
    dispatch(pool, threads, ng * up_pieces, [&](int p) {
            const Group g = groups[p / up_pieces];
            const int r0 = (p % up_pieces) * up_chunk, r1 = std::min(r0 + up_chunk, nff);
            const int ex = ids[order[g.start]];
            const void* acts[max_cols];
            float* outs[max_cols];
            for (int j = 0; j < g.n; ++j) {
                const int i = order[g.start + j];
                acts[j] = aq + (size_t)qrow[i] * aq_stride;
                outs[j] = ff + (size_t)i * nff;
            }
            KC::iq256_rows(e.up_type, e.up + (size_t)ex * e.up_stride, e.up_row, lat, acts, g.n, outs, r0, r1);
            for (int j = 0; j < g.n; ++j)
                for (int r = r0; r < r1; ++r) {
                    const float v = outs[j][r] > 0.f ? outs[j][r] : 0.f;
                    const float c = 16.f * std::tanh(v * 0.0625f);
                    outs[j][r] = c * c;
                }
        });
    dispatch(pool, threads, tasks, [&](int i) {
        KC::q8k_quant_avx2(ff + (size_t)i * nff, fq + (size_t)i * fq_stride, nff);
    });
    dispatch(pool, threads, ng * dn_pieces, [&](int p) {
            const Group g = groups[p / dn_pieces];
            const int r0 = (p % dn_pieces) * dn_chunk, r1 = std::min(r0 + dn_chunk, lat);
            const int ex = ids[order[g.start]];
            const void* acts[max_cols];
            float* outs[max_cols];
            for (int j = 0; j < g.n; ++j) {
                const int i = order[g.start + j];
                acts[j] = fq + (size_t)i * fq_stride;
                outs[j] = parts + (size_t)i * lat;
            }
            KC::iq256_rows(e.down_type, e.down + (size_t)ex * e.down_stride, e.down_row, nff, acts, g.n, outs, r0, r1);
        });
}

// Each task k: expert ids[k] applied to latent row tok[k] (an index into latent's rows of `latent` floats); the
// result goes to parts + k * latent (unweighted).  One OpenMP region for all tasks, so a prompt chunk's per-token
// misses of a layer share one fork/join instead of one per token.
void run_cpu_experts_list(const CpuExperts& e, const float* latent, const int32_t* tok, const int32_t* ids,
                          float* parts, int tasks, int threads, uint32_t* aq, uint32_t* fq, float* ff, ExpertPool* pool) {
    namespace KC = strata::kernels::cpu;
    if (tasks <= 0) return;
    // The tasks from native prefill are ordered by token; decode never enters this path.
    if (tok[0] != tok[tasks - 1]) {
        run_grouped(e, latent, tok, ids, parts, tasks, threads, aq, fq, ff, pool);
        return;
    }
    const int lat = e.latent, nff = e.ff;
    const size_t fq_stride = (size_t)(nff / 256) * 73;
    const int up_chunk = 128;   // rows per (task, chunk) piece of the up projection (4096 x 768 = 32 x 98K weights)
    const int dn_chunk = 48;    // rows per (task, chunk) piece of the down projection (768 x 4096 = 16 x 196K weights)
    const int up_pieces = (nff + up_chunk - 1) / up_chunk;
    const int dn_pieces = (lat + dn_chunk - 1) / dn_chunk;
    if (threads < 1) threads = 1;
    // Singleton token: one shared quantized row, no redundant quantization
    // or OpenMP barrier before the row-split up projection.
    KC::q8k_quant_avx2(latent + (size_t)tok[0] * lat, aq, lat);
        // 2. up projection + relu2, pieces of rows so the experts spread over the pool
    dispatch(pool, threads, tasks * up_pieces, [&](int p) {
            const int i = p / up_pieces;
            const int r0 = (p % up_pieces) * up_chunk;
            const int r1 = r0 + up_chunk < nff ? r0 + up_chunk : nff;
            const int ex = ids[i];
            const void* act = aq;
            float* out = ff + (size_t)i * nff;
            KC::iq256_rows(e.up_type, e.up + (size_t)ex * e.up_stride, e.up_row, lat, &act, 1, &out, r0, r1);
            for (int r = r0; r < r1; ++r) {
                const float v = out[r] > 0.f ? out[r] : 0.f;
                const float c = 16.f * std::tanh(v * 0.0625f);
                out[r] = c * c;
            }
        });
        // 3. Q8_K activations of the expert hidden rows
    dispatch(pool, threads, tasks, [&](int i) {
            KC::q8k_quant_avx2(ff + (size_t)i * nff, fq + (size_t)i * fq_stride, nff);
        });
        // 4. down projection straight into parts
    dispatch(pool, threads, tasks * dn_pieces, [&](int p) {
            const int i = p / dn_pieces;
            const int r0 = (p % dn_pieces) * dn_chunk;
            const int r1 = r0 + dn_chunk < lat ? r0 + dn_chunk : lat;
            const int ex = ids[i];
            const void* act = fq + (size_t)i * fq_stride;
            float* dst = parts + (size_t)i * lat;
            float* outp = dst;
            KC::iq256_rows(e.down_type, e.down + (size_t)ex * e.down_stride, e.down_row, nff, &act, 1, &outp, r0, r1);
        });
}

void run_cpu_experts(const CpuExperts& e, const float* latent, const int32_t* ids, float* parts,
                     int T, int threads, uint32_t* aq, uint32_t* fq, float* ff, ExpertPool* pool) {
    const int tasks = T * e.topk;
    if (tasks <= 0) return;
    int32_t stack_tok[256];
    if (tasks <= 256) {
        for (int i = 0; i < tasks; ++i) stack_tok[i] = i / e.topk;
        run_cpu_experts_list(e, latent, stack_tok, ids, parts, tasks, threads, aq, fq, ff, pool);
        return;
    }
    std::vector<int32_t> tok((size_t)tasks);
    for (int i = 0; i < tasks; ++i) tok[(size_t)i] = i / e.topk;
    run_cpu_experts_list(e, latent, tok.data(), ids, parts, tasks, threads, aq, fq, ff, pool);
}

}  // namespace strata::nemochonk
