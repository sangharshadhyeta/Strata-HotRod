// src/core/mtp_indexer_parity_test.cpp - the drafter's sparse attention against its dense list (core/mtp.cpp, record_rest).
//
// The drafter's layer attends over `ids`: the identity list (dense) or, with the sparse indexer, the trunk's top-k selection
// of the draft row (qsa_block_scores + qsa_block_topk). The selection's width is qsa_selection_width(n_kv): min(n_kv,
// idx_top_k + idx_block - 1). So for n_kv <= width the top-k returns every cell in ascending order, which IS the identity
// list, and the two attention outputs must be bitwise equal. Above the width the selection must be a width-sized set of
// unique, ascending, in-range cells. Everything here is the trunk's kernels on the drafter's own K/V and indexer buffers;
// the geometry comes from the model's metadata fields (qsa_shapes), with the top-k read from g.idx_top_k, not a literal.
//
// Written with this change and not run by its author (no GPU work in that change). Exit status 0 is a pass.
#include "strata/core/geometry.hpp"
#include "strata/core/layout.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_failures = 0;

void expect(bool ok, const char* what, int64_t n) {
    if (ok) return;
    ++g_failures;
    std::fprintf(stderr, "FAIL n_kv=%lld: %s\n", (long long) n, what);
}

template <class T>
T* dev_alloc(size_t count) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, count * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc of %zu bytes failed\n", count * sizeof(T));
        std::exit(2);
    }
    cudaMemset(p, 0, count * sizeof(T));
    return p;
}

template <class T>
void to_dev(T* dst, const std::vector<T>& src) {
    cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice);
}

template <class T>
std::vector<T> to_host(const T* src, size_t count) {
    std::vector<T> out(count);
    cudaMemcpy(out.data(), src, count * sizeof(T), cudaMemcpyDeviceToHost);
    return out;
}

// One scenario: n_kv cells of random K/V and indexer keys, one draft query at the last cell. Returns after the checks.
void run_scenario(const strata::core::ModelGeometry& g, int64_t max_cells, int64_t n_kv, cudaStream_t st, std::mt19937& rng) {
    const k::QsaShapes s = strata::core::qsa_shapes(g);
    const int64_t NKV = s.n_head_kv, HD = s.head_dim, NH = s.n_head, ID = s.idx_dim, IQ = s.idx_n_head;
    const int64_t block = s.idx_block;
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    const int64_t max_blocks = max_cells / block + 2;     // qsa.hpp: the pooled rows the score kernel is given
    const int64_t cap = max_cells;                          // >= qsa_selection_width(n_kv): the drafter's cap_ is >= max_cells
    const int64_t width = k::qsa_selection_width(n_kv, s);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    auto draw = [&](size_t count) {
        std::vector<float> v(count);
        for (float& x : v) x = normal(rng);
        return v;
    };

    // ---- the drafter's K/V pools (fp16, paged, identity page table) and its indexer state, all on the device
    uint16_t* k_pool = dev_alloc<uint16_t>((size_t) pages * NKV * s.page_size * HD);
    uint16_t* v_pool = dev_alloc<uint16_t>((size_t) pages * NKV * s.page_size * HD);
    std::vector<int32_t> page_host((size_t) pages);
    for (int64_t p = 0; p < pages; ++p) page_host[(size_t) p] = (int32_t) p;
    int32_t* page_table = dev_alloc<int32_t>((size_t) pages);
    to_dev(page_table, page_host);
    float* tail = dev_alloc<float>((size_t) (block - 1) * ID);
    float* dead = dev_alloc<float>((size_t) ID);
    float* pooled = dev_alloc<float>((size_t) max_blocks * ID);
    int32_t* block_pos = dev_alloc<int32_t>(1);
    float* gamma = dev_alloc<float>((size_t) ID);
    to_dev(gamma, std::vector<float>((size_t) ID, 1.0f));
    const k::QsaIndexerBuffers ib{tail, dead, pooled, block_pos};

    // ---- one step row per cell (pos, n_kv, n_bid, width), uploaded once; the cells' K/V and raw indexer keys appended in order
    std::vector<int32_t> steps((size_t) n_kv * k::kStepCount);
    for (int64_t c = 0; c < n_kv; ++c) k::qsa_step_fill(&steps[(size_t) (c * k::kStepCount)], c, s);
    int32_t* steps_dev = dev_alloc<int32_t>(steps.size());
    to_dev(steps_dev, steps);
    float* raw_dev = dev_alloc<float>((size_t) n_kv * ID);
    to_dev(raw_dev, draw((size_t) n_kv * ID));
    k::native_qsa_indexer_append_steps(raw_dev, steps_dev + k::kStepPos, k::kStepCount, (int) n_kv, 0, gamma, 1e-6f, ib, s,
                                       max_cells, k::rope_scaling(), st);
    for (int64_t c = 0; c < n_kv; ++c) {
        float* kc = dev_alloc<float>((size_t) NKV * HD);
        float* vc = dev_alloc<float>((size_t) NKV * HD);
        to_dev(kc, draw((size_t) NKV * HD));
        to_dev(vc, draw((size_t) NKV * HD));
        int32_t* one = steps_dev + c * k::kStepCount;
        k::kv_append_step(k_pool, v_pool, page_table, one, kc, vc, s, st);
        cudaStreamSynchronize(st);
        cudaFree(kc);
        cudaFree(vc);
    }

    // ---- the draft row: its query and the cell it sits at (the last of the n_kv cells)
    int32_t* step_q = dev_alloc<int32_t>(k::kStepCount);
    std::vector<int32_t> row((size_t) k::kStepCount);
    k::qsa_step_fill(row.data(), n_kv - 1, s);
    to_dev(step_q, row);
    float* q_idx = dev_alloc<float>((size_t) IQ * ID);
    to_dev(q_idx, draw((size_t) IQ * ID));
    float* scores = dev_alloc<float>((size_t) max_blocks);
    int32_t* sel = dev_alloc<int32_t>((size_t) cap);
    int32_t* ident = dev_alloc<int32_t>((size_t) cap);
    std::vector<int32_t> id_host((size_t) cap);
    for (int64_t i = 0; i < cap; ++i) id_host[(size_t) i] = (int32_t) i;
    to_dev(ident, id_host);

    // ---- the sparse selection: the trunk's block scores and block top-k
    k::qsa_block_scores(pooled, dead, q_idx, step_q, 1, max_blocks, s, scores, st);
    k::qsa_block_topk(scores, step_q, 1, max_blocks, cap, s, sel, st);

    // ---- the two attention outputs over the same K/V: dense (identity list) and sparse (the selection)
    float* q = dev_alloc<float>((size_t) NH * HD);
    to_dev(q, draw((size_t) NH * HD));
    float* attn_dense = dev_alloc<float>((size_t) NH * HD);
    float* attn_sparse = dev_alloc<float>((size_t) NH * HD);
    const uint64_t scratch_floats = k::qsa_decode_attn_scratch_floats(cap, s);
    float* scratch = dev_alloc<float>(scratch_floats);
    k::QsaAttnPools pools;
    pools.k_pool = k_pool;
    pools.v_pool = v_pool;
    pools.page_table = page_table;
    k::qsa_decode_attn_batch(q, pools, ident, step_q, cap, s, scratch, attn_dense, 1, st);
    k::qsa_decode_attn_batch(q, pools, sel, step_q, cap, s, scratch, attn_sparse, 1, st);
    cudaStreamSynchronize(st);

    // ---- checks: the selection's shape, its order and range; and dense == sparse whenever the selection is every cell
    const std::vector<int32_t> ids = to_host(sel, (size_t) width);
    bool ascending = true, in_range = true;
    for (int64_t i = 0; i < width; ++i) {
        if (ids[(size_t) i] < 0 || ids[(size_t) i] >= n_kv) in_range = false;
        if (i > 0 && ids[(size_t) i] <= ids[(size_t) (i - 1)]) ascending = false;
    }
    expect(in_range, "selected cells are in 0..n_kv-1", n_kv);
    expect(ascending, "selected cells are unique and ascending", n_kv);
    if (width == n_kv) {
        bool identity = true;
        for (int64_t i = 0; i < width; ++i) identity = identity && ids[(size_t) i] == (int32_t) i;
        expect(identity, "at or below the selection width the selection is every cell (the identity list)", n_kv);
        const std::vector<float> a = to_host(attn_dense, (size_t) NH * HD), b = to_host(attn_sparse, (size_t) NH * HD);
        expect(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
               "sparse attention equals dense attention bitwise at or below the selection width", n_kv);
    } else {
        const std::vector<float> b = to_host(attn_sparse, (size_t) NH * HD);
        bool finite = true;
        for (float x : b) finite = finite && std::isfinite(x);
        expect(finite, "sparse attention is finite above the selection width", n_kv);
    }

    for (void* p : {(void*) k_pool, (void*) v_pool, (void*) page_table, (void*) tail, (void*) dead, (void*) pooled,
                    (void*) block_pos, (void*) gamma, (void*) steps_dev, (void*) raw_dev, (void*) step_q, (void*) q_idx,
                    (void*) scores, (void*) sel, (void*) ident, (void*) q, (void*) attn_dense, (void*) attn_sparse,
                    (void*) scratch})
        cudaFree(p);
}

}  // namespace

int main() {
    // The drafter's geometry as the model's metadata gives it (the Qwen4 sparse-attention layer): the fixture sets the
    // ModelGeometry fields, and every shape the test uses is then read back through qsa_shapes(g), as the engine does.
    strata::core::ModelGeometry g;
    g.n_head = 24;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    const int64_t top_k = g.idx_top_k;
    const int64_t width_bound = top_k + g.idx_block - 1;   // qsa_selection_width's bound (qsa.hpp)
    const int64_t max_cells = 2 * top_k;

    cudaStream_t st;
    if (cudaStreamCreate(&st) != cudaSuccess) {
        std::fprintf(stderr, "cudaStreamCreate failed\n");
        return 2;
    }
    std::mt19937 rng(20251213u);
    // below, at and above the top-k, and at the bound where the selection stops being the identity
    const int64_t cells[] = {1, 2, 5, g.idx_block, 64, top_k / 2, top_k, width_bound, width_bound + 1, width_bound + g.idx_block};
    for (int64_t n : cells) {
        run_scenario(g, max_cells, n, st, rng);
        std::printf("n_kv %lld: width %lld\n", (long long) n, (long long) k::qsa_selection_width(n, strata::core::qsa_shapes(g)));
    }
    cudaStreamDestroy(st);
    if (g_failures != 0) {
        std::fprintf(stderr, "mtp_indexer_parity: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("mtp_indexer_parity: all checks pass\n");
    return 0;
}
