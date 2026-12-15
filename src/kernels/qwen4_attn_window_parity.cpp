// src/kernels/qwen4_attn_window_parity.cpp - the attention part of a Qwen4-35B-A3B verify window: the window's T rows
// appended in one batch and each row r attending to L + r + 1 keys, against the same rows run one at a time.
// Synthetic data, no model file.
//
//     build-cuda/qwen4_attn_window_parity        (one line per check; exit 1 on any difference or non-finite output)
//
// Shapes: kQwen4Geometry (16 query heads, 2 KV heads, head_dim 256, n_rot 64, indexer 4 heads x 128, indexer block
// 4, top-k 2048 => selection width 2051), KV page granule 4 = the indexer block.  The cache holds L cells (appended one
// at a time); the window's T rows go to cells L .. L+T-1 through a permuted page table.  L = k*4-1, k*4, k*4+1 for
// k = 50 and 100 (199..401), 512 (2047..2049: n_kv <= 2051, so the selection is the identity) and 514 (2055..2057: the
// real top-k over more than 2051 cells).  Two KV formats: int8 codes with one fp16 scale per 64 values (--kv int8, the
// serve config) and fp16 pools (the default).  T = 2..8.
//
// The chain, in the verify window's order:
//   1. norm + rope of the q rows (in_stride 2 * head_dim: the q | gate layout) and of the k rows (positions L + r):
//      native_qsa_rms_norm_rope over T * n_head resp. T * n_head_kv rows, against one call per row.  V is not rotated.
//   2. KV append of the T rows: kv_append_q8_steps (int8) or kv_append_step per row (fp16, as the engine loops it).
//      The whole pools after the append are compared with the reference's.
//   3. indexer: qsa_block_scores and qsa_block_topk over T queries (each with its own step record), against one call per
//      query.  The selected ids are checked for width, ascending order and the row's own n_kv bound.
//   4. attention over the selected cells: qsa_decode_attn_batch (n_q = T) against one call per row.
//   4b. attention over ALL L + r + 1 cells (ids 0..n_kv-1, width = n_kv): the dense read, as the drafter's window does.
// The reference is sequential: for r in 0..T-1, row r is appended alone, then 3-4 run for row r alone, so row r sees
// the cells <= L + r only (the batch's later rows are in the pools and must be masked out by the width).
//
// NOT covered: the window's q/k/v projections, the gate apply, the indexer's own key pooling / norm / rotation (the
// pooled keys, dead key and indexer queries are random inputs here), the streamed-KV resolve (qsa_kv_resolve) and the
// multi-slot entry points.  The check is the kernels' bit-equality on those inputs, not the model's numbers.
#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_rope.hpp"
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
#include <numeric>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {

int g_fail = 0;
int g_cases = 0;

constexpr int kMaxT = 8;

k::QsaShapes shapes() {
    const auto& G = strata::core::kQwen4Geometry;
    k::QsaShapes s;
    s.n_head = G.n_head;
    s.n_head_kv = G.n_head_kv;
    s.head_dim = G.head_dim;
    s.n_rot = G.n_rot;
    s.idx_n_head = G.idx_q_heads;
    s.idx_dim = G.idx_key_dim;
    s.idx_block = G.idx_block;
    s.idx_top_k = G.idx_top_k;
    s.page_size = 4;   // the indexer block: one page = one block
    return s;
}

const k::QsaShapes S = shapes();
const int64_t NH = S.n_head, NKV = S.n_head_kv, HD = S.head_dim, IQ = S.idx_n_head, ID = S.idx_dim;
const int64_t PS = S.page_size, IB = S.idx_block;
const int64_t CAP = k::qsa_selection_width((int64_t) 1 << 30, S);   // 2051

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

template <typename T>
T* upload(const std::vector<T>& h) {
    T* p = dalloc<T>(h.size());
    ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
    return p;
}

template <typename T>
std::vector<T> download(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

void sentinel(void* p, size_t bytes) { ck(cudaMemset(p, 0xFF, bytes), "sentinel"); }

void report(const char* kernel, const char* shape, int T, double mad, long long bits, bool ok) {
    std::printf("%-34s %-46s T=%d  max abs diff %-10.3g bits differ %-8lld %s\n", kernel, shape, T, mad, bits,
                ok ? "PASS" : "FAIL");
    ++g_cases;
    if (!ok) ++g_fail;
}

// Bitwise float comparison of two host arrays: the largest |a - b| (a NaN in a differing pair counts as infinite)
// and the differing word count.  Equal words are skipped (identical NaN sentinels compare equal).
double max_abs(const float* a, const float* b, size_t n, long long& bits_differ) {
    double m = 0.0;
    bits_differ = 0;
    for (size_t i = 0; i < n; ++i) {
        uint32_t ua, ub;
        std::memcpy(&ua, a + i, 4);
        std::memcpy(&ub, b + i, 4);
        if (ua == ub) continue;
        ++bits_differ;
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (std::isnan(d)) return INFINITY;
        if (d > m) m = d;
    }
    return m;
}

long long nonfinite(const float* a, size_t n) {
    long long c = 0;
    for (size_t i = 0; i < n; ++i) c += !std::isfinite(a[i]);
    return c;
}

// Floats on the device: `a` (batched) against `b` (reference), bitwise, and whether `a` is finite when asked.
void check_floats(const char* kernel, const char* shape, int T, const float* a, const float* b, size_t n,
                  bool need_finite) {
    const auto ha = download(a, n), hb = download(b, n);
    long long bits = 0;
    const double mad = max_abs(ha.data(), hb.data(), n, bits);
    const bool fin = !need_finite || nonfinite(ha.data(), n) == 0;
    report(kernel, shape, T, mad, bits, bits == 0 && fin);
}

// int32 on the device, bitwise; `n_bits` counts the differing words
void check_ints(const char* kernel, const char* shape, int T, const int32_t* a, const int32_t* b, size_t n) {
    const auto ha = download(a, n), hb = download(b, n);
    long long bits = 0;
    for (size_t i = 0; i < n; ++i) bits += ha[i] != hb[i];
    report(kernel, shape, T, 0.0, bits, bits == 0);
}

// ---------------------------------------------------------------------------------------------------- the cache
enum Mode { kInt8 = 0, kFp16 = 1 };

struct Cache {
    int8_t* kq = nullptr;
    int8_t* vq = nullptr;
    uint16_t* ks = nullptr;
    uint16_t* vs = nullptr;
    uint16_t* kp = nullptr;
    uint16_t* vp = nullptr;
    int32_t* table = nullptr;
};

size_t code_count(int64_t pages) { return (size_t) (pages * NKV * PS * HD); }
size_t scale_count(int64_t pages) { return (size_t) (pages * NKV * PS * (HD / k::KV_Q8_GROUP)); }

Cache make_cache(int mode, int64_t pages) {
    Cache c;
    if (mode == kInt8) {
        c.kq = dalloc<int8_t>(code_count(pages));
        c.vq = dalloc<int8_t>(code_count(pages));
        c.ks = dalloc<uint16_t>(scale_count(pages));
        c.vs = dalloc<uint16_t>(scale_count(pages));
    } else {
        c.kp = dalloc<uint16_t>(code_count(pages));
        c.vp = dalloc<uint16_t>(code_count(pages));
    }
    c.table = dalloc<int32_t>((size_t) pages);
    return c;
}

void copy_cache(const Cache& dst, const Cache& src, int mode, int64_t pages) {
    auto cp = [](void* d, const void* s, size_t bytes) { ck(cudaMemcpy(d, s, bytes, cudaMemcpyDeviceToDevice), "cache copy"); };
    if (mode == kInt8) {
        cp(dst.kq, src.kq, code_count(pages));
        cp(dst.vq, src.vq, code_count(pages));
        cp(dst.ks, src.ks, scale_count(pages) * 2);
        cp(dst.vs, src.vs, scale_count(pages) * 2);
    } else {
        cp(dst.kp, src.kp, code_count(pages) * 2);
        cp(dst.vp, src.vp, code_count(pages) * 2);
    }
    cp(dst.table, src.table, (size_t) pages * 4);
}

k::QsaAttnPools pools_of(const Cache& c, int mode) {
    k::QsaAttnPools p;
    p.page_table = c.table;
    if (mode == kInt8) {
        p.k_q = c.kq;
        p.v_q = c.vq;
        p.k_scale = c.ks;
        p.v_scale = c.vs;
    } else {
        p.k_pool = c.kp;
        p.v_pool = c.vp;
    }
    return p;
}

// one row's KV append (step record on the device, the row's normed k and raw v)
void append_row(const Cache& c, int mode, const int32_t* step, const float* kcur, const float* vcur, cudaStream_t s) {
    if (mode == kInt8)
        k::kv_append_q8_step(c.kq, c.vq, c.ks, c.vs, c.table, step, kcur, vcur, S, s, nullptr);
    else
        k::kv_append_step(c.kp, c.vp, c.table, step, kcur, vcur, S, s, nullptr);
}

// ---------------------------------------------------------------------------------------------------- one window
// The step record of cell `pos` (kStepPos, kStepNKv, kStepNBid, kStepWidth) as qsa_step_fill computes it.
std::vector<int32_t> steps_for(const std::vector<int64_t>& pos) {
    std::vector<int32_t> h((size_t) pos.size() * k::kStepCount);
    for (size_t r = 0; r < pos.size(); ++r) k::qsa_step_fill(&h[r * k::kStepCount], pos[r], S);
    return h;
}

std::vector<float> rnd(size_t n, float scale, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h(n);
    for (auto& v : h) v = nd(rng) * scale;
    return h;
}

// The cache of L cells, appended one at a time through a permuted page table (page size 4).
Cache build_base(int mode, int64_t L, int64_t pages, cudaStream_t st) {
    std::mt19937 rng(5150u + (unsigned) L + 1000u * (unsigned) mode);
    Cache c = make_cache(mode, pages);
    std::vector<int32_t> perm((size_t) pages);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    ck(cudaMemcpy(c.table, perm.data(), perm.size() * 4, cudaMemcpyHostToDevice), "table");
    const auto kb = rnd((size_t) (L * NKV * HD), 1.f, rng);
    const auto vb = rnd((size_t) (L * NKV * HD), 1.f, rng);
    float* kd = upload(kb);
    float* vd = upload(vb);
    std::vector<int64_t> pos((size_t) L);
    std::iota(pos.begin(), pos.end(), 0);
    auto hst = steps_for(pos);
    int32_t* sd = upload(hst);
    for (int64_t j = 0; j < L; ++j)
        append_row(c, mode, sd + j * k::kStepCount, kd + j * NKV * HD, vd + j * NKV * HD, st);
    ck(cudaStreamSynchronize(st), "base sync");
    cudaFree(kd);
    cudaFree(vd);
    cudaFree(sd);
    return c;
}

void free_cache(Cache& c, int mode) {
    if (mode == kInt8) {
        cudaFree(c.kq);
        cudaFree(c.vq);
        cudaFree(c.ks);
        cudaFree(c.vs);
    } else {
        cudaFree(c.kp);
        cudaFree(c.vp);
    }
    cudaFree(c.table);
}

// bytes of device buffers `a` (batched) and `b` (reference) that differ
long long differing_bytes(const void* a, const void* b, size_t bytes) {
    const auto ha = download(static_cast<const uint8_t*>(a), bytes), hb = download(static_cast<const uint8_t*>(b), bytes);
    long long n = 0;
    for (size_t i = 0; i < bytes; ++i) n += ha[i] != hb[i];
    return n;
}

// Every check of one (mode, L, T): the base cache holds L cells; the window appends T rows at L .. L+T-1.
void run_window(int mode, int64_t L, int T, const Cache& base, int64_t pages, cudaStream_t st) {
    const k::RopeScaling& rs = k::rope_scaling();
    const float eps = k::qsa_rms_eps();
    const int64_t max_blocks = pages * PS / IB + 2;
    const int64_t Cd = L + T;                       // dense window: all n_kv cells of the last row
    const int64_t cap_max = std::max(CAP, Cd);
    char shape[160];
    std::snprintf(shape, sizeof shape, "kv=%s L=%lld cells %lld..%lld", mode == kInt8 ? "int8" : "fp16", (long long) L,
                  (long long) L, (long long) (L + T - 1));
    std::mt19937 rng(777u + 31u * (unsigned) L + 7u * (unsigned) T + (unsigned) mode);

    // ---- the window's inputs: q|gate rows, k rows, v rows, the norm gammas, positions L + r
    float* qraw = upload(rnd((size_t) (T * NH * 2 * HD), 1.f, rng));
    float* kraw = upload(rnd((size_t) (T * NKV * HD), 1.f, rng));
    float* vraw = upload(rnd((size_t) (T * NKV * HD), 1.f, rng));
    std::vector<float> gq((size_t) HD), gk((size_t) HD);
    for (auto& v : gq) v = 1.f + 0.1f * rnd(1, 1.f, rng)[0];
    for (auto& v : gk) v = 1.f + 0.1f * rnd(1, 1.f, rng)[0];
    float* gqd = upload(gq);
    float* gkd = upload(gk);
    std::vector<int32_t> hpos_q((size_t) (T * NH)), hpos_k((size_t) (T * NKV));
    for (int r = 0; r < T; ++r) {
        for (int64_t h = 0; h < NH; ++h) hpos_q[(size_t) (r * NH + h)] = (int32_t) (L + r);
        for (int64_t h = 0; h < NKV; ++h) hpos_k[(size_t) (r * NKV + h)] = (int32_t) (L + r);
    }
    int32_t* pos_q = upload(hpos_q);
    int32_t* pos_k = upload(hpos_k);
    std::vector<int64_t> pos((size_t) T);
    for (int r = 0; r < T; ++r) pos[(size_t) r] = L + r;
    const auto hst = steps_for(pos);
    int32_t* steps = upload(hst);                                  // row r at steps + r * kStepCount
    auto hsd = hst;                                                 // the dense read: width = n_kv
    for (int r = 0; r < T; ++r) hsd[(size_t) (r * k::kStepCount + k::kStepWidth)] = (int32_t) (L + r + 1);
    int32_t* steps_d = upload(hsd);
    float* qidx = upload(rnd((size_t) (T * IQ * ID), 1.f, rng));
    float* pooled = upload(rnd((size_t) (max_blocks * ID), 0.09f, rng));
    float* dead = upload(rnd((size_t) ID, 0.09f, rng));

    // ---- 1. norm + rope: T rows in one call each for q and k, against one call per row
    float* qn_b = dalloc<float>((size_t) (T * NH * HD));
    float* kn_b = dalloc<float>((size_t) (T * NKV * HD));
    float* qn_r = dalloc<float>((size_t) (T * NH * HD));
    float* kn_r = dalloc<float>((size_t) (T * NKV * HD));
    k::native_qsa_rms_norm_rope(qraw, (int) (2 * HD), gqd, qn_b, (int) (T * NH), (int) HD, (int) S.n_rot, eps, rs, pos_q, st);
    k::native_qsa_rms_norm_rope(kraw, (int) HD, gkd, kn_b, (int) (T * NKV), (int) HD, (int) S.n_rot, eps, rs, pos_k, st);
    for (int r = 0; r < T; ++r) {
        k::native_qsa_rms_norm_rope(qraw + (size_t) r * NH * 2 * HD, (int) (2 * HD), gqd, qn_r + (size_t) r * NH * HD, (int) NH,
                                    (int) HD, (int) S.n_rot, eps, rs, pos_q + r * NH, st);
        k::native_qsa_rms_norm_rope(kraw + (size_t) r * NKV * HD, (int) HD, gkd, kn_r + (size_t) r * NKV * HD, (int) NKV,
                                    (int) HD, (int) S.n_rot, eps, rs, pos_k + r * NKV, st);
    }
    ck(cudaStreamSynchronize(st), "norm sync");
    check_floats("native_qsa_rms_norm_rope q (T*NH rows)", shape, T, qn_b, qn_r, (size_t) (T * NH * HD), true);
    check_floats("native_qsa_rms_norm_rope k (T*NKV rows)", shape, T, kn_b, kn_r, (size_t) (T * NKV * HD), true);

    // ---- the batched chain: append the T rows, indexer over T queries, attention over T queries
    Cache bat = make_cache(mode, pages);
    copy_cache(bat, base, mode, pages);
    if (mode == kInt8) {
        k::kv_append_q8_steps(bat.kq, bat.vq, bat.ks, bat.vs, bat.table, steps, (int) k::kStepCount, kn_b, vraw, (int) (NKV * HD),
                              T, S, st, nullptr);
    } else {   // the engine's fp16 window appends row by row
        for (int r = 0; r < T; ++r)
            append_row(bat, mode, steps + r * k::kStepCount, kn_b + (size_t) r * NKV * HD, vraw + (size_t) r * NKV * HD, st);
    }
    float* scores_b = dalloc<float>((size_t) (T * max_blocks));
    int32_t* ids_b = dalloc<int32_t>((size_t) (T * CAP));
    sentinel(scores_b, (size_t) (T * max_blocks) * 4);
    sentinel(ids_b, (size_t) (T * CAP) * 4);
    k::qsa_block_scores(pooled, dead, qidx, steps, T, max_blocks, S, scores_b, st);
    k::qsa_block_topk(scores_b, steps, T, max_blocks, CAP, S, ids_b, st);
    const size_t scr_n = (size_t) k::qsa_decode_attn_scratch_floats(cap_max, S) * (size_t) T;
    float* scratch = dalloc<float>(scr_n);
    float* attn_b = dalloc<float>((size_t) (T * NH * HD));
    float* attn_db = dalloc<float>((size_t) (T * NH * HD));
    k::qsa_decode_attn_batch(qn_b, pools_of(bat, mode), ids_b, steps, CAP, S, scratch, attn_b, T, st);
    std::vector<int32_t> hids_d((size_t) (T * Cd), 0);
    for (int r = 0; r < T; ++r)
        for (int64_t j = 0; j < L + r + 1; ++j) hids_d[(size_t) (r * Cd + j)] = (int32_t) j;
    int32_t* ids_db = upload(hids_d);
    k::qsa_decode_attn_batch(qn_b, pools_of(bat, mode), ids_db, steps_d, Cd, S, scratch, attn_db, T, st);

    // ---- the reference: row r appended alone, then its indexer and attention alone (cells <= L + r only)
    Cache ref = make_cache(mode, pages);
    copy_cache(ref, base, mode, pages);
    float* scores_r = dalloc<float>((size_t) (T * max_blocks));
    int32_t* ids_r = dalloc<int32_t>((size_t) (T * CAP));
    int32_t* ids_dr = dalloc<int32_t>((size_t) (T * Cd));
    float* attn_r = dalloc<float>((size_t) (T * NH * HD));
    float* attn_dr = dalloc<float>((size_t) (T * NH * HD));
    sentinel(scores_r, (size_t) (T * max_blocks) * 4);
    sentinel(ids_r, (size_t) (T * CAP) * 4);
    ck(cudaMemcpy(ids_dr, hids_d.data(), hids_d.size() * 4, cudaMemcpyHostToDevice), "dense ids");
    for (int r = 0; r < T; ++r) {
        append_row(ref, mode, steps + r * k::kStepCount, kn_r + (size_t) r * NKV * HD, vraw + (size_t) r * NKV * HD, st);
        k::qsa_block_scores(pooled, dead, qidx + (size_t) r * IQ * ID, steps + r * k::kStepCount, 1, max_blocks, S,
                            scores_r + (size_t) r * max_blocks, st);
        k::qsa_block_topk(scores_r + (size_t) r * max_blocks, steps + r * k::kStepCount, 1, max_blocks, CAP, S,
                          ids_r + (size_t) r * CAP, st);
        k::qsa_decode_attn_batch(qn_r + (size_t) r * NH * HD, pools_of(ref, mode), ids_r + (size_t) r * CAP,
                                 steps + r * k::kStepCount, CAP, S, scratch, attn_r + (size_t) r * NH * HD, 1, st);
        k::qsa_decode_attn_batch(qn_r + (size_t) r * NH * HD, pools_of(ref, mode), ids_dr + (size_t) r * Cd,
                                 steps_d + r * k::kStepCount, Cd, S, scratch, attn_dr + (size_t) r * NH * HD, 1, st);
    }
    ck(cudaStreamSynchronize(st), "window sync");

    // ---- checks
    // 2. the pools after the T appends, every byte (codes, scales or fp16 cells)
    long long kv_bytes = 0;
    if (mode == kInt8) {
        kv_bytes += differing_bytes(bat.kq, ref.kq, code_count(pages));
        kv_bytes += differing_bytes(bat.vq, ref.vq, code_count(pages));
        kv_bytes += differing_bytes(bat.ks, ref.ks, scale_count(pages) * 2);
        kv_bytes += differing_bytes(bat.vs, ref.vs, scale_count(pages) * 2);
    } else {
        kv_bytes += differing_bytes(bat.kp, ref.kp, code_count(pages) * 2);
        kv_bytes += differing_bytes(bat.vp, ref.vp, code_count(pages) * 2);
    }
    report(mode == kInt8 ? "kv_append_q8_steps (pools)" : "kv_append_step x T (pools)", shape, T, 0.0, kv_bytes,
           kv_bytes == 0);

    // 3. indexer: block scores and the top-k selection
    check_floats("qsa_block_scores (T queries)", shape, T, scores_b, scores_r, (size_t) (T * max_blocks), false);
    check_ints("qsa_block_topk ids (T queries)", shape, T, ids_b, ids_r, (size_t) (T * CAP));
    {
        // each row's ids: `width` of them, ascending, every one below its own n_kv (the selection is not vacuous past 2051)
        const auto hi = download(ids_b, (size_t) (T * CAP));
        long long bad_rows = 0;
        for (int r = 0; r < T; ++r) {
            const int64_t n_kv = hst[(size_t) (r * k::kStepCount + k::kStepNKv)];
            const int64_t width = hst[(size_t) (r * k::kStepCount + k::kStepWidth)];
            bool ok = width == std::min<int64_t>(n_kv, CAP);
            for (int64_t j = 0; ok && j < width; ++j) {
                const int32_t v = hi[(size_t) (r * CAP + j)];
                ok = v >= 0 && v < n_kv && (j == 0 || v > hi[(size_t) (r * CAP + j - 1)]);
            }
            bad_rows += !ok;
        }
        report("qsa_block_topk ids valid (width, ascending, < n_kv)", shape, T, 0.0, bad_rows, bad_rows == 0);
    }

    // 4. attention over the selected cells, and 4b. over all n_kv cells
    check_floats("qsa_decode_attn_batch (top-k ids)", shape, T, attn_b, attn_r, (size_t) (T * NH * HD), true);
    check_floats("qsa_decode_attn_batch (dense, all n_kv)", shape, T, attn_db, attn_dr, (size_t) (T * NH * HD), true);
    (void) attn_db;

    for (float* p : {qraw, kraw, vraw, gqd, gkd, qidx, pooled, dead, qn_b, kn_b, qn_r, kn_r, scores_b, scores_r, attn_b,
                     attn_db, attn_r, attn_dr, scratch}) cudaFree(p);
    for (int32_t* p : {pos_q, pos_k, steps, steps_d, ids_b, ids_r, ids_db, ids_dr}) cudaFree(p);
    free_cache(bat, mode);
    free_cache(ref, mode);
}

}  // namespace

int main() {
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    std::printf("qwen4_attn_window_parity: n_head %lld, n_head_kv %lld, head_dim %lld, n_rot %lld, indexer block %lld, "
                "selection width %lld, page %lld; rope fused kernel usable: %s\n",
                (long long) NH, (long long) NKV, (long long) HD, (long long) S.n_rot, (long long) IB, (long long) CAP,
                (long long) PS, k::native_norm_rope_usable((int) HD, (int) S.n_rot) ? "yes" : "NO (the check still runs)");
    const int64_t Ls[] = {199, 200, 201, 399, 400, 401, 2047, 2048, 2049, 2055, 2056, 2057};
    for (int mode : {kInt8, kFp16}) {
        for (int64_t L : Ls) {
            const int64_t cells = (L + kMaxT + PS - 1) / PS * PS;
            const int64_t pages = cells / PS;
            Cache base = build_base(mode, L, pages, st);
            for (int T = 2; T <= kMaxT; ++T) run_window(mode, L, T, base, pages, st);
            free_cache(base, mode);
        }
    }
    cudaStreamDestroy(st);
    std::printf("\nqwen4_attn_window_parity: %d cases, %d failures\n", g_cases, g_fail);
    return g_fail ? 1 : 0;
}
