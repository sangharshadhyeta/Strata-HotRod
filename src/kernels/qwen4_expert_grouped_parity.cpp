// src/kernels/qwen4_expert_grouped_parity.cpp - the routed-expert part of a Qwen4-35B-A3B verify window at that model's
// shapes (n_embd 2048, expert ff 512, 256 experts, top-8): native_expert_grouped over the T tokens' routed entries in
// one window, grouped by expert (a group's entries may come from several tokens), then the combine.  Every batched
// result is compared bit for bit with the same token run alone (one grouped call per token, with that token's 8
// entries and its own activation row).  Synthetic blobs and activations, no model file.
//
//     build-cuda/qwen4_expert_grouped_parity      (one line per check; exit 1 on any difference or non-finite row)
//
// Expert formats: gate/up Q4_K with down Q5_K, and gate/up Q5_K with down Q6_K (the UD-Q4_K_XL style mixes).
// Routings for T = 2..8 tokens, each with and without the shared row in the combine:
//   a. disjoint: the tokens route to 8T different experts
//   b. shared:   each token takes 8 of a pool of 12 experts, so one expert sits in several rows (a group of up to T)
//   c. same:     all T tokens route to the SAME 8 experts (8 groups of T entries each)
//   d. hit/miss: routing b, groups split by a flag (every other group).  Hit groups read the VRAM blobs and write
//                `hits` (native_expert_grouped), miss groups read the SAME bytes from HOST-MAPPED memory (the PCIe
//                share of the engine's window) and write `parts`; the combine is native_moe_combine_multi_hits_added
//                (the engine's hits-in-combine path, which needs the shared row).  Checks each expert row and the sum.
// Each grouped call is also checked for non-finite output, so two kernels agreeing on NaN cannot pass.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_moe.hpp"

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
int g_not_covered = 0;

constexpr int kH = 2048;      // n_embd
constexpr int kFF = 512;      // expert ff
constexpr int kExperts = 256;
constexpr int kK = 8;         // top-k
constexpr int kCap = 64;      // entries per call: 8 tokens x 8 experts
constexpr int kTmax = 8;

constexpr int kQ4K = 12, kQ5K = 13, kQ6K = 14;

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
std::vector<T> to_host(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

const char* type_name(int t) {
    switch (t) {
        case kQ4K: return "Q4_K";
        case kQ5K: return "Q5_K";
        case kQ6K: return "Q6_K";
        default: return "?";
    }
}

// Bitwise comparison: the largest |a - b| (a NaN in a differing pair counts as infinite) and the number of differing
// words.  Equal words are skipped, so identical NaNs compare equal (finiteness is checked separately).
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

void report(const char* kernel, const char* shape, int T, double mad, long long bits, bool ok) {
    std::printf("%-30s %-58s T=%d  max abs diff %-10.3g bits differ %-8lld %s\n", kernel, shape, T, mad, bits,
                ok ? "PASS" : "FAIL");
    ++g_cases;
    if (!ok) ++g_fail;
}

// Random bytes are valid codes for these formats.  The block scales are set to small fp16 values (2^-14 .. 2^-11,
// random sign): d and dmin at the start of each Q4_K / Q5_K block, d at byte 208 of each 210-byte Q6_K block.
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, 256);
    if (t == kQ6K && bs != 210) {
        std::fprintf(stderr, "Q6_K block is %zu bytes, expected 210\n", bs);
        std::exit(2);
    }
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(0, 3), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        auto put = [&](size_t at) {
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng)) << 10) | man(rng));
            std::memcpy(&w[o + at], &h, 2);
        };
        if (t == kQ6K) {
            put(208);
        } else {
            put(0);
            put(2);
        }
    }
    return w;
}

// ---------------------------------------------------------------------------------------------------- the window
struct Ent {
    int32_t dst;   // the routed index t * K + j: the row of `out` (and of `parts`/`hits`) the entry writes
    int32_t tok;   // the token whose activation row it reads
};
struct Grp {
    int expert;    // the blob (expert id)
    std::vector<Ent> ents;
};

// Groups of the routed entries [first, last): one group per distinct expert, in order of first appearance.
std::vector<Grp> groups_of(const std::vector<int>& ids, int first, int last) {
    std::vector<Grp> g;
    for (int i = first; i < last; ++i) {
        const int e = ids[(size_t) i];
        size_t j = 0;
        while (j < g.size() && g[j].expert != e) ++j;
        if (j == g.size()) g.push_back(Grp{e, {}});
        g[j].ents.push_back(Ent{i, i / kK});
    }
    return g;
}

struct World {
    k::NativeExpertLayout L{};
    size_t slot = 0;
    uint8_t* blobs = nullptr;                    // device: kExperts slots of L.bytes (256-byte aligned)
    std::vector<unsigned long long> addr_dev;    // device address of each expert's blob
    uint8_t* mapped_host = nullptr;              // pinned, mapped host copy of all slots (null: not available)
    std::vector<unsigned long long> addr_mapped; // device address of each expert's mapped host blob
    uint8_t* xq = nullptr;                       // q8_1 activations, kTmax rows
    uint8_t* scr = nullptr;                      // native_expert_grouped scratch for kCap entries
    float* x = nullptr;
    unsigned long long* d_ptr = nullptr;
    int32_t *d_start = nullptr, *d_n = nullptr, *d_dst = nullptr, *d_tok = nullptr, *d_list = nullptr, *d_count = nullptr;
};

// One native_expert_grouped call with these groups (cap kCap, counts read on the device), and a sync.
void run_grouped(World& W, const std::vector<Grp>& groups, const std::vector<unsigned long long>& addr, float* out,
                 cudaStream_t s) {
    std::vector<unsigned long long> p;
    std::vector<int32_t> st{0}, ds, tk;
    for (const Grp& g : groups) {
        p.push_back(addr[(size_t) g.expert]);
        for (const Ent& e : g.ents) {
            ds.push_back(e.dst);
            tk.push_back(e.tok);
        }
        st.push_back((int32_t) ds.size());
    }
    if ((int) ds.size() > kCap) {
        std::fprintf(stderr, "run_grouped: %zu entries > cap %d\n", ds.size(), kCap);
        std::exit(2);
    }
    const int32_t ng = (int32_t) groups.size();
    if (ng) ck(cudaMemcpy(W.d_ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
    ck(cudaMemcpy(W.d_start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(W.d_n, &ng, 4, cudaMemcpyHostToDevice), "n");
    if (!ds.empty()) {
        ck(cudaMemcpy(W.d_dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(W.d_tok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "tok");
    }
    k::native_expert_grouped(W.L, W.d_ptr, W.d_start, W.d_n, W.d_dst, W.d_tok, kCap, kCap, W.xq, W.scr, out, s, 0);
    ck(cudaStreamSynchronize(s), "grouped sync");
}

struct Routing {
    std::vector<int> ids;   // T * K expert ids, row-major by token
    std::vector<float> w;   // T * K routing weights
    std::vector<float> sh;  // T * H shared-expert rows
};

// kind: 0 disjoint, 1 shared pool (also the hit/miss routing), 2 all tokens to the same 8 experts
Routing make_routing(int kind, int T, std::mt19937& rng) {
    Routing r;
    r.ids.resize((size_t) T * kK);
    r.w.resize((size_t) T * kK);
    r.sh.resize((size_t) T * kH);
    std::vector<int> all(kExperts);
    std::iota(all.begin(), all.end(), 0);
    std::shuffle(all.begin(), all.end(), rng);
    std::uniform_real_distribution<float> u(0.f, 0.5f);
    std::normal_distribution<float> g(0.f, 1.f);
    if (kind == 0) {
        for (int i = 0; i < T * kK; ++i) r.ids[(size_t) i] = all[(size_t) i];
    } else if (kind == 1) {
        const std::vector<int> pool(all.begin(), all.begin() + 12);
        for (int t = 0; t < T; ++t) {
            std::vector<int> p = pool;
            std::shuffle(p.begin(), p.end(), rng);
            for (int j = 0; j < kK; ++j) r.ids[(size_t) (t * kK + j)] = p[(size_t) j];
        }
    } else {
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < kK; ++j) r.ids[(size_t) (t * kK + j)] = all[(size_t) j];
    }
    for (auto& v : r.w) v = u(rng);
    for (auto& v : r.sh) v = g(rng);
    return r;
}

// ---------------------------------------------------------------------------------------------------- the checks
// One format pair, one routing kind, every T, with and without the shared row (kind 3 always with it).
void run_pair(World& W, int gu, int dt, int kind, cudaStream_t s) {
    const int N = kH;
    float* out_ref = dalloc<float>((size_t) kCap * N);
    float* out_b = dalloc<float>((size_t) kCap * N);
    float* parts = dalloc<float>((size_t) kCap * N);
    float* hits = dalloc<float>((size_t) kCap * N);
    float* fin_ref = dalloc<float>((size_t) kTmax * N);
    float* fin_b = dalloc<float>((size_t) kTmax * N);
    float* fin_h = dalloc<float>((size_t) kTmax * N);
    float* d_w = dalloc<float>((size_t) kTmax * kK);
    float* d_sh = dalloc<float>((size_t) kTmax * N);
    const char* kname = kind == 0 ? "a disjoint" : kind == 1 ? "b shared" : kind == 2 ? "c same" : "d hit/miss";
    char pair[96];
    std::snprintf(pair, sizeof pair, "gate/up %s down %s", type_name(gu), type_name(dt));

    for (int shared = (kind == 3 ? 1 : 0); shared < 2; ++shared) {
        for (int T = 2; T <= kTmax; ++T) {
            std::mt19937 rng(9100u + 1000u * (unsigned) gu + 100u * (unsigned) kind + 10u * (unsigned) T + (unsigned) shared);
            const Routing r = make_routing(kind == 3 ? 1 : kind, T, rng);
            std::normal_distribution<float> g(0.f, 1.f);
            std::vector<float> xh((size_t) T * kH);
            for (auto& v : xh) v = g(rng);
            ck(cudaMemcpy(W.x, xh.data(), xh.size() * 4, cudaMemcpyHostToDevice), "x");
            k::quantize_q8_1_rows(W.x, T, kH, W.xq, s);
            ck(cudaStreamSynchronize(s), "quantize");
            ck(cudaMemcpy(d_w, r.w.data(), r.w.size() * 4, cudaMemcpyHostToDevice), "w");
            ck(cudaMemcpy(d_sh, r.sh.data(), r.sh.size() * 4, cudaMemcpyHostToDevice), "sh");
            const float* sh_p = shared ? d_sh : nullptr;
            const size_t n_rows = (size_t) T * kK;

            // reference: each token alone, its 8 entries and its own activation row
            ck(cudaMemset(out_ref, 0xFF, (size_t) kCap * N * 4), "memset");
            ck(cudaMemset(fin_ref, 0xFF, (size_t) kTmax * N * 4), "memset");
            for (int t = 0; t < T; ++t)
                run_grouped(W, groups_of(r.ids, t * kK, t * kK + kK), W.addr_dev, out_ref, s);
            for (int t = 0; t < T; ++t)
                k::native_moe_combine(out_ref + (size_t) t * kK * N, d_w + t * kK, shared ? d_sh + (size_t) t * N : nullptr,
                                      fin_ref + (size_t) t * N, N, kK, s);
            ck(cudaStreamSynchronize(s), "ref sync");
            const auto hr = to_host(out_ref, n_rows * N);
            const auto fr = to_host(fin_ref, (size_t) T * N);
            char shape[160];

            if (kind != 3) {
                // batched: every group of the window in one call, then the one combine over the T rows
                ck(cudaMemset(out_b, 0xFF, (size_t) kCap * N * 4), "memset");
                ck(cudaMemset(fin_b, 0xFF, (size_t) kTmax * N * 4), "memset");
                run_grouped(W, groups_of(r.ids, 0, T * kK), W.addr_dev, out_b, s);
                k::native_moe_combine_multi(out_b, d_w, sh_p, fin_b, N, kK, T, s);
                ck(cudaStreamSynchronize(s), "batch sync");
                const auto hb = to_host(out_b, n_rows * N);
                const auto fb = to_host(fin_b, (size_t) T * N);
                long long bits = 0, bits2 = 0;
                double mad = max_abs(hb.data(), hr.data(), hb.size(), bits);
                const bool fin_ok = nonfinite(hr.data(), hr.size()) == 0;
                std::snprintf(shape, sizeof shape, "%s %s sh=%d groups=%zu", pair, kname, shared,
                              groups_of(r.ids, 0, T * kK).size());
                report("native_expert_grouped", shape, T, mad, bits, bits == 0 && fin_ok);
                double mad2 = max_abs(fb.data(), fr.data(), fb.size(), bits2);
                const bool fin2 = nonfinite(fr.data(), fr.size()) == 0;
                report("native_moe_combine_multi", shape, T, mad2, bits2, bits2 == 0 && fin2);
            } else {
                // hit/miss: the even groups from the VRAM blobs into `hits`, the odd ones from the mapped host copy
                // into `parts` (zero rows where a hit goes), then the combine adds the hit rows it is told about
                const auto all = groups_of(r.ids, 0, T * kK);
                std::vector<Grp> hg, mg;
                std::vector<int32_t> hdst;
                for (size_t gi = 0; gi < all.size(); ++gi) {
                    if (gi % 2 == 0) {
                        hg.push_back(all[gi]);
                        for (const Ent& e : all[gi].ents) hdst.push_back(e.dst);
                    } else {
                        mg.push_back(all[gi]);
                    }
                }
                ck(cudaMemset(hits, 0xFF, (size_t) kCap * N * 4), "memset");
                ck(cudaMemset(parts, 0, (size_t) kCap * N * 4), "memset");
                ck(cudaMemset(fin_h, 0xFF, (size_t) kTmax * N * 4), "memset");
                run_grouped(W, hg, W.addr_dev, hits, s);
                run_grouped(W, mg, W.addr_mapped, parts, s);
                const int32_t cnt = (int32_t) hdst.size();
                ck(cudaMemcpy(W.d_list, hdst.data(), hdst.size() * 4, cudaMemcpyHostToDevice), "hit list");
                ck(cudaMemcpy(W.d_count, &cnt, 4, cudaMemcpyHostToDevice), "hit count");
                k::native_moe_combine_multi_hits_added(parts, hits, W.d_list, W.d_count, d_w, d_sh, fin_h, N, kK, T, s);
                ck(cudaStreamSynchronize(s), "hits sync");
                const auto hh = to_host(hits, n_rows * N), ph = to_host(parts, n_rows * N);
                const auto fh = to_host(fin_h, (size_t) T * N);
                // each entry's row: a hit entry against the hits buffer, a miss entry against the parts buffer
                std::vector<char> is_hit(n_rows, 0);
                for (int32_t e : hdst) is_hit[(size_t) e] = 1;
                std::vector<float> rows_got(n_rows * N), rows_ref(n_rows * N);
                for (size_t e = 0; e < n_rows; ++e) {
                    const float* src = is_hit[e] ? &hh[e * N] : &ph[e * N];
                    std::memcpy(&rows_got[e * N], src, N * 4);
                    std::memcpy(&rows_ref[e * N], &hr[e * N], N * 4);
                }
                long long bits = 0, bits2 = 0;
                double mad = max_abs(rows_got.data(), rows_ref.data(), rows_got.size(), bits);
                const bool fin_ok = nonfinite(rows_ref.data(), rows_ref.size()) == 0;
                int nhit = 0;
                for (char c : is_hit) nhit += c;
                std::snprintf(shape, sizeof shape, "%s %s sh=1 hits=%d/%zu (mapped misses)", pair, kname, nhit, n_rows);
                report("native_expert_grouped hit+miss", shape, T, mad, bits, bits == 0 && fin_ok);
                double mad2 = max_abs(fh.data(), fr.data(), (size_t) T * N, bits2);
                report("native_moe_combine_multi_hits_added", shape, T, mad2, bits2,
                       bits2 == 0 && nonfinite(fr.data(), fr.size()) == 0);
            }
        }
    }
    cudaFree(out_ref);
    cudaFree(out_b);
    cudaFree(parts);
    cudaFree(hits);
    cudaFree(fin_ref);
    cudaFree(fin_b);
    cudaFree(fin_h);
    cudaFree(d_w);
    cudaFree(d_sh);
}

// The blobs of one format pair (all kExperts slots), device and a mapped host copy for the hit/miss check.
void make_world(World& W, int gu, int dt, cudaStream_t s) {
    W.L = k::native_expert_layout(gu, dt, kH, kFF);
    W.slot = (W.L.bytes + 255) & ~(size_t) 255;
    std::mt19937 rng(4242u + (unsigned) gu * 7u + (unsigned) dt);
    std::vector<uint8_t> flat(W.slot * kExperts, 0);
    for (int e = 0; e < kExperts; ++e) {
        // gate rows | up rows (format gu, n_embd values each) | down rows (format dt, n_ff values each)
        auto blob = random_rows(gu, 2 * kFF, kH, rng);
        const auto down = random_rows(dt, kH, kFF, rng);
        blob.insert(blob.end(), down.begin(), down.end());
        if (blob.size() != W.L.bytes) {
            std::fprintf(stderr, "blob %zu != layout %zu bytes\n", blob.size(), W.L.bytes);
            std::exit(2);
        }
        std::memcpy(&flat[W.slot * (size_t) e], blob.data(), blob.size());
    }
    W.blobs = dalloc<uint8_t>(W.slot * kExperts);
    ck(cudaMemcpy(W.blobs, flat.data(), flat.size(), cudaMemcpyHostToDevice), "blobs");
    W.addr_dev.resize(kExperts);
    for (int e = 0; e < kExperts; ++e) W.addr_dev[(size_t) e] = (unsigned long long) (W.blobs + W.slot * (size_t) e);

    // the mapped host copy: the bytes a PCIe group reads (only when the device can map host memory)
    W.mapped_host = nullptr;
    W.addr_mapped.assign(kExperts, 0);
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, flat.size(), cudaHostAllocMapped) == cudaSuccess) {
        std::memcpy(hp, flat.data(), flat.size());
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) == cudaSuccess) {
            W.mapped_host = (uint8_t*) hp;
            for (int e = 0; e < kExperts; ++e) W.addr_mapped[(size_t) e] = (unsigned long long) ((uint8_t*) dp + W.slot * (size_t) e);
        } else {
            cudaFreeHost(hp);
        }
    }
    W.xq = dalloc<uint8_t>((size_t) kTmax * (kH / 32) * 36);
    W.scr = dalloc<uint8_t>(k::native_expert_scratch_bytes(kCap, kFF));
    W.x = dalloc<float>((size_t) kTmax * kH);
    W.d_ptr = dalloc<unsigned long long>(kCap);
    W.d_start = dalloc<int32_t>(kCap + 1);
    W.d_n = dalloc<int32_t>(1);
    W.d_dst = dalloc<int32_t>(kCap);
    W.d_tok = dalloc<int32_t>(kCap);
    W.d_list = dalloc<int32_t>(kCap);
    W.d_count = dalloc<int32_t>(1);
    (void) s;
}

void free_world(World& W) {
    cudaFree(W.blobs);
    if (W.mapped_host) cudaFreeHost(W.mapped_host);
    cudaFree(W.xq);
    cudaFree(W.scr);
    cudaFree(W.x);
    cudaFree(W.d_ptr);
    cudaFree(W.d_start);
    cudaFree(W.d_n);
    cudaFree(W.d_dst);
    cudaFree(W.d_tok);
    cudaFree(W.d_list);
    cudaFree(W.d_count);
}

}  // namespace

int main() {
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::printf("qwen4_expert_grouped_parity: n_embd %d, expert ff %d, %d experts, top-%d, T = 2..%d\n", kH, kFF,
                kExperts, kK, kTmax);

    const int pairs[2][2] = {{kQ4K, kQ5K}, {kQ5K, kQ6K}};
    for (const auto& p : pairs) {
        const int gu = p[0], dt = p[1];
        if (!k::native_expert_supported(gu, dt, kH, kFF)) {
            std::printf("gate/up %s down %s: NOT SUPPORTED by native_expert_grouped at this shape\n", type_name(gu),
                        type_name(dt));
            ++g_fail;
            continue;
        }
        World W;
        make_world(W, gu, dt, s);
        std::printf("\n== gate/up %s, down %s (blob %zu bytes, mapped host blobs: %s)\n", type_name(gu), type_name(dt),
                    W.L.bytes, W.mapped_host ? "yes" : "NO");
        for (int kind = 0; kind < 3; ++kind) run_pair(W, gu, dt, kind, s);
        if (W.mapped_host) {
            run_pair(W, gu, dt, 3, s);
        } else {
            std::printf("d. hit/miss: NOT COVERED (no mapped host memory on this device)\n");
            ++g_not_covered;
        }
        free_world(W);
    }
    cudaStreamDestroy(s);
    std::printf("\nqwen4_expert_grouped_parity: %d cases, %d failures, %d not covered\n", g_cases, g_fail, g_not_covered);
    return g_fail ? 1 : 0;
}
