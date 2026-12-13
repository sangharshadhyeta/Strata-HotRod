// tests/cuda/prefill_fused_q4_parity_test.cpp - parity of the fused native prompt experts (STRATA_PF_FUSED_Q4=1) against MMQ
// for Qwen4's expert shape (n_embd 2048, n_ff 512, 256 experts, top 8) and its K-quant formats.
//
// One random layer per format pair: random blobs (gate/up rows, then down rows, per expert), random activations, random
// routing (K distinct experts per token).  MMQ runs the layer the way prefill.cpp runs a native MMQ layer (per group of 16
// routed experts: gather, gate/up, SwiGLU, q8_1 of H, down); the fused path runs fused::quantize_act_native, fused::group
// and fused::experts_native.  Both give Dm per routed pair; the report is the max |fused - MMQ| over all of them, that
// divided by the largest |MMQ| (max rel), and the RMS of the difference over the RMS of MMQ.  A pair MMQ does not cover
// is reported without the comparison.
//
// Build: as prefill_fused_iq_test (the CUDA test target); run it on a card with the Qwen4 shape's kernels (sm_80+).  The
// shape and the switch are set here: STRATA_PF_FUSED_Q4=1 and STRATA_PF_FUSED=1 are set in the environment before the
// fused kernels read them.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace mmq = strata::prefill::mmq;
namespace fused = strata::prefill::fused;

// Qwen4's expert shape (kNativeShapes[1] in moe_fused_iq.cu) and the routing of this check
constexpr int N = 2048, FF = 512, E = 256, K = 8, T = 256, GROUP = 16;
constexpr int GU_ROWS = 2 * FF;   // gate rows, then up rows

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename Ty> Ty* as() const { return (Ty*) p; }
};

struct Pair {
    ggml_type gu, d;
    const char* name;
};
// the K-quant pairs of the UD-Q4_K_XL mix (gate/up Q4_K / Q5_K, down Q5_K / Q6_K), plus the Q5_1 and Q8_0 downs
const Pair kPairs[] = {
    {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, "Q4_K / Q5_K"},
    {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, "Q4_K / Q6_K"},
    {GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, "Q5_K / Q6_K"},
    {GGML_TYPE_Q6_K, GGML_TYPE_Q6_K, "Q6_K / Q6_K"},
    {GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, "Q4_K / Q5_1"},
    {GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, "Q5_K / Q8_0"},
};

struct Geo {
    size_t gu_row, d_row, up_off, down_off, bytes;
    explicit Geo(const Pair& p) {
        gu_row = ggml_row_size(p.gu, N);
        d_row = ggml_row_size(p.d, FF);
        up_off = gu_row * FF;
        down_off = 2 * up_off;
        bytes = down_off + d_row * N;
    }
    fused::NativeGeom native(const Pair& p) const {
        fused::NativeGeom g;
        g.gu_type = (int) p.gu; g.d_type = (int) p.d; g.gu_row = gu_row; g.d_row = d_row; g.up_off = up_off;
        g.down_off = down_off;
        return g;
    }
};

// random blocks with a small positive fp16 scale at each block's start (and the minimum's scale after it for the formats with
// one), so a layer's weights are a few hundredths in size, as a 3-bit expert's are
void fill_matrix(uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t), nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    std::uniform_int_distribution<int> byte(0, 255);
    const float lo = t == GGML_TYPE_Q5_1 ? 0.0006f : t == GGML_TYPE_Q8_0 ? 0.0001f : 0.00004f;
    std::uniform_real_distribution<float> sc(lo, 6.0f * lo);
    for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
    for (size_t b = 0; b < nb; ++b) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
        std::memcpy(m + b * bs, &h, 2);
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q5_1) {   // the minimum's scale, either sign
            const ggml_fp16_t h2 = ggml_fp32_to_fp16(sc(rng) * ((rng() & 1) ? 1.0f : -1.0f) * (t == GGML_TYPE_Q5_1 ? 4.0f : 1.0f));
            std::memcpy(m + b * bs + 2, &h2, 2);
        }
    }
    // Q6_K's scale is at the block's end (bytes 208..209), its 16 int8 scales before it
    if (t == GGML_TYPE_Q6_K) {
        for (size_t b = 0; b < nb; ++b) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
            std::memcpy(m + b * bs + 208, &h, 2);
        }
    }
}

std::vector<uint8_t> make_blob(const Pair& p, const Geo& g, std::mt19937& rng) {
    std::vector<uint8_t> b(g.bytes);
    fill_matrix(b.data(), p.gu, GU_ROWS, N, rng);
    fill_matrix(b.data() + g.down_off, p.d, N, FF, rng);
    return b;
}

// activations: N(0, 1) with a few large values
std::vector<float> make_x(std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 199);
    for (float& v : x) v = nd(rng) * (pick(rng) == 0 ? 12.0f : 1.0f);
    return x;
}

// K distinct experts per token, uniform
std::vector<int32_t> make_ids(std::mt19937& rng) {
    std::vector<int32_t> ids((size_t) T * K);
    std::uniform_int_distribution<int> any(0, E - 1);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = any(rng);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    return ids;
}

struct Routing {
    std::vector<int32_t> cnt, off, src;   // per expert; sorted row -> token
    std::vector<int32_t> row_of;          // pair -> sorted row
};
Routing sort_rows(const std::vector<int32_t>& ids) {
    Routing r;
    r.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++r.cnt[(size_t) e];
    r.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.resize(ids.size());
    r.row_of.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t p = fill[(size_t) ids[i]]++;
        r.row_of[i] = p;
        r.src[(size_t) p] = (int32_t) (i / K);
    }
    return r;
}

// MMQ as prefill.cpp runs a native layer: per group of 16 routed experts a gather, gate/up (2 FF rows), SwiGLU, q8_1 of H, down
struct MmqBufs {
    Dev xq, gu, h, hq, dm, ident, bounds, grp_gu, grp_d;
    MmqBufs(const Pair& p, int64_t rows)
        : xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * GU_ROWS * 4), h((size_t) rows * FF * 4),
          hq(mmq::q8_bytes(rows, FF)), dm((size_t) rows * N * 4), ident((size_t) rows * 4),
          bounds((size_t) (2 * (E + E / GROUP + 2)) * 4), grp_gu(GROUP * mmq::matrix_bytes(p.gu, GU_ROWS, N) + 4096),
          grp_d(GROUP * mmq::matrix_bytes(p.d, N, FF) + 4096) {}
};
void run_mmq(const Pair& p, const Geo& geo, mmq::Context& ctx, MmqBufs& b, const Routing& r, const float* x_dev,
             const int32_t* src_dev, const std::vector<const uint8_t*>& blob, int64_t rows, cudaStream_t s) {
    const size_t gub = mmq::matrix_bytes(p.gu, GU_ROWS, N), db = mmq::matrix_bytes(p.d, N, FF);
    std::vector<int32_t> order;
    for (int e = 0; e < E; ++e) if (r.cnt[(size_t) e] > 0) order.push_back(e);
    const size_t n = order.size(), ng = (n + GROUP - 1) / GROUP;
    std::vector<int32_t> bh(n + 1 + ng * (GROUP + 1));
    for (size_t j = 0; j < n; ++j) bh[j] = r.off[(size_t) order[j]];
    bh[n] = (int32_t) rows;
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            bh[n + 1 + g * (GROUP + 1) + i] = bh[std::min(n, g * GROUP + i)] - bh[g * GROUP];
    ck(cudaMemcpyAsync(b.bounds.p, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    mmq::iota(b.ident.as<int32_t>(), rows, s);
    mmq::quantize(x_dev, src_dev, b.xq.p, (int) p.gu, N, N, rows, s);
    for (size_t j = 0; j < n; ++j) {
        const size_t q = j % GROUP;
        const uint8_t* bl = blob[(size_t) order[j]];
        mmq::gather_native(bl, bl + geo.up_off, gub / 2, bl + geo.down_off, db, b.grp_gu.as<uint8_t>() + q * gub,
                           b.grp_d.as<uint8_t>() + q * db, s);
        if (q + 1 < GROUP && j + 1 < n) continue;
        const size_t j0 = j - q, g = j0 / GROUP;
        const int ngx = (int) (q + 1);
        const int64_t r0 = bh[j0], nr = bh[j + 1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, r.cnt[(size_t) order[i]]);
        ck(cudaMemsetAsync(b.grp_gu.as<uint8_t>() + (size_t) ngx * gub, 0, 4096, s), "tail");
        ck(cudaMemsetAsync(b.grp_d.as<uint8_t>() + (size_t) ngx * db, 0, 4096, s), "tail");
        mmq::Product gu;
        gu.w = b.grp_gu.p; gu.type = (int) p.gu; gu.w_rows = GU_ROWS; gu.w_cols = N; gu.expert_bytes = gub;
        gu.n = ngx; gu.xq = b.xq.p; gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = b.ident.as<int32_t>();
        gu.total_rows = rows; gu.max_rows = maxr; gu.dst = b.gu.as<float>(); gu.ld_dst = GU_ROWS;
        ctx.run(gu, s);
        mmq::swiglu(b.gu.as<float>() + r0 * GU_ROWS, b.h.as<float>() + r0 * FF, nr, FF, false, s);
        mmq::quantize(b.h.as<float>() + r0 * FF, nullptr, b.hq.p, (int) p.d, FF, FF, nr, s);
        mmq::Product dn;
        dn.w = b.grp_d.p; dn.type = (int) p.d; dn.w_rows = N; dn.w_cols = FF; dn.expert_bytes = db;
        dn.n = ngx; dn.xq = b.hq.p; dn.bounds = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        dn.ids = b.ident.as<int32_t>(); dn.total_rows = nr; dn.max_rows = maxr; dn.dst = b.dm.as<float>() + r0 * N;
        dn.ld_dst = N;
        ctx.run(dn, s);
    }
}

// the fused path: quantize, group on the device, then the expert range in one launch (E <= kMaxBatch)
struct FusedBufs {
    Dev xa, ha, dm, scratch, slot, src, ids;
    FusedBufs(int64_t rows)
        : xa(fused::act_bytes(T, N)), ha(fused::act_bytes(rows, FF)), dm((size_t) rows * N * 4),
          scratch(fused::group_bytes(rows, E)), slot((size_t) rows * 4), src((size_t) rows * 4), ids((size_t) rows * 4) {}
};
void run_fused(const Pair& p, const Geo& geo, FusedBufs& b, const float* x_dev, const std::vector<const uint8_t*>& blob,
               cudaStream_t s) {
    const int64_t rows = (int64_t) T * K;
    const fused::NativeGeom ng = geo.native(p);
    fused::quantize_act_native(x_dev, T, N, b.xa.p, s);
    fused::group(b.ids.as<int32_t>(), rows, K, E, b.scratch.p, b.slot.as<int32_t>(), b.src.as<int32_t>(), s);
    for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
        fused::Batch bt;
        bt.e0 = e0;
        bt.e1 = std::min(E, e0 + fused::kMaxBatch);
        for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob[(size_t) e];
        fused::experts_native(bt, ng, E, rows, b.scratch.p, b.xa.p, b.src.as<int32_t>(), b.ha.p, b.dm.as<float>(), s);
    }
}

std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}
std::vector<int32_t> download_i(const Dev& d, size_t n) {
    std::vector<int32_t> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}

}  // namespace

int main() {
    // the switch the fused kernels read (static, at first use): Qwen4's shape on, the fused path on
    setenv("STRATA_PF_FUSED_Q4", "1", 1);
    setenv("STRATA_PF_FUSED", "1", 1);
    if (!fused::native_set_shape(N, FF)) {
        std::printf("prefill_fused_q4_parity: the native kernels do not run n_embd %d / n_ff %d here (CUDA sm_80+ and "
                    "STRATA_PF_FUSED_Q4=1 are needed) - skipped\n", N, FF);
        return 77;
    }
    cudaStream_t s = nullptr;
    const int64_t rows = (int64_t) T * K;
    std::mt19937 rng(20260212u);
    const std::vector<float> x = make_x(rng);
    const std::vector<int32_t> ids = make_ids(rng);
    const Routing r = sort_rows(ids);
    Dev x_dev((size_t) T * N * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
    int failed = 0;
    for (const Pair& p : kPairs) {
        if (!fused::native_supported((int) p.gu, (int) p.d)) {
            std::printf("%-14s: the fused path does not take this pair on this device - skipped\n", p.name);
            continue;
        }
        const Geo geo(p);
        std::vector<std::vector<uint8_t>> host(E);   // one layer: every expert's blob
        for (int e = 0; e < E; ++e) host[(size_t) e] = make_blob(p, geo, rng);
        std::vector<Dev*> dev;
        std::vector<const uint8_t*> blob(E);
        for (int e = 0; e < E; ++e) {
            dev.push_back(new Dev(geo.bytes + 64));
            ck(cudaMemcpy(dev.back()->p, host[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
            blob[(size_t) e] = dev.back()->as<uint8_t>();
        }
        ck(cudaDeviceSynchronize(), "uploads");

        mmq::Context ctx;
        MmqBufs mb(p, rows);
        run_mmq(p, geo, ctx, mb, r, x_dev.as<float>(), src_dev.as<int32_t>(), blob, rows, s);

        FusedBufs fb(rows);
        ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
        ck(cudaMemset(fb.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");   // an unwritten row is NaN
        run_fused(p, geo, fb, x_dev.as<float>(), blob, s);
        ck(cudaStreamSynchronize(s), "sync");

        const std::vector<float> y_mmq = download(mb.dm, (size_t) rows * N), y_f = download(fb.dm, (size_t) rows * N);
        const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);
        // pair i: MMQ's row row_of[i], the fused path's slot[i]; the largest |MMQ| over all of them, and the RMS
        double max_abs = 0, max_ref = 0, e2 = 0, r2 = 0;
        bool finite = true;
        for (int64_t i = 0; i < rows; ++i) {
            const float* ym = y_mmq.data() + (size_t) r.row_of[(size_t) i] * N;
            const float* yf = y_f.data() + (size_t) slot[(size_t) i] * N;
            for (int o = 0; o < N; ++o) {
                if (!std::isfinite(yf[o])) { finite = false; break; }
                const double d = (double) yf[o] - ym[o];
                max_abs = std::max(max_abs, std::fabs(d));
                max_ref = std::max(max_ref, (double) std::fabs(ym[o]));
                e2 += d * d;
                r2 += (double) ym[o] * ym[o];
            }
        }
        const double max_rel = max_ref > 0 ? max_abs / max_ref : 0.0, rms_rel = r2 > 0 ? std::sqrt(e2 / r2) : 0.0;
        std::printf("%-14s: fused vs MMQ: max abs %.4e  max rel %.4e  rel RMS %.4e  (max |MMQ| %.4e)%s\n", p.name, max_abs,
                    max_rel, rms_rel, max_ref, finite ? "" : "  NON-FINITE OUTPUT");
        if (!finite) failed = 1;
        for (Dev* d : dev) delete d;
    }
    return failed;
}
