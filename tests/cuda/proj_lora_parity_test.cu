// tests/cuda/proj_lora_parity_test.cu - the user-adapter apply (proj_lora.hpp) against the float reference (lora_adapter.hpp).
// Written for the GPU runs; not run in the CPU-only build.  Exit 77 without a CUDA device (the test is skipped there).
//   * host checks (no device needed): the base-name map (proj_lora_target_of) for the projections, and the refusals.
//   * one projection (blk.3.attn_q.weight, a QSA-style target), scale alpha / r = 2, f32 input:
//       n_tok = 1 (the custom kernels) and n_tok = 16 (above the cuBLAS threshold of 8): y == y0 + scale * B (A x) within 1e-4.
//   * the same with FP16 input (the f16 entry point): the reference uses the FP16-rounded input.
//   * a layer or target with no pair: the output is byte-identical to its input (the hook returns before any launch).
//   * an empty registry (after proj_lora_free): byte-identical output for both entry points, and proj_lora_active() is false.
#include "strata/kernels/proj_lora.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/artifact/lora_adapter.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels;

namespace {

int failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++failures;                                                        \
        }                                                                      \
    } while (0)

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// max |got - want| over the block, relative to max(1, |want|)
// the reference the GPU is held to, summed in double: at rank 512 over 2048 inputs a float32 reference is itself off by
// more than the tolerance
void add_reference_double(const strata::lora::Pair& p, float scale, const float* x, float* y) {
    std::vector<double> t((size_t) p.rank, 0.0);
    for (int64_t k = 0; k < p.rank; ++k)
        for (int64_t i = 0; i < p.in; ++i) t[(size_t) k] += (double) p.a[(size_t) (k * p.in + i)] * x[i];
    for (int64_t o = 0; o < p.out; ++o) {
        double acc = 0.0;
        for (int64_t k = 0; k < p.rank; ++k) acc += (double) p.b[(size_t) (o * p.rank + k)] * t[(size_t) k];
        y[o] = (float) ((double) y[o] + (double) scale * acc);
    }
}

double max_rel_err(const std::vector<float>& got, const std::vector<float>& want) {
    double worst = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double d = std::fabs((double) got[i] - (double) want[i]) / std::max(1.0, std::fabs((double) want[i]));
        if (d > worst) worst = d;
    }
    return worst;
}

void host_checks() {
    int64_t layer = -1;
    LoopTarget t = LoopTarget::kGdnQkv;
    CHECK(proj_lora_target_of("blk.3.attn_q.weight", layer, t) && layer == 3 && t == LoopTarget::kQsaQ, "attn_q maps to QSA q");
    CHECK(proj_lora_target_of("blk.12.attn_qkv.weight", layer, t) && layer == 12 && t == LoopTarget::kGdnQkv, "attn_qkv maps to GDN qkv");
    CHECK(proj_lora_target_of("blk.0.attn_gate.weight", layer, t) && t == LoopTarget::kGdnZ, "attn_gate maps to GDN z");
    CHECK(proj_lora_target_of("blk.0.ssm_alpha.weight", layer, t) && t == LoopTarget::kGdnA, "ssm_alpha maps to GDN a");
    CHECK(proj_lora_target_of("blk.0.ssm_beta.weight", layer, t) && t == LoopTarget::kGdnB, "ssm_beta maps to GDN b");
    CHECK(proj_lora_target_of("blk.0.ssm_out.weight", layer, t) && t == LoopTarget::kGdnOut, "ssm_out maps to GDN out");
    CHECK(proj_lora_target_of("blk.7.attn_output.weight", layer, t) && t == LoopTarget::kQsaO, "attn_output maps to QSA o");
    CHECK(proj_lora_target_of("blk.7.ffn_down_shexp.weight", layer, t) && t == LoopTarget::kShDown, "ffn_down_shexp maps to down");
    CHECK(!proj_lora_target_of("blk.7.ffn_gate_inp.weight", layer, t), "the router is not a user target");
    CHECK(!proj_lora_target_of("blk.7.ffn_gate_exps.weight", layer, t), "the experts are not user targets");
    CHECK(!proj_lora_target_of("token_embd.weight", layer, t), "the embedding is not a user target");
    CHECK(!proj_lora_target_of("blk.x.attn_q.weight", layer, t), "a non-numeric layer is refused");
    CHECK(!proj_lora_target_of("blk.3.attn_q.bias", layer, t), "a bias is refused");
}

// Builds one adapter with one pair on blk.3.attn_q.weight.
// gdn_ab_multi_add: a zero delta must give gdn_ab_multi's bytes (an adapter at scale 0 changes nothing); a delta must act as an
// addition before the activation.  dt is large and negative in the reference trick below so softplus(a + dt) stays finite.
void gdn_add_parity(int N, int H, int T, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * N), dt(H), a(H), zero((size_t) T * H, 0.0f), add((size_t) T * H);
    std::vector<uint16_t> wa((size_t) H * N), wb((size_t) H * N);
    for (float& v : x) v = nd(rng) * 0.1f;
    for (int i = 0; i < H; ++i) { dt[i] = nd(rng); a[i] = std::fabs(nd(rng)); }
    for (size_t i = 0; i < wa.size(); ++i) {
        wa[i] = __bfloat16_as_ushort(__float2bfloat16(nd(rng) * 0.05f));
        wb[i] = __bfloat16_as_ushort(__float2bfloat16(nd(rng) * 0.05f));
    }
    for (float& v : add) v = 0.5f;
    auto dev = [](const void* h, size_t bytes) { void* d = nullptr; cudaMalloc(&d, bytes); cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice); return d; };
    float* dx = (float*) dev(x.data(), x.size() * 4);
    float* ddt = (float*) dev(dt.data(), dt.size() * 4);
    float* da = (float*) dev(a.data(), a.size() * 4);
    float* dz = (float*) dev(zero.data(), zero.size() * 4);
    float* dd = (float*) dev(add.data(), add.size() * 4);
    uint16_t* dwa = (uint16_t*) dev(wa.data(), wa.size() * 2);
    uint16_t* dwb = (uint16_t*) dev(wb.data(), wb.size() * 2);
    float *g = nullptr, *b = nullptr;
    cudaMalloc(&g, (size_t) T * H * 4);
    cudaMalloc(&b, (size_t) T * H * 4);
    auto take = [&](std::vector<float>& gh, std::vector<float>& bh) {
        gh.resize((size_t) T * H);
        bh.resize((size_t) T * H);
        cudaDeviceSynchronize();
        cudaMemcpy(gh.data(), g, gh.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(bh.data(), b, bh.size() * 4, cudaMemcpyDeviceToHost);
    };
    std::vector<float> g0, b0, g1, b1, g2, b2;
    gdn_ab_multi(dx, dwa, dwb, ddt, da, g, b, N, H, T, nullptr);
    take(g0, b0);
    gdn_ab_multi_add(dx, dwa, dwb, ddt, da, dz, dz, g, b, N, H, T, nullptr);
    take(g1, b1);
    CHECK(same_bytes(g0, g1) && same_bytes(b0, b1), "gdn_ab: a zero delta changes no bit");
    gdn_ab_multi_add(dx, dwa, dwb, ddt, da, dd, dd, g, b, N, H, T, nullptr);
    take(g2, b2);
    double worst = 0.0;
    for (size_t i = 0; i < g0.size(); ++i) {   // recover each sum from the output, then the difference is the delta
        const int h = (int) (i % (size_t) H);
        const double before = std::log(std::expm1((double) g0[i] / a[h])), after = std::log(std::expm1((double) g2[i] / a[h]));
        const double bb = std::log((double) b0[i] / (1.0 - b0[i])), ba = std::log((double) b2[i] / (1.0 - b2[i]));
        worst = std::max({worst, std::fabs(after - before - 0.5), std::fabs(ba - bb - 0.5)});
    }
    std::fprintf(stderr, "gdn_ab add: n_tok %d, worst |recovered delta - 0.5| %.3g\n", T, worst);
    CHECK(worst < 1e-3, "gdn_ab: the delta adds before the activation");
    for (void* q : {(void*) dx, (void*) ddt, (void*) da, (void*) dz, (void*) dd, (void*) dwa, (void*) dwb, (void*) g, (void*) b}) cudaFree(q);
}

strata::lora::Adapter make_adapter(int64_t in, int64_t out, int64_t rank, uint32_t seed) {
    strata::lora::Adapter ad;
    ad.path = "synthetic";
    ad.alpha = 2.0f * (float) rank;   // alpha / r = 2
    ad.rslora = false;
    strata::lora::Pair p;
    p.base = "blk.3.attn_q.weight";
    p.in = in;
    p.out = out;
    p.rank = rank;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-0.5f, 0.5f);
    p.a.resize((size_t) (rank * in));
    p.b.resize((size_t) (out * rank));
    for (float& v : p.a) v = u(rng);
    for (float& v : p.b) v = u(rng);
    ad.pairs.push_back(std::move(p));
    return ad;
}

// y[t] = y0[t] + the reference apply of row t, for n_tok rows; x is row-major with x_ld, y with y_ld.
void reference_rows(const strata::lora::Adapter& ad, float user_scale, const std::vector<float>& x, int x_ld,
                    std::vector<float>& y, int y_ld, int n_tok) {
    const strata::lora::Pair& p = ad.pairs[0];
    const float scale = strata::lora::lora_scale(ad, p, user_scale);
    for (int t = 0; t < n_tok; ++t)
        add_reference_double(p, scale, x.data() + (size_t) t * (size_t) x_ld, y.data() + (size_t) t * (size_t) y_ld);
}

// The hook on one projection, f32 and f16 input, against the reference; returns after its checks.
void parity_one(int64_t in, int64_t out, int64_t rank, int n_tok, uint32_t seed) {
    const strata::lora::Adapter ad = make_adapter(in, out, rank, seed);
    std::vector<ProjLoraSource> src = {{"synthetic", &ad, 1.0f}};
    std::vector<ProjLoraReport> rep;
    std::string err;
    CHECK(proj_lora_load(src, 4, rep, err), err.c_str());
    if (rep.size() != 1) return;
    CHECK(rep[0].rank == rank && rep[0].projections == 1, "report: rank and projections");
    CHECK(rep[0].scale == 2.0f, "report: the folded scale is alpha / r = 2");
    CHECK(proj_lora_active() && proj_lora_has(3, LoopTarget::kQsaQ), "the pair is registered on (3, attn_q)");
    CHECK(!proj_lora_has(2, LoopTarget::kQsaQ) && !proj_lora_has(3, LoopTarget::kQsaK), "no pair on other layers or targets");

    const int ld_x = (int) in + 3, ld_y = (int) out + 5;   // strides wider than the rows
    std::mt19937 rng(seed * 7 + 1);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    std::vector<float> x((size_t) n_tok * ld_x, 0.0f), y0((size_t) n_tok * ld_y, 0.0f);
    for (float& v : x) v = u(rng);
    for (float& v : y0) v = u(rng);

    // f32
    {
        std::vector<float> want = y0;
        reference_rows(ad, 1.0f, x, ld_x, want, ld_y, n_tok);
        float *dx = nullptr, *dy = nullptr;
        CHECK(cudaMalloc(&dx, x.size() * sizeof(float)) == cudaSuccess && cudaMalloc(&dy, y0.size() * sizeof(float)) == cudaSuccess,
              "device buffers");
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dy, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice);
        proj_lora_add(dx, ld_x, dy, ld_y, 3, LoopTarget::kQsaQ, n_tok, nullptr, kProjLoraSlotMain);
        std::vector<float> got(y0.size());
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "f32 apply ran");
        cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double e = max_rel_err(got, want);
        std::fprintf(stderr, "f32 n_tok %d in %lld out %lld rank %lld: max rel err %.3g\n", n_tok, (long long) in, (long long) out,
                     (long long) rank, e);
        CHECK(e < 1e-4, "f32 apply matches the reference");
        cudaFree(dx);
        cudaFree(dy);
    }
    // f16 input: the reference reads the FP16-rounded values
    {
        std::vector<uint16_t> xh(x.size());
        std::vector<float> xr(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            const __half h = __float2half(x[i]);
            std::memcpy(&xh[i], &h, sizeof(uint16_t));
            xr[i] = __half2float(h);
        }
        std::vector<float> want = y0;
        reference_rows(ad, 1.0f, xr, ld_x, want, ld_y, n_tok);
        uint16_t* dx = nullptr;
        float* dy = nullptr;
        CHECK(cudaMalloc(&dx, xh.size() * sizeof(uint16_t)) == cudaSuccess && cudaMalloc(&dy, y0.size() * sizeof(float)) == cudaSuccess,
              "device buffers (f16)");
        cudaMemcpy(dx, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dy, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice);
        proj_lora_add_f16(dx, ld_x, dy, ld_y, 3, LoopTarget::kQsaQ, n_tok, nullptr, kProjLoraSlotMain);
        std::vector<float> got(y0.size());
        CHECK(cudaDeviceSynchronize() == cudaSuccess, "f16 apply ran");
        cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        const double e = max_rel_err(got, want);
        std::fprintf(stderr, "f16 n_tok %d: max rel err %.3g\n", n_tok, e);
        CHECK(e < 1e-4, "f16 apply matches the reference");
        cudaFree(dx);
        cudaFree(dy);
    }
    // no pair on this (layer, target): the output is byte-identical to the input
    {
        float* dy = nullptr;
        CHECK(cudaMalloc(&dy, y0.size() * sizeof(float)) == cudaSuccess, "device buffer (untouched)");
        cudaMemcpy(dy, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice);
        std::vector<float> x_dummy(x.size(), 0.5f);
        float* dx = nullptr;
        cudaMalloc(&dx, x_dummy.size() * sizeof(float));
        cudaMemcpy(dx, x_dummy.data(), x_dummy.size() * sizeof(float), cudaMemcpyHostToDevice);
        proj_lora_add(dx, ld_x, dy, ld_y, 2, LoopTarget::kQsaQ, n_tok, nullptr, kProjLoraSlotMain);
        proj_lora_add(dx, ld_x, dy, ld_y, 3, LoopTarget::kQsaK, n_tok, nullptr, kProjLoraSlotMain);
        std::vector<float> got(y0.size());
        cudaDeviceSynchronize();
        cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        CHECK(same_bytes(got, y0), "a (layer, target) with no pair is byte-identical");
        cudaFree(dx);
        cudaFree(dy);
    }
    proj_lora_free();
}

// The empty registry: both entry points return without touching y.
void empty_registry_identity() {
    proj_lora_free();
    CHECK(!proj_lora_active(), "the registry is empty after free");
    const int n_tok = 3, ld = 40;
    std::vector<float> y0((size_t) n_tok * ld), x((size_t) n_tok * ld, 1.0f);
    for (size_t i = 0; i < y0.size(); ++i) y0[i] = 0.001f * (float) i - 0.3f;
    std::vector<uint16_t> xh(x.size(), 0x3c00);   // 1.0 in FP16
    float *dx = nullptr, *dy = nullptr;
    uint16_t* dxh = nullptr;
    cudaMalloc(&dx, x.size() * sizeof(float));
    cudaMalloc(&dxh, xh.size() * sizeof(uint16_t));
    cudaMalloc(&dy, y0.size() * sizeof(float));
    cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dxh, xh.data(), xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y0.data(), y0.size() * sizeof(float), cudaMemcpyHostToDevice);
    for (int l = 0; l < 4; ++l) {
        proj_lora_add(dx, ld, dy, ld, l, LoopTarget::kGdnQkv, n_tok, nullptr, kProjLoraSlotMain);
        proj_lora_add(dx, ld, dy, ld, l, LoopTarget::kShDown, 16, nullptr, kProjLoraSlotShared);
        proj_lora_add_f16(dxh, ld, dy, ld, l, LoopTarget::kQsaO, n_tok, nullptr, kProjLoraSlotSide);
    }
    std::vector<float> got(y0.size());
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "empty registry: no error");
    cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    CHECK(same_bytes(got, y0), "empty registry: the output is byte-identical");
    cudaFree(dx);
    cudaFree(dxh);
    cudaFree(dy);
}

}  // namespace

int main() {
    host_checks();
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::fprintf(stderr, "no CUDA device: device checks skipped\n");
        return failures == 0 ? 77 : 1;
    }
    empty_registry_identity();
    parity_one(256, 192, 8, 1, 11);     // decode-sized row: the custom kernels
    parity_one(256, 192, 8, 16, 12);    // above the cuBLAS threshold
    parity_one(300, 96, 16, 33, 13);    // odd widths, rank 16, 33 rows (above the cuBLAS threshold)
    parity_one(2048, 512, 64, 4, 14);   // rank 64, a wide input
    parity_one(2048, 512, (int64_t) strata::lora::kMaxRank, 1, 15);    // the largest rank the loader takes, one token
    parity_one(2048, 512, (int64_t) strata::lora::kMaxRank, 16, 16);   // and above the cuBLAS threshold
    gdn_add_parity(2048, 32, 1, 17);
    gdn_add_parity(2048, 32, 8, 18);
    std::fprintf(stderr, failures == 0 ? "proj_lora_parity_test: PASS\n" : "proj_lora_parity_test: %d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
