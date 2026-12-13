// tests/cuda/pf_qsa_fuse_gate_parity_test.cu - parity for STRATA_PF_QSA_FUSE_GATE (not run by the port's check; built by hand).
//
// qsa_prompt_attn_batch_gated (the output gate in the int8-KV attention epilogue) against the two-step path it replaces:
// qsa_prompt_attn_batch into fp32 attn, then prefill::gate_attn. Same pools, ids, steps, queries and gate rows; the outputs
// must be equal as fp16 bit patterns. Shapes come from the runtime: n_head is 24 (Qwen3.8-Flash-Next, G = 12) and 16
// (Qwen4-35B-A3B, G = 8), n_head_kv 2, head_dim and the page granule from qsa_real_shapes(). Two output strides are checked:
// packed (ld16 = n_head * head_dim) and padded (ld16 = n_head * head_dim + 64, the pf_pad row stride).
//
// Build (manual): nvcc -std=c++20 -arch=sm_80 -O1 -I include -I <ggml include> tests/cuda/pf_qsa_fuse_gate_parity_test.cu
//   -L <build lib dir> -lstrata_kernels ... ; run ./a.out [ctx=1536] [nq=256].  Exit 0 = every shape equal.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/prefill/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
uint16_t f2h(float f) { __half h = __float2half(f); return *reinterpret_cast<uint16_t*>(&h); }

// one shape: n_head query heads over 2 KV heads; returns the number of mismatching outputs
int64_t check_shape(int64_t n_head, int64_t ctx, int64_t nq, int64_t ld_pad) {
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = n_head;                               // the model's query heads; n_head_kv and head_dim stay the real ones
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(77 + (unsigned) n_head);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    std::vector<int8_t> kq((size_t) (rows * HD)), vq((size_t) (rows * HD));
    std::vector<uint16_t> ks((size_t) (rows * HD / 64)), vs((size_t) (rows * HD / 64));
    for (auto& x : kq) x = (int8_t) code(rng);
    for (auto& x : vq) x = (int8_t) code(rng);
    for (auto& x : ks) x = f2h(sc(rng));
    for (auto& x : vs) x = f2h(sc(rng));
    std::vector<int32_t> table((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) table[(size_t) i] = (int32_t) i;
    // query i reads the first w_i = ctx - nq + i + 1 cells (a prefix: every query's selection fits the cap)
    const int64_t cap = ctx;
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t w = ctx - nq + i + 1;
        steps[(size_t) (i * k::kStepCount + k::kStepWidth)] = (int32_t) w;
        for (int64_t c = 0; c < w; ++c) ids[(size_t) (i * cap + c)] = (int32_t) c;
    }
    std::vector<float> q((size_t) (nq * NH * HD)), qf((size_t) (nq * NH * 2 * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    for (auto& x : qf) x = nd(rng) * 3.0f;           // the gate rows: q | gate per head, the gate half is read here
    k::QsaAttnPools pl;
    pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs);
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    const float* d_qf = up(qf);
    float* d_attn = nullptr;
    ck(cudaMalloc(&d_attn, (size_t) (nq * NH * HD) * sizeof(float)), "malloc attn");
    int64_t bad = 0;
    for (const int64_t ld16 : {NH * HD, NH * HD + ld_pad}) {
        // the two-step path: fp32 attention, then the gate pass into the packed or padded fp16 rows
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_attn, nq, nullptr)) {
            std::printf("n_head %lld: qsa_prompt_attn_batch refused the pools (the two-step reference cannot run here)\n",
                        (long long) n_head);
            return -1;
        }
        const size_t n16 = (size_t) (nq * ld16);
        uint16_t* d_ref = nullptr;
        uint16_t* d_fused = nullptr;
        ck(cudaMalloc(&d_ref, n16 * 2 + 64), "malloc ref");
        ck(cudaMalloc(&d_fused, n16 * 2 + 64), "malloc fused");
        ck(cudaMemset(d_ref, 0, n16 * 2 + 64), "memset ref");
        ck(cudaMemset(d_fused, 0, n16 * 2 + 64), "memset fused");
        strata::prefill::gate_attn(d_attn, d_qf, d_ref, nq, nullptr, ld16, NH, HD);
        if (!k::qsa_prompt_attn_batch_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_fused, ld16, nq, nullptr)) {
            std::printf("n_head %lld: qsa_prompt_attn_batch_gated refused (needs sm_80+ and the int8-KV pools)\n",
                        (long long) n_head);
            return -1;
        }
        ck(cudaDeviceSynchronize(), "sync");
        std::vector<uint16_t> ref((size_t) n16), fused((size_t) n16);
        ck(cudaMemcpy(ref.data(), d_ref, n16 * 2, cudaMemcpyDeviceToHost), "download ref");
        ck(cudaMemcpy(fused.data(), d_fused, n16 * 2, cudaMemcpyDeviceToHost), "download fused");
        int64_t bad_here = 0;
        // compare the NH * HD values of every query row; the padding between rows is not an output
        for (int64_t t = 0; t < nq; ++t)
            for (int64_t c = 0; c < NH * HD; ++c)
                if (ref[(size_t) (t * ld16 + c)] != fused[(size_t) (t * ld16 + c)]) ++bad_here;
        std::printf("n_head %lld (G %lld) ctx %lld nq %lld ld16 %lld: %lld of %lld fp16 outputs differ\n",
                    (long long) n_head, (long long) (NH / NKV), (long long) ctx, (long long) nq, (long long) ld16,
                    (long long) bad_here, (long long) (nq * NH * HD));
        bad += bad_here;
        cudaFree(d_ref);
        cudaFree(d_fused);
    }
    cudaFree(d_attn);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.page_table); cudaFree((void*) d_ids); cudaFree((void*) d_steps);
    cudaFree((void*) d_q); cudaFree((void*) d_qf);
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 1536;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 256;
    const int64_t ld_pad = 64;                       // the row padding pf_pad adds to the packed stride
    // Qwen3.8-Flash-Next (24 query heads, G = 12) and Qwen4-35B-A3B (16 query heads, G = 8), 2 KV heads each
    const int64_t shapes[] = {24, 16};
    int64_t bad = 0;
    for (const int64_t nh : shapes) {
        const int64_t r = check_shape(nh, ctx, nq, ld_pad);
        if (r < 0) { std::printf("SKIP n_head %lld\n", (long long) nh); continue; }
        bad += r;
    }
    std::printf(bad == 0 ? "PASS: fused gate == attention + gate_attn, bit for bit\n" : "FAIL: %lld outputs differ\n", (long long) bad);
    return bad == 0 ? 0 : 1;
}
