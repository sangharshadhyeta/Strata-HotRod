// Step 1 of the donor experts on the tiers (PLAN "Donor experts on the tiers"): one donor expert computed on the GPU from a
// VRAM slot (its native blob copied there, as the expert cache does) against the CPU pool's result for the same blob and
// input, and the time of each.  No engine state.  Usage: donor_gpu_test <row spec> [experts] [repeats]
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/qdh/row.hpp"
#include "../../src/dsv41/ds4_iq.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = strata::kernels::cpu;
namespace iq = strata::ds4::gguf::iq;

#define CK(x)                                                                                        \
    do {                                                                                             \
        const cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); return 1; } \
    } while (0)

// per 32 values: the scale max|x| / 127 and the rounded int8 (ds4_gguf.cu's q8_quant)
static void q8(const float* x, int n, int8_t* q, float* d) {
    for (int b = 0; b < n / 32; ++b) {
        float am = 0.0f;
        for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(x[b * 32 + i]));
        d[b] = am / 127.0f;
        for (int i = 0; i < 32; ++i) q[b * 32 + i] = (int8_t) (am > 0.0f ? std::lrintf(x[b * 32 + i] / d[b]) : 0);
    }
}

template <class T> static T* dev(size_t n) {
    T* p = nullptr;
    return cudaMalloc(&p, n * sizeof(T)) == cudaSuccess ? p : nullptr;
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: donor_gpu_test <row spec> [experts] [repeats]\n"); return 2; }
    const int n_exp = argc > 2 ? std::atoi(argv[2]) : 16, reps = argc > 3 ? std::atoi(argv[3]) : 50;
    std::vector<strata::qdh::RowSpec> specs;
    std::string err;
    if (!strata::qdh::load_spec_rows(argv[1], specs, err) || specs.empty()) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    strata::qdh::QdhRow row;
    if (!row.open(specs[0], 2048, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    const cpu::NativeFmt& f = row.native_format();
    const int Q = (int) row.donor_n_embd(), F = (int) row.donor_n_ff(), NE = (int) row.donor_n_expert();
    std::printf("donor expert: n_embd %d, n_ff %d, types gate/up %d down %d, blob %.2f MiB\n", Q, F, f.gu_type, f.d_type, f.bytes / 1048576.0);
    if (!iq::supported(f.gu_type) || !iq::supported(f.d_type)) { std::fprintf(stderr, "no GPU kernel for these types\n"); return 1; }

    cpu::ExpertPool pool(6, true, true);
    uint8_t* slot = dev<uint8_t>(f.bytes);
    int8_t *xq = dev<int8_t>(Q), *hq = dev<int8_t>(F);
    float *xd = dev<float>(Q / 32), *hd = dev<float>(F / 32), *h = dev<float>(F), *part = dev<float>(Q);
    unsigned long long* plan = dev<unsigned long long>(1);
    if (!slot || !xq || !hq || !xd || !hd || !h || !part || !plan) { std::fprintf(stderr, "no device memory\n"); return 1; }
    const unsigned long long slot_at = (unsigned long long) slot;
    CK(cudaMemcpy(plan, &slot_at, sizeof slot_at, cudaMemcpyHostToDevice));

    std::vector<uint8_t> raw(f.bytes + 64), act(cpu::kNativeActBytes + 64);
    uint8_t* blob = raw.data() + (64 - (uintptr_t) raw.data() % 64) % 64;
    uint8_t* nact = act.data() + (64 - (uintptr_t) act.data() % 64) % 64;
    std::mt19937 rng(7);
    std::normal_distribution<float> N(0.0f, 1.0f);
    std::vector<float> x(Q), yc(Q), yg(Q), hh(F), sc(Q / 32), sh(F / 32);
    std::vector<int8_t> bx(Q), bh(F);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    for (const float limit : {0.0f, 10.0f}) {
        double worst_cos = 1.0, worst_rel = 0.0, t_cpu = 0, t_gu = 0, t_dn = 0, t_up = 0;
        for (int k = 0; k < n_exp; ++k) {
            const int64_t e = (int64_t) (rng() % (unsigned) NE);
            if (!row.read_blob(e, blob, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
            for (float& v : x) v = N(rng);
            cpu::native_quant_act(f, x.data(), nact);
            cpu::ExpertJobMulti j;
            j.blob = blob;
            j.nt = 1;
            j.nact[0] = nact;
            j.out[0] = yc.data();
            pool.run_split_multi_native(f, &j, 1);   // once to warm the pages
            auto a0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) pool.run_split_multi_native(f, &j, 1);
            t_cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count() / reps;

            auto a1 = std::chrono::steady_clock::now();
            CK(cudaMemcpy(slot, blob, f.bytes, cudaMemcpyHostToDevice));
            CK(cudaDeviceSynchronize());
            t_up += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a1).count();
            q8(x.data(), Q, bx.data(), sc.data());
            CK(cudaMemcpy(xq, bx.data(), Q, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(xd, sc.data(), Q / 32 * 4, cudaMemcpyHostToDevice));
            iq::Args a{};
            a.plan_ptr = plan;
            a.tr[0] = 0; a.tr[1] = f.up_off; a.tr[2] = f.down_off;
            a.n_embd = Q; a.n_ff = F; a.limit = limit;
            a.xq = xq; a.xd = xd; a.hq = hq; a.hd = hd; a.h = h; a.part = part;
            a.tg = f.gu_type; a.td = f.d_type;
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            float ms = 0;
            auto timed = [&](bool (*fn)(const iq::Args&, int, int, cudaStream_t), double& acc) {
                (void) fn(a, 1, 1, s);   // warm
                cudaEventRecord(e0, s);
                for (int r = 0; r < reps; ++r)
                    if (!fn(a, 1, 1, s)) return false;
                cudaEventRecord(e1, s);
                if (cudaEventSynchronize(e1) != cudaSuccess) return false;
                cudaEventElapsedTime(&ms, e0, e1);
                acc += ms / reps;
                return true;
            };
            if (!timed(iq::gate_up, t_gu)) { std::fprintf(stderr, "gate_up refused\n"); return 1; }
            CK(cudaMemcpy(hh.data(), h, F * 4, cudaMemcpyDeviceToHost));
            q8(hh.data(), F, bh.data(), sh.data());
            CK(cudaMemcpy(hq, bh.data(), F, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(hd, sh.data(), F / 32 * 4, cudaMemcpyHostToDevice));
            if (!timed(iq::down, t_dn)) { std::fprintf(stderr, "down refused\n"); return 1; }
            CK(cudaMemcpy(yg.data(), part, Q * 4, cudaMemcpyDeviceToHost));
            double dot = 0, nc = 0, ng = 0, d2 = 0;
            for (int i = 0; i < Q; ++i) {
                dot += (double) yc[i] * yg[i]; nc += (double) yc[i] * yc[i]; ng += (double) yg[i] * yg[i];
                d2 += (double) (yc[i] - yg[i]) * (yc[i] - yg[i]);
            }
            const double cs = dot / (std::sqrt(nc * ng) + 1e-30), rel = std::sqrt(d2 / (nc + 1e-30));
            if (!(cs >= worst_cos)) worst_cos = cs;
            if (!(rel <= worst_rel)) worst_rel = rel;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        std::printf("swiglu clamp %4.1f, %d experts: worst cos %.6f, worst rel err %.5f | ms per expert: CPU %.3f, GPU %.3f (gate/up %.3f + down %.3f), copy into the slot %.3f\n",
                    limit, n_exp, worst_cos, worst_rel, t_cpu / n_exp, (t_gu + t_dn) / n_exp, t_gu / n_exp, t_dn / n_exp, t_up / n_exp);
    }
    return 0;
}
