// sp41_parity: the step-41 single-pass kernels (k_sp_*) against a CPU reference of the step-37 pipeline.
// Tiny: 3 rows, the real widths.  Compiles into the test binary with the kernel file included.
#include "../../src/kernels/cuda/qdh_row_apply.cu"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;

static float frand(uint32_t& s) {
    s = s * 1103515245u + 12345u;
    return (float)((double)(s >> 8) / 16777216.0 * 2.0 - 1.0) * 0.5f;
}

int main() {
    const int Q = 5120, n = 3;
    const int64_t pos0 = 1000;
    uint32_t seed = 42;
    std::vector<float> q(n * Q), ple(n * 2048), ple_mean(2048), anorm(Q), qanorm(1280), kvnorm(512), sinks(64), freqs(32), g(n, 1.0f);
    std::vector<uint16_t> q_a((size_t)5120 * 1280), q_b((size_t)1280 * 32768), kv((size_t)5120 * 512),
        wo_a((size_t)4096 * 8192), wo_b((size_t)8192 * 5120), pleW((size_t)2048 * Q);
    for (auto& v : q) v = frand(seed);
    for (auto& v : ple) v = frand(seed);
    for (auto& v : ple_mean) v = frand(seed) * 0.1f;
    for (auto& v : anorm) v = 1.0f + frand(seed) * 0.1f;
    for (auto& v : qanorm) v = 1.0f + frand(seed) * 0.1f;
    for (auto& v : kvnorm) v = 1.0f + frand(seed) * 0.1f;
    for (auto& v : sinks) v = frand(seed);
    for (int k = 0; k < 32; ++k) freqs[k] = powf(10000.0f, -(float)k / 32.0f);
    for (auto& v : q_a) v = f16_from_f32(frand(seed) * 0.05f);
    for (auto& v : q_b) v = f16_from_f32(frand(seed) * 0.05f);
    for (auto& v : kv) v = f16_from_f32(frand(seed) * 0.05f);
    for (auto& v : wo_a) v = f16_from_f32(frand(seed) * 0.05f);
    for (auto& v : wo_b) v = f16_from_f32(frand(seed) * 0.05f);
    for (auto& v : pleW) v = f16_from_f32(frand(seed) * 0.05f);

    auto dup = [](const void* h, size_t bytes) {
        void* d = nullptr;
        if (cudaMalloc(&d, bytes) != cudaSuccess) { std::printf("cudaMalloc failed\n"); exit(1); }
        if (h != nullptr && cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice) != cudaSuccess) { std::printf("cudaMemcpy up failed\n"); exit(1); }
        if (h == nullptr && cudaMemset(d, 0, bytes) != cudaSuccess) { std::printf("cudaMemset failed\n"); exit(1); }
        return d;
    };
    float *d_q = nullptr, *d_xn, *d_u, *d_kk, *d_oa, *d_attn;
    uint16_t *d_qring, *d_kring;
    d_q = (float*)dup(q.data(), n * Q * 4);
    d_xn = (float*)dup(nullptr, 128 * Q * 4);
    d_u = (float*)dup(nullptr, 128 * 1280 * 4);
    d_kk = (float*)dup(nullptr, 128 * 512 * 4);
    d_oa = (float*)dup(nullptr, 128 * 8192 * 4);
    d_attn = (float*)dup(nullptr, 128 * 32768 * 4);
    d_qring = (uint16_t*)dup(nullptr, 256 * 32768 * 2);
    d_kring = (uint16_t*)dup(nullptr, 256 * 512 * 2);

    QdhRowArgs a{};
    a.n = n; a.Q = Q; a.H = Q;
    a.q = d_q; a.g = (float*)dup(g.data(), n * 4);
    a.ple = (float*)dup(ple.data(), n * 2048 * 4);
    a.pleW = (uint16_t*)dup(pleW.data(), pleW.size() * 2);
    a.ple_mean = (float*)dup(ple_mean.data(), 2048 * 4);
    a.attn.q_a = (uint16_t*)dup(q_a.data(), q_a.size() * 2);
    a.attn.q_b = (uint16_t*)dup(q_b.data(), q_b.size() * 2);
    a.attn.kv = (uint16_t*)dup(kv.data(), kv.size() * 2);
    a.attn.wo_a = (uint16_t*)dup(wo_a.data(), wo_a.size() * 2);
    a.attn.wo_b = (uint16_t*)dup(wo_b.data(), wo_b.size() * 2);
    a.attn.attn_norm = (float*)dup(anorm.data(), Q * 4);
    a.attn.q_a_norm = (float*)dup(qanorm.data(), 1280 * 4);
    a.attn.kv_a_norm = (float*)dup(kvnorm.data(), 512 * 4);
    a.attn.sinks = (float*)dup(sinks.data(), 64 * 4);
    a.attn.xn = d_xn; a.attn.u = d_u; a.attn.kk = d_kk; a.attn.oa = d_oa;
    a.freqs = (float*)dup(freqs.data(), 32 * 4);
    a.pos0 = pos0;
    a.qring = d_qring; a.kring = d_kring; a.attn_o = d_attn;

    launch_single_pass(a, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("sync: %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }

    std::vector<float> hq(n * Q);
    cudaMemcpy(hq.data(), d_q, n * Q * 4, cudaMemcpyDeviceToHost);
    std::vector<uint16_t> hqr((size_t)256 * 32768), hkr(256 * 512);
    cudaMemcpy(hqr.data(), d_qring, hqr.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hkr.data(), d_kring, hkr.size() * 2, cudaMemcpyDeviceToHost);
    std::vector<float> hattn(n * 32768), hoa(n * 8192), hxu(n * 1280), hxk(n * 512), hxn(n * Q);
    cudaMemcpy(hattn.data(), d_attn, n * 32768 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hoa.data(), d_oa, n * 8192 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hxu.data(), d_u, n * 1280 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hxk.data(), d_kk, n * 512 * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(hxn.data(), d_xn, n * Q * 4, cudaMemcpyDeviceToHost);

    std::vector<uint16_t> kqr = hqr, kkr = hkr;   // the kernel's rings, before the reference overwrites them
    // ---- the CPU reference: the step-37 pipeline ----
    auto rms = [](const float* v, int d) {
        float ss = 0; for (int i = 0; i < d; ++i) ss += v[i] * v[i];
        return 1.0f / sqrtf(ss / d + 1e-6f);
    };
    double worst = 0; int worst_at = -1;
    // stage errors
    double e_xn = 0, e_u = 0, e_qr = 0, e_kr = 0, e_attn = 0, e_oa = 0, e_q = 0;
    std::vector<float> xn(n * Q), u(n * 1280), kk(n * 512), attn_o(n * 32768), oa(n * 8192);
    for (int m = 0; m < n; ++m) {
        // k_ple runs before the norm in the engine: the table input is part of the q that gets rmsnormed
        std::vector<float> qd(Q);
        for (int o = 0; o < Q; ++o) {
            float ple_acc = 0;
            for (int k2 = 0; k2 < 2048; ++k2) ple_acc += (ple[(size_t)m * 2048 + k2] - ple_mean[k2]) * f32_from_f16(pleW[(size_t)k2 * Q + o]);
            qd[o] = q[m * Q + o] + ple_acc;
        }
        const float* qt = qd.data();
        float inv = rms(qt, Q);
        for (int i = 0; i < Q; ++i) xn[m * Q + i] = qt[i] * inv * anorm[i];
        for (int o = 0; o < 1280; ++o) {
            float acc = 0; for (int i = 0; i < Q; ++i) acc += xn[m * Q + i] * f32_from_f16(q_a[(size_t)i * 1280 + o]);
            u[m * 1280 + o] = acc;
        }
        float inv2 = rms(&u[m * 1280], 1280);
        for (int i = 0; i < 1280; ++i) u[m * 1280 + i] *= inv2 * qanorm[i];
        for (int o = 0; o < 512; ++o) {
            float acc = 0; for (int i = 0; i < Q; ++i) acc += xn[m * Q + i] * f32_from_f16(kv[(size_t)i * 512 + o]);
            kk[m * 512 + o] = acc;
        }
        const int64_t p = pos0 + m;
        // kring
        float invk = rms(&kk[m * 512], 512);
        for (int o = 0; o < 512; ++o) {
            if (o < 448) hkr[(size_t)(p & 255) * 512 + o] = f16_from_f32(kk[m * 512 + o] * invk * kvnorm[o]);
        }
        for (int pi = 0; pi < 32; ++pi) {
            const int w = 448 + 2 * pi;
            const float ang = (float)p * freqs[pi], c = cosf(ang), s = sinf(ang);
            const float x = kk[m * 512 + w] * invk * kvnorm[w], y = kk[m * 512 + w + 1] * invk * kvnorm[w + 1];
            hkr[(size_t)(p & 255) * 512 + w] = f16_from_f32(x * c - y * s);
            hkr[(size_t)(p & 255) * 512 + w + 1] = f16_from_f32(y * c + x * s);
        }
        // q_b -> qring
        for (int o = 0; o < 32768; ++o) {
            float acc = 0; for (int i = 0; i < 1280; ++i) acc += u[m * 1280 + i] * f32_from_f16(q_b[(size_t)i * 32768 + o]);
            const int w = o & 511;
            if (w < 448) {
                hqr[(size_t)(p & 255) * 32768 + o] = f16_from_f32(acc);
            } else if ((w & 1) == 0) {
                const int k = (w - 448) >> 1;
                float ab = 0; for (int i = 0; i < 1280; ++i) ab += u[m * 1280 + i] * f32_from_f16(q_b[(size_t)i * 32768 + o + 1]);
                const float ang = (float)p * freqs[k], c = cosf(ang), s = sinf(ang);
                hqr[(size_t)(p & 255) * 32768 + o] = f16_from_f32(acc * c - ab * s);
                hqr[(size_t)(p & 255) * 32768 + o + 1] = f16_from_f32(ab * c + acc * s);
            }
        }
        // attention
        const float scale = 1.0f / sqrtf(512.0f);
        for (int h = 0; h < 64; ++h) {
            float sc[128], mx = -1e30f;
            for (int j = 0; j < 128; ++j) {
                const int64_t pj = p - 127 + j;
                if (pj < 0) { sc[j] = -1e30f; continue; }
                float d = 0;
                for (int d2 = 0; d2 < 512; ++d2)
                    d += f32_from_f16(hqr[(size_t)(p & 255) * 32768 + h * 512 + d2]) * f32_from_f16(hkr[(size_t)(pj & 255) * 512 + d2]);
                sc[j] = d * scale;
                if (sc[j] > mx) mx = sc[j];
            }
            float den = expf(sinks[h] - mx);
            for (int j = 0; j < 128; ++j) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
            for (int d2 = 0; d2 < 512; ++d2) {
                float acc = 0;
                for (int j = 0; j < 128; ++j) {
                    const int64_t pj = p - 127 + j;
                    if (pj < 0) continue;
                    acc += sc[j] * f32_from_f16(hkr[(size_t)(pj & 255) * 512 + d2]);
                }
                attn_o[(size_t)m * 32768 + h * 512 + d2] = acc / den;
            }
            for (int k2 = 0; k2 < 32; ++k2) {
                const int w = 448 + 2 * k2;
                const float ang = (float)p * freqs[k2], c = cosf(ang), s = sinf(ang);
                float& A = attn_o[(size_t)m * 32768 + h * 512 + w];
                float& B = attn_o[(size_t)m * 32768 + h * 512 + w + 1];
                const float x = A, y = B;
                A = x * c + y * s; B = y * c - x * s;
            }
        }
        // wo_a + wo_b -> q
        for (int gi = 0; gi < 8; ++gi)
            for (int c = 0; c < 1024; ++c) {
                float acc = 0;
                for (int d = 0; d < 4096; ++d) {
                    const int flat = c * 4096 + d;
                    acc += attn_o[(size_t)m * 32768 + gi * 4096 + d] *
                           f32_from_f16(wo_a[((size_t)gi * 512 + (flat >> 13)) * 8192 + (flat & 8191)]);
                }
                oa[(size_t)m * 8192 + gi * 1024 + c] = acc;
            }
        for (int o = 0; o < Q; ++o) {
            float acc = 0;
            for (int i = 0; i < 8192; ++i) acc += oa[(size_t)m * 8192 + i] * f32_from_f16(wo_b[(size_t)i * Q + o]);
            // the kernel's q = input q + k_ple's table input + the attention's output (added by k_sp_g2)
            float ple_acc = 0;
            for (int k2 = 0; k2 < 2048; ++k2) ple_acc += (ple[(size_t)m * 2048 + k2] - ple_mean[k2]) * f32_from_f16(pleW[(size_t)k2 * Q + o]);
            const float ref = q[m * Q + o] + ple_acc + acc;
            const double err = fabs((double)hq[(size_t)m * Q + o] - (double)ref) / (fabs((double)ref) + 1.0);
            if (err > worst) { worst = err; worst_at = m * Q + o; }
        }
    }
    for (int m = 0; m < n; ++m) {
        for (int i = 0; i < Q; ++i) e_xn = std::fmax(e_xn, fabs((double)hxn[m * Q + i] - (double)xn[m * Q + i]));
        for (int i = 0; i < 1280; ++i) e_u = std::fmax(e_u, fabs((double)hxu[m * 1280 + i] - (double)u[m * 1280 + i]));
        for (int i = 0; i < 512; ++i) e_kr = std::fmax(e_kr, fabs((double)f32_from_f16(kkr[(size_t)((pos0 + m) & 255) * 512 + i]) - (double)f32_from_f16(hkr[(size_t)((pos0 + m) & 255) * 512 + i])));
        for (int i = 0; i < 32768; ++i) e_attn = std::fmax(e_attn, fabs((double)hattn[m * 32768 + i] - (double)attn_o[m * 32768 + i]));
        for (int i = 0; i < 8192; ++i) e_oa = std::fmax(e_oa, fabs((double)hoa[m * 8192 + i] - (double)oa[m * 8192 + i]));
        for (int o = 0; o < 32768; ++o) e_qr = std::fmax(e_qr, fabs((double)f32_from_f16(kqr[(size_t)((pos0 + m) & 255) * 32768 + o]) - (double)f32_from_f16(hqr[(size_t)((pos0 + m) & 255) * 32768 + o])));
    }
    std::printf("stage max abs err: xn %.3e u %.3e qring %.3e kring %.3e attn %.3e oa %.3e\n", e_xn, e_u, e_qr, e_kr, e_attn, e_oa);

    std::printf("sp41 parity: worst relative q error %.3e (at %d); %s\n", worst, worst_at, worst < 2e-2 ? "PASS" : "FAIL");
    return worst < 2e-2 ? 0 : 1;
}