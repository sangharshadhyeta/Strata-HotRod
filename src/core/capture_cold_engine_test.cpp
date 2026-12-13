// src/core/capture_cold_engine_test.cpp - engine check of the cold-expert samples (docs/SPEC-capture.md, E): a sampled
// entry's y equals the expert's output computed again from its x.  WRITTEN, NOT RUN in the capture-e step (no GPU run allowed
// there).  It needs a model pack and a stream of record frames captured from a STRATA_CAPTURE=1 run (the frames the engine wrote
// to STRATA_CAPTURE_FD, saved to a file).
//
//   capture_cold_engine_test <pack_dir> <n_layers> <n_expert> <n_embd> <frames.bin>
//
// Each frame: u32 body length | u32 crc32 | body (kind 5, u32 json length, json meta, x fp16, y fp16).  For each frame the
// expert blob is read from the pack and run through the same CPU pool entry the engine uses (one job, one token), from x,
// and the result is compared with the recorded y.  Exit 0 when every frame matches within fp16 rounding.
#include "strata/core/expert_source.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

float half_to_float(uint16_t h) {   // IEEE binary16 bits -> float (exact)
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {                       // subnormal: normalise
            uint32_t m = man, e = 127 - 15 + 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

uint32_t u32le(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24); }

}  // namespace

int main(int argc, char** argv) {
    if (argc != 6) {
        std::fprintf(stderr, "usage: %s <pack_dir> <n_layers> <n_expert> <n_embd> <frames.bin>\n", argv[0]);
        return 2;
    }
    const std::string pack = argv[1];
    const int64_t n_layers = std::atoll(argv[2]), n_expert = std::atoll(argv[3]), n_embd = std::atoll(argv[4]);
    std::string err;
    if (!strata::kernels::cpu::expert_layout_load(pack, n_layers, n_expert, err, n_embd, 0)) {
        std::fprintf(stderr, "layout: %s\n", err.c_str());
        return 1;
    }
    const bool native = strata::kernels::cpu::expert_layout().native;

    strata::core::FileExpertSource src;
    if (!src.open(pack, n_layers, n_expert, err)) {
        std::fprintf(stderr, "pack: %s\n", err.c_str());
        return 1;
    }
    std::FILE* f = std::fopen(argv[5], "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[5]);
        return 1;
    }

    strata::kernels::cpu::ExpertPool pool(1, false);
    int64_t frames = 0, bad = 0;
    double worst = 0.0;
    for (;;) {
        uint8_t head[8];
        if (std::fread(head, 1, 8, f) != 8) break;
        const uint32_t n = u32le(head);
        std::vector<uint8_t> body(n);
        if (n < 5 || std::fread(body.data(), 1, n, f) != n) break;
        // kind 5, u32 json length, json (fixed key order: the writer's), x (n_embd fp16), y (n_out fp16)
        const uint32_t jn = u32le(body.data() + 1);
        const std::string json((const char*) body.data() + 5, jn);
        long long layer = 0, expert = 0, token = 0, standin = 0, ne = 0, no = 0;
        if (std::sscanf(json.c_str(), "{\"layer\":%lld,\"expert\":%lld,\"token\":%lld,\"standin\":%lld,\"n_embd\":%lld,\"n_out\":%lld",
                        &layer, &expert, &token, &standin, &ne, &no) != 6 || ne != n_embd) {
            std::fprintf(stderr, "frame %lld: meta does not match this model\n", (long long) frames);
            return 1;
        }
        const uint8_t* xb = body.data() + 5 + jn;
        const uint8_t* yb = xb + 2 * (size_t) ne;
        std::vector<float> x((size_t) ne), y_rec((size_t) no), y_ref((size_t) no, 0.0f);
        for (long long i = 0; i < ne; ++i) x[(size_t) i] = half_to_float((uint16_t) (xb[2 * i] | (xb[2 * i + 1] << 8)));
        for (long long i = 0; i < no; ++i) y_rec[(size_t) i] = half_to_float((uint16_t) (yb[2 * i] | (yb[2 * i + 1] << 8)));

        // recompute: one job, one token, the engine's own kernel and activation quantisation
        strata::kernels::cpu::ExpertJobMulti job{};
        job.blob = src.blob((int64_t) layer, (int64_t) expert);
        job.nt = 1;
        job.out[0] = y_ref.data();
        if (native) {
            std::vector<uint8_t> nact(strata::kernels::cpu::kNativeActBytes);
            const auto& fmt = strata::kernels::cpu::expert_layout().fmt[(size_t) layer];
            strata::kernels::cpu::native_quant_act(fmt, x.data(), nact.data());
            job.nact[0] = nact.data();
            pool.run_split_multi_native(fmt, &job, 1);
        } else {
            strata::kernels::cpu::ActQ act;
            strata::kernels::cpu::act_quant_q8_1(x.data(), (int) ne, act);
            job.act[0] = &act;
            pool.run_split_multi(&job, 1);
        }

        // fp16 rounding of y is the only allowed difference: relative 2^-10, with an absolute floor for values near zero
        for (long long i = 0; i < no; ++i) {
            const double d = std::fabs((double) y_rec[(size_t) i] - (double) y_ref[(size_t) i]);
            const double tol = 1e-3 * std::fmax(1.0, std::fabs((double) y_ref[(size_t) i]));
            if (d > worst) worst = d;
            if (d > tol) {
                ++bad;
                std::fprintf(stderr, "frame %lld (layer %lld expert %lld token %lld) row %lld: recorded %g, recomputed %g\n",
                             (long long) frames, layer, expert, token, (long long) i, y_rec[(size_t) i], y_ref[(size_t) i]);
                break;
            }
        }
        ++frames;
    }
    std::fclose(f);
    std::printf("cold-expert samples: %lld frames, %lld mismatched, worst abs diff %.3g\n", (long long) frames, (long long) bad, worst);
    return (frames > 0 && bad == 0) ? 0 : 1;
}
