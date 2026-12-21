// capture_router_parity.cu - engine test (WRITTEN, NOT RUN: needs the GPU, which this change does not touch).  The router samples of
// SPEC-capture section D (src/kernels/cuda/capture_router.cu) against a host reference top-32 of the same logits.
//
// Checks: (1) every sampled row's slot holds the reference's 32 ids, in order, and its 32 logits bit for bit; (2) the ordinal and the
// layer are the ones the kernel was given; (3) a ring with nothing drained drops the samples past its size and counts them on the
// device, and the drained ring holds exactly the claimed ones, in sequence.  Not in the project's build (not under src/ or bench/micro/):
// build by hand against the kernels library, e.g.
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin <g++> -I include -c src/kernels/cuda/capture_router.cu -o /tmp/capd.o
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin <g++> -I include tools/capture/capture_router_parity.cu /tmp/capd.o -o /tmp/capd_parity
#include "strata/kernels/capture_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::kernels;

namespace {

struct Collected {
    std::vector<CaptureSlot> slots;
};

void collect(const CaptureSlot& s, void* user) {
    static_cast<Collected*>(user)->slots.push_back(s);
}

// the reference: the top-32 of one row by (logit desc, id asc), the order the kernel's rounds produce
void reference_top32(const std::vector<float>& row, int32_t* ids, float* vals) {
    std::vector<int32_t> idx(row.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t a, int32_t b) { return row[a] > row[b]; });
    for (int k = 0; k < kCaptureTopK; ++k) {
        ids[k] = idx[k];
        vals[k] = row[idx[k]];
    }
}

int fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

}  // namespace

int main() {
    constexpr int kNE = 512;                 // Qwen3.8's experts; the Qwen4 shape (256) takes the same path
    constexpr int kLayer = 3;
    std::string msg;
    if (!capture_router_alloc(kNE, /*every=*/1, msg)) return fail(msg.c_str());

    // (1) four rows of random logits, one with a tie (the lower id must come first)
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    std::vector<float> host((size_t) 4 * kNE);
    for (float& v : host) v = dist(rng);
    host[(size_t) 1 * kNE + 100] = host[(size_t) 1 * kNE + 200] = 5.0f;   // a tie in row 1

    float* dev = nullptr;
    if (cudaMalloc(&dev, host.size() * sizeof(float)) != cudaSuccess) return fail("cudaMalloc logits");
    cudaMemcpy(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice);
    capture_router_sample(kLayer, dev, 4, 0, kNE, nullptr);
    capture_router_window_end(4, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("sample kernel");

    Collected got;
    if (capture_router_drain(collect, &got) != 4) return fail("drained count (4 rows at every=1)");
    for (int r = 0; r < 4; ++r) {
        std::vector<float> row(host.begin() + (size_t) r * kNE, host.begin() + (size_t) (r + 1) * kNE);
        int32_t ids[kCaptureTopK];
        float vals[kCaptureTopK];
        reference_top32(row, ids, vals);
        const CaptureSlot& s = got.slots[(size_t) r];
        if (s.layer != kLayer) return fail("layer");
        if (s.ord != (uint32_t) r) return fail("decode ordinal");
        if (std::memcmp(s.ids, ids, sizeof ids) != 0) return fail("top-32 ids differ from the reference");
        if (std::memcmp(s.logits, vals, sizeof vals) != 0) return fail("top-32 logits differ from the reference");
    }
    std::printf("parity: 4 rows, top-32 ids and logits equal the reference\n");

    // (2) the ring: 4196 samples with nothing drained (4 slots are already consumed, so 4096 fit and 100 are dropped on the device)
    const int kRows = kCaptureRingSlots + 100;
    std::vector<float> many((size_t) kRows * kNE);
    for (float& v : many) v = dist(rng);
    float* dev2 = nullptr;
    if (cudaMalloc(&dev2, many.size() * sizeof(float)) != cudaSuccess) return fail("cudaMalloc many");
    cudaMemcpy(dev2, many.data(), many.size() * sizeof(float), cudaMemcpyHostToDevice);
    const uint64_t drops_before = capture_router_device_drops();
    capture_router_sample(kLayer, dev2, kRows, 0, kNE, nullptr);
    capture_router_window_end(kRows, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("ring kernel");
    if (capture_router_device_drops() - drops_before != 100) return fail("device drops (expected 100)");
    Collected rest;
    if (capture_router_drain(collect, &rest) != kCaptureRingSlots) return fail("drained count after the full ring");
    for (size_t i = 0; i < rest.slots.size(); ++i) {
        if (rest.slots[i].seq != (uint32_t) (4 + i + 1)) return fail("sequence has a hole");
    }
    std::printf("ring: %d claimed, 100 dropped and counted, sequence intact\n", kCaptureRingSlots);

    cudaFree(dev);
    cudaFree(dev2);
    return 0;
}
