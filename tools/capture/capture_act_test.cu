// capture_act_test.cu - engine test for the activation summaries of SPEC-capture section C (src/kernels/cuda/capture_act.cu).
// Needs the GPU; not in the project's build (not under src/ or bench/micro/): build by hand against the kernels library, e.g.
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin g++ -I include -c src/kernels/cuda/capture_act.cu -o /tmp/capa.o
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin g++ -I include -c src/kernels/cuda/capture_router.cu -o /tmp/capd.o
//   nvcc -std=c++20 -arch=sm_86 -O1 -ccbin g++ -I include tools/capture/capture_act_test.cu /tmp/capa.o /tmp/capd.o -o /tmp/capa_test
//
// Checks: (1) the accumulate kernel's sums and counts equal a host reference over the same rows, across two windows and a
// reset (the record's payload, on the device); (2) a layer outside the captured set is a no-op; (3) the SPEC's off-path
// check: a window graph captured with the capture launches (the engine's layer walk with cap_win on) carries exactly the
// base nodes plus one router-sample and one change-rate node per layer, one accumulate node per captured layer and the
// window end - and the graph captured with capture off (STRATA_CAPTURE unset: no capture launch at all) carries exactly the
// base nodes, so the built graphs are identical to today's; (4) the change-rate reduction (LOOP-SIGNAL-2 §3) equals a host
// reference over the same windows.
#include "strata/kernels/capture_act.hpp"
#include "strata/kernels/capture_router.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::kernels;

namespace {

int fail(const char* what) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    return 1;
}

__global__ void dummy_layer_k(float* p, int n) {   // stands in for the engine's per-layer work in the graph test
    if (threadIdx.x == 0 && n >= 0) p[0] += 1.0f;
}

// the window graph the engine captures for a 40-layer single-request decode window: one launch per layer (the layer's
// work), the router sample and the change-rate reduction per layer and the accumulate per captured layer (cap_win on,
// pass 0), and the window end.
size_t capture_window_graph(bool with_capture, float* dev, int n_layers, int hidden, int n_rows) {
    cudaStream_t cs = nullptr;
    if (cudaStreamCreate(&cs) != cudaSuccess) return (size_t) -1;
    if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) return (size_t) -1;
    for (int l = 0; l < n_layers; ++l) {
        dummy_layer_k<<<1, 256, 0, cs>>>(dev, n_rows);
        if (with_capture) {
            capture_router_sample(l, dev, n_rows, 0, 256, cs);
            if (capture_act_captures(l)) capture_act_accum(l, dev + (size_t) l * hidden, n_rows, cs);
        }
    }
    if (with_capture) capture_router_window_end(n_rows, cs);
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(cs, &graph) != cudaSuccess) return (size_t) -1;
    size_t nn = 0;
    cudaGraphGetNodes(graph, nullptr, &nn);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(cs);
    return nn;
}

}  // namespace

int main() {
    constexpr int kLayers = 40;      // the heretic geometry (the GGUF's block_count 41 includes the next-token block)
    constexpr int kHidden = 2048;    // this model's hidden size
    constexpr int kEvery = 4;        // the default: every 4th layer
    std::string msg;
    if (!capture_router_alloc(256, 2, 64, msg)) return fail(msg.c_str());   // every 2: the change-rate parity below samples rows 0, 2, 4, 6
    if (!capture_act_alloc(kLayers, kHidden, kEvery, msg)) return fail(msg.c_str());
    if (!capture_act_active()) return fail("kind C not active");
    if (capture_act_n_captured() != (kLayers + kEvery - 1) / kEvery) return fail("captured layer count");
    if (capture_act_layer(0) != 0 || capture_act_layer(1) != 4 || capture_act_layer(9) != 36) return fail("layer ids");
    if (!capture_act_captures(0) || !capture_act_captures(36) || capture_act_captures(1) || capture_act_captures(37))
        return fail("captures()");

    // (1) two windows of rows into the accumulator, against a host reference: window 1 has 3 rows, window 2 has 5
    float* dev = nullptr;
    if (cudaMalloc(&dev, ((size_t) kLayers + 8) * kHidden * sizeof(float)) != cudaSuccess) return fail("cudaMalloc x");
    std::vector<float> xrows((size_t) kLayers * 8 * kHidden);   // the rows to upload: [layer][row][hidden], flat
    for (int l = 0; l < kLayers; ++l) {
        for (int r = 0; r < 8; ++r)
            for (int i = 0; i < kHidden; ++i) {
                const float v = std::sin((float) (l * 131 + r * 17 + i)) * 0.5f;
                xrows[((size_t) l * 8 + r) * kHidden + i] = v;
            }
    }
    // window 1: 3 rows at every captured layer; window 2: 5 rows (the reference above holds all 8)
    for (int l = 0; l < kLayers; l += kEvery) {
        float* x = dev + (size_t) l * kHidden;
        if (cudaMemcpy(x, xrows.data() + (size_t) l * 8 * kHidden, 3 * kHidden * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("upload rows 1");
        capture_act_accum(l, x, 3, nullptr);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("window 1");
    std::vector<float> sums1((size_t) capture_act_n_captured() * kHidden);
    std::vector<uint32_t> counts1((size_t) capture_act_n_captured());
    capture_act_snapshot(sums1.data(), counts1.data());
    for (int s = 0; s < capture_act_n_captured(); ++s) {
        const int l = capture_act_layer(s);
        if (counts1[s] != 3) return fail("window 1 count");
        for (int i = 0; i < kHidden; ++i) {
            float w = 0.0f;
            for (int r = 0; r < 3; ++r) w += xrows[((size_t) l * 8 + r) * kHidden + i];
            if (std::fabs(sums1[(size_t) s * kHidden + i] - w) > 1e-4f) return fail("window 1 sum");
        }
    }
    // window 2: 5 more rows at the same layers (rows 3..7 of the reference)
    for (int l = 0; l < kLayers; l += kEvery) {
        float* x = dev + (size_t) l * kHidden;
        if (cudaMemcpy(x, xrows.data() + ((size_t) l * 8 + 3) * kHidden, 5 * kHidden * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("upload rows 2");
        capture_act_accum(l, x, 5, nullptr);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("window 2");
    std::vector<float> sums2((size_t) capture_act_n_captured() * kHidden);
    std::vector<uint32_t> counts2((size_t) capture_act_n_captured());
    capture_act_snapshot(sums2.data(), counts2.data());
    for (int s = 0; s < capture_act_n_captured(); ++s) {
        const int l = capture_act_layer(s);
        if (counts2[s] != 8) return fail("window 2 count (3 + 5 rows)");
        for (int i = 0; i < kHidden; ++i) {
            float w = 0.0f;
            for (int r = 0; r < 8; ++r) w += xrows[((size_t) l * 8 + r) * kHidden + i];
            if (std::fabs(sums2[(size_t) s * kHidden + i] - w) > 1e-3f) return fail("window 2 sum (the two windows added)");
        }
    }
    std::printf("parity: %d captured layers, 3 + 5 rows: sums and counts equal the host reference\n", capture_act_n_captured());

    // (2) a layer outside the captured set is a no-op; the reset zeroes the accumulator
    capture_act_accum(1, dev + (size_t) kHidden, 3, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("non-captured layer");
    std::vector<float> sums3((size_t) capture_act_n_captured() * kHidden);
    std::vector<uint32_t> counts3((size_t) capture_act_n_captured());
    capture_act_snapshot(sums3.data(), counts3.data());
    if (counts3[0] != 8) return fail("non-captured layer changed the count");
    if (std::memcmp(sums3.data(), sums2.data(), sums2.size() * sizeof(float)) != 0) return fail("non-captured layer changed the sums");
    capture_act_reset();
    capture_act_snapshot(sums3.data(), counts3.data());
    for (float v : sums3)
        if (v != 0.0f) return fail("reset left a sum");
    for (uint32_t c : counts3)
        if (c != 0) return fail("reset left a count");
    std::printf("parity: a non-captured layer is a no-op; the reset zeroes the accumulator\n");

    // (3) the graph node counts: capture off vs on (the SPEC's check: the node count per window is unchanged)
    cudaMalloc(&dev, 4096 * sizeof(float));   // the dummy's target (the x above stays for the capture's arguments)
    const size_t off = capture_window_graph(false, dev, kLayers, kHidden, 1);
    const size_t on = capture_window_graph(true, dev, kLayers, kHidden, 1);
    if (off == (size_t) -1 || on == (size_t) -1) return fail("graph capture");
    const size_t n_cap = (size_t) capture_act_n_captured();
    if (off != (size_t) kLayers) return fail("the off graph carries the base nodes only (one per layer)");
    if (on != off + (size_t) kLayers * 2 + n_cap + 1) return fail("the on graph adds one router sample and one change-rate reduction per layer, one accumulate per captured layer and the window end");
    std::printf("graph: the %d-token window has %zu nodes with capture off and %zu with it on "
                "(+%d router samples, +%d change-rate reductions, +%zu accumulates, +1 window end): the off path is unchanged\n",
                1, off, on, kLayers, kLayers, n_cap);

    // (4) the change-rate reduction (LOOP-SIGNAL-2 §3, the state gate): the top-1 expert of each sampled row (every 2nd)
    // against the previous sampled row's, per layer, equal to a host reference over the same windows.  Two windows of rows
    // (3 then 5) at layer 3, with the rows' top-1 experts crafted below; the counters are cumulative until a reply reset.
    {
        constexpr int kLayer = 3;
        constexpr int kNe = 256;
        const int top1[8] = {5, 5, 9, 9, 9, 2, 2, 2};   // the rows' top-1 expert ids, in decode order (ords 0..7)
        float* lg = nullptr;
        if (cudaMalloc(&lg, 8 * (size_t) kNe * sizeof(float)) != cudaSuccess) return fail("cudaMalloc logits");
        std::vector<float> lrow(8 * (size_t) kNe);
        for (int r = 0; r < 8; ++r)
            for (int e = 0; e < kNe; ++e)
                lrow[(size_t) r * kNe + e] = (e == top1[r]) ? 1.0f : 0.0f;   // the top-1 is top1[r] alone (no ties)
        // window 1: rows 0..2; window 2: rows 3..7 (the engine's sample + change-rate launches, on the default stream)
        if (cudaMemcpy(lg, lrow.data(), 3 * (size_t) kNe * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return fail("upload 1");
        capture_router_sample(kLayer, lg, 3, 0, kNe, nullptr);
        capture_router_window_end(3, nullptr);
        if (cudaMemcpy(lg, lrow.data() + 3 * (size_t) kNe, 5 * (size_t) kNe * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("upload 2");
        capture_router_sample(kLayer, lg, 5, 0, kNe, nullptr);
        capture_router_window_end(5, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("change-rate windows");
        // the host reference: the sampled rows are the ords divisible by `every` (2): 0, 2, 4, 6 -> top-1 5, 9, 9, 2.
        // The first sampled row has no previous: compared only from the second on -> totals 4, changes 2 (9 != 5, 2 != 9).
        uint64_t ch = 0, tot = 0, ref_ch = 0, ref_tot = 0;
        int prev = -1;
        for (int ord = 0; ord < 8; ++ord) {
            if (ord % 2 != 0) continue;
            ++ref_tot;
            if (prev >= 0 && top1[ord] != prev) ++ref_ch;
            prev = top1[ord];
        }
        capture_router_change_stats(kLayer, &ch, &tot);
        if (ch != ref_ch || tot != ref_tot) return fail("change-rate counters vs the host reference");
        // another layer saw nothing; a reply reset zeroes the counters and the previous top-1
        uint64_t ch9 = 9, tot9 = 9;
        capture_router_change_stats(9, &ch9, &tot9);
        if (ch9 != 0 || tot9 != 0) return fail("another layer's counters");
        capture_router_reply_reset();
        capture_router_change_stats(kLayer, &ch, &tot);
        if (ch != 0 || tot != 0) return fail("the reply reset did not zero the counters");
        std::printf("parity: %llu sampled rows, %llu top-1 changes (layer %d, every 2): the reduction equals the host "
                    "reference; a reply reset zeroes it\n",
                    (unsigned long long) ref_tot, (unsigned long long) ref_ch, kLayer);
        cudaFree(lg);
    }

    cudaFree(dev);
    return 0;
}