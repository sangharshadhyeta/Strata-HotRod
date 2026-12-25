// capture_act.cu - the activation summaries of the capture record (docs/SPEC-capture.md, section C): the device accumulate,
// the mapped pinned accumulator, and the host's once-per-answer read.  Header: include/strata/kernels/capture_act.hpp.
//
// Rules this file keeps (SPEC-capture "Engine path rules"): no host CUDA call inside a window (the window's kernels only
// atomicAdd into the mapped accumulator); the sums and the count live in mapped host memory, so the graphs carry no
// per-window values (the rows' count is a graph constant, as the router sample's n_rows is); the host reads the buffer
// between requests (capture_act_sync + capture_act_snapshot) and never with the host's help mid-window.
#include "strata/kernels/capture_act.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kActThreads = 256;   // one block per layer-window: each thread sums hidden/kActThreads elements over the rows

struct ActState {
    float* sums_h = nullptr;       // mapped pinned: [n_captured][hidden] fp32 sums
    float* sums_d = nullptr;       // its device pointer
    uint32_t* counts_h = nullptr;  // mapped pinned: [n_captured] u32 row counts
    uint32_t* counts_d = nullptr;
    int n_layers = 0;
    int hidden = 0;
    int every = kCaptureActEveryDefault;
    int n_captured = 0;
};

ActState* g_act = nullptr;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct ActArgs {
    float* sums;                   // this layer's slot: a device pointer into the mapped sums
    uint32_t* count;               // this layer's count slot
    int hidden;
    int n_rows;                    // the window's rows (a graph constant, as the router sample's n_rows is)
};

// One block per captured layer-window.  Each thread sums its elements over the group's rows (the rows are contiguous:
// x is the window's mixed_ slab, row-major) and atomicAdds the partial into the layer's mapped sum; thread 0 raises the
// count.  The atomics make concurrent windows (the pipeline's two verifiers, two groups) safe; a single stream's windows
// are ordered anyway.
__global__ void capture_act_accum_k(ActArgs a, const float* __restrict__ x) {
    const int tid = threadIdx.x;
    for (int i = tid; i < a.hidden; i += kActThreads) {
        float s = 0.0f;
        for (int r = 0; r < a.n_rows; ++r) s += x[(size_t) r * (size_t) a.hidden + (size_t) i];
        atomicAdd(a.sums + i, s);
    }
    if (tid == 0) atomicAdd(a.count, (uint32_t) a.n_rows);
}

}  // namespace

bool capture_act_alloc(int n_layers, int hidden, int every, std::string& msg) {
    if (g_act != nullptr) return true;
    if (every == 0) {
        msg = "kind C off (STRATA_CAPTURE_ACT_EVERY=0)";
        return true;
    }
    if (every < 0 || n_layers < 1 || n_layers > kCaptureActMaxLayers || hidden < 1) {
        msg = "capture: the activation accumulator wants 1.." + std::to_string(kCaptureActMaxLayers) +
              " layers, a positive hidden size and STRATA_CAPTURE_ACT_EVERY >= 0 (got " + std::to_string(n_layers) + ", " +
              std::to_string(hidden) + ", " + std::to_string(every) + ")";
        return false;
    }
    auto* a = new ActState();
    a->n_layers = n_layers;
    a->hidden = hidden;
    a->every = every;
    a->n_captured = (n_layers + every - 1) / every;   // layers 0, every, 2*every, ... < n_layers
    try {
        check(cudaHostAlloc((void**) &a->sums_h, (size_t) a->n_captured * (size_t) hidden * sizeof(float),
                            cudaHostAllocMapped | cudaHostAllocPortable),
              "capture act sums (cudaHostAlloc)");
        check(cudaHostGetDevicePointer((void**) &a->sums_d, a->sums_h, 0), "capture act sums (device pointer)");
        check(cudaHostAlloc((void**) &a->counts_h, (size_t) a->n_captured * sizeof(uint32_t),
                            cudaHostAllocMapped | cudaHostAllocPortable),
              "capture act counts (cudaHostAlloc)");
        check(cudaHostGetDevicePointer((void**) &a->counts_d, a->counts_h, 0), "capture act counts (device pointer)");
        std::memset(a->sums_h, 0, (size_t) a->n_captured * (size_t) hidden * sizeof(float));
        std::memset(a->counts_h, 0, (size_t) a->n_captured * sizeof(uint32_t));
    } catch (const std::exception& e) {
        msg = e.what();
        if (a->sums_h) cudaFreeHost(a->sums_h);
        if (a->counts_h) cudaFreeHost(a->counts_h);
        delete a;
        return false;
    }
    g_act = a;
    return true;
}

bool capture_act_active() { return g_act != nullptr; }
int capture_act_every() { return g_act != nullptr ? g_act->every : 0; }
int capture_act_hidden() { return g_act != nullptr ? g_act->hidden : 0; }
int capture_act_n_captured() { return g_act != nullptr ? g_act->n_captured : 0; }

int capture_act_layer(int i) {
    if (g_act == nullptr || i < 0 || i >= g_act->n_captured) return -1;
    return i * g_act->every;
}

bool capture_act_captures(int layer) {
    return g_act != nullptr && layer >= 0 && layer < g_act->n_layers && layer % g_act->every == 0 &&
           layer / g_act->every < g_act->n_captured;
}

void capture_act_accum(int layer, const float* x, int n_rows, void* stream) {
    if (g_act == nullptr || n_rows < 1 || x == nullptr || !capture_act_captures(layer)) return;
    ActArgs a{};
    const int slot = layer / g_act->every;
    a.sums = g_act->sums_d + (size_t) slot * (size_t) g_act->hidden;
    a.count = g_act->counts_d + slot;
    a.hidden = g_act->hidden;
    a.n_rows = n_rows;
    capture_act_accum_k<<<1, kActThreads, 0, static_cast<cudaStream_t>(stream)>>>(a, x);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("capture act accum: ") + cudaGetErrorString(e));
}

void capture_act_sync() {
    if (g_act == nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) throw std::runtime_error(std::string("capture act sync: ") + cudaGetErrorString(e));
}

void capture_act_snapshot(float* sums, uint32_t* counts) {
    if (g_act == nullptr || sums == nullptr || counts == nullptr) return;
    std::memcpy(sums, g_act->sums_h, (size_t) g_act->n_captured * (size_t) g_act->hidden * sizeof(float));
    std::memcpy(counts, g_act->counts_h, (size_t) g_act->n_captured * sizeof(uint32_t));
}

void capture_act_reset() {
    if (g_act == nullptr) return;
    std::memset(g_act->sums_h, 0, (size_t) g_act->n_captured * (size_t) g_act->hidden * sizeof(float));
    std::memset(g_act->counts_h, 0, (size_t) g_act->n_captured * sizeof(uint32_t));
}

}  // namespace strata::kernels