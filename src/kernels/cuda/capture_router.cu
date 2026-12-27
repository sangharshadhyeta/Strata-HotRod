// capture_router.cu - the router samples of the capture record (docs/SPEC-capture.md, section D): the device sample, the mapped ring,
// and the host drain between windows.  Header: include/strata/kernels/capture_router.hpp.
//
// Rules this file keeps (SPEC-capture "Engine path rules"): no host CUDA call inside a window (the window's kernels only store into
// the mapped ring); the sample counter and the ring's write index are device memory, so the graphs carry no per-window values; the
// host drains the ring between windows and reads no device memory (the consumer index and the drop count are mapped host memory).
#include "strata/kernels/capture_router.hpp"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
namespace {

constexpr int kSampleThreads = 256;        // one block per sampled row; the block reduction below is over this many threads
constexpr int kChgRows = 8;                // the most rows a window holds (kVerifyMaxT): the top-1 scratch is [layer][kChgRows]
static_assert((kCaptureRingSlots & (kCaptureRingSlots - 1)) == 0, "the ring index is a mask: the slot count is a power of two");
static_assert(kCaptureTopK <= kSampleThreads, "the selection rounds need one thread per selected id at most");

struct SampleArgs {
    CaptureSlot* ring;                     // device pointer to the mapped ring
    const unsigned long long* seen;        // device: decode rows seen before this window
    unsigned int* widx;                    // device: the next ring sequence number to claim
    const unsigned int* cons;              // mapped (host writes): the host's consumer index
    unsigned long long* drops;             // mapped (host reads): samples dropped on the device
    int slots;
    int every;
    int tail;                              // how many of the router distribution to keep (STRATA_CAPTURE_TAIL, clamped at alloc)
    int layer;
    int n_expert;
    int row_base;
    int32_t* top1_win;                     // device: [layer][row in window] the sampled rows' top-1 expert (the change-rate reduction's input)
};

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);   // larger logit first; on a tie, the lower expert id (the reference's order)
}

// One block per sampled row (the rows whose decode ordinal is a multiple of `every`; the others return at once).  The top-`tail`
// by `tail` rounds of a block argmax over the row's logits, then one slot is claimed (thread 0) and filled.  A full ring drops
// the sample: the claim loop refuses before it reserves, so a dropped sample never leaves a hole in the sequence.
__global__ void capture_top32_k(SampleArgs a, const float* logits) {
    const int r = blockIdx.x;
    const unsigned long long ord = *a.seen + (unsigned long long) (a.row_base + r);
    if (ord % (unsigned long long) a.every != 0) return;   // uniform across the block: nothing below is divergent

    __shared__ unsigned char taken[kCaptureMaxExperts];
    __shared__ float rv[kSampleThreads];
    __shared__ int ri[kSampleThreads];
    __shared__ int sel_id[kCaptureTailMax];
    __shared__ float sel_val[kCaptureTailMax];
    __shared__ unsigned int claim;
    __shared__ int claimed;

    const int tid = threadIdx.x;
    const float* row = logits + (size_t) r * (size_t) a.n_expert;
    for (int i = tid; i < kCaptureMaxExperts; i += kSampleThreads) taken[i] = 0;
    __syncthreads();

    for (int k = 0; k < a.tail; ++k) {
        float bv = __int_as_float((int) 0xff800000u);   // -inf
        int bi = 0x7fffffff;
        for (int i = tid; i < a.n_expert; i += kSampleThreads) {
            if (taken[i]) continue;
            const float v = row[i];
            if (better(v, i, bv, bi)) { bv = v; bi = i; }
        }
        rv[tid] = bv;
        ri[tid] = bi;
        __syncthreads();
        for (int st = kSampleThreads / 2; st > 0; st >>= 1) {
            if (tid < st && better(rv[tid + st], ri[tid + st], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + st];
                ri[tid] = ri[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            sel_id[k] = ri[0];
            sel_val[k] = rv[0];
            taken[ri[0]] = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        a.top1_win[(size_t) a.layer * kChgRows + r] = sel_id[0];   // the change-rate reduction reads it after this kernel (ordered on the same stream)
        unsigned int w = *(volatile unsigned int*) a.widx;
        int ok = 0;
        for (;;) {
            const unsigned int cons = *(volatile const unsigned int*) a.cons;
            if (w - cons >= (unsigned int) a.slots) break;             // the ring is full of unconsumed samples: drop
            const unsigned int old = atomicCAS(a.widx, w, w + 1u);     // claim sequence w
            if (old == w) { ok = 1; break; }
            w = old;
        }
        claim = w;
        claimed = ok;
        if (!ok) atomicAdd(a.drops, 1ull);
    }
    __syncthreads();
    if (!claimed) return;

    CaptureSlot* s = a.ring + (claim & (unsigned int) (a.slots - 1));
    if (tid < a.tail) {
        s->ids[tid] = sel_id[tid];
        s->logits[tid] = sel_val[tid];
    }
    if (tid == 0) {
        s->layer = a.layer;
        s->ord = (unsigned int) ord;
        s->pad = 0;
    }
    __threadfence_system();    // the payload is visible to the host before the sequence number that announces it
    __syncthreads();
    if (tid == 0) *(volatile unsigned int*) &s->seq = claim + 1u;
}

__global__ void capture_seen_add_k(unsigned long long* seen, int n_rows) { *seen += (unsigned long long) n_rows; }

// The donor ring's sample (baby step 17): the host ring's selection, over the donor row's router logits (the donor's own
// space: n_expert is the donor's expert count), into a DonorSlot.  The same rule: rows whose decode ordinal is a multiple
// of `every`, top-`tail` by argmax rounds, one slot claimed and filled; a full ring drops the sample.
struct DonorSampleArgs {
    DonorSlot* ring;
    const unsigned long long* seen;        // the host ring's ordinal counter (the same rows as the host's D samples)
    unsigned int* widx;
    const unsigned int* cons;
    unsigned long long* drops;
    int slots;
    int every;
    int tail;
    int layer;
    int n_expert;
    int row_base;
};

__global__ void capture_donor_top_k(DonorSampleArgs a, const float* logits) {
    const int r = blockIdx.x;
    const unsigned long long ord = *a.seen + (unsigned long long) (a.row_base + r);
    if (ord % (unsigned long long) a.every != 0) return;

    __shared__ unsigned char taken[kCaptureMaxExperts];
    __shared__ float rv[kSampleThreads];
    __shared__ int ri[kSampleThreads];
    __shared__ int sel_id[kCaptureTailMax];
    __shared__ float sel_val[kCaptureTailMax];
    __shared__ unsigned int claim;
    __shared__ int claimed;

    const int tid = threadIdx.x;
    const float* row = logits + (size_t) r * (size_t) a.n_expert;
    for (int i = tid; i < kCaptureMaxExperts; i += kSampleThreads) taken[i] = 0;
    __syncthreads();

    for (int k = 0; k < a.tail; ++k) {
        float bv = __int_as_float((int) 0xff800000u);
        int bi = 0x7fffffff;
        for (int i = tid; i < a.n_expert; i += kSampleThreads) {
            if (taken[i]) continue;
            const float v = row[i];
            if (better(v, i, bv, bi)) {
                bv = v;
                bi = i;
            }
        }
        rv[tid] = bv;
        ri[tid] = bi;
        __syncthreads();
        for (int st = kSampleThreads / 2; st > 0; st >>= 1) {
            if (tid < st && better(rv[tid + st], ri[tid + st], rv[tid], ri[tid])) {
                rv[tid] = rv[tid + st];
                ri[tid] = ri[tid + st];
            }
            __syncthreads();
        }
        if (tid == 0) {
            sel_id[k] = ri[0];
            sel_val[k] = rv[0];
            taken[ri[0]] = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        unsigned int w = *(volatile unsigned int*) a.widx;
        int ok = 0;
        for (;;) {
            const unsigned int cons = *(volatile const unsigned int*) a.cons;
            if (w - cons >= (unsigned int) a.slots) break;
            const unsigned int old = atomicCAS(a.widx, w, w + 1u);
            if (old == w) {
                ok = 1;
                break;
            }
            w = old;
        }
        claim = w;
        claimed = ok;
        if (!ok) atomicAdd(a.drops, 1ull);
    }
    __syncthreads();
    if (!claimed) return;

    DonorSlot* s = a.ring + (claim & (unsigned int) (a.slots - 1));
    if (tid < a.tail) {
        s->ids[tid] = sel_id[tid];
        s->logits[tid] = sel_val[tid];
    }
    if (tid == 0) {
        s->layer = a.layer;
        s->ord = (unsigned int) ord;
        s->pad = 0;
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) *(volatile unsigned int*) &s->seq = claim + 1u;
}

// The change-rate reduction (LOOP-SIGNAL-2 §3): one thread, one layer, one window.  Each sampled row's top-1 expert (the
// sample kernel wrote it into top1_win) is compared with the previous sampled row's top-1 of this layer; (changes, totals)
// accumulate into the mapped counters, and the layer's previous top-1 moves to this window's last sampled row.  Single
// thread: no atomics, and the host reads the counters only between windows.
struct ChgArgs {
    const int32_t* top1_win;               // device: [layer][kChgRows]
    int32_t* prev_top1;                    // device: [layer], -1: none yet
    unsigned long long* chg;               // device: [layer] changes, [kCaptureMaxExperts + layer] totals (the SPEC's rule:
                                           // the counters live in device memory)
    unsigned long long* snap;              // mapped (device pointer): [2][kCaptureMaxExperts] the kernel's store of the new
                                           // totals - what the host reads between windows (no drain copy, no per-drain memcpy)
    const unsigned long long* seen;        // device: decode rows seen before this window
    int layer;
    int n_rows;
    int row_base;
    int every;
};

__global__ void capture_chg_k(ChgArgs a) {
    if (threadIdx.x != 0) return;
    const int32_t* tw = a.top1_win + (size_t) a.layer * kChgRows;
    int32_t prev = a.prev_top1[a.layer];
    unsigned long long ch = 0, tot = 0;
    for (int r = 0; r < a.n_rows; ++r) {
        const unsigned long long ord = *a.seen + (unsigned long long) (a.row_base + r);
        if (ord % (unsigned long long) a.every != 0) continue;   // the same rows the D sample takes
        ++tot;
        const int32_t t1 = tw[r];
        if (prev >= 0 && t1 != prev) ++ch;
        prev = t1;
    }
    a.chg[a.layer] += ch;
    a.chg[kCaptureMaxExperts + (size_t) a.layer] += tot;
    a.prev_top1[a.layer] = prev;
    // the new totals go to the mapped staging the host reads between windows (one thread, so the store follows the
    // counters above in program order; the host reads them only between windows, as it reads the ring's slots)
    a.snap[a.layer] = a.chg[a.layer];
    a.snap[kCaptureMaxExperts + (size_t) a.layer] = a.chg[kCaptureMaxExperts + (size_t) a.layer];
}

struct CaptureRing {
    CaptureSlot* ring_h = nullptr;
    CaptureSlot* ring_d = nullptr;
    unsigned int* cons_h = nullptr;
    unsigned int* cons_d = nullptr;
    unsigned long long* drops_h = nullptr;
    unsigned long long* drops_d = nullptr;
    unsigned long long* seen_d = nullptr;
    unsigned int* widx_d = nullptr;
    int32_t* top1_win_d = nullptr;         // device: [kCaptureMaxExperts][kChgRows] the sampled rows' top-1 (the change rate)
    int32_t* prev_top1_d = nullptr;        // device: [kCaptureMaxExperts] the previous sampled row's top-1 (-1: none)
    unsigned long long* chg_dev_d = nullptr;   // device: [2][kCaptureMaxExperts] changes, totals (the counters live here)
    unsigned long long* chg_h = nullptr;       // mapped (host reads): the kernel's store of the new totals
    unsigned long long* chg_snap_d = nullptr;  // mapped: chg_h's device pointer
    int every = kCaptureRouterEveryDefault;
    int tail = kCaptureTailDefault;
    int n_expert = 0;
    uint64_t next = 0;                      // host: the next sequence number to take
};

CaptureRing* g_cap = nullptr;

// The donor's second D stream (baby step 17): a second ring of DonorSlots.  It reads the HOST ring's ordinal counter
// (g_cap->seen_d), so its samples land on the same decode rows as the host's D samples; its own write index, consumer
// and drop counter keep the two rings independent.
struct DonorRing {
    DonorSlot* ring_h = nullptr;
    DonorSlot* ring_d = nullptr;
    unsigned int* cons_h = nullptr;
    unsigned int* cons_d = nullptr;
    unsigned long long* drops_h = nullptr;
    unsigned long long* drops_d = nullptr;
    unsigned int* widx_d = nullptr;
    int every = kCaptureRouterEveryDefault;
    int tail = kCaptureTailDefault;
    int n_expert = 0;
    uint64_t next = 0;
};

DonorRing* g_dcap = nullptr;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

}  // namespace

bool capture_router_env_on() {
    static const bool on = [] { const char* e = std::getenv("STRATA_CAPTURE"); return e != nullptr && e[0] == '1'; }();
    return on;
}

bool capture_router_active() { return g_cap != nullptr; }

int capture_router_tail() { return g_cap != nullptr ? g_cap->tail : kCaptureTailDefault; }

bool capture_router_alloc(int n_expert, int every, int tail, std::string& msg) {
    if (g_cap != nullptr) return true;
    if (n_expert < kCaptureTopK || n_expert > kCaptureMaxExperts) {
        msg = "capture: the router has " + std::to_string(n_expert) + " experts; the record covers " + std::to_string(kCaptureTopK) +
              " to " + std::to_string(kCaptureMaxExperts);
        return false;
    }
    if (every < 1) {
        msg = "capture: STRATA_CAPTURE_EVERY must be 1 or more";
        return false;
    }
    if (tail < 1 || tail > kCaptureTailMax) {
        msg = "capture: STRATA_CAPTURE_TAIL must be 1 to " + std::to_string(kCaptureTailMax);
        return false;
    }
    auto* c = new CaptureRing();
    c->every = every;
    c->tail = tail < n_expert ? tail : n_expert;   // a tail beyond the router's width would select nothing new
    c->n_expert = n_expert;
    try {
        check(cudaHostAlloc((void**) &c->ring_h, sizeof(CaptureSlot) * kCaptureRingSlots, cudaHostAllocMapped | cudaHostAllocPortable),
              "capture ring (cudaHostAlloc)");
        check(cudaHostGetDevicePointer((void**) &c->ring_d, c->ring_h, 0), "capture ring (device pointer)");
        check(cudaHostAlloc((void**) &c->cons_h, sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocPortable), "capture consumer");
        check(cudaHostGetDevicePointer((void**) &c->cons_d, c->cons_h, 0), "capture consumer (device pointer)");
        check(cudaHostAlloc((void**) &c->drops_h, sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable), "capture drops");
        check(cudaHostGetDevicePointer((void**) &c->drops_d, c->drops_h, 0), "capture drops (device pointer)");
        check(cudaMalloc((void**) &c->seen_d, sizeof(unsigned long long)), "capture ordinal (cudaMalloc)");
        check(cudaMalloc((void**) &c->widx_d, sizeof(unsigned int)), "capture index (cudaMalloc)");
        check(cudaMalloc((void**) &c->top1_win_d, sizeof(int32_t) * (size_t) kCaptureMaxExperts * kChgRows), "capture top-1 scratch (cudaMalloc)");
        check(cudaMalloc((void**) &c->prev_top1_d, sizeof(int32_t) * (size_t) kCaptureMaxExperts), "capture previous top-1 (cudaMalloc)");
        check(cudaMalloc((void**) &c->chg_dev_d, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts), "capture change-rate counters (cudaMalloc)");
        check(cudaHostAlloc((void**) &c->chg_h, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts, cudaHostAllocMapped | cudaHostAllocPortable),
              "capture change-rate counters (cudaHostAlloc)");
        check(cudaHostGetDevicePointer((void**) &c->chg_snap_d, c->chg_h, 0), "capture change-rate counters (device pointer)");
        std::memset(c->ring_h, 0, sizeof(CaptureSlot) * kCaptureRingSlots);
        *c->cons_h = 0;
        *c->drops_h = 0;
        std::memset(c->chg_h, 0, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts);
        check(cudaMemset(c->chg_dev_d, 0, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts), "capture change-rate counters (memset)");
        check(cudaMemset(c->seen_d, 0, sizeof(unsigned long long)), "capture ordinal (memset)");
        check(cudaMemset(c->widx_d, 0, sizeof(unsigned int)), "capture index (memset)");
        check(cudaMemset(c->prev_top1_d, 0xFF, sizeof(int32_t) * (size_t) kCaptureMaxExperts), "capture previous top-1 (memset -1)");
    } catch (const std::exception& e) {
        msg = e.what();
        if (c->ring_h) cudaFreeHost(c->ring_h);
        if (c->cons_h) cudaFreeHost(c->cons_h);
        if (c->drops_h) cudaFreeHost(c->drops_h);
        if (c->chg_h) cudaFreeHost(c->chg_h);
        if (c->chg_dev_d) cudaFree(c->chg_dev_d);
        if (c->seen_d) cudaFree(c->seen_d);
        if (c->widx_d) cudaFree(c->widx_d);
        if (c->top1_win_d) cudaFree(c->top1_win_d);
        if (c->prev_top1_d) cudaFree(c->prev_top1_d);
        delete c;
        return false;
    }
    g_cap = c;
    return true;
}

void capture_router_sample(int layer, const float* logits, int n_rows, int row_base, int n_expert, void* stream) {
    if (g_cap == nullptr || n_rows < 1 || logits == nullptr || n_expert != g_cap->n_expert) return;
    SampleArgs a{};
    a.ring = g_cap->ring_d;
    a.seen = g_cap->seen_d;
    a.widx = g_cap->widx_d;
    a.cons = g_cap->cons_d;
    a.drops = g_cap->drops_d;
    a.slots = kCaptureRingSlots;
    a.every = g_cap->every;
    a.tail = g_cap->tail;
    a.layer = layer;
    a.n_expert = n_expert;
    a.row_base = row_base;
    a.top1_win = g_cap->top1_win_d;
    capture_top32_k<<<n_rows, kSampleThreads, 0, static_cast<cudaStream_t>(stream)>>>(a, logits);
    // the change-rate reduction (LOOP-SIGNAL-2 §3) beside the sample: the same logits' top-1, one thread, ordered after
    // the sample kernel on the same stream.  Capture off: capture_router_sample is never called and no node is added.
    ChgArgs ca{};
    ca.top1_win = g_cap->top1_win_d;
    ca.prev_top1 = g_cap->prev_top1_d;
    ca.chg = g_cap->chg_dev_d;
    ca.snap = g_cap->chg_snap_d;
    ca.seen = g_cap->seen_d;
    ca.layer = layer;
    ca.n_rows = n_rows < kChgRows ? n_rows : kChgRows;   // the window's rows fit the scratch (cap_win admits T <= kVerifyMaxT = kChgRows)
    ca.row_base = row_base;
    ca.every = g_cap->every;
    capture_chg_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(ca);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("capture router sample: ") + cudaGetErrorString(e));
}

void capture_router_window_end(int n_rows, void* stream) {
    if (g_cap == nullptr || n_rows < 1) return;
    capture_seen_add_k<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(g_cap->seen_d, n_rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("capture router window end: ") + cudaGetErrorString(e));
}

int capture_router_drain(CaptureTake take, void* user) {
    if (g_cap == nullptr || take == nullptr) return 0;
    int taken = 0;
    for (;;) {
        const CaptureSlot* s = g_cap->ring_h + (g_cap->next & (uint64_t) (kCaptureRingSlots - 1));
        if (__atomic_load_n(&s->seq, __ATOMIC_ACQUIRE) != (uint32_t) (g_cap->next + 1)) break;   // not written yet
        take(*s, user);
        g_cap->next += 1;
        taken += 1;
        __atomic_store_n(g_cap->cons_h, (uint32_t) g_cap->next, __ATOMIC_RELEASE);   // the slot may be reused now
    }
    return taken;
}

uint64_t capture_router_device_drops() {
    if (g_cap == nullptr) return 0;
    return __atomic_load_n(g_cap->drops_h, __ATOMIC_RELAXED);
}

void capture_router_reply_reset() {
    if (g_cap == nullptr) return;   // between windows (the engine calls it where it calls reply_begin): a CUDA call is allowed here
    // the sync first: a prompt window's reduction kernels still in flight must land before the counters go to zero,
    // or their adds would be lost (the review's point about the reset's placement)
    check(cudaDeviceSynchronize(), "capture reply reset (device sync)");
    check(cudaMemset(g_cap->prev_top1_d, 0xFF, sizeof(int32_t) * (size_t) kCaptureMaxExperts), "capture previous top-1 reset (memset -1)");
    check(cudaMemset(g_cap->chg_dev_d, 0, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts), "capture change-rate counters reset (memset)");
    std::memset(g_cap->chg_h, 0, sizeof(unsigned long long) * (size_t) 2 * kCaptureMaxExperts);
}

void capture_router_change_stats(int layer, uint64_t* changes, uint64_t* totals) {
    if (g_cap == nullptr || changes == nullptr || totals == nullptr || layer < 0 || layer >= kCaptureMaxExperts) {
        if (changes != nullptr) *changes = 0;
        if (totals != nullptr) *totals = 0;
        return;
    }
    // the staging the host reads holds the kernel's stores; the reset zeroes the device counters and the staging
    *changes = __atomic_load_n(&g_cap->chg_h[layer], __ATOMIC_RELAXED);
    *totals = __atomic_load_n(&g_cap->chg_h[kCaptureMaxExperts + (size_t) layer], __ATOMIC_RELAXED);
}

// The donor's second D stream (baby step 17).  Allocated from qdh_decode_start (verify.cpp), once the row's donor width
// is known; the host ring's ordinal counter is the donor ring's, so the two streams' samples land on the same rows.
bool capture_router_donor_alloc(int n_expert, int every, int tail, std::string& msg) {
    if (g_dcap != nullptr) return true;
    if (g_cap == nullptr) {
        msg = "capture: the donor ring needs the host ring (STRATA_CAPTURE=1 and the host ring allocated first)";
        return false;
    }
    if (n_expert < 1 || n_expert > kCaptureMaxExperts) {
        msg = "capture: the donor router has " + std::to_string(n_expert) + " experts; the donor ring covers 1 to " +
              std::to_string(kCaptureMaxExperts);
        return false;
    }
    if (every < 1) every = kCaptureRouterEveryDefault;
    if (tail < 1 || tail > kCaptureTailMax) tail = kCaptureTailDefault;
    auto* c = new DonorRing();
    c->every = every;
    c->tail = tail < n_expert ? tail : n_expert;
    c->n_expert = n_expert;
    try {
        check(cudaHostAlloc((void**) &c->ring_h, sizeof(DonorSlot) * kCaptureRingSlots, cudaHostAllocMapped | cudaHostAllocPortable),
              "capture donor ring (cudaHostAlloc)");
        check(cudaHostGetDevicePointer((void**) &c->ring_d, c->ring_h, 0), "capture donor ring (device pointer)");
        check(cudaHostAlloc((void**) &c->cons_h, sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocPortable), "capture donor consumer");
        check(cudaHostGetDevicePointer((void**) &c->cons_d, c->cons_h, 0), "capture donor consumer (device pointer)");
        check(cudaHostAlloc((void**) &c->drops_h, sizeof(unsigned long long), cudaHostAllocMapped | cudaHostAllocPortable), "capture donor drops");
        check(cudaHostGetDevicePointer((void**) &c->drops_d, c->drops_h, 0), "capture donor drops (device pointer)");
        check(cudaMalloc((void**) &c->widx_d, sizeof(unsigned int)), "capture donor index (cudaMalloc)");
        std::memset(c->ring_h, 0, sizeof(DonorSlot) * kCaptureRingSlots);
        *c->cons_h = 0;
        *c->drops_h = 0;
        check(cudaMemset(c->widx_d, 0, sizeof(unsigned int)), "capture donor index (memset)");
    } catch (const std::exception& e) {
        msg = e.what();
        if (c->ring_h) cudaFreeHost(c->ring_h);
        if (c->cons_h) cudaFreeHost(c->cons_h);
        if (c->drops_h) cudaFreeHost(c->drops_h);
        if (c->widx_d) cudaFree(c->widx_d);
        delete c;
        return false;
    }
    g_dcap = c;
    return true;
}

bool capture_router_donor_active() { return g_dcap != nullptr; }

// The host layer of the row that owns the donor ring (baby step 22): the D2 records carry it as "host_layer" meta, so
// the offline translators (tools/qdh/d2_map.py) take it from the record instead of the spec.
static int g_dcap_host_layer = -1;
void capture_router_donor_set_host_layer(int layer) { g_dcap_host_layer = layer; }
int capture_router_donor_host_layer() { return g_dcap_host_layer; }

void capture_router_donor_sample(int layer, const float* logits, int n_rows, int row_base, int n_expert, void* stream) {
    if (g_dcap == nullptr || n_rows < 1 || logits == nullptr || n_expert != g_dcap->n_expert) return;
    DonorSampleArgs a{};
    a.ring = g_dcap->ring_d;
    a.seen = g_cap->seen_d;
    a.widx = g_dcap->widx_d;
    a.cons = g_dcap->cons_d;
    a.drops = g_dcap->drops_d;
    a.slots = kCaptureRingSlots;
    a.every = g_dcap->every;
    a.tail = g_dcap->tail;
    a.layer = layer;
    a.n_expert = n_expert;
    a.row_base = row_base;
    capture_donor_top_k<<<n_rows, kSampleThreads, 0, static_cast<cudaStream_t>(stream)>>>(a, logits);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("capture donor sample: ") + cudaGetErrorString(e));
}

int capture_router_donor_drain(DonorTake take, void* user) {
    if (g_dcap == nullptr || take == nullptr) return 0;
    int taken = 0;
    for (;;) {
        const DonorSlot* s = g_dcap->ring_h + (g_dcap->next & (uint64_t) (kCaptureRingSlots - 1));
        if (__atomic_load_n(&s->seq, __ATOMIC_ACQUIRE) != (uint32_t) (g_dcap->next + 1)) break;
        take(*s, user);
        g_dcap->next += 1;
        taken += 1;
        __atomic_store_n(g_dcap->cons_h, (uint32_t) g_dcap->next, __ATOMIC_RELEASE);
    }
    return taken;
}

uint64_t capture_router_donor_drops() {
    if (g_dcap == nullptr) return 0;
    return __atomic_load_n(g_dcap->drops_h, __ATOMIC_RELAXED);
}

}  // namespace strata::kernels
