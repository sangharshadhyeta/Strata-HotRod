// See include/strata/qdh/donor_slots.hpp.
#include "strata/qdh/donor_slots.hpp"
#include "strata/qdh/donor_tier.hpp"
#include "../dsv41/ds4_iq.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <unordered_map>

namespace strata::qdh {
namespace iq = strata::ds4::gguf::iq;

namespace {

// rows of k values -> int8 per 32 with the F32 scale max|x| / 127 (ds4_gguf.cu's q8_quant), for the rows listed
__global__ void donor_q8_kernel(const float* __restrict__ x, int k, const int* __restrict__ rows, int8_t* __restrict__ q,
                                float* __restrict__ d) {
    const int r = rows[blockIdx.y], b = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (b * 32 >= k) return;
    const float v = x[(size_t) r * k + (size_t) b * 32 + lane];
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    q[(size_t) r * k + (size_t) b * 32 + lane] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if (lane == 0) d[(size_t) r * (k / 32) + b] = sc;
}

uint64_t key_of(int64_t l, int64_t e) { return ((uint64_t) l << 32) | (uint64_t) e; }

struct Slot {
    uint64_t key = 0;
    bool full = false;
    cudaEvent_t landed = nullptr;
    uint8_t* stage = nullptr;                 ///< the slot's pinned staging buffer: admit copies the blob here (a plain
                                              ///< host memcpy) and the DMA runs from here, so the copy never goes through
                                              ///< the driver's pageable staging pool (step 40: a burst of admits blocked
                                              ///< the window thread in cudaMemcpyAsync while the card ran the windows)
    std::shared_ptr<const DonorBlob> pending;   // the copy's source, held until it has landed
};

struct State {
    bool on = false;
    bool resident = false;   ///< step 42: a timeout costs only that window's card picks; the slots stay resident
    size_t stride = 0, blob = 0;
    uint8_t* base = nullptr;
    std::vector<Slot> slots;
    std::unordered_map<uint64_t, int> where;
    std::unordered_map<uint64_t, float> heat;
    float decay = 0.7f, min_gain = 1.5f;
    cudaStream_t run = nullptr, copy = nullptr;
    cudaEvent_t done = nullptr;
    int n_embd = 0, n_ff = 0;
    int8_t *xq = nullptr, *hq = nullptr;
    float *xd = nullptr, *hd = nullptr, *h = nullptr, *part = nullptr;
    unsigned long long* d_blob = nullptr;
    int *d_start = nullptr, *d_ent = nullptr, *d_n = nullptr, *d_rows = nullptr;
    // host mirrors of the uploads (pinned): inputs, the group lists, the outputs
    int8_t* h_xq = nullptr;
    float *h_xd = nullptr, *h_part = nullptr;
    float* h_part_big = nullptr;   ///< step 41: the growable pinned output staging (one [128][Q] chunk per 16-row chunk)
    size_t h_part_cap = 0;
    unsigned long long* h_blob = nullptr;
    int *h_start = nullptr, *h_ent = nullptr, *h_n = nullptr, *h_rows = nullptr;
    std::vector<DonorGpuPick> picks;
    DonorSlots::Stats st;
} S;

bool scratch(int n_embd, int n_ff) {
    if (S.n_embd == n_embd && S.n_ff == n_ff) return true;
    if (S.n_embd != 0) return false;   // one donor format per process
    const size_t R = kDonorRows, E = (size_t) kDonorRows * kDonorK, Q = (size_t) n_embd, F = (size_t) n_ff, NS = S.slots.size();
    auto dev = [](auto*& p, size_t n) { return cudaMalloc(&p, n * sizeof(*p)) == cudaSuccess; };
    auto pin = [](auto*& p, size_t n) { return cudaHostAlloc((void**) &p, n * sizeof(*p), cudaHostAllocDefault) == cudaSuccess; };
    if (!dev(S.xq, R * Q) || !dev(S.xd, R * Q / 32) || !dev(S.hq, E * F) || !dev(S.hd, E * F / 32) || !dev(S.h, E * F) ||
        !dev(S.part, E * Q) || !dev(S.d_blob, NS) || !dev(S.d_start, NS + 1) || !dev(S.d_ent, E) || !dev(S.d_n, 1) ||
        !dev(S.d_rows, E) || !pin(S.h_xq, R * Q) || !pin(S.h_xd, R * Q / 32) || !pin(S.h_part, E * Q) || !pin(S.h_blob, NS) ||
        !pin(S.h_start, NS + 1) || !pin(S.h_ent, E) || !pin(S.h_n, 1) || !pin(S.h_rows, E))
        return false;
    S.n_embd = n_embd;
    S.n_ff = n_ff;
    return true;
}

bool landed(Slot& s) {
    if (!s.pending) return s.full;
    if (cudaEventQuery(s.landed) != cudaSuccess) return false;
    s.pending.reset();
    s.full = true;
    return true;
}

void off(const char* why) {
    std::fprintf(stderr, "strata qdh: donor slots are off (%s); the donor experts run on the CPU\n", why);
    S.on = false;
}

}  // namespace

bool donor_slots_reserve(int n_slots, size_t blob_bytes) {
    if (S.base != nullptr || n_slots <= 0 || blob_bytes == 0) return S.on;
    S.stride = (blob_bytes + 255) / 256 * 256;
    S.blob = blob_bytes;
    if (cudaMalloc(&S.base, S.stride * (size_t) n_slots) != cudaSuccess) {
        (void) cudaGetLastError();
        S.base = nullptr;
        return false;
    }
    S.slots.resize((size_t) n_slots);
    for (Slot& s : S.slots) {
        if (cudaEventCreateWithFlags(&s.landed, cudaEventDisableTiming) != cudaSuccess) return false;
        if (cudaHostAlloc((void**) &s.stage, S.stride, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            s.stage = nullptr;
        }
    }
    if (cudaStreamCreateWithFlags(&S.run, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&S.copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&S.done, cudaEventDisableTiming) != cudaSuccess)
        return false;
    S.on = true;
    return true;
}

void donor_slots_set_rule(float decay, float min_gain) {
    S.decay = decay;
    S.min_gain = min_gain;
}

void donor_slots_set_resident(bool on) {
    S.resident = on;
    if (on && S.on)
        std::fprintf(stderr, "strata qdh: donor slots are card-resident: a slow window loses only its card picks; the slots stay on the card\n");
}

DonorSlots* DonorSlots::get() {
    static DonorSlots d;
    return S.on ? &d : nullptr;
}

int DonorSlots::slot(int64_t l, int64_t e) {
    const auto it = S.where.find(key_of(l, e));
    return it != S.where.end() && landed(S.slots[(size_t) it->second]) ? it->second : -1;
}

bool DonorSlots::prepare(int n_embd, int n_ff) {
    if (!S.on) return false;
    if (scratch(n_embd, n_ff)) return true;
    off("no device memory for the scratch buffers");
    return false;
}

bool DonorSlots::launch(int gu_type, int d_type, size_t up_off, size_t down_off, int n_embd, int n_ff, const float* x, int n_rows,
                        const std::vector<DonorGpuPick>& picks) {
    const auto t_launch = std::chrono::steady_clock::now();
    S.picks.clear();
    if (!S.on || picks.empty() || !iq::supported(gu_type) || !iq::supported(d_type)) return false;
    for (const DonorGpuPick& p : picks)
        if (p.k >= kDonorK) return false;
    if (!scratch(n_embd, n_ff)) { off("no device memory for the scratch buffers"); return false; }
    const size_t Q = (size_t) n_embd;
    // step 41: windows larger than the scratch's 16 rows run as chunks of 16 (the single pass's windows are up to 512 rows)
    const size_t chunks = ((size_t) n_rows + kDonorRows - 1) / kDonorRows;
    const size_t need = chunks * (size_t) kDonorRows * kDonorK * Q;
    if (need > S.h_part_cap) {
        if (S.h_part_big != nullptr) (void) cudaFreeHost(S.h_part_big);
        S.h_part_big = nullptr;
        if (cudaHostAlloc((void**) &S.h_part_big, need * 4, cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            off("no pinned memory for the card path's outputs");
            return false;
        }
        S.h_part_cap = need;
    }
    const cudaStream_t s = S.run;
    auto up = [&](void* d, const void* h, size_t n) { return cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, s) == cudaSuccess; };
    for (int r0 = 0; r0 < n_rows; r0 += kDonorRows) {
        const int nc = std::min(kDonorRows, n_rows - r0);
        for (int r = 0; r < nc; ++r)
            for (size_t b = 0; b < Q / 32; ++b) {
                const float* v = x + (size_t) (r0 + r) * Q + b * 32;
                float am = 0.0f;
                for (int i = 0; i < 32; ++i) am = std::fmax(am, std::fabs(v[i]));
                const float d = am / 127.0f;
                S.h_xd[(size_t) r * (Q / 32) + b] = d;
                for (int i = 0; i < 32; ++i) S.h_xq[(size_t) r * Q + b * 32 + i] = (int8_t) (am > 0.0f ? std::lrintf(v[i] / d) : 0);
            }
        // one group per slot: its expert's blob and the entries (chunk-local row * 8 + pick) that run it
        std::map<int, std::vector<int>> by_slot;
        for (const DonorGpuPick& p : picks)
            if (p.row >= r0 && p.row < r0 + nc) by_slot[p.slot].push_back((p.row - r0) * kDonorK + p.k);
        int g = 0, m = 0, ne_max = 0;
        for (const auto& kv : by_slot) {
            S.h_blob[g] = (unsigned long long) (S.base + (size_t) kv.first * S.stride);
            S.h_start[g] = m;
            for (int ent : kv.second) { S.h_rows[m] = ent; S.h_ent[m++] = ent; }
            ne_max = std::max(ne_max, (int) kv.second.size());
            ++g;
        }
        S.h_start[g] = m;
        S.h_n[0] = g;
        if (!up(S.xq, S.h_xq, (size_t) nc * Q) || !up(S.xd, S.h_xd, (size_t) nc * Q / 8) || !up(S.d_blob, S.h_blob, (size_t) g * 8) ||
            !up(S.d_start, S.h_start, (size_t) (g + 1) * 4) || !up(S.d_ent, S.h_ent, (size_t) m * 4) || !up(S.d_n, S.h_n, 4) ||
            !up(S.d_rows, S.h_rows, (size_t) m * 4)) { off("an upload failed"); return false; }
        iq::Args a{};
        a.grp_ptr = S.d_blob;
        a.grp_start = S.d_start;
        a.grp_ent = S.d_ent;
        a.n_groups = S.d_n;
        a.tr[0] = 0; a.tr[1] = up_off; a.tr[2] = down_off;
        a.n_embd = n_embd; a.n_ff = n_ff;
        a.limit = 0.0f;   // as the CPU pool computes these blobs
        a.xq = S.xq; a.xd = S.xd; a.hq = S.hq; a.hd = S.hd; a.h = S.h; a.part = S.part;
        a.tg = gu_type; a.td = d_type;
        if (!iq::gate_up(a, g, ne_max, s)) { off("the gate/up kernel refused the format"); return false; }
        donor_q8_kernel<<<dim3((unsigned) ((n_ff / 32 + 7) / 8), (unsigned) m), 256, 0, s>>>(S.h, n_ff, S.d_rows, S.hq, S.hd);
        if (!iq::down(a, g, ne_max, s)) { off("the down kernel refused the format"); return false; }
        const size_t span = (size_t) kDonorRows * kDonorK * Q;
        if (cudaMemcpyAsync(S.h_part_big + (size_t) ((size_t) r0 / kDonorRows) * span, S.part, span * 4, cudaMemcpyDeviceToHost, s) !=
                cudaSuccess ||
            cudaGetLastError() != cudaSuccess) { off("a launch failed"); return false; }
    }
    if (cudaEventRecord(S.done, s) != cudaSuccess || cudaGetLastError() != cudaSuccess) { off("a launch failed"); return false; }
    S.picks = picks;
    S.st.launches++;
    S.st.launch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_launch).count();
    return true;
}

bool DonorSlots::finish() {
    if (S.picks.empty()) return true;
    // a bounded wait: the window's main stream is waiting for the host here, and if the card could not run these kernels
    // beside that wait, waiting for them without a limit would hang the engine.  Step 41 kept step 40's 2 s limit and
    // its permanent off: in the single pass the card kernels crawl while the engine's windows saturate the card, the
    // first launch times out, the slots turn off, and the rest of the run computes on the CPU (as step 40 did).  A
    // longer limit only made every window of the single pass wait the full limit (step 41 window 3: 1723 s for 511
    // positions instead of 74 s).
    const auto t0 = std::chrono::steady_clock::now();
    cudaError_t q;
    while ((q = cudaEventQuery(S.done)) == cudaErrorNotReady)
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) break;
    (void) cudaGetLastError();
    const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    S.st.wait_ms += waited;
    if (q != cudaSuccess) {
        if (q == cudaErrorNotReady && S.resident) {
            // Step 42: the card-resident tier keeps its slots and its stream.  This window's card picks are lost
            // (the CPU pool did not take them), but the next window starts from the same resident set instead of
            // falling back to CPU-only for the rest of the run.
            S.st.timeouts++;
            S.st.lost_picks += S.picks.size();
            S.picks.clear();
            return false;
        }
        off("its kernels did not finish beside the window's wait");
        S.picks.clear();
        return false;
    }
    for (const DonorGpuPick& p : S.picks) {
        const size_t off = ((size_t) (p.row / kDonorRows) * (kDonorRows * kDonorK) + (size_t) (p.row % kDonorRows) * kDonorK + (size_t) p.k) *
                           (size_t) S.n_embd;
        std::memcpy(p.out, S.h_part_big + off, (size_t) S.n_embd * 4);
    }
    S.st.gpu_picks += S.picks.size();
    S.picks.clear();
    return true;
}

void DonorSlots::note(int64_t l, int64_t e) { S.heat[key_of(l, e)] += 1.0f; }

int DonorSlots::choose(int64_t l, int64_t e) const {
    const uint64_t k = key_of(l, e);
    if (S.where.count(k) != 0) return -1;
    const auto hk = S.heat.find(k);
    const float mine = hk == S.heat.end() ? 0.0f : hk->second;
    int best = -1;
    float cold = 0.0f;
    for (int i = 0; i < (int) S.slots.size(); ++i) {
        const Slot& s = S.slots[(size_t) i];
        if (s.pending) continue;
        if (!s.full) return i;
        const auto h = S.heat.find(s.key);
        const float v = h == S.heat.end() ? 0.0f : h->second;
        if (best < 0 || v < cold) { best = i; cold = v; }
    }
    return best >= 0 && mine >= cold + S.min_gain ? best : -1;
}

bool DonorSlots::resident() const { return S.resident; }

int DonorSlots::copies_free() {
    int busy = 0;
    for (Slot& s : S.slots) {
        (void) landed(s);
        busy += s.pending ? 1 : 0;
    }
    return (int) S.slots.size() / kDonorSlotsPerRow - busy;
}

void DonorSlots::admit(int i, int64_t l, int64_t e, std::shared_ptr<const DonorBlob> blob, size_t bytes) {
    if (!S.on || i < 0 || i >= (int) S.slots.size() || !blob || bytes > S.blob) return;
    Slot& s = S.slots[(size_t) i];
    if (s.full) { S.where.erase(s.key); ++S.st.evictions; }
    s.full = false;
    s.key = key_of(l, e);
    const uint8_t* src = blob->data;
    if (s.stage != nullptr) {
        std::memcpy(s.stage, blob->data, bytes);   // the blob into the slot's pinned staging; the DMA below runs from there
        src = s.stage;
    }
    if (cudaMemcpyAsync(S.base + (size_t) i * S.stride, src, bytes, cudaMemcpyHostToDevice, S.copy) != cudaSuccess ||
        cudaEventRecord(s.landed, S.copy) != cudaSuccess) { off("a copy into a slot failed"); return; }
    s.pending = std::move(blob);
    S.where[s.key] = i;
    ++S.st.copies;
}

void DonorSlots::decay() {
    for (auto& kv : S.heat) kv.second *= S.decay;
}

DonorSlots::Stats DonorSlots::stats() const {
    DonorSlots::Stats st = S.st;
    st.slots = (int) S.slots.size();
    for (const Slot& s : S.slots) st.filled += s.full ? 1 : 0;
    return st;
}

}  // namespace strata::qdh
