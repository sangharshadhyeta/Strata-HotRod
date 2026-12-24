// src/core/mtp.cpp - see include/strata/core/mtp.hpp.
#include "strata/core/engine_scope.hpp"
#include "strata/core/mtp.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/core/coupled_draft.hpp"
#include "strata/core/spec_prob.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/progress.hpp"

#include "strata/core/native_head.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/shared_expert.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <system_error>
#include <vector>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(_WIN32)
#include <intrin.h>
#elif defined(__x86_64__)
#include <immintrin.h>
#endif

#ifdef STRATA_NATIVE_EXPERTS
#include "ggml.h"   // --mtp-q4: the head rows' and projections' formats, dequantized and requantized at load
#endif

#if defined(STRATA_GPU_METAL)
// The Metal backend's MTP drafter (metal/src/engine/window.cpp, beside the decode window it reads): load, prefill and
// draft hand over to it; bind has nothing to bind there.
namespace strata::metal_engine {
bool mtp_load(const std::string& rt_dir, int max_t, std::string& err);
bool mtp_prefill(const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err);
bool mtp_draft(int T, const int32_t* tokens, int64_t p, int a, int max_steps, int32_t* drafts, float* probs, float min_p,
               int* n_drafts, std::string& err);
}  // namespace strata::metal_engine
#endif

namespace strata::core {
namespace {

constexpr float EPS = 1e-6f;

// #783 PR-i: STRATA_MTP_CATCHUP_ALL=1 catches the drafter's K/V up for the whole verified window, rejected rows included
bool mtp_catchup_all() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_CATCHUP_ALL");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}
constexpr int GGML_Q8_0 = 8;
constexpr int GGML_Q4_0 = 2;
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

// STRATA_MTP_SYNC=1 (debug/diagnostic, read once): every drafter entry point that touches trunk-owned memory waits for the
// device before its first read/write and after its last, and the window copies are synchronous, so no drafter work overlaps
// the trunk.  Off (unset): nothing here runs.
bool mtp_debug_sync() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_SYNC");
        const bool b = v != nullptr && v[0] == '1';
        if (b) std::fprintf(stderr, "strata debug: STRATA_MTP_SYNC=1: the drafter is ordered with the trunk (device sync at each entry and exit)\n");
        return b;
    }();
    return on;
}
// STRATA_MTP_ISOLATE=1 (debug/diagnostic, read once): the drafter writes its window rows into its own arena buffer, never the
// trunk's residual buffer; the trunk's rows are copied in after a device sync.  Off (unset): the drafter uses the trunk's buffer.
bool mtp_debug_isolate() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_MTP_ISOLATE");
        const bool b = v != nullptr && v[0] == '1';
        if (b) std::fprintf(stderr, "strata debug: STRATA_MTP_ISOLATE=1: the drafter has its own window buffer (the trunk's residuals are not written)\n");
        return b;
    }();
    return on;
}
// Brackets one drafter entry point with device syncs when STRATA_MTP_SYNC=1 (a no-op otherwise).
struct TrunkOrder {
    bool on;
    TrunkOrder() : on(mtp_debug_sync()) { if (on) cudaDeviceSynchronize(); }
    ~TrunkOrder() { if (on) cudaDeviceSynchronize(); }
};

bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

strata::kernels::QsaShapes shapes_of(const ModelGeometry& g) { return qsa_shapes(g); }

// 64-bit seek/tell on a `FILE*`: `fseek`/`ftell` take a 32-bit `long` on Windows and would wrap past 2 GiB.
#if defined(_WIN32)
#define STRATA_FILE_SEEK64(f, o, w) _fseeki64((f), (long long) (o), (w))
#define STRATA_FILE_TELL64(f) _ftelli64(f)
#else
#define STRATA_FILE_SEEK64(f, o, w) fseeko((f), (off_t) (o), (w))
#define STRATA_FILE_TELL64(f) ftello(f)
#endif

bool read_file(const std::string& path, std::vector<uint8_t>& out) {
    // Loader fix (0.1.15+loaderfix.2): `ifstream::read` reaches the disk as 4095-byte reads on MSVC - the same
    // split `load_experts_ranges` had - so the drafter's 111 MiB dense blob paid 4 KiB per operation on a cold
    // start.  `fread` passes a request bigger than the stream buffer straight to `ReadFile()`.
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    // A `FILE*` has no destructor and the short-read path below returns early: the guard closes on every path.
    struct Closer {
        FILE* f;
        ~Closer() { if (f != nullptr) std::fclose(f); }
    } closer{f};
    if (STRATA_FILE_SEEK64(f, 0, SEEK_END) != 0) return false;
    const long long n = (long long) STRATA_FILE_TELL64(f);
    if (n < 0 || STRATA_FILE_SEEK64(f, 0, SEEK_SET) != 0) return false;
#if !defined(_WIN32)
    strata::platform::advise_willneed(fileno(f), 0, (uint64_t) n);
#endif
    out.resize((size_t) n);
    return n == 0 || std::fread(out.data(), 1, (size_t) n, f) == (size_t) n;
}

// The drafter dir's routed experts.  tools/mtp_rt_any.py writes experts.txt for an expert file of its own (a native ggml-type
// blob, e.g. Qwen4's Q8_0): its count, width, FFN width, blob bytes and type.  Without it the dir is QFN's (tools/mtp_rt.py):
// 512 experts of the Q2_0 pack.  The drafter's expert count is its own file's (the target may be pruned); its width and FFN
// width must be the target's.
struct ExpertIndex {
    int64_t ne = 512;
    int64_t k = 10;     ///< the drafter's experts per token: experts.txt "top_k" (0 when a native dir does not record it); QFN's pack is top-10
    uint64_t blob = strata::kernels::cpu::BLOB;
    int native = -1;    ///< the ggml type of a native blob's gate/up (experts.txt "format native"); -1: the Q2_0 pack
    int native_d = -1;  ///< and of its down
};

bool read_expert_index(const std::string& rt_dir, const ModelGeometry& g, ExpertIndex& ix, std::string& err) {
    ix = ExpertIndex{};
    std::ifstream f(rt_dir + "/experts.txt");
    if (!f) return true;
    ix.k = 0;   // a native dir's top_k is read below
    std::map<std::string, std::string> kv;
    for (std::string line; std::getline(f, line);) {
        std::istringstream is(line);
        std::string k, v;
        if (is >> k >> v) kv[k] = v;
    }
    auto num = [&kv](const char* k, long long& out) {
        const auto it = kv.find(k);
        if (it == kv.end()) return false;
        out = std::atoll(it->second.c_str());
        return true;
    };
    long long ne = 0, n_embd = 0, n_ff = 0, blob = 0, gu = -1, dt = -1;
    if (!num("n_expert", ne) || !num("n_embd", n_embd) || !num("n_ff", n_ff) || !num("blob_bytes", blob) ||
        !num("gu_type", gu) || !num("d_type", dt)) {
        err = "mtp: " + rt_dir + "/experts.txt is incomplete";
        return false;
    }
    if (ne < 1 || blob < 1 || n_embd != g.n_embd || n_ff != g.n_ff) {
        err = "mtp: " + rt_dir + "/experts.txt is " + std::to_string(ne) + " experts of " + std::to_string(n_embd) + " x " +
              std::to_string(n_ff) + ", the model is " + std::to_string(g.n_embd) + " x " + std::to_string(g.n_ff);
        return false;
    }
    if (kv["format"] == "native") {
        if (gu != dt) { err = "mtp: " + rt_dir + "/experts.txt has two expert types (gate/up and down)"; return false; }
        ix.native = (int) gu;
        ix.native_d = (int) dt;
    }
    if (const auto it = kv.find("top_k"); it != kv.end()) {
        const long long k = std::atoll(it->second.c_str());
        if (k < 1 || k > ne) { err = "mtp: " + rt_dir + "/experts.txt top_k " + it->second + " is not in 1.." + std::to_string(ne); return false; }
        ix.k = k;
    }
    ix.ne = ne;
    ix.blob = (uint64_t) blob;
    return true;
}

}  // namespace

namespace {
// STRATA_MTP_TALLY=<file> (measurement only, off by default): the drafter's router weight per rank and expert (native_route_tally),
// written to <file> as 11 * ne + 1 little-endian floats every 64 draft rounds and when the drafter ends.
struct MtpTally {
    const char* path = std::getenv("STRATA_MTP_TALLY");
    float* dev = nullptr;
    int64_t ne = 0;   ///< the drafter's experts (set with dev)
    int k = 0;        ///< the drafter's experts per token (set with dev)
    static constexpr unsigned int kSeqCap = 1u << 20;   // routed tokens kept in order (<file>.seq): 80 MiB
    int32_t* seq_ids = nullptr;
    float* seq_w = nullptr;
    unsigned int* seq_n = nullptr;
    uint64_t rounds = 0;
    void tick() { if (dev != nullptr && (++rounds & 63u) == 0) dump(); }   // each draft entry point: the tally so far, every 64 calls
    void dump() {
        if (dev == nullptr) return;
        std::vector<float> h(11 * (size_t) ne + 1);
        if (cudaMemcpy(h.data(), dev, h.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        const std::string tmp = std::string(path) + ".tmp";
        if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
            std::fwrite(h.data(), sizeof(float), h.size(), f);
            std::fclose(f);
            std::error_code ec, ec2;   // replaces an existing file on Windows too (std::rename does not; issue #8)
            std::filesystem::rename(tmp, path, ec);
            if (ec) std::filesystem::remove(tmp, ec2);
        }
        unsigned int n = 0;   // <file>.seq: u32 tokens, then their ids (int32 x k each), then their weights (float x k each)
        if (seq_n == nullptr || cudaMemcpy(&n, seq_n, sizeof(n), cudaMemcpyDeviceToHost) != cudaSuccess) return;
        n = std::min(n, kSeqCap);
        std::vector<int32_t> si((size_t) n * k);
        std::vector<float> sw((size_t) n * k);
        if (n > 0 && (cudaMemcpy(si.data(), seq_ids, si.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
                      cudaMemcpy(sw.data(), seq_w, sw.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)) return;
        const std::string sp = std::string(path) + ".seq", st = sp + ".tmp";
        if (FILE* f = std::fopen(st.c_str(), "wb")) {
            std::fwrite(&n, sizeof(n), 1, f);
            std::fwrite(si.data(), 4, si.size(), f);
            std::fwrite(sw.data(), 4, sw.size(), f);
            std::fclose(f);
            std::error_code ec, ec2;   // replaces an existing file on Windows too (std::rename does not; issue #8)
            std::filesystem::rename(st, sp, ec);
            if (ec) std::filesystem::remove(st, ec2);
        }
    }
} g_tally;
}

#if !defined(_WIN32) && !defined(STRATA_GPU_METAL)
// STRATA_MTP_SLOTS: the loader's state.  The thread reads experts.bin into one of kBufs pinned buffers per request; the
// drafter's service (its stream idle) installs the ready ones and frees the copied ones.  The fields are guarded by mu.
struct MtpSlotLoader {
    static constexpr int kBufs = 8;
    enum State { kFree, kLoading, kReady, kCopying };
    int fd = -1;
    uint8_t* buf[kBufs] = {};
    State state[kBufs] = {};
    int exp_of[kBufs] = {};
    bool bad[kBufs] = {};     ///< the read came up short
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int> req;      ///< expert ids asked for
    bool stop = false;
    std::thread th;
    // STRATA_MTP_LA: the predicted experts (served only while req is empty), the window's mapped record (its sequence at [0]), the drafter's
    // slot map and pending flags (read and written under mu), the loads per window, and the last sequence polled
    std::deque<int> pred;
    const volatile int* pred_h = nullptr;
    const int32_t* h_slot = nullptr;
    std::vector<bool>* pending = nullptr;
    int loads = 0;
    int seq_seen = 0;
    size_t blob = 0;   ///< bytes of one expert in experts.bin (the drafter's)
    int64_t ne = 0;    ///< the drafter's routed experts (set with the loader; 0 until then: every expert id is refused)
    int64_t k = 0;     ///< the drafter's top-k: the record holds k picks per row (set with the loader)
};

// STRATA_MTP_LA: a new window's record (under mu): its rows from the last down, each row's predicted ranks 0 and 1, the experts that are not
// resident and not pending, at most `loads` per window.  The queue holds at most 16 (a window's predictions wait for the drafter's round).
void slot_pred_poll(MtpSlotLoader* L) {
    if (L->pred_h == nullptr) return;
    const int seq = L->pred_h[0];
    if (seq == L->seq_seen) return;
    L->seq_seen = seq;
    const int n = std::min(std::max((int) L->pred_h[1], 0), 8);
    int taken = 0;
    for (int t = n - 1; t >= 0 && taken < L->loads; --t)
        for (int r = 0; r < 2 && taken < L->loads; ++r) {
            const int e = L->pred_h[2 + (int) L->k * t + r];   // the record: K picks per row (the drafter's K, set_la_mtp checks it)
            if (e < 0 || e >= L->ne || L->pred.size() >= 16 || L->h_slot[e] >= 0 || (*L->pending)[(size_t) e]) continue;
            (*L->pending)[(size_t) e] = true;
            L->pred.push_back(e);
            ++taken;
        }
}

void slot_loader_main(MtpSlotLoader* L) {
    const size_t blob = L->blob;
    std::unique_lock<std::mutex> lk(L->mu);
    for (;;) {
        slot_pred_poll(L);
        if (L->stop) return;
        if (L->req.empty() && L->pred.empty()) {
            // with the learner on, the wait is 100 us at most, so the window's record is polled while the loader is idle
            if (L->pred_h != nullptr) L->cv.wait_for(lk, std::chrono::microseconds(100), [L] { return L->stop || !L->req.empty(); });
            else L->cv.wait(lk, [L] { return L->stop || !L->req.empty(); });
            continue;
        }
        const bool from_req = !L->req.empty();   // real misses first
        const int e = from_req ? L->req.front() : L->pred.front();
        if (from_req) L->req.pop_front();
        else L->pred.pop_front();
        int b = -1;
        auto find_free = [L] {
            for (int i = 0; i < MtpSlotLoader::kBufs; ++i) if (L->state[i] == MtpSlotLoader::kFree) return i;
            return -1;
        };
        L->cv.wait(lk, [&] { return L->stop || (b = find_free()) >= 0; });
        if (L->stop) return;
        L->state[b] = MtpSlotLoader::kLoading;
        L->exp_of[b] = e;
        L->bad[b] = false;
        lk.unlock();
        uint8_t* dst = L->buf[b];
        bool ok = true;
        for (size_t got = 0; got < blob && ok;) {
            const ssize_t r = ::pread(L->fd, dst + got, blob - got, (off_t) ((uint64_t) e * blob + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) ok = false;
            else got += (size_t) r;
        }
        lk.lock();
        L->bad[b] = !ok;
        L->state[b] = MtpSlotLoader::kReady;
    }
}

void print_slot_stats(const unsigned long long* st, uint64_t rounds, uint64_t loads, int k) {
    const volatile unsigned long long* v = st;   // [r] picks of rank r, [10 + r] hits of rank r (written by the kernel); r < k
    auto pct = [](unsigned long long hit, unsigned long long pick) { return pick ? 100.0 * (double) hit / (double) pick : 0.0; };
    unsigned long long h3 = 0, p3 = 0;
    for (int r = 3; r < k; ++r) { h3 += v[10 + r]; p3 += v[r]; }
    std::fprintf(stderr, "strata mtp slots: %llu rounds, hits r0 %.1f%% r1 %.1f%% r2 %.1f%% r3-%d %.1f%%, %llu loads\n",
                 (unsigned long long) rounds, pct(v[10], v[0]), pct(v[11], v[1]), pct(v[12], v[2]), k - 1, pct(h3, p3),
                 (unsigned long long) loads);
}
#endif

MtpDrafter::~MtpDrafter() {
    g_tally.dump();
    if (cs_) cudaStreamSynchronize(cs_);
    if (host_experts_) cudaFreeHost(host_experts_);   // park_pin_: the pinned copy (null unless parked with it)
    slot_stop();   // the loader thread ends before anything it uses is freed
    if (zc_h_) cudaFreeHost(zc_h_);   // STRATA_MTP_ZC: the pinned RAM copy and its pointer tables
    if (h_ptr_) cudaFreeHost(h_ptr_);
    if (d_ptr_) cudaFree(d_ptr_);
    for (auto& e : prefill_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) cudaGraphExecDestroy(e);
    if (pf_dev_) cudaFree(pf_dev_);
    if (dense4_) cudaFree(dense4_);
    for (auto& e : round_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : round_exec_c_) if (e) cudaGraphExecDestroy(e);
    for (auto& e : step_exec_c_) if (e) cudaGraphExecDestroy(e);
    if (cparams_) cudaFree(cparams_);
    if (cring_) cudaFree(cring_);
    if (dinv_) cudaFree(dinv_);
    if (cscratch_) cudaFree(cscratch_);
    if (h_cparams_) cudaFreeHost(h_cparams_);
    if (h_chist_) cudaFreeHost(h_chist_);
    if (h_q_) cudaFreeHost(h_q_);
    if (cs_) cudaStreamDestroy(cs_);
    if (side_) cudaStreamDestroy(side_);
    if (sh_fork_) cudaEventDestroy(sh_fork_);
    if (sh_join_) cudaEventDestroy(sh_join_);
    if (owns_weights_ && dense_) cudaFree(dense_);
    if (owns_weights_ && experts_) cudaFree(experts_);
    if (d_slot_) cudaFree(d_slot_);
    if (h_slot_) cudaFreeHost(h_slot_);
    if (ref_h_) cudaFreeHost(ref_h_);
    if (want_h_) cudaFreeHost(want_h_);
    if (want_n_h_) cudaFreeHost(want_n_h_);
    if (st_h_) cudaFreeHost(st_h_);
    if (state_arena_) cudaFree(state_arena_);
    if (arena_) cudaFree(arena_);
    if (head_logits_) cudaFree(head_logits_);
    if (owns_draft_head_ && dhead_) { strata::kernels::native_q6_k_unpack(dhead_); cudaFree(dhead_); }
    if (owns_draft_head_ && dvocab_) cudaFree(dvocab_);
    if (ev_chain_) cudaEventDestroy(ev_chain_);
    for (cudaEvent_t e : ev_step_) if (e) cudaEventDestroy(e);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_, h_force_};
    for (void* h : hosts) if (h) cudaFreeHost(h);
}

// PARK / UNPARK (mtp.hpp).  Between requests only: nothing here runs on a draft, prefill or verify path, and draft() has
// no new check (its graphs are captured by capture_round/capture_step when their exec is null, as on a fresh load).
bool MtpDrafter::park(std::string& err, double* freed_mib, double* ms) {
    if (parked_) { err = "mtp: already parked"; return false; }
    if (!owns_weights_ || !owns_draft_head_) { err = "mtp: a shared drafter cannot park (it borrows its weights and head)"; return false; }
    if (slots_n_ > 0 || zc_on_) { err = "mtp: a drafter with STRATA_MTP_SLOTS or STRATA_MTP_ZC cannot park"; return false; }
    if (la_mtp_on_) { err = "mtp: the look-ahead learner (STRATA_MTP_LA) cannot park"; return false; }
    if (isolate_) { err = "mtp: STRATA_MTP_ISOLATE cannot park"; return false; }
    if (g_tally.path != nullptr) { err = "mtp: STRATA_MTP_TALLY cannot park"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    const OnDevice on_device(device_);
    const auto t0 = std::chrono::steady_clock::now();
    if (!idle(err)) return false;
    size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);
    if (park_pin_ && experts_ != nullptr && host_experts_ == nullptr) {   // the pinned copy the unpark copies up
        const uint64_t bytes = (uint64_t) ne_ * blob_;
        if (cudaMallocHost((void**) &host_experts_, bytes) != cudaSuccess ||
            cudaMemcpy(host_experts_, experts_, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            if (host_experts_) cudaFreeHost(host_experts_);
            host_experts_ = nullptr;
            (void) cudaGetLastError();
            err = "mtp: the pinned copy of the drafter's experts does not fit in RAM (park without set_park_pinned)";
            return false;
        }
    }
    chain_prep_ = ev_chain_ != nullptr;   // unpark() runs prepare_chain again when it had run
    release_device_();
    parked_ = true;
    cudaDeviceSynchronize();
    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total);
    if (freed_mib != nullptr) *freed_mib = (double) ((long long) free_after - (long long) free_before) / 1048576.0;
    if (ms != nullptr) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "strata mtp: parked (%s)\n", park_pin_ ? "experts pinned in RAM" : "experts re-read on unpark");
    return true;
}

bool MtpDrafter::unpark(std::string& err, double* restored_mib, double* ms) {
    if (!parked_) { err = "mtp: not parked"; return false; }
    const OnDevice on_device(device_);
    const auto t0 = std::chrono::steady_clock::now();
    size_t free_before = 0, total = 0;
    cudaMemGetInfo(&free_before, &total);
    // the same calls a fresh drafter gets: load, then bind (its head, weights and window), then the prepared graphs
    // on failure the partial allocations are released again, so the drafter stays parked and a retry starts clean
    const bool ok = load(rt_dir_, *g_, *ss_, max_t_, err, window_arg_, nullptr) &&
                    (!bound_ || bind(*wt_, head_, trunk_R_, err)) &&
                    (reserve_n_ <= 0 || reserve_prefill(reserve_n_, err)) &&
                    (!chain_prep_ || prepare_chain(err));
    if (!ok) { release_device_(); cudaDeviceSynchronize(); return false; }
    if (host_experts_ != nullptr) { cudaFreeHost(host_experts_); host_experts_ = nullptr; }   // the copy went up: RAM only while parked
    parked_ = false;
    cudaDeviceSynchronize();
    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total);
    if (restored_mib != nullptr) *restored_mib = (double) ((long long) free_before - (long long) free_after) / 1048576.0;
    if (ms != nullptr) *ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

// Frees everything load/bind/prepare allocated on the device (and the mapped staging), in the destructor's order, and resets
// the members those calls set, so that load() after it starts as on a fresh object.  tensors_ and the configuration stay.
void MtpDrafter::release_device_() {
    for (auto& e : round_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : step_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : round_exec_c_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : step_exec_c_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : prefill_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : prefill_dev_exec_) if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    if (cs_) { cudaStreamDestroy(cs_); cs_ = nullptr; }
    if (side_) { cudaStreamDestroy(side_); side_ = nullptr; }
    if (sh_fork_) { cudaEventDestroy(sh_fork_); sh_fork_ = nullptr; }
    if (sh_join_) { cudaEventDestroy(sh_join_); sh_join_ = nullptr; }
    if (ev_chain_) { cudaEventDestroy(ev_chain_); ev_chain_ = nullptr; }
    for (auto& e : ev_step_) if (e) { cudaEventDestroy(e); e = nullptr; }
    if (pf_dev_) { cudaFree(pf_dev_); pf_dev_ = nullptr; }
    pf_cap_ = 0;
    pf_ring_.release();
    if (dense4_) { cudaFree(dense4_); dense4_ = nullptr; }
    q4_off_.clear();
    if (cparams_) { cudaFree(cparams_); cparams_ = nullptr; }
    if (cring_) { cudaFree(cring_); cring_ = nullptr; }
    if (dinv_) { cudaFree(dinv_); dinv_ = nullptr; }
    if (cscratch_) { cudaFree(cscratch_); cscratch_ = nullptr; }
    if (h_cparams_) { cudaFreeHost(h_cparams_); h_cparams_ = nullptr; m_cparams_ = nullptr; }
    if (h_chist_) { cudaFreeHost(h_chist_); h_chist_ = nullptr; m_chist_ = nullptr; }
    if (h_q_) { cudaFreeHost(h_q_); h_q_ = nullptr; m_q_ = nullptr; }
    coupled_ok_ = coupled_active_ = coupled_rec_ = false;
    coupled_j_ = 0;
    if (dhead_) { strata::kernels::native_q6_k_unpack(dhead_); cudaFree(dhead_); dhead_ = nullptr; }
    if (dvocab_) { cudaFree(dvocab_); dvocab_ = nullptr; }
    dvocab_host_.clear();
    n_dvocab_ = 0;
    dhead_type_ = -1;
    if (head_logits_) { cudaFree(head_logits_); head_logits_ = nullptr; }
    if (state_arena_) { cudaFree(state_arena_); state_arena_ = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }   // the buffers carved from it (load carves them again)
    if (dense_) { cudaFree(dense_); dense_ = nullptr; }
    if (experts_) { cudaFree(experts_); experts_ = nullptr; }
    void** hosts[] = {(void**) &h_tok_, (void**) &h_step_, (void**) &h_pos_, (void**) &h_row_, (void**) &h_out_,
                      (void**) &h_prob_, (void**) &h_force_};
    void** mapped_d[] = {(void**) &m_tok_, (void**) &m_step_, (void**) &m_pos_, (void**) &m_row_, (void**) &m_out_,
                         (void**) &m_prob_, (void**) &m_force_};
    for (size_t i = 0; i < sizeof(hosts) / sizeof(hosts[0]); ++i) {
        if (*hosts[i]) cudaFreeHost(*hosts[i]);
        *hosts[i] = nullptr;
        *mapped_d[i] = nullptr;
    }
    st_ = QsaState{};
    tensors_.clear();
    top2_.clear();
    window_R_ = nullptr;
    window_ = 0;
    cap_ = 0;
    max_blocks_ = 0;
    indexer_ = false;
    idx_round_ = false;
    idx_end_ = 0;
    idx_raw_ = qidx_ = iscores_ = idx_snap_ = nullptr;
    sel_ = nullptr;
    own_gr_ = strata::kernels::GrWorkspace{};
    chain_live_ = false;
    steps_seen_ = chain_n_ = chain_early_ = 0;
    staged_ = false;
    n_vocab_ = 0;
    vram_ = 0;
}

// STRATA_MTP_SLOTS: the experts as n slots (the drafter's own; a shared drafter cannot borrow them)
bool MtpDrafter::slots_load(const std::string& rt_dir, std::string& err) {
#if defined(_WIN32) || defined(STRATA_GPU_METAL)
    (void) rt_dir;
    err = "mtp: STRATA_MTP_SLOTS needs a POSIX build";
    return false;
#else
    const size_t blob = blob_;
    const int n = slots_n_;
    // the initial experts: STRATA_MTP_SLOTS_RANK=<file> (512 little-endian u16 ids, most used first), else 0..n-1
    std::vector<int> init;
    std::vector<bool> used((size_t) ne_, false);
    if (const char* rf = std::getenv("STRATA_MTP_SLOTS_RANK"); rf != nullptr && *rf != 0) {
        std::vector<uint8_t> raw;
        if (read_file(rf, raw) && raw.size() == 2 * (size_t) ne_) {
            for (size_t i = 0; i < (size_t) ne_ && (int) init.size() < n; ++i) {
                const int e = raw[2 * i] | (raw[2 * i + 1] << 8);
                if (e < ne_ && !used[(size_t) e]) { used[(size_t) e] = true; init.push_back(e); }
            }
        } else {
            std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS_RANK=%s is not a 1024-byte ranking; using experts 0..%d\n", rf, n - 1);
        }
    }
    for (int e = 0; (int) init.size() < n; ++e) if (!used[(size_t) e]) { used[(size_t) e] = true; init.push_back(e); }
    const int fd = ::open((rt_dir + "/experts.bin").c_str(), O_RDONLY);
    if (fd < 0) { err = "mtp: cannot open experts.bin"; return false; }
    if (cudaMalloc((void**) &experts_, (size_t) n * blob) != cudaSuccess) {
        ::close(fd);
        err = "mtp: the drafter's expert slots do not fit in VRAM";
        return false;
    }
    vram_ += (uint64_t) n * blob;
    std::vector<uint8_t> chunk(blob);
    for (int s = 0; s < n; ++s) {
        for (size_t got = 0; got < blob;) {
            const ssize_t r = ::pread(fd, chunk.data() + got, blob - got, (off_t) ((uint64_t) init[(size_t) s] * blob + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { ::close(fd); err = "mtp: experts.bin is truncated"; return false; }
            got += (size_t) r;
        }
        if (cudaMemcpy(experts_ + (size_t) s * blob, chunk.data(), blob, cudaMemcpyHostToDevice) != cudaSuccess) {
            ::close(fd);
            err = "mtp: the drafter's expert slots";
            return false;
        }
    }
    expert_of_.assign((size_t) n, -1);
    for (int s = 0; s < n; ++s) expert_of_[(size_t) s] = init[(size_t) s];
    if (cudaHostAlloc((void**) &h_slot_, ne_ * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc((void**) &d_slot_, ne_ * sizeof(int32_t)) != cudaSuccess) {
        ::close(fd);
        err = "mtp: the slot map";
        return false;
    }
    for (int e = 0; e < ne_; ++e) h_slot_[e] = -1;
    for (int s = 0; s < n; ++s) h_slot_[init[(size_t) s]] = s;
    cudaMemcpy(d_slot_, h_slot_, ne_ * sizeof(int32_t), cudaMemcpyHostToDevice);
#if !defined(STRATA_GPU_METAL)
    if (la_mtp_on_ && strata::kernels::la_mtp_res_row() != nullptr) cudaMemcpy(strata::kernels::la_mtp_res_row(), d_slot_, ne_ * sizeof(int32_t), cudaMemcpyDeviceToDevice);
#endif
    if (!mapped((size_t) n, (void**) &ref_h_, (void**) &ref_d_) ||
        !mapped(4096 * sizeof(int32_t), (void**) &want_h_, (void**) &want_d_) ||
        !mapped(sizeof(unsigned int), (void**) &want_n_h_, (void**) &want_n_d_) ||
        !mapped(20 * sizeof(unsigned long long), (void**) &st_h_, (void**) &st_d_)) {
        ::close(fd);
        err = "mtp: the slot counters";
        return false;
    }
    pending_.assign((size_t) ne_, false);
    want_read_ = 0;
    clock_hand_ = 0;
    // STRATA_MTP_ZC=1: all 512 experts in pinned RAM (mapped, read once from the open fd); the slots keep the hot ones, a drafter
    // expert that is not in a slot is computed from its RAM copy.  No loader thread here.  If the RAM copy cannot be made, the
    // stand-in mode stays (fd and loader as below).
    // (on by default since 31 Oct; STRATA_MTP_ZC=0: the stand-in mode with the disk loader)
    // (the drafter's zero-copy marks run its routing at its own (experts, k): a drafter shape with no compiled instance keeps the stand-in mode)
    const char* zc_env = std::getenv("STRATA_MTP_ZC");
    const bool zc_req = zc_env == nullptr || std::atoi(zc_env) != 0;
    if (zc_req && !strata::kernels::native_router_topk_supported((int) ne_, (int) k_))
        strata::kernels::route_shape_off_note("STRATA_MTP_ZC (the drafter's experts in pinned RAM)", (int) ne_, (int) k_);
    if (zc_req && strata::kernels::native_router_topk_supported((int) ne_, (int) k_)) {
        const size_t total = (size_t) ne_ * blob;
        std::string why;
        uint8_t* zh = nullptr;
        uint8_t* zd = nullptr;
        const off_t size = ::lseek(fd, 0, SEEK_END);
        if (size < 0 || (size_t) size < total) why = "experts.bin is shorter than " + std::to_string(ne_) + " blobs";
        else if (cudaHostAlloc((void**) &zh, total, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) why = "the pinned RAM copy (cudaHostAlloc) failed";
        else {
            for (size_t got = 0; got < total && why.empty();) {
                const ssize_t r = ::pread(fd, zh + got, total - got, (off_t) got);
                if (r < 0 && errno == EINTR) continue;
                if (r <= 0) why = "reading experts.bin failed";
                else got += (size_t) r;
            }
        }
        if (why.empty() && cudaHostGetDevicePointer((void**) &zd, zh, 0) != cudaSuccess) why = "cudaHostGetDevicePointer failed";
        if (why.empty() && (cudaHostAlloc((void**) &h_ptr_, ne_ * sizeof(unsigned long long), cudaHostAllocDefault) != cudaSuccess ||
                            cudaMalloc((void**) &d_ptr_, ne_ * sizeof(unsigned long long)) != cudaSuccess))
            why = "the expert pointer table";
        if (why.empty()) {
            for (int e = 0; e < ne_; ++e)
                h_ptr_[e] = (unsigned long long) (h_slot_[e] >= 0 ? experts_ + (size_t) h_slot_[e] * blob : zd + (size_t) e * blob);
            if (cudaMemcpy(d_ptr_, h_ptr_, ne_ * sizeof(unsigned long long), cudaMemcpyHostToDevice) != cudaSuccess) why = "the expert pointer table copy";
        }
        if (why.empty()) {
            zc_h_ = zh;
            zc_d_ = zd;
            zc_on_ = true;
            ::close(fd);
            std::fprintf(stderr, "strata mtp: STRATA_MTP_ZC: the drafter's %d non-resident experts are read from %.0f MiB of pinned RAM (exact, no stand-ins); a rank 0-1 miss is promoted into a slot from RAM\n",
                         (int) (ne_ - n), (double) total / 1048576.0);
        } else {
            if (zh) cudaFreeHost(zh);
            if (h_ptr_) { cudaFreeHost(h_ptr_); h_ptr_ = nullptr; }
            if (d_ptr_) { cudaFree(d_ptr_); d_ptr_ = nullptr; }
            (void) cudaGetLastError();
            if (slots_default_) {   // the default never takes stand-ins: without the RAM copy the whole drafter goes on the GPU
                std::fprintf(stderr, "strata mtp: the drafter's RAM copy failed (%s): all %lld experts on the GPU\n", why.c_str(), (long long) ne_);
                ::close(fd);
                cudaFree(experts_);
                experts_ = nullptr;
                vram_ -= (uint64_t) n * blob;
                slots_n_ = 0;
                slots_default_ = false;
                return true;
            }
            std::fprintf(stderr, "strata mtp: STRATA_MTP_ZC off (%s): the stand-in mode stays\n", why.c_str());
        }
        if (const char* iv = std::getenv("STRATA_MTP_ZC_INSTALLS"); iv != nullptr) zc_installs_ = std::max(0, std::min(64, std::atoi(iv)));
    }
    if (zc_on_) {   // the zero-copy mode: no loader (its line above says what the non-resident experts are)
        std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS=%d: %d of %d drafter experts on the GPU (%.0f MiB, %.0f MiB freed)\n",
                     n, n, (int) ne_, (double) n * (double) blob / 1048576.0, (double) (ne_ - n) * (double) blob / 1048576.0);
        return true;
    }
    slot_ld_ = new MtpSlotLoader();   // owns fd from here (slot_stop closes it)
    slot_ld_->fd = fd;
    slot_ld_->blob = blob;   // the loader's read size and offsets (it read 0 bytes before this was set)
    slot_ld_->ne = ne_;
    slot_ld_->k = k_;
    slot_ld_->h_slot = h_slot_;
    slot_ld_->pending = &pending_;
    slot_ld_->loads = la_loads();
    for (uint8_t*& b : slot_ld_->buf) {
        if (cudaHostAlloc((void**) &b, blob, cudaHostAllocDefault) != cudaSuccess) { err = "mtp: the loader's buffers"; return false; }
    }
    slot_ld_->th = strata::core::spawn_in_engine(strata::core::t_engine, slot_loader_main, slot_ld_);
    std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS=%d: %d of %d drafter experts on the GPU (%.0f MiB, %.0f MiB freed), a rank 0-1 miss loads its expert, other misses take a stand-in\n",
                 n, n, (int) ne_, (double) n * (double) blob / 1048576.0, (double) (ne_ - n) * (double) blob / 1048576.0);
    return true;
#endif
}

// The host's share of a round, first thing in draft / chain_launch / draft_first.  Only when the drafter's stream is idle: then
// every copy and every map write is ordered before the next launch, so a slot is never evicted while a copy into it is pending.
void MtpDrafter::slot_service() {
#if !defined(_WIN32) && !defined(STRATA_GPU_METAL)
    if (slots_n_ <= 0 || (slot_ld_ == nullptr && !zc_on_) || cs_ == nullptr) return;
    if (cudaStreamQuery(cs_) != cudaSuccess) return;   // busy: skip this round
    if (zc_on_) { slot_service_zc(); return; }
    MtpSlotLoader& L = *slot_ld_;
    const size_t blob = blob_;
    bool installed = false;
    {
        std::lock_guard<std::mutex> lk(L.mu);
        for (int b = 0; b < MtpSlotLoader::kBufs; ++b)   // a: the copies that have finished
            if (L.state[b] == MtpSlotLoader::kCopying) L.state[b] = MtpSlotLoader::kFree;
        for (int b = 0; b < MtpSlotLoader::kBufs; ++b) {   // b: the ready ones into slots, CLOCK for the victim
            if (L.state[b] != MtpSlotLoader::kReady) continue;
            const int e = L.exp_of[b];
            if (e < 0 || e >= ne_) { L.state[b] = MtpSlotLoader::kFree; continue; }
            pending_[(size_t) e] = false;
            if (L.bad[b] || h_slot_[e] >= 0) { L.state[b] = MtpSlotLoader::kFree; continue; }
            int slot = -1;
            while (slot < 0) {
                const int s = clock_hand_;
                clock_hand_ = (s + 1) % slots_n_;
                if (ref_h_[s] != 0) ref_h_[s] = 0;
                else slot = s;
            }
            if (cudaMemcpyAsync(experts_ + (size_t) slot * blob, L.buf[b], blob, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
                L.state[b] = MtpSlotLoader::kFree;
                continue;
            }
            const int old = expert_of_[(size_t) slot];
            if (old >= 0) h_slot_[old] = -1;
            h_slot_[e] = slot;
            expert_of_[(size_t) slot] = e;
            ref_h_[slot] = 1;   // a fresh install gets one pass of the hand: it was just missed at rank 0-1, so it is wanted
            L.state[b] = MtpSlotLoader::kCopying;
            ++slot_loads_;
            installed = true;
        }
        if (installed && cudaMemcpyAsync(d_slot_, h_slot_, ne_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess)
            std::fprintf(stderr, "strata mtp slots: the slot map copy failed\n");
#if !defined(STRATA_GPU_METAL)
        if (installed && la_mtp_on_ && strata::kernels::la_mtp_res_row() != nullptr)   // the learner's copy of the map (its batch reads it, after this stream's work)
            cudaMemcpyAsync(strata::kernels::la_mtp_res_row(), d_slot_, ne_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
#endif
        L.cv.notify_all();   // frees above wake the loader
    }
    // d: the rank 0-1 misses the kernel wrote since the last round (the stream is idle: nothing writes them now)
    const unsigned int n_want = *(volatile unsigned int*) want_n_h_;
    const unsigned int lim = std::min(n_want, 4096u);
    if (lim > want_read_) {
        std::lock_guard<std::mutex> lk(L.mu);
        for (unsigned int i = want_read_; i < lim; ++i) {
            const int e = want_h_[i];
            if (e < 0 || e >= ne_ || h_slot_[e] >= 0 || pending_[(size_t) e]) continue;
            pending_[(size_t) e] = true;
            L.req.push_back(e);
        }
        L.cv.notify_all();
    }
    *(volatile unsigned int*) want_n_h_ = 0;
    want_read_ = 0;
    ++slot_rounds_;
    if (slot_rounds_ % 512 == 0) print_slot_stats(st_h_, slot_rounds_, slot_loads_, (int) k_);
#endif
}

// STRATA_MTP_ZC: slot_service's share in the zero-copy mode (the stream is idle).  The rank 0-1 misses the kernel wrote are installed from the
// pinned RAM copy, at most zc_installs_ per round, CLOCK for the victim.  Each copy is queued on cs_ before the next round's graph; the victim's
// pointer goes to RAM in the same update, so no group points at a slot while it is overwritten.
void MtpDrafter::slot_service_zc() {
#if !defined(_WIN32) && !defined(STRATA_GPU_METAL)
    const size_t blob = blob_;
    const unsigned int n_want = *(volatile unsigned int*) want_n_h_;
    const unsigned int lim = std::min(n_want, 4096u);
    std::vector<uint8_t> seen((size_t) ne_, 0);
    int installs = 0;
    for (unsigned int i = want_read_; i < lim && installs < zc_installs_; ++i) {
        const int e = want_h_[i];
        if (e < 0 || e >= ne_ || h_slot_[e] >= 0 || seen[(size_t) e]) continue;
        seen[(size_t) e] = 1;
        int slot = -1;
        while (slot < 0) {
            const int s = clock_hand_;
            clock_hand_ = (s + 1) % slots_n_;
            if (ref_h_[s] != 0) ref_h_[s] = 0;
            else slot = s;
        }
        if (cudaMemcpyAsync(experts_ + (size_t) slot * blob, zc_h_ + (size_t) e * blob, blob, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            (void) cudaGetLastError();
            continue;
        }
        const int old = expert_of_[(size_t) slot];
        if (old >= 0) {
            h_slot_[old] = -1;
            h_ptr_[old] = (unsigned long long) (zc_d_ + (size_t) old * blob);
        }
        h_slot_[e] = slot;
        h_ptr_[e] = (unsigned long long) (experts_ + (size_t) slot * blob);
        expert_of_[(size_t) slot] = e;
        ref_h_[slot] = 1;   // a fresh install gets one pass of the hand, as in the loader mode
        ++slot_loads_;
        ++installs;
    }
    if (installs > 0) {
        if (cudaMemcpyAsync(d_slot_, h_slot_, ne_ * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(d_ptr_, h_ptr_, ne_ * sizeof(unsigned long long), cudaMemcpyHostToDevice, cs_) != cudaSuccess)
            std::fprintf(stderr, "strata mtp slots: the slot map copy failed\n");
#if !defined(STRATA_GPU_METAL)
        if (la_mtp_on_ && strata::kernels::la_mtp_res_row() != nullptr)   // the learner's copy of the map (as in the loader mode)
            cudaMemcpyAsync(strata::kernels::la_mtp_res_row(), d_slot_, ne_ * sizeof(int32_t), cudaMemcpyDeviceToDevice, cs_);
#endif
    }
    *(volatile unsigned int*) want_n_h_ = 0;
    want_read_ = 0;
    ++slot_rounds_;
    if (slot_rounds_ % 512 == 0) print_slot_stats(st_h_, slot_rounds_, slot_loads_, (int) k_);
#endif
}

void MtpDrafter::slot_stop() {
#if !defined(_WIN32) && !defined(STRATA_GPU_METAL)
    if (slots_n_ > 0 && st_h_ != nullptr) print_slot_stats(st_h_, slot_rounds_, slot_loads_, (int) k_);
    if (slot_ld_ == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(slot_ld_->mu);
        slot_ld_->stop = true;
    }
    slot_ld_->cv.notify_all();
    if (slot_ld_->th.joinable()) slot_ld_->th.join();
    if (slot_ld_->fd >= 0) ::close(slot_ld_->fd);
    for (uint8_t* p : slot_ld_->buf) if (p) cudaFreeHost(p);
    delete slot_ld_;
    slot_ld_ = nullptr;
#endif
}

// STRATA_MTP_LA: the switch.  On needs the slots and the learner (la_mtp_alloc), and round graphs not yet captured (their label is in them).
bool MtpDrafter::set_la_mtp(bool on) {
#if defined(_WIN32) || defined(STRATA_GPU_METAL)
    return !on;   // no slot loader here
#else
    if (!on) {
        la_mtp_on_ = false;
        if (slot_ld_ != nullptr) {
            std::lock_guard<std::mutex> lk(slot_ld_->mu);
            slot_ld_->pred_h = nullptr;
        }
        return true;
    }
    // the look-ahead's instance and record are the drafter's own (experts, top-k), allocated by la_mtp_alloc(experts(), top_k()): refuse a mismatch
    if (!strata::kernels::la_mtp_shape_is(ne_, k_)) {
        std::fprintf(stderr, "strata mtp: the look-ahead learner (STRATA_MTP_LA) is refused: it was not allocated for the drafter's %lld experts, top %lld\n",
                     (long long) ne_, (long long) k_);
        return false;
    }
    if (zc_on_) { std::fprintf(stderr, "strata mtp: the look-ahead learner needs the loader thread: STRATA_MTP_ZC has none\n"); return false; }
    if (slots_n_ <= 0 || slot_ld_ == nullptr || !strata::kernels::la_mtp_active()) return false;
    for (cudaGraphExec_t e : round_exec_) if (e != nullptr) return false;
    for (cudaGraphExec_t e : round_exec_c_) if (e != nullptr) return false;
    const OnDevice on_device(device_);
    la_mtp_on_ = true;
    {
        std::lock_guard<std::mutex> lk(slot_ld_->mu);
        slot_ld_->pred_h = strata::kernels::la_mtp_pred_host();
        slot_ld_->loads = la_loads();
    }
    if (strata::kernels::la_mtp_res_row() != nullptr)
        cudaMemcpy(strata::kernels::la_mtp_res_row(), d_slot_, ne_ * sizeof(int32_t), cudaMemcpyDeviceToDevice);
    return true;
#endif
}

int MtpDrafter::la_loads() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_MTP_LA_LOADS");
        return e != nullptr ? std::max(0, std::min(16, std::atoi(e))) : 4;
    }();
    return v;
}

// STRATA_MTP_LA: a round's entry, after its slot service and before its graph: the previous round's batch when this stream is idle (its label
// is written and its copies are done), then this round's source row.  The round's label follows in its graph.
bool MtpDrafter::la_mtp_entry(int a, std::string& err) {
#if defined(_WIN32) || defined(STRATA_GPU_METAL)
    (void) a;
    (void) err;
    return true;
#else
    if (!la_mtp_on_) return true;
    try {
        if (la_label_ready_ && cudaStreamQuery(cs_) == cudaSuccess) {
            strata::kernels::la_mtp_batch();
            la_label_ready_ = false;
        }
        strata::kernels::la_mtp_take_source(a, cs_);
    } catch (const std::exception& e) {
        err = std::string("mtp look-ahead learner: ") + e.what();
        return false;
    }
    la_label_ready_ = true;
    return true;
#endif
}

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "bf16") return (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}
const void* MtpDrafter::wq(const char* name, int& type) const {
    if (dense4_ != nullptr)
        for (const auto& e : q4_off_)
            if (e.first == name) { type = GGML_Q4_0; return dense4_ + e.second; }
    type = GGML_Q8_0;
    return q8(name);
}

// --mtp-q4: every Q8_0 tensor of dense.bin as Q4_0 (ggml's reference quantizer), in one device buffer
bool MtpDrafter::make_q4_dense(const std::vector<uint8_t>& blob, std::string& err) {
#ifdef STRATA_NATIVE_EXPERTS
    uint64_t total = 0;
    std::vector<std::pair<const Tensor*, uint64_t>> plan;
    for (const auto& t : tensors_) {
        if (t.kind != "q8_0" || t.cols % 32 != 0) continue;
        plan.push_back({&t, total});
        total += ((uint64_t) t.rows * (uint64_t) (t.cols / 32) * 18 + 255) & ~255ull;
    }
    std::vector<uint8_t> host((size_t) total);
    std::vector<float> row;
    const auto* q8t = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (const auto& [t, off] : plan) {
        row.resize((size_t) t->cols);
        const uint64_t in_row = (uint64_t) (t->cols / 32) * 34, out_row = (uint64_t) (t->cols / 32) * 18;
        for (int64_t r = 0; r < t->rows; ++r) {
            q8t->to_float(blob.data() + t->off + (uint64_t) r * in_row, row.data(), t->cols);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), host.data() + off + (uint64_t) r * out_row, 0, 1, t->cols,
                                nullptr);
        }
        q4_off_.push_back({t->name, off});
    }
    if (cudaMalloc((void**) &dense4_, (size_t) total) != cudaSuccess) { err = "mtp: the Q4_0 projections do not fit"; return false; }
    cudaMemcpy(dense4_, host.data(), (size_t) total, cudaMemcpyHostToDevice);
    vram_ += total;
    std::fprintf(stderr, "strata mtp: --mtp-q4: %zu projections as Q4_0 (%.1f MiB)\n", plan.size(), (double) total / 1048576.0);
    return true;
#else
    (void) blob;
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

// --mtp-q4: the draft head's subset rows as Q4_0 (dequantized from the main head's format)
bool MtpDrafter::make_q4_head(std::string& err) {
#ifdef STRATA_NATIVE_EXPERTS
    const int64_t N = g_->n_embd;
    const auto* tt = ggml_get_type_traits((ggml_type) head_->type());
    if (tt == nullptr || tt->to_float == nullptr || N % 32 != 0) { err = "mtp: --mtp-q4 cannot read the head's format"; return false; }
    const size_t in_row = head_->row_bytes(), out_row = (size_t) (N / 32) * 18;
    std::vector<uint8_t> src((size_t) n_dvocab_ * in_row), dst((size_t) n_dvocab_ * out_row);
    if (cudaMemcpy(src.data(), dhead_, src.size(), cudaMemcpyDeviceToHost) != cudaSuccess) { err = "mtp: reading the draft head"; return false; }
    std::vector<float> row((size_t) N);
    for (int64_t r = 0; r < n_dvocab_; ++r) {
        tt->to_float(src.data() + (size_t) r * in_row, row.data(), N);
        ggml_quantize_chunk(GGML_TYPE_Q4_0, row.data(), dst.data() + (size_t) r * out_row, 0, 1, N, nullptr);
    }
    // the Q4_0 rows replace the subset in place (they are smaller)
    if (cudaMemcpy(dhead_, dst.data(), dst.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "mtp: writing the draft head"; return false; }
    dhead_type_ = GGML_Q4_0;
    std::fprintf(stderr, "strata mtp: --mtp-q4: draft head over %lld tokens as Q4_0 (%.1f MiB read per step, was %.1f)\n",
                 (long long) n_dvocab_, (double) dst.size() / 1048576.0, (double) src.size() / 1048576.0);
    return true;
#else
    err = "mtp: --mtp-q4 needs a build with native experts (ggml)";
    return false;
#endif
}

bool MtpDrafter::load(const std::string& rt_dir, const ModelGeometry& g, SessionState& ss, int max_t, std::string& err,
                      int64_t window, const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) window; (void) shared;
    g_ = &g;
    ss_ = &ss;
    max_t_ = max_t;
    return strata::metal_engine::mtp_load(rt_dir, max_t, err);
#endif
    cudaGetDevice(&device_);   // a layer split's last stage on another GPU: the drafter lives there
    g_ = &g;
    ss_ = &ss;
    if (ple_ss_ == nullptr) ple_ss_ = &ss;
    max_t_ = max_t;
    rt_dir_ = rt_dir;
    window_arg_ = window;   // unpark() replays this load with the same window
    if (max_t < 1 || max_t > strata::kernels::kVerifyMaxT) { err = "mtp: max_t out of range"; return false; }
    // the drafter's routed experts: their count and blob size come from its dir, the width and FFN width from the target (g)
    ExpertIndex ix;
    if (!read_expert_index(rt_dir, g, ix, err)) return false;
    ne_ = ix.ne;
    blob_ = ix.blob;
    k_ = ix.k > 0 ? ix.k : ss.k;   // a native dir without top_k keeps the session's k (as before; its slots refuse below)
    k_recorded_ = ix.k > 0;
    if (ix.native >= 0) {
        // a native blob (experts.txt): the trunk's own grouped kernel runs it (native_expert_grouped, as verify.cpp's grouped()),
        // when that kernel takes these types at this width; the blob's size must be the layout's.  Refused before any allocation.
        if (!strata::kernels::native_expert_supported(ix.native, ix.native_d, g.n_embd, g.n_ff)) {
            err = "mtp: the drafter's experts are ggml types " + std::to_string(ix.native) + "/" + std::to_string(ix.native_d) +
                  " (native blobs in " + rt_dir + "/experts.bin): the trunk's grouped kernel does not take that pair at this width";
            return false;
        }
        native_L_ = strata::kernels::native_expert_layout(ix.native, ix.native_d, g.n_embd, g.n_ff);
        if (native_L_.bytes != blob_) {
            err = "mtp: experts.txt blob_bytes " + std::to_string(blob_) + " is not the native layout's " + std::to_string(native_L_.bytes);
            return false;
        }
        native_ = true;
    }
    if (shared != nullptr) {
        if (shared->slots_n_ > 0) { err = "mtp: a drafter with STRATA_MTP_SLOTS keeps its own experts; it cannot be shared"; return false; }
        if (shared->device_ != device_ || shared->g_ != &g || shared->dense_ == nullptr ||
            shared->experts_ == nullptr || shared->rt_dir_ != rt_dir) {
            err = "mtp: incompatible shared weights";
            return false;
        }
        dense_ = shared->dense_;
        experts_ = shared->experts_;
        tensors_ = shared->tensors_;
        owns_weights_ = false;
        owns_draft_head_ = false;
    }
    // Loader fix (0.1.15+loaderfix.2): the two reads below are the whole “drafter files” cost; reporting
    // them apart from the rest of the stage is what makes the next regression visible.
    // STRATA_MTP_SLOTS=<n> (opt-in): n drafter experts on the GPU, 32..(its experts - 1), the rest exact from pinned RAM (STRATA_MTP_ZC, on with the
    // slots); unset or 0: all 512 on the GPU.  (A default of 256 was tried on 31 Oct and switched back off for Qwen: speed within the
    // A/B's noise; it is kept for the DeepSeek drafter's port.)  Anything else leaves that path (said once).
    {
        const char* sv = std::getenv("STRATA_MTP_SLOTS");
#if defined(_WIN32) || defined(STRATA_GPU_METAL)
        if (sv != nullptr && std::atoi(sv) != 0) std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS ignored: the slots need a POSIX CUDA build\n");
#else
        const bool dflt = false;   // no default: the slots are opt-in (slots_default_'s fallback stays for a future default)
        const int n = sv == nullptr ? 0 : std::atoi(sv);
        if (n == 0) {
        } else if (shared != nullptr) {
            if (!dflt) std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS ignored for a shared drafter\n");
        } else if (n < 32 || n >= ne_) {
            std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS=%s ignored: want 32..%lld (0: all %lld on the GPU)\n", sv, (long long) (ne_ - 1), (long long) ne_);
        } else if (!k_recorded_) {
            if (!dflt) std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS ignored: %s/experts.txt does not record the drafter's top_k (rerun tools/mtp_rt_any.py)\n", rt_dir.c_str());
        } else if (!strata::kernels::native_router_topk_supported((int) ne_, (int) k_)) {
            if (!dflt) std::fprintf(stderr, "strata mtp: STRATA_MTP_SLOTS ignored: the drafter is %lld experts, top %lld (compiled: 512 x 10, 256 x 8)\n", (long long) ne_, (long long) k_);
        } else {
            slots_n_ = n;
            slots_default_ = dflt;
        }
#endif
    }
    const auto t_files = std::chrono::steady_clock::now();
    // ---- the index and the dense weights
    if (shared == nullptr) {
        std::ifstream idx(rt_dir + "/dense.txt");
        if (!idx) { err = "mtp: cannot open " + rt_dir + "/dense.txt (run tools/mtp_rt.py)"; return false; }
        std::string line;
        while (std::getline(idx, line)) {
            if (line.empty()) continue;
            std::istringstream is(line);
            Tensor t;
            is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
            if (!is) { err = "mtp: malformed dense.txt line: " + line; return false; }
            tensors_.push_back(t);
        }
        std::vector<uint8_t> blob;
        if (!read_file(rt_dir + "/dense.bin", blob)) { err = "mtp: cannot read dense.bin"; return false; }
        const cudaError_t alloc = cudaMalloc((void**) &dense_, blob.size());
        if (alloc != cudaSuccess) {
            size_t free_bytes = 0, total_bytes = 0;
            const cudaError_t info = cudaMemGetInfo(&free_bytes, &total_bytes);
            err = "mtp: dense weights allocation failed (" + std::string(cudaGetErrorString(alloc)) +
                  "), requested " + std::to_string(blob.size() >> 20) + " MiB, CUDA0 free " +
                  (info == cudaSuccess ? std::to_string(free_bytes >> 20) + " MiB" : "unknown");
            return false;
        }
        cudaMemcpy(dense_, blob.data(), blob.size(), cudaMemcpyHostToDevice);
        vram_ += blob.size();
        if (q4_ && !make_q4_dense(blob, err)) return false;
    }
    // ---- the 512 routed experts, one blob each (STRATA_MTP_SLOTS: n slots instead, slots_load)
    // (the default's slots fall back to all 512 here when their RAM copy cannot be made: slots_load leaves slots_n_ at 0)
    if (shared == nullptr && slots_n_ > 0 && !slots_load(rt_dir, err)) return false;
    if (shared == nullptr && slots_n_ == 0) {
        const uint64_t bytes = (uint64_t) ne_ * blob_;
        // Loader fix (0.1.15+loaderfix.2): each 64 MiB read below reached the disk as ~16k 4095-byte reads under
        // MSVC's `basic_filebuf::xsgetn`, which is what made 675 MiB of drafter experts take minutes.
        FILE* f = std::fopen((rt_dir + "/experts.bin").c_str(), "rb");
        if (f == nullptr) { err = "mtp: cannot open experts.bin"; return false; }
        struct Closer {
            FILE* f;
            ~Closer() { if (f != nullptr) std::fclose(f); }
        } closer{f};
        if (cudaMalloc((void**) &experts_, bytes) != cudaSuccess) { err = "mtp: the drafter's experts do not fit in VRAM"; return false; }
#if !defined(_WIN32)
        strata::platform::advise_willneed(fileno(f), 0, bytes);
#endif
        std::vector<uint8_t> chunk(64u << 20);
        // park_pin_ (park() kept a pinned copy): the loop below is skipped and the copy goes up in one transfer
        for (uint64_t off = 0; off < bytes && host_experts_ == nullptr;) {
            const uint64_t n = std::min<uint64_t>(chunk.size(), bytes - off);
            if (std::fread(chunk.data(), 1, (size_t) n, f) != (size_t) n) { err = "mtp: experts.bin is truncated"; return false; }
            cudaMemcpy(experts_ + off, chunk.data(), n, cudaMemcpyHostToDevice);
            off += n;
        }
        if (host_experts_ != nullptr) cudaMemcpy(experts_, host_experts_, bytes, cudaMemcpyHostToDevice);
        vram_ += bytes;
    }
    // (the tally's arrays are the drafter's experts by its k ranks: only the compiled route shapes, native_router_topk_supported)
    if (g_tally.path != nullptr && strata::kernels::native_router_topk_supported((int) ne_, (int) k_) && g_tally.dev == nullptr &&
        cudaMalloc((void**) &g_tally.dev, (11 * (size_t) ne_ + 1) * sizeof(float)) == cudaSuccess) {
        g_tally.ne = ne_;
        g_tally.k = (int) k_;
        cudaMemset(g_tally.dev, 0, (11 * (size_t) ne_ + 1) * sizeof(float));
        if (cudaMalloc((void**) &g_tally.seq_ids, (size_t) MtpTally::kSeqCap * (size_t) k_ * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc((void**) &g_tally.seq_w, (size_t) MtpTally::kSeqCap * (size_t) k_ * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &g_tally.seq_n, sizeof(unsigned int)) != cudaSuccess) {
            g_tally.seq_n = nullptr;
            std::fprintf(stderr, "strata: STRATA_MTP_TALLY: no room for the ordered trace; totals only\n");
        } else {
            cudaMemset(g_tally.seq_n, 0, sizeof(unsigned int));
        }
        std::fprintf(stderr, "strata: STRATA_MTP_TALLY=%s (measurement: the drafter's router weight per rank and expert)\n", g_tally.path);
    }
    const char* required[] = {"fc_embedding.weight", "fc_hidden.weight", "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                              "self_attn.v_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.gate_proj.weight",
                              "mlp.shared_expert.up_proj.weight", "mlp.shared_expert.down_proj.weight"};
    for (const char* n : required) if (!q8(n)) { err = std::string("mtp: ") + n + " is missing (q8_0)"; return false; }

    // ---- the layer's own K/V (dense attention: no indexer state is read)
    const strata::kernels::QsaShapes s = shapes_of(g);
    const int64_t max_cells = ss.qsa_states[ss.qsa_primary()].max_cells;
    // KV streaming: the drafter only reads its last `window` cells, so with streaming on its K/V is a ring of the
    // window (plus the cells a round writes ahead of its queries) over a host copy, refilled on a resume. The host copy
    // is pinned after the expert arena has pinned what it could: if it does not fit, the K/V stays whole in VRAM.
    int64_t ring = (window > 0 && window < max_cells) ? window + 4 * (int64_t) max_t + 64 : 0;
    // K8V4 never applies to the drafter: its own attention paths (below, and verify.cpp) handle whole formats
    // only, whatever ring shape it takes (0, a window, or the -1 fully-resident fallback).
    const bool kv_hybrid_was = qsa_kv_hybrid();
    const bool kv_int8_was = qsa_kv_int8();
    qsa_set_kv_hybrid(false);
    if (kv_hybrid_was) qsa_set_kv_int8(true);   // the drafter under --kv k8v4: plain INT8
    // STRATA_MTP_KV_FP16=1 (opt-in, a test of solid.cpp's rule "quantise the large consumer whose output is checked, leave the small
    // one whose worth is its agreement with the target": the drafter's one layer keeps FP16 K/V beside an INT8 main K/V)
    static const bool draft_fp16 = [] { const char* e = std::getenv("STRATA_MTP_KV_FP16"); return e != nullptr && e[0] == '1'; }();
    if (draft_fp16 && kv_int8_was) qsa_set_kv_int8(false);
    uint64_t sb = qsa_state_bytes(g, max_cells, false, ring);
    if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
    if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) {
        if (st_.kv_mode == 0) { err = "mtp: state init failed"; return false; }
        std::fprintf(stderr, "strata mtp: no pinned RAM left for the draft layer's K/V copy; keeping it in VRAM\n");
        cudaGetLastError();
        cudaFree(state_arena_);
        st_ = QsaState{};
        ring = -1;   // fully resident
        sb = qsa_state_bytes(g, max_cells, false, ring);
        if (cudaMalloc(&state_arena_, sb) != cudaSuccess) { err = "mtp: the K/V state does not fit"; return false; }
        if (qsa_state_init(g, max_cells, state_arena_, st_, &ss.qsa_states[ss.qsa_primary()], ring) == 0) { err = "mtp: state init failed"; return false; }
    }
    qsa_set_kv_int8(kv_int8_was);
    qsa_set_kv_hybrid(kv_hybrid_was);
    qsa_state_zero(st_, g, nullptr);
    cudaDeviceSynchronize();
    vram_ += sb;

    // ---- buffers
    window_ = (window > 0 && window < max_cells) ? window : 0;
    cap_ = (((window_ > 0 ? window_ : max_cells) + 63) / 64) * 64;
    attn_scratch_floats_ = (int64_t) strata::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    // ---- the sparse indexer (mtp.hpp). The drafter's layer is a QSA layer like the trunk's: when its dense.txt carries the
    // indexer's weights (tools/mtp_rt_any.py) it scores its cells with the trunk's indexer and attends over the top-k
    // selection, as the trunk does. The shapes come from the model's geometry (qsa_shapes) and the tensors' own rows/cols.
    max_blocks_ = max_cells / s.idx_block + 2;   // qsa.hpp: the pooled-key rows the block score kernel is given
    {
        auto tensor_of = [this](const char* name) -> const Tensor* {
            for (const auto& t : tensors_) if (t.name == name) return &t;
            return nullptr;
        };
        const int64_t ID = g.idx_key_dim, IQ = g.idx_q_heads;
        const Tensor *ik = tensor_of("self_attn.indexer.k_proj.weight"), *iq = tensor_of("self_attn.indexer.q_proj.weight"),
                     *ikn = tensor_of("self_attn.indexer.k_norm.weight"), *iqn = tensor_of("self_attn.indexer.q_norm.weight");
        const bool have = ik && iq && ikn && iqn;
        if (have && !(ik->kind == "bf16" && iq->kind == "bf16" && ikn->kind == "f32" && iqn->kind == "f32" &&
                      ik->rows == ID && ik->cols == g.n_embd && iq->rows == IQ * ID && iq->cols == g.n_embd &&
                      ikn->cols == ID && iqn->cols == ID)) {
            err = "mtp: " + rt_dir + " has self_attn.indexer.* with shapes the model's indexer does not have (re-run tools/mtp_rt_any.py)";
            return false;
        }
        // window > 0: the drafter's K/V is a ring of its window with no pooled keys (kv_plan), so it attends densely over it.
        // The kernels must also build for this indexer shape, and the query's rotation positions are the drafter's NH per-head
        // position rows, one of which each indexer head reads.
        const bool built = strata::kernels::native_qsa_indexer_enabled() &&
                           strata::kernels::native_qsa_indexer_shape_supported(ID, s.idx_block, s.n_rot) &&
                           strata::kernels::qsa_select_shape_supported(ID, IQ, s.idx_block) &&
                           strata::kernels::native_qsa_score_shape_supported(ID, IQ, s.idx_block) && IQ <= g.n_head;
        indexer_ = have && window_ == 0 && built;
        if (shared == nullptr && !have && g.has_indexer())
            std::fprintf(stderr, "strata mtp: drafter attention dense: this rt dir has no indexer weights; re-run tools/mtp_rt_any.py\n");
        if (shared == nullptr && !indexer_ && have && window_ == 0)
            std::fprintf(stderr, "strata mtp: drafter attention dense: the indexer kernels do not build this shape, the native indexer is off, or the drafter's heads exceed the model's\n");
    }
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) k_;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t R2 = 2 * T;   // step/pos rows: T catch-up rows + up to T-2 chain steps
    isolate_ = mtp_debug_isolate();   // STRATA_MTP_ISOLATE=1: the window's own rows in the arena (carve below)
    bool ok = mapped(T * 4 + 64, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(R2 * 4 * 4 + 64, (void**) &h_step_, (void**) &m_step_) &&
              mapped(R2 * NH * 4 + 64, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped(64, (void**) &h_row_, (void**) &m_row_) &&
              mapped(T * 4 + 64, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 64, (void**) &h_prob_, (void**) &m_prob_) &&
              (!force_on_ || mapped(64, (void**) &h_force_, (void**) &m_force_));
    if (!ok) { err = "mtp: mapped staging failed"; return false; }
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(R2 * 4); pos_ = b.take<int32_t>(R2 * NH); row_ = b.take<int32_t>(4);
        ident_ = b.take<int32_t>(T * (uint64_t) cap_);
        Rin_ = b.take<float>(T * HC * N); R_ = b.take<float>(T * HC * N);
        if (isolate_) win_priv_ = b.take<float>(T * HC * N);   // STRATA_MTP_ISOLATE=1: the drafter's window rows (T = max_t)
        emb_ = b.take<float>(T * N); en_ = b.take<float>(T * N); e2_ = b.take<float>(T * N);
        hn_ = b.take<float>(T * HC * N); h2_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); bo_ = b.take<float>(T * N);
        xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(strata::kernels::native_q8_1_bytes((int) std::max(NH * HD, N), 8));   // the N-wide inputs and the NH*HD attention output
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>((uint64_t) attn_scratch_floats_);   // the full layer runs one row at a time
        logits_ = b.take<float>(T * (uint64_t) ne_); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        // hit_xq_ (the routed experts' activations) and hit_scratch_: q8_1 blocks and the native kernel's scratch for a native
        // blob, the Q2_0 pack's Q8_0 blocks and the grouped s2 scratch otherwise (the Q2_0 sizes are unchanged)
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); y_ = b.take<float>(T * N);
        sample_ = b.take<float>(T * N);
        {
            const strata::kernels::GrShapes gsh{g.n_embd, g.hc, g.hc_lr};
            uint8_t* gr_mem = b.take<uint8_t>(strata::kernels::gr_workspace_bytes(gsh));
            if (gr_mem != nullptr) strata::kernels::gr_workspace_init(gsh, gr_mem, own_gr_);
        }
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        grp_ptr_ = b.take<unsigned long long>(T * K); grp_start_ = b.take<int32_t>(T * K + 1);
        grp_counts_ = b.take<int32_t>(4);
        hit_xq_ = b.take<uint8_t>(native_ ? T * (N / 32) * 36 : T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        hit_scratch_ = b.take<uint8_t>(native_
            ? strata::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)
            : strata::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff));
        sh_scratch_ = (float*) b.take<uint8_t>(strata::kernels::shared_expert_scratch_bytes(g.n_ff));
        x_bf16_ = b.take<uint16_t>(N);
        out_ids_ = b.take<int32_t>(T + 4);
        probs_ = b.take<float>(T + 4);
        arg_scratch_ = b.take<uint8_t>(strata::kernels::argmax_rows_scratch_bytes((int) T));
        top_scratch_ = b.take<uint8_t>(strata::kernels::row_top_prob_scratch_bytes((int) T));
        dummy_inj_ = b.take<float>(HC);
        if (indexer_) {   // the sparse indexer's buffers (the draft row needs one row of each)
            idx_raw_ = b.take<float>(T * (uint64_t) g.idx_key_dim);
            qidx_ = b.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);
            iscores_ = b.take<float>((uint64_t) max_blocks_);
            sel_ = b.take<int32_t>((uint64_t) cap_);
            idx_snap_ = b.take<float>((T + 1) * (uint64_t) (s.idx_block - 1) * g.idx_key_dim);   // one tail per snapshot row
        }
    };
    Bump count;
    carve(count);
    if (cudaMalloc(&arena_, count.used) != cudaSuccess) { err = "mtp: buffers do not fit"; return false; }
    cudaMemset(arena_, 0, count.used);
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    vram_ += count.used;
    {
        std::vector<int32_t> id((size_t) (T * (uint64_t) cap_));
        for (uint64_t t = 0; t < T; ++t)
            for (int64_t i = 0; i < cap_; ++i) id[(size_t) (t * (uint64_t) cap_ + (uint64_t) i)] = (int32_t) i;
        cudaMemcpy(ident_, id.data(), id.size() * 4, cudaMemcpyHostToDevice);
    }
    // --pipeline-windows 2 (the forcing graphs): the chain shares its card with stage 1's windows and the next launch
    // on stage 0 waits for it, so its stream gets the highest priority there (STRATA_MTP_PRIORITY=0: the default)
    bool prio = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)   // (HIP, Metal: the default priority)
    static const bool hi_prio = [] { const char* v = std::getenv("STRATA_MTP_PRIORITY"); return v == nullptr || std::atoi(v) != 0; }();
    int prio_lo = 0, prio_hi = 0;
    if (force_on_ && hi_prio && cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi) == cudaSuccess)
        prio = cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, prio_hi) == cudaSuccess;
    cudaGetLastError();
#endif
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // engine-latency, STRATA_MTP_HIP_PRIO (default on gfx1200/gfx1201, =1 elsewhere opt-in, =0 off): the draft stream at the
    // highest priority.  ROCm hands out hardware queues per priority (GPU_MAX_HW_QUEUES per level), so the drafter gets a
    // queue of its own: its round no longer waits behind the commit graph that the verifier's stream launched just before
    // it (the commit is only needed by the next window, and now runs beside the draft).  R9700, UD-Q4_K_XL: draft wall
    // 5.8 -> 3.5 ms a window (notes-latency.md).
    {
        static const bool hip_prio = [] {
            if (const char* v = std::getenv("STRATA_MTP_HIP_PRIO"); v != nullptr && *v != 0) return std::atoi(v) != 0;
            int dev = 0;
            cudaDeviceProp prop{};
            return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                   strata::kernels::gfx_arch_is_gfx12(prop.gcnArchName);
        }();
        int lo = 0, hi = 0;
        if (hip_prio && hipDeviceGetStreamPriorityRange(&lo, &hi) == hipSuccess)
            prio = hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, hi) == hipSuccess;
        (void) cudaGetLastError();
    }
#endif
    if (!prio && cudaStreamCreateWithFlags(&cs_, cudaStreamNonBlocking) != cudaSuccess) { err = "mtp: stream"; return false; }
#if !defined(STRATA_USE_HIP)
    if (cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&sh_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: streams";
        return false;
    }
#else
    // HIP keeps the shared expert on cs_, so nothing uses this branch stream, and #1240 stopped creating it and its two
    // events (an R9700 lost prompt speed with them after the first request).  On gfx103x the stream's existence alone
    // makes prompts read faster: RX 6800, Windows, STRATA_HIP_PROMPT_F16=1, a 7.9K-token prompt at 798-808 tok/s
    // with it and 584-596 without, all of it in the prompt path's "wait copy" phase (3,081 -> 75 ms); the two events
    // change nothing.  So gfx103x creates the stream and no other HIP card does.  STRATA_MTP_SIDE_STREAM=1 / =0 forces
    // either.
    {
        int dev = 0;
        cudaDeviceProp prop{};
        bool on = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                  std::strncmp(prop.gcnArchName, "gfx103", 6) == 0;
        if (const char* v = std::getenv("STRATA_MTP_SIDE_STREAM"); v != nullptr && *v != 0) on = std::atoi(v) != 0;
        if (on && cudaStreamCreateWithFlags(&side_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "mtp: streams";
            return false;
        }
    }
#endif
    const double files_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_files).count();
    if (shared != nullptr) {
        std::fprintf(stderr, "strata mtp: shared draft weights, %.0f MiB of private state and buffers\n",
                     (double) vram_ / 1048576.0);
    } else {
        std::fprintf(stderr, "strata mtp: draft layer loaded, %.0f MiB of VRAM (experts %.0f, dense %.0f), files read in %.2f s (%.0f MiB/s)\n",
                     (double) vram_ / 1048576.0, (double) ne_ * (double) blob_ / 1048576.0,
                     (double) tensors_.back().off / 1048576.0, files_s,
                     files_s > 0 ? ((double) ne_ * (double) blob_ + (double) tensors_.back().off) /
                                       1048576.0 / files_s : 0.0);
    }
    return true;
}

namespace {
// STRATA_MTP_FULL_HEAD=1 (a diagnostic): draft over the whole vocabulary (the main head itself) instead of
// rt/draft_vocab.bin's subset - the reference head, to measure what the subset costs in acceptance
bool full_head_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_FULL_HEAD"); return v && v[0] == '1'; }();
    return on;
}
}  // namespace

bool MtpDrafter::top2_env() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MTP_TOP2"); return v && v[0] == '1'; }();
    return on;
}

// STRATA_MTP_TOP2=1 (a diagnostic for tree drafts): draft j's runner-up under the draft layer, from the head logits
// the step just wrote (row 0), on the host.  Slow; only for measuring what a second branch would have caught.
void MtpDrafter::record_top2(int j) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    if ((int64_t) lg_host_.size() < nv) lg_host_.resize((size_t) nv);
    if ((int) top2_.size() < max_t_) top2_.assign((size_t) max_t_, -1);
    if (j < 0 || j >= max_t_) return;
    if (cudaMemcpy(lg_host_.data(), head_logits_, (size_t) nv * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        top2_[(size_t) j] = -1;
        return;
    }
    int64_t b1 = -1, b2 = -1;
    for (int64_t i = 0; i < nv; ++i) {
        const float v = lg_host_[(size_t) i];
        if (b1 < 0 || v > lg_host_[(size_t) b1]) { b2 = b1; b1 = i; }
        else if (b2 < 0 || v > lg_host_[(size_t) b2]) b2 = i;
    }
    top2_[(size_t) j] = b2 < 0 ? -1 : dhead_ != nullptr ? dvocab_host_[(size_t) b2] : (int32_t) b2;
}

uint64_t MtpDrafter::bind_bytes(uint64_t head_row_bytes, int64_t n_vocab) const {
    uint64_t bytes = head_logits_ ? 0 : (uint64_t) max_t_ * (uint64_t) n_vocab * sizeof(float);
    if (dhead_ == nullptr && owns_draft_head_ && !full_head_env()) {
        if (FILE* f = std::fopen(vocab_file().c_str(), "rb")) {
            std::fseek(f, 0, SEEK_END);
            const long size = std::ftell(f);
            std::fclose(f);
            if (size >= 4 && size % 4 == 0) bytes += (uint64_t) (size / 4) * head_row_bytes + (uint64_t) size;
        }
    }
    // coupled draft sampling (STRATA_SPEC_COUPLED=1 only): an upper bound - the id -> subset map, the penalty ring,
    // the split scratch (64 lists of 64 entries at most) and the parameters
    if (coupled_draft_env() && cparams_ == nullptr)
        bytes += (uint64_t) n_vocab * 4 + (uint64_t) (kCoupledHistCap + max_t_) * 4 + 64ull * 64ull * 8ull + 4096;
    return bytes;
}

bool MtpDrafter::setup_coupled(std::string& err) {
    const int64_t nv = dhead_ != nullptr ? n_dvocab_ : n_vocab_;
    const size_t scratch = strata::kernels::coupled_draft_scratch_bytes((int) nv);
    if (scratch == 0) {
        std::fprintf(stderr, "strata mtp: STRATA_SPEC_COUPLED: %lld draft logits are too wide for the coupled sampler; "
                             "argmax drafts\n", (long long) nv);
        return true;
    }
    const size_t ring = (size_t) (kCoupledHistCap + max_t_) * sizeof(int32_t);
    if (cudaMalloc((void**) &cparams_, sizeof(strata::kernels::SamplerParams)) != cudaSuccess ||
        cudaMalloc((void**) &cring_, ring) != cudaSuccess || cudaMalloc(&cscratch_, scratch) != cudaSuccess ||
        !mapped(sizeof(strata::kernels::SamplerParams), (void**) &h_cparams_, (void**) &m_cparams_) ||
        !mapped((size_t) kCoupledHistCap * sizeof(int32_t), (void**) &h_chist_, (void**) &m_chist_)) {
        err = "mtp: the coupled draft sampler's buffers do not fit";
        return false;
    }
    if (spec_prob_env() &&
        !mapped((size_t) max_t_ * (size_t) kSpecQStride * sizeof(int32_t), (void**) &h_q_, (void**) &m_q_)) {
        err = "mtp: the draft distributions' buffer does not fit";
        return false;
    }
    cudaMemset(cring_, 0xff, ring);   // -1: no token
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
    vram_ += sizeof(strata::kernels::SamplerParams) + ring + scratch;
    if (dhead_ != nullptr) {   // token id -> subset index (-1: not in the draft head), for the penalties
        std::vector<int32_t> sub((size_t) n_dvocab_), inv((size_t) n_vocab_, -1);
        cudaMemcpy(sub.data(), dvocab_, sub.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < sub.size(); ++i)
            if (sub[i] >= 0 && sub[i] < n_vocab_ && inv[(size_t) sub[i]] < 0) inv[(size_t) sub[i]] = (int32_t) i;
        if (cudaMalloc((void**) &dinv_, inv.size() * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp: the coupled draft sampler's token map does not fit";
            return false;
        }
        cudaMemcpy(dinv_, inv.data(), inv.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        vram_ += inv.size() * sizeof(int32_t);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("mtp: coupled setup: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    coupled_ok_ = true;
    if (spec_prob_env())
        std::fprintf(stderr, "strata mtp: probabilistic draft acceptance on (STRATA_SPEC_PROB): sampled requests draft by "
                             "sampling the draft head's distribution over %lld tokens; the verifier accepts with "
                             "min(1, p/q) and resamples the residual\n", (long long) nv);
    else
        std::fprintf(stderr, "strata mtp: coupled draft sampling on (STRATA_SPEC_COUPLED): sampled requests draft with the "
                             "target's chain and Philox draw over %lld tokens\n", (long long) nv);
    return true;
}

void MtpDrafter::set_draft_sampling(const strata::kernels::SamplerParams& sp) {
    coupled_active_ = coupled_ok_ && !sp.greedy && sp.temperature > 0.0f && sp.temperature >= spec_min_temp();
    if (!coupled_active_) return;
    *h_cparams_ = sp;   // read by the next round graph (after the previous one has synced)
    std::fill(h_chist_, h_chist_ + kCoupledHistCap, -1);
}

void MtpDrafter::set_draft_history(const int32_t* tail, int64_t n_tail, int32_t next) {
    if (!coupled_active_) return;
    const int h = coupled_hist_len(h_cparams_->penalty_last_n, kCoupledHistCap);
    coupled_hist_base(tail, n_tail, next, h, h_chist_ + (kCoupledHistCap - h));
}

namespace {
// #474: what to change when the draft head's token subset does not fit the VRAM left - a smaller subset that setup
// ships (data/draft_vocab_*.bin; their token counts below), and how to pick it.  The start used to stop at "the draft
// head does not fit" with no hint.  Text only, after the failure: nothing changes for a start that fits.
void draft_head_hint(int64_t n_tokens, int64_t row_bytes) {
    size_t free_b = 0, total_b = 0;
    const bool have_free = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
    auto mib = [&](int64_t n) { return (double) (n * row_bytes) / 1048576.0; };
    std::string free_s;
    if (have_free) {
        char b[64];
        std::snprintf(b, sizeof(b), " and %.0f MiB is free", (double) free_b / 1048576.0);
        free_s = b;
    }
    std::fprintf(stderr, "strata mtp: the draft head over %lld tokens needs %.0f MiB of VRAM%s.\n",
                 (long long) n_tokens, mib(n_tokens), free_s.c_str());
    struct Subset { const char* name; int64_t tokens; const char* what; };
    static const Subset smaller[] = {{"cyrillic", 58963, "English, code and the Cyrillic script"},
                                     {"en", 40525, "English and code"}};
    std::string opts;
    for (const Subset& s : smaller)
        if (s.tokens < n_tokens) {
            char b[160];
            std::snprintf(b, sizeof(b), "%s--draft-vocab %s (%s, ~%.0f MiB)", opts.empty() ? "" : " or ", s.name,
                          s.what, mib(s.tokens));
            opts += b;
        }
    if (!opts.empty())
        std::fprintf(stderr, "strata mtp: hint: a smaller draft vocabulary needs less VRAM: %s. Start once with it - "
                             "START-HERE.bat --draft-vocab en (Windows) or ./setup.sh --draft-vocab en - and the model "
                             "keeps it (\"draft_vocab\" in its strata-*.json config); or a smaller --context in "
                             "setup.\n",
                     opts.c_str());
    else
        std::fprintf(stderr, "strata mtp: hint: this is already the smallest shipped draft vocabulary: a smaller "
                             "--context (or closing what else uses the GPU) leaves it room.\n");
}
}  // namespace

bool MtpDrafter::bind(const WeightTable& wt, const NativeHead* head, const float* window_R, std::string& err,
                      const MtpDrafter* shared) {
#if defined(STRATA_GPU_METAL)
    (void) wt; (void) head; (void) window_R; (void) err; (void) shared;
    return true;
#endif
    const OnDevice on_device(device_);
    wt_ = &wt;
    head_ = head;
    trunk_R_ = window_R;
    window_R_ = (isolate_ && win_priv_ != nullptr) ? win_priv_ : window_R;   // STRATA_MTP_ISOLATE: the drafter's own rows
    const WeightRef* wo = wt.find("output.weight");
    if (!wo) { err = "mtp: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;
    if (head == nullptr || !head->loaded()) { err = "mtp: the draft layer needs the native head (--native)"; return false; }
    if (head_logits_ == nullptr &&
        cudaMalloc((void**) &head_logits_, (size_t) max_t_ * (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
        err = "mtp: the draft logits do not fit";
        return false;
    }
    if (shared != nullptr) {
        if (shared->head_ != head || shared->device_ != device_ ||
            shared->n_vocab_ != n_vocab_) {
            err = "mtp: incompatible shared draft head";
            return false;
        }
        dhead_ = shared->dhead_;
        dhead_type_ = shared->dhead_type_;   // the subset's type (the main head's, or Q4_0): -1 failed every --batch-mtp step
        dvocab_ = shared->dvocab_;
        n_dvocab_ = shared->n_dvocab_;
        owns_draft_head_ = false;
    }
    // the draft head's token subset, when tools/draft_vocab.py wrote one
    if (dhead_ == nullptr && shared == nullptr && !full_head_env()) {
        std::vector<uint8_t> raw;
        if (read_file(vocab_file(), raw) && raw.size() >= 4 && raw.size() % 4 == 0) {
            n_dvocab_ = (int64_t) (raw.size() / 4);
            const int64_t row_bytes = (int64_t) head->row_bytes();   // a vocabulary row of the native head
            if (cudaMalloc((void**) &dvocab_, raw.size()) != cudaSuccess ||
                cudaMalloc((void**) &dhead_, (size_t) (n_dvocab_ * row_bytes)) != cudaSuccess) {
                err = "mtp: the draft head does not fit";
                draft_head_hint(n_dvocab_, row_bytes);
                return false;
            }
            cudaMemcpy(dvocab_, raw.data(), raw.size(), cudaMemcpyHostToDevice);
            dvocab_host_.resize((size_t) n_dvocab_);
            std::memcpy(dvocab_host_.data(), raw.data(), raw.size());
            const int head_dev = head->device();
            if (head_dev >= 0 && head_dev != device_) {
                // the main head is on another card (the drafter on the first stage of a layer split, 0.1.44): the rows are
                // gathered where the head is and the subset copied over once
                void* tmp = nullptr;
                int32_t* dv = nullptr;
                bool ok_x = true;
                {
                    const OnDevice on_head(head_dev);
                    ok_x = cudaMalloc((void**) &tmp, (size_t) (n_dvocab_ * row_bytes)) == cudaSuccess &&
                           cudaMalloc((void**) &dv, raw.size()) == cudaSuccess &&
                           cudaMemcpy(dv, raw.data(), raw.size(), cudaMemcpyHostToDevice) == cudaSuccess;
                    if (ok_x) {
                        strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dv, n_dvocab_,
                                                     (uint8_t*) tmp, nullptr);
                        ok_x = cudaDeviceSynchronize() == cudaSuccess;
                    }
                }
                ok_x = ok_x && cudaMemcpy(dhead_, tmp, (size_t) (n_dvocab_ * row_bytes), cudaMemcpyDeviceToDevice) == cudaSuccess;
                {
                    const OnDevice on_head(head_dev);
                    if (tmp) cudaFree(tmp);
                    if (dv) cudaFree(dv);
                }
                if (!ok_x) { err = "mtp: the draft head's rows could not be copied from the head's card"; return false; }
            } else {
                strata::kernels::gather_rows((const uint8_t*) head->weights(), row_bytes, dvocab_, n_dvocab_, dhead_, nullptr);
            }
            cudaDeviceSynchronize();
            vram_ += (uint64_t) (n_dvocab_ * row_bytes) + raw.size();
            std::fprintf(stderr, "strata mtp: draft head over %lld tokens (%.1f MiB)\n", (long long) n_dvocab_,
                         (double) (n_dvocab_ * row_bytes) / 1048576.0);
            dhead_type_ = head->type();
            if (q4_head_ && !make_q4_head(err)) return false;
            if (dhead_type_ == 14 && strata::kernels::native_q6_k_packed_enabled())   // STRATA_Q6_PACKED=1
                strata::kernels::native_q6_k_pack(dhead_, (int) (row_bytes / 210) * 256, (int) n_dvocab_,
                                                  "MTP draft head");
        }
    }
    if (coupled_draft_env() && cparams_ == nullptr && !setup_coupled(err)) return false;
    bound_ = true;   // unpark() replays this bind with the same weights, head and window
    return true;
}

// STRATA_MTP_PROFILE=1 (measurement only): GPU stamps between the draft layer's stages in the round graph and in every
// step graph (each stamp is one more node, so the totals run a little high); the per-stage averages are printed every
// 300 rounds with STRATA_DRAFT_TIMING's line.  Off: no stamp is recorded and nothing changes.
namespace {
constexpr int kMpSlots = 24;
constexpr int kMpGraphs = 17;   // the round graph (0) and the steps 1..16
const char* const kMpNames[kMpSlots] = {"-", "embed+fc_emb", "hnorm+fc_hidden+add", "hc-read attn", "k/v+append",
                                        "q+norm-rope", "attention", "gate+o_proj", "hc-read mlp", "router",
                                        "experts", "shared", "combine+write", "hc-read mixer", "head gemv",
                                        "argmax+prob", "select", "", "", "", "", "", "", ""};
struct MtpProf {
    bool on = false;
    unsigned long long* d = nullptr;
    std::vector<unsigned long long> h;
    int base = -1;   // the graph being captured (-1: none, no stamps)
    double sum[2][kMpSlots] = {};
    int64_t n[2] = {0, 0};
    MtpProf() {
        const char* e = std::getenv("STRATA_MTP_PROFILE");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || d != nullptr) return;
        if (cudaMalloc((void**) &d, (size_t) kMpSlots * kMpGraphs * 8) != cudaSuccess) { on = false; d = nullptr; (void) cudaGetLastError(); return; }
        cudaMemset(d, 0, (size_t) kMpSlots * kMpGraphs * 8);
        h.assign((size_t) kMpSlots * kMpGraphs, 0);
    }
    void stamp(int i, cudaStream_t cs) const {
        if (on && d != nullptr && base >= 0) strata::kernels::gpu_stamp(d, base * kMpSlots + i, cs);
    }
    void collect(int n_steps_run) {   // after the round's sync: the round graph and steps 1..n_steps_run-1
        if (!on || d == nullptr) return;
        cudaMemcpy(h.data(), d, h.size() * 8, cudaMemcpyDeviceToHost);
        for (int gi = 0; gi < n_steps_run && gi < kMpGraphs; ++gi) {
            const unsigned long long* s = h.data() + (size_t) gi * kMpSlots;
            const int k = gi == 0 ? 0 : 1;
            unsigned long long prev = s[0];
            if (prev == 0) continue;
            for (int i = 1; i < kMpSlots; ++i) {
                if (s[i] == 0 || s[i] < prev) continue;
                sum[k][i] += (double) (s[i] - prev);
                prev = s[i];
            }
            ++n[k];
        }
    }
    void report() {
        for (int k = 0; k < 2; ++k) {
            if (n[k] == 0) continue;
            std::string out;
            char b[96];
            double tot = 0;
            for (int i = 1; i < kMpSlots; ++i) {
                if (sum[k][i] <= 0) continue;
                tot += sum[k][i];
                std::snprintf(b, sizeof b, " %s %.3f", kMpNames[i], sum[k][i] / 1e6 / (double) n[k]);
                out += b;
            }
            std::fprintf(stderr, "strata mtp profile (%s, ms per graph over %lld):%s | total %.3f\n", k == 0 ? "round" : "step",
                         (long long) n[k], out.c_str(), tot / 1e6 / (double) n[k]);
            for (double& x : sum[k]) x = 0;
            n[k] = 0;
        }
    }
};
MtpProf g_mp;

// STRATA_VERIFY_NODES=1 also lists the draft graphs' nodes (kernel names on HIP; counts on CUDA)
void mtp_list_nodes(cudaGraph_t graph, const char* what) {
    if (std::getenv("STRATA_VERIFY_NODES") == nullptr || graph == nullptr) return;
#if defined(STRATA_GPU_METAL)
    (void) what;    // Metal has no graph nodes to list
#else
#if defined(STRATA_USE_HIP)
    using NodeT = hipGraphNode_t;
    using NodeTypeT = hipGraphNodeType;
#define MTP_GET_NODES hipGraphGetNodes
#define MTP_NODE_TYPE hipGraphNodeGetType
#else
    using NodeT = cudaGraphNode_t;
    using NodeTypeT = cudaGraphNodeType;
#define MTP_GET_NODES cudaGraphGetNodes
#define MTP_NODE_TYPE cudaGraphNodeGetType
#endif
    size_t nn = 0;
    MTP_GET_NODES(graph, nullptr, &nn);
    std::vector<NodeT> nodes(nn);
    MTP_GET_NODES(graph, nodes.data(), &nn);
    std::vector<std::pair<std::string, int>> kinds;
    for (NodeT nd : nodes) {
        NodeTypeT ty;
        MTP_NODE_TYPE(nd, &ty);
        std::string name = "type" + std::to_string((int) ty);
#if defined(STRATA_USE_HIP)
        if (ty == hipGraphNodeTypeKernel) {
            hipKernelNodeParams kp{};
            if (hipGraphKernelNodeGetParams(nd, &kp) == hipSuccess && kp.func != nullptr) {
                const char* fn = hipKernelNameRefByPtr(kp.func, nullptr);
                if (fn != nullptr) name = fn;
            }
        }
#else
        if (ty == cudaGraphNodeTypeKernel) name = "kernel";
#endif
        bool found = false;
        for (auto& k : kinds)
            if (k.first == name) { ++k.second; found = true; break; }
        if (!found) kinds.push_back({name, 1});
    }
#undef MTP_GET_NODES
#undef MTP_NODE_TYPE
    std::fprintf(stderr, "strata mtp: the %s graph has %zu nodes:", what, nn);
    for (auto& k : kinds) std::fprintf(stderr, "\n %4d x %.110s", k.second, k.first.c_str());
    std::fprintf(stderr, "\n");
#endif
}
}  // namespace

// The layer for T rows.  full = false stops after the K/V append (the prompt only needs the cache).
bool MtpDrafter::record_forward(int T, int step_row0, cudaStream_t cs, std::string& err) {
    // step_row0 >= 0: the full layer on step rows [step_row0, +T); step_row0 < 0: K/V only on rows [-1 - step_row0, +T)
    const bool full = step_row0 >= 0;
    if (full && T != 1) { err = "mtp: the full layer runs one row at a time (its attention scratch is sized for one)"; return false; }
    if (!record_front(T, full ? step_row0 : -1 - step_row0, cs, err)) return false;
    return !full || record_rest(step_row0, cs, err);
}

bool MtpDrafter::record_front(int T, int row0, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    const int64_t N = g.n_embd, HC = g.hc, NH = g.n_head, HD = g.head_dim, NKV = g.n_head_kv;
    const QsaShapes s = shapes_of(g);
    const int32_t* step = step_ + row0 * 4;
    const int32_t* pos = pos_ + row0 * NH;
    // --mtp-q4: each projection's format and weights for this pass (Q8_0 unless the Q4_0 copies exist)
    int wt_fc_embedding, wt_fc_hidden, wt_k_proj, wt_v_proj;
    const void* wp_fc_embedding = wq("fc_embedding.weight", wt_fc_embedding);
    const void* wp_fc_hidden = wq("fc_hidden.weight", wt_fc_hidden);
    const void* wp_k_proj = wq("self_attn.k_proj.weight", wt_k_proj);
    const void* wp_v_proj = wq("self_attn.v_proj.weight", wt_v_proj);
    try {
        // ---- the two input branches
        const WeightRef* we = wt_->find("token_embd.weight");
        if (!we) { err = "mtp: token_embd.weight is missing"; return false; }
        g_mp.stamp(0, cs);
        if (const NativeEmbed* ne = native_embed()) {   // plan v0.3 P6: the GGUF-form table
            ne->gather_dev(tok_, T, emb_, cs);
        } else {
            const auto* codes = (const uint8_t*) we->data;
            const auto* scales = (const float*) (codes + we->codes_bytes);
            const auto* offsets = we->has_offset ? (const float*) (codes + we->codes_bytes + we->scales_bytes) : nullptr;
            embedding_gather_dev(codes, scales, offsets, tok_, T, we->ne0, we->code_bits, we->code_bias, we->group_elems,
                                 (uint64_t) (we->ne0 / (8 / we->code_bits)), (uint64_t) (we->ne0 / we->group_elems), emb_, cs);
        }
        native_qsa_rms_norm_weighted(emb_, f32("pre_fc_norm_embedding.weight"), en_, (int) N, T, EPS, cs);
        native_quantize_q8_1(en_, xq_, (int) N, T, cs);
        native_mmvq(wt_fc_embedding, wp_fc_embedding, xq_, e2_, (int) N, (int) N, T, cs);
        g_mp.stamp(1, cs);
        if (hnorm_stream_)   // --mtp-hnorm stream: one RMS per stream, each scaled by its slice of the weight
            native_qsa_rms_norm_grouped(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) N, (int) HC, (int) (T * HC), EPS, cs);
        else
            native_qsa_rms_norm_weighted(Rin_, f32("pre_fc_norm_hidden.weight"), hn_, (int) (HC * N), T, EPS, cs);
        for (int c0 = 0; c0 < T * HC; c0 += 8) {
            const int nc = (int) std::min<int64_t>(8, T * HC - c0);
            native_quantize_q8_1(hn_ + (size_t) c0 * N, xq_, (int) N, nc, cs);
            native_mmvq(wt_fc_hidden, wp_fc_hidden, xq_, h2_ + (size_t) c0 * N, (int) N, (int) N, nc, cs);
        }
        add_streams_broadcast(h2_, e2_, R_, N, (int) HC, T, cs);
        g_mp.stamp(2, cs);
        // ---- the attention hyper-connection
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("attn_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("attn_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("attn_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("attn_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(3, cs);
        // ---- attention: K/V into the layer's own cache
        native_quantize_q8_1(mixed_, xq_, (int) N, T, cs);
        native_mmvq(wt_k_proj, wp_k_proj, xq_, kcur_, (int) N, (int) (NKV * HD), T, cs);
        native_mmvq(wt_v_proj, wp_v_proj, xq_, vcur_, (int) N, (int) (NKV * HD), T, cs);
        // #783 PR-d (stuchapin909): the T tokens' K norm, K/V rotation and K/V append each run once over all T rows
        // (every row is independent; the rope keeps its per-token positions). STRATA_NO_BATCH_KV_STEP=1 appends per token.
        static const bool no_batch_kv = [] {
            const char* v = std::getenv("STRATA_NO_BATCH_KV_STEP");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        // #783 PR-f (stuchapin909): the per-head RMSNorm and the rope fused (bit-identical to the pair, rope_parity
        // check 6; STRATA_NO_NORM_ROPE=1 keeps the two; off on HIP until its parity check passes). K rows of one token
        // are consecutive in `pos`, tokens are NH apart, so a one-token window is the fusable case.
        const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);
        if (T == 1 && fuse_nr) {
            native_qsa_rms_norm_rope(kcur_, (int) HD, f32("self_attn.k_norm.weight"), kcur_, (int) NKV, (int) HD,
                                     (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            native_qsa_rms_norm_weighted(kcur_, f32("self_attn.k_norm.weight"), kcur_, (int) HD, (int) (T * NKV), EPS, cs);
            for (int t = 0; t < T; ++t) {
                float* kc = kcur_ + t * NKV * HD;
                if (native_rope_enabled()) native_rope_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, rope_scaling(), pos + t * NH, cs);
                else rope_neox_apply(kc, kc, (int) NKV, (int) HD, (int) s.n_rot, st_.cos_tab, st_.sin_tab, pos + t * NH, cs);
            }
        }
        if (st_.kv_rot) {   // rotated K and V (kv_q4.hpp): Q4_0, and INT8 with STRATA_KV_ROT=1
            fwht256_inplace_cuda(kcur_, (int64_t) T * NKV, cs);
            fwht256_inplace_cuda(vcur_, (int64_t) T * NKV, cs);
        }
        // stored in the state's own format (#293 appended rotated INT8 K/V as Q4_0, into pools INT8 never has)
        if (!no_batch_kv && st_.kv_q4)
            kv_append_q4_steps(st_.k_q4, st_.v_q4, st_.page_table, step, 4, T, kcur_, vcur_, s, cs, &st_.host);
        else if (!no_batch_kv && st_.kv_int8)
            kv_append_q8_steps(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step, 4, kcur_, vcur_,
                               (int) (NKV * HD), T, s, cs, &st_.host);
        else
            for (int t = 0; t < T; ++t) {
                if (st_.kv_q4)
                    kv_append_q4_step(st_.k_q4, st_.v_q4, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                      vcur_ + t * NKV * HD, s, cs, &st_.host);
                else if (st_.kv_int8)
                    kv_append_q8_step(st_.k_q, st_.v_q, st_.k_scale, st_.v_scale, st_.page_table, step + t * 4,
                                      kcur_ + t * NKV * HD, vcur_ + t * NKV * HD, s, cs, &st_.host);
                else
                    kv_append_step(st_.k_pool, st_.v_pool, st_.page_table, step + t * 4, kcur_ + t * NKV * HD,
                                   vcur_ + t * NKV * HD, s, cs, &st_.host);
            }
        if (indexer_) {
            // each row's indexer key: the trunk's projection of the same normed input its K is projected from (qsa_layer,
            // step 3), appended for the cell (pooling and rotation fire on a block's completion, as the trunk's append does).
            // pos_base 0: the drafter's cells are its own positions (step[kStepPos] is the cell, pos_ rows are the cell).
            const int64_t ID = g.idx_key_dim;
            const float* gamma = f32("self_attn.indexer.k_norm.weight");
            const uint16_t* wk = bf16("self_attn.indexer.k_proj.weight");
            for (int t = 0; t < T; ++t) bf16_gemv_fp32_mmvf(mixed_ + t * N, wk, idx_raw_ + t * ID, N, ID, cs);
            const QsaIndexerBuffers ib{st_.idx_tail, st_.idx_dead, st_.idx_pooled, st_.idx_block_pos};
            native_qsa_indexer_append_steps(idx_raw_, step + kStepPos, kStepCount, T, 0, gamma, EPS, ib, s, st_.max_cells,
                                            rope_scaling(), cs);
        }
        g_mp.stamp(4, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

void MtpDrafter::norm_rope(float* data, const float* gamma, int rows, int cols, const int32_t* p, cudaStream_t cs) {
    using namespace strata::kernels;
    const QsaShapes s = shapes_of(*g_);
    native_qsa_rms_norm_weighted(data, gamma, data, cols, rows, EPS, cs);
    if (native_rope_enabled()) native_rope_apply(data, data, rows, cols, (int) s.n_rot, rope_scaling(), p, cs);
    else rope_neox_apply(data, data, rows, cols, (int) s.n_rot, st_.cos_tab, st_.sin_tab, p, cs);
}

bool MtpDrafter::record_rest(int step_row, cudaStream_t cs, std::string& err) {
    using namespace strata::kernels;
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = 1;
    const int64_t N = g.n_embd, HC = g.hc, K = k_, NH = g.n_head, HD = g.head_dim;
    const QsaShapes s = shapes_of(g);
    const GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    const int32_t* step = step_ + step_row * 4;
    const int32_t* pos = pos_ + step_row * NH;
    // --mtp-q4: the q and o projections' format and weights (Q8_0 unless the Q4_0 copies exist)
    int wt_q_proj, wt_o_proj;
    const void* wp_q_proj = wq("self_attn.q_proj.weight", wt_q_proj);
    const void* wp_o_proj = wq("self_attn.o_proj.weight", wt_o_proj);
    const bool fuse_nr = native_rope_enabled() && native_norm_rope_usable((int) HD, (int) s.n_rot);   // #783 PR-f
    try {
        // ---- dense attention over every cell
        native_mmvq(wt_q_proj, wp_q_proj, xq_, qfull_, (int) N, (int) (NH * 2 * HD), T, cs);
        // all T tokens' q rows at once (the rows of token t sit at pos[t * NH ..], so row r reads pos[r])
        if (fuse_nr) {
            native_qsa_rms_norm_rope(qfull_, (int) (2 * HD), f32("self_attn.q_norm.weight"), qcur_, (int) (T * NH),
                                     (int) HD, (int) s.n_rot, EPS, rope_scaling(), pos, cs);
        } else {
            if (cudaMemcpy2DAsync(qcur_, (size_t) HD * 4, qfull_, (size_t) HD * 2 * 4, (size_t) HD * 4,
                                  (size_t) (T * NH), cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
                err = "mtp: q split failed";
                return false;
            }
            norm_rope(qcur_, f32("self_attn.q_norm.weight"), (int) (T * NH), (int) HD, pos, cs);
        }
        if (st_.kv_rot) fwht256_inplace_cuda(qcur_, (int64_t) T * NH, cs);
        g_mp.stamp(5, cs);
        const QsaAttnPools pools = qsa_attn_pools(st_);
        if (window_ > 0) window_ids(const_cast<int32_t*>(step), T, (int) window_, ident_, cap_, cs);
        // the cells attention reads: the window's or every cell's identity list, or with the sparse indexer the trunk's top-k
        // selection of the draft row (the trunk's qsa_layer steps 7-8: the indexer query, its block scores, the block top-k).
        // Below the selection width the top-k is every cell in ascending order, which is the identity list: the same cells.
        const int32_t* ids = ident_;
        if (indexer_) {
            const int64_t ID = g.idx_key_dim, IQ = g.idx_q_heads;
            bf16_gemv_fp32_mmvf(mixed_, bf16("self_attn.indexer.q_proj.weight"), qidx_, N, IQ * ID, cs);
            norm_rope(qidx_, f32("self_attn.indexer.q_norm.weight"), (int) IQ, (int) ID, pos, cs);
            qsa_block_scores(st_.idx_pooled, st_.idx_dead, qidx_, step, 1, max_blocks_, s, iscores_, cs);
            qsa_block_topk(iscores_, step, 1, max_blocks_, cap_, s, sel_, cs);
            ids = sel_;
        }
        // STRATA_QSA_SPLIT_ATTN=1: the draft layer's attention over its window, split the same way
        static const bool split_attn = [] { const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN"); return v != nullptr && std::atoi(v) != 0; }();
        if (!(split_attn && qsa_decode_attn_split(qcur_, pools, ids, step, cap_, s, attn_scratch_, (uint64_t) attn_scratch_floats_, attn_, T, cs)))
        qsa_decode_attn_batch(qcur_, pools, ids, step, cap_, s, attn_scratch_, attn_, T, cs);
        if (st_.kv_rot) fwht256_inplace_cuda(attn_, (int64_t) T * NH, cs);
        g_mp.stamp(6, cs);
        native_qsa_gate_apply(attn_, qfull_, attn32_, (int) (T * NH), (int) HD, cs);
        native_quantize_q8_1(attn32_, xq_, (int) (NH * HD), T, cs);
        native_mmvq(wt_o_proj, wp_o_proj, xq_, bo_, (int) (NH * HD), (int) N, T, cs);
        g_mp.stamp(7, cs);
        // ---- the MLP hyper-connection (the attention write folded in)
        {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = bo_ + t * N; fa[t].inj_prev = inj_ + t * HC;
                fa[t].w_norm = f32("mlp_hyper_connection.hc_norm.weight");
                fa[t].w_down = bf16("mlp_hyper_connection.input_mix_weight_down.weight");
                fa[t].w_up = bf16("mlp_hyper_connection.input_mix_weight_up.weight");
                fa[t].w_inject = bf16("mlp_hyper_connection.block_inject_weight.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = inj2_ + t * HC; fa[t].mixed = mixed_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        }
        g_mp.stamp(8, cs);
        // ---- MoE: router, the 512 resident experts, the shared expert (on a branch beside them on CUDA), the
        // combine, the write
        NativeSharedWeights nsw;
        nsw.gate_data = wq("mlp.shared_expert.gate_proj.weight", nsw.gate_type);
        nsw.up_data = wq("mlp.shared_expert.up_proj.weight", nsw.up_type);
        nsw.down_data = wq("mlp.shared_expert.down_proj.weight", nsw.down_type);
        nsw.q8_1 = xq_;   // the routed experts read hit_xq_
        const SForm none{};
        const bool need_bf16_x = !shared_expert_native_bf16_enabled();
        static const bool fuse_head_gr = [] {
            const char* v = std::getenv("STRATA_FUSE_HEAD_GR");
            return v != nullptr && std::atoi(v) != 0;
        }();
        static const bool head_mix_multi_on = [] {
#if defined(STRATA_USE_HIP)
            const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");   // HIP: opt-in (=1)
            return v != nullptr && std::atoi(v) != 0;
#else
            const char* v = std::getenv("STRATA_HEAD_MIX_MULTI");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        // the shared expert only reads mixed_ / xq_ and writes shared_: a branch beside the router and the routed
        // experts, joined before the combine (CUDA; HIP keeps one stream: STRATA_MTP_SHARED_BRANCH=0 does too)
        static const bool branch_on = [] {
#if defined(STRATA_USE_HIP)
            return false;
#else
            const char* v = std::getenv("STRATA_MTP_SHARED_BRANCH");
            return v == nullptr || std::atoi(v) != 0;
#endif
        }();
        cudaStream_t sh_cs = cs;
        if (branch_on) {
            if (cudaEventRecord(sh_fork_, cs) != cudaSuccess || cudaStreamWaitEvent(side_, sh_fork_, 0) != cudaSuccess) {
                err = "mtp: the shared expert's branch";
                return false;
            }
            sh_cs = side_;
        }
        auto shared_rows = [&]() {
            for (int t = 0; t < T; ++t) {
                if (need_bf16_x) f32_to_bf16_bulk(mixed_ + t * N, x_bf16_, N, sh_cs);
                shared_expert(nullptr, nullptr, x_bf16_, none, nullptr, nullptr, nullptr, none, nullptr, nullptr, nullptr,
                              none, nullptr, nullptr, nullptr, bf16("mlp.shared_expert_gate.weight"), sh_scratch_,
                              shared_ + t * N, N, g.n_ff, 32, sh_cs, mixed_ + t * N, &nsw);
            }
        };
        if (branch_on) {
            shared_rows();
            if (cudaEventRecord(sh_join_, side_) != cudaSuccess) { err = "mtp: the shared expert's branch"; return false; }
        }
        // #783 PR-c (stuchapin909): a multi-token window routes in two launches (one router GEMV reading the weight once,
        // one top-10 over all rows - each row bitwise the single-token call) and combines in one
        // The model's own (experts, k) takes the compiled native top-k (native_router_topk: 512 x 10 is the pinned Qwen3.8 path, 256 x 8 the
        // Qwen4 instance); another shape keeps the generic router_top10.
        const bool native_topk = native_router_enabled() && native_router_topk_supported((int) ne_, (int) K);
        if (T > 1 && native_topk) {
            bf16_gemv_fp32_mmvf_multi(mixed_, N, bf16("mlp.gate.weight"), logits_, ne_, (int) N, (int) ne_, T, cs);
            native_router_topk(logits_, ids_, w_, (int) ne_, (int) K, (int) T, cs);
        } else {
        for (int t = 0; t < T; ++t) {
            bf16_gemv_fp32_mmvf(mixed_ + t * N, bf16("mlp.gate.weight"), logits_ + t * ne_, (int) N, (int) ne_, cs);
            if (native_topk) native_router_topk(logits_ + t * ne_, ids_ + t * K, w_ + t * K, (int) ne_, (int) K, 1, cs);
            else router_top10(logits_ + t * ne_, 1, (int) ne_, (int) K, ids_ + t * K, w_ + t * K, cs);
        }
        }
        if (g_tally.dev != nullptr) native_route_tally(logits_, ids_, w_, (int) T, (int) ne_, (int) K, g_tally.dev, cs,
                                                       g_tally.seq_ids, g_tally.seq_w, g_tally.seq_n, MtpTally::kSeqCap);
        if (rr_res_ != nullptr && rr_margin_ > 0.0f && native_router_topk_supported((int) ne_, (int) K) && slots_n_ == 0) {
            try {
                // solid-wins: the floor (lo, hi, margin, edge) is the verifier's one shared RouteCfg, read by the kernel at every launch, so the
                // draft window uses the same floor as the verify windows (rr_margin_/lo/hi only say that this draft layer takes part)
                native_route_resident(logits_, ids_, w_, rr_res_, T, nullptr, cs);
            } catch (const std::exception& e) { err = std::string("mtp route-resident: ") + e.what(); return false; }
        }
#if !defined(STRATA_GPU_METAL)
        // STRATA_MTP_LA: the round's first draft routes row 0 (T = 1 here): its router logits are the learner's label, before the slot remap
        if (la_mtp_on_ && la_label_rec_) la_mtp_label(logits_, cs);
#endif
#if !defined(STRATA_GPU_METAL)
        // STRATA_MTP_SLOTS: the picks become slots (after the tally, which still sees the expert ids)
        // STRATA_MTP_ZC: the picks stay expert ids; a miss is read from its pinned RAM copy by the grouping (d_ptr_)
        if (zc_on_) mtp_zc_mark(ids_, d_slot_, (int) T, (int) ne_, (int) K, ref_d_, want_d_, want_n_d_, 4096, st_d_, cs);
        else if (slots_n_ > 0) mtp_slot_remap(logits_, ids_, d_slot_, (int) T, (int) ne_, (int) K, ref_d_, want_d_, want_n_d_, 4096, st_d_, cs);
#endif
        g_mp.stamp(9, cs);
        if (zc_on_) moe_group_ptr(ids_, (int) (T * K), (int) K, d_ptr_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        else moe_group_resident(ids_, (int) (T * K), (int) K, experts_, (int64_t) blob_, grp_ptr_,
                                grp_start_, grp_counts_, hit_dst_, hit_slot_, cs);
        if (native_) {
            // a native blob: the trunk's grouped kernel on the same groups, with q8_1 activations (verify.cpp's grouped())
            native_quantize_q8_1(mixed_, hit_xq_, (int) N, T, cs);
            native_expert_grouped(native_L_, grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K,
                                  (int64_t) T * K, hit_xq_, hit_scratch_, parts_, cs);
        } else {
            quantize_q8_0_scaled(mixed_, hit_xq_, hit_xs_, (int64_t) T * N, cs);
            moe_grouped_s2(grp_ptr_, grp_start_, grp_counts_, hit_dst_, hit_slot_, (int64_t) T * K, (int64_t) T * K, hit_xq_,
                           hit_xs_, hit_scratch_, parts_, cs);
        }
        g_mp.stamp(10, cs);
        if (branch_on) {
            if (cudaStreamWaitEvent(cs, sh_join_, 0) != cudaSuccess) { err = "mtp: the shared expert's join"; return false; }
        } else {
            shared_rows();
        }
        g_mp.stamp(11, cs);
        static const bool no_multi_gr = [] {   // #783 PR-g: STRATA_NO_MULTI_GR=1 keeps the per-token GR calls
            const char* v = std::getenv("STRATA_NO_MULTI_GR");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        for (int t = 0; t < T; ++t) {
            if (!(T > 1 && native_moe_combine_enabled())) {
                if (native_moe_combine_enabled())
                    native_moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
                else
                    moe_combine(parts_ + (size_t) t * K * N, w_ + t * K, shared_ + t * N, y_ + t * N, N, K, cs);
            }
            if (!fuse_head_gr && no_multi_gr)
                gr_write(R_ + (size_t) t * HC * N, y_ + t * N, inj2_ + t * HC, gs, R_ + (size_t) t * HC * N, cs);
        }
        if (T > 1 && native_moe_combine_enabled())
            native_moe_combine_multi(parts_, w_, shared_, y_, N, K, T, cs);
        // #783 PR-g (stuchapin909): the T residual writes in one launch (each token's R, block output and injection are
        // its own, so doing them after the loop changes nothing)
        if (!fuse_head_gr && !no_multi_gr)
            gr_write_multi(R_, y_, inj2_, gs, R_, T, cs);
        g_mp.stamp(12, cs);
        // ---- the final mixer and the main model's head
        if (fuse_head_gr) {
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = true;
                fa[t].bo_prev = y_ + t * N; fa[t].inj_prev = inj2_ + t * HC;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].w_inject = nullptr;
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC;
                fa[t].inject_out = dummy_inj_; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else if (head_mix_multi_on) {
            // the window's rows in one read (CUDA; HIP keeps gr_read per row): bitwise the same sums
            FusedGrArgs fa[kFusedGrMaxT];
            for (int t = 0; t < T; ++t) {
                fa[t].R = R_ + (size_t) t * HC * N; fa[t].R_out = R_ + (size_t) t * HC * N; fa[t].apply = false;
                fa[t].w_norm = f32("hyper_connection_mixer.hc_norm.weight");
                fa[t].w_down = bf16("hyper_connection_mixer.input_mix_weight_down.weight");
                fa[t].w_up = bf16("hyper_connection_mixer.input_mix_weight_up.weight");
                fa[t].eps = EPS; fa[t].lo = lo_ + t * g.hc_lr; fa[t].rs = rs_ + t * HC; fa[t].mixed = sample_ + t * N;
            }
            fused_gr_read_multi(fa, T, xn_, cs);
        } else {
            for (int t = 0; t < T; ++t)
                gr_read(R_ + (size_t) t * HC * N, f32("hyper_connection_mixer.hc_norm.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_down.weight"),
                        bf16("hyper_connection_mixer.input_mix_weight_up.weight"), nullptr, EPS, gs, own_gr_,
                        sample_ + t * N, dummy_inj_, cs);
        }
        g_mp.stamp(13, cs);
        native_quantize_q8_1(sample_, xq_, (int) N, T, cs);
        const bool sub = dhead_ != nullptr;
        const int64_t nv = sub ? n_dvocab_ : n_vocab_;
        native_mmvq(sub ? dhead_type_ : head_->type(), sub ? dhead_ : head_->weights(), xq_, head_logits_, (int) N,
                    (int) nv, T, cs);
        g_mp.stamp(14, cs);
        if (coupled_rec_) {
            // coupled draft sampling: the target's chain and Philox draw for the row that will verify this draft
            // (counter = this cell + 1, from its step record), penalties over the ring; T == 1 (full layer)
            if (m_q_ != nullptr)   // STRATA_SPEC_PROB: a draw from q with its own stream, and q's list for the verifier
                spec_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                  cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, m_q_,
                                  spec_gate_pick(), spec_draft_temp_scale(), cs);
            else
                coupled_draft_sample(head_logits_, (int) nv, sub ? dvocab_ : nullptr, sub ? dinv_ : nullptr, (int) n_vocab_,
                                     cparams_, cring_, kCoupledHistCap, coupled_j_, step, cscratch_, out_ids_, probs_, cs);
            return true;
        }
        if (argmax_rows_wanted()) {
            argmax_rows(head_logits_, T, (int) nv, arg_scratch_, out_ids_, cs);
        } else {
            SamplerParams sp;
            sp.greedy = true;
            sp.temperature = 0.0f;
            sample_tokens(head_logits_, T, (int) nv, nullptr, 0, sp, out_ids_, cs);
        }
        if (multi_block_head_ops()) row_top_prob_split(head_logits_, T, (int) nv, out_ids_, probs_, top_scratch_, cs);
        else row_top_prob(head_logits_, T, (int) nv, out_ids_, probs_, cs);
        if (sub) map_ids(out_ids_, dvocab_, T, cs);
        g_mp.stamp(15, cs);
    } catch (const std::exception& e) {
        err = std::string("mtp: ") + e.what();
        return false;
    }
    return true;
}

namespace {
bool finish_capture(cudaStream_t cs, bool ok, cudaGraphExec_t& exec, const char* what, std::string& err) {
    cudaGraph_t graph = nullptr;
    const cudaError_t ce = cudaStreamEndCapture(cs, &graph);
    if (!ok) {
        if (graph) cudaGraphDestroy(graph);
        return false;
    }
    if (ce != cudaSuccess || cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        if (graph) cudaGraphDestroy(graph);
        err = std::string("mtp: ") + what + " capture: " + cudaGetErrorString(ce);
        return false;
    }
    mtp_list_nodes(graph, what);
    cudaGraphDestroy(graph);
    // an explicit upload: the first launch's implicit one blocked behind a device-side spin (verify.cpp)
    cudaGraphUpload(exec, cs);
    cudaStreamSynchronize(cs);
    return true;
}
}  // namespace

bool MtpDrafter::capture_prefill(int T, std::string& err) {
    if (prefill_exec_[T]) return true;
    using namespace strata::kernels;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) T * g_->n_head, cs_);
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T)
    return finish_capture(cs_, ok, prefill_exec_[T], "prefill", err);
}

bool MtpDrafter::capture_prefill_dev(int T, std::string& err) {
    if (prefill_dev_exec_[T]) return true;
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    const bool ok = record_forward(T, -1, cs_, err);   // K/V only, rows [0, T); tok_/step_/pos_ filled before launch
    return finish_capture(cs_, ok, prefill_dev_exec_[T], "prefill (device inputs)", err);
}

// The indexer tail after cell idx_end_ + m, copied into snapshot row m (verify.cpp's tail_snap_ copy, device to device, so the
// round's and the chain steps' graphs carry it).
bool MtpDrafter::tail_snapshot(int m, cudaStream_t cs) {
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const size_t TS = (size_t) (s.idx_block - 1) * (size_t) s.idx_dim;
    return cudaMemcpyAsync(idx_snap_ + (size_t) m * TS, st_.idx_tail, TS * sizeof(float), cudaMemcpyDeviceToDevice, cs) ==
           cudaSuccess;
}

// Before a round whose window starts at cell p: the tail must be the state after cell p - 1. The last round's snapshots
// hold that state at row m = p - 1 - idx_end_ (its window end, or the chain step that wrote cell p - 1); the round's own
// appends then continue from it. Then this round's window end is p + T - 1.
bool MtpDrafter::tail_for_round(int64_t p, int T, cudaStream_t cs, std::string& err) {
    if (!indexer_) return true;
    if (idx_round_) {
        const int64_t m = p - 1 - idx_end_;
        if (m >= 0 && m <= max_t_) {
            const strata::kernels::QsaShapes s = shapes_of(*g_);
            const size_t TS = (size_t) (s.idx_block - 1) * (size_t) s.idx_dim;
            if (cudaMemcpyAsync(st_.idx_tail, idx_snap_ + (size_t) m * TS, TS * sizeof(float), cudaMemcpyDeviceToDevice, cs) !=
                cudaSuccess) {
                err = "mtp: restoring the indexer tail failed";
                return false;
            }
        } else {
            // outside the snapshots: the round does not continue the last one's cells (a restart at an earlier cell). The tail
            // keeps its state, as before the snapshots existed; said once.
            static bool noted = false;
            if (!noted) std::fprintf(stderr, "strata mtp: a round restarted outside the indexer tail's snapshots; its tail is not restored\n");
            noted = true;
        }
    }
    idx_end_ = p + T - 1;
    idx_round_ = true;
    return true;
}

bool MtpDrafter::capture_round(int T, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? round_exec_c_[T] : round_exec_[T];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    g_mp.init();   // (its allocation before the capture)
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
    g_mp.base = 0;
    bool ok = true;
    // coupled: the request's chain and the penalty history's base, for this round's drafts
    if (coupled) coupled_draft_stage(m_cparams_, m_chist_, cparams_, cring_, kCoupledHistCap, cs_);
    // the catch-up: the layer's front for the window's T cells (their K/V), then its rest for row a only, on row
    // a's intermediates copied to row 0, at the cell the host staged in step row 2*max_t - 1; the draft chain is
    // one graph per step (`capture_step`) so the host can stop it when a draft is unlikely
    const int ra = 2 * max_t_ - 1;
    const int64_t N = g_->n_embd, NH = g_->n_head;
#if defined(STRATA_USE_HIP)   // AMD keeps its separate copies
    copy_i32_from_mapped(tok_, m_tok_, T, cs_);
    copy_i32_from_mapped(step_, m_step_, (int64_t) 2 * T * 4, cs_);
    copy_i32_from_mapped(pos_, m_pos_, (int64_t) 2 * T * NH, cs_);
    copy_i32_from_mapped(row_, m_row_, 2, cs_);
    copy_from_mapped(Rin_, window_R_, (int64_t) T * HCN, cs_);
    copy_i32_from_mapped(step_ + ra * 4, m_step_ + ra * 4, 4, cs_);
    copy_i32_from_mapped(pos_ + ra * NH, m_pos_ + ra * NH, NH, cs_);
#else   // the draft round's seven inputs in one launch
    const MappedCopy in[7] = {{tok_, m_tok_, T}, {step_, m_step_, (int64_t) 2 * T * 4}, {pos_, m_pos_, 2 * T * NH},
                              {row_, m_row_, 2}, {Rin_, window_R_, T * HCN}, {step_ + ra * 4, m_step_ + ra * 4, 4},
                              {pos_ + ra * NH, m_pos_ + ra * NH, NH}};
    copy_from_mapped_multi(in, 7, cs_);
#endif
    ok = record_front(T, 0, cs_, err);
    if (ok && indexer_) ok = tail_snapshot(0, cs_);   // row 0: the tail after the window's last cell (idx_end_)
    if (ok) {
        if (T > 1) {
            copy_row_to_first(row_, R_, HCN, inj_, g_->hc, mixed_, N, cs_);
            native_quantize_q8_1(mixed_, xq_, (int) N, 1, cs_);
        }
        coupled_rec_ = coupled;
        coupled_j_ = 0;
        la_label_rec_ = la_mtp_on_;   // the first draft's router is the round's label (STRATA_MTP_LA)
        ok = record_rest(ra, cs_, err);
        la_label_rec_ = false;
        coupled_rec_ = false;
    }
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, 0, cs_, probs_, m_prob_);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, 0, cs_);   // chain_launch: step 1's input
    return finish_capture(cs_, ok, exec, coupled ? "round (coupled)" : "round", err);
}

// Chain step j (1..max_t-2): one row at the cell staged in step row `max_t + j - 1`, from the previous step's
// residual and token (left in Rin_[0] / tok_[0] by mtp_select); draft j and its probability to the mapped outputs.
bool MtpDrafter::capture_step(int j, bool coupled, std::string& err) {
    cudaGraphExec_t& exec = coupled ? step_exec_c_[j] : step_exec_[j];
    if (exec) return true;
    using namespace strata::kernels;
    const int64_t HCN = g_->hc * g_->n_embd;
    const int row = max_t_ + j - 1;
    g_mp.init();
    if (cudaStreamBeginCapture(cs_, cudaStreamCaptureModeThreadLocal) != cudaSuccess) { err = "mtp: begin capture"; return false; }
#if defined(STRATA_USE_HIP)
    copy_i32_from_mapped(step_ + row * 4, m_step_ + row * 4, 4, cs_);
    copy_i32_from_mapped(pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head, cs_);
#else
    const MappedCopy in[2] = {{step_ + row * 4, m_step_ + row * 4, 4},
                              {pos_ + row * g_->n_head, m_pos_ + row * g_->n_head, g_->n_head}};
    copy_from_mapped_multi(in, 2, cs_);
#endif
    coupled_rec_ = coupled;
    coupled_j_ = j;
    g_mp.base = j < kMpGraphs ? j : -1;
    bool ok = record_forward(1, row, cs_, err);
    if (ok && indexer_) ok = tail_snapshot(j, cs_);   // row j: the tail after chain step j's cell (idx_end_ + j)
    coupled_rec_ = false;
    if (ok) mtp_select(R_, HCN, out_ids_, row_ + 1, Rin_, tok_, m_out_, j, cs_, probs_, m_prob_);
    if (ok) g_mp.stamp(16, cs_);
    g_mp.base = -1;
    if (ok && force_on_ && !coupled) force_token(tok_, m_force_, j, cs_);   // chain_launch: step j+1's input
    return finish_capture(cs_, ok, exec, coupled ? "step (coupled)" : "step", err);
}

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const strata::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    strata::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), b0, b1, st_.n_slots, s, cs_);
    cudaStreamSynchronize(cs_);
}

bool MtpDrafter::prepare_prefill(std::string& err) {
    const OnDevice on_device(device_);
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (pf_cap_ < (int64_t) max_t_ * per_row) {
        if (pf_dev_) cudaFree(pf_dev_);
        pf_dev_ = nullptr;
        pf_cap_ = 0;
        if (cudaMalloc((void**) &pf_dev_, (size_t) (max_t_ * per_row) * sizeof(int32_t)) != cudaSuccess) {
            err = "mtp prefill: the input records do not fit";
            return false;
        }
        pf_cap_ = max_t_ * per_row;
    }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_prefill_dev(T, err)) return false;   // (STRATA_MTP_PREFILL_SYNC's loop syncs anyway)
    return true;
}

// STRATA_MTP_PREFILL_SYNC: the prompt pass's per-group loop (see MtpDrafter::prefill); HIP's default
static bool prefill_per_group_sync() {
    static const bool v = [] {
        if (const char* e = std::getenv("STRATA_MTP_PREFILL_SYNC")) return std::atoi(e) != 0;
#if defined(STRATA_USE_HIP)
        return true;
#else
        return false;
#endif
    }();
    return v;
}

bool MtpDrafter::reserve_prefill(int64_t n, std::string& err) {
    reserve_n_ = std::max(reserve_n_, n);   // unpark() replays the reservation
    const OnDevice on_device(device_);
    if (prefill_per_group_sync()) {
        for (int T = 1; T <= max_t_; ++T)
            if (!capture_prefill(T, err)) return false;
        return true;
    }
    if (!prepare_prefill(err)) return false;
    const int64_t per_row = 1 + 4 + g_->n_head;
    if (n <= 0) return true;
    // the records' pinned upload slots too (#1996's ring grows a slot at its first larger upload: a pinned free and
    // allocation, which take the driver's lock)
    if (!pf_ring_.reserve((size_t) (n * per_row) * sizeof(int32_t)))
        std::fprintf(stderr, "strata mtp: the prompt records' pinned upload slots could not be reserved (they grow at "
                             "first use)\n");
    if (pf_cap_ >= n * per_row) return true;
    if (pf_dev_) cudaFree(pf_dev_);
    pf_dev_ = nullptr;
    pf_cap_ = 0;
    if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
        err = "mtp prefill: the input records do not fit";
        return false;
    }
    pf_cap_ = n * per_row;
    return true;
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err,
                         bool sync) {
#if defined(STRATA_GPU_METAL)
    (void) R_rows; (void) sync;   // the rows are the decode window's own (the Metal drafter reads them in place)
    return strata::metal_engine::mtp_prefill(next_tokens, n, cell0, err);
#endif
    const OnDevice on_device(device_);
    idx_round_ = false;   // the prefill's cells are committed: the next round needs no tail restore
    const TrunkOrder trunk_order;   // STRATA_MTP_SYNC: R_rows are the trunk's
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V
    const int64_t first_needed = (window_ > 0 && prompt_len_ > 0) ? prompt_len_ - window_ - 64 : 0;
    // E-4: every group's token / step / position records uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end (a group of <= max_t rows used to be staged in mapped
    // memory and synced before the next: ~5,500 host round trips on a 32K prompt).  The same work in the same
    // order.  STRATA_MTP_PREFILL_SYNC=1 keeps the old loop, =0 forces E-4.
    // HIP defaults to the old loop.  This pass runs whenever E-9 (Prefill::draft_kv) declines, which it does for the
    // drafter's ring (KV streaming, --kv-resident), and on gfx1201 / ROCm 7.2.4 the E-4 queue (a graph launch and four
    // device copies per group, ~2,000 groups per 8192-token chunk, no sync) sometimes never completes: the prompt hangs
    // in hipGraphLaunch or the final sync until the watchdog ends the engine.  R9700, full IQ3_XXS, --kv-resident
    // 32768, mixed load (chats, 32K and 7K prompts, deep follow-ups): E-4 hung in the first round on 2 of 2 tries,
    // the old loop ran 30 of 30 rounds clean, prompt speed unchanged.
    const bool per_group_sync = prefill_per_group_sync();
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (!per_group_sync && n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell;
        }
        if (pf_ring_.h2d(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        for (int64_t c = 0; c < n; c += max_t_) {
            const int T = (int) std::min<int64_t>(max_t_, n - c);
            if (cell0 + c + T <= first_needed) continue;
            if (!capture_prefill_dev(T, err)) return false;
            if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
                cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                                cs_) != cudaSuccess ||
                cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
                err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (!sync) {   // the caller orders on stream(); the records are staged (a pageable copy returns once taken)
            (void) cudaStreamQuery(cs_);
            ms_prefill += ms_since(t0);
            return true;
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    for (int64_t c = 0; c < n; c += max_t_) {
        const int T = (int) std::min<int64_t>(max_t_, n - c);
        if (cell0 + c + T <= first_needed) continue;
        if (!capture_prefill(T, err)) return false;
        for (int t = 0; t < T; ++t) {
            const int64_t cell = cell0 + c + t;
            h_tok_[t] = next_tokens[c + t];
            h_step_[t * 4 + 0] = (int32_t) cell;
            h_step_[t * 4 + 1] = (int32_t) (cell + 1);
            h_step_[t * 4 + 2] = (int32_t) ((cell + 1) / 4);
            h_step_[t * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < g_->n_head; ++h) h_pos_[t * g_->n_head + h] = (int32_t) cell;
        }
        if (cudaMemcpyAsync(Rin_, R_rows + (size_t) c * HCN, (size_t) T * HCN * sizeof(float), cudaMemcpyDeviceToDevice,
                            cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_exec_[T], cs_) != cudaSuccess ||
            cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    ms_prefill += ms_since(t0);
    return true;
}

// STRATA_DRAFT_TIMING=1: where a draft round's time goes, from cudaEvent pairs around each graph launch (GPU time of the round
// graph and of each step, and the idle gap the host's decision leaves between two steps) and the host's own wall time.
namespace {
struct DraftTiming {
    bool on = false;
    cudaEvent_t eb[16] = {}, ea[16] = {};
    double round_ms = 0, step_ms = 0, gap_ms = 0, wall_ms = 0, tail_ms = 0;
    double pre_ms = 0, launch_ms = 0, ple_ms = 0, wait0_ms = 0, waitj_ms = 0;   // host: staging, graph launch calls, PLE prefetch, spins
    int64_t rounds = 0, steps = 0;
    DraftTiming() {
        const char* e = std::getenv("STRATA_DRAFT_TIMING");
        on = e != nullptr && e[0] == '1';
    }
    void init() {
        if (!on || eb[0] != nullptr) return;
        for (int i = 0; i < 16; ++i)
            if (cudaEventCreate(&eb[i]) != cudaSuccess || cudaEventCreate(&ea[i]) != cudaSuccess) { on = false; (void) cudaGetLastError(); return; }
    }
    void report() const {
        if (rounds == 0) return;
        const double r = (double) rounds;
        std::fprintf(stderr, "strata mtp draft timing: %lld rounds, %.2f steps/round: wall %.3f ms = round graph %.3f + steps %.3f GPU "
                             "(%.3f per step) + host gaps between graphs %.3f + tail %.3f (per round)\n",
                     (long long) rounds, (double) steps / r, wall_ms / r, round_ms / r, step_ms / r,
                     steps > 0 ? step_ms / (double) steps : 0.0, gap_ms / r, tail_ms / r);
        std::fprintf(stderr, "strata mtp draft timing (host, per round): staging %.3f, graph launch calls %.3f, PLE prefetch %.3f, "
                             "wait for draft 0 %.3f, waits for the steps %.3f\n",
                     pre_ms / r, launch_ms / r, ple_ms / r, wait0_ms / r, waitj_ms / r);
    }
};
DraftTiming g_dt;
}  // namespace

bool MtpDrafter::draft(int T, const int32_t* tokens, int64_t p, int a, int32_t* drafts, std::string& err,
                       float* probs, float min_p, int* n_drafts) {
    g_tally.tick();
    slot_service();
#if defined(STRATA_GPU_METAL)
    {
        if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
        const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), (int64_t) 1 << 30);
        const Clock::time_point t0 = Clock::now();
        int n = 0;
        if (!strata::metal_engine::mtp_draft(T, tokens, p, a, max_steps, drafts, probs, min_p, &n, err)) return false;
        for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
        if (n_drafts) *n_drafts = n;
        ms_draft += ms_since(t0);
        ++rounds;
        return true;
    }
#endif
    const OnDevice on_device(device_);
    const TrunkOrder trunk_order;   // STRATA_MTP_SYNC: the round's window rows and the chain steps (inside) are ordered with the trunk
    if (T < 1 || T > max_t_ || a < 0 || a >= T) { err = "mtp: draft arguments out of range"; return false; }
    if (chain_live_) { err = "mtp: a pipelined chain is still in flight"; return false; }
    // #783 PR-i (stuchapin909): the round runs for the cells up to the accepted row a (T = a + 1): the K/V of the rejected
    // rows is not caught up - no later read reaches a cell past the one being drafted and the next round writes it first
    if (!mtp_catchup_all()) T = a + 1;
    const bool cp = coupled_active_;   // coupled draft sampling for this request: its own graphs
    if (!la_mtp_entry(a, err)) return false;   // STRATA_MTP_LA: the round's source row (no-op when off)
    if (!capture_round(T, cp, err)) return false;
    // Draft j writes its K/V at cell p + a + j, and the K/V ends at max_cells (its page table has no page past it):
    // near the context's end the round drafts only the cells that exist
    const int max_steps = (int) std::min<int64_t>(std::min(max_t_ - 1, max_drafts_), st_.max_cells - (p + a));
    for (int j = 1; j < max_steps; ++j)
        if (!capture_step(j, cp, err)) return false;
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, coupled_draft_cell(p, a, 0));   // p + a: draft 0's cell
    for (int j = 1; j < max_steps; ++j)
        put(max_t_ + j - 1, coupled_draft_cell(p, a, j));
    for (int j = 0; j < max_steps; ++j) ((volatile int32_t*) h_out_)[j] = -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    if (h_force_ != nullptr) for (int j = 0; j < 16; ++j) h_force_[j] = -1;   // the forcing kernels: no-ops here
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!stage_source_R(T, err)) return false;

    SessionState* const pss = ple_ss_ ? ple_ss_ : ss_;
    const bool do_ple = pss != nullptr && pss->ple.ready() && pss->ple.table != nullptr;
    int32_t ple_prev[2] = {do_ple ? pss->ple_prev[0] : 0, do_ple ? pss->ple_prev[1] : 0};
    const bool dth = g_dt.on;
    auto hms = [](Clock::time_point a0) { return std::chrono::duration<double, std::milli>(Clock::now() - a0).count(); };
    auto prefetch_ple = [&](int32_t tok) {
        if (!do_ple || tok < 0) return;
        const Clock::time_point tp = Clock::now();
        struct PleT { bool on; double& acc; Clock::time_point t; ~PleT() { if (on) acc += std::chrono::duration<double, std::milli>(Clock::now() - t).count(); } } ple_t{dth, g_dt.ple_ms, tp};
        uint32_t rows16[strata::kernels::PLE_N_HEADS];
        strata::kernels::ngram_rows(&tok, ple_prev, 1, pss->ple.consts, rows16);
        ple_prev[0] = ple_prev[1];
        ple_prev[1] = tok;
        pss->ple.table->prefetch_rows(rows16);
    };

    if (!tail_for_round(p, T, cs_, err)) return false;
    int n = 0;
    if (min_p <= 0.0f && max_steps > 0) {
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (int j = 1; j < max_steps; ++j) {
            if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065
        for (int j = 0; j + 1 < max_steps; ++j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                _mm_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            if (probs) probs[j] = ((volatile float*) h_prob_)[j];
            prefetch_ple(drafts[j]);
        }
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        const int last = max_steps - 1;
        drafts[last] = ((volatile int32_t*) h_out_)[last];
        if (probs) probs[last] = ((volatile float*) h_prob_)[last];
        prefetch_ple(drafts[last]);
        n = max_steps;
    } else if (max_steps > 0) {
        g_dt.init();
        const bool dt = g_dt.on;
        if (dt) g_dt.pre_ms += hms(t0);
        if (dt) cudaEventRecord(g_dt.eb[0], cs_);
        Clock::time_point tl = Clock::now();
        if (cudaGraphLaunch(cp ? round_exec_c_[T] : round_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) g_dt.launch_ms += hms(tl);
        if (dt) cudaEventRecord(g_dt.ea[0], cs_);
        (void) cudaStreamQuery(cs_);
        prefetch_ple(tokens[a]);
        progress_at("mtp draft: waiting for the GPU");   // #2065: a stall here read as "decode", the verify window before it
        auto wait_step = [&](int j) {
            uint32_t spins = 0;
            while (((volatile int32_t*) h_out_)[j] < 0) {
#if defined(_WIN32) || defined(__x86_64__)
                _mm_pause();
#endif
                if ((++spins & 1023u) == 0 && cudaStreamQuery(cs_) != cudaErrorNotReady) break;
            }
        };
        tl = Clock::now();
        wait_step(0);
        if (dt) g_dt.wait0_ms += hms(tl);
        drafts[0] = ((volatile int32_t*) h_out_)[0];
        float pj = ((volatile float*) h_prob_)[0];
        if (probs) probs[0] = pj;
        n = 1;
        for (int j = 1; j < max_steps && pj >= min_p; ++j) {
            if (dt) cudaEventRecord(g_dt.eb[j], cs_);
            tl = Clock::now();
            if (cudaGraphLaunch(cp ? step_exec_c_[j] : step_exec_[j], cs_) != cudaSuccess) {
                err = std::string("mtp draft step: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            if (dt) g_dt.launch_ms += hms(tl);
            if (dt) cudaEventRecord(g_dt.ea[j], cs_);
            (void) cudaStreamQuery(cs_);
            prefetch_ple(drafts[j - 1]);
            tl = Clock::now();
            wait_step(j);
            if (dt) g_dt.waitj_ms += hms(tl);
            drafts[j] = ((volatile int32_t*) h_out_)[j];
            pj = ((volatile float*) h_prob_)[j];
            if (probs) probs[j] = pj;
            ++n;
        }
        prefetch_ple(drafts[n - 1]);
        const Clock::time_point t_pre_sync = Clock::now();
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp draft: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (dt) {
            float ms = 0;
            double r = 0, s = 0, gp = 0;
            if (cudaEventElapsedTime(&ms, g_dt.eb[0], g_dt.ea[0]) == cudaSuccess) r = ms;
            for (int j = 1; j < n; ++j) {
                if (cudaEventElapsedTime(&ms, g_dt.eb[j], g_dt.ea[j]) == cudaSuccess) s += ms;
                if (cudaEventElapsedTime(&ms, g_dt.ea[j - 1], g_dt.eb[j]) == cudaSuccess) gp += ms;
            }
            g_dt.round_ms += r; g_dt.step_ms += s; g_dt.gap_ms += gp;
            g_dt.steps += n - 1; ++g_dt.rounds;
            g_dt.wall_ms += ms_since(t0);
            g_dt.tail_ms += std::chrono::duration<double, std::milli>(Clock::now() - t_pre_sync).count();
            if (g_dt.rounds % 300 == 0) g_dt.report();
        }
        if (g_mp.on) {
            g_mp.collect(n);
            if (g_mp.n[0] % 300 == 0) g_mp.report();
        }
    }
    for (int j = n; j < max_t_ - 1; ++j) { drafts[j] = 0; if (probs) probs[j] = 0.0f; }
    if (n_drafts) *n_drafts = n;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

bool MtpDrafter::stage_source_R(int T, std::string& err) {
    if (isolate_) return stage_private_R(T, err);
    if (src_R_ == nullptr || src_R_ == window_R_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    const TrunkOrder trunk_order;   // STRATA_MTP_SYNC: the copy is into the trunk's buffer, complete before return
    const size_t bytes = (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float);
    const cudaError_t e = mtp_debug_sync()
        ? cudaMemcpy((void*) window_R_, src_R_, bytes, cudaMemcpyDeviceToDevice)
        : cudaMemcpyAsync((void*) window_R_, src_R_, bytes, cudaMemcpyDeviceToDevice, cs_);
    if (e != cudaSuccess) {
        err = "mtp: staging the window's residual rows failed";
        return false;
    }
    return true;
}

// STRATA_MTP_ISOLATE=1: this round's rows in the drafter's own buffer.  The source is set_source_R's rows when set (as the
// default copy does), else the trunk's window as it stands, unless draft_first already wrote the rows.  The trunk's writes
// are complete at the device sync; the copy is stream-ordered on cs_, before the round's graph.
bool MtpDrafter::stage_private_R(int T, std::string& err) {
    const bool first_rows = staged_;
    staged_ = false;
    const float* src = src_R_ != nullptr ? src_R_ : (first_rows ? nullptr : trunk_R_);
    if (src == nullptr || win_priv_ == nullptr || src == win_priv_) return true;
    const Clock::time_point t_src = Clock::now();
    struct SrcTime { MtpDrafter& d; Clock::time_point t; ~SrcTime() { d.ms_src += ms_since(t); ++d.n_src; } } src_time{*this, t_src};
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "mtp: isolate: the device sync before the window copy failed"; return false; }
    if (cudaMemcpyAsync((void*) win_priv_, src, (size_t) T * (size_t) (g_->hc * g_->n_embd) * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs_) != cudaSuccess) {
        err = "mtp: isolate: staging the window's residual rows failed";
        return false;
    }
    return true;
}

bool MtpDrafter::prepare_chain(std::string& err) {
    const OnDevice on_device(device_);
    if (!force_on_ || h_force_ == nullptr) { err = "mtp: chains need set_force_capture before load"; return false; }
    for (int T = 1; T <= max_t_; ++T)
        if (!capture_round(T, false, err)) return false;
    for (int j = 1; j <= max_t_ - 2; ++j)
        if (!capture_step(j, false, err)) return false;
    if (ev_chain_ == nullptr && cudaEventCreateWithFlags(&ev_chain_, cudaEventDisableTiming) != cudaSuccess) {
        err = "mtp: event creation failed";
        return false;
    }
    for (cudaEvent_t& e : ev_step_)
        if (e == nullptr && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "mtp: event creation failed";
            return false;
        }
    return true;
}

bool MtpDrafter::chain_launch(int T, const int32_t* tokens, int64_t p, int a, const int32_t* force, int n_force,
                              int n_out, int n_early, std::string& err) {
    g_tally.tick();
    slot_service();
    const OnDevice on_device(device_);
    const TrunkOrder trunk_order;   // STRATA_MTP_SYNC: the chain's window rows are the trunk's
    if (chain_live_) { err = "mtp: a chain is already in flight"; return false; }
    if (!force_on_ || ev_chain_ == nullptr) { err = "mtp: chains need prepare_chain"; return false; }
    if (T < 1 || T > max_t_ || a < 0 || a >= T || n_out < 1 || n_out > max_t_ - 1 || n_force < 0 || n_force > n_out ||
        n_force > 16) {
        err = "mtp: chain arguments out of range";
        return false;
    }
    if (round_exec_[T] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    for (int j = 1; j < n_out; ++j)
        if (step_exec_[j] == nullptr) { err = "mtp: chain graphs not prepared"; return false; }
    const Clock::time_point t0 = Clock::now();
    const int64_t NH = g_->n_head;
    auto put = [&](int row, int64_t cell) {
        h_step_[row * 4 + 0] = (int32_t) cell;
        h_step_[row * 4 + 1] = (int32_t) (cell + 1);
        h_step_[row * 4 + 2] = (int32_t) ((cell + 1) / 4);
        h_step_[row * 4 + 3] = (int32_t) (cell + 1);
        for (int64_t h = 0; h < NH; ++h) h_pos_[row * NH + h] = (int32_t) cell;
    };
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        put(t, p + t);
    }
    put(2 * max_t_ - 1, p + a);                                      // output 0's cell
    for (int j = 1; j < n_out; ++j) put(max_t_ + j - 1, p + a + j);  // every step's cell, staged at once
    for (int j = 0; j < 16; ++j) h_force_[j] = j < n_force ? force[j] : -1;
    h_row_[0] = a;
    h_row_[1] = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!la_mtp_entry(a, err)) return false;   // STRATA_MTP_LA: the round's source row, before its graph (no-op when off)
    if (!stage_source_R(T, err)) return false;
    chain_early_ = std::max(0, std::min(n_early, n_out));
    if (!tail_for_round(p, T, cs_, err)) return false;
    bool ok = cudaGraphLaunch(round_exec_[T], cs_) == cudaSuccess;
    if (ok && chain_early_ >= 1) ok = cudaEventRecord(ev_step_[0], cs_) == cudaSuccess;
    for (int j = 1; ok && j < n_out; ++j) {
        ok = cudaGraphLaunch(step_exec_[j], cs_) == cudaSuccess;
        if (ok && j < chain_early_) ok = cudaEventRecord(ev_step_[j], cs_) == cudaSuccess;
    }
    if (!ok || cudaEventRecord(ev_chain_, cs_) != cudaSuccess) {
        err = std::string("mtp chain: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamQuery(cs_);   // WDDM: submit now
    steps_seen_ = 0;
    chain_live_ = true;
    chain_n_ = n_out;
    ms_draft += ms_since(t0);
    ++rounds;
    return true;
}

int MtpDrafter::chain_outputs_ready(std::string& err) {
    if (!chain_live_) return chain_n_;
    const OnDevice on_device(device_);
    while (steps_seen_ < chain_early_) {
        const cudaError_t q = cudaEventQuery(ev_step_[steps_seen_]);
        if (q == cudaErrorNotReady) break;
        if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
        chain_tok_[steps_seen_] = ((volatile int32_t*) h_out_)[steps_seen_];
        chain_prob_[steps_seen_] = ((volatile float*) h_prob_)[steps_seen_];
        ++steps_seen_;
    }
    return steps_seen_;
}

int MtpDrafter::chain_poll(std::string& err) {
    if (!chain_live_) return 1;
    const OnDevice on_device(device_);
    const cudaError_t q = cudaEventQuery(ev_chain_);
    if (q == cudaErrorNotReady) return 0;
    chain_live_ = false;
    if (q != cudaSuccess) { err = std::string("mtp chain: ") + cudaGetErrorString(q); return -1; }
    for (int j = 0; j < chain_n_; ++j) {
        chain_tok_[j] = ((volatile int32_t*) h_out_)[j];
        chain_prob_[j] = ((volatile float*) h_prob_)[j];
    }
    for (int j = chain_n_; j < 8; ++j) { chain_tok_[j] = 0; chain_prob_[j] = 0.0f; }
    return 1;
}

bool MtpDrafter::draft_first(int T, const float* R_row, int32_t token, int64_t cell, int32_t* drafts, std::string& err,
                             float* probs, float min_p, int* n_drafts) {
    g_tally.tick();
    slot_service();
#if defined(STRATA_GPU_METAL)
    {   // the decode window's row 0 is the residual (the window that just ran)
        (void) R_row;
        std::vector<int32_t> toks((size_t) T, token);
        return draft(1, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts);
    }
#endif
    const OnDevice on_device(device_);
    const TrunkOrder trunk_order;   // STRATA_MTP_SYNC: R_row and the window are the trunk's
    // row 0 is the real pair; rows 1.. repeat it and only write cells the next round overwrites
    const int64_t HCN = g_->hc * g_->n_embd;
    // STRATA_MTP_ISOLATE=1: the rows go to the drafter's own buffer; R_row is the trunk's, so the device is synced first
    const float* const dst = isolate_ ? win_priv_ : window_R_;
    if (isolate_ && cudaDeviceSynchronize() != cudaSuccess) {
        err = "mtp: isolate: the device sync before the first residual failed";
        return false;
    }
    for (int t = 0; t < T; ++t)
        if (cudaMemcpy((void*) (dst + (size_t) t * HCN), R_row, (size_t) HCN * sizeof(float),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            err = "mtp: staging the first residual failed";
            return false;
        }
    std::vector<int32_t> toks((size_t) T, token);
    staged_ = isolate_;
    const bool ok = draft(T, toks.data(), cell, 0, drafts, err, probs, min_p, n_drafts);
    staged_ = false;
    return ok;
}

}  // namespace strata::core
