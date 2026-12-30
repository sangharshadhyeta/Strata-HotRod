// Copyright (c) 2026 Peasant Smith and the Project Maya contributors (MIT; https://github.com/mw00/project-maya, v1.1.17).
// Ported into Strata (third_party/project-maya/NOTICE.md, LICENSE); changes are in the git history of this file.
// src/ds4/ds4_main.cpp - maya-ds4: DeepSeek-V4.1-Flash on Maya.
//
//   maya-ds4 --pack <model>/maya-ds4 --ids 0,128803,... --n 16          greedy tokens after the ids
//   maya-ds4 --pack ... --ids ... --dump-logits out.f32                every position's logits (the oracle's check)
//   maya-ds4 --pack ... --serve                                       Maya's engine protocol on stdin / stdout
//
// --serve speaks what serve/server.py's StrataEngine expects: INFO lines, then `READY <context> stop`; per request
// `GEN <max_new> [key=value ...] <id,id,...>` answered by `T <id>` lines and `DONE <generated> <prompt> <prompt ms>
// <decode ms> <stop|length|cancel> 0 0 <reused> 0 0`; `STOP` ends a request early, `QUIT` the engine.  A prompt that
// continues the state (the conversation so far) reuses it; one that only shares the last prompt's start goes back to
// that prompt's end; anything else starts over.  `GENI <max_new> [keys] <file> <ids>` carries the prompt's pictures
// (the file: see read_pics); the state is shared only where the same picture sits at the same place.  With
// STRATA_DS4_SLOT_KEEP=1 the conversations are kept when another one takes the model (a slot each: the state, the
// compressed KV included), and across runs in STRATA_DS4_SLOT_DIR - so a request that does not continue the state but
// does continue a kept conversation reads only its new tokens.
// `pin=N` on a GEN marks the first N prompt tokens as a start other requests share (a system prompt and its tools): the
// read stops there for a checkpoint, so a request behind the same start - another agent - goes back to it instead of
// reading it again (also without slots).  STRATA_DS4_REUSE=0 turns every reuse off (each request reads its whole prompt).
#if defined(__APPLE__)
#include <execinfo.h>
#include <csignal>
#include <unistd.h>
#include <libproc.h>   // proc_pid_rusage: the bytes this process had the storage read (io_read_bytes)
#endif
#include "ds4_launch.h"   // ds4_dbg
#include "ds4_batch.hpp"
#include "ds4_model.hpp"
#include "ds4_penalty.hpp"   // the request's repetition / frequency / presence penalties (pure; DS4_PEN_SELFTEST)
#include "ds4_experts_rule.hpp"
#include "ds4_os.hpp"
#include "ds4_packinfo.hpp"
#include "ds4_rollback.hpp"
#include "ds4_slotmeta.hpp"
#include "strata/program/batch_read.hpp"   // --batch's read policy: ReadMode and batch_read_mode (Qwen's, shared header)
#include "strata/core/io_channel.hpp"
#include "strata/core/engine_fatal.hpp"
#include "ds4_io_selftest.hpp"
#include "ds4_standin_req.hpp"   // S14: a request's own stand-in strictness
#include "ds4_tune_selftest.hpp"
#include "ds4_lowrank.hpp"   // Q4: the low-rank copies' self-test (DS4_LOWRANK_SELFTEST)

#include <algorithm>
#include <cmath>
#include <numeric>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <csignal>
#include <filesystem>
#include <memory>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// the bytes this process had the storage read for it (Linux's /proc/self/io, macOS's rusage; -1 where there is none): the
// Monitor's disk reads a token, the experts read in place from the model's files included
long long io_read_bytes() {
#ifdef __linux__
    std::FILE* f = std::fopen("/proc/self/io", "r");
    if (f == nullptr) return -1;
    char line[128];
    long long v = -1;
    while (std::fgets(line, sizeof line, f) != nullptr)
        if (std::sscanf(line, "read_bytes: %lld", &v) == 1) break;
    std::fclose(f);
    return v;
#elif defined(__APPLE__)
    // (the same number `iotop`/Activity Monitor's "Bytes read" shows: every read the storage did for this process, the
    // page cache's misses of the experts read in place included; a page-cache hit counts no storage read, which is what
    // the 60 tps go/no-go needs)
    struct rusage_info_v4 ri;
    std::memset(&ri, 0, sizeof ri);
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t*) &ri) != 0) return -1;
    return (long long) ri.ri_diskio_bytesread;
#else
    return -1;
#endif
}

std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    const char* p = s.c_str();
    while (*p) {
        char* e = nullptr;
        const long x = std::strtol(p, &e, 10);
        if (e == p) break;
        v.push_back((int) x);
        p = e;
        while (*p == ',' || *p == ' ') ++p;
    }
    return v;
}

void usage() {
    std::fprintf(stderr,
                 "maya-ds4 --pack <model>/maya-ds4 [--gpus 0,1,...] [--max-context N] [--reserve-mib N]\n"
                 "           [--vram-experts F] [--cpu-threads N] [--expert-profile FILE|none] [--profile-readonly] [--ssd-cache GB] [--ssd-policy lru|lfu|lfulru] [--no-expert-cache] [--verbose]\n"
                 "           [--batch N (N >= 2; --serve, one GPU: N requests decode in turn, as many as the memory at start holds; the engine refuses the rest and names the largest)] [--batch-interleave-gate PCT (50) --batch-defer-pct PCT (200) --batch-quantum-ms N (0)] [--batch-context N (tokens a batch slot holds; the main one keeps --max-context)]\n"
                 "           [--tp N] [--threads on|off] [--prefill-chunk N] [--dspark on|off|none|auto] [--dspark-block N] [--dspark-conf F] [--experts N|auto]\n"
                 "           [--kv-grow (default) | --no-kv-grow (elastic K/V: unused conversation memory holds experts; STRATA_KV_GROW=0 off; docs/KV-GROW-ds.md)]\n"
                 "           [--vision on|off] [--vision-resident (--serve: keep the picture tower on the card; default: in RAM between pictures)] [--mmap-experts on|off|auto]\n"
                 "           (--ids I,J,... [--images FILE] [--n N] [--dump-logits FILE] | --serve\n"
                 "           | --encode-image FILE.rgb --size WxH --dump-image OUT\n"
                 "           | --pack-info)\n");
}

// stdin lines on a thread, so a request can see STOP while it decodes
struct Lines {
    strata::core::IoChannel& io;   // the protocol channel (stdin lines, the replies)
    explicit Lines(strata::core::IoChannel& c) : io(c) {}
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> q;
    bool eof = false;
    std::atomic<bool> stop{false};
    // --batch (batch_mode): a request line can wait in the queue while a batch window runs, so a STOP that arrives then
    // belongs to that request and is kept for it (stop_queued) instead of being cleared when the request starts
    bool batch_mode = false;
    std::atomic<bool> stop_queued{false};
    bool request_waits() const {   // (with mu held)
        for (const std::string& s : q)
            if (s.rfind("GEN", 0) == 0 || s.rfind("BGEN", 0) == 0) return true;
        return false;
    }
    bool try_next(std::string& l) {
        std::lock_guard<std::mutex> lk(mu);
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
    // --batch stage 4: a "BYIELD <slot>" line waiting in the queue is taken (the read of that slot gives way); the other lines stay
    bool take_yield(int slot) {
        std::lock_guard<std::mutex> lk(mu);
        const std::string want = "BYIELD " + std::to_string(slot);
        for (auto it = q.begin(); it != q.end(); ++it)
            if (*it == want) {
                q.erase(it);
                return true;
            }
        return false;
    }
    bool ended() {
        std::lock_guard<std::mutex> lk(mu);
        return eof && q.empty();
    }
    void start() {
        std::thread([this] {
            std::string l;
            while (io.read_line(l)) {
                if (!l.empty() && l.back() == '\r') l.pop_back();
                std::lock_guard<std::mutex> lk(mu);
                if (l == "STOP" || l.rfind("STOP ", 0) == 0) {
                    if (batch_mode && request_waits()) stop_queued.store(true);
                    else stop.store(true);
                    continue;
                }
                if (l == "QUIT") stop.store(true);
                q.push_back(l);
                cv.notify_all();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            stop.store(true);
            cv.notify_all();
        }).detach();
    }
    bool next(std::string& l) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !q.empty() || eof; });
        if (q.empty()) return false;
        l = q.front();
        q.pop_front();
        return true;
    }
    // (DS4_KV_REFRESH) a request, a STOP or the end of the input is waiting
    bool pending() {
        std::lock_guard<std::mutex> lk(mu);
        return !q.empty() || eof || stop.load();
    }
    // true when nothing arrived for `ms` milliseconds (the server is idle)
    bool quiet_for(long long ms) {
        std::unique_lock<std::mutex> lk(mu);
        return !cv.wait_for(lk, std::chrono::milliseconds(ms), [&] { return !q.empty() || eof || stop.load(); });
    }
};

// The drafts between two stats: each draft position (1st, 2nd, ..) - how often it was verified with every draft
// before it kept, and how often it was kept then
std::string per_position(const strata::ds4::Stats& s0, const strata::ds4::Stats& s1) {
    std::string pp = "per position (kept / reached):";
    for (int i = 0; i < 8; ++i) {
        const long long r = s1.draft_reached[i] - s0.draft_reached[i], k = s1.draft_kept[i] - s0.draft_kept[i];
        if (r <= 0) break;
        char b[64];
        std::snprintf(b, sizeof b, " %d: %lld/%lld %.0f%%", i + 1, k, r, 100.0 * (double) k / (double) r);
        pp += b;
    }
    return pp;
}

// Why a request whose drafter is loaded and whose spec is on drafted nothing (the solo loop's line and a batch slot's share these words).
// pen: its penalties are on (the drafted verify takes no penalty window, so the request decodes plain); rounds: the drafting rounds it ran.
std::string no_draft_reason(bool pen, long long rounds, long long produced, float conf_floor) {
    char b[256];
    if (pen) return "its penalties are on (the drafted verify does not penalise, so it decodes one token a step)";
    if (rounds == 0) {
        std::snprintf(b, sizeof b, "no drafting round ran (it ended after %lld tokens)", produced);
        return b;
    }
    std::snprintf(b, sizeof b, "%lld drafting rounds offered no draft (no draft passed the confidence floor, dspark_conf %.2f)", rounds,
                  (double) conf_floor);
    return b;
}

static std::FILE* g_round_log = nullptr;
static std::string g_round_tag;
static int g_spec_depth = 64;   // --dspark-depth: at most this many drafts a round
// --batch read policy (Qwen's flags and defaults): --batch-interleave-gate PCT (50; 0: always interleave), --batch-defer-pct PCT (200),
// --batch-quantum-ms N (0: off). docs/BATCH-ds-stage4.md, section "Qwen's piece size and interleave gate".
static int g_batch_gate_pct = 50;
static int g_batch_defer_pct = 200;
static long long g_batch_quantum_ms = 0;
static std::vector<float> g_round_conf;
static int g_round_nd = 0;

// The drafts' cut on the product of their confidences (DeepInfer's cumulative rule): a draft is verified while the chance
// that it and every draft before it are kept stays at least this - a long window whose later drafts are likely lost is
// not verified whole.  STRATA_DS4_DSPARK_CUM=F, a request's dspark_cum key; 0: off, only the floor on each draft's own
// confidence (dspark_conf).  0.5 is the default on gfx1200 / gfx1201 (RDNA4: R9700, RX 9000) only: measured on 4x R9700, DeepSeek 2.25 bpw,
// six 128-token decodes an arm in one load - 71.7 -> 76.9 tok/s (medians), the same ids.  Project Maya ran 0.5 on a Radeon 8065S (Strix Halo,
// gfx1151: +6.5% decode, the same tokens), but that is a single datapoint on a box the 0.2.7 defaults have not been tested on, so
// Strix keeps 0 until it is; the CUDA measurements in 0.2.7 had it flat, so CUDA keeps 0.  STRATA_DS4_DSPARK_CUM overrides everywhere.
float dspark_cum_default(const strata::ds4::Model& m) {
    static const char* const e = std::getenv("STRATA_DS4_DSPARK_CUM");
    return strata::ds4::dspark_cum_value(e != nullptr, e != nullptr ? (float) std::atof(e) : 0.0f, m.gpus_are_gfx12(),
                                         strata::ds4::defaults_026());
}

// One round of decoding after `tok` (the token at pos(), not fed yet): with the drafter, its drafts while their
// confidence holds (at most `room` - 1 of them), verified together; else a plain step.  `out` gets the tokens that follow
// tok (the accepted drafts, then the trunk's next), the last of them the next round's tok.
struct RoundTimes {   // DS4_ROUND_TIMES: where a decode round's time goes (ms, summed), printed at exit
    double draft = 0, verify = 0, step = 0;
    unsigned long long draft_d = 0, verify_d = 0, step_d = 0;
    long rounds = 0, spec_rounds = 0, steps = 0;
    ~RoundTimes() {
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "rounds: %ld (%ld speculative, %ld plain steps): draft %.1f ms (%.2f a round), verify %.1f ms (%.2f), plain step %.1f ms (%.2f)\n",
                         rounds, spec_rounds, steps, draft, spec_rounds ? draft / (double) spec_rounds : 0.0, verify, spec_rounds ? verify / (double) spec_rounds : 0.0,
                         step, steps ? step / (double) steps : 0.0);
        if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)
            std::fprintf(stderr, "dispatches a round: draft %.0f, verify %.0f, plain step %.0f\n", spec_rounds ? (double) draft_d / (double) spec_rounds : 0.0, spec_rounds ? (double) verify_d / (double) spec_rounds : 0.0, steps ? (double) step_d / (double) steps : 0.0);
    }
} g_rt;
#if defined(STRATA_METAL)
extern "C" unsigned long long ds4_dispatch_seq();
#endif
#if defined(STRATA_METAL)
extern "C" void ds4_timeline_gate(int);
#endif
static void tl_gate(bool open) {
#if defined(STRATA_METAL)
    static const bool only_draft = std::getenv("DS4_TL_DRAFT") != nullptr;
    if (only_draft) ds4_timeline_gate(open ? 1 : 0);
#endif
}
static unsigned long long rt_seq() {
#if defined(STRATA_METAL)
    return ds4_dispatch_seq();
#else
    return 0;
#endif
}
static double rt_now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
bool round(strata::ds4::Model& m, int tok, int room, bool spec, float conf_min, float temperature, float top_p, int top_k,
           float min_p, unsigned long long seed, unsigned long long& counter, std::vector<int>& out, int& offered,
           int& accepted, std::string& err, float cum_min = -1.0f,
           const strata::ds4::penalty::Params* pen = nullptr, const std::vector<int32_t>* pen_hist = nullptr) {
    out.clear();
    offered = accepted = 0;
    if (spec && room > 1 && m.draft_block() > 0) {
        std::vector<int> drafts;
        std::vector<float> conf;
        ++g_rt.rounds;
        static const bool tl_init = (tl_gate(false), true);
        (void) tl_init;
        tl_gate(true);
        const double rt0 = rt_now();
        const unsigned long long rs0 = rt_seq();
        if (!m.draft(tok, drafts, conf, err, temperature, top_p, top_k, min_p, seed, counter)) return false;
        g_rt.draft += rt_now() - rt0;
        tl_gate(false);
        g_rt.draft_d += rt_seq() - rs0;
        g_round_conf = conf;
        g_round_nd = (int) drafts.size();
        int keep = 0;
        if (cum_min < 0) cum_min = dspark_cum_default(m);
        float cum = 1.0f;
        while (keep < (int) drafts.size() && keep < room - 1 && keep < g_spec_depth && conf[(size_t) keep] >= conf_min &&
               (cum *= conf[(size_t) keep]) >= cum_min)
            ++keep;
        if (keep > 0) {
            drafts.resize((size_t) keep);
            int acc = 0, next = -1;
            const double rt1 = rt_now();
            const unsigned long long rs1 = rt_seq();
            if (!m.verify(tok, drafts, temperature, top_p, top_k, min_p, seed, counter, acc, next, err)) return false;
            g_rt.verify += rt_now() - rt1;
            g_rt.verify_d += rt_seq() - rs1;
            ++g_rt.spec_rounds;
            if (g_round_log != nullptr) {   // DS4_ROUND_LOG: tag, drafts offered, accepted, the confidences
                std::fprintf(g_round_log, "%s\t%d\t%d", g_round_tag.c_str(), keep, acc);
                for (int i = 0; i < keep; ++i) std::fprintf(g_round_log, "\t%.4f", g_round_conf[(size_t) i]);
                std::fprintf(g_round_log, "\n");
            }
            counter += (unsigned long long) acc + 1;
            for (int i = 0; i < acc; ++i) out.push_back(drafts[(size_t) i]);
            out.push_back(next);
            offered = keep;
            accepted = acc;
            return true;
        }
    }
    const double rt2 = rt_now();
    const unsigned long long rs2 = rt_seq();
    if (!m.step(tok, true, err)) return false;
    if (pen != nullptr && pen->active() && pen_hist != nullptr) {   // the request's penalties: this pick's window, the history with the token just fed
        std::vector<int32_t> win((size_t) pen->last_n);
        strata::ds4::penalty::window_row(*pen_hist, pen->last_n, win.data());
        out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++, pen, win.data()));
    } else
        out.push_back(m.sample(temperature, top_p, top_k, min_p, seed, counter++));
    g_rt.step += rt_now() - rt2;
    g_rt.step_d += rt_seq() - rs2;
    ++g_rt.steps;
    return true;
}

struct Req {
    long long max_new = 0;
    float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
    int top_k = 64;
    unsigned long long seed = 0;
    int spec = -1;          // spec=0|1: this request drafts or not (-1: as the engine was started)
    float conf = -1.0f;     // dspark_conf=F: the drafts' confidence floor for this request (-1: the engine's)
    long long pin = 0;      // pin=N: the first N prompt tokens are a start other requests share (a system prompt and its
                            // tools): the state at N is kept as a checkpoint, so another agent behind the same start
                            // goes back to it instead of reading it again
    float cum = -1.0f;      // dspark_cum=F: the cut on the product of the confidences (-1: the engine's, dspark_cum_default)
    // S14: standin_floor=N / standin_mult=F: this request's stand-in strictness (the first rank a stand-in may replace; a factor on the budget),
    // bounded by STRATA_REQ_STANDIN_MIN_FLOOR / _MAX_MULT; absent = the engine's own (today's behaviour).  Never read from the prompt.
    int standin_floor = strata::ds4::standin_req::kAbsent;
    float standin_mult = strata::ds4::standin_req::kMultAbsent;
    // penalty_repeat / penalty_freq / penalty_present / penalty_last_n (the Qwen engine's keys, the same names): the window and the
    // penalties of this request, off by default; pen_from=N: a continued request whose reply began at prompt token N.  See ds4_penalty.hpp.
    strata::ds4::penalty::Params pen;
    long long pen_from = -1;
    std::string file;   // GENI: the pictures
    std::vector<int> ids;
};

// A prompt's picture: where its span starts, its pixels (the server's resize: RGB rows, both sides multiples of the
// patch size), a hash of them; once encoded, its span's rows
struct Pic {
    int64_t start = 0;
    int width = 0, height = 0;
    uint64_t hash = 0;
    size_t len = 0;   // the span (0: not known yet)
    std::vector<uint8_t> rgb;
};

namespace {
// After a fatal GPU error (an illegal memory access, a launch failure, a hardware exception) the device context is gone: every later
// CUDA / HIP call of this process fails, so an engine that keeps serving only turns each request into an error until someone restarts
// it (#4350, an unattended agent loop is dead).  The engine says so on stdout and exits; the server starts it again on the next
// request, like any engine death, and fails only the request in flight with a 503 (retryable).
bool gpu_fatal_text(const std::string& e) {
    static const char* const k[] = {"illegal memory access", "unspecified launch failure", "hardware exception", "illegal instruction",
                                    "misaligned address", "device-side assert", "uncorrectable ECC", "launch timed out",
                                    "launch failure", "device lost", "ERROR_DEVICE_LOST"};
    for (const char* w : k)
        if (e.find(w) != std::string::npos) return true;
    return false;
}
[[noreturn]] void die_gpu_fatal(const std::string& e, strata::core::IoChannel& io) {
    std::fprintf(stderr, "ds4: fatal GPU error (%s): the GPU context cannot be used again, so the engine ends and the server starts it again\n",
                 e.c_str());
    std::fflush(stderr);
    io.printf("ERR fatal GPU error: %s\n", e.c_str());
    io.flush();
    // (not a clean unwind: freeing device memory on a dead context can hang, as the Qwen engine's #224 exit knows)
    if (strata::core::engine_fatal(3, strata::core::FatalCall::QuickExit)) strata::core::engine_park();
}
// DS4_INJECT_FATAL=N (a test hook, off when unset): the Nth GEN request fails with the text of a real fatal error, taking the same path
bool inject_fatal_now() {
    static const long n = [] { const char* v = std::getenv("DS4_INJECT_FATAL"); return v != nullptr ? std::atol(v) : 0L; }();
    static long seen = 0;
    if (!(n > 0 && ++seen == n)) return false;
    // DS4_INJECT_FATAL_ONCE=<file>: fires once across restarts (the file is made when it fires; while it exists nothing is injected)
    if (const char* f = std::getenv("DS4_INJECT_FATAL_ONCE"); f != nullptr && *f) {
        if (std::FILE* t = std::fopen(f, "rb")) { std::fclose(t); return false; }
        if (std::FILE* t = std::fopen(f, "wb")) std::fclose(t);
    }
    return true;
}
}  // namespace

// GENI's file: int32 'DSI1', int32 count, then per picture int64 start, int32 width, int32 height and its
// height x width x 3 RGB bytes, in prompt order
bool read_pics(const std::string& path, std::vector<Pic>& v, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open the pictures' file " + path;
        return false;
    }
    char magic[4] = {};
    int32_t n = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "DSI1", 4) == 0 && std::fread(&n, 4, 1, f) == 1 &&
              n >= 0 && n <= 4096;
    for (int i = 0; ok && i < n; ++i) {
        Pic p;
        int32_t wh[2] = {};
        ok = std::fread(&p.start, 8, 1, f) == 1 && std::fread(wh, 4, 2, f) == 2 && wh[0] > 0 && wh[1] > 0 &&
             (int64_t) wh[0] * wh[1] <= (64 << 20);
        if (!ok) break;
        p.width = wh[0], p.height = wh[1];
        p.rgb.resize((size_t) p.width * p.height * 3);
        ok = std::fread(p.rgb.data(), 1, p.rgb.size(), f) == p.rgb.size();
        uint64_t h = 1469598103934665603ull;   // FNV-1a over the size and the pixels
        for (int32_t x : wh)
            for (int b = 0; b < 4; ++b) h = (h ^ (uint8_t) (x >> (8 * b))) * 1099511628211ull;
        for (uint8_t b : p.rgb) h = (h ^ b) * 1099511628211ull;
        p.hash = h;
        v.push_back(std::move(p));
    }
    std::fclose(f);
    if (!ok) err = path + ": not a pictures' file (DSI1)";
    return ok;
}

// the encoded spans, the latest few (a conversation sends its pictures with every turn)
struct SpanCache {
    std::deque<std::pair<uint64_t, std::shared_ptr<const std::vector<uint16_t>>>> q;
    std::shared_ptr<const std::vector<uint16_t>> get(strata::ds4::Model& m, const Pic& p, std::string& err) {
        for (size_t i = 0; i < q.size(); ++i)
            if (q[i].first == p.hash) {
                auto r = q[i].second;
                q.erase(q.begin() + (long) i);
                q.emplace_front(p.hash, r);
                return r;
            }
        auto rows = std::make_shared<std::vector<uint16_t>>();
        if (!m.encode_image(p.rgb.data(), p.width, p.height, *rows, err)) return nullptr;
        q.emplace_front(p.hash, rows);
        if (q.size() > 8) q.pop_back();
        return rows;
    }
};

// A penalty value the engine cannot use (not finite, or a penalty_repeat of 0 or less): the penalty stays off and the first one is
// said on stderr; the rest are not reported (once per process).
static void pen_reject(const std::string& key, const std::string& val) {
    static bool said = false;
    if (said) return;
    said = true;
    std::fprintf(stderr, "ds4: request: %s '%s' is not a usable penalty (a finite number; penalty_repeat above 0): ignored, that penalty stays off (later ones are not reported)\n",
                 key.c_str(), val.c_str());
}

bool parse_gen(const std::string& line, Req& r, bool geni) {
    const char* p = line.c_str() + (geni ? 5 : 4);
    char* e = nullptr;
    r.max_new = std::strtoll(p, &e, 10);
    if (e == p) return false;
    p = e;
    for (;;) {
        while (*p == ' ') ++p;
        const char* s = p;
        while (*p && *p != ' ') ++p;
        if (p == s) break;
        const std::string tok(s, (size_t) (p - s));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos && geni && r.file.empty()) {
            r.file = tok;
            continue;
        }
        if (eq == std::string::npos) {
            r.ids = parse_ids(tok);
            break;
        }
        const std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
        if (k == "temperature") r.temperature = std::strtof(v.c_str(), nullptr);
        else if (k == "top_p") r.top_p = std::strtof(v.c_str(), nullptr);
        else if (k == "top_k") r.top_k = std::atoi(v.c_str());
        else if (k == "min_p") r.min_p = std::strtof(v.c_str(), nullptr);
        else if (k == "seed") r.seed = std::strtoull(v.c_str(), nullptr, 10);
        else if (k == "spec") r.spec = std::atoi(v.c_str()) != 0;
        else if (k == "dspark_conf") r.conf = std::strtof(v.c_str(), nullptr);
        else if (k == "pin") r.pin = std::atoll(v.c_str());
        else if (k == "dspark_cum" || k == "spec_cum") r.cum = std::strtof(v.c_str(), nullptr);
        else if (k == "penalty_last_n") r.pen.last_n = strata::ds4::penalty::window_len(std::atoll(v.c_str()));
        else if (k == "penalty_repeat" || k == "penalty_freq" || k == "penalty_present") {
            const float x = std::strtof(v.c_str(), nullptr);
            const bool ok = k == "penalty_repeat" ? strata::ds4::penalty::usable_repeat(x) : strata::ds4::penalty::usable_additive(x);
            if (!ok) pen_reject(k, v);
            else if (k == "penalty_repeat") r.pen.repeat = x;
            else if (k == "penalty_freq") r.pen.freq = x;
            else r.pen.present = x;
        } else if (k == "pen_from") r.pen_from = std::atoll(v.c_str());
        else if (k == "standin_floor") {   // (S14: a value that is not a whole number leaves the engine's own setting, and says so)
            int f = 0;
            if (strata::ds4::standin_req::parse_int(v, 0, 1000000, f)) r.standin_floor = f;
            else std::fprintf(stderr, "ds4: request: standin_floor '%s' is not a whole number of 0 or more: ignored (the engine's own setting)\n", v.c_str());
        } else if (k == "standin_mult") {
            float m = 0.0f;
            if (strata::ds4::standin_req::parse_real(v, m) && m >= 0.0f) r.standin_mult = m;
            else std::fprintf(stderr, "ds4: request: standin_mult '%s' is not a number of 0 or more: ignored (the engine's own setting)\n", v.c_str());
        }
    }
    return !r.ids.empty() && (!geni || !r.file.empty());
}

int serve(strata::ds4::Model& m, const std::string& eos_list, bool spec, float conf_min, const std::string& pack, strata::core::IoChannel& io) {
    std::vector<int> eos = parse_ids(eos_list);
    const bool batched = m.batch_slots() > 0;
    // --batch N: the N slots are states 0 .. N-1 and the main state is N (0 without batch, where nothing below reads a slot)
    const int nslots = batched ? m.batch_slots() : 0;
    const int main_st = strata::ds4::batch::main_state(nslots);
    // (bs has one entry even without batch: the code below reads bs[0] as "the first slot", inactive)
    const int nb = std::max(1, nslots);
    const auto any_active = [&](const auto& slots) {
        for (const auto& s : slots)
            if (s.active) return true;
        return false;
    };
    for (const std::string& l : m.info_lines()) io.printf("%s\n", l.c_str());
    if (batched) {   // batch_cells: only where a batch slot is smaller than the main state (the server then runs longer requests
        // solo).  slot_cache=0: a slot's state is not copied back to the main one, so the server leaves a request in its slot
        m.select_slot(0);
        const long long cells = (long long) m.max_context();
        m.select_slot(main_st);
        // batch_max: the most slots the memory free at start takes (Model::load computed it; the server offers values up to it)
        io.printf("INFO batch_slots=%d slot_cache=0 batch_groups=1 batch_max=%lld%s\n", m.batch_slots(), m.batch_fit_slots(),
                    cells < (long long) m.max_context() ? (" batch_cells=" + std::to_string(cells)).c_str() : "");
    }
    io.printf("READY %lld stop\n", (long long) m.max_context());
    io.flush();
    std::fprintf(stderr, "maya ds4 serve: GEN <max_new> [keys] <ids>; GENI <max_new> [keys] <pictures> <ids>; STOP, QUIT\n");
    Lines in(io);
    in.batch_mode = batched;
    in.start();
    std::string line;
    unsigned long long counter = 0;
    // DS4_ROLLBACK=1 / STRATA_ROLLBACK=1 (opt-in, default off; docs/ROLLBACK-ds.md): on a stand-in brake the request is rewound to a restore point
    // before its first flip and decoded on with the tighter budget; its output is held back kHoldTokens positions so the client never gets rewound text.
    // Off: one branch per token below, no allocation, no hold-back.
    bool rb_on = false;
    {
        const char* v = std::getenv("DS4_ROLLBACK");
        if (v == nullptr) v = std::getenv("STRATA_ROLLBACK");
        if (v != nullptr && std::atoi(v) != 0) {
            std::string why;
            if (m.rollback_arm(why)) {
                rb_on = true;
                std::fprintf(stderr, "ds4 serve: rollback: ON (opt-in): a restore point every %lld tokens (the newest %zu and the request's start, %.1f MB each, "
                                     "host RAM), %lld tokens held back; the tuner also brakes on %d flips in %d positions\n",
                             (long long) strata::ds4::rb::kStepTokens, strata::ds4::rb::kRingSize, (double) m.rollback_point_bytes() / 1048576.0,
                             (long long) strata::ds4::rb::kHoldTokens, 3, 64);
            } else {
                std::fprintf(stderr, "ds4 serve: rollback: refused (%s); requests run as without it\n", why.c_str());
            }
        }
    }
    std::vector<Pic> held;   // the pictures the state holds (start, hash, span)
    // --batch: the pictures a state holds belong to that state. `held` is the running state's list; the others wait in held_of
    // (a slot's pictures are its own conversation's, so a request in another slot must not compare or clear them).
    std::vector<std::vector<Pic>> held_of(strata::ds4::batch::states(nslots));   // one list per state (N slots and the main one)
    int held_owner = main_st;   // (the state `held` belongs to)
    SpanCache spans;
    const int img_tok = m.image_token();
    // CONVERSATION SLOTS: a request that does not continue the conversation in the model first sets that one aside
    // (Model::slot_save: its window rings, the compressors' partial groups and every source's compressed KV and index
    // keys), then takes back the kept conversation this prompt does continue (slot_load) - chats, and an agent's side
    // requests, that interleave no longer re-read each other's prompts (70k and 185k tokens alternating: 75-200 s a
    // switch at ~930 tok/s).  STRATA_DS4_SLOT_KEEP=1 turns them on and keeps them across runs, in STRATA_DS4_SLOT_DIR
    // (default <pack>/slots): a slot is a .bin (the state) and a .meta (this model's identity, the conversation's
    // tokens and its size), both written under a temporary name first; a slot whose .meta is missing, foreign or does
    // not match its file, or unused for STRATA_DS4_SLOT_DAYS (7) days, is removed at start.  STRATA_DS4_SLOT_CAP (4) is
    // the conversations kept in RAM; past it the least recently used is written to the folder and read back from there
    // (RAM first, the folder past the cap), and the engine's end writes the ones in RAM to the folder, so the next run
    // reads on from them.  STRATA_DS4_SLOT_GB (16) caps the folder's .bin files: at start, and after every write, the
    // folder's least recently used conversation is removed while they are over it (never the one just written, so a
    // conversation bigger than the cap stays).  STRATA_DS4_SLOT_MIN (1024) is the shortest conversation set aside (a
    // shorter one is read again in about the time its slot would take).  Text only: a conversation that holds pictures
    // is not set aside, and a prompt with pictures takes none back.
    const auto env_num = [](const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; };
    // (--batch: a kept conversation is a state's own (slot_save / slot_load act on the selected state), so the set-aside and the take run
    //  in the request path on the state the prompt is read into: the main state or the admission's slot. Per state, not shared.)
    const bool slot_keep = std::getenv("STRATA_DS4_SLOT_KEEP") != nullptr && std::atoi(std::getenv("STRATA_DS4_SLOT_KEEP")) != 0;
    const bool reuse = std::getenv("STRATA_DS4_REUSE") == nullptr || std::atoi(std::getenv("STRATA_DS4_REUSE")) != 0;
    int slot_max = slot_keep ? std::max(0, (int) env_num("STRATA_DS4_SLOT_CAP", 4)) : 0;
    const size_t slot_min = (size_t) std::max(1.0, env_num("STRATA_DS4_SLOT_MIN", 1024));
    const double slot_days = env_num("STRATA_DS4_SLOT_DAYS", 7);
    const uint64_t slot_budget = (uint64_t) (env_num("STRATA_DS4_SLOT_GB", 16) * 1073741824.0);
    namespace fs = std::filesystem;
    std::filesystem::path slot_dir;
    struct Slot {
        std::vector<int32_t> tokens;
        std::string path;                            // empty: the state is in data (RAM)
        uint64_t bytes = 0, used = 0;
        std::shared_ptr<std::vector<uint8_t>> data;   // the RAM slot's bytes (null: a file slot)
        std::vector<int64_t> cks;                     // the positions short of its end it can be taken back at
    };
    std::vector<Slot> slots;
    uint64_t slot_clock = 0, slot_seq = 0;
    const std::string slot_identity = m.slot_identity();
    const auto note = [&](const std::string& msg) {
        std::fprintf(stderr, "ds4 slots: %s\n", msg.c_str());
        io.printf("NOTE sessions: %s\n", msg.c_str());
        io.flush();
    };
    const auto gb = [](uint64_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f GB", (double) b / 1e9);
        return std::string(s);
    };
    const auto meta_of = [](const std::string& bin) { return bin.substr(0, bin.size() - 4) + ".meta"; };
    const auto meta_write = [&](const std::string& path, const std::vector<int32_t>& toks, uint64_t bytes,
                                const std::vector<int64_t>& cks) -> bool {
        return strata::ds4::slotmeta::write(path, slot_identity, toks, bytes, cks);
    };
    // a .meta of this model -> its tokens and the slot's size (false: foreign, damaged or not this model's)
    const auto meta_read = [&](const std::string& path, std::vector<int32_t>& toks, uint64_t& bytes,
                               std::vector<int64_t>& cks) -> bool {
        return strata::ds4::slotmeta::read(path, slot_identity, m.max_context(), toks, bytes, cks);
    };
    const auto slot_age_days = [](const std::string& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        if (ec) return 1e9;
        return std::chrono::duration<double>(fs::file_time_type::clock::now() - t).count() / 86400.0;
    };
    const auto slot_drop = [&](size_t i) {
        if (slots[i].data)   // a RAM slot: its buffer simply dies
            slots[i].data.reset();
        else {
            std::error_code ec;
            std::filesystem::remove(slots[i].path, ec);
            std::filesystem::remove(meta_of(slots[i].path), ec);
        }
        slots.erase(slots.begin() + (long) i);
    };
    const auto slot_count = [&](int& ram, int& disk) {
        ram = disk = 0;
        for (const Slot& s : slots) (s.data ? ram : disk) += 1;
    };
    // the folder's conversations (their .bin; a .meta beside each is a few KB: identity and tokens)
    const auto slot_folder_bytes = [&]() {
        uint64_t total = 0;
        std::error_code ec;
        for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {
            const std::string fn = de.path().filename().string();
            if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0) {
                const uint64_t bytes = (uint64_t) std::filesystem::file_size(de.path(), ec);
                if (!ec) total += bytes;
            }
        }
        return total;
    };
    // the folder over STRATA_DS4_SLOT_GB: its least recently used conversation goes first, and never `keep` (the one just
    // written), so a conversation bigger than the cap stays
    const auto slot_trim = [&](const std::string& keep) {
        const uint64_t before = slot_folder_bytes();
        size_t dropped = 0;
        while (slot_folder_bytes() > slot_budget) {
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (!slots[i].data && slots[i].path != keep && (lru == SIZE_MAX || slots[i].used < slots[lru].used))
                    lru = i;
            if (lru == SIZE_MAX) break;
            slot_drop(lru);
            ++dropped;
        }
        if (dropped > 0) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "the folder held %s (over STRATA_DS4_SLOT_GB, %s): %zu least recently used "
                          "conversation(s) removed, %s left", gb(before).c_str(), gb(slot_budget).c_str(), dropped,
                          gb(slot_folder_bytes()).c_str());
            note(msg);
        }
    };
    // a RAM slot into the folder (its bytes, then its .meta); false: not written (its bytes go, then)
    const auto slot_write_file = [&](Slot& s) -> bool {
        std::error_code ec;
        const auto space = std::filesystem::space(slot_dir, ec);
        if (!ec && space.available < ((uint64_t) 8 << 30)) {   // (8 GB free, the GLM engine's guard)
            std::fprintf(stderr, "ds4 slots: under 8 GB free in %s - the conversation is not written\n",
                         slot_dir.string().c_str());
            return false;
        }
        const auto stamp = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string path =
            (slot_dir / ("slot-" + std::to_string(stamp) + "-" + std::to_string(++slot_seq) + ".bin")).string();
        {
            std::ofstream f(path + ".tmp", std::ios::binary | std::ios::trunc);
            f.write((const char*) s.data->data(), (std::streamsize) s.data->size());
            f.close();   // (the close is checked too: a full disk can fail there)
            if (!f) {
                std::filesystem::remove(path + ".tmp", ec);
                std::fprintf(stderr, "ds4 slots: writing %s.tmp failed (disk full?)\n", path.c_str());
                return false;
            }
        }
        fs::rename(path + ".tmp", path, ec);
        if (ec || !meta_write(meta_of(path), s.tokens, s.data->size(), s.cks)) {
            std::filesystem::remove(path + ".tmp", ec);
            std::filesystem::remove(path, ec);
            std::fprintf(stderr, "ds4 slots: writing %s failed\n", path.c_str());
            return false;
        }
        s.path = path;
        s.bytes = s.data->size();
        s.data.reset();
        slot_trim(path);   // (the folder over its cap: the least recently used conversation goes, not this one)
        return true;
    };
    // the conversation in the model into a slot (the state is lost otherwise: another one takes the model)
    const auto slot_put = [&](const char* why) {
        if (slot_max <= 0) return;
        const std::vector<int32_t>& t = m.tokens();
        if (t.size() < slot_min) return;   // (a fresh engine's 0-token state is no conversation: nothing to set aside)
        const auto t0 = std::chrono::steady_clock::now();
        auto buf = std::make_shared<std::vector<uint8_t>>();
        std::string e;
        const uint64_t bytes = m.slot_save(*buf, e);   // (a state unchanged since it was taken refuses here: nothing
        if (bytes == 0) {                             // changes, its slot stays)
            if (e != "it is already set aside")
                std::fprintf(stderr, "ds4 slots: setting the conversation aside failed (%s) - it is read from token 0 "
                                     "when it comes back\n", e.c_str());
            return;
        }
        for (size_t i = slots.size(); i-- > 0;)   // an earlier state of this conversation is superseded
            if (slots[i].tokens.size() <= t.size() && std::equal(slots[i].tokens.begin(), slots[i].tokens.end(), t.begin()))
                slot_drop(i);
        slots.push_back({t, "", bytes, ++slot_clock, nullptr, m.check_positions()});
        slots.back().data = buf;
        while (true) {   // past the cap: the least recently used conversation in RAM to the folder, or gone
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            if (ram <= slot_max) break;
            size_t lru = SIZE_MAX;
            for (size_t i = 0; i < slots.size(); ++i)
                if (slots[i].data && (lru == SIZE_MAX || slots[i].used < slots[lru].used)) lru = i;
            if (lru == SIZE_MAX) break;
            if (!slot_write_file(slots[lru])) slot_drop(lru);
        }
        int ram = 0, disk = 0;
        slot_count(ram, disk);
        char msg[256];
        std::snprintf(msg, sizeof msg, "saved a %zu-token conversation%s (%s in RAM in %.1f s); %d in RAM, %d in %s",
                      t.size(), why, gb(bytes).c_str(),
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), ram, disk,
                      slot_dir.string().c_str());
        note(msg);
    };
    // the kept conversation this prompt shares the most of - past `floor` tokens, what the model itself can go back
    // to - back in the model: the tokens it covers (0: none).  A conversation the prompt continues whole comes back
    // whole (`whole`); one it leaves part way - a retried prompt, a history the client renders again without the
    // earlier reasoning - comes back at its latest checkpoint the prompt still agrees with (the end of a prompt, the
    // position before it, the anchor where its run of continued prompts began).
    const auto slot_take = [&](const std::vector<int>& prompt, size_t floor, bool& whole) -> size_t {
        whole = false;
        if (slot_max <= 0 || prompt.size() < 2) return 0;
        std::vector<strata::ds4::slotmeta::Cand> cands;
        for (const Slot& sl : slots) cands.push_back({&sl.tokens, &sl.cks});
        size_t len = 0;
        const size_t best = strata::ds4::slotmeta::pick(cands, prompt, floor, &len);
        if (best == SIZE_MAX) return 0;
        const size_t whole_len = slots[best].tokens.size();
        const auto t0 = std::chrono::steady_clock::now();
        const bool ram = slots[best].data != nullptr;
        std::string e;
        bool back = false;
        if (ram) back = m.slot_load(slots[best].data->data(), slots[best].data->size(), (int64_t) whole_len, e);
        else {
            std::ifstream f(slots[best].path, std::ios::binary);
            std::vector<uint8_t> file;
            if (f) {
                f.seekg(0, std::ios::end);
                const std::streamoff n = f.tellg();
                f.seekg(0, std::ios::beg);
                if (n > 0) {
                    file.resize((size_t) n);
                    if (f.read((char*) file.data(), n))
                        back = m.slot_load(file.data(), file.size(), (int64_t) whole_len, e);
                    else e = "reading " + slots[best].path + " failed";
                } else e = slots[best].path + " is empty";
            } else e = "cannot read " + slots[best].path;
        }
        if (!back) {
            note("taking a conversation back failed (" + (e.empty() ? std::string("it did not load") : e) +
                 ") - reading its prompt again");
            slot_drop(best);
            return 0;
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            note("going back to token " + std::to_string(len) + " of a kept conversation failed - reading its prompt again");
            m.reset();
            return 0;
        }
        whole = len == whole_len;
        slots[best].used = ++slot_clock;
        if (!ram) {   // its age counts from its last use (a file slot's only)
            std::error_code ec;
            fs::last_write_time(meta_of(slots[best].path), fs::file_time_type::clock::now(), ec);
        }
        char msg[256];
        std::string part;
        if (!whole) part = " at token " + std::to_string(len) + " of " + std::to_string(whole_len);
        std::snprintf(msg, sizeof msg, "took back a %zu-token conversation%s from %s (%.1f s); %zu new tokens to read",
                      len, part.c_str(), ram ? "RAM" : "the folder",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      prompt.size() - len);
        note(msg);
        return len;
    };
    if (slot_max > 0) {
        slot_dir = std::getenv("STRATA_DS4_SLOT_DIR") ? std::filesystem::path(std::getenv("STRATA_DS4_SLOT_DIR"))
                                                      : std::filesystem::path(pack) / "slots";
        std::error_code ec;
        std::filesystem::create_directories(slot_dir, ec);
        if (!std::filesystem::is_directory(slot_dir, ec)) {
            std::fprintf(stderr, "ds4 slots: %s is not writable - conversations are not set aside\n",
                         slot_dir.string().c_str());
            slot_max = 0;
        } else {
            struct Found {
                std::string bin;
                std::vector<int32_t> toks;
                uint64_t bytes;
                std::vector<int64_t> cks;
                fs::file_time_type t;
            };
            std::vector<Found> found;
            size_t refused = 0;
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a previous run's slots
                const std::string fn = de.path().filename().string(), p = de.path().string();
                if (fn.rfind("slot-", 0) != 0) continue;
                const bool is_bin = fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0;
                const bool is_meta = fn.size() > 10 && fn.compare(fn.size() - 5, 5, ".meta") == 0;
                if (!is_bin && !is_meta) {   // a .tmp an interrupted write left
                    std::filesystem::remove(de.path(), ec);
                    continue;
                }
                if (!is_meta) continue;      // a .bin is judged by its .meta
                const std::string bin = p.substr(0, p.size() - 5) + ".bin";
                Found fd{bin, {}, 0, {}, fs::last_write_time(de.path(), ec)};
                const uint64_t have = fs::exists(bin, ec) ? (uint64_t) fs::file_size(bin, ec) : 0;
                if (meta_read(p, fd.toks, fd.bytes, fd.cks) && have == fd.bytes && fd.bytes > 0 && slot_age_days(p) <= slot_days)
                    found.push_back(std::move(fd));
                else {
                    ++refused;
                    std::filesystem::remove(p, ec);
                    std::filesystem::remove(bin, ec);
                }
            }
            for (const auto& de : std::filesystem::directory_iterator(slot_dir, ec)) {   // a .bin without its .meta
                const std::string p = de.path().string(), fn = de.path().filename().string();
                if (fn.rfind("slot-", 0) == 0 && fn.size() > 9 && fn.compare(fn.size() - 4, 4, ".bin") == 0 &&
                    !fs::exists(meta_of(p), ec))
                    std::filesystem::remove(de.path(), ec);
            }
            std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.t < b.t; });
            uint64_t total = 0;
            for (auto& fd : found) {
                total += fd.bytes;
                slots.push_back({std::move(fd.toks), fd.bin, fd.bytes, ++slot_clock, nullptr, std::move(fd.cks)});
            }
            std::string msg = "folder " + slot_dir.string() + ": " + std::to_string(slots.size()) +
                              " conversation(s) kept from earlier runs (" + gb(total) + ")";
            if (refused) msg += ", " + std::to_string(refused) + " not this model's or incomplete - removed";
            note(msg);
            slot_trim("");   // (the folder over STRATA_DS4_SLOT_GB: the least recently used conversation goes first)
        }
    }
    if (slot_max > 0) {
#if !defined(_WIN32)
        // (the server ends the engine with QUIT and waits for it; a SIGTERM to the whole process group - systemd
        // stopping a service, a supervisor killing the server's group - must not end it mid-write, and a server that
        // is already gone must not end it with SIGPIPE when it writes its last lines)
        std::signal(SIGTERM, SIG_IGN);
        std::signal(SIGINT, SIG_IGN);
        std::signal(SIGPIPE, SIG_IGN);
#endif
    }
    // --batch (docs/BATCH-ds-stage2.md): a slot that is decoding.  Its conversation's state is the model's slot of the same
    // number; here: the token picked and not fed yet, and the request's own sampling.
    struct BSlot {
        bool active = false, stop = false;
        int x = 0;
        long long produced = 0, max_new = 0;
        float temperature = 0.0f, top_p = 1.0f, min_p = 0.0f;
        int top_k = 64;
        unsigned long long seed = 0, counter = 0;
        double t0 = 0;
        // the request's own stand-in strictness (standin_floor / standin_mult), put on the engine's stand-in block for this slot's step only
        int standin_floor = strata::ds4::standin_req::kAbsent;
        float standin_mult = strata::ds4::standin_req::kMultAbsent;
        // the request's penalties and its history (the same window the solo path keeps: the prompt's last token on, then each emitted token)
        strata::ds4::penalty::Params pen;
        std::vector<int32_t> pen_seq, pen_win;
        // DS4_ROLLBACK for this slot (the solo loop's rules, per slot): the restore points of the request (the state's own ring holds
        // them), the hold-back of its output, its rewinds and the tokens they regenerated
        bool rb = false;
        strata::ds4::rb::HoldBack hold;
        struct RbPt {
            int64_t tag;
            int tok;
            unsigned long long counter;
            size_t pen_len;
        };
        std::vector<RbPt> rbaux;
        int rewinds = 0;
        long long regen = 0;
        // the DSpark drafter for this slot (the solo loop's per-request keys): its turns are rounds (drafts from the state's own drafter,
        // verified on the state's rows), `cool` after a round without drafts (the solo loop's rule), and the drafts' counts
        bool spec = false, cool = false;
        float conf = -1.0f, cum = -1.0f;
        long long d_off = 0, d_acc = 0;
        long long spec_rounds = 0;   // the drafting rounds this request ran (no_draft_reason's words when none drafted)
        // the admission's own figures (its prompt read), for the request's summary line printed at its BDONE
        size_t ad_prompt = 0, ad_reused = 0;
        double ad_read_ms = 0;
    };
    std::vector<BSlot> bs(nb);   // one per batch slot (N; one inactive entry without batch)
    // the request's summary line (the server reads "prompt ... generated in ... (tok/s)" from it). A rate only when `rate`: a
    // batch request's decode is its slot's, and one token has no span to take a rate from (the figure was 8514 tok/s in 0 ms)
    const auto summary_line = [&](size_t plen, size_t reused, double read_ms, long long gen, double gen_ms, bool rate) {
        const auto& s = m.stats();
        std::fprintf(stderr,
                     "maya ds4 serve: prompt %zu tokens = %zu reused + %zu read in %.0f ms (%.1f tok/s), %lld generated "
                     "in %.0f ms",
                     plen, reused, plen - reused, read_ms,
                     read_ms > 0 ? 1000.0 * (double) (plen - reused) / read_ms : 0.0, gen, gen_ms);
        if (rate) std::fprintf(stderr, " (%.2f tok/s)", gen_ms > 0 ? 1000.0 * (double) gen / gen_ms : 0.0);
        std::fprintf(stderr, "; CPU lane %.1f%% of the experts\n", s.experts ? 100.0 * (double) s.cpu_experts / (double) s.experts : 0.0);
    };
    // --batch read policy measures (Qwen's, docs/BATCH-ds-stage4.md): a decode window's time per decoding row, alone (no read running)
    // and beside a read, by the rows decoding (1 or 2); a prompt read's speed in tokens per ms, alone and with windows between its pieces;
    // and the generated length (the policy's estimate of what a slot still has to decode)
    struct Avg {
        double v = 0;
        bool have = false;
        void add(double x) {
            v = have ? 0.7 * v + 0.3 * x : x;
            have = true;
        }
    };
    std::vector<Avg> dec_alone(nb + 1), dec_beside(nb + 1);   // by the rows decoding (1 .. N)
    Avg pf_alone, pf_beside;
    double len_ewma = 0;
    long long gate_skipped = 0;
    const auto bdone = [&](int b, const char* fin) {
        if (bs[b].rb && std::strcmp(fin, "nonfinite") != 0) {   // (the request's end: every held token goes out, as the solo loop's end does)
            int t = 0;
            while (bs[b].hold.next_flush(t)) io.printf("BT %d %d\n", b, t);
        }
        io.printf("BDONE %d %lld %s %.1f\n", b, bs[b].produced, fin, now_ms() - bs[b].t0);
        if (bs[b].ad_prompt > 0) {   // (the request's real figures: its read as admitted, its decode as this slot ran)
            summary_line(bs[b].ad_prompt, bs[b].ad_reused, bs[b].ad_read_ms, bs[b].produced, now_ms() - bs[b].t0, bs[b].produced >= 2);
            bs[b].ad_prompt = 0;
        }
        if (bs[b].d_off > 0)   // (the solo loop's line for a request's drafts, per slot)
            std::fprintf(stderr, "ds4 batch: slot %d: drafts %lld of %lld kept\n", b, bs[b].d_acc, bs[b].d_off);
        else if (bs[b].spec && m.draft_block() > 0)   // the drafter is loaded and the request asked for drafts: say why none came
            std::fprintf(stderr, "ds4 batch: slot %d did not draft (the drafter is loaded): %s\n", b,
                         no_draft_reason(bs[b].pen.active(), bs[b].spec_rounds, bs[b].produced, bs[b].conf >= 0 ? bs[b].conf : conf_min).c_str());
        if (bs[b].produced > 0) len_ewma = len_ewma > 0 ? 0.7 * len_ewma + 0.3 * (double) bs[b].produced : (double) bs[b].produced;
        bs[b].active = false;
    };
    // one token of slot b's output: sent at once, or held back under the rollback rule (solo: `emit`)
    const auto slot_emit = [&](int b, int t) {
        BSlot& sl = bs[b];
        if (!sl.rb) {
            io.printf("BT %d %d\n", b, t);
            return;
        }
        sl.hold.push(t);
        int out = 0;
        while (sl.hold.next_ready(out)) io.printf("BT %d %d\n", b, out);
    };
    // a restore point of slot b at its current position: the token it resumes with is x (not fed yet), tag = the tokens before it
    const auto slot_point = [&](int b) {
        BSlot& sl = bs[b];
        std::string rerr;
        if (!m.rollback_point(sl.produced - 1, rerr)) {
            std::fprintf(stderr, "ds4 batch: slot %d: rollback: a restore point at %lld failed (%s); the request runs on without it\n", b, (long long) (sl.produced - 1), rerr.c_str());
            return;
        }
        sl.rbaux.push_back({sl.produced - 1, sl.x, sl.counter, sl.pen_seq.size()});
        if (sl.rbaux.size() > strata::ds4::rb::kRingSize + 1) sl.rbaux.erase(sl.rbaux.begin() + 1);   // (the first is the request's start)
    };
    // a brake this step set on slot b: the slot is rewound to its restore point before the first flip, and its point's token goes out
    // again (solo: rollback_rewind + the loop's top). False when there is no rewind to make (the step's token then stands).
    const auto slot_rewind = [&](int b, int64_t bf) -> bool {
        BSlot& sl = bs[b];
        if (sl.rewinds >= strata::ds4::rb::kMaxRewinds) {
            std::fprintf(stderr, "ds4 batch: slot %d: rollback: %d rewinds, no more; the brake's budget applies from here\n", b, sl.rewinds);
            return false;
        }
        int64_t rtag = 0, rfrom = 0, rto = 0;
        std::string rerr;
        const int rr = m.rollback_rewind(bf >= 0 ? bf : (int64_t) m.pos(), sl.hold.released(), rtag, rfrom, rto, rerr);
        if (rr == 0) return false;
        const auto it = std::find_if(sl.rbaux.begin(), sl.rbaux.end(), [&](const BSlot::RbPt& a) { return a.tag == rtag; });
        if (rr < 0 || it == sl.rbaux.end() || !sl.hold.truncate(rtag)) {   // (the state is not usable, or the point's bookkeeping was lost: the slot ends)
            io.printf("ERR rollback: the restore point of slot %d could not be put back, so the conversation is dropped\n", b);
            sl.rb = false;   // (an ERR ends the request: its held output is dropped, as the solo loop drops it)
            bdone(b, "cancel");
            sl.hold.clear();
            m.reset();
            return true;
        }
        const long long dropped = sl.produced - rtag;
        sl.x = it->tok;
        sl.counter = it->counter;
        sl.pen_seq.resize(it->pen_len);
        sl.rbaux.erase(std::remove_if(sl.rbaux.begin(), sl.rbaux.end(), [&](const BSlot::RbPt& a) { return a.tag > rtag; }), sl.rbaux.end());
        sl.produced = rtag;
        ++sl.rewinds;
        sl.regen += dropped;
        std::fprintf(stderr, "ds4 batch: slot %d: rollback: rewound %lld tokens to position %lld (positions %lld -> %lld)\n", b,
                     (long long) dropped, (long long) rto, (long long) rfrom, (long long) rto);
        io.printf("RB R %lld %lld %d\n", (long long) dropped, (long long) rtag, sl.rewinds);
        ++sl.produced;   // (the point's token goes out again: held, at index rtag)
        sl.hold.push(sl.x);
        return true;
    };
    // the next token of a slot's row: its own sampler draws, and with penalties the window of its history, the same the solo path
    // uses; the picked token joins the history. row: the combined window's logit row of the slot (-1: the slot's own step)
    const auto pick_for = [&](BSlot& sl, int row) -> int {
        if (!sl.pen.active())
            return m.sample(sl.temperature, sl.top_p, sl.top_k, sl.min_p, sl.seed, sl.counter++, nullptr, nullptr, row);
        sl.pen_win.resize((size_t) sl.pen.last_n);
        strata::ds4::penalty::window_row(sl.pen_seq, sl.pen.last_n, sl.pen_win.data());
        const int y = m.sample(sl.temperature, sl.top_p, sl.top_k, sl.min_p, sl.seed, sl.counter++, &sl.pen, sl.pen_win.data(), row);
        sl.pen_seq.push_back((int32_t) y);
        return y;
    };
    // STRATA_BATCH_COMBINED=1 (stage 3, docs/BATCH-ds-stage3.md): two decoding slots share one window (the MoE of both rows together);
    // read once. Off (the default): the turn-taking loop below, as before.
    // (not with DS4_ROLLBACK: a brake is taken and rewound per slot step, which a shared window does not do yet)
    const bool combined = batched && !rb_on && std::getenv("STRATA_BATCH_COMBINED") != nullptr && std::atoi(std::getenv("STRATA_BATCH_COMBINED")) != 0;
    // STRATA_BATCH_DECODE_SHARE (stage 4): the decoding slots take a window between the pieces of a prompt read, and a BYIELD ends the
    // read of its admission slot there. On with --batch 2 by default (unset); STRATA_BATCH_DECODE_SHARE=0 turns it off, and a read then
    // holds the slots up whole, as in stage 2. Without --batch (batched false) it is never on.
    const char* share_env = std::getenv("STRATA_BATCH_DECODE_SHARE");
    const bool share_decode = batched && (share_env == nullptr || std::atoi(share_env) != 0);
    if (share_decode)
        std::fprintf(stderr, "ds4: --batch %d: decode beside a prompt read is on (STRATA_BATCH_DECODE_SHARE unset or 1; =0 turns it off)\n", m.batch_slots());
    // one DSpark round of slot b (the solo loop's round, on the slot's own state): its drafts are drafted by the state's drafter and verified
    // on the state's rows, and it yields one or more tokens; they go out in order and the last one is the slot's next token (not fed yet)
    const auto spec_turn = [&](int b) {
        BSlot& sl = bs[b];
        ++sl.spec_rounds;
        std::string e;
        const bool so = m.request_standin_begin(sl.standin_floor, sl.standin_mult, true);
        std::vector<int> got;
        int off = 0, acc = 0;
        const int room = (int) std::min<long long>(sl.max_new - sl.produced, (long long) m.max_context() - (long long) m.pos());
        const bool ok = round(m, sl.x, room, true, sl.conf, sl.temperature, sl.top_p, sl.top_k, sl.min_p, sl.seed, sl.counter, got, off, acc, e, sl.cum);
        if (so) m.request_standin_end(true);
        if (!ok) {
            if (gpu_fatal_text(e)) die_gpu_fatal(e, io);
            std::fprintf(stderr, "ds4 batch: slot %d: %s\n", b, e.c_str());
            bdone(b, "cancel");
            m.reset();
            return;
        }
        if (m.router_nonfinite()) {
            bdone(b, "nonfinite");
            m.reset();
            return;
        }
        int64_t bf = -1, bl = -1;
        float bo = 0.0f, bn = 0.0f;
        const bool brake = rb_on && m.rollback_brake(bf, bl, bo, bn);
        if (brake && sl.rb && slot_rewind(b, bf)) return;   // (the round's tokens are dropped with the rewind, as the solo loop drops them)
        sl.d_off += off;
        sl.d_acc += acc;
        sl.cool = off == 0;   // (the solo loop's rule: a round without drafts does one plain step next)
        for (int t : got) {
            slot_emit(b, t);
            ++sl.produced;
            bool eos_hit = false;
            for (int q : eos) eos_hit = eos_hit || t == q;
            if (eos_hit) return bdone(b, "stop");
            if (sl.produced >= sl.max_new || m.pos() >= m.max_context()) return bdone(b, "length");
        }
        sl.x = got.back();
    };
    // the combined window of the decoding slots rows[0..n): one token each, one call; each slot then takes its own logit row
    const auto combined_window = [&](const int* rows, int n) {
        std::vector<int> states(n), toks(n);   // (the rows: at most kCombinedRows, checked by Model::step_rows)
        for (int i = 0; i < n; ++i) {
            states[i] = rows[i];
            toks[i] = bs[rows[i]].x;
        }
        std::string e;
        const bool ok = m.step_rows(states.data(), toks.data(), n, e);
        if (!ok || m.router_nonfinite()) {   // (the router flag is the engine's: a combined window ends every row in it)
            if (!ok) {
                if (gpu_fatal_text(e)) die_gpu_fatal(e, io);
                std::fprintf(stderr, "ds4 batch: combined window: %s\n", e.c_str());
            }
            for (int i = 0; i < n; ++i) {
                m.select_slot(rows[i]);
                bdone(rows[i], ok ? "nonfinite" : "cancel");
                m.reset();
            }
            return;
        }
        for (int i = 0; i < n; ++i) {
            const int b = rows[i];
            BSlot& sl = bs[b];
            m.select_slot(b);   // (its position and length for the end test; the logits are the window's row i)
            const int y = pick_for(sl, i);
            io.printf("BT %d %d\n", b, y);
            ++sl.produced;
            bool eos_hit = false;
            for (int t : eos) eos_hit = eos_hit || y == t;
            if (eos_hit) bdone(b, "stop");
            else if (sl.produced >= sl.max_new || m.pos() >= m.max_context()) bdone(b, "length");
            else sl.x = y;
        }
    };
    // --batch, a solo request (the main state): an idle slot whose state holds the start of this prompt (the conversation it served
    // last) is a source too, as the Qwen engine's copy_from_slot is: its state is saved (slot_save of the slot, `again`: the bytes
    // are the slot's own and unchanged) and loaded into the main state, the prompt going on from the part it shares. The slot keeps
    // its conversation. Before this a follow-up that ran alone read its whole history again: the solo path only looked at the kept
    // conversations (STRATA_DS4_SLOT_KEEP), never at the slots' states. Text only (a slot with pictures is not a source).
    const auto batch_take = [&](const std::vector<int>& prompt, size_t floor, bool& whole) -> size_t {
        whole = false;
        if (!batched || prompt.size() < 2) return 0;
        std::vector<int> ids;
        std::vector<std::vector<int32_t>> toks;
        std::vector<std::vector<int64_t>> cks;
        for (int b = 0; b < nslots; ++b) {
            if (bs[b].active || !held_of[b].empty()) continue;   // (a busy slot's state moves; a slot with pictures is not text)
            m.select_slot(b);
            ids.push_back(b);
            toks.push_back(m.tokens());
            cks.push_back(m.check_positions());
            m.select_slot(main_st);
        }
        std::vector<strata::ds4::slotmeta::Cand> cands;
        for (size_t i = 0; i < ids.size(); ++i) cands.push_back({&toks[i], &cks[i]});
        size_t len = 0;
        const size_t best = strata::ds4::slotmeta::pick(cands, prompt, floor, &len);
        if (best == SIZE_MAX) return 0;
        const int b = ids[best];
        const size_t whole_len = toks[best].size();
        std::vector<uint8_t> buf;
        std::string e;
        m.select_slot(b);
        const uint64_t bytes = m.slot_save(buf, e, true);
        m.select_slot(main_st);
        if (bytes == 0) {
            std::fprintf(stderr, "ds4 batch: slot %d's conversation could not be copied into the model (%s): the prompt is read from the start\n", b, e.c_str());
            return 0;
        }
        if (!m.slot_load(buf.data(), buf.size(), (int64_t) whole_len, e)) {
            std::fprintf(stderr, "ds4 batch: slot %d's conversation did not load into the model (%s): the prompt is read from the start\n", b, e.c_str());
            m.reset();
            return 0;
        }
        if (len < whole_len && !(m.restore((int64_t) len) && (size_t) m.pos() == len)) {
            std::fprintf(stderr, "ds4 batch: going back to token %zu of slot %d's conversation failed: the prompt is read from the start\n", len, b);
            m.reset();
            return 0;
        }
        whole = len == whole_len;
        std::fprintf(stderr, "ds4 batch: slot %d's conversation (%zu tokens) goes on in the model: %zu tokens shared (%s); the slot keeps it\n",
                     b, whole_len, len, whole ? "whole" : "part");
        return len;
    };
    // one token of each decoding slot, in turn: what the solo loop does without drafts and penalties (step, then sample)
    const auto batch_window = [&] {
        if (combined) {
            std::vector<int> rows;   // the decoding slots, in slot order
            for (int b = 0; b < nslots; ++b) {
                if (!bs[b].active) continue;
                if (bs[b].stop) bdone(b, "cancel");
                else rows.push_back(b);
            }
            // (a slot with its own stand-in strictness is stepped alone: the strictness is set for its step only, which a shared window
            //  does not do; the other slots then decode their own steps too)
            const auto own_standin = [&](int b) {
                return bs[b].standin_floor != strata::ds4::standin_req::kAbsent || bs[b].standin_mult != strata::ds4::standin_req::kMultAbsent;
            };
            // the shared window: two or more rows, at most kCombinedRows (Model::step_rows refuses more); every row is one that can share it.
            // A slot that drafts runs its own rounds: the shared window has no drafts. (With N = 2: both slots decoding, as before.)
            bool shared = rows.size() >= 2 && rows.size() <= (size_t) strata::ds4::batch::kCombinedRows;
            for (int b : rows) shared = shared && !own_standin(b) && !bs[b].spec;
            if (shared) {
                combined_window(rows.data(), (int) rows.size());
                io.flush();
                return;
            }
        }
        // (every decoding slot takes its own step, in slot order: one token each per window, so the slots get equal turns)
        for (int b = 0; b < nb; ++b) {
            BSlot& sl = bs[b];
            if (!sl.active) continue;
            if (sl.stop) {
                bdone(b, "cancel");
                continue;
            }
            m.select_slot(b);
            // (DS4_ROLLBACK: a restore point at this slot's position when one is due: its token x is not fed yet, as in the solo loop)
            if (sl.rb && m.rollback_due(sl.produced - 1)) slot_point(b);
            if (sl.spec && !sl.cool && !sl.pen.active()) {   // (the solo loop's try_spec: a round, drafts from the state's own drafter)
                spec_turn(b);
                continue;
            }
            // a round without drafts (cool) does one plain step, and drafting is tried again after it, as the solo loop's cool does
            // (`cool = try_spec && off == 0`: false after a plain step). Without this reset cool stayed set, and a slot whose first round
            // offered no draft never drafted again: no "drafts" line at its end.
            sl.cool = false;
            std::string e;
            // this slot's own stand-in strictness, only for its step (the block is the engine's; the step reads it), then the engine's back
            const bool so = m.request_standin_begin(sl.standin_floor, sl.standin_mult, true);
            const bool stepped = m.step(sl.x, true, e);
            if (so) m.request_standin_end(true);
            if (!stepped) {
                if (gpu_fatal_text(e)) die_gpu_fatal(e, io);
                std::fprintf(stderr, "ds4 batch: slot %d: %s\n", b, e.c_str());
                bdone(b, "cancel");
                m.reset();
                continue;
            }
            if (m.router_nonfinite()) {   // (read after every step, so the flag is this slot's)
                bdone(b, "nonfinite");
                m.reset();
                continue;
            }
            // (DS4_ROLLBACK: a brake this step set is taken here - it is this slot's; a slot that cannot rewind (pictures) takes it and ignores it)
            int64_t bf = -1, bl = -1;
            float bo = 0.0f, bn = 0.0f;
            const bool brake = rb_on && m.rollback_brake(bf, bl, bo, bn);
            if (brake && sl.rb && slot_rewind(b, bf)) continue;   // (the point's token goes out again; the next turn steps it)
            const int y = pick_for(sl, -1);
            slot_emit(b, y);
            ++sl.produced;
            bool eos_hit = false;
            for (int t : eos) eos_hit = eos_hit || y == t;
            if (eos_hit) bdone(b, "stop");
            else if (sl.produced >= sl.max_new || m.pos() >= m.max_context()) bdone(b, "length");
            else sl.x = y;
        }
        io.flush();
    };
    // a window, timed: its time per decoding row goes to the read policy's measure (beside: a prompt read runs between its pieces)
    const auto active_rows = [&] {   // the slots decoding now
        int n = 0;
        for (const BSlot& s : bs) n += s.active ? 1 : 0;
        return n;
    };
    const auto timed_window = [&](bool beside) -> double {
        const int rows = active_rows();
        const double t = now_ms();
        batch_window();
        const double ms = now_ms() - t;
        if (rows > 0) (beside ? dec_beside : dec_alone)[rows].add(ms / rows);
        return ms;
    };
    for (;;) {
        if (any_active(bs)) {
            if (!in.try_next(line)) {
                if (in.ended()) break;
                timed_window(false);
                continue;
            }
        } else if (!in.next(line))
            break;
        if (line == "QUIT") break;
        int admit = -1;   // the slot this request continues in (BGEN)
        int req_state = main_st;   // the state this request's read and decode use (its slot, or the main one)
        long long admit_max_new = 0;
        if (batched) {
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = strata::ds4::batch::parse_bstop(line, nslots);
                if (b >= 0 && bs[b].active) bs[b].stop = true;
                continue;
            }
            // (a prompt read does not give way yet: the server frees the slot it reserved when it sees none did)
            if (line.rfind("BYIELD", 0) == 0) continue;
            // (pictures: BGENI is admitted like BGEN, as GENI of one token; the pictures a state holds go with the state, see `held_of`)
            if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
                const bool bimg = line.rfind("BGENI ", 0) == 0;
                int b = -1;
                std::string rest;
                const std::string as_bgen = bimg ? "BGEN " + line.substr(6) : line;   // (parse_bgen reads the BGEN form)
                if (!strata::ds4::batch::parse_bgen(as_bgen, nslots, b, admit_max_new, rest) || bs[b].active) {
                    io.printf("ERR BGEN: no such free slot (--batch %d) or a bad max_new\n", nslots);
                    io.flush();
                    continue;
                }
                admit = b;
                line = (bimg ? "GENI 1" : "GEN 1") + rest;   // the prompt and the first token as a request of one token, in the slot's state
            }
        }
        // PARK / UNPARK (between requests, as VRAM): the VRAM a waiting donor gives up and takes back (Model::park_vram).  While parked
        // every other line but STOP and RAMSTORE is refused with ERR parked; a failed UNPARK keeps the engine refusing until reload.
        if (line == "PARK" || line == "UNPARK") {
            std::string preply;
            if (batched && any_active(bs)) preply = "not while batch slots are decoding";
            else if (line == "PARK" ? m.park_vram(preply) : m.unpark_vram(preply)) {
                io.printf("%s\n", preply.c_str());
                io.flush();
                continue;
            }
            io.printf("ERR %s: %s\n", line.c_str(), preply.c_str());
            io.flush();
            continue;
        }
        if (m.parked() && line != "STOP" && line.rfind("STOP ", 0) != 0 && line.rfind("RAMSTORE", 0) != 0) {
            io.printf("ERR parked\n");
            io.flush();
            continue;
        }
        // VRAM <reserve_mib> (as Qwen's, docs/KV-GROW-ds.md): between requests, not a request.  The expert arena gives its top chunks
        // to the driver until reserve_mib is free for other programs, or takes them back when more is free (Model::resize_arena).
        // Refused while a batch slot decodes; a bare VRAM keeps the engine's own reserve free (as Qwen's).
        if (line.rfind("VRAM", 0) == 0) {
            std::string verr;
            const char* vp = line.c_str() + 4;
            char* vend = nullptr;
            const long long reserve = std::strtoll(vp, &vend, 10);
            if (batched && any_active(bs)) verr = "not while batch slots are decoding";
            else if (reserve < 0 && vend != vp) verr = "expected VRAM [reserve_mib]";
            else {
                std::string reply;
                if (m.resize_arena(vend == vp ? (int64_t) -1 : (int64_t) reserve, reply)) {   // bare VRAM: the engine's own reserve
                    io.printf("%s\n", reply.c_str());
                    io.flush();
                    continue;
                }
                verr = reply;
            }
            io.printf("ERR VRAM: %s\n", verr.c_str());
            io.flush();
            continue;
        }
        // RAMSTORE grow|shrink (between requests, as VRAM): the RAM store takes back the RAM the host gave back (grow) or gives back its chunks
        // beyond its start size when the host takes its RAM back (shrink). Model::store_ram.
        if (line.rfind("RAMSTORE", 0) == 0) {
            std::string arg = line.substr(8);
            const size_t a = arg.find_first_not_of(" \t\r");
            arg = a == std::string::npos ? std::string() : arg.substr(a, arg.find_last_not_of(" \t\r") - a + 1);
            std::string reply;
            if (batched && any_active(bs)) reply = "ERR RAMSTORE: not while batch slots are decoding";
            else if (arg == "grow" || arg == "shrink") reply = m.store_ram(arg == "grow");
            else reply = "ERR RAMSTORE: expected RAMSTORE grow or RAMSTORE shrink";
            io.printf("%s\n", reply.c_str());
            io.flush();
            continue;
        }
        // SAVEKEPT <file.bin> / ADOPT <file.bin> (the relay: a donor model kept current on another model's text):
        //  APPEND <id,id,...>: tokens read onto the end of the conversation the model holds, in feed-unit pieces through the usual
        //            prompt path (stand-ins, ring, tiers as for any prompt), nothing sampled - a donor kept current on another model's text
        //            as it appears (answers APPENDED <state tokens> <ms>); the next prompt that continues the held tokens reads only what is new.
        // APPENDS <ids>: the same read with the stand-ins only (nothing from the files or the CPU lane: see Model::set_standin_only)
        const bool app_only = line.rfind("APPENDS ", 0) == 0;
        if (line.rfind("APPEND ", 0) == 0 || app_only) {
            std::vector<int> ids;
            bool bad = false;
            for (size_t i = app_only ? 8 : 7; i < line.size() && !bad;) {
                size_t j = line.find(',', i);
                if (j == std::string::npos) j = line.size();
                char* endp = nullptr;
                const long v = std::strtol(line.c_str() + i, &endp, 10);
                if (endp == line.c_str() + i || v < 0) bad = true;
                else ids.push_back((int) v);
                i = j + 1;
            }
            std::string e;
            if (bad || ids.empty()) e = "expected APPEND <id,id,...>";
            else if (batched) e = "not with --batch";
            else if (m.tokens().empty()) e = "the model holds no conversation yet";
            else if ((long long) (m.tokens().size() + ids.size() + 2) > (long long) m.max_context()) e = "past the context";
            if (e.empty() && app_only && !m.set_standin_only(true)) e = "stand-ins only needs STRATA_PREFILL_STANDIN=1";
            if (e.empty()) {
                // (an APPENDS read leaves stand-ins-only on for no other prompt: cleared on every exit, a throw included)
                struct StandinOnlyOff { strata::ds4::Model& m; bool on; ~StandinOnlyOff() { if (on) m.set_standin_only(false); } } standin_off{m, app_only};
                const double ta = now_ms();
                m.set_progress({});
                m.set_cancel([&in] { return in.stop.load(); });
                const size_t unit = (size_t) m.feed_unit();
                for (size_t at = 0; at < ids.size() && e.empty(); at += unit) {
                    const size_t n = std::min(unit, ids.size() - at);
                    if (!m.feed(ids.data() + at, (int) n, 0, e)) { if (e.empty()) e = "the read failed"; }
                }
                if (app_only) m.set_standin_only(false);
                if (e.empty()) {
                    const double app_ms = now_ms() - ta;
                    std::fprintf(stderr, "ds4: %s: %zu tokens in %.0f ms (%.1f tok/s)\n", app_only ? "APPENDS (stand-ins only)" : "APPEND (system settings)",
                                 ids.size(), app_ms, app_ms > 0 ? 1000.0 * (double) ids.size() / app_ms : 0.0);
                    io.printf("APPENDED %zu %.1f\n", m.tokens().size(), now_ms() - ta);
                    io.flush();
                    continue;
                }
            }
            io.printf("ERR APPEND: %s\n", e.c_str());
            io.flush();
            continue;
        }
        //  SAVEKEPT: the conversation the model holds now is set aside as usual (slot_put) and written to <file.bin> + its .meta
        //            (answers SAVEDKEPT <tokens>), so a state built here (the head of a prompt) can be a part of another slot;
        //  ADOPT:    a slot file made outside the engine (its .meta beside it) joins the kept list as a file slot, as if it had been
        //            found at start (answers ADOPTED <kept count>): the next prompt that continues its tokens takes it back.
        if (line.rfind("SAVEKEPT ", 0) == 0 || line.rfind("ADOPT ", 0) == 0) {
            const bool adopt = line[0] == 'A';
            const std::string file = line.substr(adopt ? 6 : 9);
            std::error_code aec;
            bool ok = false;
            std::string why = "slot keeping is off (STRATA_DS4_SLOT_KEEP=1)";
            if (slot_max > 0 && file.size() > 4 && file.compare(file.size() - 4, 4, ".bin") == 0) {
                if (adopt) {
                    std::vector<int32_t> toks;
                    std::vector<int64_t> cks;
                    uint64_t bytes = 0;
                    const uint64_t have = fs::exists(file, aec) ? (uint64_t) fs::file_size(file, aec) : 0;
                    if (meta_read(meta_of(file), toks, bytes, cks) && have == bytes && bytes > 0) {
                        // the adopted conversation goes further than the one the model holds, which is its start: the held one is set aside
                        // and the model emptied, so the next prompt takes the adopted slot back (a prompt that continues the held state would
                        // otherwise read on from there and never use the slot)
                        const std::vector<int32_t>& cur = m.tokens();
                        const bool extends = !cur.empty() && cur.size() < toks.size() && std::equal(cur.begin(), cur.end(), toks.begin());
                        slots.push_back({std::move(toks), file, bytes, ++slot_clock, nullptr, std::move(cks)});
                        if (extends) {
                            slot_put(" (ADOPT: the held conversation set aside)");
                            m.reset();
                            held.clear();
                        }
                        io.printf("ADOPTED %zu\n", slots.size());
                        io.flush();
                        continue;
                    }
                    why = "the .meta is missing, not this model's, or does not match the file";
                } else {
                    slot_put(" (SAVEKEPT)");
                    const std::vector<int32_t>& t = m.tokens();
                    size_t hit = SIZE_MAX;
                    for (size_t i = slots.size(); i-- > 0;)
                        if (slots[i].tokens == t) { hit = i; break; }
                    if (hit != SIZE_MAX) {
                        if (slots[hit].data) {
                            std::ofstream f(file, std::ios::binary | std::ios::trunc);
                            f.write((const char*) slots[hit].data->data(), (std::streamsize) slots[hit].data->size());
                            f.close();
                            ok = (bool) f;
                        } else {
                            fs::copy_file(slots[hit].path, file, fs::copy_options::overwrite_existing, aec);
                            ok = !aec;
                        }
                        const uint64_t bytes = slots[hit].data ? slots[hit].data->size() : slots[hit].bytes;
                        ok = ok && meta_write(meta_of(file), slots[hit].tokens, bytes, slots[hit].cks);
                        if (ok) {
                            io.printf("SAVEDKEPT %zu\n", t.size());
                            io.flush();
                            continue;
                        }
                        why = "the file could not be written";
                    } else why = "the model holds no conversation of its own to set aside";
                }
            } else if (slot_max > 0) why = "the file must end in .bin";
            io.printf("ERR %s: %s\n", adopt ? "ADOPT" : "SAVEKEPT", why.c_str());
            io.flush();
            continue;
        }
        const bool geni = line.rfind("GENI ", 0) == 0;
        if (!geni && line.rfind("GEN ", 0) != 0) {
            io.printf("ERR unsupported command '%s' (GEN, GENI, STOP and QUIT)\n", line.substr(0, line.find(' ')).c_str());
            io.flush();
            continue;
        }
        in.stop.store(batched && in.stop_queued.exchange(false));
        Req r;
        if (!parse_gen(line, r, geni)) {
            io.printf("ERR expected: GEN <max_new> [keys] <id,id,...> or GENI <max_new> [keys] <file> <id,id,...>\n");
            io.flush();
            continue;
        }
        unsigned long long counter_after = 0;
        if (batched) {
            // (penalties: the Qwen engine disables them in batch windows, src/core/verify.cpp:7297, so they stay refused.
            //  standin_floor / standin_mult: per slot, set for the slot's own steps - see batch_window and BSlot.)
            // (penalties: each slot keeps its own history and window, see pick_for; the Qwen engine disables them in batch windows)
            const char* why = nullptr;
            const int set = admit >= 0 ? admit : main_st;   // (a request on the control lines: the main state)
            req_state = set;
            if (why != nullptr) {
                io.printf("ERR batch: %s\n", why);
                io.flush();
                continue;
            }
            // spec=1 / the engine's default: the slot drafts with the DSpark drafter when it is loaded (spec_turn, batch_window); the drafter
            // is not forced off under --batch (the start line says it loads)
            m.select_slot(set);
            if (set != held_owner) {   // (the pictures follow their state: the running state's list goes back, this one's comes in)
                held_of[held_owner] = std::move(held);
                held = std::move(held_of[set]);
                held_owner = set;
            }
            // the sampler's draws are this request's own: with a seed they start at 0, whatever ran before or beside it;
            // without one they are taken from a block of the process counter no other request uses
            const long long want = admit >= 0 ? admit_max_new : r.max_new;
            counter_after = counter + (unsigned long long) std::max<long long>(0, std::min<long long>(want, m.max_context())) + 2;
            if (r.seed != 0) counter = 0;
        }
        struct CounterGuard {
            unsigned long long& c;
            unsigned long long after;
            ~CounterGuard() {
                if (after != 0) c = after;
            }
        } counter_guard{counter, counter_after};
        const double t0 = now_ms();
        m.request_begin();   // (the auto RAM store's learning: the available RAM at this request's start)
        // S14: this request's own stand-in strictness, put back at the end of this iteration whichever way it ends (a continue, a break, a
        // return from the request's code); no key = no change at all
        struct StandinReqGuard {
            strata::ds4::Model& model;
            bool on;
            ~StandinReqGuard() {
                if (on) model.request_standin_end();
            }
        } standin_guard{m, m.request_standin_begin(r.standin_floor, r.standin_mult)};
        std::vector<Pic> pics;
        {
            std::string e;
            if (geni && img_tok < 0) e = "this engine has no vision tower, so it cannot read pictures";
            else if (geni && read_pics(r.file, pics, e))
                for (const Pic& q : pics)
                    if (q.start < 0 || (size_t) q.start >= r.ids.size() || r.ids[(size_t) q.start] != img_tok)
                        e = "a picture's span does not start at an image token of the prompt";
            if (!e.empty()) {
                io.printf("ERR %s\n", e.c_str());
                // (an ERR ends the request: the server reads no DONE after it, and a stray one would answer the next request)
                io.flush();
                continue;
            }
        }
        if (!reuse) {   // (STRATA_DS4_REUSE=0, for A/Bs and tests: every request is a fresh read of its whole prompt)
            m.reset();
            held.clear();
        }
        const auto& st = m.tokens();
        const size_t n_state = st.size();
        size_t c = 0;
        while (c < n_state && c < r.ids.size() && st[c] == r.ids[c]) ++c;
        if (std::getenv("DS4_REUSE_DEBUG") != nullptr && n_state > 0) {   // (diagnosis: the tokens at the first difference)
            std::string a, b;
            for (size_t k = c >= 4 ? c - 4 : 0; k < c + 5; ++k) {
                if (k < n_state) a += std::to_string(st[k]) + " ";
                if (k < r.ids.size()) b += std::to_string(r.ids[k]) + " ";
            }
            std::fprintf(stderr, "ds4 reuse: first difference at %zu of the state's %zu tokens; around it, state: %s| prompt: %s\n", c, n_state, a.c_str(), b.c_str());
        }
        // the same tokens with another picture (or none) do not share the state from that picture's span on
        auto same = [](const std::vector<Pic>& v, const Pic& q) {
            for (const Pic& x : v)
                if (x.start == q.start && x.hash == q.hash) return true;
            return false;
        };
        for (const Pic& q : pics)
            if ((size_t) q.start < c && !same(held, q)) c = (size_t) q.start;
        for (const Pic& q : held)
            if ((size_t) q.start < c && !same(pics, q)) c = (size_t) q.start;
        size_t from = 0;
        bool took = false, continued = false;   // (continued: the conversation goes on - its anchor stays)
        // the conversation continues, reused in place - a conversation has to be in the model first: a fresh engine
        // (the start of a run, so every restart) holds 0 tokens, and every prompt "continues" that to token 0; taken
        // as a continuation, the take below would never run for the folder's conversations, the case they are for
        if ((n_state > 0 || slot_max <= 0) && c == n_state && n_state < r.ids.size()) {   // (slots off: as before)
            from = n_state;
            continued = true;
        }
        else {
            // CONVERSATION SLOTS: this prompt does not continue the conversation in the model - that one is set aside
            // first (another one takes the model, and its state is lost otherwise), then the kept conversation this
            // prompt does continue is taken back - if it goes further back than the checkpoints the state itself holds
            if (held.empty()) slot_put("");
            const int64_t limit = (int64_t) std::min(c, r.ids.size() - 1);
            const int64_t rs = m.restorable(limit);
            bool whole = false;
            // --batch, a solo request: an idle slot's conversation (the one it served last) first, then the kept conversations
            size_t back = batched && admit < 0 ? batch_take(r.ids, rs > 0 ? (size_t) rs : 0, whole) : 0;
            if (back == 0 && pics.empty()) back = slot_take(r.ids, rs > 0 ? (size_t) rs : 0, whole);
            if (back > 0) {
                from = back;
                took = true;
                continued = whole;
            } else if (rs >= 0 && m.restore(limit))
                from = (size_t) m.pos();
            else m.reset();
        }
        if (std::getenv("DS4_REUSE_DEBUG") != nullptr) {   // (diagnosis: why a turn reuses what it does)
            std::string cps;
            for (int64_t p : m.check_positions()) cps += std::to_string((long long) p) + " ";
            std::fprintf(stderr, "ds4 reuse: state %zu tokens, prompt %zu, common prefix %zu, from %zu (continued %d, took %d), pos %lld, checkpoints at: %s\n", n_state,
                         r.ids.size(), c, from, (int) continued, (int) took, (long long) m.pos(), cps.c_str());
        }
        if (took || from == 0) held.clear();   // (a slot is text only: the state that comes back holds no pictures)
        // (not prompt + max_new > context: a max_new near LLONG_MAX overflows that sum, goes negative and passes the check)
        if (std::max(0LL, r.max_new) > (long long) m.max_context() - (long long) r.ids.size()) {
            io.printf("ERR the prompt (%zu tokens) and max_new %lld are more than the context %lld\n", r.ids.size(),
                        r.max_new, (long long) m.max_context());
            io.flush();
            continue;
        }
        std::string err;
        bool ok = true;
        // the pictures whose spans the prompt reads (the rest the state holds): encoded (or the cache's), checked
        if (!pics.empty()) {
            std::vector<strata::ds4::Image> imgs;
            const double te = now_ms();
            int encoded = 0;
            for (Pic& q : pics) {
                for (const Pic& x : held)
                    if (x.start == q.start && x.hash == q.hash) q.len = x.len;
                if (q.len > 0 && (size_t) q.start + q.len <= from) continue;
                std::shared_ptr<const std::vector<uint16_t>> rows = spans.get(m, q, err);
                if (!rows) {
                    ok = false;
                    break;
                }
                ++encoded;
                q.len = rows->size() / (size_t) m.dim();
                bool fits = (size_t) q.start + q.len <= r.ids.size() - 1;
                for (size_t i = 0; fits && i < q.len; ++i) fits = r.ids[(size_t) q.start + i] == img_tok;
                if (!fits) {
                    err = "a picture's span (" + std::to_string(q.len) + " tokens at " + std::to_string(q.start) +
                          ") is not a run of image tokens in the prompt";
                    ok = false;
                    break;
                }
                imgs.push_back({q.start, rows});
            }
            if (ok) {
                m.set_images(std::move(imgs));
                std::fprintf(stderr, "maya ds4 serve: %zu pictures, %d read (%.0f ms)\n", pics.size(), encoded,
                             now_ms() - te);
            }
            for (Pic& q : pics) q.rgb = {};   // (only the start, hash and span stay)
            m.vision_idle();   // (the tower's graphics memory back before the prompt and its experts need it)
        }
        // the prompt in windows (PP <read> <total> <ms> <tok/s> <reuse> every 64 tokens), a checkpoint before its last
        // token and one after it: the next turn re-renders this one, and shares its start up to one of them
        const size_t total = r.ids.size();
        size_t done = from, next_pp = from + 64;
        // the time the slots' windows took while this read waited (--batch): left out of the PP lines' milliseconds, which are the
        // read's own - with it in, the prompt speed fell during a slot's turn and recovered after it (spikes on the Monitor)
        double paused_ms = 0;
        m.set_progress([&](int64_t d) {   // (a run of chunks: each one through every layer)
            const double ms = now_ms() - t0 - paused_ms;
            io.printf("PP %zu %zu %.1f %.1f %zu\n", done + (size_t) d, r.ids.size(), ms,
                        ms > 0 ? 1000.0 * (double) (done + (size_t) d - from) / ms : 0.0, from);
            io.flush();
        });
        // (DS4_LAST_WINDOW=1: the last token in a window of its own after the checkpoint, as before - for A/B runs)
        static const bool last_window = std::getenv("DS4_LAST_WINDOW") != nullptr;
        // (pin=N: the read stops at N for a checkpoint of the shared start; only when this read crosses N, and N leaves
        //  the prompt's last token to the usual end)
        const size_t pin_at = (r.pin >= 256 && (size_t) r.pin + 1 < total) ? (size_t) r.pin : 0;
        // a STOP while the prompt is read ends it there (the engine's run of chunks at a layer or chunk, windows between
        // feeds) and goes back to the state before this prompt - kept here first, in checkpoint 1, which the prompt's
        // own end overwrites as before - so the next request still shares the conversation up to it
        if (from > 0 && from < total) m.checkpoint(1);
        m.set_cancel([&in] { return in.stop.load(); });
        bool stopped = false, yielded = false;
        int yielded_slot = -1;
        // --batch with STRATA_BATCH_DECODE_SHARE=1 (stage 4): the decode windows and a BYIELD come between two pieces, so a piece is one
        // prefill chunk (feed_unit is the whole prompt for a context longer than the chunk, which left no piece boundary inside a read)
        const size_t unit = (size_t) (share_decode ? m.chunk_unit() : m.feed_unit());
        // THE READ POLICY (Qwen's batch_read_mode, the --batch-interleave-gate): with slots decoding, the windows run between this read's
        // pieces only when the read and the slots each keep their gate share of their alone speed (interleave); below it the slots go
        // first (whole windows, up to --batch-defer-pct of the read's own time) or the read goes first (no windows between its pieces).
        // --batch-quantum-ms N cuts a piece to what the prompt path reads in N ms while a slot decodes (Qwen's rule, off by default).
        bool windows_between = share_decode;
        size_t quantum_unit = 0;   // the piece while a slot decodes, when the quantum cuts it (0: not cut)
        // (Qwen's guard: only once a decoding slot has been timed on its own.  Without it the slots' remaining work counts as zero,
        // so they always went first and a short prompt waited for them: 4 s to a first text became 20 s)
        if (share_decode && any_active(bs) && dec_alone[active_rows()].have) {
            const int n_act = active_rows();
            const double dec_alone_row = dec_alone[n_act].have ? dec_alone[n_act].v : 0.0;   // ms per decoding row of a window, alone
            const double dec_beside_row = dec_beside[n_act].have ? dec_beside[n_act].v : 0.0;
            const double dec_eff = dec_alone_row > 0 && dec_beside_row > 0 ? dec_alone_row / dec_beside_row : 0.0;   // (unknown: not efficient)
            const double rate = pf_alone.have && pf_alone.v > 0 ? pf_alone.v : 0.3;   // tokens per ms (300 tokens/s until a read is measured)
            const double pf_eff = pf_alone.have && pf_beside.have && pf_alone.v > 0 ? pf_beside.v / pf_alone.v : 0.0;
            const double read_ms = (double) (total - from) / rate;
            const double est_total = len_ewma > 0 ? len_ewma : 256.0;
            const double ms_tok = dec_alone_row * n_act;   // a window gives each decoding slot one token
            std::vector<double> work;
            for (const BSlot& bsl : bs)
                if (bsl.active) {
                    const double cap = (double) std::max<long long>(bsl.max_new - bsl.produced, 1);
                    work.push_back(std::min(std::max(est_total - (double) bsl.produced, 16.0), cap) * ms_tok);
                }
            using RM = strata::program::ReadMode;
            RM mode = strata::program::batch_read_mode(work, read_ms, dec_eff, pf_eff, g_batch_gate_pct);
            if (mode != RM::kInterleave && (gate_skipped++ % 4) == 3) mode = RM::kInterleave;   // (the 'beside' measures are refreshed now and then)
            std::fprintf(stderr, "ds4 batch: read policy: %s (decode %.0f%%, read %.0f%% of the alone speed, gate %d%%; read ~%.0f s alone, %d slots with ~%.0f tokens each left)\n",
                         mode == RM::kInterleave ? "interleave" : mode == RM::kDecodeFirst ? "the slots first" : "the read first", 100.0 * dec_eff,
                         100.0 * pf_eff, g_batch_gate_pct, read_ms / 1000.0, n_act, est_total);
            if (mode == RM::kDecodeFirst) {   // the slots run on, whole windows, until they are done or the read has waited defer_pct of its own time
                const double cap_ms = (double) g_batch_defer_pct / 100.0 * read_ms;
                const double td = now_ms();
                while ((any_active(bs)) && now_ms() - td < cap_ms) timed_window(false);
                m.select_slot(req_state);   // (the windows selected the slots' states: the read's own again)
                paused_ms += now_ms() - td;
                const bool still = any_active(bs);
                std::fprintf(stderr, "ds4 batch: the slots ran %.1f s before the read%s\n", (now_ms() - td) / 1000.0,
                             still ? " (the cap: the read goes now, the slots wait)" : " (they are done)");
                if (still) mode = RM::kReadFirst;
            }
            windows_between = mode == RM::kInterleave;
            if (g_batch_quantum_ms > 0) {   // the piece a slot can wait for: what the prompt path reads in the quantum (whole 256s, at least 256)
                const long long q = std::max<long long>(256, (long long) ((double) g_batch_quantum_ms * rate) / 256 * 256);
                if ((size_t) q < unit) {
                    quantum_unit = (size_t) q;
                    std::fprintf(stderr, "ds4 batch: prompt pieces cut to %lld tokens (the %lld ms quantum at %.0f tok/s) while a slot decodes\n",
                                 q, g_batch_quantum_ms, rate * 1000.0);
                }
            }
        }
        // the BYIELD this read takes at a piece boundary: an admitted read its own slot's; a solo read (no slot decoding) a free slot
        // the server reserved for it (the part read is parked there, park_read)
        const auto take_slot = [&]() -> int {
            if (admit >= 0) return in.take_yield(admit) ? admit : -1;
            for (int s = 0; s < nslots; ++s)
                if (!bs[s].active && in.take_yield(s)) return s;
            return -1;
        };
        // a solo read that gives way: the part read (`at` tokens, in the main state) is copied into slot `ys` (Model::slot_save here,
        // slot_load there - the conversation slots' own pair). Nothing moves on a failure: the read goes on where it was.
        const auto park_read = [&](int ys, size_t at) -> bool {
            std::vector<uint8_t> buf;
            std::string e;
            if (m.slot_save(buf, e) == 0) {
                std::fprintf(stderr, "ds4 serve: batch: the read gave way to slot %d, but its part read could not be set aside (%s): it goes on\n",
                             ys, e.c_str());
                return false;
            }
            m.select_slot(ys);
            held_of[ys].clear();   // (the slot's pictures were its old conversation's: slot_load replaces that state)
            const bool moved = m.slot_load(buf.data(), buf.size(), (int64_t) at, e);
            if (!moved) std::fprintf(stderr, "ds4 serve: batch: slot %d did not take the part read (%s)\n", ys, e.c_str());
            m.select_slot(main_st);
            return moved;
        };
        while (ok && done < total) {
            if (in.stop.load()) {
                stopped = true;
                break;
            }
            // (with the piece rule above: a tail of less than half a chunk joins the piece before it, so no piece is a short feed)
            const size_t rem = total - done;
            const size_t unit_now = quantum_unit > 0 && (any_active(bs)) ? quantum_unit : unit;
            size_t n = std::min<size_t>(unit_now, rem);
            if (share_decode && rem - n < unit_now / 2) n = rem;
            const bool slots_piece = any_active(bs);   // (the piece's read speed alone or beside: the measure below)
            const double t_piece = now_ms();
            if (pin_at > done && pin_at < done + n) n = pin_at - done;
            // (the prompt's end: the last token in the same run, the checkpoint before it kept on the way)
            const bool fin = done + n == total;
            if (fin && last_window) {
                ok = (n < 2 || m.feed(r.ids.data() + done, (int) n - 1, 0, err));
                if (ok) m.checkpoint(1);
                ok = ok && m.feed(r.ids.data() + done + n - 1, 1, 1, err);
            } else
                ok = fin ? m.feed_mark(r.ids.data() + done, (int) n, 1, 1, err)
                         : m.feed(r.ids.data() + done, (int) n, 0, err);
            const double t_feed = now_ms() - t_piece;
            // (long pieces only, as Qwen: a short prompt's time is mostly loading experts, not a read speed - it gave "read ~1020 s alone")
            if (ok && !slots_piece && n >= 2048 && t_feed >= 200) pf_alone.add((double) n / t_feed);
            done += n;
            if (ok && pin_at != 0 && done == pin_at) m.checkpoint(3);
            if (ok && (done >= next_pp || done == total)) {
                const double ms = now_ms() - t0 - paused_ms;
                io.printf("PP %zu %zu %.1f %.1f %zu\n", done, r.ids.size(), ms,
                            ms > 0 ? 1000.0 * (double) (done - from) / ms : 0.0, from);
                io.flush();
                next_pp = done + 64;
            }
            // --batch with STRATA_BATCH_DECODE_SHARE=1 (stage 4, docs/BATCH-ds-stage4.md): between two pieces of this read the decoding slots
            // take a window; a BYIELD for this admission's slot ends the read here, the part read stays in the slot (no pictures: the held
            // list would then describe a state it no longer matches)
            if (ok && done < total && share_decode) {
                const int ys = pics.empty() && held.empty() ? take_slot() : -1;   // (a read with pictures does not give way)
                if (ys >= 0 && (admit >= 0 || park_read(ys, done))) {
                    yielded = true;
                    yielded_slot = ys;
                    break;
                }
                if (windows_between && (any_active(bs))) {
                    const double tw = timed_window(true);
                    paused_ms += tw;
                    if (slots_piece && t_feed + tw > 0) pf_beside.add((double) n / (t_feed + tw));   // (the read's speed with the windows between its pieces)
                    m.select_slot(req_state);   // (the window selected the slots' states: the read's own again)
                }
            }
        }
        m.set_cancel(nullptr);
        m.set_images({});
        if (inject_fatal_now()) die_gpu_fatal("injected (DS4_INJECT_FATAL): an illegal memory access was encountered", io);
        if (!ok && gpu_fatal_text(err)) die_gpu_fatal(err, io);
        if (yielded && ok) {   // the read gave way (stage 4, BYIELD): the part read is the slot's; the server re-admits the rest, then the read goes on
            std::fprintf(stderr, "ds4 serve: batch: the read of %zu tokens gave way at %zu (slot %d keeps the part read%s)\n", total, done,
                         yielded_slot, admit < 0 ? ", a solo read" : "");
            io.printf("YIELDED %d %zu\n", yielded_slot, done);
            io.printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), now_ms() - t0, from);
            if (admit >= 0) io.printf("BADM %d 0\n", admit);   // (a solo read ends at its DONE: the server reads no BADM for it)
            io.flush();
            continue;
        }
        if (stopped || (!ok && m.cancelled())) {
            const bool back = from > 0 && m.restore((int64_t) from) && (size_t) m.pos() == from;
            if (!back) {
                m.reset();
                held.clear();
            }
            std::fprintf(stderr, "ds4 serve: stopped while reading the prompt of %zu tokens, after %.0f ms%s\n",
                         total, now_ms() - t0, back ? "; the conversation before it is kept" : "");
            io.printf("DONE 0 %zu %.1f 0.0 cancel 0 0 %zu 0 0\n", r.ids.size(), now_ms() - t0, back ? from : (size_t) 0);
            if (admit >= 0) io.printf("BADM %d 0\n", admit);
            io.flush();
            continue;
        }
        if (!ok) {
            std::fprintf(stderr, "ds4: %s\n", err.c_str());
            io.printf("ERR %s\n", err.c_str());
            io.flush();
            m.reset();
            held.clear();
            continue;
        }
        held = std::move(pics);
        m.checkpoint(0);
        if (!continued && slot_max > 0) m.pin();   // (a new run of prompts: where it may be rendered again from)
        const double t1 = now_ms();
        long long produced = 0;
        const char* finish = "length";
        const long long limit = r.max_new > 0 ? r.max_new : m.max_context() - (long long) r.ids.size();
        long long d_off = 0, d_acc = 0;
        long long spec_rounds = 0;   // the drafting rounds this request ran
        bool cool = false;
        bool nan_stop = false;
        // The request's penalties (ds4_penalty.hpp, the Qwen engine's semantics): the history starts at the request's last prompt
        // token (the one the first step feeds in; STRATA_PENALTY_PROMPT=1 the whole prompt, pen_from=N an earlier start), grows
        // with every token the request emits, and is rebuilt from its prompt for every request.  Off (no penalty key, or all of
        // them at their identity values): pen_p is null and nothing below touches pen_seq.
        static const bool pen_prompt = strata::ds4::penalty::counts_prompt(std::getenv("STRATA_PENALTY_PROMPT"));
        const bool pen_on = r.pen.active();
        const strata::ds4::penalty::Params* pen_p = pen_on ? &r.pen : nullptr;
        std::vector<int32_t> pen_seq;
        if (pen_on) {
            for (size_t i = strata::ds4::penalty::history_start(r.ids.size(), pen_prompt, r.pen_from); i < r.ids.size(); ++i)
                pen_seq.push_back((int32_t) r.ids[i]);
            if (r.spec < 0 ? spec : r.spec != 0)
                std::fprintf(stderr, "ds4 serve: penalties (penalty_last_n=%d) on this request: its drafts are off (the drafted-token verify does not penalise), so it decodes one token a step\n",
                             r.pen.last_n);
            // the evidence line of the penalties (stage 5: they act in the plain step, drafts or not, and in batch slots too)
            std::fprintf(stderr, "ds4 serve: penalties on this request: window %d, repeat %g, freq %g, present %g, history %zu tokens\n",
                         r.pen.last_n, (double) r.pen.repeat, (double) r.pen.freq, (double) r.pen.present, pen_seq.size());
        }
        // one pick: the plain launch when no penalty is on (as before), else the window of the history as it stands
        std::vector<int32_t> pen_win;
        auto pick = [&]() -> int {
            if (!pen_on) return m.sample(r.temperature, r.top_p, r.top_k, r.min_p, r.seed, counter++);
            pen_win.resize((size_t) r.pen.last_n);
            strata::ds4::penalty::window_row(pen_seq, r.pen.last_n, pen_win.data());
            return m.sample(r.temperature, r.top_p, r.top_k, r.min_p, r.seed, counter++, pen_p, pen_win.data());
        };
        int tok = pick();
        std::vector<int> got;
        // STAT for the Monitor every 8 tokens and at the end, over this answer so far: the GLM engine's keys (speed, the
        // VRAM hit, promotions a token) and DeepSeek's own - experts a token on the CPU lane, MB a token the storage
        // read (Linux), the n-gram memory's (Engram) read time a token, the drafts' acceptance
        const strata::ds4::Stats s_dec = m.stats();
        const long long io_dec = io_read_bytes();
        auto stat_line = [&]() {
            const strata::ds4::Stats& s = m.stats();
            const double ms = now_ms() - t1;
            const double fed = (double) std::max<int64_t>(1, s.tokens - s_dec.tokens);
            const double ex = (double) (s.experts - s_dec.experts), cx = (double) (s.cpu_experts - s_dec.cpu_experts);
            std::string out = "STAT";
            char b[160];
            std::snprintf(b, sizeof b, " tok_s=%.2f ms_tok=%.2f vram_hit=%.4f cpu=%.3f ram=%.3f promo=%.3f engram_ms=%.3f",
                          ms > 0 ? 1000.0 * (double) produced / ms : 0.0, produced > 0 ? ms / (double) produced : 0.0,
                          ex > 0 ? 1.0 - cx / ex : 1.0, cx / fed, (double) (s.ram_experts - s_dec.ram_experts) / fed,
                          (double) (s.swaps - s_dec.swaps) / fed, (s.engram_ms - s_dec.engram_ms) / fed);
            out += b;
            const long long io_bytes = io_read_bytes();
            if (io_bytes >= 0 && io_dec >= 0) {
                std::snprintf(b, sizeof b, " disk_mb=%.3f", (double) (io_bytes - io_dec) / 1e6 / fed);
                out += b;
            }
            if (d_off > 0) {
                std::snprintf(b, sizeof b, " drafts=%.3f", (double) d_acc / (double) d_off);
                out += b;
            }
            if (s.skipped > s_dec.skipped) {   // (STRATA_DS4_DISK_SKIP_W: experts left out a token)
                std::snprintf(b, sizeof b, " skipped=%.3f", (double) (s.skipped - s_dec.skipped) / fed);
                out += b;
            }
            io.printf("%s\n", out.c_str());
        };
        // DS4_ROLLBACK, this request: restore points and the held-back output (a conversation that holds pictures is not rewound: its state
        // is not the text's alone)
        const bool rb_req = rb_on && held.empty();
        if (rb_on && !rb_req) std::fprintf(stderr, "ds4 serve: rollback: this conversation holds pictures: no restore points for this request\n");
        strata::ds4::rb::HoldBack rb_hold;
        struct RbAux {   // what the serve loop adds to a restore point (the engine keeps the state): the token it resumes with, the sampler's counter,
                         // and the penalty history's length at the point (it ends with that token: the rewind re-emits it)
            int64_t tag;
            int tok;
            unsigned long long counter;
            size_t pen_len;
        };
        std::vector<RbAux> rb_aux;
        int rb_rewinds = 0;
        long long rb_regen = 0;
        if (rb_req) m.rollback_begin();
        // the token goes out now, or into the hold-back (released kHoldTokens positions behind the newest one)
        auto emit = [&](int t) {
            if (!rb_req) {
                io.printf("T %d\n", t);
                return;
            }
            rb_hold.push(t);
            int out_t = 0;
            while (rb_hold.next_ready(out_t)) io.printf("T %d\n", out_t);
            // (the Monitor's view: this token exists but may be held back, so the server could not tell reading from decoding, nor the engine's
            //  own speed from the bursts the hold-back makes: produced = tokens in this request now, held = the ones not sent yet)
            io.printf("RB T %lld %lld\n", (long long) rb_hold.emitted(), (long long) (rb_hold.emitted() - rb_hold.released()));
        };
        for (;;) {
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            // (the router had no pick to make: every score it met was NaN, so the model's numbers are gone and what follows is
            //  nonsense: said once in the log by the model, here the request ends with an error instead of streaming it.  Polled at
            //  the first token and every 8 - one small copy from the device, not a per-token sync)
            if ((produced == 0 || produced % 8 == 0) && m.router_nonfinite()) {
                io.printf("ERR the model's numbers went non-finite (NaN reached the router), so the answer would be nonsense: the request is stopped and the conversation dropped\n");
                io.flush();
                nan_stop = true;
                finish = "cancel";
                break;
            }
            emit(tok);
            ++produced;
            if (pen_on) pen_seq.push_back((int32_t) tok);   // the history: this token is fed by the next round, so it is in that pick's window
            if (produced % 8 == 0) stat_line();
            io.flush();
            bool end = false;
            for (int e : eos) end = end || tok == e;
            if (end) {
                finish = "stop";
                break;
            }
            if (produced >= limit || m.pos() >= m.max_context()) break;
            if (got.empty()) {   // the next round: the drafts (if any) and the token after them
                if (rb_req && m.rollback_due(produced - 1)) {   // DS4_ROLLBACK: a restore point here - tok is not fed yet, the state is what it left
                    std::string rerr;
                    if (m.rollback_point(produced - 1, rerr)) {
                        rb_aux.push_back({produced - 1, tok, counter, pen_on ? pen_seq.size() : (size_t) 0});
                        if (rb_aux.size() > strata::ds4::rb::kRingSize + 1) rb_aux.erase(rb_aux.begin() + 1);   // (the first is the request's start)
                    } else {
                        std::fprintf(stderr, "ds4 serve: rollback: a restore point at token %lld failed (%s); the request runs on without it\n",
                                     produced - 1, rerr.c_str());
                    }
                }
                const int room = (int) std::min<long long>(limit - produced, m.max_context() - m.pos());
                int off = 0, acc = 0;
                // a round whose drafts were all below the confidence floor: the next one does without the drafter
                // (a request's spec / dspark_conf keys over the engine's: the speed calibration measures both ways)
                // (a request with penalties takes the plain step: the drafted-token verify takes no penalty window, so it cannot
                // penalise the tokens it accepts; the request's other keys are unchanged)
                const bool try_spec = (r.spec < 0 ? spec : r.spec != 0) && !cool && !pen_on;
                if (try_spec) ++spec_rounds;
                if (!round(m, tok, room, try_spec, r.conf >= 0 ? r.conf : conf_min, r.temperature, r.top_p, r.top_k,
                           r.min_p, r.seed, counter, got,
                           off, acc, err, r.cum, pen_p, &pen_seq)) {
                    if (gpu_fatal_text(err)) die_gpu_fatal(err, io);
                    std::fprintf(stderr, "ds4: %s\n", err.c_str());
                    finish = "cancel";
                    break;
                }
                if (rb_req) {   // DS4_ROLLBACK: a stand-in brake in this round rewinds the request to a restore point before its first flip
                    int64_t bf = -1, bl = -1;
                    float bo = 0.0f, bn = 0.0f;
                    if (m.rollback_brake(bf, bl, bo, bn)) {
                        if (rb_rewinds >= strata::ds4::rb::kMaxRewinds) {
                            std::fprintf(stderr, "ds4 serve: rollback: %d rewinds in this request, no more; the brake's budget %.3f -> %.3f applies from here\n",
                                         rb_rewinds, (double) bo, (double) bn);
                        } else {
                            int64_t rtag = 0, rfrom = 0, rto = 0;
                            std::string rerr;
                            const int rr = m.rollback_rewind(bf >= 0 ? bf : (int64_t) m.pos(), rb_hold.released(), rtag, rfrom, rto, rerr);
                            if (rr > 0) {
                                const RbAux* ax = nullptr;
                                for (const RbAux& a : rb_aux)
                                    if (a.tag == rtag) ax = &a;
                                if (ax == nullptr || !rb_hold.truncate(rtag)) {   // (cannot happen: every point has its aux and was not released)
                                    io.printf("ERR rollback: the restore point's bookkeeping was lost, so the conversation is dropped\n");
                                    io.flush();
                                    nan_stop = true;
                                    finish = "cancel";
                                    break;
                                }
                                const long long dropped = produced - rtag;
                                tok = ax->tok;
                                counter = ax->counter;
                                if (pen_on) pen_seq.resize(ax->pen_len - 1);   // the history as the point saw it, without `tok` (the loop's top emits it again)
                                rb_aux.erase(std::remove_if(rb_aux.begin(), rb_aux.end(), [&](const RbAux& a) { return a.tag > rtag; }), rb_aux.end());
                                produced = rtag;
                                got.clear();
                                cool = false;
                                ++rb_rewinds;
                                rb_regen += dropped;
                                std::fprintf(stderr, "ds4 serve: rollback: rewound %lld tokens to position %lld (positions %lld -> %lld, flips at positions "
                                                     "%lld..%lld), budget %.3f -> %.3f\n",
                                             dropped, (long long) rto, (long long) rfrom, (long long) rto, (long long) bf, (long long) bl,
                                             (double) bo, (double) bn);
                                // (the Monitor's view: the rewind itself, with how many tokens are redone and the position the request is back at)
                                io.printf("RB R %lld %lld %d\n", dropped, (long long) rtag, rb_rewinds);
                                io.flush();
                                continue;   // (the loop's top sends the point's token again)
                            }
                            if (rr < 0) {
                                std::fprintf(stderr, "ds4 serve: rollback: %s\n", rerr.c_str());
                                io.printf("ERR rollback: the restore point could not be put back, so the conversation is dropped\n");
                                io.flush();
                                nan_stop = true;   // (ends the request on its ERR line and drops the conversation, as the NaN stop does)
                                finish = "cancel";
                                break;
                            }
                            std::fprintf(stderr, "ds4 serve: rollback: no restore point is left unsent%s; the brake's budget %.3f -> %.3f applies from here\n",
                                         rerr.empty() ? "" : (" (" + rerr + ")").c_str(), (double) bo, (double) bn);
                        }
                    }
                }
                d_off += off;
                d_acc += acc;
                cool = try_spec && off == 0;
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        if (rb_req) {   // DS4_ROLLBACK: the request's end - every held token goes out (an ended request makes no more rewinds); an ERR drops them
            if (!nan_stop) {
                int out_t = 0;
                while (rb_hold.next_flush(out_t)) io.printf("T %d\n", out_t);
                io.flush();
            }
            std::fprintf(stderr, "ds4 serve: rollback: %d rewinds, %lld tokens regenerated, hold-back %lld\n", rb_rewinds, rb_regen,
                         (long long) strata::ds4::rb::kHoldTokens);
        }
        // (a stop within accepted drafts leaves the state past it: the next prompt shares less with it, and goes back to
        //  the checkpoint at this prompt's end)
        stat_line();
        const double t2 = now_ms();
        // (a request that ended on an ERR line - the NaN stop above - is over with that line: a DONE after it would be read by the
        //  next request as its own, and every answer after it would arrive one request late)
        if (!nan_stop) {
            io.printf("DONE %lld %zu %.1f %.1f %s %lld %lld %zu 0 0\n", produced, r.ids.size(), t1 - t0, t2 - t1, finish,
                        d_acc, d_off, from);
            io.flush();
        }
        const auto& s = m.stats();
        if (admit < 0)   // (a solo request's whole run is this one's; an admitted one prints its line at its end, below or at its BDONE)
            summary_line(r.ids.size(), from, t1 - t0, produced, t2 - t1, true);
        if (d_off > 0) std::fprintf(stderr, "maya ds4 serve: drafts %lld of %lld kept; %s\n", d_acc, d_off,
                                    per_position(s_dec, s).c_str());
        else if ((r.spec < 0 ? spec : r.spec != 0) && m.draft_block() > 0)   // the drafter is loaded and the request asked for drafts
            std::fprintf(stderr, "maya ds4 serve: this request did not draft (the drafter is loaded): %s\n",
                         no_draft_reason(pen_on, spec_rounds, produced, r.conf >= 0 ? r.conf : conf_min).c_str());
        {   // DS4_PROF in serve mode (6 Nov: the one-shot run printed it, serving did not): this request's decode tokens, by stage
            static double pm_prev[6] = {0, 0, 0, 0, 0, 0};
            static double pt_prev = 0;
            const double pt = (double) s.prof_tokens - pt_prev;
            if (pt > 0) {
                double v[6], sum = 0;
                for (int i = 0; i < 6; ++i) {
                    v[i] = (s.prof_ms[i] - pm_prev[i]) / pt;
                    sum += v[i];
                    pm_prev[i] = s.prof_ms[i];
                }
                pt_prev = (double) s.prof_tokens;
                std::fprintf(stderr, "maya ds4 serve: GPU per token (DS4_PROF, %.0f tokens): %.2f ms - between layers %.2f, attention %.2f, "
                                     "routing + shared expert %.2f, experts gate/up %.2f, waiting for the CPU lane %.2f, down + post %.2f\n",
                             pt, sum, v[0], v[1], v[2], v[3], v[4], v[5]);
                // the CPU lane's own split, this request: its time in cpu_experts, of which waiting for the RAM store's reads
                static double cpu_prev = 0, sw_prev = 0;
                static int64_t hit_prev = 0, mis_prev = 0;
                const double cpu = (s.cpu_ms - cpu_prev) / pt, sw = (s.store_wait_ms - sw_prev) / pt;
                const int64_t hits = s.store_hits - hit_prev, mis = s.store_misses - mis_prev;
                cpu_prev = s.cpu_ms;
                sw_prev = s.store_wait_ms;
                hit_prev = s.store_hits;
                mis_prev = s.store_misses;
                std::fprintf(stderr, "maya ds4 serve: CPU lane per token (DS4_PROF): %.2f ms - waiting for the RAM store's reads %.2f, "
                                     "the rest (compute, hand-offs) %.2f; store %lld hits, %lld misses this request (%.1f%% hit)\n",
                             cpu, sw, cpu - sw, (long long) hits, (long long) mis,
                             hits + mis > 0 ? 100.0 * (double) hits / (double) (hits + mis) : 0.0);
            }
        }
        // (--batch: a router flag this request left behind must not end the next slot's step; its state is dropped)
        const bool late_nan = batched && !nan_stop && m.router_nonfinite();
        bool slot_cont = false;   // (the request decodes on in its slot: its summary line is printed at the slot's BDONE)
        if (admit >= 0 && !nan_stop) {   // BADM <slot> <1 = decodes on in the batch windows | 0 = done>
            const bool cont = !late_nan && produced == 1 && admit_max_new > 1 && std::strcmp(finish, "length") == 0 &&
                              !in.stop.load() && m.pos() < m.max_context();
            if (cont) {
                slot_cont = true;
                BSlot& sl = bs[admit];
                sl = BSlot{};
                sl.active = true;
                sl.x = tok;   // picked and sent; the slot's first window feeds it
                sl.produced = 1;
                sl.max_new = admit_max_new;
                sl.temperature = r.temperature;
                sl.top_p = r.top_p;
                sl.top_k = r.top_k;
                sl.min_p = r.min_p;
                sl.seed = r.seed;
                sl.standin_floor = r.standin_floor;
                sl.standin_mult = r.standin_mult;
                sl.pen = r.pen;   // (penalties: the history the solo path had at this token, its last token included)
                sl.pen_seq = pen_on ? pen_seq : std::vector<int32_t>();
                if (pen_on) std::fprintf(stderr, "ds4 batch: slot %d keeps the request's penalties (window %d, history %zu tokens)\n", admit, r.pen.last_n, sl.pen_seq.size());
                // DS4_ROLLBACK: the request's restore points, rewinds and hold-back go with the slot. Its admission token went out with the
                // request's own hold-back (the flush above), so the slot's hold starts with that token as sent.
                sl.spec = r.spec < 0 ? spec : r.spec != 0;   // (the request's spec key over the engine's, as the solo loop reads it)
                sl.conf = r.conf >= 0 ? r.conf : conf_min;
                sl.cum = r.cum;
                sl.cool = false;
                sl.rb = rb_req;
                if (rb_req) {
                    for (const RbAux& a : rb_aux) sl.rbaux.push_back({a.tag, a.tok, a.counter, a.pen_len});
                    sl.rewinds = rb_rewinds;
                    sl.regen = rb_regen;
                    sl.hold.push(tok);
                    sl.hold.sent_before(1);
                }
                sl.counter = counter;
                sl.t0 = now_ms();
                sl.ad_prompt = r.ids.size();
                sl.ad_reused = from;
                sl.ad_read_ms = t1 - t0;
            }
            io.printf("BADM %d %d\n", admit, cont ? 1 : 0);
            io.flush();
        }
        if (admit >= 0 && !slot_cont)   // (an admitted request that ends here: its own line, with a rate only from two or more tokens)
            summary_line(r.ids.size(), from, t1 - t0, produced, t2 - t1, produced >= 2);
        m.request_end(produced);
        if (late_nan) {
            m.reset();
            held.clear();
        }
        if (nan_stop) {   // (its state holds the NaNs: the next request starts from nothing)
            m.reset();
            held.clear();
        }
        {   // the expert profile (and the learned stand-in pairs) at most every 2 minutes, not after every request (6 Nov overhead
            // audit); the engine's end still saves them
            static auto prof_last = std::chrono::steady_clock::now() - std::chrono::hours(1);
            if (std::chrono::steady_clock::now() - prof_last >= std::chrono::minutes(2)) {
                prof_last = std::chrono::steady_clock::now();
                m.save_profile();
            }
        }
        // DS4_KV_REFRESH=1 (opt-in; Strata addition): the K/V rows of this answer were written by decode steps of one token, the only steps that
        // take stand-ins (feed_windows: d_standin && T == 1).  While the server is idle (DS4_KV_REFRESH_IDLE_MS of silence, default 3000), the
        // answer's tokens are read again through feed() - windows or chunks of two or more tokens, which route exactly (set_prompt_exact:
        // chunks without STRATA_PREFILL_STANDIN) - from the checkpoint at
        // the prompt's end, so the conversation the next turn continues holds exact rows.  Best effort: a request that arrives first stops it
        // (the state is back at the prompt's end and the next request reads the answer again, as it does after a stop).  The next-token
        // logits before and after are compared and logged: the measure of what the noise was.
        static const bool kv_refresh = [] {
            const char* v = std::getenv("DS4_KV_REFRESH");
            return v != nullptr && std::atoi(v) != 0;
        }();
        // (--batch: the refresh is the request's own state's, and only while no slot decodes: a slot's own steps are not idle time)
        const bool slots_decoding = batched && (any_active(bs));
        if (kv_refresh && held.empty() && !in.stop.load() && !slots_decoding) {
            if (batched) m.select_slot(req_state);
            static const long long idle_ms = [] {
                const char* v = std::getenv("DS4_KV_REFRESH_IDLE_MS");
                return v != nullptr ? std::max(0LL, std::atoll(v)) : 0LL;   // (0: the moment the answer is done; a request already waiting skips it)
            }();
            const int64_t pos_end = m.pos();
            const size_t n_gen = pos_end > (int64_t) total ? (size_t) (pos_end - (int64_t) total) : 0;
            size_t n_ref = std::min<size_t>(n_gen, (size_t) std::max(0LL, produced));
            // a last window of one token would take stand-ins (T == 1): in the windows path leave that token for the next turn's read
            if (n_ref >= 2 && n_ref < 512 && n_ref % 16 == 1) --n_ref;
            if (n_ref >= 2 && m.restorable((int64_t) total) == (int64_t) total && in.quiet_for(idle_ms)) {
                static int64_t sum_n = 0, sum_same = 0, sum_cmp = 0;
                static double sum_kl = 0, sum_s = 0;
                const std::vector<int32_t> gen(m.tokens().begin() + (std::ptrdiff_t) total, m.tokens().begin() + (std::ptrdiff_t) (total + n_ref));
                std::vector<float> before;
                const bool have_before = n_ref == n_gen && m.logits(before) && !before.empty() && before.size() % (size_t) m.vocab() == 0;
                const size_t V = (size_t) m.vocab();
                const double tr0 = now_ms();
                std::string rerr;
                m.set_progress(nullptr);   // (the prompt's PP lines are not this)
                // A request that arrives meanwhile is made to wait for a refresh that will end soon (the answer's tokens are what that request, if it
                // continues this conversation, would read anyway - and exactly); one that would take long (n_ref / 40 tok/s above
                // DS4_KV_REFRESH_MAX_WAIT_S, default 20) is stopped for it.  A STOP, QUIT or the end of the input always stops it.
                static const double max_wait_s = [] {
                    const char* v = std::getenv("DS4_KV_REFRESH_MAX_WAIT_S");
                    return v != nullptr ? std::max(0.0, std::atof(v)) : 20.0;
                }();
                const bool protect = (double) n_ref / 40.0 <= max_wait_s;
                m.set_cancel([&in, protect] { return in.stop.load() || (!protect && in.pending()); });
                bool rok = m.restore((int64_t) total) && m.pos() == (int64_t) total;
                m.set_prompt_exact(true);   // (STRATA_PREFILL_STANDIN: not for this re-read)
                if (rok) rok = m.feed(gen.data(), (int) n_ref, 1, rerr);
                m.set_prompt_exact(false);
                const bool cut = !rok && m.cancelled();
                m.set_cancel(nullptr);
                if (!rok) {
                    // the state past the prompt's end is not usable after a stopped run: back to it; the next request reads the answer
                    if (!(m.restore((int64_t) total) && m.pos() == (int64_t) total)) {
                        m.reset();
                        held.clear();
                    }
                    std::fprintf(stderr, "ds4 kv-refresh: %s after %.0f ms; the state is back at the prompt's end (%zu tokens)\n",
                                 cut ? "a request arrived" : ("failed: " + rerr).c_str(), now_ms() - tr0, total);
                } else {
                    const double ms = now_ms() - tr0;
                    char cmp[200] = "";
                    std::vector<float> after;
                    if (have_before && m.logits(after) && after.size() == before.size()) {
                        // the last row of each: the distribution the next token is drawn from
                        const float* a = before.data() + before.size() - V;
                        const float* b = after.data() + after.size() - V;
                        double ma = a[0], mb = b[0];
                        for (size_t i = 1; i < V; ++i) {
                            ma = std::max<double>(ma, a[i]);
                            mb = std::max<double>(mb, b[i]);
                        }
                        double za = 0, zb = 0;
                        for (size_t i = 0; i < V; ++i) {
                            za += std::exp((double) a[i] - ma);
                            zb += std::exp((double) b[i] - mb);
                        }
                        double kl = 0;
                        size_t ia = 0, ib = 0;
                        for (size_t i = 0; i < V; ++i) {
                            const double pa = std::exp((double) a[i] - ma) / za, lb = (double) b[i] - mb - std::log(zb);
                            if (pa > 1e-12) kl += pa * (std::log(pa) - lb);
                            if (a[i] > a[ia]) ia = i;
                            if (b[i] > b[ib]) ib = i;
                        }
                        ++sum_cmp;
                        sum_same += ia == ib;
                        sum_kl += kl;
                        std::snprintf(cmp, sizeof cmp, "; next token: top-1 %s, KL %.5f nats (over %lld refreshed answers: top-1 same %lld, mean KL %.5f)",
                                      ia == ib ? "same" : "CHANGED", kl, (long long) sum_cmp, (long long) sum_same, sum_kl / (double) sum_cmp);
                    }
                    sum_n += (int64_t) n_ref;
                    sum_s += ms / 1000.0;
                    std::fprintf(stderr, "ds4 kv-refresh: %zu answer tokens read again exactly in %.1f s (%.1f tok/s, context %lld)%s\n", n_ref, ms / 1000.0,
                                 ms > 0 ? 1000.0 * (double) n_ref / ms : 0.0, (long long) m.pos(), cmp);
                    (void) sum_n;
                    (void) sum_s;
                    if (std::getenv("DS4_REUSE_DEBUG") != nullptr) {
                        std::string cps;
                        for (int64_t p : m.check_positions()) cps += std::to_string((long long) p) + " ";
                        std::fprintf(stderr, "ds4 kv-refresh: after it the state holds %zu tokens, pos %lld, checkpoints at: %s\n", m.tokens().size(), (long long) m.pos(), cps.c_str());
                    }
                }
            }
        }
    }
    // the engine ends (QUIT or the end of its input): the conversation in the model is set aside, and every one in
    // RAM is written to the folder, so the next run reads on from them
    if (slot_max > 0) {
        if (batched) {   // --batch: every idle state's conversation is set aside (a state's own pictures list decides, as in the request path)
            for (int sidx = 0; sidx < (int) held_of.size(); ++sidx) {   // (the slots, then the main state)
                if (sidx < nslots && bs[sidx].active) continue;   // (a slot still decoding: its steps end with the engine)
                m.select_slot(sidx);
                const std::vector<Pic>& hl = sidx == held_owner ? held : held_of[sidx];
                if (hl.empty()) slot_put(" as the engine ended");
            }
        } else if (held.empty())
            slot_put(" as the engine ended");
        size_t written = 0;
        while (true) {   // (a write can take the folder's least recently used conversation away: the list is asked again)
            size_t i = SIZE_MAX;
            for (size_t k = 0; k < slots.size(); ++k)
                if (slots[k].data) {
                    i = k;
                    break;
                }
            if (i == SIZE_MAX) break;
            if (slot_write_file(slots[i])) ++written;
            else slot_drop(i);   // (its state could not be written: there is nothing more to do at the engine's end)
        }
        if (written > 0) {
            int ram = 0, disk = 0;
            slot_count(ram, disk);
            char msg[256];
            std::snprintf(msg, sizeof msg, "wrote %zu conversation(s) to %s; %d there in all", written,
                          slot_dir.string().c_str(), disk);
            note(msg);
        }
    }
    m.save_profile();
    return 0;
}


// ---- Strata addition: teacher-forced scoring (the quality gate) -------------------------------------------------
// --score IDS.json --score-out RUN.tsv: every segment of a tools/quant_quality.py ids file (name + ids) is read through
// the model from a fresh state; per position the log-probability of the text's next token and the 64 most likely
// tokens go out in the STRATA_LOGPOS row format that `quant_quality.py compare` reads (natural logs, full-vocabulary
// log-softmax in double).  RUN.tsv.seg.json lists each segment's first line and size.
struct ScoreSeg {
    std::string name;
    std::vector<int> ids;
};

bool read_score_ids(const std::string& path, std::vector<ScoreSeg>& segs, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = path + ": cannot open";
        return false;
    }
    std::string s;
    char buf[1 << 16];
    size_t k;
    while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, k);
    std::fclose(f);
    size_t p = 0;
    for (;;) {
        const size_t n0 = s.find("\"name\"", p);
        if (n0 == std::string::npos) break;
        const size_t q0 = s.find('"', s.find(':', n0) + 1);
        const size_t q1 = s.find('"', q0 + 1);
        const size_t i0 = s.find("\"ids\"", q1);
        if (q0 == std::string::npos || q1 == std::string::npos || i0 == std::string::npos) break;
        const size_t b0 = s.find('[', i0), b1 = s.find(']', b0);
        if (b0 == std::string::npos || b1 == std::string::npos) break;
        ScoreSeg g;
        g.name = s.substr(q0 + 1, q1 - q0 - 1);
        g.ids = parse_ids(s.substr(b0 + 1, b1 - b0 - 1));
        segs.push_back(std::move(g));
        p = b1;
    }
    if (segs.empty()) {
        err = path + ": no segments (expected quant_quality.py's ids file)";
        return false;
    }
    return true;
}

int score(strata::ds4::Model& m, const std::string& ids_path, const std::string& out_path, int window, int eos) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err)) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    // DS4_SCORE_PREFIX=N (a test of the long-prompt layer skip): the segments are joined into one stream, its first N
    // tokens are read as one prompt (logits of the last row only: the path a long prompt takes, where the skip applies)
    // and only the positions after them are scored, in windows
    const long long prefix_n = std::getenv("DS4_SCORE_PREFIX") ? std::atoll(std::getenv("DS4_SCORE_PREFIX")) : 0;
    if (prefix_n > 0 && segs.size() > 1) {
        ScoreSeg all;
        all.name = "concat";
        for (const ScoreSeg& sg : segs) all.ids.insert(all.ids.end(), sg.ids.begin(), sg.ids.end());
        segs.assign(1, all);
    }
    std::FILE* out = std::fopen(out_path.c_str(), "wb");
    std::FILE* sj = std::fopen((out_path + ".seg.json").c_str(), "wb");
    if (out == nullptr || sj == nullptr) {
        std::fprintf(stderr, "strata-dsv41: cannot write %s\n", out_path.c_str());
        return 1;
    }
    std::fprintf(sj, "{\"segments\": [");
    const int V = m.vocab();
    long long line = 0;
    std::vector<float> lg;
    std::vector<int> order;
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        const long long first = line;
        double sum_nll = 0.0;
        long long top1 = 0, cnt = 0;
        size_t a0 = 0;
        if (prefix_n > 0 && (size_t) prefix_n + 1 < ids.size()) {
            a0 = (size_t) prefix_n;
            if (!m.feed(ids.data(), (int) a0, 1, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
        }
        for (size_t a = a0; a + 1 < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - 1 - a);   // (positions a .. a+T-1 are scored)
            if (!m.feed(ids.data() + a, T, T, err) || !m.logits(lg) || lg.size() < (size_t) T * (size_t) V) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.empty() ? "no logits" : err.c_str());
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const float* r = lg.data() + (size_t) t * (size_t) V;
                float mx = r[0];
                for (int v = 1; v < V; ++v) mx = std::max(mx, r[v]);
                double z = 0.0;
                for (int v = 0; v < V; ++v) z += std::exp((double) (r[v] - mx));
                const double lz = std::log(z) + (double) mx;
                order.resize((size_t) V);
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + 64, order.end(), [&](int x, int y) {
                    return r[x] > r[y] || (r[x] == r[y] && x < y);
                });
                const int tgt = ids[a + (size_t) t + 1];
                const double lt = (double) r[tgt] - lz;
                const double la = (double) r[order[0]] - lz;
                const double le = eos >= 0 && eos < V ? (double) r[eos] - lz : -1e30;
                // logp(target) with the end token left out of the distribution, as the engine's row has it
                const double lt_ne = tgt == eos ? lt : std::log(std::max(1e-300, std::exp(lt) / std::max(1e-300, 1.0 - std::exp(le))));
                std::fprintf(out, "%zu\t%d\t%.6f\t%d\t%.6f\t%d\t%.6f\t%.6f", a + (size_t) t, tgt, lt, order[0], la,
                             order[0] == tgt ? 1 : 0, le, lt_ne);
                for (int j = 0; j < 64; ++j) std::fprintf(out, "\t%d:%.6f", order[(size_t) j], (double) r[order[(size_t) j]] - lz);
                std::fprintf(out, "\n");
                ++line;
                ++cnt;
                top1 += order[0] == tgt;
                sum_nll -= lt;
            }
            a += (size_t) T;
        }
        std::fprintf(sj, "%s{\"name\": \"%s\", \"first_line\": %lld, \"end_line\": %lld, \"n\": %lld, \"ppl\": %.6f, \"top1\": %.6f}", si ? ", " : "",
                     segs[si].name.c_str(), first, first + cnt, cnt, std::exp(sum_nll / (double) std::max(1LL, cnt)),
                     (double) top1 / (double) std::max(1LL, cnt));
        std::fprintf(stderr, "score %s: %lld positions, ppl %.4f, top-1 %.4f (%.0f s)\n", segs[si].name.c_str(), cnt,
                     std::exp(sum_nll / (double) std::max(1LL, cnt)), (double) top1 / (double) std::max(1LL, cnt),
                     (now_ms() - t0) / 1000.0);
        std::fflush(out);
    }
    std::fprintf(sj, "]}\n");
    std::fclose(sj);
    std::fclose(out);
    return 0;
}
// ---- Strata H100 addition: profile run -------------------------------------------------------------------------
// --profile-run IDS.json: every segment is fed through the model from a fresh state (no logits); the engine's expert
// profile (--expert-profile FILE, counts a layer and expert) and DS4_TRACE collect the routing.  The profile is saved
// every 10 segments.  --window sets the chunk (a chunked prompt path above 16).
int profile_run(strata::ds4::Model& m, const std::string& ids_path, int window) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err)) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    const double t0 = now_ms();
    long long tot = 0;
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            if (!m.feed(ids.data() + a, T, 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        tot += (long long) ids.size();
        std::fprintf(stderr, "profile-run %zu/%zu %s: %zu tokens, %lld in all, %.0f s, %.1f tok/s\n", si + 1, segs.size(),
                     segs[si].name.c_str(), ids.size(), tot, (now_ms() - t0) / 1000.0, 1000.0 * (double) tot / (now_ms() - t0));
        if ((si + 1) % 10 == 0) m.save_profile();
    }
    m.save_profile();
    return 0;
}
// ---- Strata H100 addition: DSpark acceptance log ---------------------------------------------------------------
// --spec-eval IDS.json --n N: each segment is a prompt: fed from reset, then N greedy tokens decoded with the drafter, every
// draft verified (--dspark-conf 0); DS4_ROUND_LOG=file gets a line a round (segment name, drafts, accepted, confidences).
int spec_eval(strata::ds4::Model& m, const std::string& ids_path, int n, int window, float conf_min, bool spec) {
    std::vector<ScoreSeg> segs;
    std::string err;
    if (!read_score_ids(ids_path, segs, err)) {
        std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
        return 1;
    }
    if (const char* f = std::getenv("DS4_ROUND_LOG")) g_round_log = std::fopen(f, "wb");
    const double t0 = now_ms();
    for (size_t si = 0; si < segs.size(); ++si) {
        const std::vector<int>& ids = segs[si].ids;
        g_round_tag = segs[si].name;
        m.reset();
        for (size_t a = 0; a < ids.size();) {
            const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
            const bool last = a + (size_t) T == ids.size();
            if (!m.feed(ids.data() + a, T, last ? 1 : 0, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            a += (size_t) T;
        }
        unsigned long long counter = 0;
        int tok = m.sample(0.0f, 1.0f, 1, 0.0f, 1, counter++);
        std::vector<int> got;
        int emitted = 1;
        long long rounds = 0, acc_all = 0;
        bool stop = false;
        while (emitted < n && !stop) {
            int off = 0, acc = 0;
            if (!round(m, tok, n - emitted, spec, conf_min, 0.0f, 1.0f, 1, 0.0f, 1, counter, got, off, acc, err)) {
                std::fprintf(stderr, "strata-dsv41: %s\n", err.c_str());
                return 1;
            }
            ++rounds;
            acc_all += acc;
            for (int t : got) {
                ++emitted;
                if (t == 1) stop = true;
            }
            tok = got.back();
        }
        std::fprintf(stderr, "spec-eval %zu/%zu %s: prompt %zu, %d tokens, %lld rounds, %.2f tokens a round, accepted %lld (%.0f s)\n", si + 1,
                     segs.size(), segs[si].name.c_str(), ids.size(), emitted, rounds, (double) (emitted - 1) / (double) std::max(1LL, rounds),
                     acc_all, (now_ms() - t0) / 1000.0);
        if (g_round_log != nullptr) std::fflush(g_round_log);
    }
    return 0;
}
}  // namespace

#ifndef DS4_BUILD_ID
#define DS4_BUILD_ID "unknown"
#endif

#if defined(STRATA_METAL)
#include "sampler_stat.inc"
#endif
int ds4_main(int argc, char** argv, strata::core::IoChannel& io) {
    strata::ds4::os::fine_timer();
    if (const char* st = std::getenv("DS4_IO_SELFTEST"); st != nullptr && std::atoi(st) != 0) {   // (FILE-READ: the read path, its counters and the DS4_IO_CPUS planner on a scratch file; =2 ends here)
        const bool pass = strata::ds4::io_selftest();
        if (std::atoi(st) >= 2) return pass ? 0 : 1;
    }
    if (const char* sq = std::getenv("DS4_STANDIN_REQ_SELFTEST"); sq != nullptr && std::atoi(sq) != 0) {   // (S14: the request strictness's pure parts; =2 ends here)
        const bool pass = strata::ds4::standin_req::selftest();
        if (std::atoi(sq) >= 2) return pass ? 0 : 1;
    }
    if (const char* st = std::getenv("DS4_RB_SELFTEST"); st != nullptr && std::atoi(st) != 0) {   // (DS4_ROLLBACK's ring, choice and hold-back on synthetic positions; =2 ends here)
        const bool pass = strata::ds4::rb::selftest();
        if (std::atoi(st) >= 2) return pass ? 0 : 1;
    }
    if (const char* st = std::getenv("DS4_PEN_SELFTEST"); st != nullptr && std::atoi(st) != 0) {   // (the request penalties' arithmetic, windows and parsing values on hand-computed examples, no GPU; =2 ends here)
        const bool pass = strata::ds4::penalty::selftest();
        if (std::atoi(st) >= 2) return pass ? 0 : 1;
    }
    if (const char* st = std::getenv("DS4_TUNE_SELFTEST"); st != nullptr && std::atoi(st) != 0) {   // (Q6: the tuner's and the learner's statistics on built-in examples; =2 ends here)
        const bool pass = strata::ds4::tune_selftest();
        if (std::atoi(st) >= 2) return pass ? 0 : 1;
    }
    if (const char* st = std::getenv("DS4_LOWRANK_SELFTEST"); st != nullptr && std::atoi(st) != 0) {   // (Q4: the fit, the record and the reader on synthetic data, GPU-free; =2 ends here)
        const bool pass = strata::ds4::lowrank_selftest();
        if (std::atoi(st) >= 2) return pass ? 0 : 1;
    }
#if defined(STRATA_METAL)
    if (argc > 1 && std::string(argv[1]) == "--sampler-test") return sampler_stat::run(argc - 1, argv + 1);   // (the sampler's statistics harness)
#endif
#if defined(__APPLE__)
    if (std::getenv("DS4_BT")) {   // a crash prints where it was (no debugger on the Mac box)
        signal(SIGSEGV, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(139); });
        signal(SIGBUS, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(138); });
        signal(SIGABRT, [](int) { void* fr[40]; const int n = backtrace(fr, 40); backtrace_symbols_fd(fr, n, 2); _exit(134); });
    }
#endif
    strata::ds4::Options o;
    std::string ids_s, dump, eos = "1";
    int n = 0, window = 0;   // (0: the model's feed unit - a whole prompt on the chunked path; 16 for the scoring runs)
    bool spec = true, spec_asked = false;
    long long batch_n = 0, batch_context = 0;
    float temp = 0.0f;   // the CLI's sampling (0: greedy)
    unsigned long long cli_seed = 1;
    bool serve_mode = false, vision_resident = false;
    bool pack_info_mode = false;
    std::string images, enc_rgb, enc_out;
    std::string score_ids, score_out, prof_ids, spec_ids;
    int enc_w = 0, enc_h = 0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* what) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--pack") o.pack = val("--pack");
        else if (a == "--batch") batch_n = std::atoll(val("--batch").c_str());
        else if (a == "--batch-context") batch_context = std::atoll(val("--batch-context").c_str());
        else if (a == "--batch-interleave-gate") g_batch_gate_pct = std::clamp(std::atoi(val("--batch-interleave-gate").c_str()), 0, 100);
        else if (a == "--batch-defer-pct") g_batch_defer_pct = std::max(0, std::atoi(val("--batch-defer-pct").c_str()));
        else if (a == "--batch-quantum-ms") g_batch_quantum_ms = std::max(0LL, std::atoll(val("--batch-quantum-ms").c_str()));
        else if (a == "--gpus") {
            for (int g : parse_ids(val("--gpus"))) o.gpus.push_back(g);
        } else if (a == "--max-context") o.max_context = std::atoll(val("--max-context").c_str());
        else if (a == "--kv-grow") o.kv_grow = true;          // (report only: docs/KV-GROW-ds.md)
        else if (a == "--no-kv-grow") o.kv_grow = false;
        else if (a == "--reserve-mib") {
            o.reserve_mib = std::atoll(val("--reserve-mib").c_str());
            o.reserve_set = true;
        }
        else if (a == "--vram-experts") { o.vram_experts = std::atof(val("--vram-experts").c_str()); o.vram_experts_auto = false; }
        else if (a == "--vram-budget-mib") o.vram_budget_mib = std::max<int64_t>(0, std::atoll(val("--vram-budget-mib").c_str()));
        else if (a == "--arena-max-mib") o.arena_max_mib = std::max<int64_t>(0, std::atoll(val("--arena-max-mib").c_str()));
        else if (a == "--cpu-threads") o.cpu_threads = std::atoi(val("--cpu-threads").c_str());
        else if (a == "--expert-profile") o.profile = val("--expert-profile");
        else if (a == "--profile-readonly") o.profile_readonly = true;   // (read the placement, never write the counts back)
        else if (a == "--ssd-cache") o.ssd_cache_gb = std::atof(val("--ssd-cache").c_str());
        else if (a == "--ssd-policy") {
            const std::string v = val("--ssd-policy");
            o.ssd_policy = v == "lfu" ? 1 : v == "lfulru" ? 2 : 0;
        }
        else if (a == "--eos") eos = val("--eos");
        else if (a == "--no-expert-cache") o.expert_cache = false;
        else if (a == "--dspark") {
            const std::string v = val("--dspark");
            spec = v != "off";
            spec_asked = v == "on";
            o.dspark = v != "none";   // none: not even loaded
            o.dspark_auto = v == "auto";
        } else if (a == "--dspark-conf") o.dspark_conf = (float) std::atof(val("--dspark-conf").c_str());
        else if (a == "--experts") {
            const std::string v = val("--experts");
            o.experts = v == "auto" ? -1 : std::max(1, std::atoi(v.c_str()));
        }
        else if (a == "--dspark-block") o.dspark_block = std::max(0, std::atoi(val("--dspark-block").c_str()));
        else if (a == "--dspark-depth") g_spec_depth = std::max(1, std::atoi(val("--dspark-depth").c_str()));
        else if (a == "--tp") o.tp = std::max(1, std::atoi(val("--tp").c_str()));
        else if (a == "--prefill-chunk") o.prefill_chunk = std::max(0, std::atoi(val("--prefill-chunk").c_str()));
        else if (a == "--threads") o.threads = val("--threads") != "off";
        else if (a == "--vision") o.vision = val("--vision") != "off";
        else if (a == "--vision-resident") vision_resident = true;
        else if (a == "--mmap-experts") {
            const std::string v = val("--mmap-experts");
            o.mmap_experts = v == "on" ? 1 : v == "off" ? 0 : -1;
        } else if (a == "--images") images = val("--images");
        else if (a == "--encode-image") enc_rgb = val("--encode-image");
        else if (a == "--dump-image") enc_out = val("--dump-image");
        else if (a == "--size") {
            const std::string v = val("--size");
            enc_w = std::atoi(v.c_str());
            enc_h = v.find('x') != std::string::npos ? std::atoi(v.c_str() + v.find('x') + 1) : 0;
        }
        else if (a == "--temperature") temp = (float) std::atof(val("--temperature").c_str());
        else if (a == "--seed") cli_seed = std::strtoull(val("--seed").c_str(), nullptr, 10);
        else if (a == "--verbose" || a == "-v") {
            o.verbose = true;
            std::fprintf(stderr, "ds4: build %s (%s)\n", DS4_BUILD_ID, STRATA_VERSION);
        } else if (a == "--version") {
            io.printf("strata-dsv41 %s build %s\n", STRATA_VERSION, DS4_BUILD_ID);
            return 0;
        }
        else if (a == "--ids") ids_s = val("--ids");
        else if (a == "--n") n = std::atoi(val("--n").c_str());
        else if (a == "--window") window = std::max(1, std::atoi(val("--window").c_str()));   // (> 16: the chunked prompt path)
        else if (a == "--dump-logits") dump = val("--dump-logits");
        else if (a == "--score") score_ids = val("--score");
        else if (a == "--score-out") score_out = val("--score-out");
        else if (a == "--profile-run") prof_ids = val("--profile-run");
        else if (a == "--spec-eval") spec_ids = val("--spec-eval");
        else if (a == "--serve") serve_mode = true;
        else if (a == "--pack-info") pack_info_mode = true;
        else if (a == "--layer-split") (void) val("--layer-split");   // the server's (this engine balances its own split)
        else if (a == "--help" || a == "-h") {
            usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            usage();
            return 2;
        }
    }
    if (pack_info_mode) {   // the pack's description only: no device, no weights, no lock
        if (o.pack.empty()) {
            usage();
            return 2;
        }
        return strata::ds4::pack_info(o.pack, stdout);
    }
    if (o.pack.empty() || (!serve_mode && ids_s.empty() && enc_rgb.empty() && score_ids.empty() && prof_ids.empty() && spec_ids.empty())) {
        usage();
        return 2;
    }
    // --batch N (docs/BATCH-ds-stage2.md): N conversation slots, serve mode only; what cannot be kept per slot is refused. N is any
    // number from 2 up: the memory free at start decides how many fit (Model::load refuses N that do not, naming the largest).
    if (batch_n < 0 || batch_n > INT_MAX) {
        std::fprintf(stderr, "strata-dsv41: --batch %lld is not a number of slots (0, or 2 and more)\n", batch_n);
        return 2;
    }
    if (batch_context != 0 && (batch_n < 2 || batch_context < 0)) {
        std::fprintf(stderr, "strata-dsv41: --batch-context needs --batch N (2 or more) and a positive number of tokens\n");
        return 2;
    }
    if (batch_n >= 2) {   // (--batch 1: one request at a time, as without it)
        std::string why;
        if (!serve_mode) why = " it needs --serve;";
        for (const std::string& n : strata::ds4::batch::refused_env([](const char* k) { return std::getenv(k); }))
            why += " " + n + " is set (not supported per slot);";
        const char* comb = std::getenv("STRATA_BATCH_COMBINED");
        // (the combined window takes the drafter's taps and seeds each row's drafter state (Model::step_rows): no refusal with --dspark)
        if (!why.empty()) {
            std::fprintf(stderr, "strata-dsv41: --batch %lld refused:%s turn these off, or run without --batch\n", batch_n, why.c_str());
            return 2;
        }
        if (comb != nullptr && std::atoi(comb) != 0)
            std::fprintf(stderr, "ds4: --batch %lld: the combined window is on (STRATA_BATCH_COMBINED=1): %s slots' rows share one MoE pass%s\n",
                         batch_n, strata::ds4::batch::words((int) batch_n).c_str(),
                         batch_n > strata::ds4::batch::kCombinedRows ? (" (up to " + std::to_string(strata::ds4::batch::kCombinedRows) +
                                                                       " rows; the rest of the slots decode one at a time)").c_str()
                                                                     : "");
        // the DSpark drafter loads as without --batch: each slot's rounds draft from the state's own drafter (the drafter's rings and
        // caches are per state, swapped like the trunk's), and a window with a drafting slot runs that slot's round alone
        if (spec_asked || o.dspark)
            std::fprintf(stderr, "ds4: --batch %lld: the DSpark drafter loads; each slot drafts its own rounds (its state's drafter and rows)\n", batch_n);
        o.batch = (int) batch_n;
        o.batch_context = std::min<long long>(batch_context, o.max_context);   // (clamped, as the Qwen engine does; 0: max_context)
        // (DS4_MASK defaults to learn with STRATA_STANDIN, as without --batch: the mask learner is one engine-wide learner, shared by the
        //  slots' tokens, with its tests' request boundaries kept per slot state - docs/BATCH-ds-features.md.)
    }
    // --kv-grow's env, the Qwen engine's names (generate.cpp:5898-5913): STRATA_KV_GROW non-empty overrides the flag ('0' off);
    // the sizes are read when set and above zero.  Report only until growing is built (docs/KV-GROW-ds.md).
    if (const char* ev = std::getenv("STRATA_KV_GROW"); ev != nullptr && ev[0] != '\0') o.kv_grow = ev[0] != '0';
    if (const char* v = std::getenv("STRATA_KV_GROW_INIT"); v != nullptr && std::atoll(v) > 0) o.kv_grow_init = std::atoll(v);
    if (const char* v = std::getenv("STRATA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0) o.kv_grow_step = std::atoll(v);
    if (const char* v = std::getenv("STRATA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0) o.kv_grow_floor = std::atoll(v);
    if (o.profile.empty()) o.profile = o.pack + "/expert-profile.bin";   // "none": no profile
    if (o.profile == "none") o.profile.clear();
    if (o.batch > 0 && !o.profile.empty()) {
        o.profile = strata::ds4::batch::own_profile(o.profile, o.batch);
        std::fprintf(stderr, "ds4: --batch %d: the expert profile is %s (the one-at-a-time profile is left as it is)\n", o.batch, o.profile.c_str());
    }
    o.vision_only = !enc_rgb.empty();
    o.vision_lazy = serve_mode && !vision_resident && !o.vision_only;
    strata::ds4::Model m;
    std::string err;
    if (!m.load(o, err)) {
        std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
        return 1;
    }
    if (!o.vision_only) std::fprintf(stderr, "%s", m.describe().c_str());
    if (!o.vision_only) {   // the start line: whether the drafter drafts; a request's own keys (spec=0, penalties) can still turn drafts off
        const int blk = m.draft_block();
        if (blk > 0 && spec)
            std::fprintf(stderr, "ds4: DSpark: will draft: the drafter is loaded (%d-token blocks, --dspark %s, dspark_conf %.2f); "
                                 "a request that does not draft says why\n", blk, o.dspark_auto ? "auto" : "on", (double) o.dspark_conf);
        else if (blk > 0)
            std::fprintf(stderr, "ds4: DSpark: will NOT draft: the drafter is loaded but its drafts are off (--dspark off)\n");
        else {
            std::string why = m.dspark_why();
            if (why.empty()) why = o.dspark ? "the drafter is not loaded" : "--dspark none: the drafter is not loaded";
            std::fprintf(stderr, "ds4: DSpark: will NOT draft: %s\n", why.c_str());
        }
    }
    if (const char* idle = std::getenv("DS4_TEST_IDLE_MS")) std::this_thread::sleep_for(std::chrono::milliseconds(std::atoi(idle)));   // (tests: a person typing)
    if (serve_mode) return serve(m, eos, spec, o.dspark_conf, o.pack, io);
    const int window_given = window;
    if (window == 0) window = 16;   // (the scoring / profiling runs; the plain run below takes the model's feed unit)
    if (!prof_ids.empty()) return profile_run(m, prof_ids, window);
    if (!spec_ids.empty()) return spec_eval(m, spec_ids, n, window, o.dspark_conf, spec);
    if (!score_ids.empty()) return score(m, score_ids, score_out.empty() ? score_ids + ".tsv" : score_out, window, std::atoi(eos.c_str()));

    if (!enc_rgb.empty()) {   // the vision tower alone: a picture's span rows (BF16 [rows][dim]) into --dump-image
        std::vector<uint8_t> px((size_t) std::max(0, enc_w) * std::max(0, enc_h) * 3);
        std::FILE* f = std::fopen(enc_rgb.c_str(), "rb");
        const bool got = f != nullptr && !px.empty() && std::fread(px.data(), 1, px.size(), f) == px.size();
        if (f != nullptr) std::fclose(f);
        if (!got) {
            std::fprintf(stderr, "maya-ds4: %s: expected %d x %d RGB bytes (--size WxH)\n", enc_rgb.c_str(), enc_w, enc_h);
            return 1;
        }
        std::vector<uint16_t> span;
        for (int k = 0; k < 2; ++k) {   // (the second: warm)
            const double te = now_ms();
            if (!m.encode_image(px.data(), enc_w, enc_h, span, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "vision: %d x %d pixels -> a span of %zu rows in %.0f ms\n", enc_w, enc_h,
                         span.size() / (size_t) m.dim(), now_ms() - te);
        }
        std::FILE* o2 = enc_out.empty() ? nullptr : std::fopen(enc_out.c_str(), "wb");
        if (o2 != nullptr) {
            std::fwrite(span.data(), 2, span.size(), o2);
            std::fclose(o2);
        }
        return 0;
    }
    if (!ids_s.empty() && ids_s[0] == '@') {   // --ids @file: the ids in a file (a command line is 32 KB on Windows)
        std::ifstream idf(ids_s.substr(1));
        std::stringstream ss;
        ss << idf.rdbuf();
        ids_s = ss.str();
    }
    const std::vector<int> ids = parse_ids(ids_s);
    if (!images.empty()) {   // --images: a GENI file's pictures, for the prompt's spans
        std::vector<Pic> pics;
        if (!read_pics(images, pics, err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        std::vector<strata::ds4::Image> imgs;
        for (const Pic& q : pics) {
            auto rows = std::make_shared<std::vector<uint16_t>>();
            const double te = now_ms();
            if (!m.encode_image(q.rgb.data(), q.width, q.height, *rows, err)) {
                std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "picture at %lld: %d x %d pixels, %zu tokens, %.0f ms\n", (long long) q.start, q.width,
                         q.height, rows->size() / (size_t) m.dim(), now_ms() - te);
            imgs.push_back({q.start, rows});
        }
        m.set_images(std::move(imgs));
    }
    std::FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    std::vector<float> lg;
    if (window_given == 0) window = df != nullptr ? 16 : std::max(16, std::min(m.feed_unit(), 1 << 30));
    const double t0 = now_ms();
    for (size_t a = 0; a < ids.size();) {
        const int T = (int) std::min<size_t>((size_t) window, ids.size() - a);
        const bool last = a + (size_t) T == ids.size();
        const double tf0 = now_ms();
        if (!m.feed(ids.data() + a, T, df != nullptr ? T : (last ? 1 : 0), err)) {
            std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
            return 1;
        }
        if (std::getenv("DS4_FEEDLOG") != nullptr)   // each feed's time: the incremental turn (--window W: a long prefix, then a short one)
            std::fprintf(stderr, "feed at %zu: %d tokens in %.0f ms (%.1f tok/s)\n", a, T, now_ms() - tf0, 1000.0 * T / (now_ms() - tf0));
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
        a += (size_t) T;
    }
    m.set_images({});
    const double t1 = now_ms();
    std::fprintf(stderr, "prompt: %zu tokens in %.0f ms (%.2f tok/s, windows of %d)\n", ids.size(), t1 - t0,
                 1000.0 * (double) ids.size() / (t1 - t0), window);
#if defined(STRATA_METAL)
    if (ds4_dbg("DS4_SEQ_LOG")) std::fprintf(stderr, "dispatch seq after the prompt: %llu\n", ds4_dispatch_seq());
#endif
    const strata::ds4::Stats s0 = m.stats();
    if (s0.eg_rows > 0)
        std::fprintf(stderr, "prompt's Engram rows: %lld, %.1f%% without a read (repeats and the row cache), %lld read\n",
                     (long long) s0.eg_rows, 100.0 * (double) s0.eg_hits / (double) s0.eg_rows, (long long) s0.eg_reads);
    const long long io0 = io_read_bytes();
    std::vector<int> out;
    std::vector<double> tok_ms;   // (DS4_TOKLOG: each token's time since the one before - the latency ledger)
    double t_prev = t1;
    unsigned long long counter = 0;
    long long d_off = 0, d_acc = 0, rounds = 0;
    bool cool = false;
    if (n > 0) {
        int tok = m.sample(temp, 1.0f, temp > 0 ? 64 : 1, 0.0f, cli_seed, counter++);
        std::vector<int> got;
        for (;;) {
            out.push_back(tok);
            {
                const double tn = now_ms();
                tok_ms.push_back(tn - t_prev);
                t_prev = tn;
            }
            io.printf("%d,", tok);
            io.flush();
            if (ds4_dbg("DS4_PROGRESS") && out.size() % 200 == 0) {   // (sustained-run time series)
                static double tp = now_ms();
                static size_t np = 0;
                const double tn = now_ms();
                std::fprintf(stderr, "progress %zu tokens: %.2f tok/s over the last %zu\n", out.size(), 1000.0 * (double) (out.size() - np) / (tn - tp), out.size() - np);
                tp = tn;
                np = out.size();
            }
            if ((tok == 1 && std::getenv("DS4_NO_EOS") == nullptr) || (int) out.size() >= n) break;   // (DS4_NO_EOS: decode n tokens whatever)
            if (got.empty()) {
                int off = 0, acc = 0;
                const bool try_spec = spec && !cool;
                if (!round(m, tok, n - (int) out.size(), try_spec, o.dspark_conf, temp, 1.0f, temp > 0 ? 64 : 1, 0.0f,
                           cli_seed, counter, got, off, acc, err)) {
                    std::fprintf(stderr, "maya-ds4: %s\n", err.c_str());
                    return 1;
                }
                d_off += off;
                d_acc += acc;
                ++rounds;
                cool = try_spec && off == 0;
                std::reverse(got.begin(), got.end());
            }
            tok = got.back();
            got.pop_back();
        }
        io.printf("\n");
        if (df != nullptr && m.logits(lg)) std::fwrite(lg.data(), 4, lg.size(), df);
    }
    if (spec && rounds > 0) {
        const auto& s1 = m.stats();
        const double nv = (double) std::max<int64_t>(1, s1.drafts_rounds - s0.drafts_rounds);
        std::fprintf(stderr, "dspark: %lld rounds, %lld drafts offered, %lld accepted (%.2f tokens a round); drafting "
                             "%.2f ms a round, verifying %.1f ms in all (%lld windows)\n",
                     rounds, d_off, d_acc, (double) out.size() / (double) rounds, (s1.draft_ms - s0.draft_ms) / nv,
                     s1.verify_ms - s0.verify_ms, (long long) (s1.drafts_offered > 0 ? 0 : 0));
        std::fprintf(stderr, "dspark %s\n", per_position(s0, s1).c_str());
    }
    if (std::getenv("DS4_TOKLOG") != nullptr && tok_ms.size() > 8) {   // the decode's tokens after the first (which carries the prompt's tail)
        std::vector<double> v(tok_ms.begin() + 1, tok_ms.end());
        std::sort(v.begin(), v.end());
        std::fprintf(stderr, "token latency ms: p50 %.0f p95 %.0f p99 %.0f max %.0f mean %.0f (%zu tokens)\n", v[v.size() / 2],
                     v[(size_t) ((double) v.size() * 0.95)], v[(size_t) ((double) v.size() * 0.99)], v.back(),
                     std::accumulate(v.begin(), v.end(), 0.0) / (double) v.size(), v.size());
    }
    const double t2 = now_ms();
    const auto& s = m.stats();
    const double nt = std::max<double>(1.0, (double) (s.tokens - s0.tokens));
    std::fprintf(stderr, "decode: %zu tokens in %.0f ms (%.2f tok/s); CPU lane: %lld of %lld experts; the cache moved %lld "
                         "(%lld in all)\n", out.size(), t2 - t1,
                 out.size() > 1 ? 1000.0 * (double) (out.size() - 1) / (t2 - t1) : 0.0,
                 (long long) (s.cpu_experts - s0.cpu_experts), (long long) (s.experts - s0.experts),
                 (long long) (s.swaps - s0.swaps), (long long) s.swaps);
    std::fprintf(stderr, "decode per token: layers %.2f ms (of it: routing waits %.2f, CPU lane %.2f, the rest host launches), "
                         "head wait %.2f, Engram reads %.2f\n",
                 (s.layer_ms - s0.layer_ms) / nt, (s.gpu_wait_ms - s0.gpu_wait_ms) / nt, (s.cpu_ms - s0.cpu_ms) / nt,
                 (s.head_ms - s0.head_ms) / nt, (s.engram_ms - s0.engram_ms) / nt);
    if (s.eg_rows > s0.eg_rows) {   // the Engram rows: how many the row cache served, the reads' time behind the layers
        const double rows = (double) (s.eg_rows - s0.eg_rows);
        std::fprintf(stderr, "Engram per token: %.0f rows, %.1f%% without a read (the row cache holds %lld of %lld), "
                             "%.1f read, the reads %.2f ms from asking to the last one (left to wait: %.2f)\n",
                     rows / nt, 100.0 * (double) (s.eg_hits - s0.eg_hits) / rows, (long long) s.eg_cached,
                     (long long) s.eg_cache_cap, (double) (s.eg_reads - s0.eg_reads) / nt, (s.eg_io_ms - s0.eg_io_ms) / nt,
                     (s.engram_ms - s0.engram_ms) / nt);
    }
    const long long io1 = io_read_bytes();
    if (io0 >= 0 && io1 >= 0)
        std::fprintf(stderr, "decode reads from the disk: %.1f MB a token\n", (double) (io1 - io0) / 1e6 / nt);
    if (s.skipped > s0.skipped)   // STRATA_DS4_DISK_SKIP_W
        std::fprintf(stderr, "decode left out %.1f experts a token not in RAM (%.1f%% of the routed)\n",
                     (double) (s.skipped - s0.skipped) / nt,
                     100.0 * (double) (s.skipped - s0.skipped) / std::max<double>(1.0, (double) (s.experts - s0.experts)));
    if (s.store_slots_max > 0) {   // --ssd-cache
        const double h = (double) (s.store_hits - s0.store_hits), m = (double) (s.store_misses - s0.store_misses);
        std::fprintf(stderr,
                     "store: %.1f%% of the CPU lane's experts were in RAM (%.1f hits, %.1f misses a token); read %.1f MB a token "
                     "(demand and guesses), the CPU lane waited %.1f ms a token for them; %lld prefetched, %lld used, %lld given up "
                     "unused; slots %lld of %lld, %lld evictions, %lld failed reads; the GPU computed %.1f experts a token from the store "
                     "(%lld slots visible)\n",
                     100.0 * h / std::max(1.0, h + m), h / nt, m / nt, (double) (s.store_bytes - s0.store_bytes) / 1e6 / nt,
                     (s.store_wait_ms - s0.store_wait_ms) / nt, (long long) (s.store_prefetched - s0.store_prefetched),
                     (long long) (s.store_pf_used - s0.store_pf_used), (long long) (s.store_pf_wasted - s0.store_pf_wasted),
                     (long long) s.store_slots, (long long) s.store_slots_max, (long long) (s.store_evictions - s0.store_evictions),
                     (long long) (s.store_fails - s0.store_fails), (double) (s.store_zc - s0.store_zc) / nt,
                     (long long) s.store_zc_visible);
    }
    if (s.ahead_picks > s0.ahead_picks) {   // lookahead
        const double p = (double) (s.ahead_picks - s0.ahead_picks), c = (double) (s.ahead_cold - s0.ahead_cold);
        std::fprintf(stderr, "lookahead: the guesses a layer before held %.1f%% of the picks (their top k %.1f%%, two layers "
                             "before %.1f%%); file-read picks asked for early %.1f%% (%lld of %lld); %.1f experts asked "
                             "for early a token\n",
                     100.0 * (double) (s.ahead_hit - s0.ahead_hit) / p, 100.0 * (double) (s.ahead_hit_k - s0.ahead_hit_k) / p,
                     100.0 * (double) (s.ahead_hit2 - s0.ahead_hit2) / p,
                     c > 0 ? 100.0 * (double) (s.ahead_cold_hit - s0.ahead_cold_hit) / c : 0.0,
                     (long long) (s.ahead_cold_hit - s0.ahead_cold_hit), (long long) (s.ahead_cold - s0.ahead_cold),
                     (double) (s.ahead_pf - s0.ahead_pf) / nt);
        std::string rk = "lookahead: picked by the guess's rank (1 ..):";
        for (int i = 0; i < 16; ++i) {
            const long long n = (long long) (s.ahead_rank_n[i] - s0.ahead_rank_n[i]);
            if (n <= 0) break;
            char b[24];
            std::snprintf(b, sizeof b, " %.0f%%", 100.0 * (double) (s.ahead_rank_hit[i] - s0.ahead_rank_hit[i]) / (double) n);
            rk += b;
        }
        std::fprintf(stderr, "%s\n", rk.c_str());
    }
    if (s.prof_tokens > s0.prof_tokens) {   // DS4_PROF
        const double pt = (double) (s.prof_tokens - s0.prof_tokens);
        double sum = 0;
        for (int i = 0; i < 6; ++i) sum += (s.prof_ms[i] - s0.prof_ms[i]) / pt;
        std::fprintf(stderr, "GPU per token (DS4_PROF): %.2f ms - between layers %.2f, attention %.2f, routing + shared "
                             "expert %.2f, experts gate/up %.2f, waiting for the CPU lane %.2f, down + post %.2f\n", sum,
                     (s.prof_ms[0] - s0.prof_ms[0]) / pt, (s.prof_ms[1] - s0.prof_ms[1]) / pt,
                     (s.prof_ms[2] - s0.prof_ms[2]) / pt, (s.prof_ms[3] - s0.prof_ms[3]) / pt,
                     (s.prof_ms[4] - s0.prof_ms[4]) / pt, (s.prof_ms[5] - s0.prof_ms[5]) / pt);
    }
    if (df != nullptr) std::fclose(df);
    m.save_profile();
    return 0;
}

#ifndef STRATA_NO_MAIN   // (strata-duo links this file and calls the entry itself)
int main(int argc, char** argv) {
    strata::core::StdioChannel io;
    return ds4_main(argc, argv, io);
}
#endif
