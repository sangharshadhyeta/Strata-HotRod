// capture_writer.cpp - the engine's writer of the capture ring (header: include/strata/capture/capture_writer.hpp).  Records are packed
// on the caller's thread (capture/record_pack.hpp), queued, and appended by one writer thread.  Segment rotation and trimming follow
// serve/capture.py: a segment is an eighth of the ring between 64 KiB and 64 MiB; the oldest closed segment goes first when the ring
// (all *.cap files in the folder, the server's and the engine's) is over its limit.
#include "strata/capture/capture_writer.hpp"

#include "strata/capture/record_pack.hpp"
#include "strata/kernels/capture_act.hpp"
#include "strata/kernels/capture_router.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <tuple>

namespace strata::capture {
namespace fs = std::filesystem;
namespace {

constexpr size_t kQueueMax = 4096;             // records waiting for the writer; a full queue drops the next one
constexpr uint64_t kMinSeg = 64ull << 10;      // a segment is an eighth of the ring, between these bounds (serve/capture.py)
constexpr uint64_t kMaxSeg = 64ull << 20;

struct Writer {
    WriterConfig cfg;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::vector<uint8_t>> q;
    bool stopping = false;
    std::thread th;
    uint64_t written = 0;                       // bytes appended (under mu)
    uint64_t dropped = 0;                       // records not written (under mu)
    // writer-thread state
    int fd = -1;
    std::string part_path;
    std::string cap_path;
    uint64_t active = 0;
    uint64_t seg_limit = kMinSeg;
    uint32_t seq = 0;
    uint32_t pid = 0;
};

Writer* g_w = nullptr;
std::string g_session;                          // the request id this process writes: e<pid>-<start seconds>

// the per-window drafter state (LOOP-SIGNAL-2 §5.2): set by the engine after each decode window's commit, stamped on the
// D records a drain queues, then cleared (a drain with no window before it carries none).  The totals sum the reply's
// windows (reset at each reply's start): only ~1 window in STRATA_CAPTURE_EVERY holds a sampled row, so a drain
// without a window since the last would otherwise lose its acceptance - the reply's rate is its own counters, as the
// offline 0.815 v 0.792 figure used (accepted of offered over the whole reply).
struct WindowSpec {
    bool have = false;
    int64_t a = 0, o = 0;                 // the last window's accepted/offered drafts
    double c = std::nan("");              // the last window's re-check confidence
    double t = 0;                         // the last window's timestamp
    int64_t ta = 0, to = 0;               // the reply's running totals
};
WindowSpec g_spec;
// true between a reply's first decode window and its request-end drain; a sample drained outside (the prompt's small
// windows) is no reply's row: reply 0, no drafter state, no change counters
bool g_in_reply = false;

uint64_t ring_cap(const Writer& w, const std::string& dir) {
    uint64_t cap = UINT64_MAX;
    struct statvfs sv {};
    if (statvfs(dir.c_str(), &sv) == 0) cap = (uint64_t) sv.f_bavail * (uint64_t) sv.f_frsize / 16;
    if (w.cfg.gib > 0) cap = std::min<uint64_t>(cap, (uint64_t) (w.cfg.gib * (double) (1ull << 30)));
    return cap;
}

// the closed segments of the folder (every *.cap: the server's and the engine's), oldest first; then the oldest go while the
// ring plus `reserve` is over its cap.  The segment being written is a .part, so it is never one of them.
void trim(const Writer& w, uint64_t reserve) {
    const uint64_t cap = ring_cap(w, w.cfg.dir);
    std::vector<std::tuple<int64_t, std::string, uint64_t>> segs;   // (mtime ns, path, bytes)
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(w.cfg.dir, ec)) {
        if (ent.path().extension() != ".cap") continue;
        struct stat st {};
        if (stat(ent.path().c_str(), &st) != 0) continue;
        segs.emplace_back((int64_t) st.st_mtim.tv_sec * 1000000000ll + st.st_mtim.tv_nsec, ent.path().string(), (uint64_t) st.st_size);
    }
    std::sort(segs.begin(), segs.end());
    uint64_t total = 0;
    for (const auto& s : segs) total += std::get<2>(s);
    for (const auto& s : segs) {
        if (total + reserve <= cap) break;
        std::error_code rm;
        fs::remove(std::get<1>(s), rm);
        total -= std::get<2>(s);
    }
}

void close_segment(Writer& w) {
    if (w.fd < 0) return;
    ::close(w.fd);
    w.fd = -1;
    std::error_code ec;
    fs::rename(w.part_path, w.cap_path, ec);   // the closed segment: readable by serve/capture_read.py
}

bool write_all(int fd, const uint8_t* p, size_t n) {
    while (n > 0) {
        const ssize_t k = ::write(fd, p, n);
        if (k <= 0) return false;
        p += k;
        n -= (size_t) k;
    }
    return true;
}

// starts the next segment (after trimming so that it fits): false when the limit is below the smallest segment
bool rotate(Writer& w) {
    close_segment(w);
    const uint64_t cap = ring_cap(w, w.cfg.dir);
    if (cap < kMinSeg) return false;
    w.seg_limit = std::max(kMinSeg, std::min(kMaxSeg, cap / 8));
    trim(w, w.seg_limit);
    char name[64];
    std::snprintf(name, sizeof name, "eng-%08u-%08u", (unsigned) w.pid, (unsigned) w.seq);
    w.part_path = (fs::path(w.cfg.dir) / (std::string(name) + ".part")).string();
    w.cap_path = (fs::path(w.cfg.dir) / (std::string(name) + ".cap")).string();
    w.fd = ::open(w.part_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_APPEND, 0600);
    if (w.fd < 0) return false;
    w.seq += 1;
    const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    const std::vector<uint8_t> hdr = segment_header(w.cfg.fingerprint, w.cfg.model, w.seq - 1, now);
    if (!write_all(w.fd, hdr.data(), hdr.size())) return false;
    w.active = hdr.size();
    return true;
}

void write_record(Writer& w, const std::vector<uint8_t>& rec) {
    bool ok = true;
    if (w.fd < 0 || w.active + rec.size() > w.seg_limit) ok = rotate(w);
    if (ok && w.active + rec.size() > w.seg_limit) ok = false;
    if (ok) ok = write_all(w.fd, rec.data(), rec.size());
    std::lock_guard<std::mutex> lk(w.mu);
    if (!ok) {
        w.dropped += 1;
        return;
    }
    w.active += rec.size();
    w.written += rec.size();
}

void run(Writer* w) {
    for (;;) {
        std::vector<uint8_t> rec;
        {
            std::unique_lock<std::mutex> lk(w->mu);
            w->cv.wait(lk, [w] { return !w->q.empty() || w->stopping; });
            if (w->q.empty()) break;                 // stopping and drained
            rec = std::move(w->q.front());
            w->q.pop_front();
        }
        write_record(*w, rec);
    }
    close_segment(*w);
}

void stop_at_exit() {
    if (g_w == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(g_w->mu);
        g_w->stopping = true;
    }
    g_w->cv.notify_all();
    if (g_w->th.joinable()) g_w->th.join();
}

struct DrainCtx {
    std::string req;
    double t;
};

void take(const kernels::CaptureSlot& s, void* user) {
    const auto* c = static_cast<const DrainCtx*>(user);
    if (s.layer < 0) return;
    const int n = kernels::capture_router_tail();   // STRATA_CAPTURE_TAIL: the record keeps this many of the slot's arrays
    DExtras x;   // the extensible meta (LOOP-SIGNAL-2 §5.2): the window's drafter state and this layer's change-rate reduction
    if (g_in_reply && g_spec.have) {
        x.spec = true;
        x.spec_ta = g_spec.ta;
        x.spec_to = g_spec.to;
        x.spec_wa = g_spec.a;
        x.spec_wo = g_spec.o;
        x.spec_c = g_spec.c;
        x.spec_t = g_spec.t;
    }
    x.chg = g_in_reply;
    if (g_in_reply) kernels::capture_router_change_stats(s.layer, &x.chg_changes, &x.chg_total);
    std::vector<uint8_t> rec;
    pack_d_record(rec, c->req, c->t, s.ord, s.layer, g_in_reply ? reply_id() : 0, s.ids, s.logits, (uint32_t) n, x);
    writer_push(std::move(rec));
}

// The donor's second D stream (baby step 17): one D2 record per donor slot, joined to the reply's D records by the
// per-reply id and the ordinal.  The donor's layer goes in "layer" (the record describes the donor's router, not the
// host's), and the donor's name in "donor" (STRATA_CAPTURE_DONOR, default "donor").
void take_donor(const kernels::DonorSlot& s, void* user) {
    const auto* c = static_cast<const DrainCtx*>(user);
    if (s.layer < 0) return;
    const int n = kernels::capture_router_tail();
    static const std::string donor = [] {
        const char* e = std::getenv("STRATA_CAPTURE_DONOR");
        return std::string(e != nullptr && e[0] != '\0' && json_safe(e) ? e : "donor");
    }();
    std::vector<uint8_t> rec;
    pack_d2_record(rec, c->req, c->t, s.ord, s.layer, kernels::capture_router_donor_host_layer(),
                   g_in_reply ? reply_id() : 0, donor, s.ids, s.logits, (uint32_t) n);
    writer_push(std::move(rec));
}

}  // namespace

void reply_windows_begin() {
    g_spec = WindowSpec{};
    g_in_reply = true;
}

void reply_windows_end() { g_in_reply = false; }

void drafter_window(int64_t accepted, int64_t offered, double confidence) {
    g_spec.have = true;
    g_spec.a = accepted;
    g_spec.o = offered;
    g_spec.c = confidence;
    g_spec.ta += accepted;
    g_spec.to += offered;
    g_spec.t = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

bool writer_start(const WriterConfig& cfg, std::string& msg) {
    if (g_w != nullptr) return true;
    if (cfg.dir.empty() || !json_safe(cfg.fingerprint) || !json_safe(cfg.model)) {
        msg = "capture: the folder is empty, or the fingerprint or model name has characters the format does not take";
        return false;
    }
    std::error_code ec;
    fs::create_directories(cfg.dir, ec);
    fs::permissions(cfg.dir, fs::perms::owner_all, fs::perm_options::replace, ec);   // owner-only, as serve/capture.py's folder
    if (ec || !fs::is_directory(cfg.dir)) {
        msg = "capture: cannot use the folder " + cfg.dir;
        return false;
    }
    auto* w = new Writer();
    w->cfg = cfg;
    w->pid = (uint32_t) ::getpid();
    const auto start = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    g_session = "e" + std::to_string(w->pid) + "-" + std::to_string(start);
    w->th = std::thread(run, w);
    g_w = w;
    std::atexit(stop_at_exit);
    return true;
}

void writer_push(std::vector<uint8_t>&& record) {
    if (g_w == nullptr) return;
    {
        std::lock_guard<std::mutex> lk(g_w->mu);
        if (g_w->q.size() >= kQueueMax) {
            g_w->dropped += 1;
            return;
        }
        g_w->q.push_back(std::move(record));
    }
    g_w->cv.notify_one();
}

uint64_t writer_written_bytes() {
    if (g_w == nullptr) return 0;
    std::lock_guard<std::mutex> lk(g_w->mu);
    return g_w->written;
}

uint64_t writer_dropped_records() {
    if (g_w == nullptr) return 0;
    std::lock_guard<std::mutex> lk(g_w->mu);
    return g_w->dropped + kernels::capture_router_device_drops() + kernels::capture_router_donor_drops();
}

int router_drain() {
    if (g_w == nullptr) return 0;
    DrainCtx c{g_session, std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()};
    const int taken = kernels::capture_router_drain(take, &c);
    // the donor's stream (baby step 17) drains beside the host's: the same windows, the same reply ids, packed as D2
    const int taken_d = kernels::capture_router_donor_drain(take_donor, &c);
    g_spec.have = false;   // the state belongs to the windows this drain covered
    return taken + taken_d;
}

void act_end_request(int64_t produced) {
    if (g_w == nullptr) return;
    const int nl = kernels::capture_act_n_captured();
    if (nl <= 0) return;   // kind C off (STRATA_CAPTURE_ACT_EVERY=0): nothing accumulated, nothing recorded
    // The request's last accumulate kernels are whole before the read (a host call between requests, never inside a window):
    // the sync covers the pipeline's verifiers too, whose streams the session's own commit does not.
    kernels::capture_act_sync();
    std::vector<float> sums((size_t) nl * (size_t) kernels::capture_act_hidden());
    std::vector<uint32_t> counts((size_t) nl);
    kernels::capture_act_snapshot(sums.data(), counts.data());
    kernels::capture_act_reset();   // the next answer starts from zero
    if (counts[0] == 0) return;     // no rows accumulated (a batch window's request): nothing to record
    std::vector<int32_t> layers((size_t) nl);
    for (int i = 0; i < nl; ++i) layers[(size_t) i] = kernels::capture_act_layer(i);
    static std::atomic<uint64_t> seq{0};
    char req[160];
    std::snprintf(req, sizeof req, "%s-%llu", g_session.c_str(), (unsigned long long) seq.fetch_add(1));
    const double t = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::vector<uint8_t> rec;
    pack_c_record(rec, req, t, counts[0], produced, reply_id(), kernels::capture_act_every(), kernels::capture_act_hidden(),
                  layers.data(), nl, counts.data(), sums.data());
    writer_push(std::move(rec));
}

int act_every_from_env() {
    const char* e = std::getenv("STRATA_CAPTURE_ACT_EVERY");
    if (e == nullptr || e[0] == '\0') return kernels::kCaptureActEveryDefault;
    char* end = nullptr;
    const long n = std::strtol(e, &end, 10);   // a value that does not parse is the default; 0 is kind C off
    if (end == e || *end != '\0' || n < 0) return kernels::kCaptureActEveryDefault;
    return (int) n;
}

WriterConfig writer_config_from_env() {
    WriterConfig c;
    const char* d = std::getenv("STRATA_CAPTURE_DIR");
    c.dir = d != nullptr && d[0] != '\0' ? d : "/mnt/nvme/strata-data/capture";
    const char* f = std::getenv("STRATA_CAPTURE_FP");
    c.fingerprint = f != nullptr ? f : "";
    const char* m = std::getenv("STRATA_CAPTURE_MODEL");
    c.model = m != nullptr ? m : "";
    const char* g = std::getenv("STRATA_CAPTURE_GIB");
    const double gib = g != nullptr ? std::atof(g) : 0.0;
    c.gib = gib > 0 ? gib : 4.0;
    return c;
}

int router_every_from_env() {
    // STRATA_CAPTURE_EVERY is the knob (LOOP-SIGNAL-2 §5.3: 1 = every token for the edge hunt); the old name still works.
    const char* e = std::getenv("STRATA_CAPTURE_EVERY");
    if (e == nullptr || e[0] == '\0') e = std::getenv("STRATA_CAPTURE_ROUTER_EVERY");
    const int n = e != nullptr ? std::atoi(e) : 0;
    return n >= 1 ? n : kernels::kCaptureRouterEveryDefault;
}

int router_tail_from_env() {
    const char* e = std::getenv("STRATA_CAPTURE_TAIL");
    const int n = e != nullptr ? std::atoi(e) : 0;
    if (n < 1) return kernels::kCaptureTailDefault;
    return n > kernels::kCaptureTailMax ? kernels::kCaptureTailMax : n;
}

}  // namespace strata::capture
