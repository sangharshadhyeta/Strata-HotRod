// include/strata/core/duo_frontend.hpp - the front end of strata-duo (milestone 4 of docs/DESIGN-single-engine-process.md).
// Header only, CPU only: no CUDA, so it is testable with fake engines (tests/core/duo_frontend_test.cpp).
//
//   QueueChannel  one engine's IoChannel: commands come from a queue the front end fills; protocol and log text are split into
//                 complete lines and handed to a sink (the front end tags them and writes them under one mutex).  request_exit
//                 ends this engine only.  wait_ready() reports when the engine printed its READY line, or that it ended.
//   DuoFrontend   starts engine A on its own thread (spawn_in_engine, so t_engine is its id), waits for its READY, then starts B the
//                 same way, then routes front-end lines by their first token: a tag sends the rest of the line to that engine, `all`
//                 to both.  QUIT or EOF ends both engines and returns 0.  A fatal error of one engine (engine_fatal) ends that engine.
#pragma once

#include "strata/core/engine_fatal.hpp"
#include "strata/core/engine_scope.hpp"
#include "strata/core/io_channel.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace strata::core {

// the first space-separated token of a line (the whole line when it has no space); *rest gets the text after that space
inline std::string first_token(const std::string& line, std::string* rest = nullptr) {
    const size_t sp = line.find(' ');
    if (rest) *rest = sp == std::string::npos ? std::string() : line.substr(sp + 1);
    return sp == std::string::npos ? line : line.substr(0, sp);
}

class QueueChannel final : public IoChannel {
public:
    // one complete line of this engine's output; is_log is true for the engine's diagnostic text
    using Sink = std::function<void(const std::string& line, bool is_log)>;

    explicit QueueChannel(Sink sink) : sink_(std::move(sink)) {}

    // ---- front end side ----
    // queues one command line; false when the channel is closed (the engine has ended or was asked to stop)
    bool push_command(const std::string& line) {
        {
            std::lock_guard<std::mutex> lk(q_m_);
            if (closed_) return false;
            q_.push_back(line);
        }
        q_cv_.notify_one();
        return true;
    }
    // no more commands: read_line returns the queued ones, then false
    void close() {
        {
            std::lock_guard<std::mutex> lk(q_m_);
            closed_ = true;
        }
        q_cv_.notify_all();
    }
    // true when the engine printed a protocol line whose first token is READY (returns true at once if it already did);
    // false when the engine ended first or the timeout passed.  A negative timeout waits until one of the two.
    bool wait_ready(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(st_m_);
        auto done = [this] { return ready_ || ended_; };
        if (timeout.count() < 0) {
            st_cv_.wait(lk, done);
        } else {
            st_cv_.wait_for(lk, timeout, done);
        }
        return ready_;
    }
    // the code of request_exit (0 when the engine has not asked to stop)
    int exit_code() const {
        std::lock_guard<std::mutex> lk(st_m_);
        return exit_code_;
    }
    // called by the front end's thread when the engine's main has returned: emits a partial last line, closes the queue
    void finish() {
        {
            std::lock_guard<std::mutex> lk(out_m_);
            std::string rest;
            rest.swap(out_buf_);
            if (!rest.empty()) emit_line(rest, false);
            rest.swap(log_buf_);
            if (!rest.empty()) emit_line(rest, true);
        }
        close();
        {
            std::lock_guard<std::mutex> lk(st_m_);
            ended_ = true;
        }
        st_cv_.notify_all();
    }

    // ---- engine side (IoChannel) ----
    bool read_line(std::string& out) override {
        std::unique_lock<std::mutex> lk(q_m_);
        q_cv_.wait(lk, [this] { return !q_.empty() || closed_; });
        if (q_.empty()) return false;
        out = std::move(q_.front());
        q_.pop_front();
        return true;
    }
    void write(const char* s, size_t n) override { add_bytes(out_buf_, s, n, false); }
    void log(const char* s, size_t n) override { add_bytes(log_buf_, s, n, true); }
    // complete lines are emitted as they arrive; a partial line waits for its newline (or for finish())
    void flush() override {}
    void request_exit(int code) override {
        {
            std::lock_guard<std::mutex> lk(st_m_);
            exit_code_ = code;
        }
        close();
    }

private:
    // caller holds out_m_
    void emit_line(const std::string& line, bool is_log) {
        if (!is_log && first_token(line) == "READY") {
            {
                std::lock_guard<std::mutex> lk(st_m_);
                ready_ = true;
            }
            st_cv_.notify_all();
        }
        if (sink_) sink_(line, is_log);
    }
    void add_bytes(std::string& buf, const char* s, size_t n, bool is_log) {
        std::lock_guard<std::mutex> lk(out_m_);
        buf.append(s, n);
        size_t start = 0;
        for (;;) {
            const size_t nl = buf.find('\n', start);
            if (nl == std::string::npos) break;
            emit_line(buf.substr(start, nl - start), is_log);
            start = nl + 1;
        }
        buf.erase(0, start);
    }

    Sink sink_;

    std::mutex q_m_;
    std::condition_variable q_cv_;
    std::deque<std::string> q_;
    bool closed_ = false;

    std::mutex out_m_;   // guards out_buf_, log_buf_ and the order of the sink calls
    std::string out_buf_;
    std::string log_buf_;

    mutable std::mutex st_m_;
    std::condition_variable st_cv_;
    bool ready_ = false;
    bool ended_ = false;
    int exit_code_ = 0;
};

// one engine of the process: its tag (the first token that routes a line to it), its engine id, its entry and its arguments
struct DuoEngine {
    std::string tag;
    EngineId id = 0;
    int (*entry)(int, char**, IoChannel&) = nullptr;
    std::vector<std::string> args;
    int64_t grant_mib = 0;   // the GPU memory this engine may use, in MiB (0: no grant)
};

class DuoFrontend {
public:
    using GrantSetter = std::function<void(EngineId, int64_t bytes)>;
    using LineSource = std::function<bool(std::string&)>;
    using LineSink = std::function<void(const std::string&)>;

    // grant: where a DuoEngine's grant goes (GpuBudget::set_grant in the executable); none given: the grant is reported and ignored
    explicit DuoFrontend(GrantSetter grant = nullptr) : grant_(std::move(grant)) {}

    // Starts a, waits for its READY, starts b, waits for its READY, then routes lines until QUIT or EOF.  Returns 0 after both
    // engines ended; if one ends before its READY, returns that engine's code.
    int run(DuoEngine a, DuoEngine b, LineSource next_line, LineSink out_line) {
        set_engine_fatal_mode(FatalMode::Engine);
        std::mutex out_m;   // one mutex for every line written: the front end's and both engines'
        auto emit = [&out_m, &out_line](const std::string& s) {
            std::lock_guard<std::mutex> lk(out_m);
            out_line(s);
        };
        if (const std::string err = check(a, b); !err.empty()) {
            emit("duo: " + err);
            return 2;
        }

        struct Slot {
            DuoEngine eng;
            std::unique_ptr<QueueChannel> ch;
            std::thread th;
            int rc = 0;
        };
        auto make = [&emit](DuoEngine e) {
            auto s = std::make_unique<Slot>();
            const std::string tag = e.tag;
            s->eng = std::move(e);
            s->ch = std::make_unique<QueueChannel>([&emit, tag](const std::string& line, bool is_log) {
                emit(tag + (is_log ? "! " : ": ") + line);
            });
            return s;
        };
        std::unique_ptr<Slot> sa = make(std::move(a));
        std::unique_ptr<Slot> sb = make(std::move(b));
        Slot* A = sa.get();
        Slot* B = sb.get();

        // on every way out: stop both engines, join them, and remove the fatal handlers that point at the slots
        struct Teardown {
            Slot* s[2];
            ~Teardown() {
                for (Slot* x : s) x->ch->close();
                for (Slot* x : s) {
                    if (x->th.joinable()) x->th.join();
                    set_engine_fatal_handler(x->eng.id, nullptr);
                }
            }
        } teardown{{A, B}};

        for (Slot* s : {A, B}) {
            if (s->eng.grant_mib > 0) {
                if (grant_) {
                    grant_(s->eng.id, s->eng.grant_mib << 20);
                } else {
                    emit("duo: " + s->eng.tag + " grant ignored: no GPU budget in this build");
                }
            }
            set_engine_fatal_handler(s->eng.id, [s, &emit](int code) {
                emit(s->eng.tag + ": ENGINE FATAL " + std::to_string(code));
                s->ch->request_exit(code);
            });
        }

        auto start = [](Slot* s) {
            s->th = spawn_in_engine(s->eng.id, [s]() {
                std::vector<std::string> store;
                store.push_back(s->eng.tag);
                store.insert(store.end(), s->eng.args.begin(), s->eng.args.end());
                std::vector<char*> av;
                for (std::string& x : store) av.push_back(x.data());
                av.push_back(nullptr);
                s->rc = s->eng.entry((int) store.size(), av.data(), *s->ch);
                s->ch->finish();
            });
        };
        auto quit = [](Slot* s) {
            s->ch->push_command("QUIT");
            s->ch->close();
        };
        const auto forever = std::chrono::milliseconds(-1);

        start(A);
        if (!A->ch->wait_ready(forever)) {
            A->th.join();
            emit("duo: " + A->eng.tag + " ended before READY (code " + std::to_string(A->rc) + ")");
            return A->rc;
        }
        start(B);
        if (!B->ch->wait_ready(forever)) {
            quit(A);
            B->th.join();
            emit("duo: " + B->eng.tag + " ended before READY (code " + std::to_string(B->rc) + ")");
            return B->rc;
        }

        auto send = [&emit](Slot* s, const std::string& cmd) {
            if (!s->ch->push_command(cmd)) emit("ERR duo: " + s->eng.tag + " is not running");
        };
        std::string line, rest;
        while (next_line(line)) {
            if (line == "QUIT") break;
            const std::string tok = first_token(line, &rest);
            const bool to_a = tok == A->eng.tag || tok == "all";
            const bool to_b = tok == B->eng.tag || tok == "all";
            if (!to_a && !to_b) {
                emit("ERR duo: start the line with " + A->eng.tag + ", " + B->eng.tag + " or all");
                continue;
            }
            if (to_a) send(A, rest);
            if (to_b) send(B, rest);
        }
        quit(A);
        quit(B);
        A->th.join();
        B->th.join();
        return 0;
    }

private:
    // "" when the two engines can run together; otherwise why not
    static std::string check(const DuoEngine& a, const DuoEngine& b) {
        for (const DuoEngine* e : {&a, &b}) {
            if (e->tag.empty() || e->tag.find(' ') != std::string::npos || e->tag == "all" || e->tag == "QUIT") {
                return "bad engine tag '" + e->tag + "'";
            }
            if (!e->entry) return e->tag + " has no entry";
            if (e->id < 0 || e->id >= kMaxEngines) return e->tag + " has an engine id out of range";
        }
        if (a.tag == b.tag) return "both engines have the tag " + a.tag;
        if (a.id == b.id) return "both engines have the id " + std::to_string(a.id);
        return "";
    }

    GrantSetter grant_;
};

}  // namespace strata::core
