// Strata. src/dsv41/ds4_timeline.hpp - the Monitor's decode timeline for the DeepSeek engine: the rings, the file and the tick are the
// shared ones (include/strata/core/decode_timeline.hpp, the Qwen engine's); this header keeps the DeepSeek names and its writer thread.
//
// STRATA_TIMELINE_FILE + STRATA_TIMELINE_CTL (the server sets both).  A thread of its own (started at load) calls the shared tick every
// 0.5 s, off the CPU lane.  Off: one relaxed load per layer and per read.
#pragma once

#include "strata/core/decode_timeline.hpp"
#include "strata/core/engine_scope.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

namespace strata::ds4::tl {

namespace dt = strata::decode_timeline;

using dt::kLayers;
using dt::kReads;
using dt::kWindows;
using dt::Layer;
using dt::Read;
using dt::on;
using dt::ns;
using dt::layer;
using dt::read;
using dt::tick;

// the writer's thread: started at load when the server asked for a timeline, a round every 0.5 s (off the CPU lane)
class Writer {
public:
    void start() {
        const char* ctl = std::getenv("STRATA_TIMELINE_CTL");
        const char* out = std::getenv("STRATA_TIMELINE_FILE");
        if (ctl == nullptr || out == nullptr || ctl[0] == '\0' || out[0] == '\0' || th_.joinable()) return;
        ctl_ = ctl;
        out_ = out;
        th_ = strata::core::spawn_in_engine(strata::core::t_engine, [this] {
            std::unique_lock<std::mutex> lk(mu_);
            while (!quit_) {
                lk.unlock();
                tick(ctl_.c_str(), out_.c_str());
                lk.lock();
                cv_.wait_for(lk, std::chrono::milliseconds(500), [this] { return quit_; });
            }
        });
    }
    ~Writer() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            quit_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

private:
    std::string ctl_, out_;
    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool quit_ = false;
};

}  // namespace strata::ds4::tl
