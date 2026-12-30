// include/strata/core/engine_fatal.hpp - what an engine does on a fatal error (milestone 3 of docs/DESIGN-single-engine-process.md).
//
// PROCESS mode (the default) is the single-process behaviour: engine_fatal(code, how) makes exactly the call the site made before
// (std::exit / std::_Exit / std::abort), so every existing binary is unchanged.
// ENGINE mode (strata-duo sets it at start): a fatal error of engine X calls the handler registered for X with `code` and
// engine_fatal returns true; the caller then stops its engine's work (returns, or engine_park()s on a poisoned CUDA context).
// An engine with no handler falls back to the PROCESS behaviour, so ENGINE mode without handlers changes nothing.
// Header only, CPU only.
#pragma once

#include "strata/core/engine_scope.hpp"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace strata::core {

enum class FatalMode : int { Process = 0, Engine = 1 };

// the process-wide mode (Process until strata-duo sets Engine)
inline std::atomic<int>& engine_fatal_mode_slot() {
    static std::atomic<int> m{static_cast<int>(FatalMode::Process)};
    return m;
}
inline FatalMode engine_fatal_mode() { return static_cast<FatalMode>(engine_fatal_mode_slot().load()); }
inline void set_engine_fatal_mode(FatalMode m) { engine_fatal_mode_slot().store(static_cast<int>(m)); }

// the handler of one engine: receives the exit code the site would have used
using EngineFatalHandler = std::function<void(int)>;

// the handler table: one slot per engine id (fixed size; a mutex guards the copies, the call itself runs outside it)
inline std::mutex& engine_fatal_mutex() {
    static std::mutex* m = new std::mutex();   // leaked: valid at any point of process exit
    return *m;
}
inline EngineFatalHandler* engine_fatal_slots() {
    static EngineFatalHandler* s = new EngineFatalHandler[kMaxEngines];   // leaked, as above
    return s;
}
inline void set_engine_fatal_handler(EngineId id, EngineFatalHandler h) {
    if (id < 0 || id >= kMaxEngines) return;
    std::lock_guard<std::mutex> lk(engine_fatal_mutex());
    engine_fatal_slots()[id] = std::move(h);
}
inline EngineFatalHandler engine_fatal_handler(EngineId id) {
    if (id < 0 || id >= kMaxEngines) return nullptr;
    std::lock_guard<std::mutex> lk(engine_fatal_mutex());
    return engine_fatal_slots()[id];
}

// the call a site makes in PROCESS mode (the same three calls the sites made before)
enum class FatalCall { Exit, QuickExit, Abort };

// ENGINE mode with a handler for the calling thread's engine: runs the handler and returns true.  Otherwise (PROCESS mode, or no
// handler) it does not return: it makes the `how` call with `code` (Abort ignores the code).
inline bool engine_fatal(int code, FatalCall how = FatalCall::Exit) {
    if (engine_fatal_mode() == FatalMode::Engine) {
        if (EngineFatalHandler h = engine_fatal_handler(t_engine)) {
            h(code);
            return true;
        }
    }
    switch (how) {
    case FatalCall::Exit: std::exit(code);
    case FatalCall::QuickExit: std::_Exit(code);
    case FatalCall::Abort: break;
    }
    std::abort();
}

// parks the calling thread for good: used after engine_fatal returned true where the thread must not unwind (a poisoned CUDA context)
[[noreturn]] inline void engine_park() {
    for (;;) std::this_thread::sleep_for(std::chrono::hours(1));
}

}  // namespace strata::core
