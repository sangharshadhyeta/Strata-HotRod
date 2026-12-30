// tests/core/engine_fatal_test.cpp - the ENGINE-mode fatal hook (include/strata/core/engine_fatal.hpp), CPU only.
// Covers: the default mode is PROCESS; in ENGINE mode engine_fatal runs the handler of the calling thread's engine (with the code),
// returns true and does not end the process; handlers are per engine; a handler works on a thread started with spawn_in_engine.
// Not covered here: the PROCESS fallback (no handler, or PROCESS mode) makes std::exit / _Exit / abort, which would end this test.
#include "strata/core/engine_fatal.hpp"

#include <cstdio>
#include <thread>
#include <utility>
#include <vector>

using namespace strata::core;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "engine_fatal_test: %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

namespace {
std::vector<std::pair<EngineId, int>> g_seen;   // (engine id the handler was registered for, code)

EngineFatalHandler recorder(EngineId id) {
    return [id](int code) { g_seen.emplace_back(id, code); };
}
}  // namespace

int main() {
    // 1. the default mode is PROCESS (strata-duo sets ENGINE; every other binary keeps PROCESS)
    CHECK(engine_fatal_mode() == FatalMode::Process);

    // 2. ENGINE mode: the handler of engine 1 runs for a call made on engine 1, with the code; engine_fatal returns true
    set_engine_fatal_handler(0, recorder(0));
    set_engine_fatal_handler(1, recorder(1));
    set_engine_fatal_mode(FatalMode::Engine);
    CHECK(engine_fatal_mode() == FatalMode::Engine);
    {
        EngineScope scope(1);
        const bool handled = engine_fatal(3, FatalCall::QuickExit);
        CHECK(handled);
    }
    CHECK(g_seen.size() == 1);
    CHECK(g_seen.size() == 1 && g_seen[0].first == 1 && g_seen[0].second == 3);

    // 3. the calling thread's engine decides the handler: engine 0 (the default) gets its own
    const bool handled0 = engine_fatal(5);
    CHECK(handled0);
    CHECK(g_seen.size() == 2 && g_seen[1].first == 0 && g_seen[1].second == 5);

    // 4. a thread started for engine 1 with spawn_in_engine reaches engine 1's handler (Abort ignores the code's exit, the handler decides)
    std::thread t = spawn_in_engine(1, [] { (void) engine_fatal(7, FatalCall::Abort); });
    t.join();
    CHECK(g_seen.size() == 3 && g_seen[2].first == 1 && g_seen[2].second == 7);

    // 5. the mode goes back to PROCESS; the registered handlers stay in place
    set_engine_fatal_mode(FatalMode::Process);
    CHECK(engine_fatal_mode() == FatalMode::Process);

    if (failures == 0) std::printf("engine_fatal_test: ok\n");
    return failures == 0 ? 0 : 1;
}
