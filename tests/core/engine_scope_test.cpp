// tests/core/engine_scope_test.cpp - milestone 3 (docs/DESIGN-single-engine-process.md): the per-engine mechanism, CPU only.
// Covers: the default engine is 0 on a fresh thread; EngineScope sets and restores; PerEngine gives each engine its own
// instance and engine 0 is the old single instance; two threads in different scopes see different values; a thread started
// with spawn_in_engine runs for that engine; a thread started by an engine's worker inherits that engine.
#include "strata/core/engine_scope.hpp"

#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;

static int failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "engine_scope_test: %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                          \
        }                                                                        \
    } while (0)

namespace {
struct Counter {
    int value = 0;
};
PerEngine<Counter> g_counter;   // a process-wide PerEngine, as the engines use
}  // namespace

int main() {
    // 1. the calling (main) thread is engine 0
    CHECK(t_engine == 0);

    // 2. EngineScope sets the id and restores the previous one, also when nested
    {
        EngineScope a(2);
        CHECK(t_engine == 2);
        {
            EngineScope b(1);
            CHECK(t_engine == 1);
        }
        CHECK(t_engine == 2);
    }
    CHECK(t_engine == 0);

    // 3. PerEngine: engine 0 is the default instance, other engines have their own, and get() follows t_engine
    g_counter.get().value = 7;                      // engine 0
    CHECK(g_counter.get_for(0).value == 7);
    {
        EngineScope s(1);
        CHECK(g_counter.get().value == 0);          // a fresh instance for engine 1
        g_counter.get().value = 9;
    }
    CHECK(g_counter.get().value == 7);              // engine 0 untouched
    CHECK(g_counter.get_for(1).value == 9);
    CHECK(&g_counter.get_for(0) == &g_counter.get());   // the same object on repeated calls

    // 4. two threads in different scopes see different values; each writes its own instance
    {
        PerEngine<Counter> pe;
        std::thread t1([&pe] {
            EngineScope s(1);
            pe.get().value = 101;
            CHECK(t_engine == 1);
        });
        std::thread t2([&pe] {
            EngineScope s(2);
            pe.get().value = 202;
            CHECK(t_engine == 2);
        });
        t1.join();
        t2.join();
        CHECK(pe.get_for(0).value == 0);
        CHECK(pe.get_for(1).value == 101);
        CHECK(pe.get_for(2).value == 202);
    }

    // 5. spawn_in_engine: the body runs with its engine, the creator's own id is unchanged, and arguments are passed on
    {
        std::vector<int> seen(3, -1);
        std::thread t = spawn_in_engine(3, [&seen](int slot) { seen[(size_t) slot] = t_engine; }, 0);
        t.join();
        CHECK(seen[0] == 3);
        CHECK(t_engine == 0);
    }

    // 6. inheritance: an engine's worker starts its own workers with spawn_in_engine(t_engine, ...), which keeps the engine
    {
        PerEngine<Counter> pe;
        int inner_seen = -1;
        int outer_seen = -1;
        std::thread outer = spawn_in_engine(2, [&pe, &inner_seen, &outer_seen] {
            outer_seen = t_engine;
            pe.get().value = 55;
            std::thread inner = spawn_in_engine(t_engine, [&pe, &inner_seen] {
                inner_seen = t_engine;
                pe.get().value += 1;
            });
            inner.join();
        });
        outer.join();
        CHECK(outer_seen == 2);
        CHECK(inner_seen == 2);
        CHECK(pe.get_for(2).value == 56);
        CHECK(pe.get_for(0).value == 0);
    }

    // 7. a scope opened on the main thread does not leak into threads it does not start
    {
        EngineScope s(1);
        int seen = -1;
        std::thread t([&seen] { seen = t_engine; });   // a plain std::thread: engine 0 (as the unconverted threads are)
        t.join();
        CHECK(seen == 0);
    }

    if (failures == 0) std::printf("engine_scope_test: ok\n");
    return failures == 0 ? 0 : 1;
}
