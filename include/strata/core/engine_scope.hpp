// Strata. include/strata/core/engine_scope.hpp - which engine of the process a thread works for (milestone 3 of
// docs/DESIGN-single-engine-process.md: the process-wide state becomes per engine so two engines can run in one process).
//
// t_engine is the engine id of the calling thread.  0 is the default engine: the only one in a single-engine process, so
// every existing binary sees engine 0 everywhere and behaves as before.  1.. are the engines of a duo process.
//   - EngineScope sets t_engine for a block and restores the old value at its end (RAII).
//   - spawn_in_engine(id, fn, args...) starts a std::thread whose body runs with t_engine == id.  A worker thread that
//     belongs to an engine is started with it, so its creator's id is passed on (spawn_in_engine(t_engine, ...)).
//   - PerEngine<T> holds one T per engine id (up to kMaxEngines).  get() returns the instance of the calling thread's engine,
//     created on first use with T().  Instances are never destroyed: static storage may still be in use by an I/O thread
//     while the process ends (the same reason as decode_timeline's g_state).
//
// Hot paths: get() is one thread_local read, a range check and an acquire load.  Callers in tight loops should take the
// reference once per call (or per layer) and keep it; see the notes for where this matters.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>

namespace strata::core {

using EngineId = int;   // 0 = the default / only engine; 1.. = the engines of a duo process

inline constexpr int kMaxEngines = 4;

// the calling thread's engine (a plain thread_local: no initialisation order issue, constant initialiser)
inline thread_local EngineId t_engine = 0;

// sets t_engine for its lifetime and restores the previous value
class EngineScope {
public:
    explicit EngineScope(EngineId id) noexcept : prev_(t_engine) { t_engine = id; }
    ~EngineScope() { t_engine = prev_; }
    EngineScope(const EngineScope&) = delete;
    EngineScope& operator=(const EngineScope&) = delete;

private:
    EngineId prev_;
};

// a std::thread whose body runs for engine `id`; extra arguments are passed on as std::thread would (decayed copies)
template <class F, class... A>
std::thread spawn_in_engine(EngineId id, F&& fn, A&&... args) {
    return std::thread([id, f = std::forward<F>(fn), tup = std::make_tuple(std::forward<A>(args)...)]() mutable {
        t_engine = id;
        std::apply(f, tup);
    });
}

// the callable fn wrapped so that it runs with t_engine == id: for std::async, whose thread cannot be started by
// spawn_in_engine: std::async(std::launch::async, in_engine(t_engine, fn), args...); the id is read at the call site
template <class F>
auto in_engine(EngineId id, F&& fn) {
    return [id, f = std::forward<F>(fn)](auto&&... args) mutable -> decltype(auto) {
        EngineScope scope(id);
        return f(std::forward<decltype(args)>(args)...);
    };
}

// one T per engine id.  Storage is a fixed array of atomic pointers: the fast path is a lock-free load; creation takes a
// mutex that is itself never destroyed (so the object is valid at any point of process exit).
template <class T>
class PerEngine {
public:
    // the instance of the calling thread's engine
    T& get() { return get_for(t_engine); }

    // the instance of engine `id` (for the engine's own setup and for tests); an id outside 0..kMaxEngines-1 is a bug
    T& get_for(EngineId id) {
        if (id < 0 || id >= kMaxEngines) std::abort();
        std::atomic<T*>& slot = slots_[(size_t) id];
        if (T* p = slot.load(std::memory_order_acquire)) return *p;
        std::lock_guard<std::mutex> lk(mutex());
        if (T* p = slot.load(std::memory_order_relaxed)) return *p;
        T* p = new T();   // leaked on purpose (see the header comment)
        slot.store(p, std::memory_order_release);
        return *p;
    }

private:
    static std::mutex& mutex() {
        static std::mutex* m = new std::mutex();   // leaked: no destructor at exit
        return *m;
    }
    // zero-initialised static storage: every slot starts empty before any constructor runs
    std::atomic<T*> slots_[kMaxEngines] = {};
};

}  // namespace strata::core
