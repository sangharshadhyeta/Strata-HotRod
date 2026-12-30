// src/duo/duo_main.cpp - strata-duo: both engines in one executable.
//   strata-duo --engine qwen|ds4 [--] <that engine's own arguments>
//       one engine, exactly as its own executable runs it (milestone 2): stdin / stdout through a StdioChannel.
//   strata-duo --both [--qwen-grant-mib N] [--ds4-grant-mib M] --qwen-args <args> [--ds4-args <args>]
//       both engines in ONE process (milestone 4), each on its own thread with its own channel, loaded one after the other.
//       stdin lines start with `qwen`, `ds4` or `all`; output lines are tagged `qwen: ...` / `ds4: ...` (log text `qwen! ...`).
//       The --qwen-args and --ds4-args sections run to the next section or the end; the grant flags come after --both.
#include "strata/core/duo_frontend.hpp"
#include "strata/core/engine_entry.hpp"
#include "strata/core/engine_fatal.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/gpu_budget.hpp"
#include <cuda_runtime.h>
#include "strata/core/io_channel.hpp"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using strata::core::DuoEngine;
using strata::core::DuoFrontend;
using strata::core::FatalMode;
using strata::core::StdioChannel;

static int usage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s --engine qwen|ds4 [--] <engine arguments>   (or --engines to list them)\n"
                 "       %s --both [--qwen-grant-mib N] [--ds4-grant-mib M] --qwen-args <args> --ds4-args <args>\n",
                 prog, prog);
    return 2;
}

// a whole number of MiB (digits only, no sign, no trailing text)
static bool parse_mib(const char* s, int64_t& out) {
    if (s[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(s, &end, 10);
    if (errno != 0 || *end != '\0' || v < 0) return false;
    out = (int64_t) v;
    return true;
}

static int run_both(const char* prog, int argc, char** argv, int first, int64_t qwen_grant, int64_t ds4_grant) {
    std::vector<std::string> qargs, dargs;
    bool have_q = false, have_d = false;
    std::vector<std::string>* cur = nullptr;
    for (int i = first; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--qwen-args") {
            if (have_q) return usage(prog);
            have_q = true;
            cur = &qargs;
        } else if (a == "--ds4-args") {
            if (have_d) return usage(prog);
            have_d = true;
            cur = &dargs;
        } else if (cur == nullptr) {
            return usage(prog);   // an argument before any section
        } else {
            cur->push_back(a);
        }
    }
    if (!have_q || !have_d) return usage(prog);

    // the engines' fatal errors end that engine only (the front end's handlers are set in DuoFrontend::run)
    strata::core::set_engine_fatal_mode(FatalMode::Engine);
    DuoEngine qwen{"qwen", 1, qwen_main, qargs, qwen_grant};
    DuoEngine ds4{"ds4", 2, ds4_main, dargs, ds4_grant};
    // the grants become GpuBudget grants; the free figure is the device's (an engine's usage during its load = free at begin_load - free now)
    strata::core::gpu_budget().set_free_fn([] { return (int64_t) strata::core::device_free_bytes(); });
    DuoFrontend front([](strata::core::EngineId id, int64_t bytes) { strata::core::gpu_budget().set_grant(id, bytes); });
    // the hand-over: the card's size is the engines' own device query; every amount after it is theirs (floor, reserve)
    front.enable_handover([] {
        size_t f = 0, t = 0;
        cudaMemGetInfo(&f, &t);
        return (int64_t) (t >> 20);
    });
    StdioChannel io;   // the front end's own stdin reader (read(2) line reader)
    auto next = [&io](std::string& s) { return io.read_line(s); };
    auto out = [](const std::string& line) {
        std::fwrite(line.data(), 1, line.size(), stdout);
        std::fputc('\n', stdout);
        std::fflush(stdout);
    };
    return front.run(qwen, ds4, next, out);
}

int main(int argc, char** argv) {
    const char* prog = argc > 0 ? argv[0] : "strata-duo";
    std::string which;
    bool both = false;
    int64_t qwen_grant = 0, ds4_grant = 0;
    int first = 1;
    for (; first < argc; ++first) {
        const std::string a = argv[first];
        if (a == "--engine" && first + 1 < argc) {
            which = argv[++first];
        } else if (a == "--") {
            ++first;
            break;
        } else if (a == "--engines") {
            std::printf("qwen\nds4\n");
            return 0;
        } else if (a == "--both") {
            both = true;
        } else if (both && a == "--qwen-grant-mib" && first + 1 < argc) {
            if (!parse_mib(argv[++first], qwen_grant)) return usage(prog);
        } else if (both && a == "--ds4-grant-mib" && first + 1 < argc) {
            if (!parse_mib(argv[++first], ds4_grant)) return usage(prog);
        } else {
            break;
        }
    }
    if (both) {
        if (!which.empty()) return usage(prog);
        return run_both(prog, argc, argv, first, qwen_grant, ds4_grant);
    }
    if (which != "qwen" && which != "ds4") return usage(prog);
    std::vector<std::string> keep;
    keep.push_back(which == "qwen" ? "strata" : "strata-dsv41");
    for (int i = first; i < argc; ++i) keep.push_back(argv[i]);
    std::vector<char*> av;
    for (std::string& s : keep) av.push_back(s.data());
    av.push_back(nullptr);
    // a fatal error of an engine ends that engine only (engine_fatal.hpp); no handler is registered yet, so it still ends the process
    strata::core::set_engine_fatal_mode(strata::core::FatalMode::Engine);
    static strata::core::StdioChannel io;
    return which == "qwen" ? qwen_main((int) keep.size(), av.data(), io) : ds4_main((int) keep.size(), av.data(), io);
}
