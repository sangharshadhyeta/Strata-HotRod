// src/duo/duo_main.cpp - strata-duo: both engines in one executable (milestone 2: link both, start ONE chosen by a flag).
//   strata-duo --engine qwen|ds4 [--] <that engine's own arguments>
// The chosen engine runs exactly as its own executable would (stdin / stdout through a StdioChannel).  Later milestones start both in
// one process with a channel each, a front end that routes commands, and a shared slot pool.
#include "strata/core/engine_entry.hpp"
#include "strata/core/engine_fatal.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string which;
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
        } else {
            break;
        }
    }
    if (which != "qwen" && which != "ds4") {
        std::fprintf(stderr, "usage: %s --engine qwen|ds4 [--] <engine arguments>   (or --engines to list them)\n", argc > 0 ? argv[0] : "strata-duo");
        return 2;
    }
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
