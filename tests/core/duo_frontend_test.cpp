// tests/core/duo_frontend_test.cpp - milestone 4 (docs/DESIGN-single-engine-process.md): the strata-duo front end with two fake engines.
// CPU only.  Covers: QueueChannel (line splitting, partial lines, READY detection, request_exit, blocking reads); DuoFrontend: B starts
// only after A's READY, routing by tag, `all`, the unknown-tag error, tagged output with no interleaving under two engines printing
// at once, a request_exit of one engine that does not stop the other, an engine_fatal that ends one engine, an engine that ends
// before READY, and EOF ending both.
#include "strata/core/duo_frontend.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
using namespace std::chrono_literals;

static int failures = 0;
#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "duo_frontend_test: %s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                                              \
        }                                                                                            \
    } while (0)

namespace {

std::mutex g_log_m;
std::vector<std::string> g_log;   // ordering log of the fake engines
void note(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_log_m);
    g_log.push_back(s);
}
bool noted(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_log_m);
    return std::find(g_log.begin(), g_log.end(), s) != g_log.end();
}
long noted_index(const std::string& s) {
    std::lock_guard<std::mutex> lk(g_log_m);
    auto it = std::find(g_log.begin(), g_log.end(), s);
    return it == g_log.end() ? -1 : (long) (it - g_log.begin());
}

// the command word of a line: everything before the first space
std::string word(const std::string& line) {
    const size_t sp = line.find(' ');
    return sp == std::string::npos ? line : line.substr(0, sp);
}
std::string after(const std::string& line) {
    const size_t sp = line.find(' ');
    return sp == std::string::npos ? std::string() : line.substr(sp + 1);
}

// a fake engine: argv[0] is its name; argv[1] == "early" ends before READY
int fake_engine(int argc, char** argv, IoChannel& io) {
    const std::string name = argv[0];
    note("start " + name);
    if (argc > 1 && std::string(argv[1]) == "early") return 4;
    io.printf("INFO x\n");
    std::this_thread::sleep_for(50ms);
    io.printf("READY 4096 stop\n");
    note("READY " + name);
    std::string line;
    while (io.read_line(line)) {
        const std::string w = word(line);
        if (line == "QUIT") return 0;
        if (w == "VRAM") {
            note("vram " + name + " [" + after(line) + "]");
            io.printf("VRAM reserve_mib=%s\n", after(line).c_str());
        } else if (w == "GEN") {
            note("gen " + name);
            io.printf("TOKEN %s\n", after(line).c_str());
        } else if (w == "SPAM") {
            // 300 lines, each sent in three writes: the channel must keep each line whole
            for (int k = 0; k < 300; ++k) {
                io.write("line ", 5);
                const std::string num = std::to_string(k);
                io.write(num.data(), num.size());
                io.write(" of ", 4);
                io.write(name.data(), name.size());
                io.write("\n", 1);
            }
            io.flush();
        } else if (w == "PART") {
            io.write("par", 3);
            io.flush();
            io.write("tial", 4);
            io.write("\n", 1);
        } else if (w == "NOLF") {
            io.write("tail-no-newline", 15);
            io.flush();
        } else if (w == "DIE") {
            io.request_exit(7);
            note("exit " + name);
            return 7;
        } else if (w == "FATAL") {
            if (engine_fatal(9)) {
                note("exit " + name);
                return 9;
            }
        }
    }
    return 0;
}

DuoEngine make_engine(const std::string& tag, EngineId id, std::vector<std::string> args = {}, int64_t grant = 0) {
    DuoEngine e;
    e.tag = tag;
    e.id = id;
    e.entry = fake_engine;
    e.args = std::move(args);
    e.grant_mib = grant;
    return e;
}

// one scripted input line; wait_for: the line is delivered only after the engines have noted this word
struct Step {
    std::string line;
    std::string wait_for;
};

struct Result {
    int rc = -1;
    std::vector<std::string> out;
};

Result run_script(DuoEngine a, DuoEngine b, std::vector<Step> script, DuoFrontend::GrantSetter grant = nullptr, bool handover = false) {
    Result r;
    std::size_t next = 0;
    DuoFrontend fe(std::move(grant));
    if (handover) fe.enable_handover([] { return (int64_t) 1000; });
    auto source = [&script, &next](std::string& s) {
        if (next >= script.size()) return false;   // EOF
        const Step& st = script[next++];
        while (!st.wait_for.empty() && !noted(st.wait_for)) std::this_thread::sleep_for(1ms);
        s = st.line;
        return true;
    };
    auto sink = [&r](const std::string& line) { r.out.push_back(line); };   // called under the front end's output mutex
    r.rc = fe.run(std::move(a), std::move(b), source, sink);
    return r;
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

}  // namespace

int main() {
    // ---- QueueChannel on its own ----
    {
        std::vector<std::string> lines;
        std::vector<bool> kinds;
        QueueChannel ch([&](const std::string& l, bool is_log) {
            lines.push_back(l);
            kinds.push_back(is_log);
        });
        ch.write("abc", 3);
        ch.flush();
        CHECK(lines.empty());                       // flush does not emit a partial line
        ch.write("\nde", 3);
        CHECK(lines.size() == 1 && lines[0] == "abc");
        ch.write("f\nggg\n", 6);
        CHECK(lines.size() == 3 && lines[1] == "def" && lines[2] == "ggg");   // a line split over two writes is one line
        ch.log("err1\n", 5);
        CHECK(lines.size() == 4 && lines[3] == "err1" && kinds[3]);
        CHECK(!kinds[0]);
        ch.write("tail", 4);
        ch.finish();                                  // finish emits the partial remainder
        CHECK(lines.size() == 5 && lines[4] == "tail");
    }
    {
        // READY detection: the first token must be the literal READY
        QueueChannel ch([](const std::string&, bool) {});
        ch.write("READYX y\n", 9);
        ch.write("INFO READY\n", 11);
        CHECK(!ch.wait_ready(0ms));
        ch.write("READY 4096 stop\n", 16);
        CHECK(ch.wait_ready(0ms));
    }
    {
        // wait_ready: timeout, and the engine ending first
        QueueChannel ch([](const std::string&, bool) {});
        CHECK(!ch.wait_ready(10ms));
        std::thread t([&ch] { std::this_thread::sleep_for(20ms); ch.finish(); });
        CHECK(!ch.wait_ready(-1ms));
        t.join();
    }
    {
        // read_line blocks until a command arrives; a closed queue returns what is left, then false
        QueueChannel ch([](const std::string&, bool) {});
        std::thread t([&ch] { std::this_thread::sleep_for(20ms); ch.push_command("cmd1"); ch.close(); });
        std::string s;
        CHECK(ch.read_line(s) && s == "cmd1");
        CHECK(!ch.read_line(s));
        CHECK(!ch.push_command("late"));
        t.join();
    }
    {
        // request_exit records the code and closes the channel
        QueueChannel ch([](const std::string&, bool) {});
        ch.request_exit(5);
        CHECK(ch.exit_code() == 5);
        CHECK(!ch.push_command("after"));
        std::string s;
        CHECK(!ch.read_line(s));
    }

    // ---- DuoFrontend with two fake engines ----
    {
        // routing and start order: B starts only after A's READY
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2),
                              {{"qwen GEN foo", ""}, {"ds4 GEN bar", ""}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(noted_index("READY qwen") >= 0);
        CHECK(noted_index("start ds4") > noted_index("READY qwen"));
        CHECK(has(r.out, "qwen: TOKEN foo"));
        CHECK(has(r.out, "ds4: TOKEN bar"));
        CHECK(!has(r.out, "ds4: TOKEN foo") && !has(r.out, "qwen: TOKEN bar"));
        CHECK(has(r.out, "qwen: INFO x") && has(r.out, "ds4: READY 4096 stop"));
    }
    {
        // all: the rest of the line goes to both
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2), {{"all GEN baz", ""}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "qwen: TOKEN baz") && has(r.out, "ds4: TOKEN baz"));
    }
    {
        // an unknown first token gets the error line; nothing is sent
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2), {{"nope GEN x", ""}, {"", ""}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "ERR duo: start the line with qwen, ds4 or all"));
        CHECK(!has(r.out, "qwen: TOKEN x") && !has(r.out, "ds4: TOKEN x"));
        int errs = 0;
        for (const auto& l : r.out) errs += l == "ERR duo: start the line with qwen, ds4 or all";
        CHECK(errs == 2);   // the unknown line and the empty line
    }
    {
        // two engines printing at once: every line whole, tagged, exactly once
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2), {{"all SPAM", ""}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        std::map<std::string, int> expected_count;
        for (const char* tag : {"qwen", "ds4"}) {
            for (int k = 0; k < 300; ++k) {
                expected_count[std::string(tag) + ": line " + std::to_string(k) + " of " + tag] = 0;
            }
        }
        int payload_lines = 0;
        bool bad = false;
        for (const auto& l : r.out) {
            const std::string w = word(l);
            if (w == "qwen:" || w == "ds4:") {
                if (after(l) == "INFO x" || after(l) == "READY 4096 stop") continue;
                auto it = expected_count.find(l);
                if (it == expected_count.end()) {
                    bad = true;
                    std::fprintf(stderr, "unexpected line: [%s]\n", l.c_str());
                } else {
                    ++it->second;
                    ++payload_lines;
                }
            } else {
                bad = true;
                std::fprintf(stderr, "untagged line: [%s]\n", l.c_str());
            }
        }
        CHECK(!bad);
        CHECK(payload_lines == 600);
        bool all_once = true;
        for (const auto& kv : expected_count) all_once = all_once && kv.second == 1;
        CHECK(all_once);
    }
    {
        // partial lines: a line split by flush is one line; an unfinished last line comes out when the engine ends
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2),
                              {{"qwen PART", ""}, {"ds4 NOLF", ""}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "qwen: partial"));
        CHECK(has(r.out, "ds4: tail-no-newline"));
    }
    {
        // request_exit of qwen: qwen ends, ds4 still answers; a line to qwen then gets the not-running error
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2),
                              {{"qwen DIE", ""}, {"ds4 GEN after", ""}, {"qwen GEN x", "exit qwen"}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "ds4: TOKEN after"));
        CHECK(has(r.out, "ERR duo: qwen is not running"));
        CHECK(!has(r.out, "qwen: TOKEN x"));
    }
    {
        // engine_fatal of ds4 ends ds4 only and reports it as a line
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2),
                              {{"ds4 FATAL", ""}, {"qwen GEN ok", "exit ds4"}, {"QUIT", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "ds4: ENGINE FATAL 9"));
        CHECK(has(r.out, "qwen: TOKEN ok"));
    }
    {
        // an engine that ends before READY: its code is returned and B never starts
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1, {"early"}), make_engine("ds4", 2), {{"QUIT", ""}});
        CHECK(r.rc == 4);
        CHECK(has(r.out, "duo: qwen ended before READY (code 4)"));
        CHECK(!noted("start ds4"));
    }
    {
        // EOF (no QUIT) ends both engines
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2), {{"qwen GEN a", ""}});
        CHECK(r.rc == 0);
        CHECK(has(r.out, "qwen: TOKEN a"));
    }
    {
        // grants: passed to the setter only when set; without a setter the grant is reported
        g_log.clear();
        std::vector<std::pair<EngineId, int64_t>> got;
        Result r = run_script(make_engine("qwen", 1, {}, 16), make_engine("ds4", 2, {}, 0), {{"QUIT", ""}},
                              [&got](EngineId id, int64_t bytes) { got.push_back({id, bytes}); });
        CHECK(r.rc == 0);
        CHECK(got.size() == 1 && got[0].first == 1 && got[0].second == (int64_t) 16 << 20);
        Result r2 = run_script(make_engine("qwen", 1, {}, 16), make_engine("ds4", 2), {{"QUIT", ""}});
        CHECK(has(r2.out, "duo: qwen grant ignored: no GPU budget in this build"));
    }

    {
        // hand-over: a request for the other engine first shrinks the active one (the whole card as the reserve), then grows the new one
        g_log.clear();
        Result r = run_script(make_engine("qwen", 1), make_engine("ds4", 2),
                              {{"qwen GEN a", ""}, {"ds4 GEN b", ""}, {"ds4 GEN c", ""}, {"qwen GEN d", ""}, {"QUIT", ""}},
                              nullptr, true);
        CHECK(r.rc == 0);
        const int q1 = noted_index("vram qwen []");               // the first request: nothing active, qwen grows
        const int s1 = noted_index("vram qwen [1000]");          // then ds4's request: qwen to its floor ...
        const int d1 = noted_index("vram ds4 []");                // ... ds4 takes the rest
        CHECK(q1 >= 0 && s1 > q1 && d1 > s1);
        CHECK(noted_index("gen ds4") > d1);                       // the request goes on only after both answered
        CHECK(has(r.out, "duo: hand-over qwen -> ds4"));
        CHECK(has(r.out, "duo: hand-over ds4 -> qwen"));
        int n = 0;
        for (const std::string& e : g_log) n += e == "vram ds4 []";
        CHECK(n == 1);                                            // the second ds4 request does not hand over again
    }

    if (failures == 0) std::printf("duo_frontend_test: all checks passed\n");
    return failures == 0 ? 0 : 1;
}
