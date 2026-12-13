// The learned prompt chunk's pure part (generate.cpp ChunkLearn): the probe, the settle rule and the whole-or-nothing file read.
// No GPU and no model: include/strata/prefill/chunk_learn.hpp only.
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <sstream>
#include <string>

#include "strata/prefill/chunk_learn.hpp"

using namespace strata::prefill::chunk_learn;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

// One run of the step search from a reference, each test read at us(chunk) with wait fraction f (the chunk's figure is exact, not noisy).
// resume: each test's state goes through its file line and back before the next step (a restart between tests).
struct Run { int best = 0, tests = 0; std::string path; };
static Run run_search(int ref, double f, const std::function<double(int)>& us, bool resume) {
    Search s;
    Run r;
    char buf[96];
    std::snprintf(buf, sizeof buf, "ref %d (%.2f)", floor_grid(ref), us(floor_grid(ref)));
    r.path = buf;
    int c = search_begin(s, ref, us(floor_grid(ref)), f, kDefaultCost);
    while (c != 0) {
        if (resume) s = search_of(entry_of(s));
        const double u = us(c);
        ++r.tests;
        const bool ok = u <= (1.0 + kDefaultCost) * s.us_best;
        std::snprintf(buf, sizeof buf, " -> %d (%.2f %s)", c, u, ok ? "ok" : "worse");
        r.path += buf;
        c = search_step(s, u, f, kDefaultCost);
    }
    r.best = s.best;
    std::snprintf(buf, sizeof buf, " -> settled at %d", s.best);
    r.path += buf;
    return r;
}

int main() {
    // the probe: 0.67 of the reference, on the 256 grid, never below 512 and never at or above the reference
    CHECK(probe_for(4096) == 2816);     // 2744 -> 11 x 256
    CHECK(probe_for(768) == 512);       // 515 -> 2 x 256
    CHECK(probe_for(16384) == 11008);   // 10977 -> 43 x 256
    CHECK(probe_for(512) == 0);         // 343 -> 256: below the minimum, settled at the reference
    CHECK(probe_for(256) == 0);
    CHECK(probe_for(0) == 0);

    // the settle rule on an exact model t(c) = 10 + 40000 / c: us_a = t(4096), us_b = t(2816)
    // t(c) <= 1.05 t(4096) = 20.754 first holds at c = 3840 (t = 20.417; t(3584) = 21.16)
    const double us_a = 10.0 + 40000.0 / 4096.0;
    const double us_b = 10.0 + 40000.0 / 2816.0;
    CHECK(settle_pair(us_a, 4096, us_b, 2816, kDefaultCost) == 3840);
    CHECK(settle_pair(us_a, 4096, us_b, 2816, 0.0) == 0);   // eps 0: nothing below 4096 costs no more than the reference
    // a probe that costs more a token by a lot: no chunk below the reference is acceptable
    CHECK(settle_pair(us_a, 4096, 40.0, 2816, kDefaultCost) == 0);
    // a probe that costs less (noise or a warm cache): no cap, the auto chunk stays
    CHECK(settle_pair(20.0, 4096, 19.5, 2816, kDefaultCost) == 0);
    // unusable points
    CHECK(settle_pair(us_a, 2816, us_b, 4096, kDefaultCost) == 0);   // the probe is not smaller
    CHECK(settle_pair(0.0, 4096, us_b, 2816, kDefaultCost) == 0);    // no time measured
    CHECK(settle_pair(us_a, 4096, us_b, 0, kDefaultCost) == 0);      // no second point

    // one line
    std::string key;
    Entry e;
    CHECK(parse_line("k/x 1 3840 4096 19.77 2816 24.20", key, e));
    CHECK(key == "k/x" && e.settled == 1 && e.chosen == 3840 && e.c_a == 4096 && e.c_b == 2816);
    CHECK(!parse_line("k/x 1 3840 4096 19.77 2816", key, e));           // six fields
    CHECK(!parse_line("k/x 1 3840 4096 19.77 2816 24.20 9", key, e));   // eight fields
    CHECK(!parse_line("k/x 2 3840 4096 19.77 2816 24.20", key, e));     // settled is 0 or 1
    CHECK(!parse_line("k/x 1 -5 4096 19.77 2816 24.20", key, e));       // negative chunk
    CHECK(!parse_line("NVIDIA_GeForce_RTX_3060/12288MiB 4096 1 530", key, e));   // the DeepSeek learner's line

    // the file, whole or nothing
    std::map<std::string, std::string> m;
    std::istringstream good("k1/x 0 0 4096 19.50 0 0\nk2/x 1 3840 4096 19.80 2816 24.20\n");
    CHECK(read_file(good, m) && m.size() == 2);
    std::istringstream cut("k2/x 1 3840 4096 19.80 2816 24.20");   // no newline at the end: cut short
    CHECK(!read_file(cut, m));
    std::istringstream bad("k2/x 1 3840 4096 19.80 2816 24.20\ngarbage\n");
    CHECK(!read_file(bad, m));
    std::istringstream empty("");
    CHECK(read_file(empty, m) && m.empty());

    // the sample: ordinary reads of two chunks add up at one chunk size until six chunks' worth, then the figure is their us a token
    CHECK(is_pass(2 * 2816, 40.0, 2816));           // a read of two chunks counts
    CHECK(!is_pass(2 * 2816 - 1, 40.0, 2816));      // less than two chunks does not
    CHECK(!is_pass(4 * 2816, 0.0, 2816));           // no time, no figure
    CHECK(!is_pass(8192, 10.0, 128));               // below the grid
    Accum acc;
    CHECK(!acc.add(2 * 2816, 20.0, 2816));          // 2 chunks
    CHECK(!acc.add(2 * 2816, 20.0, 2816));          // 4 chunks
    CHECK(acc.add(2 * 2816, 20.0, 2816));           // 6 chunks (16896 tokens): ready
    CHECK(acc.tokens == 6 * 2816 && std::fabs(acc.us_a_token() - 60.0 * 1000.0 / (6.0 * 2816.0)) < 1e-9);
    acc.reset();
    CHECK(!acc.add(3 * 2816, 30.0, 2816));          // 3 chunks at 2816
    CHECK(!acc.add(3 * 2048, 30.0, 2048));          // a read at another chunk size starts the sum again: 6144 tokens at 2048
    CHECK(acc.tokens == 3 * 2048 && acc.c == 2048);
    CHECK(acc.add(3 * 2048, 30.0, 2048));           // 12288 = 6 x 2048: ready
    CHECK(std::fabs(acc.us_a_token() - 60.0 * 1000.0 / (6.0 * 2048.0)) < 1e-9);

    // the step search (wait rule): each test is a share of the chunk before it, judged on a synthetic us-a-token curve.  The paths print;
    // the checks: never above the reference, at most one test per grid step, the search resumes from its file line to the same result.
    const double f = 0.3;   // a wait fraction for every read in these curves
    const std::function<double(int)> u_shape = [](int c) { return 10.0 + 40000.0 / c + 0.002384 * c; };   // U: best near 4096
    const std::function<double(int)> better_small = [](int c) { return std::pow(2.0, c / 1024.0); };       // monotone: a smaller chunk is better
    const std::function<double(int)> worse_small = [](int c) { return std::pow(2.0, -c / 2048.0); };      // monotone: a smaller chunk is worse
    struct Case { const char* name; int ref; const std::function<double(int)>* us; } cases[] = {
        {"U-shaped", 8192, &u_shape}, {"monotone better (smaller)", 11205, &better_small}, {"monotone worse (smaller)", 11205, &worse_small},
        {"monotone better from 1242", 1242, &better_small}};
    for (const Case& k : cases) {
        const Run a = run_search(k.ref, f, *k.us, false);
        const Run b = run_search(k.ref, f, *k.us, true);
        std::printf("%s: %s\n", k.name, a.path.c_str());
        const int ref_g = floor_grid(k.ref);
        CHECK(a.best == b.best && a.tests == b.tests);                 // resumes from the file line to the same answer
        CHECK(a.best == 0 || (a.best < ref_g && a.best >= kMinChunk));  // never above the reference
        CHECK(a.tests <= (ref_g - kMinChunk) / kGrid);                  // at most one test per grid step
    }
    const Run u = run_search(8192, f, u_shape, false);
    CHECK(u.best >= 2048 && u.best <= 6400);   // the U's floor is near 4096: the search stops on it, not at the top or the bottom
    const Run w = run_search(11205, f, worse_small, false);
    CHECK(w.best == 0 && w.tests == 1);        // the first test is worse: settled at the reference, no cap

    // the step sizes from the chunk the reference was rounded to (11205 -> 11008; 1242 -> 1024), by wait fraction
    for (const int start : {11205, 1242})
        for (const double ff : {0.1, 0.3, 0.5}) {
            std::printf("steps from %d at f=%.1f:", start, ff);
            int c = floor_grid(start);
            while ((c = next_below(c, ff, kDefaultCost)) != 0) std::printf(" %d", c);
            std::printf("\n");
        }

    if (failed != 0) {
        std::printf("FAIL chunk_learn_test: %d check(s)\n", failed);
        return 1;
    }
    std::printf("PASS chunk_learn_test\n");
    return 0;
}
