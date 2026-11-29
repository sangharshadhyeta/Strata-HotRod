// The learned prompt chunk's pure part (generate.cpp ChunkLearn): the probe, the settle rule and the whole-or-nothing file read.
// No GPU and no model: include/strata/prefill/chunk_learn.hpp only.
#include <cstdio>
#include <map>
#include <sstream>
#include <string>

#include "strata/prefill/chunk_learn.hpp"

using namespace strata::prefill::chunk_learn;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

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

    if (failed != 0) {
        std::printf("FAIL chunk_learn_test: %d check(s)\n", failed);
        return 1;
    }
    std::printf("PASS chunk_learn_test\n");
    return 0;
}
