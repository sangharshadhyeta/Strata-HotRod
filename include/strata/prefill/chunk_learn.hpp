// include/strata/prefill/chunk_learn.hpp - the pure part of the learned prompt chunk (no GPU, no model).
//
// generate.cpp (ChunkLearn) measures the microseconds a token a batched prompt read takes at two chunk sizes and keeps the
// smallest chunk whose modelled cost is within the accepted read cost of the reference chunk's.  This header holds the
// arithmetic and the file format, so that a GPU-free test can check them (tests/prefill/chunk_learn_test.cpp).
//
// The file is <pack>/prefill-chunk.txt, one line per machine key:
//     <key> <settled 0|1> <chosen> <c_a> <us_a> <c_b> <us_b>
// The step search (wait rule) keeps its state in the same seven fields: c_a / us_a the reference, chosen the best so far (0 = the
// reference), c_b the chunk under test (0 = none), us_b the best's figure; settled 1: chosen is the cap.  search_of / entry_of convert.
// Whole or nothing: any line that does not parse, or a last line without its newline, makes the whole file unusable.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <istream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace strata::prefill::chunk_learn {

constexpr int kGrid = 256;             // chunks are multiples of this
constexpr int kMinChunk = 512;         // no probe and no cap below this
constexpr int kSampleChunks = 6;       // a read is a sample only when it is this many chunks long
constexpr double kProbeFrac = 0.67;    // the second point is this fraction of the reference chunk
constexpr double kLowFrac = 0.75;      // the search starts no lower than this fraction of the smaller sample
constexpr double kDefaultCost = 0.05;  // the read cost accepted (STRATA_PREFILL_CHUNK_COST)

inline int round_grid(double c) { return (int) (std::lround(c / kGrid) * kGrid); }

// The second point for a reference of c_a tokens: 0 when no grid chunk between kMinChunk and c_a is left (the chunk is
// settled at the reference: nothing smaller is tested).
inline int probe_for(int c_a) {
    const int p = round_grid(kProbeFrac * c_a);
    return p < kMinChunk || p >= c_a ? 0 : p;
}

// The chunk the model t(c) = a + b / c settles at, fitted through (c_a, us_a) and (c_b, us_b) (microseconds a token):
// the smallest grid chunk from the search's start up to c_a whose modelled cost is within (1 + eps) of us_a.
// Returns 0 for "no cap" (the auto chunk stays): nothing smaller is acceptable, or the smaller chunk did not cost more
// a token (b <= 0: noise or a warm cache, which is no evidence for a cap), or the points are not usable.
inline int settle_pair(double us_a, int c_a, double us_b, int c_b, double eps) {
    if (c_a <= 0 || c_b <= 0 || c_b >= c_a || !(us_a > 0.0) || !(us_b > 0.0)) return 0;
    const double ia = 1.0 / c_a, ib = 1.0 / c_b;
    const double b = (us_b - us_a) / (ib - ia);
    if (!(b > 0.0)) return 0;
    const double a = us_a - b * ia;
    const int lo = std::max(kMinChunk, round_grid(kLowFrac * std::min(c_a, c_b)));
    for (int c = lo; c < c_a; c += kGrid)
        if (a + b / c <= (1.0 + eps) * us_a) return c;
    return 0;
}

// One line of the file.
struct Entry {
    int settled = 0, chosen = 0, c_a = 0, c_b = 0;
    double us_a = 0.0, us_b = 0.0;
};

// Seven fields and nothing else; no negative number; settled is 0 or 1.
// The key is everything before the six numbers: it may hold spaces (the model part "L40 E256 H2048 F512 fp<hex>" does), so
// the line is split from its end - the last six fields are the numbers.  A line written with a space-free key reads the same.
inline bool parse_line(const std::string& line, std::string& key, Entry& e) {
    constexpr std::size_t kFields = 6;   // settled, chosen, c_a, us_a, c_b, us_b
    std::istringstream ls(line);
    std::vector<std::string> w;
    for (std::string t; ls >> t;) w.push_back(t);
    if (w.size() < kFields + 1) return false;   // a key word and the six numbers at least
    const std::size_t nk = w.size() - kFields;
    key = w[0];
    for (std::size_t i = 1; i < nk; ++i) key += " " + w[i];   // the key's words, joined as the writer joins them
    std::istringstream ns(w[nk] + " " + w[nk + 1] + " " + w[nk + 2] + " " + w[nk + 3] + " " + w[nk + 4] + " " + w[nk + 5]);
    std::string extra;
    Entry x;
    if (!(ns >> x.settled >> x.chosen >> x.c_a >> x.us_a >> x.c_b >> x.us_b) || (ns >> extra)) return false;
    if (key.empty() || x.settled < 0 || x.settled > 1 || x.chosen < 0 || x.c_a < 0 || x.c_b < 0 || x.us_a < 0.0 || x.us_b < 0.0)
        return false;
    e = x;
    return true;
}

// The whole file, whole or nothing: false when a line does not parse or the file ends without a newline (cut short).
// An absent or empty file is an empty file (true).  `lines` maps each key to its line; a later line for a key wins.
inline bool read_file(std::istream& in, std::map<std::string, std::string>& lines) {
    lines.clear();
    std::string line;
    while (std::getline(in, line)) {
        if (in.eof()) return false;   // no newline at the end: the file was cut short
        std::string key;
        Entry e;
        if (!parse_line(line, key, e)) return false;
        lines[key] = line;
    }
    return true;
}

// The step search (the wait rule; generate.cpp chunk_learn_sample_wait).  The reference chunk is read first.  Each test is a chunk below
// the one before it, a fixed share of it: next = cur * r, with r = (f / (f + eps))^1.5 - the existing wait model's chunk where the wait
// would cost eps more, f being the wait fraction measured on the read at cur - rounded to the grid and never less than kMaxStepDrop of
// cur.  A test is accepted while its us a token is within (1 + eps) of the best accepted so far; the first test not accepted ends the
// search on the best so far (the reference itself: no cap).  Every test is at least one grid step below the one before, so the
// tests number at most (reference - kMinChunk) / kGrid; in practice the drop cap makes it a few.
// The one new constant: the largest drop of one step.  The share kept is at least half (a step never more than halves the chunk).
constexpr double kMaxStepDrop = 0.5;

// The wait model's step ratio for a wait fraction f (eps > 0): (f / (f + eps))^1.5, never below kMaxStepDrop.
inline double step_ratio(double f, double eps) {
    const double ff = std::max(f, 0.0);
    return std::max(kMaxStepDrop, std::pow(ff / (ff + eps), 1.5));
}

// The next test below cur: cur * step_ratio, on the grid, at least one grid step below cur; 0 when it is below kMinChunk.
inline int next_below(int cur, double f, double eps) {
    int c = round_grid((double) cur * step_ratio(f, eps));
    if (c >= cur) c = cur - kGrid;
    return c >= kMinChunk ? c : 0;
}

// The state of one search.  ref: the reference chunk, rounded down to the grid (a test is always below it).  best: the best
// accepted chunk, 0 = the reference; us_best its figure.  cur: the chunk under test (0 = none).
struct Search {
    int ref = 0, best = 0, cur = 0;
    double us_ref = 0.0, us_best = 0.0;
    bool done = false;
};

inline int floor_grid(int c) { return c > 0 ? c / kGrid * kGrid : 0; }

// The reference was read at us_ref with wait fraction f: returns the first chunk to test (0: none, settled at the reference).
inline int search_begin(Search& s, int ref, double us_ref, double f, double eps) {
    s = Search{};
    s.ref = floor_grid(ref);
    s.us_ref = us_ref;
    s.us_best = us_ref;
    s.cur = s.ref > 0 ? next_below(s.ref, f, eps) : 0;
    s.done = s.cur == 0;
    return s.cur;
}

// The chunk under test read at us a token with wait fraction f: returns the next chunk to test (0: settled; s.best is the chunk to
// use, 0 = no cap).  A figure that is not positive is no decision: the same chunk stays under test.
inline int search_step(Search& s, double us, double f, double eps) {
    if (s.done || s.cur == 0) return 0;
    if (!(us > 0.0)) return s.cur;
    if (us > (1.0 + eps) * s.us_best) {   // worse than the best so far by more than eps: the search ends on the best
        s.done = true;
        s.cur = 0;
        return 0;
    }
    s.best = s.cur;
    s.us_best = us;
    s.cur = next_below(s.cur, f, eps);
    if (s.cur == 0) s.done = true;
    return s.cur;
}

// The search as its line (see the file comment).  An unsettled line's best is kept only with its figure (us_b > 0).
inline Entry entry_of(const Search& s) {
    Entry e;
    e.settled = s.done ? 1 : 0;
    e.chosen = s.best;
    e.c_a = s.ref;
    e.us_a = s.us_ref;
    e.c_b = s.done ? 0 : s.cur;
    e.us_b = s.best > 0 ? s.us_best : 0.0;
    return e;
}

// The search of a line (the reverse of entry_of).  An old unsettled line (the next candidate in c_b, us_b 0) reads as a search whose
// best is the reference.
inline Search search_of(const Entry& e) {
    Search s;
    s.ref = e.c_a;
    s.us_ref = e.us_a;
    s.best = e.chosen > 0 && e.chosen < e.c_a && e.us_b > 0.0 ? e.chosen : 0;
    s.us_best = s.best > 0 ? e.us_b : e.us_a;
    s.cur = e.settled ? 0 : e.c_b;
    s.done = e.settled != 0;
    return s;
}

// Reads that count toward a sample (Accum below): a prompt read of at least this many chunks.  Ordinary prompts feed the learner
// this way, so a single long read (kSampleChunks chunks) is no longer needed to measure one (DeepSeek's learner sums its reads
// the same way: reads of two chunks or more, six chunks' worth in all).
constexpr int kPassChunks = 2;

inline bool is_pass(int64_t tokens, double ms, int c_used) {
    return tokens >= (int64_t) kPassChunks * c_used && ms > 0.0 && c_used >= kGrid;
}

// The sample: reads at the same chunk size add up (tokens and milliseconds) until kSampleChunks chunks' worth is reached.
// A read at another chunk size starts the sum again (its time per token is a different figure).  Pure bookkeeping, no GPU.
struct Accum {
    double ms = 0.0;
    int64_t tokens = 0;
    int c = 0;
    // Adds one read; true when the sum has reached six chunks' worth at c_used (the figure is then us_a_token()).
    bool add(int64_t n, double milli, int c_used) {
        if (c_used != c) {
            ms = 0.0;
            tokens = 0;
            c = c_used;
        }
        ms += milli;
        tokens += n;
        return tokens >= (int64_t) kSampleChunks * c_used;
    }
    double us_a_token() const { return tokens > 0 ? ms * 1000.0 / (double) tokens : 0.0; }
    void reset() { *this = Accum{}; }
};

}  // namespace strata::prefill::chunk_learn
