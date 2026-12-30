// (asserts stay on in a Release build: the test is its own check)
// Checks the give-up state rule (strata/core/state_gate.hpp) against hand-made top-1 sequences, and against a brute-force
// reference written here from the rule's words (serve/state_gate.py's _close: share, window mean, strict >).
#undef NDEBUG
#include "strata/core/state_gate.hpp"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

using strata::core::StateGate;
using strata::core::StateGateConfig;

namespace {

// The rule, written out: rows r = 0, stride, 2 stride, ... are samples; shares of the samples after the first; the first
// full window (window shares) whose mean is > level fires, at that share count.
struct Ref {
    int64_t fired_share = -1, fired_row = -1;
    double peak = 0.0;
    int64_t samples = 0, shares = 0;
};

Ref reference(const StateGateConfig& c, int n_layers, const std::vector<std::vector<int32_t>>& rows) {
    Ref r;
    std::vector<double> sh;
    const std::vector<int32_t>* prev = nullptr;
    bool fired = false;
    for (size_t row = 0; row < rows.size() && !fired; row += (size_t) c.stride) {
        ++r.samples;
        const std::vector<int32_t>& cur = rows[row];
        if (prev != nullptr) {
            int64_t diff = 0;
            for (int l = 0; l < n_layers; ++l)
                if (cur[(size_t) l] != (*prev)[(size_t) l]) ++diff;
            sh.push_back((double) diff / n_layers);
            ++r.shares;
            if ((int) sh.size() >= c.window) {
                double m = 0.0;
                for (size_t i = sh.size() - (size_t) c.window; i < sh.size(); ++i) m += sh[i];
                m /= c.window;
                if (m > r.peak) r.peak = m;
                if (m > c.level) {
                    fired = true;
                    r.fired_share = r.shares;
                    r.fired_row = (int64_t) row;
                }
            }
        }
        prev = &cur;
    }
    return r;
}

// Runs the gate over every row (the engine offers each committed row; the gate samples its own rows).
Ref run_gate(const StateGateConfig& c, int n_layers, const std::vector<std::vector<int32_t>>& rows) {
    StateGate g(c, n_layers);
    for (size_t row = 0; row < rows.size(); ++row) g.offer((int64_t) row, rows[row].data());
    Ref r;
    r.fired_share = g.fired() ? g.fired_sample() : -1;
    r.fired_row = g.fired() ? g.fired_row() : -1;
    r.peak = g.peak();
    r.samples = g.samples();
    r.shares = g.shares();
    return r;
}

void same(const Ref& a, const Ref& b, const char* what) {
    if (a.fired_share != b.fired_share || a.fired_row != b.fired_row || a.samples != b.samples || a.shares != b.shares ||
        a.peak != b.peak) {
        std::fprintf(stderr, "%s: gate fired_share=%lld row=%lld samples=%lld shares=%lld peak=%.6f; reference %lld %lld %lld %lld %.6f\n",
                     what, (long long) b.fired_share, (long long) b.fired_row, (long long) b.samples, (long long) b.shares, b.peak,
                     (long long) a.fired_share, (long long) a.fired_row, (long long) a.samples, (long long) a.shares, a.peak);
        std::abort();
    }
}

// rows where layer l's top-1 is `base + (l < changed_layers ? row_index : 0)`: each step changes `changed` layers
std::vector<std::vector<int32_t>> stepped(int n_layers, int rows, int changed_per_step) {
    std::vector<std::vector<int32_t>> out;
    std::vector<int32_t> cur((size_t) n_layers, 7);
    for (int r = 0; r < rows; ++r) {
        if (r > 0)
            for (int l = 0; l < changed_per_step; ++l) cur[(size_t) l] += 1000;   // a new expert id: always different
        out.push_back(cur);
    }
    return out;
}

}  // namespace

int main() {
    int cases = 0;
    StateGateConfig on;
    on.on = true;   // stride 8, window 16, level 0.966 (the defaults)
    assert(on.valid());
    {   // the defaults are the rule's
        assert(on.stride == 8 && on.window == 16 && on.level == 0.966);
    }
    {   // a router that never changes its top-1: every share 0, never fires, peak 0
        const auto rows = stepped(40, 8 * 40, 0);
        const Ref r = run_gate(on, 40, rows);
        assert(r.fired_share == -1 && r.peak == 0.0 && r.samples == 40 && r.shares == 39);
        same(reference(on, 40, rows), r, "static top-1");
        ++cases;
    }
    {   // every layer changes every sample: shares 1.0, the first full window (16 shares) fires at share 16
        const auto rows = stepped(40, 8 * 40, 40);
        const Ref r = run_gate(on, 40, rows);
        assert(r.fired_share == 16 && r.fired_row == 8 * 16 && r.peak == 1.0);
        same(reference(on, 40, rows), r, "all layers change");
        ++cases;
    }
    {   // 39 of 40 layers change each sample: share 0.975 > 0.966 fires; 38 of 40 (0.95) does not
        const auto hi = stepped(40, 8 * 40, 39);
        const Ref rh = run_gate(on, 40, hi);
        assert(rh.fired_share == 16);
        same(reference(on, 40, hi), rh, "39 of 40 change");
        const auto lo = stepped(40, 8 * 40, 38);
        const Ref rl = run_gate(on, 40, lo);
        assert(rl.fired_share == -1 && rl.peak > 0.94 && rl.peak < 0.96);
        same(reference(on, 40, lo), rl, "38 of 40 change");
        ++cases;
    }
    {   // the level is strict: a window mean exactly at the level does not fire (level 0.5, shares exactly 0.5)
        StateGateConfig half = on;
        half.level = 0.5;
        const auto rows = stepped(40, 8 * 40, 20);   // every share exactly 0.5
        const Ref r = run_gate(half, 40, rows);
        assert(r.fired_share == -1 && r.peak == 0.5);
        same(reference(half, 40, rows), r, "mean equal to the level");
        ++cases;
    }
    {   // a burst: samples 1..15 change every layer (15 shares of 1.0), then the router is quiet.  The first full window
        // (shares 1..16) has mean 15/16 = 0.9375 < 0.966: no fire, and the peak is that mean.  Rows between samples are
        // not read: the rows of sample s are 8 s, and the values change only at sample rows.
        const int L = 40, samples = 40;
        std::vector<std::vector<int32_t>> rows;
        std::vector<int32_t> cur((size_t) L, 1);
        for (int s = 0; s < samples; ++s) {
            if (s >= 1 && s <= 15)
                for (int l = 0; l < L; ++l) cur[(size_t) l] += 1;   // every layer's top-1 moves at this sample
            for (int k = 0; k < 8; ++k) rows.push_back(cur);       // the sample's row and the seven rows after it
        }
        const Ref r = run_gate(on, L, rows);
        assert(r.fired_share == -1 && r.peak == 15.0 / 16.0);
        same(reference(on, L, rows), r, "burst");
        ++cases;
    }
    {   // stride and window are honoured: stride 4 samples 4x as often, window 4 fires on the fourth share
        StateGateConfig c = on;
        c.stride = 4;
        c.window = 4;
        const auto rows = stepped(40, 64, 40);
        const Ref r = run_gate(c, 40, rows);
        assert(r.fired_share == 4 && r.fired_row == 4 * 4);
        same(reference(c, 40, rows), r, "stride 4, window 4");
        ++cases;
    }
    {   // rows that are not on the stride are not samples and change nothing
        StateGate g(on, 3);
        const int32_t a[3] = {1, 2, 3}, b[3] = {9, 9, 9};
        assert(!g.offer(1, a) && !g.offer(7, b) && g.samples() == 0);
        assert(g.offer(0, a) && g.samples() == 1 && g.shares() == 0);
        assert(!g.offer(3, b) && g.offer(8, b) && g.shares() == 1);
        ++cases;
    }
    {   // once fired, the gate reads nothing more
        StateGateConfig c = on;
        c.window = 2;
        StateGate g(c, 4);
        const int32_t x[4] = {0, 0, 0, 0}, y[4] = {1, 1, 1, 1};
        assert(g.offer(0, x) && g.offer(8, y));
        assert(!g.fired());
        assert(g.offer(16, x));                                        // shares 1.0, 1.0: the window of 2 fires at share 2
        assert(g.fired() && g.fired_sample() == 2 && g.fired_row() == 16);
        const int64_t n = g.samples();
        assert(!g.offer(24, y) && !g.offer(32, x) && g.samples() == n);
        ++cases;
    }
    {   // a deterministic pseudo-random sequence with mixed changes, against the reference (many shapes)
        unsigned long long s = 88172645463325252ull;
        auto next = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };
        for (int trial = 0; trial < 300; ++trial) {
            const int L = 1 + (int) (next() % 40);
            StateGateConfig c = on;
            c.stride = 1 + (int) (next() % 9);
            c.window = 1 + (int) (next() % 20);
            c.level = 0.05 * (1 + (int) (next() % 19));
            const int n_rows = 1 + (int) (next() % 300);
            std::vector<std::vector<int32_t>> rows((size_t) n_rows, std::vector<int32_t>((size_t) L));
            std::vector<int32_t> cur((size_t) L, 0);
            const int churn = (int) (next() % 101);   // percent of layers that change per row
            for (int r = 0; r < n_rows; ++r) {
                for (int l = 0; l < L; ++l)
                    if ((int) (next() % 100) < churn) cur[(size_t) l] = (int32_t) (next() % 6);
                rows[(size_t) r] = cur;
            }
            same(reference(c, L, rows), run_gate(c, L, rows), "random trial");
            ++cases;
        }
    }
    {   // the settings the caller can pass
        StateGateConfig bad = on;
        bad.stride = 0;
        assert(!bad.valid());
        bad = on;
        bad.window = 0;
        assert(!bad.valid());
        bad = on;
        bad.level = 1.5;
        assert(!bad.valid());
        ++cases;
    }
    std::printf("state_gate_test: %d cases passed\n", cases);
    return 0;
}
