// tests/core/router_state_test.cpp - the stateful router term's host reference (include/strata/core/router_state.hpp): no CUDA, no engine.
// (a) init checks (shape, decay); (b) decay 0 keeps exactly the last row's picks; (c) the decayed record against a two-pass
// reference for a random route; (d) layers are independent; (e) bad ids throw and change nothing; (f) the term is the identity
// at weight 0 (bit for bit, including -0.0 and NaN), and adds weight * term otherwise.
#include "strata/core/router_state.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

using strata::core::RouterState;

static int failures = 0;
#define CHECK(cond, msg)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            std::printf("FAIL: %s (%s:%d)\n", msg, __FILE__, __LINE__); \
            ++failures;                                                   \
        }                                                                 \
    } while (0)

static bool same_bits(float a, float b) {
    uint32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    return x == y;
}

int main() {
    // (a) init checks
    {
        RouterState st;
        bool threw = false;
        try { strata::core::router_state_init(st, 0, 8, 2, 0.5f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "a zero layer count is refused");
        threw = false;
        try { strata::core::router_state_init(st, 2, 8, 9, 0.5f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "k above the expert count is refused");
        threw = false;
        try { strata::core::router_state_init(st, 2, 8, 2, 1.0f); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "decay 1 is refused (the record would never forget)");
        strata::core::router_state_init(st, 3, 8, 2, 0.5f);
        CHECK(st.on && st.s.size() == 24, "init allocates [layers][experts] and turns the state on");
        CHECK(st.s[0] == 0.0f && st.s[23] == 0.0f, "init zeroes the record");
    }

    // (b) decay 0: the record is the last row's picks
    {
        RouterState st;
        strata::core::router_state_init(st, 1, 6, 2, 0.0f);
        const int32_t r1[2] = {0, 3}, r2[2] = {4, 5};
        strata::core::router_state_commit(st, 0, r1);
        strata::core::router_state_commit(st, 0, r2);
        CHECK(strata::core::router_state_value(st, 0, 0) == 0.0f, "decay 0: an expert of an old row is forgotten");
        CHECK(strata::core::router_state_value(st, 0, 3) == 0.0f, "decay 0: an expert of an old row is forgotten (3)");
        CHECK(strata::core::router_state_value(st, 0, 4) == 1.0f && strata::core::router_state_value(st, 0, 5) == 1.0f,
              "decay 0: the last row's picks are 1");
    }

    // (c) random route against a two-pass reference: s = sum_t decay^(T-1-t) * onehot(picks_t)
    {
        const int L = 4, E = 16, K = 3, T = 200;
        const float d = 0.9f;
        std::mt19937 rng(12345);
        std::uniform_int_distribution<int> pick(0, E - 1);
        std::vector<std::vector<int32_t>> route((size_t) T * L, std::vector<int32_t>(K));
        for (auto& row : route)
            for (int r = 0; r < K; ++r) row[(size_t) r] = pick(rng);
        RouterState st;
        strata::core::router_state_init(st, L, E, K, d);
        for (int t = 0; t < T; ++t)
            for (int l = 0; l < L; ++l) strata::core::router_state_commit(st, l, route[(size_t) t * L + l].data());
        double worst = 0.0;
        for (int l = 0; l < L; ++l)
            for (int e = 0; e < E; ++e) {
                double ref = 0.0;
                for (int t = 0; t < T; ++t)
                    for (int r = 0; r < K; ++r)
                        if (route[(size_t) t * L + l][(size_t) r] == e) ref += std::pow((double) d, (double) (T - 1 - t));
                const double err = std::fabs(ref - (double) strata::core::router_state_value(st, l, e));
                if (err > worst) worst = err;
            }
        std::printf("(c) decayed record vs two-pass reference: worst |error| = %.3g over %d layers x %d experts\n", worst, L, E);
        CHECK(worst < 1e-3, "decayed record matches the two-pass reference");
    }

    // (d) layers are independent
    {
        RouterState st;
        strata::core::router_state_init(st, 2, 4, 1, 0.5f);
        const int32_t a[1] = {2};
        strata::core::router_state_commit(st, 1, a);
        CHECK(strata::core::router_state_value(st, 0, 2) == 0.0f, "a commit at layer 1 leaves layer 0 untouched");
        CHECK(strata::core::router_state_value(st, 1, 2) == 1.0f, "a commit at layer 1 sets its own expert");
        CHECK(!strata::core::router_state_commit(st, 2, a), "a layer out of range is refused, nothing changes");
    }

    // (e) a bad id throws and leaves the record as it was
    {
        RouterState st;
        strata::core::router_state_init(st, 1, 4, 2, 0.5f);
        const int32_t ok[2] = {1, 2}, bad[2] = {1, 9};
        strata::core::router_state_commit(st, 0, ok);
        const std::vector<float> before = st.s;
        bool threw = false;
        try { strata::core::router_state_commit(st, 0, bad); } catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "an id outside the expert range throws");
        CHECK(st.s == before, "a refused row changes nothing");
    }

    // (f) the term is the identity at weight 0, bit for bit
    {
        const float probes[] = {0.0f, -0.0f, 1.5f, -3.25f, 1e30f, NAN, INFINITY};
        bool identical = true;
        for (float x : probes)
            for (float t : {0.0f, 2.0f, -7.0f})
                identical = identical && same_bits(strata::core::route_term_apply(x, t, 0.0f), x);
        CHECK(identical, "weight 0 returns the logit bit for bit (no add, so -0.0 and NaN are kept)");
        CHECK(strata::core::route_term_apply(1.0f, 2.0f, 0.5f) == 2.0f, "weight 0.5 adds 0.5 * term");
        CHECK(strata::core::route_term_apply(1.0f, 2.0f, 0.0f) == 1.0f, "weight 0 adds nothing");
    }

    if (failures == 0) std::printf("router_state_test: all checks passed\n");
    else std::printf("router_state_test: %d check(s) FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
