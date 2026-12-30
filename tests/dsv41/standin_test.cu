// Strata. Stand-ins in the DeepSeek engine's router (route_publish with a Standin, ds4_kernels.cu; Strata-HotRod's rank rule):
// no Standin is the router as it was; ranks below floor - 1 never swap; rank floor - 1 swaps within `edge` logits; ranks from the floor
// swap when weight x logit gap <= budget; a swap takes the best card-resident expert not picked, never twice; the weights stay the
// picks' own; the counters and the token's used / risk flags.  The chunk path's kernels (route_standin, route_standin_agree): the same
// swaps a row, the rows past sa_rows exact, the agree rule, a masked pick no candidate.  Needs a GPU (no model).
#include "ds4_kernels.cuh"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace strata::ds4;

static int fails = 0;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                 \
            ++fails;                                                                 \
        }                                                                            \
    } while (0)

constexpr int N = 384, K = 6, DIM = 8;
constexpr float kScale = 2.5f;

struct Out {
    int idx[K];
    float w[K];
    Standin st;
};

// the routing of one token: logits, bias 0, the card table `res` (ids on the card), with standin (or none)
static Out run(const std::vector<float>& logits, const std::vector<int>& res, const Standin* cfg) {
    std::vector<float> h_log(1024, -30.0f), h_bias(N, 0.0f), h_x(DIM, 0.0f);
    for (int i = 0; i < N; ++i) h_log[(size_t) i] = logits[(size_t) i];
    std::vector<unsigned long long> h_vram(N, 0ull);
    for (int e : res) h_vram[(size_t) e] = 0x1000ull + (unsigned long long) e * 64;
    float *d_log, *d_bias, *d_x, *d_w;
    int* d_idx;
    unsigned long long *d_vram, *d_plan;
    Standin* d_st = nullptr;
    cudaMalloc(&d_log, 1024 * 4);
    cudaMalloc(&d_bias, N * 4);
    cudaMalloc(&d_x, DIM * 4);
    cudaMalloc(&d_w, kPicks * 4);
    cudaMalloc(&d_idx, kPicks * 4);
    cudaMalloc(&d_vram, N * 8);
    cudaMalloc(&d_plan, kPicks * 8);
    cudaMemcpy(d_log, h_log.data(), 1024 * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), DIM * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vram, h_vram.data(), N * 8, cudaMemcpyHostToDevice);
    if (cfg != nullptr) {
        cudaMalloc(&d_st, sizeof(Standin));
        cudaMemcpy(d_st, cfg, sizeof(Standin), cudaMemcpyHostToDevice);
    }
    route_publish(d_log, d_bias, N, K, 1, kScale, d_vram, d_x, DIM, d_idx, d_w, d_plan, nullptr, 0, 0, nullptr, 0, 0, 0, 0, d_st);
    Out o{};
    cudaMemcpy(o.idx, d_idx, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o.w, d_w, K * 4, cudaMemcpyDeviceToHost);
    if (d_st != nullptr) cudaMemcpy(&o.st, d_st, sizeof(Standin), cudaMemcpyDeviceToHost);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL: CUDA %s\n", cudaGetErrorString(e));
        ++fails;
    }
    cudaFree(d_log); cudaFree(d_bias); cudaFree(d_x); cudaFree(d_w); cudaFree(d_idx); cudaFree(d_vram); cudaFree(d_plan);
    if (d_st != nullptr) cudaFree(d_st);
    return o;
}

static Standin cfg(int floor, float edge, float budget) {
    Standin s;
    std::memset(&s, 0, sizeof s);
    s.floor = floor;
    s.edge = edge;
    s.budget = budget;
    return s;
}

// the chunk path (STRATA_PREFILL_STANDIN): route() over the rows, route_standin on the first sa_rows, with `agree` the agree rule
// over all of them.  On the card: the experts of `res` (virtual slots below res.size()); `masked`: route()'s mask, moving at every
// rank.  ids / w: the rows' picks and weights afterwards (rows kPicks apart); w_route: the weights as route() left them.
struct Rows2 {
    std::vector<int> ids;
    std::vector<float> w, w_route;
};
static Rows2 run_chunk(const std::vector<std::vector<float>>& rows, const std::vector<int>& res, const Standin& c, int sa_rows,
                       bool agree, const std::vector<int>& masked = {}, const std::vector<int>& queued = {}) {
    const int T = (int) rows.size(), n_res = (int) res.size();
    std::vector<float> h_log((size_t) T * 1024, -30.0f), h_bias(N, 0.0f);
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < N; ++i) h_log[(size_t) t * 1024 + i] = rows[(size_t) t][(size_t) i];
    std::vector<int> h_vs(N, -1);
    for (int j = 0; j < n_res; ++j) h_vs[(size_t) res[(size_t) j]] = j;
    for (int j = 0; j < (int) queued.size(); ++j) h_vs[(size_t) queued[(size_t) j]] = n_res + j;   // (as flow_spec: the queued first)
    for (int e = 0, j = n_res + (int) queued.size(); e < N; ++e)
        if (h_vs[(size_t) e] < 0) h_vs[(size_t) e] = j++;
    std::vector<unsigned char> h_mask(N, 0);
    for (int e : masked) h_mask[(size_t) e] = 1;
    const size_t np = (size_t) T * kPicks;
    float *d_log, *d_bias, *d_w;
    int *d_idx, *d_pre, *d_vs, *d_need;
    unsigned char* d_mask;
    cudaMalloc(&d_log, h_log.size() * 4);
    cudaMalloc(&d_bias, N * 4);
    cudaMalloc(&d_w, np * 4);
    cudaMalloc(&d_idx, np * 4);
    cudaMalloc(&d_pre, np * 4);
    cudaMalloc(&d_vs, N * 4);
    cudaMalloc(&d_need, N * 4);
    cudaMalloc(&d_mask, N);
    cudaMemcpy(d_log, h_log.data(), h_log.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_bias, h_bias.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, h_vs.data(), N * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_mask, h_mask.data(), N, cudaMemcpyHostToDevice);
    cudaMemset(d_idx, 0, np * 4);
    cudaMemset(d_w, 0, np * 4);
    RouteMask rm;
    if (!masked.empty()) rm.m = d_mask, rm.floor = 0;
    route(d_log, d_bias, N, K, T, kScale, d_idx, d_w, 0, nullptr, nullptr, &rm);
    Rows2 o;
    o.ids.resize(np);
    o.w.resize(np);
    o.w_route.resize(np);
    cudaMemcpy(o.w_route.data(), d_w, np * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(d_pre, d_idx, np * 4, cudaMemcpyDeviceToDevice);
    route_standin(d_log, d_bias, N, K, sa_rows, d_idx, d_w, d_vs, n_res, c.floor, c.edge, c.budget, !masked.empty(), 0);
    if (agree) route_standin_agree(d_idx, d_pre, T, K, d_vs, n_res, N, d_need, 0, (int) queued.size());
    cudaMemcpy(o.ids.data(), d_idx, np * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(o.w.data(), d_w, np * 4, cudaMemcpyDeviceToHost);
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("FAIL: CUDA %s\n", cudaGetErrorString(e));
        ++fails;
    }
    cudaFree(d_log); cudaFree(d_bias); cudaFree(d_w); cudaFree(d_idx); cudaFree(d_pre); cudaFree(d_vs); cudaFree(d_need);
    cudaFree(d_mask);
    return o;
}

// row t's picks are `want`
static bool row_is(const Rows2& o, int t, const int (&want)[K]) {
    for (int r = 0; r < K; ++r)
        if (o.ids[(size_t) t * kPicks + r] != want[r]) return false;
    return true;
}

static void chunk_tests(const std::vector<float>& lg, const std::vector<int>& res) {
    {   // a chunk row takes the decode token's swaps (route_publish's), under each of the settings above; the weights stay route()'s
        const float g3 = 4.7f - 4.0f, g4 = 4.6f - 4.0f;
        const Out plain = run(lg, res, nullptr);
        const float mid = 0.5f * (plain.w[3] * g3 + plain.w[4] * g4);
        for (const Standin& c : {cfg(3, 1.0f, 1e9f), cfg(3, 0.0f, 0.0f), cfg(3, 0.0f, mid), cfg(0, 1.0f, mid)}) {
            const Out dec = run(lg, res, &c);
            const Rows2 o = run_chunk({lg}, res, c, 1, false);
            for (int r = 0; r < K; ++r) CHECK(o.ids[(size_t) r] == dec.idx[r] && o.w[(size_t) r] == o.w_route[(size_t) r]);
        }
    }
    // a second row: expert 3 its top pick, then 100 .. 104 (all off the card); the residents as in the first row
    std::vector<float> lg2 = lg;
    for (int i = 0; i < K; ++i) lg2[(size_t) i] = -10.0f;
    lg2[3] = 6.0f;
    for (int i = 0; i < 5; ++i) lg2[(size_t) (100 + i)] = 5.0f - 0.1f * (float) i;
    const Standin open = cfg(3, 1.0f, 1e9f);
    {   // without the agree rule each row swaps on its own
        const Rows2 o = run_chunk({lg, lg2}, res, open, 2, false);
        CHECK(row_is(o, 0, {0, 1, 10, 20, 30, 40}));
        CHECK(row_is(o, 1, {3, 100, 10, 20, 30, 40}));
    }
    {   // agree: row 1 keeps expert 3 (it is read anyway), so row 0 gets it back; the experts every row left stay replaced
        const Rows2 o = run_chunk({lg, lg2}, res, open, 2, true);
        CHECK(row_is(o, 0, {0, 1, 10, 3, 30, 40}));
        CHECK(row_is(o, 1, {3, 100, 10, 20, 30, 40}));
        for (size_t i = 0; i < o.w.size(); ++i) CHECK(o.w[i] == o.w_route[i]);
    }
    {   // a row past sa_rows (its logits are returned) routes exactly, and what it takes counts for the agree rule
        const Rows2 o = run_chunk({lg, lg2}, res, open, 1, true);
        CHECK(row_is(o, 0, {0, 1, 10, 3, 30, 40}));
        CHECK(row_is(o, 1, {3, 100, 101, 102, 103, 104}));
    }
    {   // agree: experts queued to be read already (200, picked by no row, and 4) are needed: the pick of 4 goes back, the rest stay
        const Rows2 o = run_chunk({lg}, res, open, 1, true, {}, {200, 4});
        CHECK(row_is(o, 0, {0, 1, 10, 20, 4, 40}));
    }
    {   // with a mask: resident expert 2 masked (moved to 10 by route()) is the router's own pick still, no stand-in for the row
        std::vector<int> res2 = res;
        res2.push_back(2);
        const Rows2 o = run_chunk({lg}, res2, open, 1, false, {2});
        CHECK(row_is(o, 0, {0, 1, 10, 20, 30, 40}));
    }
}

int main() {
    // the token's picks are experts 0..5 (logits 5.0 down to 4.5), none on the card; on the card: 10 (4.0), 20 (3.9), 30 (3.8),
    // 40 (3.7), 50 (1.0); the rest far below
    std::vector<float> lg(N, -10.0f);
    for (int i = 0; i < K; ++i) lg[(size_t) i] = 5.0f - 0.1f * (float) i;
    lg[10] = 4.0f; lg[20] = 3.9f; lg[30] = 3.8f; lg[40] = 3.7f; lg[50] = 1.0f;
    const std::vector<int> res = {10, 20, 30, 40, 50};

    const Out plain = run(lg, res, nullptr);
    for (int r = 0; r < K; ++r) CHECK(plain.idx[r] == r);

    {   // everything open: ranks 0-1 exact; rank 2 within the edge (gap 0.8 <= 1); ranks 3-5 take the next residents in score order
        const Standin c = cfg(3, 1.0f, 1e9f);
        const Out o = run(lg, res, &c);
        CHECK(o.idx[0] == 0 && o.idx[1] == 1);
        CHECK(o.idx[2] == 10 && o.idx[3] == 20 && o.idx[4] == 30 && o.idx[5] == 40);
        for (int r = 0; r < K; ++r) CHECK(std::fabs(o.w[r] - plain.w[r]) < 1e-6f);   // the weights stay the picks' own
        CHECK(o.st.offered[0] == 0 && o.st.offered[1] == 0);
        for (int r = 2; r < K; ++r) CHECK(o.st.offered[r] == 1 && o.st.taken[r] == 1);
        CHECK(o.st.used[0] == 1 && o.st.risk[0] > 0.0f);
    }
    {   // edge 0: rank 2 exact as well; budget 0: nothing swaps (every gap is > 0); offered counted, used 0
        const Standin c = cfg(3, 0.0f, 0.0f);
        const Out o = run(lg, res, &c);
        for (int r = 0; r < K; ++r) CHECK(o.idx[r] == r);
        CHECK(o.st.offered[2] == 0);
        for (int r = 3; r < K; ++r) CHECK(o.st.offered[r] == 1 && o.st.taken[r] == 0);
        CHECK(o.st.used[0] == 0 && o.st.risk[0] == 0.0f);
    }
    {   // a budget between rank 5's cost and rank 3's: rank 3 (heavier, gap 4.7 - 4.0) stays; the best resident then goes to the
        // first rank that passes; the rank after it takes the next resident
        const float g3 = 4.7f - 4.0f, g4 = 4.6f - 4.0f, g5 = 4.5f - 3.9f;
        const float c3 = plain.w[3] * g3, c4 = plain.w[4] * g4, c5 = plain.w[5] * g5;
        CHECK(c3 > c4 && c4 > c5);
        const Standin c = cfg(3, 0.0f, 0.5f * (c3 + c4));
        const Out o = run(lg, res, &c);
        CHECK(o.idx[3] == 3);
        CHECK(o.idx[4] == 10);
        CHECK(o.idx[5] == 20);
        CHECK(o.st.taken[3] == 0 && o.st.taken[4] == 1 && o.st.taken[5] == 1);
    }
    {   // a pick already on the card is never offered; no resident left to swap in: the pick stays
        std::vector<int> res2 = {3};
        const Standin c = cfg(3, 1.0f, 1e9f);
        const Out o = run(lg, res2, &c);
        CHECK(o.idx[3] == 3 && o.st.offered[3] == 0);
        CHECK(o.idx[4] == 4 && o.idx[5] == 5);   // the only resident is picked already
    }
    chunk_tests(lg, res);
    if (fails == 0) std::printf("standin_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
