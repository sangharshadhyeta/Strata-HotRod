// src/kernels/cuda/qdh_row_apply.cu - QDH phase 2, step M5 (v2): the donor row on the decode path (see the header for the sequence).
// Every launch has many blocks (the output columns of a map, the experts' rows, the picks), and every block of a row with g == 0 returns
// before any work.  The weights are fp16 (read with f32_from_f16), the sums are fp32.
#include "strata/kernels/qdh_row_apply.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

namespace strata::kernels {
namespace {

constexpr int kThreads = 128;

// The maps: out[t][o] = sum_k (in[t][k] - in_mean[k]) * W[k][o] (+ out_mean[o]).  Grid (ceil(dout / kThreads), n).  The input dimension is
// the outer loop, as the host reference.  A row with g == 0 does nothing.
__global__ void k_map(const float* in, const uint16_t* W, int din, int dout, const float* in_mean, const float* out_mean, float* out,
                      const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int o = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (o >= dout) return;
    const float* x = in + (size_t) t * din;
    float acc = 0.0f;
    for (int k = 0; k < din; ++k) {
        const float xk = x[k] - (in_mean != nullptr ? in_mean[k] : 0.0f);
        acc += xk * f32_from_f16(W[(size_t) k * dout + o]);
    }
    if (out_mean != nullptr) acc += out_mean[o];
    out[(size_t) t * dout + o] = acc;
}

// The fwd map's second input: out[t][o] += sum_k (in[t][k] - in_mean[k]) * W[k][o].  Same grid as k_map.
__global__ void k_map_add(const float* in, const uint16_t* W, int din, int dout, const float* in_mean, float* out, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int o = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (o >= dout) return;
    const float* x = in + (size_t) t * din;
    float acc = 0.0f;
    for (int k = 0; k < din; ++k) acc += (x[k] - (in_mean != nullptr ? in_mean[k] : 0.0f)) * f32_from_f16(W[(size_t) k * dout + o]);
    out[(size_t) t * dout + o] += acc;
}

// Per window row: the counters and the dump slot.  Grid n (one block per row, one thread).
__global__ void k_row_begin(const float* g, uint32_t* counters, uint32_t* dump_n, int dump_slots, int32_t* slot) {
    const int t = (int) blockIdx.x;
    if (threadIdx.x != 0) return;
    atomicAdd(counters + 1, 1u);                      // rows seen
    if (g[t] == 0.0f) {
        slot[t] = -1;
        return;
    }
    atomicAdd(counters, 1u);                          // rows applied
    if (dump_n == nullptr) {
        slot[t] = -1;
        return;
    }
    const unsigned s = atomicAdd(dump_n, 1u);
    slot[t] = s < (unsigned) dump_slots ? (int) s : -1;
}

// The donor router's scores: logits[t][e] = wr[e] . q[t].  Grid (ceil(NE / kThreads), n).
__global__ void k_logits(const float* q, const uint16_t* wr, int Q, int NE, float* logits, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int e = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (e >= NE) return;
    const float* qt = q + (size_t) t * Q;
    float acc = 0.0f;
    for (int j = 0; j < Q; ++j) acc += f32_from_f16(wr[(size_t) e * Q + j]) * qt[j];
    logits[(size_t) t * NE + e] = acc;
}

// Softmax over the NE logits and the K picks in the stable order of -p (lowest index on ties), the renormalisation, and the weights
// of the misses (experts outside the candidate set) set to 0.  Grid n, one block per row; thread 0 does the selection in shared
// memory (NE and K are small: the whole selection is a few thousand operations).
// Pool mode (min_prob, skip, hist): a row whose top pick has p < min_prob is skipped (weights 0, skip flag 1, counter 4, no pick counted);
// hist (when set) counts every pick of a row that is not skipped.  renorm 2: unit weights (w = 1 per pick), then the misses as above.
__global__ void k_topk(const float* logits, int NE, int K, int renorm, const int32_t* slot_of, int32_t* pick, float* wpick, uint32_t* counters,
                       const float* g, float min_prob, int32_t* skip, uint32_t* hist) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) return;
    extern __shared__ float sp[];   // [NE] the probabilities
    const float* lg = logits + (size_t) t * NE;
    for (int e = (int) threadIdx.x; e < NE; e += (int) blockDim.x) sp[e] = lg[e];
    __syncthreads();
    if (threadIdx.x == 0) {
        float mx = sp[0];
        for (int e = 1; e < NE; ++e) mx = sp[e] > mx ? sp[e] : mx;
        float sum = 0.0f;
        for (int e = 0; e < NE; ++e) {
            sp[e] = expf(sp[e] - mx);
            sum += sp[e];
        }
        for (int e = 0; e < NE; ++e) sp[e] /= sum;
        int32_t* pk = pick + (size_t) t * K;
        float* wp = wpick + (size_t) t * K;
        for (int k = 0; k < K; ++k) {
            int best = -1;
            for (int e = 0; e < NE; ++e) {
                bool taken = false;
                for (int j = 0; j < k; ++j) taken = taken || pk[j] == e;
                if (taken) continue;
                if (best < 0 || sp[e] > sp[best]) best = e;
            }
            pk[k] = best;
            wp[k] = sp[best];
        }
        if (skip != nullptr) skip[t] = 0;
        if (wp[0] < min_prob) {   // pool: no pick above min_prob; the row is skipped (no weights, no add)
            for (int k = 0; k < K; ++k) wp[k] = 0.0f;
            if (skip != nullptr) skip[t] = 1;
            atomicAdd(counters + 4, 1u);
            return;
        }
        if (renorm == 1) {   // the engine's router rule: divide by the picks' sum, clamped below at 2^-14
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += wp[k];
            const float d = s > 0x1p-14f ? s : 0x1p-14f;
            for (int k = 0; k < K; ++k) wp[k] /= d;
        } else if (renorm == 2) {   // pool, no scale: unit weights
            for (int k = 0; k < K; ++k) wp[k] = 1.0f;
        }
        for (int k = 0; k < K; ++k) {
            if (slot_of != nullptr && slot_of[pk[k]] < 0) {   // a miss: weight 0, counted (pool rows: the host decides misses, slot_of is null)
                wp[k] = 0.0f;
                atomicAdd(counters + 3, 1u);
            }
            atomicAdd(counters + 2, 1u);
            if (hist != nullptr) atomicAdd(hist + pk[k], 1u);
        }
    }
}

// share_conf: the donor runs only when needed, the host always keeps at least one expert.  The donor's i-th pick comes in when it is surer
// than the donor's rank i usually is by more than the host rank it is measured against is surer than usual (usual = the running mean of
// that rank's weight): the host's weakest rank for the first pick, after that the strongest rank the step displaces.  The steps stop at the
// first loss; with the detector's flag every pick comes in.  The donor's ratio is scaled by sqrt of the row's map_score.  From 8 host + 0 donor to 1 host + all the donor's picks.  The row's share: for
// the first pick, a 9th pick weighted like the 8th (w8 / (1 + w8)); otherwise the host weight displaced.  Grid n, one thread.
__global__ void k_share(const float* host_w, int KH, int K, float* wpick, const float* g, float* share, float* usual, int32_t* nbuf,
                        const int32_t* force, int32_t* crank, float* cweight, float map_score, int min_donor) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) { nbuf[t] = -1; share[t] = 0.0f; return; }
    float q[16];
    float sq = 0.0f;
    for (int j = 0; j < KH; ++j) {   // insertion sort, descending
        const float v = host_w[(size_t) t * KH + j];
        sq += v;
        int i = j;
        while (i > 0 && q[i - 1] < v) { q[i] = q[i - 1]; --i; }
        q[i] = v;
    }
    const float inv = sq > 0.0f ? 1.0f / sq : 0.0f;
    for (int j = 0; j < KH; ++j) q[j] *= inv;
    float* d = wpick + (size_t) t * K;
    const int top = K < KH ? K : KH;
    const float cnt = usual[32];
    // the host picks kept when the donor has n: KH at n = 1, 1 at n = top, rounded evenly between
    auto kept = [&](int n) { return n <= 1 || top <= 1 ? KH : KH - ((n - 1) * (KH - 1) * 2 + (top - 1)) / (2 * (top - 1)); };
    int m = min_donor < top ? min_donor : top;
    if (*force != 0) {
        m = top;
    } else if (cnt > 0.0f) {
        for (int i = m; i < top; ++i) {
            const int j = i == 0 ? KH - 1 : kept(i + 1);   // the first pick: against the host's weakest; then the strongest rank it displaces
            if (j >= KH || usual[16 + i] <= 0.0f || usual[j] <= 0.0f) break;
            if (!(map_score * (d[i] * cnt / usual[16 + i]) > q[j] * cnt / usual[j])) break;
            ++m;
        }
    }
    float take = 0.0f, won = 0.0f;
    for (int j = m > 0 ? kept(m) : KH; j < KH; ++j) take += q[j];
    if (m == 1) take = q[KH - 1] / (1.0f + q[KH - 1]);
    for (int i = 0; i < m; ++i) won += d[i];
    for (int j = 0; j < KH; ++j) atomicAdd(usual + j, q[j]);
    for (int i = 0; i < K; ++i) atomicAdd(usual + 16 + i, d[i]);
    atomicAdd(usual + 32, 1.0f);
    for (int i = 0; i < K; ++i) d[i] = (i < m && won > 0.0f) ? d[i] / won : 0.0f;
    nbuf[t] = m;
    share[t] = take;
    // the combined list: the host picks kept (scaled to 1 - take) and the donor picks that won (take x their normalised
    // weight).  A donor pick's rank is the number of experts in that list that weigh more (a tie: the host, then the earlier).
    float skept = 0.0f;
    const int nk = m > 0 ? kept(m) : KH;
    for (int j = 0; j < nk; ++j) skept += q[j];
    const float hs = skept > 0.0f ? (1.0f - take) / skept : 0.0f;
    for (int i = 0; i < K; ++i) {
        const float cw = take * d[i];
        int r = 0;
        for (int j = 0; j < nk; ++j) r += q[j] * hs >= cw ? 1 : 0;
        for (int i2 = 0; i2 < m; ++i2) r += (d[i2] > d[i] || (d[i2] == d[i] && i2 < i)) ? 1 : 0;
        crank[(size_t) t * K + i] = r;
        cweight[(size_t) t * K + i] = cw;
    }
}

// share_conf: the window's rows into the trace counters, in token order.  One block, one thread.
__global__ void k_share_trace(const int32_t* nbuf, const float* share, int n, uint32_t* tr, const int32_t* force) {
    for (int t = 0; t < n; ++t) {
        const int m = nbuf[t];
        if (m < 0) continue;
        tr[m > 8 ? 8 : m] += 1u;
        if (tr[12] != 0u) {
            const int last = (int) tr[12] - 1;
            tr[m > last ? 9 : (m < last ? 10 : 11)] += 1u;
        }
        tr[12] = (uint32_t) m + 1u;
        if (*force != 0) tr[13] += 1u;
        tr[14] += (uint32_t) (share[t] * 10000.0f + 0.5f);
    }
}

// h[t][k][f] = silu(gate_c q) * (up_c q) for pick k of row t (c = the pick's candidate slot; a miss or a zero weight returns).
// Grid (ceil(F / kThreads), K, n); q of the row in shared memory.
__global__ void k_gu(const float* q, int Q, int F, int K, const uint16_t* gate, const uint16_t* up, const int32_t* slot_of, const int32_t* pick,
                     const float* wpick, float* h, const float* g) {
    const int t = (int) blockIdx.z, k = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int e = pick[(size_t) t * K + k];
    const int c = slot_of[e];
    if (c < 0 || wpick[(size_t) t * K + k] == 0.0f) return;
    extern __shared__ float qs[];   // [Q]
    const float* qt = q + (size_t) t * Q;
    for (int j = (int) threadIdx.x; j < Q; j += kThreads) qs[j] = qt[j];
    __syncthreads();
    const int f = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (f >= F) return;
    const uint16_t* gr = gate + ((size_t) c * F + f) * Q;
    const uint16_t* ur = up + ((size_t) c * F + f) * Q;
    float s = 0.0f, u = 0.0f;
    for (int j = 0; j < Q; ++j) {
        s += qs[j] * f32_from_f16(gr[j]);
        u += qs[j] * f32_from_f16(ur[j]);
    }
    h[((size_t) t * K + k) * F + f] = s / (1.0f + expf(-s)) * u;
}

// ye[t][j] = sum_k w_k * (down_c . h[t][k]) over the picks with a candidate slot and a nonzero weight.  Grid (ceil(Q / kThreads), n).
__global__ void k_down(const float* h, int Q, int F, int K, const uint16_t* down, const int32_t* slot_of, const int32_t* pick, const float* wpick,
                       float* ye, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int j = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (j >= Q) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        const int c = slot_of[pick[(size_t) t * K + k]];
        const float w = wpick[(size_t) t * K + k];
        if (c < 0 || w == 0.0f) continue;
        const uint16_t* dr = down + ((size_t) c * Q + j) * F;
        const float* hk = h + ((size_t) t * K + k) * F;
        float d = 0.0f;
        for (int f = 0; f < F; ++f) d += f32_from_f16(dr[f]) * hk[f];
        acc += w * d;
    }
    ye[(size_t) t * Q + j] = acc;
}

// bo[t][i] += g[t] * (y[t][i] - routed[t][i]); with the dump: the row's x, routed, y, picks and weights.  Grid (ceil(H / kThreads), n).
__global__ void k_add(const float* x, const float* routed, const float* yb, int H, int K, float* bo, const float* g, const int32_t* slot,
                      const int32_t* pick, const float* wpick, float* dump_x, float* dump_r, float* dump_y, int32_t* dump_pick, float* dump_w,
                      const int32_t* skip, const float* share) {
    const int t = (int) blockIdx.y;
    const float gt = (share != nullptr && g[t] != 0.0f) ? share[t] : g[t];
    if (gt == 0.0f) return;
    const int i = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    const int s = slot[t];
    if (s >= 0 && blockIdx.x == 0 && (int) threadIdx.x < K) {   // the row's picks and weights, once per row
        dump_pick[(size_t) s * K + threadIdx.x] = pick[(size_t) t * K + threadIdx.x];
        dump_w[(size_t) s * K + threadIdx.x] = wpick[(size_t) t * K + threadIdx.x];
    }
    if (i >= H) return;
    const size_t at = (size_t) t * H + i;
    const float y = yb[at];
    if (s >= 0) {
        const size_t so = (size_t) s * H + i;
        dump_x[so] = x[at];
        dump_r[so] = routed[at];
        dump_y[so] = y;
    }
    if (skip == nullptr || skip[t] == 0) bo[at] += gt * (y - routed[at]);   // a pool row skipped by min_prob adds nothing
}

// The shuffled control: yb[t] goes into the ring and comes out `lag` tokens later, in the same place.  Before the ring is
// full the row gets the host's own routed output (adds nothing).  Grid (ceil(H / kThreads), n); n <= lag.
__global__ void k_lag(float* yb, const float* routed, int H, float* ring, const int32_t* at, int lag) {
    const int t = (int) blockIdx.y;
    const int i = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (i >= H) return;
    const int L = 2 * lag, c = *at + t;
    const size_t o = (size_t) t * H + i;
    const float now = yb[o];
    yb[o] = c >= lag ? ring[(size_t) ((c - lag) % L) * H + i] : routed[o];
    ring[(size_t) (c % L) * H + i] = now;
}
__global__ void k_lag_step(int32_t* at, int n) { *at += n; }

inline void launch_map(const QdhMapDev& m, const float* in, float* out, const float* g, int n, void* stream) {
    const dim3 grid((unsigned) ((m.dout + kThreads - 1) / kThreads), (unsigned) n);
    // a dense map has W; a low-rank one is applied by the caller as two launches (U, then V)
    k_map<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(in, m.W, m.din, m.dout, m.in_mean, m.out_mean, out, g);
}

}  // namespace

static void launch_single_pass(const QdhRowArgs& a, void* stream);   // defined below (baby step 37)

// The supported map's input (baby step 27): the host's state and the donor's own state (in PCA coordinates) side by side:
// out[t][o] = sum_k (concat(x[t], dpc[t])[k] - in_mean[k]) * W[k][o] (+ out_mean[o]).  Grid as k_map.
__global__ void k_smap(const float* x, const float* dpc, int H, int pca_d, const uint16_t* W, int dout, const float* in_mean,
                       const float* out_mean, float* out, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int o = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (o >= dout) return;
    const float* xr = x + (size_t) t * H;
    const float* dr = dpc + (size_t) t * pca_d;
    const int din = H + pca_d;
    float acc = 0.0f;
    for (int k = 0; k < din; ++k) {
        const float xk = (k < H ? xr[k] : dr[k - H]) - (in_mean != nullptr ? in_mean[k] : 0.0f);
        acc += xk * f32_from_f16(W[(size_t) k * dout + o]);
    }
    if (out_mean != nullptr) acc += out_mean[o];
    out[(size_t) t * dout + o] = acc;
}

void qdh_row_apply(const QdhRowArgs& a, void* stream) {
    if (a.x == nullptr || a.bo == nullptr || a.routed == nullptr || a.g == nullptr || a.counters == nullptr || a.q == nullptr ||
        a.h == nullptr || a.ye == nullptr || a.yb == nullptr || a.pick == nullptr || a.wpick == nullptr || a.slot == nullptr ||
        a.gate == nullptr || a.up == nullptr || a.down == nullptr || a.slot_of == nullptr)
        return;
    if (a.n <= 0 || a.H <= 0 || a.Q <= 0 || a.F <= 0 || a.K <= 0 || a.NE <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n = a.n;
    k_row_begin<<<(unsigned) n, 1, 0, st>>>(a.g, a.counters, a.dump_n, a.dump_slots, a.slot);
    // map fwd: the supported map (the donor's state joins the input), dense, or U then V through the rank
    if (a.pca_d > 0) {
        k_smap<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.x, a.dpc, a.H, a.pca_d, a.fwd.W,
                                                                                                       a.Q, a.fwd.in_mean, a.fwd.out_mean, a.q, a.g);
    } else if (a.fwd.rank == 0) {
        launch_map(a.fwd, a.x, a.q, a.g, n, stream);
    } else {
        QdhMapDev u = a.fwd;
        u.W = a.fwd.U;
        u.dout = a.fwd.rank;
        u.out_mean = nullptr;
        launch_map(u, a.x, a.lr, a.g, n, stream);
        QdhMapDev v = a.fwd;
        v.W = a.fwd.V;
        v.din = a.fwd.rank;
        v.in_mean = nullptr;
        launch_map(v, a.lr, a.q, a.g, n, stream);
    }
    if (a.fwd_eng.W != nullptr && a.eng != nullptr)
        k_map_add<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.eng, a.fwd_eng.W, a.fwd_eng.din, a.Q,
                                                                                                       nullptr, a.q, a.g);
    if (a.fwd_ple.W != nullptr && a.ple != nullptr && a.qring == nullptr)   // single pass: k_ple adds it
        k_map_add<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.ple, a.fwd_ple.W, a.fwd_ple.din, a.Q,
                                                                                                       a.fwd_ple.in_mean, a.q, a.g);
    launch_single_pass(a, stream);
    if (a.router != nullptr) {   // router mode: the donor's router on q, then the picks
        if (a.logits == nullptr) return;
        k_logits<<<dim3((unsigned) ((a.NE + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.q, a.router, a.Q, a.NE, a.logits, a.g);
        k_topk<<<(unsigned) n, 128, (size_t) a.NE * sizeof(float), st>>>(a.logits, a.NE, a.K, a.renorm, a.slot_of, a.pick, a.wpick,
                                                                                    a.counters, a.g, a.min_prob, a.skip, a.hist);
    }
    k_gu<<<dim3((unsigned) ((a.F + kThreads - 1) / kThreads), (unsigned) a.K, (unsigned) n), kThreads, (size_t) a.Q * sizeof(float), st>>>(
        a.q, a.Q, a.F, a.K, a.gate, a.up, a.slot_of, a.pick, a.wpick, a.h, a.g);
    k_down<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.h, a.Q, a.F, a.K, a.down, a.slot_of, a.pick,
                                                                                                 a.wpick, a.ye, a.g);
    // map bwd: y = (ye - bwd_in) @ bwd_W + bwd_out (low rank: U then V)
    if (a.bwd.rank == 0) {
        launch_map(a.bwd, a.ye, a.yb, a.g, n, stream);
    } else {
        QdhMapDev u = a.bwd;
        u.W = a.bwd.U;
        u.dout = a.bwd.rank;
        u.out_mean = nullptr;
        launch_map(u, a.ye, a.lr, a.g, n, stream);
        QdhMapDev v = a.bwd;
        v.W = a.bwd.V;
        v.din = a.bwd.rank;
        v.in_mean = nullptr;
        launch_map(v, a.lr, a.yb, a.g, n, stream);
    }
    if (a.ring != nullptr && a.ring_at != nullptr && a.lag >= n) {
        k_lag<<<dim3((unsigned) ((a.H + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.yb, a.routed, a.H, a.ring, a.ring_at, a.lag);
        k_lag_step<<<1, 1, 0, st>>>(a.ring_at, n);
    }
    k_add<<<dim3((unsigned) ((a.H + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.x, a.routed, a.yb, a.H, a.K, a.bo, a.g,
                                                                                               a.slot, a.pick, a.wpick, a.dump_x, a.dump_r,
                                                                                               a.dump_y, a.dump_pick, a.dump_w, a.skip, a.share);
}

// ---- baby step 37's single pass: the table input to q, and the donor's attention over the translated past ----------------
//
// The row's q after the fwd map is the donor's PRE-attention stream (the step-33 maps' target).  The table input is added
// (k_ple), then the donor's attention for donor_layer runs over the translated past: a 256-deep ring of the translated states
// and of the roped kv rows, indexed by absolute position (the window's rows write their own before reading).  The attention's
// output is added to q BEFORE the router, so the router sees X_pre + attn(X_pre) - the attention counted once (step 33's win;
// step 35's double count was the old post-attention maps' fault).  The geometry is the donor's layer-15 block (step35_check.py):
// rmsnorm -> q_a -> q_a_norm -> q_b -> rope (the last 64 dims of each 512-head, interleaved, base 1e4) -> kv -> kv_a_norm ->
// rope -> the 128-slot window attention with the learned per-head sink (the sink adds to the softmax denominator, no value),
// the output's rope rotated back, the grouped wo_a (8 groups of 512 rows of the [4096][8192] tensor, reshaped (1024, 4096))
// and wo_b.  fp16 weights, fp32 sums, as the rest of the file.

__device__ float qdh_block_sum(float v, float* red, int tid) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float r = 0.0f;   // every thread adds the warps' sums itself: all of the block gets the block's sum
    for (int w = 0; w < ((int) blockDim.x + 31) / 32; ++w) r += red[w];
    return r;
}

// q[t][o] += (ple[t] - ple_mean) @ pleW.  Grid (ceil(Q / kThreads), n).
__global__ void k_ple(float* q, const float* ple, const uint16_t* pleW, int Ple, int Q, const float* ple_mean, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int o = (int) blockIdx.x * kThreads + (int) threadIdx.x;
    if (o >= Q) return;
    const float* p = ple + (size_t) t * Ple;
    float acc = 0.0f;
    for (int k = 0; k < Ple; ++k) acc += (p[k] - ple_mean[k]) * f32_from_f16(pleW[(size_t) k * Q + o]);
    q[(size_t) t * Q + o] += acc;
}

// Per row (one block, 256 threads): xn = rmsnorm(q, attn_norm); u = xn @ q_a; un = rmsnorm(u, q_a_norm); qq = un @ q_b with the
// rope on the last 64 dims of each 512-head at the row's absolute position, into the translated-state ring; kk = rmsnorm(xn @ kv,
// kv_a_norm) with the same rope, into the kv ring.  Shared: xn [Q], u [1280], the reduction.
__global__ void k_attn_pre(const float* q, int Q, uint16_t* qring, uint16_t* kring, int64_t pos0, const uint16_t* q_a, const uint16_t* q_b,
                           const uint16_t* kvw, const float* attn_norm, const float* q_a_norm, const float* kv_a_norm, const float* freqs,
                           const float* g) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    extern __shared__ float sm[];
    float* xn = sm;            // [Q]
    float* u = sm + Q;         // [1280]
    float* red = u + 1280;     // [8]
    float* kk = red + 8;       // [512]
    const float* qt = q + (size_t) t * Q;
    float ss = 0.0f;
    for (int i = tid; i < Q; i += nt) ss += qt[i] * qt[i];
    const float inv = rsqrtf(qdh_block_sum(ss, red, tid) / Q + 1e-6f);
    for (int i = tid; i < Q; i += nt) xn[i] = qt[i] * inv * attn_norm[i];
    __syncthreads();
    for (int o = tid; o < 1280; o += nt) {
        float acc = 0.0f;
        for (int i = 0; i < Q; ++i) acc += xn[i] * f32_from_f16(q_a[(size_t) i * 1280 + o]);
        u[o] = acc;
    }
    __syncthreads();
    ss = 0.0f;
    for (int i = tid; i < 1280; i += nt) ss += u[i] * u[i];
    const float inv2 = rsqrtf(qdh_block_sum(ss, red, tid) / 1280.0f + 1e-6f);
    for (int i = tid; i < 1280; i += nt) u[i] = u[i] * inv2 * q_a_norm[i];
    __syncthreads();
    const int64_t p = pos0 + t;
    uint16_t* qr = qring + (size_t) (p & 255) * 32768;
    uint16_t* kr = kring + (size_t) (p & 255) * 512;
    for (int o = tid; o < 32768; o += nt) {
        const int w = o & 511;
        if (w < 448) {
            float acc = 0.0f;
            for (int i = 0; i < 1280; ++i) acc += u[i] * f32_from_f16(q_b[(size_t) i * 32768 + o]);
            qr[o] = f16_from_f32(acc);
        } else if ((w & 1) == 0) {
            const int k = (w - 448) >> 1;
            const float fr = freqs[k];
            const float ang = (float) p * fr;
            const float c = cosf(ang), s = sinf(ang);
            float aa = 0.0f, ab = 0.0f;
            for (int i = 0; i < 1280; ++i) {
                const float ui = u[i];
                aa += ui * f32_from_f16(q_b[(size_t) i * 32768 + o]);
                ab += ui * f32_from_f16(q_b[(size_t) i * 32768 + o + 1]);
            }
            qr[o] = f16_from_f32(aa * c - ab * s);
            qr[o + 1] = f16_from_f32(ab * c + aa * s);
        }
    }
    for (int o = tid; o < 512; o += nt) {
        const int w = o & 511;
        if (w < 448) {
            float acc = 0.0f;
            for (int i = 0; i < Q; ++i) acc += xn[i] * f32_from_f16(kvw[(size_t) i * 512 + o]);
            kk[o] = acc;
        } else if ((w & 1) == 0) {
            const int k = (w - 448) >> 1;
            const float fr = freqs[k];
            const float ang = (float) p * fr;
            const float c = cosf(ang), s = sinf(ang);
            float aa = 0.0f, ab = 0.0f;
            for (int i = 0; i < Q; ++i) {
                const float xi = xn[i];
                aa += xi * f32_from_f16(kvw[(size_t) i * 512 + o]);
                ab += xi * f32_from_f16(kvw[(size_t) i * 512 + o + 1]);
            }
            kk[o] = aa; kk[o + 1] = ab;
        }
    }
    // the kv row's norm (the harness applies kv_a_norm to the raw kv projection), then the rope on the last 64 dims
    __syncthreads();
    ss = 0.0f;
    for (int i = tid; i < 512; i += nt) ss += kk[i] * kk[i];
    const float invk = rsqrtf(qdh_block_sum(ss, red, tid) / 512.0f + 1e-6f);
    for (int o = tid; o < 512; o += nt) {
        const int w = o & 511;
        if (w < 448) {
            kr[o] = f16_from_f32(kk[o] * invk * kv_a_norm[o]);
        } else if ((w & 1) == 0) {
            const int k = (w - 448) >> 1;
            const float fr = freqs[k];
            const float ang = (float) p * fr;
            const float c = cosf(ang), s = sinf(ang);
            const float a = kk[o] * invk * kv_a_norm[o], b = kk[o + 1] * invk * kv_a_norm[o + 1];
            kr[o] = f16_from_f32(a * c - b * s);
            kr[o + 1] = f16_from_f32(b * c + a * s);
        }
    }
}

// Per row: the donor's attention over the translated past.  The row's own translated state is in the ring (k_attn_pre wrote
// it); the window is the 128 positions ending at the row's.  The scores are masked where the position is before the stream's
// start; the sink adds exp(sinks[h] - max) to the denominator with no value.  The output's rope is rotated back and the result
// goes to the scratch (fp16, [n][32768]).  One block per row, 256 threads; shared: the row's state [5120].
__global__ void k_attn_win(const uint16_t* qring, const uint16_t* kring, const float* sinks, const float* freqs, float* attn_o, int64_t pos0,
                           const float* g) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    const int64_t p = pos0 + t;
    const uint16_t* qr = qring + (size_t) (p & 255) * 32768;
    const float scale = 1.0f / sqrtf(512.0f);
    float* o = attn_o + (size_t) t * 32768;
    for (int h = tid; h < 64; h += nt) {
        const uint16_t* qh = qr + h * 512;
        float sc[128];
        float mx = -1e30f;
        for (int j = 0; j < 128; ++j) {
            const int64_t pj = p - 127 + j;
            if (pj < 0) { sc[j] = -1e30f; continue; }
            const uint16_t* kj = kring + (size_t) (pj & 255) * 512;
            float d = 0.0f;
            for (int d2 = 0; d2 < 512; ++d2) d += f32_from_f16(qh[d2]) * f32_from_f16(kj[d2]);
            sc[j] = d * scale;
            if (sc[j] > mx) mx = sc[j];
        }
        float den = expf(sinks[h] - mx);
        for (int j = 0; j < 128; ++j) { sc[j] = expf(sc[j] - mx); den += sc[j]; }
        for (int d2 = 0; d2 < 512; ++d2) {
            float acc = 0.0f;
            for (int j = 0; j < 128; ++j) {
                const int64_t pj = p - 127 + j;
                if (pj < 0) continue;
                acc += sc[j] * f32_from_f16(kring[(size_t) (pj & 255) * 512 + d2]);
            }
            o[h * 512 + d2] = acc / den;
        }
        // the rope rotated back on the last 64 dims of the head
        for (int k = 0; k < 32; ++k) {   // this thread owns head h: all of its pairs
            const int w = 448 + 2 * k;
            const float a = o[h * 512 + w], b = o[h * 512 + w + 1];
            const float ang = (float) p * freqs[k];
            const float c = cosf(ang), s = sinf(ang);
            o[h * 512 + w] = a * c + b * s;
            o[h * 512 + w + 1] = b * c - a * s;
        }
    }
}

// Per row: the grouped wo_a and the wo_b, added to q.  Shared: oa [8192].
__global__ void k_attn_wo(const float* attn_o, float* q, int Q, const uint16_t* wo_a, const uint16_t* wo_b, const float* g) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) return;
    const int tid = (int) threadIdx.x, nt = (int) blockDim.x;
    extern __shared__ float oa[];   // [8192]
    const float* o = attn_o + (size_t) t * 32768;
    for (int i = tid; i < 8192; i += nt) {
        const int gi = i >> 10, c = i & 1023;
        float acc = 0.0f;
        for (int d = 0; d < 4096; ++d) {
            const int flat = c * 4096 + d;
            acc += o[gi * 4096 + d] * f32_from_f16(wo_a[(size_t) (gi * 512 + (flat >> 13)) * 8192 + (flat & 8191)]);
        }
        oa[i] = acc;
    }
    __syncthreads();
    for (int oo = tid; oo < Q; oo += nt) {
        float acc = 0.0f;
        for (int i = 0; i < 8192; ++i) acc += oa[i] * f32_from_f16(wo_b[(size_t) i * Q + oo]);
        q[(size_t) t * Q + oo] += acc;
    }
}

// The single pass's device stages, between the fwd map and the router (qdh_row_pre) or the experts (qdh_row_apply).
static void launch_single_pass(const QdhRowArgs& a, void* stream) {
    if (a.pleW == nullptr || a.qring == nullptr || a.kring == nullptr || a.attn_o == nullptr || a.attn.q_a == nullptr)
        return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n = a.n;
    k_ple<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.q, a.ple, a.pleW, 2048, a.Q,
                                                                                                 a.ple_mean, a.g);
    // 128 rows at a time: the 256-slot ring holds a chunk's rows and the 127 positions before the first of them
    for (int c0 = 0; c0 < n; c0 += 128) {
        const int nc = n - c0 < 128 ? n - c0 : 128;
        const int64_t pos0 = a.pos0 + c0;
        k_attn_pre<<<(unsigned) nc, 256, ((size_t) a.Q + 1280 + 8 + 512) * sizeof(float), st>>>(
            a.q + (size_t) c0 * a.Q, a.Q, const_cast<uint16_t*>(a.qring), const_cast<uint16_t*>(a.kring), pos0, a.attn.q_a, a.attn.q_b,
            a.attn.kv, a.attn.attn_norm, a.attn.q_a_norm, a.attn.kv_a_norm, a.freqs, a.g + c0);
        k_attn_win<<<(unsigned) nc, 256, 0, st>>>(a.qring, a.kring, a.attn.sinks, a.freqs, a.attn_o,
                                                                     pos0, a.g + c0);
        k_attn_wo<<<(unsigned) nc, 256, 8192 * sizeof(float), st>>>(a.attn_o, a.q + (size_t) c0 * a.Q, a.Q,
                                                                    a.attn.wo_a, a.attn.wo_b, a.g + c0);
    }
}

// ---- pool rows (v3): the device part before and after the host's expert compute (see the header) ----------------------------------

void qdh_row_pre(const QdhRowArgs& a, void* stream) {
    if (a.x == nullptr || a.g == nullptr || a.counters == nullptr || a.q == nullptr || a.router == nullptr || a.logits == nullptr ||
        a.pick == nullptr || a.wpick == nullptr || a.slot == nullptr)
        return;
    if (a.n <= 0 || a.H <= 0 || a.Q <= 0 || a.K <= 0 || a.NE <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n = a.n;
    k_row_begin<<<(unsigned) n, 1, 0, st>>>(a.g, a.counters, a.dump_n, a.dump_slots, a.slot);
    if (a.pca_d > 0) {
        k_smap<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.x, a.dpc, a.H, a.pca_d, a.fwd.W,
                                                                                                       a.Q, a.fwd.in_mean, a.fwd.out_mean, a.q, a.g);
    } else if (a.fwd.rank == 0) {
        launch_map(a.fwd, a.x, a.q, a.g, n, stream);
    } else {
        QdhMapDev u = a.fwd;
        u.W = a.fwd.U;
        u.dout = a.fwd.rank;
        u.out_mean = nullptr;
        launch_map(u, a.x, a.lr, a.g, n, stream);
        QdhMapDev v = a.fwd;
        v.W = a.fwd.V;
        v.din = a.fwd.rank;
        v.in_mean = nullptr;
        launch_map(v, a.lr, a.q, a.g, n, stream);
    }
    if (a.fwd_eng.W != nullptr && a.eng != nullptr)
        k_map_add<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.eng, a.fwd_eng.W, a.fwd_eng.din, a.Q,
                                                                                                       nullptr, a.q, a.g);
    if (a.fwd_ple.W != nullptr && a.ple != nullptr && a.qring == nullptr)   // single pass: k_ple adds it
        k_map_add<<<dim3((unsigned) ((a.Q + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.ple, a.fwd_ple.W, a.fwd_ple.din, a.Q,
                                                                                                       a.fwd_ple.in_mean, a.q, a.g);
    launch_single_pass(a, stream);
    k_logits<<<dim3((unsigned) ((a.NE + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.q, a.router, a.Q, a.NE, a.logits, a.g);
    k_topk<<<(unsigned) n, 128, (size_t) a.NE * sizeof(float), st>>>(a.logits, a.NE, a.K, a.renorm, a.slot_of, a.pick, a.wpick, a.counters,
                                                                    a.g, a.min_prob, a.skip, a.hist);
    if (a.share != nullptr && a.host_w != nullptr && a.KH > 0 && a.KH <= 16 && a.K <= 16) {
        k_share<<<(unsigned) n, 1, 0, st>>>(a.host_w, a.KH, a.K, a.wpick, a.g, a.share, a.usual, a.nbuf, a.force, a.crank, a.cweight, a.map_score, a.min_donor);
        k_share_trace<<<1, 1, 0, st>>>(a.nbuf, a.share, n, a.trace, a.force);
    }
}

void qdh_row_post(const QdhRowArgs& a, void* stream) {
    if (a.x == nullptr || a.bo == nullptr || a.routed == nullptr || a.g == nullptr || a.ye == nullptr || a.yb == nullptr || a.slot == nullptr ||
        a.pick == nullptr || a.wpick == nullptr)
        return;
    if (a.n <= 0 || a.H <= 0 || a.Q <= 0 || a.K <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n = a.n;
    if (a.bwd.rank == 0) {
        launch_map(a.bwd, a.ye, a.yb, a.g, n, stream);
    } else {
        QdhMapDev u = a.bwd;
        u.W = a.bwd.U;
        u.dout = a.bwd.rank;
        u.out_mean = nullptr;
        launch_map(u, a.ye, a.lr, a.g, n, stream);
        QdhMapDev v = a.bwd;
        v.W = a.bwd.V;
        v.din = a.bwd.rank;
        v.in_mean = nullptr;
        launch_map(v, a.lr, a.yb, a.g, n, stream);
    }
    if (a.ring != nullptr && a.ring_at != nullptr && a.lag >= n) {
        k_lag<<<dim3((unsigned) ((a.H + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.yb, a.routed, a.H, a.ring, a.ring_at, a.lag);
        k_lag_step<<<1, 1, 0, st>>>(a.ring_at, n);
    }
    k_add<<<dim3((unsigned) ((a.H + kThreads - 1) / kThreads), (unsigned) n), kThreads, 0, st>>>(a.x, a.routed, a.yb, a.H, a.K, a.bo, a.g,
                                                                                               a.slot, a.pick, a.wpick, a.dump_x, a.dump_r,
                                                                                               a.dump_y, a.dump_pick, a.dump_w, a.skip, a.share);
}

}  // namespace strata::kernels
