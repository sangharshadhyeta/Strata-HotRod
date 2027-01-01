// src/kernels/cuda/qdh_row_apply.cu - QDH phase 2, step M5 (v2): the donor row on the decode path (see the header for the sequence).
// Every launch has many blocks (the output columns of a map, the experts' rows, the picks), and every block of a row with g == 0 returns
// before any work.  The weights are fp16 (read with f32_from_f16), the sums are fp32.
#include "strata/kernels/qdh_row_apply.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cuda_fp16.h>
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

// share_conf: which experts of each model take part, per token.
// Normal: the host runs all its KH experts; the donor adds 0 .. top on top of them.  The donor's i-th pick comes in when it is surer than
// the donor's rank i usually is by more than the host rank it is measured against is surer than usual (usual = the running mean of that
// rank's weight): the host's weakest rank for the first pick, then stronger ones.  The steps stop at the first loss.  The donor's ratio is
// scaled by sqrt of the row's map_score.  The donor weighs as much as the host's m weakest experts together, beside the whole host mix.
// Hand-off (the detector's flag): the reverse.  The donor runs all `top` picks; the host adds 0 .. KH of its own, strongest first, by the
// same comparison turned round (first against the donor's weakest), and weighs as much as the donor's matching weakest picks together.
// The host picks left out get weight 0 in host_w BEFORE the host computes them; the kept ones are scaled to the row's old weight sum.
// Grid n, one thread.
__global__ void k_share(float* host_w, int KH, int K, float* wpick, const float* g, float* share, float* usual, int32_t* nbuf,
                        const int32_t* force, int32_t* crank, float* cweight, float map_score, int min_donor, uint32_t* tr, int loop_only) {
    const int t = (int) blockIdx.x;
    if (g[t] == 0.0f) { nbuf[t] = -1; share[t] = 0.0f; return; }
    float q[16];
    int ord[16];   // q[r] is the host's pick ord[r]
    float sq = 0.0f;
    for (int j = 0; j < KH; ++j) {   // insertion sort, descending
        const float v = host_w[(size_t) t * KH + j];
        sq += v;
        int i = j;
        while (i > 0 && q[i - 1] < v) { q[i] = q[i - 1]; ord[i] = ord[i - 1]; --i; }
        q[i] = v;
        ord[i] = j;
    }
    const float inv = sq > 0.0f ? 1.0f / sq : 0.0f;
    for (int j = 0; j < KH; ++j) q[j] *= inv;
    float* d = wpick + (size_t) t * K;
    const int top = K < KH ? K : KH;
    const float cnt = usual[32];
    // the host rank the donor's n-th pick is measured against: the weakest for n = 1, the strongest for n = top, rounded evenly between
    auto bar = [&](int n) { return n <= 1 || top <= 1 ? KH : KH - ((n - 1) * (KH - 1) * 2 + (top - 1)) / (2 * (top - 1)); };
    int m = min_donor < top ? min_donor : top;
    int hk = KH;   // the host experts that run
    float take = 0.0f, won = 0.0f;
    if (*force != 0) {   // hand-off: the donor is the main model
        m = top;
        if (cnt > 0.0f) {
            for (hk = 0; hk < KH; ++hk) {
                const int i = KH <= 1 ? top - 1 : top - 1 - (hk * (top - 1) * 2 + (KH - 1)) / (2 * (KH - 1));
                if (usual[hk] <= 0.0f || usual[16 + i] <= 0.0f) break;
                if (!(q[hk] * cnt / usual[hk] > map_score * (d[i] * cnt / usual[16 + i]))) break;
            }
        }
        float dsum = 0.0f, u = 0.0f;
        for (int i = 0; i < top; ++i) dsum += d[i];
        const int nd = (hk * top * 2 + KH) / (2 * KH);   // 0 .. top for hk = 0 .. KH
        for (int i = top - nd; i < top; ++i) u += dsum > 0.0f ? d[i] / dsum : 0.0f;
        take = 1.0f / (1.0f + u);
    } else if (loop_only != 0) {   // the donor sits out until the detector fires
        m = 0;
    } else if (cnt > 0.0f) {
        for (int i = m; i < top; ++i) {
            const int j = i == 0 ? KH - 1 : bar(i + 1);
            if (j >= KH || usual[16 + i] <= 0.0f || usual[j] <= 0.0f) break;
            if (!(map_score * (d[i] * cnt / usual[16 + i]) > q[j] * cnt / usual[j])) break;
            ++m;
        }
    }
    if (*force == 0) {
        float weak = 0.0f;
        for (int j = KH - m; j < KH; ++j) weak += q[j];
        take = weak / (1.0f + weak);
    }
    for (int i = 0; i < m; ++i) won += d[i];
    for (int j = 0; j < KH; ++j) atomicAdd(usual + j, q[j]);
    for (int i = 0; i < K; ++i) atomicAdd(usual + 16 + i, d[i]);
    atomicAdd(usual + 32, 1.0f);
    for (int i = 0; i < K; ++i) d[i] = (i < m && won > 0.0f) ? d[i] / won : 0.0f;
    nbuf[t] = m;
    share[t] = take;
    if (tr != nullptr) atomicAdd(tr + 15, (uint32_t) hk);
    if (hk < KH && host_w != nullptr) {   // hand-off: the host picks left out are not run; the kept ones keep the row's weight sum
        float kw = 0.0f;
        for (int r = 0; r < hk; ++r) kw += q[r];
        for (int r = 0; r < KH; ++r)
            host_w[(size_t) t * KH + ord[r]] = r < hk && kw > 0.0f ? host_w[(size_t) t * KH + ord[r]] / kw : 0.0f;
    }
    // the combined list: the host picks kept (scaled to 1 - take) and the donor picks that won (take x their normalised
    // weight).  A donor pick's rank is the number of experts in that list that weigh more (a tie: the host, then the earlier).
    float skept = 0.0f;
    const int nk = hk;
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

// q[t][o] += (ple[t] - ple_mean) @ pleW.  Grid (ceil(Q / 256), n), each thread two adjacent outputs (a half2 of the
// weight row per k: step 41's dequant-once read, the fp16 weights converted in pairs).
__global__ void k_ple(float* q, const float* ple, const uint16_t* pleW, int Ple, int Q, const float* ple_mean, const float* g) {
    const int t = (int) blockIdx.y;
    if (g[t] == 0.0f) return;
    const int o = (int) blockIdx.x * (2 * kThreads) + (int) threadIdx.x * 2;
    if (o >= Q) return;
    const float* p = ple + (size_t) t * Ple;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = 0; k < Ple; ++k) {
        const float pm = p[k] - ple_mean[k];
        const float2 w = __half22float2(*reinterpret_cast<const __half2*>(pleW + (size_t) k * Q + o));
        a0 += pm * w.x;
        a1 += pm * w.y;
    }
    q[(size_t) t * Q + o] += a0;
    q[(size_t) t * Q + o + 1] += a1;
}

// ---- baby step 41's single pass: row-tiled kernels ----------------------------------------------
//
// The step-37 kernels ran one row per 256-thread block with a scalar fp16 dequant per MAC: k_attn_pre's q_b
// projection alone was 1280 x 32768 = 42M of them per row, k_attn_wo another 75M, and k_attn_win ran its 64
// heads on 64 of its 256 threads.  These are row-tiled GEMMs instead: a block computes a 64x64 tile of
// C = A(fp32 [M][lda]) @ B(fp16 [K][ldb], n contiguous), the weights are read once per tile as half2 and
// converted to fp32 in shared memory, the sums are fp32 - the same arithmetic as the scalar kernels, only the
// summation order differs.  The chunk geometry is unchanged (128 rows at a time, the 256-slot ring holding a
// chunk's rows and the 127 positions before them).

constexpr int kSpTM = 64, kSpTN = 64, kSpTK = 32;

// The A tile [64][32] (fp32) and the B tile [32][64] (fp16 -> fp32).  256 threads.
__device__ inline void sp_load_tiles(const float* A, int lda, const uint16_t* B, int ldb, int M, int m0, int n0, int k0,
                                     float As[][kSpTK + 1], float Bs[][kSpTN + 1]) {
    const int tid = threadIdx.x;
    for (int i = tid; i < (kSpTM * kSpTK) / 4; i += 256) {
        const int m = i >> 3, f = (i & 7) * 4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (m0 + m < M) v = *reinterpret_cast<const float4*>(A + (size_t) (m0 + m) * lda + k0 + f);
        As[m][f] = v.x; As[m][f + 1] = v.y; As[m][f + 2] = v.z; As[m][f + 3] = v.w;
    }
    for (int i = tid; i < (kSpTK * kSpTN) / 2; i += 256) {
        const int k = i >> 5, n2 = (i & 31) * 2;
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(B + (size_t) (k0 + k) * ldb + n0 + n2));
        Bs[k][n2] = wf.x; Bs[k][n2 + 1] = wf.y;
    }
}

// The block's 32-k accumulation into each thread's 4x4 tile (threads 16x16).
__device__ inline void sp_mac(const float As[][kSpTK + 1], const float Bs[][kSpTN + 1], float acc[4][4]) {
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
#pragma unroll
    for (int kk = 0; kk < kSpTK; ++kk) {
        float af[4], bf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) af[i] = As[ty * 4 + i][kk];
#pragma unroll
        for (int j = 0; j < 4; ++j) bf[j] = Bs[kk][tx * 4 + j];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] += af[i] * bf[j];
    }
}

// xn[m] = rmsnorm(q[m]) * attn_norm; a row with g == 0 is zeroed.  Grid (M), 256 threads.
__global__ void k_sp_norm(const float* q, float* xn, int Q, const float* attn_norm, const float* g) {
    const int m = (int) blockIdx.x, tid = threadIdx.x, nt = (int) blockDim.x;
    const float* qt = q + (size_t) m * Q;
    float* xt = xn + (size_t) m * Q;
    if (g[m] == 0.0f) {
        for (int i = tid; i < Q; i += nt) xt[i] = 0.0f;
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < Q; i += nt) ss += qt[i] * qt[i];
    const float inv = rsqrtf(qdh_block_sum(ss, xn + (size_t) m * Q + 8, tid) / Q + 1e-6f);
    for (int i = tid; i < Q; i += nt) xt[i] = qt[i] * inv * attn_norm[i];
}

// C[M][N] = A[M][K] (fp32, lda) @ B[K][N] (fp16, ldb), C's rows strided by ldb.  Grid (N/64, ceil(M/64)).
// Used for u = xn @ q_a (N 1280, K 5120) and kk = xn @ kv (N 512, K 5120).
__global__ void k_sp_qa(const float* A, int lda, const uint16_t* B, int ldb, float* C, int M, int K) {
    const int m0 = (int) blockIdx.y * kSpTM, n0 = (int) blockIdx.x * kSpTN;
    __shared__ float As[kSpTM][kSpTK + 1];
    __shared__ float Bs[kSpTK][kSpTN + 1];
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += kSpTK) {
        sp_load_tiles(A, lda, B, ldb, M, m0, n0, k0, As, Bs);
        __syncthreads();
        sp_mac(As, Bs, acc);
        __syncthreads();
    }
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) break;
        for (int j = 0; j < 4; ++j) C[(size_t) m * ldb + n0 + tx * 4 + j] = acc[i][j];
    }
}

// u[m] = rmsnorm(u[m]) * q_a_norm, in place.  Grid (M), 256 threads.
__global__ void k_sp_unorm(float* u, const float* qanorm) {
    const int m = (int) blockIdx.x, tid = threadIdx.x, nt = (int) blockDim.x;
    float* ut = u + (size_t) m * 1280;
    float ss = 0.0f;
    for (int i = tid; i < 1280; i += nt) ss += ut[i] * ut[i];
    __shared__ float red[8];
    const float inv = rsqrtf(qdh_block_sum(ss, red, tid) / 1280.0f + 1e-6f);
    for (int i = tid; i < 1280; i += nt) ut[i] *= inv * qanorm[i];
}

// qring[p][o] = f16((u_n @ q_b)[o]) with the rope on the last 64 dims of each 512-head at the row's absolute
// position.  N = 32768, K = 1280.  Grid (512, ceil(M/64)).
__global__ void k_sp_qb(const float* A, int lda, const uint16_t* B, int ldb, uint16_t* qring, int64_t pos0, const float* freqs,
                        int M, int K) {
    const int m0 = (int) blockIdx.y * kSpTM, n0 = (int) blockIdx.x * kSpTN;
    __shared__ float As[kSpTM][kSpTK + 1];
    __shared__ float Bs[kSpTK][kSpTN + 1];
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += kSpTK) {
        sp_load_tiles(A, lda, B, ldb, M, m0, n0, k0, As, Bs);
        __syncthreads();
        sp_mac(As, Bs, acc);
        __syncthreads();
    }
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) break;
        const int64_t p = pos0 + m;
        uint16_t* qr = qring + (size_t) (p & 255) * 32768;
        for (int j = 0; j < 4; j += 2) {
            const int o = n0 + tx * 4 + j;   // n0 and tx*4 are multiples of 4: the pairs (o, o+1) stay in one head
            const int w = o & 511;
            const float a = acc[i][j], b = acc[i][j + 1];
            if (w >= 448) {
                const int k = (w - 448) >> 1;
                const float ang = (float) p * freqs[k];
                const float c = cosf(ang), s = sinf(ang);
                qr[o] = f16_from_f32(a * c - b * s);
                qr[o + 1] = f16_from_f32(b * c + a * s);
            } else {
                qr[o] = f16_from_f32(a);
                qr[o + 1] = f16_from_f32(b);
            }
        }
    }
}

// kring[p][o] = f16(rmsnorm(kk[m])[o] * kv_a_norm[o]) with the same rope on the last 64 dims.  Grid (M), 256 threads.
__global__ void k_sp_kvnorm(const float* kk, uint16_t* kring, const float* kvnorm, int64_t pos0, const float* freqs) {
    const int m = (int) blockIdx.x, tid = threadIdx.x, nt = (int) blockDim.x;
    const float* k = kk + (size_t) m * 512;
    uint16_t* kr = kring + (size_t) ((pos0 + m) & 255) * 512;
    float ss = 0.0f;
    for (int i = tid; i < 512; i += nt) ss += k[i] * k[i];
    __shared__ float red[8];
    const float inv = rsqrtf(qdh_block_sum(ss, red, tid) / 512.0f + 1e-6f);
    for (int o = tid; o < 448; o += nt) kr[o] = f16_from_f32(k[o] * inv * kvnorm[o]);
    for (int pi = tid; pi < 32; pi += nt) {
        const int w = 448 + 2 * pi;
        const int k2 = pi;
        const float ang = (float) (pos0 + m) * freqs[k2];
        const float c = cosf(ang), s = sinf(ang);
        const float a = k[w] * inv * kvnorm[w], b = k[w + 1] * inv * kvnorm[w + 1];
        kr[w] = f16_from_f32(a * c - b * s);
        kr[w + 1] = f16_from_f32(b * c + a * s);
    }
}

// Per (row, head): the donor's attention over the translated past.  One block of 128 threads per (row, head):
// thread j owns score j (the 128-position window ending at the row's) and, for the values, dims 4*j..4*j+3.
// The scores read the kv ring as half2 pairs; the sink adds exp(sinks[h] - max) to the denominator with no
// value; the output's rope is rotated back.  Grid (M, 64).
__global__ void k_sp_attn(const uint16_t* qring, const uint16_t* kring, const float* sinks, const float* freqs, float* attn_o,
                          int64_t pos0, const float* g) {
    const int m = (int) blockIdx.x, h = (int) blockIdx.y;
    if (g[m] == 0.0f) return;
    const int tid = threadIdx.x;
    const int64_t p = pos0 + m;
    __shared__ __align__(4) uint16_t qhs[512];
    __shared__ float sc[128];
    __shared__ float red[4];
    for (int i = tid; i < 512; i += 128) qhs[i] = qring[(size_t) (p & 255) * 32768 + h * 512 + i];
    __syncthreads();
    const float scale = 1.0f / sqrtf(512.0f);
    const int64_t pj = p - 127 + tid;
    float s = -1e30f;
    if (pj >= 0) {
        const uint16_t* kj = kring + (size_t) (pj & 255) * 512;
        float d = 0.0f;
        for (int d2 = 0; d2 < 256; ++d2) {
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&qhs[d2 * 2]));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(kj + d2 * 2));
            d += a.x * b.x + a.y * b.y;
        }
        s = d * scale;
    }
    float mx = s;
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) red[tid >> 5] = mx;
    __syncthreads();
    mx = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
    const float e = expf(s - mx);
    sc[tid] = e;
    float sm = e;
    for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
    __syncthreads();
    if ((tid & 31) == 0) red[tid >> 5] = sm;
    __syncthreads();
    const float den = expf(sinks[h] - mx) + red[0] + red[1] + red[2] + red[3];
    float o4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 128; ++j) {
        const int64_t q = p - 127 + j;
        if (q < 0) continue;
        const float w = sc[j];
        const uint16_t* kj = kring + (size_t) (q & 255) * 512 + tid * 4;
        const float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(kj));
        const float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(kj + 2));
        o4[0] += w * v0.x; o4[1] += w * v0.y; o4[2] += w * v1.x; o4[3] += w * v1.y;
    }
    if (tid >= 112) {   // the head's last 64 dims: this thread's four, as two rope pairs rotated back
        for (int pi = 0; pi < 2; ++pi) {
            const int k = (tid - 112) * 2 + pi;
            const float ang = (float) p * freqs[k];
            const float c = cosf(ang), s2 = sinf(ang);
            const float a = o4[pi * 2], b = o4[pi * 2 + 1];
            o4[pi * 2] = a * c + b * s2;
            o4[pi * 2 + 1] = b * c - a * s2;
        }
    }
    float* o = attn_o + (size_t) m * 32768 + h * 512;
    for (int i = 0; i < 4; ++i) o[tid * 4 + i] = o4[i] / den;
}

// The grouped wo_a: oa[m][gi*1024 + c] = sum_d attn_o[m][gi*4096 + d] * wo_a[(gi*512 + c/2)*8192 + (c&1)*4096 + d].
// The B tile reads the wo_a rows as half2 pairs along d (contiguous in the pack's layout).  Grid (128, ceil(M/64)):
// blockIdx.x = gi*16 + the group's n-tile.  K = 4096.
__global__ void k_sp_g1(const float* A, int lda, const uint16_t* wo_a, float* oa, int M) {
    const int gi = (int) blockIdx.x >> 4, nt = (int) blockIdx.x & 15;
    const int m0 = (int) blockIdx.y * kSpTM, cg = nt * kSpTN;
    __shared__ float As[kSpTM][kSpTK + 1];
    __shared__ float Bs[kSpTK][kSpTN + 1];
    const int tid = threadIdx.x;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < 4096; k0 += kSpTK) {
        for (int i = tid; i < (kSpTM * kSpTK) / 4; i += 256) {
            const int m = i >> 3, f = (i & 7) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + m < M) v = *reinterpret_cast<const float4*>(A + (size_t) (m0 + m) * lda + gi * 4096 + k0 + f);
            As[m][f] = v.x; As[m][f + 1] = v.y; As[m][f + 2] = v.z; As[m][f + 3] = v.w;
        }
        for (int i = tid; i < (kSpTK * kSpTN) / 2; i += 256) {
            const int k2 = i & 15, c = i >> 4;
            const int cglob = cg + c;
            const uint16_t* wp = wo_a + ((size_t) (gi * 512 + (cglob >> 1)) * 8192) + ((cglob & 1) << 12) + k0 + k2 * 2;
            const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(wp));
            Bs[k2 * 2][c] = wf.x;
            Bs[k2 * 2 + 1][c] = wf.y;
        }
        __syncthreads();
        sp_mac(As, Bs, acc);
        __syncthreads();
    }
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M) break;
        for (int j = 0; j < 4; ++j) oa[(size_t) m * 8192 + gi * 1024 + cg + tx * 4 + j] = acc[i][j];
    }
}

// q[m][o] += (oa @ wo_b)[o]:  A = oa [M][8192] (fp32), B = wo_b [8192][5120] (fp16).  Grid (80, ceil(M/64)).
__global__ void k_sp_g2(const float* A, const uint16_t* B, float* q, const float* g, int M) {
    const int m0 = (int) blockIdx.y * kSpTM, n0 = (int) blockIdx.x * kSpTN;
    __shared__ float As[kSpTM][kSpTK + 1];
    __shared__ float Bs[kSpTK][kSpTN + 1];
    float acc[4][4] = {};
    for (int k0 = 0; k0 < 8192; k0 += kSpTK) {
        sp_load_tiles(A, 8192, B, 5120, M, m0, n0, k0, As, Bs);
        __syncthreads();
        sp_mac(As, Bs, acc);
        __syncthreads();
    }
    const int ty = threadIdx.x >> 4, tx = threadIdx.x & 15;
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + ty * 4 + i;
        if (m >= M || g[m] == 0.0f) continue;
        for (int j = 0; j < 4; ++j) q[(size_t) m * 5120 + n0 + tx * 4 + j] += acc[i][j];
    }
}

// The single pass's device stages, between the fwd map and the router (qdh_row_pre) or the experts (qdh_row_apply).
static void launch_single_pass(const QdhRowArgs& a, void* stream) {
    if (a.pleW == nullptr || a.qring == nullptr || a.kring == nullptr || a.attn_o == nullptr || a.attn.q_a == nullptr)
        return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int n = a.n, Q = a.Q;
    float* const xn = a.attn.xn, *const u = a.attn.u, *const kk = a.attn.kk, *const oa = a.attn.oa;
    if (xn == nullptr || u == nullptr || kk == nullptr || oa == nullptr) return;
    k_ple<<<dim3((unsigned) ((Q + 2 * kThreads - 1) / (2 * kThreads)), (unsigned) n), kThreads, 0, st>>>(
        a.q, a.ple, a.pleW, 2048, Q, a.ple_mean, a.g);
    // 128 rows at a time: the 256-slot ring holds a chunk's rows and the 127 positions before the first of them
    for (int c0 = 0; c0 < n; c0 += 128) {
        const int nc = n - c0 < 128 ? n - c0 : 128;
        const int64_t pos0 = a.pos0 + c0;
        const int mt = (unsigned) ((nc + kSpTM - 1) / kSpTM);
        k_sp_norm<<<(unsigned) nc, 256, 0, st>>>(a.q + (size_t) c0 * Q, xn, Q, a.attn.attn_norm, a.g + c0);
        k_sp_qa<<<dim3(20, mt), 256, 0, st>>>(xn, Q, a.attn.q_a, 1280, u, nc, Q);
        k_sp_unorm<<<(unsigned) nc, 256, 0, st>>>(u, a.attn.q_a_norm);
        k_sp_qb<<<dim3(512, mt), 256, 0, st>>>(u, 1280, a.attn.q_b, 32768, const_cast<uint16_t*>(a.qring), pos0, a.freqs, nc, 1280);
        k_sp_qa<<<dim3(8, mt), 256, 0, st>>>(xn, Q, a.attn.kv, 512, kk, nc, Q);
        k_sp_kvnorm<<<(unsigned) nc, 256, 0, st>>>(kk, const_cast<uint16_t*>(a.kring), a.attn.kv_a_norm, pos0, a.freqs);
        k_sp_attn<<<dim3((unsigned) nc, 64), 128, 0, st>>>(a.qring, a.kring, a.attn.sinks, a.freqs, a.attn_o, pos0, a.g + c0);
        k_sp_g1<<<dim3(128, mt), 256, 0, st>>>(a.attn_o, 32768, a.attn.wo_a, oa, nc);
        k_sp_g2<<<dim3(80, mt), 256, 0, st>>>(oa, a.attn.wo_b, a.q + (size_t) c0 * Q, a.g + c0, nc);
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
        k_share<<<(unsigned) n, 1, 0, st>>>(const_cast<float*>(a.host_w), a.KH, a.K, a.wpick, a.g, a.share, a.usual, a.nbuf, a.force, a.crank, a.cweight, a.map_score, a.min_donor, a.trace, a.loop_only);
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
