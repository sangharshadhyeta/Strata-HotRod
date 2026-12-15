// src/qdh/row_decode.cpp - QDH phase 2, step M5 (v2) and its v3 pool: the donor row's device state (see include/strata/qdh/row_decode.hpp).
// Built into strata_engine (verify.cpp calls it).  The experts, router and maps are read and dequantised by QdhRow (row.cpp) on the host,
// converted to fp16 (f16_bits.hpp) and copied to the device.  In pool mode the experts are also read between windows (pool_update).
// No host work happens inside a window.
#include "strata/qdh/row_decode.hpp"

#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace strata::qdh {
namespace {

// Allocates bytes on the device and clears them.  Synchronous: this runs before a window.
bool alloc_zero(void** dev, size_t bytes, const char* what, std::string& err) {
    if (cudaMalloc(dev, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("qdh row: no device memory for ") + what + " (" + std::to_string(bytes / 1048576) + " MB)";
        return false;
    }
    if (cudaMemset(*dev, 0, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("qdh row: clearing ") + what + " failed";
        return false;
    }
    return true;
}

// Copies a host array of n elements of type T to a new device array (its size is checked by the caller).
template <typename T>
bool upload(T** dev, const T* host, size_t n, const char* what, std::string& err) {
    if (!alloc_zero((void**) dev, std::max<size_t>(n, 1) * sizeof(T), what, err)) return false;
    if (n > 0 && cudaMemcpy(*dev, host, n * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("qdh row: copy of ") + what + " to the device failed";
        return false;
    }
    return true;
}

// A float vector as fp16 on the device.
bool upload_half(uint16_t** dev, const std::vector<float>& v, const char* what, std::string& err) {
    std::vector<uint16_t> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = strata::kernels::f16_from_f32(v[i]);
    return upload<uint16_t>(dev, h.data(), h.size(), what, err);
}

// A float vector as fp16 (host), for a copy into a slot of the device pool.
void to_half(const std::vector<float>& v, std::vector<uint16_t>& h) {
    h.resize(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = strata::kernels::f16_from_f32(v[i]);
}

}  // namespace

DecodeRow::~DecodeRow() { release(); }

void DecodeRow::release() {
    void** all[] = {(void**) &fwd_in_, (void**) &fwd_out_, (void**) &bwd_in_, (void**) &bwd_out_, (void**) &fwd_W_, (void**) &fwd_U_,
                    (void**) &fwd_V_, (void**) &bwd_W_, (void**) &bwd_U_, (void**) &bwd_V_, (void**) &gate_, (void**) &up_, (void**) &down_,
                    (void**) &router_w_, (void**) &slot_of_, (void**) &routed_, (void**) &zero_, (void**) &g_, (void**) &q_, (void**) &lr_,
                    (void**) &logits_, (void**) &h_, (void**) &ye_, (void**) &yb_, (void**) &wpick_, (void**) &pick_, (void**) &slot_,
                    (void**) &counters_, (void**) &hist_, (void**) &skip_, (void**) &dump_x_, (void**) &dump_r_, (void**) &dump_y_,
                    (void**) &dump_w_, (void**) &dump_pick_, (void**) &dump_n_};
    for (void** p : all) {
        if (*p != nullptr) (void) cudaFree(*p);
        *p = nullptr;
    }
    fwd_dev_ = kernels::QdhMapDev{};
    bwd_dev_ = kernels::QdhMapDev{};
    src_.reset();
    slot_expert_.clear();
    slot_of_host_.clear();
    slot_used_.clear();
    hist_seen_.clear();
    hist_now_.clear();
    pool_ = false;
    pool_off_ = false;
    device_bytes_ = 0;
    open_ = false;
}

bool DecodeRow::load_slot(int64_t slot, int64_t e, std::string& err) {
    if (!src_ || slot < 0 || slot >= (int64_t) slot_expert_.size()) {
        err = "qdh row: no pool slot " + std::to_string(slot);
        return false;
    }
    std::vector<float> gf, uf, df;
    if (!src_->read_expert(e, gf, uf, df, err)) return false;
    std::vector<uint16_t> gh, uh, dh;
    to_half(gf, gh);
    to_half(uf, uh);
    to_half(df, dh);
    const size_t gsz = (size_t) (F_ * Q_), dsz = (size_t) (Q_ * F_), s = (size_t) slot;
    if (cudaMemcpy(gate_ + s * gsz, gh.data(), gsz * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(up_ + s * gsz, uh.data(), gsz * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(down_ + s * dsz, dh.data(), dsz * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: copying an expert into its pool slot failed";
        return false;
    }
    return true;
}

bool DecodeRow::open(const RowSpec& s, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::string& err) {
    release();
    if (s.host_layer >= host_n_layers) {
        err = "qdh row: host layer " + std::to_string(s.host_layer) + " is past the model's " + std::to_string(host_n_layers) + " layers";
        return false;
    }
    auto rowp = std::make_unique<QdhRow>();   // host copies: converted and uploaded below; kept in pool mode (src_)
    if (!rowp->open(s, host_n_embd, err)) return false;
    QdhRow& row = *rowp;
    const bool pool = s.pool;
    const int64_t H = row.host_n_embd(), Q = row.donor_n_embd(), F = row.donor_n_ff(), NE = row.donor_n_expert();
    router_ = row.router_mode();
    pool_ = pool;
    const Map& fm = row.fwd();
    const Map& bm = row.bwd();
    const int64_t K = router_ ? s.donor_top_n : 1;
    const int64_t S = pool ? std::min<int64_t>(s.pool_cache, NE) : 0;   // pool mode: the device slots
    const int64_t C = pool ? S : (int64_t) row.candidates().size();
    rmax_ = std::max<int64_t>(1, std::max(fm.rank, bm.rank));
    host_layer_ = s.host_layer;
    donor_layer_ = s.donor_layer;
    H_ = H;
    Q_ = Q;
    F_ = F;
    NE_ = NE;
    K_ = K;
    C_ = C;
    max_t_ = max_t;
    weight_ = s.weight;
    renorm_ = s.donor_renorm;
    min_prob_ = s.min_prob;
    size_t bytes = 0;
    auto count = [&](size_t n, size_t elt) { bytes += n * elt; };
    if (pool) src_ = std::move(rowp);   // the pack reader of the pool's loads (the row object is the same; `row` still refers to it)

    // 1. the experts, fp16: gate and up [C][F][Q], down [C][Q][F].  Router pool: S slots, filled with experts 0..S-1 here (the first
    //    window's picks load the rest); the slot table below maps them.
    if (!pool) {
        std::vector<float> gate, up, down;
        std::vector<float> gh, uh, dh;
        gh.reserve((size_t) (C * F * Q));
        uh.reserve((size_t) (C * F * Q));
        dh.reserve((size_t) (C * Q * F));
        for (size_t c = 0; c < (size_t) C; ++c) {
            if (!row.dense_expert(c, gate, up, down)) {
                err = "qdh row: a candidate expert has no ggml dequantiser";
                return false;
            }
            gh.insert(gh.end(), gate.begin(), gate.end());
            uh.insert(uh.end(), up.begin(), up.end());
            dh.insert(dh.end(), down.begin(), down.end());
        }
        if (!upload_half(&gate_, gh, "the donor experts (gate)", err) || !upload_half(&up_, uh, "the donor experts (up)", err) ||
            !upload_half(&down_, dh, "the donor experts (down)", err))
            return false;
        std::vector<float>().swap(gh);
        std::vector<float>().swap(uh);
        std::vector<float>().swap(dh);
    } else {
        if (!alloc_zero((void**) &gate_, (size_t) (S * F * Q) * 2, "the pool experts (gate)", err) ||
            !alloc_zero((void**) &up_, (size_t) (S * F * Q) * 2, "the pool experts (up)", err) ||
            !alloc_zero((void**) &down_, (size_t) (S * Q * F) * 2, "the pool experts (down)", err))
            return false;
        slot_expert_.assign((size_t) S, -1);
        slot_of_host_.assign((size_t) NE, -1);
        slot_used_.assign((size_t) S, 0);
        for (int64_t c = 0; c < S; ++c) {
            if (!load_slot(c, c, err)) return false;
            slot_expert_[(size_t) c] = c;
            slot_of_host_[(size_t) c] = (int32_t) c;
        }
    }
    count((size_t) (2 * C * F * Q + C * Q * F), 2);

    // 2. the slot of each donor expert (the candidate's index, or the pool's slot; -1 when not resident)
    std::vector<int32_t> slot((size_t) NE, -1);
    if (pool) {
        slot = slot_of_host_;
    } else {
        for (size_t c = 0; c < row.candidates().size(); ++c) slot[(size_t) row.candidates()[c]] = (int32_t) c;
    }
    if (!upload<int32_t>(&slot_of_, slot.data(), slot.size(), "the candidate slots", err)) return false;
    count((size_t) NE, 4);

    // 3. the router (router mode), fp16 [NE][Q]
    if (router_ && !upload_half(&router_w_, row.router_dense(), "the donor router", err)) return false;
    if (router_) count((size_t) (NE * Q), 2);

    // 4. the maps: fp16 weights (dense W, or U and V), fp32 means.  The device view: the pointers and dims the kernels take.
    auto map_up = [&](const Map& m, uint16_t** W, uint16_t** U, uint16_t** V, float** in_m, float** out_m, kernels::QdhMapDev& dev,
                      const char* name) {
        dev = kernels::QdhMapDev{};
        dev.din = (int) m.din;
        dev.dout = (int) m.dout;
        dev.rank = (int) m.rank;
        if (m.rank == 0) {
            if (!upload_half(W, m.W, name, err)) return false;
            dev.W = *W;
            count((size_t) (m.din * m.dout), 2);
        } else {
            if (!upload_half(U, m.U, name, err) || !upload_half(V, m.V, name, err)) return false;
            dev.U = *U;
            dev.V = *V;
            count((size_t) ((m.din + m.dout) * m.rank), 2);
        }
        if (!upload<float>(in_m, m.in_mean.data(), m.in_mean.size(), name, err) || !upload<float>(out_m, m.out_mean.data(), m.out_mean.size(), name, err))
            return false;
        dev.in_mean = *in_m;
        dev.out_mean = *out_m;
        count((size_t) (m.din + m.dout), 4);
        return true;
    };
    if (!map_up(fm, &fwd_W_, &fwd_U_, &fwd_V_, &fwd_in_, &fwd_out_, fwd_dev_, "the host -> donor map") ||
        !map_up(bm, &bwd_W_, &bwd_U_, &bwd_V_, &bwd_in_, &bwd_out_, bwd_dev_, "the donor -> host map"))
        return false;

    // 5. the per-window scratch and the row buffers (max_t rows), the picks (fixed mode: the expert with weight 1, written once)
    const size_t T = (size_t) max_t;
    if (!alloc_zero((void**) &routed_, T * (size_t) H * 4, "the routed rows", err) ||
        !alloc_zero((void**) &zero_, T * (size_t) H * 4, "the zero shared rows", err) ||
        !alloc_zero((void**) &g_, T * 4, "the row weights", err) ||
        !alloc_zero((void**) &q_, T * (size_t) Q * 4, "the row scratch q", err) ||
        !alloc_zero((void**) &lr_, T * (size_t) rmax_ * 4, "the row scratch (rank)", err) ||
        !alloc_zero((void**) &logits_, T * (size_t) (router_ ? NE : 1) * 4, "the router logits", err) ||
        !alloc_zero((void**) &h_, T * (size_t) K * (size_t) F * 4, "the row scratch h", err) ||
        !alloc_zero((void**) &ye_, T * (size_t) Q * 4, "the row scratch ye", err) ||
        !alloc_zero((void**) &yb_, T * (size_t) H * 4, "the row scratch y", err) ||
        !alloc_zero((void**) &wpick_, T * (size_t) K * 4, "the picks' weights", err) ||
        !alloc_zero((void**) &pick_, T * (size_t) K * 4, "the picks", err) ||
        !alloc_zero((void**) &slot_, T * 4, "the row slots", err) ||
        !alloc_zero((void**) &counters_, 8 * sizeof(uint32_t), "the counters", err))
        return false;
    count(T * (size_t) H * 2, 4);
    count(T * (size_t) (Q + rmax_ + (router_ ? NE : 1) + K * F + Q + H), 4);
    count(T * (size_t) K, 8);
    count(T + 4, 4);
    count(8, 4);
    if (pool) {   // the pick histogram (device), the skip flags (device), the host's histograms
        if (!alloc_zero((void**) &hist_, (size_t) NE * 4, "the pick histogram", err) || !alloc_zero((void**) &skip_, T * 4, "the skip flags", err))
            return false;
        count((size_t) NE, 4);
        count(T, 4);
        hist_seen_.assign((size_t) NE, 0);
        hist_now_.assign((size_t) NE, 0);
        }
    if (!router_) {   // fixed mode: every row's pick is the one expert, weight 1
        std::vector<int32_t> pk(T * (size_t) K, (int32_t) s.donor_expert);
        std::vector<float> wp(T * (size_t) K, 1.0f);
        if (cudaMemcpy(pick_, pk.data(), pk.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(wpick_, wp.data(), wp.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "qdh row: writing the fixed picks failed";
            release();
            return false;
        }
    }

    // 6. the per-row weights: the spec's weight on every row (set_weights overwrites them between windows)
    const std::vector<float> g0(T, s.weight);
    if (cudaMemcpy(g_, g0.data(), g0.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: writing the row weights failed";
        release();
        return false;
    }

    // 7. the dump: the first spec.dump_rows rows of this layer, when STRATA_QDH_ROW_DUMP is set (its file is <path>.decode)
    const char* dump_env = std::getenv("STRATA_QDH_ROW_DUMP");
    dump_path_ = dump_env != nullptr && dump_env[0] != '\0' ? std::string(dump_env) + ".decode" : std::string();
    dump_slots_ = dump_path_.empty() ? 0 : s.dump_rows;
    dump_written_ = 0;
    if (!dump_path_.empty()) {
        const size_t S_d = (size_t) dump_slots_;
        if (!alloc_zero((void**) &dump_x_, S_d * (size_t) H * 4, "the dump (x)", err) ||
            !alloc_zero((void**) &dump_r_, S_d * (size_t) H * 4, "the dump (routed)", err) ||
            !alloc_zero((void**) &dump_y_, S_d * (size_t) H * 4, "the dump (y)", err) ||
            !alloc_zero((void**) &dump_w_, S_d * (size_t) K * 4, "the dump (weights)", err) ||
            !alloc_zero((void**) &dump_pick_, S_d * (size_t) K * 4, "the dump (picks)", err) ||
            !alloc_zero((void**) &dump_n_, sizeof(uint32_t), "the dump counter", err)) {
            release();
            return false;
        }
        count(S_d * (size_t) (3 * H), 4);
        count(S_d * (size_t) (2 * K), 4);
        count(1, 4);
    }
    device_bytes_ = bytes;
    open_ = true;
    return true;
}

kernels::QdhRowArgs DecodeRow::args(const float* x_tb, float* bo_tb, const float* routed_tb, int64_t tb, int n) const {
    kernels::QdhRowArgs a;
    a.x = x_tb;
    a.bo = bo_tb;
    a.routed = routed_tb;
    a.g = g_ + tb;
    a.n = n;
    a.fwd = fwd_dev_;
    a.bwd = bwd_dev_;
    a.gate = gate_;
    a.up = up_;
    a.down = down_;
    a.slot_of = slot_of_;
    a.router = router_ ? router_w_ : nullptr;
    a.renorm = renorm_;
    a.min_prob = min_prob_;
    a.skip = skip_ != nullptr ? skip_ + tb : nullptr;
    a.hist = hist_;
    a.H = (int) H_;
    a.Q = (int) Q_;
    a.F = (int) F_;
    a.NE = (int) NE_;
    a.K = (int) K_;
    a.q = q_ + tb * Q_;
    a.lr = lr_ + tb * rmax_;
    a.logits = router_ ? logits_ + tb * NE_ : nullptr;
    a.h = h_ + tb * K_ * F_;
    a.ye = ye_ + tb * Q_;
    a.yb = yb_ + tb * H_;
    a.pick = pick_ + tb * K_;
    a.wpick = wpick_ + tb * K_;
    a.slot = slot_ + tb;
    a.counters = counters_;
    a.dump_n = dump_n_;
    a.dump_x = dump_x_;
    a.dump_r = dump_r_;
    a.dump_y = dump_y_;
    a.dump_pick = dump_pick_;
    a.dump_w = dump_w_;
    a.dump_slots = (int) dump_slots_;
    return a;
}

bool DecodeRow::set_weights(const std::vector<float>& g, std::string& err) {
    if (!open_) return false;
    if ((int64_t) g.size() != max_t_) {
        err = "qdh row: the weight array has " + std::to_string(g.size()) + " rows, expected " + std::to_string(max_t_);
        return false;
    }
    if (cudaMemcpy(g_, g.data(), g.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: writing the row weights failed";
        return false;
    }
    return true;
}

void DecodeRow::pool_fail(const char* why) {
    std::fprintf(stderr, "strata qdh: the donor pool on layer %lld is off (%s); the decode row is off\n", (long long) host_layer_, why);
    pool_off_ = true;
    std::string err;
    set_weights(std::vector<float>((size_t) max_t_, 0.0f), err);   // g = 0: the row adds nothing from now on
}

void DecodeRow::pool_update(void* stream) {
    if (!open_ || !pool_ || pool_off_) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaStreamSynchronize(cs) != cudaSuccess) {   // the last window must have ended: its picks and the slots are read and written here
        (void) cudaGetLastError();
        pool_fail("the stream did not finish the window");
        return;
    }
    if (cudaMemcpy(hist_now_.data(), hist_, hist_now_.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        pool_fail("reading the pick histogram failed");
        return;
    }
    ++win_;
    // the experts picked since the last update, most picks first (ties: the lower index)
    std::vector<std::pair<uint32_t, int64_t>> picked;
    for (int64_t e = 0; e < NE_; ++e) {
        const uint32_t d = hist_now_[(size_t) e] - hist_seen_[(size_t) e];
        if (d > 0) picked.push_back({d, e});
    }
    hist_seen_ = hist_now_;
    std::sort(picked.begin(), picked.end(), [](const std::pair<uint32_t, int64_t>& a, const std::pair<uint32_t, int64_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    const int64_t S = (int64_t) slot_expert_.size();
    for (const auto& pe : picked) {   // a resident expert picked in this window keeps its slot
        const int32_t s = slot_of_host_[(size_t) pe.second];
        if (s >= 0) slot_used_[(size_t) s] = win_;
    }
    bool changed = false;
    for (const auto& pe : picked) {
        const int64_t e = pe.second;
        if (slot_of_host_[(size_t) e] >= 0) continue;   // resident
        int64_t victim = -1;   // an empty slot, else the least recently used slot that this update did not touch
        for (int64_t s = 0; s < S && victim < 0; ++s)
            if (slot_expert_[(size_t) s] < 0) victim = s;
        for (int64_t s = 0; victim < 0 && s < S; ++s)
            if (slot_used_[(size_t) s] < win_ && (victim < 0 || slot_used_[(size_t) s] < slot_used_[(size_t) victim])) victim = s;
        if (victim < 0) break;   // every slot was picked in this window: the rest wait for a later window
        std::string err;
        if (!load_slot(victim, e, err)) {
            pool_fail(err.c_str());
            return;
        }
        if (slot_expert_[(size_t) victim] >= 0) slot_of_host_[(size_t) slot_expert_[(size_t) victim]] = -1;
        slot_expert_[(size_t) victim] = e;
        slot_of_host_[(size_t) e] = (int32_t) victim;
        slot_used_[(size_t) victim] = win_;
        ++loads_;
        changed = true;
    }
    if (changed && cudaMemcpy(slot_of_, slot_of_host_.data(), slot_of_host_.size() * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        pool_fail("uploading the slot table failed");
    }
}

void DecodeRow::copy_dump_out(uint32_t have) {
    const size_t H = (size_t) H_, K = (size_t) K_, n = (size_t) have;
    std::vector<float> x(n * H), r(n * H), y(n * H), w(n * K);
    std::vector<int32_t> p(n * K);
    if (cudaMemcpy(x.data(), dump_x_, n * H * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(r.data(), dump_r_, n * H * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(y.data(), dump_y_, n * H * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(w.data(), dump_w_, n * K * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(p.data(), dump_pick_, n * K * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    std::string err;
    if (!write_dump_file(dump_path_, H_, K_, (int64_t) n, x.data(), r.data(), y.data(), p.data(), w.data(), err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        dump_failed_ = true;
        return;
    }
    dump_written_ = have;
}

void DecodeRow::poll_dump() {
    if (!open_ || dump_n_ == nullptr || dump_slots_ == 0 || dump_failed_ || dump_written_ >= (uint32_t) dump_slots_) return;
    uint32_t taken = 0;
    if (cudaMemcpy(&taken, dump_n_, sizeof taken, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const uint32_t have = taken < (uint32_t) dump_slots_ ? taken : (uint32_t) dump_slots_;   // the counter may pass the slots; they are not kept
    if (have > dump_written_) copy_dump_out(have);
}

std::string DecodeRow::report() {
    if (!open_ || counters_ == nullptr) return "";
    uint32_t c[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (cudaMemcpy(c, counters_, sizeof c, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return "";
    }
    const uint32_t applied = c[0] - last_[0], seen = c[1] - last_[1], picks = c[2] - last_[2], missed = c[3] - last_[3];
    for (int i = 0; i < 8; ++i) last_[i] = c[i];
    poll_dump();   // the dump: the slots taken so far
    char buf[224];
    if (router_)
        std::snprintf(buf, sizeof buf,
                      "strata qdh row: layer %lld weight %.3f, rows applied %u of %u this request, donor picks %u (missed %u)\n",
                      (long long) host_layer_, (double) weight_, applied, seen, picks, missed);
    else
        std::snprintf(buf, sizeof buf, "strata qdh row: layer %lld weight %.3f, rows applied %u of %u this request\n",
                      (long long) host_layer_, (double) weight_, applied, seen);
    std::string out = buf;
    if (!pool_) return out;
    // pool: the cumulative counters since open(): picks, hits (picks that were resident), misses (weight 0), rows skipped by min_prob
    const uint32_t cum_picks = c[2], cum_missed = c[3], cum_skipped = c[4];
    const uint32_t cum_hits = cum_picks >= cum_missed ? cum_picks - cum_missed : 0;
    char pb[256];
    std::snprintf(pb, sizeof pb,
                  "strata qdh pool: layer %lld (donor %lld) since open: picks %u, hits %u, misses %u, rows skipped %u (min_prob %.3f); "
                  "loads %llu, slots %zu\n",
                  (long long) host_layer_, (long long) donor_layer_, cum_picks, cum_hits, cum_missed, cum_skipped, (double) min_prob_,
                  (unsigned long long) loads_, slot_expert_.size());
    out += pb;
    return out;
}

}  // namespace strata::qdh
