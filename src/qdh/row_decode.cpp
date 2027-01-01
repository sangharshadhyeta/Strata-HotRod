// src/qdh/row_decode.cpp - QDH phase 2: the donor row's device state and, for pool rows (v3), the host compute.
// See include/strata/qdh/row_decode.hpp for the sequence of one window.
#include "strata/qdh/row_decode.hpp"
#include "strata/qdh/donor_slots.hpp"

#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include "strata/qdh/engram_feed.hpp"
#include <fcntl.h>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <utility>
#include <vector>

namespace strata::qdh {
namespace {

strata::kernels::cpu::ExpertPool* g_host_pool = nullptr;   // qdh_set_host_pool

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

// Pinned host memory (page-locked, so the captured copies to and from it run at the copy engine's rate), cleared.
bool alloc_pinned(void** host, size_t bytes, const char* what, std::string& err) {
    if (cudaHostAlloc(host, bytes > 0 ? bytes : 4, cudaHostAllocDefault) != cudaSuccess) {
        (void) cudaGetLastError();
        err = std::string("qdh row: no pinned host memory for ") + what;
        return false;
    }
    std::memset(*host, 0, bytes > 0 ? bytes : 4);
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

}  // namespace

void qdh_set_host_pool(strata::kernels::cpu::ExpertPool* pool) { g_host_pool = pool; }

DecodeRow::~DecodeRow() { release(); }

void DecodeRow::release() {
    void** all[] = {(void**) &fwd_in_, (void**) &fwd_out_, (void**) &bwd_in_, (void**) &bwd_out_, (void**) &fwd_W_, (void**) &fwd_U_,
                    (void**) &fwd_V_, (void**) &bwd_W_, (void**) &bwd_U_, (void**) &bwd_V_, (void**) &gate_, (void**) &up_, (void**) &down_,
                    (void**) &router_w_, (void**) &slot_of_, (void**) &routed_, (void**) &zero_, (void**) &g_, (void**) &q_, (void**) &lr_,
                    (void**) &logits_, (void**) &h_, (void**) &ye_, (void**) &yb_, (void**) &wpick_, (void**) &pick_, (void**) &slot_,
                    (void**) &counters_, (void**) &skip_, (void**) &dump_x_, (void**) &dump_r_, (void**) &dump_y_, (void**) &dump_w_,
                    (void**) &dump_pick_, (void**) &dump_n_, (void**) &dpc_,
                    (void**) &fwd_ple_in_, (void**) &fwd_ple_W_, (void**) &fwd_eng_W_, (void**) &eng_, (void**) &share_, (void**) &crank_, (void**) &cweight_, (void**) &usual_, (void**) &ring_, (void**) &ring_at_, (void**) &nbuf_, (void**) &trace_, (void**) &force_};
    for (void** p : all) {
        if (*p != nullptr) (void) cudaFree(*p);
        *p = nullptr;
    }
    void** pinned[] = {(void**) &hq_, (void**) &hye_, (void**) &hpick_, (void**) &hw_, (void**) &hlog_, (void**) &hskip_, (void**) &hdpc_, (void**) &hcrank_, (void**) &hcweight_};
    for (void** p : pinned) {
        if (*p != nullptr) (void) cudaFreeHost(*p);
        *p = nullptr;
    }
    pca_mu_ = pca_V_ = nullptr;
    pca_mu_v_.clear();
    pca_V_v_.clear();
    state_map_.reset();
    donor_idx_.clear();
    pca_d_ = 0;
    donor_n_embd_ = 0;
    sp_ = false;
    pleW_ = nullptr;
    ple_mean_ = nullptr;
    dple_ = nullptr;
    hple_ = nullptr;
    ple_map_ = nullptr;
    ple_rows_ = 0;
    qa_ = qb_ = kvw_ = woa_ = wob_ = nullptr;
    anorm_ = qanorm_ = kvnorm_ = sinks_ = freqs_ = nullptr;
    qring_ = kring_ = nullptr;
    attn_o_ = nullptr;
    sp_xn_ = sp_u_ = sp_kk_ = sp_oa_ = nullptr;
    fwd_dev_ = kernels::QdhMapDev{};
    fwd_ple_dev_ = kernels::QdhMapDev{};
    fwd_eng_dev_ = kernels::QdhMapDev{};
    bwd_dev_ = kernels::QdhMapDev{};
    src_.reset();
    tier_.reset();
    nact_.clear();
    tmp_.clear();
    picks_host_ = hits_ = misses_ = skipped_host_ = 0;
    pool_ = false;
    pool_off_ = false;
    gated_ = false;
    demand_gate_ = DemandGate{};
    device_bytes_ = host_bytes_ = 0;
    open_ = false;
}

bool DecodeRow::open(const RowSpec& s, int64_t host_n_embd, int64_t host_n_layers, int64_t max_t, std::shared_ptr<DonorTier> tier, int tier_row,
                     std::string& err) {
    release();
    if (s.host_layer >= host_n_layers) {
        err = "qdh row: host layer " + std::to_string(s.host_layer) + " is past the model's " + std::to_string(host_n_layers) + " layers";
        return false;
    }
    if (s.pool && (!tier || tier_row < 0)) {
        err = "qdh row: a pool row needs the donor RAM tier";
        return false;
    }
    auto rowp = std::make_shared<QdhRow>();
    if (!rowp->open(s, host_n_embd, err)) return false;
    QdhRow& row = *rowp;
    // v2 router rows with many candidates (the full donor, baby step 23/30) are built pool-style.  The bulk upload does not fit:
    // 384 candidates dequantise to ~54 GiB of host floats and upload ~27 GiB of fp16 to the device.  The router stays on the
    // device (picks, weights and the donor ring's sampling are unchanged) and the picked experts compute on the host through the
    // ExpertPool, off a RAM tier of the candidates' raw blobs (384 x 7.4 MiB = 2.8 GiB).  A spec's own pool row is unchanged, and
    // a v2 row with at most the threshold keeps the bulk upload exactly as before.  The threshold is the candidate count the bulk
    // path was measured with (64 candidates = ~3 GiB of fp16 device tensors, inside this card's 11.6 GiB); STRATA_QDH_ROW_POOL_ABOVE
    // overrides it (a row above the threshold that still bulk-uploads simply needs the VRAM).
    const int64_t c_v2 = s.pool ? 0 : (int64_t) row.candidates().size();
    int64_t pool_above = 64;
    if (const char* v = std::getenv("STRATA_QDH_ROW_POOL_ABOVE")) {
        const long long n = std::atoll(v);
        if (n > 0) pool_above = n;
    }
    const bool pool = s.pool || (row.router_mode() && c_v2 > pool_above);
    const int64_t H = row.host_n_embd(), Q = row.donor_n_embd(), F = row.donor_n_ff(), NE = row.donor_n_expert();
    router_ = row.router_mode();
    pool_ = pool;
    const Map& fm = row.fwd();
    const Map& bm = row.bwd();
    const int64_t K = router_ ? s.donor_top_n : 1;
    const int64_t C = pool ? 0 : (int64_t) row.candidates().size();   // v2 candidates on the device; a pool keeps none
    rmax_ = std::max<int64_t>(1, std::max(fm.rank, bm.rank));
    host_layer_ = s.host_layer;
    donor_layer_ = s.donor_layer;
    H_ = H;
    Q_ = Q;
    F_ = F;
    if (pool)
        if (DonorSlots* const sl = DonorSlots::get()) (void) sl->prepare((int) Q, (int) F);   // before any window waits on the host
    NE_ = NE;
    K_ = K;
    C_ = C;
    max_t_ = max_t;
    weight_ = s.weight;
    loop_pass_ = s.loop_pass != 0;
    replace_ = s.replace != 0;
    gated_ = s.gate.signal != 0;
    if (replace_) {
        // Baby step 27: a replace row runs on every token of its window - the host's routed experts are replaced, not added beside.
        // No demand gate and no min_prob skip stand between the window's tokens and the replacement.
        min_prob_ = 0.0f;
        gated_ = false;
    }
    if (gated_) demand_gate_.configure(s.gate);
    renorm_ = s.donor_renorm;
    min_prob_ = s.min_prob;
    size_t bytes = 0, pinned = 0;
    auto count = [&](size_t n, size_t elt) { bytes += n * elt; };
    if (pool) {
        src_ = rowp;
        if (tier) {
            tier_ = tier;
            tier_row_ = tier_row;
        } else {
            // a pool-style v2 row keeps its own tier, budgeted for all of its candidates (the full donor fits: 2.8 GiB)
            const uint64_t blob = row.native_format().bytes;
            tier_ = std::make_shared<DonorTier>((uint64_t) c_v2 * blob + (64ull << 20), 1);
            tier_row_ = 0;
            // preload the candidates, so the first window has no misses and the row's y is exact from the first row
            for (int64_t e : row.candidates()) tier_->request(0, e, src_);
            int spins = 0;
            for (; spins < 600 && (int64_t) tier_->resident_count() < c_v2; ++spins)
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            if ((int64_t) tier_->resident_count() < c_v2)
                std::fprintf(stderr, "strata qdh: the donor tier preloaded %lld of %lld candidates in 60 s; the rest load on first use (a miss contributes nothing to that window's y)\n",
                             (long long) tier_->resident_count(), (long long) c_v2);
        }
    }
    const size_t T = (size_t) max_t;

    // 1. v2: the candidate experts, fp16 (gate and up [C][F][Q], down [C][Q][F]).  A pool has none on the device.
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
        count((size_t) (2 * C * F * Q + C * Q * F), 2);
        std::vector<float>().swap(gh);
        std::vector<float>().swap(uh);
        std::vector<float>().swap(dh);
        // 2. v2: the candidate slot of each donor expert (-1 when not a candidate)
        std::vector<int32_t> slot((size_t) NE, -1);
        for (size_t c = 0; c < row.candidates().size(); ++c) slot[(size_t) row.candidates()[c]] = (int32_t) c;
        if (!upload<int32_t>(&slot_of_, slot.data(), slot.size(), "the candidate slots", err)) return false;
        count((size_t) NE, 4);
    }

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

    map_score_ = std::sqrt(row.spec().map_score);   // the multiplier: about how closely the translation tracks the real state
    fwd_ple_dev_ = kernels::QdhMapDev{};
    if (!row.fwd_ple().W.empty() && s.attn_dir.empty()) {   // the table input of the fwd map (single pass: pleW_ below)
        const Map& pm = row.fwd_ple();
        if (!upload_half(&fwd_ple_W_, pm.W, "the table input of the host -> donor map", err) ||
            !upload<float>(&fwd_ple_in_, pm.in_mean.data(), pm.in_mean.size(), "the table input's mean", err))
            return false;
        fwd_ple_dev_.W = fwd_ple_W_;
        fwd_ple_dev_.in_mean = fwd_ple_in_;
        fwd_ple_dev_.din = (int) pm.din;
        fwd_ple_dev_.dout = (int) pm.dout;
        count((size_t) (pm.din * pm.dout), 2);
        count((size_t) pm.din, 4);
        std::fprintf(stderr, "strata qdh: the host -> donor map of layer %lld also reads the n-gram table values\n", (long long) row.spec().host_layer);
    }

    fwd_eng_dev_ = kernels::QdhMapDev{};
    if (!row.spec().fwd_eng_W.empty()) {   // the Engram input of the fwd map
        const RowSpec& sp = row.spec();
        if (!engram_feed_open(sp.eng_lookup, sp.eng_pack, sp.donor_shard_dir, sp.eng_layer, (int) max_t, err)) return false;
        const int64_t D = engram_feed_dim();
        std::vector<float> Wf;
        if (!load_npy_f32(sp.fwd_eng_W, D * Q, Wf, err) || !upload_half(&fwd_eng_W_, Wf, "the Engram input of the host -> donor map", err) ||
            cudaMalloc(&eng_, (size_t) max_t * D * sizeof(float)) != cudaSuccess) {
            if (err.empty()) err = "qdh row: no device memory for the Engram values";
            return false;
        }
        fwd_eng_dev_.W = fwd_eng_W_;
        fwd_eng_dev_.din = (int) D;
        fwd_eng_dev_.dout = (int) Q;
        count((size_t) (D * Q), 2);
        count((size_t) (max_t * D), 4);
    }

    // baby step 27's supported map: the fwd map is replaced by supp_W (the donor's own state joins the input: q =
    // (concat(x, pca(donor_state)) - in_mean) @ W + out_mean), and the donor state comes from donor_state_dir: state_L<L>.bin
    // [n_tokens][donor_n_embd] float32 (the donor engine's dump at the partner layer) and donor_idx.bin [n_host] int32 (the donor
    // token index of each host position, -1 when none).  The projection (mu, V) runs on the host in pre_launch.
    if (!s.supp_W.empty()) {
        const int64_t D = bm.din;   // the donor state's width = the bwd map's INPUT (the donor's n_embd; the bwd map's output is the host's)
        // a .npy read whole (the shape is not known before the header is read): magic + version, header length, then the floats
        auto read_npy = [&](const std::string& path, std::vector<float>& out) -> bool {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                err = "qdh row: cannot open " + path;
                return false;
            }
            unsigned char pre[12] = {0};
            in.read(reinterpret_cast<char*>(pre), 10);
            static const unsigned char kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
            if (in.gcount() != 10 || std::memcmp(pre, kMagic, 6) != 0) {
                err = "qdh row: not a .npy file: " + path;
                return false;
            }
            uint64_t hlen = 0, data_at = 0;
            if (pre[6] == 1) {
                hlen = (uint64_t) pre[8] | ((uint64_t) pre[9] << 8);
                data_at = 10 + hlen;
            } else if (pre[6] == 2 || pre[6] == 3) {
                in.read(reinterpret_cast<char*>(pre + 10), 2);
                hlen = (uint64_t) pre[8] | ((uint64_t) pre[9] << 8) | ((uint64_t) pre[10] << 16) | ((uint64_t) pre[11] << 24);
                data_at = 12 + hlen;
            } else {
                err = "qdh row: unknown .npy version in " + path;
                return false;
            }
            in.seekg(0, std::ios::end);
            const uint64_t size = (uint64_t) in.tellg();
            if (size < data_at || (size - data_at) % 4 != 0) {
                err = "qdh row: " + path + " holds " + std::to_string(size) + " bytes, not float32";
                return false;
            }
            in.seekg(static_cast<std::streamoff>(data_at));
            out.resize((size_t) ((size - data_at) / 4));
            in.read(reinterpret_cast<char*>(out.data()), (std::streamsize) out.size() * 4);
            return (uint64_t) in.gcount() == out.size() * 4;
        };
        std::vector<float> W, in_m, out_m, mu, V;
        if (!read_npy(s.supp_W, W) || W.empty()) {
            err = "qdh row: supp_W is empty: " + s.supp_W;
            return false;
        }
        const int64_t din_s = (int64_t) W.size() / Q;
        if (din_s * Q != (int64_t) W.size() || din_s <= H) {
            err = "qdh row: supp_W has " + std::to_string(W.size()) + " elements, not a whole [>= " + std::to_string(H + 1) + "][" + std::to_string(Q) + "]";
            return false;
        }
        pca_d_ = (int) (din_s - H);
        if (!read_npy(s.supp_in_mean, in_m) || in_m.size() != (size_t) din_s || !read_npy(s.supp_out_mean, out_m) || out_m.size() != (size_t) Q ||
            !read_npy(s.supp_pca_mu, mu) || mu.size() != (size_t) D || !read_npy(s.supp_pca_V, V) || V.size() != (size_t) D * pca_d_) {
            err = "qdh row: a supported-map file has the wrong size (W " + std::to_string(W.size()) + ", in_mean " + std::to_string(in_m.size()) +
                  ", out_mean " + std::to_string(out_m.size()) + ", mu " + std::to_string(mu.size()) + ", V " + std::to_string(V.size()) +
                  "; supp_pca_V " + s.supp_pca_V + " (exists: " + (std::ifstream(s.supp_pca_V).good() ? "yes" : "no") + "), pca_d " +
                  std::to_string(pca_d_) + ", D " + std::to_string(D) + ")";
            return false;
        }
        // the supp map takes the device's place of the align map: dense W fp16 [din_s][Q], the supp means
        std::vector<uint16_t> Wh((size_t) W.size());
        for (size_t i = 0; i < W.size(); ++i) Wh[i] = strata::kernels::f16_from_f32(W[i]);
        if (!upload<uint16_t>(&fwd_W_, Wh.data(), Wh.size(), "the supported map", err)) return false;
        fwd_dev_ = kernels::QdhMapDev{};
        fwd_dev_.W = fwd_W_;
        fwd_dev_.din = (int) din_s;
        fwd_dev_.dout = (int) Q;
        fwd_dev_.rank = 0;
        if (!upload<float>(&fwd_in_, in_m.data(), in_m.size(), "the supported map's input mean", err) ||
            !upload<float>(&fwd_out_, out_m.data(), out_m.size(), "the supported map's output mean", err))
            return false;
        fwd_dev_.in_mean = fwd_in_;
        fwd_dev_.out_mean = fwd_out_;
        count((size_t) W.size(), 2);
        count(din_s + Q, 4);
        donor_n_embd_ = D;
        pca_mu_v_ = std::move(mu);
        pca_V_v_ = std::move(V);
        pca_mu_ = pca_mu_v_.data();
        pca_V_ = pca_V_v_.data();
        std::vector<float>().swap(W);
        std::vector<float>().swap(in_m);
        std::vector<float>().swap(out_m);
        // the donor states and the position map
        const std::string spath = s.donor_state_dir + "/state_L" + std::to_string(s.donor_layer) + ".bin";
        const std::string ipath = s.donor_state_dir + "/donor_idx.bin";
        int fd = ::open(spath.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "qdh row: cannot open " + spath;
            return false;
        }
        struct stat sb {};
        if (::fstat(fd, &sb) != 0 || sb.st_size < D * 4) {
            err = "qdh row: " + spath + " is too small for [n_tokens][" + std::to_string(D) + "] float32";
            ::close(fd);
            return false;
        }
        void* mp = ::mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mp == MAP_FAILED) {
            err = "qdh row: cannot map " + spath;
            return false;
        }
        // one shared mapping per state file: the rows that use the same partner layer share it, so the ~307 MiB
        // file is mapped once instead of copied into the heap by every row
        static std::mutex sm_mtx;
        static std::unordered_map<std::string, std::shared_ptr<const strata::kernels::cpu::DonorStateMap>> sm_cache;
        std::shared_ptr<const strata::kernels::cpu::DonorStateMap> sm;
        {
            std::lock_guard<std::mutex> g(sm_mtx);
            auto it = sm_cache.find(spath);
            if (it != sm_cache.end()) sm = it->second;
        }
        if (!sm) {
            auto made = std::make_shared<strata::kernels::cpu::DonorStateMap>();
            made->p = (const uint8_t*) mp;
            made->n = (size_t) sb.st_size;
            sm = made;
            std::lock_guard<std::mutex> g(sm_mtx);
            sm_cache[spath] = sm;
        }
        state_map_ = sm;
        // donor_idx.bin is a raw int32 array (written by tools/qdh/pair_donor.py): read it directly
        {
            int ifd = ::open(ipath.c_str(), O_RDONLY);
            if (ifd < 0) {
                err = "qdh row: cannot open " + ipath;
                return false;
            }
            struct stat isb {};
            ::fstat(ifd, &isb);
            donor_idx_.resize((size_t) (isb.st_size / 4));
            size_t got = 0;
            while (got * 4 < (size_t) isb.st_size) {
                ssize_t r = ::read(ifd, donor_idx_.data() + got, (size_t) isb.st_size - got * 4);
                if (r <= 0) break;
                got += (size_t) r;
            }
            donor_idx_.resize(got / 4);
            ::close(ifd);
        }
        if (!alloc_pinned((void**) &hdpc_, T * (size_t) pca_d_ * 4, "the donor PCA rows (pinned)", err)) return false;
        if (!alloc_zero((void**) &dpc_, T * (size_t) pca_d_ * 4, "the donor PCA rows", err)) return false;
        count(T * (size_t) pca_d_, 4);
    }

    // 4b. baby step 37's single pass: the table input to q, the donor's attention over the translated past, and the per-position
    // table-value dump.  The attention weights are shared by the rows of one donor layer (one upload per partner layer);
    // the table-value dump and its device buffer are shared by all the rows (one mapping, one buffer - every row reads the
    // same positions of the same stream).
    // The single-pass rows (attn_dir) take the table through the per-position dump (pleW_ + ple_map_ below).  A row with the
    // table input but no attention (the live share rows) takes it through fwd_ple_dev_ (uploaded above from the row's own map)
    // and the window's live table values; it must NOT become sp_ or it would open the empty ple_file ("cannot open ;").
    if (!s.fwd_ple_W.empty() && !s.attn_dir.empty()) {
        std::vector<float> W, mean;
        if (!load_npy_f32(s.fwd_ple_W, 2048 * Q, W, err) || !load_npy_f32(s.fwd_ple_mean, 2048, mean, err)) return false;
        if (!upload_half(&pleW_, W, "the table input's map", err)) return false;
        if (!upload<float>(&ple_mean_, mean.data(), 2048, "the table input's mean", err)) return false;
        count((size_t) 2048 * Q, 2);
        count(2048, 4);
        sp_ = true;
    }
    if (!s.attn_dir.empty()) {
        const std::string apath = s.attn_dir + "/attn_L" + std::to_string(s.donor_layer) + ".bin";
        struct AttnW {
            uint16_t *qa = nullptr, *qb = nullptr, *kvw = nullptr, *woa = nullptr, *wob = nullptr;
            float *anorm = nullptr, *qanorm = nullptr, *kvnorm = nullptr, *sinks = nullptr, *freqs = nullptr;
        };
        static std::mutex aw_mtx;
        static std::unordered_map<int64_t, std::shared_ptr<AttnW>> aw_cache;
        std::shared_ptr<AttnW> aw;
        {
            std::lock_guard<std::mutex> g(aw_mtx);
            auto it = aw_cache.find(s.donor_layer);
            if (it != aw_cache.end()) aw = it->second;
        }
        if (!aw) {
            aw = std::make_shared<AttnW>();
            // the file (tools/qdh/extract_attn.py): u32 magic 'SATN', u32 version, two i32 donor layer (16 bytes), then the fp16 blobs
            // q_a [5120][1280], q_b [1280][32768], kv [5120][512], wo_a [4096][8192], wo_b [8192][5120], then the fp32
            // attn_norm [5120], q_a_norm [1280], kv_a_norm [512], sinks [64]
            std::ifstream f(apath, std::ios::binary);
            if (!f) {
                err = "qdh row: cannot open " + apath;
                return false;
            }
            std::vector<uint8_t> blob((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            const size_t h16 = (size_t) (5120 * 1280 + 1280 * 32768 + 5120 * 512 + 4096 * 8192 + 8192 * 5120);
            const size_t h32 = (size_t) (5120 + 1280 + 512 + 64);
            if (blob.size() < 16 + h16 * 2 + h32 * 4 || blob[0] != 'S' || blob[1] != 'A' || blob[2] != 'T' || blob[3] != 'N') {
                err = "qdh row: " + apath + " is not an attn file (SATN)";
                return false;
            }
            const uint8_t* p = blob.data() + 16;   // magic + version, layer, layer
            auto up16 = [&](uint16_t** dev, size_t n, const char* what) {
                if (!alloc_zero((void**) dev, n * 2, what, err)) return false;
                if (cudaMemcpy(*dev, p, n * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = std::string("qdh row: uploading ") + what + " failed";
                    return false;
                }
                p += n * 2;
                return true;
            };
            auto up32 = [&](float** dev, size_t n, const char* what) {
                if (!alloc_zero((void**) dev, n * 4, what, err)) return false;
                if (cudaMemcpy(*dev, p, n * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = std::string("qdh row: uploading ") + what + " failed";
                    return false;
                }
                p += n * 4;
                return true;
            };
            if (!up16(&aw->qa, (size_t) 5120 * 1280, "the donor attention q_a") || !up16(&aw->qb, (size_t) 1280 * 32768, "the donor attention q_b") ||
                !up16(&aw->kvw, (size_t) 5120 * 512, "the donor attention kv") || !up16(&aw->woa, (size_t) 4096 * 8192, "the donor attention wo_a") ||
                !up16(&aw->wob, (size_t) 8192 * 5120, "the donor attention wo_b") || !up32(&aw->anorm, 5120, "the donor attention norm") ||
                !up32(&aw->qanorm, 1280, "the donor attention q_a norm") || !up32(&aw->kvnorm, 512, "the donor attention kv norm") ||
                !up32(&aw->sinks, 64, "the donor attention sinks"))
                return false;
            std::vector<float> fr(32);
            for (int k = 0; k < 32; ++k) fr[k] = (float) (1.0 / std::pow(10000.0, 2.0 * k / 64.0));
            if (!upload<float>(&aw->freqs, fr.data(), 32, "the rope frequencies", err)) return false;
            std::lock_guard<std::mutex> g(aw_mtx);
            aw_cache[s.donor_layer] = aw;
        }
        qa_ = aw->qa; qb_ = aw->qb; kvw_ = aw->kvw; woa_ = aw->woa; wob_ = aw->wob;
        anorm_ = aw->anorm; qanorm_ = aw->qanorm; kvnorm_ = aw->kvnorm; sinks_ = aw->sinks; freqs_ = aw->freqs;
        count((size_t) (5120 * 1280 + 1280 * 32768 + 5120 * 512 + 4096 * 8192 + 8192 * 5120) * 2 + (5120 + 1280 + 512 + 64 + 32) * 4, 1);
        sp_ = true;
    }
    if (sp_) {
        if (!alloc_zero((void**) &qring_, 256 * (size_t) 32768 * 2, "the translated-state ring", err) ||
            !alloc_zero((void**) &kring_, 256 * 512 * 2, "the kv ring", err) ||
            !alloc_zero((void**) &attn_o_, (size_t) std::min<int64_t>(T, 512) * 32768 * 4, "the attention output scratch", err) ||
            !alloc_zero((void**) &sp_xn_, 128 * (size_t) 5120 * 4, "the single-pass xn scratch", err) ||
            !alloc_zero((void**) &sp_u_, 128 * 1280 * 4, "the single-pass u scratch", err) ||
            !alloc_zero((void**) &sp_kk_, 128 * 512 * 4, "the single-pass kk scratch", err) ||
            !alloc_zero((void**) &sp_oa_, 128 * 8192 * 4, "the single-pass oa scratch", err))
            return false;
        count(256 * 32768 * 2 + 256 * 512 * 2 + (size_t) std::min<int64_t>(T, 512) * 32768 * 4 + 128 * (5120 + 1280 + 512 + 8192) * 4, 1);
        // the table-value dump: one mapping and one device buffer for all the rows (they read the same positions)
        if (!ple_map_) {
            static std::mutex pm_mtx;
            static std::unordered_map<std::string, std::pair<const float*, size_t>> pm_cache;
            static float* g_dple = nullptr;
            std::lock_guard<std::mutex> g(pm_mtx);
            auto it = pm_cache.find(s.ple_file);
            if (it == pm_cache.end()) {
                int fd = ::open(s.ple_file.c_str(), O_RDONLY);
                if (fd < 0) {
                    err = "qdh row: cannot open " + s.ple_file;
                    return false;
                }
                struct stat sb {};
                if (::fstat(fd, &sb) != 0 || sb.st_size < (off_t) (2048 * 4)) {
                    err = "qdh row: " + s.ple_file + " is too small for [n_pos][2048] float32";
                    ::close(fd);
                    return false;
                }
                void* mp = ::mmap(nullptr, (size_t) sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
                ::close(fd);
                if (mp == MAP_FAILED) {
                    err = "qdh row: cannot map " + s.ple_file;
                    return false;
                }
                if (!g_dple) {
                    if (cudaMalloc(&g_dple, (size_t) T * 2048 * 4) != cudaSuccess || cudaMemset(g_dple, 0, (size_t) T * 2048 * 4) != cudaSuccess) {
                        (void) cudaGetLastError();
                        err = "qdh row: the shared table-value buffer failed";
                        return false;
                    }
                }
                pm_cache[s.ple_file] = {(const float*) mp, (size_t) sb.st_size / (2048 * 4)};
                it = pm_cache.find(s.ple_file);
            }
            ple_map_ = it->second.first;
            ple_rows_ = it->second.second;
            dple_ = g_dple;
        } else {
            dple_ = dple_ ? dple_ : nullptr;   // set above on the first row; the rows share it
        }
        if (!dple_) {
            err = "qdh row: the shared table-value buffer is missing";
            return false;
        }
        // the pinned staging for the table values, allocated here (before any graph capture) and shared by the rows
        {
            static std::mutex ph_mtx;
            static float* g_hple = nullptr;
            static size_t g_hple_n = 0;
            std::lock_guard<std::mutex> g(ph_mtx);
            if (g_hple_n < (size_t) T) {
                if (cudaHostAlloc((void**) &g_hple, (size_t) T * 2048 * 4, cudaHostAllocDefault) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "qdh row: the table-value staging buffer failed";
                    return false;
                }
                std::memset(g_hple, 0, (size_t) T * 2048 * 4);
                g_hple_n = (size_t) T;
            }
            hple_ = g_hple;
        }
    }

    // 5. the per-window scratch and the row buffers (max_t rows)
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
    if (pool) {   // the skip flags (device); the pinned host buffers (not VRAM) below
        if (!alloc_zero((void**) &skip_, T * 4, "the skip flags", err)) return false;
        count(T, 4);
        const size_t Ks = (size_t) K, Qs = (size_t) Q;
        if (!alloc_pinned(reinterpret_cast<void**>(&hq_), T * Qs * 4, "the donor input q", err) ||
            !alloc_pinned(reinterpret_cast<void**>(&hye_), T * Qs * 4, "the donor expert outputs", err) ||
            !alloc_pinned(reinterpret_cast<void**>(&hpick_), T * Ks * 4, "the picks", err) ||
            !alloc_pinned(reinterpret_cast<void**>(&hw_), T * Ks * 4, "the pick weights", err) ||
            !alloc_pinned(reinterpret_cast<void**>(&hskip_), T * 4, "the skip flags (host)", err))
            return false;
        pinned = T * Qs * 4 * 2 + T * Ks * 4 * 2 + T * 4;
        nact_.assign(T * strata::kernels::cpu::kNativeActBytes, 0);
        tmp_.assign(T * Ks * Qs, 0.0f);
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

    standin_ = s.standin == 1 && router_;
    standin_floor_ = (int) s.standin_floor;
    standin_edge_ = (float) s.standin_edge;
    standin_budget_ = (float) s.standin_budget;
    standin_wmax_ = (float) s.standin_wmax;
    standins_ = standin_exact_ = 0;
    {
        const char* w = std::getenv("STRATA_QDH_DONOR_WHEN");
        only_looping_ = pool_ && s.share_conf != 0 && !(w != nullptr && std::strcmp(w, "always") == 0);   // default: looping
        idle_ = only_looping_;
    }
    {
        const char* e = std::getenv("STRATA_QDH_READAHEAD");
        ahead_on_ = pool_ && e != nullptr && (std::strcmp(e, "1") == 0 || std::strcmp(e, "log") == 0);
        ahead_read_ = ahead_on_ && std::strcmp(e, "1") == 0;
        if (ahead_on_) ahead_.configure((int) NE_);
    }
    if (standin_ && !alloc_pinned(reinterpret_cast<void**>(&hlog_), T * (size_t) NE * 4, "the donor router logits (host)", err)) return false;
    share_conf_ = s.share_conf == 1;
    min_donor_ = (int) s.min_donor;
    lag_ = s.shuffle_lag > 0 ? (int) std::max<int64_t>(s.shuffle_lag, (int64_t) T) : 0;
    if (lag_ > 0 && (!alloc_zero((void**) &ring_, (size_t) 2 * lag_ * (size_t) H_ * 4, "the shuffled control's ring", err) ||
                     !alloc_zero((void**) &ring_at_, 4, "the shuffled control's position", err)))
        return false;
    if (min_donor_ > 0 || lag_ > 0) std::fprintf(stderr, "strata qdh: layer %lld: at least %d donor picks; shuffled control lag %d\n", (long long) host_layer_, min_donor_, lag_);
    if (share_conf_ && (!alloc_zero((void**) &share_, T * 4, "the row shares", err) || !alloc_zero((void**) &usual_, 33 * 4, "the usual weights", err) ||
                        !alloc_zero((void**) &nbuf_, T * 4, "the picks won", err) || !alloc_zero((void**) &trace_, 16 * 4, "the share trace", err) ||
                        !alloc_zero((void**) &force_, 4, "the detector flag", err)))
        return false;
    if (share_conf_) {
        const char* sr = std::getenv("STRATA_QDH_STANDIN_RANK");
        standin_combined_ = !(sr != nullptr && sr[0] == '0');
        const size_t TK = T * (size_t) K_;
        if (!alloc_zero((void**) &crank_, TK * 4, "the combined ranks", err) || !alloc_zero((void**) &cweight_, TK * 4, "the combined weights", err) ||
            !alloc_pinned((void**) &hcrank_, TK * 4, "the combined ranks (host)", err) ||
            !alloc_pinned((void**) &hcweight_, TK * 4, "the combined weights (host)", err))
            return false;
        if (standin_)
            std::fprintf(stderr, "strata qdh: stand-ins rank a pick by %s\n",
                         standin_combined_ ? "the combined list of all experts that run" : "the donor's own picks");
    }
    for (int i = 0; i < 16; ++i) tlast_[i] = llast_[i] = 0;

    // 6. the per-row weights: the spec's weight on every row (set_weights overwrites them between windows)
    const std::vector<float> g0(T, gated_ ? 0.0f : s.weight);   // a gated row starts off (its gate starts off)
    if (cudaMemcpy(g_, g0.data(), g0.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "qdh row: writing the row weights failed";
        release();
        return false;
    }

    // 7. the dump: the first spec.dump_rows rows of this layer, when STRATA_QDH_ROW_DUMP is set (its file is <path>.L<layer>.decode:
    // a spec's rows are on different layers, and one file per row keeps the loop rows' dumps apart; baby step 27)
    const char* dump_env = std::getenv("STRATA_QDH_ROW_DUMP");
    dump_path_ = dump_env != nullptr && dump_env[0] != '\0' ? std::string(dump_env) + ".L" + std::to_string(s.host_layer) + ".decode" : std::string();
    dump_slots_ = dump_path_.empty() ? 0 : s.dump_rows;
    dump_written_ = 0;
    if (!dump_path_.empty()) {
        const size_t S = (size_t) dump_slots_;
        if (!alloc_zero((void**) &dump_x_, S * (size_t) H * 4, "the dump (x)", err) ||
            !alloc_zero((void**) &dump_r_, S * (size_t) H * 4, "the dump (routed)", err) ||
            !alloc_zero((void**) &dump_y_, S * (size_t) H * 4, "the dump (y)", err) ||
            !alloc_zero((void**) &dump_w_, S * (size_t) K * 4, "the dump (weights)", err) ||
            !alloc_zero((void**) &dump_pick_, S * (size_t) K * 4, "the dump (picks)", err) ||
            !alloc_zero((void**) &dump_n_, sizeof(uint32_t), "the dump counter", err)) {
            release();
            return false;
        }
        count(S * (size_t) (3 * H), 4);
        count(S * (size_t) (2 * K), 4);
        count(1, 4);
    }
    device_bytes_ = bytes;
    host_bytes_ = pinned;
    picks_host_ = hits_ = misses_ = skipped_host_ = 0;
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
    a.fwd_ple = fwd_ple_dev_;
    a.fwd_eng = fwd_eng_dev_;
    a.gate = gate_;
    a.up = up_;
    a.down = down_;
    a.slot_of = pool_ ? nullptr : slot_of_;   // a pool row's misses are decided on the host
    a.router = router_ ? router_w_ : nullptr;
    a.renorm = renorm_;
    a.min_prob = min_prob_;
    a.map_score = map_score_;
    a.skip = skip_ != nullptr ? skip_ + tb : nullptr;
    a.hist = nullptr;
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
    a.dpc = pca_d_ > 0 ? dpc_ + tb * (size_t) pca_d_ : nullptr;
    a.pca_d = pca_d_;
    if (share_conf_) {
        a.share = share_ + tb;
        a.crank = crank_ + tb * (size_t) K_;
        a.cweight = cweight_ + tb * (size_t) K_;
        a.usual = usual_;
        a.nbuf = nbuf_ + tb;
        a.trace = trace_;
        a.force = force_;
        a.min_donor = min_donor_;
        const char* lo = std::getenv("STRATA_QDH_DONOR_WHEN");
        a.loop_only = lo != nullptr && std::strcmp(lo, "looping") == 0;
    }
    a.ring = ring_;
    a.ring_at = ring_at_;
    a.lag = lag_;
    // baby step 37's single pass
    a.ple = sp_ ? dple_ + (size_t) tb * 2048 : nullptr;
    a.pleW = sp_ ? pleW_ : nullptr;
    a.ple_mean = sp_ ? ple_mean_ : nullptr;
    if (sp_) {
        a.attn.q_a = qa_; a.attn.q_b = qb_; a.attn.kv = kvw_; a.attn.wo_a = woa_; a.attn.wo_b = wob_;
        a.attn.attn_norm = anorm_; a.attn.q_a_norm = qanorm_; a.attn.kv_a_norm = kvnorm_; a.attn.sinks = sinks_;
        a.qring = qring_; a.kring = kring_; a.freqs = freqs_;
        a.attn_o = attn_o_;   // chunk-local scratch (launch_single_pass chunks the window at 512 rows)
        a.attn.xn = sp_xn_; a.attn.u = sp_u_; a.attn.kk = sp_kk_; a.attn.oa = sp_oa_;   // step 41's chunk-local scratch
    }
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

void DecodeRow::pre_launch(int64_t tb, int n, const float* x_tb, int64_t pos0, void* stream, const float* host_w, int KH, const float* ple_tb) {
    if (idle_) return;   // donor only while looping, and the detector is quiet
    if (!open_ || !pool_ || pool_off_ || n <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t Q = (size_t) Q_, K = (size_t) K_, N = (size_t) n, t0 = (size_t) tb;
    if (pca_d_ > 0) {
        // baby step 27's supported map: gather the donor's own state at the window's positions and project it to the PCA basis
        // (host, fp32), then copy the coordinates to the device before the row's launches read them.
        const size_t D = (size_t) donor_n_embd_, P = (size_t) pca_d_;
        for (size_t t = 0; t < N; ++t) {
            const int64_t pos = pos0 + tb + (int64_t) t;
            float* dst = hdpc_ + (t0 + t) * P;
            const int32_t j = (pos >= 0 && pos < (int64_t) donor_idx_.size()) ? donor_idx_[(size_t) pos] : -1;
            if (j < 0 || (size_t) j >= state_map_->n / (D * 4)) {
                std::fill(dst, dst + P, 0.0f);
                continue;
            }
            const float* srow = (const float*) state_map_->p + (size_t) j * D;
            std::fill(dst, dst + P, 0.0f);
            for (size_t d = 0; d < D; ++d) {
                const float xs = srow[d] - pca_mu_[d];
                const float* v = pca_V_ + d * P;
                for (size_t p = 0; p < P; ++p) dst[p] += xs * v[p];
            }
        }
        (void) cudaMemcpyAsync(dpc_ + t0 * P, hdpc_ + t0 * P, N * P * 4, cudaMemcpyHostToDevice, st);
    }
    kernels::QdhRowArgs pa = args(x_tb, nullptr, nullptr, tb, n);
    if (!sp_) {   // the live table values of this window's tokens
        if (fwd_ple_dev_.W != nullptr && ple_tb == nullptr) {   // the fit's means assume both inputs: never run it with one
            std::fprintf(stderr, "strata qdh: the forward map needs the n-gram table values and this pass has none\n");
            std::abort();
        }
        pa.ple = ple_tb;
    } else {
        // baby step 37: the token's Qwen table values at the window's positions (the offline dump, one row per position;
        // zero where the dump has no row), copied to the shared device buffer before the row's launches read them.
        // (hple_ was allocated in open(), before any graph capture; cudaHostAlloc inside a capture fails.)
        const size_t PL = 2048;
        float* hple = hple_;
        for (size_t t = 0; t < N; ++t) {
            const int64_t pos = pos0 + tb + (int64_t) t;
            float* dst = hple + (t0 + t) * PL;
            if (pos >= 0 && (size_t) pos < ple_rows_) std::memcpy(dst, ple_map_ + (size_t) pos * PL, PL * 4);
            else std::fill(dst, dst + PL, 0.0f);
        }
        (void) cudaMemcpyAsync(dple_ + t0 * PL, hple + t0 * PL, N * PL * 4, cudaMemcpyHostToDevice, st);
        pa.pos0 = pos0 + tb;   // the rings and the rope are indexed by absolute position
    }
    if (fwd_eng_dev_.W != nullptr) {   // the pinned rows are filled before this point of the stream runs (with the table rows)
        const size_t D = (size_t) fwd_eng_dev_.din;
        (void) cudaMemcpyAsync(eng_ + t0 * D, engram_feed_rows() + t0 * D, N * D * sizeof(float), cudaMemcpyHostToDevice, st);
        pa.eng = eng_ + t0 * D;
    }
    pa.host_w = host_w;
    pa.KH = KH;
    kernels::qdh_row_pre(pa, stream);
    // the device part's results to the host, in stream order (the host reads them after the doorbell wait)
    (void) cudaMemcpyAsync(hq_ + t0 * Q, q_ + t0 * Q, N * Q * 4, cudaMemcpyDeviceToHost, st);
    (void) cudaMemcpyAsync(hpick_ + t0 * K, pick_ + t0 * K, N * K * 4, cudaMemcpyDeviceToHost, st);
    (void) cudaMemcpyAsync(hw_ + t0 * K, wpick_ + t0 * K, N * K * 4, cudaMemcpyDeviceToHost, st);
    if (share_conf_ && pa.share != nullptr && host_w != nullptr) {
        (void) cudaMemcpyAsync(hcrank_ + t0 * K, crank_ + t0 * K, N * K * 4, cudaMemcpyDeviceToHost, st);
        (void) cudaMemcpyAsync(hcweight_ + t0 * K, cweight_ + t0 * K, N * K * 4, cudaMemcpyDeviceToHost, st);
    }
    (void) cudaMemcpyAsync(hskip_ + t0, skip_ + t0, N * 4, cudaMemcpyDeviceToHost, st);
    if (standin_) (void) cudaMemcpyAsync(hlog_ + t0 * (size_t) NE_, logits_ + t0 * (size_t) NE_, N * (size_t) NE_ * 4, cudaMemcpyDeviceToHost, st);
}

void DecodeRow::post_launch(int64_t tb, int n, const float* x_tb, float* bo_tb, const float* routed_tb, void* stream) {
    if (!open_ || !pool_ || pool_off_ || idle_ || n <= 0) return;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const size_t Q = (size_t) Q_, N = (size_t) n, t0 = (size_t) tb;
    (void) cudaMemcpyAsync(ye_ + t0 * Q, hye_ + t0 * Q, N * Q * 4, cudaMemcpyHostToDevice, st);
    // share_conf: a row none of whose winning picks were in RAM adds nothing (set by host_hop)
    if (share_conf_) (void) cudaMemcpyAsync(skip_ + t0, hskip_ + t0, N * 4, cudaMemcpyHostToDevice, st);
    kernels::qdh_row_post(args(x_tb, bo_tb, routed_tb, tb, n), stream);
}

void DecodeRow::gate_window(double sig, int64_t rows) {
    if (!open_ || !gated_ || pool_off_) return;
    if (!demand_gate_.observe(sig, rows)) return;
    std::string err;
    if (!set_weights(std::vector<float>((size_t) max_t_, demand_gate_.on() ? weight_ : 0.0f), err))
        std::fprintf(stderr, "strata qdh: the demand gate on layer %lld could not write its state (%s)\n", (long long) host_layer_, err.c_str());
}

void DecodeRow::pool_fail(const char* why) {
    std::fprintf(stderr, "strata qdh: the donor pool on layer %lld is off (%s); the decode row is off\n", (long long) host_layer_, why);
    pool_off_ = true;
    std::string err;
    set_weights(std::vector<float>((size_t) max_t_, 0.0f), err);   // g = 0: the row adds nothing from now on
}

void DecodeRow::host_hop(int64_t tb, int n) {
    std::vector<int32_t> picked_now;
    if (!open_ || !pool_ || pool_off_ || n <= 0) return;
    if (idle_) return;
    if (gated_ && !demand_gate_.on()) return;   // demand gate off: no CPU compute, no SSD read (g is 0, so the device side adds nothing)
    strata::kernels::cpu::ExpertPool* pool = g_host_pool;
    if (pool == nullptr) {
        pool_fail("no host expert pool");
        return;
    }
    using strata::kernels::cpu::ExpertJobMulti;
    const size_t Q = (size_t) Q_, K = (size_t) K_, t0 = (size_t) tb;
    const strata::kernels::cpu::NativeFmt& fmt = src_->native_format();
    // the outputs of these rows start at zero: a skipped row or a row with no computed pick stays zero
    std::fill(hye_ + t0 * Q, hye_ + (t0 + (size_t) n) * Q, 0.0f);
    struct PickRef {
        int r;
        int k;
        float w;
    };
    std::vector<float> done((size_t) n, 0.0f);   // the weight computed per row
    std::map<int64_t, std::vector<PickRef>> by_e;   // the picks of the window, by donor expert
    // the donor experts' VRAM slots (donor_slots.hpp): a pick in a slot is computed on the card, the others here on the CPU
    DonorSlots* const slots = DonorSlots::get();
    for (int r = 0; r < n; ++r) {
        const size_t t = t0 + (size_t) r;
        if (hskip_[t] != 0) {
            ++skipped_host_;
            continue;
        }
        strata::kernels::cpu::native_quant_act(fmt, hq_ + t * Q, nact_.data() + (size_t) r * strata::kernels::cpu::kNativeActBytes);
        std::vector<int32_t> taken(hpick_ + t * K, hpick_ + t * K + K);   // the row's picks, then the stand-ins taken
        for (size_t k = 0; k < K; ++k) {
            const float w = hw_[t * K + k];
            int64_t e = hpick_[t * K + k];
            if (w == 0.0f || e < 0 || e >= NE_) continue;
            ++picks_host_;
            if (slots) slots->note(donor_layer_, e);
            if (ahead_on_) picked_now.push_back((int32_t) e);   // the router's own pick, before any stand-in
            if (standin_ && !tier_->resident(tier_row_, e) && !(slots && slots->slot(donor_layer_, e) >= 0)) {   // the k-th strongest pick (k from 0) is not in RAM
                tier_->request(tier_row_, e, src_);             // it is still read for later windows
                const float* score = hlog_ + t * (size_t) NE_;
                const bool comb = standin_combined_ && share_conf_;
                const int rank = comb ? (int) hcrank_[t * K + k] : (int) k;   // the pick's place among all experts that run
                const float mix = comb ? hcweight_[t * K + k] : w;            // its weight there (w: among the donor's picks)
                int64_t sub = -1;
                if (rank >= standin_floor_ - 1 && (standin_wmax_ == 0.0f || mix < standin_wmax_))
                    sub = tier_->best_resident(tier_row_, score, NE_, taken.data(), taken.size());
                if (sub >= 0) {
                    const float gap = score[e] - score[sub];
                    if (!(rank >= standin_floor_ ? mix * gap <= standin_budget_ : gap <= standin_edge_)) sub = -1;
                }
                if (sub >= 0) {
                    ++standins_;
                    taken.push_back((int32_t) sub);
                    e = sub;
                } else {
                    ++standin_exact_;
                }
            }
            by_e[e].push_back(PickRef{r, (int) k, w});
        }
    }
    if (ahead_on_ && !picked_now.empty()) {   // learn this window's picks and read the predicted next ones; no donor picks, no reads
        for (int32_t e : ahead_.observe(picked_now.data(), picked_now.size()))
            if (ahead_read_ && !(slots && slots->slot(donor_layer_, e) >= 0)) tier_->request(tier_row_, e, src_);
    }
    // the host's tiers: a pick in a card slot runs on the card, one in RAM on the CPU, and one in neither is read now and computed
    // in this window too.  Nothing is left out for being on the drive.
    struct Job {
        std::shared_ptr<const DonorBlob> blob;
        std::vector<PickRef> picks;
        int64_t expert = -1;
    };
    std::vector<Job> jobs;
    std::vector<DonorGpuPick> gpu;
    std::vector<std::pair<int64_t, PickRef>> gpu_ref;   // the card's picks: their expert, row and rank
    if (slots && n <= kDonorRows)   // the card path takes the small (live) windows; a larger window is computed on the CPU
        for (auto it = by_e.begin(); it != by_e.end();) {
            const int s = slots->slot(donor_layer_, it->first);
            if (s < 0 || std::any_of(it->second.begin(), it->second.end(), [](const PickRef& p) { return p.k >= kDonorK; })) {
                ++it;
                continue;
            }
            for (const PickRef& p : it->second) {
                gpu.push_back(DonorGpuPick{s, p.r, p.k, tmp_.data() + ((size_t) p.r * K + (size_t) p.k) * Q});
                gpu_ref.push_back({it->first, p});
            }
            it = by_e.erase(it);
        }
    const bool on_card = !gpu.empty() && slots->launch(fmt.gu_type, fmt.d_type, fmt.up_off, fmt.down_off, (int) Q, (int) F_,
                                                       hq_ + t0 * Q, n, gpu);
    if (!on_card)
        for (const auto& g : gpu_ref) by_e[g.first].push_back(g.second);
    // the CPU experts in groups of at most the pool's cap: the group's missing blobs are read side by side, then computed and added
    // into the rows' outputs, and let go (a large window never holds more than one group's blobs beyond the tier)
    std::vector<std::pair<int64_t, const std::vector<PickRef>*>> todo;
    for (const auto& kv : by_e) todo.push_back({kv.first, &kv.second});
    const size_t cap = (size_t) strata::kernels::cpu::ExpertPool::kMaxSplitMulti;   // a copy: the class constant is not defined out of line
    for (size_t g0 = 0; g0 < todo.size(); g0 += cap) {
        const size_t gn = std::min(cap, todo.size() - g0);
        std::vector<std::shared_ptr<const DonorBlob>> blobs(gn);
        std::vector<std::pair<size_t, std::future<std::shared_ptr<const DonorBlob>>>> reads;
        for (size_t i = 0; i < gn; ++i) {
            const int64_t e = todo[g0 + i].first;
            const size_t np = todo[g0 + i].second->size();
            if (tier_->resident(tier_row_, e)) {
                blobs[i] = tier_->get(tier_row_, e);
                if (blobs[i]) { hits_ += np; continue; }
            }
            misses_ += np;
            reads.push_back({i, std::async(std::launch::async, [this, e] { return tier_->fetch(tier_row_, e, src_); })});
        }
        for (auto& rd : reads) blobs[rd.first] = rd.second.get();
        std::vector<ExpertJobMulti> ej;
        std::vector<std::pair<size_t, size_t>> chunk_range;   // (job, first pick) per ej
        const size_t j0 = jobs.size();
        for (size_t i = 0; i < gn; ++i)
            if (blobs[i]) jobs.push_back(Job{blobs[i], *todo[g0 + i].second, todo[g0 + i].first});
        for (size_t ji = j0; ji < jobs.size(); ++ji) {
            const auto& pk = jobs[ji].picks;
            for (size_t from = 0; from < pk.size(); from += strata::kernels::cpu::MAXT) {
                const size_t cnt = std::min<size_t>(strata::kernels::cpu::MAXT, pk.size() - from);
                ExpertJobMulti j;
                j.blob = jobs[ji].blob->data;
                j.nt = (int) cnt;
                for (size_t i = 0; i < cnt; ++i) {
                    const PickRef& p = pk[from + i];
                    j.nact[i] = nact_.data() + (size_t) p.r * strata::kernels::cpu::kNativeActBytes;
                    j.out[i] = tmp_.data() + ((size_t) p.r * K + (size_t) p.k) * Q;
                }
                ej.push_back(j);
                chunk_range.push_back({ji, from});
            }
        }
        for (size_t i0 = 0; i0 < ej.size(); i0 += cap) {
            const int cnt = (int) std::min<size_t>(cap, ej.size() - i0);
            pool->run_split_multi_native(fmt, ej.data() + i0, cnt);
        }
        // the weighted sum of the computed picks into the rows' outputs (each pick of each row is in exactly one chunk)
        for (size_t c = 0; c < ej.size(); ++c) {
            const auto& pk = jobs[chunk_range[c].first].picks;
            for (size_t i = 0; i < (size_t) ej[c].nt; ++i) {
                const PickRef& p = pk[chunk_range[c].second + i];
                const float* o = tmp_.data() + ((size_t) p.r * K + (size_t) p.k) * Q;
                float* y = hye_ + (t0 + (size_t) p.r) * Q;
                for (size_t j = 0; j < Q; ++j) y[j] += p.w * o[j];
                done[(size_t) p.r] += p.w;
            }
        }
        // the blobs the card slots could take stay (as many as can be copied this window, the most picked first); the tier
        // keeps what it has room for of the rest
        const size_t room = slots ? (size_t) std::max(0, slots->copies_free()) : 0;
        std::vector<size_t> held;
        for (size_t ji = 0; ji < jobs.size(); ++ji)
            if (jobs[ji].blob && room > 0 && slots->choose(donor_layer_, jobs[ji].expert) >= 0) held.push_back(ji);
        std::stable_sort(held.begin(), held.end(), [&jobs](size_t a, size_t b) { return jobs[a].picks.size() > jobs[b].picks.size(); });
        if (held.size() > room) held.resize(room);
        for (size_t ji = 0; ji < jobs.size(); ++ji)
            if (std::find(held.begin(), held.end(), ji) == held.end()) jobs[ji].blob.reset();
    }
    // the card's picks (the CPU pool ran beside them); if they did not finish, those picks add nothing in this window
    if (on_card && slots->finish()) {
        for (const auto& g : gpu_ref) {
            const PickRef& p = g.second;
            const float* o = tmp_.data() + ((size_t) p.r * K + (size_t) p.k) * Q;
            float* y = hye_ + (t0 + (size_t) p.r) * Q;
            for (size_t j = 0; j < Q; ++j) y[j] += p.w * o[j];
            done[(size_t) p.r] += p.w;
        }
    }
    // the slots' swaps: the most used experts of this window that are in RAM and not in a slot take the coldest slots
    if (slots) {
        for (int room = slots->copies_free(); room > 0; --room) {
            const Job* best = nullptr;
            int64_t be = -1;
            int bs = -1;
            for (const Job& jb : jobs) {
                if (best != nullptr && jb.picks.size() <= best->picks.size()) continue;
                const int s = slots->choose(donor_layer_, jb.expert);
                if (s >= 0 && jb.blob) { best = &jb; be = jb.expert; bs = s; }
            }
            if (best == nullptr) break;
            slots->admit(bs, donor_layer_, be, best->blob, fmt.bytes);
        }
        slots->decay();
    }
    if (share_conf_) {
        for (int r = 0; r < n; ++r) {
            const float d = done[(size_t) r];
            if (d <= 0.0f) {
                hskip_[t0 + (size_t) r] = 1;
                continue;
            }
            float* y = hye_ + (t0 + (size_t) r) * Q;
            for (size_t j = 0; j < Q; ++j) y[j] /= d;
        }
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
    // share_conf: a running line for whoever watches the log, at most every 5 seconds (a display interval)
    if (open_ && share_conf_) {
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        uint32_t tr[16] = {0};
        if (now - live_at_ >= 5.0 && cudaMemcpy(tr, trace_, sizeof tr, cudaMemcpyDeviceToHost) == cudaSuccess) {
            unsigned long long rows = 0, picks = 0;
            for (int i = 0; i <= 8; ++i) { rows += tr[i] - llast_[i]; picks += (unsigned long long) (tr[i] - llast_[i]) * i; }
            const double kept = (double) (tr[15] - llast_[15]);   // the host experts that ran (all of them, except on hand-off)
            if (rows > 0)
                std::fprintf(stderr, "strata qdh live: layer %lld experts per token: DeepSeek %.2f, Qwen %.2f (DeepSeek %.0f%% of them), weight share %.1f%%, up %u down %u, detector rows %u, stand-ins %llu (left out %llu)\n",
                             (long long) host_layer_, (double) picks / (double) rows, kept / (double) rows, 100.0 * (double) picks / ((double) picks + kept),
                             (tr[14] - llast_[14]) / 100.0 / (double) rows, tr[9] - llast_[9], tr[10] - llast_[10], tr[13] - llast_[13], (unsigned long long) standins_, (unsigned long long) standin_exact_);
            if (ahead_on_ && rows > 0) {
                const DonorReadahead::Counters& ac = ahead_.counters();
                std::fprintf(stderr, "strata qdh readahead: layer %lld picked %llu, predicted %llu, new %llu, of those predicted %llu, guesses %llu\n",
                             (long long) host_layer_, (unsigned long long) ac.picked, (unsigned long long) ac.predicted,
                             (unsigned long long) ac.fresh, (unsigned long long) ac.fresh_hit, (unsigned long long) ac.guesses);
            }
            for (int i = 0; i < 16; ++i) llast_[i] = tr[i];
            live_at_ = now;
        }
    }
    if (!open_ || dump_n_ == nullptr || dump_slots_ == 0 || dump_failed_ || dump_written_ >= (uint32_t) dump_slots_) return;
    uint32_t taken = 0;
    if (cudaMemcpy(&taken, dump_n_, sizeof taken, cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const uint32_t have = taken < (uint32_t) dump_slots_ ? taken : (uint32_t) dump_slots_;   // the counter may pass the slots; they are not kept
    if (have > dump_written_) copy_dump_out(have);
}

void DecodeRow::set_fired(bool fired, void* stream) {
    idle_ = only_looping_ && !fired;
    if (open_ && share_conf_) (void) cudaMemsetAsync(force_, fired ? 1 : 0, 4, static_cast<cudaStream_t>(stream));
}

std::string DecodeRow::report() {
    if (const DonorSlots* sl = DonorSlots::get(); sl != nullptr && pool_) {
        const auto s = sl->stats();
        std::fprintf(stderr, "strata qdh: donor slots: %d of %d filled, %llu picks on the card, %llu copies in, %llu evictions; "
                             "host layer %lld: %llu picks on the CPU\n",
                     s.filled, s.slots, (unsigned long long) s.gpu_picks, (unsigned long long) s.copies, (unsigned long long) s.evictions,
                     (long long) host_layer_, (unsigned long long) hits_);
    }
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
    if (standin_) {
        char xb[200];
        std::snprintf(xb, sizeof xb, "strata qdh standin: layer %lld since open: missed picks replaced %llu, left out %llu\n",
                      (long long) host_layer_, (unsigned long long) standins_, (unsigned long long) standin_exact_);
        out += xb;
    }
    uint32_t tr[16] = {0};
    if (share_conf_ && cudaMemcpy(tr, trace_, sizeof tr, cudaMemcpyDeviceToHost) == cudaSuccess) {
        uint32_t d[16];
        for (int i = 0; i < 16; ++i) { d[i] = tr[i] - tlast_[i]; tlast_[i] = tr[i]; }
        unsigned long long rows = 0, picks = 0;
        for (int i = 0; i <= 8; ++i) { rows += d[i]; picks += (unsigned long long) d[i] * i; }
        char sb[512];
        std::snprintf(sb, sizeof sb,
                      "strata qdh share: layer %lld rows %llu donor picks %llu rows by picks 0..6 %u %u %u %u %u %u %u up %u down %u same %u "
                      "detector rows %u mean share %.4f\n",
                      (long long) host_layer_, rows, picks, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[9], d[10], d[11], d[13],
                      rows ? d[14] / 10000.0 / (double) rows : 0.0);
        out += sb;
    }
    if (gated_) {   // the demand gate: windows and rows on / off, switches, the mean signal in each state (since open)
        const DemandGate::Counters& gc = demand_gate_.counters();
        const DemandGateParams& gp = demand_gate_.params();
        char gb[420];
        std::snprintf(gb, sizeof gb,
                      "strata qdh gate: layer %lld (entropy on %.3f off %.3f ema %.3f dwell %lld warm %lld) since open: windows on %llu off %llu, "
                      "rows on %llu off %llu, switches %llu, mean signal on %.4f (%llu) off %.4f (%llu), now %s\n",
                      (long long) host_layer_, gp.t_on, gp.t_off, gp.ema, (long long) gp.dwell, (long long) gp.warm,
                      (unsigned long long) gc.win_on, (unsigned long long) gc.win_off, (unsigned long long) gc.tok_on,
                      (unsigned long long) gc.tok_off, (unsigned long long) gc.switches, gc.n_on ? gc.sum_on / (double) gc.n_on : 0.0,
                      (unsigned long long) gc.n_on, gc.n_off ? gc.sum_off / (double) gc.n_off : 0.0, (unsigned long long) gc.n_off,
                      demand_gate_.on() ? "on" : "off");
        out += gb;
    }
    if (ahead_on_) {   // the donor read-ahead's held-out score (each prediction was made before the window that scores it)
        const DonorReadahead::Counters& ac = ahead_.counters();
        char rb[320];
        std::snprintf(rb, sizeof rb,
                      "strata qdh readahead: layer %lld (%s) windows %llu, picked %llu, predicted %llu, new since last window %llu, of those predicted %llu, guesses %llu\n",
                      (long long) host_layer_, ahead_read_ ? "reading" : "log only", (unsigned long long) ac.windows, (unsigned long long) ac.picked,
                      (unsigned long long) ac.predicted, (unsigned long long) ac.fresh, (unsigned long long) ac.fresh_hit, (unsigned long long) ac.guesses);
        out += rb;
    }
    if (!pool_) return out;
    // pool: the cumulative host counters and the tier's (since open)
    const DonorTier::RowStats ts = tier_->stats(tier_row_);
    char pb[400];
    std::snprintf(pb, sizeof pb,
                  "strata qdh pool: layer %lld (donor %lld) since open: picks %llu, RAM hits %llu, misses %llu, rows skipped %llu (min_prob %.3f); "
                  "SSD reads %llu, bytes read %.1f MiB, read failures %llu, dropped %llu; RAM tier %.1f of %.1f MiB\n",
                  (long long) host_layer_, (long long) donor_layer_, (unsigned long long) picks_host_, (unsigned long long) hits_,
                  (unsigned long long) misses_, (unsigned long long) skipped_host_, (double) min_prob_, (unsigned long long) ts.ssd_reads,
                  (double) ts.bytes_read / 1048576.0, (unsigned long long) ts.read_fails, (unsigned long long) ts.dropped,
                  (double) tier_->resident_bytes() / 1048576.0, (double) tier_->budget_bytes() / 1048576.0);
    out += pb;
    return out;
}

}  // namespace strata::qdh
