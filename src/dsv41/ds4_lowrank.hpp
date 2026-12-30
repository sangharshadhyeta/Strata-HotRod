// Strata. src/dsv41/ds4_lowrank.hpp - Q4 (DeepSeek engine): low-rank copies of the routed experts that the weight rule skips.
// Host code only (no CUDA).  Opt-in: STRATA_LOWRANK=1 (default off); with it off nothing here runs.  Ported from main's
// low-rank copy path (src/core/expert_source.cpp: lowrank_apply, layer-skips.bin; serve/lowrank_maint.py, tools/lowrank_fit.py).
//
// What it does: a decode token's routed pick that the weight rule leaves out (STRATA_DS4_DISK_SKIP_W, opt-in) contributes
// nothing in the engine.  With a copy of that expert in <pack>/lowrank.bin, the pick instead contributes its router weight
// times the copy's output (the expert's own down output before the weight, as the CPU lane computes it).  A copy is three
// low-rank pairs (gate, up, down: W ~ B A) stored in fp16, computed in float with the expert's SwiGLU (the clamp is g.lim).
// Per (layer, expert) skip counts are kept in <pack>/layer-skips.bin ("LSK1"): which picks a copy would serve.
//
// The copy file (<pack>/lowrank.bin, "LRD1"): u32 magic, u32 version (1), u32 hidden D, u32 intermediate I, u32 trunk layers,
// u32 experts; then records, each appended whole: u32 layer, u32 expert, u32 rank r, six matrices of fp16, row-major:
//   Bg [I][r], Ag [r][D], Bu [I][r], Au [r][D], Bd [D][r], Ad [r][I];  then u32 checksum (FNV-1a, 32 bit, of every byte before it).
// A record cut short at the end is read later, when complete.  A record whose checksum does not match stops the reading.
// The file is never rewritten and never deleted by this code.
//
// The builder (LowRank::start_builder, switched on by the engine with STRATA_LOWRANK=1 unless STRATA_LOWRANK_BUILD=0): one
// background thread, nice 19 on Linux, that fits the three matrices of the most-skipped experts at rank lrfit::kRank (fp16,
// randomized truncated SVD), checks each copy's output against the exact expert on the newest real inputs of its layer, and
// appends the copy only when the check passes.  The float matrices come from the engine (Impl::lr_decode).  It waits while a
// request is in progress (set_busy).  Its working set: one dense float matrix (gate, up: I x D; down: D x I) plus the
// samples (see the start line); the fit's own scratch is a few times the rank's (D + I) x (rank + oversample) floats.
#pragma once

#include "strata/core/engine_scope.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::ds4 {

namespace lrfit {   // the fit, the fp16 and the record: pure host code (no engine state), also the self-test's

constexpr uint32_t kCopyMagic = 0x3144524cu;   // "LRD1"
constexpr uint32_t kFnvOffset = 2166136261u;   // FNV-1a, 32 bit
constexpr uint32_t kFnvPrime = 16777619u;
constexpr int kRank = 64;                      // the copies' rank (capped by the matrix's smaller side)
constexpr int kOversample = 8;                 // extra columns of the range finder
constexpr int kPowerIters = 2;                 // power iterations of the range finder
constexpr int kJacobiSweeps = 60;              // cyclic Jacobi sweeps on the small symmetric eigenproblem (it stops early)
constexpr uint32_t kSeed = 0x2545F491u;        // the range finder's fixed LCG seed (the fit is repeatable)
constexpr float kMaxRelErr = 0.25f;            // the accuracy gate: a copy whose output error on the checked inputs is above this is not written
constexpr size_t kHeaderBytes = 24;            // the file header: six u32

// IEEE binary16 -> float
inline float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? std::nanf("") : INFINITY;
    else v = std::ldexp((float) (m + 1024u), (int) e - 25);
    return s ? -v : v;
}

// float -> IEEE binary16, round to nearest even (overflow to infinity)
inline uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t fe = (x >> 23) & 0xffu;
    uint32_t mant = x & 0x7fffffu;
    if (fe == 0xffu) return (uint16_t) (sign | 0x7c00u | (mant ? 0x200u : 0u));
    const int exp = (int) fe - 127 + 15;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    if (exp <= 0) {   // subnormal (or zero): the 24-bit significand shifted down to 2^-24 units
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - exp;   // 14..24
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), mid = 1u << (shift - 1);
        if (rem > mid || (rem == mid && (half & 1u))) ++half;
        return (uint16_t) (sign | half);
    }
    uint32_t half = ((uint32_t) exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;   // (a carry moves into the exponent: correct)
    return (uint16_t) (sign | half);
}

inline uint32_t fnv1a(const uint8_t* p, size_t n) {
    uint32_t h = kFnvOffset;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= kFnvPrime;
    }
    return h;
}

// y[rows] = M[rows][cols] v[cols]
inline void matvec(const float* M, int rows, int cols, const float* v, float* y) {
    for (int i = 0; i < rows; ++i) {
        const float* m = M + (size_t) i * (size_t) cols;
        float s = 0.0f;
        for (int j = 0; j < cols; ++j) s += m[j] * v[j];
        y[i] = s;
    }
}

// the SwiGLU of the expert: silu(g) x u, with the clamp (g from above, u both ways) when lim > 0 (as the CPU lane applies it)
inline float swiglu(float g, float u, float lim) {
    if (lim > 0.0f) {
        g = std::min(g, lim);
        u = std::min(std::max(u, -lim), lim);
    }
    return g / (1.0f + std::exp(-g)) * u;
}

// ||y - ref|| / ||ref|| over n values
inline float rel_err(const float* y, const float* ref, size_t n) {
    double d = 0.0, r = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double e = (double) y[i] - (double) ref[i];
        d += e * e;
        r += (double) ref[i] * (double) ref[i];
    }
    return (float) std::sqrt(d / std::max(r, 1e-30));
}

// Gram-Schmidt (twice) on the l columns of Y (rows x l, row-major); a column that vanishes becomes zero.
inline void orthonormalize(std::vector<float>& Y, int rows, int l) {
    const size_t L = (size_t) l;
    for (int j = 0; j < l; ++j) {
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < j; ++k) {
                double d = 0.0;
                for (int i = 0; i < rows; ++i) d += (double) Y[(size_t) i * L + k] * (double) Y[(size_t) i * L + j];
                for (int i = 0; i < rows; ++i) Y[(size_t) i * L + j] -= (float) d * Y[(size_t) i * L + k];
            }
        double nn = 0.0;
        for (int i = 0; i < rows; ++i) nn += (double) Y[(size_t) i * L + j] * (double) Y[(size_t) i * L + j];
        const double s = std::sqrt(nn);
        for (int i = 0; i < rows; ++i) Y[(size_t) i * L + j] = s > 1e-30 ? (float) ((double) Y[(size_t) i * L + j] / s) : 0.0f;
    }
}

// out (rows x l) = W (rows x cols) X (cols x l)
inline void mul_wx(const float* W, int rows, int cols, const float* X, int l, float* out) {
    const size_t L = (size_t) l;
    for (size_t q = 0; q < (size_t) rows * L; ++q) out[q] = 0.0f;
    for (int i = 0; i < rows; ++i)
        for (int c = 0; c < cols; ++c) {
            const float w = W[(size_t) i * cols + c];
            for (int j = 0; j < l; ++j) out[(size_t) i * L + j] += w * X[(size_t) c * L + j];
        }
}

// out (cols x l) = W^T (cols x rows) Y (rows x l)
inline void mul_wt_y(const float* W, int rows, int cols, const float* Y, int l, float* out) {
    const size_t L = (size_t) l;
    for (size_t q = 0; q < (size_t) cols * L; ++q) out[q] = 0.0f;
    for (int i = 0; i < rows; ++i)
        for (int c = 0; c < cols; ++c) {
            const float w = W[(size_t) i * cols + c];
            for (int j = 0; j < l; ++j) out[(size_t) c * L + j] += w * Y[(size_t) i * L + j];
        }
}

// Eigen-decomposition of the symmetric n x n matrix a (row-major; destroyed) by cyclic Jacobi: the eigenvalues w, the
// eigenvectors as the columns of v (row-major n x n).
inline void jacobi_eigen(std::vector<double>& a, int n, std::vector<double>& v, std::vector<double>& w) {
    const size_t N = (size_t) n;
    v.assign(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) v[i * N + i] = 1.0;
    for (int sweep = 0; sweep < kJacobiSweeps; ++sweep) {
        double off = 0.0;
        for (size_t p = 0; p < N; ++p)
            for (size_t q = p + 1; q < N; ++q) off += a[p * N + q] * a[p * N + q];
        if (off < 1e-300) break;
        for (size_t p = 0; p < N; ++p)
            for (size_t q = p + 1; q < N; ++q) {
                const double apq = a[p * N + q];
                if (std::fabs(apq) < 1e-300) continue;
                const double app = a[p * N + p], aqq = a[q * N + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t = (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
                for (size_t k = 0; k < N; ++k) {   // columns p, q of a: a J
                    const double akp = a[k * N + p], akq = a[k * N + q];
                    a[k * N + p] = c * akp - s * akq;
                    a[k * N + q] = s * akp + c * akq;
                }
                for (size_t k = 0; k < N; ++k) {   // rows p, q of a: J^T a
                    const double apk = a[p * N + k], aqk = a[q * N + k];
                    a[p * N + k] = c * apk - s * aqk;
                    a[q * N + k] = s * apk + c * aqk;
                }
                for (size_t k = 0; k < N; ++k) {   // eigenvectors: v J
                    const double vkp = v[k * N + p], vkq = v[k * N + q];
                    v[k * N + p] = c * vkp - s * vkq;
                    v[k * N + q] = s * vkp + c * vkq;
                }
            }
    }
    w.assign(N, 0.0);
    for (size_t i = 0; i < N; ++i) w[i] = a[i * N + i];
}

// W (rows x cols, row-major) ~ B A, B (rows x r) and A (r x cols), r = min(rank, rows, cols): a randomized range finder
// (Y = W Omega, power iterations, an orthonormal Q), then the exact SVD of the small M = Q^T W through the Jacobi eigen of
// M M^T.  Returns r (0: refused).  B and A are row-major.  Fixed seed: the same W gives the same factors.
inline int fit(const float* W, int rows, int cols, int rank, std::vector<float>& B, std::vector<float>& A) {
    const int m = std::min(rows, cols);
    const int r = std::min(rank, m);
    if (r < 1 || rows < 1 || cols < 1) return 0;
    const int l = std::min(r + kOversample, m);
    const size_t L = (size_t) l;
    std::vector<float> om((size_t) cols * L);
    uint32_t s = kSeed;
    for (float& v : om) {
        s = s * 1664525u + 1013904223u;
        v = (float) ((int) (s >> 8) - (1 << 23)) / (float) (1 << 23);   // [-1, 1)
    }
    std::vector<float> Y((size_t) rows * L), Z((size_t) cols * L);
    mul_wx(W, rows, cols, om.data(), l, Y.data());
    orthonormalize(Y, rows, l);
    for (int it = 0; it < kPowerIters; ++it) {
        mul_wt_y(W, rows, cols, Y.data(), l, Z.data());
        orthonormalize(Z, cols, l);
        mul_wx(W, rows, cols, Z.data(), l, Y.data());
        orthonormalize(Y, rows, l);
    }
    // M = Q^T W (l x cols)
    std::vector<float> M(L * (size_t) cols, 0.0f);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < l; ++j) {
            const float q = Y[(size_t) i * L + j];
            if (q == 0.0f) continue;
            const float* wr = W + (size_t) i * cols;
            float* mr = M.data() + (size_t) j * cols;
            for (int c = 0; c < cols; ++c) mr[c] += q * wr[c];
        }
    // G = M M^T (l x l, double), its eigenvectors V; the top r of them span M's left singular space
    std::vector<double> G(L * L, 0.0);
    for (int j = 0; j < l; ++j)
        for (int k = 0; k <= j; ++k) {
            double d = 0.0;
            const float* a = M.data() + (size_t) j * cols;
            const float* b = M.data() + (size_t) k * cols;
            for (int c = 0; c < cols; ++c) d += (double) a[c] * (double) b[c];
            G[(size_t) j * L + k] = d;
            G[(size_t) k * L + j] = d;
        }
    std::vector<double> V, w;
    jacobi_eigen(G, l, V, w);
    std::vector<int> order((size_t) l);
    for (int j = 0; j < l; ++j) order[(size_t) j] = j;
    std::sort(order.begin(), order.end(), [&w](int x, int y) { return w[(size_t) x] > w[(size_t) y]; });
    // Vr (l x r): the top r eigenvectors.  B = Q Vr (rows x r), A = Vr^T M (r x cols): W ~ Q Vr Vr^T M = B A
    std::vector<double> Vr(L * (size_t) r);
    for (size_t j = 0; j < L; ++j)
        for (int t = 0; t < r; ++t) Vr[j * (size_t) r + (size_t) t] = V[j * L + (size_t) order[(size_t) t]];
    B.assign((size_t) rows * (size_t) r, 0.0f);
    for (int i = 0; i < rows; ++i)
        for (int t = 0; t < r; ++t) {
            double acc = 0.0;
            for (size_t j = 0; j < L; ++j) acc += (double) Y[(size_t) i * L + j] * Vr[j * (size_t) r + (size_t) t];
            B[(size_t) i * (size_t) r + (size_t) t] = (float) acc;
        }
    A.assign((size_t) r * (size_t) cols, 0.0f);
    for (int t = 0; t < r; ++t)
        for (int c = 0; c < cols; ++c) {
            double acc = 0.0;
            for (size_t j = 0; j < L; ++j) acc += Vr[j * (size_t) r + (size_t) t] * (double) M[j * (size_t) cols + (size_t) c];
            A[(size_t) t * (size_t) cols + (size_t) c] = (float) acc;
        }
    return r;
}

// Halves of a copy's record (its six matrices): 3 r (I + D).
inline size_t record_halves(int D, int I, int r) { return 3 * ((size_t) I * (size_t) r + (size_t) r * (size_t) D); }

// The whole record: u32 layer, u32 expert, u32 rank, the halves, then the FNV-1a of all the bytes before it.
inline std::vector<uint8_t> encode_record(int layer, int expert, int rank, const std::vector<uint16_t>& halves) {
    const size_t body = 12 + halves.size() * 2;
    std::vector<uint8_t> out(body + 4);
    const uint32_t hdr[3] = {(uint32_t) layer, (uint32_t) expert, (uint32_t) rank};
    std::memcpy(out.data(), hdr, 12);
    if (!halves.empty()) std::memcpy(out.data() + 12, halves.data(), halves.size() * 2);
    const uint32_t sum = fnv1a(out.data(), body);
    std::memcpy(out.data() + body, &sum, 4);
    return out;
}

// Parses a whole record (len bytes, checksum included): false when the checksum or the size is wrong.
inline bool parse_record(const uint8_t* buf, size_t len, int& layer, int& expert, int& rank, std::vector<uint16_t>& halves) {
    if (len < 16) return false;
    const size_t n = len - 4;   // bytes before the checksum
    if ((n - 12) % 2 != 0) return false;
    uint32_t hdr[3];
    std::memcpy(hdr, buf, 12);
    uint32_t sum;
    std::memcpy(&sum, buf + n, 4);
    if (fnv1a(buf, n) != sum) return false;
    layer = (int) hdr[0];
    expert = (int) hdr[1];
    rank = (int) hdr[2];
    halves.resize((n - 12) / 2);
    if (!halves.empty()) std::memcpy(halves.data(), buf + 12, halves.size() * 2);
    return true;
}

// Appends the bytes to the file in one write (the caller has checked where the file ends).
inline bool append_bytes(const std::string& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f) return false;
    f.write((const char*) bytes.data(), (std::streamsize) bytes.size());
    f.flush();
    return (bool) f;
}

// The file's header (magic, version 1, D, I, trunk layers, experts), written as <path>.tmp and renamed.  A file that
// exists is left alone (false).
inline bool write_header(const std::string& path, int D, int I, int nl, int n) {
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) return false;
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    const uint32_t h[6] = {kCopyMagic, 1u, (uint32_t) D, (uint32_t) I, (uint32_t) nl, (uint32_t) n};
    bool ok = std::fwrite(h, 4, 6, f) == 6;
    ok = std::fclose(f) == 0 && ok;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::remove(tmp.c_str());
        return false;
    }
    return true;
}

}  // namespace lrfit

class LowRank {
public:
    struct Pick {   // one skipped pick of a decode token: its token row, expert and router weight
        int t;
        int e;
        float w;
    };

    // The builder's source: expert `e` of trunk layer `layer`, matrix `which` (0 gate, 1 up, 2 down) as float, row-major
    // (gate and up: I x D, down: D x I).  False with err when the format has no host decode.  Called on the builder thread.
    using Decoder = std::function<bool(int layer, int expert, int which, std::vector<float>& W, std::string& err)>;

    static constexpr uint32_t kCopyMagic = lrfit::kCopyMagic;
    static constexpr uint32_t kSkipMagic = 0x314b534cu;   // "LSK1"
    static constexpr int kMaxRank = 1024;                 // a record's rank above this is refused (the file is not for this engine)
    static constexpr uint64_t kCheckEvery = 4096;         // calls between looks at lowrank.bin while copies arrive
    static constexpr uint64_t kCheckQuietEvery = 1u << 20; // ... and once nothing new has come for kQuietChecks looks
    static constexpr int kQuietChecks = 3;
    static constexpr uint64_t kLineEvery = 1024;          // decode steps between the stderr lines (when active)
    static constexpr uint64_t kDecayEvery = 4096;         // decode steps between halvings of the skip counts (then they are saved)
    static constexpr int kSamples = 4;                    // recent inputs kept per layer for the builder's checks
    static constexpr int kCheckInputs = 2;                // inputs a copy must match (the newest of the layer)
    static constexpr uint32_t kMinSkips = 16;             // skips before an expert is worth a copy
    static constexpr int kUnitBatch = 256;                // unit inputs per EXL3 GEMM call in the engine's decode
    static constexpr int kIdleWaitMs = 200;               // the builder's wait while a request runs or nothing is due
    static constexpr int kNiceValue = 19;                 // the builder thread's nice value (Linux)

    LowRank() = default;
    LowRank(const LowRank&) = delete;
    LowRank& operator=(const LowRank&) = delete;
    ~LowRank() { stop_builder(); }

    bool on() const { return on_; }
    bool builder_on() const { return builder_on_.load(std::memory_order_relaxed); }
    size_t copies() const { return n_copies_.load(std::memory_order_relaxed); }

    // Turns the switch on for this model: nl trunk layers, n experts, hidden dim, intermediate size, the SwiGLU clamp (0: none),
    // the pack's directory, and STRATA_LOWRANK_LAYERS (a comma list of layers; empty: every trunk layer).  Loads the skip counts
    // and any copies already in the file.
    void open(const std::string& pack_dir, int nl, int n_exp, int dim, int ff, float lim, const std::string& layers) {
        if (nl <= 0 || n_exp <= 0 || dim <= 0 || ff <= 0) return;
        dir_ = pack_dir;
        nl_ = nl;
        n_ = n_exp;
        dim_ = dim;
        ff_ = ff;
        lim_ = lim;
        layer_on_.assign((size_t) nl, 0);
        if (layers.empty()) {
            for (int l = 0; l < nl; ++l) layer_on_[(size_t) l] = 1;
        } else {
            size_t i = 0;
            while (i <= layers.size()) {   // a manual split on ',' (no pattern matching)
                size_t j = layers.find(',', i);
                if (j == std::string::npos) j = layers.size();
                const std::string part = layers.substr(i, j - i);
                int v = -1;
                bool digits = !part.empty();
                for (char ch : part) digits = digits && ch >= '0' && ch <= '9';
                if (digits && part.size() < 6) v = std::stoi(part);
                if (v >= 0 && v < nl) layer_on_[(size_t) v] = 1;
                i = j + 1;
            }
        }
        skips_.reset(new std::atomic<uint32_t>[(size_t) nl * (size_t) n_exp]());
        on_ = true;
        load_skips();
        reload();
        std::fprintf(stderr, "ds4: low-rank copies: on (STRATA_LOWRANK=1): %d layers, %d experts; %zu copies loaded from %s; "
                             "a skipped pick takes its copy's output when one exists\n",
                     layer_count(), n_, copies_.size(), (dir_ + "/lowrank.bin").c_str());
    }

    // The skip counts (a pick the weight rule left out).  Called on the lane's thread for each skipped pick.
    void note_skip(int layer, int expert) {
        if (!on_ || !layer_is_on(layer) || expert < 0 || expert >= n_) return;
        skips_[(size_t) layer * (size_t) n_ + (size_t) expert].fetch_add(1, std::memory_order_relaxed);
        skipped_.fetch_add(1, std::memory_order_relaxed);
    }

    // The copy's output for (layer, expert) at input x (dim_ floats): out gets the expert's down output before its router weight.
    // False: no copy (out is not written).  Called on the lane's thread only.
    bool apply(int layer, int expert, const float* x, float* out) {
        if (!on_ || !layer_is_on(layer)) return false;
        if (calls_ >= next_check_) {   // looks at the file again: often while copies are arriving, rarely once it has been quiet
            reload();
            next_check_ = calls_ + (quiet_ >= kQuietChecks ? kCheckQuietEvery : kCheckEvery);
        }
        ++calls_;
        const auto it = copies_.find(key(layer, expert));
        if (it == copies_.end()) return false;
        copy_forward(it->second, dim_, ff_, lim_, x, out, sc_);
        served_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // Once per decode step (the main thread): the stderr line every kLineEvery steps, and every kDecayEvery steps the halving of the
    // skip counts and their save.
    void tick() {
        if (!on_) return;
        ++steps_;
        if (steps_ % kLineEvery == 0)
            std::fprintf(stderr, "ds4: low-rank copies: %llu decode steps: %llu skipped picks, %llu served by a copy, %zu copies\n",
                         (unsigned long long) steps_, (unsigned long long) skipped_.load(std::memory_order_relaxed),
                         (unsigned long long) served_.load(std::memory_order_relaxed), n_copies_.load(std::memory_order_relaxed));
        if (steps_ % kDecayEvery == 0) {
            for (size_t i = 0; i < (size_t) nl_ * (size_t) n_; ++i)
                skips_[i].store(skips_[i].load(std::memory_order_relaxed) / 2, std::memory_order_relaxed);
            save_skips();
        }
    }

    // The skip counts to <pack>/layer-skips.bin, whole or not at all (a .tmp file, then renamed).  Never deletes a file it did not make.
    bool save_skips() const {
        if (!on_) return false;
        const std::string path = dir_ + "/layer-skips.bin", tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) return false;
        const uint32_t hdr[3] = {kSkipMagic, (uint32_t) nl_, (uint32_t) n_};
        std::vector<uint32_t> row((size_t) n_);
        bool ok = std::fwrite(hdr, 4, 3, f) == 3;
        for (int l = 0; ok && l < nl_; ++l) {
            for (int e = 0; e < n_; ++e) row[(size_t) e] = skips_[(size_t) l * (size_t) n_ + (size_t) e].load(std::memory_order_relaxed);
            ok = std::fwrite(row.data(), 4, row.size(), f) == row.size();
        }
        ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);   // (std::filesystem: replaces an existing file on Windows too)
        if (ok && !ec) return true;
        std::remove(tmp.c_str());
        return false;
    }

    // ---- the builder (Q4): one background thread; the engine's requests pause it (set_busy)

    // Starts the builder thread (once).  The decoder is the engine's; the samples come from note_input.
    bool start_builder(Decoder decode) {
        if (!on_ || builder_on_.load() || builder_.joinable() || !decode) return false;
        decode_ = std::move(decode);
        samp_.assign((size_t) nl_ * kSamples * (size_t) dim_, 0.0f);
        samp_next_.assign((size_t) nl_, 0);
        samp_n_.assign((size_t) nl_, 0);
        stop_ = false;
        builder_on_.store(true);
        try {
            builder_ = strata::core::spawn_in_engine(strata::core::t_engine, [this] { builder_main(); });
        } catch (const std::exception& e) {
            builder_on_.store(false);
            std::fprintf(stderr, "ds4: low-rank copies: the builder thread could not start (%s)\n", e.what());
            return false;
        }
        const double mb = ((double) samp_.size() * 4.0 + (double) ff_ * (double) dim_ * 4.0) / 1048576.0;
        std::fprintf(stderr, "ds4: low-rank copies: builder on (rank %d, one thread, nice %d on Linux, paused while a request runs; "
                             "float working set about %.0f MB + %d unit inputs x (hidden + intermediate) floats in the engine)\n",
                     lrfit::kRank, kNiceValue, mb, kUnitBatch);
        return true;
    }

    // Stops the builder thread and waits for it (the engine calls this before its own state goes).
    void stop_builder() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (builder_.joinable()) builder_.join();
        builder_on_.store(false);
    }

    // A request is in progress (true) or not (false): the builder waits while it is.
    void set_busy(bool busy) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            busy_ = busy;
        }
        cv_.notify_all();
    }

    // True once stop_builder() has been asked for (the decoder's refusal then is a clean stop, not a failure).
    bool stop_requested() {
        std::lock_guard<std::mutex> lk(mu_);
        return stop_;
    }

    // The builder's wait point (the engine calls it between its own steps): blocks while a request runs.  False: stopping.
    bool wait_idle() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_ && busy_) cv_.wait_for(lk, std::chrono::milliseconds(kIdleWaitMs));
        return !stop_;
    }

    // The newest inputs of a layer, for the builder's check (lane thread; only while the builder is on).
    void note_input(int layer, const float* x) {
        if (!builder_on_.load(std::memory_order_relaxed) || !layer_is_on(layer)) return;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t slot = (size_t) samp_next_[(size_t) layer];
        std::memcpy(samp_.data() + ((size_t) layer * kSamples + slot) * (size_t) dim_, x, sizeof(float) * (size_t) dim_);
        samp_next_[(size_t) layer] = (int) ((slot + 1) % kSamples);
        if (samp_n_[(size_t) layer] < kSamples) samp_n_[(size_t) layer]++;
    }

private:
    struct Copy {
        int rank = 0;
        std::vector<float> bg, ag, bu, au, bd, ad;
    };
    struct Scratch {
        std::vector<float> t, g, u, h;
    };

    static uint64_t key(int layer, int expert) { return ((uint64_t) (uint32_t) layer << 32) | (uint32_t) expert; }
    int layer_count() const {
        int c = 0;
        for (uint8_t v : layer_on_) c += v ? 1 : 0;
        return c;
    }
    bool layer_is_on(int layer) const { return layer >= 0 && layer < nl_ && layer_on_[(size_t) layer] != 0; }

    // a copy's output at x: t = Ag x, g = Bg t, t = Au x, u = Bu t, h = swiglu(g, u), t = Ad h, out = Bd t
    static void copy_forward(const Copy& c, int D, int I, float lim, const float* x, float* out, Scratch& s) {
        const int r = c.rank;
        s.t.resize((size_t) r);
        s.g.resize((size_t) I);
        s.u.resize((size_t) I);
        s.h.resize((size_t) I);
        lrfit::matvec(c.ag.data(), r, D, x, s.t.data());
        lrfit::matvec(c.bg.data(), I, r, s.t.data(), s.g.data());
        lrfit::matvec(c.au.data(), r, D, x, s.t.data());
        lrfit::matvec(c.bu.data(), I, r, s.t.data(), s.u.data());
        for (int i = 0; i < I; ++i) s.h[(size_t) i] = lrfit::swiglu(s.g[(size_t) i], s.u[(size_t) i], lim);
        lrfit::matvec(c.ad.data(), r, I, s.h.data(), s.t.data());
        lrfit::matvec(c.bd.data(), D, r, s.t.data(), out);
    }

    // The six matrices from a record's halves, in record order (Bg, Ag, Bu, Au, Bd, Ad) as float.
    static Copy copy_from_halves(int rank, const uint16_t* raw, int D, int I) {
        Copy c;
        c.rank = rank;
        const size_t r = (size_t) rank, Ds = (size_t) D, Is = (size_t) I;
        const size_t n_each[6] = {Is * r, r * Ds, Is * r, r * Ds, Ds * r, r * Is};
        std::vector<float>* dst[6] = {&c.bg, &c.ag, &c.bu, &c.au, &c.bd, &c.ad};
        size_t at = 0;
        for (int q = 0; q < 6; ++q) {
            dst[q]->resize(n_each[q]);
            for (size_t i = 0; i < n_each[q]; ++i) (*dst[q])[i] = lrfit::h2f(raw[at + i]);
            at += n_each[q];
        }
        return c;
    }

    // Reads the copies appended to lowrank.bin since the last read.  A header or record that is not for this model stops the reading
    // (bad_); a record cut short is left for a later read; a record whose checksum is wrong stops the reading (bad_).
    void reload() {
        if (bad_) return;
        const std::string path = dir_ + "/lowrank.bin";
        std::ifstream f(path, std::ios::binary);
        if (!f) return;
        if (off_ == 0) {
            uint32_t h[6] = {};
            f.read((char*) h, sizeof h);
            if (f.gcount() != (std::streamsize) sizeof h) return;   // not written yet
            if (h[0] != kCopyMagic || h[1] != 1u || h[2] != (uint32_t) dim_ || h[3] != (uint32_t) ff_ || h[4] != (uint32_t) nl_ ||
                h[5] != (uint32_t) n_) {
                bad_ = true;
                std::fprintf(stderr, "ds4: low-rank copies: %s is not for this model (magic, version or shape); not read\n", path.c_str());
                return;
            }
            off_ = sizeof h;
        }
        f.seekg((std::streamoff) off_);
        size_t added = 0;
        for (;;) {
            uint8_t hdr[12];
            f.read((char*) hdr, sizeof hdr);
            if (f.gcount() != (std::streamsize) sizeof hdr) break;
            uint32_t layer, expert, rank;
            std::memcpy(&layer, hdr, 4);
            std::memcpy(&expert, hdr + 4, 4);
            std::memcpy(&rank, hdr + 8, 4);
            if (layer >= (uint32_t) nl_ || expert >= (uint32_t) n_ || rank == 0 || rank > (uint32_t) kMaxRank) {
                bad_ = true;
                std::fprintf(stderr, "ds4: low-rank copies: %s has a record that is not for this model (layer %u, expert %u, rank %u); not read further\n",
                             path.c_str(), layer, expert, rank);
                break;
            }
            const size_t body = 12 + 2 * lrfit::record_halves(dim_, ff_, (int) rank) + 4;   // (+ the checksum)
            std::vector<uint8_t> rec(body);
            std::memcpy(rec.data(), hdr, 12);
            f.read((char*) rec.data() + 12, (std::streamsize) (body - 12));
            if (f.gcount() != (std::streamsize) (body - 12)) break;   // cut short: read when complete
            int rl = 0, re = 0, rr = 0;
            std::vector<uint16_t> halves;
            if (!lrfit::parse_record(rec.data(), rec.size(), rl, re, rr, halves)) {
                bad_ = true;
                std::fprintf(stderr, "ds4: low-rank copies: %s has a record whose checksum does not match (layer %u, expert %u); not read further\n",
                             path.c_str(), layer, expert);
                break;
            }
            copies_[key((int) layer, (int) expert)] = copy_from_halves((int) rank, halves.data(), dim_, ff_);
            off_ += body;
            ++added;
        }
        quiet_ = added ? 0 : quiet_ + 1;
        n_copies_.store(copies_.size(), std::memory_order_relaxed);
        if (added) std::fprintf(stderr, "ds4: low-rank copies: %zu loaded from %s (%zu in all)\n", added, path.c_str(), copies_.size());
    }

    // The skip counts from layer-skips.bin, taken whole when the file is for this model (and never deleted).
    void load_skips() {
        std::ifstream f(dir_ + "/layer-skips.bin", std::ios::binary);
        if (!f) return;
        uint32_t hdr[3] = {};
        f.read((char*) hdr, sizeof hdr);
        if (f.gcount() != (std::streamsize) sizeof hdr || hdr[0] != kSkipMagic || hdr[1] != (uint32_t) nl_ || hdr[2] != (uint32_t) n_) return;
        const size_t cells = (size_t) nl_ * (size_t) n_;
        std::vector<uint32_t> all(cells);
        f.read((char*) all.data(), (std::streamsize) (cells * 4));
        if (f.gcount() != (std::streamsize) (cells * 4)) return;   // cut short: nothing taken
        for (size_t i = 0; i < cells; ++i) skips_[i].store(all[i], std::memory_order_relaxed);
    }

    // ---- the builder's thread (no lane state is touched here: copies_, sc_ and the reader are the lane's)

    static void set_nice() {
#if defined(__linux__)
        (void) setpriority(PRIO_PROCESS, (id_t) syscall(SYS_gettid), kNiceValue);   // (Linux: each thread has its own nice value)
#endif
    }

    void builder_main() {
        set_nice();
        std::string err;
        if (!scan_for_builder(err)) {
            std::fprintf(stderr, "ds4: low-rank copies: builder refused: %s; the file is left alone\n", err.c_str());
            builder_on_.store(false);
            return;
        }
        for (;;) {
            if (!wait_idle()) break;
            int layer = -1, expert = -1;
            if (!pick_next(layer, expert)) {
                std::unique_lock<std::mutex> lk(mu_);
                if (!stop_) cv_.wait_for(lk, std::chrono::milliseconds(kIdleWaitMs));
                continue;
            }
            done_.insert(key(layer, expert));   // tried once: an expert the check refused is not retried in this process
            const int st = build_copy(layer, expert, err);
            if (st < 0) {
                std::fprintf(stderr, "ds4: low-rank copies: builder refused: %s\n", err.c_str());
                break;
            }
        }
        builder_on_.store(false);
    }

    // Reads lowrank.bin the way the reader does (complete records, checksums): the keys already there and the valid end.
    bool scan_for_builder(std::string& err) {
        const std::string path = dir_ + "/lowrank.bin";
        std::error_code ec;
        file_end_ = 0;
        if (!std::filesystem::exists(path, ec)) return true;   // no file yet: its header comes with the first copy
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            err = "cannot read " + path;
            return false;
        }
        uint32_t h[6] = {};
        f.read((char*) h, sizeof h);
        if (f.gcount() != (std::streamsize) sizeof h) {
            err = path + " has a partial header";
            return false;
        }
        if (h[0] != kCopyMagic || h[1] != 1u || h[2] != (uint32_t) dim_ || h[3] != (uint32_t) ff_ || h[4] != (uint32_t) nl_ ||
            h[5] != (uint32_t) n_) {
            err = path + " is not for this model";
            return false;
        }
        uint64_t off = sizeof h;
        for (;;) {
            uint8_t hdr[12];
            f.read((char*) hdr, sizeof hdr);
            if (f.gcount() != (std::streamsize) sizeof hdr) break;
            uint32_t layer, expert, rank;
            std::memcpy(&layer, hdr, 4);
            std::memcpy(&expert, hdr + 4, 4);
            std::memcpy(&rank, hdr + 8, 4);
            if (layer >= (uint32_t) nl_ || expert >= (uint32_t) n_ || rank == 0 || rank > (uint32_t) kMaxRank) {
                err = path + " has a record that is not for this model";
                return false;
            }
            const size_t body = 12 + 2 * lrfit::record_halves(dim_, ff_, (int) rank) + 4;
            std::vector<uint8_t> rec(body);
            std::memcpy(rec.data(), hdr, 12);
            f.read((char*) rec.data() + 12, (std::streamsize) (body - 12));
            if (f.gcount() != (std::streamsize) (body - 12)) break;   // a torn tail: refused below
            int rl = 0, re = 0, rr = 0;
            std::vector<uint16_t> halves;
            if (!lrfit::parse_record(rec.data(), rec.size(), rl, re, rr, halves)) {
                err = path + " has a record whose checksum does not match";
                return false;
            }
            done_.insert(key((int) layer, (int) expert));
            off += body;
        }
        file_end_ = off;
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || (uint64_t) sz != off) {
            err = path + " ends in a partial record (nothing is appended to it)";
            return false;
        }
        return true;
    }

    // The most-skipped expert that has no copy yet, in a layer with inputs to check against; false: none is due.
    bool pick_next(int& layer, int& expert) {
        std::lock_guard<std::mutex> lk(mu_);
        uint32_t best = 0;
        bool found = false;
        for (int l = 0; l < nl_; ++l) {
            if (!layer_is_on(l) || samp_n_[(size_t) l] == 0) continue;
            for (int e = 0; e < n_; ++e) {
                const uint32_t s = skips_[(size_t) l * (size_t) n_ + (size_t) e].load(std::memory_order_relaxed);
                if (s >= kMinSkips && s > best && done_.count(key(l, e)) == 0) {
                    best = s;
                    layer = l;
                    expert = e;
                    found = true;
                }
            }
        }
        return found;
    }

    // Fits, checks and (when the check passes) appends one copy.  1: written; 0: refused by the check; -1: cannot go on (err).
    int build_copy(int layer, int expert, std::string& err) {
        const int D = dim_, I = ff_;
        std::vector<float> xs;   // the newest kCheckInputs inputs of the layer (D each)
        int ns = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            ns = std::min(samp_n_[(size_t) layer], kCheckInputs);
            for (int s = 0; s < ns; ++s) {
                const int slot = (samp_next_[(size_t) layer] + kSamples - 1 - s) % kSamples;
                const float* p = samp_.data() + ((size_t) layer * kSamples + (size_t) slot) * (size_t) D;
                xs.insert(xs.end(), p, p + D);
            }
        }
        if (ns < 1) return 0;
        // the exact expert on those inputs: gate and up from their dense matrices, then down (one matrix in memory at a time)
        std::vector<float> gref((size_t) ns * I), uref((size_t) ns * I), yref((size_t) ns * D), W;
        std::vector<float> B[3], A[3];
        for (int m = 0; m < 3; ++m) {
            if (!wait_idle()) return 0;   // stopping
            const int rows = m < 2 ? I : D, cols = m < 2 ? D : I;
            if (!decode_(layer, expert, m, W, err)) return stop_requested() ? 0 : -1;
            if ((int64_t) W.size() != (int64_t) rows * (int64_t) cols) {
                err = "the decoded matrix has the wrong size";
                return -1;
            }
            if (lrfit::fit(W.data(), rows, cols, lrfit::kRank, B[m], A[m]) == 0) {
                err = "the fit refused a matrix";
                return -1;
            }
            if (m < 2) {
                std::vector<float>& ref = m == 0 ? gref : uref;
                for (int s = 0; s < ns; ++s)
                    lrfit::matvec(W.data(), rows, cols, xs.data() + (size_t) s * D, ref.data() + (size_t) s * I);
            } else {
                std::vector<float> h((size_t) ns * I);
                for (size_t q = 0; q < h.size(); ++q) h[q] = lrfit::swiglu(gref[q], uref[q], lim_);
                for (int s = 0; s < ns; ++s)
                    lrfit::matvec(W.data(), rows, cols, h.data() + (size_t) s * I, yref.data() + (size_t) s * D);
            }
        }
        const int r = (int) (B[0].size() / (size_t) I);
        if (r < 1 || B[1].size() != B[0].size() || B[2].size() != (size_t) D * (size_t) r) {
            err = "the fitted ranks disagree";
            return -1;
        }
        // the record's halves in its order, and the copy the reader will build from them: the check is on that copy
        std::vector<uint16_t> halves;
        halves.reserve(lrfit::record_halves(D, I, r));
        const std::vector<float>* parts[6] = {&B[0], &A[0], &B[1], &A[1], &B[2], &A[2]};
        for (const std::vector<float>* v : parts)
            for (float f : *v) halves.push_back(lrfit::f2h(f));
        const Copy c = copy_from_halves(r, halves.data(), D, I);
        float worst = 0.0f;
        std::vector<float> y((size_t) D);
        for (int s = 0; s < ns; ++s) {
            copy_forward(c, D, I, lim_, xs.data() + (size_t) s * D, y.data(), sc_build_);
            worst = std::max(worst, lrfit::rel_err(y.data(), yref.data() + (size_t) s * D, (size_t) D));
        }
        const bool pass = worst <= lrfit::kMaxRelErr;
        std::fprintf(stderr, "ds4: low-rank copies: layer %d expert %d: rank %d, output error %.4f on %d input(s) (limit %.2f): %s\n",
                     layer, expert, r, (double) worst, ns, (double) lrfit::kMaxRelErr, pass ? "written" : "refused");
        if (!pass) return 0;
        return append_copy(layer, expert, r, halves, err) ? 1 : -1;
    }

    // Appends one record: the header first when the file does not exist yet; only where the file was left (never over a torn tail).
    bool append_copy(int layer, int expert, int r, const std::vector<uint16_t>& halves, std::string& err) {
        const std::string path = dir_ + "/lowrank.bin";
        std::error_code ec;
        if (file_end_ == 0) {
            if (!lrfit::write_header(path, dim_, ff_, nl_, n_)) {
                err = "cannot write the header of " + path;
                return false;
            }
            file_end_ = lrfit::kHeaderBytes;
        }
        const auto sz = std::filesystem::file_size(path, ec);
        if (ec || (uint64_t) sz != file_end_) {
            err = path + " changed outside the builder (its end is not where the builder left it)";
            return false;
        }
        const std::vector<uint8_t> bytes = lrfit::encode_record(layer, expert, r, halves);
        if (!lrfit::append_bytes(path, bytes)) {
            err = "cannot append to " + path;
            return false;
        }
        file_end_ += bytes.size();
        return true;
    }

    bool on_ = false;
    std::atomic<bool> builder_on_{false};
    bool bad_ = false;
    std::string dir_;
    int nl_ = 0, n_ = 0, dim_ = 0, ff_ = 0;
    float lim_ = 0.0f;
    std::vector<uint8_t> layer_on_;
    std::unique_ptr<std::atomic<uint32_t>[]> skips_;
    std::unordered_map<uint64_t, Copy> copies_;   // lane thread only
    uint64_t off_ = 0;                            // bytes of lowrank.bin read (0: the header is not read yet)
    uint64_t calls_ = 0, next_check_ = 0;
    uint32_t quiet_ = 0;
    uint64_t steps_ = 0;
    std::atomic<uint64_t> skipped_{0}, served_{0};
    std::atomic<size_t> n_copies_{0};
    Scratch sc_;   // lane thread only
    // the builder's state
    Decoder decode_;
    std::thread builder_;
    std::mutex mu_;                       // guards stop_, busy_, samp_, samp_next_, samp_n_
    std::condition_variable cv_;
    bool stop_ = false, busy_ = false;
    std::vector<float> samp_;             // layer x kSamples x dim_ inputs, a ring per layer
    std::vector<int> samp_next_, samp_n_;
    std::set<uint64_t> done_;             // builder thread only: experts tried or copied
    uint64_t file_end_ = 0;               // builder thread only: where lowrank.bin ends as the builder left it (0: no file)
    Scratch sc_build_;                    // builder thread only
};

// The GPU-free self-test (DS4_LOWRANK_SELFTEST=1): fp16; the fit on a synthetic rank-4 matrix (recovered at rank 8) and on a
// full-rank one (refused by the output check); a record's round trip and a flipped byte; the reader on a file: two records read,
// a truncated last one waits, a bad checksum stops the reading.  Each check prints PASS or FAIL.
inline bool lowrank_selftest() {
    namespace fs = std::filesystem;
    bool all = true;
    auto check = [&all](const char* name, bool pass, const char* what) {
        std::fprintf(stderr, "ds4: low-rank self-test %s: %s (%s)\n", name, pass ? "PASS" : "FAIL", what);
        all = all && pass;
    };
    auto rnd = [](uint32_t& s) -> float {
        s = s * 1664525u + 1013904223u;
        return (float) ((int) (s >> 8) - (1 << 23)) / (float) (1 << 23);
    };
    {   // 1. fp16 round trip
        const float vals[] = {1.0f, -2.5f, 0.1f, 65504.0f, 6e-8f, 0.0f, -0.333f};
        bool ok = true;
        for (float v : vals) {
            const float back = lrfit::h2f(lrfit::f2h(v));
            const float tol = std::max(std::fabs(v) * 1e-3f, 3e-8f);
            ok = ok && std::fabs(back - v) <= tol;
        }
        check("fp16", ok, "round trip within 1e-3 relative, 3e-8 absolute below the normals");
    }
    {   // 2. a synthetic rank-4 matrix is recovered at rank 8
        const int rows = 48, cols = 72, k = 4;
        uint32_t s = 7u;
        std::vector<float> U((size_t) rows * k), V((size_t) k * cols), W((size_t) rows * cols, 0.0f);
        for (float& v : U) v = rnd(s);
        for (float& v : V) v = rnd(s);
        for (int i = 0; i < rows; ++i)
            for (int c = 0; c < cols; ++c) {
                float acc = 0.0f;
                for (int t = 0; t < k; ++t) acc += U[(size_t) i * k + t] * V[(size_t) t * cols + c];
                W[(size_t) i * cols + c] = acc;
            }
        std::vector<float> B, A;
        const int r = lrfit::fit(W.data(), rows, cols, 8, B, A);
        float worst = 0.0f;
        for (int q = 0; q < 4; ++q) {
            std::vector<float> x((size_t) cols), y((size_t) rows), t((size_t) r), yf((size_t) rows);
            for (float& v : x) v = rnd(s);
            lrfit::matvec(W.data(), rows, cols, x.data(), y.data());
            lrfit::matvec(A.data(), r, cols, x.data(), t.data());
            lrfit::matvec(B.data(), rows, r, t.data(), yf.data());
            worst = std::max(worst, lrfit::rel_err(yf.data(), y.data(), (size_t) rows));
        }
        check("fit-lowrank", r == 8 && worst < 1e-3f, "a rank-4 matrix fitted at rank 8: output error below 1e-3");
    }
    {   // 3. a full-rank matrix at rank 8: the output check refuses it
        const int rows = 48, cols = 72;
        uint32_t s = 11u;
        std::vector<float> W((size_t) rows * cols);
        for (float& v : W) v = rnd(s);
        std::vector<float> B, A;
        const int r = lrfit::fit(W.data(), rows, cols, 8, B, A);
        std::vector<float> x((size_t) cols), y((size_t) rows), t((size_t) r), yf((size_t) rows);
        for (float& v : x) v = rnd(s);
        lrfit::matvec(W.data(), rows, cols, x.data(), y.data());
        lrfit::matvec(A.data(), r, cols, x.data(), t.data());
        lrfit::matvec(B.data(), rows, r, t.data(), yf.data());
        const float err = lrfit::rel_err(yf.data(), y.data(), (size_t) rows);
        check("check-refuses-full-rank", r == 8 && err > lrfit::kMaxRelErr, "a full-rank matrix at rank 8 is above the output limit");
    }
    {   // 4. a record: round trip; a flipped byte is refused
        const int D = 8, I = 4, r = 2;
        std::vector<uint16_t> halves(lrfit::record_halves(D, I, r));
        uint32_t s = 5u;
        for (uint16_t& h : halves) h = lrfit::f2h(rnd(s));
        std::vector<uint8_t> rec = lrfit::encode_record(1, 3, r, halves);
        int l = -1, e = -1, rk = -1;
        std::vector<uint16_t> back;
        const bool ok1 = lrfit::parse_record(rec.data(), rec.size(), l, e, rk, back) && l == 1 && e == 3 && rk == r && back == halves;
        rec[20] ^= 0x10;
        const bool ok2 = !lrfit::parse_record(rec.data(), rec.size(), l, e, rk, back);
        check("record", ok1 && ok2, "round trip, and a flipped byte refused");
    }
    {   // 5. the file, read by the reader
        const fs::path dir = fs::temp_directory_path() / "strata-lowrank-selftest";
        std::error_code ec;
        fs::remove_all(dir, ec);
        fs::create_directories(dir, ec);
        const std::string path = (dir / "lowrank.bin").string();
        const int D = 8, I = 4, NL = 2, NE = 4, r = 2;
        std::vector<uint16_t> halves(lrfit::record_halves(D, I, r));
        uint32_t s = 9u;
        for (uint16_t& h : halves) h = lrfit::f2h(rnd(s));
        bool ok = lrfit::write_header(path, D, I, NL, NE);
        ok = ok && lrfit::append_bytes(path, lrfit::encode_record(0, 1, r, halves));
        ok = ok && lrfit::append_bytes(path, lrfit::encode_record(1, 3, r, halves));
        {
            LowRank lr;
            lr.open(dir.string(), NL, NE, D, I, 0.0f, std::string());
            const float x[8] = {0.5f, -1.0f, 0.25f, 2.0f, -0.5f, 1.0f, 0.75f, -0.25f};
            float out[8] = {};
            ok = ok && lr.copies() == 2 && lr.apply(1, 3, x, out) && !lr.apply(0, 2, x, out);
        }
        {   // the last record cut short by 3 bytes: it waits, one copy is read
            fs::resize_file(path, fs::file_size(path, ec) - 3, ec);
            LowRank lr;
            lr.open(dir.string(), NL, NE, D, I, 0.0f, std::string());
            ok = ok && lr.copies() == 1;
        }
        {   // a flipped byte in the first record: the reading stops, nothing is read
            fs::remove(path, ec);
            ok = ok && lrfit::write_header(path, D, I, NL, NE);
            std::vector<uint8_t> bad = lrfit::encode_record(0, 1, r, halves);
            bad[30] ^= 0x01;
            ok = ok && lrfit::append_bytes(path, bad);
            ok = ok && lrfit::append_bytes(path, lrfit::encode_record(1, 3, r, halves));
            LowRank lr;
            lr.open(dir.string(), NL, NE, D, I, 0.0f, std::string());
            ok = ok && lr.copies() == 0;
        }
        fs::remove_all(dir, ec);
        check("file", ok, "two whole records read, a cut-short one waits, a bad checksum stops the reading");
    }
    std::fprintf(stderr, "ds4: low-rank self-test: %s\n", all ? "PASS" : "FAIL");
    return all;
}

}  // namespace strata::ds4
