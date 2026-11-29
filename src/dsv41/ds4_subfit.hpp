// src/dsv41/ds4_subfit.hpp - Q1 "substitute-fit": the live per-pair correction of a stand-in's output (host side, pure C++: no CUDA here).
//
// A stand-in s answers for a missing expert e: its down output y_s differs from the true y_e.  DS4_STANDIN_LEARN already learns ONE number
// per (layer, e, s) pair (the scale c).  This learner adds the per-pair fit of the Qwen engine's substitute-fit series, in its final design:
//   features   z = A_l x          A_l: a fixed seeded Gaussian r x n matrix per layer (scale 1/sqrt(n)), x = the layer's MoE input;
//                                 A is recomputable (never saved) and held in fp16, on the host as well, so the host's z is the device's z
//   scalar     c = sxy / sxx      over the pair's training samples (kept unclipped, used clipped to [-4, 4])
//   fit        B (n x r)          ridge regression of the residual y_e - c y_s on z (streaming sums, lambda = 0.1 trace(ZtZ) / r, Cholesky)
//   correction y = c y_s + B z    applied to the stand-in's raw output before the router weight multiplies it (the combine)
// Gate (held out, never worse than today): every 4th sample of a pair is not trained on.  With the pair's current fit it adds the errors of
//   E_today = |y_e - c_today y_s|^2   the plain stand-in as served today (DS4_STANDIN_LEARN's scale, 1 when none is ready)
//   E_scalar = |y_e - c y_s|^2        the pair's own scalar alone (the stricter baseline: a shrink toward zero is not credited to the fit)
//   E_fit = |y_e - (c y_s + B z)|^2
// to the last `hold` held-out samples.  The pair is fitted when gain = 1 - E_fit / min(E_scalar, E_today) >= gain_fit over a full window
// (and it has >= 3 r training samples); revoked when the gain falls below gain_revoke.  Anything else keeps today's number.
// The pooled (layer, expert) / layer fallback ladder of the Qwen series lost there (median held-out gain -0.04) and is not ported.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

namespace ds4sf {

constexpr int kDefRank = 16;            // DS4_SUBFIT_RANK default
constexpr int kMaxRank = 32;
constexpr int kDefPairs = 128;          // DS4_SUBFIT_PAIRS default: pairs with statistics (about 4 n r bytes each: 0.25 MB at n = 4096)
constexpr int kDefSlots = 128;          // DS4_SUBFIT_SLOTS default: fitted pairs with a device slot (n r fp16 each)
constexpr int kMaxSlots = 1024;
constexpr int kDefHold = 16;            // DS4_SUBFIT_HOLD default: held-out samples in the gate's window (and the minimum before any decision)
constexpr int kMinHold = 4, kMaxHold = 64;
constexpr int kHoldEvery = 4;           // every 4th sample of a pair is held out
constexpr int kRefitEvery = 8;          // training samples between two refits of a pair's B
constexpr int kTrainPerRank = 3;        // training samples needed per feature before a pair can be fitted
constexpr double kGainFit = 0.20;       // DS4_SUBFIT_GAIN: the held-out gain needed to become fitted
constexpr double kGainRevokeGap = 0.10; // a fitted pair is revoked below gain_fit - this
constexpr double kScalarClip = 4.0;     // the scalar used is clipped to [-kScalarClip, kScalarClip]
constexpr double kLambdaRel = 0.1;      // lambda = kLambdaRel * trace(ZtZ) / r
constexpr uint32_t kFileMagic = 0x31465344u;   // "DSF1" in file order (little endian)
constexpr uint32_t kFileVersion = 1;
constexpr int kReportEvery = 1024;      // decode windows between two report lines

inline int env_int(const char* v, int dflt, int lo, int hi) {
    if (v == nullptr || *v == 0) return dflt;
    const int x = std::atoi(v);
    return x <= 0 ? dflt : std::min(hi, std::max(lo, x));
}
inline double env_gain(const char* v, double dflt) {
    if (v == nullptr || *v == 0) return dflt;
    const double g = std::atof(v);
    return std::isfinite(g) ? std::max(-1.0, std::min(1.0, g)) : dflt;
}

// ---- IEEE half (round to nearest even; overflow to infinity)
inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof x);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t mant = x & 0x7fffffu;
    const int32_t exp = (int32_t) ((x >> 23) & 0xffu);
    if (exp == 0xff) return (uint16_t) (sign | 0x7c00u | (mant ? 0x200u : 0u));
    const int32_t e = exp - 127 + 15;
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t m = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return (uint16_t) (sign | m);
    }
    uint32_t h = sign | ((uint32_t) e << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) h;
}
inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) {
        if (m == 0) {
            x = sign;
        } else {
            int32_t ee = -1;
            uint32_t mm = m;
            while (!(mm & 0x400u)) {
                mm <<= 1;
                --ee;
            }
            mm &= 0x3ffu;
            x = sign | (uint32_t) (ee - 13 + 127) << 23 | mm << 13;
        }
    } else if (e == 31) {
        x = sign | 0x7f800000u | (m << 13);
    } else {
        x = sign | (e + 127 - 15) << 23 | m << 13;
    }
    float f;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

inline uint64_t splitmix(uint64_t& s) {
    uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
inline double uniform_open(uint64_t& s) { return ((double) (splitmix(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0); }

/// The layer's feature matrix A (r rows of n), already rounded to fp16 (the device holds exactly these values): Box-Muller normals / sqrt(n).
inline void features(int layer, int n, int r, uint64_t seed, std::vector<uint16_t>& A16) {
    uint64_t s = seed * 0x100000001b3ULL + (uint64_t) (layer + 1) * 0x9e3779b97f4a7c15ULL;
    A16.assign((size_t) r * (size_t) n, 0);
    const double scale = 1.0 / std::sqrt((double) n);
    for (size_t i = 0; i < A16.size(); i += 2) {
        const double u1 = uniform_open(s), u2 = uniform_open(s);
        const double rad = std::sqrt(-2.0 * std::log(u1)), th = 6.283185307179586 * u2;
        A16[i] = f32_to_f16((float) (rad * std::cos(th) * scale));
        if (i + 1 < A16.size()) A16[i + 1] = f32_to_f16((float) (rad * std::sin(th) * scale));
    }
}

/// B[j * r + k] = sum_m inv(ZtZ + lambda I)[k][m] (ZtYe[m][j] - c ZtYs[m][j]).  false (B untouched) when the system has no positive pivot.
inline bool ridge_solve(const double* ZtZ, const float* ZtYe, const float* ZtYs, double c, int r, int n, double lambda_rel,
                        std::vector<float>& B) {
    double trace = 0.0;
    for (int k = 0; k < r; ++k) trace += ZtZ[k * r + k];
    if (!(trace > 0.0) || !std::isfinite(trace)) return false;
    const double lam = lambda_rel * trace / (double) r;
    std::vector<double> L((size_t) r * r, 0.0);
    for (int i = 0; i < r; ++i)
        for (int j = 0; j <= i; ++j) {
            double sum = ZtZ[i * r + j] + (i == j ? lam : 0.0);
            for (int k = 0; k < j; ++k) sum -= L[(size_t) i * r + k] * L[(size_t) j * r + k];
            if (i == j) {
                if (!(sum > 0.0)) return false;
                L[(size_t) i * r + i] = std::sqrt(sum);
            } else {
                L[(size_t) i * r + j] = sum / L[(size_t) j * r + j];
            }
        }
    std::vector<double> M((size_t) r * r, 0.0), y((size_t) r);
    for (int col = 0; col < r; ++col) {
        for (int i = 0; i < r; ++i) {
            double sum = (i == col) ? 1.0 : 0.0;
            for (int k = 0; k < i; ++k) sum -= L[(size_t) i * r + k] * y[(size_t) k];
            y[(size_t) i] = sum / L[(size_t) i * r + i];
        }
        for (int i = r - 1; i >= 0; --i) {
            double sum = y[(size_t) i];
            for (int k = i + 1; k < r; ++k) sum -= L[(size_t) k * r + i] * M[(size_t) k * r + col];
            M[(size_t) i * r + col] = sum / L[(size_t) i * r + i];
        }
    }
    B.assign((size_t) n * r, 0.0f);
    std::vector<double> t((size_t) r);
    for (int j = 0; j < n; ++j) {
        for (int m = 0; m < r; ++m) t[(size_t) m] = (double) ZtYe[(size_t) m * n + j] - c * (double) ZtYs[(size_t) m * n + j];
        for (int k = 0; k < r; ++k) {
            double sum = 0.0;
            for (int m = 0; m < r; ++m) sum += M[(size_t) k * r + m] * t[(size_t) m];
            B[(size_t) j * r + k] = (float) sum;
        }
    }
    return true;
}

struct Config {
    int n = 4096;                      // the MoE input / output width
    int rank = kDefRank;
    int max_pairs = kDefPairs;         // pairs with statistics (the least recently sampled is evicted)
    int max_slots = kDefSlots;         // fitted pairs with a device slot
    int hold = kDefHold;               // the gate's window
    int n_layers = 43, n_exp = 384;
    double gain_fit = kGainFit;
    double gain_revoke = kGainFit - kGainRevokeGap;
    uint64_t seed = 1;
    uint64_t fp = 0;                   // the model's identity (geometry hash; the file lives in the pack's directory as well)
};

/// One device write for the engine (between tokens): slot data (the scalar and the fp16 B, empty b = the slot is freed) and LUT entries.
struct SlotChange {
    int slot = -1;
    float c = 1.0f;
    std::vector<uint16_t> b;   // n x r fp16 (B[j * r + k]); empty: freed
};
struct LutChange {
    int layer = 0, e = 0, s = 0, slot = -1;   // slot -1: the pair has no fit (the router uses today's scale)
};
struct Changes {
    std::vector<SlotChange> slots;
    std::vector<LutChange> lut;
    bool any() const { return !slots.empty() || !lut.empty(); }
};

struct Summary {
    size_t pairs = 0, ready = 0, fitted = 0, unslotted = 0;
    // mean over pairs of the relative held-out error sqrt(sum E / sum |y_e|^2) of the plain stand-in as served today and with the fit
    // (ready = pairs with a full held-out window and a fit candidate; fitted = pairs the router uses the fit for)
    double before_ready = 0.0, after_ready = 0.0, before_fit = 0.0, after_fit = 0.0;
};

class Learner {
public:
    explicit Learner(const Config& c) : cfg_(c) {
        cfg_.n = std::max(1, cfg_.n);
        cfg_.rank = std::min(kMaxRank, std::max(1, cfg_.rank));
        cfg_.max_pairs = std::max(1, cfg_.max_pairs);
        cfg_.max_slots = std::min(kMaxSlots, std::max(1, cfg_.max_slots));
        cfg_.hold = std::min(kMaxHold, std::max(kMinHold, cfg_.hold));
        cfg_.n_layers = std::max(1, cfg_.n_layers);
        cfg_.n_exp = std::max(1, cfg_.n_exp);
        if (cfg_.gain_revoke >= cfg_.gain_fit) cfg_.gain_revoke = cfg_.gain_fit - 0.05;   // a fit must not flap at the bar
        slot_used_.assign((size_t) cfg_.max_slots, false);
        fit_n_.assign((size_t) cfg_.n_layers, 0);
        A_.assign((size_t) cfg_.n_layers, {});
    }
    const Config& config() const { return cfg_; }
    int min_train() const { return kTrainPerRank * cfg_.rank; }

    /// The layer's A as fp16 (r x n), the device copy.
    std::vector<uint16_t> features_f16(int layer) const {
        std::vector<uint16_t> a;
        features(layer, cfg_.n, cfg_.rank, cfg_.seed, a);
        return a;
    }
    /// The pair's slot (a fitted pair with a device slot), -1 none.
    int slot_of(int layer, int e, int s) const {
        auto it = pairs_.find(key(layer, e, s));
        return it == pairs_.end() ? -1 : it->second.slot;
    }
    bool fitted(int layer, int e, int s) const {
        auto it = pairs_.find(key(layer, e, s));
        return it != pairs_.end() && it->second.fitted;
    }
    int fit_count(int layer) const { return layer >= 0 && layer < cfg_.n_layers ? fit_n_[(size_t) layer] : 0; }
    size_t pair_count() const { return pairs_.size(); }
    /// The pair's B (n x r floats, fp16-rounded) or null; test hook.
    const std::vector<float>* pair_b(int layer, int e, int s) const {
        auto it = pairs_.find(key(layer, e, s));
        return it == pairs_.end() || !it->second.has_b ? nullptr : &it->second.B;
    }
    double gain(int layer, int e, int s) const {
        auto it = pairs_.find(key(layer, e, s));
        return it == pairs_.end() ? 0.0 : gain_of(it->second);
    }
    bool dirty() const { return dirty_; }
    void clear_dirty() const { dirty_ = false; }

    /// One sample of pair (layer, e, s): x, ys, ye are n floats; c_today the scale the router used for the pair (1 when none).  Non-finite
    /// samples are dropped.  The device writes it caused (a refit, a slot taken or freed, an eviction) are appended to ch.  Between tokens only.
    void add_sample(int layer, int e, int s, const float* x, const float* ys, const float* ye, double c_today, Changes& ch) {
        if (layer < 0 || layer >= cfg_.n_layers || e < 0 || e >= cfg_.n_exp || s < 0 || s >= cfg_.n_exp || e == s) return;
        const int n = cfg_.n, r = cfg_.rank;
        for (int j = 0; j < n; ++j)
            if (!std::isfinite(x[j]) || !std::isfinite(ys[j]) || !std::isfinite(ye[j])) return;
        if (!std::isfinite(c_today)) c_today = 1.0;
        const std::vector<float>& A = features_of(layer);
        std::vector<double> z((size_t) r, 0.0);
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            const float* a = &A[(size_t) k * n];
            for (int j = 0; j < n; ++j) acc += (double) a[j] * (double) x[j];
            z[(size_t) k] = acc;
        }
        Pair& p = get_or_create(layer, e, s, ch);
        p.last_tick = ++tick_;
        dirty_ = true;
        ++samples_;
        const uint64_t idx = p.seen++;
        if (idx % (uint64_t) kHoldEvery == (uint64_t) kHoldEvery - 1) {   // held out: the pair's current fit, not trained on
            double et = 0.0, e0 = 0.0, e1 = 0.0, ey = 0.0;
            for (int j = 0; j < n; ++j) {
                const double scalar = p.c_used * (double) ys[j];
                double pred = scalar;
                if (p.has_b) {
                    const float* bj = &p.B[(size_t) j * r];
                    for (int k = 0; k < r; ++k) pred += (double) bj[k] * z[(size_t) k];
                }
                const double dt = (double) ye[j] - c_today * (double) ys[j], d0 = (double) ye[j] - scalar, d1 = (double) ye[j] - pred;
                et += dt * dt;
                e0 += d0 * d0;
                e1 += d1 * d1;
                ey += (double) ye[j] * (double) ye[j];
            }
            push_ho(p, et, e0, e1, ey);
            gate(p, ch);
            return;
        }
        ++p.n_train;
        ++p.since_refit;
        double sxy = 0.0, sxx = 0.0;
        for (int j = 0; j < n; ++j) {
            sxy += (double) ys[j] * (double) ye[j];
            sxx += (double) ys[j] * (double) ys[j];
        }
        p.sxy += sxy;
        p.sxx += sxx;
        for (int k = 0; k < r; ++k) {
            for (int m = 0; m < r; ++m) p.zz[(size_t) k * r + m] += z[(size_t) k] * z[(size_t) m];
            float* zy = &p.zye[(size_t) k * n];
            float* zs = &p.zys[(size_t) k * n];
            const double zk = z[(size_t) k];
            for (int j = 0; j < n; ++j) {
                zy[j] += (float) (zk * (double) ye[j]);
                zs[j] += (float) (zk * (double) ys[j]);
            }
        }
        if (p.n_train >= (uint64_t) min_train() && (p.since_refit >= kRefitEvery || !p.has_b)) {
            refit(p);
            gate(p, ch);
            if (p.fitted && p.slot >= 0) push_slot(p, ch);   // the fit moved: the device's copy follows
        }
    }

    Summary summary() const {
        Summary s;
        s.pairs = pairs_.size();
        double br = 0, ar = 0, bf = 0, af = 0;
        for (const auto& kv : pairs_) {
            const Pair& p = kv.second;
            if (!(p.ring_n >= cfg_.hold && p.has_b)) continue;
            double st = 0, s1 = 0, sy = 0;
            for (int i = 0; i < cfg_.hold; ++i) st += p.rt[(size_t) i], s1 += p.r1[(size_t) i], sy += p.ry[(size_t) i];
            if (!(sy > 0.0)) continue;
            ++s.ready;
            br += std::sqrt(st / sy);
            ar += std::sqrt(s1 / sy);
            if (p.fitted) {
                ++s.fitted;
                bf += std::sqrt(st / sy);
                af += std::sqrt(s1 / sy);
                if (p.slot < 0) ++s.unslotted;
            }
        }
        if (s.ready > 0) s.before_ready = br / (double) s.ready, s.after_ready = ar / (double) s.ready;
        if (s.fitted > 0) s.before_fit = bf / (double) s.fitted, s.after_fit = af / (double) s.fitted;
        return s;
    }
    long long samples() const { return samples_; }

    // ---- persistence: whole or nothing.  Header (magic, version, n, rank, n_layers, n_exp, hold, seed, fp, pairs, bytes) + one fixed-size
    // record per pair (least recently sampled first) + an FNV-1a checksum of everything before it.  The statistics are saved; B is recomputed.
    bool save(const std::string& path, std::string& err) const {
        std::vector<const Pair*> ord;
        ord.reserve(pairs_.size());
        for (const auto& kv : pairs_) ord.push_back(&kv.second);
        std::sort(ord.begin(), ord.end(), [](const Pair* a, const Pair* b) { return a->last_tick < b->last_tick; });
        std::vector<uint8_t> o;
        o.reserve(header_bytes() + ord.size() * record_bytes() + 8);
        put_v<uint32_t>(o, kFileMagic);
        put_v<uint32_t>(o, kFileVersion);
        put_v<uint32_t>(o, (uint32_t) cfg_.n);
        put_v<uint32_t>(o, (uint32_t) cfg_.rank);
        put_v<uint32_t>(o, (uint32_t) cfg_.n_layers);
        put_v<uint32_t>(o, (uint32_t) cfg_.n_exp);
        put_v<uint32_t>(o, (uint32_t) cfg_.hold);
        put_v<uint32_t>(o, (uint32_t) ord.size());
        put_v<uint64_t>(o, cfg_.seed);
        put_v<uint64_t>(o, cfg_.fp);
        put_v<uint64_t>(o, (uint64_t) ord.size() * record_bytes());
        for (const Pair* p : ord) {
            put_v<uint32_t>(o, (uint32_t) p->layer);
            put_v<uint32_t>(o, (uint32_t) p->e);
            put_v<uint32_t>(o, (uint32_t) p->s);
            put_v<uint32_t>(o, (uint32_t) p->fitted);
            put_v<uint64_t>(o, p->seen);
            put_v<uint64_t>(o, p->n_train);
            put_v<double>(o, p->sxy);
            put_v<double>(o, p->sxx);
            put_v<int32_t>(o, p->ring_pos);
            put_v<int32_t>(o, p->ring_n);
            for (const std::vector<double>* rg : {&p->rt, &p->r0, &p->r1, &p->ry})
                put(o, rg->data(), (size_t) cfg_.hold * sizeof(double));
            put(o, p->zz.data(), p->zz.size() * sizeof(double));
            put(o, p->zye.data(), p->zye.size() * sizeof(float));
            put(o, p->zys.data(), p->zys.size() * sizeof(float));
        }
        put_v<uint64_t>(o, fnv(o.data(), o.size()));
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) {
            err = "cannot open " + tmp;
            return false;
        }
        bool ok = std::fwrite(o.data(), 1, o.size(), f) == o.size();
        ok = std::fclose(f) == 0 && ok;   // a write error that only shows at the close (a full disk) must not replace the good file
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {
            std::filesystem::remove(tmp, ec);
            err = "write failed";
            return false;
        }
        return true;
    }
    /// Reads the file; nothing is changed unless it is whole, of this version, this model and this configuration.  The device writes of the
    /// restored fits go to ch.  Returns false with err set when the file exists but was refused; a missing file is true with 0 pairs.
    bool load(const std::string& path, std::string& err, Changes& ch, size_t* got = nullptr) {
        if (got != nullptr) *got = 0;
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) return true;
        std::vector<uint8_t> b;
        uint8_t buf[1 << 16];
        for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) b.insert(b.end(), buf, buf + k);
        std::fclose(f);
        Reader rd{b.data(), b.size()};
        if (b.size() < header_bytes() + 8) return refuse(err, "file too short");
        if (rd.get<uint32_t>() != kFileMagic) return refuse(err, "bad magic");
        if (rd.get<uint32_t>() != kFileVersion) return refuse(err, "other version");
        const uint32_t n = rd.get<uint32_t>(), rank = rd.get<uint32_t>(), nl = rd.get<uint32_t>(), ne = rd.get<uint32_t>(), hold = rd.get<uint32_t>(),
                       cnt = rd.get<uint32_t>();
        const uint64_t seed = rd.get<uint64_t>(), fp = rd.get<uint64_t>(), bytes = rd.get<uint64_t>();
        if ((int) n != cfg_.n || (int) rank != cfg_.rank || (int) nl != cfg_.n_layers || (int) ne != cfg_.n_exp || (int) hold != cfg_.hold ||
            seed != cfg_.seed)
            return refuse(err, "other geometry or settings");
        if (fp != cfg_.fp) return refuse(err, "other model");
        if (bytes != (uint64_t) cnt * record_bytes() || b.size() != header_bytes() + (size_t) bytes + 8) return refuse(err, "size mismatch");
        uint64_t want = 0;
        std::memcpy(&want, b.data() + b.size() - 8, 8);
        if (want != fnv(b.data(), b.size() - 8)) return refuse(err, "checksum mismatch");
        std::vector<Pair> in;
        in.reserve(cnt);
        const size_t r = (size_t) cfg_.rank, nn = (size_t) cfg_.n;
        for (uint32_t i = 0; i < cnt; ++i) {
            Pair p;
            p.layer = (int) rd.get<uint32_t>();
            p.e = (int) rd.get<uint32_t>();
            p.s = (int) rd.get<uint32_t>();
            p.fitted = rd.get<uint32_t>() != 0;
            p.seen = rd.get<uint64_t>();
            p.n_train = rd.get<uint64_t>();
            p.sxy = rd.get<double>();
            p.sxx = rd.get<double>();
            p.ring_pos = rd.get<int32_t>();
            p.ring_n = rd.get<int32_t>();
            for (std::vector<double>* rg : {&p.rt, &p.r0, &p.r1, &p.ry}) {
                rg->assign((size_t) cfg_.hold, 0.0);
                rd.take(rg->data(), (size_t) cfg_.hold * sizeof(double));
            }
            p.zz.assign(r * r, 0.0);
            p.zye.assign(r * nn, 0.0f);
            p.zys.assign(r * nn, 0.0f);
            rd.take(p.zz.data(), p.zz.size() * sizeof(double));
            rd.take(p.zye.data(), p.zye.size() * sizeof(float));
            rd.take(p.zys.data(), p.zys.size() * sizeof(float));
            const bool sane = rd.ok && p.layer >= 0 && p.layer < cfg_.n_layers && p.e >= 0 && p.e < cfg_.n_exp && p.s >= 0 && p.s < cfg_.n_exp &&
                              p.e != p.s && p.ring_pos >= 0 && p.ring_pos < cfg_.hold && p.ring_n >= 0 && p.ring_n <= cfg_.hold &&
                              std::isfinite(p.sxy) && std::isfinite(p.sxx);
            if (!sane) return refuse(err, "a record is out of range");
            for (double v : p.zz)
                if (!std::isfinite(v)) return refuse(err, "a record is not finite");
            for (const std::vector<double>* rg : {&p.rt, &p.r0, &p.r1, &p.ry})
                for (double v : *rg)
                    if (!std::isfinite(v) || v < 0.0) return refuse(err, "a record is not finite");
            in.push_back(std::move(p));
        }
        // committed from here on: the file is whole
        pairs_.clear();
        std::fill(slot_used_.begin(), slot_used_.end(), false);
        std::fill(fit_n_.begin(), fit_n_.end(), 0);
        const size_t from = in.size() > (size_t) cfg_.max_pairs ? in.size() - (size_t) cfg_.max_pairs : 0;   // the least recently sampled go
        std::vector<uint64_t> keys;
        for (size_t i = from; i < in.size(); ++i) {
            Pair& p = in[i];
            p.last_tick = ++tick_;
            p.c_raw = p.sxx > 0.0 ? p.sxy / p.sxx : 1.0;
            p.c_used = std::min(kScalarClip, std::max(-kScalarClip, p.c_raw));
            if (p.n_train >= (uint64_t) min_train()) refit(p);
            const bool was = p.fitted;
            p.fitted = false;   // re-decided below from the saved window and the recomputed fit
            const uint64_t k = key(p.layer, p.e, p.s);
            keys.push_back(k);
            Pair& q = pairs_.emplace(k, std::move(p)).first->second;
            if (was) q.fitted = ready(q) && gain_of(q) >= cfg_.gain_revoke;
        }
        std::sort(keys.begin(), keys.end());   // slots in key order: the same restart gives the same table
        for (uint64_t k : keys) {
            Pair& q = pairs_.find(k)->second;
            if (q.fitted) assign_slot(q, ch);
        }
        if (got != nullptr) *got = pairs_.size();
        dirty_ = false;
        return true;
    }

private:
    struct Pair {
        int layer = 0, e = 0, s = 0;
        uint64_t last_tick = 0, seen = 0, n_train = 0;
        int since_refit = 0;
        double sxy = 0.0, sxx = 0.0, c_raw = 1.0, c_used = 1.0;
        bool has_b = false, fitted = false;
        int slot = -1;
        // the last `hold` held-out samples: today's error, the scalar alone, the fit, and |y_e|^2
        std::vector<double> rt, r0, r1, ry;
        int ring_pos = 0, ring_n = 0;
        std::vector<double> zz;        // r x r
        std::vector<float> zye, zys;   // r x n each
        std::vector<float> B;          // n x r, fp16-rounded
    };
    struct Reader {
        const uint8_t* p;
        size_t left;
        bool ok = true;
        void take(void* dst, size_t n) {
            if (!ok || left < n) {
                ok = false;
                return;
            }
            std::memcpy(dst, p, n);
            p += n;
            left -= n;
        }
        template <class T> T get() {
            T v{};
            take(&v, sizeof v);
            return v;
        }
    };
    static void put(std::vector<uint8_t>& o, const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        o.insert(o.end(), b, b + n);
    }
    template <class T> static void put_v(std::vector<uint8_t>& o, T v) { put(o, &v, sizeof v); }
    static uint64_t fnv(const uint8_t* p, size_t n) {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 0x100000001b3ULL;
        return h;
    }
    static bool refuse(std::string& err, const char* why) {
        err = why;
        return false;
    }
    static size_t header_bytes() { return 8 * 4 + 3 * 8; }   // 8 u32 (magic, version, n, rank, layers, experts, hold, pairs) + 3 u64 (seed, fp, bytes)
    size_t record_bytes() const {
        const size_t r = (size_t) cfg_.rank, n = (size_t) cfg_.n;
        return 4 * 4 + 8 * 2 + 8 * 2 + 4 * 2 + 4 * (size_t) cfg_.hold * 8 + r * r * 8 + 2 * r * n * 4;
    }
    static uint64_t key(int layer, int e, int s) { return ((uint64_t) layer << 40) | ((uint64_t) e << 20) | (uint64_t) s; }

    const std::vector<float>& features_of(int layer) {
        std::vector<float>& A = A_[(size_t) layer];
        if (A.empty()) {
            std::vector<uint16_t> a;
            features(layer, cfg_.n, cfg_.rank, cfg_.seed, a);
            A.resize(a.size());
            for (size_t i = 0; i < a.size(); ++i) A[i] = f16_to_f32(a[i]);   // the device's values
        }
        return A;
    }
    Pair& get_or_create(int layer, int e, int s, Changes& ch) {
        auto it = pairs_.find(key(layer, e, s));
        if (it != pairs_.end()) return it->second;
        if (pairs_.size() >= (size_t) cfg_.max_pairs) {   // the least recently sampled pair goes (its slot too)
            auto old = pairs_.end();
            for (auto q = pairs_.begin(); q != pairs_.end(); ++q)
                if (old == pairs_.end() || q->second.last_tick < old->second.last_tick) old = q;
            if (old != pairs_.end()) {
                if (old->second.slot >= 0) free_slot(old->second, ch);
                pairs_.erase(old);
            }
        }
        Pair p;
        p.layer = layer;
        p.e = e;
        p.s = s;
        const size_t r = (size_t) cfg_.rank, n = (size_t) cfg_.n;
        for (std::vector<double>* rg : {&p.rt, &p.r0, &p.r1, &p.ry}) rg->assign((size_t) cfg_.hold, 0.0);
        p.zz.assign(r * r, 0.0);
        p.zye.assign(r * n, 0.0f);
        p.zys.assign(r * n, 0.0f);
        return pairs_.emplace(key(layer, e, s), std::move(p)).first->second;
    }
    void push_ho(Pair& p, double et, double e0, double e1, double ey) {
        const size_t i = (size_t) p.ring_pos;
        p.rt[i] = et;
        p.r0[i] = e0;
        p.r1[i] = e1;
        p.ry[i] = ey;
        p.ring_pos = (p.ring_pos + 1) % cfg_.hold;
        if (p.ring_n < cfg_.hold) ++p.ring_n;
    }
    bool ready(const Pair& p) const { return p.has_b && p.ring_n >= cfg_.hold && p.n_train >= (uint64_t) min_train(); }
    // 1 - E_fit / min(E_scalar, E_today) over the window: the fit must beat both the pair's own scalar and the plain stand-in as served
    double gain_of(const Pair& p) const {
        if (p.ring_n < cfg_.hold) return 0.0;
        double e0 = 0.0, et = 0.0, e1 = 0.0;
        for (int i = 0; i < cfg_.hold; ++i) e0 += p.r0[(size_t) i], et += p.rt[(size_t) i], e1 += p.r1[(size_t) i];
        const double base = std::min(e0, et);
        return base > 0.0 ? 1.0 - e1 / base : 0.0;
    }
    void refit(Pair& p) {
        p.since_refit = 0;
        if (p.sxx > 0.0) {
            p.c_raw = p.sxy / p.sxx;
            p.c_used = std::min(kScalarClip, std::max(-kScalarClip, p.c_raw));
        }
        std::vector<float> B;
        if (!ridge_solve(p.zz.data(), p.zye.data(), p.zys.data(), p.c_used, cfg_.rank, cfg_.n, kLambdaRel, B)) return;
        for (float& v : B) {   // the device holds fp16: the host's held-out check uses the same numbers; an overflow refuses the fit
            const uint16_t h = f32_to_f16(v);
            v = f16_to_f32(h);
            if (!std::isfinite(v)) return;
        }
        p.B = std::move(B);
        p.has_b = true;
    }
    void gate(Pair& p, Changes& ch) {
        const bool rdy = ready(p);
        const double g = gain_of(p);
        if (!p.fitted && rdy && g >= cfg_.gain_fit) {
            p.fitted = true;
            assign_slot(p, ch);
        } else if (p.fitted && (!rdy || g < cfg_.gain_revoke)) {
            p.fitted = false;
            free_slot(p, ch);
        } else if (p.fitted && p.slot < 0) {
            assign_slot(p, ch);   // fitted without a slot (the table was full): a free one may exist now
        }
    }
    void push_slot(const Pair& p, Changes& ch) const {
        SlotChange sc;
        sc.slot = p.slot;
        sc.c = (float) p.c_used;
        sc.b.resize(p.B.size());
        for (size_t i = 0; i < p.B.size(); ++i) sc.b[i] = f32_to_f16(p.B[i]);
        ch.slots.push_back(std::move(sc));
    }
    void assign_slot(Pair& p, Changes& ch) {
        if (p.slot >= 0 || !p.has_b) return;
        for (size_t i = 0; i < slot_used_.size(); ++i)
            if (!slot_used_[i]) {
                slot_used_[i] = true;
                p.slot = (int) i;
                ++fit_n_[(size_t) p.layer];
                push_slot(p, ch);   // the data first, then the entry that points at it
                ch.lut.push_back(LutChange{p.layer, p.e, p.s, p.slot});
                return;
            }
    }
    void free_slot(Pair& p, Changes& ch) {
        if (p.slot < 0) return;
        ch.lut.push_back(LutChange{p.layer, p.e, p.s, -1});
        SlotChange sc;
        sc.slot = p.slot;
        ch.slots.push_back(std::move(sc));
        slot_used_[(size_t) p.slot] = false;
        --fit_n_[(size_t) p.layer];
        p.slot = -1;
    }

    Config cfg_;
    uint64_t tick_ = 0;
    long long samples_ = 0;
    mutable bool dirty_ = false;   // statistics changed since the last save
    std::unordered_map<uint64_t, Pair> pairs_;
    std::vector<std::vector<float>> A_;   // per layer, built on first use (fp16-rounded values as floats)
    std::vector<bool> slot_used_;
    std::vector<int> fit_n_;              // fitted pairs with a slot, per layer (the engine launches the z kernel only where > 0)
};

// ---- DS4_SUBFIT_SELFTEST=1: the fitting math on synthetic pairs with a known correction (no GPU, no model).  Prints one PASS / FAIL line.
inline bool selftest() {
    int bad = 0;
    auto chk = [&](bool ok, const char* what) {
        if (!ok) {
            ++bad;
            std::fprintf(stderr, "ds4: subfit selftest: FAIL %s\n", what);
        }
    };
    {   // fp16
        chk(f16_to_f32(f32_to_f16(1.0f)) == 1.0f && f16_to_f32(f32_to_f16(-2.5f)) == -2.5f, "f16 exact values");
        chk(std::fabs(f16_to_f32(f32_to_f16(0.1f)) - 0.1f) < 1e-4f, "f16 0.1");
        chk(!std::isfinite(f16_to_f32(f32_to_f16(1e6f))), "f16 overflow is inf");
    }
    Config cfg;
    cfg.n = 48;
    cfg.rank = 8;
    cfg.n_layers = 2;
    cfg.n_exp = 16;
    cfg.max_pairs = 4;
    cfg.max_slots = 4;
    cfg.hold = 16;
    cfg.fp = 0x1234;
    Learner L(cfg);
    const int n = cfg.n, r = cfg.rank;
    uint64_t rng = 99;
    auto gauss = [&]() {
        const double u1 = uniform_open(rng), u2 = uniform_open(rng);
        return (float) (std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    };
    {   // features: variance 1/n, fp16 values
        std::vector<uint16_t> a;
        features(0, n, r, cfg.seed, a);
        double s2 = 0.0;
        for (uint16_t h : a) s2 += (double) f16_to_f32(h) * f16_to_f32(h);
        const double var = s2 / (double) a.size() * (double) n;
        chk(var > 0.7 && var < 1.3, "features have variance 1/n");
    }
    // pair (0, 1, 2): ye = 0.6 ys + Bt z(x) + noise, z = A x (the learner's own fp16 features)
    std::vector<uint16_t> a16;
    features(0, n, r, cfg.seed, a16);
    std::vector<float> A(a16.size());
    for (size_t i = 0; i < a16.size(); ++i) A[i] = f16_to_f32(a16[i]);
    std::vector<float> Bt((size_t) n * r);
    for (float& v : Bt) v = 0.5f * gauss();
    Changes ch;
    std::vector<float> x(n), ys(n), ye(n), z(r);
    auto sample = [&](int e, int s, bool signal) {
        for (int j = 0; j < n; ++j) x[j] = gauss(), ys[j] = gauss();
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) acc += (double) A[(size_t) k * n + j] * x[j];
            z[k] = (float) acc;
        }
        for (int j = 0; j < n; ++j) {
            double v = 0.6 * ys[j] + 0.02 * gauss();
            if (signal)
                for (int k = 0; k < r; ++k) v += (double) Bt[(size_t) j * r + k] * z[k];
            else
                v = gauss();   // the true expert has nothing to do with the stand-in or the input
            ye[j] = (float) v;
        }
        L.add_sample(0, e, s, x.data(), ys.data(), ye.data(), 1.0, ch);
    };
    for (int i = 0; i < 20; ++i) sample(1, 2, true);   // too few samples: today's number stays
    chk(!L.fitted(0, 1, 2) && L.slot_of(0, 1, 2) < 0 && L.fit_count(0) == 0, "20 samples: not fitted");
    for (int i = 0; i < 400; ++i) sample(1, 2, true);
    chk(L.fitted(0, 1, 2) && L.slot_of(0, 1, 2) >= 0 && L.fit_count(0) == 1, "signal pair fitted with a slot");
    const double g = L.gain(0, 1, 2);
    chk(g > 0.9, "held-out gain above 0.9");
    if (const std::vector<float>* B = L.pair_b(0, 1, 2)) {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < Bt.size(); ++i) num += ((double) (*B)[i] - Bt[i]) * ((double) (*B)[i] - Bt[i]), den += (double) Bt[i] * Bt[i];
        chk(std::sqrt(num / den) < 0.15, "B recovers the known correction (ridge shrinkage allowed)");
    } else {
        chk(false, "pair has a B");
    }
    for (int i = 0; i < 400; ++i) sample(3, 4, false);   // noise pair: nothing to learn from the input
    chk(!L.fitted(0, 3, 4), "noise pair is not fitted");
    const Summary sm = L.summary();
    chk(sm.fitted == 1 && sm.before_fit > 0.3 && sm.after_fit < 0.3 * sm.before_fit, "summary: error before > 3x after on the fitted pair");
    bool lut_ok = false, data_ok = false;
    for (const LutChange& c : ch.lut) lut_ok = lut_ok || (c.layer == 0 && c.e == 1 && c.s == 2 && c.slot >= 0);
    for (const SlotChange& c : ch.slots) data_ok = data_ok || (c.slot >= 0 && c.b.size() == (size_t) n * r);
    chk(lut_ok && data_ok, "changes carry the LUT entry and the fp16 B");
    // eviction keeps the slot table consistent: fill past max_pairs with fresh pairs, the fitted one (the oldest) goes and frees its slot
    for (int e = 5; e < 10; ++e) sample(e, e + 1, false);
    chk(L.pair_count() <= (size_t) cfg.max_pairs && L.fit_count(0) == 0 && L.slot_of(0, 1, 2) < 0, "eviction frees the slot");
    // persistence: whole or nothing
    Learner M(cfg);
    for (int i = 0; i < 420; ++i) {
        // rebuild a fitted pair in M the same way
        for (int j = 0; j < n; ++j) x[j] = gauss(), ys[j] = gauss();
        for (int k = 0; k < r; ++k) {
            double acc = 0.0;
            for (int j = 0; j < n; ++j) acc += (double) A[(size_t) k * n + j] * x[j];
            z[k] = (float) acc;
        }
        for (int j = 0; j < n; ++j) {
            double v = 0.6 * ys[j] + 0.02 * gauss();
            for (int k = 0; k < r; ++k) v += (double) Bt[(size_t) j * r + k] * z[k];
            ye[j] = (float) v;
        }
        Changes c2;
        M.add_sample(0, 1, 2, x.data(), ys.data(), ye.data(), 1.0, c2);
    }
    chk(M.fitted(0, 1, 2), "second learner fitted");
    std::error_code ec;
    const std::string path = (std::filesystem::temp_directory_path(ec) / "ds4_subfit_selftest.bin").string();
    std::string err;
    chk(M.save(path, err), "save");
    {
        Learner N(cfg);
        Changes c3;
        size_t got = 0;
        chk(N.load(path, err, c3, &got) && got == 1 && N.fitted(0, 1, 2) && N.slot_of(0, 1, 2) >= 0 && c3.any(), "load restores the fit and its slot");
        const std::vector<float>* b1 = M.pair_b(0, 1, 2);
        const std::vector<float>* b2 = N.pair_b(0, 1, 2);
        double dn = 0.0, dd = 0.0;   // (the saved B may lag the statistics by < kRefitEvery samples: the restored one is refit from them)
        if (b1 != nullptr && b2 != nullptr && b1->size() == b2->size())
            for (size_t i = 0; i < b1->size(); ++i) dn += ((double) (*b1)[i] - (*b2)[i]) * ((double) (*b1)[i] - (*b2)[i]), dd += (double) (*b1)[i] * (*b1)[i];
        chk(dd > 0.0 && std::sqrt(dn / dd) < 0.05, "restored B matches the saved one");
        Config other = cfg;
        other.fp = 7;
        Learner W(other);   // another model: refused, nothing taken
        Changes c4;
        chk(!W.load(path, err, c4, &got) && W.pair_count() == 0 && !c4.any(), "other model refused");
        Config shape = cfg;
        shape.rank = 4;
        Learner S(shape);
        chk(!S.load(path, err, c4, &got) && S.pair_count() == 0, "other rank refused");
    }
    {   // a file cut short or with one flipped byte is refused whole
        std::vector<uint8_t> bytes;
        if (std::FILE* f = std::fopen(path.c_str(), "rb")) {
            uint8_t buf[4096];
            for (size_t k; (k = std::fread(buf, 1, sizeof buf, f)) > 0;) bytes.insert(bytes.end(), buf, buf + k);
            std::fclose(f);
        }
        chk(bytes.size() > 100, "file written");
        for (int variant = 0; variant < 2 && bytes.size() > 100; ++variant) {
            std::vector<uint8_t> v = bytes;
            if (variant == 0) v.resize(v.size() - 5);
            else v[v.size() / 2] ^= 0x40;
            const std::string bad_path = path + ".bad";
            if (std::FILE* f = std::fopen(bad_path.c_str(), "wb")) {
                std::fwrite(v.data(), 1, v.size(), f);
                std::fclose(f);
            }
            Learner N(cfg);
            Changes c5;
            size_t got = 0;
            chk(!N.load(bad_path, err, c5, &got) && N.pair_count() == 0 && !c5.any(), variant == 0 ? "truncated file refused" : "corrupt file refused");
            std::filesystem::remove(bad_path, ec);
        }
        Learner N(cfg);
        Changes c6;
        size_t got = 1;
        chk(N.load(path + ".nope", err, c6, &got) && got == 0, "a missing file is a fresh start");
    }
    std::filesystem::remove(path, ec);
    std::fprintf(stderr, "ds4: subfit selftest: %s (held-out gain %.3f, error before/after on the fitted pair %.3f/%.3f)\n", bad == 0 ? "PASS" : "FAIL", g,
                 sm.before_fit, sm.after_fit);
    return bad == 0;
}

}  // namespace ds4sf
