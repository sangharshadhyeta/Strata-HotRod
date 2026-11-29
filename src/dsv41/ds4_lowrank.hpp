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
// u32 experts; then records, each appended whole: u32 layer, u32 expert, u32 rank r, then six matrices of fp16, row-major:
//   Bg [I][r], Ag [r][D], Bu [I][r], Au [r][D], Bd [D][r], Ad [r][I]
// A record cut short at the end is read later, when complete.  The file is never rewritten and never deleted by this code.
//
// NOT here: the builder that fits the copies from the expert weights.  The copy file is not created by the engine yet, so
// nothing is served until a builder writes one (see docs/Q4-Q7-ds.md, "What is missing").
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::ds4 {

class LowRank {
public:
    struct Pick {   // one skipped pick of a decode token: its token row, expert and router weight
        int t;
        int e;
        float w;
    };

    static constexpr uint32_t kCopyMagic = 0x3144524cu;   // "LRD1"
    static constexpr uint32_t kSkipMagic = 0x314b534cu;   // "LSK1"
    static constexpr int kMaxRank = 1024;                 // a record's rank above this is refused (the file is not for this engine)
    static constexpr uint64_t kCheckEvery = 4096;         // calls between looks at lowrank.bin while copies arrive
    static constexpr uint64_t kCheckQuietEvery = 1u << 20; // ... and once nothing new has come for kQuietChecks looks
    static constexpr int kQuietChecks = 3;
    static constexpr uint64_t kLineEvery = 1024;          // decode steps between the stderr lines (when active)
    static constexpr uint64_t kDecayEvery = 4096;         // decode steps between halvings of the skip counts (then they are saved)

    bool on() const { return on_; }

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
                             "a skipped pick takes its copy's output when one exists (a copy builder is not in the engine yet)\n",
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
        const Copy& c = it->second;
        const int r = c.rank, D = dim_, I = ff_;
        t_.resize((size_t) r);
        g_.resize((size_t) I);
        u_.resize((size_t) I);
        h_.resize((size_t) I);
        matvec(c.ag.data(), r, D, x, t_.data());         // t = Ag x
        matvec(c.bg.data(), I, r, t_.data(), g_.data()); // g = Bg t
        matvec(c.au.data(), r, D, x, t_.data());         // t = Au x
        matvec(c.bu.data(), I, r, t_.data(), u_.data()); // u = Bu t
        for (int i = 0; i < I; ++i) {
            float gv = g_[(size_t) i], uv = u_[(size_t) i];
            if (lim_ > 0.0f) {   // the expert's SwiGLU clamp, as the CPU lane applies it (gate from above, up both ways)
                gv = std::min(gv, lim_);
                uv = std::min(std::max(uv, -lim_), lim_);
            }
            h_[(size_t) i] = gv / (1.0f + std::exp(-gv)) * uv;
        }
        matvec(c.ad.data(), r, I, h_.data(), t_.data()); // t = Ad h
        matvec(c.bd.data(), D, r, t_.data(), out);       // out = Bd t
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

private:
    struct Copy {
        int rank = 0;
        std::vector<float> bg, ag, bu, au, bd, ad;
    };

    static uint64_t key(int layer, int expert) { return ((uint64_t) (uint32_t) layer << 32) | (uint32_t) expert; }
    int layer_count() const {
        int c = 0;
        for (uint8_t v : layer_on_) c += v ? 1 : 0;
        return c;
    }
    bool layer_is_on(int layer) const { return layer >= 0 && layer < nl_ && layer_on_[(size_t) layer] != 0; }

    // fp16 to float (IEEE binary16)
    static float h2f(uint16_t h) {
        const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
        float v;
        if (e == 0) v = std::ldexp((float) m, -24);
        else if (e == 31) v = m ? std::nanf("") : INFINITY;
        else v = std::ldexp((float) (m + 1024u), (int) e - 25);
        return s ? -v : v;
    }
    static void to_float(const std::vector<uint16_t>& src, size_t at, size_t n, std::vector<float>& dst) {
        dst.resize(n);
        for (size_t i = 0; i < n; ++i) dst[i] = h2f(src[at + i]);
    }
    // y[rows] = M[rows][cols] v[cols]
    static void matvec(const float* M, int rows, int cols, const float* v, float* y) {
        for (int i = 0; i < rows; ++i) {
            const float* m = M + (size_t) i * (size_t) cols;
            float s = 0.0f;
            for (int j = 0; j < cols; ++j) s += m[j] * v[j];
            y[i] = s;
        }
    }

    // Reads the copies appended to lowrank.bin since the last read.  A header or record that is not for this model stops the reading
    // (bad_); a record cut short is left for a later read.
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
            uint32_t rec[3] = {};
            f.read((char*) rec, sizeof rec);
            if (f.gcount() != (std::streamsize) sizeof rec) break;
            const uint32_t layer = rec[0], expert = rec[1], rank = rec[2];
            if (layer >= (uint32_t) nl_ || expert >= (uint32_t) n_ || rank == 0 || rank > (uint32_t) kMaxRank) {
                bad_ = true;
                std::fprintf(stderr, "ds4: low-rank copies: %s has a record that is not for this model (layer %u, expert %u, rank %u); not read further\n",
                             path.c_str(), layer, expert, rank);
                break;
            }
            const size_t I = (size_t) ff_, D = (size_t) dim_, r = rank;
            const size_t n_each[6] = {I * r, r * D, I * r, r * D, D * r, r * I};
            size_t total = 0;
            for (size_t q : n_each) total += q;
            std::vector<uint16_t> raw(total);
            f.read((char*) raw.data(), (std::streamsize) (total * 2));
            if (f.gcount() != (std::streamsize) (total * 2)) break;   // cut short: read when complete
            Copy c;
            c.rank = (int) rank;
            size_t at = 0;
            to_float(raw, at, n_each[0], c.bg); at += n_each[0];
            to_float(raw, at, n_each[1], c.ag); at += n_each[1];
            to_float(raw, at, n_each[2], c.bu); at += n_each[2];
            to_float(raw, at, n_each[3], c.au); at += n_each[3];
            to_float(raw, at, n_each[4], c.bd); at += n_each[4];
            to_float(raw, at, n_each[5], c.ad);
            copies_[key((int) layer, (int) expert)] = std::move(c);
            off_ += sizeof rec + total * 2;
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

    bool on_ = false;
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
    std::vector<float> t_, g_, u_, h_;   // scratch (lane thread only)
};

}  // namespace strata::ds4
