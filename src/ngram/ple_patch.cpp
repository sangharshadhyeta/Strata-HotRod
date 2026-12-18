// src/ngram/ple_patch.cpp - see include/strata/ngram/ple_patch.hpp.
#include "strata/ngram/ple_patch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace strata::ngram {

namespace {

constexpr char kMagic[8] = {'S', 'T', 'R', 'P', 'L', 'E', 'P', '1'};
constexpr uint32_t kFileVersion = 1;

struct Fnv {
    uint64_t h = 1469598103934665603ull;
    void bytes(const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    }
    template <class T> void pod(const T& v) { bytes(&v, sizeof v); }
};

std::string hex16(uint64_t v) {
    char b[17];
    std::snprintf(b, sizeof b, "%016llx", (unsigned long long) v);
    return b;
}

}  // namespace

PlePatch::PlePatch(uint32_t dim, uint64_t n_rows, float alpha) : dim_(dim), n_rows_(n_rows), alpha_(alpha) {}

size_t PlePatch::size() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return rows_.size();
}

uint64_t PlePatch::clock() const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    return clock_;
}

void PlePatch::clear() {
    std::unique_lock<std::shared_mutex> lk(mu_);
    rows_.clear();
    clock_ = 0;
    empty_.store(true, std::memory_order_release);
    version_.fetch_add(1, std::memory_order_acq_rel);
}

float PlePatch::decay_factor(uint64_t last) const {
    if (alpha_ == 1.0f || clock_ <= last) return 1.0f;
    return std::pow(alpha_, (float) (clock_ - last));
}

bool PlePatch::write_block(const PatchEvent* events, size_t n, std::string& err) {
    if (n == 0) return true;
    for (size_t i = 0; i < n; ++i) {
        const PatchEvent& e = events[i];
        if (e.row >= n_rows_) { err = "ple patch: event " + std::to_string(i) + " addresses row " + std::to_string(e.row) + " of a " + std::to_string(n_rows_) + "-row table"; return false; }
        if (!(e.beta >= 0.0f && e.beta <= 1.0f)) { err = "ple patch: event " + std::to_string(i) + " has a gate outside [0, 1]"; return false; }
        if (e.v == nullptr) { err = "ple patch: event " + std::to_string(i) + " has no target"; return false; }
        for (uint32_t k = 0; k < dim_; ++k)
            if (!std::isfinite(e.v[k])) { err = "ple patch: event " + std::to_string(i) + " has a non-finite target value"; return false; }
    }
    // group by row: n_j, sum beta, sum beta * v
    struct Acc { uint32_t n = 0; double sum_beta = 0.0; std::vector<double> sum_bv; };
    std::unordered_map<uint32_t, Acc> acc;
    for (size_t i = 0; i < n; ++i) {
        Acc& a = acc[events[i].row];
        if (a.sum_bv.empty()) a.sum_bv.assign(dim_, 0.0);
        ++a.n;
        a.sum_beta += events[i].beta;
        for (uint32_t k = 0; k < dim_; ++k) a.sum_bv[k] += (double) events[i].beta * (double) events[i].v[k];
    }
    std::unique_lock<std::shared_mutex> lk(mu_);
    ++clock_;                                            // the block clock advances once per block
    for (auto& kv : acc) {
        Row& r = rows_[kv.first];
        if (r.delta.empty()) { r.delta.assign(dim_, 0.0f); r.last = clock_; }
        if (alpha_ != 1.0f) {                            // bring the row to its decayed value before writing
            const float f = decay_factor(r.last);
            for (uint32_t k = 0; k < dim_; ++k) r.delta[k] *= f;
        }
        const double inv = 1.0 / (double) kv.second.n;
        const double w = kv.second.sum_beta * inv;       // w_j, in [0, 1]
        for (uint32_t k = 0; k < dim_; ++k)
            r.delta[k] = (float) ((1.0 - w) * (double) r.delta[k] + kv.second.sum_bv[k] * inv);
        ++r.count;
        r.last = clock_;
    }
    empty_.store(rows_.empty(), std::memory_order_release);
    version_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

bool PlePatch::add_row(uint32_t row, float* out) const {
    if (empty()) return false;
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = rows_.find(row);
    if (it == rows_.end()) return false;
    const float f = decay_factor(it->second.last);
    const float* d = it->second.delta.data();
    if (f == 1.0f) for (uint32_t k = 0; k < dim_; ++k) out[k] += d[k];
    else for (uint32_t k = 0; k < dim_; ++k) out[k] += f * d[k];
    return true;
}

void PlePatch::add_rows(const uint32_t* rows, size_t n, float* out) const {
    if (empty()) return;
    std::shared_lock<std::shared_mutex> lk(mu_);
    for (size_t i = 0; i < n; ++i) {
        auto it = rows_.find(rows[i]);
        if (it == rows_.end()) continue;
        const float f = decay_factor(it->second.last);
        const float* d = it->second.delta.data();
        float* o = out + i * dim_;
        if (f == 1.0f) for (uint32_t k = 0; k < dim_; ++k) o[k] += d[k];
        else for (uint32_t k = 0; k < dim_; ++k) o[k] += f * d[k];
    }
}

bool PlePatch::get_row(uint32_t row, float* delta_out, uint32_t* count_out) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    auto it = rows_.find(row);
    if (it == rows_.end()) return false;
    const float f = decay_factor(it->second.last);
    for (uint32_t k = 0; k < dim_; ++k) delta_out[k] = f * it->second.delta[k];
    if (count_out) *count_out = it->second.count;
    return true;
}

std::string PlePatch::digest() const {
    if (empty()) return {};
    std::shared_lock<std::shared_mutex> lk(mu_);
    std::vector<uint32_t> keys;
    keys.reserve(rows_.size());
    for (const auto& kv : rows_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    Fnv h;
    h.pod(dim_); h.pod(n_rows_); h.pod(alpha_); h.pod(clock_);
    for (uint32_t key : keys) {
        const Row& r = rows_.at(key);
        h.pod(key); h.pod(r.count); h.pod(r.last);
        h.bytes(r.delta.data(), r.delta.size() * sizeof(float));
    }
    return hex16(h.h);
}

bool PlePatch::save(const std::string& path, std::string& err) const {
    std::shared_lock<std::shared_mutex> lk(mu_);
    std::vector<uint32_t> keys;
    keys.reserve(rows_.size());
    for (const auto& kv : rows_) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "ple patch: cannot write " + tmp; return false; }
    Fnv h;
    bool ok = true;
    auto put = [&](const void* p, size_t n) { h.bytes(p, n); ok = ok && std::fwrite(p, 1, n, f) == n; };
    const uint64_t n_entries = keys.size();
    put(kMagic, sizeof kMagic);
    put(&kFileVersion, sizeof kFileVersion);
    put(&dim_, sizeof dim_);
    put(&n_rows_, sizeof n_rows_);
    put(&alpha_, sizeof alpha_);
    put(&clock_, sizeof clock_);
    put(&n_entries, sizeof n_entries);
    for (uint32_t key : keys) {
        const Row& r = rows_.at(key);
        put(&key, sizeof key); put(&r.count, sizeof r.count); put(&r.last, sizeof r.last);
        put(r.delta.data(), r.delta.size() * sizeof(float));
    }
    const uint64_t sum = h.h;
    ok = ok && std::fwrite(&sum, 1, sizeof sum, f) == sizeof sum;
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) { std::remove(tmp.c_str()); err = "ple patch: write to " + tmp + " failed"; return false; }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); err = "ple patch: cannot move " + tmp + " to " + path; return false; }
    return true;
}

bool PlePatch::load(const std::string& path, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "ple patch: cannot open " + path; return false; }
    Fnv h;
    bool ok = true;
    auto get = [&](void* p, size_t n) { const bool r = std::fread(p, 1, n, f) == n; if (r) h.bytes(p, n); ok = ok && r; return r; };
    char magic[8]; uint32_t ver = 0, dim = 0; uint64_t n_rows = 0, clock = 0, n_entries = 0; float alpha = 1.0f;
    if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) { std::fclose(f); err = "ple patch: " + path + " is not a patch file"; return false; }
    get(&ver, 4); get(&dim, 4); get(&n_rows, 8); get(&alpha, 4); get(&clock, 8); get(&n_entries, 8);
    if (!ok) { std::fclose(f); err = "ple patch: " + path + " is truncated"; return false; }
    if (ver != kFileVersion) { std::fclose(f); err = "ple patch: " + path + " is format version " + std::to_string(ver) + ", this engine reads " + std::to_string(kFileVersion); return false; }
    if (dim != dim_) { std::fclose(f); err = "ple patch: " + path + " is for a table with " + std::to_string(dim) + "-value rows, this table has " + std::to_string(dim_); return false; }
    if (n_rows != n_rows_) { std::fclose(f); err = "ple patch: " + path + " is for a table of " + std::to_string(n_rows) + " rows, this table has " + std::to_string(n_rows_); return false; }
    if (!(alpha > 0.0f && alpha <= 1.0f) || n_entries > n_rows) { std::fclose(f); err = "ple patch: " + path + " has an impossible header"; return false; }
    std::unordered_map<uint32_t, Row> rows;
    rows.reserve((size_t) n_entries);
    for (uint64_t i = 0; i < n_entries && ok; ++i) {
        uint32_t key = 0; Row r;
        r.delta.resize(dim);
        get(&key, 4); get(&r.count, 4); get(&r.last, 8);
        get(r.delta.data(), (size_t) dim * sizeof(float));
        if (!ok) break;
        if (key >= n_rows_ || r.last > clock) { std::fclose(f); err = "ple patch: " + path + " has a row outside the table or a clock in the future"; return false; }
        rows.emplace(key, std::move(r));
    }
    uint64_t sum = 0;
    const uint64_t want = h.h;
    ok = ok && std::fread(&sum, 1, sizeof sum, f) == sizeof sum;
    std::fclose(f);
    if (!ok) { err = "ple patch: " + path + " is truncated"; return false; }
    if (sum != want) { err = "ple patch: " + path + " fails its checksum (damaged)"; return false; }
    std::unique_lock<std::shared_mutex> lk(mu_);
    rows_ = std::move(rows);
    alpha_ = alpha;
    clock_ = clock;
    empty_.store(rows_.empty(), std::memory_order_release);
    version_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

std::unique_ptr<PlePatch> PlePatch::open(const std::string& path, uint32_t dim, uint64_t n_rows, std::string& err) {
    auto p = std::make_unique<PlePatch>(dim, n_rows);
    if (!p->load(path, err)) return nullptr;
    return p;
}

}  // namespace strata::ngram
