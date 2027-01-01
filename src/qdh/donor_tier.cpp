// src/qdh/donor_tier.cpp - QDH phase 2, donor pool (v3): the host RAM tier and its reader thread (see include/strata/qdh/donor_tier.hpp).
#include "strata/core/conversation_memory.hpp"
#include "strata/core/engine_scope.hpp"
#include "strata/qdh/donor_tier.hpp"

#include "strata/qdh/row.hpp"

#include <algorithm>
#include <atomic>
#ifndef _WIN32
#include <sys/mman.h>
#endif
#include <cstdint>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <cstdio>

namespace strata::qdh {

namespace {
std::mutex g_tiers_mu;
std::vector<DonorTier*> g_tiers;   // the live tiers, for give_back_all
std::atomic<uint64_t> g_floor{0};  // free RAM to leave (0: not set, the budget alone bounds a tier)
}  // namespace

void DonorTier::set_ram_floor(uint64_t bytes) { g_floor.store(bytes); }

bool DonorBlob::alloc(size_t n) {
#ifdef _WIN32
    data = static_cast<uint8_t*>(_aligned_malloc(n, 64));
#else
    void* m = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    data = m == MAP_FAILED ? nullptr : static_cast<uint8_t*>(m);   // page aligned
#endif
    bytes = data != nullptr ? n : 0;
    return data != nullptr;
}

DonorBlob::~DonorBlob() {
#ifdef _WIN32
    _aligned_free(data);
#else
    if (data != nullptr) munmap(data, bytes);
#endif
}

uint64_t DonorTier::budget_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return budget_;
}

uint64_t DonorTier::give_back_all(uint64_t bytes) {
    std::lock_guard<std::mutex> all(g_tiers_mu);
    uint64_t got = 0;
    for (DonorTier* t : g_tiers) {
        std::lock_guard<std::mutex> lk(t->mu_);
        while (got < bytes && !t->lru_.empty()) {
            const uint64_t b = t->lru_.back().blob->bytes;
            t->used_ -= b;
            t->index_.erase(t->lru_.back().key);
            t->lru_.pop_back();
            got += b;
            t->budget_ = t->used_;
        }
    }
#ifdef __GLIBC__
    if (got > 0) malloc_trim(0);   // the freed blobs go back to the system, not just to the allocator
#endif
    return got;
}

DonorTier::DonorTier(uint64_t budget_bytes, int n_rows) : budget_(budget_bytes), stats_((size_t) (n_rows > 0 ? n_rows : 1)) {
    thread_ = strata::core::spawn_in_engine(strata::core::t_engine, [this] { reader(); });
    std::lock_guard<std::mutex> all(g_tiers_mu);
    g_tiers.push_back(this);
}

DonorTier::~DonorTier() {
    {
        std::lock_guard<std::mutex> all(g_tiers_mu);
        g_tiers.erase(std::remove(g_tiers.begin(), g_tiers.end(), this), g_tiers.end());
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        queue_.clear();
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
}

std::shared_ptr<const DonorBlob> DonorTier::get(int row, int64_t expert) {
    const uint64_t key = key_of(row, expert);
    std::lock_guard<std::mutex> lk(mu_);
    const bool ok_row = row >= 0 && (size_t) row < stats_.size();
    auto it = index_.find(key);
    if (it == index_.end()) {
        if (ok_row) stats_[(size_t) row].misses++;
        return nullptr;
    }
    lru_.splice(lru_.begin(), lru_, it->second);   // most recently used
    if (ok_row) stats_[(size_t) row].hits++;
    return it->second->blob;
}

std::shared_ptr<const DonorBlob> DonorTier::peek(int row, int64_t expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = index_.find(key_of(row, expert));
    return it == index_.end() ? nullptr : it->second->blob;
}

std::shared_ptr<const DonorBlob> DonorTier::fetch(int row, int64_t expert, const std::shared_ptr<const QdhRow>& src) {
    if (auto have = get(row, expert)) return have;
    std::shared_ptr<DonorBlob> blob = read(row, expert, src.get());
    if (!blob) return nullptr;
    std::lock_guard<std::mutex> lk(mu_);
    if (blob->bytes <= budget_) insert_locked(key_of(row, expert), blob);
    return blob;
}

std::shared_ptr<DonorBlob> DonorTier::read(int row, int64_t expert, const QdhRow* src) {
    // the read itself, outside the lock: a file read of one expert's three slices
    auto blob = std::make_shared<DonorBlob>();
    std::string err;
    bool ok = src != nullptr;
    if (ok) {
        const size_t bytes = src->native_format().bytes;
        ok = blob->alloc(bytes);
        if (!ok) err = "no memory for the expert";
        ok = ok && src->read_blob(expert, blob->data, err);
    }
    std::lock_guard<std::mutex> lk(mu_);
    const bool ok_row = row >= 0 && (size_t) row < stats_.size();
    if (!ok) {
        if (ok_row) stats_[(size_t) row].read_fails++;
        if (ok_row && stats_[(size_t) row].read_fails == 1)
            std::fprintf(stderr, "strata qdh: donor pool read failed (%s)\n", err.c_str());
        return nullptr;
    }
    if (ok_row) {
        stats_[(size_t) row].ssd_reads++;
        stats_[(size_t) row].bytes_read += blob->bytes;
    }
    return blob;
}

bool DonorTier::resident(int row, int64_t expert) const {
    std::lock_guard<std::mutex> lk(mu_);
    return index_.find(key_of(row, expert)) != index_.end();
}

int64_t DonorTier::best_resident(int row, const float* score, int64_t n, const int32_t* taken, size_t nt) const {
    std::lock_guard<std::mutex> lk(mu_);
    int64_t best = -1;
    for (int64_t e = 0; e < n; ++e) {
        if (best >= 0 && score[e] <= score[best]) continue;
        bool used = false;
        for (size_t i = 0; i < nt; ++i) used = used || taken[i] == e;
        if (!used && index_.find(key_of(row, e)) != index_.end()) best = e;
    }
    return best;
}

void DonorTier::request(int row, int64_t expert, std::shared_ptr<const QdhRow> src) {
    if (!src || budget_ == 0) return;
    const uint64_t key = key_of(row, expert);
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_ || index_.count(key) != 0 || inflight_.count(key) != 0) return;
        inflight_[key] = true;
        queue_.push_back(Task{key, row, expert, std::move(src)});
    }
    cv_.notify_one();
}

DonorTier::RowStats DonorTier::stats(int row) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (row < 0 || (size_t) row >= stats_.size()) return RowStats{};
    return stats_[(size_t) row];
}

uint64_t DonorTier::resident_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return used_;
}

size_t DonorTier::resident_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return index_.size();
}

// Evicts least recently used blobs until `blob` fits, then inserts it at the front.  A blob larger than the whole budget is not kept.
// Called with mu_ held.
void DonorTier::insert_locked(uint64_t key, std::shared_ptr<const DonorBlob> blob) {
    const uint64_t bytes = blob->bytes;
    if (index_.count(key) != 0) return;
    // the free-memory floor: this blob is already allocated, so less than the floor free means the tier may not grow by it;
    // it keeps at most what it holds now less the shortfall, for good (the budget only shrinks, as with give_back_all)
    if (const uint64_t floor = g_floor.load(); floor > 0) {
        const auto mem = strata::core::sample_host_memory();
        if (mem && mem->available < floor) {
            const uint64_t short_by = floor - mem->available;
            budget_ = std::min(budget_, used_ > short_by ? used_ - short_by : 0);
        }
    }
    while (used_ + bytes > budget_ && !lru_.empty()) {
        used_ -= lru_.back().blob->bytes;
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    if (used_ + bytes > budget_) return;
    lru_.push_front(Entry{key, std::move(blob)});
    index_[key] = lru_.begin();
    used_ += bytes;
}

void DonorTier::reader() {
    for (;;) {
        Task t;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [this] { return stop_ || !queue_.empty(); });
            if (stop_) return;
            t = std::move(queue_.front());
            queue_.pop_front();
        }
        auto blob = read(t.row, t.expert, t.src.get());
        std::lock_guard<std::mutex> lk(mu_);
        inflight_.erase(t.key);
        if (!blob) continue;
        if (blob->bytes > budget_) {
            if (t.row >= 0 && (size_t) t.row < stats_.size()) stats_[(size_t) t.row].dropped++;
            continue;
        }
        insert_locked(t.key, std::move(blob));
    }
}

}  // namespace strata::qdh
