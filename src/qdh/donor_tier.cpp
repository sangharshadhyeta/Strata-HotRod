// src/qdh/donor_tier.cpp - QDH phase 2, donor pool (v3): the host RAM tier and its reader thread (see include/strata/qdh/donor_tier.hpp).
#include "strata/core/engine_scope.hpp"
#include "strata/qdh/donor_tier.hpp"

#include "strata/qdh/row.hpp"

#include <cstdint>
#include <cstdio>

namespace strata::qdh {

DonorTier::DonorTier(uint64_t budget_bytes, int n_rows) : budget_(budget_bytes), stats_((size_t) (n_rows > 0 ? n_rows : 1)) {
    thread_ = strata::core::spawn_in_engine(strata::core::t_engine, [this] { reader(); });
}

DonorTier::~DonorTier() {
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
        // the read itself, outside the lock: a file read of one expert's three slices
        auto blob = std::make_shared<DonorBlob>();
        std::string err;
        bool ok = t.src != nullptr;
        if (ok) {
            const size_t bytes = t.src->native_format().bytes;
            blob->bytes = bytes;
            blob->raw.assign(bytes + 64, 0);
            const uintptr_t p = reinterpret_cast<uintptr_t>(blob->raw.data());
            blob->data = blob->raw.data() + ((64 - (p & 63)) & 63);
            ok = t.src->read_blob(t.expert, blob->data, err);
        }
        std::lock_guard<std::mutex> lk(mu_);
        inflight_.erase(t.key);
        const bool ok_row = t.row >= 0 && (size_t) t.row < stats_.size();
        if (!ok) {
            if (ok_row) stats_[(size_t) t.row].read_fails++;
            if (ok_row && stats_[(size_t) t.row].read_fails == 1)
                std::fprintf(stderr, "strata qdh: donor pool read failed (%s); that pick stays a miss\n", err.c_str());
            continue;
        }
        if (ok_row) {
            stats_[(size_t) t.row].ssd_reads++;
            stats_[(size_t) t.row].bytes_read += blob->bytes;
        }
        if (blob->bytes > budget_) {
            if (ok_row) stats_[(size_t) t.row].dropped++;
            continue;
        }
        insert_locked(t.key, std::move(blob));
    }
}

}  // namespace strata::qdh
