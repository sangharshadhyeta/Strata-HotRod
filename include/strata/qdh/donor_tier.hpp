// include/strata/qdh/donor_tier.hpp - QDH phase 2, donor pool (v3): the host RAM tier of the donor experts.
//
// The tier holds RAW NATIVE BLOBS of donor experts as the donor pack stores them (gate | up | down, quantised, the layout
// native_expert_forward reads), keyed by (pool row, expert), under one byte budget (pool_ram_mib), least recently used out
// first.  A pick whose blob is not here is read when it is needed (fetch, on the calling thread) and computed in the same window:
// a donor expert is never left out for being on the drive.  request() is the read-ahead: one reader thread in the background.  Blobs are shared pointers, so an
// eviction never frees a blob that a compute still reads.
//
// Thread safety: get / request / stats may be called from the host thread while the reader thread runs; all shared state is
// under one mutex.  The reader calls QdhRow::read_blob, which only reads files (QdhRow is read-only after open).
#pragma once

#include <cstdint>
#include <condition_variable>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <deque>
#include <vector>

namespace strata::qdh {

class QdhRow;

/// One expert's raw blob: `data` points 64-byte aligned into `raw`; `bytes` long.
struct DonorBlob {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    DonorBlob() = default;
    DonorBlob(const DonorBlob&) = delete;
    DonorBlob& operator=(const DonorBlob&) = delete;
    ~DonorBlob();
    /// Room for `n` bytes, mapped on its own: dropping the blob returns the memory to the system at once (the allocator
    /// keeps freed multi-megabyte blocks in per-thread arenas).  False when the system refuses it.
    bool alloc(size_t n);
};

class DonorTier {
public:
    /// The budget in bytes (0: nothing is kept; every get misses).  Starts the reader thread.
    DonorTier(uint64_t budget_bytes, int n_rows);
    /// Stops the reader thread (pending reads are dropped) and joins it.
    ~DonorTier();
    DonorTier(const DonorTier&) = delete;
    DonorTier& operator=(const DonorTier&) = delete;

    /// The blob of (row, expert) when resident (and marks it most recently used), else null.  Counts a hit or a miss for the row.
    std::shared_ptr<const DonorBlob> get(int row, int64_t expert);
    /// The blob of (row, expert): the resident one, else read from `src` on the calling thread (blocking) and inserted.  Null only
    /// when the read fails.  The caller's pointer keeps the bytes alive whatever the budget evicts.  Safe from many threads at once.
    std::shared_ptr<const DonorBlob> fetch(int row, int64_t expert, const std::shared_ptr<const QdhRow>& src);
    /// The resident blob or null; counts nothing and does not touch the use order.
    std::shared_ptr<const DonorBlob> peek(int row, int64_t expert) const;
    /// Queues a read of (row, expert) from `src` unless it is resident or already queued.  Never blocks on the disk.
    void request(int row, int64_t expert, std::shared_ptr<const QdhRow> src);

    /// The resident expert of `row` with the highest score[e], e in [0, n), leaving out the `nt` experts in `taken`; -1 when none.
    /// Counts nothing and does not touch the use order.
    int64_t best_resident(int row, const float* score, int64_t n, const int32_t* taken, size_t nt) const;
    bool resident(int row, int64_t expert) const;

    struct RowStats {
        uint64_t hits = 0, misses = 0;     ///< get() calls of this row
        uint64_t ssd_reads = 0;            ///< blobs read from the pack by the reader for this row
        uint64_t bytes_read = 0;           ///< bytes read for this row
        uint64_t read_fails = 0;           ///< reads that failed (the pick stays a miss)
        uint64_t dropped = 0;              ///< blobs read but not kept (larger than the budget)
    };
    RowStats stats(int row) const;
    uint64_t resident_bytes() const;
    uint64_t budget_bytes() const;
    /// The conversation's K/V needs RAM: every tier drops its least recently used blobs until `bytes` are released (or none
    /// is left) and keeps the smaller budget, so it does not grow back into that room.  Returns the bytes released.
    static uint64_t give_back_all(uint64_t bytes);
    /// The engine's free-memory floor: a tier stops growing (and shrinks) when keeping one more blob would go below it.
    static void set_ram_floor(uint64_t bytes);
    /// The number of blobs resident now.
    size_t resident_count() const;

private:
    struct Task {
        uint64_t key;
        int row;
        int64_t expert;
        std::shared_ptr<const QdhRow> src;
    };
    struct Entry {
        uint64_t key;
        std::shared_ptr<const DonorBlob> blob;
    };
    static uint64_t key_of(int row, int64_t expert) { return ((uint64_t) (uint32_t) row << 32) | (uint64_t) (uint32_t) expert; }
    void reader();
    std::shared_ptr<DonorBlob> read(int row, int64_t expert, const QdhRow* src);   // the file read and its counters
    void insert_locked(uint64_t key, std::shared_ptr<const DonorBlob> blob);

    uint64_t budget_;   // shrinks when the K/V takes RAM back; under mu_
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::list<Entry> lru_;                                              // front: most recently used
    std::map<uint64_t, std::list<Entry>::iterator> index_;
    std::map<uint64_t, bool> inflight_;                                 // queued or being read
    std::deque<Task> queue_;
    std::vector<RowStats> stats_;
    uint64_t used_ = 0;
    bool stop_ = false;
    std::thread thread_;
};

}  // namespace strata::qdh
