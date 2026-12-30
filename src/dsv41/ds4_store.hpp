// Strata. src/dsv41/ds4_store.hpp - the RAM tier of the DeepSeek-V4.1 routed experts as a cache of its own: whole experts read
// from the model's files by unbuffered requests (the OS page cache neither used nor disturbed), kept in a fixed arena of slots
// that a replacement policy owns, filled on demand (the CPU lane's picks) and ahead of time (the lookahead's guesses).
//
// A slot holds an expert in the engine's blob layout (gate | up | down at the layer's offsets tr[r], the same as a VRAM slot), so
// the CPU lane's rows read it in place and - when the arena is registered with the GPU - the device kernels read it over PCIe
// (zero-copy, 24 GB/s on a 5070) through the same plan pointers as a VRAM expert.  An expert is three matrices at three file
// offsets (the GGUF's one tensor a role and layer): each is read aligned (4096) into the slot and moved into place (the read's
// lead of up to 4095 bytes), the blob layout leaving 8192 bytes between matrices (and around the blob) for the aligned spans.
//
// Memory: slots are allocated in chunks as they are first needed (private memory), never past the budget nor past the RAM this
// process can still get less `floor_bytes` (the owner's session and the system keep theirs).
//
// Policy (the slot to give up, among the unpinned, not GPU-visible ones): lru (oldest touch), lfu (lowest decayed hit count).
// A slot whose expert a window is computing is pinned from ensure() to release(); a slot the GPU may read is `visible` until
// sync() takes it back at a window boundary (the GPU idle), which also publishes the newly ready ones.
#pragma once

#include "ds4_os.hpp"
#include "ds4_pool.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace strata::ds4 {

class ExpertStore {
public:
    struct LayerGeo {
        int n_exp = 0;
        int file[3] = {-1, -1, -1};
        uint64_t off[3] = {0, 0, 0}, stride[3] = {0, 0, 0};   // matrix r of expert e: file[r], off[r] + e stride[r]
        uint64_t bytes[3] = {0, 0, 0};
        uint64_t tr[3] = {0, 0, 0};                            // matrix r's place in the blob
        uint64_t blob = 0;                                     // the blob's bytes (gaps of 8192 between matrices)
    };
    enum Policy { kLru = 0, kLfu = 1 };
    struct Stats {
        std::atomic<int64_t> hits{0}, misses{0}, prefetched{0}, prefetch_used{0}, prefetch_wasted{0}, evictions{0}, fails{0};
        std::atomic<int64_t> bytes_read{0}, wait_ns{0}, no_slot{0}, cancelled{0}, put{0};
        std::atomic<int64_t> protect_drop{0}, protect_forced{0};   // (DS4_STORE_PROTECT: a guess read given up for want, a demand read that took a wanted slot)
    };
    struct Vis {                 // a slot the GPU may read from now on (dev != 0), or no longer (dev == 0)
        int layer = 0, e = 0;
        unsigned long long dev = 0;
    };

    struct Cfg {
        int threads = 8;
        size_t budget_bytes = 0;           // the arena at most (grown in chunks as slots are first needed)
        size_t floor_bytes = 8ull << 30;   // RAM left alone
        Policy policy = kLru;
        float decay = 0.97f;               // lfu: heat x decay every `decay_every` accesses of its layer
        int decay_every = 240;
        std::function<uint64_t()> ram_avail;   // the RAM this process can still get (~0: unknown)
        // a new chunk of the arena for the GPU to read in place: returns the device address of `host` (null: not visible)
        std::function<void*(void* host, size_t bytes)> map_chunk;
        std::function<void(void* host)> unmap_chunk;
        // (DS4_RING) a new chunk page-locked for the GPU's async copies, without the device mapping: the store's experts stay
        // the CPU lane's; unpin_chunk before the chunk is given back and at the end
        std::function<void(void* host, size_t bytes)> pin_chunk;
        std::function<void(void* host)> unpin_chunk;
        size_t reserve = 192;              // slots kept evictable (not visible) for the window's demand and guesses
        int vis_percent = 100;             // the share of experts the GPU may take (by a fixed hash): the rest stay the CPU lane's, so both lanes work
        // (DS4_RING_PIN) the whole arena grown at construction, and no chunk after it: a registration (pin_chunk) is a CUDA call, and the
        // CPU lane's thread must make none
        bool force_pregrow = false;
        // (DS4_STORE_GROW) the arena reserved for a larger maximum than the budget: address space only (PROT_NONE / MAP_NORESERVE), a chunk
        // costs RAM when it is committed; 0: the budget is the reservation (the maximum never grows)
        size_t grow_cap_bytes = 0;
        // (DS4_STORE_ELASTIC) the store exists even when the RAM at start holds none of it: one slot, grown later by RAMSTORE grow
        // (set_growth / regrow_chunks). The budget is raised to one slot here; the layout of the blobs then reserves the store's slack.
        bool elastic = false;
    };

    bool init(const Cfg& c, const std::vector<LayerGeo>& layers, const std::vector<os::fd_t>& dfds, const std::vector<os::fd_t>& pfds) {
        cfg_ = c;
        geo_ = layers;
        dfds_ = dfds;
        pfds_ = pfds;
        size_t blob = 0;
        for (const LayerGeo& g : geo_) blob = std::max<size_t>(blob, g.blob);
        slot_bytes_ = (blob + 2 * kSlack + os::kDirectAlign - 1) & ~(size_t) (os::kDirectAlign - 1);
        if (blob == 0) return false;
        const size_t budget = c.elastic ? std::max<size_t>(c.budget_bytes, slot_bytes_) : c.budget_bytes;
        if (budget < slot_bytes_) return false;
        nmax_ = budget / slot_bytes_;
        nstart_ = nmax_;
        cap_slots_ = std::max(nmax_, c.grow_cap_bytes / slot_bytes_);
        // one reserved range for the whole arena (chunks committed as they are needed), 64 KB aligned chunks; the reservation is the cap
        // (set_growth moves the maximum inside it, so the arena's addresses never change)
        arena_bytes_ = ((cap_slots_ + kChunk - 1) / kChunk) * kChunk * slot_bytes_;
        arena_ = (uint8_t*) os::range_reserve(arena_bytes_);
        if (arena_ == nullptr) return false;
        slots_.reset(new Slot[cap_slots_]);
        where_.resize(geo_.size());
        heat_.resize(geo_.size());
        miss_n_.resize(geo_.size());
        hits_in_layer_.assign(geo_.size(), 0);
        for (size_t l = 0; l < geo_.size(); ++l) {
            where_[l].assign((size_t) geo_[l].n_exp, -1);
            heat_[l].assign((size_t) geo_[l].n_exp, 0.0f);
            miss_n_[l].assign((size_t) geo_[l].n_exp, 0u);
        }
        io_.reset(new IoQueue(std::max(1, c.threads)));
        grow();   // (the first chunk now: whether the GPU can map it is known from the start)
        // DS4_STORE_PREGROW=1 (default on Linux with the GPU mapping, =0 off): the whole arena now.  cuMemHostRegister (the GPU mapping of a chunk) taken while a kernel of
        // the decode is running waited on it for good on Linux (H100, driver 580): registering all chunks before the first
        // kernel avoids it
#if defined(__linux__)
        const bool pregrow = (cfg_.map_chunk || cfg_.pin_chunk) && !(std::getenv("DS4_STORE_PREGROW") != nullptr && std::atoi(std::getenv("DS4_STORE_PREGROW")) == 0);   // (Linux: on with the GPU mapping)
#else
        const bool pregrow = std::getenv("DS4_STORE_PREGROW") != nullptr && std::atoi(std::getenv("DS4_STORE_PREGROW")) != 0;
#endif
        if (pregrow || cfg_.force_pregrow)
            while (grow()) {
            }
        frozen_ = cfg_.force_pregrow;
        return true;
    }
    ~ExpertStore() {
        io_.reset();
        for (size_t i = 0; i < chunks_.size(); ++i)
            if (cfg_.unmap_chunk && chunk_dev_[i] != nullptr) cfg_.unmap_chunk(chunks_[i].first);
        if (cfg_.unpin_chunk)
            for (size_t i = 0; i < chunks_.size(); ++i)
                if (!gone_[i]) cfg_.unpin_chunk(chunks_[i].first);   // (a given-back chunk was unpinned when it went)
        os::range_release(arena_, arena_bytes_);
    }

    size_t slot_bytes() const { return slot_bytes_; }
    size_t slots_allocated() const { return nalloc_ - gone_slots_; }   // (the slots in chunks the store holds, not given back)
    size_t slots_max() const { return nmax_ - gone_slots_; }
    /// The bytes of one chunk (the unit shrink_chunks gives back and regrow_chunks takes back): kChunk slots.
    size_t chunk_bytes() const { return kChunk * slot_bytes_; }
    /// The chunks given back (RAM short) and not taken back yet.
    size_t gone_chunks() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (char g : gone_) n += g ? 1 : 0;
        return n;
    }
    const Stats& stats() const { return st_; }
    double busy_ms() const { return io_ ? io_->busy_ms() : 0.0; }
    /// S13: DS4_RA_ORDER / DS4_RA_YIELD as the read queue has them; the guess reads taken and those taken out of queue order
    bool ra_order_on() const { return io_ && io_->edf_on(); }
    bool ra_yield_on() const { return io_ && io_->yield_on(); }
    /// FILE-READ: the read queue's name in its counter line, and a hook for the owner to place its threads (DS4_IO_CPUS)
    void set_io_name(const std::string& n) {
        if (io_) io_->set_name(n);
    }
    void place_io(const std::function<void(IoQueue&)>& f) {
        if (io_) f(*io_);
    }
    void ra_order_counts(uint64_t& picks, uint64_t& moved) {
        if (io_) io_->order_counts(picks, moved);
        else picks = moved = 0;
    }
    /// The read queue's depth (jobs waiting for a thread; takes the queue's lock) and its limit: the scale STRATA_LA_TAIL_READ=3's threshold reads.
    size_t io_depth() { return io_ ? io_->depth() : 0; }
    size_t io_limit() const { return 4 * (size_t) std::max(1, cfg_.threads); }
    static constexpr size_t kSlack = 8192;

    /// (DS4_STANDIN_BALANCE) the eviction priority of (layer, e): dir +1 keeps its slot longer (the score is raised by kPrioStep), -1 gives it
    /// up first, 0 as it was. The bias is a property of the expert, so it holds while the expert is not in the store. Any thread.
    void set_prio(int layer, int e, int dir) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (prio_.size() != geo_.size()) {
            prio_.resize(geo_.size());
            for (size_t l = 0; l < geo_.size(); ++l) prio_[l].assign((size_t) geo_[l].n_exp, 0.0);
        }
        prio_[(size_t) layer][(size_t) e] = (double) dir * kPrioStep;
        prio_on_ = true;
    }
    /// (DS4_MASK_FIRST) the masked experts, flat [layers][n_exp] (1 = masked by the model's rule; the store does not decide what is masked).
    /// A masked expert is the first victim of the eviction (take_slot, the visible give-back), before any other: its place goes to an expert the
    /// router still picks.  Called only when DS4_MASK_FIRST is on; never called otherwise, so the store's order is as it was.  Any thread.
    void set_mask_low(const std::vector<uint8_t>& flat, int n_exp) {
        std::lock_guard<std::mutex> lk(mu_);
        mlow_.resize(geo_.size());
        for (size_t l = 0; l < geo_.size(); ++l) {
            mlow_[l].assign((size_t) geo_[l].n_exp, 0);
            for (int e = 0; e < geo_[l].n_exp && e < n_exp; ++e) {
                const size_t i = l * (size_t) n_exp + (size_t) e;
                mlow_[l][(size_t) e] = i < flat.size() && flat[i] != 0 ? 1 : 0;
            }
        }
        mlow_on_ = true;
    }
    /// (DS4_STANDIN_BALANCE) the demand misses of each expert of `layer` so far (cumulative), copied into out (its size is the experts).
    void miss_counts(int layer, std::vector<uint32_t>& out) {
        out.clear();
        if (layer < 0 || layer >= (int) geo_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        out = miss_n_[(size_t) layer];
    }
    /// The slot holding (layer, e) ready to read, or -1.  (Any thread; a slot found stays valid while it is pinned or visible.)
    int find(int layer, int e) const {
        if (layer < 0 || layer >= (int) where_.size()) return -1;   // (a layer the store does not cover: the DSpark drafter's)
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return -1;
        Slot& sp = slots_[(size_t) s];
        try_ready(sp);
        return sp.state.load(std::memory_order_acquire) == kReady && sp.layer == layer && sp.expert == e ? s : -1;
    }
    const uint8_t* mat(int slot, int r) const { return slots_[(size_t) slot].base + geo_[(size_t) slots_[(size_t) slot].layer].tr[r]; }
    const uint8_t* blob(int slot) const { return slots_[(size_t) slot].base; }
    /// The device address of the slot's blob (0: the arena is not mapped for the GPU)
    unsigned long long dev_blob(int slot) const {
        const size_t c = (size_t) slot / kChunk;
        if (c >= chunk_dev_.size() || chunk_dev_[c] == nullptr) return 0;
        return (unsigned long long) ((uint8_t*) chunk_dev_[c] + (slots_[(size_t) slot].base - (uint8_t*) chunks_[c].first));
    }

    /// Makes the experts es[0..n) of `layer` ready and pinned (reading what is not here), waiting for the reads; the
    /// caller releases them.  False if a read failed or no slot could be had for one (ok[i] says which are fine; the caller
    /// reads the others another way).
    bool ensure(int layer, const int* es, int n, std::vector<char>& ok) {
        std::vector<int> sl;
        begin(layer, es, n, ok, sl);
        return wait_slots(sl, ok, 0, n);
    }
    /// The first half of ensure(): the experts' slots found or their reads started (pinned), no waiting.  sl[i] is the slot or -1.
    void begin(int layer, const int* es, int n, std::vector<char>& ok, std::vector<int>& sl) {
        ok.assign((size_t) n, 0);
        sl.assign((size_t) n, -1);
        if (layer < 0 || layer >= (int) geo_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i) {
            const int e = es[i];
            touch_heat(layer, e);
            int s = where_[(size_t) layer][(size_t) e];
            if (s >= 0) {
                Slot& sp = slots_[(size_t) s];
                try_ready(sp);
                if (sp.state.load() == kReady && !sp.prefetch) st_.hits.fetch_add(1, std::memory_order_relaxed);
                if (sp.prefetch) st_.prefetch_used.fetch_add(1, std::memory_order_relaxed);
                sp.prefetch = false;
                sp.pin++;
                sp.tick = ++clock_;
                sp.use += 1.0f;   // (the slot's use: a read it serves - shrink_chunks gives back the idle chunk with the least)
                sl[(size_t) i] = s;
                continue;
            }
            st_.misses.fetch_add(1, std::memory_order_relaxed);
            ++miss_n_[(size_t) layer][(size_t) e];   // (DS4_STANDIN_BALANCE reads the per-expert count; a plain increment under mu_)
            s = start_fill(layer, e, true);
            sl[(size_t) i] = s;
        }
    }
    /// True when the reads of slot sl (from begin) are all done.
    bool loaded(int s) const { return s >= 0 && slots_[(size_t) s].left.load(std::memory_order_acquire) <= 0; }
    /// The second half: waits for the slots sl[a..b) and marks ok[i] for the good ones.  False if any failed or had no slot.
    bool wait_slots(std::vector<int>& sl, std::vector<char>& ok, int a, int b) {
        const auto t0 = std::chrono::steady_clock::now();
        bool all = true;
        for (int i = a; i < b; ++i) {
            const int s = sl[(size_t) i];
            if (s < 0) {
                all = false;
                continue;
            }
            Slot& sp = slots_[(size_t) s];
            while (sp.left.load(std::memory_order_acquire) > 0) io_->wait_any(2000);
            std::lock_guard<std::mutex> lk(mu_);
            finish(sp);
            if (sp.state.load() == kReady) ok[(size_t) i] = 1;
            else {
                sp.pin--;
                sl[(size_t) i] = -1;
                all = false;
            }
        }
        st_.wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count(),
                              std::memory_order_relaxed);
        return all;
    }
    void release(int layer, const int* es, int n, const std::vector<char>& ok) {
        if (layer < 0 || layer >= (int) geo_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (int i = 0; i < n; ++i)
            if (ok[(size_t) i]) {
                const int s = where_[(size_t) layer][(size_t) es[i]];
                if (s >= 0 && slots_[(size_t) s].pin > 0) slots_[(size_t) s].pin--;
            }
    }
    /// Gives the slot of (layer, e) back: the expert is no longer findable and its slot is free for the next fill (DS4_RING_MOVE: a
    /// landed ring expert's copy).  Only a ready slot nobody holds (no pin, not GPU-visible); false otherwise, and the slot stays.
    bool drop(int layer, int e) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return false;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return false;
        Slot& sp = slots_[(size_t) s];
        if (sp.pin > 0 || sp.visible || sp.state.load() != kReady) return false;
        where_[(size_t) layer][(size_t) e] = -1;
        sp.layer = sp.expert = -1;
        sp.prefetch = false;
        sp.want = 0;
        sp.state.store(kFree, std::memory_order_release);
        free_hint_ = std::min(free_hint_, (size_t) s);
        return true;
    }
    /// Starts reading (layer, e) if it is neither here nor on its way (a guess: unpinned, may be given up before it is used).
    /// want_pos (DS4_STORE_PROTECT; 0: none): the position the guess is for - the slot, here or read now, is kept until then (see want).
    /// from (S13, DS4_RA_ORDER): the layer whose look-ahead asks for this guess (-1: none); the read queue orders the guesses by it.
    void prefetch(int layer, int e, uint64_t want_pos = 0, int from = -1) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        if (where_[(size_t) layer][(size_t) e] >= 0) {
            if (want_pos != 0) want(layer, e, want_pos);
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) {
            s = start_fill(layer, e, false, from);
            if (s < 0) return;
            st_.prefetched.fetch_add(1, std::memory_order_relaxed);
        }
        if (want_pos > slots_[(size_t) s].want) slots_[(size_t) s].want = want_pos;
    }
    /// (DS4_STORE_PROTECT) a guess for (layer, e) that is for position pos: if the expert is here, its slot is kept until then (a slot
    /// with a want at or past the current position is given up only when no other can be).
    void want(int layer, int e, uint64_t pos) {
        if (layer < 0 || layer >= (int) where_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0 && pos > slots_[(size_t) s].want) slots_[(size_t) s].want = pos;
    }
    /// (DS4_STORE_PROTECT) the decode position now: serve thread, once per layer request. set_protect turns the protection on (before serving).
    void set_pos(uint64_t p) { now_pos_.store(p, std::memory_order_relaxed); }
    void set_protect(bool on) { protect_ = on; }
    /// Reads the experts of `list` (layer, expert; hottest first) into free slots and returns when they are in (a start that
    /// is already warm: the profile's hottest, so the first tokens find them).  The first `list.size()` fit the arena less
    /// `leave` slots; returns how many were read.
    size_t preload(const std::vector<std::pair<int, int>>& list, size_t leave) {
        size_t n = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t cap = nmax_ - gone_slots_;   // (the slots not given back)
            const size_t room = cap > leave ? cap - leave : 0;
            const size_t take = std::min(list.size(), room);
            for (size_t k = take; k-- > 0;) {   // (coldest first: the hottest get the newest ticks)
                const int layer = list[k].first, e = list[k].second;
                if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) continue;
                if (where_[(size_t) layer][(size_t) e] >= 0) continue;
                const int s = start_fill(layer, e, false);
                if (s < 0) break;
                slots_[(size_t) s].prefetch = false;   // (warm, not a guess)
                ++n;
            }
        }
        for (size_t i = 0;; ++i) {   // until every read is done
            bool busy = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                for (size_t j = 0; j < nalloc_; ++j) {
                    Slot& sp = slots_[j];
                    if (sp.state.load(std::memory_order_acquire) != kLoading) continue;
                    if (sp.left.load(std::memory_order_acquire) > 0) busy = true;
                    else {
                        try_ready(sp);
                        if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                    }
                }
            }
            if (!busy) break;
            io_->wait_any(5000);
        }
        return n;
    }
    /// A slot for (layer, e) that the caller fills with the expert's blob itself (an expert the VRAM cache gives back to the CPU lane: its bytes
    /// are in memory already, so no read from the SSD while the lane waits).  Returns the blob's address, or nullptr (it is here already, or
    /// no slot can be had).  The slot is pinned and not findable until put_done().
    uint8_t* put_begin(int layer, int e) {
        if (layer < 0 || layer >= (int) geo_.size() || e < 0 || e >= geo_[(size_t) layer].n_exp) return nullptr;
        std::lock_guard<std::mutex> lk(mu_);
        if (where_[(size_t) layer][(size_t) e] >= 0) return nullptr;
        const int s = take_slot(true);   // (not a guess: a give-back the CPU lane needs now may take a wanted slot)
        if (s < 0) return nullptr;
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.expert >= 0) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            if (sp.prefetch) st_.prefetch_wasted.fetch_add(1, std::memory_order_relaxed);
            st_.evictions.fetch_add(1, std::memory_order_relaxed);
        }
        sp.layer = layer;
        sp.expert = e;
        sp.pin = 1;
        sp.prefetch = false;
        sp.visible = false;
        sp.tick = ++clock_;
        sp.use = 0.0f;
        sp.want = 0;
        sp.bad.store(false);
        sp.cancel.store(false);
        sp.left.store(1, std::memory_order_release);
        sp.state.store(kLoading, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        st_.put.fetch_add(1, std::memory_order_relaxed);
        return sp.base;
    }
    void put_done(int layer, int e, bool ok) {
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s < 0) return;
        Slot& sp = slots_[(size_t) s];
        if (sp.pin > 0) sp.pin--;
        if (ok) {
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kReady, std::memory_order_release);
        } else {
            where_[(size_t) layer][(size_t) e] = -1;
            sp.layer = sp.expert = -1;
            sp.want = 0;
            sp.left.store(0, std::memory_order_release);
            sp.state.store(kFree, std::memory_order_release);
            free_hint_ = std::min<size_t>(free_hint_, (size_t) s);
        }
    }
    /// Guesses still waiting in the queue for a layer the token is past: dropped unread (their slots free once the queue has gone by)
    void cancel_stale(int layer_now) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.prefetch && sp.pin == 0 && sp.layer >= 0 && sp.layer <= layer_now && sp.state.load(std::memory_order_acquire) == kLoading)
                sp.cancel.store(true, std::memory_order_release);
        }
    }
    /// An access the host saw for an expert the GPU computed (keeps it warm in the policy's eyes).
    void touch(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        touch_heat(layer, e);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0) {
            slots_[(size_t) s].tick = ++clock_;
            slots_[(size_t) s].use += 1.0f;
        }
    }
    bool gpu_mapped() const {   // (any chunk mapped: chunk 0 may be one of the given-back ones)
        for (void* d : chunk_dev_)
            if (d != nullptr) return true;
        return false;
    }
    /// The arena's address range (the device sees its host pointers as they are when the mapping is the identity)
    unsigned long long arena_lo() const { return (unsigned long long) (uintptr_t) arena_; }
    unsigned long long arena_hi() const { return (unsigned long long) (uintptr_t) (arena_ + arena_bytes_); }
    bool identity_mapped() const {
        for (size_t i = 0; i < chunks_.size(); ++i)
            if (chunk_dev_[i] != nullptr && chunk_dev_[i] != chunks_[i].first) return false;
        return true;
    }
    size_t max_blob() const { return slot_bytes_ - 2 * kSlack; }

    /// At a window boundary (nothing reading the slots; the caller applies `ev` to the device's table before the next window):
    /// every ready slot not visible yet becomes visible (`gpu_ok(layer, e)`: false for an expert VRAM holds), and visible
    /// slots of the lowest score are taken back until `cfg.reserve` slots can be given up.  Returns the number of events.
    size_t sync(std::vector<Vis>& ev, const std::function<bool(int, int)>& gpu_ok) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t nvis = 0, nfree = 0;
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {
                try_ready(sp);
                if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
            }
            const int st = sp.state.load(std::memory_order_acquire);
            if (st == kFree) {
                ++nfree;
                continue;
            }
            if (st != kReady) continue;
            if (sp.visible) {
                ++nvis;
                continue;
            }
            if (sp.pin == 0) ++nfree;
            if (sp.pin == 0 && dev_blob((int) i) != 0 && gpu_ok(sp.layer, sp.expert) && !sp.prefetch && vis_hash(sp.layer, sp.expert) < cfg_.vis_percent) {
                sp.visible = true;
                ++nvis;
                if (sp.pin == 0) --nfree;
                ev.push_back({sp.layer, sp.expert, dev_blob((int) i)});
            }
        }
        // give slots back until the reserve is there: the visible ones with the lowest score
        if (nfree < cfg_.reserve && nvis > 0) {
            std::vector<std::pair<double, size_t>> cand;
            cand.reserve(nvis);
            for (size_t i = 0; i < nalloc_; ++i)
                if (slots_[i].visible && slots_[i].state.load(std::memory_order_acquire) == kReady) cand.push_back({score(slots_[i]), i});
            const size_t want = std::min(cand.size(), cfg_.reserve - nfree);
            std::partial_sort(cand.begin(), cand.begin() + (long) want, cand.end());
            for (size_t k = 0; k < want; ++k) {
                Slot& sp = slots_[cand[k].second];
                sp.visible = false;
                ev.push_back({sp.layer, sp.expert, 0ull});
            }
        }
        return ev.size();
    }
    /// RAM is short: gives back whole chunks, the idle one with the least use first (use x0.5 at each call, so old use fades). An
    /// idle chunk: no pinned slot (a read or a ring copy in flight holds its pin until it has landed), none GPU-visible, none loading.
    /// Up to `want` chunks; returns the chunks given back. *first_chunk / *first_use: the first one given back and its use.
    size_t shrink_chunks(size_t want, size_t* first_chunk = nullptr, double* first_use = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t i = 0; i < nalloc_; ++i) slots_[i].use *= 0.5f;
        size_t done = 0;
        while (done < want) {
            size_t pick = chunks_.size();
            double pv = 0.0;
            for (size_t c = 0; c < chunks_.size(); ++c) {
                if (gone_[c]) continue;
                const size_t first = c * kChunk, last = std::min(nalloc_, first + kChunk);
                bool busy = false;
                double sum = 0.0;
                for (size_t i = first; i < last && !busy; ++i) {
                    Slot& sp = slots_[i];
                    if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {   // (read by now)
                        try_ready(sp);
                        if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                    }
                    busy = sp.pin > 0 || sp.visible || sp.state.load(std::memory_order_acquire) == kLoading;
                    sum += (double) sp.use;
                }
                if (busy) continue;
                if (pick == chunks_.size() || sum < pv) {
                    pick = c;
                    pv = sum;
                }
            }
            if (pick == chunks_.size()) break;   // (every chunk left has a slot in use)
            give_back(pick);
            if (done == 0) {
                if (first_chunk != nullptr) *first_chunk = pick;
                if (first_use != nullptr) *first_use = pv;
            }
            ++done;
            ++shrunk_;
        }
        return done;
    }
    /// RAM is back: takes back up to `want` given-back chunks (the same commit as the growth; its slots free again). Host thread only: the
    /// registrations (pin_chunk, map_chunk) are CUDA calls. Returns the chunks taken back.
    size_t regrow_chunks(size_t want) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t done = 0;
        for (size_t c = 0; c < chunks_.size() && done < want; ++c) {
            if (!gone_[c]) continue;
            const size_t first = c * kChunk, last = std::min(nalloc_, first + kChunk);
            void* p = chunks_[c].first;
            const size_t bytes = chunks_[c].second;
            if (!os::range_commit(p, bytes)) break;
            if (cfg_.pin_chunk) cfg_.pin_chunk(p, bytes);
            chunk_dev_[c] = cfg_.map_chunk ? cfg_.map_chunk(p, bytes) : nullptr;
            for (size_t i = first; i < last; ++i) {
                Slot& sp = slots_[i];
                sp.base = (uint8_t*) p + (i - first) * slot_bytes_ + kSlack;
                sp.layer = sp.expert = -1;
                sp.pin = 0;
                sp.prefetch = sp.visible = false;
                sp.use = 0.0f;
                sp.want = 0;
                sp.state.store(kFree, std::memory_order_release);
            }
            gone_[c] = 0;
            gone_slots_ -= last - first;
            free_hint_ = std::min(free_hint_, first);
            ++done;
            ++regrown_;
        }
        return done;
    }
    /// (DS4_STORE_GROW) the maximum becomes max(start + extra_bytes / slot, the slots committed), at most the reservation. The
    /// committed chunks it adds are registered here (host thread only, as regrow_chunks: the CUDA calls). A give-back still
    /// lowers the usable count (slots_max = max - gone) and the committed chunks never leave the maximum. Frozen stores keep theirs.
    /// *before: the slots_max before the call. Returns whether the maximum changed.
    bool set_growth(uint64_t extra_bytes, size_t* before = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (before != nullptr) *before = nmax_ - gone_slots_;
        const size_t extra = (size_t) (extra_bytes / slot_bytes_);
        const size_t want = std::min(cap_slots_, std::max(nstart_ + extra, nalloc_));
        if (want == nmax_) return false;
        nmax_ = want;
        // (a frozen store, DS4_RING_PIN: the chunks are registered here on the host thread, as regrow_chunks does; the lane's
        // take_slot still never grows a frozen store)
        growing_host_ = true;
        while (nalloc_ < nmax_ && grow(false)) {
        }
        growing_host_ = false;
        return true;
    }
    size_t regrown() const { return regrown_; }
    size_t shrunk() const { return shrunk_; }
    bool frozen() const { return frozen_; }
    /// (RAMSTORE shrink) gives back the idle whole chunks beyond the store's start size (nstart_): the RAM a release frees. Returns the
    /// chunks given back (fewer when chunks are busy). Host thread only (the decommit and unpin are CUDA calls).
    size_t shrink_to_start() {
        size_t want = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            const size_t have = nalloc_ - gone_slots_;
            if (have > nstart_) want = (have - nstart_) / kChunk;
        }
        return want ? shrink_chunks(want) : 0;
    }
    /// An expert VRAM took over: no longer a visible slot
    void unmark(int layer, int e) {
        if (layer < 0 || layer >= (int) where_.size()) return;
        std::lock_guard<std::mutex> lk(mu_);
        const int s = where_[(size_t) layer][(size_t) e];
        if (s >= 0) slots_[(size_t) s].visible = false;
    }
    size_t visible_count() const {
        size_t n = 0;
        for (size_t i = 0; i < nalloc_; ++i) n += slots_[i].visible ? 1 : 0;
        return n;
    }

private:
    static constexpr int kFree = 0, kLoading = 1, kReady = 2, kFailed = 3, kGone = 4;   // (kGone: a slot of a chunk given back)
    // slots a chunk of the arena (the unit the GPU mapping registers; DS4_STORE_CHUNK_SLOTS: a test knob for the registration segment size)
    static size_t chunk_slots() {
        const char* e = std::getenv("DS4_STORE_CHUNK_SLOTS");
        const long v = e ? std::atol(e) : 0;
        return v >= 8 && v <= 4096 ? (size_t) v : 64;
    }
    const size_t kChunk = chunk_slots();
    struct Slot {
        uint8_t* base = nullptr;   // the blob's first byte
        int layer = -1, expert = -1, pin = 0;
        bool prefetch = false, visible = false;
        float use = 0.0f;   // reads served from this slot (begin's hits, touch), x0.5 at each shrink
        std::atomic<int> state{kFree}, left{0};
        std::atomic<bool> bad{false}, cancel{false};
        uint64_t tick = 0;
        uint64_t want = 0;   // (DS4_STORE_PROTECT) the position until which a guess wants it; 0: none
    };

    static int vis_hash(int layer, int e) { return (int) (((unsigned) layer * 2654435761u + (unsigned) e * 40503u) >> 7) % 100; }
    static constexpr double kPrioStep = 1e12;   // (DS4_STANDIN_BALANCE: a priority class is larger than any tick or heat, so it orders the eviction first)
    double score(const Slot& sp) const {
        double b = prio_on_ ? prio_[(size_t) sp.layer][(size_t) sp.expert] : 0.0;
        if (mlow_on_ && mlow_[(size_t) sp.layer][(size_t) sp.expert] != 0) b -= kPrioStep;   // (DS4_MASK_FIRST: a masked expert goes first)
        if (cfg_.policy == kLru) return (double) sp.tick + b;
        return (double) heat_[(size_t) sp.layer][(size_t) sp.expert] + 1e-9 * (double) sp.tick + b;
    }
    void touch_heat(int layer, int e) {
        heat_[(size_t) layer][(size_t) e] += 1.0f;
        if (cfg_.policy != kLru && ++hits_in_layer_[(size_t) layer] % (uint64_t) cfg_.decay_every == 0)
            for (float& h : heat_[(size_t) layer]) h *= cfg_.decay;   // (a linear pass over 384 floats every 240 accesses of that layer)
    }
    // a slot for (layer, e) and its reads started; -1 if there is none to be had.  mu_ held.
    int start_fill(int layer, int e, bool demand, int from = -1) {
        int s = take_slot(demand);
        if (s < 0) {
            st_.no_slot.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        Slot& sp = slots_[(size_t) s];
        if (sp.layer >= 0 && sp.expert >= 0) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            if (sp.prefetch) st_.prefetch_wasted.fetch_add(1, std::memory_order_relaxed);
            st_.evictions.fetch_add(1, std::memory_order_relaxed);
        }
        sp.layer = layer;
        sp.expert = e;
        sp.pin = demand ? 1 : 0;
        sp.prefetch = !demand;
        sp.visible = false;
        sp.tick = ++clock_;
        sp.use = 0.0f;
        sp.want = 0;
        sp.state.store(kLoading, std::memory_order_release);
        sp.bad.store(false);
        sp.cancel.store(false);
        sp.left.store(3, std::memory_order_release);
        where_[(size_t) layer][(size_t) e] = s;
        const LayerGeo& g = geo_[(size_t) layer];
        IoQueue::Job jobs[3];
        for (int r = 0; r < 3; ++r) {
            const uint64_t off = g.off[r] + (uint64_t) e * g.stride[r];
            const uint64_t lead = off % os::kDirectAlign;
            uint8_t* fin = sp.base + g.tr[r];   // where the matrix belongs
            // the aligned read lands the file's byte `off` at dst + lead: dst is fin - lead rounded down to 4096 (its span spills
            // under 4096 bytes either way into the blob's gaps), the matrix is then moved up to fin
            uint8_t* dst = (uint8_t*) ((uintptr_t) (fin - lead) & ~(uintptr_t) (os::kDirectAlign - 1));
            IoQueue::Job& j = jobs[r];
            j.fd = pfds_[(size_t) g.file[r]];
            j.dfd = dfds_[(size_t) g.file[r]];
            j.off = off;
            j.len = g.bytes[r];
            j.dst = dst;
            j.keep = fin;
            j.left = &sp.left;
            j.bad = &sp.bad;
            j.cancel = demand ? nullptr : &sp.cancel;
            j.tl_layer = layer;
            j.tl_demand = demand;
            j.from = demand ? -1 : from;
        }
        st_.bytes_read.fetch_add((int64_t) (g.bytes[0] + g.bytes[1] + g.bytes[2]), std::memory_order_relaxed);
        io_->push(jobs, 3, !demand);   // (a guess waits behind every demand read)
        return s;
    }
    // loading -> ready once its reads are done and whole (lock-free; a failed one is cleaned up by finish / take_slot)
    void try_ready(Slot& sp) const {
        int want = kLoading;
        if (sp.left.load(std::memory_order_acquire) == 0 && !sp.bad.load(std::memory_order_acquire))
            sp.state.compare_exchange_strong(want, kReady, std::memory_order_acq_rel);
    }
    void finish(Slot& sp) {   // mu_ held; reads done
        if (sp.state.load() != kLoading) return;
        if (sp.bad.load()) {
            where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
            sp.layer = sp.expert = -1;
            sp.state.store(kFree, std::memory_order_release);
            sp.prefetch = false;
            sp.want = 0;
            if (sp.cancel.load()) st_.cancelled.fetch_add(1, std::memory_order_relaxed);
            else st_.fails.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        sp.state.store(kReady, std::memory_order_release);
    }
    // gives chunk c back (mu_ held; the chunk is idle): its experts forgotten, its slots kGone (never handed out), unmapped and unpinned as
    // before the decommit. Its place in chunks_ stays (regrow_chunks takes it back at the same address).
    void give_back(size_t c) {
        const size_t first = c * kChunk, last = std::min(nalloc_, first + kChunk);
        for (size_t i = first; i < last; ++i) {
            Slot& sp = slots_[i];
            if (sp.layer >= 0 && sp.expert >= 0) {
                where_[(size_t) sp.layer][(size_t) sp.expert] = -1;
                st_.evictions.fetch_add(1, std::memory_order_relaxed);
            }
            sp.layer = sp.expert = -1;
            sp.prefetch = false;
            sp.use = 0.0f;
            sp.want = 0;
            sp.state.store(kGone, std::memory_order_release);
            sp.base = nullptr;
        }
        if (cfg_.unmap_chunk && chunk_dev_[c] != nullptr) cfg_.unmap_chunk(chunks_[c].first);
        chunk_dev_[c] = nullptr;
        if (cfg_.unpin_chunk) cfg_.unpin_chunk(chunks_[c].first);
        os::range_decommit(chunks_[c].first, chunks_[c].second);
        gone_[c] = 1;
        gone_slots_ += last - first;
        free_hint_ = std::min(free_hint_, first);
    }
    // (floor_check: the store's own 8 GB floor; set_growth commits without it, its extra is already the RAM beyond the floor and margin)
    bool grow(bool floor_check = true) {
        if (nalloc_ >= nmax_ || (frozen_ && !growing_host_)) return false;
        const size_t n = std::min(kChunk, nmax_ - nalloc_);
        const size_t bytes = n * slot_bytes_;
        const uint64_t avail = cfg_.ram_avail ? cfg_.ram_avail() : ~uint64_t{0};
        if (floor_check && avail != ~uint64_t{0} && avail < bytes + cfg_.floor_bytes) return false;
        void* p = arena_ + nalloc_ * slot_bytes_;
        if (!os::range_commit(p, bytes)) return false;
        chunks_.push_back({p, bytes});
        gone_.push_back(0);
        if (cfg_.pin_chunk) cfg_.pin_chunk(p, bytes);
        void* dev = cfg_.map_chunk ? cfg_.map_chunk(p, bytes) : nullptr;
        chunk_dev_.push_back(dev);
        for (size_t i = 0; i < n; ++i) slots_[nalloc_ + i].base = (uint8_t*) p + i * slot_bytes_ + kSlack;
        nalloc_ += n;
        return true;
    }
    // the slot to give up (or a free one): the policy's lowest among the unpinned, not visible, ready ones.  mu_ held.
    int take_slot(bool demand) {
        for (size_t i = free_hint_; i < nalloc_; ++i)
            if (slots_[i].state.load(std::memory_order_acquire) == kFree) {
                free_hint_ = i + 1;
                return (int) i;
            }
        if (grow()) return take_slot(demand);
        int best = -1, best_w = -1;
        double bv = 0, bw = 0;
        const uint64_t now = now_pos_.load(std::memory_order_relaxed);
        for (size_t i = 0; i < nalloc_; ++i) {
            Slot& sp = slots_[i];
            if (sp.state.load(std::memory_order_acquire) == kLoading && sp.left.load(std::memory_order_acquire) == 0) {
                try_ready(sp);
                if (sp.state.load(std::memory_order_acquire) == kLoading) finish(sp);
                if (sp.state.load(std::memory_order_acquire) == kFree) {
                    free_hint_ = std::min(free_hint_, i);
                    return (int) i;
                }
            }
            if (sp.pin > 0 || sp.visible || sp.state.load(std::memory_order_acquire) != kReady) continue;
            const double v = score(sp);
            if (protect_ && sp.want != 0 && sp.want >= now) {   // (DS4_STORE_PROTECT: a guess wants it - given up only when nothing else can be)
                if (best_w < 0 || v < bw) {
                    best_w = (int) i;
                    bw = v;
                }
                continue;
            }
            if (best < 0 || v < bv) {
                best = (int) i;
                bv = v;
            }
        }
        if (best < 0) {
            if (best_w < 0) return -1;
            if (!demand) {   // a guess read is dropped unread rather than evict a slot a guess wants
                st_.protect_drop.fetch_add(1, std::memory_order_relaxed);
                return -1;
            }
            st_.protect_forced.fetch_add(1, std::memory_order_relaxed);
            best = best_w;
        }
        free_hint_ = std::min<size_t>(free_hint_, (size_t) best);
        return best;
    }

    Cfg cfg_;
    std::vector<LayerGeo> geo_;
    std::vector<os::fd_t> dfds_, pfds_;
    size_t slot_bytes_ = 0, nmax_ = 0, nalloc_ = 0, free_hint_ = 0, arena_bytes_ = 0;
    size_t nstart_ = 0, cap_slots_ = 0;   // the maximum at the start; the slots the reservation holds (>= nmax_)
    bool frozen_ = false;   // no chunk after the construction's (Cfg::force_pregrow): only set_growth (host thread) may add one
    bool growing_host_ = false;   // set_growth is adding chunks (mu_ held)
    uint8_t* arena_ = nullptr;
    size_t shrunk_ = 0;
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::pair<void*, size_t>> chunks_;
    std::vector<void*> chunk_dev_;
    std::vector<char> gone_;         // [chunk]: given back (RAM short): its slots are kGone, its memory decommitted
    size_t gone_slots_ = 0, regrown_ = 0;
    std::vector<std::vector<int>> where_;
    std::vector<std::vector<float>> heat_;
    std::vector<std::vector<uint32_t>> miss_n_;   // [layer][e]: demand misses (begin), cumulative
    std::vector<std::vector<double>> prio_;       // [layer][e]: the eviction bias (set_prio); sized on first use
    bool prio_on_ = false;
    std::vector<std::vector<uint8_t>> mlow_;      // [layer][e]: DS4_MASK_FIRST's masked experts (set_mask_low); sized on first use
    bool mlow_on_ = false;
    std::vector<uint64_t> hits_in_layer_;
    uint64_t clock_ = 0;
    std::atomic<uint64_t> now_pos_{0};   // (DS4_STORE_PROTECT) the decode position now, set by the serve thread
    bool protect_ = false;               // (DS4_STORE_PROTECT) set_protect: wanted slots are kept
    std::mutex mu_;
    std::unique_ptr<IoQueue> io_;
    Stats st_;
};

}  // namespace strata::ds4
