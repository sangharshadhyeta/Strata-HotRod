// capture_writer.hpp - the engine's side of the capture ring on disk (docs/SPEC-capture.md "Storage").  One writer thread takes
// packed records from a bounded queue and appends them to segment files in the capture folder, the same folder serve/capture.py
// writes its own segments into.  The engine's files are named eng-<pid 8 digits>-<seq 8 digits>.part while written and
// .cap when closed; serve/capture.py and serve/capture_read.py read both kinds.
//
// The request path (the engine's window loop) only calls writer_push and router_drain; neither waits on the disk.  A full queue
// drops the record and counts it.
#pragma once
#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::capture {

struct WriterConfig {
    std::string dir;                  ///< the capture folder (created owner-only)
    std::string fingerprint;          ///< the engine's fingerprint (the server passes it: STRATA_CAPTURE_FP); json_safe
    std::string model;                ///< the model's name for the header; json_safe
    double gib = 4.0;                 ///< the ring's limit: at most this many GiB, and never more than 1/16 of the drive's free space
};

/// Starts the writer thread.  False (msg says why) for a folder it cannot make or a config it refuses.  Idempotent.
bool writer_start(const WriterConfig& cfg, std::string& msg);
/// Appends one packed record.  Never blocks: when the queue is full the record is dropped and counted.
void writer_push(std::vector<uint8_t>&& record);
uint64_t writer_written_bytes();
uint64_t writer_dropped_records();
/// Host, between windows: takes every sample the device ring holds and queues it as a D record.  Returns the count.  No CUDA call
/// from here (the ring is mapped host memory).  Each record carries the extensible meta (DExtras, record_pack.hpp): the
/// per-window drafter state set most recently by drafter_window (cleared after the drain, so a drain with no window before
/// it carries none) and this layer's cumulative top-1 change-rate reduction (capture_router_change_stats).
int router_drain();
/// The per-window drafter state (LOOP-SIGNAL-2 §5.2, the autopilot signal, online): the engine sets it after each decode
/// window's commit (generate.cpp) with the window's accepted/offered draft counts and its re-check confidence (the smallest
/// drafter probability, NaN when the window had none).  The timestamp is taken here.  router_drain stamps it on the D records
/// it drains and clears it, so a drain with no window before it carries none.
void drafter_window(int64_t accepted, int64_t offered, double confidence);
/// The D records' reply bounds.  Between reply_windows_begin (before the request's first decode window; the drafter
/// state and its running totals start from zero) and reply_windows_end (after the request-end drain) a drained sample
/// carries the reply id and the state; outside, it is a prompt window's row: reply 0, no state.
void reply_windows_begin();
void reply_windows_end();
/// Host, at the request's end (between windows): kind C's one record per answer (SPEC-capture section C).  Syncs the device
/// (capture_act_sync), reads the mapped accumulator (capture_act_snapshot), queues the packed record and zeroes the accumulator
/// for the next answer.  `produced` is the answer's emitted token count; the sums and counts are the kernel-side snapshot.
/// Nothing is written when kind C is off or the request accumulated no rows.
void act_end_request(int64_t produced);
/// STRATA_CAPTURE_ACT_EVERY: the activation summaries' layer interval (SPEC-capture section C, every 4th layer by default);
/// unset, unreadable or below 1: the default; 0: kind C off (the router samples stay on).
int act_every_from_env();
/// The engine's capture folder, fingerprint and limits from the environment (STRATA_CAPTURE_DIR, STRATA_CAPTURE_FP, STRATA_CAPTURE_GIB);
/// the folder defaults to /mnt/nvme/strata-data/capture (serve/capture.py's DEFAULT_DIR).
WriterConfig writer_config_from_env();
/// STRATA_CAPTURE_EVERY (falling back to STRATA_CAPTURE_ROUTER_EVERY): the router samples' decode interval (SPEC-capture
/// section D, default 8); unset, unreadable or below 1: the default.
int router_every_from_env();
/// STRATA_CAPTURE_TAIL: how much of the router distribution each D record keeps per layer (default 32 = today's top-32;
/// 64 or 128 for the edge hunt, LOOP-SIGNAL-2 §5.4).  Unset, unreadable or below 1: the default; above kCaptureTailMax: the max.
int router_tail_from_env();

// The per-reply id (LOOP-SIGNAL-2 §5.1): the engine marks each request's decode windows as one reply (generate.cpp calls
// reply_begin at the request's start), and the D/C/E records carry the id, so samples join to replies without time guessing.
// Header-inline so the CPU-only packing tests (and capture_cold.cpp) share it without linking the writer thread.
inline std::atomic<uint64_t>& reply_counter() {
    static std::atomic<uint64_t> r{0};
    return r;
}
/// Marks the start of a new reply (the engine's request loop, before the request's first decode window).
inline void reply_begin() { reply_counter().fetch_add(1, std::memory_order_relaxed); }
/// The reply the engine is in (0 before the first reply_begin).
inline uint64_t reply_id() { return reply_counter().load(std::memory_order_relaxed); }

}  // namespace strata::capture
