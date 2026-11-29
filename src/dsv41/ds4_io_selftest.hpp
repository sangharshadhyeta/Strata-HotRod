// Strata. src/dsv41/ds4_io_selftest.hpp - DS4_IO_SELFTEST=1: the file-read path (ds4_os.hpp's pread_direct / pread_par, ds4_pool.hpp's
// IoQueue and its counters, the DS4_IO_CPUS planner) on a scratch file, no GPU and no model.
//
// What it checks, one line each and a final PASS / FAIL:
//   - direct_span: the aligned span of a read is a multiple of 4096, holds the bytes asked, and adds under two pages.
//   - io_free_cpus: the CPUs left for the read threads when the lane's workers hold some (and none left: empty).
//   - IoQueue: reads of odd offsets and lengths (not aligned, one page, across many pages, ending exactly at the file's end), through the
//     unbuffered path (when the filesystem accepts O_DIRECT) and the buffered one, land the file's bytes where the job says; a read past the
//     file's end fails (bad set, left counted down) and no counter claims it was read; demand reads go ahead of waiting guesses (counter).
//   - counters: every job that got its bytes is counted once in direct / fallback / cached / mem, the failed one in failed; asked <= span < asked + 2 pages per read.
// ds4_main.cpp calls it at start (=1: then the engine goes on; =2: the process ends with the result as its exit code).
// DS4_IO_SELFTEST_DIR: where the scratch file lies (default: the temp directory - often tmpfs, which refuses O_DIRECT: the unbuffered half is
// then skipped with a note; point it at the model's drive to test the real path).
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "ds4_os.hpp"
#include "ds4_pool.hpp"

namespace strata::ds4 {

inline bool io_selftest() {
    bool all = true;
    auto chk = [&](const char* what, bool ok, const std::string& extra = std::string()) {
        std::fprintf(stderr, "ds4 IO-SELFTEST: %-78s %s %s\n", what, ok ? "ok" : "FAIL", extra.c_str());
        all = all && ok;
    };
    namespace fsys = std::filesystem;

    // ---- direct_span: pure
    {
        bool ok = true;
        const uint64_t offs[] = {0, 1, 100, 4095, 4096, 4097, 8191, 12345, (1ull << 33) + 7};
        const uint64_t lens[] = {1, 2, 4095, 4096, 4097, 1000000, 4718592};
        for (uint64_t o : offs)
            for (uint64_t n : lens) {
                const uint64_t sp = os::direct_span(o, n), lead = o % os::kDirectAlign;
                ok = ok && sp % os::kDirectAlign == 0 && sp >= lead + n && sp < lead + n + os::kDirectAlign;
            }
        chk("direct_span: multiple of 4096, holds lead + len, under one page more", ok);
    }
    // ---- io_free_cpus: pure
    {
        std::vector<int> allowed, used = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
        for (int c = 0; c < 12; ++c) allowed.push_back(c);
        const std::vector<int> fr = io_free_cpus(allowed, used);
        chk("io_free_cpus: 12 CPUs, the lane holds 0-9: 10 and 11 are left", fr.size() == 2 && fr[0] == 10 && fr[1] == 11);
        used.push_back(10);
        used.push_back(11);
        chk("io_free_cpus: the lane holds them all: none left (the threads stay where they are)", io_free_cpus(allowed, used).empty());
        chk("io_free_cpus: nothing allowed: none", io_free_cpus({}, {0}).empty());
        const std::vector<int> dup = io_free_cpus({3, 3, 5}, {});
        chk("io_free_cpus: a CPU listed twice is listed once, ascending", dup.size() == 2 && dup[0] == 3 && dup[1] == 5);
    }

    // ---- the scratch file: 8 MiB + 123 bytes of a fixed pseudo-random stream (the last page partial)
    const uint64_t fsize = (8ull << 20) + 123;
    std::vector<uint8_t> ref((size_t) fsize);
    {
        uint64_t x = 0x9E3779B97F4A7C15ull;
        for (auto& b : ref) {
            x = x * 6364136223846793005ull + 1442695040888963407ull;
            b = (uint8_t) (x >> 56);
        }
    }
    std::error_code ec;
    const char* dir_env = std::getenv("DS4_IO_SELFTEST_DIR");
    const fsys::path dir = dir_env != nullptr && dir_env[0] != '\0' ? fsys::path(dir_env) : fsys::temp_directory_path(ec);
    const std::string path = (dir / ("ds4-io-selftest-" + std::to_string((long long) std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin")).string();
    {
        std::ofstream f(path, std::ios::binary);
        f.write((const char*) ref.data(), (std::streamsize) ref.size());
        if (!f) {
            chk("scratch file written", false, path);
            return false;
        }
    }
    const os::fd_t fd = os::open_ro(path), dfd = os::open_direct(path);
    chk("scratch file opened", fd != os::kBadFd, path);
    if (fd == os::kBadFd) {
        fsys::remove(path, ec);
        return false;
    }
    std::fprintf(stderr, "ds4 IO-SELFTEST: unbuffered handle %s on %s\n", dfd != os::kBadFd ? "open" : "NOT available (O_DIRECT refused: buffered half only)", path.c_str());

    struct Case {
        uint64_t off, len;
        bool exact;
        bool expect_ok;
    };
    const std::vector<Case> cases = {
        {0, 4096, false, true},          {1, 1, false, true},           {4095, 2, false, true},         {4096, 4096, false, true},
        {100, 3000000, false, true},     {12345, 1u << 20, false, true}, {fsize - 5000, 5000, false, true}, {fsize - 1, 1, false, true},
        {0, 4096, true, true},           {4095, 9000, true, true},      {777777, 2500000, true, true},  {fsize - 4097, 4097, true, true},
        {fsize - 10, 100, false, false}, {fsize - 10, 100, true, false},   // (past the file's end: no read can give these bytes)
    };
    {
        IoQueue q(4);
        q.set_name("ds4 io selftest");
        const auto c0 = q.counts();
        std::atomic<int> left((int) cases.size());
        std::vector<std::atomic<bool>> bad(cases.size());
        std::vector<std::vector<uint8_t>> buf(cases.size());
        std::vector<uint8_t*> dst(cases.size());
        std::vector<IoQueue::Job> jobs(cases.size());
        const uint8_t kSentinel = 0xA5;
        for (size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            bad[i].store(false);
            const uint64_t span = os::direct_span(c.off, c.len);
            buf[i].assign((size_t) span + 3 * os::kDirectAlign, kSentinel);
            uint8_t* al = (uint8_t*) (((uintptr_t) buf[i].data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
            dst[i] = c.exact ? al + 64 : al;   // (an exact job's dst needs no alignment: 64 bytes in)
            IoQueue::Job& j = jobs[i];
            j.fd = fd;
            j.dfd = dfd;
            j.off = c.off;
            j.len = c.len;
            j.dst = dst[i];
            j.exact = c.exact;
            j.left = &left;
            j.bad = &bad[i];
        }
        // the guesses first (the low queue), then the demand reads: with one thread's worth of work ahead of them they go first
        q.push(jobs.data(), (int) jobs.size(), true);
        auto wait_done = [&](std::atomic<int>& l, int secs) {
            const auto t0 = std::chrono::steady_clock::now();
            while (l.load(std::memory_order_acquire) != 0 && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(secs))
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return l.load(std::memory_order_acquire) == 0;
        };
        chk("IoQueue: every job finished (counted down) within 60 s", wait_done(left, 60));
        bool bytes_ok = true, fail_ok = true, guard_ok = true;
        int n_ok = 0, n_fail = 0;
        for (size_t i = 0; i < cases.size(); ++i) {
            const Case& c = cases[i];
            const bool b = bad[i].load();
            if (c.expect_ok) {
                fail_ok = fail_ok && !b;
                const uint64_t lead = c.exact ? 0 : c.off % os::kDirectAlign;
                if (!b && std::memcmp(dst[i] + lead, ref.data() + c.off, (size_t) c.len) != 0) {
                    bytes_ok = false;
                    std::fprintf(stderr, "ds4 IO-SELFTEST:   case %zu (off %llu len %llu%s): bytes differ\n", i, (unsigned long long) c.off,
                                 (unsigned long long) c.len, c.exact ? " exact" : "");
                }
                if (!b) ++n_ok;
                if (c.exact) {   // an exact read writes the len bytes and nothing around them
                    guard_ok = guard_ok && dst[i][-1] == kSentinel && dst[i][c.len] == kSentinel;
                }
            } else {
                fail_ok = fail_ok && b;   // (a read past the end must report bad)
                if (b) ++n_fail;
            }
        }
        chk("IoQueue: reads of odd offsets / lengths land the file's bytes (compared byte for byte)", bytes_ok && n_ok > 0);
        chk("IoQueue: a read past the file's end sets bad (and no other job does)", fail_ok && n_fail == 2);
        chk("IoQueue: an exact read leaves the bytes around its destination alone", guard_ok);
        const auto c1 = q.counts();
        const uint64_t counted = (c1.direct - c0.direct) + (c1.fallback - c0.fallback) + (c1.cached - c0.cached) + (c1.mem - c0.mem);
        chk("counters: every job that got its bytes is counted once (direct + fallback + cached + mem)", counted == (uint64_t) n_ok,
            "(" + std::to_string(counted) + " counted, " + std::to_string(n_ok) + " read)");
        chk("counters: the jobs past the end are counted as failed", c1.failed - c0.failed == (uint64_t) n_fail);
        const uint64_t asked = c1.asked - c0.asked, span = c1.span - c0.span, nd = c1.direct - c0.direct;
        if (dfd != os::kBadFd)
            chk("counters: unbuffered reads happened, and span is asked plus under two pages each", nd > 0 && span >= asked && span < asked + nd * 2 * os::kDirectAlign,
                "(" + std::to_string(nd) + " reads, asked " + std::to_string(asked) + ", span " + std::to_string(span) + ")");
        else
            chk("counters: no direct handle: every read counted as cached (buffered), none unbuffered", nd == 0 && c1.cached - c0.cached == (uint64_t) n_ok);
        std::fprintf(stderr, "ds4 IO-SELFTEST: %s\n", q.delta_line(c0).c_str());

        // ---- demand reads go ahead of waiting guesses: one thread, 48 guesses of 2 MB, then one demand read behind them all
        {
            IoQueue q1(1);
            q1.set_name("ds4 io selftest (1 thread)");
            const auto b0 = q1.counts();
            const int ng = 48;
            std::atomic<int> l2(ng + 1);
            std::atomic<bool> bd(false);
            std::vector<IoQueue::Job> gj((size_t) ng);
            std::vector<std::vector<uint8_t>> gb((size_t) ng + 1);
            auto aligned = [&](std::vector<uint8_t>& v, size_t n) {
                v.assign(n + 2 * os::kDirectAlign, 0);
                return (uint8_t*) (((uintptr_t) v.data() + os::kDirectAlign - 1) & ~(uintptr_t) (os::kDirectAlign - 1));
            };
            for (int i = 0; i < ng; ++i) {
                IoQueue::Job& j = gj[(size_t) i];
                j.fd = fd;
                j.dfd = dfd;
                j.off = (uint64_t) (i % 3) * 2000000ull + 17;
                j.len = 2u << 20;
                j.dst = aligned(gb[(size_t) i], (size_t) os::direct_span(j.off, j.len));
                j.left = &l2;
                j.bad = &bd;
                j.from = i;
                j.tl_layer = i;
            }
            q1.push(gj.data(), ng, true);
            IoQueue::Job d;
            d.fd = fd;
            d.dfd = dfd;
            d.off = 4096 * 5 + 3;
            d.len = 100000;
            d.dst = aligned(gb[(size_t) ng], (size_t) os::direct_span(d.off, d.len));
            d.left = &l2;
            d.bad = &bd;
            uint8_t* const dp = d.dst;
            q1.push(&d, 1, false);
            const bool done = wait_done(l2, 60);
            const auto b1 = q1.counts();
            chk("IoQueue (1 thread, 48 guesses queued, then a demand read): all done, none bad", done && !bd.load());
            chk("counters: the demand read was taken ahead of the waiting guesses (jumped >= 1)", b1.jumped - b0.jumped >= 1, "(jumped " + std::to_string(b1.jumped - b0.jumped) + ")");
            chk("IoQueue: the demand read's bytes are the file's", !bd.load() && std::memcmp(dp + d.off % os::kDirectAlign, ref.data() + d.off, (size_t) d.len) == 0);
        }
    }
    os::close_fd(fd);
    os::close_fd(dfd);
    fsys::remove(path, ec);
    std::fprintf(stderr, "ds4 IO-SELFTEST: %s\n", all ? "PASS" : "FAIL");
    return all;
}

}  // namespace strata::ds4
