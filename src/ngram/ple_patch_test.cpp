// src/ngram/ple_patch_test.cpp - the PLE patch (ngram/ple_patch.hpp) and its hook in PleTable.
//
//   ple_patch_test --selftest [--dir D]     CPU and disk only: no model, no GPU, no server
//
// Part A is the store on its own: the paper's D1 operator against hand-computed values, its bound, the lazy decay, the file
// format, the digest, refusals.  Part B hangs a patch on a real PleTable (a synthetic GGUF table, both I/O modes, the Qwen4
// layout of 128-value Q8_0 rows and the Qwen3.8 layout of 160-value IQ4_NL rows) and proves that
//   * with no patch and with an empty patch every read is byte-identical to before,
//   * a patched row reads as base + patch to the last bit and an unpatched row is untouched, in read_row, gather,
//     issue/collect and gather_batch alike,
//   * removing the patch gives the original bytes back.
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_patch.hpp"

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace k = strata::kernels;
namespace ng = strata::ngram;

static int g_fail = 0;
#define CHECK(cond, ...) do { if (!(cond)) { ++g_fail; std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)

namespace {

bool near(double a, double b, double tol = 1e-5) { return std::fabs(a - b) <= tol * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); }

std::vector<float> vec(uint32_t dim, float base, float step) {
    std::vector<float> v(dim);
    for (uint32_t i = 0; i < dim; ++i) v[i] = base + step * (float) i;
    return v;
}

double norm(const std::vector<float>& v) { double s = 0; for (float x : v) s += (double) x * x; return std::sqrt(s); }

// ------------------------------------------------------------------------------------------------ Part A: the store

void d1_operator() {
    const uint32_t D = 8;
    ng::PlePatch p(D, 1000);
    std::string err;
    CHECK(p.empty() && p.size() == 0 && p.digest().empty(), "a new patch is empty and has no digest");

    // one event, beta 1: delta = v
    auto v1 = vec(D, 1.0f, 0.5f);
    ng::PatchEvent e1{7, 1.0f, v1.data()};
    CHECK(p.write_block(&e1, 1, err), "write: %s", err.c_str());
    std::vector<float> d(D);
    uint32_t c = 0;
    CHECK(p.get_row(7, d.data(), &c) && c == 1, "row 7 written once");
    for (uint32_t i = 0; i < D; ++i) CHECK(near(d[i], v1[i]), "beta 1 into an empty row: delta == v (dim %u: %g vs %g)", i, d[i], v1[i]);
    CHECK(!p.empty() && p.size() == 1 && p.clock() == 1, "one row, one block");

    // two events to the SAME row in ONE block: n_j = 2, A = (1*v2 + 0.5*v3)/2, w = 0.75, delta' = 0.25 delta + A
    auto v2 = vec(D, -2.0f, 0.25f), v3 = vec(D, 4.0f, -1.0f);
    ng::PatchEvent blk[2] = {{7, 1.0f, v2.data()}, {7, 0.5f, v3.data()}};
    CHECK(p.write_block(blk, 2, err), "write: %s", err.c_str());
    CHECK(p.get_row(7, d.data(), &c) && c == 2, "a block counts once per row, however many events: c = 2");
    for (uint32_t i = 0; i < D; ++i) {
        const double A = (1.0 * v2[i] + 0.5 * v3[i]) / 2.0, w = (1.0 + 0.5) / 2.0;
        const double want = (1.0 - w) * v1[i] + A;
        CHECK(near(d[i], want), "D1 with two events: dim %u got %g want %g", i, d[i], want);
    }

    // a gate of 0 still counts in n_j: (v, beta 1) and (v', beta 0) average to half the target
    ng::PatchEvent z[2] = {{9, 1.0f, v2.data()}, {9, 0.0f, v3.data()}};
    CHECK(p.write_block(z, 2, err), "write: %s", err.c_str());
    CHECK(p.get_row(9, d.data(), &c), "row 9 written");
    for (uint32_t i = 0; i < D; ++i) CHECK(near(d[i], 0.5 * v2[i]), "beta 0 events count in n_j: dim %u got %g want %g", i, d[i], 0.5 * v2[i]);

    // all-zero gates leave a row unchanged but still count the block
    p.get_row(7, d.data(), &c);
    const std::vector<float> before = d;
    const uint32_t cb = c;
    ng::PatchEvent zz{7, 0.0f, v3.data()};
    CHECK(p.write_block(&zz, 1, err), "write: %s", err.c_str());
    p.get_row(7, d.data(), &c);
    for (uint32_t i = 0; i < D; ++i) CHECK(near(d[i], before[i]), "beta 0 alone leaves the row as it was");
    CHECK(c == cb + 1, "...but the row's write count still goes up");

    // an empty block is not a block
    const uint64_t clk = p.clock();
    CHECK(p.write_block(nullptr, 0, err) && p.clock() == clk, "zero events: the clock does not move");
}

void bound_proposition() {
    // Proposition 1: if every |v| <= V then |delta_j+| <= max(|delta_j|, V), whatever the gates and however many events
    const uint32_t D = 16;
    ng::PlePatch p(D, 50);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f), g(0.0f, 1.0f);
    const double V = 3.0;
    std::string err;
    bool ok = true;
    std::vector<float> d(D);
    for (int blk = 0; blk < 400 && ok; ++blk) {
        const int n = 1 + (int) (rng() % 9);
        std::vector<std::vector<float>> tg(n, std::vector<float>(D));
        std::vector<ng::PatchEvent> ev(n);
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (uint32_t k = 0; k < D; ++k) { tg[i][k] = u(rng); s += (double) tg[i][k] * tg[i][k]; }
            const double sc = V * (0.2 + 0.8 * g(rng)) / std::sqrt(s);
            for (uint32_t k = 0; k < D; ++k) tg[i][k] = (float) (tg[i][k] * sc);
            ev[i] = {(uint32_t) (rng() % 6), g(rng), tg[i].data()};
        }
        std::vector<double> prev(6, 0.0);
        for (uint32_t r = 0; r < 6; ++r) if (p.get_row(r, d.data())) prev[r] = norm(d);
        CHECK(p.write_block(ev.data(), (size_t) n, err), "write: %s", err.c_str());
        for (uint32_t r = 0; r < 6; ++r)
            if (p.get_row(r, d.data()) && norm(d) > std::max(prev[r], V) * (1.0 + 1e-5)) { ok = false; CHECK(false, "row %u grew past max(|delta|, V): %g > %g", r, norm(d), std::max(prev[r], V)); }
    }
    CHECK(ok, "the bound held for 400 random blocks");
}

void lazy_decay() {
    const uint32_t D = 4;
    ng::PlePatch p(D, 100, 0.5f);
    std::string err;
    auto v = vec(D, 1.0f, 1.0f);
    ng::PatchEvent a{3, 1.0f, v.data()};
    CHECK(p.write_block(&a, 1, err), "%s", err.c_str());                 // clock 1, row 3 = v
    auto w = vec(D, 0.0f, 0.0f);
    ng::PatchEvent b{4, 1.0f, w.data()};
    CHECK(p.write_block(&b, 1, err), "%s", err.c_str());                 // clock 2
    CHECK(p.write_block(&b, 1, err), "%s", err.c_str());                 // clock 3
    std::vector<float> d(D);
    CHECK(p.get_row(3, d.data()), "row 3");
    for (uint32_t i = 0; i < D; ++i) CHECK(near(d[i], v[i] * 0.25), "a read applies alpha^elapsed (2 blocks): dim %u got %g want %g", i, d[i], v[i] * 0.25);
    CHECK(p.clock() == 3, "a read does not advance the clock");
    // a read does not write back
    std::vector<float> out(D, 10.0f);
    p.add_row(3, out.data());
    for (uint32_t i = 0; i < D; ++i) CHECK(near(out[i], 10.0 + v[i] * 0.25), "add_row applies the decay");
    // writing the row again decays it first, then D1: beta 1, target u -> delta = u (the old value is fully replaced)
    auto u = vec(D, 5.0f, 0.0f);
    ng::PatchEvent c{3, 0.5f, u.data()};
    CHECK(p.write_block(&c, 1, err), "%s", err.c_str());                 // clock 4: decayed to v * 0.125, then (1 - 0.5) * that + 0.5 * u
    CHECK(p.get_row(3, d.data()), "row 3");
    for (uint32_t i = 0; i < D; ++i) CHECK(near(d[i], 0.5 * v[i] * 0.125 + 0.5 * 5.0), "decay then D1: dim %u got %g", i, d[i]);
}

void reads() {
    const uint32_t D = 8;
    ng::PlePatch p(D, 100);
    std::string err;
    // empty: add_rows touches nothing, byte for byte
    std::vector<float> base(3 * D);
    for (size_t i = 0; i < base.size(); ++i) base[i] = 0.1f * (float) i - 1.0f;
    std::vector<float> out = base;
    const uint32_t rows[3] = {5, 6, 5};
    p.add_rows(rows, 3, out.data());
    CHECK(std::memcmp(out.data(), base.data(), base.size() * sizeof(float)) == 0, "an empty patch changes no byte");
    auto v = vec(D, 2.0f, 1.0f);
    ng::PatchEvent e{5, 1.0f, v.data()};
    CHECK(p.write_block(&e, 1, err), "%s", err.c_str());
    out = base;
    p.add_rows(rows, 3, out.data());
    for (uint32_t i = 0; i < D; ++i) {
        CHECK(out[i] == base[i] + v[i], "row 5 (first use) is base + patch exactly");
        CHECK(out[D + i] == base[D + i], "row 6 has no patch and is untouched");
        CHECK(out[2 * D + i] == base[2 * D + i] + v[i], "row 5 (second use) is base + patch exactly");
    }
}

void refusals() {
    const uint32_t D = 4;
    ng::PlePatch p(D, 10);
    std::string err;
    auto v = vec(D, 1.0f, 0.0f);
    ng::PatchEvent bad_row{10, 1.0f, v.data()};
    CHECK(!p.write_block(&bad_row, 1, err) && err.find("row 10") != std::string::npos, "a row outside the table is refused: %s", err.c_str());
    ng::PatchEvent bad_gate{1, 1.5f, v.data()};
    CHECK(!p.write_block(&bad_gate, 1, err), "a gate above 1 is refused");
    ng::PatchEvent nan_gate{1, std::nanf(""), v.data()};
    CHECK(!p.write_block(&nan_gate, 1, err), "a NaN gate is refused");
    auto nv = v; nv[2] = INFINITY;
    ng::PatchEvent bad_v{1, 1.0f, nv.data()};
    CHECK(!p.write_block(&bad_v, 1, err), "a non-finite target is refused");
    ng::PatchEvent ok{1, 1.0f, v.data()};
    ng::PatchEvent mixed[2] = {ok, bad_row};
    CHECK(!p.write_block(mixed, 2, err) && p.empty(), "a block with one bad event writes nothing at all");
}

void files_and_digest(const std::string& dir) {
    const uint32_t D = 6;
    ng::PlePatch p(D, 5000, 0.9f);
    std::string err;
    CHECK(p.digest().empty(), "empty: no digest");
    auto a = vec(D, 1.0f, 0.1f), b = vec(D, -3.0f, 0.7f);
    ng::PatchEvent ev[3] = {{11, 0.9f, a.data()}, {4999, 0.4f, b.data()}, {11, 0.2f, b.data()}};
    CHECK(p.write_block(ev, 3, err), "%s", err.c_str());
    ng::PatchEvent e2{0, 1.0f, a.data()};
    CHECK(p.write_block(&e2, 1, err), "%s", err.c_str());
    const std::string dg = p.digest();
    CHECK(dg.size() == 16, "the digest is 16 hex digits");
    CHECK(p.digest() == dg, "the same content gives the same digest");

    const std::string path = dir + "/ple_patch_selftest.strplep";
    CHECK(p.save(path, err), "save: %s", err.c_str());
    ng::PlePatch q(D, 5000);
    CHECK(q.load(path, err), "load: %s", err.c_str());
    CHECK(q.digest() == dg && q.alpha() == 0.9f && q.clock() == p.clock() && q.size() == p.size(), "a saved patch loads back identical (digest, alpha, clock, rows)");
    std::vector<float> x(D), y(D);
    for (uint32_t r : {0u, 11u, 4999u}) {
        uint32_t cx = 0, cy = 0;
        CHECK(p.get_row(r, x.data(), &cx) && q.get_row(r, y.data(), &cy) && cx == cy && std::memcmp(x.data(), y.data(), D * sizeof(float)) == 0, "row %u identical after the round trip", r);
    }
    CHECK(!q.get_row(12, x.data()), "an unwritten row stays unwritten");

    ng::PlePatch wrong_dim(D + 2, 5000), wrong_rows(D, 4000);
    CHECK(!wrong_dim.load(path, err) && err.find("6-value") != std::string::npos, "another row width is refused: %s", err.c_str());
    CHECK(!wrong_rows.load(path, err) && err.find("5000 rows") != std::string::npos, "another row count is refused: %s", err.c_str());
    CHECK(wrong_dim.empty() && wrong_rows.empty(), "a refused load leaves the patch as it was");

    {   // a flipped byte in the body fails the checksum
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(60);
        char c = 0;
        f.read(&c, 1);
        f.seekp(60);
        c = (char) (c ^ 0x40);
        f.write(&c, 1);
    }
    ng::PlePatch r(D, 5000);
    CHECK(!r.load(path, err) && err.find("checksum") != std::string::npos, "a damaged file is refused: %s", err.c_str());
    CHECK(!r.load(dir + "/no_such_patch_file", err), "a missing file is refused");

    ng::PatchEvent e3{12, 1.0f, b.data()};
    CHECK(p.write_block(&e3, 1, err), "%s", err.c_str());
    CHECK(p.digest() != dg, "a write changes the digest");
    const uint64_t ver = p.version();
    p.clear();
    CHECK(p.empty() && p.digest().empty() && p.version() > ver && p.clock() == 0, "clear: empty, no digest, version moved on, clock restarts");
    std::filesystem::remove(path);
}

void threads() {
    // readers see whole rows while a writer writes blocks: every row is always a multiple of the same vector
    const uint32_t D = 32;
    ng::PlePatch p(D, 64);
    std::atomic<bool> stop{false};
    std::atomic<int> torn{0};
    auto vv = vec(D, 1.0f, 0.0f);   // all ones
    std::string err;
    ng::PatchEvent seed{1, 1.0f, vv.data()};
    p.write_block(&seed, 1, err);
    std::vector<std::thread> rd;
    for (int t = 0; t < 4; ++t) rd.emplace_back([&] {
        std::vector<float> o(D);
        while (!stop.load()) {
            std::fill(o.begin(), o.end(), 0.0f);
            if (p.add_row(1, o.data())) for (uint32_t i = 1; i < D; ++i) if (o[i] != o[0]) torn.fetch_add(1);
        }
    });
    std::mt19937 rng(9);
    for (int i = 0; i < 3000; ++i) {
        std::vector<float> t(D, (float) (rng() % 7));
        ng::PatchEvent e{1, 0.5f, t.data()};
        p.write_block(&e, 1, err);
    }
    stop = true;
    for (auto& th : rd) th.join();
    CHECK(torn.load() == 0, "a reader never saw half a row (%d torn reads)", torn.load());
}

// ------------------------------------------------------------------------------------------------ Part B: on a PleTable

struct Layout { const char* name; uint32_t type_id; uint32_t dim; uint32_t block_bytes; };

std::string write_table(const std::string& dir, const Layout& L, uint32_t rows) {
    const std::string path = dir + "/ple_patch_selftest.gguf";
    std::ofstream out(path, std::ios::binary);
    if (!out) return {};
    const auto le = [](auto value, int bytes) { std::string s((size_t) bytes, '\0'); for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff); return s; };
    const auto str = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(1ull, 8);
    head += str("general.architecture") + le(8u, 4) + str("strata-ple");
    head += str("per_layer_token_embd.weight") + le(2u, 4) + le((uint64_t) L.dim, 8) + le((uint64_t) rows, 8) + le(L.type_id, 4) + le(0ull, 8);
    while (head.size() % 32) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    const uint32_t blocks = L.dim / 32, rb = blocks * L.block_bytes;
    std::mt19937 rng(21);
    std::vector<uint8_t> row(rb);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t b = 0; b < blocks; ++b) {
            uint8_t* blk = row.data() + (size_t) b * L.block_bytes;
            const uint16_t d = 0x2e66;                               // f16 0.1: a finite scale, so no NaN in the base rows
            blk[0] = (uint8_t) d; blk[1] = (uint8_t) (d >> 8);
            for (uint32_t i = 2; i < L.block_bytes; ++i) blk[i] = (uint8_t) rng();
        }
        out.write((const char*) row.data(), rb);
    }
    out.close();
    return out ? path : std::string();
}

bool same_bytes(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

void on_table(const std::string& dir, const Layout& L, k::PleIo mode) {
    const uint32_t rows = 600;
    const char* mname = mode == k::PleIo::Direct ? "direct" : "mmap";
    const std::string path = write_table(dir, L, rows);
    CHECK(!path.empty(), "%s: no table written", L.name);
    if (path.empty()) return;
    k::PleTable t;
    k::PleIoOptions io;
    io.mode = mode; io.max_inflight = 8; io.cache_rows = 64; io.io_thread = false;
    std::string err;
    CHECK(t.open(path, err, io), "%s/%s: open: %s", L.name, mname, err.c_str());
    if (g_fail) return;
    const uint32_t D = t.dim();
    CHECK(D == L.dim, "%s/%s: the table's row width is %u, not %u", L.name, mname, D, L.dim);

    // the rows a token and a prompt would read: duplicates on purpose, patched and unpatched mixed
    std::mt19937 rng(3);
    const size_t nt = 40, n = nt * 16;
    std::vector<uint32_t> rws(n);
    for (size_t i = 0; i < n; ++i) rws[i] = rng() % 90;           // 90 distinct rows over 640 reads
    auto read_all = [&](std::vector<float>& rr, std::vector<float>& ga, std::vector<float>& ic, std::vector<float>& gb) {
        rr.assign(n * D, 0.0f); ga.assign(16 * D, 0.0f); ic.assign(16 * D, 0.0f); gb.assign(n * D, 0.0f);
        for (size_t i = 0; i < n; ++i) t.read_row(rws[i], rr.data() + i * D);
        t.gather(rws.data(), ga.data());
        std::string e;
        CHECK(t.issue(rws.data() + 16), "issue");
        CHECK(t.collect(ic.data(), e), "collect: %s", e.c_str());
        CHECK(t.gather_batch(rws.data(), nt, gb.data(), e), "gather_batch: %s", e.c_str());
    };
    // the decode path's fast lane: rows prefetched into the reader's slots, then a small gather_batch that matches them
    // (Direct mode only; in mmap mode this is an ordinary gather_batch and still must be patched)
    const size_t nf = 3;
    auto fast_lane = [&](std::vector<float>& o) {
        o.assign(nf * 16 * D, 0.0f);
        for (size_t tkn = 0; tkn < nf; ++tkn) t.prefetch_rows(rws.data() + tkn * 16);
        std::string e;
        CHECK(t.gather_batch(rws.data(), nf, o.data(), e), "fast-lane gather_batch: %s", e.c_str());
    };
    std::vector<float> r0, g0, i0, b0, f0;
    read_all(r0, g0, i0, b0);                                     // no patch: the reference
    fast_lane(f0);

    ng::PlePatch wrong_w(D + 32, rows), wrong_n(D, rows + 1), patch(D, rows);
    CHECK(!t.set_patch(&wrong_w, err) && err.find("values wide") != std::string::npos, "%s/%s: a patch of another width is refused: %s", L.name, mname, err.c_str());
    CHECK(!t.set_patch(&wrong_n, err) && err.find("rows") != std::string::npos, "%s/%s: a patch for another row count is refused: %s", L.name, mname, err.c_str());
    CHECK(t.patch() == nullptr, "%s/%s: a refused patch is not set", L.name, mname);

    CHECK(t.set_patch(&patch, err), "%s/%s: %s", L.name, mname, err.c_str());
    std::vector<float> r1, g1, i1, b1, f1;
    read_all(r1, g1, i1, b1);
    fast_lane(f1);
    CHECK(same_bytes(r0, r1) && same_bytes(g0, g1) && same_bytes(i0, i1) && same_bytes(b0, b1) && same_bytes(f0, f1),
          "%s/%s: an EMPTY patch changes no byte of read_row, gather, issue/collect or gather_batch", L.name, mname);

    // write a patch to 25 of the 90 rows
    std::vector<std::vector<float>> tg;
    std::vector<ng::PatchEvent> ev;
    std::vector<int> patched(rows, 0);
    for (uint32_t r = 0; r < 90; r += 4) { tg.push_back(vec(D, 0.01f * (float) r, 0.002f)); patched[r] = 1; }
    for (size_t i = 0, r = 0; r < 90; r += 4, ++i) ev.push_back({(uint32_t) r, 0.8f, tg[i].data()});
    CHECK(patch.write_block(ev.data(), ev.size(), err), "%s", err.c_str());
    std::vector<float> r2, g2, i2, b2, f2;
    read_all(r2, g2, i2, b2);
    fast_lane(f2);
    auto expect = [&](const std::vector<float>& base, const std::vector<float>& got, size_t first, size_t count, const char* what) {
        size_t bad = 0, hit = 0;
        for (size_t i = 0; i < count; ++i) {
            const uint32_t row = rws[first + i];
            std::vector<float> want(base.begin() + (ptrdiff_t) (i * D), base.begin() + (ptrdiff_t) ((i + 1) * D));
            if (patched[row]) { patch.add_row(row, want.data()); ++hit; }
            bad += std::memcmp(want.data(), got.data() + i * D, D * sizeof(float)) != 0;
        }
        CHECK(bad == 0 && hit > 0, "%s/%s: %s: %zu of %zu reads differ from base + patch (%zu were patched rows)", L.name, mname, what, bad, count, hit);
    };
    expect(r0, r2, 0, n, "read_row");
    expect(g0, g2, 0, 16, "gather");
    expect(i0, i2, 16, 16, "issue/collect");
    expect(b0, b2, 0, n, "gather_batch");
    expect(f0, f2, 0, nf * 16, "gather_batch after prefetch (fast lane)");

    // the patch comes off: the original bytes, exactly
    CHECK(t.set_patch(nullptr, err) && t.patch() == nullptr, "remove");
    std::vector<float> r3, g3, i3, b3, f3;
    read_all(r3, g3, i3, b3);
    fast_lane(f3);
    CHECK(same_bytes(r0, r3) && same_bytes(g0, g3) && same_bytes(i0, i3) && same_bytes(b0, b3) && same_bytes(f0, f3), "%s/%s: with the patch removed every read is the original again", L.name, mname);
    t.close();
    std::filesystem::remove(path);
}

}  // namespace

int main(int argc, char** argv) {
    std::string dir = std::filesystem::temp_directory_path().string();
    bool self = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--selftest") == 0) self = true;
        else if (std::strcmp(argv[i], "--dir") == 0 && i + 1 < argc) dir = argv[++i];
    }
    if (!self) { std::fprintf(stderr, "usage: ple_patch_test --selftest [--dir D]\n"); return 2; }
    d1_operator(); std::printf("D1 operator ok=%d\n", g_fail == 0);
    bound_proposition(); std::printf("bound ok=%d\n", g_fail == 0);
    lazy_decay(); std::printf("decay ok=%d\n", g_fail == 0);
    reads(); std::printf("reads ok=%d\n", g_fail == 0);
    refusals(); std::printf("refusals ok=%d\n", g_fail == 0);
    files_and_digest(dir); std::printf("files and digest ok=%d\n", g_fail == 0);
    threads(); std::printf("threads ok=%d\n", g_fail == 0);
    const Layout q4{"Q8_0 x128 (Qwen4)", 8, 128, 34}, q38{"IQ4_NL x160 (Qwen3.8)", 20, 160, 18};
    for (const Layout* L : {&q4, &q38})
        for (k::PleIo m : {k::PleIo::Direct, k::PleIo::Mmap}) on_table(dir, *L, m);
    std::printf("on a PleTable ok=%d\n", g_fail == 0);
    std::printf(g_fail == 0 ? "ple_patch_test: all checks passed\n" : "ple_patch_test: %d FAILED\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
