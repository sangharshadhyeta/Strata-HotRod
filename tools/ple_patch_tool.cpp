// tools/ple_patch_tool.cpp - make a PLE patch for a sensitivity test (CPU only, no GPU, no server).
//
//   ple_patch_tool make --shard1 GGUF --table GGUF --tokens FILE --per-seg N --scale S [--seed K] [--empty] --out PATCH --positions OUT.txt
//
// FILE has one segment per line: "name:id,id,id,..." (the text, as token ids).  For each segment N positions p are taken
// evenly (the first at 100), the 16 table rows the engine reads for position p (its own `ngram_rows`, with the model file's own
// hash constants) get a random target of RMS = S x the RMS of that row's base values (seeded by the row, so a row shared by two
// positions gets one target), gate 1, written as ONE block of the patch.  `--empty` writes no event: an empty patch file.
// OUT.txt lists "segment position" per line, for the analysis.
//
// This is a measurement tool, not a writer: the targets are random.  What a good target is, is the writer's job.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_patch.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace k = strata::kernels;

int main(int argc, char** argv) {
    std::string shard1, table, tokens, out, posout, rowsout;
    int per_seg = 15;
    double scale = 0.1;
    unsigned seed = 1;
    bool empty = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--shard1") shard1 = next();
        else if (a == "--table") table = next();
        else if (a == "--tokens") tokens = next();
        else if (a == "--per-seg") per_seg = std::atoi(next().c_str());
        else if (a == "--scale") scale = std::atof(next().c_str());
        else if (a == "--seed") seed = (unsigned) std::atoi(next().c_str());
        else if (a == "--empty") empty = true;
        else if (a == "--out") out = next();
        else if (a == "--positions") posout = next();
        else if (a == "--rows-out") rowsout = next();
    }
    std::string ctx, alias_to, heads_s = "0-15";
    double alpha = 1.0;
    for (int i = 2; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--ctx") == 0) ctx = argv[i + 1];
        else if (std::strcmp(argv[i], "--alias-to") == 0) alias_to = argv[i + 1];
        else if (std::strcmp(argv[i], "--heads") == 0) heads_s = argv[i + 1];
        else if (std::strcmp(argv[i], "--alpha") == 0) alpha = std::atof(argv[i + 1]);
    }
    const bool alias = argc >= 2 && std::strcmp(argv[1], "alias") == 0;
    const bool info = argc >= 2 && std::strcmp(argv[1], "info") == 0;
    const bool dump = argc >= 2 && std::strcmp(argv[1], "dump") == 0;
    if (info && (shard1.empty() || table.empty() || ctx.empty())) { std::fprintf(stderr, "usage: ple_patch_tool info --shard1 GGUF --table GGUF --ctx a,b,c   (oldest token first)\n"); return 2; }
    if (alias && (shard1.empty() || table.empty() || ctx.empty() || alias_to.empty() || out.empty())) { std::fprintf(stderr, "usage: ple_patch_tool alias --shard1 GGUF --table GGUF --ctx a,b,c --alias-to d,e,f [--heads 8-15] [--alpha A] --out PATCH\n"); return 2; }
    if (dump && (shard1.empty() || table.empty() || tokens.empty() || out.empty())) { std::fprintf(stderr, "usage: ple_patch_tool dump --shard1 GGUF --table GGUF --tokens FILE --out ROWS.f32 [--positions META.txt]   (the 16 base rows of every position, float32 [P,16,D]; META: segment, position, next token)\n"); return 2; }
    if (!info && !alias && !dump && (argc < 2 || std::strcmp(argv[1], "make") != 0 || shard1.empty() || table.empty() || tokens.empty() || out.empty())) {
        std::fprintf(stderr, "usage: ple_patch_tool make --shard1 GGUF --table GGUF --tokens FILE [--per-seg N] [--scale S] [--seed K] [--empty] --out PATCH [--positions OUT.txt]\n");
        return 2;
    }
    // the model file's own hash constants (what generate.cpp does for Qwen4)
    k::PleConsts C{};
    try {
        const strata::GgufFile pg(shard1);
        const strata::MetaValue* vm = pg.get("qwen4exp.ple.layer_multipliers");
        const strata::MetaValue* vv = pg.get("qwen4exp.ple.head_vocab_sizes");
        const strata::MetaValue* vo = pg.get("qwen4exp.ple.head_offsets");
        if (!vm || !vv || !vo || vm->items.size() != (size_t) k::NGRAM_SIZE || vv->items.size() != (size_t) k::PLE_N_HEADS || vo->items.size() != (size_t) k::PLE_N_HEADS) {
            std::fprintf(stderr, "the model file has no PLE hash constants (qwen4exp.ple.*)\n");
            return 1;
        }
        for (int i = 0; i < k::NGRAM_SIZE; ++i) C.mult[i] = vm->items[(size_t) i].u;
        for (int i = 0; i < k::PLE_N_HEADS; ++i) { C.vocab[i] = vv->items[(size_t) i].u; C.offset[i] = vo->items[(size_t) i].u; }
    } catch (const std::exception& e) { std::fprintf(stderr, "cannot read %s: %s\n", shard1.c_str(), e.what()); return 1; }

    k::PleTable t;
    std::string err;
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    if (!t.open(table, err, io)) { std::fprintf(stderr, "cannot open the table: %s\n", err.c_str()); return 1; }
    const uint32_t D = t.dim();
    if (alias) {   // the cue reads what another phrase reads: delta = alpha * (rows of the other phrase - rows of the cue), on the chosen heads
        auto three = [](const std::string& s, int32_t* o) {
            std::stringstream ss(s); int n = 0;
            for (std::string x; std::getline(ss, x, ',') && n < 3;) o[n++] = (int32_t) std::atoi(x.c_str());
            return n == 3;
        };
        int32_t a3[3], b3[3];
        if (!three(ctx, a3) || !three(alias_to, b3)) { std::fprintf(stderr, "--ctx and --alias-to need three token ids each\n"); return 2; }
        int h0 = 0, h1 = 15;
        std::sscanf(heads_s.c_str(), "%d-%d", &h0, &h1);
        const int32_t pa[2] = {a3[0], a3[1]}, pb[2] = {b3[0], b3[1]};
        uint32_t ra[k::PLE_N_HEADS], rb[k::PLE_N_HEADS];
        k::ngram_rows(&a3[2], pa, 1, C, ra);
        k::ngram_rows(&b3[2], pb, 1, C, rb);
        strata::ngram::PlePatch ap(D, t.rows());
        std::vector<std::vector<float>> tg;
        std::vector<strata::ngram::PatchEvent> ev;
        std::vector<float> va(D), vb(D);
        for (int h = h0; h <= h1; ++h) {
            t.read_row(ra[h], va.data()); t.read_row(rb[h], vb.data());
            std::vector<float> d(D);
            for (uint32_t i = 0; i < D; ++i) d[i] = (float) (alpha * ((double) vb[i] - (double) va[i]));
            tg.push_back(std::move(d));
        }
        for (int h = h0, i = 0; h <= h1; ++h, ++i) ev.push_back({ra[h], 1.0f, tg[(size_t) i].data()});
        if (!ap.write_block(ev.data(), ev.size(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        if (!ap.save(out, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
        return 0;
    }
    if (dump) {   // every position's 16 base rows as float32 [P,16,D], and "segment position next-token" per position: for reading what the table holds
        std::ofstream ro(out, std::ios::binary), mo;
        if (!posout.empty()) mo.open(posout);
        std::ifstream in(tokens);
        std::string line;
        std::vector<float> base(D);
        size_t n_pos = 0;
        while (std::getline(in, line)) {
            const size_t c = line.find(':');
            if (c == std::string::npos) continue;
            const std::string name = line.substr(0, c);
            std::vector<int32_t> ids;
            std::stringstream ss(line.substr(c + 1));
            for (std::string x; std::getline(ss, x, ',');) ids.push_back((int32_t) std::atoi(x.c_str()));
            for (size_t p = 2; p + 1 < ids.size(); ++p) {
                const int32_t prev[2] = {ids[p - 2], ids[p - 1]};
                uint32_t rr[k::PLE_N_HEADS];
                k::ngram_rows(&ids[p], prev, 1, C, rr);
                for (int h = 0; h < k::PLE_N_HEADS; ++h) {
                    t.read_row(rr[h], base.data());
                    ro.write(reinterpret_cast<const char*>(base.data()), (std::streamsize) (D * sizeof(float)));
                }
                if (mo.is_open()) mo << name << " " << p << " " << ids[p + 1] << "\n";
                ++n_pos;
            }
        }
        std::fprintf(stderr, "ple_patch_tool dump: %zu positions x %d rows x %u values -> %s\n", n_pos, k::PLE_N_HEADS, (unsigned) D, out.c_str());
        return 0;
    }
    if (info) {   // the 16 rows a text ending in these three tokens reads, and the RMS of each base row
        std::vector<int32_t> c3;
        std::stringstream cs(ctx);
        for (std::string x; std::getline(cs, x, ',');) c3.push_back((int32_t) std::atoi(x.c_str()));
        if (c3.size() != 3) { std::fprintf(stderr, "--ctx needs exactly three token ids\n"); return 2; }
        const int32_t prev[2] = {c3[0], c3[1]};
        uint32_t rr[k::PLE_N_HEADS];
        k::ngram_rows(&c3[2], prev, 1, C, rr);
        std::vector<float> base(D);
        for (int h = 0; h < k::PLE_N_HEADS; ++h) {
            t.read_row(rr[h], base.data());
            double s2 = 0;
            for (float x : base) s2 += (double) x * x;
            std::printf("%d %u %.9g\n", h, rr[h], std::sqrt(s2 / D));
        }
        return 0;
    }
    strata::ngram::PlePatch patch(D, t.rows());

    std::vector<std::vector<float>> targets;      // owned storage for the events
    std::vector<strata::ngram::PatchEvent> events;
    std::map<uint32_t, size_t> made;              // row -> index into targets
    std::vector<std::string> poslines;
    std::ofstream ro;
    if (!rowsout.empty()) ro.open(rowsout);
    std::ifstream in(tokens);
    std::string line;
    while (std::getline(in, line)) {
        const size_t c = line.find(':');
        if (c == std::string::npos) continue;
        const std::string name = line.substr(0, c);
        std::vector<int32_t> ids;
        std::stringstream ss(line.substr(c + 1));
        for (std::string x; std::getline(ss, x, ',');) ids.push_back((int32_t) std::atoi(x.c_str()));
        if (ids.size() < 200) continue;
        if (ro.is_open()) {   // every position's 16 rows, for the analysis (which positions read a patched row)
            for (size_t p = 0; p < ids.size(); ++p) {
                const int32_t prev[2] = {p >= 2 ? ids[p - 2] : -1, p >= 1 ? ids[p - 1] : -1};
                uint32_t rr[k::PLE_N_HEADS];
                k::ngram_rows(&ids[p], prev, 1, C, rr);
                ro << name << " " << p;
                for (int h = 0; h < k::PLE_N_HEADS; ++h) ro << " " << rr[h];
                ro << "\n";
            }
        }
        for (int n = 0; n < per_seg; ++n) {
            const size_t p = 100 + (size_t) n * ((ids.size() - 110) / (size_t) per_seg);
            const int32_t prev[2] = {ids[p - 2], ids[p - 1]};      // oldest first
            uint32_t rows[k::PLE_N_HEADS];
            k::ngram_rows(&ids[p], prev, 1, C, rows);
            poslines.push_back(name + " " + std::to_string(p));
            if (empty) continue;
            for (int h = 0; h < k::PLE_N_HEADS; ++h) {
                if (made.count(rows[h])) continue;
                std::vector<float> base(D), v(D);
                t.read_row(rows[h], base.data());
                double ss2 = 0;
                for (float x : base) ss2 += (double) x * x;
                const double rms = std::sqrt(ss2 / D);
                std::mt19937 rng(seed * 2654435761u + rows[h]);
                std::normal_distribution<float> g(0.0f, 1.0f);
                for (uint32_t i = 0; i < D; ++i) v[i] = (float) (scale * rms) * g(rng);
                made[rows[h]] = targets.size();
                targets.push_back(std::move(v));
            }
        }
    }
    // events after all targets exist (the vector must not move under the pointers)
    if (!empty) {
        for (const auto& kv : made) events.push_back({kv.first, 1.0f, targets[kv.second].data()});
        if (!patch.write_block(events.data(), events.size(), err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    }
    if (!patch.save(out, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    if (!posout.empty()) { std::ofstream po(posout); for (const auto& l : poslines) po << l << "\n"; }
    std::fprintf(stderr, "ple_patch_tool: table %llu rows x %u values; %zu positions, %zu rows written, scale %.4g x row RMS, digest %s\n",
                 (unsigned long long) t.rows(), (unsigned) D, poslines.size(), made.size(), scale, patch.digest().empty() ? "(empty)" : patch.digest().c_str());
    return 0;
}
