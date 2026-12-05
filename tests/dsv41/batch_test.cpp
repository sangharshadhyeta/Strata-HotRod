// The GPU-free parts of --batch on the DeepSeek engine (src/dsv41/ds4_batch.hpp): N slots for N = 2, 3 and 8.
#include "ds4_batch.hpp"

#include <cstdio>
#include <fstream>
#include <map>

namespace b = strata::ds4::batch;
static int fails = 0;
#define EXPECT(x) do { if (!(x)) { std::printf("FAIL line %d: %s\n", __LINE__, #x); ++fails; } } while (0)

int main() {
    std::map<std::string, std::string> env;
    auto get = [&](const char* n) -> const char* {
        const auto it = env.find(n);
        return it == env.end() ? nullptr : it->second.c_str();
    };
    // what runs per slot or as a shared learner, with --batch: none of these refuses the start
    EXPECT(b::refused_env(get).empty());
    env["DS4_RING"] = "1";
    env["DS4_LEND"] = "1";
    env["DS4_KV_REFRESH"] = "1";
    env["STRATA_STANDIN"] = "1";
    env["DS4_STANDIN_LEARN"] = "1";
    env["DS4_STANDIN_BALANCE"] = "1";
    env["DS4_SUBFIT"] = "1";
    env["DS4_SWAP_SECOND_PASS"] = "1";
    env["DS4_MASK"] = "learn";
    env["DS4_MASK_RESIDENT"] = "1";
    env["DS4_PICK"] = "adaptive";
    env["STRATA_LOWRANK"] = "1";
    env["DS4_LAYER_LEARN"] = "1";
    env["STRATA_LA_LEARN"] = "1";
    env["STRATA_DS4_DISK_SKIP_W"] = "0.1";
    env["STRATA_PREFILL_STANDIN"] = "1";
    env["DS4_CHUNK_LEARN"] = "1";
    env["STRATA_DS4_SLOT_KEEP"] = "1";
    EXPECT(b::refused_env(get).empty());
    env["DS4_ROLLBACK"] = "1";
    env["STRATA_ROLLBACK"] = "1";
    EXPECT(b::refused_env(get).empty());

    // --batch N: the count is read as a number; 0 and 1 are one request at a time (the engine's own check), N >= 2 is a batch
    long long n = -1;
    EXPECT(b::parse_slots("2", n) && n == 2);
    EXPECT(b::parse_slots("3", n) && n == 3);
    EXPECT(b::parse_slots("8", n) && n == 8);
    EXPECT(b::parse_slots("12", n) && n == 12);   // no fixed maximum: the memory at start decides
    EXPECT(!b::parse_slots("", n));
    EXPECT(!b::parse_slots("2x", n));
    EXPECT(!b::parse_slots("two", n));
    EXPECT(!b::parse_slots(nullptr, n));

    // the states: N slots and the main one; without batch, one state
    EXPECT(b::states(0) == 1 && b::main_state(0) == 0);
    EXPECT(b::states(2) == 3 && b::main_state(2) == 2);
    EXPECT(b::states(3) == 4 && b::main_state(3) == 3);
    EXPECT(b::states(8) == 9 && b::main_state(8) == 8);
    EXPECT(b::words(2) == "two" && b::words(3) == "3" && b::words(8) == "8");

    int s = -1;
    long long mn = 0;
    std::string rest;
    // N = 2: as before
    EXPECT(b::parse_bgen("BGEN 1 20 temperature=0.0 1,2,3", 2, s, mn, rest) && s == 1 && mn == 20 && rest == " temperature=0.0 1,2,3");
    EXPECT(!b::parse_bgen("BGEN 2 20 1,2", 2, s, mn, rest));
    EXPECT(!b::parse_bgen("BGEN 0 0 1,2", 2, s, mn, rest));
    EXPECT(!b::parse_bgen("BGEN 0 5", 2, s, mn, rest));
    EXPECT(!b::parse_bgen("BGENI 0 5 f 1", 2, s, mn, rest));
    EXPECT(b::parse_bstop("BSTOP 0", 2) == 0);
    EXPECT(b::parse_bstop("BSTOP 1", 2) == 1);
    EXPECT(b::parse_bstop("BSTOP 2", 2) == -1);
    EXPECT(b::parse_bstop("BSTOP x", 2) == -1);
    // N = 3 and N = 8: the slot numbers run to N - 1, and no further
    EXPECT(b::parse_bgen("BGEN 2 7 1,2", 3, s, mn, rest) && s == 2 && mn == 7);
    EXPECT(!b::parse_bgen("BGEN 3 7 1,2", 3, s, mn, rest));
    EXPECT(b::parse_bgen("BGEN 7 1 5", 8, s, mn, rest) && s == 7 && mn == 1);
    EXPECT(!b::parse_bgen("BGEN 8 1 5", 8, s, mn, rest));
    EXPECT(b::parse_bstop("BSTOP 2", 3) == 2);
    EXPECT(b::parse_bstop("BSTOP 3", 3) == -1);
    EXPECT(b::parse_bstop("BSTOP 7", 8) == 7);
    EXPECT(b::parse_bstop("BSTOP 8", 8) == -1);

    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ds4-batch-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string base = (dir / "p.bin").string();
    std::ofstream(base) << "one";
    // the profile's name: ".batch2" for 2 (as before), ".batch<N>" for the others
    const std::string own = b::own_profile(base, 2);
    EXPECT(own == base + ".batch2" && fs::file_size(own) == 3 && !fs::exists(own + ".slots"));
    std::ofstream(own) << "batch run";
    EXPECT(b::own_profile(base, 2) == own && fs::file_size(own) == 9 && fs::file_size(base) == 3);
    const std::string own3 = b::own_profile(base, 3);
    EXPECT(own3 == base + ".batch3" && fs::file_size(own3) == 3);
    EXPECT(b::own_profile(base, 8) == base + ".batch8");
    fs::remove_all(dir);

    // the fit arithmetic: a state is `fixed` bytes and `per_cell` bytes a token.  4 GiB free, 1 GiB fixed, 1 KiB a token, 1000 tokens
    const uint64_t G = 1ull << 30;
    EXPECT(b::largest_slots(4 * G, G, 1024.0, 1000) == 3);      // 4 GiB / (1 GiB + 1000 KiB) = 3.99...
    EXPECT(b::largest_slots(4 * G, G, 0.0, 1000) == 4);         // no per-token part
    EXPECT(b::largest_slots(G / 2, G, 1024.0, 1000) == 0);      // not even one fits
    EXPECT(b::largest_slots(64 * G, G, 1024.0, 1000) == 63);    // 64 GiB / (1 GiB + 1000 KiB) = 63.9...
    // the longest state for N states: N = 2 in 4 GiB with 1 GiB fixed: 2 GiB / 1 KiB a token = 2097152 tokens, capped by max
    EXPECT(b::largest_cells(4 * G, 2, G, 1024.0, 131072) == 131072);
    EXPECT(b::largest_cells(4 * G, 3, G, 1024.0, 1000000) == (int64_t) ((4.0 * G / 3.0 - G) / 1024.0));
    EXPECT(b::largest_cells(4 * G, 8, G, 1024.0, 1000000) == -1);   // 8 fixed parts do not fit in 4 GiB
    EXPECT(b::largest_cells(4 * G, 0, G, 1024.0, 99) == 99);

    std::printf(fails ? "batch_test: %d failures\n" : "batch_test: ok\n", fails);
    return fails != 0;
}
