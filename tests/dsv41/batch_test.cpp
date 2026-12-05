// The GPU-free parts of --batch on the DeepSeek engine (src/dsv41/ds4_batch.hpp).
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
    EXPECT(b::refused_env(get).empty());
    env["DS4_RING"] = "0";
    env["STRATA_LA_LEARN"] = "0";
    env["STRATA_DS4_SLOT_KEEP"] = "1";   // (the server's default: turned off with a note, not a refusal)
    env["DS4_PICK"] = "flow";
    EXPECT(b::refused_env(get).empty());
    // the decode stand-ins run in batch (Qwen reads STRATA_STANDIN with no batch gate): not refused; their learner is
    env["STRATA_STANDIN"] = "1";
    EXPECT(b::refused_env(get).empty());
    // the stand-in learners, the mask learner and the second-pass swaps run per slot as shared learners (docs/BATCH-ds-features.md)
    env["DS4_STANDIN_LEARN"] = "1";
    env["DS4_STANDIN_BALANCE"] = "1";
    env["DS4_SUBFIT"] = "1";
    env["DS4_SWAP_SECOND_PASS"] = "1";
    env["DS4_MASK"] = "learn";
    env["DS4_MASK_RESIDENT"] = "1";
    EXPECT(b::refused_env(get).empty());
    env["DS4_PICK"] = "adaptive";
    EXPECT(b::refused_env(get).size() == 1);   // (the adaptive path model: still refused)
    // the skip rules, the layer rule and the look-ahead learner: shared, per-token rules (docs/BATCH-ds-features.md)
    env["STRATA_LOWRANK"] = "1";
    env["DS4_LAYER_LEARN"] = "1";
    env["STRATA_LA_LEARN"] = "1";
    env["STRATA_DS4_DISK_SKIP_W"] = "0.1";
    EXPECT(b::refused_env(get).size() == 1);
    env.erase("STRATA_LOWRANK");
    env.erase("DS4_LAYER_LEARN");
    env.erase("STRATA_DS4_DISK_SKIP_W");
    env.erase("DS4_STANDIN_LEARN");
    env.erase("DS4_STANDIN_BALANCE");
    env.erase("DS4_SUBFIT");
    env.erase("DS4_SWAP_SECOND_PASS");
    env.erase("DS4_MASK");
    env.erase("DS4_MASK_RESIDENT");
    EXPECT(b::refused_env(get).size() == 1);
    env["DS4_MASK"] = "0.25";
    EXPECT(b::refused_env(get).size() == 1);
    env.erase("DS4_MASK");
    // the prompt stand-ins use the engine's own setting (not the slot's), and prompts are read one at a time: not refused
    env["STRATA_PREFILL_STANDIN"] = "1";
    EXPECT(b::refused_env(get).size() == 1);
    env.erase("STRATA_PREFILL_STANDIN");
    // the prompt chunk learner: its own key under --batch (the reads are one at a time): not refused
    env["DS4_CHUNK_LEARN"] = "1";
    EXPECT(b::refused_env(get).size() == 1);
    env.erase("DS4_CHUNK_LEARN");

    int s = -1;
    long long n = 0;
    std::string rest;
    EXPECT(b::parse_bgen("BGEN 1 20 temperature=0.0 1,2,3", s, n, rest) && s == 1 && n == 20 && rest == " temperature=0.0 1,2,3");
    EXPECT(!b::parse_bgen("BGEN 2 20 1,2", s, n, rest));
    EXPECT(!b::parse_bgen("BGEN 0 0 1,2", s, n, rest));
    EXPECT(!b::parse_bgen("BGEN 0 5", s, n, rest));
    EXPECT(!b::parse_bgen("BGENI 0 5 f 1", s, n, rest));
    EXPECT(b::parse_bstop("BSTOP 0") == 0);
    EXPECT(b::parse_bstop("BSTOP 1") == 1);
    EXPECT(b::parse_bstop("BSTOP 2") == -1);
    EXPECT(b::parse_bstop("BSTOP x") == -1);

    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "ds4-batch-test";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string base = (dir / "p.bin").string();
    std::ofstream(base) << "one";
    const std::string own = b::own_profile(base);
    EXPECT(own == base + ".batch2" && fs::file_size(own) == 3 && !fs::exists(own + ".slots"));
    std::ofstream(own) << "batch run";
    EXPECT(b::own_profile(base) == own && fs::file_size(own) == 9 && fs::file_size(base) == 3);
    fs::remove_all(dir);

    std::printf(fails ? "batch_test: %d failures\n" : "batch_test: ok\n", fails);
    return fails != 0;
}
