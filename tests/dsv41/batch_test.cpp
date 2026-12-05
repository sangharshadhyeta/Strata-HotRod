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
    // rollback is still refused (its brake is engine-wide)
    env["DS4_ROLLBACK"] = "1";
    EXPECT(b::refused_env(get).size() == 1);
    env["STRATA_ROLLBACK"] = "1";
    EXPECT(b::refused_env(get).size() == 2);
    env["DS4_ROLLBACK"] = "0";
    env["STRATA_ROLLBACK"] = "0";
    EXPECT(b::refused_env(get).empty());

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
