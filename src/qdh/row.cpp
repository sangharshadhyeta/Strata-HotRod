// src/qdh/row.cpp - QDH phase 2, step 5: the spec loader, the .npy map loader, the donor expert reader and the row's CPU compute.
// See include/strata/qdh/row.hpp for the arithmetic and docs/qdh-proposals/engine_m1_notes.md for the hook points.
//
// Used by the prompt hook (prefill.cpp, STRATA_QDH_ROW).  It needs strata_kernels_cpu's native_expert.cpp (native_fmt,
// native_expert_forward) at link time.  Parsing is by reading fields and characters (istringstream, find of a separator),
// not by pattern matching.  It never calls expert_layout_load (the host's process-wide layout).

#include "strata/qdh/row.hpp"

#include "ggml.h"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/expert_cache.hpp"
#include "strata/core/family_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <string>
#include <vector>

namespace strata::qdh {
namespace {

using strata::kernels::cpu::NativeFmt;
using strata::kernels::cpu::native_expert_forward;
using strata::kernels::cpu::native_fmt;

std::string trim(const std::string& s) {
    const char* ws = " \t\r\n";
    const size_t a = s.find_first_not_of(ws);
    if (a == std::string::npos) return std::string();
    const size_t b = s.find_last_not_of(ws);
    return s.substr(a, b - a + 1);
}

std::string dir_of(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    if (cut == std::string::npos) return ".";
    if (cut == 0) return path.substr(0, 1);
    return path.substr(0, cut);
}

bool is_absolute(const std::string& p) {
    return !p.empty() && (p[0] == '/' || p[0] == '\\' || (p.size() > 1 && p[1] == ':'));
}

// A spec path that is not absolute is taken from the spec's own directory.
std::string resolve(const std::string& dir, const std::string& p) {
    if (p.empty() || is_absolute(p)) return p;
    return dir + "/" + p;
}

bool parse_int(const std::string& v, int64_t& out) {
    if (v.empty()) return false;
    char* end = nullptr;
    const long long x = std::strtoll(v.c_str(), &end, 10);
    if (end == nullptr || *end != '\0') return false;
    out = static_cast<int64_t>(x);
    return true;
}

bool parse_float(const std::string& v, float& out) {
    if (v.empty()) return false;
    char* end = nullptr;
    const double x = std::strtod(v.c_str(), &end);
    if (end == nullptr || *end != '\0' || !std::isfinite(x)) return false;
    out = static_cast<float>(x);
    return true;
}

// The one expert's line of native_experts.txt: its formats, its blob size, and per role (gate, up, down) the GGUF offset of
// expert 0 and the shard that holds the role's tensor.
struct PackLine {
    int64_t n_expert_hdr = 0;        ///< the header's "(n_expert N)" (0: the header does not say)
    int64_t gu_type = -1, d_type = -1;
    uint64_t blob = 0;
    uint64_t off[3] = {0, 0, 0};
    std::string shard[3];
};

// The pack's header ("# strata native experts vN: ... (n_expert N)"): the version must be one the engine's own reader takes
// (expert_layout.cpp: v5 is another engine's Hadamard-folded pack, above kExpertLayoutVersion a newer packer), a latent pack
// (expert_embd in the header) is refused, and the expert count must be the spec's.
bool check_pack_header(const std::string& line, int64_t& n_expert_hdr, std::string& err) {
    static const char tag[] = "# strata native experts v";
    if (line.compare(0, sizeof tag - 1, tag) == 0) {
        const int version = std::atoi(line.c_str() + sizeof tag - 1);
        if (version == 5 || version > 7) {
            err = "qdh row: native_experts.txt is v" + std::to_string(version) + "; this reader takes v1-v4 and v6-v7 of the plain pack";
            return false;
        }
        if (version == 6 || version == 7 || line.find("expert_embd ") != std::string::npos) {
            err = "qdh row: native_experts.txt is a latent pack (expert_embd in its header); the row reads a full-width pack only";
            return false;
        }
    }
    const size_t at = line.find("(n_expert ");
    if (at != std::string::npos) n_expert_hdr = (int64_t) std::atoll(line.c_str() + at + 10);   // checked against the GGUF by open()
    return true;
}

// The layer's line, read as expert_layout_load reads it (src/kernels/cpu/expert_layout.cpp), line for line, without that function
// (it fills the process-wide layout).  A line is "layer gu_type d_type offset blob [gate_off up_off down_off [shard]]", where the shard
// column is one name, or "gate,up,down" when a shard boundary falls inside the layer.  An absent column or an empty field means the
// --native shard: here, the spec's donor_native (the GGUF the pack's offsets were taken from).  The three GGUF offsets are required:
// the row reads its experts from them (a line without them is a v1 pack, which has no such offsets to read).
bool read_pack_line(const std::string& txt, int64_t layer, const std::string& native, PackLine& L, std::string& err) {
    std::ifstream in(txt);
    if (!in) {
        err = "qdh row: cannot open " + txt;
        return false;
    }
    bool found = false;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line[line.size() - 1] == '\r') line.pop_back();
        if (!line.empty() && line[0] == '#') {
            if (!check_pack_header(line, L.n_expert_hdr, err)) return false;
            continue;
        }
        if (line.empty()) continue;
        std::istringstream ss(line);
        long long l = -1, gt = -1, dt = -1;
        unsigned long long off = 0, blob = 0, go = 0, uo = 0, dox = 0;
        if (!(ss >> l >> gt >> dt >> off >> blob) || l < 0) {
            err = "qdh row: malformed native_experts.txt line: " + line;
            return false;
        }
        if (l != layer) continue;
        if (found) {
            err = "qdh row: native_experts.txt names layer " + std::to_string(layer) + " twice";
            return false;
        }
        if (!(ss >> go >> uo >> dox)) {
            err = "qdh row: layer " + std::to_string(layer) + " line has no gate/up/down GGUF offsets (a v1 pack; the row needs them)";
            return false;
        }
        std::string file;
        ss >> file;   // the shard column: absent (older packs) leaves it empty, which is the --native shard
        std::string extra;
        if (ss >> extra) {
            err = "qdh row: layer " + std::to_string(layer) + " line has more columns than this reader knows";
            return false;
        }
        std::vector<std::string> parts;
        for (size_t from = 0;;) {
            const size_t comma = file.find(',', from);
            parts.push_back(file.substr(from, comma == std::string::npos ? std::string::npos : comma - from));
            if (comma == std::string::npos) break;
            from = comma + 1;
        }
        if (parts.size() == 1) parts.assign(3, parts[0]);
        if (parts.size() != 3) {
            err = "qdh row: layer " + std::to_string(layer) + ": the shard column is one name or gate,up,down";
            return false;
        }
        for (std::string& p : parts) {
            if (p.empty()) p = native;   // the engine's rule: an empty field is the --native shard
            if (p.empty()) {
                err = "qdh row: layer " + std::to_string(layer) + " names no shard and the spec has no donor_native (the GGUF "
                      "the pack's offsets are in)";
                return false;
            }
        }
        L.gu_type = gt;
        L.d_type = dt;
        L.blob = blob;
        L.off[0] = go;
        L.off[1] = uo;
        L.off[2] = dox;
        for (int r = 0; r < 3; ++r) L.shard[r] = parts[(size_t) r];
        found = true;
    }
    if (!found) {
        err = "qdh row: native_experts.txt has no line for layer " + std::to_string(layer);
        return false;
    }
    return true;
}

// The donor's profile, in either form the packs carry: Strata's STRP ranked list, or the DS engine's own raw count
// matrix (the ds1214 pack's expert-profile.bin: uint32[n_layers][n_expert] pick counts, no header, the format the DS
// engine saves and reads).  The raw counts are ranked here, most picked first per layer (ties by expert id), so the
// row's donor_resident takes the same first M experts the DS engine keeps resident.
bool read_donor_profile(const std::string& path, int64_t n_layers, int64_t n_expert,
                        std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t& slots, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "qdh row: cannot open the donor profile " + path;
        return false;
    }
    char magic[4] = {0, 0, 0, 0};
    const size_t got = std::fread(magic, 1, 4, f);
    std::fclose(f);
    if (got == 4 && std::memcmp(magic, "STRP", 4) == 0)
        return core::read_expert_profile(path, n_layers, n_expert, ranked, slots, err);
    std::ifstream in(path, std::ios::binary);
    std::vector<uint32_t> cnt((size_t) n_layers * (size_t) n_expert, 0);
    in.read(reinterpret_cast<char*>(cnt.data()), (std::streamsize) cnt.size() * 4);
    if (in.gcount() != (std::streamsize) cnt.size() * 4) {
        err = "qdh row: the donor profile " + path + " is neither an STRP list nor " +
              std::to_string((size_t) n_layers * n_expert * 4) + " bytes of uint32 counts";
        return false;
    }
    std::vector<int64_t> order((size_t) n_expert);
    for (int64_t l = 0; l < n_layers; ++l) {
        for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = e;
        std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) {
            return cnt[(size_t) l * n_expert + (size_t) a] > cnt[(size_t) l * n_expert + (size_t) b];
        });
        for (int64_t e : order) ranked.push_back({(int32_t) l, (int32_t) e});
    }
    slots = n_expert;
    return true;
}

// One expert's blob [gate | up | down] (fmt.bytes long) dequantised with ggml's to_float: gate and up [F][Q], down [Q][F] (fp32).
bool dequant_blob(const NativeFmt& fmt, const uint8_t* b, int64_t Q, int64_t F, std::vector<float>& gate, std::vector<float>& up,
                  std::vector<float>& down) {
    const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) fmt.gu_type);
    const ggml_type_traits* td = ggml_get_type_traits((ggml_type) fmt.d_type);
    if (tg == nullptr || td == nullptr || tg->to_float == nullptr || td->to_float == nullptr) return false;
    gate.assign((size_t) (F * Q), 0.0f);
    up.assign((size_t) (F * Q), 0.0f);
    down.assign((size_t) (Q * F), 0.0f);
    for (int64_t r = 0; r < F; ++r) {
        tg->to_float(b + (size_t) r * fmt.gu_row, gate.data() + r * Q, Q);
        tg->to_float(b + fmt.up_off + (size_t) r * fmt.gu_row, up.data() + r * Q, Q);
    }
    for (int64_t r = 0; r < Q; ++r) td->to_float(b + fmt.down_off + (size_t) r * fmt.d_row, down.data() + r * F, F);
    return true;
}

// Reads n bytes at `at` of `path` into dst.  Reads only what is asked for.
bool read_at(const std::string& path, uint64_t at, uint8_t* dst, size_t n, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "qdh row: cannot open shard " + path;
        return false;
    }
    in.seekg(static_cast<std::streamoff>(at));
    in.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (in.gcount() != static_cast<std::streamsize>(n)) {
        err = "qdh row: short read of " + std::to_string(n) + " bytes at " + std::to_string(at) + " in " + path;
        return false;
    }
    return true;
}

}  // namespace

namespace {

// The keys a spec may hold: the v2 keys, and the v3 pool keys (pick, topk, scale, min_prob, pool_ram_mib).
bool known_key(const std::string& key) {
    static const char* const kKeys[] = {"host_layer", "donor_layer", "weight", "donor_pack", "fwd_in_mean", "fwd_out_mean", "bwd_in_mean",
                                        "bwd_out_mean", "donor_expert", "donor_top_n", "donor_renorm", "donor_experts", "donor_resident",
                                        "donor_profile", "donor_n_embd", "donor_n_ff", "donor_n_expert", "donor_shard_dir", "donor_native",
                                        "dump_rows", "fwd_W", "fwd_U", "fwd_V", "fwd_rank", "bwd_W", "bwd_U", "bwd_V", "bwd_rank",
                                        "pick", "topk", "scale", "min_prob", "pool_ram_mib", "gate", "loop_pass", "replace", "share_conf", "min_donor", "shuffle_lag", "standin", "standin_floor", "standin_edge", "standin_budget", "standin_wmax",
                                        "fwd_ple_W", "fwd_ple_mean", "fwd_eng_W", "eng_lookup", "eng_pack", "eng_layer", "map_score", "supp_W", "supp_in_mean", "supp_out_mean", "supp_pca_mu", "supp_pca_V", "donor_state_dir",
                                        "attn_dir", "ple_file"};
    for (const char* k : kKeys)
        if (key == k) return true;
    return false;
}

// The gate key's value: `<signal> [on T] [off T] [ema A] [dwell W] [warm N]` (words in any order after the signal, each option once).
// Numbers are read as doubles (strtod), so the Python reference reads the same values.  Defaults: demand_gate.hpp.
bool parse_gate(const std::string& v, DemandGateParams& g, std::string& err) {
    std::istringstream ss(v);
    std::string sig;
    ss >> sig;
    if (sig == "entropy") {
        g.signal = 1;
    } else {
        err = "qdh row: gate takes the signal 'entropy' (the router margin signal is not built in this tree): '" + v + "'";
        return false;
    }
    auto num = [&](const std::string& t, double& out) {
        char* end = nullptr;
        const double d = std::strtod(t.c_str(), &end);
        if (t.empty() || end == nullptr || *end != '\0' || !std::isfinite(d)) return false;
        out = d;
        return true;
    };
    std::vector<std::string> words;
    for (std::string w; ss >> w;) words.push_back(w);
    std::set<std::string> seen;
    for (size_t i = 0; i < words.size(); i += 2) {
        const std::string& k = words[i];
        if (i + 1 >= words.size()) {
            err = "qdh row: gate option '" + k + "' has no value";
            return false;
        }
        const std::string& t = words[i + 1];
        if (!seen.insert(k).second) {
            err = "qdh row: gate option '" + k + "' given twice";
            return false;
        }
        bool ok = true;
        if (k == "on") ok = num(t, g.t_on);
        else if (k == "off") ok = num(t, g.t_off);
        else if (k == "ema") ok = num(t, g.ema);
        else if (k == "dwell") ok = parse_int(t, g.dwell);
        else if (k == "warm") ok = parse_int(t, g.warm);
        else {
            err = "qdh row: unknown gate option '" + k + "' (on, off, ema, dwell, warm)";
            return false;
        }
        if (!ok) {
            err = "qdh row: gate option '" + k + "' is not a number: " + t;
            return false;
        }
    }
    if (!(g.ema > 0.0 && g.ema <= 1.0)) {
        err = "qdh row: gate ema must be in (0, 1]";
        return false;
    }
    if (g.dwell < 0 || g.warm < 0) {
        err = "qdh row: gate dwell and warm are whole numbers >= 0";
        return false;
    }
    if (!(g.t_off < g.t_on)) {
        err = "qdh row: gate off must be below on (hysteresis); give both";
        return false;
    }
    return true;
}

// One row's keys (kv, read and checked for unknown and repeated keys) into s.  The v2 rules and messages are unchanged; `pick router`
// (pool mode) takes topk / scale / min_prob / pool_ram_mib instead of the v2 router keys.
bool parse_row(const std::map<std::string, std::string>& kv, const std::string& dir, RowSpec& s, std::string& err) {
    static const char* const kRequired[] = {"host_layer", "donor_layer", "weight", "donor_pack", "fwd_in_mean", "fwd_out_mean",
                                            "bwd_in_mean", "bwd_out_mean"};
    for (const char* k : kRequired) {
        if (kv.count(k) == 0) {
            err = std::string("qdh row: spec has no '") + k + "'";
            return false;
        }
    }
    if (kv.count("pick") != 0 && kv.at("pick") != "fixed" && kv.at("pick") != "router") {
        err = "qdh row: pick is fixed or router: " + kv.at("pick");
        return false;
    }
    const bool pool = kv.count("pick") != 0 && kv.at("pick") == "router";
    static const char* const kPoolKeys[] = {"topk", "scale", "min_prob", "pool_ram_mib"};
    static const char* const kV2RouterKeys[] = {"donor_expert", "donor_top_n", "donor_renorm", "donor_experts", "donor_resident",
                                                "donor_profile"};
    if (pool) {
        for (const char* k : kV2RouterKeys) {
            if (kv.count(k) != 0) {
                err = std::string("qdh row: pick router takes topk and scale, not the v2 key '") + k + "'";
                return false;
            }
        }
    } else {
        for (const char* k : kPoolKeys) {
            if (kv.count(k) != 0) {
                err = std::string("qdh row: '") + k + "' is a pool key; give pick router";
                return false;
            }
        }
    }
    const bool router = !pool && kv.count("donor_top_n") != 0;
    if (router) {
        const bool has_list = kv.count("donor_experts") != 0, has_res = kv.count("donor_resident") != 0 || kv.count("donor_profile") != 0;
        if (kv.count("donor_expert") != 0) {
            err = "qdh row: donor_expert (fixed mode) and donor_top_n (router mode) are two modes; give one";
            return false;
        }
        if (has_list == has_res || (has_res && (kv.count("donor_resident") == 0 || kv.count("donor_profile") == 0))) {
            err = "qdh row: router mode needs donor_experts (a list) or donor_resident M with donor_profile (not both, not one half)";
            return false;
        }
    } else if (!pool) {
        if (kv.count("donor_expert") == 0) {
            err = "qdh row: spec has no 'donor_expert' (fixed mode) and no 'donor_top_n' (router mode)";
            return false;
        }
        for (const char* k : {"donor_renorm", "donor_experts", "donor_resident", "donor_profile"})
            if (kv.count(k) != 0) {
                err = std::string("qdh row: '") + k + "' is a router-mode key; give donor_top_n too";
                return false;
            }
    }
    RowSpec r;
    auto as_int = [&](const char* k, int64_t& out) {
        if (kv.count(k) == 0) return true;
        if (!parse_int(kv.at(k), out)) {
            err = std::string("qdh row: '") + k + "' is not a whole number: " + kv.at(k);
            return false;
        }
        return true;
    };
    if (!as_int("host_layer", r.host_layer) || !as_int("donor_layer", r.donor_layer) || !as_int("donor_expert", r.donor_expert) ||
        !as_int("donor_top_n", r.donor_top_n) || !as_int("donor_resident", r.donor_resident) ||
        !as_int("donor_n_embd", r.donor_n_embd_req) || !as_int("donor_n_ff", r.donor_n_ff_req) ||
        !as_int("donor_n_expert", r.donor_n_expert_req) || !as_int("dump_rows", r.dump_rows) ||
        !as_int("loop_pass", r.loop_pass) || !as_int("replace", r.replace) || !as_int("share_conf", r.share_conf) ||
        !as_int("min_donor", r.min_donor) || !as_int("shuffle_lag", r.shuffle_lag) ||
        !as_int("standin", r.standin) || !as_int("standin_floor", r.standin_floor))
        return false;
    for (auto [k, out] : {std::pair<const char*, double*>{"standin_edge", &r.standin_edge}, {"standin_budget", &r.standin_budget},
                          {"standin_wmax", &r.standin_wmax}}) {
        if (kv.count(k) == 0) continue;
        char* end = nullptr;
        *out = std::strtod(kv.at(k).c_str(), &end);
        if (end == kv.at(k).c_str() || *end != '\0' || !(*out >= 0.0)) {
            err = std::string("qdh row: '") + k + "' is not a number at or above 0: " + kv.at(k);
            return false;
        }
    }
    // the settings page's "Donor RAM store": the donor tier's budget for every pool row, over the spec's (the host is not tiered by it)
    if (const char* e = std::getenv("STRATA_QDH_POOL_RAM_MIB"); e != nullptr && std::atoll(e) > 0 && pool) r.pool_ram_mib = std::atoll(e);
    // the settings page's switch (off when unset): donor stand-ins on a pool row whose spec does not set them
    if (const char* e = std::getenv("STRATA_QDH_STANDIN"); e != nullptr && *e != '\0' && pool) r.standin = std::atoi(e) != 0 ? 1 : 0;
    if ((r.standin != 0 && r.standin != 1) || (r.standin == 1 && !pool) || r.standin_floor < 0) {
        err = "qdh row: standin is 0 or 1 and needs a pool row; standin_floor is 0 or more";
        return false;
    }
    if ((r.loop_pass != 0 && r.loop_pass != 1) || (r.replace != 0 && r.replace != 1)) {
        err = "qdh row: loop_pass and replace are 0 or 1";
        return false;
    }
    if ((r.share_conf != 0 && r.share_conf != 1) || (r.share_conf == 1 && !pool)) {
        err = "qdh row: share_conf is 0 or 1 and needs a pool row";
        return false;
    }
    if (r.min_donor < 0 || (r.min_donor > 0 && r.share_conf != 1) || r.shuffle_lag < 0 || r.shuffle_lag > 4096 || (r.shuffle_lag > 0 && !pool)) {
        err = "qdh row: min_donor is 0 or more and needs share_conf 1; shuffle_lag is 0..4096 and needs a pool row";
        return false;
    }
    if (r.dump_rows < 1) {
        err = "qdh row: dump_rows must be at least 1";
        return false;
    }
    if (pool) {   // v3 pool keys: topk is the picks (donor_top_n in the engine), pool_ram_mib the RAM tier, scale the weights
        r.pool = true;
        r.donor_top_n = 1;
        if (!as_int("topk", r.donor_top_n)) return false;
        if (r.donor_top_n < 1) {
            err = "qdh row: topk must be at least 1";
            return false;
        }
        if (!as_int("pool_ram_mib", r.pool_ram_mib)) return false;
        if (r.pool_ram_mib < 1) {
            err = "qdh row: pool_ram_mib must be at least 1";
            return false;
        }
        if (kv.count("min_prob") != 0 && (!parse_float(kv.at("min_prob"), r.min_prob) || r.min_prob < 0.0f || r.min_prob > 1.0f)) {
            err = "qdh row: min_prob must be a number in [0, 1]: " + kv.at("min_prob");
            return false;
        }
        if (kv.count("scale") != 0) {
            if (kv.at("scale") != "router" && kv.at("scale") != "renorm") {
                err = "qdh row: scale takes router (softmax weights) or renorm (softmax over the picks' sum): " + kv.at("scale");
                return false;
            }
            r.donor_renorm = kv.at("scale") == "renorm" ? 1 : 0;
        } else {
            r.donor_renorm = 2;   // unit weights
        }
    }
    if (r.host_layer < 0 || r.donor_layer < 0 || (r.donor_top_n == 0 && r.donor_expert < 0) || r.donor_top_n < 0 || r.donor_resident < 0 ||
        r.donor_n_embd_req < 0 || r.donor_n_ff_req < 0 || r.donor_n_expert_req < 0) {
        err = "qdh row: a layer, an expert, a count or an optional check is negative";
        return false;
    }
    if (router) {
        if (r.donor_top_n < 1) {
            err = "qdh row: donor_top_n must be at least 1";
            return false;
        }
        if (kv.count("donor_renorm") != 0 && !(kv.at("donor_renorm") == "0" || kv.at("donor_renorm") == "1")) {
            err = "qdh row: donor_renorm is 0 or 1: " + kv.at("donor_renorm");
            return false;
        }
        r.donor_renorm = kv.count("donor_renorm") != 0 ? (kv.at("donor_renorm") == "1" ? 1 : 0) : 0;
        if (kv.count("donor_experts") != 0) {
            std::string list = kv.at("donor_experts");
            for (char& c : list)
                if (c == ',') c = ' ';   // a separator, not a pattern: the list is read as whole numbers
            std::istringstream ls(list);
            std::string tok;
            while (ls >> tok) {
                int64_t e = -1;
                if (!parse_int(tok, e) || e < 0) {
                    err = "qdh row: donor_experts holds a non-number or a negative one: " + tok;
                    return false;
                }
                r.donor_experts.push_back(e);
            }
            if (r.donor_experts.empty()) {
                err = "qdh row: donor_experts is empty";
                return false;
            }
        } else {
            if (r.donor_resident < 1 || kv.count("donor_profile") == 0) {
                err = "qdh row: donor_resident needs M >= 1 and donor_profile";
                return false;
            }
            r.donor_profile = resolve(dir, kv.at("donor_profile"));
        }
    }
    if (kv.count("map_score") != 0 && (!parse_float(kv.at("map_score"), r.map_score) || r.map_score < 0.0f || r.map_score > 1.0f)) {
        err = "qdh row: 'map_score' must be a number in [0, 1]: " + kv.at("map_score");
        return false;
    }
    if (!parse_float(kv.at("weight"), r.weight) || r.weight < 0.0f || r.weight > 1.0f) {
        err = "qdh row: 'weight' must be a number in [0, 1]: " + kv.at("weight");
        return false;
    }
    r.donor_pack = resolve(dir, kv.at("donor_pack"));
    r.donor_shard_dir = kv.count("donor_shard_dir") != 0 ? resolve(dir, kv.at("donor_shard_dir")) : std::string();
    r.donor_native = kv.count("donor_native") != 0 ? kv.at("donor_native") : std::string();   // a name beside the shard dir, as the pack names shards
    r.supp_W = kv.count("supp_W") != 0 ? resolve(dir, kv.at("supp_W")) : std::string();
    r.supp_in_mean = kv.count("supp_in_mean") != 0 ? resolve(dir, kv.at("supp_in_mean")) : std::string();
    r.supp_out_mean = kv.count("supp_out_mean") != 0 ? resolve(dir, kv.at("supp_out_mean")) : std::string();
    r.supp_pca_mu = kv.count("supp_pca_mu") != 0 ? resolve(dir, kv.at("supp_pca_mu")) : std::string();
    r.supp_pca_V = kv.count("supp_pca_V") != 0 ? resolve(dir, kv.at("supp_pca_V")) : std::string();
    r.donor_state_dir = kv.count("donor_state_dir") != 0 ? resolve(dir, kv.at("donor_state_dir")) : std::string();
    r.fwd_ple_W = kv.count("fwd_ple_W") != 0 ? resolve(dir, kv.at("fwd_ple_W")) : std::string();
    r.fwd_ple_mean = kv.count("fwd_ple_mean") != 0 ? resolve(dir, kv.at("fwd_ple_mean")) : std::string();
    r.attn_dir = kv.count("attn_dir") != 0 ? resolve(dir, kv.at("attn_dir")) : std::string();
    r.ple_file = kv.count("ple_file") != 0 ? resolve(dir, kv.at("ple_file")) : std::string();
    if (r.fwd_ple_W.empty() != r.fwd_ple_mean.empty()) {
        err = "qdh row: fwd_ple_W and fwd_ple_mean come as a pair";
        return false;
    }
    if (!r.attn_dir.empty() && r.ple_file.empty()) {
        err = "qdh row: a single-pass row (attn_dir) needs ple_file (the per-position table values)";
        return false;
    }
    if (kv.count("supp_W") != 0)
        for (const char* k : {"supp_in_mean", "supp_out_mean", "supp_pca_mu", "supp_pca_V", "donor_state_dir"})
            if (kv.count(k) == 0) {
                err = std::string("qdh row: supp_W needs ") + k;
                return false;
            }
    auto path_of = [&](const char* k) { return kv.count(k) != 0 ? resolve(dir, kv.at(k)) : std::string(); };
    r.fwd_W = path_of("fwd_W");
    r.fwd_U = path_of("fwd_U");
    r.fwd_V = path_of("fwd_V");
    r.fwd_in_mean = path_of("fwd_in_mean");
    r.fwd_out_mean = path_of("fwd_out_mean");
    r.fwd_ple_W = path_of("fwd_ple_W");
    r.fwd_ple_mean = path_of("fwd_ple_mean");
    r.fwd_eng_W = path_of("fwd_eng_W");
    r.eng_lookup = path_of("eng_lookup");
    r.eng_pack = path_of("eng_pack");
    int64_t eg = r.eng_layer;
    if (!as_int("eng_layer", eg)) return false;
    r.eng_layer = (int) eg;
    if (!r.fwd_eng_W.empty() && (r.eng_lookup.empty() || r.eng_pack.empty() || kv.count("fwd_W") == 0 || kv.count("supp_W") != 0)) {
        err = "qdh row: fwd_eng_W needs eng_lookup, eng_pack, a dense fwd_W and no supp_W";
        return false;
    }
    if (r.fwd_ple_W.empty() != r.fwd_ple_mean.empty() || (!r.fwd_ple_W.empty() && (kv.count("fwd_W") == 0 || kv.count("supp_W") != 0))) {
        err = "qdh row: fwd_ple_W and fwd_ple_mean come together, with a dense fwd_W and no supp_W";
        return false;
    }
    r.bwd_W = path_of("bwd_W");
    r.bwd_U = path_of("bwd_U");
    r.bwd_V = path_of("bwd_V");
    r.bwd_in_mean = path_of("bwd_in_mean");
    r.bwd_out_mean = path_of("bwd_out_mean");
    if (!as_int("fwd_rank", r.fwd_rank) || !as_int("bwd_rank", r.bwd_rank)) return false;
    // each map is dense (W) or low rank (U, V and its rank), never both
    auto map_form = [&](const char* w, const char* u, const char* v, const char* rk, bool& ok) {
        const bool dense = kv.count(w) != 0;
        const int lr = (kv.count(u) != 0) + (kv.count(v) != 0) + (kv.count(rk) != 0);
        ok = (dense && lr == 0) || (!dense && lr == 3);
        return ok && !dense;   // true: low rank
    };
    bool fok = false, bok = false;
    const bool flr = map_form("fwd_W", "fwd_U", "fwd_V", "fwd_rank", fok);
    const bool blr = map_form("bwd_W", "bwd_U", "bwd_V", "bwd_rank", bok);
    if (!fok || !bok) {
        err = "qdh row: each map is fwd_W (dense) or fwd_U + fwd_V + fwd_rank (low rank), and bwd_W or bwd_U + bwd_V + bwd_rank";
        return false;
    }
    if ((flr && r.fwd_rank < 1) || (blr && r.bwd_rank < 1) || (!flr && r.fwd_rank != 0) || (!blr && r.bwd_rank != 0)) {
        err = "qdh row: a low-rank map's rank must be at least 1";
        return false;
    }
    if (kv.count("gate") != 0 && !parse_gate(kv.at("gate"), r.gate, err)) return false;
    s = r;
    return true;
}

}  // namespace

// The spec file as its rows.  Lines are read as before (`key value`, `#` comments, blank lines skipped); a line `row` starts the next row.
bool load_spec_rows(const std::string& path, std::vector<RowSpec>& rows, std::string& err) {
    rows.clear();
    std::ifstream in(path);
    if (!in) {
        err = "qdh row: cannot open spec " + path;
        return false;
    }
    const std::string dir = dir_of(path);
    std::vector<std::map<std::string, std::string>> blocks(1);
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        if (t == "row") {
            blocks.emplace_back();
            continue;
        }
        std::istringstream ss(t);
        std::string key;
        ss >> key;
        std::string value;
        std::getline(ss, value);
        value = trim(value);
        if (!known_key(key)) {
            err = "qdh row: unknown spec key '" + key + "'";
            return false;
        }
        std::map<std::string, std::string>& kv = blocks.back();
        if (kv.count(key) != 0) {
            err = "qdh row: spec key '" + key + "' given twice";
            return false;
        }
        if (value.empty()) {
            err = "qdh row: spec key '" + key + "' has no value";
            return false;
        }
        kv[key] = value;
    }
    for (const auto& kv : blocks) {
        RowSpec r;
        if (!parse_row(kv, dir, r, err)) return false;
        rows.push_back(r);
    }
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (rows[i].host_layer == rows[j].host_layer) {
                err = "qdh row: rows " + std::to_string(j) + " and " + std::to_string(i) + " are both on host layer " +
                      std::to_string(rows[i].host_layer) + "; one row per host layer";
                return false;
            }
    return true;
}

// The prompt path's reader: one row, and not a pool row (the donor pool is decode only).
bool load_spec(const std::string& path, RowSpec& s, std::string& err) {
    std::vector<RowSpec> rows;
    if (!load_spec_rows(path, rows, err)) return false;
    if (rows.size() != 1) {
        err = "qdh row: the spec holds " + std::to_string(rows.size()) + " rows; the prompt path takes one";
        return false;
    }
    if (rows[0].pool) {
        err = "qdh row: pick router (the donor pool) is decode only; the prompt path takes a fixed or router row";
        return false;
    }
    s = rows[0];
    return true;
}

bool load_npy_f32(const std::string& path, int64_t n_elems, std::vector<float>& out, std::string& err) {
    if (n_elems <= 0) {
        err = "qdh row: a map of no elements: " + path;
        return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "qdh row: cannot open " + path;
        return false;
    }
    unsigned char pre[12] = {0};
    in.read(reinterpret_cast<char*>(pre), 10);
    static const unsigned char kMagic[6] = {0x93, 'N', 'U', 'M', 'P', 'Y'};
    if (in.gcount() != 10 || std::memcmp(pre, kMagic, 6) != 0) {
        err = "qdh row: not a .npy file: " + path;
        return false;
    }
    // format 1.0: a 2-byte header length; 2.0 and 3.0: a 4-byte one.  The header itself is skipped, not read.
    uint64_t hlen = 0;
    uint64_t data_at = 0;
    if (pre[6] == 1) {
        hlen = (uint64_t) pre[8] | ((uint64_t) pre[9] << 8);
        data_at = 10 + hlen;
    } else if (pre[6] == 2 || pre[6] == 3) {
        in.read(reinterpret_cast<char*>(pre + 10), 2);
        if (in.gcount() != 2) {
            err = "qdh row: short .npy header: " + path;
            return false;
        }
        hlen = (uint64_t) pre[8] | ((uint64_t) pre[9] << 8) | ((uint64_t) pre[10] << 16) | ((uint64_t) pre[11] << 24);
        data_at = 12 + hlen;
    } else {
        err = "qdh row: unknown .npy version in " + path;
        return false;
    }
    in.seekg(0, std::ios::end);
    const uint64_t size = (uint64_t) in.tellg();
    const uint64_t want = (uint64_t) n_elems * 4u;
    if (size != data_at + want) {
        // a float64 file, or another shape, is refused here by its byte count
        err = "qdh row: " + path + " holds " + std::to_string(size) + " bytes; " + std::to_string(n_elems) +
              " float32 values need " + std::to_string(data_at + want) + " (shape or dtype differs)";
        return false;
    }
    in.seekg(static_cast<std::streamoff>(data_at));
    std::vector<unsigned char> buf((size_t) want);
    in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(want));
    if ((uint64_t) in.gcount() != want) {
        err = "qdh row: short read of " + path;
        return false;
    }
    out.assign((size_t) n_elems, 0.0f);
    for (int64_t i = 0; i < n_elems; ++i) {   // little-endian float32, whatever the host's byte order
        const unsigned char* b = buf.data() + 4 * i;
        const uint32_t u = (uint32_t) b[0] | ((uint32_t) b[1] << 8) | ((uint32_t) b[2] << 16) | ((uint32_t) b[3] << 24);
        std::memcpy(&out[(size_t) i], &u, 4);
    }
    return true;
}

bool QdhRow::open(const RowSpec& s, int64_t host_n_embd, std::string& err) {
    if (host_n_embd <= 0 || s.host_layer < 0 || s.donor_layer < 0 || (s.donor_top_n == 0 && s.donor_expert < 0)) {
        err = "qdh row: the spec's layers or expert are out of range";
        return false;
    }
    if (!std::isfinite(s.weight)) {
        err = "qdh row: weight is not finite";
        return false;
    }
    const int64_t H = host_n_embd;

    // 1. the donor's line in its pack: formats, blob size, and the shard that names its tensors
    const std::string dir = s.donor_shard_dir.empty() ? s.donor_pack : s.donor_shard_dir;
    PackLine L;
    if (!read_pack_line(s.donor_pack + "/native_experts.txt", s.donor_layer, s.donor_native, L, err)) return false;

    // 2. the donor's widths, expert count and layer count from its own GGUF: the engine's geometry reader (family_layout.hpp), so
    //    any family it knows is read the same way.  The shard is the first one the pack's line names for this layer.
    int64_t top_k = 0;
    core::ModelGeometry geo;
    try {
        const strata::GgufModel model = strata::GgufModel::open(resolve(dir, L.shard[0]));
        const strata::MetaValue* arch = model.meta().get("general.architecture");
        if (arch != nullptr && arch->s == "deepseek41") {
            // DeepSeek-V4.1's own keys (llama-style names under deepseek41.*, as the donor GGUF carries them); the row needs
            // the five below.  The donor's router tensor is layers.N.ffn.gate.weight [NE][Q] (step 5 accepts either shape).
            auto num = [&](const char* k) -> int64_t {
                const strata::MetaValue* v = model.meta().get(std::string("deepseek41.") + k);
                return v != nullptr && v->is_num() ? (int64_t) v->u : -1;
            };
            geo = core::ModelGeometry{};
            geo.n_layers = num("block_count");
            geo.n_embd = num("embedding_length");
            geo.n_expert = num("expert_count");
            top_k = geo.n_expert_used = num("expert_used_count");
            geo.n_ff = num("expert_feed_forward_length");
            if (geo.n_layers <= 0 || geo.n_embd <= 0 || geo.n_expert <= 0 || top_k <= 0 || geo.n_ff <= 0) {
                err = "qdh row: the donor's deepseek41 GGUF is missing a width (deepseek41.block_count / embedding_length / "
                      "expert_count / expert_used_count / expert_feed_forward_length)";
                return false;
            }
        } else if (!core::geometry_from_gguf(model.meta(), geo, top_k, err)) {
            err = "qdh row: the donor's GGUF geometry: " + err;
            return false;
        }
    } catch (const std::exception& e) {
        err = std::string("qdh row: the donor's GGUF: ") + e.what();
        return false;
    }
    const int64_t Q = geo.n_embd, F = geo.n_ff, NE = geo.n_expert;
    if (s.donor_layer >= geo.n_layers || s.donor_expert >= NE) {
        err = "qdh row: donor layer " + std::to_string(s.donor_layer) + " or expert " + std::to_string(s.donor_expert) +
              " is out of the donor's " + std::to_string(geo.n_layers) + " layers x " + std::to_string(NE) + " experts";
        return false;
    }
    if (L.n_expert_hdr != 0 && L.n_expert_hdr != NE) {
        err = "qdh row: the pack header says " + std::to_string(L.n_expert_hdr) + " experts per layer, the donor's GGUF says " +
              std::to_string(NE);
        return false;
    }
    if ((s.donor_n_embd_req != 0 && s.donor_n_embd_req != Q) || (s.donor_n_ff_req != 0 && s.donor_n_ff_req != F) ||
        (s.donor_n_expert_req != 0 && s.donor_n_expert_req != NE)) {
        err = "qdh row: the spec's donor_n_embd / donor_n_ff / donor_n_expert differ from the donor's GGUF (" + std::to_string(Q) + " / " +
              std::to_string(F) + " / " + std::to_string(NE) + ")";
        return false;
    }

    // 3. the expert's format and its blob size, from the pack line
    NativeFmt fmt;
    if (!native_fmt((int) L.gu_type, (int) L.d_type, Q, F, fmt, err)) return false;
    if (fmt.tail_off != 0) {
        err = "qdh row: an NVFP4 expert (scale tail) is not read by this reader";
        return false;
    }
    if ((uint64_t) fmt.bytes != L.blob) {
        err = "qdh row: layer " + std::to_string(s.donor_layer) + "'s blob is " + std::to_string(L.blob) + " B but n_embd " +
              std::to_string(Q) + " / n_ff " + std::to_string(F) + " make " + std::to_string(fmt.bytes) + " B (the GGUF and the pack disagree)";
        return false;
    }

    // the pack's slices of this layer, kept for read_blob() (pool mode reads its experts on demand): the shard, the offset of expert 0,
    // the bytes per expert of each role and the role's place in the blob [gate | up | down]
    for (int r = 0; r < 3; ++r) {
        pack_shard_[r] = resolve(dir, L.shard[r]);
        pack_off_[r] = L.off[r];
    }
    role_bytes_[0] = role_bytes_[1] = (uint64_t) fmt.up_off;
    role_bytes_[2] = (uint64_t) fmt.bytes - (uint64_t) fmt.down_off;
    role_dst_[0] = 0;
    role_dst_[1] = (uint64_t) fmt.up_off;
    role_dst_[2] = (uint64_t) fmt.down_off;

    // 4. the candidate experts: fixed mode: donor_expert; router mode: donor_experts, or the first donor_resident of the profile for this
    //    layer (STRP rank order).  Each blob [gate | up | down] is read from the pack's three slices; nothing else is read.  Pool mode
    //    reads no candidate here: read_blob() reads the experts the router picks, on demand.
    router_ = s.donor_top_n > 0;
    cand_.clear();
    if (!router_) {
        if (s.donor_expert >= NE) {
            err = "qdh row: donor_expert " + std::to_string(s.donor_expert) + " is out of the donor's " + std::to_string(NE) + " experts";
            return false;
        }
        cand_.push_back(s.donor_expert);
    } else {
        if (s.donor_top_n > top_k) {
            err = "qdh row: donor_top_n " + std::to_string(s.donor_top_n) + " is above the donor's top-k " + std::to_string(top_k);
            return false;
        }
        if (s.pool) {
            // pool mode: no candidate list (the device slots are managed by DecodeRow)
        } else if (!s.donor_profile.empty()) {
            std::vector<std::pair<int32_t, int32_t>> ranked;
            int64_t slots = 0;
            if (!read_donor_profile(s.donor_profile, geo.n_layers, NE, ranked, slots, err)) return false;
            for (const auto& pr : ranked)   // the profile's order is the rank order
                if (pr.first == s.donor_layer && (int64_t) cand_.size() < s.donor_resident) cand_.push_back(pr.second);
            if ((int64_t) cand_.size() != s.donor_resident) {
                err = "qdh row: the profile lists " + std::to_string(cand_.size()) + " experts for donor layer " +
                      std::to_string(s.donor_layer) + ", donor_resident asks for " + std::to_string(s.donor_resident);
                return false;
            }
        } else {
            for (int64_t e : s.donor_experts) {
                if (e >= NE) {
                    err = "qdh row: donor_experts holds " + std::to_string(e) + ", out of the donor's " + std::to_string(NE) + " experts";
                    return false;
                }
                cand_.push_back(e);
            }
        }
    }
    for (size_t i = 0; i < cand_.size(); ++i)
        for (size_t j = 0; j < i; ++j)
            if (cand_[i] == cand_[j]) {
                err = "qdh row: the candidate experts repeat expert " + std::to_string(cand_[i]);
                return false;
            }
    const size_t nc = cand_.size();
    const uint64_t role_bytes[3] = {(uint64_t) fmt.up_off, (uint64_t) fmt.up_off, (uint64_t) fmt.bytes - (uint64_t) fmt.down_off};
    const uint64_t dst_off[3] = {0, (uint64_t) fmt.up_off, (uint64_t) fmt.down_off};
    raw_.assign(nc * (size_t) fmt.bytes + 64, 0);
    const uintptr_t p = reinterpret_cast<uintptr_t>(raw_.data());
    blob_ = raw_.data() + ((64 - (p & 63)) & 63);
    for (size_t c = 0; c < nc; ++c)
        for (int r = 0; r < 3; ++r) {
            const uint64_t at = L.off[r] + (uint64_t) cand_[c] * role_bytes[r];
            if (!read_at(resolve(dir, L.shard[r]), at, blob_ + c * fmt.bytes + dst_off[r], (size_t) role_bytes[r], err)) return false;
        }

    // 5. the router (router mode): its GGUF tensor of this layer, flat [NE][Q] floats (ggml's own to_float, any float type).
    //    Qwen names it blk.N.ffn_gate_inp.weight and declares it (Q, NE); DeepSeek-V4.1 names it layers.N.ffn.gate.weight and
    //    declares it (NE, Q) - both read the same flat [NE][Q] bytes, so the shape check accepts either.
    if (router_) {
        const std::string name = "blk." + std::to_string(s.donor_layer) + ".ffn_gate_inp.weight";
        const ggml_type_traits* tr = nullptr;
        try {
            const strata::GgufModel model = strata::GgufModel::open(resolve(dir, L.shard[0]));   // any shard of the model opens all of them
            size_t sh = 0;
            const strata::TensorInfo* t = model.find(name, &sh);
            std::string use_name = name;
            if (t != nullptr && t->shape.size() == 2 && (int64_t) t->shape[0] == NE && (int64_t) t->shape[1] == Q) {
                // DeepSeek-V4.1's router: layers.N.ffn.gate.weight, [NE][Q]
                use_name = "layers." + std::to_string(s.donor_layer) + ".ffn.gate.weight";
                t = model.find(use_name, &sh);
            }
            if (t == nullptr || t->shape.size() != 2 ||
                !((int64_t) t->shape[0] == Q && (int64_t) t->shape[1] == NE || (int64_t) t->shape[0] == NE && (int64_t) t->shape[1] == Q)) {
                err = "qdh row: the donor GGUF has no " + use_name + " of shape [" + std::to_string(Q) + ", " + std::to_string(NE) +
                      "] (or [" + std::to_string(NE) + ", " + std::to_string(Q) + "])";
                return false;
            }
            if (!model.in_bounds(*t, sh)) {
                err = "qdh row: " + name + " lies outside its shard";
                return false;
            }
            const size_t row_b = ggml_row_size((ggml_type) t->type, Q);
            const uint8_t* src = model.shard(sh).tensor_data(*t);
            router_f_.assign((size_t) (NE * Q), 0.0f);
            if (t->type == GGML_TYPE_F32) {
                // ggml's F32 type has no to_float (it is the identity), so it is copied: the engine's own F32 router is a plain copy too
                // (tools/pack_index.py kind F32, "copy 4 bytes per element")
                std::memcpy(router_f_.data(), src, (size_t) (NE * Q) * sizeof(float));
            } else {
                tr = ggml_get_type_traits((ggml_type) t->type);
                if (tr == nullptr || tr->to_float == nullptr) {
                    err = "qdh row: " + name + " has a type with no ggml dequantiser";
                    return false;
                }
                for (int64_t e = 0; e < NE; ++e) tr->to_float(src + (size_t) e * row_b, router_f_.data() + e * Q, Q);
            }
        } catch (const std::exception& ex) {
            err = std::string("qdh row: the donor's router: ") + ex.what();
            return false;
        }
    }

    // 6. the maps, each checked against its element count (a float64 file or a wrong shape fails by its byte count).  The means are
    //    always read; a dense map is [din][dout], a low-rank one is U [din][rank] and V [rank][dout].
    auto load_map = [&](Map& m, int64_t din, int64_t dout, int64_t rank, const std::string& w, const std::string& u, const std::string& v,
                        const std::string& in_mean, const std::string& out_mean) {
        m.din = din;
        m.dout = dout;
        m.rank = rank;
        if (rank == 0) {
            if (!load_npy_f32(w, din * dout, m.W, err)) return false;
        } else if (!load_npy_f32(u, din * rank, m.U, err) || !load_npy_f32(v, rank * dout, m.V, err)) {
            return false;
        }
        return load_npy_f32(in_mean, din, m.in_mean, err) && load_npy_f32(out_mean, dout, m.out_mean, err);
    };
    if (!load_map(fwd_, H, Q, s.fwd_rank, s.fwd_W, s.fwd_U, s.fwd_V, s.fwd_in_mean, s.fwd_out_mean) ||
        !load_map(bwd_, Q, H, s.bwd_rank, s.bwd_W, s.bwd_U, s.bwd_V, s.bwd_in_mean, s.bwd_out_mean))
        return false;
    fwd_ple_ = Map{};
    if (!s.fwd_ple_W.empty()) {
        fwd_ple_.din = H;
        fwd_ple_.dout = Q;
        if (!load_npy_f32(s.fwd_ple_W, H * Q, fwd_ple_.W, err) || !load_npy_f32(s.fwd_ple_mean, H, fwd_ple_.in_mean, err)) return false;
    }

    spec_ = s;
    H_ = H;
    Q_ = Q;
    F_ = F;
    NE_ = NE;
    top_k_ = top_k;
    fmt_ = fmt;
    const int64_t rmax = std::max<int64_t>(1, std::max(s.fwd_rank, s.bwd_rank));
    q_.assign((size_t) Q, 0.0f);
    h_.assign((size_t) F, 0.0f);
    ye_.assign((size_t) Q, 0.0f);
    y_.assign((size_t) H, 0.0f);
    acc_.assign((size_t) Q, 0.0f);
    tmp_.assign((size_t) rmax, 0.0f);
    logits_.assign(router_ ? (size_t) NE : 0, 0.0f);
    prob_.assign(router_ ? (size_t) NE : 0, 0.0f);
    wpick_.assign(router_ ? (size_t) s.donor_top_n : 1, 0.0f);
    pick_.assign(router_ ? (size_t) s.donor_top_n : 1, 0);
    n_picks_ = n_missed_ = 0;
    return true;
}

void QdhRow::apply_map(const Map& m, const float* in, float* out, float* tmp) {
    // the input dimension is the outer loop (as the engine's and the reference's order): out[o] += (in[k] - in_mean[k]) * W[k][o]
    if (m.rank == 0) {
        for (int64_t o = 0; o < m.dout; ++o) out[o] = 0.0f;
        for (int64_t k = 0; k < m.din; ++k) {
            const float xk = in[k] - m.in_mean[(size_t) k];
            const float* w = &m.W[(size_t) (k * m.dout)];
            for (int64_t o = 0; o < m.dout; ++o) out[o] += xk * w[o];
        }
    } else {
        for (int64_t r = 0; r < m.rank; ++r) tmp[r] = 0.0f;
        for (int64_t k = 0; k < m.din; ++k) {
            const float xk = in[k] - m.in_mean[(size_t) k];
            const float* u = &m.U[(size_t) (k * m.rank)];
            for (int64_t r = 0; r < m.rank; ++r) tmp[r] += xk * u[r];
        }
        for (int64_t o = 0; o < m.dout; ++o) out[o] = 0.0f;
        for (int64_t r = 0; r < m.rank; ++r) {
            const float* v = &m.V[(size_t) (r * m.dout)];
            for (int64_t o = 0; o < m.dout; ++o) out[o] += tmp[r] * v[o];
        }
    }
    for (int64_t o = 0; o < m.dout; ++o) out[o] += m.out_mean[(size_t) o];
}

bool QdhRow::dense_expert(size_t c, std::vector<float>& gate, std::vector<float>& up, std::vector<float>& down) const {
    if (c >= cand_.size()) return false;
    return dequant_blob(fmt_, blob_ + c * fmt_.bytes, Q_, F_, gate, up, down);
}

bool QdhRow::read_blob(int64_t e, uint8_t* dst, std::string& err) const {
    // a pool row reads any expert of the donor layer; a pool-style v2 row (the full donor as candidates, baby step 23/30)
    // reads its candidates' blobs the same way (DecodeRow's RAM tier calls this for them)
    const bool tiered = spec_.pool || (router_ && !cand_.empty());
    if (!tiered || e < 0 || e >= NE_ || dst == nullptr) {
        err = "qdh row: read_blob needs a pool or candidate row, an expert of the donor layer and a buffer";
        return false;
    }
    for (int r = 0; r < 3; ++r) {
        const uint64_t at = pack_off_[r] + (uint64_t) e * role_bytes_[r];
        if (!read_at(pack_shard_[r], at, dst + role_dst_[r], (size_t) role_bytes_[r], err)) return false;
    }
    return true;
}

void QdhRow::compute(const float* x, float* y) {
    const int64_t Q = Q_;
    apply_map(fwd_, x, q_.data(), tmp_.data());   // q

    if (!router_) {
        // ye = expert_E(q)  (fixed mode)
        native_expert_forward(fmt_, blob_, q_.data(), h_.data(), ye_.data());
        for (int64_t j = 0; j < Q; ++j) acc_[(size_t) j] = ye_[(size_t) j];
        pick_[0] = cand_[0];
        wpick_[0] = 1.0f;
    } else {
        // the donor router on q: logits over all experts, p = softmax (float; the engine's router is the same order of operations)
        const int64_t NE = NE_, K = spec_.donor_top_n;
        for (int64_t e = 0; e < NE; ++e) {
            float acc = 0.0f;
            const float* wr = &router_f_[(size_t) (e * Q)];
            for (int64_t j = 0; j < Q; ++j) acc += wr[j] * q_[(size_t) j];
            logits_[(size_t) e] = acc;
        }
        float mx = logits_[0];
        for (int64_t e = 1; e < NE; ++e) mx = logits_[(size_t) e] > mx ? logits_[(size_t) e] : mx;
        float sum = 0.0f;
        for (int64_t e = 0; e < NE; ++e) {
            prob_[(size_t) e] = std::exp(logits_[(size_t) e] - mx);
            sum += prob_[(size_t) e];
        }
        for (int64_t e = 0; e < NE; ++e) prob_[(size_t) e] /= sum;
        // the picks: the first K of the stable order of -p (ties by the lower index), by K passes of "largest not yet taken"
        for (int64_t k = 0; k < K; ++k) {
            int64_t best = -1;
            for (int64_t e = 0; e < NE; ++e) {
                bool taken = false;
                for (int64_t j = 0; j < k; ++j) taken = taken || pick_[(size_t) j] == e;
                if (taken) continue;
                if (best < 0 || prob_[(size_t) e] > prob_[(size_t) best]) best = e;
            }
            pick_[(size_t) k] = best;
            wpick_[(size_t) k] = prob_[(size_t) best];
        }
        if (spec_.donor_renorm != 0) {   // the engine's router rule: divide by the picks' sum, clamped below at 2^-14
            float s = 0.0f;
            for (int64_t k = 0; k < K; ++k) s += wpick_[(size_t) k];
            const float d = s > 0x1p-14f ? s : 0x1p-14f;
            for (int64_t k = 0; k < K; ++k) wpick_[(size_t) k] /= d;
        }
        // ye = sum over the picks in the candidate set of w * expert_e(q); a pick outside the set has weight 0 and is counted
        for (int64_t j = 0; j < Q; ++j) acc_[(size_t) j] = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            n_picks_++;
            size_t c = 0;
            while (c < cand_.size() && cand_[c] != pick_[(size_t) k]) ++c;
            if (c == cand_.size()) {
                n_missed_++;
                wpick_[(size_t) k] = 0.0f;   // the miss keeps weight 0 in last_weights()
                continue;
            }
            native_expert_forward(fmt_, blob_ + c * fmt_.bytes, q_.data(), h_.data(), ye_.data());
            const float w = wpick_[(size_t) k];
            for (int64_t j = 0; j < Q; ++j) acc_[(size_t) j] += w * ye_[(size_t) j];
        }
    }

    // y = (ye - bwd_in) @ bwd_W + bwd_out
    apply_map(bwd_, acc_.data(), y, tmp_.data());
}

// ---- the dump (STRATA_QDH_ROW_DUMP): see row.hpp for the layout
namespace {
void put_u32(std::vector<unsigned char>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back((unsigned char) ((v >> (8 * i)) & 0xffu));
}
void put_f32(std::vector<unsigned char>& b, const float* v, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        put_u32(b, u);
    }
}
}  // namespace

bool write_dump_file(const std::string& path, int64_t H, int64_t top_n, int64_t n_rows, const float* x, const float* routed, const float* y,
                     const int32_t* picks, const float* weights, std::string& err) {
    if (H <= 0 || top_n <= 0 || n_rows < 0) {
        err = "qdh row: a dump with no width or picks";
        return false;
    }
    std::vector<unsigned char> b;
    b.reserve(24 + (size_t) n_rows * (size_t) (3 * H * 4 + top_n * 8));
    b.insert(b.end(), {'Q', 'D', 'H', 'D'});
    put_u32(b, 1);
    put_u32(b, (uint32_t) H);
    put_u32(b, (uint32_t) n_rows);
    put_u32(b, (uint32_t) top_n);
    put_f32(b, x, (size_t) (n_rows * H));
    put_f32(b, routed, (size_t) (n_rows * H));
    put_f32(b, y, (size_t) (n_rows * H));
    for (int64_t i = 0; i < n_rows * top_n; ++i) put_u32(b, (uint32_t) picks[i]);
    put_f32(b, weights, (size_t) (n_rows * top_n));
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) {
        err = "qdh row: cannot write the dump " + path;
        return false;
    }
    const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
    if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        err = "qdh row: writing the dump " + path + " failed";
        return false;
    }
    return true;
}

void PromptDump::enable(int64_t H, int64_t top_n, int64_t want) {
    const char* e = std::getenv("STRATA_QDH_ROW_DUMP");
    on_ = e != nullptr && e[0] != '\0';
    if (!on_) return;
    path_ = e;
    H_ = H;
    K_ = top_n;
    want_ = want;
    n_ = 0;
    x_.assign((size_t) (want * H), 0.0f);
    r_.assign((size_t) (want * H), 0.0f);
    y_.assign((size_t) (want * H), 0.0f);
    w_.assign((size_t) (want * top_n), 0.0f);
    p_.assign((size_t) (want * top_n), 0);
}

void PromptDump::add(const float* x, const float* routed, const float* y, const std::vector<int64_t>& picks, const std::vector<float>& w) {
    if (!on_ || full()) return;
    const size_t t = (size_t) n_;
    std::memcpy(&x_[t * H_], x, (size_t) H_ * 4);
    std::memcpy(&r_[t * H_], routed, (size_t) H_ * 4);
    std::memcpy(&y_[t * H_], y, (size_t) H_ * 4);
    for (int64_t k = 0; k < K_; ++k) {
        p_[t * K_ + k] = (int32_t) picks[(size_t) k];
        w_[t * K_ + k] = w[(size_t) k];
    }
    n_++;
    dirty_ = true;
}

bool PromptDump::write(std::string& err) const {
    if (!on_ || n_ == 0 || !dirty_) return true;
    if (!write_dump_file(path_, H_, K_, n_, x_.data(), r_.data(), y_.data(), p_.data(), w_.data(), err)) return false;
    dirty_ = false;
    return true;
}

void QdhRow::apply_corrected(const float* x, const float* routed, float* row) {
    if (spec_.weight == 0.0f) return;   // g = 0: no compute and no add, so the host's row is untouched (never + 0 * y)
    compute(x, y_.data());
    const float g = spec_.weight;
    for (int64_t i = 0; i < H_; ++i) row[i] += g * (y_[(size_t) i] - routed[i]);
}

}  // namespace strata::qdh
