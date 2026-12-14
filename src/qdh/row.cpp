// src/qdh/row.cpp - QDH phase 2, step 5: the spec loader, the .npy map loader, the donor expert reader and the row's CPU compute.
// See include/strata/qdh/row.hpp for the arithmetic and docs/qdh-proposals/engine_m1_notes.md for the hook points.
//
// Used by the prompt hook (prefill.cpp, STRATA_QDH_ROW).  It needs strata_kernels_cpu's native_expert.cpp (native_fmt,
// native_expert_forward) at link time.  Parsing is by reading fields and characters (istringstream, find of a separator),
// not by pattern matching.  It never calls expert_layout_load (the host's process-wide layout).

#include "strata/qdh/row.hpp"

#include "ggml.h"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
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

bool read_pack_line(const std::string& txt, int64_t layer, PackLine& L, std::string& err) {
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
            err = "qdh row: layer " + std::to_string(layer) + " line has no gate/up/down offsets (a v1 pack)";
            return false;
        }
        std::string file;
        if (!(ss >> file)) {
            err = "qdh row: layer " + std::to_string(layer) + " line has no shard column";
            return false;
        }
        std::string extra;
        if (ss >> extra) {
            err = "qdh row: layer " + std::to_string(layer) + " line has more columns than this reader knows";
            return false;
        }
        // one name for the three roles, or "gate,up,down" when a shard boundary falls inside the layer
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
        for (const std::string& p : parts) {
            if (p.empty()) {
                err = "qdh row: layer " + std::to_string(layer) + " names no shard for a role (the --native shard is not read here)";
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

bool load_spec(const std::string& path, RowSpec& s, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "qdh row: cannot open spec " + path;
        return false;
    }
    const std::string dir = dir_of(path);
    // required keys; the three donor_n_* keys and donor_shard_dir are optional (the first three are checks, see RowSpec)
    static const char* const kRequired[] = {"host_layer", "donor_layer", "donor_expert", "weight", "donor_pack", "fwd_W", "fwd_in_mean",
                                            "fwd_out_mean", "bwd_W", "bwd_in_mean", "bwd_out_mean"};
    static const char* const kOptional[] = {"donor_n_embd", "donor_n_ff", "donor_n_expert", "donor_shard_dir"};
    std::map<std::string, std::string> kv;
    std::string line;
    while (std::getline(in, line)) {
        const std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        std::istringstream ss(t);
        std::string key;
        ss >> key;
        std::string value;
        std::getline(ss, value);
        value = trim(value);
        bool known = false;
        for (const char* k : kRequired) known = known || key == k;
        for (const char* k : kOptional) known = known || key == k;
        if (!known) {
            err = "qdh row: unknown spec key '" + key + "'";
            return false;
        }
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
    for (const char* k : kRequired) {
        if (kv.count(k) == 0) {
            err = std::string("qdh row: spec has no '") + k + "'";
            return false;
        }
    }
    RowSpec r;
    auto as_int = [&](const char* k, int64_t& out) {
        if (kv.count(k) == 0) return true;
        if (!parse_int(kv[k], out)) {
            err = std::string("qdh row: '") + k + "' is not a whole number: " + kv[k];
            return false;
        }
        return true;
    };
    if (!as_int("host_layer", r.host_layer) || !as_int("donor_layer", r.donor_layer) || !as_int("donor_expert", r.donor_expert) ||
        !as_int("donor_n_embd", r.donor_n_embd_req) || !as_int("donor_n_ff", r.donor_n_ff_req) ||
        !as_int("donor_n_expert", r.donor_n_expert_req))
        return false;
    if (r.host_layer < 0 || r.donor_layer < 0 || r.donor_expert < 0 || r.donor_n_embd_req < 0 || r.donor_n_ff_req < 0 ||
        r.donor_n_expert_req < 0) {
        err = "qdh row: a layer, an expert or an optional check is negative";
        return false;
    }
    if (!parse_float(kv["weight"], r.weight) || r.weight < 0.0f || r.weight > 1.0f) {
        err = "qdh row: 'weight' must be a number in [0, 1]: " + kv["weight"];
        return false;
    }
    r.donor_pack = resolve(dir, kv["donor_pack"]);
    r.donor_shard_dir = kv.count("donor_shard_dir") != 0 ? resolve(dir, kv["donor_shard_dir"]) : std::string();
    r.fwd_W = resolve(dir, kv["fwd_W"]);
    r.fwd_in_mean = resolve(dir, kv["fwd_in_mean"]);
    r.fwd_out_mean = resolve(dir, kv["fwd_out_mean"]);
    r.bwd_W = resolve(dir, kv["bwd_W"]);
    r.bwd_in_mean = resolve(dir, kv["bwd_in_mean"]);
    r.bwd_out_mean = resolve(dir, kv["bwd_out_mean"]);
    s = r;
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
    if (host_n_embd <= 0 || s.host_layer < 0 || s.donor_layer < 0 || s.donor_expert < 0) {
        err = "qdh row: the spec's layers or expert are out of range";
        return false;
    }
    if (!std::isfinite(s.weight)) {
        err = "qdh row: weight is not finite";
        return false;
    }
    const int64_t H = host_n_embd;

    // 1. the donor's line in its pack: formats, blob size, and the shard that names its tensors
    PackLine L;
    if (!read_pack_line(s.donor_pack + "/native_experts.txt", s.donor_layer, L, err)) return false;
    const std::string dir = s.donor_shard_dir.empty() ? s.donor_pack : s.donor_shard_dir;

    // 2. the donor's widths, expert count and layer count from its own GGUF: the engine's geometry reader (family_layout.hpp), so
    //    any family it knows is read the same way.  The shard is the first one the pack's line names for this layer.
    int64_t top_k = 0;
    core::ModelGeometry geo;
    try {
        const strata::GgufModel model = strata::GgufModel::open(dir + "/" + L.shard[0]);
        if (!core::geometry_from_gguf(model.meta(), geo, top_k, err)) {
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

    // 2. the expert's three slices into one contiguous blob: [gate | up | down], expert e at role_off + e * role_bytes
    const uint64_t role_bytes[3] = {(uint64_t) fmt.up_off, (uint64_t) fmt.up_off, (uint64_t) fmt.bytes - (uint64_t) fmt.down_off};
    const uint64_t dst_off[3] = {0, (uint64_t) fmt.up_off, (uint64_t) fmt.down_off};
    raw_.assign((size_t) fmt.bytes + 64, 0);
    const uintptr_t p = reinterpret_cast<uintptr_t>(raw_.data());
    blob_ = raw_.data() + ((64 - (p & 63)) & 63);
    for (int r = 0; r < 3; ++r) {
        const uint64_t at = L.off[r] + (uint64_t) s.donor_expert * role_bytes[r];
        if (!read_at(dir + "/" + L.shard[r], at, blob_ + dst_off[r], (size_t) role_bytes[r], err)) return false;
    }

    // 3. the maps, each checked against its element count (a float64 file or a wrong shape fails by its byte count)
    if (!load_npy_f32(s.fwd_W, H * Q, fwd_W_, err) || !load_npy_f32(s.fwd_in_mean, H, fwd_in_, err) ||
        !load_npy_f32(s.fwd_out_mean, Q, fwd_out_, err) || !load_npy_f32(s.bwd_W, Q * H, bwd_W_, err) ||
        !load_npy_f32(s.bwd_in_mean, Q, bwd_in_, err) || !load_npy_f32(s.bwd_out_mean, H, bwd_out_, err))
        return false;

    // 4. the expert as dense floats for the device path (M5): gate and up rows of Q values, down rows of F values, ggml's own dequantiser
    const ggml_type_traits* tg = ggml_get_type_traits((ggml_type) fmt.gu_type);
    const ggml_type_traits* td = ggml_get_type_traits((ggml_type) fmt.d_type);
    if (tg == nullptr || td == nullptr || tg->to_float == nullptr || td->to_float == nullptr) {
        err = "qdh row: the expert's format has no ggml dequantiser";
        return false;
    }
    gate_f_.assign((size_t) (F * Q), 0.0f);
    up_f_.assign((size_t) (F * Q), 0.0f);
    down_f_.assign((size_t) (Q * F), 0.0f);
    for (int64_t r = 0; r < F; ++r) {
        tg->to_float(blob_ + (size_t) r * fmt.gu_row, gate_f_.data() + r * Q, Q);
        tg->to_float(blob_ + fmt.up_off + (size_t) r * fmt.gu_row, up_f_.data() + r * Q, Q);
    }
    for (int64_t r = 0; r < Q; ++r) td->to_float(blob_ + fmt.down_off + (size_t) r * fmt.d_row, down_f_.data() + r * F, F);

    spec_ = s;
    H_ = H;
    Q_ = Q;
    F_ = F;
    fmt_ = fmt;
    q_.assign((size_t) Q, 0.0f);
    h_.assign((size_t) F, 0.0f);
    ye_.assign((size_t) Q, 0.0f);
    y_.assign((size_t) H, 0.0f);
    return true;
}

void QdhRow::compute(const float* x, float* y) {
    const int64_t H = H_, Q = Q_;
    // q = (x - fwd_in) @ fwd_W + fwd_out
    for (int64_t j = 0; j < Q; ++j) q_[(size_t) j] = 0.0f;
    for (int64_t i = 0; i < H; ++i) {
        const float xi = x[i] - fwd_in_[(size_t) i];
        const float* w = &fwd_W_[(size_t) (i * Q)];
        for (int64_t j = 0; j < Q; ++j) q_[(size_t) j] += xi * w[j];
    }
    for (int64_t j = 0; j < Q; ++j) q_[(size_t) j] += fwd_out_[(size_t) j];

    // ye = donor expert(q)
    native_expert_forward(fmt_, blob_, q_.data(), h_.data(), ye_.data());

    // y = (ye - bwd_in) @ bwd_W + bwd_out
    for (int64_t j = 0; j < Q; ++j) q_[(size_t) j] = ye_[(size_t) j] - bwd_in_[(size_t) j];
    for (int64_t i = 0; i < H; ++i) y[i] = 0.0f;
    for (int64_t j = 0; j < Q; ++j) {
        const float v = q_[(size_t) j];
        const float* w = &bwd_W_[(size_t) (j * H)];
        for (int64_t i = 0; i < H; ++i) y[i] += v * w[i];
    }
    for (int64_t i = 0; i < H; ++i) y[i] += bwd_out_[(size_t) i];
}

void QdhRow::apply_corrected(const float* x, const float* routed, float* row) {
    if (spec_.weight == 0.0f) return;   // g = 0: no compute and no add, so the host's row is untouched (never + 0 * y)
    compute(x, y_.data());
    const float g = spec_.weight;
    for (int64_t i = 0; i < H_; ++i) row[i] += g * (y_[(size_t) i] - routed[i]);
}

}  // namespace strata::qdh
