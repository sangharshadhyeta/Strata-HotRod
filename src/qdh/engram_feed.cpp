#include "strata/qdh/engram_feed.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <vector>

#include "ggml.h"

namespace strata::qdh {
namespace {

constexpr int kNg = 4;   // ids per n-gram at most

struct Feed {
    bool on = false;
    std::string key;
    std::vector<int32_t> ids;   // [qwen vocab][kNg]
    std::vector<int32_t> emap;
    std::vector<int64_t> mult, primes, off;   // this layer's
    int ng = 0, nh = 0, hd = 0, pad = 0, cols = 0, max_t = 0;
    int fd = -1;
    uint64_t base = 0, rows = 0;
    size_t row_bytes = 0;
    ggml_type type = GGML_TYPE_F32;
    float* pinned = nullptr;
    FILE* dump = nullptr;
    int dumped = 0;
} g;

bool load_lookup(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    unsigned char pre[10] = {0};
    in.read(reinterpret_cast<char*>(pre), 10);
    if (!in || std::memcmp(pre, "\x93NUMPY", 6) != 0 || pre[6] != 1) {
        err = "engram feed: not a .npy (v1) file: " + path;
        return false;
    }
    const size_t hlen = (size_t) pre[8] | ((size_t) pre[9] << 8);
    std::string head(hlen, '\0');
    in.read(&head[0], (std::streamsize) hlen);
    in.seekg(0, std::ios::end);
    const size_t bytes = (size_t) in.tellg() - 10 - hlen;
    if (head.find("'<i4'") == std::string::npos || bytes == 0 || bytes % (4 * kNg) != 0) {
        err = "engram feed: the lookup table must be int32 [vocab][4]: " + path;
        return false;
    }
    g.ids.resize(bytes / 4);
    in.seekg((std::streamoff) (10 + hlen));
    in.read(reinterpret_cast<char*>(g.ids.data()), (std::streamsize) bytes);
    return (bool) in;
}

}  // namespace

bool engram_feed_open(const std::string& lookup, const std::string& pack, const std::string& shard_dir, int layer, int max_t,
                      std::string& err) {
    const std::string key = lookup + "|" + pack + "|" + std::to_string(layer);
    if (g.on) {
        if (key == g.key && max_t <= g.max_t) return true;
        err = "engram feed: all rows must use the same lookup, pack and Engram layer";
        return false;
    }
    if (!load_lookup(lookup, err)) return false;

    // engram.bin: "DSE1", vocab, layers, ngram, heads, head_dim, pad, the id map, then per layer multipliers, primes, offsets
    std::ifstream in(pack + "/engram.bin", std::ios::binary);
    char magic[4] = {0};
    int32_t h[6] = {0};
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(h), sizeof(h));
    if (!in || std::memcmp(magic, "DSE1", 4) != 0 || h[2] != kNg) {
        err = "engram feed: unreadable " + pack + "/engram.bin";
        return false;
    }
    const int vocab = h[0], nl = h[1];
    g.ng = h[2];
    g.nh = h[3];
    g.hd = h[4];
    g.pad = h[5];
    g.cols = (g.ng - 1) * g.nh;
    g.emap.resize((size_t) vocab);
    in.read(reinterpret_cast<char*>(g.emap.data()), (std::streamsize) vocab * 4);
    auto table = [&](int per_layer, std::vector<int64_t>& out, int li) {
        std::vector<int64_t> all((size_t) nl * per_layer);
        in.read(reinterpret_cast<char*>(all.data()), (std::streamsize) all.size() * 8);
        out.assign(all.begin() + (size_t) li * per_layer, all.begin() + (size_t) (li + 1) * per_layer);
    };

    // tensors.txt: "file <n> <name>" and "t <name> <type> <file> <offset> <bytes> <rows> <row width>"
    std::ifstream tx(pack + "/tensors.txt");
    std::map<int, std::string> files;
    const std::string want = "layers." + std::to_string(layer) + ".engram.embed.weight";
    std::string line, type_name, eg_layers;
    int fi = -1;
    while (std::getline(tx, line)) {
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "file") {
            int n = 0;
            std::string name;
            ls >> n >> name;
            files[n] = name;
        } else if (tag == "t") {
            std::string name;
            ls >> name;
            if (name != want) continue;
            uint64_t n_bytes = 0;
            ls >> type_name >> fi >> g.base >> n_bytes >> g.rows;
        }
    }
    // the Engram layers in order are 1 and 14 for this donor: the layer's index in engram.bin
    const int li = nl == 2 && layer == 14 ? 1 : (layer == 1 ? 0 : -1);
    if (li < 0 || fi < 0 || files.count(fi) == 0) {
        err = "engram feed: layer " + std::to_string(layer) + " has no Engram table in " + pack;
        return false;
    }
    table(g.ng, g.mult, li);
    table(g.cols, g.primes, li);
    table(g.cols, g.off, li);
    if (!in) {
        err = "engram feed: short " + pack + "/engram.bin";
        return false;
    }
    bool found = false;
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char* n = ggml_type_name((ggml_type) t);
        if (n != nullptr && strcasecmp(n, type_name.c_str()) == 0) {
            g.type = (ggml_type) t;
            found = true;
        }
    }
    const ggml_type_traits* tr = found ? ggml_get_type_traits(g.type) : nullptr;
    if (tr == nullptr || tr->to_float == nullptr) {
        err = "engram feed: no dequantiser for type " + type_name;
        return false;
    }
    g.row_bytes = ggml_row_size(g.type, g.hd);
    g.fd = ::open((shard_dir + "/" + files[fi]).c_str(), O_RDONLY);
    if (g.fd < 0) {
        err = "engram feed: cannot open " + shard_dir + "/" + files[fi];
        return false;
    }
    g.max_t = max_t;
    void* p = nullptr;
    if (cudaHostAlloc(&p, (size_t) max_t * engram_feed_dim() * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        err = "engram feed: no pinned memory";
        return false;
    }
    g.pinned = static_cast<float*>(p);
    std::memset(g.pinned, 0, (size_t) max_t * engram_feed_dim() * sizeof(float));
    if (const char* d = std::getenv("STRATA_QDH_ENGRAM_DUMP")) g.dump = std::fopen(d, "w");
    g.key = key;
    g.on = true;
    std::fprintf(stderr, "strata qdh: Engram feed: donor layer %d, %d rows of %d %s values per token\n", layer, g.cols, g.hd, type_name.c_str());
    return true;
}

bool engram_feed_on() { return g.on; }
int engram_feed_dim() { return g.cols * g.hd; }
const float* engram_feed_rows() { return g.pinned; }

void engram_feed_row(int t, int32_t prev2, int32_t prev1, int32_t token) {
    if (!g.on || t < 0 || t >= g.max_t) return;
    // the last kNg DeepSeek ids of the three Qwen tokens, oldest first
    int32_t hist[3 * kNg];
    int n = 0;
    for (const int32_t q : {prev2, prev1, token}) {
        if (q < 0 || (size_t) q * kNg >= g.ids.size()) continue;
        for (int i = 0; i < kNg; ++i)
            if (g.ids[(size_t) q * kNg + i] >= 0) hist[n++] = g.ids[(size_t) q * kNg + i];
    }
    const int len = std::min(n, kNg);
    int64_t rid[64];
    uint64_t roll = 0;
    for (int s = 0; s < g.ng; ++s) {
        const int32_t v = s < len ? g.emap[(size_t) hist[n - 1 - s]] : g.pad;
        const uint64_t prod = (uint64_t) (int64_t) v * (uint64_t) g.mult[s];
        if (s == 0) {
            roll = prod;
            continue;
        }
        roll ^= prod;
        for (int k = 0; k < g.nh; ++k) {
            const int c = (s - 1) * g.nh + k;
            rid[c] = (int64_t) roll % g.primes[c] + g.off[c];
        }
    }
    for (int c = 0; c < g.cols; ++c)
        (void) posix_fadvise(g.fd, (off_t) (g.base + (uint64_t) rid[c] * g.row_bytes), (off_t) g.row_bytes, POSIX_FADV_WILLNEED);
    const ggml_type_traits* tr = ggml_get_type_traits(g.type);
    float* out = g.pinned + (size_t) t * engram_feed_dim();
    std::vector<uint8_t> raw(g.row_bytes + 64);
    for (int c = 0; c < g.cols; ++c) {
        if (rid[c] < 0 || (uint64_t) rid[c] >= g.rows ||
            ::pread(g.fd, raw.data(), g.row_bytes, (off_t) (g.base + (uint64_t) rid[c] * g.row_bytes)) != (ssize_t) g.row_bytes) {
            std::fprintf(stderr, "strata qdh: Engram row %lld cannot be read\n", (long long) rid[c]);
            std::abort();
        }
        tr->to_float(raw.data(), out + (size_t) c * g.hd, g.hd);
    }
    if (g.dump != nullptr && g.dumped < 64) {
        ++g.dumped;
        std::fprintf(g.dump, "%d %d %d", prev2, prev1, token);
        for (int c = 0; c < g.cols; ++c) std::fprintf(g.dump, " %lld", (long long) rid[c]);
        std::fprintf(g.dump, " %.6g %.6g\n", (double) out[0], (double) out[engram_feed_dim() - 1]);
        std::fflush(g.dump);
    }
}

}  // namespace strata::qdh
