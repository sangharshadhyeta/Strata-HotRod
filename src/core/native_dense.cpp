#include "strata/core/engine_scope.hpp"
#include "strata/core/native_dense.hpp"
#include <cstdlib>
#include "strata/core/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/platform/memory.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
// `load` makes one cudaMalloc per projection matrix, and the driver backs each call with 2 MiB granules
// (measured on the RTX 5060: 300 buffers of 6.73 MiB asked 2019 MiB and cost 2400).  So a stage's real
// footprint is the granule-rounded sum, not the payload sum.  This rule - a granule for every matrix of a
// MiB or more, the payload for the rest - prices the iq3_s pack's 300 matrices at 2255 MiB where they
// really take 2238 (+0.8%).  It over-prices, which is the safe side.  (Pricing every matrix at a granule is
// far worse, 2378 MiB: the driver packs the sub-MiB matrices into the slack of the rounded ones.)
constexpr uint64_t kAllocGranule = 2ull << 20;
constexpr uint64_t kSmallAlloc = 1ull << 20;
uint64_t alloc_bytes(uint64_t bytes) {
    return bytes < kSmallAlloc ? bytes : (bytes + kAllocGranule - 1) / kAllocGranule * kAllocGranule;
}
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
int g_trunk_layers = 0;                 // set_trunk_layers; <= 0: no limit
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
// S23 experiment (STRATA_HC_Q8=1): the hyper-connection projections' Q8_0 bytes for the verify read
bool hc_q8_env() {
    // STRATA_HC_Q8: 1 = on (the GGUF's own Q8_0 projections, or - a bf16 pack - a Q8_0 copy quantized at load); 0 = off;
    // unset / auto = on for gfx12 (RDNA4: the R9700 decode +2.5 to +4%, KL 0.0003-0.0010 over its noise floor) unless
    // STRATA_GFX12_DEFAULTS=0, off elsewhere
    static const bool on = [] {
        const char* v = std::getenv("STRATA_HC_Q8");
#if defined(STRATA_GPU_SYCL)
        // SYCL engine: the Q8_0 read is opt-in until it has run on an Intel GPU (STRATA_HC_Q8=1; the automatic
        // switch-on for Q8_0 files is off in generate.cpp)
        if (v != nullptr && v[0] == '1')
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: the Q8_0 hyper-connection read (EXPERIMENTAL on SYCL)\n");
        return v != nullptr && v[0] == '1';
#endif
        if (v != nullptr && v[0] == '1') return true;
        if (v != nullptr && v[0] != '\0' && std::strcmp(v, "auto") != 0) return false;
#if defined(STRATA_USE_HIP)
        const char* d = std::getenv("STRATA_GFX12_DEFAULTS");
        if (d != nullptr && d[0] == '0') return false;
        int dev = 0;
        cudaDeviceProp p;
        const bool g12 = cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                         strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        (void) cudaGetLastError();
        if (g12) std::fprintf(stderr, "strata: gfx12 (RDNA4): the hyper-connection projections are read as Q8_0 (quantized at load, "
                                      "decode faster, answers differ slightly); STRATA_HC_Q8=0 keeps the bf16 read\n");
        return g12;
#else
        return false;
#endif
    }();
    return on;
}
bool hc_q8_name(const std::string& name) {
    if (name == "output_hc_down.weight" || name == "output_hc_up.weight") return true;   // S25: the final mixer too
    if (name.rfind("blk.", 0) != 0) return false;
    static const char* suffixes[] = {".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_attn_inject.weight",
                                     ".hc_ffn_down.weight", ".hc_ffn_up.weight", ".hc_ffn_inject.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// S25: the GGUF keeps the inject rows as F32 - quantized here to Q8_0 (ggml's reference rounding) so the Q8_0 read
// covers every hc projection
uint16_t half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffffu;
    if (e <= 0) {                                   // subnormal or zero
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - e);
        uint32_t h = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return (uint16_t) (sign | h);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    uint32_t h = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
std::vector<uint8_t> q8_0_of(const float* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    for (uint64_t b = 0; b < n / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = (std::max)(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* o = out.data() + b * 34;
        const uint16_t hb = half_bits(d);
        std::memcpy(o, &hb, 2);
        for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
    return out;
}
// A bf16 matrix (the pack file's values) as Q8_0, ggml's reference rounding; the blocks are independent, so a few threads
std::vector<uint8_t> q8_0_of_bf16(const uint16_t* x, uint64_t n) {
    std::vector<uint8_t> out((size_t) (n / 32 * 34));
    const uint64_t nb = n / 32;
    auto work = [&](uint64_t b0, uint64_t b1) {
        for (uint64_t b = b0; b < b1; ++b) {
            float v[32], amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                const uint32_t u = (uint32_t) x[b * 32 + j] << 16;
                std::memcpy(&v[j], &u, 4);
                amax = (std::max)(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
            uint8_t* o = out.data() + b * 34;
            const uint16_t hb = half_bits(d);
            std::memcpy(o, &hb, 2);
            for (int j = 0; j < 32; ++j) o[2 + j] = (uint8_t) (int8_t) std::lround(v[j] * id);
        }
    };
    const unsigned nt = (std::min)(8u, (std::max)(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned i = 0; i < nt; ++i) pool.push_back(strata::core::spawn_in_engine(strata::core::t_engine, work, nb * i / nt, nb * (i + 1) / nt));
    for (auto& th : pool) th.join();
    return out;
}
// qwen4exp GGUFs store the GDN layers' qkv and gate projections fused: blk.N.attn_qkv_gate.weight, qkv rows then gate rows
constexpr const char* kFusedGdnSuffix = ".attn_qkv_gate.weight";
bool eligible(const strata::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    if (g_trunk_layers > 0 && std::atoi(name.c_str() + 4) >= g_trunk_layers) return false;   // the nextn block (not in the pack)
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight", kFusedGdnSuffix};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
// The qkv rows of a fused GDN projection: the ssm conv channel count, 2 * group_count * state_size + inner_size
// (the same derivation as the engine's geometry).  0 when the shard lacks the keys.
uint64_t fused_qkv_rows(const strata::GgufFile& gguf) {
    const auto* arch = gguf.get("general.architecture");
    if (arch == nullptr) return 0;
    const std::string p = arch->s + ".ssm.";
    const auto* groups = gguf.get(p + "group_count");
    const auto* state = gguf.get(p + "state_size");
    const auto* inner = gguf.get(p + "inner_size");
    if (groups == nullptr || state == nullptr || inner == nullptr) return 0;
    return 2 * groups->u * state->u + inner->u;
}
// A matrix a GGUF tensor serves natively: the tensor itself, or one of the two row ranges of a fused GDN projection.
// row0 / rows are output rows of the GGUF tensor; byte_offset is where the piece's first row starts in its payload.
struct Piece {
    std::string name;
    uint64_t row0 = 0, rows = 0, byte_offset = 0;
};
bool pieces_of(const strata::GgufFile& gguf, const strata::TensorInfo& tensor, std::vector<Piece>& out, std::string& err) {
    out.clear();
    if (!tensor.name.ends_with(kFusedGdnSuffix) || tensor.shape.size() != 2) {
        out.push_back(Piece{tensor.name, 0, tensor.shape.size() == 2 ? tensor.shape[1] : 0, 0});
        return true;
    }
    const uint64_t qkv_rows = fused_qkv_rows(gguf), total_rows = tensor.shape[1];
    if (qkv_rows == 0 || qkv_rows >= total_rows) {
        err = "native dense: fused " + tensor.name + " does not split at the ssm qkv rows";
        return false;
    }
    int block_elements = 0, block_bytes = 0;
    if (!strata::block_geometry(tensor.type, block_elements, block_bytes) || block_elements <= 0) {
        err = "native dense: invalid block geometry " + tensor.name;
        return false;
    }
    const uint64_t row_bytes = tensor.shape[0] / (uint64_t) block_elements * (uint64_t) block_bytes;
    const std::string prefix = tensor.name.substr(0, tensor.name.size() - std::strlen(kFusedGdnSuffix));
    out.push_back(Piece{prefix + ".attn_qkv.weight", 0, qkv_rows, 0});
    out.push_back(Piece{prefix + ".attn_gate.weight", qkv_rows, total_rows - qkv_rows, qkv_rows * row_bytes});
    return true;
}
struct DeviceFree { void operator()(void* p) const { if (p) cudaFree(p); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
// VMM layout (STRATA_DENSE_VMM=1): each matrix starts on a 256-byte boundary, the alignment cudaMalloc guarantees a block,
// so it keeps the per-matrix layout's alignment class. The kernels need 4 bytes (validate_pointer, native_mmvq.cu) and
// the packed planes are read as ints and fp16; no weight load is a 16-byte vector load, so nothing asks for more.
constexpr uint64_t kDensePackAlign = 256;
// The VA bound of the VMM range: every tensor's bytes twice (the matrix and a packed copy) plus one alignment step each.
// It is an upper bound by construction; reserving address space costs no memory until a chunk is mapped.
bool vmm_va_bound(const std::vector<std::string>& shards, uint64_t& out, std::string& err) {
    out = 0;
    for (const auto& path : shards) {
        const strata::GgufFile gguf(path);
        for (const auto& tensor : gguf.tensors()) {
            int block_elements = 0, block_bytes = 0;
            if (!strata::block_geometry(tensor.type, block_elements, block_bytes) || block_elements <= 0) {
                err = "native dense: invalid block geometry " + tensor.name; return false;
            }
            uint64_t elements = 1;
            for (uint64_t dimension : tensor.shape) {
                if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                    err = "native dense: invalid tensor extent " + tensor.name; return false;
                }
                elements *= dimension;
            }
            const uint64_t bytes = elements / (uint64_t) block_elements * (uint64_t) block_bytes;
            out += 2 * bytes + kDensePackAlign;
        }
    }
    return true;
}
struct Pending {
    WeightRef* ref;
    int type;
    uint64_t bytes;
    void* data_ptr;     // the matrix: a cudaMalloc block, or a place in the VMM range
    DevicePtr data;     // owns data_ptr in the cudaMalloc layout only
    void* packed_ptr;   // STRATA_Q8_PACKED=1 copy, or null
    DevicePtr packed;   // owns packed_ptr in the cudaMalloc layout only
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || !strata::kernels::native_mmvq_supported(tensor.type) ||
                    tensor.shape.size() != 2)
                    continue;
                std::vector<Piece> pieces;
                if (!pieces_of(gguf, tensor, pieces, err)) return false;
                for (const auto& piece : pieces) out.insert(piece.name);
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
void NativeDense::set_trunk_layers(int n) { g_trunk_layers = n; }
// The byte walk `load` does for the layers [lb, le), without the allocations: the same filters in the same order,
// reading the GGUF headers and the canonical table only, so it needs no device.  A later stage's projections are not
// on the card when the split search prices that stage, and `load` runs one cudaMalloc per matrix (#1238).  The two
// have to stay in step.  A repeated name is skipped rather than refused (`load` refuses it).
bool NativeDense::weight_bytes_for(const std::vector<std::string>& shards, WeightTable& table, bool include_ple_key,
                                   int64_t lb, int64_t le, uint64_t& out, std::string& err) {
    out = 0;
    try {
        std::set<std::string> seen;
        uint64_t total = 0;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key)) continue;
                if (tensor.name.rfind("blk.", 0) == 0) {
                    const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                    if (l < lb || l >= le) continue;
                }
                std::vector<Piece> pieces;
                if (!pieces_of(gguf, tensor, pieces, err)) return false;
                for (const auto& piece : pieces) {
                    if (!seen.insert(piece.name).second) continue;
                    auto found = table.table_.find(piece.name);
                    if (found == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + piece.name;
                        return false;
                    }
                    const auto& ref = found->second;
                    if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                    if (piece.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                    if (!ref.quantized() || tensor.shape.size() != 2 ||
                        ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                        tensor.shape[0] != (uint64_t) ref.ne0 || piece.rows != (uint64_t) ref.ne1) {
                        err = "native dense: incompatible matrix " + piece.name;
                        return false;
                    }
                    total += alloc_bytes(strata::kernels::native_mmvq_weight_bytes(tensor.type, (int) ref.ne0, (int) piece.rows));
                }
            }
        }
        out = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
bool NativeDense::keep_unquantized_ple_key(const std::string& pack_dir, std::set<std::string>& skip,
                                           std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack_dir, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

// STRATA_HC_Q8 without a bf16 copy: the two dequantization scratches (one bf16 matrix each) of `hc_bf16_view`, per device,
// allocated by `load` - never on first use, so a graph capture cannot meet the allocation
static void* g_hc_scratch[64][2][2] = {};     // [device][class][slot]
static cudaEvent_t g_hc_ev[64][2] = {};        // [device][slot]: the prompt path's last reader of the slot
static bool g_hc_ev_set[64][2] = {};

NativeDense::~NativeDense() {
    for (auto& dev : g_hc_scratch)
        for (auto& cl : dev)
            for (void*& b : cl)
                if (b != nullptr && std::find(weights_.begin(), weights_.end(), b) != weights_.end()) b = nullptr;
    for (const void* p : packed_keys_) strata::kernels::native_q8_0_packed_unregister(p);
    if (scratch_) cudaFree(scratch_);
    for (void* p : weights_) cudaFree(p);
}

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty()) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    // STRATA_DENSE_VMM=1: the matrices go into one VMM range (park / unpark); unset or any other value = the cudaMalloc layout
    const char* vmm_env = std::getenv("STRATA_DENSE_VMM");
    vmm_ = vmm_env != nullptr && vmm_env[0] == '1' && vmm_env[1] == '\0';
    try {
        if (vmm_) {
            uint64_t bound = 0;
            if (!vmm_available()) { err = "native dense: STRATA_DENSE_VMM=1 but the device has no virtual memory"; return false; }
            if (!vmm_va_bound(shards, bound, err)) return false;
            if (bound == 0 || !range_.reserve(bound)) { err = "native dense: VMM address reserve failed"; return false; }
        }
        std::vector<Pending> pending;
        std::set<std::string> seen;
        int max_in = 0;
        uint64_t total = 0, hc_q8_bytes = 0, allocated = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (const auto& path : shards) {
            strata::GgufFile gguf(path);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture") && (!number || number->u == 0)) {
                // splitter may copy general.architecture into every shard (Huihui abliterated re-split)
                err = strata::check_engine_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !strata::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
                // the uploads below read these: ask for them now so the reads overlap
                if (eligible(tensor, include_ple_key) && !outside(tensor.name) &&
                    strata::kernels::native_mmvq_supported(tensor.type))
                    strata::platform::advise_willneed(gguf.tensor_data(tensor), bytes);
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                std::vector<Piece> pieces;
                if (!pieces_of(gguf, tensor, pieces, err)) return false;
                for (const auto& piece : pieces) {
                    if (!seen.insert(piece.name).second) {
                        err = "native dense: duplicate tensor " + piece.name; return false;
                    }
                    auto found = table.table_.find(piece.name);
                    if (found == table.table_.end()) {
                        err = "native dense: tensor absent from canonical table: " + piece.name; return false;
                    }
                    auto& ref = found->second;
                    if (ref.native_data) { err = "native dense: override already attached"; return false; }
                    if (!strata::kernels::native_mmvq_supported(tensor.type)) continue;
                    // #326: the pack keeps an unquantized (--compat-bf16) key, which the PLE reads from the arena
                    if (piece.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                    if (!ref.quantized() || tensor.shape.size() != 2 ||
                        ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                        tensor.shape[0] != (uint64_t) ref.ne0 || piece.rows != (uint64_t) ref.ne1) {
                        err = "native dense: incompatible matrix " + piece.name; return false;
                    }
                    // the piece's rows are a contiguous run of the payload: upload only those bytes
                    const uint8_t* src = gguf.tensor_data(tensor) + piece.byte_offset;
                    const auto bytes = strata::kernels::native_mmvq_weight_bytes(
                        tensor.type, (int) ref.ne0, (int) ref.ne1);
                    void* allocation = nullptr;
                    uint64_t off = 0;
                    cudaError_t status = cudaSuccess;
                    if (vmm_) {
                        if (!place_in_range(bytes, off, err)) return false;
                        allocation = range_.base() + off;
                    } else {
                        status = cudaMalloc(&allocation, bytes);
                    }
                    DevicePtr data(vmm_ ? nullptr : allocation);
                    if (status == cudaSuccess)
                        status = cudaMemcpy(allocation, src, bytes, cudaMemcpyHostToDevice);
                    if (status != cudaSuccess) {
                        err = "native dense upload " + piece.name + ": " + cudaGetErrorString(status); return false;
                    }
                    max_in = (std::max)(max_in, (int) ref.ne0);
                    total += bytes;
                    if (vmm_) {
                        placed_.push_back(Placed{off, bytes, 0, piece.byte_offset, (int) tensor.type, (int64_t) ref.ne0,
                                                 (int64_t) ref.ne1, false, path, tensor.name});
                        ++ranged_;
                    } else {
                        allocated += alloc_bytes(bytes);
                    }
                    // STRATA_Q8_PACKED=1: a second, packed copy of an eligible Q8_0 matrix for the decode MMVQ (the GGUF
                    // copy stays: the prompt path's GEMMs read it).
                    DevicePtr packed;
                    void* packed_ptr = nullptr;
                    if (tensor.type == 8 && piece.name != "blk.1.ple_key.weight" &&   // the PLE has its own kernel
                        strata::kernels::native_q8_0_packed_enabled() &&
                        strata::kernels::native_q8_0_packed_eligible((int) ref.ne0, (int) ref.ne1)) {
                        std::vector<uint8_t> host(bytes);
                        strata::kernels::native_q8_0_pack_host(src, host.data(), (int) ref.ne0, (int) ref.ne1);
                        cudaError_t packed_status = cudaSuccess;
                        if (vmm_) {
                            uint64_t packed_off = 0;
                            if (!place_in_range(bytes, packed_off, err)) return false;
                            packed_ptr = range_.base() + packed_off;
                            placed_.push_back(Placed{packed_off, bytes, 0, piece.byte_offset, (int) tensor.type,
                                                     (int64_t) ref.ne0, (int64_t) ref.ne1, true, path, tensor.name});
                        } else {
                            void* packed_allocation = nullptr;
                            packed_status = cudaMalloc(&packed_allocation, bytes);
                            packed.reset(packed_allocation);
                            packed_ptr = packed_allocation;
                        }
                        if (packed_status == cudaSuccess)
                            packed_status = cudaMemcpy(packed_ptr, host.data(), bytes, cudaMemcpyHostToDevice);
                        if (packed_status != cudaSuccess) {
                            err = "native dense packed upload " + piece.name + ": " + cudaGetErrorString(packed_status);
                            return false;
                        }
                    }
                    pending.push_back(Pending{&ref, (int) tensor.type, bytes, allocation, std::move(data), packed_ptr,
                                              std::move(packed)});
                }
            }
            if (hc_q8_env())
                for (const auto& tensor : gguf.tensors()) {
                    // S25: the F32 inject rows hold BF16-exact values: the read takes the pack's BF16 rows unless
                    // STRATA_HC_Q8_INJECT=1 asks for a Q8_0 copy
                    static const bool q8_inject = [] { const char* v = std::getenv("STRATA_HC_Q8_INJECT"); return v && v[0] == '1'; }();
                    const bool f32_inject = q8_inject && tensor.type == 0 && tensor.name.ends_with("_inject.weight");
                    if ((tensor.type != 8 && !f32_inject) || !hc_q8_name(tensor.name) || tensor.shape.size() != 2) continue;
                    auto found = table.table_.find(tensor.name);
                    if (found == table.table_.end() || found->second.hc_q8 != nullptr) continue;
                    auto& ref = found->second;
                    if (tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1 || ref.ne0 % 32 != 0) {
                        err = "native dense (STRATA_HC_Q8): incompatible matrix " + tensor.name; return false;
                    }
                    const uint64_t bytes = (uint64_t) ref.ne0 / 32 * 34 * (uint64_t) ref.ne1;
                    void* p = nullptr;
                    std::vector<uint8_t> q8;
                    if (f32_inject) q8 = q8_0_of((const float*) gguf.tensor_data(tensor), (uint64_t) ref.ne0 * (uint64_t) ref.ne1);
                    if (cudaMalloc(&p, bytes) != cudaSuccess ||
                        cudaMemcpy(p, f32_inject ? (const void*) q8.data() : gguf.tensor_data(tensor), bytes,
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + tensor.name; return false;
                    }
                    ref.hc_q8 = p;
                    weights_.push_back(p);
                    hc_q8_bytes += bytes;
                }
        }
        if (hc_q8_env()) {
            // a bf16 pack stores no Q8_0 copy: quantize the layers' down / up projections. A row the arena kept
            // (--keep-canonical, a layer split) is quantized on the GPU from the arena's bf16; a skipped row (the
            // single-GPU default: add_hc_skip) from the pack file on the host, and has no bf16 copy at all. The
            // inject rows stay bf16 (82 KB), the final mixer stays bf16 (it runs once a window).
            uint64_t made = 0;
            for (auto& [name, ref] : table.table_) {
                if (ref.hc_q8 != nullptr || name.rfind("blk.", 0) != 0 || !in_range(name) ||
                    !hc_q8_name(name) || !(name.ends_with("_down.weight") || name.ends_with("_up.weight"))) continue;
                const bool skipped = ref.data == nullptr;
                if (skipped && ref.resident) continue;
                if (ref.ne0 % 32 != 0 || ref.elements != ref.ne0 * ref.ne1 || (!skipped && ref.bytes != (uint64_t) ref.elements * 2)) {
                    err = "native dense (STRATA_HC_Q8): " + name + " is not a bf16 matrix"; return false;
                }
                const uint64_t nb = (uint64_t) ref.elements / 32, bytes = nb * 34;
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) { err = "native dense (STRATA_HC_Q8) alloc " + name; return false; }
                weights_.push_back(p);
                if (skipped) {
                    std::vector<uint16_t> host;
                    if (!table.read_bf16_host(name, host, err)) return false;
                    const std::vector<uint8_t> q8 = q8_0_of_bf16(host.data(), (uint64_t) host.size());
                    if (cudaMemcpy(p, q8.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8) upload " + name; return false;
                    }
                } else {
                    strata::kernels::fused_gr_quantize_q8_0((const uint16_t*) ref.data, (uint8_t*) p, (int64_t) nb, nullptr);
                }
                ref.hc_q8 = p;
                hc_q8_bytes += bytes;
                allocated += alloc_bytes(bytes);
                ++made;
            }
            if (made && (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess)) {
                err = "native dense (STRATA_HC_Q8): quantizing the projections failed"; return false;
            }
        }
        if (hc_q8_env()) {   // the scratches of hc_bf16_view (rows without a bf16 copy), here and not on first use
            uint64_t elems = 0;
            for (const auto& [name, ref] : table.table_)
                if (ref.hc_q8 != nullptr && ref.data == nullptr) elems = (std::max)(elems, (uint64_t) ref.elements);
            int dev = 0;
            if (elems != 0 && cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_hc_scratch[dev][0][0] == nullptr) {
                for (int c = 0; c < 2; ++c)
                    for (int i = 0; i < 2; ++i) {
                        void* b = nullptr;
                        if (cudaMalloc(&b, (size_t) elems * 2) != cudaSuccess) { err = "native dense (STRATA_HC_Q8): scratch alloc"; return false; }
                        weights_.push_back(b);
                        g_hc_scratch[dev][c][i] = b;
                    }
                for (int i = 0; i < 2; ++i)
                    if (g_hc_ev[dev][i] == nullptr && cudaEventCreateWithFlags(&g_hc_ev[dev][i], cudaEventDisableTiming) != cudaSuccess) {
                        err = "native dense (STRATA_HC_Q8): scratch event"; return false;
                    }
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        void* allocation = nullptr;
        const auto status = cudaMalloc(&allocation, strata::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != cudaSuccess) { err = std::string("native dense scratch: ") + cudaGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        uint64_t packed_bytes = 0;
        size_t packed_count = 0;
        for (auto& item : pending) {
            item.ref->native_data = item.data_ptr;
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            if (item.packed_ptr) {
                strata::kernels::native_q8_0_packed_register(item.data_ptr, item.packed_ptr, (int) item.ref->ne0,
                                                             (int) item.ref->ne1);
                packed_keys_.push_back(item.data_ptr);
                packed_bytes += item.bytes;
                ++packed_count;
                if (!vmm_) weights_.push_back(item.packed.release());
            }
            if (!vmm_) weights_.push_back(item.data.release());   // the range is released by its own destructor
        }
        if (packed_count)
            std::fprintf(stderr, "native dense: STRATA_Q8_PACKED=1 packed %zu Q8_0 matrices for decode (+%.1f MiB)\n",
                         packed_count, packed_bytes / 1048576.0);
        scratch_ = scratch.release();
        bytes_ = total + hc_q8_bytes;
        if (vmm_) allocated += (uint64_t) range_.mapped_count() * vmm_granularity();   // the range's mapped chunks
        allocated_ = allocated;
        if (vmm_)
            std::fprintf(stderr, "native dense: STRATA_DENSE_VMM=1: the dense weights are in the VMM range: %zu matrices, %.1f MiB mapped, range %.1f MiB\n",
                         pending.size(), (double) range_.mapped_count() * vmm_granularity() / 1048576.0,
                         (double) range_.chunks() * vmm_granularity() / 1048576.0);
        else
            std::fprintf(stderr, "native dense: the dense weights are in cudaMalloc blocks (STRATA_DENSE_VMM unset): %zu matrices, %.1f MiB\n",
                         pending.size(), (double) bytes_ / 1048576.0);
        if (hc_q8_env())
            std::fprintf(stderr, "strata: STRATA_HC_Q8=1: %.2f GiB of Q8_0 hyper-connection projections for the verify read\n",
                         (double) hc_q8_bytes / 1073741824.0);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
// VMM layout: the next place for `bytes` in the range (256-byte aligned), its chunks mapped (fresh memory) on demand.
bool NativeDense::place_in_range(uint64_t bytes, uint64_t& off, std::string& err) {
    const uint64_t g = vmm_granularity();
    off = (cursor_ + kDensePackAlign - 1) / kDensePackAlign * kDensePackAlign;
    if (g == 0 || bytes == 0 || off + bytes > (uint64_t) range_.chunks() * g) {
        err = "native dense: VMM range smaller than its bound";   // a bug guard: the bound covers every placement
        return false;
    }
    const int64_t lo = (int64_t) (off / g), hi = (int64_t) ((off + bytes + g - 1) / g);
    if (!range_.map_range(lo, hi, [] { return (VmmChunk) 0; })) { err = "native dense: out of device memory (VMM map)"; return false; }
    cursor_ = off + bytes;
    return true;
}

uint64_t NativeDense::checksum(const void* data, uint64_t bytes) {
    // FNV-1a (offset basis and prime) over 64-bit words, the tail bytes one by one: deterministic, and fast enough for the
    // hand-over (a word per step, not a byte)
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull, i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 1099511628211ull;
    }
    for (; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

bool NativeDense::park(std::string& err) {
    if (!vmm_ || placed_.empty()) { err = "native dense park: the VMM layout is not in use"; return false; }
    if (parked_) return true;
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "native dense park: device sync failed"; return false; }
    // the checksums come from the device's bytes now, one matrix at a time (the host copy is a staging buffer)
    std::vector<uint8_t> host;
    for (Placed& p : placed_) {
        host.resize(p.bytes);
        if (cudaMemcpy(host.data(), range_.base() + p.off, p.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "native dense park: download " + p.tensor; return false;
        }
        p.sum = checksum(host.data(), p.bytes);
    }
    have_sums_ = true;
    // unmap and free the chunks; the addresses stay reserved, so every stored pointer names the same place again
    for (int64_t i = 0; i < range_.chunks(); ++i) {
        if (!range_.mapped(i)) continue;
        const VmmChunk h = range_.unmap(i);
        if (h == 0) { err = "native dense park: unmap failed"; return false; }
        vmm_chunk_free(h);
    }
    parked_ = true;
    return true;
}

bool NativeDense::unpark(std::string& err) {
    if (!vmm_ || placed_.empty()) { err = "native dense unpark: the VMM layout is not in use"; return false; }
    if (!parked_) return true;
    try {
        const uint64_t g = vmm_granularity();
        const int64_t used = (int64_t) ((cursor_ + g - 1) / g);
        if (!range_.map_range(0, used, [] { return (VmmChunk) 0; })) { err = "native dense unpark: out of device memory (VMM map)"; return false; }
        // the bytes come back from the GGUF shards (opened again here; nothing is kept pinned in host RAM between parks)
        std::map<std::string, std::unique_ptr<strata::GgufFile>> files;
        std::vector<uint8_t> host;
        for (const Placed& p : placed_) {
            auto& file = files[p.shard];
            if (!file) file = std::make_unique<strata::GgufFile>(p.shard);
            const strata::TensorInfo* tensor = file->find(p.tensor);
            if (tensor == nullptr) { err = "native dense unpark: tensor missing from " + p.shard + ": " + p.tensor; return false; }
            const uint8_t* src = file->tensor_data(*tensor) + p.byte_offset;
            if (p.packed) {   // the same host repack `load` made (lossless, the same bytes)
                host.resize(p.bytes);
                strata::kernels::native_q8_0_pack_host(src, host.data(), (int) p.ne0, (int) p.ne1);
                src = host.data();
            }
            if (cudaMemcpy(range_.base() + p.off, src, p.bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "native dense unpark: upload " + p.tensor; return false;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) { err = "native dense unpark: device sync failed"; return false; }
    } catch (const std::exception& error) {
        err = std::string("native dense unpark: ") + error.what();
        return false;
    }
    parked_ = false;
    return true;
}

bool NativeDense::verify(std::string& err) const {
    if (!vmm_ || parked_ || !have_sums_) {
        err = "native dense verify: nothing to verify (not the VMM layout, parked, or never parked)";
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) { err = "native dense verify: device sync failed"; return false; }
    std::vector<uint8_t> host;
    for (const Placed& p : placed_) {
        host.resize(p.bytes);
        if (cudaMemcpy(host.data(), range_.base() + p.off, p.bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "native dense verify: download " + p.tensor; return false;
        }
        if (checksum(host.data(), p.bytes) != p.sum) {
            err = "native dense verify: checksum mismatch " + p.tensor + (p.packed ? " (packed copy)" : "");
            return false;
        }
    }
    return true;
}

bool NativeDense::gguf_carries_q8_hc(const std::vector<std::string>& shards) {
    try {
        for (const auto& path : shards) {
            const strata::GgufFile g(path);
            for (const auto& tensor : g.tensors())
                if (tensor.type == 8 && tensor.shape.size() == 2 && hc_q8_name(tensor.name) && !tensor.name.ends_with("_inject.weight")) return true;
        }
    } catch (const std::exception&) {}
    return false;
}

bool NativeDense::hc_q8_requested() { return hc_q8_env(); }

bool NativeDense::add_hc_skip(const std::string& pack_dir, std::set<std::string>& skip) {
    std::FILE* f = std::fopen((pack_dir + "/index.txt").c_str(), "rb");
    if (!f) return false;
    char line[1024], name[256];
    while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || std::sscanf(line, "%255s", name) != 1) continue;
        const std::string n = name;
        if (n.rfind("blk.", 0) == 0 && hc_q8_name(n) && (n.ends_with("_down.weight") || n.ends_with("_up.weight"))) skip.insert(n);
    }
    std::fclose(f);
    return true;
}

const uint16_t* NativeDense::hc_bf16_view(const WeightRef& w, void* stream, int slot, int cls) {
    if (w.data != nullptr) return (const uint16_t*) w.data;
    if (w.hc_q8 == nullptr) return nullptr;
    // the device's scratch (allocated at load, one pair per device): the prompt path and the single-token read run one
    // after the other on a device, and each use is stream-ordered after the previous GEMM that read the slot
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || slot < 0 || slot > 1 || cls < 0 || cls > 1) return nullptr;
    void* buf = g_hc_scratch[dev][cls][slot];
    if (buf == nullptr) return nullptr;
    // the prompt path: the scratch may still be read by a GEMM another stream enqueued (batch serving: several slots' prompts)
    if (cls == 0 && g_hc_ev_set[dev][slot]) cudaStreamWaitEvent((cudaStream_t) stream, g_hc_ev[dev][slot], 0);
    strata::kernels::fused_gr_dequant_q8_0((const uint8_t*) w.hc_q8, (uint16_t*) buf, w.elements / 32, stream);
    return (const uint16_t*) buf;
}

void NativeDense::hc_bf16_release(void* stream, int slot, int cls) {
    int dev = 0;
    if (cls != 0 || slot < 0 || slot > 1 || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 || g_hc_ev[dev][slot] == nullptr) return;
    cudaEventRecord(g_hc_ev[dev][slot], (cudaStream_t) stream);
    g_hc_ev_set[dev][slot] = true;
}
} // namespace strata::core
