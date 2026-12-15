// include/strata/core/geometry.hpp - the model's geometry: one struct for the shape a model file declares and
// the shape the kernels are compiled for.
//
// A model file's geometry is read from its own metadata (`strata::read_geometry`, gguf_reader.hpp), and the
// engine passes that struct everywhere it needs a dimension.  The CUDA/HIP kernels still fix most of these
// numbers at compile time (`constexpr int N = 2560` and the like); `kCompiledGeometry` is that shape, written
// once, and each kernel that pins a number `static_assert`s it against this struct.  So a kernel and this file
// cannot drift apart without the build failing, and a model file of another shape is refused at load with the
// metadata key that differs (`strata::geometry_unsupported`) instead of mis-running.
//
// Dependency-free on purpose: the kernels include it.
#pragma once

#include "strata/artifact/model_family.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::core {

/// Every field is a number a kernel depends on, so a change to the compiled values is a change to a kernel
/// contract and not a tuning knob.  The defaults are Qwen3.8-Flash-Next's (qwen4exp), the shape the kernels
/// are compiled for; the GGUF key each field is read from is named beside it.
struct ModelGeometry {
    int64_t n_embd = 2560;          ///< embedding_length
    int64_t n_layers = 48;          ///< block_count (the trunk; an in-file MTP block is counted in n_mtp_layers)
    int64_t qsa_interval = 4;       ///< full_attention_interval: every 4th layer is full attention, 3, 7, ... 47
    int64_t n_vocab = 248320;       ///< the length of tokenizer.ggml.tokens
    double rms_eps = 1e-6;          ///< attention.layer_norm_rms_epsilon

    // GDN (36 layers)
    int64_t ssm_state_size = 128;        ///< ssm.state_size: the key head width, and the value head width
    int64_t ssm_k_heads = 16;            ///< ssm.group_count
    int64_t ssm_v_heads = 48;            ///< ssm.time_step_rank
    int64_t ssm_d_conv = 4;              ///< ssm.conv_kernel
    int64_t ssm_conv_channels = 10240;   ///< 2*128*16 + 128*48, derived
    int64_t ssm_value_dim = 6144;        ///< ssm.inner_size, 128 * 48

    // QSA (12 layers)
    int64_t n_head = 24;            ///< attention.head_count
    int64_t n_head_kv = 2;          ///< attention.head_count_kv
    int64_t head_dim = 256;         ///< attention.key_length (= attention.value_length)
    int64_t n_rot = 64;             ///< rope.dimension_count: the rotated slice of head_dim and of idx_key_dim
    int64_t idx_q_heads = 4;        ///< attention.indexer.head_count
    int64_t idx_key_dim = 128;      ///< attention.indexer.key_length
    int64_t idx_block = 4;          ///< the non-zero attention.compress_ratios entry: one pooled key per 4 cells
    int64_t idx_top_k = 2048;       ///< attention.indexer.top_k: cells of selection budget

    // gated residual, on every layer
    int64_t hc = 4;                 ///< hyper_connection.count
    int64_t hc_lr = 320;            ///< hyper_connection.low_rank

    // MoE, on every layer
    int64_t n_expert = 512;         ///< expert_count; pruned variants (GSQ-RCO Coder) ship fewer
    int64_t n_expert_used = 10;     ///< expert_used_count
    int64_t n_ff = 640;             ///< expert_feed_forward_length (= expert_shared_feed_forward_length)

    // appended for the model families (Qwen3.6 = qwen35moe); the defaults keep Flash-Next's values
    int64_t n_ff_shexp = 640;       ///< the shared expert's FFN width (qwen4exp: equal to n_ff, read_geometry checks)
    ModelFamily family = ModelFamily::Qwen4Exp;
    int64_t n_mtp_layers = 0;       ///< MTP blocks inside the model file, after the trunk (qwen35moe: blk.40)
    /// The <|image_pad|> token id the picture path places rows at: `qwen4exp.ple.image_token_id` (248056 in both
    /// published qwen4exp files).  -1: the file names none, and pictures are refused.
    int64_t image_token_id = -1;

    constexpr bool has_indexer() const { return idx_q_heads > 0; }              ///< false: dense attention only
    constexpr bool has_hyper_connections() const { return hc > 0; }             ///< false: plain pre-norm residual
    constexpr int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    constexpr int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    constexpr int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// The shape the kernels are compiled for.  A kernel that fixes a dimension at compile time asserts it here.
/// This is Qwen3.8-Flash-Next (GeometryId::Qwen38FlashNext); kernels that take their shape at run time read the
/// active model's ModelGeometry instead.
inline constexpr ModelGeometry kCompiledGeometry{};

/// The second geometry this build can run: Qwen4-35B-A3B (qwen4exp, 40 trunk layers, 256 experts / 8 used, a
/// 2048-wide residual, GDN with 32 value heads).  Its MTP block is not part of the trunk: `n_mtp_layers` is 0
/// here, and the file's own nextn count is not compared (the no-MTP path skips that block).  Kernels that are not
/// yet parametric still assert against kCompiledGeometry, so a Qwen4 load is only as correct as the kernels it
/// reaches: see the layer and expert checks in the loader.
inline constexpr ModelGeometry kQwen4Geometry = [] {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.qsa_interval = 4;
    g.n_vocab = 248320;
    g.rms_eps = 1e-6;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_value_dim = 4096;
    g.ssm_conv_channels = 2 * 128 * 16 + 4096;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.n_rot = 64;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.idx_block = 4;
    g.idx_top_k = 2048;
    g.hc = 4;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_expert_used = 8;
    g.n_ff = 512;
    g.n_ff_shexp = 512;
    g.family = ModelFamily::Qwen4Exp;
    g.n_mtp_layers = 0;
    return g;
}();

/// The geometries this build runs.  The index is the GeometryId value, so a kernel or a tool that holds an id
/// reads its shape with `supported_geometry(id)`.
enum class GeometryId : uint8_t {
    Qwen38FlashNext = 0,   ///< kCompiledGeometry: the kernels' compiled shape
    Qwen4_35BA3B = 1,      ///< kQwen4Geometry
};
inline constexpr int kSupportedGeometryCount = 2;
inline constexpr const char* kSupportedGeometryNames[kSupportedGeometryCount] = {"Qwen3.8-Flash-Next",
                                                                                  "Qwen4-35B-A3B"};
inline constexpr ModelGeometry kSupportedGeometries[kSupportedGeometryCount] = {kCompiledGeometry, kQwen4Geometry};

/// The full ModelGeometry of a supported geometry.
inline constexpr const ModelGeometry& supported_geometry(GeometryId id) { return kSupportedGeometries[(int) id]; }
/// The printed name of a supported geometry.
inline constexpr const char* supported_geometry_name(GeometryId id) { return kSupportedGeometryNames[(int) id]; }

/// The largest shape the build's compile-time arrays hold (the maximum of the supported geometries).  A run-time
/// geometry above these is refused at load, so an array sized from them never overflows.
inline constexpr int64_t kBuildMaxLayers = 48;
inline constexpr int64_t kBuildMaxExperts = 512;

/// One shape field the guard compares: the GGUF key (without its "<arch>." prefix) and the member it fills.
struct GeometryField {
    const char* key;
    int64_t ModelGeometry::*field;
};

/// The integer fields every supported geometry must match exactly: the trunk (attention, GDN, residual, indexer).  The
/// depth (block_count) and the expert FFN width (expert_feed_forward_length) are not here: they are checked limits,
/// `geometry_limit_refusal`.  The expert count, the top-k, the MTP count and the vocabulary are left out too: they are
/// run-time sizes or follow from the tensors.
inline constexpr GeometryField kShapeFields[] = {
    {"embedding_length", &ModelGeometry::n_embd},
    {"full_attention_interval", &ModelGeometry::qsa_interval},
    {"ssm.state_size", &ModelGeometry::ssm_state_size},
    {"ssm.group_count", &ModelGeometry::ssm_k_heads},
    {"ssm.time_step_rank", &ModelGeometry::ssm_v_heads},
    {"ssm.conv_kernel", &ModelGeometry::ssm_d_conv},
    {"ssm.inner_size", &ModelGeometry::ssm_value_dim},
    {"attention.head_count", &ModelGeometry::n_head},
    {"attention.head_count_kv", &ModelGeometry::n_head_kv},
    {"attention.key_length", &ModelGeometry::head_dim},
    {"rope.dimension_count", &ModelGeometry::n_rot},
    {"attention.indexer.head_count", &ModelGeometry::idx_q_heads},
    {"attention.indexer.key_length", &ModelGeometry::idx_key_dim},
    {"attention.compress_ratios", &ModelGeometry::idx_block},
    {"attention.indexer.top_k", &ModelGeometry::idx_top_k},
    {"hyper_connection.count", &ModelGeometry::hc},
    {"hyper_connection.low_rank", &ModelGeometry::hc_lr},
};

/// Result of `match_supported_geometry`.  When `ok` is false, `key`/`got`/`want` name the first differing field of
/// the supported geometry that agrees with `g` on the longest run of fields (the closest one), so the refusal names
/// one thing to fix.  `eps` is set when that field is the RMS epsilon (then `got_eps`/`want_eps` carry the values).
struct GeometryMatch {
    bool ok = false;
    GeometryId id = GeometryId::Qwen38FlashNext;
    const char* key = nullptr;
    int64_t got = 0, want = 0;
    bool eps = false;
    double got_eps = 0, want_eps = 0;
};

/// Compares `g` with every supported geometry: all of kShapeFields, then the RMS epsilon at f32 precision.
inline GeometryMatch match_supported_geometry(const ModelGeometry& g) {
    constexpr int n = (int) (sizeof kShapeFields / sizeof kShapeFields[0]);
    GeometryMatch best;
    int best_reach = -1;
    for (int i = 0; i < kSupportedGeometryCount; ++i) {
        const ModelGeometry& c = kSupportedGeometries[i];
        int at = 0;
        while (at < n && g.*kShapeFields[at].field == c.*kShapeFields[at].field) ++at;
        if (at == n) {
            // the norm kernels take one constant; the files carry it as an f32, so compare at that precision
            const double tol = 1e-6 * c.rms_eps;
            if (g.rms_eps - c.rms_eps <= tol && c.rms_eps - g.rms_eps <= tol) {
                GeometryMatch m;
                m.ok = true;
                m.id = (GeometryId) i;
                return m;
            }
        }
        // the closest entry: the one that agrees on the longest run of fields (the epsilon is the last)
        if (at > best_reach) {
            best_reach = at;
            best = GeometryMatch{};
            best.id = (GeometryId) i;
            if (at < n) {
                best.key = kShapeFields[at].key;
                best.got = g.*kShapeFields[at].field;
                best.want = c.*kShapeFields[at].field;
            } else {
                best.key = "attention.layer_norm_rms_epsilon";
                best.eps = true;
                best.got_eps = g.rms_eps;
                best.want_eps = c.rms_eps;
            }
        }
    }
    return best;
}

/// The expert-FFN alignment the parametric expert and shared-expert kernels need: the hidden row (n_ff values) is cut into
/// 32-value blocks (the q8_1 activation of the down projection, the Q8_0 / IQ4_NL down rows, native_expert_grouped's
/// `n_ff % 32` check).  K-quant down rows need whole 256-value superblocks on top of this; that depends on the layer's
/// down type, so the per-layer start-up check (generate.cpp, native_expert_supported: `n_ff % d_qk`) refuses it there.
inline constexpr int64_t kExpertFfnAlign = 32;

/// The depth, expert-count and expert-FFN-width limits: the checked values that are not table entries.  Call it after
/// `match_supported_geometry` (the trunk), so a trunk mismatch is named first.  When `g` breaks a limit, writes the
/// refusal (the GGUF key, the value, and the bound it breaks) into `buf` and returns true; else returns false.
inline bool geometry_limit_refusal(const ModelGeometry& g, char* buf, std::size_t cap) {
    if (g.n_layers < 1 || g.n_layers > kBuildMaxLayers) {
        std::snprintf(buf, cap, "qwen4exp.block_count gives %lld trunk layers, this build holds 1..%lld (kBuildMaxLayers)",
                      (long long) g.n_layers, (long long) kBuildMaxLayers);
        return true;
    }
    // the layers come in groups of qsa_interval (one full attention layer per group), so a count that is not a multiple
    // ends in a partial group.  (qsa_interval >= 1 here: the trunk match checked it.)
    if (g.qsa_interval >= 1 && g.n_layers % g.qsa_interval) {
        std::snprintf(buf, cap, "qwen4exp.block_count gives %lld trunk layers, not a multiple of full_attention_interval (%lld)",
                      (long long) g.n_layers, (long long) g.qsa_interval);
        return true;
    }
    if (g.n_expert < 1 || g.n_expert > kBuildMaxExperts) {
        std::snprintf(buf, cap, "qwen4exp.expert_count = %lld, this build holds 1..%lld (kBuildMaxExperts)",
                      (long long) g.n_expert, (long long) kBuildMaxExperts);
        return true;
    }
    if (g.n_ff < kExpertFfnAlign || g.n_ff % kExpertFfnAlign != 0) {
        std::snprintf(buf, cap, "qwen4exp.expert_feed_forward_length = %lld, the expert kernels take a positive multiple of %lld "
                      "(the 32-value blocks of an expert's hidden row)", (long long) g.n_ff, (long long) kExpertFfnAlign);
        return true;
    }
    if (g.n_ff_shexp != g.n_ff) {   // read_geometry checks the file; a caller that builds a geometry by hand is checked here too
        std::snprintf(buf, cap, "qwen4exp.expert_shared_feed_forward_length = %lld and expert_feed_forward_length = %lld: "
                      "the shared expert is read with the routed experts' width", (long long) g.n_ff_shexp, (long long) g.n_ff);
        return true;
    }
    return false;
}

/// The block geometry of a ggml type an expert's matrix can carry: elements per block and bytes per block.  These are
/// tools/gguf_reader.py's BLOCK_GEOMETRY (the packer's table) for the types an expert has been packed in; 42 is Q2_0
/// (the canonical pack's 2-bit blocks).  False for a type this table does not carry: the caller refuses rather than
/// guess a size.
inline bool ggml_block_geometry(uint32_t type, int64_t& elems, int64_t& bytes) {
    switch (type) {
        case 0:  elems = 1;   bytes = 4;   return true;    // F32
        case 1:  elems = 1;   bytes = 2;   return true;    // F16
        case 30: elems = 1;   bytes = 2;   return true;    // BF16
        case 8:  elems = 32;  bytes = 34;  return true;    // Q8_0
        case 20: elems = 32;  bytes = 18;  return true;    // IQ4_NL
        case 10: elems = 256; bytes = 84;  return true;    // Q2_K
        case 11: elems = 256; bytes = 110; return true;    // Q3_K
        case 12: elems = 256; bytes = 144; return true;    // Q4_K
        case 13: elems = 256; bytes = 176; return true;    // Q5_K
        case 14: elems = 256; bytes = 210; return true;    // Q6_K
        case 21: elems = 256; bytes = 110; return true;    // IQ3_S
        case 42: elems = 64;  bytes = 18;  return true;    // Q2_0
        default: return false;
    }
}

/// The bytes of ONE expert's blob for a model of width `n_embd` and expert width `n_ff`, from the three matrices' quant
/// types: gate and up are [n_embd, n_ff], down is [n_ff, n_embd] (dim 0 contiguous).  Each matrix is its element count
/// over the block size times the block bytes, as the packer sizes it.  Qwen3.8's canonical pack (Q2_0 throughout) gives
/// kCanonicalExpertBlockBytes; Qwen4-35B-A3B's Q4_K gate/up and Q5_K down give 1,900,544 B.  False when a type is not in
/// the table or a row does not fill whole blocks.
inline bool expert_blob_bytes(int64_t n_embd, int64_t n_ff, uint32_t gate, uint32_t up, uint32_t down, uint64_t& out) {
    int64_t ge = 0, gb = 0, ue = 0, ub = 0, de = 0, db = 0;
    if (!ggml_block_geometry(gate, ge, gb) || !ggml_block_geometry(up, ue, ub) || !ggml_block_geometry(down, de, db))
        return false;
    if (n_embd <= 0 || n_ff <= 0 || n_embd % ge || n_embd % ue || n_ff % de) return false;
    // gate and up run along n_embd, down along n_ff; each matrix holds n_embd * n_ff elements
    const int64_t elems = n_embd * n_ff;
    out = (uint64_t) (elems / ge * gb) + (uint64_t) (elems / ue * ub) + (uint64_t) (elems / de * db);
    return true;
}
/// The canonical pack's expert blob (architecture 3.2): 3 x (2560 x 640 Q2_0), 1,382,400 B.
inline constexpr uint64_t kCanonicalExpertBlockBytes = 1382400;

/// True for the full-attention layers.  `docs/semantics.md` gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and `read_geometry` checks that the two agree.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

// Every supported shape must fit the build's arrays, and its GDN channel count must be the derived one.
static_assert(kCompiledGeometry.ssm_conv_channels ==
              2 * kCompiledGeometry.ssm_state_size * kCompiledGeometry.ssm_k_heads + kCompiledGeometry.ssm_value_dim,
              "Qwen3.8 GDN conv channels");
static_assert(kQwen4Geometry.ssm_conv_channels ==
              2 * kQwen4Geometry.ssm_state_size * kQwen4Geometry.ssm_k_heads + kQwen4Geometry.ssm_value_dim,
              "Qwen4 GDN conv channels");
static_assert(kCompiledGeometry.n_layers <= kBuildMaxLayers && kQwen4Geometry.n_layers <= kBuildMaxLayers,
              "a supported geometry has more layers than the build holds");
static_assert(kCompiledGeometry.n_expert <= kBuildMaxExperts && kQwen4Geometry.n_expert <= kBuildMaxExperts,
              "a supported geometry has more experts than the build holds");

}  // namespace strata::core
