// include/strata/kernels/proj_lora.hpp - run-time apply of user LoRA adapters (--lora PATH[:SCALE]), CUDA only.
//
// A user adapter is keyed by (layer, target) with NO pass index: its pair applies on every visit of that layer, the
// loop's passes included.  It sits beside the loop adapter's own table (LoopAdapter::lora, keyed by pass, layer and
// target), which is not changed.  Both are additive on the same projection: the loop's pair first (at its call), then
// the user pairs in the order the adapters were given.
//
// The device buffers are allocated and uploaded once, in proj_lora_load (before the first decode), and never change
// address, so the hooks can run inside a recorded CUDA graph.  The scale (adapter scale * alpha / rank, or alpha /
// sqrt(rank) with use_rslora, times the run's own scale) is folded into B on upload: b_eff = scale * B.
//
// With no adapter loaded, every entry point below returns before it launches anything (proj_lora_active() is false).
#pragma once

#include "strata/kernels/loop_adapter.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace strata::lora {
struct Adapter;
}

namespace strata::kernels {

/// The scratch slot a call uses: slots are separate buffers, so two streams that run at the same time never share one.
/// Main is the verify / prefill stream; Shared is the shared expert's side stream; Side is the QSA query branch.
enum ProjLoraSlot : int { kProjLoraSlotMain = 0, kProjLoraSlotShared = 1, kProjLoraSlotSide = 2, kProjLoraSlots = 3 };

/// One adapter to load: its parsed pairs (lora_adapter.hpp), and the run's own scale for it (spec scale * --lora-scale).
struct ProjLoraSource {
    std::string label;                             ///< the path as given (for the report)
    const strata::lora::Adapter* adapter = nullptr;
    float scale = 1.0f;
};

/// What was loaded for one adapter (generate.cpp prints one line per adapter).
struct ProjLoraReport {
    std::string label;
    int64_t rank = 0;         ///< the adapter's largest r (a GGUF may mix ranks; each pair keeps its own)
    float scale = 0.0f;       ///< the folded scale: run scale * alpha / r (or / sqrt(r))
    int projections = 0;      ///< adapted (layer, target) pairs
    double device_mib = 0.0;  ///< the device bytes of its A and B_eff, in MiB
};

/// Loads every source onto the current CUDA device, for a model of `n_layers` layers.  Refused (false, err set, nothing kept):
/// a base name that does not map to a dense projection, the router, a layer past n_layers, a shape that does not match its
/// pair, a rank above 512, a non-finite value, or a CUDA failure.  The adapters' host arrays are read, not kept.
bool proj_lora_load(const std::vector<ProjLoraSource>& sources, int64_t n_layers, std::vector<ProjLoraReport>& report,
                    std::string& err);

/// Frees the device buffers and the scratch; the registry is empty afterwards.
void proj_lora_free();

/// True when at least one user pair is loaded.  Every hook checks this first.
bool proj_lora_active();
/// True when a user pair is on (layer, target).
bool proj_lora_has(int64_t layer, LoopTarget target);
/// True when a user pair is on (any layer, target): the verify window sizes its GDN a/b scratch by it.
bool proj_lora_has_any_layer(LoopTarget target);
/// Any of the GDN projections (qkv, z, a, b, out), and the a / b pair alone, on this layer.
bool proj_lora_has_gdn(int64_t layer);
bool proj_lora_has_ab(int64_t layer);
/// Any of the QSA projections (q, k, v, o) on this layer.
bool proj_lora_has_qsa(int64_t layer);
/// Any of the shared expert's gate, up, down on this layer.
bool proj_lora_has_sh(int64_t layer);

/// y += scale * B (A x) for each user pair on (layer, target), in load order, for n_tok f32 rows on `stream` (cudaStream_t).
/// `slot` picks the scratch (ProjLoraSlot).  Returns without a launch when no pair is on (layer, target).
void proj_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, LoopTarget target, int n_tok, void* stream,
                   int slot);
/// The same on FP16 activations.
void proj_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, LoopTarget target, int n_tok,
                       void* stream, int slot);

/// The projection a base weight name maps to: "blk.<L>.<ggml>.weight" with ggml one of attn_qkv, attn_gate, ssm_alpha,
/// ssm_beta, ssm_out, attn_q, attn_k, attn_v, attn_output, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp.  False for any other.
bool proj_lora_target_of(const std::string& base, int64_t& layer, LoopTarget& target);

}  // namespace strata::kernels
