// The identity of the model that the learned-state files belong to: the model fingerprint (session_model_fingerprint, the same
// value the other learned files are keyed to) and the model's shape.  The engine sets it once, after the model's files are known and
// before any learned file is loaded or saved.  While it is not known, the learned files are neither loaded nor saved.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::core {

struct LearnedIdentity {
    bool known = false;
    uint64_t fp = 0;          ///< the model fingerprint (session_model_fingerprint)
    int64_t n_layers = 0;     ///< the model's layers (geometry)
    int64_t n_expert = 0;     ///< the model's routed experts per layer (geometry)
    std::string adapter;      ///< the LoRA adapters' digest (lora::adapter_digest); empty when no adapter is loaded
};

/// The process's learned-state identity (one model per process).
inline LearnedIdentity& learned_identity() {
    static LearnedIdentity id;
    return id;
}

inline void learned_identity_set(uint64_t fp, int64_t n_layers, int64_t n_expert, const std::string& adapter = {}) {
    LearnedIdentity& id = learned_identity();
    id.known = true;
    id.fp = fp;
    id.n_layers = n_layers;
    id.n_expert = n_expert;
    id.adapter = adapter;
}

// The shape of the one engine that wrote the files from before the identity was recorded (layer-shadow SLH3, slot-share SSH1, layer-live
// LLH1, the online tuner's old text, layer-skips LSK1): Qwen3.8, 48 layers x 512 experts.  Such a file is imported only for this shape (the
// rule of the LAL1 import, la_load_inst in native_router.cu); any other shape refuses it, and the next save writes the keyed format.
constexpr int64_t kLegacyLayers = 48;
constexpr int64_t kLegacyExperts = 512;

inline bool learned_legacy_shape(const LearnedIdentity& id) {
    return id.known && id.n_layers == kLegacyLayers && id.n_expert == kLegacyExperts;
}

// The first line of a keyed text file: "<kind> fingerprint <hex> layers <n> experts <m>" with the identity in force.  With a
// LoRA adapter loaded, " adapter <digest>" follows, so learned state trained with one adapter is not used without it.
inline std::string learned_key_line(const char* kind) {
    const LearnedIdentity& id = learned_identity();
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) id.fp);
    std::string line = std::string(kind) + " fingerprint " + hex + " layers " + std::to_string((long long) id.n_layers) + " experts " +
                       std::to_string((long long) id.n_expert);
    if (!id.adapter.empty()) line += " adapter " + id.adapter;
    return line + "\n";
}

}  // namespace strata::core
