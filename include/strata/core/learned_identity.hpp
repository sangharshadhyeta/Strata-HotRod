// The identity of the model that the learned-state files belong to: the model fingerprint (session_model_fingerprint, the same
// value the other learned files are keyed to) and the model's shape.  The engine sets it once, after the model's files are known and
// before any learned file is loaded or saved.  While it is not known, the learned files are neither loaded nor saved.
#pragma once

#include <cstdint>

namespace strata::core {

struct LearnedIdentity {
    bool known = false;
    uint64_t fp = 0;          ///< the model fingerprint (session_model_fingerprint)
    int64_t n_layers = 0;     ///< the model's layers (geometry)
    int64_t n_expert = 0;     ///< the model's routed experts per layer (geometry)
};

/// The process's learned-state identity (one model per process).
inline LearnedIdentity& learned_identity() {
    static LearnedIdentity id;
    return id;
}

inline void learned_identity_set(uint64_t fp, int64_t n_layers, int64_t n_expert) {
    LearnedIdentity& id = learned_identity();
    id.known = true;
    id.fp = fp;
    id.n_layers = n_layers;
    id.n_expert = n_expert;
}

}  // namespace strata::core
