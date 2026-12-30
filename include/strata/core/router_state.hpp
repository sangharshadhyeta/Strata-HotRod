// include/strata/core/router_state.hpp - the stateful router term's state (STRATA_ROUTER_STATE, opt-in; docs/qdh-proposals/controller_notes.md §G).
// Host reference only: no CUDA, no globals.  The device buffer and its update kernel mirror this arithmetic (not built yet, see §G hooks).
//
// State: s[l][e] = a decayed record of the layer's committed picks.  Each committed row of the window updates every layer once:
//   s[l][e] <- decay * s[l][e] + (1 if e is one of the row's k picks at layer l, else 0)
// Rows are applied in row order; a row is committed only when the window kept it (the caller decides).
//
// Term: logits' = logits + weight * f, applied to the SELECTION score only (the weights stay the router's).  With weight == 0 the add is
// skipped entirely (route_term_apply returns the logit bit for bit), so a zero weight never changes a pick (METHOD §0 rule 4).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

struct RouterState {
    int n_layers = 0;
    int n_expert = 0;
    int k = 0;              ///< picks per row (the route's top-k)
    float decay = 0.0f;     ///< in [0, 1): 0 keeps only the last row's picks
    std::vector<float> s;   ///< [n_layers][n_expert], row-major
    bool on = false;        ///< false until router_state_init succeeds
};

/// Shape and decay checks, then zeroed state.  Throws std::invalid_argument for a bad shape or decay.
inline void router_state_init(RouterState& st, int n_layers, int n_expert, int k, float decay) {
    if (n_layers < 1 || n_expert < 1 || k < 1 || k > n_expert)
        throw std::invalid_argument("router_state_init: need layers >= 1, experts >= 1 and 1 <= k <= experts");
    if (!(decay >= 0.0f && decay < 1.0f))
        throw std::invalid_argument("router_state_init: decay must be in [0, 1)");
    st.n_layers = n_layers;
    st.n_expert = n_expert;
    st.k = k;
    st.decay = decay;
    st.s.assign((std::size_t) n_layers * (std::size_t) n_expert, 0.0f);
    st.on = true;
}

/// One committed row at one layer: decay the layer's record, then add 1 for each of the row's k picks.
/// `ids` are the row's k picks in rank order.  An id outside [0, n_expert) throws (the router never writes one).
/// Returns false (and changes nothing) if the state is off or the layer is out of range.
inline bool router_state_commit(RouterState& st, int layer, const int32_t* ids) {
    if (!st.on || layer < 0 || layer >= st.n_layers || ids == nullptr) return false;
    for (int r = 0; r < st.k; ++r)
        if (ids[r] < 0 || ids[r] >= st.n_expert)
            throw std::invalid_argument("router_state_commit: pick " + std::to_string(ids[r]) + " is outside [0, " + std::to_string(st.n_expert) + ")");
    float* row = st.s.data() + (std::size_t) layer * (std::size_t) st.n_expert;
    for (int e = 0; e < st.n_expert; ++e) row[e] *= st.decay;
    for (int r = 0; r < st.k; ++r) row[ids[r]] += 1.0f;
    return true;
}

/// The state value the term reads for (layer, expert).  0 when the state is off.
inline float router_state_value(const RouterState& st, int layer, int expert) {
    if (!st.on || layer < 0 || layer >= st.n_layers || expert < 0 || expert >= st.n_expert) return 0.0f;
    return st.s[(std::size_t) layer * (std::size_t) st.n_expert + (std::size_t) expert];
}

/// The additive term on one selection score.  weight == 0 returns the logit unchanged (no add, so the bits are the router's own).
inline float route_term_apply(float logit, float term, float weight) {
    return weight == 0.0f ? logit : logit + weight * term;
}

}  // namespace strata::core
