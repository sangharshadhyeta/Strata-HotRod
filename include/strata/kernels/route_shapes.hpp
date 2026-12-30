// include/strata/kernels/route_shapes.hpp - the (experts, top-k) shapes the route kernels have compiled instances for.
//
// One list, read by the predicates (native_router_topk_supported, route_prior_top10, the verify gates).  The instances
// themselves are the template instantiations written next to each kernel, so adding a pair means adding both.
//
// Two tiers:
//   * pinned:  STRATA_ROUTE_PINNED_SHAPES.  Each pair has its own kernels (512 x 10 and 256 x 8).  These
//              are bit-identical to what they were before the generic tier existed.
//   * generic: every other (experts, k) with 1 <= experts <= kRouteMaxExperts and 1 <= k <= kRouteMaxK.  The plain routing and
//              combine run the runtime-k code (router_top10, route_kernel with a run-time K, the generic combine, the generic
//              route prior).  The features that need their own kernel instances (the stand-ins: any k, route_resident_k_supported; the
//              mask, post, look-ahead, MTP zero-copy: the pinned pairs; the loop records: k 10 / 8, route_k_supported) are switched
//              off for a generic shape with a note (route_shape_off_note / the start-up notes), not refused.
#pragma once

namespace strata::kernels {

/// The compiled (experts, top-k) pairs: X(experts, k), one per line.
#define STRATA_ROUTE_PINNED_SHAPES(X) X(512, 10) X(256, 8)

/// The most routed experts per layer any path accepts (the router's warp layout: 16 values per lane at 512).
inline constexpr int kRouteMaxExperts = 512;
/// The most experts a token takes on any path (the window tables hold MAXT x kRouteMaxK entries, expert_source.cpp).
inline constexpr int kRouteMaxK = 16;

#define STRATA_ROUTE_PIN_MATCH(E, K) (n_expert == (E) && k == (K)) ||
/// True for a pinned pair (the instance list above).
constexpr bool route_shape_pinned(int n_expert, int k) {
    return STRATA_ROUTE_PINNED_SHAPES(STRATA_ROUTE_PIN_MATCH) false;
}
#undef STRATA_ROUTE_PIN_MATCH

/// True for any shape the generic path runs (pinned pairs included).
constexpr bool route_shape_generic(int n_expert, int k) {
    return n_expert >= 1 && n_expert <= kRouteMaxExperts && k >= 1 && k <= kRouteMaxK && n_expert >= k;
}

}  // namespace strata::kernels
