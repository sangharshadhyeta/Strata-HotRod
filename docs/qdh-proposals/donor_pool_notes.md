# QDH phase 2: the donor pool (spec v3, `pick router`)

Status: written and committed, NOT compiled and NOT run (this session could not build or touch the GPU). The
Python writer and reader are tested (`tools/qdh/test_row_specs_v3.py`, 27 tests). The C++ is unverified.

## Design (the tiering)

The donor's specialised experts must not take VRAM. A pool row therefore keeps NO expert on the device. Per
window, at the row's host layer l:

1. pre_launch (captured, router stage, before the doorbell): `qdh_row_pre` computes q = fwd(x), the donor router
   and the top-K picks on the device; q, the picks, the weights and the skip flags are copied D2H into pinned host
   buffers, in stream order.
2. host_hop (host, after the layer's doorbell wait, before the layer's pool call): for each non-skipped token and
   each pick with weight > 0, the expert's RAW NATIVE BLOB is looked up in the RAM tier.
   - hit: computed on the CPU with the engine's native expert kernel (`native_quant_act` of q, then
     `ExpertPool::run_split_multi_native` on the blob, MAXT tokens per job); the weighted sum goes to the pinned
     `ye` buffer.
   - miss: not computed in this window; its pick contributes nothing; the expert is queued for a background read
     from the pack, so a later window can hit.
3. post_launch (captured, after the combine): ye is copied H2D (after the doorbell wait, in stream order), then
   `qdh_row_post` computes y = bwd(ye) and adds g * (y - routed) to the combined row (skip flags honoured).

Expected cost: the CPU compute of one expert of about 60 us (the engine's measured CPU expert) per distinct
hit expert of the window, run inside the window while the GPU waits on the doorbell. Per layer with one token
that is about 60 us; with five tokens routed to five different experts about 0.3 ms per layer on the critical
path (this is host time the window already spends on its own CPU experts; not measured here).

## Reuse versus new (the engine's machinery first)

| piece | what | status |
|---|---|---|
| CPU expert compute | `ExpertPool::run_split_multi_native`, `ExpertJobMulti`, `native_quant_act` (`src/kernels/cpu/pool.cpp`, `native_expert.hpp:45`) | reused |
| host hop point | the window's doorbell wait and pool call (`verify.cpp` `Verifier::run` and `service`, `qdh_host_hop`) | reused (same point where CPU misses are computed) |
| result to GPU | pinned buffer + stream-ordered copy + captured post (as the doorbell's `m_x_` / `h_ymiss_` path) | reused pattern |
| the row's maps, router, add | `qdh_row_apply` pieces split into `qdh_row_pre` / `qdh_row_post` | extended |
| expert blobs from the pack | `QdhRow::read_blob` (three slices, native order, `qdh/row.cpp`) | new, small: the row keeps its own pack reader |
| RAM tier with LRU and read thread | `DonorTier` (`src/qdh/donor_tier.cpp`) | **PLACEHOLDER**, see below |
| stand-in rank rule (ranks 3-7), STRATA_ROUTE_WMAX, learned error budget | `native_route_resident` (`verify.cpp`), `standin_wmax_default` (`native_router.hpp:79`), `RouteCfg` | **NOT applied** to donor picks (see below) |

### Placeholder: DonorTier

The engine has the mechanism that should replace it: `FileExpertSource` (`include/strata/core/expert_source.hpp:876`)
with `resident_blob(layer, expert)` (`:1096`, the RAM copy, "not counted as a read") and `prefetch(layer, experts,
n)` (`:1202`, the read threads; `src/core/expert_source.cpp:1946`), plus the swap / exchange rounds that move
experts in and out of that RAM copy (`STRATA_RAM_ADAPT`, `expert_source.hpp` near `:1090`). It was not used
because its RAM copy is a pinned complement fixed at pin time, and its per-expert policy is driven by those rounds,
which this change does not drive. Replacing DonorTier with it means: open a FileExpertSource on the donor pack
(as `make_shadow_eval` does, `verify.cpp` near the shadow code), give it the donor budget, use resident_blob for
hits and prefetch for misses, and call its exchange rounds from the window. The placeholder keeps the same
interface (get / request / stats), so the swap is local to donor_tier.* and host_hop.

### Not applied: the stand-in rule

The brief asked that donor picks obey the stand-in rule: only ranks 3-7 (ranks 1-2 exact), only picks with router
weight below STRATA_ROUTE_WMAX (default 0.099 on a top-8 router, `native_router.hpp:79`), with the learned error
budget. The current row is additive: it adds g * (donor-expert output) for every pick. The stand-in rule decides
which HOST pick is replaced by a substitute; wiring the donor as such a substitute needs the host's per-rank ids and
weights changed before the combine (`native_route_resident`, `verify.cpp`), which this change does not do.
Until then donor picks are not gated by rank or weight, and that is a deviation from the brief.

## Spec format (v3)

- A file with no `row` line is ONE row: the v2 format, unchanged (same keys, checks and messages).
- Blocks separated by a line `row` are the rows of a v3 spec. Two rows on one host layer are refused.
- Pool keys (only with `pick router`): `pick router`, `topk N` (default 1), `pool_ram_mib N` (RAM tier budget,
  default 512; the largest value over the pool rows, one tier shared by the rows), `min_prob P` (default 0: a token
  whose top pick has p < P is skipped), `scale router` (softmax weights; absent: unit weights).
- `pick fixed` is the v2 default. The v2 router keys are refused in a pool row.
- The prompt path (`load_spec`, prefill) takes one v2 row; a pool row or several rows are refused there.

Example (the five fitted pairs, `row_specs.py --pool-v3 PATH`): blocks for host 0/1/2/4/14 -> donor 0/1/2/5/22,
each `pick router`, `topk 1`, `pool_ram_mib 512`, `weight 0.1`, the donor pack and GGUF names, and the six map files
(`align1/maps/aXX_bYY_*.npy`). The fitted pairs are the best fit per host layer in `align1/report.json` (fwd
test_r2 0.49, 0.35, 0.29, 0.25, 0.23). The brief's `a04_b04` and `a14_b14` do not exist: host 4 maps to donors
5/6/7, host 14 to donor 22 only.

## Counters

The existing per-request line is unchanged. A pool row adds one cumulative line since open: picks (weight > 0),
RAM hits, misses (not computed), rows skipped (min_prob), SSD reads, bytes read, read failures, blobs dropped
(larger than the budget), and the tier's use.

## Unset path

With STRATA_QDH_ROW unset nothing is opened, allocated, started or launched; g_qdh_decs stays empty and no tier
thread exists. A v2 row runs the same calls as before: its pre/post/hop are not used; the kernel's changes are a
null guard (slot_of) and the new kernels, not called. Pool-only host buffers exist only for pool rows.

## Memory

- VRAM for a pool row: maps, router (2 NE Q bytes), scratch for max_t rows, the skip flags. No expert.
- Pinned host (not VRAM): q and ye [max_t][Q] floats each, picks and weights [max_t][K], skip flags.
- RAM tier: pool_ram_mib, one shared budget (LRU, raw native blobs, about 4-5 MB each for the Qwen3.8 donor).

## Not done / unsure

- Not compiled, not run, not measured. Nothing is proven; the first build will show compile errors.
- The placeholder tier (above) and the missing stand-in rule (above).
- Batch and slot paths (`run_slot_rows`, `batch_poll`) do not run the row's device part (the batch capture never
  applied the row), so pool rows are inert there. The host hop is called only from the window path.
- Ordering: pre's copies land before the doorbell is seen (same stream, same mechanism as the doorbell's own
  copies). post's H2D copy reads pinned ye after the doorbell wait. This relies on the host writing ye before
  it releases the doorbell; the release path of the pool call is not changed.
- The host hop must run for every layer that the GPU pre-stage ran for. The zero-doorbell graph is disabled
  while a pool row is open (capture-time gate in `Verifier` record, near `all_resident_`); if a window still
  takes a path that skips the doorbell for a pool layer, post reads a stale ye (wrong output, not a crash).
- A read failure in the background turns that pick into a miss and prints one line; it does not turn the row off.
- Donor blob reads use the pack's native offsets per role (`native_experts.txt`), read by QdhRow; `donor_native`
  is needed for packs whose lines have no shard column.

## Design points for later: learned choices

Fixed by hand or by a rule today, each a place a learned choice could replace it:

1. Which host layers get a row: the spec (five fitted pairs). Learned: a per-layer gate on the token's state.
2. Which donor layer a host layer maps to: the align fit. Learned: the map or the donor layer chosen from outcomes.
3. Which donor experts are picked: the donor's own router top-K, unchanged. Learned: a router trained on the host's
   hidden state, or a re-ranking of the donor's picks.
4. The weight: `weight` (hand value), or the router softmax (`scale router`), or unit. Learned: a per-token weight.
5. Which blobs stay in the RAM tier: LRU by recent picks. Learned: residency from predicted use (the placeholder
   would be replaced by the engine's residency policy, see DonorTier above).
6. Which ranks may take a donor pick: not gated (see "Not applied"). Learned or fixed: the stand-in rank rule and
   STRATA_ROUTE_WMAX, and the learned error budget.

## Files

- `src/qdh/row.cpp`: `known_key`, `parse_row`, `load_spec_rows`, `load_spec`; `QdhRow::read_blob`, `native_format`;
  `dequant_blob` (used by v2 `dense_expert`).
- `include/strata/qdh/row.hpp`: `RowSpec` pool fields (`pool`, `pool_ram_mib`, `min_prob`).
- `include/strata/qdh/donor_tier.hpp`, `src/qdh/donor_tier.cpp`: the placeholder RAM tier and its reader thread.
- `src/qdh/row_decode.cpp`, `include/strata/qdh/row_decode.hpp`: `DecodeRow::open` (pool branch), `pre_launch`,
  `host_hop`, `post_launch`, `report`; `qdh_set_host_pool`.
- `src/kernels/cuda/qdh_row_apply.cu`, `include/strata/kernels/qdh_row_apply.hpp`: `qdh_row_pre`, `qdh_row_post`,
  `k_topk` (renorm 2, min_prob skip, null slot_of).
- `src/core/verify.cpp`: `g_qdh_decs`, `qdh_decode_start` (tier), `qdh_pre_stage`, `qdh_host_hop`,
  `qdh_pool_rows_open`, the apply site (`post_launch` for pool rows), the capture-time zero-doorbell gate.
- `src/program/generate.cpp`: `qdh_set_host_pool(&pool)` with a scope guard.
- `tools/qdh/gate/row_specs.py`, `tools/qdh/test_row_specs_v3.py`: writer, reader, tests.
