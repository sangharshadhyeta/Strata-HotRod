# S7 on DeepSeek: placement by which layers miss

Opt-in, default off: `DS4_PLACE_BY_MISS=1`. With it unset, nothing changes: the per-layer VRAM split is the uniform one,
the RAM tier fills in the same order, and the serve lane runs the same code (one extra branch per layer call).

## What it does

- **Counts (serve lane, `serve_lane` in `src/dsv41/ds4_model.cu`).** Per trunk layer: all routed picks, and the
  non-skippable misses (a pick the CPU lane computes: not in VRAM, and not skipped by DISK_SKIP). The counts are
  local to each layer call and flushed with two relaxed atomic adds, only when the flag is on. The store's
  device-computed picks (`store_zc`) count as misses, since they are not in VRAM and are computed.
- **File (`<profile>.by-miss`, beside `o.profile`).** Written from `save_profile()`, so it follows the profile's
  cadence (every 2 minutes and at exit). Layout: magic `DMS1`, n layers, the weights used in the run (float), picks
  (u64), misses (u64). Written to `.tmp`, then renamed over the file with `os::replace_file` (which is
  `std::filesystem::rename` on Linux and `MoveFileExW` with replace on Windows, where a plain rename does not
  replace). Nothing is written until every trunk layer has at least `kPlaceMinPicks` (4096) picks in the run, so
  a short run keeps the file it read. `--profile-readonly` writes nothing.
- **Next start (`pl_setup`).** A layer whose misses per pick are above the mean (ratio r) gets the weight
  `sqrt(w_used x r)`, clamped to `kPlaceWeightLo..kPlaceWeightHi`. The square root is the damping: the step moves
  halfway (in log terms) toward what the layer's misses ask for, and the weight is not multiplied again each start.
  Layers without enough picks keep their weight. A file that does not read in full is ignored.
- **VRAM split (`split_by_miss` in `place_experts`).** Per group, over the trunk layers with VRAM experts: the count
  is `round(frac x n_exp x w)` where w is the weight over the group's mean (1). It is kept within the band
  `floor(0.5 x uniform)` to `ceil(2 x uniform)`, and never above `n_exp`. If the total is over the budget, the
  layers furthest above their uniform count give experts back first. What is left goes one expert a round to the
  heaviest layers under their high end. The total never exceeds the budget the uniform split used. The drafter's
  layers are not touched. The old "floors left" pass is skipped in this mode, so the caps hold.
- **RAM tier order.** The within-layer share of each expert's profile count is multiplied by its layer's weight,
  in both loaders (`load_experts_mx` warm list and the file-experts candidate list in `load_experts`).

## Constants (named in `ds4_model.cu`, top of the anonymous namespace)

`kPlaceMinPicks` 4096, `kPlaceBandLo` 0.5, `kPlaceBandHi` 2.0, `kPlaceWeightLo` 0.25, `kPlaceWeightHi` 4.0,
`kPlaceLogEvery` 1024, `kPlaceMagic`.

## What was ported from Qwen (main's S7 commits f243869f7, 444e4bbff, d6ea24943)

- Ported: the idea of placing slots by miss share, and the damped weight from the miss ratio, as a per-layer
  VRAM count (DeepSeek's slots belong to their layer, so the count is the natural form of Qwen's slot layout).
- Ported: the RAM tier's fill order follows the layer's weight.
- Replaced: Qwen's save cadence (once a minute, from the swap loop) by the profile's cadence in `save_profile()`.
  The Qwen file also rebuilt the profile order so slot counts follow the weights. DeepSeek has no such order
  (each layer's hottest experts go first inside that layer), so the rebuild is not needed.

## What was skipped, and why

- Qwen's settled-count weights (d6ea24943: "each layer's resident count over the mean, saved once at settle"). They
  depend on the cross-layer swap settling, which is S6 (`DS4_CROSS_SWAP` / `DS4_SLOT_SHARE`), being ported in
  another worktree. The DeepSeek version uses the measured miss ratio instead.
- Qwen's "facts" line when the cross-layer swap settles (f243869f7). It prints the swap's targets; the swap is S6.
- Qwen's save on the swap's settle (444e4bbff, time-based save from the swap loop). Replaced as above.
- The live cross-layer slot movement. That is S6, not this note.
- The store's `miss_n_` counter (`ds4_store.hpp`). It counts demand reads at the SSD store, not VRAM misses, and
  it does not cover RAM-tier hits. The new counters are separate.
- Prompt-chunk routing (the flow path, around the profile writer near `flow_layer`). It is not counted: the
  counts come from the serve lane only, which is the decode path. So a file written after a long prompt holds decode
  traffic only.

## Test

Run twice with the same `--expert-profile` file, flag on for both:

    DS4_PLACE_BY_MISS=1 <engine> ... --expert-profile /path/expert-profile.bin

Lines to look for (stderr):

- At each load: `ds4 place-by-miss (DS4_PLACE_BY_MISS=1): no usable <path>: uniform placement this start` (first
  start), or, when a file was read, `ds4 place-by-miss (DS4_PLACE_BY_MISS=1): group N: loaded <path>; weights
  x<min>..x<max> (mean 1 over L layers); VRAM experts per layer <min>..<max> (uniform U); a layers at the low end,
  b at the high end; X of Y GB`.
- Every 1024 decode passes: `ds4 place-by-miss: <n> passes: picks P, non-skippable misses M (p%); per-layer miss
  rate lo..hi over k of L layers`.
- The file `<profile>.by-miss` appears after 4096 picks per trunk layer, and is rewritten at each profile save.

Nothing was built or run for this note. The numbers above are the format of the lines, not measurements.

> Update 29 Nov: S6, S7 and S9 are ON by default (`=0` turns each off); see PORTS-S6-S9-RESULTS-29NOV.md. Statements above that say "default OFF" / "opt-in" are superseded.

> Update 29 Nov (later): the miss-rate weights (DS4_PLACE_BY_MISS) did NOT settle on Maya-XS: over six consecutive starts the weights ran to the clamp
> (x0.57..x1.44 -> x0.18..x2.8) while the non-skippable miss share stayed flat at 40-41%. The layers' miss rates (0.13..0.80) barely respond to +-5 slots
> out of 256 experts, so "equalise the miss rates" is the wrong target there. DS4_PLACE_BY_MISS is OFF by default again. It is replaced by
> DS4_PLACE_BY_VALUE (default ON, =0 off): the next VRAM slot goes to the layer whose next-best uncached expert is hottest by the profile's pick counts
> (band 0.5x..2x of uniform, same budget guard), which has no feedback loop and nothing to settle. Offline on the Maya-XS profile it raises the picks served
> from VRAM from 23.0% to 23.7% at 8 slots a layer (+1.0 point at 12): small, because expert popularity is flat there.
