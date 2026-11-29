# S8 and S9 on the DeepSeek engine

Branch `ds-s89`, based on `upstream-dsv41`. Source: the Qwen engine's commits on main (`/home/Projects/Strata-edge0`).
Not built or run in this worktree.

## S8: double slots (db643e0ce, 9279a5e90, eb8762752)

Not ported. The machinery they fix does not exist in DeepSeek.

- **The problem on main:** a slot keeps its layer's expert size. A big-expert layer (3.99 MB experts) could not
  take a slot from a small-expert layer, so main pairs two adjacent slots (`set_spill`, `eff_cap`, the integrity
  monitor). That needs a swap whose victim sits in a different layer.
- **DeepSeek:** each layer has its own VRAM region, `l.vram_base + slot * l.blob` (ds4_model.cu, the swap copy in
  `cache_loop`), and every swap is same-layer: `Swap sw{l.il, best, cold}` in `cache_tick_swaps` takes its victim
  from `l.heat` of the same layer and its spare slot is `l.spare_vram`. All slots of a layer have the same size, so
  a candidate can never fail to fit its victim's slot. The fault cannot occur here.
- **eb8762752 (F-01):** it fixes a VRAM shrink that unmaps a double's neighbour, and a grow refill that writes a
  double's blob into one slot. DeepSeek has no VRAM shrink or grow (the only `shrink_chunks` is the RAM store's,
  a different structure) and no doubles, so neither path exists.
- **When this changes:** the lead's cross-layer swap (S6) is the thing that gives a victim another layer's size.
  Once S6 lands, the double-slot idea applies to DeepSeek, and any shrink/grow of the VRAM tier must carry the
  F-01 rules. This commit is not that work.

## S9: second-pass swaps of replaced experts (ed5a34188, 485564d0f, cb04d589b)

Ported, opt-in: `DS4_SWAP_SECOND_PASS=1` (unset or 0: nothing of it runs; the cost is one branch per pick).

- **The problem on main:** a stand-in replaces a pick that is off the card, and the demand counts see only the
  substitute, so the swap round never brings the replaced expert in.
- **DeepSeek has the same problem.** `serve_lane` counts heat and CPU-lane hits from `r.ids` (the substituted
  picks), and `r.orig` holds the router's pick. A pick the stand-in replaced (`r.sub == 1`) is demand that is never
  counted for its expert. The DeepSeek stand-ins (`STRATA_STANDIN=1`, `route_publish_kernel`) are the machinery
  main's SWAP2 sits on.
- **What is ported:**
  - `route_publish_kernel` records each taken stand-in's logit gap in `Req::gap` (new field), only when
    `Standin::gap_on` is set (`ds4_kernels.cu`, `rgap`).
  - `serve_lane` adds 1 to `Layer::rep2[orig]` for each replaced pick whose gap is at least `DS4_SWAP2_GAP`.
  - `cache_tick_swaps`, after the demand swaps: a layer whose spare slot is free (no swap of its own under way)
    takes its hottest replaced expert that is off the card, in place of its coldest card expert below
    `DS4_SWAP2_COLD`. At most `DS4_SWAP2_MAX` a tick, one a layer (the spare slot is the layer's one). Copies use
    the demand swap's own path (`sw_queue`, `cache_loop`, `sw_ready`).
  - A failed second-pass copy (`cache_loop`, `swap_in_mx`) marks the swap `bad`; the ready pass then switches
    nothing and frees the spare. Demand swaps keep their old behaviour (their copy results are still not checked).
  - Decay: `rep2` decays with the heat, every 256 tokens.
- **Not ported:**
  - `ed5a34188`'s `usage2` drain from a device counter: DeepSeek counts on the host, from `Req`, so no device array.
  - The per-round decay of `adapt_decay` (0.7): DeepSeek's heat decay (0.9 per 256 tokens) is used instead, so the
    thresholds are in heat units.
  - `STRATA_SWAP_GRACE`: DeepSeek's demand swap has no grace either, and main's default is 0.
  - `485564d0f`'s "poor stand-in" counter: folded into the gap gate. The counted picks are the poor ones at
    `DS4_SWAP2_GAP`.
  - `cb04d589b`'s defaults (adapt every window, 64 swaps, look-ahead 512, routed-only prompt path): these are Qwen
    tunings. DeepSeek already ticks every window, and its prompt path is not touched.
  - Prefill stand-ins (`STRATA_PREFILL_STANDIN`) are not counted: the second pass counts decode picks only.
- **Defaults not measured:** `DS4_SWAP2_MIN` 3.0, `DS4_SWAP2_COLD` 1.0, `DS4_SWAP2_GAP` 1.0 (main's gap) and
  `DS4_SWAP2_MAX` 2. They are in DeepSeek's heat units (about ten times the picks of the last 256 tokens), so main's
  numbers are not carried over as measured.

## Test

Env (with a stand-in run): `STRATA_STANDIN=1 DS4_SWAP_SECOND_PASS=1`, optional `DS4_SWAP2_MAX`, `DS4_SWAP2_MIN`,
`DS4_SWAP2_COLD`, `DS4_SWAP2_GAP`. Without `STRATA_STANDIN=1` the switch logs one line and counts nothing.

Log lines to look for:

- `ds4: second-pass swaps: on, but the stand-ins are off ...` (at start, only if the stand-ins are off)
- `ds4: second-pass swaps: N replaced picks counted, N queued, N made, N copies failed (W windows)` every 1024 windows.
  The feature acts when `replaced picks counted` and `queued` rise; `made` should follow `queued`;
  `copies failed` should stay 0.
- `stand-ins: ...` (existing) for the stand-ins' own counts.

Risks: second-pass swaps are not hysteresis-protected (no grace), so a victim may be swapped back out; each swap
costs one copy each way (about 2 x the expert's blob over PCIe); `cache_settle` also runs the second pass after a
chunked prompt, inside its existing `DS4_SETTLE_MS` budget. `DS4_SWAP2_MAX=0` keeps the counting and queues nothing.

> Update 29 Nov: S6, S7 and S9 are ON by default (`=0` turns each off); see PORTS-S6-S9-RESULTS-29NOV.md. Statements above that say "default OFF" / "opt-in" are superseded.
