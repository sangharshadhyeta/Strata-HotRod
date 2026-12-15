# QDH phase 2: the donor pool (spec v3, `pick router`)

Status: written and committed, NOT compiled and NOT run (the session could not build). The Python writer and reader
are tested (`tools/qdh/test_row_specs_v3.py`, 26 tests). The C++ is unverified until the main session builds it.

## What it is

The donor row (STRATA_QDH_ROW, M5) corrected one host layer with ONE fixed donor expert (expert 37). The pool
version lets the donor's own router pick, per token, one expert out of the donor layer's whole pool (all 512 for
the Qwen3.8 donor), and several rows may sit at several host layers. Each row still computes

    q = (x - fwd_in) @ fwd_W + fwd_out          (host -> donor, unchanged)
    picks = donor router top-K over ALL experts of the donor layer (K = topk)
    ye = sum over picks of w * expert_pick(q)   (w = 1, or the router softmax with `scale router`)
    y = (ye - bwd_in) @ bwd_W + bwd_out         (donor -> host, unchanged)
    bo += weight * (y - routed)                 (weight = the spec's weight)

## Spec format (v3)

- A file with no `row` line is ONE row: the v2 format, unchanged (same keys, checks and messages).
- Blocks separated by a line `row` are the rows of a v3 spec. Two rows on one host layer are refused.
- Pool keys (only with `pick router`): `pick router`, `topk N` (default 1), `pool_cache N` (device expert slots,
  default 64), `min_prob P` (default 0: a token whose top pick has p < P is skipped), `scale router` (weights are the
  router's softmax; absent: unit weights).
- `pick fixed` is the v2 default. The v2 router keys (`donor_top_n`, `donor_experts`, `donor_resident`,
  `donor_profile`, `donor_renorm`) are refused in a pool row.
- The prompt path (STRATA_QDH_ROW read by prefill.cpp) takes one v2 row. A pool row or several rows are refused there
  with one stderr line; the prompt path is then off.

Example, the five fitted pairs (`row_specs.py --pool-v3 PATH` writes this; the first block shown in full):

```
# donor pool: five fitted pairs
host_layer 0
donor_layer 0
pick router
topk 1
pool_cache 64
weight 0.1
donor_pack /mnt/nvme/strata-data/packs/q4kxl
donor_shard_dir /mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL
donor_native Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
fwd_W .../align1/maps/a00_b00_fwd_W.npy
fwd_in_mean .../align1/maps/a00_b00_fwd_in_mean.npy
fwd_out_mean .../align1/maps/a00_b00_fwd_out_mean.npy
bwd_W .../align1/maps/a00_b00_bwd_W.npy
bwd_in_mean .../align1/maps/a00_b00_bwd_in_mean.npy
bwd_out_mean .../align1/maps/a00_b00_bwd_out_mean.npy
row
host_layer 1
donor_layer 1
...            (a01_b01)
row
host_layer 2
donor_layer 2
...            (a02_b02)
row
host_layer 4
donor_layer 5
...            (a04_b05)
row
host_layer 14
donor_layer 22
...            (a14_b22)
```

The pairs are the best fit per host layer in `align1/report.json` (fwd test_r2 0.49, 0.35, 0.29, 0.25, 0.23). The
brief's `a04_b04` and `a14_b14` do not exist on disk. Host 4 has maps to donors 5, 6, 7 and host 14 to donor 22 only;
the best of each is used.

## Behaviour

- Device: a pool row holds `S = min(pool_cache, NE)` expert slots (fp16) and `slot_of[NE]` (-1 = not resident). The
  router (full, fp16) and the picks are computed on the device, as in v2.
- A pick that is not resident has weight 0 and is a miss (as a candidate miss in v2).
- Between windows, before the window graph is launched (`DecodeRow::pool_update`, called from `qdh_between_windows`
  in verify.cpp): the host waits for the stream, reads the cumulative pick histogram, takes the experts picked since
  the last update that are not resident (most picks first), and loads each into an empty slot or the least recently
  used slot that this update did not touch. It reads the three pack slices of the expert on demand
  (`QdhRow::read_expert`), dequantises, converts to fp16, copies into the slot, and uploads `slot_of`.
- Lag: the picks of window N load for window N+1. Misses in window N keep weight 0.
- The window graphs are captured once and replayed. Only buffer CONTENTS change between windows; pointers and sizes do
  not. No allocation or launch is added inside a window.
- A failed pool load (an unreadable pack file, a failed copy) turns that row off: one stderr line, g = 0 from then on.
  A failed spec or row open turns ALL rows off with one stderr line, as v2 does.

## Counters

- The existing line per request (rows applied, rows seen, and in router mode the picks and misses) is unchanged.
- A pool row adds one line with the cumulative counters since open: picks, hits (picks that were resident), misses
  (weight 0), rows skipped by min_prob, loads so far (experts loaded by the updates, the initial fill not counted), and
  the slot count.
- Not logged: a per-request histogram or any file of picks. This was asked for and then dropped on the user's instruction.

## Unset path

With STRATA_QDH_ROW unset, nothing is opened, allocated or launched (verify.cpp: `g_qdh_decs` stays empty; the
window hook loops over nothing). A v2 row runs the same calls in the same order as before: its `pool_update` returns at
once, and the kernel's new arguments are null or 0 (min_prob 0, skip and hist null, renorm 0 or 1 as before).

## Not done

- Not compiled, not run, not measured. Expected problems would be compile errors, not logic, but nothing is proven.
- No host LRU of experts in RAM: the device slots are the cache; a miss re-reads the pack. Pool memory is
  `6 * S * F * Q` bytes per row (fp16), F and Q being the donor's expert and residual widths (not read here, so
  the total is not known). Five rows at S = 64 need checking against the device; the open line prints each row's bytes.
- `pool_update` synchronises the stream once per window in pool mode (the cost is not measured).
- Prompt path: no pool, no multi-row (see above).
- `pick fixed` together with `donor_top_n` is accepted as the v2 router mode (no error).
- The router picks are the only selection. Nothing is learned: see the design point below.
- Loads are one window late and each update loads at most S experts.

## Design point for later: what is chosen by hand, and where a learned choice could go

Today four things are fixed, and each is a place a learned choice could replace it without building it now:

1. Which host layers get a row. Fixed by hand in the spec (the five pairs). A learned choice: a per-layer gate
   that decides whether the row runs for this token.
2. Which donor layer a host layer maps to. Fixed by the align fit (best test_r2 per host layer). A learned choice: the
   map or the donor layer chosen from the outcome.
3. Which donor experts are picked. Chosen by the donor's own router (top-K of its softmax), unchanged. A learned choice:
   a router trained on the host's own hidden state, or a learned re-ranking of the donor's picks.
4. Which weight the output gets. Fixed at `weight` (a hand value) or the donor router's softmax (`scale router`). A
   learned choice: a per-token weight from the host's state.

The device slots (which experts are resident) are chosen by recency of picks (LRU). That is also a fixed rule.

## Files

- `src/qdh/row.cpp`: `known_key`, `parse_row`, `load_spec_rows`, `load_spec` (v3 parser); `QdhRow::read_expert`;
  `dequant_blob`; pack slice fields in `QdhRow::open`.
- `include/strata/qdh/row.hpp`: `RowSpec` pool fields; `load_spec_rows`; `read_expert`.
- `src/qdh/row_decode.cpp`, `include/strata/qdh/row_decode.hpp`: `DecodeRow::open(RowSpec)`, `load_slot`,
  `pool_update`, `pool_fail`, `report` (pool line).
- `src/kernels/cuda/qdh_row_apply.cu`, `include/strata/kernels/qdh_row_apply.hpp`: `k_topk` (renorm 2, min_prob
  skip, hist), `k_add` (skip flag), `QdhRowArgs` fields `min_prob`, `skip`, `hist`, counters [8].
- `src/core/verify.cpp`: `g_qdh_decs`, `qdh_decode_start` (all rows), `qdh_between_windows`, the window application
  loop, `qdh_row_report`.
- `tools/qdh/gate/row_specs.py`: `pool_spec_v3`, `pool_block`, `pool_maps`, `parse_spec_v3`, `dump_rows_v3`,
  `--pool-v3`.
- `tools/qdh/test_row_specs_v3.py`: the tests.
