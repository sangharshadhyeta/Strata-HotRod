# Q1 - the substitute-fit learner on the DeepSeek engine

Ported from the Qwen engine's substitute-fit series (Strata-edge0, 14 commits, 8-9 Nov). Not built or run when this was written: the lead
builds and tests. Opt-in: `DS4_SUBFIT=1`.

## What the series builds (final design)

A stand-in s answers for a missing expert e, so its down output y_s differs from the true y_e. The series learns, **per (layer, e, s) pair**,
a correction from the layer's MoE input x:

- features z = A_l x, with A_l a fixed seeded Gaussian r x N matrix per layer (r = 16, scaled 1/sqrt(N), fp16 on the device, recomputed, never saved);
- the pair's scalar c = sxy / sxx (used clipped to [-4, 4]) and a ridge fit B (N x r) of the residual y_e - c y_s on z, from streaming sums
  (ZtZ, ZtYe, ZtYs), lambda = 0.1 trace(ZtZ) / r, Cholesky;
- correction y = c y_s + B z, applied to the stand-in's raw output before the router weight multiplies it;
- gate: every 4th sample of a pair is held out; with the pair's current fit the held-out errors E_fit and the baseline accumulate over the
  last 32 held-out samples; the pair is fitted at gain = 1 - E_fit / E_scalar >= 0.20 and revoked below 0.10. The baseline is the pair's own
  scalar alone, not the as-is stand-in (the as-is baseline credits a shrink toward zero and accepted a pure-noise pair in the test);
- samples are the flip re-check's (x, y_s, y_e) of a token's first stand-in, taken between windows; the fit is refit at the request end,
  its tables uploaded between windows; a device LUT maps (e, s) to a slot; the apply kernel runs once per layer before the combine.

### Commit by commit

| commit | what | here |
|---|---|---|
| 4cae18ee8 | stage 1 logger (samples file), offline fit tool, risk-concentration counter | not applicable: rule 1 forbids offline calibration; the live learner is what is ported |
| 3f50a53f2 | capture wrappers take void* streams | not applicable (C++ verify path) |
| 42fe932ad | the live per-pair learner (ridge, scalar, held-out gate, eviction, slot table, persistence); gate baseline = scalar only | ported: `ds4_subfit.hpp` Learner (plus the as-served baseline, see below) |
| 2d8124cd4 | per-mode k/ring slots of the re-check gate file | not applicable (Qwen's gate file); DeepSeek has no such mode slots |
| 850ddf078 | LEARN=1 alone starts the learner in observe mode | ported as `DS4_SUBFIT=observe` |
| b919a6db8 | wiring: x captured for the learner, refit, file, request-end line | ported: x banked by the route kernel, refit as samples arrive, saved with the profile, report per 1024 windows |
| 7c567e0dd | host: shift rule, upload packer with LUT mirror, fp16 features | ported in part: fp16 features and the change list (slot data + LUT entries); the shift rule is Qwen's per-row cap and DeepSeek has none |
| d8bcc6f7b | apply kernel before the combine, router cap decision, tables uploaded | ported: z kernel + the combine applies it; the cap decision is not applicable (DeepSeek's rule is the gap / budget rule, unchanged) |
| 9883ee5dc | pairs only by default (the pooled ladder lost: median held-out gain -0.04, slower, more flips); PAIR_MIN_SEEN | ported as pairs-only; ladder and PAIR_MIN_SEEN not ported (the ladder lost; pair table is LRU-bounded instead) |
| fb9b44242 | fit bar is a setting; ladder line | ported: `DS4_SUBFIT_GAIN` (default 0.20) |
| b7bd02f5b | APPLY=flip: correction only in the flip re-check's window | not applicable (a mode of Qwen's cap logic) |
| aa797a106, d3b34a33a | tables in pinned host memory (VRAM margin for window graphs) | not applicable: DeepSeek has no CUDA graphs; the tables sit in VRAM (about 22 MB at the defaults) |
| 31db99611 | offline fit tool tweaks | not applicable (offline) |

Main's default: **opt-in** (`STRATA_SUBFIT_LEARN` / `STRATA_SUBFIT_APPLY` unset = nothing allocated or launched; the learner starts only with
one of them set). Its own result on Qwen IQ3_S: the layer groups' median held-out gain was -0.04 (best +0.03), pair groups never filled
their windows; flip mode ran at noise-level speed with correct answers. It did not win there, so here it is opt-in too. Whether DeepSeek
differs is for the test to show: the stand-ins here are re-checked more.

## DeepSeek data flow

- Existing, reused: the scalar learner (`DS4_STANDIN_LEARN`, `learn_prepare` / `learn_finish`): first pass banks each layer's per-slot raw
  down outputs in `d_ys`; the exact re-run gives y_e. `pair_c` scales the stand-in's weight.
- Added: `route_publish_kernel` copies the layer input to `d_sf_xs[layer]` in the first pass (no launch of its own; 16 KB per layer per
  decode token). `learn_finish` reads it with y_s, y_e and passes the sample to the Learner (with c_today, the scale the route used).
- Learner (host, `ds4_subfit.hpp`): z from the fp16 features, hold-out / training split, refit every 8 training samples, gate, slot table
  (default 128 slots), LRU pair table (default 128 pairs). It returns changes (slot data = c + fp16 B, LUT entries) which the engine writes
  between tokens (slot data first, then the LUT entry).
- Route: for a stand-in pick whose (e, s) has a slot in `d_sf_lut`, the weight stays the pick's own (pair_c is not applied) and the slot is
  written to `d_sf_slot[layer][pick]`; every other pick takes pair_c exactly as today.
- Layer: if the layer has fitted pairs, `subfit_z` computes z = A x once (a skip when no pick has a slot); `moe_down`'s combine then
  replaces a marked pick's raw part by c part + B z before the weight multiplies it. The raw `part` buffer is untouched, so the learner's
  y_s / y_e captures stay raw. A pick with slot -1, a CPU-lane pick, and every call with `moe_subfit` unset take no new path (the branch is on
  a null pointer; results bit-identical to today).

## Safety rules, as built

- Never worse than today: a pair is fitted only when its held-out gain over `min(E_scalar, E_today)` is >= the bar over a full window
  (E_today = the plain stand-in as served, scaled by DS4_STANDIN_LEARN's pair_c when ready). A pair with fewer than 3 r training samples or
  an incomplete window keeps today's number. A fit that overflows fp16 or fails the Cholesky is refused.
- The host evaluates held-out error with the fp16 features and fp16-rounded B, the numbers the device uses.
- Saved whole or nothing: `standin-subfit.bin` in the pack directory (next to `standin-learn.bin`), written to `.tmp` then
  `std::filesystem::rename`; header magic "DSF1", version, N, rank, layers, experts, hold, seed, model-shape hash, record bytes, and an
  FNV-1a checksum; size must match exactly. A refused file (other model / rank / geometry, cut short, corrupt) leaves the learner empty and
  **disables saving for that run** with one stderr line, so a restart never overwrites it. Nothing deletes it. Only saved when changed.
- Refuses with one stderr line (and runs as today) when: the scalar learner is off, the backend is Metal, the trunk spans several GPUs, or
  device memory is short. Observe mode (`DS4_SUBFIT=observe`, or whenever `DS4_STANDIN_LEARN=observe`) allocates only the 16 KB x layers
  input bank, learns and reports, applies nothing.
- No regex or text matching. All constants named in `ds4_subfit.hpp`.

## Switches (all opt-in; unset = as before)

| env | meaning | default |
|---|---|---|
| `DS4_SUBFIT` | `1` learn + apply, `observe` learn only, `0` / unset off | off |
| `DS4_SUBFIT_RANK` | features r (1..32) | 16 |
| `DS4_SUBFIT_PAIRS` | pairs with statistics | 128 |
| `DS4_SUBFIT_SLOTS` | fitted pairs with a device slot | 128 |
| `DS4_SUBFIT_HOLD` | held-out window (4..64) | 16 (main: 32; DeepSeek has far fewer re-check samples, about 180 per 2000 tokens) |
| `DS4_SUBFIT_GAIN` | held-out gain needed to fit (revoke = bar - 0.10) | 0.20 |
| `DS4_SUBFIT_SELFTEST` | `1` run the pure-host math test at start, `2` also exit | off |

## Cost (hidden size N = 4096, r = 16, assumed; the start line prints the real numbers)

- Off: nothing allocated, one null-pointer test per layer in the route and combine.
- On, nothing fitted: 16 KB written per layer per decode token (the input bank); the route reads one int16 per stand-in pick; no extra launch.
- Per fitted stand-in pick: reads N x r x 2 bytes of B (128 KB) and N x r MACs (65 K); the layer once: r x N MACs (65 K) and 128 KB of A, one
  extra single-block launch (only in layers with fitted pairs). A token with 3 fitted picks in 20 layers: about 20 x 128 KB + 3 x 20 x 128 KB =
  10 MB of reads, a fraction of a millisecond.
- Device memory: slots x N x r x 2 (16 MB at 128 slots) + layers x r x N x 2 (5.6 MB) + layers x n_exp^2 x 2 (12.7 MB at 43 x 384) + the
  input bank 0.7 MB. Host: about 4 N r bytes per pair of statistics (0.26 MB at the default sizes, 33 MB for 128 pairs). The file is about the same.
- Learner CPU: about 3 r N MACs per sample plus a ridge refit (about r^2 N) every 8 samples of a pair, between tokens, on re-check tokens only.

## Log lines

- Start: `ds4: subfit: on (rank 16, pairs 128, slots 128, hold 16, gain bar 0.20; device X MB; P pairs loaded from <file>; each fitted stand-in pick reads K KB ...)`
  or `... OBSERVE only ...`; refusals `ds4: subfit: off (<reason>)`; `ds4: subfit: <file> refused (<why>); starting empty, this run will not overwrite it`.
- Every 1024 decode windows: `ds4: subfit: W windows, S samples, pairs P (held-out window full R, fitted F, no slot U), held-out error before/after: ready pairs a/b, fitted pairs c/d, picks the fit changed T (+dT), table writes N`.
  Error = sqrt(sum |y_e - y|^2 / sum |y_e|^2) over the held-out window, mean over pairs; "before" is the plain stand-in as served today.
- Selftest: `ds4: subfit selftest: PASS|FAIL ...` (FAIL lines name the check).

## Risks and what could not be made safe

- Sample-starved: pairs need 3 r training samples plus a full held-out window (>= 16 held out = about 64 samples of the same pair, plus
  the 24 training ones), while the re-check yields a few samples per pair. On Qwen the pair groups never filled. On DeepSeek the report may
  stay at "fitted 0"; that is a correct "no effect", not a failure. Lower `DS4_SUBFIT_HOLD` trades confidence for coverage.
- Only the first stand-in of a re-checked token supplies the sample, but the fit applies to every stand-in pick of the pair.
- A pair's fit is trained on y_s of the raw stand-in output; if the stand-in's expert content changes (a different slot layout) the pair
  just keeps getting new samples and is revoked by the gate when it stops helping.
- The x of a mask-moved token: x is banked in the first pass, so it matches y_s exactly (the exact re-run's x is not used).
- Not applied through the balance machinery (`DS4_STANDIN_BALANCE` still uses the scalar error); the exposure rule is unchanged.
- Metal and multi-GPU trunks refuse (one stderr line). `DS4_STANDIN_LEARN` must be on.
- Not compiled or run in this tree: the first build may need small fixes; `DS4_SUBFIT_SELFTEST=1` is the first check (no GPU needed).
