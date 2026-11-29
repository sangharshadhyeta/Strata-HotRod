# Q4 and Q7 on the DeepSeek engine (branch ds-q47)

Ported from main (Qwen/Edge0 engine) per docs/PORT-CANDIDATES-28NOV.md. Nothing here was built, run or measured; the lead
builds and tests. Every new feature is opt-in (default off) because main shows no measured win for any of them.

Commits on ds-q47:

- `ac214ccc7` Q7: STRATA_ROUTE_WMAX, STRATA_ROUTE_MAXRANK, STRATA_FRAGILE_CLASS
- `f1e545692` Q4: STRATA_LOWRANK (apply side, skip counts, copy reader; no builder)

## Q7 - smaller rules

| Main commit | What it does on main | Main's default | Measured win on main | DeepSeek before | Ported here |
|---|---|---|---|---|---|
| 890990bbb | STRATA_ROUTE_WMAX: a missed pick whose router weight is at or above the value is not replaced by a stand-in (it stays exact) | opt-in (0 = off) | none (commit says "opt-in", no number) | stand-ins replace a pick by `w x gap <= budget` (weight-scaled, no hard cap) | **Yes**: `STRATA_ROUTE_WMAX`, opt-in |
| 890990bbb | STRATA_MTP_KV_FP16: drafter K/V in FP16 | opt-in | none | DSpark drafter, different K/V path | **No**: not in the Q7 list, and it is the drafter's K/V, which this build runs differently |
| 6e18f9e72 | STRATA_ROUTE_MAXRANK: a stand-in must sit within N places of the router's ranking of all experts (SPEC 20 item 21) | opt-in (0 = any) | none (commit says nothing measured) | no rank gate on the replacement | **Yes**: `STRATA_ROUTE_MAXRANK`, opt-in |
| 9b8e3aef5 | Per-size-class brake: each class floor(log2(prompt tokens)) learns a start fraction and a clean level, saved in standin-tune.txt | main's brake is on by default, so the class learning is on there too | speed about equal to the old rank rule (31.8 / 39.8 / 30.9 vs 32.1-34.4 / 41.3-45.1 / 26.5-31.1); "45 of 45 answers clean" with no control arm | DeepSeek's tuner header says per-class learning was left out on purpose | **Yes**: `STRATA_FRAGILE_CLASS=1`, opt-in. Main shows no win, so not default |
| 6264cfc4b | STRATA_ROLLBACK: on a stand-in brake, rewind to a restore point and regenerate with the tighter budget | opt-in | "Not yet run live" (the commit says so) | the checkpoint holds 2 slots (ds4_model.hpp); no restore ring; no serve-side hold-back | **No** (see below) |

### What each switch does here

- **STRATA_ROUTE_WMAX=w** (`ds4_kernels.cu` route_publish_kernel, the stand-in loop; `Standin.wmax`). A pick whose
  router weight `wk[r]` is at or above `w` is skipped by the stand-in rule and stays exact. The refusal is counted in
  `Standin.refused[0]`. Off (0): the branch is not taken.
- **STRATA_ROUTE_MAXRANK=n** (same loop; `Standin.maxrank`). A candidate replacement is refused when its place in the
  router's ranking of all `n_exp` experts (score `sqrt(softplus(logit)) + bias`, ties by index) is `>= n`. The pick stays
  exact for that rank and the candidate is kept for the next rank. Counted in `Standin.refused[1]`. Cost when on: one
  O(n_exp) scan per candidate that passes the other tests. Off: nothing.
- **STRATA_FRAGILE_CLASS=1** (`ds4_standin_tune.hpp`, `ds4_model.cu`). Port of route_class_end / route_budget_begin
  from main. Class = floor(log2(state tokens at the decode start)), last class takes the rest. Start fraction s (init 0.5,
  x0.8 after a braked request, x1.1 after a clean one, 0.05..1); clean level L (highest budget a clean request finished
  at, clean = at least 100 tokens and Wilson 90% upper bound of flips per token <= 0.01). A brake stops at L while L is
  known; a flip while the request runs at L lowers L. Persisted as `class <c> start <s> clean <L>` lines in
  `<pack>/standin-tune.txt` (same .tmp then rename save). Requires the brake (`STRATA_FRAGILE_BRAKE`, on by default here)
  and the tuner (`STRATA_ROUTE_BUDGET_AUTO`, on by default). Off: `start_budget` returns the old `0.5 b` and nothing else changes.
  Difference from main: DeepSeek's class is taken from the state tokens at the decode start (which include earlier turns
  of a kept conversation), not the prompt's token count alone.

### Logs (Q7)

- start: `ds4: stand-ins: STRATA_ROUTE_WMAX <w> (...; on|off), STRATA_ROUTE_MAXRANK <n> (...; on|off)` (only when either is set)
- every 1024 decode steps: `ds4: stand-ins: <steps> decode steps: picks kept exact by the weight floor <a>, stand-ins refused by the rank gate <b>`
- request end, with FRAGILE_CLASS: `ds4: request: size class <c>: start <s>, clean level <L> (...)`

### Risks (Q7)

- Not compiled. `Standin` grew by 24 bytes at the end (floats/ints then `refused[2]`); every translation unit that uses it
  must be rebuilt. Metal's route_publish (metal/src/engine/...) was NOT read: WMAX / MAXRANK may be ignored there. Check before a Mac test.
- WMAX and MAXRANK apply to decode stand-ins only (route_publish). The prompt's agree rule (route_standin_kernel,
  STRATA_PREFILL_STANDIN) is unchanged.
- The tune file gains `class` lines. Older files load unchanged (no class lines = every class unknown).
- The decode step's Report destructor now does a synchronous cudaMemcpy every 1024 steps when WMAX or MAXRANK is set.

### Not ported: rollback (main 6264cfc4b)

Not run safely here. It needs (1) a ring of restore points every ~32 decode tokens; DeepSeek's checkpoint keeps two slots
(`checkpoint(slot)` with slot 0 or 1, ds4_model.hpp), so the model side must grow; (2) the serve loop's 128-token output
hold-back and the regenerate-with-tighter-budget loop (ds4_main.cpp), which is a serving change; (3) a state rewind for the
DSpark drafter, which main's commit lists as a known gap. Main's own version is "Not yet run live". The lead may decide to
do it as a separate opt-in change after a build.

## Q4 - low-rank copies of skipped experts

| Main commit | What it does on main | Main's default | Measured win on main | DeepSeek before | Ported here |
|---|---|---|---|---|---|
| acb434a95 | Offline fitter `tools/lowrank_fit.py` (data-aware 4-bit copies of the most-skipped experts into `lowrank.bin`) and an idle job `serve/lowrank_maint.py` | opt-in STRATA_LOWRANK=1 | none (commit: copies cover 90% of skipped picks; no speed or quality number) | none | **Builder: not ported** (see "What is missing"). The sidecar format is different here |
| 6f6c97618 | Per-layer, per-expert skip counts for picks the weight rule drops, in `layer-skips.bin` ("LSK1") | on only with STRATA_LOWRANK=1 | none | none | **Yes**: `LowRank::note_skip`, `<pack>/layer-skips.bin` |
| 6cd16415c (the apply path; listed as Q3) | `lowrank_apply`: a skipped pick's output is computed from its copy instead of zero; used in the tail-skip branch | opt-in (STRATA_LOWRANK=1) | none ("no speed or quality win shown yet") | the skipped pick contributes nothing (`continue`) | **Yes**: `LowRank::apply`, called in the CPU lane's combine |

### What it does here

- Acts only where DeepSeek skips a pick: `STRATA_DS4_DISK_SKIP_W` (opt-in, changes answers, default 0). A skipped pick is
  counted (`note_skip`) and remembered in `lr_list` for the layer.
- In the combine (`ds4_model.cu`, after the CPU lane's `if (!ents.empty())` block): for each remembered pick with a copy,
  `apply` gives the expert's down output before its router weight, which is added as `w x y` to the token's CPU part
  (`rp.part`). If that token had no CPU part in the layer, the part is zeroed first and `rp.cpu[t]` is set, as the CPU lane does.
- Activation: `silu(g) x u` with main's SwiGLU clamp (`g.lim`: gate from above, up both ways), as DeepSeek's CPU kernels
  apply it (ds4_model.cu, the mx path's `gv = min(gv, lim)`, `uv = clamp(uv, -lim, lim)`). Checked by reading only.
- Copy file `<pack>/lowrank.bin`, our format ("LRD1", fp16, row-major, layout in the header comment of
  `src/dsv41/ds4_lowrank.hpp`). Read at start and re-checked every 4096 calls, then every 2^20 calls after three quiet checks.
  A header or record that is not for this model stops the reading (never deleted). A record cut short waits for its completion.
- Skip counts: halved every 4096 decode steps, saved then and at each request end, always whole through `.tmp` then rename.
  Loaded at start only if the shape matches; a mismatched file is left alone.

### Switches

- `STRATA_LOWRANK=1` (off by default; off = nothing runs, `lr.on()` false)
- `STRATA_LOWRANK_LAYERS=<comma list>` (default: every trunk layer)
- Needs `STRATA_DS4_DISK_SKIP_W > 0`, or no pick is ever skipped and nothing is served.

### Logs (Q4)

- start: `ds4: low-rank copies: on (STRATA_LOWRANK=1): <layers> layers, <n> experts; <k> copies loaded from <pack>/lowrank.bin; ... (a copy builder is not in the engine yet)`
- on each copy load: `ds4: low-rank copies: <k> loaded from ... (<total> in all)`
- every 1024 decode steps: `ds4: low-rank copies: <steps> decode steps: <skipped> skipped picks, <served> served by a copy, <copies> copies`
- bad file: `ds4: low-rank copies: <path> is not for this model ...` (and no further reads)

### Risks (Q4)

- Not compiled. `ds4_lowrank.hpp` is new host code (C++20 as the project's CMake sets); the engine diff is small
  (7 hunks in ds4_model.cu).
- The combine runs on the CPU lane's thread. Cost only when copies exist and picks were skipped; with the switch off,
  `lr_list` stays empty and the only extra work is one `lr.on()` test per skipped pick and one empty-vector check per layer.
- The copy's activation and clamp were taken from the CPU kernels by reading. A builder must produce copies that match the
  real expert's output; check that first on one expert.
- Main's sidecar is data-aware and 4-bit; this port is fp16 and format-only. Its quality is unknown until a builder exists.

### What is missing for Q4 (the builder)

Nothing writes `lowrank.bin` yet, so with the switch on the apply side is idle. The builder would need:

1. The raw bytes of each skipped expert's three matrices in the layout the CPU lane reads (EXL3 trellis for the Maya packs,
   or MXFP4 / IQ / GG on other packs). Decode them to float. A GPU dequantizer exists for the IQ/TQ types (`dequant_rows`
   in ds4_iq.cuh); a host path does not exist for the trellis types.
2. A low-rank fit of each matrix (for example randomized truncated SVD, rank chosen by the engine), run on a background thread
   for the experts with the largest skip counts, with the copy's error measured against the exact output on a few recorded inputs.
3. Append whole records to `lowrank.bin` (created with the header above; .tmp then rename for the header).

Until (1)-(3) exist, Q4 is an unused apply path behind an opt-in switch. The lead can decide whether to build (1)-(3) next.

## How a test should check each feature

- Off (defaults): no new lines in the log; no `layer-skips.bin`, `lowrank.bin`, or class lines in `standin-tune.txt`; output identical to before.
- WMAX: `STRATA_ROUTE_WMAX=0.25` with stand-ins on: the 1024-step line shows the weight-floor count rising; the per-rank
  stand-in counts printed at request end drop for ranks with heavy weights.
- MAXRANK: `STRATA_ROUTE_MAXRANK=2`: the rank-gate count rises; with it at 0 the count stays 0.
- FRAGILE_CLASS: `STRATA_FRAGILE_CLASS=1` with the brake on: one `size class` line per request; `standin-tune.txt` gains
  `class <c>` lines after a few requests; a restart reads them back.
- LOWRANK: `STRATA_LOWRANK=1 STRATA_DS4_DISK_SKIP_W=<w>`: the start line appears; the 1024-step line shows skipped picks > 0;
  `layer-skips.bin` appears after the first 4096 steps or at request end; `served` stays 0 until a copy file exists.
  To show the apply path acts, a copy file must be made by a builder (not yet written).
