# Q4 and Q7 on the DeepSeek engine (branch ds-q47)

Ported from main (Qwen/Edge0 engine) per docs/PORT-CANDIDATES-28NOV.md. Nothing here was built, run or measured; the lead
builds and tests. Every new feature is opt-in (default off) because main shows no measured win for any of them.

Commits on ds-q47:

- `ac214ccc7` Q7: STRATA_ROUTE_WMAX, STRATA_ROUTE_MAXRANK, STRATA_FRAGILE_CLASS
- `f1e545692` Q4: STRATA_LOWRANK (apply side, skip counts, copy reader; no builder)
- ds-q4b, the Q4 builder (this commit): fit, checksummed records, background builder, self-test (see "Q4 builder" below)

## Q7 - smaller rules

| Main commit | What it does on main | Main's default | Measured win on main | DeepSeek before | Ported here |
|---|---|---|---|---|---|
| 890990bbb | STRATA_ROUTE_WMAX: a missed pick whose router weight is at or above the value is not replaced by a stand-in (it stays exact) | opt-in (0 = off) | none (commit says "opt-in", no number) | stand-ins replace a pick by `w x gap <= budget` (weight-scaled, no hard cap) | **Yes**: `STRATA_ROUTE_WMAX`, opt-in |
| 890990bbb | STRATA_MTP_KV_FP16: drafter K/V in FP16 | opt-in | none | DSpark drafter, different K/V path | **No**: not in the Q7 list, and it is the drafter's K/V, which this build runs differently |
| 6e18f9e72 | STRATA_ROUTE_MAXRANK: a stand-in must sit within N places of the router's ranking of all experts (SPEC 20 item 21) | opt-in (0 = any) | none (commit says nothing measured) | no rank gate on the replacement | **Yes**: `STRATA_ROUTE_MAXRANK`, opt-in |
| 9b8e3aef5 | Per-size-class brake: each class floor(log2(prompt tokens)) learns a start fraction and a clean level, saved in standin-tune.txt | main's brake is on by default, so the class learning is on there too | speed about equal to the old rank rule (31.8 / 39.8 / 30.9 vs 32.1-34.4 / 41.3-45.1 / 26.5-31.1); "45 of 45 answers clean" with no control arm | DeepSeek's tuner header says per-class learning was left out on purpose | **Yes**: `STRATA_FRAGILE_CLASS=1`, opt-in. Main shows no win, so not default |
| 6264cfc4b | STRATA_ROLLBACK: on a stand-in brake, rewind to a restore point and regenerate with the tighter budget | opt-in | "Not yet run live" (the commit says so) | the checkpoint holds 2 slots (ds4_model.hpp); no restore ring; no serve-side hold-back | **Yes, opt-in** (`DS4_ROLLBACK=1` / `STRATA_ROLLBACK=1`, branch ds-rb; docs/ROLLBACK-ds.md; not run live) |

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

### Rollback (main 6264cfc4b): ported opt-in on branch ds-rb

`DS4_ROLLBACK=1` / `STRATA_ROLLBACK=1`, default off, with a restore-point ring, the serve loop's 128-token hold-back and the regenerate loop.
See `docs/ROLLBACK-ds.md` (state list, flow, memory, logs, self-test, risks). The DSpark drafter's rings are inside the restore point, so the
drafter-state gap of main does not exist here. Not run live (nor on main).

## Q4 - low-rank copies of skipped experts

| Main commit | What it does on main | Main's default | Measured win on main | DeepSeek before | Ported here |
|---|---|---|---|---|---|
| acb434a95 | Offline fitter `tools/lowrank_fit.py` (data-aware 4-bit copies of the most-skipped experts into `lowrank.bin`) and an idle job `serve/lowrank_maint.py` | opt-in STRATA_LOWRANK=1 | none (commit: copies cover 90% of skipped picks; no speed or quality number) | none | **Builder: ported, a different fit** (plain fp16 truncated SVD, built live from the engine's own experts; see "Q4 builder"). Not data-aware, not 4-bit |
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
- `STRATA_LOWRANK_BUILD=0` turns the builder off (default on with STRATA_LOWRANK=1). It starts at the first request, once the layers are loaded.
- `DS4_LOWRANK_SELFTEST=1` (GPU-free; `=2` exits after it): the fit, the record and the reader on synthetic data.

### Logs (Q4)

- start: `ds4: low-rank copies: on (STRATA_LOWRANK=1): <layers> layers, <n> experts; <k> copies loaded from <pack>/lowrank.bin; ... (a copy builder is not in the engine yet)`
- on each copy load: `ds4: low-rank copies: <k> loaded from ... (<total> in all)`
- every 1024 decode steps: `ds4: low-rank copies: <steps> decode steps: <skipped> skipped picks, <served> served by a copy, <copies> copies`
- bad file: `ds4: low-rank copies: <path> is not for this model ...` (and no further reads)
- builder start: `ds4: low-rank copies: builder on (rank 64, one thread, nice 19 on Linux, paused while a request runs; float working set about <n> MB + 256 unit inputs ...)`
- each candidate: `ds4: low-rank copies: layer <l> expert <e>: rank <r>, output error <x> on <n> input(s) (limit 0.25): written|refused`
- builder stops with one line: `ds4: low-rank copies: builder refused: <reason>` (a format with no host decode, a bad or torn `lowrank.bin`, a file that changed size outside the builder)
- self-test: `ds4: low-rank self-test <name>: PASS|FAIL (...)` for fp16, fit-lowrank, check-refuses-full-rank, record, file; then `ds4: low-rank self-test: PASS|FAIL`

### Risks (Q4)

- Not compiled. `ds4_lowrank.hpp` is new host code (C++20 as the project's CMake sets); the engine diff is small
  (7 hunks in ds4_model.cu).
- The combine runs on the CPU lane's thread. Cost only when copies exist and picks were skipped; with the switch off,
  `lr_list` stays empty and the only extra work is one `lr.on()` test per skipped pick and one empty-vector check per layer.
- The copy's activation and clamp were taken from the CPU kernels by reading. The builder checks each copy against the exact
  expert on the newest real inputs of its layer (the "Q4 builder" section); that check is the only evidence a copy matches,
  and it was not run.
- Main's sidecar is data-aware and 4-bit; this port is fp16 and format-only. Its quality is unknown until a builder exists.

### Q4 builder (ds-q4b, not compiled, not run)

What is built, and where (line numbers in the Q4 builder commit on ds-q4b, the one after dd6126ca8):

- `src/dsv41/ds4_lowrank.hpp`, namespace `lrfit` (lines 55-350, pure host code): `f2h` (79) / `h2f` (69) (fp16, round to nearest even), `fnv1a`,
  `matvec`, `swiglu` (the CPU lane's clamp), `rel_err`, `orthonormalize`, `jacobi_eigen`, `fit` (randomized range finder with
  2 power iterations, an 8-column oversample, then the exact SVD of the small projected matrix through the Jacobi eigen of
  its Gram; fixed seed, so repeatable; `fit` at 224), `encode_record` (296) / `parse_record` (308) (record + FNV-1a checksum),
  `append_bytes`, `write_header` (336; .tmp then rename; never replaces a file).
- The record format changed to add a u32 checksum after the six matrices (no file of the old form was ever written).
  The reader (`LowRank::reload`, 607) stops reading at a record whose checksum is wrong; a cut-short record still waits.
- `LowRank` (355-): `start_builder` (491) / `stop_builder` (514) / `set_busy` / `wait_idle` (540) / `note_input` (547) /
  `copy_forward` (574) / `copy_from_halves` (590) / `builder_main` (684) / `scan_for_builder` (711) / `pick_next` (769) /
  `build_copy` (789) / `append_copy` (855); the self-test `lowrank_selftest` (911). One thread, nice 19 (Linux: the thread's own nice value). It picks the most-skipped
  expert with no copy yet (skip count >= 16, its layer has a recorded input), decodes its three matrices, fits each at rank 64,
  checks the copy's output on the newest 2 recorded inputs of the layer against the exact float expert (gate and up from their
  dense matrices, then down), and appends the record only when the check passes. Each expert is tried once per process.
- `src/dsv41/ds4_model.cu`: `Impl::exl3_unit_map` (3103), `Impl::lr_decode` (3148, the decoder, by format); `request_begin`
  (8393: `set_busy(true)`, the builder start once at 8398); `request_end` (2391: `set_busy(false)`); `cpu_experts` (10115:
  `note_input`, only while the builder is on); `~Impl` (2468: `stop_builder` first); `lr_builder_tried` (1646).
- `src/dsv41/ds4_gguf_cpu.cpp` (424: `row_to_float`, MXFP4 by the CPU lane's own arithmetic, `kValues` x the block's e8m0
  scale; other types through `gg_row_to_float`) / `.hpp`. `src/dsv41/ds4_gg_cpu.cpp` (285: `gg_row_to_float`, ggml's to_float, no
  rounding; stub at 304).
- `src/dsv41/ds4_main.cpp` (1645): `DS4_LOWRANK_SELFTEST`.

Formats (what `lr_decode` does for each):

| Format | Decode | Status |
|---|---|---|
| EXL3 trellis parts (the Maya packs, the CPU lane's `hh` parts) | each part's matrix from the CPU lane's own kernels: `exl3_cpu_prepare` on a unit input, `exl3_cpu_band_gemm` over 256 unit inputs at a time, `exl3_cpu_band_out` (the codebook's affine form, the Hadamard, svh). The map is linear, so the unit inputs give the whole matrix. Parts are row slices as the CPU lane splits them | **covered** (by reading only) |
| GGUF MXFP4 (`expert_type` 39) | the file's matrix, row by row, `row_to_float` (the CPU lane's arithmetic) | **covered** (by reading only) |
| other GGUF block types (IQ*, Q*_K, Q8_0 ...) | ggml's own `to_float` (`gg_row_to_float`) | covered where ggml has a `to_float` in this build (not checked here) |
| trellis GGUF types (TQK6/7 = 145/146, the experimental 224-227) | none: `tq_cpu` has only dot kernels; `gg_row_to_float` returns false unless ggml has a to_float for the type | **refused**: `builder refused: expert type <n> (layer <l>) has no host decode` (one line, the builder stops) |

Blocker for the trellis GGUF types (only if wanted): a host decode would walk the 15-bit state stream of `tq_cpu`'s block
format (ds4 / `include/strata/kernels/cpu/tq_cpu.hpp`, the state table `tq_state_table_for`); not written here, because the
expert kernel's exact bit order was not read at the level a decode needs.

Fit and check (the copy is what a skipped pick will get, so it is checked as that):

- Fit: rank 64 (capped at the smaller side), fp16 factors, the record's order (Bg, Ag, Bu, Au, Bd, Ad). The check runs on
  the factors after the fp16 round trip, through the same code the reader uses (`copy_from_halves`, `copy_forward`).
- Accept when the output error (`||y_copy - y_exact|| / ||y_exact||`) on each of the 2 newest inputs is <= `lrfit::kMaxRelErr`
  = 0.25. **That limit is a guess, not calibrated**: nothing here has measured how a rank-64 fit of a real expert performs.
- Not data-aware (main's copies are weighted by the activations and 4-bit; ours are plain fp16).

Cost (estimates from the code, not measured; the lead measures):

- Memory: one dense float matrix at a time, `rows x cols x 4` bytes (ff x dim, or dim x ff); at a 2048 x 7168 matrix that is
  about 59 MB. The engine's unit batch: 256 x (dim + ff) floats for the GEMM, about 9 MB. The recorded inputs: layers x 4 x dim
  floats, about 7 MB for 61 layers at dim 7168. The fit's own scratch: a few (dim + ff) x 72 floats. A copy's record is about
  3 x 64 x (ff + dim) x 2 bytes = 3.5 MB at those dimensions.
- CPU: the EXL3 map is dim x dim x ff multiply-adds per matrix (about 1e11 at those dimensions), on the CPU lane's own kernels,
  one thread. The fit is a few times dim x ff x 72 flops per matrix. Expect tens of seconds of one core per expert.
- Pause: between matrices and between unit batches (the decode checks `wait_idle`), and a request keeps it paused from
  `request_begin` to `request_end`. A fit that has started is not interrupted (seconds at most).

What remains open for Q4 after this:

1. The accuracy limit and the rank are not calibrated (see above).
2. Nothing has been compiled or run. A test must show the start line, a `written` or `refused` line per candidate, and the
   reader's `loaded` line after a copy is written (after up to 4096 calls).
3. Trellis GGUF types are refused (see the table); EXL3 and MXFP4 are the formats to test first.
4. The copies only serve with `STRATA_DS4_DISK_SKIP_W > 0` (see Switches).

## How a test should check each feature

- Off (defaults): no new lines in the log; no `layer-skips.bin`, `lowrank.bin`, or class lines in `standin-tune.txt`; output identical to before.
- WMAX: `STRATA_ROUTE_WMAX=0.25` with stand-ins on: the 1024-step line shows the weight-floor count rising; the per-rank
  stand-in counts printed at request end drop for ranks with heavy weights.
- MAXRANK: `STRATA_ROUTE_MAXRANK=2`: the rank-gate count rises; with it at 0 the count stays 0.
- FRAGILE_CLASS: `STRATA_FRAGILE_CLASS=1` with the brake on: one `size class` line per request; `standin-tune.txt` gains
  `class <c>` lines after a few requests; a restart reads them back.
- LOWRANK: `STRATA_LOWRANK=1 STRATA_DS4_DISK_SKIP_W=<w>`: the start line appears; the 1024-step line shows skipped picks > 0;
  `layer-skips.bin` appears after the first 4096 steps or at request end; `served` stays 0 until a copy file exists.
- LOWRANK builder: after the first request, the `builder on` line; after the skips reach 16 for an expert in a layer that has
  recorded inputs, a `layer ... output error ... written|refused` line; a `written` line is followed by `lowrank.bin` growing
  (header 24 bytes, then records). Then the reader's `... loaded` line, and `served` rises in the 1024-step line.
  `STRATA_LOWRANK_BUILD=0` must show no builder line. A GGUF trellis pack must show one `builder refused` line and no copies.
- LOWRANK self-test: `DS4_LOWRANK_SELFTEST=2` runs five checks (fp16, fit-lowrank, check-refuses-full-rank, record, file);
  every line must say PASS.
