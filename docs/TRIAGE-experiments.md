# Triage: every experiment → KEEP / CORRECT / DUMP

> Working document for Phase 1 (started 21 Dec 2026). Not committed until the owner says so.
> Evidence base: `DESIGN-living-model.md` (measured numbers), the code review (A/B/C findings), and
> `experiments/INDEX.md` (branch, push-state, last-commit subject). Verdicts are marked by how much
> evidence backs them: **measured** (a number in the docs), **reviewed** (a code-review finding), or
> **READ** (not yet evidenced — needs the experiment's own diff/run notes before a verdict).
> Base branch confirmed by the owner: **`living-model`**. Survivors fold into it; the rest is dumped.

## The measured facts this triage rests on (DESIGN-living-model.md, 21 Dec)

| Fact | Number | Consequence |
|---|---|---|
| Donor row, layer 0 | 16/16 vs 13/17 (p = 0.058; 20 new runs alone p = 0.5); 8.5% slower; no extra hard answers | donor row: marginal, **stopped** |
| Donor pool (5 rows) | 32% slower, nothing extra solved | **stopped** |
| Donor at layer 39 | raised the loss | donor at depth: **bad** |
| Layer-0 selection, 18 experts, no training | none lowered loss; picks no better than random (+0.017 vs +0.018 nats) | selection: **bad** |
| Return-map R² (why the donor plan died) | 0.58 @ layer 0, 0.10 @ layer 39 | cross-model expert mixing **dropped** |
| DFlash2 on Qwen4 (on `main`, opt-in) | 83% of reached drafts accepted, 3.0 tok/round vs 2.6, 91 vs 96 tok/s | DFlash2 core: **good** |
| DFlash2 gap switches (`STRATA_DF2_MINP`, `STRATA_DF2_ADAPT`) | min-p gate 65 tok/s; adaptive depth 89 vs 91 | gap switches: **did not help** |
| Loop, own mode | ~25% slower; no quality claim | loop: **no measured gain** |
| Distillation `match.py` | direction applied: KL ↓20–40% on all 5 texts; written memory across texts: no change (≈ shuffled/mean/ridge controls); only agent text gained within itself | distillation: **partial** |
| Entropy demand gate | built + unit-tested; usefulness not shown (host entropy ≈ 0.2 nats) | gate: **unproven** |
| Outcome-reward trainer (`tools/qdh/train`) | 73 tests; never run on the GPU | trainer: **unproven** |
| `test_newexp.py` finite-difference | worst rel error 1.2e-3 (EXPERT-TRAINING.md §5) | **bug to fix** |
| Scorer `tools/quant_quality.py --loop-adapter own` | crashes every build ("route_cfg_set_experts ... not called") | **bug** |

## Code-review findings that drive verdicts (from the living-model → duo review)

- **A8** learner-loss "true gradient" fix: predicted **worse** (−0.5 / −1.4 / −1.5 leader points, ~5× spread, ~1% slower). The unweighted centring (`STRATA_LA_EXACT_W = 4`) acted as an implicit ranking bonus and is the better behaviour. Fix sits unmerged on the `rt-lafix*` branches.
- **A9** router-gradient gate (DESIGN-router 10.2.1) **not passed** (2× gap; jump term 7–27% off on flip rows), yet window chooser / AAR arms were built on it.
- **C2** window chooser: leaky split → phantom win; R@16 0.08–0.19 once corrected.
- **A7** capture C/D/E recorded as "a later step" — but `capd`/`cape` implement capture D/E (see below).
- **B1/B2** `newexp.py --model host` NameError; `test_newexp.py` FD test fails.

## Sweep: patch-identity across every experiment branch (22 Dec, `git cherry` + content checks)

The repo committed the same patches under different hashes across branches. `git cherry living-model <branch>` marks
each commit `-` when a patch-identical commit is already in the base, `+` when not. Result: **most branches are
redundant** — their content is already on the base.

**Fully redundant → DUMP (every commit patch-identical in the base, or tip is in the base):**
dflash2, edge0, loop, qdh-harm, qdh-probe, slow (tips in base); df2ctx, df2fix, df2prompt, **dfport (15 commits)**,
hclayout, hitcount, lacheap, lalearn, lalod, lam2, latent, lmonce, loopown, lowrank, lrmaint, maskfix, maxw, mtpidx,
mtpmetric, pffused, pfgdn, promote, promote2, promohits, q4cfg, qdh-harm2, qdh-lt, readme, remoteopt, rt-livpage,
sessretry, tidy, tuners, **u1, u2, u3, u4, unify (all five)**, up75, upmix, vision.

**Content-verified in the base though the patch-id differs:** chunklearn (markers + ancestor `9f0287e35`; the patch
context differs, so `git cherry` says `+` — the content is there).

**True deltas (no patch-identical copy in the base) — verdicts completed 24 Dec by reading every diff:**
| branch | delta | verdict |
|---|---|---|
| **capture-d, capture-e** (`capture-de-test` stack) | capture D/E engine | **KEEP — folded 22 Dec** (commit `bc5ff534d`; CPU tests pass, section 3) |
| geo-gate → geo-ffn → geo-topk → geo-standin (4-commit stack: `da63be215`→`259acd977`→`f945edb5e`→`76722daa6`) | shape-generic engine: depth/expert count/FFN width as checked limits instead of exact-tuple table entries; any top-k routing + stand-ins (generic K=0 instance; K=8/10 fold to the same compiled code) | **KEEP candidate** — fold as a stack in Phase 3; unit-tested (`gguf_geometry_test.cpp`, `route_resident_generic_test.cu`), default path unchanged per the commits. Optional: the living model runs heretic's fixed shape without it. |
| geo-serve (2: `7a668dc31`, `2d92009d6`) | server/tools read the model's shape from the file (width an argument) | **KEEP candidate** — folds with the geo stack |
| geo-cut (6) | tools: `geo_cut` synthetic smaller GGUF cutter, `qkv_order_check`, `ref_logpos`; 581 lines of tests | **KEEP candidate** — tools only, no engine risk |
| geo-map (5) | docs: geometry map consolidated, branch format matrix, trial-merge plan | **KEEP** (docs) |
| rt-tapm (4) | `tap_measure`: per-layer mixing-step router-input size/separation/overlap | **KEEP candidate** — measurement tool for the router-learning line; not in the base |
| geo-rco-hcq8 (2: `8846112a0`, `d1e65593e`) | `--hc-q8` serves Q8_0 hyper-connection projections natively | **DUMP** — measured dead end: "native Q8_0 hyper-connection garbage" (BF16 pack ok, PPL 6.224 — geo-rco's own `0d6554c34`) |
| geo-rco (10), geo-setup (11) | docs + setup listings for the Qwen4-35B-A3B GSQ-RCO builds ("not installable yet") | **DUMP** — the RCO model line is superseded by heretic in production |
| geo-ple (8), geo-vision (8) | n-gram table as bare shard 2; vision opens a text model from a vocab-only copy | **DUMP** — content in the base: production serves heretic with the ngram symlink as shard 2 (`ngram/ple_patch.hpp`); `tools/vision/strata_vision.cpp` + `test_setup_qwen36.py` carry the vocab-only path |
| rt-offline (3) | `router_offline` AAR-form arms (attention-window input, time-only, DFT, gated, shuffled control) | **DUMP** — built on the A9 router-gradient gate (not passed: 2× gap, jump term 7–27% off) and the C2 window chooser (leaky split, phantom win) |
| rt-commit (2: `117fb28f8`, `bbf344d08`) | `STRATA_ROUTER_MODULE=copy` — the router commits from the module's own copy (208 lines: weights/layer/verify/prefill/generate) | **DUMP** — plumbing for the router-learning line whose gate failed (A9) and whose true-gradient measured worse (A8); no measured benefit; the online `la_learn` learner covers the current need. The base carries only the env guard, not the mechanism. |
| lrc2 (1: `df86f90a7`) | `lowrank_fit`: shape from the GGUF tensors, weight-only fit by default, LRC2 for Qwen4 | **DUMP** — the LRC2 format is in the base's `lowrank_fit.py`; low-rank is not on the living-model path (`STRATA_LOWRANK` unset in production) |
| mergedry (3) | dry-run merge of qwen4-load into main ("not for push") + README Qwen4 section | **DUMP** — a dry-run artifact |
| pfgap (18), stage (22), pfsmall (5), pfhc (2), q4-dflash (14) | prefill/dflash/look-ahead deltas | **DUMP** — content in the base, verified two ways: `git cherry` says patch-identical for 17/18 (pfgap), ~21/22 (stage), 4/5 (pfsmall), 1/2 (pfhc), 12/14 (q4-dflash); the remainder's markers are all in the base (`chunk_learn.hpp`, `STRATA_LA_LEARN_NEXT`=1/2 in verify.cpp, `STRATA_PF_HC_FOLD`/`ZERO_BORROW`/`QSA_FUSE_*` in engine_switches.py, `--draft mtp|dflash2` + the DFlash2 block-input tap in generate.cpp) |
| pfrouter (1: `003fb4d9c`) | prompt-chunk vs generic router parity check | **DUMP** — write-only, never run, not wired into CMake |
| tailw (2: `057886139`, `efccda339`) | `STRATA_ROUTE_TAIL_WMAX`, then its removal (TAIL_WEIGHT needs no rank bound off top-10) | **DUMP** — the net effect is the base's behaviour: `STRATA_TAIL_WEIGHT` with no rank bound (expert_source.cpp:6055; the production log line "STRATA_TAIL_WEIGHT=0.020 replaces the rank rule") |

This shrinks the owner's decision to: **KEEP** the capture stack (folded) and the geo shape-generic stack +
geo-cut/geo-map/rt-tapm as fold candidates; **DUMP** the ~46 redundant branches, the donor plan, the rt-lafix
true-gradient change, loop own-mode (stale + measured slower), the RCO model line (hc-q8 measured garbage),
rt-offline/rt-commit (failed A9 gate), and the prefill/dflash/partial branches whose content is already in the
base (verified 24 Dec by patch-id sweep + marker checks).

## Triage by theme

### 1. Donor / QDH line — the stopped plan
The donor plan is **stopped** (measured above). These branches carry it.

| folder | branch | verdict | evidence |
|---|---|---|---|
| `qdh-harm` | qdh-harm-table | **READ** (tool may be reusable) | registry keeps model identity — a tool, not the donor plan |
| `qdh-harm2` | qdh-harm-idle | **READ** | harm-idle notes (W3 mask evidence) |
| `qdh-lt` | qdh-layer-table | **READ** | layer count from GGUF metadata |
| `qdh-probe` | qdh-probe | **READ** | expert_probe stride/span |
| `qdh-run` | (detached) | **READ** | paths note |
| donor row / pool code (inside living-model) | — | **DUMP** | measured: stopped (row p = 0.058, pool 32% slower) |

Verdict direction: the donor **plan** is dumped; individual **tools** (registry, probe, layer table) are READ before
deciding — a tool that records model identity is useful outside the donor plan.

### 2. Router line — gate not passed
| folder | branch | verdict | evidence |
|---|---|---|---|
| `rt-commit` | rt-commit | **READ** | router module copy-first |
| `rt-lafix`, `rt-lafix-ctl`, `rt-lafix-ds`, `rt-lafix-living`, `rt-lafix-main` | rt-lafix-* | **DUMP the "true gradient" change** | A8: measured worse; keep the unweighted centring |
| `rt-livpage` | rt-livpage | **READ** | living-model page |
| `rt-offline` | rt-offline | **READ** (AAR arms suspect) | A9: gate not passed |
| `rt-tapm` | rt-tapm | **READ** | tap_measure |

### 3. Capture — the living model's data (KEEP — measured 22 Dec, diffs read and CPU tests run)
| folder | branch | verdict | evidence |
|---|---|---|---|
| `capd` | capture-d | **KEEP** | capture **D** engine (`capture_router.cu`, `capture_writer.cpp`, `record_pack.hpp`); living-model has only the server side (its own commit `ae9a6129c`: "capture D/E not merged"). **CPU pack test built fresh today (g++ 11.5) and passed**; `serve.test_capture` **20/20 OK** (venv Python, config-home isolated) |
| `cape` | capture-e | **KEEP** | capture **E** engine (cold-expert samples, 1-in-64 fp16, stand-in field). `serve.test_capture` **21/21 OK**. **But `capture_cold.cpp` does not compile on this machine**: `cold_to_half` uses `_Float16` (capture_cold.cpp:124), which gcc 11.5 on x86-64 rejects (GCC ≥ 12 only; also absent on MSVC/Windows). The `/tmp/cold_test` binary from 14 Dec gave a false pass — the build failed, the stale binary ran. **CORRECT before folding** (item 5 below) |

Both are **opt-in and default-off** (`STRATA_CAPTURE=1` gate; off: no node in any window, nothing allocated; E off:
one cached flag test per call), bounded rings that drop and count (never wait), no host CUDA call inside a window,
CPU tests with the build command in the file header. The living model learns from the user's own traffic; capture is
its input.

**The fold stack is `capture-de-test`, not capd+cape separately**: 4 commits (D, E-cold, E-standin, About-rows for the
capture switches in `engine_switches.py`), base `faadcf287` already in living-model. Verified: D and E-standin are
**patch-id identical** to capd/cape's commits; E-cold's content is identical (only stack context differs); the D engine
files are identical. Dry-run merge into living-model (`git merge-tree`, read-only): **3 conflicts, all adjacent-line
additions → union resolution** — `CMakeLists.txt` (QDH row sources vs capture sources), `expert_source.cpp` (includes:
decode_timeline/engine_scope vs capture_cold), `verify.cpp` (includes; `hosts[]` array: h_rs_ids_/h_rs_lg_/h_aw_ vs
h_cand_; dispatch-set lines: router-trace/attnw vs stand-in). Everything else auto-merges (capture_router.cu,
capture_writer.cpp, capture_cold.cpp, capture_ring.hpp, record_pack.hpp, serve/capture*.py, engine_switches.py,
server.py, native_router.cu, tests). Fold needs a build (Phase 3, go-ahead per R4).

### 4. Look-ahead learner / promote — the planner (RESOLVED 22 Dec: already in the base)
| folder | branch | verdict | evidence |
|---|---|---|---|
| `lalearn` | la-learner-next | **nothing to fold — already in living-model** | patch-identical commits `28009a111` (LEARN_NEXT=2) and `2453408c8` (LEARN_NEXT=1) are **ancestors of living-model HEAD**; markers present: `kLaPub`/`kLaIn`/`la_learn_pipe_window` (native_router.cu ×20+) |
| `lacheap` | la-cheaper | **nothing to fold — already in living-model** | `995b0f743` (GEMV_Q8) is an ancestor of HEAD; `router_q8_parity.cu` blob **identical** (`6ef08bc6`); `STRATA_LA_GEMV_Q8` in 8 files |
| `lalod` | la-learner-on-demand | **nothing to fold — already in living-model** | `2a7c580fd` (SCORE_ON_TRAIN) is an ancestor of HEAD; 15 hits in native_router.cu |
| `promohits` | promote-hits | **nothing to fold — already in living-model** | its tip `29e5ed5f1` is **patch-id identical** to `2a579c9fa`, an ancestor of HEAD; `STRATA_LOOKAHEAD_PROMOTE_VRAM` on by default in the base |
| `promote`, `promote2`, `hitcount` | promote-vram*, promote-hitcount | **READ** (one increment unverified) | `promote-hitcount` (`e5fb951bd`, hit counting + evicted-unused, 81 lines) is the only increment not in the base; whether it is measured needs its run notes |

The repo committed the same patches under different hashes across branches (e.g. `858a05466` vs `638c48c11`), so the
experiment branches show "unpushed" commits whose **content is already in the base**. The la* branches are therefore
**redundant → DUMP** after the owner confirms (Phase 5). The look-ahead predicts +1/+2/+4 layers (89/80/72% vs plain
77/65/54%) — the living model's planner — and that machinery is already on the base.

### 5. Prompt-chunk learner (RESOLVED 22 Dec: already in the base)
| folder | branch | verdict | evidence |
|---|---|---|---|
| `chunklearn` | chunk-learn-all | **nothing to fold — already in living-model** | `9f0287e35` (every pack may learn, model identity key) is an ancestor of HEAD; `session_model_fingerprint` in the chunk key (generate.cpp:1888) |
| `clsteps` | chunk-learn-steps | **nothing to fold — already in living-model** | `bcd663182` (step search from the reference) is an ancestor of HEAD; `chunk_learn.hpp` blob **identical** to the base (`efb39b77`); step-search comment at generate.cpp:2079 |
| `lmonce` | pf-layer-map-once | **nothing to fold — already in living-model** | `858a05466` (key parsing) is an ancestor of HEAD; its `chunk_learn.hpp` (`df7f5a93`) is the **older** version — the base has the newer step-search one |

All three branches are **redundant → DUMP** after the owner confirms (Phase 5).

### 6. DFlash2 — keep the core, dump the gap switches
| folder | branch | verdict | evidence |
|---|---|---|---|
| `dflash2`, `dfport`, `q4-dflash`, `df2ctx`, `df2fix`, `df2prompt` | dflash2-* | **KEEP core** (already on `main`); **READ** which commits are the measured 83% version | measured good |
| the two gap switches (`STRATA_DF2_MINP`, `STRATA_DF2_ADAPT`) | — | **DUMP** | measured: did not help (65 / 89 vs 91 tok/s) |

### 7. Geometry / RCO — the served model's geometry (KEEP candidate)
`geo-cut`, `geo-ffn`, `geo-gate`, `geo-map`, `geo-ple`, `geo-rco`, `geo-rco-hcq8`, `geo-serve`, `geo-setup`,
`geo-stage`, `geo-standin`, `geo-topk`, `geo-vision` — **READ**. The served model is GSQ-RCO; these carry its geometry
and packing. Likely KEEP candidates, but each needs its diff.

### 8. Prefill (mostly redundant; partial deltas READ)
Sweep: `hclayout`, `pffused`, `pfgdn` **redundant** (patch-identical in base). True deltas: `pfgap` (2 of 18),
`pfhc` (1 of 2), `pfrouter` (1), `pfsmall` (1 of 5), `stage` (2 of 22) — **READ** those deltas.

### 9. Low-rank / latent (mostly redundant; lrc2 READ)
Sweep: `lam2`, `latent`, `lowrank`, `lrmaint` **redundant**. True delta: `lrc2` (1 commit, lowrank_fit shape from the
GGUF tensors) — **READ**. The design keeps "low-rank copies ... as is".

### 10. Loop (DUMP — redundant and measured no gain)
Sweep: `loop` tip is in the base; `loopown`'s unique commit is **patch-identical in the base** (the branch itself is
stale — 210 files behind). Own mode is ~25% slower with no quality claim, and the scorer crashes with
`--loop-adapter own` → **DUMP** (owner confirms).

### 11. Unify — shape-generic (DUMP — redundant)
Sweep: `u1`, `u2`, `u3`, `u4`, `unify` all **redundant** — every commit patch-identical in the base. Nothing to fold.

### 12. Qwen4 misc (mostly redundant; tailw + mergedry READ)
Sweep **redundant**: `q4cfg`, `readme`, `remoteopt`, `tidy`, `tuners`, `up75`, `upmix`, `vision`, `maxw`, `maskfix`,
`mtpidx`, `mtpmetric`, `sessretry`, `slow`, `edge0`. True deltas: `tailw` (2 commits, tail weight), `mergedry`
(2 of 3, README Qwen4 section) — **READ**.

## CORRECT list (bugs in survivors — Phase 2, safe CPU fixes)
1. `test_newexp.py` finite-difference test (worst rel error 1.2e-3) — blocks plan step 1 (EXPERT-TRAINING.md §5).
2. `newexp.py --model host` NameError (`picks` unbound) — B1.
3. The two stale prompt-cache test stubs — **already fixed** (baby step 2).
4. `tools/quant_quality.py --loop-adapter own` crash — only if loop is kept.
5. **`capture_cold.cpp:124` `_Float16` does not compile on this machine** — **FIXED 22 Dec (commit `d528b0c43`):**
   `cold_to_half` now uses the tree's `f16_from_f32` (`include/strata/kernels/f16_bits.hpp`, numpy-oracle-checked),
   same bits/rounding. `capture_cold_test` builds clean on gcc 11.5 and passes; `serve.test_capture` 24/24.
   (Found 22 Dec: the 14-Dec `/tmp/cold_test` binary was stale — the build failed and the old binary still ran.)

## Open questions for the owner (Phase 1 gate — updated 22 Dec after the sweep)
1. The donor/QDH **plan** is measured-stopped and the design says the living model is **paused waiting for Qwen4 Air**.
   Do we still want the "living model" built on the **current** Qwen4-35B learning from its **own traffic** (section 1,
   self-learned), rather than waiting for a stronger same-family donor? That decides whether the router/learner line is
   KEEP or parked. (The learner machinery is already on the base either way — the sweep shows it merged.)
2. Confirm the **DUMP** list: the ~46 redundant branches (sweep above), the donor row/pool code, the `rt-lafix*`
   "true gradient" change (A8: measured worse), loop own-mode (redundant + ~25% slower), and the DFlash2 gap switches
   as further work (already merged into the base, opt-in, default path unchanged).
3. Confirm the **KEEP** direction: fold the **capture stack** (`capture-de-test`, tested at CPU level) into
   `living-model` as the first consolidation step — the living model's input. The look-ahead learner, prompt-chunk
   learner, DFlash2 core, LoRA and promote are **already on the base** (nothing to fold). The **geo/RCO line** and the
   rt-commit/rt-offline/rt-tapm + prefill true deltas stay **READ** until their diffs are checked; fold only what a
   diff proves needed.

## Status of the other lines (22 Dec, tip-ancestry checks — content equivalence still READ)
- **df2 gap switches** (`STRATA_DF2_MINP`, `STRATA_DF2_ADAPT`): **already merged into living-model** (`247663ef6`,
  opt-in, measured: no gain). The DUMP verdict applies to further work on them, not to the base — the default path is
  unchanged, so they stay unless the owner wants them out (Phase 5).
- **loop**: the loop-adapter machinery **is in living-model** (verify.cpp ×75). `loopown` (`qwen4-loop-own`) is **stale**
  against the base (210 files, −69996 lines: it lacks ngram-memory, QDH rows, the la* work) and own mode is measured
  ~25% slower with no quality claim → **DUMP direction strengthened**; folding it would mean rework, not a merge.
- **`slow` (`qwen-slowdown`)**: its tip **is in living-model** — redundant.
- **geo-\***: no geo tip is in living-model, but the base already carries RCO/GSQ references (geometry.hpp,
  expert_source.hpp, iq_kernels.cu). The geo line refines the served model's geometry on the qwen4-load base — still
  **READ**; whether any of it is needed depends on what the base already serves (Phase 4 question).
- **unify (u1–u4), low-rank (lam2/lowrank/lrmaint/latent), q4 misc (q4cfg/readme/remoteopt/tidy/tuners/up75/upmix/
  vision/maxw/maskfix/mergedry-partial/mtpidx/mtpmetric/sessretry)**: the sweep (above) shows these are **redundant** —
  patch-identical copies are in the base → DUMP. Exceptions with true deltas: **lrc2** (1 commit), **tailw** (2),
  **mergedry** (2 of 3) — READ.
- **rt-\***: the `rt-lafix*` "true gradient" change is measured worse (A8) → **DUMP that change**; rt-commit, rt-offline,
  rt-tapm have true deltas — READ (A9: the router-gradient gate was not passed).

## Next baby step
Phase 1 gate: the owner confirms the triage table. The sweep shrinks the decision to:
- **KEEP**: the capture stack (`capture-de-test`: D + E + stand-in + About rows) — tested at CPU level.
- **DUMP**: the ~46 redundant branches (patch-identical copies already in the base), the donor plan, the rt-lafix
  true-gradient change (A8: measured worse), loop own-mode (stale + ~25% slower), df2 gap switches as further work.
- **READ** (true deltas, before folding anything): the geo line, rt-commit/rt-offline/rt-tapm, lrc2, tailw, mergedry,
  the partial prefill/dflash deltas (pfgap/pfhc/pfrouter/pfsmall/stage/q4-dflash).
Then Phase 2/3: fix CORRECT item 5 (`_Float16`), fold `capture-de-test` (3 conflicts, union resolution), build as a
whole with the owner's go-ahead (R4), run the capture tests on the machine. No engine, no 8095, RAM-capped until then.