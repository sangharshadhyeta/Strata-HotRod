# QDH pipeline stages - status

*Kept by the pipeline lead (an Opus session started by the owner's main session, 14 Dec 2026). Every number here was
read by the lead from a run's own output; anything not run says so.*

## 0. Standing instructions from the owner (relayed 14 Dec, take precedence)

1. **Any two models of the Qwen Next family, either role.** Every stage, tool and engine path is model agnostic: sizes,
   layer counts, expert counts, top-k, widths, tensor names and the layer pattern are read from the model files and
   metadata at run time; no model names, no literal sizes, no assumption about which model is larger or which is the
   host. The same commands work with the two models exchanged and with a third model of the family with no new code.
   "Runs with the roles exchanged" is part of each stage's definition of working: each stage is either run once with
   host and donor swapped, or the blocking line is named and fixed. Family differences (a draft-head block counted in
   block_count, a different number of residual streams, top-k, expert FFN width, per-role shards) are handled by shape
   and metadata. Each stage below carries a line "agnostic: yes / no - what blocks it".
2. **Haiku agents do the hands-on work.** Code, tools, test scripts, measurements and documentation edits (beyond this
   file) are done by Haiku subagents (model haiku, effort medium, own worktree and branch, no build, no 8095, no push).
   The lead reads, plans, writes briefs, reviews every diff (inputs traced to their real source) before any build or
   test, runs the build and the 8095 gate, reads the answers, merges and keeps this file.

3. **One 8095 lock (coordination with the main session, 14 Dec).** Every script that stops, starts, builds or tests on
   8095 - the lead's and the main session's - begins with `exec 9> /root/.claude/jobs/743230e4/tmp/8095.lock; flock 9`
   and holds it to its end; no test on 8095 outside such a script. The lead does not use, build in or switch branches
   of `/home/Projects/Strata-qdh-ctl`; the main session does not touch `Strata-qdh2` or the lead's worktrees.
   (The first host panel leg was started before this rule, unlocked: 79 of 144 answered before the main session's
   build stopped the server; kept as `panel/results-host-partial1.json`, rerun under the lock.)

**Family differences the code must handle by shape/metadata (list kept here):**
| Difference | Seen in | Handled where | Checked |
| --- | --- | --- | --- |
| Draft-head (MTP) block counted in block_count (35B: 41 = 40 + 1 nextn) | GGUF metadata | `geometry_from_gguf` (family_layout.hpp:81), subfit_fit read_shape, fit tools: block_count - nextn_predict_layers | read |
| Width / experts / top-k / expert FFN width | GGUF metadata | all QDH tools and the row read them | read |
| Router tensor stored F32 (no ggml to_float) | both GGUFs | row v2 fix 1b69aa820 (copy for F32) | first gate run refused it; fix built in run 2 |
| Pack line format: shard column present (v4) or absent (v3, offsets into the --native shard) | 35B pack v3, QFN pack v4 | row v2 fix 1486007d0 (`donor_native`), row_ref.py | parse-only check by agent |
| Hyper-connection inject weights fused into the down tensor (40-layer model: `hc_*_down_inject` [4*n_embd, 260] Q8_0 = 256 rank + 4 inject rows) vs separate `hc_*_down` [., 320] + `hc_*_inject` [., 4] F32 (48-layer model) | both GGUFs (agent read the tensor tables) | only the packer sees the fused name: `tools/iq_pack.py:370-449` splits by tensor NAME with row counts from `hyper_connection.low_rank/count` and checks the split partitions the rows; the engine reads only the packed names, shapes from geometry, checked in `layout.cpp` | read: decided by name/metadata, not by model. No QDH stage reads hc_* tensors (agent grepped all QDH tools, src/qdh, the kernel). Row order down-then-inject is agreed by iq_pack and mtp_rt_any only (not checked against a graph) |
| **Engine-wide, outside QDH:** the geometry is matched against a CLOSED two-entry table (`geometry.hpp` kSupportedGeometries, `match_supported_geometry`), `kBuildMaxLayers 48`, streams fixed at 4 (`prefill/kernels.cu:27`, `prefill.cpp:2013`, `ngram.hpp:38`), width/rank limits (`prefill.cpp:2015`: N <= 2560, LR <= 320), `fused_gr_select` exits on an unknown shape (`fused_gr.cu:53-56`) | engine | a third model of the family is refused by the engine itself before any QDH stage runs | read; owner question 2 |
| Residual streams (4 in both) | GGUF tensors | the row works on one layer's MoE input/output, not on the streams | read |

## 1. Plan and order

| # | Stage (METHOD "works" table) | Branch / worktree | Order |
| --- | --- | --- | --- |
| 1 | Record both models | `qdh-record` / `Strata-qdh-rec` (script + pairing check) | first: everything downstream is row-limited |
| 2 | Pair layers, fit maps (+ return map fitted on expert OUTPUTS) | `qdh-fit` / `Strata-qdh-fit` (on `qdh-probe`) | tools now, run after 1 |
| 3 | Load donor experts + the row: gaps (a)-(e), roles swappable | `qdh-row2` / `Strata-qdh-row2` (on `qdh-row-device`) | in parallel with 1-2 |
| 4 | Probe: what the donor adds (span measurement) | `qdh-fit` (same tools) | after 2 |
| 5 | Learn: `subfit_fit` build + merge `qdh-unlock-tools`; idle exact pass (opt-in) | `qdh-unlock-tools`; `qdh-harm-idle` | after the first three agents |
| 6 | Evaluate: panel as an extension of `tools/research_run.py`, harder items, 3 legs | `qdh-panel` / `Strata-qdh-panel` | in parallel |

Decisions taken by the lead (reasons):
- **Recording of decode text.** A decode window with drafts holds rows of rejected drafts, and the two models generate
  different text, so decode rows of one model have no partner in the other. The recording therefore (i) lets each model
  generate answers (its own decode text, trace on, kept as the decode-path check), then (ii) replays the same
  conversations - prompt + the generated answers in the assistant turn - through BOTH models as prompts, every token
  recorded by the existing `STRATA_ROUTER_TRACE_PREFILL`. Same text in both = rows pair token for token. The host's
  decode rows of (i) against its replay rows of (ii) on the same tokens measure whether prompt-path states stand in for
  decode states.
- **Raw-score check for "weight 0 = unset".** The existing teacher-forced scorer `STRATA_LOGPOS` (`tools/quant_quality.py
  run`), which reads every token through the decode windows: unset twice (noise floor) and weight 0 once, same text.
- Offline jobs need >= 6000 MB available; with 8095 serving the box shows about 4.3-4.6 GB available (14 Dec 22:00).
  Heavy fits therefore run inside a test window (8095 stopped by the test script, restored at its end), capped.

## 2. Per stage

### 1. Record - WORKS (run 14 Dec 23:10-00:06, gate/record/)
- Phase G: the 35B answered 60 prompts (max 3000 tokens, 8 min, trace 16.7 GB incl. decode windows); QFN answered 30
  (max 1500, 23 min). Phase R: 94 conversations (both models' replies with reasoning + repo text, about 100K tokens)
  replayed through both models with every token traced (QFN 22 min, 35B 3 min).
- `align.py pairs`: 113,110 paired rows (host share 0.999, donor 0.974 - the donor's extra rows are its template
  tokens), token-id mismatches 0 - PASS. 6.5x the old recording.
- `decode-vs-prompt`: 64 decode windows of the 35B, 232 valid (accepted) rows paired with the replay rows of the same
  tokens, mismatches 0 - PASS on pairing. Per-layer cosine of decode row vs prompt row: mean 0.93-0.99, but the
  10th percentile is 0.64-0.69 at layers 3 and 6 and the minimum at layer 0 is -0.05: most decode states are
  reproduced by the prompt path, a tail is not. Known differences to test: the decode run had stand-ins on (serving
  config), the replay had them off; the history template may render the earlier context slightly differently.
- These runs used the live learned folder (before the copy rule).
- agnostic: yes - widths and layers from the GGUFs (host 2048 / 40, donor 2560 / 48 printed by the tool).
### 1 (old heading) - tool written (`qdh-fit`, `tools/qdh/record_pair.py`)
- gen (each model answers 60 prompts, reasoning kept) / replay-build / replay (max_tokens 1, every token traced). The
  35B's chat template renders a history turn's reasoning_content inside its think block (agent read the template), so
  the replay keeps the reasoning tokens. Self-test with a fake server passes. `align.py pairs` and `decode-vs-prompt`
  added (self-tests: 240/240 paired; 39 valid decode rows at cosine 1.0 on synthetic data).
- agnostic: yes by reading (tags and URLs only).
### 2. Pair and fit - first real run done, split flawed; return map not yet run
- Fit on the new recording (00:06-00:23, 113,110 rows, coarse scan 40x48 in 568 s): best pair host L0 <-> donor L0,
  held-out R2 0.384 fwd / 0.340 bwd (val 0.439 / 0.405), train-mean null -0.112 / -0.138, cosine 0.83; then 1<->1
  0.245/0.256, 2<->2 0.182/0.192. Lower than the 17K prompt-only fit (0.49/0.47). **Cause found by reading the
  report: the split is consecutive blocks by request (train 1-56, test 71-94) and the replay file puts the model
  replies first and the repo text last, so the test set is a different kind of text.** Fix (hash split, stratified by
  kind) being written; refit on the same recording follows.
- Return map and span did not run: the script called `/usr/bin/python3 -I`, which hides the user site-packages
  holding numpy. Script fixed.
- **Refit with the prompt-group split (15 Dec 11:04-11:21, gate/record_offline/fit/report.json): host L0 <-> donor L0
  held-out R2 0.679 fwd / 0.683 bwd, cosine 0.91, train-mean null -0.004 / -0.006**; L1<->L1 0.542 / 0.569;
  L2<->L2 0.483 / 0.515; then 4<->5, 5<->6 about 0.44 / 0.48. Split: 30 prompt groups (both models' replies kept
  together) and 34 repo slices, stratified by kind, cut by hash: rows train 68,751 / val 16,345 / test 28,014.
  So the proposed M1 bar (>= 0.5 both ways, null < 0.05) is met on two layer pairs (0<->0, 1<->1); the larger
  recording raised the best pair from 0.49/0.47 to 0.68/0.68 (the M1 note "row-limited" confirmed). The 0.384 of the
  first refit was the split artefact. agnostic: yes.
- Return map (on expert outputs): started, first pair's outputs computed (393 s), stopped at 11:33 on the owner's
  order (offline work had held the 8095 lock, below); re-runs beside the server.
- `align.py` now accumulates the fit statistics streaming (self-test: streamed = in-memory, test R2 0.978383 both,
  max |dW| 0); low-rank U/V output; train-mean null (replaces the shuffled-target null - to note against the M1 bar).
- `expert_probe.py return-map`: host routed output (recorded picks, host gating, host GGUF experts) <- donor top-n
  output on its own input; writes bwd_* in the row spec's orientation; end-to-end number (fwd -> donor top-n -> bwd vs
  host) with zero / mean / shuffled nulls. Lead read the arithmetic: weights = softmax over all experts, renormalised
  over the picks - the engine's rule; neither GGUF carries gating keys (lead read both headers), so the defaults apply.
- agnostic: yes by reading; widths, layers, experts from the GGUF (`<arch>.block_count - nextn_predict_layers`).
### 3. Donor experts + row - v2 written (`qdh-row2`, 6 commits to bf17c6a8a), reviewed, not built
- (c) `donor_*` keys; widths, expert count and layers read from the donor GGUF via the engine's
  `geometry_from_gguf`. (d) router mode: `donor_top_n`, `donor_experts` / `donor_resident M` + `donor_profile`,
  `donor_renorm` (the specs use 1 = the engine's rule); a pick outside the resident set gets weight 0 and is counted.
  Dump for the weight-1 check: `STRATA_QDH_ROW_DUMP` (prompt and decode), `row_ref.py check`. (e) kernel: seven
  many-block launches, fp16 weights, low-rank maps; all launched whenever the row is on (graph replays; g = 0 rows
  return first). row_ref.py self-test passes (agent ran it).
- Lead's review: unset path unchanged (every hook behind the spec pointer / `g_qdh_dec`); fixed-mode picks written once
  at open. Risks: the gate/up/down and router reads are strided per thread (speed unmeasured); the prompt path prints a
  picks line per prompt chunk.
- agnostic: no blocker found by reading; QFN-as-host run pending (spec (e) in the gate).
- **row_gate run 2 (15 Dec 10:23-10:39, gate/row_gate/, stage binary beddda896, learned folders copied; "LIVE LEARNED
  UNCHANGED"):**
  - **Unset = old path and weight 0 = identical, on raw scores: shown.** Exact regime (stand-ins, mask, learners,
    layer-live, tuner off), teacher-forced scorer over 4,995 positions of 5 texts: unset vs unset bit-identical
    (logp(target) differs at 0 positions); fixed row at weight 0 vs unset bit-identical (0 positions, max |diff| 0).
    (The serving regime is not repeatable run to run - run 1: 92% top-1 between two unset runs - so the proof needs the
    exact regime.)
  - Effect sizes, same regime: fixed donor expert at weight 0.1 on host layer 0: top-1 89.5%, KL 0.116, perplexity
    6.27 vs 6.37; router mode (donor top-4 of 32 resident) at weight 1: top-1 12.5%, KL 2.69 - the input-fitted maps at
    full weight wreck the model, as expected.
  - Weight 1 on the server: both modes degenerate on layer 0 (garbage reasoning such as "zestyatyberk..."): the maps
    are the input-fitted ones; the output-fitted return map is not built yet (stage 2).
  - Weight 0.1 on the server, 16 mid-length panel items, answers read by the lead: **16/16 right in router mode and
    16/16 in fixed mode**, no artefacts seen. Speed vs the same binary with the row off (102.2 tok/s mean, run 1):
    router 0.1: 91.2 mean / 86.9 median (-11%); fixed 0.1: 96.4 / 96.2 (-6%). The naive kernel cost 14% for one fixed
    expert; the new kernel 6%. The row at weight 0 on the server (speed within 1% of host alone) is not measured yet.
  - Router-mode misses: with 32 resident donor experts (from the donor's profile), 78-99% of the donor router's top-4
    picks on the MAPPED input fall outside the resident set (decode: 2,667 of 3,396 in one request) - the mapped
    input does not look like the donor's own traffic; the resident set must come from the mapped traffic (or a larger
    set). Device memory: fixed 30 MB, router with 32 resident 323 MB.
  - **Roles exchanged (QFN host, 35B donor): the row opens and runs** on the decode path at weight 0 ("decode row on
    layer 0 ... 213.4 MB", 0 of 43 rows applied) and at weight 1 (prompt and decode; output degenerated as above).
  - Weight 1 = Python reference: dumps written on both paths and both role orders, but the check failed in row_ref
    (metadata read from a tensor-only shard; the 35B's draft-head block counted as a layer). Being fixed; the check
    re-runs on the same dumps.
### 4. Probe span - made memory-bounded (`qdh-fit`), not run
### 5. Learn - subfit_fit not yet built; idle exact pass blocked on a state decision
- `subfit_fit`: the build target already exists (CMakeLists.txt ~2243, CUDA/HIP builds; lead checked) and the unit test
  `subfit_fit_math_test` too (STRATA_BUILD_TESTS). The agent read the shape-agnostic code against the current headers and
  found no mismatch. Build needs a window with 8095 stopped (the build's 12 GB cap does not fit beside the server);
  its test needs a sample file (`STRATA_SUBFIT_LOG=1`), none exists for either model.
- Idle exact pass (`qdh-harm-idle2`, 91f39eb83, notes only): the teacher-forced exact pass already exists (prompt windows
  are exact; `Verifier::window_logprobs`, the `STRATA_LOGPOS` path, has the exact argmax). Blocker found: replaying a
  finished request through the prompt path rewrites the session's K/V and the recurrent (GDN) state; a pass abandoned
  for a new request leaves the recurrent state at the wrong position. Needs a decision (owner question 1).
- **subfit_fit real-data run (22:38-23:04, gate/subfit/):** sample files written on both models (35B 14.1 MB,
  1,628 samples: 176 tag 1, 1,452 tag 2; QFN 13.5 MB); learned folders snapshotted and restored ("differ 0").
  35B: the tool runs end to end, BUT its CPU recompute of the stand-in output differs from the file's by 25% relative
  (tag-1 cosine 0.13), so its verdict (NO-GO, nudge -144%) is not trusted. QFN: refused (native pack, no experts.bin).
  Fixes on qdh-unlock-tools: 18604feb8 `--native` (the engine's own GGUF-shard expert source, `set_gguf`, both pack
  formats); 992039fa4 `--crosscheck` (per tag/band/rank: file vs CPU for y_s and y_e, nearest-candidate test) to
  locate the 25%. Merged into qdh-stage (9a075220a), not yet built.
- **Engine bug found by reading (main line, stand-in learner, only with the re-check on):** the successor's `y_e`
  buffer (`lrn_ye_`) is written only if the successor's row 0 reaches the pending layer and rank, and it is never
  cleared, so `standin_learn_settle` (verify.cpp:2922-2927) can pair a sample with the previous sample's `y_e`
  without noticing; and `y_e` is taken by rank, not checked against the true expert id. Not fixed yet (owner's line;
  to be fixed on its own branch after the crosscheck numbers).
- agnostic: subfit_fit compiles and reads its sizes from --gguf; ran on the 35B shape; QFN shape pending the --native
  fix.
- **Idle exact pass built** (`qdh-harm-idle2`, rounds 1-4 + fix: a2075b145, 53849c730, 3b127b3ca, e47ad24e5; lead
  reviewed: every engine change behind the `harm=1` request flag honoured only with STRATA_HARM_IDLE; the server's idle
  thread starts only with the switch; the one changed existing line adds a harm check that is false for normal warm
  reads). Design as built: the server, idle for STRATA_HARM_IDLE_WAIT (5 s) after a GREEDY request, sends the
  conversation once more as an internal warm-style request `harm=1 harm_from=<reply start>`; the engine snapshots the
  session (K/V, running state, checkpoints; RAM admission), recomputes every token from 0 through the exact prompt
  windows (no reuse, nothing parked), and per reply position compares the exact argmax with the token the served path
  emitted next (lead's simplification: for a greedy request that token IS the served path's argmax, so no decode-side
  recording is needed); each comparison feeds the budget search's per-arm counts (`route_harm_idle_settle`, arm 0);
  a user request cancels the pass at the next window and the snapshot is restored; a finished pass keeps the exact
  K/V. Latency bound (designed): one prompt window + the snapshot restore. Not fed yet: mask and subfit learners.
  Lead's review notes: a failed snapshot RESTORE makes the engine exit (rare path, but it takes the engine down);
  the server test `RetriedReplySaved` errors on the main line too (pre-existing). Bug found in review and fixed
  (e47ad24e5): the server read the switch from its own environment, but the config's env reaches only the engine.
  Test script `tools/qdh/gate/harm_gate.sh` (owner's checks a/b/c, 3 repeats each, noise floor first) queued.
### 6. Evaluate - code done on `qdh-panel` (d0e48b717, 88ba2f3d0), reviewed; no leg run yet
- `tools/research_run.py`: JSON questions (id, answer, token_need), `--split` (held-out half by sha256 of the id, per
  category), full reasoning saved, `review` (sheet + blank verdict TSV) and `table` (per-question grid, totals per
  half, donor-win / control / disqualifying lists). Right/wrong comes only from the verdict file the reader fills; the
  ANSWER line is extracted for display only (lead read the diff: no string match decides anything). Old plain-text
  runs unchanged. 9 unit tests pass (lead re-ran them).
- `data/qdh_panel/panel.jsonl`: 144 items (80 old, d001 made unambiguous; 64 new, answers computed by the builder
  `tools/qdh/panel/build_panel.py`, uniqueness asserted by brute force). Lead re-computed d095, d105, d135: match.
- **Host leg (35B, serving binary and config, 15 Dec 00:24-01:12, max_tokens 6000, T 0; answers read by the lead,
  verdicts in /mnt/nvme/strata-data/qdh/panel/review/verdicts.tsv): 135 of 144 right (fit 68/73, held-out 67/71).**
  One wrong answer: d060 (ordering puzzle) answered 4 after 6.6K characters of thinking that judged the puzzle
  ambiguous; the lead brute-forced the 120 orderings: one solution, answer 1. Eight without an answer, all at the
  6,000-token limit while thinking, no artefacts: d018, d081, d082, d083, d090, d091, d103, d133. So the new items do
  separate (8 of 9 misses are new items). Ran on the live learned folder (queued before the copy rule).
- Open: donor and hybrid legs. agnostic: yes (legs are names and URLs; nothing about a model in the tool).

## 2b. Gate runs

- Staging branch `qdh-stage` (main line + qdh-row2 + qdh-unlock-tools + qdh-fit + qdh-panel, clean merges) with the
  gate scripts `tools/qdh/gate/` (Haiku-written, lead-reviewed; fixes ff9122354: API key, QFN served config).
- build_stage (22:23-22:25): build exit 0, 0 errors; 17 files rebuilt incl. row.cpp, row_decode.cpp,
  qdh_row_apply.cu, verify.cpp, prefill.cpp, subfit_fit.cpp; binaries in /mnt/nvme/strata-data/qdh/bin-stage/build-cuda
  (strings check: the new switches are in it). Serving restored, health ok. **subfit_fit compiles.**
- Queued 22:30: row_gate -> record -> host panel leg.
- **row_gate run 1 (22:26-22:38, gate/row_gate_run1/):**
  - fixed mode opened on the decode path at weight 0 ("decode row on layer 0 (weight 0.000, 4 rows per window,
    device memory 29.6 MB)") and at weight 1 (30.1 MB). At weight 1 on layer 0 with the input-fitted map the 32-token
    answer was garbage ("zezestysty..."): degeneration, expected of a wrong map at full weight, not yet separated from
    a kernel fault (the dump check could not run, below).
  - router mode refused on every arm (F32 router, no to_float); QFN-as-host refused (35B pack line has no shard
    column); row_ref could not parse the QFN pack header; the decode dump was never written (its write sat in the
    stand-in learner's report, which this config never calls). All four fixed on qdh-row2 (1b69aa820..29aeaf19d),
    lead-reviewed (unset path: one `fputs("")` at the request end, the dump poll behind the row pointer).
  - raw scores (quant_quality, teacher-forced): the regime was not repeatable - unset vs unset top-1 91.9%, KL 0.066,
    logp(target) different at 4993 of 4995 positions; weight 0 vs unset 90.9% / 0.076, inside that noise. So
    "weight 0 = identical" was NOT shown. Main suspect: `layer-live.bin` (the live layer thresholds) is loaded and saved
    in the learned folder across runs, so the second run starts from the first's state (side finding: the quant
    runs on the serving config wrote test data into that learned file). Run 2 uses an exact regime (stand-ins, mask,
    learners, layer-live, tuner off) and a bit-check per position.
  - speed with the row refused (= the stage binary as host alone), 16 mid-length panel items: mean 102.2 tok/s,
    median 103.5, no errors.
- subfit_fit test needs `STRATA_FRAGILE_RECHECK=1` for probe (tag 2) samples (verify.cpp:3951: the learner buffers are
  only taken with fragile_on) - METHOD W8's "probes need no re-check" is wrong; learned folders snapshotted and
  restored by the script.

**GPU queue (15 Dec 12:25):** donor leg RUNNING since 11:44; the harm gate (fixed helper, preflight passed against a
fake local server; frozen tree `Strata-qdh-run3` at 35b2a656f) and the hybrid leg wait on the lock. Gate scripts
restructured (ed59f2a36): the lock is held only around builds, engine runs and the serving restore (`gpu_done`
releases it); offline steps run beside the server (2 GB cap, >= 3500 MB available, one at a time via an offline
lock). Offline now: return map + span re-running beside the server (first try failed: the fit report stores
absolute map paths and the lead had moved its folder - a symlink restores the path; tool to take paths relative to
the report).
**Earlier queue note (11:45):** donor panel leg (QFN, served config, 144 items) then hybrid leg (35B stage binary,
fixed donor expert at weight 0.1 on layer 0, spec_f), both from the frozen run tree `/home/Projects/Strata-qdh-run`
(stage commit c22efe64e) so script edits cannot reach a running script; waiting on the lock behind another lead's
build. Next GPU item: the idle-pass gate once its request helper is fixed.

## 3. Merges

(none yet)

## 3b. Owner decisions (14 Dec, relayed)

1. Idle exact pass: the lead's proposal approved - replay in place over the finished request, recurrent state
   snapshotted before and restored if a new request arrives; opt-in; first test must show (a) a request arriving
   mid-pass gets the same answer as without the pass (repeats, noise floor first), (b) no added latency beyond a
   stated bound, (c) the next turn reuses the K/V correctly. Being built (`qdh-harm-idle2`).
2. Opening the closed geometry table is a separate engine task under its own lead (worktrees `Strata-geo-*`, branches
   `geo-*` off qwen4-load). This stage only notes where it meets the table (family-difference list above).
3. Merges to take: `qdh-controller` 3b760898b (DESIGN-living-model.md router sections) with the next docs merge,
   unchanged. `la-loss-fix-living` is NOT merged, now or later (owner, 15 Dec: the look-ahead learner's loss stays as
   it is in every branch).
5. The 35B's live learned folder was restored by the main session at 09:11 15 Dec to the lead's 22:38 snapshot
   (seven files, hashes verified; pre-restore state kept in /mnt/nvme/strata-data/qdh/learned-before-restore-dec15).
   The gate scripts must leave it unchanged (begin/end hash check per script).
4. **Learned state:** every test from now on runs from a COPIED learned folder (the gate scripts are being changed so
   each arm points `--expert-profile`/`--expert-profile-save` at a copy under the test's own output dir, verified from
   the generated config before the arm runs). Tests that ran on the real folder before this rule: row_gate run 1
   (quant runs and server arms, 22:26-22:38), subfit (22:38-23:04, snapshotted and restored, "differ 0"), and the
   recording started 23:10 (left to finish: its generation arm is the plain serving config). An audit of the folder
   against every copy on disk is running (read only); the owner decides any restore.

6. **Incident and rule (15 Dec 11:04-11:34):** record.sh's offline steps (fit, return map) held the 8095 lock for 30
   minutes with the server stopped and the GPU idle, while three GPU tests (one of the lead's, two of other leads')
   waited. Stopped by the lead at 11:33 (exact PIDs; the script's own exit trap restored serving at 11:33:56, live
   learned state unchanged). The queued CPU-only scripts (row_check, subfit_cross) were stopped before they took the
   lock. **Rule now:** the lock is held only around builds, engine runs and the serving restore; offline analysis runs
   after the lock is released, beside the running server, one job at a time, 2 GB hard cap, start when >= 3500 MB is
   available. All gate scripts are being restructured that way (`gpu_done` releases the lock).
7. harm_gate.sh ran 09:34-10:23 and measured nothing: its request helper took `--req` as a file name, so no request
   was sent in any arm (all 7 starts wasted). Fixed with an end-to-end test against a fake local server and a
   preflight before the lock.

## 4. Open questions for the owner

1. Idle exact pass: replay in place over the finished request (its K/V gets the exact values for the same tokens, which
   the next turn reuses) with the recurrent state snapshotted before and restored if the pass is abandoned - or a
   separate scratch session (a second K/V in VRAM)? The lead's proposal is the first.
2. A third model of the family (e.g. Air) cannot load today whatever QDH does: the engine accepts only the two
   geometries in its closed table, 4 streams, <= 48 layers, width <= 2560, rank <= 320. Should opening that table
   (shape-driven kernels instead of two compiled instances) be part of this work or a separate engine task?
