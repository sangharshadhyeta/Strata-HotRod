# Router work - status (lead: Opus; hands-on: Haiku agents). Companion to DESIGN-router.md.

**GPU queue (15 Dec 11:40):** running - rt_attn1.sh (build rt-attn, record the paired cases with the attention window;
lock released after restore, analysis outside). Next ready: rt_grad2.sh part B (engine finite difference) as soon as the
stage-A 2 GB fix lands (its plan step imports stage_a.py). After that the GPU queue is EMPTY unless stated here.
**Rule (15 Dec):** the 8095 lock is held only around build, engine runs and restore; all analysis runs outside it, beside the
server, one job at a time under a 2 GB cap (start when >= 3500 MB available).
**Rule (14 Dec):** STRATA_LEARN_PROFILE=0 does NOT cover the look-ahead learner: its file predictor-<id>.bin is loaded and
saved beside --expert-profile (the 35B: /mnt/nvme/qwen4-pack/learned/). Every test runs from a copied learned folder
(lafix_ab.sh / RT_PROFILE_DIR) or with STRATA_LA_LEARN=0.
**Learned folder check (14 Dec, read-only, /tmp/rt_learned_cmp/):** against the only earlier snapshot (subfit/snap/host,
22:38): the predictor changed in all 112 leader cells (normal serving 22:38-23:04 and 23:10-23:18) and one learner reset
(layer 7 d=1, by its own check, in the 23:10 normal-serving session). My tap test engines (23:04, 23:07) ran with the
learner "not on": no predictor training or save. BUT each wrote "4218 tokens added to the scores" to profile-learned.bin
although STRATA_LEARN_PROFILE=0 was set (confirmed in the engine environment) - a second isolation gap (the copied-folder
harness also redirects --expert-profile-save). Restore not advisable (it would discard legitimate serving learning; no
state between). Nothing restored.

*Updated 14 Dec 2026, late evening. Per item: state, what was run with numbers and where, what is open.*

## Phase 1 - prior work (papers)

- **State:** 5 reading agents done (about 30 works read in full or near full; reports verbatim in
  `/mnt/nvme/strata-data/qdh/router/papers/A..E_*.md`). Synthesis into DESIGN-router.md 4a/4b: agent writing on
  branch `rt-papers` (worktree /home/Projects/Strata-rt-papers); lead review before it is cherry-picked here.
- **Not readable:** CommitMoE (AAAI page behind bot protection, no open copy found) - its training and quality are
  unverified. Demons-in-the-Detail body (PDF unreadable; abstract only).

## Phase 2

### a. The tap (STRATA_ROUTER_TRACE_MIXPART)
- **State:** fix ad2196a44 reviewed by the lead (m.bo read in place is sound: its only later writers are half 1's MoE
  combines, after the hook; carve and bytes-needed agree; per-request counts). **Built and recorded 14 Dec 23:04-23:10**
  (`.../tmp/rt_tap.sh`, logs `.../tmp/rt_tap/`): the 240 paired cases twice on the 35B, exact experts, 262144 context -
  arm `def` (served path) and arm `unf` (STRATA_HC_UPMIX=0, confirmed in the engine's environment). Engine log, every
  request in both arms: "layers recorded 40, layers refused 0". Traces `/mnt/nvme/strata-data/qdh/router/tap/
  q4_pairs2_tap_{def,unf}.rtr2`, 13.8 GB each (7.0 GB without the tap). 8095 restored (health ok).
- **Tools** (reviewed): `rt-offline` 3c3f37022 tools/predictor/router_offline.py (`extract`: per-layer arrays + labels
  W_l x_l from the GGUF; main layers only, cross-checked against the GGUF's block count minus the next-token block);
  `rt-tapm` 60400c788 tools/qdh/tap_measure.py (size, separation via the probe.py logic on W xmix / W rest / W x,
  overlap of top-K(W xmix) with the picks now and 1/4/16 tokens earlier, with the route's own persistence and the rest
  part as baselines; `compare` flags differences that change a conclusion).
- **Measured 15 Dec 09:19-09:23** (`/mnt/nvme/strata-data/qdh/router/analyze3/tap_{def,unf}.tsv`, tap_compare.txt; extract
  `/mnt/nvme/strata-data/qdh/router/offline_{def,unf}/`: 41,438 rows, top-8 of W x equals the recorded picks on 1.0000 of
  rows, the mixing part present on every row of all 40 layers). **def vs unf: 0 numbers flagged** (no difference that
  changes a conclusion) -> later recordings may use the served path.
  | mean by layer kind (unf) | attention (10) | recurrent (30) |
  | mixing part / router input (norm) | 0.37 | 0.35 |
  | same in router-score space (centred) | 0.24 | 0.27 |
  | "already had" > "new" on an unseen kind, from W xmix alone | 97% | 94% |
  | the same from W x / W rest | 96% / 96% | 94% / 93% |
  | shuffled-label null | 0.53 | 0.50 |
  | top-8 of W xmix in the picks now (chance 3%) / of W rest | 26% / 77% | 32% / 76% |
  | top-8 of W xmix in the picks 1 token earlier / route's own persistence / W rest | 19% / 37% / 34% | 22% / 36% / 31% |
  Reading: the mixing part carries the "already had" distinction about as well as the rest of the state, not better; its
  own router scores point at the earlier token's experts LESS often than the route repeats itself. So "the router applied
  to what attention retrieved = its own past scores" does not hold in this model (consistent with the wiring, b).

### b. The wiring from the weights (main-session agent's measurement)
- **35B (wiring_A.txt, `/root/.claude/jobs/743230e4/tmp/wiring/`):** how strongly each router reads what its layer's
  mixing step writes (router x stream-read x output projection), against chance (the same output rotated at random):
  attention layers gain 0.85x chance and subspace share 0.66x chance; recurrent layers 0.99x and 0.90x. In the
  attention layers from 11 on the router's share of the mixing write's main directions is 0.20-0.33 against a chance
  of 0.51-0.63. **So the routers are not wired to the mixing step's write; in the attention layers they are wired
  away from it.** The previous layer's experts' write (c) is also at chance (0.94x / 0.93x). Linear part only (the
  stream-read scale from the norm weights; the per-token gate is not in it).
- **QFN (wiring_B.txt):** the same structure: attention layers gain 0.91x chance, subspace share 0.72x (0.29-0.43
  against about 0.58 in attention layers 15-43); recurrent layers at chance (1.06x / 1.00x); previous layer's experts
  at chance (1.0x / 0.96x). Two models, one picture.
- **What it means for the design (lead's reading, not a decision):** the past that attention retrieves arrives mostly
  in directions the model's router does not read. A router that is to read the past through the mixing step needs an
  input of its own for it (the mixing part as a separate input, step c), not just the original matrix applied to it.

### c. Offline: LAL1 form with the mixing part and with the route so far
- **Inventory done** (`/mnt/nvme/strata-data/qdh/router/inventory_lal1.md`): LAL1 = target router + rank 4/8/16
  correction on the source layer's MoE input, centred-MSE/hinge loss on the router's logits, decode rows only, no
  held-out split. Earlier experiments answered: online learning gains 8-10 points at distance 2, ~0 at 1; rank 8 is
  enough; a nonlinear head no gain (cited); history of PICKS across tokens 0-5 points (cited, not in-tree). Not
  answered in-tree: the same token's earlier-layer route as input; the mixing part as input.
- **Run 15 Dec 09:23-09:32** (`/mnt/nvme/strata-data/qdh/router/analyze3/fit.*`; rt-offline 3c3f37022; exact-split extract;
  source layers 3, 10, 19, 26, 35; leave-one-kind-out (4 kinds); 15,000 training rows per fold; 16 epochs (from a sweep:
  4 / 16 / 64 epochs gave d=2 r@K 0.559 / 0.564 / 0.537); loss w=1; every trained arm with a bias). Recall of the true
  top-8 of layer l+d, mean over layers, held-out kinds:
  | d | R0 reuse | L8 | M8 - L8 (mixing part) | S8_1 / S8_4 - L8 (route so far) | S8 - its shuffled control | L16 - L8 |
  | 1 | 0.576 | 0.648 | +0.06 pt | +0.66 / +0.51 pt | +0.57 / +0.41 pt | +1.07 pt |
  | 2 | 0.482 | 0.583 | +0.04 pt | +0.41 / +0.71 pt | +0.43 / +0.65 pt | +1.02 pt |
  | 4 | 0.331 | 0.438 | +0.30 pt | +0.26 / +0.39 pt | +0.19 / +0.18 pt | +1.72 pt |
  (bootstrap 95% intervals over cases are about +-0.05 pt; per-layer rows in fit.pooled.tsv.) **Answers 8.3: the mixing
  part adds nothing measurable to predicting the model's own routing; the route so far adds a real but small amount
  (under 1 point, above its control); 8 more ranks add more than either.** Prompt rows only (teacher-forced).
- **AAR-form arm: not run** - the attention-weight window is not recorded by any trace (RTR2 holds x, ids, xmix). It needs
  a recording change in the attention kernel (the weights are not materialised in the fused attention) - owner to decide.

### d. Engine: the learned module commits, starting as a copy
- **Notes** (`rt-commit` 117fb28f8, docs/qdh-proposals/router_commit_notes.md): commit points D1-D6 (decode window,
  captured), prefill (one GEMM + route), per-token and uncaptured paths; LAL1-at-distance-0 rejected (bit-identical only
  while its leader is the plain slot, and it runs only on gated windows); f32 epilogue is the exact route for later
  learned corrections.
- **Change** (`rt-commit` bbf344d08, reviewed by the lead): `STRATA_ROUTER_MODULE=copy` - each resident router copied
  device-to-device after the identity and delta blocks, before any capture, byte-checked; `LayerView::router()` returns
  the copy; the commit sites (layer.cpp moe_route / moe_route_window, verify.cpp record_window, prefill router GEMM)
  call it. Look-ahead, its 8-bit copy, the RAM copy, drafter, q36 keep the arena (no other reader builds its own router
  matrix: grep). Unset: one empty() check on the host before the same lookup. Row in engine_switches.py. No
  fingerprint change (same computed state); a trained module must fold a digest like router_delta.
- **Identity test PASSED (15 Dec 00:23-00:34; `/mnt/nvme/strata-data/qdh/router/ident/`):** build of rt-commit
  bbf344d08; teacher-forced scorer, exact experts, learner off, own learned copy. Decode windows (`run`, 4,995 positions,
  log-prob of the text's token + top-64 per position): run_u2.tsv and run_cp.tsv byte-identical to run_u1.tsv (cmp exit 0;
  top-1 agreement 100.00%, KL 0.00000). Batched prompt path (`prompt`, 20 prompts, full-vocabulary logits): all 20 files
  byte-identical across unset / unset / copy. Engine line in both copy runs: "STRATA_ROUTER_MODULE=copy: routers of 40
  layers committed from the module's copy (40.0 MiB on 1 devices; bytes identical to the model's)". Not merged (it is the
  scaffold for the trained router; merge with the first trained module or when the owner says).

## Look-ahead learner loss fix - CLOSED 15 Dec: held by the owner ("nothing"), code unchanged in every branch
(branches rt-lafix-q4, rt-lafix-ctl, la-loss-fix-living, rt-lafix-main, rt-lafix-ds kept as they are: not merged, not
pushed, not deleted, ports not tested). Record below.

(original item: owner, 14 Dec: "fix the learner's loss in other branches too")
- **Defect** (native_router.cu la_b_grad_k): with STRATA_LA_EXACT_W = w != 1 the rank weight multiplied each top-32
  element's centred residual while the centring means stayed unweighted. The stated loss L = (1/32) sum_top w_e (d_e -
  dbar_w)^2 + hinge (d = p - label, dbar_w = sum w d / sum w) has gradient (2/32) w_e (d_e - dbar_w); the kernel used the
  unweighted dbar, so its top-block sum is (2/32) sum (w_e - 1)(d_e - dbar) != 0 - not the gradient of L (L does not
  change under a shift of the top block). Live wherever w != 1 and lo < 32: kLaExactWDefault = 4, lo 6, the 35B config
  sets 4.
- **Fix** `rt-lafix-q4` 030d7f99c (off qwen4-load; reviewed): weighted centring means by block sums; w == 1 keeps the old
  code verbatim behind a uniform branch. Same change in the SYCL copy (not buildable here). Host test
  tests/core/la_loss_grad_test.cpp, run: at w=4, lo=6 the new gradient matches finite differences of L (max rel 9e-5,
  NE 256; 5e-5 NE 512), the old fails (rel 1.9) with top-block sum 0.65 / 0.50 against 3e-6; at w=1 old == new bit for
  bit; at lo=40 old and new agree (the defect needs lo < 32). Siblings: one template (NE 256/512), LEARN_NEXT 1/2 use the
  same launch, Q8 path has no gradient, drafter none, tools/predictor none weighted.
- **Branches** (grep of 143 refs: 133 carry the line): kernel byte-identical to qwen4-load on qdh-controller,
  qdh-phase2-q4, living-model(-q4) -> cherry-picked: `rt-lafix-ctl` 9a80c92e4, `la-loss-fix-living` 87672ab73 (off
  qdh-phase2-q4). hotrod `main` has a different kernel body (kLaE) -> adapted port on `rt-lafix-main` (agent). `ds-v41`
  has its own learner (src/dsv41/ds4_lalearn.cu, same defect with `flo`) -> port on `rt-lafix-ds` (agent), to stop
  there untested. Older branches carry it too (not changed).
- **Test isolation:** STRATA_LEARN_PROFILE does not cover the predictor; it is saved beside --expert-profile (the 35B:
  /mnt/nvme/qwen4-pack/learned/predictor-e4a5b7c1fddfcbf0.bin). Tests will run from a copied learned dir (harness being
  written, /root/.claude/jobs/743230e4/tmp/lafix/). Note: my tap recording (14 Dec 23:04-23:10, 1-token replies) ran
  with the learner on and the owner's dir; the identity test now sets STRATA_LA_LEARN=0.
- **Ported, not built:** `rt-lafix-main` fcc8fa28f (hotrod main, kLaE form) and `rt-lafix-ds` 75645136f (ds4_lalearn.cu,
  flo form), host tests in each; reviewed.
- **Test on qwen4-load (15 Dec 01:12-01:38, `/mnt/nvme/strata-data/qdh/router/lafix/ab_q4/`):** the 80 panel questions,
  old (Strata-q4 serving binary) vs new (rt-lafix-q4), 2 runs each, alternating old/new/new/old, every run from the SAME
  copied learned folder (owner's folder hashes unchanged before/after; the engine's own log names the copy). Plain router
  hit rates equal in all runs (76/62/56): same traffic.
  | | d=1 leader | d=2 leader | d=4 leader | resets | answer tok/s |
  | old run 1 / 2 | 89.0 / 89.0 | 81.4 / 81.4 | 74.6 / 74.7 | 0 / 0 | 104.52 / 104.98 |
  | new run 1 / 2 | 88.5 / 88.4 | 80.1 / 80.0 | 73.4 / 73.0 | 0 / 0 | 103.94 / 103.54 |
  Answers: 78 of 80 in every run, the same two items as the baseline (d001 = 34 everywhere, the known ambiguity; d018
  out of tokens), d001 read by hand. **The true gradient predicts worse (-0.5 / -1.4 / -1.5 points, about 5x the
  run-to-run spread) and answers about 1% slower (beyond the spread); the guard fired in neither arm.** Reading: the old
  update = the gradient of the unweighted-centre loss plus a uniform shift on the whole top-32 block, which lifts the top
  block above the hinge set - an unstated term that helps ranking. **Not merged, not pushed** (fails "speed not lower");
  question to the owner. ctl and living builds exist (rt-lafix-ctl, la-loss-fix-living), not tested.

## The router's training signal from published methods (owner, 14 Dec: "take from the published method")
Recipes read (evidence `/mnt/nvme/strata-data/qdh/router/papers/H_*.md`, `I_*.md`; summariser excerpts, to be checked
against the source before any reimplementation). Code: AAR none found; ReMoE repo has no training code; RoMA and TempMoE
repos read.

| Method | What trains / loss (as published) | Needs from the engine | Faithful route on this box | Cost estimate (lead's) |
| --- | --- | --- | --- | --- |
| AAR 2609.20974 (primary) | the original router + A_l, G_l at mid/late attention layers (Qwen3.6: 23, 27, 31); plain next-token loss; AdamW 1e-4, batch 1024 x 512, Tulu-3 (Qwen3.6: 12.8K samples); init not stated | dL/d(router logits) = backward through every later layer of the frozen model (attention, recurrent, HC read/write, quantised experts, head); eager attention weights at the trained layers | a router-logit backward path in the engine for layers >= the first trained layer; none outside (torch here is CPU-only; no Python reference of the hybrid model) | backward re-reads the experts of layers 23-39 from NVMe: about 2x the forward read for ~40% of layers; order 1-2 days per run of 12.8K x 512 tokens; engine work: weeks |
| RoMA 2511.07419 | gates of the LAST 5 layers; CE on the answer + manifold term toward correctly answered neighbours (code may feed r_i from static JSON, making the term inert - to check) | backward through the last 5 layers + head only | the smallest backward of the four; needs answers judged right/wrong | about 1/8 of the forward's expert reads per step; still an engine backward |
| TempMoE 2604.20156 | controller (keep/switch + selection head initialised from the router) by option-critic on reward log p_teacher - log p_student, sampled text; ALSO LoRA + router by backward | sampling + a teacher pass with the original routing (forward only) for the controller part; backward for its LoRA/router part | the controller part is forward-only (fits the engine); published result trades accuracy for fewer switches (MATH 71.5 -> 64.0), so it is not a quality method | two forwards per sample |
| ReMoE trust term 2605.27081 | KL(P || sg(P_ref)) over the full softmax, lambda 0.45, beside CE | router input and the frozen router only | exact, offline, from recorded router inputs (the tap traces) - this is the start-copy anchor | minutes on CPU |
Approximations (ours, not the published methods): gradient through the final norm and head only (skips later layers); zeroth-order
(SPSA / ERL-style) estimates of the next-token loss over a low-rank router correction using forward passes only.
**Owner decision 14 Dec: approved** ("ok to all three"). Order: learner fix tests and merges first, then the copy
identity test, the tap measurement and offline arms, then the backward path (notes agent on branch rt-bwd now).
**Recommendation (as made):** keep AAR's loss as the target and the ReMoE KL to the start copy as the anchor; the first
engine work that makes it faithful is a backward path for the router's logits through the later layers, scoped first like RoMA
(last few layers) to measure its cost, then to AAR's layers. Not built.

## Backward path for the router's logits (owner-approved 14 Dec; stage A = RoMA scope, the last layer)
- **Notes** (rt-bwd 6fdae8112, on qdh-controller 0afadb8d4): no adjoint of any model op exists in the engine; the
  engine's routing = softmax over all experts, top-K, renormalised over the picks (kernels.cu:2264-2300); torch here is
  CPU-only. Lead's corrections: the host GGUF is on the box; the card is an RTX 3060 12 GB (measured), not 24 GB; a
  faithful stage B keeps the HC write-scale and read-gate adjoints (the notes listed them as droppable).
- **Route chosen (lead):** not new CUDA adjoints first, but the engine RECORDS its own forward (an extension of the
  router trace, STRATA_ROUTER_TRACE_GRAD, rt-bwd f5bf5f79d, reviewed) and a torch CPU program differentiates the exact
  chain (tools/router_grad/stage_a.py, rt-bwd 830915e49): renormalised top-K weights -> combine -> HC write -> final HC
  read (per-stream norm, down, silu(lo/HC), up, gated mix) -> Q8_K-rounded head input -> output.weight -> CE, with the
  engine's roundings in the forward and treated as identity in the backward. Faithful to "next-token loss through the
  frozen model" for the last layer's router.
- **Phase 1 run (15 Dec 10:39-10:49, `/mnt/nvme/strata-data/qdh/router/grad1/`):** build of rt-bwd; the scorer's 20
  prompts (5 segments x 256/512/768/1000 tokens, prompt path) recorded with the gradient trace: 20 of 20 chunks recorded,
  0 refused; live learned folder unchanged (hashes). Offline: the routing weights recomputed from the recorded logits
  equal the engine's recorded weights to <= 1.2e-7 on every chunk. **The reconstructed head reproduces the engine:**
  per-token perplexity of the 1000-token chunks from the recorded final residual through the torch head = 1.957 /
  8.85 / 5.50 / 3.03 / 37.5 (code / docs / english / multilingual / agent) against the engine's own teacher-forced
  scorer 1.957 / 8.855 / 5.540 / 2.995 / 34.67 (decode path; the agent segment differs most). Cost on this box:
  4.8 / 7.0 / 8.8 / 10.5 s per chunk of 256 / 512 / 768 / 1000 tokens, peak RSS 4.3-5.4 GB (float32). dL/dW of layer 39's
  router written (gradout/dW.npy); the largest per-expert gradient is expert 162 (sum |dL/dz| 359, median 10).
- **Phase 2 running:** the real-data check in float32 (the float64 check hit the 4 GB cap) and the engine finite
  difference through STRATA_ROUTER_DELTA (expert 162 along its gradient, alphas +-1e-2 / 3e-3 / 1e-3).

## Decisions needed from the owner
(collected in the final report)

## 15 Dec 2026 (main session): gradient check, final numbers
Layer 39 (last), expert 162, rank-1 side file along its own gradient, 20 prompt chunks (5 texts x 256/512/768/1000 rows), Unsloth UD-Q4_K_XL 35B.
**A. Measured with the torch head on the engine's recorded final residual** (`stage_a.py loss`; grad2/loss_delta_*.json; base total 24401.267):
| alpha | measured change | predicted | ratio |
| --- | --- | --- | --- |
| -0.010 / +0.010 | -135.7 / +104.7 | -53.8 / +53.7 | 2.52 / 1.95 |
| -0.003 / +0.003 | -34.9 / +24.8 | -15.7 / +15.7 | 2.22 / 1.57 |
| -0.001 / +0.001 | -7.3 / +7.2 | -4.3 / +4.3 | 1.68 / 1.66 |
Curvature term at 0.001 is -0.04 (nothing): not curvature, a factor of about 1.7 in the linear regime. The f32 check of the torch head was killed at the 2 GB cap (exit 137): not yet done.
**B. Independent forward-only measurement with the engine's own teacher-forced NLL** (`rt_fd.sh`, `quant_quality run`, exact regime: stand-ins/mask/learners/layer-live/tuner off, expert-cache 1, fp16 K/V; two base runs bit-identical, base NLL 24453.148; outputs `router/fd1/`, tool `tools/router_grad/fd_engine.py` on branch rt-spsa `eca653a90`):
| analytic direction | measured odd part | predicted | ratio |
| --- | --- | --- | --- |
| alpha 0.01 | +115.6 | +53.7 | 2.15 |
| alpha 0.003 | +34.3 | +15.7 | 2.18 |
| alpha 0.001 | +6.1 | +4.3 | 1.41 (noisy: bf16-realised delta) |
Random rank-1 direction (rand0): predicted odd part 0.001-0.017, measured +0.014 (0.001), +0.458 (0.003), -1.213 (0.01), i.e. 30-80x the smooth prediction.
**Reading:** the torch head is not the cause; the gap is real and about 2x; the smooth gradient is missing an effect that is much larger than predicted for random directions: top-k set changes are the prime suspect (agent a308 is comparing the picks base vs perturbed on the recorded traces; findings go to docs/qdh-proposals/router_grad_discrepancy.md on rt-bwd, `b7979ec2e` has the factor table: no wrong term found by reading). The driver's `table` subcommand printed only its header on this data (bug to fix); the table above was computed by hand from nll.json and plan/plan.json.
**Gate (design 10.2.1):** not passed; no router is trained on this gradient.

### Update (15 Dec, evening): the gradient gap explained
Top-k switches (expert 162 entering/leaving the 8 picks) explain 85-104% of the measured-minus-predicted gap at every alpha; on rows with unchanged picks measured/predicted is 0.95-1.10: the analytic gradient is correct for the smooth path. Details and consequences: DESIGN-router.md 10.4; data `router/flips/`, tool and note on rt-bwd `d34d871ed`. Open: flip_analysis on the random direction; the jump term for training (record ranks 9-12 outputs near the boundary, or forward-only estimates).

### 15 Dec: jump term, stage 2 (branch router-jump)
Step 1: `grad_chunk` returns g_bo (test_stage_a 7/7). Step 2: the offline expert output from the GGUF does not match the recorded y within bf16 noise (median 1.84%, max 4.9%, slope 1.000; input bf16 rounding alone 0.14%; Q8 activation rounding does not explain it). Real-data jump run NOT done (stopped at the gate). Details and the next test: DESIGN-router.md 12.8.
15 Dec (follow-up): Q8 activation rounding does not reduce the offline error (1.84% -> 1.79-1.96%); the engine's layer-39 expert bytes equal the GGUF's Q5_K/Q6_K (native_experts.txt), so the weight-format reading is refuted. The 1.8-2% per-expert error is still unexplained; step 3 not run. See DESIGN-router.md 12.9.

15 Dec (branch router-rec, engine 4bd0c4289, not built): `STRATA_ROUTER_TRACE_SCORES=N` writes the router's top-N ids and logits of each decode row to `<trace>.scores` (RSC1); reader tools/router_grad/rtr2_scores.py (22/22 synthetic checks); DESIGN-router.md 12.11.

15 Dec (later): first real-data jump-term result (DESIGN-router.md 12.10). All six recorded perturbations, 20 chunks, 12,660 rows: flip counts reproduce 15 Dec (276/209/83/67/21/12); smooth-only measured/predicted 1.57-2.52; smooth+jump measured/(smooth+jump) 0.94-1.15. The candidate-output sensitivity (+-2%, 5 seeds; +-5%) moves the entering sizes by about 1%. The jump is off by 7-27% on the flip rows, so the agreement is partly offset error. Test_jump_term: 24/24.
15 Dec (router-jump2): second-order correction to the flip-row jump (DESIGN-router.md 12.12). Held-out (fit chunks 0-9 / eval 10-19, and fit +-3e-3,+-1e-3 / eval +-1e-2): the second-order term 0.5 d^T H d cuts the flip-row median error from 0.24-0.25 to 0.105-0.115 (entering 0.26 -> 0.13-0.15, leaving 0.23 -> 0.08); totals move to 0.96-1.03. Fitted factor and linear corrections do not generalise and are rejected. Recommended: second order only (no fit). Per-row records reproduce the 12.10 totals. Open: per-row noise floor of the float32 exact loss; the peak RSS of 2.4-2.8 GB against the 2 GB scope was observed, not explained.

### 15 Dec: attention-weights recording (branch router-attn)
Merged rt-attn (AAR module and ATTNW trace) onto router-jump f561370b5 with no conflicts. align.py read the ATTNW (0xFFF9) and MIXPART (0xFFFC) records as decode records; fixed (cba2b96f1, tools/qdh/test_align_rtr2.py 5/5). Layout and status: DESIGN-router.md 12.13. Header scan of the attn1 file (H = 2048) parses 181 records after byte 4770032. C++ read by hand: no definite compile errors; nothing built or run.


### 15 Dec (router-train): window expert chooser, first training run started
DESIGN-router.md section 15 defines the task (input x_t and the attention window of the nearest attention layer, target = the model's own picks for the next W tokens, recall@N and placement against LRU). Code: tools/router_train/ (build_dataset.py, model.py, train.py, eval.py, run_all.sh, test_router_train.py: 9 synthetic tests pass). Data: attnw_test trace, 126,600 rows (10 attention layers x 12,660 prompt tokens), 532 MB shards; split by request 14/3/3. Model: frozen W_r, factored gate r=32, trainable 918,080. Training is running from run_all.sh (W=4, 8, 1; attention and x-only), log /mnt/nvme/strata-data/qdh/router/train/train.log; results in eval_W<w>_test.txt when done.
- Results (same day, test requests 5, 7, 20): window chooser beats the own router and the frequency baseline at every W and N. The attention window adds only +0.01 to +0.02 at R@8 and R@16 (W=4 and 8); at R@32/64 x-only is level. So the attention recording is not needed for most of the gain on this data; it is only needed for decode-time attention, which is not recorded (prefill only). Section 15 has the full tables.
- 16 Dec (router-train, leakage): the request-level split was LEAKY (the 20 attnw_test requests are 5 texts at 4 prefix lengths, verified by token prefix). Corrected: leave-one-text-out over the 5 texts plus 240 distinct attn1 texts (130 used), 5 folds x 3 seeds x windows 1, 4, 8, two settings (90 configurations). Corrected: on unseen d5 texts the learned chooser does NOT beat the model's own router (R@16 0.08-0.19 lower) but beats frequency; it beats the own router only on unseen attn1 texts with 100 training texts (+0.11 to +0.26). Attention vs x-only: small consistent +0.001 to +0.008 R@16. DESIGN-router.md 15.1.

16 Dec (donor value test, branch donor-value): DESIGN-router.md 13.1 (inventory; QFN recording of grad1 found and checked). Value test on 12,660 grad1 rows: the donor's mapped output RAISES the host loss (+24 / +48 / +96 nats at w 0.05 / 0.1 / 0.2, above the shuffled and mean nulls); no cheap gate recovers the oracle gain; forward map test R2 0.085, return map end-to-end R2 0.10. Gate 1 not passed. See DESIGN-router.md 13.2-13.3.

16 Dec (stand-in test, branch standin-test): DESIGN-router.md 17. Inventory only, no comparison run. The subfit sample files that exist are H 2560 / 48 layers (9 identical copies, 2,875 stand-in records), not the 35B; no 35B sample file exists and every 35B learned file has 0 pairs. The recording needed for the test is in 17.1; the step-2 comparison code was not written. Test: tools/router_grad/test_standin_inventory.py, 9/9 pass.

16 Dec (correction to the stand-in test line above, after the coordinator follow-up): a 35B sample file WAS written on 14 Dec (22:38 run, 1,537 records) and is not on disk now. The 16 Dec 00:54 recording wrote nothing because the sampler also needs STRATA_FRAGILE_RECHECK=1 (verify.cpp:3944, 3952). Corrected recipe and volume in DESIGN-router.md 17.1.
### 15 Dec: decode attention window, stage 1 (branch decode-attnw; not compiled, not run)
`STRATA_ATTNW_DECODE=M` (with STRATA_ROUTER_TRACE) writes the head-mean attention window of every decode row at every QSA layer to `<trace>.attnwd` (RAD1); recording only, default path unchanged (guards in DESIGN-router.md 16.7). Reader and tests: tools/router_grad/rad1.py, test_rad1.py (16/16 synthetic checks). Gate checker: tools/router_grad/check_attnwd.py (dump AWD1 vs attnw_reference.py; self-tested on synthetic data). Refused with one line for KV streaming, the split attention, and the lane-cell, pre-sm_75, INT8 v3 and gfx906 swizzle chunk variants. Open: the 35B serving variant and branch, the 1% overhead gate, the gate (a) comparison on the GPU. DESIGN-router.md 16.7 and 16.8.
