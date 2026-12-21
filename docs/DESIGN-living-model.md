# The living model: a system that slowly rewrites its router and experts

> **CLOSED (21 Dec 2026).** The living model (Qwen3.8 experts brought in where they add quality; the "QDH" line) was
> paused on 17 Dec 2026 and is not delivered. Measured (START HERE below): a donor row at layer 0 gave 16 of 16 against
> 13 of 17 on one set (p = 0.058); a pool of five donor rows was 32% slower with nothing extra solved; a donor at layer 39
> raised the loss; layer 0 selection did not lower it. Dropped: cross-model expert mixing. Not delivered: the trained
> router of section 0. The PARK / UNPARK commands and the two-process donor hand-off that came after are in
> [HANDOFF.md](HANDOFF.md). The text below is the historical plan.

**Status 17 Dec 2026: paused, waiting for Qwen4 Air - see START HERE below.** **Revision 16 Dec 2026 (owner's direction; section 0 is the current plan).** The 35B gets additional experts and layers of its own,
trained with the base frozen, called only when needed, chosen by a trained router that also reads attention. It replaces the donor
plan (Qwen3.8 experts mapped into Qwen4) as the next work. Where sections 1-8 disagree with section 0, section 0 holds.

## START HERE: where we left off (17 Dec 2026)

**State: PAUSED, waiting for Qwen4 Air** (owner, 17 Dec). Resume when Qwen4 Air, or another clearly stronger model of the same family as the
35B host, has open weights. As of 17 Dec 2026 Air is only an unofficial mention (a pull request name); no model card, no weights.
`main` carries the finished features; this branch (`living-model`) carries every experiment, with the code, the tests and the numbers.

### What was measured (one RTX 3060 12 GB, 31 GB RAM; sections of DESIGN-router.md and this file in brackets)
- **Donor row, layer 0, fixed donor expert** (DESIGN-router 10): d089 13 of 17 right host alone vs 16 of 16 with the row (p = 0.058; the 20 new runs alone p = 0.5);
  no shorter answers; the row costs 8.5% speed; on the hard questions no extra answer. **Donor pool** (5 rows): 32% slower, nothing extra solved; stopped.
- **Donor value at layer 39** (DESIGN-router 13): the donor raised the loss. **Layer 0 selection**, 18 donor experts, no training: none lowered the loss;
  the router's picks were no better than random (mean change +0.017 vs +0.018 nats); the permuted-map control was clearly worse (+0.053).
- **Qwen3.8 as a teacher**: on the nine questions the 35B missed it solved 4, got 1 wrong and 4 ran out of the 600 s (it writes about 26 tok/s). Next-word loss
  per text: better than the 35B on english, multilingual and agent text (agent 1.57 vs 3.63), worse on code and docs. Published scores: 91.7 vs 86.9 GPQA but 58.7 vs 61.8 DeepSWE.
- **Matching Qwen3.8's last-layer state through the shared vocabulary, no regression** (section 0.6, tools/expert_train/match.py): applied per token with the teacher present,
  KL to the teacher falls 20 to 40% on all five texts. A directly written memory, shuffled and mean controls and ridge regression do NOT transfer across texts
  (the direction of the nearest stored state has cosine 0.09 with the needed one). Only the agent text gained within itself. Untested: a trained new expert on far more text.
- **Entropy demand gate** built and unit-tested, its usefulness not shown (the host is sure most of the time: mean entropy about 0.2 nats). **Outcome-reward trainer**
  (tools/qdh/train) built, 73 tests, never run on the GPU (probe: the cheap problem sizes need a per-family mix, 180 s cap).
- **DFlash2 on Qwen4** (main has it, opt-in): about 83% of reached drafts accepted (MTP head 80%), 3.0 tokens per round vs 2.6, 91 vs 96 tok/s. The old "19%" was a bug fixed
  earlier plus a counting artefact (drafts after a rejection are counted as offered). The two switches on this branch (STRATA_DF2_MINP, STRATA_DF2_ADAPT) did not help:
  dropping the min-p gate 65 tok/s, adaptive depth 89 tok/s vs 91 default.
- **Looping on Qwen4**: runs in own mode (no trained Qwen4 adapter exists), about 25% slower; no quality claim.

### What is on `main` (finished) and what only here
- main: LoRA adapters (`--lora PATH[:SCALE]`, PEFT folder or GGUF; refuses router, experts, embeddings, MTP, DoRA and the GDN in_proj_a / in_proj_b),
  README corrections (loop, DFlash2), community bench pages. - Here only: donor row/pool/gate, the trainer, window chooser, router jump term, the new-expert trainer and
  pack converter, the KD data capture scripts, DFlash2 gap switches, and the scripts of every run above.
- **The real LoRA example**: AtomicChat/Qwen4-35B-A3B-Pi-LoRA (Apache-2.0, rank 8, alpha 16, layer 39 `q_proj` and `v_proj` only, 0.4 MB). Per its README it was trained by
  reinforcement learning inside the Pi coding agent with a pass/fail grader (checkpoint 70) and passes 85 of 96 held-out UltraTerminal attempts vs 79 for the base model (their numbers,
  not reproduced here). On our engine it loads in both formats, shifts next-word probabilities by a mean 0.009 nats and costs no speed. It is the template for the plan below:
  a small adapter at layer 39 trained from outcomes, with the base frozen.

### How to resume (in this order)
1. Check Qwen4 Air. With a host and a clearly stronger same-family donor, re-run the cheap tests first: next-word loss of both per text (tools/expert_train/match.py), then the donor
   value test at layers 0 and 39 (DESIGN-router 13). If the stronger model is not clearly better, stop.
2. If it is: train new experts / a LoRA at layer 39 against its probabilities with the DistillKit loss (tools/expert_train/kd_loss.py). Fix first: `test_newexp.py`
   finite-difference test fails (worst relative error 1.2e-3, docs/EXPERT-TRAINING.md 5). The 5-text set is far too small: the capture scripts for 300 prompts are written, not run
   (tools/expert_train/kd, about 2.8 GB of disk, 1.5 to 2.5 h with 8095 down).
3. A trained adapter is applied with `--lora` (main). Gate it with outcome checks read by hand, as before.

### Known problems left open
- `test_newexp.py` finite-difference test fails (above). - The scorer (tools/quant_quality.py) crashes with `--loop-adapter own` on every build tried ("route_cfg_set_experts ... was not called"),
  so the loop path's byte identity is not tested there; loop-on was only smoke-tested through the server. - LoRA: not tested with long prompts, nor on a GPU with Qwen3.8 shapes; the GDN
  in_proj_a / in_proj_b hook changes the base result even at scale 0 (found by bisection, 17 Dec) and is refused until fixed. - DFlash2: the debug line compares different tokens, cold-start beyond round 4 not logged.
- Disk (17 Dec 2026, done): the NVMe was cleared. The raw recordings of the donor experiments (gate, router, thought; about 240 GB), Qwen3.8 (111 GB, re-downloadable), the old packs
  and build scratch are DELETED, so the offline jump-term, attention-window and donor-gate analyses need re-recording to run again. The RCO 35B, the server's own files and the small results
  moved to the SATA SSD (below). The NVMe now holds only the DeepSeek V4.1 Flash 1214 download (AtomicChat GSQ-RCO IQ2_XXS + Engram Q3_K, 222.9 GB, 7 files, in
  /mnt/nvme/models/deepseek41-flash-1214; expected sha256 in EXPECTED.sha256 there; `hf download` is resumable) and three small helper model folders. AtomicChat is a third-party publisher: unverified on our engine.

### Where things are
- Scripts of every run in this note: `tools/qdh/runs-2026-12/` (copies; they use the session's job temp folder and the 8095 lock procedure). Small result files that were kept (not in git):
  /home/Projects/serving/keep/qdh and /home/Projects/serving/keep/ds-packs (the DeepSeek 1017 learned packs). The raw data they came from is gone (see Disk above).
- The server (8095) runs entirely from the SATA SSD: model /home/Projects/models/qwen4-35b-a3b-gsq-rco (RCO 35B; the Unsloth 35B model files were deleted, its vision and MTP folders kept),
  pack, learned files, prompt cache, serving binary, MTP head, DFlash2 pack, vision build and the Pi LoRA under /home/Projects/serving. The generator of the server settings is make_qwen4_cfg.py in the job temp folder.
- Do not push anything here to `origin` (Niko1221/Strata); the only push remote is `hotrod`.

## 0. The plan (16 Dec 2026)

### 0.1 What is built

- **Base:** Qwen4-35B-A3B (GSQ-RCO), frozen. No weight of the model file changes.
- **New experts:** a few per layer, the host's own expert shape, initialised from host experts, trained on the host's own hidden state.
  They sit **beside** the router's top-8 with their own weight, not inside it, so with the switch off the output is byte-identical.
- **Extra layers:** extra loop passes over a layer range with a trained adapter, taken only on demand.
- **Router:** the model's own router unchanged, plus a small trained part that decides (a) whether this window needs more, (b) which new
  experts, (c) whether to take an extra pass. Inputs: the hidden state and the attention-mixed state. Each use carries a cost.
- **Teacher (16 Dec, owner: the DistillKit way):** Qwen3.8 on HotRod, offline. It answers a broad general prompt mix (no verified-answer
  requirement); the new experts learn its top-k probabilities (that the two tokenizers match is to be checked).
- **Tiers:** common base experts on the card, the rest in RAM/SSD as today; new experts live in RAM or on the SSD.

### 0.2 Why the donor plan stopped

Qwen3.8 experts need a map into and out of Qwen4's state; return-map R² was 0.58 at layer 0 and 0.10 at layer 39. At layer 39 the donor
raised the loss; on five hard questions the fixed row solved nothing more; the pool arm was stopped. Experts trained on the host's own
state need no map. **Nothing yet shows that new experts help**; step 1 below is that test.

### 0.3 Every HotRod feature and its job here

State: **as is** = used unchanged; **extend** = small addition; **port** = exists, not ready for this model; **new** = not built.

| Feature | Job in this plan | State |
| --- | --- | --- |
| VRAM expert cache, adaptive swaps | keeps the common base experts on the card; a new expert earns a slot only by use | as is |
| RAM tier, page cache, SSD reads | home of the new experts; same tiers, no second cache | extend (the donor pool's own `DonorTier` is dropped for the engine's expert source) |
| CPU expert pool | computes new experts that are not on the card, no VRAM for them | extend |
| Read-ahead and I/O threads, O_DIRECT | reads the new experts the router asked for before the layer needs them | as is |
| Look-ahead learner and predictor file | also predicts which new experts the next layers will call | extend |
| Live learner (`LaLearn`: rank 4/8/16, held-out score, 90% decision, rollback) | the live update of the router's trained part | extend |
| Window chooser (branch router-train) | picks experts for the next window; beat LRU on unseen text (prompt rows only) | extend, add the engine path |
| Attention-window recorder, decode-attention kernel | the attention input, recorded for training and then live | recorder as is; decode kernel written, not built |
| Router trace and score recording | training data from real traffic, switch off costs nothing | as is |
| Router jump term | correct training signal when a small change flips a pick | as is (offline) |
| Loop pass choice (`STRATA_LOOP_SKIP` / `STRATA_LOOP_MORE`: per-window confidence from the drafter, learned thresholds, shadow windows as the check) and `--loop-auto` | the router's ready-made decision for whether a window takes the second pass, stops after one, or takes more; also on the prompt read | extend (written for own mode; `OWN_MODE_LEARNER.md` 9.12 says unbuilt but later text mentions fixes on 12 Dec: its real state is to be checked) |
| Demand gate (entropy) | first "needs more" signal; replaced if the trained one is better | as is (built; speed and usefulness not measured) |
| Outcome-reward trainer | tunes thresholds and costs from right/wrong answers and length | extend (not yet run) |
| QDH row hook (additive expert beside top-8) | the attach point of the new experts, without maps | extend |
| Loop passes, loop adapter, pass-2 planner | the "extra layers", on demand; new experts live in pass 2 | by code, runs on Qwen4 only in own mode (no trained file; branch q4-loop); not yet run on a GPU |
| Stand-ins and their learners | unchanged for base experts (ranks 3-7, weight under 0.099). New experts are never stood in for | as is |
| Mask | applies to base experts only; new experts are excluded, or their rare use would mask them | extend |
| Re-check (fragile, stop) | offline: marks tokens and answers where the model was unsure, as training samples; stays off in serving | as is |
| MTP drafter | unchanged; drafts are verified by the model with the new experts applied, so output stays right and acceptance may fall | extend (verify path) |
| Layer-major prompt reading | new-expert reads batched once per layer | extend |
| K/V streaming, 262K context, fused top-8 router, mode by fit | unchanged; the new columns are computed beside the fused kernel | as is |
| Prompt cache | the saved conversation key includes the new experts' version | extend |
| Calibration and tuners | learn the gate and costs on this PC by default | extend |
| IQ pack and converter | puts trained new experts into the format the kernels read | new |
| Monitor and About pages | switch, new-expert picks, gate state, extra passes | extend |
| Vision | unchanged | as is |
| Low-rank copies, route prior, HC and GR kernel switches | unchanged, outside this plan | as is |
| Donor pool, donor maps, donor stand-in test | stopped; code stays on its branches | - |

Missing altogether: **training of expert weights**. The last layer's gradient can be computed from recordings; anything deeper needs a
backward pass through the model's layers, which does not exist here, and may not fit 12 GB.

### 0.4 Order of work (each step gates the next)

| Step | Work | Passes if | Engine change | GPU/8095 |
| --- | --- | --- | --- | --- |
| 1 | Train a few new experts at layer 39 offline, from recordings plus the teacher's top-k probabilities | loss on text never trained on beats the plain 35B and a same-size adapter control | none | recording only |
| 2 | Train the router to call them sparingly (cost per use; with and without attention input) | same gain with few calls | none | none |
| 3 | Load them through the row hook and the real tiers | switch off byte-identical; right answers rise on a panel, read by hand | yes | yes |
| 4 | Deeper layers: build the backward pass, train at several depths | gain over step 3 | training side | yes |
| 5 | Extra loop passes on demand (run own mode on Qwen4 first) | gain on hard questions; easy ones keep their speed | yes | yes |
| 6 | Live learning of the router's part, with held-out check and rollback | better than the frozen step-3 router on later traffic | yes | yes |

**Pass condition throughout:** right answers, read by hand. Speed is reported as a distribution, not capped; an easy question should
take no new expert and no extra pass.

**If step 1 shows nothing:** it does not rule out deeper layers, only the cheap version; decide then whether to pay for step 4.

### 0.5 Open, for the owner

- Nothing on the data: general prompts, distilled from the teacher.

### 0.6 Own distillation: match the larger model's hidden state, no regression (owner, 16 Dec; under test)

- **Target:** the teacher's (Qwen3.8) hidden state, not judged answers. **Coordinate:** the 35B's own state space; the 35B is unchanged.
- **Bridge, from weights and states only:** the two models share the vocabulary. Read each state through its own output head; the
  difference of the two token distributions, pulled back through the 35B's head and final norm, is the direction in the 35B's space.
- **Write, not fit:** a new expert stores (35B state -> direction) entries directly; no solve, no gradient steps, no stored answers.
- **Limits:** only what shows as a token preference crosses over (most at the last layer, less earlier); the teacher must read the same
  text (idle time); direct writing may memorise and not generalise.
- **Test (CPU, being built):** plain student and teacher, the direction applied directly (upper bound), the written memory, controls,
  ridge regression as a reference only; held out by text.

**Result (17 Dec; 5 texts, 998 rows each, leave-one-text-out; branch expert-train, `match.py`, result in
`/mnt/nvme/strata-data/qdh/expert-train/qfn_lastlayer/match/`):**
- The direction itself works: applied token by token with the teacher present, KL to the teacher falls 20-40% on all five texts and
  next-token loss falls on all five (agent 3.63 -> 3.07, english 1.71 -> 1.53).
- Written memory across texts: no change (about 0.001), the same as shuffled, mean-direction and ridge controls.
- Not a fault in the read: a stored state returns its own direction exactly. A similar state's direction is nearly unrelated
  (cosine 0.09), so nothing recurs to be remembered.
- Within one text (first 700 rows stored, rest read; setting picked on the read rows): only the agent text gained (KL 3.71 -> 3.39),
  english and code did not.

The DistillKit-style capture (branch expert-train) is prepared, not run, and held.

Related router detail: `DESIGN-router.md` sections 14-16 (branch router-train); 14.1-14.3 (branch router-rec).

---

**Revision 14 Dec 2026.** What changed: sections 3.2 and 3.3 now describe the router of [DESIGN-router.md](DESIGN-router.md) - one
trained router across all layers that reads what each layer's mixing step brought in, says what to load ahead, commits the
selection and may point to donor experts, with the model's weights frozen and the router starting as an exact copy of the model's
own. The router's training signal (§3.2) is taken from published router-only methods on frozen models: AAR as the primary, with
RoMA, Temporally Extended MoE and ReMoE's KL trust term as alternatives under comparison; the comparison is pending and the choice is
the owner's. Section 7 no longer sets the router's target; its sentences about the router are amended, and the rest of it stands.
Why: two measured facts. (a) The wiring from the weights: each router's sensitivity to what its layer's mixing step writes is at or
below chance - 35B: attention layers 0.85x chance in gain and 0.66x in subspace share, recurrent layers 0.99x and 0.90x; QFN: attention
0.91x and 0.72x, recurrent 1.06x and 1.00x (STATUS-router.md, b). (b) The fixed rank-1 router push along the measured "already had"
direction gave no gain and one wrong answer, and was disqualified (DESIGN-router.md §7). The earlier text of 3.2 and 3.3 is kept
below the new text, marked as superseded.

*Design note, 8 Nov 2026. Builds on [DESIGN-planned-moe.md](DESIGN-planned-moe.md). Everything is learned from the user's own traffic
(self-learned only: no downloaded expert lists, no outside domain variants).*

## 1. The idea

The model on disk stays the base. Around it the system keeps **deltas it learns while serving and while idle** - router updates,
small corrections that let hot experts stand in for cold ones, earlier routing - and promotes a delta only after it passes a gate on the
user's own past traffic. Over weeks the model it runs drifts toward the efficient design: a small working set in VRAM that is known
early, and everything else in a **masked set** on the NVMe that is kept intact and read exactly when it is needed.

## 1.1 What we already have, and the role each part takes

| Part of the engine today | Its role in the living model |
| --- | --- |
| VRAM expert cache, RAM tier, page cache, the ring | the three tiers: VRAM (working set), RAM tier + ring (next set), NVMe (masked set) |
| Stand-ins (residency-biased routing) and their self-tuning budget | today's substitutes; absorption (§3.1) grows them from one learned scale per pair (stand-in learn) into a low-rank correction |
| Stand-in learn / stand-in balance tables | the first learned deltas - the format and save/load pattern the delta framework (§5 step 2) generalises |
| The mask (old rule, and the opt-in resident rule) | the boundary of the masked set; the resident rule's SSD-demand counter is the cost signal, its control windows are the canary mechanism (§6) |
| Mask floor + top-rank logit gate | exact-fetch rule "distance" (§2.1): a pick too far from its substitute is read exactly |
| Fragile / flip re-check (exact re-runs) | the teacher: exact outputs for every learner, and exact-fetch rule "disagreement" |
| Stop re-check | a quality guard, and the stop-continue rate in the gate |
| Look-ahead learner (+1/+2/+4) and its predictor file | the planner and early routing (§3.3); its file is already a persisted, released learner |
| Auto budget / mask tests, the tuners | the engine improving itself (§7.4), made a loop |
| Prompt cache (save before a switch, conversation key) | conversation sessions; its conversation key is the capture's key (SPEC-capture A) |
| MTP drafting, K/V streaming, PCIe balance, read-ahead | the speed layers - unchanged, the deltas run through them |
| MMLU-Pro set, speed tests, server tests | the held-out panel and the build gates (§6) |

## 2. Three tiers

| Tier | Where | What it is | How it is used |
| --- | --- | --- | --- |
| **Working set** | VRAM | the experts the current conversation uses, routed exactly | every token |
| **Next set** | RAM | the planner's likely next experts, and the absorbed experts' corrections | read ahead, swapped in at refreshes |
| **Masked set** | NVMe | masked experts - never deleted, kept at full fidelity | **read exactly only when a rule in §2.1 fires**; often read -> back in the working set |

The mask is the boundary between the masked set and the rest. A masked expert's work is done by a resident expert plus its learned
correction (§3.1), so it costs nothing - until the model needs the real thing.

### 2.1 Exact fetch: when a masked expert is read
A masked expert is read from the SSD and used exactly (the same path the stand-in re-check uses today) when any of these fire - all
measured, none guessed from text:
- **Uncertainty:** the token's top-two gap is small against the substitution's risk (the fragile re-check's test).
- **Distance:** the router scores the masked expert far above its substitute (gap beyond the stand-ins' edge) - the correction is being
  asked to cover too much.
- **Disagreement:** an exact re-run shows the substituted token would have flipped, or the stop re-check continued an answer.
- **Demand:** the request asks for depth (a high reasoning effort, or a request flag) - the user pushes it hard on purpose.
- **Drift:** the correction's measured error for this expert has grown since its last check.

### 2.2 Promotion and demotion
- **Promotion:** every exact fetch is a training sample for the expert's correction, and an expert fetched often is promoted back
  to the working set or the next set (unmasked, given RAM).
- **Demotion:** an expert neither routed nor fetched for long moves down a tier; at the periodic repack (§3.4) its bits
  may be lowered. It is never deleted - the original stays in the base file.
- **Idle refit:** the idle-time trainer replays the day's samples, refits corrections, re-runs the gate, and repacks.

## 3. The learners (in order of SSD bytes saved)

### 3.1 Absorption: hot experts learn to stand in for cold ones
Each SSD read of a cold expert gives its exact input x and output y for free. A low-rank correction (rank ~16, ~0.1% of an expert) is
fit so that `resident stand-in(x) + B·A·x ≈ y` - plain regression on one expert, no backpropagation through the model. It extends today's
stand-in learning (one scale per pair) to a matrix. When an approximation passes the gate, its expert can be moved to the masked set.

### 3.2 Router co-adaptation: the router of DESIGN-router.md
One trained router for the whole stack, designed in [DESIGN-router.md](DESIGN-router.md), which is the reference for it (not repeated
here). It reads what each layer's mixing step brought in from the past, says what to load ahead and commits the selection for the
layer, and may point to donor experts as well as the host's. Only the router's parameters are trained; the experts, attention,
recurrent layers and any donor stay frozen. It starts as an exact copy of the model's own router, so with it switched off the engine
runs the model's own router.

**The router's training signal.** Taken from the published router-only methods on frozen models, not from a reward or preference of
our own (§7.1):
- **AAR** (arXiv 2609.20974, primary): next-token loss, with the router and a small added part trained and everything else frozen.
  GSM8K 51.99 -> 55.36 over routing-only tuning on OLMoE; MATH-500 78.47 -> 79.60 on the 35B (spreads overlap); all-layer use costs
  MMLU -2.1, so mid and late layers are the working setting.
- **RoMA** (arXiv 2511.07419): task loss plus a routing-manifold term that pulls a sample's routing toward that of similar samples the
  model answered correctly. Averages 67.6 -> 76.2, 66.6 -> 74.7, 74.0 -> 79.5 (the report does not pair these with models).
- **Temporally Extended MoE** (arXiv 2604.20156): reward is the original model's log-probability difference, trained by policy
  gradient; it trades accuracy for fewer expert switches.
- **ReMoE** (arXiv 2605.27081): a KL trust term to the original router; MMLU essentially unchanged, GSM8K and IFEval slightly down
  (summary figures).

The comparison of these is pending; the choice is the owner's.

### 3.3 Routing that moves earlier
The router's load-ahead output is its early part (DESIGN-router.md §4). The look-ahead already predicts layers +1, +2 and +4: 89 / 80 /
72% of the needed experts today, against 77 / 65 / 54% for the plain router. Its nominations go to the existing read-ahead and
promotion machinery, unchanged; the committed picks are the router's own, and a committed pick that is not resident is served by the
stand-in rule. The aim is that agreement rises layer by layer over the weeks, so that routing is decided 1, then 2, then 4 layers
early; it is measured per layer (DESIGN-router.md §8).

> *Superseded text of 3.2 and 3.3 (8 Nov 2026; kept for history, not the design):*
>
> *3.2 Router co-adaptation.* Low-rank updates to each layer's router matrix (and the per-expert bias of "Rewiring Experts on the
> Fly"), trained against the exact router's choices (KL anchor) plus a byte cost per tier. Routing concentrates on the working set -
> only as far as the gate allows.
>
> *3.3 Routing that moves earlier.* The look-ahead already predicts layers +1, +2, +4 (89 / 80 / 72% of the needed experts today, plain
> router 77 / 65 / 54%).
> - *Confident prediction is used:* when the learned guess for layer l is confident, the engine routes on it and keeps layer l's own
>   router as a check; a mismatch is a sample (as the stop re-check is).
> - *The router is rewarded for agreeing with the early guess* (in §3.2's loss), so router and predictor converge from both sides.
> - Over weeks the agreement rises layer by layer: routing decided 1, then 2, then 4 layers early - the pre-gated design, learned live.

### 3.4 The periodic repack (weekly)
Masked experts' corrections are folded into the pack's side file; bits are re-allocated by measured use (more for the working set,
fewer for the long-unused); the planner's sets are re-clustered. Raising bits needs the original weights (the model's own download).

## 4. The gate (every delta, every promotion)
A change is promoted only when, replayed on the user's own past traffic: the divergence from the exact model stays under its bound, the
flip, stop-continue and exact-fetch rates do not rise, and a sample of answers is read by hand (degeneration and degradation reported
apart). Otherwise it is rolled back. Deltas are versioned on the NVMe; any version can be switched off with one flag.

## 5. Build order (one concept at a time, each tested before the next)
1. **Capture:** sample cold-expert inputs and outputs, and every layer's router logits, into a ring on the NVMe.
2. **Delta framework:** base + versioned deltas applied in the kernels; the gate; rollback; one flag per learner.
3. **Absorption (§3.1)** with the exact-fetch rules (§2.1): measured as SSD bytes per token, tok/s, exact-fetch rate, quality by hand.
4. **Router co-adaptation and early routing (§3.2, §3.3):** measured as early-guess agreement per layer over the weeks.
5. **Promotion, demotion and the repack (§2.2, §3.4).**

## 6. Does it hold? The validation that runs beside the learning
- **A held-out panel the learners never see:** the 40 MMLU-Pro questions, an agent task set (multi-step tool use), long-context needle
  and recall at 64K / 128K / 256K, and a fixed set of the user's own past prompts split by time (train on older, test on newer). Run at
  every promotion and every night; a score below its band blocks the promotion.
- **A frozen-base probe:** a fixed probe set whose next-token distributions are compared with the untouched base model's (KL). Drift is
  allowed to grow only as fast as the panel stays flat.
- **Canaries:** a new delta first serves a share of requests (as the mask's control windows do), compared live with the current version
  on the same signals; it is promoted only when it is at least as good.
- **Collapse watch:** answer diversity on the panel (distinct correct reasoning paths, not one memorised path) - the "consensus trap"
  that label-free RL is known to fall into.
- **Reward-hacking watch:** for every learned reward (§7), a sample of the episodes it rewarded is read by hand.
- **One switch, always:** every learner has its own flag, every delta a version, and the base file is never written. Turning the living
  model off returns exactly the base model.

## 7. Recursive self-improvement: RLHF signals, weight-space programming instead of training

The loop of autoresearch and OpenEvolve - **propose -> evaluate on the panel and canary -> keep only if better -> repeat** - with the
gate of §4 as the evaluator. What changes behaviour is **not fine-tuning**: the system computes direct, closed-form weight edits itself,
from the standard RLHF signal, and folds them into the weights, so serving pays nothing for them.

### 7.1 The signal: best-in-class RLHF, no house rewards
The open RLHF frameworks (TRL, OpenRLHF, verl) all rest on the same mechanism: **preference pairs** (a chosen and a rejected answer to
the same prompt) or a **reward model's scores** over a group of sampled answers, optimised by DPO, PPO or GRPO. We take that signal as
it is - no reward of our own design (no "the command ran" bonus):
- **Human preference, from the user:** when the user regenerates or edits an answer, the kept answer is chosen and the replaced one
  rejected (a request-level fact: the same prompt sent again), and an explicit preference field on the API when the client sends one.
- **Reward-model preference, in idle time:** past prompts are answered several times (a GRPO-style group), and an open reward model
  from the current leaderboards ranks them; the best and the worst form a pair. Idle time only, so serving pays nothing.

### 7.2 The update: weight-space programming by the system itself
- **From pairs to a direction:** for each pair, the activations at chosen layers on the chosen answer minus those on the rejected one;
  averaged over many pairs, that is the preference's direction in the model (contrastive activation addition). BiPO (bi-directional
  preference optimisation of the vector alone) is the stronger variant when plain averaging is too noisy.
- **From a direction to an edit:** Steer2Edit's closed form turns the steering vector into rank-1 edits of the components that carry it,
  so the behaviour lives in the weights - no gradient through the model, no adapter at run time, no serving overhead.
- **The same for efficiency:** the absorption corrections (§3.1) are written the same way - closed-form or regression deltas, folded
  at the repack (§3.4). The router is not written this way: its target is set in §3.2, from the published router-only methods.
- **Every edit is a proposal:** it passes the panel, the frozen-base probe, the canary and a hand-read sample (§4, §6), or it is dropped.

### 7.3 Gradient fine-tuning, in specific cases and areas
Closed-form edits carry one direction per edit; some changes need more. Then - and only there - the system fine-tunes with gradients,
by the same RLHF signal (DPO on the preference pairs, GRPO on the reward-model groups, as TRL / OpenRLHF / verl implement them):
- **When:** an edit that fails the gate twice for the same behaviour; a behaviour that needs several directions at once; the planner,
  whose target (§3.3) is naturally a loss. The router's target is not set in this section: it is set in §3.2, from the published
  router-only methods.
- **Where:** only pieces small enough for the card - the router (trained as §3.2 sets it), the planner, attention and the working set's low-rank adapters -
  never the whole model, never the base file.
- **How it stays overhead-free:** idle time only (nights), and the adapter is folded into the weights' delta at the repack (§3.4), so serving
  runs the same kernels at the same speed.
- **The same gate:** panel, frozen-base probe, canary, hand-read sample.

### 7.4 The system improving its own engine
The same loop over the engine's own settings and code paths (as autoresearch edits its training code): a proposed change to a
threshold, a budget or a schedule is built, run on the panel and the canary, and kept only if speed or quality improves with nothing
else falling - our existing practice (one concept at a time, measured, no lost switch re-run), made a loop.

## 8. What tells us it works
- SSD bytes per token falling week by week, decode tok/s rising, with flips, stop-continues and hand-read quality flat.
- The exact-fetch rate settling low (the masked set is rarely needed) but non-zero (it is still there).
- Early-routing agreement per layer rising toward the router's own choice.
