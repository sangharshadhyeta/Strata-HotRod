# QDH Phase 2 — the 35B host with QFN experts on demand

*Plan, 14 Dec 2026. Revises Phase 2 of the README (QDH v0.5 → v0.6). Built from the correspondence study (and the five proposals in [qdh-proposals/](qdh-proposals/))
([SPEC-qdh-phase2.md](SPEC-qdh-phase2.md)) and five proposals (mapping, trigger, engine, evaluation, selection).
Nothing here runs on 8095 without the owner's go.*

## 1. The decisions (owner, 14 Dec)

- **Host: Qwen4-35B-A3B**, fully loaded, does the work at its own speed (110-140 tok/s on the RTX 3060).
- **Donor: Qwen3.8-Flash-Next (QFN).** Some of the host's routed picks are served by QFN experts, read on demand from QFN's
  pack. QFN is never fully loaded.
- **Neither model's weights are modified.** Everything learned (the maps between the two models, the mask, the escalation set)
  is a small side file beside the models, versioned and switchable off with one flag.
- **The goal:** the 35B's speed almost always, QFN's quality where it changes the answer.
- **The mask decides which experts are not needed**, over the combined pool (the host's experts and the mapped QFN experts).
  The RCO/GSQ components are already in the engine as its stand-in selection (owner, 14 Dec; reviewed in §3a): Phase 2
  extends them to the QFN experts instead of adding a second selector. Learned from the owner's own traffic only.
- Quality is read by hand; any wrong exact answer disqualifies a setting; degeneration and degradation are reported apart.

## 2. What we already know (measured)

| Fact | Value | Source |
| --- | --- | --- |
| Same tokenizer | ids 0..248319 in both | checked 13 Dec |
| Host shape | 2048 wide, 40 layers, 256 experts, top-8, 4 residual streams | qwen4exp |
| Donor shape | 2560 wide, 48 layers, 512 experts, top-10, expert FFN 640 | Qwen3.8 |
| One QFN expert | ~3.1 MB (77 GB for all) | the packs |
| One QFN expert read from the NVMe | ~1.1 ms (~925 reads/s ceiling) | engine proposal |
| Speed budget at 110 tok/s, 10% loss | ~0.9 ms per token | trigger proposal |
| Map cost, rank 256, both directions | ~0.5 of one QFN expert's compute, ~190 MB for 40 layer pairs | mapping proposal |

## 3. The design

1. **Layer correspondence and maps.** Each host layer that may call QFN experts is paired with the QFN layer whose MoE input
   it best predicts. A shared map per pair carries the host's MoE input into QFN's space and the QFN expert's output back,
   fitted in closed form (ridge, low rank) from recordings of both models on the same text; one gain per QFN expert. No
   training through either model. Used only on pairs that pass the alignment bar.
   *Fallback:* where a lone QFN expert misses its target (it expects context QFN's own attention mixed in), run one or two
   QFN layers with attention over that stretch, only for selected tokens.
2. **Selection: the engine's own stand-in selection, extended to the QFN experts.** The selection the two papers describe
   is already in the engine in pieces (§3a, code review 14 Dec). Phase 2 does not add a second selector: a mapped QFN
   expert becomes one more *candidate* in the rules that exist, with its own cost and its own measured harm.
   - *Per pick:* the stand-in rule (`route_resident_warp`) already decides "serve this pick exactly, or by something
     cheaper" from weight x gap against a budget. The QFN expert enters as a third outcome for the picks the rule refuses
     today (heavy picks, large gap): served by the host's own expert as now, plus the QFN row when the trigger fires.
   - *Per layer:* the budget each layer gets is already allocated by measured cost (§3a rows 2-4). The same multipliers
     decide which layers may call QFN at all: escalation is spent where a wrong pick costs most, which is the opposite
     end of the same table.
   - *Per expert:* the mask learner's harm table (harm per exposure, per layer and expert) already ranks experts from the
     user's own traffic. The combined pool is that table with rows added for the mapped QFN experts; the masked set is
     its low-harm end, the escalation set its high-gain end.

   *Two references, not one:* the mask over the host's own experts is measured against the host's exact output (no answer
   may get worse than the 35B alone); the escalation set is measured against QFN's full output on the cases where QFN is
   right and the 35B is not (measured against the 35B alone, a QFN expert could never score as an improvement).

   *What is really new:* (a) the gain side - today every learner measures harm only; a QFN row needs "divergence removed",
   which needs the QFN reference; (b) the joint solve - today's allocations are per-group shapes (clamped ratios with a
   mean of 1), not one solve over all layers under one budget; RCO's warning that per-group proxies fail when groups
   interact applies to them, so the layer-local numbers are checked against whole-model divergence before they are
   trusted; (c) soft gates (GSQ-style) only if the greedy fill from the harm table misses its bar.

   *The two papers ([qdh-proposals/rco_gsq_paper.md](qdh-proposals/rco_gsq_paper.md)):* **RCO** = Helcig & Alistarh,
   arXiv 2605.00649 (exact-budget compression on the model's own loss; expert selection is one use). **GSQ** = Dadgarnia
   et al., arXiv 2604.18556 (Gumbel-Softmax low-bit quantisation; it fits expert *precision* more than expert choice).
   QFN's own files are GSQ-RCO quantised. The engine comment at expert_source.hpp ~777 cites 2604.18556 as "RCO-GSQ".
3. **When QFN is used (the trigger).** First trigger: per pick, from the engine's existing risk score (router weight ×
   score gap), computed on the GPU inside the decode window; the threshold learned from held-out flips (90% bounds). Later:
   per token (uncertain next token) and per request (requested depth - not yet wired to the engine).
4. **Engine execution.** A second expert source and cache on QFN's pack; the QFN expert's mapped output added as an extra
   weighted row after the host's combine (as the shared expert is), so the fast top-8 combine is untouched; the pick
   predicted a few layers ahead and read ahead - a read that has not landed gets weight 0, a window never waits; no host call
   inside a window; ~70% of the path reuses existing code, ~1,500 new lines.

> **How each step is done, the inventory of existing code, what is weak in it, the first results and the agents' briefs:**
> [METHOD-qdh-phase2.md](METHOD-qdh-phase2.md). The pair 35B + QFN is the practice run; the target host is Qwen4 Air.
> The stand-in machinery is the framework: every Phase 2 part is a new use of one of its parts (METHOD §0c).

## 3a. What the engine already has (code review, 14 Dec)

Read in `src/core/expert_source.cpp`, `src/kernels/cuda/native_router.cu`, `src/core/verify.cpp`,
`include/strata/core/subfit_learn.hpp`, `tools/layer_table.py`; the last column is from the serving log of build 57 on 8095.

| # | Piece | What it does | RCO/GSQ part it covers | State on Qwen4 serving |
| --- | --- | --- | --- | --- |
| 1 | Stand-in rule (`route_resident_warp`) | per pick: best resident expert not already picked; taken when weight x gap <= budget (ranks 3-7); heavy picks (weight >= 0.099) stay exact | the per-item decision under a cost bound | **on** (budget 0.100, fixed: re-check off) |
| 2 | Live layer thresholds (`layer_live_refresh`) | per layer: histogram of missed picks' router weights; threshold shape ~ 1 / mean weight of the weakest 10%; scale solved by bisection so the total skip count equals the target share | budget allocation across layers at an exact total (the count is exact; the objective is a weight proxy) | **on** (50% share, layer-live.bin) |
| 3 | Sensitivity table (`STRATA_LAYER_SENS`, `tools/layer_table.py`) | per layer: block-output change when 10% of picks are dropped, measured offline from a router trace and the real expert outputs; multiplier ~ 1/sensitivity, clamped 0.25-4 | the measured objective for row 2 (replaces the weight proxy) | off (no table made for Qwen4) |
| 4 | Layer learning (`STRATA_LAYER_LEARN`) + `layer_budget_shape` | per layer: w^2 x \|e\|^2 of each missed pick the CPU computes anyway; stand-in budget multiplier ~ 1/sqrt(cost), 0.25-2 | measured per-layer cost feeding the stand-in budget | off (opt-in); `STRATA_LAYER_SUB` off |
| 5 | Slot share / layout weights | VRAM slots per layer follow each layer's share of non-skippable misses | the cost side: where residency is spent | on |
| 6 | Budget search (`STRATA_ROUTE_BUDGET_AUTO`) | paired A/B on live traffic of budget b vs b x s, quality veto from flips, per-request brake, per size class | the budget level itself, from the model's own divergence | off (needs the flip re-check, which slows decode) |
| 7 | Mask learner (`STRATA_MASK=learn`) | per (layer, expert): harm = KL of exact vs first pass, shared over the row's replaced picks, per exposure; the lowest-harm of the least-used are masked; share p and depth g tested like row 6 | selection of the experts that are not required, on the whole model's loss | off (needs the re-check); a fixed 5% least-used mask is on, and its profile is the empty one in the serving config |
| 8 | Stand-in learner / subfit | per (missing, stand-in) pair: scale c and a rank-16 correction B A x fitted live with a held-out gate (gain >= 0.20); fallback ladder pair -> expert -> layer | the *map* between two experts' outputs - the form Phase 2 needs between a host expert and a QFN expert | off (needs the re-check) |
| 9 | Low-rank copies (`STRATA_LOWRANK`) | a skipped expert served by a low-rank copy | a cheaper precision tier for cold experts (the GSQ direction) | refuses cleanly on Qwen4 |

Three consequences for Phase 2:

- **The harm signal exists but is switched off in serving.** Every learner that measures the whole model's divergence
  (rows 6-8) rides on the flip re-check, and the re-check costs decode speed (10-15% measured on the small setup). The
  pieces that are on (rows 1, 2, 5) use router weights only. So the first selection work is not new maths: it is getting
  a divergence signal at no serving cost - offline from the recordings (step 4), or in idle time as the shadow queue
  already does for the stand-in learner.
- **The pair fit (row 8) is the Phase 2 map in miniature.** Its learner, held-out gate, fallback ladder and apply kernel
  are reused for (host expert, QFN expert) pairs: the input map adds the 2048 -> 2560 projection in front, the output
  correction is the same B A x form. `tools/qdh/align.py` fits the shared part offline; the engine side is an extension
  of subfit, not a new mechanism.
- **Row 2's solve is the only exact-budget solve in the tree, and its objective is a proxy.** Row 3 is the measured
  objective and has never been built for Qwen4. Making the table for both models from the recordings already taken is
  cheap, may improve today's serving on its own, and gives the per-layer numbers the escalation budget needs.

## 3b. The recordings the engine already makes (owner, 14 Dec: nothing here is written again)

| Need | Already in the engine | Note |
| --- | --- | --- |
| Router input and picks per layer | `STRATA_ROUTER_TRACE` (+ `_PREFILL=1`): rows of the model's own width; `STRATA_LAYER_CAPTURE=1`: the same as small bounded segments while serving | the scores of every expert are x times the router matrix, so "top-32 scores" need no record of their own |
| The layer table kept fresh | `serve/layer_maint.py`: while the server is idle, a low-priority job turns the live capture into `layer-sens.txt`, which the engine reloads | `tools/layer_table.py` assumed QFN's width; fixed for Qwen4 on `qdh-layer-table` |
| A cold pick's input, true output and stand-in output | `STRATA_SUBFIT_LOG=1`: (x, y_s, y_e) per stand-in, keyed to the model; `STRATA_SUBFIT_SHADOW`: the stand-in on the exact input, computed in idle time | more than capture E recorded (it had no stand-in output) |
| Harm per (layer, expert) | `STRATA_MASK=learn`: mask-learn-<model>.bin | rides on the flip re-check |
| Use counts | the expert profile and its scores (`profile-learned.bin`) | on |
| Conversation and kept-answer record | `serve/capture.py` (A, B), in this branch | the only part that was missing |

So the capture D and E engine branches are **not merged**: `capture-d` duplicates the router trace, `capture-e` duplicates the
subfit sample log. Both branches were removed from hotrod on 14 Dec (owner); the code remains in local worktrees. No offline harm-table tool is written either: the mask learner's own table is the
harm table. What Phase 2 adds to these recordings is only what they cannot hold today: the QFN side (the mapped QFN expert's
output on the same x, beside y_e and y_s in the subfit sample).

## 3c. Regression without a cause to blame: loops, and what cures them (owner's question, 14 Dec)

**The question.** A model can fall into a loop with exact experts too. Guards on the engine's approximations (the stand-in
weight limit) remove one trigger; detecting a loop and rolling back is patchwork. What cures it, for any model, and what
does that mean for QDH?

**Why any model can loop.** Each token is written from everything written so far, the model's own output included: a
feedback system. Once a pattern stands twice in the context, repeating it is the most likely continuation; each
repetition makes the next more likely; nothing inside the model says "no progress is being made", and its training text
almost never held a loop, so it learned no way out. A stand-in, a low-bit quant, greedy decoding or a hard question only
push the model near the trap.

**What was measured (QFN, one question, three runs, answers and thinking read).** Without the weight limit the thinking
ended in `t=-0? t=-0? ...` for 6,000 tokens, twice of twice; with the limit the question was answered in 748 characters.
In the loop the engine's own numbers changed with no text being read: drafts accepted 4,477 of 4,555 (normal 65-78%),
expert cache hits 98.9% (normal 95.8%), 3.9 tokens a window (normal 2.9), 65 ms a window (normal 114) - 60.7 tok/s where
the model normally gives 20-27. The hit rate says the same experts were being picked again and again: **a loop is the
routing going round in a circle.**

**The cure has three levels. The first two are bounded; only the third changes the model.**

1. *A sense of progress from the system's own internals* - the route becoming periodic, the output becoming almost
   perfectly predictable. Both are computed per window already. This is the "mistake signal from the weights, not from a
   harness" of the owner's QDH notes. Decided by id equality on routes and tokens only, no text patterns.
2. *A response in the computation, not in the text.* A loop persists because the same experts fire on the same input;
   changing the expert set at that moment changes the dynamics. In order of what is always available:
   a. the host's own other experts - more experts for that token, the mask lifted, stand-ins off, the picks that were
      skipped computed;
   b. a donor's experts, when there is a donor and where they were measured to help.
   This is the trigger of step 6 redefined: it fires on "no progress", not only on "this pick is risky".
   **Its limit (owner):** a response at run time can only reach for computation that exists - the host's own experts and
   the donor's. Where neither holds the way out, it does not help. So (b) is one source, never the cure, and the design
   must work with no donor at all.
3. *Learning, so the trap gets shallower.* Every stretch where the signal fired, with what got out of it, is a training
   example nobody had to label. It is what the living part learns from: first the routing (which experts to add when
   progress stops), then the small learned adapters that are the end goal (6 Dec). This is the only level that changes
   what the model does next time, and it does not depend on a donor.

**What is not known.** Whether the route turns periodic before the text visibly repeats (how early the signal is);
whether a different expert set breaks a loop; how much of the QFN loop is greedy decoding (the panel runs at temperature
0; not re-run at the serving temperature); how often an exact model loops on this panel (the 35B: 0 of 80, with 1 item
out of tokens while thinking).

**What is measured next, in this order.** (i) The looping question with the route recorded (`STRATA_ROUTER_TRACE`):
when does the cycle show? (ii) The same question at the serving temperature. (iii) With level 2a at the point the signal
fires (stand-ins off and the mask lifted for the rest of the request - existing switches, no new code): does the loop
break? (iv) Only then the donor row as response 2b.

**Measured 14 Dec, after this section was written (one looping reply of QFN, route recorded at every layer;
`/mnt/nvme/strata-data/qdh/loop/qfn_d013_try3.rtr`).** Without the weight limit the question looped in 3 runs of 6 on
identical settings (the engine is not repeatable run to run, even at temperature 0). In the loop the tokens repeat with
period 4 from about row 400 on (100%). The route does **not** go round as a whole: the share of rows whose pick set
equals the one 4 rows earlier is 100% at layer 0, 70-95% at layer 12, 25-58% at layer 24, 12-42% at layer 36, and
53-98% at the last layer (rising with time); the pick sets of all 48 layers together never repeat (0%). So the sentence
above, "a loop is the routing going round in a circle", holds only at the two ends. In the middle of the stack the
model's state keeps moving while the output stays the same: many different inner states are mapped to the same token.
The route turns periodic together with the text, not before it (at 200-row resolution). Consequences: a memory of the
route at a middle layer would not see "the same thing again"; the place where the trap closes is the last layers, where
moving states are folded onto one output; and the cheap sign of a loop is the ends repeating while the middle does not.
Also already in the tree (`docs/PREDICTOR-EXPERIMENTS.md`): the look-ahead learner is self-prediction across layers,
and history inputs added 0-5 points to it - the picks are almost entirely a function of the current hidden state.

## 3d. The architectural answer to looping (owner's question, 14 Dec; design reasoning, not yet measured)

A loop is not a fault in one component: it follows from four properties of the architecture, and each has an
architectural answer. The donor is not among them.

| Property of today's models | Why it allows a loop | Architectural answer | In QDH terms |
| --- | --- | --- | --- |
| The only state is the text so far | when the text repeats, the internal state repeats: round n and round n+1 of a loop look the same to the model, so it has nothing to tell them apart with | a state that advances with the work done and is not a function of the emitted tokens alone | a history input to the router (the owner's note: the n-gram table as a vector space): the same hidden state after N repetitions no longer gives the same route |
| Open loop: nothing inside judges the output | the model is trained to continue text, not to make progress | a controller inside the model that sees progress and steers | unified predictive routing: it plans the route ahead and refuses a planned route that is a cycle |
| The same computation for every token | when stuck, it cannot think differently, only again | computation that varies with difficulty | the variable number of experts per token chosen by a trained router (owner's note); the response of §3c level 2 is its first hand-built case |
| A token is final the moment it is written | one bad token is fed back at once | propose, check, then commit | the draft-and-verify window exists; today it checks only that the draft equals the model's own next token, not that the window makes progress |

The first row is the root: the route is a function of the current hidden state only, so a state that comes back brings
the same experts back. Giving the router a memory of where it has been breaks the fixed point in the architecture
itself, needs no donor, and holds for a host that fits in memory and uses no stand-ins. The other three rows make use of
it. All four are learned parts in the end (§3c level 3); a hand-set version of each is how it is tested first.

## 3e. What the router must know (owner, 14 Dec) and the record of what was tried

**The requirement, in the owner's words.** Tokens may repeat; an idea that has already been thought should not. The router
should know that *this direction or thought has already been taken*, and should have *a record of progress*. How is
open. Two things are ruled out as the mechanism: a mechanical controller with thresholds and hand-set actions, and a
reference table compared by likeness (the n-gram table of the owner's notes is a reference, not a history of the reply).
The understanding has to come from the model's own state.

**Record of what was measured, in order (every recording is under `/mnt/nvme/strata-data/qdh/loop/`).**

| # | Question | Result | Kept? |
| --- | --- | --- | --- |
| 1 | Does the route (expert picks) repeat in a loop? | only at the first and last layers; the full route never repeats (§3c note) | as a fact; not a signal |
| 2 | Does the route turn periodic before the text? | no, together with it (200-row resolution) | no early warning |
| 3 | Is a loop tied to the question? | no: 3 runs of 6 on identical settings; the engine is not repeatable run to run at temperature 0 | a fact about the engine |
| 4 | Does a learned state help the router predict its own picks? | already known (`docs/PREDICTOR-EXPERIMENTS.md`): the look-ahead learner is self-prediction; history adds 0-5 points. Re-measured on the 35B: the pick record adds about +0.01 over the hidden state | self-prediction alone gives the router no reason to act |
| 5 | Likeness of the current state to earlier states (cosine, middle layers) | QFN loop: 0.65-0.72 before, 0.84-0.99 inside. But on the 35B's long division (honest step-by-step work, no loop) it is highest during the real work (up to 62% of tokens have a near twin) and lower in the true re-check (18-30%) | **rejected as a mechanism**: it sees the shape of a step, not whether its content was done before |
| 6 | Direction, first tries: straightness of the state's path; movement of block averages (layer inputs only) | no clean separation in the loop | rejected in this form; the layer input changes too much token to token |

**The two test cases.** (a) QFN, panel question d013 without the weight limit: a token loop (`t=-0?` repeated) - `qfn_d013_try3.rtr`.
(b) The 35B, question d018 (the 100th decimal digit of 355/113): long division step by step, a change of approach, then a
re-check of steps already done, cut off at 6,000 tokens with no answer and no token loop - `q4_longthink.rtr`. Case (b)
holds real progress and a true revisit side by side, so it is the test for any candidate.

**Candidates still open, in the order they are tested.**
1. *Where attention looks.* To redo a thought the model has to look back at where it was written; advancing, it looks at
   what it just wrote and at the prompt. Its attention layers (one in four) do that lookup into the K/V cache by
   content. A small summary per token - how far back, how sharply - would be the model's own knowledge that a thought
   was taken, with no table of ours. Not recorded by anything today: a measuring tap is being written (opt-in).
2. *The recurrent layers' own update* (three layers in four carry a running state; its change per token is the model's
   own movement). Needs a tap too.
3. *A record of progress:* what in the state advances monotonically while real work is done (in case (b): the step
   number and the remainder move on in the division and go back in the re-check). Whether such a quantity can be read
   without knowing the task is not known.

**The donor's place in this (owner, 14 Dec).** When the router knows the direction has been taken and a new one is
needed, it looks first among the host's own experts; when the host cannot offer a new direction, it looks for one in
the donor's experts. So a donor expert is not judged by how well it reproduces the host (the first probe's question)
but by *what it adds*: the part of its mapped output that the host's own experts do not span. The expert probe now
measures that share beside the likeness. This also gives the trigger of step 6 its real condition - "a new direction is
needed and the host has none" - and it keeps the design working with no donor: then the search simply ends at the host.

**Being tested now (the one test that is not an instrument of ours).** 240 paired cases (5 kinds of task, 16 items each):
a first working, then a continuation that is new work, or the same thought in other words, or new work that reuses the
same names and numbers. The 35B's state is recorded on each. Question: is there one direction in the state that
separates "already had" from "new", holding on kinds of task it was not fitted on, and treating reused names with new
content as new? If yes, it is the model's own knowledge and the router is already being handed it. If no, the model
does not carry it and it has to be learned in. (`/root/.claude/jobs/743230e4/tmp/thought/`, trace under
`/mnt/nvme/strata-data/qdh/thought/`.)

**Result of the paired-case test (14 Dec, the 35B, exact weights; 80 items x 3 continuations, 240 cases, every token
recorded; scripts and outputs in `/root/.claude/jobs/743230e4/tmp/thought/`, trace `…/qdh/thought/q4_pairs.rtr2`).**
One direction per layer, fitted on four kinds of task and tested on the fifth (arithmetic, code trace, long division,
ordering facts, record entries):

| Layer | "already had" scores above "new" on the unseen kind | the same with labels shuffled | where "same names, new content" falls (0 = new, 1 = already had) |
| --- | --- | --- | --- |
| 0 | 85% | 49% | 0.81 |
| 5 | 99% | 58% | 0.57 |
| 10 | 100% (80 of 80) | 46% | 0.61 |
| 20 | 100% | 53% | 0.38 |
| 25 | 100% | 48% | 0.24 |
| 30 | 100% | 51% | 0.36 |
| 39 | 100% | 52% | 0.28 |

So the state does carry it: from layer 5 up, a single direction separates a thought already had from new work on kinds
of task it never saw, and from layer 20 up it treats reused names with new content mostly as new. It is the model's
own; nothing in it was written by us. Applied unchanged to the real reply of §3e case (b): the long division scores as
new work (-0.2 to -0.3 at layer 20, rows 1000-3500) and everything after it, the change of approach and the re-check,
scores higher (0 to +0.14) - the reverse of the likeness measure, which had flagged the honest division.
**Limits:** the cases are templated; "already had" shares more tokens with the first working than the control does, so
part of the direction may still be token reuse (the next control: the same thought with no token in common, e.g.
numbers in digits against numbers in words); one real reply; on real text the scores are small beside the +-0.5 of the
fitted cases; only the 35B so far.

**The control and what followed (14 Dec, later).**
- *No number token in common* (80 new items: the facts with numbers in digits once and in words the other time; trace
  `q4_pairs2.rtr2`). The earlier direction, applied with no refit: "already had" above "new" in 100% of items at layers
  10, 20, 30; mean scores +0.28 / +0.29 / +0.32 for the redo in the other notation, -0.37 / -0.37 / -0.45 for new work,
  +0.46 / +0.37 / +0.41 for a redo in the same notation. So it is the thought, not reused tokens. A fresh fit holds on
  an unseen kind of task (100%); the two independently fitted directions have cosine about 0.7; the score is nearly
  centred between the two classes (midpoint within 0.27 of a gap).
- *The experts already split on it.* From the router's own picks in the same recording: the shares of the experts
  separate "already had" from "new" on an unseen kind of task in 100% of items at layers 10-30 (85% at layer 5, 97% at
  39). Examples: layer 30 expert 5, 4.6% of picks in new work against 1.1%, in every item; layer 39 expert 89, 3.0%
  against 0.3% (98% of items); layer 20 expert 59, 4.8% against 2.2% (every item); layer 10 expert 57, 0.8% when the
  thought was already had against 0.1%. The model has experts for new work and experts for going over old ground, and
  its router is already choosing between them.
- *What this makes possible - the router that knows its state, as one term.* The router's score is the state times a
  matrix. Adding `alpha * b w^T` to that matrix per layer (w = the measured direction, b = the measured split of the
  experts, alpha one strength) gives `score_e + alpha * b_e * (w . x)`: when the state says "already had", the experts
  that do new work are raised. alpha = 0 is today's router bit for bit; the model's files are untouched (a side file);
  no donor is needed, and the donor's experts are the next place to look when the host's are not enough. Being built as
  an opt-in (`STRATA_ROUTER_DELTA`, branch `qdh-controller`); w and b are being computed for all 40 layers.
- *Not shown yet:* that the term changes what the model does (the causal test: the re-check of case (b), then the QFN
  loop with QFN's own direction and split); natural text instead of templated cases; what it costs on ordinary answers
  (the panel).

**The causal tests of the router term (14 Dec, night). Result: the hand-set push does not help and is disqualified.**
- *The same direction exists in QFN* (240 cases, exact experts, `qfn_pairs2.rtr2`): chance at layers 0-1, 96-99% at 3-6,
  100% of items on an unseen kind of task from layer 7 to 47, shuffled labels at chance. Two different models, the same
  structure.
- *The experts' part is already in the router matrix:* each expert's own response to the direction (its row times the
  direction) agrees with the measured split at -0.6 to -0.8 on the experts with a clear preference (the router lowers
  the new-work experts as the state moves to "already had"). So the term needs only the direction and one strength per
  layer; a side file in that form was built for both models. The direction itself is not one of the matrix's main
  directions (best match about 0.1) and has to be found from paired cases.
- *QFN token loop* (the reproducible `t=-0?` question, weight limit off, fresh start per run, term confirmed applied):
  no term 1 loop in 5, term 0.5 0 in 5, term 1.0 1 in 5; baseline over 21 earlier runs 7 loops. No effect. Reason,
  measured: inside the loop the direction does not fire (scores about 0, against -0.5 for new work and +0.5 for a
  thought already had). **A token loop is not, in the model's own state, a thought had again; it is a breakdown.** The
  two were being treated as one thing; they are two. What prevents the loop here is the stand-in weight limit.
- *The 35B on long thinking* (the 8 panel questions with the longest thinking, 4 runs per arm in alternating blocks,
  term 0.5 with the measured split, 27 layers patched): thinking, summed over questions, 13,679 characters without the
  term and 15,940 with it - not shorter. **One wrong answer with the term** (d012: 99946 for 64999, 1 run of 32; 0 of
  32 without, and none in any earlier unpatched run): by the rule that a wrong exact answer disqualifies, this setting
  is out. The long division with room to finish (16,000 tokens) is answered correctly in all four runs, with or
  without the term (15,302 and 12,957 tokens without; 7,603 and 14,917 with): the earlier "runs out of tokens" was the
  6,000-token limit, and its re-verification is by other methods, not a thought had again.
- *Reading:* the model knows when it is on ground it has covered, in both models, and its routing follows that. Pushing
  the routing against it by a fixed amount does not make it think less and can make it wrong - going back over work
  is sometimes how it catches an error. So the direction is an input the router should have, and what it does with it
  has to be learned from outcomes, as the owner said from the start (not a mechanical controller). The next question is
  the outcome: which returns to old ground change the answer and which change nothing.

**What stays open after the signal is found:** what the router does with it. That is learned, not written; the only
outcome available today is how a reply ended (normal stop against the token limit), sparse and late.

## 4. Steps, each with a stop/go bar

| # | Step | Needs | Go when |
| --- | --- | --- | --- |
| 1 | **Correspondence:** record both models' MoE inputs on the same ~16K tokens (`STRATA_ROUTER_TRACE` + prefill records, our engine, one run per model), fit the maps (`tools/qdh/align.py`) | 2 engine runs (~4 GB + ~2.6 GB) | held-out R² both ways above the bar on enough layer pairs (proposed 0.5; null < 0.05) |
| 2 | **Offline expert probe** (`tools/qdh/expert_probe.py`): mapped host input → QFN expert(s) → mapped back, vs the host's own MoE output; also with QFN's real input, to measure what the input map loses | step 1 | cosine and relative error clearly better than "no expert" (proposed top-1 cos ≥ 0.8) |
| 3 | **Expert registry** (schema of QDH_COMPONENTS §4.1): both models' experts, roles host/donor, lifecycle states, deltas, stand-in pairs | — | self-tests pass |
| 4a | **Layer table on Qwen4** with the existing tool and idle job (`tools/layer_table.py`, `serve/layer_maint.py`); the tool fixed to read the model's width | recordings (done) | a table for each model; the per-layer order agrees with the live thresholds' at least at the extremes |
| 4b | **Harm from the existing learners at no serving cost:** the mask learner and the subfit sample log run on recorded or idle-time windows (the shadow queue's way), not on the serving path | step 5's build | the mask learner's table fills without the 10-15% re-check cost; masked set: answers exact, speed not lower |
| 4c | **QFN rows:** the subfit sample gains the mapped QFN expert's output; gain of each QFN expert against the QFN reference on one layer pair; greedy fill under one budget, checked against whole-model divergence | steps 1-2, 5 | the escalation set lowers divergence from QFN on held-out tokens at equal cost |
| 5 | **Engine milestone:** one layer pair, one fixed QFN expert, fixed map | build | weight 0 = bit-identical to the host alone; matches the offline reference; graphs replay; answers exact |
| 6 | **Trigger:** fires on "no progress" (periodic route, near-total predictability; §3c) and on per-pick risk; the response is the host's own experts first, the donor second | step 5 | the looping question is answered; share used and speed within budget |
| 6b | **Learning from the signal** (§3c level 3): the stretches where it fired, and what got out, feed the routing learner and later the adapters | step 6 | a question that looped no longer does after the learner has seen it, with the response switched off |
| 7 | **Evaluation:** a panel where QFN beats the 35B (found by running both, kept on a held-out half); host alone vs QFN alone vs hybrid; drift probe vs the host; canary | steps 5-6 | answers changed wrong→right, none right→wrong; speed within the agreed loss |

Numeric bars marked "proposed" are set with the owner before the first run.

## 5. Branches and state

- `living-model` — this plan, the README, the capture server side.
- `qdh-phase2-q4` (today's code, pushed as `living-model`) — SPEC-qdh-phase2.md, align.py, expert_probe.py (self-tests pass).
- Step 1 recordings (done 14 Dec, our engine, both models): `/mnt/nvme/strata-data/qdh/rec/qfn_prompts.rtr2` (17,619
  prompt tokens, rows 2560 wide) and `q4_prompts.rtr2` (17,384 tokens, rows 2048 wide); stand-ins, mask and learners off.
- `capture-e`, `capture-d` — removed from hotrod, not merged: they repeat what the subfit sample log and the router trace already record (§3b).
- `qdh-layer-table` — the layer-table tool on Qwen4 (step 4a). `qdh-engine-m1` — the engine milestone (step 5).

## 6. Open decisions

- The numeric bars (alignment R², probe cosine, escalation share, speed loss).
- Idle-time preference ranking by an external reward model, or fully self-supervised learning (regenerations and objective
  outcomes only; the owner's note asks for a mistake signal from the weights, not a harness).
- The direction beyond two sizes (owner's note): any number of active experts per token, ideally chosen by a trained router.
  Phase 2's per-pick escalation is the first case of it.
