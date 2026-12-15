# QDH Phase 2 — the method

*14 Dec 2026. Companion to [PLAN-qdh-phase2.md](PLAN-qdh-phase2.md): the plan says what and in which order; this file says
how, with the code each step uses and the brief each agent follows. A step is done only when its test passed on 8095 or on
real data — a syntax check is not a test.*

**Status of the facts used here.** Verified by reading the code: §3a/§3b of the plan, the sample file format, and the
inventory of §0a (a full survey of the tree, 14 Dec; the items marked "checked" I re-read myself). The hook points of
M4/M5 come from the notes of the stopped milestone agent: line numbers are to be re-checked by the next one. Not yet
in: the alignment numbers of step M1 (running).

**What this pair is for (owner, 14 Dec).** The main target is Qwen4 Air as the host; the 35B with QFN experts is the
practice run on the two models that are on disk. So the yardstick for every step is *does the machinery carry over to
another pair*, not *does QFN improve the 35B*: tools and engine paths take a host and a donor by file and shape, the two
roles are swappable (the 35B is the host here and the donor in the target), and a negative result on this pair is a
finding about the pair, not a reason to stop building the method. Nothing about Air's shape is assumed.

**What "the pipeline works" means (independent of what the two models can do).**

| Stage | Works when |
| --- | --- |
| Record both models | the same text gives rows that pair up token for token, at each model's own width |
| Pair layers, fit maps | the tool finds a planted pairing in its self-test and reports held-out numbers with a null baseline on real data |
| Load donor experts beside the host | a donor expert of another shape loads from its own files without disturbing the host; the roles can be swapped |
| Add the row | switch unset = the old path bit for bit; weight 0 = identical output; weight 1 = the Python reference |
| Decide when to use it | the weight is set per token on the GPU with no graph re-capture; the share used stays inside the speed budget |
| Learn which experts and layers | the tables fill from usage at no serving cost and survive a restart |
| Evaluate | the panel runs on host alone, donor alone and hybrid and gives a per-question right/wrong table, read by hand |

Every row passing = the pipeline works, even if the hybrid changes no answer on this pair.

---

## 0a. Inventory: what the tree already has for each item (search first, then propose)

| Item | Exists | Use this | Truly missing |
| --- | --- | --- | --- |
| Conversation and kept-answer record | mostly | `serve/capture.py` (A, B), `capture_format.py`, `capture_read.py`; `"capture": true` | no caller of `add_preference`: the web page's regenerate sends no keep/reject signal |
| Router input and picks per layer | yes | `STRATA_ROUTER_TRACE` (+`_PREFILL`), `STRATA_LAYER_CAPTURE`; reader `tools/predictor/trace_reader.py` (pass the width: its default is QFN's) | scores are not recorded: recompute as x times the router matrix from the GGUF (checked: recomputed top-k equals the recorded ids 20/20 on 4 layers of each model) |
| Cold pick's input, true output, stand-in output | mostly | `STRATA_SUBFIT_LOG` → `subfit-samples-<id>.bin` ("STSB": tag 1 = x, y_s, y_e; tag 2 = w, x, y_e), `subfit_shadow.hpp` | the QFN side (computed offline from x, M7); `tools/subfit_fit/subfit_fit.cpp` is locked to QFN sizes (2560 / 640 / 512 / 10) |
| Use counts per expert | mostly | the profile (`profile-learned.bin` + `.scores`), `tools/qdh/registry.py` | `tools/make_profile.py`, `make_profile_mix.py`, `layer_budget_profile.py` are locked to 48 x 512 |
| Per-layer sensitivity and budgets | mostly | `tools/layer_table.py`, `serve/layer_maint.py`, `STRATA_LAYER_SENS / _LIVE / _SHARE / _LEARN / _SUB` | a Qwen4 table (M3); one solve across layers |
| Harm per (layer, expert), the mask | partly | `STRATA_MASK=learn`, `mask-learn-<id>.bin`, `STRATA_MASK_RESIDENT` | runs only with the flip re-check (off, 10-15% decode cost); harm only, no gain side |
| A map between two experts / two models | partly | the subfit pair fit (`c` + `B·A·x`, same shape only), `tools/qdh/align.py`, `tools/qdh/expert_probe.py`, `tools/lowrank_fit.py` | an engine path for maps between two widths |
| A second model's experts beside the main one | **no** | the pattern to copy: the MTP drafter has its own expert file, loader thread and layout object (`src/core/mtp.cpp`, `include/strata/core/mtp.hpp`) - but it refuses experts of another width (checked: mtp.cpp ~213) | a second expert layout of QFN's shape (the main `expert_layout()` is one per process) |
| Per-pick trigger | partly | `route_resident_warp`'s weight x gap (already feeds the shift and mask events), the brake's bounds | a third outcome besides stand-in / exact; the early margin (`margin_out`) is plumbed but no caller fills it (checked: no use in verify.cpp); no learned threshold |
| Question panel with exact answers | partly | `tools/research_run.py` (questions file, JSON answers, `--compare`), `tools/needle_bench.py`, `tools/quality_audit.py` (teacher-forced, not exact answers) | expected answers, a per-question right/wrong table, a held-out split |

Rule that follows (owner, 14 Dec): **every item is searched in the tree before it is proposed**; an agent's brief names
the existing thing first and only the "truly missing" column is work.

## 0c. The stand-in machinery is the framework (owner, 14 Dec)

The stand-ins and the tools around them are not a speed trick for one model: they are a general way to *serve a pick by
something other than the expert the router asked for*, at a measured price. Each part answers a question that every
later idea asks again, so Phase 2 is written as new uses of these parts, not as a mechanism beside them.

| Part (exists) | The general question it answers | Repurposed in Phase 2 as |
| --- | --- | --- |
| Candidate search in `route_resident_warp` | what else could serve this pick? | the donor expert is one more kind of candidate |
| weight x gap against a budget | is the substitute cheap enough in risk for this pick? | the same score read the other way: where the risk is high, spend on the donor (M6) |
| Rank window, weight limit, edge | which picks may never be touched? | the same guards bound where the donor may act |
| Pair fit `c*y + B*A*x` with a held-out gate | how do I correct one expert's output toward another's? | the map between a host expert and a donor expert (two widths: the new part) |
| Sample log, shadow queue | what did the true expert say on this input? | the training rows for the maps and the gain (M7) |
| Mask learner (harm per exposure) | which experts cost least to lose? | the same table with a gain column: which donors are worth having |
| Layer thresholds, layer table, slot share | where is the budget best spent across layers? | which layers may call the donor at all |
| Budget search with flip veto and brake | how far can I go before answers change? | the dial for the donor's weight `g` |
| Profile, promotion, read-ahead | what should be resident before it is asked for? | the donor experts that should be in memory |

Consequence for the code: the donor row of M4/M5 is a **new outcome of the stand-in rule**, recorded where stand-ins are
recorded (the per-row replaced-pick list, the sample taps, the counters), so every learner above sees it without a
second set of learners. The same parts are what a later host (Air) and any other source of substitutes will reuse.

The one part of this table that is new code and not reuse: the pair fit works today only between two experts of the
same width (a stand-in and the expert it replaces, both the host's). A map between two widths is the extension.

## 0b. "Mostly there" is not "good": what is weak in the existing pieces (owner, 14 Dec)

Existing is the starting point, not the standard. Each weakness below is work on the existing piece (same file, same
switch, same saved format), never a parallel mechanism. Order = how much Phase 2 depends on it.

| # | Existing piece | What is not ideal | Fix on the piece itself | Step |
| --- | --- | --- | --- | --- |
| W1 | Harm learners (budget search, mask learner, pair fit) | all three learn only through the flip re-check, so in serving they are off: today nothing measures real harm. The cost is disputed in the docs: this plan said 10-15% (small setup), FEATURES-qwen.md measured re-check on 31-34 vs off 42-44 tok/s (22-27%); the dominant term is the exact successor's expert reads | no CPU-only signal exists (the exact answer needs a full-model pass). Design from the code (`docs/qdh-proposals/harm_idle_notes.md`, branch `qdh-harm-idle`): one teacher-forced exact pass of a finished request while no request is in flight, feeding the existing settle functions and tables; if the GPU is never idle, only the gated re-check gives the signal | M7 |
| W2 | Live layer thresholds | the total is solved exactly, but what is allocated is a proxy (the weakest picks' router weight), not the measured cost | the measured table (M3) as the shape, kept fresh by the idle job that already exists | M3 |
| W3 | The fixed 5% mask in the Qwen4 serving config | **confirmed 14 Dec:** the mask is built from the order of the profile file before the learned scores are read; with the fixed-order profile it masks experts 244-255 in every one of the 40 layers. Installs made by setup use profiles ranked by use and were not hit | written on branch `mask-by-use` (off `qwen4-load`, 213977d5d, not built yet): rank by the learned scores, else the saved learned profile, else the profile in use if it carries use, else mask nothing and say so in the log | before M7 |
| W4 | Stand-in budget | fixed at the last learned value (0.100); the search that set it is off for the same reason as W1 | as W1 | M7 |
| W5 | Tools locked to QFN sizes (`subfit_fit.cpp`, `make_profile*.py`, `layer_budget_profile.py`, `trace_reader.py`'s default width) | they do not run on the 35B at all | sizes from the file header or the GGUF, as `layer_table.py` now does | with the step that needs each |
| W6 | The per-pick rule | two outcomes only (stand-in or exact); the early margin is computed in the kernel and thrown away | the third outcome and a filled margin array are M6 itself | M6 |
| W7 | Kept-answer record | written only when the same prompt is re-sent; the web page's regenerate button tells the server nothing | the page sends keep / replace with the regenerate request (`add_preference` exists, has no caller) | after M8 |
| W8 | The sample log | capped at 300 MiB, one file, stand-in samples only where a re-check cut a window | probe samples (tag 2) need no re-check: raise their share; rotate the file instead of stopping | M7 |

A weakness found while working on any step is added here first, then fixed.

---

## 0. Rules every agent follows

1. **Reuse before writing.** Before adding a recorder, a learner, a file format or a loader, grep for the existing one
   (plan §3a, §3b). A new mechanism needs one sentence in the report saying why the existing one cannot do it.
2. **No model weights are modified.** Everything learned is a side file beside the models, keyed to the model identity
   the engine writes in `<pack>/online-tune.txt`, and switchable off by one flag.
3. **Shape, not model name.** Sizes come from the loaded model or the file header. No literal 2048 / 2560 / 512 / 640,
   no `if qwen4`. No regex and no pattern matching on text or tokens (id equality only).
4. **Off = the old path, bit for bit.** A new switch unset costs nothing on the decode path. A weight of 0 skips the
   add (never `+ 0*y`).
5. **No host call inside a decode window** (issue #31): device launches only; host work happens between windows.
6. **Every new switch gets a row** in `serve/engine_switches.py`.
7. **Agents do not build, do not touch 8095 or the GPU, do not push.** They commit on their own branch in their own
   worktree and report what they ran and what they could not verify. The owner's session reviews, builds, tests one
   leg (answers read by hand, any wrong exact answer disqualifies) and merges.
8. Heavy CPU work: `systemd-run --scope -q -p MemoryMax=6G -p MemorySwapMax=0 nice -n 15 <cmd>`; Python is
   `/home/Projects/hotrod/Strata/.venv/bin/python`. Outputs go under `/mnt/nvme/strata-data/qdh/`, never into a pack or a
   `learned/` folder.

---

## 1. The idea in one formula

For a host layer `l` paired with QFN layer `m`, and a token whose host MoE input is `x` (host width):

```
q        = (x - a_in) @ A + a_out                    # host space -> QFN space       (map "fwd", from M1)
y_qfn    = sum over QFN's top-n experts e of  w_e * expert_m,e(q)      # QFN's own router on q, n small (1..4)
y_back   = (y_qfn - b_in) @ B + b_out                # QFN space -> host space       (map "bwd", from M1)
bo'      = bo + g * (y_back - bo_routed)             # bo = the host's MoE output; g in [0, 1], 0 = host alone
```

`g` is the only thing decided at run time (the trigger, M6); `A`, `B`, the pairing and the per-layer permission are
side files. `bo_routed` is the host's routed part (without the shared expert), so `g = 1` means "this layer's routed
experts answered as QFN's would have". The 35B stays fully loaded and does everything else; QFN is never loaded: only
the experts the row reads (3.1 MB each) come from its pack.

Why a correction toward QFN and not "a QFN expert as a stand-in": a stand-in saves a read; a QFN expert is also a
read, so it can only pay through quality. Its reference is therefore QFN's output (plan §3, two references).

---

## 2. Steps

### M1 — Pair the layers and fit the maps (running)

*Uses:* `tools/qdh/align.py` (exists, self-test passes), recordings `…/qdh/rec/q4_prompts.rtr2`, `qfn_prompts.rtr2`.

```bash
python tools/qdh/align.py --a $REC/q4_prompts.rtr2 --a-h 2048 --b $REC/qfn_prompts.rtr2 --b-h 2560 \
       --out /mnt/nvme/strata-data/qdh/align1 --top 8
```

The fit is closed form, no training through either model:

```python
# tools/qdh/align.py, class Gram: centred ridge, penalty chosen on a validation tail, scored on held-out requests
G = Xc.T @ Xc;  C = Xc.T @ Yc
W = np.linalg.solve(G + lam * (np.trace(G) / d) * np.eye(d), C)      # predict: (X - mx) @ W + my
```

Rows are paired by token content (the two chat templates shift positions), per request, by longest common runs of ids.

*First real run (14 Dec, 8 prompts, 17,339 paired tokens, every token id equal on both sides):* best pair host
layer 0 <-> donor layer 0, held-out R² 0.49 / 0.47 (cosine 0.86), null below zero; the other refined pairs 0.23-0.35.
*Second run (every host layer refined, rank and penalty chosen on validation; `/mnt/nvme/strata-data/qdh/align2/`):*
of 40 host layers, 0 clear the bar, 27 are weak, 13 flat (host layers 19-21, 24, 27, 28, 30-36). Best rows: 0->0
0.49/0.47, 1->1 0.35/0.37, 2->2 0.29/0.32, 5->6, 4->5, 14->22 about 0.25. **Correction of the first reading:** the
full-width fit does not overfit. Held-out R² rises with rank (64: 0.29, 128: 0.36, 256: 0.42, 512: 0.48, full: 0.49),
and the coarse 0.74 was scored on an easier target (the 128 strongest directions only), so it was never comparable.
What limits the fit is the number of rows: at fixed rank it still grows from 500 rows (0.29) to 8,308 (0.36) and has
not levelled off. So the next step for this stage is more recorded text (decode tokens too), not a different fit.

*Bar:* held-out R² in both directions ≥ 0.5 on a clear best partner per host layer, null (shuffled targets) < 0.05.
*If it fails:* fit on the 4-stream input instead of the mixed row, or pair by expert output instead of expert input
(step M2 measures that directly). If no pair passes, Phase 2 stops here and the README direction is revisited.

### M2 — Does a QFN expert say something useful in host space? (offline)

*Uses:* `tools/qdh/expert_probe.py` (exists; pack reader checked on real QFN data), the maps of M1.

For held-out tokens of a passing pair: `x → q → QFN router top-n → experts → y_qfn → y_back`, compared with the host's
own routed output on the same token.

```python
# the expert, as the engine's CPU kernel computes it (native_expert_forward): gate / up / down with SiLU
h = (q @ Wg.T);  h = h / (1 + np.exp(-h)) * (q @ Wu.T)
y = h @ Wd.T
```

Two numbers per pair: (a) cosine and relative error of `y_back` against the host's routed output (are they the same
kind of object?), (b) the same with QFN's real input instead of the mapped one (what the input map loses).
*Bar:* (a) top-4 cosine ≥ 0.8; the gap between (a) and (b) small. A low (a) with a good (b) means the map is the
weak part → more recording tokens, higher rank. A low (b) means lone experts need QFN's own attention context →
the plan's fallback (one or two QFN layers with attention for selected tokens).

### M3 — The layer table on Qwen4 (agent running)

*Uses, all existing:* `tools/layer_table.py`, `serve/layer_maint.py` (idle job), `STRATA_LAYER_CAPTURE=1`,
`STRATA_LAYER_SENS`. The tool assumed QFN's width; the fix reads it from the router tensor.

```bash
python tools/layer_table.py --trace $REC/q4_prompts.rtr2 --prefill --every 25 \
       --gguf '/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/*.gguf' --out /mnt/nvme/strata-data/qdh/layer-sens-q4.txt
```

*Use in Phase 2:* a layer where dropping picks costs most is where a correction can matter most; the table orders
the layers for M5's first hook and for the per-layer permission. *Bar:* recomputed top-k equals the recorded ids on the
checked rows; the order agrees with the live thresholds' at the extremes. *Test on 8095:* one leg with the table
loaded (`STRATA_LAYER_SENS`), answers exact, speed not lower.

### M4 — The row in the engine, prompt path first

*Why the prompt path first:* it is not a captured window, so a host-side compute is allowed there; it proves the
loader, the maps and the arithmetic against the Python reference before any kernel is written.

*Exists to reuse:* `native_fmt` / `native_expert_forward` (CPU expert, geometry as arguments), the pack's
`native_experts.txt` (offsets per layer), the combine output `m.bo` and the MoE input `m.mixed` in
`Prefill::run_impl`. The loader follows the MTP drafter's pattern - its own expert file reader and its own layout
object beside the main one (`src/core/mtp.cpp`, `mtp.hpp`) - without the drafter's "same width as the model" refusal.
*Do not* call `expert_layout_load` for QFN: it is a process-wide singleton holding the host's layout.

Draft already in the `qdh-engine-m1` worktree (unreviewed, unbuilt): `include/strata/qdh/row.hpp`,
`src/qdh/row.cpp`, `tools/qdh/row_ref.py`, notes in `docs/qdh-proposals/engine_m1_notes.md`.

```cpp
// after the prompt's combine has written m.bo, before the stream write (prefill.cpp, FFN half)
if (qdh_row != nullptr && qdh_row->weight() != 0.0f && layer == qdh_row->host_layer()) {
    download(m.mixed, x_host, T * N);                 // prompt path: a host copy is allowed here
    for (int64_t t = 0; t < T; ++t) qdh_row->apply(x_host + t * N, y_host + t * N);   // fwd map, n experts, bwd map
    upload_add(m.bo, y_host, qdh_row->weight(), T * N);                                // bo += g * (y_back - routed)
}
```

Switch: `STRATA_QDH_ROW=<spec.json>` (host layer, QFN layer, n, g, the six map files, QFN's pack). The fused-combine
option must be refused for that layer while the row is on (the combined row is never formed there).

*Tests (owner):* (1) switch unset → the four check answers and the speed of build 57; (2) `g = 0` → output identical
to unset, checked on logits of a fixed prompt; (3) `g = 1` on one layer → the engine's `y` for 16 tokens equals
`row_ref.py` within fp16 rounding; (4) answers still exact at a small `g`.

### M5 — The row on the decode path (device form)

*Model to copy:* `subfit_apply` (`include/strata/kernels/subfit_apply.hpp`): one launch per layer inside the window
that reads the layer input on the device and rewrites expert outputs before the combine (`parts = c·parts + B·A·x`).
The row is the same shape of work, placed after the combine and before the stream write:

```cpp
// one launch for the one layer; all buffers on the device, uploaded once at start
// q = fwd(x)  ->  n experts (gate/up: Q x F, down: F x Q)  ->  y = bwd(y_qfn)  ->  bo += g[t] * (y - routed)
qdh_row_apply(QdhRowArgs{mixed_ + tb * N, bo_ + tb * N, routed_ + tb * N, g_dev, maps_dev, experts_dev, T, N}, stream);
```

`g_dev` is a device array, one weight per row of the window, written by the trigger on the device (M6): the graph
replays unchanged whatever the weights are. Cost budget from the plan: about 0.9 ms per token at 110 tok/s for a
10% loss; the two maps at rank 256 cost about half an expert.

*Tests (owner):* the M4 tests on the decode path, plus graphs replay (no re-capture per token) and the speed with
`g = 0` everywhere within 1% of the host alone.

### M6 — When to spend it (the trigger)

*Exists to reuse:* the per-pick risk `weight × gap` computed in `route_resident_warp` (it already feeds the shift and
mask events), the per-request brake's Wilson bounds, the risk concentration counter. The early margin (`margin_out`:
top-1 minus top-2 router logit in layers 0-3) is written by the kernel but no caller passes an array, so it is not a
live signal today; wiring it is a later option, not part of the first trigger.

First trigger, per row, on the device, no new statistic: `g[t] = g0` when the row's summed risk in the hooked layer is
above a threshold, else 0. The threshold is learned the way the budget is (paired test on live traffic, plan §3a
row 6) once the row exists; until then it is a setting.

```cpp
// lane 0 of route_resident_warp already has, per rank r of row t: w = weights[t*K + r], gap = l[e] - bv
// accumulate risk_row += w * max(gap, 0)  ->  after the ranks: g_dev[row_base + t] = risk_row > qdh_thr ? qdh_g0 : 0
```

*Bar:* the share of rows with `g > 0` stays inside the speed budget; on the panel's QFN-win items the trigger fires
more often than on the control items.

**Redefined 14 Dec (plan §3c).** The trigger's first signal is "no progress": the route of recent windows is periodic
and the output is almost perfectly predictable (both already computed per window; id equality only). Per-pick risk stays
as the second signal. The response is ordered: the host's own computation first (stand-ins off, mask lifted, skipped
picks computed, more experts for the token), the donor row second - a run-time response can only reach computation that
exists, so the design must work with no donor. What the signal marks is also the training data of the learning step
(plan step 6b). Measurements before any code: the route trace of the looping question; the same question at the serving
temperature; the loop with the host-only response switched on by existing switches.

### M7 — Which layers and experts are allowed (selection)

*Exists to reuse:* the mask learner's table (harm per exposure per layer and expert), the subfit sample file
(`STRATA_SUBFIT_LOG`, tag 2: `x`, `y_e`, `w` of a resident exact pick), the live layer thresholds, the layer table.

No engine change is needed to get the QFN side of a sample: the file already holds `x`, so the mapped QFN output is
computed offline from it.

```python
# gain of the correction on one recorded pick: how much closer the layer's output gets to the QFN reference
for rec in subfit_samples(path):                      # tag 2: layer, e, rank, w, x, y_e
    y_back = row_ref.apply(spec[rec.layer], rec.x)    # the same arithmetic as the engine row
    gain[rec.layer] += w2 * (norm(ref - host_out) ** 2 - norm(ref - (host_out + g * (y_back - routed))) ** 2)
```

Layers are then admitted greedily by gain per millisecond under one budget, and the result is checked against the
whole model (M8) before it is trusted — the RCO warning about per-group proxies.

### M8 — Does it change answers the right way (evaluation)

*Exists to reuse:* `tools/research_run.py` (sends a questions file, saves the answers as JSON, `--compare` of two
runs) - the panel runner is an extension of it (an expected-answer column and a right/wrong table), not a second
runner; the 80-question discovery set (built, answers computed by program, not yet run) is its questions file.

1. Run the panel on the 35B alone and on QFN alone; read the answers; keep the items QFN gets right and the 35B
   wrong (the QFN-win set) and a control set both get right. Half of each is held out.
2. Hybrid with the row on: QFN-win items wrong → right is the gain; any control item right → wrong disqualifies
   the setting. Long thinking is reported as a red flag; degeneration and degradation are reported apart.
3. Speed on the usual four prompts against the measured defaults; one leg per setting.

*First runs (14 Dec, answers read by hand).*
- **Host alone (35B, serving config), 80 questions, 8 minutes:** 78 right; 1 ran out of tokens while thinking (the 100th
  decimal digit of 355/113, about 8,000 characters of thinking); 1 is a faulty question (the bakery item reads two ways,
  34 or 100) and is dropped. All 14 long-passage items (to about 20K tokens) right. The set is too easy to separate the
  two models: harder items are needed before it can score a hybrid.
- **Donor alone (QFN, serving config), stopped at 17 of 80:** 14 right, the faulty item, and two damaged answers - a
  loop (d013: 6,000 tokens, 4,472 of 4,539 drafts accepted, no answer; the 35B answered it with 424 characters of
  thinking) and a dropped letter (d008: `ANSER: 120`). A four-answer check leg had passed this build: four short
  prompts do not catch a fault of about one in ten. Being tested: the stand-in weight limit 0.099 on QFN (switched off
  on 13 Dec for speed), against the same questions as served, on the same binary.
- Lesson for this step: the check leg for any change is the panel (or a fixed slice of it), read by hand, not four
  prompts.

---

## 3. Agents

Each runs on the small model at medium effort, in its own worktree off `living-model`, under the rules of §0.

| Agent | Step | Worktree / branch | Delivers | Gate before merge |
| --- | --- | --- | --- | --- |
| layer-table | M3 | `Strata-qdh-lt` / `qdh-layer-table` | the tool fix, two tables, the top-k agreement number | one 8095 leg with the table loaded |
| probe | M2 | `Strata-qdh-probe` / `qdh-probe` | `expert_probe.py` run on the passing pairs of M1; numbers (a) and (b) per pair | numbers meet the bar; reading by the owner |
| row-prompt | M4 | `Strata-qdh-eng` / `qdh-engine-m1` | review and finish the drafted `QdhRow` (loader, apply, spec), the prompt hook, the switch row, `row_ref.py` self-test | build + the four M4 tests |
| row-decode | M5 | `Strata-qdh-dev` / `qdh-row-device` | the device kernel modelled on `subfit_apply`, uploads at start, the hook | build + M5 tests |
| trigger | M6 | `Strata-qdh-trig` / `qdh-trigger` | the per-row weight written on the device from the existing risk; counters in the request line | share within budget; fires more on QFN-win items |
| gain | M7 | `Strata-qdh-gain` / `qdh-gain` | the offline gain table from the subfit sample file and `row_ref` | agreement with M8 on which layers help |
| panel | M8 | job temp `qdh_panel/` | the two runs' results and the first-pass comparison for the owner to read | read by hand |

State on 14 Dec: layer-table done and merged (tables for both models written); row-prompt written, reviewed by
reading, not built; probe and row-decode (with the trigger) running; the tools locked to QFN's sizes are unlocked on
`qdh-unlock-tools` (41 tests pass, one C++ tool not yet compiled); the mask fix is on `mask-by-use`, waiting for its
build and leg.

Order and dependencies: M1 → M2 → M4 → M5 → M6, with M3 and the panel's two single-model runs in parallel; M7 needs
M4's reference arithmetic and a sample file; M8's hybrid run needs M5.

**Brief template** (each agent gets this with its row of the table filled in):

```
You work in <worktree> (branch <branch>). Read docs/METHOD-qdh-phase2.md §0 and step <M?> and docs/PLAN-qdh-phase2.md §3a-3b first.
Goal: <one sentence>.  Reuse: <the existing files named in the step>.  Do not write a new recorder / learner / loader
if one of those does the job; say why if you must.
Deliver: <files>, a commit on your branch (no push), and a report: what you ran with its output, what you could not
verify, every assumption about the engine you did not check by reading.  No build, no 8095, no GPU.
```

---

## 4. What is still open

- M1's numbers decide whether the formula of §1 uses the mixed input row or the four streams.
- The whole-model reference for M7 (QFN's output on the same token) exists only where both recordings have the
  token; a larger recording set (decode tokens too) is one engine run per model.
- The numeric bars above are proposals until the owner sets them.
