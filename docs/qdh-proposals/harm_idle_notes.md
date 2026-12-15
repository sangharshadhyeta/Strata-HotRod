# Harm signal without serving cost: notes for METHOD rows W1, W3, W4, W8

*14 Dec 2026. Branch `qdh-harm-idle`, read-only analysis (no build, no GPU, no 8095, no push).*

Marks: **READ** = checked by reading the file at the line given; **INFERRED** = a conclusion from the code or the docs that I did not
run or measure. Line numbers are to this worktree's files.

---

## Part 1 (W3): which 12 experts per layer does the Qwen4 mask hit?

**Answer in one line:** the mask is chosen by file position, not by use. With the shipped `profile-empty.bin` every layer masks the
same experts, **244 to 255** (the 12 highest expert ids). No usage information enters the mask in the serving config.

### How the mask is built (READ)

- `src/program/generate.cpp:5779-5781`: `STRATA_MASK` is read through `mask_env()`; numeric values take the numeric path, and
  `learn` takes the learner path (`mask_learn_env()`).
- `src/program/generate.cpp:5786-5788`: `profile` (from `read_expert_profile`, `profile[r] = (layer, expert)`, index 0 = "hottest")
  becomes `pos[l*ne+e] = r` (first occurrence; `INT64_MAX` if the pair is not ranked).
- `src/program/generate.cpp:5798`: `per = floor(share * ne)`. With share 0.05 and ne 256, `per = 12`.
- `src/program/generate.cpp:5802-5806`: for each layer `std::stable_sort` by `pos` **descending** (the least-used first, i.e. the
  largest rank index), ties keep index order; the first `per` are masked.
- `src/program/generate.cpp:5812-5815`: `route_mask_set(...)` and the log line `strata: STRATA_MASK=%.2f: %lld of %lld experts per layer
  masked (...)`. The log prints `share` and `per`, so it is the same text whichever path ran (see the caveat below).
- The profile is `o.expert_profile`. In the serving config it is `profile-empty.bin`: the learned-profile switch at
  `src/program/generate.cpp:4000-4013` only runs when `--expert-profile-save` is empty, and the config passes it, so
  `profile-learned.bin` is written but not read for the mask.
- `.scores` (`src/program/generate.cpp:12350`) is read only to carry the decayed usage scores into the **saved** profile. It is never
  read by the mask code above. **So the learned scores do not influence the mask in this config** (READ).

### The profile file (READ: `src/core/expert_cache.cpp:77-140`)

Layout: 4-byte magic `STRP`, then five little-endian `uint32`: `version (=1), n_layers, n_expert, slots, n_ranked`, then `n_ranked`
pairs of `uint16 (layer, expert)`, hottest first. `read_expert_profile` reads only this part; the remaining bytes in the file (40,960
in both files) are not read by the mask path (their format I did not check).

Both files are 40 layers x 256 experts, `n_ranked = 10240`, i.e. every pair is ranked.

### Evidence (replay of the rule in Python, `/tmp/qdh_h2/replay_mask.py`, run on the real files; not committed)

`profile-empty.bin` (version 1, 40 x 256, 10240 ranked):

```
first 20 (layer, expert): (0,0) (1,0) (2,0) ... (19,0)
last 20  (layer, expert): (20,255) (21,255) ... (39,255)
layer 0 masked (sorted ids): [244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255]   count 12
layer 0 rule order (least used first): [255, 254, ..., 244]
same set in every layer: True
layer 39 masked: [244, ..., 255]
```

The file is in expert-major order (`rank = 40*expert + layer`), so "least used" in the rule means "highest expert id". Nothing in the
file says anything about use.

For contrast, `profile-learned.bin` (which ranks by use) gives different sets per layer:

```
layer 0 masked (sorted ids):  [223, 235, 239, 241, 244, 246, 247, 248, 250, 251, 253, 255]
layer 39 masked:              [224, 226, 229, 243, 244, 245, 246, 247, 251, 252, 253, 255]
same set in every layer: False
```

### What a masked pick does (READ: `src/kernels/cuda/native_router.cu:1177-1322`, `route_mask_warp`)

- Only picks of the router's top-k whose expert is masked are considered (`:1226`).
- A masked pick at rank `r < lo-1` stays (`:1238`). `lo` comes from `STRATA_ROUTE_RESIDENT_RANKS` (the log's "ranks below 2 exact"
  means `lo = 3`, INFERRED from the log text: `mfdesc` at `generate.cpp:5831-5832`).
- Rank `lo-1` moves only if the substitute is within `edge` logits (`:1257`; the log's "edge 1").
- The substitute is the best-logit expert that is unmasked and not already picked (`:1242-1243`). With route-resident on, it must be
  "cheap" (resident, ring or RAM) (`:1243`).
- The moved slot's weight is recomputed as a softmax over the new picks (`:1305` onward). The moved pick's `w x gap` is added to
  `row_shift` (the re-check's signal).
- So: a masked expert at ranks 0-1 is always served, at ranks 2+ it is replaced when a substitute exists, and the replacement is
  chosen by router logit, not by a harm estimate.

### Caveat about the log line (READ + INFERRED)

`STRATA_MASK=learn` (default when `STRATA_ROUTE_RESIDENT` is set: `src/core/verify.cpp:11471-11481`, `serve/engine_switches.py:191`)
goes through `mask_learn_begin` (`generate.cpp:5800`). Its initial levels (`verify.cpp:11283-11291`, `mlr_levels` at
`verify.cpp:11196-11280`) also pick the least-used pool by `pos` and mask the same 244-255 at p = 0.05 (zero scores, so rates tie
and the pool order decides). **So the initial mask is the same on both paths**, and the log line does not tell them apart. The path
matters after start: on the learn path the levels move with measured harm, but only when the re-check runs (`generate.cpp:15195`
prints "mask learn: off (needs the flip re-check ...)" in that case). Serving has the re-check off (PLAN §3a row 7), so the set stays at
244-255 in either path (INFERRED from those two lines).

### Verdict on W3

The masked set is by file position (expert id) in every layer, and the learned scores never reach it. The fix in METHOD W3 (seed from
the scores, or switch off until harm exists) is needed: the seeded set differs per layer (`profile-learned.bin` layers 0 and 39 above).

---

## Part 2 (W1, W4, W8): the three learners and what they need

### 2a. Inputs of each learner, from a re-checked window

A re-check ("cut") works like this (READ): the stand-in window runs; `route_fragile_first` picks a cut row `r` (`generate.cpp:19436-19447`).
Rows `0..r-1` are kept and `r..` discarded (`generate.cpp:19503`). The **exact successor** runs next with row 0 exact (the row-only
default, `src/core/verify.cpp:272-280`, `:535`), and the verdict is taken on the successor's row 0 (`generate.cpp:19410-19419`).

**Budget search (`STRATA_ROUTE_BUDGET_AUTO`, `verify.cpp` budget test, quality veto `:9670-9679`).**
- Needs per cut: the stand-in window's argmax of row r (`fr_top1[r]`, `generate.cpp:19436`, `:19466`, read by `route_fragile_gaps`
  `verify.cpp:9127-9140`), the exact successor's argmax of row 0 (`ex_top1`, `generate.cpp:19410-19411`), the arm of the cut window, and
  kept tokens per arm (`auto_tok`).
- The flip verdict is `route_fragile_settle` (`verify.cpp:9270-9305`): `flipped = exact_top1 != fragile_pend_tok`, counted per arm
  (`auto_fl`, `auto_rc`). Explore cuts (`auto_xfl`) feed the k-margin veto (`verify.cpp:9676`).
- Sample: cut rows only (close calls). That is a biased estimate of flips per token, because the cut selector chooses the rows.

**Mask learner (`STRATA_MASK=learn`, `verify.cpp:11126-11800`).**
- At cut, `mask_learn_cut` copies the stand-in window's full logits of row r to `mlr_logit0_` (`verify.cpp:11586-11600`) and the row's
  replaced picks from `mev_` (`verify.cpp:11593-11607`; `MaskEvs`, rows < 8, `include/strata/kernels/native_router.hpp:15-16`).
- At settle, `mask_learn_settle` takes `D = KL(exact row 0 || cut row's first pass)` on the device (`logit_kl`, `verify.cpp:11663-11680`),
  shares D over the row's picks by `w x gap` (`:11682-11683`), and updates `ag` (agreement), `fm/nm` and `fs/fsn` (flips with and without
  a mask move) (`:11684-11689`).
- Exposure comes from `mask_learn_window` (`verify.cpp:11694-11707`), which reads `mev_` on every 64th non-cut window. **So exposure is
  already free; harm is not.**

**Stand-in learner and subfit (`STRATA_STANDIN_LEARN`, `STRATA_SUBFIT_LEARN`, `include/strata/core/subfit_learn.hpp`).**
- Per cut row (`standin_learn_cut`, `verify.cpp:2867-2912`): the pair `(l, rank, e, s)` from `lrn_rec_`, the stand-in output
  `y_s` (`lrn_ys_`) and the layer input `x` (`lrn_x_`), **both from the stand-in window**.
- Per settle (`standin_learn_settle`, `verify.cpp:2915-2948`): `y_e` from `lrn_ye_`, **from the exact successor's row 0**.
- The learner (`subfit_learn.hpp`, lines 4-16) fits `c` and `B` from `(x, y_s, y_e)` with a held-out gain gate (0.20 / 0.10). It is
  pure CPU and takes any sample source.
- **Finding (READ, INFERRED magnitude):** the primary sample pairs `y_s = s(x_standin)` with `y_e = e(x_exact)`. The two `x` differ by
  the stand-in moves of earlier layers in that row. The shadow path (below) uses one consistent input: the exact successor's `x` for
  both `y_s` and `y_e` (`subfit_shadow_xi`, `verify.cpp:5848`; eval in `subfit_shadow_collect`, `verify.cpp:3083-3130`).

**Shadow queue (`include/strata/core/subfit_shadow.hpp`).**
- Its inputs are the exact successor's per-layer row-0 input `x` (`shd_x_`, `verify.cpp:5848`) and the true expert output `y_e`
  (`shd_y_`, `verify.cpp:6217`), **both captured in the successor window** (`gate[3] = 2`, `standin_learn_begin_window`
  `verify.cpp:2858-2862`). The CPU then computes `y_s` (`make_shadow_eval`, `verify.cpp:2618-2640`, `native_expert_forward`).
- **So the shadow queue moves the stand-in expert computation off the decode path; it does not remove the re-check.** It needs a cut
  and its successor. (The queue is paused during decode and resumed at request end, `verify.cpp:2827`, `:3280`.)

**What is impossible, and why (INFERRED from the above):**
- **KL (mask learner) cannot come from CPU work.** It needs the full-vocabulary logits of two versions of the same position. The
  exact version needs a forward pass through all layers on the same history (attention, GDN, all experts); the CPU worker only has the
  expert FFNs. The stand-in version exists on the device during serving only; `mlr_logit0_` is a 1 MB device copy per cut and is not
  kept. A top-k of each version would make KL approximate but storable.
- **Flip (budget test) cannot come from CPU work.** The exact argmax of row r needs the same forward pass as above.
- **Stand-in `y_s`, `y_e` can come from CPU work once `x` is known** (the shadow eval already does this). Only `x` needs the GPU.

**The three sources (i), (ii), (iii) for each learner:**

| Learner | (i) idle CPU recompute | (ii) exact rows already computed | (iii) recorded window replayed idle |
| --- | --- | --- | --- |
| Budget search (flip per arm) | no: needs exact argmax (full model) | rows with no stand-in move are exact, so their argmax is exact. Rare (see 2b) | yes, exact argmax per row by a teacher-forced pass (see design) |
| Mask learner (KL, agreement, exposure) | KL no; exposure already free (`verify.cpp:11702-11707`) | the same rare rows; KL still needs the stand-in logits (not kept) | yes, with stand-in top-k stored per row |
| Stand-in / subfit learner | `y_s`, `y_e` from `x`: yes | exact `x` and `y_e` of unmoved rows; rare | yes: the exact `x` at the substituted layers from one teacher-forced pass, then (i) |
| Shadow queue (existing) | `y_s` yes, given the successor's `x` | the successor is a re-check window | not needed: it already needs the successor |

### 2b. What the flip re-check costs, and where (READ + INFERRED)

Where it is paid (READ):
1. **Discarded rows:** a cut drops rows `r..a0` of the stand-in window (`generate.cpp:19397-19401`, `:19503`). Their drafts are lost and
   their compute is wasted.
2. **The exact successor:** one extra decode window. Row 0 runs with all ranks exact (`verify.cpp:272-280`, row-only default), so every
   expert missing on the card is read from the NVMe. The old whole-window exact successor measured **3.6 tok/s against 38**
   (`docs/SPEC-recheck-cheap.md`, lines 6-8), which is the read cost, not the window count.
3. **The cut's prefetch** of the replaced picks (`generate.cpp:19466-19470`, `recheck_prefetch`), bounded (default 96; tuned 12 under the gate,
   `verify.cpp:11650-11657`, `route_recheck_prefetch_max`).
4. **Per-window instrumentation:** the gap and top-1 host copies (`route_fragile_gaps`, `verify.cpp:9127-9140`) and the row-shift
   arrays. These are small copies; they add a sync per window (INFERRED cost, not measured here).

Measured (READ, from the docs; they disagree):
- `docs/FEATURES-qwen.md:201`: on 8095, re-check **on 31.0-33.7 tok/s, off 42.4-43.6** (about 22-27%).
- `docs/SPEC-substitute-fit.md:10`: "re-check costs ~26% of decode (41.0 vs 30.4)".
- `docs/SPEC-recheck-gated.md:96`: "the re-check costing ~30% of decode" (before the k-raise fix, 8 Nov).
- `docs/PLAN-qdh-phase2.md` §0/3a says 10-15% "on the small setup". Not matched by the 8095 numbers above; I did not find the small-setup run in the tree.

**Which term dominates:** the successor's exact reads (item 2). The lost drafts (item 1) are the second term: `SPEC-recheck-cheap.md`
notes that only 15 of 57 cuts flipped, so most discarded rows were fine. The window count is the smallest term (INFERRED).

**Cheaper modes already in the tree (READ):**
- `STRATA_RECHECK_ROW_ONLY` (default on): row-only exact successor (`verify.cpp:535`).
- `STRATA_RECHECK_GATE` (default on, but only with the re-check; `FEATURES-qwen.md:596`): confident drafted rows are not cut, uncertain
  ones held exact, audit every 256 windows (`docs/SPEC-recheck-gated.md`). Its data table: rows with draft p 0.9-1.0 flip 0.22%; "none"
  rows hold 76% of flips. No live result for the gate is recorded in the docs I searched.
- `STRATA_FRAGILE_CTRL_EVERY` (code default 128, `verify.cpp:251`, `:556`; `FEATURES-qwen.md:43` says 1024, a doc mismatch): one window
  in 128 moves nothing, so a control re-check gives exact vs exact. `docs/SPEC-control-windows.md` asked for a live check with "<= 1%
  decode cost" and no recorded result for it is in the docs I searched.
- `STRATA_SHIFT_CAP`: opt-in (off), two A/Bs found it slower (`SPEC-recheck-gated.md`, step F).
- The re-check itself, `STRATA_FRAGILE_RECHECK`, is **off by default** (`verify.cpp:531`, FEATURES line 201), so the serving config has
  no re-check, no harm signal, and therefore nothing for the learners to learn from.

### 2c. The smallest change that gives a harm signal without serving cost

**Honest answer first.** A harm signal with *no* serving cost is possible only by moving the exact computation to idle time. Nothing in
the tree can compute an exact argmax or a KL on the CPU alone. What is free already: the stand-in argmax per row, the replaced picks
(`mev`), exposure. So the change is: at idle, one exact teacher-forced pass per finished request, and the existing learners consume its
output. If the GPU is never idle, only a gated re-check gives harm, at the cost in 2b.

**Design (uses existing mechanisms; no new file format):**

1. **Serving path, record what is already computed (no new kernel).** In each decode window, keep per row: token position,
   stand-in argmax (`dyn_top1_`, already read by `route_fragile_gaps`), and the replaced picks (`mev`, read as `route_recheck_picks`
   does). Keep them in host memory for the request. Extend the `mev` read to every decode window, reading only the counts and the used
   entries (not the full 131 KB `MaskEvs`). Written at request end as one new tag in the existing `subfit-samples-<id>.bin` STSB log
   (tag 3 = row, position, stand-in argmax, picks). Functions: `Verifier::route_recheck_picks` (`verify.cpp:11608`),
   `mask_learn_window` (`verify.cpp:11694`), `route_fragile_gaps` (`verify.cpp:9127`).

2. **Idle, after the request (where the shadow queue already resumes, `verify.cpp:3280`), one teacher-forced exact pass over the
   request's tokens.** It runs through the prefill path, with stand-ins off (INFERRED: `route_budget_window` and the stand-in
   settings are decode-only, `verify.cpp:8983-9030`; I did not read the prefill path to confirm). It yields exact argmax per position and,
   at the substituted layers, the exact layer input `x` (the existing `subfit_shadow_xi` / `subfit_shadow_y` kernels, gate value 2,
   `standin_learn_begin_window` `verify.cpp:2818-2862`).

3. **Feed the learners, nothing new:**
   - Budget search: per position, flip = exact argmax != recorded stand-in argmax. Add the flips to `auto_fl` / `auto_tok` through a
     sibling of `route_fragile_settle` (`verify.cpp:9270`). Every row counts, not only close calls, so the quality veto
     (`verify.cpp:9670`) reads a larger and unbiased sample.
   - Mask learner: a sibling of `mask_learn_settle` (`verify.cpp:11663`) that takes the flip (not the KL) as harm. Flip-only harm
     fits the existing `ag`, `fm/nm`, `fs/fsn` counters unchanged. Full KL needs stand-in top-k per row: a later step, with a device
     top-k kernel for the stand-in row, not on the decode path until then.
   - Stand-in / subfit: samples from the exact `x` of the pass, with `y_s` and `y_e` computed on the CPU by `make_shadow_eval`
     (`verify.cpp:2618`) and the existing queue (`subfit_shadow_collect`, `verify.cpp:3083`). This also fixes the `x` mismatch in 2a.
     Learner unchanged (`subfit_learn.hpp`).

4. **Storage:** tables stay where they are: `mask-learn-<id>.bin`, `standin-tune-<id>.txt`, `standin-learn-<id>.bin`,
   `subfit-learn-<id>.bin`. Only the per-request row record is new, as STSB tag 3 (step 1).

5. **Switch and cost:** `STRATA_HARM_IDLE=1` (opt-in, one row in `serve/engine_switches.py`). Off = today's path bit for bit. On:
   the serving cost is the per-window `mev` count read (small, between windows, no host call inside a window: rule 5 of METHOD §0);
   the replay runs only when no request is in flight.

**What the idle pass costs (INFERRED):** one prefill of the request's whole token sequence, per finished request, not per cut. Its
time is about `L / R_prefill`, with `L` the request length and `R_prefill` the exact prefill rate on this GPU, which I did not measure.
Long sessions make `L` large. Replaying only from a saved state would bound it, but the tree has no saved state at a chosen position
that I checked.

**The rate at which it is free in practice:** free when the idle gap between requests is at least `L / R_prefill` on average. I could not
compute this from the tree: it needs the server's request log (timestamps, lengths) and a measured `R_prefill` on 8095. Until both are
measured, the honest statement is: free if the user is idle for about that long after each answer; otherwise it competes with the next
request and must be skipped (the request queue has priority).

**Which functions to extend (summary):** `route_fragile_settle` (`verify.cpp:9270`), `mask_learn_settle` (`verify.cpp:11663`),
`mask_learn_window` (`verify.cpp:11694`), `route_recheck_picks` (`verify.cpp:11608`), `subfit_shadow_collect` (`verify.cpp:3083`),
`standin_learn_begin_window` (`verify.cpp:2818`), and the request-end resume at `verify.cpp:3280`.

**Data each needs:** budget test: per-position stand-in argmax and the arm, plus the exact argmax from the pass. Mask learner: the
per-row replaced picks (`mev`) and the stand-in argmax (flip mode), and the stand-in top-k for KL later. Subfit: the exact `x` at the
substituted layers and the pair ids.

### 2c, short form (for the report)

1. Free today: stand-in argmax per row (`route_fragile_gaps`), replaced picks (`mev`), and exposure (`mask_learn_window`).
2. Not free: the exact argmax and the KL. They need a full-model forward on the same history; the CPU cannot do it.
3. Idle design: one teacher-forced exact pass per finished request, run when no request is in flight.
4. The pass gives: exact argmax per position (flips for the budget test and the mask's agreement) and exact layer inputs at the
   substituted layers (samples for the subfit learner, with `y_s`, `y_e` computed on the CPU by the existing shadow eval).
5. Existing learners and tables are reused; the new part is a sibling of each settle function and one STSB tag for the per-row record.
6. The shadow queue already computes `y_s` on the CPU but still needs the successor window, so it does not remove the re-check.
7. The primary stand-in sample mixes two inputs (`x` from the stand-in window, `y_e` from the exact successor); the idle pass fixes this.
8. KL needs stand-in top-k per row: a later step, not on the decode path until measured.
9. Serving cost on this design: the per-window `mev` count read only. The replay cost is about `L / R_prefill` per request, when idle.
10. If the GPU is never idle, the only harm signal is the gated re-check (`STRATA_RECHECK_GATE`), at the 22-27% cost measured in 2b.

---

## Open items I did not check

- The prefill path's stand-in settings and whether it returns logits for every row (I inferred "decode only" from `route_budget_window`).
- The measured prefill rate on 8095 and the user's idle gaps between requests (needed for the rate in 2c).
- The serving config itself (`STRATA_MASK`, `STRATA_ROUTE_RESIDENT_RANKS`) is not in this worktree; the brief's log lines are the only evidence of its values.
- The 40,960 trailing bytes in the STRP files.
- Doc mismatches noted: `STRATA_FRAGILE_CTRL_EVERY` default (128 in code, 1024 in `FEATURES-qwen.md:43`); the re-check cost (10-15% in PLAN vs 22-30% in the 8095 docs).

---

## As built (14 Dec, branch `qdh-harm-idle2`): no engine code; what was checked and what blocks it

**Status.** Nothing in the engine was changed. `STRATA_HARM_IDLE` is not defined anywhere (grep of `src`, `include`, `serve`, `tools`,
`docs`), and no row was added to `serve/engine_switches.py`. The reason is the blocker below, not lack of time: the idle exact pass
(2c step 2) cannot be added safely without a decision about the session state, and nothing here was built or run (rule: no build,
no 8095, no GPU). The unset path is therefore byte-identical by construction.

**Line numbers re-checked on this tree.** Most of 2a/2c holds. Corrections:

| Item | Notes said | Tree now |
| --- | --- | --- |
| `route_fragile_settle` | 9270 | signature 9265 (body follows) |
| `route_recheck_picks` | 11608 | 11621 (11608 is inside `mask_learn_cut`) |
| `route_fragile_gaps` | 9127 | 9127 (unchanged); caller `generate.cpp:19411` |
| `standin_learn_begin_window` | 2818 | 2818; `set_paused(true)` 2827; exact-successor gate 2858 |
| `standin_learn_settle` / `subfit_shadow_collect` call | 2915 / 2948 | 2915 / 2948 |
| `subfit_shadow_collect` / `make_shadow_eval` | 3083 / 2618 | 3083 / 2618 |
| request-end resume (`set_paused(false)`) | 3280 | 3280 (inside `subfit_learn_report`, called at `generate.cpp:20506`) |
| `mask_learn_cut` / `mask_learn_settle` / `mask_learn_window` | 11586 / 11663 / 11694 | same |
| `subfit_shadow_xi` / `subfit_shadow_y` call sites | 5848 / 6217 | same |
| `route_budget_window` | 8983-9030 | defined at 8983 |
| mask set at start (`mask_env`, per, profile read) | 5779 / 5798 / 4000 | same |

**New finding that matters for 2c step 2: the teacher-forced exact pass already exists as a prompt-path mode.**
- Prompt windows are exact: `pp_exact = true` after each prompt window (`generate.cpp:16799`); stand-ins act only in decode
  (`route_budget_window` takes `decode`, `verify.cpp:8983`; `standin_learn_begin_window` sets the decode gates, `verify.cpp:2822-2827`).
- `Verifier::window_logprobs` (`verify.cpp:8293`, used at `generate.cpp:16834` under `STRATA_LOGPOS`) scores a window of targets
  teacher-forced and writes one line per row with the exact argmax flag (`top == tgt`, `verify.cpp:8341`). So the exact argmax per
  position is already computed on this path; only its output is a file today. A sibling that keeps the argmax in memory is the
  natural form of 2c step 2 (no new kernel for the argmax).
- The exact `x` at the substituted layers is not produced by that path. It needs the subfit shadow capture (`subfit_shadow_xi`,
  `verify.cpp:5848`) gated on in the same window: `standin_learn_begin_window` already has a gate for it (`gate[3] = 2`, 2858), but
  only for the exact successor of a cut.

**The blocker (decide before building).** The pass must replay the finished request's tokens 0..L through the prompt path. Two
consequences:
1. **KV state.** Decode wrote the KV for those positions with stand-ins on. A replay in the live session overwrites them with exact
   values, so the prompt cache the next turn reuses (and the session files `serve` saves across restarts) would change. Options:
   (a) a scratch session (its own KV and buffers: a second copy of the cache in VRAM, which 8095 cannot spare); (b) snapshot the
   session before the pass and restore it after (the conversation snapshot code exists; its cost and whether it covers the GDN
   state are not checked here). Option (a) or (b) must be chosen by the owner.
2. **Yield.** The prompt path commits in windows of T tokens. The pass should check the request queue between windows and stop;
   the delay a new request sees is then at most one window of prefill (not checked: whether the server's queue is visible to the
   engine loop at that point).

**Cost formula (for 2c, replacing the INFERRED one).** Pass time per finished request = L / R_prefill, L = the request's token count
(prompt plus answer), R_prefill = the server's own prompt rate, which every prompt already logs as `PP b pp_total ms tok_per_s`
(`generate.cpp`, the `PP` line at `generate.cpp:16780`). So R_prefill needs no new measurement; the free-idle rate is the share of idle time after
each answer that exceeds L / R_prefill. A pass abandoned at a window boundary costs its elapsed windows and nothing else.

**What the notes got slightly wrong (2c "serving cost").** The per-window read is two synchronous copies (the count, then the used
entries) in `route_recheck_picks` (`verify.cpp:11621`), not a single count read, and `route_fragile_gaps` is a third copy per window
when called. Each is a host sync between windows: allowed by rule 5, but it is a measurable cost when on, not "small" as written.

**Mapping of 2c step 3 to existing code (what a sibling would have to do).**
- Budget search: `route_fragile_settle` (9265) counts `req_rc`, `auto_rc[arm]`, `auto_fl[arm]` and the explore/control branches.
  A sibling for the replay must update the same counters but must not touch `fragile_pend` state (its pending fields belong to a
  live cut).
- Mask learner: `mask_learn_settle` (11663) takes D from `logit_kl`, which needs the stand-in logits of the cut row (`mlr_logit0_`);
  a replay has no stand-in logits, so the flip-only form in 2c is the only one that fits, and it does not update `s.harm` by KL.
- Subfit: `subfit_shadow_collect` (3083) needs the replay's `x` (above). Nothing else changes.

**Request-line counter (2c item d) and the STSB tag 3 row record.** Not built (depends on the pass). The request-end block is
`generate.cpp` ~20470-20530, where the other request lines are printed.

**What could not be verified (no build, no run, no GPU).** That `window_logprobs`' `top` column is the exact argmax on the GPU
path (read, not run); the prompt path's behaviour when re-run on a session with an existing prefix; the VRAM cost of option (a);
the GDN state under option (b); whether the request queue can be read between prompt windows; every value of the per-window
`mev` read cost (not measured).

---

## As built, round 2 (14 Dec, owner decision: replay in place; branch `qdh-harm-idle2`)

**Owner decision applied:** one teacher-forced exact pass over the finished request's tokens, run when no request is in flight,
through the existing exact prompt path, in place: its K/V gets the exact values for the same tokens. The recurrent (GDN) state is
snapshotted before the pass and restored if the pass is abandoned because a request arrived.

**What is built (not built, not run: rule of this round).** Opt-in `STRATA_HARM_IDLE`, off = nothing allocated, nothing called.

| Piece | File:line | What it does |
| --- | --- | --- |
| Switch row | `serve/engine_switches.py` (the row after `STRATA_FRAGILE_BRAKE`, ~line 225) | toggle, default off. Compiles as data (ast parse). **Inert until the driver below is wired.** |
| Switch and bounds | `include/strata/core/harm_idle.hpp:20-45` | `harm_idle_on()` (read once), `harm_idle_row_cap()` (`STRATA_HARM_IDLE_ROWS`, default 4096, clamp 64..65536; 16 B per row: 64 KiB at the default) |
| Per-request record | `include/strata/core/harm_idle.hpp:49-75` (`HarmIdleStore`, `HarmIdleRow{pos, standin_top1, arm}`) | bounded host store; `push` past the cap counts `dropped()` and stores nothing; `clear()` at request start (not yet called) |
| Exact argmax in memory | `include/strata/core/harm_idle.hpp:82-88` (`harm_idle_argmax`), `src/core/verify.cpp:8362-8394` (`Verifier::window_exact_top1`, decl `verify.hpp` after `window_logprobs`) | the same head-logits read and tie rule as `window_logprobs` (`verify.cpp:8293`), written to `int32_t top1[T]`, no file. `window_logprobs` itself is untouched. |
| Flip verdict sibling | `src/core/verify.cpp:8396-8407` (`Verifier::route_harm_idle_settle(arm, flipped)`, decl `verify.hpp` after `window_exact_top1`) | a sibling of `route_fragile_settle` (`verify.cpp` ~9290). It increments `auto_rc[arm]` / `auto_fl[arm]` (the budget test's per-arm counts) and its own `ho_rc` / `ho_fl` (new fields, `verify.cpp:401`). It does **not** touch `fragile_pend*`, `req_rc`, `req_fl` (those belong to a live cut and to the per-request brake; the idle pass runs after the request, so `req_*` would leak into the next one). |

**Not built (and why), so the first test can see the gap:**

1. **The driver: nothing calls the store, `window_exact_top1` or `route_harm_idle_settle` yet.** The replay needs the prompt path's
   window loop (`generate.cpp:16787` `read_windows`), which is a lambda local to the request handler; the request-end block
   (`generate.cpp:20470-20530`) and the idle wait (`generate.cpp:15253`, `next_line` blocks) are outside that scope. Wiring it means
   hoisting `read_windows` (and its `drive`, `win_pool_fn`, `ver`, `cur` captures) into a callable form that the idle loop can
   reach, and that refactor touches the batch and pipelined paths. Not done blind.
2. **Per-window record (round-1 item 1).** The stand-in argmax per row is `dyn_top1_` (`verify.cpp:3903`), read by
   `route_fragile_gaps` (`verify.cpp:9127`) only when the re-check wants it. Under `STRATA_HARM_IDLE` it must be read every decode
   window, between windows (one extra device-to-host copy of T ints per window), and pushed into `HarmIdleStore` with the window's
   arm (`auto_win_arm`, `verify.cpp:9044`) and the positions. The replaced picks (`mev`, `route_recheck_picks` `verify.cpp:11621`)
   are not recorded: the flip-only settle does not need them; the mask learner's counters (`fm/nm`, `fs/fsn`) would, and they are
   not fed by this round.
3. **The mask learner and the subfit learner are not fed.** The mask learner's KL needs the stand-in logits of the cut row (not kept);
   its flip-only form would need `mask_learn_settle` (`verify.cpp` ~11663) sibling and the picks in (2). The subfit sibling needs
   the exact layer input `x` at the substituted layers from the replay (the existing `subfit_shadow_xi`, gate value 2), i.e. the
   driver in (1).
4. **Snapshot and restore are not called.** The existing code is `conversation_snapshot_save` / `conversation_snapshot_restore`
   (`include/strata/core/conversation_snapshot.hpp`, defined `src/core/conversation_state.cpp:306` and `:419`). They copy the K/V of
   `upto` tokens for every owned QSA layer (`conversation_kv_save/restore`, `conversation_snapshot.cpp:147` / `:254`), plus the
   running state (GDN, PLE, tails, dead, block_pos) and the checkpoints (`conversation_checkpoint_restore`). Cost: a device-to-host
   copy of the K/V for L tokens at save, and the reverse at restore, plus the GDN bytes (`conversation_state_sizes`,
   `conversation_state.cpp:108`). The size is known before the copy (`conversation_snapshot_bytes`, `conversation_state.cpp:254`).
   The save is host RAM, so it must pass the RAM admission the parking code uses (`generate.cpp:11624`). A cheaper form that
   restores only the GDN state and the positions would leave the replayed K/V for positions 0..q exact (not the stand-in ones), and
   the next turn would then see different K/V than without the pass: so the full K/V restore is needed for "same answer".
5. **Mid-pass check.** `read_windows` polls only `stop_req` (`generate.cpp:16801`). A new request is visible in `in_lines`
   (`generate.cpp:13854`, `try_next_line` at `generate.cpp:14350`). The check between windows is `try_next_line`-style under
   `in_mu`; not added.
6. **Log line** (pass start, abandon, finish, K/V length before and after, positions checked, flips, pass time, snapshot bytes):
   not added; the counters it would print are `ho_rc`, `ho_fl`, and the store's `size()` / `dropped()` / `bytes()`.

**Latency bound (stated, designed, not measured).** A request that arrives during the pass waits for, at most: (a) the prompt window
in progress when it arrived (`S` tokens of exact prefill; the window is the unit of the check, so at most one window's time), then
(b) the restore of the snapshot (a host-to-device copy of the K/V for L tokens plus the GDN state, the size from
`conversation_snapshot_bytes`). So the bound is `t_window(S) + t_restore(L)`. The restore is a real cost on the new request's path:
it is not zero. The owner's "one window" bound is only the replay part; the restore must be counted too, and the first test must
time it (log line 6).

**The K/V length and positions.** The replay starts from a zeroed session at position 0 (the existing "zeroed session" case in
the prompt path, `generate.cpp:16642`, sets `pp_exact = true`), so each position's K/V and the GDN state are rebuilt exactly. On
completion the session is exact at L and the next turn reuses it (the owner's intent). On abandon the snapshot is restored, which
returns the K/V length and the positions to L with the stand-in values.

**What could not be verified (no build, no run, no GPU):** that `window_exact_top1` compiles on the CUDA and Metal branches (it
mirrors `window_logprobs` line for line, not compiled); that `route_harm_idle_settle` compiles inside the class (declared static in
`verify.hpp`, defined without `static`; same pattern as `route_fragile_settle`); the RAM cost of the snapshot for a long request; the
restore's time; the prompt path re-run on a session with an existing prefix (not checked). The header compiles alone
(`g++ -fsyntax-only` on `harm_idle.hpp`); nothing else was compiled.

---

## As built, round 3 (15 Dec, branch `qdh-harm-idle2`): the server half and the request line; the engine replay is not wired

**Design followed.** The idle pass is an internal request through the existing machinery, not a hoisted loop. The server sends
the conversation's tokens as a warm-style read (`Service.warm` pattern, max_new 1, nothing saved) with `harm=1` on the engine
line. A real request cancels a running pass through the existing `_supersede` / engine STOP path, then runs as usual.

**Request line.** `harm=1` (a key of the `GEN` / `GENI` line, next to `pin=`). Emitted by `StrataEngine.sampling_keys` when the
sampling dict carries `_strata_harm: True`. Unknown keys are skipped by older engines.

**Server timing rule (`serve/server.py`).**
- `HARM_IDLE_WAIT` (`STRATA_HARM_IDLE_WAIT`, default 5 s, `serve/engine_switches.py` row added) at `serve/server.py:3827`.
- `harm_pass_due` (`:3836`): the held conversation (`pcache.held`) is non-empty, the server has been idle (no busy, no queue) for the
  wait, and the conversation differs from the last one passed. Pure function, tested.
- `_harm_idle_loop` (`:4572`): a daemon thread started in `Service.__init__` when `STRATA_HARM_IDLE` is set (`:3870-3875`). It polls
  every 0.5 s. One pass at a time (this loop is the only sender). A finished pass is not repeated for the same conversation; a
  cancelled pass is retried after the next idle gap.
- `harm_pass` (`:4597`): the warm-style run with `{"_strata_warm": rec, "_strata_harm": True}`.
- Cancel rule: `_supersede` (`:4569`) cancels every harm record, whatever its prefix. A real request therefore always gives the pass
  way. A client cannot inject the marker: the body's `_strata_harm` is popped at `:6781`.
- The server line rule: `sampling_keys` (`:1372`) adds ` harm=1`.

**Engine hooks (`src/program/generate.cpp`).**
- `req_harm_pass` declared `:15853`; parsed in the request-line loop `:15905` (`key == "harm"`).
- `:15937` logs `strata serve: harm pass (STRATA_HARM_IDLE): exact replay not wired yet; read as a warm read`.
- Nothing else reads `req_harm_pass`. The exact replay is NOT built (see the list below).

**Latency bound for a user request that arrives mid-pass (stated, not measured).** The engine checks `stop_req` between prompt
windows (`read_windows`, `generate.cpp:16801`), so the new request waits for at most one window of the pass. In the designed
version it would then wait for the restore of the snapshot (`t_restore(L)`, the K/V and GDN bytes of the conversation). The restore is
not written, so the bound is currently one window plus whatever the warm-style read does on STOP. Count it in test (b).

**Not built in round 3 (blockers, file:line for the next round):**
1. Forced recompute: the reuse decision at `generate.cpp:16157-16180` (live, checkpoints) and the parked / slot branches
   (`:16361`, `:16396`, `:16441`, `:16496`) must be skipped when `req_harm_pass`; the `resume == 0` path (`:16572`) then zeroes the
   session.
2. The window hook: `read_windows` (`generate.cpp:16787`) must take the serial loop for a harm pass (the `read_windows_pl` branch at
   `:16790` is bypassed only when `!req_harm_pass`), call `window_exact_top1` after `ver.run` (`:16808`), and call
   `route_harm_idle_settle` per row against the stored stand-in tops. The head sampling is off in that loop (`NoHeadSampling`,
   `:16792`): check that `head_logits_` is still written with it off before relying on `window_exact_top1`.
3. Snapshot and restore: `conversation_snapshot_save` before the pass (the view as at `generate.cpp:11624`, `ConversationView{live,
   live_imgs, checks, cvec}`), `conversation_snapshot_restore` on cancel (in the request-end block, `generate.cpp:19770-19787`, where
   `cancelled` is known). The RAM admission is the parking code's (`:11600-11615`). Not written.
4. Decode-side recording: `dyn_top1_` is produced only when `dyn_on || fragile_on` (`verify.cpp:3905`, `:3909`, `:6653`). Under
   `STRATA_HARM_IDLE` it must be enabled and read once per decode window into `HarmIdleStore` (`include/strata/core/harm_idle.hpp`).
   The between-window spot is not located; `route_fragile_gaps` (`verify.cpp:9127`) is the only reader today.
5. The request-end log line (pass start, abandon, finish, positions, flips, pass ms, snapshot bytes, K/V length before and after).
6. The mask learner and the subfit learner are NOT fed in this round (owner's rule): budget search only, once (1)-(5) exist.

**Warning for anyone who sets `STRATA_HARM_IDLE=1` now.** The server will send `harm=1` reads after idle gaps. The engine reads
them as ordinary warm reads: no exact recompute, no flip count, no snapshot. They cost GPU time for nothing. Do not enable it on 8095
until blockers 1-5 are in.

**First-test checks (when the engine half exists).**
(a) Same answer for a request that arrives mid-pass as for the same request without a pass (greedy, same tokens, same seed).
(b) Added latency for that request: measured, to be compared with the bound above (one window plus the restore).
(c) The next turn reuses the K/V: its `RESUME` equals the conversation length after the pass, and the reused tokens are not re-read.

**What could not be verified (no build, no engine run, no 8095).** The server half is tested by `serve/test_server.py` (351 tests,
OK) and by direct checks of `harm_pass_due`, the key line and the cancel rule. `generate.cpp` was not compiled; the three engine
edits (`:15853`, `:15905`, `:15937`) are plain declarations, a key branch and a log line. The warm-style read's behaviour under
STOP and its prompt-cache effects were read, not run.

---

## As built, round 4 (15 Dec, branch `qdh-harm-idle2`): the engine replay; not built, not run

**Rule of this round:** no build, no engine or server run, no 8095, no GPU. `generate.cpp` and `verify.cpp` are edited by reading
only. The Python side is `py_compile`d. Everything is behind `harm=1` on the engine line, which the engine honours only when
`STRATA_HARM_IDLE` is set (`generate.cpp` ~15941). Without the flag nothing changes.

**Greedy detection (the lead's simplification).** The engine cannot tell from the harm request what the original request sampled: the
pass carries no temperature. So the server decides and says so:
- `serve/server.py` `harm_greedy` (~3848): the merged sampling dict has temperature absent or <= 0, and repetition, frequency and
  presence penalties and logit bias all at their identity values.
- `PromptCache.after` records `held_harm = (len(held), harm_from)` only for such a request, with `harm_from = len(ids)`, the index
  where the reply starts (`serve/server.py` ~5737, `serve/prompt_cache.py` `after`). A warm read (a pass too) records none.
- The engine trusts `harm_from`: without it (or out of range) it refuses with `ERR harm pass refused` and does nothing.
- The server skips a conversation that has no `held_harm` record, so a sampled request gets no pass.

**Row rule.** Row `p` of a window is the distribution that predicts token `p+1`. For each `p` with `harm_from <= p+1 < n`
(`p+1` is a reply token), flip = `(exact top-1 of row p) != cur[p+1]`. The last reply token has no successor in the pass, so it is not
checked.

**Hook table (file:line, this tree).**

| Step | File:line | What it does |
| --- | --- | --- |
| Request line | `serve/server.py` ~1372-1377 (`sampling_keys`) | `harm=1`, then `harm_from=N` when the pass has a boundary |
| Greedy rule | `serve/server.py` ~3848 (`harm_greedy`) | temperature <= 0 or absent, penalties and bias at identity |
| Record | `serve/prompt_cache.py` `after` (`held_harm`), `serve/server.py` ~5737 | the reply start, greedy requests only |
| Idle loop | `serve/server.py` `_harm_idle_loop` (~4590-4620) | needs `held_harm` matching `len(held)`; an engine refusal (ERR) is not retried |
| Pass request | `serve/server.py` `harm_pass(ids, cancel, harm_from)` | passes `_strata_harm_from`; the client body cannot set it (pop next to `_strata_harm`) |
| Parse | `src/program/generate.cpp:15909` (`harm_from`), `:15941` (gate on `harm_idle_on()`) | `req_harm_from`, `req_harm_pass` |
| Snapshot and refusals | `generate.cpp:16274-16320` | the refusals (batch, layer split, pictures, cvec differs, session not holding this conversation, RAM admission, snapshot failure) all come before any state change; the snapshot is taken with `conversation_snapshot_save` (session K/V, running state, checkpoints); the checkpoints move aside (`harm_checks`) |
| Forced no-reuse | `generate.cpp:16313-16326` | `resume = 0`, no live, slot or parked source; the read starts at 0 and `session_zero` rewrites the K/V in place |
| No parking | `generate.cpp:16329` (`parked.tokens = 0`), `:16393` (`park_worth` false while `harm_on`) | nothing parked, nothing borrowed |
| Windows | `generate.cpp:16741` (`windows_ok`), `:16866` (no pipelined read for a harm pass) | every part through `read_windows`' serial loop |
| Exact top-1 and settle | `generate.cpp:16896-16907` (after `nonfinite_hit`, before the commit) | `window_exact_top1`, then `route_harm_idle_settle(0, flipped)` per reply row; arm 0 |
| Abandon | `generate.cpp:18195-18210` (after `sp_ok`) | `conversation_snapshot_restore`, then `live`, `live_imgs`, `live_ok`, `checks` back |
| Log line | `generate.cpp:18282-18287` | positions, flips, ms, abandoned, snapshot bytes, K/V before and after |
| Verifier | `src/core/verify.cpp:8362` (`window_exact_top1`), `:8397` (`route_harm_idle_settle`) | unchanged this round |

**Arm (the choice).** `route_fragile_settle` takes its arm from `auto_cut_arm`, the arm of a live cut. A replay row has no cut, and its
decode-time arm is not recorded (the lead's rule: no decode-side recording). The replay runs prompt windows, which take the static
budget (`route_budget_window(false)`, `verify.cpp` ~8983), so arm 0 is the arm those rows were read with. This is a choice, not a
measurement.

**Latency bound for a real request that arrives mid-pass (designed, not measured).** The server cancels the pass at once (`_supersede`
sets the cancel of every harm record). The engine polls `stop_req` at the start of each window (`generate.cpp` ~16880), so the new
request waits for at most one window of exact prefill (`S` tokens), then for the snapshot restore: a host-to-device copy of the K/V for
the conversation's `n` tokens plus the GDN state (the image's `bytes()` is logged as snapshot bytes). The bound is
`t_window(S) + t_restore(n)`. The restore has not been timed. Its cost is real and sits on the new request's path.

**Known gaps and choices, to verify on the first test.**
1. **Nothing here is compiled.** `generate.cpp` (about 130 changed lines) and `verify.cpp` are unbuilt. `harm_idle.hpp` alone compiles
   under `g++ -fsyntax-only`.
2. **The exact-argmax tie rule** is the first maximal id (`harm_idle_argmax`). The served greedy path's tie rule (`argmax_rows`,
   `sample_tokens` with greedy) may differ on exact ties, which would count as a flip. Not checked.
3. **Head logits with head sampling off.** `NoHeadSampling` is on in the serial loop. Read: `head_logits_` is written by the head GEMM
   regardless of `head_sampling_` (`verify.cpp` ~6618-6646); only the sampling is gated (`:8120`, `:11067`). Not run.
4. **`live` may hold one token more** than the conversation (the engine's own extra token, `prompt_cache.py` `after`). The check is
   therefore a prefix check (`live.size() >= n` and the first `n` equal), and the snapshot restores the whole `live`. Not run.
5. **Embedding rows.** If `sp.embd_rows` is set, `windows_ok` still returns false and the part is read batched: no comparisons. The
   log line then shows `positions 0`. Pictures are refused earlier, so this should not occur.
6. **Snapshot round trip with the drafter (`use_mtp`) and the GDN state** on the GPU is unverified; the restore uses the same draft
   pointer as the save.
7. **Refusals** come back as `ERR harm pass refused: ...`; the server raises ValueError, logs it, and does not retry that conversation.
8. **Not done:** the mask and subfit learners are not fed (round 3 rule). Decode-side recording is not added (the lead's rule).
   STRATA_HARM_IDLE stays off on 8095 until a build and the three first-test checks above (same answer, measured added latency, next
   turn's `RESUME` equal to the conversation length) pass.
