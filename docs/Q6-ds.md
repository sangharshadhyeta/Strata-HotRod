# Q6 on DeepSeek: re-check improvements (gating, paired tests, saved state, margins)

Branch `ds-q6`. Ported from the Qwen engine ("main", Strata-edge0), ten commits. Nothing here changes the re-check's own on/off
default (`STRATA_FRAGILE_RECHECK`, on where it is today, and the tuner that needs it): the changes decide better, or cost nothing, when
the re-check runs. The one new source of re-check cost (explore cuts) is opt-in. Not built or run by the porter; the lead builds.

Files: `src/dsv41/ds4_paired_test.hpp` (new), `ds4_standin_pool.hpp` (new), `ds4_tune_selftest.hpp` (new), `ds4_standin_tune.hpp`,
`ds4_model.cu`, `ds4_main.cpp`, `tests/dsv41/ds4_tune_selftest.cpp` (new), `CMakeLists.txt` (target `ds4_tune_selftest`).

## Per commit

| main commit | what it does | DS | main's default | DS default |
|---|---|---|---|---|
| 8d788837a paired sequential tests | budget and mask tests decide on d = ln(rate_cand/rate_base) per pair of runs: move when mean-2se > ln(1+effect), keep when mean+2se < it or at the cap | PORTED (`ds4_paired_test.hpp`, `StandinTune::pair_done/finish_test`, `mask_test_end`) | on, `STRATA_TUNE_MIN_EFFECT` 0.03 | on; `STRATA_TUNE_PAIRED=0` = the old point test (cand >= 1.02 x base; mask: two wins in a row); `STRATA_TUNE_MIN_EFFECT` |
| 625c19635 re-check by draft confidence (counters) | buckets verify-window rows by the MTP drafter's probability | NOT APPLICABLE: DS stand-ins, the re-check and the tuner run only on single-token decode steps (`T == 1`, `step()`); DSpark verify windows run exact, so there is no drafted row to bucket | on (counters) | - |
| ae47f36fd re-check gate (rules 1-4, eligibility, audit cadence, P_HI mover, rank flips, ranked prefetch) | which rows of a multi-row verify window may be cut; audit windows | NOT APPLICABLE for the same reason (one row per step, no confident/uncertain rows). DS's own gate is `gap < k x risk`, tuned by the k evidence, which already exists. Its skip count is now a counter (`skipped by the k gate`) | on | - |
| f4dcc9ddd recheck-cheap: row-0-only exact successor, cut prefetch, cut counts + Wilson cut guard | changes 1 and 2 are about windows (the exact successor of a cut window, the cut row's picks) | changes 1, 2 NOT APPLICABLE (DS re-runs the one token; nothing to narrow). Change 4 PORTED: re-checks per token per arm, `paired::cut_veto` (candidate Wilson lower bound > 2 x base upper bound blocks a move, reason "cuts"), applied to budget, mask and margin tests; counts in the test lines | on | on; `STRATA_TUNE_CUT_GUARD=0` off (needs the paired test) |
| 43d803f24 tuner rotation with cap multipliers and prefetch count | new test kinds for the shift cap and the cut prefetch | NOT APPLICABLE: DS has no shift cap and no cut prefetch. The rotation machinery IS ported (budget -> mask -> margin -> budget, kinds that are off skipped) for the margin test below | on with the gate | rotation on, margin kind opt-in |
| 5839758f1 H1 k from evidence above the noise floor | r*, Wilson 90% vs control upper bound, halve with a full ring | ALREADY IN DS (`k_update`, 9 Nov port); nothing to do | on | on (unchanged) |
| 5839758f1 H2 margin m (k_eff = m x k_safe) as a tuner kind with the explore veto | speed-tuned cut threshold below k_safe | PORTED, opt-in (`set_margin_test`, `margin_begin`, `paired::explore_veto`, `margin_candidate` 0.6..1.5); `k()` returns k_safe x arm's m; the file keeps `margin`, `mstep` | on with the gate | OFF: `STRATA_TUNE_K=1` AND `STRATA_FRAGILE_EXPLORE_EVERY>0` (the margin test is blind without explore flips: a lower k only looks cleaner); `STRATA_FRAGILE_K_MULT` start value |
| 6fa52a9c5 persist control re-checks, seed the floor at load, early cadence | ring of 400 + cumulative counts, strict parse | MOSTLY IN DS (ring saved and seeded at load, early cadence "every 2nd until 20 controls"). PORTED the rest: ring 256 -> 400, cumulative `ctrlseen`/`ctrlflips` saved and restored, whole-ring validation (a ring with a character other than 0/1 or more than 400 entries is ignored as a whole, the rest of the file is still taken, a counter says so) | on | on |
| 1757a7d3f k no longer ratchets down: explore cuts, this run's flips only, K0 pins | every 16th eligible token with no normal cut re-checks a row with ratio in [k, 8k) | K0 pin and per-process ring ALREADY IN DS. Explore cuts PORTED (`StandinTune::explore_due`, `step()` path) but OPT-IN | on (every 16th) | OFF (`STRATA_FRAGILE_EXPLORE_EVERY=0`): it adds about 1/n extra exact passes, a cost the user wants kept off; set 16 to match main |
| 79b879653 flips judged on the argmax, noise control, k steps capped | | ALREADY IN DS (`logit_top2` id compare, control re-check, 0.5x-1.5x per update) | on | on (unchanged) |
| 4e0b5d18d pooled stand-in estimates | a pair with few samples borrows its (layer, e) / layer group's mean sums | PORTED (`ds4_standin_pool.hpp`; `learn_est`, `learn_finish`, `learn_load`, `bal_round`, `learn_print`). The balance's err uses the pooled estimate; the corrections table takes the pooled c only with `DS4_STANDIN_POOL_APPLY=1`. The learner itself (`DS4_STANDIN_LEARN`) stays opt-in/observe as today | pooled err on, apply opt-in | pooled err on (when learn+balance run), `DS4_STANDIN_POOL=0` off, apply opt-in |

## Decisions that differ from a literal copy

- Pair length. Qwen pairs are windows of several tokens with a 12-pair minimum; a DS run is 8 single tokens. Minimum 50 pairs (400 tokens per
  arm, what the old point test ran), cap 160 pairs (1280 tokens) for budget tests, 240 for mask tests (old point test: 1600 tokens). A
  12-pair minimum would have starved the quality gate (200 tokens per arm) and the learned clean ceiling (400 tokens per arm), which stops
  the budget climb. The paired rule can only end a test later than the minimum (up to the cap) when the evidence is unclear.
- Too little data keeps today's behaviour: no decision before 50 pairs, a cap with no decision keeps the base, the quality veto needs 200
  tokens per arm, the cut guard 200 tokens per arm, the explore veto 16 explore cuts, the margin only ever moves inside 0.6..1.5.
- The mask learner's second learner (`ml_update`: flip-rate split of masked vs unmasked, 2 standard errors) already is a significance rule
  and is not part of Q6.

## Saved state

`<pack>/standin-tune.txt`, written through `.tmp` then `std::filesystem::rename`, a cut-short file refused whole (a line without its newline,
as before). New optional keys, ignored by older engines: `margin`, `mstep`, `ctrlseen`, `ctrlflips`. A file of before loads unchanged. The file
lives in the model's pack directory, which is its model match; nothing is deleted or reset by this change. The learner file
`standin-learn.bin` is unchanged (groups are rebuilt from the pairs at load).

## Log lines and counters

- Start: `ds4: stand-ins: tuner tests: paired sequential ..., cut guard on, explore cuts off|every N, margin test on|off (...)`;
  `ds4: stand-ins: learn pooling on|off ..., corrections pooled|per pair`.
- Every 1024 decode tokens (cumulative): `ds4: tune: N tokens: re-checks R (controls C, explore X), skipped by the k gate S; paired pairs P in T
  tests (keeps: below effect, cap, quality, cuts); decisions changed D (k moves K); k_safe x margin`.
- Each finished test: `ds4: tune: budget test cand vs base: paired, pairs P, mean d, se, -> move|keep (reason); tok/s; flips/100 tok;
  re-checks/100 tok`, `ds4: tune: margin test ...`, and the mask line (`ds4: request: auto mask test ...: pairs, mean d, se, -> move|keep (reason)`).
- Learner request line: pairs ready (own), experts pooled, balance-ready pairs borrowed.
- `stats()` (request and exit line) adds `paired|point tests, margin m, controls ever`.

## Self-test (GPU-free, no model)

`DS4_TUNE_SELFTEST=1` runs it at start and goes on, `=2` exits with the result; or build target `ds4_tune_selftest`. Checks: a +10% candidate
moves; A/A keeps; +1.5% (under the minimum) keeps; quality veto, cut guard, explore veto, margin bounds; a 3-sample pair is ready through its
expert group and not without one; the 450-control ring round trip (ring 400, seen 450, flips 45) and the refusal of a bad ring. Last line
`ds4 TUNE-SELFTEST: PASS|FAIL`.

## What a test should look for

1. `DS4_TUNE_SELFTEST=2` prints PASS.
2. `ds4_standin_tune_test` still passes (the budget climb now runs under the paired rule; thresholds are 3% instead of 2%, so the climb stops a little earlier near the knee - the test accepts b in [0.3, 0.5)). If it fails, run it with `STRATA_TUNE_PAIRED`-equivalent `set_paired(false)` to separate the port from the rule.
3. In a run with the re-check on: `budget test ... paired, pairs 50..160 ...` lines, fewer moves than before on noise (A/A moves ~0), the 1024-token `tune:` line with growing pairs and `skipped by the k gate`.
4. With `DS4_MASK=learn`: mask lines with pairs/mean d/se; a win moves at once (no "first win" message).
5. With `STRATA_FRAGILE_EXPLORE_EVERY=16`: explore count rises ~1/16 of unskipped tokens; `STRATA_TUNE_K=1` additionally: `margin test` lines.

## Risks

- Paired tests last at least as long as before and up to 3x (budget) when the effect is near the 3% line; wall-clock noise from other load
  widens the se and lengthens tests, never forces a move.
- The 3% minimum effect is stricter than the old 2%: the budget may settle a little lower. `STRATA_TUNE_MIN_EFFECT=0.02` restores the margin.
- The cut guard can keep a budget candidate that is faster only because its extra re-checks happen to be cheap; it needs 2x the base's rate.
- Explore cuts / margin test are opt-in and untested on DS; the margin test with explore flips as its only quality signal is the one place
  that could lower k_eff wrongly if explore flips are too rare (the veto needs 16 explore cuts in the candidate, else it does not block).
- Ring 400 makes the noise floor's upper bound tighter (more evidence): k can move a little more readily once 400 controls exist.
- Code was written without a compiler available to the porter: expect to fix typos on first build.
