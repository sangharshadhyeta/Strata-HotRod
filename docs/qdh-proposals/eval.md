# Showing QFN quality where it matters, at little speed cost: evaluation proposal

Design only. No code, builds, engine runs, GPU, or downloads.
Sources: `lm_readme.md` (QDH v0.5: Part VIII §24-26, Part X §34-36), `docs/DESIGN-living-model.md` §4 (gate) and §6 (validation).
Note: the Strata-q4 checkout is on `qwen4-load`, and the `living-model` branch README has no QDH text. The QDH proposal exists only in the job copy.

## 1. Reference points (one fixed panel, same build, 262K, one leg each)

- **A: 35B alone** (Qwen4-35B-A3B, shipped routing). Reuse the known numbers only if build and panel hash match; otherwise re-run.
- **B: QFN alone** (about 17-22 tok/s on this PC).
- **C: hybrid.** The 35B hosts everything; selected picks run through mapped QFN experts, with an escalation rule.
- Every leg: distinct prompts per arm (the prompt cache persists across restarts), `STRATA_LEARN_PROFILE=0`.
- **Panel, frozen before any tuning:** exact-answer items (fib30, 2^40, sum80, needle), MMLU-Pro items, code tasks, long-context recall at 64K/128K/256K, and the user's own prompts split by time. Split it into a discovery half and a held-out half.

## 2. Finding the cases where QFN is better

- Run A and B on a broad discovery set (a few hundred prompts across all buckets, T=0, plus repeats for variance).
- Keep an item when:
  - QFN is right and the 35B is wrong (exact answer, checked by hand), or
  - both are right but QFN's answer reads clearly better (read blind to the label).
- Drop items where both are wrong. Record a reason for each kept item.
- Selection bias is expected. The held-out half decides whether the gain is real.
- The "40 MMLU-Pro questions" were not found in the repo. Repo docs cite 210- and 60-question MMLU-Pro runs (`docs/perf-ideas.md`), so the source set needs confirming.

## 3. Measures

- **Correctness, by hand.** Every answer is read. Any exact-answer error disqualifies the setting. Degeneration (loops, stray tokens, broken words) and degradation (worse but well-formed) are reported separately. Long thinking is flagged as a red flag.
- **Escalation share:** the fraction of generated tokens that used QFN experts.
- **tok/s:** the number after " generated in " (answer speed, not prompt speed).
- **SSD bytes per token**, from the engine counters, per leg.
- **Flips:** tokens that change when QFN experts are used, from the re-check counters (names to confirm in the engine source). Report two rates: flips on escalated tokens, and flips on tokens that never escalated. The second is the map-noise signal.
- **Frozen-base check.** On a probe set (held-out prompts where the 35B is right), compare the hybrid's next-token distribution with the 35B's: KL per token and top-1 agreement. Measure the noise floor first, as 35B vs 35B on a repeat run, so KL is read against that floor.

## 4. Order of experiments, each with a stop/go bar

Bars are proposals to set before running.

- **E0 Reference panel (A, B, held-out).** Go if B beats A on the QFN-win items. Stop the QFN-quality claim if no such items exist, since the mapping is then not needed.
- **E1 Offline probe (no engine).** For captured inputs at each layer, compare mapped-from-35B expert outputs with QFN expert outputs, on held-out inputs. Go only if the mapping error is clearly below the gap between QFN's and the 35B's expert outputs. This must pass before any engine work.
- **E2 Context check (offline).** Run a QFN expert with its own attention context and with the 35B's. Go only if the 35B-context version is aligned. If it is not, restrict mapping to the layers where it is, or drop it.
- **E3 Trigger replay (offline, on 35B traces).** Test escalation triggers (router margin or entropy) on the 35B's own traces. Go if the trigger fires on most of the 35B's wrong tokens and on at most about 10% of all tokens.
- **E4 Engine, discovery set.** Hybrid vs A and B: tok/s, SSD bytes per token, escalation share, flips, KL, and every answer read. Go if tok/s is at least about 80% of A, escalation is at most about 10%, there are zero exact-answer errors where A has none, and KL stays inside the noise floor on the probes.
- **E5 Held-out panel, three draws.** Go if at least half the QFN-win items are rescued and no new losses appear.
- **E6 Live canary.** Follow the DESIGN §4 gate: promote only with a version switch and rollback.

## 5. Risks and how they show

- **Map noise everywhere.** Flips on non-escalated tokens rise; KL on 35B-correct probes rises above the noise floor; hand-read answers degrade.
- **Escalation never triggers.** Escalation share is near 0; hybrid output matches A exactly; no QFN-win items are rescued in E5.
- **Escalation too often.** Escalation share is high; SSD bytes per token and read waits rise; tok/s collapses below the E4 bar.
- **QFN's expert is wrong without its attention context.** Degeneration shows up in hand reads at escalated positions; KL spikes at those positions; E2 fails.
- **Long thinking.** Thinking length grows relative to A on the same items. Count it as a red flag, not as a quality gain.
- **Selection overfit.** Gains on the discovery set vanish on the held-out half.

## 6. Reusable files

- `leg_multi.py`: one config per leg (env as k=v), restarts the 8095 server, and runs the exact-answer prompt set. Note: 8095 is the user's server, so do not run this without the user's go-ahead.
- `leg_qfn.py`: repeated code draws (Fibonacci) through `ask.py`. Note: it also restarts 8095.
- `check_answers.py`: exact-answer check plus tok/s from logs. Its verdicts are a first pass only; every answer still gets a hand read. It uses regex in the harness, not in the engine path.
- `needle_long.py`: long-context needle recall, by size tag.
- `bench_prompt.py`: prompt-length sweep for speed.
- `ask.py`: single-request client used by the legs.
- `mmlu_fail.py` (in tmp): not read here. Check it before using it as the MMLU runner.
- Server start scripts: `start_8095_q4model.sh` (35B), `start_8095_qfn.sh` (QFN). Both restart 8095, so they need the user's go-ahead.
