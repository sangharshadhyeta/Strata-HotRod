# Outcome trainer for the donor demand gate and pool

Status (16 Dec): WRITTEN AND UNIT-TESTED, NOT RUN ON THE ENGINE. No server was started and 8095 and the GPU were not
touched. The dry run used a stub engine. The real run waits for the gate (the keys the notes list, see "Spec keys").

Code: `tools/qdh/train/` (new files only). Tests: `tools/qdh/train/test_trainer.py` (47 tests).

## What it trains, and how a trial is scored

The first policy is the parameter vector of the donor pool spec (v3, `pick router` rows, see `donor_pool_notes.md`):
`weight`, `topk`, `pool_ram_mib`, `min_prob`, `scale`, and which of the five fitted pairs (`row_specs.POOL_PAIRS`) are
on. Parameters live in a unit box; `params.py` maps them to values (bool = u >= 0.5, pool_ram_mib on a log scale).

One TRIAL = the 35B host served with one spec (`STRATA_QDH_ROW`), run on K verifiable questions by the streaming client
`gate/unbounded_ask.py` (10 minutes per question, thinking recorded). The server start, the config check, the learned
state copies and the restore all go through `gate/common.sh` (`start35`, `learned_begin`, `learned_end`,
`restore_serving`, `stop_server`) via `trial_arm.sh`; nothing is reimplemented there.

### Reward per question (`rules.py`)

| case | reward |
|---|---|
| right: finished (finish_reason stop) and the exact answer | +1 + 0.5 * clip(1 - tokens / ref_tokens, -1, 1) |
| wrong: finished, answer not exact | -1 (no length term: a short wrong answer is not rewarded) |
| unfinished: timeout, finish_reason length, no finish | -0.5 (no length term, even with a correct text) |
| void: ERROR or NOT_RUN (engine or client failure) | the question is re-run once; still void = the trial is void and not scored |

Right answers therefore score between 0.5 (twice the reference length or more) and 1.5 (half or less).
`ref_tokens` of a question = median completion tokens of the FINISHED host-alone runs of that question (the baseline).
Trial reward = mean over its questions.

Answer rule (a proposal only, every answer is logged in full for reading): the text after the last `ANSWER:` on its
line, commas and spaces removed, compared with the expected answer after the same stripping. `**41**` is wrong under
this rule. Nothing else is stripped.

### Removal and parents (the owner's rule)

- REMOVED: a trial whose mean reward is strictly below the host-alone mean reward on the SAME questions. It stays in
  the ledger with its verdict, is never a parent and generates no offspring.
- PARENTS: the top ceil(0.25 * kept) trials of the generation by reward, plus the ELITE (the best-so-far, validated on
  fresh questions). The elite is always a parent.
- NEW MEAN: log-rank recombination of the parents (CMA-style weights). Step size sigma_g = max(0.05, 0.25 * 0.8^g).

### The optimiser (`es.py`)

A (mu, lambda) evolution strategy with SPSA-style paired perturbations on the unit box. Each generation draws
`lam_pairs` Rademacher directions; each direction gives two trials, mean +- sigma * delta. The two members of a pair
share delta, so `pair_diffs` in the ledger is a directional measurement. The pair differences are logged as a diagnostic
and are not used as an update (the update is the recombination). The precedent is the forward-only SPSA of
`tools/router_grad/` and `docs/DESIGN-router.md` section 5.

### Fresh-question check before a new best (`trainer.py`, `check_candidate`)

A candidate that beats the elite on TRAIN is re-run on a FRESH validation block (a block never used before), with the
incumbent (the elite, or host alone when there is none) on the same questions. The candidate becomes the elite when its
mean paired difference to the incumbent exceeds `accept_z` times the standard error of that difference (default
`accept_z` 1.0; the standard error is computed from the paired per-question differences, not a constant). Validation
block 0 is run as the host-alone baseline at the start (reference lengths; never used to choose). Checks use blocks 1, 2, ...

## Questions and the split (`problems.py`)

Five generated families with exact answers computed by Python, in the panel's shapes: `bigint_mul_add` (panel d081),
`digit_sum_pow` (d082), `bit_count_pow` (d083), `modpow` (d091), `lcg_parity` (d133). The sixth, `divisor_product`
(panel d089), is used only in TEST.

| split | content | use |
|---|---|---|
| TRAIN | 8 generated (seeds 1000-1007, five families round-robin) | scores every trial; the removal reference |
| VALIDATION | blocks of 8 generated (seeds 2000 + 100 b + i); block 0 is the start baseline, blocks 1, 2, ... the checks | fresh-question acceptance, never reused |
| TEST | the panel's five hard items (d081 d082 d083 d091 d133, verbatim from `panel.jsonl`) + 8 generated divisor_product items (seeds 3000-3007) | once, at the end: host alone and the elite. Never read by the optimiser |

d089 itself is not in TEST: it was used in earlier experiments (`RESULTS-d089-rep10-15dec.md`).
`problems.check_disjoint` refuses an overlap of ids or prompts, and a panel item in TRAIN or VALIDATION.
The sets written for inspection: `/root/.claude/jobs/743230e4/tmp/outcome_sets/` (`make-sets`).

### Difficulty and the calibration check

The generator level is the panel's hard level. Nothing in the existing data measures the generated families:
`calibrate.py` reads the existing result files and finds ONE distinct question per family (the panel's). Table from
`hard5_unbounded` (the 10-minute arms, 3 arms):

| family (panel item) | question-arm rows | solved in 10 min | median tokens | median wall (s) |
|---|---|---|---|---|
| bigint_mul_add (d081) | 3 | 2 | 32,957 | 289 |
| digit_sum_pow (d082) | 3 | 2 | 48,374 | 389 |
| bit_count_pow (d083) | 3 | 2 | 47,512 | 317 |
| modpow (d091) | 3 | 2 | 19,388 | 140 |
| lcg_parity (d133) | 3 | 0 | 54,754 | 271 |

The host alone (off arm) got d133 wrong ("1000"; expected 959, checked in Python). The 12,000-token runs
(`hard12/`, `d089_rep10/`) are a different regime (a token cap, not the 10-minute limit): `calibrate.py` lists them and
does not mix them in. The trainer's own check is the calibration: after the TRAIN baseline it computes the host-alone
solve rate (right and in time); outside [0.25, 0.75] it REFUSES to train unless `--allow-off-calibration` is given.
Re-make the sets with another level if it refuses (the level is a generator argument, currently fixed at the hard level).

## Ledger (the measured constants)

`/mnt/nvme/strata-data/qdh/train/ledger.jsonl`, one JSON line per record. Kinds: `run` (settings), `baseline` (host alone,
every question's outcome and answer), `trial` (params, spec, per-question outcome, answers, tokens, wall, reward,
baseline reward, verdict `kept` / `removed:below_baseline` / `void` / `invalid`), `gen` (parents, sigma, pair
differences, elite), `check` (fresh-block comparison and decision), `test` (once). The trainer rebuilds all its state by
replaying the ledger. A torn last line is skipped and counted.

This ledger is meant to be the record of the measured constants of `docs/DESIGN-living-model.md` and of section 11 of
`docs/DESIGN-router.md` (the living-router design; that file is in the router worktree, `Strata-router-train`, not in
this one). The constants measured here (the removal reference, the accept margin, the step size) are to be recorded
there by hand; the trainer writes the ledger and does not edit those documents.

## Budget (what a night buys)

- Trial of K = 8: at most 8 x 600 s = 80 min of questions, plus about 15 min of server starts (the hard cap is K x 10
  min + 15 min, enforced by killing the group after a clean 8095 stop).
- Measured per-question wall of the host alone on the five hard items (10-minute arms): 104, 389, 317, 178, 271 s,
  mean 252 s. So a K = 8 trial is about 8 x 252 s = 34 min of questions plus starts: about 40 min, not the 15-30 min
  of the brief. It is 15-30 min only if the generated questions are much easier than the panel's hard five.
- Baseline on TRAIN plus block 0: about 70 min (once per run).
- A check: 2K runs for the first (host alone + candidate), 3K later (host alone, elite, candidate): about 70-100 min.
- An 8-hour night: 70 min baseline, a check (70-100 min), and about 4-5 h of trials = 6-7 trials of 40 min.
  With lam_pairs = 3 (6 trials per generation) that is ONE generation per night. With lam_pairs = 2 (4 trials) it is
  one or two generations. Population size and the number of generations are therefore small: judge after two nights,
  not one.
- TEST: 2 x 13 questions, about 1.8 h at the measured mean when the elite exists. Run once per run directory.

## What is NOT trained yet

1. The gate signal keys (T_on, T_off, ema A, dwell W, warm N). They are NOT in `donor_pool_notes.md` yet. `params.py`
   lists them as PENDING_KEYS and `SpecWriter` refuses any spec with them (`PendingKey`). When the notes list them and
   `spec_text` writes them, move them into `live_params()` and add their range.
2. The router adapter's own weights. The interface: a further block of `Param`s appended to `live_params()` (the unit
   vector grows, the ES does not change), and a writer `adapter_for(params) -> path` beside `spec_for`. `params.ROUTER_BLOCK`
   marks the place. Nothing is built.
3. Per-token weights, the host layer set beyond the five fitted pairs, and the stand-in rule (the donor-pool notes list
   them as not applied).

## Risks

- Overfitting to few questions: TRAIN is 8 questions, and every trial sees the same 8. Selection noise dominates at this size.
  Mitigation: the fresh-block check before a new elite, and TEST once. Expect false elites; the check is the guard.
- Reward hacking by shortening: the length term is paid only on right answers, and a short wrong answer gets -1. A policy
  that trades correct answers for brevity still loses reward on the wrong ones. Watch the solve rate beside the mean.
- One run per question: noise of one sample per question. The removal reference is one host-alone repeat by default
  (`--baseline-repeats`); two repeats halve its noise and double the baseline cost.
- The check's accept margin is `accept_z` times the paired standard error. A candidate with zero true difference passes
  one-sided with probability about 16% at `accept_z` 1.0 and 5% at 1.645. A stricter rule costs candidates that really
  win at K = 8. This is the user's setting to choose.
- Strict answer extraction: an answer written as `**41**` or `$41$` is wrong. The answers are logged in full for reading;
  a wrong verdict caused by the extraction must be read, not trusted.
- Engine overrun: in `hard5_unbounded/res_f.json` a question ran 712 s against a 600 s limit (finish `length`). The client's
  per-question shutdown did not end it at 600 s; not diagnosed here. The trial's hard cap still bounds the arm.
- The 8095 lock is held for the whole run (flock on the same file the gate scripts use). The main session cannot use 8095
  while the run is going. The run is started only when the user says the GPU is free.
- `start_8095_q4model.sh` (existing) removes old `strata_q4model_*` binaries in the job tmp directory when it starts.
  The gate machinery does this on every start; the trainer does not change it.

## Interface summary

- `trainer.py make-sets --out DIR`: writes TRAIN, TEST, validation blocks; checks the splits.
- `trainer.py run --runner fake|gate ...`: the loop. `--runner fake` needs a scratch `--ledger` (the real ledger is refused).
  `--runner gate` needs `--confirm-8095` and `--tree` (the build with the pool; `queue_hard5_unbounded.sh` uses
  `/home/Projects/hotrod/Strata-donor-pool`, not built in this worktree).
- `trainer.py status --ledger FILE`: the summary.
- Stop: `touch RUN/STOP` (checked before each trial and each check; the run ends with the server restored, no TEST).
- Resume: run the same command again on the same run directory and ledger. Recorded trials are not repeated.
- A run directory with a TEST record accepts no more training (test is used once).

## Start command for a real run (after the gate is built and the user says 8095 is free)

```
RUN=/mnt/nvme/strata-data/qdh/train/run_$(date +%F)
LEDGER=/mnt/nvme/strata-data/qdh/train/ledger.jsonl
cd /home/Projects/hotrod/Strata-donor-gate
nohup /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/trainer.py run --runner gate --confirm-8095 \
  --tree /home/Projects/hotrod/Strata-donor-pool --run-dir $RUN --ledger $LEDGER \
  --train-k 8 --val-k 8 --lam-pairs 2 --max-trials 12 --time-budget-hours 8 --per-q-s 600 --max-tokens 200000 \
  --baseline-repeats 1 --accept-z 1.0 > $RUN.out 2>&1 &
```

It is not wrapped in `systemd-run --scope -p MemoryMax=2G`: the server runs under the trainer's process tree and must not
be capped. The trainer itself is small. Do not start it without the user's go: it takes the 8095 GPU for hours.

## Tests and dry run

- Unit tests (47): reward cases (right, shorter, longer, clipped, wrong, short wrong, unfinished, timeout, void, no
  reference, answer rule), removal (below, equal, above, void, invalid), parents (top quarter, elite always, no duplicates),
  ES (paired proposals, sigma floor, recombination), the toy optimum (noise-free: max error 0.013 in 60 generations;
  with noise 0.01: max error 0.015), the question generators (answers recomputed independently), the splits (overlap
  refused, panel items), calibration on the existing files, the spec writer (round trip through the reference reader,
  pending and unknown keys refused, no active pair refused), the ledger (torn line), the whole loop on a toy runner
  (record kinds, fresh block indices, resume without repeats, stop file, budget, calibration refusal, void retry
  with one re-run), the fake streaming engine end to end with the real client, and the two CLI refusals.
- Dry run (stub engine, scratch ledger, `/root/.claude/jobs/743230e4/tmp/outcome_dryrun/`, last run): 4 generations of
  6 trials each (24 trials: 20 kept, 4 removed below the host-alone reference), 4 baseline records (TRAIN, validation
  block 0, the one check's block, TEST), 1 check (block 1, accepted, paired difference 0.80 with standard error 0.35),
  TEST once: host alone 0.231 mean reward / 0.615 solve, elite 0.632 / 0.769 (13 questions; a stub, not the engine). Resume: a run
  stopped at 7 trials continued from generation 1 without repeating a trial. The stub's quality curve is invented
  (weight near 0.3 is best): these numbers test the plumbing, not the engine.
- Run the tests under the scope, with the venv (numpy is needed by `row_specs.py`):
  `systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/test_trainer.py`
