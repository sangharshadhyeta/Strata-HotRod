# Outcome trainer for the donor demand gate and pool

Status (16 Dec, updated): WRITTEN AND UNIT-TESTED, NOT RUN ON THE ENGINE. No server was started and 8095 and the GPU were
not touched. The dry run used a stub engine. The demand gate keys are live in the spec writer (committed on this branch in
row_specs.py, section "Demand gate" of donor_pool_notes.md), and the trainer trains them. The cheap curriculum and the
question cap are in (see "Question cap and the cheap curriculum"). A probe run is written, not run (see "Probe run").

Code: `tools/qdh/train/` (new files only). Tests: `tools/qdh/train/test_trainer.py` (73 tests).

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

The arithmetic is `tools/qdh/train/budget.py`; the command is `trainer.py estimate` (no engine).

    trainer.py estimate --question-cap-s 180 --train-k 6 --tokens 5000     (K=6, 180 s cap, median 5,000 tokens)

gives (8 hours, lam_pairs 2, tok/s 110, server start 180 s = PLACEHOLDER, not measured):

| options | question s | session s | trials per 8 h | generations |
|---|---|---|---|---|
| K=6, cap 180, median 5,000 tokens (cheap) | 45.5 | 453 | 37 | 9 |
| K=6, cap 180, median 7,000 tokens | 63.6 | 562 | 30 | 7 |
| K=6, cap 180, median 8,000 tokens | 72.7 | 616 | 27 | 6 |
| K=6, cap 180, median 20,000 tokens (over the cap) | 180 | 1,260 | 12 | 3 |
| K=8, cap 600, median 27,000 tokens (hard, the old plan) | 245.5 | 2,144 | 7 | 1 |

Rules in the arithmetic: a session = start + K questions, each min(cap, tokens / 110 tok/s). A night starts with two
host-alone sessions (TRAIN and validation block 0). Every trial is one session (the spec is read at the start, see
below). One check per generation costs 2.5 sessions on average (2 for the first, 3 later).

TARGET 30 TRIALS PER NIGHT: met when the median host-alone thinking per training question is at or below about 7,100
tokens (K=6, cap 180 s, start 180 s). The cheap band (3K-10K tokens) sits on both sides of that line, so the probe
(below) decides it. Without the cheap sizes (the hard panel-size questions) a night buys 7-9 trials at most.

THE START TIME IS NOT MEASURED. Each session pays one server start; the 180 s is a placeholder. At a start of 360 s the
30-trial threshold drops to about 3,800 tokens; at 90 s it rises to about 8,750. Measure the start before the run
(`trial_arm.sh` writes start_<tag>.txt per session).

Reuse of one server start across trials: NOT possible. `src/core/verify.cpp` reads `STRATA_QDH_ROW` once, in
`Verifier::run` (`std::getenv` at the window path's first use). A changed gate or pool spec needs a new start. So every
trial keeps its own start. The baseline is shared by every trial (one TRAIN host-alone run and one removal reference per
run), which is the sharing the engine allows.

## Question cap and the cheap curriculum

`--question-cap-s` (default 600, allowed 120-600). The cap is the per-question limit of TRAIN and VALIDATION; TEST always
runs at 600 s (the panel's protocol). The REWARD FORMULA does not change with the cap. What changes is which questions
are unfinished: with a cap of 180 s a question the host needs more than 180 s for is -0.5 (unfinished). The cap is
therefore only usable when the host alone finishes the training questions well inside it: the training questions must be
the cheap level, and the trainer's calibration check (solve rate in [0.25, 0.75] under THAT cap) must pass.

`--level cheap|hard` (default: cheap when the cap is 180 s or less, else hard). The cheap sizes (problems.py, `make_item`
level=cheap): bigint_mul_add operands 10^5-10^7 and 10^2-10^4, base 3, exponent 6-10; digit_sum_pow and bit_count_pow
exponents 20-60 and 15-45; modpow exponent 10^3-10^6 with a prime modulus 1000-9999; lcg_parity N 40-200; divisor_product
n 100-2000 with at least 12 divisors (TEST only uses the hard level). They are aimed at 3K-10K tokens. THEY ARE NOT
MEASURED. The measured lengths are for the hard panel sizes only (13K-48K tokens). The sizes are chosen by a probe:

    calibrate.py --probe-out DIR/probe.jsonl          (2 cheap items per family, written)
    ... run the probe through the host alone (one session, the 600 s cap) into DIR/probe_results/ ...
    calibrate.py --probe-results DIR/probe_results --probe-file DIR/probe.jsonl

It prints, per family, the median tokens of the finished right answers and "in band" / "too big: halve" / "too small:
double". The probe run is described in "Probe run (written, not run)". The probe itself has NOT been run.

## Per-question mix (family and size per question, 16 Dec)

A single size level cannot put all families in the 25-75% solve band at cap 180 s: the probe (probe_2026-12-16_0416,
read as capped at 180 s, see the caveat) solved bigint at every level, digit_sum at tiny and cheap, bit_count at tiny and
one cheap item, modpow at tiny and cheap, and lcg only at tiny and one cheap item. So TRAIN and VALIDATION take an
explicit mix: one (family, level) per training question, default for K = 6 (problems.DEFAULT_MIX_K6):

| # | family | level | probe solve rate within 180 s (2 items) |
|---|---|---|---|
| 1 | lcg_parity | tiny | 1.0 |
| 2 | bit_count_pow | cheap | 0.5 |
| 3 | digit_sum_pow | big | 0.5 |
| 4 | bit_count_pow | big | 0.0 |
| 5 | modpow | cheap | 1.0 |
| 6 | lcg_parity | cheap | 0.5 |

Expected host-alone solve rate at cap 180 s: about 0.58 (mean of the six rates). Two items per cell: very noisy. The
trainer's calibration check (band 0.25-0.75 on TRAIN) is the real gate.

`--train-mix "family:level,..."` overrides it (one entry per question; the length must equal --train-k). `--level X` gives
one level for all questions (the old behaviour). With neither, the default mix applies at K = 6 and cap <= 180 s; at cap
600 s there is no mix (hard level). TEST is unchanged: the panel's five hard items plus eight divisor items, 600 s cap.
VALIDATION blocks use the same mix with their own seeds.

Caveat on the probe: the streamed responses dropped the per-question socket, so walls reached 1,664 s under a 180 s cap;
the coordinator fixed unbounded_ask.py (donor-gate 11c2a7cc9, not touched here). The probe's token medians count answers
that ran past 180 s, so the "recommended level" printed by calibrate.py (cheap, median 2,548) overstates what fits in the
cap. Use the per-cell solve rates above, not that median.

## Start command for tonight (16 Dec)

The tree: /home/Projects/hotrod/Strata-donor-gate (build-cuda/strata and libstrata_kq.so exist there; the trial wrapper
passes the tree to start35 as Q4TREE, so the baseline and the pool arms both use this binary). Pool support in that build
was not verified here beyond its presence.

```
RUN=/mnt/nvme/strata-data/qdh/train/run_$(date +%F_%H%M)
LEDGER=/mnt/nvme/strata-data/qdh/train/ledger.jsonl
cd /home/Projects/hotrod/Strata-donor-gate
nohup /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/trainer.py run --runner gate --confirm-8095 \
  --tree /home/Projects/hotrod/Strata-donor-gate --run-dir $RUN --ledger $LEDGER \
  --question-cap-s 180 --train-k 6 --val-k 6 --lam-pairs 2 --time-budget-hours 8 --max-trials 40 \
  --baseline-repeats 1 --accept-z 1.0 > $RUN.out 2>&1 &
```

The default mix applies (K = 6, cap 180). It takes the 8095 lock for the whole run; start it only when the user says the GPU
is free. Do not wrap it in MemoryMax.

## Probe run (run 16 Dec: see the caveat in the mix section)

`/root/.claude/jobs/743230e4/tmp/run_probe.sh RUN_DIR [LEVELS]` (outside the repo: it is the job's script). It takes the
8095 lock, stops 8095, runs the 35B host ALONE on the probe items (no STRATA_QDH_ROW: the same `trial_arm.sh` machinery,
learned-folder copies and hashes, Unsloth exports unset in the EXIT trap), with the 180 s cap per question and the
thinking recorded, in ONE server start. It measures the start (`trials/probe_host/start_s.txt`, launch to READY, including
the config generation of start35: a few seconds more than the bare launch). Then it restores normal serving through
`trial_arm.sh end`, writes `probe_results/res_probe.json`, and prints `calibrate.py --probe-results` (advice per level
and family) and `trainer.py estimate` with the MEASURED start and the recommended level's median tokens.

Probe sets: `calibrate.py --probe-out` writes `outcome_sets/probe_all.jsonl`: tiny, cheap and big, 2 items per family
each (30 items; ids pr_<level>_<family>_<i>). LEVELS = `cheap` alone runs 10 items.

How the three sizes were picked (guesses, MEASURED by the probe, not known yet):
- tiny: exponents and operands about a third of cheap (e.g. 2^n for n in 8-25; 10^3-10^4 operands). Expected 1-3K tokens.
- cheap: the brief's band (3K-10K tokens; the sizes described above).
- big: exponents about twice cheap (e.g. 3^10-3^14, 10^4-10^5 operands, 10^6-10^9 modulus, N 200-600). Expected 8-15K
  tokens; within the 180 s cap (about 20K tokens) only if the estimate holds.
- hard: the panel's sizes (13K-48K tokens), not probed: too long for the 180 s cap.
The probe's advice picks the level in band (nearest the middle, 6,500); if none is in band it picks the nearest, and the
advice says "too big: halve" or "too small: double". The same night can therefore switch the level with `--level` without
another probe.

GPU time: each item runs to its end or the 180 s cap. Arm total = N x 180 s: 30 items at most 90 min, 10 items at most
30 min, plus one measured start and the restore. The expected time is well under the cap total for cheap sizes
(3K-10K tokens = 27-91 s at 110 tok/s).

## Demand gate keys (now trained)

The gate is the spec's `gate entropy on T off T2 ema A dwell W warm N` on every pool row (row_specs.gate_value, the
defaults on 2.5, off 1.5, ema 0.5, dwell 4, warm 8). The trainer's parameters (params.py):

| parameter | range | scale | note |
|---|---|---|---|
| gate_enabled | bool | - | off: no gate key (the rows are always on); default on |
| gate_on (T_on) | 0.5-6.0 nats | log | the entropy threshold to enter ON |
| gate_gap_frac f | 0.1-0.9 | linear | T_off = T_on - gap with gap = f * T_on, so 0 < T_off < T_on always (the notes' order) |
| gate_ema A | 0.05-1.0 | linear | EMA weight of the newest sample; the engine needs (0, 1] |
| gate_dwell W | 0-16 | integer | windows a state holds |
| gate_warm N | 0-32 | integer | windows OFF at the start |

The defaults reproduce the notes' values (T_off = 2.5 * (1 - 0.4) = 1.5). A spec that the engine would refuse (ema 0,
dwell below 0) is refused by the writer as InvalidSpec; a test checks it. The ES moves these like the others.

## What is NOT trained yet

1. The router adapter's own weights. The interface: a further block of `Param`s appended to `live_params()` (the unit
   vector grows, the ES does not change), and a writer `adapter_for(params) -> path` beside `spec_for`. `params.ROUTER_BLOCK`
   marks the place. Nothing is built.
2. Per-token weights, the host layer set beyond the five fitted pairs, and the stand-in rule (the donor-pool notes list
   them as not applied).
3. The gate's `margin` signal (not built in this tree: the parser refuses it).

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

## Start command for a real run (older; the tonight command is in the mix section)

Cheap options (the cheap sizes must be probed first; see "Question cap and the cheap curriculum"):

```
RUN=/mnt/nvme/strata-data/qdh/train/run_$(date +%F)
LEDGER=/mnt/nvme/strata-data/qdh/train/ledger.jsonl
cd /home/Projects/hotrod/Strata-donor-gate
nohup /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/trainer.py run --runner gate --confirm-8095 \
  --tree /home/Projects/hotrod/Strata-donor-pool --run-dir $RUN --ledger $LEDGER \
  --question-cap-s 180 --level cheap --train-k 6 --val-k 6 --lam-pairs 2 --max-trials 40 --time-budget-hours 8 \
  --baseline-repeats 1 --accept-z 1.0 > $RUN.out 2>&1 &
```

It is not wrapped in `systemd-run --scope -p MemoryMax=2G`: the server runs under the trainer's process tree and must not
be capped. Do not start it without the user's go: it takes the 8095 GPU for hours. The `--tree` build is the one
`queue_hard5_unbounded.sh` uses (not built in this worktree). The estimate for these options is 37 trials per night at a
5,000-token median, with the placeholder start time; the 30-trial target holds only if the probed median is at or below
the threshold `trainer.py estimate` prints.

Hard-size options (no probe, the cap of 600 s): `--question-cap-s 600 --train-k 6`: about 9 trials per night. Not the plan.

## Tests and dry run

- Unit tests (66, `test_trainer.py`, run under the scope with the venv): reward cases (right, shorter, longer, clipped,
  wrong, short wrong, unfinished, timeout, void, no reference, the answer rule), removal, parents, the ES, the toy optimum
  (noise-free max error 0.013 after 60 generations; with noise 0.01, 0.015), the generators (hard and cheap; answers
  recomputed independently), the splits, calibration on the existing files, the probe advice and reader, the spec writer
  (round trip through the reference reader, the gate in every row with the notes' defaults, gate off, T_off below T_on
  for gaps 0.1-0.9, refused ema and dwell, logfloat mapping, pending names refused as unknown), the budget arithmetic
  (37 trials at 5,000 tokens; the 30-trial threshold; a hard night of few trials), the question caps (120-600 accepted,
  100 refused; TEST at 600 s, TRAIN at the cap), the gate session's command line (questions at the cap, arm total),
  the ledger, the whole loop on a toy runner (records, fresh blocks, resume, stop file, budget, calibration refusal, void
  retry), the fake streaming engine end to end, the CLI refusals.
- Dry run 2 (stub engine, scratch ledger `/root/.claude/jobs/743230e4/tmp/outcome_dryrun2/`, `--question-cap-s 180
  --train-k 6 --val-k 6 --lam-pairs 2`): 4 generations of 4 trials (16 trials: 11 kept, 5 removed), one check (accepted),
  TEST once. Every spec carries the gate line (checked in `run/specs/`). The stub's quality curve is invented: plumbing only.
- Run the tests under the scope, with the venv (numpy is needed by `row_specs.py`):
  `systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 nice -n 15 env CUDA_VISIBLE_DEVICES="" /home/Projects/hotrod/Strata/.venv/bin/python -I tools/qdh/train/test_trainer.py`

