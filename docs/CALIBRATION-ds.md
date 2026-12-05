# DeepSeek calibration: the map and the port

This file has two parts. The first is the map: every calibration step in the Qwen engine, where it is in the code,
and whether DeepSeek has it, can have it, or should not have it. The second part, "What runs now", says what the
DeepSeek calibration does, step by step, with the console and log lines that show each step acted.

File references are relative to the repository root. The Qwen code named here is the Qwen engine tree on the `edge0`
branch. Its `tools/calibrate.py` is the burst version. The copy of `tools/calibrate.py` in this DeepSeek tree is an
older one-setting-at-a-time sweep (row 17).

## The map

"DS now" says what the DeepSeek tree has after this port. "built" means the code and its CPU-only tests are here; no
run has been done live.

| # | Qwen step | Qwen file:line | DS before | DS now | Applies to DS? | Reason / plan |
|---|---|---|---|---|---|---|
| 1 | Tunes by default after an install; asks first; `--no-calibrate` skips | `setup.py:7333-7340`, `setup.py:6242-6246` | No: the install never tuned | built: `install_dsv41` runs it (`setup.py:8662-8682`); `--no-calibrate` at `setup.py:9085` | Yes | Same ask and `--yes` rule. The launcher's installs use `--no-start`, so the tuning also runs under `--no-start` (the tuning stops its own engine first). HIP skips it, as on Qwen. |
| 2 | By hand: `--calibrate`, with `--model` / `--family` | `setup.py:6345-6368`, `setup.py:4881` | Broken: `calibrate_config` ran the Qwen sweep on a DeepSeek config (`tools/calibrate.py:224`, no guard) | built: `calibrate_config` routes DeepSeek (`setup.py:6916-6923`); the sweep raises for a DeepSeek config (`tools/calibrate.py:227-232`) | Yes | A bug fix as much as a port: the sweep's flags do not exist in the DeepSeek engine. |
| 3 | One engine start in burst mode; real answers until the tuner says it settled | `tools/calibrate.py:261-351`, `:273-275` | none | not built | Partly | DS has live learners instead: the stand-in budget tuner (`src/dsv41/ds4_standin_tune.hpp`) and the look-ahead learner. A burst mode needs engine C++ and a live test (see "Not built"). |
| 4 | The learners train on this PC, nothing downloaded: `STRATA_LA_LEARN=1` | `tools/calibrate.py:197-198`, `:274-275`; `setup.py:2392`; `setup.py:2454-2466` | The look-ahead learner is on by default (`src/dsv41/ds4_model.cu:4557-4561`); nothing trains it | built: a training phase before the measurement (`tools/calibrate_ds.py:522`, `train_learners`) | Yes | Real answers until the prompt chunk settles, the learned files kept (see "What runs now"). |
| 5 | The tuner's saved state is deleted at the start | `tools/calibrate.py:266-272` (`state.unlink()`) | n/a | not ported on purpose | No | It deletes learned state. DS copies the learned files first and keeps them (row 4). |
| 6 | QUIT, then wait: the engine writes what it learned | `tools/calibrate.py:369-383` (`close`) | `close` used by the reader legs; the engine saves the look-ahead file at its end (`src/dsv41/ds4_model.cu:2603-2606`) | same | Yes | Exists. |
| 7 | Prompt chunks of a layer split (`--prefill-pipe`) | `tools/calibrate.py:100-136`; `src/prefill/prefill.cpp:2309` | none | not built | No | The DS engine ignores `--layer-split` (`src/dsv41/ds4_main.cpp:2479`). Its prompt chunk is learned by the engine itself (`<pack>/prefill-chunk.txt`, `src/dsv41/ds4_model.cu:5593`). |
| 8 | Feature step: an opt-in switch measured on and off, kept only if it beats off by 3% (`STRATA_SH_STREAM`, HIP only) | `tools/calibrate.py:46`, `:325-348` | none | built for DS's own switch `DS4_IO_CPUS=free`: `tools/calibrate_ds.py` `run()` (the drive-CPU switch block) and `ab_legs` | Yes (the rule), not the switch | `STRATA_SH_STREAM` is an HIP switch the DS engine does not have. The DS counterpart, `DS4_IO_CPUS=free` (`src/dsv41/ds4_model.cu:8936`), was pending a measurement in `docs/FILE-READ-ds.md` (recommendation 4). |
| 9 | The adaptive expert tier: `--adapt-every/-swaps/-decay` | `tools/calibrate.py:47`, `:386-397` | none | not built | No | `src/dsv41/ds4_main.cpp` has none of the three flags. |
| 10 | `--pcie-frac`, `--spec-min-p`, `--pool-workers`, `--aux-cpus` | `tools/calibrate.py:386-397`; `serve/server.py:1311-1320` | none | not built | No | None of these is an argument of `src/dsv41/ds4_main.cpp` (0 hits). The server keys are accepted; the engine has nothing to set. |
| 11 | Settings written into the config: args (`apply`) and env (`apply_env`); old choices removed | `tools/calibrate.py:386-407` | `DS4_READERS` in env, with a backup and a record | built: `write_tuned` (`tools/calibrate_ds.py:366`) writes both env values and their records | Yes | Old values are not removed: a value the person set is kept (row 14). |
| 12 | Results keyed on the PC and the model: GPU, VRAM, CPU, RAM, model, context, images | `setup.py:5009-5023` (`hardware_key`), `:5052` (record), `:5066-5078` (reuse) | the key existed (`setup.py:6873`), the DS run saved only `cfg["tuned"]` | built: the record goes to the settings file under the key (`setup.py:6891-6913`) | Yes | Same key as Qwen. |
| 13 | A changed setting starts a new search | `setup.py:7316-7322`, `:5025-5063` | none | built: `plan` (`tools/calibrate_ds.py:269`) reuses a saved result for the key, else measures; a new key has no saved result | Yes | Context and images are part of the key, so a context change is searched again. |
| 14 | Hand-set values win | `tools/calibrate.py:386-397` (`DEFAULTS`) | the config's value was the base, and was measured | built: `hand_set` (`tools/calibrate_ds.py:287`); a value set by hand is not measured | Yes | The flag by hand is the env value. |
| 15 | The web page shows calibration | `serve/` has no calibration text (`serve/server.py:1311` is a comment) | nothing | nothing | n/a | Nothing to port. The console and the engine log show each step (see "Log lines"). |
| 16 | Refusals before any engine starts: a server on the port, an engine already running, a chunk not settled | none in `tools/calibrate.py` | built (`tools/calibrate_ds.py:252`, `refusal`) | same | Yes | The chunk is checked after the training, since the training is what settles it. |
| 17 | The old sweep: one setting at a time, a restart each | `tools/calibrate.py:224` (`run`, this tree); its docstring `tools/calibrate.py:11-13` says it took 80-90 min and its picks lost together | the old version is here | unchanged, refused for DeepSeek | No | DeepSeek never reaches it (row 2). |
| 18 | A failed start in a later step is a losing candidate, not a failed run | `tools/calibrate.py:355-366` (`restart`) | a failed leg is a losing arm (`tools/calibrate_ds.py` `ab_legs`) | same; a failed training start is logged and the run goes on | Yes | Exists for the legs; built for the training start. |
| 19 | Learned files put back after each leg; a file the leg made is moved aside | DS only | built (`restore_learned`, `tools/calibrate_ds.py:334`) | fixed: `keep_or_clean` (`tools/calibrate_ds.py:356`) keeps moved-aside files; the work folder was deleted with them before | Yes | Data-loss fix. |
| 20 | Caps for the burst: 25 min, 120 rounds, a 3000-token long prompt | `tools/calibrate.py:235-237` | none | built: `TRAIN_MAX_SECONDS` 25 min, `TRAIN_MAX_ROUNDS` 40, `TRAIN_LONG` 4096 (`tools/calibrate_ds.py:503-507`) | Yes | Fewer rounds than Qwen's 120: a DeepSeek round is a long answer. |
| 21 | Engine's own load-time speed measurement (not a setting) | none | `calibrate_paths()` at load (`src/dsv41/ds4_model.cu:4533`, the function near `:1300`) | not changed | n/a | The engine measures path speeds at load and scales its predictions by them. Not a tuning step. |

## What runs now

Setup runs this after an install, unless `--no-calibrate` or HIP (the Qwen rule). The launcher's installs run it too
(they use `--no-start`; the tuning stops its own engine before the install returns). A run goes in this order.

1. **Refusals (nothing starts).** A server on the config's port, or a DeepSeek engine already running, refuses. The
   console line says so; the config does not change. A config is a DeepSeek one by its `arch` (setup writes
   `deepseek41`); with no arch, by its pack's `ds4.txt`. Qwen's configs also carry `--pack`, so `--pack` alone is not it.
2. **Training of the learners** (`train_learners`, `tools/calibrate_ds.py:522`). The pack's small learned files are
   copied to `<pack>/learned-before-calibration-<time>/` first; the copy is kept. One engine start with
   `STRATA_LA_LEARN=1` answers real prompts (one long prompt of 4096 tokens and two short questions, 256 tokens each)
   until the prompt chunk is settled and at least 2 rounds ran; it stops earlier at 40 rounds or 25 minutes. Then QUIT:
   the engine saves the look-ahead learner (`<pack>/hotrod-predictor.bin`) and the stand-in tuner
   (`<pack>/standin-tune.txt`). The learned files are not put back: this is the training.
3. **Chunk check.** The prompt chunk (`<pack>/prefill-chunk.txt`) must be settled now. If not, the run refuses (the
   engine settles it on real prompts; the calibration does not touch it).
4. **Reader count** (`DS4_READERS`, `run` with `ab_legs`). Candidates are the grid values next to the default
   (`READER_GRID` 8, 16, 32). Each runs as A B B A, one engine start per leg, and is kept only when it beats the default
   by more than the noise and `MIN_GAIN` (3%), with the same probe answers in every leg. The learned files are put back
   after every leg.
5. **Drive-CPU switch** (`DS4_IO_CPUS=free`, `ab_legs` with `stop_if_no_move`). The arms are off and free, both at the
   reader count that won (or the config's). Kept only by the same rule. If the engine's placement line says the first
   free leg moved no read thread (no CPU left beside the lane), the comparison ends there: it can only tie.
6. **Write.** A value that won is written into the config's `env` with a backup beside the config
   (`<config>.bak-before-ds-cal-<time>`), and its record goes under `tuned` (`ds4_readers`, `ds4_io_cpus`). Nothing else
   in the config changes. Setup also keeps the result in the settings file under the PC-and-model key.

### Reuse, the key, and hand-set values

- The key is setup's `hardware_key` (GPU, VRAM, CPU, RAM, model, context, images). An install with a saved result for
  its key applies the saved env values and measures nothing (`plan` returns "reuse"). A new key has no saved result and
  is measured again. `--calibrate` by hand always measures.
- A `DS4_READERS` or `DS4_IO_CPUS` the person set in the config's `env` is kept and not measured. A value the
  calibration wrote is recognised by its record (same value under `tuned`). Removing the value from `env` measures
  again.

### Flags

- `setup --no-calibrate`: the install does not tune. The default tunes; the console asks first; `--yes` answers yes.
- `tools/calibrate.py --engine dsv41 <config> [--readers 8,16] [--no-train] [--no-readers] [--no-io-cpus]`: each part by
  hand.
- `DS4_READERS` / `DS4_IO_CPUS` in the config's `env`: a value by hand, which wins over the calibration.

### Log lines that show each step acted

Console (the calibration's own lines):

- `DeepSeek learners: training on this PC. The pack's N small files are copied to learned-before-calibration-<time> first and kept.`
- `  learning round N: the prompt chunk is settled` (or `not settled yet`)
- `DeepSeek learners trained: R rounds, stop: <why>; saved: <files>`
- `DeepSeek read calibration: DS4_READERS <base> ...`, then `  leg N: ...` and `read <x> GB/s, decode <y> tok/s, read threads moved: <n>`
- `DS4_READERS <c> vs the default <base>: wins (...)` or `kept (...)`
- `DeepSeek drive-CPU switch: DS4_IO_CPUS=free against off ...`; `DS4_IO_CPUS free vs off: wins (...)` or `kept (...)`
- `Written: DS4_READERS=<c>, DS4_IO_CPUS=free in <config> (backup ...)`, or `Kept the defaults: ...`
- `DeepSeek reader count: DS4_READERS <v> is set in the config's env by hand ...` (a hand setting)
- `... the setup says: the DeepSeek tuning for this PC is used (<date>)` (setup, on reuse)

Engine log (the leg's `engine.log`, written by the engine itself):

- `ds4: look-ahead learner: on (...)` / `off (...)` at each start; `ds4: look-ahead learner: layer N d=... chose r=...` at the
  learner's report.
- `ds4: DS4_IO_CPUS=free: N of M read threads (...) on CPUs ..., off the lane's K` (the switch moved N threads), or
  `ds4: DS4_IO_CPUS=free: no CPU is left beside the lane's (K): ...` (it moved none).
- `ds4 prompt stream, ...` (the read GB/s of each long prompt) and `maya ds4 serve: prompt ... generated in ... (tok/s)`.

## Cost

With the defaults on a 12-thread PC: the training is one engine start (20 to 25 minutes at most); the reader count
is 2 candidates x 4 legs = 8 starts; the drive-CPU switch is 4 starts, or 2 when no CPU is free. That is up to 13
engine starts, each loading the model (minutes). Nothing is measured yet on the hardware this was written for: the
first real run is the owner's.

## Not built, and why

- **Prefill pipe, the adaptive tier, the PCIe share, the draft floor, the pool workers, the aux CPUs (rows 7, 9, 10).**
  The DS engine has none of these switches. Adding them would be new engine features.
- **Qwen's switch `STRATA_SH_STREAM` (row 8).** It is an HIP switch; DS has no such switch. Its rule is used for
  `DS4_IO_CPUS` instead.
- **Built after the first port (5 Dec):** the stand-in tuner's burst and settled rule (`STRATA_STANDIN_BURST=1`,
  `STRATA_STANDIN_SETTLE`; `src/dsv41/ds4_standin_tune.hpp`, commit b567047bc). The engine build passes; its host test
  `tests/dsv41/standin_tune_test.cpp` is not built in this configuration and has not been run. The desktop app's
  measure for a DeepSeek profile (`strata_control/calibration.py`, commit 92b6c6252): it measures without writing, and
  review and apply write the env values. The launcher's `--no-calibrate` (commit e79cd7ff9): the install skips the
  tuning, and a DeepSeek install says how long the tuning can take before it starts.
- **The Qwen install's own tuning is not changed.** In this tree it is offered only to an interactive install, not with
  `--yes` or `--no-start` (`setup.py:10338-10339`), so the launcher (which uses `--no-start`) does not tune Qwen. Noted
  for the owner; this port leaves Qwen as it is.

## Live tests to run (not run here)

1. Install DeepSeek with setup on a PC with no saved result. Expect the training lines, then the reader lines and the
   drive-CPU lines, then `Written: ...` or `Kept the defaults`. Check `learned-before-calibration-<time>/` exists in the
   pack and `hotrod-predictor.bin` changed.
2. Run the install again with the same context. Expect `the DeepSeek tuning for this PC is used` and no engine start.
3. Change the context. Expect a new search (the key changed).
4. Set `DS4_READERS` in the config's env by hand. Expect `is set in the config's env by hand` and no reader leg.
5. Check a leg log for the `ds4: DS4_IO_CPUS=free:` line, and that a leg ran with it only in the free arm.
6. Force a moved-aside file (an engine that writes a new learned file in a leg) and check it is kept under the work
   folder `.ds-cal-<time>` and not deleted.
7. Training: expect `ds4: stand-ins: tuner settled after N budget tests in a row kept the base` in the training engine
   log, then `learning round N: ... the stand-in tuner is settled` on the console. If it never settles, the training
   runs to its cap (25 minutes or 40 rounds) and says so.
8. Desktop app: measure a DeepSeek profile. The config must be unchanged after measure; review shows `after_env` with the
   measured values and `after_args` equal to the config's args; apply writes them.
9. Launcher: `strata launch --family deepseek41 --model ... --no-calibrate` skips the tuning; without it, the install prints
   the tuning notice before setup starts.

## Tests

- `python3 -I tools/test_calibrate_ds.py` (53 tests, CPU only): the parsers (reader and placement lines), the choice
  on synthetic numbers, the refusals, the training loop with a fake engine (settle, round cap, time cap, a failed start,
  an engine that ends mid-run, the backup kept), the hand-set rule, the reuse plan, the keep-or-clean rule, the
  routing of DeepSeek configs away from the sweep, and the drive-CPU arm's early stop.
- `python3 -I tools/test_setup_choices.py` (setup imports and the parser).
- `python3 -I tools/test_calibrate.py`: the Qwen calibration. In this tree it has 2 errors that were there before this
  work; they are not caused by it.
- Server tests (CPU only): `python3 -B -m unittest serve.test_server serve.test_parallel serve.test_admit_order serve.test_web_i18n`
  gives 400 tests with 3 errors (AnswerBeforeTheBody, VisionCacheEviction), the same as before this work.
