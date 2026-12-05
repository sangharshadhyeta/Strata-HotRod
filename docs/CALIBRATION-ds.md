# DeepSeek calibration: the map and the port

This file has two parts. The first is the map: every calibration step in the Qwen engine, where it is in the code,
and whether DeepSeek has it, can have it, or should not have it. The second part (from "What runs now") says what
the DeepSeek calibration does. A step marked "to build" in the map is not in the code yet; the section is updated as
each step lands.

File references are relative to the repository root. The Qwen code named here is the Qwen engine tree on the
`edge0` branch. Its `tools/calibrate.py` is the burst version. The copy in this DeepSeek tree is an older
one-setting-at-a-time sweep (row 17).

## The map

"DS has it" says what the DeepSeek tree has now.

| # | Qwen step | Qwen file:line | DS has it? | Applies to DS? | Reason / plan |
|---|---|---|---|---|---|
| 1 | Runs by default at install; asks first; `--no-calibrate` skips it | `setup.py:7333-7340` (default run), `setup.py:6242-6246` (flags) | No. The DS install never tunes: `install_dsv41` (`setup.py:8378`) writes the config at `setup.py:8631` and returns or starts | Yes | Build: a default-on DS step in `install_dsv41`, with the same ask and skip. |
| 2 | By hand: `--calibrate`, with `--model` / `--family` targets | `setup.py:6345-6368`, `setup.py:4881` (targets) | Partly. `calibrate_config` (`setup.py:6891`) calls `tools/calibrate.py` `run()` (`:224`) for any config, DeepSeek too, which has no DeepSeek guard | Yes | Build: route a DeepSeek config to `calibrate_ds`. This is a bug fix, not only a port. |
| 3 | The measurement: one engine start in burst mode, real answers until the tuner says it settled | `tools/calibrate.py:261-351`, `:273-275` (`STRATA_ONLINE_TUNE=burst`) | No online tuner. `include/strata/core/online_tuner.hpp` is not in the DS tree | Partly | DS has live learners instead: the stand-in budget tuner (`src/dsv41/ds4_standin_tune.hpp`) and the look-ahead learner. A burst mode for them is engine C++ and needs a live test. Not built (see "Not built"). |
| 4 | The learners train on this PC, nothing downloaded: `STRATA_LA_LEARN=1` in the run | `tools/calibrate.py:197-198`, `:274-275`; `setup.py:2392` (config env); `setup.py:2454-2466` (no download) | The engine has the look-ahead learner on by default (`src/dsv41/ds4_model.cu:4557-4561`). No calibration step trains it | Yes | Build: a training phase before the measurement, learner on, real answers, learned file kept. |
| 5 | The tuner's saved state is deleted at the start, so the calibration learns "afresh" | `tools/calibrate.py:266-272` (`state.unlink()`) | n/a | No | Not ported on purpose: it deletes learned state. The DS training phase copies the learned files first and keeps them (step 4). |
| 6 | QUIT, then wait: the engine writes what it learned | `tools/calibrate.py:369-383` (`close`) | Yes: `close` is used by `tools/calibrate_ds.py:383`; the engine saves the look-ahead file at its end (`src/dsv41/ds4_model.cu:2603-2606`) | Yes | Exists. |
| 7 | Prompt chunks of a layer split (`--prefill-pipe`) | `tools/calibrate.py:100-136`, `:53-54`; `src/prefill/prefill.cpp:2309` | No. The DS engine ignores `--layer-split` (`src/dsv41/ds4_main.cpp:2479`) and has no `--prefill-pipe` | No | The DS prompt chunk is learned by the engine itself, in `<pack>/prefill-chunk.txt` (`src/dsv41/ds4_model.cu:5593`). Nothing to measure here. |
| 8 | The shared expert on its own stream (`STRATA_SH_STREAM`, AMD only) | `tools/calibrate.py:46`, `:325-348` | No. `src/dsv41` does not read `STRATA_SH_STREAM` | No | A HIP switch the DS engine does not have. |
| 9 | The adaptive expert tier: `--adapt-every`, `--adapt-swaps`, `--adapt-decay` | `tools/calibrate.py:47`, `:386-397` | No. `src/dsv41/ds4_main.cpp` has none of the three | No | DS follows its own ring and stand-in budget. The flags do not exist in DS. |
| 10 | `--pcie-frac`, `--spec-min-p`, `--pool-workers`, `--aux-cpus` | `tools/calibrate.py:386-397`; `serve/server.py:1311-1320` (per-request keys) | No. None of these is in `src/dsv41/ds4_main.cpp` (0 hits). The server accepts the keys, but the DS engine has nothing to set | No | DS has its own `DS4_*` knobs with their own defaults. Not measured here. |
| 11 | Settings written into the config: args (`apply`) and env (`apply_env`), old choices removed | `tools/calibrate.py:386-407` | Partly. `DS4_READERS` goes into `env`, with a backup and a record (`tools/calibrate_ds.py:277-289`) | Yes | Exists for the reader count. Removing an old value must not remove one the person set by hand (step 5). |
| 12 | Results keyed on the machine and the model: GPU, VRAM, CPU, RAM, model, context, images | `setup.py:5009-5023` (`hardware_key`), `setup.py:5052` (record), `setup.py:5066-5078` (reuse) | The key exists (`hardware_key`, `setup.py:6873`, shared). The DS run writes no record to the settings file, only `cfg["tuned"]` | Yes | Build: save the reader count under the key in the settings file, and reuse it at install. |
| 13 | A changed setting starts a new search: no saved record for the new key, so it runs again | `setup.py:7316-7322` (saved values applied), `setup.py:5025-5063` | No | Yes | Build: same key, reuse; new key, search again. |
| 14 | Hand-set values win | `tools/calibrate.py:386-397` (`DEFAULTS`); `tools/calibrate_ds.py:426-427` (the config's value is the base) | Partly. The config's value is read as the base, but it is still measured against | Yes | Build: a `DS4_READERS` the person set (not the calibration's own record) is not measured. The env var is the flag by hand. |
| 15 | The web page shows calibration | `serve/` has no calibration text; only `serve/server.py:1311` (a comment) | Same: nothing | n/a | Nothing to port. The console lines and the engine log are what show a step acted (see "What runs now"). |
| 16 | Refusals before any engine starts: a server on the port, an engine already running, a chunk not settled | none in `tools/calibrate.py`; DS: `tools/calibrate_ds.py:178-225` | Yes (DS only) | Yes | Exists. The training phase is what settles the chunk, so the chunk refusal is checked after it. |
| 17 | The old sweep: one setting at a time, a restart per value | `tools/calibrate.py:224` (`run`) in this tree; the Qwen docstring (`tools/calibrate.py:11-13`) says it took 80-90 min and its picks lost together | Yes, in this tree (the old version) | No | Not used for DeepSeek. The DS path no longer calls `run()` (step 2). |
| 18 | A failed engine start in a later step is a losing candidate, not a failed run | `tools/calibrate.py:355-366` (`restart`) | Partly: a failed leg is a losing candidate (`tools/calibrate_ds.py:452-458`) | Yes | Exists for the reader legs. A failed training start is logged and the run goes on without training (step 4). |
| 19 | The learned files are put back after each measured leg; a file the leg made is moved aside | DS only: `tools/calibrate_ds.py:245-273` | Yes | Yes | Exists. Fix (step 6): the moved-aside files are kept. The run currently deletes them with `rmtree` (`tools/calibrate_ds.py:485`). |
| 20 | Caps for the burst: 25 min, 120 rounds, a 3000-token long prompt | `tools/calibrate.py:235-237` | No | Yes | Build as the training phase's caps (step 4). |

## What runs now

The steps are added one at a time. A step counts as built only when its code and its tests are in this tree. Nothing
runs live in this work: the first real run is the owner's, on the PC.

### Reader count (opt-in until step 2; default-on after)

`tools/calibrate_ds.py`. It measures `DS4_READERS`, the threads that read the expert bytes from the drive. The
candidates are the grid values next to the default (`READER_GRID` 8, 16, 32). Each candidate runs as A B B A, four
engine starts. A value is kept only when it beats the default by more than the noise and by `MIN_GAIN` (3%), and the
probe answers are the same in every leg. The value is written as `env.DS4_READERS`, with a backup beside the config
and a record under `tuned.ds4_readers`.

Console lines: `DeepSeek read calibration: DS4_READERS <base> ...`, `leg N: ...`, `read <x> GB/s, decode <y> tok/s`,
`DS4_READERS <c> vs the default <base>: wins (...)` or `kept (...)`, `Written: DS4_READERS <c> in <config>`, or
`Kept the default: ...`.

### Training phase (to build, step 4)

Before the reader legs, one engine start with `STRATA_LA_LEARN=1` runs real answers: one long and two short prompts,
256 tokens each. It stops when the prompt chunk is settled (`<pack>/prefill-chunk.txt`, the settled flag) and at least
`TRAIN_MIN_ROUNDS` rounds have run, or at `TRAIN_MAX_SECONDS` or `TRAIN_MAX_ROUNDS`. Then QUIT: the engine saves the
look-ahead learner (`<pack>/hotrod-predictor.bin`) and the stand-in tuner (`<pack>/standin-tune.txt`). The learned
files the training may change are copied first into `<pack>/learned-before-calibration-<time>/`, and that copy is
kept.

### Saved per PC and model (to build, steps 3 and 4)

The result is saved in the settings file under `hardware_key` (GPU, VRAM, CPU, RAM, model, context, images), as the
setup does for Qwen. An install or re-install with the same key reuses it and runs no leg. A different key runs the
search again. The training phase also runs once per key.

### Hand-set values (to build, step 5)

A `DS4_READERS` the person set in the config's `env` is kept, and the calibration does not measure it. A value the
calibration wrote is recognised by its record (`tuned.ds4_readers.value`).

### Flags

- `setup --no-calibrate`: the install does not tune. The default tunes; the console asks first, and `--yes` answers yes.
- `tools/calibrate.py --engine dsv41 <config> [--readers 8,16]`: the reader count, by hand.
- `DS4_READERS` in the config's `env`: a value by hand, which wins over the calibration.

## Not built, and why

- **A burst mode for the stand-in tuner (row 3).** It is the DeepSeek counterpart of the Qwen online tuner. It needs
  the tuner to report "settled" and a burst schedule, which is engine C++, and its effect can only be checked live.
  It is the next step after this port.
- **Prefill pipe, the shared-expert stream, the adaptive tier, the PCIe share, the draft floor, the pool workers
  (rows 7 to 10).** The DS engine has none of these switches. Adding them would be new engine features.
- **The feature step (Qwen's `STRATA_SH_STREAM`, row 8).** It is an AMD switch. No DeepSeek feature with a per-PC
  result is open for measurement; the ring and lend results are decided by the fit rule.

## Tests

- `python3 -I tools/test_calibrate_ds.py`: the parsers, the choice on synthetic numbers, the refusals, the restore,
  the config write, the dispatch. CPU only.
- `python3 -I tools/test_calibrate.py`: the Qwen calibration. In this tree it has 2 errors that were there before this
  work.
