# DeepSeek calibration: the prompt reader count

DeepSeek-V4.1-Flash has one setting that depends on the PC more than on the model: `DS4_READERS`, the number of
threads that read the experts a prompt streams from the drive. The engine's default is the PC's hardware threads,
kept within 8 to 32. This calibration measures that setting on your PC and writes a different value into the run
config only when it is faster by more than the measurement noise.

It is opt-in. Nothing runs it by default, and the setup's `--calibrate` does not reach DeepSeek.

## Run it

```sh
python3 tools/calibrate.py --engine dsv41 /path/to/strata-ds41v.json
python3 tools/calibrate.py --engine dsv41 /path/to/strata-ds41v.json --readers 8,16   # choose the candidates
```

Stop the DeepSeek server first. The calibration starts its own engine, and it refuses to run while one is up:

- a server listens on the config's `port`, or
- a DeepSeek engine (`strata-dsv41 --serve`) is already running.

It also refuses when the PC's prompt chunk is not settled yet (a row with `settled = 1` in `prefill-chunk.txt`
of the pack). The engine settles the chunk on real prompts first. The calibration does not touch it.

Each refusal prints one line, starts no engine and changes nothing.

## What is measured

| Leg | What it does |
|---|---|
| A (default) | The config as it is: `DS4_READERS` unset (or the value the config already has). |
| B (candidate) | The same config with `DS4_READERS` set to the candidate. |

Candidates are the nearest values of 8, 16 and 32 below and above the default. On a 12-thread PC the default is
12, so the candidates are 8 and 16. Each candidate runs as **A B B A**: four engine starts, two per arm.

Every leg is a fresh engine start. `DS4_READERS` is read when the engine starts, so there is no other way.
Each leg runs the same fixed prompts at temperature 0:

- a warm-up prompt (not measured),
- two long prompts (2048 and 4096 tokens, cut from `docs/DEEPSEEK41.md`),
- two short questions,
- a probe prompt with the same text in every leg.

The measured prompts start with a header that is unique to the leg, so no prompt is ever read from a cache of
another leg. The calibration also gives each leg its own session folder, so nothing carries over.

Two figures come from the engine's own lines (parsed by their fixed prefix and by the words around the numbers,
never by a pattern on the answer):

- **Read speed**: the GB/s of the `ds4 prompt stream` lines, for the two long prompts.
- **Decode speed**: the tok/s in `generated in ... ms (T tok/s)` of the `maya ds4 serve:` line.

The probe's token ids are compared across all legs, so a reader count that changes an answer is caught.

## How a value wins

A candidate is kept only when all of these hold:

1. The read speed is higher than the default's by more than the **noise**. The noise is the largest spread of
   the two repeated arms, `(max - min) / mean`, and it is at least **3%** (`MIN_GAIN`).
2. Both candidate legs are faster than the mean of the default's legs.
3. The probe answers are identical in every leg, and no measured prompt was read from a cache.
4. The decode speed has not fallen below the default by more than its own noise (or 3%).

If no candidate wins, the default stays, the config is not written, and the output says so.

If a candidate wins, the best one is written as `env.DS4_READERS` in the config. A backup named
`<config>.bak-before-ds-cal-<time>` is kept beside it, and the measurement is recorded under
`tuned.ds4_readers`. No other key of the config changes.

## What is not touched

- The prompt chunk (`prefill-chunk.txt`): it must already be settled. The calibration refuses otherwise.
- The RAM floor (`ram-reserve.json`) and the VRAM reserve.
- Every setting that can change an answer: stand-ins, the skip, the mask, the learners.

The pack's small files (the learned state and the small data beside it) are snapshotted before the first leg.
After every leg, the engine has stopped (it saves what it learned on `QUIT`) and the files are put back: a changed
file is restored, a missing one is restored, and a file the leg created is moved into the work folder (moved, not
deleted). The work folder is `.ds-cal-<time>` beside the config. It is removed at the end of a successful run and
kept if a restore fails.

The engine's environment for these legs adds two settings: `STRATA_KEEP_LEFTOVERS=1` (the engine start does not end
other engines of this executable), and `STRATA_DS4_SLOT_DIR` set to a fresh folder per leg (none of your saved
sessions is read or written). The config's other `env` values apply as they are.

## Cost

Eight engine starts on a 12-thread PC (two candidates, four legs each). Each start loads the model (minutes) and
then runs about five prompts. The whole run takes a long while; the PC is busy meanwhile. Nothing is measured yet
on the hardware this was written for: the first real run is the lead's.

## Files

- `tools/calibrate_ds.py`: the measurement, the choice, the refusals, the restore, the config write.
- `tools/calibrate.py`: `--engine dsv41` dispatches to it. A DeepSeek config on the default path is refused with
  a pointer to it.
- `tools/test_calibrate_ds.py`: the parsers, the choice on synthetic numbers, the refusals (with a loopback
  listener), the restore, the config write, the dispatch. Run: `python3 -I tools/test_calibrate_ds.py`.

## Limits

- The noise is estimated from two legs per arm. It is a rough figure, so `MIN_GAIN` is the real floor.
- If the drive is not the bottleneck on this PC, the candidates will tie and the default stays.
- If the expert streaming is off (no `ds4 prompt stream` line), there is nothing to measure, and the default stays.
- The setup's own `--calibrate` still does not calibrate DeepSeek. This calibration is run by hand.
