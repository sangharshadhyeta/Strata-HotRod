# `--batch` stage 4 on the DeepSeek engine: prompts beside decoding, BYIELD

Status: built, compiled; not run. Opt-in: `STRATA_BATCH_DECODE_SHARE=1` (default off: a read holds the slots up whole, as in stage 2).

## What it does

* **Decode beside a read** (`src/dsv41/ds4_main.cpp`, the prompt loop, after each piece): when a read of a request runs and slots are
  decoding, one `batch_window()` runs between the pieces, then the request's own state is selected again (`m.select_slot(req_state)`).
  A piece is one `feed` call, which ends with the device idle (`forward` and `forward_chunks` both synchronise the head device), so
  the decode window never sees a half-finished piece. `progress` and `cancel` run only in `forward_chunks`, which the decode step does
  not call, so the read's `PP` lines are not affected.
* **BYIELD**: the server sends `BYIELD <slot>` while a shorter request waits for a read into `<slot>` (`serve/server.py` ~2160, ~2282).
  The engine takes that line out of the input queue (`Lines::take_yield`, the other lines stay queued), stops the read at the piece
  boundary and prints `YIELDED <slot> <tokens read>`, then the request's `DONE` (`cancel`) and `BADM <slot> 0`. The read's part stays
  in the slot's state (not restored). The server re-admits the rest; the next `BGEN` reuses that prefix through the state's own tokens.
  Refused for a read with pictures or with a held picture list (the held list would no longer describe the state).
* The read's chunk learner (`chunk_learn_pass`) times each `feed` call alone, so a decode window between calls is not in its figures.

## Not done (stated)

* **Admission copy** (Qwen's `copy_to_slot` / `copy_from_slot`, `generate.cpp` ~12915-13010): not needed here. The request reads into its
  slot's own state from the start; the solo-to-slot move still reads the prompt again (the stage-2 trap).
* **Lent arena with more than one slot** (`DS4_LEND`, `DS4_RING`): still refused by `refused_env`. A ring or lend slot is a per-read
  buffer; the decode window and the read would both need it. Qwen's rules: `generate.cpp` ~8999-9400, 11221. Not verified here.
* **BYIELD on a picture read**: ignored (the line is skipped, as before).

## Live tests (on the card, `--batch 2`, `STRATA_BATCH_DECODE_SHARE=1`)

1. Two requests: one long prompt (a few thousand tokens) into slot 0, while slot 1 decodes a short answer. Slot 1's answer must equal
   its solo answer; the long prompt's answer must equal its solo answer (greedy, `--no-expert-cache`).
2. The same with a `BYIELD 0` sent by the server while the long read runs: the read stops with `YIELDED 0 n`, the short request runs, and
   the long request then completes with the same answer as its solo run.
3. Without the flag: identical output to the stage-2 build.
