# `--batch` on the DeepSeek engine: every refused feature, made to work per slot

Each feature below has: how it is wired without `--batch` (file:line), whether it acts there (is it called, is its switch
reachable, which log line proves it acted), the exact flags, the log line to grep in a live run, and any bug found.
Then the batch change, one commit each. Live runs are not done here (no GPU); the live tests are in the handover.

## 1. Penalties (`penalty_last_n`, `penalty_repeat`, `penalty_freq`, `penalty_present`)

* Without `--batch`: the server sends the keys (`serve/server.py` ~1212-1230). `parse_gen` reads them into `r.pen`
  (`src/dsv41/ds4_main.cpp` ~480). The request's history starts at its last prompt token (`history_start`, `ds4_penalty.hpp`
  54-63; `STRATA_PENALTY_PROMPT=1` the whole prompt), grows with every emitted token, and `pick()` (~1323) samples with
  `m.sample(..., pen_p, window)`. Drafts are off while penalties are on (`try_spec` ... `!pen_on`).
* Acts: yes. The switch is the request's key; it is reached on every step with `pen_on`.
* Flags: the server sends the keys from the client's `repetition_penalty` / `presence_penalty` / `frequency_penalty` /
  `penalty_last_n`. Engine env: `STRATA_PENALTY_PROMPT=1` (whole prompt in the window).
* Log to grep: `ds4 serve: penalties on this request: window N, repeat ..., history N tokens` (added in this commit; it was
  only printed with drafts on before). In batch: `ds4 batch: slot N keeps the request's penalties`.
* Bug found: none in the solo path. The solo path printed nothing when drafts were off, so a run could not prove that the
  penalties acted; the line above fixes the evidence.
* Batch (this commit): the refusal is removed. Each slot keeps its own `pen` and `pen_seq` (its request's history), and
  `pick_for` (`ds4_main.cpp`) samples its row with the same window the solo path uses, then appends the token. Per-slot
  state, not shared. The Qwen engine disables penalties in batch windows (`src/core/verify.cpp:7297`); this goes further
  deliberately, as requested.
