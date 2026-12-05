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

## 2. Stand-in learners: `DS4_STANDIN_LEARN` (`=observe`), `DS4_STANDIN_BALANCE`, `DS4_SUBFIT`, `DS4_SWAP_SECOND_PASS`, `DS4_MASK=learn`, `DS4_MASK_RESIDENT`

* Without `--batch`: the switches are read at start (`learn_init` ~13559, `bal_init` ~13971, `subfit_init` ~13852, `mask_init` ~4640,
  `swap2_on` ~2060). They need the stand-ins (`STRATA_STANDIN=1`) and the flip re-check (`fr_on`). The learners train in
  `Impl::step` (~14145-14290): `lrn_ok = learn_on && !req_loose`, `mlr`, `tu`; `learn_pass` is set around the forward. `bal_round`
  runs between tokens every `kBalRound`. `DS4_SWAP_SECOND_PASS` is **on by default** (`env_f(..., 1.0f)`), it swaps replaced picks
  after the demand swaps (~11511).
* Acts: yes, reachable. Log lines to grep: `ds4: stand-ins: learn on` (start); per request `ds4: request: stand-in learn: N pairs
  ready (own), ..., K samples this request` (`learn_print`, ~14131); `ds4: stand-ins: balance on` / `ds4: request: balance: N pairs
  measured` (`bal_print`); `ds4: request: mask learn: p ...` (~5267); `ds4: request: mask: p=... F ... E ...` (~2519);
  `ds4: second-pass swaps: N replaced picks counted` (~11513); `ds4: subfit: ...` (start, off reasons).
* Flags: `STRATA_STANDIN=1 DS4_STANDIN_LEARN=1 [DS4_STANDIN_BALANCE=1] [DS4_SUBFIT=1] [DS4_MASK=learn] [DS4_MASK_RESIDENT=1]`.
* Bug found (fixed in this commit, batch-only in effect): the tuner's request boundary was `p0 != tune_last_pos`, one value for the
  engine. With two slots that position differs at every step, so every token began a new tuner request. It is now kept per state
  (`tune_last_pos_s[state_now]`, `ds4_model.cu` ~1693, 9196, 14256, 14291). Without `--batch` the state is always `kMain`, so the
  index is the same single value as before.
* Batch (this commit): the learners are one engine-wide learner trained on the decode steps of both slots: shared on purpose (the
  stand-in pairs and the mask are facts about the expert weights and the router, not about a conversation); a slot's own request
  steps (`req_loose` with its own `standin_floor`/`standin_mult`) are excluded from training, as in the solo path. The per-request
  lines print at each request's end. The refusal and the forced `DS4_MASK=0` at the batch start are removed.
