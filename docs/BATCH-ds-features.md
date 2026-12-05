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

## 3. Skip rules: `STRATA_DS4_DISK_SKIP_W`, `STRATA_DS4_DISK_SKIP_FROM`, `STRATA_LOWRANK`, layer rule `DS4_LAYER_LIVE/_SHARE/_LEARN/_SUB`

* Without `--batch`: `disk_skip_w` is read once (`ds4_model.cu` ~2104). On decode windows the CPU lane leaves out a routed expert whose
  route-weight share is below the threshold (`sk_lay` / `sk_flat`, ~12961); the test is per pick of each row, with no state between
  tokens. `STRATA_LOWRANK=1` (~3427) opens the low-rank copies; the copies are applied at the CPU-lane combine per skipped expert
  (`lr.apply`, ~13097) and the skip counts are kept (`lr.note_skip`, ~12967). `lrule` (`ds4_layer_rule.hpp`) is the per-layer threshold
  rule, built when a layer rule is set (~5307-5334), and its `window_begin` runs per window (~12909).
* Acts: yes. Log lines: `ds4: low-rank copies: on (STRATA_LOWRANK=1)` (start); the skip counts in the `STAT` line
  (`skipped=` when `DISK_SKIP_W` is on, `ds4_main.cpp` ~1374); the layer rule's report (`lrule`, `DS4_LAYER_*`, start).
* Batch (this commit): these are per-token rules (the weight test is per row, the copies are facts about the experts, the layer
  rule's thresholds are shared on purpose and fed from every slot's windows). The refusal is removed. Accounting: the `skipped=`
  counter in each request's `STAT` line counts the slot's steps too, since they are the same engine counters.

## 4. Look-ahead learner: `STRATA_LA_LEARN` (default on)

* Without `--batch`: `la_init` (~4540) reads the switch (unset: on, a saved `hotrod-predictor.bin` is loaded). Per decode window
  (`la_win`, T == 1, async path) `la_stage` labels the token's routing and forwards its guesses for layers s+1, s+2, s+4
  (~6101); the training runs on a side stream after the window (`la::post_launch`, `ds4_lalearn.cu` ~666). The guesses and their
  scores all belong to one token: the guess for layer s+d is made from that token's layer-s activations and scored against that
  token's routing, so nothing carries from one token to the next.
* Acts: yes. Log lines: `ds4: look-ahead learner: ...` (start, off reasons) and, every 1024 windows, `ds4: look-ahead learner: the
  main stream found the batch pending in N of M windows` (`ds4_lalearn.cu` ~784).
* Flags: `STRATA_LA_LEARN=1` (on), `STRATA_LA_LEARN=0` (off), `STRATA_LA_EXACT_W` (the loss weight below the stand-in floor, default 4).
* Batch (this commit): one engine-wide learner, shared on purpose; it trains on the decode steps of both slots (each step is a
  token). Limit: a combined window (`STRATA_BATCH_COMBINED=1`) is T == n, not T == 1, so the learner does not train on combined
  windows (`la_win` false there). The refusal and the batch-off branch are removed.

## 5. Kept conversations: `STRATA_DS4_SLOT_KEEP=1` (the server sets it by default), `STRATA_DS4_SLOT_DIR`, `STRATA_DS4_SLOT_CAP/_MIN/_DAYS/_GB`

* Without `--batch`: `slot_keep` (`ds4_main.cpp` ~580) enables `slot_put` (set the model's conversation aside: `Model::slot_save`, which
  saves the selected state's `conv`, ~9223) and `slot_take` (take back the kept conversation this prompt continues: `slot_load`,
  ~9345). Both run in the request path (~1150-1200) and at the engine's end (~1731). Files: `<pack>/slots/slot-*.bin` + `.meta`.
* Acts: yes. Log lines: `ds4 slots: took back a N-token conversation from RAM|the folder (...)` (`note`, ~802); `ds4 slots: <folder>:
  N conversation(s) kept from earlier runs (...)` (start, ~862); `ds4 slots: setting the conversation aside failed (...)` (failure only).
* Bug found: at the engine's end only the *selected* state's conversation was set aside. In batch the selected state at exit can be a
  slot, so the main state's conversation was not saved. Fixed in this commit: every idle state is selected and set aside, with its own
  pictures list (`held` for the running state, `held_of[s]` for the others). Without `--batch` the loop is the old single call.
* Batch (this commit): the gate `!batched` is removed. A kept conversation is a state's own: `slot_save` / `slot_load` act on the
  selected state, and the set-aside / take run in the request path on the state the prompt is read into (the main state or the
  admission's slot, which is idle). Per state, not shared between slots; the folder is shared as before (file names are unique).
* Bug found (live run: a question answered in a slot beside another request, then the same messages plus the answer plus a new question
  sent alone, reused 0 tokens). The solo request's take looked only at the kept store, and a slot's conversation never enters that store,
  so the main state read the whole history again. Fix (`batch_take`, `src/dsv41/ds4_main.cpp`, before `batch_window`): a solo request
  first takes the idle slot whose state the prompt continues (the same `slotmeta::pick` the store uses), copies it into the main state
  (`slot_save` of the slot with `again`, then `slot_load`), and the slot keeps its conversation, as Qwen's `copy_from_slot` does. The
  log line that shows it: `ds4 batch: slot N's conversation (T tokens) goes on in the model: S tokens shared (whole|part); the slot keeps it`.
  Not run live.

## 6. Ring and lend: `DS4_RING=n`, `DS4_LEND` (default on with the ring), `DS4_LEND_RING`

* Without `--batch`: `ring_setup` (`ds4_model.cu` ~11600) starts the expert ring (a copy thread that fills device slots with experts
  the router picks); `lend_check` (~12440) decides whether the chunk-buffer arena also lends its slots to decode. Every prompt
  pass brackets the lend: `lend_reclaim()` before a chunked pass, `lend_request()` after it (`Model::feed` / `feed_mark`, ~17436-17470).
* Acts: yes when the switches are on. Log lines: `ds4: ring: N slots, not M (...)` (start, ~11643), `ds4: ring: off (...)` (reasons),
  `ds4: DS4_LEND: the chunked pass's buffers in one X GB arena ...` (~6378), `ds4: DS4_LEND_RING: the ring takes the chunk arena too`.
* Batch: the ring and the arena are engine resources (the same weights whoever asks). Their transitions happen inside `feed`, the
  boundary of a prompt piece; decode windows run between pieces (stage 4) or between requests, the state the solo path reaches too.
  Refusal removed. No per-slot state.

## 7. KV refresh: `DS4_KV_REFRESH=1`, `DS4_KV_REFRESH_IDLE_MS`, `DS4_KV_REFRESH_MAX_WAIT_S`

* Without `--batch`: after a request's answer, while the server is idle, the answer's tokens are read again exactly
  (`ds4_main.cpp` ~1635-1730). Acts: yes. Log lines: `ds4 kv-refresh: N answer tokens read again exactly in S s (...)` and
  `ds4 kv-refresh: after it the state holds N tokens ...`; a request that arrives first gives `ds4 kv-refresh: a request arrived ...`.
* Bug found (batch): the refresh ran on whichever state was selected at the request's end, and the wait for idle input ran while
  slots were decoding. Fixed in this commit: the refresh is the request's own state (`m.select_slot(req_state)`) and runs only when no
  slot decodes (`slots_decoding`); otherwise it is skipped, and the next turn reads the answer as it does after a stop.
* Batch: refusal removed. Without `--batch` the condition is always false for `batched`, so the path is unchanged.

## 8. Adaptive pick: `DS4_PICK=adaptive` (`DS4_PICK_MIN=N` for the flow threshold)

* Without `--batch`: `pick_path` (~15474) chooses the flow or windows for each prompt from a measured model (`pm`: copy, dma, disk,
  cpu rates; `path_done` learns the rates from each prompt's time, ~15554). Log: `ds4: prompt path: the chunked pass from N tokens`
  at start; with `--verbose`, `ds4: a prompt of N tokens through the flow|windows: predicted ...`.
* Item 6 (this commit): without `--verbose` the adaptive pick prints one start line, `ds4: DS4_PICK=adaptive: the prompt path is picked
  from predicted times (speeds measured at load | speeds not measured: the flow for every prompt)`, once per process, and one line per
  prompt the path is picked for, `ds4: adaptive pick: a prompt of N tokens through the flow|windows: predicted ... s, ...`. A prompt
  read in several feed calls (the chunked pieces) gives one line per call, not one per request. A prompt past the prediction's range
  (2048 tokens) or with no speed measures prints `ds4: adaptive pick: a prompt of N tokens through the flow (...)`. Not run live.
* Acts: yes when set. Its timings are per prompt call (`feed`), and decode windows run between calls (stage 4), so a slot's steps are
  not in a prompt's time.
* Batch: refusal removed. The path model is one engine-wide learner fed by every prompt (shared on purpose). Its choices can differ
  between runs (its reason for being refused before: it reads timings), which is the feature's own behaviour, not a batch change.

## 9. Rollback: `DS4_ROLLBACK=1` (or `STRATA_ROLLBACK=1`), opt-in, `docs/ROLLBACK-ds.md`

* Without `--batch`: `rollback_arm` at serve start (`ds4_main.cpp` ~538-552; needs the stand-ins' re-check and tuner). A request
  takes restore points every `kStepTokens` (32) at `rollback_due` / `rollback_point` (~1330-1345), holds its output `kHoldTokens`
  (128) behind (`HoldBack`), and on a brake (`rollback_brake`, the tuner's flip record, ~1365) rewinds to the restore point before the
  first flip (`rollback_rewind`) and re-emits from it. Logs: `ds4 serve: rollback: ON (opt-in): a restore point every 32 tokens ...` (start);
  `ds4 serve: rollback: rewound N tokens to position P ...` (a brake); `RB R N tag n` on the wire; `ds4 serve: rollback: N rewinds, M
  tokens regenerated, hold-back 128` (request end).
* Acts: yes when armed, with the stand-ins on. The brake is the tuner's, set by the flip re-check of a decode step.
* Bug found: the brake is engine-wide (`tune.take_brake`, `ds4_model.cu` `rollback_brake`). With two slots a flip in one slot's step would
  be taken by the next control-line request and rewind that request to another conversation's position. Fixed in this commit: each slot's
  step takes its brake right after the step (`brake` in `batch_window`), and rewinds that slot (`slot_rewind`) or, when it cannot rewind
  (pictures), discards it. The restore points are per state (`conv.rb_ring`), so a slot's points are its own.
* Batch: each slot keeps its request's restore points, rewinds, regenerated count and hold-back (`BSlot::rb`, `hold`, `rbaux`), moved from
  the admission request at BADM; the admission token goes out with the request's hold-back and the slot's hold starts with it as sent
  (`HoldBack::sent_before`). Logs: `ds4 batch: slot N: rollback: rewound N tokens to position P` and the same `RB R` line.
  Limit: while rollback is on, the combined window is not used (a brake is taken per slot step, not per row).
  Tuner: the request boundary of the tuner is per state, but `tune_req_open` (the rollback-armed boundary) is one flag for both slots
  (shared on purpose: one tuner for the engine's brake).

## 10. DSpark drafter: `--dspark on|auto` (default on), `--dspark-block N`, `--dspark-conf F`, `--dspark-depth N`, request keys `spec`, `dspark_conf`, `dspark_cum`

* Without `--batch`: the drafter's blocks (`mtp.*`) load at start (`ds4_model.cu` ~3604-3626); `round()` (`ds4_main.cpp`) drafts from
  the state (`m.draft`), verifies the drafts on the state's rows (`m.verify`) and keeps the accepted prefix; with no drafts it is one
  plain step (`m.step` + `m.sample`). Drafts are off while penalties are on. Logs: `maya ds4 serve: drafts A of O kept` (per request,
  ~1480); the `dspark` start line; `dspark N` per-position report.
* Batch (this commit): the drafter loads as without `--batch` (the forcing lines are removed). Each slot's turn with `sl.spec` is a round
  on its own state (`spec_turn`): its drafter's rings and caches are per state (the drafter's layers are trunk-like layers in `L`, swapped
  with the state), its drafts are verified on its own rows, and its tokens go out in order (held back under rollback). The round's
  counter and `cool` rule are the solo loop's. Logs: `ds4 batch: slot N: drafts A of O kept` (at the slot's end).
* Bug found (live run with `--batch 2` and the drafter loaded: no `drafts` line ever): `cool` was set by a round without drafts and never
  cleared, because the plain-step branch of `batch_window` did not reset it (the solo loop does: `cool = try_spec && off == 0`). A slot
  whose first round offered no draft never drafted again, and the `drafts` line (printed only when a draft was offered) never came.
  Fixed: a plain step clears `cool` (`src/dsv41/ds4_main.cpp`, `batch_window`). The stale "spec=1: no drafter runs in batch" message
  is removed. Not run live: whether a round offers drafts at all on a slot's state (the drafter's context after a batch prompt read) is
  unverified; the first live check is the `drafts` line at a slot's end.
* Combined window with the drafter (`STRATA_BATCH_COMBINED=1`, `--dspark` on): no longer refused. `Model::step_rows` takes the drafter's
  taps per row (`tap` of the input of each drafter target layer, rows 0..n-1 = states[0..n-1], into `h_taps`) and seeds each row's
  drafter state after the head's sync (`select_slot(states[i])`, then `seed_drafter(p0[i], 1, i)`), so a row stepped in a shared window
  leaves its state's drafter as a solo step would (`forward` seeds every step). Not run live. Limit: a slot whose request drafts (`spec`,
  the default) is never put in a combined window (`batch_window` takes the turn-taking path for it, and its round is its own), so the
  combined window runs only when neither slot drafts; the seed keeps the drafter current when a slot leaves it. A shared window that
  drafts for both rows is not built. The log line `ds4: --batch 2: the combined window is on` is unchanged.
* Memory: the drafter's caches are allocated per state (`_other` entries of its layers, all `L`); with two slots the drafter's memory
  doubles. The start reports the VRAM it needs (`batch_mem_hint` on a failed allocation).
