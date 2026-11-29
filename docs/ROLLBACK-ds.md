# DS4_ROLLBACK: the stand-in rollback on DeepSeek (opt-in, default off)

Port of the Qwen engine's `STRATA_ROLLBACK=1` (main, Strata-edge0 commit 6264cfc4b, "not yet run live" there either). When the stand-in
tuner brakes a request (flips seen: the stand-ins changed a token the exact re-check then corrected), the request is rewound to a restore
point taken before its first flip and decoded on with the tighter budget, so the client never receives text the stand-ins may have damaged.
Not built or run by the porter; the lead builds and tests.

Files: `src/dsv41/ds4_rollback.hpp` (new: ring, choice of point, hold-back, self-test), `src/dsv41/ds4_standin_tune.hpp` (flip positions, fast
brake, brake evidence), `src/dsv41/ds4_model.cu` / `ds4_model.hpp` (state copy, rewind, `rollback_*` API), `src/dsv41/ds4_main.cpp` (serve loop),
`tests/dsv41/ds4_rollback_selftest.cpp` + `CMakeLists.txt` (target `ds4_rollback_selftest`).

## Switch and defaults

| setting | default | meaning |
|---|---|---|
| `DS4_ROLLBACK=1` or `STRATA_ROLLBACK=1` | off | arm the rollback at serve start |
| `DS4_RB_SELFTEST=1` | off | the host-only self-test at start (`=2`: exit with its result) |

Off: no allocation, no hold-back (output goes out token by token as before), no extra check but one `if (rb_req)` per token and per round in the
serve loop, and `rb_armed` / `rb_on_` are false in the engine and the tuner (the tuner's `brake_check` takes the old path: the same two tests).
Nothing is read from or written to the learned files by this feature (`standin-tune.txt` etc. are untouched; no learned state is deleted).

Refused at arm time, with one stderr line, and the server then runs exactly as without the switch:
`ds4 serve: rollback: refused (<reason>); requests run as without it`. Reasons: the stand-in re-check or its tuner is off
(`STRATA_FRAGILE_RECHECK=0`, `STRATA_ROUTE_BUDGET_AUTO=0`: nothing brakes, so nothing to rewind), or the tuner's brake is off
(`STRATA_FRAGILE_BRAKE=0`). Per request: a conversation that holds pictures is not rewound (`ds4 serve: rollback: this conversation holds pictures: ...`).

## What a restore point holds

A decode token leaves this state (from `ds4_model.hpp` and the code); the column says how a rewind puts it back.

| state | in the point | rewind |
|---|---|---|
| window ring, every layer (`Layer::win`, 128 rows of FP8 + scales), the DSpark blocks' rings included (they are in `L`) | yes, host copy (`Check::win`) | copied back into every member of a tensor-parallel group |
| compressors' partial groups, every layer with a compressor (`c_kv`, `c_score`, `ratio x head_dim` floats each) | yes (`Check::comp`) | copied back |
| position `pos` | yes (`pos`) | set |
| token list `toks` and Engram history `ctoks` | no copy needed: append-only, the prefix up to the point is unchanged | `resize(pos)` |
| compressed KV and index keys of the KV source layers (`Src::ckv`, `Src::ik`) | no: positional, append-only | rows past the point are written again by the positions decoded after it (what `restore()` and `slot_load` rely on) |
| sampler | none in the engine: `(seed, counter)` give each draw | the serve loop keeps `counter` and the resume token in its own record per point |
| DSpark drafter | its window rings and partial groups are in the point; its confidence/draft buffers are rebuilt by each draft round | after a rewind the next round re-drafts from the restored state; drafts are verified, so only acceptance can differ |
| checkpoints `ck[0..3]` (prompt end etc.) | not touched by a point | those past the point are invalidated, as `restore()` does |
| verify scratch (`ring_bak`, `c_snap`), per-token stand-in records, logits | no: rewritten by the next window / step before use | - |
| learned state (router profile, look-ahead learner, stand-in pairs, tuner file, RAM store contents, expert caches) | no: not request state, and never rewound | stays as learned, including the tokens and flips of the rewound stretch (real evidence) |
| Engram / KV read caches, RAM store, prefetch | no: content caches keyed by position or expert | unaffected |

Not restorable, therefore refused (nothing risked): a state that holds pictures (`imgs` / `held` not empty): the point would not be the text's alone.
`rollback_point` also refuses (one line, the request runs on without that point) when `toks`/`ctoks` do not match `pos` or a device copy fails.

### Size (host RAM only, never VRAM)

One point = per layer `g.win x win_rb()` + (layers with a compressor) `2 x ratio x head_dim x 4` bytes. With head_dim 512 and a 128-row window (from the
DeepSeek-V4 config as the engine reads it; not re-measured here): the ring is 128 x 528 B = 66 KiB a layer, a ratio-4 compressor 16 KiB, a ratio-128
compressor 512 KiB. Over the 40 trunk layers (+ the DSpark blocks) that is about 2.6 MB of rings plus up to ~10 MB of partial groups, so **about 10 to 13 MB a point**
(the engine prints the exact figure in its start line, `check_bytes()`). The ring is the request's start plus the newest 5 points: **at most 6 points, about 60 to 80 MB**,
dropped at the next request's start. (Qwen's point is ~118 MB.) Cost of taking one: a device-to-host copy of that size and a stream sync every ~32 tokens (about 0.4 MB a token averaged).

## Flow

1. Serve start: `DS4_ROLLBACK=1` -> `rollback_arm` (checks above), the tuner records flip positions and adds the fast brake.
2. A request's decode start: `rollback_begin` clears the ring. The first loop pass takes the request's start point (tag 0); then one at the first
   boundary at or after every 32 emitted tokens (`rb::kStepTokens`), only where the serve loop's `got` queue is empty (the state then holds every token but `tok`,
   which is not fed yet), keeping the newest 5 (`rb::kRingSize`). Each point has a tag = tokens emitted before the token it resumes with; the serve loop keeps `(tag, tok, counter)` beside it.
3. Decode as before. Stand-ins and the re-check run only in single-token `step()`s (DSpark verify windows run exact); each re-check that flips records its state position.
4. The tuner brakes (its own evidence tests, or the **fast brake**: 3 flips (`kBrakeFlips`) in the last 64 positions (`kRecentTok`), while rollback is on). It halves `req_b`
   (below 0.01: 0) and keeps the brake's evidence: the first and last flip's position, the budget before and after.
5. After the round, `rollback_brake` reports it; the serve loop calls `rollback_rewind(first_flip_pos, released)`: the newest point with `pos <= first_flip_pos` whose output the
   client has not got (`tag >= released`), else the oldest such point, else none (then only the tighter budget applies: one stderr line). The window rings and partial groups are copied
   back, `pos`/`toks`/`ctoks` cut, later checkpoints and later points dropped, the tuner's pending flips cleared.
6. The loop sets `tok`, `counter`, `produced` to the point's, clears `got`, truncates the hold-back, and continues: the point's token is sent again and decoding resumes
   with the budget the tuner now holds (the engine writes it to the device at the next step). A request can rewind at most 16 times (`rb::kMaxRewinds`); each brake halves the
   budget, so the real number is a handful.

The tuner's "request" normally starts when a decode step does not follow the last one (`p0 != tune_last_pos`). With rollback armed it starts at the first decode step after the
server's `request_begin()` instead (`tune_req_open`), so a rewind, or a DSpark verify round between plain steps, does not begin a new request and hand the tighter budget back.

## The hold-back (latency cost)

Tokens are not written to the engine's output until they are 128 positions behind the newest one (`rb::kHoldTokens`; token i goes out when `i + 128 < emitted`), so rewound text
never reaches the client; the request's end (stop, length, cancel, STOP) flushes the rest, an ERR drops them. Cost: the client sees the answer 128 tokens late
(about 25 s at 5 tok/s), and an answer of up to 128 tokens arrives all at once at its end. STAT lines and the server's cancel/stop handling are unaffected
(a cancel flushes the held tokens first, so the state's tokens are what the client was sent). The server needs no change.

## Log lines (stderr)

- start, when on: `ds4 serve: rollback: ON (opt-in): a restore point every 32 tokens (the newest 5 and the request's start, X MB each, host RAM), 128 tokens held back; the tuner also brakes on 3 flips in 64 positions`
- one per rewind: `ds4 serve: rollback: rewound N tokens to position P (positions A -> P, flips at positions F..L), budget B0 -> B1` (N = tokens rewound = the restore point's age in tokens)
- no point left: `ds4 serve: rollback: no restore point is left unsent; the brake's budget B0 -> B1 applies from here`
- per request end: `ds4 serve: rollback: R rewinds, M tokens regenerated, hold-back 128`
- failures: `a restore point at token T failed (...)` (request runs on without it); a failed put-back ends the request with `ERR rollback: ...` and drops the conversation (as the NaN stop does).
- the tuner's own `stand-in brake` line (existing) is unchanged.

## Self-test (no GPU, no model)

`DS4_RB_SELFTEST=1 ./ds4 ...` (or `=2` to exit with the result), or the program `ds4_rollback_selftest`: the ring's bookkeeping (start + newest 5, due points), the
choice of point on synthetic flip positions (a flip at, after and before a point's position; points already sent; none left; after a rewind) and the hold-back (release lag, refused
rewind below the sent tokens, regenerated tokens replacing dropped ones). One line per check and `ds4: rollback selftest: PASS` or `FAIL`. (Run once with g++ on the porter's machine: PASS.)

## Forcing a brake on purpose (to see one rewind)

Defaults give a brake only after history (lifetime flip rate) and a measured noise floor, so for a quick look make flips frequent and rely on the fast brake (3 flips in 64 positions, needs
`req_b > 0`). Untested suggestions: `DS4_ROLLBACK=1 STRATA_ROUTE_BUDGET=4 STRATA_ROUTE_RESIDENT_RANKS=1 STRATA_FRAGILE_K0=50` (a high budget, stand-ins from rank 1, k pinned high so almost every token that
took a stand-in is re-checked), plain `GEN` with a long answer at temperature 0, DSpark off (`--dspark none`) so every token is a single `step()`. Look for `stand-in brake` then
`rollback: rewound`, check the client's text equals a rerun's regeneration of that stretch, and `rollback: R rewinds` at the end. With no flips none of this appears (that is the normal case).

## Not ported

`STRATA_ROUTE_LOW_OPEN` (main's "end under 32 tokens: redo with ranks < lo at the learned budget"): DeepSeek has no such switch (ranks below the floor are always exact), so there is nothing to redo.

## Risks

- Never run live (neither on main). Treat the first live run as a test: answers around a rewind should be read.
- Latency: the 128-token hold-back delays every answer on a rollback-armed server; short answers arrive at the end only.
- Fast brake side effect: while armed the tuner also brakes on 3 flips in 64 positions in every request, also for requests that are not rewound (pictures, no point left, 16-rewind cap): their budget tightens only.
- A rewind discards up to ~160 tokens of work (a step of 32 plus the 5-point spread), and the regenerated stretch decodes with the lower budget (slower where stand-ins would have helped).
- Sampled requests: the counter is restored, so the same random numbers are used; with a tighter budget the logits differ slightly and the token usually repeats. A rewind can therefore reproduce
  the same text; the gain is the exact K/V rows, not a different answer.
- The tuner's running test (arms, pairs) counts the discarded tokens in its arms, and the tuner's file and lifetime counts keep them (flips are real evidence); a rewound stretch is not subtracted.
- The point is taken at the loop's `got`-empty boundary only; after a long accepted-draft run the point can be a few tokens later than the 32-token step.
- Tensor-parallel groups: the copy reads the lead layer and writes every member, as `checkpoint()`/`restore()` do; not exercised with rollback on a group.
- `check_capture`/`check_apply` were factored out of `checkpoint()`/`restore()` (same copies, now also checking the return codes); their old callers ignore the result as before.
