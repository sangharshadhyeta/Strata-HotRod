# S14 on the DeepSeek branch: stand-in strictness per request

Source: the Qwen engine (`main`, `/home/Projects/Strata-edge0`), commits `d4ca428ff` (engine: request keys
`seg` / `segids` / `floors`, per-request floors, a segment tracker) and `6e8596f26` (server: `strata_standin_floors`
in a request). Row S14 of `docs/PORT-CANDIDATES-28NOV.md`.

## What main does

A request carries `strata_standin_floors: [thinking, prose, code]` (three whole numbers 0 to 10). The server turns it
into the engine keys `seg=` (the segment the answer starts in), `segids=` (the token ids of `<think>`, `</think>`, the
code fence) and `floors=`; the engine sets its floors for this request (`route_cfg_request`) and moves the segment when
those ids are committed. Without the field nothing changes. Measured on Qwen (T25/T26): ranks 6-9 / 4-9 / 2-9 read as
correct answers at +50-150% speed; code and reasoning stay sound only down to rank 2; ranks 0-9 give non-answers (T27).

## What is ported here, and what is not

| | main (Qwen) | here (DeepSeek) |
|---|---|---|
| Request field | `strata_standin_floors` (3 floors per task) | `strata_standin`: `{"floor": 0..9, "budget_mult": 0..8}` |
| Engine keys | `seg= segids= floors=` | `standin_floor=N standin_mult=F` |
| Per part (thinking / prose / code) | yes, by token ids | **not ported**: the per-part version gave no gain on main and was removed; the request is one setting. No token is looked at. |
| Ceilings | none | `STRATA_REQ_STANDIN_MIN_FLOOR`, `STRATA_REQ_STANDIN_MAX_MULT` (default: no loosening) |
| Learners | trained as usual | **not trained** by a request of its own strictness |

The DeepSeek stand-in has two knobs the kernel reads from the device block `Standin` (`ds4_kernels.cuh`): `floor`
(ranks below `floor - 1` stay exact; rank `floor - 1` may move within `edge` logits; from rank `floor` on a pick moves
when router weight x logit gap <= `budget`) and `budget` (the tuner's live value). A request can set the first
directly and scale the second.

## The request

Chat or completion request body (any endpoint that passes request fields into sampling, as `strata_checkpoint` does):

```json
{"model": "...", "messages": [...],
 "strata_standin": {"floor": 1, "budget_mult": 2.0}}
```

- `floor`: whole number 0 to 9. Lower = looser (more ranks may take a stand-in). 9 = no stand-in at all (exact).
  The engine's own floor is `STRATA_ROUTE_RESIDENT_RANKS` (default 3). 0 lets even the top pick move by the budget rule.
- `budget_mult`: number 0 to 8, a factor on the budget (default 1). 0 = no budget swaps (only the edge rank).
- Either field alone is fine; the other stays the engine's.
- Anything else in the object, a wrong type (`true`, a string, 1.5 for the floor, NaN or infinity) is dropped by the
  server with a `[strata]` line; a number outside the range is clamped with a `[strata]` line. The server config
  (`sampling` block) has no key for it on purpose: a default for every request would not be "default behaviour".
- The engine never reads strictness from the prompt, the thinking, fences or tokens. Only this field.

Engine protocol line (what the server writes): `GEN <max_new> ... standin_floor=1 standin_mult=2.0 <ids>`. The engine
parses whole numbers and finite reals only (`atoi` would read `abc` as 0, the loosest floor); anything else is ignored
with a stderr line.

## Ceilings (the engine enforces them)

| Env var | Meaning | Default |
|---|---|---|
| `STRATA_REQ_STANDIN_MIN_FLOOR` | the lowest floor a request may ask for (0..9) | the engine's own floor, so **no loosening** |
| `STRATA_REQ_STANDIN_MAX_MULT` | the largest budget factor a request may ask for (capped at 8) | 1, so **no loosening** |

With the defaults a request can only be stricter than the engine (a higher floor, a factor below 1); a request that asks
for a looser setting is clamped back and the engine says so. To allow what main measured, start the engine with for
example `STRATA_REQ_STANDIN_MIN_FLOOR=1 STRATA_REQ_STANDIN_MAX_MULT=2`. A ceiling that does not parse is ignored (the safe
default). The ceilings are read at each request, so they are an operator's setting, never a request's.

## How it is applied and restored

`src/dsv41/ds4_standin_req.hpp` (host only, pure): `parse_int`, `parse_real`, `limits_from[_env]`, `resolve` (the clamp
and the notes), `Session` (`begin` saves the engine's block once and returns the request's floor and budget x factor;
`end` returns the saved block), `describe`, `selftest`.

- `ds4_main.cpp` `parse_gen`: the two keys into `Req.standin_floor` / `Req.standin_mult` (-1 = absent). In `serve()` a
  `StandinReqGuard` is created right after `m.request_begin()`: its constructor calls `Model::request_standin_begin`, its
  destructor `request_standin_end`, so the engine's own setting comes back on every way out of the iteration (finish,
  error, `continue`, cancel). The engine reads one command at a time, so two requests never share the state.
- `ds4_model.cu` `Impl::request_standin_begin`: no key = return at once (the default path is untouched). Stand-ins off =
  say "ignored". Otherwise resolve against the ceilings; a result equal to the engine's own is not applied. Else it
  writes `Standin.floor` and `Standin.budget` (device block, synchronous `cudaMemcpy`), notes the cumulative `offered` /
  `taken` counters, sets `req_loose`, and mirrors the budget in `tune_b` so the tuner's next write is seen as a change.
  `request_standin_end` writes the saved floor and budget back and resets `tune_b`.
- What does not change for the request: the prompt chunks' `STRATA_PREFILL_STANDIN` rule, and the host copies
  `standin_floor` / `standin_budget` used by the read-ahead and tail reads. Decode tokens (and one-token windows of the
  prompt) read the device block, so they follow the request. A floor stricter than the engine's can therefore find a few
  tail experts not read ahead (a slower token, not a wrong one).
- The flip re-check stays on and unchanged: it runs when a token took stand-ins and the gap is a close call, so a looser
  request is re-checked against its own (larger) risk.
- `serve/server.py`: `standin_request` (module level; the range check and the notes), `StrataEngine.sampling_keys` (the
  two keys and one `[strata]` line per request that asks), `Service._run` (`done["strata_standin"]`), the OpenAI stream's
  last chunk and `openai_collect` (the response carries `"strata_standin": {...}` only when the request asked).

## What is visible

- Server stdout, once per request that asks: `[strata] this request asks for its own stand-in strictness: {...}`; plus a
  line for each field that was dropped or clamped.
- Response (only when the request asked): top-level `strata_standin`, the values the server sent (after its range check).
  What the engine really ran with, after its ceilings, is in the engine's stderr (below); the response does not carry it.
- Engine stderr, per request:
  - `ds4: request: stand-in strictness: floor F (engine default D), budget xM (default 1); ceilings: floor >= A, budget x <= B; the budget's tuner, the pair learner, the substitute fit and the mask learner do not train on this request`
  - `ds4: request: stand-in strictness clamped: ...` when a value was moved by a ceiling.
  - `ds4: request: stand-in strictness: the engine's own setting (floor D, budget x1)` when the ask equals the default
    after clamping (nothing applied).
  - at the request's end `ds4: request: stand-ins at this request's strictness (floor F, budget xM; rank: taken / offered, this request only): ...`
    (the older `ds4: request: stand-ins (rank: taken / offered)` line stays cumulative).
  - `ds4: request: stand-in strictness: the engine's own setting is back (floor D, budget B)`.

## What a loosened request does not train

While `req_loose` is set (the whole request, prompt and decode):

- the budget tuner: `begin_request`, `budget_for_next_token`, `end_token`, `note_skipped`, explore cuts, control
  re-checks, `learn_request` (so no speed or flip sample, no paired-test pair, no class statistic, no control ring entry);
- the pair learner (`learn_prepare`, `learn_pass`, the route's pair table and record, the substitute fit's sample);
- the mask learner (`ml_end`, `ml_sample`, `ml_recheck`, the control flag).

Excluded rather than kept separate: a second set of statistics would need its own budget search, and the point of the
request is a setting the operator chose, not one the engine should learn. Not excluded (counters and records only):
the cumulative stand-in counters, the re-check study counters (`fr_*`), the low-rank skip counts (they depend on the
weight skip, not on the floor), and the expert profile (it learns which experts the answer used, as for any request).

## Self-test (no GPU, no model)

`DS4_STANDIN_REQ_SELFTEST=1 ds4 ...` prints one line per check and `ds4 STANDIN-REQ-SELFTEST: PASS (0 failed)` or `FAIL`,
then goes on; `=2` ends the process with the result as the exit code. The same run is the program
`ds4_standin_req_selftest` (`tests/dsv41/ds4_standin_req_selftest.cpp`, CMake target of the same name). Checks: whole-number
and finite-real parsing (text, empty, trailing junk, NaN, infinity refused); default ceilings allow no loosening; unreadable
ceiling text ignored; factor ceiling capped at 8; no field = default and inactive; within the ceiling = as asked; beyond
= clamped with a note; default ceilings bring a loosening request back to the default; stricter than the default
allowed; floor above 9 clamped; a field equal to the default changes nothing; NaN factor dropped; apply / restore on a
block returns the original exactly and a second begin does not compound the factor.

Server: `cd serve && python3 -m unittest test_server.SamplingKeys` (new test `test_standin_strictness_keys`).

## Risks

- It trades exactness. Looser = more picks replaced by a resident expert that is close in score. On Qwen, code and
  reasoning were sound only down to rank 2 and rank 0 gave non-answers; DeepSeek's ranks, k and quantization differ, so
  those figures do not carry over. The DeepSeek stray-token issue (`project_ds_stray_tokens_nov29`) is a 1-bit-quant effect
  that stand-ins can add to.
- The conversation's KV rows written by a loosened answer stay in the cache and are read by the next turn of the same
  conversation (the next request itself runs at the default). The same holds for default stand-ins; `DS4_KV_REFRESH` is the
  existing remedy.
- A stricter floor than the engine's can be slower (tail experts not read ahead); the speed claims are for looser only.
- The device block is written between requests, not between tokens. A command that arrives while a token is in flight
  cannot happen: the engine reads one command at a time.
- Nothing is verified on a GPU here: this port was written without building or running the engine.

## What a test should look for

1. Build, run `DS4_STANDIN_REQ_SELFTEST=2` (PASS), `ds4_standin_req_selftest`, the server test above.
2. Engine started without the ceilings: send `strata_standin: {"floor": 1, "budget_mult": 2}`; stderr must show the
   `clamped` line and `the engine's own setting`, and the answer must equal a request without the field (same seed,
   temperature 0). Then start with `STRATA_REQ_STANDIN_MIN_FLOOR=1 STRATA_REQ_STANDIN_MAX_MULT=2` and repeat: the
   strictness line, the `this request's strictness` counter line (more taken / offered on low ranks), and the
   `engine's own setting is back` line.
3. The next request without the field: the cumulative counters grow as before; `standin-tune.txt` unchanged by the loosened
   request (compare the file's `tokens` / pair counts before and after, or the `the budget's search` line); the
   `stand-in learn` samples line shows no samples from it. The budget (`tune.stats()` in the request line) must be the
   value from before.
4. No field on any request: no new line on stderr at all, and the speed equals the previous build's.
5. Alternated arms on a fixed prompt set (the same prompts and seed, temperature 0, one request per prompt per arm, arms
   alternated A B B A so drift and the prompt cache do not favour one; use distinct prompts or `STRATA_DS4_REUSE=0` so
   the prompt cache is not reused between arms; the profile-learning off switch for the legs if the engine has one): arm A no field, arm B
   `floor 1, budget_mult 2` (ceilings set), arm C `floor 0, budget_mult 4`. Speed = the number after ` generated in `
   on the engine's decode line (not the prompt-read speed); also tokens per second from `usage` / `timings`. Answer
   difference: read each pair side by side (no scoring by text matching); note first differing token, correctness,
   degeneration (loops, stray tokens) separately from degradation (wrong answers). Report both, per prompt kind
   (prose, code, reasoning).
