# S15 on the DeepSeek branch: smaller server items

Source: the Qwen engine (`main`, `/home/Projects/Strata-edge0`), commits listed in
`docs/PORT-CANDIDATES-28NOV.md`, section 1 (S15). All server-side Python in `serve/`.

Each commit, what it does on main, and what happened here.

## c7900d7b9: the API monitor appends streamed text as pieces

**Ported.** `serve/server.py`: `Service._join_record` (new), `Service.request_records` (joins
the pieces under the status lock), the capture in `make_handler` (`_captured`, now appends
pieces), and the handler's `finally` (joins a finished record).

- The DeepSeek code had the same pattern: `combined = self.record[name] + value` for every
  token, under `status_lock`. Its cost grows with the answer, so long answers hold the lock
  longer.
- Clients see the same API: `/api/requests` and `?id=` return the joined strings, and the
  internal `_` keys are filtered as before. The 256 KiB cap is kept per field.
- Main's measurement (Qwen engine, 22 Oct, 80,000-token answer): lock time 650 ms, now 19 ms.
  Not measured on DeepSeek.
- Test: `serve/test_monitor.py` (the cap test now reads through `request_records`, as on main;
  new test: 5,000 pieces joined in order, cap per field, no internal keys shown).
- Not run through `setUp` (it starts a local HTTP server). The same logic was checked with
  `make_handler` and no socket: the cap, the stop after the cap, and 5,000 pieces.

## 0d9f4ce49: a solo request moves into a slot only for a waiter that fits; `parallel_context`

**Not ported.** The DeepSeek engine has no `--batch-context`. Its `src/program/generate.cpp`
rejects unknown flags (`unknown argument`, line ~3330), so passing `--batch-context` from
`parallel_args` would stop the engine from starting. The solo-demotion check
(`_waiter_fits_slot`) only means something when slots have a size limit; with no limit on
DeepSeek it reduces to today's `self.waiting > 0`. Porting the engine flag belongs to an
engine port, not this one.

## b6f73c09a: a thinking-budget wrap-up keeps the engine's whole window

**Ported**, with an off switch. `serve/server.py`:

- `BUDGET_TAIL` (new module constant, `STRATA_BUDGET_TAIL`, default on; `=0` drops the tail as
  before).
- `StrataEngine.generate`: `self.tail_ids` reset per request; the drain after STOP records `T`
  lines into it. Only when the engine honours STOP (`can_stop`): an engine without STOP runs on
  to its DONE in the drain, and those tokens are not a window's tail.
- `Service._run`: after the consumer's `gen.close()`, the tail is taken into the pass before the
  wrap-up (a stop token or stop string in it ends the reply; a `</think>` in it skips the
  wrap-up text).
- Why it applies: the DeepSeek `_run` has the same budget path and the same drain that dropped
  the tokens. Main measured the reread on Qwen's recurrent state (about 2,273 tokens, ~15 s).
  DeepSeek's cache is different, so the size of the gain here is not measured.
- It changes what a client sees (the tail tokens now appear in the reply), so it has the switch.
- Test: `serve/test_budget_tail.py` (6 tests, no server, no GPU): the drain keeps the tokens read
  after STOP; a new request starts empty; an engine without STOP keeps none; the tail is in the
  next pass's prompt before the wrap-up; `STRATA_BUDGET_TAIL=0` drops it; a tail that closes the
  thinking skips the wrap-up. All pass.

## 98ee5db22: staged explicit expert reads (T1 result)

**Not applicable.** The commit changes `SPEC.md` and adds a measurement file
(`tools/linkbench/ab_result_T1_2026-10-10.json`). No code. Its result (17 to 27 tok/s on Qwen)
is about the Qwen engine's staged reads, not server code.
