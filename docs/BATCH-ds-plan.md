# `--batch` on the DeepSeek engine: scope and plan (4 Dec 2026)

Status: stage 1 and stage 2 built (not run): `BATCH-ds-stage2.md`; the Qwen comparison: `BATCH-ds-qwen-map.md`.

## Where things stand
* The server already speaks the batch protocol (`BGEN`, `BADM`, `BDONE`, `BSTOP`, `BYIELD`; `serve/server.py`, shared with Qwen).
* The DeepSeek engine's command loop (`src/dsv41/ds4_main.cpp`) accepts `GEN` and `GENI` only: one request at a time, one state.
* On Qwen, `--batch` decodes several conversations in one pass over the layers, so experts and drive reads are shared between them.

## What is single-instance on DeepSeek and must become per slot
K/V (and the compressed K/V rows in RAM), the position, the checkpoints and the saved-conversation slots, the hold-back / rollback state,
penalty windows, per-request stand-in strictness, the drafter's state (DSpark), the learners' per-request counters.

## What is shared and must stay one
Expert placement and swaps, the RAM store, the ring and the lent arena, the CPU lane, the route publish kernel.

## Stages (each ends with the tests passing and the single-request path unchanged byte for byte)
1. **State split**: move the per-request state into a `Slot` object, one slot only. No behaviour change; greedy answers identical.
2. **Two slots, no sharing**: the engine takes `BGEN`, alternates slots window by window. Correctness first: each answer must equal the
   answer it gets alone. No speed claim.
3. **Combined pass**: one pass over the layers for all slots' tokens; the router and the expert groups take several rows. This is where the
   speed comes from (shared expert reads). Measure total tok/s against stage 2.
4. **Prompts beside decoding** (`BYIELD`, admission), and the lent arena between prompt passes with more than one slot (a prompt of one slot
   takes the arena back while another slot decodes: its ring slots must be quiesced first).
5. Rollback, penalties, drafter and learners per slot; whatever cannot be done is refused with a message, not silently off.

## Cost and expectation
Memory: each slot needs its own K/V; at 262K context that is the largest term, so slots will likely share a smaller `--batch-context`.
Whether it speeds anything up on one 12 GB card with experts read from the drive is unmeasured: the gain depends on how many experts two
conversations share. Stage 3's measurement decides whether it is worth stages 4 and 5.
