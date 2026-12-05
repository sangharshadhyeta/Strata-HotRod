# `--batch` stage 4 on the DeepSeek engine: prompts beside decoding, BYIELD

Status: built (the solo BYIELD and the chunk pieces are in this build); not run live. On by default with `--batch 2`:
`STRATA_BATCH_DECODE_SHARE` unset means on, and `STRATA_BATCH_DECODE_SHARE=0` turns it off (then a read holds the slots up whole, as
in stage 2). Without `--batch` it is never on. The start-up line `ds4: --batch 2: decode beside a prompt read is on` shows it is on.

## What it does

* **Pieces are chunks** (`src/dsv41/ds4_main.cpp`, the prompt loop; `Model::chunk_unit` in `src/dsv41/ds4_model.cu`). With the flag, a
  read is cut into pieces of one prefill chunk (`chunk`, 4096 on the card), and the decode windows and the BYIELD check run between two
  pieces. A tail under half a chunk joins the piece before it, so no piece is a short feed. Before this, a piece was `feed_unit()`, which is
  `max(chunk, max_context)`: the whole prompt for any context longer than the chunk. The stage 4 checks therefore never ran inside a read
  of a normal prompt, and the decode windows never ran beside one.
* **Decode beside a read**: when a read runs and slots are decoding, one `batch_window()` runs between the pieces, then the request's own
  state is selected again (`m.select_slot(req_state)`). A piece is one `feed` call, which ends with the device idle, so a window never sees a
  half-finished piece.
* **BYIELD, admitted read**: the server sends `BYIELD <slot>` while a shorter request waits for a read into `<slot>`. The engine takes that
  line out of the input queue (`Lines::take_yield`, the other lines stay queued) at a piece boundary, and prints `YIELDED <slot> <tokens read>`,
  then the request's `DONE` (`cancel`) and `BADM <slot> 0`. The read's part stays in the slot's state. The next `BGEN` reuses that prefix
  through the state's own tokens.
* **BYIELD, solo read (new)**: a solo read runs in the main state (no slot). The server reserves a free slot and sends `BYIELD <slot>` for it
  (`serve/server.py` `give_way`, about line 2153). Before this change the engine only took a BYIELD for an admitted read, so a solo read never
  gave way: the 22-token request above waited for the whole 6,438-token read. Now, at a piece boundary, a solo read takes a BYIELD for a free
  slot (`take_slot`), copies its part read into that slot (`park_read`: `Model::slot_save` from the main state, `Model::slot_load` into the
  slot, the pair the conversation slots use), and prints `YIELDED <slot> <tokens read>` then `DONE ... cancel`. There is no `BADM` for a solo
  read: the server's solo loop ends at its `DONE` and takes the `YIELDED` as the park (`serve/server.py` ~2180, ~2246: the slot's held prefix,
  the waiters first, then the `BGEN` into the slot). The main state keeps its own copy (its `slot_held` flag is set; it is cleared when the state
  grows). If the copy fails nothing moves: the BYIELD is spent, the server sees no `YIELDED` and frees the slot, and the read goes on.
* **Refused**: a read with pictures, or with a held picture list (the lists would not describe the state), does not give way (the line
  stays in the queue and is skipped at the top level, as before).
* **Console line** (`summary_line`, `src/dsv41/ds4_main.cpp`, next to `bdone`): the server parses the `maya ds4 serve: prompt ... generated
  in ... (tok/s)` line for its `[strata] request` line. A solo request prints it as before. An admitted request prints it at its end, or,
  when it decodes on in its slot, at the slot's `BDONE` with the admission's real read figures and the slot's real count and time. The rate
  is printed only from two generated tokens; with one token the line has no `(tok/s)` part (the figure printed before was 8514 tok/s in 0 ms).
* The read's chunk learner (`chunk_learn_pass`) times each `feed` call alone, so a decode window between calls is not in its figures.

## Qwen's piece size and interleave gate, and whether DeepSeek needs them

Qwen (`src/program/generate.cpp`, about lines 15600-15780) cuts a read into pieces of `STRATA_BATCH_YIELD_CHUNKS` chunks when no slot decodes
(default 4 on one GPU, 8 on a layer split; 0 = one run), so that a BYIELD is taken at a piece end. A newcomer waits at most one piece.
DeepSeek needs no bigger piece for this: its piece is one chunk (4096 on the card), so a newcomer waits at most one chunk's feed. A bigger
piece only adds to the wait. Qwen's `--batch-interleave-gate` (default 50) decides between decode windows beside a read and taking turns, from
the measured speeds of both. DeepSeek has no gate: with the flag, a window runs between every piece while a slot decodes. The gate is a
throughput policy, not a yield latency one, so it is not ported here. Whether DeepSeek needs it is a question for the live test 4 below (the
slot's speed beside the read against its solo speed). Not measured.

## Not done (stated)

* **Admission copy** (Qwen's `copy_to_slot` / `copy_from_slot`, `generate.cpp` ~12915-13010): not needed for an admitted read, which reads into
  its slot's own state from the start. The solo park above is the copy that is needed for a solo read.
* **The park's cost** is not measured: `slot_save` copies every layer's window ring, the compressors' groups and the sources' compressed KV to
  host memory, and `slot_load` copies them back. Its time is one slot copy per yield.
* **Lent arena with more than one slot** (`DS4_LEND`, `DS4_RING`): still refused by `refused_env`. A ring or lend slot is a per-read buffer; the
  decode window and the read would both need it. Qwen's rules: `generate.cpp` ~8999-9400, 11221. Not verified here.
* **BYIELD on a picture read**: ignored (the line is skipped, as before).
* **Gate** (see above): not ported.

## Live tests (on the card, `--batch 2`, the share on by default; not on the served port)

Start a spare server with `--batch 2` (the share is on unless `STRATA_BATCH_DECODE_SHARE=0`). Use a distinct long prompt per leg, and check that the long read's
`reused` count is 0 in its summary line, so a shared prefix does not shorten the read being measured.

1. Two requests: one long prompt (a few thousand tokens) into slot 0, while slot 1 decodes a short answer. Slot 1's answer must equal
   its solo answer; the long prompt's answer must equal its solo answer (greedy, `--no-expert-cache`).
2. The same with a `BYIELD 0` sent by the server while the long read runs: the read stops with `YIELDED 0 n`, the short request runs, and
   the long request then completes with the same answer as its solo run.
3. **Solo yield (the fix)**: one long prompt (about 6,000 tokens) alone on the server, and a 22-token request about 3 s after it. Expect:
   - stderr `ds4 serve: batch: the read of 6438 tokens gave way at 4096 (slot S keeps the part read, a solo read)` (the position is a
     multiple of the chunk, 4096 on the card),
   - stdout `YIELDED S 4096`, then `DONE ... cancel`, with no `BADM` line for that request,
   - the short request's first text before the long read's end (its `BDONE` comes first), and the long request's `BDONE` at its end with its
     answer equal to its solo answer,
   - a `[strata] request` line for each request, with the rate only where the engine printed one.
   Without the flag the same run must show no `gave way` line and the 22-token request waits for the whole read, as before.
4. Interleave cost (the gate question): a slot decoding beside a long read, against its decode speed solo; the number in the
   `maya ds4 serve: prompt ... generated in ... (tok/s)` line at the slot's `BDONE`.
5. Without the flag: identical output to the stage-2 build.
