# DeepSeek `--batch`: handover (4 Dec 2026)

## Committed on `ds-batch` (not pushed)

* Stage 1 and `e504da3d1` stage 2: two batch slots decoding in turn.
* Gap fix 1, server: `parallel_context` -> `--batch-context` (arch `deepseek41` only), `INFO batch_cells`, a request too
  long for a slot runs solo once the slots are idle.
* Gap fix 2, engine: three states (batch slots 0, 1 and main = 2). `--batch-context` sizes the slots only, clamped to
  `--max-context`; GEN uses main, BGEN a slot. `INFO slot_cache=0`.

Checked: the engine compiles; `tests/dsv41/batch_test.cpp` passes; `serve.test_server` (362) and `test_parallel`,
`test_parallel_yield`, `test_admit_order` (48) pass. **The engine has never been run.**

## Stale

`BATCH-ds-stage2.md` and `BATCH-ds-qwen-map.md` still describe two states, `--batch-context` sizing the whole engine,
`pick_slot`, and the server not ported. Their line numbers have moved.

## Not started, in order

1. Write `/root/.claude/jobs/743230e4/tmp/batch2_test.sh`: from the "Test" section of `BATCH-ds-stage2.md`, but end each
   run when its `BDONE` lines arrive (bounded timeout, then send `QUIT`) instead of `sleep 600`; fail on empty output
   or an engine exit. With a long `B`, three states need more memory than that section assumed.
2. Update the two stale docs.
3. User requirement (overrides stage 2's refusals): batch mode must not refuse any feature Qwen keeps working under
   `--batch`. For each of stand-ins, mask, learners, ring/lend, rollback, KV refresh, low-rank, disk skip, pictures,
   penalties, spec, stand-in keys, drafter, look-ahead and chunk learners, kept conversations, `BYIELD`: find what Qwen
   does (`/home/Projects/Strata-edge0-merge/src/program/generate.cpp`), cite file:line in the map, then do the same per
   slot, one commit per feature or group. Where Qwen refuses or disables it, keep that and cite it. Where it cannot be
   made safe, leave it refused and say why. None of this research is done beyond the rows already in the map.
4. Stages 3 (combined pass), 4 (reads beside decoding, BYIELD, admission copy), 5, as in `BATCH-ds-plan.md`.

## Feature pass (batch per slot, one commit each)

Each row: the commit, what changed, and the live test that would catch a fault in it (not run: no GPU in this pass).
Qwen references are `/home/Projects/Strata-edge0-merge` at `3fa0dce5f`.

| Step | Feature | Qwen (reference) | DeepSeek now | Live test that would catch a fault |
|---|---|---|---|---|
| 1 | `spec=1` accepted under `--batch` | drafts only with `--batch-mtp` (gen 5870-5912); batch windows decode one token (gen 13009) | was refused; now accepted: `--batch` forces `o.dspark` off (`ds4_main.cpp` start), so `draft_block()` is 0 and the slot decodes plain, with a stderr note | `BGEN 0 64 spec=1 ...` next to a second request: the answer must equal the same request without `spec=1` (greedy) |
| - | penalties | **disabled** in batch: `verify.cpp:7297` sets `penalty_last_n = 0` for every slot's sampling; `generate.cpp:18110` says penalties are not applied in batch windows | refused | kept refused, per the rule "where Qwen refuses or disables it, keep that" |
| - | `standin_floor` / `standin_mult` | Qwen has no such request keys (no match in `generate.cpp` or `serve/server.py`) | refused | see step 2 |
| 2 | decode stand-ins (`STRATA_STANDIN=1`) and the per-request stand-in keys | `STRATA_STANDIN` read with no batch gate (`verify.cpp:465-467`); the route rule runs per row | `STRATA_STANDIN` no longer refused; `DS4_MASK` (default learn when stand-ins are on) is set to 0 at the batch start, with a note; per-request keys: the slot's keys are set on the engine's block for that slot's step only (`batch_window`, `BSlot::standin_*`), quiet (`request_standin_begin(..., quiet)`, `ds4_model.cu`) | a `--batch` run with `STRATA_STANDIN=1`: one request with `standin_floor=2` and one without, greedy: each must equal its solo answer with the same keys; `ds4: request: stand-in` lines once per admission, not per token |
| 3 | fixed `DS4_MASK=<p>` (a static fraction of the profile's least-used experts; `mask_learn_on` is only set for `learn`, `ds4_model.cu` ~4762) | - | allowed; `DS4_MASK=learn` stays refused | a `--batch` run with `DS4_MASK=0.25` next to a solo run with the same prompt, greedy, `--no-expert-cache`: each slot equal to its solo answer |
| 4 | `STRATA_PREFILL_STANDIN` (prompt chunks' stand-in rule, the engine's own setting; prompts read one at a time) | `prefill.cpp:2713-2717` takes `STRATA_STANDIN` | allowed (`pf_init`, `ds4_model.cu` ~5470) | a `--batch` run with `STRATA_PREFILL_STANDIN=1` and a long prompt in each slot: each slot equal to its solo answer, and `prompt stand-ins` lines once per request |
| 5 | pictures: `GENI` on the control lines and `BGENI` (admitted as `GENI 1`, like `BGEN`) | Qwen accepts `BGENI` (`generate.cpp:13665-13666`); the server sends `BGENI` for picture requests (`serve/server.py` ~2257) | allowed; the picture list `held` belongs to its state (`held_of` / `held_owner`, swapped at the request's `select_slot`) | a `BGENI` with a picture in slot 0 while slot 1 decodes text: the picture's answer equal to its solo answer; the same tokens with a different picture in slot 1 must not reuse slot 0's state |
| 6 | prompt chunk learner (`DS4_CHUNK_LEARN`, `chunk_learn_pass`) on its own key | Qwen learns from batched reads (`generate.cpp:16380-16384`, "a batched read is a sample") | allowed: the early return for `o.batch > 0` is gone; `chunk_learn_migrate` is skipped at a batch start (`ds4_model.cu` ~3563) so a one-at-a-time line is never removed; the key carries `/batch2` | a `--batch` start on a copy of a pack that already has a learned line: after several long reads, `prefill-chunk.txt` gains a `/batch2` line and the one-at-a-time line is byte-identical |
| 7 | `--dspark on` with `--batch 2` | Qwen's batch windows draw no drafts unless `--batch-mtp` (`generate.cpp` ~5877-5912, 9802-9830) | accepted: no drafter is loaded (`o.dspark` forced off, as before) and said at start; the slots decode without drafts. A per-slot drafter (`--batch-mtp`-like) is NOT done | a `--batch 2 --dspark on` start: the note appears, the answers equal the same run without `--dspark on` (greedy) |
| 2b | learners still refused under `--batch`: `DS4_STANDIN_LEARN`, `DS4_STANDIN_BALANCE`, `DS4_SUBFIT`, `DS4_SWAP_SECOND_PASS`, `DS4_MASK=learn`, `DS4_MASK_RESIDENT` | not yet checked against Qwen (its learners under batch are unverified in this pass); DeepSeek's learners train on tokens of any slot | refused (`ds4_batch.hpp refused_env`) | stage 5, one learner per commit |

Unit test `tests/dsv41/batch_test.cpp` now asserts that `STRATA_STANDIN` is accepted and `DS4_STANDIN_LEARN` refused (it asserted the old refusal).

## Traps

* Qwen **copies** main -> slot at admission and back; DeepSeek does not. A request moved from solo to a slot reads
  prompt plus output again. `Model::slot_save` / `slot_load` could do the copy (check `slot_held` and the slot's size).
  Print `slot_cache=1` only once slot -> main works.
* State is switched by swapping `Layer::win/c_kv/c_score`, `Src::ckv/ik` (`Impl::swap_state`). Any new per-conversation
  buffer or host field must join it, or it is silently shared. `Model::max_context()` is the **selected** state's.
* `d.topk` / `d.cand` are shared on the assumption that each window writes before reading (unverified).
* Learned files: keys carry `/batch2[c<N>]`; the profile is `<profile>.batch2`; `chunk_learn_migrate` is off in batch
  because it would remove a one-at-a-time line. Every learner enabled for batch needs its own file or key.
* The server sets `STRATA_DS4_SLOT_KEEP=1` by default, so the engine turns it off rather than refusing.
* The Qwen engine in this tree has no `--batch-context`; keep the server's arch check.
* Exact comparison needs `--no-expert-cache` (CPU and GPU experts may differ in bits).
* Closing the engine's stdin ends it while slots are still decoding.
* Build: `bash /root/.claude/jobs/743230e4/tmp/build_tree.sh /home/Projects/Strata-ds-batch ds_batch2`.
