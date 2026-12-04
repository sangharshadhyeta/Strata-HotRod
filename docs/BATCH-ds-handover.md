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
| - | `standin_floor` / `standin_mult` | Qwen has no such request keys (no match in `generate.cpp` or `serve/server.py`) | refused | see the stand-in row below |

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
