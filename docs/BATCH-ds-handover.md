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

## Not started, in order (before the feature pass; items 2-3 are done by it, see "Feature pass")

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

Commits in order (after `c6328cde6`): `14f1ccf2b` spec=1; `90cf003ce` decode stand-ins and per-slot stand-in keys;
`5952a5fb3` fixed DS4_MASK; `4cf8db825` STRATA_PREFILL_STANDIN; `042e39aaa` pictures; `b7338f620` prompt chunk learner;
`a8e9eea9c` --dspark on accepted; `cde571c9b` docs. Every step compiled (`build_tree.sh`) and passed the GPU-free tests
(`batch_test`, `serve.test_server` 362, `test_parallel`, `test_parallel_yield`, `test_admit_order` 48). None has been run live.
The steps below are the plan that was used; the table after them is the result.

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

Unit test `tests/dsv41/batch_test.cpp` now asserts the new policy (it asserted the old refusals): `STRATA_STANDIN`, fixed
`DS4_MASK`, `STRATA_PREFILL_STANDIN`, `DS4_CHUNK_LEARN` accepted; `DS4_MASK=learn`, `DS4_STANDIN_LEARN`, `DS4_PICK=adaptive` refused.

### Still refused or not started (with the reason written down)

| Feature | Decision | Reason (file:line) |
|---|---|---|
| penalties (`penalty_*` keys) | refused | Qwen disables them in batch: `src/core/verify.cpp:7297` sets `penalty_last_n = 0` in `sample_rows`; `docs/BATCHING.md:575` says the same |
| rollback (`DS4_ROLLBACK`, `STRATA_ROLLBACK`) | refused | Qwen's rollback lives in the serial loop only (`generate.cpp:17339-17347`; batch_step 13009-13240 has none). Here `tune.take_brake` (`ds4_model.cu` `rollback_brake`, ~9159) is engine-wide: a flip in a slot's step would be taken by the next control-line request and rewind it to another conversation's position. Needs per-slot brake state |
| KV refresh (`DS4_KV_REFRESH`) | refused | no Qwen counterpart (0 hits); the idle refresh rewrites a state's K/V and needs per-state idle scheduling |
| ring / lend (`DS4_RING`, `DS4_LEND`) | refused | stage 4: they assume one request's prompt read and decode alternate; ring slots must be quiesced first |
| stand-in learn / balance / subfit (`DS4_STANDIN_LEARN`, `DS4_STANDIN_BALANCE`, `DS4_SUBFIT`) | refused | Qwen runs them only in the serial decode loop: `generate.cpp:17627`, `17674`, `17721` (none in batch_step 13009-13240) |
| `DS4_SWAP_SECOND_PASS`, `DS4_MASK_RESIDENT`, `DS4_MASK=learn` | refused | no Qwen counterpart for the first (0 hits); the other two are learner-only (`ds4_model.cu` `mask_init`) |
| look-ahead learner (`STRATA_LA_LEARN`) | refused | Qwen keeps it per window (`src/kernels/cuda/native_router.cu:1891`, state loaded `generate.cpp:13529-13552`). Here its training pairs come from the previous step, which can be another slot's; a per-slot pending-guess state is needed and is not verified without a GPU |
| `DS4_PICK=adaptive` | refused | the path model learns from timings; not checked against Qwen |
| `STRATA_LOWRANK`, `STRATA_DS4_DISK_SKIP_W`, `DS4_LAYER_*` | refused | Qwen's route tail skip is off with `--batch` (`generate.cpp:10597-10600`); the same skip rule is not per slot |
| kept conversations (`STRATA_DS4_SLOT_KEEP`, default on in the server) | off with a note | Qwen refuses session files under batch (`generate.cpp:13909`) |
| `BYIELD` | ignored (the server frees its reservation) | stage 4 |
| per-slot drafter (`--batch-mtp`) | not done | stage 5; Qwen's is opt-in (`generate.cpp` ~5877-5912). Without it the slots decode without drafts (step 7) |
| combined pass over all slots (stage 3) | **not done** | `forward()` (`ds4_model.cu` ~16009) is one conversation: `conv.pos`, `conv.toks`, `plan_window`, the Engram windows and the per-layer `Layer::win` ring. A combined pass needs the per-layer loop and attention split per row, then the MoE over the joint rows. That is a kernel and forward restructuring that cannot be verified without the GPU |
| prompts beside decoding, lent arena with more than one slot (stage 4) | **not done** | the feed chain (`feed_windows`, ~15454) keeps state in flight; reselecting a state between a read's chunks is not verified without a GPU |

## Stage 3 (combined pass, `STRATA_BATCH_COMBINED=1`, default off)

Design, the per-row inputs and the refusals: `BATCH-ds-stage3.md`. Steps (each compiles, default path unchanged):

| Commit | What | Live test that would catch a fault |
|---|---|---|
| 1 (`layer` split) | `layer` = `layer_attn` + `layer_ffn` (pure split) | any non-batch greedy run: identical to the previous build |
| 2 (infrastructure) | `plan_window(..., sync)`, `Dev::bh_res/bh_att/bpre` (batch only), `sample(..., row)` | the `--batch 2` stage-2 run: identical answers |
| 3 (`Model::step_rows`) | the combined window, not called | (none by itself) |
| 4 (wired) | `batch_window`: with `STRATA_BATCH_COMBINED=1` and two decoding slots, one `step_rows` call, each slot samples its row; refused at start with `STRATA_STANDIN` on | with the flag, two requests together: each answer equal to its solo answer on the same MoE path (the synchronous path: compare with the flag on and one slot). Without the flag: identical to the stage-2 run |

## Stage 4 (prompts beside decoding, BYIELD): `STRATA_BATCH_DECODE_SHARE=1`, default off

Design, what is not done (admission copy, lent arena), live tests: `BATCH-ds-stage4.md`.

| Commit | What | Live test that would catch a fault |
|---|---|---|
| 5 (decode beside a read, BYIELD) | prompt loop: one `batch_window()` between pieces, state reselected; BYIELD of the admission slot takes the queued line and ends the read (`YIELDED`, `DONE`, `BADM`), no pictures/held list | two requests: a long prompt into slot 0 while slot 1 decodes; each answer equal to its solo answer; with a `BYIELD 0` mid-read the read yields and then completes equal to its solo answer; flag unset: identical to stage 2 |

## Features pass 2: every refused feature (current state, supersedes the stage-5 table below)

Per feature: wiring without `--batch`, whether it acts, flags, the log line to grep, bugs found: `BATCH-ds-features.md` (sections 1-10).
Commits in order: `ab6d1ba1c` penalties per slot; `073d47533` stand-in learners, mask, mask resident, second pass (tuner request
boundary per state); `40d2f45a8` skip rules, look-ahead learner; `caf43d676` kept conversations (end-of-engine save per state);
`bd946fe4e` ring, lend, KV refresh (per request state, only when no slot decodes), adaptive pick; `ce8d7a74f` combined-window fix
(a_pre per row); `a13cce184` combined window binds each row's state (no selection per layer); `ba620e75f` combined window with stand-ins
(per-row re-check); `37cecda16` rollback per slot; `b90616c3f` DSpark drafter per slot.

Refused now: `STRATA_BATCH_COMBINED=1` with a loaded drafter (`--dspark`, default on): the combined rows are not tapped and seeded
(`BATCH-ds-features.md` section 10). Use `--dspark none` for the combined window until that is built. Nothing else is refused.

Tests, GPU-free: `batch_test` ok; `serve.test_server` + parallel + admit_order (run in this pass). Not run: the engine (no GPU).

Live tests to run (each needs the card): (1) `--batch 2`, two requests, each answer equal to its solo answer (no flags);
(2) the same with `STRATA_BATCH_COMBINED=1 --dspark none` (the fix in `ce8d7a74f`); (3) one slot with `DS4_ROLLBACK=1` and a stand-in brake,
the rewind line `ds4 batch: slot N: rollback: rewound` and an answer equal to the solo run; (4) two slots with `--dspark on`, the line
`ds4 batch: slot N: drafts A of O kept`, answers equal to solo; (5) kept conversations: a second request continuing the first, `ds4 slots:
took back`.

## Stage 5 (what is left per slot): status

No code in this step. Each item is either refused with its reason (table "Still refused or not started") or not started:

| Item | Status | Why |
|---|---|---|
| penalties per slot | refused | Qwen disables them in batch (`verify.cpp:7297`); keep the refusal |
| rollback per slot | refused | the brake is engine-wide (`tune.take_brake`, `ds4_model.cu` ~9159): a slot's flip would rewind the next control-line request |
| per-slot drafter (DSpark: rings, taps, `ring_bak`) | **not started** | needs the drafter's per-state rings and taps swapped by `select_slot` and a per-row drafter pass; Qwen's is opt-in (`--batch-mtp`) |
| stand-in learners (`DS4_STANDIN_LEARN` / `_BALANCE` / `DS4_SUBFIT`) | refused | Qwen runs them only in the serial loop (`generate.cpp:17627`, `17674`, `17721`) |
| look-ahead learner (`STRATA_LA_LEARN`) | refused | its training pairs come from the previous step, which may be another slot's; per-slot pending state needed |
| prompt chunk learner | done (commit 6) | own `/batch2` key |
| kept conversations | off with a note | Qwen refuses session files under batch (`generate.cpp:13909`) |
| `--batch-context` per-slot sizing and solo moves | unchanged | stage 2 behaviour |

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
