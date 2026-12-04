# `--batch` stage 1 on the DeepSeek engine: inventory of the per-request state

Scope: `Model::Impl` in `src/dsv41/ds4_model.cu` (declarations at 1214-1400 and 1404-1700 and onward; line numbers are those
of the commit this doc was written on, 327a1d36b). The `Model` wrappers at the end of the file (17199-17327) are listed where they
forward state. `serve()` in `src/dsv41/ds4_main.cpp` (481-1462) keeps its own per-request locals; they are listed at the end.

Stage 1 moves the per-conversation state into one `Slot` object (`Impl::conv`). It changes no logic: the same statements, the
same order of GPU work, only `pos` -> `conv.pos` style renames and the `Check` alias.

Legend: **MOVED** (into `Slot`, in the commit named), **SHARED** (one copy for the whole engine: weights, pools, rings, learners,
counters, device scratch), **PER-CALL** (scratch rewritten by each feed / window / draft), **NOT MOVED** (per request but
held elsewhere or tied to a shared learner; reason given).

## Moved into `Slot` (conv)

Status: done in three commits on `ds-batch`, not compiled (no build was allowed in this pass):
A `28a88ef77` checkpoints and `slot_held`; B `21d8b9441` `pos`, `toks`, `ctoks`; C `f58eac417` `rb_ring`.
Every use was searched (`ds4_model.cu` only: no other translation unit or test names these members; the `Impl` is private).
The line numbers in the tables below are those of the inventory commit (327a1d36b / 49cf73de3); they are now a few lines lower.

| Member | Where | Group | Commit |
|---|---|---|---|
| `Check` struct (window rings + compressors' partial groups at a position) | 1390-1394 | checkpoints | A (as `Slot::Check`, alias `Check`) |
| `kChecks` | 1395 | checkpoints | A |
| `ck[kChecks]` (end of last prompt, position before it, anchor, prefix) | 1396-1401 | checkpoints | A |
| `slot_held` (slot_save took the state, unchanged since) | 1402 | checkpoints | A |
| `pos` (tokens fed) | 1388 | position | B |
| `toks`, `ctoks` (the conversation's tokens; Engram history ids) | 1389 | position | B |
| `rb_ring` (restore points of the request being decoded, DS4_ROLLBACK) | 1405 | rollback | C |

Uses of each are renamed in the same commit (every use site is listed in the commit diff; the wrappers at 17274 and 17277 included).

## Not moved

| Member | Where | Class | Reason |
|---|---|---|---|
| `rb_armed` | 1404 | SHARED | process-wide switch, set once by `rollback_arm` |
| `rb_bytes` | 1406 | SHARED | size of one restore point, set at arm |
| `tune_req_open` | 1407 | NOT MOVED | the tuner's request flag: it belongs with `tune` (shared learner); moves with it in stage 5 |
| `tune`, `tune_b`, `tune_path`, `tune_on` | 1630-1632 | SHARED | the budget tuner learns across requests |
| `tune_last_pos`, `tune_toks` | 1634-1635 | NOT MOVED | read and written by the tuner's request logic (step, rollback_rewind); per-request in meaning, but tied to `tune` |
| `req_loose`, `req_ses`, `req_applied`, `req_off0`, `req_tak0`, `standin_bypass` | 1530, 1640-1643 | NOT MOVED | a request's stand-in strictness writes the one device block `d_standin` (shared by all requests) |
| `standin_floor`, `standin_edge`, `standin_budget`, `d_standin`, `d_mask*`, `mask_*`, `ml_*` (mask learner) | 1460-1530 | SHARED | learned state, kept across requests |
| `ml_tok`, `ml_nrc`, `ml_dsum`, `ml_dn`, `ml_fm`..`ml_ns`, `ml_lv_up/down`, `ml_ctrl_n/req`, `ml_ag_*` | 1499-1524 | NOT MOVED | the learner's counters "since the request's line": tallies on a shared learner |
| `fr_*`, `fr_prev`, `fr_prev_flip` (re-check study) | 1648-1660 | NOT MOVED | the re-check study's counters are shared; `fr_prev*` is reset by `rollback_rewind` but has no per-slot owner yet |
| `learn_*`, `d_logit0`, `d_kl`, `d_cap_rec`, `d_want`, `d_pair_c`, `d_ys`, `d_ye`, `learn_pairs`, `learn_count` | 1666-1718 | SHARED / PER-CALL | the pair learner is shared; the per-token scratch is rewritten each token |
| `sf_*`, `d_sf_*` (substitute fit) | 1722-1732 | SHARED | learned fit |
| `bal_*` (balance rounds) | 1740-1754 | SHARED | balance across requests |
| `la_toks`, `bal_toks`, `ring_tok`, `ring_adj_*`, `prompt_passes` | 1755, 1785-1789, 1790 | SHARED | counters |
| `ahead_fl`, `ahead_rank`, `ahead_for` | 1759-1762 | SHARED | look-ahead tables; `ahead_for` is keyed by the request's seq |
| `ring_*`, `rc_*`, `ring_s`, `ring_own`, `ring_q`, `ring_pin`, `ring_buf` | 1774-1862 | SHARED | the expert ring serves every request |
| `lend_*` | 1941-1963 | SHARED | the lent arena |
| `pc_*` | 1553-1607 | SHARED | the PCIe copy pipeline |
| `pf_on`, `pf_exact`, `pf_end`, `pf_pre*`, `pf_need*`, `pf_chunks/picks/saved/kept` | 1471-1475 | NOT MOVED | the prefill stand-in: `pf_end` is per prompt pass, counters are reset per request by `request_begin` |
| `imgs` | 9467 | NOT MOVED | the pictures of the prompt being fed: set by `set_images` before each prompt, read by `img` helpers; moves with the prompt path in stage 2 |
| `progress`, `cancel`, `halted`, `halt_k`, `halt_seen`, `halt_mu` | 1259-1268 | NOT MOVED | the server's callbacks and the per-run stop flag; stage 2 (per-slot cancel) |
| `pm` (PathModel), `prog_rows`, `wplan` | 1292-1310 | SHARED / PER-CALL | calibrated path model; per-pass progress and plan |
| `h_taps`, `tap_cap`, `ev_seed`, `d_confv`, `d_ints`, `drafts_q`, `dq_*`, `d_specq`, `spec_win`, `d_pen_hist` | 1327-1343 | NOT MOVED / PER-CALL | the drafter's seeding taps (the last 128 rows of a window) are per conversation in meaning, but the pinned buffer is one shared staging area; the draft arguments are per call. Stage 5 |
| `cur_topk_n`, `cur_cand_n`, `n_logits`, `logits_all`, `chunk_logits`, `host_logits` | 1257-1258, 1418-1420, 2131 | PER-CALL | outputs and scratch of the last window or pass |
| `h_eg`, `eg_win`, `eg_io`, `eg_cache`, `eg_cap`, `eg_fmt`, `h_emb`, `c_xh..c_yd` | 1254, 1373-1386 | PER-CALL / SHARED | window scratch; the Engram row cache is keyed by token, shared |
| `h_x`, `h_w`, `h_part`, `h_idx`, `h_idx_a`, `h_dump*`, `embed_pinned` | 1353-1372 | PER-CALL | host scratch of one window |
| `Layer::win`, `Layer::c_kv`, `Layer::c_score` (window ring, compressor partial group) | 1043-1044 (struct `Layer`) | NOT MOVED | the per-request K/V state of every layer lives in device buffers reached through `Layer`; every kernel path takes them. Stage 2 (two slots need two copies) |
| `Src::ckv`, `Src::ik` (compressed KV and index keys of the KV source layers) | 1098-1118 (struct `Src`) | NOT MOVED | same as above: device rows read by the attention kernels |
| `Chunk` members (`pos`, `row_tok`, `acc`, ...) | 913-1008 | PER-CALL | per prompt-chunk scratch, not the conversation's position |
| `prof`, `pl_*`, `st` (Stats), `prof_*`, `ek_*`, `cprof_ms` | 1408-1417, 2180-2202 | SHARED | counters and profiles |
| `Model::set_progress`, `set_cancel`, `set_prompt_exact` | wrappers | NOT MOVED | as `progress` / `cancel` / `pf_exact` above |
| `seq_issued`, `win_seq`, `layer_of`, `reqs`, `resps` | 1222-1425 | SHARED | service-thread plumbing |
| `host_maps`, `host_allocs` | 2131-2132, 2600 | SHARED | allocation bookkeeping |

## Penalties

Nothing in `ds4_model.cu` holds a request's penalty history. The penalty window is built by `serve()` in `ds4_main.cpp` from the
request's ids and passed to `sample()` per pick (`ds4_penalty.hpp`); `d_pen_hist` (1333) is a device scratch buffer, allocated
lazily and shared. Nothing moves for penalties in stage 1. Stage 5 must make the window per slot in `serve()`.

## Outside `Impl`: `serve()` locals in `src/dsv41/ds4_main.cpp` (481-1462)

These are per-request or per-conversation and will need a slot owner in stage 2 (not moved in stage 1; they are not in
`ds4_model.cu`):

* `held` (511: pictures the state holds), `spans` (512), `slots` (546: kept conversations, the RAM/disk list), `slot_dir`,
  `slot_max`, `slot_min`, `slot_days` (532-538): the kept-conversation cache, per process.
* `counter` (490): the sampler's counter, per process.
* `rb_on` (494): the DS4_ROLLBACK switch, per process.
* `Req r` (838) and the per-line `pics`, `from`, `took`, `continued`, `done`, `next_pp`, `stopped` (855-1001): the request being served.
* the penalty window and history (1053-1068): rebuilt per request.

## Compile risks noted up front

* `Slot` is a nested struct inside `Model::Impl`; its `Check` is `Slot::Check`, aliased back as `Check` in `Impl` so that
  existing `Check` uses compile unchanged.
* The member name is `conv`, not `slot`: `checkpoint(int slot)`, `feed_mark(..., int slot, ...)` and `forward_chunks(..., int snap_slot)`
  take an int named `slot` and would shadow it.
* Bare `pos` and `toks` also name locals and nested-struct members in some functions (`int pos` at 12111; `Chunk::pos`,
  `Check::pos`, `rb::Point::pos`, `Run::p0`, `local toks` at 5579 and 11948). Only `Impl`-scope uses were renamed.
