# HANDOFF — 26 Dec, the heterogeneous QDH engage signal (from the main Pi on pts/0)

You are the new Pi instance. The main Pi (pts/0) is resting. These are its tasks, including running the agents.

## The branch and the plan
- Repo `/home/Projects/hotrod/Strata-living-model`, branch **steer-shape**. Plan: `docs/PLAN-living-model.md`.
- The plan's **baby steps 16-19** (the heterogeneous QDH engage signal) are written in that doc, section "Baby steps 16-19".
- Owner's call (25 Dec): **Qwen4-Air is not released → heterogeneous portion only, as of now.** The pair is the 35B
  host (Qwen4-35B-A3B heretic, 40 layers, n_embd 2048, 256 experts) and a donor (DeepSeek-V4.1-Flash on disk at
  `/mnt/nvme/models/deepseek41-flash-1214`, or Qwen3.8-Flash-Next). The donor is a different model so it needs its
  **own forward pass** (the separate prefill: host decodes while donor prefills the same responses) to produce its
  router state. The **maps** are the translators that simulate a homogeneous donor — better map integration gives the
  same effect as a same-architecture pair. Three maps in `/root/.claude/jobs/743230e4/tmp/transfer/` (`align.py`,
  `align_MAP_BASE/BEST.json`, `align_HYB_NATIVE/MAPPED.json`) + `tools/qdh/align.py`: forward/input map (donor→host,
  R² 0.085), return map (host→donor, end-to-end R² 0.101 / 0.58 layer 0), input-fitted map (the hybrid row's).

## The worker that just ran (worker-qdh-hetero) — wedged, killed 26 Dec ~17:20
- Ran **7.5 h, 665k input tokens, 26M reads**, then wedged in a context-overflow loop (231k prompt + 32k max > 262k,
  auto-compaction could not shrink it). Killed. This is the runaway pattern — keep workers lean.
- Its **baby-step-17 work (the D2 record) is UNCOMMITTED** in the tree (`git status`): `record_pack.hpp`,
  `capture_router.hpp`, `row_decode.hpp`, `capture_format.py`, `capture_writer.cpp`, `verify.cpp`, `ds4_model.cu`,
  `capture_router.cu`, `row.cpp`, plus new `tools/qdh/gate/ds4_native_pack.py` and `ds_row_specs.py`.
- Its **status report** (owner-relayed): BS17 DONE = D2 code written+built (donor ring `capture_router.cu/hpp`,
  `take_donor`+`router_drain` in `capture_writer.cpp`, `pack_d2_record` kind 6, donor ring alloc+sample in
  `verify.cpp`, `capture_format` D2=6, DS geometry in `row.cpp`, DS RTR2 recorder in `ds4_model.cu`). BS16 done
  (`native_experts.txt` gen tool+run, both engines built, window A traced: `host_trace.rtr2` 515 MB +
  `ds_trace.rtr2` 420 MB, 20 convs each side). NOW = rewriting DS trace token ids to Qwen ids so `align.py` can pair
  the two recordings (different tokenizers → 0 matches otherwise). BLOCKER = its trace parser chokes on the host
  trace because **RTR1 decode-window records have NO marker field** (`u32 step|u16 layer|u8 nt|u8 k`) mixed into the
  RTR2 file; fixing the parser. Then: align → specs → window B (D+D2 same reply/ord/layer check) → commit → STOP.
- The tangent commits `cf4dda166`/`b0297b93f` (loop detection) and `f3e5fa940` (double slots) are **Claude's**, not
  the worker's.

## The watchdog (already running)
- `/root/.claude/jobs/743230e4/tmp/worker_watchdog.sh` (pid 449417): every 20 min, pings any `worker-*` tmux session
  running > 40 min with a status request. Log `/root/.claude/jobs/743230e4/tmp/worker_watchdog.log`. It is the
  backstop; workers are also told to report at each sub-stage.

## The working method (owner's)
- **One lean task per fresh Pi worker** (`pi --thinking low`), in tmux (`worker-<topic>`), **sequential** (one after
  another). Do not pile steps onto one worker.
- Workers **report at each sub-stage** (`pi-send /dev/pts/0` a one-line note); do not let them go dark for hours.
- Tests needing 8095 down: `with-8095-down` (skill `test-on-8095`). 8095 is production — check `ps` + `GET /health`
  before any test; the owner tested the steer-shape engine 25 Dec ("works like charm") and reverted it.
- Claude (pts/1) is the debugger/builder/tester; take its input with a pinch of salt and verify.

## The tasks — baby steps, one worker each, in order
- **Baby step 17 (IN PROGRESS, WIP uncommitted):** the donor's router state in the capture (the D2 record) — a second
  D stream keyed by the donor, the donor's router top-k per layer on the same tokens/ord/layer as the host's D,
  joined by the per-reply id. Continue from the WIP: fix the trace parser (RTR1 decode-window records have no marker
  field), rewrite DS trace token ids to Qwen ids, align → specs → window B (D+D2 same reply/ord/layer check) → commit.
- **Baby step 18:** the maps translate the donor's D2 into the host's space (forward/input map + router-row map; the
  chooser's donor design, W_r rows from the donor's mapped router rows). Record raw + mapped picks.
- **Baby step 19:** train the engage signal — the chooser learns when to engage the donor's experts from the mapped
  comparison, per layer.
- (Baby step 16 — the donor row `STRATA_QDH_ROW` running beside the host — the worker reported BS16 done: both
  engines built, window A traced. Gate 1 is NOT passed: the mapped donor adds +24/+48 nats, so "does it run", not
  "does it help".)

## Task files / logs
- `/root/.claude/jobs/743230e4/tmp/task_qdh_hetero.txt` (the original task), `task_steer_shape.txt`.
- Logs: `qdh_hetero_25dec.log`, `steer_shape_25dec.log`, `worker_watchdog.log`.
- The fitted steer vector: `/root/.claude/jobs/743230e4/tmp/steer_shape_fit/loop_cvec_dec26.gguf` (39×2048).