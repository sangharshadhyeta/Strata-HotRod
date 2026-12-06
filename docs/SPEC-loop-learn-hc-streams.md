# SPEC: per-stream scalars for the own-loop learner (the 4 hyper-connection streams)

Branch `qwen-loop`, worktree `/home/Projects/Strata-loop`. Build with `bash /root/.claude/jobs/743230e4/tmp/build_loop.sh` (must print
`build exit 0`). Do NOT run the engine on the GPU (the owner runs every test on 8095). Do NOT commit. Default behaviour must stay exactly
as it is when the new switch is off. Do not touch the pass-2 planner work (`docs/SPEC-loop-pass2-planner.md`: the step MoE block, router
kernels, stage timers); this spec changes the own-mode scalars, their kernels, and the learner.

## 1. Background

Qwen3.8-Flash-Next carries HC = 4 residual streams (`g.hc`, from the engine config `hyper_connection.count`). The residual `R_` is
`[T][HC][N]`. The own loop mode (`--loop-adapter own`, `kernels/loop_adapter.hpp`: `loop_own_set`, `loop_workspace_entry`,
`loop_cross_pass_mixer`) has per extra pass `1 + 2*core_len` scalars: an entry gate `g` (R = m_prev + g (anchor - m_prev)) and for each core
step a mixer `dk`, `mp` (R = x + dk x + mp (m_prev - x)). Today each scalar is applied to ALL 4 streams equally. The live learner
(`include/strata/core/loop_learn.hpp`, `Learner`) searches those scalars one at a time with paired windows (A current, B moved by delta),
using the stand-in error E as the only objective, with the stop-probability and draft-acceptance guards.

Claim to check (reported, not proven in this repo): in the gated-residual design one stream becomes a long-range pathway and the others
carry local state. If true the best loop mix differs per stream, and one scalar for all four is a compromise. The learner can find out
without us knowing which stream is which.

## 2. What to build, behind `STRATA_LOOP_STREAMS=1` (default 0: identical to today, same file, same kernels' results bit for bit)

### 2.1 Layout
Per extra pass the learner state becomes `S = 1` (off) or `S = HC` (on) copies of the `1 + 2*core_len` scalars:
`index = ((pass * S + stream) * stride + k)`, `stride = 1 + 2*core_len`. With the switch off `S = 1` and every index is what it is today.
The device array that `loop_own_set` fills grows to `passes * S * stride` floats; the kernels take the stream from the HC index they
already loop over. Stream s with S = 1 reads stream 0's scalars.

### 2.2 Kernels
Make `loop_workspace_entry` and `loop_cross_pass_mixer` read the scalar for the stream they are writing. They already iterate the
`[T][HC][N]` layout, so this should be an index change, not a new pass. With S = 1 the arithmetic and the order of operations must stay the
same as today. Check the CUDA path and the files that mirror it (HIP/Metal/SYCL copies: if a file duplicates the kernel, make the same
index change or fence the new switch to CUDA and say so; do not leave a copy that reads the old layout when S = HC).

### 2.3 Learner: shared first, per-stream offsets second (do not search 4x the scalars blindly)
The search space with S = 4 is ~130 scalars for two passes and each window pair tests one, so a flat search settles in ~4x the windows
(~60k decode windows). Avoid that:
* Phase 1 = exactly today's search with the shared scalars (all streams move together). It settles as now.
* Phase 2 (only with STRATA_LOOP_STREAMS=1, only after phase 1 settled or is loaded settled): per scalar and per stream an OFFSET from the
  shared value, starting at 0, delta0 = 0.02, same paired test, same guards, same sign test, same halving. Effective value of stream s =
  shared + offset_s, clamped to the same range as the shared scalar. Round robin over (scalar, stream); offsets that lost both signs halve.
* Settle rule of phase 2: every offset delta below delta_min or rounds_max rounds with no accepted move; then the existing control
  windows compare learned against identity AND learned-shared-only against learned-per-stream (a new control arm) so that per-stream values
  that do not beat the shared ones are dropped back to 0 (reported in the log).
* `want()`, `device_changes()`, `table()` must expose the effective per-stream values; the table prints one line per (pass, stream, step).

### 2.4 File format
Header version 2 adds `streams` (S) and the phase (1 or 2). Version 1 files still load when S = 1 (phase 1 only). A version-2 file with a
different S is refused with a clear reason (existing refusal path), and an old version-1 reader of a version-2 file must refuse, not
misread. Whole-or-nothing write (tmp + rename) as today.

### 2.5 Logging (the owner reads these to judge the result)
Same `accept/reject/settle/control` line family, with `stream s` added to the param field when S > 1. When phase 2 settles, print the
offset table and one summary line: for each stream the mean absolute offset, so a stream that wants a different mix is visible at once.

## 3. Guards and noise (do not change the meaning of the guards in this task)
Keep the stop guard and the draft-acceptance guard as they are. Report in your hand-back whether, at the config defaults, the acceptance
guard (`acc_margin = 0.02` as a raw difference of two small counts) can plausibly fire by noise alone on `pairs = 24` windows with ~4 drafts
each; the owner's smoke test with pairs = 4 saw it block 39 of 79 candidates. Do NOT change it here; just give the numbers and a proposal.

## 4. Out of scope (queued separately)
Stream-weighted stand-in error, per-stream look-ahead input, per-stream stand-in choice. They need the combine/writing weights per
stream, a different change. Do not start them; if you notice the weights are cheap to read, say where.

## 5. Tests you can run without the GPU
* Extend `build-cuda/lltest/loop_learn_check.cpp` (CPU only): phase 2 recovers a planted per-stream optimum on a synthetic E (shared value
  fine, streams 1 and 3 want +0.1 / -0.1); with identical per-stream optima all offsets end at 0 and are reported dropped; a version-1
  file loads with S = 1; a version-2 file with S = 4 loaded into S = 1 is refused; truncated and wrong-header files are refused.
* STREAMS=0 equivalence: with the switch off, `want()`, `device_changes()` and the saved bytes (apart from none) equal the current
  implementation's on the existing synthetic runs (assert it in the check).
* The engine build passes (`build exit 0`).

## 6. Acceptance for the owner's GPU run (after your hand-back)
1. STREAMS=0: output token-identical to today's own mode with the same saved values.
2. STREAMS=1 with offsets all 0 (fresh phase 2): output token-identical to STREAMS=0.
3. STREAMS=1 after phase 2: the log shows the per-stream table, and the answers are read by hand against the shared-only learned values.

## 7. Hand-back
Files and line ranges changed, which kernels/backends were changed or fenced, the file-format version rules, the noise numbers asked for in
section 3, and what you could not verify without the GPU.
