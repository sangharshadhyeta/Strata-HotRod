# SPEC: later-pass steps of the looped Qwen must not wait for the host when they need nothing from it

Branch `qwen-loop`, worktree `/home/Projects/hotrod/Strata-loop`. Build with `bash /root/.claude/jobs/743230e4/tmp/build_loop.sh` (must print
`build exit 0`). Do NOT run the engine on the GPU (8095 is the user's server; the owner runs every test). Do NOT commit. Do NOT touch
`include/strata/core/loop_learn.hpp` or the learner section of `verify.cpp` (lines ~1237-1514) - another change lives there.

## 1. The problem (measured, 6 Dec, 3-question harness, Qwen IQ3_S, RTX 3060)

Per-window decode stage times (ms, `STRATA_DECODE_STAGE_TIMERS=1`):

| stage        | default (no loop) | loop type 6 own | type 6 + STRATA_VERIFY_DEVICE_PLAN=1 |
|--------------|------------------:|----------------:|-------------------------------------:|
| plan-wait    | 4.96              | 11.26           | 6.43                                 |
| vram-experts | 30.57             | 36.04           | 17.92                                |
| pcie-experts | 1.78              | 2.12            | 7.81                                 |
| cpu-wait     | 56.57             | 62.46           | 74.45                                |
| rows+combine | 0.77              | 1.34            | 5.01                                 |
| attn+gdn+router+reads | ~29      | ~39             | ~39                                  |
| **sum**      | **127.9**         | **156.5**       | **154.9**                            |

Type 6 costs +28.6 ms per window. About +10 ms is the repeated core layers (unavoidable compute). The rest is waiting: every later-pass
step still does the host round trip (plan wait A, PCIe wait B, CPU-rows wait C) even when it needs nothing from the host. The device
plan (E-6) changed the labels but not the total, so it very probably almost never skips in the later pass (not yet counted - step 1).

## 2. How the waits work today (read these first)

* `src/core/verify.cpp` ~4540-4830 (the per-step MoE block): after the router, `resident_plan(...)` (only with `device_plan_`) writes a plan
  on the device and sets `skip_[grp]` when EVERY routed id is resident in the device table `hits_.d_res`. Then
  `wait_flag_ge_or(m_flagA_/m_flagB_/m_flag_, ring, skip_ + grp)` returns at once when skipped, else spins until the host pool publishes
  flag A (the plan), flag B (PCIe share), flag C (the CPU's rows). The doorbell is rung either way and the host pool still processes the
  step (reads ids, makes its own plan, runs CPU jobs only for misses). `ring = sidx*G + grp + 1` is monotonic.
* `device_plan_` is set only by `STRATA_VERIFY_DEVICE_PLAN=1` and not with `always_publish_` (verify.cpp ~3140).
* Loop picks: `LoopPick` (include/strata/kernels/loop_adapter.hpp) is applied inside the router kernels
  (`src/kernels/cuda/native_router.cu` ~561-628, prefill twin `src/prefill/kernels.cu` ~1918-1948). Type 4/6 `lp.reuse`: a later-pass pick
  that pass 1 served REAL keeps its id and its output is restored from `lp_rec_` at the combine (`lp_ru`/`lp_rc` in the step setup,
  verify.cpp ~3425-3450). Type 6 `sub_stay`: a pass-1 stand-in pick takes a stand-in again.
* Loop schedule: `build_loop_schedule` gives a list of `LoopStep (layer, pass)`; pass 0 is the first visit, pass > 0 the later passes.

## 3. Hypothesis to confirm or reject BEFORE building (step 1)

H1. A reused real pick keeps its (possibly non-resident) expert id in `ids_`. `resident_plan` then sees a miss, `skip` stays 0, the host
makes a plan and a CPU job for an output that the combine throws away (it is restored from `lp_rec_`). If true, the later pass pays a
full host round trip and CPU compute for nothing, and the device plan cannot skip.
H2. Even with H1 fixed, later-pass steps that DO need an exact miss (type 1, 2, 3, budget-bound type 6 without STRATA_LOOP_P2_OPEN)
must keep waiting. The skip is therefore decided per step from the actual ids on the device. It must not be keyed to a setting.

## 4. Work

### Step 1 - measure (no behaviour change; default path byte-identical)
a. Split the stage timers by pass: when the loop is on, accumulate every stage (`stage_mark`) into two sets, pass 0 and pass > 0, and print
   both in the existing `strata decode stages` line family (`... pass1 ...` / `... pass2+ ...`). Loop off: the output line is unchanged.
b. Count, per pass: steps run, steps skipped by the device plan, steps where the host made a CPU job, and picks that were reused real
   picks whose id is not resident at plan time (the H1 count). Read the counters on the existing stage-timer print path (no new per-step
   host sync on the decode path: use the existing mapped counters or device counters read at the print).

### Step 2 - device plan for later-pass steps, setting-independent
a. Enable the device planning (`resident_plan` + the three `_or` waits) for loop later-pass steps whenever the loop is on, even without
   `STRATA_VERIFY_DEVICE_PLAN`. First-pass steps and loop-off runs stay exactly as today. (Allocate `skip_` and `slot_off_d_` when the loop is
   on; the existing allocation block is ~3151-3160.)
b. H1 fix, only if step 1 confirms it: a reused real pick must not reach the plan as a miss. Mark it in the router kernel (weight 0 /
   id neutralised / flagged) so that it is neither planned nor sent to the CPU, while its output is still restored at the combine from
   `lp_rec_` exactly as today. Same for the prefill twin if it shares the rule.
c. The skip stays a per-step device decision: a step with a true exact miss (no resident copy, not reused) must take the old path
   (wait A, B, C). With loop type 1/2/3/5 or a budget-bound type 6 that will be most later-pass steps, and that is correct.

### Step 3 - safety the agent must check and report (read the code, do not assume)
* Back-pressure. With skipped steps the GPU can run ahead of the host pool by many steps (16 later-pass steps in a row). Show what bounds
  the lead (ring slots, `m_seq_`, staging reuse per group) and that no mapped buffer (`m_plan_`, `m_ids_`, `m_x_`, `m_w_`, `m_ymiss_`) is
  rewritten by a later doorbell before the host has read the earlier one. If a bound is missing, add one that costs nothing when the host is
  keeping up (e.g. wait only when the lead exceeds the number of slots).
* Residency-table lag. The comment at ~3138 says the device table may lag the host's. State when it can lag within one window and make sure
  a stale `d_res` can only cause a needless wait, never a skipped miss (a pick that is not resident on the device must never be planned as
  resident).
* The host side must tolerate steps with no job and no plan consumer (the same as E-6 today).

## 5. Acceptance (what the owner will run; make sure it can pass)
1. Loop off, default settings: engine output token-identical and the stage line unchanged.
2. Loop type 6 own, temp 0, same prompt, before vs after: output token-IDENTICAL (the skip is exact), and in the stage line pass2+ plan-wait
   and cpu-wait clearly lower. With `STRATA_LOOP_P2_OPEN=1` the later-pass skip rate should be high; without it, the counters must show
   the steps that needed exact work kept waiting.
3. Loop type 1 (every later pick exact): steps with misses still wait; outputs identical.
4. `build exit 0`, no new warnings in the files touched.

## 6. Report back
Counter values are the owner's to produce; you report: what you changed (files, line ranges), the answer to H1 from the code (with the
lines that show it), what bounds the host lead, and any risk you could not close.
