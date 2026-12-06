# SPEC: why the looped Qwen window is slow (pass 1 +15 ms, pass 2 ~21 ms) and what to try

Branch `qwen-loop`, read-only investigation, 6 Dec. Nothing was built or run. "CONFIRMED" = read in the code (file:line below,
`src/core/verify.cpp` unless a path is given). "GUESS" = consistent with the code and with the measured stage times, but not shown.
The ms figures are estimates, not measurements.

Setup read from the live server's command line and the adapter: `--loop-adapter ckpt_final.safetensors --loop-passes 2`, core layers
16..31, coda 32..39, Qwen 40 layers. Schedule (loop_adapter.cu:1024): prelude 0..15 (pass 0), core 16..31 (pass 0), core again
16..31 (pass 1 = "pass 2"), coda 32..39 (pass 0). So 56 steps.

## 0. What "pass 1" in the stage table is (CONFIRMED)

`stage_later_ = loop_on && pass > 0` (3004, 4274), and the stage bucket is the schedule step's own `pass`. The "pass 1" bucket is
therefore prelude (16 steps) + core first visit (16 steps) + coda (8 steps) = 40 steps, i.e. the same 40 steps as D plus the loop's
extras. "pass 2+" is only the 16 repeated core steps.

Consequence: the extra ~15 ms is not "the core being slower". Prelude layers 0..15 see exactly D's input (the layers before the core
are unchanged), so any slowdown there is overhead or cache state; the coda layers see different hidden states and different weights
(section 1.A).

## 1. Why pass 1 costs ~15 ms more than D

### 1.A The coda has LoRAs and the look-ahead does not know about them (CONFIRMED mechanism, ms GUESS)

* The adapter file has, for each of the 8 coda layers, LoRAs on `linear_attn.in_proj_{a,b,qkv,z}`, `out_proj`, `mlp.gate` (the ROUTER)
  and `shared_expert.{gate,up,down}_proj` (read from the safetensors header: keys `coda.N.*`; json `coda_lora_layers: 8`,
  `lora_moe_router: true`). `LoopAdapter::lora()` (loop_adapter.cu:892) returns them for `pass == 0 && layer in [core_end, core_end+8)`.
  So the coda runs in the "pass 1" bucket and pays for them.
* Router LoRA changes the coda layers' picks (3984-3995: GEMV, `loop_lora_add`, top-10). D's routing in those layers is the base
  router. The expert profile, the cache atlas and the learned/computed predictors were all built for the base router.
* The look-ahead node predicts a target layer with the PLAIN router weights: `w_next->data` at 3885 / 3934 (`bf16_gemv_fp32_mmvf_multi3`
  and the per-dist loop), no `loop_lora_add` for the target step. So for the 8 coda layers (and for the 16 pass-2 core layers) the
  prefetch guesses come from a router that is not the one that decides. Prediction quality drops, more picks miss, and the misses show
  up as exactly what was measured: more cpu-wait (host computes the misses), more plan-wait (bigger plans), more vram-experts (more
  distinct experts per step).
* GUESS: this is the largest single cause, 0-8 ms. It is the only item found that raises cpu-wait, which is where +10 of the 15 ms is.
  To show it: miss/hit counts per bucket (prelude, core-1, coda), see experiment E1.
* A confound to remember: F and D produce different text at temperature 0 (the loop changes outputs), so absolute per-stage times of
  the two runs are not same-token comparable. Prelude layers (same input as D) are the clean control.

### 1.B GPU work the loop adds to coda (and core) steps (CONFIRMED existence, ms GUESS 1.5-3)

Per coda layer, per hook the code runs 2 small kernels (`lora_proj_a_f32_kernel` + `lora_proj_b_add_kernel`, loop_adapter.cu:1329-1332;
cuBLAS SGEMM pair when `n_tok >= kCublasMinTok`, 1324-1327). A GDN coda layer has up to 5 GDN hooks + gate + 3 shared = 9 hooks = ~18
launches. It also switches off fused paths for that step:
* GDN: `has_gdn_l` turns off the side branches and the fused a/b path (3246-3252).
* Router: `has_gate_l` takes the unfused path (GEMV + lora add + top-10) instead of `native_router_gemv_top10_fused` / the LFUSE aux
  GEMV (3984-3995, `w_sgi = nullptr` when `has_gate_l`).
Estimate ~8 layers x ~(1.3 ms pass-2-like cost minus base cost); I put it at 1.5-3 ms, from the pass-2 per-step stage numbers
(router 0.19, gdn 0.21, attn 0.09 ms per step incl. LoRA).

### 1.C Pass-1 bookkeeping for the loop (CONFIRMED, small, 0.5-1.2 ms total)

1. `hits_in_combine` is switched off for the whole run when `loop_keeps(lp_type)` (type 6), 4433: the condition is
   `!(loop_on && loop_keeps(lp_type))`, not "this step is a core layer". Prelude and coda (24 of 40 pass-1 steps) lose the fused
   hit-add combine and pay `moe_hit_add` (4434-4435) as an extra launch plus a parts round trip. Only core layers need whole `parts`
   (the save/restore at 4441-4446 is `l in [core_start, core_end)`).
2. `loop_reuse_save` (4445) copies `parts` [n][10][N] to fp16 for the 16 core steps of pass 1; `loop_pick_save` (4034,
   `if (lp_first) loop_pick_save`) and `loop_pick_mark` (4133) are small kernels on the 16 core steps.
3. The one-step host bound `wait_flag_ge(m_flag_, (sidx-1)*G+grp+1)` (4160) is not guarded by `lp_later`: it runs in every `pre` of a
   `dpl` window including all 40 pass-1 steps. For a step whose predecessor was not skipped, `post(sidx-1)` already waited for flag C in
   stream order, so this is a redundant spin kernel (3-6 us each, GUESS) in the graph: ~0.2 ms.
4. `side_mixer_mode` is forced to 0 with the loop (2860) and `fuse_head_gr` is `!loop_on` (4266): both are opt-in env features
   (default 0), so no default loss. Not a cause.

### 1.D Candidates I could not support from the code

* Host backlog from the 16 pass-2 steps delaying the coda: REJECTED by the numbers. The pass-2 plan-wait + cpu-wait are 2.2 + 1.2 ms,
  i.e. the host keeps up with 16 doorbells; the 4160 bound would put any lag into the `door` bucket (stage timers: `kStDoor`), which
  the report did not list. Check the `door`/`other` columns of pass 2 to close this.
* Swap-round demand counting double counting pass 2: NOT the case, `slot_count = loop_counts_step(pass)` (4080) and
  `expert_dispatch_set_counting(loop_counts_step(...))` (8216) count pass 0 only (unless STRATA_LOOP_SLOTS=1).
* Pass-2 doorbells staling the host's read-ahead: `FileExpertSource::route_layer` (expert_source.cpp:3266) bumps `io_win_` when a layer
  number goes down, i.e. at the pass-1 to pass-2 turn. With `io_edf_` the queued guesses of the old window are dropped (1050-1054) and
  guesses whose layer is `<= cur` are dropped. At that turn the queued guesses are the look-ahead targets of the core's first layers
  (already routed numbers), so the loss is a few guesses for steps that are cheap anyway. Coda guesses are created later. LOW, GUESS.
* A second visit of a layer by the host `take()`/ring (7214): pass 2 serves from the resident set; no evidence of a cost.
* CUDA graph size (56 steps vs 40): launch cost is per node, already in the numbers above.

## 2. Pass 2 (~21 ms for 16 steps, ~1.3 ms per step): what could be removed, fused or overlapped

Measured per window: plan-wait 2.2, vram-experts 3.3, router 3.1, hc-read 4.1, gdn 3.4, attn 1.5, ffn-read 1.0, cpu-wait 1.2, rest ~1.
Already done and confirmed in the code: the device plan (loop_dplan_, 2713, `dpl` 2973, `resident_plan` + `_or` waits 4157-4175 and
4275/4357-4412), reused picks neutral for the plan (`loop_reuse_encode` 4153), no counting. So the host round trip is already skipped
when everything is resident.

Marked R = result-identical (bitwise), C = result-changing (or only in timing/residency).

| # | Idea | where | R/C | est ms/window | effort |
|---|------|-------|-----|---------------|--------|
| P1 | Skip the look-ahead node for targets that are later-pass steps (their experts were just used: pass-2 steps target `sidx+1,+2,+4`; only the last 4 steps of pass 2 aim at coda layers and the last 4 of pass 1 at pass-2 layers). The node = one multi3 GEMV (3 routers, ~8 MB) + select + (la learner) per step, inline on `cs` by default (`la_on_stream` needs STRATA_LOOKAHEAD_GPU_STREAM=1). | 3832-3836 (`la_gpu`), 3860-3874 (targets, `tgt_later` already computed), 4039 (call site) | prefetch only: tokens identical when everything hits, residency (so stand-ins) can differ, so C | 0.6-1.2 | small |
| P2 | Same node for kept steps: set STRATA_LOOKAHEAD_GPU_STREAM=1 (existing flag) so the node runs on `la_cs_` beside the layer | 3823-3836, 4228-4236 | R for tokens (prefetch ordering only) | 0.5-1 on pass 2, also helps pass 1 | none (env) |
| P3 | Batch the LoRA-A GEMVs that share an input into one launch: qkv, z, a, b read the same `xm`; shared gate and up read the same input. Concatenate the A matrices at load (rank 16 x 4 = 64 blocks) and merge the B-side adds into one grouped launch. Each output element is still one block's dot product. | loop_adapter.cu:1305-1335, load at ~800-840; callers 3246-3300, 3984, shared expert | R if the A kernel's per-row reduction is row-independent (it is: grid = rank x nt, 256 threads, 1329) - verify with a bitwise test | 1-1.5 on pass 2, 0.4 on the coda | medium |
| P4 | Fuse `loop_pick_count` + `loop_reuse_mark` + `loop_reuse_encode` + `resident_plan` (4 launches per later step) into the route-post kernel or into one small kernel | 4035-4037, 4155-4170, native_router.cu route_post | R | 0.3-0.5 | medium |
| P5 | One fused wait+copy for the skippable plan: `wait_flag_ge_or(A)` + `copy_i32_from_mapped_unless` is 2 launches, then `_or(B)` and `_or(C)` + `copy_or_zero...` 3 more: 5 tiny launches per step. A skip-aware fused kernel (like the existing `wait_copy_i32_from_mapped` for the non-device-plan path, 4376) makes it 2. | 4357-4412, verify_kernels.cu:1564 | R | 0.4-0.8 (plan-wait 2.2 is ~0.14 ms per step for a skipped step: mostly launch latency) | medium |
| P6 | Skip `loop_plan_count` outside the stage-timer runs (it is a device counter launched on every later step, 4169-4172, runs even without STRATA_DECODE_STAGE_TIMERS) | 4169-4172 | R | 0.1-0.2 | tiny |
| P7 | Router LoRA on a side branch: `loop_lora_add` into logits needs the plain GEMV output, so only the A-GEMV (xm to rank 16) can run beside the router GEMV and the add after. Fold the A-GEMV into P3's merged launch instead. | 3984-3995 | R | 0.2 | covered by P3 |
| P8 | Prefetch/atlas for the core in pass 2: nothing to fetch (resident). No change. | | | 0 | |
| P9 | hc-read 4.1 ms (2 reads per step, ~0.13 ms each, latency-bound GEMVs on 10240-wide HC state): the fused gr read already exists (`fused_gr_read_multi`); only the unfused path with a pending write from the previous step differs. Nothing to skip: it is needed for the result. A deeper change (keep HC state in a layout that avoids the pending write) is a rewrite. | 3140-3200 | R | up to 1 | large, low priority |
| P10 | Skip `loop_workspace_entry` / cross-pass mixer? They are needed (`run_workspace_entry`, `run_cross_pass_mixer`, 3050-3056); not skippable. | | | 0 | |
| P11 | Pass 2 `vram-experts` 3.3 ms: only new (non-reused) picks are computed; setting pass-2 new picks to stand-in saved only 1.2 ms (measured), so the remaining 3.3 is mostly launch + the dense-per-step grouped GEMM tail, not expert count. Merging pass-2's n_tok-row window into fewer groups is already the case (one launch). | 4350 `grouped` | R | 0 | |

Things that cannot overlap (data dependence): pass 2 step i needs step i-1's residual, so the step chain itself (hc-read, attn/gdn,
router, experts, combine) is serial; only the side work (look-ahead, shared expert, LoRA-A, bookkeeping, the host's own doorbell
processing) can be taken off the chain.

## 3. Ranking (expected ms per window, effort) and the first experiments

Order: first measure to find where the 15 ms is, then fix the largest.

| rank | item | est ms | confidence | effort |
|------|------|--------|-----------|--------|
| 1 | E1: look-ahead applies the target step's router LoRA (fixes the coda + pass-2 prediction mismatch) | 0-8 (pass 1 cpu-wait/plan-wait/vram) | GUESS | small |
| 2 | E2: STRATA_LOOKAHEAD_GPU_STREAM=1 + skip later-pass-target look-ahead (P2 + P1) | 1-2 | partly CONFIRMED (node runs inline on `cs`) | none / small |
| 3 | E3: merge LoRA-A launches (P3) plus the combine fusion fix (below) | 1.5-2 | CONFIRMED launches, ms GUESS | medium |
| 4 | P5, P4, P6 launch trimming | 0.8-1.5 together | GUESS | medium |
| 5 | `hits_in_combine` per core layer only; 4160 bound only for a step whose predecessor can skip | 0.5-1 | CONFIRMED code, ms GUESS | tiny |

A measuring step comes before all of them (E0), cheap and print-only.

### E0 - split the pass-1 bucket (print only; do this first)
* Flag `STRATA_STAGE_SPLIT=1` (default off). `stage_later_` becomes a 2-bit set index: 0 prelude, 1 core-first, 2 core-later, 3 coda
  (from the step's layer and pass vs `core_start/core_end`); the existing kStLater bit at 1073 / the print at 1034 and 1102 grow to four
  rows. Default output line unchanged. Also print the `door` and `other` columns of pass 2.
* What it decides: if prelude cpu-wait equals D's, the extra is in coda (1.A/1.B); if prelude is already slower, it is cache state or
  host. Existing counters (`lp_cnt_`, `sink_.cpu_jobs`, `d.cache_hits` in expert_source.cpp:7405) give hits per step; add hit and miss
  counts to the same split (device `loop_plan_count` already has the pattern).

### E1 - router LoRA in the look-ahead (flag `STRATA_LOOP_LA_LORA=1`, default off, default tokens identical)
* In `lookahead_node` (3860-3920), after the multi3 GEMV (and in the per-dist loop after `bf16_gemv_fp32_mmvf_multi`), for each target
  `di` whose schedule step `loop_plan[sidx + dist]` has `loop_adapter().has_lora(pass_t, tgt, LoopTarget::kMoeGate)`, call
  `loop_lora_add(mixed_ + tb*N, N, route_pred_logits_at(route_pred_slot(dist)), NE, pass_t, tgt, kMoeGate, n, s)` before
  `route_pred_select`. Row stride of the slot buffer is NE (the multi3 call uses ldc `8*NE` per slot). Needs the LoRA scratch
  `d_lora_tmp` not to be in use by `cs` at the same time when the node is on a side stream (use `d_sh_lora_tmp` for the side stream
  variant, as the shared expert does).
* Why default-identical: the prediction only feeds prefetch; with the flag off nothing changes. With it on, tokens match unless
  residency changes (it is a prefetch).
* Pass criterion: coda cpu-wait and vram-experts fall; prefetch hit rate per bucket from E0 rises. If it does nothing, 1.A is wrong and
  the 15 ms is 1.B plus unexplained.

### E2 - take the look-ahead off the chain where it is not needed (flags: existing STRATA_LOOKAHEAD_GPU_STREAM=1; new `STRATA_LOOP_LA_SKIP=1`)
* Step 1 needs no code: run STRATA_LOOKAHEAD_GPU_STREAM=1 and compare router stage in both buckets (the `la_cs_` path at 4228-4236
  already joins once per window). Note STRATA_LA_LEARN windows keep the node on `cs` (`!la_learn_win`).
* Step 2 (small code): in `lookahead_node`, skip a target whose schedule step is a later pass step and whose experts are all resident at the
  time (no: use the static rule `tgt_later`, already computed at 3873), except the last-4 steps of pass 2 which aim at the coda.
  Default off, so default identical.

### E3 - fusion fix for the combine (flag `STRATA_LOOP_COMBINE_FUSE=1`, default off)
* `hits_in_combine` (4433): replace `!(loop_on && loop_keeps(lp_type))` by `!(loop_on && loop_keeps(lp_type) && l in core)`. Default
  keeps the old condition. If the fused combine is bitwise equal to hit-add then combine (its own comment says so: 143-amdk), tokens
  are identical either way; the A/B must check that on the 3 prompts at temperature 0 before it becomes default.
* Same gate for the 4160 bound: guard `if (dpl && sidx >= 1 && loop_plan[sidx-1].pass > 0)`, i.e. wait only when the previous step may
  have skipped (a step with `dplan_s` false has already waited in `post`). Pass 0 steps never skip, so no skipped predecessor.
  Tokens identical by construction.

## 4. Summary (10 lines)

1. "Pass 1" = prelude + core-first + coda (40 steps); +15 ms is spread over the coda and loop bookkeeping, not "the core slower". CONFIRMED.
2. Coda layers carry 9 LoRA hooks each, including the ROUTER, and the coda router picks differ from the base router. CONFIRMED.
3. Look-ahead predicts with the plain router (no LoRA) for coda and pass-2 targets, so prefetch quality falls there. CONFIRMED in code; its cost 0-8 ms is a GUESS, and it is the only candidate that explains +10 ms cpu-wait.
4. Coda LoRA compute and lost fusions (unfused router, no fused a/b): ~1.5-3 ms (hooks CONFIRMED, ms GUESS).
5. Loop bookkeeping in pass 1: `hits_in_combine` off for all 40 steps, redundant 4160 wait, record copies: 0.5-1.2 ms (CONFIRMED code, ms GUESS).
6. Host backlog from pass 2, swap-round double counting, io window bump: rejected or low (counting is pass 0 only, 4080/8216).
7. Pass 2 is mostly launch-latency bound (~1.3 ms per step, ~18 LoRA launches + 5 plan/wait launches + look-ahead per step); the device plan already skips the host.
8. Best pass-2 savings: LoRA-A merge (1-1.5 ms, R), look-ahead off the chain (0.6-1.2 ms, prefetch-only), plan wait/copy fusion (0.4-0.8 ms, R), kernel merges (0.3-0.5 ms, R).
9. Order: E0 (print-only split, minutes) then E1 (look-ahead router LoRA) then E2/E3; expected total 3-10 ms of the 38 ms gap, not enough alone to reach D's 22 tok/s.
10. Not found: any single big GPU-side cost in pass 1; if E0 shows the prelude is already slower than D, the cause is host/cache state and this spec's GPU items are not the lever.
