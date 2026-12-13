# Router controller: what the engine already has (notes, 14 Dec 2026)

Branch `qdh-controller`, worktree `/home/Projects/Strata-qdh-ctl`. Read-only survey plus the first stateful-router step.
Every claim is marked **READ (file:line)** (I opened the code) or **INFERRED** (from a comment, a doc or the data flow; not
checked by running). Nothing here was built or run: no build, no GPU, no 8095 (METHOD §0 rule 7).

Owner's change of direction (14 Dec, mid-task): no mechanical controller with thresholds and hand-set actions. The
router itself carries a state, and what it does with that state is learned. Parts A-D below are the survey that the
design rests on; E and F are the learned-terms and state survey; Part 2 of the task (stateful term) is in §G.

---

## A. Existing control channels (between windows, no re-capture)

Each channel is a host-written value that the device reads at each launch (graph-safe) or a host-side global read by the
dispatch on the CPU. "Granularity" = how often the value can change.

| Channel | How it is set | Granularity | Read on device / host | Safe to change per window? |
| --- | --- | --- | --- | --- |
| **Fragile hold bitmask** (`route_fragile_hold`, `route_fragile_rows`, `route_fragile_control`) | host-mapped `uint32` `g_frag_ctrl_host`, written by `route_fragile_hold(bits)` (native_router.cu:1456-1467; header native_router.hpp:276-285) | row (bit r for rows 0-31; 0xFFFFFFFF holds all) | `fragile_held()` native_router.cu:488-492, read at each launch in `route_resident_k` (line 1214, mask kernel) and the stand-in stage `route_post` (line 642: `!fctl` gate on the stand-in loop at 652) | **yes**. A held row keeps the router's own picks: no stand-in move, no mask move, row_shift 0. |
| Control windows, fragile | `route_fragile_ctrl_next` (verify.cpp ~8675) writes the flag before each window; cleared in `route_window_done` (verify.cpp ~8697) | window | same flag as above (`route_fragile_control` = hold all or none, native_router.cu:1467) | yes, but it is the **same register** as the hold: a caller that sets all-ones must do it after `route_fragile_ctrl_next` in the same window-begin, or the write is lost (verify.cpp ~9000-9002 order) |
| **Mask control window** (`STRATA_MASK_CTRL`, `route_mask_control`) | `route_window_control` (include/strata/core/route_control.hpp:60-70) decides; `route_mask_control(wc.mask)` at verify.cpp:9002; `mask_ctrl_on()` verify.cpp:195-197 (default on) | window | host int `g_mask_ctrl_host`, native_router.cu:1428-1432; read in `route_mask_warp` (ctrl != nullptr check at native_router.cu:1214) | **yes**. The window is then a no-mask window (masked picks counted, nothing moved). It is gated by `mask_learn_active()` (verify.cpp:8999), so it is only live with the mask learner. |
| **RouteCfg host-mapped fields** (lo, hi, margin, edge, repl_gap, want_lo, maxrank, bias, wmax, budget, budget_tail, ne, k, bmult[256]) | `route_cfg_init` (native_router.hpp:124 area; struct at native_router.hpp:92-112); between windows: `route_cfg_set_floor` (`route_cfg_set_floor`, header), `route_cfg_set_budgets(low, tail)` (native_router.cu:965; called verify.cpp:9019 and :9110), `route_cfg_set_budget`, `route_cfg_set_layer_budget_mult` (STRATA_LAYER_SUB, verify.cpp:8988-8993) | window (budgets, mults, floor) | host-mapped struct read at each launch | **yes** for budget / budget_tail / bmult / floor. Not for ne, k (compile-time instance, see below). `lo`, `hi`, `margin`, `edge` are set at init (`route_cfg_init` "before graph capture", header). |
| **Per-request brake** (`req_b`, `route_brake_grow`, `route_budget_begin`) | verify.cpp ~385-387 (req_b = s[c]*auto_b), brake every `kBrakeWindows` at verify.cpp:9010 (`++c.req_wins % kBrakeWindows == 0`) | request, changed between windows | feeds `route_cfg_set_budgets` at verify.cpp:9019 | **yes**, this is the existing per-request, between-window policy. |
| **Tail skip** (host side, not a device flag) | `tail_skip_rank()` / `set_tail_skip_rank` (expert_source.cpp:6128-6137, atomic `g_tail_skip_rank`); `tail_weight()` / `set_tail_weight` (expert_source.cpp:6160-6172, atomic); `tail_weight_from` (expert_source.cpp:6174, 7114) | process global, set at serve start (generate.cpp:12151-12195), request override `tail_weight=<tau>` (generate.cpp:15857) | read by the CPU dispatch per layer (expert_source.cpp:7807-7813: `tail_rank`, `tail_w`, `tail_w_from`; decision at 7838-7842: `cut`, `tail`, `wtail`) | **yes, technically**: the dispatch reads the atomics on every call (not in a captured graph; CPU expert path). Turning it off for a window = store 0 to both atomics and restore after (`tail_weight()` is also the `tau` passed to `layer_live_refresh`, expert_source.cpp:7521, so a 0 store has a side effect there: **INFERRED risk**, must be guarded). The look-ahead's own tail read is a separate channel (`la_tail_skip_from`, expert_source.hpp:291-296). |
| **Loop-adapter overrides** (`LoopPick`: `lp.pin`, `lp.reuse`, `lp.sub_stay`, `lp.orig`) | `loop_pick_save` / `loop_pick_mark` (native_router.cu:1655-1663) | pass (per visit) | read in route kernels: pin at native_router.cu:~592 (`loop_pin_row`), `loop_pick_status` in the mask (1218-1222) and stand-in loops (line ~645) | per pass, already per-window data. Shows the pattern "a per-pass record that the router reads back". |
| Live layer thresholds (`layer_live_refresh`) | host solve every 64 windows (expert_source.cpp:7521, comment ~7101-7105) | window (every 64) | CPU dispatch (expert_source.cpp:7811 `tail_weight_layer_mult`) | yes (host). |

**What fixes the number of experts per token (READ):** the routers are templates on the top-k `K`. `with_route_k`
(native_router.cu:943-948) instantiates only K = 8 and K = 10; any other k throws. `route_cfg_set_experts(n, k)`
(native_router.hpp; native_router.cu:929, 935-938) must be called once before any launch. Each token's row therefore has
exactly K output ids in every kernel (`ids[t*K + r]`, `route_warp_topk` native_router.cu:177-200 writes K picks). The
stand-in stage replaces a pick in place (`id[r] = ...`); it never adds one. So **the count per token is fixed by the
compiled instance**; the only thing that can change the set is the selection score. Changing K needs a new instance
(a new capture).

**Between windows, no re-capture:** the flag/config values above. **Not** between windows: `ne`, `k`, the kernel
variant, and anything baked into the graph (the flag's device alias is allocated before capture; verify.cpp:3477,
`route_fragile_control_alloc` "before any graph capture" per native_router.cu:1433-1436).

---

## B. Signals available on the host between windows

| Signal | Where | Cost to read | Exists with stand-ins ON? |
| --- | --- | --- | --- |
| **Draft acceptance per window** `a` (accepted drafts) | generate.cpp:19520-19563 (`draft_accepted += a`, `count_draft_positions`), the other path at generate.cpp:18937 | free: host compare of `window[a+1]` with `outv[a]` (host arrays) | yes (acceptance is about tokens, not routes) |
| **Committed tokens** | generate.cpp:19543-19570 (`consumed.push_back(window[i])`, `produced_n`) | free (host) | yes |
| **Router picks, served (after stand-ins)** `h_ids_` | mapped host buffer, `mapped(T*K*4, &h_ids_, &m_ids_)` verify.cpp:3783; written on the device per layer by the route kernels (`m_ids_` at verify.cpp:5882-5899); read by the host at the CPU-expert call `pool(... h_ids_ + tb*K ...)` at verify.cpp:7947 and 10963 | free (mapped, no copy), but **overwritten per layer**: after a window only the last layer's ids survive | yes: these are the served picks |
| **Router's own picks (before stand-ins)** | `lrn_rec_` per row, 4 ints (verify.cpp:2825 memset, :2874 memcpy to host, :3924 allocated); `sub.orig` (verify.cpp ~5820-5846); `rows[t*K+r]` in the route kernel (native_router.cu ~591-592, SPEC 13.40: "kept per ROW of the window", written when the caller passes `rows`); `lp.orig` | `lrn_rec_` costs one `cudaMemcpy` per row, and only with the stand-in learner on (verify.cpp:2874) | yes, but only through these side buffers; the trace does **not** hold them |
| **STRATA_ROUTER_TRACE** | records the `ids` passed to `expert_pool_dispatch_multi` (expert_source.cpp:7520: `router_trace_write(d.layers, x_f, ids, ...)`). That is `h_ids_`, i.e. **the served picks** | measurement only; a write per layer per window to a file | **with stand-ins ON it records the stand-in-substituted picks, not the router's own** (INFERRED from the data flow, consistent with the requirement written in the comment at expert_source.cpp:7122: "Run with the stand-ins OFF so `ids` are the model's own top-k"). The comment is the only enforcement. |
| **Row shift / cap refusals** | `row_shift` (device, `route_fragile_shifts`), `route_shift_cap_read` (native_router.hpp ~287-291); generate.cpp:19470-19475 reads `fr_shift` on the host when the fragile re-check runs | a small host copy, only when `STRATA_FRAGILE_RECHECK` is on | only in the re-check path |
| **Cache hit counters** | `hits_.d_res` (device residency table, verify.cpp:5769); the request stats line; the owner's measured 98.9% vs 95.8% (FEATURES/METHOD notes) | the hit counter is read at the request's stats line, not per window (INFERRED from the owner's numbers) | yes |
| **Route want counter** (cumulative usage) | `want[id[r]] += 1 or want_lo` (native_router.cu ~586-588), per layer slice | device, cumulative over the process | yes |
| **Mask cost counter** (SSD demand) | `route_mask_cost_read` (native_router.hpp; cost + layer*ne, native_router.cu ~1258) | read between requests | yes |
| **Finish reason** | the DONE line `<finish>` = stop / length / cancel / nonfinite (generate.cpp:9339 comment; line at 19903) | free | yes |

**Gap for the controller's route signal:** the per-window route as a whole (all layers) is not on the host at any one
time. The cheapest honest source is the CPU dispatch's own read of `h_ids_` (verify.cpp:7947, 10963), which already
happens once per layer per window. A hash of the layer's ids added there is host arithmetic on memory the dispatch
already reads (not a CUDA call). Whether that counts as a "host call inside a window" (issue #31, METHOD §0 rule 5) is
the owner's call: the alternative is a device reduction kernel writing one u64 per window to mapped memory (not built).

---

## C. Existing schedulers that already act as small controllers

1. **Per-request brake + req_b** (verify.cpp ~385-387, route_brake_grow at 9010, budgets set at 9019): changes the stand-in
   budget between windows per request, on the quality veto. **Natural home for "a per-request policy that changes between
   windows".** It already has per-request state (`c.req_b`, `c.req_brakes`, `c.req_wins`), per-window timing, and writes
   through the existing setter. READ.
2. **`route_budget_window`** (verify.hpp:294-298; body in verify.cpp ~8640-9120): the one per-window entry point. Sets
   layer multipliers (8985-8995), the fragile flag (9000), the mask flag (9002), budgets (9019/9110), tail-read mode
   (`la_tail_skip_update`). Every per-window actuator already passes through here. READ.
3. **Test rotation** (`tune_steps.hpp:19`: "budget -> mask -> cap -> prefetch -> k -> budget"): chooses which *tuner test*
   runs next, not what a window does. It is a scheduler of experiments, not a per-window controller. READ.
4. **Settle / wake of the layer thresholds** (`layer_live_refresh`, expert_source.cpp:7521, every 64 windows; the
   `layer_earn` mode at generate.cpp:12176-12180): host, per process, not per request. READ.
5. **Server loop detectors** (serve/server.py, all act on text after the fact, per reply):
   - `REPEAT_STOP_TOKENS = 256` (server.py:158): one token repeated 256 times in a row ends the reply (id equality). Used at
     server.py:3909 and 8375.
   - `reasoning_repeat_coverage` (server.py:178): word-level passages seen 3 times in the reasoning (text pattern; outside
     the engine, not usable as a route signal).
   - `reasoning_loop_recovery` (server.py:167 doc, 3907 default False, 5333 use): "recover" goes on from the same output.
   - `reasoning_close_retry` (server.py:162 doc, 3832 default False, 5465 use).
   All four are per reply and after the fact; none can change a window.

**Answer for C:** the natural home is the **per-request brake path in `route_budget_window`** (item 1-2): it is the only
place in the engine that already runs once per window with per-request state and writes a router actuator. The server
detectors are the wrong home (text, after the reply).

---

## D. Measurement plan with existing recorders only

Goal: see **when the route becomes periodic relative to the text** on the reproducible case (one panel question on the
Qwen3.8 config; the owner's loop case, see METHOD §3c). No run in this task (8095 hands-off, memory rule).

Leg 1 (the router's own route): `STRATA_ROUTER_TRACE=<file>` with `STRATA_ROUTER_TRACE_PREFILL=1` and **stand-ins off**
(no `STRATA_ROUTE_RESIDENT`), through `tools/predictor/trace_run.py` (which sets exactly this, lines 1-43). Read the file
with `tools/predictor/trace_reader.py` (RTR2). Token records (`router_trace_tokens`, expert_source.cpp:7293; format at
7122-7124) give each window's token ids next to its picks, so the cycle start can be read off as the first window whose
picks repeat with the text repeating. **Caveat:** the loop was measured with stand-ins on and the weight limit off
(METHOD §3c); with stand-ins off the question may not loop at all. Leg 1 answers "does the router's own route cycle".

Leg 2 (the served route, the signal the controller would see): the same question, the same trace, **stand-ins on**.
The trace then holds the served picks (B, above), which is the route whose experts run. Read it the same way. Leg 2 is
the one that matters for the controller, because it is the route the experts actually compute.

Leg 3 (for the router's own picks with stand-ins on): needs `lrn_rec_` / `sub.orig`, which the trace does not write.
A new small recorder would be needed. **Not built.**

Analysis: periodicity (a period p with the last R*p windows repeating) computed offline from the trace's per-window
pick sets by id equality. Not written in this task (the owner changed the direction, and the detector is only useful
as a measurement once a trace exists).

---

## E. Learned or external terms that already enter the router's decision

| Term | Input | Output | Trained how / stored where | Changes the router's actual picks? |
| --- | --- | --- | --- | --- |
| **Route prior** (`STRATA_ROUTE_PRIOR=lambda`, default 0) | the router's logits and the residency table `res` (device, verify.cpp:5768-5771) | a selection bonus of `lambda` for resident experts; weights are the unbiased softmax (route_prior.cu:34-60) | **not learned**: a constant lambda. Off by default. | **Yes** (selection), when set. |
| **CCE router bias** (`STRATA_ROUTE_BIAS=beta` -> `bias = ln(1+beta)`, verify.cpp:601-602; `RouteCfg.bias` native_router.hpp:103) | logits and residency | `bias` added to resident logits before the top-k (native_router.cu:600-612); weights from the unbiased logits | **not learned**: a constant | **Yes** (selection). The template for "selection score differs from weight score". |
| **Group bonus** (`g_grp_bonus`, native_router.cu:462, set at 911; applied at 672) | latent-pack group labels `g_grp_labels` | a bonus on a same-group candidate in the **stand-in** choice only (`gbonus` at 672), not the router's own top-k | constant (`route_group_set`, native_router.hpp) | Only the stand-in candidate, i.e. a served pick, not the router's own selection. |
| **Mask** (`STRATA_MASK=learn`, `route_mask_update`, `route_mask_warp` native_router.cu:1176, `route_mask_k` 1314) | per (layer, expert): harm = KL of exact vs first pass, per exposure (PLAN §3a row 7) | a per-(layer,expert) flag 0/1/2 (level 2 "moves at every rank") that moves picks off a masked expert | **learned** from the whole model's divergence through the flip re-check; stored in `mask-learn-<id>.bin`; the table is host-side and pushed with `route_mask_update` (native_router.hpp) | **Yes**: the only learned term that moves the router's served picks. Needs the re-check (off in serving: PLAN §3a row 7, METHOD W1). |
| **Look-ahead learner, LAL1** (`STRATA_LA_LEARN`, default on; native_router.cu:2790-2804 header; `LaFwdArgs` 2874; `LaLearn` 3282; `la_b_grad_k` 3060; `la_learn_label` 3735) | the MoE input `x` (= `m.mixed`, the layer's combined hidden state; verify.cpp:5631 `la_learn_forward(..., mixed_ + tb*N, ...)`) of the layer; **nothing about the past** except what is already in x | per source layer and distance d (`kLaDist`): a low-rank predictor `pred = B · A · x` (A: r x H, B: NE x r, Adam moments mA/vA, rank slots 0/4/8/16; 28 projection rows `u`), i.e. predicted **router logits** of layer l+d; `route_pred_logits` (native_router.hpp:172-174, 308-319) | **trained live** from the router's own logits as the label (`la_learn_label` copies `logits_` at verify.cpp:5748-5752) on a side stream (native_router.cu:2790-2800); saved as LAL1 keyed to the model identity (native_router.cu:4193-4290). **Held-out check: not found by grep in native_router.cu** (the cadence / gate words are there, not a held-out split) - INFERRED: the subfit gate is the held-out pattern, the LAL1 check is not located. | **No, it predicts.** Its output feeds the prefetch guesses (expert_source.cpp:7573 "dist 1, 2, dist 4 queued"; `route_pred_tail_read` native_router.hpp:387) and the look-ahead's own top-10 (native_router.hpp:308). The live router runs on the real logits (verify.cpp:5745-5770 order: the learner's label is copied from `logits_`; the router launch uses `logits_`). |
| **LAM2 predictor** (`tools/predictor/train_lam.py`, `predictor-<fp>.bin`; native_router.cu:2251-2255, 4615) | a router trace (RTR1/RTR2) | the same kind of predictor (logits of later layers from the input), trained offline in numpy | offline from a trace taken with stand-ins off (tools/predictor/README.md) | No: prediction for prefetch, as LAL1. |
| **Stand-in learner / subfit, pair_c** (`STRATA_STANDIN_LEARN`, `STRATA_SUBFIT_*`; native_router.cu:719-722 gate; plan §3a row 8) | the layer input x and the exact expert output y_e; the stand-in's output y_s | a per (missing, stand-in) pair: scale `c` and a rank-16 correction `B A x`, applied to the **stand-in's output** (`c*y + B*A*x`) | learned live with a held-out gain gate (gain >= 0.20, plan §3a row 8) | No: the pick is chosen by the router's logits and the stand-in rule; the pair correction changes the output of a served stand-in, not which expert is picked. |
| **Live layer thresholds** (expert_source.cpp:7101-7114 comment, `layer_live_refresh`) | histogram of the missed experts' router weights | per-layer skip threshold tau_l | learned from the histogram every 64 windows; kept in `layer-live.bin` | Changes which **missed tail experts are skipped** (no compute), not the logits. |
| **Profile scores** (`profile-learned.bin` + `.scores`, `tools/qdh/registry.py`) | use counts | residency and the stand-in budget (ranks), not the logits | learned | No logit term. |

**Summary of E:** **no learned term adds to the router's logits today.** Three terms change served picks: the constant
route prior, the constant CCE bias (both off unless set), and the learned mask (needs the re-check). The look-ahead
learner is learned and trained live, but predicts the router's future logits for prefetch; its output never enters
the router's own top-k. That is the one existing learned predictor whose architecture (a low-rank map from the
current hidden state to the router's logits, trained from the router's own logits, identity-keyed, live and offline)
fits a stateful term directly.

---

## F. State the router could carry, and the exact spot for one additive term

### F.1 State that is already on the device or cheap to keep there

| State | Where | Per | Lifetime | Cost to keep a new one |
| --- | --- | --- | --- | --- |
| `want[layer][e]` usage counter | native_router.cu ~586-588 (`atomicAdd(want + id[r], ...)`) | layer, expert | process, cumulative | already exists |
| `rows[t*K+r]` per-row picks | native_router.cu ~591-592 (SPEC 13.40) | layer slice, row, rank | one window (when the caller passes `rows`) | already exists when requested |
| `lrn_rec_` per row (4 ints) | verify.cpp:2825-2874, 3924 | row | one window | already exists (learner on) |
| `h_ids_` / `m_ids_` served picks | verify.cpp:3783, 5882-5899 | layer x row x rank | overwritten per layer | already exists; the last layer only survives |
| profile `.scores` | `profile-learned.bin` | layer, expert | process and restart | exists, host-side |
| cost counters `cost[layer][e]` | native_router.cu ~1258 | layer, expert | process | exists |
| **new**: decayed route record `s[layer][e]` | — | layer, expert | process; saved with the learned state | one float per (layer, expert): Qwen4 40 layers x 256 experts = 10,240 floats (40 KB), Qwen3.8 48 x 512 = 24,576 floats (96 KB). Small. Updated at each committed row from `rows` (device), one tiny kernel. |

### F.2 Where one additive term could go, per kernel variant

The term is a per-(layer, expert) float `term[e]` (or per token) added to the **selection score** only, never to the
weights (the CCE pattern: native_router.cu:600-612; route prior: route_prior.cu:34-60). The weights stay the unbiased
softmax, so the output of a chosen expert is computed as the router would score it.

| Kernel (instance) | Where the logits are read | Exact spot for the selection score | Notes |
| --- | --- | --- | --- |
| `route` (native_router.cu:62), `route_multi` (228) | `ld_l2(logits + ...)` in `route_warp_topk` (177-200) | the `values[i]` used by the selection loop, after the softmax-weight values are kept separate | needs a separate selection array (weights must use unbiased values) |
| `route_topk<NE,K>` (310), `native_router_topk` 256x8 (436-450) | `logits[lane + i*32]` (native_router.cu ~320-330) | same split as above | the 256x8 path is the Qwen4 route |
| `router_gemv_topk_fused_k` (251) | the GEMV epilogue produces the logit, top-k is in the same kernel | the logit before the top-k compare | the fused path (`router_fuse`) should **refuse** the term, as the other fused paths refuse incompatible switches (INFERRED convention, see the LA fuse refusal at verify.cpp:5745-5748) |
| `route_resident_warp` / `route_resident_k` (509, 855) | `l[f]` in the candidate loop; the CCE bias is added at native_router.cu:600 | the candidate's `s = l[f] + bias` (600) gets `+ term[f]` | this is the stand-in and mask path; a term here changes the **stand-in choice**, a served pick |
| `route_mask_warp` / `route_mask_k` (1176, 1314) | `logits` (read; the stand-in candidates) | same as the resident path | the mask moves picks in this kernel |
| `route_post_k` (1596) | `PostArgs.logits` | same as the resident path | the fused post stage |
| `route_prior_k` (route_prior.cu:34-60) | `s[i] = p[i] + (res ? lambda : 0)` | `s[i] += term[e]` beside lambda | a precedent: an additive selection term already exists here, so the new term can copy this line |
| `mtp_slot_remap_k` (1003) | MTP drafter's logits | same | drafter only |

### F.3 What must be true for "term absent or zero" to be bit-identical to today

1. **Absent = pointer null, or weight 0 = skip the add.** Never `+ 0*term` (METHOD §0 rule 4). The branch is a uniform
   branch on the kernel's argument (like `bias > 0.f` at native_router.cu:600), so the non-term kernel is the same code
   with the branch not taken. Without a skip, `x + 0.0f` changes the sign of a -0.0 logit (harmless for the comparisons,
   but it is not bit identical; the skip avoids the question).
2. **Allocated before graph capture.** A captured kernel reads a device alias that was nullptr at capture never reads the
   flag later (native_router.cu:1433-1436; the same contract as `route_fragile_control_alloc`, verify.cpp:3477). So the term's
   buffer is allocated at verifier init when the switch is set, and a switch change needs a restart.
3. **Same kernel variant.** The term changes no template instance: the same (NE, K) instance runs (K is fixed, §A).
4. **Fused variants refuse** the term (router_fuse / LA fuse), rather than silently ignoring it.
5. **Host side**: the state buffer is written only between windows (after the last layer's ids are on the host and the
   window has committed), so no host call is added inside a window (METHOD §0 rule 5).

---

## G. Part 2: the stateful router term (what was built, and what is a hook)

**Design (proposed, not built):**

1. **State** `s[l][e]`: a decayed record of the layer's committed picks, `s <- decay * s + onehot(picks of committed row)`
   per layer, updated once per committed row, in row order (rows the window kept; rows re-decided by the fragile cut are
   not committed). Decay `d` in [0,1). Saved per model identity beside the other learned files (learned_identity.hpp).
2. **Term** `logits' = logits + f(s)` for selection only (F.2), `f` a small learned map of `s` and the layer's input.
   Proposed form: reuse the LAL1 form (A, B low-rank, `B·A·[x; s]`), so the learner, its Adam state and its save format
   are the existing ones (native_router.cu:3282 LaLearn, 4193 file). **Why not reuse it unchanged:** LAL1 maps `x` to
   logits of a *future* layer for prefetch; the stateful term maps the *own* layer's state to *its* logits, and its output
   must enter the top-k, so it needs its own instance and its own kernel spot (F.2) and a refusal in the fused paths.
3. **Learning, what exists today:** the router's own next picks are already labels (`la_learn_label` copies the logits,
   verify.cpp:5748-5752) and the committed route per row is on the host (B). So a predictor of the router's own next route
   from (x, s) can be trained today with data the engine already produces, with the same live loop and a held-out split.
   **What it cannot learn yet:** whether a route *makes progress*. That needs an outcome. No objective is invented here.
   Candidate outcome signals that exist today:
   - the request's finish reason, stop vs length (generate.cpp DONE line, comment at generate.cpp:9339);
   - the server's loop detectors: `REPEAT_STOP_TOKENS` hits and `reasoning_loop_recovery` events (server.py:158, 5333);
   - the kept / replaced answers in the capture record (`serve/capture.py`); METHOD §0a and W7 say the keep/replace signal
     is **not yet produced** (`add_preference` has no caller).
   The first outcome that is available without new work is the finish reason per request, and it is a sparse, late signal.

**Implemented in this task (safe by reading):**

- `include/strata/core/router_state.hpp`: host-only (no CUDA), the state struct, init (shape checks), the per-row commit
  update, and the additive-term apply that is the identity when the weight is 0 (the bit-identity rule, F.3 item 1).
- `tests/core/router_state_test.cpp`: host-only unit test of the update and the identity rule. Run output in the report.
- `serve/engine_switches.py`: one About row for `STRATA_ROUTER_STATE` (off by default; the engine does not read it yet;
  the row says so).
- **Not implemented (hooks, precise):**
  1. Device buffer `s` allocated at verifier init when the switch is set (before graph capture, F.3 item 2): verify.cpp
     near the fragile flag allocation (verify.cpp:3477).
  2. Device update kernel: after each window's committed rows, `s[layer][e] = decay*s + count(rows[t*K+r]==e)` over the
     window's `rows` (native_router.cu ~591-592 with the caller passing `rows`); between windows, in the window-end path
     near `route_window_done` (verify.cpp ~8697).
  3. Term in the kernels: the selection-score add at the spots in F.2, behind `term != nullptr && weight != 0`
     (F.3), with the fused paths refusing.
  4. Learner: the LAL1 machinery reused for the map (B above), its held-out split, its save keyed to the identity.
  5. Outcome signal: none chosen (B above); the learner's objective is the open decision.

---

## H. Open questions for the owner

- Is a host hash of the layer's ids inside the CPU dispatch (verify.cpp:7947 / 10963) acceptable under issue #31, or is
  a device reduction kernel required? (B)
- The tail-skip atomics double as the layer-live `tau` (expert_source.cpp:7521): any window-level toggle must not zero
  that tau. (A)
- Which outcome signal (G.3) is wanted first.
