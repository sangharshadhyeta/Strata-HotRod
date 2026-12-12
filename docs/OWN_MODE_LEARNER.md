# Own-mode loop learner: design note

Status: design only. No source changed, nothing built or run.

Scope: the learner for `--loop-adapter own` (no file; a few learned parameters per extra pass, identity at start,
learned live while serving). The adapter's kernels are being restored by another agent; this note fixes the update
rule, the signals and their cost, the stages, and the held-out check.

Line numbers are HEAD `73c08d468` (checked with `git grep <commit>`). The worktree has uncommitted edits from the
restore agent (verify.cpp, generate.cpp, loop_adapter.hpp/.cu, native_router.cu) that move lines. The own-mode history
is commit `d739c512b` and its revert `f4d154152`.

Estimates are marked "est." Nothing in this note has been measured on this machine.

## 0. The loop as the learner sees it

- Schedule (loop_adapter.cu:1026, extra passes at :1071, coda at :1089-1095): prelude and core pass 0 on layers 0-31,
  then extra core passes p = 1..T-1 over layers 16-31, then the coda, layers 32-47, on the output of the last pass.
  The coda layers use base state slots (`base_gdn`, `base_qsa`, loop_adapter.cu:1094-1095), the same slots the live
  stream writes.
- The workspace entry runs before core step 0 of each extra pass (verify.cpp:3041, reads `R_anchor_` and `R_mprev_`).
  The cross-pass mixer runs before every core step (verify.cpp:3045). Prompt reads call the same two kernels
  (prefill.cpp:3828, 3832), so the own parameters also change prompt KV.
- `R_mprev_` is written at the end of every pass (verify.cpp:4531-4545). Pass 1's entry reads it while it still holds
  m0 (the pass-0 end residual). After pass 1 it holds m1 and m0 is gone. `R_m0_` exists (verify.cpp:2383) but is
  filled only when `cd_omega != 0` (verify.cpp:4539-4541).
- The head runs once per window on the last pass's output (verify.cpp:4548). Its logits buffer is `head_logits_`
  (verify.cpp:2419); the vocabulary is `output.weight` ne1 (verify.cpp:2259). docs/INTEL.md:499 gives the head as
  2560 x 248320.
- Loop type: `loop_type()` (verify.cpp:9059; the type table is loop_adapter.hpp:186-192). `loop_keeps()` is types
  4, 6, 7 (loop_adapter.hpp:232). `prefill_loop_type()` maps 6 to 2 and 7 to 5 (verify.cpp:9076-9089), so the default
  prompt read keeps no pass-1 record.

Three consequences drive the design:

1. Any "without the extra pass" reference is coda(m0) followed by the head. Nothing computes pass-0 logits today.
   The coda is 16 layers and it is not cheap.
2. A coda reference writes the coda's recurrent GDN state and KV rows. The schedule gives the coda only base slots,
   so the reference needs a snapshot and restore, or scratch slots. The size of that state is not known from the code.
3. A stand-in error target (pass-1 real output) exists only for types 4, 6, 7, because only those keep the pass-1
   record (loop_adapter.hpp:232, reuse save at loop_adapter.hpp:270, fp16).

## 1. Existing learners and the pattern to reuse

| learner | what it measures and how it decides | persistence | where |
|---|---|---|---|
| Prompt chunk learner | Times real prompt reads (no extra work). Two points: reference chunk, then a candidate. Settles when the cost is within eps (default 0.05). | Key includes the loop passes and prefill type (generate.cpp:1761, :1784). Whole-or-nothing via tmp + rename (generate.cpp:1823-1842). | generate.cpp:1711-1931 |
| Stand-in learner | Per-pair decayed least squares (decay 0.98), prior from parent groups, ready at 32 samples, 4096 pairs per layer. Its sample needs the exact successor, which comes from the flip re-check (generate.cpp:18019-18026). Off without the re-check (generate.cpp:13957). | standin-learn-<hex>.bin, saved at request end (generate.cpp:13970, :18949). | verify.cpp:1636 (settle), :1675 (sums), :1771 (save); standin_pool.hpp:19-23 |
| Subfit learner | Ridge on features, every 4th sample held out, fit at 0.20 gain and revoked below 0.10, decided at request end. The only learner here with a held-out check computed from stored samples. | subfit-learn-<hex>.bin, tmp + rename (subfit_learn.cpp:662). | subfit_learn.hpp:1-20, :44-47 |
| Look-ahead learner | Wilson and Newcombe 90% bounds, freeze and cadence. | predictor-<hex>.bin, saved at most every 2 min (generate.cpp:18930-18936). | la_cadence.hpp:1-12 |
| Online tuner | Interleaved A B blocks of decode windows, paired t-test, a guard run, settled cadence of about 1.5% of windows. | online-tune.txt (generate.cpp:11184, :11208). | online_tuner.hpp:1-30 |
| Paired test | `Rule` (min pairs, cap, delta, z) and `decide` (Move, Keep, Continue), with a quality veto. | none (a routine). | paired_test.hpp:31, :38, :95; used at verify.cpp:6988 |
| Re-check gate | Wilson bounds; threshold mover needs kMoveRows = 2000 moved rows. | with the model fingerprint. | recheck_gate.hpp:33, :344-351 |

The file key for all of them is the model fingerprint from `session_identity` (generate.cpp:10349, used at :13872),
with the file placed beside the stand-in tuning file (`standin_tune_path`, generate.cpp:1705).

Pattern to reuse:

- Decide with `paired::decide` (paired_test.hpp:95) on interleaved windows, as the online tuner does.
- Hold out every fourth item, as the subfit learner does (subfit_learn.hpp:44).
- Key the state by fingerprint and loop configuration, write tmp + rename, load at serve start, start settled.

No new mechanism is needed. The own-mode state is a few dozen floats.

## 2. Signals and what each costs

Costs are per decode window. "est." means an estimate from the code, not a measurement.

| signal | what it is | source | extra device work | cost |
|---|---|---|---|---|
| (a) stand-in error | Relative error between a stand-in expert's output and the pass-1 real output, on reused real picks. Objective of the learner. Defined for types 4, 6, 7. | pass-1 real output: fp16 record (loop_adapter.hpp:270). Count of reused picks: cnt[3] (loop_adapter.hpp:259). | One stand-in expert FFN per reused pick, resident weights, plus a reduction. The reverted code did this (d739c512b, verify.cpp `loop_suberr_pick/plan`). | N_reuse x expert weight bytes / VRAM bandwidth. Expert size not read here. |
| (b) stop probability, loop vs stock | p_stop at the same position with and without the extra pass. Strong guard. | loop-on: `head_logits_` (free). Reference: needs coda(m0) + head. | Reference: 16 coda layers + head + state snapshot. | Loop-on part: one softmax sum over 248320 logits per row (about 1 MB read per row, est. microseconds). Reference: a T=2 window is 64 layer evaluations (16 + 16 + 16 + 16), so the reference adds about 25% to that window, plus the head read: 2560 x 248320 weights at 4 to 8 bits is 0.36-0.68 GB, est. 1-2 ms per read at 360 GB/s if VRAM-resident. |
| (c) draft acceptance | MTP drafts accepted of proposed. Mild guard. | `Controller::observe` (controller.cpp:57), called at generate.cpp:18225. | none | free |
| (d) latent step norm | ||m1 - m0|| / ||m1||. | m0 is copied at the pass-1 entry (verify.cpp:3041 reads it then). Needs a side buffer; R_m0_ (verify.cpp:2383) is the natural one. | copy of 40 KB per token (hc 4 x n_embd 2560 x fp32) plus one reduction | est. tens of microseconds per window, mostly launch cost. Must check it does not break the window graph. |
| (e) accepted-token margin, pass 2 vs pass 1 | Logit margin of the accepted token in pass 2 minus the same in pass 1. | pass 2: `head_logits_` (free). Pass 1: coda(m0) + head, the same reference as (b). | same as (b) | The task text says "one output-head evaluation". That understates it: the coda must run first. |

Shared cost: (b) and (e) share one reference, coda(m0) + head, run only on sampled windows. For a window sampled at
rate r, the amortized cost is r x 25% (T=2) plus the head read. At r = 1/64 that is est. 0.4% of decode time.

Note on (a): the reverted code computed the stand-in shadow for every reused pick in every window, so its cost is
the full per-window cost in (a). The learner can run (a) only in trial windows and sample it otherwise.

## 3. Candidate update rules

No backprop, no exact-expert reference. All three are assessed against the same live signals.

### Rule A: paired ladder on the entry gate (recommended for C1)

- Parameter: one gate g_p per extra pass (T-1 scalars; one scalar for the default T=2).
- Update: round robin over the gates. The candidate is g' = g +/- delta, with delta set by the RMS bound in section 6.
  The change is kept only if `paired::decide` returns Move (z = 2, paired_test.hpp:95) on fresh windows, and no guard trips.
- Signal: (a) per window, relative error e_w = sqrt(sum diff^2 / sum real^2) over that window's reused picks, as the
  reverted SUBERR sums were defined. Paired difference d = ln(e_cand / e_base) per pair. Guards: (b), (c), (d).
- Step bound: |delta g| x RMS(anchor - m_prev) <= eps x RMS(m_prev). eps is a flag (proposal 0.05, to measure).
- Cost per window: (a) only. No extra core pass. The stand-in GEMVs are priced in section 2. The reference for the
  guards runs on trial windows and at 1/64 in the settled state.
- Settle (est.): the pairs needed are about (2.8 x sigma_d / delta)^2 for 80% power at 97.5% one-sided. With sigma_d
  = 0.05 and delta = 0.02 that is about 49 pairs, or about 100 windows, per candidate. Two candidates per gate.
  sigma_d is unknown. The first trial windows measure it.
- Failure modes: (1) changing g changes the pass-2 router picks, so the reused set and N_reuse change between A and B
  windows. Normalize by reused count and report the counts with the result. (2) The error may not be monotone in g
  (a flat line, or a two-sided curve). (3) Drift in the prompt mix between trial windows.

### Rule B: SPSA over alternating windows (not recommended first)

- Parameter: the mixer scalars and, later, the low-rank entry.
- Update: draw a random sign vector Delta (+/-1 per coordinate). Serve window k at theta + c Delta, window k+1 at
  theta - c Delta. Then theta <- theta - eta (f+ - f-) / (2c) Delta, with the RMS bound on each step.
- Signal: (a) on the two windows. Cost: no extra compute (both windows are served anyway). Exposure: half the traffic
  runs at a perturbed theta, with a small c.
- Settle (est.): SPSA's gradient noise grows with the number of coordinates. For 32 mixer scalars, est. thousands of
  windows. Unlike Rule A, it cannot tell which coordinate moved the error.
- Failure modes: the two windows have different content, and nothing cancels that noise except the number of
  iterations. The step size c is the trade-off between exposure and noise. It cannot scale to the low-rank entry
  (about r x 10240 parameters per pass).
- Not usable as a same-window comparison: a same-window probe needs the layers after the gate run again (a second core
  pass plus the coda). That is one extra pass per probe, which breaks the zero-overhead rule.

### Rule C: closed-form ridge on a surrogate target (C2 and C3 only; needs the owner's decision)

- Surrogate target: the pass-1 residual at each core step (m1_i). Regressors for the mixer at step i are [x_i, m_prev_i - x_i],
  and the target is R1_i - x_i. The mixer is then a 2 x 2 solve per step.
- Cost: a per-step copy of the pass-1 residual (40 KB per token per step, est. 0.65 MB per token for 16 steps) and a
  Gram accumulation of about 4 x 10240 MACs per token per step (est., negligible). Memory is the larger cost.
- Caveat: this aims pass 2's state at pass 1's state. It is not the owner's objective (stand-in error). Using it changes
  what the learner optimizes. The owner must approve that. Live A/B on stand-in error still decides.
- Held-out check: free, from the stored samples (every fourth window held out).
- Failure modes: pass 1 is not a target the loop must reach. Rank r against a 10240-wide target may overfit without a
  ridge term.

### Rejected

- Direct ridge on stand-in error. The entry is affine in g (R = m_prev + g D), but the stand-in output is not. A linear
  fit needs the Jacobian through the expert, which costs extra work. The existing subfit ridge learns stand-in
  corrections, not loop gates, so it does not apply.
- Same-window loop-on vs loop-off comparison with SPSA or finite differences. Each probe is an extra pass.

## 4. Recommended rule and staged plan

Recommended: Rule A for the entry gate (C1). Rule A's coordinate ladder can extend to the mixer scalars at the window
boundary (the task's "mixer at the window's boundary layers": core step 0 and the last core step, 4 scalars per pass).
Rule B is not needed first. Rule C only after the owner approves its surrogate.

Stage C1: entry gates only (T-1 scalars), types 4, 6, 7 only.
- Accept the stage if: on a trial, the held-out relative stand-in error improves with `paired::decide` returning Move;
  the guards (section 5) do not trip; and the same gain shows on a second trial.
- Stop the work if: no candidate reaches Move within the cap on three consecutive sweeps; or the best gain is under the
  minimum effect (proposal 1%), which means the own mode has no measured effect for that type; or a strong guard trip
  occurs more than once in a session (rollback each time).

Stage C2: low-rank entry, rank r, with the Rule C surrogate (owner approval first).
- Accept if: the held-out stand-in error beats C1 alone on the same test.
- Stop if: ranks 1 to 4 do not beat C1.

Stage C3: mixer scalars at the boundary steps, with the Rule A ladder.
- Accept if: the ladder adds a gain over C1 on the held-out test.
- Stop if: no candidate passes after one full sweep.

Types 1, 2, 3, 5 have no stand-in target in this design (type 1 has no stand-ins; type 2 and 5 keep no pass-1
record; type 3 has its reference in the other direction). For these the learner stays at identity and prints that at
start. Nothing in the learner hard-codes type 6.

## 5. The held-out check, from live traffic, without extra compute

1. A trial runs incumbent and candidate on alternating decode windows (A B A B), as in the online tuner.
2. The candidate is proposed from windows before the trial began (the training set). The accept decision uses only the
   trial's windows, which were not used to propose it.
3. Within the trial, windows with index mod 4 == 3 form a held-out subset, as in subfit (kHoldEvery = 4). A change is
   kept only if the held-out pairs also agree in sign at 90% one-sided.
4. Guard windows: the reference (coda(m0) + head) runs on every trial window, A and B. In the settled state it runs on
   1 window in 64.
5. Whole or nothing: the candidate is written to the device between windows and kept only at the trial's end. On a
   guard trip the last kept vector is written back (a device write between windows, no rebuild, since the kernels read
   the scalars from memory; the reverted kernels do this at d739c512b, loop_adapter.cu `own_entry_kernel`).

Guards and their thresholds (proposals; each to be measured on the first trial windows):

- Strong, (b): trip when loop-on p_stop is at least 2x the reference and at least 1e-3 above it, or when loop-on p_stop
  is at least 0.5 where the reference is below 0.05. A reference window is rare: the stop event happens once per turn.
- Mild, (c): trip when the held-out acceptance drop is more than 2 points at a 90% bound. The user's noise figure is 1
  to 2 points.
- Step norm, (d): trip when the ratio exceeds 2x its running median under the kept vector.
- On a trip: restore the kept vector and hold the learner off for a cooldown (proposal 500 windows).

## 6. Safety rules

- Identity at start: all zero. The entry gives R = m_prev and the mixer gives R = x. This is the plain loop with no
  anchor and no mixing, not the stock 48-layer model. The stop guard compares against the stock reference (the coda on
  m0), not against theta = 0.
- Step bound for the entry gate: |delta g| x RMS(D) <= eps x RMS(m_prev), with D = anchor - m_prev.
- Step bound for the mixer: |delta dk| x RMS(x) + |delta mp| x RMS(m_prev - x) <= eps x RMS(R). Both RMS values are
  reductions over the current window; the kept vector's RMS can be cached per window.
- Persistence: file `loop-own-<hex>.txt` beside the stand-in tuning file (generate.cpp:1705). Key: the model fingerprint
  (generate.cpp:10349), plus the loop type, the passes, the core range and cd_omega. The chunk key already includes the
  passes and type (generate.cpp:1784), so this follows it. Format: text, one line per key, like prefill-chunk.txt.
  Save only on a kept change, with tmp + rename (pattern: verify.cpp:1787). Load at serve start, next to where the
  stand-in and look-ahead files are loaded (generate.cpp:13921-13976). Start settled and re-check slowly (online_tuner.hpp
  header).
- Prompt reads: the prompt path uses the same kernels (prefill.cpp:3828). Apply changes only between requests, and keep
  prompt reads on the kept vector. Prompt reads are not learning samples.
- Multi-GPU layer split: `loop_adapter_replicate` (loop_adapter.cu:994) copies the adapter to other devices. Learned
  values must go to every replica, and a replica created later must start from the kept vector, not from zero.

## 7. What could not be determined from the code

Measure these first, on live traffic through the learner's own first trial windows. Do not run separate tests.

1. Per-window noise of the relative stand-in error (sigma_d) and N_reuse per window for type 6. This sets the minimum
   effect and the window counts. The settle figures above assume sigma_d = 0.05.
2. Expert FFN bytes and the cost of a stand-in shadow pass (native expert layout, not read here).
3. The size of the coda's GDN and QSA state, and whether a coda reference can use scratch slots or needs a snapshot.
4. Whether the head weights are VRAM-resident on the target machines. If they are in RAM, the reference head read costs far
   more than the 1-2 ms estimate.
5. How often stop events occur at positions a sampled reference would see. If rare, the strong guard has little power
   at 1/64 sampling, and it has to run on trial windows.
6. Whether the stand-in error is monotone in g, or two-sided.
7. Whether the CUDA window graph reads the scalar buffers from memory, not as baked constants, so that a between-window
   write takes effect without a rebuild.
8. Whether the RMS reductions and the m0 copy can run without adding graph launches per window.
9. Whether `d739c512b` allocates 2 MiB, as its commit message says. The layout is 1 + 2 x core_len floats per extra
   pass, which is 33 floats (132 bytes) for T=2. Either the message or the layout is wrong, or the allocation is
   rounded. Check when the restore lands.
10. Whether the stop reference (coda on m0) is affected by the learned state at all. m0 is pass-0 output and does not
    depend on the own parameters. This would make the reference reusable across candidates in one window.

Defects in the reverted commit, for the restore agent (all in d739c512b, not in HEAD):

- `upload_own_store` writes zeros, and `loop_adapter_replicate` calls it. A replica made after learning starts at zero.
- `loop_own_set` writes only the current device's store.
- The load hard-codes core [16, 32) for "own" instead of taking the options.
- The stop ids are hard-coded to {248044, 248046}. The request's eos ids should be used.
- The shadow stand-in pass (`loop_suberr_pick/plan`) was never verified end to end, as the commit says.

## 8. Ten-line summary

1. Rule A: a paired ladder over the entry gate g_p (one scalar per extra pass), with `paired::decide` on alternating windows, a step bound from the RMS of (anchor - m_prev), and a held-out subset of every fourth window.
2. Objective: relative stand-in error on reused real picks (types 4, 6, 7 only). Types 1, 2, 3, 5 stay at identity.
3. Free signals: the draft acceptance (c), the loop-side stop probability, and the step norm copy (d) at about 40 KB per token.
4. The stop guard and the pass-1 margin need a reference, coda(m0) + head, which is 16 layers plus a head read, and a state snapshot for the coda. This is not a single head evaluation.
5. Estimated reference cost: about 25% on a sampled window (T=2) plus a head read; est. 0.4% amortized at 1/64 sampling.
6. Stage C1 (gates) is accepted when the held-out error improves on a second trial with guards clean. It stops if no candidate passes in three sweeps.
7. Stage C2 (low-rank entry) and C3 (boundary mixer) follow, C2 only after the owner approves a surrogate ridge target.
8. Persistence follows the chunk and stand-in files: fingerprint plus loop key, tmp + rename, whole-or-nothing, start settled.
9. Biggest risk: the router picks change with the gate, so the reused set and the sample composition change between A and B windows, and the stand-in error is only a proxy for answer quality. Guards are proxies too; the final acceptance stays a read of the answers.
10. Measure first from the learner's own trial windows: sigma_d, N_reuse, coda state size, and whether head weights are VRAM-resident.

## 9. Window-level skip design (design only; not built)

Status: STRATA_LOOP_SKIP=measure reports the two signals below; nothing is skipped and no default changes. This section states how a skip would be built later.

### 9.1 Signals (measured under STRATA_LOOP_SKIP=measure)

- Per-row own-delta size: |delta| / |R| for each row, from the own entry (kind 0) and the own mixer at its first and last core step (kinds 1 and 2). The delta is the raw low-rank delta (own_d, before the RMS clamp), and R is the residual it is added to (the entry's output, or the mixer's output). The clamp is not applied, so the value is informative even when the clamp does not bind. Kernel: `loop_own_row_ratio` (src/kernels/cuda/loop_own_row.cu), called in own mode's entry and mixer branches (src/kernels/cuda/loop_adapter.cu) between the delta and the add.
- Per-row decisiveness: the router's top-1 minus top-2 weight at the core's last layer, pass 1, per row. The router writes its K ranks in descending order (router_top10 is a stable descending argsort), so ranks 0 and 1 are the two largest weights. Kernel: `loop_row_margin` (loop_own_row.cu), called in verify.cpp right after the router writes `w_` and before any mask or stand-in edit.
- Why the margin: it is computed by the existing routing step, so it costs one small launch per group and no extra model work. The alternatives were rejected. Draft/verify agreement exists only per window (Controller::observe, generate.cpp), not per row. The head on the core-exit residual needs a head read the loop does not run; it is the reference cost in section 4.
- Printed: per later pass, deciles of each signal over the measured rows, and the correlation of margin with the entry delta over rows that have both (`loop_skip_print`, verify.cpp).
- Not printed: the correlation of either signal with whether pass 2 changed the verified token. That needs the coda-and-head reference of section 4 for the pass-1 token, so it is not measurable from the draft/verify rows alone. The printed correlation is margin against entry delta, not the shadow.

### 9.2 The decision (window level)

- A window runs one pass only when every row is decisive: margin at or above a learned threshold, and own-delta size at or below the bound.
- The bound is computed from the measured later-pass change: `skip_bound_from` (verify.cpp) takes the quantile at the risk share of the per-window pass-2 relative change. The risk share is the setting STRATA_LOOP_SKIP_RISK (default 0.1, the bottom decile; valid 0 < r <= 1). Formula: bound = sorted[floor(n * r)], so a skipped change at or below the bound is larger than at most the share r of the pass-2 changes. The threshold is chosen by `skip_verdict` (loop_own_learn.hpp) on training windows, and held-out windows (`held_index`, the rule of section 9.7) must agree at the one-sided 90% bound before it is used.
- A rotating shadow fraction of eligible windows still runs pass 2, so the held-out check stays live and the skip stops if it fails.

### 9.3 Graph variants (T x passes)

- The decode window graph is recorded per T (record_window). With passes used as a second axis, the set is T x {1, ..., passes}. For auto passes with cap 2 this is 2 variants per T, so the graph cache doubles. A depth cap N gives T x N variants.
- Alternative: one graph per T with pass 2 always recorded and a device flag that makes the later pass's kernels no-ops. This keeps one variant per T, but the work is still launched, so it saves no time.

### 9.4 Pass-2 K/V and GDN state for a skipped window

- A. Copy of pass-1 values. At window end, device copies move the pass-1 K/V and GDN slots of each layer into the pass-2 slots of the same rows. Later windows read the pass-2 slots as before, so no attention or GDN kernel changes. Cost: one device copy per layer and row, paid only on skipped windows.
- B. Pass-1-only slot mapping. The slot table gets a per-row indirection, so later steps read the pass-1 slots for skipped rows. This avoids the copy but changes the attention and GDN kernels, which all read the slot table.
- Chosen for the first version: A. It needs no kernel change and its cost is bounded by the window's state size. B is the follow-up if the copy shows up in measured time.

### 9.5 Per-token compaction (follow-up, not designed in detail)

- Skipping per token (only some rows skip pass 2) needs the recomputing rows gathered into a smaller batch, run through pass 2, and scattered back. The graphs are fixed-shape per T, so compaction needs a variant per count of recomputed rows, or padding to a few buckets.
- The masked alternative (run every row, skip only the writes) costs the same compute as no skip, so it saves no time. It is only useful to check the signal.
- Compacted rows keep their own slots, so B (the slot table) is the natural fit for compaction state.

### 9.6 Unverified

- Nothing here is built or timed. The copy cost of A, the graph count, and whether a window-level skip changes answers are all unmeasured.
- The margin-to-token-change relation is unmeasured (section 9.1).
- The bound in 9.2 is computed from measured pass-2 change but has not been checked on live data.

### 9.7 Learner statistics (no fixed counts; loop_own_learn.hpp)

- Pair: d = ln(e_base / e_cand) over a base window and the candidate window after it. Noise: consecutive base windows at unchanged parameters differ only by window noise. n_noise is the sample of their differences d_bb = ln(e_base_prev / e_base_now), and the per-window noise floor is sigma = sqrt(var(d_bb) / 2). Two base windows differ by sqrt(2) sigma, which is why the division is by 2. A kept move clears the chain, so no noise pair spans it.
- Decision pair count: n_need = max(2, ceil((z * sd_d / sigma)^2)), with z = kZ90 (the one-sided 90% normal quantile) and sd_d the sample sd of the trial's training d. This is the sample at which the test resolves an effect as large as the noise floor. Why no fixed count: the count follows from the spread the run actually shows, so a noisy trial waits longer and a quiet one decides sooner.
- Decision: once the training pairs reach n_need, the candidate is kept when mean_d - z * se_d > 0 AND the held-out pairs agree (held_n >= 2 and mean_held - z * se_held > 0). Otherwise it is dropped. No cap by count: a trial cannot span a move, because a kept move ends the trial, so the pairs of one trial are one regime.
- Held-out pairs: pair index i is held out when floor(sqrt(i + 1)) steps up at i (i = 0, 3, 8, 15, ...), so after n pairs floor(sqrt(n)) are held out. Why sqrt: the held-out veto's error falls more slowly than the training decision's (n^-1/4 against n^-1/2), so its count grows as sqrt(n). This is a heuristic chosen for that reason. No share is tuned and no optimum is claimed.
- The minimum of two values (kSampleMin) is the smallest sample with a variance, not a tuned number.

### 9.8 The own step max (STRATA_LOOP_OWN_STEP_MAX)

- Unset: it starts at 0.1. (12 Dec) With STRATA_LOOP_SKIP=measure (or the buttons) and own mode, the verifier moves it to the median of the CLEAN windows' later-pass changes once kStepMinWindows = 16 such windows exist (a clean window: a full run that is neither a probe nor a shadow). The move is one line in `loop_skip_window` (the STEP MOVE line calling `own_step_move`), kept on pending the coordinator's S0/S4 legs; deleting that line switches it off. Set STRATA_LOOP_OWN_STEP_MAX to fix a value: then loop_own_step_update changes nothing. loop_own_step_update writes the device cell the RMS-match kernel reads, so recorded graphs see the new value, and every change is logged.
- Set in the environment: fixed at that value, no update.
- Caveat: in own mode the step is part of the own delta itself, so under measure a derived step changes the own output, not only the measurement. The measure flag is a diagnostic flag; the derived value is therefore not the default of a no-measure run.

### 9.9 Built so far: the live rule, log only (STRATA_LOOP_SKIP=on and token)

- What runs: under `on`, each decode window's sample (smallest router margin over its rows, largest own-delta ratio over them, the first later pass's change) is judged by the rule learned from the windows before it, then added. The rule is own_learn::skip_decide (loop_own_learn.hpp): theta is a 10%..90% quantile of the training margins, the held-out samples (held_index) must agree at the one-sided 90% bound, and the bound is the STRATA_LOOP_SKIP_RISK quantile of the measured changes. `token` does the same per row (the row's change is its last mixer step on the first later pass). The rule is refreshed on a geometric schedule (every eighth more samples); LiveLearner in verify.cpp.
- What does not run: no window or row is skipped. Output is the same as `measure`. The log says "not applied" on every state change and at exit ("would skip", and how many of those kept the change at or below the bound).
- (History: at 9.9 `--loop-auto` ran the cap on every window and the pick was blocked by 9.10. 9.12 now builds the pick, unbuilt-by-a-compiler.)
- Own mode only: the ratio signal is written by the own kernels, so the file adapter has no samples (one line says so).

### 9.10 What blocks the skip itself

- The margin and the own-delta ratio are produced inside the window graph, after pass 1's core exit and before pass 2. The graph variant is chosen on the host at launch (exec_ by T), so no host choice of 1 or N passes can use this window's own signals. A device-side choice needs a conditional graph node (none is used in record_window) or a host sync inside the window (the graph would split into two).
- Route A, the split: graph A = the window up to pass 1's core exit, with a decision kernel that writes one word (min margin >= theta and max ratio <= bound, both as device scalars the learner writes between windows); the host reads that word after an event (one small read per window; its cost is unmeasured); graph B1 = pass 2 and the tail as today, or graph B0 = the copy of pass-1 K/V and GDN slots into pass 2's slots (9.4 A) and the same tail. Graph keys become (T, passes, variant). The N=1 and no-loop paths keep the single graph.
- Route B, a conditional IF node: the same decision on the device, with pass 2 in the node's body. It avoids the host read, but stream capture does not create conditional nodes, so the body has to be built with the explicit graph API (cudaGraphAddNode, a handle set by the decision kernel, and the body captured with cudaStreamBeginCaptureToGraph). Not checked against CUDA 13.3 here.
- Why neither is built: record_window is one pass over the layer schedule with closures for pre/post, pending residual writes folded into the next mixer, a look-ahead stream forked and joined once per window, stage chains and hand-offs, and the head after the loop. Both routes need that recording to stop at pass 1's core exit and resume in a second capture with the same state. The capture, prelaunch, run and pipelined launch paths (exec_, exec_nr_, cyc_graphs_, batch graphs) all change with it. Built without a build or a GPU run, a mistake there gives wrong tokens without an error, so the split waits for a session that can build and compare outputs against STRATA_LOOP_SKIP=off.
- The K/V and GDN copy of 9.4 would be conditional on the same decision, so it has the same blocker. Its slot map (which pass-2 ordinal each core layer's K/V and GDN state uses) has to be read from session_init's carve before the copy is written.
- Shadow share (for when skipping exists): a rotating share of eligible windows still takes pass 2 and is compared. The share is meant to come from the learner's n_need (the existing noise-floor logic in loop_own_learn.hpp); not built, since nothing is skipped yet.
- Per-token skip as a speedup is blocked by the GDN layers: the recurrence advances one state in place for each token, so a row left out of pass 2 cannot simply be dropped from the sequence. The row-wise kernels (MoE routing, cross-pass mixer, QSA attention with each row's K/V position) could be compacted; the GDN step needs per-row state saves first. `token` therefore only measures.

### 9.11 Route A implementation plan (for a session that can build and compare)

Status: the plan this section started as; 9.12 describes what was then built from it (by reading, unbuilt) and where it deviates. Line numbers are as of this writing and drift; the names are the anchors. Build the whole thing behind STRATA_LOOP_SKIP=on (default off), and compare every change against STRATA_LOOP_SKIP=off on fixed, distinct prompts before any skip is taken.

1. What the decision can see (correction to 9.1). At pass 1's core exit (the step with pass 0, layer core_end-1: save_mprev_after and materialize_after are both set, so no pending FFN write crosses it) the device has:
   - the router margin of every row (loop_row_margin, written in pre() for that layer: kind 3, q 0), and
   - the own entry ratio of the first later pass (kind 0, q 0). It is |own_d| / |R_out| with own_d = own_lr_delta(anchor, params) and R_out = own_entry_kernel(anchor, m_prev, params). Both inputs exist at the split (anchor from save_anchor_after, m_prev is R at the exit), so this ratio is computed in graph A by a copy of the entry into a scratch buffer (not R_out), then loop_own_row_ratio into lp_row_ kind 0.
   - NOT available: the own mixer ratios (kinds 1 and 2). They need pass 2's mixer input. The decision therefore uses kind 0 only; kinds 1 and 2 stay measurement-only (they remain the shadow's view). State this in the About text if the learner is switched to this rule.
2. The split point. In record_window the loop is `for sidx { for grp { post(sidx, grp); pre(sidx+1, grp) } }` (around line 5575 of verify.cpp). Split after post() of the step with pass 0 and layer core_end-1 (sidx_split = that index; the loop_plan is the one built at the top of record_window, around line 3909). Graph A records steps 0..sidx_split, then the look-ahead join, then the decision kernels. Graph B records sidx_split+1.. to the end and the tail (coda, head, sampling inputs, ev_done_). Graph B0 records only the coda steps and the tail (skip the later-pass steps) and the mechanism-A copies.
3. Conditions under which the split is OFF (single graph, today's code): N = 1 or no loop; batch_rec_; cyc (cyclic visits); split_ or G == 2; le_ < n_layers or lb_ != 0 (layer split); cvec covering a core layer; loop_cd_omega != 0 (its coda reads m_prev); la_learn_win (STRATA_LA_LEARN); stage_cur_ (STRATA_DECODE_STAGE_TIMERS, keys T*2+ar_off); prof_on_; dtr_ (the draft trace copies in the loop: keep off for the first version); the pipelined path (pl_launch) and prelaunch (they cannot wait on a host read between two launches). These fall back to one graph and report it once.
4. State that must survive the split.
   - R_ and m_prev (R_mprev_) and bo_ / inj2_: materialized at the split, read by the coda and the head in B. Nothing pending.
   - anchor (R_anchor_): saved at core_start - 1 in pass 0; read by the pass-1 entry in B1 and by the kind-0 measurement in A.
   - Look-ahead stream la_cs_: a step that forks or waits on it (la_stream_used, ev_la_read_done_, ev_la_done_) must be joined inside A (record ev_la_done_, cudaStreamWaitEvent on cs) and re-forked at the first step of B. Check whether the fork is per step or once per window before writing this.
   - Sidestream sh_cs_ and the per-layer fork/join events (sh_fk, stage_event): every fork must be joined inside the graph it starts in. The split sits between layers, so this holds by construction if the join is in the same step.
   - Host-side step state (defers_at, pending flags, la_stream_used, the group loop variables): recomputed when B is recorded; they are functions of loop_plan, so re-running the same predicate on the same plan gives the same answers.
   - ev_done_ is recorded in the tail (B), not in A.
   - la_learn_before_launch / la_learn_after_launch (around line 3761 and 3770): the launch hooks run once per window before A and after A, as today's single launch.
   - The own learner's acc reset (loop_own_acc_reset) and the lp_row_ memset run before A.
5. Decision word and thresholds.
   - Device scalars: theta and bound as a float pair in a device buffer owned by the Verifier. The learner writes them between windows with cudaMemcpyAsync on cs_ before A is launched (ordered on the stream, not captured). Not captured in a graph, so no recapture when they move.
   - The kernel skip_decide_k (new, in src/kernels/cuda/loop_own_row.cu next to the existing row kernels): one block, reads lp_row_ kind 3 q 0 and kind 0 q 0 for the T rows (count > 0), writes one int32 word: 1 when every row has margin >= theta and ratio <= bound, else 0. It is recorded as the last node of A.
   - The word is copied to a pinned host int (cudaMemcpyAsync D2H) and an event is recorded after the copy. The host does cudaEventSynchronize (not cudaStreamSynchronize: the rest of the device stream is not waited for) and reads the word. Cost per window: unmeasured. Assumption to measure: one event round trip plus the copy, tens of microseconds, against a window of several milliseconds.
6. Launch sites (all must learn the two-launch path, or fall back to one graph):
   - capture() (verify.cpp around line 5797-5930): records record_window(T, cs_) and instantiates exec_t (or exec_nr_[T] when ar_off_). For route A it records and instantiates three graphs per T and variant: A, B1, B0. Store them in new arrays next to exec_ / exec_nr_ (for example exec_split_[9][3], and the ar_off_ twin). Keep exec_[T] for the single-graph fallback so N = 1 is unchanged.
   - prelaunch() (around line 6210): with the split on, prelaunch must not launch; it falls back to run() for that window. Otherwise it would launch A without the host read.
   - run() (around line 6313-6317, the launch_o and cudaGraphLaunch of exec_t): becomes launch_window(T): launch A, record the event, read the word, launch B1 or B0 (shadow windows always B1). The existing sync at the end of run() then waits for the last launch as today.
   - pl_launch (around line 9208, cudaGraphLaunch(exec_[T], cs_)): falls back to one graph (the pipelined path is off when the split is on).
   - Destructors and the cyc_graphs_ swap (around lines 1973-1975 and 3506-3668, which copy exec_nr_): add the new arrays to the same paths, or the cyc split stays off so they are never swapped.
   - commit_exec_ and the batch paths (exec_bm_, commit_bm_, around lines 8388-8845): untouched.
7. Graph keying. (T, passes, variant), with variant in {single, A, B1, B0} and the doorbell twin for ar_off_. The count per T is 4 (or 8 with the doorbell twin). The VRAM for the extra graphs (A plus B1 together are about one window graph; B0 is small) is not measured: check it against the vram floor the batch graphs use (set_batch_graph_floor) before enabling by default.
8. Mechanism A, the slot map (from session_init's carve through build_loop_schedule, loop_adapter.cu around lines 1799-1925):
   - Base rows of the window: a core layer l of kind kind(l) (QSA when l % qsa_interval == qsa_interval - 1, else GDN) has base slot base_qsa[l] or base_gdn[l] (its pass 0 slot), computed in build_loop_schedule as the ordinal among layers of its kind.
   - Extra rows: pass p in 1..T-1 uses extra_row(kind, I, layer_hi, p, h, rank) = kind_below(kind, I, layer_hi) + (p - 1) * h + rank, with h = kind_in(kind, I, core_start, core_end) and rank = kind_in(kind, I, core_start, l). Pass 2 in the human numbering is p = 1.
   - Copy for a skipped window (B0, first thing after the split, before the coda): for every core layer l, dst = extra_row(... p = 1 ...), src = the base slot of l. QSA: the K/V cells of the window's positions pos0 .. pos0 + T - 1 (the cell index is the position; read the cell layout of the qsa state in SessionState::qsa_states before writing the copy). GDN: the recurrent state (gdn_floats per slot, from SessionState::gdn_state) and the conv history (ssm_d_conv - 1 columns). Source is the pass 0 slot after the window's last token (the state after the window); destination is the pass 2 slot.
   - Open question for N > 2: which pass's values each later slot takes. Plan: copy the pass 0 values into every extra slot, and check the N = 3 identity against measure.
   - Cost: one device copy per core layer and per window (state size per layer: gdn_floats x 4 bytes per GDN layer; the QSA copy is T cells per layer). Measured: no.
9. Shadow rotation: a share of eligible windows still takes B1 and the window's change s[1] is compared to the bound after the window (loop_skip_window already has it). Share = 1 / n_need, n_need from the learner's noise floor (Learner::pairs_needed in loop_own_learn.hpp: the count at which the trial resolves an effect as large as the noise floor). Clamp to at least 1 (every eligible window shadowed while n_need is 1). The rotation is deterministic: window k is a shadow when k mod n_need == 0, counted over eligible windows only.
10. Held-out gate: the device word is forced to 0 until the learner's held_ok is true (the host writes theta and bound as "disabled" values, so the kernel writes 0 without a branch in the graph).
11. Tests the next session should run: (a) build with the split off and confirm the single graph's node count and the tokens are byte-identical to before the change; (b) STRATA_LOOP_SKIP=on with a rule forced to skip everything (a test-only env, removed afterwards) against STRATA_LOOP_SKIP=measure on the same prompt: tokens identical in the shadow windows, and differences only where a skip was taken; (c) a long session run with STRATA_LOOP_SKIP_RISK at its default, comparing the answer text.

### 9.12 What was built: the per-window pass choice (STRATA_LOOP_SKIP=on = skip, STRATA_LOOP_MORE=on = more)

Status: written by reading, NOT built and NOT run on a GPU (this tree was edited without a compiler or a GPU). Everything below is the intended behaviour; the test plan at the end is what proves or breaks it. 9.9 to 9.11 above are the history: 9.10's blockers are removed by the chain below, 9.11's plan was followed for the split and the host walk, and deviated from where noted.

**Two independent buttons.** SKIP (`STRATA_LOOP_SKIP=on`): a window may stop after the first pass. MORE (`STRATA_LOOP_MORE=on`): a pass beyond the second runs only while the window is still unconfident after the pass before it (the confidence rule below; the change-between-passes rule this section first described is replaced). Both are EXPERIMENTAL and off unless set (release looper.v2.1: a stop saves 1-7 ms of ~200 ms on the 12 GB card, validation needs several hundred shadow windows, and answers changed in some runs). `--loop-auto` / `--loop-passes auto` only measures the cap and does not turn them on; the cap is `--loop-passes N`, or for `auto` measured (half of the free VRAM plus RAM against the K/V and GDN state one extra pass adds, at most 8, for a file adapter at most its trained T_max; generate.cpp prints the numbers in one line). skip-only: k in {1, N}; more-only: k in {2..N}; both: k in 1..N. `--loop-passes N` without the buttons is unchanged (every window runs N passes, the single graph).

**The window is a chain of graphs.** `capture_seg` (verify.cpp) records record_window again beside the single graph (which stays as the fallback for every path that cannot chain: a prelaunched window, the pipelined path, a layer split, a batch):
- pass graphs P[0..N-1]: ONE recording with `seg_rec_ = 1`. At the core exit of pass j < N-1 (the step with `save_mprev_after`: R and R_mprev_ are materialized, nothing is pending) `seg_at` joins the look-ahead stream, ends the capture and begins the next pass graph. P[0] holds the prelude and pass 0, P[N-1] the last pass, the coda and the head. (The first version also recorded an early-exit readout graph RO[j] at each cut; it is gone, see "Ground truth".)
- fin graphs Fin[j], j = 0..N-2 (stop after pass j): `seg_rec_ = 2`. The same record_window walks the whole schedule (so every host-side local the later steps read is what it is in a full window), the capture is ended and DROPPED at the last pass's core exit, a new one begins, the state fill (`seg_fill`) is recorded, then the coda and the head. The coda and head are the same code as in a full window.
- Why separate graphs and not a conditional node: stream capture cannot make a conditional node (9.10). With the confidence rule the decision is known at LAUNCH (below), so the host just launches the graphs back to back on the one stream (`seg_decide` launches the next P[j+1] or Fin[j] at each cut; no device decision kernel, no mapped decision word, no spin, no host round trip; `loop_seg_decide` in native_router.cu is no longer called). The thresholds are plain host floats (`seg_thr_h_`) the learner writes between windows, so nothing is recaptured. Every launch is bracketed by two events (read after the window's sync) so the learner has the ms of each readout, pass graph and fin graph.
- The host walk (run): in the zero-doorbell graph the decisions are the only host steps. In the doorbell graph the loop serves step k, and at the step that ends pass j it takes the decision; on stop it jumps k to the first coda step. This is safe because every doorbell, plan and flag word is an "at least" word (wait_flag_ge) and the coda's tickets are higher than the unrun steps'.

**State consistency of a window that stopped early (what the next window expects).** Every core layer visit of pass p owns a state slot. The next window's pass p reads it as the history of every token up to now, so a pass not run must still be advanced. `seg_fill` gives each pass NOT run the same update the last pass that ran (jrun) gave its own slot:
- QSA layer: the K and V rows the layer stored for pass jrun are kept (`seg_kv_`, one copy per core QSA layer, overwritten by each pass so it holds the last run pass's) and appended to the slot of each later pass with the SAME append kernels at the SAME cells (all formats: fp16, int8, q4, hybrid, with the host mirror); the indexer's key rows (staging, already per visit) are copied to the slot's rows, the tail snapshot is taken and the indexer append runs, exactly as the window does for a visit it runs.
- GDN layer: the visit's staging rows (qkv, conv output, gate, beta) are copied from pass jrun's to the slot's. A one-token window that commits itself (`window_self_commits`) also advances the slot's conv history and recurrent state with the window's own two kernels; a longer window leaves that to the commit graph, which replays the staging rows of every visit and so applies the copied rows to the slot's own earlier state.
- So the slot of a pass not run continues from ITS OWN history with the INPUTS of the pass that ran. That is an approximation of what the pass would have stored (it is what skipping means), and the only one: nothing else of a pass outlives its window (the pass-1 record lp_orig_/lp_sub_ is written by pass 0 of the same window, so record types 4, 6 and 8 are fine; R_anchor_ and R_mprev_ are rewritten at the start of every window; LoopCD is refused because it reads the first pass's output after the last pass).
- A stopped window's R after the core is pass jrun's output, and the coda and the head run on it: k passes means k passes of the loop.

**What decides: the confidence rule (replaces the change-between-passes rule).** The old rule stopped a window when the change between passes was small (cut 0: the entry change against a bound; cut j: pass j's change against the risk quantile of measured changes). With the default risk 0.1 that bound sat at the bottom decile, so about 90% of windows were above it and nearly every window ran every pass (leg M5's histogram was 3:338): a large change is no evidence that another pass helps. The stand-in error was considered as the signal and dropped (it is never zero, so it cannot say "enough"). The signal now is how decided the model already is.
- **Live signal c** (free, known BEFORE the window launches): the smallest drafter probability over the window's draft rows. generate.cpp computes it from the SAME `dprob` values the re-check by draft confidence buckets (`g_bk` / `g_pv`: the rows whose `fp_bucket` is not `gate::kNone`), one source, no second computation, and hands it to the verifier with `Verifier::set_pass_confidence(c)` just before `ver.run` (a plain host double; run() consumes it, so a caller that hands none leaves NaN). A window with no drafter probability (one token, a suffix or chain draft, the first merged window, a path that does not hand one in) has c = NaN: it runs every pass and is no sample (the exit line counts the windows with a confidence).
- **The decision rule is the USER's threshold, the re-check gate's P_HI; nothing learned decides.** A window is CONFIDENT when every draft row classifies Confident under the current P_HI (`gate::classify(bucket, p, p_hi)`: p >= p_hi; recheck_gate.hpp), i.e. when c, the smallest draft-row probability, is at or above P_HI (c is computed in generate.cpp from the same `g_bk`/`g_pv` the gate reads; the verifier reads `route_resident_cfg().gs.p_hi` live). P_HI starts at kPHiDefault 0.9 (clamp_p_hi'd 0.6-0.95; STRATA_RECHECK_P_HI sets it; it is parsed with the config whether or not the re-check is on) and is STATIC when the gate is off (the default: STRATA_FRAGILE_RECHECK off); with the gate on, its rule 5 moves it against measured flip rates and the pass choice follows the live value. The log line says "static" or "live". The old learned-threshold ladder (`conf_verdict`) is still computed per cut and printed beside the verdict ("for comparison the learned ladder would use c >= ..."); it decides nothing. STRATA_RECHECK_P_HI has an About row (it had none).
- **Plan at launch** (`seg_plan_window`, at the start of `run`, before anything is staged): a shadow window (below) probes and then runs every pass; until every owned cut is VALIDATED every confident window is a shadow (below), so the learner's cadence only applies after validation; otherwise the window stops after the first owned cut that is VALIDATED (armed; the verdict below) when c >= P_HI (SKIP owns cut 0, MORE cuts 1 .. N-2). The host knows the whole plan before the first graph goes out, so the chain's graphs are launched back to back with no device decision and no host spin; the doorbell loop still jumps to the coda at the stop cut.
- **Ground truth, in SHADOW windows only: the TRUE stop path (probes).** A shadow window, before it runs every pass, runs `run()` again for every owned cut j on the same tokens and positions as a GENUINE stop after pass j (`seg_probe_shadow`: `seg_probing_`, `seg_plan_window` gives the probe stop cut j): the pass graphs up to j, the fill, the CODA and the head, through the host walk and the doorbell protocol a stopped window uses (doorbell or all-resident path alike, because it is one). The tokens it put out are copied (`seg_probe_tok_`), the indexer tails are rewound (`seg_restore_tails`), and the window then runs as an ordinary full chain. A sample is (c, miss), miss = 0 when the stopped window's ROW 0 equals the full window's ROW 0, else 1 (the validated quantity, since STRATA_LOOP_SKIP/MORE were fixed on 12 Dec: the every-row agreement, the tokens the stopped window EMITS, is kept for the log only, where rows past the first unconfirmed draft are never emitted and do not count). A probe that did not stop where planned (the walk ran a single graph) invalidates the shadow's samples (it would agree with itself).
- **Why the first version measured nothing, and what replaced it.** The first build compared an EARLY-EXIT READOUT (the residual at the core's exit through the final mixer and the quantised head, coda skipped) with the final token. A real stop still runs the coda (the layers after the core, a third of the model), so that comparison measures what no stop does; it gave agreement 0 of 16-60 shadow samples in every leg (`no confidence threshold clears the training samples ... agreement 0`), which is the expected result of comparing a coda-less lens with the final token, not a property of the model. The readout graphs, `seg_readout`, `seg_ro_` and the real-head argmax slot are removed; there is no lens comparison and no pre-filter (none was justified: a lens that skips the coda says nothing about the coda's correction).
- **State consistency of a probe followed by the full window** (T >= 2, no self-committing window; the caller refuses otherwise and the shadow waits). A window of two or more tokens does not advance the GDN conv history or recurrent state; only the caller's commit (`commit(n_keep)`, which a probe never reaches) does, from the staging rows. What the probe leaves: GDN staging rows of the visits it ran (and the fill's copies to later passes' slots), K/V cells of every visit slot at the window's positions, the indexer's state, the residual, R_mprev_, scratch, logits and tokens. The full window writes the GDN rows, K/V cells, residual, scratch and logits again before anything reads them. For the indexer (12 Dec): `seg_probe_shadow` saves the whole per-visit indexer state before each probe (`seg_save_tails`: the tail, the dead key, the pooled rows and the block position, one stride per visit in `seg_tail_save_`) and `seg_restore_tails` puts it back after the probe: the tail from `tail_snap_` (the window's own snapshot, which the commit would otherwise restore), the other three from the save. `seg_fail` rewinds the same four. Each QSA visit's `lp_skip_` sums are zeroed at the start of every run (`la_learn_before_launch`), so no probe's pass sums reach the next window. `lp_sube_` (the own learner's stand-in error sums) is cumulative: a stopped run's sums are absorbed into `sube_snap_` (`own_learn_window`), so the next full window's difference does not count them. Host side: doorbell/flag/ticket words restart with every window (as after any stopped window); expert reads, the VRAM cache and the look-ahead see the probe's picks as touches (statistics only); `spec_q_`/`spec_nq_` (consumed by the head's sampling) and the window count are put back; a window with judged sampling (`spec_q_` set) is not probed. The probe counts as a stopped window for the own learner (it teaches nothing) and the STRATA_LOOP_SKIP=measure sums (its pass sums are real measurements of the passes it ran); the pass-choice learner takes only its graph times. Unverified by a run.
- **The shadow guard (measurement, and a withdrawal only on proof)** (`own_learn::conf_verdict_fixed`): of the shadow samples with c >= P_HI (confident), the held-out ones (`held_index`) give a miss rate, its standard error and kZ90 (the same one-sided 90% normal quantile the ladder uses: mean and standard error, not a Wilson interval). (12 Dec) No cut stops a window until it is VALIDATED: the held-out confident samples, judged on ROW 0, clear the risk (mean miss + kZ90 x se <= STRATA_LOOP_SKIP_RISK, i.e. the one-sided 90% bound on the disagreement of row 0 is at or below the risk, with at least validation_min_n(risk) held-out samples: the derived count at which zero disagreements already bound the rate at the risk, 22 at risk 0.1, not 2). Until every owned cut is validated EVERY confident window is a shadow (`seg_plan_window`), so the samples arrive at the drafter's confidence rate rather than at the cadence, and every window that is not a shadow runs every pass. A validated cut is WITHDRAWN (not validated any more, every window runs every pass, one log line) when miss - kZ90 x se > STRATA_LOOP_SKIP_RISK; it validates again when that stops being true (the verdict is refreshed whenever the samples or P_HI change). States in the log: armed by the user's threshold, not yet validated: windows run every pass (shadows only); the samples neither validate nor prove it worse yet (not validated); validated by the held-out row-0 check; WITHDRAWN (not validated, until it validates again). The log's "every row (log only)" agreement is the old every-token number, not a validation input. The agreement per cut (all samples, the confident held-out ones with their standard error, the number of samples, the confident share) is printed at each state change and in the exit line. SAFETY NOTE: the default is not conservative. The guard needs 2 held-out confident samples (held-out indices 0, 3, 8, 15, ...: the 2nd arrives at the 4th sample), the held-out check is a one-sided 90% bound on a handful of samples, and one shadow window comes only every ceil(1/risk) = 10 windows (more when the probes are dear): a bad threshold can stop many windows before a withdrawal is proven, and a stopped window's wrong token IS emitted (the accepted tokens are the stop path's). A stricter default (armed only after a validation) is one line in seg_learn (state 1 -> no thr).
- **The pays-check is a log line and the cadence's input, not a veto**: (share of windows it stops = confident share x share of windows with a signal) x (ms a stop saves) against the probes' average cost per window (the probes run only in shadow windows: their wall ms / `every`) is printed ("the stops would / would not pay for the probes"); the probe cost sets the shadow cadence (below). It never disarms the user's threshold. The probe cost is the TRUE shadow cost: the wall time of each stop-path run (host start to host end, the sync and the host walk included), per owned cut, summed over a shadow window. A stop saves the passes after j at their measured graph times (the last of them includes the coda and head, as the fin graph does) minus the fin graph's measured time; the probes are genuine stops, so the fin graph and the early pass graphs are measured by them.
**Event bracketing (the 0.235 / 1.153 / 2.346 ms spread of identical legs).** The old timing recorded an event BEFORE each cudaGraphLaunch and one after: the first event executes when the stream reaches it, so the clock started when the HOST enqueued and a late or slow launch (a doorbell round trip, the thread beside the expert workers) was counted as graph time. Now each launch records one event after it, and a graph's time is the interval from the previous graph's end event (the window's start event for the first) to its own end event: the GPU span, in which a gap the host left is included on purpose (it is what continuing the window costs). By reading, not by a measurement.
- **Shadow cadence**: until every owned cut is validated, every confident window is a shadow (no stop is taken before validation). After validation: one confident window in `every` (a due shadow waits for the next CONFIDENT window, since only confident windows can stop and the guard judges those), every = ceil(1 / risk), stretched to ceil(shadow probe ms / (risk x best saving ms)) when a shadow's probes cost more than the risk share of the best saving (logged when it changes by 2x). A shadow that is due waits (stays pending) for a window that has a confidence and is not a re-check window.
- Own learner: a window that stopped early measured only the passes it ran, so `own_learn_window` returns for it. The own parameters are per extra pass already; the saved file loads across pass counts (loop_own_load).

**The re-check coexists (STRATA_FRAGILE_RECHECK, off by default; with it off nothing here changes).** `route_budget_window` sets `win_pass_all` for: a control window (win_kind 1 fragile, 2 mask), a cut's exact successor (win_kind 3, whole-window or row-only), an audit window (route_gate_rows' `audit`), and a window the gate holds rows of (its hold bits are non-zero: the drafter is unsure of a row). `seg_plan_window` consumes it: c is dropped, so such a window runs every pass, is never a shadow (an audit window is therefore NOT a shadow: it measures noise and must be plain; a due shadow waits for the next window) and enters neither the thresholds nor the shadow statistics. The cut decision after a window uses `dyn_gap_`/`row_shift`, which the fin graph writes from the coda and head it really ran: a close call after a stopped (fewer-pass) window is judged on the logits that window has, and its row_shift counts the stand-in moves of the layers it ran (the mechanism is unchanged; only the visited layers differ). The exact successor runs every pass.

**Cost report (exit line).** `strata loop confidence cut j ...`: shadow samples, mean c, agreement of the stop with the full window (all samples), P_HI (static or live), the confident held-out agreement, the learned ladder's threshold for comparison, state (armed / held-out met but does not pay / held-out not met / stops disagree), windows stopped there, stop-path probe wall ms, pass-graph ms, fin-graph ms. `strata loop confidence cost`: wall ms of a shadow window's probes, their total and its share of the chain windows' GPU time (events), the cadence. The `windows by passes run` histogram is the effect.

**Refusals (one log line each; every window then runs every pass).** No coda after the core; LoopCD set; a layer split, cyclic stage or next stage; a batch window; the look-ahead learner (STRATA_LA_LEARN); profiler, stage timers, draft trace; remote helpers (one line per cause per start, not per window size). The PCIe balance (device stamps only; the skipped steps' stamps stay zero and `run` clears their host arrays), the latent branch (an "at least" doorbell) and the later-pass device plan (`run` raises the CPU flag to the last skipped step's value at a stop, so the coda's first step does not wait for a flag nobody rings) coexist with a stopped window (by reading; the exit line also shows the chain windows by window size). The prelaunched and pipelined paths run the single graph (every pass) and count as k = N windows.

**N > 2.** The schedule (build_loop_schedule, extra_row) assigns slots for passes 1..N-1 by one rule; loop_visit_count and the session carve use the same count; R_anchor_/R_mprev_ are per window (not per visit); the record is per core layer. The code has no 2-pass assumption except the borrowed adapter's LoRA slot clamp (t_max), which the auto cap respects. Unverified by a run.

**NOT done, exactly why.** (1) Per-row skipping stays impossible (9.13): the confidence is the window's minimum. (2) The commit-batch path and batch windows are not chained (refused). (3) No device conditional graph: not needed, the plan is known at launch. (4) The cap formula is a bound, not the engine's own session sizing (which runs later and can still refuse). (5) Never compiled: expect compile errors; look first at seg_at/seg_fill in record_window, capture_seg, seg_plan_window/seg_decide/seg_probe_shadow/seg_restore_tails and the run() launch block (the plan and the probes at the top, the compare before loop_skip_window). (6) The probes need a plain launch: a window that is prelaunched or pre-staged, split, overlapped, one token (self-committing), or sampled with the judged rejection test is not probed (it runs plain and the shadow waits); with no probe there is no sample, the user's threshold still acts. (7) Windows with no drafter confidence (T = 1, suffix/chain drafts, first window, callers other than the main decode loop) never stop and are no samples: on a workload of mostly such windows the rule does nothing, and the exit line's "had a drafter confidence" count says so. (8) The unused `loop_seg_decide` kernel and `seg_acc_` triples (still written by loop_after) are left in place; nothing reads them.

**GPU test plan** (3-question panel and an 8k prose prompt, greedy, distinct prompts per arm because the prompt cache persists, STRATA_LEARN_PROFILE=0):
1. Build; no STRATA_LOOP_SKIP/MORE, `--loop-passes 2`: tokens byte-identical to the previous build.
2. `STRATA_LOOP_SKIP=measure` vs `STRATA_LOOP_SKIP=on`, `--loop-passes 2`: the first 16 windows identical; the lines "captured the pass-choice chain" and "the per-window pass choice is on"; the exit line "strata loop pass choice: ... windows by passes run" is the fire rate (expect few on a workload with no window below 0.1).
3. Skip-on vs skip-off greedy output on a repetitive prompt (high drafter confidence): identical in shadow windows, differences only after a k = 1 window; look for the "STRATA_LOOP_SKIP on: cut 0" line (first: armed by the user's threshold, not yet validated; later its state change: validated / inconclusive / WITHDRAWN, with P_HI static or live, the confident held-out agreement and its se, the learned ladder for comparison, the probe ms and the saving), and the "confidence cost" exit line. Agreement is no longer 0: it is the stop path's emitted tokens against the full window's.
4. `--loop-passes 3` fixed: no crash, same tokens as before. `--loop-passes 3 STRATA_LOOP_MORE=on` on the 8k prose prompt and on the list prompt: after the shadow samples a "STRATA_LOOP_MORE on: cut 1" verdict line; the "windows by passes run" histogram is NOT "everything runs the cap" unless the early exit really disagrees with the last pass (then the verdict says "no confidence threshold clears" or "does not pay" and the cap is kept, which is the correct answer); read the answers against fixed 2 and fixed 3, tok/s, and the readout share of the chain windows' GPU time.
5. `--loop-auto` (cap auto): the "--loop-passes auto" line (per-pass MiB, room, cap), k in 1..cap, tok/s against fixed 2; with the doorbell graph (experts not all resident) AND with all experts resident; T = 1 and --spec windows (T > 1: the commit graph replays the copied staging rows).
6. An own-mode file saved by a 2-pass run loads into a 3-pass run ("loaded ..." not "another loop shape").
7. A long context after stopped windows: no divergence beyond what the shadows measure, against `STRATA_LOOP_SKIP=off --loop-passes 2`.
8. Re-check together with the pass choice: `STRATA_FRAGILE_RECHECK=1 STRATA_LOOP_SKIP=on` (and with `STRATA_LOOP_MORE=on --loop-passes 3`), `--mtp` on so drafter probabilities exist, greedy, distinct prompt: the re-check's counters (cuts, flips, control re-checks) in the same range as with `STRATA_LOOP_SKIP` unset on the same prompt; no verdict sample comes from a control, exact-successor, audit or held-row window (the "had a drafter confidence" count is below the window count by at least those); a cut after a stopped window re-runs exactly (kind 3) with every pass. With the re-check off the run is identical to leg 3.

### 9.13 Per-token skip (STRATA_LOOP_SKIP=token): still log-only, and why

Skipping the decisive rows of a window and recomputing the uncertain ones is not built; token stays a log-only rule (the window rule of 9.12 is now the drafter-confidence rule; a per-row version would need a per-row confidence readout and the same per-row state fill, with the blockers below). The exact blockers:
1. The GDN recurrence is sequential over the rows of a window AND across windows: row t's state update needs row t-1's. A row left out of pass p still has to advance pass p's GDN state with some input, so it cannot leave the sequence; the only exact input is that row's pass-p mixer output, which costs the same as running the row.
2. The graph shapes are fixed at capture (a row count is baked into the batched GEMVs, the MoE plan and the attention launches); a compacted pass needs a graph variant per surviving-row subset (or kernels that read a device row count and still launch the full grid, which saves nothing on the dense GEMMs).
3. A window of one token (the common decode case) is already a window: token and window skip coincide there. Only windows of T > 1 (speculative verify) could gain, and those are bounded by T <= 8.
The design that would unblock it, as an opt-in with a stated approximation: rows judged decisive take the same fill as a stopped window (QSA: the kept K/V rows of the last run pass appended to the slot of the unrun pass; GDN: the unrun pass's recurrence advanced with the row's staging inputs of the last run pass, in order, by gdn_step_norm_multi over a gathered row list), the surviving rows run pass p compacted into a per-count graph variant (T <= 8: at most 8 variants), and the decision is the same entry change per row (loop_row_*). The approximation (a skipped row's pass-p state comes from the last run pass's inputs) is 9.12's, and would be logged at start as "token skip approximates the GDN state of skipped rows". Not shipped: nothing measured says it pays on T > 1 windows, and a silent approximation is not allowed.

### 9.14 The pass choice on the prompt read (STRATA_LOOP_SKIP=measure|on; written by reading, NOT built or run)

Code: src/prefill/prefill.cpp (`PfLearn`, `PfRun`, `pf_cut`, `pf_unit_done`, `pf_fill_chunk`, `pf_fill_gdn`, the driver loop in run_impl, the measure at the pass end in run_chunk, the retention in the QSA visit); src/prefill/kernels.cu `rows_rel_change`.

**Unit and decision point.** A layer-major read walks the plan step by step, each step over every chunk of the segment (a segment is one `run_impl`: the whole prompt, or a RAM-sized piece of it), so pass 1 runs over the whole segment, then pass 2. The decision is ONE per segment at the pass boundary, on the host between the two walks: no captured graph is involved (prefill launches kernels one by one). It costs one `cudaStreamSynchronize` per segment (the row changes were copied to pinned memory on the compute stream). A chunk-major read (a prompt that cannot be layer-major) decides per chunk at the first step of each later pass. Skipping is stepping the plan index past the extra passes' steps; the coda reads R, which the last run pass left (host copy in layer-major, `m.R` in chunk-major).

**Signals (per row, on the device).** At the end step of pass j (`save_mprev_after`): j = 0 the entry change |m_0 - anchor| / |m_0|, j >= 1 the pass's change |m_j - m_(j-1)| / |m_j| (decode's definitions; `rows_rel_change`, one value per row, NaN for a row without energy). Layer-major: the reference is on the host (under the checkpoint alias R_mprev was the FFN scratch since the visit began, and R_anchor was overwritten by other chunks), so it is uploaded into R_anchor's place, idle at that point (the window save_anchor_after writes it in); about one residual per chunk and pass over PCIe, less than the entry upload of the pass that a stop saves. The per-row values go to pinned RAM through `m.lo` (the hyper-connection scratch, idle after the write).

**Summary and rule.** A unit's summary is the (1 - risk) quantile of its rows (risk = STRATA_LOOP_SKIP_RISK, default 0.1): at most the risk share of the rows may lie above the threshold, a unit of fewer than 1 / risk rows is judged by its largest row (one uncertain token keeps the pass), and a NaN row counts as infinitely changed. The maximum is not used for a long segment because it is set by the attention-sink token and the like, which would keep every segment on every pass. Pairs (entry summary, pass-2 summary) of the units that ran pass 2 feed `own_learn::skip_verdict` with eps = the risk quantile of the pass-2 summaries (`pf_bound_of`), held-out checked at one-sided 90%, armed after kPfMinUnits = 16 units; the unit stops after one pass when its entry summary is below theta0. Every ceil(1 / risk)-th unit is a shadow (never stops at the entry cut); where the rule would have skipped it, its real pass-2 summary is compared with eps, and when the failures exceed the risk share at one-sided 90% theta0 is capped below the smallest failing entry summary and "skip bound tightened" is logged. All of this is `PfLearn` in the Prefill's Impl: its own sample sets and thresholds, never decode's (decode's are in verify.cpp). It persists over the reads of a serve. Consequence: a serve needs 16 segments before the first stop (an 8k prompt is one segment under the checkpoint alias, a 100k one a few): the prompt reads arm slowly, and the log says how many units are measured.

**State of a stopped unit.** (K/V) a core QSA layer's K and V rows as the append consumed them (post rotation) and the indexer key rows are copied to pinned RAM at every visit, so the copy holds the last run pass's rows. On a stop, per chunk in order, they are uploaded into the visit's scratch and appended to each later pass's slot with the visit's own append calls at the same cells (fp16, int8, q4, hybrid; host mirror and resident pages through the same `host` argument; no staging pool) and the indexer batch append: exact for those rows, the slot's indexer tail and pooled blocks advance as a run would have advanced them. (GDN) the recurrence cannot be advanced without that pass's inputs (qkv, conv output, gate, beta: about 400 KB a token for the core, too large for a prompt), so the later passes' conv history and recurrent state are COPIES of the last run pass's state after the unit: an approximation that replaces the slot's own earlier history; printed once ("a unit that stops after k passes ..."). Nothing else of a pass outlives its visit: the pass-1 record (types 4/6/7/8, host spill nrec) is written by pass 0 of the same read, R_anchor / R_mprev are per read, so a stop leaves them unread. The K/V rows cost 4.6 KB per token and core QSA layer of pinned RAM (about 18 KB a token for 4 layers); they are taken only when the learner is armed and the segment is not a shadow, are counted in the layer-major admission, and a read where they do not fit runs every pass (one log line) rather than taking a shorter segment.

**MORE is off on the prompt.** Passes beyond the second need a confidence signal; prompt segments produce no token except the last row, and a change-based rule runs nearly every pass. STRATA_LOOP_MORE=on prints one line per read ("prefill: more passes need a confidence signal that prompt segments do not have") and the read keeps its fixed pass count; the learner keeps the more fields (always off) so it can be revived in one place. N > 2 with skip only: a unit runs 1 or N passes. The per-token loan bytes have no per-pass term (the checkpoints are per read, the record per core layer, read by every later pass); the per-pass state is the session carve (`loop_visit_count`), which the prefill reads through the plan's slots.

**Refusals (one line per cause per read; the read then runs every pass).** co-prefill; a cyclic layer split; a layer split or pipeline stage; a peer or helper GPU; LoopCD; the routed-stream walk; STRATA_KV_PREFETCH; a later pass's slot not allocated; different K/V formats among a layer's passes; no pinned RAM for the buffers. On the default 3060 setup (own mode, 262144 context, alias, K/V streaming, RAM tier, CPU share below 1024 tokens, stand-ins) none applies: streaming is handled by the append's host argument; the RAM tier only matters through the admission of the kept rows.

**GPU test plan.** Prompts of 8k and 100k, layer-major (default) and chunk-major (STRATA_PREFILL_CHECKPOINT_ALIAS=0 with a one-chunk prompt), distinct prompts per arm (the prompt cache persists), STRATA_LEARN_PROFILE=0: (1) off vs measure: byte-identical answers, the "STRATA_LOOP_SKIP measure (prefill)" deciles and shares; (2) on, repeated reads until "the held-out check is met" (16 units); the unit histogram "units by passes run", prompt-read tok/s against fixed 2 passes, the answers read against `off` (and a long-context question that needs the prompt's K/V after a stopped segment); (3) shadow checks and "skip bound tightened" lines; (4) `--loop-passes auto` (cap > 2): units run 1 or N; MORE on prints its refusal line; (5) the RAM-short case (kept rows not admitted): the line, same speed as off; (6) no-loop and STRATA_LOOP_SKIP unset: tokens and logs unchanged.

### 9.15 About-page text of STRATA_LOOP_SKIP (full text, moved from the row)

The About-page row keeps a short summary; the full row text as it was is kept here, verbatim.

off runs every later pass for every token (the default). measure records, without changing any output, how big the second pass's change is. on is the SKIP button of the per-window pass choice: a decode window that is confident stops after one pass, and the passes it did not run get the state the next window expects (the same K/V and GDN update from the last pass that ran). Confident means what the re-check gate calls confident: every draft row's drafter probability is at or above the gate's P_HI (0.9 at the start, static when the re-check gate is off, moved live by the gate's rule 5 when it is on; STRATA_RECHECK_P_HI sets the start). The rule is armed from the start by that threshold, but it stops nothing until shadow windows validate it: until then every confident window is a shadow, which runs the stop path for real (the same window stopped after pass 1, coda and head included), keeps the tokens that window emitted, rewinds the probe's indexer state, then runs every pass, and every other window runs every pass. A cut validates when its held-out confident shadow samples show that the stop's ROW 0 is the full window's ROW 0 in at least 1 - the risk of the cases (the same one-sided 90% bound as the other learners); a validated cut is withdrawn (every window runs every pass, one log line) when that stops holding, and validated again when it recovers. A window with no drafter probability (one token, a suffix or chain draft, the first window) and the re-check's own windows (control, exact successor, audit, held rows) always run every pass. Until every cut is validated each confident window is a shadow; afterwards one window in 1 / risk or fewer when the probes are dear, the exit report prints the probe cost against the saving, and the best learned threshold for comparison; neither decides anything. It is used with the single stage only (not with a layer split, a batch, LoopCD, the PCIe balance or the later-pass device plan: one log line names the blocker and every window then runs every pass). It works with the look-ahead learner: a window that stops early trains the learner nothing (its later visits did not run), and the learner's report counts those windows apart. The log reports the fire rate. token only learns and logs the same rule per row: a row cannot skip a pass inside a window because the GDN recurrence of the later rows reads it (docs/OWN_MODE_LEARNER.md 9.13). It applies to the prompt read as well as to decode: measure prints, per prompt read, the per-row change deciles of each pass (labelled prefill); on makes one decision per segment of a layer-major read (per chunk of a chunk-major one) from the (1 - risk) quantile of the segment's row changes, against a threshold learned from the prompt reads' own samples (never decode's), with the same held-out check, 16 units before it arms and shadow segments that run pass 2 anyway. A segment that stops after one pass keeps the later passes' K/V rows (the last run pass's, appended through the same kernels) and copies the GDN state of the last run pass into theirs: an approximation, printed once. token reads as measure on the prompt. Applies only when a loop adapter is loaded.
