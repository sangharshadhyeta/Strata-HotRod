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

- Unset: it starts at 0.1, the value this code always used, kept as the starting point. With STRATA_LOOP_SKIP=measure and own mode, once 16 windows are measured (kStepMinWindows: the median of fewer values moves with one window), the verifier sets it to the median of the measured later-pass relative change, the same quantity as the skip bound. loop_own_step_update writes the device cell the RMS-match kernel reads, so recorded graphs see the new value, and every change is logged.
- Set in the environment: fixed at that value, no update.
- Caveat: in own mode the step is part of the own delta itself, so under measure a derived step changes the own output, not only the measurement. The measure flag is a diagnostic flag; the derived value is therefore not the default of a no-measure run.

### 9.9 Built so far: the live rule, log only (STRATA_LOOP_SKIP=on and token)

- What runs: under `on`, each decode window's sample (smallest router margin over its rows, largest own-delta ratio over them, the first later pass's change) is judged by the rule learned from the windows before it, then added. The rule is own_learn::skip_decide (loop_own_learn.hpp): theta is a 10%..90% quantile of the training margins, the held-out samples (held_index) must agree at the one-sided 90% bound, and the bound is the STRATA_LOOP_SKIP_RISK quantile of the measured changes. `token` does the same per row (the row's change is its last mixer step on the first later pass). The rule is refreshed on a geometric schedule (every eighth more samples); LiveLearner in verify.cpp.
- What does not run: no window or row is skipped. Output is the same as `measure`. The log says "not applied" on every state change and at exit ("would skip", and how many of those kept the change at or below the bound).
- `--loop-auto` (or `--loop-passes auto`) is accepted and runs the cap (2 by default) on every window, as now. The per-window pick is blocked (9.10).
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

Status: plan only. Nothing here is in the tree. Line numbers are as of this writing and drift; the names are the anchors. Build the whole thing behind STRATA_LOOP_SKIP=on (default off), and compare every change against STRATA_LOOP_SKIP=off on fixed, distinct prompts before any skip is taken.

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
