# LOOP-SIGNAL.md — a router-state signal for looping

The duo branch's loop detection keys off text identifiers only (n-gram / char repeats).  This note mines the
engine's own state instead: the capture ring's kind-D records (SPEC-capture §D) carry, per layer, the router's
top-32 expert ids and logits, every 8th decode token, for real traffic.  The question: does the router state
carry a signal that separates looping answers from normal ones, and can the engine compute it on-device?

## The data

- Ring `/mnt/nvme/strata-data/capture`, read 25 Dec 2026: 9.04M D records, 107 requests, 40 layers,
  sampled every 8 decode tokens (median ordinal delta 8.0), 21–25 Dec 2026 real agent traffic.
- Labels: the duo's step records (`/root/.claude/jobs/743230e4/tmp/seq_step/records/step_*.json`, 1996 steps,
  136 looping: `loop_removed_chars` non-zero or `trigger.fired`).  Each engine request was mapped to the step
  whose `started` timestamp covers it (request within 2 h of the step start): all 107 mapped, 80 looping,
  27 normal.  Hand-check of five requests against the covering step: e1964337→step_762 (lrc [1086], fired 1),
  e1514970→step_592 (lrc [1431], fired 27), e2883027→step_1793 (lrc [1026], fired 9),
  e1980047→step_769 (lrc [], fired 0), e1464838→step_565 (lrc [], fired 0).  The mapping is time-based and
  coarse — a step window covers several requests, and a loop usually happens mid-request — so the labels are
  request-level, and the numbers below are request-level medians.
- One caveat measured, not assumed: looping requests are SHORT (median 394 sampled steps ≈ 3.2k tokens, vs
  3059 for normal) — the anti-loop pipeline trims the answer, so the request ends.  Within the short subset
  only (<800 steps, 54 loop / 4 normal) the top signal's AUC drops from 0.77 to 0.67, so part of the
  separation is "this answer is short because it looped", not pure router state.

## Signals tried (per decode step, per layer, aggregated over the 40 layers)

1. **Top-8 set Jaccard with the previous step.**  Median per request: looping 0.119, normal 0.131 —
   AUC (normal > looping) 0.743.  Lagged curves (Jaccard at lag L = L·8 tokens apart, L = 1…256): smooth
   decay 0.13–0.16 at lag 1 to 0.06–0.07 at lag 256, **no periodic peak at any lag** — a text loop leaves no
   period in the top-8 set.
2. **Exact top-8 recurrence** (identical 8-expert set at lag L): 0.000 at every lag for every request.
   The top-8 of 256 churns too hard per token for set identity to ever repeat.
3. **Run length of an identical top-8 set** across consecutive steps: max run 1–4 samples (8–32 tokens),
   median run 1 in both classes; no separation (AUC 0.29).
4. **Router entropy over the top-32** (softmax of the recorded logits, normalized by ln 32): median 0.984
   looping vs 0.983 normal, AUC 0.621.  Saturated near-uniform — the top-32 of 256 barely constrains the
   distribution — weak signal, as in the output-entropy literature (arXiv 2302.06784, the Stable Entropy
   Hypothesis, finds entropy motion at the token level, not here).
5. **Logit drift between consecutive samples.**  |Δ top-1 logit| (per layer, then mean over layers, then
   median over the request): looping **0.136** vs normal **0.128**, AUC **0.771**.  |Δ logit spread
   (max−min over the 32)|: 0.142 vs 0.131, AUC 0.765.  Composite z(dtop1) − z(j8-inertia): AUC **0.805**.
6. **Logit autocorrelation at lag L** (Pearson over the 32 recorded logits, raw and per-layer centred):
   smooth decay, r ≈ 0.95 raw at every lag (the sorted-logit profile is globally stable), centred residual
   correlation 0.15–0.19 at lag 1 decaying to ~0.02 by lag 128.  No loop period here either.

Per layer, the drift signal's AUC ranges 0.41–0.72 (best: layers 9 and 35); the mean over all 40 layers
(0.771) beats any single layer — the signal is in the aggregate, not one layer.

## What the signal is

Looping answers have a **more agitated router**: the top expert's logit swings further between consecutive
8-token samples, and the top-8 expert set is less stable step-to-step, for the whole answer — the decile
profiles of |Δ top-1| are flat across a looping request (e.g. e1514970: 0.12–0.18 in every decile), i.e. the
loop colours the entire generation, not just the looped chunk.  The mechanism is consistent with the loop
itself: the model keeps re-reading the same context, so consecutive windows land on different phases of the
repeated cycle and the router input jumps; normal prose moves the residual stream smoothly.  This matches the
general finding that repetition is legible in internal state, not just in text: Word Salad Chopper (arXiv
2511.00536, repo `wenya023/WordSaladChopper`) detects self-repetition loops on the fly with a single-layer
linear probe on hidden states; self-repetition is likewise measurable inside the model (arXiv 2210.08145);
neural text degeneration into repetition is the classic failure mode (arXiv 1904.09751).  On the router side,
routing patterns are stable and exploitable (arXiv 2506.16419; arXiv 2612.06435) — here the *instability* of
the top expert is the loop tell.

## Recommendation: ONE signal

**Router top-1 logit drift**: `d = mean over layers of |top1_logit(layer, this sample) − top1_logit(layer,
previous sample)|`, sampled every 8th decode token.  Separation on real traffic: median 0.136 looping vs
0.128 normal, AUC 0.771 (0.805 as a composite with top-8 inertia, which is *lower* when looping: 0.119 vs
0.131).  Suggested on-device trigger: fire the anti-loop nudge when the mean drift over the last W sampled
windows exceeds ~0.15 (above the looping median, below the 0.20+ seen on the worst loopers such as e1964337
at 0.197).

## On-device sketch (SPEC-capture §D engine path rules)

The engine already has what is needed: each window copies every layer's router logits into the per-window
buffer on the learner's side stream (`native_router.cu`, STRATA_LA_LEARN), and D samples a top-32 of that
buffer every Nth window.  The drift is a reduction beside that:

- **State:** one device array of 40 floats — the previous captured window's per-layer top-1 logit — in the
  same mapped, pinned host memory the capture ring uses (as `route_cfg_set_budgets` and the copy kernel do).
  Its write index, like the learner's tick, lives in device memory; nothing is baked into the CUDA graphs.
- **Compute:** in the side-stream kernel that already reads the window's logits buffer to form the D sample,
  a tiny extra pass takes each layer's top-1 logit (the buffer is sorted; slot 0 of the layer's row), forms
  `|cur − prev|` against the stored previous value, and accumulates the 40-way mean into a device scalar.
  Update the stored previous value in the same pass.  No second router read, no GEMV, no host call inside a
  window.
- **Readout:** the accumulated scalar rides the existing between-windows drain (the ring's writer thread
  drains mapped memory between windows; the request-end drain already syncs for the last D row).  The host
  side keeps a small per-request window of these scalars and compares the trailing mean against the
  threshold; the nudge decision is a host-side flag write, which the leader flag mechanism already supports.
- With capture off nothing is launched and the graphs are unchanged (node count check, as for C/D today).

## What was left alone

The duo's text-identifier detection, the D/E record formats, the ring.  This note is data only; the
on-device sketch is a proposal, not a change.