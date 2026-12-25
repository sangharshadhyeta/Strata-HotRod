# LOOP-SIGNAL.md — a router-state signal for looping

> **Follow-up 25 Dec (the edge hunt): [LOOP-SIGNAL-2.md](LOOP-SIGNAL-2.md).** Every model-state channel in the
> D ring tested at the loop start: none marks the edge (all change-point AUCs 0.37–0.59). The state gate is
> real but weak: top-1 expert change rate, AUC 0.762 per reply, 87% of looping replies above the unflagged
> median vs 50% of normal. The drafter's spec acceptance points the owner's way (looping 0.815 vs 0.792, AUC
> 0.61, 0.75 in short replies) but is logged at request end, so it cannot fire online today.

The duo branch's loop detection keys off text identifiers only (n-gram / char repeats).  This note mines the
engine's own state instead: the capture ring's kind-D records (SPEC-capture §D) carry, per layer, the router's
top-32 expert ids and logits, every 8th decode token, for real traffic.  The question: does the router state
carry a signal that separates looping answers from normal ones, and can the engine compute it on-device?

> **CORRECTED 25 Dec (per-reply retest).** The ring's `req` id is not one reply — the largest covers 1.84 h
> (24 086 samples, 130 pauses over 2 s), and this note labelled those long multi-reply stretches as looping or
> normal. The per-reply numbers below (AUC 0.771 / 0.805, the medians) are artifacts of that granularity. The
> per-reply retest — 1388 replies cut by each step record's own decode window, 82 looping — finds the drift
> signal at chance (AUC 0.314 pooled, 0.41–0.47 within length groups) and nothing moving at the loop start.
> Only top-8 carry-over separates per-reply (AUC 0.690, holds within length groups), and it is a whole-reply
> trait, not an onset marker. See the correction section at the end; the on-device sketch below is valid as a
> mechanism but has no signal worth firing on yet.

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

## Correction (25 Dec): the per-reply retest

The retest (report `/root/.claude/jobs/743230e4/tmp/duo_signal_test_report.md`, scripts
`/root/.claude/jobs/743230e4/tmp/duo_signal/offline3.py` and `carry.py`) cut the ring's D samples into replies
by each duo step record's own decode window (started+first_event_s to started+total_s; a tool call ends the
reply at the first pause over 1.5 s; check: samples x 8 / host tokens median 1.19). 1388 replies: 82 looping
(trigger fired or text removed), 1306 not flagged. Loop start = the record's `trimmed.to_chars`/`from_chars`
fraction of the reply's samples.

**The fault in the mining above.** The ring's `req` id is not one reply: the largest covers 1.84 h with 24 086
samples and 130 pauses. This note's labels (80 looping / 27 normal) were assigned to those long multi-reply
stretches, so its AUC 0.771 / 0.805 and its "looping requests are short" caveat are not per-reply results. The
per-reply drift medians are ~0.34/0.37, not the 0.136/0.128 above (why the note's medians came out lower was
not established).

**Drift, per reply.** Looping 0.3447 vs unflagged 0.3662 — AUC 0.314 pooled (worse than chance), 0.41–0.47
within length groups. Inside looping replies (W=16, n=68): baseline 0.3548, 16 samples before the start 0.3675,
after 0.3518 — no shift at or before the loop start. As a trigger at 10% unflagged firing: catches 6% (W=8),
4% (W=16), 2% (W=32) of looping replies. As a veto on the text trigger: not selective (a level at the 75%
point of normal windows drops 23% of catches). Composite with carry-over: AUC 0.546.

**Top-8 carry-over, per reply.** Looping 0.1181 vs unflagged 0.1343 — AUC 0.690, and it holds within length
groups (0.68–0.75), so it is not the shortness artifact. But at the loop start (W=16): baseline 0.1316, before
0.1301, after 0.1381 — no shift; the low value is there through the whole reply, so it marks the reply, not
the onset. As a trigger at 10% unflagged firing: catches 28% (W=16), 16% (W=32) — better than chance, far too
weak alone.

**Cause or effect: not supported for either signal as measured.** Nothing changes where the recorded loop
begins. The drift signal's apparent separation in the mining above was the req-id granularity, plus the
length confound the note itself measured (within short replies the AUC fell to 0.67).

**Limits.** Labels come from the text trigger itself, so its false positives count as loops and its misses as
normal. Sampling is every 8th token. Single layers and other features were not tried. The 22-Dec structured-text
false positive is not testable from this ring (it starts 24 Dec 09:07).

**What this sets up.** (1) The capture should record a per-reply id (or reset the ordinal per reply) so samples
join to replies without time guessing — without it, every per-reply signal test pays the mapping cost. (2) To
find the cause, record every token (not every 8th) for a few hand-labelled loops and look at the onset there —
the 8-token sampling may be straddling whatever moves. (3) Until then the text trigger stays, and the drift
signal is not wired into it: a fourth signal that does not separate would add nothing.