# LOOP-SIGNAL-2.md — the edge hunt: every model-state channel, aligned at the loop's start

Follow-up to LOOP-SIGNAL.md and its correction (commit 615c5e4bb). The question here is the owner's: a signal
from the model's internal state that marks the EDGE — the moment a reply starts looping — because that edge is
what the living branch will fire its anti-loop nudge on. Two designs, tested separately:

1. **State gate** — is "giving up" a state the reply is in (whole-reply trait)?
2. **Sharp onset** — does any channel move AT the give-up moment (change-point)?

Plus the owner's framing: the loop is the strongest instance of "engage the larger model's experts" (QDH), and
repetitive text should run the drafter "on autopilot" — high spec acceptance.

Data: the same D ring (`/mnt/nvme/strata-data/capture`, per layer the router's top-32 ids + logits, every 8th
decode token; 229 637 samples / 106 req ids at the 25 Dec run, read with `serve/capture_read.py`), cut into
replies by each duo step record's own decode window exactly as the corrected retest did (check: samples × 8 /
host tokens median 1.19). 82 looping replies (trigger fired or text removed), 1306–1345 not flagged (the ring
grows between runs). Loop start = the record's `trimmed.to_chars`/`from_chars` fraction of the reply's samples;
median start fraction **0.818** — this is the TRIM point, where the repetition began; the text trigger fires at
the end of what was generated (`from_chars` = the reply's length, median 1.00), so the state gate at 0.07–0.41
fires before the loop even begins. Scripts and outputs:
`/root/.claude/jobs/743230e4/tmp/duo_signal/` (`edge_hunt.py`/`.out`, `gate.py`, `composite.py`,
`log_drafter.py`, `rerun_offline3.out`).

## 1. The retest reproduces

Re-ran `offline3.py` unchanged (25 Dec): 82 looping / 1306 not flagged, samples×8/tokens median 1.19,
drift AUC **0.314** pooled (0.41–0.47 within length groups), carry-over AUC **0.690** — the report's numbers
reproduce. The req-id fault reproduces directly: the largest req id (e1988263-1798120050) carries 963 440 D
records = 24 086 samples over **1.84 h** with **130 pauses over 2 s** (18 over 60 s). It is not one reply.

## 2. The onset hunt: nothing in the D ring moves at the loop start

Change-point style, per looping reply: window W before vs after the start, vs the unflagged replies at the same
position (W = 8/16/32 samples = 64/128/256 tokens). AUC is of (after − baseline) per reply, looping vs
unflagged-at-the-same-position; "rate" is the share of looping replies whose after-window exceeds their own
baseline.

| channel (per layer unless noted) | best AUC at start | what it says |
|---|---|---|
| top-1 logit drift, per layer (all 40) | 0.355–0.416 | looping replies' drift rises LESS at the start than unflagged replies at the same position; the mining's best layers 9/35: AUC 0.562 / 0.484 — chance. No layer marks the edge. |
| top-8 churn rate, lags 1–8 | 0.42–0.54 | nothing; unflagged replies churn the same way at the same position |
| top-8 Jaccard, lags 1–8 | 0.46–0.59 | jac1 (carry-over) ticks up after the start in looping replies (0.131 → 0.139, 54% of replies) but unflagged replies tick up too (ratio 0.97) — a position effect, not the loop |
| top-32 logit mean / max / spread | 0.41–0.56 | nothing |
| top-32 entropy | 0.50–0.59 | saturated at 0.983 everywhere, as the mining found |
| top-1 expert id change rate | 0.42–0.56 | no shift at the start: looping 0.916 before → 0.908 after, unflagged 0.895 → 0.892 |
| ids entering/leaving the top-32 (new32) | 0.37–0.39 | looping replies take in FEW new experts at the start than unflagged ones — the opposite of a spike |

Lag structure: no period appears in the looped chunk — top-8 Jaccard after the start vs before, ratio 1.06 at
lag 1 (8 tokens), 1.00 at lag 2, 1.01 at lag 4, 0.97 at lag 8. A text loop leaves no periodicity in the expert
sets, as the mining found at request level.

As an onset trigger (fire when the after-window mean passes the 90th pct of unflagged after-windows, W=16):
top-1 change rate catches 19% of looping replies, churn1 12%, entropy 11%, carry-over 10%, drift 8% — all at
roughly the firing rate you would buy by chance, and none of them fires early in a selective way.

**Conclusion: in the current capture, the EDGE is not visible.** The router state separates looping replies as
a whole-reply trait (below) but does not mark the moment the loop begins. The 8-token sampling may be
straddling the transition (the repetition begins at ~82% of the reply — the trim point — and the text trigger
fires at the end, ~100%; 8 tokens = ~1% of a long reply, so
sampling is not the obvious limiter — the state simply does not move where the text does).

## 3. The state gate: real, weak, and there from the start

Per-reply traits (median over the reply), 82 looping vs 1345 unflagged:

- **Top-1 expert change rate: AUC 0.762 (looping HIGHER: 0.91 vs 0.89)** — new here, stronger than the
  carry-over, and it holds within length groups. Looping replies route to a different top expert every ~9th
  token instead of every ~10th, for the whole reply.
- Top-8 carry-over: AUC 0.691 (looping lower: 0.118 vs 0.134) — reproduces the retest.
- Composite z(change rate) − z(carry-over): AUC 0.754, within length groups 0.66–0.79.

Per-reply gate rates (the owner's question — what share is "in the settled state"):

| gate | looping replies fire | unflagged fire | precision |
|---|---|---|---|
| change rate above the unflagged median (0.90) | **87%** | 50% | 10% |
| carry-over below the unflagged median (0.134) | **83%** | 50% | 9% |
| carry-over below the unflagged 25th pct (0.119) | 54% | 25% | 12% |

So the "gave up" state is real and catches most looping replies early (it is present through the whole reply,
hence before the repetition begins at the ~82% trim point), but half of all normal replies sit below the same bar: as an engage
gate it would pull the larger model's experts on half of ordinary traffic to catch a fifth of the loops.
Weak-but-free: the change rate needs no capture change, only the top-1 id the engine already has.

## 4. The drafter's autopilot: direction supports the hypothesis, the data cannot use it

The engine log (`lan_server.log`; the capture engine started 2026-12-24 09:06:41 with STRATA_CAPTURE on, the
duo steps run to 21:51, one engine section ≈ one step's reload) carries per-request drafter stats:
"drafts accepted A of B". Aligned to steps by engine-section time (230 of 510 steps in the window matched):

- spec acceptance rate: looping **0.815** vs not flagged **0.792**, AUC **0.614**; within the short-reply group
  (gen < 2000 tokens): 0.812 vs 0.773, AUC **0.747**. Direction as the owner predicted — repetitive text runs
  the drafter on autopilot — but weak, and the alignment is coarse (an engine section mixes the donor leg, the
  host reply and any other traffic; matching individual request lines by generated-token count left only 30
  unique matches).
- decode expert cache hit rate: AUC 0.458 — nothing. Learner swap/promotion stats: no separation computed
  beyond the above (per-request, mixed sections).
- fragile recheck (STRATA_RECHECK_P_HI): **0 lines** in the capture engine's sections — recheck ran on other
  engine builds; not testable here.

Two limits make this unusable as the edge signal today: acceptance is logged **at request end** (not online,
so it cannot fire before the text trigger), and the log lines carry no timestamps (alignment is by section
order only).

## 5. What the capture would have to carry to find the edge

1. **A per-reply id** (or an ordinal reset per reply) — every per-reply test still pays the time-guessing cost.
2. **Drafter state per window, online**: the MTP/spec acceptance count per decode window with a timestamp, so
   the autopilot tell can be read mid-reply and tested at the onset. This is the one channel with a direction
   (AUC 0.61–0.75) and it is currently untestable at the edge.
3. **Every token, not every 8th**, for a few hand-labelled loops — the onset may live between samples; and
4. **The full router distribution beyond the top-32** (the top-32 of 256 is saturated: entropy 0.983, and the
   churn/Jaccard/logit channels all sit at chance at the start). If the give-up moment is visible anywhere in
   router state, it is in the tail, not the top-32.
5. Per-token hidden-state summaries (the C record's path) at the onset windows, if the cause is to be found.

## 6. Recommendation

- **Now, from what exists**: the state gate is the only usable signal — top-1 expert change rate (AUC 0.762,
  87% of looping replies above the unflagged median vs 50% of normal). As an engage gate for QDH it fires on
  half of ordinary traffic; whether that is acceptable is the owner's call (the larger model's experts on half
  of replies vs a fifth of the loops caught before the ~82% trim point where the repetition begins). It is not an onset trigger.
- **The text trigger stays** for the nudge: no D-ring channel marks the edge (section 2), and the drafter
  autopilot tell cannot fire online today (section 4).
- The capture changes in section 5 are what would make the edge findable; (2) is the cheapest and points at
  the one channel with a measured direction.

Limits: labels come from the text trigger itself (its false positives count as loops, its misses as normal);
the loop start is the trimmed fraction of the reply's samples, not an observed transition; the drafter
alignment is by engine-section time and mixes legs; the ring grows between runs (1306 vs 1345 unflagged).
8095 was not taken down; nothing was sent to it. CPU only, `ulimit -v 4000000`.