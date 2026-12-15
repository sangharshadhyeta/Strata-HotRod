# QDH trigger design: when to bring in QFN experts

Status: design proposal, read-only. No code, builds, runs or GPU use. Numbers marked (unmeasured) need a logged run before anyone relies on them.

Sources: the QDH text at `/home/Projects/hotrod/Strata-living/README.md` (branch `living-model`, commit 6d09e2be9; Parts I, IV, V, VI §17-18, VIII; §6 adaptive compute); `docs/DESIGN-living-model.md` §2.1 on branch `living-model`. Engine line numbers are from `/home/Projects/hotrod/Strata-q4` (checked out on `qwen4-load`, which lacks the README text; the engine code is the same).

## 1. What the engine already has

| Signal | Where | Notes |
|---|---|---|
| Fragile close call: top-1/top-2 raw gap vs `k` x row shift | `src/core/verify.cpp:218-226` | Learned `k` (`route_fragile_first` :9172, `route_fragile_settle` :9265). Cut is at window granularity. |
| Gap and shift copied to host at window end | `verify.cpp:9131, 9149, 9466` | Host sees them only after a window, not mid-graph. |
| Flip re-check (exact re-run) | `verify.cpp:271` (`win_exact`), :9265 | Flip = top-1 id changed. |
| Stop re-check, by id equality on stop ids | `verify.cpp:309`, :9253 | Control-token ids only. |
| Drafter-probability gate (P_HI, Wilson bounds) | `src/core/recheck_gate_test.cpp:25-27`, `recheck_gate` | Uses the drafter's p, not router numbers. |
| Gap-driven window budget (`ROUTE_BUDGET_DYN`, gap_min) | `verify.cpp:222-224` area | Already a gap-to-budget rule. |
| Noise-floor control windows | `verify.cpp:8679-8690` | Every 128 eligible windows. |
| Stand-in pick shift `w x gap`, computed on device | `src/kernels/cuda/route_control_parity.cu:107-128` | Same quantity as the DESIGN §2.1 "distance" rule. |
| Look-ahead predictor (default on since 08654d23d) | `src/program/generate.cpp:3003-3005` | Promotes predictions to RAM; its confidence is not exposed as a number I checked. |
| Draft acceptance | `src/spec/controller.cpp:57-61` | `observe(accepted)`, per draft. |
| Reasoning effort | `serve/server.py:139-150, 4428-4450` | Only prompt sentences (low/medium/xhigh) and a `reasoning_effort` field forwarded upstream. `grep -i effort src/` finds nothing in the engine. |

Gap: DESIGN §2.1 lists "Demand" (high effort or a request flag) as an exact-fetch trigger, but the engine never receives effort. It needs one integer per request, known before the window starts, so it costs nothing in the graph.

## 2. Literature (from memory, not checked this session; verify before citing)

- FrugalGPT (Chen, Zaharia, Zou 2023): cascade of models with a learned scorer that accepts or escalates.
- CALM (Schuster et al. 2022): per-token early exit from confidence measures, with a risk-control threshold.
- Big Little Decoder (Kim et al. 2023): small model drafts, large model verifies and falls back.
- Co-LLM (Shen et al. 2024): learned per-token switch between a small and a large model.
- Speculative decoding (Leviathan et al. 2023; Chen et al. 2023): lossless verify. Our flip re-check is the same idea.
- Dynamic top-p MoE routing (Huang et al. 2024, "Harder Tasks Need More Experts"): router-probability thresholds for the number of experts.
- Conformal risk control (Angelopoulos et al. 2022): threshold calibration with a stated risk bound. Our Wilson-bound learning is a version of it.

## 3. Cost model

Baseline 110 tok/s is about 9.1 ms per token. Allow 10% loss: about 0.9 ms average per token. If an escalated token costs `L` ms, the escalated share must satisfy `f <= 0.9 / L`.

- QFN expert size: unknown. The 35B-era pack measured 1.4-2.33 MB per expert (`docs/NEXT-STEPS-2026-10-22.md`). At the measured ~2.9-3.4 GB/s NVMe, one expert is about 0.4-0.8 ms of transfer. Per-read latency is not measured.
- One pick escalated at one layer: `L` about 1-2 ms if prefetched (planning figure). Then `f` up to about 45%.
- All 8 picks across about 40 layers, uncached: 320 reads, about 130-260 ms. Then `f` must be about 0.5-1%.

So escalation at pick granularity is affordable, and full-token escalation is not, unless the reads are prefetched.

Hidden-space mismatch: the QFN experts live in a 2560-wide, 48-layer space and the 35B in 2048-wide, 40-layer. Any substitution needs the learned maps (memory: "Qwen4 window corruption" was a stride bug, not a map). The 35B's gap distribution will not transfer to QFN's output, so each trigger needs its own calibration.

## 4. Triggers, by granularity

**A. Per request (hard prompt, high effort).**
- Signal: the request's effort flag (a new integer), plus the prompt's mean top-1/top-2 router gap, which the prefill already computes for the prompt tokens.
- Compute: once per request, before the window. No mid-window host call.
- Expected share: depends on traffic (unmeasured). A cap of about 10-20% of requests keeps the average speed loss small.
- Cost: a fixed per-request cost, amortised over the answer.
- Learning: the request-level threshold learned from held-out flips on the user's own traffic.

**B. Per token (uncertain next token).**
- Signal: the top-1/top-2 raw gap the fragile rule already uses, and the flip re-check's verdict.
- Compute: one device reduction at the end of the graph, written to a device flag. Choosing QFN or the 35B output for the next token needs either a staged QFN candidate buffer selected by the device flag or a conditional graph node. The second needs a CUDA version check (unverified on this stack).
- Expected share: unmeasured. Source: the `fragile_rechecks` and `fragile_flips` counters (`verify.cpp:266`), which a logged run would produce.
- Cost: `f` per the budget above. The per-token decision is made one window late unless the flag is on the device.

**C. Per layer and pick (a 35B pick whose weight or gap says its own expert is unsure).**
- Signal: stand-in pick shift `w x gap` (`route_control_parity.cu:127-128`), which already exists on device.
- Compute: no new math. The flag is known as soon as the router's picks are, so the QFN read can be queued while earlier layers run.
- Expected share: small per pick, since only close-call picks cross the threshold (unmeasured).
- Cost: one read per escalated pick, prefetchable from the previous layer's router (UPR's route plan, QDH Part IV).

## 5. Recommendation: first trigger to test

Test C first. It reuses an on-device quantity that already exists, its cost is bounded per read, it needs no new host signal, and it matches DESIGN §2.1's "distance" rule. Add A later, once effort reaches the engine.

Threshold: start at the existing fragile `k`, then learn it from held-out flips with a Wilson 90% bound, as `route_fragile_settle` does. Engine decisions use only the model's own numbers and control-token ids; no text patterns.

Measurement, on a fixed panel of prompts with repeats (temperature 1; distinct prompts per arm, per memory):
- Arms: 35B alone; 35B plus stand-ins; 35B plus QFN on trigger; QFN exact as reference.
- Escalation precision: share of escalated tokens where QFN's token differs from the 35B's token. This is "QFN quality was used where it mattered".
- Escalation recall: share of 35B-vs-QFN disagreements that were escalated. Missed disagreements are the failure.
- Answer changes on the panel: wrong to right and right to wrong, read by hand (memory: quality is read, not scored). Any wrong answer disqualifies a speed setting.
- Speed: tok/s and escalated-share `f`, for the cost check above.

Open items before running: measure per-read QFN latency, confirm QFN expert size, and confirm the look-ahead predictor's confidence output.
