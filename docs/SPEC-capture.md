# SPEC: capture - the record every learner of the living model trains on

*Step 1 of [DESIGN-living-model.md](DESIGN-living-model.md) §5. Qwen engine first (Strata-mask), DeepSeek after. Opt-in:
`STRATA_CAPTURE=1` (off: nothing is recorded and nothing changes). Local only, never uploaded.*

## Goal
Record, while serving and with no measurable cost to decoding, the five kinds of data the learners need:

| Record | For | Size (about) |
| --- | --- | --- |
| A. Conversation record | the RLHF pairs (§7.1), the held-out panel's own-traffic split (§6) | the token ids, ~4 B per token |
| B. Preference events | DPO pairs, reward-model groups (§7.1, §7.3) | a few ids per event |
| C. Activation summaries | contrastive directions -> Steer2Edit edits (§7.2) | ~50 KB per answer |
| D. Router samples | planner, router deltas, early routing (§3.2, §3.3) | ~25 KB per sampled token |
| E. Cold-expert samples | absorption corrections (§3.1) | ~8 KB per sample |

## A. Conversation record (server side, `serve/`)
Per request: request id, time, the conversation key (the prompt cache's key: tokens up to the third `<|im_start|>`, by id), the prompt's
token ids, the answer's token ids, the finish reason, and the engine's per-request counters already printed (stop re-checks, flips,
recalls when they exist). Written by the server after the reply, outside the request's path.

## B. Preference events (server side)
- **Regenerate:** a request whose prompt token ids equal an earlier request's prompt ids (same conversation key) - the earlier answer is
  marked *replaced*; the answer the conversation later continues with (the next prompt contains its ids) is *kept*. A kept/replaced pair
  is a human preference pair. Id equality only.
- **Explicit:** an optional `preference` field on the API (`{"request": <id>, "chosen": true|false}`), recorded as given.

## C. Activation summaries (engine)
For every answer: at a fixed set of layers (every 4th, configurable), the **sum and count** of the residual stream over the answer's
tokens, accumulated **on the device** inside a kernel that already runs per layer (or one tiny kernel on the side stream), copied to the
host once at the request's end. fp32 sums, hidden-size vectors. No per-token copies.

## D. Router samples (engine)
Every Nth decode token (STRATA_CAPTURE_EVERY, default 8; STRATA_CAPTURE_ROUTER_EVERY is the old name): per layer, the router's
top-k ids and logits, k = STRATA_CAPTURE_TAIL (default 32 = today's top-32 record; 64 or 128 records more of the tail, where
the LOOP-SIGNAL-2 edge hunt looks for the settle/thrash detail the saturated top-32 entropy hides). Each record carries the
per-reply id (`reply`: the engine's request counter, LOOP-SIGNAL-2 §5.1), so samples join to the reply they were taken in
without time guessing; records written before the field existed lack it and the reader tolerates that. Copied with the
look-ahead learner's existing per-window data where it already crosses to the host; otherwise one async copy on the side stream.
The ring is drained between windows, so the last window's samples (an answer's final decode row) are drained at the request's end
(generate.cpp: a device sync, then the drain) - without it the row the C record describes had no D record.
A D sample drained outside a reply (the prompt's small verify windows) has `reply` 0 and neither drafter state nor `chg`.
The meta is extensible (step 2, LOOP-SIGNAL-2 §5): a record may also carry
- the per-window **drafter state** - `spec_ta`/`spec_to` (the reply's running drafts accepted/offered - only ~1 window in
  STRATA_CAPTURE_EVERY holds a sampled row, so the reply's sums are what join to the offline per-reply acceptance figure),
  `spec_wa`/`spec_wo` (the last window's), `spec_c` (the window's re-check confidence, the smallest drafter probability;
  absent when the window had none - a suffix or chain window's rows have none) and `spec_t` (the window's timestamp): the
  autopilot tell (LOOP-SIGNAL-2 §4: looping replies run the drafter on autopilot, higher acceptance), online - set by
  generate.cpp after each decode window's commit and stamped on the D records the next drain queues;
- the **top-1 expert change rate** - `chg`: [changes, totals], the on-device reduction beside the D sample (capture_router.cu):
  each sampled row's top-1 expert id against the previous sampled row's, per layer, accumulated into device-memory counters
  (the SPEC's rule), the kernel storing the new totals into mapped memory for the host to read between windows (no second
  router read, no GEMV; capture off: nothing launched, the graphs unchanged). The state gate
  (LOOP-SIGNAL-2 §3: AUC 0.762 per reply, looping higher); reset at each reply's start (after a device sync), so a reply's
  rate is its own last record's counters; the reply's first sample has nothing to compare with, so the rate is
  changes / (totals - 1).

Offline, the D logits are the router GEMV's own output: `logits[e] = W_engine[e] . x`, with the engine reading `ffn_gate_inp` as
(n_expert, n_embd) row-major - expert e's vector is the GGUF's flat bf16 bytes `[e*n_embd, (e+1)*n_embd)` (the GGUF declares the
tensor (n_embd, n_expert); the GEMV reads the same bytes transposed). Measured bit-exact: the whole 256-float logits row equals
W_engine @ x to 1e-7 on the decode row of a one-token answer (25 Dec).

## E. Cold-expert samples (engine)
For a sampled 1-in-64 of the experts read from the SSD (not from VRAM or RAM): the expert id, its input `x` and its output `y` (fp16),
and the per-reply id the sample was taken in (`reply`, as for the D records), copied async after the expert's computation. Absorption fits
`stand-in(x) + B·A·x ≈ y` from these.

## Engine path rules (from the code, for C/D/E)
- **No host CUDA call inside a verify window.** Issue #31: a `cudaMemcpyAsync` + `cudaLaunchHostFunc` inside a window, while the GPU
  spins on a flag, hung the host on a driver lock for good (generate.cpp, the `--pcie-mode` comment). So C/D/E never copy with the
  host's help mid-window: a capture kernel **stores into mapped, pinned host memory** (as `route_cfg_set_budgets` and the copy kernel
  do), and a host thread drains that memory **between windows**.
- **The windows are CUDA graphs:** nothing per window may be baked into a launch. The capture's sample counter and the ring's write
  index live in device memory, as the look-ahead learner's leader, live flags and tick do (native_router.cu, STRATA_LA_LEARN).
- **D reuses the learner's labels:** each window already copies every layer's router logits into a per-window buffer on `cs` (the
  learner's labels). The router sample is a top-32 of that buffer on the learner's side stream, every Nth window - no second router read.
- **C runs where x is:** the residual sum is one tiny accumulate kernel per captured layer, on the stream that already holds x; with
  capture off it is not launched at all.
- **E on the read path:** the cold-expert sample is taken where an SSD-read expert's output is formed, into the same mapped ring.
- With capture off, the built graphs are identical to today's (checked: the node count per window is unchanged).

## Storage
- A ring of segment files under `/mnt/nvme/strata-data/capture/` (owner-only, as the prompt cache), each with a header (format version,
  model and engine fingerprint, the prompt cache's rule).
- Bounded: `capture_gib` (default 4 GiB, and never more than 1/16 of the drive's free space) and `capture_max_age_d` (default 14 days);
  the oldest segment goes first.
- Written by one writer thread from a bounded queue; when the queue is full the sample is **dropped and counted**, never waited for.
- A Python reader (`serve/capture_read.py`) for the idle trainer.

## The overhead rule
The request line shows `capture: N KB written, K dropped`. Accepted only if, on the same six-prompt speed test and a long-context
agent session, decode tok/s with `STRATA_CAPTURE=1` is within the run-to-run noise of `=0` (target: < 1%); a dropped count that is
high means the queue or the sampling rates are too high, not that decoding should wait.

## Tests
- Unit: record round-trip (write, read, header checks); ring cap and age; regenerate detection (same prompt ids -> replaced/kept pair;
  different conversation -> no pair); the queue drops rather than blocks.
- Engine: activation sums equal a reference sum over the same tokens on a short prompt; router samples equal the router's own top-32 on
  the sampled tokens; a cold-expert sample's `y` equals the expert's output.
- With `STRATA_CAPTURE` unset, the server tests (364) pass unchanged and nothing is written.
