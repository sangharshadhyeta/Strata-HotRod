# Baby step 37: the single-pass design in the engine, on looping text

**Verdict: the single pass works.** On the 15 looping conversations (15336 tokens), the single-pass row
(S-P) beats host-alone (A) by **-0.42%** mean -logp (1.2780 vs 1.2834) and beats step 27b's moment path
(C, re-run same-day) by **-0.22%** (1.2780 vs 1.2808). Step 27b's own pair was A 1.2823 / C 1.2771
(-0.41%); this run's A and C differ slightly (cache 1024 slots vs its auto), so the honest comparison is
within this run: SP < C < A. The attention-faithfulness loss of the new pre-attention maps (0.93 -> 0.51,
step 35 -> 33) did NOT cap the gain: the pick-agreement gain (0.432 -> 0.610 top-5 at host 14->15)
outweighs it. The single pass also fires harder than the moment path exactly where the loop edges are
(see "loop108's tail" below). The cost: ~30x slower than host-alone (~126 vs ~3800 positions/min).

## What the single pass is (the engine path, plan's "change 4")

Per host layer L (12-27, each paired with a donor layer), one row per episode does, between the host's
fwd map and its router/experts:

1. `q = (x - fwd_in_mean) @ fwd_W + fwd_out_mean` (the step-33 forward map, host residual -> donor pre-attention stream),
2. `q += (ple - ple_mean) @ ple_W` (the Qwen table values at the position, from the offline per-position dump),
3. the donor's attention for the partner layer over the TRANSLATED past: rmsnorm -> q_a -> q_a_norm -> q_b with
   rope (last 64 dims of each 512-head, base 1e4), kv = rmsnorm(x @ kv, kv_a_norm) with the same rope, a
   256-deep ring indexed by absolute position, a 128-slot window, the learned per-head sink in the softmax
   denominator, inverse rope, then the grouped wo_a (8 groups of (1024,4096)) and wo_b - counted ONCE
   (the fwd map's target is the donor's PRE-attention stream; r = Yhat + attn(Yhat) is what the router sees),
4. the engine's router (dot-product + softmax top-K, k=6) and the donor's experts, then the step-33 return
   map into the host residual at layer L, weight 0.05, replace.

The donor attention weights are dequantized once per partner layer (`tools/qdh/extract_attn.py`,
`attn_L<layer>.bin`, 241 MiB, shared by the rows of one partner layer). The table values come from
`tools/qdh/build_ple_dump.py` -> `ple_loopall.bin` ([15336][2048] f32, one document, the replay stream's
token ids), mmap'd and gathered per position host-side. Live decode beyond the dump's positions reads zeros
(out of scope for this replay test).

Spec keys: `fwd_ple_W`, `fwd_ple_mean` (the table input's map, a pair), `attn_dir` (the donor attention
bins), `ple_file` (the per-position dump). `spec_SP.spec`: 16 rows, host 12-27, donors per the step-33 pair
map, w=0.05, replace, `STRATA_LOOP_SKIP=detector`.

## Offline (the torch harness, 15508 rows / 15 requests, `/home/Projects/qdh-m2m/step37_pass.py`)

The harness ran the same single pass on the recordings (fwd33L maps + table -> donor attention over the
translated past -> engine-style router -> donor experts -> ret33 return), all 16 layers:

| host->donor | top-5 | exact | direction | output cos | return cos | attn sanity |
|---|---|---|---|---|---|---|
| 14->15 | **0.610** | **0.061** | 0.741 | 0.490 | 0.541 | **0.510** |
| 18->15 | 0.510 | 0.026 | 0.666 | 0.344 | 0.521 | 0.474 |
| other 14 | 0.05-0.17 | ~0.000 | 0.16-0.33 | - | - | 0.17-0.24 |

- 14->15 reproduces step 33's offline numbers exactly (top5 0.610 / exact 0.061 / direction 0.741 /
  output cos 0.490 / return 0.5413/0.2557).
- The attn-sanity metric reconciled with step 35: cos between the attention output on the TRANSLATED
  sequence and the attention output on the donor's REAL state, with the NEW pre-attention maps. Step 35's
  0.93 was the same mechanism on the OLD state-only POST-attention translation. The trade is real: the new
  maps buy pick agreement (0.432 -> 0.610) and cost attention faithfulness (0.93 -> 0.51).
- The other 14 layers are weak offline (top5 0.05-0.17). The engine arm still improved with all 16 rows at
  w=0.05 - the weak rows add little at that weight.

## The engine arms (same-day, same harness, `--expert-cache 1024` on all three)

`tools/qdh/ds_serve.py gen`, the concatenated `loop_all` stream (15336 tokens), mean -logp over the scored
positions (15335 each):

| arm | mean -logp | vs A |
|---|---|---|
| A (host alone) | 1.2834 | - |
| C (step 27b's moment path, w=0.05 every token) | 1.2808 | **-0.20%** |
| SP (the single pass, w=0.05, replace, detector skip) | 1.2780 | **-0.42%** |

SP vs C: **-0.22%**. Step 27b's pair (its own cache): A 1.2823 / C 1.2771 = -0.41%; this run's C is weaker
than step 27b's (cache 1024 vs its auto), so "SP beats the moment path" rests on this run's same-day pair
(-0.22%), not on a cross-run comparison.

All 16 rows applied 15336 of 15336 positions, 0 pool misses (the engine's own count). The scored tokens are
identical across arms (the row changes the distribution, not the greedy sample).

## loop108's tail: did SP fire there?

Yes, and harder than the moment path. The loop edges (step 37's full GPU run: 1-1 Jaccard of the donor's
real top-5 at layer 15 between consecutive tokens = 1.000 at recording rows 15466, 15473, 15498, 15500,
15501, 15506 - all in request 15's tail) map to stream positions ~15294-15334:

| pos | token | SP-A | C-A |
|---|---|---|---|
| 15334 (the last token) | 13 | **+0.679** | +0.024 |
| 15329 | 86976 | +0.076 | +0.052 |
| 15303 | - | -0.063 | +0.009 |

Over the tail (positions 15290-15334): mean |SP-A| = 0.0217 vs mean |C-A| = 0.0046; SP's tail mean -logp
is the best of the three (0.1810 vs C 0.1929, A 0.1962). The single pass's attention over the translated
past responds to the loop edge where the moment path barely moves. Stream-wide, SP changes -logp by >0.01
at 7940 of 15335 positions (52%).

## Engine vs the torch harness: what is and is not confirmed

- The perplexity deltas prove the row runs and changes the host distribution, and that it changes it MORE
  at the loop edges than the moment path does.
- Pick agreement vs the harness (top5 0.610 / exact 0.061 at 14->15) is NOT measurable from this run: the
  row dump (`rdump_SP.L<layer>.decode`, first 16 positions per layer) records picks [0,1,2,3,4,5] - the
  pool path decides picks on the host and never fills the device `pick_` buffer the dump copies. That is a
  separate dump bug (the dump trigger/contents need a fix of their own). The engines' routers also differ
  by design (the engine's dot-product softmax top-K vs the harness's sqrt(softplus)+bias top-5), so even a
  fixed dump would give partial agreement, not identity.
- Known engine/harness divergences, unchanged from the plan's notes: the engine ropes at absolute stream
  positions and its 128-window crosses request boundaries (the harness uses per-request positions and
  windows clipped at the 14 conversation boundaries); the engine's kv serves as both keys and values (as in
  the harness and the donor's geometry).

## Bugs fixed to get here (each cost a window)

1. The spec's pair validation was inverted - it refused every SP row (`fwd_ple_W and fwd_ple_mean come as
   a pair` with both set).
2. Arm C's 16 supp rows OOMed the auto expert cache (3331 slots, 6.47 GiB) at row open; all arms now pin
   `--expert-cache 1024`.
3. The table-value staging (`cudaHostAlloc`) was allocated lazily in `pre_launch`, inside CUDA graph
   capture, where it fails; moved to `open()` (shared, once).
4. **The crash**: the translated-state ring was allocated with row stride Q=5120 but `k_attn_pre` writes
   the 32768-wide roped q projection into each row - a heap overflow on the last ring slot
   ("layer 12 never rang: an illegal memory access"). Ring stride is now 256 x 32768 fp16 (16 MiB/row).
5. The kv row's norm was missing (`kv_a_norm`, which the harness applies): the engine's attention was
   diverging from the reference. Fixed in `k_attn_pre`.

## The practical cost

SP runs ~126 positions/min vs host-alone's ~3800 (~30x slower): 16 rows x 64 heads x 128-window attention
with scalar fp16 dequant, run in both `qdh_row_pre` and `qdh_row_apply`. The full 15336-token stream took
~120 min. The verdict above is about perplexity, not speed; a production cut would batch the heads and
dequant the weights once (the kernels are written for clarity, not speed).

## Files

- `include/strata/qdh/row.hpp`, `src/qdh/row.cpp`: the spec keys and their validation.
- `include/strata/qdh/row_decode.hpp`, `src/qdh/row_decode.cpp`: the row's single-pass resources (rings,
  attention weights per partner layer, the shared ple dump and its staging), `args()` and `pre_launch()`.
- `include/strata/kernels/qdh_row_apply.hpp`, `src/kernels/cuda/qdh_row_apply.cu`: `k_ple`, `k_attn_pre`,
  `k_attn_win`, `k_attn_wo`, `launch_single_pass`, and their insertion in `qdh_row_pre` / `qdh_row_apply`.
- `tools/qdh/extract_attn.py`, `tools/qdh/build_ple_dump.py`: the donor attention bins and the ple dump.
- `/mnt/nvme/qdh_hetero/step37/`: `spec_SP.spec`, `ple_loopall.bin`, the arms' logpos files, `rdump_SP.L*.decode`.
- The offline harness and its results: `/home/Projects/qdh-m2m/step37_pass.py`,
  `/mnt/nvme/qdh_hetero/step37/results_pass.json` (16 layers), `run.log`.

## What is left for later workers

- The hard-question answer test and the loop-edge fix (the plan's steps 38-39).
- The row dump's picks (the pool path's host-decided picks never reach the dump) so engine-vs-harness pick
  agreement can be measured directly.
- Only 2 of 16 layers carry real offline signal (14->15, 18->15); the other 14 rows are weak and their
  contribution at w=0.05 is unmeasured individually.