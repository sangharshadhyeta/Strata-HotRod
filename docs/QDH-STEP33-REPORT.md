# QDH step 33 report — the forward and return maps refit with step 35's two named fixes (worker, 31 Dec)

Step 35's verdict named two fixes; this step folded both in and re-measured. The recordings: the looping pair
(host_trace_loop_re.rtr2 + ds_trace_loop_qwen.rtr2, 15508 rows) PLUS the normal-text pair (host_trace2.rtr2 +
ds_trace2_qwen.rtr2 — checked first: it covers donor layers 0-39, 19444 rows, 31 requests), so the refit ran on
34952 rows, "much more recorded text, normal text included" as the plan wanted. No re-recording was needed.
Tooling: /home/Projects/qdh-m2m/step33_fit.py (the fits) and step33_check.py (the combined check re-run);
maps and results in /mnt/nvme/qdh_hetero/step33/{maps,results_check.json}, logs step33/{fit.log,check.log}.
8095 was taken down for the GPU windows and is up (the last window ended 05:23, restored).

## The two fixes

**Forward map -> the donor's PRE-attention stream.** The recordings hold the donor's POST-attention MoE input
Y (= X_pre + attn(X_pre); mean square 0.354 at layer 15). The pre-attention input the donor's attention actually
consumes was recovered by subtracting the donor's own attention output, iterated (X <- Y - attn_d(X), X0 = Y,
three passes, step35's layer-block geometry per partner layer). Sanity at layer 15: cos(X_pre + attn(X_pre),
recorded Y) = 0.899; the attention output is not small (mean square 0.155 vs Y's 0.354), so this is a real
stream change, not a tweak. The forward maps (host 12-27 -> partners) take the host state plus Qwen's table
values (state_prep.py's table_rows, recomputed per recording, 2048 dims) and target X_pre; reduced-rank ridge
(align.py's Spectral convention: input eigenbasis, ranks 64-512/full, lambda grid chosen on held-out requests),
by-request splits (align_loop's for the looping rows, align2's for the normal rows).

**Return maps -> magnitude.** Each return map (host 12-27) translates the donor's expert output under the
single-pass pipeline (new forward map -> the donor's attention counted ONCE -> the engine router k=5 -> the
donor's experts) into the host's routed expert output at the layer (recorded host picks, step35's host_mixed),
fitted with the same ridge. The step-35-era maps were direction-right, magnitude-wrong (R2 negative on the
combined check).

## Forward maps: held-out R2 (test rows; the .267 baseline is the old state-alone loop-only fit's mean)

| host -> donor | state alone | + table | loop-test (combined fit) | loop-only fit, loop-test | shuffled |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 -> 13 | 0.222 | 0.229 | 0.025 | 0.148 | -0.000 |
| 13 -> 13 | 0.219 | 0.225 | 0.020 | 0.143 | -0.000 |
| 14 -> 15 | 0.333 | 0.345 | -0.016 | 0.394 | -0.000 |
| 15 -> 10 | 0.181 | 0.188 | 0.013 | 0.107 | -0.000 |
| 16 -> 12 | 0.166 | 0.175 | 0.001 | 0.089 | -0.000 |
| 17 -> 14 | 0.220 | 0.226 | 0.009 | 0.076 | -0.000 |
| 18 -> 15 | 0.272 | 0.302 | 0.316 | 0.347 | -0.000 |
| 19 -> 16 | 0.214 | 0.218 | 0.042 | 0.091 | -0.000 |
| 20 -> 16 | 0.209 | 0.214 | 0.046 | 0.090 | -0.000 |
| 21 -> 16 | 0.219 | 0.222 | 0.045 | 0.094 | -0.000 |
| 22 -> 14 | 0.223 | 0.227 | 0.038 | 0.079 | -0.000 |
| 23 -> 14 | 0.218 | 0.222 | 0.024 | 0.067 | -0.000 |
| 24 -> 16 | 0.215 | 0.218 | 0.052 | 0.092 | -0.001 |
| 25 -> 11 | 0.172 | 0.175 | 0.023 | 0.065 | -0.000 |
| 26 -> 19 | 0.132 | 0.138 | 0.096 | 0.128 | -0.000 |
| 27 -> 11 | 0.163 | 0.166 | 0.013 | 0.059 | -0.000 |

(test R2 of the combined fit on all 34952 held-out rows: 0.13-0.35, in state-alone/+table columns; the table
input beats state-alone at 16 of 16 layers, +0.003 to +0.030; the shuffled control is ~0, the signal is real.)

The honest wash: the loop-only pre-attention fits (0.059-0.394) sit BELOW the old post-attention loop-only
fits (0.176-0.44, mean 0.267) on looping text — the pre-attention target is harder (its variance includes the
attention output the map must reconstruct: mean square 0.595 vs 0.354 for Y at layer 15). The combined
(looping+normal) fit is near 0 on looping test rows (14 -> 15: -0.016; 18 -> 15: 0.316 is the exception) —
the normal-text rows carry the combined fit's signal, and looping text, which the single-pass design runs on,
does not benefit from them. The plan's expectation ("more text matters more than the tables") holds for normal
text only; for looping text the table input still helps (+0.012 at 14 -> 15, +0.030 at 18 -> 15 on the
combined test) but the extra text costs looping accuracy.

## Return maps: held-out R2 (test rows, combined pipeline output -> the host's expert output)

| host -> donor | new R2 | new cos | old map R2 | old map cos |
| --- | ---: | ---: | ---: | ---: |
| 12 -> 13 | 0.065 | 0.288 | -0.107 | 0.087 |
| 13 -> 13 | 0.082 | 0.287 | -0.109 | 0.079 |
| 14 -> 15 | 0.305 | 0.537 | 0.012 | 0.352 |
| 15 -> 10 | 0.064 | 0.284 | -0.115 | 0.070 |
| 16 -> 12 | 0.055 | 0.255 | -0.306 | 0.051 |
| 17 -> 14 | 0.081 | 0.293 | -0.054 | 0.080 |
| 18 -> 15 | 0.204 | 0.484 | 0.011 | 0.246 |
| 19 -> 16 | 0.101 | 0.293 | -0.042 | 0.094 |
| 20 -> 16 | 0.067 | 0.298 | -0.041 | 0.121 |
| 21 -> 16 | 0.050 | 0.261 | -0.032 | 0.109 |
| 22 -> 14 | 0.137 | 0.376 | -0.048 | 0.111 |
| 23 -> 14 | 0.191 | 0.429 | -0.042 | 0.144 |
| 24 -> 16 | 0.094 | 0.309 | -0.037 | 0.104 |
| 25 -> 11 | 0.075 | 0.274 | -0.111 | 0.060 |
| 26 -> 19 | 0.249 | 0.460 | -0.020 | 0.160 |
| 27 -> 11 | 0.070 | 0.266 | -0.124 | 0.055 |

The magnitude fix is the clear win: POSITIVE R2 at all 16 layers (old: negative at 14 of 16), cos 0.26-0.54
vs 0.05-0.35.

## The combined check re-run (step35_check.py's geometry, the 15508 looping rows, four forward maps side by side)

Host 14 -> donor 15 (step 35: top-5 0.432, exact 0.006, direction 0.619, outputs cos 0.264 R2 -0.227,
return cos 0.331-0.38 R2 negative; unrelated 0.051; ceiling 0.999):

| forward map | top-5 | exact | direction | outputs cos / R2 | return (new map) cos / R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| old state-only (post-attn target) | 0.432 | 0.006 | 0.619 | 0.264 / -0.227 | 0.296 / 0.040 |
| old + table (post-attn target) | 0.440 | 0.007 | 0.627 | 0.276 / -0.216 | 0.302 / 0.044 |
| new loop-only (PRE-attn target) | 0.610 | 0.061 | 0.741 | 0.490 / -5.578 | 0.541 / 0.256 |
| new combined (PRE-attn target) | 0.591 | 0.053 | 0.732 | 0.459 / -4.233 | 0.632 / 0.434 |
| unrelated control | 0.045 | — | — | — | — |

Host 18 -> donor 15 (step 35 +table: 0.416 / 0.006, direction 0.617, outputs cos 0.263 R2 -0.226):

| forward map | top-5 | exact | direction | outputs cos / R2 | return (new map) cos / R2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| old state-only | 0.322 | 0.003 | 0.541 | 0.150 / -0.340 | 0.260 / -0.047 |
| old + table | 0.416 | 0.006 | 0.617 | 0.263 / -0.226 | 0.275 / -0.064 |
| new loop-only (PRE-attn) | 0.510 | 0.026 | 0.666 | 0.344 / 0.070 | 0.521 / 0.255 |
| new combined (PRE-attn) | 0.456 | 0.014 | 0.639 | 0.286 / 0.027 | 0.555 / 0.286 |
| unrelated control | 0.047 | — | — | — | — |

(The old maps' return numbers here use the new magnitude-fitted return map applied to their outputs; the old
step-35-era return map on the same rows gives 0.385/0.115 at host 14 and 0.275/0.026 at host 18 — the new
return map is better on the new pipeline's outputs and comparable on the old ones.)

## Verdict — the refit moves the combined check's bars on looping text; the ceiling is still far

- The pre-attention fix is real where it was aimed: with the attention counted once, top-5 pick overlap rises
  0.432 -> 0.610 (host 14) and 0.322 -> 0.510 (host 18) over the old maps' double-counted path, exact sets
  0.006 -> 0.061 and 0.003 -> 0.026, router direction 0.619 -> 0.741, output cos 0.264 -> 0.490 and
  0.150 -> 0.344. Step 35's double-count diagnosis was correct.
- The return-map magnitude fix works: R2 positive at all 16 layers, and in the combined check the return lands
  at cos 0.54-0.63 / R2 0.26-0.43 (host 14) instead of step 35's R2-negative 0.33-0.38.
- Still not near the ceiling (0.999 picks, translation-alone 0.705 top-5 / 0.156 exact): the new maps'
  no-attention path is WORSE than the old maps' (0.563 vs 0.675 top-5 at host 14) — the pre-attention stream
  is harder to translate (loop-test map R2 0.394 vs the old post-attention fit's 0.440), and the donor's
  expert output from the translated stream is still magnitude-wrong at host 14 (R2 -5.6; the return map
  absorbs part of it, host-side). The single-pass design's remaining error is translation error, exactly as
  step 35 said — the maps moved the bars about halfway from the unrelated control (0.045) toward the ceiling.
- For step 36/37: the loop-only pre-attention maps (fwd33L_*) are the better choice on looping text (they win
  the combined check at both hosts); the combined fits (fwd33_*) win on normal text only. The donor output's
  magnitude at the pre-attention target (mean square 0.595 vs 0.354) is the next thing to attack.

## Caveats

- The pre-attention recovery is an iterate of the donor's own attention block on the recorded state (three
  passes); cos(X_pre + attn(X_pre), Y) = 0.899 at layer 15 — the residual is the collapsed hyper-connection
  stream and the recording's fp8/bf16 roundings, not a wrong geometry.
- The combined fits' validation R2 is negative at most layers (looping train/val rows vs normal-text test rows
  is a distribution shift); the test R2 on all held-out rows is what is tabulated.
- k=5 (the recordings' fast mode) vs the engine's k=6; the shared expert is not in the MoE mix (retmap.py's
  convention); the donor's 4 hyper-connection streams stay collapsed to the 5120 vector the recordings hold.

Logs: /mnt/nvme/qdh_hetero/step33/{fit.log, check.log, results_check.json}. Maps: step33/maps/ (fwd33_*,
fwd33L_*, ret_* for all 16 layers). 8095: taken down for eight short windows tonight (the last ended 05:23,
up and loaded); two OOMs earlier in the night were my CPU smoke runs beside 8095, both before the first real
window, both fixed by running everything inside down-windows.