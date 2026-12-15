# Router gradient vs measured loss change: a constant ~1.7x in the linear regime

Status: diagnosis by reading only (no build, no engine run, no trace loaded). No code changed.

## Measurements (from the coordinator, 20 prompts, baseline 24401.267)

| alpha   | measured | predicted | ratio |
|---------|----------|-----------|-------|
| -0.010  | -135.748 | -53.819   | 2.52  |
| -0.003  | -34.856  | -15.693   | 2.22  |
| -0.001  | -7.278   | -4.333    | 1.68  |
| +0.001  | +7.195   | +4.335    | 1.66  |
| +0.003  | +24.755  | +15.746   | 1.57  |
| +0.010  | +104.704 | +53.653   | 1.95  |

Antisymmetric slope (L+ - L-)/2 per unit alpha: 7237 (0.001), 9935 (0.003), 12023 (0.010), against predicted 4335, 5249, 5382.

Reading: the curvature term is negligible at 0.001 (about -0.04). The discrepancy is a constant factor of about 1.67 in the linear regime. It is not a curvature effect. The growth of the ratio with alpha is a higher-order effect, probably top-k flips, and is secondary.

## Factor table (engine file:line vs tools/router_grad/stage_a.py)

| factor | engine | stage_a.py | agree |
|---|---|---|---|
| router logits = W x, x = bf16 router input (hi part) | prefill.cpp:4974 (bf16_proj on m.mixed_bf); trace copies only m.mixed_bf at prefill.cpp:5012 | X from prefill record, 'x' bf16 | yes, except the lo part (see C) |
| bf16x2 low part of the router input | prefill.cpp:2206, 3188 (X_lo GEMM) | not modelled | input noise ~2^-9 relative, unbiased; cannot give 1.7x |
| routing: softmax over all NE, top-K, renormalise, clamp 6.1e-5 | kernels.cu:2264-2300 route_kernel | route() stage_a.py:287-294 | yes |
| routed_scaling_factor / extra weight scale | grep: none in src/ or include/ | none | yes (no term) |
| routing Jacobian (renormalised w, clamp, softmax) | n/a (backward) | grad_chunk:436-441 | yes; non-pick dz = 0 algebraically for unclamped S |
| combine bo = sum_k w_k y_k + sh * sigmoid(sg) | kernels.cu:2463-2478 moe_combine_kernel | combine() stage_a.py:297-299 | yes (row_sd scale captured in recorded y, prefill.cpp:6529, 6513-6520) |
| HC write R += bo * 2 sigmoid(inj/HC) | kernels.cu:467-473 gr_write_kernel | scale = 2*sigmoid(inj/HC), stage_a.py:424, 434 | yes; fused write paths (prefill.cpp:6627-6690) not verified bit-for-bit |
| final read: rs per stream, xn = R rs wn, lo = silu(lo_raw/HC), g = lq wu^T, mixed = sum_c xn sigmoid(g) / HC | kernels.cu:141-180 gr_norm_rs, gr_mix_r (x = R rs w * sigm(g), /HC); kernels.cu:436-443 silu; layer.cpp:1499-1523 | head_forward stage_a.py:302-319 | yes |
| head backward (silu', gate', rs', Jacobian of rs) | n/a | head_backward stage_a.py:322-338, checked by hand | yes |
| Q8_K and bf16 roundings in the forward | quantize_act.cu:196-244; kernels.cu 141-180 (act16) | q8k(), bf16() stage_a.py:95-116, rounding engine | identity in backward (by design) |
| router delta application (W' = bf16(W + alpha b_e w_j), one rounding) | weights.cpp:618-660 apply_router_delta; router_delta.hpp | realised_router() stage_a.py:535-540 | yes (FMA order may differ, negligible) |
| CE loss sum over rows with next-token target | n/a | targets(), ce_blocks() stage_a.py:385-382 | yes |

Check (b) in stage_a.py (autograd vs finite differences vs analytic) validates the gradient against the smooth torch function (`--rounding none`). It does not validate the measured side.

## Conclusion

No missing or wrong term in the chain as written. The gradient is the derivative of the smooth torch head composed with the engine's recorded routing, combine and write. The 1.7x therefore sits between the smooth function and what the measurement actually sees. The measurement is `stage_a.py loss` (engine rounding on: bf16 xq and lq, Q8_K mixed), applied to the engine's perturbed residual. The candidates are ranked below.

## Ranked candidates and the experiment that separates them

A. Forward rounding in the measured loss (most likely). With engine rounding on, the loss is a staircase function of R. The gradient treats the rounding as identity. The expectation over rounding offsets is linear, but the realised response for alpha 0.001 can be a biased sum over the few elements that cross a boundary, and a constant factor is possible if the crossings are biased by the sign pattern of the gradient. Test: `stage_a.py loss --rounding none` on the base and perturbed traces, then diff per chunk. If the none-rounded slope matches predicted (ratio near 1), the gradient is right and the gap is the rounding in the measurement. Cost: the loss pass over both traces, chunk by chunk (the 35B GGUF is only touched for output.weight blocks).

B. The engine's residual response differs from the chain (fused write or capture path). Candidates: the FUSED_COMBINE and HC_FOLD write paths (prefill.cpp:6627-6690, gr_write_norm_rs_tok), the MoE combine capture (prefill.cpp:6511-6540). Test: per row, compare the recorded GRADF R difference (perturbed minus base) with the chain's prediction, scale_c times (sum_k dw_k y_k) with dw from the recorded w and y (plus the routing Jacobian). A 1.7x in R would show here before the head.

C. Router input orientation or scale. Test: per row, compare recorded logits difference (perturbed minus base, GRADL logits are the pre-delta GEMM output in both runs) at expert 162 with alpha times (w dot x_hi) from the prefill x. If the engine's logit shift is 1.7x the prediction, the router input is different from the recorded x (the lo part cannot account for 1.7x, so look at what the GEMM reads).

D. Head precision. The torch head uses hc_bf16=1 (round HC weights to bf16); the engine pack is not verified (stage_a.py:45-47). The f32 head check (STRATA_DUMP_FIRST_LOGITS, check c) was killed at 2 GB. Test: rerun check (c) in float32 with a smaller row block, and compare with hc_bf16=0. A head weight scale error would change the gradient and the loss together, but a per-token perplexity error of up to 8% on one text type suggests the head is not exact.

E. Alignment of the two runs. The base and perturbed traces must have identical chunk partitions and token rows. Test: compare pos/tok arrays per chunk (chunks.npz has them).

F. Top-k flips (second order). Test: compare ids between base and perturbed GRADL per row. At alpha 0.001 flips should be zero; if they are, flips are ruled out for the linear regime.

Recommended order: A (no engine, measurement only), then C and B (per-row arrays from the existing traces), then D. E and F are cheap guards. Each test runs on the recorded traces with per-chunk reads and the 2 GB cap, per the rules in this worktree.

## Not verified

- Nothing was built or run. The factor table is from reading.
- The bf16 lo part of the router input (prefill.cpp:2206, 3188) is not in the trace; its size was argued, not measured.
- The fused write paths (prefill.cpp:6627-6690) were not compared bit for bit with the unfused path.

## Follow-up: top-K flips explain the gap (recorded traces, CPU)

Script: `tools/router_grad/flip_analysis.py` (system python, 2 GB cap, one job at a time; output under
`/mnt/nvme/strata-data/qdh/router/flips/`, not in the repo). Inputs: base `grad1/grad.rtr2`, perturbed `grad2/delta_<tag>.rtr2`,
direction `grad2/dir162.npy`, GGUF from the loss json. All 12660 rows (20 chunks) of each run were compared.
The measured change is the loss json total minus 24401.267; the predicted change is plan.json. The per-row exact loss change
uses the torch head with engine rounding, the same as `stage_a.py loss`, and is computed only for rows whose top-8 set changed.

| alpha   | rows with set changed | E entered | E left | other | flip rows: measured | flip rows: predicted | measured change | predicted (plan) | gap | flip rows' share of gap |
|---------|------|------|------|---|--------|---------|---------|---------|--------|------|
| +0.010  | 276  | 276  | 0    | 0 | +49.57 | ~0      | +104.70 | +53.65  | +51.05 | 0.97 |
| -0.010  | 209  | 0    | 209  | 0 | -111.43 | -29.13 | -135.75 | -53.82  | -81.93 | 1.00 |
| +0.003  | 83   | 83   | 0    | 0 | +7.76  | ~0      | +24.76  | +15.75  | +9.01  | 0.86 |
| -0.003  | 67   | 0    | 67   | 0 | -21.77 | -1.84   | -34.86  | -15.69  | -19.16 | 1.04 |
| +0.001  | 21   | 21   | 0    | 0 | +2.44  | ~0      | +7.20   | +4.33   | +2.86  | 0.85 |
| -0.001  | 12   | 0    | 12   | 0 | -2.80  | -0.08   | -7.28   | -4.33   | -2.95  | 0.92 |

Checks on the same rows (all alphas, all rows):
- Recorded logit change at E vs realised dW[E] . x (x = recorded router input): slope 0.99999 to 1.00001, median ratio
  within 2e-6 of 1 at every alpha. So candidate C (router input orientation or scale) is excluded.
- Recorded residual change R' - R vs scale * (bo' - bo), bo from the recorded w, y, sh, sg: max abs error 1.6e-5 to 2.4e-5,
  against max |dR| of 1.5 to 3.3. So candidate B (the write or the combine path) is excluded.
- The non-flip rows carry a residual gap of only -0.23 to +1.5 nats per alpha.
- A changed set never involves an expert other than E: `changed_not_E` = 0 everywhere, as the single-logit perturbation requires.

Reading: the gap is the discontinuous change of the top-8 set. The smooth gradient is zero for a non-picked expert
(dz is zero off the picks for unclamped S, stage_a.py grad_chunk), so it cannot see an expert entering, and it predicts only
little of a leaving expert's change (the predicted left-row change is 26%, 8% and 3% of the measured one at -1e-2, -3e-3 and
-1e-3). Each entering flip row contributes about 0.18 nats (+1e-2) and each leaving flip row 0.23-0.53 nats (-alpha), and the flip count grows roughly linearly
with alpha (21, 83, 276 rows at +1e-3, +3e-3, +1e-2). The linear slope the analysis measured is therefore this jump term, not a
missing factor in the chain. Candidate A (rounding) is not needed to explain the gap; the rounding-none check is not run here.
The per-flip loss sizes are from one head (engine rounding), so the decomposition is exact for the measured quantity.

Not verified here: the random direction (rand0), which the coordinator reports as the same kind of gap, was not run by
this script. The flips for rand0 are expected to come from the same mechanism but must be measured with the same script
(`--dir` of that direction, and the rand0 perturbed trace).
