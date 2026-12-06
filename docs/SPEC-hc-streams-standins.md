# SPEC (draft, untested): hyper-connection stream weights for the stand-in error

Read-only investigation, branch qwen-loop. Every claim below was checked in code, not taken from comments.

## 1. What exists

Layout: R is (hc=4, n_embd=2560), index i = c*N + d (stream-major) (fused_gr.cu:122-135; geometry.hpp:49-50,64: hc 4, hc_lr 320, hc_dim = 10240).
Per layer, two halves (attn, ffn), each with its own tensors `blk.{l}.hc_{attn,ffn}_{down,up,inject,norm}.weight`
(layout.cpp:53-58,97-98; family_layout.hpp:169-176). Shapes (file orientation): down [hc_dim, hc_lr], up [hc_lr, hc_dim],
inject [hc_dim, hc], norm [hc_dim] f32. BF16 in the pack (gr.hpp:12-17); kernel view: down [hc_lr][hc_dim], up [hc_dim][hc_lr], inject [hc][hc_dim] (fused_gr.hpp:33-36).
Head: `output_hc_{down,up,norm}.weight`, no inject (family_layout.hpp:227-229; fused_gr.hpp:35).

The math (fused_gr.cu:110-135, 190-198; fused_gr.hpp:6-14):
- Write (Combine): `R[c] += bo * 2*sigmoid(inj[c]/hc)`; bo = the half's block output (for the ffn half: routed + shared MoE output, N wide).
- Read (Mix): `rs[c] = rsqrt(mean(R[c]^2)+eps)`, `xn = R*w_norm*rs`, `lo = silu(w_down.xn / hc)` (320), `inj[c] = w_inject[c].xn`,
  `mixed[d] = mean_c xn[c,d] * sigmoid(w_up[c*N+d] . lo)`.

KEY FINDING: there is no static Combine or Mix weight. Both are token-gated: write gain gw_c = 2 sigmoid(w_inject[c].xn/4) depends on the
stream state through xn; read gain sigmoid(w_up[c,d].lo) depends on lo = f(xn). The file holds only the gate generators, not the gates.
Also: the write adds the SAME vector bo to every stream, scaled per stream by gw_c. So a stand-in error delta = (ys - ye)
reaches stream c as gw_c * delta - same direction in all four streams. Stream weighting therefore cannot change the direction of the error,
only (a) a per-token scalar and (b) a per-channel weighting through the Mix gate's channel dependence w_up[c*N+d]. The pair-ranking change
comes from (b); the per-layer tolerance comes from the scalar part plus persistence.

Persistence: the residual is identity plus writes (`R' = R + gw*bo`), so an error written at layer l in stream c stays in R[c] and is seen by
every later read (both halves of layers l+1..L-1, then output_hc_*), re-normalised per stream by rs[c] (so what counts is error / RMS of stream c).

## 2. How a pair is scored today

- Sample: between windows, `standin_learn_settle` (verify.cpp:1637-1670) copies ys (stand-in's MoE output, N wide, captured at the cut, 1590-1630) and ye (the exact re-run). Sums over d:
  sxy, sxx, syy (verify.cpp:1651-1658) - plain unweighted dot products. Same sample also feeds subfit (verify.cpp:1664-1668).
- `standin_learn_add_sums` (verify.cpp:1672-1740) decays them into the pair, the (layer,e) group and the layer group (standin_pool.hpp:45-51, decay 0.98).
- `strata::standin::estimate` (standin_pool.hpp:65-87): c = max(0, num/den); err = sqrt((ee - 2c num + c^2 den)/ee) = relative L2 of the residual after the best scale.
- err feeds `standin_learn_pe_layer` (verify.cpp:1436-1463): factor = err / mean err over the layer's ready pairs, uploaded to `lrn_pe_`, used by the router post kernel as `pair_pe` (verify.cpp:4089,4125). Also the balance value (verify.cpp:~1471-1530).
- Subfit learner's gain test is also plain L2: E0/E1 sums over j (subfit_learn.cpp:387-402).
- Per-layer stand-in budget: `layer_budget_shape(l)` (expert_source.cpp:6433-6445) = 1/sqrt(mean weighted skip error of the layer), mean 1 over settled layers, clamp [0.25,2]; pushed per layer via `route_cfg_set_layer_budget_mult` only when `STRATA_LAYER_SUB=1` (verify.cpp:6291-6301; native_router.hpp:85,97). Opt-in. It measures the cost of DROPPING a pick, not of a stand-in, and knows nothing about the streams.

## 3. The weights from the model file only

Honest limit: file-only gives a prior on stream sensitivity, not the exact token gates. Two layers of estimate:

Write side (per layer l, ffn half, stream c): under per-stream unit-RMS xn (rs[c] makes each stream block unit RMS before w_norm),
inj[c] ~ spread sigma_c = || w_inject_ffn[c, :] * w_norm_ffn ||_2 (inject row c, element-wise with hc_ffn_norm, over hc_dim; assumes independent unit-variance entries).
gw_c = 2 sigmoid(inj_c/4); its mean is ~1 for any sigma (no bias term), so file-only gives only the VARIANCE of gw_c: g_c ~ 1 +- sigma_c/2. A file-only write weight is therefore ~1 for all streams; the useful quantity is sigma_c (how token-dependent the stream's intake is). The mean write weight needs a trace (section 5, step 2).

Read side (downstream sensitivity of stream c, channel d, from layer l'): the Mix output is linear in xn[c,d] with gate sg = sigmoid(w_up[c*N+d,:] . lo). File-only prior:
  a_{l'}(c,d) = w_norm_{l'}[c*N+d] * 0.5 * (1 +- ||w_up_{l'}[c*N+d,:]||_2 * ||lo||/4)   with ||lo|| unknown ->
  use the gate-at-zero value 0.5 as the first-order weight: a(c,d) ~ 0.5 * w_norm[c*N+d] / RMS_c,
where RMS_c is the stream's RMS (a trace quantity; file-only: set 1, so streams compared only through w_norm).
  Accumulate over later reads: V_l[c,d] = sum over reads r after layer l's ffn write (attn and ffn halves of layers l+1.., plus the head) of (0.5 * w_norm_r[c*N+d])^2.
  (Squared because the cost is a squared error; per-read terms add, since the identity residual carries the error through unchanged.)
Per-channel weight for the pair metric: v_l[d] = sum_c gw_c^2 * V_l[c,d] with gw_c ~ 1 (file-only).
Per-layer scalar for tolerance: tau_l = mean_d v_l[d] (normalised to mean 1 over layers). More downstream reads left (earlier layers) and larger w_norm in the streams = more costly = tighter budget.

Tensors to read: `blk.{l}.hc_ffn_norm.weight` [10240] f32, `blk.{l'}.hc_{attn,ffn}_norm.weight` for l' > l, `output_hc_norm.weight`; optionally `blk.{l}.hc_ffn_inject.weight` (sigma_c) and `blk.{l'}.hc_*_up.weight` (row norms, 10240 x 320 bf16, for the second-order term). Reading them needs tools/gguf_reader.py or the loader (WeightTable::find, layer.cpp:1301); no GPU.

## 4. Where it plugs in

1. Pair metric (the stand-in learner): `standin_learn_settle` loop at verify.cpp:1651-1655: replace sxy/sxx/syy with sums weighted by v_l[d]: `sxy += v[d]*ys*ye`, `sxx += v[d]*ys*ys`, `syy += v[d]*ye*ye`. Everything downstream (`standin_learn_add_sums` 1672, `standin_pool::estimate` 65, `standin_learn_pe_layer` 1436, balance) is unchanged because it only sees the three sums. Keep the unweighted sums as a second set (behind an env) for the A/B. v_l is a per-layer 2560-float table held in `StandinLearnState` (verify.cpp:1409 struct).
2. Subfit gain test (secondary): weight d0/d1 in subfit_learn.cpp:396-398 the same way (needs the table passed into `Learner`; leave for after step 1 result).
3. Per-layer tolerance: `layer_budget_shape` (expert_source.cpp:6433) returns tau-based m when no measured settled value exists (today the fallback is `layer_mult_shape`), or multiplies the measured one; pushed at verify.cpp:6300 under STRATA_LAYER_SUB.
4. Computation host: once at load, after weights are mapped (verify.cpp:~2491 where `lrn_pe_` is allocated is the nearest init site; the norms live in `WeightTable`).

## 5. Smallest first experiment (no engine change at first)

Step 0, offline (python, light): load the 48+1 norm tensors, compute V_l[c,d], v_l[d], tau_l. Print spread of tau_l across layers and the
per-stream share of V_l (does stream 0..3 differ?). If the four streams' sums are within ~10%, and v_l[d] is near flat, the idea is dead before any code: say so.

Step 1, offline replay on existing samples: `STRATA_SUBFIT_LOG` samples (x, ys, ye per pair, written by `write_stand_in`, verify.cpp:1663) already hold what the metric needs. Re-score each logged pair offline with v_l-weighted and plain L2. No engine, no GPU.

Step 2 (needs a trace, later): record R (hc x N) at the ffn-half write and the next reads' gates for a few hundred tokens to get real gw_c and Mix gates; replace the file-only prior with the measured per-stream weights, and compare with the prior (does the file-only prior track the trace?).

Step 3 (engine, on go): the weighted sums at verify.cpp:1651 behind a new env; first A/B only on the pair metric (pe factor), the per-layer tolerance second.

## 6. How to judge

- Primary: does the weighted error predict re-check flips better than plain L2? Flip data exists per cut (a flipped re-decision, `fr_flip`, verify.cpp:222; per-request counts verify.cpp:284; the cut row's (layer, rank, e, s) record `lrn_rec_`, verify.cpp:1594-1600). Join each cut's stand-in (l, e, s) with its flip/no-flip outcome and compare how the two metrics separate flipped from unflipped cuts (rank by metric, read the resulting two lists by hand). Control re-checks (no stand-in moved) are the noise floor (verify.cpp:226-243).
- Read by hand: for the pairs where the two metrics disagree most, read the stand-in-vs-exact answers for those cuts side by side (the cut token and the next few tokens) and judge whether the weighted metric flags the cut that really changed the output. No numeric-score verdict, no regex or text matching; a flip is the stored token-id difference only.
- Per-layer tolerance: read answers produced with tau-scaled budgets against uniform budgets on a fixed prompt panel with repeats; judge by reading (degeneration and degradation reported separately).
- Do not call a win from one draw (temperature 1 and the MoE cache both add variation).

## 7. Ideas 2 and 3, briefly (not studied beyond locating them)

- (2) Look-ahead input: `RouterLookahead::submit(layer, x, n_tok, ...)` takes layer's MoE input `x` = `mixed` of the ffn read (N floats; expert_source.hpp:313-335, submit at ~335) and the trained predictor of layer l from layer l-1's MoE input (`set_model`, w[l] n_expert x n_embd, b[l]). Feeding the stream state means a hc_dim-wide (10240) input or stream-wise features: W would grow 4x (4 x 2560 per expert row), and the predictor would see per-stream RMS and `inj` (4 numbers) cheaply. Smallest test: add the 4 `inj` values and 4 rs values to the existing predictor input offline from captured data and compare held-out top-k hit rate. Needs the same trace as step 2 above.
- (3) Loop adapter: already 4-stream (`HCWorkspaceEntry`, `HCCrossPassMixer`, loop_adapter.hpp:5-6; entry_rank/mixer_rank 128, hc 4, hc_dim 10240, loop_adapter.hpp:56-75). Per-stream scalars = 4 learned values per hook point (one scale per stream applied to the delta before it is written into R[c]); it fits the "pre-folded per-pass" structure with a (T x 4) table per hook. Study of the checkpoint's own per-stream delta statistics comes before adding scalars.

## 8. Risks

- A uniform-ish weighting (all four streams written with ~1) makes the whole idea collapse to per-channel w_norm weights; that is cheap to test in step 0.
- Channel weights concentrated in a few huge-w_norm channels (massive-activation channels) could dominate the metric; check v_l[d] for a heavy tail before using it.
- The assumption of unit-variance xn entries is crude (w_norm is applied after the per-stream RMS, entries are not independent); the trace in step 2 is what decides.
