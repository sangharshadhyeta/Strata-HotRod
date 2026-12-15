# Padded twin: can a 256-expert / top-8 / FFN-512 model compute S (128 experts / top-6 / FFN-256)?

Research only. Nothing built, run, downloaded or committed. Paths are absolute; ref = `/home/Projects/Strata/third_party/llama.cpp`, eng = `/home/Projects/Strata-geo-map`.

## Verdict

- FFN 256 -> 512 zero-padding: exact up to float summation order (in practice bit-identical if the kernel's reduction tree does not depend on K; the padded terms are exact zeros and the padded Q8 blocks are whole, aligned blocks).
- 128 -> 256 experts and top-6 -> top-8 as designed (dummies with weight exactly 0 inside a top-8 pick): NOT possible. Two independent reasons, both from the router, not from padding.
- Best fair twin: T = the same 128 experts and the same top-6 as S (GGUF metadata `expert_count=128`, `expert_used_count=6`), with only the routed FFN padded to 512 (and shared FFN 512 untouched). The unmodified engine handles (128 experts, top-6) on its generic router path (eng `src/kernels/cuda/native_router.cu` native list covers only (512,10) and (256,8); everything else goes to `router_top10`). This makes T an exact twin of S for the FFN change; the expert-count change itself has no exact unmodified-engine twin.

## 1. Routing function of the reference (qwen4exp)

- Gating: softmax over ALL experts, hard-coded. `ref/src/models/qwen4exp.cpp:992-1001` calls `build_moe_ffn(cur, ffn_gate_inp, ..., nullptr /*exp_probs_b, :997*/, n_expert, n_expert_used, LLM_FFN_SILU, true /*norm_w, :999*/, hparams.expert_weights_scale /*:1000*/, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX /*:1001*/, il, ...)`. Gating switch `ref/src/llama-graph.cpp:2041` (`ggml_soft_max(logits)`).
- Score-correction bias: none. `exp_probs_b` is passed as `nullptr` (`ref/src/models/qwen4exp.cpp:997`). `gate_inp_b` is `nullptr` too (`ref/src/llama-graph.cpp:1969-1972`). The bias add is only `if (exp_probs_b != nullptr)` (`ref/src/llama-graph.cpp:2065`). qwen4exp creates no `exp_probs_b` tensor (`ref/src/models/qwen4exp.cpp:150-260`), and the GGUF has none (section 4).
- Top-k: `ggml_argsort_top_k(selection_probs, n_expert_used)`, stable descending by value (`ref/src/llama-graph.cpp` "select experts" block). Group routing off (`hparams.n_expert_groups` never set for qwen4exp).
- Renormalisation: `norm_w = true` (`qwen4exp.cpp:999`). `weights_sum = sum_rows(top-k weights)`, clamped `ggml_clamp(sum, 6.103515625e-5, INF)` (= 2^-14) at `ref/src/llama-graph.cpp:2141`, then `weights / sum` (block starts `:2134`).
- Scale: `w_scale = hparams.expert_weights_scale` (`qwen4exp.cpp:1000`). qwen4exp's loader never reads `LLM_KV_EXPERT_WEIGHTS_SCALE` (only the arch files in `ref/src/models/*.cpp` do; qwen4exp.cpp load_arch_hparams lines 26-148 do not), so the value stays the struct default 0.0f, and `if (w_scale != 0.0f && w_scale != 1.0f)` (`llama-graph.cpp:2149`) skips the multiply. Effective scale = 1.
- Activation: `LLM_FFN_SILU`, gate present, so `ggml_swiglu_split(silu(gate), up)`. `swiglu_clamp_exp` is 0 for this arch (`ref/src/llama-model.cpp:1324` fills 0; qwen4exp does not set it), so no clamp.
- Shared expert: not affected by expert count. `ffn_shexp` (width `n_ff_shexp`) times `sigmoid(ffn_gate_inp_shexp · cur)` (`ref/src/models/qwen4exp.cpp:1005-1036`); the gate is a [n_embd] vector, no n_expert in it.
- Metadata keys: none for gating / norm / bias for qwen4exp. Only `expert_count`, `expert_used_count`, `expert_feed_forward_length`, `expert_shared_feed_forward_length` are read (`qwen4exp.cpp:27-28`, generic `llama-model.cpp:1263-1265`). `expert_gating_func` and `expert_weights_norm` are ignored for this arch, so they cannot be used to switch behaviour.
- No n_expert-dependent constant besides the router arithmetic. `n_expert` only sets tensor shapes and the argsort width.

## 2. Same function in the engine

- Gating: softmax over ALL experts, hard-coded, not metadata. `eng/src/kernels/cuda/native_router.cu:70-112` (`route`, 512x10) and `:173-224` (`route_warp_topk<NE,K>`, the native path): max, `expf(v - max)`, sum, multiply by reciprocal. Generic path `eng/src/kernels/cuda/router_top10.cu:87-186`: `s_ex = exp((double) l - (double) mx)`, sum in double, `p = (float)(s_ex * inv)`, k passes of argmax with ties to the lower index (`:145-176`), renorm `sc = fmax(sum_k, 6.103515625e-05)` in double (`:180-186`). Header comment `router_top10.cu:9-13` states the same semantics as `ref/src/llama-graph.cpp`.
- Layer dispatch: `eng/src/core/layer.cpp:377-381` (native if `native_router_topk_supported(n_expert,k)`, which is only (512,10) or (256,8): `native_router.cu:435`), else `router_top10` (`layer.cpp:381`). So S (128,6) takes the generic path; T (256,8) would take the native path. Their float summation orders differ (native: expf in fp32, warp-tree sums; generic: exp in double, serial double sum). Not bit-identical to each other, only up to rounding.
- Bias: none in the engine's route. The only logit bias is the CCE bias (`native_router.cu:588-611`, `RouteCfg.bias`), opt-in by `STRATA_ROUTE_BIAS` (`eng/src/core/verify.cpp:206`), and it changes picks. It must be off.
- Scale / norm: `router_top10` always renormalises (`:180-186`); no `expert_weights_scale` is read anywhere in eng (grep for `weights_scale`, `gating`, `exp_probs`: no hits outside parity tests). Hard-coded, no metadata for gating/norm/scale.
- Metadata that IS read: `expert_count` and `expert_used_count` (`eng/include/strata/artifact/gguf_reader.hpp:667-668`), limit `expert_used_count <= expert_count` and `<= 64` (`gguf_reader.hpp:752-755`). Engine requires `expert_shared_feed_forward_length == expert_feed_forward_length` (`gguf_reader.hpp:712-717`). So S with shared FFN 512 and routed FFN 256 is REFUSED by the unmodified loader; T (routed 512, shared 512) is accepted. The modified engine must relax this check for S; T needs no change.
- Router weight storage: the engine keeps `ffn_gate_inp` as BF16 for the GEMV (`eng/src/core/layer.cpp:366-370`, `bf16_gemv` on `w_router->data`); the GGUF is F32 (section 4). A zero or F32-representable row converts exactly.

## 3. Dummy logit, exact zero weight, and the two fatal problems

Mathematical reduction (verified against the code above): with renormalisation over the picks, the pick weights are `w_i = exp(l_i) / sum_{j in picks} exp(l_j)`. The full-softmax denominator cancels. Therefore:
- For a dummy to add nothing, it must (a) never be among the picks, or (b) be among the picks with weight exactly 0 AND the pick count must match S's. (b) with top-8 needs the two extra picks to have p = 0 exactly; a dense softmax gives p > 0 for any finite logit within ~104 of the max, so p = 0 needs logit <= max - 104 (fp32 exp underflow). But a pick with p = 0 is only chosen (by index tie-break) if fewer than 8 experts have p > 0, which is false: the other 122 real experts all have p > 0. So (b) is impossible: the top-8 would be the top-8 REAL experts (ranks 7-8 at nonzero weight), not "6 real + 2 zeros". The renorm would then divide by sum of 8 and differ from S's sum of 6 by the factor (sum6 + p7 + p8)/sum6, which is not 1 in general.
- Option (a), dummies never picked with top-6 metadata: needs each dummy logit below the 6th-largest real logit for every token. The dummy logit is `w_d · x` with x = the normalised MoE input, which has no constant component. No finite router row guarantees a sign for every token. A -1e30 row entry gives -1e30 * (u·x), which is positive for about half the tokens. Dead.
- No bias term exists to fix this: `exp_probs_b` is not used by the reference qwen4exp graph (`qwen4exp.cpp:995`), not in the GGUF (section 4), and the engine has no such term (section 2).
- NaN trick (dummy logit NaN -> native path maps NaN probs to -FLT_MAX, `native_router.cu:87`, `:147`, `:200`): fails in the generic path, where `exp((double) NaN - mx)` makes the double sum NaN (`router_top10.cu:105-111`), and the reference's `ggml_soft_max` also propagates NaN. Not usable.
- Infinity: `-inf` logit has the same sign problem (w·x = -inf needs inf entries, and inf*0 = NaN for zero x components). Not usable.

Dummy logit to use: NONE exists that is exact for all tokens. (A -1e30 row is still wrong for tokens where u·x < 0.)

Engine features that treat a weight-0 pick specially (all must be OFF for any S/T comparison, since they change picks or skip work based on weight):
- Weight limit / HOBBIT floor `STRATA_ROUTE_WMAX`: default 0.099 via `standin_wmax_default` regardless of top-k (`eng/include/strata/kernels/native_router.hpp:80-93`, `eng/src/core/verify.cpp:508-510`). Applied at `eng/src/kernels/cuda/native_router.cu:666` and `:2439` (`if (wmax > 0 && w >= wmax) continue;`): a weight-0 pick is BELOW the limit, so it is NOT protected and becomes replaceable. Set `STRATA_ROUTE_WMAX=0`.
- Stand-ins / residency swap `STRATA_STANDIN`, `STRATA_ROUTE_RESIDENT`, `STRATA_ROUTE_RESIDENT_RANKS/_EDGE/_COUNT/_MAXRANK`, `STRATA_WANT_LOW`, `STRATA_ROUTE_BUDGET`, `STRATA_ROUTE_BUDGET_TAIL`, `STRATA_ROUTE_BUDGET_*` (`eng/src/core/verify.cpp:492-512`; `native_router.hpp` RouteCfg). `STRATA_STANDIN=1` = unlimited margin over ranks 0-9 (`verify.cpp:494-497`). Off by default only if unset; check each is unset.
- CCE router bias `STRATA_ROUTE_BIAS` (`verify.cpp:206,601`), changes picks.
- Tail skip `STRATA_ROUTE_TAIL_SKIP` (`eng/src/core/expert_source.cpp:6124-6131`) and `STRATA_LA_TAIL_SKIP` (skip logic `expert_source.cpp:3471-3474`, env read `eng/src/core/verify.cpp:8664` and `generate.cpp:20558`), drop experts by rank.
- Weight-threshold miss skip (the "weight rule", `expert_source.cpp:6388`, `g_tail_weight`, `set_tail_weight` at `:6170`): drops low-weight missed experts for free. A weight-0 pick would be skipped; output identical in value but the path differs. Turn off (tail weight 0).
- Layer-live thresholds `STRATA_LAYER_LIVE` (`expert_source.cpp:6192-6197`, `layer_live_refresh` `:6783`) and per-layer multipliers `STRATA_LAYER_SUB` (`verify.cpp:8987`), `STRATA_LAYER_SHARE`, `STRATA_LAYER_SENS`.
- Learned look-ahead `STRATA_LA_LEARN` (default mode 2 when unset, `eng/src/core/verify.cpp:149`; `generate.cpp:4557,10942`), `STRATA_LA_LEARN_NEXT`, `STRATA_LA_MODEL`, `STRATA_LA_EDGE_SKIP`.
- Self-learned mask `STRATA_MASK_RESIDENT` (`verify.cpp:176`, off unless set to nonzero; also `generate.cpp:20308`).
- Learned profile `STRATA_LEARN_PROFILE` (default ON when unset: `eng/src/program/generate.cpp:4000,4583`). Set `STRATA_LEARN_PROFILE=0` so the twin and the modified engine don't diverge through saved state.
- Loop/adapter `STRATA_LOOP_*`, latent tail tier, prompt/prefix caches and MoE cache readmit (`GGML_CUDA_MOE_CACHE_*`): routing-independent in intent, but they change which copy of an expert is read; turn off for the arithmetic comparison, or confirm on this project's repeats.
- Fused router `STRATA_ROUTER_FUSED` (default off, `eng/src/kernels/cuda/native_router.cu:393`): different kernel; keep the same setting on both sides.
- Also: the shared-expert and routed-expert quantised kernels (Q4_K/Q5_K mmq vs mmvq) choose a path by shape; run both legs on the same path flags.

Fairness for the router itself: S (128,6) and T (128,6) take the same generic `router_top10` path, so there is no kernel mismatch in the router for the chosen twin.

## 4. Router tensor and expert tensors (GGUF)

Read with `/usr/bin/python3 -I` and `tools/gguf_reader.py` (header only, no tensor data). Files: `/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (911 tensors) and `...-00002-of-00002.gguf` (1 tensor).

Metadata (qwen4exp.*): `block_count 41`, `embedding_length 2048`, `expert_count 256`, `expert_used_count 8`, `expert_feed_forward_length 512`, `expert_shared_feed_forward_length 512`. No `expert_gating_func`, `expert_weights_norm`, `expert_weights_scale`. (The task said 40 layers; the file says 41.)

Layer 0 tensors (GGML ne order, first dim = contiguous):
- `blk.0.ffn_gate_inp.weight` [2048, 256] F32: confirmed F32, router is 256 rows of 2048.
- `blk.0.ffn_gate_inp_shexp.weight` [2048] F32: shared gate vector.
- `blk.0.ffn_gate_exps.weight` [2048, 512, 256] Q4_K; `blk.0.ffn_up_exps.weight` [2048, 512, 256] Q4_K.
- `blk.0.ffn_down_exps.weight` [512, 2048, 256] Q5_K.
- `blk.0.ffn_gate_shexp` / `ffn_up_shexp` [2048, 512] Q8_0; `ffn_down_shexp` [512, 2048] Q8_0.
- No `exp_probs_b`, no router bias, no `*_exps.scale` / `input_scale` tensors in layer 0 (the filter printed every `blk.0.*` tensor; none present). Layer 1 expert tensors have the same shapes.

Consequence: expert gate/up have 512 rows of 2048 inputs (8 Q4_K blocks per row); down has 2048 rows of 512 inputs (2 Q5_K blocks per row). Expert count is the 256 in the ne2 dimension.

## 5. Zero-padding exactness in the quant formats

Block layouts (ggml, `/home/Projects/Strata/third_party/llama.cpp/ggml/src/ggml-common.h`):
- `block_q4_K` (lines 327-337): `ggml_half d; ggml_half dmin; uint8 scales[12]; uint8 qs[128]` = 144 bytes per 256 weights.
- `block_q5_K` (lines 344-355): `ggml_half d; ggml_half dmin; uint8 scales[12]; uint8 qh[32]; uint8 qs[128]` = 176 bytes per 256 weights.

Dequant (ggml `dequantize_row_q4_K` `ggml-quants.c:1529`, `dequantize_row_q5_K` `:1731`): `y = (d*sc)*q - (dmin*m)` with `sc, m` from 6-bit packed scales. Engine's own dequant (`eng/include/strata/artifact/dequant.hpp:177-196` Q4_K, `:207-235` Q5_K) is the same formula.

All-zero block: bytes 0 -> d = +0.0 (fp16 0x0000), dmin = +0.0. Then `d1 = d*sc = 0`, `m1 = dmin*m = 0`, `y = 0*q - 0 = +0.0` (or -0.0 only if q-sign path; any sum with +0 is exact). So an all-zero Q4_K / Q5_K block dequantises to exactly zero, and in the dot-product kernels (`eng/src/kernels/cpu/kq_avx2.cpp:118-123`: `dmin = -y->d * xdmin` and the d-term both multiply 0) it contributes exactly 0.

Layout check for the padding:
- gate/up, ne0 = n_embd = 2048: padding FFN adds new ROWS (ne1 512 -> 1024 if 256 -> 512 is per-expert; for the 256 -> 512 case the padded rows are appended at the end, each row 8 zero Q4_K blocks). Existing rows keep their exact bytes.
- down, ne0 = n_ff: each of the 2048 rows goes from 1 Q5_K block (256 inputs) to 2 blocks; the second block is all zero. Appending one zero block per row keeps every real block byte-identical and block-aligned (256 | 256).
- Activation between gate/up and down: silu(0) * 0 = 0 exactly; padded intermediate units are exact 0.
- The engine quantises the intermediate activation to Q8_K / Q8_1 for the mmq/mmvq dot products. Quantisation is per 32 or 256 block; the padded units start at a block boundary (256 | 256), so the real blocks quantise identically and the padded blocks are all zero (scale 0, values 0).
- Shared expert: untouched (width 512 both sides).

So FFN padding is exact in the quant formats. Up to float summation order only if a kernel's reduction tree depends on K (it may, for split-K kernels); the padded terms add exact zeros.

## 6. Other arithmetic that depends on expert count or FFN width

- Router softmax denominator: depends on n_expert, but cancels in the top-k renorm (section 3). Matters only if an expert is picked with p > 0 that should not be.
- `n_expert` also gates `native_router_topk_supported` (`native_router.cu:435`) and the generic kernel's thread loop: no numeric constant depends on it.
- Engine geometry check `n_ff == n_ff_shexp` (`gguf_reader.hpp:712-717`): S as specified (routed 256, shared 512) fails to load on the unmodified engine. This is the one place where the new shape is refused, independent of the twin.
- Engine top-k limit `expert_used_count <= 64` and `<= expert_count` (`gguf_reader.hpp:752-755`): fine for 6.
- Engine geometry default `Qwen4Exp` sets 256 experts / 8 used / FFN 512 (`eng/include/strata/core/geometry.hpp:101-111`): the old shape is the built-in default; T needs only its metadata changed.

## Recommended twin for the test (what is exact, what is not)

1. Build T from S's source tensors by padding only the routed FFN: gate/up append 256 zero rows per expert; down append one zero Q5_K block per row. Keep experts = 128, `expert_used_count = 6`, shared FFN 512. Then T differs from S only by zero padding. Verdict for this T: exact up to float summation order.
2. Do NOT use 256 experts / top-8 in T: the extra picks carry nonzero weight (section 3) and renormalisation changes. Do NOT use a -1e30 router row: the sign depends on the input.
3. If the 128 -> 256 expert padding is still required, it needs a router-side bias that the reference graph does not read (a patched reference, which is no longer the "unmodified" engine). Not recommended.
4. Run S and T with the switches in section 3 OFF and `STRATA_LEARN_PROFILE=0`, the same kernel flags on both sides, and distinct prompts per arm (prompt cache persists across runs).

## Open items / not checked

- I did not measure anything (read-only). The summation-order claim for the FFN-pad is from the code paths, not from a run.
- The task said the GGUF is 40 layers; the file says `block_count 41`.
- The engine stores `ffn_gate_inp` as BF16 for the GEMV (`layer.cpp:366-370`); the GGUF is F32. Zero rows convert exactly, so this does not affect the twin, but a nonzero F32 row is rounded.
