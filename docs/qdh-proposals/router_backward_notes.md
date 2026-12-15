# Router-logit backward path: ops, existing adjoints, memory, faithful vs approximated, FD check, stages

*15 Dec 2026. Read-only survey on branch rt-bwd (off qdh-controller). No build, no GPU, port 8095 not touched.
Every claim is `file:line` (READ: opened in this survey) or marked INFERRED. Where a line comes from an earlier
note and I did not re-open the source, it says so.*

Goal: the gradient of the next-token cross-entropy with respect to a layer's router logits (and so the router
parameters), through the later layers of the frozen model. Stage A is the RoMA-like scope (final HC read, LM head,
the last layer's routing). Stage B adds the last N layers with attention/GDN and HC. Stage C is the layers AAR
trains (mid/late attention). Nothing here touches serving.

---

## 0. The host, as the tree and the pack describe it

The "40-layer host" is the Qwen 35B-A3B UD-Q4_K_XL pack, not the Qwen3.8 GGUF that the served log describes.

- 40 layers. READ `/mnt/nvme/qwen4-pack/ud-q4_k_xl/experts.bin.src.json` (sources named Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf;
  those GGUFs are not on this box - `find /mnt /home /root -maxdepth 4` found none). READ `docs/qdh-proposals/engine.md:7` (40 layers x 256 experts).
- n_embd 2048: READ `index.txt` (`token_embd.weight` dims `2048 248320`).
- vocabulary 248320: READ `index.txt` (`output.weight` dims `2048 248320`).
- HC = 4 streams: READ `index.txt` (`blk.0.hc_ffn_down.weight` input 8192 = 4 x 2048, output 256; `hc_ffn_up` 256 -> 8192;
  `hc_ffn_inject` 8192 -> 4).
- Layer mix: 10 full-attention layers (blk.3, 7, ..., 39: `attn_q` 2048 -> 8192 incl. the output gate; `attn_k`/`attn_v` 2048 -> 512;
  `attn_output` 4096 -> 2048; `indexer.*` present) and 30 Gated-DeltaNet layers (blk.0 has `attn_qkv` 2048 -> 8192,
  `attn_gate` 2048 -> 4096, `ssm_out` 4096 -> 2048, `ssm_alpha`/`ssm_beta` 2048 -> 32). READ `index.txt` (`grep ^blk` counts:
  attn_q 10, attn_qkv 30, ssm_out 30). The 10 / 30 split and the every-4th placement follow from those counts (INFERRED for placement).
- Experts: 256 per layer, expert FFN width 512. READ `native_experts.txt` header (`n_expert 256`), `index.txt` (`ffn_gate_shexp` 2048 x 512),
  `engine.md:11` ({2048,512} tile). Expert top-k K = 8: from the task statement (INFERRED for the engine's config; the GGUF's
  `expert_used_count` was not read).
- Expert quant types per layer: gate/up = 12, down = 13 or 14 (READ `native_experts.txt` rows). By the ggml enum these are Q4_K, Q5_K, Q6_K
  (INFERRED from the enum; `moe_f16_kq.cu:43` confirms T_Q4_K / T_Q5_K use the same ids).
- Head `output.weight` type column reads 8 (READ `index.txt`); INFERRED = Q8_0.
- Serialised expert bytes: 21,390,950,400 B total (READ `native_experts.txt` header), so 0.535 GB per layer, 2.09 MB per expert.
- Pack `dense.bin` is 1,611,813,376 B (READ `ls`; index pool size), i.e. about 40 MB of dense tensors per layer (INFERRED upper bound,
  it may include the embedding in another file).
- Head and per-layer HC matrices are BF16 (READ: `prefill.cpp:373` comment and `layer.cpp:1516` require `Bf16InF32` for `output_hc_*`).

---

## 1. The exact chain, prompt path, one layer l

Notation: T tokens of one prefill chunk, HC = 4, N = 2048, LR = 256, E = 256, K = 8, FF = 512, V = 248320.
R is the residual, T x HC x N, fp32, row (t, c) at `R[t*D + c*N + d]` (READ `mixer_tap_notes.md` §1; not re-opened).

### 1a. The two halves per layer, and the HC read that starts each half

Each layer runs half 0 (mixing: attention or GDN) then half 1 (MoE). Both halves begin with the same HC read.

| # | Op | Where (READ) | Differentiable as written | Adjoint needs |
|---|---|---|---|---|
| 1 | Row norm `rs[t,c] = rsqrt(mean_d R^2 + eps)` | `kernels.cu:141-158` (`gr_norm_rs_kernel`); called `prefill.cpp:4527` | Yes (rsqrt, smooth) | R (or rs) |
| 2 | `xn[t,c,d] = R * rs * w_hn[c,d]` (stored bf16 as `xn16`) | `kernels.cu:152-158` | Yes; bf16 store = straight-through | rs, R, w_hn |
| 3 | `lo = xn16 @ W_down` (8192 -> 256, BF16) | `prefill.cpp:4540-4547` (`bf16_proj`, or the fused `strata_pf_hcdown_bf16` at ~4535) | Linear | xn16 (or W_down^T for dX) |
| 4 | `inj = xn @ W_inject` (8192 -> 4) | same GEMM or `strata_pf_hcdown_bf16` (`prefill.cpp:4540`, `m.inj`) | Linear | xn16 |
| 5 | `s = silu(lo / HC)` | `kernels.cu:436-443` (`gr_silu_kernel`, called `prefill.cpp:4548`) | Yes | lo |
| 6 | `gated = s16 @ W_up` (256 -> 8192, BF16) | `prefill.cpp:4550-4572` (`bf16_proj` into `m.gated`, or fused `gr_upmix` at `prefill.cpp:4559/4572`) | Linear | s16 |
| 7 | `mixed[t,d] = (1/HC) sum_c rs[t,c] * w[c,d] * R[t,c,d] * sigmoid(gated[t,c,d])` | `kernels.cu:160-180` (`gr_mix_r_kernel`, `prefill.cpp:4582`) | Yes (sigmoid, product) | rs, R, w_hn, gated |

Note for the record: `mixer_tap_notes.md` §1 step 1 writes `lo = silu(xn @ W_down)`. The kernel divides by HC before the SiLU
(`kernels.cu:438`, `const float x = lo[i] / (float) HC`). The backward must use the kernel's form (READ).

### 1b. The MoE half (half 1): router, top-k, experts, shared expert, combine

| # | Op | Where (READ) | Differentiable as written | Adjoint needs |
|---|---|---|---|---|
| 8 | `logits = bf16(mixed) @ W_r^T` (2048 -> 256, BF16, fp32 out) | `prefill.cpp:4957` (`bf16_proj`); `mixed_bf` from `prefill.cpp` mixed write | Linear in the bf16-rounded input (straight-through for rounding) | mixed_bf, W_r |
| 8' | LoRA on the logits (loop adapter, `LoopTarget::kMoeGate`) | `prefill.cpp:4958` (`loop_lora_add` on `m.logits`), kernel `loop_adapter.cu:2253` | Linear; forward only in tree | the adapter's A, B |
| 9 | Routing: softmax over all E, top-K by probability, renormalise over the K picks | `kernels.cu:2264-2300` (`route_kernel`, called `prefill.cpp:4959`); generic path `router_top10` | See §2 | p (softmax over all E), ids |
| 10 | Expert gate/up: `g_ek = Wg_e x`, `u_ek = Wu_e x` on the picked experts, activations quantised to int8 first | `prefill.cpp:5223-5224` (`quantize_act`), `prefill.cpp:5714-5717` (`mmq::quantize_scatter`); GEMM paths `moe_mmq.cu`, `moe_fused.cu`, `moe_fused_iq.cu`, `moe_f16_kq.cu` (choice at `prefill.cpp:5180-5187`) | Linear in weights; the int8 rounding is straight-through | x_e (mixed rows, per slot), Wg_e, Wu_e (weights, quantised) |
| 11 | `h_ek = silu(g_ek) * u_ek` (interleaved gate/up layout) | `kernels.cu:2441-2446` (`swiglu_il_kernel`); `kernels.cu:2448-2455` (`swiglu_pair_kernel`, the shared expert's pair) | Yes | g_ek, u_ek (or recompute from them) |
| 12 | Down: `y_ek = Wd_e h_ek` (512 -> 2048; the `Dm` rows) | the expert GEMMs, same paths as 10 | Linear; H is re-quantised to int8 in the fused paths (straight-through) | h_ek, Wd_e |
| 13 | Shared expert: `h_s = silu(Wg_s m) * (Wu_s m)`, `sh = Wd_s h_s` | `prefill.cpp:5144-5156` (`shared_expert` lambda) | Yes | m, Wg_s, Wu_s, h_s |
| 14 | Shared scalar gate `sg[t] = w_sg . m[t]` (1 x N, BF16) | `prefill.cpp:5157-5158` (`m.gemm.bf16(m.mixed_bf, wgi, m.sg, ...)`) | Linear | m, w_sg |
| 15 | MoE combine: `bo[t,d] = sum_k w_tk * y_{slot(t,k),d} + sh[t,d] * sigmoid(sg[t])` | `kernels.cu:2463-2478` (`moe_combine_kernel`), `kernels.cu:2483-2505` (`moe_combine4_kernel`), peer variants `kernels.cu:3356`, `3380`; call sites `prefill.cpp:6485-6493`, `6555`, `6612` | Yes (linear in w and y; sigmoid on sg) | w (K values), y (T*K x N), sh, sg |
| 16 | HC write: `R_next[t,c,d] = R[t,c,d] + bo[t,d] * 2 * sigmoid(inj[t,c] / HC)` | `kernels.cu:467-473` (`gr_write_kernel`); fused forms `kernels.cu:205`, `254`; call sites `prefill.cpp:6571`, `6593` | Yes; the scale depends on `inj`, which depends on R through step 4 | bo, inj (of THIS half, read at step 4 before the write) |

Two facts from the read that matter for the backward:
- The write scale uses the inject of the same half (the half's own step 4). `m.inj` is overwritten by the next half's inject
  (`mixer_tap_notes.md` §2, not re-opened). The backward must keep each half's `inj` (T x 4) before it is overwritten.
- The MoE combine is the only place the router's weights enter. `bo` is linear in `w` for fixed `y` (`kernels.cu:2476`).

### 1c. The mixing half (half 0) that precedes each MoE half

**Attention layers (10 of 40).** The read of §1a feeds:
- Q/K/V/gate projections of the normed row (not re-opened; they are the `native_proj` calls before `prefill.cpp:4943`).
- RoPE and the QK norms (`kernels.cu:2515` `rope_kernel`, `kernels.cu:2540` `rms_rope_rows_kernel`).
- Sparse selection: an indexer picks blocks per query (`prefill.cpp:4819`, `:4866` `qsa_block_topk`; `kernels/cuda/qsa_select.cu:63` `block_topk_kernel`). The selection is discrete: no gradient.
- Attention over the selected cells with an online softmax, not stored (`prefill.cpp:4928` `qsa_prompt_attn_batch_gated`; `include/strata/kernels/qsa_prompt_attn.hpp:9-11`). The KV pool is int8/q4 (`qsa_prompt_attn.hpp:19-20`), so the backward reads dequantised K/V (straight-through on the codes).
- Output gate: `o = a * sigmoid(q_gate)` (`kernels.cu:2582-2587`, `gate_attn_kernel`; fused variant at `prefill.cpp:4928`).
- Output projection `bo = W_o o` (`prefill.cpp:4943`, `native_proj`).

**GDN layers (30 of 40).** READ `kernels.cu:482-491` (`gdn_gates_kernel`), `kernels.cu:593-650` (`gdn_rec_kernel`, the recurrence), `layer.cpp:332-333` (output norm and gate):
- `gate = softplus(ab + dt) * ssm_a` (`kernels.cu:488-489`); `beta = sigmoid(ab_beta)` (`kernels.cu:490`).
- Causal conv over the qkv channels (`kernels.cu:493` `gdn_conv_kernel`, `:569` history update).
- L2 norms of q and k (`kernels.cu:579` `gdn_l2_kernel`).
- Recurrence per value head (`kernels.cu:593-650`). With `g = exp(gate)`:
  `kv = S^T k`, `delta = beta * (v - g * kv)`, `S <- g * S + k delta^T`, `o = S^T q / sqrt(128)`.
  The state S is 128 x 128 per value head. The head count (32) and S = 128 are INFERRED from the `ssm_out` and `ssm_alpha` shapes in §0.
- Output: RMS norm of `o` times `gamma` times `sigmoid(z)` (`kernels.cu:2250-2260` region; `layer.cpp:332-333`).
- Output projection `bo = W_out y` (`prefill.cpp:4650`, from `mixer_tap_notes.md` §2).

The mixing half is what makes later positions depend on earlier ones: attention through K/V, GDN through the state.

### 1d. Final norm (HC read) and the LM head

READ `core/family_layout.hpp:221-228`: the head is `output_hc_down`, `output_hc_up`, `output_hc_norm` (not a plain norm)
plus `output.weight`. READ `core/layer.cpp:1499-1519` (`lm_head_mix`, `lm_head`):
- `gr_read(R, output_hc_norm, output_hc_down, output_hc_up, ...)` (`layer.cpp:1516-1518`). This is the same read as §1a
  (norm, down, silu, up, mix), so its adjoint is the same adjoint as §1a with a different weight set.
- `quantize_q8_K(mixed, head_q8k)` (`layer.cpp:1520-1521`): the head's input is Q8_K-quantised (straight-through).
- `gemv_quantized(output.weight, head_q8k, logits)` (`layer.cpp:1521-1523`).

Next-token CE: `dlogit = softmax(logits) - onehot(target)` per position. Then `d mixed_final = W_out^T dlogit` (a transposed
quantised GEMV, not in the tree; see §2 for what exists).

### 1e. The chain from the loss to the router of layer l (what the backward multiplies)

```
loss --(CE)--> logits_t  --(head GEMV^T, Q8_K straight-through)--> mixed_final_t
  --(HC read adjoint, output_hc_*)--> dR_final
  --(for each later layer m>l, reversed: HC write adjoint of half 1 (scale 2sig(inj/HC) and bo),
       MoE combine adjoint (dw_tk = <dbo_t, y_tk>, dy_tk = w_tk dbo_t, dsh, dsg),
       expert adjoint (dy -> dh -> dx via Wd^T, Wg^T, Wu^T), HC read adjoint of half 1,
       HC write adjoint of half 0, mixing-half adjoint (attention or GDN), HC read adjoint of half 0)
  --> dmixed_l (the MoE input of layer l) --> d logits_l  (through the softmax/renorm adjoint of §2)
  --> d W_r^l = dz_l^T mixed_l   (outer product over the chunk's T rows)
```

For the router of layer l itself, the path that matters is: `dL/dw_tk` (from the combine, at layer l, using the
gradient that arrived from above) and then the softmax/renormalisation Jacobian. The expert and layer-l HC adjoints only
matter for propagating the gradient to the layers below l, which the router target does not need. So for router l:
the backward runs over layers m > l and the MoE combine of layer l. Layer l's own expert weights are not needed to get
dz_l from dbo_l (the expert outputs y_tk are stored in the forward).

One backward pass over the last N layers gives the router gradients for all N layers at once (each router's gradient is
read at its own combine on the way down).

---

## 2. The top-k gradient: what the published methods do, and what THIS engine computes

**This engine's forward (READ).** `route_kernel` (`kernels.cu:2264-2300`):
1. Softmax over ALL experts: `v_i = exp(z_i - max) / sum_j exp(z_j - max)` (`kernels.cu:2279-2280`), NaN mapped to -FLT_MAX.
2. Top-K selection by those probabilities, lowest id on ties (`kernels.cu:2281-2296`). Selection is `argmax`, no gradient.
3. Weights: `w_k = p_{ids_k} / max(sum_{j in K} p_{ids_j}, 6.1e-5)` (`kernels.cu:2299-2300`). **Renormalised over the picked set.**
4. The generic path for other expert counts (`router_top10`, `kernels/cuda/router_top10.cu`; the parity reference
   `src/kernels/router_fused_shape_parity.cpp:5` says it is renormalised with the 2^-14 clamp) uses the same rule (READ comment; the code is not re-opened).

Consequence (READ from 2-3, and the algebra is exact): `p_k / sum_{j in K} p_j = exp(z_k) / sum_{j in K} exp(z_j)`, so
`w_k` depends only on the K picked logits. The softmax denominator over the non-picked experts cancels. For the
backward this means:

- `dw_k / dz_e = w_k (delta_ke - w_e)` for e in K, and `0` for e not in K.
- The full-softmax normalisation over the other experts is NOT in the gradient. (Only the selection depends on it, and the selection has no gradient.)
- The 6.1e-5 clamp is inactive in practice (the picked mass is never that small when K = 8 of 256); if it is, the gradient is zero there (INFERRED).

**What the published methods take (evidence files, not re-read).**
- AAR (2609.20974): "trained through standard HF MoE code; the gradient flows through the softmax weights of the selected experts; the selection has no gradient." Evidence: `/mnt/nvme/strata-data/qdh/router/papers/H_recipes_aar_remoe.md:4-9`. The AAR recipe itself says the routing is `g = beta0 g_std + B(alpha g_attn)` (H file line 6-8), then softmax over the top-k of `g`. The recipe does not state whether the top-k weights are renormalised (**NOT STATED** in the evidence file).
- ReMoE (2605.27081): trust term `KL(P_t || sg(P_ref))` with `P = FULL softmax over routed experts` (H file line 21-22). This one does use the full softmax (before top-k) in its loss, so its gradient does flow through the full softmax; it is a different objective and is not the AAR form.
- RoMA (2511.07419): trains through the gates of the last 5 MoE layers with CE on the answer letter (I file lines 3-13). Its manifold term may carry no gradient (I file line 8-9; flagged there as a POSSIBLE BUG, not verified against the raw file).
- General knowledge, NOT verified in this survey (marked): Hugging Face Qwen-MoE / OLMoE routers take a softmax over all experts, then top-k, then optionally renormalise (`norm_topk_prob`). The gradient flows through the softmax weights of the selected experts and the top-k is a hard selection. Our engine's forward renormalises (READ above), so its backward must use the renormalised Jacobian in §2 above, not the un-normalised one, to match the forward.

**Decision for the notes.** Use the engine's renormalised form exactly (the READ form above). The backward is the Jacobian of
`w(z) = softmax over the picked K logits`, with the picks held fixed. This is what the engine's forward computes, so it is the faithful choice. If a later AAR port wants un-normalised weights, the forward must change first.

**Stand-ins and pins change the forward** (READ): `standin_route_k` (`kernels.cu:2307` onward) swaps picks and, for a swapped token, re-softmaxes the chosen logits (its comment at `kernels.cu:2304-2306`). `loop_pin_picks` (`prefill.cpp:5100-5105`) pins picks. Both are opt-in and both change `ids` and `w` relative to `route_kernel`. The training forward must run with stand-ins and pins off, or the backward is for a different function.

---

## 3. Existing adjoints and gradient code in the tree (search results)

**What exists (READ):**

| Item | Where | What it does | Reusable for this? |
|---|---|---|---|
| `la_b_grad_k<NE>` | `src/kernels/cuda/native_router.cu:3056-3090` | Gradient of a centred MSE over the true top-32 plus a hinge on the other 480, with respect to the PREDICTED logits (`g`), and `du = g B` through a rank-r linear predictor. Block per (token, set), thread per expert. | Partly: the pattern "gradient w.r.t. logits, then B^T" and the block reduction are reusable. It is a one-hop predictor, not a model backprop. |
| `la_b_upd_b_k`, `la_b_upd_a_k` | `native_router.cu:3093-3130` | Updates of the low-rank predictor's B and A from `du`. | Pattern only. |
| AdamW | `native_router.cu:2842` (`p -= lr * (m/c1 / (sqrt(v/c2) + eps) + wd * p)`) | Decoupled AdamW update on the learner's parameters. | Yes, the update rule is directly reusable for the router's parameters (W_r, b). |
| look-ahead learner moments and reset | `native_router.cu:3254-3275` (`la_b_reinit_k`, `la_b_wend_k`) | Slot reset and timing. | Not needed. |
| `tools/predictor/pred_online.py` | `:209-231` (`torch.optim.Adam`, `loss.backward()`, `mse_loss`, `log_softmax`) | Offline router-logit learners (full router copy, low-rank A/B, bias, scale) trained with torch autograd on traced router inputs. | Yes for a reference implementation of the router-logit loss and its gradient on TRACED inputs. torch 2.8.0 (CPU) is installed (`python3 -c "import torch"`, READ). It does not backprop through the model. |
| `tools/predictor/pred_prefill.py` | `:128-144` (same pattern) | As above, on prefill traces. | Same. |
| `tools/qdh/router_delta.py` + `include/strata/core/router_delta.hpp` | header of `router_delta.py` | Rank-1 router term `W' = W + alpha b w^T`, a side file keyed to the model identity; applied in memory at start. | Yes, as the delivery format for the trained router (see §7). Forward only. |
| `tools/lowrank_fit.py` | `:1-25` | Offline SVD-whitened low-rank expert copies, not a gradient. | No gradient; not reusable for the backward. |
| subfit learner | `src/kernels/cuda/subfit_apply.cu` (per-pair correction), `subfit_capture.cu` (capture), `tools/subfit_fit/fit_math.cpp` | Stand-in correction and fit; forward/least-squares. | No model gradient. |
| loop LoRA | `src/kernels/cuda/loop_adapter.cu:2121-2126`, `:2236-2238`, `:2272-2309` (cuBLAS OP_T GEMMs, forward) | Forward LoRA on the HC read, the mixer, and the router logits (`prefill.cpp:4958`). The grep for backward/grad in this file finds no gradient kernel (READ). | The LoRA shapes are the ones a router adapter would use. No backward exists. |
| transposed GEMMs | `src/prefill/gemm.cu:1003, 1042, 1095, 1109, 1128, 1210` (cuBLAS CUBLAS_OP_T on BF16 / FP32 weights) | Forward GEMMs. The same call with the other transpose gives dX = W^T dY for dense BF16 weights (router, HC, shared gate, which are BF16: `prefill.cpp:373`). | Yes for dX through BF16 dense weights (router, HC, shared gate, head HC). Also `src/prefill/gemm_bf16_parity.cu:104` (CUBLAS_OP_T). |
| dequantisers | `src/kernels/cuda/dequant_bf16.cu`, `dequant_s2.cu`, `src/prefill/moe_f16_kq.cu:43-71` (Q4_K/Q5_K gate-up to FP16 tiles) | Forward dequant for the FP16 expert path. | Use these to get W_e in FP16 for the expert dX (per expert, §5). |
| `drafter` | `tools/drafter/dflash_offline.py` | Replays a DFlash drafter on an engine trace. Not trained here. | No. |

**What does NOT exist (searched; READ on the grep):**
- No `*_bwd`, `softmax_bwd`, `silu_bwd`, `rms_bwd`, `dq`/`dk`/`dv` attention kernel (`grep -rn "_bwd\|bwd_\|rms_bwd\|softmax_bwd\|dsilu\|silu_bwd"` in src and include, empty).
- No gradient kernel for the HC read, the HC write, the MoE combine, the expert GEMMs, the attention, the GDN recurrence, or the head.
- No transposed GEMV for quantised weights (the expert formats and `output.weight` Q8_0). The only transposed GEMMs are on BF16/FP32 weights.
- No autograd in the engine (C++/CUDA). Autograd exists only in `tools/predictor/*.py`.
- The words "backward", "adjoint", "grad" in `src/kernels/ngram.cpp`, `include/strata/spec/suffix_drafter.hpp`, `src/kernels/cuda/s_gemv.cu:22` are comments about other things (READ).

**So:** the router-level gradient (softmax/renorm Jacobian, the combine's `<dbo, y>` contraction, the outer product
`dW_r = dz^T mixed`) is new but small. Every model-level adjoint in §1 is new work.

---

## 4. Memory: what to keep for T = 512, by shape

Sizes at T = 512, N = 2048, HC = 4, K = 8, LR = 256, FF = 512, E = 256, V = 248320. fp16 unless noted. The computed table
is from `python3` on these shapes (not from a run).

**Per layer, what the backward needs from the forward:**

| Item | Shape | Size | Note |
|---|---|---|---|
| R checkpoint (layer input) | T x HC x N, fp32 | 16.0 MB | Recompute the layer's halves from it (exact). |
| HC read, per half (x2): `xn16` | T x 8192, fp16 | 8.0 MB each | |
| HC read, per half: `gated` | T x 8192, fp16 | 8.0 MB each | Needed for `sigmoid(gated)` derivative. fp32 would be 16 MB. |
| HC read, per half: `lo`, `inj`, `rs` | T x 256 fp32, T x 4, T x 4 | ~0.5 MB | |
| MoE: `mixed` (router input, bf16) | T x N | 2.0 MB | |
| MoE: router logits (fp32) | T x 256 | 0.5 MB | softmax recomputed from these. |
| MoE: expert gate/up (interleaved) | T*K x 2*FF | 8.0 MB | `h` re-derived from these. |
| MoE: expert outputs `y` (the Dm rows) | T*K x N, fp16 | 16.0 MB | Needed for `dw = <dbo, y>`. fp32 would be 32 MB. |
| MoE: shared expert (`g_s`, `u_s`, `sh`, `sg`) | T x FF, T x FF, T x N, T | ~3 MB | |
| Mixing half, attention layer: q (with gate), attention output, K/V chunk | T x 8192, T x 4096, T x 512 x 2 | ~13 MB | Softmax stats (T x 16 fp32) recomputed; the gradient into earlier chunks' K/V is cut (§5). |
| Mixing half, GDN layer: qkv conv output, z, o | T x 8192, T x 4096, T x 4096 | ~16 MB | |
| GDN state checkpoints (fp32), every C tokens | (T/C) x 32 x 128 x 128 x 4 B | C=32: 48 MB incl. the 16 MB above; C=64: 32 MB | Recompute inside a chunk. Storing every step would be 1 GB per layer (512 x 2 MB). |

Per layer, both halves together (fp16, GDN with C = 32): R checkpoint 16 + two HC reads 33 + MoE 30 + GDN half 48 = **about 127 MB**.
Attention layer: 16 + 33 + 30 + 13 = **about 92 MB**. Average over the 40-layer mix (30 GDN, 10 attention): **about 118 MB per layer**.

**Totals for N last layers (fp16):**

| N | Activation store | Notes |
|---|---|---|
| 3 | 0.35 GiB | |
| 5 | 0.58 GiB | |
| 17 | 1.96 GiB | |

Head (per chunk, not per layer):
- `mixed_final`, fp32, T x N: 4 MB.
- Logits: fp32 for all 512 positions is 485 MB; fp16 is 243 MB. **Do not store full logits.** Compute the CE and `dlogit` in chunks of 64 positions: 60.6 MB transient (fp32) per chunk.
- The head weight `output.weight`: fp16 dequantised would be 0.95 GiB, which does not fit beside the model here. Use a streamed Q8_0 transposed GEMV (new kernel) or dequant in row blocks of 8192 vocab rows (33.5 MB fp16 per block).

**Versus the card's free memory beside the loaded model.**
- The served engine's log says `456 MiB of VRAM free with everything loaded` (READ `lan_server.log:38`, also `:894`, `:979`).
- That log is from 2026-10-10 (`lan_server.log:1`), an RTX 3060 (`:12`) running the Qwen3.8 IQ3_S pack (the expert cache is 2721 slots, 5.22 GiB, `:18`). It is NOT the 35B host, and it is two months old. I did not find a log for the 35B host in the tree (INFERRED: none exists).
- So: with the 3060 numbers, 0.35 GiB (N = 3) only just fits and N = 17 (2.0 GiB) does not fit beside the model. The look-ahead cache would have to shrink.
- **Recommendation:** keep the activations in pinned host RAM (the memory notes give the box as 31 GB; not re-read here), and move one layer's set (about 118 MB) to the GPU at a time. The same log's PCIe probe reads 24.6 GB/s host-to-device (READ `lan_server.log`, line of "strata generate: PCIe probe"), so that is about 5 ms per layer.

---

## 5. Cost of the backward: bytes per step, expert reads

**Expert bytes per layer:** 256 experts x 2.09 MB = **0.535 GB per layer** (READ header total / 40 / 256; per-expert 2.09 MB).

At T = 512, K = 8, the 4096 picks cover essentially all 256 experts in a layer (INFERRED: a chunk this size touches most experts; the true count is measurable with the existing routing trace).

**Per backward step over N layers (each expert read once, activations kept):**

| N | Expert bytes | NVMe at 2.9 GB/s | NVMe at 3.4 GB/s |
|---|---|---|---|
| 3 | 1.60 GB | 0.55 s | 0.47 s |
| 5 | 2.67 GB | 0.92 s | 0.79 s |
| 17 | 9.09 GB | 3.13 s | 2.67 s |

NVMe rate: the task's 2.9-3.4 GB/s (NVMe Gen3 ceiling, `project_nvme_gen3_ceiling_nov22`; not re-read). If the forward is recomputed instead of stored, double these.

**Dense bytes per step:** the BF16 HC matrices (`hc_ffn_down` 8192x256 = 4.2 MB, `hc_ffn_up` 4.2 MB, `inject` 65 KB, per half) and the router (2048x256 BF16 = 1.0 MB), shared gate, and the attention/GDN matrices. READ `index.txt` byte columns (blk.0 values above). Per layer dense is roughly 40 MB (INFERRED from `dense.bin` size / 40). Small next to experts.

**Expert backward needs no weight gradients, only dX.** The router gradient needs `dw_k = <dbo, y_k>` (from the stored `y`), so the expert path only needs `dh = Wd^T (w dbo)`, then `dg, du` by the SiLU derivative, then `dx = Wg^T dg + Wu^T du`. Per expert this is a transposed quantised matvec over the rows routed to that expert. No expert `dW` is needed.

**Per expert dequant:** FP16 gate + up + down for one expert = 6 MB (3 matrices of 2048 x 512 x 2 B). Dequantise one expert at a time from its packed bytes into a 6 MB scratch, do its rows, discard. The full layer in FP16 would be 1.5 GB, which is too big. `moe_f16_kq.cu` already dequantises Q4_K/Q5_K into FP16 tiles, so the path is there (READ `moe_f16_kq.cu:43-71`); the down projection's type (Q5_K or Q6_K) needs a check (INFERRED: the FP16 kernel covers Q4_K and Q5_K only, `moe_f16_kq.cu:308`, so Q6_K down would need its own dequant; `dequant_s2.cu` may cover it, not read).

**Activation traffic:** about 118 MB per layer over PCIe (both directions), about 5 ms per layer at 24.6 GB/s.

---

## 6. Faithful vs approximated, per choice

**Exact (up to float rounding):**
- The renormalised top-K weights and their Jacobian (§2). It matches the engine's forward: `route_kernel` computes exactly this (READ).
- SiLU, sigmoid gates (shared, HC read, HC write, attention output gate), RMS norm, GDN recurrence, the combine (all READ as smooth ops).
- Recompute vs store: exact. The R checkpoint + recompute of each half reproduces the forward bit-for-bit only up to the summation order; the gradient is the same function.
- Fused forward kernels with separate backward kernels: exact up to rounding (the usual case).
- The gradient through the HC write's scale `2 sigmoid(inj/HC)` (through `inj`, which depends on R): exact if kept; approximation if dropped (see below).

**Approximated (choose explicitly, and record which):**
1. Rounding: bf16 storage of `xn`, `mixed`, `lo`, `gated`; int8 activation quantisation before every expert GEMM and before the head (`quantize_q8_K`); fp16 `y`. The backward treats each rounding as the identity (straight-through). Error is at the rounding level of the forward.
2. Expert weights: the backward uses the dequantised weights (exact for the dequantised model; the forward's own quantised GEMM differs by its int8 activation rounding, item 1).
3. Gradient through the HC write's inject scale (`2 sigmoid(inj/HC)` depends on R). Dropping it is an approximation. The notes recommend keeping it (it is one extra T x HC product).
4. Gradient through later layers' HC read gates (`sigmoid(gated)` in `gr_mix_r`, §1a item 7). Dropping it is the approximation the task names. Keep it for faithful; drop it only as a labelled speed option.
5. Gradient across the chunk boundary: attention K/V and GDN state from earlier chunks (earlier prefill chunks, or the cache) are constants (truncated). This is exact only when the chunk is the whole prompt. Label it.
6. The selection (top-K, indexer blocks, stand-in swaps): zero gradient, as the published methods do (H file line 4-9 for AAR and ReMoE behaviour). This is the same as the forward's discrete structure: exact in the sense of the piecewise function.
7. Stand-ins and pins: must be off in the training forward (§2). Otherwise the backward is for another function.
8. The loop LoRA on the logits (`prefill.cpp:4958`): if on, its A, B are constants for this backward (they are learned elsewhere).

---

## 7. Finite-difference check design

Target: the gradient of `L = sum_t CE_t` (over the chunk's next-token positions) with respect to router logit `z_{t,j}` of layer l, or with respect to a router parameter.

**The perturbation mechanism.** The existing `STRATA_ROUTER_DELTA` side file adds `W' = W + alpha b w^T` to a layer's router (READ `src/program/generate.cpp:8518-8530`, `include/strata/core/router_delta.hpp`, `tools/qdh/router_delta.py` header). With `b = e_j` (one expert) and a chosen vector `w`, it perturbs one logit by `alpha (w . x_t)` for every token.
- Caveat (READ, `docs/qdh-proposals/router_delta_notes.md`): the term is rounded once to bf16. A term smaller than half a bf16 ulp of a router entry is lost. So the FD must use the REALISED matrix: read back `W' - W` in fp32 and compute the predicted change from that, not from alpha.

**Predicted change:** `dL_pred = sum_t sum_j g_{t,j} * (W'_j - W_j) . x_t`, with `g = dL/dz` from the backward and `x_t` the bf16 router input (`mixed_bf`).

**Measured change:** central difference `(L(alpha) - L(-alpha)) / (2 alpha)` along the same direction, with `L` from the forward.

**The scorer for L.** The engine has teacher-forced per-position logprobs: `STRATA_LOGPOS` (and `STRATA_LOGPOS_TOPK`) in `verify.cpp:8343` and `generate.cpp:16825`, read by `tools/quant_quality.py` (its RUN.tsv format: pos, target id, logp target, argmax, logp argmax, READ from its docstring). These are on the decode windows. **The prefill path does not return per-position logits** (INFERRED from `lm_head` being called for the last row; `layer.cpp:1521` is one GEMV over `bb.mixed`). So the FD either (a) uses the decode-window scorer on the same tokens (same model, decode numerics, both legs use the same path, so the FD is internal to that path), or (b) adds an opt-in per-position head dump on the prefill path, which is a new switch.

**Choosing eps and the logits.**
- Noise floor first: run the unperturbed forward twice and compare L. Any nonzero spread is rounding noise; eps must make `|L(+) - L(-)|` at least 100 times that spread.
- Keep every pick away from the top-K boundary: for each token and layer, require the gap `z_{t,(K)} - z_{t,(K+1)}` to be larger than `2 |alpha| max_j |w . x_t|` for the chosen alpha. Tokens that violate it are dropped from L (or the chunk is filtered offline before the run).
- Use alpha in a geometric sweep (e.g. 1e-2, 3e-3, 1e-3). The slope should converge; a slope that changes with alpha beyond the noise means a picked expert flipped.
- Pass criterion: relative error below ~1% at the best alpha, and the same sign for the two stage-A choices.
- Run with stand-ins, pins, the loop LoRA, and the look-ahead learner OFF, and with a fixed prompt-cache-free session (the session cache persists across restarts, so use distinct prompts per arm; see memory `feedback_prompt_cache_persists_in_tests`).

The check runs on a box other than 8095, with the same model pack. No GPU is used by this design step.

---

## 8. Staged build plan

Every stage is opt-in. Nothing is allocated when its switch is unset. Each switch gets one About row in `serve/engine_switches.py` (READ: the `ROWS` list at `:34`; the format is `(name, label, kind, default, about, values)`, e.g. the `STRATA_ROUTER_DELTA` row at `:209`). The default path is unchanged.

Common pieces (all stages):
- A training-mode switch that the offline tool sets: `STRATA_ROUTER_GRAD=<path>` (opt-in). It turns on the activation store and writes the gradient and the trained router side file. Off: nothing is allocated.
- Idle-time / offline only: it runs as a tool (new file `tools/router_grad/` in Python with the engine's CUDA kernels via a new `--router-grad` mode of the engine binary), not in the serving loop. Serving refuses it while a request is in flight.
- The trained part is saved as a side file keyed to the model identity, in the same style as `router_delta.hpp`: "RDL1"-style header with the model identity (u64), n_layers, n_expert, n_embd, and per-layer (alpha, b, w) or the full delta. `router_delta_check` already refuses a file for another model or shape (`generate.cpp:8524-8527`). Reuse that check.
- Loading: through `STRATA_ROUTER_MODULE`. Today the parser accepts only `copy` and refuses everything else (READ, `git show rt-commit:include/strata/core/router_module.hpp`, `router_module_parse`). The module file would be a new value (e.g. `file:<path>`), which the header comment says is "the next step" and must fold a digest into `c.switches` (generate.cpp) and `serve/server.py` `prompt_cache_fingerprint`, like `STRATA_ROUTER_DELTA` does (READ, same header). The learned module is then a delta on the router arena before the commit reads it.

**Stage A: final HC read + head + the last layer's routing.**
- Files to add: `src/prefill/router_grad_head.cu` (CE and dlogit in 64-position chunks; transposed quantised GEMV for `output.weight` Q8_0, streamed in row blocks; adjoint of the output HC read (`gr_read` backward: rms, down, silu, up, mix); the combine adjoint for layer 39; `dw = dz^T mixed` via cuBLAS OP_T on fp32).
- Files to change: `src/core/layer.cpp:1499-1523` (keep the head's pieces needed: `lm_head_mix`, `gemv_quantized`), `src/prefill/prefill.cpp` (keep `y` (Dm) and `mixed_bf` of layer 39 when the switch is on; keep `inj` of both halves of layer 39).
- Expert weights read: none (the router of layer 39 needs `y`, which is stored). Head weight read: once (`output.weight`, about 0.5 GB Q8_0 by the type).
- Switch: `STRATA_ROUTER_GRAD_LAYERS=39` (opt-in, the list of layers whose router is trained; stage A supports one layer, the last).
- Where: idle-time tool.
- Test: §7 FD check on layer 39 only. This stage is the fastest way to validate the whole pipeline end to end.

**Stage B: the last N layers, including attention/GDN and HC.**
- Adds: the expert adjoint (dX through the stored picks, per expert dequant of §5), the attention adjoint (`qsa_prompt_attn` backward, selected cells only, straight-through on int8 K/V), the GDN adjoint (chunk-checkpointed reverse scan over the recurrence of §1c), the HC write and read adjoints of both halves of each layer, conv1d adjoint (small).
- Files to add: `src/prefill/router_grad_moe.cu` (expert dX, combine adjoint for all layers, dequant of one expert at a time), `src/prefill/router_grad_mix.cu` (attention and GDN adjoints), `src/prefill/router_grad_hc.cu` (HC read and write adjoints).
- Files to change: `src/prefill/prefill.cpp` (per-half activation store behind the switch; R checkpoint per layer; `inj` per half kept), `src/kernels/cuda/native_gdn.cu` or `gdn.cu` (checkpoint per 32 tokens behind the switch).
- Memory: §4 table, 0.35-2.0 GiB for N = 3-17; host-pinned storage, one layer on the GPU at a time.
- Cost: §5 (one expert read per layer per backward pass; N = 17 about 3 s at NVMe rate).
- Choose N and the approximations of §6 explicitly (items 4 and 5 are the ones to label).
- Test: FD check of §7 on each of the N routers, one at a time.

**Stage C: the layers AAR trains (mid/late attention).**
- AAR's gate needs attention weights of the last M = 40 tokens averaged over heads (H file lines 6-8). The QSA kernel does not return those (it computes sparse attention over selected blocks with an online softmax and no stored probabilities; `qsa_prompt_attn.hpp:9-11`). Add a small kernel that computes the last-M attention row for each query from Q and K (cheap, M = 40).
- The AAR router form (`g = beta0 g_std + B(alpha * g_attn)`) is a forward change: the router logit gets a term that depends on attention. That changes the SERVED forward, so it is a new opt-in mode of the router module, not a backward-only change. Flag it as a design question for the user before any code.
- Files: `src/prefill/router_grad_aar.cu` (last-M attention rows and their adjoint), plus the module extension above.
- Test: FD check on the AAR parameters (A, G) with the same §7 design.

**Open items to settle before code:**
1. Stage C changes the served router form. Confirm with the user before it is built.
2. The prefill path returns only the last row's logits (INFERRED). A per-position head dump (opt-in) is needed for an FD on the prefill numerics, or use the decode scorer.
3. The 35B host's own VRAM numbers are not in the tree; the 456 MiB figure is for the 3060 + Qwen3.8 (2026-10-10). Measure on the 35B host before choosing N.
4. The down-projection type (Q5_K or Q6_K) decides which dequant the expert dX needs (§5).
5. AAR's initialisation, scale of A, G, and the window handling are NOT STATED in the evidence (H file line 9-10); a stage-C choice, not a stage-A/B one.
6. RoMA's manifold term may carry no gradient (I file lines 8-9, unverified). Do not copy its loss as the target.

---

## Sources read in this survey
- `docs/qdh-proposals/mixer_tap_notes.md` (§1-§3, not re-opened beyond the cited sections).
- `/mnt/nvme/strata-data/qdh/router/papers/H_recipes_aar_remoe.md`, `I_recipes_roma_tempmoe.md` (evidence files, summariser text; check the raw papers before reuse).
- `src/prefill/kernels.cu`, `src/prefill/prefill.cpp`, `src/kernels/cuda/native_router.cu`, `src/kernels/cuda/loop_adapter.cu`, `src/core/layer.cpp`, `include/strata/core/family_layout.hpp`, `tools/predictor/pred_online.py`, `tools/qdh/router_delta.py`, `include/strata/kernels/qsa_prompt_attn.hpp`, `src/kernels/cuda/qsa_select.cu`, `serve/engine_switches.py`, `src/program/generate.cpp` (ranges above).
- Pack files `/mnt/nvme/qwen4-pack/ud-q4_k_xl/{index.txt, native_experts.txt, experts.bin.src.json}`.
- `/root/.claude/jobs/743230e4/tmp/lan_server.log` (tail and grep only).
- GGUF metadata of the Qwen3.8 shard (`/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/...00001-of-00004.gguf`) was read once for the wrong model (48 layers, 2560) to confirm it is not the 40-layer host. Read via `systemd-run --scope -q -p MemoryMax=2G -p MemorySwapMax=0 /usr/bin/python3`.
