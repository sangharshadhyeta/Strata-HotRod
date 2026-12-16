# Expert training (Qwen4-35B-A3B, new experts): notes and results

Status: work in progress on branch expert-train. Sections are added as each part is measured.

## 1. Teacher-signal loss (copied from DistillKit)

`tools/expert_train/kd_loss.py` holds the sparse (top-k teacher) KL and the missing-probability handling copied from
DistillKit (Apache-2.0, commit 59573b8; the licence text is in `tools/expert_train/LICENSE-DistillKit.txt`, the header
of kd_loss.py lists the source files and what was changed: plain torch inputs, no transformers/TeacherSignal wrappers,
no JSD/TVD/hidden-state losses). `tools/expert_train/test_kd_loss.py` checks it against a dense KL computed separately in
numpy float64 (8 tests, all pass): full-support teacher, partial support with ZERO (teacher renormalised over its top-k,
student over the full vocabulary, as DistillKit does), SYMMETRIC_UNIFORM (k+1-outcome KL with a tail), temperature 2, mask,
chunking, the CE + KL combination with padded teacher slots, and the gradient reaching the student logits.

Trainer loss = next-token cross entropy on the verified target tokens (always), plus `kl_weight` times the sparse KL to
the teacher's top-k log-probabilities when the training file has them.

### 1.1 Training file format (`kdtrain-v1`, one .npz per text)

| key | shape, dtype | meaning |
| --- | --- | --- |
| `tokens` | [n] int32 | the verified target token of each position (the token that follows it in the text) |
| `loss_mask` | [n] uint8 | 1 where the position is scored; 0 for the last row (no next token) and any unverified position |
| `teacher_ids` | [n, K] int32, optional | the teacher's top-K token ids at each position; -1 marks a padding slot |
| `teacher_logprobs` | [n, K] float32, optional | the teacher's natural-log probabilities for those ids, at teacher temperature 1 |

The KL term is used only when both teacher keys are present; `kl_weight` = 0 gives pure cross entropy. The input
hidden states come from the recordings (see the trainer), not from this file.

### 1.2 Can HotRod's server return top-k log-probabilities today? No, not over the API

- `serve/server.py` has no `logprobs` or `top_logprobs` request or response field (grep of serve/ finds none; the chat
  endpoints are listed at serve/server.py:6). Responses carry text and tool calls only.
- The engine can write top-k teacher-forced log-probabilities, but only to a file: with `STRATA_LOGPOS=<path>` and
  `STRATA_LOGPOS_TOPK=K`, each read token gets a TSV row with the K most likely `id:logprob` pairs
  (src/core/verify.cpp:8382-8390; the writer is called from src/program/generate.cpp:16904-16916). This is an engine
  environment switch, not an API.
- So a Qwen3.8 teacher on HotRod needs either that dump (run teacher-forced over the training texts, offline) or a
  server change to return top-k logprobs. Neither is built here.

## 2. Step 1 of plan 0.4: new experts at layer 39 (status: built, not yet measured)

### 2.1 What is built (tools/expert_train/)

- `extract.py`: the last-layer rows of the 15 Dec recording (`router/grad1/grad.rtr2`), read with
  `tools/router_grad/stage_a.iter_chunks` (the same GRADL/GRADF reader). Five source texts (segments code, docs,
  english, multilingual, agent), each present at four prefix lengths; only the 1000-token request is kept (999 rows).
  Output `/mnt/nvme/strata-data/qdh/expert-train/texts/text_<seg>.npz` (196 MB).
- Head check (measured): `stage_a.GgufHead` + `head_forward` + `lse_target` on the `code` text give a summed CE of
  669.9537 against the engine's recorded 669.9523 (relative 2e-6). The last-layer path is therefore reproduced.
- `newexp.py`: the new experts (host-shaped SwiGLU, float32, initialised from the most-used host experts of the training
  texts), linear gates `a_j(x) = x.u_j + c_j` with u, c starting at zero (zero output at init), the additive write
  `R' = R + 2 sigmoid(inj/HC) * sum_j a_j f_j`, the head through stage_a, the head backward of stage_a, and torch autograd
  for the expert parameters. Control arm: a dense N x N linear residual (4.2 M parameters, zero start).
  `HeadF16` caches output.weight as float16 (`head_f16.bin`, 1.0 GB, built by `newexp.py cachehead`) because the Q6_K
  dequantisation costs about 5 s per pass.
- Export: `newexp.py` writes `newexp-v1` (meta.json with format, layers [39], n_new, model_fingerprint (sha256 of file
  name, size, first MiB and the layer-39 router bytes), gate_bias; layer_39.npz with `ffn_gate_exps.weight`,
  `ffn_up_exps.weight`, `ffn_down_exps.weight` as [n_new, rows, cols] float32, plus the extra array `gate_vec`).
- `test_newexp.py`: zero gate is exactly the host; finite-difference check of the gradients in float64 (six coordinates
  across U, c, Wg, Wu, Wd); export format. Not yet run: the run was stopped when the engine test started (section 2.3).

### 2.2 Held-out design and numbers available

- Split by text: leave-one-text-out over the five segments, never by prefix. Hyper-parameters (learning rates, step
  count) are chosen on one validation text (english) with the other training texts; the test text is never used for
  choices.
- Training rows: 998 scored targets per text (999 rows, the last has no next token), so 3,992 per fold and 4,990 in
  total. Each step draws a minibatch of 256 rows from the training texts.
- Measured on this CPU (6 threads, before the float16 cache): one full 999-row vocabulary pass 5.5 s; the two-pass
  cross entropy with gradient 10 s. With the float16 cache and 256-row minibatches the step time is not yet measured.

### 2.3 Not done yet (blocked)

- No training run, no finite-difference run, no held-out numbers, no timing of a training step: the coordinator
  asked that nothing above 800 MB or 2 cores run while the engine test runs. The FD test was started once and stopped
  (its process used about 870 MB and 6 threads).
- Loop arms B and C (second pass of layer 39, and the pass-2 control) are not runnable from the recordings as they stand.
  The engine's looped core re-runs the whole layer range on the previous pass output, with an entry/mixer glue between
  passes (src/kernels/cuda/loop_adapter.cu, the glue kernels at lines 627-645 and the pass planner at ~1880-2040). A
  second pass of layer 39 therefore needs layer 39's attention and MoE forward on pass-1 output, and the recordings hold
  only pass-1 inputs and outputs. A faithful arm needs a CPU forward of that layer (attention with its KV recomputed
  from the pass-2 input, the router and the host experts). A simplified arm (MoE only, attention output of pass 1 held
  fixed) would not be the engine's computation and would be labelled as such if built.

### 2.4 What a backward pass through layers 0-38 would need (answer, with file evidence)

Only one backward pass exists in the tree: the last layer's head backward (`tools/router_grad/stage_a.py`,
`head_backward` and `grad_chunk`, checked against autograd and finite differences in its own tests). Nothing exists for
the layer operations below. Estimates are arithmetic from the model shape, not measurements.

| layer op | exists in code (forward) | backward in tree | what a backward needs |
| --- | --- | --- | --- |
| MoE (routed top-8 + shared expert) | forward: `tools/router_grad/jump_real.py` `Experts.out` (silu gate, numpy); engine kernels | no (new experts' gradient is in newexp.py, layer 39 only) | per-expert intermediate caches (top-8 of 256 experts, width F per token) and dequantised expert weights for each layer |
| attention, sliding-window (SWA) | engine kernels (not in tools/); `src/kernels` | no | attention probabilities or recompute, K/V of every earlier position per layer |
| gated delta net (GDN) | engine kernels (`gdn_alloc`, `gdn_ab_epilogue_kernel` in loop_adapter.cu:752) | no | the recurrent state at each step (sequential backward through time) |
| hyper-connections (HC read/write) | `stage_a.py` head and write (`gr_write`, `head_forward`) for the last layer; engine `gr_*` kernels | only the head and write at layer 39 | the HC read/write adjoints per layer (written out in stage_a for one layer) |

Memory (estimate): per token and layer, the saved residual is HC x n_embd = 4 x 2048 float32 = 32 KB, and the MoE
intermediates are about top-8 x F x 4 bytes. For 1,000 tokens and 40 layers, the residual alone is about 1.3 GB, and
the MoE intermediates a few GB more. On a 12 GB card this fits only with checkpointing (recompute the forward of each
layer from its input, which is 40 layers of forward per backward). The layer weights themselves (about 20 GB of
quantised model) must be streamed from NVMe for each pass, because they do not fit beside the activations. On CPU
(31 GB RAM, shared with the engine now), the activations fit at this length but the dequantised weights and the
recomputed forward make each pass far slower; no timing is available. Conclusion: a backward through layers 0-38 is not
needed for step 1 and is not built.

### 2.5 Training-file format for the teacher signal

See section 1.1 (kdtrain-v1). The teacher (Qwen3.8 on HotRod) cannot provide top-k logprobs through the API today
(section 1.2); the step-1 texts have no teacher signal, and step 1 uses the verified targets only.
