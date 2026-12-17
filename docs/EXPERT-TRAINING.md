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

## 3. Teacher-signal data for the expert trainer (DistillKit style; written, NOT run)

Direction (owner): follow DistillKit. No maths or verified-answer requirement. Data: a broad general prompt mix from public
local material. Teacher: Qwen3.8 on HotRod, top-64 probabilities at each token of the teacher's own answers. Student: the
35B reads the same prompt+answer tokens and its layer 39 is kept.

### 3.1 Files (tools/expert_train/kd/)

| file | what it is |
| --- | --- |
| `build_prompts.py`, `prompts_v1.jsonl`, `prompts_v1.manifest.json` | the prompt set: 300 prompts from public local text only (sources below), 60 held out (index % 5 == 0, about 20 % of every source), 240 train. Each prompt records its source and file. |
| `kd_data.py` | the driver and converter: `tokcheck`, `answers`, `dump`, `plan`, `record`, `extract`, `convert` (usage in the docstring). Engine start and stdin protocol reuse `tools/quant_quality.py`. |
| `capture_teacher.sh` | teacher capture: lock 8095.lock, stop 8095, tokenizer check, teacher answers (64 new tokens), dump, convert, restart 8095 (gate_check2.sh pattern). |
| `record_student.sh` | student recording in batches of 12 prompts: record a raw trace, extract layer 39, delete the raw trace; lock and restore as above; the config copy drops the learned-profile save. |

### 3.2 The prompt set and its sources (shares by prompt count, measured on prompts_v1.jsonl)

| source | share | what | licence |
| --- | --- | --- | --- |
| repo | 33 % | this repo's docs/*.md paragraphs and tools/*.py functions | this project |
| sysdoc | 33 % | README, *.md, *.rst, *.txt of installed system packages (/usr/share/doc; copyright, licence, changelog, news files skipped) | the packages' own licences (open source) |
| pydoc | 17 % | README text of installed Python packages (dist-info METADATA) | each package's licence |
| stdlib | 17 % | Python standard-library functions (6 to 30 lines), code category | PSF licence |

Categories: code 25 %, document 19 %, writing 19 %, reasoning 19 %, chat 18 % (prose cycles through the four). Passages
are 200 to 380 characters. The builder skips anything with a secret-like string only by manual review: one flagged match
was a benign README sentence about password resets. No user files, home folders or ThinkVest data are read.

### 3.3 Tokenizers (checked)

- Metadata of the teacher's GGUF (Qwen3.8 UD-Q4_K_XL shard 1) and the student's (Qwen4 UD-Q4_K_XL shard 1): the 248,320
  token strings are identical (same hash), merges identical (247,587), eos 248046 in both, pad identical. The pre-tokenizer
  name differs (`qwen35` vs `qwen4`); `tools/strata_tokenizer.py` uses the `qwen35` pattern for both (default), and
  `tools/test_setup_visionhash.py` maps `qwen4` to `qwen35`. Six control tags differ only in token_type (ids 248058,
  248059, 248066-248069: `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`, `<think>`, `</think>`:
  type 3 in the teacher, 4 in the student).
- Ids on the 300 real prompts (chat wrapper included), with the repo's own tokenizer module: 0 differences.

### 3.4 Teacher dump: where it is written (read, not run)

- `STRATA_LOGPOS` / `STRATA_LOGPOS_TOPK` are written in the prompt-read loop, `src/program/generate.cpp:16904-16916`, one row
  per read position (`Verifier::window_logprobs`, `src/core/verify.cpp:8332`; top-K at 8382-8390). Row t gives the
  log-probability of token t+1 and the top-K at position t.
- It is written when given tokens are read (`GEN 1 <ids>`), not when tokens are sampled. So the answers are generated
  first (no dump), then the prompt+answer ids are read again with the dump on.
- `tools/quant_quality.py` uses the same switches with `--short-read`. The dump here uses the prompt path. Reading alone
  does not show that this loop runs for every prompt length: `kd_data.py dump` checks the row count per prompt and stops
  on a shortfall.
- Stdin protocol: `GEN <max_new> <ids>` streams `T <id>` lines, then `DONE <generated> <prompt_tokens> <prompt_ms>
  <decode_ms> <stop|length|cancel|nonfinite> ...` (`src/program/generate.cpp:9405-9425`).

### 3.5 The converter: RUN.tsv -> kdtrain-v1 (tested on a synthetic dump)

`kd_data.py convert` writes one npz per prompt: `tokens` (the verified next token of each position), `loss_mask` (1 on
answer positions only), `teacher_ids` and `teacher_logprobs` [n, 64] (natural log, temperature 1; padding id -1), and a
manifest. It checks that the first and last targets equal the answer ids and that positions are consecutive. On a
synthetic dump in /tmp the rows, targets and mask came out as intended. Format: section 1.1.

### 3.6 The student side: recording only layer 39, within 3 GB

- Why the trace is large: the prefill recorder writes an x record for every layer, not only the last one
  (`src/core/expert_source.cpp:7173-7180`, `src/prefill/prefill.cpp:5055`: `router_trace_prefill(l, ...)` per layer; there is
  no layer filter). The GRAD records for the last layer add about 110 KB per row (y 65 KB, R 32 KB, sh 8 KB, logits 1 KB).
  Measured on grad1: 3,452,144,084 bytes for 13,560 rows = 254 KB per row.
- Adding a layer filter to the engine would need a build, which this plan does not do. Instead: the raw trace is recorded
  per batch of 12 prompts, extracted at layer 39 only, and the raw batch is deleted after every prompt of the batch is
  extracted and checked. The extract reads the same GRADL/GRADF records as the 15 Dec path (`stage_a.iter_chunks`), keeps
  X, R, inj, tok, ids, pos (about 40 KB per row), and checks the row count (= prompt + answer tokens - 1) and that every row
  has its router input x.
- Check: extracting the grad1 recording with this code gives rows bit-identical to the earlier `text_code` and
  `text_multilingual` extractions (R and X equal). The grad1 trace was only read.
- Prompt token counts (measured with the teacher tokenizer): 300 prompts, 34,502 prompt tokens in total (mean 115, min 56,
  max 340). With answers capped at 64 new tokens: at most 53,700 rows in total.

### 3.7 Disk and time (estimates, with their basis)

| item | size | basis |
| --- | --- | --- |
| prompt set | 160 KB | measured |
| teacher answers | < 1 MB | 300 x at most 64 tokens |
| teacher dump RUN.tsv | about 60 MB | 64 `id:logp` fields, about 1.1 KB per row, at most 53,700 rows |
| kept student rows (all 300 prompts) | at most 2.15 GB (about 1.9 GB expected) | 53,700 rows x 40.1 KB at the cap; actual answers are often shorter |
| one raw batch at peak | at most 0.55 GB | 12 prompts x (about 115 + 64 tokens) x 254 KB |
| kdtrain-v1 npz | about 35 MB | 64 x (int32 + float32) per row |
| worst-case peak of new files | about 2.8 GB | under the 3 GB cap; head_f16.bin (1.0 GB) and texts (196 MB) are not counted |

Time (estimates, not measured): the teacher config records `engine_ready_s: 3600`, which may be a wait limit, not a
measured start (unknown). Teacher answers: 300 prompts x at most 64 tokens = up to 19,200 tokens at 10-25 tok/s = 13-32
min. Teacher dump: 53,700 positions on the prompt path: a few minutes. Student: 25 engine starts (one per batch of 12),
about 1-3 min each to start, plus about 1-2 min of reading per batch: roughly 45-100 min. Convert: seconds. Whole capture:
about 1.5-2.5 h, dominated by the engine starts.

### 3.8 Not verified and not run (stated)

- Nothing in the capture or recording was run: no engine, no 8095 stop, no trace. The scripts need the owner's go-ahead.
- The stop token is appended by the driver when the engine reports `stop` (the engine does not emit it). Check in a smoke
  run. Answers truncated at 64 tokens end without a stop token (`stop` = `length`), and that is recorded per prompt.
- The teacher binary (`/home/Projects/hotrod/Strata-edge0/build-cuda/strata`, from the teacher config) was not checked.
- Not written yet: the KD term in the trainer and the held-out evaluation with teacher targets.
- Pydoc sources are written to /tmp during the prompt build (the package text only); the builder recreates them.

## 4. Matching the 35B student to the QFN teacher (direct-write memory; script written, NOT run)

Status: `tools/expert_train/match.py` (selftest only). The experiment has no numbers yet: there are no paired last-layer teacher states.

### 4.1 What the recordings hold (checked by reading the code and the files)

- Student (35B, n_embd 2048, 40 layers): `router/grad1/grad.rtr2` (GRADL/GRADF records, marker 0xFFFB/0xFFFA). The GRADF record is the
  residual R after the last layer (src/core/expert_source.cpp:7145-7146), before the engine's final HC read. The texts npz
  (`expert-train/texts/text_*.npz`, key `R` [999, 4, 2048]) are that residual. Head input = `stage_a.head_forward` (the HC read with
  output_hc_norm, output_hc_down/up, then output.weight).
- Teacher (QFN, n_embd 2560, 48 layers): `router/grad1/qfn_grad1.rtr2` was recorded with PREFILL and MIXPART only, not GRAD
  (`qfn_grad1_cfg.json`, env: no STRATA_ROUTER_TRACE_GRAD). The RTR2 reader (`tools/qdh/align.py read_rtr2`) reads it with 48 layers and
  no GRADL/GRADF records; the 35B file raises on marker 0xFFFB. The QFN prefill layer records are the MoE INPUT of each layer, not
  the state after the last layer.
- `tools/qdh/align.py` fitted maps from MoE inputs (prefill records) of 40 x 48 layer pairs. Those are not last-layer states.
- Result: no paired last-layer states exist. The teacher side needs a recording (below).

### 4.2 What the teacher recording needs (estimate, not run)

- QFN engine with STRATA_ROUTER_TRACE, STRATA_ROUTER_TRACE_PREFILL=1, STRATA_ROUTER_TRACE_PREFILL_EVERY=1 and STRATA_ROUTER_TRACE_GRAD=1
  on the same five token sequences as the student texts (the two tokenizers have identical ids, section 3.3).
- Raw size: about 254 KB per row (measured on the 35B, section 3.6), so about 1.3 GB for 5 x 999 rows. Keep one text at a time and
  delete the raw trace after extraction (the section-3.6 pattern). The kept QFN R rows are about 41 KB per row (4 x 2560 x f32), about 200 MB.
- Time: model load plus five 1000-token teacher-forced prefills; estimate 15-30 min on the 12 GB card (not measured).
- The GPU is needed. The engine test currently holds it.

### 4.3 Running match.py on the GPU (command; needs CUDA torch plus `gguf`)

    /home/Projects/hotrod/torch-cuda-venv/bin/python tools/expert_train/match.py run \
      --student-texts /mnt/nvme/strata-data/qdh/expert-train/texts \
      --teacher-texts <DIR of QFN text_<seg>.npz: R [n,HC,2560], tok> \
      --student-head /mnt/nvme/strata-data/qdh/expert-train/head_f16.bin \
      --teacher-head <QFN output.weight f16 cache, newexp.py cachehead on the QFN GGUF> \
      --student-gguf /home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
      --teacher-gguf /mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00004.gguf \
      --device cuda --chunk 1024 --out <DIR>

- The torch-cuda-venv has CUDA torch (2.8.0+cu128) and numpy, but NOT `gguf`; the system python3 has `gguf` with CPU-only torch.
  The GPU run needs `gguf` installed in that venv (one pure-python package; not installed here, no installs were allowed).
- VRAM (arithmetic): both f16 vocabularies resident, 1.02 GB (student) + 1.27 GB (teacher), plus about 0.1 GB of blocks and
  logits (8192-token blocks, 1024 rows) and the CUDA context. Peak about 3 GB on a 12 GB card.
- Time (arithmetic, not measured): one metrics pass costs about 4.6 TFLOP (2 vocabulary passes x 999 rows x 248,320 x 4,608 x 2).
  About 160 such evaluations per fold, 5 folds: roughly 10-20 min on a 12 GB card at 8-12 TFLOPS f32. On this CPU (about 0.05-0.1 TFLOPS)
  the same run is 10+ hours, which is why the run is GPU-only.

### 4.4 Arms and controls (as written in match.py)

- Leave-one-text-out over the 5 texts; the validation text is the next text; the write set is the other 3 (about 3000 rows).
- Oracle: R + eta * d_R per token; eta on the write set.
- Direct-write memory: keys = unit(mq) of the write rows, values = d_R (flattened HC x N). Read: cosine top-k over the keys,
  softmax(sim / tau) over the top-k, weighted sum of values; R' = R + eta * value. (k, tau, eta) on the validation text by KL to the teacher.
- Fractions of the write rows: 1/4, 1/2, all (random, seeded).
- Controls: shuffled values (permuted over the write rows), constant mean value; both with their own eta on the validation text.
- Reference only: ridge from mq to d_R (lambda and eta on validation).
- New-expert form of the memory: not built. Writing gate, up and down directly needs a definition of the expert shape and gate that
  this memory does not have; it is not a claim of anything.
- Plain student and plain teacher (CE on the true next token; KL to the teacher) are reported first.

### 4.5 Checks run

- `python tools/expert_train/match.py --selftest` (CPU, 2 threads): the pulled-back gradient against central finite differences in
  float64 on 5 coordinates, max relative error 8.9e-7 (passes at 1e-5); the memory read and ridge reference run with correct shapes.

### 4.6 QFN's readout (checked 17 Dec)

- QFN's GGUF is four shards. Shard 1 holds no tensors. output.weight [2560, 248320] Q8_0, output_hc_norm [10240] F32,
  output_hc_down [10240, 320] Q8_0, output_hc_up [320, 10240] Q8_0 are in shard 2 (with blk.0). The teacher GGUF argument is shard 2.
  The first extract failed only because GgufHead was given shard 1 ("tensor output_hc_norm.weight is missing").
- The engine's readout after the last layer is the same code for both models: lm_head_mix (src/core/layer.cpp:1505-1523, the HC
  read gr_read over output_hc_norm / output_hc_down / output_hc_up with n_embd and hc from the model), then output.weight through
  quantize_q8_K and gemv (layer.cpp:1530-1541). No output norm and no per-layer embedding step sits in that path for QFN.
  The verify path reads the same tensors (src/core/verify.cpp:6587-6652).
- The recorded GRADF residual is taken after the last layer's write and before the read (src/prefill/prefill.cpp:6755-6762),
  so it is the read's input for QFN as for the 35B.
- Sanity check (CPU, qfn_lastlayer.py check, text code, 998 rows, the engine's HC read as in stage_a.head_forward):
  CE 0.707 nats per token and top-1 0.836 on the true next tokens. Simpler readouts are far worse: stream 0 only CE 8.70,
  mean of streams CE 8.33 (uniform is ln 248320 = 12.42). The 35B's engine loss on the same text is 0.671 nats per token
  (texts npz rec_loss / 998). Result json: qfn_lastlayer/raw/head_check_code.json.
- Not an engine-exact check: the GEN 1 pick of the recording is not saved (record step discards it), and no vocabulary-level
  engine output for these rows exists on disk. An exact agreement number needs one engine run with STRATA_LOGPOS (not done).

## 5. Known failure (17 Dec 2026, found when merging into living-model)

`tools/expert_train/test_newexp.py::test_finite_difference_gradients` FAILS: worst relative error between the analytic and the finite-difference
gradient is 1.2e-3 (the test requires 1e-4). The same failure occurs on branch expert-train alone, so it is not a merge effect. The test had
been written but never run before this. Until it is understood (a real gradient fault, or finite-difference noise on a few small
coordinates), `newexp.py` training results are not to be trusted. The matching test (`match.py`, section 4) does not use `newexp.py`'s trainer.
