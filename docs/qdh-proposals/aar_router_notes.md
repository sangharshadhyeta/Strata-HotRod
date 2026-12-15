# Attention-aware router (AAR form): module, engine placement, decode-time input, review of f0a7cbee7

*15 Dec 2026, branch rt-attn. Offline work: tools/predictor/aar_router.py, tools/predictor/test_aar_router.py (18 tests, run under
/usr/bin/python3 with 2 threads: all pass). Nothing was built, no engine run, no GPU, no 8095.
Every engine claim is `file:line` (READ in this worktree at f0a7cbee7) or marked INFERRED / NOT CHECKED.*

Source of the form: the AAR report in /mnt/nvme/strata-data/qdh/router/papers/ (H_recipes_aar_remoe.md, F_cited_and_gaps.md, G item 1)
and the task's form. The PDF was not readable by the reading agents; the paper text is therefore secondary.

---

## 1. The module (tools/predictor/aar_router.py)

    g_std  = W_r h                     W_r: [E, d], a copy of the original router, trainable (train_router=False freezes it)
    phi(w) = w                         or [w || log(1 + |rfft(w)|)], M' = M + floor(M/2) + 1 (use_dft)
    g_attn = phi(w) A                  A: [M', E], zero at init
    alpha  = sigmoid(G [h || phi(w)])  G: Linear(d + M', E), per expert
    g      = (1 - alpha) g_std + alpha g_attn

The module is applied at attention layers only; the caller picks the layers. Paper-side layer sets differ (see §5).

### Initialisation: which part gives exact equality

Exact equality `g == W_r h` (bit for bit) needs alpha == 0 in float32. Measured (test_aar_router.py, output in the session log):
`sigmoid(-120)` is exactly 0.0 in fp32. With alpha == 0 the output is `1.0 * g_std + 0.0 * g_attn = g_std`; the test asserts
`torch.equal` for A drawn at random, so **the gate bias is what gives exact equality; A = 0 is not enough** (with A = 0 and alpha 0.5
the logits are 0.5 W_r h, asserted in `test_a_zero_alone_is_not_equality`).

That exact start has a cost: every gradient to A and G is proportional to alpha (dL/dA = alpha * ..., dL/dz = alpha(1 - alpha) * ...),
so at alpha == 0 both get exactly zero gradient. Asserted in `test_exact_init_gives_zero_gate_gradient`. The module cannot learn from
that start. Two options were kept:

* `GATE_BIAS_EXACT = -120`: bit-identical, not trainable from the start (use it only as a test, or after a warm-up that moves G).
* `GATE_BIAS_DEFAULT = -14` (default): alpha about 8.3e-7, A = 0. Logits differ from W_r h by a factor (1 - alpha): measured
  max |g - W_r h| = 1.43e-6 with max |W_r h| = 1.71 (test output). Gradients are small but nonzero (|A|_1 2.3e-6, |G.w|_1 1.4e-5,
  |G.b|_1 4.9e-7 at that init); Adam normalises their size.

Whichever is chosen, the **"identical to the original" test must compare raw scores with a stated tolerance** (L8 in DESIGN-router
§4b): the default init is near-identity, not identity.

### Parameter counts (E = 256, d = 2048, M = 20; attention at layers 3, 7, ..., 39 = 10 layers)

| | DFT (M' = 31) | no DFT (M' = 20) |
| --- | --- | --- |
| A (M' x E) | 7,936 | 5,120 |
| G weight (E x (d + M')) | 532,224 | 529,408 |
| G bias | 256 | 256 |
| **new per layer** | **540,416** | **534,784** |
| W_r copy per layer (existing router) | 524,288 | 524,288 |
| **new, 10 layers** | **5,404,160** | **5,347,840** |
| new + W_r copy, 10 layers | 10,647,040 | 10,595,840 |

The G matrix is as large as W_r: the gate is the dominant new parameter block. The paper's three layers (23, 27, 31, §5) cost
3 x 540,416 = 1,621,248 new parameters with DFT. A low-rank G would cut this; that is an open question (§6).

---

## 2. Where it sits in the engine

The router logits step (from router_commit_notes.md, read on branch rt-commit; not re-read in this session beyond its table):

* **Prefill:** router GEMM `bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, ...)` at src/prefill/prefill.cpp:4957 (the commit's
  notes, §1.2), LoRA add 4958, top-k `route(m.logits, ...)` 4959. The window's input would be a new T x M buffer next to `m.logits`.
* **Decode:** the router GEMV and top-k in `Verifier::record_window` (verify.cpp:5677-5729), the plain path D4 at verify.cpp:5701-5704,
  the fused path D2 at verify.cpp:5692-5695 (native_router.cu:417-428), the per-token path D6 at layer.cpp:363-390.

For an AAR layer the new term is an extra GEMV `G [h || phi(w)]` (532K MAC) and `phi(w) A` (M' x E) beside the existing W_r GEMV
(524K MAC), then the blend. The fused path D2 would need the blend inside the fused kernel or a separate pass; not decided.

The look-ahead/prediction GEMVs (verify.cpp:5660-5665, 5746) are not commits and would not change; but see §3, point 3.

---

## 3. What the engine must compute for the window at decode

The input at layer l for the current token t is the head-mean attention probability of t over positions t-M+1 .. t, in layer l's
own attention. That attention runs before layer l's router, so the input exists in time for the commit of layer l (no extra latency
for the commit; see point 3 for the prefetch consequence).

**What the engine has now:** the attention kernel is `qsa_decode_attn` (src/kernels/cuda/qsa_decode_attn.cu). It runs over the
**selected** cells only (top-k blocks, `qsa_selection_width` = `idx_top_k + idx_block - 1` = 2048 + 4 - 1 = 2051 cells,
include/strata/kernels/qsa.hpp:133-136). The probabilities are not materialised: the kernel accumulates the output directly. The
decode kernel's internals were **not read** in this session; whether it keeps a per-head running max and sum is **NOT CHECKED**.

**Exact route (cheap, needs a small kernel change):** for a token and an AAR layer, the window probabilities are
p_j = exp(s_j - m_h) / l_h for the M window cells j that are selected, with s_j = q_h . k_j / sqrt(D) per head h, and m_h, l_h the
softmax max and normaliser over the selected set. Cost: M x n_head dot products of length D (20 x 16 x 256 = 82K MAC for n_head = 16,
the value of n_head is INFERRED from the geometry and not checked) plus n_head values (m_h, l_h) written out by the attention kernel.
This is exact up to the attention's own float rounding. Window cells not in the selection get probability 0 (the convention of the
commit's recomputation, §4).

**Recomputed route (what the commit does, prefill only):** `attnw_kernel` recomputes the full softmax over the selected set for every
head: O(n_head x width x D) per query row, roughly one extra attention pass (src/prefill/kernels.cu:2983-3039). Used for measurement
only. At decode it would cost about 2051/20 = 100x the exact route per token and layer.

**Decode-time memory:** M floats per token per AAR layer (80 bytes at M = 20, f32); the G weights, bf16, about 1.06 MB per AAR layer read
per token (256 x 2079 x 2 bytes), i.e. about 10 MB per decoded token over 10 layers. This is an extra read on a bandwidth-bound GEMV, not
on the expert path.

---

## 4. Review of the recording commit f0a7cbee7 (STRATA_ROUTER_TRACE_ATTNW)

What it records: for every **QSA (attention) layer** of the prompt prefill, per chunk and per sampled token row, the head-mean (divided by
n_head, all query heads) attention probability over the last M positions, f32, including the token's own position, zero before position 0
and zero where a window position is not in the selection (src/prefill/kernels.cu:3027-3038; convention in kernels.hpp). GDN layers are not
recorded (the hook is in the QSA branch, src/prefill/prefill.cpp:4951-4968; `attnw_done` is reset per layer, prefill.cpp:4658).

Unset path: `attnw_window()` is 0 unless the env var is 1..512 AND the prompt trace is on (src/core/expert_source.cpp:7351-7360), and
carve/bytes_needed allocate only when it is > 0 (prefill.cpp:2213, 3076). The unset path is unchanged.

Record format (RTR2, marker 0xFFF9): `u32 request | u16 0xFFF9 | u16 layer | u16 n_tok | u16 M`, then per row `i32 pos | i32 tok | f32[M]`
(src/core/expert_source.cpp:7363-7380; reader tools/predictor/trace_reader.py `_attnw_at`). trace_reader.py skips an orphan ATTNW
record by size (`elif layer == MARK_ATTNW and rtr2`) and attaches it to its prefill record only when it follows with the same rows.
**Not all readers do:** tools/qdh/align.py has its own RTR2 loop (align.py:55-82). It handles only request, prefill and tokens records;
any other marker falls into its `else` branch, which reads `n_tok = buf[off+6]` and `k = buf[off+7]` as a decode record. For an ATTNW
record `buf[off+6]` is the low byte of the layer field, so align.py would mis-size and mis-parse a file that has ATTNW records (the same
happens to MIXPART and GRAD records, which is pre-existing). See finding 10.

**Findings**

1. **The kernel has never been built or run.** attnw_tap_notes.md says so in its header ("Nothing was built or run: no CUDA headers or
   GPU on this machine"). `attn_window_record` and `attnw_kernel` are unvalidated; `tools/predictor/attnw_reference.py` is the host
   reference for them, and its test was not run in this session. This is the main risk of the commit.
2. **Cell = position assumption.** The kernel matches window positions `pos - M + 1 + m` against the selected **cell** ids
   (kernels.cu:3027, 3034). That holds only where the cell index equals the position. The recording path refuses only on checkpoint alias
   and on format/shape (prefill.cpp:4952-4956); it does not check `kv_mode`. The ring mode (`kv_mode == 2`, layer.hpp:237-239) is the
   MTP drafter's window, not the main prefill, so the main path is probably safe; **NOT CHECKED** for the streamed mode (`kv_mode == 1`).
   Add an explicit refusal for any kv_mode other than the identity.
3. **Ascending ids are assumed** (binary search, kernels.cu:3022-3034). The topk parity test checks ascending order (cited in
   src/kernels/qsa_topk_parity.cpp:20, comment only; the kernel itself was not read). A non-ascending selection would give silent zeros.
4. **GQA head map** `kvh = h / G` (kernels.cu:3002, G = n_head / n_head_kv). NOT CHECKED against the attention kernel's own mapping
   (qsa_prompt_attn.cu, not read). If the attention maps differently, the recorded probabilities are for the wrong K heads.
5. **Silent truncation:** `if (width > cap) width = cap` (kernels.cu:2994). `width` is at most `cap` by construction
   (`cap` = selection width), so this should not fire; a refusal would be safer than a clamp.
6. **Cost (measurement only):** one 128-thread block per query row, full recomputed softmax per head (§3). Plus the host copy: one
   cudaMemcpy per sampled row per array per layer with a stream sync (prefill.cpp:5049-5050). That slows a traced prefill; it does not
   affect the untraced path.
7. **Reader:** with `want_x=False`, `_attnw_at` returns no window array and `iter_records` sets no `attnw` key, so a light scan that wants
   only the windows must still load every router input. A `want_x`-independent return would fix this.
8. **Record order is safe:** the writer order is prefill (prefill.cpp:5052), mixpart (5053), attnw (5054); the gradl record is written
   much later (prefill.cpp:6585), so no gradl sits between the prefill and attnw records, and the reader's gradl attach still follows the
   attnw record (trace_reader.py, the `at` block).
9. **Doc gap:** the design doc named by the task as "DESIGN-router.md section 10" does not exist in this worktree (the file has sections
   1-9, ending at "9. Order of work"). The nearest is §9 "Order of work" and §4b (lessons, read in qdh-ctl).
10. **A second reader is broken for this record.** tools/qdh/align.py:55-82 has no branch for marker 0xFFF9 (nor for 0xFFFC or 0xFFFB);
    they fall into the decode-record `else` branch and are mis-sized. Any consumer of align.py on a trace recorded with
    STRATA_ROUTER_TRACE_ATTNW (or MIXPART/GRAD) reads wrong offsets. Fix: skip by marker size, as trace_reader.py does, or use
    trace_reader.iter_records. Not fixed here (outside the assigned files).

---

## 5. Discrepancies between the task's AAR form and the paper notes

* **Combination.** The task's form is `(1 - alpha) g_std + alpha g_attn` with alpha in R^E. The paper notes (H_recipes_aar_remoe.md) say
  `g = beta0 . g_std + B(alpha . g_attn)`, with `B = 1/2 [I_E || I_E]` fixed, `beta0 = 1 - B alpha`, and alpha in R^{2E}. The two agree
  when B and beta0 are as noted, but the notes' alpha dimension is 2E, not E. The module implements the task's form. Check the paper's
  equation before any claim that it is the paper's form.
* **Layers.** The task says attention at layers 3, 7, ..., 39. The paper's Qwen3.6-MoE (40 layers) run used full-attention layers
  {23, 27, 31} (F_cited item 7: the every-fourth layout is not stated in the paper). The counts in §1 cover both.
* **Window.** The task says M = 20 is best, 40 close. The H notes: full AAR (with DFT) at M = 40; time-only (AAR^T, no DFT) at M = 20. The
  window table (AAR^T, all layers, GSM8K) is M = 10: 51.99, 20: 54.10, 128: 53.74, 512: 52.96. Both are in the module (use_dft).
* **Attention normalisation.** The paper's attention is dense over all past tokens (per the report). The engine's attention is over the
  selected blocks (top-k, §3). The window values differ wherever the window cell is not selected (recorded as 0). Measure how much
  attention mass the selection keeps before trusting the recorded windows as "the attention weights".
* **Gate init.** Not stated in the paper (H_recipes: "Initialisation of W_r, A_l, G_l: NOT stated"). The exact-vs-trainable trade-off in §1 is ours.
* **Training.** AdamW lr 1e-4, linear schedule, warmup 0.03, batch 1024, seq 512 (H notes); the frozen model is backpropagated through; the
  router W_r and the gate are trained. Other hyperparameters NOT stated.

---

## 6. Open questions

1. **Which layers.** The paper's mid/late set (23, 27, 31 of 40) against the task's every-fourth set (10 layers). Measure on the host.
2. **Include the current position?** The commit's window contains position t (its own weight). The paper's window is "previous tokens"
   per the reports. Whether the self weight carries the signal or noise is unmeasured.
3. **Prefetch consequence.** The window of layer l exists only after layer l's attention, which is also when the commit is made. The
   look-ahead (LAL1, which predicts layer l from layer l-1, DESIGN-router L2) cannot use the window of layer l. A proxy (layer l-1's window)
   is a candidate; not tested.
4. **Exact vs recomputed at decode.** The exact route in §3 needs the attention kernel to emit (m_h, l_h). Whether it already holds them
   is NOT CHECKED (qsa_decode_attn.cu not read). Decide that before writing a decode kernel.
5. **G rank.** G is as large as W_r. A low-rank G (rank r on the d part) would cut the new parameters; no paper number for it.
6. **Training path.** Training needs backprop through the frozen MoE at chosen layers, on recorded windows (offline) or live. Our
   recordings (RTR2) carry the window only for prompt tokens; decode-time windows are not recorded.
7. **Quality and length.** L17 (DESIGN-router §4b): the paper's gains were checked with length and rambling as well as accuracy. Any
   host test should report both.
8. **Kernel validation.** Build `attn_window_record` against `attnw_reference.py` on a GPU before any other use of the recording (finding 1).

---

## 7. Not verified

* The PDF of the AAR paper was not read (HTML v1 only, via the reports). The equations in §5 are from the reports.
* No engine build, no CUDA run, no comparison of the attnw kernel with the reference. The commit's kernel is unvalidated.
* The GQA mapping, the decode attention internals, and the kv_mode behaviour of the recording (§4, findings 2-4) were not read.
* No real trace file was used (the reader was tested on a synthetic RTR2 file that follows the commit's documented format).
