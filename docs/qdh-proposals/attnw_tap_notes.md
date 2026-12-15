# Attention window tap: STRATA_ROUTER_TRACE_ATTNW=M

*Measurement only. Written 15 Dec 2026 on branch rt-attn. Nothing was built or run: no CUDA headers or GPU on this machine. Every claim is
`file:line` (READ) or marked INFERRED.*

Purpose: record, for each prompt token, the attention weights of the current token over its last M positions (the form published as
Attention-Aware Routing, arXiv 2609.20974), so that it can be compared offline with our router input. The switch changes nothing in the
engine's output: it only computes and writes the numbers.

## 1. The switch and the record

- `STRATA_ROUTER_TRACE_ATTNW=M`, M in 1..512 (`router_trace_attnw_window`, src/core/expert_source.cpp, after `router_trace_mixpart`).
  Unset, 0, out of range, or without `STRATA_ROUTER_TRACE` + `STRATA_ROUTER_TRACE_PREFILL=1`: 0, and nothing is allocated, computed or written.
  `M = 1` is an ordinary window (the token's own probability, which is 1 when it is the only selected cell).
- Record (marker 0xFFF9), written right after the layer's prefill record (and its MIXPART record, when there is one), for the same request,
  layer and sampled rows as the prefill record:
  `u32 request | u16 0xFFF9 | u16 layer | u16 n_tok | u16 M`, then per token `i32 pos | i32 token id | f32[M]`.
  The f32 values are the head-mean probabilities over positions `pos - M + 1 .. pos`, oldest first. Record size: `12 + n_tok * (8 + 4M)`.
- The header keeps the 12 bytes of the other prefill-style records; the last two bytes (`u8 k | u8 0` in MIXPART) carry M as a u16.
- `tools/predictor/trace_reader.py`: `iter_records` attaches the record to its prefill record as `attnw` (float32 [n_tok, M]) when it
  directly follows it with the same request, layer, token count, positions and tokens (after the MIXPART record, if any). An ATTNW record that
  does not follow its prefill record is skipped by its size. A cut record ends the iteration, as the others do. Files written without the switch
  do not contain the record.
- `serve/engine_switches.py`: a `number` row (default 0, whole numbers from 0; the 1..512 range is in the help text).

## 2. Which layers, which rows

- Only the attention (QSA) layers: the recording sits inside the `} else if (half == 0) {` QSA branch (prefill.cpp:4691), which runs when
  `core::is_qsa_layer(g, l)` is true (the GDN test is prefill.cpp:4659). Never by index.
- Rows: the chunk's T rows are all computed (one kernel launch per layer and chunk); the trace copies the sampled rows only, the same rows as
  the prefill record (`(p0 + t) % STRATA_ROUTER_TRACE_PREFILL_EVERY == 0`, prefill.cpp:5036-5050).
- The flag `m.attnw_done` is cleared at the start of every half 0 (prefill.cpp:4658) and set by the QSA branch once its window is recorded,
  so a GDN layer's MoE half can never write a stale record.

## 3. Where Q, K and the keys come from (the attention path, READ)

Layer-level order inside the QSA branch of one chunk (prefill.cpp):
1. Q: `native_proj(attn_q)` into `m.Qf` (~4700); the query split, RMS norm and RoPE into `m.q` (`rms_rope_rows` ~4799, or `split_q` + `rms_rows` +
   `rope` ~4802-4804). With `st.kv_rot`, `m.q` is also rotated by `fwht256` (~4806). `m.q` is T x (n_head x head_dim) fp32 (row stride QW =
   n_head * head_dim, `d.QW` at prefill.cpp:164).
2. K and V: `native_proj(attn_k)` / `(attn_v)` into `m.Kc` / `m.Vc` (~4705-4710), K normed and rotated (`rms_rope_rows` ~4714), then appended to the
   pools for this chunk's positions (`kv_append`, `kv_append_q4`, ~4757-4771). The append runs before the attention, so the pools hold the
   chunk's own K and V and every earlier chunk's (paged, page_table).
3. The pools: `core::qsa_attn_pools(st)` (src/core/layer.cpp:1146: fp16 `k_pool`; int8 `k_q` + `k_scale`; q4_0 `k_q4`; K8V4 hybrid as int8 K
   with q4_0 V) or `pools_of(m.stage, ...)` for KV streaming (prefill.cpp:1725).
4. Selection: the indexer appends its keys (`native_qsa_indexer_append_batch`, ~4823), scores the pooled blocks (`qsa_block_scores_tc`, ~4844),
   and `qsa_block_topk` writes `m.sel_ids` (T x `m.cap`, ascending cell ids = logical positions) and the step record `m.steps_dev`
   (pos, n_kv, n_bid, width per row; `kStepPos` .. `kStepWidth`, include/strata/kernels/qsa.hpp). `m.cap` = `qsa_selection_width(kTopkMaxCells)`
   (prefill.cpp:2209), so every row's width fits. The selection is per query, by blocks: the cells of the highest-scoring blocks, ties to the
   lowest index, emitted ascending (include/strata/kernels/qsa_select.hpp:1-20, READ). The incomplete tail block scores +1e9 when it has cells
   (same header), so the current partial block is always selected (INFERRED from that header; not checked in the .cu).
5. The attention: `qsa_prompt_attn_batch_gated` / `qsa_prompt_attn_batch` (tensor cores), or `qsa_decode_attn_batch` under
   `STRATA_PROMPT_ATTN_OLD` (prefill.cpp:4976 onward). The window recording (prefill.cpp:4947-4965) runs after step 3 and before this, on the same `m.q`, `pools`,
   `m.sel_ids` and `m.steps_dev`.

## 4. The recomputation (src/prefill/kernels.cu `attnw_kernel`, `attn_window_record`)

- One block of 128 threads per query row (grid T). For each query head h in order (the block walks all n_head heads, fixed order):
  1. `q_h` is loaded (fp32, as `m.q` holds it).
  2. For each selected cell j of the row (`width = steps[t].width`, clamped to `cap`): the K row of cell `c = ids[j]` for KV head
     `h / (n_head / n_head_kv)` is read through the page table (`row = (page * n_kv + kvh) * page_size + c % page_size`, the layout of
     include/strata/kernels/qsa.hpp), dequantised per element, and dotted with `q_h` in fp32, times `1 / sqrt(head_dim)`.
  3. Softmax over the selected set: max (block reduction), exp, sum (block reduction), divide. This is the real attention's normalisation.
  4. For each window slot m: position `wp = pos - M + 1 + m`. If `wp < 0`, nothing is added. Otherwise a binary search in the row's ascending ids:
     when `wp` is selected its probability is added to the window accumulator, when it is not, 0 is added.
- Output: `w[t][m] = (sum over the query heads of the window probabilities) / n_head`. The sums run in a fixed order (no atomics), so the output
  is the same on every run.
- Dequantisation as the kernels read the pools (values, not codes):
  - fp16 cells: the stored fp16 value.
  - int8 codes (`k_q`): code times the fp16 scale of its 64-value group (`k_scale[row * (head_dim/64) + d/64]`), `KV_Q8_GROUP` = 64
    (include/strata/kernels/kv_q8.hpp:22). The K8V4 hybrid's K is this format.
  - q4_0 (`k_q4`, `block_q4_0` of include/strata/kernels/kv_q4.hpp:24): 18 bytes per 32 values, fp16 scale in bytes 0-1, element j in the low
    nibble of byte 2 + j % 16 for j < 16 and in the high nibble for j >= 16, value `(nibble - 8) * scale`. This is what
    `kv_gather_q4_kernel` (src/kernels/cuda/kv_q4.cu:141-175) writes.
- Shapes refused (nothing launched): no K pool; M outside 1..512; `n_head % n_head_kv != 0`; head_dim not a multiple of 64; shared memory above
  48 KB (`(cap + M + head_dim + 128) * 4` bytes: about 10 KB at cap 2051, M 512).
- A host reference with the same arithmetic (no CUDA) is tools/predictor/attnw_reference.py, tested by tools/predictor/test_attnw_reference.py.

## 5. Convention for the window

The window is the last M positions INCLUDING the current one: `p - M + 1 .. p`. The current token attends to itself (its own cell is in the causal
set and usually in the selection), so it is a real attention probability, and AAR's "attention from the current token to its last M tokens"
is read as M cells counted from the current one. The other reading (`p - M .. p - 1`) is a one-line change in `attnw_kernel`
(`wp = pos - M + m`), and the host reference would need the same change.

## 6. Refusals

Refused layers are counted per layer-chunk and printed once per reason (first layer), then one line per request:
`STRATA_ROUTER_TRACE_ATTNW request summary: layer-chunks recorded N, refused M (looped alias a, format or shape b)`.
- **looped alias** (`checkpoint_alias_on()`): with the looped core's checkpoint alias, the residual checkpoints share the attention and MoE
  region (prefill.cpp:1098-1111, READ). Not recorded. Without the alias the loop's checkpoints are separate loan buffers and the window is
  recorded (INFERRED from the comment at prefill.cpp:1098-1111; the attention's own buffers `m.q`, `pools`, `m.sel_ids`, `m.steps_dev` are
  not among them).
- **format or shape**: `attn_window_record` returns false for a pool set it has no format for, or a shape above.

Not refused, and why (the recomputation is the real attention's arithmetic, on the same bits):
- `STRATA_PF_QSA_FUSE_GATE` (the gate in the attention epilogue): the probabilities do not depend on the gate.
- `kv_rot` (rotated K and V, rotated q): the rotation is applied to `m.q` and to the appended K before the recording, and the recording reads
  both as stored, so `q . k` is what the attention computes.
- `kv_hybrid` (K8V4: int8 K unrotated, q4_0 V): the K pool is read as int8 (format 1).
- KV streaming (`kv_mode == 1`): the recording reads `pools_of(m.stage, ...)`, the same pools the attention reads.
- `STRATA_PROMPT_ATTN_OLD` (the decode kernel in 32-query batches): the same probabilities in exact arithmetic.
- Multi-GPU expert peers: the peer code is in the MoE half (prefill.cpp:923 onward, READ); the QSA branch runs on the layer's own stream and pools.
  INFERRED that no attention is split across devices; not checked for a layer split.
- `STRATA_GR_UNFUSED` and the fused HC up-projection: they touch the residual, not the Q, K or pools.

## 7. Memory

- `m.attnw`: T x M floats, allocated only when the switch is on (`carve`, prefill.cpp:2213) and counted in `bytes_needed_impl`
  (prefill.cpp:3076), so the chunk scan sizes the chunk with it. For T = 4096: 16 KiB x M (M = 64: 1 MiB; M = 512: 8 MiB).
- No other device buffer. The kernel's shared memory is per block and freed at its end.
- Host: the trace copies S x M floats per layer and chunk (only when the record is written).

## 8. How the recomputation differs from the fused kernel

The fused prompt kernel (`qsa_prompt_attn_batch`, src/kernels/cuda/qsa_prompt_attn.cu, its header qsa_prompt_attn.hpp:1-20) does:
- one block per (query, KV head), chunks of 32 cells, an ONLINE softmax in base 2 (exp2, running max and rescale), with the 12 query heads of
  the KV head in the MMA tile;
- q.k and p.v as m16n8k16 FP16 MMAs with FP32 accumulation; q and p split into FP16 hi + lo parts, so they keep about 22 bits; the int8 codes
  are exact in FP16 and their scales applied in FP32 (to the q.k partial of each 64-dim group, and folded into p for p.v);
- the query prescale by a power of two: for head_dim 256, `1/sqrt(256)` = 1/16 is itself a power of two, so the prescale is exact and the result
  is the same scaled dot product as the recomputation's.

The recomputation (`attnw_kernel`) does:
- a fully FP32 dot product, summed over d in order by one thread per cell, no tensor cores, no hi/lo split;
- a TWO-PASS softmax over the selected set (max, then exp of (s - max) and the sum), `expf`, no online rescale and no base 2;
- the same dequantised values: an int8 code times its fp16 scale is one FP32 product in both paths (the fused path multiplies the partial sums
  instead, which is the same value up to rounding); q4_0 codes are `(nibble - 8)` in both, the scale in FP32 in both;
- the scale `1/sqrt(head_dim)` in FP32 (the fused path's power-of-two prescale is exact, so the two agree up to rounding);
- the head mean in FP32 in a fixed order, after the per-head probabilities (the fused kernel never forms probabilities over the window).

Expected difference: rounding only (summation order, exp vs exp2, the FP16 hi/lo split of q and p in the fused path). The fused kernel is
"FP32-level, not bitwise" against the old decode kernel, per its header, so the recomputed window should match the probabilities the real
attention applied to about 1e-4 relative or better. This is INFERRED from the arithmetic and NOT measured.

## 9. Cost

Recording is slow by design (correctness over speed). Per layer and chunk, the work is T x n_head x width x head_dim multiply-adds plus the
K dequantisation of each of those, because each head re-reads its cells. At T = 4096, n_head = 24, width = 2051, head_dim = 256 that is about
5 x 10^10 for one layer and chunk. Not measured. It is a measurement switch: run it on a prompt, not in serving.

## 10. Not verified

- Nothing compiled: no CUDA or HIP headers here. The kernel, the host wrapper and the prefill hooks were checked by reading only.
- The recorded probabilities against the real attention's output: not run.
- The selection's ties and the partial tail block: from the header of qsa_select.hpp, not from the .cu.
- A layer split across devices: not checked.
