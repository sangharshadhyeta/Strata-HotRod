# SPEC: QDH phase 2, step 1 - the correspondence study (Qwen4-35B-A3B host, QFN experts)

> **Correction, 14 Dec (after the move to today's code).** This spec was written on an older base. Three of its findings
> no longer hold, and the parts that depend on them (§2b, the "width fix", next steps 2-3) are superseded:
> the 35B GGUF **is** on disk (`/home/Projects/models/qwen4-35b-a3b-unsloth-v31/UD-Q4_K_XL/`); the engine **does** load
> the 35B (shape-driven; 8095 serves it); `STRATA_ROUTER_TRACE` writes rows of the model's own width (2560 for QFN, 2048
> for the 35B). Both recordings were made with our engine, with no llama.cpp run:
> `/mnt/nvme/strata-data/qdh/rec/qfn_prompts.rtr2` and `q4_prompts.rtr2`. The alignment and probe method below stands.

Status: plan and tooling, no engine runs yet. Source: the QDH proposal (README in git commit 6d09e2be9 of Strata-q4, Part II §3-5, Part XI Phase 2)
as refined by the user on 14 Dec: NEITHER model's weights are modified. The host is Qwen4-35B-A3B (arch `qwen4exp`, n_embd 2048, 40 layers,
256 experts top-8, 4 hyper-connection streams, PLE). Some of its routed picks go to experts of Qwen3.8-Flash-Next (QFN: `qwen4exp`, n_embd 2560,
48 layers, 512 experts top-10, expert n_ff 640), read on demand from QFN's pack and never fully loaded. Same tokenizer (ids 0..248319).

## 0. Facts found in the trees (what changes the plan)

| Fact | Where | Consequence |
| --- | --- | --- |
| The 35B GGUF is NOT on disk. `/root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF` has only `refs/main`, no snapshot. | HF cache | Nothing can be recorded from the 35B until the user downloads it. Not done here (no downloads). |
| The engine is compiled for QFN's geometry only. `read_geometry` refuses any `qwen4exp.embedding_length` other than 2560 (pins in `include/strata/artifact/gguf_reader.hpp`). | engine | The Strata engine cannot load the 35B as it stands. The 35B side has to come from llama.cpp's own qwen4exp graph (`third_party/llama.cpp/src/models/qwen4exp.cpp`, present in the Strata checkout). |
| `STRATA_ROUTER_TRACE` writes rows of `strata::kernels::cpu::H`, a `constexpr int H = 2560` (`include/strata/kernels/cpu/expert.hpp:36`), in both the decode writer (`router_trace_write`) and the prefill writer (`router_trace_prefill`), `src/core/expert_source.cpp`. | engine | For a 2048-dim model the trace is written at the wrong width. **Not usable for the 35B as it stands.** A one-line change (take the width from the geometry, `g.n_embd`) would fix it; the trace reader `tools/predictor/trace_reader.py` also hard-codes `H = 2560`. |
| The QFN side: `STRATA_ROUTER_TRACE` + `STRATA_ROUTER_TRACE_PREFILL=1` (RTR2) records, for every MoE layer and prompt chunk, the MoE input row (bf16) with `pos`, token id and the router's top-k ids in rank order. Decode windows go to RTR1-style records. | `src/core/expert_source.cpp` ~5722-5880, `src/prefill/prefill.cpp` ~3949 | This is the primary path for QFN. It is the vector the experts consume (`m.mixed_bf` = the `gr_read` collapse of the HC stack). |
| The QFN side also has no router weights in the trace (ids only). | same | Not needed for step 1: the expert probe runs QFN's own router from the GGUF. |
| The residual stream of QFN: `STRATA_DRAFT_TRACE` (verify windows only, i.e. decode, not prompt) writes the residual after chosen layers, **averaged over the 4 streams**, bf16. | `src/core/verify.cpp` ~520-560, 6353 | Not needed for step 1 (MoE input correspondence). Only a gap if the residual must be compared later. |
| QFN pack: `/mnt/nvme/strata-data/packs/q4kxl/native_experts.txt` (layer, gu_type, d_type, offset, blob, gate/up/down offsets, shard) and the UD-Q4_K_XL shards under `/mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/`. Read by `tools/iq_pack.py` (writer) and used by `tools/qdh/expert_probe.py` (reader). | disk | Expert e's gate/up slices are 921,600 bytes each (Q4_K), down 1,228,800 (Q5_1). Verified: the pack offsets equal the GGUF `data_offset` of `blk.N.ffn_gate_exps.weight` for layers 0, 1, 47. |
| The serving config `/home/Projects/hotrod/Strata/strata-iq3_s.json` uses the IQ3_S pack, not the q4kxl pack. | config | For the probe to use the same weights as the recording, the QFN recording should use the q4kxl pack (command in §2). |
| 35B llama.cpp graph names (qwen4exp.cpp): `hc_mixed` = MoE input (both the attention and the FFN call emit this name; the FFN one is the second per layer, so rename it `hc_mixed_ffn` in the local checkout); `ffn_moe_out` = routed MoE output; `l_last` = the 4-stream residual stack `[n_embd, 4, nt]`. | `third_party/llama.cpp/src/models/qwen4exp.cpp` 283-348, 427-447, 1006 | The 35B recording is a llama.cpp eval-callback run (like `tools/qwen35/q36_llama_dump.cpp`, which looks for `l_out-N` and so needs its name changed for qwen4exp). |

## 1. What the HC streams mean

- The residual of the 35B (and of QFN) is a stack of `hc = 4` streams, each `n_embd` wide: `res_hc[n_embd, 4, nt]` (llama `l_last-N`; the
  engine's `Rt` buffer, HC*N floats per row).
- The MoE input is **not** one stream. `build_hc_mix` (llama) / `gr_read` (engine) computes `xn = rmsnorm(stack) * w_norm`, a gate
  `sigmoid(W_up silu(W_down xn / 4))` per stream, and `mixed = mean over the 4 streams of (xn_s * gate_s)`. That `mixed` vector is what the
  router and the experts consume. So the one vector for the study is `hc_mixed` (FFN call), in both models.
- The scalar "residual stream" some traces show is the **mean over the 4 streams** (`STRATA_DRAFT_TRACE` does this). It is a lossy summary,
  not the stack. For the correspondence fits we use the MoE input (exact), and keep the full stack out of step 1.
- Output of the MoE: `ffn_moe_out` (routed only; the shared expert is a separate tensor `ffn_shexp`, not part of this test). Then
  `res_hc = hc_combine(res_hc, ffn_out, inject)`.

## 2. Recording (what each model writes, and the commands)

Common format: the RTR2 layout (`tools/predictor/trace_reader.py` documents it; `tools/qdh/align.py` reads it with H as a parameter):
per request a request record; per MoE layer and prompt chunk a prefill record: `u32 request | u16 0xFFFD | u16 layer | u16 n_tok | u8 k | u8 0`,
then per sampled token `i32 pos | i32 token id | u16[H] bf16 MoE input | i16[k] routed ids`. Byte cost per token: QFN 48 x (8 + 2*2560 + 2*10) = 247 KB;
35B 40 x (8 + 2*2048 + 2*8) = 165 KB. Token ids are in every record, so the two sides are aligned by text, not by request number.

### 2a. QFN (existing engine capture, one run)
Use the q4kxl pack (it is the one the expert probe reads). Stand-ins off so the ids are the model's own top-10
(`STRATA_ROUTE_RESIDENT*` unset). Every position, not every 4th:

```
STRATA_ROUTER_TRACE=/mnt/nvme/strata-data/qdh/rec/qfn_prompts.rtr2 \
STRATA_ROUTER_TRACE_PREFILL=1 STRATA_ROUTER_TRACE_PREFILL_EVERY=1 \
  <engine serve command, config = strata-iq3_s.json with --pack /mnt/nvme/strata-data/packs/q4kxl
   --native /mnt/nvme/models/qwen38-flash-next-unsloth-v31/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
   --ple-gguf ... (the q4kxl PLE shard, as the pack's own config), --prefill 512, --max-context 262144>
```
Drive it with the prompt set of `tools/predictor/trace_prompts.py` (its PREFILL conversations, text only), one request per prompt with
`max_tokens: 1`, greedy. Use `tools/predictor/trace_run.py` as the template (it starts the server in a `systemd-run` scope with
`MemoryMax=29G`, refuses ports 8095, 8097, 8099, and writes its config to the job tmp). Prompts must be longer than one `--prefill` chunk
(512) so they take the prefill path; check the reader's record counts on the first run.

Who runs it: this needs the GPU. It is off 8095 only if a separate port and a separate GPU session are used; **on 8095 only with the user's
go** (`feedback_8095_hands_off_dec5`, `feedback_ask_before_8099_no_exceptions`).

### 2b. The 35B (not runnable yet; needs three things)
1. Download the GGUF (user decision; not done).
2. The engine cannot load qwen4exp with n_embd 2048 (geometry pin). Record with llama.cpp's own qwen4exp graph instead: an eval-callback
   build (like `tools/qwen35/q36_llama_dump.cpp`) that writes, per processed position and layer:
   - the RTR2 prefill record, with `H = 2048`, `k = 8`, the row = `hc_mixed` (FFN call, renamed `hc_mixed_ffn` in the local checkout),
     the ids = `ffn_moe_topk`, the token ids = the same prompt tokens as §2a (fed with `--tokens`, so both sides see identical ids);
   - an `.npz` for the expert test: per layer `L<l>_req`, `L<l>_pos` (int64, the same request numbers as the RTR2 file) and `L<l>_y`
     (float32 [n, 2048], `ffn_moe_out`).
   The callback reads `ffn_moe_out-<il>` and `hc_mixed_ffn-<il>` after the graph; with `l_last-<il>` available for the stack if it is ever needed.
3. Build llama.cpp (the Strata checkout's `third_party/llama.cpp`): **not built here** (no unasked builds).

Alternative 2b': the engine change (take `kH` from the geometry in both trace writers, and the reader's `H`) makes the engine itself write
the 2048 layout once the 35B can be loaded; that is a code change, not step 1.

### 2c. Alignment check
Both recordings must hold the same token ids at the same (request, pos). `align.py` matches requests by voting on (pos, token), then keeps the
rows present in every layer of both files. If the two sides sampled different positions, only the common ones are used and the count is printed.

### 2d. Sizes (target)
Fitting a 2560 -> 2048 ridge needs many more tokens than features, so the target is **about 16,000 prompt tokens** (train + val + test):
QFN about 4.0 GB, 35B about 2.6 GB, plus the 35B `ffn_moe_out` npz (16k x 2048 x 4 B x 40 layers = 5.2 GB). Keep in mind the 2048-feature
experiments in the self-test ran with 560 training rows only because they are synthetic.

## 3. The fit (tools/qdh/align.py)

1. Pair the two files' requests by token sequence; keep the common rows; split **by request**: test = last 25% of requests, val = last 20% of
   the rest, train = the rest.
2. Coarse scan: every 35B layer x every QFN layer. Per-layer PCA (`--coarse-pca`, 128) on train rows, ridge both directions, score = mean
   held-out R^2. The scan of 40 x 48 pairs is cheap; the per-layer SVD is the main cost (about a minute per layer at 2048 wide, estimated, not measured).
3. Refine the top `--top` pairs at full width: ridge 2048 -> 2560 (`fwd`, into QFN's expert-input space) and 2560 -> 2048 (`bwd`). The penalty
   (relative to the mean Gram diagonal) is chosen on the val split from {1e-4 ... 1}, then scored on test.
4. Null floor: the same fit with the target rows shuffled. A real pair must beat it by a wide margin.
5. Outputs: `report.json` (per pair metrics, coarse matrix, the request split) and `maps/*.npy` (W, input and output means).

Expert test (`tools/qdh/expert_probe.py`): 35B MoE input -> `fwd` map -> QFN router -> top-N routed experts from the pack (dequantised;
gate/up/down, SiLU, renormalised router weights) -> QFN output (2560) -> ridge back to the 35B's `ffn_moe_out` (2048), fitted on train requests,
scored on test. Floors: no expert (zero), and the train-mean output.

## 4. Metrics and the pass bar

Reported per pair and per split: variance-weighted R^2 (`1 - SSE/SST`), mean cosine, relative error `||Y-P||/||Y||`.

Proposed bar to go on to step 2 (the expert registry); the user sets the final values:
- alignment: the best pair's held-out R^2 >= 0.5 in both directions, the null floor below 0.05, and the planted-style structure visible
  (a clear top pair per 35B layer, not a flat row);
- expert test: on held-out tokens, the back-mapped top-1 expert output has mean cosine >= 0.8 and relative error <= 0.6 against the 35B's
  own `ffn_moe_out` (floor: 1.0 for zero output), and top-10 is no worse than top-1 - i.e. it beats the floor by a wide margin.
If the bar fails, step 2 stays off: the registry would store experts that do not stand in for the 35B's.

## 5. Tooling status

- `tools/qdh/align.py`: reads RTR2 with H as a parameter, pairs requests, coarse scan, full fits, report and maps. **Self-test passes**
  (`--selftest`): two synthetic recordings (35B-like H=32, k=2, 5 layers, 24 prompts; QFN-like H=40, k=3, 6 layers, requests renumbered and shuffled)
  with 3 planted layer pairs: the top 3 pairs are the planted ones, held-out fwd R^2 0.997, null and other pairs around 0.
- `tools/qdh/expert_probe.py`: pack reader (native_experts + GGUF shards, read-only memmap), router reader, routed MoE on CPU, map-back fit.
  Verified on real QFN data: the gate offsets equal the GGUF data offsets for layers 0, 1, 47; one expert (L0 e3) dequantises to 640x2560 /
  2560x640 finite; the top-10 router weights sum to 1; the map-back fit recovers a planted map (see the self-test output in the report).
  Not run on a real 35B recording (none exists).

## 6. Engine runs the user needs to approve (they cost 8095 time, or GPU time)
1. QFN recording (§2a): one serve run with the router trace on, about 16k prompt tokens, `max_tokens: 1` per prompt. Needs the GPU; on 8095 only with the go.
2. The 35B: download the GGUF (user), then the llama.cpp qwen4exp eval-callback run (§2b). Not the engine.
3. Optional: the one-line engine width fix (take `kH` from the geometry in `expert_source.cpp`, and in `trace_reader.py`), needed only if the 35B
   is ever run in the Strata engine.
