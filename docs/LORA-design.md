# LoRA adapters on the Qwen engine: design and status

Issue: sangharshadhyeta/Strata-HotRod #12, "Lora support ?". Status: the loader and the validation are built and
self-tested; the run-time apply is not built, so `--lora` refuses after validation. Nothing here was compiled or
run on a GPU yet. Numbers below are either computed from the model's tensor shapes (marked *computed*) or were
measured by someone else (marked with the source).

## What the issue says, and what it does not

- The issue body asks whether HotRod can use LoRA on the model. The maintainer's reply (the first comment) says
  HotRod cannot load LoRA adapters yet and that it is on the list.
- The issue names no adapter, no file format, no rank and no scale. The later comments are about a config and a
  stop-token problem in a different harness.
- The repository holds no LoRA file and no adapter description (a search of `docs/`, `src/`, `include/`, `serve/`,
  `tools/` finds only unrelated uses of the words). The REAP25 notes in `src/core/verify.cpp` and
  `src/kernels/route_resident_parity.cu` say REAP25 keeps 130 experts per layer. Nothing in the tree says what
  its recovery adapter contains.
- So the adapter format is taken from llama.cpp's LoRA GGUF convention, which is the only LoRA format
  documented in the local reference tree (`/home/Projects/llama.cpp`, read only).

## Format

llama.cpp's GGUF LoRA (written by its `convert_lora_to_gguf.py` from a PEFT folder):

| key or tensor | value |
|---|---|
| `general.type` | `"adapter"` |
| `adapter.type` | `"lora"` |
| `adapter.lora.alpha` | f32 |
| `general.architecture` | the base model's, here `"qwen4exp"` |
| `blk.<L>.<proj>.weight.lora_a` | GGUF shape `[in, r]` |
| `blk.<L>.<proj>.weight.lora_b` | GGUF shape `[r, out]` |

The base weight has GGUF shape `[in, out]` (dim 0 is the input width). The adapted projection is

    y = W x + scale * B (A x),     scale = adapter_scale * alpha / r

llama.cpp computes the same thing (`llama_adapter_lora_weight::get_scale`, `adapter_scale * alpha / rank`, rank
= lora_b's dim 0). `--lora-scale` is the `adapter_scale` here; it defaults to 1.

A PEFT adapter (`adapter_config.json` + `adapter_model.safetensors`) is not read by the engine. Convert it with
the reference tool first:

    python convert_lora_to_gguf.py <peft_dir> --base <base_config_dir> --outtype f16 --outfile adapter.gguf

`--outtype` accepts f32, f16 or bf16 (the loader reads all three). q8_0 and any other type are refused.

## Which tensors

Dense projections, all on the trunk (`n_layers` = 48, every 4th layer is full attention):

| projection | layers | in (ne0) | out (ne1) | per layer |
|---|---|---|---|---|
| `attn_q` | full attention (12) | 2560 | 12288 (query + gate) | |
| `attn_k`, `attn_v` | full attention (12) | 2560 | 512 | |
| `attn_output` | full attention (12) | 6144 | 2560 | |
| `attn_qkv` | GDN (36) | 2560 | 10240 | |
| `attn_gate` | GDN (36) | 2560 | 6144 | |
| `ssm_out` | GDN (36) | 6144 | 2560 | |
| `ffn_gate_shexp`, `ffn_up_shexp` | all 48 | 2560 | 640 | |
| `ffn_down_shexp` | all 48 | 640 | 2560 | |

Refused, with the reason printed:

- `ffn_gate_inp` (the router): it picks the experts, so an adapter on it changes the routing.
- `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (routed experts): see below.
- `token_embd`, `output` (embedding and head).
- Anything else, including the MTP block and the `blk.N` names beyond the trunk.

Ranks and scales of the real adapters are unknown (no file in the tree). The loader accepts r from 1 to 64.

## Design choice: run-time apply for dense projections, not a merge

**(a) Merge at load, W' = quant(dequant(W) + scale * B A).** The merged weight has to be stored in the same
quantized type. Every weight in the matrix is then re-rounded to that type's grid, including the ~all weights the
adapter barely touches. A delta smaller than half a quantization step is lost or lands on a neighbouring grid
point, so the adapter is only partly kept, and the rest of the matrix gets a new rounding error. The cost in
quality is not measured here. A search of `src/` and `include/` found no encoder for the engine's weight types (IQ3_S, IQ4_XS, Q2_0,
Q3_K, ...): the quantize-named hits are dequantizers and activation quantizers. A merge would need one encoder
per type, and the merge would have to be redone for every base checkpoint.

**(b) Run-time low-rank apply, y += scale * B (A x).** Exact in float for the adapter's own arithmetic. Costs:

- Extra bytes resident: (in + out) * r floats per projection. Over all dense projections above, the sum of
  (in + out) is 1,904,640 (*computed*). That is 7.6 MB per unit of rank in f32, 3.8 MB in f16. Rank 16: about
  122 MB in f32, 61 MB in f16 (*computed*).
- Extra multiply-adds per token: r * 1,904,640. Rank 16 is about 30 million (*computed*). Read from memory
  every token: the f16 rank-16 set is about 61 MB per token (*computed*); whether that matters depends on where
  the adapter sits (VRAM or RAM), which nothing here has measured.
- Extra launches: two gemvs per adapted projection (A x, then B t added into y). All dense projections above are
  300 per token (6 per GDN layer x 36, 7 per full-attention layer x 12), so 600 extra launches per token before any
  fusion (*computed*). They must sit on the same stream so the CUDA graphs capture them.
- Input: the apply reads x as float before the activation quantization the base gemv uses (Q8_K or Q8_0). The
  adapter's result is exact for that x, but it is not bit-identical to what the quantized base sees. Say so in
  the apply's own test.

**Routed experts: refused.** Each expert is streamed from disk when routed (`docs/INTEL.md` gives 1.97 MB per
expert). A per-expert adapter at rank 16 in f16 is 9600 * 16 * 2 = 307 KB per expert, about 16% more bytes per
expert read (*computed*). Across all 512 experts of 48 layers, that is 24,576 adapters, about 7.5 GB at rank 16
(*computed*). The adapter would have to be streamed with each expert, and that multiplies the read volume on the
path that is already the bottleneck. So routed-expert adapters are
refused, and the refusal line says so.

**The router: refused.** A router adapter changes which experts run, not just their output.

**REAP25 is a separate blocker.** The engine's 512-expert count is compiled in: `include/strata/kernels/cpu/expert.hpp`
(`NE = 512`), `include/strata/core/standin_pool.hpp` (`kExperts = 512`), `include/strata/core/subfit_learn.hpp`
(`kExperts = 512`), `src/prefill/prefill.cpp` (`NE = 512`). `geometry.hpp` reads `expert_count` from the file and
does not pin it, so the 130-expert file is not refused by the geometry check itself. A REAP25 recovery adapter
that touches only dense projections could be applied once the apply exists and the 130-expert counts are
generalised. If it touches experts, it is refused by design.

## What is built

| file | what |
|---|---|
| `include/strata/artifact/lora_adapter.hpp` | the loader `load_adapter` (whole-file validation with one refusal line), `expected_tensors` (exact name table for the geometry, the refusals with reasons), `read_floats` (f32/f16/bf16 decode, finite check, bounds check), `add_lora_reference` (the float reference of the apply), `lora_scale`, `selftest_reference` (GPU-free) |
| `src/artifact/lora_adapter_test.cpp` | synthetic GGUF adapters: one valid (four checks), 14 refusals, and the reference self-test; prints `lora_adapter_test: PASS` or `FAIL` |
| `CMakeLists.txt` | `lora_adapter_test` target and test, in the same block as the other synthetic tests; links `strata_artifact` (header-only) |
| `src/program/generate.cpp` | `--lora FILE` and `--lora-scale F` (options parsed; unset means no change); `STRATA_LORA_SELFTEST=1` runs the self-test and exits; `--lora` validates the file against `kCompiledGeometry` and then refuses |

The loader reads the file with the existing `strata::GgufFile` (no new parser). It checks, in this order: file
size (512 MiB), `general.type`, `adapter.type`, `general.architecture`, `adapter.lora.alpha` (f32, finite, above
0), every tensor name (exact lookup), the lora_a/lora_b pairing, shapes against the base weight, rank (1 to 64),
type and bounds, and finiteness of every value. Any failure returns one line in `err`.

Refusal lines the lead should expect (the prefix `strata generate: --lora <file> refused:` is added):

- `general.architecture is 'qwen35moe', expected 'qwen4exp' (an adapter for another base model)`
- `tensor 'blk.0.ffn_gate_inp.weight.lora_a': the router (ffn_gate_inp) picks the experts, ...`
- `tensor 'blk.0.ffn_down_exps.weight.lora_a': a routed expert: an adapter per expert ...`
- `'blk.3.attn_q.weight' does not fit this model: ...`
- `rank 65 of 'blk.3.attn_q.weight' is outside 1..64`

On success with `--lora`, the engine prints
`strata generate: --lora <file> refused: the run-time apply is not built yet (the adapter passed validation: N dense projections); see docs/LORA-design.md`
and exits with status 2 before loading any model.

## Where the apply goes (not built)

The apply needs: a device buffer per adapted projection (A, B, rank, scale), a table from projection name to
buffer, the adapter loaded after the weights, and one add per projection on the same stream. Insertion points:

- `src/core/layer.cpp`, `gdn_layer` (starts near line 230): after the `attn_qkv` gemv (near line 248), after the
  `attn_gate` gemv, and after the `ssm_out` gemv (near line 340). Each adapter reads the same input vector its
  base gemv reads.
- `src/core/layer.cpp`, `qsa_layer` (starts near line 1076): after the `attn_k`, `attn_v`, `attn_q` gemvs (near
  lines 1120 to 1164) and after the `attn_output` gemv (near line 1226).
- `src/core/layer.cpp`, `moe_shared` (near line 425): after the `ffn_gate_shexp`, `ffn_up_shexp` and
  `ffn_down_shexp` gemvs. The down projection's input is the activated gate*up product.
- `src/core/verify.cpp`, `Verifier::record_window` (the T > 1 window recorder, spans roughly lines 2631 to 4321):
  the same projections are launched again at lines near 2961 (GDN), 3100 (QSA) and 3831 (shared expert). These
  must get the same adds, or speculative windows will disagree with decode.
- `src/prefill/prefill.cpp` calls the same layer entry points (four matches for `gemv_quantized`, `moe_shared`,
  `gdn_layer`, `qsa_layer`, `block_layer`), so it is covered if the adds sit inside those functions. Not checked
  line by line.
- The MTP drafter (`src/core/mtp.cpp`) was not traced.
- The SYCL port (`sycl/src/core/verify.cpp` and its layer code) needs the same change.
- `src/program/generate.cpp`: replace the refusal block with the apply, and pass the model's own geometry
  (read from the GGUF) to `load_adapter` instead of `kCompiledGeometry`. Pruned models share the dense shapes,
  but the check should use the model's own numbers.

## How to test (lead)

1. Build the test target and run it: the file `lora_adapter_test` should print `lora_adapter_test: PASS`, with
   one `ok` line per check (19 checks: the self-test, four for the valid adapter, 14 refusals).
2. Self-test in the engine, without a model: `STRATA_LORA_SELFTEST=1 <strata generate ...>` prints
   `lora selftest: PASS` and exits 0.
3. A real adapter: convert the PEFT folder with the command above, then
   `strata generate --lora adapter.gguf ...`. Expect either a refusal line that names the tensor or the reason, or
   the "run-time apply is not built yet (... N dense projections)" line. With the option unset, the log has no
   LoRA line at all.

## Risks

- Nothing here is compiled yet. The header and the test use only the includes they name; the first build is the
  real check.
- The real adapter format and content are unknown. A PEFT adapter that names a module the engine does not map
  (for example an expert module) will be refused, which is the intended behaviour, but the REAP25 recovery adapter
  may need the expert path that is refused by design.
- Validation uses `kCompiledGeometry`. A different base model is caught by `general.architecture`. Another
  Flash-Next variant with the same dense shapes passes the dense checks; the apply must check the loaded model's
  own geometry.
- Host memory: a 512 MiB f16 file becomes about 1 GiB of float copies during validation (not measured).
- The apply's exactness is relative to the float input, not to the quantized activation the base gemv uses
  (see above).
