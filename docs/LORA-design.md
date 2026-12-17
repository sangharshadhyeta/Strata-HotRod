# LoRA adapters on the Qwen engine: state and design

Issue: sangharshadhyeta/Strata-HotRod #12, "Lora support ?". Status: the loaders and the validation are built and
tested on the CPU; the run-time apply for a user adapter is not built, so `--lora` refuses after validation. Nothing
here was run on a GPU. Numbers are either *computed* from the model's tensor shapes (the sum is shown) or *measured*
(none yet for user adapters).

## 1. What is in the tree

| part | where | state |
|---|---|---|
| Looped-adapter LoRA (run-time apply) | `src/kernels/cuda/loop_adapter.cu`, hooks in `src/core/verify.cpp`, `src/prefill/prefill.cpp`, `src/kernels/cuda/shared_expert.cu` | built; used by `--loop-adapter` |
| Safetensors reader (host, no CUDA) | `include/strata/artifact/safetensors.hpp` | moved out of `loop_adapter.cu`; the code is unchanged apart from the error prefix and the fp16 wrapper |
| User-adapter loader: GGUF LoRA and PEFT folder | `include/strata/artifact/lora_adapter.hpp` | built, CPU-tested, not applied |
| Float reference of the low-rank apply | `add_lora_reference` in `lora_adapter.hpp` | the reference the engine's kernels must match |
| `--lora PATH[:SCALE]`, `--lora-scale F` | `src/program/generate.cpp` | validate, then refuse |
| Server config key `"lora"` | `serve/runconfig.py` (`lora_args`), `serve/server.py` (`engine_args`) | mirrored to repeated `--lora` flags |
| Adapter digest | `adapter_digest` in `lora_adapter.hpp`; `session_model_fingerprint(..., adapter_digest)` in `src/core/conversation_file.cpp`; `learned_identity_set` and `learned_key_line` in `include/strata/core/learned_identity.hpp` | built; the engine does not pass it yet |
| Synthetic fixtures | `tools/make_lora_fixture.py`, `tools/test_make_lora_fixture.py` | stdlib Python |

The loop adapter is the trained loop checkpoint of the looped model (its own `.safetensors` file with a sidecar
`.json`). It is not a general adapter, and this work does not change it.

## 2. Formats

### 2.1 PEFT folder

`adapter_config.json` and `adapter_model.safetensors`. The loader takes the folder, or the `.safetensors` file (its
config is read from the same folder).

- Keys: `base_model.model.model.layers.<L>.<module>.lora_A.weight` with torch shape `[r, in]`, and `...lora_B.weight`
  with `[out, r]`. The `model.language_model.` form is read too.
- Config fields read: `r` (1 to 64), `lora_alpha` (finite, above 0), `use_rslora` (default false), `use_dora`,
  `modules_to_save`, `rank_pattern`, `alpha_pattern`, `target_modules` (an array of module names).
- Scale: `lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`, times the user's scale.

### 2.2 llama.cpp GGUF LoRA

Written from a PEFT folder by llama.cpp's `convert_lora_to_gguf.py`. `general.type = "adapter"`,
`adapter.type = "lora"`, `general.architecture = "qwen4exp"`, `adapter.lora.alpha` (f32). Per projection
`blk.<L>.<ggml>.weight.lora_a` (GGUF shape `[in, r]`) and `.lora_b` (`[r, out]`). Types F32, F16 or BF16. The file is
at most 512 MiB. The scale is `alpha / r` (llama.cpp's `get_scale`), times the user's scale.

### 2.3 Name map (PEFT module to GGUF projection)

| PEFT module (under `layers.<L>.`) | GGUF base | layers |
|---|---|---|
| `self_attn.q_proj` / `k_proj` / `v_proj` | `attn_q` / `attn_k` / `attn_v` | full attention |
| `self_attn.o_proj` | `attn_output` | full attention |
| `linear_attn.in_proj_qkv` | `attn_qkv` | linear attention (GDN) |
| `linear_attn.in_proj_z` | `attn_gate` | GDN |
| `linear_attn.in_proj_a` / `in_proj_b` | `ssm_alpha` / `ssm_beta` | GDN |
| `linear_attn.out_proj` | `ssm_out` | GDN |
| `mlp.shared_expert.gate_proj` / `up_proj` / `down_proj` | `ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp` | all |

The `ssm_alpha` and `ssm_beta` names are our guess at llama.cpp's names for the GDN gate and beta projections. No real
file has confirmed them. A file with other names is refused by name, never skipped.

### 2.4 Shapes and the architecture check

Shapes are checked against the loaded model's geometry. The base model is read from `--native` or `--model` with
`core::geometry_from_gguf`, then matched by `core::match_supported_geometry` to one of the two shapes this build runs:
`kCompiledGeometry` (Qwen3.8-Flash-Next) or `kQwen4Geometry` (40 layers, 16 query heads). Without a base model,
`--lora` is refused, because the geometry is needed.

A PEFT key that names the other layer kind (`self_attn` on a GDN layer, `linear_attn` on a full-attention layer), or a
layer past the model's last layer, is refused as an architecture mismatch. A GGUF with another
`general.architecture` is refused by name.

## 3. Refusals

Each is one line, printed with the prefix `strata generate: --lora <file> refused:`.

- DoRA (`use_dora: true`); `modules_to_save` set; `rank_pattern` or `alpha_pattern` set; a `target_modules` string
  (a pattern) rather than an array.
- The router `mlp.gate` (GGUF `ffn_gate_inp`): it picks the experts, so an adapter on it changes the routing.
- Routed experts `mlp.experts.*` (GGUF `ffn_*_exps`): an adapter per expert multiplies the expert reads, and each
  expert streams from disk.
- `embed_tokens`, `lm_head` (GGUF `token_embd`, `output`).
- The MTP block (`mtp.*`; GGUF `blk.<past the trunk>`).
- Any key or module the map does not hold, and any key that is not a `lora_A.weight` or `lora_B.weight`.
- A rank of 0, or above 64; a PEFT tensor rank that differs from `r`.
- A shape that does not fit the model (the message gives the base weight and the tensor shapes).
- A `lora_A` without its `lora_B` or the reverse; a NaN or an infinity in any value.
- An architecture mismatch (section 2.4), or a base model that is not given.

## 4. Flags

- `--lora PATH[:SCALE]`, repeatable. The engine splits on the last `:` only when the text after it is a finite
  number: `C:\adapters\x.gguf` stays whole, and `C:\adapters\x.gguf:2.5` is that path with scale 2.5. Scale defaults
  to 1.
- `--lora-scale F`: a global multiplier on every adapter's scale (default 1).
- Server config: `"lora": [{"path": "...", "scale": 1.0}, ...]`. Each entry becomes `--lora PATH:SCALE`. A malformed
  entry (not an object, no path, a bad scale, an unknown key) is refused by name when the arguments are built. The key
  is not on the Settings page; it is edited in the run config file.
- Today, any `--lora` validates each adapter and then refuses with `the run-time apply is not wired yet`, exiting with
  status 2 before any model is loaded.

## 5. The digest

`adapter_digest(specs)` hashes, for each adapter, its file bytes (for a PEFT folder: `adapter_config.json` and
`adapter_model.safetensors`) and its scale, with FNV-1a 64, and returns 16 hex digits. It is empty when there is no
adapter.

- `session_model_fingerprint(..., adapter_digest)` adds the digest only when it is not empty, so a run without
  adapters keeps every existing fingerprint.
- `learned_key_line` appends ` adapter <digest>` only when an adapter is set, so learned state trained with an adapter
  is not loaded without it. Without an adapter the line is unchanged.
- The engine does not pass the digest yet; that wiring belongs to the step that applies the adapter.

## 6. Where the run-time apply goes (not built)

Each adapted projection needs `y += scale * B (A x)` on the same stream as its base product, with the adapter's
buffers fixed when the CUDA graph is captured. The loop adapter already does this for its own targets
(`loop_lora_add`, keyed by pass, layer and target). A user adapter needs a `(layer, target)` table beside it, and the
loop lookup stays as it is. The hook sites are the ones the loop adapter uses:

- `src/core/verify.cpp`: the decode and speculative-window projections (GDN qkv, z, out; QSA q, k, v, o; the shared
  expert).
- `src/prefill/prefill.cpp`: the same projections for prompts.
- `src/kernels/cuda/shared_expert.cu`: the shared expert's three projections.
- Not hooked: the MTP drafter (`src/core/mtp.cpp`). The verifier applies the adapter, so emitted tokens come from the
  adapted model; the drafter's acceptance with an adapter is unmeasured.

The learned tables (stand-ins, look-ahead, profiles) were trained on base activations. With an adapter they should be
keyed by the digest (section 5) or not trained. That choice belongs to the apply step.

## 7. Costs

Qwen4 (`kQwen4Geometry`: 40 layers, 10 full attention and 30 GDN). Each figure is the sum of `in + out` over the
adapted projections (computed):

- Full-attention layer: q 10,240 + k 2,560 + v 2,560 + o 6,144 = 21,504.
- GDN layer: qkv 10,240 + z 6,144 + out 6,144 + a 2,080 + b 2,080 = 26,688.
- Shared expert, every layer: 7,680.
- Total: 10 x 21,504 + 30 x 26,688 + 40 x 7,680 = **1,322,880** (computed).

Device memory for the apply in f32 (the loop adapter stores f32): 1,322,880 x 4 = 5.29 MB per unit of rank. Rank 16:
84.7 MB. Rank 64: 338.7 MB. In f16, half of these (all computed; nothing is uploaded yet, so nothing is measured).

Launches: each adapted projection is two small products. Qwen4 has 250 adapted projections per token (GDN 5 x 30,
QSA 4 x 10, shared 3 x 40), so 500 extra launches before fusion (computed). Projections that read the same input
(GDN qkv, z, a, b; QSA q, k, v) could share the A product. Not measured.

Host memory: a PEFT adapter is read whole and converted to float, so a 512 MiB file becomes about 1 GiB of floats
(estimate, not measured).

## 8. Tests

- `lora_adapter_test` (CPU; `g++ -std=c++17 -Iinclude src/artifact/lora_adapter_test.cpp`): the reference apply against
  a dense `(W + scale B A) x` for ranks 1, 8, 16, 64 and sizes 37 x 45 and 70 x 33; the scale rule (alpha / r, and
  rslora); PEFT folders for both geometries; each refusal in section 3; the spec parser; the digest.
- `serve/test_lora_config.py`: the `"lora"` key, its refusals and the `--lora` arguments it makes.
- `tools/test_make_lora_fixture.py`: the synthetic PEFT folders and GGUF files have the expected key names, shapes,
  alpha and refusal cases, and the same seed gives the same bytes.

Not yet: a GPU parity test of the apply against the reference, an end-to-end run with an adapter, the MTP acceptance
measurement, and any quality check.

## 9. Open questions

- The reporter's adapter is unknown. Ask for its `adapter_config.json` (`r`, `lora_alpha`, `use_rslora`, `use_dora`,
  `target_modules`) before building the apply for real.
- The `ssm_alpha` and `ssm_beta` names (section 2.3) need a real GGUF to confirm.
- Router and expert adapters are refused (section 3). Allowing router adapters would be an opt-in, with the stand-in
  and look-ahead caveats.
- Naming: `model_family.hpp` calls the `qwen4exp` family Qwen3.8-Flash-Next, while `geometry.hpp` calls
  `kQwen4Geometry` the Qwen4-35B-A3B shape. The validation matches the shape, so it does not depend on the name, but
  the two should be reconciled.
