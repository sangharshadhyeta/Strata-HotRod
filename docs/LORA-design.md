# LoRA adapters on the Qwen engine: state and design

Issue: sangharshadhyeta/Strata-HotRod #12, "Lora support ?". Status: the loaders, the validation and the run-time apply
are built. The loaders and the float reference are CPU-tested. The apply is compiled (CUDA build) and has a GPU parity
test written (`tests/cuda/proj_lora_parity_test.cu`) that has not been run yet. No run with a real adapter has been
made, and nothing is measured for user adapters. Numbers are either *computed* from the model's tensor shapes (the sum
is shown) or *measured* (none yet).

## 1. What is in the tree

| part | where | state |
|---|---|---|
| Looped-adapter LoRA (run-time apply) | `src/kernels/cuda/loop_adapter.cu`, hooks in `src/core/verify.cpp`, `src/prefill/prefill.cpp`, `src/kernels/cuda/shared_expert.cu` | built; used by `--loop-adapter` |
| Safetensors reader (host, no CUDA) | `include/strata/artifact/safetensors.hpp` | moved out of `loop_adapter.cu`; the code is unchanged apart from the error prefix and the fp16 wrapper |
| User-adapter loader: GGUF LoRA and PEFT folder | `include/strata/artifact/lora_adapter.hpp` | built, CPU-tested |
| Run-time apply of user adapters (CUDA) | `include/strata/kernels/proj_lora.hpp`, `src/kernels/cuda/proj_lora.cu` | built; registry keyed by (layer, target), no pass; GPU parity test written, not run |
| Shared apply kernels | `lora_apply_f32` / `lora_apply_f16` in `src/kernels/cuda/loop_adapter.cu` | the loop's `loop_lora_add` now calls them (same launches, same order) |
| Float reference of the low-rank apply | `add_lora_reference` in `lora_adapter.hpp` | the reference the engine's kernels must match |
| `--lora PATH[:SCALE]`, `--lora-scale F` | `src/program/generate.cpp` | validate, load, apply |
| Server config key `"lora"` | `serve/runconfig.py` (`lora_args`), `serve/server.py` (`engine_args`) | mirrored to repeated `--lora` flags |
| Adapter digest | `adapter_digest` in `lora_adapter.hpp`; `session_model_fingerprint(..., adapter_digest)` in `src/core/conversation_file.cpp`; `learned_identity_set` and `learned_key_line` in `include/strata/core/learned_identity.hpp` | built; passed by `generate.cpp` at both places that compute the model identity |
| Synthetic fixtures | `tools/make_lora_fixture.py`, `tools/test_make_lora_fixture.py` | stdlib Python |

The loop adapter is the trained loop checkpoint of the looped model (its own `.safetensors` file with a sidecar
`.json`). It is not a general adapter, and this work does not change it.

## 2. Formats

### 2.1 PEFT folder

`adapter_config.json` and `adapter_model.safetensors`. The loader takes the folder, or the `.safetensors` file (its
config is read from the same folder).

- Keys: `base_model.model.model.layers.<L>.<module>.lora_A.weight` with torch shape `[r, in]`, and `...lora_B.weight`
  with `[out, r]`. The `model.language_model.` form is read too.
- Config fields read: `r` (1 to 512), `lora_alpha` (finite, above 0), `use_rslora` (default false), `use_dora`,
  `modules_to_save`, `rank_pattern`, `alpha_pattern`, `target_modules` (an array of module names).
- Scale: `lora_alpha / r`, or `lora_alpha / sqrt(r)` with `use_rslora`, times the user's scale.

### 2.2 llama.cpp GGUF LoRA

Written from a PEFT folder by llama.cpp's `convert_lora_to_gguf.py`. `general.type = "adapter"`,
`adapter.type = "lora"`, `general.architecture = "qwen4exp"`, `adapter.lora.alpha` (f32, optional). Per projection
`blk.<L>.<ggml>.weight.lora_a` (GGUF shape `[in, r]`) and `.lora_b` (`[r, out]`). Types F32, F16 or BF16. The file is
at most 512 MiB. The scale is `alpha / r` (llama.cpp's `get_scale`), times the user's scale. A file with no alpha (or alpha 0) is applied at the
user's scale alone, as llama.cpp does.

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

llama.cpp's fused names are also read and split at load into the projections above, both halves keeping the fused rank:
`attn_qkv_gate` (the qkv rows, then the gate rows) and `ssm_beta_alpha` (the beta rows, then the alpha rows).

llama.cpp's converter stores the GDN value heads tiled where Hugging Face groups them by key head. A GGUF adapter comes
through that converter; a PEFT folder does not, so its GDN pairs are reordered at load (`reorder_peft_value_heads`).
Checked on two published adapters that ship both formats: every projection agrees within the f16 rounding.

On the gate and beta projections the adapter's delta is added inside the plain kernel (`gdn_ab_multi_add`), so the base
product is computed exactly as without an adapter; a zero delta changes no bit.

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
- A rank of 0, or above 512; a PEFT tensor rank that differs from `r`.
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
- Refused at start (status 2): `--lora` on a HIP, SYCL or Metal build (the apply is CUDA-only), `--lora` with
  `--layer-split` (one GPU only), `--lora` without `--native` or `--model` (the geometry is needed), and any adapter that
  fails validation (section 3).
- With adapters, each is loaded onto the device once, after the model's geometry is known and before the first decode.
  It prints one line: `strata generate: --lora <path>: rank R, scale S, N projections, M MiB on the device`. The host
  copies are released after the upload.

## 5. The digest

`adapter_digest(specs)` hashes, for each adapter, its file bytes (for a PEFT folder: `adapter_config.json` and
`adapter_model.safetensors`) and its scale, with FNV-1a 64, and returns 16 hex digits. It is empty when there is no
adapter.

- `session_model_fingerprint(..., adapter_digest)` adds the digest only when it is not empty, so a run without
  adapters keeps every existing fingerprint.
- `learned_key_line` appends ` adapter <digest>` only when an adapter is set, so learned state trained with an adapter
  is not loaded without it. Without an adapter the line is unchanged.
- `generate.cpp` computes the digest from the adapters' files and their effective scale (spec scale times `--lora-scale`),
  and passes it to `session_model_fingerprint` and `learned_identity_set` at both places that compute the model identity
  (the early identity for the learned files, and the session identity for saved prompt state). A run without adapters
  passes an empty digest, so its keys are unchanged.

## 6. The run-time apply (built, step 2)

Each adapted projection gets `y += scale * B (A x)` on the same stream as its base product, after the base product and
before anything reads the result. The device buffers are allocated and uploaded once, in `proj_lora_load`, before the
first decode, so their addresses are fixed when a CUDA graph is captured.

- **Registry** (`proj_lora.cu`): a table keyed by (layer, `LoopTarget`), with no pass index. Each entry holds the device
  `a` ([rank, in]) and `b_eff` ([out, rank]) with the scale folded into B on upload. Several adapters on one
  (layer, target) are applied in load order, one after the other, additively. The loop adapter's lookup
  (`LoopAdapter::lora`, by pass, layer and target) is not changed, and the two are additive on the same projection.
- **Apply**: the same kernels as the loop adapter (`lora_proj_a_f32/f16_kernel`, `lora_proj_b_add_kernel`, and the cuBLAS
  path for `n_tok >= 8`), through `lora_apply_f32` and `lora_apply_f16` in `loop_adapter.cu`. `loop_lora_add` and
  `loop_lora_add_f16` call the same functions with the same arguments, so the loop's launches are unchanged.
- **Scratch**: three slots, one per stream class (`kProjLoraSlotMain` for verify and prefill, `kProjLoraSlotShared` for
  the shared expert's side stream, `kProjLoraSlotSide` for the QSA queries on a side branch). Two streams that run at the
  same time never share a buffer. Sizes: rank up to 512 times 256 rows, and an FP16 staging buffer of 256 rows times the
  widest input.
- **Empty registry**: every entry point returns before any launch when no pair is loaded (`proj_lora_active()`), and the
  call sites are unchanged for it except for the extra argument of the `has_*` checks, which are false.

Hook sites (all `proj_lora_add` or `proj_lora_add_f16`, next to the loop's call):

- `src/core/verify.cpp`: the GDN block (`has_gdn_l`, `has_ab_l`, 4907-4910): qkv 4951, a and b 4985-4986, z 4998, out
  5053; the QSA block (`has_qsa_l`, 5064): q in `q_chain` 5202 (slot Side when the chain runs on the side branch), k and v
  5264-5266, o 5467. The shared-expert call passes `loop_on ? pass : -1, l` (the layer on every run), at 6000. The
  `has_*` checks include the user pairs, so the unfused order (no side branch and no fused gate) holds for a user-adapted
  layer. The GDN a/b scratch (`ab_alpha_`, `ab_beta_`, 3870-3886) is taken when a user pair is on a or b, with or without
  the loop (the arena count and the carve take the same sizes).
- `src/prefill/prefill.cpp`: `lora_on` (4096, next to `loop_on`, which is unchanged). The sites: GDN qkv, z, a, b (4611-4620)
  and out (the f16 form, 4631); QSA k, v, q (4651-4658) and o (the f16 form, 4923); shared gate, up (5121-5124) and down
  (the f16 form, 5128).
- `src/kernels/cuda/shared_expert.cu` (251-269): gate and up after their projections, and down after the down projection; the
  fused SwiGLU-quantize path is not used when a down pair is on (the down pair reads the FP32 SwiGLU output).

Not hooked:

- The router (`mlp.gate`, `LoopTarget::kMoeGate`): refused at load (section 3).
- The MTP drafter (`src/core/mtp.cpp`): it runs the base projections. The verifier applies the adapter, so the emitted
  tokens are the adapted model's, but the drafter's guesses come from the base model and acceptance is expected to fall.
  Not measured yet; the measurement is the MTP acceptance count with and without the adapter.

Other interactions:

- Loop adapter: a user pair on a looped layer applies on every visit of that layer, on each pass (a user pair has no pass
  index). The loop's own pair for that pass is applied first.
- Learned state: the stand-ins, the look-ahead and the profiles were trained on base activations. An adapter changes the
  residual stream, so they are not right for the adapted model. In this step they are not disabled, but their files are
  keyed by the adapter digest (section 5): a file made without the adapter is not loaded with it, and the reverse. Whether
  the learners should stay on with an adapter is a question for the measurement (section 9).
- Multi-GPU: refused (`--layer-split`). The adapter is on the one device.
- No hot swap: the adapter set is fixed at start. A scale change needs a restart.

Not verified yet: the parity test on a GPU, the byte-identity of a run without adapters on a GPU, the acceptance with an
adapter, and the quality of an adapted run.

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

- `tests/cuda/proj_lora_parity_test.cu` (GPU; in the CUDA build, exit 77 without a device; not run yet): the base-name
  map and the refusals on the host; one projection with f32 input at n_tok 1 and above the cuBLAS threshold, the same
  with FP16 input, against `add_lora_reference`; a (layer, target) with no pair is byte-identical; the empty registry is
  byte-identical for both entry points.

Not yet: running the GPU parity test, the byte-identity of a run without adapters, an end-to-end run with an adapter, the
MTP acceptance measurement, and any quality check.

## 9. Open questions

- The reporter's adapter is unknown. Ask for its `adapter_config.json` (`r`, `lora_alpha`, `use_rslora`, `use_dora`,
  `target_modules`) before building the apply for real.
- Router and expert adapters are refused (section 3). Allowing router adapters would be an opt-in, with the stand-in
  and look-ahead caveats.
- Naming: `model_family.hpp` calls the `qwen4exp` family Qwen3.8-Flash-Next, while `geometry.hpp` calls
  `kQwen4Geometry` the Qwen4-35B-A3B shape. The validation matches the shape, so it does not depend on the name, but
  the two should be reconciled.
