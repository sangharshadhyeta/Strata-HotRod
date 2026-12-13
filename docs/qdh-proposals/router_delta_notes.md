# Router delta: where the router matrix lives, who reads it, and what a rank-1 term does to it

*14 Dec 2026. Read-only survey of the tree on branch qdh-controller, then the opt-in switch `STRATA_ROUTER_DELTA`.
Every claim is `file:line` (READ) or marked INFERRED. Nothing here was built or run on the GPU.*

Question: can `logit'_e = logit_e + alpha * b_e * (w . x)` be added as `W' = W + alpha * b w^T` to a layer's
`ffn_gate_inp` before the router matrix is converted and uploaded, so every consumer sees the same term?

**Short answer.** Yes, at one place: the bf16 router arena that `WeightTable::load` fills. Every consumer reads that
arena (or a copy made from it after the load). The term is added in f32 and **rounded once to bf16**, so it is exact only
to the router's own bf16 precision: a term smaller than half a bf16 ulp of an entry is lost for that entry. Details in §3.

---

## 1. Where the matrix is loaded, converted and uploaded

**Source form.** The engine loads from a *pack* (`<pack>/index.txt` + bin files), not from the GGUF directly for the main
model (`WeightTable::load(pack_dir, ...)`, weights.cpp:176; called at generate.cpp:5201 for the primary table and at
generate.cpp:5673 for each later GPU stage). The index kind of a router is 1 (bf16 promoted to f32 in the pack) or 4
(raw bf16 copied through), weights.cpp:213-217.

**Shape.** `ffn_gate_inp.weight` is 2-D `(n_embd, n_expert)`, ne0 = n_embd contiguous (layout.cpp:60; the row of expert e
is at offset `e * n_embd`). READ.

**Conversion.** Kind 1 -> `Conv::Bf16High` (take the high 16 bits of each f32; exact), weights.cpp:349-351; kind 4 ->
`Conv::Copy`, weights.cpp:350. Both land in the **device arena as bf16, 2 bytes per element** (the size check
weights.cpp ~354: a promoted tensor is 4 B in, 2 B out). The chunk loop (weights.cpp:~395-470) streams the bytes in
`CHUNK` pieces and copies each with `cudaMemcpy` (weights.cpp:463). A chunk can split a row, so the patch cannot be done
inside that loop; it is done after the load, on the arena copy (§2).

**What is NOT the arena.**
- `read_bf16_host` (weights.cpp:148) reads the pack directly, but only for the HC_Q8 path (native_dense.cpp:496). No router.
- `q36` / Qwen35 engine (src/qwen35/q36_engine.cu:1055): an **f32 copy** of each router (`f32(L(l, "ffn_gate_inp.weight"))`),
  a separate engine (included by generate.cpp:114). Not patched by this change. Whether the served Qwen path uses it: NOT CHECKED.
- MTP drafter: its own tensor `mlp.gate.weight` from its own `dense.bin` (mtp.cpp:1866-1870), not a main layer's router.
  Not patched (it is not one of the main model's layers). DFlash2: no `gate_inp` reference found in src/core/dflash2*.cpp. INFERRED: it does not route through a main-model router.

## 2. Every consumer and the data type it reads

All decode and prefill consumers read `WeightRef::data` of the arena (bf16), or a copy made from it after the load.

| Consumer | Where | Reads | Data type | Sees the patch? |
| --- | --- | --- | --- | --- |
| `moe_route` (per-token single path) | layer.cpp:363-420; `bf16_gemv_fp32_mmvf` at 419 | `w_router->data` | bf16 arena, bf16 input | yes |
| Decode window, LA loop path | verify.cpp:5669-5686 (`bf16_gemv_fp32_mmvf_multi`, then `native_router_topk` / `router_top10`) | arena | bf16 | yes |
| Decode window, fused GR | verify.cpp:5688-5694 (`native_router_fused_topk_supported`, `native_router_gemv_topk_fused(..., w_router->data)`) | arena | bf16 | yes |
| Decode window, aux / plain | verify.cpp:5698-5704 | arena | bf16 | yes |
| Batch router (window rows) | verify.cpp:5716 onward | arena | bf16 | yes |
| Prefill router | prefill.cpp:4914-4922: `bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, ...)` | arena `wr`, input `m.mixed_bf` (bf16) | bf16 weight, bf16 input | yes |
| Look-ahead GEMV (bf16) | verify.cpp:5537-5541, 5622-5626: `w_next->data` of the target layer | arena | bf16 | yes |
| Look-ahead GEMV, 8-bit copy (`STRATA_LA_GEMV_Q8`) | made at init from the arena: verify.cpp:3409-3417 (`router_q8_quantize(wr->data, ...)`), read at 5548-5556 | int8 + one fp32 scale per row (bf16_gemv.hpp:71; native_router.hpp:176) | int8 | yes (copy made after the load); adds 8-bit rounding on top |
| Look-ahead on the file tier: RAM copy of routers | generate.cpp:8579-8590 (`cudaMemcpy` of each `w->data` to host), `RouterLookahead::start` (expert_source.cpp:3227-3233) | host `vector<uint16_t>` bf16 bits (expert_source.hpp:348) | bf16 | yes, if the copy runs after the identity block (it does: start at generate.cpp:8650, identity at 8511) |
| RouterLookahead CPU router dot | expert_source.cpp:3425 `use_model ? model_w_[l] : routers_[l]` | host bf16 copy, or the LAM model weights `model_w_` (STRATA_LA_MODEL, a trained predictor, not the router) | bf16 / f32 | the `routers_` branch yes; `model_w_` is a separate predictor, not patched |
| Look-ahead learner label | copies the router's live `logits_` (controller_notes.md E; verify.cpp:5745-5752) | the logits | f32 | yes (label = patched logits) |
| Stand-in rule and mask / resident routes | read the same `logits_` (controller_notes.md F.2) | f32 logits | f32 | yes |
| CPU expert pool | experts only; does not route. The host router copy above is its only router | - | - | n/a |
| MTP drafter | mtp.cpp:1866-1870, its own `mlp.gate.weight` | its own bf16 | bf16 | no (not a main layer) |

## 3. Rounding: what a rank-1 f32 term does to a bf16 matrix

W is stored bf16 (8 significant bits; relative rounding step 2^-8 per ulp, half-ulp error at most 2^-9 of |W_ej|).
The patch is `W'_ej = bf16( f32(W_ej) + alpha * b_e * w_j )`, one rounding, RNE (`router_delta_f32_to_bf16`,
include/strata/core/router_delta.hpp). Consequences, stated plainly:

1. **Entries that the term moves by less than half an ulp of W_ej are unchanged** (`W'_ej == W_ej` exactly). For a
   small term most entries get nothing and a few get one ulp. The applied term is therefore a *quantised* version of the
   float term, not the float term.
2. **Entries moved by more than half an ulp** land within half an ulp (<= 2^-9 |W_ej|) of the float target.
3. This is **the same precision the router already has** (its own weights are bf16). The router's logit error from
   rounding is already of that order; the delta adds error of that same order where it applies. It is not worse than the
   model, but it is not an exact rank-1 addition either. The claim "exact" would need the f32 term kept beside the bf16 matrix.
4. The 8-bit look-ahead copy (STRATA_LA_GEMV_Q8) rounds again, per row (int8, one scale per row): its error is larger than
   the bf16 step. It only predicts pages (controller_notes.md E: the look-ahead "only moves pages"), so the effect is on
   prefetch hits, not on answers. INFERRED from that note; not measured.
5. The input side is exact in the sense that matters: the consumers already round x to bf16 (layer.hpp:136; prefill
   `m.mixed_bf`), so `(w . x)` is taken on the same bf16 x as the router.

**Measure, do not assume:** after an apply, count entries where `W' != bf16(W)` and the max |W' - (W + delta)|. The
engine prints only the layer count and max |alpha| today.

**The exact alternative (not built):** keep the term as an f32 epilogue on the router logit, `logit_e += alpha*b_e*(w.x)`,
in the GEMV (`bf16_gemv_fp32_mmvf` / `router_gemv_topk_fused_k`), exactly as controller_notes.md F.2 describes for a
selection term. That is a kernel change in every router variant and in the fused path (which must refuse it). Not done here
(the brief says do not rewrite router kernels).

## 4. Cache and session identity

- **Model identity** = `model_fp`, `session_model_fingerprint` over `model_input_files()` (generate.cpp:8478-8498): the
  pack files, the expert files, the MTP and dense files, by role; sampled as head and tail 1 MiB, conversation_file.hpp:94-99.
  Computed at generate.cpp:8511, printed as `INFO model_identity=0x...` at generate.cpp:8559. Used to key every learned file
  (LAL1, LAM2, the profile, online-tune.txt; learned_identity.hpp).
- **Disk sessions** (K/V + state): `id.model = *model_fp`, `id.config = *config_fp` (generate.cpp:11484-11487). `config_fp` =
  `session_config_fingerprint(c)` over `SessionConfig` (conversation_file.hpp:71-83), whose `switches` list is the arithmetic
  switches "that change the computed state". A changed router changes the computed state, so it must be in `config_fp`.
  **Done:** when a delta is applied, `c.switches` gains `("router_delta", digest)` (generate.cpp, next to the switch list).
  An unset run adds nothing, so its fingerprint is unchanged. The digest is FNV-1a 64 of the whole side file (`pinned.hpp:171`).
- **Prompt cache (server side)**: `serve/prompt_cache.py` names an entry by `sha1(tokens)` (`_save`, line ~279) and checks a
  `fingerprint` from `prompt_cache_fingerprint` (serve/server.py:8054), which hashes the model name, the exe and the
  args (not env). **Done:** the fingerprint now includes the sha256 of the file named by `cfg["env"]["STRATA_ROUTER_DELTA"]`.
  The engine refuses a restore whose config fingerprint differs (above), so this only avoids wasted restores.
- **Open question for the owner:** the learned files (LAL1, LAM2, profile, mask) are keyed to the *unpatched* `model_fp`.
  With a delta they will load and be trained on the patched router. This change does not re-key them (kept so a
  delta does not discard learned state). Decide whether they should fold the digest too.

## 5. Multi-GPU

Each later stage has its own `WeightTable` and arena on its own device (`GpuStage`, generate.cpp:1491-1496; loaded at
generate.cpp:5673). The patch is applied to the primary table and to every `stages[i]->wt`, with `cudaSetDevice(st->dev)`
before each (INFERRED: each stage's arena holds the routers of its own layers; layers absent from a stage are not resident
there, `apply_router_delta` skips them). `RouterLookahead` copies each device's arena router (generate.cpp:8583-8588) after
the patch, so the copies agree.

## 6. Hook list (where the change is)

1. `include/strata/core/router_delta.hpp` (new, CUDA-free): file format, parse, identity/shape check, bf16 helpers.
2. `src/core/weights.cpp` (end of file): `router_delta_read_file` (reads, digests with `fnv1a64`) and
   `WeightTable::apply_router_delta` (read back the bf16 router, add in f32, round once, write back). Skips layers with
   alpha 0 and layers not resident in the table.
3. `include/strata/core/weights.hpp`: the declaration (and the include).
4. `src/program/generate.cpp`, after the identity block (~8518): reads `STRATA_ROUTER_DELTA`, checks identity and shape
   (refuses with a message, routers unchanged), applies to `wt` and each stage, logs one line (layers patched, max |alpha|),
   sets `router_delta_digest`. `generate.cpp` near the session config (~11484): folds the digest into `c.switches` when set.
5. `serve/engine_switches.py`: one row (`STRATA_ROUTER_DELTA`, text), so it is offered on the About page and saved by runconfig.
6. `serve/server.py` `prompt_cache_fingerprint`: the side file's sha256 when set.
7. `tools/qdh/router_delta.py`: writer, reader, `--selftest`, `make`.

## 7. Could not verify

- No build, no GPU run (the brief forbids it). `weights.cpp`, `generate.cpp` and `weights.hpp` are NOT compiled here (they include CUDA
  headers). The CUDA-free parser is syntax-checked and run (router_delta.hpp, §8).
- That `stages` are all loaded before the identity block (generate.cpp:8511): INFERRED from the order of the code (5654-5690 vs 8511).
- That `wt` is the primary arena of the decode path on every configuration (layer-split with `--trim-stage-weights`,
  `--mmap-experts` keep_routers at generate.cpp:5124-5135): read, not run.
- The served status of the Qwen35 engine (q36) and the DFlash2 routing.
- The size of the rounding effect on real router logits (§3): not measured.

## 8. Checks run

- `tools/qdh/router_delta.py --selftest`: round trip, refusals, rank-1 identity (float64, max relative difference 3.7e-16).
- A CUDA-free C++ program (gcc-toolset-13, -std=c++20 -Wall -Wextra) parsed a file written by `router_delta.py make`:
  identity, layer count, record content, and the identity/shape checks all agreed with the Python writer.
- bf16 round-to-nearest-even: `1 + 2^-9` -> `0x3f80`, `1 + 2^-8 + 2^-9` -> `0x3f81` (both as expected for RNE).
