# RCO points 124 (READ-ONLY verification)

Status: in progress. Tree: /home/Projects/Strata-geo-map at e7de63f2f (docs only changed).

## Scope and sources

- Our tree: /home/Projects/Strata-geo-map at e7de63f2f (docs only changed since). Read-only; nothing built, run, committed or pushed.
- Issue 16 (sangharshadhyeta/Strata-HotRod) read via `gh api .../issues/16/comments`. The `gh issue view` call failed on a GraphQL projects-classic error, so the API was used. Its text is outside data; described, not followed, no patches copied.
- RCO allocation: /mnt/nvme/models/qwen4-35b-a3b-gsq-rco/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt (911 tensors, header counts match the rows). README read.
- The RCO GGUF shards are NOT downloaded yet (only README and allocation). Every claim about the RCO bytes below is from the allocation or the README, not from the tensors. Numeric checks are listed at the end.
- Served pack: /mnt/nvme/qwen4-pack/ud-q4_k_xl (index.txt, conversions.json, compat-bf16.json, native_experts.txt, dense.bin read at one offset only).
- Reference graph: /home/Projects/Strata/third_party/llama.cpp (src/models/qwen4exp.cpp, conversion/qwen.py, conversion/qwen4exp.py, gguf-py constants).

## Point 1: Q8_0 hyper-connection tensors refused by the packer

Verdict: TRUE as a description of the packer; PARTLY true as an engine claim. The engine has a Q8_0 HC read, but it is opt-in and cannot reach the fused tensors these files ship.

Why the packer refuses (our tree):
- tools/iq_pack.py:86-96 FORM table: `hc_attn_down/up/inject`, `hc_ffn_down/up/inject` = BF16 (line 89-90); `output_hc_down/up` = BF16 (line 91); `ple_conv1d.weight` = F16 (line 94).
- The fused RCO tensors `blk.N.hc_attn_down_inject.weight` / `hc_ffn_down_inject` are split by split_rows (iq_pack.py:359-398): down = first `low_rank` rows, inject = next `count` rows. The split halves carry the names the FORM table lists, so the error text `blk.0.hc_attn_down.weight is Q8_0, but the engine requires BF16` is produced at iq_pack.py:567-572 (`problems.append(... "engine requires {form}; use --compat-bf16")`).
- Packer rule: a quantized tensor is written as a shape-only GGUF-served row only when `form_of(name)` is None (iq_pack.py:244-245, 463-470, 567-570). Any name with a FORM entry must be FLOAT or be converted with --compat-bf16. No index kind carries Q8_0 data; the only Q8 path is the GGUF-served (shape-only) row.

What the engine reads by default (our tree):
- native_dense.cpp:47-75 `hc_q8_env()`: STRATA_HC_Q8 = 1 turns the Q8 read on. On a CUDA build (not STRATA_USE_HIP) the fallthrough returns false (line ~72-73). Auto-on exists only for gfx12 HIP (line 61-70). So on CUDA the default HC read is BF16.
- native_dense.cpp:597-610 `hc_bf16_view`: returns `w.data` (the pack's BF16) and only uses `w.hc_q8` when set. Without the env, a Q8-only row has no data and cannot be read.
- Native Q8 attach path, native_dense.cpp:449-476: loops over raw GGUF tensor names and requires `hc_q8_name(tensor.name)` (line 79-87, suffixes `.hc_attn_down.weight` etc.). The fused GGUF name `blk.N.hc_attn_down_inject.weight` does not end with `.hc_attn_down.weight`, so the Q8 native attach never matches a fused file. pieces_of (native_dense.cpp:182-203) splits only `.attn_qkv_gate.weight` (kFusedGdnSuffix, line 149), not the HC pair. So the native Q8 HC read cannot be reached for Unsloth or RCO files as they are laid out.
- add_hc_skip (native_dense.cpp:586-596) drops hc down/up rows from the pack when the Q8 read is on, so turning the env on without the attach would leave them missing.
- weights.cpp:525-545 `load_hc_q8`: quantizes BF16 pack rows to Q8 at load, only when the env is on. It requires BF16 source rows of whole 32-blocks.

What the served Unsloth pack did (read from the pack):
- Unsloth's HC tensors are also fused Q8_0: conversions.json / compat-bf16.json list `blk.0.hc_attn_down.weight` with `source_type Q8_0`, `split_of blk.0.hc_attn_down_inject.weight`, converted to BF16 with `--compat-bf16`, `exact false`, `max_abs_err 0.0009765625`. Same for hc_attn_inject, hc_ffn_down, hc_ffn_inject, ssm_alpha/beta (from fused ssm_beta_alpha).
- index.txt: `blk.0.hc_attn_down.weight 0 4 ...` (kind 4 = BF16 in dense.bin). So the SERVED model reads HC as BF16 values that were rounded from Q8_0. It does not read Q8_0 natively. The served engine does not "already read Q8_0 HC" for this file.
- compat-bf16.json header: source is the Unsloth UD-Q4_K_XL shard 1, rounding nearest-even.

Effects: the BF16 conversion is lossy by about 1e-3 on the blk.0 down matrix (max abs). Q8_0 to BF16 never recovers anything; the Q8_0 bits are exact, the BF16 copy is rounded. The Q8 read reproduces the file's own values exactly (plus the Q8 read's own arithmetic), so it is the more faithful path, but it changes answers slightly and was only measured on gfx12.

Native fix needed:
1. Packer (small): for a Q8_0 source of an HC split half, do not require BF16. Write it as a GGUF-served row (form None for this source type), with a byte-range split (Q8_0 rows are whole 34-byte blocks, so row slicing is a byte range, the same as the fused GDN split). The `inject` half (Q8_0 in both files) needs the same treatment, since native_dense.cpp:453-455 keeps inject rows as BF16 by design.
2. Engine (medium): add the hc split to pieces_of (native_dense.cpp:182-203) and match hc_q8_name on the piece names, so the Q8 attach sees `blk.N.hc_attn_down.weight` from the fused tensor.
3. Decide the default: the current CUDA default is BF16. Making Q8 the default changes numbers slightly and needs a quality A/B (the project rule is one leg per test, measured against the BF16 default). Leave the BF16 path available as the fallback.
Effort: medium (packer ~20-40 lines, engine split + attach ~50-100 lines, plus a parity test). Not a conversion-free route on CUDA until step 3 lands.

PLE conv (blk.1.ple_conv1d.weight): BF16 in the RCO allocation.
- Packer: FORM says F16 (iq_pack.py:94). convert() for a non-F32 source with --compat-bf16 rounds to F16 with numpy nearest-even (f16_values, iq_pack.py:143-152, refuses overflow beyond 65504) and writes index kind 5 (iq_pack.py:275-281). The "index kind 3" in the issue applies only to F32 sources (kind 3 = F32 narrowed by the loader, iq_pack.py:272-277). So the issue's kind number is wrong for a BF16 source; the packer writes kind 5.
- Engine: generate.cpp:5469-5481 accepts only kind F16InF32 (3) or a 2-byte Verbatim F16 (kind 0 with code_bits 0) and refuses others. Kind 5 is accepted: weights.cpp:214-217 maps index kinds 4 and 5 to Bf16InF32 / F16InF32 with raw16 set, and generate.cpp:5469-5481 accepts F16InF32.
- Lossless? BF16 to F16 is exact for every nonzero BF16 value with |x| >= 2^-17 (about 7.6e-6) up to 65504. F16 subnormals have spacing 2^-24, and BF16 has 8 significant bits, so anything at or above 2^-17 lands on the 2^-24 grid. Nonzero values below 2^-17 can lose low bits, and values below about 2^-25 flush to zero. So the conversion is lossless only if the RCO tensor has no nonzero magnitudes below ~7.6e-6. This must be measured on the real tensor.
- Served Unsloth comparison: its ple_conv1d is already F16 in the pack (index kind 5, no conversion record in conversions.json). Its 32,768 values hold 1,189 nonzero F16-subnormal values (below 6.1e-5), so small values are common in this tensor family. This shows the subnormal range is populated, not whether the RCO BF16 values are lossless.
- Native BF16 PLE conv would need the PLE conv kernel (src/kernels/cuda/ple.cu, around line 148) and the generate.cpp:5469-5481 gate to accept a BF16 conv; not a packer-only change.

## Point 2: attn_qkv_gate row order

Verdict: the UNVERIFIED warning is TRUE in our tree (iq_pack.py:351-356 and printed at 487 and 557). The reading below settles what the REFERENCE graph and the converters do. It does NOT settle the RCO file's bytes: no writer of the fused name `attn_qkv_gate` exists in our tree or in the reference, so the RCO file's row order cannot be proven from code.

Reference graph (Strata/third_party/llama.cpp):
- src/models/qwen4exp.cpp:230-231: `wqkv = create_tensor(LLM_TENSOR_ATTN_QKV, {n_embd, key_dim*2 + value_dim})`; `wqkv_gate = create_tensor(LLM_TENSOR_ATTN_GATE, {n_embd, value_dim})`. The graph reads two separate tensors, `attn_qkv` and `attn_gate`. There is no fused `attn_qkv_gate` name in the graph.
- src/models/qwen4exp.cpp:460-474 build_qkvz: `qkv_mixed = build_lora_mm(wqkv, input)`; `z = build_lora_mm(wqkv_gate, input)`.
- src/models/qwen4exp.cpp:~931-946: the conv output is split by views on one channel axis: q at offset 0 (head_k_dim * num_k_heads channels), k at offset head_k_dim*num_k_heads elements, v at offset row_size(2*head_k_dim*num_k_heads). So the qkv rows are contiguous [q | k | v], each block over all heads.
- gguf-py constants: ATTN_QKV -> "blk.{bid}.attn_qkv" (constants.py:1436), ATTN_GATE -> "blk.{bid}.attn_gate" (constants.py:1443). No `attn_qkv_gate` anywhere.

Converter (Strata/third_party/llama.cpp):
- conversion/qwen.py:404-424, `if "in_proj_qkvz.weight" in name:`. Comment: "original order: [q, k, v, z] * head_count / corrected order: [q * head_count, k * head_count, v * head_count, z * head_count]". Code: `data_torch.view(-1, num_k_heads, sum(split_arg_list_qkvz))`, then `torch.split` into q, k, v, z, each flattened over heads, then `qkv = torch.cat([q, k, v], dim=-1)`, and `yield ... ATTN_QKV` with qkv, and `yield ... ATTN_GATE` with z.
- So the converter's output is: attn_qkv rows = contiguous [q|k|v]; attn_gate = z. The raw HF in_proj_qkvz is per-k-head interleaved [q_h, k_h, v_h, z_h] for each key head h, and the converter reorders it before writing. This is the reference for the contiguous hypothesis.
- conversion/qwen4exp.py contains no attn_qkv_gate or in_proj rule of its own (grep for qkv/gate returns nothing relevant).

Our tree's split (iq_pack.py:359-377, 375-377):
```
if suffix == "attn_qkv_gate.weight":
    inner = get("ssm.inner_size")
    qkv = 2 * get("ssm.group_count") * get("ssm.state_size") + inner
    return [("attn_qkv.weight", list(range(0, qkv))), ("attn_gate.weight", list(range(qkv, qkv + inner)))]
```
This is contiguous [qkv | gate], with widths from the file's metadata. It matches the reference's contiguous q|k|v plus separate gate, so the packer's split is the converter's ORDER if the fused tensor was written as attn_qkv followed by attn_gate. The interleaved alternative (raw HF per-k-head) has the same widths and would need a per-head gather. The packer comment (lines 40-46) states the same.

The native GGUF path also splits contiguously: native_dense.cpp:182-203 pieces_of, `out.push_back(Piece{prefix + ".attn_qkv.weight", 0, qkv_rows, 0})` and `.attn_gate.weight` at `qkv_rows`. So the engine's native path for a fused file also assumes contiguous. That is the same assumption, not independent evidence.

Does the SERVED Unsloth model depend on this split? No.
- The served pack has no fused GDN tensor: native_experts.txt:692-693 lists `blk.0.attn_qkv.weight` and `blk.0.attn_gate.weight` as separate GGUF-served rows (row widths 2048 in, 8192 and 4096 out, consistent with the reference widths). `grep attn_qkv_gate` in index.txt and native_experts.txt returns 0 lines. conversions.json has no split of attn_qkv_gate (its splits are hc_* and ssm_beta_alpha only).
- So the served answers are evidence for the Unsloth file's split-free attn_qkv / attn_gate (what the converter writes), not for the RCO file's fused layout.

Is the RCO layout settled?
- Reading settles: the reference graph consumes contiguous [q|k|v] and a separate gate, and the converter writes contiguous. Any file produced by this converter from a split would use the contiguous order.
- Not settled: whether ISTA's fused attn_qkv_gate tensor was written from the converter output (contiguous) or from raw HF in_proj_qkvz (per-k-head interleaved). No writer of the fused name exists in our tree, and the RCO README does not describe the row order. The allocation names it `attn_qkv_gate` per layer (30 layers, the GDN layers).
- Numeric check needed (not possible yet): once shard 1 of the RCO GGUF is present, dequantize rows of blk.0.attn_qkv_gate and compare with the Unsloth attn_qkv rows (dequantize the same layer; the two quants come from the same base weights). Under the contiguous hypothesis, RCO row i matches Unsloth attn_qkv row i (cosine near 1 apart from quant noise). Under the interleaved hypothesis, rows map by the per-head permutation, so the cosine is low for the contiguous match and high for the permuted one. Also check attn_gate rows the same way. This is one tensor, a few rows, cheap, read-only.

## Point 4: BF16 attention K/V

Verdict: TRUE in our tree.
- RCO allocation: `attn_k.weight` BF16 on layers 3,7,11,...,39 (10 layers, 3 + 4k) and `attn_v.weight` BF16 on the same 10 layers. Layer 40 (MTP) is Q4_K for both. attn_q/attn_output are IQ4_XS/Q4_K/Q5_K/Q6_K.
- Also BF16 in the RCO file: indexer.k_proj and indexer.q_proj on layers 3..39 and 40 (11 each), ssm_beta_alpha on the 30 GDN layers, ple_key/ple_value/ple_conv1d (layer 1), token_embd, output_hc_down/up.
- The native verify gate: src/core/verify.cpp:932-937 `native_of()` returns false with "verify: <name> is not served natively (run with --native)" when `w->native_data == nullptr`. verify.cpp:5035-5036 requires native_of for attn_q, attn_k, attn_v, attn_output in the QSA block. So a BF16 K or V fails there, which matches the user's error text.
- native_data is set only for types in native_mmvq_supported (native_dense.cpp:221, 266, 387, 405; native_mmvq.cu:2831-2836): 2,6,7,8,11,12,13,14,16,17,18,20,21,22,23,29,42 (and 20 IQ4_NL). BF16 (30), F32 (0) and F16 (1) are NOT in the list. So a BF16 K/V can never get native_data.
- The packer does NOT refuse it: attn_k/attn_v have no FORM entry (iq_pack.py:86-96), and for a FLOAT type `native` is False and it goes to dense.bin as kind 4 (iq_pack.py:244-245, 567-571). So the failure is at run time in verify, not at pack time. The user's packed model would have BF16 K/V in dense.bin that the verify gate never reads.
- The engine already has BF16 GEMV kernels used for the indexer: verify.cpp:5083 (`bf16_gemv_fp32_mmvf_multi` on wiq->data), 5102/5104 (wik->data), 5133/5139. So the BF16 projection path exists.

What serving BF16 K/V natively needs:
- Packer: nothing (kind 4 in dense.bin is already correct).
- verify: at the gate (verify.cpp:5035-5036), accept a BF16 wk/wv (w->data, kind BF16) instead of requiring native_data, and at each K/V projection call site use the existing bf16_gemv_fp32_mmvf(_multi) like the indexer does. I did not enumerate the K/V call sites (grep for native_data in verify.cpp shows call sites for q/gate/ssm, not for K/V by name); that is the remaining work.
- Effort: small to medium (about 2 to 4 call sites plus the gate, plus a parity run). Speed impact small (attn_k is 2048x512 BF16 = 2 MB per layer).

## Point 3 (extra, from issue point 7): expert formats

- The RCO experts use ggml types 16 (IQ2_XXS), 17 (IQ2_XS), 18 (IQ3_XXS), 21 (IQ3_S), 22 (IQ2_S), 29 (IQ1_M) for gate/up/down (allocation).
- Our CUDA expert dispatch list: src/kernels/cuda/iq_kernels.cu:651-653 STRATA_D_FMTS lacks 16, 17, 18, 21, 22, 29 in both variants (the list is 20, 23, 42, 7, 6, 2, 3, 8, 13, 14, 40). The "no GPU kernels" message is at src/program/generate.cpp:4606. So the issue's point 7 is TRUE in our tree. The dense native_mmvq list (native_mmvq.cu:2831-2836) does include 16, 17, 18, 21, 22, 29, so the gap is the expert dispatch list only.

## Type table (RCO allocation, all 911 rows)

Header counts: BF16=78, F32=335, IQ1_M=2, IQ2_S=22, IQ2_XS=9, IQ2_XXS=11, IQ3_S=66, IQ3_XXS=10, IQ4_XS=20, Q4_K=31, Q5_K=37, Q6_K=10, Q8_0=280 (sums to 911).

| Role | Types seen | Layers |
|---|---|---|
| token_embd | BF16 | - |
| output.weight | Q6_K | - |
| output_hc_down / output_hc_up | BF16 | - |
| output_hc_norm | F32 | - |
| attn_q | IQ4_XS / Q4_K / Q5_K | IQ4_XS 3,7,27,31,35,39; Q4_K 11,40; Q5_K 15,19,23 |
| attn_k | BF16 / Q4_K | BF16 3,7,...,39 (10); Q4_K 40 |
| attn_v | BF16 / Q4_K | BF16 3,7,...,39 (10); Q4_K 40 |
| attn_output | Q4_K / Q5_K / Q6_K | Q4_K 7,27,35,39,40; Q5_K 3,11,23,31; Q6_K 15,19 |
| attn_q_norm, attn_k_norm | F32 | 3,7,...,39, 40 |
| attn_qkv_gate (fused, GDN) | IQ4_XS / Q4_K / Q5_K | IQ4_XS 1,4,9,29,30,32,33,34,36,37; Q4_K 0,2,5,6,26,38; Q5_K 8,10,12,13,14,16,17,18,20,21,22,24,25,28 (30 layers) |
| ssm_out | IQ4_XS / Q4_K / Q5_K / Q6_K | IQ4_XS 8,28,30,32; Q4_K 2,34,38; Q5_K 1,4,5,10,13,14,16,17,18,20,21,22,26,29,33,37; Q6_K 0,6,9,12,24,25,36 |
| ssm_beta_alpha | BF16 | GDN 30 layers |
| ssm_a, ssm_conv1d, ssm_dt.bias, ssm_norm | F32 | GDN 30 layers |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | Q8_0 / Q4_K | Q8_0 0..39; Q4_K 40 |
| hc_attn_norm, hc_ffn_norm | F32 | 0..40 |
| ffn_gate_inp, ffn_gate_inp_shexp | F32 | 0..40 |
| ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp | Q8_0 / Q4_K | Q8_0 0..39; Q4_K 40 |
| ffn_gate_exps, ffn_up_exps | IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ3_S / Q4_K | IQ1_M 1; IQ2_XXS 0,2,4,9,14; IQ2_XS 5,12,22,26; IQ2_S 3,6,8,10,11,17,18,28,33; IQ3_XXS 13,34,37; IQ3_S 7,15,16,19,20,21,23,24,25,27,29,30,31,32,35,36,38,39; Q4_K 40 |
| ffn_down_exps | IQ2_S / IQ2_XS / IQ2_XXS / IQ3_S / IQ3_XXS / Q4_K | IQ2_S 3,12,28,35; IQ2_XS 2; IQ2_XXS 1; IQ3_S 0,4,5,6,7,9,11,13-25 (except 8,10,12),27,29-34,36,38,39; IQ3_XXS 8,10,26,37; Q4_K 40 |
| indexer.q_proj, indexer.k_proj | BF16 | 3,7,...,39, 40 |
| indexer.q_norm, indexer.k_norm | F32 | 3,7,...,39, 40 |
| ple_conv1d, ple_key, ple_value | BF16 | layer 1 |
| ple_norm_conv, ple_norm_key, ple_norm_query | F32 | layer 1 |
| nextn.eh_proj, nextn.hc_head_down, nextn.hc_head_up | Q4_K | 40 (MTP) |
| nextn.enorm, nextn.hc_head_norm, nextn.hnorm | F32 | 40 (MTP) |

The ffn_down_exps IQ3_S list in the table is exact: 0,4,5,6,7,9,11,13,14,15,16,17,18,19,20,21,22,23,24,25,27,29,30,31,32,33,34,36,38,39 (30 layers).
Note: the MTP block (layer 40) is Q4_K for all its linear tensors, matching issue point 11.

Also: the allocation has no attn_norm, post_attention_norm, or attn_qkv (non-fused) rows. The fused name is used throughout.

## Numeric checks still needed (cannot run until shard 1 is present)

1. Point 2: dequantize blk.0.attn_qkv_gate rows and compare to the Unsloth blk.0.attn_qkv / attn_gate rows (cosine per row; contiguous vs per-k-head permutation). Decides the layout.
2. Point 1: measure min nonzero |x| of blk.1.ple_conv1d in the RCO BF16 tensor (exact F16 conversion needs >= 7.6e-6) and the max |x| (<= 65504).
3. Point 1: check that the fused hc_*_down_inject Q8_0 blocks slice cleanly by rows (34-byte blocks, row = ne0/32 blocks), as the planned fix assumes.

## Summary

- Point 1: TRUE (packer refuses; iq_pack.py:86-96, 567-572). Engine Q8 HC read exists but is opt-in (native_dense.cpp:47-75) and does not attach to fused HC names (native_dense.cpp:449-476, 182-203). Served Unsloth pack rounds HC Q8_0 to BF16 (compat-bf16.json). Native fix: medium effort; no new index kind needed. PLE conv: BF16 to F16 is lossless only above ~7.6e-6 in magnitude; check needed; the issue's "index kind 3" is wrong for a BF16 source (kind 5).
- Point 2: the UNVERIFIED warning is TRUE in our tree (iq_pack.py:351-356). The reference graph and converter write contiguous [q|k|v] plus separate gate (qwen4exp.cpp:230-231, 460-474, ~931-946; conversion/qwen.py:404-424). No writer of the fused attn_qkv_gate name exists in our tree or the reference, so the RCO layout is not settled by code. The served Unsloth model does not depend on this split (it has separate attn_qkv / attn_gate). Settling needs a numeric check on the RCO shard.
- Point 4: TRUE (verify.cpp:932-937, 5035-5036; native_mmvq.cu:2831-2836 excludes BF16). The packer does not refuse it; it fails at verify. Native serving needs a verify-side BF16 K/V projection using the existing bf16 GEMV kernels (small to medium).
- Extra (issue point 7): TRUE; iq_kernels.cu:651-653 lacks types 16, 17, 18, 21, 22, 29 for expert dispatch.
