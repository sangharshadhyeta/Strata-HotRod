# RCO GGUF builds: per-tensor formats (ISTA-DASLab)

Date of reading: 2026-12-15. Not committed.

## Method

- Exact allocation text was fetched with `curl` straight into `awk` (stdout only, nothing saved to disk). Every role/type tally below comes from that exact text, not from model summaries.
- The local file `/mnt/nvme/models/qwen4-35b-a3b-gsq-rco/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt` (924 lines, 911 tensors) was read in full. Its web copy is byte-identical (`diff` gave 0 differing lines).
- Model cards were read with WebFetch. Those are model-generated summaries, not verbatim text. Only the card facts (bpw, sizes, shard names, layer and expert counts) are taken from them.
- No model weights were downloaded. Only small text files were read.

## URLs read

Qwen4-35B-A3B repo (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`):
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/main
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/main/tensor-allocation
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/README.md
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ2_S.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt (also read through WebFetch)

48-layer repo (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`):
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/tensor-allocation
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/main/IQ3_S
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/README.md
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.rco-allocation.txt
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/main/tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.rco-allocation.txt

Coder variant (`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`):
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/tree/main (top level only)
- https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF/resolve/main/README.md

Search used to find the 48-layer repo: https://huggingface.co/ISTA-DASLab (via WebSearch, which returned the repo URLs above).

## Build inventory

### A. Qwen4-35B-A3B (40 layers + MTP block blk.40, 256 experts per layer per card, 4 builds)

| Build | bpw (card) | Size (card) | GGUF shard 1 | Allocation file |
|---|---|---|---|---|
| IQ2_S | 2.75 | 13.39 GB | Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf | tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ2_S.rco-allocation.txt |
| Q2_K_XL | 3.00 | 14.46 GB | Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf | tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-Q2_K_XL.rco-allocation.txt |
| IQ3_XXS | 3.25 | 15.54 GB | Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt |
| IQ3_S | 3.50 | 16.61 GB | Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf | tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_S.rco-allocation.txt |

Shared: `ngram/` (n-gram table, BF16 41 GB or Q8_0 21.76 GB per card), `mmproj-Qwen4-35B-A3B-BF16.gguf`. The `-00002-of-00002` shards were not listed on the page.

Note: the owner's "four builds" is confirmed. The card's "IQ3_XXS" label matches its 3.25 bpw.

### B. Qwen3.8-Flash-Next (48 layers, 512 routed experts, 10 active, 4 builds)

| Build | bpw (card) | Size (card) | Shard 1 folder | Allocation file |
|---|---|---|---|---|
| Q2_0 | 2.40 | 66.4 GB | Q2_0/ | tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.rco-allocation.txt |
| IQ2_XS | 2.50 | 68.0 GB | IQ2_XS/ | tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.rco-allocation.txt |
| IQ3_XXS | 3.00 | 75.8 GB | IQ3_XXS/ | tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.rco-allocation.txt |
| IQ3_S | 3.50 | 83.6 GB | IQ3_S/ | tensor-allocation/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.rco-allocation.txt |

Shard 2 of each build holds the per-layer n-gram table (`per_layer_token_embd`, 51.2B params, IQ4_NL at 4.5 bpw in every build, 28.8 GB). It is not in the allocation files. Shared mmproj: `mmproj-Qwen3.8-Flash-Next-BF16.gguf`.

### C. Coder variant (Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF): not an allocation-file build

- One build, labelled IQ1_M on the card. Retained weights at 3.5 bpw, 1.89 bpw over the original transformer. 256 experts per layer, 48 layers.
- Shards: `IQ1_M/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf` (29.6 GB, resident) and `...-00002-of-00002.gguf` (28.8 GB, n-gram table).
- No `.rco-allocation.txt` is named on the card, and no `tensor-allocation/` contents were visible. **Not read.** Its per-tensor types are unknown.

## Per-build tables (exact tallies; "xN" = number of tensors with that type)

### A1. 35B IQ3_XXS (local file == web file, byte-identical)

| Role | Types |
|---|---|
| ffn_gate_exps (41 L: 0-39 + MTP 40) | IQ3_S x18, IQ2_S x9, IQ2_XXS x5, IQ2_XS x4, IQ3_XXS x3, IQ1_M x1, Q4_K x1 (L40) |
| ffn_up_exps | same counts and per-layer types as gate |
| ffn_down_exps | IQ3_S x30, IQ3_XXS x4, IQ2_S x4, IQ2_XS x1, IQ2_XXS x1, Q4_K x1 (L40) |
| ffn_gate/up/down_shexp | Q8_0 x40, Q4_K x1 (L40) |
| attn_q (11 attn L) | IQ4_XS x6, Q5_K x3, Q4_K x2 (incl. L40 Q4_K) |
| attn_k | **BF16 x10**, Q4_K x1 (L40) |
| attn_v | **BF16 x10**, Q4_K x1 (L40) |
| attn_output | Q5_K x4, Q4_K x5, Q6_K x2 |
| attn_qkv_gate (30 SSM L) | Q5_K x14, IQ4_XS x10, Q4_K x6 |
| ssm_out (30) | Q5_K x16, Q6_K x7, IQ4_XS x4, Q4_K x3 |
| ssm_beta_alpha (30) | **BF16 x30** |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | **Q8_0 x40**, Q4_K x1 (L40) |
| hc_attn_norm, hc_ffn_norm | F32 x41 |
| ffn_gate_inp, ffn_gate_inp_shexp (router) | F32 x41 |
| indexer k_proj, q_proj (11) / norms | BF16 x11 / F32 x11 |
| ple (L1) | ple_conv1d, ple_key, ple_value BF16; norms F32 |
| nextn (L40) | eh_proj, hc_head_down, hc_head_up Q4_K; enorm, hnorm, hc_head_norm F32 |
| token_embd | BF16 |
| output.weight | Q6_K |
| output_hc_down / output_hc_up / output_hc_norm | BF16 / BF16 / F32 |
| ssm_a, ssm_conv1d, ssm_dt, ssm_norm (30) | F32 |

Down, per layer (MTP L40 last): `0=IQ3_S 1=IQ2_XXS 2=IQ2_XS 3=IQ2_S 4=IQ3_S 5=IQ3_S 6=IQ3_S 7=IQ3_S 8=IQ3_XXS 9=IQ3_S 10=IQ3_XXS 11=IQ3_S 12=IQ2_S 13=IQ3_S 14=IQ3_S 15=IQ3_S 16=IQ3_S 17=IQ3_S 18=IQ3_S 19=IQ3_S 20=IQ3_S 21=IQ3_S 22=IQ3_S 23=IQ3_S 24=IQ3_S 25=IQ3_S 26=IQ3_XXS 27=IQ3_S 28=IQ2_S 29=IQ3_S 30=IQ3_S 31=IQ3_S 32=IQ3_S 33=IQ3_S 34=IQ3_S 35=IQ2_S 36=IQ3_S 37=IQ3_XXS 38=IQ3_S 39=IQ3_S 40=Q4_K`

### A2. 35B IQ3_S

| Role | Types |
|---|---|
| ffn_gate_exps | IQ3_S x27, IQ3_XXS x7, IQ2_S x2, IQ2_XXS x2, IQ1_M x1, IQ2_XS x1, Q4_K x1 (L40) |
| ffn_up_exps | IQ3_S x27, IQ3_XXS x7, IQ2_S x2, IQ2_XXS x2, IQ2_XS x1, IQ1_M x1, Q4_K x1 (L40) |
| ffn_down_exps | IQ3_S x37, IQ3_XXS x2, IQ2_S x1, Q4_K x1 (L40) |
| shexp gate/up/down | Q8_0 x40, Q4_K x1 (L40) |
| attn_q (11) | Q5_K x5, Q4_K x3, IQ4_XS x2, Q6_K x1 |
| attn_k | **BF16 x10**, Q4_K x1 |
| attn_v | **BF16 x10**, Q4_K x1 |
| attn_output (11) | Q8_0 x3, Q5_K x2, Q6_K x2, Q4_K x3, IQ4_XS x1 |
| attn_qkv_gate (30) | Q5_K x17, Q4_K x4, IQ4_XS x6, Q6_K x3 |
| ssm_out (30) | Q5_K x15, Q6_K x7, Q8_0 x3, Q4_K x4, IQ4_XS x1 |
| ssm_beta_alpha (30) | **BF16 x30** |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | **Q8_0 x40**, Q4_K x1 (L40) |
| hc norms / router / ssm misc / indexer / ple / nextn / token_embd / output_hc | as A1 (token_embd BF16, output **Q6_K**) |

Down, per layer: `0=IQ3_S 1=IQ3_S 2=IQ2_S 3=IQ3_S 4=IQ3_S 5=IQ3_S 6=IQ3_S 7=IQ3_S 8=IQ3_S 9=IQ3_S 10=IQ3_S 11=IQ3_S 12=IQ3_S 13=IQ3_S 14=IQ3_S 15=IQ3_XXS 16=IQ3_S 17=IQ3_S 18=IQ3_S 19=IQ3_S 20=IQ3_S 21=IQ3_S 22=IQ3_S 23=IQ3_S 24=IQ3_S 25=IQ3_S 26=IQ3_S 27=IQ3_S 28=IQ3_S 29=IQ3_S 30=IQ3_S 31=IQ3_S 32=IQ3_S 33=IQ3_S 34=IQ3_S 35=IQ3_XXS 36=IQ3_S 37=IQ3_S 38=IQ3_S 39=IQ3_S 40=Q4_K`

### A3. 35B Q2_K_XL

| Role | Types |
|---|---|
| ffn_gate_exps | IQ2_S x11, IQ3_S x10, IQ2_XS x8, IQ2_XXS x9, IQ1_S x1, IQ3_XXS x1, Q4_K x1 (L40) |
| ffn_up_exps | IQ2_S x11, IQ3_S x10, IQ2_XS x8, IQ2_XXS x9, IQ1_S x1, IQ3_XXS x1, Q4_K x1 (L40) |
| ffn_down_exps | IQ3_S x24, IQ2_S x6, IQ3_XXS x3, IQ2_XXS x3, IQ2_XS x3, IQ1_S x1, Q4_K x1 (L40) |
| shexp gate/up/down | Q8_0 x40, Q4_K x1 (L40) |
| attn_q (11) | IQ4_XS x7, Q4_K x2, Q5_K x2 |
| attn_k | **BF16 x10**, Q4_K x1 |
| attn_v | **BF16 x10**, Q4_K x1 |
| attn_output (11) | Q4_K x4, Q5_K x3, Q6_K x2, IQ4_XS x2 |
| attn_qkv_gate (30) | IQ4_XS x18, Q5_K x7, Q4_K x5 |
| ssm_out (30) | Q5_K x17, IQ4_XS x7, Q4_K x6 |
| ssm_beta_alpha (30) | **BF16 x30** |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | **Q8_0 x40**, Q4_K x1 (L40) |
| rest | as A1 (token_embd BF16, output **Q6_K**) |

Down, per layer: `0=IQ3_S 1=IQ2_XXS 2=IQ2_XXS 3=IQ2_S 4=IQ3_XXS 5=IQ2_S 6=IQ3_S 7=IQ3_S 8=IQ3_S 9=IQ3_S 10=IQ3_S 11=IQ2_S 12=IQ1_S 13=IQ2_XS 14=IQ3_S 15=IQ3_S 16=IQ3_S 17=IQ3_S 18=IQ3_S 19=IQ3_S 20=IQ2_S 21=IQ2_XXS 22=IQ3_S 23=IQ3_S 24=IQ3_S 25=IQ3_S 26=IQ3_S 27=IQ3_S 28=IQ3_XXS 29=IQ3_S 30=IQ3_S 31=IQ3_S 32=IQ3_S 33=IQ3_S 34=IQ2_S 35=IQ3_XXS 36=IQ2_XS 37=IQ2_XS 38=IQ2_S 39=IQ3_S 40=Q4_K`

### A4. 35B IQ2_S

| Role | Types |
|---|---|
| ffn_gate_exps | IQ2_XXS x15, IQ2_XS x9, IQ3_S x7, IQ1_M x3, IQ1_S x3, IQ2_S x3, Q4_K x1 (L40) |
| ffn_up_exps | same counts as gate |
| ffn_down_exps | IQ3_S x16, IQ2_XS x10, IQ2_S x9, IQ2_XXS x3, IQ3_XXS x2, Q4_K x1 (L40) |
| shexp gate/up/down | Q8_0 x40, Q4_K x1 (L40) |
| attn_q (11) | IQ4_XS x6, Q5_K x2, Q4_K x3 |
| attn_k | **BF16 x10**, Q4_K x1 |
| attn_v | **BF16 x10**, Q4_K x1 |
| attn_output (11) | IQ4_XS x4, Q4_K x3, Q5_K x2, Q6_K x2 |
| attn_qkv_gate (30) | IQ4_XS x18, Q5_K x7, Q4_K x5 |
| ssm_out (30) | Q5_K x12, Q4_K x10, IQ4_XS x8 |
| ssm_beta_alpha (30) | **BF16 x30** |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | **Q8_0 x40**, Q4_K x1 (L40) |
| rest | as A1 (token_embd BF16, output **Q5_K**) |

Down, per layer: `0=IQ2_XS 1=IQ2_XXS 2=IQ2_XXS 3=IQ3_S 4=IQ2_S 5=IQ2_XXS 6=IQ2_XS 7=IQ2_XS 8=IQ3_S 9=IQ2_XS 10=IQ3_S 11=IQ2_XS 12=IQ2_S 13=IQ2_XS 14=IQ2_S 15=IQ3_S 16=IQ2_XS 17=IQ3_S 18=IQ2_S 19=IQ3_S 20=IQ3_S 21=IQ3_S 22=IQ2_XS 23=IQ2_S 24=IQ3_S 25=IQ3_S 26=IQ3_XXS 27=IQ2_XS 28=IQ2_S 29=IQ3_S 30=IQ3_S 31=IQ2_S 32=IQ3_XXS 33=IQ3_S 34=IQ2_S 35=IQ3_S 36=IQ2_XS 37=IQ3_S 38=IQ2_S 39=IQ3_S 40=Q4_K`

Gate and up per-layer type lists are identical to each other in all four 35B builds.

### B1. 48L IQ3_XXS (layers 0-47; no MTP block)

| Role | Types |
|---|---|
| ffn_gate_exps (48) | IQ2_S x10, IQ2_XS x10, IQ3_S x13, IQ2_XXS x9, IQ3_XXS x6 |
| ffn_up_exps (48) | same counts as gate |
| ffn_down_exps (48) | **Q2_0 x30**, IQ4_NL x18 (IQ4_NL on layers 0,2,4,28-32,34,35,37-39,42-44,46,47) |
| ffn_gate_shexp (48) | IQ4_XS x21, Q4_K x12, IQ3_S x13, Q6_K x1, Q5_K x1 |
| ffn_up_shexp (48) | IQ3_S x27, Q4_K x7, IQ4_XS x10, Q6_K x3, Q5_K x1 |
| ffn_down_shexp (48) | IQ4_NL x40, Q2_0 x8 |
| attn_q (12) | Q6_K x4, IQ4_XS x4, Q4_K x3, IQ3_S x1 |
| attn_k (12) | Q6_K x6, Q4_K x2, IQ4_XS x2, Q5_K x1, IQ3_S x1 |
| attn_v (12) | Q6_K x9, IQ4_XS x2, Q4_K x1 |
| attn_output (12) | Q6_K x10, Q4_K x1, Q5_K x1 |
| attn_qkv (36) | Q6_K x14, IQ4_XS x11, Q4_K x8, Q5_K x3 |
| attn_gate (36) | IQ4_XS x11, IQ3_S x10, Q6_K x5, Q4_K x7, Q5_K x3 |
| ssm_out (36) | Q6_K x19, IQ4_XS x6, Q4_K x4, Q5_K x4, IQ3_S x3 |
| ssm_alpha, ssm_beta (36 each) | **BF16 x36** each |
| hc_attn_down, hc_attn_inject, hc_attn_up, hc_ffn_down, hc_ffn_inject, hc_ffn_up (48) | **BF16 x48** each |
| hc_attn_norm, hc_ffn_norm | F32 x48 |
| ffn_gate_inp, ffn_gate_inp_shexp (router) | **BF16 x48** each |
| indexer (12) | k_proj, q_proj BF16; norms F32 |
| ple (L1) | ple_conv1d **F16**, ple_key BF16, ple_value BF16; norms F32 |
| token_embd | IQ3_S |
| output.weight | Q5_K |

Down, per layer: `0=IQ4_NL 1=Q2_0 2=IQ4_NL 3=Q2_0 4=IQ4_NL 5=Q2_0 6=Q2_0 7=Q2_0 8=Q2_0 9=Q2_0 10=Q2_0 11=Q2_0 12=Q2_0 13=Q2_0 14=Q2_0 15=Q2_0 16=Q2_0 17=Q2_0 18=Q2_0 19=Q2_0 20=Q2_0 21=Q2_0 22=Q2_0 23=Q2_0 24=Q2_0 25=Q2_0 26=Q2_0 27=Q2_0 28=IQ4_NL 29=IQ4_NL 30=IQ4_NL 31=IQ4_NL 32=IQ4_NL 33=Q2_0 34=IQ4_NL 35=IQ4_NL 36=Q2_0 37=IQ4_NL 38=IQ4_NL 39=IQ4_NL 40=Q2_0 41=Q2_0 42=IQ4_NL 43=IQ4_NL 44=IQ4_NL 45=Q2_0 46=IQ4_NL 47=IQ4_NL`

### B2. 48L IQ2_XS

| Role | Types |
|---|---|
| ffn_gate_exps (48) | IQ2_S x34, IQ2_XXS x11, IQ1_M x3 |
| ffn_up_exps (48) | same as gate |
| ffn_down_exps (48) | **Q2_0 x48** |
| ffn_gate_shexp (48) | IQ4_XS x31, Q6_K x8, IQ3_S x9 |
| ffn_up_shexp (48) | IQ4_XS x26, IQ3_S x14, Q6_K x8 |
| ffn_down_shexp (48) | IQ4_NL x36, Q8_0 x7, Q2_0 x5 |
| attn_q (12) | IQ4_XS x11, IQ3_S x1 |
| attn_k (12) | IQ4_XS x8, Q6_K x3, IQ3_S x1 |
| attn_v (12) | IQ4_XS x7, Q6_K x5 |
| attn_output (12) | IQ4_XS x10, Q6_K x1, IQ3_S x1 |
| attn_qkv (36) | IQ4_XS x35, IQ3_S x1 |
| attn_gate (36) | IQ4_XS x22, IQ3_S x11, Q6_K x3 |
| ssm_out (36) | IQ4_XS x29, IQ3_S x6, Q6_K x1 |
| ssm_alpha, ssm_beta | **BF16 x36** each |
| hc_* (six projections) | **BF16 x48** each; norms F32 x48 |
| router (gate, shexp) | **BF16 x48** each |
| indexer (12) | BF16 proj; F32 norms |
| ple (L1) | ple_conv1d **F16**, ple_key BF16, ple_value BF16 |
| token_embd | IQ4_XS |
| output.weight | IQ4_XS |

### B3. 48L IQ3_S

| Role | Types |
|---|---|
| ffn_gate_exps (48) | IQ2_S x20, IQ3_XXS x17, IQ3_S x10, IQ4_XS x1 |
| ffn_up_exps (48) | same as gate |
| ffn_down_exps (48) | **IQ4_NL x39**, Q2_0 x9 |
| ffn_gate_shexp (48) | Q4_K x16, Q6_K x13, IQ4_XS x15, Q5_K x4 |
| ffn_up_shexp (48) | Q4_K x14, Q6_K x13, IQ4_XS x13, Q5_K x8 |
| ffn_down_shexp (48) | IQ4_NL x47, Q8_0 x1 |
| attn_q (12) | Q6_K x5, Q5_K x3, IQ4_XS x3, Q4_K x1 |
| attn_k (12) | Q6_K x11, IQ4_XS x1 |
| attn_v (12) | Q6_K x10, Q5_K x2 |
| attn_output (12) | Q6_K x11, Q4_K x1 |
| attn_qkv (36) | Q6_K x22, Q5_K x10, Q4_K x2, IQ4_XS x2 |
| attn_gate (36) | Q6_K x14, Q4_K x10, IQ4_XS x8, Q5_K x4 |
| ssm_out (36) | Q6_K x29, Q5_K x4, Q4_K x3 |
| ssm_alpha, ssm_beta | **BF16 x36** each |
| hc_* (six projections) | **BF16 x48** each; norms F32 |
| router (gate, shexp) | **BF16 x48** each |
| indexer (12) | BF16 proj; F32 norms |
| ple (L1) | ple_conv1d **F16**, ple_key BF16, ple_value BF16 |
| token_embd | IQ4_XS |
| output.weight | Q6_K |

Down, per layer: `0=IQ4_NL 1=Q2_0 2=IQ4_NL 3=IQ4_NL 4=IQ4_NL 5=IQ4_NL 6=IQ4_NL 7=IQ4_NL 8=Q2_0 9=IQ4_NL 10=Q2_0 11=IQ4_NL 12=Q2_0 13=Q2_0 14=IQ4_NL 15=IQ4_NL 16=IQ4_NL 17=IQ4_NL 18=IQ4_NL 19=IQ4_NL 20=Q2_0 21=Q2_0 22=IQ4_NL 23=IQ4_NL 24=IQ4_NL 25=IQ4_NL 26=IQ4_NL 27=IQ4_NL 28=IQ4_NL 29=IQ4_NL 30=Q2_0 31=IQ4_NL 32=IQ4_NL 33=IQ4_NL 34=IQ4_NL 35=IQ4_NL 36=Q2_0 37=IQ4_NL 38=IQ4_NL 39=IQ4_NL 40=IQ4_NL 41=IQ4_NL 42=IQ4_NL 43=IQ4_NL 44=IQ4_NL 45=IQ4_NL 46=IQ4_NL 47=IQ4_NL`

### B4. 48L Q2_0

| Role | Types |
|---|---|
| ffn_gate_exps (48) | **Q2_0 x48** |
| ffn_up_exps (48) | **Q2_0 x48** |
| ffn_down_exps (48) | **Q2_0 x48** |
| ffn_gate_shexp (48) | Q2_0 x21, Q3_K x13, IQ4_XS x6, Q4_K x6, Q6_K x1, Q5_K x1 |
| ffn_up_shexp (48) | Q3_K x21, Q2_0 x13, Q4_K x6, IQ4_XS x5, Q5_K x2, Q6_K x1 |
| ffn_down_shexp (48) | Q4_0 x16, Q2_0 x16, Q5_0 x7, IQ4_NL x7, Q8_0 x2 |
| attn_q (12) | Q3_K x6, IQ4_XS x4, Q2_0 x2 |
| attn_k (12) | Q3_K x3, IQ4_XS x4, Q4_K x2, Q5_K x2, Q6_K x1 |
| attn_v (12) | Q5_K x3, Q6_K x3, Q4_K x2, IQ4_XS x3, Q3_K x1 |
| attn_output (12) | Q4_K x4, Q5_K x4, Q6_K x4 |
| attn_qkv (36) | Q3_K x18, IQ4_XS x13, Q4_K x4, Q2_0 x1 |
| attn_gate (36) | Q3_K x25, IQ4_XS x4, Q2_0 x4, Q4_K x3 |
| ssm_out (36) | Q4_K x11, IQ4_XS x17, Q3_K x3, Q5_K x3, Q6_K x2 |
| ssm_alpha, ssm_beta | **BF16 x36** each |
| hc_* (six projections) | **BF16 x48** each; norms F32 |
| router (gate, shexp) | **BF16 x48** each |
| indexer (12) | BF16 proj; F32 norms |
| ple (L1) | ple_conv1d **F16**, ple_key **Q2_0**, ple_value BF16 |
| token_embd | Q3_K |
| output.weight | Q5_K |

## Union over all eight builds: (role, type) pairs

Expert projections use one per-layer type for each of gate, up and down. The union is over the per-layer values.

| Role | Union of types | Flags |
|---|---|---|
| ffn_gate_exps / ffn_up_exps (35B) | IQ1_M, IQ1_S, IQ2_XXS, IQ2_S, IQ2_XS, IQ3_XXS, IQ3_S, Q4_K | Q4_K on L40 (MTP) only |
| ffn_gate_exps / ffn_up_exps (48L) | IQ1_M, IQ2_XS, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0 | **Q2_0 not in the list** |
| ffn_down_exps (35B) | IQ1_S, IQ2_XS, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, Q4_K | **IQ types on down** (6 IQ types); Q4_K on L40 |
| ffn_down_exps (48L) | Q2_0, IQ4_NL | **IQ type on down** (IQ4_NL); **Q2_0 not in the list** |
| shexp gate / up (35B) | Q8_0, Q4_K | Q4_K on L40 only |
| shexp gate / up (48L) | IQ3_S, IQ4_XS, Q6_K, Q5_K, Q4_K, Q3_K, Q2_0 | **Q2_0 not in the list** |
| shexp down (35B) | Q8_0, Q4_K | Q8_0 on all 40 layers |
| shexp down (48L) | IQ4_NL, Q8_0, Q4_0, Q5_0, Q2_0 | IQ4_NL on down; **Q2_0 not in the list** |
| attn_q | Q4_K, Q5_K, Q6_K, IQ4_XS (35B); Q2_0, Q3_K, IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K (48L) | Q2_0 not in the list |
| attn_k | **BF16** (35B only), Q4_K, Q3_K, Q5_K, Q6_K, IQ3_S, IQ4_XS | **BF16 on attn_k (35B)**; 48L uses the quant ladder instead |
| attn_v | **BF16** (35B only), Q4_K, Q3_K, Q5_K, Q6_K, IQ4_XS | **BF16 on attn_v (35B)** |
| attn_output | Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 (35B); IQ3_S, IQ4_XS, Q4_K, Q5_K, Q6_K (48L) | none beyond list |
| attn_qkv_gate (35B) / attn_qkv (48L) | Q4_K, Q5_K, Q6_K, IQ4_XS; Q3_K, IQ3_S, Q2_0 (48L) | Q2_0 not in the list (48L) |
| attn_gate (48L) | IQ3_S, IQ4_XS, Q6_K, Q5_K, Q4_K, Q3_K, Q2_0 | Q2_0 not in the list |
| ssm_out | Q4_K, Q5_K, Q6_K, IQ4_XS, Q8_0 (35B); IQ3_S, IQ4_XS, Q6_K, Q4_K, Q5_K, Q3_K (48L) | Q8_0 on ssm_out (35B IQ3_S) |
| ssm_beta_alpha (35B) / ssm_alpha, ssm_beta (48L) | BF16 | **BF16 on a projection, every build** |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up (35B) | **Q8_0**, Q4_K (L40) | **Q8_0 hyper-connection** |
| hc_attn_down, hc_attn_inject, hc_attn_up, hc_ffn_down, hc_ffn_inject, hc_ffn_up (48L) | **BF16** | **BF16 hyper-connection** (48L; not Q8_0) |
| hc_*_norm | F32 | none |
| ffn_gate_inp, ffn_gate_inp_shexp (router) | F32 (35B); **BF16** (48L) | **BF16 router** (48L) |
| token_embd | BF16 (35B); IQ4_XS, IQ3_S, Q3_K (48L) | **Quantized embedding** (48L) |
| output.weight | Q6_K, Q5_K (35B); IQ4_XS, Q6_K, Q5_K (48L) | IQ4_XS on output (48L IQ2_XS) |
| output_hc_down / output_hc_up | BF16 | BF16 (both families) |
| output_hc_norm | F32 | none |
| indexer k_proj / q_proj | BF16 | BF16 projection (both families) |
| indexer k_norm / q_norm | F32 | none |
| ple_conv1d | BF16 (35B); **F16** (48L) | F16 on 48L |
| ple_key, ple_value | BF16 (both); **Q2_0** on ple_key in the 48L Q2_0 build | **Q2_0 not in the list** |
| ple norms | F32 | none |
| nextn (35B MTP only) | Q4_K (eh_proj, hc_head_down, hc_head_up); F32 norms | none |
| ssm_a, ssm_conv1d, ssm_dt, ssm_norm | F32 | none |
| per_layer_token_embd (n-gram) | not in the 48L allocation files (shard 2, IQ4_NL per card); 35B ngram/ folder is BF16 or Q8_0 per card | not in an allocation file |

### Union of all types that appear anywhere

F32, F16, BF16, Q2_0, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL.

Not in the requested list: **Q2_0** only (48L builds, 202 tensors in the Q2_0 build). Q3_K, Q4_0, Q5_0, F16 and IQ4_NL are in the list. No NVFP4, MXFP4 or TQ types appear.

## Flags summary

1. **BF16 projections (35B):** attn_k and attn_v (BF16 on 10 of the 11 attention layers in every build; L40 is Q4_K), and ssm_beta_alpha (BF16 on all 30 SSM layers in every build).
2. **BF16 projections (48L):** ssm_alpha and ssm_beta (all 36 SSM layers, every build), all six hc_* projections (all 48 layers, every build), router ffn_gate_inp and ffn_gate_inp_shexp (every build).
3. **Q8_0 hyper-connection (35B only):** hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up at Q8_0 on layers 0-39 in every build. The 48L builds use BF16 for the same role.
4. **IQ types on the down projection:** 35B ffn_down_exps uses IQ1_S, IQ2_XS, IQ2_S, IQ2_XXS, IQ3_XXS and IQ3_S in every build. 48L ffn_down_exps and ffn_down_shexp use IQ4_NL (IQ3_S build: 39 layers; IQ3_XXS build: 18 layers; IQ2_XS and Q2_0 builds: 0 expert layers). Down projections get more bits than gate/up in the 35B builds.
5. **Q2_0 (not in the list):** all three expert projections in the Q2_0 build, plus shared-expert, attention and SSM tensors in the 48L builds, and ple_key.
6. **Name differences between families (for a loader):** 35B uses fused `attn_qkv_gate` and `ssm_beta_alpha`, with `hc_attn_down_inject`, `hc_ffn_down_inject`. 48L uses split `attn_gate`/`attn_qkv` and `ssm_alpha`/`ssm_beta`, with `hc_attn_inject`, `hc_ffn_inject` and no `_inject` suffix on the down names.
7. **Other 48L differences:** token_embd quantized (IQ4_XS / IQ3_S / Q3_K), ple_conv1d F16, no nextn/MTP block.

## Read failures

- Coder variant (`Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF`): no allocation file named or visible; its IQ1_M build's per-tensor types are **not known**.
- All eight allocation files that the two main repos list were read exactly. The 35B IQ3_XXS file was also checked against the local copy.
- Not read: the GGUF shards themselves (none downloaded, by instruction) and the second shards (their tensors are not in the allocation files; shard 2 holds only the n-gram table per the card).
