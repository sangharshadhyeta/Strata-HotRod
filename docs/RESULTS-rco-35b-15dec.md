# Qwen4-35B-A3B GSQ-RCO IQ3_XXS on this engine - results of 15 Dec 2026

Model folder: `/mnt/nvme/models/qwen4-35b-a3b-gsq-rco/` (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF). Raw outputs: `step0.txt` (same folder), job tmp `rco_pack.log`,
`rco_pack_dry.txt`, `rco_qkv_check.txt`. Plain-mode download (`HF_HUB_DISABLE_XET=1`) after the xet mode lost its partials on a full disk.

## Files and checksums (all match the published sha256)
| file | bytes | sha256 |
| --- | --- | --- |
| Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf | 15,537,914,144 | 6c9edd5e...a0b033 |
| ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf (shard 2) | 21,760,487,616 | 537fac73...67ba0e |
| mmproj-Qwen4-35B-A3B-BF16.gguf | 902,822,048 | 93d26db1...3d69a |
Shard 2 is linked as `...-00002-of-00002.gguf`.

## Headers (gguf-py, header only)
- File 1: architecture qwen4exp, split.no 0, split.count 2, split.tensors.count 912, 911 tensors, block_count 41 (blk.40 = nextn block, 30 tensors), no per_layer_token_embd.
- Shard 2: split.no 1, split.count 2, split.tensors.count 912, ONE tensor `per_layer_token_embd.weight` [128, 160003584] Q8_0.
=> the n-gram file carries its own split keys; 911 + 1 = 912. The "bare table shard" tolerance (branch geo-rco-ple `84081be15`) is NOT needed for this file; not merged.

## Row order of the fused tensors (qkv_order_check.py --fused-vs-fused, RCO vs the served Unsloth file, layers 0,1,4,9,19,29,38, 512 rows)
Every tensor: SAME ORDER. attn_qkv_gate: identity cosine 0.9945-0.9959, shuffled control 0.0019-0.0068; ssm_beta_alpha: 0.9680 (layer 0), 0.9843 (layer 1), 1.0000 (others), control 0.057-0.164;
hc_attn_down_inject and hc_ffn_down_inject: 0.9999-1.0000, control 0.010-0.042. The packer's contiguous split is the order the file uses (relative to the Unsloth file, which serves correctly).

## Pack (tools/iq_pack.py --hc-q8 --compat-bf16, branch geo-rco; /mnt/nvme/qwen4-rco-pack/pack)
4 s, 1.6 GB: 901 tensors, 411 served natively (the Q8_0 hyper-connection tensors included), experts 11.28 GiB read from the GGUF through native_experts.txt, nextn block skipped (30 tensors, 464 MiB);
conversions.json: 81 tensors converted (80 exact, 1 rounded, max |err| 2.98e-08): the one rounded tensor is blk.1.ple_conv1d.weight (BF16 -> F16). The reporter's workaround needed 241 rounded conversions (max 0.0156).
Without --compat-bf16 the packer refuses blk.1.ple_conv1d.weight ("engine reads F16").

## Vision (agent a94b, branch geo-rco-vision `f9fc4d4b6`; nothing compiled or run)
Cause by reading: llama's loader opens every split file named by file 1, even for a vocab-only load, and the helper silences llama's log. With our real shard 2 (proper keys) the helper may open it unchanged.
Kept: `vocab-only.gguf` (10,948,200 bytes, 65 KV pairs identical to file 1 minus the split keys, 0 tensors; verified with gguf-py) and the clearer error line; the helper needs a rebuild to use either.

## Scores in the exact regime (quant_quality run, 4,995 positions of 5 texts, learners/stand-ins off, expert-cache 1; reference = the Unsloth 35B's run of the same texts, PPL 6.372)
| pack | top-1 agreement | KL | KL p99 | PPL |
| --- | --- | --- | --- | --- |
| `pack` (--hc-q8 --compat-bf16: native Q8_0 hyper-connection) | 1.54% | 3.52 | 8.51 | 416,348 (garbage) |
| `pack_hcbf16` (--compat-bf16 only: hyper-connection tensors converted to BF16, 241 tensors rounded, max |err| 0.0156) | **86.67%** | 0.164 | 2.27 | **6.224** |
Both RCO runs of the first pack were bit-identical (a deterministic fault, not noise).
**Finding:** the RCO file runs correctly in our engine on the BF16-converted hyper-connection path: PPL 6.224 against 6.372 for the Unsloth Q4_K_XL (the GSQ-RCO build is slightly better, as the model card says), 86.7% top-1 agreement. The NATIVE Q8_0 hyper-connection path (F3, `--hc-q8`) produces garbage: F3 is broken and is NOT to be merged as it stands (the draft-block correction `d1e65593e` fixed a start-up refusal only). Cause not yet found; candidates: the engine's Q8 read for the fused down/inject halves (hc_q8_env / hc_bf16_view path), the row split of hc_*_down_inject, or layer ordering. The reporter's workaround (conversion) is exactly the working path; the max error 0.0156 is a relative 2^-8 rounding of BF16, and the measured PPL shows it costs nothing visible.
NOTE: with --expert-cache 1 the experts of this run are computed on the CPU (decode expert cache hit rate 0.0%), so the GPU expert kernels of F1 were NOT exercised by these scores; and the attention K/V BF16 path (F2) was (the pack stores K/V as the file has them).

## The 80 discovery questions (serving regime: stand-ins etc. as the Unsloth baseline; `pack_hcbf16`; no draft head; 17:00, `qdh_panel/results-rco_35b.jsonl`)
**78 of 80 right, the same two as the Unsloth baseline (b58): d001 (34 in both: the known ambiguity) and d018 (cut at 6,000 tokens in both).** The RCO prints the answer as `**ANSWER: x**` (bold) in six cases (d012, d044, d047, d053, d057, d066): an exact-string check missed them; read by hand all six are right. Total completion tokens 30,352 (median 202) against 27,205 (median 186) for the Unsloth: about 12% more, within run-to-run spread of this regime. Speed without a draft head: 65-70 tok/s (lookup drafts accepted 45-55%); decode expert cache hit rate 99.3-99.8% (the 11.3 GB of experts nearly all sit in VRAM: the GPU expert kernels, F1 included, did the decode).

## Draft head on the RCO file (10 discovery questions per arm, serving regime, 17:07-17:09)
| arm | head | tok/s | drafts accepted | per position (first three) |
| --- | --- | --- | --- | --- |
| A | the head we have for the Unsloth model (mtp-rt, Q8_0 experts, no indexer) | 117.0 | 2004 of 2329 (86%) | 79-96% |
| B | the file's own head converted by tools/mtp_rt_any.py (`mtp-rt-own`: Q4_K experts, indexer, conversions max rel err about 0.3%) | 111.9 | 2055 of 2302 (89%) | 82-100% |
Both work on the RCO model and are in the Unsloth's range (89-97% per position, 100-139 tok/s); B accepts slightly more and runs slightly slower (Q4_K experts + indexer); 10 questions per arm: the difference is inside noise. Wrong drafts cannot change answers (verified by the full model).

## Merge into qwen4-load (17:25, F3 excluded)
qwen4-load = e7de63f2f + geo-rco-dfmt (F1) + geo-rco-kvbf16 (F2) + geo-rco-mtp (F4 converter) + geo-rco-misc (error text, port) + these results + the setup-menu entry (not installable yet). F3 (native Q8_0 hyper-connection, `--hc-q8`) is NOT in it: with STRATA_HC_Q8=1 set the scores are bit-for-bit the same garbage (PPL 416,348.851), so the engine decides by the pack and the native read is at fault. Build of the merged tree: 0 errors. Exact-regime scorer with the merged binary: the RCO pack (pack_hcbf16) reproduces the geo-rco build's run byte for byte, and the Unsloth 35B reproduces its earlier exact run (router/fd1/run_base.tsv) byte for byte: the merge changes nothing that already worked.

## Not yet done on this file
F3 (native Q8_0 hyper-connection) debugging; F1 parity on this file against the CPU experts (same texts, GPU vs CPU: the exact-regime scores used CPU experts); setup-menu entry; `--spec >= 2` reference mode; vision (helper rebuild + test); a longer draft-head comparison; re-validation of everything fitted on the Unsloth file.
