# Format x path matrix: MAIN (geo-main af4971b06) vs Q4 (geo-map, e7de63f2f code)

Status: read-only. Nothing built, run, committed or pushed. Code read from both trees with grep/sed and `git diff e7de63f2f af4971b06` (the "-" side is Q4 content absent from MAIN, the "+" side is MAIN-only).
Trees: MAIN = /home/Projects/Strata-geo-main (HEAD af4971b06, branch geo-main). Q4 = /home/Projects/Strata-geo-map (HEAD 3a417651d; src/include/tools = e7de63f2f).
Companion reading: docs/RCO-GSQ-file.md, docs/geometry-map/rco-point-3-formats.md.

Type ids (ggml): F32 0, F16 1, Q4_0 2, Q4_1 3, Q5_0 6, Q5_1 7, Q8_0 8, Q4_K 12, Q5_K 13, Q6_K 14, IQ4_NL 20, IQ2_XXS 16, IQ2_XS 17, IQ2_S 22, IQ3_XXS 18, IQ3_S 21, IQ4_XS 23, IQ1_M 29, Q2_0 42, NVFP4 40, BF16 30.

Build default that matters: CMakeLists.txt:83 `STRATA_Q6K_EXPERTS` is ON in both trees, so the `#ifdef STRATA_Q6K_EXPERTS` branch of the expert lists is the default build (Q6_K in both the GU and D lists). `STRATA_MMQ_KQUANTS` is ON (CMakeLists.txt:79). `STRATA_ORCA_Q4KS_MMQ` (Q5_0 MMQ) is OFF.

## 1. Closed type lists (identical in both trees; only line numbers differ)

| list | MAIN file:line | Q4 file:line | contents (default build) |
|---|---|---|---|
| STRATA_GU_FMTS (grouped gate/up, GPU decode) | src/kernels/cuda/iq_kernels.cu:645 (flag branch) / 647 | same lines 645 / 647 | 16 17 18 21 22 23 29 42 12 13 14 6 2 3 8 40 |
| STRATA_D_FMTS (grouped down, GPU decode) | iq_kernels.cu:651 / 653 | same 651 / 653 | 20 23 42 7 6 2 3 8 13 14 40 |
| STRATA_MMVQ_FMTS (grouped multi-column, GPU) | iq_kernels.cu:655 | 655 | 16 17 18 20 21 22 23 29 42 12 13 7 6 2 3 8 40 |
| is_iq() | iq_kernels.cu:2559 | 2559 | 16 17 18 20 21 22 23 29 42 11 12 13 14 7 6 2 3 8 40 |
| gu_qk / d_qk (zero = refused) | iq_kernels.cu:2568 / 2576 | 2568 / 2576 | from the two lists above |
| native_expert_supported | iq_kernels.cu:3579 | iq_kernels.cu:3612 | gu_qk>0 && d_qk>0 && is_iq both && n_embd%qg==0 && n_ff%qd==0 && n_embd%256==0 && (n_ff*n_embd)%256==0 |
| native_mmvq_supported (dense) | src/kernels/cuda/native_mmvq.cu:2831 | 2831 | 2 6 7 8 11 12 13 14 20 23 42 16 17 18 21 22 29 |
| CPU iq512_supported | src/kernels/cpu/native_expert.cpp:41 | 41 | 16 17 18 21 22 |
| CPU iq256_supported | native_expert.cpp:45 | 45 | 16 17 18 21 22 23 |
| CPU kq256_supported (opt-in STRATA_KQ256) | native_expert.cpp:49 | 49 | 12 7 8 |
| CPU iq128_down_supported | src/kernels/cpu/iq_avx1.cpp:404 | 404 | 20 42 |
| MMQ supported() | src/prefill/moe_mmq.cu:257 | src/prefill/moe_mmq.cu:258 | Q2_0 IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS Q8_0 always; Q4_K Q5_K Q5_1 Q6_K only if kq_ok(); NVFP4 if nvfp4_mode()!=FP16 (non-HIP); Q5_0 only with STRATA_ORCA_Q4KS_MMQ (OFF) |
| kq_ok() | moe_mmq.cu:30 | moe_mmq.cu:31 | runtime env STRATA_MMQ_KQ=1, or kq::available() when STRATA_KQ_DSO |
| fused gate/up covered (native prompt) | src/prefill/moe_fused_iq.cu:1328 | :1408 | IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS; Q2_0 only on Turing (dev_info().t75) |
| fused down covered | moe_fused_iq.cu:1338 | :1418 | Q2_0, IQ4_NL (HIP-only extra Q5_1/Q8_0) |
| fused Qwen4 K-quant gate/up | (absent) | moe_fused_iq.cu:1261 | Q4_K Q5_K Q6_K (opt-in, Qwen4 shape 2048/512, device flag ok4) |
| fused Qwen4 K-quant down | (absent) | moe_fused_iq.cu:1262 | Q4_K Q5_K Q6_K Q5_1 Q8_0 |
| native_q4_supported (the Qwen4 pair gate) | (absent) | moe_fused_iq.cu:~1480-1492 | q4 pair AND dev_info().ok4 |
| FP16 fallback call sites | src/prefill/prefill.cpp:6057 / 6060 | prefill.cpp:6254 / 6257 | iq_dequant_gu_f16 / iq_dequant_f16 (both accept any is_iq type, iq_kernels.cu:3531/3565 MAIN, 3564/3598 Q4) |
| PLE (n-gram) type list | src/kernels/ngram.cpp:167-180 | ngram.cpp:189-202 | IQ4_NL, Q5_0, F8_E4M3 (I8), Q5_1, Q8_0, Q4_0, BF16 |
| BLOCK_GEOMETRY (packer) | tools/gguf_reader.py:39 | 39 | identical table (IQ1_M 256/56, IQ2_XXS 256/66, IQ2_XS 256/74, IQ2_S 256/82, IQ3_XXS 256/98, IQ3_S 256/110, IQ4_XS 256/136, IQ4_NL 32/18, Q2_0 64/18, NVFP4 64/36, Q4_K 256/144, Q8_0 32/34 ...) |
| packer FORM | tools/iq_pack.py:73 | :87 | identical content: hc_* / output_hc_* / ssm_alpha/beta / indexer / ple_key / ple_value BF16; ple_conv1d F16; norms F32 |

Geometry: Q4 adds a second geometry (include/strata/core/geometry.hpp, Qwen4 = 40 trunk layers, 2048 wide, 256 experts / top 8, GDN 32 value heads, fused GDN name). MAIN geometry.hpp has only Qwen3.8 (no Qwen4 entry, no 2048/512 native shape: MAIN kNativeShapes has one entry, moe_fused_iq.cu:80 region).

## 2. Matrix (both trees unless a cell says otherwise)

Legend: Y = the type is in the closed list and the code path exists (runs); N = refused (where) or not in the list; U = unverified (fallback or path not traced to a run). Nothing was run; "Y" means code-level.

| type | expert GU GPU decode | expert D GPU decode | expert GPU prompt (fused / MMQ / FP16) | expert CPU (gate-up / down) | dense proj (decode, verify, prefill) | HC read | PLE table | MTP drafter |
|---|---|---|---|---|---|---|---|---|
| F32 | N (not in list) | N | N | N | not native_mmvq: BF16/F32 path (project_bf16 layer.cpp:102; bf16_proj). verify refuses (native_of verify.cpp:896 MAIN / 932 Q4) | norms only (F32) | N | norms only, U |
| F16 | N | N | N | N | not native_mmvq: F16 path U | ple_conv1d only (F16) | N | N |
| BF16 | N | N | N | N | not native_mmvq. verify refuses attn_k/attn_v (not native; eligible() suffix list, native_mmvq gate native_dense.cpp:177 MAIN / 221 Q4) | default HC read (BF16) | Y (BF16 entry of kPleFormats: MAIN ngram.cpp:167-180 block, Q4 189-202 block) | N (drafter dense needs Q8_0) |
| Q8_0 | Y (GU list 8) | Y (D list 8) | Y: MMQ always; fused N (not in covered list) | gate/up fb (kq256 opt-in only); down fb | Y native_mmvq (8); verify Y | Y: HC Q8 path (native_dense.cpp:444 MAIN / 502 Q4 quantizes BF16 to Q8_0 at load; STRATA_HC_Q8 auto = gfx12 only, off on CUDA) | Y (ngram.cpp:195; 136 B/row at dim 128) | Y dense (mtp_rt_any Q8_0); experts Q8_0 (MAIN: mtp.cpp native gate absent; Q4 native gate mtp.cpp:888) |
| Q4_K | Y (GU 12) | N (refused: generate.cpp:4604-4608 in both) | MMQ only if kq_ok; Q4 also fused gate/up (Qwen4 K-quant, opt-in) | gu fb (kq256 opt-in); down fb | Y native_mmvq (12) | N | N | Q4: N (drafter down refused, mtp.cpp:888); MAIN: no native-blob gate |
| Q5_K | Y (GU 13) | Y (D 13) | MMQ if kq_ok; Q4 fused Q4-only | gu fb; down fb | Y (13) | N | N | N |
| Q6_K | Y (GU 14, flag ON) | Y (D 14, flag ON) | MMQ if kq_ok; fused: Q4 only (MAIN removed T_Q6_K from fused, moe_fused_iq.cu diff) | fb | Y (14) | N | N | N |
| IQ2_XXS | Y | N | fused gate/up Y; down: MMQ Y (fused down N) | gu AVX2+AVX512 (iq256/iq512); down fb | Y (16) | N | N | N (down refused) |
| IQ2_XS | Y | N | as IQ2_XXS | as IQ2_XXS | Y (17) | N | N | N |
| IQ2_S | Y | N | as IQ2_XXS | as IQ2_XXS | Y (22) | N | N | N |
| IQ3_XXS | Y | N | as IQ2_XXS | as IQ2_XXS | Y (18) | N | N | N |
| IQ3_S | Y | N | as IQ2_XXS | as IQ2_XXS | Y (21) | N | N | N |
| IQ1_M (29) | Y (GU 29) | N | fused N, MMQ N, FP16 fallback U (layer-1 gate/up in RCO file) | gu fb (ggml-cpu); down fb | Y native_mmvq (29) | N | N | N |
| IQ4_NL (20) | N (not in GU list) | Y (D 20) | fused down Y (d_covered); fused gate/up N; MMQ Y | gu fb (no AVX list entry); down AVX1 iq128_down Y | Y (20) | N | Y (kPleFormats IQ4_NL entry) | N |
| IQ4_XS (23) | Y (GU 23) | Y (D 23) | fused gate/up Y; MMQ Y | gu AVX2 (iq256) Y; down fb | Y (23) | N | N | N |
| Q2_0 (42) | Y | Y | fused down Y; fused gate/up Turing only; MMQ Y | gu fb; down AVX1 Y | Y (42) | N | N | N |
| NVFP4 (40) | Y (GU 40) | Y (D 40) | MMQ if nvfp4_mode != FP16 (non-HIP) | fb (ggml-cpu) U | N (not in native_mmvq) | N | N | N |

Columns that are "same in both" above include every cell in the rows for Q8_0, IQ-family, IQ4_XS, Q2_0, NVFP4 and F32/F16/BF16. The only cells that differ between the two trees are listed in section 3.

Other types in the code that the matrix does not need (both trees, for reference): Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7) are in GU/D lists (2/3/6 GU, 7 D); Q5_1 is in MMQ and in the Q4 fused down; Q3_K (11) is dense-only.

## 3. Differences between MAIN and Q4 in these paths

Every type list in section 1 is identical. The differences are code paths that exist only in Q4, plus a launch hunk:

1. moe_fused_iq.cu: Q4 has the Qwen4 pair (SH_QWEN4, q4_gu_covered / q4_d_covered, native_q4_supported, T_Q6_K). MAIN has none of it. Effect: MAIN cannot take Q4_K/Q5_K/Q6_K through the fused prompt path; Q4 can (opt-in, device flag).
2. iq_kernels.cu launch hunks: Q4 has `if (xb == 80 && rows == 16)` and `if (hb == 20 && rows == 32)` at the launch site; MAIN has `if (hb == 20)` and `blockIdx.x * 16`. The type lists are unchanged. A fix in the list macros ports as the same line in both files. A fix in these launch branches does not port without re-reading the branch.
3. native_dense.cpp: Q4 eligible() also takes `.attn_qkv_gate.weight` (kFusedGdnSuffix, line 149) and skips blk >= trunk layers (g_trunk_layers, line 153). MAIN has neither. Effect: MAIN never attaches a native projection for the fused GDN tensor.
4. ngram.cpp: Q4 accepts a PLE width that is a multiple of 32 and at most 160 (line ~296-300), and its decoders take dim. MAIN requires shape[0] == PLE_HEAD_DIM (160) at line 252. Effect: MAIN refuses the 128-wide Qwen4 table; Q4 reads it. The type list (7 formats) is identical.
5. mtp.cpp: Q4 has the native-blob drafter gate `native_expert_supported` (line 888). MAIN has no native drafter path (0 hits). Effect: the Q4 drafter refuses a Q4_K down; MAIN does not read a native drafter blob at all.
6. tools/iq_pack.py: Q4 splits the fused qwen4exp tensors (attn_qkv_gate, ssm_beta_alpha, hc_*_down_inject), refuses --keep-nextn (line ~829-840), and has --dry-run. MAIN has no fused split. The FORM table and convert() refusals (`... use --compat-bf16`, MAIN 239-245 / Q4 253-259) are the same content.
7. tools/mtp_rt_any.py: Q4 only. Experts must be Q8_0 (lines 261-262); dense projections are passed through as Q8_0 or quantized (q8_of, lines ~163-168). MAIN has no such tool.
8. fused_gr.cu: Q4 includes fused_gr_body.inc and a second instance gr_q4 (GR_Q8_KC 512, line 33); MAIN has one instance (Qwen3.8 only, GR_Q8_KC 640 for the Q4 instance is line 18 in Q4). The HC Q8 entry points (fused_gr_quantize_q8_0, fused_gr_dequant_q8_0) exist in both.
9. layer.cpp / prefill.cpp / verify.cpp: Q4 uses dims_of(g) and geometry-generic code; MAIN uses constants (e.g. the native router check `n_expert == 512 && k == 10`, layer.cpp; ple_block signature). Changes in these lines do not port as-is.
10. shared_expert.cu: 4 lines differ (not in the expert or dense lists).

Identical in both (empty or no-type-change diffs): native_expert.cpp (CPU format table and AVX dispatch), native_mmvq.cu (dense list), cpu/iq_avx1.cpp (down list), gguf_reader.py BLOCK_GEOMETRY, iq_pack.py FORM table, kPleFormats (7 entries), STRATA_*_FMTS macros, is_iq, gu_qk/d_qk, native_expert_supported body.

## 4. Per-file port notes (a fix written on Q4 into MAIN)

- src/kernels/cuda/iq_kernels.cu: list macros at 645-655 port as the same line (both trees identical). Adding IQ2/IQ3/IQ1 and Q4_K to D (STRATA_D_FMTS, 651 and 653) is a one-line change in each file; the Q4 launch branch (rows==32 at the launch site) is a separate hunk and should be re-checked before porting.
- src/prefill/moe_fused_iq.cu: gu_covered / d_covered port (the function bodies are identical in content). Q4-only (SH_QWEN4, q4_*_covered, native_q4_supported) does not exist in MAIN and must be ported as a set or not at all.
- src/prefill/moe_mmq.cu: supported() (MAIN 257, Q4 258) is identical in content; a change there ports as-is.
- src/kernels/cpu/native_expert.cpp, src/kernels/cuda/native_mmvq.cu, src/kernels/cpu/iq_avx1.cpp: identical; any change ports as-is.
- src/core/native_dense.cpp: eligible() suffix list differs (Q4 adds the fused GDN name and trunk skip). HC Q8 path (hc_q8_env, q8 quantize at load) identical in content; port as-is. A fused-GDN change does not port to MAIN without the qwen4exp split.
- src/kernels/ngram.cpp: kPleFormats identical. A width change (the 160-only check at MAIN 252) is Q4-only logic; port the check, not the type table.
- src/core/mtp.cpp: the native drafter gate (Q4 888) is Q4-only. The dense Q8_0 required list is in both.
- tools/iq_pack.py: FORM and convert refusals port as-is. Fused split and nextn/dry-run are Q4-only.
- tools/gguf_reader.py: BLOCK_GEOMETRY identical; port as-is.
- tools/mtp_rt_any.py: Q4 only; no MAIN counterpart.
- src/prefill/prefill.cpp, src/core/layer.cpp, src/core/verify.cpp: type-independent logic is the same, but line numbers and signatures differ (see item 9); a Q4 hunk here must be re-located, not copied by line.
- include/strata/core/geometry.hpp, src/kernels/cuda/fused_gr.cu: Q4-only Qwen4 geometry and gr_q4 instance. Not portable as type changes.

Not verified by this pass: whether the prefill FP16 fallback is the selected path for IQ1_M on either tree (call-site condition not traced); the CUDA ptx/kernel instances for each type (only the list macros were read); runtime behaviour of any cell.
