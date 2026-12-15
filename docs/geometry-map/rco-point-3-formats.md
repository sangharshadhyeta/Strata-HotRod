# RCO point 3: expert format coverage for Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS

Status: complete (read-only; nothing built, run, or committed). Served tree code is byte-identical to e7de63f2f.

## A. Per-layer allocation (source: /mnt/nvme/models/qwen4-35b-a3b-gsq-rco/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt)

Format of each cell: gate / up / down (routed experts `ffn_{gate,up,down}_exps`). Shared experts (`ffn_{gate,up,down}_shexp`) are Q8_0 in every layer 0-39; the MTP block (blk.40) shared experts and routed experts are Q4_K.

- Layers 0-39 expert types, one type per tensor (GGUF stores one type per tensor, so the type is per layer and per projection, never per expert).
- Layer 40 (MTP): Q4_K / Q4_K / Q4_K (routed and shared). Its other MTP tensors (attn, hc, nextn) are Q4_K or F32 per the file.

| layer | gate | up | down |
|---|---|---|---|
| 0 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 1 | IQ1_M | IQ1_M | IQ2_XXS |
| 2 | IQ2_XXS | IQ2_XXS | IQ2_XS |
| 3 | IQ2_S | IQ2_S | IQ2_S |
| 4 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 5 | IQ2_XS | IQ2_XS | IQ3_S |
| 6 | IQ2_S | IQ2_S | IQ3_S |
| 7 | IQ3_S | IQ3_S | IQ3_S |
| 8 | IQ2_S | IQ2_S | IQ3_XXS |
| 9 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 10 | IQ2_S | IQ2_S | IQ3_XXS |
| 11 | IQ2_S | IQ2_S | IQ3_S |
| 12 | IQ2_XS | IQ2_XS | IQ2_S |
| 13 | IQ3_XXS | IQ3_XXS | IQ3_S |
| 14 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 15 | IQ3_S | IQ3_S | IQ3_S |
| 16 | IQ3_S | IQ3_S | IQ3_S |
| 17 | IQ2_S | IQ2_S | IQ3_S |
| 18 | IQ2_S | IQ2_S | IQ3_S |
| 19 | IQ3_S | IQ3_S | IQ3_S |
| 20 | IQ3_S | IQ3_S | IQ3_S |
| 21 | IQ3_S | IQ3_S | IQ3_S |
| 22 | IQ2_XS | IQ2_XS | IQ3_S |
| 23 | IQ3_S | IQ3_S | IQ3_S |
| 24 | IQ3_S | IQ3_S | IQ3_S |
| 25 | IQ3_S | IQ3_S | IQ3_S |
| 26 | IQ2_XS | IQ2_XS | IQ3_XXS |
| 27 | IQ3_S | IQ3_S | IQ3_S |
| 28 | IQ2_S | IQ2_S | IQ2_S |
| 29 | IQ3_S | IQ3_S | IQ3_S |
| 30 | IQ3_S | IQ3_S | IQ3_S |
| 31 | IQ3_S | IQ3_S | IQ3_S |
| 32 | IQ3_S | IQ3_S | IQ3_S |
| 33 | IQ2_S | IQ2_S | IQ3_S |
| 34 | IQ3_XXS | IQ3_XXS | IQ3_S |
| 35 | IQ3_S | IQ3_S | IQ2_S |
| 36 | IQ3_S | IQ3_S | IQ3_S |
| 37 | IQ3_XXS | IQ3_XXS | IQ3_XXS |
| 38 | IQ3_S | IQ3_S | IQ3_S |
| 39 | IQ3_S | IQ3_S | IQ3_S |
| 40 (MTP) | Q4_K | Q4_K | Q4_K |

Distinct (gate, up, down) combinations: 14 in total over layers 0-40; 13 among layers 0-39 (the 14th is the MTP block's Q4_K/Q4_K/Q4_K). Among the 40 main layers, 17 layers are IQ3_S/IQ3_S/IQ3_S (7, 15, 16, 19, 20, 21, 23, 24, 25, 27, 29, 30, 31, 32, 36, 38, 39 = 17 layers, with the MTP layer making the 14 combos count above). The gate and up types are always equal in every layer; the down type differs in some layers.

Counts of expert tensors in the file: IQ1_M 2, IQ2_S 22, IQ2_XS 9, IQ2_XXS 11, IQ3_S 66, IQ3_XXS 10, Q4_K 3 (the 3 MTP routed tensors). Total 123 expert tensors (40x3 + 3).

Note: the file's own quant-type histogram (BF16 78, F32 335, Q8_0 280, Q4_K 31, Q5_K 37, Q6_K 10, IQ4_XS 20) and the README say the ISTA release uses Q5_K/Q6_K/IQ4_XS on dense tensors; those are not routed experts and are out of scope for this point except where noted.

ggml type ids (verified in /home/Projects/Strata/third_party/llama.cpp/ggml/include/ggml.h:398-431): Q8_0=8, Q4_K=12, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ1_S=19, IQ3_S=21, IQ2_S=22, IQ1_M=29, Q1_0=41.

Down-projection histogram (layers 0-39 plus MTP): IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1, Q4_K 1 (MTP). IQ1_M appears only as gate/up (layer 1), never as down. Gate and up are always the same type within a layer (checked against the table; tools/iq_pack.py:766 requires it).

Shared experts: Q8_0 in layers 0-39, Q4_K in the MTP block. Dense/other tensors are outside this point; note that the sparse-attention `attn_k` and `attn_v` are BF16 in 20 tensors (10 layers), which is the verify-path refusal the public reporter hit (see section D).

Engine shape for this model (include/strata/core/geometry.hpp, Qwen4 geometry): n_embd 2048, n_ff 512, n_expert 256, top-8, 40 layers. The engine's native prompt shape table (src/prefill/moe_fused_iq.cu, kNativeShapes[1] = {2048, 512}) matches. n_embd % 256 == 0 and n_ff % 256 == 0, so the block-alignment checks pass for every format.

## Served-tree check

`git rev-parse` in /home/Projects/Strata-geo-map gives HEAD 88dcb807b (branch geo-map). `git diff e7de63f2f HEAD -- src include tools` is empty, so the code under review is byte-identical to e7de63f2f for those directories. The uncommitted files in docs/geometry-map are the only changes.

## B. Format x path matrix (CUDA build, default flags; file line numbers are the served tree)

Format ids (verified in /home/Projects/Strata/third_party/llama.cpp/ggml/include/ggml.h:398-431): Q4_K=12, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ3_S=21, IQ2_S=22, IQ1_M=29, Q8_0=8.

Legend: yes = supported; NO = refused or missing; "fb" = runs on a generic fallback.

| path (file:line) | IQ1_M 29 | IQ2_XXS 16 | IQ2_XS 17 | IQ2_S 22 | IQ3_XXS 18 | IQ3_S 21 | Q4_K 12 |
|---|---|---|---|---|---|---|---|
| (1) GPU decode grouped, gate/up (iq_kernels.cu:645 STRATA_GU_FMTS, gu_qk 2568) | yes | yes | yes | yes | yes | yes | yes |
| (1) GPU decode grouped, DOWN (iq_kernels.cu:651/653 STRATA_D_FMTS, d_qk 2576) | NO | NO | NO | NO | NO | NO | NO |
| (2) GPU prompt, fused native gate/up (moe_fused_iq.cu:1408 gu_covered) | NO | yes | yes | yes | yes | yes | only STRATA_PF_FUSED_Q4 on shape 2048/512 (1261 q4_gu_covered) |
| (2) GPU prompt, fused native DOWN (moe_fused_iq.cu:1418 d_covered = Q2_0, IQ4_NL only) | NO | NO | NO | NO | NO | NO | opt-in only (1262 q4_d_covered) |
| (2) GPU prompt, MMQ gate/up and down (moe_mmq.cu:258 supported) | NO | yes | yes | yes | yes | yes | yes only if STRATA_MMQ_KQUANTS (CMakeLists.txt:79, default ON) and kq_ok() |
| (2) GPU prompt, FP16 fallback (prefill.cpp:5129, 6254/6257 iq_dequant_gu_f16 / iq_dequant_f16) | fb | (not used: MMQ) | (MMQ) | (MMQ) | (MMQ) | (MMQ) | (MMQ or FP16) |
| (3) verify window GPU (same grouped kernels as (1); native_down_multi_kernel) | gate/up yes, DOWN NO | as (1) | as (1) | as (1) | as (1) | as (1) | as (1) |
| (3) verify window CPU (verify.cpp:2636 native_expert_forward; expert_source.cpp:7481 expert_pool_dispatch_multi) | fb | see (4) | see (4) | see (4) | see (4) | see (4) | see (4) |
| (4) CPU gate/up (native_expert.cpp:197-209; AVX2 iq256_supported 45, AVX512 iq512_supported 41) | fb (ggml-cpu) | AVX2 + AVX512 | AVX2 + AVX512 | AVX2 + AVX512 | AVX2 + AVX512 | AVX2 + AVX512 | fb (ggml-cpu; kq256 only with STRATA_KQ256) |
| (4) CPU DOWN (native_expert.cpp:287 generic ggml vec_dot; iq128_down only 20/42 at iq_avx1.cpp:404) | fb | fb | fb | fb | fb | fb | fb |
| (5) MTP drafter (mtp.cpp:888 native_expert_supported) | n/a | n/a | n/a | n/a | n/a | n/a | gate/up yes, DOWN NO: drafter refused |
| (6) iq_pack.py (any type with BLOCK_GEOMETRY, gate==up type) | yes | yes | yes | yes | yes | yes | yes |
| (6) gguf_reader.py BLOCK_GEOMETRY (gguf_reader.py:39-48) | 256/56 | 256/66 | 256/74 | 256/82 | 256/98 | 256/110 | 256/144 |
| (6) geometry.hpp ggml_block_geometry (geometry.hpp:221-237) | MISSING | MISSING | MISSING | MISSING | MISSING | yes (21) | yes |

Notes on the matrix:
- The CPU row for DOWN is runnable for every format: native_fmt (native_expert.cpp:51) only needs ggml-cpu's vec_dot, which exists for all seven types (IQ1_M: ggml-cpu.c:374 vec_dot = ggml_vec_dot_iq1_m_q8_K; the generic is in ggml-cpu/quants.c:1193). Strata's AVX kernels only cover gate/up (IQ2/IQ3 downs take the generic path, slower but correct by construction).
- Prompt path: the refusal below is decode-only. It does not check prompt kernels; a format absent from fused-native and MMQ falls to the FP16 path (prefill.cpp:5129), which exists for IQ1_M (iq_dequant_gu_f16 and iq_dequant_f16 accept any is_iq type, iq_kernels.cu:2559 is_iq includes 29).
- The "fb" entries for MMQ and FP16 are the ones the IQ2/IQ3 downs use; so the prompt path for this file is runnable for every format except that IQ1_M gate/up of layer 1 goes to the FP16 path (slower, same answer class).

## C. Gaps for this file (what is not runnable today)

1. GPU decode and verify, DOWN projection, all 40 layers: every layer's down is IQ3_S, IQ2_S, IQ3_XXS, IQ2_XS or IQ2_XXS (histogram above), none in STRATA_D_FMTS. The refusal fires at layer 0 (16/21), which is the first layer checked. The MTP block (layer 40) also fails on its Q4_K down (12) because 12 is not in STRATA_D_FMTS either.
   - Native fix: add X(16) X(17) X(18) X(21) X(22) X(29) to both STRATA_D_FMTS definitions (iq_kernels.cu:651 and :653). The dot products are not missing: Fmt<T> exists for every one (iq_kernels.cu:607-621), and Split<T> exists for 16, 17, 18, 21, 22, 29 (iq_kernels.cu:707 onwards), so launch_down<T> (native_down_multi_kernel<T,true>) compiles as a template instance. Q4_K down needs X(12) added, which uses the per-entry native_down_kernel<12> (no Split<12>); Fmt<12> exists.
   - Size: two macro lines plus the STRATA_DOWN switch (iq_kernels.cu:4539) gaining 7 instances (native_down_kernel and the multi kernel per type); compile-time and binary growth, no new math. The real cost is verification: the only grouped parity test (src/kernels/native_grouped_parity.cpp:360-361) loops dt over {20, 23, 42, 7, 8} only, so none of the new down types is checked on GPU. Adding {16, 17, 18, 21, 22, 29, 12} there is a one-line test change, and the random_rows reference already exists per type. Estimate: small code change (under 20 lines), one build, one parity run per type on a GPU box (not run here).
   - The user's local patch (16 17 18 21 22 29 in both STRATA_D_FMTS definitions, 13 Dec 17:13 comment, section 7) matches this for the 40 main layers. It does not add 12, so the MTP block stays refused if the MTP drafter uses the native blob (mtp.cpp:888). The reporter's MTP ran on an extracted Q8_0 copy, so it did not hit this.
2. MTP native (mtp.cpp:888): see 1; the MTP drafter's experts are Q4_K/Q4_K/Q4_K, which the native path only takes for gate/up.
3. IQ1_M (29), layer 1 gate/up only: GPU decode and verify gate/up are covered (1 yes); the prompt path falls to FP16 (the designed fallback per prefill.cpp:1787 and 5129; not run or tested here). No refusal. Size: none needed to run; a native MMQ or fused entry would need a new mmq instance (moe_mmq.cu:258 and moe_mmq_tab) plus a gate in moe_fused_iq.cu; large, and only a speed issue.
4. Downstream of the refusal: even after 1 is fixed, nothing else in this file is refused by the code, as far as the checks above go. The CPU path is fine for every format (CPU-only use would still hit the generate.cpp check because it runs for every native layout).
5. Non-expert gap that the same file triggers (not in the expert list but in point 3's verify path): the 20 attn_k/attn_v BF16 tensors are "not served natively" (verify.cpp:934-935). Native BF16 K/V in verify is not in this point's scope; flagged only.
6. Geometry table: geometry.hpp:221 ggml_block_geometry lacks 16, 17, 18, 22, 23, 29 (and the Q4_0/Q4_1/Q5_0/Q5_1/NVFP4 ids). Its only caller is the strata-load tool (src/core/load_main.cpp:69, hard-coded Qwen4 pair 12/12/13), so it does not block serving this file. Fix if needed: add the seven IQ block sizes from gguf_reader.py:39-48.

## D. The refusal (exact text and location)

src/program/generate.cpp:4604-4608 (served tree), checked for every layer of the native layout before anything is allocated:

    if (!strata::kernels::native_expert_supported(f.gu_type, f.d_type, f.n_embd, f.n_ff)) {
        std::fprintf(stderr, "strata generate: layer %lld's experts are %s/%s (ggml types %d/%d), which this "
                             "engine has no GPU kernels for\n", ...);
        return 1;

Printed text (for layer 0 of this file): "strata generate: layer 0's experts are IQ2_XXS/IQ3_S (ggml types 16/21), which this engine has no GPU kernels for". The predicate native_expert_supported is at src/kernels/cuda/iq_kernels.cu:3612; it needs gu_qk(gu) > 0 (table STRATA_GU_FMTS) and d_qk(d) > 0 (table STRATA_D_FMTS), plus is_iq for both and alignment. Since the down table is the only one missing these types, the message always names the down-side pair in practice.

## Parity tests (existing) and gaps

Existing, with the type ids each one exercises:
- src/kernels/native_grouped_parity.cpp (CUDA grouped decode vs double reference): gate/up {16,17,18,21,22,23,29,42,12,13,8} x down {20,23,42,7,8}. Down IQ and Q4_K never tested; down 13 not tested.
- src/kernels/iq_multi_parity.cpp (CUDA multi-column gate/up vs single column, bitwise): 16,17,18,21,22,29. Its down use is only the Q2_0 (42) bench.
- src/kernels/iq_parity.cpp + tools/iq_fixture.py (dequant and MMVQ dot vs gguf-py, generated fixtures): IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_NL, IQ4_XS. This is the only test that covers all six file formats for dequant+dot, on the host, and it is the reference to reuse.
- src/kernels/mmvq_multi_parity.cpp (12,13,16,18,23), src/kernels/mmvq_il_parity.cpp (12,13,20,23), src/kernels/dequant_s2_parity.cpp (16,18), src/kernels/dequant_wide_parity.cpp (12,13,16,20,23).
- src/kernels/cpu/iq_avx2_parity.cpp (16,17,18,21,22,23), src/kernels/cpu/iq_avx1_parity.cpp (18,20,21,22,23,42), src/kernels/native_expert_parity.cpp (CPU full expert; type pairs from the command line).
- tests/cuda/prefill_mmq_tab_test.cu (MMQ 16,17,18,21,22,23,20), tests/cuda/prefill_fused_iq_test.cpp (fused native gate/up pairs; no IQ1_M pair), tests/cuda/prefill_fused_q4_parity_test.cpp and src/kernels/qwen4_expert_grouped_parity.cpp (Q4_K/Q5_K).

Host reference dequantisers in the tree: include/strata/artifact/dequant.hpp covers Q2_0, Q8_0, Q4_0, Q5_0, Q5_1, IQ4_NL, Q6_K, Q4_K, Q5_K, Q3_K, IQ4_XS only. It has NO IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S or IQ1_M. For those the references are: tools/iq_fixture.py (vendored gguf-py, as iq_parity.cpp uses) and the ggml C reference in /home/Projects/Strata/third_party/llama.cpp/ggml/src/ggml-quants.c (dequantize_row_iq2_xxs 2488, iq3_s 2607, iq1_m 2675).

Formats without a parity test in the matrix sense:
- GPU DOWN for IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M and Q4_K (grouped and multi-column): none. This is the same gap as C.1.
- IQ1_M on CPU (ggml-cpu, no Strata kernel): no Strata parity test; relies on ggml-cpu.
- IQ1_M on the GPU prompt FP16 path (the layer-1 gate/up): no end-to-end test; the dequant is covered by iq_parity only.
- Q4_K down on any path (CUDA grouped, CPU): none in the fixed tests.

## Verdict for the file

- Runnable on the served tree: no. Refused at generate.cpp:4604 on layer 0 and every other layer, and on the MTP block if its experts are native.
- Minimal native fix: add the six IQ down types and Q4_K down to STRATA_D_FMTS (iq_kernels.cu:651 and :653), extend native_grouped_parity.cpp:361, run it; the kernels and dots are templated and already present. Estimate: a small patch, plus compile time, plus one GPU parity run per type (no 8095 needed for the parity binary).
- The user's own patch is that same change minus Q4_K. Numerical correctness is not established by compile or generation; the parity extension above is the check that counts.
