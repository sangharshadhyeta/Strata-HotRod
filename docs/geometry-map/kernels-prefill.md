# Geometry map: kernels and prefill

Scope: `src/kernels/` (incl. `cuda/`, `cpu/`), `include/strata/kernels/`, `src/prefill/`, `include/strata/prefill/`.
Read-only map. Shapes: A = Qwen3.8 (`kCompiledGeometry`: n_embd 2560, n_ff 640, hc 4, hc_lr 320, 512 experts / top-10, 48 value heads, conv 10240, 12 q per kv head, head_dim 256, KV heads 2). B = Qwen4-35B (`kQwen4Geometry`: 2048, 512, 4, 256, 256 experts / top-8, 32 value heads, conv 8192, 8 q per kv head, head_dim 256, KV heads 2).

Failure modes: **SILENT** = wrong output, no message; **OOB** = out-of-bounds read/write; **EXIT** = `std::exit(1)` after a message; **THROW** = `std::invalid_argument` (clean if the caller does not catch-and-continue); **REFUSE** = error string returned to the loader; **GUARDED** = the path is not taken for a third shape (checked upstream); **FALLBACK** = a generic path runs (correct, slower); **UNSURE** = not resolved.

## 0. Summary

Tables and row counts (IDs are stable and can be grepped):

| section | rows | what they are |
|---|---|---|
| 1 | 5 (S1-S5) | silent wrong or out-of-bounds if reached. S1 is reached by both shapes today and is safe only because both shapes are 2 KV heads x 256. S2, S3, S5 have reachability that was not fully traced. S4 is debug-env only. |
| 2 | 19 (X1-X19) | clean exits, throws or refusals for a third shape (correct behaviour). |
| 3 | 17 (D1-D17) | per-shape instance dispatch sites, with what a third shape gets. |
| 4 | 23 (M1-M23) | compile-time maxima and fixed-size arrays, with the guard or the overflow. |
| 5 | 5 (H1-H5) | streams fixed at 4 (hc). All refused or asserted, none silent. |
| 6 | 24 (L1-L24) | classified geometry literals that carry meaning; 5 default-argument rows (A-D1..A-D5). |

Failure modes over the rows, as I read them: silently wrong if reached: S1, S2, S3, S5 (4 rows, two are unresolved on reachability); exit, throw or refuse: X1-X19 and the loader gate (about 20); guarded so a third shape does not reach the literal: about 15 rows (G-tagged in section 6, D6, D7, D10, L8-L13, L14); generic fallback: D8, D11, D12, D14, D15, M3, M17; performance selectors only: L19-L21. Class counts are not reported as exact numbers because several rows carry two classes (for example a stride that is also a model size).

Headline (the things that can go wrong silently with a third shape):
1. `kv_append_kernel` (prefill KV append) hard-codes 2 KV heads and head_dim 256 (`src/prefill/kernels.cu:2582`). Both models pass, a third shape does not. Its caller has no guard beyond the loader's N/LR/hc/K gate.
2. `s2_expert_grouped.cu` is H=2560 / FF=640 with no run-time shape argument. Safe only if the callers gate it to the canonical Q2_0 pack (not verified).
3. `fused_gr` defaults to the Qwen3.8 instance until `fused_gr_select` runs, and the selection is process-wide.
4. Default arguments in `include/strata/prefill/kernels.hpp` are Qwen3.8 sizes (2560, 320, 10240, 48, 640, k=10, n_head=24, head_dim=256). All prefill.cpp call sites I read pass explicit values, so the defaults are latent only.
5. `native_flash_attn` and `native_ple_postops` are shape-gated by throw, which is clean.

## 1. SILENT / OOB rows (read first)

| ID | file:line | fragment | class | failure for a third shape | what a shape-driven version needs |
|---|---|---|---|---|---|
| S1 [S] | `src/prefill/kernels.cu:2574-2582` (kernel `kv_append_kernel`), launch `:2852` `<<<dim3(T, 2, 8), 64>>>` | `const float x = (is_v ? V : K)[t * 512 + kvh * 256 + d];`; `row = (page * 2 + kvh) * page_size + ...`; `row_id = ((pos / page_size) * 2 + kvh) ...` | STRIDE (n_head_kv 2 x head_dim 256 = 512), ONE MODEL'S SIZE (both shapes have 2 KV heads and head_dim 256) | SILENT wrong KV rows or OOB when n_head_kv != 2 or head_dim != 256. Callers `src/prefill/prefill.cpp:2505, 3837, 3843, 4692, 4706` pass no kv-head or head-dim. The loader gate (`prefill.cpp:1953-1961`) checks only N, LR, hc, K. (The non-prefill `qsa.cu:716-735` `kv_append` is shape-driven: `kv_heads`, `head_dim` arguments, and is clean.) | pass `n_head_kv`, `head_dim` in; grid from them; or refuse at load with the key name. |
| S2 [S, UNSURE reach] | `src/kernels/cuda/s2_expert_grouped.cu:39-41` (`H = 2560`, `FF = 640`, `static_assert` against `kCompiledGeometry` at `:41`); entries `moe_hit_grouped_s2` `:613`, `moe_hit_grouped_s2_dev` `:717`, `moe_hit_grouped_s2_multi` `:754`, `moe_grouped_s2` `:1182`, `moe_hit_grouped_s2_cpu_order` `:1243` | no n_embd / n_ff argument; scratch sizing `moe_hit_grouped_scratch_bytes` `:602` does take them | ONE MODEL'S SIZE | SILENT if reached by a non-canonical shape: 2560-wide rows read from another pack. Callers: `src/core/session.cpp`, `remote_experts.cpp`, `peer_experts.cpp`, `mtp.cpp`, `verify.cpp`, `expert_source.cpp` (comment near `:8286`: "the canonical Q2_0 blob"). Whether every call is behind the canonical-pack gate was NOT verified (other agents' scope). | an n_embd / n_ff argument checked against the pack, or a refusal at the entry points. |
| S3 [S, UNSURE reach] | `src/kernels/cuda/fused_gr.cu:46` `int g_fused_gr_instance = 0;`, `:49-58` `fused_gr_select`, `:66` `GR_PICK` | default instance 0 (Qwen3.8) | INSTANCE SELECTOR, process-wide | SILENT: any `fused_gr_read*` that runs before `fused_gr_select` (or for a second model in-process with another shape) uses Qwen3.8's instance. The only selector call is `src/program/generate.cpp:5322`. `fused_gr_supported` (`src/core/layer.cpp:1604, 1742`, `verify.cpp:3667, 4615`) is checked before use in the callers I could see; the path that runs without `select` was not traced. | select per model (an object), not a process global; or fail if `g_fused_gr_instance` is unset. |
| S4 [S, debug env only] | `src/prefill/prefill.cpp:4973` (`o.ids.resize(h[2] * 10)`, `o.w.resize(h[2] * 10)`), reader of `STRATA_DBG_ROUTE_OVERRIDE` | hard-coded top-10 | ONE MODEL'S SIZE (k) | SILENT misparse of a routing-override file on a top-8 model, only when the debug env var is set. | use `k` from the geometry. |
| S5 [S, UNSURE] | `include/strata/kernels/cpu/expert.hpp:36-38` (`H = 2560`, `FF = 640`, `NE = 512`), `:45` `ROW_GU = H*2/8`; CPU kernels `src/kernels/cpu/expert.cpp:408-413` (`s2_expert_vnni`, `_q`), `:561` (`_multi`); pool callers `src/kernels/cpu/pool.cpp:701, 928, 965` | no shape argument | ONE MODEL'S SIZE | The pack loader gates the shape (`src/kernels/cpu/expert_layout.cpp:389-402`: `model_embd`/`model_ff` default to H/FF; `:560-568` compares the v7 header with `m_embd`/`m_ff`). So a pack of another shape with a v7 header passes the check, and then `expert.cpp` runs with H = 2560 / FF = 640 constants. **Not resolved**: whether the constants are reached with another shape (likely not, but `expert.cpp` was not read end to end). | take H, FF, NE from the pack header in the kernel, or refuse non-(2560,640) at the CPU kernel entry. |

Crash-class (OOB) rows that are currently not reached (guarded): see L1-L3.

## 2. Clean exits, throws and refusals (correct behaviour for a third shape)

| ID | file:line | guard | mode | note |
|---|---|---|---|---|
| X1 | `src/kernels/cuda/fused_gr.cu:49-58` `fused_gr_select` | no instance matches (n_embd, hc, hc_lr) | EXIT with message | called at load from `src/program/generate.cpp:5322`. |
| X2 | `src/prefill/kernels.cu:2934-2966` `um_instance`, `gr_upmix` | `T > 0 && inst == 0` | EXIT with message | `gr_upmix_shape_supported` (`:2939`) is the predicate. |
| X3 | `src/prefill/prefill.cpp:1953-1961` | `N > 2560 \|\| LR > 320 \|\| hc != 4 \|\| ss.k != K` | REFUSE (error string) | the only loader gate for the prefill path. It does not check n_head_kv, head_dim, n_expert or n_ff (see S1, B8). |
| X4 | `src/prefill/kernels.cu:114-118` `refuse_shape` | used by `gdn_conv` (`:3102`), `blob_dequant` (`:3281-3288`), `moe_combine` k 1..32 (`:3440`), `route` k (`:3247`) | EXIT with message | general helper. |
| X5 | `src/prefill/moe_mmq.cu:628-633`, `src/prefill/moe_fused.cu:705-712` | `n_embd != 2560 \|\| n_ff != 640` | REFUSE / EXIT with message | canonical Q2_0 pack only. |
| X6 | `src/prefill/moe_fused_iq.cu:1472-1478`, `:1537-1550` | `native_set_shape` maps only (2560,640) and (2048,512); `sh < 0` exits | EXIT with message | third shape gets `sh = -1` -> MMQ / FP16 fallback (F1). |
| X7 | `src/kernels/cuda/native_ple_postops.cu:322-346` | `n_embd` not 2560 or 2048 | THROW `std::invalid_argument` | clean. |
| X8 | `src/kernels/cuda/native_qsa_score.cu:197-199` | `idx_top_k != 2048`, dims 128/4/4 | THROW | message hard-codes the numbers. |
| X9 | `src/kernels/cuda/native_flash_attn.cu:196-199` | `n_head != 24 \|\| n_head_kv != 2 \|\| head_dim != 256 \|\| idx_top_k < 256 ...` | THROW | Qwen4 (16 heads) is refused here, so it never reaches the `/12` and `*2` literals (`:55, 93-94, 123-124, 202, 206`). |
| X10 | `src/kernels/cuda/native_router.cu:432, 929, 1085, 3380, 4471` | 512 x 10 / 256 x 8 only | THROW / message | `route_cfg_set_experts` accepts n 1..512 and k 10 or 8 (`:928`), then the instance selector refuses (`:1085`). |
| X11 | `src/kernels/cuda/route_prior.cu:87-90` | n_expert 512 && k 10 only | EXIT / throw (message) | `:90`. |
| X12 | `src/kernels/cuda/dflash2.cu:779` | `n % 512`, ncols 1..8 | THROW | |
| X13 | `src/kernels/cuda/s2_gemv_fast.cu:132-135` | `stage_x && n_in > 4096` | EXIT with message | non-staged path has no cap. |
| X14 | `src/kernels/cuda/cvec.cu:103` | `n_embd > THREADS * MAXK` (4096) | REFUSE | `err` string. |
| X15 | `src/kernels/cpu/native_expert.cpp:89` | `act_bytes > kNativeActBytes` (4096) or `h_bytes > kNativeHBytes` | REFUSE (checked) | `kNativeActBytes = 4096` (`include/strata/kernels/cpu/native_expert.hpp:17`) holds 2560 Q8_K (10 x 292); a larger n_embd is refused here. |
| X16 | `src/kernels/cuda/qsa.cu:91-108` `validate` | n_head % n_head_kv, head_dim % 4, n_rot | EXIT with message | shape-driven QSA path. |
| X17 | `src/kernels/cuda/native_rope.cu:186-192, 224` | head_dim 128 or 256, n_rot 64 | REFUSE / return false | |
| X18 | `src/kernels/cuda/qsa_decode_attn.cu:1326-1329` | n_head == 8 or 12 times n_head_kv, head_dim == HD | returns false | the group size is picked from the ratio. |
| X19 | `src/kernels/cuda/kv_stream.cu:226-227` | scale run not a multiple of 16 bytes | EXIT | |

## 3. Instance dispatch sites (where a per-shape kernel is picked)

| ID | kernel family | instances | pick (file:line, comparison) | third shape |
|---|---|---|---|---|
| D1 | fused hyper-connection read (`fused_gr`) | gr_q38 (N 2560, HC 4, LR 320, Q8_KC 640, NB 80); gr_q4 (N 2048, HC 4, LR 256, Q8_KC 512, NB 64). Body `src/kernels/cuda/fused_gr_body.inc` included twice (`fused_gr.cu:14-42`) | `fused_gr_select` `fused_gr.cu:51-52` via each instance's `fused_gr_supported` (`fused_gr_body.inc:2407`: `n_embd == N && hc == HC && hc_lr == LR`); `GR_PICK` `:66` | X1: EXIT. Silent default see S3. |
| D2 | gr_upmix (prefill up projection) | (2560,320) inst 1, (2048,256) inst 2 | `um_instance` `kernels.cu:2934-2938` (`n_e == UM_N_Q38 && lr == UM_LR_Q38`) | X2 |
| D3 | PLE postops | `native_ple_postops_n<2560>`, `<2048>` (`native_ple_postops.cu:40-42`) | `n_embd == kPleEmbdQwen38` / `kPleEmbdQwen4` (`:322, 331, 341` and the Qwen4 lines after each) | X7: THROW |
| D4 | native expert shapes (CUDA: SH template) | SH 0 (2560/640), SH 1 (2048/512, CUDA with `STRATA_PF_FUSED_Q4=1`) | `native_set_shape` `moe_fused_iq.cu:1466-1478` exact match; forced -1 on HIP for SH 1 (`:1472`) | X6 -> MMQ / FP16 fallback |
| D5 | grouped decode expert tiles | `kExpertTiles` `iq_kernels.cu:2604-2613`: {2560,640,...,s26 true,v2k}, {2048,512,...} | `expert_tile` `:2615-2619` exact match on (n_embd, n_ff); else `kExpertTileFallback` `:2617` (warp per row, no S26 / V2K) | FALLBACK (F2) |
| D6 | expdec gate/up & down fast path | `ED_XB = 80` and `ED_HB = 20` (`iq_kernels.cu:1744-1745`) | `expdec_gu_ok` `:3361-3364` (`n_embd == 32*ED_XB`), `expdec_down_ok` `:3366-3368` (`n_ff == 32*ED_HB`) | G1 (not taken) |
| D7 | S26 gate/up and down | `S26_XMAX = 2560/32`, `S26_HMAX = 640/32` (`iq_kernels.cu:2772, 2874`) | `if (v2 && tile.s26 && ...)` `:4365`; only the 2560/640 tile sets `s26` (`:2609`) | G2 (not taken) |
| D8 | route (top-k) | `route_kernel<16>` (512 experts), `route_kernel<8>` (256) | `kernels.cu:3249-3254` `n_expert == 512` / `== 256`, else `router_top10` generic (`n_expert` in (64,512], k <= 32 `router_top10.cu:411`) | FALLBACK (generic, 512 cap) |
| D9 | route with prior / native router | 512 x 10 and 256 x 8 | `native_router.cu:435, 437, 1082-1085, 2570`, `route_prior.cu:87-90` | X10, X11 |
| D10 | vec4 MoE combine | K 10 and K 8 (`native_moe.cu:173-177`) | `vec4_k_supported` (`:165-172`) used as a guard at `:205, :248`; the call at `:232` is after a `throw` that requires k 8 or 10 (`:228-229`) | G3: `with_vec4_k` `else` = K 8 is never reached with another k |
| D11 | moe_combine (prefill) | K 10 and K 8 vec4 (`kernels.cu:3442-3450`) | `if (k == 10)` / `if (k == 8)`, else generic path (k 1..32, `:3440`) | FALLBACK |
| D12 | QSA prompt attention, G | G 12 (Qwen3.8) and G 8 (Qwen4) | `prompt_attn_batch`/`_gated` `qsa_prompt_attn.cu:2428-2429, 2440-2441`: `n_head == 12*n_kv` -> G 12; `== 8*n_kv` -> G 8; else `return false` (caller runs the two-step path, UNSURE what that path checks) | FALLBACK (unsure) |
| D13 | QSA decode attention, G | 8 or 12 | `group_of` `qsa_decode_attn.cu:1326`; `shape_supported` `:1329` (`head_dim == HD`, n_head 8 or 12 times n_head_kv) | X18 |
| D14 | dense FP32 route | (K,N) in {(2560,10240),(2560,12288) -> 256; (2560,6144) -> 512; (6144,2560),(4096,2560) -> 4096} | `dense_f32_min_t` `src/prefill/gemm.cu:773-782` | F3 (FP16 route) |
| D15 | HCD (hc down) exact tuning | N 320, K 10240 | `gemm.cu:795-806`; WMMA HX kernel needs N == HX_N, K == HX_K (`wmma_gemm.cu:667`) | F4 (default call) |
| D16 | loss/learn kernels: look-ahead learner | ne 512 or 256 | `native_router.cu:3375-3380` throws otherwise | X10 |
| D17 | CPU expert pack | (2560,640) default; v7 header (model_embd, model_ff) | `expert_layout.cpp:389-402, 560-568` | S5 |

## 4. Compile-time maxima and fixed-size arrays

| ID | file:line | constant | what it caps | overflow / guard |
|---|---|---|---|---|
| M1 | `include/strata/core/geometry.hpp` (`kBuildMaxLayers = 48`, `kBuildMaxExperts = 512`) | layers, experts | out of scope (src/core), listed for completeness | run-time geometry above these is refused at load (not read). |
| M2 | `src/prefill/kernels.cu:185-230` `GRW_PER = (2560+255)/256`, `GRW_MAX_N = GRW_PER * GRW_BLOCK` | residual width | 2560 | guard `prefill.cpp:1958` (N > 2560 refused). X3. |
| M3 | `src/prefill/kernels.cu:927` `kGdnChunkMaxVpk = 3` | value heads per key head (vpk) | Qwen3.8 hv/hk = 3, Qwen4 = 2 | `gdn_chunk_shape_for` (`:931-936`) returns false if `hv / hk > 3`: the generic recurrence runs (FALLBACK). |
| M4 | `src/prefill/kernels.cu:28` `S=128, HK=16, HV=48, C=10240` | file-scope state, key heads, value heads, conv | the quad / WMMA GDN kernels | used only under `gdn_is_qwen38(hv, conv_ch)` (`:3072`) -> GUARDED (see G4). |
| M5 | `src/kernels/cuda/s2_gemv_fast.cu:41` `MAX_SHARED_HALVES = 4096` | x staged in shared | n_in <= 4096 | X13 EXIT. |
| M6 | `src/kernels/cuda/cvec.cu:12` `MAXK = 16` | n_embd <= 256 * 16 = 4096 | | X14 |
| M7 | `src/kernels/cuda/native_router.cu:246` `kFusedMaxTok = 4` | tokens per fused router (n_tok x n_in x 4 bytes under 48 KB: 40 KB at 2560) | n_in | staging depends on n_in; the guard is `native_router_fused_topk_supported` (`:408`, not read in full). UNSURE. |
| M8 | `src/kernels/cuda/qsa_select.cu:2038` `SP_CH=2048, SP_MAXQ=16, SP_MAXCH=512`; `:854` `TS_MAXQ=4096`; `:2295` `TS_CAP=4096` | query / chunk / cell caps | not read in full. UNSURE. |
| M9 | `src/kernels/cuda/native_flash_attn.cu:68` `tile[4*4*256]` | head_dim 256 in shared | | X9 THROW. |
| M10 | `src/kernels/cuda/kv_q4.cu:27` `N = 256` (head_dim), `:146` `blocks_per_head = head_dim / 32` | head dim | head_dim 256 | kv_q4 path is parametric on `head_dim` (`kv_q4_bytes_per_head`), the N = 256 is the warp reduction width. UNSURE whether head_dim != 256 is refused for kv_q4. |
| M11 | `src/kernels/cuda/kv_q8.cu:115-127` grid `(n_head_kv, head_dim/KV_Q8_GROUP, 2)` | parametric (`s.n_head_kv`, `s.head_dim`) | clean |
| M12 | `src/kernels/cuda/verify_kernels.cu:1362-1365` `kResidentPlanMax <= 128`, `kVerifyMaxT * 10 <= kResidentPlanMax` | verify window x top-10 | a top-8 model uses fewer | static_assert (C). |
| M13 | `src/kernels/cuda/s2_expert_grouped.cu:789-793` `GMAX = 8`, `static_assert(GMAX >= kVerifyMaxT)` | entries per group | | C. |
| M14 | `src/kernels/cuda/qsa_prompt_attn.cu:2296`, `qsa_decode_attn.cu:182` `G == 12 \|\| G == 8` | instances | | static_assert: a third G fails the build when instantiated, nothing silent. |
| M15 | `src/kernels/cuda/native_qsa_score.cu:33`, `qsa_select.cu:22`, `native_qsa_indexer.cu:37` | indexer dims 128 / 4 / 4 / 64 | | build-time static_assert against kCompiledGeometry only (C). Both models share these values. |
| M16 | `src/kernels/cuda/fused_gdn.cu:14`, `native_gdn.cu:39`, `verify_kernels.cu:29` | state width S = 128 | | build-time (C); both models have 128. |
| M17 | `src/kernels/cpu/nvfp4_avx2.cpp:76` `kMaxBlocks = 64` ("rows up to 4096 values"), `nvfp4_avx512.cpp:83` | blocks per row | n_embd <= 4096 | `nvfp4_256_fits` (`:161`) returns false above the cap: checked (FALLBACK). |
| M18 | `src/kernels/cuda/dflash2.cu:555` `TK_CHUNK_MAX = 4096`, `dflash2.hpp:19` `kDf2TopBlocks = 64` | top-k chunking | | not read. UNSURE. |
| M19 | `src/kernels/ngram.cpp:223-225`, `include/strata/kernels/ngram.hpp:31-52` `NG_N_EMBD = 2560`, `PLE_HEAD_DIM = 160`, `PLE_N_HEADS = 16`, `NG_HIST = 9`, `PLE_ROW_BYTES_MAX` | PLE width | | the PLE table dim is read from the file (`ngram.cpp:292-300`: must be a multiple of 32 and <= 160), so a 128-wide Qwen4 table works. A third dim <= 160 that is a multiple of 32 also passes; the postops refuse any n_embd other than 2560/2048 (X7). Static_assert `:225` ties 16 x 160 to 2560 (C). |
| M20 | `src/kernels/cuda/native_ple_postops.cu:40-42` static_asserts (H == hc of the instance) | | | C |
| M21 | `src/kernels/cuda/fused_gr_body.inc:31-46, 455, 826-827, 1420, 1495, 1563, 2652` | N, HC, LR per instance | | C, plus `:43-46` cross-check against the two geometries. `:2221` `if (LR != 320) return false;` is a sub-path refusal (G5). |
| M22 | `src/prefill/moe_fused_iq.cu:63` `THREADS = 512`; `:114-115` `256*8`, `512*8`, ... | block size and grid of IQ codebooks | | TRUE CONSTANT (format). |
| M23 | `src/kernels/cuda/iq_kernels.cu:1744-1745` `ED_XB = 80`, `ED_HB = 20`, `:2772` `S26_XMAX`, `:2874` `S26_HMAX` | fixed per-entry q8_1 blocks | 2560 / 640 | GUARDED (D6, D7). |

## 5. Streams and hyper-connection count

| ID | file:line | literal | note | third shape |
|---|---|---|---|---|
| H1 [X] | `src/prefill/kernels.cu:27` `constexpr int HC = 4;` | 4 streams | used by the prefill hyper-connection kernels | the loader refuses hc != 4 (X3, `prefill.cpp:1955-1956`) |
| H2 [X] | `src/kernels/cuda/fused_gr_body.inc:43-46` (GR_HC == 4 in both instances), `fused_gr.cu:17-19, 29-31` | 4 | `fused_gr_supported` checks hc == HC (`:2407-2409`) | refused by select (X1) |
| H3 [X] | `src/kernels/cuda/native_ple_postops.cu:40-42` (`H == hc`) | 4 | static_assert | |
| H4 [X] | `include/strata/kernels/ngram.hpp:38` `NG_HC = 4` | 4 | used by the PLE/ngram gather (`NG_HC_DIM = 10240` `:39`) | not checked at run time; the ngram path is reached from generate (not read). UNSURE. |
| H5 [X] | `src/kernels/cuda/fused_gr_body.inc:455, 1495, 2652` `HC == 4`, `THREADS == 256`, `UPC * HC * 2 == THREADS` | 4 | static_assert inside the body | build fails if changed |

Note on the `fused_gr_select` exit: `src/kernels/cuda/fused_gr.cu:53-57` prints the three numbers and calls `std::exit(1)` (see X1).

## 6. Literal sweep (classified)

Method: `grep -rnw` for 2560, 2048, 640, 4096, 6144, 10240, 12288, 320, 512, 48, 40, 41, 24, 16, 10, 8, 256 over the scope, excluding `_parity`, `_bench`, `_test` files and comment-only lines. Comment-only hits were skipped by count: 2560 (about 60), 256 (about 850), 16/8 (about 3600, mostly warp math, bit masks, block sizes, format block sizes such as QK_K = 256 and Q8_1 = 32 values). These are TRUE CONSTANT or NON-GEOMETRY and not tabled.

Rows with a real geometry meaning:

| ID | file:line | literal | class | failure for a third shape | note |
|---|---|---|---|---|---|
| L1 [S] | `src/prefill/moe_f16_common.cuh:244`, `:50-51` (`2560`, `640`); `src/prefill/moe_f16_kq.cu:44, 216` | dm stride 2560, `GU_NS`, `D_NS` | ONE MODEL'S SIZE, STRIDE | HIP-only `native_*` / f16 path; on HIP `native_set_shape` sets `sh = -1` for any non-canonical shape, and the launch is refused at `moe_fused_iq.cu:1537-1540` (L1) | |
| L2 [S] | `src/prefill/moe_fused_iq.cu:1090, 1094` (`dm + (row0 + r) * 2560 + ...`) in `native_w11_kernel` (`:869`) | down store stride | ONE MODEL'S SIZE, STRIDE | HIP-only (launches `:1580, :1614` are inside the `__HIPCC__` block `:1555-1630`) -> L2 | |
| L3 [S] | `src/prefill/moe_fused_iq.cu:1576` `tiles * (2560 / NW_ROWS)` | grid | ONE MODEL'S SIZE | HIP-only | |
| L4 [X] | `src/prefill/moe_fused.cu:375, 580` (`* 2560`), `:420` (`(GU ? 1280 : 2560)`), `:745` (`2560 / W_ROWS`), `:233, 421` (`CODE_LD = GU ? 640 : 160`), `:47-49`, `:56` (`NKB = 40/10`) | canonical Q2_0 pack | ONE MODEL'S SIZE | refused by `:705-712` for cols != 2560 (X5) | |
| L5 [X] | `src/prefill/moe_mmq.cu:97-111`, `:628-634` | canonical pack offsets | ONE MODEL'S SIZE | refused at `:629` (X5) | |
| L6 [X] | `src/prefill/kernels.cu:2399-2416` `blob_dequant_kernel` (`2560*160`, `1280*640`, `row*640`, `row*2560`, `row*40`, `row*10`) | canonical blob | ONE MODEL'S SIZE | refused by `blob_dequant` `:3281-3282` and `_f16` `:3287-3288` (`refuse_shape`, EXIT) | |
| L7 [X] | `src/kernels/cuda/s2_expert_grouped.cu:43-49, 824` (`ROW_GU = H/4`, `SC_GU = H/QK`, `O_D_CODES`, `xs_q[GMAX][H/4]`) | canonical pack | ONE MODEL'S SIZE | see S2 | |
| L8 [G] | `src/kernels/cuda/native_flash_attn.cu:55` `kv = head / 12`, `:93-94, 123-124` `(cell * 2 + kv) * 256`, `:62-63, 77, 174, 202` `24 * 256`, `:206` `attend<<<24,...>>>` | Q24 x KV2 x 256 | ONE MODEL'S SIZE | X9 THROW for n_head != 24 | |
| L9 [G] | `src/prefill/kernels.cu:2582` (see S1) | KV 2 x 256 | ONE MODEL'S SIZE, STRIDE | SILENT: S1 | |
| L10 [G] | `src/prefill/kernels.cu:1512-2055` (`HV` in strides, `* 32` row groups) | Qwen3.8 HV 48 | ONE MODEL'S SIZE | G4: launches under `gdn_is_qwen38` only (`:3072, 3127, 3135, 3142, 3165, 3238`); generic `gdn_rec_kernel` (`:3193`) takes others | |
| L11 [G] | `src/kernels/cuda/iq_kernels.cu:1744-1745, 1813-2055, 3361-3368` | ED_XB 80 / ED_HB 20 | ONE MODEL'S SIZE | G1 expdec not taken | |
| L12 [G] | `src/kernels/cuda/iq_kernels.cu:2772, 2874, 2789-2920, 3159-3274` | S26 sizes | ONE MODEL'S SIZE | G2 (`tile.s26` only for 2560/640) | |
| L13 [G] | `src/kernels/cuda/native_qsa_score.cu:197`, `include/strata/kernels/qsa.hpp:112` (`idx_top_k 2048`) | top-k budget | ONE MODEL'S SIZE (both 2048) | X8 THROW | the budget is a GGUF key: a run-time value checked against a literal |
| L14 [F] | `src/kernels/cuda/native_router.cu:66, 232` (`blockIdx.x * 512`, `tk * 10`), `:376-387` (`512 * 4`, `10 * 4` validity) | router 512 x 10 | ONE MODEL'S SIZE | D9 instance pick, X10 | |
| L15 [F] | `src/kernels/cuda/native_router.cu:990` `acc[10 * NE + e]`, `:2227-2228` `kLamV1Experts = 512`, `kLamV1TopK = 10` | learner buckets / legacy file | ONE MODEL'S SIZE | D16 throws for other ne; the file header check `:4280` (`hdr[4] == 512`, `K == 10`) refuses other legacy files | |
| L16 [X] | `src/prefill/kernels.cu:2933` `UM_N_Q38 = 2560, UM_LR_Q38 = 320, UM_N_Q4 = 2048, UM_LR_Q4 = 256` | instance pair | INSTANCE SELECTOR | X2 | |
| L17 [X] | `src/prefill/kernels.cu:3442-3450` `moe_combine` `if (k == 10)` / `if (k == 8)` | K | INSTANCE SELECTOR | generic fallback (D11) | |
| L18 [F] | `src/prefill/gemm.cu:773-782`, `:795-806` | FP32 route and HCD tables | INSTANCE SELECTOR | F3, F4 | |
| L19 [P] | `src/kernels/cuda/native_mmvq.cu:1305-1307, 1341, 2235, 2269, 2352, 2469, 2925, 3059` (`n_out >= 2048`, `n_in <= 4096`, `grid {160..20480}`, classes) | mmvq launch heuristics | INSTANCE SELECTOR (performance) | PERFORMANCE only | |
| L20 [P] | `src/kernels/cuda/s_gemv.cu:389`, `include/strata/kernels/s_gemv.hpp:52` (`640 threads`, `[2560 x 640]` comment) | layout comment and thread count | PERFORMANCE | | |
| L21 [P] | `src/prefill/rocblas_tuning.hpp:4`, `src/prefill/wmma_gemm.cu:396` (comments) | tuning table entries | PERFORMANCE | the tables are keyed by (N, K); unknown shapes use the library default (not read) | |
| L22 [G] | `src/kernels/cuda/native_ple_postops.cu:38-42, 112` (`BlockSize = 1024` for 2560 columns) | block size for the norm | ONE MODEL'S SIZE (performance) | per-instance block | |
| L23 [T] | `src/kernels/cuda/fused_gr_body.inc:1059-1068, 1087` `TILEV 1280 / 2560` by sm_75 / LDS size | staging tile | TRUE CONSTANT per device | | |
| L24 [X] | `src/kernels/cuda/kv_q4.cu:146` `blocks_per_head = head_dim / QK4_0` | head_dim | parametric | | |

Default arguments that encode Qwen3.8 sizes (latent, all prefill.cpp call sites read pass explicit values):
| ID | file:line | defaults | risk |
|---|---|---|---|
| A-D1 | `include/strata/prefill/kernels.hpp:20-73` | `n_e = 2560`, `ldx = 0`, `lr = 320` (`gr_silu`, `:59`) | a call that omits `n_e` / `lr` silently uses Qwen3.8 width. Calls in `src/prefill/prefill.cpp:2490, 4028, 4534, 4566, 4545, 4558, 6529, 6628` pass them. `src/kernels/cuda/gr.cu:495` and `src/core/layer.cpp:1610, 1675, 1743, 1746` call a `gr_write` overload (other namespace / signature; not verified). |
| A-D2 | `include/strata/prefill/kernels.hpp:78-97` | `hv = 48`, `conv_ch = 10240` (gdn_* ) | `prefill.cpp:4616-4620` passes `HV`, `CONV`. |
| A-D3 | `include/strata/prefill/kernels.hpp:102, 126-169` | `k = 10`, `n_e = 2560` (route, combine, peer) | `prefill.cpp:4924` passes `K`; `:6453, 6515, 6570` pass `N, K`. |
| A-D4 | `include/strata/prefill/kernels.hpp:133-137, 207-208` | `n_e = 2560`, `n_ff = 640`, `ff = 640` (blob_dequant, swiglu) | `prefill.cpp:5109, 6260, 6266` pass `FF`, `N`. |
| A-D5 | `include/strata/prefill/kernels.hpp:188-191` | `n_head = 24`, `head_dim = 256` (split_q, gate_attn) | `prefill.cpp:4737, 4907` pass `g.n_head`, `g.head_dim`. |

## 7. Not checked / unsure

- `src/core/*` and `src/program/*` callers were checked only where they call into scope (fused_gr_select, gr_upmix, moe gates). The `expert_source.cpp` canonical-pack gate (S2) and the `layer.cpp` / `verify.cpp` fused_gr paths were not traced in full.
- `src/kernels/cuda/native_router.cu` (about 4500 lines) was grepped, not read end to end. `native_router_fused_topk_supported` (M7) and the learner files were not verified.
- `src/kernels/cuda/qsa_select.cu` caps (M8), `dflash2.cu` (M18), `kv_q4.cu` head_dim != 256 (M10) not resolved.
- `src/prefill/moe_f16_kq.cu` (K-quant f16 path) entry guards not read.
- `src/prefill/kernels.cu` GDN chunk path (`gdn_chunk_*`, `:920-1430`) is parametric (hv, conv_ch, `gdn_chunk_shape_for`); not read line by line.
- `include/strata/kernels/cpu/expert.hpp` and `src/kernels/cpu/expert.cpp`: H/FF/NE constants, load gate only (S5).
- `src/kernels/cuda/gr.cu`, `latent.cu`, `loop_adapter*.cu`, `shared_expert.cu`, `subfit_*`, `sampler.cu`, `native_gdn*.cu`, `gdn.cu`: grepped only. No geometry literal was found there beyond the rows above, but these were not read in full.
- `src/prefill/gemm.cu` cuBLAS / hipBLASLt tuning tables keyed by (N, K): unknown shapes take the library default (not read).
- Not built, not run. No GPU touched. No source file modified.
