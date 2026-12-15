# Open geometry: from two shapes to a third

Status: consolidated survey and plan, read-only (branch geo-map). Nothing was built, run, pushed or edited in source.
The per-area maps are in [docs/geometry-map/](geometry-map/) (appendix, unchanged); this file merges them.

## 1. Purpose

The engine accepts two model shapes through a closed table in `include/strata/core/geometry.hpp` (`kSupportedGeometries`,
`GeometryId`, `kSupportedGeometryCount = 2`, lines 117-124). A file whose shape matches neither entry is refused at load.
The goal is that a third model of the same family loads by its file's shape, without a source edit for depth and MoE sizes,
and that the trunk stays a closed, tested list.

## 2. How the gate works today

Read: `include/strata/artifact/gguf_reader.hpp` (634-830), `include/strata/core/family_layout.hpp` (107-133),
`src/program/generate.cpp` (3208-3231, 4748-4790). Not read end to end: `verify.cpp` (its shape sites only).

1. `read_geometry` (`gguf_reader.hpp:634-635`) starts from `g = core::kCompiledGeometry` (the Qwen3.8 values), then reads
   20 keys (key table at :658-682 per core-host.md, not recounted). Six are required (`block_count`, `embedding_length`,
   `expert_count`, `expert_used_count`, `attention.head_count`, `attention.head_count_kv`). The other 14 are optional and
   silently keep the Qwen3.8 value when absent. This is the default-inheritance hole (row DR1 in section 4).
2. Structural checks inside `read_geometry` (grep-verified line numbers): `attention.value_length == head_dim` (:711-712),
   `expert_shared_feed_forward_length` must equal `expert_feed_forward_length` (:715, stored at :718), `attention.head_count`
   a multiple of `head_count_kv` (:745), `ssm.inner_size == state_size x time_step_rank` (:750), expert count and top-k
   `expert_used_count` in 1..min(E,64) (:753). Also `nextn < block_count`, `compress_ratios` length, rope dimension.
   The part files cite some of these at different lines (core-host.md section G cites 751, 757, 761); the grep values above
   are the ones to use.
3. Table match: `geometry_unsupported` (`gguf_reader.hpp:799`) calls `match_supported_geometry`
   (`geometry.hpp:179`) over `kShapeFields` (`geometry.hpp:144`, 19 integer fields per the part files, not recounted; they
   include `embedding_length`, `block_count`, `full_attention_interval`, `ssm.*`, `attention.*`, `rope.dimension_count`,
   `indexer.*`, `compress_ratios`, `hyper_connection.*`, `expert_feed_forward_length`) and the RMS epsilon at f32 precision
   (`geometry.hpp:192-198`). Refusal names the first differing key of the closest entry. The refusal text hard-codes the
   list "Qwen3.8-Flash-Next and Qwen4-35B-A3B" (`gguf_reader.hpp:806-811`), not the table.
4. Not in the table: expert count, top-k, nextn count, vocabulary, `image_token_id`, family. Their guards are per field
   (section 5).
5. `compiled_geometry_mismatch` (`family_layout.hpp:107`) repeats the match and adds the family check (must be Qwen4Exp)
   and `n_ff_shexp`. It is called from `generate.cpp:4774`, only on the `--native` path.
6. `kernel_shape_refusal` (`generate.cpp:3208`, called at :4785) runs per-kernel predicates and refuses with
   `<kernel> has no instance for <shape>` (`generate.cpp:3211`). Kernels it covers: the QSA attention, `qsa_select`,
   `native_qsa_score`, `native_qsa_indexer`, the fused residual read, the PLE kernels, the route kernels (also
   `n_expert > kBuildMaxExperts`), the GDN kernels, `--remote-expert-opt`, `--loop-adapter`.
7. Expert count and top-k are outside the table. The native router has exactly two compiled pairs, (512, 10) and (256, 8)
   (`native_router.cu:435, 437`; `layer.cpp:377-381`). Other pairs take the generic `router_top10` path
   (`layer.cpp:381`; kernels-prefill D8 says `n_expert` in (64, 512] and k <= 32, `router_top10.cu:411`). Some route
   kernels still refuse: `route_prior.cu:87-90` (512 x 10 only, exit) and `native_router.cu:928-929` (k must be 10 or 8).
8. Without `--native` (`generate.cpp:4748-4752`) no model file's shape is read: `K = n_expert_used = 10` from the compiled
   defaults. See DR6.

## 3. Counts per class and per failure mode

Sources: the four part files that count rows (core-host, kernels-prefill, tools-serve, field-capabilities) use different
taxonomies and row sets. Their counts overlap, and some rows appear in two files. The numbers below are approximate
totals, not sums of exact categories.

Field level (exact, 28 fields, from field-capabilities.md; `n_vocab` counted once; `n_ff` counted as FIXED because its
canonical kernels are fixed, although other kernels take it as an instance):

| class | fields | count |
|---|---|---|
| true constant (format or instruction) | none listed as a field; the constants sit in the rows below | 0 |
| one model's size, fixed (the compiled size, a literal) | rms_eps, ssm_state_size, ssm_d_conv, ssm_value_dim, n_head_kv, head_dim, idx_q_heads, idx_key_dim, idx_block, idx_top_k, hc, n_ff, family | 13 (these are "FIXED" in the part file's terms) |
| instances (a compiled instance per listed value) | n_embd, ssm_v_heads, ssm_conv_channels, n_head, n_rot, hc_lr, n_expert, n_expert_used | 8 |
| parametric (any value within a limit) | n_layers, qsa_interval, n_vocab, ssm_k_heads, n_ff_shexp, n_mtp_layers, image_token_id | 7 |

Row level (each file's own rows; these are not summable into one total):

- core-host.md (135 rows, sections A-F). ONE MODEL'S SIZE tagged 33 (A 8, B 7, D 8, E 10), with duplicates across
  sections (D24 = A24, D16 = A30, D26 = A1, E1-E4 are defaults). MAXIMUM tagged 19 (section B). TRUE CONSTANT and
  INSTANCE SELECTOR make up most of the rest. REFUSES CLEANLY tagged 45 (A 14, B 11, C 11, D 6, E 3; overlapping).
  Silently wrong: 8 named rows (A1, A24, A28, B25, C14, C16, D2, E1) plus 3 that turn a feature off or leave a
  structure untracked without a wrong answer (B3, D18, D19). Crash reachable from the engine: 0 found.
- kernels-prefill.md (98 rows: S 5, X 19, D 17, M 23, H 5, L 24, A-D 5). Silent or out-of-bounds rows: 4 (S1 silent,
  S4 debug-only, S2 and S3 and S5 not resolved for reach). Clean exits, throws and refusals: 19 (X1-X19). Generic-fallback
  rows: 7 (D8, D11, D12, D14, D15, M3, M17). The remaining rows are instance selectors or performance selectors.
- tools-serve.md (silently-capable rows: 17). serve/: 6 rows (rows 1-6). tools/: 9 rows (rows 7-15). ports: 2 rows
  (SYCL row 16, Metal row 17). Refusal sites in tools/: about 9 items, listed in that file. Crash-capable in tools/
  (not run): `layer_table.py:126` (confirmed by reading, DR39), `pack_layer.py`, `strata_pack.py`, `nvfp4_verify_gguf.py`,
  predictor scripts.
- field-capabilities.md: per field, section 5.

Overlap: core-host and kernels-prefill both cover the route and refusal sites at `generate.cpp:3208-3231` and the expert
literals; the same site is counted once in section 4.

Failure modes, merged (approximate): clean refusals about 70 sites (overlapping). Section 4 lists 51 deduplicated rows:
3 clean refusals (DR13-DR15, kept because they were on the requested list), 48 silent or crash-capable, several of them
unsure. Crash or out-of-bounds reachable from the engine: 1 (DR16, the prefill KV append, out-of-bounds or silent when the
KV head count or head dim is not 2 x 256). Crash in tools/ only: 5 rows (DR39, DR45-DR48), none run.

## 4. The dangerous rows (silently wrong, or crash-capable), deduplicated

Each row: what it does, when it would be reached, and whether today's table or a kernel predicate guards it. "Refuses"
means a clean refusal (listed because it was on the requested list). "Unsure" means the reach was not traced.

Engine host and load

| ID | file:line | what | reached when; guard today |
|---|---|---|---|
| DR1 | `include/strata/artifact/gguf_reader.hpp:634-635`, keys at :658-682 | `read_geometry` starts from `kCompiledGeometry`; 14 optional keys silently keep Qwen3.8 values when absent | a qwen4exp file that omits an optional key whose true value differs and equals some table entry; the table only sees the resulting numbers. Narrow, silent. |
| DR2 | `src/plan/plan_main.cpp:58,65`; `src/core/device_main.cpp:87`; `include/strata/core/plan.hpp:24-54` | `plan::Geometry{}` = 48 layers, head_dim 256, 48 v-heads, conv 10240 | planner tools on any model; no guard |
| DR3 | `src/core/dflash2.cpp:183-184` | `kCausalGqa = 8`: causal drafter if `NH >= 8*NKV`, used when the pack has no `causal` line | a drafter pack without the line, with GQA 4-7: non-causal, silent. Guard: the pack writer writes the line. |
| DR4 | `include/strata/core/expert_source.hpp:562-564` | `ExpertDispatch::n_expert = cpu::NE` (512), `n_embd = cpu::H` (2560) defaults | only if a driver omits them; `generate.cpp:8511-8513` sets them. No guard. |
| DR5 | `src/core/mtp.cpp:182-184`, check at :507 | `ExpertIndex` defaults ne = 512, k = 10, blob = `cpu::BLOB` when `experts.txt` is absent | a drafter dir without `experts.txt` for a 256-expert target. Refuses only when `experts.bin` is shorter than 512 blobs; a larger file would be read with the wrong blob size (unsure, not seen). |
| DR6 | `src/program/generate.cpp:4748-4752` | without `--native`, `g` stays `kCompiledGeometry`; `K = 10`; no model file's shape is read | a non-native run pointed at a model of another shape (not verified). Canonical pack gate `expert_layout.cpp:398-402` covers part of it. Unsure. |
| DR7 | `src/core/family_layout.hpp:233` (`layout_table_complete`) | the layer tensor table completeness check runs only for qwen35moe | qwen4exp files with unknown `blk.*` tensors are not refused here; the per-tensor shape check in `layout.cpp` is the remaining gate (not traced). Unsure. |
| DR8 | `src/program/generate.cpp:4802`; `src/core/native_dense.cpp:40` | `NativeDense::set_trunk_layers(g.n_layers)` stops the nextn block (blk.40) from loading as a layer; default 0 = no limit | guarded by the Qwen4Exp branch. Dependency only: if the call were skipped, blk.40 would load as a layer. |
| DR9 | `src/program/generate.cpp:1428-1429`, `:1452` | routing-trace records dropped silently for `layer >= 48` (`:1452`) | only if `kBuildMaxLayers` grows above 48; table static_assert `geometry.hpp:270` keeps it at 48. Not reached today. |
| DR10 | `include/strata/core/recheck_gate.hpp:97-103` (`rank_slot`) | ranks 3-9 only (top-10 baked in); ranks >= 10 never counted; top-8 leaves slots 5-6 empty | every top-k other than 10 (statistics: `verify.cpp:8829-8908`). No guard. Whether a decision reads the slots: unsure. |
| DR11 | `include/strata/core/standin_pool.hpp:150-165` (STSL) | the stand-in file is keyed by layers and experts only, not identity | two different models of the same shape share the file. Shape check only. |
| DR12 | `src/core/expert_source.cpp:6179` (`kMaxExperts = 512`), `verify.cpp:5821`, `:3920` | experts past 512 are untracked (warned once, `:7487-7489`); two verify features switch off above 512 | not reached while `kBuildMaxExperts = 512` (`geometry.hpp:134`). Warning in place. |
| DR13 | `src/core/expert_source.cpp:6099` (`static_assert(MAXT*10 <= 128)`), refusal `:7719` | top-10 literal in the assert | `n_tok * k > 128` at run time: refuses (`d.failed`). Clean refusal. |
| DR14 | `include/strata/core/remote_expert_opt.hpp:14` (`kRemoteMaxTopK = 10`), refusal `src/core/remote_experts.cpp:264-265` | top-10 literal | top-k > 10 with remote experts: refuses. Clean refusal. |
| DR15 | `src/core/peer_experts.cpp:28`, refusal `:247` | `CAP = MAXT * 10` | top-k > 10 with 8-token windows: "peer experts: window too large". Clean refusal. |

Kernels (CUDA, SYCL, Metal)

| ID | file:line | what | reached when; guard today |
|---|---|---|---|
| DR16 | `src/prefill/kernels.cu:2574-2582` (launch `<<<dim3(T,2,8),64>>>` at :2852) | `kv_append_kernel` hard-codes 2 KV heads and head_dim 256: `(is_v ? V : K)[t*512 + kvh*256 + d]`, row `(page*2 + kvh)` | every prefill of a model with `n_head_kv != 2` or `head_dim != 256` that passes the table. Callers `prefill.cpp:2505, 3837, 3843, 4692, 4706` pass no head count. Loader gate `prefill.cpp:1953-1961` checks N, LR, hc, K only. Unguarded for those two values. Silent or out-of-bounds. |
| DR17 | `src/kernels/cuda/s2_expert_grouped.cu:39-41` (`static_assert` at :41); entries `:613, 717, 754, 1182, 1243` | `H = 2560`, `FF = 640`, no run-time shape argument | six call sites (`session.cpp:909`, `expert_source.cpp:8375, 8378`, `verify.cpp:6013`, `mtp.cpp:1905`, `remote_experts.cpp:327-332`). Guard: `expert_layout_load` (`expert_layout.cpp:398-402`) refuses a canonical pack that is not 2560/640; the kernel has no check. `session.cpp:909` gate not confirmed. Silent if bypassed. |
| DR18 | `src/kernels/cpu/expert.cpp:408-413, 561`; `include/strata/kernels/cpu/expert.hpp:36-38` | CPU canonical kernels: H, FF, NE constants | a canonical pack whose v7 header says another shape passes the header compare (`expert_layout.cpp:560-568`) and reaches the constants. Unsure; `expert.cpp` not read end to end. |
| DR19 | `src/kernels/cuda/fused_gr.cu:46, 49-58, 66` (`g_fused_gr_instance`, default 0 = Qwen3.8) | process-wide instance; reads use the global, the guard uses its arguments | production: reads come after the select at `generate.cpp:5322` (checked, family-and-synthetic Q2). Not guarded in parity or bench code without a select: `gr_parity.cpp:371-411`, `hc_persist_parity.cpp:112-113`, `cvec_parity.cpp:173`, `fused_gr_bench.cpp:118-253`. Silent for N = 2048 there. |
| DR20 | `include/strata/kernels/qsa.hpp:120` (`qsa_rms_eps()` returns 1e-6) | fixed epsilon | any production consumer with a file eps != 1e-6. Consumers found only in parity tests (`qsa_parity.cpp:391`, `qwen4_attn_window_parity.cpp:291`). Guard: table f32 compare only. Unsure. |
| DR21 | `include/strata/prefill/kernels.hpp:20-73, 78-97, 102, 126-169, 133-137, 188-191` | default arguments: n_e 2560, lr 320, hv 48, conv 10240, k 10, n_ff 640, n_head 24, head_dim 256 | a call that omits an argument. All prefill call sites read pass explicit values (latent). |
| DR22 | `src/prefill/prefill.cpp:4973` | `o.ids.resize(h[2] * 10)` in the `STRATA_DBG_ROUTE_OVERRIDE` reader | debug env var set on a top-8 model: silent misparse. |
| DR23 | `src/prefill/kernels.cu:28` (`S=128, HK=16, HV=48, C=10240`), launches under `gdn_is_qwen38` at `:3072` | fixed GDN constants behind a guard that checks hv and conv only | a shape with state size != 128 and matching hv and conv (unsure). Partial guard. |
| DR24 | `src/prefill/moe_f16_kq.cu:44, 216, 308` | `GU_NS = 2560/64`; `covers()` checks quant types only | K-quant f16 path with another n_embd; upstream validation of NativeGeom not found. Unsure. |
| DR25 | `src/kernels/cuda/qsa.cu:91-108` (`validate`) | accepts `idx_block >= 2` | the native kernels need 4 (`native_flash_attn.cu:196`). Non-native QSA with block 2: unsure. |
| DR26 | `src/kernels/cuda/qsa_prompt_attn.cu:2428-2441` | `return false` for G = n_head/n_head_kv not in {8, 12} falls to a two-step path | any G other than 8 or 12; the two-step path's checks were not traced. Unsure. |
| DR27 | `sycl/src/kernels/cuda/fused_gr.dp.cpp:38` and 12 other SYCL files asserting `kCompiledGeometry`; 0 assert `kQwen4Geometry` | SYCL kernels are the Qwen3.8 instance only | a Qwen4 file loaded on SYCL (the table accepts it); result silent or a fault. SYCL loader gate not read. Unverified (SYCL not built here). |
| DR28 | `metal/` (0 includes of `geometry.hpp`; Qwen3.8 literals in `metal/src/engine/window.cpp`, `metal/tests/gr_parity.cpp` N=2560) | no geometry gate | any Qwen4 load on Metal. Unverified (Metal is macOS-only, not built here). |

Side files

| ID | file:line | what | reached when; guard today |
|---|---|---|---|
| DR29 | `src/core/subfit_samples.cpp:60-70, 160-170` (STSB) | header read into `h_`; comparison with the running model not found | a sample file of another shape: magic and version pass. Unsure. |
| DR30 | `src/core/expert_source.cpp:7121-7130` (RTR1 / RTR2) | router trace records carry `u16[n_embd]` with no shape in the header | a predictor trained on one shape reading another shape's trace (tools, outside the engine): silent mis-parse. |
| DR31 | `src/core/expert_source.cpp:7217, 7265` (`cap-<seq>.bin`) | the writer writes `d.n_embd` with no shape header; read by `tools/layer_table.py` | a tool reading mixed segments. Unsure. |
| DR32 | `src/core/weights.cpp:70-73`; `src/core/mtp.cpp:955` (`dense.bin`, `draft_vocab.bin`, `embd.bin`) | no read-side shape check seen | a mismatched converter output; the loader may surface a size error (not verified). Unsure. |

Serve (`serve/`)

| ID | file:line | what | reached when; guard today |
|---|---|---|---|
| DR33 | `serve/server.py:8229` | `svc.model_arch = cfg.get("arch") or "qwen4exp"` | a hand-written config without `arch` gets the qwen4exp model card and name. The engine refuses an unsupported shape at load, but the card and name are wrong and silent. |
| DR34 | `serve/server.py:8039`, `:3820` | `default_model_name` falls back to `"qwen3.8-flash-next"` | any unnamed model: the API name is Flash-Next. Silent label. |
| DR35 | `serve/server.py:8015` (`FAMILY_MODEL_NAMES`) | keyed by arch string | a third shape with `general.architecture = qwen4exp` is labelled Qwen3.8-Flash-Next. |
| DR36 | `serve/server.py:8022-8027` (`MODEL_CARD_SAMPLING`) | keyed by arch string | Qwen3.8 sampling defaults for any qwen4exp shape (Qwen4 shares them, so it is right by accident). |
| DR37 | `serve/engine_switches.py:15` (`ROUTER_PICKS = 10`); `serve/runconfig.py:272` (`rank_max = ROUTER_PICKS - 1`) | UI rank range fixed at 10 picks | a top-8 model: ranks 8-9 are offered. Engine behaviour for them not checked. |
| DR38 | `serve/engine_switches.py:102` (`STRATA_ROUTE_RESIDENT_RANKS` default `"6-9"`) | default names ranks | a top-8 model: the default names ranks that do not exist. |

Tools (`tools/`, read only, not run)

| ID | file:line | what | reached when; guard today |
|---|---|---|---|
| DR39 | `tools/layer_table.py:126` | `reshape(-1, 2560)` on the router | Qwen4 (2048 x 256 router = 524288 values, not a multiple of 2560): crash. An n_embd whose router size divides 2560 would reshape silently (none identified). |
| DR40 | `tools/make_profile.py:33` (`N_LAYER, N_EXPERT = 48, 512`), used at :62-66, :96 | writes a 48-layer STRP header and table | a 40-layer model: rows 40-47 empty; `read_profile` (:42) refuses the file afterwards. Silent write. |
| DR41 | `tools/quant_bound.py:21, 28, 32` | `TOPK, N_EXPERT = 10, 512`; `/ 48` | any other shape: prints a bandwidth bound for the wrong expert count, top-k and layer count. Silent. |
| DR42 | `tools/replay_cache_policy.py:14, 40` | `NL, NE = 48, 512`; keeps only windows of length 48 | a 40-layer trace: every window dropped, report empty, no message. Silent. |
| DR43 | `tools/bench_eviction.py:54` | `N_EXPERT` default 512 (`--n-expert` omitted) | a 256-expert model without the flag. Silent. |
| DR44 | `tools/predictor/trace_reader.py:15, 29` | `H = 2560` default | a 2048-wide trace read with the default. Silent. |
| DR45 | `tools/predictor/*.py` (36 files) | `H, NL, E = 2560, 48, 512` (or 2048) and fixed `/mnt/nvme` paths | crash (numpy shape error) or wrong results on re-cut traces. Not run. |
| DR46 | `tools/pack_layer.py:40-107` | `H, FF, NE = 2560, 640, 512`; reshapes to NE and H | another shape: numpy error (crash). Not run. |
| DR47 | `tools/strata_pack.py:241` | `n_layers = 48` default, ignores `block_count` | a 40-layer file: crash expected at blk.40 or above. Not run. |
| DR48 | `tools/nvfp4_verify_gguf.py:47, 54` | `randrange(48)`, `randrange(512)`, `reshape(512, -1)` | a 256-expert file: mis-shaped or crash. Not run. |
| DR49 | `tools/dflash2_gguf_to_pack.py:107-109` | `causal = 1 if heads >= 8 * kv_heads` | a drafter whose mask differs from the ratio rule: wrong mask, silent. |
| DR50 | `tools/strata_tokenizer.py:71, 146` | `pre = "qwen35"` default when `tokenizer.ggml.pre` is absent | a family that omits the key: wrong pre-tokenizer, silent. |
| DR51 | `tools/iq_pack.py:351-356` (`UNVERIFIED_ROW_ORDER`, `ssm_beta_alpha` contiguous) | row order assumed | a fused file whose row order differs: a warning is printed (:403-408), output may be silently wrong. |

Clean refusals and generic fallbacks checked and not listed: `native_router.cu` literals 512 x 10 and 256 x 8 (behind the
pair gate at :435, :437), `iq_kernels.cu:1744-1745, 2772, 2874, 3361-3368` (behind runtime shape checks), HIP-only
`moe_fused_iq.cu:1090, 1094, 1576` (behind `native_set_shape` returning -1 at :1472 and the launch refusal at :1537-1540),
`native_flash_attn.cu:196` (throws unless 24 heads, 2 KV, 256), `native_qsa_score.cu:197` (throws unless top-k 2048),
`layer.cpp:377-381` (generic top-k path for other pairs), `kernels.cu:3442-3450` (generic `moe_combine`),
`kernels.cu:2933` (instance pair, exit on mismatch). The LAM1, LRC1 and LAM2 files refuse other shapes
(`expert_source.cpp:3163-3197`, `:6247-6322`).

Crash in the engine: none found in scope except DR16 (out-of-bounds in prefill KV append, when reached). Crash in tools:
DR39, DR45, DR46, DR47 (not run).

## 5. Per-field capabilities

From field-capabilities.md. Class: FIXED (one value works), INSTANCES (listed values have a compiled instance, others
refuse or take a generic path), PARAMETRIC (any value within the stated limit). "Unguarded" lists sites that would be
silently wrong if the table check were removed and the site has no guard of its own.

| field (2560 / 2048 where it differs) | class | values or limits | guarded by | unguarded sites |
|---|---|---|---|---|
| n_embd (2560 / 2048) | INSTANCES (fused, prefill); PARAMETRIC (decode gr, shared expert) | gr_q38 and gr_q4 instances | table; `fused_gr_select` exit (`fused_gr.cu:49-58`); PLE throws (`native_ple_postops.cu:322-346`); prefill gate N <= 2560 (`prefill.cpp:1953-1961`) | `s2_expert_grouped.cu:39`, `expert.hpp:36` (behind their own gates); `moe_f16_kq.cu:44` (unsure) |
| n_layers (48 / 40) | PARAMETRIC | <= 48 (`geometry.hpp:133`), multiple of qsa_interval (`family_layout.hpp:100`) | static_assert for the two shapes only; table | arrays sized from `kBuildMaxLayers`: not enumerated (unsure); DR9 |
| qsa_interval (4) | PARAMETRIC | divides n_layers | `family_layout.hpp:100`; `compress_ratios` check if present | other callers unsure |
| n_vocab (248320) | PARAMETRIC | int32 indices | none; from the tokenizer token count | none found |
| rms_eps (1e-6) | FIXED | 1e-6 | table f32 compare (`geometry.hpp:192-198`) | DR20 |
| ssm_state_size S (128) | FIXED | S = 128 | `native_gdn.cu:103`, `gdn.cu:155`, `verify.cpp:3667`; table | DR23 |
| ssm_k_heads (16) | PARAMETRIC | hv / hk <= 3 for chunked GDN (`kernels.cu:927`); generic recurrence otherwise | `gdn_chunk_shape_for` (`:931-936`) | none found |
| ssm_v_heads (48 / 32) | INSTANCES | Qwen3.8 HV-literal kernels, generic otherwise | `gdn_is_qwen38` (`kernels.cu:3072`) | six HV launch sites (not all re-read) |
| ssm_d_conv (4) | FIXED | 4 | `verify.cpp:3667`; `gdn_conv` refuse (`kernels.cu:3102`) | kernel-level use not traced |
| ssm_conv_channels (10240 / 8192, derived) | INSTANCES | 10240 literal under the GDN guard | `gdn_is_qwen38`; derivation check in `read_geometry` | `kernels.cu:28` (DR23) |
| ssm_value_dim (6144 / 4096, derived) | FIXED per (S, hv) | `inner_size == S * time_step_rank` (`gguf_reader.hpp:750`) | `read_geometry`; table | none while `read_geometry` runs |
| n_head (24 / 16) | INSTANCES (group G in {8, 12}) | G = 12 or 8 | `qsa.cu:91-108`; `qsa_prompt_attn.cu:2428-2441`; `qsa_decode_attn.cu:1326-1329` | DR26; `native_flash_attn.cu:196` throws unless 24 |
| n_head_kv (2) | FIXED in prefill KV append | 2 | `native_flash_attn.cu:196` (throws unless 2); `kv_q4`, `kv_q8` parametric | DR16 (`kernels.cu:2582`) |
| head_dim (256) | FIXED for prefill KV and flash attention; INSTANCES for rope and dflash2 | 256 | `native_flash_attn.cu:196`; `kv_q4.cu:178-181`; `native_rope.cu:186-192, 224` | DR16 |
| n_rot (64) | INSTANCES | 64 | `native_rope.cu:186-192, 224`; `native_qsa_indexer.cu:37, 274, 305, 344`; `qsa.cu:91-108` | prefill and decode rope callers (unsure) |
| idx_q_heads (4) | FIXED | 4 | `native_qsa_score.cu:33, 197-199`; `qsa_select.cu:22`; table (indexer fields) | callers that ignore the shape predicate (unsure) |
| idx_key_dim (128) | FIXED | 128 | as idx_q_heads | as idx_q_heads |
| idx_block (4) | FIXED | 4 | `native_flash_attn.cu:196`; `native_qsa_score.cu`; table | DR25 (`qsa.cu:91` accepts >= 2) |
| idx_top_k (2048; flash attention >= 256) | FIXED for score, PARAMETRIC for flash | 2048 score; >= 256 flash | `native_qsa_score.cu:197`; `native_flash_attn.cu:196`; table | non-native selection budget (unsure) |
| hc (4) | FIXED | 4 | `prefill.cpp:1955-1956`; `fused_gr_supported` (`fused_gr_body.inc:2407-2409`); table | none while the prefill gate stays |
| hc_lr (320 / 256) | INSTANCES | 320 or 256 | `fused_gr_select`; `um_instance` (`kernels.cu:2933`, exit); `prefill.cpp:1953-1961` | `fused_gr_body.inc:2221` refuses non-320 sub-path; `gr.cu` loops take any even value |
| n_expert (512 / 256) | INSTANCES for pairs (512, 10) and (256, 8); PARAMETRIC 1..512 for stand-ins | `route_cfg_set_experts` 1..512 (`native_router.cu:928-929`); `generate.cpp:3227` | pair gate `native_router.cu:435, 437`; `route_prior.cu:87-90`; learner `native_router.cu:3375-3380`; table does not compare it | `native_router.cu:66, 232, 376-387` literals (behind the pair gate); `verify.cpp:5821` (off above 512) |
| n_expert_used (10 / 8) | INSTANCES (K = 10 or 8), generic fallback | `native_moe.cu:165-177`; `moe_combine` generic k 1..32 (`kernels.cu:3442-3450`) | `verify.cpp:3667` equality and `route_k_supported`; `gguf_reader.hpp:753` (<= min(E, 64)) | DR22 (`prefill.cpp:4973`); peer and remote top-k 10 refuse (DR14, DR15) |
| n_ff (640 / 512) | FIXED (canonical Q2_0 kernels); INSTANCES elsewhere | 640 canonical; 512 native | table (`expert_feed_forward_length` in `kShapeFields`); `expert_layout_load` (`expert_layout.cpp:398-402`); `moe_mmq.cu:628-634`, `moe_fused.cu:705-712` refuse | DR17 (`s2_expert_grouped.cu:40`); DR18 (`expert.hpp:37`); DR24 (`moe_f16_kq.cu:44`) |
| n_ff_shexp (640 / 512) | PARAMETRIC, must equal n_ff in this build | equality | `gguf_reader.hpp:707-718`; `family_layout.hpp:126` | none with the check in place. This check is what refuses a routed 256 with shared 512 on the unmodified loader. |
| n_mtp_layers (0 / 0; Qwen3.6 has 1) | PARAMETRIC | 0 <= nextn < block_count | `gguf_reader.hpp:703-716` | MTP block not compared beyond the layer count (`geometry.hpp:79` comment) |
| image_token_id (248056 / 248056) | PARAMETRIC | 0 <= id < n_vocab; -1 = no pictures | `gguf_reader.hpp:729-741`; `generate.cpp:14195, 15998` | none |
| family (Qwen4Exp) | FIXED | Qwen4Exp on this path | `family_layout.hpp:107-110`; arch check | `generate.cpp` branches assume it in places (unsure) |

Reading the table: a FIXED field whose only guard is the table (for example n_head_kv in the prefill path, DR16) is the
dangerous case for a third shape. A PARAMETRIC field with a literal cap (n_layers, `kBuildMaxLayers`) is step 1 of the plan.

## 6. Side files: which carry and check a shape header

Sources: core-host.md section C; tools-serve.md side-file table.

| side file (writer, reader) | shape in header | checked on read | verdict for a third shape |
|---|---|---|---|
| `profile-learned.bin` STRP (`expert_cache.cpp:77-152`) | version, layers, experts | yes: `nl`/`ne` (`generate.cpp:5548, 5771, 5825`) | refuses; plus `.key` sidecar identity (`generate.cpp:4572-4600`) |
| `layer-live.bin` (`expert_source.cpp:6715-6760`) | magic, layers, bins, identity (v2) | yes; legacy LLH1 only for 48 x 512 | refuses with a message |
| `layer-shadow.bin` SLH4 / SLH3 (`expert_source.cpp:6424-6470`) | magic, layers, fingerprint | yes; SLH3 only for 48 x 512 | refuses |
| `slot-share.bin` SSH1 / v2 (`expert_source.cpp:6618-6670`) | magic, fingerprint, layers | yes | refuses |
| `layer-skips.bin` LSK2 (`expert_source.cpp:6715-6730`) | layers, experts, identity | written only by the engine; read by `tools/lowrank_fit.py:142-170` (experts checked at :168) | engine never reads it |
| `lowrank.bin` LRC1 / LRC2 (`expert_source.cpp:6290-6370`) | LRC2: shape and identity; LRC1: none (implied 2560 x 640) | LRC2 yes; LRC1 only 2560 x 640 | refuses LRC1 for other shapes |
| LAM1 / LAM2 predictors (`expert_source.cpp:3163-3190`; `tools/predictor/export_la_model.py:74`) | LAM2: layers, experts, n_embd, top-k, identity; LAM1: none (512 x 10) | yes | LAM1 refused for other shapes |
| expert-cache / SPSC (`expert_cache.cpp:86-160, 240-290`) | version, n_layers, n_expert | yes | refuses |
| `prefill-chunk.txt` (`generate.cpp:1860-1935`) | keyed text line with L, E, H, F | yes (key match) | refuses by key mismatch |
| `profile-learned.bin.key` (`generate.cpp:8571`) | identity string | yes | other model's file set aside |
| online tuner text (`generate.cpp:12326-12340`) | key line or legacy | yes; legacy only 48 x 512 | refuses |
| subfit learner state (`subfit_learn.cpp:690-735`) | magic, version, fingerprint, n, rank, layers, experts | yes | refuses |
| subfit samples STSB (`subfit_samples.cpp:60-70, 160-170`) | magic, n_embd, n_layers, version | header read; comparison not found | NO (DR29) |
| standin pool STSL (`standin_pool.hpp:150-165`) | magic, layers, experts; no identity | yes (layers and experts) | shape only; DR11 |
| session STRSESS (`conversation_file.cpp:1205-1210`) | model and config fingerprints; 18-field geometry key | yes | refuses |
| RTR1 / RTR2 router trace (`expert_source.cpp:7121-7130`) | magic only | NO | NO (DR30) |
| `cap-<seq>.bin` (`expert_source.cpp:7217, 7265`) | none | NO | NO (DR31) |
| `experts.txt` / `experts.bin` drafter dir (`mtp.cpp:186-230, 450-520`) | n_expert, n_embd, n_ff, blob bytes, top_k | yes | refuses |
| `dense.bin`, `draft_vocab.bin`, `embd.bin` (`weights.cpp:70-73`, `mtp.cpp:955`) | none in the engine's view | NO read-side shape check seen | NO (DR32) |
| learned identity (`learned_identity.hpp:20-60`) | fingerprint, layers, experts | set from `g` (`generate.cpp:8556`) | OK: keyed files differ by shape |
| tools: `lowrank_fit`, `export_la_model`, `make_profile` (write), `solve.py` | see tools-serve.md | readers refuse; `make_profile` writer fixed at 48 | DR40 |
| drafter DF2P index (`tools/dflash2_pack.py`) | hidden, layers, heads, kv_heads, causal line | engine side not read | causal line is a selector (DR3, DR49) |
| strata-pack manifest (`tools/strata_pack.py`) | n_layers, format version; experts implied 512 | layers checked (:343-362); 512 not recorded | partly |

Answer: the shape is recorded in LRC2, LAM2, STRP and the DF2P index, and the tool readers check it. The gaps are the
writers with fixed constants (`make_profile.py`, `trace_reader.py` default) and RTR1, which records no shape.

## 7. The family's published shapes

Source: family-and-synthetic.md (Q1, Q1b, Q2a). Values come from a summarized WebFetch of the Hugging Face configs, not a
byte-level read. Re-fetch the raw file before relying on an exact value.

| field | Qwen3-Next-80B-A3B-Instruct | Qwen4-35B-A3B (public card) | local Qwen4 GGUF (block 41 includes nextn) | engine Qwen3.8 (`kCompiledGeometry`, per core-host.md line 4) |
|---|---|---|---|---|
| hidden size | 2048 | 2048 | 2048 | 2560 |
| layers | 48 | 40 (+1 MTP block) | 41 (blk.40 = nextn) | 48 |
| experts | 512 | 256 | 256 | 512 |
| top-k | 10 | 8 | 8 | 10 |
| expert FFN | 512 | 512 | 512 | 640 |
| shared FFN | 512 | 512 | 512 | 640 |
| attention heads / KV heads | 16 / 2 | 16 / 2 | 16 / 2 | 24 / 2 |
| head dim | 256 | 256 | 256 | 256 |
| GDN value / key heads | 32 / 16 | 32 / 16 | 32 / 16 | 48 / 16 |
| vocabulary | 151936 | 248320 | 248320 | 248320 |
| hyper-connections | none | count 4, low-rank 256 | count 4, low-rank 256 | 4 / 320 |

Sources: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json;
https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/config.json; local GGUF header
`/home/Projects/models/qwen4-35b-a3b-unsloth-v31/` (read with `tools/gguf_reader.py`, header only).

"Qwen4 Air": its shape is not public. Two searches found no model card, config or repository. The only trace is a secondary
news report of a "qwen4-air" string in a GitHub pull request dated 2026-12-09
(https://pasqualepillitteri.it/en/news/41236/qwen4-air-pull-request-open-computer-use). That report gives no weights and
no sizes. One unverified explainer lists other Qwen4 names with no sizes
(https://www.layer3labs.io/guides/qwen-4-explained). Nothing here is a shape for Air.

Observation: the published members vary depth and MoE sizes (layers 48 vs 40+1, experts 512 vs 256, top-k 10 vs 8, expert
FFN 512 for both public configs). The 2048 trunk (16 heads, 2 KV heads, head dim 256, 32 GDN value heads, 16 key heads)
recurs in both public configs. The engine's own Qwen3.8 does not share this trunk: it has 2560 hidden, 24 heads and 48 GDN
value heads. So the recurring trunk is a property of the two public configs, not of all the engine's shapes.

## 8. Plan

Copied as given by the lead.

Principle: the TRUNK (attention, GDN, residual/hyper-connection, indexer, rope, eps) stays a closed list of compiled
instances, compared as a tuple, refused with a message naming the key and the compiled values; DEPTH and MoE sizes
(layers, expert count, top-k, expert FFN) become checked limits read from the file. Existing two models keep exactly their
current kernels.

Step 1 (geo-gate): layers out of the tuple, limit checks (layers <= kBuildMaxLayers and a multiple of the attention
interval, experts <= kBuildMaxExperts); every layer-count assumption checked. Test: both models bit-identical to the
current build on the teacher-forced scorer (tools/quant_quality.py run/prompt), a 24-layer synthetic loads and runs prompt
and decode paths, its decode-path and prompt-path scores agree like the full model's do; refusals checked with metadata-only
files.

Step 2 (geo-topk): top-k and expert count for the route kernels, route prior, look-ahead learner, stand-ins, loop records,
window tables (MAXT*10), remote expert top-k, recheck rank slots: the (512,10) and (256,8) instances stay; another (E,k)
runs a generic path or an instance generated from one list. Test: synthetic 128 experts / top-6 / FFN 512.

Step 3 (geo-ffn): expert FFN out of the tuple; expert kernels' n_ff predicates. Test: synthetic FFN 256 against its padded
twin (FFN 512 with zero rows/blocks: exact up to summation order, padded-twin.md) on the same build.

Step 4 (geo-serve): server and tools rows: picks/ranks from the model's top-k, no model-name fallbacks; tools read sizes
from the file.

Still closed after these: the trunk (n_embd, heads, KV heads, head_dim, GDN heads/state, hc, hc_lr, indexer); adding a trunk
= one instance entry + build; untestable here without a model of that trunk.

Facts the plan depends on (from the part files; grep-checked where marked):

- Step 1 layer-count assumptions to check: `generate.cpp:1452` (`layer < 48`, DR9); `generate.cpp:13193, 20211-20226`
  (`det[48]`, the route-detail buckets of `native_router.cu:2665`, a kernel constant that coincides with 48, not a layer
  count); `expert_source.cpp:6176` (`kLayerMultCap = 256`), `:6201` (`kBins = 48`, histogram bins checked against the file
  header); `learned_identity.hpp:36-40` (`kLegacyLayers = 48`, `kLegacyExperts = 512`); `geometry.hpp:270` static_assert;
  `tools/make_profile.py:33` (DR40); `tools/layer_budget_profile.py` refuses a layer count other than 48.
- Step 2 sites: `native_router.cu:435, 437` (pair gate), `route_prior.cu:87-90`, `kernels.cu:3249-3254` (route kernels 16 and 8),
  `expert_source.cpp:6099` (DR13), `remote_expert_opt.hpp:14` (DR14), `peer_experts.cpp:28` (DR15), `recheck_gate.hpp:97-103`
  (DR10), `mtp.cpp:182-184` (DR5), `expert_source.cpp:3163` (LAM1 512 x 10), `subfit_learn.hpp:27` (512 max, throws above),
  `geometry.hpp:134` (`kBuildMaxExperts = 512`).
- Step 2 test caveat: the twin for a different expert count does not exist in the unmodified engine. (128, 6) takes the
  generic `router_top10` path, so the router itself is the same on both sides, but the expert-count change has no exact
  unmodified twin: padded-twin.md section 3 considers the dummy-expert options (dummy logit, -1e30 row, NaN, -inf) and
  finds none exact for every token.
- Step 1 scorer: `tools/quant_quality.py` exists on this branch (checked). Its run and prompt modes were not read.
- Step 3 facts: the routed and shared FFN equality check (`gguf_reader.hpp:715-718`, independent of the table) refuses a
  routed 256 with shared 512 on the unmodified loader; that check has to be relaxed in step 3 for the FFN-256 model. The FFN kernels:
  `iq_kernels.cu:2604-2619` (tile, else generic fallback), `:3366-3368` (expdec `n_ff == 32*20`, not taken for 256),
  `:2772, 2874` (S26, only 2560/640), `moe_fused.cu:705-712` and `moe_mmq.cu:628-634` (canonical refuse),
  `kernels.cu:2399-2416` (`blob_dequant`, refuse_shape).
- Step 4 rows: DR33-DR38 (serve) and DR39-DR51 (tools).

## 9. Synthetic test models

The cutter named in the plan (`tools/geo_cut.py` on branch geo-cut) is not present. Checked: branch `geo-cut` points at the
same commit as `geo-map` (e7de63f2f) and contains no cut files. The design it would implement is in family-and-synthetic.md
(Q2d).

What the cutter does (design, from Q2d): block-aligned byte copies of whole tensors and whole expert blobs, no
requantization. Keep fewer layers (a multiple of 4, so the attention pattern stays aligned); keep a subset of experts
(`ne2` slice and the matching router rows); lower top-k (metadata only); cut the expert FFN from 512 to 256 (block-aligned:
gate and up keep the first 256 rows, down keeps the first 256 columns, one Q5_K block per row); 512 to 384 is not a byte
slice (Q5_K). The PLE table dominates the file size; its row cut has not been checked against the engine's hash path.
Recommended shape: 24 layers, 128 experts, top-6, FFN 256, nextn dropped, PLE rows cut. Roughly 5-8 GB.

What such tests prove: the model loads; both paths (prompt and decode) run without faults; the internal consistency of
the two paths; the FFN-256 model against its exact padded twin (FFN 512 with zero blocks: exact in the quant formats,
exact up to summation order if a kernel's reduction depends on K, padded-twin.md section 5).

What they cannot prove: output quality (cut weights are untrained, so a reference comparison only checks that two
implementations agree on the same cut file); a trunk change (n_embd, heads, GDN state); the real routing statistics of a real
third model; the expert-count change has no independent reference. llama.cpp is not built on this machine and building it
was not asked. The reference source exists at `/home/Projects/Strata/third_party/llama.cpp/src/models/qwen4exp.cpp`
(family-and-synthetic.md Q2c; read by the part file, not built). A reference run from an earlier build is recorded at
`/mnt/nvme/ref/ref_run_gpu.log` (0.4 tok/s, one answer); that build is gone.

## 10. What was read and what was not checked

Read in this pass: the six part files in full; spot-checks of the citations that carry the plan and the dangerous list
(all matched the source): `geometry.hpp:117-134`, `prefill/kernels.cu:2572-2583`, `fused_gr.cu:44-59`,
`recheck_gate.hpp:95-104`, `generate.cpp:1450-1453`, `serve/server.py:8226-8230`, `tools/layer_table.py:124-127`,
`tools/make_profile.py:31-34`, `include/strata/kernels/qsa.hpp:116-122`, `gguf_reader.hpp:633-636`. Grep-checked:
`gguf_reader.hpp` check lines (section 2), `geometry.hpp:270, 272` static_asserts, `family_layout.hpp:107`,
`generate.cpp:3208-3211, 4774, 4785`, and the existence of `tools/quant_quality.py`, `tools/layer_budget_profile.py` and
branch `geo-cut` (no cutter there). Other citations in section 4 are the part files' own and were not re-read, including
the gr_parity, qsa and SYCL lines in DR19-DR27.

Corrections found by the spot-checks: the expert-count check is at `gguf_reader.hpp:753` (core-host.md said 761; head-count
check at 745, not 751; ssm inner size check at 750, not 757). The part files disagree on the n_ff_shexp check line
(`:712-717` vs `:718`); the value is at :715.

Not checked (from the part files' own lists, not re-read here): the whole of `native_router.cu` (about 4500 lines, grepped
only); `verify.cpp` outside its shape sites; `src/qwen35/` (Qwen3.6 engine, family-gated, not read); the SYCL and Metal loader
gates (not read; SYCL and Metal are not built here); the `sycl/PORT-C.md` status (only quoted in the part file); the
`engine-side readers` of STRP, DF2P, LAM, RTR1, profile-learned.bin and prompt-cache files; `setup.py` beyond its family
table; numpy behaviour of the tool reshapes (inferred from the code, nothing run); the qsa_select caps, `dflash2.cu` TK_CHUNK_MAX
and `kv_q4.cu` head dim beyond the grep; the trunk tensor-name handling in `native_dense.cpp` beyond the rows cited.

Nothing was built, run, downloaded, pushed or stashed. No port 8095. No source file was modified. The part files are
committed unchanged under docs/geometry-map/.
