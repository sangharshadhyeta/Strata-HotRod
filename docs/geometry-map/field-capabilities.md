# Per-field capability map (second pass, read-only)

Scope: every ModelGeometry member plus n_expert, n_expert_used, n_ff_shexp, n_vocab, n_mtp_layers. Read-only:
nothing built, run, pushed or edited. Line numbers were re-checked by grep this pass; "first pass" = kernels-prefill.md.

Classes: **FIXED** = one value works; **INSTANCES** = listed values have a compiled instance, others refuse or take a
generic path; **PARAMETRIC** = any value within the stated limit. "Unguarded silent" = sites that would produce wrong
output with no message if the table check (`kShapeFields` / `match_supported_geometry`) were removed and the site has no
guard of its own. "UNSURE" = not traced.

## How the table is enforced today (context for every section)

- `read_geometry` (`include/strata/artifact/gguf_reader.hpp:634`) reads the keys; `check_architecture` (`:819`) calls
  `geometry_unsupported` (`:799`) which runs `match_supported_geometry` over `kShapeFields` (the 19 integer fields
  plus the RMS epsilon). That is the only load gate for these fields on the qwen4exp path.
- `compiled_geometry_mismatch` (`include/strata/core/family_layout.hpp:107`) repeats the same match and adds
  `family == Qwen4Exp` and `n_ff_shexp`. It is called from `src/program/generate.cpp:4774`.
- NOT in the table: n_expert, n_expert_used, n_vocab, n_mtp_layers, image_token_id, family (family is checked
  separately, above). Their only guards are the run-time ones listed per field.
- `read_geometry` own checks (no table needed): n_ff_shexp == n_ff (gguf_reader.hpp ~718), attention.value_length ==
  head_dim, ssm.inner_size == state x v_heads, n_head % n_head_kv, n_rot even and <= head_dim/idx_key_dim,
  expert_used <= min(n_expert, 64), nextn < block_count, compress_ratios length.

Note for the replacement design: the prefill loader gate `src/prefill/prefill.cpp:1953-1961` (N <= 2560, LR <= 320,
hc == 4, K) is separate from the table and stays in force regardless.

---

## n_embd (2560 / 2048)

- Class: **INSTANCES** for the fused and prefill kernels; **PARAMETRIC** (with limits) for the decode GEMV and gr paths.
- Limits and sites:
  - fused hyper-connection read: instances gr_q38 (2560, hc 4, lr 320) and gr_q4 (2048, hc 4, lr 256). Select
    `src/kernels/cuda/fused_gr.cu:49-58` (exit on no match, X1); per-instance `fused_gr_supported` is
    `fused_gr_body.inc:2407`.
  - PLE postops: `native_ple_postops.cu:322-346` throws for n_embd not 2560/2048 (X7). Clean.
  - gr_upmix: `um_instance` `kernels.cu:2934-2938`, exit on mismatch (X2).
  - native expert shape: `native_set_shape` `moe_fused_iq.cu:1466-1478`; other shapes get -1 and fall back (X6, F1).
  - grouped decode expert tiles: `iq_kernels.cu:2604-2619`, exact match else generic fallback (D5).
  - MMQ/fused canonical prefill experts: `moe_mmq.cu:628-633`, `moe_fused.cu:705-712` refuse (X5).
  - PARAMETRIC: `gr.cu` (`gr_read`/`gr_write` take `GrShapes`; `gr.cu:367, 431` throw on odd hc*n_embd),
    `shared_expert.cu` (n_embd a runtime argument; sigmoid vector path needs n_embd % 4 == 0, `shared_expert.cu:202`),
    `cvec.cu:103` (refuses n_embd > 4096), `native_expert.cpp:89` (refuses act > 4096 B, i.e. n_embd beyond ~3.5k).
- FIXED sites still present (compiled for 2560): `s2_expert_grouped.cu:39` H = 2560 with static_assert vs
  kCompiledGeometry (`:41`); `src/kernels/cpu/expert.hpp:36` H = 2560; `src/prefill/moe_f16_kq.cu:44`
  GU_NS = 2560/64; `moe_fused_iq.cu:1090, 1094, 1576` (2560 stride/grid, HIP only, behind `native_set_shape` -1).
- Unguarded silent sites (if the table went): none on the production path that I could find. The FIXED sites above
  are behind their own refusals: s2 callers are behind the canonical-pack gate (see caller Q1); the CPU expert kernel
  is behind `expert_layout_load` (`src/kernels/cpu/expert_layout.cpp:398-402`, canonical pack refused for shape other
  than 2560/640 unless native_experts.txt exists); `moe_f16_kq.cu` entry `covers()` (`:308`) checks quant types only
  (UNSURE whether NativeGeom shape is validated upstream).
- NG_N_EMBD = 2560 (ngram.hpp / `ngram.cpp:223-225`): the PLE table width is read from the file (first pass M19).
  UNSURE beyond that.

## n_layers (48 / 40)

- Class: **PARAMETRIC** with a build cap.
- Limits: <= `kBuildMaxLayers` = 48 (`geometry.hpp:133`), and n_layers % qsa_interval == 0 (`family_layout.hpp:100`).
  Enforced by static_assert only for the two shapes, not for a run-time value.
- Sites: `native_qsa_indexer.cu:305` refuses n_layers > `QsaIndexerLayers::kMax` (own guard). Loops over layers in
  `src/core/*.cpp` are run-time. Arrays sized from kBuildMaxLayers: UNSURE which ones (not enumerated).
- Unguarded silent: UNSURE. Only the table (and the `kBuildMaxLayers` comment in geometry.hpp) keeps a 49+ layer
  model out of the fixed arrays. Needs an explicit cap check at load.

## qsa_interval (4)

- Class: **PARAMETRIC** in the helpers (`is_qsa_layer`, `layer_kind`, `geometry.hpp` and `family_layout.hpp`); the
  kernels only see the layer kind. Limit: divides n_layers.
- Sites: `family_layout.hpp:100` (check), `geometry.hpp` `is_qsa_layer`. Other callers: UNSURE.
- Unguarded silent: a value other than 4 with the table removed would shift the QSA/GDN layer split; the
  `attention.compress_ratios` check (`gguf_reader.hpp` ~770) catches a mismatch with the file's own list. So the
  loader still refuses it once the compress-ratio array is present. Silent only if the file omits it (UNSURE).

## n_vocab (248320 for both)

- Class: **PARAMETRIC** (int range; ids are indices into it).
- Set from `tokenizer.ggml.tokens` count (`gguf_reader.hpp` ~729). Sites: `sampler.cu` (argmax sentinel = n_vocab,
  `:119-234`; bitmap `(n_vocab+31)/32`), `verify_kernels.cu:642-920` (`row_top_prob`), `mtp.cpp:1267-1409`
  (drafter sized by n_vocab_), `native_head.cpp:120-137` (embedding shape check: exact (n_embd, n_vocab)).
- image_token_id < n_vocab is checked (`gguf_reader.hpp:733`).
- Unguarded silent: none found. Not in the table, and the sites use it as a size. Limit to state: must fit int32
  indices (sampler uses int).

## rms_eps (1e-6 both)

- Class: **FIXED** for the QSA path, **PARAMETRIC** from the file elsewhere.
- `qsa_rms_eps()` returns the constant `1e-6f` (`include/strata/kernels/qsa.hpp:120`, "the one legal RMSNorm epsilon").
  Consumers in production: UNSURE (seen only in `qsa_parity.cpp:391`, `qwen4_attn_window_parity.cpp:291`).
  `layer.cpp:55` says the file value is used for both norms. `gr_read` takes `eps` per call (`verify.cpp:6570` sets
  `a.eps = EPS`).
- Table check: `match_supported_geometry` compares at f32 precision (`geometry.hpp:192-198`).
- Unguarded silent: any production consumer of `qsa_rms_eps()` with a file eps != 1e-6. Table is the only guard.

## ssm_state_size (S = 128)

- Class: **FIXED**.
- Sites: `native_gdn.cu:39` static_assert (own build check); `native_gdn.cu:103` throws unless S = 128 (own guard);
  `gdn.cu:155` refuses S > 128 (own guard; S < 128 behaviour UNSURE); `fused_gdn.cu:14`, `verify_kernels.cu:29`,
  `kernels.cu:28` (file-scope S = 128, used only under `gdn_is_qwen38`); `verify.cpp:3667` requires == 128 (own).
- Unguarded silent: none with its own check present; the `kernels.cu:28` constants are behind `gdn_is_qwen38`
  (`kernels.cu:3072`), which is a shape check on hv and conv only (not S). UNSURE whether a shape with S != 128 but
  matching hv/conv could reach them.

## ssm_k_heads (16 both)

- Class: **PARAMETRIC** with a limit on the ratio.
- Limits: the chunked GDN path needs hv / hk <= 3 (`kGdnChunkMaxVpk = 3`, `kernels.cu:927`; `gdn_chunk_shape_for`
  `:931-936` returns false otherwise and the generic recurrence runs: FALLBACK). The conv channel count depends on it.
- Sites: `kernels.cu:3072` (`gdn_is_qwen38`), `gdn_chunk_parity.cu:70,164` (tests), `read_geometry` conv-channel
  derivation (`gguf_reader.hpp` ~762).
- Unguarded silent: none found. The `HK = 16` literal in `kernels.cu:28` is under `gdn_is_qwen38` (see ssm_v_heads).

## ssm_v_heads (48 Qwen3.8 / 32 Qwen4)

- Class: **INSTANCES** with generic fallback.
- Instance pick: `gdn_is_qwen38(hv, conv_ch)` (`kernels.cu:3072`) selects the HV-literal kernels (`kernels.cu:1512-2055`,
  `HV` in strides, `:3127, 3135, 3142, 3165, 3238`); other shapes take the generic `gdn_rec_kernel` (`:3193`). First
  pass G4 says all six launch sites are under the guard; not re-read.
- `native_gdn.cu` takes `h_v` at run time (grid `dim3(h_v, 1, S/4)`), needs divisible head counts <= 65535 (`:103`).
- Unguarded silent: UNSURE for the six launch sites (see above). `verify.cpp:3667` does not check hv.

## ssm_d_conv (4)

- Class: **FIXED** at 4 as far as seen. UNSURE.
- Sites: `verify.cpp:3667` (own: requires == 4), `gdn_conv` (`kernels.cu:3102`, `refuse_shape`, EXIT on bad shape, first
  pass X4). Kernel-level d_conv use not traced.
- Unguarded silent: UNSURE; `verify.cpp:3667` is the only check seen.

## ssm_conv_channels (10240 / 8192, derived)

- Class: **INSTANCES** (the Qwen3.8 conv literal). `kernels.cu:28` C = 10240, `gdn_is_qwen38(hv, conv_ch)` (`kernels.cu:3072`)
  gates it; generic `gdn_rec_kernel` takes other channel counts. Derived in `read_geometry` (`gguf_reader.hpp` ~762) and
  checked as 2*S*HK + value_dim.
- Unguarded silent: none seen beyond the `kernels.cu:28` set (same as ssm_v_heads).

## ssm_value_dim (6144 / 4096, derived)

- Class: **FIXED per (S, hv)**, checked at load: `read_geometry` requires ssm.inner_size == S * time_step_rank
  (`gguf_reader.hpp` ~762, "the GDN kernels take square heads"). Table also compares ssm.inner_size (`kShapeFields`).
- Unguarded silent: none if read_geometry runs (it always does on the qwen4exp path).

## n_head (24 Qwen3.8 / 16 Qwen4)

- Class: **INSTANCES** on the group ratio, **FIXED** in one kernel.
- Limits: group G = n_head / n_head_kv must be 8 or 12 for the QSA attention (`qsa_prompt_attn.cu:2428-2441`, `:2296`
  static_assert on instances; `qsa_decode_attn.cu:182, 1326-1329` shape_supported returns false otherwise).
- FIXED: `native_flash_attn.cu:196-199` throws unless n_head == 24 (own guard); literals `/12`, `*2`, `24*256` at
  `:55, 62-63, 77, 93-94, 123-124, 174, 202, 206` are behind it.
- Sites: `qsa.cu:91-108` validate (n_head % n_head_kv, EXIT); `read_geometry` (`gguf_reader.hpp` ~745).
- Unguarded silent: the prompt attention's `return false` path (`qsa_prompt_attn.cu:2428-2441`) falls to a two-step path
  whose checks are UNSURE. The table is the only guard for any G other than 8/12 reaching a launch.

## n_head_kv (2 both)

- Class: **FIXED** in the prefill KV append. Elsewhere PARAMETRIC.
- FIXED site: `kv_append_kernel` `src/prefill/kernels.cu:2574-2582`: `(is_v ? V : K)[t * 512 + kvh * 256 + d]`,
  `row = (page * 2 + kvh) * page_size`, grid `dim3(T, 2, 8)` at launch `:2852`. Hard-codes 2 KV heads and head_dim 256.
  Callers: `src/prefill/prefill.cpp:2505, 3837, 3843, 4692, 4706` pass no kv-head or head-dim (first pass S1). Loader
  gate `prefill.cpp:1953-1961` does not check n_head_kv.
- PARAMETRIC: `kv_q4.cu:104-236` (kv_heads, head_dim are arguments; grid from s.n_head_kv), `kv_q8.cu:115-127`
  (parametric), `qsa.cu:91-108` (validate), `native_flash_attn.cu:196` (throws unless 2).
- Unguarded silent: **`kv_append_kernel` (prefill, S1)**. Any n_head_kv != 2 corrupts KV rows with no message. Also the
  KV-cache layout sizing in `src/core/layout.cpp` (UNSURE if it uses n_head_kv).

## head_dim (256 both)

- Class: **FIXED** for prefill KV and the attention flash path; INSTANCES (128 or 256) for rope and dflash2;
  PARAMETRIC (multiple of 32 or 4) for kv_q8/qsa validate.
- FIXED: `kv_append_kernel` (above, S1); `native_flash_attn.cu:196` (throws unless 256); `kv_q4.cu:178-181`
  `need_256` (exits; the Hadamard transform is 256); kernels.cu A-D5 default `head_dim = 256` (`prefill.cpp:4737,
  4907` pass g.head_dim, so latent).
- INSTANCES: `native_rope.cu:186-192, 224` (128 or 256, n_rot 64; refuses otherwise); `dflash2.cu:713, 753` (128 or
  256, throws); `qsa_decode_attn.cu:1329` (== HD).
- PARAMETRIC with limits: `qsa.cu:91-108` (head_dim % 4), `kv_q8.cu`.
- Unguarded silent: `kv_append_kernel` (S1). Others refuse on their own.

## n_rot (64 both)

- Class: **INSTANCES** (64 only) in rope and indexer; **PARAMETRIC** in the generic QSA validate.
- Sites: `native_rope.cu:186-192, 224` and `native_rope_apply` (`:~190`, `n_rot != 64` throws); `native_qsa_indexer.cu:37`
  static_assert and `:274, 305, 344` (s.n_rot != ROT, own refusal); `qsa.cu:91-108` (even, <= head_dim and idx_dim);
  `gguf_reader.hpp` ~785 (even, <= head_dim, <= idx_key_dim).
- Unguarded silent: UNSURE for the prefill/decode rope callers not traced (`qsa_select.cu` and `prefill.cpp` rope
  calls). Rope with n_rot 64 is the only value the native path accepts, so a different value refuses there.

## idx_q_heads (4 both)

- Class: **FIXED**.
- Sites: `native_qsa_score.cu:33` (static_assert), `:197-199` (throws unless 4, own guard); `qsa_select.cu:22`
  (static_assert), `:2588-2589` (`qsa_select_shape_supported`, predicate); `native_qsa_indexer.cu:37, 274`
  (static_assert, own refusal); `native_qsa_score_shape_supported` `:217`.
- Unguarded silent: callers that ignore the shape predicate: UNSURE (predicates exist; caller check not verified).

## idx_key_dim (128 both)

- Class: **FIXED**, same sites as idx_q_heads (`native_qsa_score.cu:33, 197`, `qsa_select.cu:22`,
  `native_qsa_indexer.cu:37, 274`).
- Unguarded silent: same caveat as idx_q_heads.

## idx_block (4 both)

- Class: **FIXED** (pooled key per 4 cells). Sites: `native_qsa_score.cu:33, 197`, `qsa_select.cu:22`,
  `native_qsa_indexer.cu:37, 274-344`, `native_flash_attn.cu:196` (requires 4; own throw); `qsa.cu:91` validate
  requires idx_block >= 2 only (EXIT).
- Unguarded silent: `qsa.cu` accepts any block >= 2, so a shape with block 2 would pass that validate; the kernels
  above (FIXED 4) refuse. UNSURE whether the non-native QSA path uses the value without its own refusal.

## idx_top_k (2048 both)

- Class: **FIXED** at 2048 for the native score, **PARAMETRIC** (`idx_top_k < 256` refused) in the flash attention.
- Sites: `native_qsa_score.cu:197` (`!= 2048` throws, own guard); `native_flash_attn.cu:196` (requires >= 256);
  `qsa.hpp:112`, `read_geometry` (compares only in `kShapeFields`); `qsa_select.cu` TS_CAP = 4096 (`:2295`, UNSURE).
- Unguarded silent: any non-native selection path that uses idx_top_k as a budget without a check: UNSURE. The
  native flash attention accepts 256..n without matching the selection budget.

## hc (4 both)

- Class: **FIXED** (4) in the prefill and fused paths; PARAMETRIC for the decode gr kernels.
- FIXED: `kernels.cu:27` HC = 4 (prefill hyper-connection); loader gate `prefill.cpp:1955-1956` refuses hc != 4
  (not the table: it stays in force with or without it). `fused_gr_body.inc:43-46, 455, 1495, 2652` (HC == 4
  static_assert, GR_HC); `fused_gr_supported` checks hc == HC (`fused_gr_body.inc:2407-2409`).
  `native_ple_postops.cu:40-42` (H == hc static_assert).
- PARAMETRIC: `gr.cu` (hc run-time; `gr_read` thread count `32*hc` at `:391`; `gr_write_kernel` uses `s.hc` shared
  memory `:283`).
- Unguarded silent: none found while the prefill loader gate stays. Without the table, the fused path still refuses
  (fused_gr_supported), and gr.cu handles any hc up to shared-memory limits (not checked).

## hc_lr (320 Qwen3.8 / 256 Qwen4)

- Class: **INSTANCES** (fused gr, upmix) and **PARAMETRIC** (gr.cu loops).
- Sites: `fused_gr.cu:49-58` and `fused_gr_body.inc:2407` (instance pair (2560, 4, 320) / (2048, 4, 256)); `fused_gr_body.inc:2221`
  `if (LR != 320) return false` (G5, sub-path refusal); `kernels.cu:2933` UM_LR_Q38 = 320, UM_LR_Q4 = 256 (`um_instance`,
  X2 exit); `gr.cu:241` (`for k < hc_lr`), `gr.cu:367, 431` (throws unless hc_lr even); `prefill.cpp:1953-1961` (LR > 320 refused).
- Unguarded silent: UNSURE for the `fused_gr_body.inc:2221` sub-path (it refuses by return). `gr.cu` loops take any
  even value, so no silent path found.

## n_expert (512 Qwen3.8 / 256 Qwen4; pruned variants may ship fewer)

- Class: **INSTANCES** for the exact pairs (512, 10) and (256, 8); **PARAMETRIC** (1..512, `kBuildMaxExperts`) for the
  stand-in, mask and tally kernels.
- Limits: `route_cfg_set_experts` 1..512 and k 10 or 8 (`native_router.cu:928-929`, throws); `generate.cpp:3227`
  refuses n_expert < 1 or > `kBuildMaxExperts`; `prefill.cpp:917, 966` buffers sized by `kBuildMaxExperts`.
- Instances: `native_router.cu:435, 437` (`native_router_topk_supported`: (512,10) or (256,8)); `route_kernel<16>` /
  `<8>` at `kernels.cu:3249-3254`, generic `router_top10` otherwise (n_expert in (64, 512], k <= 32, first pass D8);
  `route_prior.cu:87-90` (512 and 10 only, EXIT); learner `native_router.cu:3375-3380` (throws for other ne).
- Hard-coded 512 literals: `native_router.cu:66, 232, 376-387` (512 x 4, 10 x 4 buffer sizes), `:2227-2228` (legacy
  learner file constants); kernels at `:976-1085` are template<NE, K> (PARAMETRIC).
- Unguarded silent: `native_router.cu:66, 232` (route_warp_top10 with `blockIdx * 512` and `tk * 10`) only reached when
  the pair is (512, 10) per `:435/437`. `:990` (`acc[10 * NE + e]`) is templated, so no literal risk.
- Refusal on its own: `route_k_supported` and `native_router_topk_supported` (exact pairs). `verify.cpp:3667` checks
  `ss.k != g.n_expert_used` and `route_k_supported` (own).

## n_expert_used (10 Qwen3.8 / 8 Qwen4)

- Class: **INSTANCES** (K = 10 or 8) with generic fallbacks.
- Sites: `native_moe.cu:165-177, 205, 228-232, 248` (vec4_k_supported; throw requires 8 or 10; D10); `kernels.cu:3442-3450`
  (`moe_combine` k == 10 / k == 8, else generic k 1..32, D11; `refuse_shape` for k outside 1..32, X4); `kernels.cu:3247`
  `route` k refuse; `native_router.cu` (K picks, pair-gated); `set_model_top_k` (`generate.cpp:5323`, rank bounds).
- Hard-coded: `prefill.cpp:4973` `o.ids.resize(h[2] * 10)` in the debug route-override reader (S4, silent only with
  `STRATA_DBG_ROUTE_OVERRIDE`).
- Unguarded silent: S4 only (debug env). `verify.cpp:3667` checks equality with the file's value and route_k_supported.
- Loader: `expert_used <= min(n_expert, 64)` (`gguf_reader.hpp`).

## n_ff (640 Qwen3.8 / 512 Qwen4)

- Class: **FIXED** in the canonical Q2_0 kernels; **INSTANCES** elsewhere.
- FIXED sites: `s2_expert_grouped.cu:40` FF = 640 with static_assert (`:41`) and `FF % 32 == 0` (`:1209`); `expert.hpp:37`
  FF = 640 (CPU canonical); `moe_mmq.cu:97-111, 628-634`, `moe_fused.cu:233, 421, 705-712` (refuse != 640; X5);
  `kernels.cu:2399-2416` blob_dequant (refuse_shape, X4).
- INSTANCES: S26 (`iq_kernels.cu:2772, 2874`, only the 2560/640 tile sets s26, D7); expdec `ED_HB = 20` (`n_ff == 32*20`,
  D6, runtime check `:3366-3368`); expert tiles `iq_kernels.cu:2604-2619` (D5, generic fallback); `native_set_shape`
  (D4, -1 refuse for HIP).
- `moe_f16_kq.cu:44` GU_NS, D_NS = 640/64 literal (K-quant f16 path) - entry `covers` checks quant types only (UNSURE).
- Unguarded silent: `s2_expert_grouped.cu:40` (canonical, see caller Q1); `expert.hpp:37` (CPU, guarded by
  `expert_layout_load`); `moe_f16_kq.cu:44` (UNSURE).

## n_ff_shexp (640 / 512)

- Class: **PARAMETRIC** with a fixed relation: must equal n_ff in this build.
- Checks: `gguf_reader.hpp:~718` (read; refuses if != n_ff); `family_layout.hpp:126` (compares with the supported
  geometry's n_ff_shexp, via `compiled_geometry_mismatch`, `generate.cpp:4774`).
- Sites: `shared_expert.cu` (runtime n_ff), `prefill.cpp:163` (`d.FF_SHEXP`), `q36_engine.cu:1357, 1697, 1880` and
  `q36ref.cu:568, 611` (qwen35moe path, own loader), `lora_adapter.hpp:132-134`.
- Unguarded silent: none with the read check in place (it is independent of the table).

## n_vocab - see above. n_mtp_layers (0 both; Qwen3.6 blk.40 = 1)

- Class: **PARAMETRIC** (0 <= nextn < block_count).
- Checks: `gguf_reader.hpp:703-716` (refuses nextn < 0 or >= block); `family_layout.hpp:81, 268`; `q36_engine.cu:1030`
  (`has_mtp`); `gguf_reader.hpp:762` (blocks = n_layers + n_mtp_layers for compress_ratios).
- MTP path: `src/core/mtp.cpp` uses `fused_gr_read_multi` (`:1658, 1805, 1949, 1960`, instance-global, see caller Q2)
  and the grouped s2 kernel (`:1905`, canonical branch only; native branch at `:1880-1895`).
- Unguarded silent: none found (not in the table; the read check bounds it). The MTP block is not compared to the
  file's shape beyond the layer count (geometry.hpp:79 comment).

## image_token_id (248056 both; -1 = none)

- Class: **PARAMETRIC** (0 <= id < n_vocab), -1 = pictures refused.
- Sites: `gguf_reader.hpp:729-741` (read; checks < n_vocab); `generate.cpp:14195, 15998` (refuses pictures on -1).
- Unguarded silent: none.

## family (Qwen4Exp for both)

- Class: **FIXED** (Qwen4Exp only on the qwen4exp path).
- Sites: `family_layout.hpp:107-110` (refuses non-Qwen4Exp; generic path), `model_family.hpp`; `generate.cpp:4802,
  4803, 5491` branch on it (Qwen4Exp arch name). `q36ref.cu:483`, `q36_engine.cu:964` check Qwen35Moe.
- Unguarded silent: `generate.cpp` branches assume Qwen4Exp in some places (4802 calls `set_trunk_layers` only for
  Qwen4Exp, so that one is safe). UNSURE for the rest.

---

## Caller questions

**Q1. Is `s2_expert_grouped.cu` (H 2560 / FF 640 static) reachable for the 2048 model?**

Production call sites (grep, non-parity):
- `src/core/session.cpp:909` `moe_hit_grouped_s2_dev` (the hit path inside the session's token capture). The window
  shown (895-909) has no canonical check of its own. UNSURE whether `hits` is built only for a canonical pack.
- `src/core/expert_source.cpp:8375, 8378` (`moe_hit_grouped_s2_cpu_order` / `moe_hit_grouped_s2`). Gates: `:5988-5991`
  (`n_embd != H` refuse, single-token path); `:8286-8291` (refuses a native pack, token-graph path).
- `src/core/verify.cpp:6013` and `src/core/mtp.cpp:1905` (`moe_grouped_s2`): each is the `else` of a native branch
  (`lay.native` / `native_`). Canonical branch only.
- `src/core/remote_experts.cpp:327-332`: `if (lay.native) ... else moe_grouped_s2`. Canonical only.
- `src/core/peer_experts.cpp:170` only sizes scratch (`moe_hit_grouped_scratch_bytes(CAP, hid_, ff)`, runtime).

Gate that actually keeps 2048 out: `expert_layout_load` (`src/kernels/cpu/expert_layout.cpp:398-402`): a pack with no
`native_experts.txt` is refused unless model_embd/model_ff == 2560/640; `generate.cpp:4480` calls it with the model's
n_embd and n_ff. So a 2048 model with a canonical pack fails at load. The kernel itself has no run-time shape argument
and no check (the static_assert is compile-time only, against kCompiledGeometry).

Answer: not reachable for the 2048 model through the production loader, but only by a loader gate, not by the kernel.
If `expert_layout_load` were bypassed, `moe_hit_grouped_s2*` would read 2560-wide rows silently. `session.cpp:909`
is the one call site whose own gate I did not confirm.

**Q2. Is `fused_gr`'s instance read before `fused_gr_select` (generate.cpp:5322) on any path?**

- On the generate path: no. `layer_set_fused_gr` (`generate.cpp:5234`) only sets a flag (`layer.cpp:499`). No
  `fused_gr_read*` call sits in src/program between 5234 and 5322 (grep). `fused_gr_check` runs in Verifier init
  (`verify.cpp:3513`), after the select. So production readings use the selected instance.
- Silent combination (no path found in production): `fused_gr_supported(n_embd, hc, hc_lr)` (layer.cpp:1603, 1742;
  verify.cpp:3667, 4615) dispatches on its arguments (`fused_gr.cu:62-63`), but `fused_gr_read*` dispatch on the
  process-global `g_fused_gr_instance` (`fused_gr.cu:46, 60`, default 0 = Qwen3.8). So for a 2048 model, the guards
  pass (instance 1 supports it) while the read uses instance 0 if `fused_gr_select` never ran.
- Non-generate callers with no select in sight: `src/kernels/gr_parity.cpp:371, 374, 386, 411, 440, 443` (select
  only at `:851, 857` for its own sweep), `hc_persist_parity.cpp:112-113`, `cvec_parity.cpp:173`,
  `fused_gr_bench.cpp:118-253`. These are tests/benches, so not production, but they would be silently wrong for N=2048.
- Recommendation for the table replacement (for the design): make the selected instance a per-model argument or refuse
  reads when the global is unset.

**Q3. `gr_write` calls in `src/core/layer.cpp` and `src/core/verify.cpp` (`src/program/verify.cpp` does not exist; the
file is `src/core/verify.cpp`): sizes or defaults?**

- `layer.cpp:1610, 1675, 1743, 1746`: pass an explicit `GrShapes gs0 / gs` built from g (n_embd, hc, hc_lr). Sizes
  passed, no defaults. (Overload is `gr.hpp:126` for the decode path.)
- `verify.cpp:4761, 4771, 6328, 6334`: `gr_write(Rt(t), ..., gs, ...)` with `gs` a GrShapes (explicit). `verify.cpp`
  has no call to the prefill-namespace `gr_write`. The verify fused reads (`verify.cpp:4812, 6571, 6591, 6608`) use
  `fused_gr_read_multi` with the instance global (Q2).
- `mtp.cpp:1927`: explicit `gs`.
- The prefill overload `gr_write(float* R, ..., int64_t n_e = 2560)` (`include/strata/prefill/kernels.hpp:71`,
  definition `src/prefill/kernels.cu:3064`) takes the default only if a caller omits it. Every prefill.cpp call I saw
  passes N (`prefill.cpp:6529, 6628`), and the `gr_write_norm_rs` calls (`prefill.cpp:6571, 6624`) pass N too. So the
  default is latent. The prefill loader gate (X3) bounds N <= 2560.

## Not verified (explicit)

- Every literal in `native_router.cu` beyond the list above (about 4500 lines; grep only).
- `qsa_select.cu` caps (TS_CAP, SP_CH) and `dflash2.cu` TK_CHUNK_MAX (first pass M8, M18): not resolved.
- `kv_q8.cu` head_dim handling beyond the grid expression; `layout.cpp` KV sizing (n_head_kv / head_dim use).
- `moe_f16_kq.cu` NativeGeom shape validation upstream of `gate_up`/`down` (`:312, :327`).
- `sampler.cu` beyond the argmax sentinel logic.
- `latent.cu`, `loop_adapter*.cu`, `subfit_*.cu`, `gr.cu` beyond the lines cited: grepped only, no shape literal beyond
  those listed.
- Not built, not run. No GPU, no port 8095, no push, no source edits. Only this file was written.
