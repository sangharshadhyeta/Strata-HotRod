# Host-side geometry map: core, program, qwen35, spec, ngram, plan, latent, platform, artifact

Read-only survey (branch geo-map, checkout /home/Projects/Strata-geo-map). Nothing built, nothing run, no source changed.
Shapes: A = Qwen3.8 (kCompiledGeometry: n_embd 2560, 48 layers, 512 experts, top-8/10, FFN 640), B = Qwen4-35B (kQwen4Geometry: 2048, 40 trunk + 1 nextn, 256 experts, top-8, FFN 512).
A third shape = any other (n_embd, layers, experts, top-k, ffn) that passes `match_supported_geometry` once it is added to the table.

Classes: TRUE CONSTANT (a real format/instruction constant), ONE MODEL'S SIZE (dangerous), MAXIMUM (array capacity, guarded or not), INSTANCE SELECTOR (picks a per-model path), NOT GEOMETRY (skipped, counted).
Failure modes: SILENTLY WRONG, CRASH/OOB, EXITS, REFUSES CLEANLY (message), NOT REACHED.

## Summary (read first)

Verdict: the load path is shape-driven almost everywhere and refuses cleanly by metadata key. The shape that is NOT driven by the file is the table itself (geometry.hpp) plus the defaults in `read_geometry` (kCompiledGeometry). A third shape needs: a table entry (4 coordinated edits: GeometryId, count, names, array), a metadata-complete file (all 19 `kShapeFields` keys present), and the kernel predicates in src/kernels and src/prefill (other agents' scope) to accept its shape. In scope, no silent wrong answer was found on the live (--native) path for a shape that passes the table match; the silent items are statistics, tools, and one default-inheritance hole.

Counts (rows in sections A-F, one row = one finding or one grouped pattern):
- Load path (A): 32 rows. Tagged REFUSES CLEANLY: 14. Tagged ONE MODEL (default or single-shape): 8. The rest are TRUE CONSTANT or INSTANCE SELECTOR.
- Compile-time maxima (B): 32 rows. Tagged MAXIMUM: 19; tagged ONE MODEL: 7 (top-k 10, 512 experts, 2560x640 legacy, 48x512 legacy identity, rank slots); tagged REFUSES CLEANLY: 11. CRASH/OOB reachable: 0.
- Subsystems and side files (C): 20 rows. Rows tagged REFUSES CLEANLY: 11. NOT checked or shape-only: C5 (write-only), C13 (unsure), C14 (same-shape models share), C16/C17 (no shape in header; tools).
- Literal sweep (D): 27 rows; ONE MODEL: 8, REFUSES CLEANLY: 6, NOT REACHED: 2. Real hits classified (of 351 raw lines; the rest are powers-of-two buffers, MiB thresholds, quant tables, CLI text, log widths, comments).
- cpu::H/FF/NE/BLOB (E): 15 rows; ONE MODEL: 10 (of which E1-E4 are defaults a driver overwrites or no caller uses); REFUSES CLEANLY: 3. Unguarded uses on a native path after commit c811e1ae3: 0 (all native strides read `lay.fmt[layer].n_embd`, expert_source.cpp:7733 and the Hin/Hout uses after it).
- Tensor names (F): 9 rows. No fused-vs-separate hyper-connection inject branch exists; the only fused/separate split is attn_qkv_gate, decided by name suffix plus metadata rows.

SILENTLY WRONG (or silently incomplete) rows, first:
- A1 include/strata/artifact/gguf_reader.hpp:635 `read_geometry` starts from `kCompiledGeometry`; 14 optional keys silently keep Flash-Next values when absent (narrow hole: a file omitting an optional key whose true value differs from the default and equals some table entry's value).
- A24 src/plan/plan_main.cpp:58,65 and src/core/device_main.cpp:87 `plan::Geometry{}` (Flash-Next: 48 layers, 256 head_dim, 48 v-heads, 10240 conv channels) used for the planner; tool output wrong for any other shape.
- A28 src/core/dflash2.cpp:183-184 `kCausalGqa = 8`: causal-drafter fallback when the pack has no `causal` line (GQA 4-7 shapes would pick non-causal).
- B25 include/strata/core/recheck_gate.hpp:97-103 `rank_slot`: ranks 3-9 only (top-10 baked in); ranks >= 10 never counted; top-8 leaves slots 5-6 empty (verify.cpp:8829-8908 attribution).
- C14 include/strata/core/standin_pool.hpp:150-165 STSL file is keyed by layers and experts only, not by identity: two different models of the SAME shape share it.
- C16 src/core/expert_source.cpp:7121-7130 RTR1/RTR2 router-trace records carry no shape in the header (tools/predictor reads them; out of scope).
- D2 src/program/generate.cpp:1452 `layer < 48` silently drops routing-trace records for any shape above 48 layers (NOT REACHED while kBuildMaxLayers = 48).
- E1 include/strata/core/expert_source.hpp:562-563 `n_expert = cpu::NE`, `n_embd = cpu::H` defaults: silently 512/2560 if a driver forgets to set them (generate.cpp:8511-8513 does set them; none found elsewhere).
- Warned-but-untracked (not silent): B3 expert_source.cpp:6179 `kMaxExperts = 512` skip/shadow tables untrack experts past 512 (warned once, :7487-7489); verify.cpp:5821 and :3920 turn two features OFF above 512 experts silently.

CRASH/OOB: none reachable in scope. Arrays indexed by layer (B4: `kLayerMultCap = 256`) and experts (B3) are bounded by the table (48 layers, 512 experts) or by a clamp; the static_asserts (geometry.hpp:264-273) and the runtime guards (generate.cpp:3227, expert_source.cpp:7719, 7492, peer_experts.cpp:247, remote_experts.cpp:266) cover the rest.

REFUSES CLEANLY (exact messages): section G, 47 entries (load path, kernel shape refusal, side files, drafter, session). Most important for a third shape: `qwen4exp.<key> = X, the kernels are built for <name> (M); the supported geometries are Qwen3.8-Flash-Next and Qwen4-35B-A3B` (gguf_reader.hpp:799-815, the list text is hard-coded), and `<kernel> has no instance for <shape>; this build cannot run this model's shape with it` (generate.cpp:3208).

Side-file shape rule (answer to point 3): every side file that carries a shape header is checked on read and refused or ignored with a message (profile STRP, layer-live, layer-shadow, slot-share, subfit, LAM, LRC, session, experts.txt, SPSC). Exceptions: standin STSL (shape only, no identity), RTR trace and cap-*.bin (no shape in header), STSB sample header (read, caller comparison not found), and LSK2 layer-skips.bin (written, never read by the engine).


## A. Load path: where the geometry is read, matched, refused, branched on

| # | file:line | what | class | failure mode for a third shape |
|---|---|---|---|---|
| A1 | include/strata/artifact/gguf_reader.hpp:635 | `read_geometry`: starts from `g = core::kCompiledGeometry`, then reads 20 keys (keys table :658-682). 6 keys are REQUIRED (block_count, embedding_length, expert_count, expert_used_count, attention.head_count, attention.head_count_kv); the other 14 are OPTIONAL and silently keep the Flash-Next default when absent | ONE MODEL'S SIZE (default) | SILENTLY WRONG only for a file that omits an optional key whose true value differs from the Flash-Next default AND whose default happens to equal some table entry's value (narrow). Otherwise the match refuses. Needs: every shape file must carry all 20 keys, or the reader must refuse a missing key. |
| A2 | gguf_reader.hpp:695-704 | nextn (`qwen4exp.nextn_predict_layers`): trunk = block_count - nextn; absent = 0 | TRUE CONSTANT (format) | OK. Note the trunk count is what all later code calls `n_layers`. |
| A3 | gguf_reader.hpp:762 | compress_ratios sized `g.n_layers + g.n_mtp_layers` | TRUE CONSTANT | OK |
| A4 | gguf_reader.hpp:720-737 | only the table's compile-time-equal keys are checked; `ssm.inner_size`, `n_head % n_head_kv`, `expert_used_count <= 64`, `rope.dimension_count` checks | TRUE CONSTANT | OK; `expert_used_count > 64` refuses (router limit) |
| A5 | gguf_reader.hpp:799-816 `geometry_unsupported` | the table match; refusal text hard-codes the list "Qwen3.8-Flash-Next and Qwen4-35B-A3B" | INSTANCE SELECTOR (text) | REFUSES CLEANLY, but a third shape must edit this string (it does not come from the table). |
| A6 | gguf_reader.hpp:820-829 `check_architecture` | qwen35moe -> its own guard; else read_geometry + geometry_unsupported | INSTANCE SELECTOR (family) | OK |
| A7 | include/strata/core/geometry.hpp:117-124, :127-129 | GeometryId enum (2 entries), `kSupportedGeometryCount = 2`, names, `kSupportedGeometries[]`; `supported_geometry(id)` indexes by id | INSTANCE SELECTOR (table) | adding a shape = bump count + enum + names + array (4 edits, all must agree; count is a separate literal, not `sizeof`) |
| A8 | geometry.hpp:144-164 `kShapeFields` | the 19 integer fields compared exactly (embedding_length, block_count, full_attention_interval, ssm.*, attention.*, rope.dimension_count, indexer.*, compress_ratios, hyper_connection.*, expert_feed_forward_length). NOT compared: expert count, top-k, nextn count, vocab, `n_ff_shexp` (separately), rms_eps (separately, f32 tolerance) | TRUE CONSTANT (comparison list) | the matcher only sees the table: a shape that differs in any of these 20 fields is REFUSED (names the first differing field of the closest entry). Expert count/top-k are not in the match, so a 256-expert file with otherwise Qwen4 geometry is accepted by the match (as intended). |
| A9 | geometry.hpp:179-215 `match_supported_geometry` | exact match on all 19 fields + rms_eps at 1e-6 | TRUE CONSTANT | REFUSES CLEANLY (closest-entry message) |
| A10 | include/strata/core/family_layout.hpp:81-104 `geometry_from_gguf` | qwen35moe branch: defaults from `ModelGeometry{}` (Flash-Next) then `num()` for present keys; `g.hc = g.hc_lr = 0`, `idx_q_heads = idx_key_dim = 0` for qwen35 | ONE MODEL'S SIZE (qwen35 defaults) | not reached for qwen4exp; for qwen35 missing keys keep Flash-Next defaults, but check_architecture_qwen35moe requires the 17 keys present first (gguf_reader.hpp:602-625) so OK |
| A11 | family_layout.hpp:107-133 `compiled_geometry_mismatch` | family must be Qwen4Exp (refusal "the model is X, this engine's kernels are built for Qwen4..."), then match, then `n_ff_shexp` equality | INSTANCE SELECTOR | REFUSES CLEANLY. Called only by generate.cpp:4774. |
| A12 | src/program/generate.cpp:4763-4790 | the --native start: geometry_from_gguf -> compiled_geometry_mismatch -> kernel_shape_refusal; each prints "strata generate: <preset>: <msg>" and returns 1 | - | REFUSES CLEANLY |
| A13 | generate.cpp:4748-4752 | with NO --native, `g` stays kCompiledGeometry and `K = g.n_expert_used` = 10: the shape is never read from any model file on this path | ONE MODEL'S SIZE (default) | Not a load of a third shape at all; the canonical pack path is Flash-Next only (see E1). SILENTLY WRONG only if a non-native run is pointed at a model of another shape: not checked here (unsure what the canonical pack loader then validates; expert_layout_load refuses non-2560/640 canonical packs). |
| A14 | generate.cpp:4209-4222 | `--native`: `model_family_not_supported(family)` for families with no engine path (qwen35moe) -> "--native X: <why>" exit 2 | INSTANCE SELECTOR | REFUSES CLEANLY |
| A15 | generate.cpp:8511-8513 | Drive/ExpertDispatch fields `n_expert`, `n_embd`, `n_layers` set from `g` | - | OK; they default to cpu::NE / cpu::H / 0 in expert_source.hpp:562-564 if a driver forgets (none found). |
| A16 | generate.cpp:5322-5327 | `fused_gr_select(n_embd, hc, hc_lr)`, `set_model_top_k(k)`, `lowrank_set_shape(n_embd, n_ff, n_expert, n_layers)`, `layer_skip_set_experts(n_expert)` | - | OK (all shape-driven). |
| A17 | generate.cpp:5328-5330 | `native_set_shape(n_embd, n_ff)` (only under STRATA_PREFILL_MMQ): "the native fused prompt experts are for n_embd 2560 / n_ff 640 (Qwen3.8), or 2048 / 512 (Qwen4...)" printed, not refused | INSTANCE SELECTOR (message lists the two shapes) | falls back to MMQ/FP16 path for a third shape; prints a note. Not a refusal. |
| A18 | generate.cpp:5370-5378 | PLE table width: `16 * ple_table.dim() != n_embd` -> "the PLE table is W values wide; 16 heads of it give X, not n_embd Y" exit 1 | derived check | REFUSES CLEANLY |
| A19 | generate.cpp:4480-4481 | `expert_layout_load(o.pack, g0.n_layers, g0.n_expert, err, g0.n_embd, g0.n_ff)` (only caller) | - | OK: passes the model's widths. |
| A20 | src/kernels/cpu/expert_layout.cpp:388-399 (out of scope, read for the refusal) | canonical pack (no native_experts.txt) with m_embd/m_ff != 2560/640: "this model is M/F (n_embd/expert FFN) and its pack has no native_experts.txt: the canonical Q2_0 expert kernels are compiled for 2560/640" | TRUE CONSTANT (refusal) | REFUSES CLEANLY. A native pack of a third shape takes its widths from the file (header v6/v7). |
| A21 | generate.cpp:4802 | `if (g.family == Qwen4Exp) NativeDense::set_trunk_layers(g.n_layers)` | INSTANCE SELECTOR (family) | OK for both qwen4exp shapes; a qwen4exp shape with an in-file nextn block gets the trunk limit. Default 0 = no limit (native_dense.cpp:40): if this line were skipped, blk.<trunk> (the nextn block) would be loaded as a layer. |
| A22 | generate.cpp:3775-3783 | `--lora`: `load_adapter(o.lora, kCompiledGeometry, ...)` ALWAYS, then always refuses ("the run-time apply is not built yet") | ONE MODEL'S SIZE | REFUSES CLEANLY, but for a Qwen4 model the adapter is checked against the Flash-Next shape: the reason printed is wrong for a Qwen4 adapter. (Not silent.) |
| A23 | src/core/load_main.cpp:25-73 | tool table {qwen38: 42/42/42, qwen4: 12/12/13} keyed by name; `supported_geometry(id)` | INSTANCE SELECTOR (tool) | tool only; a third shape is not in it -> NOT REACHED by the engine. |
| A24 | src/core/device_main.cpp:87, src/plan/plan_main.cpp:58,65 | `plan::Geometry{}` (plan.hpp:24-54: n_layers 48, head_dim 256, ssm_v_heads 48, ssm_conv_channels 10240, indexer 4/1/128) used as the shape of the planner | ONE MODEL'S SIZE | SILENTLY WRONG for the planning tools' output on any other shape (no engine path reads it). |
| A25 | src/core/native_head.cpp:28-46 | head: n_in % 256, output.weight shape == (n_in, n_out); message "expected a natively supported output.weight with the canonical head dimensions" | derived | REFUSES CLEANLY (message word "canonical" is misleading; the check is against the caller's dims). |
| A26 | native_head.cpp:120-133 | embedding: `token_embd.weight` shape == (n_embd, n_vocab), `n_embd % 256` | derived | REFUSES CLEANLY |
| A27 | src/core/dflash2.cpp:170-177 | the drafter pack (its own header `hidden`, `heads`, `head_dim`): "dflash2: unsupported pack geometry (head dim 128 or 256, query heads a multiple of 4 per K/V head, 512-wide GEMM tiles, selector rank 256)"; `window_+16 > kRing (2064)` | ONE MODEL'S SIZE (drafter pack family) | REFUSES CLEANLY. The drafter's shape is its own pack's, so a third target shape needs its own drafter pack. |
| A28 | src/core/dflash2.cpp:183-184 | `kCausalGqa = 8`: causal drafter if `NH >= 8*NKV` (fallback when the pack has no `causal` line) | ONE MODEL'S SIZE (heuristic) | for a third shape with GQA 4..7 the fallback picks non-causal: SILENTLY WRONG (unless the pack carries the cfg line, which the converter writes). |
| A29 | src/core/mtp.cpp:186-215 `read_expert_index` | drafter's experts.txt: refuses "mtp: <dir>/experts.txt is N experts of X x Y, the model is A x B" when n_embd/n_ff differ; `top_k` must be in 1..ne | derived | REFUSES CLEANLY |
| A30 | mtp.cpp:182-183 | `ExpertIndex` defaults `ne = 512`, `k = 10`, blob = cpu::BLOB when experts.txt is absent | ONE MODEL'S SIZE (default) | a drafter dir without experts.txt for a 256-expert target: `experts.bin` size check (mtp.cpp:507 "experts.bin is shorter than 512 blobs") REFUSES CLEANLY; a larger file than 512 blobs would be read with the wrong blob size: unsure, not seen. |
| A31 | mtp.cpp:933 | "strata mtp: STRATA_MTP_SLOTS ignored: the drafter is N experts, top K (compiled: 512 x 10, 256 x 8)" (text only; the test is `native_router_topk_supported`) | INSTANCE SELECTOR | the slots feature is refused (ignored) for other shapes: REFUSES CLEANLY (opt-in). Text lists two shapes. |
| A32 | src/core/weights.cpp, layer.cpp `check_gguf_layout` via family_layout.hpp:233 `layout_table_complete` | the layer tensor table is complete (no unknown blk.* names) only for qwen35moe | INSTANCE SELECTOR | for qwen4exp, unknown tensors are not refused: NOT CHECKED (unsure what else would catch a wrong-shaped tensor: the per-tensor shape check in layout.cpp, which uses `g`, is the real gate). |

## B. Compile-time maxima and fixed arrays (in scope)

| # | file:line | size | class | overflow / guard | failure mode for a third shape |
|---|---|---|---|---|---|
| B1 | include/strata/core/geometry.hpp:133 | `kBuildMaxLayers = 48` | MAXIMUM | static_assert against the table only (:270); no runtime user in scope | NOT REACHED for shapes <= 48 layers. A table entry above 48 fails the build. |
| B2 | geometry.hpp:134 | `kBuildMaxExperts = 512` | MAXIMUM | static_assert (:272); runtime check only on the --native path (generate.cpp:3227 "the route kernels (native_router.cu)") | Shapes with <= 512 experts: fine. Used by src/prefill/prefill.cpp:917,966 (out of scope) for group arrays. Canonical (non-native) path has no runtime check of expert count. |
| B3 | src/core/expert_source.cpp:6179 | `kMaxExperts = 512`: `g_skipcnt[kLayerMultCap][512]`, `g_lr`-style per-expert tables, skip/shadow tables | MAXIMUM | warned once (expert_pool_dispatch_multi :7487-7489 prints "model has N experts, more than the 512 the skip/shadow tables hold: the experts past 512 are not tracked"); `g_skip_ne` clamps to 512 (:6919) | >512 experts: silently untracked (warned once). <= 512 (incl. 256): correct. |
| B4 | expert_source.cpp:6176 | `kLayerMultCap = 256`: `g_layer_mult[256]`, `g_lhist[256][48]`, `g_lwsum[256][48]`, `g_lshape[256]`, `g_skipcnt[256][512]` | MAXIMUM | none seen at the index sites; a layer index is bounded by g.n_layers (table max 48) | >256 layers would overflow; cannot happen for any table entry (B1). Not guarded in the code itself (unsure whether a check exists at `layer_mult` setters). |
| B5 | expert_source.cpp:6201 | `kBins = 48` log-bins for the layer histogram | TRUE CONSTANT (bins), coincidental value 48 | file header `nb == kBins` checked (layer-live load, :6743-6760) | OK |
| B6 | expert_source.cpp:838-842 | `g_tl_layers[48*64]`, `g_tl_reads[65536]` timeline rings, indexed `i % size` | TRUE CONSTANT (ring capacity; NOT indexed by layer) | ring modulo | OK; the "48" is only a ring size. |
| B7 | expert_source.cpp:6098-6099 | `kMaxWindowEntries = 128`; `static_assert(MAXT * 10 <= 128)` (top-10 baked into the assert) | MAXIMUM, ONE MODEL'S top-k in the assert | runtime refusal at :7719 `n_tok * k > 128` -> "a verify window routes more entries than the expert pool's window tables hold" (`d.failed`) | top-k 8 and 10 fine; top-k up to 16 at 8 tokens fits at runtime; the static_assert is the only top-10 literal. REFUSES CLEANLY at runtime (d.failed). |
| B8 | include/strata/kernels/cpu/expert.hpp:143 | `MAXT = 8` tokens per verify window | MAXIMUM | expert_pool_dispatch_multi :7491 `n_tok > MAXT` refusal; verify.cpp:3651; remote_experts.cpp:264; mtp slot arrays | REFUSES CLEANLY (where checked); `d.act_multi` etc. sized MAXT (:7723-7747). |
| B9 | include/strata/core/remote_expert_opt.hpp:14 | `kRemoteMaxTopK = 10` | MAXIMUM (top-k) | remote_experts.cpp:264 refuses `k > kRemoteMaxTopK`; remote_expert_opt.cu:216 shape predicate (in kernel_shape_refusal when --remote-expert-opt) | top-k > 10: REFUSES CLEANLY (generic message "invalid layer, routing width or window size"). |
| B10 | src/core/peer_experts.cpp:28 | `CAP = MAXT * 10` ("MAXT tokens x top-10"), arrays `ptr[CAP]`, `start[CAP+1]`, `dst[CAP]`, `tok[CAP]`, `out_row[CAP]` | ONE MODEL'S top-k (literal 10) | peer_experts.cpp:247 `if (n > CAP) err = "peer experts: window too large"` | top-k > 10 with 8-token windows: REFUSES CLEANLY (peer tier off with error). Not overflow. |
| B11 | src/core/remote_experts.cpp:18 | `CAP = MAXT * kRemoteMaxTopK` | MAXIMUM | :264 guard | OK |
| B12 | include/strata/core/subfit_learn.hpp:27 | `kMaxExperts = 512` ("the keys pack e and s in 10 bits") | MAXIMUM | subfit_learn.cpp:221 throws `invalid_argument("... experts per layer must be 1..512")` | >512 experts: the subfit learner cannot be constructed (throw; caller behaviour not read, unsure). 256 fine. |
| B13 | subfit_learn.hpp:28 `kLegacyExperts = 512`, subfit_learn.cpp:20 `kLegacyFileVersion = 1` | ONE MODEL'S (512) for the version-1 file (no expert count stored) | subfit_learn.cpp:710-715 | `ne_file != cfg_.experts` -> "subfit learner file for N experts, this model has M; not loaded" | REFUSES CLEANLY |
| B14 | subfit_learn.hpp:49 `kMaxFitted = 512` (device LUT slots) | MAXIMUM | cfg.max_fitted | not read further (unsure) | unsure |
| B15 | include/strata/core/learned_identity.hpp:36-40 `kLegacyLayers = 48`, `kLegacyExperts = 512` | ONE MODEL'S SIZE (the identity-less legacy files of Qwen3.8) | `learned_legacy_shape` gate at expert_source.cpp:6459, 6666, 6756; generate.cpp:12334 | legacy files imported only for 48x512 | REFUSES CLEANLY (file ignored with message "is for another model or shape") |
| B16 | expert_source.cpp:3163 `kLamV1Experts = 512`, `kLamV1TopK = 10` | ONE MODEL'S (LAM1 predictor file: "the only shape a LAM1 file describes") | load_la_model_host :3175-3178 | refuses "a LAM1 file (512 experts, top-10, no model identity) for this model: not loaded" | REFUSES CLEANLY |
| B17 | expert_source.cpp:6247 `kLrc1Embd = 2560, kLrc1Ff = 640` | ONE MODEL'S (LRC1 legacy low-rank copies) | lr_header_locked :6296-6300 | refuses "an LRC1 file has no shape and is for 2560 x 640 experts, this model is N x M" | REFUSES CLEANLY |
| B18 | expert_source.cpp:6352 `rank <= 1024`, `group <= 256` | MAXIMUM (parse guard for LRC records) | break at :6352 (silent end of table) | LRC2 record count is checked against the header (rank, layer < nl, expert < ne) at :6353-6354; LRC1 has no per-record layer/expert check (:6353 applies to v2 only) | A corrupt LRC1 record is not caught by shape: unsure whether harmful (lookups by (layer,expert) only). |
| B19 | expert_source.cpp:3290 `max_tok_` clamp 8..512 | MAXIMUM (RouterLookahead) | clamp | - | OK |
| B20 | include/strata/core/verify.hpp:788 `kSegMax = 8`, :1175 `kStagingBlobs = 16`, :1176 `kPcieGroupRows = 4`, :980-992 profile stage counts (kStageN 22, kStagePerLayer 24, kProfPer 33) | TRUE CONSTANT / MAXIMUM | not geometry | - | OK (stage counts are instrumentation, not the model's) |
| B21 | include/strata/core/mtp.hpp:270-271 `chain_tok_[8]`, `chain_prob_[8]`; src/core/mtp.cpp:285 `kBufs = 8`, :1481-1482 `kMpSlots = 24`, `kMpGraphs = 17` | MAXIMUM / TRUE CONSTANT (draft chain, stage names) | `mtp.cpp:2702` loop `j < 8` | draft chain length 8 max (spec); no model size | OK |
| B22 | include/strata/spec/draft_policy.hpp:24-25 `kMaxT = 8`, `kBuckets = 4`; include/strata/spec/controller.hpp:23 `K_MAX = 8`; src/spec/draft_policy.cpp:13-23 EMA constants | MAXIMUM (draft tokens) / TRUE CONSTANT | - | - | OK (not model shape) |
| B23 | include/strata/core/latent_share.hpp:14 `kLatentMaxGroups = 64` | MAXIMUM (latent groups) | latent_tab.cpp:39 `n > kLatentMaxGroups -> continue` (candidate skipped) | no identified file -> latent_tab.cpp:78 "no latent D/U file: looked for ..." | REFUSES CLEANLY (message) |
| B24 | include/strata/core/standin_pool.hpp:22 `kPerLayer = 4096` pairs | MAXIMUM (LRU) | LRU eviction | - | OK |
| B25 | include/strata/core/recheck_gate.hpp:97-103 `kRankSlots = 7`, `rank_slot(rank)`: ranks 3-9 -> 0-6, else -1; `kNone = 10` buckets | ONE MODEL'S SIZE (top-10 baked into the rank slots) | verify.cpp:8829-8908 (flip attribution by rank); callers drop rank -1 | ranks >= 10 (top-k > 10) not counted; top-8 model has ranks 8-9 never counted and slots 5-6 empty | SILENTLY WRONG (statistics; rank 0-2 never counted, by design). Whether a *decision* reads it: unsure (verify.cpp:8898-8910 sums it into fl/nf; the rule consuming them not read). |
| B26 | include/strata/platform/host_limits.hpp:19 `kWinHipAutoChunkCap = 6144` | prefill token cap | not geometry (coincidence with 6144 ssm.inner_size) | - | NOT GEOMETRY |
| B27 | include/strata/core/dflash2.hpp:36-38 `kRows = 8`, `kRing = 2064` ("2048 window + slack") | drafter-pack constants | dflash2.cpp:176 `window_ + 16 > kRing` refuses | REFUSES CLEANLY |
| B28 | include/strata/core/coupled_draft.hpp:55 `kCoupledHistCap = 4096` | penalty ring (tokens) | - | - | TRUE CONSTANT |
| B29 | include/strata/program/batch_read.hpp:68 `kPipedMaxChunks = 32` | MAXIMUM (chunks) | - | - | not geometry |
| B30 | include/strata/artifact/lora_adapter.hpp:31 `kMaxRank = 64` | MAXIMUM (rank) | refused above | REFUSES CLEANLY (adapter path refuses anyway, A22) | OK |
| B31 | src/core/expert_source.cpp:1700, 2668; src/core/expert_source.cpp:8973 readers 16; src/core/expert_source.cpp:1760 `stage_buf_.size() == 512` | I/O queue/thread counts | not geometry | - | NOT GEOMETRY |
| B32 | src/prefill/prefill.cpp:917, 966 (out of scope) `kBuildMaxExperts / 16 + 2`, `kHostBounds` | sized by B2 | - | - | depends on B2 (512 max): OK for <=512 |

## C. Subsystems that may assume a shape, and side files

Side files: header shape + identity checked on read? (YES = refuses or ignores a file of another shape with a message; NO = read silently)

| # | file (writer / reader) | header carries | checked on read | failure mode for a third shape |
|---|---|---|---|---|
| C1 | `profile-learned.bin` / `STRP` (expert_cache.cpp:77-152, read by generate.cpp:5548, 5771, 5825) | version, layers, experts, ranked count | YES: `nl`/`ne` vs model: "...different artifact" | REFUSES CLEANLY. Plus a `.key` sidecar with the model identity (generate.cpp:4572-4600: another model's file is renamed to `.stale-<hex>`; a profile WITHOUT a sidecar is accepted and gets one on save). |
| C2 | `layer-live.bin` (expert_source.cpp:6715-6760 writer/reader) | v2: magic, layers, bins, u64 identity; legacy LLH1 (no identity) | YES: identity (v2) and layers+bins, legacy only for 48x512 (`learned_legacy_shape`) | REFUSES CLEANLY ("is for another model or shape (layers or bins): ignored, starting fresh"). Reader requires `id.known`; if the identity is unknown the file is not read at all (silent, by design). |
| C3 | `layer-shadow.bin` SLH4 / SLH3 (expert_source.cpp:6424-6470) | magic, layers (n_sh), fp (v4) | YES: fp == identity and `nl == n_sh`; legacy SLH3 only for 48x512 | REFUSES CLEANLY ("for another model or shape: ignored, starting fresh") |
| C4 | `slot-share.bin` SSH1 / (v2) (expert_source.cpp:6618-6670) | magic, fp, layers | YES | REFUSES CLEANLY |
| C5 | `layer-skips.bin` LSK2 (written, expert_source.cpp:6715-6730) | "LSK2", layers, experts, u64 identity, counts | WRITE ONLY in the engine (no read site found in scope); the reader is tools/lowrank_fit.py (out of scope) | the engine never reads it; tools must check the header (unsure). LSK1 (legacy, no identity) is referenced in comments only (expert_source.cpp:6177). |
| C6 | `lowrank.bin` LRC1 / LRC2 (expert_source.cpp:6290-6370) | LRC2: layers, experts, n_embd, n_ff, rank, identity | YES: LRC1 only for 2560x640; LRC2 shape + identity (`g_lr_model`) | REFUSES CLEANLY ("not loaded"); the copy shapes are set by `lowrank_set_shape` (generate.cpp:5324) |
| C7 | LAM1 / LAM2 predictor models (`load_la_model_host`, expert_source.cpp:3163-3190) | LAM2: layers, experts, n_embd, top-k, identity | YES (LAM1 only for 512x10, no identity: refuses other shapes) | REFUSES CLEANLY |
| C8 | `expert-cache` / SPSC files (expert_cache.cpp:86-160, 240-290) | version, n_layers, n_expert | YES | REFUSES CLEANLY (returns false; caller prints?) |
| C9 | `prefill-chunk.txt` (generate.cpp:1860-1935) | keyed text lines: GPU name, VRAM, RAM, `g_model_key` (" L<layers> E<experts> H<n_embd> F<n_ff>"), identity `fp<hex>`, ctx, kv, batch, draft flags | YES (key must match; legacy line (no fp) imported only with the same key minus fp, which still contains the L/E/H/F shape: generate.cpp:1922) | OK for shape. Caveat: `g_model_key` is set only on the --native path (generate.cpp:4484); other paths would key without shape (unsure). Refuses by key mismatch (new line). |
| C10 | `profile-learned.bin.key` ("profile-learned 1 fingerprint <hex> layers N experts M") | identity string | YES (generate.cpp:8571) | the other model's file is set aside (not deleted) |
| C11 | online tuner text (`online-tune` key line; generate.cpp:12326-12340) | key line or legacy | YES (legacy only for 48x512) | REFUSES CLEANLY |
| C12 | subfit learner state (`subfit_learn.cpp:690-735`) | magic, version, fp, n, rank, layers, experts (v2) | YES: experts, n, r, nl, fp | REFUSES CLEANLY ("not loaded") |
| C13 | subfit sample file STSB (`subfit_samples.cpp:60-70, 160-170`, `subfit_samples.hpp:22-36`) | magic, n_embd, n_layers, version | header READ into `h_`; compare against the running model not seen in scope | unsure: the magic+version check passes for any shape. Caller in scope not found. |
| C14 | standin pool STSL (`standin_pool.hpp:150-165`) | magic, layers, experts (no identity) | YES: layers and experts | REFUSES CLEANLY; NOT identity-keyed: two different models with the SAME shape would share it (SILENTLY WRONG across models, not across shapes) |
| C15 | session / conversation files STRSESS (`conversation_file.cpp:1205-1210`, geometry key `conversation_state.cpp:15-22`) | header model fingerprint, config fingerprint; 18-field geometry key | YES: "session file: saved with another model (model fingerprint differs)"; geometry compared in conversation_validation | REFUSES CLEANLY. The 18-field geometry key omits n_vocab, n_mtp_layers, image_token_id (covered by model fp). |
| C16 | RTR1 / RTR2 router trace (`expert_source.cpp:7121-7130`, writer `router_trace_*`) | magic only; records carry `u16[n_embd]` bf16 inputs | NO shape in the header; the width is the writer's `n_embd` | a predictor trained on one shape reading the trace of another would mis-parse: SILENTLY WRONG in tools (out of scope); the writer itself is correct. |
| C17 | `cap-<seq>.bin` layer capture (`expert_source.cpp:7217, 7265`) | segment files for tools/layer_table.py | NO shape check seen in the writer (writes d.n_embd) | unsure: a tool reading mixed segments would need the shape; not seen in scope. |
| C18 | `experts.txt` / `experts.bin` drafter dir (`mtp.cpp:186-230, 450-520`) | n_expert, n_embd, n_ff, blob_bytes, top_k | YES (refuses width mismatch; size check) | see A29-A30 |
| C19 | `draft_vocab.bin`, `dense.bin`, `embd.bin` (weights.cpp:70-73, mtp.cpp:955) | none in the engine's view | NO read-side shape check seen (mtp dense.bin read with `read_file`) | unsure; these come from the converter; a shape mismatch would surface as a size/shape error in the loader (not verified) |
| C20 | `learned_identity` itself (`learned_identity.hpp:20-60`) | fp, n_layers, n_expert | set from `g` (generate.cpp:8556) | the shape is part of the identity string, so keyed files differ by shape: OK |

Subsystems that take the shape from the model (no hard-coded geometry found): verify.cpp (`g.n_expert`, `g.n_layers`, `g.hc`), expert_source (`d.n_expert`, `d.n_embd`, `d.n_layers`), layer.cpp (`g.*` throughout), mtp.cpp (`g_->*`, `ne_`), native_dense.cpp (`g_trunk_layers`), layout.cpp (table from `g`), latent_tab.cpp (`n_layers * n_expert`).

Subsystems with a fixed top-k of 10 or a rank-10 assumption: B7 (static_assert), B9/B10 (remote/peer 10), B25 (rank slots 3-9), `kCausalGqa` (A28, heuristics), layer.cpp:377 (router compiled pairs 512x10, 256x8: `native_router_topk_supported`, the gate for the native router; others use the generic top-k kernel, so SAFE).

Stand-ins / substitution (expert_source.cpp 6100-6130 `model_top_k`, `clamp_rank`): rank bounds come from `set_model_top_k(g.n_expert_used)` (generate.cpp:5323) — OK for any k; `model_top_k()==0` falls back to the caller's rank (silent default: unsure whether any caller runs before set).

Look-ahead learner / router predictor: n_embd, n_expert from `RouterLookahead` args (expert_source.cpp:3230 refuses `n_embd % 8`), `kPredNeedSlots = 3` (dist 1,2,4) is model-independent (expert_source.hpp:336).

MTP/drafter: nextn block counted in block_count (gguf_reader :689-704); drafter experts from experts.txt (C18); the trunk limit `g_trunk_layers` (A21).


## D. Literal sweep (width literals as sizes)

Sweep: `2560 2048 640 6144 10240 320 248320 512 256 48 40 41` (plus `2`, `8`, `10`, `16`, `24` in geometry-word contexts) over the scope directories, non-test files, comment-only lines and quoted-string lines removed: 351 raw lines. Per file (top): generate.cpp 91, qwen35/q36_engine.cu 40 (out of model path: family Qwen35Moe only), verify.cpp 29 (mostly comments and `NE`/`n_expert`-driven code), expert_source.cpp 21, gguf_reader.hpp 17 (quant block table, TRUE CONSTANT), qwen35/q36_kernels.cuh 11, layer.cpp 8, expert_cache.cpp 8, weights.cpp 6, subfit_learn.hpp 5, standin_pool.hpp 5, dequant.hpp 5 (quant tables), plus 1-4 each elsewhere.

Skipped as NOT GEOMETRY (counted, not read one by one): powers-of-two buffer/alignment/page sizes (256, 512, 4096, 1024, `char buf[256|320|512]`), MiB/GiB thresholds, GGUF quant type tables (gguf_reader.hpp:70-221, dequant.hpp block loops), CLI parsing and help text in generate.cpp, stats print loops, expert_cache/pinned I/O constants. Coincidental values equal to a width (not geometry): generate.cpp:3793 `2560` (MiB RAM floor), generate.cpp:7692 `kWddmAutoReserveMib = 2560`, host_limits.hpp:19 `6144` (prefill token cap), generate.cpp:4088/4154 `2048` (prefill chunk), generate.cpp:1020 `2048` (prompt cache), expert_source.cpp:6201 `kBins = 48`.

Real hits, classified (all rows already described in A/B/C above or here):

| # | file:line | literal / code | class | failure mode for a third shape |
|---|---|---|---|---|
| D1 | src/program/generate.cpp:1428 | `if (layer_idx < 0 \|\| layer_idx >= 48)` -> "the routing trace saw layer N, outside 0..47" | ONE MODEL'S SIZE | NOT REACHED while kBuildMaxLayers = 48 (B1); a >48-layer shape would print and drop the record |
| D2 | generate.cpp:1452 | `if (t->routing != nullptr && layer >= 0 && layer < 48)` | ONE MODEL'S SIZE | SILENTLY WRONG (records dropped with no message) for any shape >48 layers; NOT REACHED today |
| D3 | generate.cpp:13193, 20211-20226 | `unsigned long long dt[48]`, `prev_det[48]`, `det[48]` for `route_detail_read` (native_router.cu:2665 writes 48) | TRUE CONSTANT (kernel's bucket count), coincides with 48 | unsure: a third kernel build would change the bucket count with the kernel. Not a layer count. |
| D4 | generate.cpp:5328-5330 | message text listing the two shapes for native_set_shape | INSTANCE SELECTOR (text) | falls back, notes once (A17) |
| D5 | generate.cpp:5374-5378 | `16 * ple_table.dim() != n_embd` | derived check | REFUSES CLEANLY (A18) |
| D6 | generate.cpp:4668 | `gu_type == 40` | TRUE CONSTANT (ggml NVFP4 type id) | OK |
| D7 | generate.cpp:3227 | `g.n_expert > kBuildMaxExperts` (kernel_shape_refusal) | MAXIMUM | REFUSES CLEANLY |
| D8 | generate.cpp:2826 `"512"` default string | `STRATA_PREFILL_LOOKAHEAD_TOK` default 512 tokens | NOT GEOMETRY | - |
| D9 | generate.cpp:3150-3151 `--prefill 256` | fallback chunk | NOT GEOMETRY | - |
| D10 | src/latent/latent_moe.cpp:51-52 | `native_expert_layout(40, 40, ELL, I)`, `native_expert_supported(40, 40, ...)` | TRUE CONSTANT (ggml type 40 = NVFP4, kernels/cpu/native_expert.hpp:36 `kNvfp4Type`) | OK; a false return makes run_layer return false (caller in scope not read: unsure) |
| D11 | src/core/dflash2.cpp:183 | `kCausalGqa = 8` | ONE MODEL'S SIZE (heuristic) | A28 |
| D12 | src/core/dflash2.cpp:175-177 | `N_ < 512 \|\| N_ > 3072 \|\| N_ % 512`, `rank_ != 256` | drafter-pack limits | REFUSES CLEANLY |
| D13 | src/core/layer.cpp:377 (comment) and native_router_topk_supported | `512 x 10, 256 x 8` | INSTANCE SELECTOR (kernel table) | generic top-k kernel for other pairs: SAFE (not a refusal) |
| D14 | src/core/layer.cpp:1533 | `n_embd % 256` lm_head | TRUE CONSTANT (kernel tiling) | REFUSES CLEANLY |
| D15 | src/core/layer.cpp:1404 | `max_cells > 256` (short adapter) | MAXIMUM (context) | REFUSES CLEANLY |
| D16 | src/core/mtp.cpp:182-183 | `ne = 512`, `k = 10` defaults | ONE MODEL'S SIZE | A30 |
| D17 | src/core/mtp.cpp:639, 692 | `% 512` stats print | NOT GEOMETRY | - |
| D18 | src/core/verify.cpp:5821 | `NE <= 512` gate on the resident margin path | MAXIMUM | feature silently OFF above 512 experts (no wrong answer) |
| D19 | src/core/verify.cpp:3920 | `g.n_expert <= kMaxExperts` gate on the subfit learner | MAXIMUM | subfit silently OFF above 512 (not wrong) |
| D20 | src/core/verify.cpp:205, 704, 4753-4754, 7356, 10074, 8905 | comments and model-driven `HS = NG_HIST * g.hc * g.n_embd` | model-driven | OK |
| D21 | src/core/expert_source.cpp:7483-7492, 6179 | `kMaxExperts`, `MAXT` | MAXIMUM | see B3, B8 |
| D22 | src/core/expert_source.cpp:3163, 6247 | LAM1 / LRC1 shapes | ONE MODEL'S (legacy) | REFUSES CLEANLY (B16, B17) |
| D23 | include/strata/platform/host_limits.hpp:19 | `kWinHipAutoChunkCap = 6144` | NOT GEOMETRY | - |
| D24 | src/plan, src/core/device_main.cpp:87 | `plan::Geometry{}` 48/256/48/10240 | ONE MODEL'S SIZE (defaults) | A24 |
| D25 | include/strata/core/geometry.hpp:24-112, 117-134 | the table itself | TRUE CONSTANT / INSTANCE SELECTOR | the single place to add a shape |
| D26 | include/strata/core/family_layout.hpp:81+ and gguf_reader.hpp:634+ | `g = kCompiledGeometry` default and `"qwen4exp"` literal | ONE MODEL'S SIZE (default) | A1 |
| D27 | src/core/native_dense.cpp:430-431, 157 | `"blk.1.ple_key.weight"` name literal | ONE MODEL'S (tensor name) | the PLE key branch is keyed to layer 1 by name: a third shape with a different PLE layer would silently skip the native PLE kernel (unsure; only checked by name) |

Stop-count of geometry-width literals that are ONE MODEL'S SIZE and NOT guarded: see section G summary.

## E. cpu::H / cpu::FF / cpu::NE / cpu::BLOB / MAXC / ROW_GU (the compile-time canonical Qwen3.8 shape)

Definitions: include/strata/kernels/cpu/expert.hpp:36-38 (`H = 2560`, `FF = 640`, `NE = 512`), :41-52 (QK, BB, MAXC = H/QKA, ROW_GU = H*2/8, ROW_D, SC_GU, SC_D, `BLOB = 3*(H*FF*BB/QK)` = 1,382,400), :143 `MAXT = 8`.

Every use in scope, with its status:

| # | file:line | use | status | failure mode for a third shape |
|---|---|---|---|---|
| E1 | include/strata/core/expert_source.hpp:562 | `ExpertDispatch::n_expert = cpu::NE` default | ONE MODEL'S SIZE (default) | overwritten by the driver (generate.cpp:8511); SILENTLY WRONG if a driver forgets (none found) |
| E2 | expert_source.hpp:563 | `ExpertDispatch::n_embd = cpu::H` default | ONE MODEL'S SIZE (default) | overwritten (generate.cpp:8512); as E1 |
| E3 | expert_source.hpp:833 | `layer_capture_write(..., n_embd = cpu::H)` default | ONE MODEL'S SIZE (default) | the only caller (expert_source.cpp:7522) passes `d.n_embd`: NOT REACHED |
| E4 | expert_source.hpp:841 | `router_trace_prefill(..., n_embd = cpu::H)` default | ONE MODEL'S SIZE (default) | no caller in scope: NOT REACHED |
| E5 | expert_source.cpp:5989-5991 | `if (n_embd != H) { ... "the expert kernel is compiled for a 2560-wide activation" }` (single-token `expert_pool_dispatch`) | REFUSES (guard) | REFUSES CLEANLY at run time (d.failed); a canonical pack of another width cannot load anyway (A20) |
| E6 | expert_source.cpp:6001 | `act_quant_q8_1(x_f, H, d.act)` | ONE MODEL'S SIZE, guarded by E5 | SAFE behind E5 |
| E7 | expert_source.cpp:7733 | `Hin = native ? lay.fmt[layer].n_embd : (int64_t) H` | ONE MODEL'S SIZE for the CANONICAL branch | SAFE: canonical packs are refused unless n_embd == 2560 (expert_layout_load, A20). This is the fixed site of commit c811e1ae3 (the native branch now reads the model's width). |
| E8 | expert_source.cpp:7734 and 8107-8234 (all `Hin`/`Hout` uses in expert_pool_dispatch_multi) | `Hout = latent ? lay.expert_embd : Hin` | model-driven | OK (all uses after 7733 use Hin) |
| E9 | src/core/expert_source.cpp:1255-1264 | `blob_count * BLOB` canonical size check, `layer_offsets` | ONE MODEL'S SIZE, guarded | executed only if `!layout.native`; compares `want == canonical_size`: REFUSES CLEANLY ("the canonical expert layout has an inconsistent size") |
| E10 | src/core/mtp.cpp:184 | `ix.blob = cpu::BLOB` default | ONE MODEL'S SIZE (default) | A30 |
| E11 | src/core/expert_source.cpp:6099 | `static_assert(MAXT * 10 <= 128)` | ONE MODEL'S top-k | B7 |
| E12 | src/core/remote_experts.cpp:264, remote_expert_opt.cu:13,216, peer_experts.cpp:28 | `MAXT`, `kRemoteMaxTopK`, `MAXT * 10` | MAXIMUM / ONE MODEL'S top-k | B9-B11 |
| E13 | src/core/verify.cpp:3651 | `max_t > cpu::MAXT` refusal | REFUSES CLEANLY | - |
| E14 | src/core/expert_source.cpp (whole file) | no other unqualified `H`, `FF`, `NE`, `QK`, `QKA`, `BB`, `MAXC`, `ROW_GU`, `ROW_D`, `SC_GU`, `SC_D` (checked with word-boundary grep; `using namespace strata::kernels::cpu` at :5977 and :7483 is the only way they bind) | - | - |
| E15 | src/kernels/cpu/expert.hpp:41-52 (out of scope) | `MAXC`, `ROW_GU`, `O_GU_CODES`... used by the canonical kernels | out of scope | canonical-only |

Commit c811e1ae3 (`git show` read): `expert_pool_dispatch_multi` read activations at `x_f + t*H` and wrote rows at `out + i*H` with H = 2560 for a Qwen4 native pack. Fix: `Hin = native ? lay.fmt[layer].n_embd : H` (expert_source.cpp:7733) used for every activation/row stride in the function. After the fix, no stride in expert_source.cpp uses H on the native path (E8). Remaining H uses are E1-E7 and all sit behind a guard or a default that the driver overwrites.

## F. Tensor-name handling that differs by model

Finding: qwen4exp files and the Qwen3.8 files have the SAME tensor name set for the trunk (blk.N.attn_qkv_gate, hc_attn_*, hc_ffn_*, ssm_out, ffn_*_shexp); the only name/layout split is decided by NAME SUFFIX plus a metadata number, not by which model is loaded.

| # | file:line | rule | decided by | failure mode for a third shape |
|---|---|---|---|---|
| F1 | src/core/native_dense.cpp:149, 158-160, 184-201 | fused GDN `blk.N.attn_qkv_gate.weight` split into `attn_qkv` rows `[0, qkv_rows)` and `attn_gate` rows; `qkv_rows = 2*groups*state + inner` (native_dense.cpp:166-175) | NAME SUFFIX + metadata (ssm.group_count, ssm.state_size, ssm.inner_size) | OK for any qwen4exp shape. A separate (unfused) `attn_qkv.weight` takes the normal path (suffix list :158). |
| F2 | native_dense.cpp:82-83 | `hc_attn_down/up/inject`, `hc_ffn_down/up/inject` names | NAME | all shapes share the names |
| F3 | native_dense.cpp:430-431, :157 | `"blk.1.ple_key.weight"` literal (PLE key layer 1) | NAME (one model's layout) | see D27 |
| F4 | src/core/weights.cpp:520-530 | HC tensor detection by `.hc_attn_down.` etc. | NAME | OK |
| F5 | src/core/layer.cpp:1645-1692 | `pre[] = {"hc_attn_", "hc_ffn_"}` and `"STRATA_HC_REQ8 needs the fused hyper-connection read"` | NAME + kind check | refusal if the kind is not Bf16InF32 (layer.cpp:1648) |
| F6 | src/core/layout.cpp:53-66, 97-99 | expected names and shapes from `g` (hc_dim, hc_lr, ssm_conv_channels, ssm_value_dim, n_ff_shexp) | MODEL (from g) | shape-driven. For the GGUF-fused form the table names `attn_qkv` and `attn_gate` separately: the fused form is checked only through F1 (unsure whether layout checks run on fused qwen4exp files; family_layout.hpp:233 says the table is complete only for qwen35moe) |
| F7 | src/core/mtp.cpp:1651-1654, 1798-1801, 1942-1944 | drafter (MTP) names: `attn_hyper_connection.*`, `mlp_hyper_connection.*`, `hyper_connection_mixer.*` with `block_inject_weight` | the drafter dir's own naming (tools/mtp_rt*) | the drafter's HC inject is `block_inject_weight` in the drafter dir, `hc_attn_inject` in the trunk: two different names for the same role. Not decided by model; decided by which producer wrote the dir. A third shape with another drafter naming: refusal via `f32()/bf16()` lookup (unsure what the lookup does when absent; mtp.cpp:1620 pattern is "missing"). |
| F8 | gguf_reader.hpp:595-597, 604-618; family_layout.hpp:34-36 | arch prefix `qwen4exp.` vs `qwen35moe.` | FAMILY (arch string) | OK |
| F9 | src/core/native_dense.cpp:40, 237; generate.cpp:4802 | `g_trunk_layers`: names with `blk.N`, N >= trunk are skipped | METADATA (block_count - nextn) | OK when set (A21) |

Hyper-connection inject: no fused-vs-separate branch exists in scope. The separate form (`hc_*_inject.weight`) is used for both qwen4exp shapes. The only fused-vs-separate split in scope is attn_qkv_gate (F1).

## G. Every refusal check on the geometry / side-file path (exact message text)

Engine load (prefix "strata generate: <preset>: " from generate.cpp:4776/4788, or the error string as printed by the caller):

1. `missing general.architecture` (gguf_reader.hpp:637)
2. `architecture is '<arch>', this engine requires 'qwen4exp'` (:638)
3. `missing qwen4exp.<key>` for block_count, embedding_length, expert_count, expert_used_count, attention.head_count, attention.head_count_kv (:650, via read_int)
4. `qwen4exp.<key> is not an integer` (:656 for any integer key)
5. `qwen4exp.<key> = N, it must be positive` (:656)
6. `qwen4exp.nextn_predict_layers is not an integer` (:697)
7. `qwen4exp.nextn_predict_layers = N is not smaller than block_count = M` (:701)
8. `qwen4exp.attention.value_length = V and attention.key_length = K: the attention kernels use one head width for both` (:722)
9. `qwen4exp.expert_shared_feed_forward_length = S and expert_feed_forward_length = F: the shared expert is read with the routed experts' width` (:726)
10. `qwen4exp.attention.layer_norm_rms_epsilon must be a positive number` (:731)
11. `tokenizer.ggml.tokens is not a list of tokens` (:735)
12. `qwen4exp.ple.image_token_id is not an integer` / `... = N is not a token of this vocabulary` (:742-746)
13. `qwen4exp.attention.head_count = H is not a multiple of head_count_kv = K` (:751)
14. `qwen4exp.ssm.inner_size = I, but ssm.state_size x ssm.time_step_rank = X: the GDN kernels take square heads` (:757)
15. `qwen4exp.expert_used_count = K, the router takes 1..min(E,64) of E experts` (:761)
16. `qwen4exp.rope.dimension_count = R is not an even slice of the head widths` (:765)
17. `qwen4exp.attention.compress_ratios must list one entry for each of the B layers` (:773)
18. `qwen4exp.attention.compress_ratios[l] = r, but full_attention_interval = I makes layer l full|linear attention ...` (bracket check)
19. `attention.compress_ratios all zeros` is NOT a refusal: treated as absent (#2396), printed once (:786-792)
20. `qwen4exp.<key> = X, the kernels are built for <name> (M); the supported geometries are Qwen3.8-Flash-Next and Qwen4-35B-A3B` (gguf_reader.hpp:799-815; eps variant "... is %g, the kernels are built for ...")
21. qwen35moe guard (gguf_reader.hpp:602-625): `missing <key>`, `<key> is not a number`, `qwen35moe.nextn_predict_layers is not smaller than qwen35moe.block_count`, `qwen35moe.full_attention_interval must be at least 2 (the GDN / attention pattern)`
22. compiled_geometry_mismatch (family_layout.hpp:107-133): `the model is <family>, this engine's kernels are built for Qwen4...`; `<key> is N, this engine's kernels are built for <name> (M)`; `expert_shared_feed_forward_length is N, this engine's kernels are built for <name> (M)`
23. kernel_shape_refusal (generate.cpp:3208-3231): `<kernel> has no instance for <shape>; this build cannot run this model's shape with it`. Kernels named: the QSA attention kernels; qsa_select.cu; native_qsa_score.cu; native_qsa_indexer.cu; the fused residual read (fused_gr.cu); the PLE kernels; the route kernels (native_router.cu: also `n_expert > kBuildMaxExperts`); the GDN kernels (state size); --remote-expert-opt; --loop-adapter.
24. `--native X: <model_family_not_supported>` for qwen35moe (generate.cpp:4218-4221, exit 2)
25. PLE width: `the PLE table is W values wide; 16 heads of it give X, not n_embd Y` (generate.cpp:5374-5376, exit 1)
26. canonical pack: `this model is M/F (n_embd/expert FFN) and its pack has no native_experts.txt: the canonical Q2_0 expert kernels are compiled for 2560/640` (expert_layout.cpp:395)
27. single-token expert path: `the expert kernel is compiled for a 2560-wide activation` (expert_source.cpp:5991)
28. `the single-token expert path does not take a native (IQ) pack` (expert_source.cpp:5984)
29. `a verify window routes more entries than the expert pool's window tables hold` (expert_source.cpp:7719)
30. `a verify window has more tokens than the multi-token expert kernel takes` (expert_source.cpp:7492)
31. native head: `native head requires positive int32 dimensions and whole 256-value rows`; `native head: expected a natively supported output.weight with the canonical head dimensions` (native_head.cpp:30, 44)
32. native embedding: `native embedding: token_embd.weight is absent, of another shape, or ...` (native_head.cpp:130-132)
33. RouterLookahead: `RouterLookahead: n_embd is not a multiple of 8` (expert_source.cpp:3230)
34. lm_head: `lm_head: n_embd is not a multiple of 256` (layer.cpp:1533)
35. dflash2 pack: `dflash2: unsupported pack geometry (head dim 128 or 256, query heads a multiple of 4 per K/V head, 512-wide GEMM tiles, selector rank 256)` (dflash2.cpp:177)
36. latent: `no latent D/U file: looked for ...` (latent_tab.cpp:78); `... experts x 4 B is ...` size message (latent_tab.cpp:137-141)
37. `--lora X refused: <kCompiledGeometry mismatch>` (generate.cpp:3779; always refused, A22)
38. the routing trace: `strata generate: the routing trace saw layer N, outside 0..47` (generate.cpp:1429, D1)

Side files (print once, file ignored, start fresh; or refuse the load):
39. LAM: `not an LAM1 or LAM2 file`; `a LAM1 file (512 experts, top-10, no model identity) for this model`; `a LAM2 file of another model (identity A, this model B)`; `the model's identity is not set yet (a LAM2 file is keyed to it)`; `a LAM2 file for N experts, top-K` + `: not loaded` (expert_source.cpp:3176-3197)
40. LRC: `not a low-rank copy file`; `an LRC1 file has no shape and is for 2560 x 640 experts, this model is N x M`; LRC2 header "a file for N layers, N experts, ..." and `a rank of R` (expert_source.cpp:6305-6322)
41. layer-shadow / slot-share / layer-live: `strata serve: <what>: <file> is for another model or shape: ignored, starting fresh` and `... (layers or bins): ignored`; `... is incomplete (shorter than its header says): rejected`; `... is not a layer histogram`
42. profile: `read_expert_profile: <path> ... different artifact` (expert_cache.cpp:114); profile key sidecar: the other model's file is renamed to `<profile>.stale-<hex>` (generate.cpp:8571-8580)
43. subfit: `subfit learner file for N experts, this model has M; not loaded`; `subfit learner file of another model or shape; not loaded`; `subfit learner: the experts per layer must be 1..512` (throw, subfit_learn.cpp:221)
44. online tuner: `online-tune`/legacy: `is for another model or shape: starting fresh`; `is the old format for another shape: starting fresh` (generate.cpp:12326-12340)
45. drafter: `mtp: <dir>/experts.txt is N experts of X x Y, the model is A x B` (mtp.cpp:213); `mtp: <dir>/experts.txt top_k K is not in 1..E`; `experts.bin is shorter than N blobs` (mtp.cpp:507); `strata mtp: STRATA_MTP_SLOTS ignored: the drafter is N experts, top K (compiled: 512 x 10, 256 x 8)` (mtp.cpp:933)
46. session: `session file: saved with another model (model fingerprint differs)`; `session file: saved with another engine configuration (config fingerprint differs)` (conversation_file.cpp:1209-1210)
47. peer / remote: `peer experts: window too large` (peer_experts.cpp:247); `CUDA<d> experts: invalid layer, routing width or window size` (remote_experts.cpp:265)

## H. Things I could not check (scope boundary or time)

- Kernels and prefill (src/kernels, src/prefill, include/strata/kernels): their `*_shape_supported` predicates and the compile-time constants they pin are other agents' scope; I read only the predicates' call sites (kernel_shape_refusal).
- Non-native (canonical pack) start-up: no model file is read; the Flash-Next shape is assumed. Whether a non-native run can be pointed at a non-Flash-Next model is not verified.
- Whether the drafter's dense.bin / draft_vocab.bin / embd.bin are shape-checked on read (C19).
- subfit sample reader's caller (C13): the n_embd/n_layers header is read; the comparison against the running model was not found in scope.
- Callers of `latent_moe.cpp run_layer` (returns false on unsupported type; caller not read).
- The `model_family_not_supported` text (model_family.hpp) and `check_engine_architecture` callers outside generate.cpp were not read.
- qwen35 (Qwen3.6) engine (src/qwen35/q36_engine.cu, q36_kernels.cuh, q36ref.cu): 66 literal hits, its own engine reached only by family Qwen35Moe. Not read line by line; its fast path `n_expert == 256 && Kp == 8` (q36_engine.cu:1795, 2003) is family-gated, so a qwen4exp shape never reaches it.
- Verify.cpp was read at its shape-variable sites and its literal hits; the 1000+ lines of its code were not read in full.
- Timing/behaviour of the warm paths was not evaluated (read-only).
- I did not build, run, or touch the GPU or port 8095; no source was modified; nothing committed or pushed.
