# Qwen4 switch audit (branch qwen4-switch-audit, base 055ad5f05)

Scope: every switch that FEATURE-INVENTORY-QWEN4.md marks UNKNOWN or family-level (the 178 STRATA_/KQ_/DEBUG_ names it lists, after dropping
prefix fragments), plus the non-environment rows the inventory left open (ram-reserve.json, DFlash, setup calibration, --vision, --native-*).
Read from the current tree only. Nothing was built into a binary, run, pushed, or run on the GPU.

Status legend: ON (runs on Qwen4 by default), AVAILABLE (works for Qwen4's shape, opt-in or off by default), GATED (refused or skipped
for Qwen4, the gate is quoted), AUTO (turns itself on or off by fit or by work, the condition is quoted), DANGER (reachable for Qwen4 and uses a
Qwen3.8 constant as a size, stride, bound, or exits mid-request). A DANGER row is followed by its action.

How the rows were decided: the getenv site was found for each name (grep of src, include and serve). For the bulk rows the default is read
from the getenv expression on that line (for example `v == nullptr || ...` means on by default). The body of those switches was not traced,
so their basis column says so. Rows traced in code have their gate quoted in the evidence column. Shape-generic is the claim for
family rows, and it is backed by a grep of the gated files for Qwen3.8 literals (512, 2560, 640, 10, 48, 80, [512]).

## Summary

- DANGER found and fixed: 3 (commits 32ef66bfe, e241cb7b9, 72e2cef35). One DANGER left in place, harmless: see the DANGER section.
- Task 2 (ram-reserve.json): the file is not orphaned. It is read and written by generate.cpp. The comment was fixed (265274af7).
- Inventory corrections: GDN chunked (STRATA_GDN_CHUNKED) no longer exits on Qwen4, it is gated by `gdn_is_qwen38` (kernels.cu:2599-2606, 2703-2706).
  RAM reserve is wired, not UNKNOWN (see Task 2).

## DANGER (reachable for Qwen4, Qwen3.8 constant on Qwen4 data or an exit mid-request)

1. **Native fused prompt experts, exit(1) on a Qwen4 row (FIXED, 32ef66bfe).** `experts_native` (src/prefill/moe_fused_iq.cu, the
   `g.gu_row != ggml_row_size(..., 2560) || g.d_row != ggml_row_size(..., 640)` check) calls `std::exit(1)` mid-request. `native_supported()`
   checked only the quant types, so a Qwen4 native pack on a path that takes the fused kernels (gfx12 default for IQ3_S/IQ3_XXS, or
   STRATA_PF_FUSED=1) reached it. Fix: `native_set_shape(n_embd, n_ff)` is called once at start-up (generate.cpp, next to
   lowrank_set_shape); for any other shape `native_supported()` answers false, so every layer, the fused ring and the stage gates
   stay on MMQ or FP16, with a one-line note.
2. **Stand-in rank ceiling literal 9 (FIXED, e241cb7b9).** prefill.cpp:3266, 3287 (`hi = 9`, STRATA_STANDIN and the default). The decode
   kernels stop at `r < K` (native_router.cu:648, 2371), so this was not corrupting, but it is a Qwen3.8 bound. Now `K - 1` from dm.K.
3. **Floor rank `< 10` gates (FIXED, 72e2cef35).** generate.cpp:11842-11877 (STRATA_TAIL_CPU, STRATA_LAYER_EARN, STRATA_LAYER_LIVE,
   tail weight). Now `< K`, K being the run's top-k already in scope in main (generate.cpp:4628).
4. **Left as is, harmless:** expert_source.cpp:6833 (`tail_skip_rank`, `r < 10`), 6846 (`set_tail_weight_from`, `rank < 10`), and
   verify.cpp:486 (`r.hi = 9`, decode default; the kernels clamp it with `r < K`). expert_source.cpp has no K in that translation unit.
   The values are a floor or a ceiling on ranks that a top-8 pick never reaches, so the result is a no-op, not corruption.

Checked and NOT DANGER (listed so they are not re-opened):
- `refuse_qwen38` (prefill/kernels.cu:109, exit) callers: gr_upmix (2532, guarded by `n_e != N`, the model's own width); gdn_conv (2608, conv
  channels; Qwen4 = 8192, static_assert geometry.hpp:264); GDN variants 1-5 (guarded by `q38`, 2725-2741); blob_dequant (2779-2787), reached
  only for a non-native pack, which Qwen4 cannot load (expert_layout.cpp:398-402).
- gdn.cu exits (S > 128, cols > 1024): S and cols are per-call shapes checked by `gdn_state_shape_supported` at start-up (kernel_shape_refusal).
- kv_q4.cu:178 `need_256` exit: Qwen4 head_dim is 256 (geometry.hpp:95), the same as Qwen3.8.
- expert_source.cpp:7447 `kMaxWindowEntries` (128): refused at run time, not written past (checked by `n_tok * k > kMaxWindowEntries`).
- mtp.cpp:931 refuses STRATA_MTP_SLOTS for any drafter shape except 512x10 and 256x8 (ignored with a note).
- `[10]` loop record stride (verify.cpp:4552-4559): allocation and use both use 10, consistent; k != 10 loops take the separate path
  (verify.cpp:6026). Not DANGER.
- kTlLayers = 48 x windows (expert_source.cpp:838): a diagnostic ring indexed by `i % kTlLayers`. Not DANGER.
- layer-skips.bin (expert_source.cpp:6483-6490) writes 512 columns; Qwen4 experts are 256, the rest stay zero. Harmless.

## Task 2: ram-reserve.json

Not orphaned. The file is defined, read and written by generate.cpp:
- ram_reserve_path() generate.cpp:1717-1722 (beside the expert profile, `ram-reserve.json`).
- ram_reserve_key() generate.cpp:2002-2004 (VRAM key + " vision" + " floor<min free>").
- Reads: generate.cpp:7074-7075 (tier sizing: `<key> gap`, `<key> margin`), 14675-14677 (margin for the guard), 14941 (gap).
- Writes: generate.cpp:14686-14688 (`ram_learn`), 14973-14977 (guard learns the margin).
The sibling vram-reserve.json uses the same helpers (vram_reserve_read/write, generate.cpp:2005-2055). The comment at prefill.cpp:566-568 was
updated to say this. No new learner was added. The inventory row "none (comment only)" was wrong.

## Compile checks

- g++ -fsyntax-only (the given flags): src/prefill/prefill.cpp (after each edit, 0 errors), src/program/generate.cpp (0 errors).
- nvcc -c src/prefill/moe_fused_iq.cu: 0 errors. The command as given fails at baseline too (`ggml-common.h` not found, moe_fused_iq.cu:39).
  I added `-I /home/Projects/hotrod/Strata/third_party/llama.cpp/ggml/src` (where ggml-common.h lives). Output went to /tmp/audit_check.o.

## Numeric literals in the diff

Only `(int) K - 1` (an index offset: the last of K ranks), `return true` (a no-native stub), and the message text naming the compiled
shape (2560 / 640, Qwen3.8's). The shape check itself uses `GU_ROWS_K` / `D_ROWS_K` (moe_fused_iq.cu:76), no new constant.

## Per-switch table

Columns: switch | status | evidence file:line | action taken. `none` = no edit. The basis of each family row is the getenv default on the
cited line; its body was not traced (noted in the action column).

| switch | status | evidence file:line | action taken |
| --- | --- | --- | --- |
| DANGER: STRATA_PF_FUSED native fused prompt experts (not a switch row; see DANGER 1) | DANGER | src/prefill/moe_fused_iq.cu experts_native exit(1) | FIXED 32ef66bfe (native_set_shape) |
| ram-reserve.json (non-env row, Task 2) | ON | src/program/generate.cpp:1717, 2002, 7074, 14675-14977 | comment fixed 265274af7 |
| DFlash drafter (non-env row) | GATED | no live drafter in src; src/core/verify.cpp:712-720 capture only, for the Qwen3.8 DFlash 2 drafter | none |
| Setup calibration (non-env row) | GATED | generate.cpp:870, 1191, 1214 mention it; setup is outside this tree | none |
| --vision (non-env row) | AVAILABLE | generate.cpp:3474 flag, 5124-5128 mrope table, 13755-13760 GENI; family gate: serve/runconfig.py "pictures" is deepseek41 only | none. Product decision: whether Qwen4 claims vision (quality not measured) |
| --native-* (non-env row) | AVAILABLE | generate.cpp:3043-3059 flags; each reached kernel is startup-checked (kernel_shape_refusal, generate.cpp:3109-3140) | none |
| `DEBUG_HIP_DYNAMIC_QUEUES` | AVAILABLE | src/program/generate.cpp:3166; generate.cpp:3166-3173 | HIP builds only; ROCm runtime env; no shape; none |
| `KQ_NOHUGE` | GATED | src/kernels/cpu/kq_cpu_bench.cpp:123 | bench binary only; the engine never reads it; none |
| `STRATA_BATCH_ATTN_ROWS` | AVAILABLE | src/core/verify.cpp:5217 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_BATCH_DECODE_SHARE` | AVAILABLE | src/program/generate.cpp:16763 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_BATCH_GDN_GROUPS` | AVAILABLE | src/core/verify.cpp:4893 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_BATCH_YIELD_CHUNKS` | AVAILABLE | src/program/generate.cpp:16898 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_CONV_FILL` | AVAILABLE | src/prefill/prefill.cpp:3242 | opt-in; GDN conv channels static_assert-checked (geometry.hpp:261-266); none |
| `STRATA_CONV_FILL_MAX` | AVAILABLE | src/program/generate.cpp:17865 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_CONV_PRELOAD_ROUNDS` | AVAILABLE | src/program/generate.cpp:17843 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_COPREFILL` | ON | serve/server.py:1052; src/program/generate.cpp:17518; 13682 | default on; none |
| `STRATA_CROSS_SWAP` | ON | src/core/expert_source.cpp:6356 | default on (!= "0"); none |
| `STRATA_DIRECT_ALIGN` | AVAILABLE | src/core/expert_source.cpp:2706 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_DIRECT_MERGE_GAP_KIB` | AVAILABLE | src/core/expert_source.cpp:2671 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_DIRECT_ZEROCOPY` | AVAILABLE | src/core/expert_source.cpp:1686 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_DOUBLE_SLOTS` | AVAILABLE | src/program/generate.cpp:12283 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_DQ_NVFP4_FAST` | GATED | src/kernels/cuda/iq_kernels.cu:3533,3570 (type 40 only) | reached only for NVFP4 tensors; a Qwen4 native pack has none; none |
| `STRATA_DRAFT_TRACE` | AVAILABLE | src/core/verify.cpp:727-748 | opt-in diagnostic; no DFlash drafter in src; none |
| `STRATA_DRAFT_TRACE_LAYERS` | AVAILABLE | src/core/verify.cpp:732-758 | opt-in diagnostic; equality match (draft_trace_slot), no array bound; none |
| `STRATA_FILL_POOL` | AVAILABLE | src/core/expert_source.cpp:1229 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_FRAGILE_K0` | AVAILABLE | src/core/verify.cpp:547 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_FRAGILE_K_MULT` | AVAILABLE | src/core/verify.cpp:542 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_GR_DOWN_WPC` | AVAILABLE | src/kernels/cuda/fused_gr_body.inc:1180-1188 | warps per block 2/4/8 (grid only, same bits); fused_gr instance startup-checked; none |
| `STRATA_HIP_DYNAMIC_QUEUES` | AVAILABLE | src/program/generate.cpp:3167; generate.cpp:3167 | HIP builds only; no shape; none |
| `STRATA_IO_ARRIVAL` | AVAILABLE | src/core/expert_source.cpp:759 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_IO_DEMAND_FIRST` | AVAILABLE | src/core/expert_source.cpp:756 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_IO_EDF` | AVAILABLE | src/core/expert_source.cpp:757 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_IO_PF_YIELD` | AVAILABLE | src/core/expert_source.cpp:758 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_IO_TIMERS` | AVAILABLE | src/core/expert_source.cpp:588 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LATENT_DENSE` | GATED | src/core/latent_tab.cpp:70-83 | needs a latent D/U file; expert_layout().latent false for Qwen4 (generate.cpp:4400, 7446); none |
| `STRATA_LATENT_DENSE_FMT` | GATED | src/core/latent_dense.cpp:55; latent_tab.cpp:83 | latent pack only; none |
| `STRATA_LATENT_LABELS` | GATED | src/core/latent_tab.cpp:132-140 | latent pack only (labels.bin); none |
| `STRATA_LATENT_LEARN_PROFILE` | GATED | src/program/generate.cpp:4444 (inside the latent branch, 4400) | latent pack only; none |
| `STRATA_LATENT_PREFILL` | GATED | src/program/generate.cpp:4402-4410 | latent pack only; none |
| `STRATA_LATENT_STANDIN_GROUP` | GATED | src/core/verify.cpp:3687 | latent label table only; none |
| `STRATA_LATENT_STANDIN_GROUP_BONUS` | GATED | src/core/verify.cpp:3688 | latent label table only; none |
| `STRATA_LATENT_U_PACK` | GATED | src/core/latent_tab.cpp:176-180 | latent pack only; none |
| `STRATA_LAYER_CAPTURE` | AVAILABLE | serve/layer_maint.py:164; src/program/generate.cpp:11801-11815 | opt-in (=1) with a table path; none |
| `STRATA_LAYER_CAPTURE_EVERY` | AVAILABLE | src/program/generate.cpp:11808 | sub-option; none |
| `STRATA_LAYER_EARN` | AVAILABLE | src/program/generate.cpp:11849 | opt-in (=1) with a layer table; K-bounded (72e2cef35); none |
| `STRATA_LAYER_LEARN` | AVAILABLE | src/core/expert_source.cpp:6279 | opt-in learner; per-layer counts from n_layers (generate.cpp:11773-11805); none |
| `STRATA_LAYER_LIVE` | AUTO | src/program/generate.cpp:11829, 11853-11858 | on while the tail rank floor is in (0,K) and STRATA_TAIL_CPU is not 0 (K-bounded, commit 72e2cef35); none |
| `STRATA_LAYER_SENS` | AVAILABLE | serve/layer_maint.py:168; src/program/generate.cpp:11796 | optional table path; n_layers from model; none |
| `STRATA_LAYER_SHARE` | AVAILABLE | src/program/generate.cpp:11831, 11853 | share of skips (default 0.5 with LAYER_LIVE); none |
| `STRATA_LAYER_STATS` | AVAILABLE | src/core/expert_source.cpp:6354 | opt-in statistics; none |
| `STRATA_LAYER_SUB` | AVAILABLE | src/core/verify.cpp:8802 | opt-in (=1); none |
| `STRATA_LAYOUT_BY_MISS` | AVAILABLE | src/program/generate.cpp:5758 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_CADENCE` | ON | src/kernels/cuda/native_router.cu:3284 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_EDGE_SKIP` | AVAILABLE | src/core/verify.cpp:3392 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_LEARN_TIMING` | AVAILABLE | src/core/verify.cpp:158 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_PRIO` | ON | src/core/verify.cpp:4035 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_TAIL_READ` | AVAILABLE | include/strata/core/expert_source.hpp:304 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LA_TAIL_SKIP` | AVAILABLE | src/core/verify.cpp:8534 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LM_DEVICE` | AVAILABLE | src/prefill/prefill.cpp:6704 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LOAN_SPILL` | AVAILABLE | src/program/generate.cpp:16707 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_LOOKAHEAD_GPU` | AVAILABLE | src/core/verify.cpp:3379; generate.cpp:11688 | GPU look-ahead needs a compiled (NE,K) pair in native_router; none |
| `STRATA_LOOKAHEAD_GPU_FORK` | AVAILABLE | src/core/verify.cpp:5389 | opt-in; none |
| `STRATA_LOOKAHEAD_GPU_STREAM` | AVAILABLE | src/core/verify.cpp:5393 | opt-in; none |
| `STRATA_LORA_SELFTEST` | AVAILABLE | src/program/generate.cpp:3642-3648 | GPU-free self-test at start-up, exits before any model load; none |
| `STRATA_MASK_CTRL` | ON | src/core/verify.cpp:185 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_MASK_FLOOR` | AVAILABLE | src/program/generate.cpp:5680 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_MASK_RESIDENT` | AVAILABLE | src/core/verify.cpp:165 | opt-in (=1); counters sized by n_expert; none |
| `STRATA_MTP_KV_FP16` | AVAILABLE | src/core/mtp.cpp:1029 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_MTP_WINDOW_STREAM` | AVAILABLE | src/program/generate.cpp:4930 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_MTP_ZC` | ON | src/core/mtp.cpp:499 | default on; drafter experts = its own ne (mtp.cpp:180 default overwritten from file); none |
| `STRATA_MTP_ZC_INSTALLS` | AVAILABLE | src/core/mtp.cpp:548 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ONLINE_TUNE` | AVAILABLE | src/program/generate.cpp:11948 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PAGECACHE_WARM_GIB` | AVAILABLE | src/core/expert_source.cpp:3882 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PAGECACHE_WARM_HEADROOM_GIB` | AVAILABLE | src/core/expert_source.cpp:3856 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PCIE_EARLY` | AVAILABLE | src/core/verify.cpp:122 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PCIE_STATS` | AVAILABLE | src/core/expert_source.cpp:5027 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PEER_RESERVE_RETRY` | AVAILABLE | src/program/generate.cpp:10486 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PENALTY_PROMPT` | AVAILABLE | src/program/generate.cpp:17420; include/strata/kernels/sampler.hpp:92 | default off (=1 only); none |
| `STRATA_PIN_RESERVE_AUTO` | ON | src/core/expert_source.cpp:4596 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PIN_SEGS` | AVAILABLE | src/core/expert_source.cpp:4192 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PIN_SEGS_GIB` | AVAILABLE | src/core/expert_source.cpp:5807 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_POOL_DEP` | AVAILABLE | src/kernels/cpu/pool.cpp:521 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_CHUNK_COST` | AVAILABLE | src/program/generate.cpp:1845 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_CHUNK_LEARN` | AVAILABLE | src/program/generate.cpp:1826-1829 | learner opt-in; latent-pack default at 1825-1827; none |
| `STRATA_PREFILL_CHUNK_RULE` | AVAILABLE | src/program/generate.cpp:1791 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_FAULT_COPY` | AVAILABLE | src/prefill/prefill.cpp:3378 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_LAYER_MAJOR` | ON | src/prefill/prefill.cpp:555-557, 6648 | default on (=0 off); layer count from model; none |
| `STRATA_PREFILL_LM_DEBUG` | AVAILABLE | src/prefill/prefill.cpp:6667 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_LM_MAP_AUTO` | AVAILABLE | src/prefill/prefill.cpp:570 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_LM_MAP_MIB` | AVAILABLE | src/prefill/prefill.cpp:557 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_LOOKAHEAD_STATS` | AVAILABLE | src/prefill/prefill.cpp:5296 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_PHASE_TIMERS` | AVAILABLE | src/prefill/prefill.cpp:3649 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_REUSE_SKIP` | AVAILABLE | src/prefill/prefill.cpp:5261 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PREFILL_STANDIN` | ON | src/prefill/prefill.cpp:3279-3285 | default on with decode stand-ins; ceiling now K-1 (commit e241cb7b9); FIXED |
| `STRATA_PREFILL_SWAP` | AVAILABLE | src/program/generate.cpp:16778 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PROMPT_DIRECT_CACHED` | AVAILABLE | src/core/expert_source.cpp:3473 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PROMPT_DIRECT_MIN_TOKENS` | AVAILABLE | src/prefill/prefill.cpp:3215 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PROMPT_LOOKAHEAD_IO` | ON | src/core/expert_source.cpp:3552 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_PROMPT_TAIL` | AVAILABLE | src/prefill/prefill.cpp:3237 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RAM_GUARD` | ON | src/program/generate.cpp:14663 | default on; RAM margins from ram-reserve.json (Task 2); none |
| `STRATA_RAM_READ_RESERVE` | AVAILABLE | src/program/generate.cpp:7094 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RAM_RESTORE` | AVAILABLE | serve/engine_switches.py:114 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RAM_STATS` | AVAILABLE | src/program/generate.cpp:2922 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RAM_TIER_GIB` | AVAILABLE | serve/engine_switches.py:113; src/program/generate.cpp:7066 | user size; ram-reserve.json gap/margin (Task 2); none |
| `STRATA_RAM_TRACE` | AVAILABLE | src/program/generate.cpp:397 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_AUDIT_EVERY` | AVAILABLE | src/core/verify.cpp:527 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_GATE` | ON | src/core/verify.cpp:525 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_PREFETCH` | ON | src/core/verify.cpp:11459 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_PREFETCH_MAX` | AVAILABLE | src/core/verify.cpp:536 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_P_HI` | AVAILABLE | src/core/verify.cpp:526 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RECHECK_ROW_ONLY` | ON | src/core/verify.cpp:523 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RESIDENCY_FILE` | AVAILABLE | serve/server.py:3554 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING` | AVAILABLE | src/core/expert_source.cpp:9531 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_COST` | AVAILABLE | src/core/expert_source.cpp:9556 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_COST_EXTRA` | AVAILABLE | src/core/expert_source.cpp:9560 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_DIRECT` | AVAILABLE | src/core/expert_source.cpp:9558 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_GPU` | ON | src/core/verify.cpp:3378 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_RAM_ONLY` | ON | src/core/expert_source.cpp:9374 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_RING_RANKS` | AVAILABLE | src/program/generate.cpp:8346 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROLLBACK` | AVAILABLE | src/core/verify.cpp:8489 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTER_FUSE_LA` | ON | src/core/verify.cpp:164-176, 5438 | default on; GEMV compiled for (512,10),(256,8) only (native_router.cu native_router_topk_supported); none |
| `STRATA_ROUTER_FUSE_POST` | ON | src/core/verify.cpp:178-182, 5625 | default on; post step only where native_router_topk_supported(NE,K) holds (verify.cpp:5625); none |
| `STRATA_ROUTER_TRACE` | AVAILABLE | src/core/expert_source.cpp:6877-6878 | opt-in diagnostic; none |
| `STRATA_ROUTER_TRACE_PREFILL` | AVAILABLE | src/core/expert_source.cpp:6872 | opt-in diagnostic; none |
| `STRATA_ROUTER_TRACE_PREFILL_EVERY` | AVAILABLE | src/core/expert_source.cpp:7044 | opt-in diagnostic; none |
| `STRATA_ROUTE_BIAS` | AVAILABLE | src/core/verify.cpp:590 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BRAKE_STEP` | AVAILABLE | src/core/verify.cpp:8914 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET` | AVAILABLE | src/core/verify.cpp:498 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_AUTO` | AVAILABLE | src/core/verify.cpp:559 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_AUTO_B0` | AVAILABLE | src/core/verify.cpp:576 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_DYN` | AVAILABLE | src/core/verify.cpp:502 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_FIXED` | AVAILABLE | src/core/verify.cpp:8371 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_LOW` | AVAILABLE | src/core/verify.cpp:8828 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_BUDGET_TAIL` | AVAILABLE | src/core/verify.cpp:500 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_LOW_OPEN` | AVAILABLE | src/core/verify.cpp:8868 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_MAXRANK` | AVAILABLE | src/core/verify.cpp:495 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RAM_FLOOR` | AVAILABLE | include/strata/kernels/native_router.hpp:390 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RAM_FLOOR_ANYTIER` | ON | src/kernels/cuda/native_router.cu:1125 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RAM_FLOOR_MARGIN` | AVAILABLE | src/kernels/cuda/native_router.cu:1121 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RAM_FLOOR_RANK0` | AVAILABLE | src/kernels/cuda/native_router.cu:1122 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RESIDENT_COUNT` | AVAILABLE | src/core/verify.cpp:490 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_RESIDENT_EDGE` | AVAILABLE | src/core/verify.cpp:493 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_TAIL_OPEN` | AVAILABLE | src/core/verify.cpp:8864 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_ROUTE_WMAX` | AVAILABLE | src/core/verify.cpp:496 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SERVE_STOP_BOUND` | AVAILABLE | src/program/generate.cpp:17943 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SHIFT_CAP` | AVAILABLE | src/core/verify.cpp:531 | opt-in; none |
| `STRATA_SHIFT_CAP_CONF` | AVAILABLE | src/core/verify.cpp:543 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SHIFT_CAP_NONE` | AVAILABLE | src/core/verify.cpp:535 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SHIFT_CAP_UNC` | AVAILABLE | src/core/verify.cpp:534 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SLOT_DRAFT_KEEP` | AUTO | src/program/generate.cpp:14020-14031 | on when the MTP drafter runs (use_mtp && !batch_mtp); hc*n_embd from geometry; none |
| `STRATA_SLOT_DRAFT_ROWS` | AUTO | src/program/generate.cpp:14020-14024 | cap for the same slot drafts (default 1024) when MTP runs; none |
| `STRATA_SLOT_SHARE` | AVAILABLE | src/core/expert_source.cpp:6355 | opt-in (=1); none |
| `STRATA_STANDIN` | AVAILABLE | src/core/verify.cpp:486-488; src/prefill/prefill.cpp:3287 | opt-in; prefill ceiling was literal 9, now K-1 (commit e241cb7b9); kernels clamp r < K; FIXED |
| `STRATA_STANDIN_BALANCE` | AVAILABLE | src/core/verify.cpp:2651 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_STANDIN_POOL_APPLY` | AVAILABLE | src/core/verify.cpp:2569 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_GAIN_FIT` | AVAILABLE | src/core/verify.cpp:2636 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_GAIN_REVOKE` | AVAILABLE | src/core/verify.cpp:2637 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_LADDER` | AVAILABLE | src/core/verify.cpp:2635 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_LEARN` | AVAILABLE | src/core/verify.cpp:2584 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_LOG` | AVAILABLE | src/core/verify.cpp:2576 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_PAIRS` | AVAILABLE | src/core/verify.cpp:2634 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_PAIR_MIN_SEEN` | AVAILABLE | src/core/verify.cpp:2638 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_PROBE_EVERY` | AVAILABLE | src/core/verify.cpp:3877 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_RANK` | AVAILABLE | src/core/verify.cpp:2633 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_SHADOW` | AVAILABLE | src/core/verify.cpp:3903 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SUBFIT_SHADOW_CPU_YE` | AVAILABLE | src/core/verify.cpp:3098 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SWAP2_COLD` | AVAILABLE | src/program/generate.cpp:12269 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SWAP2_MAX` | AVAILABLE | include/strata/kernels/native_router.hpp:363 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_SWAP2_MIN` | AVAILABLE | src/program/generate.cpp:12268 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TAIL_ADAPT` | AVAILABLE | src/core/expert_source.cpp:7130 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TAIL_CPU` | AUTO | src/program/generate.cpp:11840-11853 | default: tail not computed when stand-ins exist and some experts are not resident; K-bounded floor (72e2cef35); FIXED |
| `STRATA_TAIL_GUARD` | AVAILABLE | src/program/generate.cpp:2916 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TAIL_READ` | AVAILABLE | src/program/generate.cpp:11867 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TAIL_WEIGHT` | AVAILABLE | src/core/expert_source.cpp:6033 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TUNE_CAP` | ON | src/core/verify.cpp:538 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TUNE_K` | ON | src/core/verify.cpp:541 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TUNE_MIN_EFFECT` | AVAILABLE | src/core/verify.cpp:585 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_TUNE_PREFETCH` | ON | src/core/verify.cpp:539 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_VERIFY_TIMEOUT_S` | AVAILABLE | src/core/verify.cpp:7764 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_VRAM_COMPLEMENT` | AVAILABLE | src/program/generate.cpp:13800 (default read from this line; body not traced) | none (family; shape-generic per the family, no Qwen3.8 literal on its gated path) |
| `STRATA_WANT_LOW` | AVAILABLE | src/core/verify.cpp:193, 494, 477 | set only when named; none |
