# 01 inventory: DeepSeek-V4.1 engine (Strata-ds, ds-v41) vs Qwen living tree (Strata-living-ds, living-ds)

Read-only survey. Nothing under /home/Projects was edited; nothing built or run.

- DS tree: /home/Projects/hotrod/Strata-ds, HEAD f2bad3849 on branch ds-v41
- Qwen tree: /home/Projects/hotrod/Strata-living-ds, HEAD de71c4acc on branch living-ds
- Common ancestor: 477ac13cbe8e582c20484871ce459d20d82df09d (verified with `git merge-base`)
- Working-tree state: DS has 4 untracked `strata-ds41*.json.bak*` files (not part of the tree). Qwen is clean.
- Machine-readable side files in this directory: `ds_tree.txt`, `liv_tree.txt` (ls-tree of both HEADs), `both.txt` (paths present in both trees with blob ids), `differ_paths.txt`, `numstat.txt` (per-file diff sizes, all 199 differing src/include/CMake/serve/tests/metal paths).

Line counts are `wc -l`. Byte counts are `wc -c`. "Role" is taken from each file's own header comment (quoted by file:line 1 unless noted). Nothing was compiled.

---

## (1) Files in Strata-ds/src/dsv41

Totals: 59 top-level files, 44,199 lines, 2,523,339 bytes. Plus `vendor/` with 5 files, 4,842 lines, 226,856 bytes. Grand total 64 files, 49,041 lines (matches `git diff --stat 477ac13 HEAD -- src/dsv41`: 64 files, +49,041, no deletions, so the whole directory is new since the ancestor).

| file | lines | role (from the file's own header) |
|---|---:|---|
| ds4_model.cu | 18802 | the DS model: loading, forward pass, decode/prefill loop, all engine policies (1.1 MB) |
| ds4_kernels.cu | 3406 | device kernels: attention, norms, router, finish, stand-in kernels |
| ds4_main.cpp | 2961 | `strata-dsv41` entry point: CLI, `--pack-info`, `--batch`, serving loop |
| ds4_standin_tune.hpp | 1004 | stand-in budget tuner (host logic, no CUDA) |
| ds4_lowrank.hpp | 1029 | Q4: low-rank (SVD-style) copies of routed experts the weight rule skips |
| ds4_iq.cu | 1663 | i-quant routed-expert kernels on device (prompt and decode) |
| ds4_gguf.cu | 1766 | GGUF tensor access on device (ds4::gguf namespace) |
| ds4_gguf.cuh | 99 | header for ds4_gguf.cu |
| ds4_lalearn.cu | 924 | learned look-ahead (STRATA_LA_LEARN), "ported from Strata's native_router.cu" (line 1) |
| ds4_lalearn.cuh | 62 | header for ds4_lalearn.cu |
| ds4_subfit.hpp | 840 | Q1 "substitute-fit": live per-pair correction of a stand-in's output (host C++) |
| ds4_store.hpp | 814 | RAM tier of routed experts, used as a cache (whole experts, LRU/LFU policy) |
| ds4_iq_cpu.cpp | 782 | i-quant experts on the CPU lane |
| ds4_layer_rule.hpp | 588 | per-layer thresholds, per-layer cost learning, per-layer stand-in budget |
| ds4_tq.cu | 540 | trellis routed experts (TQK6/7, TQK5X/4X/5T/4T) on device |
| ds4_iq1m_codes.inc | 515 | generated table: iq1s grid codes (from ggml-common.h) |
| ds4_pool.hpp | 504 | CPU thread pool (`strata::ds4::Pool`), spin/affinity |
| ds4_kernels.cuh | 484 | header for ds4_kernels.cu |
| ds4_experts_rule.hpp | 222 | "faster mode" rule: experts per word (header only) |
| ds4_pick_rule.hpp | 29 | which way a prompt is read: chunked "flow" pass vs other (header only) |
| ds4_gguf_cpu.cpp | 438 | GGUF reader on the CPU side |
| ds4_gguf_cpu.hpp | 106 | header for ds4_gguf_cpu.cpp |
| ds4_gg_cpu.cpp | 306 | CPU lane for ggml block types (IQ2_XXS..Q4_K), used by the ggml-based bench |
| ds4_os.hpp | 658 | OS services: unbuffered/O_DIRECT reads, page residency, huge pages, affinity (Linux and Windows) |
| ds4_os_apple.h | 57 | macOS shim for ds4_os.hpp (guarded `__APPLE__`) |
| ds4_engram_io.hpp | 275 | Project Maya "engram" row cache and batched reader (EgRowCache, EgReader) |
| ds4_io_selftest.hpp | 233 | DS4_IO_SELFTEST=1: file-read path self-test |
| ds4_timeline.hpp | 231 | Monitor decode timeline ("ported from Strata-HotRod") |
| ds4_paired_test.hpp | 204 | paired sequential test for on-line tuners (PairStats, Rule, Verdict, Reason, wilson90) |
| ds4_rollback.hpp | 181 | DS4_ROLLBACK=1: host bookkeeping of stand-in rollback (restore-point ring) |
| ds4_penalty.hpp | 187 | repetition/frequency/presence penalties (header says it mirrors Qwen's sampler, line 5) |
| ds4_standin_req.hpp | 262 | S14: per-request stand-in strictness (host only) |
| ds4_packinfo.cpp | 273 | `--pack-info` report of a pack (host only) |
| ds4_packinfo.hpp | 13 | header for ds4_packinfo.cpp |
| ds4_vision.cu | 625 | vision path (cuBLAS + CUDA) |
| ds4_vision.cuh | 114 | header for ds4_vision.cu |
| ds4_attn_split.cuh | 207 | split-KV sparse attention for DS attention |
| ds4_mx_kern.inc | 251 | MX (MXFP4) kernel body, included into ds4_kernels.cu / ds4_iq.cu |
| ds4_iq_hip.inc | 339 | i-quant prompt sets on gfx12 matrix cores (WMMA) |
| ds4_iq_hip_r.inc | 232 | part of ds4_iq_hip.inc: weights into matrix-core registers |
| ds4_iq_hip_s.inc | 162 | part of ds4_iq_hip_r.inc: 64-value weight steps |
| ds4_iq.cuh | 144 | header for ds4_iq.cu |
| ds4_tq_cpu.cpp | 138 | trellis routed experts on the CPU lane (uses Strata's tq_cpu.hpp) |
| ds4_tqw.cuh | 138 | gfx12 WMMA form of the trellis expert GEMV |
| ds4_batch.hpp | 111 | `--batch` on the DS engine: N slots, env parsing, own_profile |
| ds4_kvgrow.hpp | 111 | `--kv-grow` sizing arithmetic (no GPU) |
| ds4_kvgrow_move.hpp | 130 | `--kv-grow` step 2 choice (no GPU) |
| ds4_kvslots.hpp | 105 | `--kv-grow` ownership ledger: which granule holds an expert or KV |
| ds4_slotmeta.hpp | 106 | kept-conversation (slot) .meta bookkeeping (no GPU) |
| ds4_tune_selftest.hpp | 134 | DS4_TUNE_SELFTEST=1: Q6 statistics self-test |
| ds4_standin_pool.hpp | 99 | DS4_STANDIN_LEARN pooled estimates (Sums, Est, estimate) |
| ds4_model.hpp | 284 | `class Model` declaration for the DS model |
| ds4_numerics.cuh | 65 | numeric helpers for device code (bf16/fp16/fp8) |
| ds4_launch.h | 37 | `strata_ds4_launch`: one kernel-launch spelling for CUDA/HIP, Metal dispatch |
| ds4_q3k.cuh | 29 | one value of a ggml Q3_K superblock |
| ds4_q6k.cuh | 30 | one value of a ggml Q6_K superblock |
| ds4_wmma.cuh | 39 | gfx11/gfx12 WMMA fragments (includes `<hip/hip_runtime.h>`) |
| sampler_stat.inc | 107 | sampler statistics harness (text shared with sampler_stat_main.cu) |
| sampler_stat_main.cu | 4 | CUDA standalone wrapper for sampler_stat.inc |

vendor/ (5 files, 4,842 lines):

| file | lines | role |
|---|---:|---|
| vendor/exl3.cu | 1755 | EXL3 (trellis) matrix kernels; `strata::dsv41k::exl3` namespace |
| vendor/exl3_legacy.cu | 968 | pre-sm_80 NVIDIA decode kernels that exl3.cu dispatches to (not built on HIP) |
| vendor/exl3_cpu.cpp | 1287 | EXL3 on the CPU |
| vendor/moe_win.cu | 58 | MoE window kernel |
| vendor/sampler.cu | 774 | sampler kernels (sample_tokens / sample_draft / sample_verify) |

---

## (2) Dependencies taken from OUTSIDE src/dsv41

Notation: `[DS]` = exists only in the DS tree, so the Qwen tree has no copy. `[both]` = same path in both trees. `[sys]` = system or toolkit header. `[guard]` = included only under the named macro.

### 2a. Shared Strata headers (outside src/dsv41)

| include (as written) | file as it resolves | where it is | in both trees? | used by (file:line) |
|---|---|---|---|---|
| `strata/dsv41/exl3.hpp` | include/strata/dsv41/exl3.hpp (12,041 B) | DS tree only | [DS] | ds4_gguf.cuh:17, ds4_model.cu:44, vendor/exl3.cu:26, vendor/exl3_legacy.cu:23, sampler_stat.inc uses sampler.hpp (line 16) |
| `strata/dsv41/exl3_cpu.hpp` | include/strata/dsv41/exl3_cpu.hpp | DS tree only | [DS] | ds4_gguf_cpu.cpp:6, ds4_model.cu:43, vendor/exl3_cpu.cpp:16 |
| `strata/dsv41/moe_win.hpp` | include/strata/dsv41/moe_win.hpp | DS tree only | [DS] | ds4_model.cu:46, vendor/moe_win.cu:6 |
| `strata/dsv41/sampler.hpp` | include/strata/dsv41/sampler.hpp | DS tree only | [DS] | ds4_model.cu:47, vendor/sampler.cu:19, sampler_stat.inc:16 |
| `strata/dsv41/hip_extra.h`, `hip_or_cuda.h` | include/strata/dsv41/ | DS tree only | [DS] | CMake `-include` only (CMakeLists.txt:967,970,982,1031), tests |
| `strata/core/vmm.hpp` | include/strata/core/vmm.hpp | both (same blob d8bcf0b5) | [both] | ds4_model.cu:40 (VMM for device 0 expert arena). Its .cpp is src/core/vmm.cpp: DIFFERS (see §4) |
| `strata/program/batch_read.hpp` | include/strata/program/batch_read.hpp | both, blobs differ (DS a93f74ab vs Qwen a1c37b76) | [both, DIFFERS] | ds4_main.cpp:36 ("Qwen's, shared header") |
| `strata/kernels/f16_bits.hpp` | include/strata/kernels/f16_bits.hpp | both, identical blob 396d690a | [both] | ds4_model.cu:45, vendor/exl3_cpu.cpp:18 |
| `strata/kernels/cpu/expert_layout.hpp` | include/strata/kernels/cpu/expert_layout.hpp | both, differs | [both, DIFFERS] | ds4_gg_cpu.cpp:15 |
| `strata/kernels/cpu/iq_avx2.hpp`, `iq_avx512.hpp` | include/strata/kernels/cpu/ | both, differs | [both, DIFFERS] | ds4_gg_cpu.cpp:16-17 |
| `strata/kernels/cpu/native_expert.hpp` | include/strata/kernels/cpu/native_expert.hpp | both, differs | [both, DIFFERS] | ds4_iq_cpu.cpp:11 (guarded STRATA_NATIVE_EXPERTS) |
| `strata/kernels/cpu/tq_cpu.hpp` | include/strata/kernels/cpu/tq_cpu.hpp | DS tree only (Qwen has no tq_cpu.hpp) | [DS] | ds4_tq_cpu.cpp:15 |
| `src/prefill/wmma_gemm.h` (`"wmma_gemm.h"`) | src/prefill/wmma_gemm.h | both, DS adds 8 lines | [both, DIFFERS] | ds4_model.cu:49 (via -Isrc/prefill) |

### 2b. Third-party / ggml

| include | where it comes from | in both trees? | used by |
|---|---|---|---|
| `ggml.h`, `ggml-cpu.h` | pinned upstream ggml (CMake fetches it; `STRATA_GGML_DIR` overrides; third_party/ggml holds only LICENSE, VERSION.txt, ggml-common*.h in the DS tree) | not tracked in either tree | ds4_gg_cpu.cpp:13-14, ds4_iq_cpu.cpp:16-17 |
| `ggml-common.h` | third_party/ggml/ggml-common.h | both (living has 3 tracked files in third_party/ggml) | ds4_iq.cu:20, ds4_iq_cpu.cpp:15, ds4_iq1m_codes.inc (header comment) |
| `ggml-common-tq.h` | third_party/ggml/ggml-common-tq.h (blob 6e00a97d) | DS only | [DS] ds4_tq.cu:18 (tq_lut_f16) |

### 2c. Runtime, GPU and system headers

| include | defined where | in both trees? | used by |
|---|---|---|---|
| `<ds4_metal_host.h>` | metal/include/metal_compat/ds4_metal_host.h (111 lines) | DS only; Metal-only | ds4_gguf.cu:7, ds4_iq.cu:8, ds4_kernels.cu:8, vendor/exl3.cu:24, vendor/sampler.cu:21 — all under `#if defined(STRATA_METAL)` |
| `<strata/gpu/runtime.hpp>` | metal/include/strata/gpu/runtime.hpp | DS only; Metal-only | vendor/sampler.cu:26 — under `STRATA_METAL` |
| `"ds4_launch.h"` / `"../ds4_launch.h"` | src/dsv41/ds4_launch.h (37 lines) | local | ds4_gguf.cu:4, ds4_iq.cu:5, ds4_kernels.cu:5, vendor/*.cu (exl3.cu:22, exl3_legacy.cu:22, moe_win.cu:5, sampler.cu:18). On Metal it maps to metal/include/metal_compat/cuda_launch.h (ds4_launch.h:2) |
| `ds4_os_apple.h` | src/dsv41/ds4_os_apple.h (local) | local | ds4_os.hpp:10 under `__APPLE__` |
| `<cuda_runtime.h>`, `<cuda_fp16.h>`, `<cuda_bf16.h>`, `<cuda_fp8.h>`, `<mma.h>` | CUDA toolkit, or metal/include/metal_compat (Metal) | toolkit | ds4_numerics.cuh:9-13, ds4_gguf.cu:16,18, ds4_iq.cu:13,15, ds4_model.cu:53, many more |
| `<cublas_v2.h>` | CUDA toolkit; metal/include/metal_compat/cublas_v2.h; hip_compat | toolkit | ds4_model.cu:52, ds4_vision.cu:16 |
| `<hip/hip_runtime.h>` | HIP toolkit; include/strata/platform/hip_compat (strata_hip.h) | toolkit | ds4_wmma.cuh:8, ds4_tqw.cuh:8 |
| `<intrin.h>`, `<cpuid.h>`, `<immintrin.h>`, `<psapi.h>`, `<windows.h>`, `<timeapi.h>`, `<mach/mach.h>`, `<libproc.h>`, `<sys/sysctl.h>` | system headers under per-OS guards | sys | ds4_pool.hpp, ds4_os.hpp, ds4_os_apple.h, vendor/exl3_cpu.cpp:32-34 |

### 2d. Not outside the DS tree (for completeness)

Every other `#include "ds4_*"` is inside src/dsv41. `sampler_stat_main.cu` includes `vendor/sampler.cu` (a DS path). `ds4_main.cpp` gets `DS4_BUILD_ID` from CMake (CMakeLists.txt:913).

---

## (3) CMake wiring of the DS target (Strata-ds CMakeLists.txt and cmake/)

cmake/ holds only `ggml_tq_overlay_test.cmake`, `hip_backend.cmake`, `strata_ggml_tq_overlay.cmake`, `strata-utf8.manifest`. None of them mention dsv41 or ds4 (grep was empty for `dsv41|DS4|ds4` in cmake/). All DS wiring is in the top-level CMakeLists.txt.

- **Option** (CMakeLists.txt:884): `option(STRATA_BUILD_DSV41 "..." OFF)` — default OFF.
- **CUDA arch default when DSV41 is on** (CMakeLists.txt:198-200): `CMAKE_CUDA_ARCHITECTURES "86-real;89-real;120"` instead of the Qwen default `120`.
- **Only built if** `STRATA_BUILD_DSV41 AND NOT STRATA_HIP_GFX906` (CMakeLists.txt:885). A second path at CMakeLists.txt:2768 builds only `ds4_gg_bench` when there is no GPU backend.
- **Static lib `strata_dsv41_kernels`** (CMakeLists.txt:886-892): sources `vendor/exl3.cu`, `vendor/sampler.cu`, `vendor/moe_win.cu`, `vendor/exl3_cpu.cpp`, plus `vendor/exl3_legacy.cu` when `NOT STRATA_ENABLE_HIP`. Include dirs: `include/` and `_strata_gpu_include_directories`. Links `${_strata_gpu_runtime_target}` (CUDA::cudart or strata_hip_runtime, lines 182/261/265).
- **Executable `strata-dsv41`** (CMakeLists.txt:893-896): `ds4_main.cpp ds4_model.cu ds4_kernels.cu ds4_vision.cu ds4_gguf.cu ds4_gguf_cpu.cpp ds4_iq.cu ds4_iq_cpu.cpp ds4_tq.cu ds4_tq_cpu.cpp ds4_gg_cpu.cpp ds4_packinfo.cpp ds4_lalearn.cu`. Not listed by CMake: ds4_* headers, the .inc files, sampler_stat*, ds4_os_apple.h. These come in by #include.
- **Also added** `src/core/vmm.cpp` (CMakeLists.txt:900), unless `WIN32 AND STRATA_ENABLE_HIP`.
- **Compile defines**: `DS4_BUILD_ID` on ds4_main.cpp only (line 913). `STRATA_DSV41_TQ_CPU=1` when `STRATA_NATIVE_EXPERTS` (line 927). `DS4_TQ_PORTABLE=1` on one test target.
- **Include dirs** (914-916): `include/`, `_strata_gpu_include_directories`, `third_party/ggml`, `src/prefill`.
- **Link libs** (918-926): `strata_prefill`, `strata_dsv41_kernels`, `${_strata_gpu_runtime_target}`, `${_strata_gpu_blas_target}`, `Threads::Threads`. Plus `strata_core` only on Windows HIP (line 923), and `strata_kernels_cpu` when `STRATA_NATIVE_EXPERTS` (line 926).
- **Forced ggml CPU flags**: `GGML_BMI2 OFF` when `STRATA_BUILD_DSV41` (CMakeLists.txt:1916-1918). The comment there explains the Zen 1/2 PDEP issue. This changes the ggml-cpu build for every engine built in that configure.
- **Tests** (CMakeLists.txt:931-1027): `ds4_gg_bench`, `ds4_route_guard_test`, `ds4_tq_test`, `ds4_tq_test_portable`, `ds4_iq_test`, `ds4_batch_test`, `ds4_slot_test`, `ds4_experts_rule_test`, `ds4_pick_rule_test`, `ds4_timeline_test`, `ds4_standin_tune_test`, `ds4_tune_selftest`, `ds4_standin_req_selftest`, `ds4_rollback_selftest`, `ds4_lalearn_test`, `ds4_standin_test`. Test sources are under tests/dsv41/ and tools/trellis/tqenc.cpp. The DS tree has 26 files under tools/trellis/; the Qwen tree has 0.
- **HIP**: `-include include/strata/dsv41/hip_extra.h` on the DS targets (CMakeLists.txt:1030-1032).
- **Qwen tree**: no `dsv41`/`ds4` option, target, or source in its CMakeLists.txt (grep empty). `strata_kernels_cpu` in the Qwen tree (CMakeLists.txt:1830-1834) does NOT include `tq_cpu.cpp`.

---

## (4) Same-named shared files that DIFFER between the trees

Method: `git ls-tree -r HEAD` in both trees, joined by path. 3,274 paths exist in both. 458 of them have different blobs. 199 of those are under src/, include/, CMakeLists.txt, serve/, tests/, or metal/include/ (the set that matters for an engine port; full list with sizes in `numstat.txt`). `git diff --stat 477ac13 HEAD` per tree: DS 2,338 files changed (+447,620 / -11,624); Qwen 941 files (+210,733 / -53,323). For the 199 files, `numstat.txt` gives three numbers: `liv->ds` (diff from Qwen HEAD to DS HEAD), `anc->ds`, `anc->liv`.

**Superset test (line-level, a proxy only):** "DS is a superset" means the Qwen side has no lines that DS lacks (liv->ds "-" count = 0). This holds for 23 of 199 files. For 176 files, Qwen has lines DS lacks. None are byte-identical. A line diff cannot tell whether a removed line was a feature or a refactor; that needs reading per file.

Largest differences (liv->ds in numstat.txt, `+added -removed`):

| file | liv->ds | anc->ds | anc->liv | note |
|---|---|---|---|---|
| src/core/verify.cpp | +2860 -10169 | +949 -76 | +10572 -2390 | Qwen side changed far more since ancestor |
| src/program/generate.cpp | +3141 -6964 | +2947 -225 | +6851 -306 | Qwen engine main |
| src/prefill/prefill.cpp | +2667 -3666 | +2348 -50 | +3679 -382 | |
| src/core/expert_source.cpp | +1333 -5043 | +1177 -38 | +5021 -172 | |
| src/kernels/cuda/native_router.cu | +48 -4419 | (not in DS) | +4419 -48 | DS lacks the file; Qwen-only |
| src/core/mtp.cpp | +113 -923 | +82 -26 | +898 -32 | |
| serve/server.py | +2994 -1243 | +3894 -350 | +1917 -124 | serve side, not in src/dsv41 |
| CMakeLists.txt | +786 -291 | +792 -21 | +283 -7 | both trees edited the top CMake |
| include/strata/core/expert_source.hpp | +212 -681 | +204 -4 | +677 -8 | |
| include/strata/core/verify.hpp | +101 -659 | +99 -5 | +654 -2 | |
| include/strata/kernels/native_router.hpp | +4 -476 | (not in DS) | +476 -4 | |
| src/kernels/cuda/iq_kernels.cu | +2908 -393 | +2890 -278 | +133 -36 | both trees rewrote this file |
| src/kernels/cuda/fused_gr.cu | +3186 -68 | +213 -19 | +68 -2992 | |
| src/prefill/kernels.cu | +645 -1289 | +286 -13 | +1281 -364 | |

Shared paths the DS port actually depends on (from §2a):
- `src/core/vmm.cpp`: liv->ds +149 -2 (DS a superset; DS's is the one with the extra code).
- `include/strata/program/batch_read.hpp`: liv->ds +11 -15 (not a superset). DS adds 23 lines since ancestor; Qwen adds 28 and removes 1.
- `src/prefill/wmma_gemm.h`: liv->ds +8 -0 (DS superset).
- `include/strata/kernels/cpu/native_expert.hpp`: liv->ds +22 -9 (not a superset).
- `include/strata/kernels/cpu/expert_layout.hpp`: liv->ds +4 -22 (not a superset; Qwen's side removed 22 lines).
- `include/strata/kernels/cpu/iq_avx2.hpp`: liv->ds +11 -0 (DS superset). `iq_avx512.hpp`: +15 -0 (DS superset).
- `include/strata/kernels/f16_bits.hpp`: identical.

---

## (5) Things in src/dsv41 that duplicate a facility in Qwen's src/ (file:line both sides)

Strong duplicates, same names and/or the DS header says it was ported or copied:

1. **Paired test**: ds4_paired_test.hpp:19 `struct PairStats`, :34 `struct Rule`, :41 `enum class Verdict`, :42 `enum class Reason`, :66 `wilson90` ↔ include/strata/core/paired_test.hpp:16 `PairStats`, :31 `Rule`, :38 `Verdict`, :39 `Reason`, :54 `wilson90`.
2. **Stand-in pooled estimates**: ds4_standin_pool.hpp:22 `struct Sums`, :41 `struct Est`, :49 `estimate` ↔ include/strata/core/standin_pool.hpp:33 `Sums`, :55 `Est`.
3. **Subfit fit math**: ds4_subfit.hpp:119 `uniform_open` (and splitmix/ridge_solve at :135) ↔ src/core/subfit_learn.cpp:22 `splitmix`, :29 `uniform_open`, :173 `ridge_solve` (decl. include/strata/core/subfit_learn.hpp:79). The DS file is named after the same feature set (subfit_learn, subfit_rule, subfit_samples, subfit_shadow exist in Qwen as include/strata/core/*.hpp).
4. **Penalties**: ds4_penalty.hpp:5 says in its own header it mirrors Qwen's `include/strata/kernels/sampler.hpp` and `src/kernels/cuda/sampler.cu`. The Qwen side has `penalty_window_from` (include/strata/kernels/sampler.hpp:100) and `apply_penalties` (src/kernels/cuda/sampler.cu:92). The DS side has `apply` (ds4_penalty.hpp:72), `window_row` (:82).
5. **LA learner**: ds4_lalearn.cu line 1 says "Ported from Strata's native_router.cu". Qwen side: src/kernels/cuda/native_router.cu:3365 `struct LaLearn`, :2957 `LaFwdArgs`, :3038 `LaBatch`.
6. **Decode timeline (Monitor)**: ds4_timeline.hpp:67 `layer(...)`, :85 `read(...)`, :104 `tick(...)` (the file says "ported from Strata-HotRod"). Qwen side: include/strata/core/expert_source.hpp:879-884 `timeline_on()`, `timeline_tick()` (STRATA_TIMELINE_FILE / STRATA_TIMELINE_CTL).
7. **Direct / unbuffered file reads**: ds4_os.hpp:85 `open_direct`, :122 `pread_direct`, :180 `open_unbuffered` ↔ src/core/expert_source.cpp:2239 `FileExpertSource::open_direct` (declared include/strata/core/expert_source.hpp:1396), and include/strata/platform/direct_file.hpp:24 `class DirectFile`, :18 `struct Completion`.
8. **Subfit / i-quant CPU**: ds4_iq_cpu.cpp ↔ src/kernels/cpu/iq_avx2.cpp, iq_avx512.cpp, and include/strata/kernels/cpu/iq_avx2.hpp (both trees have these; the DS blobs differ, see §4). Hypothesis: same i-quant dot products, different copies.

Functional overlaps (same job, different code; hypothesis until read):

9. **Expert RAM cache**: ds4_store.hpp:38 `class ExpertStore` (LRU/LFU `Policy` at :48) ↔ include/strata/core/expert_cache.hpp:113 `class ExpertCache`, and include/strata/core/expert_source.hpp:171 `ExpertSource` / :909 `FileExpertSource`. Qwen's ExpertCache comment at expert_cache.hpp:193 says it "never evicts". The DS store does evict. The two designs disagree, which is the point of a port decision.
10. **GGUF readers**: ds4_gguf.cuh / ds4_gguf_cpu.hpp (namespace `strata::ds4::gguf`) ↔ include/strata/artifact/gguf_reader.hpp:352 `class GgufFile`, :522 `class GgufModel`; src/artifact/gguf_reader.cpp.
11. **Thread pool**: ds4_pool.hpp:41 `class Pool` (+ `cpu_relax` :33) ↔ include/strata/kernels/cpu/pool.hpp (`ExpertJob` :47, `CpuTopology` :74) and src/kernels/cpu/pool.cpp. No Qwen `cpu_relax` was found by grep.
12. **WMMA**: ds4_wmma.cuh (gfx11/12 fragments) ↔ src/prefill/wmma_gemm.cu and src/prefill/wmma_gemm.h, which ds4_model.cu:49 uses.
13. **Batch**: ds4_batch.hpp (`--batch` parsing, own_profile) ↔ include/strata/program/batch_groups.hpp and include/strata/program/batch_read.hpp (the latter is already shared; ds4_main.cpp:36). Only the names were checked.
14. **Engram / PLE row reader**: ds4_engram_io.hpp:40 `EgRowCache`, :130 `EgReader` ↔ include/strata/ngram/ple_reader.hpp. Only the category was checked.
15. **Stand-in tuner**: ds4_standin_tune.hpp ↔ include/strata/core/tune_steps.hpp:17 (`enum Kind`), include/strata/core/online_tuner.hpp:73 (`class OnlineTuner`). Only the category was checked.
16. **Low-rank experts**: ds4_lowrank.hpp (Q4, SVD-like fit, Jacobi) ↔ Qwen's LRC2 low-rank path (include/strata/core/expert_source.hpp:784-790, `lowrank_set_shape`, `lowrank_apply`). tests/tools/subfit_fit_math_test.cpp:2 covers a Jacobi eigen-decomposition, but the implementation was not found by grep. Hypothesis: Qwen has one somewhere.

Not duplicates (checked): kv-grow ledger (ds4_kvslots.hpp:24 `Ledger`): no granule ledger in Qwen's include/ or src/ (grep for "granule" finds only comments). `ds4_model.hpp:128 class Model` shares only the name with Qwen's `struct Model` (src/qwen35/q36_engine.cu:860). Names only.

---

## Things I am unsure of (not verified)

- **Build of the DS target has not been checked.** Everything here is grep and diff. I did not compile.
- **Missing from the Qwen tree**: `include/strata/kernels/cpu/tq_cpu.hpp`, `src/kernels/cpu/tq_cpu.cpp`, `third_party/ggml/ggml-common-tq.h`, `tools/trellis/*`, `include/strata/dsv41/*`, `include/strata/core/*` none; `src/dsv41/*` and `tests/dsv41/*` all absent. The DS build needs the first four and the dsv41 headers. These are the port's hard blockers unless they are ported.
- **Metal guard**: `ds4_metal_host.h` is included only under `STRATA_METAL` (ds4_gguf.cu:6-8 etc.). I did not confirm that a CUDA build never reaches it.
- **Superset test is a line diff only** (§4), not a semantic check. "Superset" in §4 means Qwen has no lines DS lacks, which is not the same as behaviour.
- **Duplicates 9-16 are by name or by category**; only 1-8 were confirmed by reading the matching names at file:line. The header-level claims are DS's own comments, not verified.
- **ds4_iq_hip*.inc and ds4_mx_kern.inc**: I did not trace which `#if` branch includes them. Their dependencies beyond ds4_wmma.cuh are unverified.
- **ds4_model.cu** (18,802 lines, 1.1 MB) and ds4_main.cpp were scanned by include and grep only. Their internal calls into Qwen's `strata::core` were not traced.
- **`ggml.h`, `ggml-cpu.h`** are not in either tree. They come from pinned upstream fetched by CMake; I did not check what version DS pins.
- The CMake `_strata_gpu_blas_target` and `_strata_gpu_runtime_target` definitions (CMakeLists.txt:182, 261, 265) were read in part; the BLAS target was not fully traced.
