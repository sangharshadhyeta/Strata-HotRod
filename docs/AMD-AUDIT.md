# AMD (HIP) static audit against the CUDA paths

Branch `amd-gap`, based on main `3fa0dce5f`. This is a reading audit: nothing here was compiled. ROCm is not
installed on the machine it was done on (no `hipcc`), so every "OK" below means "the code reads as guarded or
defined", not "it builds". A person with a ROCm box should compile the list in the last section first.

Two HIP targets exist, and they reach the shared `.cu` sources through different shims:

- **RDNA** (`STRATA_ENABLE_HIP=ON`, wave32, gfx1100 / gfx1201 validated): `include/strata/hip_compat/`
  (`cuda_runtime.h`, `intrinsics.hpp`, `cublas_v2.h`, `math_constants.h`). Defines `STRATA_USE_HIP`.
  Force-included with `-include` (`cmake/hip_backend.cmake:113-121`).
- **gfx906 / MI50** (`STRATA_HIP_GFX906=ON`, wave64): `include/strata/platform/hip_compat/` (`strata_hip.h`
  and the `cublas_v2.h` that goes with it). Defines `STRATA_HIP_GFX906` and not `STRATA_USE_HIP`, so every
  `#if defined(STRATA_USE_HIP)` branch is the CUDA branch on this target, by design (`CMakeLists.txt:61-63`).
  Reaches the sources through the include path only (`CMakeLists.txt:137-153`), not `-include`.

On both targets `CUDART_VERSION` is undefined, so every `#if CUDART_VERSION >= N` in the tree is false there.

## Summary

Counts over the 44 rows below (a row is one feature, kernel or API group):

| status | rows | meaning |
|---|---|---|
| OK | 30 | guarded, or defined in the shim of the target that compiles it |
| MISSING | 2 | row 21 (three cuBLAS names, legacy hipBLAS 0.x branch only) and row 43 (sycl-only declarations with no caller) |
| RISK | 7 | compiles, but the behaviour or the gate is a trap for the next change |
| VERIFY | 3 | rows 33, 41, 42: needs a ROCm compile or a ROCm header to confirm |
| N/A | 2 | rows 11, 22: CUDA-only files or tests that no HIP target builds |

**Changes made: none.** Every candidate fix I found needs a ROCm header or a compile to certify (the rocBLAS
signatures, `__ldcs`, `make_half2`), so each is a recommendation below rather than an edit.

## Table

Columns: feature / kernel or function / CUDA location / HIP counterpart / risk. "Status" is in the risk column.

| # | feature | kernel or function | CUDA file:line | HIP counterpart | status and risk |
|---|---|---|---|---|---|
| 1 | strata_kernels source list (49 `.cu`) | all `src/kernels/cuda/*.cu` | `CMakeLists.txt:419-470` | same list; `.cu` marked HIP by `cmake/hip_backend.cmake:124` (RDNA) and `CMakeLists.txt:2152-2175` (gfx906) | OK. Only `qsa_scores_gfx1100_test.cu` is outside it, in the gfx1100-only block at `CMakeLists.txt:473-479` (intended) |
| 2 | strata_engine / strata_prefill / strata_core sources | `src/core/*.cpp`, `src/prefill/*.cu` | `CMakeLists.txt:377-380, 617-620, 767-771` | same; `wmma_gemm.cu` added for RDNA only (`768-771`) | OK |
| 3 | every `src/*.cu` appears in a target | — | `CMakeLists.txt` | — | OK. Outside the engine only `tools/*.cu` and `bench/results` are unlisted, and no HIP target builds them |
| 4 | MMQ (ggml-cuda) source lists | `moe_mmq.cu, moe_fused*.cu, ggml_cuda_host.cu` | `CMakeLists.txt:1713-1717` (CUDA and gfx906), `1900-1901` (RDNA `STRATA_PREFILL_MMQ`) | RDNA list has `moe_f16_kq.cu` too, gfx906 adds it at `1716-1717` | OK. RDNA is consistent with gfx906 for the shared TUs |
| 5 | NVFP4 MMQ TUs | `mmq_nvfp4_w4a8.cu`, `mmq_nvfp4_w4a4.cu` | `CMakeLists.txt:1714` (strata_mmq), `1743` (strata_mmq_w4a4) | not in RDNA list. `moe_mmq.cu:339-342` returns false on `GGML_USE_HIP`; the calls at `345, 373` and `464-465` sit in the `#else`/`!GGML_USE_HIP` branches (`369`, `462`) | RISK. gfx906 builds both TUs as HIP (its `_strata_cu` glob, `CMakeLists.txt:2154`) against ggml's NVFP4 MMQ under `GGML_USE_HIP`. Dead on HIP but compiled; unverified |
| 6 | CUDA toolkit calls in the HIP configure path | `find_package(CUDAToolkit)`, `enable_language(CUDA)` | `CMakeLists.txt:165-168` (only `elseif(STRATA_ENABLE_CUDA)`) | gfx906 forces `STRATA_ENABLE_CUDA=ON` (`CMakeLists.txt:69`) but takes the `if(STRATA_HIP_GFX906)` branch first (`137`) | OK. `CUDA::cuda_driver` uses are `TARGET`-guarded (`1801, 1831`) |
| 7 | runtime API names, shared set | the `cuda*` / `cublas*` names used in HIP-compiled code | — | RDNA `hip_compat/cuda_runtime.h`, gfx906 `platform/hip_compat/strata_hip.h` | OK for every name used by a HIP-compiled TU. Names missing from one header are all in rows 9-12 and 21 |
| 8 | mapped host memory coherence | `cudaHostAlloc(..., cudaHostAllocMapped)` (doorbells, CPU-expert results) | — | RDNA: `hip_compat/cuda_runtime.h:68` maps to plain `hipHostMalloc`, no Coherent flag. gfx906: `platform/strata_hip.h:129-136` forces `hipHostMallocCoherent` | RISK (highest). The two HIP targets differ for spin-wait memory. The gfx906 comment says coarse-grained memory can stall the spin. RDNA is validated on hardware, so the default may already be coherent; check `hipHostMalloc`'s default flags on ROCm |
| 9 | `cudaInitDevice` | scheduling policy at attach | `src/core/remote_experts.cpp:86` (guard `:84`, `!STRATA_USE_HIP`), `:353` (HIP branch) | missing in RDNA header, present in gfx906 | OK. RDNA takes the explicit branch at `:353` |
| 10 | `cudaDevAttrMaxSharedMemoryPerBlockOptin` | opt-in LDS limit | `fused_gr.cu:1060, 2264`, `qsa.cu:676`, `prefill/kernels.cu:1063` | RDNA `cuda_runtime.h:18` maps to `MaxSharedMemoryPerBlock`; gfx906 maps to `SharedMemPerBlockOptin` with fallback (`strata_hip.h`, `strata_device_get_attribute`) | RISK (low). Different attribute on each target; both read 64 KB on gfx11 and gfx906 |
| 11 | `cudaDevAttr{MemoryClockRate,GlobalMemoryBusWidth}`, `cudaSharedmemCarveoutMaxShared` | bandwidth probes, carveout | `src/kernels/expdec_bench.cpp:228-229`, `nvfp4_decode_bench.cpp:148-149`, `prefill/gdn_rec_parity.cu:1132` | missing from RDNA header; present in gfx906 | N/A. CUDA-only targets (`CMakeLists.txt:1964-1969`, `1036-1073`) |
| 12 | graph edge queries (PDL) | `cudaGraphGetEdges`, `cudaStreamGetCaptureInfo`, `cudaGraphEdgeData`, `cudaStreamCaptureStatusActive` | `src/core/verify.cpp:4438-4447`, `src/kernels/cuda/verify_kernels.cu:1713-1764` | missing in RDNA; gfx906 has `cudaStreamCaptureStatusActive` only | OK. `verify.cpp:4438/4440/4447` need `CUDART_VERSION` (0 on HIP); `verify_kernels.cu:1713` is `!__HIPCC__` |
| 13 | batched DMA | `cudaMemcpyBatchAsync`, `cudaMemcpyAttributes`, `cudaMemcpySrcAccessOrderStream` | `include/strata/core/dma_batch.hpp:108-138` | none in either header | OK. Guarded `!STRATA_USE_HIP && !STRATA_HIP_GFX906 && CUDART>=13000` |
| 14 | launch with attributes (PDL) | `cudaLaunchKernelEx`, `cudaLaunchAttribute`, `cudaLaunchConfig_t` | `include/strata/kernels/pdl.hpp:79-94`, `sampler.cu:1204-1217`, `qsa_select.cu:1946-2027` | none | OK. `pdl.hpp` is `!__HIPCC__`; `sampler.cu` HIP branch at `1204`; `qsa_select.cu:1966` HIP branch |
| 15 | cluster occupancy | `cudaOccupancyMaxActiveClusters` | `qsa_select.cu:2006`, `sampler.cu:1235` | none | OK. Both are in the CUDA `#else` branches (`qsa_select.cu:1969`, `sampler.cu:1207`) |
| 16 | symbol address | `cudaGetSymbolAddress` | `src/kernels/cuda/qsa_select.cu:2268` | none | OK. Inside `!__HIPCC__` block from `2030` |
| 17 | driver entry points | `cudaGetDriverEntryPoint[ByVersion]`, `cudaEnableDefault`, `cuda.h` | `src/core/expert_cache.cpp:14-15, 316-339`, `src/core/vmm.cpp:3-31` | none | OK. `STRATA_EC_NO_VMM` set on HIP (`expert_cache.cpp:7-8`); `vmm.cpp:3` excludes both HIP targets |
| 18 | event flags | `cudaEventRecordWithFlags`, `cudaEventRecordExternal` | `src/core/verify.cpp:1050-1059` | none | OK. Inside `#if defined(cudaEventRecordExternal)` |
| 19 | function name | `cudaFuncGetName` | `src/core/verify.cpp:4423` | gfx906 has a stub; RDNA none | OK. `CUDART>=12030` gate |
| 20 | cuBLAS algorithm enum | `cublasGemmAlgo_t`, `CUBLAS_GEMM_ALGO2`, `CUBLAS_STATUS_INTERNAL_ERROR` | `src/prefill/gemm.cu:1107-1124` | missing in both cuBLAS headers | OK. Inside `!__HIPCC__` (`gemm.cu:1107`) |
| 21 | cuBLAS names, **legacy hipBLAS 0.x branch** | `cublasSgemm`, `cublasSgemmStridedBatched`, `cublasGemmStridedBatchedEx` | used at `src/prefill/gemm.cu:1003, 1095`, `src/qwen35/q36_engine.cu:1555, 1958, 1972` | `hip_compat/cublas_v2.h:5-41` (the `hipblasVersionMajor == 0` branch) lacks all three; the `#else` branch (`42-62`) has them (`55-57`) | MISSING on the legacy branch only. Not changed: the rocBLAS names need ROCm headers to certify (see recommendations) |
| 22 | rarely used CUDA names | `cudaSetDeviceFlags`, `cudaStreamCaptureModeGlobal/Relaxed`, `cudaDeviceScheduleYield/BlockingSync`, `cudaHostRegisterDefault`, `cudaHostAllocWriteCombined`, `cudaGetErrorName`, `cudaErrorInvalidDevice` | `tests/core/host_graph_launch_test.cu:30`, other tests | RDNA header lacks some; gfx906 has them | N/A. Tests and tools only, behind `STRATA_ENABLE_CUDA` |
| 23 | warp shuffles with explicit width (logical 32 lanes on gfx906) | `__shfl_{,up,down,xor}_sync` (over 300 call sites) | e.g. `gr.cu:70`, `qsa_prompt_attn.cu:375-1725`, `sampler.cu:165-268` | RDNA `intrinsics.hpp:116-137` (wave32 native, default width 32); gfx906 `strata_hip.h:208-216` (width 32 segments of the wavefront) | OK. Mask argument ignored on gfx906; on RDNA it must be `0xffffffff` (row 24) |
| 24 | full-mask requirement | `require_full_wave_mask` | `include/strata/hip_compat/intrinsics.hpp:100-101` | — | RISK (low). A partial mask on RDNA hits `__builtin_trap`. The only mask variable found (`s2_expert_grouped.cu:438`) is the constant `0xffffffff` |
| 25 | ballot | `__ballot_sync` | `src/kernels/cuda/*` (5 sites) | RDNA `intrinsics.hpp:139-142`; gfx906 `strata_hip.h:221-224` returns the caller's 32-lane half | OK. Two different semantics, both correct for a 32-lane logical warp |
| 26 | `__activemask` | — | none in use | gfx906 `strata_hip.h:225`; RDNA none | OK (unused) |
| 27 | `__syncwarp` | — | `__syncwarp()` (68 sites, no arguments) | RDNA `intrinsics.hpp:106-110, 156-158` (HIP < 7 only); gfx906 `strata_hip.h:227-232` | OK |
| 28 | wave64 raw shuffle, width 64 | `__shfl_xor(x, o, 64)` | `src/kernels/cuda/router_top10.cu:216, 248-249`; `native_mmvq.cu:1889`; `iq_kernels.cu:3642` | same `.cu`, gfx906 only (`router_top10.cu:190`, `native_mmvq.cu:1852`, `iq_kernels.cu:3641` with `STRATA_EXP_LAYOUTS` = 1 only on gfx906 or CUDA, `:3614-3617`) | RISK. Correct today. Widening any of these gates to RDNA would sum over 64 lanes on a 32-lane wave |
| 29 | wave32 DPP / permlane | `__builtin_amdgcn_permlanex16`, `mov_dpp row_xmask`, `update_dpp` | `src/kernels/cuda/qsa_decode_attn.cu:465-477` (`STRATA_ATTN_PRE75_BUILT`), `kernels.cu:1550`, `s26_tsum.cuh:14-22` | RDNA only (`qsa_decode_attn.cu:465`: off on gfx906; `s26_tsum.cuh:14`: `__HIP_PLATFORM_AMD__ && !GFX906`) | RISK. On gfx906 the `STRATA_ATTN_PRE75_BUILT` sections (`qsa_decode_attn.cu:847, 947, 1077, 1140`) drop out. Whether the gfx906 host dispatch has the same gate was not checked |
| 30 | AMD lane permute | `__builtin_amdgcn_perm` (v_perm_b32) | `iq_kernels.cu:53-58`, `native_mmvq.cu:464-469`, `moe_fused_iq.cu:260-261` | exists on gfx906 and RDNA | OK. `qsa_select.cu:349` is inside the gfx12 block (`289`, `348`) |
| 31 | barrier clock | `__builtin_amdgcn_s_memrealtime` | `src/kernels/cuda/fused_gr.cu:2670, 2673` | in the `#else` of `__GFX11__ || __GFX12__` (`fused_gr.cu:2651`); gfx906 keeps it | OK. Believed present on gfx906 (verify with the build) |
| 32 | device atomics for the HC barrier | `__hip_atomic_load/store/fetch_add` | `fused_gr.cu:2656-2681`, `native_router.cu:119` | HIP-only, inside `__HIPCC__` (`fused_gr.cu:2628`, `native_router.cu:118`) | OK |
| 33 | streaming load | `__ldcs(p)` | `src/kernels/cuda/native_mmvq.cu:1980` (macro `STRATA_Q8P_LOAD`) | inside `#if defined(__HIPCC__)` (`native_mmvq.cu:1977`); HIP counterpart not known | VERIFY. Not found in either compat header. If ROCm lacks `__ldcs`, the RDNA and gfx906 builds fail here |
| 34 | L2-coherent float load | `__ldcg(p)` | `native_router.cu:121` | `native_router.cu:118-119` uses `__hip_atomic_load` on HIP | OK |
| 35 | match-any | `__match_any_sync` | `src/kernels/cuda/qsa_select.cu:1453` | `!__HIPCC__` block from `1325`; HIP uses the WMMA and SIMT scorers | OK. CUDA-only |
| 36 | raw shuffle without `_sync` | `__shfl(row, ...)` | `src/kernels/cuda/qsa_prompt_attn.cu:2004` | inside `__HIPCC__` block `1846`, WMMA path gated by `STRATA_PA_WMMA` (`1920`, gfx11/12) | OK. HIP-only, wave32 |
| 37 | raw shuffle without `_sync` | `__shfl_up(g, o, GW_CK)` | `src/prefill/kernels.cu:1616, 1742` | inside `#if defined(__HIPCC__)` from `1097` | OK |
| 38 | PTX inline asm, cp.async / mma.sync / ldmatrix | `qsa_prompt_attn.cu:518-524, 1088-1106`, `qsa_select.cu:184-194`, `native_qsa_score.cu:38-52`, `prefill/kernels.cu:598-624, 860-863, 2280-2347` | same | HIP takes `__trap` or the non-asm branch | OK. Checked every site: `qsa_prompt_attn.cu:518` takes `__trap` when `STRATA_PA_SM80` is 0 (HIP); `kernels.cu:586-1096` is `!__HIPCC__`; `kernels.cu:2268` is `!__HIPCC__` |
| 39 | AMD-only asm | `v_fma_mixlo_f16`, `"+v"` constraints | `src/prefill/kernels.cu:1335, 1462, 1499` | inside `__HIPCC__` (`1097`-`1838`) | OK |
| 40 | `__dp4a` on each target | `strata_dp4a` / RDNA `dp4a` | `include/strata/kernels/dp4a.hpp:24` | gfx906: `__builtin_amdgcn_sdot4` (`strata_hip.h`); RDNA: `intrinsics.hpp` `dp4a` (per-arch `#if`) | OK. gfx1012 `asm` path is RDNA1 only |
| 41 | HIP-only math and helper names | `__fdiv_rn`, `__dsqrt_rn`, `__umul24`, `__ldg`, `__halves2half2`, `__floats2half2_rn`, `__low2float`, `__half22float2`, `__syncthreads_or` | many, e.g. `elementwise.cu:340`, `verify_kernels.cu:934` | assumed in `hip/hip_runtime.h` and `hip_fp16.h` | VERIFY. Not checked against a ROCm header. Compile will show it |
| 42 | `make_half2` in a shared header | `make_half2(...)` | `include/strata/kernels/q8_1_finite.hpp:30` (no HIP guard; header used by both targets) | not defined in either compat header | VERIFY. If `hip_fp16.h` lacks it, both HIP targets fail here |
| 43 | declared kernel entry points with no CUDA/HIP definition | `doorbell_plain_payload`, `native_q6_k_{is_planar,planar_adopt,planar_enabled,planar_gather}`, `native_router_top10_multi_ne`, `capture_segments`, `gu_max_mean` | `include/strata/kernels/elementwise.hpp:129`, `native_mmvq.hpp:163-166`, `native_router.hpp:55`, `include/strata/core/verify.hpp:721`, `include/strata/prefill/xmx_moe.hpp:14` | defined only in `sycl/` | MISSING (no caller in `src/`). No link error today. Drift trap: the sycl copies are the only definitions |
| 44 | gfx906 HC persistent barrier | `grid_sync` / HC persist | `src/kernels/cuda/fused_gr.cu:2915-2918` | refused on gfx906 by `warpSize != 32` | RISK (feature off, by design). The MI50 cannot use `STRATA_HC_PERSIST=1` until the kernel has a wave64 variant |

The table stops at row 44. The sycl-side duplicate headers (`sycl/include/strata/kernels/{bf16_bits,dp4a,
f16_bits,mrope,q8_1_finite,rope,rope_scaling}.hpp`) were not diffed against `include/strata/kernels/`. HIP builds use
only the `include/` copies, so this is a drift question for SYCL, not a HIP build risk.

## Recommendations (not changed)

1. **Legacy hipBLAS 0.x branch** (`include/strata/hip_compat/cublas_v2.h:5-41`). Add `cublasSgemm` and
   `cublasSgemmStridedBatched` mapped to the rocBLAS names `rocblas_sgemm` and `rocblas_sgemm_strided_batched`. Their
   argument lists match cuBLAS's. `cublasGemmStridedBatchedEx` needs a wrapper, because rocBLAS's `_ex` takes extra
   output arguments and `solution_index`/`flags`. Not done: the rocBLAS signatures need the ROCm headers to certify.
2. **Mapped host memory on RDNA** (row 8). Check what `hipHostMalloc` with `hipHostMallocMapped` defaults to on
   ROCm. If it is not coherent, port the gfx906 `strata_host_alloc` wrapper (`platform/hip_compat/strata_hip.h:129-136`)
   into `hip_compat/cuda_runtime.h:68`. That changes validated RDNA behaviour, so it needs a run on a card, not just a
   compile.
3. **NVFP4 MMQ on gfx906** (row 5). Either confirm the two TUs compile as HIP against ggml's NVFP4 MMQ, or wrap
   `mmq_nvfp4_w4a8.cu` and `mmq_nvfp4_w4a4.cu` (and the `strata_mmq_w4a4` library) in `if(NOT STRATA_HIP_GFX906)`.
   Before wrapping, grep for every symbol they define (`run_nvfp4_w4a8`, `run_nvfp4_w4a4`, `w4a4_available`,
   `quantize_nvfp4_w4a4`). The guards in `moe_mmq.cu` say none of them is called on HIP, but that was not
   checked against the link.
4. **`__ldcs`** (row 33). Check that ROCm's `hip_runtime` defines it. If not, use `__builtin_nontemporal_load` on
   HIP, behind `__HIPCC__`.
5. **`make_half2`** (row 42). Check `hip/hip_fp16.h`. If it is missing, add a one-line `__HIPCC__` helper in
   `q8_1_finite.hpp`.
6. **gfx906 decode DPP sections** (row 29). Confirm that the gfx906 host dispatch for the
   `STRATA_ATTN_PRE75_BUILT` sections (`qsa_decode_attn.cu:847, 947, 1077, 1140`) uses the same gate, so no host call
   site reaches a kernel that is not compiled.
7. **Gates on the wave64 raw shuffles** (row 28). Turn `STRATA_HIP_GFX906` into one shared macro so a later
   change to `STRATA_USE_HIP` cannot widen them to RDNA by accident.
8. **`STRATA_USE_HIP` as the RDNA-only flag.** About 60 sites test it alone. They are correct today because gfx906
   takes the CUDA branch by design, but a new RDNA-only fix written as `#if defined(STRATA_USE_HIP)` will also exclude
   gfx906 from its non-CUDA branch. Prefer `defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)` in new code.
9. **Sycl-only declarations in shared headers** (row 43). Move them under `#if defined(STRATA_GPU_SYCL)` so the
   headers say which backend defines them.
10. **`CUDART_VERSION` is undefined on HIP** (row 12 and the `verify.cpp` gates). Every CUDA-version-gated path is
    off on AMD. If PDL edge capture is wanted on AMD, it needs its own gate; otherwise document it as CUDA-only.

## What a person with a ROCm box should compile first

1. **gfx1100, `STRATA_ENABLE_HIP=ON`** (`hipblas` 1.x). First targets, in order: `strata_prefill` (it takes
   `gemm.cu`, `wmma_gemm.cu`, `prefill.cpp`), then `strata_qwen35` (`q36_engine.cu`), then `strata_kernels`
   (`native_mmvq.cu` for `__ldcs`, `qsa_select.cu`, `qsa_prompt_attn.cu`).
2. **gfx906, `STRATA_HIP_GFX906=ON`**. First targets: `strata_mmq` (NVFP4 TUs, row 5), `strata_kernels`
   (`qsa_decode_attn.cu` with the PRE75 gate off, row 29), and `ggml_cuda_host.cu` (its HIP branch).
3. **A hipBLAS 0.x box, if one exists** (row 21). Compile `cublas_v2.h`'s legacy branch and `gemm.cu`.
4. Then run the HIP ctest targets: `hip_prefill_gemm`, `hip_intrinsics`, `hip_native_qsa_score`, `hip_handoff`,
   `hip_gdn_chunked`, `hip_prefill_wmma_gemm_parity` (exit 77 without matrix cores).

## Top 5 risks

1. **Spin-wait host memory differs between the two HIP targets** (row 8). A wrong guess here shows up as a stall,
   not a build error.
2. **gfx906 builds CUDA-only NVFP4 MMQ sources as HIP** (row 5), against ggml code that is only partly HIP-tested.
3. **Wave64 correctness depends on gates, not on the code** (rows 23-29). The 32-lane shim is right, but the raw
   width-64 shuffles and the DPP sections are only right while their gates stay as they are.
4. **Silent CUDA-version gates on AMD** (row 12, `CUDART_VERSION` undefined). A feature that exists on NVIDIA is
   off on AMD without a log line.
5. **Legacy hipBLAS branch** (row 21) and the two compat header sets drifting apart (row 7). Three names are missing
   in one branch, and nothing compiles that branch in CI.
