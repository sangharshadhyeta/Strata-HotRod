# UD-Q4_K_XL crashes on AMD: static root-cause hunt (30 Nov 2026)

Status: static reading only. Nothing was built or run, no AMD GPU was available, no log from the reporter exists.
Tree: branch `q4kxl-amd` on main 3fa0dce5f (CMake project version 0.1.45, upstream sync of mid-October plus our merges).
No code was changed: no buffer in this tree was provably smaller than what an odd layer writes (see "What was not found").

Confidence words: **certain** = proven from the code, **likely** = strong evidence, **guess** = a hazard seen in the code
or a pattern in reports, no proof it is the trigger.

## 1. What the reports say (upstream Niko1221/Strata)

| Issue | GPU / OS | Pack | Engine | What | Relevance |
| --- | --- | --- | --- | --- | --- |
| #7298 | RX 7900 XT gfx1100, Windows 11 | UD-Q6_K_XL (layer 2 gate/up Q8_0, rest Q6_K) | 0.1.66 / .67 / .69 die; 0.1.63 works | 0xC0000005 (0xC0000374 on .67) in `VCRUNTIME140.dll + 0x1058B` (a memcpy/memset) called from `strata.exe + 0x197CFE`, right after the 6-token window capture, or after `window warm-up` with `--spec 2`; no engine error line | 6 packs of one model: only the pack with one Q8_0 gate/up layer crashes; uniform Q6_K, IQ2_S/IQ3_XXS/IQ4_XS (even mixed among i-quants) and Q8_0 *down* are fine |
| #7206 | RX 7900 XTX gfx1100, Windows 11 | **UD-Q4_K_XL** | 0.1.66 / .69 die (window capture or first 13-token prefill); 0.1.59 clean | same 0xC0000005 at the same places | the Q4_K_XL report; maintainer's answer: since 0.1.65, Windows + AMD + single GPU + `--expert-profile` turns "pin by need" on by itself, mapped host buffers became coherent, and 30 RDNA3 speed defaults came on; `STRATA_PIN_BY_NEED=0` fixed two of three earlier reports. Not reproduced by upstream. A CUDA sm_86 reporter (IQ3_S, no AMD) hit the same 0xC0000005 after the 1-token window, intermittently |
| #5152 | 4x R9700 gfx1201, Linux | IQ3_S **and** UD-Q4_K_XL crash alike | 0.1.48 / 0.1.56 | SIGSEGV null+0x18 in libamdhip64 at the first request, only on a 4-card layer split; 2 cards fine | multi-GPU HIP, not pack related |
| #5358 | RX 6800 XT gfx1030, Linux | IQ3_S | 0.1.56/.57 | GPU page fault on a host address in `native_mmvq_multi_kernel`; mechanism = mapped host tiers reclaimed by the kernel | not pack related |
| #5559 | R9700 gfx1201, Linux | IQ3_S | 0.1.58 (0.1.57 clean) | GPF in libhsa-runtime64 under 35K-92K prompts, mmap'd PLE pages | not pack related |
| #6121 | RTX 4090 CUDA | UD-Q4_K_XL | 0.1.56 | non-finite logits at 267 tokens, deterministic; Q5_K_XL and IQ4_XS clean | CUDA, K-quant specific, open, no fix |
| #7115 | RTX 5090 sm_120 CUDA | UD-Q4_K_XL | 0.1.67 | prefill fused experts (native) illegal access, `STRATA_PF_FUSED=0` works; maintainer could not reproduce, no kernel found | CUDA only |
| #7407 | PR, AVX-512 CPU | any K-quant | | unchecked `malloc` in `kq_avx512.cpp` | not AMD, not Zen 3 (no AVX-512) |

Who runs Q4_K_XL on AMD without trouble: #6299 2x RX 9060 XT gfx1200 Linux ROCm 10.1 (source build, engine 0.1.62), #5541 R9700 gfx1201 Linux
(0.1.58, UD-Q4_K_XL-v31), #7258 RX 6800 XT gfx1030 **Windows** official rdna2 engine 0.1.69 (complete benchmark run). So the crash is
not "Q4_K_XL on AMD": it is gfx1100 (RDNA3) on Windows, with 0.1.66 and later, in both Q4_K_XL and Q6_K_XL; RDNA2 Windows and RDNA4 Linux work.
No maintainer fix for #7298 or #7206 exists (both open, last maintainer note: "not reproduced, try STRATA_PIN_BY_NEED=0").

## 2. What our tree has and does not have

The upstream regression window 0.1.63 -> 0.1.66 (19-22 Nov upstream: "f-eng-0163" merge, `gfx11_extra.hpp` default tables, pin-by-need
default, "accelerate all Unsloth quants" 3d69a1d3b, "Wire RDNA2-4 HIP Unsloth WMMA/DP4A dispatch" 5ea521afe, KQ-split Split traits 79ac3164a,
the #5849 grid fix b4bc5f6f6) is **not in our tree**: `git merge-base --is-ancestor 79ac3164a HEAD` is false. Equivalents here:

* pin by need: opt-in only, `STRATA_PIN_BY_NEED=1` (`src/program/generate.cpp:6451`); upstream turned it on by default for Windows AMD.
* STRATA_EXPERT_V2K / V2 / EXPDEC / TSUM / QFUSE and the 22 + 8 gfx11 defaults: not defaults for gfx11 here. V2K is default only on gfx12
  (`src/kernels/cuda/iq_kernels.cu:4328-4352`); there is no gfx11 table (`src/core/arch_defaults.cpp`). `STRATA_EXPDEC` is opt-in (`iq_kernels.cu:3313`).
* K-quant Split traits (decode-once multi kernels for Q4_K/Q5_K/Q8_0): not present; `kSplit<8/12/13>` are false (`iq_kernels.cu:704-707`),
  so `gu_split(8)` is false and the 16-row grid is never chosen for them (`iq_kernels.cu:4371`, `gu_rows`).
* Hence "the same crash in our fork" cannot be the upstream 0.1.66 regression. If a user really crashes on HotRod it is a different cause
  (or the report was loosely worded). That user's log, GPU and OS are needed (checklist, section 5).

## 3. Trace: every place that depends on one layer's type, blob size or format

Searched: `lay.fmt`, `expert_layout()`, `blob_bytes`, `max_blob`, `gu_type`, `d_type`, `nat_xq_`, `hit_scratch_`, `staging_`,
`native_expert_*`, `verify.cpp` window setup, `iq_kernels.cu`, `moe_fused_iq.cu`, `moe_mmq.cu`, `expert_source.cpp`, `expert_cache.cpp`, `pool.cpp`.

Per-layer correct (read and checked, no defect):

* Layer table: `src/kernels/cpu/expert_layout.cpp:408-506` keeps `fmt[l]`, `bytes[l]`, `offset[l]` per layer, and `max_blob` = the maximum.
  `ExpertLayout::blob_bytes(l)` is per layer (`include/strata/kernels/cpu/expert_layout.hpp:41`). No `fmt[0]`, `fmt.front()` or `blob_bytes(0)`
  use exists except a self-test (`expert_source.cpp:2420`) and the NVFP4 gate (`generate.cpp:4002`).
* GPU decode: the verify window launches `native_expert_grouped` with `lay.fmt[l]` of the layer being recorded
  (`src/core/verify.cpp:3912-3918`), the layout struct is passed by value into each kernel launch captured in the graph.
  `native_gu_kernel<8>` / `native_down_kernel<8>` are generic (`iq_kernels.cu:1394-1417, 1533-1555`); Q8_0 as *down* is already exercised by
  every Q6_K/Q4_K_XL pack, and as *gate/up* it only differs by `qk 32, ipb 4` (320 calls per 2560-wide row, 10 per lane).
* Activation buffers: `nat_xq_` is q8_1, 36 B per 32 values for **every** type (`verify.cpp:2259`); the GPU kernels all read q8_1. The
  q8_K (292 B per 256) vs q8_0 (34 B per 32) vs q8_1 (36 B per 32) distinction exists only on the CPU side, where it is per layer:
  `native_fmt` takes `vec_dot_type` from ggml per layer (`native_expert.cpp:56-83`), `native_quant_act(lay.fmt[d.layers], ...)`
  (`expert_source.cpp:7360-7368, 7473`), buffers are `kNativeActBytes` 4096 per token (max real need 2920 for Q8_K at 2560) and `kNativeHBytes`
  1024 (max real need 720 for Q5_1 / Q8_1 at 640; Q8_K would need 2.5 blocks and is refused by `native_fmt`, "not whole blocks").
  `native_fmt` itself rejects any layer above those two caps (`native_expert.cpp:79-82`). Pool scratch `hq[MAXT][kNativeHBytes]`
  (`pool.hpp:299`) therefore cannot overflow. The prompt path's CPU share does the same per layer (`prefill.cpp:4572-4591`).
* Scratch: `hit_scratch_` is sized from `native_expert_scratch_bytes(T*K, n_ff)`, which depends only on n_ff (`verify.cpp:2260-2262`,
  `iq_kernels.cu:3605-3608`); not on any type.
* PCIe/staging: `staging_ = kStagingBlobs * max_blob` per window (`verify.cpp:2257`); users stride by the layer's own `blob_bytes(l)`
  (`verify.cpp:3946-4017`, `expert_source.cpp:7200-7202`) so a smaller layer never exceeds a max_blob slot. Per-slot sizes through
  `slot_off` / `slot_off_d_` (`verify.cpp:2570`, `verify_kernels.cu:1441, 1514`).
* Prompt MMQ: `mmq_gt` / `mmq_dt` are `lay.fmt[l]` per layer (`prefill.cpp:4116-4117`); `moe_bufs` uses `q8_bytes(rows, cols)` with
  `block_q8_1_mmq` (144 B per 128 values, the same for every type) (`prefill.cpp:1362-1370`, `moe_mmq.cu:313-315`). Types outside the MMQ
  tab (K-quants, Q5_1) are `supported()` only with `STRATA_MMQ_KQUANTS` and `kq_ok()` (`moe_mmq.cu:240-262`).
* Fused prompt kernels: `native_supported(gu,d)` is per layer and refuses anything it cannot run (`moe_fused_iq.cu:1386-1405`); the
  hard `exit(1)` at `moe_fused_iq.cu:1423` is unreachable after that check.
* Sizes (n_embd 2560, n_ff 640): Q4_K row 1440 B, Q5_K 1760, Q6_K 2100, Q8_0 2720 (gate/up); down Q5_1 480, Q8_0 680. Blob per expert:
  Q4_K_XL common (Q4_K + Q5_1) 3,072,000 B; layer 2 (Q5_K + Q8_0) 3,993,600 B (+30%); layers 4/30/46/47 (Q4_K + Q8_0) 3,584,000 B (+16.7%).
  Q6_K_XL common (Q6_K + Q8_0) 4,428,800 B; layer 2 (Q8_0 + Q8_0) 5,222,400 B (+17.9%). All are multiples of 256, so slot strides stay aligned.
  The odd layer is always the **larger** blob, i.e. the unsafe direction for anything sized from a common layer.

## 4. Ranked hypotheses

### H1. Windows RDNA3 defaults introduced by upstream 0.1.65-0.1.66, not a quant-format bug (upstream only; likely for #7206)
Evidence: #7206 (Q4_K_XL) clean on 0.1.59, dead on 0.1.66/.69 with identical config; the CUDA IQ3_S reporter dies at the same place
(0xC0000005 in `strata.exe` itself after the 1-token window, intermittent, gone after a restart); #7298's IQ packs work on the same machine
and engine, so it cannot be only this for #7298. Mechanism proposed by the maintainer: pin-by-need arena registration + coherent mapped host buffers.
A host memcpy/memset inside the window setup/warm-up (VCRUNTIME) faulting on a page-locked range that was unregistered or never
registered fits "no engine error line". In our tree pin by need is opt-in (`generate.cpp:6451`), the gfx11 default tables do not exist, so
this does not apply unless the user sets `STRATA_PIN_BY_NEED=1`. Failing arithmetic: none (not a size bug). Look: 0xC0000005 at the window
capture or the first request, no stderr line.

### H2. Upstream's new decode kernels for a Q8_0 gate/up layer (upstream only; likely for #7298)
Evidence: the one property that separates #7298's crashing pack is a single layer whose gate/up kernel differs (`native_gu_kernel<8>` among
Q6_K layers). Upstream already had exactly this class of bug: #5849 / b4bc5f6f6 ("Q8_0 gate/up at 2560 columns takes 320 calls and runs 8 full-warp
rows a block, so the 16-row grid computed only the gate rows and never the up rows (UD-Q6_K_XL layer 2)"). That fix is for the opt-in
`STRATA_KQ_SPLIT=1` path; the 0.1.66+ unsloth work (3d69a1d3b, 5ea521afe, a `fused_gu` list that now includes type 8/12/13/14,
`iq_kernels_up.cu` of upstream main, `fused_gu = ... L.gu_type == 8 || ...`) is a second place where a Q8_0 gate/up layer can take a different grid than its
kernel expects. A kernel that leaves `up`/`hq` rows unwritten feeds uninitialised scratch (possibly NaN/Inf) into everything downstream:
the router of the next layers can then emit ids the host indexes with (`h_res_[l * n_expert + e]`, `expert_source.cpp:7110-7150` guards
`e` in range here, upstream's newer partial-VRAM device planning may not) and a host-side write through a corrupt index would show up as exactly
0xC0000374 / 0xC0000005 in a memcpy with no message. Not in our tree: our `kSplit<8>` is false and `gu_rows` cannot differ from `GU_ROWS`
for type 8 (`iq_kernels.cu:704-707, 4371`). Confidence: likely that the cause is in upstream's new Q8_0/K-quant gate/up dispatch; the
exact line is unknown (needs a debug build).

### H3. `ExpertCache::fill_slot*` trusts the caller about the slot's size (our tree, latent; guess)
`expert_cache.cpp:773-777` (`fill_slot`), `794-` (`fill_slot_blocking`) and `830-` (`fill_slot_queued`) clamp `bytes` to `blob_` = the largest
slot (`open_sized` sets `blob_ = max`, `expert_cache.cpp:660-690`), **not to this slot's own capacity** (`slot_capacity()`,
`expert_cache.hpp:126`, exists and is checked only by adaptive swaps at `generate.cpp:11425, 11479, 12663`). Callers that do not check:
the profile fill `generate.cpp:7041-7071`, the decode-time admit `expert_source.cpp:7557-7571`, refill `generate.cpp:15201`, `18775`.
They are consistent only while slot k was sized for exactly the layer of the pair that `admit` hands slot k. That holds for the normal
order (slot i sized from `profile[i]`, `generate.cpp:6836-6851`, filled in the same order) and for the per-layer list (`q` copies per layer in
layer order, `6819-6829`). It breaks if `profile` holds the same (layer, expert) twice, because `admit` then returns the existing slot and every
later pair lands one slot early (`read_expert_profile` does not remove duplicates, `expert_cache.cpp:127-134`). Failing arithmetic when
it breaks: a layer-2 expert of 3,993,600 B (Q4_K_XL) in a slot sized for 3,072,000 B overruns by 921,600 B into the next slot (silent wrong
weights) or past the arena end (GPU page fault); Q6_K_XL: 793,600 B over. This is GPU memory, so it looks like wrong output or a fault, not a host heap
error, and it needs a uniform-size pack to be harmless (all slots equal), which is why only mixed-type packs could show it. No evidence a
reporter's profile has duplicates (the learned profile ranks every pair once); listed as the only size-trust hole found in this tree.

### H4. HIP blocking staging buffer (our tree, host side; guess, low)
`fill_slot_blocking` on HIP memcpys the blob into `blocking_staging_` (`expert_cache.cpp:808-813`). The buffer is allocated at the size of
`blob_` (max slot) after `open_sized` (`expert_cache.cpp:679`; the first `open()` call inside `open_sized` allocates 1 byte, then it is grown). The
size check `n > blocking_staging_bytes_` returns an error rather than overflowing, so the host memcpy cannot exceed it. Listed because
it is the only HIP-only host memcpy of a blob sized from the odd layer; I found no way to make it overflow.

### H5. Prompt-path kernels for K-quants on gfx11 (our tree; guess, low; applies to Q4_K_XL, not to #7298's decode crash)
Q4_K_XL prompts on gfx11 take the FP16 dequant path or, with `STRATA_MMQ_KQ=1`, the MMQ K-quant instances; with `STRATA_PF_FUSED=1`
+ `STRATA_PF_FUSED_KQ=1` the gfx11 fused int8 kernels (`moe_fused_iq.cu:1314-1405`). docs/AMD_HIP.md:454 says Windows and K-quant packs on
gfx11 with `STRATA_PF_FUSED_KQ=1` were never measured. The layer-2 odd type (Q5_K gate/up, Q8_0 down) is a second tile configuration. Nothing in the
code shows a mismatch; flagged because it is the one path a Q3 pack never takes and nobody measured on gfx11.

## 5. Reporter's checklist (each answer removes a hypothesis)

Send first: GPU model + arch (`gfx....`), OS and driver/ROCm version, engine version and package name (`BUILD.json`), the full log up to the crash,
the exact `Exception Code` / `segfault at ... ip ... in lib...` line, the run config JSON, and `native_experts.txt` type histogram
(`cut -d' ' -f2,3 native_experts.txt | sort | uniq -c`).

1. Which engine, upstream or HotRod, and which version. (HotRod/our tree: H1 and H2 do not apply; everything below then points at H3-H5.)
2. `STRATA_PIN_BY_NEED=0` (Windows AMD, upstream 0.1.65+). Fixes it -> H1.
3. `STRATA_GFX11_DEFAULTS=0` (upstream, gfx1100 only). Fixes it -> H1/H2 (a default switch or kernel set).
4. `STRATA_EXPERT_V2K=0 STRATA_EXPDEC=0 STRATA_KQ_SPLIT=0` (upstream). Fixes it -> H2.
5. `--spec 0` (no verify windows). If it then starts and answers a short prompt -> the verify window / its graph (H2, or the
   expert-cache fill order, H3); if it still dies -> prompt path (H5) or load.
6. `STRATA_PF_FUSED=0`, then `STRATA_MMQ_KQ=0` (and with `STRATA_PF_FUSED_KQ=0`): if the first prefill dies -> H5, if only decode dies -> H2/H3.
7. `--expert-profile` removed (or a profile written fresh by the engine; check it has no repeated pairs) and `--expert-cache 0`. Fixes it -> H3
   (slot sizing) or H1 (pin by need needs the profile).
8. `--resident-budget-gib` / `--mmap-experts` removed (all experts in RAM, needs the RAM) -> separates the mapped-file path.
9. `--vram-reserve-mib` raised by 1-2 GiB: the #7206 runs died with 1.4-4 GiB free at the capture; a result that changes -> VRAM exhaustion, not types.
10. A pack with the odd layers removed is not possible; instead repeat with a **uniform** Q4_K_XL-like pack if one exists, else the
    UD-Q5_K_XL (layer 2 Q6_K) pack: if it also dies -> not a "layer type differs" bug (the #6121 reporter's Q5_K_XL was clean on CUDA).
11. Linux on the same machine (ROCm): a Windows-only crash -> H1.
12. Crash dump (Windows): `reg add "HKLM\SOFTWARE\Microsoft\Windows\Windows Error Reporting\LocalDumps\strata.exe" /v DumpFolder ...` as upstream asked;
    the faulting function is the answer to everything above.

## 6. What was not found

No buffer smaller than the bytes a kernel writes for an odd layer was found in this tree, on any path I could read: GPU decode, PCIe
staging, CPU pool, prompt MMQ, fused prompt, expert cache fills (only the unchecked-trust hole H3, which needs a mismatch I could not construct
from a normal profile). The GPU-free unit test and defensive patch requested for the "certain" case were therefore not written. Not determined:
the reporter's GPU/OS/log for any HotRod crash; what exactly upstream 0.1.66-0.1.69 changed in the verify window (source of those engine versions was read only
through the GitHub API, `engine/src/kernels/cuda/iq_kernels.cu` at main; the 0.1.69 tag was not checked out); whether upstream main still crashes.
