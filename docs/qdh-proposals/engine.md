# QFN donor experts inside the Qwen4-35B engine: execution design

Scope: how the engine executes a 35B MoE step that also serves some picks from QFN experts read from QFN's pack. Read-only design. Source of the proposal: Strata-living/README.md Part VI (sections 16-20). Engine code read in /home/Projects/hotrod/Strata-q4 (branch qwen4-load); the coordinator says this matches the living-model engine code. Nothing modified, nothing built or run.

## Facts the design rests on

- Packs. Host 35B: `/mnt/nvme/qwen4-pack/ud-q4_k_xl/experts.bin` (21.39 GB, 40 layers x 256 experts, native_experts.txt v3, mean 2.09 MB per expert). Donor QFN: `/mnt/nvme/strata-data/packs/q4kxl/native_experts.txt` (v4, 48 x 512, total 77.0 GB, blob_bytes per expert 3.07-3.99 MB, mean 3.13 MB; the blob is per expert, not per layer). Its dense.bin is 1.49 GB and is never loaded by the donor path.
- Expert source. `ExpertSource::blob / blob_stable / blob_parts / copy_blob` (include/strata/core/expert_source.hpp:180-257). `FileExpertSource` (expert_source.hpp:876, expert_source.cpp:1198 io_blob, :1623 copy_from_files) already reads native packs by (layer, expert) through spans; a second instance pointed at the QFN pack is the donor source. Layout per layer in `ExpertLayout` (include/strata/kernels/cpu/expert_layout.hpp:18-22).
- Residency. `ExpertCache` (include/strata/core/expert_cache.hpp:108-119) is a device arena of slots plus an [n_layers x n_expert] residency table. A second instance (48 x 512) is a separate cache; no table is shared, so nothing about kMaxExperts needs to change. The constant kMaxExperts=512 (subfit_learn.hpp:27, expert_source.cpp:6179) already covers QFN's 512.
- Three tiers executed per layer today: VRAM groups, PCIe staging (kStagingBlobs=16, kPcieGroupRows=4, verify.hpp:1175-1176), CPU pool rows. verify.cpp:6010-6044 already launches a second `native_expert_grouped` with a different layout (the latent branch: `La`, verify.cpp:6008) - the precedent for a donor launch.
- Kernel. `native_expert_grouped` (iq_kernels.cu:4350) takes a `NativeExpertLayout`; the per-shape tile table `kExpertTiles` (iq_kernels.cu:2607-2611) has {2560,640} and {2048,512}, both compiled; other shapes fall back to a generic tile.
- Combine. `moe_combine.cuh` is the arithmetic; the decode path picks `combine_k10_vec4` / `combine_k8` by K (native_moe.cu:165-180 `vec4_k_supported` accepts only K=8 or 10). A K=9 route through the vec4 path does not exist. The shared expert is already added as an extra row with a gate (verify.cpp:6253 `native_moe_combine_multi_hits_gated`, `sh_g_`).
- Stand-ins. `route_resident_warp` (native_router.cu:510) reads the residency table `res`, replaces non-resident picks by stand-ins (`repl`, `rows`) within a margin floor. Donor selection is a different decision: it adds a pick, it does not replace one.
- Graph constraints. The window is captured by `record_window` (verify.cpp:4441); launch shapes are fixed (`cap = n*K`), counts and pointers are device-side, and a host-mapped `RouteCfg` is read at each launch (native_router.cu:521-523). Issue #31: no CUDA call and no host call inside a window (verify.cpp:2940; docs/SPEC-substitute-fit.md:26).
- NVMe. Donor reads go through FileExpertSource's io worker (`io_enqueue_demand` expert_source.cpp:1009, `prefetch` :1946). Measured ceiling on this box ~2.9 GB/s, so about 925 QFN experts per second.

## (1) Second expert source and registry

- Add a `source` id to every expert reference: (source, layer, expert), with source 0 = 35B pack, 1 = QFN pack. Keep the 35B path unchanged; the donor is an `ExpertSource` instance plus its own `ExpertCache` and `ExpertLayout`.
- Do not widen kMaxExperts. The donor's per-layer table is 512 wide, which the existing constant already allows.
- Keep a separate cache, not a shared arena: the 35B's slots are sized to 2.09 MB, QFN's to 3.13 MB, and `ExpertCache::open_sized` (expert_cache.hpp:122) would otherwise have to mix sizes in one slot table.

## (2) Where a donor pick enters the MoE step

- Choice: an additive donor row, not a K=9 slot. A donor term `d = W_out * FFN_qfn(W_in * h)` is added to the token's output after the 35B combine, like the shared-expert row (verify.cpp:6253). It reuses the gated combine, leaves the 35B's K=8 vec4 path untouched, and keeps the host's 8 picks computed as today. Donor weight is a learned scalar per (layer pair, token), set in the router step.
- Replacing a 35B pick is a later option; it changes host output and needs the stand-in-style margin floor.
- In-map: 2048 -> 2560, applied to the post-norm MoE input (the `mixed_` row). Out-map: 2560 -> 2048 on the donor's down output. Both are single-token GEMVs (about 5.2 M MACs each) and fit in the window graph beside the router GEMV (mtp.cpp:1870 uses `bf16_gemv_fp32_mmvf` for the same job). They run on the decode stream inside the window, not on the host.
- The donor expert itself: `native_expert_grouped` with L = native_expert_layout(gu, d, 2560, 640), called after the host's VRAM groups, with its own groups from the donor's cache (same pattern as verify.cpp:6008-6033).

## (3) Memory on 12 GB / 31 GB

- Host working set: the 35B experts occupy 21.4 GB of RAM (fully loaded), leaving about 5-7 GB of the 31 GB for OS, KV, and donor tiers. Measure the real headroom before choosing the RAM tier.
- Maps: fp16, per layer pair 2 x 2048 x 2560 x 2 B = 21.0 MB; 40 pairs = 839 MB. Too large for the 12 GB card next to the 35B. Use a low-rank factorisation (rank 256: 4.7 MB per pair, 189 MB for 40 pairs) or int8 (420 MB). Start with a few pairs.
- Donor VRAM cache: 512 MB holds 171 QFN experts (3.13 MB each). Start at 256-512 MB; the arena must be sized by the cache's own check (`ExpertCache::open` checks allocation).
- Donor RAM tier: 2 GB holds about 685 experts; this is the only tier that fits the escalated picks without NVMe. It competes with the host's RAM, so measure first.
- Full donor pack (77 GB) fits nowhere; the working set is the experts the escalation actually picks.
- NVMe per escalated token: one QFN expert = 3.13 MB. At 2.9 GB/s that is about 1.1 ms of drive time. The ceiling is about 925 donor reads per second, so a budget of 1-2 escalated reads per token (110-140 tok/s target) is within the drive if reads are async and the RAM tier absorbs repeats.

## (4) Latency: how a donor read fits a decode window

Preferred: read-ahead, not re-run.
- The router of 35B layer l decides the donor pick only after its own logits; to hide the read, the donor pick must be known a few layers early. Use the donor's learned map from layer l-d (d >= 2) to predict its pick at layer l, then issue `io_enqueue_demand` from the look-ahead node (the GPU look-ahead already runs ahead, verify.hpp:962).
- If the prediction misses, the donor row is zero for that token (weight 0 in the graph) and the miss is counted; no replay.
- Speculative re-run: an option for a later step, like the fragile-row re-check (verify.cpp:3476), which re-runs only rows whose margin is small. It doubles cost on those rows, so it comes after the read-ahead works.
- Per-window cost: one 3.13 MB read per escalated pick, overlapped with 35B layers (about 9 ms per token at 110 tok/s).

## (5) Graph capture constraints

- Donor launch shapes fixed: `cap_groups` and `cap_entries` set at capture (as the 35B's `cap = n*K`); the number of donor groups is a device count.
- Donor pointers come from a device table written by the host between windows (like `m_plan_` and `rebase_ptrs`), never a host call inside the window (#31).
- Map weights, donor weight scalars and the donor enable flag are device memory read at each launch (as `RouteCfg` is at native_router.cu:521), so a change between windows does not re-capture.
- Read-ahead requests are issued from the look-ahead node or between windows, not from inside the captured graph.

## (6) Reuse versus new code (estimate)

| Piece | Status | Estimate |
|---|---|---|
| Donor `FileExpertSource` open on QFN pack | reuse (pack-parametric) | ~50 lines glue |
| Donor `ExpertCache` instance | reuse | ~30 lines |
| Donor `native_expert_grouped` launch | reuse (both shapes compiled) | ~80 lines |
| Donor reference (source, layer, expert) in dispatch | new, small | ~150 lines |
| In/out map GEMVs, low-rank, device tables | new kernels | ~400 lines |
| Additive donor row in combine | extend gated shared path | ~120 lines |
| Predictor for donor pick, read-ahead issue | new | ~500 lines |
| Milestone harness and checks | new | ~300 lines |

Roughly 1.5k new lines and 0.2k lines of glue; most of the execution path is reused.

## (7) First milestone

One layer pair (35B layer l, QFN layer m), one fixed QFN expert f, added to every token with a fixed map, and no trigger logic.
1. Donor source opens the QFN pack and reads expert (m, f) into the donor cache.
2. Donor row added after the 35B combine; the map is a fixed random-orthogonal or least-squares map, stored as device tables.
3. Checks: (a) donor weight 0 gives output bit-identical to the baseline; (b) the donor row equals an offline CPU reference of the same expert and map for the same input, within the kernel's tolerance; (c) the window graph captures and replays with no re-capture; (d) answers on a fixed panel are read by hand against the baseline; a small change is expected, a break is not.
4. Only after (a)-(d) pass: add the predictor and read-ahead.

Open questions before building: the actual VRAM headroom of the fully loaded 35B at 262K context; whether the 35B's expert pack must stay fully RAM-resident when a donor tier is added; and the branch: the README is on living-model (Strata-living worktree), while the engine copy read here is qwen4-load.
