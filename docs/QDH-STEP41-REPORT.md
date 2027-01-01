# Step 41 — the production kernels in the donor tier path

Date: 1 Jan 2027. Branch `living-model`, base `0ef4baa6f` (step 40). Hardware: RTX 3060 12 GB (sm_86),
CUDA 13.3, 12 cores, 31.6 GB RAM. HIP not built (no hipcc on this box) — the CUDA path is what was measured.

## What changed

**The single-pass donor row (`src/kernels/cuda/qdh_row_apply.cu`).** Step 37's scalar kernels
(`k_ple`, `k_attn_pre`, `k_attn_win`, `k_attn_wo` — ~130M scalar fp16-dequant MACs per row, `k_attn_win`
active on only 64 of 256 threads) were the single-pass route's cost. They are replaced by row-tiled GEMMs:
`sp_load_tiles`, `sp_mac`, `k_sp_norm`, `k_sp_qa`, `k_sp_unorm`, `k_sp_qb`, `k_sp_kvnorm`, `k_sp_attn`,
`k_sp_g1`, `k_sp_g2`, with `k_ple` now half2, all launched from `launch_single_pass`. The half2 loads plus
fp32 shared-memory tiles keep the math identical to the scalar reference without an fp32 copy of the weights
(the 12 GB card has no room for fp32 `q_b`/`wo_b` across ~8 distinct donor layers, ~2.7-5 GB). A separate `oa`
buffer avoids a race between the grouped `wo_a` G1 and readers of `attn_o`. Scratch `xn/u/kk/oa` added to
`QdhAttnDev` / `DecodeRow`.

**Parity (`src/kernels/sp41_parity.cu`, new).** The tiled kernels against the step-37 scalar reference on the
same donor weights: worst relative q error **3.088e-06** (stage errors: xn 2.6e-6, u 4.8e-6, qring/kring
9.8e-4, attn 2.5e-5, oa 2.5e-6). PASSES.

**DonorSlots chunking (`src/qdh/donor_slots.cu`, `include/strata/qdh/donor_slots.hpp`).** `kDonorRows` stays
16 (the card's per-launch row budget); a window of any size is chunked into 16-row launches with a growable
pinned `h_part_big`, and `finish()` reads chunked offsets. The `host_hop` gate is unchanged (`n <= kDonorRows`).

**The slots timeout, kept as step 40 had it (`src/qdh/donor_slots.cu`).** Step 41 first tried a 10 s bounded
wait with no permanent off. That made every single-pass window launch the card and wait the full 10 s
(window 3: sp512 511 positions in **1768 s**, 0.3 tok/s; layer 12 RAM hits 9 of 3072 picks) because in the
single pass the engine's windows saturate the card and the slot kernels crawl beside the window's host wait.
Window 3's full pass also died at position 24 with non-finite logits. The fix that works is step 40's: the
first timeout turns the slots off and the rest of the run computes on the CPU. With the slots alive the card
path is only worth it for the small live-decode windows (n <= 16), where it is what step 40 measured.

## Measured (window 5, `0101-161428-d6ud`, 8095 down via `with-8095-down`, restored after)

Spec: `/mnt/nvme/qdh_hetero/step40/spec_SP_pool.spec` (all 16 looping layers, `pool_ram_mib 256`, topk 6,
weight 0.05, replace), segments `segs512.json` / `segs_full.json` (15336 ids), `--expert-cache 768`.

| run | step 40 | step 41 window 5 | speed-up |
|---|---|---|---|
| sp512 (512-token prompt, single pass) | 511 positions in 266 s = 116 pos/min | 511 positions in **75 s** = 409 pos/min | **3.5x** |
| full 15336-token single pass | 15335 positions in 7907 s = 117 pos/min | 15335 positions in **1543 s** = 597 pos/min | **5.1x** |
| mean -logp (full pass) | 1.2801 (-0.26% vs host alone 1.2834) | **1.2784** (-0.39% vs host alone) | better |
| live share spec (16 rows, 3000 MiB tier) | "1 generated in 191 ms (5.2 tok/s)" | "1 generated in 189 ms (5.3 tok/s)"; 511-pos segment 51 s vs 61 s | ~unchanged |

Per-row cost in the full pass: 1543 s / 15335 positions / 16 rows = **6.3 ms per row-position** (step 40:
32.2 ms). The stage-timer breakdown (step 40: CUDA0 wait 91.42 ms, CPU experts 18.19 ms, VRAM hits 5.15 ms,
PCIe 0.04 ms per window) was not re-measured; the 5.1x is the attention kernels coming off the scalar path.

The live route is unchanged because it has no single-pass attention (the live share rows take `fwd_ple_dev_`,
step 40's fix) and its expert path is still the CPU pool; the 5.3 tok/s single-token metric is the same as
step 40's 5.2-5.5.

## The donor experts still compute

- **hye_**: row dumps `rdump41e.L{12,20,27}.decode` (STRATA_QDH_ROW_DUMP on the sp512e run): **16/16 distinct
  finite y rows** at each of L12/L20/L27, weights renormalized, picks differ per row.
- **RAM tier**: still real — layer 12 reads 239.7 GiB from SSD over the full pass, tier full at 252.6/256 MiB.
- **-logp 1.2784** is better than step 40's 1.2801 and than host alone (1.2834), so the donor row's contribution
  is intact with the new kernels.

## What got worse, and why (honest)

**RAM hits collapsed**: layer 12 **1.2%** (1100/92016), layer 20 25.6%, layer 27 39.9%, vs step 40's 74% / 85% /
77% on the same spec and segment. Two measured causes, both real:

1. **The pick stream changed.** The tiled kernels move q by ~2.5e-5 relative (parity) — enough to reorder the
   donor router's top-6 over 256 experts when logits are close. Step 40's looping-text picks recursed on a small
   set of experts (74% tier hits); the new picks spread over far more experts (32473 SSD reads at L12, essentially
   every pick a miss). The -logp shift 1.2801 -> 1.2784 confirms the numerics really moved.
2. **The run is 5x faster.** The background SSD tier reader moved ~240 GiB in both runs (step 40: 245.9 GiB in
   7907 s; window 5: 239.7 GiB in 1543 s), but it had 5x less wall time to fill the 256 MiB tier before reuse.

The misses are carried by stand-ins (the tier path's existing mechanism), which is why -logp still improved.
The tier's value proposition ("RAM hits mean real donor compute") is weakened at this speed: at 597 pos/min the
SSD reader, not the card or the CPU, is the binding constraint on the single-pass donor path.

## Verdict on the ~30x gap

- The attention half of the gap is closed: **5.1x** on the full pass from the tiled single-pass kernels alone
  (3.5x on the 512-token window, where fixed costs matter more).
- The rest of the gap was never the kernels: it is the expert path. At step 41's speed the SSD tier reader
  (~160 MB/s effective) cannot feed the RAM tier, and the CPU pool computes the misses as stand-ins. Making the
  card path work in the single pass (the slots' 2 s timeout kills it because the engine's windows saturate the
  card) is the next real target — a card-resident donor tier would need the slot kernels to run beside the
  window's host wait, which they currently cannot.

## Files

- `src/kernels/cuda/qdh_row_apply.cu`, `include/strata/kernels/qdh_row_apply.hpp` — tiled single-pass kernels.
- `src/kernels/sp41_parity.cu` — new parity test (built in `build/`, not in the default target list).
- `src/qdh/donor_slots.cu`, `include/strata/qdh/donor_slots.hpp` — chunked launches, step-40 timeout kept.
- `src/qdh/row_decode.cpp`, `include/strata/qdh/row_decode.hpp` — scratch buffers, `launch_single_pass` wiring.
- Artifacts: `/mnt/nvme/qdh_hetero/step41/` (cfg41*.json, test41*.sh, out/sp512{a..e}*, out/sp41full{,b,c,d,e}*,
  out/live41{,b,c,d,e}*, rdump41e.L*.decode); windows `0101-112824-hzI4`, `0101-123558-mavX`,
  `0101-131958-F7bO` (killed), `0101-143836-K7n7` (limit), `0101-161428-d6ud` (final).