# Baby step 40 — the working donor tier: the donor experts ACTUALLY COMPUTE in the engine (1 Jan)

The 31 Dec finding said the donor experts never computed in any engine arm: the RAM tier was too small, LRU evicted every
blob before reuse, RAM hits were ~0, and the row's whole effect was a 5% attenuation of the host's own expert output.
This step runs the single pass on the pick-router spec (spec_SP_pool.spec, all 16 looping layers) on the merged build,
extends the live share spec to all 16 layers, and fixes the two deadlocks that kept the single pass from finishing.

## The runs (merged build, living-model, cache 768, the 15336-token looping stream)

- **share16c smoke** (64 tokens, the live 16-row share spec): all 16 pool rows load; per-token donor experts on every
  layer — DeepSeek 0.47-0.88 experts/token (6-11%), weight share 3.5-8%; RAM hits > 0 on every layer (e.g. layer 27:
  73 picks, 63 RAM hits; tier 1216 of 3000 MiB).
- **sp512p** (512 tokens): 511 positions, no stall. Layer 12: 3072 picks, 2171 RAM hits (71%), tier full at 248.9/256 MiB.
- **sp40fullp** (the full 15336-token single pass, w=0.05 replace, stand-ins on, row dump on): 15335 positions in 7907 s
  (~117 positions/min), no stall, no non-finite logits. Per layer (92016 picks each):

| layer -> donor | RAM hits | hit rate | misses | stand-ins replaced | SSD reads |
|---|---|---|---|---|---|
| 12 -> 13 | 68147 | 74% | 23864 | 20509 | 240 GiB |
| 13 -> 13 | 71920 | 78% | 20096 | 21037 | 233 GiB |
| 14 -> 15 | 30206 | 33% | 61810 | 15026 | 535 GiB |
| 15 -> 10 | 63260 | 69% | 28756 | 19188 | 255 GiB |
| 16 -> 12 | 82038 | 89% | 9978 | 13127 | 198 GiB |
| 17 -> 14 | 78482 | 85% | 13534 | 17068 | 202 GiB |
| 18 -> 15 | 45152 | 49% | 46864 | 17989 | 424 GiB |
| 19 -> 16 | 75712 | 82% | 16304 | 18213 | 212 GiB |
| 20 -> 16 | 77820 | 85% | 14196 | 18237 | 206 GiB |
| 21 -> 16 | 77845 | 85% | 14171 | 18203 | 209 GiB |
| 22 -> 14 | 79115 | 86% | 12901 | 16381 | 194 GiB |
| 23 -> 14 | 79876 | 87% | 12140 | 15979 | 191 GiB |
| 24 -> 16 | 80492 | 87% | 11524 | 17968 | 197 GiB |
| 25 -> 11 | 71389 | 78% | 20627 | 18110 | 225 GiB |
| 26 -> 19 | 62549 | 68% | 29467 | 14027 | 284 GiB |
| 27 -> 11 | 71066 | 77% | 20950 | 18323 | 230 GiB |

The RAM tier FILLS (248.9 of 256 MiB on every layer) and gives hits: 33-89% depending on the layer (the layers whose
donor partner is shared by several host rows - 14->15, 18->15 - thrash the one shared 256 MiB tier the most). The
stand-ins carry the rest: each layer replaces 13-21k of its misses with the best RAM-resident donor expert under the
rank rule; the left-out misses (~12-71k) contribute nothing to that window. So BOTH mechanisms work at full length:
the tier is not the only thing making the donor experts compute, and neither is the stand-in alone.

## The verdict on -logp (the looping text, same-day same-harness numbers from step 37 for comparison)

| arm | mean -logp | vs host alone |
|---|---|---|
| A (host alone, step 37) | 1.2834 | - |
| C (moment path, step 37) | 1.2808 | -0.20% |
| SP (step 37, the 5% attenuation, donor experts NEVER computed) | 1.2780 | -0.42% |
| **sp40fullp (this step, donor experts REAL: 74-89% RAM hits + stand-ins)** | **1.2801** | **-0.26%** |

Honest read: with the donor experts actually computing, the single pass beats host alone by 0.26% - real, but smaller
than step 37's 0.42%, which was mostly the attenuation artifact. It is also 0.05% better than the moment path (C) on
the same stream. The donor-expert half of the design has now genuinely run in the engine for the first time.

## hye_ varies per token (the step-37 dump proved it was a per-layer constant before)

The row dump (rdump40.L*.decode, 16 rows per layer): y (= hye_ through the return map) is finite on every row and
varies per token - 16/16 distinct rows at layers 20 and 27, 11/16 at layer 12 (its first window's tokens are similar);
picks differ per row and the weights renorm to 1 (scale renorm). The donor input q is finite on every layer (the run
finished with no non-finite logits abort; the block-sum fix holds).

## The two deadlocks fixed to get here (both in the merged build's single-pass path)

1. **The share rows were refused** ("qdh row: cannot open ;"): any row with fwd_ple_W set sp_ = true (the single-pass
   flag) and then opened the spec's EMPTY ple_file. Fixed in src/qdh/row_decode.cpp: the single-pass dump path now needs
   attn_dir; a row with the table input but no attention (the live share rows) takes it through fwd_ple_dev_ and the
   window's live table values instead.
2. **The 60 s stall / watchdog abort on the single pass.** Two blocks, caught with gdb on the stalled engine:
   - DonorSlots::admit's cudaMemcpyAsync ran from the tier's PAGEABLE blob buffers through the driver's staging pool;
     under the busy card (16 rows' windows + the doorbell spin kernel) the call blocked the window thread for the whole
     burst. Fix: each slot gets its own PINNED staging buffer (src/qdh/donor_slots.cu): admit does a plain host memcpy
     into the staging and the DMA runs from there.
   - The tier reader held mu_ while insert_locked destroyed an evicted blob whose pinned free (cudaFreeHost) waited on
     the GPU (an in-flight slot copy), and the window thread's cudaMemcpyAsync waited on the driver rwlock the free held
     -> the doorbell was never released. The blobs are plain vectors again (freed on the CPU, no driver call in the hot
     path), which removes the contention.

## The live 8095 with all 16 looping layers

share.spec extended to all 16 rows (step 33's maps for every pair: fwd33L fwd_W + the means + the table maps, the ret
returns; pick router, topk 6, renorm, pool_ram_mib 3000 shared = one 3 GiB tier, weight 1, share_conf 1, replace 1).
The first live start failed on VRAM (the 16 rows take 5.2 GB of device memory + 827 MiB of donor slots; the auto expert
cache left 83 MiB for the draft head); fixed by pinning --expert-cache 768 in 8095-control's make_qwen4_cfg.py.
Restarted (owner approved): READY on the living-model build. The donor computes on all 16 layers in live traffic:
DeepSeek 0.31-2.21 experts per token per layer (4-27% of the routed experts), weight share 2.5-19.6% - up from ~1 of
8.4 experts with the two rows. The cost is real: decode fell from ~25 tok/s (2 rows) to ~5.5 tok/s (16 rows, cache 768)
on the owner's live requests - 16 layers each computing mapped donor experts per token.

## Salvage audit (the experimental branches)

All five requested commits are ALREADY in living-merged (through the merge): the RAM-tier restore (08473fe5d,
STRATA_RAM_RESTORE_PROMPT, off by default - and on in 8095's env), the generic stand-ins (76722daa6), the wmax-all
default (71ad0cbf8, as e7de63f2f), and the VRAM promotion pair (d2aa37e01 + 29e5ed5f1, as cc3c498a2/2a579c9fa/fcb91a451;
STRATA_LOOKAHEAD_PROMOTE_VRAM, default-on via 374802c3c). Nothing to cherry-pick. Step 41's kernels (batched router
11e62354e, expert row tiling a0fc93d8f) and step 38's learner (87672ab73 / fd7e7b985) stay for later steps.

## Not done / caveats

- HIP not built (no hipcc here); CUDA only.
- Step 37's re-run on the merged build and the hard-question window resume are later steps (the window stays paused).
- The 15336-token run took 7907 s (~117 positions/min) - the scalar kernels (step 41's job); the full hard-question set
  on the single pass would take hours per arm.
- The live 16-row share spec's decode cost (25 -> 5.5 tok/s) is the owner's call to keep or trim (e.g. fewer layers, or
  a smaller weight); this report just measures it.
- 8095 was restarted twice during the step (owner approved); it is up now on the 16-row spec, build strata_q4model_062728.