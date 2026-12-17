# QDH selection: mask and escalation set (RCO/GSQ-style), design proposal

Read-only design, 14 Dec 2026. No code, builds, engine runs, GPU or downloads. Engine refs are to /home/Projects/hotrod/Strata-q4 (same engine code as Strata-living).

## 0. What the engine has today

- **Mask format.** Flat uint8 `[layers][n_expert]`, 1 = masked (native_router.hpp:213-216; expert_source.hpp:961).
- **Routing of a masked pick** (native_router.cu:1150-1156): a masked pick of rank >= lo moves to the best unmasked expert the token did not pick; rank lo-1 moves only if within `edge`; lower ranks stay. The w x gap of each move goes to row_shift for the flip re-check. A masked expert is therefore substituted inside the 35B pool. Nothing escalates.
- **Initial mask** (generate.cpp:5799-5842): the least-used `share x n_expert` per layer from the STRP profile; floor = stand-in rank 6 by default (generate.cpp:5782-5786).
- **Learned mask**, STRATA_MASK=learn, default when route-resident is on (verify.cpp:11470-11476). Per (layer, expert): harm is the KL(exact || first pass) of flip re-checks, shared over the replaced picks; exposure counts replaced picks; rate = harm/exposure. Masked = lowest rate among the least-used, up to share p; level 2 = masked at every rank (verify.cpp:11126-11132). State: `mask-learn-<model>.bin`, "MLRN" v5 (verify.cpp:11344-11350; loaded at generate.cpp:15180-15189).
- **Resident rule**, opt-in STRATA_MASK_RESIDENT=1 (verify.cpp:172-177): masked set chosen by SSD-demand counters (native_router.hpp:263).
- **Profile**: `profile-learned.bin`, STRP format (expert_cache.cpp:91; expert_cache.hpp:42).
- **Stand-in budgets**: per-layer live thresholds from router weights (expert_source.cpp:6184-6231); `layer-sens.txt` as optional refinement (serve/layer_maint.py:1-12). This is the pseudo-RCO side named in QDH_COMPONENTS §2.4.

The mask learner is already a per-expert KL-harm ranking. It is greedy by rate under one share p. It does not solve jointly under a budget, and it has no escalation candidates.

## 1. Unified candidate pool (per 35B layer l)

- **A:** the 256 native experts of layer l.
- **B:** QFN experts j of one matched QFN layer m(l), reached through the shared map pair (mapping proposal). Keep the top K=32-64 by recorded use so map and table cost stay bounded.

Cost per use (bytes are slot-sized, so the solver works in bytes, not counts):

| Candidate | VRAM slot | RAM | SSD on miss | Extra per token |
|---|---|---|---|---|
| A (35B) | 2.09 MB | 2.09 MB | 2.09 MB | expert FFN |
| B (QFN) | 3.13 MB | 3.13 MB | 3.13 MB | expert FFN + map |

Map cost is per layer pair, not per candidate: about 2.4M MACs per token at rank 256, and 4.7 MB fp16 storage (mapping proposal; full rank is 21 MB, engine proposal).

## 2. RCO-style selection

**Objective.** Choose mask M_l subset of A and escalation set S_l subset of B to minimise

D_l = sum_t w_t * ||y_t - yhat_t(M_l, S_l)||^2 / ||y_t||^2

where y_t is the 35B layer's MoE output on recorded token t, and yhat_t replaces masked picks by a resident stand-in or by an escalated QFN expert through the map. This is a layer-local proxy. Token-level KL is the confirmation step, not the selection loop.

**Reference.** Recommend the 35B exact output. The user's bar is no wrong answers against the 35B. QFN-full would measure a different model, so it is not the target. "Hybrid with all candidates allowed" is an upper bound on what escalation can recover; report it as a bound only.

**Constraints** (coupled across layers only through the global budget):
- VRAM bytes: sum of slot bytes <= B_vram.
- SSD bytes per token: expected reads of missing candidates <= R_max.
- Latency: reads not issued at least d layers ahead by the look-ahead count as late.
- Error cap: the engine's per-layer risk budget (`weight x gap <= budget`) becomes D_l <= b_l. It is read from the engine, never hand-set (QDH_COMPONENTS §2.4).

**Solver.** Per layer, the Lagrangian min over D_l + lambda_v * bytes_VRAM + lambda_io * SSD_l, which is a knapsack over items with marginal gain. Sweep (lambda_v, lambda_io) to trace the frontier. Greedy by gain/bytes is the warm start. Greedy is not guaranteed optimal when substitutes interact, so check one layer against an exact knapsack.

**Output.** The mask in the engine's flat uint8 format, plus S_l with its map-pair id. Both are versioned by model fingerprint.

## 3. GSQ-style learning

Per layer, one logit theta_c per candidate. Gate g_c is a Gumbel-based relaxation: Jang et al. 2017 (arXiv:1611.01144) and Maddison et al. 2017 (arXiv:1611.00712) define it for a categorical choice. For a subset, use an independent binary concrete per candidate, with a top-K cap.

- **Loss:** ||y - sum_c g_c f_c(x)||^2 + lambda * sum_c g_c bytes_c, on recorded (x_t, router logits_t, y_t).
- **Layer-local:** no backprop through other layers. The recorded router logits fix the 35B's own picks, so only layer l's gates train.
- **Anneal** tau from 1 to 0.1, then take a hard mask by theta and run the RCO knapsack under the real budget.

**Difference from RCO.** RCO selects under a budget with a fixed objective. GSQ learns the gate and substitute weights differentiably. GSQ feeds RCO by supplying theta as the marginal-gain estimate. Build RCO greedy first, and add GSQ only if the greedy frontier misses the stop/go bar.

I do not know the specific RCO or GSQ papers the user means. The engine comment at expert_source.hpp:777 cites "RCO-GSQ, arXiv 2604.18556" for a tail-skip idea. I have not verified that reference.

**Data needed:**
- Router logits (top-32) for layer l: capture D (branch capture-d).
- x and y of the 35B layer, including cold-expert x/y: capture E (branch capture-e).
- Paired hidden states x_35 -> x_qfn on the same prompts. This needs a QFN forward, and it is the same training data as the map.
- Router weights w. STRATA_ROUTER_TRACE (expert_source.cpp:7119-7153) carries ids and router input rows but no weights (R12). The weight source is STRATA_ROUTE_WEIGHT_STATS (verify.cpp:5740).
- Check the record width. The analyzer assumes 2560 (QFN's n_embd); the 35B needs 2048.

## 4. Live vs offline

**Offline, idle, never on 8095 without the user's go:** fit maps (ridge or Procrustes, held-out), build error tables, solve the frontier, train gates, and write a candidate mask plus S_l as a versioned file beside the model. Fits are CPU-only.

**Live, in the engine (existing learner pattern):** per (layer, candidate) harm and exposure counters as MLRN keeps now. Every 4th sample is held out. An entry is kept when gain = 1 - E1/E0 >= 0.20 over the last 32 held-out samples, and revoked below 0.10. Use Wilson 90% bounds on flips. Live learning only re-ranks within the gated budget. Maps and the table are never written live.

**Promotion:** the gate of QDH_COMPONENTS §4.3 (replay on the user's recorded traffic, held-out panel, frozen-base KL probe, paired canary windows against the current version, hand-read sample). A passing candidate becomes version N+1; version N stays on disk.

**Rollback, one flag:** STRATA_MASK=0 (mask_env returns "0"; share 0 means no mask, generate.cpp:5782), or point back to version N. Base files are never written.

## 5. First offline experiment (one layer)

- **Layer:** the 35B layer with the highest CKA to a QFN layer (mapping proposal's selection).
- **Data:** the user's own traffic only, about 20k decode tokens from logged prompts. Split by time: older 75% train, newer 25% test.
- **Arms** at equal slot budget m = 32, 64, 96:
  (a) current profile usage-order mask;
  (b) harm-rate mask (MLRN's rule, replayed offline);
  (c) RCO greedy over A;
  (d) RCO greedy over A+B with escalation.
- **Metric:** held-out D_l, with a Wilson 90% bound, and SSD bytes per token from S_l.
- **Go:** (d) reduces held-out D_l by >= 20% against (a) at equal budget, with the lower bound on the gain above 10%, and SSD per token at the 90th percentile within R_max.
- **Stop:** gain under 10% against (b). Then escalation is not worth its map; keep the harm-rate mask.
- **Between:** refine candidates or the map rank, then rerun once.
- **Not in this experiment:** token-level KL and a hand-read of about 50 prompts.

**Cost on 8095:**
1. Capture D and E on about 20k decode tokens with the 35B serving. Needs 8095 idle and the user's go. Storage about 0.2 GB.
2. QFN forward on the same prompts for paired x. Needs the user's go, and a memory cap: two uncapped runs froze the 31 GB box.
3. Offline fit and solve: CPU only, no GPU.

Ask the user before 1 and 2 (8095 is the user's server).
