# Router work - status (lead: Opus; hands-on: Haiku agents). Companion to DESIGN-router.md.

*Updated 14 Dec 2026, late evening. Per item: state, what was run with numbers and where, what is open.*

## Phase 1 - prior work (papers)

- **State:** 5 reading agents done (about 30 works read in full or near full; reports verbatim in
  `/mnt/nvme/strata-data/qdh/router/papers/A..E_*.md`). Synthesis into DESIGN-router.md 4a/4b: agent writing on
  branch `rt-papers` (worktree /home/Projects/Strata-rt-papers); lead review before it is cherry-picked here.
- **Not readable:** CommitMoE (AAAI page behind bot protection, no open copy found) - its training and quality are
  unverified. Demons-in-the-Detail body (PDF unreadable; abstract only).

## Phase 2

### a. The tap (STRATA_ROUTER_TRACE_MIXPART)
- **State:** fix ad2196a44 reviewed by the lead (m.bo read in place is sound: its only later writers are half 1's MoE
  combines, after the hook; carve and bytes-needed agree; per-request counts). **Built and recorded 14 Dec 23:04-23:10**
  (`.../tmp/rt_tap.sh`, logs `.../tmp/rt_tap/`): the 240 paired cases twice on the 35B, exact experts, 262144 context -
  arm `def` (served path) and arm `unf` (STRATA_HC_UPMIX=0, confirmed in the engine's environment). Engine log, every
  request in both arms: "layers recorded 40, layers refused 0". Traces `/mnt/nvme/strata-data/qdh/router/tap/
  q4_pairs2_tap_{def,unf}.rtr2`, 13.8 GB each (7.0 GB without the tap). 8095 restored (health ok).
- **Tools** (reviewed): `rt-offline` 3c3f37022 tools/predictor/router_offline.py (`extract`: per-layer arrays + labels
  W_l x_l from the GGUF; main layers only, cross-checked against the GGUF's block count minus the next-token block);
  `rt-tapm` 60400c788 tools/qdh/tap_measure.py (size, separation via the probe.py logic on W xmix / W rest / W x,
  overlap of top-K(W xmix) with the picks now and 1/4/16 tokens earlier, with the route's own persistence and the rest
  part as baselines; `compare` flags differences that change a conclusion).
- **Open:** the measurement (share of the router input per layer; separation of "already had" vs "new" from the router
  on the mixing part alone; overlap of the past part's experts with the picks), both arms compared.

### b. The wiring from the weights (main-session agent's measurement)
- **35B (wiring_A.txt, `/root/.claude/jobs/743230e4/tmp/wiring/`):** how strongly each router reads what its layer's
  mixing step writes (router x stream-read x output projection), against chance (the same output rotated at random):
  attention layers gain 0.85x chance and subspace share 0.66x chance; recurrent layers 0.99x and 0.90x. In the
  attention layers from 11 on the router's share of the mixing write's main directions is 0.20-0.33 against a chance
  of 0.51-0.63. **So the routers are not wired to the mixing step's write; in the attention layers they are wired
  away from it.** The previous layer's experts' write (c) is also at chance (0.94x / 0.93x). Linear part only (the
  stream-read scale from the norm weights; the per-token gate is not in it).
- **QFN (wiring_B.txt):** the same structure: attention layers gain 0.91x chance, subspace share 0.72x (0.29-0.43
  against about 0.58 in attention layers 15-43); recurrent layers at chance (1.06x / 1.00x); previous layer's experts
  at chance (1.0x / 0.96x). Two models, one picture.
- **What it means for the design (lead's reading, not a decision):** the past that attention retrieves arrives mostly
  in directions the model's router does not read. A router that is to read the past through the mixing step needs an
  input of its own for it (the mixing part as a separate input, step c), not just the original matrix applied to it.

### c. Offline: LAL1 form with the mixing part and with the route so far
- **Inventory done** (`/mnt/nvme/strata-data/qdh/router/inventory_lal1.md`): LAL1 = target router + rank 4/8/16
  correction on the source layer's MoE input, centred-MSE/hinge loss on the router's logits, decode rows only, no
  held-out split. Earlier experiments answered: online learning gains 8-10 points at distance 2, ~0 at 1; rank 8 is
  enough; a nonlinear head no gain (cited); history of PICKS across tokens 0-5 points (cited, not in-tree). Not
  answered in-tree: the same token's earlier-layer route as input; the mixing part as input.
- **State:** agent writing `tools/predictor/router_offline.py` (branch `rt-offline`): extract per-layer arrays from the
  tap recording, labels = W_t x_t from the GGUF, arms R0 / L8 / L16 / M8 (mixing part) / S8_k (route so far, k=1,2,4)
  and shuffled controls, leave-one-kind-out folds, recall of the true top-K, bootstrap intervals by case.

### d. Engine: the learned module commits, starting as a copy
- **Notes** (`rt-commit` 117fb28f8, docs/qdh-proposals/router_commit_notes.md): commit points D1-D6 (decode window,
  captured), prefill (one GEMM + route), per-token and uncaptured paths; LAL1-at-distance-0 rejected (bit-identical only
  while its leader is the plain slot, and it runs only on gated windows); f32 epilogue is the exact route for later
  learned corrections.
- **Change** (`rt-commit` bbf344d08, reviewed by the lead): `STRATA_ROUTER_MODULE=copy` - each resident router copied
  device-to-device after the identity and delta blocks, before any capture, byte-checked; `LayerView::router()` returns
  the copy; the commit sites (layer.cpp moe_route / moe_route_window, verify.cpp record_window, prefill router GEMM)
  call it. Look-ahead, its 8-bit copy, the RAM copy, drafter, q36 keep the arena (no other reader builds its own router
  matrix: grep). Unset: one empty() check on the host before the same lookup. Row in engine_switches.py. No
  fingerprint change (same computed state); a trained module must fold a digest like router_delta.
- **Test queued** (`/root/.claude/jobs/743230e4/tmp/rt_ident.sh`, outputs `/mnt/nvme/strata-data/qdh/router/ident/`):
  build, teacher-forced scorer `run` (decode windows) and `prompt` (batched prompt path, full-vocabulary logits) x3:
  unset, unset, copy; exact experts; `cmp` of the outputs and the tool's compare.

## Found on the way
- **LAL1 loss with STRATA_LA_EXACT_W != 1** (native_router.cu:3073-3077): the rank weight multiplies each top-32
  element's centred residual, but the centring means stay unweighted, so the top block's gradient no longer sums to
  zero: it is not the gradient of any loss and pushes the top block's mean, which the loss does not restrain. Served
  configs set 4. In the offline reproduction it diverged on synthetic data (train loss 21 vs 2.3 at weight 1, 240
  epochs). Serving is bounded by the learner's reset-to-plain guard. Fix candidate: weighted centring means. Offline
  arms will measure w=1, w=4 as the kernel does, and w=4 with weighted centring. Not changed.

## Decisions needed from the owner
(collected in the final report)
