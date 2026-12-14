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
  combines, after the hook; carve and bytes-needed agree; per-request counts). Build + two recordings of the 240
  paired cases queued behind the 8095 lock (`/root/.claude/jobs/743230e4/tmp/rt_tap.sh`): arm `def` (served path,
  gate recomputed for the share) and arm `unf` (STRATA_HC_UPMIX=0, the exact split). Traces to
  `/mnt/nvme/strata-data/qdh/router/tap/`. Logs in `.../tmp/rt_tap/`.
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
- **QFN (wiring_B.txt):** running.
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
- **State:** notes agent (branch `rt-commit`): every commit point per path, the smallest change (pointer swap / LAL1 at
  distance 0 / f32 epilogue), the identity test with the teacher-forced scorer.

## Decisions needed from the owner
(collected in the final report)
