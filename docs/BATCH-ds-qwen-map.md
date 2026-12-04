# `--batch`: what the Qwen engine does, and what DeepSeek has of it

Reference: `/home/Projects/Strata-edge0-merge` at `3fa0dce5f` (read only). `gen` = `src/program/generate.cpp`,
`srv` = `serve/server.py` **of that tree** (the `ds-batch` server is older: it lacks `parallel_context` and co-prefill).
Docs read: `docs/BATCHING.md`. Stages are those of `docs/BATCH-ds-plan.md`. "done" = on `ds-batch` after stage 2.

## Configuration

| Qwen behaviour | where | DeepSeek | stage |
|---|---|---|---|
| `--batch N` / `--slots N`, 2..8 | gen 2985-2986 | `--batch 2` only; no `--slots` | done (more slots: after 5) |
| `--batch-context N`: slot sessions hold N cells, the **main** session keeps `--max-context`; clamped to it | gen 830, 5979-5980 | **differs**: DeepSeek has no main session apart from the two slots, so N sizes both and is the engine's context | main + slots: 4 |
| `INFO batch_cells=N`; the server runs a request too long for a slot solo, once the slots are idle (`long_waiters`) | gen 12478; srv 955, 999, 1672-1730 | not ported (nothing solo is larger than a slot yet) | 4 |
| `"parallel_context"` -> `--batch-context` | srv 2926-2933 | not ported; pass `--batch-context` in `args` | 4 |
| `"parallel": N` -> `--batch N` | srv 2907 | same server code | done |
| slots that do not fit: warn and run fewer, or batch off | gen 5981-6040 | the start **fails** with a message (stage 2 requirement) | decide in 4 |
| the engine says what the slots cost in VRAM | gen 6033-6035 | only the `caches` figure of the load line | 4 |
| `--batch-groups`, `--trim-stage-weights` (layer split) | gen 2992-2996, 5956-5973 | does not apply: DeepSeek batch is one GPU | - |
| `--batch-mtp` / `STRATA_BATCH_MTP`, refusal reasons | gen 2998, 5877-5912 | no per-slot DSpark yet; drafter not loaded, `--dspark on` refused | 5 |
| `--batch-quantum-ms`, `--batch-interleave-gate`, `--batch-defer-pct` (read policy) | gen 835-839, 2988-2990, 15341, 16319-16350 | not ported: a read holds the slots up whole | 4 |
| refused or off in batch: VRAM command, session files, logit_bias, `--kv-grow`, pipeline windows, PCIe auto, tuner | gen 13909, 14280, 5803, 4769, 10746, 10809 | the list in `BATCH-ds-stage2.md` | done |

## Learned values

| Qwen behaviour | where | DeepSeek | stage |
|---|---|---|---|
| VRAM reserve key holds `b<N>`, `c<cells>`, draft | gen 1771-1786, 12349-12385 | `vram-reserve.txt` key gets `/batch2` (it already holds the context and the drafter); one-at-a-time keys are unchanged | done |
| RAM gap / margin under the VRAM key | gen 1787-1790, 13688-13740 | `ram-reserve.json` uses the VRAM key, so it follows | done |
| RAM read reserve (`read bpt`, `read tokens`) | gen 13730-13748 | DeepSeek has no such value | - |
| prompt chunk learner: keyed on machine only, learns in batch from batched reads | gen 1671-1760, 16380-16384 | key follows the VRAM key (`/batch2`), the learner and its old-line migration are off in batch: a chunk changing between requests changes sums | learn under its own key: 5 |
| expert profile | one file | batch places by and saves `<profile>.batch2` (first copy of the profile) - **stricter than Qwen** | done |
| look-ahead learner, mask, stand-in tuner / pairs | gen 4051 (PCIe auto off) and others | off or refused in batch; their files are not written | 5 |

## Protocol, admission and decode

| Qwen behaviour | where | DeepSeek | stage |
|---|---|---|---|
| `BGEN` = `GEN 1`, then `BADM <slot> <cont>`; `BT`, `BDONE`, `BSTOP` | gen 13665-13680, ~18090-18200, 12760-12790 | same lines | done |
| solo path while alone; moved into a slot when a second request comes; back when left alone | srv 1577, 1655 | works through GEN / BGEN; the move re-reads unless the same slot is picked | copy / hand-over: 4 |
| admission copies main session -> slot (`copy_to_slot`), and back (`copy_from_slot`); slot as prompt-cache source | gen 12915-13010, 14690 | the request reads straight into its slot's own state; no copy between slots | 4 |
| a combined window: one row per slot through every layer | gen 13011 (`batch_step`) | the slots take whole windows in turn | 3 |
| slots decode between a read's chunks (`STRATA_BATCH_DECODE_SHARE`), `batch_read.hpp` | gen 15469-15480, 15933 | no | 4 |
| `BYIELD`: a long read gives way, the part read waits in a slot | gen 15480-15660 | ignored (the server frees its reservation) | 4 |
| co-prefill: short waiting prompts read together (`warm=`) | gen 16219-16240; srv 1593 | no | 4 |
| prompt loans per participant (cache slots lent to the prompt path), none lent between decoding slots' needs | gen 8999-9400, 11221 | `DS4_LEND` / `DS4_RING` refused | 4 |
| expert tier adapts in batch windows, never between a read's chunks | gen 12049, 13051 | the swaps run as in one-at-a-time serving | measure in 3 |
| per-slot drafters (`--batch-mtp`) | gen 9802-9830, ~18110 | no | 5 |
| solo drafter's rows kept per slot (`STRATA_SLOT_DRAFT_KEEP`) | gen 12800-12900 | no drafter | 5 |
| per-slot sampling | `ver.set_slot_sampling` | per-slot temperature, top-p, top-k, min-p, seed, counter | done |
| penalties, pictures in slots | Qwen: BGENI accepted | refused | 5 |
| non-finite logits: the slot ends `BDONE nonfinite` | gen 12760 | same | done |
| admission switches (`STRATA_SLOT_COPY_*`, `_CKPT_MOVE`, `_ADMIT_MERGE_FIRST`, `_PIPE*`) | gen 228-300 | depend on the copy / pipeline paths DeepSeek lacks | - |
| `BSTAT` batch telemetry | gen 12730-12745 | no | 3 |
