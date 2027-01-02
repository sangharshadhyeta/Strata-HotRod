# One engine for Qwen and NemoChonk

Decided 2 Jan 2027. NemoChonk (PR #40) currently runs on its own engine, `src/nemochonk/engine.cu`.
The target is one pipeline: the main engine, with NemoChonk as another model family. Only the layer
math and the model's shape stay NemoChonk's own.

## Rules for every step

- Qwen keeps its speed on the 149K-token chat test (main, 2 Jan: writing 68 tok/s, follow-up 71,
  first output after 143 s).
- NemoChonk gives the same output as its current engine, which stays as the reference until step 5.
- One step at a time; no feature of either model is lost.

## Parallels

From the code's structure and names; not yet compared line by line.

| Part | Qwen (main engine) | NemoChonk (own engine) | Plan |
|---|---|---|---|
| Expert tiers (VRAM, RAM, SSD), loading, profile | `ExpertCache`, `ExpertSource` | own slots, admission thread, STRP profile | use the main engine's |
| CPU expert workers, IQ GPU kernels | `ExpertPool`, `iq_*` | mostly reused already | keep |
| Stand-ins, learners, look-ahead | yes | none | get them from the shared path |
| K/V in RAM or on SSD, growing | yes | none, GPU only | use the main engine's |
| Layer-major prompt reading | yes | 32-token chunks | use the main engine's |
| Loop detection, drafter, parallel chats, server commands | yes | mostly none | use the main engine's |
| Attention | sparse, with an indexer (QSA) | sparse, with an indexer (DSA) | compare closely |
| Recurrent layer | GDN | GDP | likely separate math in the same slot |
| Router, shape, tokenizer | per model | per model | stays separate |

## Steps

0. Slowdown: one run of the NemoChonk-on build wrote at 46 tok/s; three later legs, the same build among them
   (72), were at full speed. Treat as not reproduced; watch the 149K test at every step.
1. NemoChonk's experts onto the main engine's tiers.
2. Its K/V onto the main engine's streaming.
3. Its prompt reading onto layer-major.
4. Its writing onto the window path (stand-ins, loop detection, drafter, parallel chats).
5. Delete the separate engine.

Then check each feature on NemoChonk one by one.

## The other direction: what Qwen could take from NemoChonk's engine

Added 2 Jan. Candidates only: a name search shows what exists, not whether Qwen already does the same
thing another way. Read the Qwen code first; adopt only what measures faster on the 149K test.

| NemoChonk technique | Seen in the Qwen engine by name search | To check |
|---|---|---|
| One launch for all resident experts of a layer (`iq_grouped`) | no caller outside `iq_kernels.cu` | how Qwen's MoE kernels batch experts |
| Attention input projections merged into one launch (`iq_mmvq_shared_x`) | no caller outside `iq_kernels.cu` | whether QSA's projections share quant types |
| Per-layer slot counts weighted by profile hits per byte | related words only | how Qwen splits VRAM across layers |
| Routing on the GPU inside per-layer CUDA graphs | yes, related code | probably already there |
| Rebalancing resident experts between tokens | yes, related code | probably already there |

## Left for later

Kept up to date: everything set aside while working on a step, until it is done or dropped.

### From step 1 (NemoChonk on the main engine's tiers)
- Usage record: NemoChonk keeps its own reader and writer. The file format and ranked list are the same; its table holds
  pick counts (used to warm up at start), the main engine's writer holds rank positions. Settle when the engines merge.
- Copying experts to the GPU: NemoChonk keeps its own admission thread and staging ring; the main engine's copy path
  lives inside `generate.cpp`. Goes with step 5.
- RAM tier and learner are switched on by environment variables only (`STRATA_NEMO_*`): no flags, no About-page settings.
- Learner: its learned weights are not saved across restarts; only the two-layers-ahead prediction is used.

### Measured or noticed, not built
- Keep evicted experts in RAM (copy back from the GPU): the replay suggests 8-17% less SSD reading on lombalo's rule.
- One slot rule for both models: NemoChonk uses lombalo's, Qwen the shared one. Why following usage closely costs
  NemoChonk more in the engine than in the replay is not explained.
- With the learner on, the GPU hit rate was lower (58.5% against 65.6%) though writing was faster: not explained.
- Self-calculated fade for the follow rule (replay only); the tuner chooses among fixed levels instead.
- A settled tuner no longer notices a change of workload (delete its state file to make it test again).
- RAM tier speed measured only with a usage record built from the same test chats; new workloads not measured.
- NemoChonk's prompt reading speed not compared with Qwen's.
- Stand-ins on NemoChonk: none (step 4).

### Step 2 notes (first reading, 3 Jan)
- NemoChonk's DSA layers pick 2048 single positions through the indexer (`k_idx_topk`); the main engine's streaming
  (`kv_stream.hpp`) moves pages of 4 cells in QSA's layout. The resolve/copy kernels need the page shape and row
  bytes as parameters, or a NemoChonk layout beside QSA's. The GDP layers keep a fixed-size state: nothing to stream.
