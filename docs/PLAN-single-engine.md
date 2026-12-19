# Plan: one engine, two models, one common slot pool

Target (user, 20 Dec): Qwen4-35B-A3B (host, fast worker) and DeepSeek-V4.1-Flash (donor, slow) in ONE engine
process of the living branch, on ONE pipeline (the HotRod tiers, stand-ins, look-ahead, ring/lend, slots), with ONE
COMMON POOL of VRAM expert slots - no VRAM division per model. The model that decodes gets the most slots the card
holds; the other keeps only its few best stand-in experts; at hand-off the slots move to the model that takes over,
and back at hand-back, with no engine restart. Rule: no feature lost on either side. Same pipelines as far as possible.

Sources of this plan (all under `/root/.claude/jobs/743230e4/tmp/port_plan/`, written by read-only agents, spot-checked by
me; line numbers in them are from the current trees): `01_inventory.md` (DS engine and shared dependencies),
`02_pipelines.md` (Qwen vs DS pipeline per concern), `03_slot_pool.md` (common arena), `04_server.md` (server),
`05_ds_features.md` (everything that must survive, ~100 KB), `06_review.md` (the older 57 KB port map, 24 of 36 claims confirmed).

## 1. Where we start (verified)

- The living tree has NO DeepSeek engine code. Strata-ds `ds-v41` carries `src/dsv41` (60 top-level files, 44,199 lines;
  `ds4_model.cu` 18,802 lines) plus vendor and tools, built as the OFF-by-default target `STRATA_BUILD_DSV41`
  (`CMakeLists.txt:884`), exe `strata-dsv41`.
- Shared files that DS needs and that differ between the trees: `strata/program/batch_read.hpp`, `src/prefill/wmma_gemm.h`
  (DS +8 lines), `strata/kernels/cpu/{native_expert,expert_layout,iq_avx2,iq_avx512}.hpp`. `vmm.hpp` and `f16_bits.hpp` are
  identical. 199 shared paths differ overall (Qwen side changed much more since the common ancestor 477ac13).
- DS-only pieces the living tree lacks entirely: `tq_cpu.hpp`, `ggml-common-tq.h`, `include/strata/dsv41/*`, 26 files in
  `tools/trellis`. They are port blockers until carried over.
- Pack format: DS `expert_layout` v5, living v7. A decision is needed (section 5).

## 2. Architecture

One engine binary (the living `strata` engine) with two model backends selected per request/state:
the Qwen path as it is, and a DeepSeek path ported from `src/dsv41` as a second `Model` implementation behind the
same engine loop. The DeepSeek kernels and model code stay in their own directory (`src/dsv41`, linked in), but every
facility that Qwen already has is the Qwen one (section 3); DS code calls it with a model-shape parameter.

Common slot pool (`03_slot_pool.md`):
- Page = one Qwen expert blob (1.153e6 B); a DS expert = 9 pages (about 10.4 MB). Physical grain 2 MiB VMM chunks (512 MiB
  segments would strand up to 4% of the card). One VMM reservation with two regions (Qwen low, DS high); hand-off moves
  the boundary. DS ring, LEND arena and the dense ring become clients of the pool instead of fixed first allocations.
- Each model keeps a floor of one resident expert per layer (DS 60 slots on this card = 540 pages; Qwen about 176 pages)
  so stand-ins keep working. Budget on the 11.9 GB card: at 262K context fixed memory about 8.7 GB leaves 2,790 pages
  (Qwen decoding: about 2,250 Qwen pages plus DS floor; DS decoding: about 290 DS slots plus Qwen floor). At 32K context 5,897
  pages. The dense-full DS (5.86 GB) does not fit at 262K: the dense ring (K=5, 1.99 GB) is required.
- Hand-off protocol: quiesce the model that stops (one owner of the page map), revoke pages, grant to the other, refill
  from the RAM tier by the existing look-ahead/profile order. The hardest risk is a revoke racing an in-flight fill or swap
  (same class as the open DS ring/swap race, `RING-SWAP-RACE` doc).

## 3. Pipeline verdicts (`02_pipelines.md`)

- REUSE Qwen's: SSD IO, decode stand-ins, prompt stand-ins and the agree rule, look-ahead learner, lend, conversation
  slots, tuners/learners. Several DS headers say they are ports of Qwen code (`ds4_lalearn`, `ds4_standin_pool`,
  `ds4_layer_rule`, `ds4_standin_tune`, `ds4_paired_test`): those copies are deleted in favour of Qwen's.
- ADAPT (generalise Qwen's with a shape parameter): VRAM slots and the `vs` table, RAM tier, ring, prompt flow vs windows,
  KV streaming / kv-grow, profile / heat, CUDA graphs.
- DS-ONLY (carried unchanged): DSpark drafter, per-request stand-in strictness, Engram rows, DS slot files
  (DS4SLOT1 / DS4META2) with SAVEKEPT / ADOPT / APPEND / APPENDS, the DS server pieces (dsml, pictures, kv-grow args).
- Open question: does Qwen have DS's stand-ins-only prompt mode (`pf_only`, built 20 Dec)? Not found: it is DS-only for now
  and should become a shared option of the Qwen prompt stand-in path.

## 4. Order of work (each step ends in a build and a test; no step starts without the previous one passing)

0. Gate: the user's go for builds on the living tree (memory: no unasked builds). Baseline: Qwen4 numbers and
   `serve/test_server.py` on the living head, recorded before any change.
1. Build wiring: copy `src/dsv41` and its DS-only dependencies into the living tree under the same option
   (`STRATA_BUILD_DSV41` OFF by default); carry the 4 differing shared headers as the union of both sides; compile only.
   Test: the living default build is unchanged (binary hashes of the Qwen path unchanged), DS target compiles.
2. DS standalone in the living tree: `strata-dsv41` runs the DS tests that exist (`serve/test_dsv41.py` 60 tests,
   `test_ds_pictures` 18, `test_runconfig` 11, 12 terminal tests, about 16 C++ targets) with the DS pack. Same answers as on ds-v41.
3. De-duplicate: replace each DS copy of a Qwen facility by the Qwen one, one at a time, each with the DS tests and a DS
   speed/answer check (no wrong answer allowed: any exact-answer error disqualifies the change).
4. One engine process: a model selector in the living engine loop (the Qwen path untouched, the DS path behind it), one
   command stream; both models loaded, one active.
5. Common slot arena (section 2): pages, regions, floors, grant/revoke; first with fixed regions, then the boundary move.
6. Hand-off/hand-back inside the engine: slot move, K/V transplant maps (layer maps, 10 rounds) for the state, append
   reads on stand-ins only for the idle model, rank rules applied at hand-off.
7. Server: one Service, one FIFO, a Model object per model (`04_server.md`); chat for DeepSeek first as the sole model, then
   routing by `req["model"]`, then the donor routes (`/v1/monitor/donor`, append, adopt, save_kept, encode) and the Monitor display.
   NOTE: that report assumed two engine child processes; the target here is ONE engine process, so its adapter becomes a model
   selector inside one process.
8. Release checks: no-feature-loss checklist from `05_ds_features.md` (385 env names, 52 engine flags, 12 stdin commands,
   38 DS server switches, about 60 docs), ring/lend/swap race resolved or guarded, RAM behaviour with both models resident.

## 5. Decisions needed from the user

1. Pack format: bring DS to expert_layout v7 (repack) or teach the living reader v5 as well?
2. Hash-routed layers: the DS agent found no such feature in Strata-ds (only a debug hash `DS4_PLACE_HASH`). What exactly is meant?
3. kv-grow default for DS: code says on (`ds4_model.hpp`), a nearby comment says off unless asked.
4. Dense weights: ring K=5 is the only way both fit at 262K. Accept the ring's cost (about +2.3 ms per streamed layer) for the donor?
5. Slot floor: one resident expert per layer for the idle model (the minimum you named), or more for the donor?
6. May builds start on the living tree (step 0)?

## 6. What is not verified

Pages/numbers in `03_slot_pool.md` rest on figures that disagree between docs and the user (DS dense 5.86 vs 6.2 GB; DS expert
10.3 vs 9.8 MB; Qwen expert 1.1 vs 1.32 MiB; Qwen experts per layer 512 vs 256) - they must be measured on the card before step 5.
Duplicate pairs 9-16 in `01_inventory.md` were matched by name only. The kernel address change for a slot-major layout was not read.
Nothing in this plan has been built or run.
