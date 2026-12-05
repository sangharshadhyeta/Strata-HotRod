# --kv-grow for DeepSeek: the map, the verdict, what is built

Read from the Qwen engine (the Strata-edge0 tree, read only) and the DeepSeek engine (`src/dsv41`) of this branch. Nothing was
run: no engine, no GPU, no port 8095. The numbers below are computed from the code's formulas; where a model constant is
not in the tree the number says so.

## Verdict

- **Qwen** has `--kv-grow` **on by default** when its conditions hold (`src/program/generate.cpp:715`, `kv_grow = true`; the
  conditions are at `generate.cpp:5895-5910`). Its K/V pools are a VMM range, and growing the K/V takes the physical chunks
  of the expert cache's slots below the prompt path's loan (`generate.cpp:8533`, `src/core/layer.cpp:570-680`).
- **DeepSeek's K/V is about 7 times smaller** at the same context (compressed rows, FP4 codes, 128-row rings). The saving
  from growing is therefore small: about 5 expert slots at 32K, 24 at 131K, 49 at 262K on the card measured in
  `docs/HOTROD-DSV41-PORT.md` (270 of 15,360 experts, 2.65 GB, so 9.8 MB a slot). At 32K, the default install, it is noise.
- **The part that does not fit yet** is giving expert VRAM back. Qwen does it by remapping chunks of one VMM range; DeepSeek's
  resident experts are one `cudaMalloc` per layer (`src/dsv41/ds4_model.cu:7784`), their table entries (`vram_tab`) hold
  absolute pointers, and the ring and the lend arena (`ds4_model.hpp:1832`, `:2006-2031`) share that bookkeeping. Giving a slot
  back means re-allocating the layer's array at a quiet point, copying the kept slots and repointing every entry. DeepSeek
  has no CUDA graphs (`grep cudaGraph src/dsv41/ds4_model.cu`: 0), so pointer stability is **not** the obstacle that VMM solves
  for Qwen; the obstacle is the expert bookkeeping. That cannot be verified without a live run, so it is not built here.
- **Built here** (default off, report only): the sizing arithmetic (`src/dsv41/ds4_kvgrow.hpp`) with CPU unit tests, the flags
  and env (`--kv-grow`, `--no-kv-grow`, `STRATA_KV_GROW`, `STRATA_KV_GROW_INIT`, `STRATA_KV_GROW_STEP`,
  `STRATA_KV_GROW_FLOOR`), a start-line report of what the card's K/V costs and what a smaller start would return, and the
  server's pass-through (`"kv_grow": true` in a DeepSeek run config). With the flag the engine says what growth would return
  and that it is not built; without it nothing changes.
- **Not built:** the growth itself (the give-back of expert slots, the K/V remap, the grow and trim calls). See "Next".

## Qwen behaviour (file:line in the Qwen tree)

| Piece | Where | What it does |
|---|---|---|
| Flags | `generate.cpp:2937-2938` | `--kv-grow` sets `kv_grow` and `kv_grow_asked`; `--no-kv-grow` clears `kv_grow` |
| Default | `generate.cpp:715-716` | `kv_grow = true` (ON by default since 11 Oct); `kv_grow_asked` only decides whether a refusal is said aloud |
| Usage text | `generate.cpp:1068-1070` | "the K/V takes VRAM only for the cells the requests reach"; `STRATA_KV_GROW=1/0` also |
| Env | `generate.cpp:5898-5902` | `STRATA_KV_GROW` (non-empty) overrides the flag: `'0'` off, else on |
| Gate | `generate.cpp:5903-5908` | on only with: not multi-GPU, no `--kv-resident`, an expert profile, no `resident_cpu_experts`, expert cache on, no remote caches, VMM available, `--batch` 0, no `--vram-elastic`, no `--peer-device` |
| Refusal | `generate.cpp:5909-5911` | "--kv-grow is off (one GPU, a profile, ...)" printed only when asked and refused |
| Init | `generate.cpp:5912-5913` | `STRATA_KV_GROW_INIT`, code default 16384; the IQ3_S config sets 4096 (`setup.py:2391`) |
| Start | `generate.cpp:8515-8530` | `kvg_start`: on only with a VMM range, the device residency, host residency, and `top > floor`; prints "elastic K/V: N of M cells in VRAM ... the expert cache (S slots) gives the K/V room below slot L" |
| Step, floor | `generate.cpp:8510`, `:8521`, `:8523` | step 8192 cells, floor 128 slots (`STRATA_KV_GROW_STEP`, `STRATA_KV_GROW_FLOOR` for tests) |
| Whole K/V replaced | `generate.cpp:8499-8512` | the K/V is allocated for `--max-context` only as far as it is mapped; `session_bytes` at `:5923` |
| Grow | `generate.cpp:8533-8650` (`kvg_ensure`) | rounds to a step, gives up the slots just below the loan (a hotter expert moves into the coldest slot first, `:8560-8575`), maps the freed chunks into the K/V (`qsa_kv_elastic_grow`, `layer.cpp:653` and up) |
| Trim | `generate.cpp:8655-8720` (`kvg_trim`) | a short request gives the cells back; the cache refills with the profile's hottest experts; `:8662` shrinks the pools |
| Hold | `generate.cpp:14978-14985` | `STRATA_KV_GROW_HOLD=1` keeps the K/V as long as the longest parked conversation; default trims to the request |
| Per request | `generate.cpp:14575-14577`, `:14238`, `:14866`, `:17693`, `:18849`, `:18901`, `:18956` | a prompt, an image, a restored conversation, a prompt chunk (`:17693`) and the single runs each ask `kvg_ensure` for their cells |
| Report | `generate.cpp:19930-19933` | "elastic K/V: cells, grows, trims, evicted, refilled" in the end-of-run lines |
| Core | `src/core/layer.cpp:570-680` | one VMM range per state, each pool array at a chunk boundary: `qsa_set_kv_elastic:626`, `qsa_kv_elastic_cells:631`, `_need:636`, `_grow`, `_shrink:653`, `_mapped_bytes:667`, `_full_bytes:672` |
| Save and restore | `generate.cpp:14978-14985`, `:14866` | the outgoing session is parked and the K/V trimmed; the restored one is grown again first |
| Server | `serve/server.py` | no kv-grow key: the flag reaches the engine through the run config's `args` |
| Setup | `setup.py:2391`, `:4689` | the IQ3_S config sets `STRATA_KV_GROW_INIT=4096`; setup keeps that key on a re-run (`SETUP_ENV`) |
| Measured | `SPEC.md` 9q, 9r, 9s | 32K: 4096 cells at start, 2889 vs 2741 experts (+5.4%), no speed change at 32K; 131K: 2795 vs 1968 experts, +1.3 tok/s; 100K: decode 32.4 vs 29.9 tok/s (+8%) |

Qwen's K/V sizes for comparison (the same comments and SPEC): 0.46 GiB at 32,768 cells (int8), 1.68 GiB at 131,072,
3.35 GiB at 262,144 (`generate.cpp:8500` comment).

## DeepSeek today

| Piece | Where | What it does |
|---|---|---|
| K/V source | `src/dsv41/ds4_model.cu:1106-1125` (`struct Src`) | per source: `ckv` (compressed K/V rows, FP4) and `ik` (index keys, FP4p) per device, `ckv_other`/`ik_other` per batch state |
| Source cap | `ds4_model.cu:3694` | `cap = (max_context + ratio - 1) / ratio + 1` rows, whole, at load |
| Allocation | `ds4_model.cu:3936-4025` | `dalloc` into the card's cache account (`&d.caches`), or pinned host (`hmap`) when `kv_host == 1` |
| Host K/V | `ds4_model.cu:3997-3999`, `:4031-4033`; `ds4_model.hpp:1688-1693` | `STRATA_KV_HOST`: unset means on above 131,072 context; the start line prints "K/V streaming: the compressed K/V rows in RAM" |
| Window ring | `ds4_model.cu:7268-7270`; `win_rb` `:6130` | 128 rows per layer (`g.win`), a fixed size, not a function of the context |
| Compressor groups | `ds4_model.hpp:1049`, `:1052` | `c_kv`, `c_score`: ratio x head_dim floats, per layer with a compressor (also swapped per batch state) |
| Row formats | `src/dsv41/ds4_kernels.cuh:20-35`; `ds4_model.cu:6130-6132` | window FP8 (528 B a row at hd 512), compressed FP4 (288 B at hd 512), index keys FP4p (80 B at 128) |
| State cells | `ds4_model.hpp:1427-1431` | `state_cells(s)`: the main state holds `max_context`; batch slots hold `batch_context` |
| Expert budget | `ds4_model.cu:7501` (`place_experts`), `:7674` | experts get `(free - reserve - uma_extra) x vram_experts`; `load()` (`:3421`) allocates the K/V (`:3936-4025`) before `place_experts` is called (`:4379`), so the whole K/V is taken out of the expert budget |
| Expert arrays | `ds4_model.cu:7784` | one `cudaMalloc` per layer of `n_slots x unit`; `vram_tab` holds absolute slot pointers |
| Lend arena | `ds4_model.hpp:2006-2031`; `ds4_model.cu:4278`, `:6371-6404`, `:9689` | DS4_LEND: the chunked prompt pass's buffers in one arena; experts lent into it between passes, reclaimed before a pass (time sharing, whole arena) |
| VRAM ring | `ds4_model.hpp:1832`; `DS4_RING` | guessed experts copied into ring slots (its own buffer) |
| Learned reserve | `ds4_model.cu:5517-5600`, `:3747`, `:7674` | `<pack>/vram-reserve.txt`: the free VRAM kept off the experts, learned from the load's lowest free mark |
| Batch slots | `ds4_model.cu:4013-4023`; `ds4_main.cpp:525-531`, `:2527`; `ds4_model.hpp:37` | two `--batch 2` states, each a `batch_context` of K/V (card or RAM); the start line prints `batch_cells` |
| Conversations and park | `ds4_main.cpp:1052-1080`, `:622`; `ds4_slotmeta.hpp`; `docs/ROLLBACK-ds.md:38`; `docs/BATCH-ds-stage4.md:65` | slot save and restore read the rows by position and check `max_context`; the compressed K/V is append-only and positional; a park copies each source's compressed rows |
| Context limit | `ds4_main.cpp:1421-1423`, `:1651`, `:1770-1782`; `:533` (READY) | a request is refused above `max_context` (the READY line prints it) |
| Server | `serve/server.py:1185`, `:3542`, `:3592-3601` | `--max-context` read from the args; `batch_context_args` maps `"parallel_context"` to `--batch-context` (the pattern used for the new key) |
| Measured | `docs/HOTROD-DSV41-PORT.md` ~line 23 and ~31 | 270 of 15,360 experts on the card (2.65 GB) beside 6.2 GB of dense weights; K/V streaming at 32K 4.82 tok/s against 5.2-5.3 on the card |

## What differs, and what does not fit

1. **The K/V is small.** Per token, a ratio-4 source with index keys costs 288/4 + 80/4 = 92 B, and a ratio-128 source 288/128 =
   2.25 B. Qwen's full-attention K/V is about 3.35 GiB at 262K; DeepSeek's (computed below) is about 0.49 GB.
2. **Growing pays little at the default context.** At 32K the K/V is about 62 MB, so a start at 4096 cells returns about 5
   expert slots (2% of the 270 the measured card holds). The saving is real only at long context (131K: about 24 slots; 262K:
   about 49, +18% of those 270).
3. **The give-back is the hard part.** Qwen's K/V and expert cache share one VMM range, so a chunk moves between them without
   moving an address. DeepSeek's expert arrays are separate per-layer blocks with absolute pointers in `vram_tab`, and the ring
   and the lend arena keep their own copies of those pointers. Growing would mean a quiet-point re-allocation of each layer's
   array, repointing `vram_tab`, `card_n` and the cache's slot ownership (`ds4_model.hpp:1677-1678`, `:2040-2060`), and
   checking the ring, the lend arena and the stand-ins against the new slots. That is the expert cache's core, not an
   addition to it, and it cannot be tested here.
4. **K/V pointers are not the blocker.** There are no CUDA graphs, so the K/V could be re-allocated with a copy at a quiet point.
   Qwen needed VMM only to keep addresses fixed under captured graphs.
5. **The lend arena is a precedent for time sharing, not for growth.** It hands whole experts to the prompt pass's buffers and
   takes them back, all or nothing; K/V growth needs chunk-granular space sharing.
6. **Host K/V (`STRATA_KV_HOST`) already covers the long-context case** that Qwen's streaming does. With it on (default above
   131K), the card holds no compressed K/V, so there is nothing to give back; the report says so.
7. **Batch slots.** Their K/V is sized by `batch_context` and is separate. A growth would apply to the main state only; the
   report counts the main state only.
8. **Save and restore need no change.** The rows are positional and checked against `max_context`; a grow does not change what a
   slot holds.

## Computed numbers

Model constants: head_dim 512 (`docs/ROLLBACK-ds.md:51`), index_head_dim 128 (ASSUMED: not in the tree; the engine reads it
from the pack's config and prints it), 128-row window, 40 trunk layers (`docs/HOTROD-DSV41-PORT.md`: 15,360 = 40 x 384 experts).
Sources: ASSUMED 20 ratio-4 sources with an indexer and 20 ratio-128 sources without (the real list is `kv_source_layer_ids` and
`compress_ratios` in the pack; the start line prints the exact sum, see "Log lines").

| Context | K/V cells | Card K/V (computed) | At a 4096-cell start | Returned | Expert slots returned (9.8 MB) |
|---|---|---|---|---|---|
| 32,768 | 32,768 | 61.8 MB | 7.7 MB | 54 MB | 5 |
| 131,072 | 131,072 | 247 MB | 7.7 MB | 239 MB | 24 |
| 262,144 | 262,144 | 494 MB | 7.7 MB | 487 MB | 49 |

Formulas: ratio-4 source with index keys = (cells/4 + 1) x 368 B; ratio-128 source = (cells/128 + 1) x 288 B; 20 of each.
Qwen for comparison: 0.46 GiB (32K), 1.68 GiB (131K), 3.35 GiB (262K, int8).
The expert slot is 2.65 GB / 270 = 9.8 MB (`docs/HOTROD-DSV41-PORT.md`, the measured card; a card with more memory holds more experts
and the K/V is the same, so the slots returned are fewer in proportion).

## What was built

- `src/dsv41/ds4_kvgrow.hpp`: the formulas as pure functions (`source_rows`, `card_bytes`, `start_cells`, `target_cells`,
  `grow_bytes`, `slots_for`, `plan`). No GPU.
- `tests/dsv41/kvgrow_arith_test.cpp`: CPU-only checks of those functions, against the numbers above. Not compiled by hand
  (the build rule names one target); it is a standalone program like the other files in `tests/dsv41`.
- Options: `src/dsv41/ds4_model.hpp:41-45` (`kv_grow`, `kv_grow_init` 4096, `kv_grow_step` 8192, `kv_grow_floor` 128).
- Flags and env: `src/dsv41/ds4_main.cpp:2417-2418` (`--kv-grow`, `--no-kv-grow`), `:2536-2539` (`STRATA_KV_GROW`,
  `_INIT`, `_STEP`, `_FLOOR`), usage line in `usage()`.
- The start-line report: `src/dsv41/ds4_model.cu:6138-6164` (`kv_grow_report`, a member of the engine), called at `:4035` in
  `load()` after the K/V is allocated; the include is at `:38`.

## Step 1 (built): device 0's expert arrays in one VMM range

With `--kv-grow` (and not `--no-kv-grow` / `STRATA_KV_GROW=0`), device 0's resident expert arrays are one VMM range (the
"arena") instead of one `cudaMalloc` per layer. Nothing else changes: the arrays are at base + offset, every pointer is still
absolute, so `vram_tab`, `card_n`, the ring and the lend arena see the same addresses as before.

- VMM: `src/core/vmm.cpp` is compiled into `strata-dsv41` (CUDA only; `CMakeLists.txt` near `:900`, skipped on Windows HIP where
  `strata_core` already carries it). The DeepSeek tree's `vmm.cpp` has a HIP branch the Qwen tree lacks; the CUDA part is the same.
- Layout: `src/dsv41/ds4_kvgrow.hpp` `arena_layout` (each array on a 256-byte boundary, the cudaMalloc alignment).
  CPU test: `tests/dsv41/kvgrow_arith_test.cpp` (the "arena" checks).
- Engine: the include `src/dsv41/ds4_model.cu:39`; the field `Dev::xvmm` `:861`; the pre-pass that sizes the arena in the loop's
  own order and reserves/maps it `:7799-7832` (the message "device 0's N expert arrays in one VMM range", or "no VMM range on this
  card" when it falls back); the per-array choice `:7858-7866` (arena offset, or the old `cudaMalloc` with `d.allocs`).
- Free: `Impl::~Impl` resets `Dev::xvmm` (the chunks are unmapped and freed through `VmmRange::release`, not `cudaFree`) at
  `:2665`, before the per-device `d.allocs` are freed. The arena is never in `d.allocs`, so the load rollback (`:4301`, which only
  frees the chunk buffers) never sees it.
- Gate: `--kv-grow`, one or more devices (the arena is device 0's only), VMM on the card. Without VMM, or without the flag, the
  allocation is the old one.
- Not in step 1: no chunk is given back to the K/V. Step 2 below.
- `serve/server.py:3605-3615` (`kv_grow_args`), called at `:3543` in `engine_args`; tests `serve/test_parallel.py:251-265`.

## Log lines

With the flag (report only, nothing else changes):

- `ds4: kv-grow (report only): the card's K/V at 262144 cells is 494.2 MB in 40 sources; a start at 4096 cells (step 8192, floor
  128, not used yet) would hold 7.7 MB and return 486.5 MB = 49 expert slots of 9.8 MB. Growing is not built: the K/V stays
  whole on the card`. The figures here are this document's computed sample (ASSUMED sources, see above); the engine prints
  its own, from `kvgrow::plan` over its real `srcs`, with the same wording.
- With host K/V: `ds4: kv-grow (report only): the K/V is in RAM (STRATA_KV_HOST): nothing on the card to return.`

Without the flag: no new line.

## Live tests to run (when allowed; not run here)

1. Baseline: a DeepSeek start with the defaults; the start lines and the READY line must be as before (no `kv-grow` line).
2. `--kv-grow` at 32K and at 262K (`--max-context 262144`): the report line must show the computed bytes and slots; the
   decode speed must match the baseline (the report does not change the engine).
3. Check the arithmetic against the engine's own numbers: the sum of `cap x row` over `Src` (the K/V allocated line) equals the
   report's "card's K/V". A mismatch is a bug in `ds4_kvgrow.hpp` or in the sources list.
4. `python3 -B -m unittest serve.test_parallel` (the `kv_grow` key) and the full server set.

## Next (what growth would need)

1. Give the resident experts a slot give-back: a quiet-point re-allocation per layer with the kept slots copied and `vram_tab`,
   `card_n` and the ring's bookkeeping repointed (behind the flag, default off).
2. K/V pools in one VMM-free arena with a chunk-granular copy on grow (no CUDA graphs, so no VMM needed for stability).
3. Settling as Qwen does: `kvg_ensure` before each prompt, decode step and restore, `kvg_trim` after a short request, the
   `floor`, the `hold` for parked conversations, and the report lines.
4. Only then a measured run at 131K and 262K against the card K/V and the report's slots.
