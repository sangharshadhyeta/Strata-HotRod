# --kv-grow for DeepSeek: the map, the verdict, what is built

**Status (5 Dec 2026): built and ON by default** (`--no-kv-grow`, `STRATA_KV_GROW=0` or `"kv_grow": false` turn it off; it
turns itself off with `--batch`, two cards, or the K/V in RAM). The device expert arrays now live in one VMM range that the
K/V takes chunks from, so the obstacle described under "Verdict" is solved. One live run with `STRATA_KV_GROW_CHECK=1`: 303
experts on the card against 287, three self-checks ok, correct answers. Its decode speed gain has not been measured
properly. A first run with it on by default failed a long prompt ("the expert cache's swaps did not finish in 10 s": the wait
for a quiet point never collected the finished swaps); fixed, and the same run then grew to 24576 cells, trimmed back and
answered correctly. The sections below are the analysis written before it was built.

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

## Step 2 (built, compiled, NOT run): the K/V on VMM ranges, the expert arena gives chunks

Status: the engine compiles (`strata-dsv41`, CUDA, build script, 0 errors). The CPU tests pass
(`tests/dsv41/kvgrow_move_test.cpp`, `kvgrow_arith_test.cpp`). Nothing has run on a GPU: no engine start, no request, no
8095. Every line below is untested on a card. The first live run decides whether this is right.

### What it does (with `--kv-grow` only; without it the code paths are the old ones)

- **K/V.** The main state's `Src::ckv[0]` and `Src::ik[0]` are VMM ranges (`KvgRng`), reserved at `cap x row` bytes, with
  the start cells' rows mapped (`STRATA_KV_GROW_INIT`, default 4096; the flag set has no such option). The load loop: `ds4_model.cu:4043` (ckv) and `:4048` (ik), the
  allocator `kvg_src_alloc` at `:6230`. The rest of the K/V is never allocated until a grow maps it.
- **Quiet points.** `kvg_ensure(cells)` runs before `Model::step` (`ds4_model.cu:18145`), `Model::feed` (`:18155`),
  `draft` (`:18216`), `verify` (`:18221`) and `slot_load` (`:18247`). It maps the rows of the cells asked for (clamped to the
  context), rounded up to `--kv-grow-step` (8192). `kvg_trim_end` runs at `Model::request_end` (`:18255`): the K/V keeps the
  position (at least the start) and gives the rest back. `STRATA_KV_GROW_HOLD=1` keeps it.
- **Quiesce** (`kvg_quiesce`, `:6261`): `ring_drain(true)` if the ring is on, `lend_reclaim()` if the lend arena is on, wait
  until `sw_inflight == 0` (10 s limit, then refuse), `cudaDeviceSynchronize` on every device.
- **Grow** (`kvg_resize`, `:6474`, with the arena on): the layers' kept slots drop to the cut (the arena's top chunks);
  per layer `plan_cut` (`src/dsv41/ds4_kvgrow_move.hpp`) decides: the hottest removed expert moves into a free kept slot,
  else into the slot of a colder kept expert (that one leaves), else it leaves; the spare slot is kept empty. Evictions
  (`kvg_evict`, `:6315`): the slot's blob goes to host parts (the swap-out path's conversion, `blob_to_part`), or for a
  file-backed pack the expert's parts are its file's. Moves (`kvg_move`, `:6350`): device to device. Then the top chunks
  are unmapped into a pool and mapped into the K/V ranges. Refused before any change if the kept slots would fall below
  `--kv-grow-floor` (128).
- **Trim** (`kvg_resize`): the K/V unmaps the chunks above the need into the pool; the arena maps them back from the pool;
  the layers' slots return (`kvg_fill`, `:6368`: the hottest non-resident experts whose table entry is zero fill the new
  empty slots; host parts are freed to `kvg_free_areas`).
- **Without the arena** (`kvg_on` false: no arena, GGUF in-place experts, or the cache off), the K/V grows from new memory
  and gives chunks back to the driver. The arena does nothing then.
- **Cross-swap and slot share** (`DS4_CROSS_SWAP`, `DS4_SLOT_SHARE`) are off while `kvg_on`: their slots are other layers'
  arena slots (`store_watch`, `xs_cross_req` / `xs_share_req`, `ds4_model.cu:11467-11468`). Both are default-on features,
  so with `--kv-grow` they are off; the start line does not say so, this note does.
- **Check** `STRATA_KV_GROW_CHECK=1` (`kvg_check_tables`, `:6425`): after every grow and trim, every device table entry of
  the arena is read back; an entry that points into an unmapped arena chunk, an arena entry that is not its slot, or a
  resident expert without its slot's address prints `ds4 kv-grow CHECK FAILED` (the run goes on; `kvg_check_failed` is set).
  A clean change prints `CHECK ok`.

### Gate

| Condition | K/V on VMM (grow maps) | Arena gives chunks (`kvg_on`) |
|---|---|---|
| `--kv-grow` (or `STRATA_KV_GROW=1`) | required | required |
| one GPU | required (`devs.size() == 1`) | required |
| `--batch` 0 | required (batch slots keep their own K/V) | required |
| K/V in RAM (`STRATA_KV_HOST`) | off (nothing on the card to give) | off |
| VMM on the card | required (`vmm_available()`) | required |
| expert cache on | not needed | required (the spare slot and the swaps) |
| GGUF in-place experts (`kFmtMXFP4`) | not needed | off (their slots are read through the file by another path, not changed here) |
| arena exists | not needed | required (no device-0 expert = no arena) |

Two GPUs: the whole K/V stays as before (the arena is device 0's; a second device's K/V and experts are not changed). The
start line says which reason applies: `ds4: kv-grow: off, the K/V is whole (...)` or `ds4: kv-grow: the K/V maps ...; a
grow takes ...` or `... a grow takes new chunks: the arena gives none (...)`.

### Consumers of an expert slot's pointer (checked; file:line in `src/dsv41/ds4_model.cu`, lines as built)

An evicted slot's address is read or written by these, in this order of risk:

1. **Device table `vram_tab`** (the routing and the kernels read it on the card):
   - written by evict, move and fill: `kvg_put` `:6287`;
   - route readers: `route_publish(... l.vram_tab ...)` `:17569`; the masked pick `route_mask_of` `:5332`;
   - cache swaps: `:12048-12049`, `:11803`; ring: `:12478`, `:12498`, `:12645`; lend: `:13304`, `:13334`; placement `:8453`.
   All changes are made at a quiet point (after `kvg_quiesce`), so no kernel runs against a half-written table.
2. **Host parts** (`l.hh`, `l.host`) of a non-resident expert: written by `kvg_evict` `:6315-6345` and freed by `kvg_fill`
   `:6368`; read by the cache's swap-in `parts_to_blob(l, l.hh[sw.in], ...)` `:11060`, `:11163` and by the host lane.
3. **Views** `l.vm[e]` (MXFP4 / nm==1 kernels): set by `set_vm` `:7952` (callers `:8444`, `:11797`, `:12027`, `kvg_move`
   `:6362`, `kvg_fill` `:6391`); cleared by `kvg_evict` `:6342`; read by the routed path `layer_ffn` `:17829`, `:17840`.
4. **`slot_addr`** `:2756` (the one place a slot index becomes an address): the cache's copies `:11065`, `:11068`,
   `:11122`, `:11200`, `:11211`, `:11226`, `:11237`; ring and lend values `:12587`, `:12613`. All run only in the cache
   thread between quiet points.
5. **Direct `vram_base` + slot offset**: flow `flow_layer` `:7595`; step's `run_set` `:15583`, `:15586` (it reads slots
   `< n_slots` at call time, so a shrunk count is respected); load-time copies `:8381`, `:8509`, `:8919`; group swap
   copies `:11083`, `:11091`, `:11127`; the kvg copies `:6325`, `:6355`, `:6379`.
6. **`card_n`** (the buckets of the stand-ins and the cache): `:6090`, `:6139`; changed by `kvg_evict` `:6344`, `kvg_fill`
   `:6392`, and the ring and lend paths `:12015`, `:12538`, `:12593`, `:12617`, `:13292`, `:13336`.
7. **Spare and counts**: `spare_vram`, `n_slots`, `n_vram` set by the grow (`:6538`, `:6612`); read by placement's spare
   rule `:8352`, `:8355`, the host-part sizing `:8423`, `:8436`, the cache's spare `:11270`, `:12075`, `:12123`.
8. **Virtual slot map** `vs_pin` (the prompt chunks' slot-or-host index): recomputed from `slot` and `n_slots` at `:15607`.
9. **Cross-swap `xptr`** `:11728-11776`: gated off with the flag (see above).
10. **Lend arena** and **ring buffer**: separate allocations (`lend_base`, `ring_buf`); they hold copies, not expert slots,
    so no pointer into the expert arena. Their table entries are set only for non-resident experts (the refill skips any
    expert whose table entry is non-zero, so a ring or lend copy is never overwritten).
11. **GGUF debug dump** `:17137` (`DS4_DBG_SLOTS`, GGUF only): off with the flag.

### Log lines

- `ds4: kv-grow: the K/V maps N of M cells in K VMM ranges (start S, step T); <arena note or no-arena reason>` (at load).
- `ds4: kv-grow: K/V grown|trimmed to C cells (n chunks from the arena|from new memory); experts evicted E, moved V, refilled R; arena A of B chunks`.
- `ds4 kv-grow CHECK ok (grow|trim)` or `ds4 kv-grow CHECK FAILED (...)` with up to 8 entries named.
- Errors: `ds4: kv-grow: ...` (the feed or step returns an error; the request is refused).

### Live tests, in order of risk (none run)

1. **Kernels reading past the mapped rows.** The K/V is mapped only up to the cells asked for (rounded up to 8192). A kernel
   that reads a row beyond that (a full-cap scan, a prefetch) would fault. The first run with `--kv-grow` at a long context
   must complete without an illegal-address error; `compute-sanitizer` on a short run is the check.
2. **Evict, move and refill correctness.** A decode with `STRATA_KV_GROW_CHECK=1` at a 262K context: grows, the CHECK lines,
   and the output equal to a run without the flag for the same prompt (greedy).
3. **The trim and refill cycle** across requests (two requests, the second after a trim): the arena's refill and the
   `card_n` must return to the start counts.
4. **The quiesce** with ring and lend on (the serving configuration): no hang, the 10 s limit not hit.
5. **The cache's swaps after a grow**: the swap counters keep moving, no `BYTE MISMATCH` (`DS4_CHECK_SWAPS=1`).
6. **Speed**: only after 1-5 pass; the gain at 32K is about 5 slots (see the table above), so a speed claim needs 131K and 262K.

### Left out, with the reason

- **Qwen's `hold` option for parked conversations** (only the env default is built): a parked conversation's K/V is
  trimmed at its request's end like any other; `STRATA_KV_GROW_HOLD=1` keeps it whole. Not tested with `slot_save`/`slot_load`
  across a trim.
- **Batch slots** (`--batch`): their K/V is not grown (the gate). **Two GPUs**: not grown (the gate).
- **Stand-in and cache learning after a refill**: the learners read `heat` and `card_n`; the refill keeps `heat` and
  recomputes `card_n` by the same counts, but no learner was run after a grow.
- **Performance**: no measurement (no run was allowed).
- **Qwen's chunk-learner and KV-refresh items** (queued elsewhere): not part of this change.

## Step 3 (built, CPU-tested, NOT run): the first live crash and the in-place experts

Supersedes the "GGUF in-place experts" row of the gate table above: those experts are now in the arena too.

### The first live crash (`--max-context 131072 --kv-grow`, no `--batch`, an ~11,000-token prompt)

- **Cause: a pass with no ensure.** Without `--batch`, the server's piece is `feed_unit()` = `max(chunk, max_context)`
  (`ds4_model.cu`, `Model::feed_unit`; `ds4_main.cpp:1510`), so the whole prompt is one piece, and its last piece goes to
  `Model::feed_mark` (`ds4_main.cpp:1607`). `feed_mark` called `forward_chunks` and `feed_windows` with no `kvg_ensure`
  (it is now at `ds4_model.cu` `Model::feed_mark`, first lines). Nothing grew the K/V, so no "K/V grown" line was printed.
- **Why the fault came at ~7,300 cells, not at 4,096.** The start maps one 2 MiB chunk per range. Rows per chunk: 2 MiB / 288 B
  = 7,281 compressed rows, so a ratio-1 range holds 7,280 cells (`ds4_kvgrow.hpp` `cells_mapped`). The card K/V in the log
  (120.6 MB at 131,072 cells, 4 sources, index keys on all) is reproduced only with Σ 1/ratio = 2.5, which needs a ratio-1
  source (two ratio-1 and two ratio-4, or one ratio-1 and three ratio-2). This is an inference from the sizes: the start line
  now prints each range's ratio and the cells its first chunk holds, so the next run confirms it.
- The arithmetic of the crash: the chunked pass wrote compressed rows to cell 11,000 with cells 7,281+ unmapped, and the
  attention and index reads are position-bounded (`index_score` `nlast = (pa + na) / R`, `ds4_model.cu` ~15284), so the
  write is the fault.

### Every K/V path, and where it ensures the cells (file:line, `ds4_model.cu` unless said)

| Path | Entry (writes or reads) | Ensure or assertion before the touch |
|---|---|---|
| decode step | `Model::step` 18239 -> `Impl::step` -> `forward` | `kvg_ensure(pos+1)` in `Model::step`; `forward` asserts `pos+T` |
| feed (prompt pieces, windows, chunked pass, lend, vision images) | `Model::feed` -> `forward_chunks` / `feed_windows` -> `forward` | `kvg_ensure(pos+n)` in `Model::feed`; `forward_chunks` asserts `pos+n` at entry; `forward` asserts `pos+T` |
| **final piece with the prompt's end** | `Model::feed_mark` (`ds4_main.cpp:1607`, `:1603-1605` with `last_window`) | **was missing; now `kvg_ensure(pos+n)` first** |
| chunk windows of a chunked pass | `forward_chunks` -> `run_dev_chunks` / `flow_layer` (writes `fc.pdst`, `sr.ckv`, `sr.ik`, the copies at ~15934-15942 and ~17081-17089) | covered by the entry ensure of the pass (`forward_chunks` asserts `pos+n`) |
| window plans and prompt prefetch | `plan_window` 16698-ish, `copy_ahead` 7213, `read_ahead` 7178 | expert and window rows only: no K/V row is read or written there (grep: no `ckv`/`ik` in those ranges) |
| drafter block | `Model::draft` 18226 -> `draft_` -> `layer(MTP)` | `kvg_ensure(pos + 2*kWin)` in `Model::draft`; `draft_` asserts `p0+T` (`ds4_model.cu` `draft_`) |
| drafter seed | `seed_drafter` (verify, forward, `forward_chunks`) | `seed_drafter` asserts `p0+n`; every caller's position is inside an ensured pass |
| verify | `Model::verify` 18232 -> `forward(T)` | `kvg_ensure(pos + d.size() + 1)` in `Model::verify`; `forward` asserts |
| step_rows (batch rows) | `Model::step_rows` | **was missing; now refused with `ds4 kv-grow ASSERT` when the main state is mapped** (the gate needs `--batch 0`, so it cannot run with the flag) |
| slot save | `slot_save` (reads `pos/ratio` rows per source, ~9896) | **asserts `pos`** (`kvg_pass_ok`), after the existing checks |
| slot load (kept conversations, parked slots) | `Model::slot_load` 18259 -> `slot_load` (writes `n_pos/ratio` rows) | `kvg_ensure(n_pos)` in `Model::slot_load`; the trim at request end keeps `>= pos` |
| restore (checkpoint, parked) | `Model::restore` (moves `conv.pos` back; no K/V write) | **now `kvg_ensure(pos)` after the restore** (a restore past the mapped cells grows, it does not fail) |
| rollback checkpoints and rewind | `checkpoint` 9623, `rollback_point` 9757, `rollback_rewind` 9786, `rollback` 14130, `check_apply` 9694 | no K/V row is copied or written there (the compressed rows are written again by the next pass; grep: no `ckv` in those ranges) |
| request end (trim) | `Model::request_end` -> `kvg_trim_end` | keeps `target(pos)`, so every later read or write is below the mapped cells |
| KV refresh (`DS4_KV_REFRESH`, `ds4_main.cpp:2013-2058`) | `restore(total)` then `feed(gen, n_ref)` | the two entries above (restore, feed) |
| vision | `encode_image` (10281), `eg_issue` (10355) | no K/V row: the picture rows are embeddings that the feed above writes through its positions |
| lend and ring | `lend_request` 13183, `lend_reclaim` 13282, ring `ring_request` | expert slots and their own buffers, not K/V; the grow quiesces both (`kvg_quiesce`) |

The assertion is `Impl::kvg_pass_ok(end, what, err)`: a pass that would touch cells past the mapped ones returns an error
and prints `ds4 kv-grow ASSERT: <what> would touch K/V cell N but only M are mapped`, before anything is launched.

### In-place experts (GGUF, MXFP4): what blocked the give-back, and what changed

- **The blocker was the gate, `kvg_setup` (was `ds4_model.cu:6225`).** It refused any layer with `lay.fmt == kFmtMXFP4`
  ("GGUF in-place experts"). The arena does hold those layers' arrays (`ds4_model.cu:8381`, `in_arena = true`).
- **Behind the gate, two helpers were written for the blob layout only.** `kvg_evict` copied the slot's blob to host parts
  (`blob_to_part`) and `kvg_fill` built the blob from parts (`parts_to_blob`); neither is right for the MXFP4 views
  (`mx_mat`). `kvg_candidates` also skipped every in-place expert (it needs a host part or a file mapping, and an in-place
  expert has neither), so a trim could never refill those slots.
- **What is done now, mirroring the cache's own MXFP4 paths.** Evict: no copy (the file has the matrices, as the cache's
  swap-out at `ds4_model.cu` ~12041-12044 and `:11066`), table entry to 0, the view cleared, `host = mx_mat(l, e, 0)`, the slot
  removed; the CPU lane then reads the expert from its mapping (`cpu_experts_mx` uses `mx_mat`). Fill: `read_mx_file` into a
  blob, copy to the slot, `set_vm`, `host` cleared (as the swap-in at ~11173 and ~11205). Candidates include in-place experts.
  `kvg_move` is byte-for-byte and was already right; `set_vm` already has the MXFP4 branch.
- **Still refused:** a layer with more than one member (`nm != 1`), with the reason in the start line.
- **The CHECK covers it:** with `STRATA_KV_GROW_CHECK=1`, `kvg_check_tables` reads every resident in-place slot back and
  compares its three matrices with the file (`read_mx_file`; the blob padding is not compared).
- **Cost:** the CHECK's byte compare reads the whole arena (2.45 GB on the measured card) after each grow and trim. Use it on
  the test run only.

### Log lines to expect (new in this step)

- Start: `ds4: kv-grow: the K/V maps 4096 of 131072 cells in 8 VMM ranges (start 4096, step 8192); first chunk per range:
  (ratio R, row B B: cells < C) ...; a grow takes the expert arena's top chunks ...`. With the pack used on 5 Dec the
  ratio-1 ranges should read `cells < 7280`.
- Grow: `ds4: kv-grow: K/V grown to 16384 cells (N chunks from the arena|from new memory); experts evicted E, moved V, refilled R; arena A of B chunks`.
- Refusal of a pass: `ds4 kv-grow ASSERT: <path> would touch K/V cell N but only M are mapped; ...` (must not appear in a healthy run).
- CHECK: `ds4 kv-grow CHECK ok (grow|trim)`, or `CHECK FAILED` with the entries (an in-place slot is named as
  `a resident slot whose bytes are not the file's matrices`).

### Tests run here (no GPU, no engine)

- `tests/dsv41/kvgrow_arith_test.cpp` (adds `covers`, `cells_mapped`) and `tests/dsv41/kvgrow_move_test.cpp`: host g++ -std=c++17, both pass.
- The CUDA build (`strata-dsv41`, `build_tree.sh`): see the report.

### Live tests to run (not run here)

1. The 11,000-token prompt at `--max-context 131072 --kv-grow`: the grow line must appear before the first prompt piece
   (16384 cells), no fatal error, the answer as the run without `--kv-grow` (greedy).
2. The same with `STRATA_KV_GROW_CHECK=1`: every grow and trim prints `CHECK ok`.
3. A short request after the long one: a trim line, the arena's refills, the in-place slots back to their start counts.
4. A parked conversation (slot save then load) across a trim: no ASSERT line.
5. Speed only after 1-4 pass.
