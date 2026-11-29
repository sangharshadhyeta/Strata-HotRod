# File-read speed features on the DeepSeek engine

Branch `ds-fr` (worktree `/home/Projects/Strata-ds-fr`). Source: the Qwen engine on main (`/home/Projects/Strata-edge0`, branch
`next`), commits `3fd9890cb`, `b3f6d2fad`, `aef850fa9`, `2ff83b676`, and the other rows of section 5 of
`docs/PORT-CANDIDATES-28NOV.md`. **Nothing here was compiled or run** (the lead builds and tests; port 8095 was not touched).

## What the DeepSeek engine already does (read first)

- Prompt reads: `Model::flow_push` / `flow_pump` (`src/dsv41/ds4_model.cu`, ~6420-6700) queue three parts (gate, up, down) of every
  streamed expert as `IoQueue::Job`s; the job lands in a pinned staging slot with `os::pread_direct` (O_DIRECT, aligned span, no bounce
  copy) and goes to the GPU by DMA. Experts in the RAM store or tier are memory copies, not reads.
- The queue (`IoQueue`, `src/dsv41/ds4_pool.hpp`) has two lanes: `q_` (demand) is always taken before `ql_` (guesses); guesses are
  capped (`DS4_IO_GUESS_MAX`, auto), ordered by deadline (`DS4_RA_ORDER`), optionally yield to demand (`DS4_RA_YIELD`). The threads are
  created once (`DS4_READERS`, default 8..32 = hardware threads) - no per-call thread creation.
- A read of a part is 4-5 MB (MXFP4 gate/up/down of one expert), one request each; the only rounding is the 4 KiB alignment of its two ends.
- Failed or short unbuffered reads already fall back to a buffered `pread_par`, and a job that fails both sets `bad`; `flow_pump` then
  errors the request (`ds4_model.cu` "reading layer .. failed") and `ExpertStore::finish` frees the slot. No slot is ever used half written.

## What this branch adds

| Piece | Where | Default |
|---|---|---|
| Read counters in `IoQueue`: unbuffered reads, bytes asked vs bytes the drive delivered (the 4 KiB rounding), unbuffered tries that failed and were read buffered, buffered (page cache / no handle), memory copies, failed reads, demand reads that went ahead of a waiting guess, interrupted reads repeated | `ds4_pool.hpp` `IoQueue::Counts`, `counts()`, `delta_line()`, `count_direct()`, loop ~340-385 | always counted (relaxed atomics, one add per read) |
| One stderr line per prompt (after `ds4 prompt stream`) and one per 1024 unbuffered reads of any queue (prompt queue per device, the RAM store's queue) | `ds4_model.cu` ~15352 (per request), `ds4_pool.hpp` `count_direct` (every 1024) | on; `DS4_IO_STATS=0` off |
| EINTR retry in `os::pread_direct` / `os::pread_par` (Linux): a signal that ends a pread before it read anything repeats the same read; counted | `ds4_os.hpp` ~114, ~160-170, ~243-250 | on (it only changes a case that used to fail) |
| `DS4_IO_CPUS=free`: the read threads (prompt queue per device, RAM store's queue) move to the CPUs the process may use that the CPU lane's pinned workers and the host core do not hold | `ds4_model.cu` `io_place` / `io_lane_cpus` (~8577-8600, make_pools ~8621/8634), `ds4_store.hpp` `place_io`, `ds4_os.hpp` `allowed_cpus`, `pin_thread_set`, `ds4_pool.hpp` `io_free_cpus`, `IoQueue::place` | **off** (opt-in) |
| `DS4_IO_SELFTEST=1` (=2 ends the process): direct_span, `io_free_cpus`, `IoQueue` byte-for-byte reads on a scratch file (unaligned, one page, ending at EOF, exact and not exact, past EOF must fail), counters, demand-ahead-of-guess; PASS / FAIL line | `src/dsv41/ds4_io_selftest.hpp`, hooked in `ds4_main.cpp` ~1484 | off |

With `DS4_IO_STATS=0` and `DS4_IO_CPUS` unset the only differences from before are the atomic adds (a few ns a read, a 4.5 MB read takes ~1.3 ms) and the EINTR retry.
The read branches in `IoQueue::loop` evaluate the same conditions in the same order (the page-cache probe `os::resident` is still called once per job, only
for a job with a direct handle and a mapping) and move the same bytes into the same places.

## The four requested features

| Feature (main commit) | Main's default and evidence | Verdict on DeepSeek | Why |
|---|---|---|---|
| (a) demand-first reads: `STRATA_IO_DEMAND_FIRST` (3fd9890cb, b3f6d2fad) | opt-in. b3f6d2fad: "19 Oct A/B: no gain - the decode waits the same read either way; kept opt-in". | **DeepSeek already has it** | `ds4_pool.hpp`: two lanes `q_` (demand) before `ql_` (guesses) in `IoQueue::loop` (~307-330); `push(.., low)`; `DS4_IO_GUESS_MAX` auto cap keeps a thread free for demand; `DS4_RA_ORDER` / `DS4_RA_YIELD` (S13, `docs/S13-ds.md`). What is new: the `jumped` counter shows how often a demand read went ahead of a waiting guess. |
| (a) `STRATA_FILL_POOL`: persistent fill helpers (3fd9890cb) | opt-in; only timers, no gain recorded. | **DeepSeek already has it** | `IoQueue` threads are created once in its constructor; the readers `Pool` is created once (`ds4_model.cu` ~4129). Nothing is created per call. |
| (b) direct read merge gap: `STRATA_DIRECT_MERGE_GAP_KIB` (aef850fa9) | opt-in, default 0 (touching reads merge only); no measurement in the commit; `docs/perf-ideas.md` row 28 on main lists it as "next". | **Skipped (not applicable as built); counters added instead** | Main's merge saves requests when many small windows of a mapped file lie close together. DeepSeek reads each part whole: 4-5 MB per request, far above the size where a Gen3 NVMe stops gaining from larger requests, and bytes between two experts' parts are other experts' bytes, so merging can only read more, never less. The only waste is the 4 KiB rounding of each end: at most 8 KiB per 4.5 MB (<= 0.18%, mean ~0.09%). Staging slots are per item with their own alignment slack, so a merged read would need a bounce buffer and a scatter copy (CPU work on the path the drive is the floor of). The new counters (`asked` vs `span`) show the real number on the drive; if it were not ~0.1% the merge would be worth building. |
| (c) prompt copy threads leave the host's CPU (2ff83b676) | on (no switch; `STRATA_AUX_STAGER=0` restores). Commit message gives no measurement. | **Not applicable as stated; an opt-in analogue was added: `DS4_IO_CPUS=free`** | The Qwen bug: with `--aux-cpus off` the copy threads inherited the host's single CPU. DeepSeek never pins the thread that creates the readers (only the lane's workers, `ds4_pool.hpp` `Pool` with a cpu list, and the service thread, `ds4_model.cu` ~4194, are pinned), so its read threads have every CPU. The analogous cost is different: the lane's workers spin (20 ms) on their pinned cores, and a read thread scheduled on one takes turns with a spinning thread for its copies (the RAM tier's, the layer cache's `keep` moves). No measurement says that matters; so it is opt-in, with a log line and counters. The second half of 2ff83b676 (the page-cache counter counts copy decisions only) concerns Qwen's `prompt_copies` probe; DeepSeek has no such probe (`os::resident` is called once per job and not counted). Not applicable. |

## Triage of the rest of section 5

"Level" says how far I checked: **code** = I read the DeepSeek code (file:line); **msg** = the main commit message and a grep of the DeepSeek tree only.

| Feature | Verdict | Evidence (DeepSeek) | Level |
|---|---|---|---|
| aux cpu copy threads | not applicable; opt-in analogue ported (above) | see above | code |
| budget with re-check off | skipped | quality, not a read. Doc section 4: DeepSeek keeps re-check on (4.6-6.3 vs 5.1-8.1 tok/s, 9 Nov), and the bug is "with re-check off", which does not happen here. | msg |
| calibration feature step | skipped | `tools/calibrate.py` here has no DeepSeek branch (grep `ds4`/`dsv41`: 0) and no feature step; DeepSeek's `calibrate_paths` (`ds4_model.cu` ~14684) measures path speeds only. A port needs a DeepSeek launcher in calibrate.py first (recommendation 4). | code |
| calibration opt-in switches measured on/off | skipped | same. Its design (opt-in switch kept only if on beats off by 3%) is exactly how `DS4_IO_CPUS` should be decided. | msg |
| calibration pcie share default | not applicable | Qwen's `PcieAuto` / `STRATA_PCIE_BALANCE`; DeepSeek has no pcie-frac. | msg |
| co-prefill | not applicable | needs `--batch` slots; the DeepSeek engine has no `--batch` (`docs/S15-ds.md`, `--batch-context` rejected). On main it is opt-in and "NOT yet run on the engine". | msg |
| demand-first file reads | already has | above | code |
| direct read merge gap | skipped, counters added | above | code |
| disk prompt cache | already has (opt-in) | `ds4_main.cpp` ~436-470 conversation slots: saved to `STRATA_DS4_SLOT_DIR` (default `<pack>/slots`), restored after a restart, LRU, size cap. Default **off** (`STRATA_DS4_SLOT_KEEP=1` turns it on). Main's 23.7 s -> 1.75 s (restart) is the same case. Recommendation 3. | code |
| drafter expert slots | skipped | doc section 4 sets drafter work aside; main kept it opt-in, "UNSURE on gain". | msg |
| drafter zero-copy misses | skipped | same. | msg |
| elastic k/v (`--kv-grow`) | skipped (recommend) | not a file read; DeepSeek's K/V is `max_context + 64` cells from the start (`ds4_model.cu` ~2976, 3212, per the review agent). Main: default on since 11 Oct, measured at 131k. Recommendation 5. | msg |
| gated shared-expert combine | not applicable | DeepSeek's shared expert has no gate (`moe(x)` = routed + shared, `ds4_model.cu` line 12); the fp-contract fix is for Qwen's `combine<GATED>`. | code |
| gpu look-ahead default (`STRATA_RING_GPU`) | already has the substance | the guessed layers' router gemv + route are queued on the device behind the shared expert and the host reads the guesses with the real picks (`ds4_model.cu` ~9569); the ring is `DS4_RING` (in use on this machine, `docs/FEATURES-deepseek.md`). The CUDA-graph-node form is Qwen's. | code |
| inkling dspark drafter | not applicable | Inkling is another model; DeepSeek has its own `--dspark` (`ds4_main.cpp` ~107). | msg |
| k/v streaming draft window | not applicable | needs K/V streaming (resident cells); DeepSeek has none (grep `kv_stream`: 0; `STRATA_KV_HOST` is whole-K/V host placement). Revisit with elastic K/V. | code |
| kept-rows swap counting | not applicable | main's own message: "built behind switches (unbuilt/untested so far)"; MTP swap budget, Qwen only. | msg |
| layer served stats (`STRATA_LAYER_STATS`) | skipped | opt-in diagnostic on main; DeepSeek has per-phase and per-layer lines (`ds4_model.cu` ~16594 `phases per layer call`). The new `DS4_IO_STATS` lines cover the read side. | msg |
| layer thresholds | covered elsewhere | quality: Q2/Q3 (`docs/Q2-Q3-ds.md`). Not re-checked. | msg |
| layer-major expert map | already has | prompt is layer-major by default (`kChunkedPromptDefault`, `ds4_model.cu` ~1244; `Chunk::lm`, `lc` layer cache ~991-1010: each expert read once per run, "again from the layer cache" in the prompt line). Main's commit is about borrowing the map's memory from a loan (Qwen allocator); DeepSeek's `lc` is sized from RAM. | code |
| learner exact-pick weight | skipped | quality; main: "a draw" (33.6/31.4 vs 31.2/35.9). | msg |
| learner save cadence | already has | learner report + save at most every 2 minutes (`ds4_model.cu` ~2343). | code |
| learner state writes | already has (mostly) | tmp + `os::replace_file` (`ds4_model.cu` ~13203, 16758, 16775). Short-file rejection on load not checked. | code |
| look-ahead edge skip | covered elsewhere | stand-in tuning per fingerprint = `ds4_standin_tune.hpp` (Q6, `docs/Q6-ds.md`). | msg |
| look-ahead promotion into ram tier | already has | the look-ahead's guesses are read into RAM store slots (`ExpertStore::prefetch`, `ds4_store.hpp` header; call at `ds4_model.cu` ~12307); the store is the tier. | code |
| look-ahead ring | already has | `DS4_RING`; rank 0-1 floor = Q5 (done). | code |
| mask test persisted state | partly | DS4_MASK=learn keeps its scores (`ml_init`, `ds4_model.cu` ~4369); the test-progress fields not checked. | msg |
| need-only read-ahead | already has | `STRATA_LA_TAIL_READ` default 2 (`ds4_model.cu` ~1522, 5406), mode 3 opt-in. | code |
| online tuner | skipped | doc section 4: a tie on main. | msg |
| pcie early fetch | already has the substance | zero-copy reads of the RAM store over PCIe (`ds4_store.hpp` header, `zc_copy` ~2046); early guesses `DS4_STORE_EARLY` (opt-in, ~1526). | code |
| predictor prefill and cross-request learning | skipped | offline replay numbers only; the DeepSeek learner is `ds4_lalearn.cu`. | msg |
| prefill mmq margin, serve stop bound | skipped | the MMQ row table is Qwen's prefill kernel; the stop bound is serve-side (not checked; belongs with the R items). | msg |
| prefill swap round | skipped | swap rounds are S6-S9 (`docs/S6-cross-layer-swap-ds.md`, `docs/PORTS-S6-S9-RESULTS-29NOV.md`: merged opt-in, no speed win). | msg |
| probabilistic draft acceptance | not applicable | Qwen MTP; the DeepSeek drafter has its own acceptance. | msg |
| prompt tail refill | already has (opt-in) | `STRATA_PROMPT_TAIL` (`ds4_model.cu` ~1988-1993, ~10241-10263); main's default on, DeepSeek's off. Main's evidence: 8.5k prompt 53.2 -> 55.5 tok/s, 45k noise. Recommendation 6. | code |
| quality audit | skipped | tooling. | msg |
| ram floor guard | already has | the store takes `floor_bytes` and `ram_avail`, gives back below a mark and takes back above (`ds4_store.hpp` Cfg; start line `ds4_model.cu` ~8408-8410). | code |
| ram floor route rule | not applicable | opt-in, "not measured for speed". | msg |
| residency map monitor | already has | `STRATA_RESIDENCY_FILE` (`ds4_model.cu` ~7642, `docs/FEATURES-deepseek.md`). | code |
| resident experts budget | not applicable | Qwen IQ3_S; DeepSeek sizes the store from RAM headroom (`DS4_STORE_HEADROOM_GB`, `ds4_model.cu` ~8116-8171). | code |
| risk concentration counter | skipped | diagnostic of the substitute-fit learner (Q1). | msg |
| router gemv and top-10 fusion | already has the substance | `fuse_route_on` (`ds4_model.cu` ~16244); the 512 x 10 shape is Qwen's. | code |
| stand-in mask | not applicable | main: no gain, stays off. | msg |
| storage profile | skipped | diagnostic; the new per-queue read lines give the read side. | msg |
| substitute fit learner / shadow samples | covered elsewhere | Q1 (`docs/Q1-ds.md`). | msg |
| substitution (SPEC 20 9h) | not applicable | main: no gain. | msg |
| tail read adapt | skipped | opt-in, default off on main, unmeasured. | msg |
| web speed readouts | skipped | UI (Monitor), not a read feature. | msg |

## Safety review of the read path (what I checked and changed)

- `os::pread_direct` / `os::pread_par` returned false on any `r < 0`, including EINTR. For `pread_direct` the buffered fallback then ran, and
  `pread_par` also gave up on EINTR, so an interrupted read could fail a request. Both now repeat the same read on EINTR (same offset, nothing was read).
  Partial reads are handled as before: `pread_direct` loops until the aligned span is read, stops at a short non-page-multiple read (the file's end) and
  succeeds only when it holds the bytes asked (`got >= want`); `pread_par` loops until `n` bytes. EOF inside the range returns false.
- Failure handling kept as it was: unbuffered fail -> buffered read of the same range, which rewrites all `len` bytes (non-exact: from `dst + lead`; the
  bytes before it are the unbuffered try's, never used); both fail -> `bad` set, `left` counted down; the owners check `bad` before any DMA / ready
  state (`flow_pump` ~6690, `ExpertStore::finish`). `keep` moves run only when `ok`.
- A cancelled guess is dropped unread as before and counts as no read.

## What a test on the real drive should compare

Alternate arms (ABAB, at least 3 pairs, a distinct prompt per arm or the slot cache will make later arms look fast: `STRATA_DS4_SLOT_KEEP` unset or different prompts; drop the page cache between arms (`serve/cache_drop.py`) since the prompt line splits direct vs page-cache bytes).

1. Baseline vs this build, switches unset: the prompt time must not move (the changes are atomics and an EINTR branch). Compare `ds4 prompt stream ... N tokens in X ms; ... GB/s` at 17, 84, 512, 4195 tokens. Expect equal within the 7% run noise.
2. The new line after it (`ds4 prompt io, CUDA0: N unbuffered reads (A MB asked, S MB read from the drive: +P% for the 4 KiB rounding) ...`): P should be 0.05-0.2%. If it is much larger something reads small pieces and the merge gap (b) becomes interesting. `unbuffered ones failed and were read buffered` must be 0; `reads failed` must be 0; `interrupted reads repeated` normally 0.
3. `DS4_IO_CPUS=free` vs unset, on a box where the lane takes every CPU but two (12 threads: lane 9 + host, 2 free): prompt time and decode tok/s, with the start line `DS4_IO_CPUS=free: N of M read threads ... on CPUs ...`. Watch decode too: the RAM store's read threads move as well. Expected: tie. If it loses, leave off.
4. Short prompts: the 17-token read of 7 GB is the speculative "likely" reads plus the picks. Compare `DS4_SPEC_Q=2` (no early reads; `spec_q <= 1.0` gates them) with the default on 17 and 84 tokens: GB read, time, and `likely ones queued early, N of them unpicked` in the prompt line. If the unpicked share is high, bytes are being read for nothing and the time is the drive's bytes / 3.4 GB/s.
5. `DS4_IO_SELFTEST=2` first, on the model's drive (`DS4_IO_SELFTEST_DIR=<dir on the NVMe>`): must print `PASS`; on tmpfs the unbuffered half is skipped (a note says so).

## Risks

- Not compiled. Risks of a compile error are in `ds4_io_selftest.hpp` (new file) and the `IoQueue` edit (`Counts`, lambdas); a build will say at once.
- `IoQueue::name_` is set once after construction before any job is pushed (no concurrent reader). `DS4_IO_STATS` lines come from reader threads (one `fprintf` per 1024 reads, under a mutex).
- `DS4_IO_CPUS=free` can slow reads if only one or two CPUs are left for up to 32 threads; opt-in for that reason. Windows / macOS: no-op (affinity calls are Linux only).
- The `io_lane_cpus` set is recorded in `make_pools`; the prompt queue's placement runs after it only on the GGUF path (`pk.gguf`, where `make_pools` runs before the readers are created); on the non-GGUF path the set is still empty and nothing moves (logged nowhere; not the serving config).

## Recommendations (not implemented)

1. Test `DS4_SPEC_Q` on short prompts (above); if early reads waste bytes on 17-100 token prompts, make the early-read threshold depend on prompt length. This is the one lever that can cut bytes, which is what the drive's floor is made of.
2. If P (rounding) is larger than expected on the real drive, coalesce adjacent experts' same-part reads in `flow_pump` (experts of one layer and part are `mx_stride` apart in the file).
3. Disk prompt cache: `STRATA_DS4_SLOT_KEEP` is off by default; main's equivalent is on and measured (23.7 s -> 1.75 s after a restart). Consider default on with the 16 GB folder cap.
4. Calibration for DeepSeek: add a launcher branch to `tools/calibrate.py`, then measure `DS4_READERS` and `DS4_IO_CPUS=free` the way 88b35a26e does for opt-in switches.
5. Elastic K/V (`--kv-grow`) for 131k+ contexts: memory, not reads, but it frees RAM for the store.
6. `STRATA_PROMPT_TAIL` default on after an A/B on this box (main: 8.5k prompt +4%, 45k noise).
