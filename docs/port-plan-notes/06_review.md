# Review of 06_port_map.md (DS-v41 into living branch)

Scope: read-only check of /root/.claude/jobs/743230e4/tmp/transfer/audit/06_port_map.md against both trees. Nothing in /home/Projects was edited, built or run.

Tree state when checked:
- DeepSeek tree /home/Projects/hotrod/Strata-ds: branch `ds-v41` at **f2bad3849** (working tree has 4 untracked `.bak` files; no tracked edits). The doc's head **93dd03801** exists as a commit and was used for "doc-commit" cites below.
- Living tree /home/Projects/hotrod/Strata-living-ds: branch `living-ds` at **de71c4acc**, clean. The doc's head **55e3e03e8** exists as a commit.
- Ancestor 477ac13cbe8e582c20484871ce459d20d82df09d confirmed as the merge-base.

"Doc commit" = the file as it is at 93dd03801 (read via `git show`). "HEAD" = the file as checked out now.

## 1. The claims checked (36 rows; the brief asked for 25, extra rows cover B1 and the row 26-33 mechanics)

| # | Claim (doc section) | Verdict | Evidence |
|---|---|---|---|
| 1 | DS head is 93dd03801 (0) | WRONG (stale) | Branch `ds-v41` is at f2bad3849. The commit 93dd03801 exists, but it is not the current head. |
| 2 | Living head is 55e3e03e8 (0) | WRONG (stale) | Branch `living-ds` is at de71c4acc. The commit 55e3e03e8 exists. |
| 3 | 214 files changed on both sides (0, B2) | CONFIRMED | Intersection of `git diff --name-only 477ac13` for each branch = 214. |
| 4 | DS-only 2,124 files; living-only 727 (0, B2) | CONFIRMED | Set differences give 2124 and 727. |
| 5 | DS changed 2,338 files, living 941 (0) | CONFIRMED | `git diff --name-only 477ac13 93dd03801` = 2338; living = 941. |
| 6 | Pick rule: threshold 96 at `ds4_pick_rule.hpp:1-4` (A1) | CONFIRMED | Value is at `src/dsv41/ds4_pick_rule.hpp:18` (`kPromptFlowMin = 96`). The 1-4 range is the comment that explains it. |
| 7 | `Model::feed` at `ds4_model.cu:18466` (A1) | WRONG | `bool Model::feed(` is at `ds4_model.cu:18395` (doc commit) and `:18652` (HEAD). Line 18466 is a closing brace at doc commit. |
| 8 | `chunk_learn_pass` at `ds4_model.cu:5852` (A1) | CONFIRMED at doc commit | `:5852` at 93dd03801. At HEAD it is `:5876`. |
| 9 | `DS4_NO_CHUNKS` at `ds4_model.cu:2448` (A1) | WRONG | The getenv is at `:3652` (doc commit) and `:3660` (HEAD). Line 2448 is `cudaSetDevice(cur);`. |
| 10 | `DS4_LEND` at `ds4_model.cu:8559` (A4) | WRONG | The getenv is at `:13286` (doc commit) and `:13520` (HEAD). Line 8559 is `l.spare_vram = l.n_slots - 1;`. |
| 11 | `DS4_AHEAD` at `ds4_model.cu:1093` (A7) | WRONG | getenv reads are at `:1623`, `:5913`, `:9593` (doc commit). Line 1093 is a `--kv-grow` comment. |
| 12 | `STRATA_LA_LEARN` at `ds4_model.cu:3440` (A8, C2.1) | WRONG | Reads are at `:4678`, `:4713`, `:4717` (doc commit). Line 3440 is a closing brace. |
| 13 | `class ExpertStore` at `src/dsv41/ds4_store.hpp:38` (A3) | CONFIRMED | `ds4_store.hpp:38: class ExpertStore {`. Header lines 3-4 describe gate|up|down at `tr[r]`. |
| 14 | Living RAM tier: `ram_tier` 4784, `in_ram_tier` 5253, `restore_ram_tier` 5617 (A3) | CONFIRMED | `src/core/expert_source.cpp:4784`, `:5253`, `:5617`. |
| 15 | DS CPU pool is a glmfast-style ticketed CAS pool (`ds4_pool.hpp:1-6`); living `include/strata/kernels/cpu/pool.hpp:1` is P2.S3 (A5) | CONFIRMED | DS header lines 1-6 describe the ticket (generation<<32 | index) by CAS. Living `pool.hpp:1: // ... P2.S3: the CPU expert pool.` |
| 16 | Living `posix_fadvise(POSIX_FADV_RANDOM)` at `expert_source.cpp:726`; read-ahead default 2 at `:735` (A7) | CONFIRMED | `:726` has the fadvise call. `:735` says "default 2 since 24 Oct (was 8)". |
| 17 | Living learner `la_learn_alloc(n_layers, n_embd, lo, timing, ...)` at `native_router.hpp:320` (A8) | CONFIRMED | `include/strata/kernels/native_router.hpp:320` has that signature. |
| 18 | `STRATA_LAYER_LEARN` section at living `expert_source.cpp:6385`, env read `:6489` (A12) | CONFIRMED | `:6385` is the section header; `:6489` is `getenv("STRATA_LAYER_LEARN")`. DS `ds4_layer_rule.hpp:1-6` does say it is ported from main's expert_source.cpp. |
| 19 | `ds4_kvslots.hpp` says the engine does not use it; only `tests/dsv41/kvslots_ledger_test.cpp` includes it (A16) | CONFIRMED | Header line 3: "The engine does not use it yet". `git grep ds4_kvslots 93dd03801` lists only the header and the test. |
| 20 | DS `kSlots` is in `src/dsv41/ds4_batch.hpp:1-6`/`:15`; `DEEPSEEK_SLOTS = 2` mirrors it (A24) | WRONG | `ds4_batch.hpp` has no `kSlots` (`git grep kSlots 93dd03801 -- src`). The only `kSlots` is `ds4_lalearn.cu:26` (`= 4`, a different constant). Living `serve/runconfig.py:49` repeats the wrong cite. |
| 21 | Server: living `StrataEngine` :853, `Service` :3887, `reload_engine` :4457, `/reload` :7001; DS `StrataEngine` :1118, `reload_engine` :5453, 10,594 lines (A26) | CONFIRMED | Each line matches in `serve/server.py` (living) and in the DS `serve/server.py` at 93dd03801. |
| 22 | Pack layout version: DS `kExpertLayoutVersion = 5` at `expert_layout.hpp:101`; living `= 7` at `:119` (B1) | CONFIRMED | DS `include/strata/kernels/cpu/expert_layout.hpp:101`; living `:119`. This is a real conflict. |
| 23 | `vmm.hpp` "not found", absent in base and both diffs (B1) | WRONG | `src/core/vmm.hpp` does not exist, but `include/strata/core/vmm.hpp` does (3,214 bytes). It exists in the ancestor 477ac13 and in living. The doc looked at the wrong path. |
| 24 | Living has no `STRATA_BUILD_DSV41` and no `strata-dsv41` target; DS option at `CMakeLists.txt:884` (B1) | CONFIRMED | DS `:884 option(STRATA_BUILD_DSV41 ... OFF)`. Living CMake has no match for `DSV41`/`dsv41`. |
| 25 | DS `strata_prefill` adds `src/prefill/gdn_chunk.cu`; living `strata_prefill` does not (B1) | CONFIRMED | DS `CMakeLists.txt:804`. Living `:824-830` (and the whole file) has no `gdn_chunk.cu` in the prefill target. |
| 26 | `lowrank_apply` defined at living `expert_source.cpp:6543` (A31) | WRONG | Line 6543 is a call site (`if (lowrank_apply(layer, expert, x, ...`). The definition is at `:6922`. |
| 27 | Trellis: `tq_cpu.hpp` new in DS (+107), no living equivalent (A6, A36, B1) | CONFIRMED | `git diff --numstat 477ac13 93dd03801 -- include/strata/kernels/cpu/tq_cpu.hpp` = +107. The file is absent in living. `git grep -i trellis|tq2_t|TQK6` in living `src include serve` is empty. |
| 28 | Engram has no living equivalent (A22) | CONFIRMED | `git grep -il engram` over living `src include serve` is empty. |
| 29 | DS penalties copy duplicates living `apply_penalties` (A19) | CONFIRMED | Living `src/kernels/cuda/sampler.cu:92`. DS `ds4_penalty.hpp:1-5` says its semantics come from that file. |
| 30 | Living `kv_grow` default ON at `generate.cpp:755` (A15) | CONFIRMED | `src/program/generate.cpp:755: bool kv_grow = true;`. |
| 31 | Living stand-in rule `STRATA_STANDIN` read at `verify.cpp:502` (A10) | CONFIRMED | `src/core/verify.cpp:502: getenv("STRATA_STANDIN")`. The 499-502 range is the comment plus the read. |
| 32 | No request-level stand-in key in living `serve/` (A11) | CONFIRMED | `git grep -l strata_standin de71c4acc -- serve` is empty. DS `serve/server.py:1076-1087` has the key. |
| 33 | Living route publish hook is `ExpertDispatch` `publish` at `expert_source.hpp:451` and `cpu_jobs` at `:459` (A14) | WRONG | The fields at :451 and :459 are inside `struct GpuPlanSink` (`:437`), not `ExpertDispatch`. `struct ExpertDispatch` is at `:555`. |
| 34 | Living `subfit` `class Learner` at `subfit_learn.hpp:158` (A13) | CONFIRMED | `include/strata/core/subfit_learn.hpp:158: class Learner {`. |
| 35 | Living `FileExpertSource` / `ArenaExpertSource` / `ExpertSource` at `expert_source.hpp:909`, `:1717`, `:171` (A2) | CONFIRMED | All three class lines match. |
| 36 | Living `serve/server.py` both-changed numstat +1,878 / -124 (B2) | WRONG at current head, CONFIRMED at doc head | `git diff --numstat 477ac13 55e3e03e8 -- serve/server.py` = 1878/124. At de71c4acc it is +1917/-124. |

Counts for all 36 rows: CONFIRMED 24 (row 8 confirmed at the doc commit only, row 36 is the doc-head value), WRONG 12, UNVERIFIABLE 0. The doc's own rows 9 (stand-in pool constants), 18 (`min_p` in the sampler), 33 (experts-per-token rule) and 35 (IQ kernel coverage) were left unchecked (section 6), so they are not counted here.

## 2. Other wrong or stale cites found while checking

- Row 1 DS `chunk` anchors: `ds4_model.cu:18466` and `:2448` are wrong (see rows 7 and 9).
- Row 4: `DS4_RING` is cited at `:12461`. The read is at `:12436` (doc commit), `:12670` (HEAD).
- Row 7: `DS4_MAC_BUFFERED_READS` is cited at `ds4_os.hpp:100`. The read is at `ds4_os.hpp:103`. Line 100 is `#if defined(__APPLE__)`.
- Row 7 and C2.1: `DS4_DISK_SKIP_W` cited at `ds4_model.cu:1327`, read at `:2238` (doc commit). `DS4_NO_CHUNKS`, `DS4_FLOW_PUMP_WAIT` (cited `:9913`, actual `:15672`), `DS4_DSPARK_VRAM` (cited `:5019`, actual `:8256`) are all off too.
- Row 36: DS `ds4_kernels.cu` is 3,381 lines, not 3,388.
- C2.1: `STRATA_HTTP_BACKLOG` "living first use serve/server.py:8200" is wrong. Line 8200 is `raise ValueError("top_p: 0 < top_p <= 1")`. `STRATA_ALLOWED_HOSTS` "serve/server.py:9340" points to a blank line.
- B1 `expert_layout` DS +3/-1 and living +22/-2; `batch_read.hpp` +23/-0 and +28/-1; `native_expert.hpp` +22/-5 and +4/-0; `vmm.cpp` +148/-1 and +1/-1; `generate.cpp`, `verify.cpp`, `expert_source.cpp`, `prefill.cpp`, `pool.cpp` numstats: all match.
- Rows 6 and B1 `iq_avx2.hpp` +11, `iq_avx512.hpp` +15, `wmma_gemm.h` +8, `wmma_gemm.cu` +5: all match.
- Living `src/ngram/ple_patch.cpp`, `serve/lowrank_maint.py`, `include/strata/core/paired_test.hpp`, `src/platform/direct_file.cpp`, `src/platform/memory.cpp`, `tools/vision/strata_vision.cpp`, `serve/images.py`, `src/kernels/cuda/iq_kernels.cu`, `src/prefill/moe_fused_iq.cu`: all exist.
- DS `serve/` modules `dsml.py`, `ds_pictures.py`, `split.py`, `ready.py`, `launch_identity.py`, `owner_guard.py`, `loader_diag.py`: all exist at 93dd03801.

## 3. What can be trusted as-is

- The 214 / 2,124 / 727 / 2,338 / 941 counts and the B1 numstat table (except the vmm row).
- Structural and file-level claims: which class or file exists on which side, and the absences (engram, trellis/TQ, `strata_standin` in serve, `STRATA_BUILD_DSV41` in living CMake, `ds4_kvslots` use).
- The B1 conflict list: `expert_layout` v5 vs v7 is real and is the highest-risk item. The `gdn_chunk.cu` and `wmma_gemm` differences are real.
- Living-side core anchors in `expert_source.cpp`, `verify.cpp`, `generate.cpp` (main, kv_grow, rollback, serve loop), `server.py` (StrataEngine, Service, reload, family tables), `runconfig.py`, `conv_cache.hpp`, `native_router.hpp`, `subfit_learn.hpp`, `mtp.hpp`, `verify.hpp`.
- DS-side anchors in `ds4_pick_rule.hpp`, `ds4_store.hpp`, `ds4_pool.hpp`, `ds4_kvslots.hpp`, `ds4_layer_rule.hpp`, `ds4_standin_tune.hpp`, `ds4_timeline.hpp`, `ds4_main.cpp` (`main` :2404, `serve` :536), DS CMake lines 884-918.
- The DUPLICATE / ADAPT / DS-ONLY labels where the cited header itself says "ported from" (rows 5, 9, 12, 13, 30, 31, 32). These are self-reported by the DS headers. I did not verify that the copies match the living code.

Do not trust without re-grep: every DS `ds4_model.cu:NNNN` cite. The doc's line numbers match neither the doc commit nor HEAD, except by chance (`chunk_learn_pass` 5852). The name of the symbol and the env string are correct; re-derive the line from `grep -n`.

## 4. What the document is missing for a port plan

1. Build wiring. The doc covers only the DS CMake block (884-920). It does not map:
   - the DS source lists for `strata_dsv41_kernels` (CMake 886-895) against living kernel targets;
   - the HIP/gfx906 guard at `:885`;
   - which `strata_core` or `strata_prefill` sources would need to change for the DS sources to link;
   - the `third_party/ggml-tq` and `third_party/ggml` trees (DS has both; living has `ggml` and `project-maya`, not compared).
2. Shared-file differences beyond the B1 list. B2 omits:
   - `sycl/src` (11 files) and `sycl/include` (3 files), both-changed;
   - 55 `serve/web/*` files, both-changed (only one sentence, no analysis);
   - `tools/test_*.py` (3 files), both-changed.
3. Tests. There is no inventory of DS test targets (`tests/dsv41/*`, `ds4_tq_test`, DS self-test env switches such as `DS4_LAYER_SELFTEST`, `DS4_SUBFIT_SELFTEST`, `DS4_IO_SELFTEST`, `DS4_TUNE_SELFTEST`) and no mapping to living tests. Every "parity test decides" note (rows 18, 35) has no test named.
4. A pack-format plan. The v5 vs v7 conflict (B1) is named but no decision is given: refuse, convert, or version-gate the DS pack.
5. A KV-allocator decision. Row 15 says "need a decision" but does not list the options or their cost.
6. An explicit feature-loss check. The C2 table lists 193 env names with yes/no, but only four were spot-checked. The "living reads the same name?" column is not verified in bulk.
7. Stale-head handling. The doc does not say the DS branch has moved (it is at f2bad3849) or that the living branch has moved (de71c4acc).
8. The DS working tree has four untracked `.bak` files. Not mentioned; harmless for the port but worth noting.

## 5. Usability

The document is usable as a structural map and for the B1 conflict list. It is not usable as a set of line anchors without re-grepping. Fix the stale heads, the `ds4_model.cu` cites, the `kSlots` claim, the vmm path, the `lowrank_apply` cite, and the `ExpertDispatch`/`GpuPlanSink` location before anyone plans a change from it.

## 6. What I am unsure of

- Row 9 (stand-in decayed-sum parameters `kReady`, prior K*K/(K+n)) and row 33 (`--experts` / faster-mode rule absent in living) were not checked.
- Row 18 (`min_p` coverage in living `sample_tokens`) and row 35 (IQ kernel coverage) are not checked. The doc itself says a parity test decides these.
- The 97 C2.1 living "yes/no" rows (other than the spot checks) were not checked, nor were the 152 names in C2.5.
- Whether "DS's copy is a copy of Qwen code" (B2 notes on `generate.cpp`, `verify.cpp`) holds beyond the header comments was not checked by diff.
