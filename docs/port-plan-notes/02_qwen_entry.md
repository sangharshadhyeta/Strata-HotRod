# 02 - Qwen side: `main` to the serve loop, and what a second engine in one process would collide with

Source: /home/Projects/hotrod/Strata-living-ds, branch living-ds @ f4d8db9c4, file src/program/generate.cpp (22586 lines).
Read-only analysis. Line numbers are file:line in that tree. "Hypothesis" marks what I did not verify by running.

## 1. Structure of the Qwen program

### 1.1 `main` extent and top-level shape
- `int main(int argc, char** argv)` is generate.cpp:3271-22586 (about 19,300 lines, one function).
- Built as `add_executable(strata src/program/generate.cpp)` at CMakeLists.txt:853.
- Start (3271-3276): `g_start_argv.assign(...)` (3272, a file-scope static used by the restart path), then `setvbuf(stdout, nullptr, _IONBF, 0)` (3276). The setvbuf is process-wide.
- Early exits before any option parsing: `--version`/`-V` (3278-3284) and `--families` (3286-3297), both print to stdout and return 0.
- Environment pre-scan, all before the first CUDA call and all process-wide:
  - `DEBUG_HIP_DYNAMIC_QUEUES` setenv(...,0) (3297-3307, HIP builds only)
  - `GPU_PINNED_MIN_XFER_SIZE` (3315, AMD builds)
  - `CUDA_MODULE_LOADING=EAGER` (3324)
  - `--gpu LIST` scan (3331-3352): setenv `CUDA_DEVICE_ORDER`, `CUDA_VISIBLE_DEVICES` (or `HIP_VISIBLE_DEVICES`), overwrites an existing value with a warning.
  - `STRATA_LORA_SELFTEST` is read after the parse loop (line 3800 area, GPU-free, returns before any engine).
  - `#if STRATA_HAVE_QWEN35` (3361-3375): scans argv for `--native`/`--model`, reads the GGUF header, and if the architecture is qwen35moe, `return strata::qwen35::run(argc, argv);`. This is a second engine family, with its own main in src/qwen35/q36_main.cpp:5.
- `Options o;` (3371) plus `have_tokens`, `have_logits_stride`.

### 1.2 Argument parsing
- One `for (int i = 1; i < argc; ++i)` loop (about 3373-3790), an if/else-if chain of about 200 flags, matched by exact string.
- The `next(what)` lambda (3375-3379) calls `std::exit(2)` on a missing value (3377). It is the only `std::exit` call in the file; 14083 and 14085 are comments that mention it.
- Unknown flag (3782-3789): `fprintf(stderr, "unknown argument: ...")`, `usage()`, `return 2`. `usage()` is at 1098 and prints to stderr.
- Validation after the loop: `STRATA_LORA_SELFTEST` (about 3800), and many `return 2` checks (for example 3977, 4044, 4434, 5728).
- `Options` is a struct at 674-1097, with about 176 fields. It is file-scope, so it is already a value type and needs no change to be a unit's input.

### 1.3 Model and pack loading (function-locals of main)
Order follows the file. Each of these is a local in `main`, and the serve loop and lambdas capture them by reference:
- Geometry: `strata::core::ModelGeometry g` (4817), `int64_t K` (4818), `rope_cfg` (4383), `native_embed` (5140), `wt` WeightTable (5283), `native_dense` (5299).
- Routing / paths: `ss` SessionState (5363), `db` Doorbell (5414), `ple_patch` (5427), `ple_table` (5429), `ple_emb_host`.
- Stages: `std::vector<std::unique_ptr<GpuStage>> stages` (5759), per-stage lambdas (5761 onward).
- Experts: `FileExpertSource src` (7284), `ArenaExpertSource arena_src` (7444), `ExpertSource* srcp` (7445), `ExpertPool pool` (7700), `ExpertCache xcache` (7745), `RemoteExpertOpt` (8486), `PeerExperts peer` (8574), `Drive drive` (8596), `RouterLookahead lookahead` (8829).
- Drafter / head: `MtpDrafter mtp` (7147), `slot_mtp` (7154), `NativeHead native_head` (7208), `logits` (7219), `SamplerParams sp` (9130), `SessionGraphs gr` (9040), `TokenGraph tgraph` (9474), `TokenHits thits` (9502).
- Batch slots: `bslot_ss` (6991).
- Prefill: `strata::prefill::Prefill prefill` (21218, in the serve block).
- Serve block only (inside `if (o.serve) {` at 10482-21211): `Verifier ver` (11168), `ver_same` (11199), `ver_b` (11212), and the `StdinShared` object `in_shared` (14077) with its reader thread.
- The serve block has about 290 lambdas (`auto x = [&]...`), which is why the whole thing has to stay one function body unless it is rewritten.

### 1.4 The serve block (10482-21211)
- Entry guard (10482-10487): needs `--spec >= 2` and `--prefill`, or the process prints an error and returns 2.
- Setup: prompt-path sizing, `set_pinned_share` (10460-ish), and the cache/graph/adapt lambdas (9636-10453).
- Stdin reader (14077-14120):
  - `struct StdinShared` (14063-14076) holds `stop_req`, `mu`, `cv`, `lines` (deque), `eof`. It is held by `shared_ptr`, so a detached thread can outlive `main`.
  - A detached `std::thread` (14081-14116) calls `strata::aux_cpus::pin_current_thread()` and then `::read(0, ...)` in `getline_fd` (14088-14110). The comment at 14083-14085 says `std::cin` was avoided on purpose, because glibc `exit()` waits on stdin's lock.
  - A line `STOP` sets `stop_req` directly (14113). Every other line is pushed into `lines`.
  - `next_line` (14122-14129) is a blocking pop. `try_next_line` (14698-14705) is the non-blocking pop.
- Watchdog (14339-14400): a detached thread, one per engine. It samples `strata::core::progress()` (a process singleton, include/strata/core/progress.hpp:48) every second, and after `STRATA_WATCHDOG_S` (default 60) seconds without a beat it calls `release_gpu_waits(stderr)` and `std::abort()` (14395).
- Startup protocol output: `INFO model_identity=...` (8824), `INFO logit_bias=...` (14309), `READY <max_context> stop` (14399), `VRAM reserve_mib=...` (14629).
- Serve command loop: `for (;;)` at 15576. The loop ends with `break` on `QUIT` (15681), or on stdin EOF (15601: `else if (!next_line(line)) break;`).
- Command dispatch, by literal:
  - `BSTOP`, `BGEN`, `BYIELD`, `BT`, `BDONE` (batch path, 15100-15300 and 15604-15646)
  - `VRAM ...` (15617), `PLEPATCH` (15674-15676)
  - `SAVE ` / `RESTORE ` (15902), with `SAVED` (16077) and `RESTORED` (16194)
  - `GEN ` / `GENI ` (16200-16201 reject other lines with `ERR expected: GEN ...`), `ERR` lines for every refusal
  - `RESUME <n>` (17119), `PP <pos> <total> <ms> <tok/s>` (12191, 17248, 17326, 17715, 18655), `REUSED <n>` (18864), `T <id>` per token (19476, 20133, 20144, 20287), `DONE ...` (20487), `ERR <msg>` (about 70 sites)
- After the loop (21186-21211): look-ahead learner saves, `loop_own_save`, `save_profile("exit")` (21203), then on Metal `fflush` and `std::_Exit(0)` (21207-21209), otherwise `return 0` (21210).

### 1.5 Stdio channels, counted inside the serve block (10482-21211)
- stdin: 1 read site (`::read(0, ...)`, 14096), 0 `std::cin`, 0 `std::getline(std::cin)`.
- stdout: 108 `std::printf` calls (all protocol lines: READY, INFO, VRAM, PP, T, DONE, BT, BDONE, ERR, OK, SAVED, RESTORED, REUSED, RESUME), 36 `fflush(stdout)`, 0 `fprintf(stdout)`, 0 `fputs(stdout)`. Outside the serve block the whole of main has 84 `std::printf` (192 minus 108).
- stderr: 419 `fprintf(stderr, ...)`, 8 `fputs(..., stderr)` (for example 20772, 20839, 21048-21076, 21196), 11 `fflush(stderr)`, plus `stderr` passed as a `FILE*` to `stall_report(stderr, ...)` (14392) and `release_gpu_waits(stderr)` (14393, 19051).
- Whole file: about 1,234 `printf`-family calls (all functions), 192 `std::printf` in main.

### 1.6 Threads started by the serve block (13 `std::thread` in the block, 16 in all of main)
- Stdin reader, detached (14081).
- Watchdog, detached (14350).
- Adaptive tier threads, joined or used as a future: 15038 (`adapt_run.th`), 19187 (`pl_adapt_thr`), 20094 (`adapt_thr`).
- Batch and bells helpers: 17943/17962 (`bells.th`), 18018 (a reader for `in_lines`, with a `try` around it).
- Host work: 8346 (`hth`).
- Class-owned pools, outside main: `JobThread` (2398), `CheckpointPool` (2526), `StageThreads` (2569, with `threads_` at 2631). They are joined in their destructors (2580).
- Process-wide thread effects: `aux_cpus::pin_current_thread()` (include/strata/platform/aux_cpus.hpp:257) and `sched_setaffinity(0, ...)` (2609, `spread_current_thread`), both per-thread.

### 1.7 Exit, abort and restart paths (everything that would kill a second engine)
| Where | What | Effect on a second engine |
|---|---|---|
| 3377 | `std::exit(2)` in arg parsing | Only before any engine; kills the process. Needs a non-exit error path in a unit. |
| 3188 | `execv("/proc/self/exe", ...)` in `start_fallback_restart` (3144-3191) | **Replaces the whole process image.** Called from 7986, 11020 (batch/prefill shrink), and `loop_cap_shrink` at 14173 and 14202 (`start_fallback_restart` reached through the loop cap). Both engines would die and restart. |
| 3181-3184, 3176 | setenv of `STRATA_START_FALLBACK`, `STRATA_START_SLOTS`, `STRATA_LOOP_CAP_AUTO`; unsetenv | Process-wide env, read later by both engines. |
| 14395 | `std::abort()` from the detached watchdog | Kills the whole process, whichever engine stalled. |
| 18668, 18680 | `std::_Exit(1)` on a CUDA fault (#224) in the serve loop | Kills the whole process. |
| 21208-21209 | `std::_Exit(0)` on Metal | Kills the whole process (Metal only). |
| 71 `return 1` in the serve block (10482-21211) | Return from `main` on engine failure | Fine for one engine; in a unit they must become a status the caller reads. |

Hypothesis (not verified): a CUDA fault sets a sticky error on the context, so `cudaPeekAtLastError` (18666) can be true for the second engine when it was the first engine that broke. That would make `_Exit` fire on the wrong engine if both use the same device.

### 1.8 Process-wide state touched by Qwen code
- `setvbuf(stdout, _IONBF)` (3276): global.
- Environment set in main (3297-3352), and in `start_fallback_restart` (3176-3184).
- `g_start_argv` (3084, 3272): the argv for the re-exec.
- `g_model_key` (1746), set per model, read by `vram_reserve_path`, `ram_reserve_path`, `lm_map_path`, `standin_tune_path`, `chunk_learn_key` (1760-2117). Second model overwrites it.
- Other file-scope mutable state (about 20 `static` with initialisers, plus many without): `g_vram_min_free_mib` (1725), `g_vram_base_mib` (1726), `g_vram_safe_mib` (1739), `g_req_vram_free_mib` (1721), `g_layer_sens_path` (1786), `g_learned_profile_taken` (1823), `g_profile_stale` (1824), `g_la_learn_defaulted` (1844), `g_recheck_pf` (3050), `g_slots_batch` (3129), `g_loop_cap` (3199), `g_loop_pass_bytes` (3200), `g_ram_evictions` (587), `ram_trace` (410).
- Function-local statics inside main, read once from env and then fixed for the process: about 121 of them, for example `cross_on` (9609), `cross_double_on` (9617), `split_mtp_batch` (8888), `equal_chunks` (6404), `trace_serve_adapt` (10090), `split_probe` (5168), `place_with_reserve` (2895), `draft_geometry` (3882, `static strata::core::ModelGeometry`).
- Singletons used by the engine, not owned by main:
  - `expert_layout()` returns `g_layout`, a file-scope `ExpertLayout` (src/kernels/cpu/expert_layout.cpp:21 and :24). **A second model with another geometry overwrites this layout.** This is the most serious shared state I found.
  - `strata::core::progress()` (include/strata/core/progress.hpp:48), one heartbeat for the whole process.
  - `release_gpu_fn()` and `diag_pipeline_fn()` (progress.hpp, function-local statics of atomics).
  - `strata::prefill::Prefill::set_pinned_share` (include/strata/prefill/prefill.hpp:84): a static class setting.
  - `Verifier::la_learn_on()` (include/strata/core/verify.hpp:404, src/core/verify.cpp:4545), `Verifier::route_weight_stats_take` (verify.hpp:391), and other static report functions.
  - `strata::core::cross_swap_on()` (9609).
- Files written at fixed paths keyed by model fingerprint: `vram-reserve.json` (`vram_reserve_path`, 1760), `profile-learned.bin` (see memory note: engine start saves it), the look-ahead learners (21186-21197), the prompt chunk learner (`chunk_learn_store`, 1959). Two engines on the same `--pack` directory would race on them. Hypothesis: the DS engine's paths differ, so the risk is mostly the same-directory case.

## 2. Refactor plan: a callable unit with the fewest edits

### 2.1 Recommended shape: `int qwen_main(int argc, char** argv, IoChannel& io)`
The engine is one 19k-line function whose serve loop is a single `for (;;)` with about 290 capturing lambdas, so a `QwenEngine` class with `start()`/`handle(line)`/`shutdown()` would need every local moved to a member. That is a large edit with a high risk of changing order of initialisation. The cheaper option is to keep the body intact and wrap it:

1. Rename `main` to `int qwen_main(int argc, char** argv, IoChannel& io)` and keep its body. All locals stay locals, and the lambdas keep capturing them. The unit blocks until QUIT or EOF, like `main` does now.
2. Add `IoChannel` (new header, for example `src/program/qwen_io.hpp`):
   - `void out(const char* fmt, ...)` replaces the 108 `std::printf` in the serve block (14399 and the rest) and the 192 outside it. Mechanical: `std::printf(` -> `io.printf(` inside the block. Also 36 `fflush(stdout)` -> `io.flush()`.
   - `bool read_line(std::string&)` replaces the `::read(0)` reader (14077-14129) and `try_next_line`/`next_line`. The reader moves into the channel so the duo can give one reader to two engines (see 3.3).
   - stderr can stay `fprintf(stderr, ...)` in the first step. It is only diagnostic. Routing it through `io.err` is a second step.
3. Keep `int main(int argc, char** argv)` as a wrapper, five lines:
   ```
   int main(int argc, char** argv) {
       StdioIo io;                       // wraps stdout, stdin fd 0, stderr
       return qwen_main(argc, argv, io);
   }
   ```
   `StdioIo` keeps the same unbuffered stdout (`setvbuf`) and the same `::read(0)` loop, so the `strata` binary sees the same bytes.
4. Replace the `std::exit(2)` at 3377 with `return` through a status value, and make `start_fallback_restart` return false when running inside a unit (see 3.1).
5. Replace `std::abort()` (14395), the two `std::_Exit(1)` (18668, 18680) and `std::_Exit(0)` (21209) with a `io.fatal()` or a returned status, and let the caller decide. For `strata` the caller does the abort/_Exit, so behaviour is unchanged.

Size estimate (hypothesis, from counts): about 170 `std::printf`/`fflush` edits (mechanical, one sed with a review), 1 new header of about 80 lines, 4-5 changed exit sites, the 14077-14129 reader moved, and about 10 lines of changed signatures. No function-local lambda changes. Roughly 250-300 changed lines, almost all mechanical.

### 2.2 Alternative (not recommended now): a class `QwenEngine`
Would need `start(argv)` split at the serve block boundary (10482), with about 200 locals moved to members and about 290 lambdas rebound. Only worth doing later, if Milestone 2 needs one engine to be driven from a different loop.

### 2.3 What the duo needs on top of 2.1
- One stdin reader for the process, routing each line to an engine (by a prefix or a slot). Today each engine's reader would call `read(0)`, so two readers split bytes between them.
- One stdout with engine tags, or a per-engine channel. Today the PP/T/DONE lines have no engine id.
- Run the pre-scan (3297-3352) once in the duo `main`, before either engine starts. The two engines must agree on `CUDA_VISIBLE_DEVICES`, so the duo takes one `--gpu` value.
- The qwen35 family check (3361-3375) must not be taken by the duo (it returns from `main`).

## 3. Risks (ranked)

### 3.1 Process-killing paths (blocking, must change for the duo)
- `execv("/proc/self/exe")` in `start_fallback_restart` (3188). Called from 7986, 11020, 14173, 14202. It would restart both engines. Change: in duo mode return false, so the engine takes its non-restart path. This changes a fallback, so it needs a test (see 4).
- `std::abort()` in the watchdog (14395). One stalled engine kills the other. Change: the watchdog calls the unit's fatal hook; in duo mode that ends only that engine, or the duo reports the stall and aborts. Decide this with the user. Hypothesis: the second engine's watchdog beats the first engine's progress, so a stall is hidden. `progress()` is a singleton (progress.hpp:48).
- `_Exit` on a CUDA fault (18668, 18680). Same problem, plus the poisoned-context question (1.7).

### 3.2 Shared mutable state (blocking for correctness, not for startup)
- `expert_layout()` (`g_layout`, expert_layout.cpp:21): the second loaded model replaces the first model's layout. Any run after that uses the wrong geometry. This is blocking for the duo as designed. Fix: a per-engine layout object, or a process-wide check that refuses a second layout, as a first step.
- `g_model_key` and the `g_*` file-scope variables (list in 1.8).
- The 121 function-local env statics. Harmless only when both engines see the same env. Risk when they differ (for example `STRATA_TRACE_ADAPT`).
- `setvbuf(stdout)` and the environment: process-wide, identical for both engines (fine, but the duo must set them once).

### 3.3 Channels (blocking for the protocol)
- stdin: two readers on fd 0. Fix: one reader in the duo, lines routed.
- stdout: `READY`, `PP`, `T`, `DONE` have no engine tag, so the duo's client cannot tell which engine a line belongs to. Fix: tag or separate channel (a decision for the user, since it changes the protocol).
- `STOP` is handled by the reader thread (14113) and sets `stop_req`, which is a per-engine flag. In the duo the reader must set the right engine's flag.

### 3.4 Lower risks
- Static initialisers: `static const bool` lambdas in main (for example `ram_trace` at 410, `g_vram_safe_mib` at 1739). These run once, at program load, before `main`. A second engine in the same process reuses their values.
- Env reads inside the engine after `setenv` in the fallback (3176-3184).
- Destructors and ordering: the serve loop leaves a detached reader that may still touch `in_shared` after `main` returns (14063-14067 comment). Moving the reader into a channel object keeps that object alive until both engines end.
- `std::exit` in `usage` paths: none in the serve block.
- Hypothesis: the `--gpu` pre-scan and `CUDA_VISIBLE_DEVICES` are read by the CUDA runtime at first use, so they must run before the duo's first CUDA call (3331-3352 is correct only if it is first).

## 4. Test plan: prove `strata` is bit-for-bit unchanged
Do not run any of this on 8095 or the GPU until the user agrees (memory: 8095 hands off). The plan is for the implementation phase, on a port other than 8095/8097/8099, with `STRATA_LEARN_PROFILE=0` and distinct prompts for each arm (memory note on prompt cache). Use `--max-context 262144` for tests (memory note).

1. Source level: `diff` the pre- and post-refactor serve block after normalising `io.printf` back to `std::printf`. Expected: only the listed mechanical substitutions. Also `git diff --stat` shows no change to any function other than `main` and the new header.
2. Build: `strata` links and `strata --version`, `strata --families`, `strata --help` (stdout and stderr) are byte-identical to the pre-refactor binary.
3. Argument errors: `strata --bogus` and `strata --tokens` (missing value) give the same stderr line and the same exit code (2).
4. Serve smoke test, two short prompts, greedy: `strata generate --serve ...` with stdin `GEN 8 <ids>` then `QUIT`. Capture stdout. Compare to the pre-refactor run:
   - the READY line and the INFO lines exactly,
   - the sequence of `PP`, `REUSED`, `T`, and `DONE` lines, with the timing fields (ms, tok/s) masked,
   - the generated token ids, exactly.
   Run each prompt twice (repeat-run check) because of the MoE cache non-determinism note.
5. Protocol edge cases: `STOP` during a request, `SAVE`/`RESTORE` round trip, a bad line (`ERR expected: GEN ...`), and stdin EOF without QUIT. Same stdout, same exit code.
6. Exit paths: force the watchdog with `STRATA_WATCHDOG_S=1` on a stalled request; compare exit status (abort, signal 6) before and after.
7. Existing tests: the `*_test` executables that do not need a GPU (for example `split_rules_test`, `vram_reserve_test`, `batch_read_test`), so the refactor does not break headers they share. Use the test-filter rule from memory (do not hide live tests).

## 5. Unsure of (what I could not settle from reading)
- Whether a CUDA fault (`cudaPeekAtLastError`) is per process or per device context in this build; it decides whether `_Exit` in one engine can end the other.
- Whether `expert_layout()` is the only geometry global. I checked `g_layout` only; `expert_model_embd()` and `expert_model_ff()` (expert_layout.hpp:105-106) are derived from it.
- The exact count of function-local statics: the grep found 121 `static` lines inside main, but some are `static` inside nested lambdas and may be counted twice.
- Whether the DS engine already calls `start_fallback_restart`-style paths (not read; the brief is Qwen only).
- Line numbers were read from the living-ds tree at f4d8db9c4. The worktree `moe-cache-io-pool` is a different tree; nothing here was checked against it.
