# One process, two models (Qwen4 host + DeepSeek-V4.1 donor)

> **CLOSED (21 Dec 2026).** The single-process design (`strata-duo`, both engines in one executable, grants and
> front-end hand-over) was tried on the card and failed: routing, a shared environment, starved shares, and a memory
> kill. It is closed. The approach changed to two processes that take turns on the card (Qwen host, DeepSeek donor).
> Built and kept from the work: the Qwen PARK / UNPARK commands and the DeepSeek arena bands (`DS4_ARENA_BANDS`), both
> used by the two-process hand-off. Not built: the shared slot arena and the single-process grants. The dense ring is a
> flag parser only. What works, what does not, and the code branches: [HANDOFF.md](HANDOFF.md). The text below is the
> historical design and is no longer the plan.

Target (user, 20 Dec): ONE engine process holds both models on one VRAM slot pool; a hand-over swaps expert slots between the models
inside the process (no engine start/stop). Reports behind this note: `docs/port-plan-notes/01_global_state.md`, `02_qwen_entry.md`,
`03_ds_entry.md` (read-only agent analyses, spot-checked) and the earlier `PLAN-single-engine.md`.

## Facts
- Link level: the Qwen-only objects (generate.cpp + qwen35 / spec / mmq libs) and the DeepSeek-only objects (src/dsv41 + its kernels) define
  the same strong global symbol only for `main` (nm scan). Both already link libstrata_core / engine / prefill / kernels / kernels_cpu.
- Qwen `main` = generate.cpp:3271-22586 (one function, about 19k lines, ~200 flags, ~176-field Options, `if (o.serve)` block 10482-21211, command
  loop at 15576). ~108 printf and 36 fflush(stdout) in the serve block. A class is not recommended (200 locals, 290 capturing lambdas).
- DeepSeek `main` = ds4_main.cpp:2512; serve() 536-2281; dispatch loop 1291-2255; 180 printf sites; stdin is read by a detached thread (123-199).
- Process killers: `execv("/proc/self/exe")` (generate.cpp:3188, reached from 4 sites: restarts BOTH engines), `std::abort` in the watchdog (14395),
  `_Exit` (18668/18680), DS `die_gpu_fatal` `_Exit(3)`, `std::exit` sites, DS ignores SIGTERM/INT/PIPE (905-907).
- Process-wide mutable state that assumes one model: `g_layout` (expert_layout.cpp:21) and `g_spec` (hadamard.cpp:7: a second native pack
  overwrites the first), the decode timeline `g_state` (decode_timeline.hpp:51: one ring for both), about 71 Qwen learner globals in
  expert_source.cpp (5975-7583), DS `store_gb` static cache (ds4_model.cu:9660), the CPU pool NUMA plan, HC scratch, diagnostics files,
  `strata::core::progress()` watchdog heartbeat, stdin / stdout.
- GPU memory: DS sizes its experts from `cudaMemGetInfo` free minus reserve (ds4_model.cu:8638-8650, vram_experts default 1.0): the load order
  decides the split; every tensor is a raw `cudaMalloc` (dalloc), kv-grow VMM arena device 0 only.

## Design
- `strata::core::IoChannel` (include/strata/core/io_channel.hpp): `read_line`, `write`, `flush`, `log`, `request_exit`; `StdioChannel` is today's
  behaviour byte for byte. Each engine's main becomes `int qwen_main(argc, argv, IoChannel&)` / `int ds4_main(argc, argv, IoChannel&)`; the real
  `main()` of `strata` and `strata-dsv41` stays a 5-line wrapper with a StdioChannel, so both executables behave exactly as before.
- `strata-duo`: its own main starts each engine on its own thread with its own channel (a line queue in, a tagging serialising writer out); one
  front end reads stdin / the server's pipe, routes `model=` prefixed commands, and prefixes each output line with the engine id.
- Per-engine state: an engine context (id) selects per-engine instances of the globals above (thread_local engine id inherited by the engine's
  worker threads; `PerEngine<T>`); `expert_layout_load` returns an object; the decode timeline State becomes an object.
- Fatal handling: `request_exit` replaces exit / _Exit / abort / execv in the engines; the fallback restart (execv) is disabled in duo mode.
- GPU: one process-level `GpuBudget` replaces per-engine `cudaMemGetInfo` sizing; then the common slot arena (DESIGN in PLAN-single-engine.md).

## Milestones (each ends in a build and the answer checks; `strata` and `strata-dsv41` must stay unchanged)
1. IoChannel in; `qwen_main` / `ds4_main` wrappers. Test: byte-identical --version / --help / arg-error output, same READY / INFO lines,
   same answers on short prompts (Qwen and DeepSeek).
2. `strata-duo` skeleton: links both, starts ONE engine selected by flag (proves link, channels, shutdown). 
3. Per-engine globals (g_layout / g_spec, timeline, learner group, store_gb, diagnostics), a test that loads the same engine twice in one process.
4. Both loaded at once with a GpuBudget (fixed split), then hand-over by swapping the active model (still fixed split).
5. The common slot arena: grant / revoke pages between the models, floors, prefetch ahead of a hand-over.

## Update 20 Dec: learner globals (group 2) not needed for a Qwen + DeepSeek pair
The ~71 file-scope learner variables in src/core/expert_source.cpp (5975-7583) belong to the Qwen engine only. Checked: nothing in src/dsv41
calls or names them (ds4_layer_rule.hpp, ds4_lowrank.hpp and ds4_os.hpp mention expert_source.cpp in comments only; DeepSeek has its own
copies). With one Qwen and one DeepSeek in the process they are already per-engine, so converting them to a struct is only needed for a
second Qwen-shaped engine. Left as is. The shared code that BOTH engines call (expert layout, hadamard spec, decode timeline, store_gb,
engine threads, fatal handling) is converted (milestone 3).

## Update 20 Dec (evening): hand-over must not pause prefill or decode
Requirement (user): during a hand-over neither the incoming nor the running engine stops reading prompts or decoding.
What exists (commit "DeepSeek VRAM <reserve_mib>", and Qwen's --vram-elastic VRAM command) does NOT meet it: both run between requests, drain
what is in flight first (kvg_quiesce / adapt_quiesce), and Qwen's calls cudaDeviceSynchronize, which would stall the other engine on the card.
Measured (duo, RTX 3060): Qwen VRAM shrink 2702 -> 1362 slots in 5 ms, regrow in 67 ms; the cost is small but it is a stop.
Design that meets it:
1. The incoming engine starts at once with the slots it has; slots arrive in small steps (one VMM chunk / one 512 MiB segment per step) applied
   at the engine's own window boundary (the place its decode loop already runs quiet-point work), never a drain of the whole engine.
2. New slots are filled by the existing background paths (adaptive promotion / look-ahead), so the engine keeps decoding while they fill.
3. The outgoing engine is idle by definition; its shrink runs in the same small steps, with per-engine stream syncs (never cudaDeviceSynchronize).
4. Both engines reserve address space for a MAXIMUM arena (--arena-max-mib DeepSeek, --cache-max-mib Qwen) and map only the current grant:
   one behaviour for both engines (user: where they differ, pick one). The hand-over moves mapped chunks, not allocations.
5. Prefetch ahead of the hand-over: the incoming engine's hottest experts are mapped/filled before the outgoing one stops.
