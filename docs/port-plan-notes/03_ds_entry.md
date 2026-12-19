# 03 DeepSeek entry: main, Model, GPU ownership (branch living-ds, f4d8db9c4)

Read-only survey. All paths under /home/Projects/hotrod/Strata-living-ds/src/dsv41/. Labels: [fact] = read in code, [hyp] = hypothesis.

## 1. Structure from main to the serve loop

### 1a. main and option parsing  [fact]
- `main` at ds4_main.cpp:2512. Env self-tests run first (2514-2537: DS4_IO_SELFTEST, DS4_STANDIN_REQ_SELFTEST, DS4_RB_SELFTEST, DS4_PEN_SELFTEST, DS4_TUNE_SELFTEST, DS4_LOWRANK_SELFTEST). Each may return, so they are process-level.
- Apple-only signal hooks under DS4_BT, 2541-2547.
- Locals, not a struct: `Options o` (2548), `ids_s, dump, eos` (2549), `n, window` (2550), `spec, spec_asked` (2551), `batch_n, batch_context` (2552), `temp, cli_seed` (2553-54), `serve_mode, vision_resident, pack_info_mode` (2555-56), path strings (2557-58), `enc_w/enc_h` (2559).
- Parser loop 2560-2652: a local `val` lambda (2562-2568) that calls `std::exit(2)` (2565) on a missing value. About 60 `else if` arms. Writes go into `o` (type `strata::ds4::Options`, ds4_model.hpp:27-~120) and the globals `g_batch_gate_pct`, `g_batch_defer_pct`, `g_batch_quantum_ms`, `g_spec_depth` (main.cpp:231-236).
- `--verbose` prints to stderr (2628); `--version` prints to stdout and returns (2630); `--help` calls `usage()` (2645).
- Post-parse validation 2653-2712. Batch checks, then env reads: STRATA_BATCH_COMBINED (2679), STRATA_KV_GROW* (2702-2705), `o.profile` defaulting (2706-2711). `o.vision_only` and `o.vision_lazy` set at 2712-2713.
- `strata::ds4::Model m; m.load(o, err)` at 2714-2716. Failure prints to stderr and returns 1.
- Start lines to stderr: `m.describe()` (2720) and DSpark status (2721-2733).
- DS4_TEST_IDLE_MS sleep (2734).
- `if (serve_mode) return serve(m, eos, spec, o.dspark_conf, o.pack);` (2735). Other modes (profile_run, spec_eval, score, vision encode, CLI generate) follow in main.

### 1b. Model construction and ownership  [fact]
- `class Model` is declared at ds4_model.hpp:128. It is a pimpl (`std::unique_ptr<Impl> p_`, hpp:281). `struct Model::Impl` is at ds4_model.cu:1246.
- `Model::~Model() = default` (ds4_model.cu:18638). `Model::load` forwards to `p_->load` (18639). The Impl destructor is at 2680. Teardown at 2795-2810: `cudaSetDevice` per device, `xvmm.reset()`, `cudaFree` for each `d.allocs` entry (2804), streams and events destroyed, `cudaFreeHost` (2808).
- `Impl::load` body: 3567 to about 4550. Inside it:
  - device enumeration 3595-3601. `ids = o.gpus`, or every visible device when empty. Batch forces one device (3606-3608).
  - Per device 3610-3625: `cudaSetDevice`, a decode stream, two events, `x3::prepare`/`gg::prepare` scratch, `cudaMemGetInfo` into `d.free0` (3622), then `uma_free` (3623).
  - `vram_reserve_apply()` (3627), which reads the learned reserve file `<pack>/vram-reserve.txt` (5708-5727). The default reserve is 600 MiB (ds4_model.hpp:32 comment; `reserve_mib`).
  - Scratch `dalloc` for each device (4081-4130).
  - `place_experts` at 4546, then `card_init()` (4547), `load_experts` (4548).
  - Ring, service, prefetch, and copy threads start later in load (4661, 4665, 4678-4685, 6090 and so on).
- Other model-level state:
  - `Dev` struct at ds4_model.cu:862. It holds `id`, `st`, events, `allocs` (a `vector<void*>`), `xvmm` (a `unique_ptr<VmmRange>`, 872), and many scratch pointers.
  - `std::vector<Dev> devs` lives in Impl.
  - Host threads per device at 1154-1160 (a worker with a `std::function` job).
  - `trace_f`, `pred_f`, `xin_f` are Impl members opened from env at 2378-2382, not statics.
  - `save_profile()` writes `o.profile` (ds4_model.cu:18574, called at ds4_main.cpp:2279 when serve ends).
  - Learned files under `o.pack`: `vram-reserve.txt` (5708-5770, 6982), `expert-profile.bin`, `slots/` for conversations (ds4_main.cpp:842).
- Thread pool: `ds4_pool.hpp` `class Pool` (41) spawns `std::thread`s and pins each with `os::pin_thread` (46). `IoQueue` (156) spawns read threads. `env_switch` (179) reads env when constructed. Both are instance-scoped, not process-global.
- Threads (member declarations at 1603, 1605, 1772, 2133, 2151, 2169, 2238, 2330; starts at 4239 vector, 4661 service, 4665 pf (ahead), 6090 pc_th, 6943 warm_bg; the ring thread start is not located yet): Each is joined in the destructor, but this is not verified line by line.

### 1c. Environment reads  [fact]
- Construction time (load): most `getenv` sites in ds4_model.cu, e.g. DS4_UMA_HEADROOM_GIB (552), DS4_CPU_SMT (468), DS4_DSPARK_VRAM (8660 area), DS4_PLACE_BY_* (8569 onward), DS4_TRACE (2382), DS4_TRACE_FLUSH (2384), DS4_READAHEAD_MB (7398), DS4_IO_CPUS, DS4_LOOKAHEAD (11082).
- Function-local statics: read once per process at first use, e.g. `la_depth` (11082), `store_watch_on` (11866), `io_cpus_free` (9988), `lane_free` (10014), `cached` (9660, layout decided once), `a_mb_env` (7068), `pf` (7223), `cap` (7398).
- Per call: `ds4_main.cpp` serve reads env inside the loop. Examples: DS4_ROLLBACK (572-573), DS4_KV_REFRESH (2150-2180), DS4_REUSE_DEBUG (1516, 1562), DS4_LAST_WINDOW (1626), DS4_TOKLOG, DS4_PROF, and more.

### 1d. stdin / stdout / stderr  [fact]
- stdin: a single reader, `struct Lines` (ds4_main.cpp:123-199). `start()` (160-180) detaches a `std::thread` that loops on `std::getline(std::cin, l)` (163). It handles STOP (166-170) and QUIT (171) inline and queues everything else. It sets `eof` and `stop` at the end (175-178). Count: 1 `std::cin` site in main.cpp, 1 detached thread.
- stdout (protocol). In serve (536-2281): 41 `std::printf` calls and 28 `fflush(stdout)`. Whole main.cpp: 45 `printf(`-family calls with stdout references. Protocol lines, serve and main:
  - Startup: `m.info_lines()` (549), `INFO batch_slots=...` (556), `READY <max_ctx> stop` (559), flushed (560).
  - `NOTE sessions:` (632, via `note`).
  - `BT b t` (980, 999, 1004, 1142), `BDONE` (982), `BADM` (1321-ish, 2120, 1777, 1790), `RB R` (1048, 1993), `RB T` (1900), `T t` (1892, 1897, 2021), `DONE ...` (1776, 1789, 2034), `PP ...` (1621, 1745), `YIELDED` (1775), `ERR ...` (many, e.g. 1319, 1367, 1437, 1444, 1502, 1571, 1796, 1911, 1972, 1999), `APPENDED` (1362), `ADOPTED` (1399), `SAVEDKEPT` (1423), `RB` lines, `ERR fatal GPU error` (403 in `die_gpu_fatal`).
  - Stats line (1853-1871) printed to stdout as the reply.
- stdout in model: none. `ds4_model.cu` has 0 printf-family calls to stdout and no `std::cout`. Its only output is stderr: 327 `fprintf(stderr)` sites.
- stderr: main.cpp serve has 54 `fprintf(stderr)` sites. Whole main.cpp has about 112. Usage text (109), and the `maya ds4 serve:` banner (561) are stderr.

### 1e. Exit paths  [fact]
- `die_gpu_fatal` (ds4_main.cpp ~399-406) prints and calls `std::_Exit(3)`. This ends the whole process. On a single process holding Qwen too, a fatal DS GPU error would kill the Qwen engine.
- `std::exit(2)` in the parser (2565), the Engram layer checks (ds4_model.cu:4393 and 4409, load time), and the self-tests (5477, 11993, 15039, under env).
- `std::signal(SIGTERM/SIGINT/SIGPIPE, SIG_IGN)` (ds4_main.cpp:905-907) runs when slot keeping is on (`slot_max > 0`). It is process-wide and would also change Qwen's signal disposition.
- `std::atexit` registrations (ds4_model.cu 2426, 11133, 11170, 11186, 18100), each conditional on a debug env. Each captures statics or `this`.
- Serve returns 0 at 2280. Then `m.save_profile()` at 2279. Main returns from `serve` (2735).
- `return 0/1/2` from main as usual. `Lines` is a local in serve, but its detached reader thread keeps the `this` pointer after serve returns. A line arriving after return would touch freed state (hazard, ds4_main.cpp:179).

### 1f. Serve loop commands  [fact]
- Dispatch loop 1291-2255. Non-batch arms: `QUIT` (1300) breaks. `APPEND`/`APPENDS` (1333-1370). `SAVEKEPT`/`ADOPT` (1375-1434). `GEN`/`GENI` (1435-1446 check, body after). Batch arms (1304-1326): `BSTOP` (1305), `BYIELD` (1311, consumed by the window), `BGEN`/`BGENI` (1313-1325, rewritten into a `GEN 1` line for the slot).
- `STOP` is never seen here; `Lines` consumes it (166-170).
- The `GEN` body (after 1447) decodes with `Model::feed` and `Model::step`. It emits `T`, `DONE`, `PP` lines. The reuse and slot logic (609-2250) is large.
- Command names in the brief map as follows: GEN, GENI, BGEN, BGENI, BSTOP, BYIELD, STOP, QUIT, APPEND, APPENDS, SAVEKEPT, ADOPT, all present. There is no `ds4_main` command named otherwise.

## 2. Refactor plan (smallest edits)

Goal: `strata-dsv41` unchanged, and a callable in-process engine.

Step A, a state struct (mechanical). Move the `main` locals (2548-2559) into `struct DsCliOpts`. Move `serve`'s locals (549-2280) into `struct DsServe` as members, or keep serve as a function that takes `DsCliOpts& ` and `Model& m`. The serve body needs no logic change.

Step B, an output channel. Replace the 41 `std::printf` and 28 `fflush(stdout)` in serve (and the 45 in main) with `io.out(...)` calls on an `IoChannel` interface. Default implementation writes to stdout and flushes. A sed-level change in a single file. Stderr is 54 + 112 `fprintf(stderr)` sites. These can stay as-is at first, because they are logs. Making them go through a `io.err()` is optional and can wait until multiple engines need separate logs.

Step C, input. Replace `Lines::start()`'s `std::getline(std::cin, ...)` with `io.next_line(std::string&)`. The default implementation keeps the detached `std::thread`. The in-process version is a queue fed by the caller. Also fix the detached-thread lifetime (join or flag before serve returns). Without this fix, two engines in one process would fight over `std::cin`.

Step D, the class facade.
```cpp
// ds4_main.cpp
namespace strata::ds4 {
class Ds4Engine {
public:
    bool start(int argc, char** argv, IoChannel& io, std::string& err);  // parse + Model::load + READY line
    void handle(const std::string& line);                                 // one protocol line, outputs through io
    void shutdown();                                                      // QUIT path: save_profile, slot writes
private:
    struct Impl; std::unique_ptr<Impl> p_;
};
}
int ds4_main(int argc, char** argv, IoChannel& io);   // the old main body, called by main()
int main(int argc, char** argv) { return ds4_main(argc, argv, stdio_channel()); }
```
Problem: `serve` is one loop that blocks on `in.next(...)` (1291-1298) and calls `timed_window` between lines. `handle(line)` cannot be a plain per-line call without turning the loop inside out. The minimal path is to keep the loop and give it a blocking `IoChannel::next_line`. An in-process caller would run serve on its own thread.

Estimated size: about 60 lines for `IoChannel` and the wrapper, about 40 edited sites in main.cpp, and the `Lines` change (~40 lines). No change inside ds4_model.cu for this step.

Step E, the GPU and env globals (see section 3). Not needed for milestone 1 if the two engines use disjoint devices or the caller sizes them.

## 3. GPU resource ownership

### 3a. Allocation style  [fact]
- Every tensor goes through `dalloc` (ds4_model.cu:2822-2856). It calls `cudaSetDevice(d.id)` (2841), then `cudaMalloc` (2843) per tensor, then `cudaMemsetAsync` on `d.st` and a sync (2847-2852). It records the pointer in `d.allocs` (2854).
- Exceptions: `lend_carve` (2824-2835), which carves from a host-side arena. `xvmm` (the expert arena, `Dev::xvmm` at 872), a VMM range used only when `kv_grow` is on and the card has VMM (8737-8766). Placement uses `devs[0].xvmm` only, so device 0 is hard-coded there.
- Not VMM for the rest. Each per-layer array gets its own cudaMalloc (8254 for `vram_tab`, 4636 for `vs_dev`).
- Device assumptions:
  - Default: every visible GPU (3599-3601). Without `--gpus`, DS grabs all of them.
  - `devs[0]` appears in dozens of places (for example 2797, 2802, 2967, 8755, 9401, 14245, 17012).
  - Batch requires one device (3606-3608).

### 3b. Expert sizing  [fact]
- Free memory: `cudaMemGetInfo` at 3622 (per device, at construction), 8638 (per group, inside `place_experts`), and `uma_free` on top (544).
- `place_experts` (8476) sizes per group. `budget` is `(fr - reserve_mib<<20 - uma_extra) * o.vram_experts` (8649-8650), with `o.vram_experts` defaulting to 1.0 (hpp). There is no reservation for other users. Fraction and reserve are the only knobs.
- Per-layer `n_vram` (the count of VRAM expert slots) is set at:
  - 8558: `split_by_miss` (DS4_PLACE_BY_MISS), and 8618: `split_by_value` (DS4_PLACE_BY_VALUE, default on per the comment at 8569).
  - 8676-8678: drafter and trunk floors from `budget_t / ucount(l)`.
  - 8691-8711: `frac` split and top-up.
  - 8782-8787: `n_slots = min(n_vram, n_exp)`, and `spare_vram` takes one slot when `expert_cache` is on.
  - Not 6758 or 6832. Those lines are in `kvg_resize` (--kv-grow resize), not in placement.
- `vram_tab` (device `unsigned long long[n_exp]`, one per layer): allocated at 8254 in the per-layer loop, filled on device with `cudaMemcpy` (8886-8887) from the host table `tab` where `tab[e] = vram_base + slot*unit`. Per-window updates come from `cudaMemcpy` at 6446 and in `cache_tick_swaps` (13783).
- `vs_dev` (stand-in table, `int[n_exp]`): allocated at 4636, filled per window at 15871.
- `vram_base` (the layer's expert base pointer) is set where the slot arrays are allocated (8792-8800). The `arena_k` / `arena_sz` path (8737-8800) is the kv-grow arena.

### 3c. Effect of another engine in the same process  [fact + hyp]
- Fact: `cudaMemGetInfo` is device-wide. It reports free memory across the whole device, including allocations made by another engine in the same process. So a second engine that loads after the first already sees the reduced free figure.
- Fact: `vram_experts = 1.0` and reserve 600 MiB mean DS takes all remaining free VRAM minus 600 MiB (and any uma extra) at its load. If DS loads first, Qwen's later load finds nothing. If Qwen loads first, DS is sized by what remains. Result depends on order, not on a shared budget.
- Fact: scratch (4081-4130) is allocated before `place_experts`. So DS's own scratch comes off the top before its experts are sized.
- Fact: two engines loading concurrently would race in `cudaMemGetInfo`. Neither sees the other's in-flight allocations. This is the real hazard for a shared process.
- Hyp: the minimum hook for a shared arena is one of:
  1. A per-process `GpuBudget` object, with `reserve(bytes)` and `free()`. Replace line 8638-8650 with `budget.take(fr)`. The Qwen engine calls the same object. Loads are serialized under one mutex.
  2. Or an explicit `Options::vram_cap_bytes` (or a fraction per engine), so each engine sizes from its own slice instead of the device total. Simplest, but needs the operator to split the card.
  3. The place to decide a layer's `n_vram` is `place_experts` (8476-8800). The place to publish results is 8782-8791 (`n_slots`, `slot[]`) and 8886-8887 (`vram_tab`). A shared slot arena needs these to write into an arena handed in by the caller, not `cudaMalloc` per array.
- Also needed for shared use: `devs[0]` assumptions (~dozens of sites), `cudaSetDevice` on each thread (CUDA's current device is per thread), `atexit` handlers (fine), `_Exit` on GPU fatal (must become an error return), `std::signal` changes (must move to the process owner), and function-local statics such as `LaPool` (11124), which are shared process-wide.

## 4. Risks and test plan

Risks:
1. Fatal GPU error path calls `_Exit(3)` (ds4_main.cpp:405). Would kill the whole in-process pair.
2. `std::signal(SIG_IGN)` in serve (905-907) changes the process's signal handling for both engines.
3. Detached stdin reader (ds4_main.cpp:179) uses `this` after serve returns. Single-engine today, but unsafe once `serve` can be called repeatedly.
4. Function-local statics (`LaPool` at 11124, the `self` capture at 11132-11133, `cached` at 9660) are process-wide. Two DS instances would share one `LaPool`.
5. `std::exit` calls at 2565, 4393, 4409 (fatal in one engine kills the other).
6. `devs[0]` assumptions and `vram_base` numbering assume one device set.
7. `save_profile` and slot writes go to `o.pack`. Two engines pointed at the same pack would collide on `vram-reserve.txt`, the profile, and `slots/`.

Test plan (for strata-dsv41 unchanged):
- Build the current binary first and keep it as `dsv41.before`. Compare `--version`, `--help` text (stdout and stderr), and exit codes for a bad flag (expect 2) and a missing value (expect 2).
- Run `--serve` with a fixed input script (`READY`, `GEN 4 ...`, `QUIT`) in both binaries. Diff stdout byte-for-byte and check stderr differs only by timing. Use the DS4_TOKLOG-free path and a deterministic sampler.
- Run `--pack-info` on a pack and diff stdout.
- Self-test env (DS4_RB_SELFTEST=2, DS4_PEN_SELFTEST=2, DS4_LOWRANK_SELFTEST=2): exit codes and output unchanged.
- Batch: one `--batch 2 --serve` run with BGEN/BSTOP/BYIELD, diff the protocol lines.
- Per the project rules: do not touch ports 8095/8097/8099, no GPU use in this analysis, run tests on a quiet machine with capped memory (single engine only), and do not build unasked.

## 5. Open questions and uncertainties
- Whether the number of cudaMalloc calls (not counted) fits in the CUDA allocator without fragmentation under two engines. Not measured.
- The exact thread join order at teardown (the `Impl` destructor joins some threads; I did not verify each one).
- Whether `std::cin` can be read by two `Lines` objects safely. Assumed not, untested.
- Whether `uma_free` and `commit_charged` (Windows iGPU paths) matter on this Linux box. Assumed not.
- I did not check the Qwen engine's allocation pattern, only DS. The Qwen side needs its own brief.
