# DeepSeek-side feature checklist for the port (05_ds_features)

Source: /home/Projects/hotrod/Strata-ds at HEAD f2bad3849 (branch with dsv41 work). Read-only; nothing built or run.
Rule for the port: no feature loss. Every item below must survive in Strata-living-ds, or be explicitly retired by the user.

Method: `getenv(`, `envf`/`env_f`/`env_num`/`env_tri`/`ds4_dbg` and quoted DS4_/STRATA_ literals in src/dsv41 and serve/ (385 unique names); the flag parser at src/dsv41/ds4_main.cpp:2555-2644; stdin commands in ds4_main.cpp; server code in serve/*.py; docs/*.md; tests under tests/dsv41, tests/terminal and serve/test_*.py.
Defaults: (a) serve/engine_switches.py ROWS (curated, 38 rows), (b) docs/FEATURES-deepseek.md (generated 1 Nov 2026 at 88f3de04, so older than HEAD), (c) the code. Where none gives it, "see code" and the first site is listed.
Comments in the source are treated as claims and checked against the code where the claim matters (see the kv-grow and DS4_RING notes).
Tested: "tests N" = N test files that name the item; "docs N" = N docs/README files that name it. A name in tests does not prove a passing run.
ASCII only, per AGENTS.md.

## 0. Summary counts

- Environment names: 385 total (see section A for the per-area count).
- Engine CLI flags: 52 (section B).
- Stdin serve commands: 12 (section C).
- Server config keys and switches that only apply to arch deepseek41: 38 engine switch rows + kv_grow, dspark, pictures, parallel (no cap), batch read policy keys, slot env, DSML parser, reasoning/answer defaults (section D).
- Concept items (Engram, drafter, formats, vision, kv-grow, dense ring, LEND, ring, trace, pick, slots, others): section F.
- Docs describing DS behaviour: about 60 files (section G).
- Tests that must keep passing: section H.


## A. Environment switches (every DS getenv / envf / ds4_dbg / env_* literal in src/dsv41, plus the serve/ names)

Total 385 names. Area = my keyword grouping (first match wins); an item can belong to several areas. Default: 'eng:X' = the default the About-page table gives in serve/engine_switches.py (ROWS); this can differ from the code default (DS4_LEND: page True, code on only when the ring is requested; DS4_RING: page 0.0, serve config 32); 'unset'/value = docs/FEATURES-deepseek.md (generated 1 Nov at 88f3de04, so partly stale); 'see code' = read the site on the same line (first use shown). Tested: 'tests N' = N test files under tests/ or serve/test_*.py name it; 'docs N' = N docs/README files name it.

### A.1 Trace (DS4_TRACE and its flush/ahead/disp switches) (4)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_TRACE` | unset | src/dsv41/ds4_model.cu:2382 | - | docs 2 | `std::FILE* trace_f = std::getenv("DS4_TRACE") != nullptr ? std::fopen(std::getenv("DS4_TRA` |
| `DS4_TRACE_AHEAD` | unset | src/dsv41/ds4_model.cu:13948 | - | docs 1 | `static const bool with_ahead = std::getenv("DS4_TRACE_AHEAD") != nullptr;` |
| `DS4_TRACE_DISP` | see code | src/dsv41/ds4_model.cu:17636 | - | docs 1 | `if (ds4_dbg("DS4_TRACE_DISP")) std::fprintf(stderr, "TRACE layer %d p0=%lld T=%d\n", l.il,` |
| `DS4_TRACE_FLUSH` | see code | src/dsv41/ds4_model.cu:2384 | - | - | `const bool trace_flush = std::getenv("DS4_TRACE_FLUSH") != nullptr && std::atoi(std::geten` |

### A.2 Debug, diagnostics, self-tests (64)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_BT` | unset | src/dsv41/ds4_main.cpp:2542 | - | docs 1 | `if (std::getenv("DS4_BT")) {   // a crash prints where it was (no debugger on the Mac box)` |
| `DS4_BUSY_ALL` | unset | src/dsv41/ds4_model.cu:17304 | - | docs 1 | `BusyAll() : on(std::getenv("DS4_BUSY_ALL") != nullptr) { if (on) ds4_busy_begin(); }` |
| `DS4_CPU_LOG` | see code | src/dsv41/ds4_model.cu:11130 | - | docs 1 | `if (ds4_dbg("DS4_CPU_LOG") && !reg) {` |
| `DS4_DBG_ALL` | see code | src/dsv41/ds4_model.cu:17637 | - | - | `if (ds4_dbg("DS4_DBG_H") && mi == 0 && (l.il < 2 // ds4_dbg("DS4_DBG_ALL"))) {   // DBG` |
| `DS4_DBG_CHUNK` | see code | src/dsv41/ds4_model.cu:16910 | - | - | `if (ds4_dbg("DS4_DBG_CHUNK")) std::fprintf(stderr, "forward_chunks n %d nc %d per %d\n", n` |
| `DS4_DBG_DEVH` | see code | src/dsv41/ds4_model.cu:4107 | - | - | `if (ok && ds4_dbg("DS4_DBG_DEVH"))` |
| `DS4_DBG_EG` | see code | src/dsv41/ds4_model.cu:10902 | - | - | `if (ds4_dbg("DS4_DBG_EG") && pk.eg_hd >= 32) {   // DBG: a row whose IQ4_NL block scale is` |
| `DS4_DBG_EMB` | see code | src/dsv41/ds4_model.cu:4321 | - | - | `if (ds4_dbg("DS4_DBG_EMB")) std::fprintf(stderr,` |
| `DS4_DBG_GG` | unset | src/dsv41/ds4_gg_cpu.cpp:46 | - | docs 1 | `static bool dbg() { static const bool on = std::getenv("DS4_DBG_GG") != nullptr; return on` |
| `DS4_DBG_H` | see code | src/dsv41/ds4_model.cu:17637 | - | - | `if (ds4_dbg("DS4_DBG_H") && mi == 0 && (l.il < 2 // ds4_dbg("DS4_DBG_ALL"))) {   // DBG` |
| `DS4_DBG_IQ` | see code | src/dsv41/ds4_gguf.cu:1328 | - | - | `if (ds4_dbg("DS4_DBG_IQ") && nij > 0) {   // DBG: the low-bit matvec's first job against a` |
| `DS4_DBG_MOE` | see code | src/dsv41/ds4_model.cu:18226 | - | - | `if (ds4_dbg("DS4_DBG_MOE")) { dbg_nf("x", l.il, d.x, (size_t) T * D); dbg_nf("sg", l.il, d` |
| `DS4_DBG_Q8` | see code | src/dsv41/ds4_gguf.cu:1297 | - | - | `if (ds4_dbg("DS4_DBG_Q8") && nj[2] > 0) {   // DBG: the Q8_0 matvec's first job against a ` |
| `DS4_DBG_SLOTS` | see code | src/dsv41/ds4_model.cu:17621 | - | docs 2 | `if (ds4_dbg("DS4_DBG_SLOTS") && l.il < 2 && l.lay.fmt == gg::kFmtMXFP4) {   // DBG: a resi` |
| `DS4_DSPARK_DUMP` | unset | src/dsv41/ds4_model.cu:1384 | - | docs 1 | `std::FILE* dump_d = std::getenv("DS4_DSPARK_DUMP") ? std::fopen(std::getenv("DS4_DSPARK_DU` |
| `DS4_DUMP_H` | unset | src/dsv41/ds4_model.cu:2336 | - | docs 1 | `std::FILE* dump_h = std::getenv("DS4_DUMP_H") ? std::fopen(std::getenv("DS4_DUMP_H"), "wb"` |
| `DS4_DUMP_L` | unset | src/dsv41/ds4_model.cu:2339 | - | docs 1 | `std::FILE* dump_l = std::getenv("DS4_DUMP_L") ? std::fopen(std::getenv("DS4_DUMP_L"), "wb"` |
| `DS4_DUMP_R` | unset | src/dsv41/ds4_model.cu:2360 | - | docs 1 | `std::FILE* dump_r = std::getenv("DS4_DUMP_R") ? std::fopen(std::getenv("DS4_DUMP_R"), "wb"` |
| `DS4_DUMP_S` | unset | src/dsv41/ds4_model.cu:2342 | - | docs 1 | `std::FILE* dump_s = std::getenv("DS4_DUMP_S") ? std::fopen(std::getenv("DS4_DUMP_S"), "wb"` |
| `DS4_DUMP_S_LAYERS` | see code | src/dsv41/ds4_model.cu:2345 | - | docs 1 | `const char* e = std::getenv("DS4_DUMP_S_LAYERS");` |
| `DS4_DUMP_S_NAMES` | see code | src/dsv41/ds4_model.cu:2499 | - | docs 1 | `static const std::string names = [] { const char* e = std::getenv("DS4_DUMP_S_NAMES"); ret` |
| `DS4_DUMP_Y` | -1 | src/dsv41/ds4_model.cu:2364 | - | docs 1 | `int dump_y_layer = std::getenv("DS4_DUMP_Y") ? std::atoi(std::getenv("DS4_DUMP_Y")) : -1;` |
| `DS4_FAKE_CPU_US` | see code | src/dsv41/ds4_model.cu:18350 | - | docs 1 | `else if (ds4_dbg("DS4_FAKE_CPU_US")) std::this_thread::sleep_for(std::chrono::microseconds` |
| `DS4_FEEDLOG` | unset | src/dsv41/ds4_main.cpp:2807 | - | docs 1 | `if (std::getenv("DS4_FEEDLOG") != nullptr)   // each feed's time: the incremental turn (--` |
| `DS4_FLOW_STATS` | unset | src/dsv41/ds4_model.cu:17087 | - | docs 1 | `if (o.verbose // std::getenv("DS4_FLOW_STATS") != nullptr) {` |
| `DS4_INJECT_FATAL` | see code | src/dsv41/ds4_main.cpp:409 | - | docs 1 | `static const long n = [] { const char* v = std::getenv("DS4_INJECT_FATAL"); return v != nu` |
| `DS4_INJECT_FATAL_ONCE` | see code | src/dsv41/ds4_main.cpp:413 | - | - | `if (const char* f = std::getenv("DS4_INJECT_FATAL_ONCE"); f != nullptr && *f) {` |
| `DS4_IO_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2514 | - | docs 1 | `if (const char* st = std::getenv("DS4_IO_SELFTEST"); st != nullptr && std::atoi(st) != 0) ` |
| `DS4_IO_SELFTEST_DIR` | see code | src/dsv41/ds4_io_selftest.hpp:78 | - | docs 1 | `const char* dir_env = std::getenv("DS4_IO_SELFTEST_DIR");` |
| `DS4_IO_STATS` | see code | src/dsv41/ds4_model.cu:17115 | - | docs 1 | `if (IoQueue::env_switch("DS4_IO_STATS", true)) std::fprintf(stderr, "%s\n", c.io->delta_li` |
| `DS4_LAUNCH_CHECK` | unset | src/dsv41/ds4_launch.h:13 | - | docs 1 | `static const bool check = std::getenv("DS4_LAUNCH_CHECK") != nullptr;   // report the laun` |
| `DS4_LAYER_LOG_LAYERS` | see code | src/dsv41/ds4_model.cu:5489 | - | docs 1 | `c.verbose = env_tri("DS4_LAYER_LOG_LAYERS") == 1;` |
| `DS4_LAYER_SELFTEST` | see code | src/dsv41/ds4_model.cu:5473 | - | docs 1 | `const char* st = std::getenv("DS4_LAYER_SELFTEST");` |
| `DS4_LEARN_TIMING` | see code | src/dsv41/ds4_lalearn.cu:491 | - | docs 2 | `const char* v = std::getenv("DS4_LEARN_TIMING");` |
| `DS4_LOWRANK_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2534 | - | docs 1 | `if (const char* st = std::getenv("DS4_LOWRANK_SELFTEST"); st != nullptr && std::atoi(st) !` |
| `DS4_MV_LOG` | see code | src/dsv41/ds4_gguf.cu:1201 | - | - | `if (ds4_dbg("DS4_MV_LOG")) {   // how the engine batches its matvec jobs (one call = one q` |
| `DS4_NO_EOS` | unset | src/dsv41/ds4_main.cpp:2850 | - | docs 1 | `if ((tok == 1 && std::getenv("DS4_NO_EOS") == nullptr) // (int) out.size() >= n) break;   ` |
| `DS4_PEN_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2526 | - | docs 1 | `if (const char* st = std::getenv("DS4_PEN_SELFTEST"); st != nullptr && std::atoi(st) != 0)` |
| `DS4_PHASES` | see code | src/dsv41/ds4_model.cu:18194 | - | - | `static const bool phases = ds4_dbg("DS4_PHASES");   // debugging: where a decode layer's h` |
| `DS4_PLACE_HASH` | unset | src/dsv41/ds4_model.cu:9419 | - | docs 1 | `if (std::getenv("DS4_PLACE_HASH")) {   // debugging: which experts hold a VRAM slot, as on` |
| `DS4_PRED_DUMP` | unset | src/dsv41/ds4_model.cu:2378 | - | docs 1 | `std::FILE* pred_f = std::getenv("DS4_PRED_DUMP") != nullptr ? std::fopen(std::getenv("DS4_` |
| `DS4_PROF` | unset | src/dsv41/ds4_model.cu:2374 | - | docs 3 | `bool prof_on = std::getenv("DS4_PROF") != nullptr;` |
| `DS4_PROGRESS` | see code | src/dsv41/ds4_main.cpp:2842 | - | - | `if (ds4_dbg("DS4_PROGRESS") && out.size() % 200 == 0) {   // (sustained-run time series)` |
| `DS4_RB_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2522 | - | docs 1 | `if (const char* st = std::getenv("DS4_RB_SELFTEST"); st != nullptr && std::atoi(st) != 0) ` |
| `DS4_REUSE_DEBUG` | see code | src/dsv41/ds4_main.cpp:1516 | - | docs 1 | `if (std::getenv("DS4_REUSE_DEBUG") != nullptr && n_state > 0) {   // (diagnosis: the token` |
| `DS4_ROUND_LOG` | see code | src/dsv41/ds4_main.cpp:2461 | - | docs 1 | `if (const char* f = std::getenv("DS4_ROUND_LOG")) g_round_log = std::fopen(f, "wb");` |
| `DS4_ROUND_TIMES` | see code | src/dsv41/ds4_main.cpp:261 | - | - | `if (ds4_dbg("DS4_ROUND_TIMES") && rounds > 0)` |
| `DS4_SCORE_PREFIX` | 0 | src/dsv41/ds4_main.cpp:2338 | - | docs 1 | `const long long prefix_n = std::getenv("DS4_SCORE_PREFIX") ? std::atoll(std::getenv("DS4_S` |
| `DS4_SEQ_LOG` | see code | src/dsv41/ds4_main.cpp:2817 | - | - | `if (ds4_dbg("DS4_SEQ_LOG")) std::fprintf(stderr, "dispatch seq after the prompt: %llu\n", ` |
| `DS4_SKIP_CPU` | see code | src/dsv41/ds4_model.cu:18348 | - | - | `static const bool skip_cpu = ds4_dbg("DS4_SKIP_CPU");   // (timing only: the CPU lane's ex` |
| `DS4_SKIP_HCMEAN` | see code | src/dsv41/ds4_kernels.cu:3267 | - | - | `if (ds4_dbg("DS4_SKIP_HCMEAN")) return;` |
| `DS4_SKIP_INITPRE` | see code | src/dsv41/ds4_kernels.cu:2866 | - | - | `if (ds4_dbg("DS4_SKIP_INITPRE")) return;` |
| `DS4_STANDIN_REQ_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2518 | tests 1 | docs 1 | `if (const char* sq = std::getenv("DS4_STANDIN_REQ_SELFTEST"); sq != nullptr && std::atoi(s` |
| `DS4_SUBFIT_SELFTEST` | see code | src/dsv41/ds4_model.cu:15035 | - | docs 1 | `const char* st = std::getenv("DS4_SUBFIT_SELFTEST");` |
| `DS4_TEST_IDLE_MS` | see code | src/dsv41/ds4_main.cpp:2734 | - | docs 1 | `if (const char* idle = std::getenv("DS4_TEST_IDLE_MS")) std::this_thread::sleep_for(std::c` |
| `DS4_TLOG` | see code | src/dsv41/ds4_model.cu:2422 | - | docs 1 | `if (ds4_dbg("DS4_TLOG")) {   // the host's own phase times (what the GPU meters do not see` |
| `DS4_TLOG2` | see code | src/dsv41/ds4_model.cu:18096 | - | - | `static const bool tlog2 = ds4_dbg("DS4_TLOG2");` |
| `DS4_TOKLOG` | unset | src/dsv41/ds4_main.cpp:2880 | - | docs 1 | `if (std::getenv("DS4_TOKLOG") != nullptr && tok_ms.size() > 8) {   // the decode's tokens ` |
| `DS4_TUNE_SELFTEST` | see code | src/dsv41/ds4_main.cpp:2530 | - | docs 1 | `if (const char* st = std::getenv("DS4_TUNE_SELFTEST"); st != nullptr && std::atoi(st) != 0` |
| `DS4_XIN_DUMP` | unset | src/dsv41/ds4_model.cu:2379 | - | docs 1 | `std::FILE* xin_f = std::getenv("DS4_XIN_DUMP") != nullptr ? std::fopen(std::getenv("DS4_XI` |
| `DS4_XIN_N` | 1024 | src/dsv41/ds4_model.cu:2380 | - | docs 1 | `int xin_n = std::getenv("DS4_XIN_N") ? std::atoi(std::getenv("DS4_XIN_N")) : 1024;` |
| `DS4_XS_SELFTEST` | see code | src/dsv41/ds4_model.cu:11989 | - | docs 2 | `const char* st = std::getenv("DS4_XS_SELFTEST");` |
| `STRATA_DS4_DISK_SKIP_FROM` | see code | src/dsv41/ds4_model.cu:2260 | - | docs 2 | `const char* v = std::getenv("STRATA_DS4_DISK_SKIP_FROM");` |
| `STRATA_DS4_DISK_SKIP_W` | see code | src/dsv41/ds4_model.cu:2249 | tests 1 | docs 4 | `const char* v = std::getenv("STRATA_DS4_DISK_SKIP_W");` |

### A.3 Engram (n-gram memory rows) (4)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_EG_CHECK` | unset | src/dsv41/ds4_engram_io.hpp:215 | - | docs 1 | `static const bool check = std::getenv("DS4_EG_CHECK") != nullptr;   // (each row read buff` |
| `DS4_EG_DIRECT` | unset | src/dsv41/ds4_model.cu:4365 | - | docs 1 | `if (pk.gguf && std::getenv("DS4_EG_DIRECT") != nullptr && std::atoi(std::getenv("DS4_EG_DI` |
| `DS4_ENGRAM_CACHE_MB` | see code | src/dsv41/ds4_model.cu:4355 | - | docs 1 | `if (const char* e = std::getenv("DS4_ENGRAM_CACHE_MB")) mb = std::strtoull(e, nullptr, 10)` |
| `DS4_ENGRAM_THREADS` | unset | src/dsv41/ds4_model.cu:4350 | - | docs 2 | `if (std::getenv("DS4_ENGRAM_THREADS") == nullptr) std::fprintf(stderr, "ds4: Engram rows a` |

### A.4 DSpark drafter / speculative (9)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_DSPARK_CONF` | see code | src/dsv41/ds4_model.cu:1366 | - | docs 1 | `float conf_threshold = std::getenv("DS4_DSPARK_CONF") ? (float) std::atof(std::getenv("DS4` |
| `DS4_DSPARK_MAX` | 0 / unset | src/dsv41/ds4_model.cu:1383 | - | docs 1 | `int max_drafts = std::getenv("DS4_DSPARK_MAX") ? std::atoi(std::getenv("DS4_DSPARK_MAX")) ` |
| `DS4_DSPARK_QTEMP` | see code | src/dsv41/ds4_model.cu:1382 | - | docs 1 | `float q_temp_scale = std::getenv("DS4_DSPARK_QTEMP") ? (float) std::atof(std::getenv("DS4_` |
| `DS4_DSPARK_SAMPLE` | unset | src/dsv41/ds4_model.cu:1381 | - | docs 1 | `bool sample_drafts = std::getenv("DS4_DSPARK_SAMPLE") != nullptr && std::atoi(std::getenv(` |
| `DS4_DSPARK_VRAM` | see code | src/dsv41/ds4_model.cu:8485 | - | docs 2 | `if (const char* dv = std::getenv("DS4_DSPARK_VRAM")) {` |
| `DS4_SPEC_Q` | 0.9 | src/dsv41/ds4_model.cu:7585 | - | docs 2 | `static const double spec_q = std::getenv("DS4_SPEC_Q") ? std::atof(std::getenv("DS4_SPEC_Q` |
| `DS4_SPEC_WASTE` | 0.2 | src/dsv41/ds4_model.cu:7602 | - | docs 1 | `static const double waste = std::getenv("DS4_SPEC_WASTE") ? std::atof(std::getenv("DS4_SPE` |
| `DS4_TL_DRAFT` | unset | src/dsv41/ds4_main.cpp:277 | - | docs 1 | `static const bool only_draft = std::getenv("DS4_TL_DRAFT") != nullptr;` |
| `STRATA_DS4_DSPARK_CUM` | see code | src/dsv41/ds4_main.cpp:248 | tests 1 | docs 1 | `static const char* const e = std::getenv("STRATA_DS4_DSPARK_CUM");` |

### A.5 Ring and LEND (16)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_DENSE_RING` | see code | src/dsv41/ds4_model.cu:8045 | - | - | `const char* e = std::getenv("DS4_DENSE_RING");` |
| `DS4_LANE_SPIN_MS` | see code | src/dsv41/ds4_model.cu:13894 | - | docs 1 | `static const long spin_ms = std::getenv("DS4_LANE_SPIN_MS") ? std::atol(std::getenv("DS4_L` |
| `DS4_LEND` | eng:True | src/dsv41/ds4_model.cu:13520 | tests 1 | docs 4 | `const char* env = std::getenv("DS4_LEND");` |
| `DS4_LEND_RING` | eng:True | src/dsv41/ds4_model.cu:12803 | - | docs 4 | `if (lend_on && on_with_ring("DS4_LEND_RING")) {` |
| `DS4_RING` | eng:0.0 | src/dsv41/ds4_model.cu:12670 | tests 2 | docs 4 | `const char* env = std::getenv("DS4_RING");` |
| `DS4_RING_COST` | see code | src/dsv41/ds4_model.cu:12846 | - | docs 2 | `if (const char* v = std::getenv("DS4_RING_COST")) ring_cost = std::atoi(v) != 0;` |
| `DS4_RING_COST_EXTRA` | see code | src/dsv41/ds4_model.cu:12847 | - | docs 1 | `if (const char* v = std::getenv("DS4_RING_COST_EXTRA")) ring_cost_extra = std::max(0.0, st` |
| `DS4_RING_FAR` | see code | src/dsv41/ds4_model.cu:12780 | - | docs 1 | `if (const char* v = std::getenv("DS4_RING_FAR")) ring_far = std::atoi(v) != 0;   // (DS4_R` |
| `DS4_RING_INFLIGHT` | see code | src/dsv41/ds4_model.cu:12755 | - | docs 3 | `const char* inv = std::getenv("DS4_RING_INFLIGHT");` |
| `DS4_RING_MB` | see code | src/dsv41/ds4_model.cu:7187 | - | docs 1 | `const size_t mb = std::getenv("DS4_RING_MB") ? (size_t) std::atoi(std::getenv("DS4_RING_MB` |
| `DS4_RING_MOVE` | see code | src/dsv41/ds4_model.cu:12795 | - | docs 2 | `if (const char* v = std::getenv("DS4_RING_MOVE")) ring_move = std::atoi(v) != 0;` |
| `DS4_RING_ONLY` | see code | src/dsv41/ds4_model.cu:12785 | - | docs 2 | `if (const char* v = std::getenv("DS4_RING_ONLY")) {` |
| `DS4_RING_PIN` | eng:False | src/dsv41/ds4_model.cu:12743 | - | docs 3 | `ring_pin_on = std::getenv("DS4_RING_PIN") != nullptr && std::atoi(std::getenv("DS4_RING_PI` |
| `DS4_RING_RANKS` | see code | src/dsv41/ds4_model.cu:12779 | - | docs 2 | `if (const char* v = std::getenv("DS4_RING_RANKS")) ring_ranks = std::max(0, std::atoi(v));` |
| `DS4_RING_STICKY` | eng:True | src/dsv41/ds4_model.cu:12794 | - | docs 3 | `ring_sticky = on_with_ring("DS4_RING_STICKY");   // (on with the ring: DS4_RING_STICKY=0 f` |
| `DS4_RING_WORTH` | see code | src/dsv41/ds4_model.cu:12781 | - | docs 2 | `if (const char* v = std::getenv("DS4_RING_WORTH")) ring_worth = std::atoi(v) != 0;   // (D` |

### A.6 Prompt flow and chunked pass (pick, flow, chunk, prefill) (24)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_CHUNK` | see code | src/dsv41/ds4_model.cu:3723 | tests 1 | docs 4 | `if (prompt_par && o.prefill_chunk < 0 && chunk > 0 && std::getenv("DS4_CHUNK") == nullptr)` |
| `DS4_CHUNK_LEARN` | eng:True | src/dsv41/ds4_model.cu:5877 | tests 1 | docs 3 | `static const bool off = std::getenv("DS4_CHUNK_LEARN") != nullptr && std::atoi(std::getenv` |
| `DS4_CHUNK_MIN` | unset | src/dsv41/ds4_model.cu:3743 | - | docs 1 | `if (const char* v = std::getenv("DS4_CHUNK_MIN")) chunk_min = std::max(1, std::atoi(v));` |
| `DS4_CHUNK_READ_COST` | see code | src/dsv41/ds4_model.cu:5890 | - | docs 1 | `const double eps = std::getenv("DS4_CHUNK_READ_COST") != nullptr ? std::min(0.3, std::max(` |
| `DS4_CHUNK_SGEMM` | see code | src/dsv41/ds4_model.cu:7263 | - | docs 1 | `if (!std::getenv("DS4_CHUNK_SGEMM")) {   // the window path's fused kernel: no F32 GEMM, n` |
| `DS4_FLOW` | eng:True | src/dsv41/ds4_model.cu:4573 | tests 1 | docs 1 | `const bool flow_on = std::getenv("DS4_FLOW") == nullptr // std::atoi(std::getenv("DS4_FLOW` |
| `DS4_FLOW_DIRECT` | unset | src/dsv41/ds4_model.cu:4604 | - | docs 1 | `cp->direct = std::getenv("DS4_FLOW_DIRECT") == nullptr // std::atoi(std::getenv("DS4_FLOW_` |
| `DS4_FLOW_PUMP_WAIT` | unset | src/dsv41/ds4_model.cu:15918 | - | docs 1 | `static const bool pump_wait = std::getenv("DS4_FLOW_PUMP_WAIT") == nullptr //` |
| `DS4_FLOW_TP` | unset | src/dsv41/ds4_model.cu:4577 | - | docs 1 | `const bool flow_tp = std::getenv("DS4_FLOW_TP") != nullptr && std::atoi(std::getenv("DS4_F` |
| `DS4_MK_SPLIT` | unset | src/dsv41/ds4_model.cu:4260 | - | docs 1 | `if (mk_rows && !(std::getenv("DS4_MK_SPLIT") != nullptr && std::atoi(std::getenv("DS4_MK_S` |
| `DS4_NO_CHUNKS` | unset | src/dsv41/ds4_model.cu:3660 | - | docs 1 | `if (std::getenv("DS4_NO_CHUNKS") == nullptr) prompt_par = true;   // the chunked prompt pa` |
| `DS4_PATH_PICK` | see code | src/dsv41/ds4_model.cu:16471 | - | docs 1 | `if (const char* v = std::getenv("DS4_PATH_PICK"))` |
| `DS4_PICK` | see code | src/dsv41/ds4_model.cu:16666 | tests 2 | docs 4 | `const char* e = std::getenv("DS4_PICK");` |
| `DS4_PICK_MIN` | eng:96.0 | src/dsv41/ds4_model.cu:16659 | tests 1 | docs 3 | `pick_min_ = prompt_flow_min(std::getenv("DS4_PICK_MIN"));` |
| `DS4_SPLIT` | unset | src/dsv41/ds4_model.cu:3934 | - | docs 1 | `if (chunk > 0 && groups.size() > 1 && groups.size() <= 6 && std::getenv("DS4_SPLIT") == nu` |
| `DS4_STORE_CHUNK_SLOTS` | see code | src/dsv41/ds4_store.hpp:594 | - | docs 1 | `const char* e = std::getenv("DS4_STORE_CHUNK_SLOTS");` |
| `DS4_WARM` | eng:True | src/dsv41/ds4_model.cu:6939 | - | docs 1 | `if (chunk <= 0 // (std::getenv("DS4_WARM") && std::atoi(std::getenv("DS4_WARM")) == 0)) {` |
| `DS4_XS_PICKS` | see code | src/dsv41/ds4_model.cu:11935 | - | docs 1 | `const int xs_picks_real = std::max(1, (int) env_f("DS4_XS_PICKS", 4000.0f));      // a lay` |
| `DS4_YOCO` | see code | src/dsv41/ds4_model.cu:16850 | - | docs 1 | `const char* v = std::getenv("DS4_YOCO");` |
| `DS4_YOCO_KEEP` | 0 | src/dsv41/ds4_model.cu:16903 | - | docs 1 | `static const int keep_env = std::getenv("DS4_YOCO_KEEP") ? std::atoi(std::getenv("DS4_YOCO` |
| `STRATA_DENSE_PFGEMM` | see code | src/dsv41/ds4_model.cu:7223 | - | - | `static const bool pf = strata::ds4::dense_pfgemm_default(env_tri("STRATA_DENSE_PFGEMM"), d` |
| `STRATA_DS4_PROMPT_SKIP` | eng:'1' | src/dsv41/ds4_model.cu:16851 | - | docs 1 | `if (v == nullptr) v = std::getenv("STRATA_DS4_PROMPT_SKIP");` |
| `STRATA_PREFILL_STANDIN` | see code | src/dsv41/ds4_model.cu:5676 | tests 2 | docs 4 | `const char* on = std::getenv("STRATA_PREFILL_STANDIN");` |
| `STRATA_PROMPT_TAIL` | see code | src/dsv41/ds4_model.cu:2214 | - | docs 2 | `const bool tail_on = env_f("STRATA_PROMPT_TAIL", 0.0f) != 0.0f;` |

### A.7 Stand-ins, mask, learners, tuner, subfit, lowrank, rollback (56)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_FUSE_LEARN` | see code | src/dsv41/ds4_model.cu:1875 | - | docs 2 | `static constexpr const char* kEnvFuseLearn = "DS4_FUSE_LEARN";` |
| `DS4_FUSE_ROUTE` | see code | src/dsv41/ds4_model.cu:1876 | - | docs 2 | `static constexpr const char* kEnvFuseRoute = "DS4_FUSE_ROUTE";` |
| `DS4_LAYER_CACHE_MB` | see code | src/dsv41/ds4_model.cu:16797 | - | docs 1 | `if (const char* mb = std::getenv("DS4_LAYER_CACHE_MB")) lc_bytes = std::min(need, (size_t)` |
| `DS4_LAYER_LEARN` | see code | src/dsv41/ds4_model.cu:5487 | tests 1 | docs 1 | `c.learn = env_tri("DS4_LAYER_LEARN") == 1;` |
| `DS4_LAYER_LIVE` | see code | src/dsv41/ds4_model.cu:5484 | - | docs 2 | `c.live = env_tri("DS4_LAYER_LIVE") != 0;   // (default on, with the weight rule)` |
| `DS4_LAYER_MAJOR` | see code | src/dsv41/ds4_model.cu:16774 | - | docs 1 | `static const char* env = std::getenv("DS4_LAYER_MAJOR");` |
| `DS4_LAYER_SHARE` | see code | src/dsv41/ds4_model.cu:5485 | - | docs 1 | `const char* sh = std::getenv("DS4_LAYER_SHARE");` |
| `DS4_LAYER_SUB` | see code | src/dsv41/ds4_model.cu:5488 | - | docs 1 | `c.sub = env_tri("DS4_LAYER_SUB") == 1;` |
| `DS4_MASK` | eng:'learn' | src/dsv41/ds4_model.cu:4778 | tests 2 | docs 4 | `const char* on = std::getenv("DS4_MASK");` |
| `DS4_MASK_FIRST` | see code | src/dsv41/ds4_model.cu:4936 | - | - | `mask_first = std::getenv("DS4_MASK_FIRST") != nullptr && std::atoi(std::getenv("DS4_MASK_F` |
| `DS4_MASK_FLOOR` | see code | src/dsv41/ds4_model.cu:4808 | - | - | `if (const char* mf = std::getenv("DS4_MASK_FLOOR")) {` |
| `DS4_MASK_POOL` | see code | src/dsv41/ds4_model.cu:4849 | - | - | `mask_pool = mask_resident && std::getenv("DS4_MASK_POOL") != nullptr && std::atoi(std::get` |
| `DS4_MASK_RESIDENT` | see code | src/dsv41/ds4_model.cu:4787 | tests 1 | docs 2 | `const char* rs = std::getenv("DS4_MASK_RESIDENT");` |
| `DS4_ROLLBACK` | see code | src/dsv41/ds4_main.cpp:572 | tests 3 | docs 4 | `const char* v = std::getenv("DS4_ROLLBACK");` |
| `DS4_STANDIN_BALANCE` | eng:False | src/dsv41/ds4_model.cu:15043 | tests 1 | docs 4 | `const char* on = std::getenv("DS4_STANDIN_BALANCE");` |
| `DS4_STANDIN_DIAG` | see code | src/dsv41/ds4_model.cu:5551 | - | - | `const char* dgv = std::getenv("DS4_STANDIN_DIAG");` |
| `DS4_STANDIN_LEARN` | eng:'0' | src/dsv41/ds4_model.cu:14631 | tests 1 | docs 4 | `const char* on = std::getenv("DS4_STANDIN_LEARN");` |
| `DS4_STANDIN_POOL` | eng:True | src/dsv41/ds4_model.cu:14668 | - | docs 1 | `if (const char* pe = std::getenv("DS4_STANDIN_POOL")) pool_on = std::atoi(pe) != 0;` |
| `DS4_STANDIN_POOL_APPLY` | see code | src/dsv41/ds4_model.cu:14669 | - | docs 1 | `if (const char* pa = std::getenv("DS4_STANDIN_POOL_APPLY")) pool_apply = pool_on && std::a` |
| `DS4_STANDIN_RAM` | see code | src/dsv41/ds4_model.cu:5552 | - | - | `const char* rmv = std::getenv("DS4_STANDIN_RAM");` |
| `DS4_SUBFIT` | see code | src/dsv41/ds4_model.cu:14924 | tests 1 | docs 3 | `const char* on = std::getenv("DS4_SUBFIT");` |
| `DS4_SUBFIT_GAIN` | see code | src/dsv41/ds4_model.cu:14948 | - | docs 1 | `cfg.gain_fit = ds4sf::env_gain(std::getenv("DS4_SUBFIT_GAIN"), ds4sf::kGainFit);` |
| `DS4_SUBFIT_HOLD` | see code | src/dsv41/ds4_model.cu:14947 | - | docs 1 | `cfg.hold = ds4sf::env_int(std::getenv("DS4_SUBFIT_HOLD"), ds4sf::kDefHold, ds4sf::kMinHold` |
| `DS4_SUBFIT_PAIRS` | see code | src/dsv41/ds4_model.cu:14945 | - | docs 1 | `cfg.max_pairs = ds4sf::env_int(std::getenv("DS4_SUBFIT_PAIRS"), ds4sf::kDefPairs, 1, 8192)` |
| `DS4_SUBFIT_RANK` | see code | src/dsv41/ds4_model.cu:14944 | - | docs 1 | `cfg.rank = ds4sf::env_int(std::getenv("DS4_SUBFIT_RANK"), ds4sf::kDefRank, 1, ds4sf::kMaxR` |
| `DS4_SUBFIT_SLOTS` | see code | src/dsv41/ds4_model.cu:14946 | - | docs 1 | `cfg.max_slots = ds4sf::env_int(std::getenv("DS4_SUBFIT_SLOTS"), ds4sf::kDefSlots, 1, ds4sf` |
| `STRATA_FRAGILE_BRAKE` | see code | src/dsv41/ds4_model.cu:5579 | - | docs 3 | `const char* br = std::getenv("STRATA_FRAGILE_BRAKE");` |
| `STRATA_FRAGILE_BRAKE_LEGACY` | see code | src/dsv41/ds4_model.cu:5585 | - | - | `if (const char* bl = std::getenv("STRATA_FRAGILE_BRAKE_LEGACY")) if (std::atoi(bl) != 0) t` |
| `STRATA_FRAGILE_CLASS` | see code | src/dsv41/ds4_model.cu:5581 | - | docs 1 | `const char* cls = std::getenv("STRATA_FRAGILE_CLASS");   // Q7 (opt-in): the brake's start` |
| `STRATA_FRAGILE_CTRL_EVERY` | see code | src/dsv41/ds4_model.cu:5584 | - | - | `if (const char* ce = std::getenv("STRATA_FRAGILE_CTRL_EVERY")) tune.set_ctrl_every(std::at` |
| `STRATA_FRAGILE_EXPLORE_EVERY` | see code | src/dsv41/ds4_model.cu:5591 | - | docs 1 | `if (const char* tx = std::getenv("STRATA_FRAGILE_EXPLORE_EVERY")) tune.set_explore_every(s` |
| `STRATA_FRAGILE_K0` | unset | src/dsv41/ds4_model.cu:5575 | - | docs 2 | `fr_k = std::max(0.0f, envf("STRATA_FRAGILE_K0", 4.0f));` |
| `STRATA_FRAGILE_K_MULT` | see code | src/dsv41/ds4_model.cu:5598 | - | docs 1 | `tune.set_margin_test(want_margin, envf("STRATA_FRAGILE_K_MULT", 1.0f));` |
| `STRATA_FRAGILE_RECHECK` | see code | src/dsv41/ds4_model.cu:5570 | - | docs 4 | `const char* fr = std::getenv("STRATA_FRAGILE_RECHECK");` |
| `STRATA_LA_EXACT_W` | eng:4.0 | src/dsv41/ds4_model.cu:4745 | - | docs 4 | `const char* ew = std::getenv("STRATA_LA_EXACT_W");` |
| `STRATA_LA_LEARN` | eng:True | src/dsv41/ds4_model.cu:4728 | tests 1 | docs 4 | `const char* env = std::getenv("STRATA_LA_LEARN");` |
| `STRATA_LOWRANK` | see code | src/dsv41/ds4_model.cu:3584 | tests 1 | docs 4 | `const char* lrv = std::getenv("STRATA_LOWRANK");` |
| `STRATA_LOWRANK_BUILD` | see code | src/dsv41/ds4_model.cu:9573 | - | docs 1 | `const char* bv = std::getenv("STRATA_LOWRANK_BUILD");   // (0: copies only from a builder ` |
| `STRATA_LOWRANK_LAYERS` | see code | src/dsv41/ds4_model.cu:3586 | - | docs 1 | `const char* lv = std::getenv("STRATA_LOWRANK_LAYERS");` |
| `STRATA_PENALTY_PROMPT` | see code | src/dsv41/ds4_main.cpp:1817 | - | docs 2 | `static const bool pen_prompt = strata::ds4::penalty::counts_prompt(std::getenv("STRATA_PEN` |
| `STRATA_REQ_STANDIN_MAX_MULT` | see code | src/dsv41/ds4_standin_req.hpp:89 | - | docs 1 | `return limits_from(def_floor, std::getenv("STRATA_REQ_STANDIN_MIN_FLOOR"), std::getenv("ST` |
| `STRATA_REQ_STANDIN_MIN_FLOOR` | see code | src/dsv41/ds4_standin_req.hpp:89 | - | docs 1 | `return limits_from(def_floor, std::getenv("STRATA_REQ_STANDIN_MIN_FLOOR"), std::getenv("ST` |
| `STRATA_ROLLBACK` | see code | src/dsv41/ds4_main.cpp:573 | tests 1 | docs 4 | `if (v == nullptr) v = std::getenv("STRATA_ROLLBACK");` |
| `STRATA_ROUTE_BUDGET` | see code | src/dsv41/ds4_model.cu:5527 | - | docs 4 | `h.budget = std::max(0.0f, envf("STRATA_ROUTE_BUDGET", 0.1f));` |
| `STRATA_ROUTE_BUDGET_AUTO` | see code | src/dsv41/ds4_model.cu:5577 | - | docs 4 | `const char* au = std::getenv("STRATA_ROUTE_BUDGET_AUTO");` |
| `STRATA_ROUTE_MAXRANK` | see code | src/dsv41/ds4_model.cu:5530 | - | docs 1 | `h.maxrank = std::max(0, (int) envf("STRATA_ROUTE_MAXRANK", 0.0f));  // Q7 (opt-in, 0 = off` |
| `STRATA_ROUTE_RESIDENT_EDGE` | eng:1.0 | src/dsv41/ds4_model.cu:4803 | - | docs 1 | `const float edge = std::max(0.0f, envf("STRATA_ROUTE_RESIDENT_EDGE", 1.0f));` |
| `STRATA_ROUTE_RESIDENT_RANKS` | eng:3.0 | src/dsv41/ds4_model.cu:2253 | - | docs 3 | `const char* v = std::getenv("STRATA_ROUTE_RESIDENT_RANKS");` |
| `STRATA_ROUTE_WMAX` | see code | src/dsv41/ds4_model.cu:5529 | - | docs 1 | `h.wmax = std::max(0.0f, envf("STRATA_ROUTE_WMAX", 0.0f));           // Q7 (opt-in, 0 = off` |
| `STRATA_STANDIN` | eng:False | src/dsv41/ds4_model.cu:4780 | tests 1 | docs 4 | `const char* si = std::getenv("STRATA_STANDIN");` |
| `STRATA_STANDIN_BURST` | see code | src/dsv41/ds4_model.cu:5594 | - | docs 1 | `if (const char* sb = std::getenv("STRATA_STANDIN_BURST")) tune.set_burst(std::atoi(sb) != ` |
| `STRATA_STANDIN_SETTLE` | see code | src/dsv41/ds4_model.cu:5595 | - | docs 1 | `if (const char* ss = std::getenv("STRATA_STANDIN_SETTLE")) tune.set_settle_quiet(std::atoi` |
| `STRATA_TUNE_CUT_GUARD` | see code | src/dsv41/ds4_model.cu:5590 | - | docs 1 | `if (const char* tg = std::getenv("STRATA_TUNE_CUT_GUARD")) tune.set_cut_guard(std::atoi(tg` |
| `STRATA_TUNE_K` | see code | src/dsv41/ds4_model.cu:5596 | - | docs 1 | `const char* tk = std::getenv("STRATA_TUNE_K");` |
| `STRATA_TUNE_MIN_EFFECT` | see code | src/dsv41/ds4_model.cu:5589 | - | docs 1 | `if (const char* te = std::getenv("STRATA_TUNE_MIN_EFFECT")) tune.set_min_effect(std::atof(` |
| `STRATA_TUNE_PAIRED` | see code | src/dsv41/ds4_model.cu:5588 | - | docs 1 | `if (const char* tp = std::getenv("STRATA_TUNE_PAIRED")) tune.set_paired(std::atoi(tp) != 0` |

### A.8 Lookahead, read-ahead, swaps, cross-layer (36)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_AHEAD` | eng:'1' | src/dsv41/ds4_model.cu:1623 | tests 1 | docs 1 | `int ahead_mode = std::getenv("DS4_AHEAD") ? std::atoi(std::getenv("DS4_AHEAD")) : 1;` |
| `DS4_AHEAD_EXTRA` | 0 | src/dsv41/ds4_model.cu:1624 | - | docs 1 | `int ahead_extra = std::getenv("DS4_AHEAD_EXTRA") ? std::atoi(std::getenv("DS4_AHEAD_EXTRA"` |
| `DS4_AHEAD_ORDER` | eng:True | src/dsv41/ds4_model.cu:1961 | - | docs 1 | `bool ahead_order = std::getenv("DS4_AHEAD_ORDER") == nullptr // std::atoi(std::getenv("DS4` |
| `DS4_CACHE_BONUS` | see code | src/dsv41/ds4_model.cu:2192 | - | docs 1 | `const float c_margin = env_f("DS4_CACHE_MARGIN", 1.25f), c_bonus = env_f("DS4_CACHE_BONUS"` |
| `DS4_CACHE_DECAY` | see code | src/dsv41/ds4_model.cu:2193 | - | docs 1 | `c_decay = env_f("DS4_CACHE_DECAY", 0.9f);` |
| `DS4_CACHE_INFLIGHT` | see code | src/dsv41/ds4_model.cu:2194 | - | docs 1 | `const int c_inflight = std::max(1, (int) env_f("DS4_CACHE_INFLIGHT", (float) kMaxSwaps));` |
| `DS4_CACHE_MARGIN` | see code | src/dsv41/ds4_model.cu:2192 | - | docs 1 | `const float c_margin = env_f("DS4_CACHE_MARGIN", 1.25f), c_bonus = env_f("DS4_CACHE_BONUS"` |
| `DS4_CACHE_THREADS` | 1 | src/dsv41/ds4_model.cu:4671 | - | docs 1 | `const int nt = std::max(1, std::min(c_inflight, std::getenv("DS4_CACHE_THREADS") ? std::at` |
| `DS4_CHECK_SWAPS` | unset | src/dsv41/ds4_model.cu:2333 | - | docs 4 | `bool check_swaps = std::getenv("DS4_CHECK_SWAPS") != nullptr;` |
| `DS4_CROSS_SWAP` | eng:True | src/dsv41/ds4_model.cu:11932 | - | docs 4 | `const bool xs_cross_req = !kvg_on && env_f("DS4_CROSS_SWAP", 1.0f) != 0.0f;   // (default ` |
| `DS4_IQ_PF_COLD` | unset | src/dsv41/ds4_model.cu:11182 | - | docs 1 | `static const bool pf_all = std::getenv("DS4_IQ_PF_COLD") == nullptr // std::atoi(std::gete` |
| `DS4_LA_AHEAD2` | see code | src/dsv41/ds4_model.cu:1627 | - | docs 2 | `bool la_ahead2 = std::getenv("DS4_LA_AHEAD2") != nullptr && std::atoi(std::getenv("DS4_LA_` |
| `DS4_LA_MAX` | 4 | src/dsv41/ds4_model.cu:11142 | - | docs 1 | `static const int cap = std::getenv("DS4_LA_MAX") ? std::atoi(std::getenv("DS4_LA_MAX")) : ` |
| `DS4_LA_THREADS` | 3 | src/dsv41/ds4_model.cu:11090 | - | docs 1 | `const int nth = std::getenv("DS4_LA_THREADS") ? std::atoi(std::getenv("DS4_LA_THREADS")) :` |
| `DS4_LOOKAHEAD` | 0 | src/dsv41/ds4_model.cu:11082 | - | docs 1 | `static const int d = std::getenv("DS4_LOOKAHEAD") ? std::atoi(std::getenv("DS4_LOOKAHEAD")` |
| `DS4_MISS_SPLIT` | unset | src/dsv41/ds4_model.cu:11327 | - | docs 1 | `static const bool split = std::getenv("DS4_MISS_SPLIT") == nullptr // std::atoi(std::geten` |
| `DS4_RA_ORDER` | eng:True | src/dsv41/ds4_pool.hpp:185 | - | docs 3 | `edf_ = env_switch("DS4_RA_ORDER", true);` |
| `DS4_RA_YIELD` | see code | src/dsv41/ds4_pool.hpp:186 | - | docs 3 | `yield_ = env_switch("DS4_RA_YIELD", false);` |
| `DS4_READAHEAD_MB` | eng:2048.0 | src/dsv41/ds4_model.cu:7398 | - | docs 1 | `static const double cap = (std::getenv("DS4_READAHEAD_MB") ? std::atof(std::getenv("DS4_RE` |
| `DS4_SERIAL_PREFETCH` | unset | src/dsv41/ds4_model.cu:11198 | - | docs 1 | `} else if (pf_all && want.size() > 1 && std::getenv("DS4_SERIAL_PREFETCH") == nullptr) {` |
| `DS4_SETTLE_MS` | see code | src/dsv41/ds4_model.cu:11728 | - | docs 2 | `static const double budget = env_f("DS4_SETTLE_MS", 6000.0f);` |
| `DS4_SETTLE_STORE` | see code | src/dsv41/ds4_model.cu:11746 | - | docs 1 | `if (store && env_f("DS4_SETTLE_STORE", strata::ds4::settle_store_default(defaults_026())) ` |
| `DS4_SLOT_SHARE` | eng:True | src/dsv41/ds4_model.cu:11933 | - | docs 4 | `const bool xs_share_req = !kvg_on && env_f("DS4_SLOT_SHARE", 1.0f) != 0.0f;   // (default ` |
| `DS4_SWAP2_COLD` | see code | src/dsv41/ds4_model.cu:2206 | - | docs 1 | `const float swap2_min = env_f("DS4_SWAP2_MIN", kSwap2MinDefault), swap2_cold = env_f("DS4_` |
| `DS4_SWAP2_GAP` | see code | src/dsv41/ds4_model.cu:2207 | - | docs 1 | `swap2_gap = env_f("DS4_SWAP2_GAP", kSwap2GapDefault);` |
| `DS4_SWAP2_MAX` | see code | src/dsv41/ds4_model.cu:2205 | - | docs 1 | `const int swap2_max = std::max(0, (int) env_f("DS4_SWAP2_MAX", (float) kSwap2MaxDefault));` |
| `DS4_SWAP2_MIN` | see code | src/dsv41/ds4_model.cu:2206 | - | docs 1 | `const float swap2_min = env_f("DS4_SWAP2_MIN", kSwap2MinDefault), swap2_cold = env_f("DS4_` |
| `DS4_SWAP_SECOND_PASS` | eng:True | src/dsv41/ds4_model.cu:2204 | tests 1 | docs 4 | `const bool swap2_on = env_f("DS4_SWAP_SECOND_PASS", 1.0f) != 0.0f;   // (default ON; =0 of` |
| `DS4_XS_BUDGET` | eng:0.1 | src/dsv41/ds4_model.cu:11936 | - | docs 1 | `const float xs_budget_frac = env_f("DS4_XS_BUDGET", 0.10f);                       // the c` |
| `DS4_XS_CLAMP_HI` | see code | src/dsv41/ds4_model.cu:11937 | - | - | `const float xs_clamp_lo = env_f("DS4_XS_CLAMP_LO", 0.5f), xs_clamp_hi = env_f("DS4_XS_CLAM` |
| `DS4_XS_CLAMP_LO` | see code | src/dsv41/ds4_model.cu:11937 | - | docs 1 | `const float xs_clamp_lo = env_f("DS4_XS_CLAMP_LO", 0.5f), xs_clamp_hi = env_f("DS4_XS_CLAM` |
| `DS4_XS_IDLE` | see code | src/dsv41/ds4_model.cu:11938 | - | docs 1 | `const int xs_idle_max = std::max(1, (int) env_f("DS4_XS_IDLE", 6.0f));            // calm ` |
| `DS4_XS_PROBE` | see code | src/dsv41/ds4_model.cu:11941 | - | docs 1 | `const int xs_probe = std::max(1, (int) env_f("DS4_XS_PROBE", 4.0f));              // swaps` |
| `DS4_XS_TOL` | see code | src/dsv41/ds4_model.cu:11940 | - | docs 1 | `const float xs_tol_frac = env_f("DS4_XS_TOL", 0.05f);                             // a lay` |
| `DS4_XS_WAKE` | see code | src/dsv41/ds4_model.cu:11939 | - | docs 1 | `const float xs_wake_frac = env_f("DS4_XS_WAKE", 0.10f);                           // a lay` |
| `STRATA_LA_TAIL_READ` | see code | src/dsv41/ds4_model.cu:5928 | - | docs 4 | `if (const char* v = std::getenv("STRATA_LA_TAIL_READ")) la_tail_read = std::max(0, std::mi` |

### A.9 Expert store, copies, SSD/RAM tiers, IO (36)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_ASYNC` | unset | src/dsv41/ds4_model.cu:1609 | tests 2 | docs 4 | `bool sync_decode = std::getenv("DS4_ASYNC") == nullptr;` |
| `DS4_ASYNC_T` | 8 | src/dsv41/ds4_model.cu:1616 | tests 2 | docs 4 | `int async_max_t = std::getenv("DS4_ASYNC_T") ? std::atoi(std::getenv("DS4_ASYNC_T")) : 8; ` |
| `DS4_COPY_ALL` | see code | src/dsv41/ds4_model.cu:9453 | - | docs 2 | `if (const char* v = std::getenv("DS4_COPY_ALL")) return std::atoi(v) != 0 && ram_avail() !` |
| `DS4_COPY_GB` | see code | src/dsv41/ds4_model.cu:9098 | - | docs 1 | `if (const char* v = std::getenv("DS4_COPY_GB")) budget = std::atof(v) * 1e9;` |
| `DS4_COPY_HUGETLB` | unset | src/dsv41/ds4_model.cu:9086 | tests 2 | docs 1 | `const bool huge_arena = strata::ds4::copy_hugetlb_default(env_tri("DS4_COPY_HUGETLB"), (do` |
| `DS4_COPY_NUMA` | see code | src/dsv41/ds4_model.cu:9118 | - | docs 1 | `if (const char* v = std::getenv("DS4_COPY_NUMA"))   // (0 / 1: one part; 2: two, even on o` |
| `DS4_COPY_PIN` | eng:'auto' | src/dsv41/ds4_model.cu:9252 | tests 2 | docs 1 | `const bool pin_copies = strata::ds4::copy_pin_default(env_tri("DS4_COPY_PIN"), arena_all_h` |
| `DS4_COPY_PIN_RO` | unset | src/dsv41/ds4_model.cu:9255 | - | docs 1 | `const bool ro = std::getenv("DS4_COPY_PIN_RO") != nullptr && std::atoi(std::getenv("DS4_CO` |
| `DS4_IO_CPUS` | see code | src/dsv41/ds4_model.cu:9989 | tests 1 | docs 2 | `const char* v = std::getenv("DS4_IO_CPUS");` |
| `DS4_IO_GUESS_MAX` | see code | src/dsv41/ds4_pool.hpp:195 | - | docs 2 | `const char* v = std::getenv("DS4_IO_GUESS_MAX");` |
| `DS4_PCIE_BALANCE` | see code | src/dsv41/ds4_model.cu:6038 | - | docs 1 | `const char* v = std::getenv("DS4_PCIE_BALANCE");` |
| `DS4_READERS` | eng:None | src/dsv41/ds4_model.cu:4569 | tests 1 | docs 4 | `const char* nr = std::getenv("DS4_READERS");` |
| `DS4_STORE_BG` | see code | src/dsv41/ds4_model.cu:9898 | - | docs 1 | `const size_t first = !(std::getenv("DS4_STORE_BG") && std::atoi(std::getenv("DS4_STORE_BG"` |
| `DS4_STORE_EARLY` | see code | src/dsv41/ds4_model.cu:5929 | - | docs 3 | `if (const char* v = std::getenv("DS4_STORE_EARLY")) store_early = std::max(0, std::atoi(v)` |
| `DS4_STORE_FLOOR_GB` | 8.0 | src/dsv41/ds4_model.cu:9733 | - | docs 1 | `cfg.floor_bytes = (size_t) (std::getenv("DS4_STORE_FLOOR_GB") ? std::atof(std::getenv("DS4` |
| `DS4_STORE_GB` | eng:None | src/dsv41/ds4_model.cu:9452 | - | docs 1 | `if (!pk.gguf // o.mmap_experts >= 0 // o.ssd_cache_gb >= 0.0 // std::getenv("DS4_STORE_GB"` |
| `DS4_STORE_HEADROOM_GB` | see code | src/dsv41/ds4_model.cu:9537 | - | docs 2 | `if (const char* v = std::getenv("DS4_STORE_HEADROOM_GB")) {` |
| `DS4_STORE_POLICY` | see code | src/dsv41/ds4_model.cu:9734 | - | docs 1 | `cfg.policy = (ExpertStore::Policy) (std::getenv("DS4_STORE_POLICY") ? std::atoi(std::geten` |
| `DS4_STORE_PREGROW` | unset | src/dsv41/ds4_store.hpp:111 | - | docs 1 | `const bool pregrow = (cfg_.map_chunk // cfg_.pin_chunk) && !(std::getenv("DS4_STORE_PREGRO` |
| `DS4_STORE_PRELOAD` | unset | src/dsv41/ds4_model.cu:9852 | - | docs 1 | `if (std::getenv("DS4_STORE_PRELOAD") && std::atoi(std::getenv("DS4_STORE_PRELOAD")) == 0) ` |
| `DS4_STORE_PROTECT` | see code | src/dsv41/ds4_model.cu:9812 | - | docs 2 | `if (const char* pv = std::getenv("DS4_STORE_PROTECT"); pv != nullptr && std::atoi(pv) != 0` |
| `DS4_STORE_PUT` | see code | src/dsv41/ds4_model.cu:11682 | tests 2 | - | `} else if (ok && store && l.nm == 1 && l.lay.fmt == gg::kFmtMXFP4 && strata::ds4::store_fe` |
| `DS4_STORE_RESERVE` | 192 | src/dsv41/ds4_model.cu:9736 | - | docs 1 | `cfg.reserve = (size_t) (std::getenv("DS4_STORE_RESERVE") ? std::atoi(std::getenv("DS4_STOR` |
| `DS4_STORE_SPARE` | eng:True | src/dsv41/ds4_model.cu:9875 | tests 2 | - | `if (strata::ds4::store_feature_default(env_tri("DS4_STORE_SPARE"), defaults_026())) {` |
| `DS4_STORE_THREADS` | 8 | src/dsv41/ds4_model.cu:9732 | - | docs 1 | `cfg.threads = std::getenv("DS4_STORE_THREADS") ? std::atoi(std::getenv("DS4_STORE_THREADS"` |
| `DS4_STORE_WATCH` | see code | src/dsv41/ds4_model.cu:11867 | - | - | `const char* v = std::getenv("DS4_STORE_WATCH");` |
| `DS4_STORE_ZC` | unset | src/dsv41/ds4_model.cu:9741 | - | docs 2 | `const bool want_zc = std::getenv("DS4_STORE_ZC") && std::atoi(std::getenv("DS4_STORE_ZC"))` |
| `DS4_STORE_ZC_FRAC` | 50 | src/dsv41/ds4_model.cu:9737 | - | docs 1 | `cfg.vis_percent = std::getenv("DS4_STORE_ZC_FRAC") ? std::atoi(std::getenv("DS4_STORE_ZC_F` |
| `DS4_SYNC` | unset | src/dsv41/ds4_model.cu:1611 | - | docs 1 | `bool sync_decode = std::getenv("DS4_SYNC") != nullptr;` |
| `DS4_SYNC_WIN` | see code | src/dsv41/ds4_model.cu:17418 | - | - | `if (ds4_dbg("DS4_SYNC_WIN")) cudaDeviceSynchronize();` |
| `DS4_ZC` | unset | src/dsv41/ds4_model.cu:8365 | - | docs 1 | `static const bool on = std::getenv("DS4_ZC") != nullptr;   // (measured: no faster than th` |
| `DS4_ZC_COARSE` | unset | src/dsv41/ds4_model.cu:9761 | - | docs 1 | `if (std::getenv("DS4_ZC_COARSE") && std::atoi(std::getenv("DS4_ZC_COARSE")) != 0) reg_flag` |
| `STRATA_DS4_A_MB` | see code | src/dsv41/ds4_model.cu:7069 | tests 1 | docs 1 | `const char* v = std::getenv("STRATA_DS4_A_MB");` |
| `STRATA_DS4_LANE_FREE` | see code | src/dsv41/ds4_model.cu:10015 | - | docs 1 | `const char* v = std::getenv("STRATA_DS4_LANE_FREE");` |
| `STRATA_DS4_RAM_TIER` | unset | src/dsv41/ds4_model.cu:2240 | - | docs 1 | `bool ram_tier = std::getenv("STRATA_DS4_RAM_TIER") != nullptr && std::atoi(std::getenv("ST` |
| `STRATA_RESIDENCY_FILE` | see code | src/dsv41/ds4_model.cu:11820 | tests 2 | docs 2 | `static const char* file = std::getenv("STRATA_RESIDENCY_FILE");` |

### A.10 KV, cache growth, sessions, slots (19)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4SLOT1` | see code | src/dsv41/ds4_model.cu:10274 | - | - | `static constexpr uint64_t kSlotMagic = 0x31544f4c53345344ull;   // "DS4SLOT1" (little endi` |
| `DS4_ATTN_SLAB` | see code | src/dsv41/ds4_model.cu:7081 | tests 2 | docs 1 | `if (const char* v = std::getenv("DS4_ATTN_SLAB")) env = std::max(0, std::atoi(v));` |
| `DS4_KV_REFRESH` | see code | src/dsv41/ds4_main.cpp:2150 | tests 1 | docs 4 | `const char* v = std::getenv("DS4_KV_REFRESH");` |
| `DS4_KV_REFRESH_IDLE_MS` | see code | src/dsv41/ds4_main.cpp:2158 | - | docs 1 | `const char* v = std::getenv("DS4_KV_REFRESH_IDLE_MS");` |
| `DS4_KV_REFRESH_MAX_WAIT_S` | see code | src/dsv41/ds4_main.cpp:2180 | - | docs 1 | `const char* v = std::getenv("DS4_KV_REFRESH_MAX_WAIT_S");` |
| `STRATA_DS4_REUSE` | eng:True | src/dsv41/ds4_main.cpp:613 | - | docs 2 | `const bool reuse = std::getenv("STRATA_DS4_REUSE") == nullptr // std::atoi(std::getenv("ST` |
| `STRATA_DS4_SLOT_CAP` | see code | src/dsv41/ds4_main.cpp:614 | - | docs 1 | `int slot_max = slot_keep ? std::max(0, (int) env_num("STRATA_DS4_SLOT_CAP", 4)) : 0;` |
| `STRATA_DS4_SLOT_DAYS` | see code | src/dsv41/ds4_main.cpp:616 | - | - | `const double slot_days = env_num("STRATA_DS4_SLOT_DAYS", 7);` |
| `STRATA_DS4_SLOT_DIR` | see code | src/dsv41/ds4_main.cpp:842 | tests 1 | docs 4 | `slot_dir = std::getenv("STRATA_DS4_SLOT_DIR") ? std::filesystem::path(std::getenv("STRATA_` |
| `STRATA_DS4_SLOT_GB` | eng:2.0 | src/dsv41/ds4_main.cpp:617 | tests 1 | docs 1 | `const uint64_t slot_budget = (uint64_t) (env_num("STRATA_DS4_SLOT_GB", 16) * 1073741824.0)` |
| `STRATA_DS4_SLOT_KEEP` | eng:True | src/dsv41/ds4_main.cpp:612 | tests 2 | docs 4 | `const bool slot_keep = std::getenv("STRATA_DS4_SLOT_KEEP") != nullptr && std::atoi(std::ge` |
| `STRATA_DS4_SLOT_MIN` | see code | src/dsv41/ds4_main.cpp:615 | - | - | `const size_t slot_min = (size_t) std::max(1.0, env_num("STRATA_DS4_SLOT_MIN", 1024));` |
| `STRATA_KV_GROW` | see code | src/dsv41/ds4_main.cpp:2702 | - | docs 2 | `if (const char* ev = std::getenv("STRATA_KV_GROW"); ev != nullptr && ev[0] != '\0') o.kv_g` |
| `STRATA_KV_GROW_CHECK` | see code | src/dsv41/ds4_model.cu:6349 | - | docs 1 | `const char* cv = std::getenv("STRATA_KV_GROW_CHECK");` |
| `STRATA_KV_GROW_FLOOR` | see code | src/dsv41/ds4_main.cpp:2705 | - | docs 1 | `if (const char* v = std::getenv("STRATA_KV_GROW_FLOOR"); v != nullptr && std::atoll(v) > 0` |
| `STRATA_KV_GROW_HOLD` | see code | src/dsv41/ds4_model.cu:6347 | - | docs 1 | `const char* hv = std::getenv("STRATA_KV_GROW_HOLD");` |
| `STRATA_KV_GROW_INIT` | see code | src/dsv41/ds4_main.cpp:2703 | - | docs 1 | `if (const char* v = std::getenv("STRATA_KV_GROW_INIT"); v != nullptr && std::atoll(v) > 0)` |
| `STRATA_KV_GROW_STEP` | see code | src/dsv41/ds4_main.cpp:2704 | - | docs 1 | `if (const char* v = std::getenv("STRATA_KV_GROW_STEP"); v != nullptr && std::atoll(v) > 0)` |
| `STRATA_KV_HOST` | eng:'auto' | src/dsv41/ds4_model.cu:1529 | - | docs 4 | `const int kvh = kv_host >= 0 ? kv_host : (std::getenv("STRATA_KV_HOST") != nullptr ? (std:` |

### A.11 Batch (--batch) (3)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_NO_Q8_BATCH` | unset | src/dsv41/ds4_gguf.cu:258 | - | docs 1 | `if (!single && std::getenv("DS4_NO_Q8_BATCH") == nullptr) {   // the call's roundings in o` |
| `STRATA_BATCH_COMBINED` | see code | src/dsv41/ds4_main.cpp:1067 | - | docs 3 | `const bool combined = batched && !rb_on && std::getenv("STRATA_BATCH_COMBINED") != nullptr` |
| `STRATA_BATCH_DECODE_SHARE` | see code | src/dsv41/ds4_main.cpp:1071 | - | docs 4 | `const char* share_env = std::getenv("STRATA_BATCH_DECODE_SHARE");` |

### A.12 Placement, VRAM, memory, platform (Metal, UMA, CPU) (14)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4_CPU_SMT` | see code | src/dsv41/ds4_model.cu:468 | - | docs 1 | `const char* v = std::getenv("DS4_CPU_SMT");` |
| `DS4_HEAD_PER` | see code | src/dsv41/ds4_model.cu:17232 | - | docs 1 | `const int per = d.head.fmt != 0 ? (std::getenv("DS4_HEAD_PER") ? std::atoi(std::getenv("DS` |
| `DS4_IQ_AVX2` | see code | src/dsv41/ds4_iq_cpu.cpp:494 | - | docs 1 | `const char* v = std::getenv("DS4_IQ_AVX2");   // (=1: the AVX2 rows on an AVX-512 CPU, to ` |
| `DS4_NO_AUTO_VX` | unset | src/dsv41/ds4_model.cu:8652 | - | docs 1 | `if (o.vram_experts_auto && std::getenv("DS4_NO_AUTO_VX") == nullptr) {` |
| `DS4_PLACE_BY_MISS` | see code | src/dsv41/ds4_model.cu:18455 | - | docs 2 | `const char* v = std::getenv("DS4_PLACE_BY_MISS");` |
| `DS4_PLACE_BY_VALUE` | eng:True | src/dsv41/ds4_model.cu:8573 | - | docs 2 | `const bool place_val_on = env_f("DS4_PLACE_BY_VALUE", 1.0f) != 0.0f;` |
| `DS4_TP_ALIGN` | 128 | src/dsv41/ds4_model.cu:3639 | - | docs 1 | `while (tp > 1 && (g.ff % tp != 0 // (g.ff / tp) % blk != 0 // (g.ff / tp) % (std::getenv("` |
| `DS4_UMA_GPU_RESERVE_GB` | see code | src/dsv41/ds4_model.cu:8647 | - | docs 1 | `if (const char* v = std::getenv("DS4_UMA_GPU_RESERVE_GB")) uma_extra = std::atof(v) * (dou` |
| `DS4_UMA_HEADROOM_GIB` | see code | src/dsv41/ds4_model.cu:552 | - | docs 2 | `const char* h = std::getenv("DS4_UMA_HEADROOM_GIB");` |
| `STRATA_DS4_HIPK` | 0 | src/dsv41/ds4_iq_hip.inc:260 | tests 1 | docs 1 | `const char* e = std::getenv("STRATA_DS4_HIPK");` |
| `STRATA_FORCE_AVX2` | see code | src/dsv41/vendor/exl3_cpu.cpp:1030 | - | docs 1 | `const char* f = std::getenv("STRATA_FORCE_AVX2");` |
| `STRATA_METAL_KEEP_FREE_GB` | see code | src/dsv41/ds4_model.cu:8331 | - | docs 2 | `if (const char* e = std::getenv("STRATA_METAL_KEEP_FREE_GB")) keep = std::atof(e) * gb;` |
| `STRATA_METAL_LEAVE_SHARE` | see code | src/dsv41/ds4_model.cu:8333 | - | docs 2 | `if (const char* e = std::getenv("STRATA_METAL_LEAVE_SHARE")) share = std::atof(e);` |
| `STRATA_METAL_NEIGHBOURS` | see code | src/dsv41/ds4_model.cu:8346 | - | docs 1 | `const char* ne = std::getenv("STRATA_METAL_NEIGHBOURS");` |

### A.13 Other (35)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `DS4META2` | see code | src/dsv41/ds4_slotmeta.hpp:5 | - | - | `// Slot .meta layout (little endian), "DS4META2":` |
| `DS4_AR_F16` | see code | src/dsv41/ds4_kernels.cu:3384 | - | docs 1 | `const char* e = std::getenv("DS4_AR_F16");` |
| `DS4_ATTN_SPLIT` | see code | src/dsv41/ds4_kernels.cu:2585 | - | docs 1 | `const char* e = std::getenv("DS4_ATTN_SPLIT");` |
| `DS4_COMMIT_CAP_GB` | unset | src/dsv41/ds4_model.cu:2299 | - | docs 1 | `if (const char* v = std::getenv("DS4_COMMIT_CAP_GB")) avail = std::min(avail, std::atof(v)` |
| `DS4_DEFAULTS` | see code | src/dsv41/ds4_experts_rule.hpp:26 | tests 2 | docs 4 | `static const bool on = is_026_token(std::getenv("DS4_DEFAULTS"));` |
| `DS4_DQ_OLD` | see code | src/dsv41/ds4_iq.cu:1401 | tests 1 | docs 1 | `const char* dq_env = std::getenv("DS4_DQ_OLD");` |
| `DS4_FAST_ATTN` | see code | src/dsv41/ds4_kernels.cu:2617 | tests 2 | docs 1 | `const char* e = std::getenv("DS4_FAST_ATTN");` |
| `DS4_GG_IQ256` | see code | src/dsv41/ds4_gg_cpu.cpp:205 | tests 1 | docs 1 | `const char* v = std::getenv("DS4_GG_IQ256");` |
| `DS4_GG_IQ512` | see code | src/dsv41/ds4_gg_cpu.cpp:184 | - | docs 1 | `const char* v = std::getenv("DS4_GG_IQ512");` |
| `DS4_GG_VERBOSE` | see code | src/dsv41/ds4_gg_cpu.cpp:142 | - | docs 1 | `if (dbg() // std::getenv("DS4_GG_VERBOSE")) std::fprintf(stderr, "ds4: CPU lane type %d: A` |
| `DS4_IQ_CTA_PER_SM` | see code | src/dsv41/ds4_iq.cu:1140 | - | docs 1 | `if (const char* e = std::getenv("DS4_IQ_CTA_PER_SM")) per = std::min(per, std::max(1, std:` |
| `DS4_IQ_GATHER` | see code | src/dsv41/ds4_iq_cpu.cpp:644 | - | docs 1 | `const char* gt = std::getenv("DS4_IQ_GATHER");` |
| `DS4_IQ_MAX_SMS` | see code | src/dsv41/ds4_iq.cu:1139 | - | docs 1 | `if (const char* e = std::getenv("DS4_IQ_MAX_SMS")) sms = std::min(sms, std::max(1, std::at` |
| `DS4_IQ_OWN` | see code | src/dsv41/ds4_iq_cpu.cpp:640 | - | docs 1 | `const char* v = std::getenv("DS4_IQ_OWN");` |
| `DS4_IQ_VERBOSE` | unset | src/dsv41/ds4_iq_cpu.cpp:680 | - | docs 1 | `if (std::getenv("DS4_IQ_VERBOSE") != nullptr)` |
| `DS4_LAST_WINDOW` | unset | src/dsv41/ds4_main.cpp:1626 | - | docs 1 | `static const bool last_window = std::getenv("DS4_LAST_WINDOW") != nullptr;` |
| `DS4_MAC_BUFFERED_READS` | unset | src/dsv41/ds4_os.hpp:103 | - | docs 1 | `if (std::getenv("DS4_MAC_BUFFERED_READS") == nullptr) fcntl(fd, F_NOCACHE, 1);` |
| `DS4_MOE_TOKEN` | unset | src/dsv41/ds4_model.cu:1615 | - | docs 1 | `bool moe_token_path = std::getenv("DS4_MOE_TOKEN") == nullptr // std::atoi(std::getenv("DS` |
| `DS4_MX_PF` | see code | src/dsv41/ds4_gguf_cpu.cpp:324 | - | docs 1 | `const char* f = std::getenv("DS4_MX_PF");` |
| `DS4_MX_TIER` | see code | src/dsv41/ds4_gguf_cpu.cpp:269 | - | docs 1 | `if (const char* f = std::getenv("DS4_MX_TIER"))` |
| `DS4_PF_ALL` | see code | src/dsv41/ds4_os.hpp:409 | - | docs 1 | `const char* v = std::getenv("DS4_PF_ALL");` |
| `DS4_QUANT_NODEDUP` | unset | src/dsv41/ds4_gguf.cu:242 | - | docs 1 | `static const bool nodedup = std::getenv("DS4_QUANT_NODEDUP") != nullptr;` |
| `DS4_QUANT_SINGLE` | unset | src/dsv41/ds4_gguf.cu:256 | - | docs 1 | `static const bool single = std::getenv("DS4_QUANT_SINGLE") != nullptr;` |
| `DS4_TIMER_MS` | see code | src/dsv41/ds4_os.hpp:54 | - | docs 1 | `const char* v = std::getenv("DS4_TIMER_MS");` |
| `DS4_TOPK` | see code | src/dsv41/ds4_experts_rule.hpp:149 | tests 1 | docs 1 | `if (const char* v = std::getenv("DS4_TOPK")) {` |
| `DS4_WINDOWS` | unset | src/dsv41/ds4_model.cu:3658 | - | docs 1 | `std::getenv("DS4_WINDOWS") == nullptr);` |
| `DS4_WIN_DIRECT` | see code | src/dsv41/ds4_os.hpp:90 | - | docs 1 | `const char* v = std::getenv("DS4_WIN_DIRECT");` |
| `DS4_WIN_SUBMIT` | see code | src/dsv41/ds4_kernels.cu:3356 | - | docs 1 | `const char* v = std::getenv("DS4_WIN_SUBMIT");` |
| `STRATA_DS4_NO_LIGHT` | see code | src/dsv41/ds4_iq.cu:1229 | - | docs 1 | `const char* v = std::getenv("STRATA_DS4_NO_LIGHT");` |
| `STRATA_DS4_NO_TC` | see code | src/dsv41/ds4_gguf.cu:1039 | - | docs 1 | `const char* v = std::getenv("STRATA_DS4_NO_TC");` |
| `STRATA_DS4_TQ_WORDS` | see code | src/dsv41/ds4_tq.cu:473 | - | docs 1 | `const char* e = std::getenv("STRATA_DS4_TQ_WORDS");` |
| `STRATA_DS4_X16` | see code | src/dsv41/ds4_iq_hip_r.inc:219 | - | docs 1 | `const char* v = std::getenv("STRATA_DS4_X16");` |
| `STRATA_GLM_EXL3_DECODE` | see code | src/dsv41/vendor/exl3.cu:1287 | - | docs 1 | `const char* v = std::getenv("STRATA_GLM_EXL3_DECODE");` |
| `STRATA_TIMELINE_CTL` | see code | src/dsv41/ds4_timeline.hpp:198 | tests 3 | docs 1 | `const char* ctl = std::getenv("STRATA_TIMELINE_CTL");` |
| `STRATA_TIMELINE_FILE` | see code | src/dsv41/ds4_timeline.hpp:199 | tests 3 | docs 1 | `const char* out = std::getenv("STRATA_TIMELINE_FILE");` |

### A.14 Server and shared (serve/ or strata_control/; not read by src/dsv41) (65)

| Name | Default | First site (file:line) | Tested | Docs | Code at first site (cut) |
| --- | --- | --- | --- | --- | --- |
| `STRATA_ADMIT_MAX_WAIT_S` | see code | serve/server.py:385 | tests 1 | docs 1 | `ADMIT_MAX_WAIT_S = _timeout_env("STRATA_ADMIT_MAX_WAIT_S", 30.0) or 0.0` |
| `STRATA_ADMIT_SHORT_FIRST` | 0 | serve/test_admit_order.py:100 | tests 1 | docs 2 | `self.assertEqual(server.ADMIT_SHORT_FIRST if "STRATA_ADMIT_SHORT_FIRST" not in __import__(` |
| `STRATA_ALLOWED_HOSTS` | "" | serve/server.py:10486 | - | docs 3 | `svc.allowed_hosts = allowed_hosts_of(cfg.get("allowed_hosts"), os.environ.get("STRATA_ALLO` |
| `STRATA_API_KEY` | "" | strata_control/updater.py:956 | tests 4 | docs 4 | `os.environ.pop("STRATA_API_KEY", None)` |
| `STRATA_APP_UPDATE_PUBKEY` | see code | strata_control/updater.py:1371 | tests 1 | - | `explicit = environ.get("STRATA_APP_UPDATE_PUBKEY")` |
| `STRATA_BATCH_MTP` | 0 | serve/test_parallel.py:224 | tests 1 | docs 3 | `old = os.environ.get("STRATA_BATCH_MTP")` |
| `STRATA_BATCH_TELEMETRY` | see code | serve/server.py:1041 | tests 2 | - | `env["STRATA_BATCH_TELEMETRY"] = "1"` |
| `STRATA_BATCH_TRACE` | unset | serve/server.py:963 | - | docs 1 | `_BTRACE = bool(os.environ.get("STRATA_BATCH_TRACE"))` |
| `STRATA_BUDGET_TAIL` | see code | serve/server.py:217 | tests 1 | docs 2 | `BUDGET_TAIL = os.environ.get("STRATA_BUDGET_TAIL", "1") != "0"` |
| `STRATA_COMPONENTS_DIR` | see code | strata_control/updater.py:951 | tests 4 | docs 1 | `env = {"STRATA_COMPONENTS_DIR": str(stage_root), "STRATA_PROFILE_DIR": str(sandbox / "prof` |
| `STRATA_DATA_DIR` | see code | strata_control/discovery.py:169 | tests 3 | - | `data_root = environ.get("STRATA_DATA_DIR")` |
| `STRATA_DEBUG` | unset | serve/test_server.py:241 | tests 1 | docs 1 | `os.environ["STRATA_DEBUG"] = "1"` |
| `STRATA_DEFAULTS` | see code | strata_control/speed_switches.py:57 | tests 1 | docs 4 | `(("STRATA_DEFAULTS", "026"),), "qwen-any", default="off", terminal_only=True),` |
| `STRATA_DOCUMENTS_DIR` | see code | strata_control/discovery.py:69 | tests 1 | - | `explicit = environ.get("STRATA_DOCUMENTS_DIR")` |
| `STRATA_DROP_CACHE_ON_EXIT` | see code | serve/test_cache_drop.py:10 | tests 2 | - | `self.assertFalse(cache_drop.enabled({"STRATA_DROP_CACHE_ON_EXIT": "0"}))` |
| `STRATA_DS4_` | see code | serve/test_dsv41.py:616 | tests 4 | docs 4 | `self.assertFalse([k for k in env if k.startswith("STRATA_DS4_")], arch)` |
| `STRATA_DS4_AUTO_PIN` | 1 | serve/test_dsv41.py:551 | tests 1 | docs 2 | `old = os.environ.get("STRATA_DS4_AUTO_PIN")` |
| `STRATA_DSV41_PACK` | see code | serve/test_dsv41.py:126 | tests 1 | - | `@unittest.skipUnless(os.environ.get("STRATA_DSV41_PACK"), "STRATA_DSV41_PACK (the pack's t` |
| `STRATA_ENGINE_BACKEND` | see code | strata_control/updater.py:953 | tests 4 | - | `"STRATA_ENGINE_BACKEND": component.backend}` |
| `STRATA_ENGINE_NICE` | see code | serve/test_server.py:1902 | tests 1 | docs 2 | `self.assertEqual(engine_nice({"STRATA_ENGINE_NICE": "0"}, arch, "linux"), 0)   # the off s` |
| `STRATA_ENGINE_READY_S` | see code | serve/server.py:397 | tests 1 | - | `ENGINE_READY_S = _timeout_env("STRATA_ENGINE_READY_S", 900.0)` |
| `STRATA_ENGINE_STALL_S` | see code | serve/server.py:376 | - | docs 1 | `ENGINE_STALL_S = _timeout_env("STRATA_ENGINE_STALL_S", 90.0)` |
| `STRATA_HANDOVER` | see code | strata_control/updater.py:1293 | tests 2 | - | `env={**ctx.environ, "PYTHONNOUSERSITE": "1", "STRATA_NO_ACQUIRE": "1", "STRATA_HANDOVER": ` |
| `STRATA_HIPBLASLT_TABLE` | see code | strata_control/hipblaslt_tuning.py:28 | - | docs 2 | `SWITCH = "STRATA_HIPBLASLT_TABLE"            # on / auto / off` |
| `STRATA_HIPBLASLT_TUNING` | see code | strata_control/hipblaslt_tuning.py:37 | tests 3 | docs 4 | `ENGINE_VAR = "STRATA_HIPBLASLT_TUNING"       # what the engine reads: the path of one tabl` |
| `STRATA_HIPBLASLT_TUNING_V1` | see code | strata_control/hipblaslt_tuning.py:39 | tests 1 | docs 2 | `HEADER = "STRATA_HIPBLASLT_TUNING_V1"` |
| `STRATA_HIP_WMMA` | see code | strata_control/tune_knobs.py:159 | tests 1 | docs 4 | `{"env": "STRATA_HIP_WMMA", "reason": "it changes the numbers (a quality setting)"},` |
| `STRATA_HOME` | see code | strata_control/private_files.py:421 | tests 1 | docs 1 | `for key in ("APPDATA", "LOCALAPPDATA", "STRATA_HOME", "STRATA_PROFILE_DIR", "STRATA_INSTAL` |
| `STRATA_HTTP_BACKLOG` | 256 | serve/server.py:9335 | tests 1 | docs 1 | `request_queue_size = max(5, int(os.environ.get("STRATA_HTTP_BACKLOG") or 256))` |
| `STRATA_INSTALL_DIR` | see code | strata_control/private_files.py:421 | tests 4 | docs 3 | `for key in ("APPDATA", "LOCALAPPDATA", "STRATA_HOME", "STRATA_PROFILE_DIR", "STRATA_INSTAL` |
| `STRATA_KEEP_EMPTY_TURNS` | unset | serve/test_frontend.py:193 | tests 1 | docs 3 | `with mock.patch.dict(os.environ, {"STRATA_KEEP_EMPTY_TURNS": "1"}):` |
| `STRATA_KEEP_LEFTOVERS` | unset | serve/server.py:136 | - | docs 2 | `if os.environ.get("STRATA_KEEP_LEFTOVERS") == "1":` |
| `STRATA_KVA` | see code | strata_control/speed_switches.py:38 | tests 1 | docs 2 | `(("STRATA_KVA", "1"),), "qwen-gpu", default="off"),` |
| `STRATA_LIFELINE` | "" | serve/lifeline.py:35 | tests 1 | docs 1 | `MODE = (os.environ.get("STRATA_LIFELINE") or "").strip().lower()        # "watcher" forces` |
| `STRATA_MAX_BODY_MIB` | 0 | serve/test_request_hardening.py:85 | tests 1 | docs 1 | `with mock.patch.dict(os.environ, {"STRATA_MAX_BODY_MIB": "1"}):` |
| `STRATA_MOVE_ALWAYS_COPY` | see code | strata_control/models_move.py:106 | - | - | `if os.environ.get("STRATA_MOVE_ALWAYS_COPY") == "1":` |
| `STRATA_NOT_LISTED` | see code | serve/test_settings.py:327 | tests 1 | - | `for key, bad in (("DS4_RING", 0), ("DS4_FLOW", "no"), ("STRATA_NOT_LISTED", "1")):` |
| `STRATA_NO_ACQUIRE` | see code | strata_control/updater.py:952 | tests 4 | docs 1 | `"STRATA_RUNTIME_DIR": str(sandbox / "runtime"), "STRATA_NO_ACQUIRE": "1",` |
| `STRATA_NO_PRESET` | unset | strata_control/tune_session.py:475 | tests 1 | docs 1 | `spawn_env["STRATA_NO_PRESET"] = "1"          # measure the configuration as given, not a s` |
| `STRATA_OFFLINE` | see code | strata_control/offline.py:60 | tests 1 | - | `"STRATA_OFFLINE": "1",` |
| `STRATA_OWNER_ATTEST_KEY` | see code | strata_control/runtime.py:860 | - | - | `child_env["STRATA_OWNER_ATTEST_KEY"] = attestation_key.hex()` |
| `STRATA_PARALLEL_SOLO` | unset | serve/server.py:2101 | - | docs 2 | `not (self.info or {}).get("slot_cache") or os.environ.get("STRATA_PARALLEL_SOLO") == "0"):` |
| `STRATA_PCIE_FRAC_DEFAULT` | see code | strata_control/speed_switches.py:45 | tests 1 | docs 2 | `(("STRATA_PCIE_FRAC_DEFAULT", "old"),), "qwen-radeon-9000"),` |
| `STRATA_PIN_BY_NEED` | see code | strata_control/tune_knobs.py:114 | tests 3 | docs 3 | `Arm("pin_by_need", "Pin memory only when needed", "exact", {}, {"STRATA_PIN_BY_NEED": "1"}` |
| `STRATA_PRESET_DIR` | see code | strata_control/presets.py:46 | tests 4 | - | `explicit = os.environ.get("STRATA_PRESET_DIR")` |
| `STRATA_PROFILE_DIR` | see code | strata_control/updater.py:951 | tests 4 | docs 1 | `env = {"STRATA_COMPONENTS_DIR": str(stage_root), "STRATA_PROFILE_DIR": str(sandbox / "prof` |
| `STRATA_RDNA2_SGEMM` | see code | strata_control/tune_knobs.py:157 | tests 1 | docs 1 | `{"env": "STRATA_RDNA2_SGEMM", "value": "all", "when": ("gfx12",), "reason": "it makes long` |
| `STRATA_REPLICA_START` | "" | serve/server.py:9885 | - | docs 1 | `if os.environ.get("STRATA_REPLICA_START", "") == "serial":` |
| `STRATA_REQUEST_LINES` | unset | serve/server.py:1231 | - | docs 1 | `if os.environ.get("STRATA_REQUEST_LINES") and os.path.abspath(log) not in _echoing:` |
| `STRATA_REQUIRE_SIGNED_COMPONENTS` | see code | strata_control/engine_component.py:61 | tests 1 | - | `ENV_REQUIRE_SIGNED = "STRATA_REQUIRE_SIGNED_COMPONENTS"` |
| `STRATA_ROUTE_PRIOR` | see code | strata_control/speed_switches.py:41 | tests 1 | docs 3 | `(("STRATA_ROUTE_PRIOR", "0"),), "qwen-cuda-12gb"),` |
| `STRATA_RUNTIME_DIR` | see code | strata_control/updater.py:952 | tests 4 | docs 1 | `"STRATA_RUNTIME_DIR": str(sandbox / "runtime"), "STRATA_NO_ACQUIRE": "1",` |
| `STRATA_RUNTIME_PROFILE` | None | strata_control/runtime.py:862 | - | docs 1 | `child_env["STRATA_RUNTIME_PROFILE"] = self.name   # the records of its engine say which pr` |
| `STRATA_SELECT_SIMT` | see code | strata_control/tune_knobs.py:158 | - | docs 3 | `{"env": "STRATA_SELECT_SIMT", "reason": "its gain is below the 3% margin"},` |
| `STRATA_SETTINGS_FILE` | see code | strata_control/discovery.py:61 | tests 4 | - | `return bool((os.environ if environ is None else environ).get("STRATA_SETTINGS_FILE"))` |
| `STRATA_SH_STREAM` | see code | strata_control/tune_knobs.py:155 | tests 2 | docs 4 | `{"env": "STRATA_SH_STREAM", "when": ("gfx12",), "reason": "it halves decode speed on this ` |
| `STRATA_START_RETRIES` | 3 | serve/server.py:748 | - | docs 1 | `START_RETRIES = max(0, int(os.environ.get("STRATA_START_RETRIES", "3") or 0))` |
| `STRATA_STATE_DIR` | see code | strata_control/private_files.py:422 | - | - | `"STRATA_STATE_DIR"):` |
| `STRATA_SYCL_BIN` | unset | serve/server.py:3427 | - | docs 2 | `rel = ((cfg or {}).get("env") or {}).get("STRATA_SYCL_BIN") or os.environ.get("STRATA_SYCL` |
| `STRATA_TELEMETRY_KEY` | see code | strata_control/benchmarking.py:217 | tests 4 | docs 4 | `telemetry = Endpoint(url, os.environ.get("STRATA_TELEMETRY_KEY") or key, timeout=3)` |
| `STRATA_TOKENIZER` | see code | serve/test_detok.py:21 | tests 1 | - | `cands = [os.environ.get("STRATA_TOKENIZER", "")]` |
| `STRATA_UPDATE_ALLOW_HTTP` | see code | strata_control/transfer.py:34 | tests 1 | - | `ENV_ALLOW_HTTP = "STRATA_UPDATE_ALLOW_HTTP"` |
| `STRATA_UPDATE_TRUSTED_KEYS` | see code | strata_control/signing.py:31 | tests 4 | - | `ENV_EXTRA_KEYS = "STRATA_UPDATE_TRUSTED_KEYS"` |
| `STRATA_VISION_ENCODE_S` | see code | serve/server.py:396 | - | - | `VISION_ENCODE_S = _timeout_env("STRATA_VISION_ENCODE_S", 300.0)` |
| `STRATA_VISION_READY_S` | see code | serve/server.py:395 | - | - | `VISION_READY_S = _timeout_env("STRATA_VISION_READY_S", 300.0)` |

## B. Engine CLI flags (src/dsv41/ds4_main.cpp:2555-2660 arg parser; usage text at ds4_main.cpp:~100-125)

52 flags found by reading `a == "--x"` in the parser. Defaults from ds4_model.hpp Options and ds4_main.cpp globals (cited); the parser line is the 'Where'. Tested = test name or doc that names the flag (grep).

| Flag | Where | Default | Tested |
| --- | --- | --- | --- |
| `--pack` | ds4_main.cpp:2569 | required (path) | - |
| `--batch` | ds4_main.cpp:2570 | 0 (off); N>=2 | tests/dsv41/batch_test.cpp |
| `--batch-context` | ds4_main.cpp:2571 | 0 (= max_context) | - |
| `--batch-interleave-gate` | ds4_main.cpp:2572 | 50 (ds4_main.cpp:234) | - |
| `--batch-defer-pct` | ds4_main.cpp:2573 | 200 (ds4_main.cpp:235) | - |
| `--batch-quantum-ms` | ds4_main.cpp:2574 | 0 (ds4_main.cpp:236) | - |
| `--gpus` | ds4_main.cpp:2575 | all visible GPUs (Options::gpus empty) | - |
| `--max-context` | ds4_main.cpp:2577 | 32768 (ds4_model.hpp:~19) | - |
| `--kv-grow` | ds4_main.cpp:2578 | on in code (ds4_model.hpp: kv_grow=true); see F7 | serve/test_runconfig.py |
| `--no-kv-grow` | ds4_main.cpp:2579 | off | serve/test_runconfig.py |
| `--reserve-mib` | ds4_main.cpp:2580 | 600 (ds4_model.hpp: reserve_mib=600) | - |
| `--vram-experts` | ds4_main.cpp:2584 | auto (share 1.0) | - |
| `--cpu-threads` | ds4_main.cpp:2585 | 0 = physical cores | - |
| `--expert-profile` | ds4_main.cpp:2586 | none (profile file read and written back) | - |
| `--profile-readonly` | ds4_main.cpp:2587 | off | - |
| `--ssd-cache` | ds4_main.cpp:2588 | auto (-1; ds4_model.hpp ssd_cache_gb) | - |
| `--ssd-policy` | ds4_main.cpp:2589 | 0 (lru) | - |
| `--eos` | ds4_main.cpp:2593 | "1" (ds4_main.cpp:2549) | - |
| `--no-expert-cache` | ds4_main.cpp:2594 | expert cache on | - |
| `--dspark` | ds4_main.cpp:2595 | auto (ds4_model.hpp dspark_auto=true) | serve/test_runconfig.py; docs/DEEPSEEK41.md |
| `--dspark-conf` | ds4_main.cpp:2601 | 0.5 | - |
| `--experts` | ds4_main.cpp:2602 | -1 (rule, F22) | - |
| `--dspark-block` | ds4_main.cpp:2606 | 0 (pack block size) | - |
| `--dspark-depth` | ds4_main.cpp:2607 | 64 (ds4_main.cpp:231) | - |
| `--tp` | ds4_main.cpp:2608 | 2 (ds4_model.hpp) | tests/terminal/test_dsv41_*.py (hypothesis) |
| `--prefill-chunk` | ds4_main.cpp:2609 | -1 (auto, F42) | tests/terminal/test_dsv41_prefill_chunk.py |
| `--threads` | ds4_main.cpp:2610 | off (threads=false) | - |
| `--vision` | ds4_main.cpp:2611 | on (ds4_model.hpp vision=true) | serve/test_ds_pictures.py |
| `--vision-resident` | ds4_main.cpp:2612 | off (lazy when serving) | - |
| `--mmap-experts` | ds4_main.cpp:2613 | auto (-1) | - |
| `--images` | ds4_main.cpp:2616 | none (test/CLI) | - |
| `--encode-image` | ds4_main.cpp:2617 | none (test/CLI) | - |
| `--dump-image` | ds4_main.cpp:2618 | none (test/CLI) | - |
| `--size` | ds4_main.cpp:2619 | none (test/CLI) | - |
| `--temperature` | ds4_main.cpp:2624 | 0 (greedy; ds4_main.cpp:2553) | - |
| `--seed` | ds4_main.cpp:2625 | 1 (ds4_main.cpp:2554) | - |
| `--verbose` | ds4_main.cpp:2626 | off | - |
| `-v` | ds4_main.cpp:2626 | off | - |
| `--version` | ds4_main.cpp:2629 | prints build id | - |
| `--ids` | ds4_main.cpp:2633 | none (CLI test mode) | - |
| `--n` | ds4_main.cpp:2634 | none (CLI) | - |
| `--window` | ds4_main.cpp:2635 | 1 (ds4_main.cpp:2635 comment: >16 = chunked prompt path) | - |
| `--dump-logits` | ds4_main.cpp:2636 | none (test) | - |
| `--score` | ds4_main.cpp:2637 | none (test) | - |
| `--score-out` | ds4_main.cpp:2638 | none (test) | - |
| `--profile-run` | ds4_main.cpp:2639 | none (test) | - |
| `--spec-eval` | ds4_main.cpp:2640 | none (test) | - |
| `--serve` | ds4_main.cpp:2641 | off (stdin command mode, section C) | serve/test_dsv41.py (fake engine) |
| `--pack-info` | ds4_main.cpp:2642 | off (prints pack description, no device) | tests/terminal/test_dsv41_fit.py (hypothesis) |
| `--layer-split` | ds4_main.cpp:2643 | ignored by the engine (the server handles the split) | - |
| `--help` | ds4_main.cpp:2644 | - | - |
| `-h` | ds4_main.cpp:2644 | - | - |

## C. Stdin serve commands (`--serve`, src/dsv41/ds4_main.cpp)

Read by the main loop at ds4_main.cpp:1290-1440. Reader thread (STOP/QUIT handling) at ds4_main.cpp:150-185.

| Command | What it does | file:line | Default / gate | Tested |
| --- | --- | --- | --- | --- |
| `GEN <max_new> [keys] <id,id,...>` | one request; tokens out on stdout | ds4_main.cpp:1436-1450 (parse_gen) | always | serve/test_dsv41.py (fake engine) |
| `GENI <max_new> [keys] <file> <id,...>` | GEN with a picture | ds4_main.cpp:1435, 1496 (refused when no tower) | needs vision tower | serve/test_ds_pictures.py |
| `BGEN <slot> ...` / `BGENI` | GEN into a batch slot; BGENI = picture as one token | ds4_main.cpp:1313-1325 (batch::parse_bgen) | needs `--batch N` | tests/dsv41/batch_test.cpp |
| `BSTOP <slot>` | stop one batch slot | ds4_main.cpp:1305-1308 | batch | batch_test.cpp |
| `BYIELD` | accepted and ignored (reserved for prompt yield) | ds4_main.cpp:1311 | batch | BATCH-ds-stage4.md |
| `STOP [...]` | stop the running request; queued if a batch request waits | ds4_main.cpp:166-170 (reader thread) | always | serve/test_abort_sync.py:25 (fake engine answers STOP) |
| `QUIT` | stop and exit the loop | ds4_main.cpp:171, 1300 | always | serve tests |
| `APPEND <id,...>` | read tokens onto the held conversation, answers `APPENDED <n> <ms>` | ds4_main.cpp:1327-1368; writer serve/server.py:1599-1614; route /v1/strata/append server.py:8539 | always | no test names APPEND (grep) |
| `APPENDS <id,...>` | same, stand-ins only (no files, no CPU lane; Model::set_standin_only); writer server.py:1603 | ds4_main.cpp:1331-1333 | always | no test names it |
| `SAVEKEPT <file.bin>` | set the held conversation aside and write it + .meta | ds4_main.cpp:1371-1431 | always | slot_test.cpp (format only) |
| `ADOPT <file.bin>` | adopt an outside slot file (with its .meta) as a kept file slot, answers `ADOPTED <n>` | ds4_main.cpp:1371-1399 | always | slot_test.cpp (format only) |
| any other line | `ERR unsupported command ... (GEN, GENI, STOP and QUIT)` (the message does not list the batch or APPEND commands; observed text) | ds4_main.cpp:1437-1438 | - | - |

Note: APPEND/APPENDS have a live writer (serve/server.py:1599-1614). SAVEKEPT/ADOPT: see the grep result in the report (no writer found under serve/ or strata_control/ in this pass).

## D. Server routes, config keys, switches that are DS-only

### D1. Engine switch rows (serve/engine_switches.py ROWS, lines 10-98; all arch deepseek41)

38 rows. Name=default as the table gives it (ROWS at engine_switches.py:10):
DS4_RING=0.0; DS4_RING_PIN=False; DS4_RING_STICKY=True; STRATA_STANDIN=False; DS4_PICK_MIN=96; DS4_AHEAD=1; DS4_AHEAD_ORDER=True; DS4_RA_ORDER=True; DS4_READAHEAD_MB=2048; DS4_SWAP_SECOND_PASS=True; DS4_CROSS_SWAP=True; DS4_XS_BUDGET=0.1; DS4_READERS=None; DS4_FLOW=True; DS4_COPY_PIN=auto; DS4_WARM=True; DS4_LEND=True; DS4_LEND_RING=True; --max-context=32768; DS4_SLOT_SHARE=True; DS4_PLACE_BY_VALUE=True; DS4_STORE_SPARE=True; DS4_STORE_GB=None; STRATA_KV_HOST=auto; --no-expert-cache=True; DS4_MASK=learn; DS4_STANDIN_LEARN=0; DS4_STANDIN_BALANCE=False; STRATA_LA_EXACT_W=4; STRATA_LA_LEARN=True; DS4_CHUNK_LEARN=True; DS4_STANDIN_POOL=True; STRATA_ROUTE_RESIDENT_RANKS=3; STRATA_ROUTE_RESIDENT_EDGE=1; STRATA_DS4_PROMPT_SKIP=1; STRATA_DS4_REUSE=True; STRATA_DS4_SLOT_KEEP=True; STRATA_DS4_SLOT_GB=2.

Each row is a page switch (toggle/words/number), restart "reload"; the table is data only. Port: every row must still be honoured by the engine (the page writes them into the config). The rows with defaults that differ from the code default are: DS4_RING (code: 0, ds4_model.cu:12670-12672; config sets 32), DS4_LEND (code: on iff ring requested when env unset, ds4_model.cu:13518-13520), STRATA_DS4_SLOT_GB (engine 16, server 2, ds4_main.cpp:617 vs server.py:4131).

### D2. Other arch deepseek41 switches in serve/runconfig.py (lines 77-89)

| Key | What | Where | Default | Tested |
| --- | --- | --- | --- | --- |
| `kv_grow` | toggle, maps to --kv-grow / --no-kv-grow (server.py:3784-3791) | runconfig.py:77; server.py:3786 | True (runconfig.py:56 cites ds4_model.hpp:44) | serve/test_runconfig.py |
| `parallel` | batch count, no cap for DS (server.py:3741-3743; runconfig.py:268, 314) | server.py:3741 | none (engine decides at load) | serve/test_parallel.py |
| `dspark` | words on/off -> --dspark (auto default) | runconfig.py:83 | "auto" (runconfig.py:57) | serve/test_runconfig.py |
| `pictures` | toggle -> --vision, restart "full" | runconfig.py:85 | "on" (runconfig.py:58) | serve/test_ds_pictures.py |
| `client_dead_s`, `client_timeout_s` | shared with Qwen (no arch test) | runconfig.py:87-89 | shared | serve/test_dead_client.py |
| `parallel_interleave_gate` (0-100, default 50), `parallel_defer_pct` (default 200), `parallel_quantum_ms` (default 0) | DS-only batch read policy, passed as --batch-interleave-gate / --batch-defer-pct / --batch-quantum-ms (server.py:3751-3775) | server.py:3751 | engine defaults | none found |
| `answer_room`, `reasoning_budget_tokens` | config keys read in the DS family path (server.py:4803, 4897-4898, 5145, 6368) | server.py | answer_room True; budget 0 unless configured | serve/test_reasoning_*.py (shared) |

### D3. Server code that only runs for arch deepseek41

- server.py:4407-4408: DS env block, `deepseek_slot_env(env, cfg)`; sets STRATA_DS4_SLOT_KEEP, STRATA_DS4_SLOT_GB, STRATA_DS4_SLOT_DIR (ds4-slots beside the log) (server.py:4124-4134).
- server.py:4923-4929: family "deepseek41" -> dsml.DsmlOutputParser, to_dsml_force, stop id from EOS; serve/dsml.py (DSML tool-call format), template fixtures/deepseek41/chat_template.jinja (dsml.py:223); pick_template swaps the tool-call template (server.py:10399-10405).
- server.py:9987, 10001: model card sampling for deepseek41 (temperature 1.0, top_p 1.0).
- server.py:10410-10420: pictures through the engine's own tower (serve/ds_pictures.py DsPictures.from_config), `--vision off` turns them off.
- server.py:3751-3775 (batch read policy), 3741-3743 (no parallel cap), 3784-3791 (kv-grow passthrough).
- server.py:6104 (strata_prefix / ds_pics), 6010, 6368 (answer room with thinking budget).
- Tests: serve/test_dsv41.py (60 tests, fake engine, `python -m unittest serve.test_dsv41 -v`), serve/test_ds_pictures.py (18), serve/test_runconfig.py (11), serve/test_slots.py, serve/test_parallel.py, serve/test_warm.py.

### D4. Routes

No route is DS-only by path. These routes serve both engines; their DS behaviour sits behind the arch/family checks above. Grep lines: /metrics 8124, /metrics/prometheus 8115, /v1/telemetry 8140, /api/requests 8315, /settings 8324/8439, /config 8328/8442, /mcp 8332, /status 8366, /v1/status 8420, /props 8398, /slots 8401, /slots/* 8454-8457, /reload 8450, /unload 8456, /load 8466, /v1/unload 8507, /v1/strata/append 8539, /v1/strata/encode 8554, /v1/vram 8562, /v1/monitor/timeline 8573, /v1/chat/completions 8607, /v1/messages (+count_tokens) 8609-8611, /v1/responses 8596/8623, /v1/images/generations 8613, /v1/prefill 8591 (server.py line numbers from grep, not reread).

## E. Slot (kept conversation) file format

- Slot .bin: magic `DS4SLOT1` (little endian u64 0x31544f4c53345344), src/dsv41/ds4_model.cu:10274 (kSlotMagic).
- Slot .meta: magic `DS4META2` (0x324154454d345344), src/dsv41/ds4_slotmeta.hpp:5-7 (layout: u64 magic, u64 identity length, identity bytes, u64 .bin bytes, u64 token count, i32 tokens[], u64 checkpoint count (0..4), i64 checkpoints[], u64 magic), ds4_slotmeta.hpp:21 (kMagic). Both ends carry the magic and the .bin size, so a half-written or foreign file is refused.
- Kept-conversation policy: ds4_main.cpp:609-617 (STRATA_DS4_SLOT_KEEP default off in the engine unless set; STRATA_DS4_SLOT_CAP 4, STRATA_DS4_SLOT_MIN 1024, STRATA_DS4_SLOT_DAYS 7, STRATA_DS4_SLOT_GB 16), folder STRATA_DS4_SLOT_DIR (ds4_main.cpp:842), reuse switch STRATA_DS4_REUSE (ds4_main.cpp:613, default on).
- Tests: tests/dsv41/slot_test.cpp (binary ds4_slot_test), tests/dsv41/kvslots_ledger_test.cpp (not in CMake list seen; check), serve/test_slots.py.


## F. Concept items (name, what it does, file:line, default, tested)

Test/doc counts are grep counts over tests/ + serve/test_*.py and docs/ + README (this pass).

| # | Item | What it does | file:line | Default | Tested |
| --- | --- | --- | --- | --- | --- |
| F1 | Engram (n-gram memory rows) | Rows of Engram read on reader threads ahead of the layer that adds them; bounded clock row cache; output identical either way. Port of Project Maya (ds4_engram_io.hpp:1-12). Stats eg_rows/eg_hits/eg_reads (ds4_model.hpp Stats). | src/dsv41/ds4_engram_io.hpp:1; ds4_main.cpp:4350-4365 (DS4_ENGRAM_THREADS default 2, DS4_ENGRAM_CACHE_MB, DS4_EG_DIRECT); stats ds4_main.cpp:1843, 2821, 2896-2901 | on when the pack has Engram (hypothesis: presence-driven; not read in this pass) | tests 3 (grep Engram), docs 12; tests/terminal/test_pack_gguf_engram.py |
| F2 | DSpark drafter (checkpoint mtp.* blocks) | Speculative drafter; verify rounds; confidence gate; per-round cap | ds4_model.hpp:64-68 (dspark_auto=true, dspark=true, dspark_block=0, dspark_conf=0.5); ds4_main.cpp:2595-2607 (--dspark auto/on/off/none, --dspark-conf, --dspark-block, --dspark-depth=64 at ds4_main.cpp:231); ds4_model.cu:1366-1384 (DS4_DSPARK_CONF 0.5, _SAMPLE, _QTEMP, _MAX, _DUMP), :8485 (DS4_DSPARK_VRAM); ds4_main.cpp:248 (STRATA_DS4_DSPARK_CUM), :3795 (DS4_DSPARK_MAX from --dspark-block) | auto: loads only where routed experts fit (ds4_model.hpp:~64, the "auto" comment; the docs say `off` still loads 7 GB) | dspark: tests 7, docs 17; docs/DEEPSEEK41.md:65-70; docs/CALIBRATION-ds.md |
| F3 | MTP (Qwen-side name) | Only "mtp" hits on the DS side are the drafter checkpoint blocks (ds4_model.hpp:67) and runconfig RELOAD_KEYS "mtp" (serve/runconfig.py). No separate DS MTP head found. | ds4_model.hpp:67 | - | - |
| F4 | Hash-routed layers | NOT FOUND. No symbol, comment, doc or test names hash-routed (or hashed-gate) layers on the DS side. The only "hash" in the engine is the expert-placement debugging hash (DS4_PLACE_HASH, ds4_model.cu:9419-9424). Ask the user what this item means before the port. | - | - | - |
| F5 | Q8 / FP4 / other formats | Experts MXFP4 (kFmtMXFP4=2), BF16 (kFmtBF16=1), ggml low-bit block types IQ2_XXS..Q4_K (kFmtGG=4); drafter Q8_0; packs are Unsloth UD-Q8_K_XL (experts MXFP4, rest BF16) or the 2.00/2.25 bpw sets. "NVFP4": 0 hits in src/dsv41. FP8 / MXFP8: 3 files (ds4_mx_kern.inc etc.), not decoded. | src/dsv41/ds4_gguf.cuh:27-30; ds4_gguf.cu (Q8_0 matvec, DBG_Q8 at :1297); ds4_iq.cu / ds4_iq_cpu.cpp / ds4_iq_hip*.inc (IQ blocks); ds4_mx_kern.inc (MXFP4); ds4_q3k.cuh, ds4_q6k.cuh; ds4_tq.cu / ds4_tq_cpu.cpp (TQ experts, STRATA_DS4_TQ_WORDS); docs/DEEPSEEK41.md:5-6, 40 | the pack decides; no switch | tests/dsv41: ds4_gguf_test.cu (MXFP4, Q8_0 at lines 63, 78), iq_expert_test.cpp, tq_expert_test.cpp, ds4_mx_bench.cpp, gg_dot_bench.cpp; CMake ds4_iq_test, ds4_tq_test |
| F6 | Vision tower | 14x14 patches -> Linear(588->1024) and the tower on one GPU; picture rows into the prompt; served by the engine's own tower (no second process) | src/dsv41/ds4_vision.cu, ds4_vision.cuh (header :1-4); ds4_main.cpp:2611-2624 (--vision on/off, --vision-resident, --images, --encode-image, --dump-image, --size), :2712-2713 (vision_only, vision_lazy); ds4_main.cpp:1496 (refused without tower), :1610 (vision_idle); ds4_model.hpp:78-79 (vision=true); serve/ds_pictures.py; serve/server.py:10410-10420; runconfig.py:85 | on (ds4_model.hpp:78); lazy in --serve on a discrete card (ds4_model.hpp:~80) | serve/test_ds_pictures.py (18); serve/test_vision_*.py (shared, several); docs/IMAGES.md, docs/MCP_IMAGES.md |
| F7 | kv-grow | K/V mapped only as far as cells in use; grows by step; chunks from/to the expert arena at quiet points | ds4_main.cpp:2578-2579 (--kv-grow / --no-kv-grow), :2702-2705 (STRATA_KV_GROW, _INIT, _STEP, _FLOOR); ds4_model.cu:6347-6349 (STRATA_KV_GROW_HOLD, _CHECK); ds4_model.hpp:40-47 (kv_grow=true, init 4096, step 8192, floor 128); headers ds4_kvgrow.hpp (sizing), ds4_kvgrow_move.hpp (moves), ds4_kvslots.hpp; serve/server.py:3784-3791; runconfig.py:56,77 | ON in code (ds4_model.hpp: `kv_grow = true`). CONFLICT: the comment just above it says "Off unless asked ... On by default, as on Qwen", and docs/KV-GROW-ds.md should be read for the verdict. Treat the code as truth (hypothesis until read). | kvgrow_arith_test.cpp, kvgrow_move_test.cpp (CMake not checked); tests 5 (grep kv_grow), docs 6; docs/KV-GROW-ds.md (392 lines) |
| F8 | Dense ring | Streams the first K trunk layers' dense weights through a ring instead of holding them on the card | ds4_model.cu:8043-8047 (DS4_DENSE_RING=K, dense_ring_decide), :3884 (call before the split), :2855 (pack record), :8044 | off (K<=0) | tests 0, docs 0 (no doc or test names it: UNTESTED per grep) |
| F9 | Ring (expert ring) | Stages the router's guessed experts on the card ahead of use; slots; sticky slots; far guesses; worth/cost ranking | ds4_model.cu:12669-12672 (DS4_RING=n, default 0), :12743 (DS4_RING_PIN), :12755 (DS4_RING_INFLIGHT), :12779-12781 (DS4_RING_RANKS, _FAR, _WORTH), :12785 (DS4_RING_ONLY), :12793 (DS4_RING_WORTH=2), :12795 (DS4_RING_MOVE), :12794 (DS4_RING_STICKY, on with the ring), :12846-12847 (DS4_RING_COST, _EXTRA), :12686 (DS4_STORE_ZC), :7187 (DS4_RING_MB), :13510 | 0 (off) in code; config sets 32 (strata-ds41.json, engine_switches ROWS) | DS4_RING: tests 0 by name; docs/RING-SWAP-RACE-ds.md (open race, 30 Nov); docs/PORTS-S6-S9-RESULTS-29NOV.md |
| F10 | DS4_LEND (lend buffers to the ring) | Prompt buffers lent to the ring while no prompt is read; ring slots from ring_n0 up are the chunk arena's; DS4_LEND_RING makes the arena ring slots | ds4_model.cu:13518-13520 (DS4_LEND; default on iff the ring is requested), :12803 (DS4_LEND_RING), :1994-2063 (ring_n0, ring_x_on), :2145 (lend_ring); engine_switches ROWS | on iff ring (code); config 1 | DS4_LEND tests 2 / docs 14; DS4_LEND_RING tests 0 / docs 5 (docs/PORTS-S6-S9-RESULTS-29NOV.md: "S6 refuses with ring+lend") |
| F11 | DS4_RING_STICKY | Keeps a used ring expert in its slot until a fill needs the room; evict-ahead queued | ds4_model.cu:12794, :2021, :2048 | on with the ring (ROWS True) | tests 0, docs 3 |
| F12 | Trace (DS4_TRACE) | Writes per-layer pick records to the file named (buffered unless flush) | ds4_model.cu:2382 (DS4_TRACE file), :2384 (DS4_TRACE_FLUSH), :13948 (DS4_TRACE_AHEAD), :17636 (DS4_TRACE_DISP); ds4_main.cpp: none | off | tests 2, docs 10 |
| F13 | Prompt-flow adaptive pick (the length rule) | Prompts of >= N tokens take the chunked pass ("flow"); shorter ones windows of 16. N = 96 (ds4_pick_rule.hpp header says why); DS4_PICK=adaptive is a separate opt-in | src/dsv41/ds4_pick_rule.hpp:1-12 (prompt_flow_min); ds4_model.cu:16659-16668 (pick_flow_min, DS4_PICK_MIN; DS4_PICK=adaptive), :16470-16471 (DS4_PATH_PICK); ds4_model.cu:16664 (pick_path), :18661, :18679 (callers); tests/dsv41/pick_rule_test.cpp; engine_switches ROWS (DS4_PICK_MIN=96) | 96 (length rule; adaptive is opt-in) | DS4_PICK_MIN tests 1 / docs 3; pick_rule_test.cpp (CMake ds4_pick_rule_test) |
| F14 | Rollback (DS4_ROLLBACK) | Stand-in rollback: the hold-back and ring of positions | ds4_main.cpp:572-573 (DS4_ROLLBACK, fallback STRATA_ROLLBACK), :2522 (DS4_RB_SELFTEST); src/dsv41/ds4_rollback.hpp | off (docs/ROLLBACK-ds.md: "opt-in, default off") | tests 3, docs 8; tests/dsv41/ds4_rollback_selftest.cpp |
| F15 | Penalties (repetition, frequency, presence) | Per-request penalties in GEN keys (penalty_repeat=F, penalty_freq=F, penalty_present=F, penalty_last_n=N, pen_from=N); Qwen semantics | src/dsv41/ds4_penalty.hpp:1-6 (GEN keys); ds4_main.cpp:520-530 (parse), :1817 (STRATA_PENALTY_PROMPT), :2526 (DS4_PEN_SELFTEST) | off unless a request sends them | tests 0, docs 3; docs/PENALTIES-ds.md |
| F16 | Stand-in experts (card-resident substitutes) | On a decode token a pick off the card may take the best card-resident expert; requests may set standin_floor / standin_mult | ds4_model.cu:4780 (STRATA_STANDIN), :5513; ds4_main.cpp:529-535 (standin_floor, standin_mult); src/dsv41/ds4_standin_req.hpp, ds4_standin_pool.hpp, ds4_standin_tune.hpp, ds4_paired_test.hpp; ROWS STRATA_STANDIN=False | off (ROWS False); DS4_STANDIN_POOL default on (ROWS True) | tests/dsv41/standin_test.cu, standin_tune_test.cpp, ds4_standin_req_selftest.cpp; docs/S14-ds.md |
| F17 | Mask (learned) | Expert mask learned live from usage; resident, pool, first, floor switches | ds4_model.cu:4778 (DS4_MASK, default in ROWS "learn"), :4787 (DS4_MASK_RESIDENT), :4808 (DS4_MASK_FLOOR), :4849 (DS4_MASK_POOL), :4936 (DS4_MASK_FIRST) | learn (ROWS) | docs/Q1-ds.md, Q2-Q3-ds.md, Q4-Q7-ds.md |
| F18 | Lookahead (learned, layer guesses) | Guesses the next layer's experts from this layer's FFN input; depth via DS4_AHEAD (0/1/2); exact-W learner | ds4_model.cu:1623-1627 (DS4_AHEAD, _EXTRA, LA_AHEAD2), :11082-11090 (DS4_LOOKAHEAD, LA_THREADS), :11142 (DS4_LA_MAX), :4728-4748 (STRATA_LA_LEARN, STRATA_LA_EXACT_W), :5928 (STRATA_LA_TAIL_READ) | DS4_AHEAD=1 (ROWS; code: ahead_mode 1 at ds4_model.cu:1623); DS4_LOOKAHEAD default 0 (code comment: off until measured faster) | docs/S13-ds.md; DS4_LA_* tests 0 by name |
| F19 | Subfit (substitute-fit learner) | Fits a low-rank substitute per slot pair; gain / hold / rank / slots / pairs | ds4_model.cu:14924-14948 (DS4_SUBFIT, _RANK, _PAIRS, _SLOTS, _HOLD, _GAIN), :15035 (DS4_SUBFIT_SELFTEST); src/dsv41/ds4_subfit.hpp | off unless DS4_SUBFIT set (code) | docs/Q1-ds.md; tests 0 by name |
| F20 | Lowrank (low-rank layer substitutes) | Builds / reads low-rank tables per layer | ds4_model.cu:3584-3586 (STRATA_LOWRANK, _LAYERS), :9573 (STRATA_LOWRANK_BUILD); src/dsv41/ds4_lowrank.hpp | off unless STRATA_LOWRANK | tests 0 by name (check tests/dsv41/ for lowrank: none found) |
| F21 | Layer rule and layer learner | Per-layer weight rule: live, learn, sub, share, log-layers | ds4_model.cu:5473-5489 (DS4_LAYER_SELFTEST, _SHARE, _LIVE (default on, comment), _LEARN, _SUB, _LOG_LAYERS); src/dsv41/ds4_layer_rule.hpp | live on (code comment), learn off unless 1 | none by name |
| F22 | Experts rule (--experts) | How many experts a word takes: -1 the rule (5 where the cards have 16 GiB or less, else 6), N = top N renormalised | ds4_main.cpp:2602-2606; ds4_model.hpp:~72-76; src/dsv41/ds4_experts_rule.hpp | -1 (rule) | tests/dsv41/experts_rule_test.cpp (CMake ds4_experts_rule_test) |
| F23 | Batch (--batch) | N batch slots beside the main conversation, each with its own K/V and state; per-slot features refused unless made per slot; read policy | ds4_main.cpp:2570-2574; ds4_main.cpp:1067 (STRATA_BATCH_COMBINED), :1071 (STRATA_BATCH_DECODE_SHARE), :2677-2679 (refused env list); src/dsv41/ds4_batch.hpp; ds4_model.hpp:~50-52 | 0 (off) | tests/dsv41/batch_test.cpp (CMake ds4_batch_test); docs/BATCH-ds-features.md, BATCH-ds-stage1..4.md |
| F24 | Store (SSD/RAM expert cache) and tiers | Whole experts read unbuffered into RAM slots; LRU/LFU policy; reserve, floor, threads, ZC fraction; pre-load and background; RAM tier overlay | ds4_model.cu:9663-9737 (DS4_STORE_GB, _FLOOR_GB 8, _THREADS 8, _POLICY, _RESERVE 192, _ZC, _ZC_FRAC 50), :9812 (DS4_STORE_PROTECT), :9852 (_PRELOAD), :9898 (_BG), :9875 (_SPARE, default on), :9537 (_HEADROOM_GB), :11867 (_WATCH), :7069 (STRATA_DS4_A_MB), :2240 (STRATA_DS4_RAM_TIER), :2249-2260 (STRATA_DS4_DISK_SKIP_W, _FROM); flags --ssd-cache (ds4_main.cpp:2588), --ssd-policy (:2589), --mmap-experts (:2613), --no-expert-cache (:2594); ds4_model.hpp:52-57 (ssd_cache_gb auto -1, ssd_policy 0) ; src/dsv41/ds4_store.hpp, ds4_pool.hpp, ds4_os.hpp | ssd_cache auto (-1); policy lru (0); reserve 192 | tests/dsv41/store_test.cpp; docs/FILE-READ-ds.md, GROUPSWAP-COPY-ds.md |
| F25 | Expert copy arena and pinned copies | Copy budget, NUMA, hugetlb, pin RO, all-copies | ds4_model.cu:9087-9255 (DS4_COPY_HUGETLB, _GB, _NUMA, _PIN_RO, _PIN auto), :9452-9453 (DS4_COPY_ALL), :9098 | auto | docs/GROUPSWAP-COPY-ds.md (unchecked copies) |
| F26 | IO queue and read-ahead | EDF read order, yield, cap; prompt read-ahead; readers; IO CPUs; flow (streamed prompt reads) | src/dsv41/ds4_pool.hpp:185-187 (DS4_RA_ORDER default true, DS4_RA_YIELD false, DS4_IO_STATS true); ds4_model.cu:7398 (DS4_READAHEAD_MB 2048), :4569 (DS4_READERS), :4573-4604 (DS4_FLOW on, DS4_FLOW_TP, DS4_FLOW_DIRECT), :15918 (DS4_FLOW_PUMP_WAIT), :9989 (DS4_IO_CPUS), :11182-11198 (DS4_IQ_PF_COLD, DS4_SERIAL_PREFETCH), :11327 (DS4_MISS_SPLIT default on), :11820 (STRATA_RESIDENCY_FILE) | flow on; read-ahead 2048 MB; ra order on | docs/FILE-READ-ds.md; docs/S13-ds.md; tests/dsv41/ds4_io_selftest (DS4_IO_SELFTEST at ds4_main.cpp:2514) |
| F27 | Cross-layer swap and second pass | One layer evicts another's expert slot; second swap round when stand-ins are on; copy budget; cold/min/max knobs | ds4_model.cu:11932-11941 (DS4_CROSS_SWAP on; DS4_XS_BUDGET 0.10, _PICKS 4000, _IDLE 6, _PROBE 4, _TOL 0.05, _WAKE 0.10, _CLAMP_LO/HI), :2204-2207 (DS4_SWAP_SECOND_PASS on; DS4_SWAP2_MIN/MAX/GAP/COLD), :11932 (DS4_SLOT_SHARE on) | cross on, second pass on (code) | docs/S6-cross-layer-swap-ds.md (275 lines), S8-S9-ds.md, PORTS-S6-S9-RESULTS-29NOV.md |
| F28 | Calibration / chunk learner | Learns the prompt chunk size: off with DS4_CHUNK_LEARN=0; DS4_CHUNK overrides; read cost | ds4_model.cu:5877-5890 (DS4_CHUNK_LEARN on by default, DS4_CHUNK_READ_COST 0.05), :3723-3741 (DS4_CHUNK, _MIN), :3660 (DS4_NO_CHUNKS), :3741 | on (code) | docs/CALIBRATION-ds.md (157 lines); tests/dsv41/lalearn_test.cu |
| F29 | Latency/learn "lalearn" (layer-attention learner) | Learner kernels and host code | src/dsv41/ds4_lalearn.cu, ds4_lalearn.cuh; ds4_main.cpp:248 (STRATA_DS4_DSPARK_CUM) ; ds4_model.cu:4728 | see code | tests/dsv41/lalearn_test.cu (CMake ds4_lalearn_test) |
| F30 | Slots, kept conversations, reuse, refresh | SAVEKEPT/ADOPT, slot files DS4SLOT1/DS4META2, reuse, KV refresh on idle | see section E; ds4_main.cpp:2150-2180 (DS4_KV_REFRESH, _IDLE_MS, _MAX_WAIT_S), :2237, :1516-1562 (DS4_REUSE_DEBUG), :2807-2880 (DS4_FEEDLOG, DS4_TOKLOG, DS4_NO_EOS) | refresh off unless DS4_KV_REFRESH set (code) ; reuse on | slot_test.cpp, kvslots_ledger_test.cpp, serve/test_slots.py |
| F31 | Session/prompt cache tail | Prompt tail reuse and skip | ds4_model.cu:2214 (STRATA_PROMPT_TAIL), :16850-16851 (DS4_YOCO, fallback STRATA_DS4_PROMPT_SKIP), :16903 (DS4_YOCO_KEEP) | DS4_YOCO: see code (read at :16850); STRATA_DS4_PROMPT_SKIP=1 in ROWS | none by name; docs/PROMPT_CACHE_TAIL.md (shared) |
| F32 | DS server DSML tool calls | DSML parser for the V4.1 tool-call format and the template swap | serve/dsml.py (DsmlOutputParser, to_dsml_force, pick_template), serve/fixtures/deepseek41/chat_template.jinja, serve/server.py:4923-4929, 10399-10405 | on for arch deepseek41 | serve/test_dsv41.py (60) |
| F33 | Prompt tokens and chat template (DS) | tokenizer, template, effort words, EOS | serve/chat_template.jinja (shared), serve/fixtures/deepseek41/, serve/server.py:9987-10001, 4923 | - | serve/test_dsv41.py; test_prompt_encoder.py (shared) |
| F34 | Sampling, EOS and answer room (DS) | model card defaults temp 1.0 top_p 1.0; answer_room; reasoning budget | serve/server.py:10001, 4803, 6368 | - | serve/test_model_card_sampling.py, test_reasoning_*.py (shared) |
| F35 | Monitor timeline (DS) | Decode timeline on/off, host times | ds4_timeline.hpp (DS side); tests/dsv41/timeline_test.cpp (CMake ds4_timeline_test); serve/server.py:8573 (/v1/monitor/timeline); serve/server.py:4409-4410 (STRATA_TIMELINE_FILE/CTL env) | off unless switched on (server.py comment) | serve/test_timeline.py, test_monitor.py |
| F36 | Dense/CPU expert lane flags | CPU lane threads, SMT, lane spin | ds4_main.cpp:2585 (--cpu-threads, 0 = physical cores); ds4_model.cu:468 (DS4_CPU_SMT), :552 (DS4_UMA_HEADROOM_GIB), :13894 (DS4_LANE_SPIN_MS default 2) | see flags | tests/dsv41/ds4_cpu_bench.cpp (bench) |
| F37 | Tensor parallel (--tp) and threads | TP across runs of same GPUs; host threads per GPU | ds4_main.cpp:2608-2610; ds4_model.hpp:~82-85 (tp=2, threads=false); ds4_model.cu:3639 (DS4_TP_ALIGN 128), :3934-3979 (DS4_SPLIT) | tp 2 (Options), threads off | tests 0 by name (check tests/terminal/test_dsv41_* for --tp) |
| F38 | Penalties of DS4 prompt (STRATA_PENALTY_PROMPT) | counts prompt tokens for penalties | ds4_main.cpp:1817 | off | none |
| F39 | Placement / VRAM experts (auto) | VRAM experts share, auto, reserve; placement by miss; placement by value | ds4_main.cpp:2584 (--vram-experts), :2585; ds4_model.cu:8573 (DS4_PLACE_BY_VALUE default on), :8652 (DS4_NO_AUTO_VX), :9419 (DS4_PLACE_HASH debug), :18455 (DS4_PLACE_BY_MISS), :8647 (DS4_UMA_GPU_RESERVE_GB); ds4_main.cpp:2580-2581 (--reserve-mib, 600) | auto | docs/S7-placement-by-miss-ds.md; tests 0 by name |
| F40 | Metal (Mac) path | Separate Metal engine tree (metal/src/engine) not in src/dsv41; STRATA_METAL_* envs apply to src/dsv41/ds4_model.cu:8331-8365 | ds4_model.cu:8331-8346, 8365 (DS4_ZC) | - | docs/DEEPSEEK_MAC.md, MAC.md |
| F41 | Lend / layer-major / loop prefill | DS4_LAYER_MAJOR (layer-major prefill), DS4_LAYER_CACHE_MB, DS4_CHUNK_SGEMM, DS4_NO_CHUNKS | ds4_model.cu:16774 (DS4_LAYER_MAJOR), :16797 (DS4_LAYER_CACHE_MB), :7263 (DS4_CHUNK_SGEMM) | see code | none by name |
| F42 | Chunked prompt path (DS4_CHUNK, DS4_WINDOWS) | chunks of N tokens through each layer; windows of 16 | ds4_model.cu:3741-3743 (DS4_CHUNK, _MIN), :3658 (DS4_WINDOWS), :3660 (DS4_NO_CHUNKS); ds4_main.cpp:3654 comment on --prefill-chunk | 2048 or 8192 with experts read in place (ds4_model.hpp:~90) | docs/FEATURES-deepseek.md (DS4_CHUNK) |
| F43 | Engine debug and selftests | About 60 switches: DBG_*, *_SELFTEST, DUMP_*, PROF, TLOG | see section A "Debug" and "Trace" | off | tests 0 for most; several SELFTEST switches are run by tests/dsv41 binaries |
| F44 | Fault injection | DS4_INJECT_FATAL (N tokens), DS4_INJECT_FATAL_ONCE (ds4_model.cu:409-413 in ds4_main.cpp) | ds4_main.cpp:409-413 | off | serve/test_fatal_gpu_restart.py, test_fatal_recovery.py (shared) |
| F45 | Launch checks | DS4_LAUNCH_CHECK (ds4_launch.h:13) reports a failing kernel launch | src/dsv41/ds4_launch.h:13-20 | off | none |

Notes on F-items:
- F12 (trace): ds4_main.cpp has no DS4_TRACE handling of its own; the file is opened in ds4_model.cu:2382.
- F13: pick_path is called at ds4_model.cu:18661 and :18679.
- F24: the "ZC" and "store_early" names are in section A; the list in F24 is representative, not exhaustive.
- Items with "by name 0" are not named in any test: they are untested in the repo, not known broken.


## G. Docs that describe DS behaviour (docs/*.md unless noted)

Current reference (must match after the port): docs/DEEPSEEK41.md (198 lines: model, pack, setup, DSpark, Engram flags); docs/FEATURES-deepseek.md (403 lines, generated 1 Nov 2026 at 88f3de04 by tools/features_ref.py; STALE vs f2bad3849: it misses about 80 env names that the source now reads, e.g. STRATA_KV_GROW*, DS4_DENSE_RING, DS4_RING_FAR/ONLY/WORTH, DS4_SUBFIT*, DS4_STANDIN_*; regenerate from source, do not hand-edit, its header says so); docs/HOTROD-DSV41-PORT.md (341 lines); docs/DEEPSEEK_MAC.md; docs/MODELS.md (DS sizes); docs/INSTALL.md, docs/DETAILS.md (1535 lines, shared reference, DS sections); docs/TROUBLESHOOTING.md; docs/MULTI_GPU.md; docs/DGX_SPARK_LINUX.md; docs/STRIX_HALO.md and STRIX_HALO_WINDOWS.md; docs/INTEL.md; docs/MAC.md; docs/AMD_HIP.md; docs/AI_REFERENCE.md; docs/AI_SETUP.md; docs/DEVELOPER_INTEGRATION_HANDOFF.md; docs/IMAGES.md; docs/MCP_IMAGES.md; docs/LOGIT_BIAS.md (shared); README.md (DS mentions).

Feature docs (one per feature; each names an item in sections A/F):
- docs/KV-GROW-ds.md (392 lines): --kv-grow map, verdict, what is built (F7).
- docs/ROLLBACK-ds.md (120): DS4_ROLLBACK, opt-in, default off (F14).
- docs/PENALTIES-ds.md (107): penalties (F15).
- docs/FILE-READ-ds.md (132): file-read speed features (F24, F26).
- docs/GROUPSWAP-COPY-ds.md (71): unchecked group-swap copies (F25).
- docs/RING-SWAP-RACE-ds.md (47): possible stale table write, ring free against same-layer swap (30 Nov); open item (F9).
- docs/S6-cross-layer-swap-ds.md (275): cross-layer swap, opt-in at the time (F27).
- docs/S7-placement-by-miss-ds.md (84): placement by miss (F39).
- docs/S8-S9-ds.md (76): second-pass swaps (F27).
- docs/S11-S12-ds.md (79): launch fusions (hypothesis: DS4_FUSE_LEARN / DS4_FUSE_ROUTE, ds4_model.cu:1875-1876).
- docs/S13-ds.md (163): read-ahead order and learner timing (F26, F18).
- docs/S14-ds.md (165): stand-in strictness per request (F16: standin_floor, standin_mult).
- docs/S15-ds.md (60): smaller server items.
- docs/Q1-ds.md (117): substitute-fit learner (F19).
- docs/Q2-Q3-ds.md (69): per-layer thresholds, budget, learning (branch ds-q23).
- docs/Q4-Q7-ds.md (195): Q4 and Q7 (branch ds-q47) (F20, F16 Q7 knobs).
- docs/Q6-ds.md (79): re-check improvements (STRATA_TUNE_*, F16).
- docs/R5-R7-ds.md (48): reliability items ported from the Qwen tree (branch ds-r57).
- docs/BATCH-ds-features.md (174): --batch refused features made per slot (F23).
- docs/BATCH-ds-stage1.md (95), BATCH-ds-stage2.md, BATCH-ds-stage3.md, BATCH-ds-stage4.md (91): batch stages; BYIELD (C).
- docs/BATCH-ds-plan.md, BATCH-ds-handover.md, BATCH-ds-qwen-map.md: plan and map.
- docs/CALIBRATION-ds.md (157): calibration map and port (F28).
- docs/PORTS-S6-S9-RESULTS-29NOV.md (45): what was ported and what tests showed; S6 refuses with ring+lend (F10).
- docs/PORT-CANDIDATES-28NOV.md (140): main features not yet on the DS branch (a gap list, not behaviour).
- docs/release-notes-0.2.4.md, 0.2.4.1, 0.2.4.2, 0.2.7 (DS mentions; history).
- docs/benchmarks/, docs/work/, docs/paper/: not read in this pass.

Doc ages: several feature docs describe switches that were "opt-in" or "branch" at writing time (S6, Q*, R5-R7). The code default may have changed since; the code is the source of truth for defaults in this checklist.

## H. Tests that must keep passing

Python (run from the repo root):
- serve/test_dsv41.py (60 tests): `python -m unittest serve.test_dsv41 -v`; fake engine, no GPU; STRATA_DSV41_PACK adds the real-tokenizer check.
- serve/test_ds_pictures.py (18): DS pictures through the engine's tower.
- serve/test_runconfig.py (11): the Settings rows including kv_grow, dspark, pictures, parallel.
- serve/test_slots.py, serve/test_parallel.py, serve/test_warm.py, serve/test_split.py (shared; DS branches), serve/test_abort_sync.py (STOP line), serve/test_dead_client.py (client_dead_s).
- serve/test_vision_*.py (shared vision paths: test_vision_busy, _elastic, _elastic_http, _start_error, _token_limit, _tool_image, _workdir), serve/test_images.py.
- serve/test_timeline.py, serve/test_monitor.py (Monitor timeline).
- serve/test_reasoning_*.py, test_model_card_sampling.py (DS model-card defaults).
- tests/terminal/test_dsv41_*.py (12 files: async_t, context, engine, fit, fit_mac, import_preview, own_files_and_mmproj, prefill_chunk, tui_items, tune, upgrade) and test_launch_dsv41.py, test_pack_gguf_engram.py, test_calibration_ds.py, test_speed_switches.py, test_engine_manifest.py: terminal and setup side of the DS pack.

C++/CUDA (src/dsv41 tests; CMake target only when STRATA_BUILD_DSV41=ON, default OFF, CMakeLists.txt:884 and :939-975):
- ds4_batch_test (tests/dsv41/batch_test.cpp), ds4_slot_test (slot_test.cpp), ds4_experts_rule_test, ds4_pick_rule_test, ds4_timeline_test, ds4_standin_tune_test, ds4_tune_selftest, ds4_standin_req_selftest, ds4_rollback_selftest, ds4_lalearn_test (lalearn_test.cu), ds4_standin_test (standin_test.cu), ds4_iq_test, ds4_tq_test (+ _portable), ds4_gg_bench, ds4_route_guard_test (EXCLUDE_FROM_ALL).
- NOT in CMake (no add_executable found): kvgrow_arith_test.cpp, kvgrow_move_test.cpp, kvslots_ledger_test.cpp, store_test.cpp, ds4_gguf_test.cu, ds4_cpu_bench.cpp, ds4_mx_bench.cpp, q3k_dump.cu, tqw_hip_test.cpp, gg_dot_bench (is in CMake as ds4_gg_bench). Build status unknown: check before relying on them.
- In-binary selftests (run by the engine when the env is set, exit at =2): DS4_IO_SELFTEST (ds4_main.cpp:2514), DS4_STANDIN_REQ_SELFTEST (2518), DS4_RB_SELFTEST (2522), DS4_PEN_SELFTEST (2526), DS4_TUNE_SELFTEST (2530), DS4_LOWRANK_SELFTEST (2534), DS4_SUBFIT_SELFTEST (ds4_model.cu:15035), DS4_LAYER_SELFTEST (5473), DS4_XS_SELFTEST (11989). Each is GPU-free except where noted (hypothesis; not read).
- Parity and bench binaries in src/kernels/ (outside src/dsv41) are shared with Qwen: not listed here.

## I. Unsure / needs a decision

1. Hash-routed layers (F4): not found anywhere in Strata-ds. Needs the user to say what this means.
2. kv-grow default: code says on (ds4_model.hpp `kv_grow = true`), the nearby comment says "Off unless asked". Read docs/KV-GROW-ds.md before porting.
3. DS4_RING default: code 0, serve config 32, ROWS 0.0. Port the config value and the code default separately.
4. Server commands the DS engine does not implement: VRAM (serve/server.py:1648, route /v1/vram at server.py:8562; ds4_main.cpp has no VRAM handler and no --vram-elastic flag), SAVE/RESTORE (server.py:2837), the session progress and SWAIT lines (server.py:2826-2834 docstring). On DS these answer ERR (hypothesis; not run). Gap, not loss, unless Qwen-side tests expect them.
5. `GEN 0 prefill=1 <ids>` (server.py:2603) is sent for prefill-only requests. DS parse_gen (ds4_main.cpp:483-530) has no branch for `prefill`: it falls through to ignore (hypothesis). The DS behaviour of a 0-token GEN for /v1/prefill is unverified.
6. The stdin error text lists only GEN, GENI, STOP, QUIT (ds4_main.cpp:1437) though BGEN/APPEND/SAVEKEPT exist. Harmless, but a parser test must not assume the list.
7. Engram presence/enable logic and the Engram read thread counts were not traced past the header (F1).
8. DS4_LEND: when the variable is set, only the exact string "1" enables lend (ds4_model.cu:13520-13521, `strcmp(env, "1") != 0` returns off); 0, on and true all turn it off. When unset, lend follows the ring. A port that writes another value silently turns lend off.
9. DS4_FLOW, DS4_YOCO, DS4_LOOKAHEAD defaults: read at each site; one site each was not traced to the default branch.
10. 385 env names is the count of unique strings: it includes names in comments that the engine never reads (e.g. names only in `//` text). I did not separate comment-only hits from live reads for every name; the TSV (tmp/port_plan/env_inventory.tsv) has the first site, and a live read should be checked per name before retiring it.
11. Risk ranking for the port (riskiest first): (a) ring + LEND + RING_STICKY + copy arena (lend buffers, arena slots, async copies; RING-SWAP-RACE open); (b) slot file format and SAVEKEPT/ADOPT (binary format, kept folder caps); (c) DSpark drafter and verify rounds (verify path shares state with stand-ins); (d) batch per-slot state (BGEN/BSTOP/BYIELD, STRATA_BATCH_*); (e) Engram row reads on reader threads; (f) vision tower (GPU residency, lazy load); (g) stand-in/mask/learners (persisted learned state; profile file); (h) kv-grow (arena moves at quiet points).
12. This pass did not build, run, or read every line of the 1.1 MB ds4_model.cu; per-item defaults marked "see code" were not all traced.

