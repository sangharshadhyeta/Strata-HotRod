# Process-wide state audit: Qwen4 + DeepSeek-V4.1 in one process

Tree: /home/Projects/hotrod/Strata-living-ds, branch living-ds, head f4d8db9c4. Read-only audit; nothing built or run.
Scope: src/core, src/prefill, src/kernels (cpu + cuda host code), src/program (file-scope and stdio; the main body
was checked for stdio and statics only), src/dsv41, include/strata. Test files (*_test.cpp, *parity*, *bench*) skipped.

Classes: PER-MODEL (must become a context object or be keyed by model id); UNSAFE-IF-SHARED (safe today only
because one model is loaded, or only one engine's code reaches it, but two engines write/read the same storage);
PROCESS-WIDE-OK (identical for both models, or a process-level resource by nature).
"(hyp)" marks a hypothesis not run.

Approximate totals from grep (includes some test-only noise, so treat as order of magnitude):
- env-cached-once statics (`static const x = getenv...`): ~574 (PROCESS-WIDE-OK, see G-env)
- all getenv calls: ~1355
- thread_local declarations: ~90
- atexit registrations: 14
- once_flag: 9
- `__device__` declarations: ~598 (mostly constant tables; mutable ones listed below)
- std::cin / std::cout: 2 (both DS serve stdin)

## 1. Global groups and their classes

### G1 PER-MODEL: learned-state singletons in src/core/expert_source.cpp (about 71 file-scope variables)
- :2411, :2415 static counters `g_direct_requested`, `g_direct_read`, `g_prompt_cached` (UNSAFE, stats only)
- :5006-5008 static `pf_released`, `pf_published`, `pf_rk_read`, `pf_rk_skip`, `pf_jb_us/n` (UNSAFE, stats)
- :5975 `g_model_top_k`, :5976 `g_rank_clamp_noted`, :5997 `g_tail_skip_rank`, :6010 `g_rank_cutoff`, :6023 `g_tail_read_skip`,
  :6028 `g_tail_weight`, :6043 `g_tail_weight_from`: the model's top-k and tail-rank policy (model shape; PER-MODEL)
- :6051-6056 `g_skip_ne`, `g_mult_gen`, `g_mult_layers`, `g_earn`, `g_earned`, `g_layer_mult[]`, `g_layer_mult_init`
- :6074-6077 `g_lhist`, `g_lwsum`, `g_lshape`, `g_skipcnt` (per-layer histograms and multipliers)
- :6078-6084 `g_live_on`, `g_live_share`, `g_live_win`, `g_live_settled`, `g_live_calm`, `g_live_path` (:6083; set :6606
  in `layer_live_persist`), `g_live_layers`
- :6108-6125 `g_lr` map, `g_lr_mu`, `g_lr_off`, `g_lr_model` (:6113, model identity), `g_lr_refused`, `g_lr_v2`, `g_lr_rank_file`,
  `g_lr_calls/next_check/served/on/quiet`: the lowrank.bin loader. Uses a model identity but holds ONE model's state.
- :6264-6272 `g_sh_tick[]`, `g_sh_mu`, `g_sh_on`, `g_sh_loaded`, `g_sh_w[]`, `g_sh_cand[]`, `g_sh_stamp`, `g_sh_rec`
- :6431-6443 `g_ls[][4]`, `g_ls_calls`, `g_ls_counted`, `g_ls_not_counted`, `g_ls_win`, `g_ls_mask`
- :6482-6488 `g_slot_f[]`, `g_slot_nsm_settle[]`, `g_slot_prev[]`, `g_slot_settled`, `g_slot_loaded`, `g_slot_calm`, `g_slot_mu`, `g_slot_rounds`
- :6903-6906 `g_layout_mu`, `g_layout_used`, `g_layout_written`, `g_layout_path`
- :7506-7512 `g_warm4_mark`, `g_warm4_pass`, `g_ta_quiet`, `g_ta_this`, `g_ta_restricted`
- :7582-7583 `g_pred_need`, `g_pred_why[]` (router predictor decision, per slot)
- :6651 `static bool registered; std::atexit(layer_live_save)`: one save of `g_live_path` at exit (PER-MODEL path)
- :6489 `slot_path()` = parent of `g_live_path` + "slot-share.bin" (PER-MODEL path)
Fix (smallest): one `struct ExpertLearn { ... }` holding this group, owned by the Qwen expert source (FileExpertSource)
and passed as `ExpertLearn&` to the functions in :5975-7583. Mechanical move; no behaviour change.
Note: DeepSeek does not call these functions (its own ds4_lowrank.hpp / ds4_layer_rule.hpp have their own copies, hyp).

### G2 PER-MODEL: file-scope model state in src/program/generate.cpp (before main at :3271)
- :176 `g_lat_tab` (LatentTab), :1688 `g_pl_diag`, :1746 `g_model_key` (set :4551 in main from the GGUF shape: the
  learned-profile key), :1786-1788 `g_layer_sens_path/mtime/layers`, :1823-1824 `g_learned_profile_taken`,
  `g_profile_stale`, :1844 `g_la_learn_defaulted`, :2213-2214 `g_vram_min_persisted`, `g_vram_captures_persisted`,
  :3050 `g_recheck_pf`, :3129-3130 `g_slots_batch`, `g_slots_from_saved`, :3199 `g_loop_cap`.
Fix: move into the Qwen engine's options/state struct (one per engine).
Also :3084 `g_start_argv` is PROCESS-WIDE-OK (argv), but the exec fallback re-execs the whole process (note).

### G3 PER-MODEL: src/kernels/cpu/expert_layout.cpp (the loaded native_experts.txt)
- :21 `ExpertLayout g_layout;` (anon namespace); :24 `expert_layout()` returns it; written :452 (no native pack branch)
  and :673 (end of `expert_layout_load`). A second load overwrites the first. Hypothesis: today the only reader is Qwen
  (DeepSeek includes the header only, src/dsv41/ds4_gg_cpu.cpp:15; its own `expert_layout()` at ds4_model.cu:3479 is
  unrelated), so it is latent until DS reads it.
- :29 `cap`, :248, :281-299 cpuid caches: PROCESS-WIDE-OK (CPU topology).
Fix: return `std::shared_ptr<const ExpertLayout>` from `expert_layout_load`; store it in the engine's expert source;
`expert_layout()` takes it as an argument.

### G4 PER-MODEL: src/kernels/cpu/hadamard.cpp:7-11 `HadamardSpec g_spec` with `hadamard_set` / `hadamard_spec` / `hadamard_signs`
Written by expert_layout.cpp:448 (`hadamard_set({})`) and by expert_layout_load for v5 packs. Same fix as G3: keep the
spec inside the ExpertLayout object.

### G5 UNSAFE-IF-SHARED: the shared decode timeline, include/strata/core/decode_timeline.hpp
- :51 `inline State g_state;` (one ring: `layers[]`, `reads[]`, `layer_next`, `read_next`, `on`, `win`, `last_layer`, `workers`)
- :55 `g_base` (the run clock): PROCESS-WIDE-OK
- Users: Qwen src/core/expert_source.cpp:835 (`tl_ns`, `decode_timeline::ns`); DeepSeek src/dsv41/ds4_timeline.hpp:8-19
  (`namespace dt = strata::decode_timeline`) and its writer thread.
Effect (hyp, from reading): both engines `layer()` into the same ring with one `last_layer` exchange and one `win` counter,
so the win count and per-layer records mix; `on` is one flag.
Fix: make `State` an object owned by each engine and pass `State&` to `dt::layer/read/...` (the ring is already a struct).
Keep `ns()` and `g_base` as they are.

### G6 PER-MODEL: src/core/native_head.cpp:110-113 `g_embed` / `set_native_embed` / `native_embed()`
One pointer for the process. Fix: pass the embed object to the head (per engine).

### G7 PER-MODEL: src/kernels/cuda/cvec.cu:14-20 `Cvec g_cvec`, `g_on_host`, `constexpr kDevices = 64`, `DevTables g_dev[64]`, `g_dir_host`, `g_s_host`
Control vector applied process-wide; the device tables are per device. DeepSeek does not use cvec (grep empty).
Fix: move into the Qwen engine; key `g_dev` by engine id if DeepSeek ever needs one.

### G8 PER-MODEL: flags set per engine
- src/core/peer_experts.cpp:22 `g_peer_portable` (`set_peer_portable` :23): PER-MODEL flag.
- src/core/expert_cache.cpp:597 `g_cache_vmm` (`set_vmm`): PER-MODEL flag.
- src/core/native_dense.cpp:39-41 `g_layer_lb`, `g_layer_le`, `g_trunk_layers` (set by `NativeDense::set_layer_range` :236
  and `set_trunk_layers` :237; read in `in_range` :42-44 and :153). Load-time filter; UNSAFE if read after a second load.
  Fix: members of the NativeDense instance.
- src/kernels/cuda/native_mmvq.cu:1193 `g_multi_exact`, :1195 `g_b6_rows`, :1858 `g_wave_off`, :2098 `g_q6p_grid_override`,
  :2178 `g_q6_bypass` (set by the load-time self-test :2319-2369), :3093 `g_tune_rows`.
  UNSAFE-IF-SHARED: one model's self-test toggles `g_q6_bypass` and the grid override while the other model's kernels run.
  Fix: pass them as launch parameters or keep them in the per-engine kernel table.
- src/prefill/gemm.cu:762 `g_dense_f32` and src/kernels/cuda/dequant_bf16.cu:283 `g_dequant_wide`: set by test/bench
  setters; PROCESS-WIDE-OK in serve.
- src/kernels/cuda/iq_kernels.cu:4236 `g_exp_mode`, :4291 `g_exp_phase`: bench setters; PROCESS-WIDE-OK in serve.

### G9 UNSAFE-IF-SHARED: pinned host pool lists and K/V totals, src/core/layer.cpp
- :578 `g_kv_host_grow`, :579 `g_kv_host_reserved` (bytes pinned at the full context), :589 `g_host_pools`
  (vector of HostPool, :580-588), :673 `g_kv_elastic`, :674 `g_kv_elastic_init`, :680 `g_pools` (vector of ElasticPool, :674-679),
  writes :729, :823, :826. The reserved-byte total is process-wide, so one engine's accounting sees the other's pools.
- :793-794 `static ring_off`, `main_off` (env, PROCESS-WIDE-OK); :1203 `static StageTimer g_st` (stats, UNSAFE minor).
Fix: move the pool lists and reserved total into a per-session struct.

### G10 UNSAFE-IF-SHARED: per-device HC scratch in src/core/native_dense.cpp
- :297 `g_hc_scratch[64][2][2]`, :298 `g_hc_ev[64][2]`, :299 `g_hc_ev_set[64][2]`: bf16 scratch per device, allocated at load.
A second model loaded on the same GPU overwrites these pointers, so the first model's graph reads or writes the second's scratch.
Fix: key by (engine id, device) or move into the NativeDense object.

### G11 UNSAFE-IF-SHARED: CPU pool NUMA plan and diagnostics, src/kernels/cpu/pool.cpp
- :701 `NumaSplitPlan g_numa_plan`, :702 `const ExpertPool* g_numa_owner`; written :923-924 (ctor), cleared :954-955 (dtor if owner);
  read by `active_numa_split()` :705. Last writer wins; the owner check only guards the dtor. DeepSeek does not call it (grep).
  Fix: store the plan inside the ExpertPool and return it per pool; remove the global.
- :687 `g_diag_pool` (atomic, diag print at exit) and `diag_active_pool`: UNSAFE (diag; one pool).
- :79 `g_host_core`, :86 `g_pool_cores`: CLI topology set once before pools exist: PROCESS-WIDE-OK.
- :124-420 `fscanf` of cgroup/CPU files: PROCESS-WIDE-OK (reads of the machine).

### G12 UNSAFE-IF-SHARED: src/core/verify.cpp (Qwen verifier process globals)
- :443-444 `std::mutex mu; std::map<int, unsigned long long*> blocks;`: inside a struct (per-verifier, per-device counter blocks); OK.
- :741 `DraftTrace` + :752-768 `draft_trace()`: one file from STRATA_DRAFT_TRACE (:752 layers, `fopen` in the same block). UNSAFE: two engines
  write one file with different window streams. Fix: key the path by the engine.
- :951 `g_diag_verifier` (atomic single pointer; diag): UNSAFE diag.
- :957 `g_live[kLiveMax=16]` (all live verifiers for release at exit): PROCESS-WIDE-OK until both engines exceed 16 verifiers (stages).
- :979-981 `g_trace_ring[kTraceN]`, `g_trace_next`: one ring for both engines' handshake events (diag): UNSAFE diag.
- :1233 `g_lp_cnt_blocks`, :1268 `g_lp_sub_blocks`, :1506 `g_lp_skip_blocks`, with atexit reports (:1251, :1302, :1815, :3927):
  one report per process mixing models. UNSAFE diag.

### G13 UNSAFE-IF-SHARED: src/core/mtp.cpp (Qwen MTP profiler globals, anon namespace)
- :1542 `MtpProf g_mp;` (stamps `base`, `stamp()`, `collect`, `report` at :2088-2554), :2370 `DraftTiming g_dt;` (fields and
  event pairs `eb[]`, `ea[]` at :2483-2546). Stamps from two engines' threads race; report prints per process. UNSAFE diag.
  Fix: members of the MTP context.

### G14 UNSAFE-IF-SHARED: stdin and stdout (channels; detailed in section 3)
### G15 UNSAFE-IF-SHARED: Qwen cuda/cublas handles
- Per call sites: gemm.cu:248 (hipblasLt), :586, :625 (cublasCreate), loop_adapter.cu:894, proj_lora.cu:212, ds4_vision.cu:461
  are per-object, so OK.
- gemm.cu:191-194 `RocBlasState` (handle, table, `cache` map :411, `fallback_shapes`): which object holds it is UNSURE;
  if a process-wide singleton, its cache is keyed by shape only, which is harmless, but its handle must not be shared across
  devices. (unsure)
- ds4_model.cu: `cudaSetDevice(devs[..].id)` calls (2109-2710) set the thread's current device and restore it (:2453). OK if each engine's
  work stays on its own threads.
- src/core/session.cpp:578 `physical_cores(false)`: PROCESS-WIDE-OK.
- src/core/device.cu:89 `g_primary_device` (set once by `set_primary_device` :91, read by `primary_device()` :92): PROCESS-WIDE-OK
  (one device policy). Two engines wanting different primary devices would need it per engine. (note)
- device.cu:145-210 `budget_adapter` statics (mutex, adapters[16], warmed/retried/said): PROCESS-WIDE-OK (once messages; the second
  engine's warning is silent).
- src/core/device.cu:273, :330 `cudaSetDevice(ordinal)` in the device open paths: per thread, OK.

### G16 UNSAFE-IF-SHARED: src/core/conversation_copy.hpp and conversation_memory.cpp
- conversation_copy.hpp:32 `thread_local std::vector<cudaStream_t> streams`, :114 `thread_local std::vector<cudaEvent_t> events`,
  both indexed by device. PROCESS-WIDE-OK when the two engines use different threads; if they share a thread, they share a private
  stream (serialized, not corrupted). (note)
- conversation_memory.cpp:28 `std::atomic<uint64_t> g_memory_limit_bytes{0}`: PROCESS-WIDE-OK (the process RAM budget; it should
  stay process-wide). :271 `static std::atomic<bool> warned`: once message.

### G17 DeepSeek (src/dsv41/ds4_model.cu), per-model bugs in statics
- :11120-11137 in `lookahead_prefetch`: `static LaPool* pool`, `static bool reg`, `static Impl* self = this`.
  `la_guess` is a member but is assigned only when `pool == nullptr` (:11127). A second Impl never assigns its own `la_guess`
  and reads `la_guess[(size_t) l.il]` (:11137), which is out of range. The atexit lambda at :11133 reads the first Impl's counters.
  The whole function is inside `#if defined(STRATA_METAL)` (its call at :18315 is too), so it is not compiled in the CUDA build
  (checked by reading). Fix if ported: move `pool`, `reg`, `la_guess` into Impl members.
- :9660 `static double cached = -2.0` in `store_gb()`: decided once from the first Impl's `o.ssd_cache_gb` (:9662).
  UNSAFE: the second model inherits the first's RAM-tier decision. Fix: member.
- :11820-11822 `residency_write`: `static file` (STRATA_RESIDENCY_FILE), `static last` rate limiter: one file for both models; UNSAFE.
- :2651 `static la_last` (learner save every 2 min, per process): UNSAFE (minor; shared timer). Fix: member.
- :11918 `static int tick` in `store_watch`: UNSAFE (minor).
- :11082 `static const int d` (DS4_LOOKAHEAD) and :11080-11086 `la_depth()`: PROCESS-WIDE-OK (env).
- :16665-16672 `pick_path`: `static const bool adaptive` (env, PROCESS-WIDE-OK) and `static bool started` (once message).
- :15034 `subfit_selftest_once` `static bool done`: PROCESS-WIDE-OK (self test).
- :16849-16853 `yoco_mode` (env), :16774 `DS4_LAYER_MAJOR` env, :7223, :7398, :7585, :7602, :8365, :10014, :11866: env-once: PROCESS-WIDE-OK.
- :9452 `DS4_STORE_GB` env read in the store path: PROCESS-WIDE-OK.
- :467 `static const bool smt` (DS4_CPU_SMT env): PROCESS-WIDE-OK.
- Diagnostic counters (all UNSAFE-IF-SHARED, stats mixing and races if both engines' threads call):
  :2423-2430 `prof_mark` (`t_last`, `acc[5]`, `n`, `reg`, atexit); :11169-11171 cpu_experts_iq phases (`t_pre`..`n_calls`, atexit);
  :11185 `cold_n`, `warm_n`, `cold_ms`, `warm_ms`, `reg2`; :18097 `t_moe_*`; :18194-18195 `ph[8]`, `ph_prev`, `ph_n`; :18386-18387 `reg`
  with atexit :18387-18388; :18100, :18363 atexit.
- :5472, :9160, :10401, :11164, :11566, :11988, :3290: "said once" log statics: PROCESS-WIDE-OK message (the second engine's
  line is silent).
- :13948-13949 `static std::mutex trace_mu`: PROCESS-WIDE-OK.
- ds4_model.cu:2861-2867 static member functions (no state): OK.

### G18 DeepSeek src/dsv41/ds4_main.cpp
- :229-238 file-scope serve state: `g_round_log` (FILE*), `g_round_tag`, `g_spec_depth`, `g_batch_gate_pct`, `g_batch_defer_pct`,
  `g_batch_quantum_ms`, `g_round_conf`, `g_round_nd`. PER-MODEL (per-request state of the serve loop; the second engine's
  round tags and confidences would be written into the same vectors). Fix: a per-engine serve struct.
- :248 env; :277 `static`; :281 `rt_seq()` static counter (timeline sequence): UNSAFE minor (ordering across engines).
- :299 `static bool tl_init`; :392 static table; :409-410 `DS4_INJECT_FATAL` `static n` and `static seen`: UNSAFE minor.
- :476 `static bool said`: once.
- :1626 env; :1817 env; :2047-2048 `pm_prev[6]`, `pt_prev`; :2062-2063 `cpu_prev`, `sw_prev`, `hit_prev`, `mis_prev`;
  :2136 `prof_last`; :2149 `kv_refresh` env; :2157 `idle_ms`; :2167-2168 `sum_n`, `sum_same`, `sum_cmp`, `sum_kl`, `sum_s`;
  :2179 `max_wait_s`; :2843-2844 `tp`, `np`: all UNSAFE-IF-SHARED (per-process running totals; per-model in fix).
- :905-907 `std::signal(SIGTERM|SIGINT|SIGPIPE, SIG_IGN)`: PROCESS-WIDE-OK (process disposition; set once).
- :2543-2545 `signal(SIGSEGV|SIGBUS|SIGABRT, handler)` (backtrace + _exit): PROCESS-WIDE-OK; one handler per process.
- :122-175 `struct Lines` and the stdin thread: section 3.
- :7 header comment ("Maya's engine protocol on stdin / stdout").

### G19 DeepSeek src/dsv41/ds4_lalearn.cu:457 `LaLearn* g_la`, :578 set, :590 `release()` (`g_la = nullptr`), `active()` after it
PER-MODEL (a single learner pointer). Fine for one DS engine; becomes UNSAFE with two DS engines and is unused by Qwen.
Fix: pass `LaLearn*` in the DS engine's context.
- :478 `static const bool on` (env): PROCESS-WIDE-OK. :790 `file_header` static function: OK.

### G20 DeepSeek src/dsv41 other (device-indexed caches and thread-scoped hooks)
- ds4_gguf.cu:32 `std::atomic<int> g_errors` (count): UNSAFE minor.
- ds4_gguf.cu:242, :256 env: OK. :1034, :1048 env: OK.
- ds4_gguf.cu:1067-1068 `g_mu`, `std::unordered_map<cudaStream_t, Scratch> g_scratch`: keyed by stream, so PROCESS-WIDE-OK.
- ds4_gguf.cu:1202-1204 `static calls, jobsum, hist[9], seen` (diag): UNSAFE diag.
- ds4_gguf.cu:1445-1457 `thread_local` hook pointers (`g_part_override`, `g_learn_sel`, `g_learn_dst`, `g_sf_*`): PROCESS-WIDE-OK
  (thread-scoped taps; set and cleared around each call).
- ds4_kernels.cu:2600 `cache[64]` (device), :3138 `cached[64]` (sm_count per device), :2627-2628 `std::map<(device, stream), AttnSplitScratch>`
  keyed by stream: PROCESS-WIDE-OK (device and stream properties).
- ds4_iq.cu:1088 `state[16]`, :1130 `cache[16]`, :1406 `cache[64]`: per device: PROCESS-WIDE-OK.
- ds4_kernels.cu:3355, :3383; ds4_tq.cu:472; ds4_iq.cu:1228; ds4_kernels.cu:2584: env: OK.
- ds4_os.hpp:115 `static atomic n` (count), :130, :226 `static thread_local Ev`, :368 `thread_local v`, :408 env: OK (thread-scoped).
- ds4_pool.hpp:361 `thread_local bounce` (per-thread buffer): OK.
- ds4_gguf_cpu.cpp:266-272 `std::string g_tier_report` (from DS4_MX_TIER): PROCESS-WIDE-OK.
- ds4_gguf_cpu.cpp:62, :258 `detect()`, :343, :373 `pick_tier()`, :414 `prefetch_bytes()`: env/CPU: PROCESS-WIDE-OK.
- ds4_gg_cpu.cpp:30 `once ggml_cpu_init`, :93 `static int g_iq256`, :100-101 `once[2][32]`, `ok[2][32]`, :152 `fam`, :181 `g_iq512`,
  :238 and :272 `thread_local` buffers: PROCESS-WIDE-OK (env and CPU).
- ds4_iq_cpu.cpp:106 `iq_isa()`, :360 tables, :493 `w512`, :637-654 `mode`, `force_avx2`, `force_gather`, `allowed`, `once[4]`, `ok[4]`:
  PROCESS-WIDE-OK (CPU-measured mode; one measurement).
- ds4_tq_cpu.cpp:47, :102 `thread_local` tmp/unp buffers: OK.
- ds4_packinfo.cpp:31 `static const std::set` (from a fixed list): OK.

### G21 Qwen src/kernels/cpu/native_expert.cpp
- :80-81 and :119-120 `static std::mutex mu; static std::map<int,bool> memo` (per-type memo, mutex-protected): PROCESS-WIDE-OK (pure cache).
- :151-152 `call_once ggml_cpu_init`: PROCESS-WIDE-OK.
- :276-281 `ActDump` singleton: `static ActDump* d = new ActDump` with atexit flush (:276): one dump file for both models.
  UNSAFE-IF-SHARED (layers of both models mixed in one file). Fix: key the file by engine.
- :356-394, :435-562 env statics: PROCESS-WIDE-OK; :406-407 `call_once announced`: once message.

### G22 Qwen src/kernels/cpu/tq_cpu.cpp:127-134 `call_once` lookup tables; src/kernels/cpu/iq_avx*.cpp `static constexpr`: PROCESS-WIDE-OK (immutable).

### G23 Qwen src/core/expert_source.cpp:2965 `std::call_once(la_sr_once_)` (member of expert_source.hpp:1545): per instance: OK.

### G24 Qwen src/prefill (CUDA host code)
- src/prefill/moe_fused.cu:599 `std::mutex g_mu` (locked at :619): PROCESS-WIDE-OK if it only guards a shared kernel launch; unsure what it protects.
- src/prefill/kernels.cu:60-62 `__device__ g_f16_range_on`, `g_f16_range_max`, `g_f16_range_over`, :88 `g_act_f16`: device diagnostics, mutable,
  one set per module: UNSAFE diag if both engines enable them.
- src/prefill/gemm.cu:67, :80 `__device__ g_f16_range_on_g`, `g_f16_nonfinite`: same (diag).
- src/prefill/kernels.cu:2226-2227 `thread_local last_device`, `gfx11`: OK.
- src/prefill/gemm.cu:794 `static atomic told`, :1083 `static said`, :851 `static const int mode` (env + device): once/env: OK.
- src/prefill/ggml_cuda_host.cu:63 `static ggml_cuda_device_info info`: PROCESS-WIDE-OK (device info).
- src/prefill/mmq_kq_loader.cpp:108-116 `static Lib` dlopen, env flags: PROCESS-WIDE-OK (code).
- src/prefill/mmq_resident_sort.hpp:18, :28 env statics: OK.

### G25 Qwen src/kernels/cuda/s2_expert_grouped.cu:521 `g_select_old`, :523 `g_last_path` (atomic): UNSAFE diag (last path of either model).
### G26 Qwen src/kernels/cuda/iq_kernels.cu:2633-2643, :3348-3359, :4317 (env), :4309/:4313 setters: PROCESS-WIDE-OK.
### G27 Qwen src/kernels/cuda/fused_gr_body.inc, native_rope.cu, gr.cu, sampler.cu: env-once statics: PROCESS-WIDE-OK.
### G28 src/core/session.cpp:961 `static flush_us` (env): OK. src/core/layer.cpp:542-555 `register_first` env and `said`: OK.
### G29 src/core/dflash2.cpp:80, :214, :219, :486-490, :552, :565 env statics; :140-165 parse of a file: PROCESS-WIDE-OK.
### G30 src/core/vmm.cpp:44 `call_once` (VMM probe): PROCESS-WIDE-OK.
### G31 src/core/expert_cache.cpp:59 `static const long gib` (MemAvailable once), :384 `static const Vmm v`: PROCESS-WIDE-OK (machine properties).
### G32 src/core/remote_experts.cpp:357 `static const bool spin` (env): OK.
### G33 src/core/latent_tab.cpp:133: `lp` path from env: OK.
### G34 src/core/pinned.cu:93-650 `mapping_base/bytes` in a class; :529 `std::map done` (registered ranges, per object?): UNSAFE-IF-SHARED if it is a process registry for pinned ranges (unsure whether it is per-pool).
### G35 src/core/arch_defaults.cpp, src/core/conversation_file.cpp:938 (`pack native_experts.txt` path, per pack): per-pack path: OK.
## 2. Learned-state and profile file paths (keyed by pack dir, so distinct only if the packs are distinct)
- generate.cpp:4071, :4639, :4656 `profile-learned.bin` = parent(`--expert-profile`) / profile-learned.bin. Keyed by the pack dir.
- generate.cpp:1793 `standin-tune.txt` (parent of the profile or save path); ds4_model.cu:5583 "/standin-tune.txt" (DS pack dir). If both
  packs are in one directory they collide. (UNSAFE if same dir; PER-MODEL otherwise.)
- generate.cpp:12382 `layer-sens.txt`; :12409 `layer-live.bin` (parent of g_layer_sens_path); :12546 `online-tune.txt`.
- expert_source.cpp:6489 `slot-share.bin` (parent of g_live_path :6083).
- expert_source.cpp:6805 `lowrank.bin`; ds4_lowrank.hpp:425, :609, :712, :856, :990 "/lowrank.bin" (DS). Both engines have a lowrank.bin:
  the Qwen one (:6805) and the DS one. Two different pack dirs: OK.
- ds4_main.cpp:2706 `/expert-profile.bin` (pack dir), :676-883 `slot-*.bin` in the slot dir (DS session files).
- expert_cache.cpp:334 `learned_key_line("profile-learned 1")`: keyed profile header (model identity check). OK.
- ds4_tune_selftest.hpp:110 `ds4_tune_selftest.txt` (test): not a risk.

## 3. stdin / stdout / stderr (serve channels)

### 3a Qwen (src/program/generate.cpp main at :3271)
- stdout is unbuffered for the whole process: :3276 `std::setvbuf(stdout, nullptr, _IONBF, 0)`.
- stdin: a detached reader thread on `::read(0, ...)` (:14097-14099; `_read` on Windows), comment :14083-14084 explains why not
  `std::cin`. Lines are dispatched in the serve loop (GEN/GENI/STOP/QUIT and others).
- stdout protocol: 192 `std::printf` and 37 `fflush(stdout)` in the file (main body from :3271): READY :14399-14400, INFO :8824-8825,
  :14309, ERR lines (e.g. :15001, :15022, :15049, :15621, :16201, :16352), T/DONE token lines (protocol comment :9602),
  plus stderr `fprintf` lines throughout.
- The "T <id>" writes are at the emit points in the serve block (not traced one by one).
### 3b DeepSeek (src/dsv41/ds4_main.cpp main at :2512)
- stdin: `Lines::start()` thread (:163 `std::getline(std::cin, l)`); the queue, `stop`, `stop_queued`, `eof` and `q` are members
  of one `Lines` (:122-175). STOP/QUIT are process-wide in effect (:166-170 set `stop`).
- stdout: 45 `std::printf` and 30 `fflush(stdout)` (e.g. fatal GPU error :403-404, INFO :549, READY :559-560, NOTE :632-633,
  BT/BDONE :980-1004, RB :1048, PP :1621-1623, DONE :2034-2036, BADM :2120-2121).
- stderr: many `fprintf(stderr)` (:110, :262, :266, :400-402, :479, :526, :530, ...).
- signal dispositions :905-907 and :2543-2545 (process-wide, section G18).
### 3c Shared issues
- Two readers on one stdin would split lines randomly. One dispatcher must read stdin and route each line by an engine id
  (for example a `MODEL <id>` prefix, which the server must add).
- `QUIT` and `STOP` act on a process-wide flag on the DS side (ds4_main.cpp:166-170) and on the Qwen side (:14063-14100 reader): one
  model's QUIT ends the other.
- stdout: one writer lock (or one writer thread) is needed. Interleaved protocol lines from two engines will break the
  line-based protocol unless each line is written whole under a mutex.
- stderr is shared; the prefixes ("ds4 ...", "strata ...") identify the engine today, so keep them.

## 4. The five most dangerous items
1. include/strata/core/decode_timeline.hpp:51 `g_state` (used by expert_source.cpp:835 and src/dsv41/ds4_timeline.hpp:8-19): one ring for both engines.
2. src/core/expert_source.cpp:5975-7583 (about 71 file-scope learned-state variables): Qwen's learner singleton; any second
   Qwen-like tier in the process shares histograms, thresholds and paths (e.g. g_live_path :6083, g_layout_path :6906, g_lr :6109).
3. src/kernels/cpu/expert_layout.cpp:21, :452, :673 `g_layout` and src/kernels/cpu/hadamard.cpp:7 `g_spec`: the second native pack load overwrites the first.
4. src/dsv41/ds4_model.cu:9660 `static double cached` (store_gb; live in the CUDA build): the second DS model inherits the first's RAM-tier decision.
   Also :11124-11137 `static LaPool* pool / Impl* self` (Metal-only, not compiled on CUDA): the second Impl's la_guess is never assigned.
5. Stdin and stdout: src/dsv41/ds4_main.cpp:122-175 and src/program/generate.cpp:14083-14100 both own stdin; the stdout protocol is
   written with no per-engine lock (section 3c).
Also high: src/core/native_dense.cpp:297-299 per-device HC scratch (G10), src/core/layer.cpp:589, :680 pool lists and reserved total (G9),
src/core/cvec (G7), src/dsv41/ds4_main.cpp:229-238 serve state (G18).

## 5. Smallest plan to make them per-model
1. Add an engine id (or a `Context&`) at construction in both mains. Pass it down; no global lookup.
2. Move, in this order (each a mechanical change, one test each):
   a. expert_layout `g_layout` and hadamard `g_spec` into an `ExpertLayout` returned by `expert_layout_load` (G3, G4).
   b. The learned-state group in expert_source.cpp into `struct ExpertLearn`, owned by FileExpertSource (G1, plus the path globals).
   c. decode_timeline `State` into an object per engine; `dt::layer(State&, ...)` (G5).
   d. native_dense HC scratch keyed by (engine, device) or inside NativeDense (G10); layer range into the instance (G8).
   e. layer.cpp pool lists and `g_kv_host_reserved` into a per-session struct (G9).
   f. cvec, native_head `g_embed`, peer/vmm flags into the Qwen engine (G6-G8).
   g. ds4_model.cu: `store_gb` cache, `la_last`, `residency_write` statics, and the diag statics into Impl members (G17).
   h. ds4_main.cpp serve state (g_round_*, pm_prev and the other statics) into a per-engine struct (G18).
3. Stdio: one stdin dispatcher with a model prefix; one stdout writer behind a mutex, each protocol line written whole.
4. Diagnostics (MtpProf, verify report/trace, ActDump, draft trace): key the output file or report by engine id.
5. Keep PROCESS-WIDE-OK items as they are (env-once caches, CPU topology, once-tables, signal dispositions, RAM budget).

## 6. Unsure
- gemm.cu:191-194 `RocBlasState` owner (per-object or singleton) and whether its handle can be shared across engines.
- moe_fused.cu:599 `g_mu` scope.
- pinned.cu:529 `std::map done` (per pinned pool or process-wide).
- The exact gate of DeepSeek's lookahead: read as `#if defined(STRATA_METAL)` around :11122-11158 (not compiled on CUDA), checked by reading only.
- Whether DeepSeek calls native_dense's `set_layer_range` or `set_native_embed` (not traced).
- The env-once count (~574) is by grep; the list is representative, not complete.
- Not built, not run. Line numbers are from the living-ds tree at f4d8db9c4 as read.
