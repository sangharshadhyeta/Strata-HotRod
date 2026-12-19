# 04 - server: living vs DS, and one server hosting two models

Scope: read-only. Nothing under /home/Projects was edited, built or run.
- LIVING = /home/Projects/hotrod/Strata-living-ds, branch living-ds, HEAD de71c4acc. serve/server.py = 8952 lines.
- DS = /home/Projects/hotrod/Strata-ds, branch ds-v41, tip f2bad3849. serve/server.py = 10703 lines.
- Merge-base 477ac13cb. LIVING has 1364 commits that ds-v41 lacks; ds-v41 has 2595 that LIVING lacks.
- Line numbers below are from the files as they are on disk (the grep/sed reads of this session).
- Saved extracts: living_engine.py, ds_engine.py, living_service.py, ds_service.py in this folder.

## 0. Findings that change the plan

F1. LIVING's engine source has no DeepSeek code. `git ls-tree -r HEAD | grep dsv41` on living-ds gives 0 files;
    ds-v41 has 185 (src/dsv41/ds4_main.cpp etc.). LIVING's src/ has no dsv41 directory at all.
    So the living server cannot start a DeepSeek engine binary today. Any DS chat needs the ds-v41 engine
    (build-dsv41/strata-dsv41, as strata-ds41.json:exe names it). A build is needed, and per the memory
    "No unasked builds" it needs the user's go first. (Build not run here.)

F2. The donor relay verbs are on ds-v41 only: commit 572ae54b5 (APPEND / SAVEKEPT / ADOPT engine commands and
    the /v1/strata/* routes), aa6658baf (APPENDS). `git merge-base --is-ancestor 572ae54b5 HEAD` on living = not
    an ancestor. Living's engine class has no append_ids, kept_command, or APPEND/SAVEKEPT/ADOPT writes.

F3. `frontend.use_family()` (DS serve/frontend.py:146-149) sets MODULE-LEVEL state (EFFORT words, _NUMERIC_EFFORT).
    Two families in one process cannot both be right with a global. The DS Service.set_family (DS server.py:4919-4935)
    also sets svc.engine.stop_ids and svc.parser_cls, which are per-model. This is the hardest part of one-process-two-models.

F4. The relay client for /v1/strata/append, save_kept, adopt, encode is NOT in either repo (grep of both trees, no caller).
    DS server.py:5371 and 5385 only describe it as "a donor model kept current on another model's text (the relay)".
    HYPOTHESIS: the relay is an external script or a host-side component not in these repos.

F5. "donor_ctx" does not exist in any of the three trees (grep, build dirs excluded). Unsure what it means. Closest
    existing thing: the Service's donor block in /metrics (LIVING server.py:4829-4834) and engine max_context
    (LIVING server.py:925, reported_ctx at ~4113). Proposed as a field of the donor block (section 3).

## 1. How each server's engine class talks to its engine

### 1a. LIVING (StrataEngine, server.py:853-2615)
- Constructor: server.py:921 `__init__(exe, args, cwd, log, env, lazy, cpus, _attempt)`. Spawn tuple kept for restart
  at :922. `--max-context` parsed at :925. Lazy start returns at ~:949 with no process.
- Process: `popen("the Strata engine", [exe, "--serve", *args], stdin=PIPE, stdout=PIPE, stderr=log, text=True, bufsize=1)`
  at :975; `contain(self.proc)` (winjob) at :978.
- READY: `_ready_pump` thread (:983) feeds a queue; READY wait uses module ENGINE_READY_S (module :353, env
  STRATA_ENGINE_READY_S, default 900 s). Lines INFO key=value (:145-146) fill self.info.
- Pump: thread created at :1114, body `_pump` at :1117. Routes BT/BDONE lines to batch slot queues, FATAL_PREFIXES
  end the engine, everything else to `self.lines`. Dead-engine note `death_note` :1149; `alive` :1180; `unload` :1192;
  `restart(tries=3)` :1215.
- Write path: `_write_line` :1396 (under self.wlock, one whole line), `_send` :1403 (EngineDied on broken pipe), `_control` :1410
  (reads PP/RESUME/DONE/STOP/YIELDED etc.).
- Verbs written: GEN/GENI (:1365), BGEN/BGENI with co-prefill `warm=` (:1104 and `_collect_warm` :854, `_release_warm` :894),
  BSTOP (:1173-1192), BYIELD (:1120), STOP (:1232, :1453), VRAM (:1279), SAVE/RESTORE (:1594). `pin=N` added at :1379.
- Slots: `pick_slot` :2137, `slots_view` :2182, `generate` (single-slot) :2196, `generate_batched` :1769.
- Close: `close()` :2529: "STOP\nQUIT\n", then wait 20 s, terminate, kill (constant waits).
- Protocol lines it reads: READY, INFO, PP, RESUME, DONE, BT/BDONE, BADM, YIELDED, VRAM, RB (STRATA_ROLLBACK env), ERR, SAVED, RESTORED.
- Service side (server.py:3887+): `self.fifo` = threading.Lock at :3905; `self.engine` (single). load :4347 (`with self.fifo` :4359),
  ensure_loaded :4222 (before_load hook), unload :4410, reload_engine :4457 (swaps engine.spawn). Request FIFO :5552.
  Image-encode turn on the same fifo at ~:5116.

### 1b. DS (StrataEngine, server.py:1118-3037)
- Constructor: server.py:1189 (same signature). Adds terminal_stages / terminal_batch_sample / terminal_stage_sample (:1192-1196),
  engine_nice (:1245), end_leftover_engines (:1251), popen at :1254 with role engine (popen wrapper :95).
- READY: `_ready_pump` at :1266 and `ReadyDeadline(ready_window, self._ready_signs)` at :1268; `_ready_signs` :1509;
  `engine_ready_s` from config (apply_ready_timeout server.py:3569-3578; ENGINE_READY_S module :397).
- Pump: thread :1405, `_pump` :1408. Same BT/BDONE and FATAL logic as LIVING, plus BSTAT and PSTAT lines parsed into
  terminal_batch_sample / terminal_stage_sample (about :1425-1440) and not put in the token stream.
- Write path: `_write_line` :1772, `_send` :1779, `_control(... want_lp=False)` :1786, `_raise_if_fatal_gpu` :2775.
- Verbs written: GEN/GENI (:2601 region, `GEN 0 prefill=1` at :2601 for split serving), BGEN/BGENI (:2193 region; no warm= key),
  BSTOP, BYIELD, STOP, VRAM (:1648), SAVE/RESTORE (:1720 region), APPEND/APPENDS (`append_ids` :1598, writes at ~:1603),
  SAVEKEPT/ADOPT (`kept_command` :1618, write at ~:1626).
- Slots: `pick_slot` :2514, `slots_view` :2559, `generate(..., prefill_only=False)` :2574.
- Close: `close()` :2920, STOP+QUIT then ENGINE_QUIT_WAIT_S / ENGINE_TERM_WAIT_S / ENGINE_KILL_WAIT_S.
- Service side (server.py:4795+): `self.fifo` :4813; `_inference_fifo(deadline, cancel)` :4989 (timed acquire, queue
  limits); load :5439; ensure_loaded :5278; unload :5502; reload_engine :5527. Request turn :6518.

### 1c. Shared (both)
- Health: GET /health at LIVING :6900, DS :8348 (identical body: status, max_context, model, images, loaded, service).
- Slots: GET /slots LIVING :6953, DS :8401 (identical logic: one entry per batch slot via slots_view, else one slot).
  POST /slots/<id>?action=save|restore: LIVING :7167, DS :8598 (slot_action).
- Protocol lines both read: READY, INFO, PP, RESUME, DONE, BT, BDONE, BADM, YIELDED, VRAM, ERR, SAVED/RESTORED.
- Config keys both read for the engine: exe, args, cwd, log, tokenizer, model_name, arch, env, vision, parallel,
  layer_split, vram_elastic, vram_segment_mib, lazy_load, prefill_warm, answer_room, reasoning_close_retry, fit_max_tokens,
  client_dead_s, client_timeout_s, engine_silence_s, host, slot_save_path, images.
- Start/stop: main() builds StrataEngine(exe, engine_args(cfg)+effort_end, cwd, log, env, lazy). LIVING main :8657,
  DS main :10383. Reload: engine_spawn_from_config (LIVING :3097, DS :3669).
- Engine args: engine_args LIVING :3051, DS :3603. child_env LIVING :3565, DS :4390.

## 2. Gaps

### 2a. DS has, LIVING lacks
Routes (DS server.py):
- POST /v1/strata/save_kept and /v1/strata/adopt :8527 (svc.kept, server.py:5383).
- POST /v1/strata/append :8539 (svc.append, server.py:5370; body ids, standin_only).
- POST /v1/strata/encode :8554 (text -> ids, parse_special=False).
- GET /v1/telemetry :8140 (normalize_legacy snapshot, telemetry_read_key).
- GET /tool-media/, /web/locales/, /web/vendor/ (do_GET :8039-8124 region, webfiles.py).
Engine:
- append_ids :1598, kept_command :1618, APPEND/APPENDS/SAVEKEPT/ADOPT verbs (engine side: ds-v41 572ae54b5).
- GEN 0 prefill=1 (split serving) :2601; generate(prefill_only) :2574.
- BSTAT/PSTAT telemetry lines and terminal_*_sample fields (:1425-1440).
- Fatal GPU handling: _raise_if_fatal_gpu :2775, _note_fatal_gpu_exit (Service :5253, call :5346).
- ReadyDeadline and _ready_signs (:1268, :1509; ReadyDeadline class module :406).
- engine_nice (:3925), end_leftover_engines (:132).
Service:
- set_family :4919 (stop_ids, parser_cls, _force_text, frontend.use_family), force_text :4936, family attribute.
- deepseek_shared_start (static) :6113 and the PREFIX_END marker :6128 (auto pin = pin=N checkpoint for shared system prompt; STRATA_DS4_AUTO_PIN).
- DS4 reasoning defaults: DS41_DEFAULT_BUDGET=32768 (:207), DS41_SMALL_CAP_MIN=48 (:208), used at ~:5146 and ~:6369.
- Admission: max_queue (main :10202-10203, :10418; Service.admission_limit :4943), queue_timeout_s, draining, begin_drain, wait_for_drain,
  reserve_inference / release_inference (:4961 region), cancel_owned_requests, note_client_disconnect, client_disconnect_cancels.
- Terminal event log: terminal_events, terminal_event_seq, _terminal_event_locked (:4950 region).
- Logprobs helpers: with_lp, _renormalise, raw, spell, take, warm_refusal, warm_skip (names in ds_service.py).
- DsPictures: serve/ds_pictures.py (202 lines, class :88, from_config :104); Service.prepare uses it at :6023-6030;
  main wires it at :10410-10416 (pictures through the engine's own vision tower, no reader process).
- Templates and tool-call format: serve/dsml.py (256 lines: DsmlOutputParser :166, pick_template :234, to_dsml_force :246);
  main uses dsml.pick_template at :10399-10402.
- frontend.use_family (frontend.py:146-149).
- ConvCacheLog and narrate_start exist in both; DS adds DS-specific start text.
Config keys (DS only, read in server.py or config path): engine_ready_s, kv_grow, max_queue, queue_timeout, pool_cores,
  batch_telemetry, telemetry_read_key, split_serve (serve/split.py, 488 lines), special_ids, user_args, mtp, drafting (via
  strata_control), arch == "deepseek41" gates (kv_grow_args :3786, main :10399, :10410, :10422).
Engine args and env (DS only):
- kv_grow_args :3782 (--kv-grow / --no-kv-grow, DS only), batch_read_args :3750, batch_context_args :3770,
  pool_cores_args :3797, user_args.merge (engine_args :3610), drafting.apply (:3614), draft_layer.is_off/strip (:3625).
- deepseek_slot_env :4124 (STRATA_DS4_SLOT_KEEP=1, STRATA_DS4_SLOT_GB=2, STRATA_DS4_SLOT_DIR = log dir/ds4-slots), called from child_env :4408.
- STRATA_DS4_AUTO_PIN (:6117). Note: LIVING uses STRATA_ROLLBACK (engine class: 2 hits) where DS uses DS4_ROLLBACK (DS server.py:292, 2681).
Imports DS needs, LIVING does not have (server.py:70-89):
- strata_control/ package (LIVING has NO strata_control dir; DS has 65 tracked files): engine_component, tls,
  hipblaslt_tuning, vision_reader, draft_layer, drafting, user_args, gpu_roles.
- serve/ds_pictures, serve/dsml, serve/split, serve/lifeline, serve/owner_guard, serve/launch_identity, serve/ready, serve/webfiles.
Engram: no server code in either repo. It is a file of the DeepSeek pack (strata_control/dsv41_sets.py:4,22,42,56;
  README.md:185-202 shows --engram and --engram-meta flags for a manual run). Not a config key.

### 2b. LIVING has, DS lacks
Routes (LIVING server.py):
- POST /v1/monitor/donor :7079 (donor_active and donor_spans; 400 when no donor_model).
- POST /v1/feedback and /v1/feedback/pairs :7120 (feedback.py, 148 lines).
- POST /v1/memory/notes, candidates, add, edit, delete, tools, search :7136 and nearby (memory.py 494, memory_hook.py,
  facts_file.py, token_history.py).
Engine:
- Co-prefill: `warm=` on BGEN (:1104), _collect_warm :854, _release_warm :894, coprefill info :212.
- STRATA_ROLLBACK env handling (RB lines).
Service:
- donor_model, donor_active, donor_spans, donor_lock (:3954-3958); metrics donor block (:4829-4834).
- memory_* and facts (:3894-3960 region, memory_for/memory_search/memory_notes/memory_tools/memory_scope).
- prompt cache (prompt_cache.py 340 lines; pcache; keys prompt_cache_gib/max_age_h/min_read/path/strict_build).
- Harm-idle loop _harm_idle_loop and harm_pass; start_layer_maint (layer_maint.py), lowrank_maint.py, facts_sync.
- capture.py (375), capture_format.py, capture_read.py.
- Config keys: dir, donor_model, gib, max_age_d, memory_*, parallel_quantum_ms, port, prompt_cache_*.
Web UI: donor plate and donor pins in serve/web/recorder.js:82-103 (eng.donor), :232-272 (pins). Also browser-mcp.js and prose-direction.js.
Stale comment: LIVING end_token_ids docstring (server.py ~3695-3712) says "Service.set_family sets them for DeepSeek", but
  LIVING has no set_family (only DS :4919). Either a port that was cut short or a comment from a different branch.

### 2c. Both have (same behaviour, different code)
- /v1/prefill and /v1/messages/prefill and strata_prefill / X-Strata-Prefill (LIVING :7155-7165, DS :8585-8596).
- strata_assistant_prefix (LIVING 3 hits, DS 3 hits; DS server.py:5993-5999).
- model aliases: set_aliases (LIVING :4087, DS :5105), model_for (LIVING :4105, DS :5123).
- /v1/vram (LIVING :7097, DS :8562), /v1/monitor/timeline (LIVING :7066, DS :8573), /v1/load and /v1/unload, /reload.
- slot_save_path (LIVING 13 hits, DS 17 hits).

## 3. One server, two models: proposed design

### 3a. Structure (one HTTP server, one FIFO, two engine adapters)
- Keep ONE Service, ONE HTTP server, ONE `self.fifo` (LIVING :3905 / DS :4813). Both models use the same GPU, and the code
  already assumes one GPU user at a time (image-encode comment, ~:5113). One FIFO is the safe choice.
- Per-model adapter, a `Model` object: name, aliases, role ("host" | "donor"), engine (a StrataEngine instance, its own child
  process, its own pump and wlock), tok, template, family, stop_ids, parser_cls, vision, sampling_defaults, the cfg section,
  and the spawn config. Service holds `self.host` and `self.donor` (donor may be None).
- Do NOT put two models in one engine process. The engine binaries differ (qwen4 engine vs strata-dsv41, different verbs
  and env). Two child processes, one Service. (The user's premise "one engine process holds both" would need an engine
  change; HYPOTHESIS, not checked.)
- Refactor size: `self.engine` / `svc.engine` is used in ~96 lines of LIVING server.py and ~113 of DS server.py. Those
  reads move to `svc.host.engine` (or `model.engine`).

### 3b. Config shape
Top level = host (today's keys, unchanged). New section "donor" = a full run config for the DeepSeek engine:
```
{"exe": "...", "args": [...], "arch": "qwen4exp", "model_name": "...", "tokenizer": "...",   // host, as today
 "donor": {"exe": "build-dsv41/strata-dsv41", "cwd": "...", "tokenizer": "...packs/ds41/tokenizer",
           "arch": "deepseek41", "model_name": "deepseek-v4.1-flash", "aliases": [...],
           "args": ["--pack", "...ds41", "--max-context", "32768", "--eos", "1", "--vision", "off", "--dspark", "auto"],
           "engine_ready_s": 3600, "env": {...}, "answer_room": false, "reasoning_budget_tokens": 0,
           "slot_save_path": "...", "log": "..."}}
```
The donor section is passed through the same functions that already take a cfg dict: read_config / split_joined_args /
engine_args(cfg) / child_env(cfg) / engine_spawn_from_config(path) (LIVING :3097, :3565, :3051). Those functions take
cfg as an argument, so no global changes are needed for the spawn side. The living `donor_model` key stays as a display
name; when a "donor" section exists, donor.model_name is used.

### 3c. How a request chooses the model
- In _openai / _anthropic / _responses (LIVING ~7565/7823; DS 8978/9264): read req["model"] (already logged at LIVING :4743,
  DS :5695), match against host.name + host.aliases, then donor.name + donor.aliases. Match donor -> donor; else host.
  That matches today's rule (model_for :4105 "other names are still served", which sends them to the one model).
- Optional X-Strata-Model header for clients that cannot change "model".
- Donor is never a fallback: a request with an unknown name goes to the host, as now.
- The chosen Model's engine gets the request, under the same self.fifo. Monitor record already carries "model".

### 3d. /v1/monitor/donor, donor_ctx, and the Monitor's donor display
- /v1/monitor/donor (LIVING :7079): keep the route for the external relay. Better: the donor Model sets donor_active and
  appends/closes a donor_spans entry itself when its request, append, or kept call runs (the adapter knows when it writes).
  The manual POST stays as an override.
- /metrics donor block (LIVING :4829-4834): built from self.donor, unchanged keys {model, active, donor_spans, now}.
  Proposed new key: "max_context" (donor.engine.max_context) as the donor_ctx answer (hypothesis; the name donor_ctx is not in the repos).
- Monitor page: serve/web/recorder.js:82-103 and :232-272 already read eng.donor. No UI change needed for pins or plate.
- Caveat: svc.metrics() reads self.engine (single). With two engines it must read host for the existing blocks and add
  the donor blocks separately (HYPOTHESIS: metrics code at LIVING ~4700-4840 reads self.engine in several places; not counted).
- Relay routes (/v1/strata/append, save_kept, adopt): target self.donor. /v1/strata/encode: model field, default host.
  All return 400 when no donor is configured (today's pattern in LIVING :7081).

### 3e. Module-global state that breaks two families
- frontend.use_family (DS frontend.py:146-149): EFFORT and _NUMERIC_EFFORT are module globals. The parser and effort words
  must become per-Model objects (pass family into OutputParser / effort lookup) before both families can be served.
- module CLIENT_DEAD_S / CLIENT_TIMEOUT_S set via globals() in main (LIVING :8641 style) — per-server, fine for both.
- ENV_TO_USER (frontend, module state) — check per family.

## 4. Minimum change list to get DeepSeek chat served by the living server (in order)

0. Gate (user). Build the DS engine from ds-v41 (build-dsv41/strata-dsv41). Living has no src/dsv41 (F1). No build without the user's OK.
1. Engine side, chat only: no APPEND/SAVEKEPT needed for chat. Confirm the ds-v41 engine's READY/INFO format and the
   GEN/GENI/BGEN lines match the living StrataEngine parser (living _control :1410, _pump :1117). Unknown lines BSTAT/PSTAT
   (DS engine emits them) must be ignored by the living consumer. Not checked (see section 5).
2. Port the arch gate and the DS templates/parser only: serve/dsml.py (pick_template, DsmlOutputParser, to_dsml_force) and
   the family hook (frontend.use_family, frontend.py:146) made per-model (section 3e). Without this, DS tool calls are wrong.
3. Service: set_family equivalent (DS :4919-4935: stop_ids = {eos}, parser_cls, force_text), and the deepseek_shared_start
   auto pin (DS :6113; needs pin=N, which LIVING already has at :1379).
4. engine_args / child_env: kv_grow_args (DS :3782), batch_read/context/pool_cores args (DS :3750-3797), deepseek_slot_env
   (DS :4124, called :4408). Each guarded by arch == "deepseek41" as DS does.
5. Startup: ENGINE_READY_S (LIVING :353, default 900 s) is too short for DS (config engine_ready_s 3600). Add the per-model
   engine_ready_s (DS apply_ready_timeout :3569 and ReadyDeadline :406). Otherwise the start is killed at 900 s.
6. main(): the arch == "deepseek41" branch (DS :10399-10422): template pick, set_family, and DsPictures only if pictures are wanted.
   For the DS config as it is (--vision off), DsPictures is not needed.
7. Module imports: copy NO package wholesale. Port only the functions chat uses. strata_control is needed only for the
   component-engine path (engine_component), drafting/draft_layer (mtp/drafting keys) and user_args. Each is optional for chat.
8. Only then the two-model structure (section 3a-3c): Model objects, request routing, single FIFO. Start with DS as the
   sole model in the living server (host = DS) to test steps 0-7 before adding a second engine.
9. Donor relay routes (DS :8527-8560) and engine verbs (append_ids :1598, kept_command :1618) — only after a DS engine with those verbs exists and the relay client is found (F4).
10. Tests and release: import-check serve/server.py and run serve tests with a fake engine first (LIVING serve has test_server.py,
    test_dsv41.py is DS-only, 765 lines — port it). Use ports other than 8095, 8097, 8099 (memory: 8095 is the user's
    server; do not touch). Keep STRATA_LEARN_PROFILE=0 in A/B legs (memory). Merge only after a build+test (memory: "Merge after test").

## 5. Unsure / not checked
- Whether the living consumer loop (_control :1410) ignores BSTAT/PSTAT and the DS READY line format. Not read in full.
- donor_ctx: not found in any tree. Proposed meaning = donor max_context. Ask the user.
- The relay client for /v1/strata/* is not in these repos (F4). Its location is unknown.
- Whether "one engine process holds both models" is intended. The engine binaries differ; I assumed two child processes.
- Engram: no server code. Not checked whether the DS pack includes the Engram file in the current configs (strata-ds41.json uses --pack only).
- Config key comparison used grep over server.py only; keys read in runconfig.py / engine_switches.py / strata_control were not fully diffed.
- Method diffs for StrataEngine and Service are by def name; bodies that changed under the same name (e.g. generate,
  _control, pump) were compared by line diff (595 changed lines in StrataEngine) and not every hunk was read.
- Metrics code (living ~4700-4840) and the Monitor's use of self.engine were not fully read.
