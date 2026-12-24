# Engine writers during a `quant_quality.py run` / `prompt` test (read-only inventory)

Scope: `src/` of Strata-geo-map (HEAD e7de63f2f), `tools/quant_quality.py`, and the resolved configs
`/root/.claude/jobs/743230e4/tmp/qwen4_cfg.json` and `qfn_cfg.json` (already generated; the generator
scripts were read, not run). Nothing was built, run, or written except this file.

Method: grep for `fopen`, `ofstream`, `rename`, `O_CREAT`, `write_file_atomic` and the learned-file
names; each writer was traced to its caller and to the path it builds (generate.cpp `standin_tune_path`
etc. all take the parent folder of `--expert-profile` or `--expert-profile-save`, or of `--pack`).

## Key facts

- `run` and `prompt` start the engine with `--serve`, so every serve-only learner is live unless a
  config env turns it off. `quant_quality.py` fixes `--prompt-cache 0`, `--expert-cache 1`,
  `--adapt-every 100000`, `--kv fp16`, `--prefill 512` (run) or `auto` (prompt) and drops
  `--serve`/`--vision`/`--conversation-cache-*`/`--kv-resident` etc. It does NOT drop
  `--expert-profile`, `--expert-profile-save`, `--pack`, `--mtp`, `--spec`, or any `env` key of the config.
- Path roots: (a) `--pack` folder (`online-tune.txt`, `prefill-chunk.txt`); (b) the folder of
  `--expert-profile` (learned folder: every learner file, `profile-learned.bin`, `.scores`,
  `.layer-weights`, `vram-reserve.json`, `ram-reserve.json`, `lm-map.json`, `standin-*`, `subfit-*`,
  `mask-learn-*`, `predictor-*`, `loop-own-*`); (c) absolute env/flag paths (`STRATA_ROUTER_TRACE`,
  `--expert-profile-save`, `STRATA_LOGPOS`, ...). No writer uses the cwd (`/home/Projects/Strata-q4`).
- `STRATA_LEARN_PROFILE=0` only disables the AUTO choice of `profile-learned.bin`
  (generate.cpp:3999, 4567, 4582). It does not stop an explicit `--expert-profile-save`, the predictor
  (`predictor-<fp>.bin`, on by default via `STRATA_LA_LEARN` mode auto), `.layer-weights`, `vram-reserve.json`,
  or the stand-in/subfit/mask learners.
- `RT_PROFILE_DIR` in the generators moves only the profile folder files (profile-empty/learned; the
  learner files follow the profile folder). It does NOT move `<pack>/online-tune.txt` or
  `<pack>/prefill-chunk.txt`. `Q4_PACK` moves the qwen4 pack; `make_qfn_cfg.py` has no such knob (its pack is hard-coded).
- `STRATA_ROUTER_TRACE` is an env path opened with `fopen(p, "wb")` (expert_source.cpp:7148), i.e.
  truncated at start. `qfn_cfg.json` contains `STRATA_ROUTER_TRACE=/mnt/nvme/strata-data/qdh/gate/record/qfn_replay.rtr2`
  with `STRATA_ROUTER_TRACE_PREFILL=1`. That file is 28.8 GB and was modified 2026-12-15 00:03.
  Running `qfn_cfg.json` as is would truncate the live QDH recording. The current generator no longer
  sets it (it came from `q4_extra_env.json`, which is `{}` now), but the existing JSON still has it.

## Writer table

Default = written with the config as it stands (serve mode, no extra env). "Off" = the switch that stops it.
"Atomic" = temp file + rename in the same folder (`in place` = truncated/appended at the final name).

| # | Writer (file:line) | File (pattern) | Path comes from | Default | Off switch | Atomic |
|---|---|---|---|---|---|---|
| 1 | expert_cache.cpp:291 write_expert_profile; generate.cpp:13831 (periodic 10 min generate.cpp:15344-15346; exit/QUIT 20673) | `--expert-profile-save` file (profile-learned.bin) | explicit flag (config sets it); auto = `<profile dir>/profile-learned.bin` only if the flag is empty | yes (needs adaptive tier: heat non-empty) | omit the flag or point it at a copy | atomic (tmp+rename, expert_cache.cpp:313,324) |
| 2 | expert_cache.cpp:335 `.key` sidecar | `<save>.key` | `<save>` + `.key` | with #1 | same as #1 | in place (fopen "wb") |
| 3 | generate.cpp:13823 write_profile_scores (expert_cache.cpp:246) | `<save>.scores` | `<save>` + `.scores` | only if STRATA_PROFILE_HALFLIFE>0 (both configs set it) | no HALFLIFE, or no save | atomic (expert_cache.cpp:252-262) |
| 4 | generate.cpp:8578-8579 stale rename | `<profile>` -> `<profile>.stale-<hex>` (+.key) | auto-learned profile only (g_learned_profile_taken) | not in explicit-path configs | n/a (only auto mode) | rename |
| 5 | generate.cpp:12910 -> layout_weights_save_counts (expert_source.cpp:7075, write_file_atomic 7066/7090) | `<expert_profile>.layer-weights` (note: name = shipped profile name + suffix) | generate.cpp:5939 | yes (STRATA_LAYOUT_BY_MISS default on; saved when the cross-layer balance settles) | STRATA_LAYOUT_BY_MISS=0 | atomic |
| 6 | generate.cpp:2133-2148 vram_reserve_write; callers 2202, 3196 (loop cap), 13925-14007, 15413, 15534-15543 | `vram-reserve.json` | `vram_reserve_path()` = dir of `--expert-profile` (generate.cpp:1741) | yes in serve (vram_run_persist 2187, called 15521 unless `--vram-reserve-mib`) | `--vram-reserve-mib N`; loop cap only with `--loop-auto` | atomic (tmp+rename) |
| 7 | generate.cpp:1751, 15124, 15413 (same writer) | `ram-reserve.json` | dir of `--expert-profile` | yes in serve (call conditions not traced in full) | none in config; no flag found | atomic |
| 8 | prefill.cpp:652-671 lm_map_write (via 703) | `lm-map.json` | generate.cpp:1759 `lm_map_path` = profile dir | when the per-prompt map auto-choice has data (not traced) | prefill map auto off | atomic |
| 9 | verify.cpp:4343-4349 la_learn_request_end -> native_router.cu:4197 la_save_inst (tmp 4203, rename 4239) | `predictor-<fp>.bin` (LAL1) | generate.cpp:15181 = dir of `standin_tune_path` (profile dir) + `predictor-<fp>.bin` | YES: STRATA_LA_LEARN unset = auto (on); written at each request end (generate.cpp:20526, 20665) | `STRATA_LA_LEARN=0` (STRATA_LEARN_PROFILE does not stop it) | atomic |
| 10 | same, MTP drafter: generate.cpp:15214, 20520, 20660 la_mtp_save (native_router.cu:4605) | `predictor-<fp>-mtp.bin` | predictor path minus `.bin` + `-mtp.bin` | yes with `--mtp` and the LA learner | `STRATA_LA_LEARN=0` or no `--mtp` | atomic |
| 11 | verify.cpp:3050-3066 standin_learn_save (called generate.cpp:20540) | `standin-learn-<fp>.bin` | generate.cpp:15252 (profile dir) | yes when STRATA_STANDIN_LEARN=1 (both configs set it) | STRATA_STANDIN_LEARN=0 and no STRATA_SUBFIT_* learn | atomic |
| 12 | subfit_learn.cpp:629-681 Learner::save (called 20547) | `subfit-learn-<fp>.bin` | generate.cpp:15255 | yes when STRATA_SUBFIT_APPLY != off (both configs: flip) or STRATA_SUBFIT_LEARN set | `STRATA_SUBFIT_APPLY=off` and `STRATA_SUBFIT_LEARN=0` | atomic |
| 13 | subfit_samples.cpp:71/74 SampleWriter::open ("ab"/"wb"), verify.cpp:2841 | `subfit-samples-<fp>.bin` | generate.cpp:15134 (profile dir) | only with STRATA_SUBFIT_LOG=1 (not in configs) | default off | in place (append) |
| 14 | verify.cpp:11350-11376 mlr_save (calls 11532, 11734, 11803; generate.cpp:20536) | `mask-learn-<fp>.bin` | generate.cpp:15232 (profile dir) | when mask_env()=="learn" (qwen4 config: STRATA_MASK=learn; qfn config: STRATA_MASK=0 -> off) | STRATA_MASK=0 | atomic |
| 15 | loop_adapter.cu:1695-1737 loop_own_save (generate.cpp:20531, 20670) | `loop-own-<fp>.bin` | generate.cpp:15203 (profile dir) | needs --loop-adapter own AND STRATA_OWN_SAVE != 0 | STRATA_OWN_SAVE=0 (both configs set it) | atomic |
| 16 | verify.cpp:8380 route_gate_write, 8412 route_tune_write (calls 9196, 9380, 9407, 9750, 9803) | `standin-tune-<fp>.txt`, `.gate`, `.tmp` | generate.cpp:15146-15157 (profile dir; copies legacy standin-tune.txt once) | only with a tune open (STRATA_FRAGILE_RECHECK=1 or budget auto); both configs set FRAGILE_RECHECK=0 -> expected off; the 4 call sites were not each gated | STRATA_FRAGILE_RECHECK=0 | atomic |
| 17 | generate.cpp:12321 path, 12362 tuner_save (std::ofstream trunc) | `<pack>/online-tune.txt` (PACK folder) | `o.pack` | YES: serve, not all-resident, batch 0, no peer, 1 stage; STRATA_ONLINE_TUNE unset = on | `STRATA_ONLINE_TUNE=0` | in place (trunc) |
| 18 | generate.cpp:1905 path, 1940-1959 chunk_learn_store | `<pack>/prefill-chunk.txt` (PACK folder) | `o.pack` | only with --prefill auto AND (STRATA_PREFILL_CHUNK_LEARN=1 or a latent pack). `run` sets --prefill 512 -> off; `prompt` keeps auto -> on only with the env/latent | `STRATA_PREFILL_CHUNK_LEARN=0` | atomic |
| 19 | expert_source.cpp:6701-6706 layer_live_save; 6424 shadow_path; 6618 slot_path; 6430 shadow_save_locked; 6636 slot_save_locked; atexit 6780 | `layer-live.bin`, `layer-shadow.bin`, `slot-share.bin` (all in the dir of `g_live_path`) | generate.cpp:12184: `<dir of STRATA_LAYER_SENS or <profile dir>/layer-sens.txt>/layer-live.bin` | only if STRATA_LAYER_LIVE=1 (layer_live_persist is called from live_start only). shadow/slot need g_live_path too | unset or `STRATA_LAYER_LIVE=0` (both configs unset: OFF) | atomic |
| 20 | expert_source.cpp:7209-7268 layer capture | capture segments in `capture dir` (`*.tmp` cleaned at 7239) | STRATA_LAYER_CAPTURE=1 + dir | opt-in | default | atomic |
| 21 | conversation_file.cpp:351 (openat O_EXCL), generate.cpp:178 conv_sidecar_write, 15736 `<path>.conv`, 15570 SAVE/LOAD stdin command | session files (`SAVE <path>` from the serve driver) | the path sent by the driver (serve: `prompt_cache_path`) | only when a SAVE command arrives; quant_quality sends only GEN and QUIT; `--prompt-cache 0` fixed | do not send SAVE | session: new file, O_EXCL; sidecar: atomic |
| 22 | pinned.cu:158 shared arena (O_RDWR\|O_CREAT); expert_source.cpp:9022-9031 arena tmp | `--shared-expert-arena` file; arena file (STRATA_ARENA_MMAP=1, AMD) | flag / env | opt-in | not in configs | in place (pinned) / atomic |
| 23 | expert_source.cpp:7145-7148 router_trace_on | `STRATA_ROUTER_TRACE` file (+ prefill variant 7140) | ABSOLUTE env path | OFF unless the env is set; qfn_cfg.json SETS IT | remove the key from the copy, or `--env STRATA_ROUTER_TRACE=` (empty = off, router_trace_on checks *p==0) | in place (fopen "wb" = truncate) |
| 24 | generate.cpp:12704-12730 STRATA_RESIDENCY_FILE | `$STRATA_RESIDENCY_FILE` | env | off (env unset) | unset | atomic |
| 25 | verify.cpp:742-751 draft_trace (STRATA_DRAFT_TRACE); 11044-11081 | `$STRATA_DRAFT_TRACE` | env | off | unset | in place |
| 26 | mtp.cpp:235-278 g_tally (STRATA_MTP_TALLY); mtp.cpp:262-275 `.seq` | `$STRATA_MTP_TALLY` and `<it>.seq` | env | off | unset | atomic (.seq) |
| 27 | expert_source.cpp:891-978 timeline_tick | `$STRATA_TIMELINE_FILE` | env | off | unset | atomic |
| 28 | verify.cpp:9857 STRATA_DBG_SUMS_FILE (append) | `$STRATA_DBG_SUMS_FILE` | env | off | unset | in place |
| 29 | generate.cpp:18575-19094 STRATA_PIPELINE_TRACE (append) | `$STRATA_PIPELINE_TRACE` | env | off | unset | in place |
| 30 | generate.cpp:16872-16876, verify.cpp:8346 STRATA_LOGPOS / _EXTRA / _TOPK | `$STRATA_LOGPOS` = RUN.tsv (set by the tool) | env set by quant_quality | intended (test output) | n/a | in place |
| 31 | generate.cpp:19533, 21679 STRATA_DUMP_FIRST_LOGITS | `first.<i>` files in the out folder (`prompt`) | env set by the tool | intended | n/a | in place |
| 32 | CLI dumps: --dump-logits/-layers/-residual/-mixed/-halves/-routing/-final-r, --window-hashes (generate.cpp:3399-3570, 5307, 8786, 8936, 8960, 20696, 21508, 21910, 21930) | explicit paths | flags | not in configs | do not pass | in place |
| 33 | expert_source.cpp:7148 etc. logs | engine stderr -> `RUN.tsv.stderr.txt` (quant_quality.py) | tool | always (test output) | n/a | - |
| 34 | quant_quality.py itself: RUN.tsv, RUN.tsv.seg.json | the `--out` folder | tool | always | n/a | in place |

Not writers: latent D/U and labels (latent_tab.cpp reads only), `index.txt`, `native_experts.txt`,
`experts.bin`, `dense.bin`, `experts.bin.src.json`, GGUF, `--mtp` folder (mtp.cpp reads), `layer-sens.txt`
(read), `--expert-profile` file itself (read; the `.key` is written beside the save path, not beside this one).
The only `O_RDWR` open in src/ is pinned.cu:158 (shared arena, opt-in). `strata-vision` is a separate binary
not in this repo; `quant_quality.py` drops `--vision` and never reads the config `vision` key, so it is not started.

## Resolved paths, Qwen4 config (`qwen4_cfg.json`; Q4_VARIANT default = `q4_variant_mtp.json`, cmp-identical)

- pack (`--pack`, read + writes #17, #18): `/mnt/nvme/qwen4-pack/ud-q4_k_xl`
  - `/mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt` (exists, live; #17 default on)
  - `prefill-chunk.txt`: not written by `run` (prefill 512); not present today
- profile (`--expert-profile`, read): `/mnt/nvme/qwen4-pack/learned/profile-empty.bin`
- profile save (`--expert-profile-save`, writes #1, #2, #3 with HALFLIFE): `/mnt/nvme/qwen4-pack/learned/profile-learned.bin`, `.key`, `.scores`
- folder `/mnt/nvme/qwen4-pack/learned/` (writes #5, #6, #7, #8, #9, #10, #11, #12, #14, #15 (off), #16 (expected off)):
  `profile-empty.bin.layer-weights`, `vram-reserve.json`, `ram-reserve.json`, `lm-map.json`,
  `predictor-e4a5b7c1fddfcbf0.bin` and `predictor-e4a5b7c1fddfcbf0-mtp.bin` (fp = the hex the live folder uses; a new identity gives a new name),
  `standin-learn-<fp>.bin`, `subfit-learn-<fp>.bin` (67 MB), `mask-learn-<fp>.bin` (STRATA_MASK=learn),
  `standin-tune-<fp>.txt` (+ `.gate`) (expected not rewritten: FRAGILE_RECHECK=0)
- `layer-live.bin`, `layer-shadow.bin`, `slot-share.bin` in the same folder: NOT written (no STRATA_LAYER_LIVE in config).
- `loop-own-<fp>.bin`: NOT written (STRATA_OWN_SAVE=0).
- `cwd` `/home/Projects/Strata-q4`: no writes. `prompt_cache_path` `/mnt/nvme/qwen4-pack/prompt-cache`: used only by the server driver, never by `run`/`prompt`.

## Resolved paths, QFN config (`qfn_cfg.json`, 48-layer Qwen3.8)

- pack (`--pack`): `/mnt/nvme/strata-data/packs/q4kxl` (not redirectable by make_qfn_cfg.py)
  - `/mnt/nvme/strata-data/packs/q4kxl/online-tune.txt` (exists, live; #17 default on)
  - `/mnt/nvme/strata-data/packs/q4kxl/prefill-chunk.txt` (exists, live; #18 only with `prompt` + STRATA_PREFILL_CHUNK_LEARN=1 or a latent pack; neither is set in this config and the pack has no latent marker in native_experts.txt)
- profile (`--expert-profile`, read): `/mnt/nvme/strata-data/test-profile/expert-profile.bin`
- no `--expert-profile-save` and `STRATA_LEARN_PROFILE=0`: no profile-learned / .key / .scores written (verified: auto branch off, no save flag)
- folder `/mnt/nvme/strata-data/test-profile/` (writes #5, #6, #7, #9, #10, #11, #12 (STRATA_SUBFIT_APPLY=flip), #16 (expected off)):
  `expert-profile.bin.layer-weights`, `vram-reserve.json`, `ram-reserve.json`,
  `predictor-7954aafc35b0d4e4.bin` (LA on by default: STRATA_LA_LEARN not set), `standin-learn-<fp>.bin` / `subfit-learn-<fp>.bin` if the stand-in learner is active (STRATA_STANDIN_LEARN=1; none in the folder today)
- `layer-live.bin` in this folder: today's file is from a live run; the test config does not set STRATA_LAYER_LIVE, so none is written by the test.
- mask: STRATA_MASK=0 (mask-learn off).
- STRATA_ROUTER_TRACE=`/mnt/nvme/strata-data/qdh/gate/record/qfn_replay.rtr2` (#23): WRITES AND TRUNCATES the 28.8 GB QDH recording. Must be removed or overridden.

## Recipe for a test run that leaves the live folders byte-identical

1. Do not run the generator scripts (they rewrite the shared `qwen4_cfg.json` / `qfn_cfg.json`). Copy the
   resolved JSON to a scratch folder and edit the copy by hand, as below. Do not touch 8095 (the user's server).
2. Scratch on NVMe, e.g. `/mnt/nvme/strata-test-<tag>/`:
   - `pack/`: REAL copies of the small files that writers touch or that are small: `online-tune.txt`
     (and `prefill-chunk.txt` if present), `index.txt`, `native_experts.txt`, `compat-bf16.json`,
     `conversions.json`, `ple_table.json`, `experts.bin.src.json`, `tokenizer/`.
     SYMLINKS are safe for `dense.bin` and `experts.bin` (21 GB): no writer opens them for write
     (only `O_RDWR` is pinned.cu:158, a different path). Symlink `dense.bin -> <orig>`, `experts.bin -> <orig>`.
     `online-tune.txt` must be a real copy: #17 truncates it in place, which would write through a symlink.
   - `learned/`: a full COPY of `/mnt/nvme/qwen4-pack/learned` (about 70 MB, or of `/mnt/nvme/strata-data/test-profile` for QFN).
     Everything #1-#16 writes lives here, and the profile (`profile-empty.bin`) is in it.
   - `--native` GGUF, `--mtp` folder, `tokenizer`: read-only; referencing the original paths is fine (no writer opens them).
3. Config copy (`<scratch>/cfg-*.json`): from `qwen4_cfg.json` / `qfn_cfg.json`, set
   - `--pack` value -> `<scratch>/pack`
   - `--expert-profile` and `--expert-profile-save` values -> `<scratch>/learned/...` (QFN: only `--expert-profile`)
   - `env`: delete `STRATA_ROUTER_TRACE` and `STRATA_ROUTER_TRACE_PREFILL*` (QFN); keep everything else
     so the learners behave as in production (the A/B stays fair).
   - `cwd`, `exe`: as in the resolved JSON (read-only use).
4. Run: `python tools/quant_quality.py run --config <scratch>/cfg-qwen4.json --out <scratch>/out/RUN.tsv`
   (or `prompt --out <scratch>/out/prompt`). Adding `--env STRATA_ROUTER_TRACE=` and `--env STRATA_LAYER_LIVE=0`
   is a cheap extra guard (both are off in the copy anyway).
5. Optional switches (only if you want the learners off for a run, which changes the result): `STRATA_ONLINE_TUNE=0`
   (#17), `STRATA_LA_LEARN=0` (#9, #10), `STRATA_STANDIN_LEARN=0` plus `STRATA_SUBFIT_APPLY=off` (#11, #12),
   `STRATA_MASK=0` (#14), `STRATA_LAYOUT_BY_MISS=0` (#5), omit `--expert-profile-save` (#1-#3). `STRATA_LEARN_PROFILE=0` alone is not enough.
6. Check: before the run, record `sha256sum` of the live small files and `find` mtimes on `/mnt/nvme/qwen4-pack/learned`,
   `/mnt/nvme/qwen4-pack/ud-q4_k_xl`, `/mnt/nvme/strata-data/test-profile`, `/mnt/nvme/strata-data/packs/q4kxl`,
   `/mnt/nvme/strata-data/qdh/gate/record`; after the run, compare (`find ... -newer <stamp>` must print nothing).

## Caveats

- Gates for #6-#8, #11, #16 were traced by their callers, not every branch; the table says so. The test
  must still be checked with the manifest above (step 6) rather than trusted on this text alone.
- The fingerprint hex (`e4a5b7c1fddfcbf0`, `7954aafc35b0d4e4`) is taken from existing files; a copy of the same model is
  expected to produce the same hex, but this was not confirmed by running.
- The latent flag of the packs was inferred from the file listing (no latent files, `native_experts.txt` has no latent marker), not from the code path `expert_layout().latent`.
