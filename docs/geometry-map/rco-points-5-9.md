# RCO points 5-9, and the reference, dependency and invalidation checks (read-only)

Tree: /home/Projects/Strata-geo-map at HEAD 88dcb807b (e7de63f2f is an ancestor). Nothing built, run, pushed or downloaded.
The GSQ-RCO GGUFs are not on disk yet (ngram/ is empty), so every statement about the new file's metadata is from the
allocation txt and README only. Issue source: Strata-HotRod issue 16, comments of 13 Dec 17:13 and 17:24 (outside data,
described only).

## 5. Embedded MTP block -- PARTLY (tools could build it from the main file, but today they refuse it)

- Allocation (tensor-allocation/...rco-allocation.txt:895-924): blk.40 attn/ffn/nextn tensors; routed experts
  blk.40.ffn_{gate,up,down}_exps are Q4_K (lines 901, 903, 907); nextn.eh_proj Q4_K; norms F32; indexer BF16.
- Builder: tools/mtp_rt_any.py --layout qwen4 is the tool that produced /mnt/nvme/qwen4-pack/mtp-rt (experts.txt there:
  gu_type 8, d_type 8, top_k 8, Q8_0 blobs). Its input is one GGUF read by name (mtp_rt_any.py:308
  `gguf.GGUFReader(a.gguf)`, single file, so 00001 alone is readable and blk.40 is in 00001). The names match the
  allocation (eh_proj, enorm/hnorm, hc_head_*, hc_attn_*/hc_ffn_* down_inject, attn_*, ffn_*_shexp, ffn_gate_inp).
- Blocker 1: mtp_rt_any.py:259-262 refuses any routed expert that is not Q8_0 ("not Q8_0 (this layout passes Q8_0
  through)"). The new file's Q4_K experts stop it here.
- Blocker 2 (if 1 is relaxed): the blob writer hardcodes Q8_0 geometry: mtp_rt_any.py:265 `gu_row = (h // 32) * 34`
  and :277 writes `gu_type 8`. Q4_K needs 256-element blocks (144 bytes), so the geometry and the type must come from
  the tensor's type.
- Blocker 3 (engine): src/core/mtp.cpp:888-890 refuses the drafter when native_expert_supported(gu, d) is false.
  src/kernels/cuda/iq_kernels.cu:645-648 STRATA_GU_FMTS includes 12 (Q4_K gate/up: OK), but :651-654 STRATA_D_FMTS
  (the down projection) does NOT include 12, and d_qk() (:2576) reads that list. So Q4_K down experts are refused.
  Native fix needs: X(12) in STRATA_D_FMTS (and the is_iq list already has 12, :2559-2566), a validated grouped Q4_K
  down kernel (not tested anywhere), and the mtp_rt_any change above. Today the only route is the Q8_0 conversion
  (the issue's workaround).
- The engine never drafts from the embedded block: the engine reads the MTP only from the --mtp directory
  (src/core/mtp.cpp:189-191 reads rt_dir/experts.txt; generate.cpp:8540 lists the rt files). The trunk skips blk >= n_layers:
  src/core/native_dense.cpp:153, generate.cpp:4801 ("the pack leaves it out"); gguf_reader.hpp:689-704 derives
  n_layers = block_count - nextn_predict_layers.
- tools/iq_pack.py:50-51 docstring "not packed; --keep-nextn is refused as not implemented" and :839-840 the refusal: TRUE.

## 6. "Native packs need --spec >= 2 (no plain reference mode)" -- TRUE for native packs

- src/program/generate.cpp:5059-5064: `if (native_pack) { if (o.native_preset.empty() || o.spec < 2 || o.keep_canonical ||
  (o.prefill_chunk <= 0 && ...)) { "is a native (IQ) pack: it needs --native SHARD1, --spec T (T >= 2) and --prefill
  CHUNK"; return 2; }`. So a native pack has no spec-0/1 path.
- A plain (no-draft) decode exists for the other packs: generate.cpp:910-913 ("0 = plain decode") and :4896-4897 ("plain
  decode (--spec below 2) runs the stock layers"). Not for native packs.
- Scorer: tools/quant_quality.py:9-13 says tokens are read "through the decode windows (--short-read)". Code at :190-205
  deletes --short-read and sets --prefill auto, and keeps --spec from the config (--spec is not in DROP_VALUE, :41-46).
  So the teacher-forced tokens go through verify windows of size --spec, with STRATA_LOGPOS written at
  src/core/verify.cpp:8343-8346 and generate.cpp:16867. The scorer therefore cannot give a plain-decode reference.
- Native fix: a spec-0 path for native packs (or a reference decode that uses the same kernels with T=1). Not present.

## 7. Vision "cannot open the text model" -- TRUE on the location, cause NOT confirmed (cannot run it)

- tools/vision/strata_vision.cpp:113-118: `llama_model_load_from_file(model, vocab_only)`; failure prints exactly
  `ERR cannot open the text model <path>`. The path printed is the first split (the config's "model", set by
  serve/server.py:2623 `--model absolute(cfg["model"])`).
- The helper silences llama's own log: strata_vision.cpp:97 `llama_log_set(quiet_log, nullptr)`, quiet_log at :39. So
  the real reason (loader exception text) is discarded; any failure looks the same.
- The vision binary links the llama.cpp checkout at /home/Projects/Strata/third_party/llama.cpp (its CMakeCache:
  LLAMA_DIR; this tree has only third_party/ggml and project-maya, so the vision build is not reproducible from here).
  In that loader (src/llama-model-loader.cpp:596-660, run before the vocab-only branch) a split file throws when:
  (a) shard 2 cannot be opened (a dangling symlink if the ngram file is not yet in place; 'failed to load GGUF split');
  (b) shard 2 has no split.no key, or split.no != 1 ('missing key split.no' / 'invalid split file idx');
  (c) a tensor name is in two shards ('tensor ... is duplicated', same loop, after :637).
  Vocab side: the qwen4 pre-tokenizer is accepted in that tree (src/llama-vocab.cpp:2266-2269); our tree's setup patch
  (setup.py:2000-2011, patch_llama_cpp) does the same change, so an unknown pre-tokenizer is not the likely cause.
- Why a separate ngram shard 2 could fail: the README says shard 2 is a separate GGUF of the n-gram table linked by
  name. Its split metadata and tensor names are not checkable until downloaded. Our native loader is stricter than
  llama: src/core/native_dense.cpp:325-345 requires split.count, split.no and split.tensors.count in every shard and
  equal to shard 1's values. A shard without split.tensors.count fails there even if llama opens it.
- So: the likely suspects are the sibling link and the split keys of the ngram file. Both are checkable with
  the download in hand (gguf dump of shard 2 keys, and ls -l of the link), no build needed.

## 8. setup.py has no Qwen4 entry -- TRUE
- setup.py:430-461 OWN_PATH_FAMILIES holds only "qwen36" (Qwen3.6-35B-A3B, arch qwen35moe, Unsloth files).
- MODELS (setup.py:243 onward) lists only Qwen3.8-Flash-Next variants; no Qwen4 key anywhere (grep Qwen4 gives only the
  llama patch at :2000-2011).
- The menu's test is engine_families (setup.py:5871-5879), which runs `strata --families` (generate.cpp:3264). A build
  that knows qwen4exp would report it, but nothing offers it.

## 9a. "JSON port setting not honoured" -- TRUE
- serve/server.py:8086 `ap.add_argument("--port", type=int, default=8095)`; a.port is used at :8131, :8401, :8406.
- The config is read (:8122 read_config) and "host" is taken from it (:8127), but nothing reads cfg["port"]. grep for
  a "port" key in serve/ finds none. So the config's "port": 8080 is ignored and the CLI default 8095 wins.
- Native fix: default=None, then a.port = a.port if given else cfg.get("port", 8095), before :8131.

## 9b. "Misleading VRAM error without an expert profile" -- TRUE, but the text is in src/core/verify.cpp
- src/core/verify.cpp:3654-3658: when hits.d_res, cache_base or blob is null (which is the state with no profile-filled
  tier) it says "needs the profile-filled VRAM expert tier (--expert-profile and --expert-cache); with --expert-cache
  auto, no VRAM was left for it". The condition is not a VRAM shortage. The issue's quote matches this text exactly.
- generate.cpp:7895 is a different message ("no VRAM is left for the expert cache: it needs at least N slots"), a real
  shortage message. Without a profile pf_borrow is off (generate.cpp:5987), so min_slots is 1 and that line is not the
  one the user saw.
- Native fix: test for the missing profile first and say "needs --expert-profile"; keep the VRAM text for the real case.

## Reference binaries: none for llama.cpp; Strata engines and one mtmd binary run qwen4exp
- No llama-cli, llama-server, llama-perplexity, llama-eval-callback, llama-bench binary, or libllama*.so / libggml*.so was
  found under /home/Projects, /mnt/nvme, /usr/local, /opt, /usr/lib(64). llama-bench exists only as source
  (/home/Projects/llama.cpp/tools/llama-bench/llama-bench.cpp, Strata third_party copy too).
- Static llama and mtmd libs exist, built from /home/Projects/Strata/third_party/llama.cpp:
  /mnt/nvme/strata-data/vision-q4-build/llama/src/libllama.a and tools/mtmd/libmtmd.a; the same under
  /mnt/nvme/strata-data/build-vision/llama/.
- strata-vision (mtmd, vision only; text decode is not its job):
  /mnt/nvme/strata-data/vision-q4-build/bin/strata-vision (Dec 13), /mnt/nvme/strata-data/vision/strata-vision and
  /mnt/nvme/strata-data/build-vision/bin/strata-vision (Oct 18). `strings | grep qwen4exp`: 55 hits, the
  qwen4exp.cpp source path among them (third_party/llama.cpp/src/models/qwen4exp.cpp).
- Strata engine binaries (run qwen4exp, not llama.cpp): /home/Projects/Strata-q4/build-cuda/strata (Dec 14, 15 hits,
  the current serving exe) and /mnt/nvme/strata-upstream-build/strata (Dec 12, 17 hits). /mnt/nvme/strata-upstream-build-qfn
  has libs only, no strata binary.
- /mnt/nvme/strata-data/vision-q4-build/bin also has strata_geometry (not checked).
- /mnt/nvme/ref: build_cuda.log, debug_stats.log, ref_run*.log and hotrod-src/Strata-HotRod (source). The build log points
  at /mnt/nvme/ref/llama-glm/build-cuda, which is gone. No binary.
- /home/Projects/llama.cpp/src/models/qwen4exp.cpp exists (78141 B, Oct 2), but no build of that tree was found.

## Dependency list on the Unsloth folder (/home/Projects/models/qwen4-35b-a3b-unsloth-v31) today
Serving: make_qwen4_cfg.py (G = UD-Q4_K_XL 00001; "--native G", vision model G, mmproj path) and q4_variant_mtp.json.
1. UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf and -00002: RUNTIME. --native G reads the quantized dense
   tensors and token embedding from the GGUF (iq_pack.py docstring); the PLE table is found by name in a shard
   (generate.cpp:4226-4232, shard 2 for Unsloth); the vision helper opens file 1; experts.bin.src.json names both
   shards and their sizes. The pack /mnt/nvme/qwen4-pack/ud-q4_k_xl is built from them (its native_experts.txt offsets
   are into these shards).
2. vision/mmproj-BF16.gguf: RUNTIME (q4_variant_mtp.json "vision".mmproj; server.py:2623).
3. MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf: BUILD-ONLY. It was the input of mtp_rt_any.py --layout qwen4 for
   /mnt/nvme/qwen4-pack/mtp-rt. Serving reads only the rt dir. Keep it until a rebuild is not needed.
4. MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf: no reference in the serving files (no hit in make_qwen4_cfg.py or the variant).
5. README.md, DFLASH_NOTICE: none.
Outside the folder but tied to it: /mnt/nvme/qwen4-pack/{ud-q4_k_xl, mtp-rt, mtp-rt-idx}; mtp-rt's experts.txt has no
indexer line (mtp-rt-idx is the indexer variant).

## Invalidation list for the switch to Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
Current identity: fingerprint e4a5b7c1fddfcbf0, 40 layers, 256 experts (online-tune.txt, learned/ names,
learned-before-restore-dec15/profile-learned.bin.key).

How the fingerprint is made: src/core/conversation_file.cpp:929-938 session_model_inputs (native shards, native dense,
native head, embedding, ple, mtp, pack native_experts.txt, experts); :943-1000 session_model_fingerprint hashes each
file's size and first and last 1 MiB, plus role names. Set once at generate.cpp:8554-8556 into
include/strata/core/learned_identity.hpp (learned_identity_set, learned_key_line). While unknown, learned files are
neither loaded nor saved (learned_identity.hpp header). The new GGUF changes size and bytes, so the fingerprint changes:
the new model gets a new fingerprint automatically (and any mtp-rt rebuild changes it too, since mtp is hashed).

Invalidated (not reused, as keyed by the old fingerprint):
- /mnt/nvme/qwen4-pack/learned/: predictor-e4a5...bin, predictor-e4a5...-mtp.bin, mask-learn-e4a5...bin,
  standin-learn-e4a5...bin, standin-tune-e4a5....txt (+ .gate), subfit-learn-e4a5...bin, layer-live.bin (identity
  per file: verify its key line before relying on it), profile-learned.bin (+ .key, .scores; .key mismatch is refused:
  generate.cpp:8571, expert_cache.cpp:334).
- /mnt/nvme/qwen4-pack/ud-q4_k_xl/online-tune.txt (line 1 carries e4a5...).
- /mnt/nvme/qwen4-pack/prompt-cache: entries carry the fingerprint (serve/prompt_cache.py:67 skips other models' entries;
  :231 writes it). Not reused; stale entries are dead weight.
- Conversation sessions: keyed the same way (conversation_file.cpp session fingerprint).
- Expert profiles: profile-empty.bin (and .layer-weights) have no key line in the listing. Whether they are applied
  without a fingerprint check was not verified; treat them as Unsloth-specific until checked. The new model needs its own
  ranking (the issue used tools/make_profile.py synthetic output).
- The pack itself: a new native pack from the new GGUF (iq_pack.py). experts.bin is reused only when experts.bin.src.json
  matches (iq_pack docstring), so the Unsloth experts.bin cannot be reused.
- Router traces and recordings in /mnt/nvme/strata-data/qdh: rec/ (q4_prompts.rtr2, qfn_prompts.rtr2, 6.8 GB) and
  router/ (55 GB, 12 dirs; not opened). learned-before-restore-dec15/ is keyed to e4a5...; gate/row_gate_run1/quant/
  qwen4_gate_cfg.json points at the Unsloth file (verified). Treat all of qdh/ as Unsloth-recorded unless a dir says
  otherwise. registry.sqlite not inspected.
- Unaffected: vram-reserve.json / ram-reserve.json (generate.cpp:1728-1730 keys them to the machine/setup, not the model;
  verify before relying on it).

## Open items (not verified)
- Real metadata of the ngram shard and of file 1 (split keys, tensor names), so the vision failure cannot be named.
- Whether profile-empty.bin is checked by fingerprint.
- Whether the Dec 7 MTP layer in the new file equals the Unsloth MTP weights (different weights per README).
