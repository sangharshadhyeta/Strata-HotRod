# Qwen4-35B-A3B GSQ-RCO files: what the engine can serve (read-only)

## Compared with the earlier GSQ-RCO file (48-layer model)

The earlier file is Qwen3.8-Flash-Next GSQ-RCO IQ3_S (48 layers, FF 640). It was served by the main Strata line
(/home/Projects/Strata, branch main; docs/QUANTS.md:79, docs/MULTI_GPU.md:439, docs/INTEL_ARC.md:24), not by this tree.
Its file is gone: /mnt/nvme/models/qwen38-flash-next and /mnt/nvme/strata-data/packs/iq3_s do not exist. Everything below
about its bytes is from docs, code and commit messages. Not measured here. The only artifact left is its drafter report,
/mnt/nvme/strata-data/mtp/mtp-q2_0.gguf.report.json. The name "GSQ-RCO-IQ3_S" also names the 40-layer Qwen4-35B file
(main commit 6470d0103, docs/QWEN4_35B.md section 14); do not mix the two.

What the earlier case had, with evidence:
- Packer options: no packer command is recorded for it. The comment above FORM in main tools/iq_pack.py:64 says GSQ-RCO
  files already store the small projections (HC, indexer, ssm, PLE key/value) as BF16, so no conversion was needed.
  Main commit 6f3eb2dc4 says the same ("the GSQ-RCO IQ3_S pack keeps them BF16"). Serve args: docs/FEATURES-qwen.md:50-70.
- Expert formats: gate/up IQ3_S. The down types are not written in any doc. Inferred: the file was served on the GPU
  grouped down, which takes only the main STRATA_D_FMTS list (iq_kernels.cu:651/653: 20 23 42 7 6 2 3 8 13 40).
  An IQ3_S down would have been refused (native_expert_supported, iq_kernels.cu:3579-3583, needs d_qk > 0). Docs point to
  IQ4_NL downs (docs/INTEL.md:469, "IQ4_NL expert dots (the down projection in 39 of 48 layers)"; the Coder's downs are
  IQ4_NL/Q2_0, docs/DETAILS.md:445). Also: 640 % 256 != 0, so a 256-block down cannot exist at FF 640
  (native_expert_supported checks n_ff % qd). The down path was native_down_multi_kernel via row_dot<TD>,
  with Split<20> (iq_kernels.cu:965) and Split<42> (1026).
- K/V: not recorded. Inferred quantized: main iq_pack.py FORM has no attn_k/attn_v entry, and verify refuses non-native
  projections (main src/core/verify.cpp:901), so K/V must have been quantized to serve. Unsloth's attention is Q8_0
  (docs/QUANTS.md:31-33).
- HC: BF16 (main iq_pack.py:64; main commit 6f3eb2dc4). Read as BF16; the Q8_0 HC read is a switch that is off on CUDA
  (native_dense.cpp:46-63 in main, the same in geo-map 46-76).
- MTP: not from the GGUF. Built from the BF16 checkpoint: tools/mtp_fetch.py, mtp_pack.py --experts q2_0, mtp_rt.py
  (docs/ORCA.md:37-39, docs/INTEL.md:224-226). Report: experts q2_0 at relative RMS 0.42 (down 0.424, gate_up 0.429) on the
  first experts; dense tensors BF16. Drafts are verified by the target, so answers do not depend on the drafter's error.
- Verification: quality against Q8_0 on 4,995 positions, AMD R9700: 87.69% same top token, mean KL 0.144 (docs/QUANTS.md:79).
  Served on R9700, RTX 3060 (memory project_strata_trial) and B70 (docs/INTEL_ARC.md:24, 10-prompt gate).
  Parity: iq_parity.cpp with tools/iq_fixture.py (host dequant vs gguf-py, six formats); native_grouped_parity.cpp:356-361
  (gate/up 16 17 18 21 22 23 29 42 12 13 8 against down 20 23 42 7 8); iq_multi_parity.cpp (bitwise new vs old, header
  lines 1-12). No parity test in main has an IQ3_S (21) or any IQ2/IQ3 down.

| fix | what the earlier case already had | what is different in the 35B file | reuse | the only real work |
| --- | --- | --- | --- | --- |
| F1 GPU grouped DOWN for IQ types and Q4_K (geo-rco-dfmt 1138cdffb) | downs IQ4_NL (20) / Q2_0 (42) on the GPU grouped down (iq_kernels.cu:651/653; Split<20> 965, Split<42> 1026). IQ downs never on GPU in main. The FF 640 file could not hold 256-block downs | down types IQ3_S (21) in 30 layers, IQ2_S (22) 4, IQ3_XXS (18) 4, IQ2_XS (17) 1, IQ2_XXS (16) 1, Q4_K (12) on blk.40 (RCO-GSQ-file.md section 3). All IQ downs have qk 256 (Fmt<16..22>, iq_kernels.cu:607-623). FF 512 = 2 blocks per row, so they fit | yes. down uses the same row_dot<TD> (iq_kernels.cu:667-676; native_down_kernel 1533-1555, native_down_multi_kernel 1567-1600, Fmt<TD>::qk) as gate/up's row_dot<TG>. Split<TD> exists for 16 17 18 21 22 29 (707-918); 12 takes the per-entry path, as gate/up does | 1138cdffb appends 16 17 18 21 22 29 12 to both STRATA_D_FMTS definitions (lines 651/653) and adds a down loop to native_grouped_parity.cpp:364 (FF 512, n_embd 2048). Not built, not run | build and run native_grouped_parity and iq_multi_parity on a GPU (neither has run with the new downs). The parity loop is the test; the code is shared |
| F2 BF16 attn K/V on decode, verify, prefill (geo-rco-kvbf16 0f0ffb6ad) | K/V quantized (inferred, see above); the quantized mm() paths only | attn_k / attn_v BF16 (index kind 4, no native blocks) on layers 3,7,...,39 (10 each); Q4_K at 40 (section 3). Refused at verify.cpp:932-937 and in the decode and prefill paths (section 1, point 4) | yes. BF16 projection already used for the indexer: project_bf16 (layer.cpp), bf16_gemv_fp32_mmvf_multi on the window (verify.cpp:5083, 5102-5104); bf16_gemv_parity.cpp covers the kernel | 4 files, +24/-9 (weights.hpp, layer.cpp, verify.cpp, prefill.cpp). Not built, not run. Call sites were never listed (section 1, point 4); the commit says "every projecting path" |
| F3 Q8_0 hyper-connection native (geo-rco-hcq8 8846112a0) | HC BF16 (iq_pack.py:64; 6f3eb2dc4). No Q8 HC needed in the packer | hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up are Q8_0 in layers 0-39, Q4_K at 40 (section 3). The packer refuses Q8 HC (iq_pack.py:89-90 FORM says BF16; refusal at 567-572, part file) | yes. The Q8_0 HC read exists (native_dense.cpp:46-76, STRATA_HC_Q8, S23). 8846112a0 adds the packer split and per-piece attach; a native Q8 pack needs no switch | 7 files, +352/-30 (incl. tools/test_iq_pack.py +136). New: pieces_of split (hc_*_down_inject), per-piece GGUF byte attach, inject dequantized to a third scratch slot. Not run. The Q8 read changes answers slightly (comment at native_dense.cpp:46-76), so it needs a quality check, not only a parity check |
| F4 drafter from the embedded MTP block (geo-rco-mtp e83714cef) | drafter from the BF16 checkpoint through mtp_rt.py, experts Q2_0 (42) on the GPU down (Split<42>, qk 64); drafter verified against the target | blk.40 is inside the GGUF: experts Q4_K (12) for gate, up and down, dense nextn Q4_K (section 3). Old mtp_rt_any.py refused non-Q8 experts (259-262) | yes. Drafter predicate is the same native_expert_supported (mtp.cpp:888-890); Q4_K gate/up already in STRATA_GU_FMTS (iq_kernels.cu:645/647) | e83714cef: 2 files, +328/-35 (incl. test_mtp_rt_any.py +216). Experts kept in file type, dense converted with conversions.json. Only check run: Q8_0 input byte-identical to the old tool (commit message). Q4_K down needs F1 first; no Q4_K down is tested as a down anywhere; a Q4_K drafter run is not done |

Gate/up needs no fix: every 35B gate/up type (16 17 18 21 22 29 12) is already in STRATA_GU_FMTS (iq_kernels.cu:645/647).
The difference is in the downs (qk-256 IQ types, where the earlier case had qk 32/64 types), the K/V and HC types, and where
the drafter comes from. Nothing above has been built or run on the GPU; no 8095 use.

Status: read-only consolidation. Nothing built, run, downloaded, pushed or changed in src/, include/ or tools/.
Tree: /home/Projects/Strata-geo-map, branch geo-map. Served code is byte-identical to e7de63f2f for src/ include/ tools/
(checked in rco-point-3-formats.md, section "Served-tree check").

Part files this document consolidates (uncommitted until this commit):
- docs/geometry-map/rco-points-124.md (points 1, 2, 4; extra expert-type note)
- docs/geometry-map/rco-point-3-formats.md (point 3: per-layer types, format x path matrix, gaps)
- docs/geometry-map/rco-points-5-9.md (points 5 to 9; reference binaries; dependencies; invalidation)

What is read and what is not:
- READ: the RCO README and tensor allocation (/mnt/nvme/models/qwen4-35b-a3b-gsq-rco/), the served pack's ple_table.json,
  and the code paths cited below.
- NOT READ: any RCO GGUF tensor or header. The ngram/ folder is empty (ls, Dec 15), and file 1 is not on disk.
  Every statement about the RCO bytes comes from the allocation text and the README. Each one is marked "not measured".
- The issue numbering: the nine points below use the user's numbering. The part files label some items with the
  issue's own numbers (for example "issue point 7" for expert formats); those labels are not used here.

## 1. The nine reported points and the PLE second file

Column "true": TRUE, FALSE or PARTLY, judged in our tree at e7de63f2f. "Blocks serving" is yes, no, or speed only.

| # | point | true in our tree? | where (file:line) | what a native fix needs | effort | blocks serving? |
|---|---|---|---|---|---|---|
| 1 | HC Q8_0 tensors refused by the packer | PARTLY: the packer refuses; the engine's Q8 read exists but is opt-in and does not attach to the fused HC names | tools/iq_pack.py:89-90 (HC = BF16 in FORM, re-read); iq_pack.py:567-572 (refusal, from part file); native_dense.cpp:47-75 (STRATA_HC_Q8, off on CUDA); native_dense.cpp:449-476, 182-203 (attach matches only split names) | packer: accept a Q8_0 HC split half as a GGUF-served byte-range row (34 B per 32 values); engine: split the fused hc_*_down_inject in pieces_of and match the piece names; then a quality A/B before any default change | medium (about 70 to 120 lines plus a parity test) | no: --compat-bf16 rounds it to BF16 (lossy, about 1e-3 max abs on blk.0, compat-bf16.json), which is how the served Unsloth pack was made; the exact Q8 path needs the fix |
| 2 | attn_qkv_gate row order unverified | TRUE that it is unverified (warning). The reference and converter settle the order; the RCO bytes do not | tools/iq_pack.py:351-356 (warning, re-read in part file), 359-377 (split is contiguous [qkv \| gate]); qwen4exp.cpp:230-231, 460-474 (reference reads attn_qkv and attn_gate as two tensors); conversion/qwen.py:404-424 (writes contiguous q\|k\|v then z) | no code: a numeric check of the RCO rows against the Unsloth attn_qkv / attn_gate rows once shard 1 is on disk (cosine per row, contiguous vs per-head permutation) | small (one script after download) | yes until checked: a wrong row order gives wrong answers without an error |
| 3 | expert formats: down missing on GPU | TRUE | src/kernels/cuda/iq_kernels.cu:651 and :653 (STRATA_D_FMTS, re-read: lists 20 23 42 7 6 2 3 8 13 14 40, no 16 17 18 21 22 29 and no 12); src/program/generate.cpp:4604-4608 (refusal, re-read); native_mmvq.cu:2831-2836 (dense list does include 16 17 18 21 22 29) | add X(16) X(17) X(18) X(21) X(22) X(29) to both STRATA_D_FMTS definitions (add X(12) for the MTP block); extend src/kernels/native_grouped_parity.cpp:361 with these types and run it on a GPU box | small (under 20 lines plus compile time; the parity run is the real cost) | yes |
| 4 | BF16 attention K/V on the verify path | TRUE | src/core/verify.cpp:932-937 (native_of refuses, re-read); verify.cpp:5035-5036 (QSA block requires native_of for attn_q/k/v/output, part file); native_mmvq.cu:2831-2836 (BF16 not in the list, re-read); tools/iq_pack.py:86-96 (no FORM entry for attn_k/attn_v, so the packer accepts them, re-read) | verify-side BF16 K/V projection using the existing bf16 GEMV kernels (the indexer already uses them, verify.cpp:5083, 5102-5104); the K/V call sites were not enumerated | small to medium (2 to 4 call sites plus the gate) | yes, for the verify path (--native speculative decode). The pack itself is fine |
| 5 | embedded MTP block not used | PARTLY: the engine does not read it, but the converter can build a drafter from it if the experts are Q8_0 | the engine reads MTP only from the --mtp directory (src/core/mtp.cpp:189-191); the trunk skips blk >= n_layers (src/core/native_dense.cpp:153); the pack leaves nextn out (tools/iq_pack.py:50-51, 839-840); mtp_rt_any.py:259-262 refuses non-Q8_0 experts (re-read); mtp_rt_any.py:265 hard-codes Q8_0 geometry (re-read); mtp.cpp:888-890 refuses a drafter whose down is not native | type-aware geometry in mtp_rt_any.py; add 12 to STRATA_D_FMTS (same change as point 3); a validated grouped Q4_K down kernel (none is tested) | medium | no: the workaround is an MTP file converted to Q8_0 (the reporter's path); the Q4_K down path is what is missing |
| 6 | native packs need --spec >= 2 | TRUE | src/program/generate.cpp:5059-5064 (re-read: refuses spec < 2 for a native pack); tools/quant_quality.py:190-205 (the scorer keeps --spec, so teacher-forced tokens go through verify windows, part file) | a spec-0 path for native packs, or a reference decode that uses the same kernels with T = 1; not present | medium to large | no for serving; yes for a plain reference or the quality scorer |
| 7 | vision cannot open the text model | TRUE as to where (the message); cause NOT confirmed | tools/vision/strata_vision.cpp:113-118 (re-read: vocab_only load, prints "ERR cannot open the text model"); strata_vision.cpp:97 silences llama's log, so the real loader error is discarded; the loader is in the reference tree (not re-read here): src/llama-model-loader.cpp:596-660 (split refusals, per part file) | first, unsilence the loader error (small) and read it; the likely suspects are a sibling link to a missing or unkeyed ngram shard (see row 10) | small to find the cause; fix depends on it | vision only: the text model is not affected, but vision does not run |
| 8 | setup.py has no Qwen4 entry | TRUE | setup.py:430-461 (OWN_PATH_FAMILIES, re-read in part: only "qwen36", arch qwen35moe); MODELS (setup.py:243 onward) lists only Qwen3.8 files (part file); the menu check is setup.py:5871-5879 (part file) | add a family entry for this file (title, arch, file pattern, tag); the engine_families check needs a build that knows qwen4exp, which the tree does not have | small to medium | no for a manual start; yes for the one-click installer |
| 9 | JSON port ignored; misleading VRAM error | TRUE for both | serve/server.py:8086 (default 8095, re-read; cfg["port"] is never read, part file grep); src/core/verify.cpp:3654-3658 (re-read: the message says "needs the profile-filled VRAM expert tier" when no profile was given; the condition is not a VRAM shortage) | server: default None, then cfg.get("port", 8095); verify: test for the missing profile first and name --expert-profile; keep the VRAM text for a real shortage (generate.cpp:7895 is that message) | small | no (configuration and message only) |
| 10 | PLE / n-gram second file (new, this check) | Q8_0 table: supported (TRUE that the type is not refused). Shard 2 as a bare link: FALSE, it is refused unless the file carries split keys | Type list: src/kernels/ngram.cpp:189-201 (closed list of 7 types: IQ4_NL, Q5_0, F8_E4M3 as I8, Q5_1, Q8_0, Q4_0, BF16); refusal of any other type: ngram.cpp:308. Q8_0 row: ngram.cpp:195, 237; row bytes scaled to dim 128: ngram.cpp:325 (136 B per row for Q8_0, 256 B for BF16, 72 B for IQ4_NL). Shard checks: see section 2 | (a) for the table: nothing (Q8_0 and BF16 are already supported). (b) for the second file: add split.count = 2, split.no = 1 and split.tensors.count (total of both files) to the ngram GGUF, and confirm file 1 declares split.count = 2, split.no = 0 and the same total; a metadata rewrite is a tool step, not an engine change | small (a tool step; no GPU) | yes for the Strata native path until the keys exist; no for the table type |

Point 10 detail is in section 2. Nothing in point 10 is measured: the second file is not on disk.

## 2. The PLE / n-gram second file (point 10)

### 2a. Which PLE table types the engine can serve

- The type list is closed. ngram.cpp:189-201 is one table of seven entries (IQ4_NL, Q5_0, F8_E4M3 stored as I8 with
  strata.ple.format and strata.ple.scale, Q5_1, Q8_0, Q4_0, BF16). The lookup is by GGUF type name
  (ple_format_for_type, ngram.cpp:~211) and any other type is refused at ngram.cpp:308 with the list in the message.
- Q8_0 is supported: ngram.cpp:195 (PLE_ROW_BYTES_Q8_0, 34-byte blocks) and ngram.cpp:237 (decode through
  dequantize_q8_0). The row size is scaled from the 160-value width: ngram.cpp:325,
  rb = fmt->row_bytes * dim / 160. At dim 128 that is 4 blocks = 136 bytes per row. BF16 is 256 bytes per row.
  These match the README sizes: 160,003,584 rows x 136 B = 21.76 GB (Q8_0), x 256 B = 40.96 GB (BF16).
- The width is read from the file and must be a multiple of 32 and at most 160 (ngram.cpp:296-299). 128 passes.
- The row decode is host code (ngram.cpp:232-239, a format switch). No CUDA kernel reads the table; src/kernels/cuda/ple.cu
  is the PLE projection and its weight types (ple.cu:245 lists Q2_0, IQ3_XXS, IQ4_XS, Q8_0 for the native key weight).
- Test coverage: the type-id map in src/ngram/ple_reader_test.cpp:108 includes Q8_0 (id 8) and BF16 (id 30). The row-size
  cases in the test are IQ4_NL (90 B) and Q5_0 (110 B) (ple_reader_test.cpp:343-344); a Q8_0 row case is not there, so the
  Q8_0 row path is covered by code reading only.
- The engine reads the table size from the file, not the constant: ngram.cpp:329 (n_rows = shape[1]). The constant
  PLE_TABLE_ROWS = 320,001,536 (include/strata/kernels/ngram.hpp:46) is the Qwen3.8 table and is not used for the width check.
- Width check against the model: generate.cpp:5373-5375 requires 16 * dim == n_embd (16 * 128 = 2048, matches Qwen4).

### 2b. How iq_pack.py writes ple_table.json, and whether it takes a Q8_0 table

- The table is never packed: tools/iq_pack.py:74 (NOT_IN_PACK = {"per_layer_token_embd.weight"}), and the docstring at :48.
- The sidecar is written only when the pack has a split (split_records not empty): iq_pack.py:638-650. It records
  name, shard, type, values_per_row, rows and row_bytes, and row_bytes is derived from the tensor's expected bytes
  (iq_pack.py:642-648). There is no type check, so a Q8_0 table is accepted.
- expected_bytes comes from BLOCK_GEOMETRY (tools/gguf_reader.py:39-48); Q8_0 is (32, 34) there, so a 128-wide Q8_0
  row is 136 bytes. The served Unsloth file gives IQ4_NL, 128 values, 72 B (ud-q4_k_xl/ple_table.json, read).
- The sidecar has no reader in the engine: the only occurrences of ple_table.json in src/, include/, serve/ and tools/
  are the writer at iq_pack.py:638-650 and the docstring at :48. The engine finds the table by name (see 2c).
- So iq_pack accepts a Q8_0 table as far as the table is concerned. The shard question is the blocker (2c).

### 2c. Shard requirements: can a standalone GGUF be linked as shard 2?

Answer: no. Linking or renaming a bare GGUF as ...-00002-of-00002.gguf is refused. The file must carry the split keys.

- Shard discovery is by name only: include/strata/artifact/gguf_split.hpp:23-50 expands "-00001-of-0000N" to all N names
  and throws "missing model shard" if one is absent (ifstream follows a symlink, so a link to a file passes the existence
  check). The name is not enough after that.
- The engine passes every shard of --native to the native loader: src/program/generate.cpp:4213 (o.native_shards =
  gguf_split_paths(...)), :4249 (o.native_dense_gguf = o.native_shards). So --ple-gguf does not skip shard 2: shard 2 is
  always in the list when file 1 is named.
- GgufModel refuses it: include/strata/artifact/gguf_reader.hpp:558-590 (validate_split). Shard 1 needs
  general.architecture (line 570); every shard must declare split.count == n, split.no == i and, when shard 1 has
  split.tensors.count, the same total (lines 576-583, message at 580); and the tensor total must match (line 586).
  The model is opened there at generate.cpp:4227; a throw returns 2 (generate.cpp:4231-4234).
- The native dense loader refuses it too: src/core/native_dense.cpp:333 (the first-shard branch needs general.architecture
  and no split.no, or split.no == 0), and :342-346: a shard that is not a first shard must have split.count, split.no and
  split.tensors.count matching shard 1 ("native dense: additional shard must match ..."). A bare ngram GGUF has none of
  these keys, so it fails at :342.
- The packer refuses it too: tools/iq_pack.py:196-212 (check_split): shard 1 needs general.architecture (:201), and each
  shard must declare split.count / split.no / split.tensors.count (:206-209), and the tensor total must match (:211).
- Duplicate tensor names are refused by GgufModel (gguf_reader.hpp:532) and by iq_pack (Model.__init__, duplicate tensor).
- What does NOT check split keys: PleTable::open (ngram.cpp:~280-360) opens the file as one GGUF. A file with exactly one
  tensor must fill its file exactly at offset 0 (ngram.cpp:349 alone; check at ~350-357). So the table itself is fine as
  a bare file passed with --ple-gguf; the refusal comes from the native model checks above, which run first.
- Reference tree (not re-read here): per the part file, llama's loader (src/llama-model-loader.cpp:596-660) also refuses a
  shard without split.no and a tensor name in two shards. The README says the bare table works with llama's --ple flag
  (README line 22 and the LM Studio section), which is a different loader and does not need the split keys.

What would make it work (not done; no file on disk): the ngram GGUF rewritten with split.count = 2, split.no = 1,
split.tensors.count = the total tensor count of both files, and general.architecture omitted or equal to shard 1's; and
file 1 confirmed to declare split.count = 2, split.no = 0 and the same total. Whether the HF files carry these keys is
not measurable until the download. Check with a GGUF key dump of both files (no build needed).

## 3. Format inventory (from the allocation; not measured)

Source: /mnt/nvme/models/qwen4-35b-a3b-gsq-rco/tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS.rco-allocation.txt (911 tensors,
header counts match the rows; README read).

Routed experts, per layer, one type per tensor (gate / up / down). Shared experts are Q8_0 in layers 0 to 39 and Q4_K in
layer 40. Layer 40 (MTP) is Q4_K / Q4_K / Q4_K.

| layer | gate | up | down |
|---|---|---|---|
| 0 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 1 | IQ1_M | IQ1_M | IQ2_XXS |
| 2 | IQ2_XXS | IQ2_XXS | IQ2_XS |
| 3 | IQ2_S | IQ2_S | IQ2_S |
| 4 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 5 | IQ2_XS | IQ2_XS | IQ3_S |
| 6 | IQ2_S | IQ2_S | IQ3_S |
| 7 | IQ3_S | IQ3_S | IQ3_S |
| 8 | IQ2_S | IQ2_S | IQ3_XXS |
| 9 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 10 | IQ2_S | IQ2_S | IQ3_XXS |
| 11 | IQ2_S | IQ2_S | IQ3_S |
| 12 | IQ2_XS | IQ2_XS | IQ2_S |
| 13 | IQ3_XXS | IQ3_XXS | IQ3_S |
| 14 | IQ2_XXS | IQ2_XXS | IQ3_S |
| 15 | IQ3_S | IQ3_S | IQ3_S |
| 16 | IQ3_S | IQ3_S | IQ3_S |
| 17 | IQ2_S | IQ2_S | IQ3_S |
| 18 | IQ2_S | IQ2_S | IQ3_S |
| 19 | IQ3_S | IQ3_S | IQ3_S |
| 20 | IQ3_S | IQ3_S | IQ3_S |
| 21 | IQ3_S | IQ3_S | IQ3_S |
| 22 | IQ2_XS | IQ2_XS | IQ3_S |
| 23 | IQ3_S | IQ3_S | IQ3_S |
| 24 | IQ3_S | IQ3_S | IQ3_S |
| 25 | IQ3_S | IQ3_S | IQ3_S |
| 26 | IQ2_XS | IQ2_XS | IQ3_XXS |
| 27 | IQ3_S | IQ3_S | IQ3_S |
| 28 | IQ2_S | IQ2_S | IQ2_S |
| 29 | IQ3_S | IQ3_S | IQ3_S |
| 30 | IQ3_S | IQ3_S | IQ3_S |
| 31 | IQ3_S | IQ3_S | IQ3_S |
| 32 | IQ3_S | IQ3_S | IQ3_S |
| 33 | IQ2_S | IQ2_S | IQ3_S |
| 34 | IQ3_XXS | IQ3_XXS | IQ3_S |
| 35 | IQ3_S | IQ3_S | IQ2_S |
| 36 | IQ3_S | IQ3_S | IQ3_S |
| 37 | IQ3_XXS | IQ3_XXS | IQ3_XXS |
| 38 | IQ3_S | IQ3_S | IQ3_S |
| 39 | IQ3_S | IQ3_S | IQ3_S |
| 40 (MTP) | Q4_K | Q4_K | Q4_K |

Expert tensor counts: IQ1_M 2, IQ2_S 22, IQ2_XS 9, IQ2_XXS 11, IQ3_S 66, IQ3_XXS 10, Q4_K 3 (123 in total).
Down histogram (layers 0 to 39 plus MTP): IQ3_S 30, IQ2_S 4, IQ3_XXS 4, IQ2_XS 1, IQ2_XXS 1, Q4_K 1 (MTP). IQ1_M is never a down.
Gate and up always share a type in a layer (tools/iq_pack.py:766 requires it).
Engine shape: n_embd 2048, n_ff 512, n_expert 256, top-8, 40 layers (include/strata/core/geometry.hpp; the native shape
table src/prefill/moe_fused_iq.cu kNativeShapes[1] = {2048, 512}). 2048 and 512 are multiples of 256, so the block checks pass.
ggml type ids (ggml.h:398-431 in the reference tree): Q8_0 8, Q4_K 12, IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21,
IQ2_S 22, IQ1_M 29.

Per-role type table (all 911 rows; header counts: BF16 78, F32 335, Q8_0 280, Q5_K 37, Q4_K 31, Q6_K 10, IQ4_XS 20,
IQ3_S 66, IQ2_S 22, IQ2_XXS 11, IQ2_XS 9, IQ3_XXS 10, IQ1_M 2; sum 911):

| role | types | layers |
|---|---|---|
| token_embd | BF16 | - |
| output.weight | Q6_K | - |
| output_hc_down / output_hc_up | BF16 | - |
| attn_q | IQ4_XS / Q4_K / Q5_K | IQ4_XS 3,7,27,31,35,39; Q4_K 11,40; Q5_K 15,19,23 |
| attn_k, attn_v | BF16 / Q4_K | BF16 3,7,...,39 (10 each); Q4_K 40 |
| attn_output | Q4_K / Q5_K / Q6_K | Q4_K 7,27,35,39,40; Q5_K 3,11,23,31; Q6_K 15,19 |
| attn_q_norm, attn_k_norm | F32 | 3,7,...,39, 40 |
| attn_qkv_gate (fused, GDN) | IQ4_XS / Q4_K / Q5_K | 30 GDN layers (see the allocation for the per-layer list) |
| ssm_out | IQ4_XS / Q4_K / Q5_K / Q6_K | 30 GDN layers |
| ssm_beta_alpha | BF16 | 30 GDN layers |
| ssm_a, ssm_conv1d, ssm_dt.bias, ssm_norm | F32 | 30 GDN layers |
| hc_attn_down_inject, hc_attn_up, hc_ffn_down_inject, hc_ffn_up | Q8_0 / Q4_K | Q8_0 0..39; Q4_K 40 |
| hc_attn_norm, hc_ffn_norm | F32 | 0..40 |
| ffn_gate_inp, ffn_gate_inp_shexp | F32 | 0..40 |
| ffn_gate/up/down_shexp | Q8_0 / Q4_K | Q8_0 0..39; Q4_K 40 |
| indexer.q_proj, indexer.k_proj | BF16 | 3,7,...,39, 40 |
| indexer.q_norm, indexer.k_norm | F32 | 3,7,...,39, 40 |
| ple_conv1d, ple_key, ple_value | BF16 | layer 1 |
| ple_norm_conv, ple_norm_key, ple_norm_query | F32 | layer 1 |
| nextn.eh_proj, nextn.hc_head_down, nextn.hc_head_up | Q4_K | 40 (MTP) |
| nextn.enorm, nextn.hc_head_norm, nextn.hnorm | F32 | 40 (MTP) |

Not in the allocation: attn_norm, post_attention_norm and a non-fused attn_qkv. The fused name is used throughout.
The table is from the part files; the GDN per-layer lists are in the allocation and were not re-tabulated here.

The packer's view of these types (re-read, tools/iq_pack.py:86-96): HC, indexer projections, ssm_alpha/beta, PLE key/value
are BF16 in FORM; ple_conv1d is F16 (line 94, so a BF16 source is rounded to F16 with --compat-bf16, kind 5).
Lossless only where the BF16 magnitudes are at or above about 7.6e-6 (part file); not measured on the RCO tensor.

## 4. Format x path matrix (expert types; CUDA build, default flags; served tree lines)

Format ids: Q4_K 12, IQ2_XXS 16, IQ2_XS 17, IQ3_XXS 18, IQ3_S 21, IQ2_S 22, IQ1_M 29.
"yes" = supported; "NO" = refused or missing; "fb" = a generic fallback runs.

| path (file:line) | IQ1_M 29 | IQ2_XXS 16 | IQ2_XS 17 | IQ2_S 22 | IQ3_XXS 18 | IQ3_S 21 | Q4_K 12 |
|---|---|---|---|---|---|---|---|
| GPU decode grouped, gate/up (iq_kernels.cu:645 STRATA_GU_FMTS) | yes | yes | yes | yes | yes | yes | yes |
| GPU decode grouped, DOWN (iq_kernels.cu:651/653 STRATA_D_FMTS) | NO | NO | NO | NO | NO | NO | NO |
| GPU prompt, fused native gate/up (moe_fused_iq.cu:1408) | NO | yes | yes | yes | yes | yes | only STRATA_PF_FUSED_Q4 on shape 2048/512 |
| GPU prompt, fused native DOWN (moe_fused_iq.cu:1418: Q2_0, IQ4_NL only) | NO | NO | NO | NO | NO | NO | opt-in only |
| GPU prompt, MMQ gate/up and down (moe_mmq.cu:258) | NO | yes | yes | yes | yes | yes | yes if STRATA_MMQ_KQUANTS (CMakeLists.txt:79, default ON) |
| GPU prompt, FP16 fallback (prefill.cpp:5129) | fb | not used (MMQ) | MMQ | MMQ | MMQ | MMQ | MMQ or FP16 |
| verify window GPU (same grouped kernels as decode) | gate/up yes, DOWN NO | as decode | as decode | as decode | as decode | as decode | as decode |
| verify window CPU (verify.cpp:2636; expert_source.cpp:7481) | fb | see CPU | see CPU | see CPU | see CPU | see CPU | see CPU |
| CPU gate/up (native_expert.cpp:197-209; AVX2 iq256 / AVX512 iq512) | fb (ggml-cpu) | AVX2+AVX512 | AVX2+AVX512 | AVX2+AVX512 | AVX2+AVX512 | AVX2+AVX512 | fb (kq256 only with STRATA_KQ256) |
| CPU DOWN (native_expert.cpp:287, generic ggml vec_dot) | fb | fb | fb | fb | fb | fb | fb |
| MTP drafter (mtp.cpp:888 native_expert_supported) | n/a | n/a | n/a | n/a | n/a | n/a | gate/up yes, DOWN NO: drafter refused |
| iq_pack.py (any type with BLOCK_GEOMETRY, gate == up type) | yes | yes | yes | yes | yes | yes | yes |
| gguf_reader.py BLOCK_GEOMETRY (gguf_reader.py:39-48) | 256/56 | 256/66 | 256/74 | 256/82 | 256/98 | 256/110 | 256/144 |
| geometry.hpp ggml_block_geometry (geometry.hpp:221-237) | MISSING | MISSING | MISSING | MISSING | MISSING | yes | yes |

Read from the code (not run). The CPU DOWN row is runnable for every format because ggml-cpu supplies vec_dot for all seven
types; Strata's AVX kernels only cover gate/up.
The decode refusal fires at layer 0 (generate.cpp:4604-4608, re-read): "layer 0's experts are IQ2_XXS/IQ3_S (ggml types
16/21), which this engine has no GPU kernels for". The predicate is iq_kernels.cu:3612 (native_expert_supported).

Parity tests that exist (part file): native_grouped_parity.cpp gate/up {16,17,18,21,22,23,29,42,12,13,8} x down {20,23,42,7,8}
(so no IQ down and no Q4_K down is tested); iq_parity.cpp and tools/iq_fixture.py cover dequant and dot for six file formats
on the host (the reference to reuse). Host dequantisers in include/strata/artifact/dequant.hpp cover none of the IQ2/IQ3
types; the references are tools/iq_fixture.py and ggml-quants.c.

## 5. Dependencies on the Unsloth folder, and what a switch invalidates (rco-points-5-9.md)

Serving today reads /home/Projects/models/qwen4-35b-a3b-unsloth-v31 through make_qwen4_cfg.py (G = UD-Q4_K_XL shard 1) and
q4_variant_mtp.json:

1. UD-Q4_K_XL shards 00001 and 00002: RUNTIME. --native G reads the dense tensors and token embedding from the GGUF; the
   PLE table is found by name in shard 2 (generate.cpp:4226-4229); the vision helper opens file 1; experts.bin.src.json
   names both shards. The pack /mnt/nvme/qwen4-pack/ud-q4_k_xl is built from them (native_experts.txt offsets point into them).
2. vision/mmproj-BF16.gguf: RUNTIME (q4_variant_mtp.json "vision".mmproj; serve/server.py:2623).
3. MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf: BUILD-ONLY. Input of mtp_rt_any.py for /mnt/nvme/qwen4-pack/mtp-rt. Keep until a rebuild is not needed.
4. MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf: no reference in the serving files.
5. Outside the folder: /mnt/nvme/qwen4-pack/{ud-q4_k_xl, mtp-rt, mtp-rt-idx}.

Invalidated by a switch to the GSQ-RCO IQ3_XXS file (identity fingerprint e4a5b7c1fddfcbf0 today):
- The fingerprint is built from size and first and last 1 MiB of each file (conversation_file.cpp:929-1000, part file). The
  new file gets a new fingerprint. Learned files keyed to e4a5... are then not loaded (learned_identity.hpp): the predictor,
  mask, stand-in, subfit and layer-live files, profile-learned.bin (+ .key, .scores; the mismatch is refused at
  generate.cpp:8571 and expert_cache.cpp:334), and online-tune.txt in ud-q4_k_xl.
- /mnt/nvme/qwen4-pack/prompt-cache entries carry the fingerprint (serve/prompt_cache.py:67, 231): not reused.
- Conversation sessions: keyed the same way.
- Expert profiles profile-empty.bin: whether they are checked by fingerprint was not verified (treat as Unsloth-specific).
- The pack itself: a new native pack from the new GGUFs. experts.bin is reused only when experts.bin.src.json matches
  (iq_pack.py docstring), so the Unsloth experts.bin cannot be reused.
- Router traces in /mnt/nvme/strata-data/qdh (rec/, router/): treat as Unsloth-recorded; registry.sqlite not inspected.
- Not affected: vram-reserve.json and ram-reserve.json (keyed to the machine, generate.cpp:1728-1730; verify before relying on it).

## 6. Reference question

No built llama.cpp binary exists that runs qwen4exp text (part file, rco-points-5-9.md, searched under /home/Projects, /mnt/nvme,
/usr/local, /opt, /usr/lib). What exists:
- Static libraries only: /mnt/nvme/strata-data/vision-q4-build/llama/src/libllama.a and tools/mtmd/libmtmd.a (and the
  build-vision copy), built from the reference tree.
- strata-vision (mtmd, vision only): /mnt/nvme/strata-data/vision-q4-build/bin/strata-vision (Dec 13). Its text decode is
  not its job.
- Strata engine binaries that run qwen4exp: /home/Projects/Strata-q4/build-cuda/strata (Dec 14) and
  /mnt/nvme/strata-upstream-build/strata (Dec 12). These are the engine, not llama.cpp.
- llama-bench and the other llama tools exist only as source.

Building one needs the owner's go (the project rule: no unasked builds). The numeric checks below can use the engine
binaries and Python only.

## 7. The attn_qkv_gate plan (point 2)

What reading settles (no RCO bytes needed):
- The reference graph reads two tensors, attn_qkv and attn_gate (qwen4exp.cpp:230-231, 460-474), with qkv rows laid out
  as contiguous [q | k | v] over all heads (qwen4exp.cpp:~931-946, conv output split by views).
- The converter writes that order: conversion/qwen.py:404-424 reorders the HF in_proj_qkvz per key head into
  [q*heads | k*heads | v*heads] and writes z as attn_gate.
- Our packer's split is the same contiguous order: tools/iq_pack.py:359-377 gives attn_qkv.weight = rows [0, qkv) and
  attn_gate.weight = rows [qkv, qkv + inner), with qkv = 2 * group_count * state_size + inner from the file's metadata.
  The engine's native path splits the same way (native_dense.cpp:182-203).
- The served Unsloth file has no fused tensor (native_experts.txt:692-693 lists blk.0.attn_qkv and attn_gate; no
  attn_qkv_gate in index.txt or native_experts.txt, read). So the served answers do not test the fused layout.

What reading does NOT settle: whether the RCO fused attn_qkv_gate was written from the converter's contiguous output or from
the raw HF interleaved layout. No writer of the fused name exists in our tree or in the reference. The README does not
describe the row order.

Plan (once shard 1 is on disk; read-only, no build):
1. Dequantise the rows of blk.0.attn_qkv_gate (RCO, a GDN layer) with the vendored gguf-py (tools/iq_fixture.py path) or the
   engine's reader.
2. Dequantise blk.0.attn_qkv and blk.0.attn_gate from the Unsloth UD-Q4_K_XL file (same base weights, different quant).
3. Compare per row by cosine: contiguous hypothesis = RCO row i against Unsloth row i across the qkv block and gate block;
   interleaved hypothesis = rows mapped by the per-key-head permutation. A near-1 cosine for one hypothesis decides it;
   both low means the tensor is not the same weights and the check stops.
4. Check attn_gate rows the same way.

Expected cost: one tensor, a few rows, seconds on CPU. The risk being decided is silent wrong answers, so the check is
required before the file serves.

## 8. Blockers in order (what to do first, all without a build)

1. Download the ngram file and file 1 (not on disk). Dump the split keys of both (count, no, tensors.count) and the
   general.architecture key. Decides point 10 and whether point 7 is the shard cause.
2. If the keys are missing: rewrite the ngram GGUF with the keys (a tool step). Re-check with check_split (tools/iq_pack.py:189-212).
3. Numeric check of attn_qkv_gate (section 7). Required before serving.
4. Point 3 patch (STRATA_D_FMTS) and the parity extension, when the owner gives the go to build.
5. Points 4, 1, 5, 6 and 9 follow the part-file plans. Points 6 and 8 do not block the chat server.

Summary of blocking for serving the RCO file: points 3 and 4 (engine refusals), point 2 (unchecked layout), point 10
(shard keys). Points 1 and 5 have workarounds (--compat-bf16, a Q8_0 MTP file). Points 6, 7, 8, 9 do not block text serving.
