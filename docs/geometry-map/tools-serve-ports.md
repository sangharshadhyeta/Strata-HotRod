# Geometry map: tools/, serve/, and the SYCL / HIP / Metal ports

Read-only map. Checkout: `/home/Projects/Strata-geo-map`, branch `geo-map`, commit `e7de63f2f`. Nothing was built, run,
downloaded, pushed or committed. Reference shapes: `include/strata/core/geometry.hpp` (`kCompiledGeometry` = Qwen3.8,
`kQwen4Geometry` = Qwen4-35B-A3B, `kSupportedGeometries` has exactly these two).

Classes used below: TRUE CONSTANT (a fact of the format or the ggml type table), ONE MODEL'S SIZE (a shape of one model
written as a literal), MAXIMUM (a capacity bound), SELECTOR (behaviour picked by a size, an arch string or a model name),
METADATA (read from the file or its config), DEAD (defined, never used).

Failure modes for a third shape: REFUSES CLEANLY (stops with a message), EXITS, SILENTLY WRONG (runs or prints with
wrong numbers or wrong labels), CRASH (exception or numpy/shape error), NOT REACHED (no path hits it).

## Summary counts

| Scope | Hits scanned | Geometry rows classified | Result |
|---|---|---|---|
| tools/ top level (`*.py`, non-test) | 204 literal lines | about 30 rows in 22 files | 9 SILENTLY WRONG-capable, rest REFUSES / METADATA / offline |
| tools/predictor/ | 205 lines in 36 files | grouped as one row | ONE MODEL'S SIZE (H=2560, NL=48, E=512 fixed; fixed `/mnt/nvme` traces) |
| tools/qwen35/, tools/sysim/ | 21 and 9 lines | grouped | ONE MODEL'S SIZE (Qwen3.6 / sim only) |
| serve/ non-test | 46 lines | 12 rows | 4 name/arch SELECTOR rows that are SILENTLY WRONG for a third model, 1 SILENTLY WRONG rank default |
| serve/ tests | 41 files | not classified | test fixtures: they pin the two known families and are the regression net for SELECTOR rows |
| sycl/ | 434 literal lines in sycl/src, 3 in sycl/include | per file below | Qwen3.8 instance only; 13 files assert `kCompiledGeometry`, 0 assert `kQwen4Geometry` |
| metal/ | 114 in src, 149 in tests, 24 in kernels | per file below | no geometry gate at all (0 includes of geometry.hpp) |
| include/strata/hip_compat/ | 6 headers | 0 shape literals | CUDA runtime/cuBLAS name shims only |
| tools/hip/ | 0 kernel files | 2 rows | Qwen3.8 GEMM tuning shapes (perf only) |

"Skipped" hits: token counts, MiB/byte sizes, sample sizes, chunk sizes (`PIPE_VALUES`, `TIER_MAX_NEW`), help-text
examples, and bench parameters. These were judged by reading the grep output, not counted one by one.

## SILENTLY WRONG and name/arch SELECTOR rows (first)

| # | File:line | Class | Third-shape result | What a metadata-driven version needs |
|---|---|---|---|---|
| 1 | serve/server.py:8229 `svc.model_arch = cfg.get("arch") or "qwen4exp"` | SELECTOR (arch default) | SILENTLY WRONG: a config without `arch` gets Qwen3.8's model-card sampling (server.py:8023) | Take `arch` from the GGUF `general.architecture` and refuse when absent, not default it |
| 2 | serve/server.py:8039 `default_model_name`: fallback `"qwen3.8-flash-next"`; also server.py:3820 default `model_name` | SELECTOR (name default) | SILENTLY WRONG: API name reports Flash-Next for any unnamed model | Name from the file's own name key or the geometry id; no Flash-Next fallback |
| 3 | serve/server.py:8015 `FAMILY_MODEL_NAMES` keyed by the arch string | SELECTOR (arch string) | SILENTLY WRONG: a third model that ships `general.architecture = qwen4exp` is labelled Qwen3.8-Flash-Next | Key on the geometry id (`GeometryId`), not on the arch string |
| 4 | serve/server.py:8022-8027 `MODEL_CARD_SAMPLING` keyed by arch | SELECTOR (arch string) | SILENTLY WRONG: sampling defaults of Qwen3.8 applied to any qwen4exp shape (Qwen4 shares them, so B is right by accident) | Per-geometry card, keyed by GeometryId, or refuse a card-less shape |
| 5 | serve/engine_switches.py:15 `ROUTER_PICKS = 10` and serve/runconfig.py:272 `rank_max = ROUTER_PICKS - 1` | ONE MODEL'S SIZE | SILENTLY WRONG in the UI: rank_max 9 for Qwen4 (8 picks), so ranks 8-9 are offered; engine behaviour for them not checked here | Read `n_expert_used` from the loaded model's geometry for the rank range |
| 6 | serve/engine_switches.py:102 `STRATA_ROUTE_RESIDENT_RANKS` default `"6-9"` | ONE MODEL'S SIZE (default) | SILENTLY WRONG for top-8: the default names ranks that do not exist | Default computed from top-k (`6..top_k-1`) |
| 7 | tools/layer_table.py:126 `W = deq(...ffn_gate_inp...).reshape(-1, 2560)` | ONE MODEL'S SIZE | Qwen4 (2048 x 256): CRASH (524288 is not a multiple of 2560, numpy ValueError). A third n_embd whose router size divides 2560 reshapes silently into wrong rows | `reshape(-1, n_embd)` from `<arch>.embedding_length` |
| 8 | tools/make_profile.py:33 `N_LAYER = 48`, used by `write_profile` :62-66 and `rank_profile` :96 | ONE MODEL'S SIZE | SILENTLY WRONG: writes a 48-layer STRP header and table for a 40-layer model (rows 40-47 empty); `read_profile` :42 refuses such a file afterwards | Layer count from the GGUF; no fixed 48 |
| 9 | tools/quant_bound.py:21 `TOPK, N_EXPERT = 10, 512`, :28 and :32 `/ 48` | ONE MODEL'S SIZE | SILENTLY WRONG: prints a bandwidth bound for the wrong expert count, top-k and layer count, no check | Read `expert_count`, `expert_used_count`, `block_count` from the file |
| 10 | tools/dflash2_gguf_to_pack.py:107-109 `causal = 1 if heads >= 8 * kv_heads else 0` | SELECTOR (size ratio) | SILENTLY WRONG for a drafter whose head ratio is >= 8 but whose mask is not causal; the drafter's own metadata is the input, the rule is the guess | Store the mask type in the drafter's metadata; keep the ratio only as a fallback with a warning |
| 11 | tools/strata_tokenizer.py:71 and :146 default `pre = "qwen35"` when `tokenizer.ggml.pre` is absent | SELECTOR (name default) | SILENTLY WRONG for a family that omits the key (the qwen35 pre-tokenizer is the one that differs from QWEN3, per its own comment) | Refuse when the key is absent |
| 12 | tools/predictor/trace_reader.py:15 and :29 `H = 2560` default ("for the older callers") | ONE MODEL'S SIZE (default) | SILENTLY WRONG if a caller relies on the default for a 2048-wide trace; RTR1 header has no shape (see side files) | Pass the width from the model; or record it in the trace header |
| 13 | tools/replay_cache_policy.py:14 `NL, NE = 48, 512` and :40 `return [w for w in windows if len(w) == NL]` | ONE MODEL'S SIZE | SILENTLY WRONG: every window of a 40-layer trace is dropped, so the report is empty; no refusal (not run; read only) | Layer count from the trace or the model |
| 14 | tools/bench_eviction.py:54 `N_EXPERT = MP.N_EXPERT` (512), `--n-expert` default | ONE MODEL'S SIZE (default) | SILENTLY WRONG when `--n-expert` is omitted for a 256-expert model | Read the count from the file |
| 15 | tools/iq_pack.py:351-356 `UNVERIFIED_ROW_ORDER` for `attn_qkv_gate`, and :430-447 `ssm_beta_alpha` default `contiguous` | TRUE CONSTANT (format), row order unverified | SILENTLY WRONG if a fused file's row order differs from the assumed one; a warning is printed (line 403-408) | Row order from the converter's metadata, once a converter exists |
| 16 | sycl/src/kernels/cuda/fused_gr.dp.cpp:38 (`static_assert(N == kCompiledGeometry.n_embd ...)`) and the other 12 SYCL files that assert `kCompiledGeometry` | ONE MODEL'S SIZE (compiled) | SILENTLY WRONG if the SYCL loader lets a 2048-wide Qwen4 file reach these kernels: the header gate accepts it (`supported_geometry`), and the SYCL kernels have no Qwen4 instance. Loader gate on SYCL not checked (out of scope) | Port the CUDA Qwen4 instance (see ports section) or refuse Qwen4 on SYCL at load |
| 17 | metal/ (all) | ONE MODEL'S SIZE, no gate | Unverified: no geometry.hpp include and no assert; a Qwen4 load would rely on the shared loader only | Include geometry.hpp and assert against `supported_geometry(id)` at load |

## (a) tools/

Metadata-driven (the right pattern, TRUE / METADATA):

- tools/iq_pack.py:370-449 `split_rows` and `standalone_pieces`: `ssm.inner_size`, `ssm.group_count`, `ssm.time_step_rank`,
  `hyper_connection.low_rank`, `hyper_connection.count`, `block_count`, `nextn_predict_layers` all read from `md`. The
  fused `hc_*_down_inject` split (lines 442-447) is applied only when the tensor is fused, so A's separate tensors pass
  through. It refuses (ValueError) when the split is not a partition of the outputs. Expert count comes from router rows
  (iq_pack.py:752-763), not a constant. `N_EXPERT = 512` at line 216 is DEAD (never referenced).
- tools/gguf_reader.py `BLOCK_GEOMETRY`: ggml type table, TRUE CONSTANT.
- tools/lowrank_fit.py `model_shape` (line 175): reads n_expert, n_ff, n_embd, n_layers from the GGUF.
- tools/dflash2_pack.py: hidden, layers, heads from the drafter's config.json; tools/dflash2_gguf_to_pack.py `need(...)`
  reads `dflash.*` keys (the causal line is row 10 above).
- tools/ple_fp8_pack.py, tools/embd_bf16_pack.py: dims from the safetensors/GGUF header.
- tools/mtp_pack.py: tensor shapes from the checkpoint (the literals are in comments only).
- tools/conversation_cache_isolation.py:86-87: reads `qwen4exp.embedding_length`, `block_count` (a fixture test).

Refuses cleanly (good):

- tools/lowrank_fit.py:108-109 and :264: LRC1 sidecar is only 2560 x 640; a third shape without `--model-fp` raises.
  :113-115 checks the sidecar header against the model on append. :168 refuses a skip file with another expert count.
- tools/predictor/export_la_model.py:74: LAM1 only for 512 x top-10; LAM2 carries the identity.
- tools/make_profile.py:42-43 `read_profile` (refuses on any (nl, ne) mismatch with the constants, so a 40-layer model
  cannot use it at all, which is a REFUSES row, but the write side is SILENTLY WRONG, row 8).
- tools/placement/solve.py:47-48: refuses a profile whose (layers, experts) differ from the arguments.
- tools/layer_budget_profile.py:69 and :20: refuses when the layer count is not 48.
- tools/mtp_rt.py:27 and :72: `assert gu.shape == (NE, 2*FF, 720) and dn.shape == (NE, H, 180)`: refuses (AssertionError).
- tools/mtp_rt_any.py:181 and :236: exits when the MTP tensors are not the expected shape or only partly present.
- tools/strata_inspect.py:99-102: any non-`qwen4exp` arch is refused with "Strata runs only that model"; a `qwen4exp`
  file of another shape gets "untested" by its tensor byte sizes (not refused, not run).

Hard-coded, fails by crash (not run; read only):

- tools/pack_layer.py:40-107 (`H, FF, NE = 2560, 640, 512`, blob offsets, Qwen3.8 shard path at :38): reshapes to NE and
  H, numpy error on another shape: CRASH.
- tools/strata_pack.py:241 `n_layers = 48 if n_layers is None else n_layers`: ignores the file's `block_count`;
  :46 `SHARD2` is a Qwen3.8 path; PL.NE = 512 from pack_layer. CRASH expected on a 40-layer file (tensor lookup for
  blk.40+; not run).
- tools/mtp_rt_any.py:178-246: block index 40 is hard (`blk.40.*`). The `--layout qwen4|qfn` flag is an explicit SELECTOR
  (the user names the layout), so it is fine; a file with another block count refuses on the missing tensor.
- tools/mtp_fetch.py:36-43 and :55-67: repo `Qwen/Qwen3.8-Flash-Next` with pinned commit and hashes. NAME SELECTOR: it
  downloads only the Qwen3.8 MTP. Not an engine path.
- tools/canonical_xcheck.py:47 names the Qwen3.8 shard; :729 `--blocks` default 2048 is a test size (skip).
- tools/strata_inspect.py:31 `ARCH = "qwen4exp"`, :32 `PREVIEW_ARCHS = {"qwen35moe": ...}`, :36-45 table of Qwen3.8 files
  by name: NAME/ARCH SELECTOR (the list is for setup's known downloads).
- tools/nvfp4_verify_gguf.py:47, :54: `randrange(48)`, `randrange(512)`, `reshape(512, -1)`: verifier for Qwen3.8's NVFP4
  file. A 256-expert shape would fail the reshape or be silently mis-shaped if the total divides; not run.
- tools/quant_bound.py, tools/replay_cache_policy.py, tools/make_profile.py, tools/layer_budget_profile.py,
  tools/bench_eviction.py: rows 8, 9, 13, 14 above.
- tools/gguf_writer.py:189-208: a fixture that writes `qwen4exp` with `block_count = 8` (test only).

Offline research (ONE MODEL'S SIZE, grouped):

- tools/predictor/*.py, 36 files, 205 literal lines: `H, NL, E = 2560, 48, 512` (or `2048`) at the top of most files, fixed
  `/mnt/nvme/strata-data/traces/*.npy` paths. Not used by the server or the packer. Failure for another shape: CRASH
  (numpy shape error) or a wrong-sized result if the trace is re-cut by hand. Classed ONE MODEL'S SIZE.
- tools/qwen35/*.py (21 lines): `N_EMBD, N_LAYER = 2048, 40`, `V = 248320`: Qwen3.6's parity harness (family qwen35moe).
- tools/sysim/sysim.py (9 lines): simulator constants, 512 experts and 2560-wide flows: not an engine path.
- tools/calibrate.py: `PIPE_VALUES = (..., 6144)` is a prefill chunk size, not a model dimension. No shape literal. Skip.

## (b) serve/

The server never opens a GGUF. Family and geometry come from the config's `arch` key, which `setup.py` writes from its
own menu table (setup.py:426-440 `OWN_PATH_FAMILIES`, `"arch": "qwen35moe"` for Qwen3.6; the Flash-Next and Qwen4 entries
are in the other family table). grep for `gguf` in serve/server.py, runconfig.py and engine_switches.py finds nothing.
The engine's own geometry gate (src/core, `match_supported_geometry`, see header) is the only shape check, and it refuses
on the first differing key.

What a third model would do, end to end:

1. Installed through setup: setup has no entry for it, so no `arch` is written and the family is unknown. Not reachable
   from the menu.
2. Hand-written config with `arch: qwen4exp` (or no `arch`): the server labels it Qwen3.8-Flash-Next (rows 1-3) and applies
   Qwen3.8's sampling (row 4). The engine then loads it: a shape outside the two supported geometries is REFUSED with the
   first differing field named (`geometry_unsupported`, header comment). So the failure is clean at load, wrong in the API
   name and sampling.
3. Config with a new arch string (for example `qwen5moe`): `MODEL_CARD_SAMPLING` and `FAMILY_MODEL_NAMES` have no entry,
   so the name falls back to Flash-Next (row 2) and no card sampling is applied (`{}`). The engine decides the rest.

Other serve/ hits, classified:

- serve/engine_switches.py:95-130, 357, 108-109: Qwen3.8 / Qwen4 named only in help text. Skip (text).
- serve/engine_switches.py `applies()` (line 284): switches gated by the arch string (`deepseek41` vs others). SELECTOR,
  fine for two families; a third qwen4exp shape gets all qwen4exp switches (OK by design).
- serve/runconfig.py:47 `PARALLEL_MAX = 8`: the engine's verify-window capacity (`kVerifyMaxT`). MAXIMUM, TRUE.
- serve/server.py:3012 and :3021-3026: the layer-split error text example uses `48` ("for an even share of 48 layers").
  Text only; the value itself is not bounded here. Engine validates. ONE MODEL'S SIZE in a message.
- serve/lowrank_maint.py:118-131: passes `--model-fp` when the engine printed an identity; otherwise the log says LRC1 is
  2560 x 640 only and lowrank_fit refuses downstream (REFUSES CLEANLY, logged).
- serve/layer_maint.py: no shape constants; the layer-sens file is read by name. Skip.
- serve/prometheus.py:12 (`2560.0` histogram bucket), serve/telemetry.py:409, serve/images.py, serve/server.py:2643,
  7515: MiB, ms or pixel sizes. Skip.
- serve/server.py:156-170, 2114: token and character limits. Skip.

Model-name and arch strings used in decisions in serve/ (not tests): `qwen4exp` (server.py:8015, 8023, 8229, 8039),
`qwen35moe` (8015, 8026), `deepseek41` (engine_switches.py), `qwen3.8-flash-next` (server.py:3820, 8015, 8039).
In tests: serve/test_family_name.py and serve/test_qwen4_config.py, serve/test_q36_config.py pin the two family names
and the default; they would pass unchanged for a third shape, so they do not catch rows 1-3.

Setup side (setup.py, the menu that decides `arch`): setup.py:5877-5879 `engine_families()` falls back to `{"qwen4exp"}`
when `strata --families` fails, and the engine prints `qwen4exp qwen35moe` (sycl/src/program/generate.cpp:2723 shows the same
list). A third family needs a new menu entry and a `--families` line; neither is metadata-driven.

## (c) Ports: SYCL, HIP, Metal

### SYCL (sycl/)

- sycl/src: 60 files with literal shape lines (434 lines); sycl/include: 5 files (3 lines); sycl/probe: 5 files (10 lines).
- Shape asserts: 13 SYCL files assert `kCompiledGeometry` (qsa_prompt_attn, native_qsa_indexer, native_qsa_score,
  native_ple_postops, fused_gdn, native_gdn, qsa_prompt_attn_esimd, qsa_prompt_attn_xmx, fused_gr, verify_kernels,
  qsa_select, qsa_decode_attn, s2_expert_grouped). SYCL files that assert `kQwen4Geometry`: 0.
- CUDA reference (src/): 15 files assert `kCompiledGeometry`, 7 assert `kQwen4Geometry` (fused_gr_body.inc with two
  instances, native_ple_postops.cu, qsa_prompt_attn.cu, gdn_chunk_parity.cu, and three Qwen4 parity tests). So the CUDA
  side has both instances; the SYCL side has the Qwen3.8 instance only.
- Mirror check by counts (literal lines, CUDA .cu vs SYCL .dp.cpp): fused_gr 7 vs 65; native_router 116 vs 155;
  iq_kernels 191 vs 200; native_mmvq 58 vs 76; router_top10 18 vs 21; gr 17 vs 17; qsa 7 vs 13; qsa_prompt_attn 9 vs 9.
  The CUDA fused_gr uses a shared body with `GR_N` macros; the SYCL copy is one hard-coded instance. So: the SYCL kernels
  mirror the Qwen3.8 instance and are not a 1:1 port of the CUDA templated body.
- Generated files with shapes: sycl/src/prefill/prefill.cpp (97 literal lines) and sycl/src/program/generate.cpp (69),
  rebuilt from the real file by sycl/tools/rebuild_*.py; never hand-edit (PORT-C.md). sycl/src/core/verify.cpp (54):
  hand-merged copy. sycl/src/qwen35/q36_engine.dp.cpp (32): qwen35moe path.
- Failure for a Qwen4 load on SYCL: row 16. The header gate accepts it; SYCL kernels are compiled for 2560, so the result
  is SILENTLY WRONG or a fault, not a clean refusal. Not verified (loader gate not read).

Status (sycl/PORT-C.md, 28 Nov): option C (shared host code plus a compat layer). The engine builds and links with oneAPI
2026.2 (on the author's machine). It has not run on an Intel GPU here; the first Arc B50 run (commit 352ce51c) found three
faults, fixed after it but not re-run. setup_intel.py writes Qwen3.8 IQ3_S only. On this box: no `icpx`, no `/opt/intel`,
no Intel GPU: SYCL is not built and not used here.

### HIP (include/strata/hip_compat/, tools/hip/)

- include/strata/hip_compat/ (the path asked for): 6 headers (cublas_v2.h, cuda_fp16.h, cuda_runtime*.h, intrinsics.hpp,
  math_constants.h), 0 shape literals. These are name shims.
- The HIP build compiles the same src/kernels/cuda/*.cu through the shims (CMakeLists.txt:104-149, cmake/hip_backend.cmake).
  There are no separate HIP kernel copies, so the CUDA asserts apply to HIP. The shim directory used by CMake is
  `include/strata/platform/hip_compat/` (CMakeLists.txt:147; `strata_hip.h` has 1 literal line); cmake/hip_backend.cmake:94
  names `include/strata/hip_compat`. The two paths are different; the one in the CMake line that builds is the platform one.
- tools/hip/: no kernels. tune_hipblaslt.cpp:232-233 and tune_rocblas.cpp:112-113 list Qwen3.8 GEMM shapes
  (10240 x 2560, 320, 640, 512, 48, ...). ONE MODEL'S SIZE, performance only: a third shape would get untuned defaults
  (slower, not wrong).

### Metal (metal/)

- No file includes `geometry.hpp` and no assert references `kCompiledGeometry` (0 hits). Shape constants: metal/src 114
  lines (engine/window.cpp 90), metal/tests 149 lines (gr_parity.cpp `N = 2560, HC = 4, LR = 320`; qsa_parity.cpp
  `QH = 24, QKV = 2, QD = 256`; gdn_prompt_parity.cpp `HK = 16, HV = 48, CH = 10240`), metal/kernels 24 lines
  (gdn_prompt.metal `S = 128`, quant.metal 9).
- Metal is macOS-only (upstream's Metal engine, per PORT-C.md). It is not built on this Linux box. Failure for a third
  shape: unverified, since nothing in Metal checks the shape.

## Side files keyed by shape

| File (writer) | Header records shape? | Checked on read? | Result |
|---|---|---|---|
| LRC1 lowrank sidecar (tools/lowrank_fit.py) | No shape; implied 2560 x 640 | `read_header` returns 2560/640; `check_append` refuses other shapes (line 109) | REFUSES CLEANLY |
| LRC2 (lowrank_fit.py:308) | Yes: n_layers, n_expert, n_embd, n_ff, rank, identity | Yes, `check_append` :113-115 | OK |
| LSK1 / LSK2 layer-skips (read by lowrank_fit.py:142-170) | LSK1 none (legacy 48 x 512); LSK2 layers, experts, identity | Expert count checked (:168); layers taken from the file | Partly; LSK1 is legacy-only |
| STRP expert profile (tools/make_profile.py, layer_budget_profile.py, placement/solve.py) | Yes: version, nl, ne | solve.py checks against args (:47-48); make_profile checks against constants (:42); make_profile writes 48 layers regardless (row 8) | Writer SILENTLY WRONG; readers refuse |
| LAM1 predictor (tools/predictor/export_la_model.py) | Layers, experts, hidden; no top-k, no identity | Refuses anything but 512 x 10 (:74) | REFUSES CLEANLY |
| LAM2 (export_la_model.py, --model-fp) | Yes: layers, experts, hidden, identity | Identity keys the file name (predictor-<hex>.bin) | OK |
| RTR1 decode trace (tools/predictor/trace_reader.py) | No shape in header; u16[2560] per record | No; the caller passes H (row 12) | SILENTLY WRONG if the default is used |
| DF2P drafter pack (tools/dflash2_pack.py, dflash2_gguf_to_pack.py) | Index text: hidden, layers, heads, kv_heads, causal line | Engine checks (engine side, not read here) | Recorded; the causal line is a SELECTOR (row 10) |
| strata-pack manifest (tools/strata_pack.py) | `n_layers`, format version; experts implied 512 | `verify` checks layers from the manifest (:343-362) | Partly; 512 is not recorded |
| mtp-manifest.json / mtp-inventory (tools/mtp_fetch.py) | Tensor names and shapes from the checkpoint | Names only | Not a geometry key |
| Prompt cache sessions (serve/prompt_cache.py) | Fingerprint from exe path, model and args; engine header and K/V shapes | Engine checks each restored file (per prompt_cache.py doc) | Engine side, not read here |
| Learned profile / atlas (engine files, serve/layer_maint.py) | Not read in this scope | n/a | Not checked |

Answer to the brief: the shape is recorded in LRC2, LAM2, STRP and the DF2P index, and it is checked by the readers in
tools/. The gaps are the writers with fixed constants (make_profile.py, trace_reader's default) and RTR1, which records no
shape at all.

## What I could not check

- The engine's C++ loader gate on each backend (src/core load path, sycl/src loader, the Metal loader). Only the header
  `geometry.hpp` and `src/core/load_main.cpp` (the `--geometry qwen38|qwen4` test tool) were read. Row 16 and row 17 depend on
  this.
- Engine-side readers of STRP, DF2P, LAM, RTR1, profile-learned.bin, prompt-cache files. Only the writers and the Python
  readers were read.
- Behaviour of numpy reshapes and of the predictor scripts: inferred from the code, nothing was run.
- All 204 tools hits and 46 serve hits line by line: the geometry-bearing ones were classified; the rest by grep reading.
- The full setup.py menu (only `OWN_PATH_FAMILIES` and `engine_families` were read).
- The SYCL and Metal kernel mirrors were compared by literal counts and by the presence of asserts, not by diff.
- The serve/ test suite was not run (read only).
