# Merge resolution: qwen4-load into main-q4

Candidate merge commit: 4148d57e2 on branch main-q4 (parents af4971b06 = main, 2ff37ed3e = qwen4-load).
Trial analysis followed: `docs/geometry-map/main-q4-merge-trial.md` (geo-stage). The trial used e7de63f2f; the current qwen4-load tip is 2ff37ed3e (an ancestor-descendant of it, 171 commits past af4971b06, 9 conflicting files, 51 hunks, the same counts as the trial).

Sides: O = main (af4971b06), T = qwen4-load. "T" means the qwen4-load text was taken; "O" means main's text was taken; "both" means both kept.

Status: no build, no run, no GPU, no server, no push. Checks done: no conflict markers left; brace balance (net count per file) equal to the sides; `py_compile` of serve/engine_switches.py OK; `python -m serve.test_settings` (the covering test, 33 tests) OK; duplicate switch names none; identifiers used are declared once (grep).

## Per file

| file | hunks | decision |
|---|---|---|
| README.md | 7 | both (main lines first, then qwen4-load sections). Hand pass still needed: the "Also:" lines and the self-referencing qwen4-load pointer. |
| serve/engine_switches.py | 2 | 1: T rows (LA_TIMING, GEMV_Q8, SCORE_ON_TRAIN, LEARN_NEXT); O's older STRATA_LA_TIMING row removed (one row left, T's text). 2: O text for STRATA_LOOP_SKIP (longer), uncertain. |
| include/strata/core/expert_source.hpp | 4 | T (4 hunks): LA_NEED API, la_sr_bounds_skips, la_conf_would_open, VRAM claim API, la_sr comment text. |
| include/strata/core/verify.hpp | 2 | T: LaCost fields; kStageN 22 / kStagePerLayer 24 (matches the id list in verify.cpp). |
| include/strata/kernels/native_router.hpp | 1 | T: la_learn_model(), la_learn_shape_ok(), route_landed_size(). |
| src/core/expert_source.cpp | 11 | T (all): claim arrays, la_conf_would_open, bounds check on the landed table, runtime g_skip_ne for LSK columns (default 512), d.gpu_pred_k instead of kGpuPredTopK, LSK2 writer with identity. |
| src/core/verify.cpp | 6 | T (all): LA_TIMING stage ids, la_gemv_q8_env, LA_TIMING and LA_NEED stats, la_need_before_launch, n_expert == 512 gate dropped. |
| src/kernels/cuda/native_router.cu | 8 | T (all): route_pred_need_set, landed size, per-instance NE/K in place of kLaE/kLaK, LAL1 writer and reader with the identity (same 8-word header). |
| src/program/generate.cpp | 10 | T (all): closed-loop VRAM reserve (vram_reserve_rules.hpp), g_vram_safe_mib as the setting (one parse), learned profile keyed to the model, g_model_key, LA_TIMING and LA_NEED prints, la_sr_bounds_skips print. |

Totals: 51 hunks (README 7, serve 2, include 7, src 35). Each hunk's text was read; the resolution was the whole side per hunk except the README and the STRATA_LOOP_SKIP text.

## Decisions by feature

- Look-ahead learner (LAL1, keyed to the model): T. The header words are the same as O's, so a 512x10 v5 file is byte-identical. v1-4 import now needs the identity (O imported them for 512x10 without it).
- Skip table (LSK): T. Runtime column count, default 512 (same bytes). The writer is LSK2 with the identity (see "Not sure" below).
- Per-expert shape constants (kLaE/kLaK, kGpuPredTopK, the n_expert == 512 gate): replaced by per-instance values. The 512x10 default is unchanged.
- Stage timers: T (ids 16-21 added, kStageN 22).
- LA_NEED, LA_TIMING, LA_GEMV_Q8, LA_SCORE_ON_TRAIN, LA_LEARN_NEXT: T (both sides' switches kept, with the duplicate row removed).
- Stand-in-rank read-ahead (la_sr): T. The comment is T's newer text; API is the same on both sides.
- VRAM reserve: T. One schema (qwen4-load's: "<key>", "<key> used", "<key> minfree", "<key> wincost"-style seeds). The setting (--vram-safe-mib / STRATA_VRAM_SAFE_MIB) is kept as the safe line; qwen4-load already carried the same setting. O's vram_reserve_key (no model dims) is replaced: a main file written with O's keys is still read (the base key is the same value).
- Learned profile (profile-learned.bin, g_profile_stale): T (new on this side).
- README: both.

## Not sure (file:line)

- src/program/generate.cpp: the VRAM warning and reserve arithmetic now go through the closed loop (T). The printed "next start reserves" figure is new; O printed `o.vram_reserve_mib + ...`. For QFN the value differs. Check in the owner's test.
- src/core/expert_source.cpp:6717-6718 (LSK writer): LSK2 with identity, gated on `learned_identity().known` (was: LSK1 always). A QFN run now writes a different layer-skips.bin. tools/lowrank_fit.py reads both magics.
- src/core/expert_source.cpp: `lookahead_promote_vram_on()` default is ON (T's default). Main did not have it. It acts only when an expert is in RAM and a swap round has a slot; QFN's bit-for-bit result is not known.
- src/core/verify.cpp: `n_expert == 512` gate dropped (la_learn_alloc now refuses other shapes). For QFN the result is the same.
- serve/engine_switches.py: STRATA_LOOP_SKIP text is O's (longer). The behaviour text may differ from T's code; both sides carry the same switch.
- README.md: duplicated paragraphs (see above) need an editorial pass.

## Open items

- Build (not done): every file above needs a compile. Not claimed to build.
- QFN bit-for-bit (owner's scorer): the items above under "Not sure" are the places it can change.
- The trial's open items: (a) vram-reserve.json key schema: done (T's schema). (b) LAL1 files both ways: header words match; a reader test was not run. (c) LSK1 bytes for 512 experts: the columns and magic changed to LSK2 for new writes (see above). (d) kStageN/kStagePerLayer: recounted from the id list (22, 24).
