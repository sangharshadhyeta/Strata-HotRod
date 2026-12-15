# Trial merge: main (af4971b06) with qwen4-load (e7de63f2f)

Worktree: /home/Projects/Strata-geo-main, branch main-q4. The trial was run with `git merge --no-commit --no-ff e7de63f2f`, recorded, and aborted. The worktree is clean at af4971b06 (`git merge --abort` exit 0, no MERGE_HEAD, `git status --porcelain` empty). No build, no GPU, no server, no push.

## 1. Earlier dry runs

- `/root/.claude/jobs/743230e4/tmp/merge-dryrun-msg.txt` (13 Dec): "DRY RUN: merge qwen4-load into main (not for push)". It merged q4-local (dc60a0292) into a branch `merge-dryrun` (main a1029daca). Conflicts were resolved toward qwen4-load (shape-generic), except `serve/engine_switches.py` (main's longer STRATA_LOOP_SKIP text kept) and `README.md` (main's kept). It records no conflict count. The branch `merge-dryrun` is at 60c6d372a (13 Dec, README commit). dc60a0292 is an ancestor of e7de63f2f now. This is an older pair of commits, so it is only a precedent for the resolution choices.
- `/root/.claude/jobs/743230e4/tmp/merge_probe.sh`, `merge_probe2.sh`, `up_dryrun.sh`, `ds_port_dry.sh`, `edge0_merge2.sh`: dry runs of other branches (v0.2.18, hotrod-adapter, edge0, DeepSeek). Not this merge.
- Docs (`Strata-q4/docs`, `Strata-geo-main/docs`, `Strata-q4/*.md`): no note of a dry run of this merge. The hits for "dry" / "conflict" are unrelated, except precedents in `Strata-q4/docs/INTEL.md` (the 0.1.33 and other upstream merges, with conflict counts and resolutions).

## 2. Counts and main's own commits

- Merge-base: cb4e6235a (2026-12-12).
- `git rev-list --count af4971b06..e7de63f2f` = 160 (commits only on qwen4-load).
- `git rev-list --count e7de63f2f..af4971b06` = 19 (commits only on main, listed below).

`git cherry` (patch-id) was used to check each main commit against qwen4-load. "patch-equal" means the same patch exists on qwen4-load under another hash. "subject" means a commit with the same subject exists but its patch differs.

| main commit | what it is | already in qwen4-load? |
|---|---|---|
| 2f16542dd (12 Dec) | batch start fits a small card: slots shrink first, then the cache; saved slot choice; segmented layer-major for plain D when RAM is short (4 files, +253/-13) | No. No subject match. Related segmented layer-major code exists on qwen4-load, not compared line by line. |
| 11a017f83 (12 Dec) | merge of qwen-own into qwen-own-next; its second parent is 2f16542dd | No. Its content is 2f16542dd. |
| f24a355fa (13 Dec) | Qwen4 corruption fix in verify windows: CPU expert rows at the model's own width (`Hin`) | Yes, same change as c811e1ae3 on qwen4-load. The auto-merge produces one `Hin` declaration. |
| 3794ab796 (13 Dec) | expert_hit_run refuses a native pack | Yes, patch-equal. |
| 49ac50bda (13 Dec) | expert_source: one named expert capacity (kMaxExperts), bounds checks | Yes as 5af621676 (patch-equal), and qwen4-load then changed it further (runtime `g_skip_ne`). Main's copy is the older form. |
| 9ba2c80a1 (13 Dec) | About page: dial default label | Yes, patch-equal. |
| a8f631493 (13 Dec) | VRAM safety line as a setting (`--vram-safe-mib`, `STRATA_VRAM_SAFE_MIB`) | Subject match 4ec3a7420, diverged patch. Same feature, different code. |
| 514696f16 (13 Dec) | README: commands and defaults checked against the code | No (docs). |
| 5d73b5eaa (13 Dec) | README: pointer to the qwen4-load branch | No (docs). |
| 165fbed65 (13 Dec) | look-ahead parks itself when nothing reads its picks | Subject match bbec69794, diverged patch. |
| 1ce223990 (13 Dec) | look-ahead park counts the learner only when allocated | Yes, patch-equal. |
| e22ea6d70 (13 Dec) | mode by fit: RAM arena or tiered mode | Yes, patch-equal. |
| 53431d237 (13 Dec) | gate idle features (look-ahead parks, promotions skipped) | Yes, patch-equal (a68ae9704 on qwen4-load, equal patch). |
| d380a157b (13 Dec) | alloc: no learner / PCIe staging buffers when unused (port of c2635b1e0) | The source commit c2635b1e0 is on qwen4-load. Main holds a hand port. |
| 075b3326b (13 Dec) | LAL1 keyed to the model; legacy v1-4 import (port of c80205568 + 3cbae4b48) | Sources on qwen4-load. Main holds a hand port. |
| 8aa983d5c (13 Dec) | confident read-ahead rule and look-ahead timing (port of 67f12337c + ad94819fc) | Sources on qwen4-load. Main holds a hand port. |
| a1029daca (13 Dec) | stand-in-rank read-ahead from spare drive capacity (port of 87fdd243b + 5b6b0ba1f) | Sources on qwen4-load. Main holds a hand port. |
| af5c7bf1c (12 Dec) | loop-auto no longer switches pass-choice buttons on; docs | Subject match 5e635ca98, diverged patch. |
| af4971b06 (14 Dec) | README top line | No (docs). |

Summary: 7 patch-equal, 3 subject matches with diverged patches, 4 hand ports of qwen4-load commits, 2 commits plus a merge with no counterpart (2f16542dd and 11a017f83), and 3 docs-only commits with no counterpart (514696f16, 5d73b5eaa, af4971b06). The 4 hand ports are the same look-ahead features on main, so they duplicate what qwen4-load has.

## 3. Trial merge

`git merge --no-commit --no-ff e7de63f2f`: exit 1. `git status --porcelain` shows 9 unmerged files (all UU), 51 conflict hunks in total. No conflicts in tests/, tools/ or other directories.

| group | file | hunks | nature of each conflict |
|---|---|---|---|
| docs/README | README.md | 7 | Two different product pages: main's Qwen3.8 page (with the pointers to qwen4 and ds-v41) against qwen4-load's Qwen4 page (headline, figures, setup, the Qwen4 section). Text choice; no code. |
| serve/ | serve/engine_switches.py | 2 | (1) Additive: qwen4-load adds switches STRATA_LA_TIMING, STRATA_LA_GEMV_Q8, STRATA_LA_SCORE_ON_TRAIN, STRATA_LA_LEARN_NEXT beside main's list. (2) Text: STRATA_LOOP_SKIP description, main's long version against qwen4-load's short one. Keep both switch lists; keep main's text (as the 13 Dec dry run did). |
| include/ | include/strata/core/expert_source.hpp | 4 | Additive declarations at the same place: LA_NEED API (`expert_pred_need_*`, `PredNeedReason`), `la_conf_would_open`, the promote-to-VRAM API (`VramClaim`, `la_claim_*`, `la_vram_*`), the member fields. Keep both sets. |
| include/ | include/strata/core/verify.hpp | 2 | (1) Additive stats fields for LA_NEED and LA_TIMING. (2) Constants: `kStageN` 16 vs 22 and `kStagePerLayer` 18 vs 24. These are counts of stage ids, so recompute them from the final id list; not a choice. |
| include/ | include/strata/kernels/native_router.hpp | 1 | Additive: qwen4-load declares `la_learn_model()` and `la_learn_shape_ok()`. Comment text differs (LAL1 v5/v6 against LAL1). Keep e7's declarations. |
| src/core | src/core/expert_source.cpp | 11 | (1) Additive: claim arrays allocated when promote-to-VRAM is on (hunk 1, 9). (2) Additive: `la_conf_would_open` (2). (3) Same feature, qwen4-load adds a bounds check on the landed table (`route_landed_size`) (3). (4-6) Same feature, the LSK1 skip table: main has a fixed `kMaxExperts = 512` and writes 512 columns; qwen4-load uses a runtime `g_skip_ne`. For 512 experts the bytes are the same, so keep qwen4-load's runtime version and check main's file bytes. (7-8, 10-11) Constant vs geometry: main's `kGpuPredTopK = 10` against qwen4-load's `d.gpu_pred_k`. Keep `d.gpu_pred_k` with the default 10 for the 512 x 10 model. |
| src/core | src/core/verify.cpp | 6 | (1) Additive: stage ids for LA_TIMING. (2) Additive: `la_gemv_q8_env`. (3) Comment text on the 512 x 10 learner shape. (4) Gate: main requires `g.n_expert == 512`, qwen4-load drops it and relies on `la_learn_alloc` refusing other shapes. This is one code path, and for the 512-expert model the result is the same. (5) Additive: LA_TIMING stats. (6) Additive: `la_need_before_launch` beside `la_learn_before_launch`; both must be called. |
| src/kernels/cuda | src/kernels/cuda/native_router.cu | 8 | (1) Additive: `route_pred_need_set` (LA_NEED words on the stream). (2-3) Additive: `g_landed_n` and `route_landed_size`. (4) Constant vs geometry: main's `kLaE = 512`, `kLaK = 10` against qwen4-load's per-instance `s.NE`, `s.K`. Keep per-instance values with the 512 x 10 defaults. (5-8) Same feature, the LAL1 file format: main writes v5 with the fingerprint and reads 512 x 10 only; qwen4-load writes v5/v6 (v6 is a loop) and refuses other shapes, and imports v1-4 only for 512 x 10. The on-disk layout must be checked byte for byte against the existing 48-layer LAL1 files. |
| src/program | src/program/generate.cpp | 10 | (1-2) Same feature, two mechanisms for the VRAM reserve: main's VRAM safety line (`g_vram_safe_mib`, a setting, default 512 MiB) against qwen4-load's learned reserve (`g_vram_base_mib`, `g_vram_min_free_mib`, persisted to vram-reserve.json). Both must stay: the setting is the floor, the learned value adds to it. Help text merged. (3) Additive: learned profile keyed to the model, `g_profile_stale`. (4) Constant vs geometry: `g_model_key` built from the dims. (5-6) Same file, two key schemes: vram-reserve.json is read with main's keys (`vram_reserve_key`) and with qwen4-load's (`key + " used"`, `" minfree"`). Must be one schema, or main's file is misread. (7) Same call, comment text. (8) Warning text and the reserve suggestion: main uses `o.vram_reserve_mib`, qwen4-load uses `g_vram_base_mib`. Values differ, so check main's printed figure is unchanged. (9-10) Additive: LA_TIMING and landed-table skip prints. |

Hunks by group: docs/README 7, serve/ 2, include/ 7, src/ 35 (expert_source.cpp 11, verify.cpp 6, native_router.cu 8, generate.cpp 10), tests/ 0, tools/ 0, other 0. Total 51.

Also checked in the working tree (auto-merged, not conflicted): the `Hin` fix (f24a355fa and c811e1ae3) is one declaration; the native-pack refusal in expert_hit_run is present once.

## 4. Judgment

Mechanically this is a merge: 9 files, 51 hunks, no conflicts in tests or tools. About 20 hunks are additive (both sides add new code at the same place), and about 10 are constants or formats that change between the two sides.

But about 12 hunks are not keep-both. Main carries four hand ports of look-ahead commits that qwen4-load already has as originals, and main's VRAM safety line and qwen4-load's learned reserve implement the same reserve. The LAL1 file format, the skip table, the vram-reserve.json key schema and the gpu_pred_k / kLaE constants each exist in two forms. A keep-both resolution would therefore duplicate learners and keep two reserve schemes. Each of those has to be decided per feature, which is the port part.

Recommendation: a merge, resolved so that qwen4-load's code is the single code path for the shared look-ahead, learner, skip-table and VRAM-reserve mechanisms, and main's constants become its defaults. Then re-apply the main-only pieces on top: 2f16542dd (batch start), the VRAM safety line as the floor in the reserve (a8f631493 against 4ec3a7420), the two README pages, and the four main hand ports, dropped where qwen4-load's originals cover them. This does not need a port of all 160 qwen4-load commits; a port would lose the history and the merge shows exactly which hunks differ.

Owner's rules, checked against this plan:
- No feature lost: each conflict above lists the features on both sides; the resolution keeps both sets (switches, API, stats, reserve floor and learned part).
- Main's 48-layer behaviour bit for bit: the constants to preserve are kLaE/kLaK = 512/10, kGpuPredTopK = 10, kMaxExperts = 512 (LSK1 column count), the 512-expert gate, the default VRAM safety line 512 MiB, and the LAL1 and vram-reserve.json formats main writes. Each needs a before/after check on the main build, which this trial did not do (no build allowed).
- One code path: the 512 x 10 special cases in main (kLaE, the `n_expert == 512` gate, the legacy 512-only import) should become the per-instance path with 512 x 10 as the default, not a second branch.

Open items before a real merge: (a) decide the vram-reserve.json key schema; (b) confirm LAL1 files written by main load under qwen4-load's reader and the reverse; (c) confirm the LSK1 bytes for 512 experts are unchanged; (d) recheck the recompute of kStageN and kStagePerLayer.

## 5. Recorded state

- Merge aborted, worktree clean at af4971b06 on main-q4, no MERGE_HEAD.
- Nothing committed, pushed, built or run.
