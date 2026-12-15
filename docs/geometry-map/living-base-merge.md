# living-base: merge record

Branch `living-base` (worktree `/home/Projects/hotrod/Strata-living-base`) = `qdh-controller` + `hotrod/main` + `hotrod/living-model`.

## Tips

| Ref | Commit |
|---|---|
| hotrod/main | 6465839f3 |
| hotrod/living-model | 2011fba10 |
| qdh-controller (base of this branch) | 550f8a5a8 |
| living-model-q4 (contained in qdh-controller) | 6d09e2be9 |
| living-base after merge 1 (hotrod/main) | fe6ed245d |
| living-base after merge 2 (hotrod/living-model) and tip | d4417385a |

Ahead/behind at start: qdh-controller was 54 ahead of hotrod/main and 53 behind it (merge base 908459c28). It was 23 commits behind hotrod/living-model's line and 30 ahead of its merge base 1fa311553.

## Merge 1: hotrod/main (commit fe6ed245d)

Conflicted files: 1. Hunks: 14.

| File | Hunks | Resolution |
|---|---|---|
| README.md | 14 | Taken whole from main (`git checkout --theirs`). The qdh-controller README is the QDH architecture proposal (rev 0.6, Phase 2 revised). It is kept verbatim at `docs/qdh-proposals/README-qdh-0.6.md`, so no text is lost. Nothing from the qdh README is in the top-level README any more. |

Unsure hunks: all 14 README hunks were resolved to main as a whole file. I did not reconcile them line by line. The header/pitch block, the QDH title and intro block, the "Part I" and principles sections, and the Qwen4 / install sections all conflicted, and each was resolved to main's text. Anyone who wants QDH text in the public README must re-add it deliberately from the saved copy.

Auto-merged (both sides changed, no conflict): `include/strata/core/weights.hpp`, `serve/engine_switches.py`, `serve/server.py`, `src/prefill/prefill.cpp`, `src/program/generate.cpp`. Main's side was not overridden anywhere else; the living/QDH hooks in these files survived the automatic merge.

Files resolved to main's side by default: README.md only (its conflicts). Every other path in main's authoritative set (src/, include/, serve/, setup.py, tools/test_setup_*.py, CMakeLists.txt) merged automatically with no conflict; where both sides changed a file, the auto-merged result was kept.

## Merge 2: hotrod/living-model (commit d4417385a)

Conflicted files: 0 (clean automatic merge). Files changed by this merge: 3, all docs.

| File | Resolution |
|---|---|
| docs/STATUS-qdh-pipeline.md | added (living-model only) |
| docs/METHOD-qdh-phase2.md | living-model version. Its last commit is 83a0ef7f4 (14 Dec 02:30) vs qdh side f7513a6f8 (14 Dec 01:58), so living-model is newer. |
| docs/PLAN-qdh-phase2.md | living-model version. Its last commit is 77383057d (14 Dec 05:04) vs qdh side at the merge base 1fa311553 (01:59), so living-model is newer. |

No C++ or Python file changed by this merge, so no duplicate-definition check applies to it.

## Duplicate-definition checks

- `src/kernels/cuda/native_router.cu`: `static .* la_flush_waits(` occurs once. The earlier duplicate is not present.
- Shared C++ files (`include/strata/core/weights.hpp`, `src/prefill/prefill.cpp`, `src/program/generate.cpp`): exact-signature scan found one repeat, `void release() {` in prefill.cpp at lines 1068 and 1183. These are methods of two different structs (`PinnedUpload` starting at line 1041, and `LoopRec` starting at line 1173), so they are not duplicates. The `loop` name hits in generate.cpp are `void loop()` at line 2426 and `void loop(size_t k)` at line 2594, which sit in different classes (`CheckpointPool` spans 2507-2549, so 2594 is in `StageThreads`); the `on_device` hit is a variable, not a function.

## Overlap with other local branches

Files each branch changed since its merge base with qdh-controller, intersected with files qdh-controller changed since that same base. No branch was built or modified.

| Branch | Tip | Commits not on qdh-controller | Merge base | Overlapping files |
|---|---|---|---|---|
| qdh-stage | 3ed93d0fd | 73 | 1fa311553 | CMakeLists.txt, serve/engine_switches.py, serve/server.py, src/prefill/prefill.cpp, src/program/generate.cpp, tools/predictor/test_trace_reader.py, tools/predictor/trace_reader.py |
| rt-bwd | d34d871ed | 6 | 3b760898b | docs/qdh-proposals/router_backward_notes.md |
| rt-spsa | eca653a90 | 5 | 3b760898b | docs/qdh-proposals/router_backward_notes.md |
| rt-attn | b70c598a7 | 5 | 3b760898b | docs/qdh-proposals/router_backward_notes.md |
| geo-rco | 312384077 | 18 | 908459c28 | include/strata/core/weights.hpp, README.md, serve/engine_switches.py, serve/server.py, src/prefill/prefill.cpp, src/program/generate.cpp |

Note: the geo-rco overlap on README.md is the same file that was resolved to main's side above. Any geo-rco merge into living-base will conflict there.

## Syntax checks (no engine build, no GPU, port 8095 untouched)

- `python3 -m py_compile` on the 19 .py files changed between 550f8a5a8 and living-base HEAD (serve/engine_switches.py, serve/server.py, serve/test_port.py, setup.py, tools/iq_fixture.py, tools/mtp_rt_any.py, tools/test_mtp_rt_any.py, tools/test_setup_*.py): all OK.
- `git diff --check 550f8a5a8 HEAD`: 6 hits, all trailing whitespace in `docs/qdh-proposals/README-qdh-0.6.md` (verbatim copy; markdown hard line breaks). Left as is.
- `tools.test_setup_golden tools.test_setup_nomtp tools.test_setup_visionhash` with `/home/Projects/hotrod/Strata/.venv/bin/python`: 16 tests, OK.
