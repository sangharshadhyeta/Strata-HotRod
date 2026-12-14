# QDH pipeline stages - status

*Kept by the pipeline lead (an Opus session started by the owner's main session, 14 Dec 2026). Every number here was
read by the lead from a run's own output; anything not run says so.*

## 0. Standing instructions from the owner (relayed 14 Dec, take precedence)

1. **Any two models of the Qwen Next family, either role.** Every stage, tool and engine path is model agnostic: sizes,
   layer counts, expert counts, top-k, widths, tensor names and the layer pattern are read from the model files and
   metadata at run time; no model names, no literal sizes, no assumption about which model is larger or which is the
   host. The same commands work with the two models exchanged and with a third model of the family with no new code.
   "Runs with the roles exchanged" is part of each stage's definition of working: each stage is either run once with
   host and donor swapped, or the blocking line is named and fixed. Family differences (a draft-head block counted in
   block_count, a different number of residual streams, top-k, expert FFN width, per-role shards) are handled by shape
   and metadata. Each stage below carries a line "agnostic: yes / no - what blocks it".
2. **Haiku agents do the hands-on work.** Code, tools, test scripts, measurements and documentation edits (beyond this
   file) are done by Haiku subagents (model haiku, effort medium, own worktree and branch, no build, no 8095, no push).
   The lead reads, plans, writes briefs, reviews every diff (inputs traced to their real source) before any build or
   test, runs the build and the 8095 gate, reads the answers, merges and keeps this file.

## 1. Plan and order

| # | Stage (METHOD "works" table) | Branch / worktree | Order |
| --- | --- | --- | --- |
| 1 | Record both models | `qdh-record` / `Strata-qdh-rec` (script + pairing check) | first: everything downstream is row-limited |
| 2 | Pair layers, fit maps (+ return map fitted on expert OUTPUTS) | `qdh-fit` / `Strata-qdh-fit` (on `qdh-probe`) | tools now, run after 1 |
| 3 | Load donor experts + the row: gaps (a)-(e), roles swappable | `qdh-row2` / `Strata-qdh-row2` (on `qdh-row-device`) | in parallel with 1-2 |
| 4 | Probe: what the donor adds (span measurement) | `qdh-fit` (same tools) | after 2 |
| 5 | Learn: `subfit_fit` build + merge `qdh-unlock-tools`; idle exact pass (opt-in) | `qdh-unlock-tools`; `qdh-harm-idle` | after the first three agents |
| 6 | Evaluate: panel as an extension of `tools/research_run.py`, harder items, 3 legs | `qdh-panel` / `Strata-qdh-panel` | in parallel |

Decisions taken by the lead (reasons):
- **Recording of decode text.** A decode window with drafts holds rows of rejected drafts, and the two models generate
  different text, so decode rows of one model have no partner in the other. The recording therefore (i) lets each model
  generate answers (its own decode text, trace on, kept as the decode-path check), then (ii) replays the same
  conversations - prompt + the generated answers in the assistant turn - through BOTH models as prompts, every token
  recorded by the existing `STRATA_ROUTER_TRACE_PREFILL`. Same text in both = rows pair token for token. The host's
  decode rows of (i) against its replay rows of (ii) on the same tokens measure whether prompt-path states stand in for
  decode states.
- **Raw-score check for "weight 0 = unset".** The existing teacher-forced scorer `STRATA_LOGPOS` (`tools/quant_quality.py
  run`), which reads every token through the decode windows: unset twice (noise floor) and weight 0 once, same text.
- Offline jobs need >= 6000 MB available; with 8095 serving the box shows about 4.3-4.6 GB available (14 Dec 22:00).
  Heavy fits therefore run inside a test window (8095 stopped by the test script, restored at its end), capped.

## 2. Per stage

### 1. Record - not started
### 2. Pair and fit - tools exist (align.py, expert_probe.py on `qdh-probe`); row-limited (align2); output map missing
### 3. Donor experts + row - M4/M5 drafts on `qdh-engine-m1` / `qdh-row-device`; gaps (a)-(e) open
### 4. Probe span - code on `qdh-probe`, no numbers
### 5. Learn - `qdh-unlock-tools` (41 py tests pass, subfit_fit never compiled); harm-idle = notes only
### 6. Evaluate - 80-item panel outside the tree; too easy; runner not in research_run.py

## 3. Merges

(none yet)

## 4. Open questions for the owner

(none yet)
