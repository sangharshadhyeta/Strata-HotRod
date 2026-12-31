# Donor return maps: refit and tests (29-30 Dec)

Scripts as run on the development PC (absolute paths inside). Data and maps are not in git: maps in
`/home/Projects/qdh-m2m/refit/` (next-word) and `.../refit/think/` (reply text). 8095 serves the OLD maps
(`8095-control/share/`); neither new set is installed.

## Results
- `fit.py` (next word, mostly pasted user text): held-out loss 3.42 -> 1.23 (looping), 3.49 -> 2.32 (normal), but the
  gain was on user-turn text. On Qwen's own thinking: forced pick 0.632 vs 0.612 off, share rule 0.587.
  d103 (answer 92): share rule said 88; forced pick gave no answer in 20k tokens. Old maps: 92 in five saved runs.
- `fit_think.py` (reply words of correct answers, layer 14, from the old map): reply-word loss 0.693 -> 0.479 on 16 replies.
  Kept-aside MMLU-Pro questions, 75 pairs: old maps 69 right, new 68 with three loops to the 20k limit.
- End-of-text guesses mid-text happen only in user-turn/template text; upstream llama.cpp does the same (not our loader).

## Full 125-question run (30 Dec, expert-donor build; the run was stopped at 93 of 125 for the new map)
| questions | arm | right | replies to the 20k limit |
|---|---|---|---|
| 125 | plain Qwen (donor off) | 115 | 2 |
| 125 | old maps | 110 | 2 |
| same 93 | plain / old / new | 88 / 85 / 87 | 0 / 0 / 3 |

No gain from the donor on these questions. They were all answered correctly by Qwen3.8 before (little headroom), one run
each. `questions/run_full.sh` and `score_full.py` run and score it. Speeds that day were low because the GPU's root port
had its PCIe target speed set to 2.5 GT/s (fixed with setpci; not part of this repo).

## Open
- A test with headroom (questions plain Qwen often gets wrong): not done.
- Layer 18 added nothing in the next-word fit. Only layers 14 and 18 are fitted; 40 layers on hold.
- A score on the final answer only (not on matching words) was proposed, not built.
