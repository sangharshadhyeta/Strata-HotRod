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

## Open
- Plain Qwen (donor off) against the donor on the same questions: `questions/plain.sh` (does the donor help at all?).
- Layer 18 added nothing in the next-word fit. Only layers 14 and 18 are fitted; 40 layers on hold.
- A score on the final answer only (not on matching words) was proposed, not built.
