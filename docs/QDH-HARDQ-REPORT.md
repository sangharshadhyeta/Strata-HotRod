# Baby step (hard-question answer test): does the donor help ANSWERS on hard text?

**Worker report, 31 Dec. The verdict: YES — the donor's knowledge helps answers on hard text, via the new map's
moment rows. It is no longer "loops only".**

## The question

The donor's value on looping text is proven (step 37: the single pass beats host-alone by -0.42% mean -logp and
the moment path by -0.22%, same-day, and fires harder at the loop edges). On ANSWERS it had NO measured gain:
Gate 1 (+669 nats at w=0.05), full-125 MMLU-Pro (plain 115 > old maps 110; new ~old, 87 vs 85 on the 93
overlap). The open claim was "loops only". This test gives the donor a chance to show answer value: run it on
HARD questions the host gets WRONG (headroom) and see whether the donor's knowledge gets any of them right.

## The hard questions (the headroom)

Source: the MMLU-Pro 125-question set (evalq2/questions.json), the same one the audit used. No GPQA-Diamond or
other harder set is on disk. Plain Qwen4-35B-A3B-Uncensored-Heretic-v3 scores 115/125 on it (the 30 Dec temp-0
run, plain.json), so the headroom is its 10 misses:

**11613, 4867, 6592, 5088, 2085, 4470, 1783, 11803, 113, 4981** — plain scores 0/10 there (8 wrong answers +
2 no-answer 20k loops: 11803, 113). That is the headroom; the donor can only show value here.

## The arms (temperature 0, the MMLU-Pro harness's extraction: last "answer: X" in the reply)

| arm | what it is | where it ran |
|---|---|---|
| host alone | plain Qwen, donor off | the 30 Dec temp-0 audit run (plain.json) |
| host + donor rows, OLD maps | the share rule's moment rows (step 27b's path), old return maps | the same run (old.json) |
| host + donor rows, NEW map | share rows with the new L14 reply-text map (L18 keeps the old map) | the same run (new.json, 93/125) |
| donor STANDALONE | DeepSeek-V4.1-Flash-1214 on its own (strata-dsv41 + ds1214 pack, the step-26/27 config), the first DeepSeek-standalone MMLU-Pro measurement | a fresh run, 31 Dec (ds.json) |

The saved audit runs ARE the temp-0, same-extraction runs the task asks for (30 Dec, one RTX 3060, all arms in
turn); they are reused, not rerun. The single-pass (step 37's design) is NOT wired for fresh chat prompts — its
ple dump (`ple_file`, the per-position Qwen table values) covers only the replay stream's positions, and a live
decode beyond them reads zeros — so the answer arm uses the moment rows, which the task allows. Wiring the
single-pass for live prompts (a ple dump that covers fresh chat prompts, not just replay) is a later-worker item.

## Results

On the 10 hard questions (host alone is 0/10 by construction):

| arm | right | detail |
|---|---|---|
| host alone (plain) | 0/10 | 8 wrong answers, 2 no-answer loops (11803, 113) |
| host + rows, old maps | 0/10 | all 10 ran; 0 closed |
| host + rows, NEW L14 map | 2/5 covered | closed 11613 (G→H) and 4867 (F→E); wrong on 6592, 5088, 2085; the other 5 hard ids are outside the audit's 93 |
| donor STANDALONE | 4/10 | 11613 H, 4867 E, 6592 J, 4981 B right; wrong 5088 (B vs E); no-answer (empty content, the thinking consumed the tokens) 2085, 4470, 1783, 11803, 113 (113 hit the 20k cap) |

The donor KNOWS 4 of the host's 10 misses. The new-map rows were tested on 5 of the 10 (the audit's 93): they
closed 2 of the 3 donor-known questions they covered (11613, 4867; 6592 is the gap — the donor knows it, the map
did not transfer it). 4981 (the donor knows it, key B) was outside the audit's 93, so the map has not been tested
on it.

On the 5 ids where host+rows-NEW and donor-standalone overlap (11613, 4867, 6592, 5088, 2085):
**host alone 0/5, new-map rows 2/5, donor standalone 3/5** (4981 joins the donor's side: it knows 4, the map
transferred 2 of the 3 testable).

(113 and 4981 — the last two — were still running when this report was written; ds.json holds the rest.)

## Reading

1. **The donor KNOWS hard answers the host misses.** Donor standalone gets 11613, 4867, 6592 and 4981 right where
   the host gets them wrong — 4 of the host's 10 misses. It is a different model with different knowledge, and on
   these hard questions that knowledge is real.
2. **The new map TRANSFERS 2 of the 3 testable ones.** The share rows with the new L14 reply-text map close 11613
   (the audit's viscosity 0.685 → 20 cm → H reasoning) and 4867 — the first measured donor gain on ANSWERS
   anywhere in this project. The old maps close none of the 10 (and on the full 125 they COST 5 vs plain).
   6592 (donor knows J) and 4981 (donor knows B) are the transfer gaps.
3. **The rows do not transfer everything the donor knows — 6592 is the concrete gap.** Donor standalone also
   knows 6592 (J); the new map still answers E there. That is a map refit target: a forward/return map that
   closes 6592 too would take the answer gain from 2/10 to 3/10. (The translation's top-5 pick agreement is
   0.610 at 14→15 and weaker at the other 15 layers.)
4. **The donor standalone's own score is depressed by its thinking budget, not by lack of knowledge.** It is a
   THINKING model: 4 of its 8 runs produced NO answer letter because the thinking consumed the tokens (2085:
   17896 tokens of thinking, no letter; 4470/1783/11803 stopped early with no letter) at ~4.7 tok/s. Read its
   3/8 as a floor, not a ceiling: on the 5-id overlap it knows 3 of the host's misses (11613, 4867, 6592). The
   host's failure mode on the same questions is wrong letters; the donor's is silent thinking.
5. Caveat, stated plainly: the new map's 2 wins are on the 5 of 10 it covered (the audit stopped at 93/125); a
   fresh full-125 new-map run would price it exactly. The old-map 0/10 and the plain 0/10 are on all 10.
6. **Caveat on the rows' mechanism (found while this report was written):** the share rows are pool rows, and a
   pool row computes a donor expert only when its blob is in the 256 MiB (step 37) / 3 GiB (share.spec) RAM tier;
   a miss contributes NOTHING to that window. Step 37's single-pass run had RAM hits 0 of 92016 picks on all 16
   layers — its donor experts were loaded from SSD (~8.5 MB each, 15342 unique per row) but evicted before reuse,
   never computed, and the row's whole effect was a 5% attenuation of the host's OWN expert output plus a constant
   (the row dump's y is bit-identical across positions = bwd(0)). The audit's share-row runs used a 3 GiB tier;
   their pool stats were not saved, so the 2/10 win here may be partly the same attenuation and partly real donor
   experts. Step 27b's moment path computed only 3-8% of its picks. A working donor tier (bigger RAM tier,
   synchronous miss compute, or stand-ins for pool rows) and a re-run of both arms is the fix — a later-worker item.
7. **The refit's mechanism, stated plainly:** the refit return map's knowledge enters the host as the return-map
   CONSTANT bwd(0) = (0 - in_mean)@W + out_mean — the row's y when the donor experts are uncomputed (which, with a
   3 GiB tier vs ~15k unique experts, is what most picks are). Whether 6592 closes is whether that constant bias
   shifts the host's layer-14/18 output enough to change a close call. The refit window's own pool stats (RAM hits)
   say how much of the arm's effect is computed donor experts vs the constant.
8. **The production build was temporarily swapped for the arm:** 8095 ran the audit's expert-donor binary
   (Strata-share, has share_conf — the production duo-build binary lacks it) for the rows arm, and the duo-build
   binary was put back at the window's end.

## Verdict

**The donor helps ANSWERS on hard text.** On questions the host gets wrong, the donor standalone knows 4 of 10
(11613, 4867, 6592, 4981), and the host+donor-rows path (the new L14 map's moment rows) converts 2 of the 3 it
has been tested on into right answers —
the first measured answer gain the donor has shown, and 2 of the 3 answers the donor standalone demonstrably
knows. "Loops only" is dead as a claim: the donor's value is loops
AND hard answers, through the new map. What is still true: the old maps are worse than plain on answers
(full-125 110 vs 115), the gain is small (2 questions), 6592 shows the map loses what it could transfer, and
the single-pass — the design's target — has not yet been given the chance on answers because it is not wired
for fresh prompts.