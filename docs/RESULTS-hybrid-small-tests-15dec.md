# Hybrid (35B host + QFN donor expert) - small tests of 15 Dec 2026

Recorded by the main session. Raw outputs: `/mnt/nvme/strata-data/qdh/gate/small/` (d089, d089_rep5, hard12; each has `log.txt`,
`res_*.json` with the full answers and reasoning, `engine_*.txt` with the engine's own request lines).
Build: the stage binary (`/mnt/nvme/strata-data/qdh/bin-stage`, built 15 Dec 09:34). Host: Qwen4-35B-A3B UD-Q4_K_XL. Donor: Qwen3.8-Flash-Next UD-Q4_K_XL.
Learned folders: copies; live folders hashed before/after (unchanged in every run).

## Specs
- **f** (`row2/spec_f_fixed_w01.spec`): host layer 0 <- donor layer 0, fixed donor expert 37, weight 0.1, input-fitted maps `align1/maps/a00_b00_*` (17K-row fit, R2 about 0.49).
- **g** (`row2/spec_g_perturb_w01.spec`): spec f with `bwd_W` row-permuted (`row2/perturb/a00_b00_bwd_W_rowperm.npy`; same norm and spectrum, correlation 0.001 with the original): a perturbation of the same size with no donor information.
- Old spec `row/spec_g0.1.txt` (key `qfn_layer`) is REFUSED by the row v2 engine ("unknown spec key"): do not use it.

## Engine evidence that the row is applied
"strata qdh: decode row on layer 0 (weight 0.100 ...)" and "rows applied N of N this request" appear at the FIRST request, after the
leg script's `switch_check` has run: that check reports "SWITCH NOT APPLIED" falsely when run before the first request.

## Test 1 - d089 (360^12 = 4738381338321616896000000000000), 3 arms, one request each
off1 wrong (34 digits: three extra zeros), on right, off2 wrong (same three zeros). Look-ahead learner ON in this run.

## Test 2 - d089 x 5 per arm (blocks off3 on3 off2 on2), look-ahead learner off
All ten answers read: off 4 right + 1 cut at 6000 tokens; on 5 right. Several right answers print the number with commas or after "360^12 =".
(An exact-string check wrongly scored seven of them wrong: answers must be READ.) With test 1: off 4 right / 2 wrong / 1 cut (7 runs), on 6 of 6.
One-sided Fisher p about 0.12: not significant.

## Test 3 - 12 hard questions x 4 arms (off1, on = spec f, pert = spec g, off2), max 12,000 tokens
| arm | right | wrong | unfinished | tok/s |
| --- | --- | --- | --- | --- |
| off1 | 6 | 1 (d110: 129, expected 132) | 5 | 124.3 |
| on (f) | 7 | 0 | 5 | 114.3 |
| pert (g) | 6 | 0 | 6 (d103 too) | 114.2 |
| off2 | 6 | 0 | 6 (d103 too) | 124.0 |
Unfinished in every arm: d081, d082, d083, d091, d133 (big-integer, modular, counting). d103 finishes in off1 and on only.
Completion tokens (thinking + answer; first written here as 'thinking tokens', corrected 15 Dec evening: tools/qdh/gate/read_hard_tokens.py sums them exactly) on the six questions finished by all arms (d018, d090, d060, d116, d120, d110): off1 20.8K, on 15.2K, pert 30.8K, off2 24.0K. Exact THINKING tokens (reasoning text retokenised with the reference BPE): off1 19.2K, on 13.7K, pert 28.6K, off2 21.6K; answer tokens off1 1.6K, on 1.4K, pert 2.2K, off2 2.3K;
per question mixed (d090: on 1,040 vs 3.6-5.1K; d116, d060: on longer than off).

## Reading
- The row at layer 0, weight 0.1, expert 37, input-fitted maps: no harm seen, about 8% slower, 35B speed class (114 vs 124 tok/s).
- Differences between on and off are within the off1/off2 run-to-run spread. NOT shown: that the donor expert improves answers or shortens thinking.
- Perturbation-only is not better than off (and the slowest in tokens): a bare nudge does not explain any benefit; it is not evidence for donor knowledge either.
- Next: the output-fitted return map (`expert_probe.py return-map`, running from 15:43 offline), then repeat these arms with it; a chooser that applies the donor only when needed is a separate, unbuilt design.
