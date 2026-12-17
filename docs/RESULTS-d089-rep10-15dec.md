# d089 repeats, row off vs the fixed donor row (15 Dec 2026, evening)

Question d089: 360^12, expected 4738381338321616896000000000000 (12 zeros after ...896). Host Qwen4-35B-A3B UD-Q4_K_XL, donor Qwen3.8-Flash-Next UD-Q4_K_XL,
stage binary, spec f (`row2/spec_f_fixed_w01.spec`: host layer 0 <- donor layer 0, fixed donor expert 37, weight 0.1, input-fitted maps), max 6000 tokens.
Procedure: `tools/qdh/gate/queue_d089_more.sh` (10 runs per arm, off/on alternating, a fresh server start and an empty prompt cache for every run, learned folders
copied and hashed before and after: unchanged); reader `tools/qdh/gate/read_d089_rep10.py`. Raw: `/mnt/nvme/strata-data/qdh/gate/small/d089_rep10/`.
A first attempt failed at server start (every arm "unknown argument": 8095's defaults had moved to the RCO file and the gate's variant no longer matched);
the script now exports the Unsloth GGUF and learned-folder paths for the generator and clears them before the serving restore. The failed folder is `d089_rep10_failed_start`.

Every answer was READ (the extractor only proposes). Results of the 20 runs:
- row off: 9 right, 1 wrong (run b17: the final line prints 15 zeros, 3 extra, the same slip as in the two wrong off runs of the 14 Dec/15 Dec small tests)
- row on: 10 right, 0 wrong
- completion tokens: all 20 runs finished (stop), 2,319-4,145 tokens

Pooled with the earlier small tests (test 1 + test 2): off 13 right of 17 (3 wrong, 1 cut at 6000 tokens), on 16 right of 16.
One-sided Fisher exact (all on-runs right against the pooled right rate): p = 0.058. The 20 new runs alone: on 10/10 against off 9/10, p = 0.5.

Reading: the direction favours the donor row again and no on-run was wrong, but the evidence is short of p < 0.05; the three wrong off answers are all the "three extra zeros" slip.
This is one question, one fixed layer, a row that is on for every token: it is not a routing decision and not yet evidence of general benefit. The next arms (pool with the donor router's pick, five rows, demand gate) and the five hard questions (d081 d082 d083 d091 d133, unfinished in every arm of the 12-question test) are the real test; docs/DESIGN-router.md 14.2 states the two-sided aim (the speed cost is expected and not limited; intelligence gained is the pass condition).
