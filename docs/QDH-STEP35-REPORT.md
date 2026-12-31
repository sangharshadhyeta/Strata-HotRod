# QDH step 35 report — the ONE COMBINED check, all pieces together (worker, 30 Dec)

The plan's change 4, run before any more steering runs: the translated state (with the table input) into the
donor's own layer — the donor's attention over earlier TRANSLATED tokens (the piece never built before this), its
router and its experts — compared with what the donor does from its real state, then translated back and compared
with the host. Offline torch on the paired looping recordings (15 conversations, 15508 common rows), not an engine
run; the 8095 engine stayed on the clean build and was only taken down for the GPU windows.

## What was built

`/home/Projects/qdh-m2m/step35_check.py` (+ `addendum35.py`): the donor's layer-15 block in torch from the GGUF —
rmsnorm -> wq_a -> q_norm -> wq_b -> rope (the engine's window rope: last 64 dims of each head, interleaved, base
1e4, no YaRN at ratio 0) -> wkv -> kv_norm -> rope -> the 128-slot window attention with the learned per-head sink
(sink adds to the softmax denominator, no value), the output's rope rotated back, the grouped wo_a (verified equal
to the pack's wo_a.slice.0..7: the gguf's row blocks per group) and wo_b. The engine's router rule: sqrt-softplus
scores + bias, top-k, weights score/sum x 1.5. The donor's experts (IQ2_XXS gate/up, IQ1_M down) in the retmap.py
reshape convention. Sanity: the engine rule on the recorded MoE input reproduces the recorded picks on 0.996 of
tokens exactly (top-5 overlap 0.999; the recording holds the PRE-norm state — mean square 0.354, not 1.0 — and raw
it is what the router saw; ffn-normed gives 0.841).

Inputs: host states from `host_trace_loop_re.rtr2` (layers 14, 18), the donor's real state and picks from
`ds_trace_loop_qwen.rtr2` (layer 15, k=5 — the recording's fast mode), Qwen's table values recomputed with
state_prep.py's table_rows, the Engram layer-14 values recomputed with eng_fit.py's engram_values (the engine's
lookup ids, the wkv projection). Forward maps: state-only (align_loop), +table (table_maps), +table+Engram
(table_maps eng_ maps, Wval recovered as ret_fit.py does). Return maps: the output-fitted ones
(single/a14_b15_ret, R2 .432 / a18_b15 R2 .245) and the eng_ variants. Host expert output: the host's own experts
on the recorded host state with the recorded host picks (retmap.py's rule).

## The numbers (all 15508 rows; picks vs the recorded top-5)

Host 14 -> donor 15:

| translation | picks top-5 | exact set | top-6 | router direction | outputs cos / R2 | return cos / R2 (single / eng) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| state only | 0.432 | 0.006 | 0.429 | 0.619 (no-attn 0.852) | 0.264 / -0.227 | 0.331 / -0.296, 0.339 / -0.220 |
| + table | 0.440 | 0.007 | 0.437 | 0.627 (no-attn 0.859) | 0.276 / -0.216 | 0.336 / -0.307, 0.346 / -0.223 |
| + table + Engram | 0.472 | 0.011 | 0.466 | 0.658 (no-attn 0.877) | 0.328 / -0.156 | 0.355 / -0.337, 0.378 / -0.202 |
| unrelated control | 0.051 | — | — | 0.002 | 0.031 | — |

Host 18 -> donor 15: state only 0.322 / 0.003, +table 0.416 / 0.006, +table+Engram 0.418 / 0.006 (direction
0.541 / 0.617 / 0.624; outputs cos 0.150 / 0.263 / 0.272, R2 all negative; unrelated 0.051, direction 0.000).

Against the offline references (direction.log; the plan's means): router direction .69 vs unrelated .05 — the
combined path gives .66 with the attention, .88 without it (the no-attention path is the cleaner match to the
reference, which had no attention either); picks 49% vs unrelated 9%, ceiling 92% — the combined path gives 47%
(exact sets 1%), the translation alone 70.5% (exact 15.6%); outputs the reference's .53 (L15) / .35 (L14) were
100 tokens with the fitted map and a softmax-k2 rule (chain.py's log was not saved — the plan's citation only);
this fresh measurement is cos 0.33 with the engine rule and k=5, R2 negative.

## The attention: working, but double-counted

The addendum (addendum.log) separates the two effects:

- The attention machinery tracks the donor: cos 0.930 between the attention output on the translated sequence and
  the attention output on the donor's REAL state; 0.904 on the first tokens of each request (no past to drift).
  It is not working on garbage.
- But the recorded (and translated) state is the POST-attention stream: the donor's attention output is already
  inside it. Adding the attention output on top — as the single-pass design says ("forward map -> donor attention
  -> router") — applies attention twice. The real state shows the same effect: picks 0.999 alone, 0.706 with the
  re-run attention added. The alpha sweep on the translated state is monotone: alpha 0 -> 0.705 picks / 0.877
  direction; 0.5 -> 0.621 / 0.802; 1.0 -> 0.472 / 0.658.
- So the 0.852 -> 0.619 direction drop is not "the translated past drifting" (it barely is: cos .93) and not a
  fluke of the no-attn path: it is the double count. Step 37 should fit the forward map to the donor's
  PRE-attention stream (or not re-add the attention output), or the donor's attention will run twice.

## What the table and the Engram did

The table input helps (held-out map R2 .440 -> .463 in the fit; here picks 0.432 -> 0.440 at host 14, 0.322 ->
0.416 at host 18). The Engram value as a map input helps most where the map is weakest: host 18 picks 0.416 ->
0.418 but outputs cos 0.263 -> 0.272 and direction 0.617 -> 0.624; host 14 picks 0.440 -> 0.472, outputs cos
0.276 -> 0.328. (The Engram enters as a map input because layer 15 is not an Engram layer — the plan keeps the
Engram inside donor layer 14; layer 14's value reaches layer 15 through the map. The engine-side Engram gate at
layer 14 is step 36's with/without test.)

## Verdict — NOT "picks mostly matching"; the run would mostly test translation error

The design-faithful combined path (translated state + the donor's attention over the translated past + the
donor's router and experts) recovers 47% of the donor's real top-5 at host 14 (42% at host 18), exact sets 1%;
the translation alone recovers 70% (exact 16%). The unrelated control is 5%. The ceiling (the recorded picks from
the real state) is 99.9%. "Mostly matching" would mean near the ceiling; the translated path is at half to two
thirds, and the donor's expert OUTPUTS align only directionally (cos 0.33, R2 negative — the translated output is
about the right direction, the wrong size), so the return map hands the host a vector that points roughly right
(cos 0.36-0.38) with the wrong magnitude (R2 negative, the L14 return map's own R2 .24-.43 showing through).

Honest reading, both ways:

- NOT steer-ready as the design stands: at the engaged layer the donor would pick the wrong half of its own
  experts, and what comes back through the return map does not match the host's expert output in magnitude. A
  steering run today would mostly measure the translation error.
- The signal is real, not noise: 5-9x the unrelated control on picks, direction .66-.88 vs .05 unrelated, and the
  attention machinery itself is faithful (cos .93). The gaps are the maps (translation cos .79-.83 against the
  real state; the Engram and table inputs each move the numbers the right way), the double-counted attention, and
  the return maps' magnitude.

## Caveats

- The engine's fp8 roundings of the kv rows and the attention output are skipped; the shared expert is not in the
  MoE mix (retmap.py's convention, so the saved return maps apply as fitted); experts use retmap.py's reshape
  convention; k=5 (the recording's fast mode) vs the engine's full k=6; the donor's 4 hyper-connection streams are
  collapsed to the single 5120 vector the recordings hold; positions are the recording's per-request positions.
- The output-agreement numbers are a fresh measurement (engine rule, k=5, all rows), not a reproduction of the
  plan's .53/.35 (chain.py, 100 tokens, no saved log).

Logs: /mnt/nvme/qdh_hetero/val27b/step35/{check.log, addendum.log, results.json}. 8095 was taken down for the GPU
windows (five short ones, each restored; the last window ended 23:29, 8095 up).