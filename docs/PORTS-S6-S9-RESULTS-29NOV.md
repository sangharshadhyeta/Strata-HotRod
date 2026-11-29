# DeepSeek ports S6, S7, S8, S9 - what was ported and what the tests showed (29 November 2026)

S6, S7 and S9 are ON by default (the porting rule: a win on Qwen and no harm here -> default; `=0` turns each off: DS4_CROSS_SWAP=0,
DS4_SLOT_SHARE=0, DS4_PLACE_BY_MISS=0, DS4_SWAP_SECOND_PASS=0). The tests below ran them explicitly on/off against the baseline; on
Maya-XS (about 8 VRAM experts a layer) none of them can show much - the card holds too few experts - and larger hardware is where they matter. Test: Maya-XS on the RTX 3060, ds_leg's four decode prompts at temperature 0 (short prompts 270-600
tokens out, one 4k-token prompt), alternated legs; run-to-run noise on decode tok/s is about 7%, so the CPU-lane share and the engines' own
counters are the better evidence. Answers were read (the arithmetic prompt reaches the right 18:07 in every arm).

| Item | Switch | Does it act? | Decode tok/s (mean of the four prompts) | Verdict |
|---|---|---|---|---|
| base (before) | - | - | 6.74 | control |
| new binary, all off | - | - | 6.69 | no measurable cost from the always-present code |
| S9 second-pass swaps | DS4_SWAP_SECOND_PASS=1 | barely: ~110-200 replaced picks counted in 3000 windows (0.03% of picks), 0 swaps queued at the default thresholds | 6.74 | inert here; opt-in |
| S7 placement by miss | DS4_PLACE_BY_MISS=1 | yes: per-layer VRAM counts 5..11, then 4..12 (uniform 8) | 6.84 (+1.5%, inside the noise) | no clear win; the miss share moved 41.2% -> 39.8% -> 42.2% over three starts (it oscillates); opt-in |
| S8 double slots | - | not ported: every DeepSeek layer has equal-size slots and swaps stay in the layer; the fault cannot occur | - | revisit only if S6 ever runs by default |
| S6 cross-layer swap | DS4_CROSS_SWAP=1, DS4_SLOT_SHARE=1 | the data path works (byte check on every cross swap: 0 mismatches, 0 copy errors) but the controller moves only 5-8 slots and settles | r0 6.71 / 6.68, S6 on 6.47 / 6.69 / 6.73 | no gain; opt-in |

## S6 specifics
* It REFUSES when DS4_RING or DS4_LEND is on, and our serving configuration has both on: in that configuration it does not run at all.
  The tests therefore compared S6 on against off with ring and lend OFF (a slower configuration: CPU lane 45-62% against 27-37% with them on,
  which is the measure of how much ring + lend are worth).
* In that configuration the load-time allocation is not uniform: the "what the floors left" pass piles the leftover experts onto the first
  layer (one layer held 39-40 resident experts against a mean of 7.4). The layout S6 saves (`<profile>.slots`) flattens it (5..9 each) and the
  CPU-lane share fell by about 0.5-1.5 points; decode speed did not change.
* With the settle knobs forced (tiny tolerance, no settling, 50% budget) it still moved only 6-8 slots; the controller sees no receiver under
  its target. This is the first thing to look at if S6 is revisited (the target normalisation).

## Why they are default ON despite no visible gain on Maya-XS
Qwen showed the gains and nothing here shows harm: the speed with each on (6.74 / 6.84 / 6.73 tok/s) is the baseline's (6.74), the answers are
right, S6's moves are byte-verified, and S6 refuses by itself in the ring/lend configuration. A card with few experts in VRAM cannot show
placement or swap gains, so the absence of a win here is not evidence against them.

## Second round (29 Nov, later): the rejected candidates implemented, and S11-S13, S15
Test: the same Maya-XS legs; decode tok/s is the mean of the four prompts; the CPU-lane share and the engines' own counters are the better evidence.

| Item | Switch | Result |
|---|---|---|
| S6 controller fix | (DS4_CROSS_SWAP, default ON) | the old tolerance had a floor of 2 slots (27% of a 7-expert layer), so no layer ever counted as "under target" and the controller settled at once; integer targets that sum to the resident total and a 1-slot tolerance fix it. Self-test (DS4_XS_SELFTEST=1): PASS, 36 slots planned in 14 moves. Live (ring off): 6 layers over target, 2 under, every pair refused as "too hot a victim", 0 moved, 0 byte mismatches |
| first-layer pile-up | (load code) | leftovers are spread one expert per layer per round: the layout starts at 6-7 resident per layer instead of 39 on layer 0 |
| S7 miss-rate weights | DS4_PLACE_BY_MISS (now OFF) | did NOT settle: over six starts the weights ran to the clamp (x0.57..1.44 -> x0.18..2.8), miss share flat at 40-41%; the layers' miss rates barely respond to +-5 slots of 256 |
| S7 replacement | DS4_PLACE_BY_VALUE (default ON) | the next slot goes to the layer whose next-best uncached expert is hottest by the profile (band 0.5x..2x). Engine line: the profile's picks served from VRAM 21.23% vs 18.83% for the uniform split (+2.4 points); measured decode 6.79 vs 6.94 tok/s, CPU lane -0.3 points: within the noise, no harm |
| S11 + S12 launch fusions | DS4_FUSE_LEARN, DS4_FUSE_ROUTE (default ON) | about 78 launches saved a window (route: publish + look-ahead; learn: y_e capture); the S11 part and 27a18889b: DeepSeek's route kernel already folds it |
| S13 read order + learner timing | DS4_RA_ORDER, DS4_LEARN_TIMING (default ON; DS4_RA_YIELD off as on main) | 2763 of 75363 guess reads taken out of queue order; 2125 frozen-leader windows held back by the cadence |
| everything on vs everything off (serving config, two rounds) | | 6.95 vs 6.76 tok/s (+2.8%, same direction in both rounds, inside the noise); the CPU-lane share unchanged |
| S15 server fixes | (always on; STRATA_BUDGET_TAIL=0 off) | monitor stored as pieces (ported); budget wrap-up keeps the engine's tail (ported); two commits not applicable; 6 new unit tests pass without a GPU |
