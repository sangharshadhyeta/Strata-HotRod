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
