# Lending the ring's slots to the prompt path (Qwen): design (4 Dec 2026)

Status: **designed from reading, not built.** Behind the ring flag (`STRATA_RING` / `STRATA_FS_SLOTS`) when built.

**Decision (5 Dec 2026): skipped for now, kept as future work.** The ring is off by default on Qwen (it was 18-44%
slower in decode in our A/B test and read the long prompt slower), so lending its slots would gain nothing as served.
It can be done later from this design if the ring is ever turned on; it touches many places in `generate.cpp`, a missed
one would give wrong prompt output silently, and it can only be checked on the card.

## Today
* `ForesightSwap::init` (`src/core/expert_source.cpp`) allocates the swap space with its own `cudaMalloc`: `slots` blobs a layer
  (1,147 MiB at 8 slots on UD-Q4_K_XL, 48 layers). The auto expert cache sets that size aside first.
* The prompt path borrows ONE contiguous region: the top slots of the expert cache (`xcache.device_slot(first)`), evicting the experts
  there and refilling them after the prompt. The ring's slots stay allocated and idle during the whole prompt.

## Change
Carve the swap space from the TOP of the expert cache instead of its own allocation: cache slots = experts' slots + ring slots, the
ring's region last. Experts never sit in the ring's region. A loan taken from the top then covers the ring's region first, so the prompt
evicts that many fewer experts (and refills that many fewer after).

## Sites that assume "every cache slot may hold an expert" (`src/program/generate.cpp`)
* loan sizing and first slot: `lend_slots`, the `xcache.slots() - k` tests (~8299, ~8309, ~8780, ~8846), the startup loan (~18845-18955)
* per participant (`--batch`, layer split): `pf_parts` first / `first_now` (~9213-9366, ~9521-9526, ~9614, ~12705), `lend` (~15453-15572)
* return: `refill`, `refill_one` (~15352-15440) and the lent list (~18852): ring slots have no expert to refill
* elastic K/V: `kvg_start(first)` (~9635, ~18848, ~18900, ~18955) takes slots from the top too: its top must be below the ring's region
* cache accounting: reports and `resident_lent_slots` (~8925)

## The hazard, and the order that avoids it
Ring copy threads write the slots asynchronously on their own streams. A copy still in flight when the prompt starts would overwrite the
prompt's buffers: silently wrong output.
1. Before a loan reaches the ring's region: stop admitting copies (`ForesightSwap` pause under its lock), drain the filler queue, join the
   copy stream(s) (`cudaStreamSynchronize`), clear every slot (`where`, `ready`, the router's ring bytes on the compute stream).
2. Run the prompt.
3. After the loan is returned: resume; the ring refills from its predictions. Applies on stop, error and non-finite exits too (the same
   places that call `refill`).

## Tests before it may go in
* `STRATA_FS_VERIFY=1` (reads each slot back against its source) over alternating long prompts and decodes: no mismatch.
* A check mode that fills the ring region with a pattern at pause and verifies it is untouched until the loan is returned, and that no copy
  lands while paused.
* Same answers (greedy) with the flag on, with and without lending; ring flag off: byte-identical behaviour (no code path changes).
* `--batch` with two participants: one returns while the other still holds its loan.
* Speed: ring with lending against ring without, alternated (the gain expected is fewer evictions and refills per prompt).
