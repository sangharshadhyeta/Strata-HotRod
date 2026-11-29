# Group swap: unchecked copies (DeepSeek engine)

File: `src/dsv41/ds4_model.cu`. Scope: the expert cache's swap copy for layers whose device group has more than one
member (`l.nm > 1`, tensor-parallel groups). Single-device layers are not changed.

## What was found

`Impl::cache_loop` (the EXL3 branch of a swap, `l.nm == 1` otherwise) had two paths:

- `l.nm == 1` (around line 10210): checks `c_in`, `c_out`, `c_sync` and sets `sw.bad` when `sw.p2`.
- the group path (`} else { // a group: ...`, around lines 10218-10231 before the change): every call's result was dropped:
  - line 10224: `cudaMemcpyAsync` host to device, the `in` expert's member part into `spare_vram`;
  - line 10225: `cudaStreamSynchronize` after it;
  - line 10227: `cudaMemcpyAsync` device to host, the `out` expert's member part into `B.h`;
  - line 10229: `cudaStreamSynchronize` after it.

If one of these failed, the loop went on, `half_to_blob` packed whatever was in `B.h` / `B.b`, and the swap was
published by `cache_tick_swaps`. The table then pointed at a spare slot holding stale or partly written bytes.

Other copy sites were reviewed and are not part of this change:

- `swap_in_mx` (GGUF / MXFP4 layers, `nm > 1` included, around lines 10320-10350): already checks every copy (`ok`, `got`).
- load-time copies (around lines 7666 and 8076): already checked.
- ring and lend fills (around lines 11599-11621, 12275): already checked.
- `DS4_CHECK_SWAPS` read-backs (around lines 10267, 10272, 10382): debug-only, unchecked, left as they were.

## What each call does on failure now

After the change (the same calls, in the same order, on success):

- The `in` copy (`cudaMemcpyAsync` H2D, then its `cudaStreamSynchronize`) is checked. Failure: the member loop breaks,
  no further member is copied.
- The `out` copy (`cudaMemcpyAsync` D2H, then its `cudaStreamSynchronize`) is checked. Failure: the loop breaks and
  `half_to_blob` is skipped for that member.
- On any failure: `sw.bad = true`. `cache_tick_swaps` then clears `swap_pending`, releases `sw_inflight`, and does not
  touch the tables: the `in` expert stays where it was and the spare slot is free again.
- The counter: `cache_tick_swaps` now increments `st.swap2_copy_err` only when `sw.p2`. Before this change `bad` was set
  only for `p2` swaps (the two existing writers, lines 10217 and 10349, are both `sw.p2 && ...`), so the guard
  changes nothing that existed. Without it, a demand swap's group failure would show up in the
  "second-pass swaps ... copies failed" line.
- The log: one stderr line per failure kind, for the whole process (a static `std::atomic<bool>` per kind):
  `ds4 cache: layer L expert E: a group member's copy into|out of VRAM failed (N members); the move is not made`.
  The per-slot count is not printed.

## Known difference from the single-device branch

The single-device branch sets `sw.bad` only for second-pass swaps (`sw.p2`). A failed demand swap there is still
published. The group path now refuses to publish on any failure, which is what the change asks for, so the two branches
differ for demand swaps. Making the single-device branch match (`if (!(c_in && c_out && c_sync)) sw.bad = true;`) is a
one-line change and is not made here.

## How to test

This path needs a layer with `nm > 1`, which means at least two CUDA devices in one group. The one-card box cannot reach
it, so it cannot be exercised there. A test on a two-GPU box would need a forced failure (for example a fault injected
into `cudaMemcpyAsync` for one member), and then check:

- the expert stays on its old slot (`l.slot[in] < 0`, the router output for it unchanged), and no byte mismatch is
  printed with `DS4_CHECK_SWAPS=1` on the later windows;
- exactly one line per kind appears in stderr, however many swaps fail;
- `swap2_copy_err` does not move for a demand swap;
- the success path produces the same output as before (same calls, same order).

## What a reviewer should check by reading

1. The group block in `cache_loop`: each `cudaMemcpyAsync` and `cudaStreamSynchronize` result is used; the success path
   has no extra sync and no new allocation; `half_to_blob` still runs after the `out` copy on success.
2. `sw.bad = true` is the only way a group failure leaves the swap; `cache_tick_swaps` then does not change
   `slot`, `hh`, `host` or the table entries.
3. The `static std::atomic<bool>` latch is per kind and is not reset.
4. `cache_tick_swaps`: the `if (sw.p2)` guard is the only change there.
