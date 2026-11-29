# S6 - cross-layer swap on the DeepSeek engine (opt-in)

Port of the Qwen engine's STRATA_CROSS_SWAP / STRATA_SLOT_SHARE (commits 22f967028, 9f56e6ebb, 3d28ebbd0, 9818c9981).
Everything is in `src/dsv41/ds4_model.cu`. Both switches default OFF; with both unset the cost is one branch on a
`const bool` (`xs_any`) per window plus one per layer per window in the pick loops.

    DS4_CROSS_SWAP=1   slots move between layers (needs the counters and factors, which it switches on by itself)
    DS4_SLOT_SHARE=1   the counters, the factors, the log line and the layout file; the next start gives the layers
                       slots in proportion. Alone, no slot moves while running.

Tunables (named constants, env override): DS4_XS_PICKS 4000 (picks a layer needs for a real factor), DS4_XS_BUDGET 0.10
(share of a window's time for copies), DS4_XS_CLAMP_LO/HI 0.5/2 (factor clamp and a layer's count / mean),
DS4_XS_IDLE 6 (calm looks before settling), DS4_XS_WAKE 0.10, DS4_XS_TOL 0.05, DS4_XS_PROBE 4 (swaps a round until the
copy time is measured).

## What moves

Per layer: non-skippable miss share = picks the CPU lane (or PCIe zero-copy) computes exactly / all its picks. A pick
dropped by DS4_DISK_SKIP_W is free and not counted as a miss. Factor = share / mean share, clamped. Each round (a
window with T > 0, in `cache_tick_swaps`) `xs_tick` computes each layer's target count of resident experts (share of
the total in proportion to its factor, clamped to 0.5..2 x the mean, clamped layers fixed and the rest rescaled until
the targets add up). Layers above target by more than max(2, 5% of the mean) are donors, layers below receivers. A
receiver's hottest CPU-lane expert (heat x factor) takes the slot of a donor's coldest resident expert (heat x factor)
when it beats it by the same margin/bonus as the same-layer rule (DS4_CACHE_MARGIN / DS4_CACHE_BONUS). A donor stays
at or above 0.5 x mean, a receiver below 2 x mean. Per round at most `10% of a window / measured copy ms` swaps (at
least half of that is kept for cross swaps), 4 until the copy time (measured on the copy thread) exists, never more
than DS4_CACHE_INFLIGHT in flight. It settles when no layer is over/under target, or after 6 looks that had room and
moved nothing; settled, the pick counters sample every 16th window and the factors are checked every 64th round; a
layer's factor moving 10% wakes it.

## The representation of a foreign slot

`Layer::xptr` (vector of device addresses, sized once at the first tick to ceil(2 x mean slots) + 4, never resized).
Slot index `s < n_slots` is the layer's own arena slot as before. Slot index `s >= n_slots` names `xptr[s - n_slots]`,
an address inside SOME layer's arena (nullptr: entry free). `l.slot[e] >= 0` therefore still means "in VRAM" for the
66 places that only test that; the few places that turn an index into an address go through ONE accessor,
`Impl::slot_addr(l, x, s, unit)`:

* `set_vm` (host-routed window path's views), tick's `tab_pin` write, the same-layer copy thread (`cache_loop`,
  `swap_in_mx`, DS4_CHECK_SWAPS verify) whose spare slot or victim may be a foreign index (after a layer swaps out
  an expert that sits in a foreign slot, the foreign index becomes that layer's spare - correct, the entry stays),
  the ring's two table-restore sites (ring itself is refused, kept consistent), the DS4_DBG_SLOTS dump.
* Load-time paths (`vram_base + slot * unit` when filling arenas, 6831/6888/7298 at the time of the edit) only ever see
  own slots (no xptr yet) and are untouched.

A cross swap never touches `spare_vram`. Physical ownership: the victim's slot index in its layer is simply abandoned
(its own arena index stays unused and inert, or its xptr entry is nulled); the receiver's xptr entry names the same
address. No arena is ever reallocated, so every device table address stays valid.

## Protocol (same as a same-layer swap: the copy lands before the table names the expert)

1. `xs_queue` (serve thread, between windows): the victim expert (layer B) is evicted from B's tables: `B.slot = -1`,
   host/hh set back to the file (MXFP4: `mx_mat`, EXL3 in place: `file_part`), `vram_tab[out] = 0` (async on the
   device stream, from the constant-zero `tab_pin[1]`), then `cudaStreamSynchronize` of that stream (idle between
   windows; it guarantees the zero is visible and no earlier window still reads the bytes before the copy thread
   overwrites them). The receiver A gets `xptr[k] = address`, `swap_pending = true`, a `Swap{xdst, xidx}` is queued.
2. Copy thread (`cache_loop` -> `swap_in_cross`): reads the expert from its file (`read_mx_file` / `parts_to_blob`
   of `hh`, which for in-place experts are the file parts), H2D into `xdst`, syncs, records the copy ms, `ok`.
3. `cache_tick_swaps` ready loop -> `xs_finish`: `A.slot[in] = n_slots + k`, `set_vm`, RAM-tier/zc bookkeeping as the
   same-layer path (a non-copy-mode RAM slot of `in` is freed, zc is unmarked), `hh/host[in] = null`, `tab_pin[0] =
   address` and the async `vram_tab[in]` write on the device stream.
4. Failure (`ok == false`): the expert stays on the CPU lane, the slot is pooled (`xs_pool`); the next receiver takes a
   pooled slot with no victim. The count of copy errors is in the log.

## Paths checked, and why they stay correct

* **CUDA graphs / device tables**: the device reads absolute pointers from `vram_tab` at run time; only table writes
  change, exactly as in a same-layer swap. Nothing bakes a slot address (the host-routed path's `vm` views are rebuilt by
  `set_vm`, as a same-layer swap does).
* **Chunked prompt path**: it reads each layer's own arena by virtual slot (`run_set(l.vram_base, 0, ..., n_slots)`).
  `plan_streams` now treats an expert whose slot index is `>= n_slots` (foreign) like a CPU-lane expert: it is streamed
  from the file for the prompt, so the arena the chunk path walks never has to contain it. An arena slot that holds a
  foreign expert, or none, has no virtual slot mapped to it, so its pick count is 0 and `run_set` skips it (the same as
  the layer's spare slot today). Cost: a prompt streams a few more experts of a layer that received foreign slots.
  Verified assumption (not by running): bounds buffer is 2048 entries, n_vs <= n_exp + n_slots/2 stays far below it.
* **Copy thread**: it reads `l.xptr[k]` only for the layer it is swapping, and a layer with a swap pending is neither
  receiver nor donor (`swap_pending` check), so `xptr` entries it reads are never written concurrently; `xptr` is
  never resized. Swap carries the destination address, so the copy thread needs no table.
* **DS4_LEND, DS4_RING**: in the ring/lend configuration the feature does not run (it prints which flag blocked it, naming DS4_RING and DS4_LEND separately, and every layer keeps its slots). Refused (once, with the reason) - their table entries and arenas name slots by layer.
  `slot_addr` is still used at the ring's two sites so a future lift is not silently wrong.
* **RAM tier**: copy_mode (the tier holds copies of experts) is refused. The non-copy RAM tier works: `in`'s RAM slot
  is freed on arrival like a same-layer swap; a victim goes back to the file, no RAM exchange.
* **MTP / drafter layers**: never eligible (`l.mtp`), never counted; their same-layer swaps are untouched.
* **Layer groups / several GPUs**: refused (members hold parts; `slot_addr` of a member would need per-member xptr).
* **Different slot sizes**: only layers with the same slot size, format and device trade; others keep what they have.
* **Host copies**: refused unless the CPU lane reads in place (GGUF MXFP4, or `file_experts`): a victim must go back to
  a host copy that already exists, and a non-in-place EXL3 layer owns a fixed number of host parts.
* **Heat/profile/standins/store**: they only test `slot >= 0` ("on the card"); an expert in a foreign slot is on the card.

## Persistence

`<profile>.slots` (next to `--profile`; no profile, no file): "LLW1", n layers, n float weights (ratios, mean 1).
Written by `xs_layout_save` (used x sqrt(factor), damped to 0.5..3, skipped when no layer moves 3%) to `.tmp` then
`std::filesystem::rename`; read at load by `xs_layout_apply`, which, per VRAM group, shares the group's total expert
count among its layers of equal slot size in proportion to the weights (0.5..2 x mean, never above n_exp, total never
above the old one), so a restart starts near where the moves ended. Saved at settle and every 4096 rounds. Never
overwrites a file of a different layer count (ignored with a line).

## Log lines (stderr)

    ds4: DS4_CROSS_SWAP: on: N layers of one slot size ...        once, at the first window
    ds4: DS4_CROSS_SWAP: refused (<reason>): every layer keeps its slots     once
    ds4: DS4_SLOT_SHARE: counting each layer's non-skippable misses ...      once, SLOT_SHARE alone
    ds4 cross-swap: <W> windows: <M> slots moved between layers (<P> this period), <E> copy errors, <K> slots pooled;
        resident experts a layer min <a> max <b> (mean <m>); non-skippable miss share min .. max .. spread ..x over <n> layers
        with 4000+ picks, factors lo..hi; moving|settled|no moves (counting only)     every 1024 windows
    ds4 cross-swap: settled (...) / woke (...)
    ds4: DS4_SLOT_SHARE: group G: ... layout weights: ...         at load when a layout file was read

"Does it act": M grows then stops, `max - min` of resident experts widens beyond what the load gave, spread of the
miss share narrows over time, copy errors stay 0. With DS4_CHECK_SWAPS set, `swap_in_cross` also reads each landed slot back and compares it with the file bytes: a mismatch prints `BYTE MISMATCH`, counts into `N byte mismatches` in the log line, and pools the slot (the expert stays on the CPU lane).

## Failure modes and what could not be removed

* Not compiled or run by me. Check the build first.
* A failed copy pools a slot; if the process never finds a candidate the pooled slot stays idle (one slot of VRAM).
* After a restart without the layout file the allocation is uniform again; the moves start again after 4000 picks a layer.
* Prompt cost of foreign experts (above). Cross swaps hold `cache_tick_swaps`'s serve-thread time for a stream sync per
  victim.
* The `tab_pin[0]` host buffer is overwritten by a layer's next swap; same assumption as the same-layer path (a swap
  per layer takes at least a window).
* Both classification sites count picks (serve lane and the host-routed window path); a pick the device ran from the
  RAM store (zc) counts as a miss (PCIe exact), as in the Qwen engine.

> Update 29 Nov: S6, S7 and S9 are ON by default (`=0` turns each off); see PORTS-S6-S9-RESULTS-29NOV.md. Statements above that say "default OFF" / "opt-in" are superseded.

## 29 Nov (second pass): why the controller moved only 5-8 slots, the fix, the self-test, ring/lend

### Root cause of the under-acting (found by reading xs_tick against the logged numbers)

Maya-XS: 28 layers, mean 7.4 resident experts, one layer holding 39, factors 0.51..1.23, so a layer's target is
`mean x factor / mean factor` = 3.8..9.1 slots. The tolerance was `max(2, 0.05 x mean)` slots: **2 slots**, 27% of a
7-expert layer. A layer is a receiver only when `count < target - tol`; the 27 small layers hold 6-8 and their targets are
3.8..9.1, so a deficit beyond 2 slots needed a factor above ~1.27 and none reached it (the top was 1.23). So `nr == 0` while the
39-layer was ~30 over target (`nd == 1`), and the settle test `nr == 0` declared "settled (every layer within its tolerance): 1
layers over their target, 0 under" with ~30 surplus slots never moved. `DS4_XS_TOL=0.001` changed nothing because of the
`max(2.0, ...)` floor, and `DS4_XS_IDLE` is irrelevant when `nr == 0` settles first. (On the Qwen engine layers hold hundreds of
experts, so a floor of 2 is under 1% there; that is why the same rule moves many slots on main.)

### What changed (src/dsv41/ds4_model.cu)

* New pure functions in the anonymous namespace (no engine state): `xs_targets` (integer targets summing exactly to the
  layers' resident total, each clamped to `ceil(0.5 x mean) .. floor(2 x mean)`, clamped layers fixed and the rest rescaled,
  remainder by largest fractional part), `xs_roles` (+1 donor, -1 receiver, 0 on target) and `xs_plan_moves` (the whole plan as
  {from, to, n}: the most over-target donor to the highest-factor receiver).
* Tolerance: `max(1, DS4_XS_TOL x mean)` slots (targets are whole experts now).
* `xs_roles` relaxes an empty side: if some layer is outside its tolerance as donor and none is outside it as receiver, every
  layer below its target (by at least 1) counts as a receiver, and the reverse. So the controller is never settled while a layer
  is outside its tolerance and a partner exists. "Settled" now means: no donor outside tolerance and no pooled slot, or no receiver
  at all, or `DS4_XS_IDLE` calm looks (room to move, nothing movable, e.g. every pair refused as "victim too hot"; the settle line
  now also prints the refused-pair and no-free-table-entry counts).
* `xs_tick`'s candidate and victim loops use the integer targets and the roles; a layer is never taken below `ceil(0.5 mean)`
  nor given above `floor(2 mean)`. `DS4_CHECK_SWAPS`, the pool of failed-copy slots and all failure handling are untouched.
* Load, "what the floors left": the leftover whole experts are handed out round-robin (one per eligible layer per round, layer
  order) instead of layer after layer (the first layer ended with ~40 against a mean of 7.4). Same total and budget test;
  `cpu_only` and `mtp` layers are not touched. (Committed together with the controller fix.)

### Self-test (no GPU): `DS4_XS_SELFTEST=1`

Runs once at the first group's expert placement during load (`=2` exits the process right after the verdict: code 0 on PASS,
1 on FAIL). Built-in example: 28 layers, counts 17x6, 6x7, 4x8 and one of 39 (215 in all, mean 7.68), miss shares
`0.37 + 0.52 x ((11 i) mod 28)/27` (0.37..0.89; layer 0 the lowest, layer 5 the highest). It prints one line per layer (share,
factor, count, target, count after the plan), one line per planned move, then a verdict line: total conserved (targets and
after both 215), every count within 4..15, layer 0 gives its whole surplus (to its target), the highest-share layer gains, layers
with share 0.80+ end at or above `floor(mean)` (7), only donors give and only receivers take; then
`ds4 XS-SELFTEST: PASS` or `FAIL`. Expected: layer 0 target 4 or 5, gives ~34-35 slots; receivers are the layers with factor
above ~1.05 (targets 8..11, counts 6-8), served from the highest factor down. Not run by me (no building allowed).

### Ring / lend: still refused, and exactly why

A same-layer swap coexists with the ring and lend because it touches only the layer's own slots, and ring/lend only fill
experts with `slot < 0`. A cross-layer move writes into a slot that another layer's table entries and in-flight ring writes may
still name, and the ring's guards are not strong enough for that:

1. **Ring thread stale write (check then write).** The ring thread's free item re-checks `l.slot[e] == slot_seen` under
   `ring_mu`, releases `ring_mu`, and then does the table `cudaMemcpyAsync` on `ring_st` (value = the old slot's address, computed
   at queue time with `slot_addr`). `xs_queue` runs under `ring_mu` (inside `cache_tick_swaps`) and gives the victim's slot to
   another layer; a write that passed its check just before lands on `ring_st`, unordered with `xs_queue`'s zeroing on the layer
   stream, and leaves the donor's table entry pointing into a slot that now holds the receiver's expert: the donor's kernel then
   reads another expert's bytes, silently. The same window exists for same-layer swaps, but there the slot stays the same layer's
   and it needs a ring-owned resident expert (rare); across layers the damage is another layer's weights. The same holds for the
   `ring_ahead_drain` / `ring_evict_ahead_slot` records (value captured at queue time).
2. **card_n**: a cross move changes the resident count of two layers; `xs_queue`/`xs_finish` do not maintain `card_n` (the
   stand-in failure model reads it), while `lend_publish`/`ring_reap` assume they keep it right.
3. **DS4_LEND**: `xs_finish` does not do what `cache_tick_swaps` does for a receiver expert that has a lent copy
   (`lend_of[l][in] >= 0`: `card_n -= 1`, `lend_of = -1`); left set, `lend_reclaim` later zeroes the table entry of an expert that
   is now resident (`host[in]` is null), and the CPU lane would read a null host copy. The candidate filter would also have to skip
   `lend_has(l, e)`.

To lift it: (a) a "table write in flight" marker published by the ring thread under `ring_mu` before it releases it and cleared
after the CUDA call plus an event/sync; `xs_queue` refuses a victim that has a marker or a queued item in `ring_q`/`ring_aq`
(scanned under their locks) and syncs `ring_st` as well as the layer stream before it reuses the slot; (b) `card_n` updates for
both layers; (c) the `lend_of` handling in `xs_finish` and `lend_has` in the candidate filter; (d) a test with `DS4_CHECK_SWAPS`
plus a periodic table-versus-slot audit under ring+lend. None of it is written: a wrong write here is silent corruption, so the
refusal stays (its log line names DS4_RING and DS4_LEND separately).
