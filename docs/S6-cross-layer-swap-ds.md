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
