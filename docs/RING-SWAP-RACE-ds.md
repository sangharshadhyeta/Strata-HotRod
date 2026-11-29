# DeepSeek ring free against a same-layer swap: a possible stale table write (30 Nov 2026)

Status: analysed by reading, **not fixed, not reproduced**. Nothing here is a proven cause of any observed failure.

## The two writers of one table entry

`Layer::vram_tab[expert]` (8 bytes, a device pointer or 0) is read by the expert kernels. Two host-side paths write it with
`cudaMemcpyAsync` from pinned memory, on **different streams**:

| Writer | Stream | Where | Lock |
|---|---|---|---|
| ring free | `ring_st` | `ring_do`, the "a free" branch (ds4_model.cu, after "re-checked under ring_mu") | tests `ring_own` and `l.slot` under `ring_mu`, **releases it**, then enqueues |
| swap finish / cross-layer swap / lend | the compute stream `devs[0].st` | `cache_tick_swaps` (the `sw.in` / `sw.out` writes), `xs_*`, the lend zeroing | `ring_mu` held while it enqueues |

The ring thread's re-check is correct at the moment it is made, but enqueueing is not execution. Order of events that goes wrong:

1. Ring thread, under `ring_mu`: no newer fill, `l.slot[e] == slot_seen`: proceed. Releases the lock.
2. Host thread, under `ring_mu`: a swap installs expert `e` into a new slot and enqueues its table write on the compute stream.
3. Ring thread enqueues its (now stale) write on `ring_st`.

Two streams have no ordering between them, so the device may run the swap's write first and the ring's stale write last. The table then names the slot the ring freed (or 0 for an expert that is resident): silent wrong weights from that expert until the next write to the entry.
The window is the few microseconds between steps 1 and 3 and needs the same expert freed and swapped at once.

## Why the obvious fixes are wrong

* **Hold `ring_mu` across the enqueue.** Serialises the two enqueues, but not their execution on different streams, so it does not fix it; and the lock is deliberately never held in a CUDA call: the ring stream waits on events that the layer thread records (sticky evict-aheads), so a CUDA call that blocks under `ring_mu` can deadlock against the thread that would record the event.
* **Make the host thread wait for the ring thread inside the tick.** Same deadlock shape if the host thread is the one that records those events.

## Proposed protocol (needs a GPU test; not built)

An **in-flight marker** per (layer, expert), a `std::atomic<uint8_t>`:

1. Ring free: under `ring_mu`, after the re-check, set `marker[layer][e] = 1`. Release the lock. Enqueue the table write on `ring_st`, then `cudaLaunchHostFunc(ring_st, clear_cb, &marker[layer][e])` (a callback that only stores 0, no CUDA call, as `landed_cb` does).
2. Swaps and cross-layer swaps, when they choose `in` or `out` (under `ring_mu`): refuse an expert whose marker is 1 and try it again at a later tick. Nothing waits; a refused swap costs one tick.
3. A swap that was already copied and is only waiting for its table write at `cache_tick_swaps`: if either entry is marked, leave it in `sw_ready` for the next tick (the copy has landed, the write is the only step left).

This reuses the existing pattern (flag cleared by a stream callback, refusal under `ring_mu`), takes no new lock and holds none across a CUDA call.

## How to test it before and after

* `DS4_CHECK_SWAPS=1` plus a table audit after each window: compare every `vram_tab` entry with `l.slot` and `ring_own` on the host. A mismatch is the race; zero mismatches over a long ring + swap run is the evidence that the fix is not needed or worked.
* Add the audit first and run it on the unchanged build: if it never fires in many long requests, the race stays a hazard on paper and the marker is not worth its cost.
* Then implement the marker, rerun the audit, and run the usual default-vs-feature legs (alternated) to confirm no speed change.

## What this does not claim

The 29 Nov request that ended with "router met NaN" at 203K context is not attributed to this race: a build was running at the same time and no audit exists. This race is one candidate among others.
