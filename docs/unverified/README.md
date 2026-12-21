# Unverified: DeepSeek RAM store growth under DS4_RING_PIN (relay edits)

Patch: `relay-ds-store-growth.patch`, taken verbatim from the uncommitted diff of
`src/dsv41/ds4_main.cpp` and `src/dsv41/ds4_store.hpp` in the `living-ds` working tree
(base commit 449b0bf6b). It is saved here for reference only. It is NOT applied to any tree.

## What it does

- `ds4_store.hpp`: a frozen store (`frozen_`, set by `Cfg::force_pregrow`, i.e. DS4_RING_PIN) no longer
  grows from the lane's `take_slot`. Growth happens only through `set_growth` on the host thread, which
  registers new chunks under `growing_host_` (mu_ held). `take_slot` returns false for a frozen store
  that is not currently growing.
- `ds4_main.cpp`: an APPENDS relay read sets stand-ins-only for its own request. An RAII guard
  (`StandinOnlyOff`) clears it on every exit, including a throw, so no other prompt keeps the
  stand-ins-only mode.

## Status

Built as part of the living-ds working tree. Never verified end to end: no run on the GPU, no
A/B, no answer check.

## Why parked

It belonged to the concurrent donor-read path (donor read while the host runs). That path was dropped
for the sequential hand-off design (project_sequential_handoff_decision, 20 Dec): the donor and the host
do not run at the same time, so store growth under a pinned ring is not needed. Keep the patch in case
the concurrent path is reopened; check it against the then-current store code before use.
