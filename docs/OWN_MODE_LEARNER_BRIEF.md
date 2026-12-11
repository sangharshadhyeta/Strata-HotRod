# Own-mode learner: owner requirements (read before docs/OWN_MODE_LEARNER.md)

These are the owner's decisions. The design note is advice; where they differ, this file wins.

1. **Live learning only.** The learner runs inside serving, on real decode windows, as running statistics. No separate training run,
   no stored sample set that is trained later, no offline step before or after serving. A kept change is applied at a window
   boundary and logged (what changed, by how much, the evidence). The prompt read shares the entry and mixer kernels, so an update
   is never applied during a prompt read.
2. **No forced looping.** The loop must run only where the extra pass adds value.
   - Skip pass 2 (and later passes) for a token or chunk where it has nothing to add. Candidate free signals: the latent step norm
     `||m1 - m0|| / ||m1||` already available at pass-1 entry; a learned entry gate that is at zero.
   - The skip rule is itself learned live and is switched on only where the measured stand-in error does not get worse (same paired
     test and held-out check as the other parameters). If that cannot be shown, the pass runs.
   - Skipped passes must also skip their cost (the core layers, their expert reads and the stand-in work), not just their output.
   - Report per run: the share of tokens that skipped, the stand-in error with and without the skip, decode tok/s against the no-loop
     engine and against always-looping.
   **This is an engine feature, not only an own-mode learner part.** It applies to the borrowed file adapter as well as `own`, is
   off by default, and turns on only after it is measured (below). Facts from reading verify.cpp (coordinator, 12 Dec):
   - A decode window is one static plan of steps (`stp.pass`, layer, `run_workspace_entry`, `run_cross_pass_mixer`, ~verify.cpp 3180-3230),
     built on the host and run as a CUDA graph. The finest skip that fits without breaking the graph is **per window**, decided on the
     host before the plan is built, from the previous windows' measured signal. A per-token skip inside a window would need a device-side
     predicate in every core layer; do not start there.
   - **State consistency (the real risk).** The later passes own extra recurrent-state slots and KV (`loop_extra_gdn_slots`, the
     pass-2 attention KV). A skipped window leaves those slots without that window's tokens, and later passes read them. Before any skip
     is allowed, decide and test how that is handled (e.g. skip only whole stretches and refill by running pass 2 on the stretch's
     tokens when it resumes, or carry the pass-1 state forward). A skip that corrupts later tokens is a degradation and is not allowed.
   - **First stage is measurement only, no behaviour change:** per window, record the step norm `||m1 - m0|| / ||m1||` at pass-2 entry
     and, when pass 2 runs, `||m2 - m1|| / ||m2||` and the stand-in error, to see whether the first predicts the second. If it does
     not, the skip rule has no signal and the work stops there and says so.
   - **About page (owner, 12 Dec):** the skip gets a row in serve/engine_switches.py next to the other loop rows, added in the SAME
     change as the engine flag (no dummy items): `STRATA_LOOP_SKIP` = off (default) | measure | on, "applies only when a loop adapter
     is loaded" (borrowed adapter and own mode both). Check how the existing loop rows are written and copy their form and wording rules.
   - Skip decision lives behind one flag (off by default), uses id-free numeric signals only, and logs every switch of state.
   - **Own mode also chooses the number of passes (owner, 12 Dec).** After the skip stage works, generalise it from "run pass 2 or not"
     to a depth: `--loop-passes N` becomes the CAP (own mode allocates parameters, recurrent slots and K/V for N passes; unused passes are
     identity), and after each pass the engine decides whether another is worth running, per window, from the step norm
     `||m_k - m_(k-1)||` against a threshold learned live. It turns on only where the stand-in error does not get worse, and it skips the
     cost of the passes it skips (core layers, expert reads, stand-in work). Same state-consistency risk as the skip (every pass owns
     recurrent state and K/V that a short window leaves stale): settle that first. No data exists beyond two passes: measure passes 3-4 first
     (extend the measure report to every later pass, per pass k) and report whether a pass beyond 2 ever pays; if depth 2 is always right,
     say so and stop. Flag form for the About row when built: a value of `auto` for the pass count, added in the same change (no dummy items).
3. **Approved:** the surrogate objective for the closed-form fit (pass-2 state aimed at pass 1's residual per core step; the stand-in
   error stays the live accept check) and stage C2 (low-rank entry). Stages: C1 entry gates (paired ladder), C2 low-rank entry,
   C3 boundary mixer scalars. Add the skip rule (item 2) as its own stage, C0, since it can pay for the rest.
4. **Same settings and legs.** Own mode is selected with `--loop-adapter own` and is driven by the existing About rows and loop
   types 1-7. No About-page change. Types 1, 2, 3, 5 stay at identity and say so at start.
5. **No feature may change or turn off.** Defaults without `own` are unchanged. Every new learner flag is off unless set, until it
   passes the parity bar below.
6. **Parity bar (own mode becomes default only if all hold):** answers correct and read as well as type 6 with the borrowed adapter;
   tokens (tidiness) and decode speed at least as good; prompt read not slower than the no-loop engine by more than the borrowed
   adapter's cost. Otherwise the borrowed adapter stays and the gap is reported. Answers are read by hand, not scored.
7. **Hardware-independent, resources used to the maximum (owner, 12 Dec).** Nothing in own mode or the skip feature may assume one
   machine.
   - Size from what the machine has, measured at start: the scratch chunk (`kChunkTok`, now a constant 256) and the default rank
     (now 128) come from the free VRAM at load (the engine already measures it around the adapter load in generate.cpp, ~4397-4440),
     with the existing flags (`STRATA_LOOP_OWN_RANK`, a chunk override) kept as overrides. Print the chosen values and why in the
     start-up log line. The step bound and the skip threshold are learned from measured signals, not set per machine.
   - No wave-size or block-size assumptions in the kernels: the reductions currently assume 32-thread groups and 8 groups per
     256-thread block (`smem[8]`, `warp_sum_f`). Derive them from the device (warp size, max threads per block) or, where that is not
     possible in this file, refuse to start own mode on unsupported hardware with a clear message. Never silently produce wrong sums.
   - The loop adapter lives only in the CUDA file (no HIP or SYCL version): say so in the start-up refusal on those builds, and keep
     the kernel code free of NVIDIA-only constants beyond what that file already uses, so a port by others stays a translation job.
   - Test on this machine only for now; state in the report that other hardware is untested.
8. **No builds, GPU, 8095 or pushes by the agent.** The coordinator reviews code line by line, then builds and tests.
