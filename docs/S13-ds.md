# S13 on the DeepSeek engine: read-ahead order and learner timing

Branch `ds-s13`, from `ds-int`. Source: Qwen engine commits on main (`/home/Projects/Strata-edge0`), listed in
`docs/PORT-CANDIDATES-28NOV.md` (S13). Qwen's measured result for the order: about +2%. Nothing here is compiled or run
in this worktree (the lead builds and tests).

## Switches

| Switch | Default | What it does |
|---|---|---|
| `DS4_RA_ORDER` | **on** (`=0` off) | Read-ahead guesses are read in deadline order: the lowest target layer first, then the freshest look-ahead, then the first queued. `=0`: the queue's own FIFO order (the DeepSeek code as it was). |
| `DS4_RA_YIELD` | off (`=1` on) | No guess starts while a demand read is in flight (in-flight yield). Opt-in: no Qwen measurement recorded for it. |
| `DS4_LEARN_TIMING` | off (`=1` on) | Two learner changes: the decode stream is created at the greatest CUDA stream priority (the learner's batch stream stays at the default, which is the least), and a frozen leader trains every 4 windows, then 8 after 2000 more picks, then 16 after 4000 more, back to 4 at once on a recent hit-rate drop. |

Why `DS4_LEARN_TIMING` is off: the Qwen record (main's `docs/SPEC-adaptive-la.md`, commits db8a29093 and 5025cb55f) has
no measured win for either change, only "default on" in the commit messages. The rule is default on only after a win,
so it stays opt-in until an A/B on this box says otherwise. To flip it, change the default in `la::timing_on()`
(`src/dsv41/ds4_lalearn.cu`).

Neither switch changes answers. The read order only changes when a guess is read. The learner's leaders decide only
which experts the read-ahead fetches (and the ring fills, which read the same bytes); a lane's sums are placed by
slot (ds4_model.cu, "their slots, so the sums, stay the same"), so the order in which a lane computes its experts
does not change the result. The cadence changes the learner's weights, so the guesses' hit rates change, and with
them the timing, not the tokens.

## Per commit

### 655acb19c (decode read-ahead: arrival counters, next-layer-first order, yield, trained predictor)

- **STRATA_IO_EDF -> DS4_RA_ORDER: ported, default on.**
  - Qwen: a worker takes the guess for the lowest target layer; freshest look-ahead among equals; first queued among
    equal look-aheads. Stale guesses dropped.
  - DeepSeek had a FIFO guess queue (`IoQueue::ql_`, push back, pop front). The look-ahead (`ahead_ask`) queues the
    layer's guesses in the order li+1, li+2, li+4, so FIFO differs from the deadline order in one place: a dist-4 guess
    from the older request is read before a fresher dist-2 guess of the same layer. The order now follows the deadline.
  - Stale drop: already on the DeepSeek side (`ExpertStore::cancel_stale(li - 1)`, called per layer request). Stale
    guesses are flagged and dropped unread by the worker, so the order does not drop them again.
  - Files: `src/dsv41/ds4_pool.hpp` (`IoQueue::Job::from`, `IoQueue::edf_pick()`, the worker's guess branch, the
    constructor's `env_switch`), `src/dsv41/ds4_store.hpp` (`prefetch(..., from)`, `start_fill(..., from)`,
    `ra_order_on()`, `ra_order_counts()`), `src/dsv41/ds4_model.cu` (`ahead_ask`: passes `li`; `serve_lane`: the
    1024-window line; `Impl::ra_wins`).
  - The guess reads carry `from` = the requesting layer. Preloads and other untagged guesses go after the tagged ones,
    in FIFO order, as the Qwen code does.
  - The demand reads (`q_`) and the prompt chunk queues (`c.io`, `flow_pump`, which push demand reads only) are not
    affected.
- **STRATA_IO_PF_YIELD -> DS4_RA_YIELD: ported, opt-in.** `IoQueue::demand_busy_` counts demand reads taken and not
  done (under `mu_`); the guess gate waits for it to reach 0 when the switch is on. DeepSeek's demand reads are already
  first in the queue (`q_` before `ql_`), so the switch only adds the in-flight part. Qwen recorded that yield has no
  effect with DEMAND_FIRST (d88ed4ff6); DeepSeek always has demand-first, so this is not the same comparison. Opt-in
  until measured.
- **STRATA_IO_ARRIVAL: not ported.** A diagnostic that classifies each demand blob by what the read-ahead had done for
  it. It changes no read. The DeepSeek store already counts `prefetched`, `prefetch_used`, `prefetch_wasted`, `cancelled`
  and `fails`, and the EDF counters (`guess reads`, `taken out of queue order`) are the new verification. Porting the
  arrival split means new bookkeeping inside the store's claim path; not worth it for a diagnostic.
- **STRATA_LA_MODEL: not applicable to S13.** It loads a trained per-layer linear predictor as the next-layer guess
  source (`tools/predictor/export_la_model.py`). That changes what is guessed, not the order or timing of reads. The
  DeepSeek learner (`ds4_lalearn`) is its own guess source and is already on by default.
- **Rank-major order in the GPU-predict path (`expert_pool_dispatch_multi`): not applicable.** That path is Qwen's.
  The DeepSeek look-ahead (`ahead_ask`) loops tokens outside ranks. For decode (T = 1) that is the same order. For
  T > 1 a rank-major order would change which experts get a read, because the duplicate check (`fl[e] & 8`) and the
  tail gate depend on the first rank that asks for an expert. That changes the set of reads, so it is not done here.

### d88ed4ff6 (read-ahead: review fixes, one window per layer descent, YIELD + DEMAND_FIRST note, casts)

- **Not applicable.** Its fix is to `FileExpertSource::route_layer`'s window counter (`io_win_`), which the Qwen queue
  uses to tell which guesses are stale. DeepSeek's stale rule is per layer (`cancel_stale(li - 1)`), so a second group
  of the same layer (the `--spec-split` case) cancels nothing it should keep. There is no window state to fix. The
  YIELD + DEMAND_FIRST note (no effect in that combination) does not apply: DeepSeek has a single demand-first queue.

### db8a29093 (decode streams at the greatest priority, the learner's batch at the least: STRATA_LA_PRIO)

- **Ported under `DS4_LEARN_TIMING` (opt-in).** `la::decode_stream_create()` (`src/dsv41/ds4_lalearn.cu`) is used for the
  decode stream `Dev::st` (`src/dsv41/ds4_model.cu`, the device setup). With the switch on it is created with
  `cudaStreamCreateWithPriority(..., greatest)`. The learner's side stream (`LaLearn::side`) is created at the default,
  which is the least priority on CUDA, so it already is the least. The switch off: `cudaStreamCreateWithFlags` as before.
- Result-neutral: only the GPU's order of work changes. The batch still waits for its window's event and the next window
  still waits for the batch's done event.
- Not the same as Qwen's version: Qwen also prioritises its shared-expert stream and its piped-concurrent path. The
  DeepSeek side has one decode stream per device on the window graph, so that is the one set.

### 5025cb55f (frozen leader's cadence backs off; batch not launched when no set trains: STRATA_LA_CADENCE)

- **The cadence: ported under `DS4_LEARN_TIMING` (opt-in).** `ds4_lalearn.cu`:
  - `la_b_decide_k`: per (s,d), the period `cad[sd]` and its origin `cad_base[sd]`. Live: 1. Frozen: 4 until 2000 picks
    past the origin, 8 until 4000, then 16 (`kCadStep`, `kCadMax`). The origin is the freeze, or a recent drop: the
    leader's recent hit rate (500-pick window, at least `kCadMinRecent` = 100 recent picks) below its long-run rate by
    the Newcombe 90% bound (`la_diff_lo`, the same test the decision uses) sets the origin back to now.
  - `la_b_prep_k`: a frozen leader trains when `tick % per == 0`. With the switch off, `per` is 4, as before. The cadence
    only removes training windows, never adds them.
  - Counters `ntr[0]` (sets trained, with the cadence on) and `ntr[1]` (frozen-leader windows the cadence held back
    beyond the every-4th rule).
- **The host launch gate (no batch launch when no set trains): not ported.** Refused. The DeepSeek batch runs once per
  decode token (`la::post_launch` is called with n = 1 from the token's window), and the decode runs at about 5 tok/s
  on this engine (the DS ring measured 5.2-5.3 tok/s on 31 Oct). The gate would skip about eight tiny kernel launches per
  token, tens of microseconds in a ~200 ms token. Doing it needs a host-mapped flag that the decide kernel writes and
  the host reads before the batch of the previous token has finished, which is a race to design and test. The gain
  does not justify it. The kernels still early-exit on the `act` flags, so nothing trains that should not.
- The stats line (`trained N of M windows, cadence median 8` in Qwen) became
  `ds4: look-ahead learner timing: N windows, X sets trained, Y frozen-leader windows held back by the cadence`
  (`report()`), once per 1024 batches (`LaLearn::posts`, `say`), printed with the next report (every 2 minutes, and at
  exit). The report is the only place that waits for the batch, so the counts are current when it prints.

### b3185dc05 (scoring and cadence run every window; only the training kernels are gated)

- **Not applicable: already the DeepSeek design.** Every batch runs rank, score, prep, grad, upd_b, upd_a, decide and
  reinit (`la::post_launch`). Training is gated per set by the `act` flags in `la_b_prep_k`. The Qwen commit moved
  Qwen to that state; DeepSeek never had the gated scoring.

### 74218bc23 (hotrod-edge0: the learned look-ahead starts by itself for a latent pack)

- **Not applicable.** The DeepSeek learner is already on by default: `STRATA_LA_LEARN` unset means on
  (`ds4_model.cu`, "on unless STRATA_LA_LEARN=0"), and the saved file is loaded when present. The Edge0 auto rule
  has nothing to change here.

## Log lines (what to look for)

Start, when the read queue is in use (`--ssd-cache`, the store exists):

- `ds4: S13 read-ahead: order next layer first (DS4_RA_ORDER), yield off (DS4_RA_YIELD)`
  (`order queue order` with `DS4_RA_ORDER=0`; `yield on` with `DS4_RA_YIELD=1`)

Every 1024 windows (a window = a layer-0 request, one token or prompt chunk), while the order is on:

- `ds4: read-ahead order: N guess reads, M taken out of queue order (next layer first), W windows`

Learner, with `DS4_LEARN_TIMING=1`:

- at alloc: `ds4: S13 learner timing: on (DS4_LEARN_TIMING): decode stream at the greatest priority, frozen leaders train every 4, 8 or 16 windows`
- every 1024 batches, printed with the next report: `ds4: look-ahead learner timing: N windows, X sets trained, Y frozen-leader windows held back by the cadence (DS4_LEARN_TIMING)`

The existing `ds4: look-ahead learner:` report lines are unchanged.

## Test

1. Order acts: a run with `--ssd-cache` and the default switches. The read-ahead order line must appear every 1024
   windows, and `taken out of queue order` must rise. If it stays 0, the queue never had a guess behind another (check
   `guess reads` too: it should rise with the look-ahead).
2. Order is result-neutral: the same prompts at temperature 0 with `DS4_RA_ORDER=0` and with the default. The answers
   must be identical; only the read timing differs. Compare the tokens per second on repeats, never on one draw. Use
   distinct prompts per arm, so the prompt cache does not answer one of them.
3. Learner timing acts: `DS4_LEARN_TIMING=1` on a long run. After a freeze (2000 picks), the `held back` count must
   rise. The `sets trained` count must fall relative to `DS4_LEARN_TIMING=0` over the same windows.
4. Learner timing is result-neutral: with greedy decoding the answers must match `DS4_LEARN_TIMING=0`. Its effect is
   on the look-ahead's hit rates and on the decode's timing only.
5. `DS4_RA_YIELD=1` acts only on the in-flight overlap; its effect on tokens per second is unknown until measured.

Risks:
- The order change is on by default and has not run on this engine. Its cost is a scan of the guess queue under the
  queue's lock, once per guess read. The queue holds a few hundred jobs at most, so this should be small, but measure
  it (`busy_ms` and the decode tokens per second).
- Stale guesses for the current layer are picked before the others (they are the lowest layer), and are then dropped
  unread by the worker. That is quick, but it does use a worker's turn.
- The cadence holds back a frozen leader's training: if a leader's hit rate falls in a way the drop test misses, its
  predictions stay stale for up to 16 windows. The test needs 100 recent picks (`kCadMinRecent`).
- The decode stream at the greatest priority can take the SMs from the learner's batch. That is the intent (the batch
  runs on what is left), but a learner-heavy run could see its batch finish later (the `main stream found the batch
  pending` counter shows it).
- The 1024-window learner line is printed with the next `report()`, which runs every two minutes and at exit. A line
  can be late, not lost.
- Not compiled. The lead builds; expect to fix any compile error in the new code first, most likely in
  `ds4_lalearn.cu` (the cadence block in `la_b_decide_k`, the new `LaBatch` fields).

> Update 29 Nov: DS4_LEARN_TIMING is ON by default (main's STRATA_LA_PRIO and STRATA_LA_CADENCE are default on; `=0` turns it off). DS4_RA_YIELD stays off by default, as main's STRATA_IO_PF_YIELD does. DS4_RA_ORDER is on by default.
