# Long-session decode slowdown (issue #9): analysis

Branch `slowdown-9`, based on main 3fa0dce5f. This is an analysis from reading the code and the issue thread. Nothing here was built or run. The only code change is one opt-in diagnostic counter (`STRATA_RAM_STATS=1`), which changes no decision.

Issue: "Decode speed falls during a long agent session (63.7 -> 38.0 tok/s in an hour): the RAM set of experts stops following the conversation", reported by jonotonfoto on Windows 10, RTX 4080 SUPER 16 GB, 64 GB RAM, Qwen3.8-Flash-Next UD-Q4_K_XL, `--resident-budget-gib 38 --adapt-async 1`, context 128,000.

## What the issue reports (numbers as the user measured them)

- The VRAM hit share stays near 85%. What grows is the file tier: file blobs per token 2.5 -> 26.6 on the same 78,150-token request, restart versus long session. Decode fell 64.0 -> 23.7 tok/s.
- A restart restores the speed on the same conversation, so the state that changes is the engine's, not the conversation's.
- The user's fork fixes that cover part of it: a cancelled prompt read no longer drives the end-of-read slot plan (`STRATA_TAIL_GUARD`, already on by default in this tree at `src/program/generate.cpp:2648-2651`), and a per-request RAM line (`STRATA_RAM_STATS`, already in this tree). The fork's other opt-ins (`STRATA_RAM_UPKEEP_GAP`, `STRATA_RAM_ADAPT_FILL`, `STRATA_RAM_ADAPT_KEEP`) are not in this tree.
- The maintainers (comments on #9) took the cancelled-read guard and the RAM line into v1.3. They did not reproduce the decline on Linux (56 turns, about 22K generated tokens, no compression, no `--adapt-async`). They state that causes 1 and 2 of the user's list do not occur on their Linux setup because they run neither `--adapt-async` nor `STRATA_RAM_ADAPT`, and that on Linux the look-ahead promotion refills freed RAM places (5,995 released, 6,272 published in one long session). They also corrected their own earlier guess: in two slowed Linux sessions the RAM tier gave nothing back in the late part.

## The mechanism that matters: what refreshes the RAM tier in a session

The RAM tier (`complement_offsets_`, "a place per expert") is chosen at start. In a session it changes only in three ways:

1. Look-ahead promotion. A predicted expert is read into a free RAM place by an io worker (`promote_read`, `src/core/expert_source.cpp:4916`), queued (`promo_q_`, capped at `kPromoQueueMax = 32`, line 4922), and published by the serve loop in `publish_promotions` (line 5043). Publishing also releases up to 4 cold experts of a starved layer (usage below 1.0, lines 5070-5095).
2. Give-back and unpark under memory pressure (`give_back_ram`, line 5114; generate.cpp:13782 and 13797). In this tree the give-back body is Linux-only (`#if defined(__linux__)`, `#else return 0` at line 5255-5258) and is refused when the tier is pinned or registered (`can_give_back`, `include/strata/core/expert_source.hpp:928`).
3. The conversation fill (`STRATA_CONV_FILL`, line 4981 ff.). Opt-in, off by default (`src/prefill/prefill.cpp:2672`).

Everything else (usage counters, the adaptive VRAM tier, the look-ahead learner) decides which experts are predicted or which VRAM slots are swapped. None of it moves a RAM place by itself.

## Hypotheses, with evidence

### H1a. The RAM tier is not refreshed in the session (the top candidate)

This covers two independent blocks in this tree that give the same symptom: the tier stays at its start choice while the conversation moves away from it, so file reads per token rise and a restart (new start choice, empty queue) brings speed back.

- **Block A: no promotion on Windows.** `FileExpertSource::set_io_prefetch` has a Linux-only body (`src/core/expert_source.cpp:711-717`: `#if defined(__linux__)`). Promotions are only issued from the io worker path (`expert_source.cpp:1125-1126`) and from the opt-in conversation fill (line 5021-5022). Without io workers there are no promotions and no in-session RAM change at all. `promo_on_` also needs `io_overlay_active()` (`include/strata/core/expert_source.hpp:1157`). The maintainers confirmed this is still open (cause 4 in their comment). If the user's build behaves like this tree, the `work done` line has no `promoted` clause (generate.cpp:18246-18259 only prints it when `lookahead_promote()` is on).
- **Block B: the publish step runs almost never while an asynchronous round is in flight.** The publish of promotions is gated by `(!ajob || astate == AState::Idle)` at `src/program/generate.cpp:17508`. With `--adapt-async 1` (`ajob` set, generate.cpp:11870) the adaptive round is a state machine (`AState`). Its `Idle` state is transient: at the end of a round (lines 12119 and 12185) the next round starts at the same boundary when one is due (`adapt_tick`, the `Idle` case at 12060-12061: `if (drain || a_win - a_last < adapt_every) return true;`). With the default `--adapt-every 1` (generate.cpp:870) a round is due at every window, so the check at 17508 sees `Idle` only in the rare paths. The user's own counter (in the issue body) showed the upkeep idle before only 6 of 1,234 windows, under the same rule. The RAM upkeep for `STRATA_RAM_ADAPT` has the same gate (line 17525).
  - Consequence: free places are taken by `promote_read` (which does not check `astate`) and read from the file, but they are not published; `promo_busy_` stays set; the queue fills to 32 and `promote_read` then returns early without a count (line 4922). After that, look-ahead promotion stops silently. The RAM tier stops following the conversation. Places released by refills and unparks stay empty; the user's fork counted 1,397 of 12,956 places empty after 33 requests in a live session.
  - Why this is the most likely driver: it is a state that persists for the whole session and only a restart clears it (the queue, the busy flags, the start choice). It accumulates as the conversation moves.

### H1b. The usage counters never fade (the issue's literal hypothesis): refuted as an hour-scale cause

- The counters fade. `drive.d.usage` is multiplied by `adapt_decay` (default 0.7, generate.cpp:871) at each round start (generate.cpp:12069, async) and at each synchronous round (line 11782), and after each ADAPT round (line 19327). Half-life is about 2 rounds (0.7^2 = 0.49).
- So the in-session counters forget in a few windows. They cannot hold an hour of history, and a restart resets them to zero (generate.cpp:10744), which would not by itself change the RAM set in an hour.
- The cumulative `heat` / saved profile is the long-memory one. It is written at every request end (`save_profile`, generate.cpp:12223) and fades only with `STRATA_PROFILE_HALFLIFE` (`fade_slow`, generate.cpp:10880), which is unset by default, so it does not fade. It is read at start, not during the session. Our notes record that keeping all history measured +9% after restarts, so fading it is not the fix. This affects the next start, not the in-session decline.
- Verdict: the counters are not the hour-scale state. They matter only through H1a (the victim rule `usage < 1.0` at line 5084 and the swap choice).

### H2. Non-look-back (GDN) layers are not covered by the look-ahead: refuted

- The look-ahead node predicts layers l+1 and l+2 from each layer's MoE input ("this layer's MoE input", `src/core/verify.cpp:3500-3516`). The CPU path does the same per MoE layer (`src/core/expert_source.cpp:6993-6994`, in `expert_pool_dispatch_multi`, line 6856). None of this tests the layer kind; a grep for `gdn`/`qsa` in the look-ahead and dispatch code finds nothing.
- The GDN recurrence state is fixed size, so its per-token cost does not grow with context (`gdn_snapshot_bytes`, generate.cpp:5111-5112, uses the state size, not the context).
- The user's own A/B at the same 110-112K context stayed at 60 tok/s with the variables on and fell to 38 with them off. A per-token cost that does not depend on the variables cannot produce that gap.

### H3. K/V growth (attention or K/V streaming with context): low

- The K/V streaming counters are cumulative: `KV streaming: X% of block reads hit VRAM, Y MiB read from RAM` (generate.cpp:18604-18608, printed only when `kv_mode == 1`). Their share can change with context, but they do not change which expert blobs are read.
- The metric that rose in the issue is file blobs per token (an expert metric), not K/V bytes. At constant context the user's variables-on arm held about 60 tok/s while the variables-off arm fell to 38, so context alone is not the cause.
- The check is in the measurement plan below. It is not settled by the code.

### H4. A learner that stops (look-ahead learner, prompt-tail plan): low, but it is a stall, not a stop

- The prompt-tail plan is the cancelled-read guard, already default on (generate.cpp:2648-2651, applied at generate.cpp:16476-16501). It fires only on cancelled reads, which the user's load does not show.
- The look-ahead learner (`STRATA_LA_LEARN`, default auto/on, verify.cpp:139-140) has static gates (verify.cpp:2764-2770) and a constant Adam rate (`kLaLr = 1e-3f`, native_router.cu:1908). I found no time- or count-based stop.
- The predictions are produced every window, but in H1a their promotions are never published. So the learner keeps working while its output stops reaching the RAM tier. The per-request `work done` line (`promoted`, `promotion hits`, `promotion skips (no place)`) shows that.

### H5. The RAM tier gives experts back under memory pressure (the maintainers' current theory)

- In this tree the give-back runs only on Linux, when `available < floor + margin` (generate.cpp:13782). It is refused when the tier is pinned or registered (`can_give_back`). On Windows it returns 0. The unpark (generate.cpp:13797) only returns places to the free list; they are refilled only by a publish, so H5 and H1a combine.
- The maintainers' own evidence for Linux says the give-back did not explain their two slowed sessions.
- Rank: below H1a. It is a Linux-only candidate in this tree and needs the publish path to refill anything.

## Ranked list

1. **H1a, the RAM tier is not refreshed in the session.** Block A (Windows: no promotion at all in this tree) and Block B (`--adapt-async`: the publish step waits for an `Idle` round, which almost never comes with `--adapt-every 1`). Evidence: expert_source.cpp:711-717, 1125-1126, 4922, 5043; generate.cpp:17508, 12059-12061, 12119, 12185, 11870. Log lines that show it: the `work done` line (`promoted` clause present or absent, `promotion skips (no place)`), `RAM stats` (`experts held in RAM`, `places free`, `idle N times and busy M`, and the new `windows had promotions waiting` line below).
2. **H5, give-back and unpark (Linux only in this tree).** Log line: `RAM below the floor plus margin ... the RAM tier gave back`. It shrinks the tier and leaves places that only a publish can refill.
3. **H3, K/V streaming with context.** Log line: `KV streaming: ... MiB read from RAM` (cumulative; take the per-request delta). Settled by the context test in the plan.
4. **H4, learner or prompt-tail stop.** Low. Shows up as a falling promotion-hit share, which needs promotions to run.
5. **H1b, usage counters never fade.** Refuted as an hour-scale cause (they fade by 0.7 per round). Kept only as the input of the victim rule.
6. **H2, GDN layers not covered.** Refuted by code and by the user's constant-context A/B.

## Measurement plan (one long session, existing lines only, no code change)

Run the user's load (or `hermes_sim.py`-like append-only turns with compressions) once, with the build that has the `STRATA_RAM_STATS=1` line (v1.3 or this branch). Do not set `STRATA_TAIL_GUARD=0` or any other variable.

Record for every request (one line per request from the log; sample every 10 requests only if the log is too big):

- From `DONE <generated> <prompt> <prompt ms> <decode ms> ...`: context = prompt + generated; decode tok/s = generated * 1000 / decode ms; file blobs per generated token (the field right after RAM blobs); RAM blobs per generated token; hits / lookups.
- From `strata serve: work done:`: `promoted N, promotion hits N, promotion skips (no place) N`. If the `promoted` clause is absent, promotions are off on this build (H1a Block A).
- From `strata serve: asynchronous adaptive tier: N rounds`: the cumulative round count; rounds per request divided by windows per request. About 1 per window means rounds are always in flight.
- With `STRATA_RAM_STATS=1`: `RAM stats: N experts held in RAM, M places free; ... idle I times and busy B`, and the `windows had promotions waiting ... held back` line (this branch; zero or absent on v1.3).
- `KV streaming: ... MiB read from RAM` (if kv_mode 1): the per-request delta divided by generated tokens.
- `RAM below the floor plus margin ... gave back` lines (H5): count and bytes.

How to read it:

| Observation | Points to |
| --- | --- |
| `promoted` absent; RAM held flat from the start | H1a Block A (no refresh at all) |
| `promoted` present, `promotion skips (no place)` rising, places free rising, `busy` >> `idle`, `held back` rising | H1a Block B (publish gated) |
| RAM held falling, `gave back` lines present before the falls | H5 |
| Rounds per window about 1, `idle` about 0 | the round is always in flight (confirms the gate) |
| File blobs per token rising while `promoted` stays healthy and places are full | the start/refresh choice is wrong for the conversation (victim rule, H1b-type) |
| Decode tok/s falls at constant file blobs per token and constant RAM held, with KV MiB per token rising | H3 |
| Decode tok/s falls with neither blobs nor KV changing | per-miss I/O latency (H2-type cost is fixed; look at read time per blob) |

Three decisive runs inside the same session (each is a single request, compare like with like, distinct prompts so the prompt cache does not answer):

1. **Restart test.** After the late part, restart the engine and send the same late request. If speed returns and RAM held is back to the start value, the in-process tier state is the cause (H1a or H5), not the counters (which forget within a few windows).
2. **Context test (H3).** Send a request of about 100K context right after the restart, and one of the same context in the late session, with the same file blobs per token. If the fresh one is equally slow, context is the cause. If it is fast, the state is.
3. **Platform check.** Compare the `work done` line of the Windows build with a Linux build of the same commit; the `promoted` clause decides Block A.

## Missing counters

- Added on this branch (under `STRATA_RAM_STATS=1`, off by default; `src/program/generate.cpp`, 5 lines): `rs_pub_wait`, the windows in which promotions were waiting while an adaptive round was in flight (the publish held back). It is printed as its own line, only when it is non-zero. The existing `RAM stats` line is unchanged. It settles Block B.
- Proposed, not added: a count of promotions dropped at the queue cap (`promote_read`, expert_source.cpp:4922, returns without a count when `promo_q_` is full). It is the silent stop in H1a Block B and is not visible today.
- Proposed, not added: a count of promotion reads that found no place and no victim, per layer (the `promo_starved_` total is not printed).

## Fix proposals (not implemented)

Nothing here is clearly safe enough to ship without a run: each one changes when the job thread and the serve thread touch the RAM copy.

- **F1 (Linux, `--adapt-async`): publish at the round boundary.** At the `Commit` step (generate.cpp:12185), after `astate = AState::Idle` and before the next round starts, call `publish_promotions` once under the same conditions as line 17508. The job thread has finished there (`a_ready(drain)` has returned), so the copy it reads is not in use. The invariant to check first: `a_pick` and the copy-in read `complement_offsets_` only through snapshots (`a_usage`, `a_res`). A `STRATA_RAM_UPKEEP_GAP`-style tick (the maintainers' fork) is the same idea one step earlier; integrate it, do not replace the gate.
- **F2 (Windows): a promotion path.** `set_io_prefetch` is Linux-only. A Windows read-ahead worker (or a synchronous promote on the serve thread for the few predicted experts per window) is the only way to get any in-session refresh there. It is a port, not a small change.
- **F3 (counters):** the two proposed counters above, to make the H1a decision from one session without guessing.

Not proposed: a change to `adapt_decay` or the usage counters. They already fade, and changing them would not touch the placement that persists.

## Risks and unknowns

- The user's build is HotRod 0.1.45 on Windows; this tree is main 3fa0dce5f. Line numbers here are for this tree. The `work done` line and the `RAM stats` line are the ones to check on the user's build first.
- The maintainers' Linux runs with no `--adapt-async` did not show the decline in 56 turns. That is consistent with H1a Block B (the gate is only in the async path) and says nothing about Block A.
- The "idle 6 of 1,234" figure is the user's count on his fork, quoted from the issue. In this tree the same counter is `rs_idle`/`rs_busy`, printed with `STRATA_RAM_STATS=1`; it has not been measured here.
- No measurement was made in this analysis. The ranking rests on the code paths above and on the numbers reported in the issue.
