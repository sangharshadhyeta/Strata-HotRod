# Sequential donor hand-off: Qwen4 host, DeepSeek donor

Status, 20-21 Dec 2026, one RTX 3060 12 GB, 31 GB RAM, NVMe. The short version is in the README section
"Sequential donor hand-off (Qwen host, DeepSeek donor)". This file has the command sequence, the measurements, the
open list with causes, and where the code lives.

Two processes take turns on one card. The Qwen4 host serves as usual. When a request names the donor model, the host
gives its card share to the donor and takes it back afterwards. Nothing runs concurrently on the card.

## What works, what does not

**Works on the card**
- Qwen PARK / UNPARK (engine commands; see the measurements).
- Qwen RAM give-back with hold.
- The GPU K/V map converter (`tools/handoff`), against the CPU path.
- DeepSeek expert arena bands (`DS4_ARENA_BANDS=1`, default off).
- The native hand-off: a chat that fits inside the 256-token tail goes through the whole sequence. The donor answered
  with the right facts, host SAVE, PARK and UNPARK ran, and Qwen's exact answers were correct after hand-back.
- A failed hand-off: HTTP 502, Qwen unparks and keeps serving.

**Does not work yet** (see "Not done" below): the map path for longer chats, the donor using Qwen's freed VRAM, the
donor's long answers, and the concurrent read.

## Configuration

### Host (Qwen4)

Engine flags and environment (PARK refuses without the two environment variables):

- `"vram_elastic": true` in the server config (adds `--vram-elastic`).
- environment: `STRATA_VRAM_COMPLEMENT=1` and `STRATA_DENSE_VMM=1` (`"env"` in the config). The engine refuses PARK
  with the message "dense weights are not parkable" without the dense switch.
- `"slot_save_path"`: the host's own session directory. The sequential mode does not use it.

The `"sequential"` object (checked by `Config` in `serve/sequential.py`; any other key is ignored):

| Key | Meaning | Default |
|---|---|---|
| `model` | the request's model name that routes to the donor | required |
| `donor_url` | the donor server, `http://` or `https://` | required |
| `donor_key` | the donor's API key, if it has one | null |
| `donor_slot_dir` | absolute; must equal the donor's `slot_save_path` (SAVEKEPT / ADOPT files) | required |
| `host_slot_dir` | absolute; the host's SAVE / RESTORE files | required |
| `map_cmd` | absolute path to the hand-off map CLI (`tools/handoff/handoff_map_cli.py`) | required |
| `map_python` | the Python with torch that runs `map_cmd` | `sys.executable` |
| `map_device` | `auto` (GPU) or a CPU device; `auto` is the measured one | `auto` |
| `map_wrapper` | list of strings to wrap the map command (for example a `systemd-run` scope); not verified | null (computed cap) |
| `map_mem_mib` | memory cap for the map, whole MiB | null (computed from free RAM) |
| `map_timeout_s` | timeout for the map subprocess | `DEFAULT_MAP_TIMEOUT_S` (600 in the notes) |
| `donor_timeout_s` | timeout for donor calls | `DEFAULT_DONOR_TIMEOUT_S` (900 in the notes) |
| `tail` | native tail, in tokens, read after the mapped history | 256 |
| `donor_reserve_mib` | VRAM the donor keeps free when it grows (0 = its own floor) | 0 |
| `donor_sampling` | object: `temperature`, `top_p`, `min_p`, ... | 1.0, 0.95, 0.05 |
| `donor_temperature` | older single-field spelling of the temperature | none |
| `card_mib` | VRAM the donor gives back on hand-back | the card's total (nvidia-smi) |
| `ram_mib` | host RAM give-back (`RAM <mib>`); null = no RAM step | null |

The timeouts are options with defaults, not measured values.

The server wires it in `serve/server.py` (`sequential` on the service; `HandoffFailed` becomes HTTP 502). Nothing
changes unless the config has a `"sequential"` object.

### Donor (DeepSeek-V4.1, its own process, port 8097 in the notes)

- Environment: `STRATA_DS4_SLOT_KEEP=1`, `STRATA_DS4_SLOT_MIN=<value used>`, `STRATA_DS4_SLOT_DIR=<donor_slot_dir>`.
  - The notes' setup used 64 (a 259-token head was saved with it; the default 1024 refused it). A value of 1 was set for a later attempt and never run.
  - Use a private slot directory. Do not share the directory with other servers: engine start deletes unmatched files.
- Arguments: `--kv-grow` (the default; the expert arena is elastic only with it; do not pass `--no-kv-grow`).
  The server key `"kv_grow": true` does the same.
- `DS4_ARENA_BANDS=1` (branch `handoff/ds-arena-bands`, default off): two-band expert arena.
- The donor binary must contain the `VRAM` line command (branch `handoff/duo-hook`, commit `e24d3f9a0`, in
  `src/dsv41/ds4_main.cpp` and `ds4_model.cu` `arena_vram`). That command is not in the `ds-v41` build of the measured
  runs: it is the reason `/v1/vram` could not grow the arena (see "Not done").
- Routes used by the hand-off: `/v1/chat/completions`, `/v1/strata/save_kept`, `/v1/strata/encode`,
  `/v1/strata/adopt`, `/v1/strata/append`, `/v1/vram`.

### Running the demo

`scripts/sequential_demo.py` starts nothing. Both servers must already run:

```bash
python3 scripts/sequential_demo.py --host http://127.0.0.1:8095 --donor-model deepseek-donor \
  --prefix "<text>" --prompt "<question>"
```

## Command sequence

### A. Donor request (the request's model equals `sequential.model`)

`Sequential._hand_off` in `serve/sequential.py`:

1. Host STOP line, only if a running request holds the host's FIFO. No FIFO is taken for STOP.
2. Host `SAVE <host_slot_dir>/qs_<pid>_<n>.bin` -> `SAVED <tokens> <bytes> <ms>` (through the FIFO).
3. Host `PARK` -> `PARK ok freed_mib=.. free_mib=.. ms=..`. The engine refuses PARK unless the dense switch is on.
4. Host `RAM <ram_mib>` -> `RAM ...` (RAM give-back; only if `ram_mib` is set).
5. Monitor pin: `{"active": true, "phase": "read"}`.
6. Donor `POST /v1/chat/completions`: the request without any caller-chosen assistant prefix, `max_tokens` 1,
   `strata_prefill` true. This is the head read; its answer is never shown.
7. Donor `POST /v1/strata/save_kept` `{"file": "head_<tag>.bin"}`.
8. Donor `POST /v1/strata/encode` `{"text": prefix}` -> ids (written to `pre_<tag>.ids`).
9. Subprocess (no in-process torch): `map_wrapper + map_python handoff_map_cli.py --qwen-slot qs --ds-head head
   --head-len N --prefix-ids pre.ids --out hyb_<tag>.bin --device auto --tail 256`. `N` is the token count from the
   head's `.meta`. A non-zero exit becomes HTTP 502 with the last stderr line.
10. Donor `POST /v1/strata/adopt` `{"file": "hyb_<tag>.bin"}`.
11. Donor `POST /v1/vram` `{"reserve_mib": donor_reserve_mib}` (arena grows to its floor limit).
12. Native tail and question: donor `POST /v1/strata/encode` of the question, then `POST /v1/strata/append` of the
    held tail and the question ids. (The APPEND-after-ADOPT path was fixed; it has not run on the card.)
13. Monitor pin: `{"active": true, "phase": "write"}`. The client's request goes to the donor's
    `/v1/chat/completions` with the same body; the donor's SSE lines are streamed back.
14. Monitor pin `{"active": false}` at the end, or at any failure.

### B. Host request while the donor holds the card (`Sequential._hand_back`)

a. Donor `POST /v1/vram` `{"reserve_mib": card_mib}` (shrinks the donor to its floor).
b. Host `UNPARK` -> `UNPARK ok restored_mib=.. ms=.. verify=ok`. A `verify` other than `ok` is HTTP 502.
c. Converter `--print-ids` of the saved host session. If the prompt's ids start with them: host `RESTORE <qs>`
   -> `RESTORED ...`; otherwise a plain read.
d. Host `RAM release`.
e. The host's own request runs.

### Failure at any step

Best-effort host `UNPARK` (if parked), host `RAM release`, pins off, then HTTP 502
`{"error": {"type": "server_error", "message": "<reason>"}}`. The host serves the next request. A donor that dies after
its answer started ends the stream with an SSE `data: {"error": ...}` line. A stream that closes before `[DONE]` counts
as a failed donor answer.

## Measurements (20-21 Dec 2026, RTX 3060 12 GB, 31 GB RAM)

### Qwen host engine

| Measurement | Result |
|---|---|
| PARK, default 2,795-slot expert cache | frees 6,864 MiB (drafter 1,106, dense 878, expert cache 4,880) in 281 ms |
| PARK, 686-slot expert cache | frees 1,984 MiB (drafter and dense only) |
| UNPARK | 6.1-6.6 s, checksum verify ok |
| Exact answers before and after park/unpark | four, identical |
| Decode with the dense switch on vs off | not slower (within noise) |
| RAM give-back with hold | 10.4 GiB |

### Native hand-off (chat inside the 256-token tail)

| Step | Result |
|---|---|
| Host SAVE | 148 ms |
| Host PARK | 262 ms |
| Host UNPARK | 0.65-6.5 s, verify ok |
| Donor answer | right facts |
| Qwen exact answers after hand-back | correct |

### K/V map converter (`tools/handoff`, branch `handoff/tools`)

| Measurement | Result |
|---|---|
| Time for the recorded 2,573-token prefix, GPU vs CPU | about 0.2 s vs 1.9 s |
| Output difference from the CPU path | 15 of 4,934,150 bytes |

### DeepSeek donor arena bands (`DS4_ARENA_BANDS=1`, donor alone)

| Measurement | Default | Bands |
|---|---|---|
| Expert slots | 337 | 361 |
| Decode | 4.43 tok/s | 4.74 tok/s |
| Per-layer minimum | | 7 |

Six of six answers were exact in all arms; no starved layer.

### Failure and concurrency

| Measurement | Result |
|---|---|
| Failed hand-off | HTTP 502; Qwen unparks and keeps serving |
| Donor read while Qwen decodes (concurrent) | 0.6-1.2 tok/s; dropped |
| VRAM accounting | Qwen fixed about 5.8 GB, DeepSeek about 4.1 GB, experts about 2.2 GB |

### Tests

`python -m unittest serve.test_sequential`: 24 tests, fakes only (config checks, head body, meta token count, map
argv, prefix rule, donor order and pins, STOP before SAVE, PARK refused, map and ADOPT failures, donor refusals and
deaths, hand-back with and without RESTORE, verify FAIL, donor VRAM refusal, and the StrataEngine protocol against a
fake engine process). These tests do not replace the card runs above.

## Not done

Each item states what was tried and why it stopped.

1. **Map path for chats longer than the 256-token tail.** Never ran end to end on the card. The host SAVE was refused
   by the RAM floor. The APPEND-after-ADOPT bug was fixed and is untested. The earlier relay's head was about 155
   real tokens; the donor head read in the final test was a 2-token template start, and `STRATA_DS4_SLOT_MIN=1` was
   never run with it. A 2-token head may not give a valid hybrid.
2. **The donor does not take Qwen's freed VRAM.** The donor's expert arena is laid out at its start size.
   `--arena-max-mib` makes `/v1/vram` refuse on this pack, because its experts are read in place. Fixing it needs an
   engine change in the DeepSeek engine. The `VRAM` command in `handoff/duo-hook` is the other half of this, and it is
   not in the donor build used for the measurements.
3. **The donor's answers restate the request instead of writing long text.** Cause unresolved. Greedy (temperature 0)
   decoding looped after a correct first sentence (21 Dec). Temperature 0.6 also looped; the donor's default is now
   temperature 1.0, top_p 0.95, min_p 0.05.
4. **Concurrent donor read while Qwen decodes.** Measured at 0.6-1.2 tok/s and dropped. The 12 GB card cannot hold
   both models' fixed costs (Qwen about 5.8 GB, DeepSeek about 4.1 GB, leaving about 2.2 GB for experts).
5. **Single-process `strata-duo`** (one executable, both engines, grants, front-end hand-over). Closed. It failed on the
   card: routing, a shared environment, starved shares, and a memory kill. The approach changed to two processes.
6. **Dense ring for Qwen (`--dense-ring`).** Only a flag parser that refuses a partial ring. Not built.
7. **Living model / QDH** ("Qwen3.8 experts brought in where they add quality"). Paused, not delivered. See
   [DESIGN-living-model.md](DESIGN-living-model.md).

## Not yet verified (from the notes)

- Donor `VRAM` command: the binary in use did not contain it (see item 2).
- Map on CUDA as a subprocess: peak memory and the `map_wrapper` memory cap are not measured.
- Byte equality of GPU and CPU map output was checked on the device paths in earlier tests only.
- Hand-off latency end to end: not measured (the head read is drive-bound).
- Whether SAVEKEPT keeps the one sampled token of the head read: the converter's head-length check fails if so.
- RESTORE reuse depends on the engine's prefix reuse after RESTORE; not checked against the prompt cache.
- The HTTP donor route (streaming, 502 shape) was import-checked only; no server-level test.
- Each hand-off writes a Qwen session file (about 196 MB at 4.9k tokens); nothing deletes old ones.
- The first Qwen request after a hand-back took 21 s (0.19 tok/s) in one run; cause unknown.
- Donor view (`serve/donor_view.py`, branch `handoff/donor-view`): the branch exists, but the donor's rates and context are not yet
  posted to the page; the page's donor counters stay at 0 until they are.

## Next (decided 21 Dec, not built)

The wins above stay as they are. The next piece is a **step hand-off**: Qwen starts answering the last request, the donor
reads only that request plus Qwen's text so far (as an assistant prefix, no chat history, no map, no SAVEKEPT, no ADOPT),
writes the next part, and Qwen finishes from request + Qwen text + donor text. One client response, three parts.

- Trigger for the donor to take over: the relay's three-signal rule (`transfer/pipeline/trigger.py`: draft acceptance,
  nomic similarity to an earlier chunk, repeated 6-word phrases; each high above the pooled 75th percentile of the
  calibration streams; the first chunk from the 8th on where all three are high for two chunks) and, for the donor's step
  end, the DeepSeek router-trace rule (`relay_live.py`, `ds_trace.py`). Needs the nomic embedding server and recalculated
  thresholds; the thresholds are a hand-chosen calibration, not stored constants.
- PARK stays in the flow (Qwen parked while the donor writes, UNPARK before the hand-back); the donor still cannot use the
  freed VRAM on this pack (arena fixed at its start layout), so the freed memory stays idle until the DeepSeek engine can grow it.
- Not started. No code for it exists on any branch.

## Where the code lives

| Branch | What |
|---|---|
| `handoff/two-process` | `serve/sequential.py`, `serve/test_sequential.py`, `scripts/sequential_demo.py`, the `serve/server.py` wiring (the sequential mode) |
| `handoff/tools` | `tools/handoff/` (`handoff_map_cli.py`, `handoff_map.py`, `build_hybrid.py`, `align.py`, `strsess.py`, `ds4slot.py`, `test_handoff_device.py`) |
| `handoff/ds-arena-bands` | `DS4_ARENA_BANDS` two-band expert arena (default off) |
| `handoff/donor-build` | the donor build with the arena bands wired |
| `handoff/duo-adapter` | duo adapter fixes: a refused donor hand-off is a 502 with the hook's reason |
| `handoff/duo-hook` | the single-process duo hook (closed path); the `VRAM` line command (`e24d3f9a0`) |
| `handoff/unverified` | an unverified relay patch (DS RAM store growth under `DS4_RING_PIN`); not tested |
| `handoff/donor-view` | donor view for the page (in progress) |
| `living-ds` (local, not pushed) | PARK / UNPARK chain: commits `da34eafe9`, `f37f188a4`, `e23b9ba13`, `449b0bf6b` |

Nothing above is pushed. Each branch is local.

## Status of this branch on the remote (21 Dec 2026)

This tip was pushed to `living-model` so the work that existed only on one machine is kept. It is a fast-forward of the earlier
`living-model`: nothing was rewritten.

| Part | State |
|---|---|
| `living-ds` commits (PARK / UNPARK, RAM give-back and release, the expert floor, arena maxima, the donor read that never waits for swaps, the duo hand-over in the front end, README and this file) | built and run on this PC before; the step hand-off it describes was replaced by the evict flow |
| The `merge-handoff` merges (arena bands, RAM store, donor park, `tools/handoff`, the relay patch from `handoff/unverified`, `tools/handoff/run/` scripts) | **merged, not built and not tested as a whole**; one include conflict in `ds4_model.cu` was resolved by keeping both headers; only the CPU `arena_bands_test` passed |
| `orchestrator/` (a front process on 8095 that proxied to an unmodified Qwen server and a DeepSeek server, with the step flow, a policy and a kind choice) | **work in progress, stopped, never verified end to end**; replaced by the evict flow in `hotrod-duo` |

The working system is on the branch **`hotrod-duo`**: Qwen answers, the trigger hands a repeating answer to DeepSeek on its own
solo configuration (Qwen unloaded first), and Qwen reloads and continues. Its README has the measured numbers. Its host and donor
launchers are in `tools/duo/`. Anything here that says "step hand-off" or "PARK" describes the earlier approach.
