# DeepSeek engine: repetition, frequency and presence penalties

Status: ported, NOT built or run (the lead builds and tests). Branch `ds-pen`.

## What the server sends

`serve/server.py` (`StrataEngine.sampling_keys`) puts these keys on the GEN line. The DeepSeek engine ignored all of them
before this port.

| GEN key | sent when | meaning |
|---|---|---|
| `penalty_repeat=F` | `repetition_penalty != 1` | the repeat penalty (llama.cpp's `repeat_penalty`) |
| `penalty_freq=F` | `frequency_penalty != 0` | subtracted once per occurrence in the window |
| `penalty_present=F` | `presence_penalty != 0` | subtracted once when the token occurs in the window |
| `penalty_last_n=N` | with any penalty above; default 64 | the window: the last N tokens of the history |
| `pen_from=N` | not sent by the server today | a continued request whose reply began at prompt token N (parsed for parity with main) |

## Semantics copied from main (Strata-edge0, branch `next`)

- **The arithmetic** (`src/kernels/cuda/sampler.cu`, `apply_penalties`, lines 92-97 at HEAD): a count of 0 returns the logit
  unchanged; otherwise the repeat penalty MULTIPLIES a logit <= 0 and DIVIDES a logit > 0 (once, not per occurrence), then
  `count * freq + present` is subtracted, where the presence term is 1 when the count is above 0 (a flag, not the count).
  The bitmap that makes the count cheap came in `b819fe693`; the empty-window guard in `81601a512`.
- **The chain order** (`7d7b5d7cf`, #53): one penalties stage FIRST, then top_k, top_p, min_p, temperature, pick. The penalties
  act on the raw logits before the filters; temperature is applied after them.
- **Greedy**: the argmax also takes the penalised logits (`sampler_greedy_kernel`), so temperature 0 with a penalty changes the answer.
- **The window**: the last `penalty_last_n` entries of the history; 0 is off; a window above 4096 is cut (main's
  `kPenaltyWindowCap` in `src/program/generate.cpp`); ids outside the vocabulary never match; unused front slots are -1.
- **The history** (`566ea9da1`, port of upstream `ed76b12f9`, #4590): by default it is the last PROMPT token (the one the first
  decode step feeds in) followed by the tokens the reply has written. The rest of the prompt, including earlier assistant
  turns, is NOT counted. `STRATA_PENALTY_PROMPT=1` restores the old window (the whole prompt and the reply). `pen_from=N` starts
  the history at N when that is earlier.
- **Commit `5dd25e4a9`** (named in the brief as the penalty-window fix) is NOT a penalty change. It is the +inf forced-token
  fix (a `logit_bias` of +inf keeps the token alone, in three sampler paths). The DeepSeek vendor sampler does not carry it.
  The DeepSeek serve path passes no `logit_bias`, so this port does not touch it. Flagged as a known gap, not ported.

## Where each piece lives (this branch)

- `src/dsv41/ds4_penalty.hpp` (new, pure, no GPU): `Params` (`active()`), `window_len` (the cap), `usable_repeat` /
  `usable_additive` (validation), `counts_prompt`, `history_start`, `count_in`, `apply` (the arithmetic), `window_row` (the
  window, -1 padded), `apply_row` (a host reference, for the self-test only), `selftest()`.
- `src/dsv41/ds4_main.cpp`:
  - `Req::pen`, `Req::pen_from`; `pen_reject` (one stderr line per process); the GEN keys in `parse_gen`.
  - `round()`: its plain step picks with the window when a penalty is active (new optional arguments at the end; the
    CLI callers keep the old call).
  - `serve()`: the history is built from the prompt at request start (`pen_seq`, rebuilt per request); the first pick and
    the loop's picks use it (`pick`); every emitted token is appended (`pen_seq.push_back`); `try_spec` is off for a
    penalised request, with one stderr line when drafts were on; the rollback restore points record `pen_len` and a rewind
    truncates the history (`pen_seq.resize(ax->pen_len - 1)`, because the rewound token is emitted again).
  - `main()`: `DS4_PEN_SELFTEST` (`=2` exits with the result).
- `src/dsv41/ds4_model.hpp`: `Model::sample(..., const penalty::Params* pen = nullptr, const int32_t* window = nullptr)`.
- `src/dsv41/ds4_model.cu`: `Impl::sample` takes the window: when `pen->active()` it copies the window to a device buffer
  (`d_pen_hist`, `kWindowCap` ints, allocated once on the head device, freed in `~Impl`) and sets the penalty fields of the
  sampler params. Otherwise the call is the same launch as before, with a null history.
- The device kernels were already there and already applied penalties: `src/dsv41/vendor/sampler.cu` `apply_penalties`
  (line 75), `sampler_greedy_kernel` (line 102), `sampler_kernel` (line 193), `sample_tokens` (line 688). The DeepSeek sampler
  runs on the GPU; the window is copied to the device only when a penalty is on.

## The verify (MTP / DSpark) path

- The vendored `sample_draft` and `sample_verify` refuse a sampled request with `penalty_last_n > 0` (vendor `sampler.cu`
  around line 731), and `Model::draft` / `Model::verify` run their sampling with no history.
- Decision: a request with an active penalty runs the PLAIN STEP path (no drafts, one token a step), the same as a request
  with `spec=0`. `try_spec` is forced false for it, and when the engine would have drafted, one stderr line says so:
  `ds4 serve: penalties (penalty_last_n=N) on this request: its drafts are off ...`.
- Requests without penalties take the old drafted path unchanged.
- Not done: a penalised verify (per-row windows as main does with `penalty_rows` in 0.1.19). It needs the vendor's
  draft / verify samplers to take a history. That is the next step if the drafts are wanted for penalised requests.
- The CLI callers (`strata-dsv41`'s bench loop and `maya-ds4`) do not pass penalties; their behaviour is unchanged.

## Validation and defaults

- `penalty_repeat`: must be finite and above 0. Otherwise the key is ignored (the penalty stays off), and the first such key
  is reported once on stderr.
- `penalty_freq` / `penalty_present`: must be finite (main takes any finite value; the server sends 0 or more).
- `penalty_last_n`: negative or absent is 0 (off); above 4096 is 4096.
- Off by default: no penalty key means `active()` is false and the request runs exactly the old code path.
- Switches: `STRATA_PENALTY_PROMPT=1` (the whole prompt counts, as main). No new environment switch for the penalties.

## Tests for the lead (nothing here was compiled)

1. Self-test, no GPU: `DS4_PEN_SELFTEST=2 <strata-dsv41> ` must print `DS4_PEN_SELFTEST PASS (N of N checks)` and exit 0.
   Build the target with `STRATA_BUILD_DSV41=ON` first.
2. Greedy, the headline test (on a DeepSeek instance that is not the user's 8095 server): a prompt that repeats words,
   `temperature=0`:
   - a GEN line with no penalty keys gives answer A;
   - the same GEN line with `penalty_present=1.5 penalty_last_n=64` gives answer B, and B differs from A;
   - the first GEN line again gives A (identical).
   Through the HTTP server, the same is `presence_penalty: 1.5` on the request (the server sends `penalty_present` and
   `penalty_last_n=64`).
3. Sampled: `temperature=0.7 penalty_repeat=1.2` on the same prompt; check the output is not a copy of the unpenalised one at
   the same seed, and that the stderr line about the drafts appears only when the engine would have drafted.
4. Invalid values: `penalty_repeat=0` and `penalty_present=nan` leave the output identical to the no-key answer, and each
   produces one stderr line, once per process.
5. Rollback (`DS4_ROLLBACK=1`): a penalised request that rewinds still yields the same tokens as an unrewound run of the same
   request (the history is truncated at the restore point).
6. Cost: a request with no penalty keys must match the pre-port build in tokens and in speed (no extra copy or launch).

## Risks

- Not compiled. The new code is in `ds4_penalty.hpp`, `ds4_main.cpp` (`round`, `serve`, `parse_gen`, `main`), `ds4_model.hpp`,
  and `ds4_model.cu` (`Impl::sample`, `~Impl`, `Model::sample`). Each edit was re-read for syntax and types.
- The window is copied with a pageable `cudaMemcpyAsync` per penalised pick (up to 4096 ints; 64 by default). Cheap, but
  only on penalised requests.
- A penalised request loses its drafts (see above). Speed for those requests is the plain-step speed.
- The `5dd25e4a9` +inf fix is absent from the DeepSeek vendor sampler. It matters only where a `logit_bias` of +inf reaches
  the DeepSeek sampler, which the serve path does not do today.
