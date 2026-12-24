<p align="center"><img src="docs/media/hotrod-hero.gif" width="380" alt="Strata Hot Rod: the Strata hexagon in fire and ice"></p>

<h1 align="center">hotrod-duo</h1>

<p align="center"><b>Qwen4-35B-A3B and DeepSeek-V4.1-Flash, one at a time, one page.</b><br>
Each model runs on its own engine configuration, with the whole machine while it has the turn.</p>

Two models behind one page, one at a time. **Qwen4-35B-A3B** answers. When it starts going in circles, it hands the answer to
**DeepSeek-V4.1-Flash**, which writes a stretch of it, and **Qwen** takes the answer back and finishes it. Both run on one gaming
card and 31 GB of RAM, and they never hold the machine together: the one with the turn has all of it, with its **own** engine
configuration.

This branch is the page server and the hand-off code. It runs the **unmodified** engines of the two other branches
(Strata-HotRod `main` for Qwen, `ds-v41` for DeepSeek). The original repository README is kept as
[`docs/README-strata-hotrod.md`](docs/README-strata-hotrod.md).

## How a request goes

```
you ask  ->  Qwen streams the answer  ->  the trigger watches the stream
                                              |  two of three signals agree on two chunks in a row
                                              v
             Qwen is stopped and unloaded  ->  DeepSeek starts (its own config, store sized from free RAM)
             DeepSeek gets your last question, the tool call and result before it, and Qwen's text (no hand-off when that cannot fit DeepSeek's context), and writes up to the step cap
             DeepSeek is stopped by its exact PIDs  ->  Qwen reloads and continues from its text + DeepSeek's
```

- **Auto, nothing to pick.** With `"all_requests": true` (the example block sets it) every chat request starts on Qwen, and a request that Qwen can answer alone never starts the donor: the trigger fires only on repetition. Without it only a request that names the donor model steps.
- **The donor and the continuation stay inside the thinking.** When the text so far is Qwen's thinking, the donor's prompt and Qwen's continuation both end inside the thinking block: DeepSeek completes the thinking and Qwen carries on from where DeepSeek left it (both through `/v1/chat/completions` with an assistant prefix). If the answer has already started, or `step.think_on_handoff` is `false`, thinking is off for both. The continuation has no token budget of its own; Qwen's first part has 8000.
- **The trigger** (`serve/step_trigger.py`, thresholds in `serve/step_trigger_th.json`) reads the stream in 500-character chunks. A **short-loop path** fires as soon as the last 1 to `step.fast_lines` (default 6) lines are written `step.fast_copies` (default 4) times in a row, exactly (indentation counts; at least 100 repeated characters). It also fires when one line (8 characters or more) is written `step.line_copies` (default 5) times within the last `step.line_window` (default 24) lines, with other sentences between ("Let me go." after every new plan). Two different lines each written `step.pair_copies` (default 3) times within `step.pair_window` (default 16) lines fire it too. With `step.fast_exact` (default on) only the block rule, copies inside one line and this two-line rule run; the one-line rule and the fast path below are off. A **fast path** reads its own smaller chunks (`step.fast_chars`, default 250 characters) and fires on `step.fast_chunks` (default 3) complete chunks in a row that each repeat more than `step.fast_level` (default 0.9) of their 6-word runs from earlier text; the reference streams never went above 0.23, exact copies score 0.98-1.0 and quoted code or tables on Pi's own history reached 0.85, so only near-exact copying fires it; a loop that shuffles its wording (0.5-0.6) is left to the rule below until it settles into copies. The cut itself goes back over every chunk above `step.cut_level` (default 0.5). Both are choices, not measured cut-offs, and are knobs in the DeepSeek Model settings. A single chunk over the level does not fire it: structured text (bullet lists, file names, identifiers) repeats 6-word runs now and then (on Pi's own history, 10 of 116 long replies had one such chunk and 4 had two in a row). Otherwise it
  fires when two of three signals agree on two chunks in a row, from chunk 8 on: A (draft acceptance), N (cosine similarity to an
  earlier chunk, from an embedding server, default `http://127.0.0.1:8791/v1/embeddings`, `step.nomic_url`), S (seen 6-word shingles).
- **The models are handed the text before the loop.** When the trigger fires, the prefix is cut back to the first repeated sentence before the flagged chunk and to a sentence end, so neither model is asked to continue a loop; the client has already seen the whole text, only the models' view is trimmed.
- **The continuation is watched too, and so is the donor.** After the hand-back, Qwen's continuation has its own trigger, and the donor's text is watched by the same trigger (same thresholds): a looping donor is stopped and its text ends at the last line before the repetition. **A second loop after a hand-off ends the reply** (`step.compact_on_second_loop`, default on): a client with tools, such as Pi, gets an error that says to reduce the length of the messages, which it reads as a context overflow, so it compacts its conversation and retries; any other client just gets the reply ended there. With the setting off, a reply that repeats itself again hands over again, at most `step.max_handoffs` times per reply (default 5), and after the last one it ends there instead of running to the limit. The donor's text streams to the client as it is written, and a client that goes away (Ctrl+C) stops the donor at once and Qwen loads again.
- **A loop that comes back gets the donor more room.** From the 2nd hand-off the donor's part is `step.later_cap_factor` times `step.cap` (default 2), and from hand-off number `step.donor_completes_from` (default 3, 0 = never) the donor completes the reply to its own end: there is no hand-back, Qwen is only loaded again so it is ready for the agent's next request. Both are choices, not measured values. All four step limits (`max_handoffs`, `later_cap_factor`, `donor_completes_from`, `cap`) are knobs in the DeepSeek Model settings on the About page and apply at the next hand-off.
- **Never stuck unloaded.** If the donor fails to start or dies, you get what was streamed plus an error event, the donor is
  stopped and Qwen reloads anyway.
- Every step is written as a JSON record in `sequential.record_dir`.

## What is measured (RTX 3060 12 GB, 31.6 GB RAM, i5-12400F, 21 Dec 2026)

| | Result |
|---|---|
| Qwen, plain default config | 74 to 77 tok/s on prose, 90 to 120 tok/s while thinking |
| DeepSeek on its own config, with the machine to itself | **5.3 to 5.8 tok/s** |
| Qwen unload / DeepSeek start / DeepSeek stop | 0.7 s / 12.2 s / 1.5 s |
| Qwen reload, model files on the NVMe | **11.6 s** to the first answer |
| One full hand-off (hard calendar question) | trigger, DeepSeek's part, hand-back and a right stitched answer in 335 s |

Why each model gets the whole machine: beside a loaded Qwen the donor had to run a squeezed configuration and decoded at about
2.3 tok/s; with Qwen unloaded it runs on its own configuration at more than double that.

These are one machine and a first preview: one full hand-off has been run end to end, and the trigger fires only when Qwen repeats
itself. What is not yet shown is listed under "Not done".

## The page

`#chat`, `#monitor` and `#about`, one page for both models:

- **One state pill** for the pair, naming no model; the plate and the chips say which one works. A stopped donor is a neutral dot,
  not a warning.
- **Monitor:** decode and prefill counters for each model, one waveform that draws the working model, the needle follows the model
  working now (the donor on its own 0-20 scale).
- **About** is split in three: **Common** (this PC, tool URLs, API key, language, theme, memory), **Qwen** (its engine and its
  switches) and **DeepSeek** (its engine facts, its Model settings, **its own complete switch set**, taken from its own branch's
  table, with its own values). The donor is shown with the same tile, dial and knob components as Qwen.
- **DeepSeek Load / Unload** button: Load unloads Qwen first (both do not fit in memory), then starts the donor on its solo profile.
  Routes: `POST /donor/load`, `POST /donor/unload` (JSON body `{}`, header `X-Strata-Page: 1`, your API key),
  `POST /donor/settings` (the Model settings block; applies at the next donor start).

## Run it

Requirements: the Qwen engine and its config (a normal Strata-HotRod serving config), the DeepSeek engine binary and its server
config (pack, tokenizer, base env: see `strata-ds41v.json` on `ds-v41`), the embedding server for the trigger, Linux with systemd.
The Qwen model's expert files should sit on the fastest drive you have: reload time is the read.

```bash
export DUO_HOST_CFG=/path/to/qwen-serving-config.json     # the config you already run for Qwen
export DUO_KEY=<an API key>                                # or put "api_key" in that config
export DUO_SUB_DS_CFG=/path/to/deepseek-server-config.json
export DUO_SUB_DS_ENGINE=/path/to/strata-dsv41             # the DeepSeek engine binary
tools/duo/start_host.py --dry-run                          # prints the config and the command
tools/duo/start_host.py                                    # starts the page server on 127.0.0.1:8095
```

`tools/duo/start_host.py` merges `tools/duo/sequential.example.json` into your Qwen config and starts `serve/server.py` in a
systemd memory scope (cap = 92% of MemTotal unless `MEM_CAP_MIB`). The donor is started per hand-off by `tools/duo/start_donor.py`,
which holds no value of its own: the host passes the profile and the computed store and cap. State (config copy, pid file, logs)
goes to `DUO_STATE` (default `.duo-state/`).

### The `sequential` block

| Key | Meaning |
|---|---|
| `mode: "step"` | the hand-off described above |
| `all_requests` | `true`: every client request starts on Qwen and the trigger decides |
| `model`, `donor_port` | the donor's name and port (a request naming the donor model also reaches this flow) |
| `step.cap`, `step.win` | tokens the donor writes per step (700) and the window of the step rule (32) |
| `step.think_on_handoff` | `true` (default): the donor and the continuation keep the first part's thinking state (inside the thinking, they carry on in it); `false`: thinking off for both |
| `donor_launch` | `command`, `env`, `info` (pid file), `health_url`, `health_model`, `ready_timeout_s`, `stop_wait_s`, `log` |
| `donor_profiles.solo` | the donor's own config on top of its server config: `args`, `env` (`STRATA_ROUTE_WMAX=0.2` keeps its answers clean; without it the donor looped in a sweep) |
| `donor_profiles.beside` | the old squeezed profile (no ring, no lend arena), kept only as a fallback; the evict flow never uses it |
| `profile` | `"solo"` |

The donor starts with the host's context length (read from the host's `--max-context`; a `--max-context` saved in the DeepSeek settings wins). A chat request that carries `tools` (an agent such as Pi or Claude Code) goes straight to the host and never steps: the step streams text only.

The store is `(MemAvailable - 8% of MemTotal - 7300 MiB - 3700 MiB) / 1024` GB and the cap `MemAvailable - 8%`, computed at the
moment the donor starts: nothing is fixed by hand.

### Faster reload, opt-in

`serve/hot_list.py` writes the GPU expert set at every unload (`reload-hot.json`, next to the learned profile; the learned profile
is never touched) and, with `"fast_reload": true` in the Qwen config, starts the next load with that set as the resident budget.
It is **off by default** and not measured on the host: an earlier resident-budget setting left Qwen at 5 to 8 tok/s for minutes.
`DonorLaunch` takes a `hotlist` path for the donor's expert profile the same way (`serve/donor_start.py`, `serve/test_donor_hotlist.py`).

## Use it from an agent (Pi, Claude Code, ...)

A streaming request that carries tools steps like any other: a tool call from Qwen passes through unchanged and ends the step (no donor);
a request that does not stream goes straight to Qwen. For Pi, point a provider at the server in `~/.pi/agent/models.json` and give the model
its real limits (Pi's defaults are a 128,000-token window and 16,384 output tokens):

```json
{
  "providers": {
    "hotrod": {
      "baseUrl": "http://<host>:8095/v1", "api": "openai-completions", "apiKey": "<your API key>",
      "compat": { "supportsDeveloperRole": false },
      "models": [{ "id": "<the model name from /health>", "name": "Qwen4 35B (HotRod)", "reasoning": true, "input": ["text"],
                   "contextWindow": 262144, "maxTokens": 131072 }]
    }
  }
}
```

## Operating it

- **`tools/duo/watch_server.sh`** watches a running server and appends one timestamped line per failure to a notes file (a failed step, a donor
  launcher that exited, a traceback, an engine that died, out-of-memory, the server going down and coming back). Point a monitor at the notes.
  `DUO_HOST_LOG=<server log> tools/duo/watch_server.sh`.
- **`tools/duo/pi_send.py`** types a line, for example `continue`, into a running Pi session after the server came back (Linux, TIOCSTI on the
  session's terminal). It sends only when the server is idle and Pi has no open request. `DUO_KEY=<api key> tools/duo/pi_send.py "continue"`.
- **A donor launcher must not import from a worktree that can be deleted:** the launchers in `tools/duo` import nothing from outside this tree.

## Tests

```bash
PYTHONPATH=. python3 -m unittest serve.test_apichat serve.test_monitor serve.test_server serve.test_step_mode \
  serve.test_step_trigger serve.test_donor_view serve.test_donor_probe serve.test_donor_watch serve.test_donor_controls \
  serve.test_runconfig serve.test_replicas serve.test_duo_engine serve.test_donor_env serve.test_donor_values \
  serve.test_donor_settings serve.test_donor_load serve.test_hot_list serve.test_donor_hotlist serve.test_about_donor
```

576 tests, all passing on this branch's tip (the host and donor are faked on ports 8101 to 8189; no engine is needed).

## Not done

- Needles on the Qwen side are checked by reading the code and on a fake donor only; the DeepSeek needle was checked on a fake donor.
- Inside a full hand-off DeepSeek averaged 4.3 tok/s (it starts slow and reads about 4,000 tokens of prefix first), and the stitched text was
  checked on its final answer, not read in full.
- The donor's two exact answers that came back empty (capital of Australia, r in strawberry) need a larger token budget and a re-run.
- Thinking-off at the hand-off is unit-tested; whether both models finish with an answer that way on a very hard question has not been shown yet (a 10^18-exponent modular question ended without an answer after the hand-off, with thinking on).
- Hand-off with the failure paths (donor fails to start, donor dies) is covered by unit tests, not forced on the real engines.
- The DeepSeek branch's 17 editable config keys are written by `/donor/settings` (16 shown as knobs plus the two start flags); whether
  every one changes the donor's behaviour has not been checked one by one.
- A second hand-off from the continuation, the donor's text streaming into an agent, and Ctrl+C stopping the donor are unit-tested and
  have been tried once from Pi by the author; they have no measured numbers.
- Only the hard-coded sequence Qwen -> DeepSeek -> Qwen exists: no second donor, no choice of donor by kind of question.

## Lineage

Built on the page branch `api-chat-view` (its commits are included) with the step mode, donor view, donor controls, About split,
evict flow, fast-reload and donor hot-list branches merged. `living-model`, `main` and `ds-v41` are untouched by this branch.
