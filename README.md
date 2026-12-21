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
             DeepSeek gets ONLY your last question + Qwen's text so far, and writes up to the step cap
             DeepSeek is stopped by its exact PIDs  ->  Qwen reloads and continues from its text + DeepSeek's
```

- **Auto, nothing to pick.** With `"all_requests": true` (the example block sets it) every chat request starts on Qwen, and a request that Qwen can answer alone never starts the donor: the trigger fires only on repetition. Without it only a request that names the donor model steps.
- **Thinking is off at the hand-off and the hand-back** (the donor's part and Qwen's continuation answer from the text so far, both through `/v1/chat/completions` with an assistant prefix). It is a donor setting, `step.think_on_handoff` (off by default), in the DeepSeek Model settings. The continuation has no token budget of its own; Qwen's first part has 8000.
- **The trigger** (`serve/step_trigger.py`, thresholds in `serve/step_trigger_th.json`) reads the stream in 500-character chunks and
  fires when two of three signals agree on two chunks in a row, from chunk 8 on: A (draft acceptance), N (cosine similarity to an
  earlier chunk, from an embedding server, default `http://127.0.0.1:8791/v1/embeddings`, `step.nomic_url`), S (seen 6-word shingles).
- **Never stuck unloaded.** If the donor fails to start or dies, you get what was streamed plus an error event, the donor is
  stopped and Qwen reloads anyway.
- Every step is written as a JSON record in `sequential.record_dir`.

## What is measured (RTX 3060 12 GB, 31.6 GB RAM, i5-12400F, 21 Dec 2026)

| | Result |
|---|---|
| Qwen, plain default config | 74 to 77 tok/s on 450-token prose, 90 to 120 tok/s while thinking; 4 of 4 exact answers right |
| DeepSeek beside a loaded Qwen (squeezed config) | about 2.3 tok/s |
| DeepSeek alone on its **own** config | **5.3 to 5.8 tok/s** (300 and 700 tokens); 3 of 5 exact answers right, 2 came back empty at a 40-token budget |
| Qwen unload / DeepSeek start | 0.7 s / 12.2 s |
| Qwen reload, files on the NVMe | **11.6 s** to the first answer (33 s with the model files on a SATA drive) |
| DeepSeek stop | 1.5 s |
| One full hand-off (hard calendar question) | 335 s in all: Qwen 72 s, DeepSeek read 43 s + write 162 s (4.3 tok/s average), Qwen's last part 29 s; the stitched answer was right |

Honest limits: one full hand-off has been run end to end (a second attempt on the same question never triggered, because Qwen did not
loop). The stitched text was checked on its final answer, not read in full. The donor's average in a step (4.3 tok/s) is lower
than alone (5.3 to 5.8): it starts slow and reads about 4,000 tokens of context first.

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
| `step.think_on_handoff` | `false` (default, already so): no thinking pass at the hand-off and hand-back; `true`: the client's own setting |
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

## Tests

```bash
PYTHONPATH=. python3 -m unittest serve.test_apichat serve.test_monitor serve.test_server serve.test_step_mode \
  serve.test_step_trigger serve.test_donor_view serve.test_donor_probe serve.test_donor_watch serve.test_donor_controls \
  serve.test_runconfig serve.test_replicas serve.test_duo_engine serve.test_donor_env serve.test_donor_values \
  serve.test_donor_settings serve.test_donor_load serve.test_hot_list serve.test_donor_hotlist serve.test_about_donor
```

538 tests, all passing on this branch's tip (the host and donor are faked on ports 8101 to 8189; no engine is needed).

## Not done

- Needles on the Qwen side are checked by reading the code and on a fake donor only; the DeepSeek needle was checked on a fake donor.
- The donor's two exact answers that came back empty (capital of Australia, r in strawberry) need a larger token budget and a re-run.
- Thinking-off at the hand-off is unit-tested; whether both models finish with an answer that way on a very hard question has not been shown yet (a 10^18-exponent modular question ended without an answer after the hand-off, with thinking on).
- Hand-off with the failure paths (donor fails to start, donor dies) is covered by unit tests, not forced on the real engines.
- The DeepSeek branch's 17 editable config keys are written by `/donor/settings` (16 shown as knobs plus the two start flags); whether
  every one changes the donor's behaviour has not been checked one by one.
- Only the hard-coded sequence Qwen -> DeepSeek -> Qwen exists: no second donor, no choice of donor by kind of question.

## Lineage

Built on the page branch `api-chat-view` (its commits are included) with the step mode, donor view, donor controls, About split,
evict flow, fast-reload and donor hot-list branches merged. `living-model`, `main` and `ds-v41` are untouched by this branch.
