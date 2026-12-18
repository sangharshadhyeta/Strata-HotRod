# What the history, memory and patch features cost, and what they cost when they are off

Measured on 8095 (Qwen4 RCO, 31 GB RAM, 12 GB card) on 18 Dec 2026; the model's own memory is not counted.

| feature | how it is switched on | RAM when ON | VRAM | RAM when OFF |
|---|---|---|---|---|
| token history (repeat drafter + the record of every request) | `--suffix-history PATH` / config `"suffix_history"`; **also on whenever `"prompt_cache_path"` is set**, unless `"token_history": false` | engine: **32.0 MiB** resident (the table, measured in /proc/PID/smaps) at the default 500,000 tokens; 2 MiB for the tokens; 2,000,000 tokens would be 128 MiB | 0 | 0: no table, no file, one pointer test when a draft is asked for |
| conversation memory (notes from earlier conversations) | config `"memory_path"` | server: 8.6 KB a note, 70 MB at the default 5 MB log cap (about 8,000 notes); the 6 notes of the test cost nothing measurable (the whole server process is 244 MB) | 0 | 0: nothing is loaded, a request returns at the first line |
| n-gram patch | `--ple-patch PATH` / `"ple_patch"` | 528 bytes a patched row (an empty patch: 0) | 0 | 0: no object; one null-pointer test per row read (16 rows a token) |
| facts in the n-gram index (`--facts`, set when `memory_path` is) | the memory's facts as a tokens file, passed automatically; the bias is `--facts-bias` (default 0) | engine: about 9 MiB when a facts file exists (131,072 tokens at most); the file is a few KB | 0 | 0: no file, no index; with the facts switch off the file is empty and nothing is allocated |
| LoRA adapter (`--lora`, already on main) | `--lora PATH` | host copy dropped after the upload | 0.4 MiB for the Pi adapter | 0 |
| embeddings (nomic; NOT enabled) | - | a separate process, about 0.4-1 GB while it runs | 0 (run on the CPU) | 0 |

**Off means off.** No flag, no config key: no allocation, no file access, no extra work beyond a pointer or `None` test. The one thing that is not obvious is the first row:
the prompt cache switches the token history on by itself (you asked that either setting saves tokens), so a setup with the prompt cache and nothing else carries +32 MiB;
`"token_history": false` takes it off again.

## The 32 GB / RTX 3060 case in InsiderLLM's test of HotRod (20 Nov 2026)
Their default config put about 23 GiB of experts in RAM plus 1.55 GiB pinned on a 32 GB box and ended the load with 1,682 MiB free before their guard stopped the run (a build of
November; the engine's RAM guard and budgets have since changed). Everything added here, switched on at its defaults, is at most about 32 MiB + 70 MB = about 100 MB: 6% of that margin,
and the history alone, which is the only part that can be on without a flag of its own, is 32 MiB (2%). The history table is allocated when the server starts answering, after the model
is loaded, so it does not add to the load-time peak the article measured. A box that is that tight should set `"token_history": false` and leave `"memory_path"` unset.
