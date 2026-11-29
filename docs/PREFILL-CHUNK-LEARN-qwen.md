# The learned prompt chunk: the Qwen engine and the DeepSeek engine

Two engines learn a prompt-read chunk per machine and keep it in `<pack>/prefill-chunk.txt`. This page compares
them, says why the Qwen learner is off outside latent packs, lists what was fixed here, and says what still blocks
turning it on by default for the Qwen3.8 pack. Nothing here was run on a GPU; the code changes are compiled by no
one yet (see "Not checked").

## Decision

- The default is unchanged: the learner is on for latent packs (the 145B Edge0 model, measured there in
  5429803c4 / b8b351c2d) and off for the Qwen3.8 pack (`STRATA_PREFILL_CHUNK_LEARN=1` turns it on).
- Not turned on for Qwen3.8, because nothing measured shows a prompt-time gain on that pack. The only Qwen
  measurement in the log (b8b351c2d, UD-Q4_K_XL, 262K) covers decode, not prompt time, and it was within noise.
  Default-on would also cost a probe read and a smaller arena by design, so it can make prompts slower.
- The learner's settle logic had defects that could steer a settled chunk wrongly; they are fixed behind the switch
  (below), so turning it on later is a measurement question, not a correctness one.

## The two learners side by side

| | Qwen (`src/program/generate.cpp`, `ChunkLearn`) | DeepSeek (`src/dsv41/ds4_model.cu`, `chunk_learn_pass`) |
|---|---|---|
| What it measures | microseconds a token of a batched prompt read (wall time, compute plus SSD waits) | the wait fraction f = time the compute waited for SSD reads / pass time (busiest device) |
| Sample | a batched read of at least 6 chunks, alone (after this change: no slot decoded inside it, no pipe-planned chunks) | a pass of at least 2 chunks, at least 6 chunks' worth of tokens summed over one or more reads |
| Reference | the arena's chunk (c_a, us_a), the first sample | the arena's chunk, the first figure (f_ref) |
| Second point | probe = 0.67 x c_a, on the 256 grid, not below 512 (`probe_for`) | one candidate: chunk' = chunk x (f / (f_ref + eps))^1.5, on the 256 grid, in [1024, min(kMaxChunk, rule)] |
| Model | t(c) = a + b / c through the two points | none: f falls about as chunk^-0.66 (a fit taken as given) |
| Settle | smallest grid chunk c in [max(512, 0.75 c_b), c_a) with t(c) <= (1 + eps) t(c_a); none: no cap | candidate p = f - f_ref <= 1.6 eps: keep it; else back off once by the same model, settle |
| Cost accepted | eps = `STRATA_PREFILL_CHUNK_COST`, default 0.05, clamped 0.01..0.5 | eps = `DS4_CHUNK_READ_COST`, default 0.05, clamped 0.01..0.3 |
| Samples before it settles | 2 (reference, probe); 1 when there is no room below the reference | 2 (reference, candidate) |
| File | `<pack>/prefill-chunk.txt`: `key settled chosen c_a us_a c_b us_b` (7 fields) | same path: `key chunk settled fref_permille` (4 fields) |
| Key | GPU name, VRAM MiB, RAM GiB, and (after this change) context, K/V residency and format, batch slots, draft | GPU name, VRAM MiB only |
| Whole or nothing | read: the old parse stopped at a bad line and kept the lines before it; now the file is read whole or not at all. Write: temp file, flush checked, rename | read: any bad line or a line cut short gives an empty file. Write: temp file, close checked, rename (a failed write leaves the old file) |
| What a damaged file does | before: partial read, store rewrote the junk lines; now: not learned on this start, file left as it is | the next write replaces it with the new key only (other keys are lost) |
| Start over | a different key (GPU, VRAM, RAM, config); a changed model is a changed pack directory; delete the file | a different key (GPU, VRAM); a changed model is a changed pack directory; delete the file |
| Re-test after settling | never | never (the comment promises a later check of reads; the code has none) |
| What is saved | the chunk, used as a cap on the auto chunk at the next start (`prefill_auto_cap`, only if chosen >= 256); 0 = no cap | the chunk, used as the next start's chunk (`min(rule, kMaxChunk, max(1024, learned))`): only ever lower than the rule |
| Switch off | `STRATA_PREFILL_CHUNK_LEARN=0`; default on latent packs only | `DS4_CHUNK_LEARN=0`; `--prefill-chunk N` and `DS4_CHUNK` bypass it |
| Where it runs | `--serve` only, with `--prefill auto` and a pack | any run whose experts stream from the SSD (`flow` in the chunks) |

Two notes on the DeepSeek side. Its comment (around `ds4_model.cu` 5371-5383) describes up to five steps and a
0.6..1.2 eps band; the code takes one candidate step and then settles, so the comment is out of date, not the
code. And DeepSeek's damaged-file rule means one damaged line can cost the other machines' entries in that file.

## Why the Qwen learner is off outside latent packs

- 5429803c4 created it for the latent 145B pack (Edge0).
- b8b351c2d (20 Nov) made it on for latent packs and opt-in (`=1`) for any other model "until measured there". Its
  only Qwen run was UD-Q4_K_XL, 262K, one cold start per arm: decode within noise of the base, for lending 100% and
  for chunk caps 4096 and 2048.
- No run has measured the learner's prompt-time effect on the Qwen3.8 pack. The project notes put the Qwen chunk
  learner after the DeepSeek ports.

## What changed in this branch

All changes are behind the existing switch. On the latent default, the effects are listed under "Risks".

1. The key now includes context, K/V residency and format, batch slots and a draft (`chunk_learn_key`). The learned
   chunk depends on the expert cache it leaves, and those settings size that cache. Effect: one re-learn on latent
   machines after the update.
2. The file is read whole or nothing (`chunk_learn::read_file`). A damaged file turns the learner off for that
   start and is not written. The engine never deletes it.
3. A sample is taken only when no slot decoded inside the read (`il_parts` unchanged) and the read was not planned
   by a layer split's pipe (`sp.stage_count() == 1 || pipe_setting() <= 0`). Before, a slot's decode time was counted
   as read time, and a pipe-planned read used chunks the learner did not set.
4. A smaller probe that did not cost more a token (b <= 0) now gives no cap. Before, it capped the chunk at the
   probe. A probe that looks cheaper than the reference is the signature of noise or of a warm cache, not of a
   better chunk.
5. The settle rule, the probe and the file parse moved to `include/strata/prefill/chunk_learn.hpp` (no GPU). The
   magic numbers are named there.
6. A GPU-free test: `tests/prefill/chunk_learn_test.cpp`, registered in CMake as `chunk_learn_test`.

## Why default-on is not safe yet

1. The learner decides from two reads. A cold first read (expert cache and page cache empty) can look slower than a
   warm probe, which makes the model pick a smaller chunk. Nothing removes that bias yet. This is the main blocker.
2. No prompt-time measurement exists for the Qwen3.8 pack, so the benefit is unknown and the cost (up to the accepted
   5% on the reference read) is by design.
3. Short prompts never sample: a sample needs at least 6 chunks of the arena's size. With an arena of C tokens, a read
   under 6C tokens teaches nothing (C = 8192: under 49K tokens). The arena on the user's card was not measured here.
4. A settled chunk is never re-checked, so a machine whose disk or load changes keeps a stale cap. The cap only lowers
   the chunk, so the harm is speed, not correctness.

## What settles it

An alternated A/B on the user's RTX 3060 (12 GB), Qwen3.8-Flash-Next IQ3_S, with the learner on and off:

- 3 prompt lengths, for example 1K, 4K and 16K tokens. At each length, alternate off and on for at least 6 rounds.
- A distinct prompt in every run (the prompt cache keeps earlier prompts), and `STRATA_LEARN_PROFILE=0` in both legs so
  the profile is not written by the tests.
- Measure the read time from the engine's read trace (`strata trace: read N tokens ... in X ms`), or time to first
  token with one generated token. Do not use decode speed for this.
- Each "on" leg starts from a file where the chunk has settled, and the log shows the settle line and the cap at
  the next start.
- Default-on only if the settled chunk is faster than the auto chunk at every length beyond the noise of the runs,
  and no length is slower than the 5% accepted.

## What a test should look for

- `ctest -R chunk_learn_test` prints `PASS chunk_learn_test`.
- A learning start (empty or missing file, `--serve --prefill auto`, latent pack or
  `STRATA_PREFILL_CHUNK_LEARN=1`): the log shows "prompt chunk N ... (the reference)", then "the next long read tests
  M", then "prompt chunk: ... settled at X". The file gets one line with the new key (it has `/ctx`, `/kv`, `/b`,
  `/nodraft` or `/draft`).
- The next start: "learned prompt chunk X for this machine ... the auto chunk is capped there".
- `STRATA_PREFILL_CHUNK_LEARN=0`: no learner line, and the file is not written.
- A damaged file (add a line with a missing field): the "is damaged" line, and the file is byte-for-byte the same
  afterwards (`cmp` before and after).
- A batch run with slots decoding during a long prompt: no sample from that read.

## Risks

- The latent default changes once: the key has new terms, so each latent machine re-learns on its first start after
  the update (the auto chunk applies until then).
- The `b <= 0` change means a probe that is not slower no longer caps the chunk. On latent machines that caps less
  often. That is the intent, but it is a change to a default-on path.
- The layer split with `--prefill-pipe` and batch slots now produce fewer samples; a learner that never samples
  stays unsettled, which means the auto chunk.
- A pack directory that is read by the Qwen engine and written by the DeepSeek engine would be "damaged" for Qwen (the
  line formats differ). Packs are per model, so this does not happen in practice.
- The SYCL copy `sycl/src/program/generate.cpp` is generated from `src/program/generate.cpp`
  (`sycl/tools/rebuild_generate.py`). It still has the old learner until it is rebuilt. This branch does not touch it.
- DeepSeek's key and file rules have the same gaps (no context, no RAM); that engine is another repository and is
  not changed here.

## Not checked

- Nothing was compiled or run: no CUDA, HIP or SYCL build, no `ctest`, no engine or server start. Each edit was
  re-read; `chunk_learn_test` is the only check that exists, and it has not been run.
- The code paths that were changed (`chunk_learn_sample`, the call site near the batched read, `chunk_learn_key`)
  need a build on each backend that compiles `generate.cpp` (AGENTS.md: build every backend a file touches).
