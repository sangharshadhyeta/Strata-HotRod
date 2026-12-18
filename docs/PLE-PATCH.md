# The n-gram patch: the memory side of Delta N-gram

Qwen-family models with a PLE n-gram table read 16 hashed rows per token (8 bigram heads, 8 trigram heads) and add them into the
residual stream. The model reads `T = T0 + patch`: `T0` is the frozen table in the model file, the patch is a sparse FP32 overlay
held in RAM. Remove the patch and the original model comes back exactly. Method: *Delta N-gram: Forward-Only Continual Writing
into a Language Model's Native N-gram Memory*, arXiv 2610.31125 (the operator below is its D1; no code of that paper is used).

## What is here

- `include/strata/ngram/ple_patch.hpp`, `src/ngram/ple_patch.cpp`: the store.
  - D1 write, per block of events `(row, v, beta)`: for a row with `n` events `A = sum(beta*v)/n`, `w = sum(beta)/n`,
    `delta <- (1-w)*delta + A`, count + 1. Averaging keeps a row bounded (`|delta+| <= max(|delta|, V)`). Events with `beta = 0`
    still count in `n`.
  - Optional lazy decay `alpha^elapsed` (default `alpha = 1`: none). A read applies it and writes nothing back.
  - File format `STRPLEP1` (rows in order, checksum), a 16-hex digest of the content (empty while the patch is empty).
  - Thread-safe: reads share a lock and return at once while the patch is empty.
- `PleTable::set_patch`: every row any read returns (decode, prompt batches, `read_row`, the prefetched fast lane, both I/O modes)
  gets the patch row added after the base row is decoded. The reader's row cache holds base rows only.
- `--ple-patch PATH` (engine), `--ple-patch-watch` (reload the file when its modification time changes, before the next request; a saved
  prompt state made under the old patch keeps carrying it), the `PLEPATCH <file>` command on the engine's stdin (for measurement drivers)
- `--ple-patch PATH` (engine) / `"ple_patch": "PATH"` (server config): load a patch and apply it. Refused if the file is for another
  row width or row count (Qwen4-35B-A3B: 128-value Q8_0 rows, 160,003,584 of them; Qwen3.8: 160 values, 320,001,536 rows) or fails
  its checksum. The patch digest joins the session fingerprint and the learned identity, only when a patch is loaded, so a run
  without one keeps the keys it always had and a prompt-cache entry made under another patch is never reused.
- `src/ngram/ple_patch_test.cpp` (`ple_patch_test --selftest`, CPU only): D1 against hand-computed values, the bound, decay, file,
  digest, refusals, threads; then on real `PleTable`s (Qwen4 and Qwen3.8 layouts, direct and mmap): an empty patch changes no byte,
  a patched row reads as base + patch to the bit, a removed patch gives the original bytes back.

## What is not here

The **writer**: the network that turns the model's hidden states into the targets `v` and gates `beta` for a block of text. In the
paper it is a trained 4.1M-parameter network tied to one host model (Qwen3.8-Flash-Next, 160-value rows); its checkpoints do not fit
Qwen4's 128-value rows. Until a writer exists, a patch can only be made by hand or by a tool that calls `write_block`. Nothing in the
engine writes to the patch while serving.

## Measured on the real Qwen4-35B-A3B RCO (17-18 Dec 2026, RTX 3060; scripts in tools/ple_patch/, they use the author's job folder paths)

- `--ple-patch` with an empty patch: all 4,995 result lines of the exact scorer are byte-identical to no flag. A patch of all zeros: identical too.
- A patch at 0.0001 of the row size already changes the next-word log-probabilities by about 0.15-0.2 nats on average at every later position
  (about 5% argmax flips), the same as 0.03 or 0.3 of the row size and the same with only 5 patched positions: the model has a noise floor,
  so small effects cannot be read from single positions. Before the first position that reads a patched row nothing changes (exact).
- The oracle (tools/ple_patch/oracle_driver.py, forward-only, an engine kept running, the patch swapped with the PLEPATCH command): after the
  cue " The secret keyword is" the invented answer " pineapple" went from -13.33 to -9.16 nats on the 6 contexts the search used and from
  -13.31 to -8.42 on 6 contexts it never saw (same three-token cue, other text before it); 24 unrelated positions did not change at all
  (exactly 0). Random directions alone reached +0.16. One fact, one seed, 25 minutes. The answer is still improbable (e^-8.4): it is not
  the model's choice yet, and the patch is about 2.7 times the size of the rows it changes.
- Damage of that first patch (oracle_driver2.py, 18 Dec): it is a blunt instrument. Next-word distribution at the cue, 12 unseen contexts: KL 0.37
  nats on average (1.08 at most), the top choice changed in 5 of 12, and ` pineapple` was the top choice in 0 of 33 contexts. Text with the same last
  two tokens but another word before them (" the special keyword is") gained +2.0 nats and shifted just as much (KL 0.50): the eight bigram rows carry
  the effect, so the patch is keyed to " keyword is", not to the whole cue. On 15 further unseen contexts the gain was +2.15, not +4.9. Unrelated positions
  stayed exactly unchanged. The cause is the search objective (one token's log-probability), not the memory: oracle_driver3.py searches the
  8 trigram rows only, with the answer's gain minus 8 x the KL at the cue as its objective. The trigram half of the first patch alone gives +0.56.
- Two cheaper writers were tried and found nothing (18 Dec). (1) oracle_driver3.py: the same search over the 8 trigram rows only, scored by the answer's
  gain minus 8 x the KL at the cue, 23 iterations from zero: +0.08 nats on the training contexts, -0.14 and -0.12 on unseen ones, KL 0.014, no leak, no
  effect. (2) oracle_driver4.py, "alias": the cue is made to read the rows of another phrase that tends to precede the answer (ple_patch_tool alias,
  15 natural phrases such as " a slice of", on the trigram heads and on all 16): gains -0.27 .. +0.05 nats, KL 0.015-0.10. So the rows of a phrase do
  not carry its continuation in a form another cue can borrow, and the one strong effect (the first search, +4.9 / +2.1) came from the shared bigram
  rows together with a broad shift of the whole distribution. The only writer that has shown a gain is a trained one (the paper's, Qwen3.8 only).
- Not measured: whether a patch can be written for many facts, what it does to the model's quality over time, how it fares on a writer
  that has to find the rows itself (the oracle searched with the answer known).

## Closed-form rows from facts: the decoding test (18 Dec, negative)

The idea: build a patch row straight from a fact's tokens, with no search and no trained writer, by inverting a linear readout of the table (find the row whose linear decode is the fact's next token). It can only work if the rows the model already holds carry the next token in a linearly readable form, so that was tested first (`ple_patch_tool dump`, `tools/ple_patch/decode_probe.py`; CPU only, the table read-only).

Setup: 19,928 positions of the real token history (the 16 base rows of each position, 2,048 values, and the token that follows), split by 3-gram so no key is in both sets, next tokens limited to the 300 most frequent (65% of positions), ridge regression to the next token, held-out.

| decoder | top-1 | top-5 |
|---|---|---|
| always the commonest token | 0.049 | |
| **ridge on the 16 rows** | **0.189** | **0.333** |
| plain lookup by the current token, trained on the same data | 0.276 | 0.474 |

The rows carry next-token information (about 4 times the commonest-token rate) but less than a lookup on the current token alone, so a linear readout of them is weak. A row inverted from that readout would not be what the model reads: the model passes the rows through key and query norms, a 4-token convolution and gates first. The stopping rule was set before the run (go on only if the rows decode better than the plain lookup), so the closed-form route is **not built**. Caveats: one corpus (a single user's history), 10,515 training positions, a linear decoder only, no engine run. This does not show that no closed form exists; it shows the simplest one has nothing to start from.

## Open points

- Quality is unmeasured: no patch has been run through a model yet, only through table reads.
- Prompt cache: a changed patch changes the digest and so the cache key; a patch edited *while serving* (a future writer) needs the
  cached prompt states to be keyed by `PlePatch::version()` or kept base-only. Not done.

## What would go into it

Nothing is planned for the patch. What was built instead is in [MEMORY.md](MEMORY.md#facts-in-the-n-gram-index-the-engine-side): the memory's facts feed the engine's n-gram index (drafting, and an optional bias), which needs no weights written. The facts a user repeats are already kept as notes in the conversation memory, which can be searched, listed ([MEMORY.md](MEMORY.md#what-the-memory-holds-the-index)), edited and deleted; writing them into the patch as well would store each one twice, in a form that cannot be inspected or corrected. The patch stays an experiment for the day a trained writer (the paper's) is wanted for something the notes cannot do.
