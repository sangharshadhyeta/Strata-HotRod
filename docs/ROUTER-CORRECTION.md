# The router correction, applied live (`--router-delta`)

A small correction to the model's routers, read from a file and changed while the engine serves: the part of the living model that does not need a restart.

## The file and the flag

`--router-delta PATH` reads a side file in the `RDL1` format (the one `STRATA_ROUTER_DELTA` reads; `tools/qdh/router_delta.py` writes it: per listed layer, a strength `alpha`, a weight `b` per expert and a direction `w` of the router's input width, so that `W' = W + alpha b wᵀ` and `logit'_e = logit_e + alpha b_e (w·x)`). For the Qwen4 35B the width is 2048, 256 experts, 40 layers; the header carries the model identity and the shape, and a file for another model or shape is refused.

* **At the start** the file is applied if it exists. A missing file is not an error: the model's own routers are used.
* **Before each request** the engine looks at the file. If it appeared, changed (its modification time) or was removed, the routers are changed to match, between requests, and nothing else restarts. Write the file beside itself and rename it (an atomic replace) so the engine never reads half a file.
* **From the original, every time.** The first time a layer is touched, its original bf16 router is kept on the host (about 1.3 MiB a layer). Every new file is applied to that original, never on top of an earlier correction, so the same file always leaves the same bytes. A layer the new file no longer lists (or lists with `alpha` 0) goes back to the original; removing the file puts every layer back.
* **Checked on the card.** After every change the engine reads the corrected or restored routers back from the card and compares them byte for byte with what was meant to be there, and logs a digest of the routers on the card next to a digest of the kept originals. `identical: no layer is corrected` after a removal is the proof that the model's own routers are back.
* **What it drops.** A change makes everything computed under the old routers wrong, so the engine drops the live session, its checkpoints, the parked conversations and the idle slots and reads the next prompt from token 0 (the same flush as after non-finite logits, with its own log line). The file's digest is part of the session fingerprint, so a saved session made under another correction is not restored. A file the engine refuses (wrong model or shape, unreadable) touches nothing and flushes nothing.

## What it does not cover

* `STRATA_ROUTER_DELTA` and `STRATA_ROUTER_MODULE` cannot be combined with it (the first would be taken for the original, the second keeps its own copy of the routers); the file is refused with a log line.
* The look-ahead's 8-bit copy of the routers (`STRATA_LA_GEMV_Q8`) is made once and keeps the first matrix. It only predicts which experts to load.
* Several GPU stages are handled (each stage's table is changed on its own device) but only the single-GPU path was run.
* It is one rank-1 term per layer. A rank-r correction needs the file format to list a layer more than once, or a new version of it.

## Test, 18 Dec 2026 (Qwen4 35B RCO on 8095, `rd_live_test2.py`)

A 20-layer file with `alpha` 12, the same layers with `alpha` 3, the first file again, two layers only, then the file removed:

| step | layers corrected / put back | routers on the card | verdict |
|---|---|---|---|
| alpha 12, layers 20-39 | 20 / 0 | `76dc50ea…` | differ |
| alpha 3, same layers | 20 / 0 | `a7f36c05…` | differ (a different matrix) |
| alpha 12 again | 20 / 0 | `76dc50ea…` | same bytes as the first: not cumulative |
| layers 38, 39 only | 2 / 18 | `ec092b2a…` | differ |
| file removed | 0 / 2 | `3254bf37…` (= the originals) | identical: no layer is corrected |

Generated text is not a usable test of a restore on this engine: with the default settings two runs of the same prompt at temperature 0 already differ, so the byte check above is the evidence. With a random direction of unit length the effect on the answers was not visible; a useful correction needs a learned `b` and `w`.

## What this is for

The aim is a learned correction that steers the routers toward answers on questions the 35B misses, trained from outcomes. This file is the way a candidate correction reaches the running engine. The training is not built: the outcome logging, the paired scoring, and the gates (same-prompt pairs only, fresh validation blocks, a random-direction null, a bound on the change from the base model) are described in the living-model design (§6, §7) and in `docs/qdh-proposals/outcome_trainer_notes.md`. See also `STATUS-router.md` for what the router experiments found.
