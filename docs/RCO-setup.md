# Qwen4-35B-A3B GSQ-RCO in setup

The Qwen4-35B-A3B family is an experimental, opt-in automated setup for ISTA-DASLab's GSQ-RCO builds
(issues #16 and #31). It uses the engine fixes merged into main and described in the quad.v3.1 release.
The Hub files are pinned to revision `5b8788d17dd22efd7ba0b78c05ac2d02ce35a121` and checked against their
published sizes and SHA-256 digests. The default model is still Qwen3.8; within Qwen4, IQ3_XXS is recommended
where RAM allows because it is the measured build.

On Linux:

```bash
./setup.sh --setup --family qwen4 --model RCO-IQ3_XXS --context 32768 --vision cpu --yes
```

On Windows:

```bat
START-HERE.bat --setup --family qwen4 --model RCO-IQ3_XXS --context 32768 --vision cpu --yes
```

The interactive installer asks `Enable embedded MTP (speculative decoding)? [y]`. The default (`y`, also
selected by `--yes`) converts the model's own block 40 locally; no separate MTP weights are downloaded.
Choose `n` or pass `--no-mtp` to skip conversion and speculative decoding. The flag also skips the question.
A complete prior conversion for the same quantization is reused. Add `--no-start` to prepare everything without
starting the server. `--vision no` skips downloading the vision encoder (as before, an existing encoder in the
model's `vision/` folder can enable images). Use `--gguf-dir /path/to/ggufs` to reuse the original files rather
than downloading them again. If the n-gram Q8_0 file is still under its published name in that folder or its
`ngram/` subfolder, setup creates a shard-2 link; it does not duplicate or rewrite the file.
For NVIDIA, setup builds or reuses the engine from this HotRod checkout by default instead of downloading
an engine from another project. With `--prebuilt` you may supply a compatible HotRod engine (0.1.45 or newer).
The source build includes the llama.cpp tokenizer fix for Qwen4 Vision from issue #16.

## The builds

| Size | Bits per weight | Layers (shard 1) | Download with the n-gram table | Note |
|---|---|---|---|---|
| RCO-IQ2_S | 2.75 | 13.39 GB | 35.2 GB | smallest |
| RCO-Q2_K_XL | 3.00 | 14.46 GB | 36.2 GB | |
| RCO-IQ3_XXS | 3.25 | 15.54 GB | 37.3 GB | verified: 78 of 80 questions; exact-regime perplexity 6.224 against 6.372 for Unsloth's UD-Q4_K_XL |
| RCO-IQ3_S | 3.50 | 16.61 GB | 38.4 GB | largest |

The download is two files plus the vision encoder (`mmproj-Qwen4-35B-A3B-BF16.gguf`, 0.90 GB):

- shard 1: `Qwen4-35B-A3B-GSQ-RCO-<ID>-00001-of-00002.gguf`, the layers;
- shard 2: the n-gram table `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.76 GB; the BF16 table is 40.96 GB, not offered),
  saved under the name `Qwen4-35B-A3B-GSQ-RCO-<ID>-00002-of-00002.gguf`. The table carries its own split keys, so it
  is read as the second shard.

The sizes above are the file sizes. RAM use is not measured for these builds.

## What setup does

1. Downloads the pinned files (or checks existing GGUFs), verifies both shards by size and SHA-256, and writes the
   n-gram table under the expected split-file name. When selected, the BF16 vision projector is checked too.
2. Packs the model with `tools/iq_pack.py --compat-bf16`. Do not use `--hc-q8`: that path was not working in the
   maintainer's tests (issue #16 / quad.v3.1).
3. Builds the embedded MTP draft head with `tools/mtp_rt_any.py --layout qwen4` from the first shard (unless
   `--no-mtp` is set). The draft folder belongs to the Qwen4 quantization; no Qwen3.8 MTP checkpoint is fetched.
   Qwen3.8's shipped draft vocabulary subsets are not copied into it. A model-specific subset already present
   in that folder is left alone; otherwise the engine uses the full head.
4. Generates an initial interleaved 40-layer × 256-expert STRP profile in the model's own pack. This is a
   synthetic ranking, not a measured profile. An existing profile with matching dimensions is retained.
5. Writes the config and launch script with `--pack`, `--native`, `--ple-gguf`, expert profile, and (if enabled)
   the embedded `--mtp`. Native packs use a verify window of at least two; with `--no-mtp` setup uses
   `--spec 2 --suffix-draft 0` (see issue #33 / PR #36).
6. Starts the normal server unless `--no-start` was requested. Automatic calibration is skipped for this
   experimental family because its calibration settings have not been validated; the other families are unchanged.

## Validation and limitations

Only IQ3_XXS has been measured by the maintainer; the remaining three quantizations are experimental.
The installer uses the same pack and embedded MTP route as the previously tested manual setup. The automated
path is covered by GPU-free tests, not a new inference benchmark: run `python -m unittest tools.test_setup_qwen4`.
A live test with the actual GGUFs and engine is still required, especially on AMD, Windows, and for Vision.
Local GGUFs must match the pinned original files; setup does not overwrite a user's files if the hashes differ.
