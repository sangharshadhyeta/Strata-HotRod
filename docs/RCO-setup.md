# Qwen4-35B-A3B GSQ-RCO in setup

`setup.py` lists the Qwen4-35B-A3B family (ISTA-DASLab's GSQ-RCO builds) with its four sizes. Choosing a size stops
the install with a message: the family is not installable yet. Two things are missing: the Hugging Face revision is
not pinned in `setup.py` (`FAMILIES["qwen4"]`, `hf` is `None`; every other family pins a commit), and no released
engine runs Qwen4. This page is the manual route in the meantime, and the steps the pinned install will follow.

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

## Steps

Names: `<file1>` is shard 1 and `<file2>` the n-gram table under its shard name.

1. Pack the layers. Use `--compat-bf16` (one tensor, `blk.1.ple_conv1d.weight`, narrows from BF16 to F16). Do not add
   `--hc-q8`: that path is under repair.

   ```
   python tools/iq_pack.py --gguf <file1> --out <pack> --compat-bf16
   ```

2. Make the draft head from the file's own block 40 (the speculative drafter; no checkpoint download):

   ```
   python tools/mtp_rt_any.py --layout qwen4 --gguf <file1> --out <dir>
   ```

   The `--out` folder is the `--mtp` directory. The project measured 112 tokens/s with 89% acceptance.

3. The expert profile: an identity-order profile for 40 layers x 256 experts (shape only, not learned). The Unsloth
   35B serving path does not have one in this tree either; it still has to be made (the setup family names
   `data/profile-empty.bin`, which is not in the repository yet).

4. Start the engine with the pack and the draft head:

   ```
   --pack <pack> --native <file1> --ple-gguf <file2> --expert-profile data/profile-empty.bin
   --expert-cache auto --prefill auto --spec 4 --spec-min-p 0.5 --mtp <dir> --max-context 262144
   ```

   `--spec 4` is required for a native pack (the engine refuses `--spec` below 2).

## Not verified here

- The Hugging Face repository layout (whether the shards sit at the root or in one folder per size) and its revision.
  The family's `hf` is `None` until both are pinned; the `mmproj` and `ngram` paths follow the release's file names.
- The setup download, the pack step, the start script and the refusal path have not been run against the network or
  an engine. The unit tests (`tools/test_setup_qwen4.py`) check names, sizes and the settings only.
- The profile file in step 3 does not exist yet.
